# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A storage error met during a check, injected once at one syscall in one phase,
in verify, or in the runner's cache preparation through `run_job`: the record
keeps the checks judged before it, names the error once by syscall and errno,
invents no missing, torn, or older read, keeps it beside a violation, and fails
the run only for an errno the scenario does not expect. Each raw doc's `tries`
counts every try. Also, rank 0 writes a failed record before any other rank
returns, and the other ranks wait for it only as long as `Comm.finish` waits."""

import ast
import dataclasses
import errno
import fcntl
import hashlib
import itertools
import json
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from support.fakes import PacedClock
from support.planted import run_ranks
from support.raises import EMFILE_WORDS
from support.ranks import HANG_S, HOLD_S, free_port
from support.workflow_runs import run as run_workflow
from support.workflow_runs import run_dir
from test_coord import _polls_on_one_clock
from test_swarm import (
    _fake,
    _faults_of,
    _flip,
    _one_attempt,
    _outcome,
    _phase,
    _plant,
    _reads,
    publish_before_looks,
)

from prism_bench import measure, runner
from prism_bench.cli import main
from prism_bench.dist import comm as comm_module
from prism_bench.errors import (
    ErrorKind,
    RequirementMissing,
    ScenarioError,
    Terminated,
    VerifyMismatch,
)
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import RunRecord
from prism_bench.scenarios import (
    agent,
    checkpoint,
    coord,
    data,
    metadata,
    swarm_board,
    swarm_checkout,
    swarm_publish,
    swarm_sqlite,
    swarm_state,
    workflow,
)
from prism_bench.scenarios import api as api_module
from prism_bench.scenarios.base import PhaseSpec, RunContext, VerifyContext
from prism_bench.scenarios.selftest import SleepScenario
from prism_bench.storage import cache, faults, posix
from prism_bench.storage.buffers import AlignedBuffer
from prism_bench.storage.cache import CachePolicy
from prism_bench.storage.faults import Fault
from prism_bench.storage.posix import IoError

_BOARD = {
    "placement": "same_node",
    "post_size": 64,
    "posts_per_flush": 2,
    "flushes": 3,
    "poll_interval_ms": 1,
}
_GEN2 = 2 * 2 * 64
_REAL_STAT = os.stat


def test_refusal_words_have_one_builder() -> None:
    """No module outside `storage/faults.py` words a refusal: a str constant that
    holds "denies" and is not a docstring fails the test."""
    root = Path(__file__).resolve().parents[2]
    source = root / "src" / "prism_bench"
    matches: list[str] = []
    for path in sorted(source.rglob("*.py")):
        if path == source / "storage" / "faults.py":
            continue
        text = path.read_text(encoding="utf-8")
        if "denies" not in text:
            continue
        relative = path.relative_to(root)
        nodes = list(ast.walk(ast.parse(text, filename=str(relative))))
        standalone = {node.value for node in nodes if isinstance(node, ast.Expr)}
        matches.extend(
            f"{relative}:{node.lineno}"
            for node in nodes
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node not in standalone
            and "denies" in node.value
        )
    assert not matches, "\n" + "\n".join(sorted(matches))


class _Injector:
    """Raise `OSError(code)` from `syscall` on a path ending in `name`, on a
    thread that `armed` marks, after `ready` holds for that path, `limit` times,
    or on every such call when `limit` is None. A `close` raises after it closes
    the fd, as Linux frees the fd even when close fails (close(2))."""

    def __init__(
        self,
        mp: pytest.MonkeyPatch,
        syscall: str,
        code: int,
        name: str,
        ready: Callable[[str], bool] = lambda path: True,
        limit: int | None = 1,
    ) -> None:
        self.armed = threading.local()
        self.raised = 0
        self._lock = threading.Lock()
        self._fds: dict[int, str] = {}
        real_open, real_read, real_stat = os.open, os.read, os.stat
        real_readv, real_close = os.readv, os.close
        real_fstat, real_pread, real_scandir = os.fstat, os.pread, os.scandir

        def hit(call: str, path: str) -> None:
            if (
                call == syscall
                and getattr(self.armed, "on", False)
                and path.endswith(name)
                and ready(path)
            ):
                with self._lock:
                    if limit is not None and self.raised >= limit:
                        return
                    self.raised += 1
                raise OSError(code, "injected", path)

        def open_(path: Any, flags: int, *rest: Any, **kw: Any) -> int:
            if flags in (os.O_RDONLY, os.O_RDWR):
                hit("open", str(path))
            fd = real_open(path, flags, *rest, **kw)
            self._fds[fd] = str(path)
            return fd

        def read(fd: int, n: int) -> bytes:
            hit("read", self._fds.get(fd, ""))
            return real_read(fd, n)

        def readv(fd: int, buffers: Any) -> int:
            hit("read", self._fds.get(fd, ""))
            return real_readv(fd, buffers)

        def stat(path: Any, *rest: Any, **kw: Any) -> os.stat_result:
            hit("stat", str(path))
            return real_stat(path, *rest, **kw)

        def fstat(fd: int) -> os.stat_result:
            hit("fstat", self._fds.get(fd, ""))
            return real_fstat(fd)

        def pread(fd: int, n: int, offset: int) -> bytes:
            hit("pread", self._fds.get(fd, ""))
            return real_pread(fd, n, offset)

        def scandir(path: Any = ".") -> Any:
            hit("listdir", str(path))
            return real_scandir(path)

        def close(fd: int) -> None:
            path = self._fds.pop(fd, "")
            real_close(fd)
            hit("close", path)

        for attr, fake in (
            ("open", open_),
            ("read", read),
            ("readv", readv),
            ("stat", stat),
            ("fstat", fstat),
            ("pread", pread),
            ("scandir", scandir),
            ("close", close),
        ):
            mp.setattr(os, attr, fake)

    @contextmanager
    def on(self, armed: bool) -> Iterator[None]:
        self.armed.on = armed
        try:
            yield
        finally:
            self.armed.on = False


class _Garbler:
    """Flip the first byte that `os.read`, `os.readv`, or `os.pread` returns from a
    file whose path ends in `name`, on a thread that `on` arms, `limit` times, or
    on every such call when `limit` is None, as storage that returns wrong
    bytes."""

    def __init__(self, mp: pytest.MonkeyPatch, name: str, limit: int | None) -> None:
        self.armed = threading.local()
        self.flipped = 0
        real_read, real_readv, real_pread = os.read, os.readv, os.pread

        def hit(fd: int) -> bool:
            if not getattr(self.armed, "on", False):
                return False
            if limit is not None and self.flipped >= limit:
                return False
            if not os.readlink(f"/proc/self/fd/{fd}").endswith(name):
                return False
            self.flipped += 1
            return True

        def read(fd: int, n: int) -> bytes:
            data = real_read(fd, n)
            if data and hit(fd):
                return bytes([data[0] ^ 0xFF]) + data[1:]
            return data

        def readv(fd: int, buffers: Any) -> int:
            n = real_readv(fd, buffers)
            if n and hit(fd):
                buffers[0][0] ^= 0xFF
            return n

        def pread(fd: int, n: int, offset: int) -> bytes:
            data = real_pread(fd, n, offset)
            if data and hit(fd):
                return bytes([data[0] ^ 0xFF]) + data[1:]
            return data

        mp.setattr(os, "read", read)
        mp.setattr(os, "readv", readv)
        mp.setattr(os, "pread", pread)

    @contextmanager
    def on(self, armed: bool) -> Iterator[None]:
        self.armed.on = armed
        try:
            yield
        finally:
            self.armed.on = False


def _arm_method(
    mp: pytest.MonkeyPatch,
    owner: object,
    method: str,
    injector: _Injector | _Garbler,
    when: Callable[..., bool],
) -> None:
    real = getattr(owner, method)

    def armed(*args: Any) -> Any:
        with injector.on(when(*args)):
            return real(*args)

    mp.setattr(owner, method, armed)


@dataclass(frozen=True)
class Case:
    """One injected fault and what the run must keep. Every expected string writes
    the run's workdir as `<w>`. `error` is the error's kind, rank, and the start of
    its message. `examples` maps a violated check to a regex its example matches
    whole. `raw` is the phase, key, and value of a raw doc of rank `reader`."""

    scenario: str
    params: dict[str, Any]
    ranks: int
    syscall: str
    code: int
    codes: list[int]
    error: tuple[str, int, str] | None
    phases: list[str]
    checked: dict[str, int]
    raw: tuple[str, str, Any] | None
    violated: tuple[str, ...] = ()
    stage: str = "run_phase"
    examples: dict[str, str] = field(default_factory=dict)
    reader: int = 1
    name: str = ""
    nth: int = 0


def _first(where: str, syscall: str, path: str, name: str) -> str:
    return f"{where}: {syscall} of <w>/{path} raised {name}"


def _board_cases() -> Iterator[Any]:
    calls = {
        "size": ("stat", "open", "read"),
        "digest": ("open", "read"),
        "held": ("open", "fstat", "pread"),
    }
    for check, syscalls in calls.items():
        publish = "append" if check == "held" else "replace"
        params = {**_BOARD, "check": check, "publish": publish}
        prop = "append_atomic" if check == "held" else "atomic_replace"
        for phase in ("visibility", "race"):
            for syscall in syscalls:
                held_open = check == "held" and syscall == "open"
                # A poll goes on after the error, and a held board whose open
                # failed is opened again, so every round of 3 is judged.
                judged = 3
                for code in (errno.ESTALE, errno.ENOENT, errno.EIO):
                    name = errno.errorcode[code]
                    where = "round 1" if phase == "visibility" else "read 1"
                    where = "open" if held_open else where
                    first = _first(
                        f"reader r1 board b0 {where}", syscall, "boards/b0", name
                    )
                    # Without a held fd an ENOENT of a stat or open is a missing
                    # board in both phases, which no writer removes while readers
                    # poll. Under check=held, which needs publish=append, it is a
                    # fault, and so is an ENOENT of a read under every check.
                    missing = (
                        code == errno.ENOENT
                        and check != "held"
                        and syscall in ("stat", "open")
                    )
                    error = None
                    codes = [0, 0]
                    # The reader counts each fault in its phase's check, so the
                    # run names the reader and the phase.
                    if code == errno.EIO or (code == errno.ENOENT and not missing):
                        codes = [4, 4]
                        message = f"{phase} faults: {syscall} {name} 1, first {first}"
                        error = ("io_error", 1, message)
                    elif missing and phase == "race":
                        codes = [4, 4]
                        error = ("verify_mismatch", 1, f"{prop} violated 1 of ")
                    elif missing:
                        codes = [4, 4]
                        error = ("verify_mismatch", 1, "close_to_open violated 1 of 3")
                    raw: tuple[str, str, Any] = (
                        (phase, "missing_first", first)
                        if missing
                        else (phase, "fault_first", {f"{syscall} {name}": first})
                    )
                    yield pytest.param(
                        Case(
                            "swarm.board",
                            params,
                            2,
                            syscall,
                            code,
                            codes,
                            error,
                            ["visibility", "race", "race-publish"],
                            {"close_to_open": 3 if missing else judged},
                            raw,
                        ),
                        id=f"board-{check}-{phase}-{syscall}-{name}",
                    )


def _replace_cases() -> Iterator[Any]:
    """An ESTALE counts in `no_estale` and an open's ENOENT in `atomic_replace`,
    each named by syscall and path, in the check and in the raw doc, and any
    other fault in the raw doc and in the run's error, as a storage error of the
    reader's phase. Each violation names the reader, rank 1."""
    for unit, target in (("file", "f0"), ("tree", "t0.CURRENT")):
        item = target[:2]
        where = f"reader r1 {item} " + ("op 1" if unit == "file" else "read 1")
        params = {"writers": 1, "files": 1, "replaces": 4, "unit": unit}
        for syscall in ("open", "read"):
            for code in (errno.ESTALE, errno.ENOENT, errno.EIO):
                name = errno.errorcode[code]
                first = _first(where, syscall, target, name)
                error = ("io_error", 1, f"replace faults: {syscall} {name} 1, first")
                examples = {}
                if code == errno.ESTALE or (syscall, code) == ("open", errno.ENOENT):
                    prop = "no_estale" if code == errno.ESTALE else "atomic_replace"
                    error = ("verify_mismatch", 1, f"{prop} violated 1 of")
                    text = f"reader 1 <w>/{target}: {syscall} of <w>/{target} raised {name}"
                    examples = {prop: re.escape(text) + " on read 1"}
                yield pytest.param(
                    Case(
                        "coord.replace",
                        params,
                        2,
                        syscall,
                        code,
                        [4, 4],
                        error,
                        ["replace"],
                        {},
                        ("replace", "fault_first", {f"{syscall} {name}": first}),
                        ("no_estale",) if code == errno.ESTALE else (),
                        examples=examples,
                        name="/" + target,
                    ),
                    id=f"replace-{unit}-{syscall}-{name}",
                )
    # A version file that no writer removes is never missing, so its ENOENT is the
    # missing read of `atomic_replace`, named by its path.
    yield pytest.param(
        Case(
            "coord.replace",
            {"writers": 1, "files": 1, "replaces": 4, "unit": "tree"},
            2,
            "open",
            errno.ENOENT,
            [4, 4],
            ("verify_mismatch", 1, "atomic_replace violated 1 of"),
            ["replace"],
            {},
            None,
            examples={
                "atomic_replace": r"reader 1 <w>/t0\.CURRENT: open of <w>/t0\.v\d{6}/f00000 "
                r"raised ENOENT on read 1"
            },
            name="/f00000",
        ),
        id="replace-tree-version-open-ENOENT",
    )


def _coord_cases() -> Iterator[Any]:
    for poll, syscall in (("open", "open"), ("scandir", "listdir"), ("open", "stat")):
        for code in (errno.ESTALE, errno.EIO):
            name = errno.errorcode[code]
            failed = code == errno.EIO
            yield pytest.param(
                Case(
                    "coord.visibility",
                    {"rounds": 4, "pairing": "same_node", "poll": poll}
                    | {"duration_s": None},
                    2,
                    syscall,
                    code,
                    [4, 4] if failed else [0, 0],
                    ("io_error", 1, f"visibility faults: {syscall} EIO 1")
                    if failed
                    else None,
                    ["visibility"],
                    {"visible_within_timeout": 4},
                    None,
                ),
                id=f"visibility-{poll}-{syscall}-{name}",
            )
    for style in ("lock_replace", "link"):
        params = {"keys": 4, "ops_per_rank": 20, "placement": "same_node"}
        params["style"] = style
        for syscall in ("open", "read", "close", "listdir")[: 3 + (style == "link")]:
            for code in (errno.ESTALE, errno.EIO)[(syscall != "listdir") :]:
                name = errno.errorcode[code]
                message = (
                    f"no_estale violated 1 of 20, first rank 0 key {_STATE_KEY} op 2: "
                    f"{syscall} of <w>/state/k00000"
                )
                error = ("verify_mismatch", 0, message)
                if code == errno.EIO:
                    message = f"update faults: {syscall} EIO 1, first rank 0 key"
                    error = ("io_error", 0, message)
                yield pytest.param(
                    Case(
                        "swarm.state",
                        params,
                        1,
                        syscall,
                        code,
                        [4],
                        error,
                        ["update"],
                        {"no_estale": 20},
                        None,
                        ("no_estale",) if code == errno.ESTALE else (),
                    ),
                    id=f"state-{style}-{syscall}-{name}",
                )
        files = {"lock_replace": "k00000", "link": "k00000/v000000000"}
        verified = {"no_estale": 20} | (
            {"close_to_open": 20} if style == "link" else {}
        )
        for syscall in ("open", "read", "listdir")[: 2 + (style == "link")]:
            file = "k00000" if syscall == "listdir" else files[style]
            for code in (errno.ESTALE, errno.EIO):
                name = errno.errorcode[code]
                first = _first("verify", syscall, f"state/{file}", name)
                message = f"verify faults: {syscall} {name} 1, first {first}"
                yield pytest.param(
                    Case(
                        "swarm.state",
                        params,
                        1,
                        syscall,
                        code,
                        [4],
                        ("scenario_error", 0, message),
                        ["update"],
                        verified,
                        None,
                        stage="verify",
                    ),
                    id=f"state-{style}-verify-{syscall}-{name}",
                )


def _pingpong_cases() -> Iterator[Any]:
    """A storage error of a read of another rank's file ends only that try: the
    pair runs every later round, a data read that met it leaves only its round
    unjudged, each rank's other rounds and verify's two final reads still count,
    and the run fails with the storage error of the phase after the check is
    recorded."""
    params = {"rounds": 6, "pairing": "same_node"}
    # Each round's data read makes two readv calls, the second at end of file.
    for file, syscall, code, nth, reader, rnd, judged in (
        ("data", "open", errno.ESTALE, 2, 1, 3, 13),
        ("data", "open", errno.EIO, 2, 1, 3, 13),
        ("data", "read", errno.EIO, 4, 1, 3, 13),
        ("flag", "open", errno.EIO, 0, 1, 1, 14),
        ("ack", "pread", errno.ESTALE, 0, 0, 1, -1),
    ):
        name = errno.errorcode[code]
        role = ("initiator", "partner")[reader]
        where = f"{role} r{reader} pair0/{file} round {rnd}"
        first = _first(where, syscall, f"pair0/{file}", name)
        yield pytest.param(
            Case(
                "coord.pingpong",
                params,
                2,
                syscall,
                code,
                [4, 4],
                (
                    "io_error",
                    reader,
                    f"pingpong faults: {syscall} {name} 1, first {first}",
                ),
                ["pingpong"],
                {} if judged < 0 else {"close_to_open": judged},
                ("pingpong", "fault_first", {f"{syscall} {name}": first}),
                reader=reader,
                name=f"/{file}",
                nth=nth,
            ),
            id=f"pingpong-{file}-{syscall}-{name}",
        )


def _lock_phase_cases() -> Iterator[Any]:
    """A `coord.lock` op of rank 1 whose read of the counter file fails ends
    unwritten after its first op completed: the 7 completed increments stay
    judged with no lost update and no overlap, so the slot it marked was
    cleared, and the run fails after the check is recorded."""
    params = {"ops_per_rank": 4, "duration_s": None, "lock_files": 1}
    # Each op preads the owner slot and then the counter, and under excl_file
    # first opens the counter, so call 2 is op 1's slot and call 3 its counter.
    for kind, prop, syscall, code, nth, read in (
        ("flock", "flock_exclusion", "pread", errno.ESTALE, 2, "slot"),
        ("flock", "flock_exclusion", "pread", errno.EIO, 3, "counter"),
        ("excl_file", "excl_create", "pread", errno.EIO, 2, "slot"),
        ("excl_file", "excl_create", "pread", errno.ESTALE, 3, "counter"),
        ("excl_file", "excl_create", "open", errno.ESTALE, 1, "open"),
    ):
        name = errno.errorcode[code]
        first = _first("rank 1 counter-0 op 1", syscall, "counter-0", name)
        yield pytest.param(
            Case(
                "coord.lock",
                {**params, "lock_kind": kind},
                2,
                syscall,
                code,
                [4, 4],
                (
                    "io_error",
                    1,
                    f"lock faults: {syscall} {name} 1, first {first}",
                ),
                ["lock"],
                {prop: 7},
                ("lock", "fault_first", {f"{syscall} {name}": first}),
                name="/counter-0",
                nth=nth,
            ),
            id=f"lock-{kind}-{read}-{syscall}-{name}",
        )


def _verify_read_cases() -> Iterator[Any]:
    """Rank 0's verify read of what every rank wrote keeps the evidence of the run
    and names the syscall, path, and errno."""
    lock = {"ops_per_rank": 2, "duration_s": None}
    for scenario, params, syscall, code, file, phase, checked in (
        (
            "coord.lock",
            {**lock, "lock_kind": "flock"},
            "pread",
            errno.ESTALE,
            "counter-0",
            "lock",
            {"flock_exclusion": 0},
        ),
        (
            "coord.lock",
            {**lock, "lock_kind": "excl_file"},
            "open",
            errno.EIO,
            "counter-0",
            "lock",
            {"excl_create": 0},
        ),
        ("coord.append", {}, "read", errno.EIO, "log", "append", {}),
    ):
        name = errno.errorcode[code]
        where = f"verify {file}" if scenario == "coord.lock" else "verify"
        faults = f"{syscall} {name} 1, first {_first(where, syscall, file, name)}"
        message = {
            "coord.lock": f"verify faults: {faults}; 0 of 1 counters checked",
            "coord.append": f"verify faults: {faults}; 0 of 1 files checked",
        }.get(scenario, f"reader faults: {faults}")
        yield pytest.param(
            Case(
                scenario,
                params,
                2,
                syscall,
                code,
                [4, 4],
                ("scenario_error", 0, message),
                [phase],
                checked,
                None,
                stage="verify",
                name=f"/{file}",
            ),
            id=f"{scenario.partition('.')[2]}-verify-{syscall}-{name}",
        )
    # Rank 0's listing of todo/s0 holds and its listing of claimed/s0 fails.
    yield pytest.param(
        Case(
            "coord.claim",
            {"tasks_per_rank": 2},
            2,
            "listdir",
            errno.EIO,
            [4, 4],
            (
                "scenario_error",
                0,
                (
                    "verify faults: listdir EIO 1, first listdir of <w>/claimed/s0 "
                    "raised EIO; 1 of 2 directories, 0 of 4 tasks checked"
                ),
            ),
            ["claim"],
            {},
            None,
            stage="verify",
            name="/claimed/s0",
        ),
        id="claim-verify-listdir-EIO",
    )


def _evaluator_cases() -> Iterator[Any]:
    params = {
        "placement": "same_node",
        "num_files": 2,
        "total_bytes": 4096,
        "attempts": 2,
        "duration_s": None,
        "timeout_s": 5,
        "cache": "as-is",
    }
    # A look in `publish` that faults leaves its attempt pending, so a later look
    # finds it, while an `evaluate` read that faults leaves its attempt out, a
    # read's ENOENT included, since only the ENOENT of an open shows a receipt gone.
    # Verify rereads both attempts, since a read of each saw its receipt.
    for phase, code in (
        ("publish", errno.ESTALE),
        ("publish", errno.EIO),
        ("evaluate", errno.ESTALE),
        ("evaluate", errno.ENOENT),
        ("evaluate", errno.EIO),
    ):
        name = errno.errorcode[code]
        first = _first(
            f"evaluator r1 {phase} p0/a0", "read", "attempts/p0/a0/MANIFEST", name
        )
        error = None
        if code == errno.EIO:
            # A look's EIO leaves its attempt to a later look, which reads it, and
            # the stage's checks count its reads and, in publish, its receipts.
            tail = (
                "2 of 2 reads, 2 of 2 receipts"
                if phase == "publish"
                else "1 of 2 reads"
            )
            error = (
                "io_error",
                1,
                f"{phase} faults: read EIO 1, first {first}; {tail} checked",
            )
        if code == errno.ENOENT:
            error = (
                "io_error",
                1,
                f"{phase} faults: read ENOENT 1, first {first}; 1 of 2 reads checked",
            )
        checked = 6 if phase == "publish" else 5
        yield pytest.param(
            Case(
                "swarm.publish",
                params,
                2,
                "read",
                code,
                [0, 0] if error is None else [4, 4],
                error,
                ["publish", "evaluate"],
                {"close_to_open": checked, "visible_within_timeout": 2},
                (phase, "fault_first", {f"read {name}": first}),
            ),
            id=f"publish-{phase}-read-{name}",
        )
    # The reread after `publish` that compares digests leaves its attempt out, and
    # verify rereads both.
    first = _first(
        "evaluator r1 reread p0/a0", "read", "attempts/p0/a0/MANIFEST", "EIO"
    )
    yield pytest.param(
        Case(
            "swarm.publish",
            params,
            2,
            "read",
            errno.EIO,
            [4, 4],
            (
                "io_error",
                1,
                (
                    f"publish faults: read EIO 1, first {first}; 1 of 2 reads, 2 of 2 "
                    "receipts checked"
                ),
            ),
            ["publish", "evaluate"],
            {"close_to_open": 5, "visible_within_timeout": 2},
            ("publish", "fault_first", {"read EIO": first}),
            stage="reread",
        ),
        id="publish-reread-read-EIO",
    )
    params = {
        "readers": 1,
        "experiments_per_rank": 3,
        "num_files": 10,
        "total_bytes": 10000,
        "size_distribution": "fixed",
        "placement": "same_node",
    }
    # An open's ENOENT of a committed file is the missing file that close_to_open
    # forbids, and after any other fault one more read of the file judges the
    # experiment.
    for syscall, code in (
        ("read", errno.ESTALE),
        ("read", errno.EIO),
        ("read", errno.ENOENT),
        ("open", errno.ENOENT),
    ):
        name = errno.errorcode[code]
        first = _first("reader r1 exp/r0-0 l0", syscall, "exp/r0-0/agents/l0", name)
        error = None
        examples = {}
        if syscall == "read" and code != errno.ESTALE:
            error = ("io_error", 1, f"read faults: read {name} 1, first {first}")
        if syscall == "open":
            error = (
                "verify_mismatch",
                1,
                "close_to_open violated 1 of 3, first reader r1 read 0",
            )
            examples = {
                "close_to_open": r"reader r1 read 0 of [0-9a-f]{40}: "
                + re.escape(f"{syscall} of <w>/exp/r0-0/agents/l0 raised ENOENT")
            }
        yield pytest.param(
            Case(
                "swarm.checkout",
                params,
                2,
                syscall,
                code,
                [0, 0] if code == errno.ESTALE else [4, 4],
                error,
                ["fork", "commit", "read", "remove"],
                {"close_to_open": 3},
                ("read", "fault_first", {f"{syscall} {name}": first}),
                examples=examples,
            ),
            id=f"checkout-{syscall}-{name}",
            marks=[
                pytest.mark.skipif(shutil.which("git") is None, reason="no git"),
                pytest.mark.integration,
            ],
        )


def _agent_cases() -> Iterator[Any]:
    params = {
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
    }
    # The listing of a shared directory, which no agent removes or replaces, is
    # judged by no check, so every errno fails the run as a fault of the steady
    # phase. Step 1 then scans nothing, and the checks keep the 30 lstats and the
    # 20 reads of steps 0 and 2, and atomic_replace also verify's read of each of
    # the 10 files. The words count the 50 events of the steady phase once,
    # though both of its checks, atomic_replace and no_estale, judge each.
    for code in (errno.ESTALE, errno.ENOENT, errno.EIO):
        name = errno.errorcode[code]
        first = f"agent 0 step 1: listdir of <w>/shared/ws raised {name}"
        yield pytest.param(
            Case(
                "agent.session",
                params,
                1,
                "listdir",
                code,
                [4],
                (
                    "io_error",
                    0,
                    (
                        f"steady faults: listdir {name} 1, first {first}; 50 of 50 "
                        "lstats and reads checked"
                    ),
                ),
                ["startup", "steady"],
                {"atomic_replace": 60, "no_estale": 50},
                None,
                reader=0,
            ),
            id=f"agent-scan-listdir-{name}",
        )


_STATE_KEY = 0
"""The key that op 2 of rank 0 updates in the `swarm.state` cases, by `zipf_key`
with seed 0 over 4 keys."""

_ARMED: dict[str, tuple[type[Any], str, str, Callable[..., bool]]] = {
    "coord.visibility": (
        coord.VisibilityScenario,
        "run_phase",
        "/n1",
        lambda s, *a: s._seat.role == "partner",
    ),
    "coord.replace": (
        coord.ReplaceScenario,
        "run_phase",
        "",
        lambda s, *a: not s._writer,
    ),
    "swarm.checkout": (
        swarm_checkout.CheckoutScenario,
        "_read",
        "/exp/r0-0/agents/l0",
        lambda s, *a: s._lock is None,
    ),
    "coord.lock": (coord.LockScenario, "verify", "", lambda s, c, p: c.rank.rank == 0),
    "coord.claim": (
        coord.ClaimScenario,
        "verify",
        "",
        lambda s, c, p: c.rank.rank == 0,
    ),
    "coord.append": (
        coord.AppendScenario,
        "verify",
        "",
        lambda s, c, p: c.rank.rank == 0,
    ),
}
"""The method each scenario's injected fault runs in, the end of the path it
names unless the case names one, and which call of the method it arms."""


def _arm(case: Case, mp: pytest.MonkeyPatch) -> _Injector:
    if case.scenario == "coord.pingpong" or (case.scenario, case.stage) == (
        "coord.lock",
        "run_phase",
    ):
        calls = iter(range(10**6))
        inj = _Injector(
            mp, case.syscall, case.code, case.name, lambda p: next(calls) == case.nth
        )
        if case.scenario == "coord.pingpong":
            _arm_method(
                mp,
                coord.PingPongScenario,
                "run_phase",
                inj,
                lambda s, *a: s._pair.initiator == (case.reader == 0),
            )
        else:
            _arm_method(
                mp,
                coord.LockScenario,
                "run_phase",
                inj,
                lambda s, p, c, *a: c.rank.rank == case.reader,
            )
        return inj
    if case.scenario == "agent.session":
        inj = _Injector(mp, case.syscall, case.code, "")
        _arm_method(mp, agent, "_step", inj, lambda p, env, s, *a: s == 1)
        return inj
    if case.scenario in _ARMED:
        cls, method, name, when = _ARMED[case.scenario]
        if case.scenario == "coord.visibility" and case.syscall == "listdir":
            name = ""
        inj = _Injector(mp, case.syscall, case.code, case.name or name)
        _arm_method(mp, cls, method, inj, when)
        return inj
    if case.scenario == "swarm.board":
        assert case.raw is not None
        phase = case.raw[0]

        def ready(path: str) -> bool:
            if phase == "race" or (case.params["check"], case.syscall) == (
                "held",
                "open",
            ):
                return True
            return _REAL_STAT(path).st_size >= _GEN2

        inj = _Injector(mp, case.syscall, case.code, "/boards/b0", ready)
        method = "_visibility" if phase == "visibility" else "_race"
        _arm_method(
            mp, swarm_board.BoardScenario, method, inj, lambda s, *a: s._own is None
        )
        return inj
    if case.scenario == "swarm.publish":
        assert case.raw is not None
        # Attempt p0/a0's receipt, so the fault does not depend on which attempt
        # the evaluator reads first.
        inj = _Injector(mp, case.syscall, case.code, "/p0/a0/MANIFEST")
        method = {"publish": "_await_receipts", "evaluate": "_evaluate"}[case.raw[0]]
        method = "_check_reads" if case.stage == "reread" else method
        _arm_method(
            mp, swarm_publish.PublishScenario, method, inj, lambda s, *a: s._src is None
        )
        return inj
    if case.stage == "verify":
        last = {"listdir": "/k00000", "open": "", "read": ""}[case.syscall]
        name = last or "/k00000" + "/v000000000" * (case.params["style"] == "link")
        inj = _Injector(mp, case.syscall, case.code, name)
        _arm_method(mp, swarm_state.StateScenario, "verify", inj, lambda *a: True)
        return inj
    calls = iter(range(10**6))
    inj = _Injector(mp, case.syscall, case.code, "", lambda p: next(calls) == 2)
    _arm_method(mp, swarm_state.StateScenario, "run_phase", inj, lambda *a: True)
    return inj


def _scrub(found: Any, root: Path) -> Any:
    """Return `found`, a string or JSON value, with each run's workdir under `root`
    written as `<w>`."""
    # agent.session and the workflow scenarios keep each run in a directory named
    # by its run id.
    run_dir = r"(/[a-z_.]+-\d{8}T\d{6}Z-[0-9a-f]{8})?"
    pattern = re.escape(str(root)) + r"/prism-[^/\"]+" + run_dir
    return json.loads(re.sub(pattern, "<w>", json.dumps(found)))


@pytest.mark.parametrize(
    "case",
    [
        *_board_cases(),
        *_coord_cases(),
        *_replace_cases(),
        *_pingpong_cases(),
        *_lock_phase_cases(),
        *_verify_read_cases(),
        *_evaluator_cases(),
        *_agent_cases(),
    ],
)
def test_reader_fault_keeps_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: Case
) -> None:
    """Its four swarm.checkout cases run with the integration tests, since its
    `checkout-read-EIO` case runs swarm.checkout, starts git children, and took 1.5 s
    or more in each of two local 2-CPU runs."""
    inj = _arm(case, monkeypatch)
    codes, record = run_ranks(
        case.scenario, tmp_path, case.params, case.ranks, monkeypatch
    )
    assert (inj.raised, codes) == (1, case.codes)
    error = record["error"]
    if case.error is None:
        assert error is None
    else:
        kind, rank, start = case.error
        message = _scrub(error["message"], tmp_path)
        assert (error["kind"], error["rank"]) == (kind, rank)
        assert message.startswith(start), message
    assert [p["name"] for p in record["phases"]] == case.phases
    checked = {s["property"]: s["checked"] for s in record["semantics"]}
    assert {k: checked[k] for k in case.checked} == case.checked
    invented = [
        s for s in record["semantics"] if s["violations"] and s["example"] is not None
    ]
    if case.code != errno.ENOENT or case.syscall in ("read", "pread", "fstat"):
        assert [s["property"] for s in invented] == list(case.violated)
    examples = {s["property"]: _scrub(s["example"], tmp_path) for s in invented}
    for prop, pattern in case.examples.items():
        assert re.fullmatch(pattern, examples[prop]), examples[prop]
    if case.raw is not None:
        phase, key, value = case.raw
        doc = _raw(tmp_path, record, case.reader, phase)
        assert _scrub(doc[key], tmp_path) == value
        name = errno.errorcode[case.code]
        if key == "fault_first":
            assert doc["faults"] == {f"{case.syscall} {name}": 1}
            assert doc["estale"] == (case.code == errno.ESTALE)


def test_held_estale_reaches_the_visibility_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A held board's pread that raised ESTALE in phase `visibility` judged no
    poll, so the `visible_within_timeout` check names it in its faults, where
    the poll ladder of the graphs page reads it."""
    case = _case(_board_cases(), "board-held-visibility-pread-ESTALE")
    inj = _arm(case, monkeypatch)
    codes, record = run_ranks(
        case.scenario, tmp_path, case.params, case.ranks, monkeypatch
    )
    faults = next(
        s["faults"]
        for s in record["semantics"]
        if s["property"] == "visible_within_timeout"
    )
    assert (inj.raised, codes, faults) == (
        1,
        [0, 0],
        {"pread ESTALE": 1},
    )


@pytest.mark.parametrize(
    ("poll", "unmoved", "syscall", "name", "nth", "first", "ops", "raw"),
    [
        pytest.param(
            "stat",
            False,
            "stat",
            "/n1",
            1,
            "partner r1 pair0/n1 round 1: stat of <w>/pair0/n1",
            3,
            (0, 0, 0),
            id="stat-try",
        ),
        pytest.param(
            "dir_mtime",
            False,
            "stat",
            "/pair0",
            0,
            "partner r1 pair0 before round 0: stat of <w>/pair0",
            4,
            (0, 4, 0),
            id="dir-mtime-prime",
        ),
        pytest.param(
            "dir_mtime",
            False,
            "listdir",
            "/pair0",
            0,
            "partner r1 pair0/n0 round 0: listdir of <w>/pair0",
            3,
            (0, 4, 0),
            id="dir-mtime-rescan",
        ),
        pytest.param(
            "dir_mtime",
            True,
            "listdir",
            "/pair0",
            0,
            "partner r1 pair0/n0 round 0: listdir of <w>/pair0",
            3,
            (4, 0, 3),
            id="dir-mtime-diagnostic",
        ),
    ],
)
def test_visibility_new_polls_count_faults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    poll: str,
    unmoved: bool,
    syscall: str,
    name: str,
    nth: int,
    first: str,
    ops: int,
    raw: tuple[int, int, int],
) -> None:
    """An EIO of a `stat` poll's try, a `dir_mtime` poll's priming mtime read or
    rescan, or the diagnostic after a `dir_mtime` poll timed out ends only that
    call. The faulted poll adds no op, the poll goes on, and the run fails with
    `io_error`, a storage error of the phase, naming the 4 polls the partner
    checked. `raw` is the doc's timeouts, gate opens,
    and equal-mtime timeouts. An `unmoved` mtime makes every poll time out, and
    otherwise the directory's entry count stands in for its mtime, which a
    coarse kernel timestamp may not move. The ranks run on one clock that moves
    10 ms per try that misses or meets an error, so only such tries run a poll's
    0.05 s out, however the host stalls the partner."""
    real = coord._dir_mtime

    def dir_mtime(directory: str) -> int | Fault:
        got = real(directory)
        if isinstance(got, Fault):
            return got
        return 0 if unmoved else len(os.listdir(directory))

    monkeypatch.setattr(coord, "_dir_mtime", dir_mtime)
    calls = itertools.count()
    inj = _Injector(monkeypatch, syscall, errno.EIO, name, lambda p: next(calls) == nth)
    _arm_method(
        monkeypatch,
        coord.VisibilityScenario,
        "run_phase",
        inj,
        lambda s, *a: s._seat.role == "partner",
    )
    params = {"rounds": 4, "pairing": "same_node", "poll": poll, "timeout_s": 0.05}
    params["duration_s"] = None
    timing = _polls_on_one_clock(monkeypatch)
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, **timing
    )
    doc = _raw(tmp_path, record, 1, "visibility")
    error = record["error"]
    assert (inj.raised, codes, error["kind"], error["rank"]) == (
        1,
        [4, 4],
        "io_error",
        1,
    )
    assert _scrub(error["message"], tmp_path) == (
        f"visibility faults: {syscall} EIO 1, first {first} raised EIO; 4 of 4 polls "
        "checked"
    )
    assert (record["phases"][0]["ops"], doc["polls"], doc["faults"]) == (
        ops,
        4,
        {f"{syscall} EIO": 1},
    )
    assert (
        doc["timeouts"],
        doc["gate_opens"],
        doc["mtime_equal_timeouts"],
    ) == raw


def test_failed_verify_record_is_written_before_any_rank_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ranks 1 to 3 fail verify, and rank 0 writes the failed record twice, before
    teardown and after it, each write taking 0.3 s. No rank returns before rank
    0's second write has ended."""
    events: list[tuple[str, int]] = []
    lock = threading.Lock()
    real_save = runner._save

    def slow_save(*args: Any) -> Any:
        time.sleep(0.3)
        got = real_save(*args)
        with lock:
            events.append(("saved", 0))
        return got

    def verify(self: SleepScenario, ctx: Any, params: Any) -> None:
        if ctx.rank.rank:
            raise VerifyMismatch(f"rank {ctx.rank.rank} verify failed")

    monkeypatch.setattr(runner, "_save", slow_save)
    monkeypatch.setattr(SleepScenario, "verify", verify)
    port = free_port()
    codes: dict[int, int] = {}

    def rank_main(rank: int) -> None:
        codes[rank] = runner.run_job(
            "selftest.sleep",
            str(tmp_path),
            {"ops": 2},
            tmp_path / "out",
            environ={
                "PRISM_RANK": str(rank),
                "PRISM_WORLD_SIZE": "4",
                "PRISM_LOCAL_RANK": str(rank),
                "PRISM_LOCAL_WORLD_SIZE": "4",
                "PRISM_RDZV": f"127.0.0.1:{port}",
            },
        )
        with lock:
            events.append(("returned", rank))

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(HANG_S)
    last = max(i for i, event in enumerate(events) if event == ("saved", 0))
    early = [rank for kind, rank in events[:last] if kind == "returned"]
    assert (codes, events.count(("saved", 0)), early) == (
        {0: 4, 1: 4, 2: 4, 3: 4},
        2,
        [],
    )
    records = list((tmp_path / "out").glob("*.json"))
    assert len(records) == 1


@pytest.mark.parametrize(
    ("phase", "syscall"),
    [
        ("visibility", "listdir"),
        ("visibility", "stat"),
        ("race", "listdir"),
        ("race", "stat"),
        # Only the race's board holds a page to map, which the open precedes.
        ("race", "open"),
    ],
)
@pytest.mark.parametrize("code", [errno.ESTALE, errno.EIO])
def test_cache_preparation_fault_keeps_the_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    syscall: str,
    code: int,
) -> None:
    name = "/boards" if syscall == "listdir" else "/boards/b0"
    inj = _Injector(monkeypatch, syscall, code, name)
    _arm_method(
        monkeypatch,
        runner,
        "_prepare_node_cache",
        inj,
        lambda layout, ctx, custody, prepare, own, step: (
            own is not None and own.name == phase
        ),
    )
    params = {**_BOARD, "check": "size", "publish": "replace"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    unknown = {
        p["name"]: p["cache"]["residency_unknown"]
        for p in record["phases"]
        if p["window"] is None
    }
    checked = {s["property"]: s["checked"] for s in record["semantics"]}
    errname = errno.errorcode[code]
    assert (inj.raised, codes, record["error"]) == (1, [0, 0], None)
    assert unknown[phase].startswith(f"{syscall} of {tmp_path}/prism-")
    assert unknown[phase].endswith(f"{name} raised {errname}")
    assert unknown[{"visibility": "race", "race": "visibility"}[phase]] is None
    assert checked == {"close_to_open": 3, "visible_within_timeout": 3} | {
        "atomic_replace": checked["atomic_replace"]
    }


def test_metadata_stat_phase_estale_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ESTALE that the timed stat of metadata.stat meets fails the run as a
    `scenario_error` naming the file, and is never counted as a good op."""
    cls = metadata.StatScenario
    inj = _Injector(monkeypatch, "stat", errno.ESTALE, "/f0000000")
    _arm_method(monkeypatch, cls, "run_phase", inj, lambda *args: True)
    codes, record = run_ranks(
        cls.name, tmp_path, {"files_per_rank": 100}, 2, monkeypatch
    )
    error = record["error"] or {"kind": None, "message": ""}
    assert (inj.raised, codes, error["kind"]) == (1, [4, 4], "scenario_error")
    assert re.fullmatch(
        rf"\[Errno 116\] injected: '{tmp_path}/prism-{cls.name}-[^/]+/rank-0000[01]"
        rf"/f0000000'",
        error["message"],
    ), error["message"]


def test_state_read_enoent_leaves_the_update_unjudged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `lock_replace` an ENOENT of the read of an open key file is a fault
    of `atomic_replace`, not a missing key, and the run fails with `io_error`."""
    read = _Injector(monkeypatch, "read", errno.ENOENT, "/k00000")
    _arm_method(
        monkeypatch, swarm_state.StateScenario, "run_phase", read, lambda *a: True
    )
    params = {"keys": 1, "ops_per_rank": 2, "placement": "same_node"}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    assert (read.raised, codes, record["error"]["kind"]) == (1, [4], "io_error")
    check = next(s for s in record["semantics"] if s["property"] == "atomic_replace")
    assert (check["checked"], check["violations"], check["faults"]) == (
        1,
        0,
        {"read ENOENT": 1},
    )


@pytest.mark.parametrize("scenario", ["coord.replace", "swarm.state"])
def test_reader_fault_survives_a_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    planted = threading.Event()
    owner: object
    if scenario == "coord.replace":
        params: dict[str, Any] = {"writers": 1, "files": 1, "replaces": 4}
        inj = _Injector(monkeypatch, "read", errno.EIO, "/f0")
        _arm_method(
            monkeypatch,
            coord.ReplaceScenario,
            "run_phase",
            inj,
            lambda s, *a: not s._writer,
        )
        owner, attr, ranks, reader = coord, "_version", 2, 1
        first = "first reader r1 f0 op 1: read of <w>/f0 raised EIO"
        prefix = "atomic_replace violated 1 of"
    else:
        params = {"keys": 4, "ops_per_rank": 20, "placement": "same_node"}
        calls = iter(range(10**6))
        inj = _Injector(monkeypatch, "read", errno.EIO, "", lambda p: next(calls) == 2)
        _arm_method(
            monkeypatch, swarm_state.StateScenario, "run_phase", inj, lambda *a: True
        )
        owner, attr, ranks, reader = swarm_state, "_fault", 1, 0
        # read_full reads to end of file, so op 0 makes the first two reads.
        first = "first key 1 op 1: read of <w>/state/k00001 raised EIO"
        # The words count the failed read once, and the violation's count says
        # which check left it unjudged.
        prefix = "atomic_replace violated 1 of 19, "
        tail = (
            "; update faults: read EIO 1, first rank 0 key 1 op 1: read of "
            "<w>/state/k00001 raised EIO; 19 of 20 reads checked"
        )
    real = getattr(owner, attr)

    def plant(*args: Any) -> Any:
        if not planted.is_set():
            planted.set()
            return "short file" if scenario == "coord.replace" else "filler differs"
        return real(*args)

    monkeypatch.setattr(owner, attr, plant)
    codes, record = run_ranks(scenario, tmp_path, params, ranks, monkeypatch)
    phase = record["phases"][0]["name"]
    family = scenario.partition(".")[0]
    raw = tmp_path / "out" / f"{record['run_id']}-{family}" / f"r{reader}-{phase}.json"
    doc = json.loads(raw.read_text())
    message = _scrub(record["error"]["message"], tmp_path)
    assert (inj.raised, planted.is_set(), codes) == (1, True, [4] * ranks)
    assert record["error"]["kind"] == "verify_mismatch"
    assert message.startswith(prefix)
    if scenario == "coord.replace":
        # coord.replace's reader records its storage error in its phase, beside
        # the violation it judged there, with the reads it judged.
        reads = doc["reads"]
        tail = f"; replace faults: read EIO 1, {first}; "
        tail += f"{reads - 1} of {reads} reads checked"
    assert message.endswith(tail), message
    assert (doc["faults"], _scrub(doc["fault_first"], tmp_path)) == (
        {"read EIO": 1},
        {"read EIO": first.removeprefix("first ")},
    )


@pytest.mark.parametrize(
    ("scenario", "params", "owner", "attr", "method", "polls"),
    [
        (
            "swarm.board",
            {**_BOARD, "check": "size", "publish": "replace"},
            swarm_board,
            "stat_size",
            "_visibility",
            3,
        ),
        (
            "swarm.board",
            {**_BOARD, "check": "digest", "publish": "replace"},
            swarm_board,
            "read_whole_and_close",
            "_visibility",
            3,
        ),
        (
            "swarm.board",
            {**_BOARD, "check": "held", "publish": "append"},
            swarm_board,
            "read_from",
            "_visibility",
            3,
        ),
        (
            "coord.visibility",
            {"rounds": 4, "pairing": "same_node", "poll": "open"},
            coord,
            "_visible",
            "run_phase",
            4,
        ),
    ],
)
def test_tries_count_every_try(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    owner: object,
    attr: str,
    method: str,
    polls: int,
) -> None:
    real = getattr(owner, attr)
    reader = threading.local()
    calls: list[str] = []

    def counted(*args: Any) -> Any:
        if not getattr(reader, "on", False):
            return real(*args)
        calls.append(attr)
        if len(calls) == 3:
            fault = Fault("stat", "ESTALE", "injected")
            return (fault, None) if attr == "read_whole_and_close" else fault
        return real(*args)

    monkeypatch.setattr(owner, attr, counted)
    cls: type[Any] = coord.VisibilityScenario
    if scenario == "swarm.board":
        cls = swarm_board.BoardScenario
    real_method = getattr(cls, method)

    def armed(self: Any, *args: Any) -> Any:
        reader.on = (
            self._own is None
            if scenario == "swarm.board"
            else self._seat.role == "partner"
        )
        try:
            return real_method(self, *args)
        finally:
            reader.on = False

    monkeypatch.setattr(cls, method, armed)
    codes, record = run_ranks(scenario, tmp_path, params, 2, monkeypatch)
    family = scenario.partition(".")[0]
    raw = tmp_path / "out" / f"{record['run_id']}-{family}" / "r1-visibility.json"
    doc = json.loads(raw.read_text())
    assert codes == [0, 0]
    assert (doc["tries"], doc["polls"], doc["faults"]) == (
        len(calls),
        polls,
        {"stat ESTALE": 1},
    )


def test_record_wait_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rank 1 fails verify, and rank 0 is held in its write of the record after
    teardown. Each rank's clock of `Comm.finish` reads 0 at first and 21 at every
    later reading, past the 20 s bound, so rank 1 prints that rank 0 did not
    confirm the record and returns while rank 0 is still held."""
    release = threading.Event()
    returned: list[int] = []
    real_save = runner._save

    def hung_save(record: RunRecord, *args: Any) -> Any:
        if record.teardown != "pending":
            release.wait(HOLD_S)
        return real_save(record, *args)

    def verify(self: SleepScenario, ctx: Any, params: Any) -> None:
        if ctx.rank.rank:
            raise VerifyMismatch(f"rank {ctx.rank.rank} verify failed")

    first: set[threading.Thread] = set()

    def now() -> float:
        if threading.current_thread() in first:
            return 21.0
        first.add(threading.current_thread())
        return 0.0

    monkeypatch.setattr(runner, "_save", hung_save)
    monkeypatch.setattr(SleepScenario, "verify", verify)
    monkeypatch.setattr(comm_module, "_now", now)
    port = free_port()
    codes: dict[int, int] = {}

    def rank_main(rank: int) -> None:
        codes[rank] = runner.run_job(
            "selftest.sleep",
            str(tmp_path),
            {"ops": 2},
            tmp_path / "out",
            environ={
                "PRISM_RANK": str(rank),
                "PRISM_WORLD_SIZE": "2",
                "PRISM_LOCAL_RANK": str(rank),
                "PRISM_LOCAL_WORLD_SIZE": "2",
                "PRISM_RDZV": f"127.0.0.1:{port}",
            },
        )
        returned.append(rank)

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    threads[1].join(HANG_S)
    held = list(returned)
    release.set()
    threads[0].join(HANG_S)
    run_id = json.loads(next((tmp_path / "out").glob("*.json")).read_text())["run_id"]
    assert (held, codes) == ([1], {0: 4, 1: 4})
    assert (
        "prism: error: no confirmation within 20 s, PRISM_RDZV_TIMEOUT_S capped at "
        f"20 s, that rank 0 wrote the record {tmp_path / 'out' / run_id}.json"
    ) in capsys.readouterr().err


@pytest.mark.parametrize(("unit", "item"), [("file", "f0"), ("tree", "t0.CURRENT")])
def test_replace_reread_fault_leaves_the_file_unjudged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unit: str, item: str
) -> None:
    """A reread after the phase, after the raw doc is kept, that meets EIO names
    the reread in the run's error and leaves the file or tree out of
    `close_to_open`. Every judged file is reread here, because no read saw a last
    version this high."""
    monkeypatch.setattr(
        coord, "_final_versions", lambda params, rounds: [10**6] * params.files
    )
    inj = _Injector(monkeypatch, "read", errno.EIO, f"/{item}")
    _arm_method(
        monkeypatch, coord.ReplaceScenario, "verify", inj, lambda s, *a: not s._writer
    )
    params = {"writers": 1, "files": 1, "replaces": 2, "unit": unit}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    checked = {s["property"]: s["checked"] for s in record["semantics"]}
    first = f"reader r1 {item[:2]} reread: read of <w>/{item} raised EIO"
    assert (inj.raised, codes, checked["close_to_open"]) == (1, [4, 4], 0)
    assert _scrub(record["error"]["message"], tmp_path) == (
        f"verify faults: read EIO 1, first {first}; 0 of 1 reads checked"
    )
    assert (record["error"]["kind"], record["error"]["rank"]) == ("scenario_error", 1)


@pytest.mark.parametrize(
    ("unit", "target", "code"),
    [
        (unit, target, code)
        for unit, target in (("file", "f0"), ("tree", "t0.CURRENT"))
        for code in ("ESTALE", "EIO")
    ],
)
def test_replace_reader_stopped_by_storage_errors_is_no_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unit: str, target: str, code: str
) -> None:
    """A reader whose every read in the phase meets a storage error sees no newer
    version and stops at `timeout_s` while the writer still runs, its rounds
    held until the reader stopped. Verify rereads, records every check, and fails
    the run on the storage error, naming how many reads of the last `timeout_s`
    met one and the first, never as a timeout to raise. The raw doc counts every
    fault, and the reread, after the storm, judges `close_to_open`. The writer holds
    its round for the reader's whole loop after the loop ends, so its own loop runs
    longer than the reader's however late its thread starts the phase."""
    storm = threading.Event()
    ended = threading.Event()
    reader: threading.Thread | None = None
    read_s = 0.0
    real_read = faults.read_into_and_close
    real_loop = coord.ReplaceScenario._read_versions
    real_write = coord.ReplaceScenario._write

    def read_into(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if storm.is_set() and threading.current_thread() is reader:
            return Fault("open", code, path), None
        return real_read(path, view)

    def read_versions(self: coord.ReplaceScenario, *args: Any) -> None:
        nonlocal reader, read_s
        reader = threading.current_thread()
        storm.set()
        start = time.perf_counter()
        try:
            real_loop(self, *args)
        finally:
            read_s = time.perf_counter() - start
            storm.clear()
            ended.set()

    def write(
        self: coord.ReplaceScenario, ctx: Any, params: Any, i: int, v: int
    ) -> None:
        if v:
            ended.wait(HANG_S)
            time.sleep(read_s + 0.05)
        real_write(self, ctx, params, i, v)

    monkeypatch.setattr(coord, "read_into_and_close", read_into)
    monkeypatch.setattr(coord.ReplaceScenario, "_read_versions", read_versions)
    monkeypatch.setattr(coord.ReplaceScenario, "_write", write)
    params: dict[str, Any] = {
        "files": 1,
        "replaces": 1,
        "timeout_s": 0.1,
        "file_size": 64,
    }
    params |= {"unit": unit, "tree_files": 2} if unit == "tree" else {}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    doc = _raw(tmp_path, record, 1, "replace")
    item = target[:2]
    first = f"reader r1 {item} " + ("op 1" if unit == "file" else "read 1")
    first += f": open of <w>/{target} raised {code}"
    stopped = (
        r"reader 1 saw no newer version and stopped after [\d.e-]+ s, while writer "
        rf"0 ran [\d.e-]+ s: {doc['reads']} of its {doc['reads']} reads in its last "
        rf"timeout_s 0\.1 s met a storage error, first {re.escape(first)}"
    )
    tail = ""
    if code == "ESTALE":
        example = f"reader 1 <w>/{target}: open of <w>/{target} raised ESTALE on read 1"
        kind = "verify_mismatch"
        head = rf"no_estale violated {doc['reads']} of {doc['reads'] + 1}, first "
        head += re.escape(example) + "; rank 1 also failed, scenario_error: "
    else:
        # The judge's stop leads, and the reader's storage errors of the phase
        # follow it.
        kind, head = "scenario_error", ""
        tail = r"; rank 1 also failed, io_error: replace faults: open EIO "
        tail += rf"{doc['reads']}, first {re.escape(first)}; 0 of {doc['reads']} "
        tail += "reads checked"
    checked = {s["property"]: s["checked"] for s in record["semantics"]}
    assert (codes, record["error"]["kind"], record["error"]["rank"]) == (
        [4, 4],
        kind,
        1,
    )
    message = _scrub(record["error"]["message"], tmp_path)
    assert re.fullmatch(head + stopped + tail, message), message
    assert doc["faults"] == {f"open {code}": doc["reads"]}
    assert (sorted(checked), checked["close_to_open"]) == (
        ["atomic_replace", "close_to_open", "no_estale"],
        1,
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="no git")
@pytest.mark.parametrize(
    ("listing", "error"),
    [
        pytest.param(
            None,
            (
                "scenario_error",
                "git exited 128\nfatal: cannot read refs/heads/exp/r0-0: Stale file",
            ),
            id="for-each-ref-fails",
        ),
        pytest.param(
            b"",
            (
                "verify_mismatch",
                "branch exp/r0-0 of <w>/repo.git names nothing, recorded",
            ),
            id="branch-lost",
        ),
    ],
)
def test_checkout_hub_is_judged_after_the_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    listing: bytes | None,
    error: tuple[str, str],
) -> None:
    """A hub whose `git for-each-ref` fails on a storage error, or lists no
    branch, fails the run after verify records `close_to_open`, and a failed
    listing is its own `scenario_error`, never a lost branch."""
    real = workflow.run_git

    def run_git(*args: str, stdin: bytes = b"") -> bytes:
        if "for-each-ref" not in args:
            return real(*args, stdin=stdin)
        if listing is None:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR,
                "git exited 128\nfatal: cannot read refs/heads/exp/r0-0: "
                "Stale file handle",
            )
        return listing

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    params = {**_case(_evaluator_cases(), "checkout-read-EIO").params}
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    checks = [(s["property"], s["checked"]) for s in record["semantics"]]
    assert (codes, record["error"]["kind"]) == ([4, 4], error[0])
    message = _scrub(record["error"]["message"], tmp_path)
    assert message.startswith(error[1]), record["error"]
    assert checks == [("close_to_open", 3)]


def test_agent_verify_read_fault_is_no_content_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A storage error of verify's read of an agent's own tree names the call,
    path, and errno as `scenario_error`, never as a file that differs, and verify
    checks the other files."""
    inj = _Injector(monkeypatch, "read", errno.EIO, "")
    _arm_method(monkeypatch, agent.AgentSession, "_verify_agents", inj, lambda *a: True)
    params = {**_case(_agent_cases(), "agent-scan-listdir-EIO").params}
    params |= {"share": "private", "search": "pick"}
    codes, record = run_ranks("agent.session", tmp_path, params, 1, monkeypatch)
    message = _scrub(record["error"]["message"], tmp_path)
    assert (inj.raised, codes, record["error"]["kind"]) == (1, [4], "scenario_error")
    assert message == (
        "verify faults: read EIO 1, first verify: read of "
        "<w>/rank0/ws/d0000/f00000000 raised EIO; 20 of 21 files checked"
    )


def test_browse_found_name_keeps_the_raw_doc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A browse lookup that finds a name no rank made fails the run in verify,
    after the evaluator's raw doc of `browse` keeps every walk and the checks of
    every phase are recorded."""
    real = faults.stat_size

    def stat_size(path: str) -> int | Fault:
        return 0 if path.endswith("/missing-0") else real(path)

    monkeypatch.setattr(swarm_publish, "stat_size", stat_size)
    params = {**_case(_evaluator_cases(), "publish-reread-read-EIO").params}
    params |= {"browses": 2, "missing_lookups": 1}
    codes, record = run_ranks("swarm.publish", tmp_path, params, 2, monkeypatch)
    doc = _raw(tmp_path, record, 1, "browse")
    checked = {s["property"]: s["checked"] for s in record["semantics"]}
    assert (codes, record["error"]["kind"], doc["walks"]) == (
        [4, 4],
        "verify_mismatch",
        2,
    )
    assert checked["close_to_open"] > 0
    assert _scrub(record["error"]["message"], tmp_path) == (
        "a stat of absent <w>/attempts/p0/missing-0 succeeded"
    )


def _arm_held(
    mp: pytest.MonkeyPatch, syscall: str, code: int | None
) -> _Injector | None:
    """Fail the evaluator's `reap` `syscall` on the held p0/a0 receipt once with
    `code`, or fail nothing when `code` is None."""
    if code is None:
        return None
    inj = _Injector(mp, syscall, code, "/p0/a0/MANIFEST")
    _arm_method(
        mp,
        swarm_publish.PublishScenario,
        "_hold_attempts",
        inj,
        lambda s, *a: s._src is None,
    )
    return inj


@pytest.mark.parametrize("close", [None, errno.EIO, errno.ESTALE, errno.ENOENT])
def test_held_read_mismatch_keeps_the_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close: int | None
) -> None:
    """A held `reap` read with other bytes fails the run in verify as
    `verify_mismatch` on every rank, after the checks of every phase are
    recorded, whatever its close raised, even an errno the evaluator expects, and
    the other held reads still count in `no_estale`."""
    real = swarm_publish.PublishScenario._held_fault

    def held_fault(self: Any, fd: int, view: memoryview, path: str) -> Any:
        got = real(self, fd, view, path)
        return "gave 3 bytes, not the receipt" if path.endswith("/a0/MANIFEST") else got

    monkeypatch.setattr(swarm_publish.PublishScenario, "_held_fault", held_fault)
    inj = _arm_held(monkeypatch, "close", close)
    params = {**_case(_evaluator_cases(), "publish-reread-read-EIO").params}
    params |= {"reap": True}
    codes, record = run_ranks("swarm.publish", tmp_path, params, 2, monkeypatch)
    checked = {s["property"]: s["checked"] for s in record["semantics"]}
    wrong = (
        "evaluator r1 held <w>/attempts/p0/a0/MANIFEST, which gave 3 bytes, not the "
        "receipt"
    )
    # A close shows nothing about the receipt, so the evaluator expects no close
    # fault.
    if close is not None:
        name = errno.errorcode[close]
        wrong += (
            f"; reap faults: close {name} 1, first evaluator r1 reap p0/a0: close "
            f"of <w>/attempts/p0/a0/MANIFEST raised {name}; 2 of 2 held reads "
            "checked"
        )
    error = record["error"]
    assert (codes, error["kind"], error["rank"]) == ([4, 4], "verify_mismatch", 1)
    assert _scrub(error["message"], tmp_path) == wrong
    assert inj is None or inj.raised == 1
    assert (checked["no_estale"], checked["close_to_open"] > 0) == (1, True)


@pytest.mark.parametrize("close", [None, errno.EIO])
def test_held_read_estale_survives_its_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close: int | None
) -> None:
    """A held `reap` read that raised ESTALE stays a `no_estale` violation, which a
    local mount promises, when its close raises too, the close counts as its own
    storage error that the message names, and the healthy held read still
    counts."""
    reading = _arm_held(monkeypatch, "read", errno.ESTALE)
    closing = _arm_held(monkeypatch, "close", close)
    params = {**_case(_evaluator_cases(), "publish-reread-read-EIO").params}
    params |= {"reap": True}
    codes, record = run_ranks("swarm.publish", tmp_path, params, 2, monkeypatch)
    stale = next(s for s in record["semantics"] if s["property"] == "no_estale")
    assert reading is not None and reading.raised == 1
    example = _scrub(stale["example"], tmp_path)
    assert (stale["checked"], stale["violations"], example) == (
        2,
        1,
        "evaluator r1 read ESTALE from held <w>/attempts/p0/a0/MANIFEST",
    )
    message = (
        "no_estale violated 1 of 2, first evaluator r1 read ESTALE from held "
        "<w>/attempts/p0/a0/MANIFEST"
    )
    if closing is not None:
        assert closing.raised == 1
        message += (
            "; reap faults: close EIO 1, first evaluator r1 reap p0/a0: close of "
            "<w>/attempts/p0/a0/MANIFEST raised EIO; 2 of 2 held reads checked"
        )
    error = record["error"]
    assert (codes, error["kind"], error["rank"]) == ([4, 4], "verify_mismatch", 1)
    assert _scrub(error["message"], tmp_path) == message


def test_held_close_fault_names_the_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A held `reap` read whose close raises EIO counts as that close's storage
    error, and the run fails after its checks with every rank exiting 4."""
    inj = _Injector(monkeypatch, "close", errno.EIO, "/p0/a0/MANIFEST")
    _arm_method(
        monkeypatch,
        swarm_publish.PublishScenario,
        "_hold_attempts",
        inj,
        lambda s, *a: s._src is None,
    )
    params = {**_case(_evaluator_cases(), "publish-reread-read-EIO").params}
    params |= {"reap": True}
    codes, record = run_ranks("swarm.publish", tmp_path, params, 2, monkeypatch)
    assert (inj.raised, codes, record["error"]["kind"]) == (1, [4, 4], "io_error")
    assert _scrub(record["error"]["message"], tmp_path) == (
        "reap faults: close EIO 1, first evaluator r1 reap p0/a0: close of "
        "<w>/attempts/p0/a0/MANIFEST raised EIO; 2 of 2 held reads checked"
    )


def _close_faults(
    root: Path, record: dict[str, Any], phases: list[str]
) -> dict[str, int]:
    """Sum the `close` keys of `faults` in rank 1's raw docs of `phases`."""
    found: dict[str, int] = {}
    for phase in phases:
        for key, n in _raw(root, record, 1, phase)["faults"].items():
            if key.startswith("close "):
                found[key] = found.get(key, 0) + n
    return found


@pytest.mark.parametrize(
    ("method", "name", "example"),
    [
        pytest.param(
            "_evaluate",
            "/p0/a0/MANIFEST",
            "evaluator r1 evaluate p0/a0: <w>/attempts/p0/a0/MANIFEST differs from the "
            "published receipt",
            id="receipt",
        ),
        pytest.param(
            "_check_reads",
            "/p0/a0/d0000/f00000000",
            "evaluator r1 publish p0/a0: <w>/attempts/p0/a0/d0000/f00000000 differs "
            "from its blake2b",
            id="file",
        ),
    ],
)
@pytest.mark.parametrize("close", [None, errno.ESTALE, errno.ENOENT])
def test_publish_wrong_bytes_survive_a_failed_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    name: str,
    example: str,
    close: int | None,
) -> None:
    """An evaluator read that got wrong bytes, of a receipt in `evaluate` or of a
    file in the reread that compares digests, is a `close_to_open` violation that
    fails the run as `verify_mismatch`, also when its close then raises an errno
    the evaluator expects, which counts as its own storage error."""
    closing = None
    if close is not None:
        closing = _Injector(monkeypatch, "close", close, name)
        _arm_method(
            monkeypatch,
            swarm_publish.PublishScenario,
            method,
            closing,
            lambda s, *a: s._src is None,
        )
    garbler = _Garbler(monkeypatch, name, None)
    _arm_method(
        monkeypatch,
        swarm_publish.PublishScenario,
        method,
        garbler,
        lambda s, *a: s._src is None,
    )
    params = _case(_evaluator_cases(), "publish-evaluate-read-ESTALE").params
    codes, record = run_ranks("swarm.publish", tmp_path, params, 2, monkeypatch)
    cto = next(s for s in record["semantics"] if s["property"] == "close_to_open")
    assert (codes, record["error"]["kind"], _scrub(cto["example"], tmp_path)) == (
        [4, 4],
        "verify_mismatch",
        example,
    )
    shut = {} if close is None else {f"close {errno.errorcode[close]}": 1}
    assert _close_faults(tmp_path, record, ["publish", "evaluate"]) == shut
    assert garbler.flipped > 0 and (closing is None or closing.raised == 1)


def test_publish_read_with_a_close_estale_is_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An `evaluate` read of a whole receipt whose close raises ESTALE still counts
    in `close_to_open`, and the ESTALE, which is no errno of a read the evaluator
    expects, fails the run after the checks."""
    closing = _Injector(monkeypatch, "close", errno.ESTALE, "/p0/a0/MANIFEST")
    _arm_method(
        monkeypatch,
        swarm_publish.PublishScenario,
        "_evaluate",
        closing,
        lambda s, *a: s._src is None,
    )
    params = _case(_evaluator_cases(), "publish-evaluate-read-ESTALE").params
    codes, record = run_ranks("swarm.publish", tmp_path, params, 2, monkeypatch)
    checked = {s["property"]: s["checked"] for s in record["semantics"]}
    message = _scrub(record["error"]["message"], tmp_path)
    assert (closing.raised, codes, record["error"]["kind"]) == (1, [4, 4], "io_error")
    assert message == (
        "evaluate faults: close ESTALE 1, first evaluator r1 evaluate p0/a0: close "
        "of <w>/attempts/p0/a0/MANIFEST raised ESTALE; 2 of 2 reads checked"
    )
    assert checked == {"close_to_open": 6, "visible_within_timeout": 2}
    assert _close_faults(tmp_path, record, ["evaluate"]) == {"close ESTALE": 1}


def test_publish_last_look_fault_counts_as_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A receipt that every look of phase `publish` fails to read until the
    deadline passes counts as one read that a storage error left unjudged, and the
    error of each look before the last as a fault beside it, so the faults count
    every look and 1 of 2 reads checked. `visible_within_timeout` could not
    judge that attempt, which counts as a skipped receipt, 1 of 2 receipts
    checked."""
    publish_before_looks(monkeypatch, 1)
    inj = _Injector(monkeypatch, "read", errno.EIO, "/p0/a0/MANIFEST", limit=None)
    _arm_method(
        monkeypatch,
        swarm_publish.PublishScenario,
        "_await_receipts",
        inj,
        lambda s, *a: s._src is None,
    )
    # On its own paced clock the evaluator looks at 0, 50, 100, and 150 ms, and
    # the deadline at 200 ms ends its looks.
    params = {**_PUBLISH, "timeout_s": 0.2, "poll_interval_ms": 50}
    codes, record = run_ranks(
        "swarm.publish", tmp_path, params, 2, monkeypatch, own_clock=PacedClock
    )
    error = record["error"]
    first = "evaluator r1 publish p0/a0: read of <w>/attempts/p0/a0/MANIFEST raised EIO"
    assert (codes, error["kind"], error["rank"], inj.raised) == (
        [4, 4],
        "io_error",
        1,
        4,
    )
    assert _scrub(error["message"], tmp_path) == (
        f"publish faults: read EIO 4, first {first}; 1 of 2 reads, 1 of 2 receipts "
        "checked"
    )


@pytest.mark.parametrize("style", ["lock_replace", "link"])
@pytest.mark.parametrize("wrong", [True, False])
def test_state_read_with_a_close_estale_is_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, style: str, wrong: bool
) -> None:
    """An update read whose close raises ESTALE is still judged: wrong bytes fail
    the run as `verify_mismatch` naming the damaged read, and healthy bytes count
    as a judged read with no `no_estale` violation. The ESTALE counts as a storage
    error of the phase that no check judges, so it fails the run with `io_error`
    and follows a violation in its message."""
    name = "/k00000" + "/v000000000" * (style == "link")
    closing = _Injector(monkeypatch, "close", errno.ESTALE, name)
    garbler = _Garbler(monkeypatch, name, 1 if wrong else 0)
    for injector in (closing, garbler):
        _arm_method(
            monkeypatch,
            swarm_state.StateScenario,
            "run_phase",
            injector,
            lambda *a: True,
        )
    params = {"keys": 4, "ops_per_rank": 20, "placement": "same_node", "style": style}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    stale = next(s for s in record["semantics"] if s["property"] == "no_estale")
    doc = _raw(tmp_path, record, 0, "update")
    assert (closing.raised, garbler.flipped, doc["faults"]) == (
        1,
        int(wrong),
        {"close ESTALE": 1},
    )
    assert (stale["checked"], stale["violations"]) == (20, 0)
    faults = (
        "update faults: close ESTALE 1, first rank 0 key 0 op 0: close of "
        f"<w>/state{name} raised ESTALE; 20 of 20 reads checked"
    )
    message = _scrub(record["error"]["message"], tmp_path)
    if not wrong:
        assert (codes, record["error"]["kind"]) == ([4], "io_error")
        assert message == faults
        return
    prop = "atomic_replace" if style == "lock_replace" else "close_to_open"
    assert (codes, record["error"]["kind"]) == ([4], "verify_mismatch")
    assert message == (
        f"{prop} violated 1 of 20, first rank 0 op 0: <w>/state{name} holds a damaged "
        f"value, headers differ; {faults}"
    )


_AGENT_TREE = "agent 0 step 1 read <w>/shared/ws/d0000/f00000000"
_PUBLISH = {
    "placement": "same_node",
    "num_files": 2,
    "total_bytes": 4096,
    "attempts": 2,
    "duration_s": None,
    "timeout_s": 5,
    "cache": "as-is",
}
_CHECKOUT = {
    "readers": 1,
    "experiments_per_rank": 3,
    "num_files": 10,
    "total_bytes": 10000,
    "size_distribution": "fixed",
    "placement": "same_node",
}
_AGENT = {
    "num_files": 10,
    "total_bytes": 10000,
    "size_distribution": "fixed",
    "iterations": 3,
    "search_files": 2,
    "edit_files": 2,
    "peer_reads": 0,
    "keep": True,
}


@dataclass(frozen=True)
class CloseSite:
    """A read in a timed op whose close a test fails: the scenario, its params and
    ranks, the method and the call of it that `_arm_method` arms, and the end of
    the path that the close and a garbled read hit. `violated` is the check and
    the end of the example that wrong bytes show, None for a read that judges no
    bytes. `estale` starts the error of a run whose close raised ESTALE where a
    check counts that ESTALE, None where it fails the run as any close fault does.
    `phase` is the timed phase, `ops` its ops after the failed op left them, None
    where they vary with timing, and `raw` the rank and phase of the raw doc whose
    `faults` keep the close, None for a scenario whose record keeps it only in its
    error. `read` is the syscall that reads the bytes, None for a poll by `open`
    alone. `kind` is the error kind of a run whose close fault no check counts:
    `io_error` for a scenario that records the fault as a storage error of its
    phase, and `scenario_error` for one that fails the run in verify."""

    scenario: str
    params: dict[str, Any]
    ranks: int
    armed: tuple[Any, str, Callable[..., bool]]
    name: str
    violated: tuple[str, str] | None
    estale: str | None
    phase: str
    ops: int | None
    raw: tuple[int, str] | None
    read: str | None = "read"
    kind: str = "scenario_error"


_CLOSE_SITES = {
    "replace-file": CloseSite(
        "coord.replace",
        {"writers": 1, "files": 1, "replaces": 4, "unit": "file"},
        2,
        (coord.ReplaceScenario, "run_phase", lambda s, *a: not s._writer),
        "/f0",
        # The race with the writer decides which read gets the bad header.
        ("atomic_replace", "reader 1 <w>/f0: bad header on read "),
        None,
        "replace",
        None,
        (1, "replace"),
        kind="io_error",
    ),
    "replace-tree": CloseSite(
        "coord.replace",
        {"writers": 1, "files": 1, "replaces": 4, "unit": "tree"},
        2,
        (coord.ReplaceScenario, "run_phase", lambda s, *a: not s._writer),
        "/t0.CURRENT",
        ("atomic_replace", "reader 1 <w>/t0.CURRENT: mixed versions on read "),
        None,
        "replace",
        None,
        (1, "replace"),
        kind="io_error",
    ),
    "board-race": CloseSite(
        "swarm.board",
        {**_BOARD, "check": "digest", "publish": "replace"},
        2,
        (swarm_board.BoardScenario, "_race", lambda s, *a: s._own is None),
        "/boards/b0",
        # The race decides which read of r1 gets the torn bytes.
        ("atomic_replace", ": a torn file"),
        None,
        "race",
        None,
        (1, "race"),
        kind="io_error",
    ),
    "board-visibility": CloseSite(
        "swarm.board",
        {**_BOARD, "check": "digest", "publish": "replace"},
        2,
        (swarm_board.BoardScenario, "_visibility", lambda s, *a: s._own is None),
        "/boards/b0",
        (
            "close_to_open",
            "reader r1 board <w>/boards/b0 round 0: read a torn file, published 1",
        ),
        None,
        "visibility",
        2,
        (1, "visibility"),
        kind="io_error",
    ),
    "checkout": CloseSite(
        "swarm.checkout",
        _CHECKOUT,
        2,
        (swarm_checkout.CheckoutScenario, "_read", lambda s, *a: s._lock is None),
        "/exp/r0-0/agents/l0",
        ("close_to_open", "<w>/exp/r0-0/agents/l0 is short or wrong"),
        None,
        "read",
        2,
        (1, "read"),
        kind="io_error",
    ),
    "state": CloseSite(
        "swarm.state",
        {"keys": 4, "ops_per_rank": 20, "placement": "same_node"},
        1,
        (swarm_state.StateScenario, "run_phase", lambda *a: True),
        "/k00000",
        ("atomic_replace", "<w>/state/k00000 holds a damaged value, headers differ"),
        None,
        "update",
        19,
        (0, "update"),
        kind="io_error",
    ),
    "publish": CloseSite(
        "swarm.publish",
        _PUBLISH,
        2,
        (swarm_publish.PublishScenario, "_evaluate", lambda s, *a: s._src is None),
        "/p0/a0/MANIFEST",
        (
            "close_to_open",
            (
                "evaluator r1 evaluate p0/a0: <w>/attempts/p0/a0/MANIFEST differs "
                "from the published receipt"
            ),
        ),
        None,
        "evaluate",
        1,
        (1, "evaluate"),
        # A check of the phase counts the close, so the run fails in the phase.
        kind="io_error",
    ),
    "visibility": CloseSite(
        "coord.visibility",
        {"rounds": 4, "pairing": "same_node", "poll": "open", "duration_s": None},
        2,
        (
            coord.VisibilityScenario,
            "run_phase",
            lambda s, *a: s._seat.role == "partner",
        ),
        "/n1",
        None,
        None,
        "visibility",
        3,
        (1, "visibility"),
        None,
        "io_error",
    ),
    "pingpong": CloseSite(
        "coord.pingpong",
        {"rounds": 6, "pairing": "same_node"},
        2,
        (coord.PingPongScenario, "run_phase", lambda s, *a: s._pair.initiator),
        "/ack",
        # The garbled byte is the low byte of round 0 or 1, as the ack held then.
        ("close_to_open", " at <w>/pair0/ack"),
        None,
        "pingpong",
        5,
        (0, "pingpong"),
        "pread",
        "io_error",
    ),
    "agent-tree": CloseSite(
        "agent.session",
        {**_AGENT, "search": "scan", "share": "tree"},
        1,
        (agent, "_step", lambda p, env, s, *a: s == 1),
        "/shared/ws/d0000/f00000000",
        ("atomic_replace", f"{_AGENT_TREE}: 1000 bytes of no whole version (blake2b)"),
        # A local mount promises no_estale, which the close's ESTALE breaks.
        f"no_estale violated 1 of 60, first {_AGENT_TREE}: close raised ESTALE",
        "steady",
        2,
        None,
        kind="io_error",
    ),
}


@pytest.mark.parametrize(
    ("site", "wrong"),
    [
        pytest.param(
            site,
            wrong,
            id=f"{site}-{'wrong' if wrong else 'healthy'}",
            marks=[
                pytest.mark.skipif(shutil.which("git") is None, reason="no git"),
                pytest.mark.integration,
            ]
            if site == "checkout"
            else [],
        )
        for site, found in _CLOSE_SITES.items()
        for wrong in (False, True)[: 1 + (found.violated is not None)]
    ],
)
@pytest.mark.parametrize(
    "close", [errno.ESTALE, errno.ENOENT, errno.EIO], ids=errno.errorcode.get
)
def test_close_fault_fails_its_op_and_is_no_missing_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    site: str,
    wrong: bool,
    close: int,
) -> None:
    """A close that fails after a read in a timed op fails that op, so the op
    counts once in its phase's `errno_counts` and in neither `ops` nor `latency`,
    and the close counts as its own storage error, named `close <errno>`. It is
    never a missing name: the bytes the read got are still judged, so wrong bytes
    fail the run as `verify_mismatch` with the violation they show. Healthy bytes
    leave every check unviolated but `no_estale` where a close's ESTALE counts,
    and every other close fault, which no check judges, ESTALE included, fails
    the run on every rank with the site's `kind`. Its `checkout-healthy` and
    `checkout-wrong` cases run with the integration tests, since its
    `EIO-checkout-healthy`, `EIO-checkout-wrong`, and `ESTALE-checkout-healthy` cases
    start git children and took 1.5 s or more in each of two local 2-CPU runs."""
    found = _CLOSE_SITES[site]
    owner, method, when = found.armed
    name = errno.errorcode[close]
    closing = _Injector(monkeypatch, "close", close, found.name)
    _arm_method(monkeypatch, owner, method, closing, when)
    garbler = _Garbler(monkeypatch, found.name, 1 if wrong else 0)
    _arm_method(monkeypatch, owner, method, garbler, when)
    codes, record = run_ranks(
        found.scenario, tmp_path, found.params, found.ranks, monkeypatch
    )
    examples = {
        s["property"]: _scrub(s["example"], tmp_path)
        for s in record["semantics"]
        if s["violations"]
    }
    error = record["error"]
    message = "" if error is None else _scrub(error["message"], tmp_path)
    phase = next(p for p in record["phases"] if p["name"] == found.phase)
    assert (closing.raised, garbler.flipped) == (1, int(wrong))
    assert phase["errno_counts"] == {name: 1}
    assert phase["latency"]["n"] == phase["ops"]
    if found.ops is not None:
        assert phase["ops"] == found.ops
    if found.raw is not None:
        rank, raw = found.raw
        faults = _raw(tmp_path, record, rank, raw)["faults"]
        assert {k: n for k, n in faults.items() if k.startswith("close ")} == {
            f"close {name}": 1
        }
    # No check reads the close as a missing name or file.
    assert [e for p, e in examples.items() if p != "no_estale" and "close" in e] == []
    if wrong:
        assert found.violated is not None
        prop, example = found.violated
        assert (set(codes), error["kind"], prop in examples) == (
            {4},
            "verify_mismatch",
            True,
        )
        assert example in examples[prop], examples[prop]
        # A close's ESTALE that a check counts stays in that check's example.
        named = rf"close {name} 1|close of \S+ raised {name}|close raised {name}"
        counted = close == errno.ESTALE and found.estale is not None
        shown = examples.get("no_estale", "") if counted else message
        assert re.search(named, shown), (message, examples)
    elif close == errno.ESTALE and found.estale is not None:
        assert (set(codes), message.startswith(found.estale)) == ({4}, True), message
    else:
        assert (set(codes), error["kind"], examples) == ({4}, found.kind, {})
        assert f"close {name} 1" in message, message


@pytest.mark.parametrize(
    "site",
    [
        pytest.param(
            site,
            marks=[
                pytest.mark.skipif(shutil.which("git") is None, reason="no git"),
                pytest.mark.integration,
            ]
            if site == "checkout"
            else [],
        )
        for site, found in _CLOSE_SITES.items()
        if found.read is not None
    ],
)
def test_read_fault_keeps_its_close_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: str
) -> None:
    """A read that raised ESTALE, an errno each reader expects, and whose close
    then raised EIO keeps both: the raw doc counts the read's ESTALE and the
    close's EIO, and the EIO, which no check judges, fails the run on every
    rank. Its `checkout` case starts git children and took 1.5 s or more in each of
    two local 2-CPU runs, so it runs with the integration tests."""
    found = _CLOSE_SITES[site]
    owner, method, when = found.armed
    assert found.read is not None
    reading = _Injector(monkeypatch, found.read, errno.ESTALE, found.name)
    closing = _Injector(
        monkeypatch, "close", errno.EIO, found.name, lambda p: reading.raised > 0
    )
    for injector in (reading, closing):
        _arm_method(monkeypatch, owner, method, injector, when)
    codes, record = run_ranks(
        found.scenario, tmp_path, found.params, found.ranks, monkeypatch
    )
    message = _scrub(record["error"]["message"], tmp_path)
    assert (reading.raised, closing.raised, set(codes)) == (1, 1, {4})
    assert "close EIO 1" in message, message
    if found.raw is not None:
        rank, raw = found.raw
        faults = _raw(tmp_path, record, rank, raw)["faults"]
        assert (faults.get(f"{found.read} ESTALE"), faults.get("close EIO")) == (1, 1)


_PRIVATE_READ = "agent 0 step 1 read <run>/rank0/ws/d0000/{}: {} raised {}"


@pytest.mark.parametrize(
    ("search", "read", "close", "kind", "message"),
    [
        (
            "pick",
            errno.ESTALE,
            errno.EIO,
            "io_error",
            _PRIVATE_READ.format("f00000009", "read", "ESTALE")
            + "; close of <run>/rank0/ws/d0000/f00000009 raised EIO",
        ),
        (
            "pick",
            errno.ESTALE,
            None,
            "scenario_error",
            _PRIVATE_READ.format("f00000009", "read", "ESTALE"),
        ),
        (
            "pick",
            None,
            errno.EIO,
            "scenario_error",
            _PRIVATE_READ.format("f00000009", "close", "EIO"),
        ),
        (
            "scan",
            errno.ESTALE,
            errno.EIO,
            "io_error",
            _PRIVATE_READ.format("f00000009", "read", "ESTALE")
            + "; close of <run>/rank0/ws/d0000/f00000009 raised EIO",
        ),
        ("pick", None, None, None, None),
    ],
)
def test_private_read_fault_keeps_its_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    search: str,
    read: int | None,
    close: int | None,
    kind: str | None,
    message: str | None,
) -> None:
    """A read of a file of an agent's private tree, which no check judges, fails
    the run at once, by a pick or a scan. A close of that file that fails after
    the read follows it in the run's error, which is then an `io_error`."""
    name = "/rank0/ws/d0000/f00000009"
    injectors = []
    if read is not None:
        injectors.append(_Injector(monkeypatch, "read", read, name))
    if close is not None:
        injectors.append(_Injector(monkeypatch, "close", close, name))
    for injector in injectors:
        _arm_method(monkeypatch, agent, "_step", injector, lambda p, e, s, *a: s == 1)
    params = {**_AGENT, "share": "private", "search": search}
    codes, record = run_ranks("agent.session", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    run = f"{tmp_path}/prism-agent/{record['run_id']}"
    got = error and (error["kind"], error["message"].replace(run, "<run>"))
    assert [i.raised for i in injectors] == [1] * len(injectors)
    assert (codes, got) == ([0] if kind is None else [4], kind and (kind, message))


@pytest.mark.parametrize(
    ("wrong", "close"),
    [(True, True), (True, False), (False, True), (False, False)],
    ids=["wrong-close", "wrong", "close", "healthy"],
)
def test_garbled_publish_count_keeps_its_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong: bool, close: bool
) -> None:
    """Under a stonewall the evaluator reads each publisher's count file. A read
    of it that comes back garbled is read again at the next pass, and an EIO of
    the close after that read counts in the evaluator's faults and fails the run
    on every rank."""
    name = "/published/p0"
    publish_before_looks(monkeypatch, 1)
    closing = _Injector(monkeypatch, "close", errno.EIO, name)
    garbler = _Garbler(monkeypatch, name, 1)
    for armed, on in ((closing, close), (garbler, wrong)):
        if on:
            _arm_method(
                monkeypatch,
                swarm_publish.PublishScenario,
                "_await_receipts",
                armed,
                lambda s, *a: s._src is None,
            )
    params = {**_PUBLISH, "duration_s": 0.05}
    codes, record = run_ranks("swarm.publish", tmp_path, params, 2, monkeypatch)
    error = record["error"]
    message = error and _scrub(error["message"], tmp_path)
    assert (closing.raised, garbler.flipped) == (int(close), int(wrong))
    counted = (
        "publish faults: close EIO 1, first evaluator r1 publish count of p0: "
        "close of <w>/published/p0 raised EIO; "
    )
    assert (codes, error and error["kind"]) == (
        [4, 4] if close else [0, 0],
        "io_error" if close else None,
    )
    # The stonewall decides how many attempts the publisher made, and the reread
    # of each judges it.
    tail = r"(\d+) of \1 reads, (\d+) of \2 receipts checked"
    assert not close or re.fullmatch(re.escape(counted) + tail, message), message


def test_held_race_keeps_the_close_of_a_dropped_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `check=held` race read whose `pread` raised ESTALE drops the held fd, and
    a close of it that raised EIO counts in the race doc and fails the run on
    every rank."""
    reading = _Injector(monkeypatch, "pread", errno.ESTALE, "/boards/b0")
    closing = _Injector(
        monkeypatch, "close", errno.EIO, "/boards/b0", lambda p: reading.raised > 0
    )
    for injector in (reading, closing):
        _arm_method(
            monkeypatch,
            swarm_board.BoardScenario,
            "_race_held",
            injector,
            lambda s, *a: s._own is None,
        )
    params = {**_BOARD, "check": "held", "publish": "append"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    doc = _raw(tmp_path, record, 1, "race")
    assert (reading.raised, closing.raised, codes) == (1, 1, [4, 4])
    assert doc["faults"] == {"close EIO": 1, "pread ESTALE": 1}
    assert record["error"]["kind"] == "io_error"


def test_held_board_close_after_the_window_keeps_the_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A held board fd that closes after the window with EIO, after the reader
    read a torn generation through it, counts in the phase's doc, and the torn
    read is still judged, so every rank fails as `verify_mismatch` with the close
    in its message."""
    garbler = _Garbler(monkeypatch, "/boards/b0", 1)
    _arm_method(
        monkeypatch,
        swarm_board.BoardScenario,
        "_visibility",
        garbler,
        lambda s, *a: s._own is None,
    )
    closing = _Injector(monkeypatch, "close", errno.EIO, "/boards/b0")
    _arm_method(
        monkeypatch, runner, "drain_deferred", closing, lambda c, *a: c.rank.rank == 1
    )
    params = {**_BOARD, "check": "held", "publish": "append"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    error = record["error"]
    doc = _raw(tmp_path, record, 1, "visibility")
    violated = [s["property"] for s in record["semantics"] if s["violations"]]
    assert (garbler.flipped, closing.raised, codes) == (1, 1, [4, 4])
    assert (error["kind"], doc["faults"]) == ("verify_mismatch", {"close EIO": 1})
    assert violated != [] and "close EIO 1" in error["message"], error


def test_tree_retry_with_a_failed_close_is_a_failed_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The injected ENOENT of the reader's first open of a version file, the first
    file of version 0, is a retry, no op, since the round that writes version 2
    removes version 0 under `keep_versions` 1. The writer starts its rounds only
    after that read, and the reader's next read starts only after round 2, so no
    later read opens that file or names a version below 2, and the retry stands.
    The close of that read's pointer raised EIO, so the op fails under the
    close's errno: it counts in `errno_counts`, and the run fails on both ranks
    with `io_error` naming the close, of the reads that `atomic_replace` checked
    in the phase, every op."""
    case = _case(iter(_replace_cases()), "replace-tree-version-open-ENOENT")
    params = {**case.params, "keep_versions": 1}
    inj = _arm(dataclasses.replace(case, params=params), monkeypatch)
    closing = _Injector(monkeypatch, "close", errno.EIO, "/t0.CURRENT")
    _arm_method(
        monkeypatch,
        coord.ReplaceScenario,
        "run_phase",
        closing,
        lambda s, *a: not s._writer,
    )
    real_op, real_write = coord.ReplaceScenario._tree_op, coord.ReplaceScenario._write
    reads = itertools.count(1)
    read_once, round_2 = threading.Event(), threading.Event()

    def tree_op(self: coord.ReplaceScenario, *args: Any) -> Any:
        n = next(reads)
        if n == 2:
            assert round_2.wait(HANG_S)
        got = real_op(self, *args)
        if n == 1:
            read_once.set()
        return got

    def write(
        self: coord.ReplaceScenario, ctx: Any, params: Any, i: int, v: int
    ) -> None:
        if v == 1:
            assert read_once.wait(HANG_S)
        real_write(self, ctx, params, i, v)
        if v == 2:
            round_2.set()

    monkeypatch.setattr(coord.ReplaceScenario, "_tree_op", tree_op)
    monkeypatch.setattr(coord.ReplaceScenario, "_write", write)
    codes, record = run_ranks(case.scenario, tmp_path, params, 2, monkeypatch)
    phase = next(p for p in record["phases"] if p["name"] == "replace")
    w = f"{tmp_path}/prism-{record['run_id']}"
    ops = phase["ops"]
    message = (
        "replace faults: close EIO 1, first reader r1 t0 read 1: close of "
        f"{w}/t0.CURRENT raised EIO; {ops} of {ops} reads checked"
    )
    assert (inj.raised, closing.raised, codes, phase["errno_counts"]) == (
        1,
        1,
        [4, 4],
        {"EIO": 1},
    )
    assert record["error"] == {
        "kind": "io_error",
        "message": message,
        "rank": 1,
        "capability": None,
    }


class _ClosesWithEIO:
    """An fsspec file of `path` whose close raises EIO after it closes, and whose
    `readinto` raises EIO when `read` is set."""

    def __init__(self, f: Any, path: str, read: bool) -> None:
        self.f, self.path, self.read = f, path, read

    def readinto(self, view: memoryview) -> int:
        if self.read:
            raise OSError(errno.EIO, "injected", self.path)
        return int(self.f.readinto(view))

    def close(self) -> None:
        self.f.close()
        raise OSError(errno.EIO, "injected", self.path)


@pytest.mark.parametrize("api", ["posix", "fsspec"])
@pytest.mark.parametrize("case", ["whole", "read-EIO", "short"])
def test_data_read_close_fault_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api: str, case: str
) -> None:
    """A `data.read` op whose close raised EIO fails the run as `io_error` naming
    the close and its file, after a read that got every byte, and after the
    words of a read that raised EIO, which ends the op. After a short read, the
    close fault follows the `verify_mismatch` as an `io_error` note."""
    read = case == "read-EIO"
    name = "/f0-s65536.bin"
    if api == "posix":
        injectors = [_Injector(monkeypatch, "read", errno.EIO, name)] if read else []
        injectors.append(_Injector(monkeypatch, "close", errno.EIO, name))
        for injector in injectors:
            _arm_method(
                monkeypatch, data.DataRead, "run_phase", injector, lambda *a: True
            )
    else:
        real = api_module.local_fsspec
        wrapped: list[str] = []

        def local_fsspec() -> Any:
            fs = real()

            def fs_open(path: str, *args: Any) -> Any:
                f = fs.open(path, *args)
                if not path.endswith(name) or wrapped:
                    return f
                wrapped.append(path)
                return _ClosesWithEIO(f, path, read)

            return SimpleNamespace(open=fs_open)

        monkeypatch.setattr(data, "local_fsspec", local_fsspec)
    if case == "short":
        run_phase = data.DataRead.run_phase

        def cut_then_read(
            self: data.DataRead,
            phase: PhaseSpec,
            ctx: RunContext,
            params: data.DataReadParams,
            rec: measure.Recorder,
        ) -> None:
            root = tmp_path / f"prism-data-{ctx.run_id}"
            os.truncate(root / "d0/f0-s65536.bin", 32768)
            run_phase(self, phase, ctx, params, rec)

        monkeypatch.setattr(data.DataRead, "run_phase", cut_then_read)
    params = {"duration_s": None, "file_size": ["64KiB"], "files_per_rank": 2}
    codes, record = run_ranks(
        "data.read", tmp_path, {**params, "api": api}, 1, monkeypatch
    )
    if case == "short":
        p = tmp_path / f"prism-data-{record['run_id']}" / "d0/f0-s65536.bin"
        assert codes == [4]
        assert record["error"] == {
            "kind": "verify_mismatch",
            "message": (
                f"{p} gave 32768 of 65536 bytes; rank 0 also failed, io_error: "
                f"close of {p} raised EIO"
            ),
            "rank": 0,
            "capability": None,
        }
        return
    error = record["error"]
    close = r"close of \S+/f0-s65536\.bin raised EIO"
    assert (codes, error["kind"]) == ([4], "io_error")
    want = rf".*injected.*; {close}" if read else close
    assert re.fullmatch(want, error["message"]), error


def _fail_fdopen_read(
    mp: pytest.MonkeyPatch,
    name: str,
    armed: Callable[[], bool],
    *,
    code: int = errno.EIO,
) -> list[str]:
    """Make the first `read` of the file object of the first `os.fdopen` of a file
    whose path ends in `name`, while `armed` holds, raise `OSError(code)`, EIO by
    default, as a storage error that a retry would not meet, and return the list
    that gets its path."""
    real = os.fdopen
    wrapped: list[str] = []

    def fdopen(fd: int, *args: Any, **kw: Any) -> Any:
        f = real(fd, *args, **kw)
        path = os.readlink(f"/proc/self/fd/{fd}")
        if not path.endswith(name) or wrapped or not armed():
            return f
        wrapped.append(path)
        real_read = f.read

        def read(*args: Any) -> bytes:
            if len(wrapped) == 1:
                wrapped.append("raised")
                raise OSError(code, "injected", path)
            return bytes(real_read(*args))

        f.read = read
        return f

    mp.setattr(os, "fdopen", fdopen)
    return wrapped


@pytest.mark.parametrize("code", [errno.EIO, errno.ENOENT], ids=errno.errorcode.get)
def test_untar_verify_archive_read_fault_leaves_archive_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """A verify read fault of an open archive leaves the archive unread.
    Verify still checks the extracted files.
    """
    verify = workflow.UntarScenario.verify
    wrapped: list[str] = []

    def verify_with_fault(
        self: workflow.UntarScenario,
        ctx: VerifyContext,
        params: workflow.WorkflowParams,
    ) -> None:
        nonlocal wrapped
        with monkeypatch.context() as planted:
            wrapped = _fail_fdopen_read(
                planted, "/rank0/archive.tar", lambda: True, code=code
            )
            verify(self, ctx, params)

    monkeypatch.setattr(workflow.UntarScenario, "verify", verify_with_fault)
    exit_code, record = run_workflow(
        tmp_path,
        "workflow.untar",
        {"events": 1, "num_files": 20, "total_bytes": "64KiB"},
    )
    archive = run_dir(tmp_path, record) / "rank0" / "archive.tar"
    assert (wrapped, exit_code, record["status"]) == (
        [str(archive), "raised"],
        4,
        "failed",
    )
    assert [phase["name"] for phase in record["phases"]] == ["untar"]
    assert record["error"]["kind"] == "scenario_error"
    name = errno.errorcode[code]
    assert record["error"]["message"] == (
        f"verify faults: read {name} 1, first verify: read of {archive} raised {name}; "
        "0 of 1 archives, 20 of 20 files checked"
    )


_FILE_OBJECT_SITES = {
    "tar-gz": (
        "workflow.tar",
        {"events": 1, "num_files": 4, "total_bytes": "16KiB", "compression": "gz"},
        workflow.TarScenario,
        "/d0000/f00000000",
    ),
    "untar": (
        "workflow.untar",
        {"events": 1, "num_files": 4, "total_bytes": "16KiB"},
        workflow.UntarScenario,
        "/archive.tar",
    ),
    "torch-load": (
        "checkpoint.torch_load",
        {"device": "cpu", "events": 1, "target_bytes": "1MiB"},
        checkpoint.TorchLoadScenario,
        ".pt",
    ),
    "stat-hot": (
        "metadata.stat",
        {"hot": True, "layout": "shared", "files_per_rank": 4},
        metadata.StatScenario,
        "/hot",
    ),
}


@pytest.mark.parametrize(
    ("site", "read"),
    [
        (site, read)
        for site in _FILE_OBJECT_SITES
        for read in (False, True)[: 1 + (site != "stat-hot")]
    ],
    ids=lambda v: v if isinstance(v, str) else ("read-EIO" if v else "whole"),
)
def test_file_object_close_fault_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: str, read: bool
) -> None:
    """A timed op that reads through a file object over an fd it opened, the gzip
    archive's tree files of `workflow.tar`, the archive of `workflow.untar`, the
    checkpoint of `checkpoint.torch_load`, or the hot file of `metadata.stat`,
    closes that fd itself. A close that raised EIO on rank 1 fails that op, so
    rank 1's recorder credits no op of the phase and the record keeps no phase of
    it, and fails the run on every rank as `io_error` naming the close and its
    file, after a whole read, and after the words of a read that raised EIO,
    which ends the op."""
    scenario, params, owner, name = _FILE_OBJECT_SITES[site]
    if owner is checkpoint.TorchLoadScenario:
        pytest.importorskip("torch")
    closing = _Injector(monkeypatch, "close", errno.EIO, name)

    def armed() -> bool:
        return bool(getattr(closing.armed, "on", False))

    wrapped = _fail_fdopen_read(monkeypatch, name, armed) if read else []
    _arm_method(
        monkeypatch, owner, "run_phase", closing, lambda s, p, c, *a: c.rank.rank == 1
    )
    credited: list[int] = []
    record_op = measure.Recorder._record

    def credit(self: measure.Recorder, *args: Any) -> None:
        if armed():
            credited.append(args[2])
        record_op(self, *args)

    monkeypatch.setattr(measure.Recorder, "_record", credit)
    codes, record = run_ranks(scenario, tmp_path, params, 2, monkeypatch)
    error = record["error"]
    close = rf"close of \S+{re.escape(name)} raised EIO"
    assert (closing.raised, len(wrapped), codes) == (1, 2 * read, [4, 4])
    assert (credited, record["status"], record["phases"]) == ([], "failed", [])
    assert (error["rank"], error["kind"]) == (1, "io_error")
    want = rf".*injected.*; {close}" if read else close
    assert re.fullmatch(want, error["message"]), error


_ARCHIVE_READS: dict[
    str, tuple[str, dict[str, Any], int, tuple[object, str, Callable[..., bool]], str]
] = {
    "untar": (
        "workflow.untar",
        {"events": 1, "num_files": 4, "total_bytes": "16KiB"},
        2,
        (workflow.UntarScenario, "run_phase", lambda s, p, c, *a: c.rank.rank == 1),
        "/archive.tar",
    ),
    "agent-untar": (
        "agent.session",
        {**_AGENT, "start_method": "untar"},
        1,
        (agent.AgentSession, "_start", lambda s, c, *a: True),
        "/source.tar",
    ),
    "verify-tar": (
        "workflow.tar",
        {"events": 1, "num_files": 4, "total_bytes": "16KiB"},
        2,
        (workflow.TarScenario, "verify", lambda s, c, *a: c.rank.rank == 1),
        "/archive-0.tar",
    ),
    "verify-tar-gz": (
        "workflow.tar",
        {"events": 1, "num_files": 4, "total_bytes": "16KiB", "compression": "gz"},
        2,
        (workflow.TarScenario, "verify", lambda s, c, *a: c.rank.rank == 1),
        "/archive-0.tar.gz",
    ),
}


@pytest.mark.parametrize("close", [None, errno.EIO], ids=["closed", "close-EIO"])
@pytest.mark.parametrize("site", _ARCHIVE_READS)
def test_archive_read_error_is_a_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: str, close: int | None
) -> None:
    """A read of a tar archive that raised EIO once, the first read of an untar
    op, of an `agent.session` untar start, or of `workflow.tar` verify, plain or
    gzip, is a storage error, never a sign that the archive has another format,
    which tarfile's format detection would try next and read whole. It fails the
    run on every rank as `scenario_error` naming the read, or as `io_error` when a
    close then failed after it, naming both, and never as `verify_mismatch`."""
    scenario, params, ranks, (owner, method, when), name = _ARCHIVE_READS[site]
    closing = _Injector(
        monkeypatch, "close", errno.EIO, name, limit=0 if close is None else 1
    )

    def armed() -> bool:
        return bool(getattr(closing.armed, "on", False))

    wrapped = _fail_fdopen_read(monkeypatch, name, armed)
    _arm_method(monkeypatch, owner, method, closing, when)
    codes, record = run_ranks(scenario, tmp_path, params, ranks, monkeypatch)
    error = record["error"]
    message = _scrub(error["message"], tmp_path)
    assert (len(wrapped), closing.raised, set(codes)) == (2, int(bool(close)), {4})
    storage = close and method != "verify"
    assert error["kind"] == ("io_error" if storage else "scenario_error"), error
    path = re.escape(_scrub(wrapped[0], tmp_path))
    if method == "verify":
        read = f"read of {path} raised EIO"
        counts, first = (
            ("close EIO 1, read EIO 1", f"close of {path} raised EIO")
            if close
            else ("read EIO 1", read)
        )
        want = (
            f"verify faults: {counts}, first verify: {first}; 0 of 1 archives checked"
        )
    else:
        want = rf"\[Errno 5\] injected: '{path}'"
        if close:
            want += f"; close of {path} raised EIO"
    assert re.fullmatch(want, message), message


@pytest.mark.parametrize(
    ("scenario", "params", "owner", "name"),
    [
        (
            "data.read",
            {"duration_s": None, "file_size": ["64KiB"], "files_per_rank": 2},
            data.DataRead,
            "prism-dataset.json",
        ),
        (
            "metadata.list",
            {"scan_rate": 10, "duration_s": 0.2, "entries_per_dir": 3, "dirs": 2},
            metadata.ListScenario,
            "prism-list-dataset.json",
        ),
    ],
)
def test_manifest_close_enoent_is_no_missing_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    owner: object,
    name: str,
) -> None:
    """A kept dataset's manifest whose read got every byte and whose close then
    raised ENOENT is no missing manifest: setup fails the run as `io_error` naming
    the close, and the manifest keeps the counts of the run that wrote it."""
    params = {**params, "dataset_dir": "ds"}
    assert run_ranks(scenario, tmp_path, params, 1, monkeypatch)[0] == [0]
    shutil.rmtree(tmp_path / "out")
    [manifest] = tmp_path.glob(f"ds/**/{name}")
    kept = manifest.read_bytes()
    closing = _Injector(monkeypatch, "close", errno.ENOENT, f"/{name}")
    _arm_method(monkeypatch, owner, "setup", closing, lambda *a: True)
    codes, record = run_ranks(scenario, tmp_path, params, 1, monkeypatch)
    error = record["error"]
    assert (closing.raised, codes, error["kind"]) == (1, [4], "io_error")
    assert error["message"] == f"close of {manifest} raised ENOENT", error
    assert manifest.read_bytes() == kept


@pytest.mark.parametrize(
    ("phase", "judged"),
    [("publish", "1 of 1"), ("evaluate", "1 of 2")],
    ids=["publish", "evaluate"],
)
@pytest.mark.parametrize(
    ("change", "failure", "read_bytes", "reads"),
    [
        pytest.param(None, None, 148, {"read": 1}, id="whole"),
        pytest.param("flip", "EMFILE", 148, {"read": 1}, id="wrong-close-emfile"),
        pytest.param("short", "EMFILE", 5, {"read": 1}, id="short-close-emfile"),
        pytest.param("flip", "SIGTERM", 148, {"read": 1}, id="wrong-close-terminated"),
        pytest.param(None, "SIGTERM", 148, {}, id="matching-close-terminated"),
    ],
)
def test_publish_keeps_a_whole_manifest_mismatch_when_close_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    judged: str,
    change: Literal["flip", "short"] | None,
    failure: str | None,
    read_bytes: int,
    reads: dict[str, int],
) -> None:
    """A MANIFEST read reaches EOF before close raises. A mismatch stays judged
    in either phase, including a short read of bytes the receipt starts with.
    The close error still propagates."""
    _, _, evaluator, ctx, params = _one_attempt(tmp_path, monkeypatch)
    if phase == "evaluate":
        _phase(evaluator, ctx, params, "publish")
    manifest = f"{ctx.workdir}/attempts/p0/a0/MANIFEST"
    if change == "flip":
        _flip(manifest, 0)
    elif change == "short":
        os.truncate(manifest, 5)
    fs = _fake(monkeypatch, ctx.workdir)
    real_close = fs.os.close

    def close(fd: int) -> None:
        path = fs.fds[fd].path
        real_close(fd)
        if path == manifest:
            if failure == "SIGTERM":
                raise Terminated()
            if failure == "EMFILE":
                raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))

    monkeypatch.setattr(fs.os, "close", close)

    def run() -> None:
        _phase(evaluator, ctx, params, phase)

    if failure == "SIGTERM":
        with pytest.raises(Terminated):
            run()
        got = _outcome(ctx, lambda: None)
    else:
        got = _outcome(ctx, run)
    expected = None
    if change is not None:
        message = (
            f"close_to_open violated {judged}, first evaluator r1 {phase} p0/a0: "
            f"{manifest} differs from the published receipt"
        )
        if failure == "EMFILE":
            message += f"; rank 1 also failed, scenario_error: close of {manifest} {EMFILE_WORDS}"
        expected = ("verify_mismatch", 1, message)
    assert (None if got is None else (got.kind, got.rank, got.message)) == expected
    assert _reads(ctx, phase, "reads") == reads
    assert [(c.op, c.nbytes) for c in fs.calls if c.path == manifest][:4] == [
        ("open", 0),
        ("read", read_bytes),
        ("read", 0),
        ("close", 0),
    ]
    if failure is None:
        assert _outcome(ctx, lambda: evaluator.verify(ctx, params)) is None


@pytest.mark.parametrize(
    ("plan", "counts"),
    [
        pytest.param([], {}, id="whole"),
        pytest.param([None, "ENOENT"], {"read ENOENT": 1}, id="read-enoent"),
        pytest.param([None, "EIO"], {"read EIO": 1}, id="read-eio"),
    ],
)
def test_publish_evaluate_current_read_fault_goes_to_close_to_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plan: list[str | None],
    counts: dict[str, int],
) -> None:
    """After CURRENT opens, a failed read counts in evaluate and close_to_open.
    The visibility check judges the earlier publish look and has no fault."""
    _, _, evaluator, ctx, params = _one_attempt(tmp_path, monkeypatch, payload="blob")
    _phase(evaluator, ctx, params, "publish")
    fs = _fake(monkeypatch, ctx.workdir)
    _plant(monkeypatch, fs, "read", "/p0/CURRENT", plan)
    _phase(evaluator, ctx, params, "evaluate")
    evaluator.verify(ctx, params)
    assert (
        ctx.raw_docs["evaluate"]["faults"],
        _faults_of(ctx, "close_to_open"),
        _faults_of(ctx, "visible_within_timeout"),
    ) == (counts, counts, {})


def test_copy_close_after_a_failed_read_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `workflow.copy_tree` copy whose read raised EIO and whose source close then
    raised EIO fails the run as `io_error` naming the read and the close."""
    name = "/d0000/f00000000"
    reading = _Injector(monkeypatch, "read", errno.EIO, name)
    closing = _Injector(
        monkeypatch, "close", errno.EIO, name, lambda p: reading.raised > 0
    )
    for injector in (reading, closing):
        _arm_method(
            monkeypatch,
            workflow.CopyTreeScenario,
            "run_phase",
            injector,
            lambda s, p, c, *a: c.rank.rank == 1,
        )
    params = {"events": 1, "num_files": 4, "total_bytes": "16KiB"}
    codes, record = run_ranks("workflow.copy_tree", tmp_path, params, 2, monkeypatch)
    error = record["error"]
    path = r"\S+/d0000/f00000000"
    assert (reading.raised, closing.raised, codes) == (1, 1, [4, 4])
    assert error["kind"] == "io_error"
    want = rf"\[Errno 5\] injected: '{path}'; close of {path} raised EIO"
    assert re.fullmatch(want, error["message"]), error


def test_forked_agent_close_fault_fails_its_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An agent process that closes the fds it deferred in a phase and meets a close
    EIO tells the rank, which fails that phase as `io_error` naming each agent
    whose close failed and its file, as the rank's own deferred closes do, so the
    record keeps no phase it ended."""
    closing = _Injector(monkeypatch, "close", errno.EIO, ".log")
    fork = agent.AgentSession._fork_agents

    def armed_fork(self: agent.AgentSession, *args: Any) -> None:
        # Each agent process inherits the armed flag of the thread that forks it.
        with closing.on(True):
            fork(self, *args)

    monkeypatch.setattr(agent.AgentSession, "_fork_agents", armed_fork)
    params = {**_AGENT, "agents_per_rank": 2, "durability": "none"}
    codes, record = run_ranks("agent.session", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    assert (codes, error["kind"]) == ([4], "io_error"), error
    want = (
        r"agent 0: close of \S+/r00000\.log raised EIO; "
        r"agent 1: close of \S+/r00001\.log raised EIO"
    )
    assert re.fullmatch(want, error["message"]), error
    assert [p["name"] for p in record["phases"]] == ["startup"]


@pytest.mark.parametrize("cache_policy", ["as-is", "cold", "warm"])
def test_residency_map_close_fault_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache_policy: str
) -> None:
    """A close that fails after the shared map that measures a file's residency
    is a storage error of the file, not an unknown residency: under every cache
    policy it fails the run as `io_error` naming the close, as a close fault
    behind another fault does."""
    closing = _Injector(monkeypatch, "close", errno.EIO, "/f0-s65536.bin")
    _arm_method(monkeypatch, cache, "_map_shared", closing, lambda *a: True)
    params = {
        "duration_s": None,
        "file_size": ["64KiB"],
        "files_per_rank": 2,
        "cache": cache_policy,
    }
    codes, record = run_ranks("data.read", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    assert (closing.raised, codes, error["kind"]) == (1, [4], "io_error")
    assert re.fullmatch(
        r"cache preparation: close of \S+/f0-s65536\.bin raised EIO", error["message"]
    ), error


_NO_FDS = (
    "raised EMFILE: the client ran out of file descriptors, a client limit and not "
    "a storage error; raise RLIMIT_NOFILE or fs.file-max"
)


@pytest.mark.parametrize(
    ("policy", "call", "syscall"),
    [
        (CachePolicy.COLD, "posix_fadvise", "fadvise"),
        (CachePolicy.WARM, "readv", "read"),
    ],
)
@pytest.mark.parametrize("close", [errno.EIO, None], ids=["close-EIO", "close-ok"])
def test_cache_pass_raised_call_keeps_its_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy: CachePolicy,
    call: str,
    syscall: str,
    close: int | None,
) -> None:
    """A cache pass whose fadvise or read raises EMFILE, which no storage error
    explains, closes the file, and a close that then fails follows the EMFILE
    in the error, which the close makes an `io_error`."""
    path = tmp_path / "f"
    path.write_bytes(b"x" * 4096)
    real = getattr(os, call)

    def raising(fd: int, *args: Any) -> Any:
        if os.readlink(f"/proc/self/fd/{fd}") == str(path):
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))
        return real(fd, *args)

    monkeypatch.setattr(os, call, raising)
    shut = _Injector(monkeypatch, "close", close or 0, "/f", limit=int(bool(close)))
    with shut.on(True), pytest.raises(ScenarioError) as caught:
        cache.prepare(policy, [str(path)])
    info = runner.error_info(caught.value, 0)
    words = f"{syscall} of {path} {_NO_FDS}"
    closed = f"; close of {path} raised EIO" if close else ""
    assert (info.kind, info.message, shut.raised) == (
        ErrorKind.IO_ERROR if close else ErrorKind.SCENARIO_ERROR,
        words + closed,
        int(bool(close)),
    )


def test_residency_map_that_raises_keeps_its_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shared map that raises instead of returning, as a broken libc binding
    does, closes the mapped file, and a close that fails follows the map's error
    in the run's error."""
    libc = cache._libc

    class Broken:
        def __getattr__(self, name: str) -> Any:
            if name == "mmap":
                raise ctypes_error
            return getattr(libc, name)

    ctypes_error = OSError(errno.ENOMEM, "mmap raised")
    monkeypatch.setattr(cache, "_libc", Broken())
    closing = _Injector(monkeypatch, "close", errno.EIO, "/f0-s65536.bin")
    _arm_method(monkeypatch, cache, "_map_shared", closing, lambda *a: True)
    params = {"duration_s": None, "file_size": ["64KiB"], "files_per_rank": 2}
    codes, record = run_ranks("data.read", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    assert (closing.raised, codes, error["kind"]) == (1, [4], "io_error"), error
    assert re.search(
        r"mmap raised; close of \S+/f0-s65536\.bin raised EIO$", error["message"]
    ), error


def _tmpfs() -> Path:
    """A new directory on /dev/shm, a tmpfs, whose FICLONE every kernel refuses."""
    if not os.path.isdir("/dev/shm"):
        pytest.skip("no /dev/shm")
    return Path(tempfile.mkdtemp(dir="/dev/shm"))


@pytest.mark.parametrize("which", ["clone", "source"])
def test_reflink_probe_close_fault_is_no_refusal(
    monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    """On tmpfs, which refuses FICLONE, a close EIO in the reflink probe, of the
    clone after the refused clone or of the file written to clone, fails setup as
    `io_error` naming the close, and never as the `missing_dependency` of a target
    without reflink that a healthy run ends with."""
    root = _tmpfs()
    try:
        probe = f".prism-reflink-probe-{os.getpid()}"
        name = f"{probe}.clone" if which == "clone" else probe
        closing = _Injector(monkeypatch, "close", errno.EIO, name)
        _arm_method(
            monkeypatch, workflow.CopyTreeScenario, "setup", closing, lambda *a: True
        )
        params = {
            "events": 1,
            "num_files": 4,
            "total_bytes": "16KiB",
            "method": "reflink",
        }
        codes, record = run_ranks("workflow.copy_tree", root, params, 1, monkeypatch)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    error = record["error"]
    close = rf"close of \S+/{re.escape(name)} raised EIO"
    assert (closing.raised, codes, error["kind"]) == (1, [4], "io_error")
    if which == "clone":
        close = rf"\[Errno 95\] .*; {close}"
    assert re.fullmatch(close, error["message"]), error


def test_route_probe_close_fault_is_no_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reflink route probe between two filesystems, whose clone EXDEV refuses,
    raises `RequirementMissing`, and with a close EIO of the probe's copy after the
    refused clone raises `IoError` naming the copy's EXDEV and the close."""
    dest = _tmpfs()
    try:
        (tmp_path / "f").write_bytes(b"x" * 4096)
        with pytest.raises(RequirementMissing):
            workflow.probe_route(str(tmp_path), "f", str(dest), "reflink")
        name = f"/.prism-route-probe-{os.getpid()}"
        closing = _Injector(monkeypatch, "close", errno.EIO, name)
        with closing.on(True), pytest.raises(IoError) as caught:
            workflow.probe_route(str(tmp_path), "f", str(dest), "reflink")
    finally:
        shutil.rmtree(dest, ignore_errors=True)
    message = runner.error_info(caught.value, 0).message
    want = rf"\[Errno 18\] .*; close of {dest}{name} raised EIO"
    assert (closing.raised, re.fullmatch(want, message) is not None) == (1, True), (
        message
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="no git")
def test_gitfile_close_fault_fails_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `git_worktree` start of a later episode writes the worktree's gitfile, and
    a close of it that raised EIO fails the start as `io_error` naming the
    gitfile."""
    closing = _Injector(monkeypatch, "close", errno.EIO, "/.git")
    _arm_method(monkeypatch, agent.AgentSession, "_start", closing, lambda *a: True)
    params = {
        **_AGENT,
        "start_method": "git_worktree",
        "episodes": 2,
        "cleanup": True,
    }
    codes, record = run_ranks("agent.session", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    assert (closing.raised, codes, error["kind"]) == (1, [4], "io_error"), error
    assert re.fullmatch(r"close of \S+/\.git raised EIO", error["message"]), error


@pytest.mark.skipif(shutil.which("git") is None, reason="no git")
def test_gitfile_read_close_fault_fails_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setup of a `git_worktree` session of more than one episode reads each
    worktree's gitfile, and a close of it that raised EIO after the whole read
    fails setup as `io_error` naming the close and the gitfile."""
    closing = _Injector(monkeypatch, "close", errno.EIO, "/ws/.git")
    _arm_method(
        monkeypatch, agent.AgentSession, "_make_workspaces", closing, lambda *a: True
    )
    params = {**_AGENT, "start_method": "git_worktree", "episodes": 2, "cleanup": True}
    codes, record = run_ranks("agent.session", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    assert (closing.raised, codes, error["kind"]) == (1, [4], "io_error"), error
    assert re.fullmatch(r"close of \S+/ws/\.git raised EIO", error["message"]), error


def test_shared_tree_close_fault_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=tree` rank 0 copies the source tree into the shared workspace
    in setup and closes each copy itself. A close of a copy that raised EIO fails
    setup as `io_error` naming the close and the copy, not the copy call."""
    name = "/shared/ws/d0000/f00000000"
    closing = _Injector(monkeypatch, "close", errno.EIO, name)
    _arm_method(
        monkeypatch, agent.AgentSession, "_make_shared_trees", closing, lambda *a: True
    )
    params = {**_AGENT, "share": "tree"}
    codes, record = run_ranks("agent.session", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    path = rf"\S+{re.escape(name)}"
    assert (closing.raised, codes, error["kind"]) == (1, [4], "io_error"), error
    want = rf"close of {path} raised EIO"
    assert re.fullmatch(want, error["message"]), error


def _fail_fsync(
    mp: pytest.MonkeyPatch, name: str, armed: Callable[[], bool]
) -> list[str]:
    """Make `os.fsync` of a file whose path ends in `name`, while `armed` holds,
    raise ENOSPC, and return the list that gets each such path."""
    real = os.fsync
    failed: list[str] = []

    def fsync(fd: int) -> None:
        path = os.readlink(f"/proc/self/fd/{fd}")
        if path.endswith(name) and armed():
            failed.append(path)
            raise OSError(errno.ENOSPC, "injected", path)
        real(fd)

    mp.setattr(os, "fsync", fsync)
    return failed


_DURABLE_WRITES: dict[
    str, tuple[str, dict[str, Any], tuple[object, str, Callable[..., bool]], str]
] = {
    "data.write": (
        "data.write",
        {"duration_s": None, "file_size": ["64KiB"], "files_per_rank": 2},
        (data.DataWrite, "run_phase", lambda *a: True),
        "/f0-s65536.bin",
    ),
    "untar-setup": (
        "workflow.untar",
        {"events": 1, "num_files": 4, "total_bytes": "16KiB"},
        (workflow.UntarScenario, "setup", lambda *a: True),
        "/archive.tar",
    ),
    "agent-untar-setup": (
        "agent.session",
        {**_AGENT, "start_method": "untar"},
        (agent.AgentSession, "setup", lambda *a: True),
        "/source.tar",
    ),
}


@pytest.mark.parametrize(
    ("fsync", "close"),
    [(True, False), (False, True), (True, True)],
    ids=["fsync-ENOSPC", "close-EIO", "both"],
)
@pytest.mark.parametrize("site", _DURABLE_WRITES)
def test_durability_faults_are_named(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    site: str,
    fsync: bool,
    close: bool,
) -> None:
    """A write ended with fsync, a timed `data.write` op or the archive that
    `workflow.untar` or an `agent.session` untar start writes in setup, whose
    fsync raised ENOSPC, whose close raised EIO, or both, fails the run as
    `io_error` naming each call and the file: `fsync of <path> raised ENOSPC`,
    `close of <path> raised EIO`, or the fsync with the close after `; `."""
    scenario, params, (owner, method, when), name = _DURABLE_WRITES[site]
    closing = _Injector(monkeypatch, "close", errno.EIO, name, limit=int(close))

    def armed() -> bool:
        return bool(getattr(closing.armed, "on", False))

    synced = _fail_fsync(monkeypatch, name, armed) if fsync else []
    _arm_method(monkeypatch, owner, method, closing, when)
    params = {**params, "durability": "fsync"}
    codes, record = run_ranks(scenario, tmp_path, params, 1, monkeypatch)
    error = record["error"]
    path = r"\S+" + re.escape(name)
    words = [f"fsync of {path} raised ENOSPC"] * fsync
    words += [f"close of {path} raised EIO"] * close
    assert (len(synced), closing.raised, codes) == (int(fsync), int(close), [4])
    assert error["kind"] == "io_error"
    assert re.fullmatch("; ".join(words), error["message"]), error


def _fail_fd(
    mp: pytest.MonkeyPatch,
    syscall: str,
    code: int,
    hit: str | Callable[[str], bool],
    armed: Callable[[], bool],
) -> list[str]:
    """Make the first `os.<syscall>`, as `fsync`, `write`, `pwrite`, or `readv`, of
    an fd whose path ends in `hit` or that `hit` holds for, while `armed` holds,
    raise `OSError(code)`, and return the list that gets its path."""
    real = getattr(os, syscall)
    failed: list[str] = []

    def call(fd: int, *args: Any) -> Any:
        path = os.readlink(f"/proc/self/fd/{fd}")
        matches = path.endswith(hit) if isinstance(hit, str) else hit(path)
        if not failed and matches and armed():
            failed.append(path)
            raise OSError(code, "injected", path)
        return real(fd, *args)

    mp.setattr(os, syscall, call)
    return failed


_PROBE = ".prism-direct-probe-"


def _fail_probe_read(
    mp: pytest.MonkeyPatch, read: int | None, close: int | None
) -> tuple[_Injector, _Injector]:
    """Make each O_DIRECT read of the direct-IO probe raise `read`, and the close of
    the fd it reads through raise `close` once, after it closes, both while
    `posix.direct_io_supported` runs, and return the two injectors. None injects
    nothing."""
    closes: list[str] = []

    def read_fd(path: str) -> bool:
        # The probe closes the fd it wrote through, then the one it reads through.
        if _PROBE in path:
            closes.append(path)
        return len(closes) % 2 == 0 and _PROBE in path

    reading = _Injector(
        mp, "read", read or 0, "", lambda p: _PROBE in p, limit=None if read else 0
    )
    closing = _Injector(mp, "close", close or 0, "", read_fd, limit=int(bool(close)))
    for injector in (reading, closing):
        _arm_method(mp, posix, "direct_io_supported", injector, lambda *a: True)
    return reading, closing


_PROBE_FAULTS = {
    "read-EINVAL-close-EIO": (
        errno.EINVAL,
        errno.EIO,
        r"O_DIRECT read of {p} gave EINVAL after 0 of 4096 bytes: .*; close of {p} raised EIO",
    ),
    "read-EIO-close-ESTALE": (
        errno.EIO,
        errno.ESTALE,
        "read of {p} raised EIO; close of {p} raised ESTALE",
    ),
    "close-EIO": (None, errno.EIO, "close of {p} raised EIO"),
    "healthy": (None, None, None),
    "unsupported": (errno.EINVAL, None, None),
}


@pytest.mark.parametrize("case", _PROBE_FAULTS)
@pytest.mark.usefixtures("empty_path")
def test_env_direct_probe_close_fault_is_a_storage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    """`prism env --target` runs the direct-IO probe. A close of the probe's read
    fd that raised after its O_DIRECT read raised EINVAL or EIO, or after a whole
    read, fails the command as `io_error` (exit 4) naming the read and the close,
    so a close fault never reads as a target without O_DIRECT. A healthy probe
    gives `direct_io_supported` true, and a read EINVAL with no close fault gives
    false with exit 0."""
    read, close, want = _PROBE_FAULTS[case]
    _, closing = _fail_probe_read(monkeypatch, read, close)
    code = main(["env", "--target", str(tmp_path), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert closing.raised == int(bool(close))
    if want is None:
        assert (code, doc["target"]["direct_io_supported"]) == (0, read is None)
        return
    probe = rf"{re.escape(str(tmp_path))}/{_PROBE}\S+"
    assert (code, doc["error"]["kind"]) == (4, "io_error"), doc
    assert re.fullmatch(want.format(p=probe), doc["error"]["message"]), doc


@pytest.mark.parametrize(
    ("io_mode", "close", "result"),
    [
        ("buffered", errno.EIO, (4, "io_error")),
        ("buffered", None, (0, False)),
        ("direct", None, (3, "direct_io_unsupported")),
    ],
    ids=["buffered-close-EIO", "buffered-unsupported", "direct-unsupported"],
)
def test_run_direct_probe_close_fault_is_a_storage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    io_mode: str,
    close: int | None,
    result: tuple[int, object],
) -> None:
    """A run describes its target with the direct-IO probe. Under every O_DIRECT
    read of the probe raising EINVAL, a buffered `data.write` run whose probe read
    fd then fails to close fails as `io_error` naming the EINVAL read and the
    close. Without the close fault the buffered run records
    `direct_io_supported` false and passes, and a direct run exits 3 with
    `direct_io_unsupported`."""
    reading, _ = _fail_probe_read(monkeypatch, errno.EINVAL, close)
    _arm_method(monkeypatch, data, "probe_direct", reading, lambda *a: True)
    params = {
        "duration_s": None,
        "file_size": ["64KiB"],
        "files_per_rank": 2,
        "io_mode": io_mode,
    }
    codes, record = run_ranks("data.write", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    if result[0] == 0:
        assert (codes[0], record["target"]["direct_io_supported"]) == result
        return
    assert (codes[0], error["kind"]) == result, error
    if close:
        probe = rf"\S+/{_PROBE}\S+"
        want = rf"O_DIRECT read of {probe} gave EINVAL .*; close of {probe} raised EIO"
        assert re.fullmatch(want, error["message"]), error


def _fiemap_hook(mp: pytest.MonkeyPatch, refuse: int | None) -> list[str]:
    """Make each `FS_IOC_FIEMAP` ioctl add the path of its fd to the list it
    returns, then raise `OSError(refuse)`, as a file system without FIEMAP does,
    or, with `refuse` None, run."""
    real = fcntl.ioctl
    mapped: list[str] = []

    def ioctl(fd: int, request: int, *args: Any) -> Any:
        if request == workflow.FS_IOC_FIEMAP:
            mapped.append(os.readlink(f"/proc/self/fd/{fd}"))
            if refuse is not None:
                raise OSError(refuse, os.strerror(refuse))
        return real(fd, request, *args)

    mp.setattr(fcntl, "ioctl", ioctl)
    return mapped


_UNSHARED = "/copy0/d0000/f00000003"
_CLOSED = "verify faults: close EIO 1, first verify: {close}; 4 of 4 files checked"
_FIEMAP_CASES = {
    "shared": (False, None, None, None),
    "unshared": (True, None, None, ("verify_mismatch", "{mismatch}")),
    "unavailable-EOPNOTSUPP": (False, errno.EOPNOTSUPP, None, None),
    "unavailable-ENOTTY": (False, errno.ENOTTY, None, None),
    "shared-close-EIO": (False, None, errno.EIO, ("scenario_error", _CLOSED)),
    "unshared-close-EIO": (
        True,
        None,
        errno.EIO,
        ("verify_mismatch", "{mismatch}; " + _CLOSED),
    ),
    "EOPNOTSUPP-close-EIO": (
        False,
        errno.EOPNOTSUPP,
        errno.EIO,
        ("scenario_error", _CLOSED),
    ),
    "ENOTTY-close-EIO": (False, errno.ENOTTY, errno.EIO, ("scenario_error", _CLOSED)),
}


@pytest.mark.parametrize("case", _FIEMAP_CASES)
def test_fiemap_close_fault_is_a_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """`workflow.copy_tree` verify of a reflink copy maps each copied file's
    extents with FIEMAP. A close of the mapped file that raised EIO counts among
    verify's faults, as the close after any other verify read does, and fails the
    run as `scenario_error` naming the close, after a shared map and after an
    ioctl that EOPNOTSUPP or ENOTTY refused. After an unshared extent the run
    fails as `verify_mismatch`, wrong data outranking the storage error, with the
    faults after the extent. Without the close fault a shared copy passes, an
    unshared one fails as `verify_mismatch`, and a refused ioctl skips the
    check."""
    unshare, refuse, close, want = _FIEMAP_CASES[case]
    name = _UNSHARED if unshare else "/copy0/d0000/f00000000"
    mapped = _fiemap_hook(monkeypatch, refuse)
    closing = _Injector(
        monkeypatch, "close", close or 0, name, lambda p: p in mapped, int(bool(close))
    )
    verify = workflow.CopyTreeScenario.verify

    def unshared_then_verify(self: Any, ctx: Any, params: Any) -> None:
        if unshare:
            path = Path(ctx.target, "prism-workflow", ctx.run_id, "rank0" + _UNSHARED)
            data = path.read_bytes()
            path.unlink()
            path.write_bytes(data)
        verify(self, ctx, params)

    monkeypatch.setattr(workflow.CopyTreeScenario, "verify", unshared_then_verify)
    _arm_method(
        monkeypatch, workflow.CopyTreeScenario, "verify", closing, lambda *a: True
    )
    params = {"events": 1, "num_files": 4, "total_bytes": "32KiB", "method": "reflink"}
    codes, record = run_ranks("workflow.copy_tree", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    if codes == [3] and error["kind"] == "missing_dependency":
        pytest.skip(error["message"])
    assert closing.raised == int(bool(close))
    if want is None:
        assert codes == [0], error
        return
    path = rf"\S+{re.escape(name)}"
    words = want[1].format(
        p=path,
        close=f"close of {path} raised EIO",
        mismatch=f"{path} has an extent it does not share with the source \\(FIEMAP\\)",
    )
    assert (codes, error["kind"]) == ([4], want[0]), error
    assert re.fullmatch(words, error["message"]), error


def _copy_in_place(ctx: Any, name: str) -> None:
    """Put a plain copy of the same bytes in the place of rank 0's file `name`, as
    a copy whose extents share nothing and that is no hard link of its source."""
    path = Path(ctx.target, "prism-workflow", ctx.run_id, "rank0" + name)
    data = path.read_bytes()
    path.unlink()
    path.write_bytes(data)


_FIRST = "/copy0/d0000/f00000000"


def test_fiemap_fault_keeps_checking_the_files_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reflink copy whose first file's FIEMAP close fails with EIO and whose last
    file has an unshared extent fails the run as `verify_mismatch` naming the
    last file, with the close among verify's faults after it, since a fault
    leaves verify checking the files after it."""
    mapped = _fiemap_hook(monkeypatch, None)
    closing = _Injector(monkeypatch, "close", errno.EIO, _FIRST, lambda p: p in mapped)
    verify = workflow.CopyTreeScenario.verify

    def unshared_then_verify(self: Any, ctx: Any, params: Any) -> None:
        _copy_in_place(ctx, _UNSHARED)
        verify(self, ctx, params)

    monkeypatch.setattr(workflow.CopyTreeScenario, "verify", unshared_then_verify)
    _arm_method(
        monkeypatch, workflow.CopyTreeScenario, "verify", closing, lambda *a: True
    )
    params = {"events": 1, "num_files": 4, "total_bytes": "32KiB", "method": "reflink"}
    codes, record = run_ranks("workflow.copy_tree", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    if codes == [3] and error["kind"] == "missing_dependency":
        pytest.skip(error["message"])
    rank0 = f"{tmp_path}/prism-workflow/{record['run_id']}/rank0"
    message = (
        f"{rank0}{_UNSHARED} has an extent it does not share with the source "
        f"(FIEMAP); verify faults: close EIO 1, first verify: close of {rank0}"
        f"{_FIRST} raised EIO; 4 of 4 files checked"
    )
    assert (codes, closing.raised, error["kind"], error["message"]) == (
        [4],
        1,
        "verify_mismatch",
        message,
    )


@pytest.mark.parametrize("copied", [False, True], ids=["fault", "fault-then-copy"])
def test_hardlink_stat_fault_keeps_checking_the_files_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, copied: bool
) -> None:
    """A hard-linked copy whose second file's `stat` fails with EIO counts the
    fault among verify's faults by syscall and checks the files after it, so a
    later file that is a plain copy fails the run as `verify_mismatch` naming
    it, with the fault after it, and without that copy the run fails as
    `scenario_error` naming the `stat`."""
    second = "/copy0/d0000/f00000001"
    stat = _Injector(monkeypatch, "stat", errno.EIO, second)
    verify = workflow.CopyTreeScenario.verify

    def copied_then_verify(self: Any, ctx: Any, params: Any) -> None:
        if copied:
            _copy_in_place(ctx, _UNSHARED)
        verify(self, ctx, params)

    monkeypatch.setattr(workflow.CopyTreeScenario, "verify", copied_then_verify)
    _arm_method(monkeypatch, workflow.CopyTreeScenario, "verify", stat, lambda *a: True)
    params = {"events": 1, "num_files": 4, "total_bytes": "32KiB", "method": "hardlink"}
    codes, record = run_ranks("workflow.copy_tree", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    if codes == [3] and error["kind"] == "missing_dependency":
        pytest.skip(error["message"])
    run = f"{tmp_path}/prism-workflow/{record['run_id']}"
    faults = (
        f"verify faults: stat EIO 1, first verify: stat of {run}/rank0{second} "
        "raised EIO; 4 of 4 files checked"
    )
    want = ("scenario_error", faults)
    if copied:
        linked = (
            f"{run}/rank0{_UNSHARED} is not a hard link of {run}/src/d0000/f00000003"
        )
        want = ("verify_mismatch", f"{linked}; {faults}")
    assert (codes, stat.raised, error["kind"], error["message"]) == ([4], 1, *want)


def test_fiemap_mismatch_behind_a_close_survives_a_clean_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan's `workflow.copy_tree` job whose first run read an unshared extent
    and then failed the close of that file, and whose retry passed, fails the
    plan's `verify` check, since the first run's record keeps `verify_mismatch`
    and a retry that passes does not undo data that read back wrong."""
    params = {"events": 1, "num_files": 4, "total_bytes": "32KiB", "method": "reflink"}
    doc = {
        "schema": "prism.plan/v1",
        "name": "reflink",
        "intent": "judge one reflink copy job",
        "targets": {"a": str(tmp_path)},
        "jobs": [
            {
                "name": "c",
                "scenario": "workflow.copy_tree",
                "target": "a",
                "ranks": 1,
                "repeat": 1,
                "params": params,
            }
        ],
        "criteria": [
            {
                "job": "c",
                "phase": "copy",
                "aggregate": "median",
                "metric": "ops_per_s",
                "op": ">=",
                "value": 0,
                "unit": "ops/s",
            }
        ],
    }
    plan = QualificationPlan.model_validate(doc)
    [planned] = expand(plan, require_paths=False)
    records = []
    with pytest.MonkeyPatch.context() as mp:
        mapped = _fiemap_hook(mp, None)
        closing = _Injector(mp, "close", errno.EIO, _UNSHARED, lambda p: p in mapped)
        verify = workflow.CopyTreeScenario.verify

        def unshared_then_verify(self: Any, ctx: Any, params: Any) -> None:
            path = Path(ctx.target, "prism-workflow", ctx.run_id, "rank0" + _UNSHARED)
            data = path.read_bytes()
            path.unlink()
            path.write_bytes(data)
            verify(self, ctx, params)

        mp.setattr(workflow.CopyTreeScenario, "verify", unshared_then_verify)
        _arm_method(mp, workflow.CopyTreeScenario, "verify", closing, lambda *a: True)
        first = tmp_path / "first"
        first.mkdir()
        codes, failed = run_ranks("workflow.copy_tree", first, params, 1, mp)
    if codes == [3] and failed["error"]["kind"] == "missing_dependency":
        pytest.skip(failed["error"]["message"])
    (tmp_path / "retry").mkdir()
    codes, retry = run_ranks(
        "workflow.copy_tree", tmp_path / "retry", params, 1, monkeypatch
    )
    assert (closing.raised, failed["error"]["kind"], codes) == (
        1,
        "verify_mismatch",
        [0],
    )
    for doc_ in (failed, retry):
        records.append(
            RunRecord.model_validate({**doc_, "job_id": planned.spec.job_id})
        )
    verdict = evaluate(plan, records)
    assert verdict.verdict == "fail"
    assert [(r.metric, r.verdict, r.reason) for r in verdict.results] == [
        ("ops_per_s", "pass", None),
        ("verify", "fail", "verify mismatch"),
    ]


_PINGPONG = {"rounds": 2, "payload_size": 64, "pairing": "same_node"}
_WRITE_EIO = ("write", errno.EIO, errno.EIO, r"write gave EIO after 0 of \d+ bytes")
_REPLACED_ERRORS: dict[
    str,
    tuple[
        str,
        dict[str, Any],
        int,
        tuple[object, str, Callable[..., bool]],
        str,
        tuple[str, int, int, str],
    ],
] = {
    "metadata-fsync-dir": (
        "metadata.create",
        {"files_per_rank": 4, "duration_s": None, "fsync_dir": True},
        1,
        (metadata.CreateScenario, "run_phase", lambda *a: True),
        r"/rank-00000$",
        ("fsync", errno.EIO, errno.ESTALE, "fsync of {p} raised EIO"),
    ),
    "metadata-make-files": (
        "metadata.stat",
        {"files_per_rank": 4, "duration_s": None, "file_size": 64},
        1,
        (metadata.StatScenario, "setup", lambda *a: True),
        r"/f0000000$",
        _WRITE_EIO,
    ),
    "metadata-manifest": (
        "metadata.list",
        {"scan_rate": 10, "duration_s": 0.2, "entries_per_dir": 3, "dirs": 2}
        | {"dataset_dir": "ds"},
        1,
        (metadata, "_save_manifest", lambda *a: True),
        r"/prism-list-dataset\.json\.tmp$",
        _WRITE_EIO,
    ),
    "coord-store-round": (
        "coord.pingpong",
        _PINGPONG,
        2,
        (coord.PingPongScenario, "run_phase", lambda s, p, c, *a: c.rank.rank == 0),
        r"/flag$",
        ("pwrite", errno.EIO, errno.EIO, "pwrite of {p} raised EIO"),
    ),
    "coord-create": (
        "coord.pingpong",
        _PINGPONG,
        2,
        (coord.PingPongScenario, "setup", lambda s, c, *a: c.rank.rank == 0),
        r"/data$",
        _WRITE_EIO,
    ),
    "coord-put": (
        "coord.replace",
        {"writers": 1, "files": 1, "replaces": 4, "unit": "file"},
        2,
        (coord.ReplaceScenario, "setup", lambda s, c, *a: c.rank.rank == 0),
        r"/f0\.tmp$",
        _WRITE_EIO,
    ),
    "data-manifest": (
        "data.read",
        {"duration_s": None, "file_size": ["64KiB"], "files_per_rank": 2}
        | {"dataset_dir": "ds"},
        1,
        (data, "_save_manifest", lambda *a: True),
        r"/prism-dataset\.json\.\S+\.tmp$",
        _WRITE_EIO,
    ),
    "data-warm-pass": (
        "data.read",
        {"duration_s": None, "file_size": ["64KiB"], "files_per_rank": 2}
        | {"cache": "warm"},
        1,
        (cache, "_pass", lambda *a: True),
        r"/f0-s65536\.bin$",
        ("readv", errno.EIO, errno.EIO, "warm preparation: read of {p} raised EIO"),
    ),
    "workflow-manifest": (
        "workflow.tar",
        {"events": 1, "num_files": 4, "total_bytes": "16KiB"},
        1,
        (workflow.TarScenario, "setup", lambda *a: True),
        r"\.manifest\.json$",
        _WRITE_EIO,
    ),
    "checkpoint-save": (
        "checkpoint.torch_load",
        {"device": "cpu", "events": 1, "target_bytes": "1MiB"},
        1,
        (checkpoint.TorchLoadScenario, "setup", lambda *a: True),
        r"\.pt$",
        ("fsync", errno.EIO, errno.ESTALE, "fsync of {p} raised EIO"),
    ),
}


@pytest.mark.parametrize("site", _REPLACED_ERRORS)
def test_close_fault_keeps_the_error_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: str
) -> None:
    """A write, `pwrite`, fsync, or read that raised, then a close of its fd that
    raised too, fails the run as `io_error` with the words of the first and the
    close after `; `, never with the close's error alone in its place: the
    directory fsync of `metadata.create`, the files `metadata.stat` setup makes,
    the dataset manifests of `metadata.list` and `data.read`, the round marks and
    creates of `coord.pingpong`, the files `coord.replace` setup writes, the
    `data.read` warm pass, the tree manifest of `workflow.tar`, and the
    checkpoint `checkpoint.torch_load` setup saves."""
    scenario, params, ranks, (owner, method, when), match, call = _REPLACED_ERRORS[site]
    syscall, code, close, first = call
    if owner is checkpoint.TorchLoadScenario:
        pytest.importorskip("torch")
    failed: list[str] = []

    def hit(path: str) -> bool:
        return re.search(match, path) is not None

    closing = _Injector(
        monkeypatch, "close", close, "", lambda p: bool(failed) and hit(p)
    )

    def armed() -> bool:
        return bool(getattr(closing.armed, "on", False))

    failed = _fail_fd(monkeypatch, syscall, code, hit, armed)
    _arm_method(monkeypatch, owner, method, closing, when)
    codes, record = run_ranks(scenario, tmp_path, params, ranks, monkeypatch)
    error = record["error"]
    path = rf"\S+{match.rstrip('$')}"
    shut = f"close of {path} raised {errno.errorcode[close]}"
    assert (len(failed), closing.raised, set(codes)) == (1, 1, {4}), error
    assert error["kind"] == "io_error", error
    assert re.fullmatch(f"{first.format(p=path)}; {shut}", error["message"]), error


def _fail_fdopen_write(
    mp: pytest.MonkeyPatch, name: str, armed: Callable[[], bool]
) -> list[str]:
    """Make the `write` of the file object of the first `os.fdopen` of a file whose
    path ends in `name`, while `armed` holds, raise EIO, and return the list that
    gets its path."""
    real = os.fdopen
    failed: list[str] = []

    def fdopen(fd: int, *args: Any, **kw: Any) -> Any:
        f = real(fd, *args, **kw)
        path = os.readlink(f"/proc/self/fd/{fd}")
        if not path.endswith(name) or failed or not armed():
            return f

        def write(*args: Any) -> int:
            failed.append(path)
            raise OSError(errno.EIO, "injected", path)

        f.write = write
        return f

    mp.setattr(os, "fdopen", fdopen)
    return failed


@pytest.mark.parametrize(
    ("syscall", "name", "close"),
    [
        ("write", ".tmp", errno.EIO),
        ("fsync", ".tmp", errno.ESTALE),
        ("fsync", "/out", errno.ESTALE),
        ("fsync", "/target", errno.ESTALE),
    ],
    ids=["temp-write", "temp-fsync", "dir-fsync", "parent-fsync"],
)
def test_record_close_fault_keeps_the_error_before_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    syscall: str,
    name: str,
    close: int,
) -> None:
    """A record write whose write or fsync of its temp file, fsync of its
    directory, or fsync of the target that holds its new directory `out` raised
    EIO, and whose close of that fd then raised, fails the run as `io_error` with
    the words of the first and the close after them, which the record written
    after teardown keeps. The rank's own clock times its one sleep, so the
    sleep's verify passes on a loaded host."""
    failed: list[str] = []
    closing = _Injector(monkeypatch, "close", close, name, lambda p: bool(failed))

    def armed() -> bool:
        return bool(getattr(closing.armed, "on", False))

    if syscall == "write":
        failed = _fail_fdopen_write(monkeypatch, name, armed)
    else:
        failed = _fail_fd(monkeypatch, syscall, errno.EIO, name, armed)
    _arm_method(monkeypatch, runner, "_save", closing, lambda *a: True)
    target = tmp_path / "target"
    target.mkdir()
    codes, record = run_ranks(
        "selftest.sleep", target, {"ops": 1}, 1, monkeypatch, own_clock=PacedClock
    )
    error = record["error"]
    path = rf"\S+{re.escape(name)}"
    want = (
        rf"cannot write the record to \S+/out: \[Errno 5\] injected: '{path}'; "
        rf"close of {path} raised {errno.errorcode[close]}"
    )
    assert (len(failed), closing.raised, codes) == (1, 1, [4]), error
    assert error["kind"] == "io_error", error
    assert re.fullmatch(want, error["message"]), error


def test_excl_lock_close_fault_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `coord.lock` lock file whose `O_EXCL` create worked and whose close raised
    EIO fails the run as `io_error` naming the close, not the create."""
    closing = _Injector(monkeypatch, "close", errno.EIO, "/lock-0.held")
    _arm_method(
        monkeypatch,
        coord.LockScenario,
        "run_phase",
        closing,
        lambda s, p, c, *a: c.rank.rank == 1,
    )
    params = {
        "ops_per_rank": 2,
        "duration_s": None,
        "lock_files": 1,
        "lock_kind": "excl_file",
        "timeout_s": 0.2,
    }
    codes, record = run_ranks("coord.lock", tmp_path, params, 2, monkeypatch)
    error = record["error"]
    assert (closing.raised, error["kind"], error["rank"]) == (1, "io_error", 1)
    assert error["message"] == (
        "close of lock-0.held raised EIO, so the lock file may stay"
    ), error
    assert 4 in codes


def test_agent_tree_read_enoent_is_a_storage_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ENOENT of the read of a shared tree file, like one of its close, is a
    storage fault that fails the run with `io_error`, not the missing name that
    `atomic_replace` counts."""
    found = _CLOSE_SITES["agent-tree"]
    reading = _Injector(monkeypatch, "read", errno.ENOENT, found.name)
    owner, method, when = found.armed
    _arm_method(monkeypatch, owner, method, reading, when)
    codes, record = run_ranks(
        found.scenario, tmp_path, found.params, found.ranks, monkeypatch
    )
    check = next(s for s in record["semantics"] if s["property"] == "atomic_replace")
    assert (reading.raised, codes, record["error"]["kind"]) == (1, [4], "io_error")
    assert (check["violations"], check["faults"]) == (0, {"read ENOENT": 1})
    assert "steady faults: read ENOENT 1" in record["error"]["message"]


@pytest.mark.parametrize("kind", ["flock", "excl_file"])
def test_lock_keeps_the_close_of_a_dropped_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """A `coord.lock` op whose counter `pread` raised EIO closes the counter's fd,
    and a close that then raises EIO counts in the raw doc and in the run's error
    beside the `pread`, so both keep every storage error the op met. The error
    counts the op's 3 landed increments as checked."""
    case = _case(_lock_phase_cases(), "lock-flock-counter-pread-EIO")
    params = {**case.params, "lock_kind": kind}
    calls = iter(range(10**6))
    reading = _Injector(
        monkeypatch, "pread", errno.EIO, "/counter-0", lambda p: next(calls) == 3
    )
    closing = _Injector(
        monkeypatch, "close", errno.EIO, "/counter-0", lambda p: reading.raised > 0
    )
    for injector in (reading, closing):
        _arm_method(
            monkeypatch,
            coord.LockScenario,
            "run_phase",
            injector,
            lambda s, p, c, *a: c.rank.rank == 1,
        )
    codes, record = run_ranks("coord.lock", tmp_path, params, 2, monkeypatch)
    doc = _raw(tmp_path, record, 1, "lock")
    assert (reading.raised, closing.raised, codes) == (1, 1, [4, 4])
    assert doc["faults"] == {"close EIO": 1, "pread EIO": 1}
    error = record["error"]
    assert (error["kind"], _scrub(error["message"], tmp_path), error["rank"]) == (
        "io_error",
        (
            "lock faults: close EIO 1, pread EIO 1, first rank 1 counter-0 op 1: pread "
            "of <w>/counter-0 raised EIO; 3 of 4 ops checked"
        ),
        1,
    )


_VERIFY_SITES: dict[
    str,
    tuple[
        str, dict[str, Any], int, tuple[Any, str, Callable[..., bool]], str, str | None
    ],
] = {
    "agent-tree": (
        "agent.session",
        {**_AGENT, "share": "private", "search": "pick"},
        1,
        (agent.AgentSession, "_verify_agents", lambda *a: True),
        "/rank0/ws/d0000/f00000000",
        "rank0/ws/d0000/f00000000 differs from the tree with the replayed edits",
    ),
    "agent-notes": (
        "agent.session",
        {**_AGENT, "share": "private", "search": "pick"},
        1,
        (agent.AgentSession, "_verify_agents", lambda *a: True),
        "/notes/r00000.log",
        "notes/r00000.log has another note than step",
    ),
    "untar": (
        "workflow.untar",
        {"events": 1, "num_files": 20, "total_bytes": "64KiB"},
        1,
        (workflow.UntarScenario, "verify", lambda *a: True),
        "/extract0/d0000/f00000000",
        "differs from the tree manifest (blake2b)",
    ),
    "untar-archive": (
        "workflow.untar",
        {"events": 1, "num_files": 20, "total_bytes": "64KiB"},
        1,
        (workflow.UntarScenario, "verify", lambda *a: True),
        "/rank0/archive.tar",
        None,
    ),
    "tar": (
        "workflow.tar",
        {"events": 1, "num_files": 20, "total_bytes": "64KiB"},
        1,
        (workflow.TarScenario, "verify", lambda *a: True),
        "/archive-0.tar",
        # tarfile reads through a file object, which `_Garbler` cannot reach.
        None,
    ),
    "data": (
        "data.write",
        {"duration_s": None, "file_size": ["64KiB"], "files_per_rank": 2},
        1,
        (data.DataWrite, "verify", lambda *a: True),
        "",
        "differs from its seeded payload (blake2b)",
    ),
    "metadata": (
        "metadata.create",
        {"duration_s": None, "files_per_rank": 4, "file_size": 64},
        1,
        (metadata.CreateScenario, "verify", lambda *a: True),
        "",
        "differs from the seeded payload",
    ),
    "state": (
        "swarm.state",
        {"keys": 4, "ops_per_rank": 20, "placement": "same_node"},
        1,
        (swarm_state.StateScenario, "verify", lambda *a: True),
        "/k00000",
        "state/k00000 holds a damaged value",
    ),
    "append": (
        "coord.append",
        {"records_per_rank": 50},
        2,
        (coord.AppendScenario, "verify", lambda s, c, p: c.rank.rank == 0),
        "/log",
        "append_atomic violated",
    ),
    "board-writer": (
        "swarm.board",
        {**_BOARD, "check": "digest", "publish": "replace"},
        2,
        (swarm_board.BoardScenario, "verify", lambda s, *a: s._own is not None),
        "/boards/b0",
        "board <w>/boards/b0 is not generation",
    ),
}
"""Verify's read of each site: the scenario, its params and ranks, the method
and the call of it that `_arm_method` arms, the end of the path that the close and
a garbled read hit, any path when empty, and what verify names after wrong
bytes, None for a read that `_Garbler` cannot reach."""


@pytest.mark.parametrize("site", ["agent-notes", "untar"])
def test_verify_read_enoent_leaves_the_file_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: str
) -> None:
    """An ENOENT of the verify read of an open `agent.session` notes file, or of a
    `workflow.untar` extracted file, leaves it unread and fails the run with
    `scenario_error`."""
    scenario, params, ranks, (owner, method, when), name, _ = _VERIFY_SITES[site]
    read = _Injector(monkeypatch, "read", errno.ENOENT, name)
    _arm_method(monkeypatch, owner, method, read, when)
    codes, record = run_ranks(scenario, tmp_path, params, ranks, monkeypatch)
    assert (read.raised, codes, record["error"]["kind"]) == (1, [4], "scenario_error")
    assert record["error"]["message"].startswith("verify faults: read ENOENT 1")


@pytest.mark.parametrize(
    ("site", "wrong"),
    [
        pytest.param(site, wrong, id=f"{site}-{'wrong' if wrong else 'healthy'}")
        for site, found in _VERIFY_SITES.items()
        for wrong in (False, True)[: 1 + (found[5] is not None)]
    ],
)
@pytest.mark.parametrize(
    "close", [errno.ESTALE, errno.ENOENT, errno.EIO], ids=errno.errorcode.get
)
def test_verify_close_fault_is_no_missing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    site: str,
    wrong: bool,
    close: int,
) -> None:
    """A close that fails after verify's whole read of a file is a storage error
    named `close <errno>`, never a missing file: healthy bytes fail the run as
    `scenario_error` naming the close, and wrong bytes are still judged, so they
    fail it as `verify_mismatch` naming what differs."""
    scenario, params, ranks, armed, path, differs = _VERIFY_SITES[site]
    owner, method, when = armed
    name = errno.errorcode[close]
    closing = _Injector(monkeypatch, "close", close, path)
    _arm_method(monkeypatch, owner, method, closing, when)
    garbler = _Garbler(monkeypatch, path, 1 if wrong else 0)
    _arm_method(monkeypatch, owner, method, garbler, when)
    codes, record = run_ranks(scenario, tmp_path, params, ranks, monkeypatch)
    error = record["error"]
    message = _scrub(error["message"], tmp_path)
    assert (closing.raised, set(codes)) == (1, {4})
    assert "missing" not in message, message
    if wrong:
        assert (garbler.flipped, error["kind"]) == (1, "verify_mismatch"), message
        assert differs is not None and differs in message, message
    else:
        assert error["kind"] == "scenario_error", message
    assert re.search(rf"close {name} 1|close of \S+ raised {name}", message), message
    if site == "untar-archive":
        assert message == (
            f"verify faults: close {name} 1, first verify: close of <w>{path} raised "
            f"{name}; 1 of 1 archives, 20 of 20 files checked"
        )


@pytest.mark.parametrize(
    ("raised", "kind", "message"),
    [
        (
            sqlite3.OperationalError("disk I/O error"),
            "scenario_error",
            "<w>/db/r00000.sqlite read failed: disk I/O error",
        ),
        (
            sqlite3.DatabaseError("database disk image is malformed"),
            "verify_mismatch",
            "<w>/db/r00000.sqlite database disk image is malformed",
        ),
    ],
)
def test_sqlite_verify_io_error_is_no_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raised: sqlite3.DatabaseError,
    kind: str,
    message: str,
) -> None:
    """A verify read that SQLite fails with an IO error shows no content, so it is
    `scenario_error`, and only a malformed database is a mismatch."""

    def census(conn: sqlite3.Connection, into: Any) -> None:
        raise raised

    monkeypatch.setattr(swarm_sqlite, "_census", census)
    params = {"share": "private", "txns_per_rank": 2}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        kind,
        message.replace("<w>", f"{tmp_path}/prism-{record['run_id']}"),
    )


def test_failure_names_the_first_unexpected_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader that met an expected ESTALE and then an EIO fails the run on the
    EIO, and the message's witness is the EIO, with the path it named. The writer
    and the reader take turns on one clock in `race` (`_race_in_turns`), so the
    reader judges 4 reads whatever the host does."""
    from test_fault_continuation import _race_in_turns

    timing = _race_in_turns(monkeypatch)
    stale = _Injector(monkeypatch, "stat", errno.ESTALE, "/boards/b0")
    broken = _Injector(
        monkeypatch, "read", errno.EIO, "/boards/b0", lambda p: stale.raised == 1
    )
    real = swarm_board.BoardScenario._race

    def race(self: swarm_board.BoardScenario, *args: Any) -> None:
        with stale.on(self._own is None), broken.on(self._own is None):
            real(self, *args)

    monkeypatch.setattr(swarm_board.BoardScenario, "_race", race)
    params = {**_BOARD, "check": "size", "publish": "replace"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch, **timing)
    doc = _raw(tmp_path, record, 1, "race")
    witness = "reader r1 board b0 read 1: {} of <w>/boards/b0 raised {}"
    assert (stale.raised, broken.raised, codes) == (1, 1, [4, 4])
    assert _scrub(record["error"]["message"], tmp_path) == (
        "race faults: read EIO 1, first "
        + witness.format("read", "EIO")
        + "; 4 of 4 reads checked"
    )
    assert list(_scrub(doc["fault_first"], tmp_path).items()) == [
        ("stat ESTALE", witness.format("stat", "ESTALE")),
        ("read EIO", witness.format("read", "EIO")),
    ]


def _failing_verify(monkeypatch: pytest.MonkeyPatch) -> None:
    def verify(self: SleepScenario, ctx: Any, params: Any) -> None:
        if ctx.rank.rank:
            raise VerifyMismatch(f"rank {ctx.rank.rank} verify failed")

    monkeypatch.setattr(SleepScenario, "verify", verify)


def _sleep_ranks(tmp_path: Path, codes: dict[int, int]) -> list[threading.Thread]:
    """Start 2 ranks of `selftest.sleep` on threads, which put each rank's exit
    code in `codes`, 143 for `Terminated`."""
    port = free_port()

    def rank_main(rank: int) -> None:
        try:
            codes[rank] = runner.run_job(
                "selftest.sleep",
                str(tmp_path),
                {"ops": 2},
                tmp_path / "out",
                environ={
                    "PRISM_RANK": str(rank),
                    "PRISM_WORLD_SIZE": "2",
                    "PRISM_LOCAL_RANK": str(rank),
                    "PRISM_LOCAL_WORLD_SIZE": "2",
                    "PRISM_RDZV": f"127.0.0.1:{port}",
                },
            )
        except Terminated:
            codes[rank] = 143

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    return threads


def test_failed_record_survives_a_kill_in_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0 writes a failed run's record before teardown, as it does a passing
    run's, so SIGTERM in rank 0's teardown leaves it, with `teardown` pending and
    `findings_complete` false, since no rank's doc of the end of the run came."""

    def teardown(self: SleepScenario, ctx: Any, params: Any) -> None:
        if ctx.rank.rank == 0:
            raise Terminated

    _failing_verify(monkeypatch)
    monkeypatch.setattr(SleepScenario, "teardown", teardown)
    codes: dict[int, int] = {}
    for t in _sleep_ranks(tmp_path, codes):
        t.join(HANG_S)
    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    assert (
        codes[0],
        record["status"],
        record["teardown"],
        record["findings_complete"],
    ) == (143, "failed", "pending", False)
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": "rank 1 verify failed",
        "rank": 1,
        "capability": None,
    }


def test_failed_run_removal_holds_no_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed run's workdir is removed after rank 0 rewrites the record and every
    rank has seen it, so a removal that hangs on the storage holds no other rank."""
    removing = threading.Event()
    release = threading.Event()
    saved: list[str | None] = []
    real_save, real_discard = runner._save, runner._discard

    def save(*args: Any) -> Any:
        got = real_save(*args)
        saved.append(got[0].teardown)
        return got

    def discard(workdir: Path) -> None:
        removing.set()
        release.wait(HOLD_S)
        real_discard(workdir)

    _failing_verify(monkeypatch)
    monkeypatch.setattr(runner, "_save", save)
    monkeypatch.setattr(runner, "_discard", discard)
    codes: dict[int, int] = {}
    threads = _sleep_ranks(tmp_path, codes)
    removing.wait(HANG_S)
    threads[1].join(HANG_S)
    held = (removing.is_set(), dict(codes), list(saved))
    release.set()
    threads[0].join(HANG_S)
    assert held == (True, {1: 4}, ["pending", "done"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


def test_failed_record_evidence_reaches_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    params = {**_BOARD, "check": "size", "publish": "replace"}
    runs: dict[str, dict[str, Any]] = {}
    for code in (errno.ESTALE, errno.EIO):
        with monkeypatch.context() as mp:
            case = Case(
                "swarm.board",
                params,
                2,
                "read",
                code,
                [],
                None,
                [],
                {},
                ("visibility", "", ""),
            )
            _arm(case, mp)
            root = tmp_path / errno.errorcode[code]
            root.mkdir()
            runs[errno.errorcode[code]] = run_ranks("swarm.board", root, params, 2, mp)[
                1
            ]
    ok, failed = runs["ESTALE"], runs["EIO"]
    out = tmp_path / "report"
    paths = [str(tmp_path / n / "out" / f"{runs[n]['run_id']}.json") for n in runs]
    assert main(["report", *paths, "--out", str(out)]) == 0
    text = capsys.readouterr().out
    summary = json.loads((out / "summary.json").read_text())
    shown = [
        (r["run_id"], r["phase"], r["error_kind"], r["polls"], r["timeouts"])
        + (r["faults"], None if r["tries"] is None else r["tries"] - r["ops"])
        for r in summary["failed_phases"]
    ]
    visibility = summary["failed_phases"][0]
    assert (ok["status"], failed["status"]) == ("ok", "failed")
    assert {r["run_id"] for r in summary["phases"]} == {ok["run_id"]}
    assert shown == [
        (failed["run_id"], "visibility", "io_error", 3, 0, {"read EIO": 1}, 2),
        (failed["run_id"], "race", "io_error", 0, 0, {}, 0),
        (failed["run_id"], "race-publish", "io_error", None, None, None, None),
    ]
    assert (visibility["ops"], visibility["tries"]) == (2, 4)
    (line,) = [x for x in text.splitlines() if "repeats failed" in x]
    head, _, tail = line.partition(": read of ")
    assert head.startswith("  swarm.board: target ")
    assert head.endswith(
        ": 1 of 1 repeats failed (io_error) at 2r·1n: visibility faults: read EIO "
        "1, first reader r1 board b0 round 1"
    )
    phases = tail.partition(" raised EIO; 3 of 3 polls checked; ")[2]
    assert phases.startswith("visibility: 3 polls, 4 tries, faults read EIO 1; race: ")


def _case(cases: Iterator[Any], case_id: str) -> Case:
    found: Case = next(c.values[0] for c in cases if c.id == case_id)
    return found


def _phase_ops(record: dict[str, Any], name: str) -> int:
    return int(next(p["ops"] for p in record["phases"] if p["name"] == name))


def _raw(root: Path, record: dict[str, Any], rank: int, phase: str) -> Any:
    family = record["scenario"].partition(".")[0]
    path = root / "out" / f"{record['run_id']}-{family}" / f"r{rank}-{phase}.json"
    return json.loads(path.read_text())


_UNIT_CASES = {
    "swarm.state": "state-lock_replace-read-EIO",
    "coord.replace": "replace-file-read-EIO",
    "swarm.board": "board-size-race-read-EIO",
    "swarm.board-visibility": "board-size-visibility-stat-ESTALE",
    "coord.visibility": "visibility-open-open-ESTALE",
    "swarm.publish": "publish-evaluate-read-EIO",
    "swarm.checkout": "checkout-read-EIO",
    "coord.lock": "lock-flock-counter-pread-EIO",
    "coord.pingpong": "pingpong-ack-pread-ESTALE",
}


def _unit_case(name: str) -> Case:
    cases = [
        *_board_cases(),
        *_coord_cases(),
        *_replace_cases(),
        *_lock_phase_cases(),
        *_evaluator_cases(),
        *_pingpong_cases(),
    ]
    return _case(iter(cases), _UNIT_CASES[name])


@pytest.mark.parametrize("name", [*_UNIT_CASES, "agent.session"])
def test_counted_units_match_their_counters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Each op and each raw count is what `op_unit` and the docs say it counts, in a
    run where one read met a storage error: an attempted update, a read, a try, a
    poll that ended on what it judged, a walk, an experiment's check, a step, or
    a locked increment, of which `checked` counts the completed. The raw counts
    hold the op that met the error, and the ops do not."""
    if name == "agent.session":
        _agent_units(tmp_path, monkeypatch)
        return
    case = _unit_case(name)
    scenario = case.scenario
    _arm(case, monkeypatch)
    params = {**case.params, "browses": 2} if name == "swarm.publish" else case.params
    _, record = run_ranks(scenario, tmp_path, params, case.ranks, monkeypatch)
    checked = {s["property"]: s["checked"] for s in record["semantics"]}
    if name == "swarm.state":
        doc = _raw(tmp_path, record, 0, "update")
        assert (_phase_ops(record, "update"), doc["reads"], checked["no_estale"]) == (
            19,
            20,
            20,
        )
        assert checked["close_to_open"] == 19
    elif name == "coord.replace":
        doc = _raw(tmp_path, record, 1, "replace")
        assert doc["reads"] == _phase_ops(record, "replace") + 1
        # The reads but the one that met EIO, and verify's reread.
        assert checked["atomic_replace"] == doc["reads"]
    elif name == "swarm.board":
        race = _raw(tmp_path, record, 1, "race")
        visibility = _raw(tmp_path, record, 1, "visibility")
        assert race["tries"] == _phase_ops(record, "race") + 1
        assert checked["atomic_replace"] <= race["tries"] - 1
        assert visibility["tries"] >= visibility["polls"] == 3
        assert _phase_ops(record, "visibility") == 3
    elif name == "swarm.board-visibility":
        doc = _raw(tmp_path, record, 1, "visibility")
        assert (_phase_ops(record, "visibility"), doc["polls"], doc["faults"]) == (
            2,
            3,
            {"stat ESTALE": 1},
        )
        assert doc["tries"] >= 3
    elif name == "coord.visibility":
        doc = _raw(tmp_path, record, 1, "visibility")
        assert (
            _phase_ops(record, "visibility"),
            doc["polls"],
            checked["visible_within_timeout"],
            doc["faults"],
        ) == (3, 4, 4, {"open ESTALE": 1})
        assert doc["tries"] >= 4
    elif name == "coord.lock":
        doc = _raw(tmp_path, record, 1, "lock")
        assert (_phase_ops(record, "lock"), doc["attempts"], doc["increments"]) == (
            7,
            4,
            3,
        )
        assert checked["flock_exclusion"] == 7
    elif name == "coord.pingpong":
        doc = _raw(tmp_path, record, 0, "pingpong")
        assert (_phase_ops(record, "pingpong"), doc["faults"]) == (
            5,
            {"pread ESTALE": 1},
        )
    elif name == "swarm.publish":
        browse = _raw(tmp_path, record, 1, "browse")
        assert browse["walks"] == _phase_ops(record, "browse") == 2
    else:
        doc = _raw(tmp_path, record, 1, "read")
        assert (_phase_ops(record, "read"), doc["reads"], checked["close_to_open"]) == (
            2,
            3,
            3,
        )


_FAILED_PHASES = {
    "swarm.state": ("update", 39),
    "coord.replace": ("replace", None),
    "swarm.board": ("race", None),
    "swarm.board-visibility": ("visibility", 2),
    "coord.visibility": ("visibility", 3),
    "swarm.publish": ("evaluate", 1),
    "swarm.checkout": ("read", 2),
    "coord.lock": ("lock", 7),
    "coord.pingpong": ("pingpong", 5),
}
"""The phase of each case's failed op, and its ops after that op left them, or
None where the reader's reads vary with timing, as `test_counted_units_match_their_counters`
checks."""


@pytest.mark.parametrize("name", [*_FAILED_PHASES, "agent.session"])
def test_failed_op_counts_as_an_error_not_an_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """An op whose read met a storage error that the scenario's helper returned
    instead of raising counts once in its phase's `errno_counts` under the
    error's errno, and in neither `ops` nor `latency`, as an op that raised. An
    agent.session step whose shared-tree read met ESTALE goes on, yet fails its
    op."""
    if name == "agent.session":
        _, record = _agent_run(tmp_path, monkeypatch, errno.ESTALE)
        phase = next(p for p in record["phases"] if p["name"] == "steady")
        assert phase["errno_counts"] == {"ESTALE": 1}
        assert (phase["ops"], phase["latency"]["n"]) == (2, 2)
        assert _raw(tmp_path, record, 0, "steady")["agent_ops"] == [3]
        return
    case = _unit_case(name)
    _arm(case, monkeypatch)
    _, record = run_ranks(case.scenario, tmp_path, case.params, 2, monkeypatch)
    name_, ops = _FAILED_PHASES[name]
    phase = next(p for p in record["phases"] if p["name"] == name_)
    assert phase["errno_counts"] == {errno.errorcode[case.code]: 1}
    assert phase["latency"]["n"] == phase["ops"]
    if ops is not None:
        assert phase["ops"] == ops


def _agent_units(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One agent's 3 steps each lstat 10 shared files and read 2, and an EIO ends
    the first steady read, so the step goes on but is not an op, `errno_counts`
    holds it, every step counts in `agent_ops`, and `checked` counts the 35
    lstats and reads of 36 that ended on what they judge."""
    code, record = _agent_run(tmp_path, monkeypatch, errno.EIO)
    checked = {s["property"]: s["checked"] for s in record["semantics"]}
    steady = next(p for p in record["phases"] if p["name"] == "steady")
    assert (code, steady["ops"], checked["no_estale"]) == (4, 2, 35)
    assert steady["errno_counts"] == {"EIO": 1}
    assert _raw(tmp_path, record, 0, "steady")["agent_ops"] == [3]


def _agent_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> tuple[int, dict[str, Any]]:
    """Run one agent of 3 steps on a shared tree whose first steady read raises
    `code`, and return the exit code and the record."""
    real = posix.read_full
    calls = iter(range(1, 10**6))

    def read_full(fd: int, view: memoryview) -> int:
        # An agent starts with 10 reads, so call 11 is the first of steady.
        if next(calls) == 11:
            raise OSError(code, "injected")
        return real(fd, view)

    monkeypatch.setattr(agent, "read_full", read_full)
    params = {
        "num_files": 10,
        "total_bytes": 10000,
        "size_distribution": "fixed",
        "iterations": 3,
        "search_files": 2,
        "edit_files": 2,
        "peer_reads": 0,
        "keep": True,
        "share": "tree",
    }
    target = tmp_path / "target"
    target.mkdir()
    exit_code = runner.run_job(
        "agent.session", str(target), params, tmp_path / "out", environ={}
    )
    record = json.loads(next((tmp_path / "out").glob("*.json")).read_text())
    return exit_code, record


@pytest.mark.parametrize(
    ("writer", "reader_fault"),
    [
        (None, False),
        ("read", False),
        ("read", True),
        ("close", False),
        ("close", True),
        ("read close", False),
    ],
)
def test_writer_final_read_fault_names_the_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    writer: str | None,
    reader_fault: bool,
) -> None:
    """A writer's final read whose read or close meets EIO names the call and the
    path, both when both do, and a reader's EIO of the race follows it in the
    message as the reader's failure. Every rank exits 4, and 0 with no fault. The
    writer and the reader take turns on one clock in `race` (`_race_in_turns`),
    so the reader judges 4 race reads whatever the host does."""
    from test_fault_continuation import _race_in_turns

    timing = _race_in_turns(monkeypatch)
    injectors = [
        _Injector(monkeypatch, call, errno.EIO, "/boards/b0")
        for call in ("" if writer is None else writer).split()
    ]
    for inj in injectors:
        _arm_method(
            monkeypatch,
            swarm_board.BoardScenario,
            "verify",
            inj,
            lambda s, *a: s._own is not None,
        )
    if reader_fault:
        reader = _Injector(monkeypatch, "read", errno.EIO, "/boards/b0")
        _arm_method(
            monkeypatch,
            swarm_board.BoardScenario,
            "_race",
            reader,
            lambda s, *a: s._own is None,
        )
    params = {**_BOARD, "check": "size", "publish": "replace"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch, **timing)
    assert [inj.raised for inj in injectors] == [1] * len(injectors)
    if writer is None:
        assert (codes, record["error"]) == ([0, 0], None)
        return
    message = {
        "read": (
            "verify faults: read EIO 1, first writer r0 final read of board b0: read "
            "of <w>/boards/b0 raised EIO; 0 of 1 files checked"
        ),
        "close": (
            "verify faults: close EIO 1, first writer r0 final read of board b0: "
            "close of <w>/boards/b0 raised EIO; 1 of 1 files checked"
        ),
        "read close": (
            "verify faults: close EIO 1, read EIO 1, first writer r0 final read of "
            "board b0: read of <w>/boards/b0 raised EIO; 0 of 1 files checked"
        ),
    }[writer]
    if reader_fault:
        message += (
            "; rank 1 also failed, io_error: race faults: read EIO 1, first reader r1 "
            "board b0 read 1: read of <w>/boards/b0 raised EIO; 4 of 4 reads checked"
        )
    assert (codes, record["error"]["kind"], record["error"]["rank"]) == (
        [4, 4],
        "scenario_error",
        0,
    )
    assert _scrub(record["error"]["message"], tmp_path) == message


@pytest.mark.parametrize(
    ("wrong", "close", "kind", "message"),
    [
        (
            True,
            True,
            "verify_mismatch",
            (
                "board <w>/boards/b0 is not generation 6; verify faults: close EIO "
                "1, first writer r0 final read of board b0: close of <w>/boards/b0 "
                "raised EIO; 1 of 1 files checked"
            ),
        ),
        (
            False,
            True,
            "scenario_error",
            (
                "verify faults: close EIO 1, first writer r0 final read of board b0: "
                "close of <w>/boards/b0 raised EIO; 1 of 1 files checked"
            ),
        ),
        (True, False, "verify_mismatch", "board <w>/boards/b0 is not generation 6"),
        (False, False, None, None),
    ],
)
def test_writer_wrong_final_board_keeps_its_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wrong: bool,
    close: bool,
    kind: str | None,
    message: str | None,
) -> None:
    """A writer's final read of its board that returns wrong bytes fails the run as
    `verify_mismatch`, and an EIO of the close after that read follows the
    mismatch in its message. Right bytes with that close fail as `scenario_error`
    naming the close."""
    closing = _Injector(monkeypatch, "close", errno.EIO, "/boards/b0")
    garbler = _Garbler(monkeypatch, "/boards/b0", 1)
    for armed, on in ((closing, close), (garbler, wrong)):
        if on:
            _arm_method(
                monkeypatch,
                swarm_board.BoardScenario,
                "_final_board",
                armed,
                lambda s, *a: s._own is not None,
            )
    codes, record = run_ranks("swarm.board", tmp_path, _BOARD, 2, monkeypatch)
    error = record["error"]
    assert (closing.raised, garbler.flipped) == (int(close), int(wrong))
    assert (codes, error and (error["kind"], _scrub(error["message"], tmp_path))) == (
        [0, 0] if kind is None else [4, 4],
        None if kind is None else (kind, message),
    )


@pytest.mark.parametrize("close", [True, False], ids=["close-eio", "close-ok"])
def test_held_writer_replaced_board_keeps_its_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close: bool
) -> None:
    """A held writer's board path that names a copy of the board, not the file it
    appended through, fails the run as `verify_mismatch`, and an EIO of the close
    after the writer's final read follows the mismatch in its message."""
    real = swarm_board.BoardScenario._final_board

    def final_board(self: Any, *args: Any) -> Any:
        if self._own is not None:
            shutil.copy(self._own, f"{self._own}.copy")
            os.replace(f"{self._own}.copy", self._own)
        return real(self, *args)

    monkeypatch.setattr(swarm_board.BoardScenario, "_final_board", final_board)
    # The writer's first close of the board is that of its held fd.
    closes = itertools.count()
    closing = _Injector(
        monkeypatch, "close", errno.EIO, "/boards/b0", lambda p: next(closes) == 1
    )
    if close:
        _arm_method(
            monkeypatch,
            swarm_board.BoardScenario,
            "_final_board",
            closing,
            lambda s, *a: s._own is not None,
        )
    params = {**_BOARD, "publish": "append", "writer_fd": "held"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    error = record["error"]
    message = _scrub(error["message"], tmp_path)
    closed = (
        "; verify faults: close EIO 1, first writer r0 final read of board b0: "
        "close of <w>/boards/b0 raised EIO; 1 of 1 files checked"
        if close
        else ""
    )
    assert (closing.raised, codes, error["kind"]) == (
        int(close),
        [4, 4],
        "verify_mismatch",
    )
    assert re.fullmatch(
        rf"board <w>/boards/b0 names inode \d+, but writer r0 appended through "
        rf"inode \d+{closed}",
        message,
    ), message


@pytest.mark.parametrize(
    ("policy", "call", "syscall"),
    [
        (CachePolicy.COLD, "open", "open"),
        (CachePolicy.COLD, "posix_fadvise", "fadvise"),
        (CachePolicy.COLD, "close", "close"),
        (CachePolicy.WARM, "open", "open"),
        (CachePolicy.WARM, "readv", "read"),
        (CachePolicy.WARM, "close", "close"),
    ],
)
@pytest.mark.parametrize("code", [errno.ESTALE, errno.EIO])
def test_cache_pass_fault_names_the_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy: CachePolicy,
    call: str,
    syscall: str,
    code: int,
) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"x" * 4096)
    real = getattr(os, call)

    def failing(*args: Any, **kwargs: Any) -> Any:
        if call == "open" and args[0] != str(path):
            return real(*args, **kwargs)
        if call == "close":
            real(*args)
        raise OSError(code, "injected", str(path) if call == "open" else None)

    monkeypatch.setattr(os, call, failing)
    with pytest.raises(ScenarioError) as caught:
        cache.prepare(policy, [str(path)])
    errname = errno.errorcode[code]
    assert (caught.value.kind, caught.value.message) == (
        ErrorKind.IO_ERROR,
        f"{policy.value} preparation: {syscall} of {path} raised {errname}",
    )


@pytest.mark.parametrize("close", [None, errno.EIO])
def test_cold_pass_fstat_fault_survives_its_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close: int | None
) -> None:
    """A `COLD` pass whose fstat raises ESTALE fails as `io_error` naming the
    fstat, and when the close after it raises EIO, naming the close after it."""
    path = tmp_path / "f"
    path.write_bytes(b"x" * 4096)
    stat = _Injector(monkeypatch, "fstat", errno.ESTALE, "/f")
    shut = _Injector(monkeypatch, "close", close or errno.EIO, "/f")
    with (
        stat.on(True),
        shut.on(close is not None),
        pytest.raises(ScenarioError) as caught,
    ):
        cache.prepare(CachePolicy.COLD, [str(path)])
    words = f"cold preparation: fstat of {path} raised ESTALE"
    if close is not None:
        words = f"{words}; close of {path} raised EIO"
    info = runner.error_info(caught.value, 0)
    assert (info.kind, info.message, shut.raised) == (
        ErrorKind.IO_ERROR,
        words,
        close is not None,
    )


_EIGHT = b"01234567"


def _publish_file_digest(path: str) -> tuple[tuple[int, str] | Fault, Fault | None]:
    """Read `path` by `_read_file` through an 8-byte buffer, hashing each chunk,
    and return its length and blake2b hex digest, or its `Fault`, and the close's
    `Fault`."""
    digest = hashlib.blake2b()
    member = swarm_publish._MemberRead(path, 0, 8, "", None)
    got, shut = swarm_publish._read_file(
        member, memoryview(bytearray(8)), digest.update
    )
    return (got if isinstance(got, Fault) else (got, digest.hexdigest())), shut


@pytest.mark.parametrize(
    ("read", "call", "healthy"),
    [
        pytest.param(faults.read_whole_and_close, "read", _EIGHT, id="read_whole"),
        pytest.param(
            faults.read_digest_and_close,
            "read",
            hashlib.blake2b(_EIGHT).digest(),
            id="read_digest",
        ),
        pytest.param(
            lambda p: faults.read_into_and_close(p, memoryview(bytearray(8))),
            "read",
            8,
            id="read_into",
        ),
        pytest.param(
            lambda p: agent._read_checked_and_close(p, AlignedBuffer(4096)),
            "read",
            8,
            id="agent-checked",
        ),
        pytest.param(
            _publish_file_digest,
            "read",
            (8, hashlib.blake2b(_EIGHT).hexdigest()),
            id="publish",
        ),
        pytest.param(
            agent._digest, "read", hashlib.blake2b(_EIGHT).hexdigest(), id="agent"
        ),
        pytest.param(
            agent._read_shared_file,
            "read",
            agent._SharedFileRead(8, hashlib.blake2b(_EIGHT).hexdigest()),
            id="agent-shared",
        ),
        pytest.param(coord._read_mark, "pread", _EIGHT, id="pingpong"),
        pytest.param(
            lambda p: coord._read_counter_file(p, None),
            "pread",
            _EIGHT,
            id="lock-counter",
        ),
        pytest.param(
            data._file_digest, "read", hashlib.blake2b(_EIGHT).digest(), id="data"
        ),
        pytest.param(
            lambda p: agent._read_last_note(p, 4), "pread", 4, id="agent-note"
        ),
    ],
)
@pytest.mark.parametrize("failing", ["none", "close", "both"])
def test_reader_keeps_what_it_read_beside_a_failed_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read: Callable[[str], object],
    call: str,
    healthy: object,
    failing: str,
) -> None:
    """A reader returns what a whole read got, or the `Fault` of a read that
    raised EIO, beside the `Fault` of a close that raised ESTALE after it."""
    path = tmp_path / "f"
    path.write_bytes(_EIGHT)
    reading = _Injector(monkeypatch, call, errno.EIO, "/f")
    closing = _Injector(monkeypatch, "close", errno.ESTALE, "/f")
    with reading.on(failing == "both"), closing.on(failing != "none"):
        got = read(str(path))
    want = {
        "none": (healthy, None),
        "close": (healthy, Fault("close", "ESTALE", str(path))),
        "both": (
            Fault(call, "EIO", str(path)),  # type: ignore[arg-type]
            Fault("close", "ESTALE", str(path)),
        ),
    }[failing]
    assert (got, closing.raised) == (want, failing != "none")


@pytest.mark.parametrize("publish", ["rewrite", "replace"])
def test_board_storage_error_stands_beside_its_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    publish: str,
) -> None:
    """A visibility ESTALE that the checks judge as no poll stays in an ok
    run's checks and in the text report beside them, and an ENOENT is the missing
    board that close_to_open counts."""
    case = _case(_board_cases(), "board-size-visibility-stat-ESTALE")
    params = {**case.params, "publish": publish}
    inj = _arm(case, monkeypatch)
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    monkeypatch.undo()
    checks = {
        s["property"]: (s["checked"], s["violations"], s["faults"])
        for s in record["semantics"]
    }
    race = "inplace_atomic" if publish == "rewrite" else "atomic_replace"
    assert (inj.raised, codes) == (1, [0, 0])
    # An in-place rewrite on a local mount may tear a race read, which the race
    # property, promised nowhere here, counts, so only its faults are asserted.
    assert {p: c for p, c in checks.items() if p != race} == {
        "close_to_open": (3, 0, {"stat ESTALE": 1}),
        "visible_within_timeout": (3, 0, {"stat ESTALE": 1}),
    }
    assert checks[race][2] == {}
    assert main(["report", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out.splitlines()
    rows = [ln.split() for ln in out if "ESTALE" in ln]
    assert [(r[1], r[3], r[5], r[6], " ".join(r[7:10])) for r in rows] == [
        ("swarm.board", "close_to_open", "3", "0", "stat ESTALE 1"),
        ("swarm.board", "visible_within_timeout", "3", "0", "stat ESTALE 1"),
    ]


def test_board_visibility_enoent_is_a_missing_board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(_board_cases(), "board-size-visibility-stat-ENOENT")
    params = {**case.params, "publish": "rewrite"}
    _arm(case, monkeypatch)
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    check = next(s for s in record["semantics"] if s["property"] == "close_to_open")
    doc = _raw(tmp_path, record, 1, "visibility")
    assert codes == [4, 4]
    assert (check["checked"], check["violations"], check["faults"]) == (3, 1, {})
    assert _scrub(check["example"], tmp_path) == (
        "reader r1 board <w>/boards/b0 round 1: stat of <w>/boards/b0 raised ENOENT, "
        "published 2"
    )
    assert doc["witness"]["close_to_open"]["kind"] == "missing"


@pytest.mark.parametrize(
    ("case_id", "calls", "misses", "met"),
    [
        # Round 1's stat finds no board, so that poll makes no read.
        (
            "board-size-visibility-stat-ENOENT",
            {"open": 2, "read": 2, "stat": 3},
            {"stat ENOENT": 1},
            {},
        ),
        # The read's ENOENT is a fault, and the poll's next try stats and reads
        # the board.
        (
            "board-size-visibility-read-ENOENT",
            {"open": 4, "read": 4, "stat": 4},
            {},
            {"read ENOENT": 1},
        ),
        (
            "board-digest-visibility-open-ENOENT",
            {"open": 3, "read": 2},
            {"open ENOENT": 1},
            {},
        ),
        # The ESTALE parks the poll, and its next try stats and reads the board.
        (
            "board-size-visibility-stat-ESTALE",
            {"open": 3, "read": 3, "stat": 4},
            {},
            {"stat ESTALE": 1},
        ),
        # The held fd dies at the ESTALE, so the next try opens the board again.
        (
            "board-held-visibility-pread-ESTALE",
            {"fstat": 4, "open": 2, "pread": 4},
            {},
            {"pread ESTALE": 1},
        ),
        # Under check=held an ENOENT of the phase's first open is a fault, and
        # round 0 opens the board again.
        (
            "board-held-visibility-open-ENOENT",
            {"fstat": 3, "open": 2, "pread": 3},
            {},
            {"open ENOENT": 1},
        ),
    ],
)
def test_board_counts_calls_and_misses_by_syscall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    calls: dict[str, int],
    misses: dict[str, int],
    met: dict[str, int],
) -> None:
    """A reader's visibility doc counts every call it made on the board by
    syscall, and each try that found no board by syscall and errno, beside the
    faults. Each of the 3 rounds sees its generation on its first try."""
    case = _case(_board_cases(), case_id)
    inj = _arm(case, monkeypatch)
    codes, record = run_ranks("swarm.board", tmp_path, case.params, 2, monkeypatch)
    doc = _raw(tmp_path, record, 1, "visibility")
    assert (inj.raised, codes) == (1, case.codes)
    assert (doc["calls"], doc["misses"], doc["faults"]) == (calls, misses, met)


def _hold_race_writer(mp: pytest.MonkeyPatch, release_at: int | None) -> None:
    """Hold the `swarm.board` writer's race phase until the reader is about to
    make its race `stat` number `release_at`, or, when None, until the reader's
    race starts, and hold the reader there until the writer has published every
    generation, so the reader's tries see a known sequence of boards."""
    go, done = threading.Event(), threading.Event()
    local = threading.local()
    real_race = swarm_board.BoardScenario._race
    real_stat = faults.stat_size

    def release() -> None:
        go.set()
        assert done.wait(HANG_S)

    def race(self: Any, *args: Any) -> None:
        if self._own is not None:
            assert go.wait(HANG_S)
            try:
                real_race(self, *args)
            finally:
                done.set()
            return
        local.stats = 0
        if release_at is None:
            release()
        local.on = True
        try:
            real_race(self, *args)
        finally:
            local.on = False

    def stat_size(path: Any) -> Any:
        if getattr(local, "on", False):
            local.stats += 1
            if local.stats == release_at:
                release()
        return real_stat(path)

    mp.setattr(swarm_board.BoardScenario, "_race", race)
    mp.setattr(swarm_board, "stat_size", stat_size)


@pytest.mark.parametrize(
    ("case_id", "release_at", "calls", "misses", "met", "tries"),
    [
        # Try 1's stat finds no board. Try 2 reads generation 3, try 3 finds its
        # size unchanged and reads nothing, and try 4 reads the final board.
        (
            "board-size-race-stat-ENOENT",
            4,
            {"open": 2, "read": 2, "stat": 4},
            {"stat ENOENT": 1},
            {},
            4,
        ),
        # Each try stats and reads the board again. Try 1's open finds no board.
        (
            "board-digest-race-open-ENOENT",
            None,
            {"open": 2, "read": 1, "stat": 2},
            {"open ENOENT": 1},
            {},
            2,
        ),
        # The phase opens the board once. The ESTALE kills the held fd, so try 2
        # opens the board again and reads it whole.
        (
            "board-held-race-pread-ESTALE",
            None,
            {"fstat": 2, "open": 2, "pread": 2},
            {},
            {"pread ESTALE": 1},
            2,
        ),
    ],
)
def test_board_race_counts_calls_and_misses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    release_at: int | None,
    calls: dict[str, int],
    misses: dict[str, int],
    met: dict[str, int],
    tries: int,
) -> None:
    """A reader's race doc counts every call of its tries by syscall, and each
    try that found no board by syscall and errno, beside the faults."""
    case = _case(_board_cases(), case_id)
    inj = _arm(case, monkeypatch)
    _hold_race_writer(monkeypatch, release_at)
    codes, record = run_ranks("swarm.board", tmp_path, case.params, 2, monkeypatch)
    doc = _raw(tmp_path, record, 1, "race")
    assert (inj.raised, codes) == (1, case.codes)
    assert (doc["calls"], doc["misses"], doc["faults"], doc["tries"]) == (
        calls,
        misses,
        met,
        tries,
    )


def test_board_quiet_polls_count_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The quiet polls before each of the 3 rounds count in `quiet_calls`, at
    least one stat a round, and leave `calls` as a run without them counts it."""
    params = {**_BOARD, "check": "size", "publish": "replace", "quiet_ms": 5}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    doc = _raw(tmp_path, record, 1, "visibility")
    quiet = doc["quiet_calls"]
    assert codes == [0, 0]
    assert (doc["calls"], doc["misses"], sorted(quiet), quiet["stat"] >= 3) == (
        {"open": 3, "read": 3, "stat": 3},
        {},
        ["stat"],
        True,
    )


def test_publish_storage_error_keeps_an_earlier_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An evaluate read that finds a short file and then meets ESTALE on the next
    file of the same attempt keeps the short file as a close_to_open violation, and
    verify's rereads of both attempts find them whole."""
    real = swarm_publish._read_file
    calls: list[str] = []

    def read_file(
        member: swarm_publish._MemberRead,
        buf: memoryview,
        hash_chunk: Callable[[memoryview], None] | None,
    ) -> tuple[int | Fault, Fault | None]:
        got, shut = real(member, buf, hash_chunk)
        path = member.path
        if "/p0/a0/" in path and getattr(armed, "on", False):
            calls.append(path)
            if len(calls) == 1 and not isinstance(got, Fault):
                return got - 1, shut
            if len(calls) == 2:
                return Fault("read", "ESTALE", path), None
        return got, shut

    armed = threading.local()
    real_evaluate = swarm_publish.PublishScenario._evaluate

    def evaluate(self: Any, *args: Any) -> Any:
        armed.on = self._src is None
        try:
            return real_evaluate(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(swarm_publish, "_read_file", read_file)
    monkeypatch.setattr(swarm_publish.PublishScenario, "_evaluate", evaluate)
    params = {**_case(_evaluator_cases(), "publish-evaluate-read-ESTALE").params}
    codes, record = run_ranks("swarm.publish", tmp_path, params, 2, monkeypatch)
    check = next(s for s in record["semantics"] if s["property"] == "close_to_open")
    assert (len(calls), codes, record["error"]["kind"]) == (
        2,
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


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("git") is None, reason="no git")
def test_checkout_storage_error_stands_beside_its_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It starts git children and took 1.5 s or more in each of two local 2-CPU runs,
    so it runs with the integration tests."""
    case = _case(_evaluator_cases(), "checkout-read-ESTALE")
    inj = _arm(case, monkeypatch)
    codes, record = run_ranks(
        case.scenario, tmp_path, case.params, case.ranks, monkeypatch
    )
    check = next(s for s in record["semantics"] if s["property"] == "close_to_open")
    assert (inj.raised, codes, record["status"]) == (1, [0, 0], "ok")
    assert (check["violations"], check["faults"]) == (0, {"read ESTALE": 1})


def test_a_tree_retry_of_a_version_read_whole_later_is_a_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The injected ENOENT of the reader's first open of a version file, the first
    file of version 0, is a retry when its op meets it, since the round that
    writes version 2 removes version 0 under `keep_versions` 1, so it counts in
    neither `ops` nor `errno_counts`. The writer starts its rounds only after the
    reader's next read, which reads version 0 whole, so no removal explains the
    ENOENT, and `atomic_replace` counts it as a missing file of read 1, which
    fails the run on both ranks with `verify_mismatch`. The check counts every op,
    that read, and the reread. The writer then removes versions 0 to 2, so a slow
    reader may meet more ENOENTs than the one injected, each a retry that no
    later read takes back."""
    case = _case(iter(_replace_cases()), "replace-tree-version-open-ENOENT")
    params = {**case.params, "keep_versions": 1}
    inj = _arm(dataclasses.replace(case, params=params), monkeypatch)
    real_op, real_mutate = (
        coord.ReplaceScenario._tree_op,
        coord.ReplaceScenario._mutate,
    )
    reads = itertools.count(1)
    read_twice = threading.Event()

    def tree_op(self: coord.ReplaceScenario, *args: Any) -> Any:
        got = real_op(self, *args)
        if next(reads) == 2:
            read_twice.set()
        return got

    def mutate(self: coord.ReplaceScenario, *args: Any) -> None:
        assert read_twice.wait(HANG_S)
        real_mutate(self, *args)

    monkeypatch.setattr(coord.ReplaceScenario, "_tree_op", tree_op)
    monkeypatch.setattr(coord.ReplaceScenario, "_mutate", mutate)
    codes, record = run_ranks(case.scenario, tmp_path, params, 2, monkeypatch)
    phase = next(p for p in record["phases"] if p["name"] == "replace")
    doc = _raw(tmp_path, record, 1, "replace")
    retries = doc["faults"].get("open ENOENT", 0)
    w = f"{tmp_path}/prism-{record['run_id']}"
    message = (
        f"atomic_replace violated 1 of {phase['ops'] + 2}, first reader 1 "
        f"{w}/t0.CURRENT: open of {w}/t0.v000000/f00000 raised ENOENT on read 1"
    )
    assert (inj.raised, codes, phase["errno_counts"], set(doc["faults"])) == (
        1,
        [4, 4],
        {},
        {"open ENOENT"},
    )
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": message,
        "rank": 1,
        "capability": None,
    }
    assert retries >= 1
    assert doc["reads"] == phase["ops"] + retries == phase["latency"]["n"] + retries


def _fail_write(mp: pytest.MonkeyPatch, name: str, code: int) -> None:
    """Make every `os.write` to a file whose path ends in `name` raise `code`."""
    real_write = os.write

    def write(fd: int, data: Any) -> int:
        if os.readlink(f"/proc/self/fd/{fd}").endswith(name):
            raise OSError(code, "injected")
        return real_write(fd, data)

    mp.setattr(os, "write", write)


def test_deferred_close_joins_a_rejected_direct_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deferred close that raised EIO behind the phase's `direct_io_unsupported`,
    a `data.write` with `io_mode=direct` and `durability=none` whose second write
    gave EINVAL, fails the run as `io_error` naming both."""
    _fail_write(monkeypatch, "/f1-s65536.bin", errno.EINVAL)
    closing = _Injector(monkeypatch, "close", errno.EIO, "/f0-s65536.bin")
    _arm_method(monkeypatch, runner, "drain_deferred", closing, lambda *a: True)
    params = {
        "duration_s": None,
        "file_size": ["64KiB"],
        "files_per_rank": 2,
        "io_mode": "direct",
        "durability": "none",
    }
    codes, record = run_ranks("data.write", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    assert (closing.raised, codes, error["kind"]) == (1, [4], "io_error"), error
    want = r"O_DIRECT write gave EINVAL .*; close of \S+/f0-s65536\.bin raised EIO"
    assert re.fullmatch(want, error["message"]), error


def test_deferred_close_joins_a_scenario_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deferred close that raised EIO behind an op's raw `OSError`, the
    `scenario_error` of a `metadata.create` with `durability=none`, fails the run
    as `io_error` naming both."""
    real_open = os.open

    def open_(path: Any, flags: int, *rest: Any, **kw: Any) -> int:
        if str(path).endswith("/f0000001"):
            raise OSError(errno.EEXIST, "injected", str(path))
        return real_open(path, flags, *rest, **kw)

    monkeypatch.setattr(os, "open", open_)
    closing = _Injector(monkeypatch, "close", errno.EIO, "/f0000000")
    _arm_method(monkeypatch, runner, "drain_deferred", closing, lambda *a: True)
    params = {"files_per_rank": 2, "duration_s": None, "durability": "none"}
    codes, record = run_ranks("metadata.create", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    assert (closing.raised, codes, error["kind"]) == (1, [4], "io_error"), error
    want = r"\[Errno 17\] injected: '\S+/f0000001'; close of \S+/f0000000 raised EIO"
    assert re.fullmatch(want, error["message"]), error


def test_forked_agent_close_fault_joins_a_failed_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An agent's deferred close that raised EIO after the rank's steady phase
    failed with `scenario_error` fails the run as `io_error` naming both."""
    closing = _Injector(monkeypatch, "close", errno.EIO, ".log")
    fork = agent.AgentSession._fork_agents
    gather = agent.AgentSession._gather

    def armed_fork(self: agent.AgentSession, *args: Any) -> None:
        with closing.on(True):
            fork(self, *args)

    def failing_gather(self: agent.AgentSession, phase: Any, *args: Any) -> Any:
        got = gather(self, phase, *args)
        if phase.name == "steady":
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "gather failed")
        return got

    monkeypatch.setattr(agent.AgentSession, "_fork_agents", armed_fork)
    monkeypatch.setattr(agent.AgentSession, "_gather", failing_gather)
    params = {**_AGENT, "agents_per_rank": 2, "durability": "none"}
    codes, record = run_ranks("agent.session", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    assert (codes, error["kind"]) == ([4], "io_error"), error
    want = (
        r"gather failed; agent 0: close of \S+/r00000\.log raised EIO; "
        r"agent 1: close of \S+/r00001\.log raised EIO"
    )
    assert re.fullmatch(want, error["message"]), error


def test_deferred_close_joins_a_client_out_of_descriptors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deferred close that raised EIO behind an op whose open gave EMFILE, a
    client out of descriptors, fails the run as `io_error` naming both."""
    real_open = os.open

    def open_(path: Any, flags: int, *rest: Any, **kw: Any) -> int:
        if str(path).endswith("/f1-s65536.bin"):
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), str(path))
        return real_open(path, flags, *rest, **kw)

    monkeypatch.setattr(os, "open", open_)
    closing = _Injector(monkeypatch, "close", errno.EIO, "/f0-s65536.bin")
    _arm_method(monkeypatch, runner, "drain_deferred", closing, lambda *a: True)
    params = {
        "duration_s": None,
        "file_size": ["64KiB"],
        "files_per_rank": 2,
        "durability": "none",
    }
    codes, record = run_ranks("data.write", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    assert (closing.raised, codes, error["kind"]) == (1, [4], "io_error"), error
    want = (
        r"\[Errno 24\] Too many open files: '\S+/f1-s65536\.bin'; "
        r"EMFILE: the client ran out of file descriptors, a client limit and not a "
        r"storage error; raise RLIMIT_NOFILE or fs\.file-max; "
        r"close of \S+/f0-s65536\.bin raised EIO"
    )
    assert re.fullmatch(want, error["message"]), error


def test_deferred_close_alone_names_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deferred close that raised EIO after every op succeeded fails the run as
    `io_error`, worded as every other failed close."""
    closing = _Injector(monkeypatch, "close", errno.EIO, "/f0-s65536.bin")
    _arm_method(monkeypatch, runner, "drain_deferred", closing, lambda *a: True)
    params = {
        "duration_s": None,
        "file_size": ["64KiB"],
        "files_per_rank": 2,
        "durability": "none",
    }
    codes, record = run_ranks("data.write", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    assert (closing.raised, codes, error["kind"]) == (1, [4], "io_error"), error
    want = r"close of \S+/f0-s65536\.bin raised EIO"
    assert re.fullmatch(want, error["message"]), error


@pytest.mark.parametrize(
    ("durability", "fsync", "want"),
    [
        ("fsync", True, r"fsync of {f} raised EIO; close of {f} raised EIO"),
        ("fsync", False, r"close of {f} raised EIO"),
        ("close", False, r"close of {f} raised EIO"),
        ("none", False, r"close of {f} raised EIO"),
    ],
)
def test_fsspec_create_close_fault_is_named(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    durability: str,
    fsync: bool,
    want: str,
) -> None:
    """A `metadata.create` op with `api=fsspec` whose file's close raised EIO, alone
    or after an fsync that raised EIO, fails the run as `io_error` naming each
    call and the file."""
    from fsspec.implementations.local import LocalFileOpener

    name = "/f0000000"
    real_close, real_fsync = LocalFileOpener.close, os.fsync
    closes: list[str] = []

    def close(self: Any) -> None:
        hit = str(self.path).endswith(name) and not self.closed and not closes
        real_close(self)
        if hit:
            closes.append(str(self.path))
            raise OSError(errno.EIO, "injected", str(self.path))

    def fsync_(fd: int) -> None:
        if fsync and os.readlink(f"/proc/self/fd/{fd}").endswith(name):
            raise OSError(errno.EIO, "injected")
        real_fsync(fd)

    monkeypatch.setattr(LocalFileOpener, "close", close)
    monkeypatch.setattr(os, "fsync", fsync_)
    params = {
        "files_per_rank": 2,
        "duration_s": None,
        "file_size": 64,
        "api": "fsspec",
        "durability": durability,
    }
    codes, record = run_ranks("metadata.create", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    assert (len(closes), codes, error["kind"]) == (1, [4], "io_error"), error
    assert re.fullmatch(want.format(f=r"\S+/f0000000"), error["message"]), error


@pytest.mark.parametrize(
    ("owner", "params", "ranks", "name"),
    [
        pytest.param(
            metadata.StatScenario,
            {"files_per_rank": 2, "duration_s": None, "file_size": 64},
            1,
            "/f0000000",
            id="metadata-setup-file",
        ),
        pytest.param(
            coord.PingPongScenario,
            {"rounds": 2, "payload_size": 64, "pairing": "same_node"},
            2,
            "/flag",
            id="pingpong-flag",
        ),
    ],
)
def test_lone_close_fault_names_its_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner: Any,
    params: dict[str, Any],
    ranks: int,
    name: str,
) -> None:
    """A close of a file the run made that raised EIO after the calls before it
    succeeded fails the run as `io_error` naming the close."""
    closing = _Injector(monkeypatch, "close", errno.EIO, name)
    for method in ("setup", "run_phase"):
        _arm_method(monkeypatch, owner, method, closing, lambda *a: True)
    codes, record = run_ranks(owner.name, tmp_path, params, ranks, monkeypatch)
    error = record["error"]
    assert (closing.raised, codes[0], error["kind"]) == (1, 4, "io_error"), error
    assert re.fullmatch(rf"close of \S+{name} raised EIO", error["message"]), error


@pytest.mark.parametrize("name", [".tmp", "/out"], ids=["temp-file", "out-dir"])
def test_record_close_fault_names_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A close that raised EIO while rank 0 wrote the record, of a temp file or of
    the dir it fsyncs, fails the run as `io_error` naming the close. The rank's
    own clock times its one sleep, so the sleep's verify passes on a loaded
    host."""
    closing = _Injector(monkeypatch, "close", errno.EIO, name)
    _arm_method(monkeypatch, runner, "_save", closing, lambda *a: True)
    codes, record = run_ranks(
        "selftest.sleep", tmp_path, {"ops": 1}, 1, monkeypatch, own_clock=PacedClock
    )
    error = record["error"]
    assert (closing.raised, codes, error["kind"]) == (1, [4], "io_error"), error
    want = rf"cannot write the record to \S+: close of \S+{re.escape(name)} raised EIO"
    assert re.fullmatch(want, error["message"]), error


def test_cold_pass_fadvise_fault_names_its_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `COLD` pass whose fadvise raised EIO and whose close then raised EIO fails
    as `io_error` naming both, as the `WARM` pass does."""
    path = tmp_path / "f"
    path.write_bytes(b"x" * 4096)

    def fadvise(fd: int, *args: Any) -> None:
        raise OSError(errno.EIO, "injected")

    monkeypatch.setattr(os, "posix_fadvise", fadvise)
    shut = _Injector(monkeypatch, "close", errno.EIO, "/f")
    with shut.on(True), pytest.raises(ScenarioError) as caught:
        cache.prepare(CachePolicy.COLD, [str(path)])
    info = runner.error_info(caught.value, 0)
    words = (
        f"cold preparation: fadvise of {path} raised EIO; close of {path} raised EIO"
    )
    assert (info.kind, info.message, shut.raised) == (ErrorKind.IO_ERROR, words, 1)


def test_fd_exhaustion_behind_a_close_fault_is_an_io_error() -> None:
    """An EMFILE in flight when a close failed reports the close's `io_error`, not
    the `scenario_error` of a client out of descriptors."""
    err = faults.close_failed(
        OSError(errno.EMFILE, "Too many open files"), Fault("close", "EIO", "/t/f")
    )
    assert isinstance(err, Exception)
    info = runner.error_info(err, 0)
    words = (
        "[Errno 24] Too many open files; EMFILE: the client ran out of file "
        "descriptors, a client limit and not a storage error; raise RLIMIT_NOFILE "
        "or fs.file-max; close of /t/f raised EIO"
    )
    assert (info.kind, info.message) == (ErrorKind.IO_ERROR, words)


SPENT = (
    "EMFILE: the client ran out of file descriptors, a client limit and not a "
    "storage error; raise RLIMIT_NOFILE or fs.file-max"
)
"""The words of `errors.fd_exhaustion` for an EMFILE."""


@pytest.mark.parametrize("io", [False, True], ids=["oserror", "io-error"])
def test_fd_exhaustion_words_that_a_note_holds_appear_once(io: bool) -> None:
    """An EMFILE, raised or the cause of an `io_error`, whose notes already hold
    the client limit's words, as the limit of a later open that joined them does,
    is a `scenario_error` that names those words once."""
    spent = OSError(errno.EMFILE, "Too many open files", "/t/f")
    err: Exception = spent
    if io:
        err = IoError("read of /t/f failed")
        err.__cause__ = spent
    note = f"open of /t/g raised {SPENT}"
    vars(err).setdefault("__notes__", []).append(note)
    info = runner.error_info(err, 0)
    lead = "read of /t/f failed" if io else "[Errno 24] Too many open files: '/t/f'"
    assert (info.kind, info.message) == (ErrorKind.SCENARIO_ERROR, f"{lead}; {note}")


def test_close_fault_keeps_the_rank_and_details() -> None:
    """The `io_error` that a close fault makes of a `PrismError` keeps its rank and
    details."""
    err = ScenarioError(ErrorKind.SCENARIO_ERROR, "f0 differs", 3, [{"f": 0}])
    failed = faults.close_failed(err, Fault("close", "EIO", "/t/f"))
    assert isinstance(failed, IoError)
    assert (failed.kind, failed.rank, failed.details) == (
        ErrorKind.IO_ERROR,
        3,
        [{"f": 0}],
    )


@pytest.mark.parametrize(
    ("err", "kind", "rank"),
    [
        (VerifyMismatch("f0 differs"), ErrorKind.VERIFY_MISMATCH, 0),
        (
            ScenarioError(ErrorKind.VERIFY_MISMATCH, "f0 differs", 2),
            ErrorKind.VERIFY_MISMATCH,
            2,
        ),
        (RequirementMissing("f0 differs"), ErrorKind.IO_ERROR, 0),
        (OSError(errno.EINVAL, "f0 differs"), ErrorKind.IO_ERROR, 0),
    ],
    ids=["mismatch", "mismatch-of-rank", "refusal", "oserror"],
)
def test_close_fault_keeps_a_mismatch(
    err: Exception, kind: ErrorKind, rank: int
) -> None:
    """A close fault behind wrong data keeps the `verify_mismatch`, with the close
    after its words, since wrong data outranks a storage error. Behind an outcome
    that a caller reads, as a refused requirement or an `OSError`, it is an
    `io_error`, so no caller reads that outcome with a storage error behind it."""
    failed = faults.close_failed(err, Fault("close", "EIO", "/t/f"))
    assert isinstance(failed, Exception)
    info = runner.error_info(failed, 0)
    assert (info.kind, info.rank, info.message) == (
        kind,
        rank,
        f"{err if isinstance(err, OSError) else 'f0 differs'}; close of /t/f raised EIO",
    )
    assert (failed is err) is (kind is ErrorKind.VERIFY_MISMATCH)


def test_direct_probe_delete_failure_keeps_the_probe_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An O_DIRECT probe whose read gave EINVAL, whose close then raised EIO, and
    whose file then could not be deleted, fails as `io_error` naming all three in
    order."""
    closes: list[str] = []

    def probe(path: str) -> bool:
        return ".prism-direct-probe-" in path

    def second_close(path: str) -> bool:
        closes.append(path)
        return probe(path) and closes.count(path) == 2

    reading = _Injector(monkeypatch, "read", errno.EINVAL, "", probe)
    closing = _Injector(monkeypatch, "close", errno.EIO, "", second_close)
    real_unlink = os.unlink

    def unlink(path: Any) -> None:
        real_unlink(path)
        if probe(str(path)):
            raise OSError(errno.EIO, "injected", str(path))

    monkeypatch.setattr(os, "unlink", unlink)
    with reading.on(True), closing.on(True), pytest.raises(IoError) as caught:
        posix.direct_io_supported(str(tmp_path))
    info = runner.error_info(caught.value, 0)
    assert info.kind is ErrorKind.IO_ERROR
    want = (
        r"O_DIRECT read of (\S+) gave EINVAL .*; close of \1 raised EIO; "
        r"unlink of \1 raised EIO, remove \1 by hand"
    )
    assert re.fullmatch(want, info.message), info


def test_reflink_probe_cleanup_failure_keeps_the_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reflink probe that the target refused, whose probe file then could not be
    unlinked, still fails as `missing_dependency` (exit 3), with the unlink named
    after it."""
    real_unlink = os.unlink

    def refuse(*args: Any) -> Any:
        raise OSError(errno.EOPNOTSUPP, "injected")

    def unlink(path: Any) -> None:
        real_unlink(path)
        raise OSError(errno.EIO, "injected", str(path))

    monkeypatch.setattr(workflow, "copy_file", refuse)
    monkeypatch.setattr(os, "unlink", unlink)
    with pytest.raises(RequirementMissing) as caught:
        workflow.probe_reflink(str(tmp_path))
    info = runner.error_info(caught.value, 0)
    assert info.kind is ErrorKind.MISSING_DEPENDENCY
    want = r"reflink not supported on \S+; \[Errno 5\] injected: '\S+-probe-\d+'"
    assert re.fullmatch(want, info.message), info


def test_failed_rank_outranks_a_skipped_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `data.write` with `io_mode=direct` on 2 ranks, where rank 0's O_DIRECT probe
    read gives EINVAL, a skip (exit 3), and rank 1's probe close gives EIO, an
    `io_error` (exit 4), fails the run with rank 1's `io_error` and names rank 0's
    skip after it."""
    probe = ".prism-direct-probe-"
    closes: list[str] = []

    def second_close(path: str) -> bool:
        # Armed on rank 1 only: its probe's first close ends the write, the second
        # the read.
        closes.append(path)
        return probe in path and closes.count(path) == 2

    reading = _Injector(monkeypatch, "read", errno.EINVAL, "", lambda p: probe in p)
    closing = _Injector(monkeypatch, "close", errno.EIO, "", second_close)
    for injector, rank in ((reading, 0), (closing, 1)):
        _arm_method(
            monkeypatch,
            data.DataWrite,
            "setup",
            injector,
            lambda s, ctx, p, rank=rank: ctx.rank.rank == rank,
        )
    params = {
        "duration_s": None,
        "file_size": ["64KiB"],
        "files_per_rank": 2,
        "io_mode": "direct",
    }
    codes, record = run_ranks("data.write", tmp_path, params, 2, monkeypatch)
    error = record["error"]
    assert (reading.raised, closing.raised) == (1, 1)
    assert (codes, record["status"], error["kind"], error["rank"]) == (
        [4, 4],
        "failed",
        "io_error",
        1,
    ), error
    want = (
        rf"close of \S+{probe}\S+ raised EIO; "
        r"rank 0 also failed, direct_io_unsupported: O_DIRECT read of .*"
    )
    assert re.fullmatch(want, error["message"]), error
