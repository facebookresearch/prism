# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The harness home of `agent.tools`: the transcript records, the state file, the
turn database, and the hook script that an agent's harness keeps beside its
workspace, cut from one seeded text pool, the turn parts that write and run them,
and the checks that replay them."""

from __future__ import annotations

import os
import random
import shutil
import sqlite3
from array import array
from collections.abc import Callable, Iterator
from contextlib import suppress
from functools import partial
from hashlib import blake2b
from pathlib import Path
from typing import Protocol, TypeVar

from prism_bench.clock import Clock
from prism_bench.errors import ErrorKind, RequirementMissing, ScenarioError
from prism_bench.scenarios.base import Check
from prism_bench.scenarios.child import ChildRun, ChildTally
from prism_bench.scenarios.swarm_sqlite import corrupt
from prism_bench.storage.faults import (
    Fault,
    close_db,
    close_named,
    missing,
    read_before,
    read_whole_and_close,
    stat_size,
)
from prism_bench.storage.posix import IoError, closing_on_error

TEXT_ALPHABET = b"abcdefghijklmnopqrstuvwxyz0123456789"
"""The bytes of every pad, none of which JSON escapes."""
POOL_BYTES = 1 << 20
"""The size of the seeded text pool, larger than any pad."""
ACTION_PAD = 256
"""The pad of an action record, a tool call with its arguments."""
EVENT_PAD = 128
"""The pad of a progress event record."""
OBSERVATION_CAP = 10_000
"""The longest pad of an observation record, so a call that prints a large file
still writes one bounded record."""
STATE_BYTES = 4096
"""The size of each version of the state file, one page."""
TURN_BYTES = 256
"""The size of the body of a turn's database row, the `row_size` default of
`swarm.sqlite`."""
SETTINGS_BYTES = 512
"""The size of an agent's settings file, which its hooks read."""
HOOK_SOURCE = b"""\
import hashlib
import json
import sys

event = json.load(sys.stdin)
with open(sys.argv[1], "rb") as f:
    settings = f.read()
print(event["t"], event["c"], hashlib.blake2b(settings, digest_size=8).hexdigest())
"""
"""The hook script, which reads a tool call's action record on stdin and the
settings file it is given, and prints the record's turn and call and the settings
file's 8-byte blake2b in hex."""


class _Printed(Protocol):
    """A tool call's run, of which the harness reads what it printed."""

    @property
    def stdout(self) -> bytes: ...


_Run = TypeVar("_Run", bound=_Printed)

_APPEND = os.O_WRONLY | os.O_CREAT | os.O_APPEND


def text_pool(seed: int) -> bytes:
    """Return the `POOL_BYTES` of seeded text that every pad is cut from."""
    return bytes(random.Random(f"{seed}:home").choices(TEXT_ALPHABET, k=POOL_BYTES))


def _pad(pool: bytes, key: int, length: int) -> memoryview:
    start = (key * 2654435761) % (len(pool) - length + 1)
    return memoryview(pool)[start : start + length]


def record_line(
    pool: bytes, g: int, n: int, t: int, c: int, kind: bytes, length: int
) -> bytes:
    """Return record `n` of agent `g`'s session file, of kind `kind`, written for
    call `c` of turn `t`: one JSON line with a pad of `length` bytes."""
    head = b'{"n":%d,"a":%d,"t":%d,"c":%d,"k":"%s","len":%d,"pad":"' % (
        n,
        g,
        t,
        c,
        kind,
        length,
    )
    return head + _pad(pool, g << 32 | n, length) + b'"}\n'


def state_bytes(pool: bytes, g: int, v: int) -> bytes:
    """Return version `v` of agent `g`'s state file, `STATE_BYTES` long."""
    head, tail = b'{"a":%d,"v":%d,"pad":"' % (g, v), b'"}\n'
    pad = _pad(pool, g << 32 | 1 << 31 | v, STATE_BYTES - len(head) - len(tail))
    return head + pad + tail


def turn_body(pool: bytes, g: int, t: int) -> bytes:
    """Return the body of agent `g`'s database row of turn `t`, `TURN_BYTES` long."""
    return bytes(_pad(pool, g << 32 | 1 << 30 | t, TURN_BYTES))


def settings_bytes(pool: bytes, g: int) -> bytes:
    """Return agent `g`'s settings file, `SETTINGS_BYTES` long."""
    return bytes(_pad(pool, g << 32 | 3 << 30, SETTINGS_BYTES))


def open_db(check: Check, path: str) -> sqlite3.Connection:
    """Return a connection in autocommit mode to the turn database at `path`, in
    write-ahead-log mode with a sync at each commit, and make its tables when they
    are not there. Raises `ScenarioError` (`scenario_error`, exit 4) naming `path`
    when SQLite fails. Records a damaged image with `check` before raising.
    Closes the connection and raises `RequirementMissing` (`missing_dependency`,
    exit 3) when SQLite keeps another journal mode or answers the journal PRAGMA
    with no row."""
    try:
        conn = sqlite3.connect(path, isolation_level=None)
        # The busy_timeout_ms default of swarm.sqlite.
        conn.execute("PRAGMA busy_timeout = 30000")
        row = conn.execute("PRAGMA journal_mode = WAL").fetchone()
        if row is None:
            close_db(conn)
            raise RequirementMissing(
                f"{path}: SQLite answered no journal mode, not wal"
            )
        (mode,) = row
        if mode.lower() != "wal":
            close_db(conn)
            raise RequirementMissing(
                f"{path}: SQLite kept journal mode {mode}, not wal"
            )
        conn.execute("PRAGMA synchronous = FULL")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS session(agent INTEGER PRIMARY KEY, turns INTEGER)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS turns(agent INTEGER, turn INTEGER, body BLOB)"
        )
    except sqlite3.Error as err:
        words = f"{path}: open failed: {err}"
        if corrupt(err):
            check.read(words, lambda words: words)
        raise ScenarioError(ErrorKind.SCENARIO_ERROR, words) from err
    return conn


def turn_fault(
    check: Check,
    conn: sqlite3.Connection,
    path: str,
    g: int,
    turns: int,
    pool: bytes,
) -> None:
    """Judge with `check`, as one read, how the turn database `path`, open on
    `conn`, differs from the `turns` turns that agent `g` committed: an integrity
    check other than `ok`, a session count other than `turns`, then a row of the
    agent that no turn committed, one twice, or one with another body, and then a
    turn without a row in a complete read. If a cursor raises, judge the rows it
    returned only when they show a difference. The error propagates unless
    `corrupt` classifies it as damage and the rows already showed a
    difference."""
    lines: list[str] = []

    def damage(lines: list[str]) -> str:
        return f"{path} integrity_check gives {'; '.join(lines)!r}"

    try:
        for (line,) in conn.execute("PRAGMA integrity_check"):
            lines.append(line)
    except sqlite3.Error as err:
        if not lines or lines == ["ok"]:
            raise
        check.read(lines, damage)
        if corrupt(err):
            return
        raise
    if lines != ["ok"]:
        check.read(lines, damage)
        return
    got = conn.execute("SELECT turns FROM session WHERE agent = ?", (g,)).fetchone()
    held = 0 if got is None else got[0]
    rows: list[tuple[object, bytes]] = []
    if held == turns:
        try:
            rows.extend(
                conn.execute("SELECT turn, body FROM turns WHERE agent = ?", (g,))
            )
        except sqlite3.Error as err:
            words = _rows_fault(path, g, turns, pool, (held, rows), complete=False)
            if words is None:
                raise
            check.read(words, lambda words: words)
            if corrupt(err):
                return
            raise
    check.read((held, rows), partial(_rows_fault, path, g, turns, pool))


def _rows_fault(
    path: str,
    g: int,
    turns: int,
    pool: bytes,
    got: tuple[int, list[tuple[object, bytes]]],
    *,
    complete: bool = True,
) -> str | None:
    """Return how `got`, the session count of agent `g` in the turn database
    `path` and, when it is `turns`, the agent's rows, differs from the `turns`
    turns it committed, as `turn_fault` orders the differences, or None. Only a
    complete read can show a missing row."""
    held, rows = got
    if held != turns:
        return f"{path} holds session turns {held} for agent {g}, not {turns}"
    seen = set()
    for t, body in rows:
        if not (isinstance(t, int) and 0 <= t < turns):
            why = "that no turn committed"
        elif t in seen:
            why = "twice"
        elif body != turn_body(pool, g, t):
            why = "with a wrong body"
        else:
            seen.add(t)
            continue
        return f"{path} holds turn {(g, t)} {why}"
    if not complete:
        return None
    lost = next((t for t in range(turns) if t not in seen), None)
    return None if lost is None else f"{path} misses turn {(g, lost)}"


def transcript_fault(
    path: str, data: bytes, written: int, replay: Iterator[tuple[bytes, str]]
) -> str | None:
    """Return how `data`, the session file at `path`, differs from the `written`
    records that `replay` gives in order, each with the turn, call, and kind it
    names, or None when it holds exactly those records."""
    if data and not data.endswith(b"\n"):
        return f"{path}: last record has no newline (torn)"
    if (held := data.count(b"\n")) != written:
        return f"{path}: holds {held} records, {written} written"
    at = 0
    for n, (line, where) in enumerate(replay):
        if data[at : at + len(line)] != line:
            return (
                f"{path}: record {n} of {written} differs from the replayed record "
                f"({where})"
            )
        at += len(line)
    return None


def _differs_before(path: str, cut: Fault, held: bytes) -> str:
    """Name the file `path` whose read failed with `cut` after `held`, bytes that
    no whole file of it starts with."""
    return f"{path} differs before {cut.text}"


def _write(fd: int, data: bytes, path: str, what: str) -> None:
    """Write `data`, `what` of `path`, to `fd` in one call. Raises `IoError` (kind
    `io_error`, exit 4) when the call moves fewer bytes."""
    if (moved := os.write(fd, data)) != len(data):
        raise IoError(f"{path}: short write of {what}, {moved} of {len(data)} bytes")


def _create(path: str, data: bytes, what: str) -> None:
    """Create the file `path` with `data`, `what` of it, in one write. Raises
    `IoError` (kind `io_error`, exit 4) when the write moves fewer bytes."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with closing_on_error(fd):
        _write(fd, data, path, what)
    close_named(fd, path)


class Harness:
    """One agent's harness home in `root`: its session file, `sessions/agent<g>.jsonl`,
    which gets `per_call` transcript records for the tool call of each of the
    agent's `turns` planned turns, through an fd opened for each batch of records,
    its state file, `agent<g>/state.json`, which a turn reads and rewrites every
    `every` turns, its turn database at `db`, None for none, which each turn
    commits one row to, and its hook script and settings file in `agent<g>`,
    which `hooks` hook processes run on before each call. A
    turn's one call is call 0 of its records and hook outputs.
    `parts` sums the `ops` and `ns` of each part of the turns: `tools`,
    `transcript`, `hooks`, `db`, and `state`, `hook_children` counts the hook
    processes, and `checked_files` lists the files whose bytes verify reads, the
    session file first.

    The constructor creates the files in setup, the session file empty and the
    state file at version 0, and holds none of them open, and `connect` opens the
    database in the process that runs the turns."""

    def __init__(
        self,
        root: str,
        g: int,
        pool: bytes,
        per_call: int,
        every: int,
        turns: int,
        clock: Clock,
        db: str | None,
        hooks: int,
    ) -> None:
        self.transcript = f"{root}/sessions/agent{g}.jsonl"
        self.state = f"{root}/agent{g}/state.json"
        self.hook_script = f"{root}/agent{g}/hook.py"
        self.settings = f"{root}/agent{g}/settings.json"
        self.db = db
        self.parts: dict[str, dict[str, int]] = {}
        self.hook_children = ChildTally()
        self._g, self._pool, self._clock = g, pool, clock
        self._per_call, self._every, self._hooks = per_call, every, hooks
        # Verify replays each observation record from its pad.
        self._observed = array("I", [0]) * turns
        self._n = 0
        self._conn: sqlite3.Connection | None = None
        self._commit_damage: str | None = None
        self._read: bytes | None = None
        self._printed: list[tuple[int, bytes]] = []
        self.checked_files: list[str] = []
        os.makedirs(os.path.dirname(self.state))
        os.makedirs(os.path.dirname(self.transcript), exist_ok=True)
        if per_call:
            close_named(os.open(self.transcript, _APPEND, 0o644), self.transcript)
            self.checked_files.append(self.transcript)
        if every:
            _create(self.state, state_bytes(pool, g, 0), "version 0")
            self.checked_files.append(self.state)
        settings = settings_bytes(pool, g)
        self._digest = blake2b(settings, digest_size=8).hexdigest().encode()
        if hooks:
            _create(self.hook_script, HOOK_SOURCE, "the hook script")
            _create(self.settings, settings, "the settings")

    @property
    def verify_reads(self) -> int:
        """The reads that `verify` plans: one of each file of `checked_files`, and
        one of the turn database when there is one."""
        return len(self.checked_files) + (self.db is not None)

    def connect(self, check: Check) -> None:
        """Open the turn database, if any, in the process that runs the turns,
        since a SQLite connection must not cross a fork. `open_db` records damage
        with `check` and raises `ScenarioError` (`scenario_error`, exit 4) for a
        failed open."""
        if self.db is not None:
            self._conn = open_db(check, self.db)

    def turn(
        self,
        t: int,
        call: Callable[[], _Run],
        hook: Callable[[bytes], ChildRun],
    ) -> tuple[_Run, int]:
        """Run turn `t`, inside its span: append the action record, run each hook
        by `hook` with the action record on stdin, run the call by `call`, and
        append the observation and event records, then commit the turn's row and
        read and rewrite the state file when the turn is due. Return the call's run
        and the bytes the turn's writes and reads of the session and state files
        moved."""
        lap, moved = self._clock.now_ns(), 0
        [action] = self._records([(b"action", ACTION_PAD)], t)
        if self._per_call:
            moved += self._append([action])
            lap = self._lap("transcript", 1, lap)
        for k in range(self._hooks):
            self._hook(hook, action, t, k)
            lap = self._lap("hooks", 1, lap)
        run = call()
        lap = self._lap("tools", 1, lap)
        if self._per_call > 1:
            self._observed[t] = min(len(run.stdout), OBSERVATION_CAP)
            kinds = self._kinds(self._observed[t])[1:]
            moved += self._append(self._records(kinds, t))
            lap = self._lap("transcript", len(kinds), lap)
        if self._conn is not None:
            self._commit(self._conn, t)
            lap = self._lap("db", 1, lap)
        if self._every and (t + 1) % self._every == 0:
            moved += self._rewrite(t)
            self._lap("state", 1, lap)
        return run, moved

    def _hook(
        self, hook: Callable[[bytes], ChildRun], action: bytes, t: int, k: int
    ) -> None:
        """Run hook `k` of turn `t` by `hook` with `action` on stdin, and keep what
        it printed for `judge`. Raises the `ScenarioError` of a hook that failed,
        naming the agent, turn, call, and hook."""
        try:
            run = hook(action)
        except ScenarioError as err:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR,
                f"agent {self._g} turn {t} call 0 hook {k}: {err}",
            ) from err
        self._printed.append((k, run.stdout))

    def _commit(self, conn: sqlite3.Connection, t: int) -> None:
        """Insert turn `t`'s row and count the turn in the agent's session row, in
        one transaction on `conn`. Raises `ScenarioError` (`scenario_error`, exit 4)
        naming the database when SQLite fails it, as with `database is locked`
        after its busy timeout. Keeps the words of image damage for `judge`."""
        body = turn_body(self._pool, self._g, t)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("INSERT INTO turns VALUES (?, ?, ?)", (self._g, t, body))
            conn.execute(
                "INSERT INTO session VALUES (?, 1) "
                "ON CONFLICT(agent) DO UPDATE SET turns = turns + 1",
                (self._g,),
            )
            conn.execute("COMMIT")
        except sqlite3.Error as err:
            words = f"{self.db}: commit of turn {t} of agent {self._g} failed: {err}"
            if corrupt(err):
                self._commit_damage = words
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, words) from err

    def _kinds(self, observed: int) -> list[tuple[bytes, int]]:
        """Return the kind and pad of each record of one call, whose observation
        pad is `observed`: the action, then the observation, then events."""
        rest = [(b"observation", observed)] + [(b"event", EVENT_PAD)] * (
            self._per_call - 2
        )
        return [(b"action", ACTION_PAD), *rest][: self._per_call]

    def _lap(self, part: str, ops: int, t: int) -> int:
        """Add a part of `ops` ops that started at `t` to `parts`, and return its
        end, the next part's start."""
        now = self._clock.now_ns()
        sums = self.parts.setdefault(part, {"ops": 0, "ns": 0})
        sums["ops"] += ops
        sums["ns"] += now - t
        return now

    def _records(self, kinds: list[tuple[bytes, int]], t: int) -> list[bytes]:
        """Return the next records, one of each of `kinds`, for turn `t`."""
        return [
            record_line(self._pool, self._g, self._n + k, t, 0, kind, length)
            for k, (kind, length) in enumerate(kinds)
        ]

    def _append(self, lines: list[bytes]) -> int:
        """Open the session file with `O_APPEND`, append `lines`, the next records,
        one write each, close it, and return their bytes."""
        fd = os.open(self.transcript, _APPEND, 0o644)
        with closing_on_error(fd):
            for line in lines:
                _write(fd, line, self.transcript, f"record {self._n}")
                self._n += 1
        close_named(fd, self.transcript)
        return sum(map(len, lines))

    def _rewrite(self, t: int) -> int:
        """Read the state file whole, then write its next version to a temporary
        file and rename it over the state file, and return the bytes moved. The
        whole read is kept for `judge`, also when its close fails. A read that
        fails raises its `OSError`, noting a close that failed after it, and a
        close that fails after a whole read raises `IoError` (kind `io_error`,
        exit 4) naming it."""
        fd = os.open(self.state, os.O_RDONLY)
        chunks = []
        with closing_on_error(fd):
            while chunk := os.read(fd, 1 << 16):
                chunks.append(chunk)
            self._read = b"".join(chunks)
        close_named(fd, self.state)
        v = (t + 1) // self._every
        data, tmp = state_bytes(self._pool, self._g, v), f"{self.state}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        with closing_on_error(fd):
            _write(fd, data, tmp, f"version {v}")
        close_named(fd, tmp)
        os.rename(tmp, self.state)
        return len(self._read) + len(data)

    def judge(self, t: int) -> str | None:
        """Return the first difference of turn `t`, in turn order: a hook whose
        output differs from the turn, call, and settings digest it was given,
        damage SQLite found during the commit, or a state read that differs from
        the version written before it. Return None when there is no difference.
        It drops what it judged, so a call for the next turn judges only that
        turn."""
        found = None
        for k, printed in self._printed:
            want = b"%d 0 %s\n" % (t, self._digest)
            if found is None and printed != want:
                found = (
                    f"agent {self._g} turn {t} call 0 hook {k}: printed "
                    f"{printed!r}, expected {want!r}"
                )
        self._printed.clear()
        if found is None:
            found = self._commit_damage
        self._commit_damage = None
        if self._read is not None:
            v = (t + 1) // self._every - 1
            if found is None and self._read != state_bytes(self._pool, self._g, v):
                found = (
                    f"{self.state}: the read at turn {t} returned "
                    f"{len(self._read)} bytes that are not version {v}"
                )
            self._read = None
        return found

    def _replay(self, turns: int) -> Iterator[tuple[bytes, str]]:
        """Yield each record of the first `turns` turns with the turn, call, and
        kind it was written for."""
        n = 0
        for t in range(turns):
            for kind, length in self._kinds(self._observed[t]):
                line = record_line(self._pool, self._g, n, t, 0, kind, length)
                yield line, f"turn {t} call 0 {kind.decode()}"
                n += 1

    def verify(self, check: Check, turns: int, where: str) -> None:
        """Judge with `check` the home after `turns` turns: the session file holds
        every record written, whole and in order, the state file is the last version
        written and no temporary file is left, and the turn database holds one row
        for each turn, as `turn_fault` judges through a new read-only connection.
        Each fault it meets names `where`, the stage that made `check`, as its
        reader. A file that is missing is wrong data, and so are the bytes that
        a failed read got before it when no whole file starts with them. A storage
        error of any other read leaves its file unread, and one of the close after a
        read, or of the stat of the temporary file, counts as a fault, the file
        still judged. A database whose image SQLite finds damaged is wrong data.
        Raises `ScenarioError` (`scenario_error`, exit 4) as `<db> read failed:
        <error>` for a database that SQLite failed to read otherwise, as with an
        `OperationalError`, and any other SQLite error unchanged, a bug of PRISM,
        after what `check` recorded. A read that raises and each later read of the
        `verify_reads` it plans count as skipped (`Check.planned`)."""
        with check.planned(self.verify_reads):
            self._verify_files(check, turns, where)
            if self.db is not None:
                # A block of its own, since a temporary file left behind is a read
                # beyond the plan.
                with check.planned(1):
                    self._verify_db(check, self.db, turns)

    def _verify_files(self, check: Check, turns: int, where: str) -> None:
        """Judge with `check` the session and state files after `turns` turns, and
        that no temporary file is left, each fault named at `where`, as `verify`
        says."""
        # Each file, the bytes a whole read gives, and how a whole read differs.
        checks: list[
            tuple[str, Callable[[], bytes], Callable[[bytes], str | None]]
        ] = []
        if self._per_call:
            written = turns * self._per_call
            checks.append(
                (
                    self.transcript,
                    lambda: b"".join(line for line, _ in self._replay(turns)),
                    lambda data: transcript_fault(
                        self.transcript, data, written, self._replay(turns)
                    ),
                )
            )
        if self._every:
            v = turns // self._every
            want = state_bytes(self._pool, self._g, v)
            checks.append(
                (
                    self.state,
                    lambda: want,
                    lambda data: (
                        None
                        if data == want
                        else f"{self.state} is not version {v} of the state"
                    ),
                )
            )
        for path, whole, fault in checks:
            got, shut = read_whole_and_close(path)
            check.met(shut, where)
            if missing(got):
                check.read(path, lambda p: f"{p} is missing")
            elif isinstance(got, Fault) and not whole().startswith(read_before(got)):
                # The bytes a failed read got before it differ only when no whole
                # file could start with them, so they are judged, and its fault
                # counts beside them.
                check.read(read_before(got), partial(_differs_before, path, got))
                check.met(got, where)
            else:
                check.read(got, fault, where)
        left = stat_size(f"{self.state}.tmp")
        if isinstance(left, int):
            check.read(left, lambda _: f"{self.state}.tmp is left behind")
        elif not missing(left):
            check.met(left, where)

    def _verify_db(self, check: Check, db: str, turns: int) -> None:
        """Judge with `check` the turn database `db` after `turns` turns through a
        new read-only connection, as `verify` says."""
        uri = f"{Path(db).absolute().as_uri()}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True)
            try:
                turn_fault(check, conn, db, self._g, turns, self._pool)
            finally:
                close_db(conn)
        except sqlite3.OperationalError as err:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR, f"{db} read failed: {err}"
            ) from err
        except sqlite3.DatabaseError as err:
            if not corrupt(err):
                raise
            check.read(err, lambda e: f"{db} {e}")

    def disconnect(self) -> None:
        """Close the database connection, if any."""
        if self._conn is not None:
            close_db(self._conn)

    def remove(self) -> None:
        """Remove the agent's session file, which `per_call` 0 never creates, and
        its directory `agent<g>`, which holds the rest of its files."""
        with suppress(FileNotFoundError):
            os.unlink(self.transcript)
        shutil.rmtree(os.path.dirname(self.state))
