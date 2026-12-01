# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`swarm.sqlite`, SQLite transactions that every rank commits to its own
database, to one database per node, or to one shared database, judged with the
`coord` promise table."""

from __future__ import annotations

import mmap
import os
import random
import sqlite3
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import closing, suppress
from fractions import Fraction
from functools import cache, partial
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from pydantic import Field, PositiveInt, model_validator

from prism_bench.clock import Clock
from prism_bench.errors import ErrorKind, RequirementMissing, ScenarioError, call_each
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import PhaseHazards, SqliteOutcome, WorkloadInfo
from prism_bench.scenarios.base import (
    ByteCount,
    Check,
    Floor,
    Json,
    JudgeContext,
    Judgment,
    ParamsBase,
    PhaseSpec,
    Requirement,
    RunContext,
    VerifyContext,
    op_range,
)
from prism_bench.scenarios.coord import (
    Pairing,
    StallWatch,
    WaitTally,
    check_shared_mounts,
    check_wait_timeout,
    check_world,
    histogram_record,
    lock_wait,
    nodes_error,
    remove_shared,
)
from prism_bench.scenarios.swarm import stonewall_ns
from prism_bench.scenarios.workers import Workers
from prism_bench.stats import (
    SCHEME_BITS,
    bucket_of,
    histogram_quantile,
    pool_histograms,
)
from prism_bench.storage.buffers import seeded_bytes
from prism_bench.storage.cache import CachePolicy
from prism_bench.storage.faults import classify, close_db
from prism_bench.units import MAX_WAIT_MS, Millis, PositiveSeconds
from prism_bench.verdict import Tally

SQLITE_CORRUPT, SQLITE_NOTADB = 11, 26

READER_SLICE_NS = 5_000_000
"""The longest a reader sleeps before it looks again whether its rank's sessions
are done, so it ends at most one read attempt and this long after them, well inside
the 50 ms that CI's window rule allows outside ops (guess). Each slice ends in the
200 us spin of `runner.precise_sleep`, so a paced reader keeps about 4 percent of a
CPU busy."""


def _body(seed: int, writer: int, i: int, size: int) -> bytes:
    """Return the `size`-byte body of transaction `i` of `writer`, seeded by `seed`."""
    return seeded_bytes(random.Random(f"{seed}:{writer}:{i}"), size)


def _writer_id(rank: int, k: int, sessions: int) -> int:
    """Return the writer id of session `k` of `rank` at `sessions` per rank, which
    stamps the session's rows and seeds their bodies."""
    return rank * sessions + k


class SqliteCensus:
    """The census of database `name` as verify reads it, judged against the
    transactions that each writer r, a rank or a session, ran, `ops[r]` of them,
    with `row_size`-byte bodies seeded by `seed`. The `(r, i)` of `unsure` are
    transactions whose commit failed, so each may or may not have landed.

    `_read_db` feeds it one read at a time: `wrong`, why the identity row is not
    setup's, then each line of the integrity result, `counter`, each `row`, and
    `done` once the row cursor ended. Each fault that no later read can undo, an
    integrity result other than `ok`, a missing counter or one that is not an
    integer, and a row that matches no transaction, is recorded as it is read,
    so a read that raises later keeps it. With no transaction in `unsure`, no row
    can change what the counter must hold, so when the identity row holds,
    `counter` passes a counter that differs from the transactions, the
    `miscount`, to `report`, which records it before the census reads any row.
    Apart from it, only a done census judges the counter against the rows and
    names the missing rows, so a census that a failed read cut short invents
    neither. `reads` counts the census values read, the integrity result, the
    counter, and each row. A failed integrity check is `damage`, wrong data in
    every `share`, as a malformed image is, and never a violation of
    `fcntl_exclusion`."""

    def __init__(
        self,
        name: str,
        ops: Mapping[int, int],
        seed: int,
        row_size: int,
        unsure: Collection[tuple[int, int]] = frozenset(),
        report: Callable[[str], object] | None = None,
    ) -> None:
        self.name = name
        self.ops = ops
        self.seed = seed
        self.row_size = row_size
        self.unsure = unsure
        self._report = report
        self.wrong: str | None = None
        self.damage: str | None = None
        self.miscount: str | None = None
        self.done = False
        self.reads = 0
        self._counter_fault: str | None = None
        self._row_faults = 0
        self._first_row_fault: str | None = None
        self._integrity: list[str] = []
        self._counter: int | None = None
        self._seen: set[tuple[object, object]] = set()
        self._matched: set[tuple[object, object]] = set()

    def integrity(self, line: str) -> None:
        """Take one line of the `PRAGMA integrity_check` result, before any
        other census value. The result is one line `ok` or one line per defect,
        and it is `damage` when its lines, joined by `; `, are not `ok`, recorded
        at its first defect line and worded again with each later one."""
        if not self._integrity:
            self.reads += 1
        self._integrity.append(line)
        text = "; ".join(self._integrity)
        if text != "ok":
            self.damage = f"{self.name} integrity_check gives {text!r}"

    def counter(self, value: object) -> None:
        """Take the counter as SQLite stored it, None when its row is missing or
        holds NULL. The column is not STRICT, so it can hold a REAL such as 1.5,
        which no transaction writes, and any value that is not an integer is a
        fault. Given a `report`, with no transaction in `unsure` and an identity
        row that holds, an integer other than the n transactions is the
        `miscount`, `<name> holds counter <value>, not <n>`, which it passes to
        `report`."""
        self.reads += 1
        if value is None:
            self._counter_fault = f"{self.name} holds no counter"
        elif isinstance(value, int):
            self._counter = value
            want = sum(self.ops.values())
            sure = not self.unsure and self.wrong is None
            if self._report is not None and sure and value != want:
                self.miscount = f"{self.name} holds counter {value}, not {want}"
                self._report(self.miscount)
        else:
            self._counter_fault = f"{self.name} holds counter {value!r}, not an integer"

    def row(self, writer: object, i: object, body: object) -> None:
        """Take one row `(writer, i, body)`. Transaction i of writer r leaves
        exactly one row `(r, i, _body(seed, r, i, row_size))`, or for an unsure
        one at most one, so a row that matches none, a duplicate, a wrong body,
        or a row no transaction wrote, is a fault."""
        self.reads += 1
        key = (writer, i)
        if not (
            isinstance(writer, int)
            and isinstance(i, int)
            and 0 <= i < self.ops.get(writer, 0)
        ):
            why = "that no transaction wrote"
        elif key in self._matched:
            why = "twice"
        elif body != _body(self.seed, writer, i, self.row_size):
            why = "with a wrong body"
        else:
            why = None
            self._matched.add(key)
        self._seen.add(key)
        if why is not None:
            self._row_faults += 1
            if self._first_row_fault is None:
                self._first_row_fault = f"{self.name} holds row {key} {why}"

    def faults(self) -> tuple[int, str | None]:
        """Return the fault count and the first fault of `_fault_summary`, the
        counter's before the rows'."""
        count, counter, rows = self._fault_summary()
        return count, counter or rows

    def examples(self) -> tuple[str | None, str | None]:
        """Return the first counter fault and the first row fault of
        `_fault_summary`, each None when it names none."""
        _, counter, rows = self._fault_summary()
        return counter, rows

    def _fault_summary(self) -> tuple[int, str | None, str | None]:
        """Return the fault count and the first counter and row faults, leaving
        out the identity row and the `damage`. Each counter or row fault recorded
        as read is one. A done census adds the counter and the missing rows. One
        transaction increments the counter and inserts its row together, so an
        unsure one landed when its `(r, i)` has a row. The counter must equal the
        sure transactions plus the unsure ones that landed, and each increment
        below or above that is one fault, so a landed unsure transaction never
        stands in for a lost increment, and an unsure increment without its row
        counts. Each sure `(r, i)` with no row at all is one more. The first row
        fault is the first one read, else the first missing row by writer and i.
        A done census counts the increments of a `miscount` too, but `report`
        recorded it, so it is not named again."""
        counter, rows = self._counter_fault, self._first_row_fault
        faults = self._row_faults + (counter is not None)
        if self.done:
            unsure = self.unsure
            want = sum(self.ops.values()) - len(unsure)
            want += sum(key in self._seen for key in unsure)
            if self._counter is not None and self._counter != want:
                faults += abs(self._counter - want)
                if self.miscount is None:
                    counter = f"{self.name} holds counter {self._counter}, not {want}"
            for writer, n in sorted(self.ops.items()):
                for i in range(n):
                    if (writer, i) not in self._seen and (writer, i) not in unsure:
                        faults += 1
                        if rows is None:
                            rows = f"{self.name} misses row {(writer, i)}"
        return faults, counter, rows

    def tally(self) -> Tally | None:
        """Judge `fcntl_exclusion` for `share=file` from this census of the
        shared database, leaving out its `damage`. A done census checks the transactions outside `unsure`,
        each fault of `faults` is one violation, and the example names the first.
        One that a failed read cut short checks only the census values it read,
        and each fault it recorded is one violation, its `miscount` included.
        None when it was cut short before any fault, so it judged nothing. A
        `miscount` is the first violation, which the example names."""
        faults, first = self.faults()
        if self.done:
            checked = sum(self.ops.values()) - len(self.unsure)
            return Tally("fcntl_exclusion", checked, faults, self.miscount or first)
        if self.miscount is not None:
            return Tally("fcntl_exclusion", self.reads, faults + 1, self.miscount)
        if first is None:
            return None
        return Tally("fcntl_exclusion", self.reads, faults, first)


def _census(conn: sqlite3.Connection, census: SqliteCensus) -> None:
    """Read the census of the database `conn` has open into `census`: each line
    of its `PRAGMA integrity_check` result, an empty result as one empty line,
    its counter as stored, then each of its rows, and mark it done. Each value
    reaches `census` before the next line, query, or row, so a read that raises
    later leaves the faults before it recorded."""
    lines = 0
    for (line,) in conn.execute("PRAGMA integrity_check"):
        census.integrity(line)
        lines += 1
    if lines == 0:
        census.integrity("")
    got = conn.execute("SELECT n FROM counter WHERE id = 0").fetchone()
    census.counter(None if got is None else got[0])
    for writer, i, body in conn.execute("SELECT rank, i, body FROM rows"):
        census.row(writer, i, body)
    census.done = True


def _read_db(path: Path, census: SqliteCensus) -> None:
    """Read into `census` why the database at `path` is not the one setup made
    there, and its census as `_census` reads it. Both read through a new
    read-only connection, so verify reads what the file holds now, not what a
    held connection cached, and a missing file fails to open instead of being
    made anew. Raises the `sqlite3.DatabaseError` of a read that failed, after
    which `census` holds what the reads before it showed."""
    uri = f"{path.absolute().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        named = conn.execute("SELECT path FROM identity WHERE id = 0").fetchone()
        if named is None:
            census.wrong = f"{path} holds no identity row"
        elif named[0] != str(path):
            census.wrong = f"{path} holds the identity row of {named[0]}"
        _census(conn, census)


def corrupt(err: sqlite3.Error) -> bool:
    """Return whether a plain `DatabaseError` has primary code `SQLITE_CORRUPT`
    or `SQLITE_NOTADB`. Match SQLite's messages when no code is attached,
    as on Python 3.10 or when Python code creates the exception."""
    if type(err) is not sqlite3.DatabaseError:
        return False
    code = getattr(err, "sqlite_errorcode", None)
    if code is not None:
        return (code & 0xFF) in (SQLITE_CORRUPT, SQLITE_NOTADB)
    message = str(err)
    return message in (
        "database disk image is malformed",
        "file is not a database",
    ) or message.startswith("malformed database schema (")


def _check_db(
    identity: Check,
    image: Check,
    path: Path,
    census: SqliteCensus,
    checks: tuple[Check, Check] | None = None,
) -> str | None:
    """Read the database at `path` into `census` by `_read_db` and judge what it
    showed as one read. Each check judges wrong data. The `identity` check
    judges the identity row and counts the read. The `image` check judges the
    census's `damage`, or else the words `<path> <error>` of a damaged image
    that SQLite raised (`corrupt`). When given, `checks` judge the counter and
    the rows.

    Return the words of a read that SQLite failed with an `OperationalError`,
    `<path> read failed: <error>`, which shows no content, or None. Any other
    `DatabaseError` is a bug of PRISM and propagates, after the checks judged
    what the reads before it showed."""
    damaged = unread = None
    try:
        _read_db(path, census)
    except sqlite3.OperationalError as err:
        unread = f"{path} read failed: {err}"
    except sqlite3.DatabaseError as err:
        if not corrupt(err):
            raise
        damaged = f"{path} {err}"
    finally:
        also: list[Judgment] = [(image, census.damage or damaged, lambda words: words)]
        if checks is not None:
            counter, rows = checks
            bad_counter, bad_rows = census.examples()
            also.extend(
                [
                    (counter, bad_counter, lambda words: words),
                    (rows, bad_rows, lambda words: words),
                ]
            )
        identity.read(census.wrong, lambda words: words, also=also)
    return unread


def _judge_exclusion(exclusion: Callable[[], Check], census: SqliteCensus) -> None:
    """Record what `census`, the shared database's under `share=file`, judged of
    `fcntl_exclusion`, as `SqliteCensus.tally` counts it, in the check of verify
    that `exclusion` gives: each event it checked as a judged read and each of
    its faults as a violation, the first in the words of its example, or nothing
    when it judged nothing. The first event of a census with a `miscount`, the
    counter's violation, was recorded as event 0 when the counter was read, so
    it records the events after it."""
    tally = census.tally()
    if tally is None:
        return
    check = exclusion()
    first = 0 if census.miscount is None else 1
    check.read_events(
        max(tally.checked, tally.violations) - first,
        tally.violations - first,
        tally.example,
    )


def _connect(path: Path, params: SqliteParams) -> sqlite3.Connection:
    """Return a connection to `path` in autocommit mode with the `busy_timeout`,
    `journal_mode`, and `synchronous` of `params`. A `PRAGMA` that raises closes
    the connection first. Closes the connection and raises `RequirementMissing`
    (`missing_dependency`, exit 3) when SQLite keeps another journal mode or
    answers the journal PRAGMA with no row."""
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        conn.execute(f"PRAGMA busy_timeout = {params.busy_timeout_ms}")
        row = conn.execute(f"PRAGMA journal_mode = {params.journal}").fetchone()
        if row is None:
            close_db(conn)
            raise RequirementMissing(
                f"{path}: SQLite answered no journal mode, not {params.journal}"
            )
        (mode,) = row
        if mode.lower() != params.journal:
            close_db(conn)
            raise RequirementMissing(
                f"{path}: SQLite kept journal mode {mode}, not {params.journal}"
            )
        conn.execute(f"PRAGMA synchronous = {params.synchronous}")
    except sqlite3.Error:
        conn.close()
        raise
    return conn


def _open(
    check: Check, path: Path, params: SqliteParams, who: str = ""
) -> sqlite3.Connection:
    """Return `_connect(path, params)` for setup or a worker's setup. A connect
    that SQLite fails raises `ScenarioError` (kind `scenario_error`, exit 4) in
    the words of a phase op's, `connect to <path> raised <error>`, and a damaged
    file (`corrupt`) is first wrong data that `check` judges, in those words
    after `who`, the worker's name and a colon in a forked worker."""
    try:
        return _connect(path, params)
    except sqlite3.Error as err:
        text = f"connect to {path} raised {err}"
        if corrupt(err):
            check.read(f"{who}{text}", lambda words: words)
        raise ScenarioError(ErrorKind.SCENARIO_ERROR, text) from err


def _create(root: Path, paths: Sequence[Path], share: str) -> None:
    """Make each database of `paths` in directory `root`, with its tables and its
    identity row, and under `share=host` in WAL mode. Raises `ScenarioError`
    (kind `scenario_error`, exit 4) when SQLite fails to set up a WAL database
    under `host` with a text that names a lock failure, and the SQLite error of
    any other failure. Raises `RequirementMissing` (`missing_dependency`, exit 3)
    when SQLite keeps another journal mode under `share=host` or answers the
    journal PRAGMA with no row."""
    if not paths:
        return
    os.makedirs(root, exist_ok=True)
    for path in paths:
        try:
            with closing(sqlite3.connect(path, isolation_level=None)) as c:
                if share == "host":
                    # Two sessions that switch one database to WAL at once can
                    # each wait on the other, and SQLite then fails one at once
                    # with `database is locked`.
                    row = c.execute("PRAGMA journal_mode = wal").fetchone()
                    if row is None:
                        raise RequirementMissing(
                            f"{path}: SQLite answered no journal mode, not wal"
                        )
                    (mode,) = row
                    if mode.lower() != "wal":
                        raise RequirementMissing(
                            f"{path}: SQLite kept journal mode {mode}, not wal"
                        )
                c.executescript(_SCHEMA)
                c.execute("INSERT INTO identity VALUES (0, ?)", (str(path),))
        except sqlite3.OperationalError as err:
            # SQLite's unix VFS reports an fcntl lock call that fails other than
            # busy as SQLITE_IOERR_LOCK, whose text is "disk I/O error", and a
            # write-ahead-log lock it cannot settle as SQLITE_PROTOCOL, "locking
            # protocol" (inferred from SQLite's os_unix.c and wal.c; no mount that
            # refuses locks was tried). Both texts also have other causes, so the
            # message names locks as likely.
            if share != "host" or str(err) not in (
                "locking protocol",
                "disk I/O error",
            ):
                raise
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR,
                f"{path}: SQLite raised {err} while it set up the database; a "
                "write-ahead-log database needs fcntl locks, which some mounts "
                "refuse, such as Lustre without the flock or localflock mount "
                "option",
            ) from err


def _worker_name(rank: int, sessions: int, j: int) -> str:
    """Return the name of worker j of `rank` at `sessions` per rank in messages:
    `session <j> of rank <rank>` for a session, else `reader <j - sessions> of
    rank <rank>`."""
    if j < sessions:
        return f"session {j} of rank {rank}"
    return f"reader {j - sessions} of rank {rank}"


class _LockStalled(Exception):
    """A transaction's wait on `database is locked` that its `StallWatch` judged
    stalled."""


def _commit(
    conn: sqlite3.Connection,
    writer: int,
    i: int,
    body: bytes,
    watch: StallWatch,
    clock: Clock | None,
) -> int | None:
    """Commit one transaction that increments the counter and inserts row
    `(writer, i, body)`, starting over while SQLite says `database is locked`, and
    raise `_LockStalled` when `watch` judges that wait stalled. Any failure rolls
    back first, so this connection never keeps the write lock its peers wait on.
    Return the reading of `clock` right after `BEGIN IMMEDIATE` took the write
    lock, or None without a `clock`."""
    while True:
        try:
            conn.execute("BEGIN IMMEDIATE")
            took = None if clock is None else clock.now_ns()
            conn.execute("UPDATE counter SET n = n + 1 WHERE id = 0")
            conn.execute("INSERT INTO rows VALUES (?, ?, ?)", (writer, i, body))
            conn.execute("COMMIT")
            return took
        except sqlite3.Error as err:
            if conn.in_transaction:
                with suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
            if "database is locked" not in str(err):
                raise
            if watch.stalled():
                raise _LockStalled from err


def _read(conn: sqlite3.Connection) -> tuple[object, tuple[int, int, bytes] | None]:
    """Run one read transaction on `conn` and return the counter as stored, None
    when its row is missing or holds NULL, and the newest row `(writer, i, body)`,
    None while the table is empty."""
    conn.execute("BEGIN")
    counter = conn.execute("SELECT n FROM counter WHERE id = 0")
    got = counter.fetchone()
    row = conn.execute("SELECT rank, i, body FROM rows ORDER BY rowid DESC LIMIT 1")
    newest = row.fetchone()
    conn.execute("COMMIT")
    return None if got is None else got[0], newest


def _read_counter_fault(name: str, floor: Floor, counter: object) -> str | None:
    """Return what is wrong with a reader's counter, or None: a missing counter,
    one that is not an integer, or one below the highest integer counter the
    reader read before, kept in `floor`."""
    if counter is None:
        return f"{name} holds no counter for one reader"
    if not isinstance(counter, int):
        return f"{name} holds counter {counter!r}, not an integer, for one reader"
    if (low := floor.see(counter)) is not None:
        return f"{name} counter went from {low} to {counter} for one reader"
    return None


def _read_row_fault(
    name: str, row: tuple[int, int, bytes] | None, seed: int, row_size: int
) -> str | None:
    """Return the words of a newest row whose body differs from the seeded body
    of its writer and transaction, or None."""
    if row is not None:
        writer, i, body = row
        if body != _body(seed, writer, i, row_size):
            return f"{name} holds row {(writer, i)} with a wrong body"
    return None


def _gave_up(stalled: Sequence[str]) -> str:
    """Return the message that fails a run whose sessions gave up on a held
    database lock, from the accounts of those waits in `stalled`, as `lock waits
    given up: 2, first <account>`."""
    return f"lock waits given up: {len(stalled)}, first {stalled[0]}"


def _commits(failed: Sequence[str]) -> str:
    """Return the message that fails a run whose commits in `failed`, each as
    `rank 1 txn 1: commit to <path> raised disk I/O error`, or `writer 3 txn 1`
    for a session, met SQLite errors."""
    return f"commit faults: {len(failed)}, first {failed[0]}"


def _wal_bytes(path: Path) -> int | OSError:
    """Return the size of the write-ahead log of database `path`, or the error its
    `stat` raised, such as EIO on a soft NFS mount or ESTALE. SQLite writes the
    log again from its start after a checkpoint without shrinking it, so after the
    phase this is the largest it grew. SQLite removes it when the last connection
    closes, which a session does only after a commit whose landing is unsure or a
    lock wait it gave up. A failed `stat` returns its error, which verify keeps in
    its doc for `judge`."""
    try:
        return os.stat(f"{path}-wal").st_size
    except OSError as err:
        return err


class SqliteParams(ParamsBase):
    """The params of `swarm.sqlite`."""

    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        v: {"sessions_per_rank": 1, "readers_per_rank": 0, "read_interval_ms": 0.0}
        for v in (3, 8, 9)
    }

    journal: Literal["wal", "delete"] = "wal"
    """`wal`, the write-ahead log of the SQLite docs' "Write-Ahead Logging", or the
    rollback journal `delete`."""
    share: Literal["private", "file", "host"] = "private"
    """`private` gives each session its own database; `file` gives every rank one
    database, as when two hosts open one server's database; `host` gives each node
    one write-ahead-log database that every session on the node commits to, as
    when a server and its helper processes share one database on one host."""
    synchronous: Literal["full", "normal"] = "full"
    """`PRAGMA synchronous`, `full` or `normal` (guess)."""
    busy_timeout_ms: Annotated[int, Field(gt=0, le=MAX_WAIT_MS)] = 30000
    """`PRAGMA busy_timeout`, how long SQLite waits on a lock before it says
    `database is locked`. The default is a round wait, not a measured one."""
    timeout_s: PositiveSeconds = 90.0
    """Seconds between two readings of the inode and ctime of the file a commit
    writes, the database under `delete` and its `-wal` file under `wal`, while a
    transaction retries `database is locked`. The first comes `timeout_s` after
    its first `database is locked`, and the session gives up when a reading equals
    the one before it, so after waiting at least 2 x `timeout_s`, which fails the
    run. A `stat` that fails gives no reading, and the next try stats again.
    When every `stat` fails for `timeout_s`, the wait ends too. On NFS it must
    exceed the mount's attribute cache time, the larger of `acregmax` and
    `acdirmax`, 60 s by default (nfs(5)), or two readings could return the same
    cached attributes while peers commit, so setup raises `ContextConflict`
    (exit 2) when it does not. The default is above that 60 s."""
    txns_per_rank: PositiveInt = 200
    """Transactions each session commits, one op each, a cap when `duration_s` is
    set (guess)."""
    row_size: Annotated[ByteCount, Field(ge=16)] = 256
    """Bytes in each inserted row's body, such as `256B`, at least 16 (guess)."""
    placement: Pairing = "cross_node"
    """Applies to `file` only. `cross_node` needs 2 or more nodes, since same-node
    ranks share one client cache and hide faults. `same_node` runs on 1
    node."""
    seed: int = 0
    """Seed of the row bodies."""
    duration_s: PositiveSeconds | None = 300.0
    """Seconds after which each session stops its transactions, the stonewall, and
    null commits all `txns_per_rank`."""
    sessions_per_rank: Annotated[int, Field(ge=1, le=256)] = 1
    """Writer sessions per rank, 1 by default, where the rank is the one session.
    With 2 or more, the rank forks that many processes during setup and runs no op
    itself, and each process commits to its own database under `private` and to
    its node's database under `host`. At most 256, a bound on the processes one
    rank forks (guess), and above 1 not with `share=file`."""
    readers_per_rank: Annotated[int, Field(ge=0, le=64)] = 0
    """Reader processes per rank on the node's database under `share=host`, each
    running read transactions until the rank's sessions finish. Their reads are
    not ops. At most 64 (guess)."""
    read_interval_ms: Millis = 0.0
    """A reader's pause after each read transaction, outside it; 0 reads back to
    back."""

    @model_validator(mode="after")
    def _file_needs_delete(self) -> SqliteParams:
        if self.share == "file" and self.journal == "wal":
            raise ValueError(
                "share=file needs journal=delete, since WAL readers share memory on "
                "one host"
            )
        return self

    @model_validator(mode="after")
    def _host_needs_wal(self) -> SqliteParams:
        if self.share == "host" and self.journal == "delete":
            raise ValueError(
                "share=host needs journal=wal, the journal whose readers share "
                "memory on one host"
            )
        return self

    @model_validator(mode="after")
    def _sessions_not_on_file(self) -> SqliteParams:
        if self.sessions_per_rank > 1 and self.share == "file":
            raise ValueError(
                "sessions_per_rank above 1 needs share=private or share=host"
            )
        return self

    @model_validator(mode="after")
    def _readers_need_host(self) -> SqliteParams:
        if self.readers_per_rank > 0 and self.share != "host":
            raise ValueError("readers_per_rank needs share=host")
        if self.read_interval_ms > 0 and self.readers_per_rank == 0:
            raise ValueError("read_interval_ms needs readers_per_rank above 0")
        return self

    def world_error(self, world_size: int, nodes: tuple[int, int] | None) -> str | None:
        if self.share == "file":
            return nodes_error(self.placement, nodes, "placement")
        return None

    def counts_hazards(self) -> bool:
        """Return whether the run records the `hazards` of `txn`, which it does
        under `share=host` or with `sessions_per_rank` above 1. The default mode
        and `share=file` record none, so their commit spans read no extra clock."""
        return self.share == "host" or self.sessions_per_rank > 1


_SCHEMA = """
CREATE TABLE counter(id INTEGER PRIMARY KEY, n INTEGER);
INSERT INTO counter VALUES (0, 0);
CREATE TABLE rows(rank INTEGER, i INTEGER, body BLOB);
CREATE TABLE identity(id INTEGER PRIMARY KEY, path TEXT);
"""
"""The tables of each database. `identity` holds the database's own path, so no
two databases hold the same bytes, and comes after `counter`, whose root page 2
`tools/fault_matrix.py` damages."""


class SqliteScenario:
    """Commit SQLite transactions from every rank.

    In phase `txn` an op is one SQLite transaction, `BEGIN IMMEDIATE`, an increment of
    the `counter` row, an insert of one seeded row into `rows`, and a commit, with 0
    bytes, since SQLite does its own IO. Under `share=private` each rank writes its own
    `db/r<rank:05d>.sqlite`, or each of its `sessions_per_rank` sessions
    `db/r<rank:05d>-s<k:03d>.sqlite`. Under `host` every writer of a node writes
    `db/n<node:03d>.sqlite`, and under `file` every rank `db/shared.sqlite`. On
    `database is locked` the op retries until its commit lands or the file the commit
    writes stays unchanged for `timeout_s`. An `OperationalError` fails the op and drops
    the connection. Verify reads each database through a new read-only connection and
    checks its `identity` row, its integrity, its counter, and one seeded row per
    transaction, and under `file` rank 0 records `fcntl_exclusion`, promised by every
    rank's mount. Each judgment is recorded as it is made. A mismatch, a promised
    violation, a commit or read that met a damaged image, or a reader that saw the
    counter go back fails the run with `verify_mismatch` (exit 4).
    Setup raises `ContextConflict` (exit 2) for `share=file` with `cross_node` on 1
    node, a multi-node job on a `local` mount, or an NFS attribute cache not below
    `timeout_s`.

    See the benchmark page.
    """

    name: ClassVar[str] = "swarm.sqlite"
    version: ClassVar[int] = 10
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one committed transaction",
        synchronized=False,
        param_scale={
            "txns_per_rank": "per_rank",
            "row_size": "per_rank",
            "sessions_per_rank": "per_rank",
        },
    )
    Params = SqliteParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._paths: list[Path] = []
        self._path: Path | None = None
        self._writer = 0
        self._conn: sqlite3.Connection | None = None
        self._bodies: list[bytes] = []
        self._ops = 0
        self._unsure: list[int] = []
        self._failed: list[str] = []
        self._retries = 0
        self._waits = WaitTally()
        self._stalled: list[str] = []
        self._workers: Workers | None = None
        self._done: mmap.mmap | None = None
        self._session = 0
        self._reader = False
        self._read_doc: dict[str, Any] = {}

    def phases(self, params: SqliteParams) -> list[PhaseSpec]:
        return [
            PhaseSpec(
                "txn",
                SpanKind.MEASURED,
                CachePolicy.AS_IS,
                params.txns_per_rank,
                stonewall_ns(params.duration_s),
            )
        ]

    def setup(self, ctx: RunContext, params: SqliteParams) -> None:
        check_world(ctx.rank, params)
        rank = ctx.rank.rank
        root = ctx.workdir / "db"
        sessions = params.sessions_per_rank
        if params.share == "file":
            self._paths = [root / "shared.sqlite"]
        elif params.share == "host":
            self._paths = [root / f"n{ctx.rank.node_rank:03d}.sqlite"]
        elif sessions == 1:
            self._paths = [root / f"r{rank:05d}.sqlite"]
        else:
            self._paths = [
                root / f"r{rank:05d}-s{k:03d}.sqlite" for k in range(sessions)
            ]
        ctx.read_set("txn", self._paths)
        check_shared_mounts(ctx.rank, ctx.mounts, self.name)
        check_wait_timeout(ctx.mounts, params.timeout_s, self.name)
        lead = ctx.rank.local_rank if params.share == "host" else rank
        makes = params.share == "private" or lead == 0
        # Every rank waits here for the databases it shares, and meets the others
        # even when its own setup fails.
        ctx.step(partial(_create, root, self._paths if makes else [], params.share))
        readers = params.readers_per_rank
        if sessions == 1 and readers == 0:
            self._open_session(ctx.check("setup"), params, rank, self._paths[0])
            return
        # Each session sets its byte once it commits no more, and a reader stops
        # once every byte of its rank is set.
        self._done = mmap.mmap(-1, sessions)
        self._workers = Workers(
            sessions + readers, partial(_worker_name, rank, sessions)
        )
        self._workers.start(
            ctx,
            self.phases(params),
            lambda j: self._start_worker(ctx, params, rank, j),
            lambda phase, rec: self._work(phase, ctx, params, rec),
            self._report,
        )

    def _start_worker(
        self, ctx: RunContext, params: SqliteParams, rank: int, j: int
    ) -> None:
        """Make this forked process worker j of `rank`: session j while j is below
        `sessions_per_rank`, on its own database or under `host` on the node's,
        and a reader of the node's database after that."""
        # SQLite forbids carrying a connection across fork(2), so each worker
        # opens its own.
        sessions = params.sessions_per_rank
        check = ctx.check("setup")
        who = f"{_worker_name(rank, sessions, j)}: "
        if j < sessions:
            self._session = j
            path = self._paths[0 if params.share == "host" else j]
            self._open_session(check, params, _writer_id(rank, j, sessions), path, who)
            return
        self._reader = True
        self._path = self._paths[0]
        self._conn = _open(check, self._path, params, who)

    def _open_session(
        self,
        check: Check,
        params: SqliteParams,
        writer: int,
        path: Path,
        who: str = "",
    ) -> None:
        """Make this process the session of writer id `writer` on database `path`:
        open its connection by `_open` with `check` and `who`, and make the
        bodies of its transactions."""
        self._writer, self._path = writer, path
        self._conn = _open(check, path, params, who)
        self._bodies = [
            _body(params.seed, writer, i, params.row_size)
            for i in range(params.txns_per_rank)
        ]

    def _report(self) -> dict[str, Any]:
        """Return what verify and the raw doc need of this session: its ops, the
        transactions of them that are unsure, its failed commits, its lock wait
        given up, if any, its retries, and its `WaitTally.doc`, or of this reader,
        what `_read_all` counted."""
        if self._reader:
            return self._read_doc
        return {
            "ops": self._ops,
            "unsure": self._unsure,
            "failed": self._failed,
            "stalled": self._stalled,
            "retries": self._retries,
            "waits": self._waits.doc(),
        }

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: SqliteParams, rec: Recorder
    ) -> None:
        if self._workers is None:
            self._commit_all(phase, ctx, params, rec)
        else:
            self._workers.run_phase(ctx, phase, rec, on_dead=self._gone)
        ctx.defer_call(partial(self._keep_raw, ctx, params))

    def _gone(self, j: int) -> None:
        """Set the byte of worker j when it is a session, which died without
        setting it, so the rank's readers stop."""
        assert self._done is not None
        if j < len(self._done):
            self._done[j] = 1

    def _work(
        self, phase: PhaseSpec, ctx: RunContext, params: SqliteParams, rec: Recorder
    ) -> None:
        if self._reader:
            self._read_doc = self._read_all(ctx, phase.name, params)
            return
        assert self._done is not None
        try:
            self._commit_all(phase, ctx, params, rec)
        finally:
            self._done[self._session] = 1

    def _read_all(
        self, ctx: RunContext, stage: str, params: SqliteParams
    ) -> dict[str, Any]:
        """Run read transactions on the node's database, pausing `read_interval_ms`
        after each, until every session of the rank is done, and return the reads,
        the read transactions that started over on `database is locked`, the read
        latency as `log2-linear-32` bucket counts, and the longest read. The
        `counter` and `rows` checks of `stage` judge each read by
        `_read_counter_fault` and `_read_row_fault` as wrong data. The `image`
        check judges a read that SQLite fails on a damaged image (`corrupt`) as
        wrong data, after which the reader reads no more. A pause looks at the
        sessions every `READER_SLICE_NS`. Any other SQLite error raises
        `ScenarioError` (kind `scenario_error`, exit 4) naming the database and
        the read."""
        counter_check = ctx.check(stage, name="counter")
        rows = ctx.check(stage, name="rows")
        image = ctx.check(stage, name="image")
        assert self._conn is not None and self._done is not None
        name = str(self._path)
        done = b"\x01" * len(self._done)
        pause = round(params.read_interval_ms * 10**6)
        seed, size = params.seed, params.row_size
        counts: Counter[int] = Counter()
        reads = busy = read_max = 0
        floor = Floor(-1)
        while True:
            t0 = ctx.clock.now_ns()
            try:
                counter, row = _read(self._conn)
            except sqlite3.Error as err:
                with suppress(sqlite3.Error):
                    self._conn.execute("ROLLBACK")
                if corrupt(err):
                    counter_check.read(
                        None,
                        lambda _: None,
                        also=[
                            (image, f"{name} read {reads}: {err}", lambda words: words)
                        ],
                    )
                    break
                if "database is locked" not in str(err):
                    raise ScenarioError(
                        ErrorKind.SCENARIO_ERROR, f"{name} read {reads} failed: {err}"
                    ) from err
                busy += 1
            else:
                took = ctx.clock.now_ns() - t0
                counts[bucket_of(took, SCHEME_BITS)] += 1
                read_max = max(read_max, took)
                reads += 1
                bad_counter = _read_counter_fault(name, floor, counter)
                bad_row = _read_row_fault(name, row, seed, size)
                counter_check.read(
                    bad_counter,
                    lambda words: words,
                    also=[(rows, bad_row, lambda words: words)],
                )
                left = pause
                while left > 0 and self._done[:] != done:
                    ctx.sleep(min(left, READER_SLICE_NS))
                    left -= READER_SLICE_NS
            if self._done[:] == done:
                break
        return {
            "reads": reads,
            "busy": busy,
            "read_ns": counts,
            "read_max_ns": read_max,
        }

    def _commit_all(
        self, phase: PhaseSpec, ctx: RunContext, params: SqliteParams, rec: Recorder
    ) -> None:
        assert self._path is not None
        # The sessions of one rank share its rank number, and under `host` its
        # database too, so their messages name the writer id that stamps their
        # rows, as verify's census does.
        who = (
            f"writer {self._writer}"
            if params.sessions_per_rank > 1
            else f"rank {ctx.rank.rank}"
        )
        timeout_ns = round(params.timeout_s * 10**9)
        written = f"{self._path}-wal" if params.journal == "wal" else str(self._path)
        check = ctx.check(phase.name, name="image")
        clock = ctx.clock if params.counts_hazards() else None
        for i in op_range(phase.iterations, phase, ctx):
            failed = None
            stalled = False
            took = None
            what = "commit to"
            watch = StallWatch(written, timeout_ns, ctx.clock)
            with rec.op(0) as op:
                try:
                    if self._conn is None:
                        what = "connect to"
                        self._conn = _connect(self._path, params)
                        what = "commit to"
                    took = _commit(
                        self._conn, self._writer, i, self._bodies[i], watch, clock
                    )
                except sqlite3.Error as err:
                    failed = err
                    # The error's class names the op's failure, one name on every
                    # Python, since 3.10 carries no SQLite error code. The run's
                    # failure message keeps SQLite's own text.
                    op.fail(type(err).__name__)
                except _LockStalled:
                    stalled = True
                    op.discard()
            self._retries += watch.retries
            if stalled:
                # The transaction rolled back, so it did not land. The next one
                # would wait on the same lock, so the session stops, and it closes
                # its connection so that it keeps no lock either.
                self._stalled.append(
                    f"{who} txn {i} on {self._path.name}, which stayed locked "
                    f"for {watch.waited_ns / 1e9:.3g} s and {watch.why()}, after "
                    f"{watch.retries} retries"
                )
                self._drop()
                break
            self._ops += 1
            if took is not None:
                wait, hold = took - op.t0_ns, op.t1_ns - took
                self._waits.add(op.t0_ns - rec.t0_ns, wait, hold, self._path.name)
            if failed is None:
                continue
            text = f"{who} txn {i}: {what} {self._path} raised {failed}"
            if not isinstance(failed, sqlite3.OperationalError) and not corrupt(failed):
                raise ScenarioError(ErrorKind.SCENARIO_ERROR, text) from failed
            # SQLite raises OperationalError for an IO, open, or lock failure,
            # and DatabaseError for a damaged image, after either of which no one
            # can tell whether the COMMIT landed. The next op opens a new
            # connection, which drops whatever state the failed one kept, and a
            # connect that fails there is that op's failure. A damaged image is
            # wrong data, and the session commits no more to it.
            self._unsure.append(i)
            self._drop()
            if corrupt(failed):
                check.read(text, lambda words: words)
                break
            self._failed.append(text)

    def _drop(self) -> None:
        """Close the session's connection, ignoring a SQLite error, and forget it,
        so the next op or verify opens a new one."""
        if self._conn is not None:
            with suppress(sqlite3.Error):
                self._conn.close()
        self._conn = None

    def _keep_raw(self, ctx: RunContext, params: SqliteParams) -> None:
        """Keep the rank's raw doc of `txn`: `retries`, the times a transaction of
        the rank or of its sessions started over after SQLite said `database is
        locked`, and with readers, the readers, their reads, the read transactions
        that started over, the pooled read latency, and the longest read."""
        sessions = params.sessions_per_rank
        reports: list[dict[str, Any]] | None = []
        if self._workers is not None:
            reports = self._workers.complete_reports()
        if reports is None:
            return
        doc: dict[str, Any] = {
            "retries": self._retries + sum(got["retries"] for got in reports[:sessions])
        }
        readers = reports[sessions:]
        if readers:
            pooled: Counter[int] = Counter()
            for got in readers:
                pooled.update({int(b): n for b, n in got["read_ns"].items()})
            doc |= {
                "readers": len(readers),
                "reads": sum(got["reads"] for got in readers),
                "reader_busy_retries": sum(got["busy"] for got in readers),
                "read_ns": histogram_record(pooled),
                "read_max_ns": max(got["read_max_ns"] for got in readers),
            }
        ctx.keep_raw("txn", doc)

    def _reports(self) -> list[dict[str, Any]]:
        """Return the report of each session and then each reader of this rank, as
        `_report` gives it. Verify runs only after every phase passed, so every
        worker reported."""
        if self._workers is None:
            return [self._report()]
        reports = self._workers.complete_reports()
        assert reports is not None, "verify runs only after every phase passed"
        return reports

    def exchange(self, ctx: VerifyContext, params: SqliteParams) -> Json:
        """Share this rank's node and, for each of its sessions, its writer id, its
        transactions, and those whose commit is unsure, which the rank that reads
        a node's database or the shared one checks its census against."""
        rank, sessions = ctx.rank.rank, params.sessions_per_rank
        writers = [
            [_writer_id(rank, k, sessions), got["ops"], got["unsure"]]
            for k, got in enumerate(self._reports()[:sessions])
        ]
        return {"node": ctx.rank.node_rank, "writers": writers}

    def verify(self, ctx: VerifyContext, params: SqliteParams) -> Json:
        """Check each database this rank reads with `_check_db`: under `private`
        its own, one per session, against what its sessions did, and else the
        node's database on the node's lowest rank under `host` and the shared one
        on rank 0 under `file`, against what every rank of that database shared
        in `exchange`. A rank whose share is missing leaves the database unread,
        since its census would miss that rank's transactions. Raise `scenario_error`
        for a database read error, a failed commit, a stalled session, or under
        `host` an EMFILE or ENFILE of the write-ahead log stat.
        On success return the node, database name, and
        session and reader reports for `judge`. Under `host`, the lowest rank of
        each node also returns the write-ahead log size, or the error of its stat
        when that error is not EMFILE or ENFILE."""
        rank, sessions = ctx.rank.rank, params.sessions_per_rank
        reports = self._reports()
        identity = ctx.check("verify", unit="databases", name="identity")
        image = ctx.check("verify", unit="databases", name="image")
        counter = (
            None
            if params.share == "file"
            else ctx.check("verify", unit="databases", name="counter")
        )
        checks = (
            None
            if counter is None
            else (counter, ctx.check("verify", unit="databases", name="rows"))
        )
        exclusion = cache(
            lambda: ctx.check("verify", "fcntl_exclusion", unit="transactions")
        )
        # The `fcntl_exclusion` check is made when it first records, so a census
        # that judged nothing records none. A census records its `miscount` as
        # the counter is read: as wrong data whose read `_check_db` counts, or
        # under `file` as event 0 of its tally, which `_judge_exclusion` follows.
        report = (
            (lambda words: exclusion().read(0, lambda k: words))
            if counter is None
            else (lambda words: counter.read(words, lambda words: words, reads=0))
        )
        unread: list[str] = []
        wal: int | None = None
        lost: str | None = None
        if params.share == "host" and ctx.rank.local_rank == 0:
            size = _wal_bytes(self._paths[0])
            if isinstance(size, OSError):
                fault = classify(size, "stat", f"{self._paths[0]}-wal")
                lost = f"write-ahead log size unread: {fault.text}"
            else:
                wal = size
        if params.share == "private":
            for k, (path, got) in enumerate(zip(self._paths, reports, strict=True)):
                w = _writer_id(rank, k, sessions)
                unsure = {(w, i) for i in got["unsure"]}
                census = SqliteCensus(
                    str(path),
                    {w: got["ops"]},
                    params.seed,
                    params.row_size,
                    unsure,
                    report,
                )
                unread += filter(
                    None, [_check_db(identity, image, path, census, checks)]
                )
        elif (ctx.rank.local_rank if params.share == "host" else rank) == 0 and all(
            share is not None for share in ctx.shared
        ):
            node = ctx.rank.node_rank
            here = [
                w
                for share in ctx.shared
                if isinstance(share, dict)
                and (params.share == "file" or share["node"] == node)
                for w in share["writers"]
            ]
            path = self._paths[0]
            census = SqliteCensus(
                str(path),
                {w: n for w, n, _ in here},
                params.seed,
                params.row_size,
                {(w, i) for w, _, got in here for i in got},
                report,
            )
            if params.share == "file":
                try:
                    damaged = _check_db(identity, image, path, census)
                finally:
                    _judge_exclusion(exclusion, census)
                unread += filter(None, [damaged])
            else:
                unread += filter(
                    None, [_check_db(identity, image, path, census, checks)]
                )
        if wal is not None:
            ctx.keep_raw("verify", {"wal_bytes": wal})
        writers = reports[:sessions]
        failed = [f for got in writers for f in got["failed"]]
        stalled = [w for got in writers for w in got["stalled"]]
        words = [*unread]
        if failed:
            words.append(_commits(failed))
        if stalled:
            words.append(_gave_up(stalled))
        if words:
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "; ".join(words))
        return {
            "node": ctx.rank.node_rank,
            "db": self._paths[0].name,
            "reports": reports,
            "wal": wal,
            "lost": lost,
        }

    @staticmethod
    def judge(ctx: JudgeContext, params: SqliteParams, docs: Sequence[Json]) -> None:
        """With `counts_hazards`, record the `lock_wait` and `sqlite` hazards of
        `txn` from every rank's doc, and then raise `ScenarioError` (kind
        `scenario_error`, exit 4) naming the lowest rank whose write-ahead log went
        unread, with every such rank's words. A node whose sessions closed a
        connection after a commit whose landing is unsure is not failed on its
        log's size, since closing the connection can remove the log."""
        sessions = params.sessions_per_rank
        if params.counts_hazards():
            _record_hazards(ctx, params, docs)
        # A session closes its connection after a commit whose landing is unsure,
        # which can remove the log of its node's database, so only a node without
        # one fails on the log's size. A session that gave up a wait closes it
        # too, but its rank's verify raised, so no judge runs.
        closed = {
            doc["node"]
            for doc in docs
            for got in doc["reports"][:sessions]
            if got["unsure"]
        }
        lost = [
            (r, doc["lost"])
            for r, doc in enumerate(docs)
            if doc["lost"] and doc["node"] not in closed
        ]
        if lost:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR,
                "; ".join(text for _, text in lost),
                rank=min(r for r, _ in lost),
            )

    def release(self, ctx: RunContext, params: SqliteParams) -> None:
        stop = [] if self._workers is None else [partial(self._workers.stop, ctx)]
        close = [] if self._conn is None else [self._conn.close]
        call_each([*stop, *close])

    def teardown(self, ctx: RunContext, params: SqliteParams) -> None:
        remove_shared(ctx, "db")


def _record_hazards(
    ctx: JudgeContext, params: SqliteParams, docs: Sequence[dict[str, Any]]
) -> None:
    """Record `lock_wait` and `sqlite` of `txn` from what every session and
    reader reported in `docs`, every rank's verify doc, and the size of each
    node database's write-ahead log, which its node's lowest rank read under
    `host`."""
    sessions = params.sessions_per_rank
    writers = [got for doc in docs for got in doc["reports"][:sessions]]
    readers = [got for doc in docs for got in doc["reports"][sessions:]]
    nodes = len({doc["node"] for doc in docs})
    if params.share == "private":
        lock = f"SQLite write locks of {len(writers)} session databases"
    elif nodes == 1:
        lock = f"SQLite write lock of {docs[0]['db']}"
    else:
        lock = f"SQLite write locks of {nodes} node databases"
    reads = pool_histograms(
        {int(b): n for b, n in got["read_ns"].items()} for got in readers
    )
    bounds = [histogram_quantile(reads, Fraction(n, 100)) for n in (50, 99)]
    p50, p99 = (None if b is None else b[1] for b in bounds)
    outcome = SqliteOutcome(
        writers=len(writers),
        busy_retries=sum(got["retries"] for got in writers),
        readers=len(readers),
        reads=sum(got["reads"] for got in readers),
        reader_busy_retries=sum(got["busy"] for got in readers),
        read_p50_ns=p50,
        read_p99_ns=p99,
        read_max_ns=max((got["read_max_ns"] for got in readers), default=None),
        wal_bytes_max=max(
            (doc["wal"] for doc in docs if doc["wal"] is not None), default=None
        ),
    )
    waits = lock_wait(lock, [got["waits"] for got in writers], sessions)
    ctx.record_hazards("txn", PhaseHazards(lock_wait=waits, sqlite=outcome))
