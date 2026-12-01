# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`swarm.sqlite` with `sessions_per_rank` above 1: each rank forks its writer
sessions, each commits to its own database as its own writer id, and verify
checks every session's database. Under `share=host` every session of a node
commits to the node's database, which the node's lowest rank checks, and reader
processes judge what they read beside the sessions."""

from __future__ import annotations

import errno
import inspect
import json
import os
import re
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterator
from contextlib import closing, suppress
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, get_args
from unittest.mock import Mock

import pytest
from pydantic import ValidationError
from support.checks import judged
from support.fakes import SharedClock, SharedCount, TickingClock
from support.planted import run_ranks, sqlite_dotfile_vfs, sqlite_no_journal_mode
from support.raises import AFTER_PHASE, fail_after_phase
from support.ranks import (
    HANG_S,
    Notes,
    drop_rank,
    run_process_ranks,
    run_thread_ranks,
)
from support.workflow_runs import run
from test_doc_links import ROOT

from prism_bench.clock import FakeClock
from prism_bench.dist.comm import RankLost, TcpHubComm
from prism_bench.errors import ErrorKind, ScenarioError
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import RunRecord, TargetInfo
from prism_bench.runner import precise_sleep
from prism_bench.scenarios import swarm_sqlite, workers
from prism_bench.scenarios.base import Check, Floor, Json, RunContext, VerifyContext
from prism_bench.scenarios.coord import StallWatch
from prism_bench.stats import bucket_bounds
from prism_bench.storage import posix
from prism_bench.storage.faults import Fault

SESSIONS = {"sessions_per_rank": 3, "txns_per_rank": 4, "duration_s": None}
HOST = {"share": "host", "txns_per_rank": 4, "row_size": 16, "duration_s": None}
_Read = tuple[object, tuple[int, int, bytes] | None]
COMMIT = swarm_sqlite._commit
CENSUS = swarm_sqlite._census
_READ = swarm_sqlite._read
_started: dict[int, float] = {}
_outlived = Path()


def READ(conn: sqlite3.Connection) -> _Read:
    """Read as `swarm_sqlite._read` does until this reader process has read for
    `HANG_S`, which no test here reaches with its readers ending as they should,
    then touch `_outlived` and fail, so a reader that never stops fails its test
    through `_readers_stop` instead of hanging the suite."""
    started = _started.setdefault(os.getpid(), time.monotonic())
    if time.monotonic() - started > HANG_S:
        _outlived.touch()
        raise sqlite3.OperationalError("reader outlived its sessions")
    return _READ(conn)


@pytest.fixture(autouse=True)
def _readers_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Bound every reader of the test by `READ`, and fail the test when one
    outlived its sessions, even when a session's failure ends the run first."""
    monkeypatch.setattr(sys.modules[__name__], "_outlived", tmp_path / "outlived")
    monkeypatch.setattr(swarm_sqlite, "_read", READ)
    yield
    assert not _outlived.exists(), "a reader outlived its sessions"


def test_sessions_above_one_need_a_share_other_than_file() -> None:
    """`sessions_per_rank` above 1 validates under every share but `file`, as its
    CHANGELOG bullet says. The bullet places each session's own database under
    `share=private`."""
    params = swarm_sqlite.SqliteParams
    journals = {"file": "delete", "host": "wal"}
    accepted = []
    for share in get_args(params.model_fields["share"].annotation):
        case = {"sessions_per_rank": 2, "share": share}
        if share in journals:
            case["journal"] = journals[share]
        try:
            params.model_validate(case)
        except ValidationError:
            continue
        accepted.append(share)
    sentence = (
        "`sessions_per_rank` above 1 needs "
        + " or ".join(f"`share={share}`" for share in accepted)
        + "."
    )
    line = next(
        line
        for line in (ROOT / "CHANGELOG.md").read_text().splitlines()
        if line.startswith("- `swarm.sqlite` gains `sessions_per_rank`")
    )
    assert (
        accepted,
        sentence in line,
        "Under `share=private`, session k of rank r commits" in line,
    ) == (["private", "host"], True, True)


@pytest.mark.parametrize(
    ("fail_stop", "expected_codes", "expected_error"),
    [
        pytest.param(False, [0], None, id="healthy"),
        pytest.param(
            True,
            [4],
            {
                "kind": "scenario_error",
                "message": "[Errno 5] Input/output error",
                "rank": 0,
                "capability": None,
            },
            id="stop-eio",
        ),
    ],
)
def test_release_closes_rank_connection_even_if_stop_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_stop: bool,
    expected_codes: list[int],
    expected_error: dict[str, object] | None,
) -> None:
    """Release closes the rank's database before teardown even if stop raises."""
    release = swarm_sqlite.SqliteScenario.release
    teardown = swarm_sqlite.SqliteScenario.teardown
    held: list[str] | None = None

    def stop_with_fault(self: workers.Workers, ctx: RunContext) -> None:
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    def release_with_workers(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> None:
        self._workers = workers.Workers(1, str)
        release(self, ctx, params)

    def observe_teardown(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> None:
        nonlocal held
        held = []
        for fd in os.listdir("/proc/self/fd"):
            with suppress(OSError):
                target = os.readlink(f"/proc/self/fd/{fd}")
                if Path(target).is_relative_to(tmp_path):
                    held.append(target)
        teardown(self, ctx, params)

    if fail_stop:
        monkeypatch.setattr(workers.Workers, "stop", stop_with_fault)
        monkeypatch.setattr(
            swarm_sqlite.SqliteScenario, "release", release_with_workers
        )
    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "teardown", observe_teardown)
    params = {
        "sessions_per_rank": 1,
        "readers_per_rank": 0,
        "txns_per_rank": 1,
        "row_size": 16,
        "duration_s": None,
    }
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    assert (codes, record["error"], held) == (expected_codes, expected_error, [])


@pytest.mark.integration
def test_sessions_commit_as_their_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each of 2 ranks forks 3 sessions, and session k of rank r commits its 4
    transactions to `r<r>-s<k>.sqlite` as writer 3r + k. The hazards hold no log
    size, which only `share=host` reads, even where a log has one.
    It runs rank processes, so it is an integration test."""
    stamps = Notes(tmp_path / "stamps")
    monkeypatch.setattr(swarm_sqlite, "_wal_bytes", lambda path: 4120)
    real = swarm_sqlite.SqliteScenario.verify

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        for path in (ctx.workdir / "db").glob(f"r{ctx.rank.rank:05d}-*.sqlite"):
            with closing(sqlite3.connect(path)) as conn:
                query = "SELECT rank, COUNT(*) FROM rows GROUP BY rank"
                stamps.add([path.name, conn.execute(query).fetchall()])
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, SESSIONS, 2, monkeypatch, ranks=run_process_ranks
    )
    [phase] = record["phases"]
    assert (codes, phase["ops"], [r["ops"] for r in phase["per_rank"]]) == (
        [0, 0],
        24,
        [12, 12],
    ), record["error"]
    assert sorted(stamps.read()) == [
        ["r00000-s000.sqlite", [[0, 4]]],
        ["r00000-s001.sqlite", [[1, 4]]],
        ["r00000-s002.sqlite", [[2, 4]]],
        ["r00001-s000.sqlite", [[3, 4]]],
        ["r00001-s001.sqlite", [[4, 4]]],
        ["r00001-s002.sqlite", [[5, 4]]],
    ]
    hazards = phase["hazards"]
    lock = hazards["lock_wait"]
    assert (lock["lock"], lock["contenders"], lock["acquisitions"]) == (
        "SQLite write locks of 6 session databases",
        6,
        24,
    )
    assert re.match(r"rank [01] proc [012] waited ", lock["witness"])
    assert hazards["sqlite"] == {
        "writers": 6,
        "busy_retries": 0,
        "readers": 0,
        "reads": 0,
        "reader_busy_retries": 0,
        "read_p50_ns": None,
        "read_p99_ns": None,
        "read_max_ns": None,
        "wal_bytes_max": None,
    }


def _delete_row(path: Path) -> None:
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("DELETE FROM rows WHERE i = 3")


def _overwrite_header(path: Path) -> None:
    with open(path, "r+b") as f:
        f.write(b"\xff" * 100)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("damage", "message"),
    [
        pytest.param(
            _delete_row, "<w>/db/r00001-s002.sqlite misses row (5, 3)", id="lost_row"
        ),
        pytest.param(
            _overwrite_header,
            "<w>/db/r00001-s002.sqlite file is not a database",
            id="unreadable",
        ),
    ],
)
def test_session_db_damaged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: Callable[[Path], None],
    message: str,
) -> None:
    """Rank 1 damages the database of its session 2, writer 5, before verify.
    It runs rank processes, so it is an integration test."""
    real = swarm_sqlite.SqliteScenario.verify

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        if ctx.rank.rank == 1:
            damage(ctx.workdir / "db" / "r00001-s002.sqlite")
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, SESSIONS, 2, monkeypatch, ranks=run_process_ranks
    )
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4, 4],
        "verify_mismatch",
        message.replace("<w>", f"{tmp_path}/prism-{record['run_id']}"),
    )


def _fail_commit(
    conn: sqlite3.Connection, writer: int, i: int, body: bytes, watch: Any, clock: Any
) -> None:
    if (writer, i) == (3, 2):
        raise sqlite3.OperationalError("disk I/O error")
    COMMIT(conn, writer, i, body, watch, clock)


def _malform(
    conn: sqlite3.Connection, writer: int, i: int, body: bytes, watch: Any, clock: Any
) -> None:
    if (writer, i) == (3, 2):
        raise sqlite3.DatabaseError("database disk image is malformed")
    COMMIT(conn, writer, i, body, watch, clock)


def _die(
    conn: sqlite3.Connection, writer: int, i: int, body: bytes, watch: Any, clock: Any
) -> None:
    if (writer, i) == (3, 2):
        os._exit(3)
    COMMIT(conn, writer, i, body, watch, clock)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        pytest.param(
            {},
            r"connect to \S+/db/r00000\.sqlite raised disk I/O error",
            id="rank",
        ),
        pytest.param(
            {"sessions_per_rank": 2},
            r"session 0 of rank 0: connect to \S+/db/r00000-s000\.sqlite raised disk "
            r"I/O error; also failed, scenario_error: session 1 of rank 0: connect "
            r"to \S+/db/r00000-s001\.sqlite raised disk I/O error",
            id="sessions",
        ),
    ],
)
def test_a_setup_connect_failure_names_the_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    message: str,
) -> None:
    """The connection that each session opens in setup fails with SQLite's `disk
    I/O error`. The run fails with `scenario_error` naming the database, in the
    words a phase op's connect uses, and with 2 sessions the second session's
    failure follows the first's."""

    def connect(path: Path, params: Any) -> sqlite3.Connection:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(swarm_sqlite, "_connect", connect)
    run = {"txns_per_rank": 4, "row_size": 16, "duration_s": None, **params}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    error = record["error"]
    assert (codes, error["kind"]) == ([4], "scenario_error")
    assert re.fullmatch(message, error["message"]), error


@pytest.mark.parametrize(
    ("mode", "words"),
    [
        pytest.param(None, None, id="default-vfs"),
        pytest.param(
            sqlite_dotfile_vfs, "SQLite kept journal mode delete, not wal", id="dotfile"
        ),
        pytest.param(
            sqlite_no_journal_mode,
            "SQLite answered no journal mode, not wal",
            id="no-row",
        ),
    ],
)
@pytest.mark.parametrize(
    ("params", "filename"),
    [
        pytest.param({}, "r00000.sqlite", id="private"),
        pytest.param(
            {"share": "host", "sessions_per_rank": 2}, "n000.sqlite", id="host"
        ),
    ],
)
def test_sqlite_requires_the_requested_journal_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    filename: str,
    mode: Callable[[pytest.MonkeyPatch], None] | None,
    words: str | None,
) -> None:
    """The unix-dotfile VFS keeps the journal in delete mode when asked for WAL.
    A journal PRAGMA that the authorizer ignores returns no mode."""
    if mode is not None:
        mode(monkeypatch)
    job = {"txns_per_rank": 2, "duration_s": None, **params}
    codes, record = run_ranks("swarm.sqlite", tmp_path, job, 1, monkeypatch)

    if words is not None:
        db = tmp_path / f"prism-{record['run_id']}" / "db" / filename
        assert (codes, record["status"], record["error"]) == (
            [3],
            "skipped",
            {
                "kind": "missing_dependency",
                "message": f"{db}: {words}",
                "rank": 0,
                "capability": None,
            },
        )
    else:
        assert (codes, record["status"], record["error"]) == ([0], "ok", None)


def test_corrupt_distinguishes_sqlite_errors(tmp_path: Path) -> None:
    """A query that the connection's authorizer denies raises a plain
    `DatabaseError` that is no damage. A malformed page, a file that is not a
    database, an index entry that a delete finds missing, and a malformed schema
    are damage."""
    path = tmp_path / "rows.sqlite"
    query = "SELECT value FROM rows"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("CREATE TABLE rows (value INTEGER)")
        (root_page,) = conn.execute(
            "SELECT rootpage FROM sqlite_master WHERE name = 'rows'"
        ).fetchone()
        (page_size,) = conn.execute("PRAGMA page_size").fetchone()
        conn.set_authorizer(lambda *_: sqlite3.SQLITE_DENY)
        with pytest.raises(sqlite3.DatabaseError) as denied:
            conn.execute(query)

    with path.open("r+b") as f:
        f.seek((root_page - 1) * page_size)
        f.write(b"\x00")
    with (
        closing(sqlite3.connect(path)) as conn,
        pytest.raises(sqlite3.DatabaseError) as malformed,
    ):
        conn.execute(query).fetchall()

    not_db = tmp_path / "not.sqlite"
    not_db.write_bytes(b"\xff" * 4096)
    with (
        closing(sqlite3.connect(not_db)) as conn,
        pytest.raises(sqlite3.DatabaseError) as not_database,
    ):
        conn.execute(query)

    schema = tmp_path / "schema.sqlite"
    with closing(sqlite3.connect(schema, isolation_level=None)) as conn:
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("CREATE TABLE rows (value INTEGER)")
        conn.execute("PRAGMA writable_schema=ON")
        conn.execute("UPDATE sqlite_master SET sql = 'CREATE TABLE rows ('")
    with (
        closing(sqlite3.connect(schema)) as conn,
        pytest.raises(sqlite3.DatabaseError) as bad_schema,
    ):
        conn.execute(query)

    indexed = tmp_path / "index.sqlite"
    with closing(sqlite3.connect(indexed, isolation_level=None)) as conn:
        conn.executescript(
            """
            PRAGMA synchronous=OFF;
            BEGIN;
            CREATE TABLE t (a INTEGER, b TEXT);
            CREATE INDEX ib ON t (b);
            CREATE TABLE e (b TEXT);
            CREATE INDEX ie ON e (b);
            INSERT INTO t VALUES (5, 'v5');
            COMMIT;
            """
        )
        (empty,) = conn.execute(
            "SELECT rootpage FROM sqlite_master WHERE name = 'ie'"
        ).fetchone()
        conn.execute("PRAGMA writable_schema=ON")
        conn.execute(
            "UPDATE sqlite_master SET rootpage = ? WHERE name = 'ib'", (empty,)
        )
    with (
        closing(sqlite3.connect(indexed)) as conn,
        pytest.raises(sqlite3.DatabaseError) as missing_entry,
    ):
        conn.execute("DELETE FROM t WHERE a = 5")

    errors = [
        denied.value,
        malformed.value,
        not_database.value,
        missing_entry.value,
        bad_schema.value,
    ]
    assert [type(err) for err in errors] == [sqlite3.DatabaseError] * 5
    assert [str(err) for err in errors[:4]] == [
        "not authorized",
        "database disk image is malformed",
        "file is not a database",
        "database disk image is malformed",
    ]
    assert str(bad_schema.value).startswith("malformed database schema (rows)")
    if sys.version_info >= (3, 11):
        assert missing_entry.value.sqlite_errorcode == sqlite3.SQLITE_CORRUPT_INDEX
    assert [swarm_sqlite.corrupt(err) for err in errors] == [
        False,
        True,
        True,
        True,
        True,
    ]


def test_a_damaged_image_counts_as_one_database_read(tmp_path: Path) -> None:
    """Verify's read of a file that SQLite does not take for a database judges it
    once, as wrong data in SQLite's words. Beside a read of another file that met
    EIO in the same check, the storage error counts 2 databases, the damaged one
    judged and the other unread."""
    path = tmp_path / "r00000.sqlite"
    path.write_bytes(b"not a database " * 300)
    census = swarm_sqlite.SqliteCensus(str(path), {0: 1}, 0, 16, set())
    unread = Fault("read", "EIO", "/w/r00001.sqlite")

    def read(check: Check) -> None:
        image = Check(
            check._store, "verify", None, frozenset(), frozenset(), "databases", "image"
        )
        assert swarm_sqlite._check_db(check, image, path, census) is None
        check.read(unread, lambda _: None, "verify")

    got = judged(read, unit="databases")
    assert (got and (got.kind.value, got.message)) == (
        "verify_mismatch",
        (
            f"{path} file is not a database; verify faults: read EIO 1, first "
            "verify: read of /w/r00001.sqlite raised EIO; 1 of 2 databases checked"
        ),
    )


@pytest.mark.parametrize(
    ("params", "message"),
    [
        pytest.param(
            {},
            "connect to <w>/db/r00000.sqlite raised file is not a database",
            id="rank",
        ),
        pytest.param(
            {"sessions_per_rank": 2},
            "session 1 of rank 0: connect to <w>/db/r00000-s001.sqlite raised file is "
            "not a database",
            id="session",
        ),
    ],
)
def test_a_damaged_image_at_a_setup_connect_is_wrong_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    message: str,
) -> None:
    """The connection that the rank or its second session opens in setup meets a
    file that SQLite does not take for a database. The run fails with
    `verify_mismatch` in the words of a phase op's connect, after the session's
    name in a forked session, and the setup failure that stops the session adds
    nothing to them."""
    real = swarm_sqlite._connect

    def connect(path: Path, params: Any) -> sqlite3.Connection:
        if path.name in ("r00000.sqlite", "r00000-s001.sqlite"):
            raise sqlite3.DatabaseError("file is not a database")
        return real(path, params)

    monkeypatch.setattr(swarm_sqlite, "_connect", connect)
    run = {"txns_per_rank": 4, "row_size": 16, "duration_s": None, **params}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "verify_mismatch",
            "message": message.replace("<w>", f"{tmp_path}/prism-{record['run_id']}"),
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("commit", "kind", "message"),
    [
        # The unsure transaction 2 of writer 3, session 1 of rank 1, passes the
        # check without its row, and the run fails after it, naming the writer
        # and the session's database.
        pytest.param(
            _fail_commit,
            "scenario_error",
            r"commit faults: 1, first writer 3 txn 2: commit to \S+/db/"
            r"r00001-s001\.sqlite raised disk I/O error",
            id="commit_fault",
        ),
        # A malformed image is wrong data that the commit found.
        pytest.param(
            _malform,
            "verify_mismatch",
            r"writer 3 txn 2: commit to \S+/db/"
            r"r00001-s001\.sqlite raised database disk image is malformed",
            id="malformed",
        ),
        pytest.param(
            _die,
            "rank_lost",
            r"session 1 of rank 1 \(pid \d+\) died with exit 3 in phase txn",
            id="session_dies",
        ),
    ],
)
def test_session_failure_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    commit: Callable[[sqlite3.Connection, int, int, bytes], None],
    kind: str,
    message: str,
) -> None:
    monkeypatch.setattr(swarm_sqlite, "_commit", commit)
    params = {**SESSIONS, "sessions_per_rank": 2}
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    assert (codes, record["error"]["kind"]) == ([4, 4], kind)
    assert re.fullmatch(message, record["error"]["message"]), record["error"]


def _unread(name: str) -> Callable[..., Any]:
    """Return a `_read_db` that raises `OperationalError("disk I/O error")` for
    the database named `name` and reads every other."""
    real = swarm_sqlite._read_db

    def read_db(path: Path, census: Any) -> None:
        if path.name == name:
            raise sqlite3.OperationalError("disk I/O error")
        real(path, census)

    return read_db


def test_session_db_read_error_keeps_another_sessions_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cannot read the database of session 0 and finds a row lost from
    session 1's, so the run fails with `verify_mismatch` naming the lost row,
    followed by the read error."""
    real = swarm_sqlite.SqliteScenario.verify

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        _delete_row(ctx.workdir / "db" / "r00000-s001.sqlite")
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    monkeypatch.setattr(swarm_sqlite, "_read_db", _unread("r00000-s000.sqlite"))
    params = {**SESSIONS, "sessions_per_rank": 2}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    db = f"{tmp_path}/prism-{record['run_id']}/db"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        (
            f"{db}/r00000-s001.sqlite misses row (1, 3); rank 0 also failed, scenario_error:"
            f" {db}/r00000-s000.sqlite read failed: disk I/O error"
        ),
    )


def _census_bug(db: str) -> Callable[[sqlite3.Connection, Any], None]:
    """Return a `_census` that raises `RuntimeError("planted census bug")`, an
    error outside `sqlite3.DatabaseError`, for the database named `db` and reads
    every other."""
    real = swarm_sqlite._census

    def census(conn: sqlite3.Connection, into: Any) -> None:
        if Path(conn.execute("PRAGMA database_list").fetchone()[2]).name == db:
            raise RuntimeError("planted census bug")
        real(conn, into)

    return census


def test_a_later_census_bug_keeps_an_earlier_sessions_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify finds a row lost from session 0's database, and the census of
    session 1's then raises an error that is no SQLite error, so the run fails
    with `verify_mismatch` naming the lost row, followed by that error."""
    real = swarm_sqlite.SqliteScenario.verify

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        _delete_row(ctx.workdir / "db" / "r00000-s000.sqlite")
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    monkeypatch.setattr(swarm_sqlite, "_census", _census_bug("r00000-s001.sqlite"))
    params = {**SESSIONS, "sessions_per_rank": 2}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    db = f"{tmp_path}/prism-{record['run_id']}/db"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        (
            f"{db}/r00000-s000.sqlite misses row (0, 3); rank 0 also failed, "
            "scenario_error: planted census bug"
        ),
    )


def _census_fails(conn: sqlite3.Connection, census: Any) -> None:
    raise sqlite3.OperationalError("disk I/O error")


@pytest.mark.parametrize("wrong", [True, False])
@pytest.mark.parametrize(
    ("params", "db"),
    [
        pytest.param({}, "r00000.sqlite", id="private"),
        pytest.param(
            {"share": "file", "journal": "delete"}, "shared.sqlite", id="file"
        ),
        pytest.param({"share": "host"}, "n000.sqlite", id="host"),
    ],
)
def test_a_failed_census_keeps_a_wrong_identity_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    wrong: bool,
) -> None:
    """A database whose identity row names another file, and whose census query
    then raises `OperationalError`, fails the run with `verify_mismatch` naming the
    row, followed by the query's error, under each `share`. The query's error alone
    keeps its `scenario_error`."""
    real = swarm_sqlite.SqliteScenario.verify

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        if wrong:
            path = ctx.workdir / "db" / db
            with closing(sqlite3.connect(path, isolation_level=None)) as conn:
                conn.execute("UPDATE identity SET path = '/elsewhere.sqlite'")
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    monkeypatch.setattr(swarm_sqlite, "_census", _census_fails)
    run = {"placement": "same_node", "txns_per_rank": 4, "duration_s": None, **params}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    kind, message = (
        (
            "verify_mismatch",
            (
                f"{path} holds the identity row of /elsewhere.sqlite; rank 0 also failed, "
                f"scenario_error: {path} read failed: disk I/O error"
            ),
        )
        if wrong
        else ("scenario_error", f"{path} read failed: disk I/O error")
    )
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        kind,
        message,
    )


_INTEGRITY = "PRAGMA integrity_check"
_COUNTER = "SELECT n FROM counter WHERE id = 0"
_ROWS = "SELECT rank, i, body FROM rows"
_Plant = dict[str, Callable[[sqlite3.Connection], Any]]


class _Planted:
    """A verify connection whose queries in `plant` answer from it, as SQL text
    to a function of the real connection, and whose other queries read the
    database."""

    def __init__(self, conn: sqlite3.Connection, plant: _Plant) -> None:
        self._conn = conn
        self._plant = plant

    def execute(self, sql: str, *args: Any) -> Any:
        if sql in self._plant:
            return self._plant[sql](self._conn)
        return self._conn.execute(sql, *args)

    def close(self) -> None:
        self._conn.close()


def _plant_census(monkeypatch: pytest.MonkeyPatch, db: str, plant: _Plant) -> None:
    """Answer the census queries of verify's read-only connection to `db` from
    `plant`, and leave every other connection as SQLite opens it."""
    real = sqlite3.connect

    def connect(database: str, *args: Any, **kwargs: Any) -> Any:
        conn = real(database, *args, **kwargs)
        if kwargs.get("uri") and database.split("?")[0].endswith(f"/{db}"):
            return _Planted(conn, plant)
        return conn

    monkeypatch.setattr(sqlite3, "connect", connect)


def _io_error_at(conn: sqlite3.Connection) -> Any:
    raise sqlite3.OperationalError("disk I/O error")


def _wrong_body_then_io(conn: sqlite3.Connection) -> Iterator[tuple[int, int, bytes]]:
    yield (0, 0, b"x" * 16)
    raise sqlite3.OperationalError("disk I/O error")


def _two_rows_then_io(conn: sqlite3.Connection) -> Iterator[Any]:
    yield from conn.execute(_ROWS).fetchmany(2)
    raise sqlite3.OperationalError("disk I/O error")


_DAMAGE = "row 3 missing from index rows_i"


def _damage_then_io(conn: sqlite3.Connection) -> Iterator[tuple[str]]:
    yield (_DAMAGE,)
    raise sqlite3.OperationalError("disk I/O error")


_CENSUS_FAULTS: dict[str, tuple[_Plant, str, int]] = {
    "integrity": (
        {_INTEGRITY: lambda conn: [(_DAMAGE,)], _COUNTER: _io_error_at},
        f"integrity_check gives '{_DAMAGE}'",
        1,
    ),
    "integrity_line": (
        {_INTEGRITY: _damage_then_io},
        f"integrity_check gives '{_DAMAGE}'",
        1,
    ),
    "wrong_body": (
        {_ROWS: _wrong_body_then_io},
        "holds row (0, 0) with a wrong body",
        3,
    ),
    "no_counter": (
        {_COUNTER: lambda conn: conn.execute("SELECT 1 WHERE 0"), _ROWS: _io_error_at},
        "holds no counter",
        2,
    ),
}
"""Each census fault that verify reads before a later query, or the rest of the
integrity result, raises: the planted answers, the words of the fault after the
database's path, and the census values read before the raise, which
`share=file` checks."""

_MODES = [
    pytest.param({}, "r00000.sqlite", id="private"),
    pytest.param({"share": "file", "journal": "delete"}, "shared.sqlite", id="file"),
    pytest.param({"share": "host"}, "n000.sqlite", id="host"),
]
_ONE = {
    "placement": "same_node",
    "txns_per_rank": 4,
    "row_size": 16,
    "duration_s": None,
}


@pytest.mark.parametrize("fault", sorted(_CENSUS_FAULTS))
@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_census_fault_outlives_a_later_query_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    fault: str,
) -> None:
    """Verify reads a healthy identity row and then a census fault, a damaged
    integrity result, a row with a wrong body, or no counter row, before a later
    query or the row cursor raises `disk I/O error`. The run fails with
    `verify_mismatch` naming the fault, followed by the read error, under each
    `share`. Under `share=file` a fault other than the damaged integrity result,
    which is wrong data, is a violation of `fcntl_exclusion`, whose `checked`
    counts only the census values read."""
    plant, words, read = _CENSUS_FAULTS[fault]
    _plant_census(monkeypatch, db, plant)
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**_ONE, **params}, 1, monkeypatch
    )
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    witness = f"{path} {words}"
    checks = [
        (c["property"], c["checked"], c["violations"]) for c in record["semantics"]
    ]
    if params.get("share") != "file":
        assert checks == []
    elif fault.startswith("integrity"):
        # A damaged integrity result is wrong data, no lost update.
        assert checks == []
    else:
        assert checks == [("fcntl_exclusion", read, 1)]
        witness = f"fcntl_exclusion violated 1 of {read}, first {witness}"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        f"{witness}; rank 0 also failed, scenario_error: {path} read failed: disk I/O error",
    )


@pytest.mark.parametrize("promised", [False, True])
def test_sqlite_census_read_error_follows_only_a_promised_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, promised: bool
) -> None:
    plant, _, _ = _CENSUS_FAULTS["wrong_body"]
    _plant_census(monkeypatch, "shared.sqlite", plant)
    codes, record = run_ranks(
        "swarm.sqlite",
        tmp_path,
        {**_ONE, "share": "file", "journal": "delete"},
        1,
        monkeypatch,
        probe=posix.target_info if promised else _nfs_nolock,
    )
    [check] = record["semantics"]
    path = f"{tmp_path}/prism-{record['run_id']}/db/shared.sqlite"
    witness = f"{path} holds row (0, 0) with a wrong body"
    read_error = f"{path} read failed: disk I/O error"
    assert (
        codes,
        check["property"],
        check["promised"],
        check["checked"],
        check["violations"],
        check["example"],
    ) == (
        [4],
        "fcntl_exclusion",
        promised,
        3,
        1,
        witness,
    )
    expected = (
        (
            "verify_mismatch",
            (
                f"fcntl_exclusion violated 1 of 3, first {witness}; "
                f"rank 0 also failed, scenario_error: {read_error}"
            ),
        )
        if promised
        else ("scenario_error", read_error)
    )
    assert (record["error"]["kind"], record["error"]["message"]) == expected
    page = (ROOT / "src/prism_bench/scenarios/docs/swarm.sqlite.md").read_text()
    assert (
        "If the mount promises `fcntl_exclusion`, the read error follows the check's message."
        in page
    )
    assert "Otherwise, the run fails with `scenario_error` for the read error" in page
    assert "each fault read is one violation, and the read error follows" not in page


@pytest.mark.parametrize(("params", "db"), _MODES)
@pytest.mark.parametrize(
    "failure", ["read", "commit", pytest.param(None, id="healthy")]
)
def test_sqlite_verify_returns_reports_only_without_a_census_read_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    failure: str | None,
) -> None:
    judge = swarm_sqlite.SqliteScenario.judge
    reports: list[Any] = []

    def observe(ctx: Any, p: Any, docs: Any) -> None:
        reports.extend(doc["reports"][0]["ops"] for doc in docs)
        judge(ctx, p, docs)

    if failure == "read":
        monkeypatch.setattr(swarm_sqlite, "_census", _census_fails)
    elif failure == "commit":
        _fail_rank0_commit1(monkeypatch)
    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "judge", staticmethod(observe))
    codes, record = run_ranks(
        "swarm.sqlite",
        tmp_path,
        {**_ONE, **params},
        1,
        monkeypatch,
    )
    [phase] = record["phases"]
    assert phase["ops"] == (3 if failure == "commit" else 4)
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    if failure == "read":
        assert (
            codes,
            reports,
            record["error"]["kind"],
            record["error"]["message"],
        ) == (
            [4],
            [],
            "scenario_error",
            f"{path} read failed: disk I/O error",
        )
    elif failure == "commit":
        assert (
            codes,
            reports,
            record["error"]["kind"],
            record["error"]["message"],
        ) == (
            [4],
            [],
            "scenario_error",
            f"commit faults: 1, first rank 0 txn 1: commit to {path} raised disk I/O error",
        )
    else:
        assert (codes, reports, record["error"]) == ([0], [4], None)
    explainer = (ROOT / "docs/benchmarks/figure/swarm.sqlite/explain.json").read_text()
    assert (
        "A database read error, a failed commit, a stalled session, or under `host` an "
        "EMFILE or ENFILE of the write-ahead log stat makes verify raise `scenario_error` "
        "instead of returning a report." in explainer
    )
    assert "A database read error makes verify raise" not in explainer
    assert (
        "each rank returns its sessions' and readers' reports and what it left unread"
        not in explainer
    )
    doc = inspect.getdoc(swarm_sqlite.SqliteScenario.verify)
    assert doc is not None
    joined = " ".join(doc.split())
    assert (
        "Raise `scenario_error` for a database read error, a failed commit, a stalled "
        "session, or under `host` an EMFILE or ENFILE of the write-ahead log stat."
        in joined
    )
    assert "Raise `scenario_error` for a database read error." not in joined
    assert "tally of the shared database" not in doc


@pytest.mark.parametrize(
    ("code", "commit_fault"),
    [
        pytest.param(errno.EMFILE, None, id="EMFILE"),
        pytest.param(errno.ENFILE, None, id="ENFILE"),
        pytest.param(errno.EIO, None, id="EIO"),
        pytest.param(errno.EMFILE, "failed", id="EMFILE-after-failed-commit"),
        pytest.param(errno.EMFILE, "stalled", id="EMFILE-after-given-up-wait"),
    ],
)
def test_sqlite_wal_stat_fd_exhaustion_skips_judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    commit_fault: Literal["failed", "stalled"] | None,
) -> None:
    judge = swarm_sqlite.SqliteScenario.judge
    judge_ran = False
    check_db = Mock(wraps=swarm_sqlite._check_db)

    def observe(ctx: Any, p: Any, docs: Any) -> None:
        nonlocal judge_ran
        judge_ran = True
        judge(ctx, p, docs)

    def wal(path: Path) -> OSError:
        return OSError(code, os.strerror(code), f"{path}-wal")

    def stall_commit(
        conn: sqlite3.Connection, w: int, i: int, body: bytes, watch: Any, clock: Any
    ) -> int | None:
        if (w, i) == (0, 1):
            raise swarm_sqlite._LockStalled
        return COMMIT(conn, w, i, body, watch, clock)

    if commit_fault == "failed":
        _fail_rank0_commit1(monkeypatch)
    elif commit_fault == "stalled":
        monkeypatch.setattr(swarm_sqlite, "_commit", stall_commit)
    monkeypatch.setattr(swarm_sqlite, "_wal_bytes", wal)
    monkeypatch.setattr(swarm_sqlite, "_check_db", check_db)
    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "judge", staticmethod(observe))
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**_ONE, "share": "host"}, 1, monkeypatch
    )
    path = f"{tmp_path}/prism-{record['run_id']}/db/n000.sqlite-wal"
    assert (codes, record["error"]["kind"]) == ([4], "scenario_error")
    if commit_fault == "failed":
        [phase] = record["phases"]
        assert phase["ops"] == 3
    elif commit_fault == "stalled":
        [phase] = record["phases"]
        assert phase["ops"] == 1
    if code == errno.EMFILE:
        assert (record["error"]["message"], judge_ran) == (
            (
                f"stat of {path} raised EMFILE: the client ran out of file descriptors, "
                "a client limit and not a storage error; raise RLIMIT_NOFILE or fs.file-max"
            ),
            False,
        )
        assert check_db.call_count == 0
    elif code == errno.ENFILE:
        assert (record["error"]["message"], judge_ran) == (
            (
                f"stat of {path} raised ENFILE: the client ran out of file descriptors, "
                "a client limit and not a storage error; raise RLIMIT_NOFILE or fs.file-max"
            ),
            False,
        )
        assert check_db.call_count == 0
    else:
        assert (record["error"]["message"], judge_ran) == (
            f"write-ahead log size unread: stat of {path} raised EIO",
            True,
        )
        assert check_db.call_count == 1

    doc = inspect.getdoc(swarm_sqlite.SqliteScenario.verify)
    assert doc is not None
    joined = " ".join(doc.split())
    assert (
        "Raise `scenario_error` for a database read error, a failed commit, a stalled "
        "session, or under `host` an EMFILE or ENFILE of the write-ahead log stat."
        in joined
    )
    assert (
        "Under `host`, the lowest rank of each node also returns the write-ahead log size, "
        "or the error of its stat when that error is not EMFILE or ENFILE." in joined
    )
    assert "returns the write-ahead log size or the stat error" not in joined
    explainer = json.loads(
        (ROOT / "docs/benchmarks/figure/swarm.sqlite/explain.json").read_text()
    )
    assert (
        "A database read error, a failed commit, a stalled session, or under `host` an "
        "EMFILE or ENFILE of the write-ahead log stat makes verify raise `scenario_error` "
        "instead of returning a report." in explainer["phases"][2]["span"]
    )
    detail = explainer["measures"]["details"][13]
    assert (
        "Under `share=host` the lowest rank of each node also stats the node database's "
        "`-wal` file in verify. An EMFILE or ENFILE of that `stat` makes verify raise "
        "`scenario_error` (exit 4) at the stat, before its other checks, whatever the "
        "sessions did. Any other failed `stat` fails the run with `scenario_error` (exit 4) "
        "after the other checks, unless a session of that node closed its connection "
        "after a failed commit or a given-up wait, which can remove the log." in detail
    )
    assert (
        "a `stat` that fails fails the run with `scenario_error` (exit 4) after the other "
        "checks" not in detail
    )
    page = (ROOT / "src/prism_bench/scenarios/docs/swarm.sqlite.md").read_text()
    assert (
        "None of these fails a run. A `stat` of the log that fails with EMFILE or ENFILE "
        "makes verify raise `scenario_error` (exit 4) at the stat, before its other "
        "checks, whatever the sessions did. A `stat` that fails with any other error, "
        "such as ESTALE, fails the run with exit 4 and kind `scenario_error`, as "
        "`write-ahead log size unread: stat of /mnt/shared/prism/prism-r/db/n000.sqlite-wal "
        "raised ESTALE`, unless a session of that node closed its connection after a "
        "failed commit or a given-up wait, which can remove the log." in page
    )
    assert (
        "but a `stat` of the log that fails, such as with ESTALE, fails it" not in page
    )
    metrics = (ROOT / "docs/metrics.md").read_text()
    assert (
        "An EMFILE or ENFILE of the log's `stat` makes verify raise `scenario_error` "
        "(exit 4) at the stat, before its other checks, whatever the sessions did. A "
        "`stat` of the log that fails with any other error, such as EIO on a soft NFS mount "
        "or ESTALE, fails the run with exit 4 and kind `scenario_error`, after verify's "
        "other checks, naming the stat and its errno." in metrics
    )
    assert (
        "A `stat` of the log that fails, such as with EIO on a soft NFS mount or ESTALE, "
        "fails the run" not in metrics
    )


@pytest.mark.parametrize(
    ("error", "words"),
    [
        pytest.param(
            sqlite3.ProgrammingError,
            "Cannot operate on a closed database.",
            id="misuse",
        ),
        pytest.param(RuntimeError, "planted census bug", id="bug"),
    ],
)
@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_census_fault_outlives_a_later_bug(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    error: type[Exception],
    words: str,
) -> None:
    """Verify's census reads an `ok` integrity result and no counter row, and then
    raises a bug of PRISM, a `ProgrammingError` such as a closed connection, or
    an error that is no SQLite error. The run fails with `verify_mismatch` naming
    the missing counter, followed by the bug, under each `share`. Under
    `share=file` the missing counter is a violation of `fcntl_exclusion`, whose
    `checked` counts the 2 census values read."""

    def census(conn: sqlite3.Connection, into: Any) -> None:
        into.integrity("ok")
        into.counter(None)
        raise error(words)

    monkeypatch.setattr(swarm_sqlite, "_census", census)
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**_ONE, **params}, 1, monkeypatch
    )
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    witness = f"{path} holds no counter"
    checks = [
        (c["property"], c["checked"], c["violations"]) for c in record["semantics"]
    ]
    if params.get("share") == "file":
        assert checks == [("fcntl_exclusion", 2, 1)]
        witness = f"fcntl_exclusion violated 1 of 2, first {witness}"
    else:
        assert checks == []
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        f"{witness}; rank 0 also failed, scenario_error: {words}",
    )


def test_a_census_fault_outlives_a_later_bug_on_rank_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=private` on 3 ranks, the census of rank 2's database reads an
    `ok` integrity result and no counter row, and then raises an error that is
    no SQLite error, while ranks 0 and 1 read theirs whole. The record leads
    with the missing counter as rank 2's `verify_mismatch`, followed by the
    error."""

    def census(conn: sqlite3.Connection, into: Any) -> None:
        if not into.name.endswith("r00002.sqlite"):
            return CENSUS(conn, into)
        into.integrity("ok")
        into.counter(None)
        raise RuntimeError("planted census bug")

    monkeypatch.setattr(swarm_sqlite, "_census", census)
    codes, record = run_ranks("swarm.sqlite", tmp_path, _ONE, 3, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/db/r00002.sqlite"
    assert (codes, record["error"]) == (
        [4] * 3,
        {
            "kind": "verify_mismatch",
            "message": (
                f"{path} holds no counter; rank 2 also failed, scenario_error: "
                "planted census bug"
            ),
            "rank": 2,
            "capability": None,
        },
    )


@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_cut_short_healthy_census_judges_nothing_before_a_bug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, str], db: str
) -> None:
    """Verify's census reads an `ok` integrity result and the counter 4 of the 4
    transactions, and then raises an error that is no SQLite error. The run
    fails with that error's `scenario_error` alone, under each `share`, with no
    missing row or check invented from the rows it never read."""

    def census(conn: sqlite3.Connection, into: Any) -> None:
        into.integrity("ok")
        into.counter(4)
        raise RuntimeError("planted census bug")

    monkeypatch.setattr(swarm_sqlite, "_census", census)
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**_ONE, **params}, 1, monkeypatch
    )
    error = record["error"]
    assert (codes, record["semantics"], error["kind"], error["message"]) == (
        [4],
        [],
        "scenario_error",
        "planted census bug",
    )


_HALF = swarm_sqlite._SCHEMA.replace(
    "INSERT INTO counter VALUES (0, 0)", "INSERT INTO counter VALUES (0, 0.5)"
)
"""The schema with a counter that starts at the REAL 0.5, which no transaction
writes. Each increment keeps it REAL and the integrity check stays `ok`, so
after 4 transactions it holds 4.5, which `CAST(n AS INTEGER)` reads as 4."""


@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_non_integer_counter_is_a_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, str], db: str
) -> None:
    """A counter that holds 4.5 after 4 transactions fails the run with
    `verify_mismatch` naming it, under each `share`, and under `share=file` is
    one violation of `fcntl_exclusion`."""
    monkeypatch.setattr(swarm_sqlite, "_SCHEMA", _HALF)
    run = {**_ONE, **params}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    witness = f"{path} holds counter 4.5, not an integer"
    checks = [
        (c["property"], c["checked"], c["violations"]) for c in record["semantics"]
    ]
    if params.get("share") == "file":
        assert checks == [("fcntl_exclusion", 4, 1)]
        witness = f"fcntl_exclusion violated 1 of 4, first {witness}"
    else:
        assert checks == []
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        witness,
    )


_ONE_TXN = {"txns_per_rank": 1, "row_size": 16, "duration_s": None}
_LATER_EIO = "disk I/O error in later integrity cursor step"


@pytest.mark.parametrize("damage", [True, False])
def test_an_integrity_line_outlives_a_later_integrity_cursor_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: bool
) -> None:
    """Through `run_job`, the integrity result of the rank's database gives one
    damage line and then its cursor raises `OperationalError`, so the run fails
    with `verify_mismatch` naming the line, followed by the read error. Without
    the damage line the read error alone keeps its `scenario_error`."""
    damaged = "row 1 missing from index sqlite_autoindex_rows_1"

    def integrity(conn: sqlite3.Connection) -> Iterator[tuple[str]]:
        if damage:
            yield (damaged,)
        raise sqlite3.OperationalError(_LATER_EIO)

    _plant_census(monkeypatch, "r00000.sqlite", {_INTEGRITY: integrity})
    code, record = run(tmp_path, "swarm.sqlite", _ONE_TXN)
    path = f"{tmp_path}/target/prism-{record['run_id']}/db/r00000.sqlite"
    unread = f"{path} read failed: {_LATER_EIO}"
    kind, message = (
        (
            "verify_mismatch",
            (
                f"{path} integrity_check gives '{damaged}'; rank 0 also failed, "
                f"scenario_error: {unread}"
            ),
        )
        if damage
        else ("scenario_error", unread)
    )
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        kind,
        message,
    )


@pytest.mark.parametrize(
    ("stored", "stored_type", "code", "message"),
    [
        pytest.param(1, "integer", 0, None, id="integer_1"),
        pytest.param(2, "integer", 4, "holds counter 2, not 1", id="integer_2"),
        pytest.param(1.5, "real", 4, "holds counter 1.5, not an integer", id="real"),
        pytest.param(
            "1garbage",
            "text",
            4,
            "holds counter '1garbage', not an integer",
            id="text",
        ),
    ],
)
def test_the_counter_is_judged_as_stored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stored: object,
    stored_type: str,
    code: int,
    message: str | None,
) -> None:
    """Through `run_job`, after one real transaction, the counter that holds the
    integer 1 is replaced by `stored`, which the integrity check passes. The
    integer 1 passes, the integer 2 is a counter mismatch, and the REAL 1.5 and
    the TEXT `1garbage` are counters that are no integer, so each fails the run
    with `verify_mismatch`."""
    real = swarm_sqlite.SqliteScenario.verify
    seen: list[Any] = []

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        with closing(sqlite3.connect(self._paths[0], isolation_level=None)) as conn:
            conn.execute("UPDATE counter SET n = ? WHERE id = 0", (stored,))
            query = "SELECT typeof(n), n FROM counter WHERE id = 0"
            seen.append(conn.execute(query).fetchone())
            seen.append(conn.execute("PRAGMA integrity_check").fetchall())
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    got, record = run(tmp_path, "swarm.sqlite", _ONE_TXN)
    path = f"{tmp_path}/target/prism-{record['run_id']}/db/r00000.sqlite"
    error = record["error"]
    assert (seen, record["phases"][0]["ops"]) == (
        [(stored_type, stored), [("ok",)]],
        1,
    )
    assert (got, error and (error["kind"], error["message"])) == (
        code,
        message and ("verify_mismatch", f"{path} {message}"),
    )


@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_cut_short_healthy_census_judges_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, str], db: str
) -> None:
    """The row cursor gives 2 healthy rows of the 4 and then raises `disk I/O
    error`. The run fails with that read's `scenario_error` alone, under each
    `share`, with no missing row, counter mismatch, or check invented from the
    rows it never read."""
    _plant_census(monkeypatch, db, {_ROWS: _two_rows_then_io})
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**_ONE, **params}, 1, monkeypatch
    )
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    assert (codes, record["semantics"], record["error"]["kind"]) == (
        [4],
        [],
        "scenario_error",
    )
    assert record["error"]["message"] == f"{path} read failed: disk I/O error"


def _counter_then(counter: int, rows: Callable[[sqlite3.Connection], Any]) -> _Plant:
    """Return the planted census answers of a counter that holds `counter` and of
    the row query `rows`."""
    return {_COUNTER: lambda conn: conn.execute("SELECT ?", (counter,)), _ROWS: rows}


@pytest.mark.parametrize(
    ("counter", "rows", "words", "file"),
    [
        pytest.param(1, _io_error_at, "holds counter 1, not 2", (2, 1), id="mismatch"),
        pytest.param(0, _io_error_at, "holds counter 0, not 2", (2, 1), id="far_off"),
        pytest.param(
            1,
            _wrong_body_then_io,
            "holds counter 1, not 2",
            (3, 2),
            id="mismatch_then_row",
        ),
        pytest.param(2, _io_error_at, None, None, id="healthy"),
    ],
)
@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_sure_counter_mismatch_outlives_a_later_row_query_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    counter: int,
    rows: Callable[[sqlite3.Connection], Any],
    words: str | None,
    file: tuple[int, int] | None,
) -> None:
    """Both of 2 commits succeed, so the counter must hold 2 whatever the rows
    hold. Verify reads the counter `counter`, and then its row query raises `disk
    I/O error`, at once or after a row with a wrong body. The counter 1 or 0
    fails the run with `verify_mismatch` naming it, before the row it read,
    followed by the read error, under each `share`. Under `share=file` the
    counter is one violation of `fcntl_exclusion`, and the row one more, of the
    census values read, the integrity result, the counter, and the row, as
    `file` counts them. The counter 2 leaves the read error's `scenario_error`
    alone."""
    _plant_census(monkeypatch, db, _counter_then(counter, rows))
    run = {**_ONE, "txns_per_rank": 2, **params}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    unread = f"{path} read failed: disk I/O error"
    checks = [
        (c["property"], c["checked"], c["violations"]) for c in record["semantics"]
    ]
    want: list[tuple[str, int, int]] = []
    kind, message = "scenario_error", unread
    if words is not None and file is not None:
        witness = f"{path} {words}"
        if params.get("share") == "file":
            checked, violations = file
            want = [("fcntl_exclusion", checked, violations)]
            witness = (
                f"fcntl_exclusion violated {violations} of {checked}, first {witness}"
            )
        elif rows is _wrong_body_then_io:
            witness += (
                f"; rank 0 also failed, verify_mismatch: {path} holds row (0, 0) "
                "with a wrong body"
            )
        kind = "verify_mismatch"
        message = f"{witness}; rank 0 also failed, scenario_error: {unread}"
    assert (codes, checks, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        want,
        kind,
        message,
    )


@pytest.mark.parametrize("counter", [2, 3])
@pytest.mark.parametrize(("params", "db"), _MODES)
def test_an_unsure_commit_leaves_the_counter_to_the_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    counter: int,
) -> None:
    """The commit of transaction 1 of 3 fails, so the counter holds 2 or 3 as
    that transaction did not or did land, which only its row shows. Verify reads
    the counter `counter`, and then its row query raises `disk I/O error`. The
    run fails with `scenario_error` naming the read error and the failed commit,
    under each `share`, with no counter mismatch or check judged from the rows
    it never read."""
    _fail_rank0_commit1(monkeypatch)
    _plant_census(monkeypatch, db, _counter_then(counter, _io_error_at))
    run = {**_ONE, "txns_per_rank": 3, **params}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    failed = (
        f"commit faults: 1, first rank 0 txn 1: commit to {path} raised disk I/O error"
    )
    error = record["error"]
    assert (codes, record["semantics"], error["kind"], error["message"]) == (
        [4],
        [],
        "scenario_error",
        f"{path} read failed: disk I/O error; {failed}",
    )


_IDENTITY = "SELECT path FROM identity WHERE id = 0"
_WRONG = ("wrong", "violation")


def _verify_contexts(monkeypatch: pytest.MonkeyPatch) -> list[RunContext]:
    """Return the list to which each verify of the run adds its context, so a
    test reads the rank's store while verify records in it."""
    contexts: list[RunContext] = []
    real = swarm_sqlite.SqliteScenario.verify

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        contexts.append(ctx)
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    return contexts


def _verify_findings(ctx: RunContext, kinds: Collection[str]) -> list[list[Any]]:
    """Return the findings of verify of `kinds` that the store of `ctx` counts,
    each as `[kind, property, unit, n, first words]`."""
    return [
        [kind, prop, unit, n, first]
        for _, _, stage, kind, prop, _, unit, *_name, n, first in ctx.store.doc()
        if stage == "verify" and kind in kinds and n
    ]


def _named_findings(ctx: RunContext, stage: str) -> list[list[Any]]:
    return [
        [kind, prop, *(name or [""]), n, first]
        for _, _, where, kind, prop, _, _, *name, n, first in ctx.store.doc()
        if where == stage and kind in (*_WRONG, "read") and n
    ]


def _wrong_first_row(conn: sqlite3.Connection) -> Iterator[Any]:
    rows = conn.execute(_ROWS)
    writer, i, _ = next(rows)
    yield writer, i, b"x" * 16
    yield from rows


def _malformed_rows(conn: sqlite3.Connection) -> Any:
    raise sqlite3.DatabaseError("database disk image is malformed")


@pytest.mark.parametrize("fault", ["no_counter", "integrity", "body_alone"])
@pytest.mark.parametrize(("params", "db"), _MODES)
def test_verify_keeps_counter_or_integrity_beside_wrong_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    fault: str,
) -> None:
    """Verify reads row (0, 0) with a wrong body, beside no counter row, an
    integrity result other than `ok`, or neither. Under `share=private` and
    `share=host` the record names each fault as wrong data, the body last. Under
    `share=file` the integrity result is wrong data, and the counter and the body
    are violations of `fcntl_exclusion`, with the counter's words as the example
    when the counter row is missing."""
    contexts = _verify_contexts(monkeypatch)
    plant: _Plant = {_ROWS: _wrong_first_row}
    if fault == "no_counter":
        plant[_COUNTER] = lambda conn: conn.execute("SELECT 1 WHERE 0")
    elif fault == "integrity":
        plant[_INTEGRITY] = lambda conn: [(_DAMAGE,)]
    _plant_census(monkeypatch, db, plant)
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**_ONE, "txns_per_rank": 2, **params}, 1, monkeypatch
    )
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    body = f"{path} holds row (0, 0) with a wrong body"
    counter = f"{path} holds no counter" if fault == "no_counter" else None
    image = (
        f"{path} integrity_check gives 'row 3 missing from index rows_i'"
        if fault == "integrity"
        else None
    )
    found: list[list[Any]] = [["read", None, "", 1, ""]]
    checks: list[dict[str, Any]] = []
    notes: list[str] = []
    if image is not None:
        found.append(["wrong", None, "image", 1, image])
        notes.append(image)
    if params.get("share") == "file":
        violations, example = (2, counter) if counter is not None else (1, body)
        checks = [
            {
                "property": "fcntl_exclusion",
                "promised": True,
                "checked": 2,
                "violations": violations,
                "example": example,
                "timed_out": 0,
                "faults": {},
                "calls": {},
                "misses": {},
            }
        ]
        found.extend(
            [
                ["read", None, "", 2, ""],
                ["violation", "fcntl_exclusion", "", violations, example],
            ]
        )
        notes.append(f"fcntl_exclusion violated {violations} of 2, first {example}")
    else:
        if counter is not None:
            found.append(["wrong", None, "counter", 1, counter])
            notes.append(counter)
        found.append(["wrong", None, "rows", 1, body])
        notes.append(body)
    assert (
        codes,
        record["semantics"],
        record["error"],
        _named_findings(contexts[0], "verify"),
    ) == (
        [4],
        checks,
        {
            "kind": "verify_mismatch",
            "message": "; rank 0 also failed, verify_mismatch: ".join(notes),
            "rank": 0,
            "capability": None,
        },
        found,
    )


@pytest.mark.parametrize(
    "wrong_identity", [True, False], ids=["two_faults", "image_alone"]
)
@pytest.mark.parametrize(("params", "db"), _MODES)
def test_verify_keeps_identity_beside_failed_integrity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    wrong_identity: bool,
) -> None:
    """Verify reads an integrity result other than `ok`, with an identity row
    that names another database or its own path. The record names the identity
    row, when wrong, then the integrity result, as wrong data under every
    `share`. Under `share=file` no transaction breaks `fcntl_exclusion`."""
    contexts = _verify_contexts(monkeypatch)
    plant: _Plant = {_INTEGRITY: lambda conn: [(_DAMAGE,)]}
    if wrong_identity:
        plant[_IDENTITY] = lambda conn: conn.execute("SELECT '/elsewhere.sqlite'")
    _plant_census(monkeypatch, db, plant)
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**_ONE, "txns_per_rank": 2, **params}, 1, monkeypatch
    )
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    image = f"{path} integrity_check gives 'row 3 missing from index rows_i'"
    message = image
    found: list[list[Any]] = [["read", None, "", 1, ""]]
    if wrong_identity:
        identity = f"{path} holds the identity row of /elsewhere.sqlite"
        message = f"{identity}; rank 0 also failed, verify_mismatch: {image}"
        found.append(["wrong", None, "identity", 1, identity])
    found.append(["wrong", None, "image", 1, image])
    checks: list[dict[str, Any]] = []
    if params.get("share") == "file":
        checks = [
            {
                "property": "fcntl_exclusion",
                "promised": True,
                "checked": 2,
                "violations": 0,
                "example": None,
                "timed_out": 0,
                "faults": {},
                "calls": {},
                "misses": {},
            }
        ]
        found.append(["read", None, "", 2, ""])
    assert (
        codes,
        record["semantics"],
        record["error"],
        _named_findings(contexts[0], "verify"),
    ) == (
        [4],
        checks,
        {"kind": "verify_mismatch", "message": message, "rank": 0, "capability": None},
        found,
    )


@pytest.mark.parametrize("counter", [1, 2], ids=["mismatch", "healthy_counter"])
@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_whole_census_names_the_counter_and_wrong_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    counter: int,
) -> None:
    """The counter and body have separate words unless both violate one property."""
    contexts = _verify_contexts(monkeypatch)
    _plant_census(monkeypatch, db, _counter_then(counter, _wrong_first_row))
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**_ONE, "txns_per_rank": 2, **params}, 1, monkeypatch
    )
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    miscount = f"{path} holds counter 1, not 2"
    body = f"{path} holds row (0, 0) with a wrong body"
    checks = [
        (c["property"], c["checked"], c["violations"]) for c in record["semantics"]
    ]
    want: list[tuple[str, int, int]] = []
    read = ["read", None, "", 1, ""]
    if params.get("share") == "file":
        if counter == 1:
            message = f"fcntl_exclusion violated 2 of 2, first {miscount}"
            want = [("fcntl_exclusion", 2, 2)]
            found = [
                read,
                ["read", None, "", 2, ""],
                ["violation", "fcntl_exclusion", "", 2, miscount],
            ]
        else:
            message = f"fcntl_exclusion violated 1 of 2, first {body}"
            want = [("fcntl_exclusion", 2, 1)]
            found = [
                read,
                ["read", None, "", 2, ""],
                ["violation", "fcntl_exclusion", "", 1, body],
            ]
    elif counter == 1:
        message = f"{miscount}; rank 0 also failed, verify_mismatch: {body}"
        found = [
            read,
            ["wrong", None, "counter", 1, miscount],
            ["wrong", None, "rows", 1, body],
        ]
    else:
        message = body
        found = [read, ["wrong", None, "rows", 1, body]]
    error = record["error"]
    assert (
        codes,
        checks,
        error["kind"],
        error["message"],
        _named_findings(contexts[0], "verify"),
    ) == ([4], want, "verify_mismatch", message, found)


@pytest.mark.parametrize("counter", [1, 2], ids=["mismatch", "healthy_counter"])
def test_verify_names_one_sessions_counter_and_anothers_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, counter: int
) -> None:
    """One session's counter does not hide a malformed image in another session."""
    contexts = _verify_contexts(monkeypatch)
    _plant_census(
        monkeypatch,
        "r00000-s000.sqlite",
        _counter_then(counter, lambda c: c.execute(_ROWS)),
    )
    _plant_census(monkeypatch, "r00000-s001.sqlite", {_ROWS: _malformed_rows})
    params = {**_ONE, "txns_per_rank": 2, "sessions_per_rank": 2}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    db = f"{tmp_path}/prism-{record['run_id']}/db"
    miscount = f"{db}/r00000-s000.sqlite holds counter 1, not 2"
    damaged = f"{db}/r00000-s001.sqlite database disk image is malformed"
    found = [["read", None, "", 2, ""]]
    message = damaged
    if counter == 1:
        found.append(["wrong", None, "counter", 1, miscount])
        message = f"{miscount}; rank 0 also failed, verify_mismatch: {damaged}"
    found.append(["wrong", None, "image", 1, damaged])
    error = record["error"]
    assert (
        codes,
        record["semantics"],
        error["kind"],
        error["message"],
        _named_findings(contexts[0], "verify"),
    ) == ([4], [], "verify_mismatch", message, found)


@pytest.mark.parametrize("wrong_body", [True, False], ids=["wrong_body", "no_row"])
@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_cut_short_census_names_the_wrong_body_and_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    wrong_body: bool,
) -> None:
    """A row seen before a malformed image keeps its own words."""
    contexts = _verify_contexts(monkeypatch)

    def rows(conn: sqlite3.Connection) -> Iterator[tuple[int, int, bytes]]:
        if wrong_body:
            yield 0, 0, b"x" * 16
        _malformed_rows(conn)

    _plant_census(monkeypatch, db, {_ROWS: rows})
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**_ONE, "txns_per_rank": 2, **params}, 1, monkeypatch
    )
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    body = f"{path} holds row (0, 0) with a wrong body"
    damaged = f"{path} database disk image is malformed"
    checks = [
        (c["property"], c["checked"], c["violations"]) for c in record["semantics"]
    ]
    want: list[tuple[str, int, int]] = []
    found = [["read", None, "", 1, ""]]
    message = damaged
    if wrong_body and params.get("share") == "file":
        want = [("fcntl_exclusion", 3, 1)]
        message += f"; rank 0 also failed, verify_mismatch: fcntl_exclusion violated 1 of 3, first {body}"
        found.extend(
            [
                ["wrong", None, "image", 1, damaged],
                ["read", None, "", 3, ""],
                ["violation", "fcntl_exclusion", "", 1, body],
            ]
        )
    else:
        found.append(["wrong", None, "image", 1, damaged])
        if wrong_body:
            message = f"{damaged}; rank 0 also failed, verify_mismatch: {body}"
            found.append(["wrong", None, "rows", 1, body])
    error = record["error"]
    assert (
        codes,
        checks,
        error["kind"],
        error["message"],
        _named_findings(contexts[0], "verify"),
    ) == ([4], want, "verify_mismatch", message, found)


@pytest.mark.parametrize(
    ("fail", "counter"),
    [
        pytest.param(False, 1, id="sure"),
        pytest.param(False, 2, id="healthy"),
        pytest.param(True, 2, id="unsure"),
    ],
)
@pytest.mark.parametrize(("params", "db"), _MODES)
def test_the_store_holds_a_sure_counter_mismatch_before_the_row_query(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    fail: bool,
    counter: int,
) -> None:
    """The rank commits 2 transactions, or attempts 3 and the commit of
    transaction 1 fails. Verify reads the counter `counter`, and then its row
    query raises `disk I/O error`. When the row query starts, the rank's store
    already holds the counter 1 of 2 transactions: as wrong data under
    `share=private` and `share=host`, and under `share=file` as the first event
    of `fcntl_exclusion`, judged and a violation. It holds no finding of verify
    for the counter 2 of 2, nor when the failed commit leaves the counter to the
    rows."""
    contexts = _verify_contexts(monkeypatch)
    found: list[list[list[Any]]] = []

    def rows(conn: sqlite3.Connection) -> Any:
        found.append(_verify_findings(contexts[0], ("judged", "read", *_WRONG)))
        raise sqlite3.OperationalError("disk I/O error")

    if fail:
        _fail_rank0_commit1(monkeypatch)
    _plant_census(monkeypatch, db, _counter_then(counter, rows))
    run = {**_ONE, "txns_per_rank": 3 if fail else 2, **params}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    words = f"{tmp_path}/prism-{record['run_id']}/db/{db} holds counter 1, not 2"
    want: list[list[Any]] = []
    if counter == 1 and params.get("share") == "file":
        want = [
            ["judged", "fcntl_exclusion", "files", 1, ""],
            ["read", None, "transactions", 1, ""],
            ["violation", "fcntl_exclusion", "files", 1, words],
        ]
    elif counter == 1:
        want = [["wrong", None, "files", 1, words]]
    assert (codes, found) == ([4], [want])


@pytest.mark.parametrize(
    "counter", [pytest.param(1, id="mismatch"), pytest.param(2, id="healthy")]
)
def test_a_counter_check_survives_an_unrelated_index_defect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, counter: int
) -> None:
    """Under `share=file` both of 2 commits succeed. Before verify, an index of
    an unrelated table is built under a NOCASE collation that sorts in reverse,
    so the integrity check, under SQLite's own NOCASE, finds two of its rows
    missing. Verify reads that integrity result, then the counter `counter`, and
    then a row query that raises `disk I/O error`. The counter 1 is 1 violation
    of `fcntl_exclusion` in 2 checked, beside the integrity result as wrong data
    and the read error. The counter 2 leaves the integrity result and the read
    error alone."""
    contexts = _verify_contexts(monkeypatch)
    real = swarm_sqlite.SqliteScenario.verify
    db = "shared.sqlite"

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: VerifyContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        path = ctx.workdir / "db" / db
        with closing(sqlite3.connect(path)) as conn, conn:
            assert conn.execute(_COUNTER).fetchone() == (2,)
            assert conn.execute("SELECT COUNT(*) FROM rows").fetchone() == (2,)
            conn.execute("UPDATE counter SET n = ? WHERE id = 0", (counter,))
            conn.create_collation("NOCASE", lambda a, b: (a < b) - (a > b))
            conn.execute("CREATE TABLE unrelated (v TEXT)")
            conn.execute("CREATE INDEX unordered ON unrelated(v COLLATE NOCASE)")
            conn.executemany(
                "INSERT INTO unrelated VALUES (?)", [("a",), ("b",), ("c",)]
            )
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    _plant_census(monkeypatch, db, {_ROWS: _io_error_at})
    run = {**_ONE, "share": "file", "journal": "delete", "txns_per_rank": 2}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    damage = (
        f"{path} integrity_check gives 'row 1 missing from index unordered; "
        "row 3 missing from index unordered'"
    )
    message = f"{damage}; rank 0 also failed, scenario_error: {path} read failed: disk I/O error"
    want: list[tuple[str, int, int]] = []
    found = [["wrong", None, "files", 1, damage]]
    if counter == 1:
        words = f"{path} holds counter 1, not 2"
        message = (
            f"fcntl_exclusion violated 1 of 2, first {words}; rank 0 also failed, "
            f"verify_mismatch: {message}"
        )
        want = [("fcntl_exclusion", 2, 1)]
        found = [["violation", "fcntl_exclusion", "files", 1, words], *found]
    checks = [
        (c["property"], c["checked"], c["violations"]) for c in record["semantics"]
    ]
    error = record["error"]
    assert (codes, checks, error["kind"], error["message"]) == (
        [4],
        want,
        "verify_mismatch",
        message,
    )
    assert _verify_findings(contexts[0], _WRONG) == found


@pytest.mark.parametrize(
    "counter", [pytest.param(1, id="mismatch"), pytest.param(2, id="healthy")]
)
@pytest.mark.parametrize(("params", "db"), _MODES)
def test_the_store_holds_a_sure_counter_mismatch_after_an_integrity_defect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    counter: int,
) -> None:
    """Both of 2 commits succeed. Verify reads an integrity result with one
    defect line, then the counter `counter`, and then a row query that raises
    `disk I/O error`. With the counter 1, the rank's store holds the counter
    mismatch when the row query starts, as wrong data under `share=private` and
    `share=host` and as the first event of `fcntl_exclusion` under `share=file`.
    After verify the store also keeps the integrity result's own words as wrong
    data under each `share`. The counter 2 leaves the integrity result and the
    read error alone."""
    contexts = _verify_contexts(monkeypatch)
    at_rows: list[list[list[Any]]] = []

    def rows(conn: sqlite3.Connection) -> Any:
        at_rows.append(_verify_findings(contexts[0], ("judged", "read", *_WRONG)))
        return _io_error_at(conn)

    _plant_census(
        monkeypatch,
        db,
        {_INTEGRITY: lambda conn: [(_DAMAGE,)], **_counter_then(counter, rows)},
    )
    run = {**_ONE, "txns_per_rank": 2, **params}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    assert record["phases"][0]["ops"] == 2
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    words = f"integrity_check gives '{_DAMAGE}'"
    damage = f"{path} {words}"
    error = record["error"]
    if counter == 2:
        assert at_rows == [[]]
        assert _verify_findings(contexts[0], _WRONG) == [
            ["wrong", None, "files", 1, damage]
        ]
        assert (codes, record["semantics"], error["kind"], error["message"]) == (
            [4],
            [],
            "verify_mismatch",
            (
                f"{path} {words}; rank 0 also failed, scenario_error: {path} read "
                "failed: disk I/O error"
            ),
        )
        return

    witness = f"{path} holds counter 1, not 2"
    want: list[tuple[str, int, int]] = []
    before = [["wrong", None, "files", 1, witness]]
    after = [
        ["wrong", None, "files", 1, witness],
        ["wrong", None, "files", 1, damage],
    ]
    message = f"{witness}; rank 0 also failed, verify_mismatch: {damage}"
    if params.get("share") == "file":
        want = [("fcntl_exclusion", 2, 1)]
        before = [
            ["judged", "fcntl_exclusion", "files", 1, ""],
            ["read", None, "transactions", 1, ""],
            ["violation", "fcntl_exclusion", "files", 1, witness],
        ]
        after = [
            ["violation", "fcntl_exclusion", "files", 1, witness],
            ["wrong", None, "files", 1, damage],
        ]
        message = (
            f"fcntl_exclusion violated 1 of 2, first {witness}; rank 0 also failed, "
            f"verify_mismatch: {damage}"
        )
    assert at_rows == [before]
    assert _verify_findings(contexts[0], _WRONG) == after
    checks = [
        (c["property"], c["checked"], c["violations"]) for c in record["semantics"]
    ]
    assert (codes, checks, error["kind"], error["message"]) == (
        [4],
        want,
        "verify_mismatch",
        f"{message}; rank 0 also failed, scenario_error: {path} read failed: disk I/O error",
    )


@pytest.mark.parametrize("counter", [1, 2])
@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_wrong_identity_row_leaves_the_counter_unjudged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    counter: int,
) -> None:
    """Both of 2 commits succeed. Verify reads an identity row that names another
    database, then the counter `counter`, and then a row query that raises
    `disk I/O error`. The run fails with `verify_mismatch` naming the identity
    row, followed by the read error, under each `share`, and records no
    `fcntl_exclusion` check under `share=file`, since the counter is another
    database's."""
    first = {_IDENTITY: lambda conn: conn.execute("SELECT '/elsewhere.sqlite'")}
    words = "holds the identity row of /elsewhere.sqlite"
    _plant_census(monkeypatch, db, {**first, **_counter_then(counter, _io_error_at)})
    run = {**_ONE, "txns_per_rank": 2, **params}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    error = record["error"]
    assert (codes, record["semantics"], error["kind"], error["message"]) == (
        [4],
        [],
        "verify_mismatch",
        (
            f"{path} {words}; rank 0 also failed, scenario_error: {path} read "
            "failed: disk I/O error"
        ),
    )


@pytest.mark.parametrize("counter", [1, 0])
@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_whole_census_counts_a_sure_counter_mismatch_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    counter: int,
) -> None:
    """Both of 2 commits succeed, and verify reads the counter `counter` and every
    row whole. The run fails with `verify_mismatch` naming the counter, which
    the rank's store counts once, as wrong data under `share=private` and
    `share=host`, and under `share=file` as one violation of `fcntl_exclusion`
    per lost increment, of the 2 transactions."""
    contexts = _verify_contexts(monkeypatch)
    _plant_census(monkeypatch, db, _counter_then(counter, lambda c: c.execute(_ROWS)))
    run = {**_ONE, "txns_per_rank": 2, **params}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    words = f"{path} holds counter {counter}, not 2"
    checks = [
        (c["property"], c["checked"], c["violations"]) for c in record["semantics"]
    ]
    want: list[tuple[str, int, int]] = []
    message, found = words, [["wrong", None, "files", 1, words]]
    if params.get("share") == "file":
        lost = 2 - counter
        want = [("fcntl_exclusion", 2, lost)]
        message = f"fcntl_exclusion violated {lost} of 2, first {words}"
        found = [["violation", "fcntl_exclusion", "files", lost, words]]
    error = record["error"]
    assert (codes, checks, error["kind"], error["message"]) == (
        [4],
        want,
        "verify_mismatch",
        message,
    )
    assert _verify_findings(contexts[0], _WRONG) == found


def _planted_bug(self: swarm_sqlite.SqliteCensus) -> tuple[int, str | None, str | None]:
    raise MemoryError("planted census bug")


@pytest.mark.parametrize("counter", [1, 2])
@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_sure_counter_mismatch_outlives_a_failed_census_judgment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    counter: int,
) -> None:
    """Both of 2 commits succeed. Verify reads the counter `counter`, its row
    query raises `disk I/O error`, and then the census's judgment of what it
    read raises `MemoryError`. The counter 1 fails the run with
    `verify_mismatch` naming it, under `share=file` as a violation of
    `fcntl_exclusion`, followed by the `MemoryError`, under each `share`. The
    counter 2 leaves the `MemoryError` alone."""
    monkeypatch.setattr(swarm_sqlite.SqliteCensus, "_fault_summary", _planted_bug)
    _plant_census(monkeypatch, db, _counter_then(counter, _io_error_at))
    run = {**_ONE, "txns_per_rank": 2, **params}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    words = f"{tmp_path}/prism-{record['run_id']}/db/{db} holds counter 1, not 2"
    kind, message = "scenario_error", "planted census bug"
    if counter == 1:
        if params.get("share") == "file":
            words = f"fcntl_exclusion violated 1 of 1, first {words}"
        kind = "verify_mismatch"
        message = f"{words}; rank 0 also failed, scenario_error: {message}"
    error = record["error"]
    assert (codes, error["kind"], error["message"]) == ([4], kind, message)


@pytest.mark.parametrize("counter", [1, 2])
@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_sure_counter_mismatch_leads_a_later_malformed_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, str],
    db: str,
    counter: int,
) -> None:
    """Both of 2 commits succeed. Verify reads the counter `counter`, and then its
    one row query raises `database disk image is malformed`. The counter 1 fails
    the run with `verify_mismatch` naming the counter. Under `share=file` the
    counter is a violation of `fcntl_exclusion`, 1 of the 2 census values read,
    and the malformed image, wrong data, follows it. Under `share=private` and
    `share=host` the counter and the image are separate findings of wrong data.
    The counter 2 leaves the malformed image alone."""
    contexts = _verify_contexts(monkeypatch)
    queries: list[str] = []

    def rows(conn: sqlite3.Connection) -> Any:
        queries.append(_ROWS)
        raise sqlite3.DatabaseError("database disk image is malformed")

    _plant_census(monkeypatch, db, _counter_then(counter, rows))
    run = {**_ONE, "txns_per_rank": 2, **params}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    damaged = f"{path} database disk image is malformed"
    words = f"{path} holds counter 1, not 2"
    checks = [
        (c["property"], c["checked"], c["violations"]) for c in record["semantics"]
    ]
    want: list[tuple[str, int, int]] = []
    message, found = damaged, [["wrong", None, "files", 1, damaged]]
    if counter == 1 and params.get("share") == "file":
        want = [("fcntl_exclusion", 2, 1)]
        message = (
            f"fcntl_exclusion violated 1 of 2, first {words}; rank 0 also failed, "
            f"verify_mismatch: {damaged}"
        )
        found = [["violation", "fcntl_exclusion", "files", 1, words], *found]
    elif counter == 1:
        message = f"{words}; rank 0 also failed, verify_mismatch: {damaged}"
        found = [["wrong", None, "files", 1, words], *found]
    error = record["error"]
    assert (codes, queries, checks, error["kind"], error["message"]) == (
        [4],
        [_ROWS],
        want,
        "verify_mismatch",
        message,
    )
    assert _verify_findings(contexts[0], _WRONG) == found


def test_a_sessions_sure_counter_mismatch_leads_another_sessions_malformed_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=private`, each of 2 sessions commits 2 transactions. Verify
    reads the counter 1 of session 0's database, whose row query then raises
    `disk I/O error`, and the row query of session 1's database raises
    `database disk image is malformed`. The run fails with `verify_mismatch`
    naming session 0's counter, then session 1's malformed image and session 0's
    read error."""
    contexts = _verify_contexts(monkeypatch)

    def malformed(conn: sqlite3.Connection) -> Any:
        raise sqlite3.DatabaseError("database disk image is malformed")

    _plant_census(monkeypatch, "r00000-s000.sqlite", _counter_then(1, _io_error_at))
    _plant_census(monkeypatch, "r00000-s001.sqlite", {_ROWS: malformed})
    run = {**_ONE, "txns_per_rank": 2, "sessions_per_rank": 2}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    db = f"{tmp_path}/prism-{record['run_id']}/db"
    path = f"{db}/r00000-s000.sqlite"
    words = f"{path} holds counter 1, not 2"
    unread = f"{path} read failed: disk I/O error"
    damaged = f"{db}/r00000-s001.sqlite database disk image is malformed"
    error = record["error"]
    assert (codes, error["kind"], error["message"]) == (
        [4],
        "verify_mismatch",
        (
            f"{words}; rank 0 also failed, verify_mismatch: {damaged}; "
            f"rank 0 also failed, scenario_error: {unread}"
        ),
    )
    assert _verify_findings(contexts[0], _WRONG) == [
        ["wrong", None, "files", 1, words],
        ["wrong", None, "files", 1, damaged],
    ]


@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_census_fault_fails_the_plan_after_a_clean_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, str], db: str
) -> None:
    """A run whose census read a row with a wrong body before the cursor raised,
    and whose retry passed, still fails the plan with a `verify` result, and
    under `share=file` with the promised `fcntl_exclusion` too."""
    run = {**_ONE, **params}
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
    with monkeypatch.context() as m:
        _plant_census(m, db, {_ROWS: _wrong_body_then_io})
        _, failed = run_ranks("swarm.sqlite", tmp_path / "a", run, 1, m)
    _, retry = run_ranks("swarm.sqlite", tmp_path / "b", run, 1, monkeypatch)
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "retry",
            "intent": "keep a census fault that a clean retry follows",
            "targets": {"t": str(tmp_path / "a")},
            "jobs": [
                {
                    "name": "db",
                    "scenario": "swarm.sqlite",
                    "target": "t",
                    "ranks": 1,
                    "repeat": 1,
                    "params": run,
                }
            ],
        }
    )
    [(_, _, spec)] = expand(plan)
    records = [
        RunRecord.model_validate({**r, "job_id": spec.job_id}) for r in (failed, retry)
    ]
    verdict = evaluate(plan, records)
    assert (failed["error"]["kind"], retry["status"], verdict.verdict) == (
        "verify_mismatch",
        "ok",
        "fail",
    )
    results = [("verify", "fail", "verify mismatch")]
    if params.get("share") == "file":
        results.insert(0, ("semantics", "fail", "promised property violated"))
    assert [(r.metric, r.verdict, r.reason) for r in verdict.results] == results


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        pytest.param(swarm_sqlite, "lock_wait", id="lock_wait"),
        pytest.param(RunContext, "record_hazards", id="record_hazards"),
    ],
)
@pytest.mark.parametrize("lost", [True, False])
def test_session_db_mismatch_outranks_a_failed_aggregation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    name: str,
    lost: bool,
) -> None:
    """On one rank with 2 sessions, a row lost from session 1's database fails
    the run with `verify_mismatch` even when rank 0's hazard aggregation raises,
    whose words follow it, and the aggregation alone fails the run with
    `scenario_error` and its own words."""
    planted = f"planted {name}"

    def broken(*args: Any) -> Any:
        raise RuntimeError(planted)

    monkeypatch.setattr(owner, name, broken)
    if lost:
        real = swarm_sqlite.SqliteScenario.verify

        def verify(
            self: swarm_sqlite.SqliteScenario,
            ctx: RunContext,
            params: swarm_sqlite.SqliteParams,
        ) -> Json:
            _delete_row(ctx.workdir / "db" / "r00000-s001.sqlite")
            return real(self, ctx, params)

        monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    params = {**SESSIONS, "sessions_per_rank": 2}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    db = f"{tmp_path}/prism-{record['run_id']}/db"
    kind, message = "scenario_error", planted
    if lost:
        kind = "verify_mismatch"
        message = (
            f"{db}/r00000-s001.sqlite misses row (1, 3); rank 0 also failed, scenario_error:"
            f" {planted}"
        )
    assert (codes, record["error"]) == (
        [4],
        {"kind": kind, "message": message, "rank": 0, "capability": None},
    )


def test_one_rank_sessions_record_hazards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run that the test above fails passes with nothing planted, and rank 0
    records the lock waits of both sessions."""
    params = {**SESSIONS, "sessions_per_rank": 2}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    hazards = record["phases"][0]["hazards"]
    assert (codes, record["status"], hazards["lock_wait"]["acquisitions"]) == (
        [0],
        "ok",
        8,
    )


def _raw(root: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Return the raw docs of the run by file name, such as `r0-txn.json`."""
    side = root / "out" / f"{record['run_id']}-swarm"
    return {p.name: json.loads(p.read_text()) for p in sorted(side.glob("*.json"))}


def _wal(commits: int) -> int:
    """Return the size of a write-ahead log after `commits` commits that each
    append the counter's page and the rows' page, each a 24-byte frame header and
    a 4,096-byte page, after the log's 32-byte header."""
    return 32 + commits * 2 * (24 + 4096)


def _stamps(
    monkeypatch: pytest.MonkeyPatch, stamps: dict[str, list[tuple[int, int]]]
) -> None:
    """Have rank 0's verify first read the counter and the rows of each writer of
    every node database into `stamps`."""
    real = swarm_sqlite.SqliteScenario.verify

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        if ctx.rank.rank == 0:
            for path in sorted((ctx.workdir / "db").glob("n*.sqlite")):
                with closing(sqlite3.connect(path)) as conn:
                    query = "SELECT rank, COUNT(*) FROM rows GROUP BY rank"
                    counter = conn.execute("SELECT n FROM counter").fetchall()
                    stamps[path.name] = counter + conn.execute(query).fetchall()
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)


def test_host_ranks_share_their_node_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two ranks of one node each commit their 4 transactions to `n000.sqlite` in
    the rank process, and rank 0, the node's lowest, keeps the log's size."""
    stamps: dict[str, list[tuple[int, int]]] = {}
    _stamps(monkeypatch, stamps)
    codes, record = run_ranks("swarm.sqlite", tmp_path, HOST, 2, monkeypatch)
    assert (codes, record["phases"][0]["ops"]) == ([0, 0], 8), record["error"]
    assert stamps == {"n000.sqlite": [(8,), (0, 4), (1, 4)]}
    assert _raw(tmp_path, record) == {
        "r0-txn.json": {"retries": 0},
        "r0-verify.json": {"wal_bytes": _wal(8)},
        "r1-txn.json": {"retries": 0},
    }


class _Timed:
    """A connection that moves `clock` by each statement's cost once it ran it:
    3,000 ns for `BEGIN IMMEDIATE`, 5,000 for `COMMIT`, and 1,000 for any other."""

    def __init__(self, conn: sqlite3.Connection, clock: FakeClock) -> None:
        self._conn = conn
        self._clock = clock

    @property
    def in_transaction(self) -> bool:
        return self._conn.in_transaction

    def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
        cursor = self._conn.execute(sql, *args)
        self._clock.advance({"BEGIN IMMEDIATE": 3000, "COMMIT": 5000}.get(sql, 1000))
        return cursor


def test_commit_reads_the_clock_once_it_holds_the_lock(tmp_path: Path) -> None:
    """A commit reads the clock when `BEGIN IMMEDIATE` returns, 3,000 ns in, and
    the update, the insert, and the commit take the other 7,000 ns."""
    clock = FakeClock()
    path = tmp_path / "db.sqlite"
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.executescript(swarm_sqlite._SCHEMA)
        watch = StallWatch(str(path), 10**9, clock)
        took = COMMIT(_Timed(conn, clock), 0, 0, b"x" * 16, watch, clock)  # type: ignore[arg-type]
    assert (took, clock.now_ns()) == (3000, 10000)


class _LockedOnce:
    """A connection whose first `BEGIN IMMEDIATE` SQLite answers with `database
    is locked`."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._locked = True

    @property
    def in_transaction(self) -> bool:
        return self._conn.in_transaction

    def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
        if sql == "BEGIN IMMEDIATE" and self._locked:
            self._locked = False
            raise sqlite3.OperationalError("database is locked")
        return self._conn.execute(sql, *args)


@pytest.mark.parametrize(
    ("locked", "retries", "wait_max", "witness", "window"),
    [
        pytest.param(
            None, 0, 1, "1 ns for the lock of n000.sqlite, 1 ns", 12, id="free"
        ),
        pytest.param(
            1, 1, 2, "2 ns for the lock of n000.sqlite, 4 ns", 13, id="locked"
        ),
    ],
)
def test_host_records_hazards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    locked: int | None,
    retries: int,
    wait_max: int,
    witness: str,
    window: int,
) -> None:
    """Each reading of the clock moves it 1 ns, and only the reading after `BEGIN
    IMMEDIATE` falls inside a commit's span, so each commit waits 1 ns for the
    write lock and holds it 1 ns, and the 4 commits span 12 ns from the phase
    start. Commit 1, which SQLite answers once with `database is locked`,
    restarts and reads the clock once more, so it waits 2 ns."""

    def commit(
        conn: sqlite3.Connection,
        w: int,
        i: int,
        body: bytes,
        watch: Any,
        clock: Any,
    ) -> int | None:
        locks = _LockedOnce(conn) if i == locked else conn
        return COMMIT(locks, w, i, body, watch, clock)  # type: ignore[arg-type]

    monkeypatch.setattr(swarm_sqlite, "_commit", commit)
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, HOST, 1, monkeypatch, own_clock=TickingClock
    )
    assert codes == [0], record["error"]
    hazards = record["phases"][0]["hazards"]
    assert {k: hazards[k] for k in ("lock_wait", "sqlite")} == {
        "lock_wait": {
            "lock": "SQLite write lock of n000.sqlite",
            "contenders": 1,
            "acquisitions": 4,
            "wait_p50_ns": 1,
            "wait_p99_ns": None,
            "wait_p999_ns": None,
            "wait_max_ns": wait_max,
            "waits_over_1s": 0,
            "waits_over_10s": 0,
            "hold_p50_ns": 1,
            "hold_p99_ns": None,
            "hold_max_ns": 1,
            "wait_share": (4 + retries) / (8 + retries),
            "jain_fairness": None,
            "starved": 0,
            "witness": f"rank 0 waited {witness} into the phase; it took the lock "
            f"4 times in a {window} ns window",
        },
        "sqlite": {
            "writers": 1,
            "busy_retries": retries,
            "readers": 0,
            "reads": 0,
            "reader_busy_retries": 0,
            "read_p50_ns": None,
            "read_p99_ns": None,
            "read_max_ns": None,
            "wal_bytes_max": _wal(4),
        },
    }


@pytest.mark.parametrize(
    ("params", "span", "blocks"),
    [
        pytest.param({}, 1, None, id="private"),
        pytest.param(
            {"share": "file", "journal": "delete", "placement": "same_node"},
            1,
            None,
            id="file",
        ),
        pytest.param(HOST, 2, ["lock_wait", "sqlite"], id="host"),
    ],
)
def test_only_hazard_modes_read_the_lock_clock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    span: int,
    blocks: list[str] | None,
) -> None:
    """On a clock that each reading moves 1 ns, a commit of one session per rank
    under `share=private` or `share=file` reads the clock only at the ends of its
    span, so it lasts 1 ns and the phase records no hazards. Under `share=host` a
    commit also reads the clock when `BEGIN IMMEDIATE` returns, so it lasts 2 ns,
    and the phase records `lock_wait` and `sqlite`."""
    params = {**params, "txns_per_rank": 4, "duration_s": None}
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, params, 1, monkeypatch, own_clock=TickingClock
    )
    assert codes == [0], record["error"]
    [phase] = record["phases"]
    hazards = phase["hazards"]
    recorded = None if hazards is None else [k for k, v in hazards.items() if v]
    assert (codes, phase["latency"]["max_ns"], recorded) == ([0], span, blocks)


@pytest.mark.integration
def test_host_hazards_pool_the_readers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader of rank 0 reads 50 times in bucket 611 and that of rank 1 60
    times, 5 in bucket 611, 44 in bucket 650, and 11 in bucket 700, so of the 110
    reads the 55th is the last in bucket 611 and the 109th is in bucket 700, and
    the longest is rank 1's. It runs rank processes, so it is an integration test."""

    def read_all(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        check: Check,
        params: swarm_sqlite.SqliteParams,
    ) -> dict[str, Any]:
        if ctx.rank.rank == 0:
            return {
                "reads": 50,
                "busy": 0,
                "read_ns": {611: 50},
                "read_max_ns": 9_300_000,
            }
        return {
            "reads": 60,
            "busy": 1,
            "read_ns": {611: 5, 650: 44, 700: 11},
            "read_max_ns": 63_000_000,
        }

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "_read_all", read_all)
    params = {**HOST, "readers_per_rank": 1}
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    assert codes == [0, 0], record["error"]
    assert (bucket_bounds(611)[1], bucket_bounds(700)[1]) == (9_437_183, 63_963_135)
    assert record["phases"][0]["hazards"]["sqlite"] == {
        "writers": 2,
        "busy_retries": 0,
        "readers": 2,
        "reads": 110,
        "reader_busy_retries": 1,
        "read_p50_ns": 9_437_183,
        "read_p99_ns": 63_963_135,
        "read_max_ns": 63_000_000,
        "wal_bytes_max": _wal(8),
    }


def test_host_without_log_records_no_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one session of the node gives up a lock wait at its last transaction
    and closes the last connection to the database, so SQLite removes the log,
    and the given-up wait, not the log's failed stat, fails the run. The rank
    raises it from its verify, so no judge runs and the phase keeps no
    hazards."""

    def commit(
        conn: sqlite3.Connection,
        w: int,
        i: int,
        body: bytes,
        watch: Any,
        clock: Any,
    ) -> int | None:
        if i == 3:
            raise swarm_sqlite._LockStalled
        return COMMIT(conn, w, i, body, watch, clock)

    monkeypatch.setattr(swarm_sqlite, "_commit", commit)
    codes, record = run_ranks("swarm.sqlite", tmp_path, HOST, 1, monkeypatch)
    gave_up = (
        "lock waits given up: 1, first rank 0 txn 3 on n000.sqlite, which stayed "
        "locked for 0 s and did not change in 90 s, after 0 retries"
    )
    assert (
        codes,
        record["error"]["kind"],
        record["error"]["message"],
        record["phases"][0]["hazards"],
    ) == ([4], "scenario_error", gave_up, None)


def test_host_failed_commit_takes_no_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Commit 2 of 4 meets a damaged image after commit 1 took the lock, which is
    wrong data the commit found, so the session commits no more, and the phase
    records the 2 commits that took the lock, each waiting 1 ns on a clock that
    each reading moves 1 ns, before the damaged image fails the run."""

    def commit(
        conn: sqlite3.Connection,
        w: int,
        i: int,
        body: bytes,
        watch: Any,
        clock: Any,
    ) -> int | None:
        if i == 2:
            raise sqlite3.DatabaseError("database disk image is malformed")
        return COMMIT(conn, w, i, body, watch, clock)

    monkeypatch.setattr(swarm_sqlite, "_commit", commit)
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, HOST, 1, monkeypatch, own_clock=TickingClock
    )
    waits = record["phases"][0]["hazards"]["lock_wait"]
    assert (codes, record["error"]["kind"]) == ([4], "verify_mismatch")
    assert (waits["acquisitions"], waits["wait_max_ns"]) == (2, 1)


@pytest.mark.parametrize("code", ["EIO", "ESTALE", "ENOENT"])
def test_host_unreadable_log_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str
) -> None:
    """The node's lowest rank cannot stat the log of its open database, as on a
    soft NFS mount that returns EIO, a server that returns ESTALE, or a lookup
    that returns ENOENT for a file that exists. Both ranks still meet the
    collectives of verify, so the hazards hold no size, and then rank 0 fails
    the run with `scenario_error` naming the stat, keeping no verify raw doc."""
    real = os.stat

    def stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if str(path).endswith("-wal"):
            n = getattr(errno, code)
            raise OSError(n, os.strerror(n), path)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)
    codes, record = run_ranks("swarm.sqlite", tmp_path, HOST, 2, monkeypatch)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": "write-ahead log size unread: stat of "
            f"{workdir}/db/n000.sqlite-wal raised {code}",
            "rank": 0,
            "capability": None,
        },
    )
    assert record["phases"][0]["hazards"]["sqlite"]["wal_bytes_max"] is None
    assert sorted(_raw(tmp_path, record)) == ["r0-txn.json", "r1-txn.json"]


@pytest.mark.parametrize(
    ("sessions", "writer", "who", "ops", "ranks"),
    [
        pytest.param(1, 1, "rank 1", 6, run_thread_ranks, id="ranks"),
        # Both sessions of rank 1 commit to n000.sqlite, so the message names
        # the writer.
        pytest.param(
            2,
            3,
            "writer 3",
            14,
            run_process_ranks,
            id="sessions",
            marks=pytest.mark.integration,
        ),
    ],
)
def test_host_given_up_wait_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sessions: int,
    writer: int,
    who: str,
    ops: int,
    ranks: Callable[[int, Callable[[int, str], int]], dict[int, int]],
) -> None:
    """Writer `writer` of rank 1 gives up its wait on the node's lock at its
    transaction 2, so the node's database passes with its 2 commits, and the
    given-up wait then fails the run, with no `wal_bytes` kept. The `sessions`
    case forks its sessions, so its ranks run as processes. The `ranks` case forks
    none, and its ranks run as threads: as processes, rank 0's cache preparation
    opens and closes the database file before the phase, which drops the lock
    that rank 0's connection holds on it (fcntl(2)), so rank 1's early close can
    delete the write-ahead log under rank 0's connection (inferred from SQLite's
    wal.c). The `sessions` case runs rank processes, so it is an integration
    test."""

    def commit(
        conn: sqlite3.Connection, w: int, i: int, body: bytes, watch: Any, clock: Any
    ) -> None:
        if (w, i) == (writer, 2):
            raise swarm_sqlite._LockStalled
        COMMIT(conn, w, i, body, watch, clock)

    monkeypatch.setattr(swarm_sqlite, "_commit", commit)
    params = {**HOST, "sessions_per_rank": sessions}
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, params, 2, monkeypatch, ranks=ranks
    )
    assert (codes, record["phases"][0]["ops"], record["error"]) == (
        [4, 4],
        ops,
        {
            "kind": "scenario_error",
            "message": f"lock waits given up: 1, first {who} txn 2 on n000.sqlite, "
            "which stayed locked for 0 s and did not change in 90 s, after 0 "
            "retries",
            "rank": 1,
            "capability": None,
        },
    )
    assert "r0-verify.json" not in _raw(tmp_path, record)


def test_host_database_starts_in_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The node's lowest rank switches the new database to the write-ahead log in
    setup, so each session finds it there, and no two sessions switch it at once,
    which SQLite can fail at once with `database is locked`."""
    modes: list[str] = []
    real = swarm_sqlite.SqliteScenario._open_session

    def open_session(
        self: swarm_sqlite.SqliteScenario,
        check: Check,
        params: swarm_sqlite.SqliteParams,
        writer: int,
        path: Path,
        who: str = "",
    ) -> None:
        with closing(sqlite3.connect(path)) as conn:
            modes.append(conn.execute("PRAGMA journal_mode").fetchone()[0])
        real(self, check, params, writer, path, who)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "_open_session", open_session)
    codes, record = run_ranks("swarm.sqlite", tmp_path, HOST, 2, monkeypatch)
    assert (codes, modes) == ([0, 0], ["wal", "wal"]), record["error"]


class _RefusedLock(sqlite3.Connection):
    """A connection whose statements fail with the `OperationalError` text in
    `TEXT`, as on a mount that refuses SQLite's `fcntl` locks."""

    TEXT = ""

    def execute(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        raise sqlite3.OperationalError(self.TEXT)

    def executescript(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        raise sqlite3.OperationalError(self.TEXT)


LOCK_HINT = (
    "<w>/db/n000.sqlite: SQLite raised {} while it set up the database; a"
    " write-ahead-log database needs fcntl locks, which some mounts refuse, such"
    " as Lustre without the flock or localflock mount option"
)


@pytest.mark.parametrize(
    ("share", "text", "message"),
    [
        pytest.param(
            "host",
            "locking protocol",
            LOCK_HINT.format("locking protocol"),
            id="host_locking_protocol",
        ),
        pytest.param(
            "host",
            "disk I/O error",
            LOCK_HINT.format("disk I/O error"),
            id="host_io_error",
        ),
        pytest.param(
            "host",
            "unable to open database file",
            "unable to open database file",
            id="host_open_error",
        ),
        pytest.param("private", "disk I/O error", "disk I/O error", id="private"),
    ],
)
def test_setup_names_a_refused_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    share: str,
    text: str,
    message: str,
) -> None:
    """Under `share=host` a lock or IO error of the setup that creates the node's
    database fails the run naming the database and the fcntl locks it likely
    needs, and any other error, or one under another share, fails it as SQLite says."""
    real = sqlite3.connect
    monkeypatch.setattr(_RefusedLock, "TEXT", text)
    monkeypatch.setattr(
        sqlite3, "connect", lambda *a, **k: real(*a, factory=_RefusedLock, **k)
    )
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**HOST, "share": share}, 1, monkeypatch
    )
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "scenario_error",
            "message": message.replace("<w>", workdir),
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.integration
def test_host_sessions_and_readers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two ranks of 2 sessions and 1 reader each: the 4 writers commit to the
    node's database, which verify checks against all 16 transactions, and each
    rank's reader reads until its sessions are done.
    It runs rank processes, so it is an integration test."""
    params = {**HOST, "sessions_per_rank": 2, "readers_per_rank": 1}
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    assert (codes, record["phases"][0]["ops"]) == ([0, 0], 16), record["error"]
    raw = _raw(tmp_path, record)
    assert sorted(raw) == ["r0-txn.json", "r0-verify.json", "r1-txn.json"]
    assert raw["r0-verify.json"] == {"wal_bytes": _wal(16)}
    for doc in (raw["r0-txn.json"], raw["r1-txn.json"]):
        counts = doc["read_ns"]["counts"].values()
        assert (doc["retries"], doc["readers"], doc["reader_busy_retries"]) == (0, 1, 0)
        assert doc["reads"] == sum(counts) >= 1
        assert doc["read_max_ns"] > 0


def _commits_after_reads(
    monkeypatch: pytest.MonkeyPatch, reads: int, readers: int = 1
) -> None:
    """Hold each session's first commit until each of the rank's `readers` has
    started its `reads`th read, so the sessions stay open for those reads
    whatever the host's schedule. Readers and sessions are forked processes, so
    each counts its own reads and commits, and a `SharedCount` holds the readers
    that reached `reads`."""
    read, commit, reached = swarm_sqlite._read, swarm_sqlite._commit, SharedCount()
    started, first = [0], [True]

    def counted(conn: sqlite3.Connection) -> _Read:
        started[0] += 1
        if started[0] == reads:
            reached.add()
        return read(conn)

    def held(conn: sqlite3.Connection, *args: Any) -> int | None:
        if first[0]:
            first[0] = False
            reached.wait(readers)
        return commit(conn, *args)

    monkeypatch.setattr(swarm_sqlite, "_read", counted)
    monkeypatch.setattr(swarm_sqlite, "_commit", held)


def test_reader_pauses_in_slices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader that pauses 7 ms after each read sleeps 5 ms, looks at its rank's
    session, and sleeps the 2 ms left, while the session waits for its third
    read to commit."""
    log = tmp_path / "sleeps"

    def sleep(ns: int) -> None:
        with open(log, "a") as f:
            f.write(f"{ns}\n")
        precise_sleep(ns)

    _commits_after_reads(monkeypatch, 3)
    params = {**HOST, "readers_per_rank": 1, "read_interval_ms": 7}
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, params, 1, monkeypatch, sleep=sleep
    )
    assert codes == [0], record["error"]
    sleeps = [int(ns) for ns in log.read_text().split()]
    assert sleeps[:4] == [5_000_000, 2_000_000, 5_000_000, 2_000_000]


def _pauses_until_sessions_end(
    monkeypatch: pytest.MonkeyPatch, sessions: int, reads: int = 1
) -> dict[str, Any]:
    """Return the `clock` and `sleep` for `run_ranks` that put a `swarm.sqlite`
    run on one `SharedClock`, where each sleep moves the clock as far as the
    sleep, and each sleep of a reader after its `reads`th read first waits until
    the rank's `sessions` have ended their work, so a reader that sleeps on after
    its sessions ended shows each sleep on the clock, and a host stall shows
    nowhere."""
    work, read = swarm_sqlite.SqliteScenario._work, swarm_sqlite._read
    clock, ended, done = SharedClock(), SharedCount(), [0]

    def worked(self: swarm_sqlite.SqliteScenario, *args: Any) -> None:
        try:
            work(self, *args)
        finally:
            if not self._reader:
                ended.add()

    def counted(conn: sqlite3.Connection) -> _Read:
        got = read(conn)
        done[0] += 1
        return got

    def sleep(ns: int) -> None:
        if done[0] >= reads:
            ended.wait(sessions)
        clock.advance(ns)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "_work", worked)
    monkeypatch.setattr(swarm_sqlite, "_read", counted)
    return {"clock": clock, "sleep": sleep}


def test_reader_ends_with_its_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader that pauses 3 s after each read looks at its rank's session
    every 5 ms of the pause, so it ends with the session, and the phase lasts one
    5 ms slice past the session's end, where a reader that slept out its pause
    would hold the phase open for 3 s. Each slice of the reader waits for the
    session's end on one clock, so no host stall lengthens the phase."""
    timing = _pauses_until_sessions_end(monkeypatch, 1)
    params = {**HOST, "readers_per_rank": 1, "read_interval_ms": 3000}
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, params, 1, monkeypatch, **timing
    )
    assert codes == [0], record["error"]
    assert record["phases"][0]["wall_ns"] < 10**9


def test_reader_pauses_after_every_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One reader that pauses 7 ms after each read, beside a session that holds
    its first commit until the reader starts its 21st read, reads 21 times, each
    read starting at least 7 ms and less than 8 ms after the one before on a clock
    that moves only by the run's sleeps and 1 ns a reading, so a reader that skips
    any one of its 20 pauses fails."""
    log = tmp_path / "reads"
    timing = _pauses_until_sessions_end(monkeypatch, 1, reads=21)
    _commits_after_reads(monkeypatch, 21)
    clock, read = timing["clock"], swarm_sqlite._read

    def logged(conn: sqlite3.Connection) -> _Read:
        start = clock.now_ns()
        got = read(conn)
        with open(log, "a") as f:
            f.write(f"{start}\n")
        return got

    monkeypatch.setattr(swarm_sqlite, "_read", logged)
    params = {**HOST, "readers_per_rank": 1, "read_interval_ms": 7}
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, params, 1, monkeypatch, **timing
    )
    assert codes == [0], record["error"]
    starts = [int(ns) for ns in log.read_text().split()]
    assert [(b - a) // 10**6 for a, b in pairwise(starts)] == [7] * 20


def _nfs(path: str) -> TargetInfo:
    return posix.target_info(path).model_copy(update={"fs_type": "nfs"})


def _lose_row(path: Path) -> None:
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("DELETE FROM rows WHERE rank = 3 AND i = 1")


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        pytest.param(_lose_row, "<w>/db/n001.sqlite misses row (3, 1)", id="lost_row"),
        pytest.param(
            _overwrite_header,
            "<w>/db/n001.sqlite file is not a database",
            id="unreadable",
        ),
    ],
)
def test_host_nodes_check_their_own_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: Callable[[Path], None],
    message: str,
) -> None:
    """Four ranks on 2 nodes: rank 2, the lowest of node 1, checks `n001.sqlite`
    against writers 2 and 3 only, so a row of writer 3 that it loses, or a header
    it cannot read, fails the run with rank 2's error while node 0 passes. The
    record keeps the hazards, which rank 0 recorded before any check, with the
    larger of the two node logs."""
    real = swarm_sqlite.SqliteScenario.verify
    logs = {"n000.sqlite": 0, "n001.sqlite": 4120}
    monkeypatch.setattr(swarm_sqlite, "_wal_bytes", lambda path: logs[path.name])

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        if ctx.rank.rank == 2:
            damage(ctx.workdir / "db" / "n001.sqlite")
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, HOST, 4, monkeypatch, nodes=2, probe=_nfs
    )
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    assert (codes, record["error"]) == (
        [4, 4, 4, 4],
        {
            "kind": "verify_mismatch",
            "message": message.replace("<w>", workdir),
            "rank": 2,
            "capability": None,
        },
    )
    hazards = record["phases"][0]["hazards"]
    sqlite = hazards["sqlite"]
    assert (
        hazards["lock_wait"]["lock"],
        sqlite["writers"],
        sqlite["wal_bytes_max"],
    ) == (
        "SQLite write locks of 2 node databases",
        4,
        4120,
    )


@pytest.mark.parametrize(
    ("last", "counter", "row", "counter_fault", "row_fault"),
    [
        pytest.param(7, 7, None, None, None, id="same_counter"),
        pytest.param(
            7,
            6,
            None,
            "db/n000.sqlite counter went from 7 to 6 for one reader",
            None,
            id="counter_back",
        ),
        pytest.param(
            7,
            None,
            None,
            "db/n000.sqlite holds no counter for one reader",
            None,
            id="no_counter",
        ),
        pytest.param(
            -1, 1, (1, 0, swarm_sqlite._body(0, 1, 0, 16)), None, None, id="seeded_body"
        ),
        pytest.param(
            -1,
            1,
            (1, 0, b"x" * 16),
            None,
            "db/n000.sqlite holds row (1, 0) with a wrong body",
            id="wrong_body",
        ),
        pytest.param(
            7,
            6,
            (1, 0, b"x" * 16),
            "db/n000.sqlite counter went from 7 to 6 for one reader",
            "db/n000.sqlite holds row (1, 0) with a wrong body",
            id="counter_back_and_wrong_body",
        ),
    ],
)
def test_read_fault(
    last: int,
    counter: int | None,
    row: tuple[int, int, bytes] | None,
    counter_fault: str | None,
    row_fault: str | None,
) -> None:
    assert (
        swarm_sqlite._read_counter_fault("db/n000.sqlite", Floor(last), counter),
        swarm_sqlite._read_row_fault("db/n000.sqlite", row, 0, 16),
    ) == (counter_fault, row_fault)


def test_read_counter_fault_keeps_the_highest_counter() -> None:
    """Each counter below the highest one the reader saw is wrong data."""
    floor = Floor(-1)
    assert [
        swarm_sqlite._read_counter_fault("db/n000.sqlite", floor, counter)
        for counter in (7, 6, 6)
    ] == [
        None,
        "db/n000.sqlite counter went from 7 to 6 for one reader",
        "db/n000.sqlite counter went from 7 to 6 for one reader",
    ]


def _first_read(
    answer: Callable[[sqlite3.Connection], _Read],
) -> Callable[[sqlite3.Connection], _Read]:
    """Return a `_read` whose first call in each reader process gives
    `answer(conn)` and whose later calls read the database."""
    pending = [answer]

    def read(conn: sqlite3.Connection) -> _Read:
        return pending.pop()(conn) if pending else READ(conn)

    return read


def _fails_in_read(error: str) -> Callable[[sqlite3.Connection], _Read]:
    """Return an `answer` that opens a read transaction and then raises
    `OperationalError(error)`, as a read whose `SELECT` failed."""

    def answer(conn: sqlite3.Connection) -> _Read:
        conn.execute("BEGIN")
        raise sqlite3.OperationalError(error)

    return answer


def test_reader_counts_locked_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read that SQLite answers with `database is locked` rolls back, starts
    over, and counts in `reader_busy_retries`, not in `reads`, and the rank's doc
    sums its 2 readers. The session commits once each reader has started its
    read after the locked one."""
    monkeypatch.setattr(
        swarm_sqlite, "_read", _first_read(_fails_in_read("database is locked"))
    )
    _commits_after_reads(monkeypatch, 2, readers=2)
    params = {**HOST, "readers_per_rank": 2}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    doc = _raw(tmp_path, record)["r0-txn.json"]
    assert (codes, doc["readers"], doc["reader_busy_retries"]) == ([0], 2, 2), record[
        "error"
    ]
    counts = {int(b): n for b, n in doc["read_ns"]["counts"].items()}
    assert doc["reads"] == sum(counts.values()) >= 2
    low, high = bucket_bounds(max(counts))
    assert low <= doc["read_max_ns"] <= high


def test_reader_stops_on_a_locked_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader whose reads SQLite answers with `database is locked` for
    `HANG_S` stops at the first locked read after its rank's session is done, so
    it reads nothing, where one that went on would read once `HANG_S` is up."""
    stamps: list[float] = []

    def read(conn: sqlite3.Connection) -> _Read:
        stamps.append(time.monotonic())
        if stamps[-1] - stamps[0] < HANG_S:
            time.sleep(0.001)
            raise sqlite3.OperationalError("database is locked")
        return READ(conn)

    monkeypatch.setattr(swarm_sqlite, "_read", read)
    params = {**HOST, "readers_per_rank": 1}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    doc = _raw(tmp_path, record)["r0-txn.json"]
    assert (codes, doc["reads"]) == ([0], 0), record["error"]
    assert doc["reader_busy_retries"] >= 1


def _dies(conn: sqlite3.Connection) -> _Read:
    os._exit(3)


def _no_counter(conn: sqlite3.Connection) -> _Read:
    """Read through an empty temporary `counter` table, which hides the database's
    own from this connection only, so the sessions and verify see it whole."""
    conn.execute("CREATE TEMP TABLE counter (id INTEGER, n INTEGER)")
    try:
        return READ(conn)
    finally:
        conn.execute("DROP TABLE temp.counter")


@pytest.mark.parametrize(
    ("answer", "reads", "kind", "message"),
    [
        pytest.param(
            lambda conn: (0, (0, 0, b"x" * 16)),
            1,
            "verify_mismatch",
            r"<w>/db/n000\.sqlite holds row \(0, 0\) with a wrong body",
            id="wrong_body",
        ),
        pytest.param(
            lambda conn: (1000, None),
            2,
            "verify_mismatch",
            r"<w>/db/n000\.sqlite counter went from 1000 to [0-4] for one reader",
            id="counter_back",
        ),
        pytest.param(
            _no_counter,
            1,
            "verify_mismatch",
            r"<w>/db/n000\.sqlite holds no counter for one reader",
            id="no_counter",
        ),
        pytest.param(
            _fails_in_read("disk I/O error"),
            1,
            "scenario_error",
            r"reader 0 of rank 0: <w>/db/n000\.sqlite read 0 failed: disk I/O error",
            id="read_error",
        ),
        pytest.param(
            _dies,
            1,
            "rank_lost",
            r"reader 0 of rank 0 \(pid \d+\) died with exit 3 in phase txn",
            id="reader_dies",
        ),
    ],
)
def test_reader_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: Callable[[sqlite3.Connection], _Read],
    reads: int,
    kind: str,
    message: str,
) -> None:
    """The reader's first read gives `answer`, and its later ones read the
    database, which the session commits to only once the reader has started
    `reads` reads."""
    monkeypatch.setattr(swarm_sqlite, "_read", _first_read(answer))
    _commits_after_reads(monkeypatch, reads)
    params = {**HOST, "readers_per_rank": 1}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    workdir = re.escape(f"{tmp_path}/prism-{record['run_id']}")
    assert (codes, record["error"]["kind"]) == ([4], kind)
    assert re.fullmatch(message.replace("<w>", workdir), record["error"]["message"])


def test_host_db_read_error_keeps_a_readers_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=host` verify cannot read the node's database and the rank's
    reader read a row with a wrong body, so the run fails with the reader's
    `verify_mismatch`, followed by the read error."""
    monkeypatch.setattr(
        swarm_sqlite, "_read", _first_read(lambda conn: (0, (0, 0, b"x" * 16)))
    )
    _commits_after_reads(monkeypatch, 1)
    monkeypatch.setattr(swarm_sqlite, "_read_db", _unread("n000.sqlite"))
    params = {**HOST, "readers_per_rank": 1}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    db = f"{tmp_path}/prism-{record['run_id']}/db/n000.sqlite"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        (
            f"{db} holds row (0, 0) with a wrong body; rank 0 also failed, scenario_error: "
            f"{db} read failed: disk I/O error"
        ),
    )


def test_host_census_bug_keeps_a_readers_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=host` the rank's reader read a row with a wrong body, and the
    census of the node's database raises an error that is no SQLite error, so
    the run fails with the reader's `verify_mismatch`, followed by that error."""
    monkeypatch.setattr(
        swarm_sqlite, "_read", _first_read(lambda conn: (0, (0, 0, b"x" * 16)))
    )
    _commits_after_reads(monkeypatch, 1)
    monkeypatch.setattr(swarm_sqlite, "_census", _census_bug("n000.sqlite"))
    params = {**HOST, "readers_per_rank": 1}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    db = f"{tmp_path}/prism-{record['run_id']}/db/n000.sqlite"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        (
            f"{db} holds row (0, 0) with a wrong body; rank 0 also failed, "
            "scenario_error: planted census bug"
        ),
    )


def test_a_reader_judges_a_non_integer_counter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=host` a reader that reads a counter of 0.5 or above 0.5 by
    whole steps names it as no integer as it reads it, before the node database's
    check, which names the final 4.5."""
    monkeypatch.setattr(swarm_sqlite, "_SCHEMA", _HALF)
    _commits_after_reads(monkeypatch, 1)
    params = {**HOST, "readers_per_rank": 1}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    db = re.escape(f"{tmp_path}/prism-{record['run_id']}/db/n000.sqlite")
    assert (codes, record["error"]["kind"]) == ([4], "verify_mismatch")
    assert re.fullmatch(
        rf"{db} holds counter [0-4]\.5, not an integer, for one reader; rank 0 also "
        rf"failed, verify_mismatch: {db} holds counter 4\.5, not an integer",
        record["error"]["message"],
    ), record["error"]


def test_readers_wrong_row_survives_a_failed_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The forked reader reads a row with a wrong body, which it records in phase
    `txn` and sends to its rank, so the run still fails with `verify_mismatch`
    when the phase then fails and no verify runs."""
    monkeypatch.setattr(
        swarm_sqlite, "_read", _first_read(lambda conn: (0, (0, 0, b"x" * 16)))
    )
    _commits_after_reads(monkeypatch, 1)
    fail_after_phase(monkeypatch, swarm_sqlite.SqliteScenario, "txn")
    params = {**HOST, "readers_per_rank": 1}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    db = f"{tmp_path}/prism-{record['run_id']}/db/n000.sqlite"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        f"{db} holds row (0, 0) with a wrong body{AFTER_PHASE}",
    )


def test_a_readers_fault_outlives_its_later_read_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader's first read gives a row with a wrong body and its second raises
    `disk I/O error`, so the run fails with `verify_mismatch` naming the row,
    followed by the read error."""
    answers: list[Callable[[sqlite3.Connection], _Read]] = [
        _fails_in_read("disk I/O error"),
        lambda conn: (0, (0, 0, b"x" * 16)),
    ]

    def read(conn: sqlite3.Connection) -> _Read:
        return answers.pop()(conn) if answers else READ(conn)

    monkeypatch.setattr(swarm_sqlite, "_read", read)
    _commits_after_reads(monkeypatch, 2)
    params = {**HOST, "readers_per_rank": 1}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    db = f"{tmp_path}/prism-{record['run_id']}/db/n000.sqlite"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        (
            f"{db} holds row (0, 0) with a wrong body; rank 0 also failed, "
            f"scenario_error: reader 0 of rank 0: {db} read 1 failed: disk I/O error"
        ),
    )


@pytest.mark.parametrize("wrong_body", [True, False], ids=["wrong_body", "healthy_row"])
def test_a_reader_names_the_wrong_body_and_later_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong_body: bool
) -> None:
    """A malformed image has its own words and counts as one reader read."""
    contexts = _verify_contexts(monkeypatch)
    calls = 0
    params = {**HOST, "readers_per_rank": 1, "txns_per_rank": 2}
    body = b"x" * 16 if wrong_body else swarm_sqlite._body(0, 0, 0, 16)

    def read(conn: sqlite3.Connection) -> _Read:
        nonlocal calls
        calls += 1
        if calls == 1:
            return 1, (0, 0, body)
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr(swarm_sqlite, "_read", read)
    _commits_after_reads(monkeypatch, 2)
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/db/n000.sqlite"
    damaged = f"{path} read 1: database disk image is malformed"
    found = [["read", None, "", 2, ""]]
    message = damaged
    if wrong_body:
        wrong = f"{path} holds row (0, 0) with a wrong body"
        message = f"{wrong}; rank 0 also failed, verify_mismatch: {damaged}"
        found.append(["wrong", None, "rows", 1, wrong])
    found.append(["wrong", None, "image", 1, damaged])
    error = record["error"]
    assert (
        codes,
        record["semantics"],
        error["kind"],
        error["message"],
        _named_findings(contexts[0], "txn"),
    ) == ([4], [], "verify_mismatch", message, found)


def _malformed() -> None:
    raise sqlite3.DatabaseError("database disk image is malformed")


@pytest.mark.parametrize("counter", [6, 7], ids=["counter_back", "healthy_counter"])
def test_a_reader_names_the_counter_and_wrong_body_of_one_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, counter: int
) -> None:
    """A reader's first read gives counter 7 and no row, and its second gives
    counter `counter` and row (0, 0) with a wrong body. The record names the
    counter 6, then the body, as wrong data of phase `txn`. The counter 7 leaves
    the body alone."""
    contexts = _verify_contexts(monkeypatch)
    work = swarm_sqlite.SqliteScenario._work
    finished = SharedCount()
    answers: list[_Read] = [(counter, (0, 0, b"x" * 16)), (7, None)]

    def worked(self: swarm_sqlite.SqliteScenario, *args: Any) -> None:
        work(self, *args)
        if not self._reader:
            finished.add()

    def read(conn: sqlite3.Connection) -> _Read:
        got = answers.pop()
        if not answers:
            finished.wait(1)
        return got

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "_work", worked)
    monkeypatch.setattr(swarm_sqlite, "_read", read)
    _commits_after_reads(monkeypatch, 2)
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**HOST, "readers_per_rank": 1}, 1, monkeypatch
    )
    path = f"{tmp_path}/prism-{record['run_id']}/db/n000.sqlite"
    body = f"{path} holds row (0, 0) with a wrong body"
    back = f"{path} counter went from 7 to 6 for one reader"
    found: list[list[Any]] = [["read", None, "", 2, ""]]
    message = body
    if counter == 6:
        found.append(["wrong", None, "counter", 1, back])
        message = f"{back}; rank 0 also failed, verify_mismatch: {body}"
    found.append(["wrong", None, "rows", 1, body])
    assert (
        codes,
        record["semantics"],
        record["error"],
        _named_findings(contexts[0], "txn"),
    ) == (
        [4],
        [],
        {"kind": "verify_mismatch", "message": message, "rank": 0, "capability": None},
        found,
    )


@pytest.mark.parametrize("read_case", ["wrong_body", "healthy_read", "reader_image"])
def test_a_reader_and_session_keep_distinct_txn_findings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_case: str
) -> None:
    """The session's image finding leads in worker order, and a wrong body
    has its own words. The reader's first good or wrong row waits for the
    session to finish so the count of reads does not depend on scheduling."""
    contexts = _verify_contexts(monkeypatch)
    work = swarm_sqlite.SqliteScenario._work
    finished = SharedCount()

    def worked(self: swarm_sqlite.SqliteScenario, *args: Any) -> None:
        work(self, *args)
        if not self._reader:
            finished.add()

    def first_read(conn: sqlite3.Connection) -> _Read:
        if read_case == "reader_image":
            raise sqlite3.DatabaseError("database disk image is malformed")
        got = (0, (0, 0, b"x" * 16)) if read_case == "wrong_body" else READ(conn)
        finished.wait(1)
        return got

    def commit(*_args: object) -> None:
        _malformed()

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "_work", worked)
    monkeypatch.setattr(swarm_sqlite, "_read", _first_read(first_read))
    monkeypatch.setattr(swarm_sqlite, "_commit", commit)
    _commits_after_reads(monkeypatch, 1)
    params = {**HOST, "sessions_per_rank": 1, "readers_per_rank": 1}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/db/n000.sqlite"
    damaged = f"rank 0 txn 0: commit to {path} raised database disk image is malformed"
    message = damaged
    found = [
        ["read", None, "", 2, ""],
        ["wrong", None, "image", 2 if read_case == "reader_image" else 1, damaged],
    ]
    if read_case == "wrong_body":
        wrong = f"{path} holds row (0, 0) with a wrong body"
        message = f"{damaged}; rank 0 also failed, verify_mismatch: {wrong}"
        found.append(["wrong", None, "rows", 1, wrong])
    assert (
        codes,
        record["semantics"],
        record["error"],
        _named_findings(contexts[0], "txn"),
    ) == (
        [4],
        [],
        {"kind": "verify_mismatch", "message": message, "rank": 0, "capability": None},
        found,
    )


def _io_error() -> None:
    raise sqlite3.OperationalError("disk I/O error")


@pytest.mark.parametrize(
    ("fail", "kind", "message"),
    [
        # The unsure transaction 2 of writer 1 passes the check of the node's
        # database without its row, and the run fails after it, naming the
        # writer, since both sessions commit to that database.
        pytest.param(
            _io_error,
            "scenario_error",
            r"commit faults: 1, first writer 1 txn 2: commit to \S+/db/"
            r"n000\.sqlite raised disk I/O error",
            id="commit_fault",
        ),
        pytest.param(
            _malformed,
            "verify_mismatch",
            r"writer 1 txn 2: commit to \S+/db/"
            r"n000\.sqlite raised database disk image is malformed",
            id="malformed",
        ),
        pytest.param(
            lambda: os._exit(3),
            "rank_lost",
            r"session 1 of rank 0 \(pid \d+\) died with exit 3 in phase txn",
            id="session_dies",
        ),
    ],
)
def test_readers_stop_after_a_session_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail: Callable[[], None],
    kind: str,
    message: str,
) -> None:
    """Session 1, writer 1, fails at its transaction 2 by an error or by dying,
    and the rank's reader still stops, so the run ends with the session's
    failure, and `_readers_stop` finds no reader that outlived its sessions."""

    def commit(
        conn: sqlite3.Connection,
        writer: int,
        i: int,
        body: bytes,
        watch: Any,
        clock: Any,
    ) -> None:
        if (writer, i) == (1, 2):
            fail()
        COMMIT(conn, writer, i, body, watch, clock)

    monkeypatch.setattr(swarm_sqlite, "_commit", commit)
    params = {**HOST, "sessions_per_rank": 2, "readers_per_rank": 1}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    assert (codes, record["error"]["kind"]) == ([4], kind)
    assert re.fullmatch(message, record["error"]["message"]), record["error"]


def _flip_counter_page(path: Path) -> None:
    """Flip the last byte of page 2 of the database at `path`, the counter
    table's root, as `corrupt_byte` of tools/fault_matrix.py does."""
    data = path.read_bytes()
    size = int.from_bytes(data[16:18], "big")
    size = 65536 if size == 1 else size
    with open(path, "r+b") as f:
        f.seek(2 * size - 1)
        f.write(bytes([data[2 * size - 1] ^ 0xFF]))


def test_shared_damage_survives_a_loss_after_its_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=file` rank 0's verify finds the shared database malformed, and
    each collective rank 0 meets after that read raises `RankLost`, as when rank 1
    is lost there. The record keeps the damage as `verify_mismatch`, with the loss
    after it."""
    read = threading.Event()

    def census(conn: sqlite3.Connection, into: Any) -> None:
        read.set()
        raise sqlite3.DatabaseError("database disk image is malformed")

    def lost(real: Callable[..., Any]) -> Callable[..., Any]:
        def meet(self: TcpHubComm, *args: Any, **kwargs: Any) -> Any:
            if read.is_set() and threading.current_thread().name == "rank0":
                raise RankLost(1)
            return real(self, *args, **kwargs)

        return meet

    for name in ("barrier", "gather", "broadcast"):
        monkeypatch.setattr(TcpHubComm, name, lost(getattr(TcpHubComm, name)))
    monkeypatch.setattr(swarm_sqlite, "_census", census)
    params = {**_ONE, "share": "file", "journal": "delete"}
    _, record = run_ranks("swarm.sqlite", tmp_path, params, 2, monkeypatch)
    db = f"{tmp_path}/prism-{record['run_id']}/db/shared.sqlite"
    assert (record["error"]["kind"], record["error"]["message"]) == (
        "verify_mismatch",
        (
            f"{db} database disk image is malformed; rank 1 also failed, rank_lost: "
            "lost rank 1"
        ),
    )


@pytest.mark.parametrize("later", ["lost", "failed"])
def test_a_shared_lock_violation_survives_a_peer_that_ends_its_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later: str
) -> None:
    """Under `share=file` on 2 ranks, rank 0's verify finds the rows of transaction
    1 missing from the shared database, a promised `fcntl_exclusion` violation
    that rank 0 judges alone, and rank 1 then is lost as its own verify returns,
    or its verify raises. The record keeps the violation as `verify_mismatch`
    under rank 0, with rank 1's failure after it."""
    real = swarm_sqlite.SqliteScenario.verify

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        if ctx.rank.rank == 0:
            _lose_row_1(ctx.workdir / "db" / "shared.sqlite")
            return real(self, ctx, params)
        real(self, ctx, params)
        if later == "failed":
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "peer verify failed")
        drop_rank(ctx.comm)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    run = {**_ONE, "share": "file", "journal": "delete"}
    _, record = run_ranks("swarm.sqlite", tmp_path, run, 2, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/db/shared.sqlite"
    note = (
        "rank_lost: lost rank 1"
        if later == "lost"
        else "scenario_error: peer verify failed"
    )
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"fcntl_exclusion violated 2 of 8, first {path} misses row (0, 1); rank 1 "
            f"also failed, {note}"
        ),
        "rank": 0,
        "capability": None,
    }


def _unread_r00000(conn: sqlite3.Connection, into: Any) -> None:
    """Fail the census read of rank 0's database as SQLite fails an IO error."""
    if into.name.endswith("r00000.sqlite"):
        raise sqlite3.OperationalError("disk I/O error")
    CENSUS(conn, into)


def _fail_rank0_commit1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make rank 0's commit of transaction 1 raise `disk I/O error`."""

    def commit(
        conn: sqlite3.Connection, w: int, i: int, body: bytes, watch: Any, clock: Any
    ) -> int | None:
        if (w, i) == (0, 1):
            raise sqlite3.OperationalError("disk I/O error")
        return COMMIT(conn, w, i, body, watch, clock)

    monkeypatch.setattr(swarm_sqlite, "_commit", commit)


@pytest.mark.parametrize(
    ("fail", "words"),
    [
        pytest.param(
            _fail_rank0_commit1,
            "commit faults: 1, first rank 0 txn 1: commit to {db} raised disk I/O "
            "error",
            id="commit",
        ),
        pytest.param(
            lambda mp: mp.setattr(swarm_sqlite, "_census", _unread_r00000),
            "{db} read failed: disk I/O error",
            id="unread",
        ),
    ],
)
def test_a_ranks_own_failure_survives_a_peer_lost_after_its_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail: Callable[[pytest.MonkeyPatch], None],
    words: str,
) -> None:
    """Under `share=private` on 2 ranks, rank 0's commit of transaction 1 fails, or
    its verify read of its database fails, and rank 1 is lost as its verify
    returns. Rank 0 raises its own failure from its verify, so the record leads
    with it as `scenario_error`, with the loss after it."""
    fail(monkeypatch)
    real = swarm_sqlite.SqliteScenario.verify

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        doc = real(self, ctx, params)
        if ctx.rank.rank == 1:
            drop_rank(ctx.comm)
        return doc

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    _, record = run_ranks("swarm.sqlite", tmp_path, _ONE, 2, monkeypatch)
    db = f"{tmp_path}/prism-{record['run_id']}/db/r00000.sqlite"
    assert record["error"] == {
        "kind": "scenario_error",
        "message": (
            f"{words.format(db=db)}; rank 1 also failed, rank_lost: lost rank 1"
        ),
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize(("holder", "lost"), [(0, 1), (1, 2)])
def test_private_damage_survives_a_rank_lost_after_its_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, holder: int, lost: int
) -> None:
    """Under `share=private` the database of rank `holder` of 3 reads as malformed,
    and rank `lost` is lost once its own verify returns, so the other two ranks
    meet the loss where the ranks agree how verify ended. The record keeps the
    damage as `verify_mismatch` under `holder`, with the loss after it."""
    census = swarm_sqlite._census

    def damaged(conn: sqlite3.Connection, into: Any) -> None:
        if into.name.endswith(f"r{holder:05d}.sqlite"):
            raise sqlite3.DatabaseError("database disk image is malformed")
        census(conn, into)

    real = swarm_sqlite.SqliteScenario.verify

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        doc = real(self, ctx, params)
        if ctx.rank.rank == lost:
            drop_rank(ctx.comm)
        return doc

    monkeypatch.setattr(swarm_sqlite, "_census", damaged)
    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    _, record = run_ranks("swarm.sqlite", tmp_path, _ONE, 3, monkeypatch)
    db = f"{tmp_path}/prism-{record['run_id']}/db/r{holder:05d}.sqlite"
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"{db} database disk image is malformed; rank {lost} also failed, "
            f"rank_lost: lost rank {lost}"
        ),
        "rank": holder,
        "capability": None,
    }


def test_a_missing_share_leaves_the_node_database_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=host` rank 1's `exchange` fails, so rank 0, the node's lowest
    rank, has no share of rank 1's transactions and leaves the node's database
    unread, since its census would count rank 1's rows as rows no transaction
    wrote. The run fails with rank 1's `scenario_error` alone, never
    `verify_mismatch`."""
    real = swarm_sqlite.SqliteScenario.exchange

    def exchange(
        self: swarm_sqlite.SqliteScenario,
        ctx: VerifyContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        if ctx.rank.rank == 1:
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "planted exchange failure")
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "exchange", exchange)
    codes, record = run_ranks("swarm.sqlite", tmp_path, HOST, 2, monkeypatch)
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": "planted exchange failure",
            "rank": 1,
            "capability": None,
        },
    )


@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_damaged_image_met_in_txn_is_wrong_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, str], db: str
) -> None:
    """Storage damages the counter table's page before phase `txn`, so the first
    commit meets `database disk image is malformed`. That is wrong data the
    commit found, so the run fails with `verify_mismatch` naming it under each
    `share`, and verify's read of the same image follows it."""
    real = swarm_sqlite.SqliteScenario.run_phase

    def run_phase(
        self: swarm_sqlite.SqliteScenario,
        phase: Any,
        ctx: RunContext,
        *rest: Any,
    ) -> None:
        if ctx.rank.rank == 0:
            _flip_counter_page(ctx.workdir / "db" / db)
        real(self, phase, ctx, *rest)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "run_phase", run_phase)
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**_ONE, **params}, 1, monkeypatch
    )
    path = f"{tmp_path}/prism-{record['run_id']}/db/{db}"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        (
            f"rank 0 txn 0: commit to {path} raised database disk image is malformed; "
            f"rank 0 also failed, verify_mismatch: {path} integrity_check gives "
            "'database disk image is malformed'"
        ),
    )


def test_a_reader_that_meets_a_damaged_image_finds_wrong_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `share=host` reader whose read transaction SQLite answers with a
    malformed image fails the run with `verify_mismatch`, as verify's read of the
    same image does."""

    def read(conn: sqlite3.Connection) -> Any:
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr(swarm_sqlite, "_read", read)
    params = {**HOST, "readers_per_rank": 1}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/db/n000.sqlite"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        f"{path} read 0: database disk image is malformed",
    )


@pytest.mark.parametrize(("params", "db"), _MODES)
def test_a_sqlite_misuse_in_verify_is_no_wrong_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, str], db: str
) -> None:
    """A `ProgrammingError` in verify's census, such as a closed connection, is a
    bug of PRISM, not damage, so the run fails with `scenario_error` naming it."""

    def census(conn: sqlite3.Connection, into: Any) -> None:
        raise sqlite3.ProgrammingError("Cannot operate on a closed database.")

    monkeypatch.setattr(swarm_sqlite, "_census", census)
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**_ONE, **params}, 1, monkeypatch
    )
    assert (codes, record["error"]["kind"]) == ([4], "scenario_error")
    assert "Cannot operate on a closed database." in record["error"]["message"]


def _nfs_nolock(path: str) -> TargetInfo:
    """`posix.target_info` of `path` as an NFS mount with `nolock`, which promises
    no `fcntl_exclusion`."""
    info = posix.target_info(path)
    return info.model_copy(update={"fs_type": "nfs", "mount_options": {"nolock": ""}})


def _lose_row_1(path: Path) -> None:
    """Delete the row of transaction 1 of rank 0 from the database at `path`."""
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("DELETE FROM rows WHERE i = 1")


def _break_header(path: Path) -> None:
    with open(path, "r+b") as f:
        f.write(b"\xff" * 100)


@pytest.mark.parametrize(
    ("damage", "plant", "status", "checks", "words"),
    [
        pytest.param(
            _lose_row_1,
            {},
            "ok",
            [("fcntl_exclusion", False, 4, 1)],
            None,
            id="lost_row",
        ),
        pytest.param(
            None,
            {_INTEGRITY: lambda conn: [(_DAMAGE,)]},
            "failed",
            [("fcntl_exclusion", False, 4, 0)],
            f"integrity_check gives '{_DAMAGE}'",
            id="integrity",
        ),
        pytest.param(
            _break_header, {}, "failed", [], "file is not a database", id="header"
        ),
    ],
)
def test_shared_damage_is_wrong_data_where_locks_are_unpromised(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: Callable[[Path], None] | None,
    plant: _Plant,
    status: str,
    checks: list[tuple[str, bool, int, int]],
    words: str | None,
) -> None:
    """Under `share=file` on a mount that does not promise `fcntl_exclusion`, a
    lost row is an unpromised violation and the run passes, while damage SQLite
    reports, a failed integrity check or a malformed header, is wrong data on
    every mount, so the run fails with `verify_mismatch`."""
    real = swarm_sqlite.SqliteScenario.verify

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        if damage is not None and ctx.rank.rank == 0:
            damage(ctx.workdir / "db" / "shared.sqlite")
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    _plant_census(monkeypatch, "shared.sqlite", plant)
    run = {**_ONE, "share": "file", "journal": "delete"}
    _, record = run_ranks(
        "swarm.sqlite", tmp_path, run, 1, monkeypatch, probe=_nfs_nolock
    )
    path = f"{tmp_path}/prism-{record['run_id']}/db/shared.sqlite"
    got = [
        (c["property"], c["promised"], c["checked"], c["violations"])
        for c in record["semantics"]
    ]
    error = record["error"]
    assert (record["status"], got) == (status, checks)
    assert (error and (error["kind"], error["message"])) == (
        words and ("verify_mismatch", f"{path} {words}")
    )


def test_a_wrong_identity_follows_a_promised_lock_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `share=file` on a local mount, the shared database loses a row and
    its identity row names another path. The identity row is wrong data that
    rank 0 recorded where it read it, which leads, and the lost row, a promised
    `fcntl_exclusion` violation that names no rank, follows it as rank 0's."""
    real = swarm_sqlite.SqliteScenario.verify

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        db = ctx.workdir / "db" / "shared.sqlite"
        _lose_row_1(db)
        with closing(sqlite3.connect(db, isolation_level=None)) as conn:
            conn.execute("UPDATE identity SET path = '/elsewhere.sqlite'")
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    run = {**_ONE, "share": "file", "journal": "delete"}
    codes, record = run_ranks("swarm.sqlite", tmp_path, run, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/db/shared.sqlite"
    assert (codes, record["error"]["kind"]) == ([4], "verify_mismatch")
    assert record["error"]["message"] == (
        f"{path} holds the identity row of /elsewhere.sqlite; rank 0 also failed, "
        f"verify_mismatch: fcntl_exclusion violated 1 of 4, first {path} misses row "
        "(0, 1)"
    )
