# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The harness home of `agent.tools`: its seeded records and state file against
known answers, the turn parts that write them, the checks that replay them, and
the params that turn it on."""

import errno
import hashlib
import json
import os
import sqlite3
from contextlib import closing, suppress
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from support.checks import judged
from support.fakes import FakeStorage, TickingClock
from support.raises import LATER, fail_on_call, later_words

import prism_bench.scenarios.home
import prism_bench.storage.faults
from prism_bench.errors import ErrorKind, ScenarioError
from prism_bench.scenarios.agent_tools import AgentToolsParams, AgentToolsScenario
from prism_bench.scenarios.base import Check, Store
from prism_bench.scenarios.home import (
    Harness,
    open_db,
    record_line,
    settings_bytes,
    state_bytes,
    text_pool,
    transcript_fault,
    turn_body,
    turn_fault,
)
from prism_bench.storage.faults import CutRead, Fault, read_whole_and_close
from prism_bench.storage.posix import IoError

POOL = text_pool(0)


def call(t: int) -> Any:
    """The tool call of turn `t`, which printed `20 * t` bytes."""
    return SimpleNamespace(stdout=b"x" * 20 * t)


DIGEST = hashlib.blake2b(settings_bytes(POOL, 3), digest_size=8).hexdigest()


def hook(stdin: bytes) -> Any:
    """A hook of agent 3 that prints what the hook script prints for the action
    record `stdin`."""
    event = json.loads(stdin)
    return SimpleNamespace(stdout=f"{event['t']} {event['c']} {DIGEST}\n".encode())


def _setup_check() -> Check:
    return Check(Store(), "setup", None, frozenset(), frozenset(), "files")


def harness(
    root: Path,
    per_call: int = 3,
    every: int = 2,
    db: str | None = None,
    hooks: int = 0,
) -> Harness:
    """Agent 3's harness home in `root`, planned for 8 turns, connected to its
    database `db`, if any."""
    home = Harness(str(root), 3, POOL, per_call, every, 8, TickingClock(), db, hooks)
    home.connect(_setup_check())
    return home


def run_turns(
    home: Harness, turns: int = 4, run_hook: Any = hook, check: Check | None = None
) -> int:
    """Run `turns` turns with hooks `run_hook`, judging each after it, with `check`
    when given, and return the bytes they moved."""
    moved = 0
    for t in range(turns):
        moved += home.turn(t, partial(call, t), run_hook)[1]
        if check is None:
            home.judge(t)
        else:
            check.read(t, home.judge)
    return moved


def verified(home: Harness, turns: int) -> tuple[str, str] | None:
    """Return the kind and words of the error that `home.verify` of `turns` turns
    leaves on its own, or None when it found nothing."""
    got = judged(lambda check: home.verify(check, turns, "verify"))
    return None if got is None else (got.kind.value, got.message)


def test_seeded_bytes() -> None:
    assert (POOL[:16], len(POOL)) == (b"4hjy848h7obp7jdk", 1 << 20)
    assert record_line(POOL, 3, 0, 0, 0, b"action", 16) == (
        b'{"n":0,"a":3,"t":0,"c":0,"k":"action","len":16,"pad":"6nhk78m0mk8ssec2"}\n'
    )
    assert record_line(POOL, 3, 1, 0, 0, b"observation", 8) == (
        b'{"n":1,"a":3,"t":0,"c":0,"k":"observation","len":8,"pad":"3gki1tlx"}\n'
    )
    assert len(record_line(POOL, 3, 0, 0, 0, b"action", 256)) == 314
    state = state_bytes(POOL, 3, 2)
    assert (len(state), state[:20]) == (4096, b'{"a":3,"v":2,"pad":"')
    assert hashlib.blake2b(state, digest_size=8).hexdigest() == "43cf88f241b622d7"
    assert (len(turn_body(POOL, 3, 0)), turn_body(POOL, 3, 0)[:16]) == (
        256,
        b"ad1r514r8r294kz9",
    )
    assert (len(settings_bytes(POOL, 3)), DIGEST) == (512, "6562677e4b72b3e7")


LINES = [
    record_line(POOL, 3, 0, 0, 0, b"action", 256),
    record_line(POOL, 3, 1, 0, 0, b"observation", 7),
    record_line(POOL, 3, 2, 1, 0, b"action", 256),
]
WHERE = ["turn 0 call 0 action", "turn 0 call 0 observation", "turn 1 call 0 action"]


@pytest.mark.parametrize(
    ("data", "fault"),
    [
        (b"".join(LINES), None),
        (b"".join(LINES)[:-1], "f: last record has no newline (torn)"),
        (LINES[0] + LINES[2], "f: holds 2 records, 3 written"),
        (
            LINES[0] + LINES[0] + LINES[2],
            (
                "f: record 1 of 3 differs from the replayed record (turn 0 call 0 "
                "observation)"
            ),
        ),
        (
            LINES[0] + LINES[1].replace(b'"len":7', b'"len":8') + LINES[2],
            (
                "f: record 1 of 3 differs from the replayed record (turn 0 call 0 "
                "observation)"
            ),
        ),
    ],
)
def test_transcript_fault(data: bytes, fault: str | None) -> None:
    """An intact file passes; a torn last record, a lost record, a duplicated one,
    or an observation of another length is named."""
    assert transcript_fault("f", data, 3, iter(zip(LINES, WHERE))) == fault


def test_turn_parts_and_files(tmp_path: Path) -> None:
    """Four turns write three records a turn, the observation as long as the
    call's output, rewrite the state at turns 1 and 3, and verify passes.
    Each part reads the clock once at its end, so each counts 1 ns an op on a
    clock that moves 1 ns a reading, and the transcript 1 ns a batch."""
    home = harness(tmp_path)
    moved = run_turns(home)

    data = (tmp_path / "sessions/agent3.jsonl").read_bytes()
    assert data.count(b"\n") == 12
    assert data.splitlines(keepends=True)[3:6] == [
        record_line(POOL, 3, 3, 1, 0, b"action", 256),
        record_line(POOL, 3, 4, 1, 0, b"observation", 20),
        record_line(POOL, 3, 5, 1, 0, b"event", 128),
    ]
    assert (tmp_path / "agent3/state.json").read_bytes() == state_bytes(POOL, 3, 2)
    assert moved == len(data) + 2 * 2 * 4096
    assert home.parts == {
        "transcript": {"ops": 12, "ns": 8},
        "tools": {"ops": 4, "ns": 4},
        "state": {"ops": 2, "ns": 2},
    }
    assert verified(home, 4) is None


def test_observation_pad_is_capped(tmp_path: Path) -> None:
    """A call that prints more than 10,000 bytes writes a 10,000-byte pad."""
    home = harness(tmp_path, per_call=2, every=0)
    long: Any = SimpleNamespace(stdout=b"x" * 10_001)
    home.turn(0, lambda: long, hook)

    data = (tmp_path / "sessions/agent3.jsonl").read_bytes()
    assert data.splitlines(keepends=True)[1] == record_line(
        POOL, 3, 1, 0, 0, b"observation", 10_000
    )
    assert verified(home, 1) is None


TURNS = {"ops": 4, "ns": 4}


@pytest.mark.parametrize(
    ("per_call", "every", "db", "hooks", "files", "parts"),
    [
        (
            1,
            0,
            False,
            0,
            ["sessions/agent3.jsonl"],
            {"transcript": TURNS, "tools": TURNS},
        ),
        (0, 1, False, 0, ["agent3/state.json"], {"tools": TURNS, "state": TURNS}),
        (
            0,
            0,
            False,
            1,
            ["agent3/hook.py", "agent3/settings.json"],
            {"hooks": TURNS, "tools": TURNS},
        ),
        (
            0,
            0,
            True,
            0,
            [
                "agent3/turns.sqlite",
                "agent3/turns.sqlite-shm",
                "agent3/turns.sqlite-wal",
            ],
            {"tools": TURNS, "db": TURNS},
        ),
    ],
)
def test_parts_one_at_a_time(
    per_call: int,
    every: int,
    db: bool,
    hooks: int,
    files: list[str],
    parts: dict[str, dict[str, int]],
    tmp_path: Path,
) -> None:
    """One record a call writes only actions, one batch a call, no records only the
    state, every turn, one hook a call only the hook script and settings, and a
    database only a commit a turn."""
    path = str(tmp_path / "agent3/turns.sqlite") if db else None
    home = Harness(
        str(tmp_path), 3, POOL, per_call, every, 8, TickingClock(), path, hooks
    )
    home.connect(_setup_check())
    run_turns(home)

    made = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*.*"))
    assert made == files
    assert home.parts == parts
    if per_call:
        data = (tmp_path / "sessions/agent3.jsonl").read_bytes()
        assert data.count(b'"k":"action"') == data.count(b"\n") == 4
    assert verified(home, 4) is None


def test_session_file_opened_per_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each turn opens the session file for the action record and again for the
    records after its call."""
    home = harness(tmp_path, every=0)
    calls = []
    real = os.open

    def counted(path: str, *args: Any) -> int:
        calls.append(path)
        return real(path, *args)

    monkeypatch.setattr("prism_bench.scenarios.home.os.open", counted)
    run_turns(home)
    home.disconnect()

    assert len(calls) == 8
    assert (tmp_path / "sessions/agent3.jsonl").read_bytes().count(b"\n") == 12
    assert verified(home, 4) is None


def test_stale_state_read(tmp_path: Path) -> None:
    """A state file set back to version 0 before turns 3 and 5 is judged after
    each turn that read it, each such turn alone, and verify, which judges no
    read of a turn, passes the files as written and names a missing state
    file."""
    home = harness(tmp_path, per_call=0)
    run_turns(home, turns=2)
    found = []
    for t in range(2, 6):
        if t % 2 == 0:
            (tmp_path / "agent3/state.json").write_bytes(state_bytes(POOL, 3, 0))
        home.turn(t, partial(call, t), hook)
        found.append(home.judge(t))

    stale = f"{tmp_path}/agent3/state.json: the read at turn {{}} returned 4096 bytes"
    assert found == [
        None,
        stale.format(3) + " that are not version 1",
        None,
        stale.format(5) + " that are not version 2",
    ]
    assert verified(home, 6) is None
    (tmp_path / "agent3/state.json").unlink()
    missing = f"{tmp_path}/agent3/state.json is missing"
    assert verified(home, 6) == ("verify_mismatch", missing)


def test_each_state_read_judged_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Four turns with the state due every other turn build each written version
    once and judge each of the two reads once, not again on the turns between."""
    home = harness(tmp_path, per_call=0)
    built = []
    real = state_bytes

    def counted(pool: bytes, g: int, v: int) -> bytes:
        built.append(v)
        return real(pool, g, v)

    monkeypatch.setattr("prism_bench.scenarios.home.state_bytes", counted)
    run_turns(home)

    assert built == [1, 0, 2, 1]


@pytest.mark.parametrize("wrong", [False, True], ids=["healthy-read", "wrong-read"])
def test_a_state_read_survives_its_failed_close(
    wrong: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first rewrite, in turn 1, reads the whole state file from
    `FakeStorage`, and then the close of that read fails with EIO. A read of bytes
    other than version 0 fails with `verify_mismatch` naming it and the close
    error after it, and a read of version 0 fails with the close error alone."""
    disk = FakeStorage(TickingClock())
    disk.patch_os(monkeypatch, prism_bench.scenarios.home)
    disk.patch_os(monkeypatch, prism_bench.storage.faults)
    home = harness(tmp_path, per_call=0)
    state = str(tmp_path / "agent3/state.json")
    if wrong:
        disk.files[state][0] = ord("X")
    close = disk.os.close

    def close_with_eio(fd: int) -> None:
        path = disk.fds[fd].path
        close(fd)
        if path == state:
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(disk.os, "close", close_with_eio)
    run_turns(home, turns=1)

    def turns(check: Check) -> None:
        try:
            home.turn(1, partial(call, 1), hook)
        finally:
            check.read(1, home.judge)

    got = judged(turns)

    assert got is not None
    closed = f"close of {state} raised EIO"
    read = f"{state}: the read at turn 1 returned 4096 bytes that are not version 0"
    assert (got.kind.value, got.message) == (
        ("verify_mismatch", f"{read}; rank 0 also failed, io_error: {closed}")
        if wrong
        else ("io_error", closed)
    )


@pytest.mark.parametrize(
    ("per_call", "every", "checked"),
    [
        (3, 2, ["sessions/agent3.jsonl", "agent3/state.json"]),
        (0, 2, ["agent3/state.json"]),
        (3, 0, ["sessions/agent3.jsonl"]),
    ],
)
def test_checked_files(
    per_call: int, every: int, checked: list[str], tmp_path: Path
) -> None:
    """A home checks its session file when it writes records and its state file
    when it keeps one, the session file first."""
    home = harness(tmp_path, per_call=per_call, every=every)

    assert home.checked_files == [str(tmp_path / path) for path in checked]


def test_remove_without_transcript(tmp_path: Path) -> None:
    """A home with no records has no session file, and removing it removes the
    state file's directory."""
    home = harness(tmp_path, per_call=0)
    run_turns(home)
    home.remove()

    assert os.listdir(tmp_path) == ["sessions"]


def drop_last_record(root: Path) -> None:
    path = root / "sessions/agent3.jsonl"
    path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))


def drop_record_and_state(root: Path) -> None:
    drop_last_record(root)
    (root / "agent3/state.json").unlink()


def drop_record_and_empty_state(root: Path) -> None:
    drop_last_record(root)
    (root / "agent3/state.json").write_bytes(b"")


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        (
            drop_last_record,
            "{root}/sessions/agent3.jsonl: holds 11 records, 12 written",
        ),
        (
            lambda root: (root / "sessions/agent3.jsonl").unlink(),
            "{root}/sessions/agent3.jsonl is missing",
        ),
        (
            lambda root: (root / "agent3/state.json").write_bytes(
                state_bytes(POOL, 3, 1)
            ),
            "{root}/agent3/state.json is not version 2 of the state",
        ),
        (
            lambda root: (root / "agent3/state.json.tmp").write_bytes(b""),
            "{root}/agent3/state.json.tmp is left behind",
        ),
        (
            drop_record_and_state,
            "{root}/sessions/agent3.jsonl: holds 11 records, 12 written",
        ),
        (
            drop_record_and_empty_state,
            "{root}/sessions/agent3.jsonl: holds 11 records, 12 written",
        ),
    ],
)
def test_verify_names_what_differs(fault: Any, message: str, tmp_path: Path) -> None:
    """Verify names what differs, and the session file before the state file when
    both do."""
    home = harness(tmp_path)
    run_turns(home)
    fault(tmp_path)

    assert verified(home, 4) == ("verify_mismatch", message.format(root=tmp_path))


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
def test_verify_counts_files_it_cannot_read(tmp_path: Path) -> None:
    """A home file that verify cannot open or stat is a storage error, not a
    difference."""
    home = harness(tmp_path)
    run_turns(home)
    (tmp_path / "agent3").chmod(0o600)
    try:
        got = verified(home, 4)
    finally:
        (tmp_path / "agent3").chmod(0o700)
    faults = (
        f"verify faults: open EACCES 1, stat EACCES 1, first verify: open of "
        f"{tmp_path}/agent3/state.json raised EACCES; 1 of 2 files checked"
    )
    assert got == ("scenario_error", faults)


CUT = "verify faults: read EIO 1, first verify: read of {path} raised EIO"
"""The fault of a read of the home file at `path` that failed with EIO."""


@pytest.mark.parametrize(
    ("name", "per_call", "every", "held", "found"),
    [
        pytest.param(
            "agent3/state.json",
            0,
            2,
            b'{"a":3,"',
            ("scenario_error", CUT + "; 0 of 1 files checked"),
            id="state-same",
        ),
        pytest.param(
            "agent3/state.json",
            0,
            2,
            b'x"a":3,"',
            (
                "verify_mismatch",
                "{path} differs before read of {path} raised EIO; "
                + CUT
                + "; 1 of 1 files checked",
            ),
            id="state-differs",
        ),
        pytest.param(
            "sessions/agent3.jsonl",
            3,
            0,
            b'{"n":0,"',
            ("scenario_error", CUT + "; 0 of 1 files checked"),
            id="session-same",
        ),
        pytest.param(
            "sessions/agent3.jsonl",
            3,
            0,
            b'x"n":0,"',
            (
                "verify_mismatch",
                "{path} differs before read of {path} raised EIO; "
                + CUT
                + "; 1 of 1 files checked",
            ),
            id="session-differs",
        ),
    ],
)
def test_verify_judges_the_bytes_a_cut_read_got(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    per_call: int,
    every: int,
    held: bytes,
    found: tuple[str, str],
) -> None:
    """Verify's read of the one home file it checks gets 8 bytes and then fails
    with EIO, and the fault counts. When no whole file starts with those bytes,
    they are wrong data and the file counts as checked. When the whole file
    starts with them, the file counts as unread."""
    home = harness(tmp_path, per_call=per_call, every=every)
    run_turns(home)
    path = f"{tmp_path}/{name}"
    real = read_whole_and_close

    def read(at: str | Path) -> tuple[bytes | Fault, Fault | None]:
        _, shut = real(at)
        cut = CutRead("read", "EIO", str(at))
        cut.held = held
        return cut, shut

    monkeypatch.setattr(prism_bench.scenarios.home, "read_whole_and_close", read)

    kind, words = found
    assert verified(home, 4) == (kind, words.format(path=path))


@pytest.mark.parametrize(
    ("per_call", "every", "message"),
    [
        (1, 0, "{root}/sessions/agent3.jsonl: short write of record 0, 313 of 314"),
        (0, 1, "{root}/agent3/state.json.tmp: short write of version 1, 4095 of 4096"),
    ],
)
def test_short_write(
    per_call: int,
    every: int,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write that moves fewer bytes than the record or the state fails the turn
    with `io_error`, naming the file, and closes the file it wrote."""
    home = harness(tmp_path, per_call=per_call, every=every)
    real = os.write
    monkeypatch.setattr(
        "prism_bench.scenarios.home.os.write",
        lambda fd, data: real(fd, data[:-1]),
    )

    with pytest.raises(IoError) as err:
        home.turn(0, partial(call, 0), hook)
    assert err.value.message == message.format(root=tmp_path) + " bytes"
    links = []
    for fd in os.listdir("/proc/self/fd"):
        # The fd that listed the directory is closed by now.
        with suppress(FileNotFoundError):
            links.append(os.readlink(f"/proc/self/fd/{fd}"))
    assert [link for link in links if link.startswith(str(tmp_path))] == []


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"home_target": "/h", "state_every": 3}, "home_target needs harness=home"),
        ({"state_every": 3}, "state_every needs harness=home"),
        ({"records_per_call": 3}, "records_per_call needs harness=home"),
        ({"db": "none"}, "db needs harness=home"),
        ({"hooks_per_call": 1}, "hooks_per_call needs harness=home"),
        (
            {"harness": "home", "records_per_call": 0, "state_every": 0, "db": "none"},
            (
                "harness=home needs a part: records_per_call, state_every or "
                "hooks_per_call above 0, or db agent"
            ),
        ),
    ],
)
def test_home_rules(extra: dict[str, Any], message: str) -> None:
    """A harness param without `harness=home` names the first such param, and a
    home needs a part to run."""
    with pytest.raises(ValidationError) as err:
        AgentToolsParams.model_validate(extra)
    assert [e["msg"] for e in err.value.errors()] == [f"Value error, {message}"]


NO_PARTS = {"harness": "home", "records_per_call": 0, "state_every": 0, "db": "none"}


@pytest.mark.parametrize(
    "part",
    [
        {"records_per_call": 1},
        {"state_every": 1},
        {"hooks_per_call": 1},
        {"db": "agent"},
    ],
)
def test_one_part_makes_a_home(part: dict[str, Any]) -> None:
    """Any one part is enough for a harness home."""
    AgentToolsParams.model_validate(NO_PARTS | part)


def test_home_turn_is_no_child_op() -> None:
    """A turn with a harness holds its parts besides the child, while a
    herd or spawn op stays one child."""
    home = AgentToolsParams(harness="home")
    assert AgentToolsScenario.child_phases(home) == frozenset({"startup"})
    herds = home.model_copy(update={"herd_classes": ("view",), "spawn_control": True})
    assert AgentToolsScenario.child_phases(herds) == frozenset(
        {"startup", "op-view", "spawn"}
    )
    plain = AgentToolsParams()
    assert AgentToolsScenario.child_phases(plain) == frozenset({"startup", "steady"})


@pytest.mark.parametrize(("per_call", "first"), [(3, 3), (0, 0)])
def test_hooks_read_the_action_record(
    per_call: int, first: int, tmp_path: Path
) -> None:
    """Each hook runs before its call with the call's action record on stdin, the
    record the session file holds, or with no records one numbered 0, and the home
    holds the hook script and the settings file it reads."""
    home = harness(tmp_path, per_call=per_call, every=0, hooks=2)
    given: list[bytes | int] = []

    def recorded(stdin: bytes) -> Any:
        given.append(stdin)
        return hook(stdin)

    def called(t: int) -> Any:
        given.append(t)
        return call(t)

    for t in range(2):
        home.turn(t, partial(called, t), recorded)
        home.judge(t)

    action = record_line(POOL, 3, 0, 0, 0, b"action", 256)
    second = record_line(POOL, 3, first, 1, 0, b"action", 256)
    assert given == [action, action, 0, second, second, 1]
    assert (tmp_path / "agent3/hook.py").read_bytes().startswith(b"import hashlib\n")
    settings = (tmp_path / "agent3/settings.json").read_bytes()
    assert settings == settings_bytes(POOL, 3)
    assert verified(home, 2) is None


def test_hook_output_judged(tmp_path: Path) -> None:
    """A hook that prints other than its turn, call, and settings digest is judged
    after its turn, and the first such hook is named, not again by verify."""
    home = harness(tmp_path, per_call=0, every=0, hooks=2)

    def wrong(stdin: bytes) -> Any:
        if json.loads(stdin)["t"] in (1, 2):
            return SimpleNamespace(stdout=b"0 0 0\n")
        return hook(stdin)

    got = judged(lambda check: run_turns(home, run_hook=wrong, check=check))

    assert got is not None
    printed = (
        "agent 3 turn 1 call 0 hook 0: printed b'0 0 0\\n', expected "
        "b'1 0 6562677e4b72b3e7\\n'"
    )
    assert (got.kind, got.message) == (ErrorKind.VERIFY_MISMATCH, printed)
    assert verified(home, 4) is None


def test_failed_hook_named(tmp_path: Path) -> None:
    """A hook that fails fails the turn, naming the agent, turn, call, and hook."""
    home = harness(tmp_path, per_call=0, every=0, hooks=1)

    def failed(stdin: bytes) -> Any:
        raise ScenarioError(ErrorKind.SCENARIO_ERROR, "python3 exited 1")

    with pytest.raises(ScenarioError) as err:
        home.turn(0, partial(call, 0), failed)
    assert err.value.message == "agent 3 turn 0 call 0 hook 0: python3 exited 1"


def test_turn_rows(tmp_path: Path) -> None:
    """Each turn commits its row and counts itself in the agent's session row of a
    write-ahead-log database, verify passes, and closing the home closes its
    connection, the last, which removes the log."""
    db = str(tmp_path / "n000.sqlite")
    home = harness(tmp_path, per_call=0, every=0, db=db)
    run_turns(home)
    assert verified(home, 4) is None
    home.disconnect()

    assert not os.path.exists(f"{db}-wal")
    conn = sqlite3.connect(db)
    assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    assert conn.execute("SELECT * FROM session").fetchall() == [(3, 4)]
    rows = conn.execute("SELECT * FROM turns").fetchall()
    assert rows == [(3, t, turn_body(POOL, 3, t)) for t in range(4)]


def test_lost_turn_row_fails_verify(tmp_path: Path) -> None:
    """A turn row lost before verify fails it, naming the database and the turn."""
    db = str(tmp_path / "n000.sqlite")
    home = harness(tmp_path, per_call=0, every=0, db=db)
    run_turns(home)
    sqlite3.connect(db, isolation_level=None).execute(
        "DELETE FROM turns WHERE turn = 2"
    )

    assert verified(home, 4) == ("verify_mismatch", f"{db} misses turn (3, 2)")


def test_unreadable_db_fails_verify(tmp_path: Path) -> None:
    """A database that verify cannot open is a storage error, not a difference."""
    db = str(tmp_path / "n000.sqlite")
    home = harness(tmp_path, per_call=0, every=0, db=db)
    run_turns(home)
    home.disconnect()
    os.unlink(db)

    unread = f"{db} read failed: unable to open database file"
    assert verified(home, 4) == ("scenario_error", unread)


def test_failed_commit_named(tmp_path: Path) -> None:
    """A commit that SQLite fails fails the turn, naming the database, the turn,
    and the agent."""
    db = str(tmp_path / "n000.sqlite")
    home = harness(tmp_path, per_call=0, every=0, db=db)
    sqlite3.connect(db, isolation_level=None).execute("DROP TABLE turns")

    with pytest.raises(ScenarioError) as err:
        home.turn(0, partial(call, 0), hook)
    assert err.value.message == (
        f"{db}: commit of turn 0 of agent 3 failed: no such table: turns"
    )


@pytest.mark.parametrize("fault", ["healthy", "database", "hook-and-database"])
def test_judge_takes_the_first_turn_difference_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """A wrong hook leads later commit damage. Neither carries into the next turn."""
    connect = sqlite3.connect

    class Connection(sqlite3.Connection):
        begins = 0

        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            if sql == "BEGIN IMMEDIATE":
                self.begins += 1
                if self.begins == 1 and fault != "healthy":
                    raise sqlite3.DatabaseError("database disk image is malformed")
            return super().execute(sql, parameters)

    monkeypatch.setattr(
        sqlite3, "connect", lambda *a, **kw: connect(*a, **kw, factory=Connection)
    )

    def wrong_hook(_: bytes) -> Any:
        return SimpleNamespace(stdout=b"wrong")

    db = str(tmp_path / "turns.sqlite")
    home = harness(tmp_path, per_call=0, every=0, db=db, hooks=1)
    try:
        if fault == "healthy":
            home.turn(0, partial(call, 0), hook)
            want = None
        else:
            words = f"{db}: commit of turn 0 of agent 3 failed: database disk image is malformed"
            with pytest.raises(ScenarioError) as err:
                home.turn(
                    0,
                    partial(call, 0),
                    wrong_hook if fault == "hook-and-database" else hook,
                )
            assert err.value.message == words
            want = (
                "agent 3 turn 0 call 0 hook 0: printed b'wrong', expected b'0 0 6562677e4b72b3e7\\n'"
                if fault == "hook-and-database"
                else words
            )
        observed = home.judge(0)
        home.turn(1, partial(call, 1), hook)
        assert (observed, home.judge(1)) == (want, None)
    finally:
        home.disconnect()


def test_open_db_settings(tmp_path: Path) -> None:
    """A turn database commits each statement on its own, waits 30 s on a lock,
    logs ahead, and syncs at each commit."""
    conn = open_db(_setup_check(), str(tmp_path / "n000.sqlite"))
    assert conn.isolation_level is None
    assert [
        conn.execute(f"PRAGMA {name}").fetchone()[0]
        for name in ("busy_timeout", "journal_mode", "synchronous")
    ] == [30000, "wal", 2]


def test_failed_open_named(tmp_path: Path) -> None:
    path = f"{tmp_path}/gone/n000.sqlite"
    with pytest.raises(ScenarioError) as err:
        open_db(_setup_check(), path)
    assert err.value.message == f"{path}: open failed: unable to open database file"


def rows(*turns: object) -> list[tuple[int, object, bytes]]:
    return [(3, t, turn_body(POOL, 3, t if isinstance(t, int) else 0)) for t in turns]


@pytest.mark.parametrize(
    ("session", "turns", "fault"),
    [
        (3, rows(0, 1, 2) + [(4, 7, b"")], None),
        (None, rows(0, 1, 2), "m holds session turns 0 for agent 3, not 3"),
        (2, rows(0, 2), "m holds session turns 2 for agent 3, not 3"),
        (3, rows(0, 1, 2, 3), "m holds turn (3, 3) that no turn committed"),
        (3, rows(0, "x", 1, 2), "m holds turn (3, 'x') that no turn committed"),
        (3, rows(0, 1, 1, 2), "m holds turn (3, 1) twice"),
        (3, rows(0, 1) + [(3, 2, b"x")], "m holds turn (3, 2) with a wrong body"),
        (3, rows(0, 2), "m misses turn (3, 1)"),
    ],
)
def test_turn_fault(
    session: int | None,
    turns: list[tuple[int, object, bytes]],
    fault: str | None,
    tmp_path: Path,
) -> None:
    """Agent 3's three turns pass with another agent's row beside them; a session
    count other than 3, a row of no turn, one twice, one with another body, or a
    missing turn is named, the session count first."""
    with closing(open_db(_setup_check(), str(tmp_path / "turns.sqlite"))) as conn:
        if session is not None:
            conn.execute("INSERT INTO session VALUES (3, ?)", (session,))
        conn.executemany("INSERT INTO turns VALUES (?, ?, ?)", turns)
        got = judged(lambda check: turn_fault(check, conn, "m", 3, 3, POOL))
    assert (got and got.message) == fault


def test_turn_fault_integrity(tmp_path: Path) -> None:
    """A database whose integrity check fails is named with what the check gave,
    before its rows are read."""
    db = tmp_path / "n000.sqlite"
    open_db(_setup_check(), str(db)).close()
    data = bytearray(db.read_bytes())
    # Bytes 36 to 39 of the header count the freelist pages (SQLite file format).
    data[36:40] = (1).to_bytes(4, "big")
    db.write_bytes(data)

    got = judged(lambda check: turn_fault(check, sqlite3.connect(db), "m", 3, 0, POOL))
    # SQLite words the freelist line by version: "Main freelist" or "Freelist".
    assert got is not None
    assert got.message.startswith("m integrity_check gives '*** in database main ***")
    assert got.message.lower().endswith("freelist: size is 0 but should be 1'")


@pytest.mark.parametrize(
    ("rows", "want"),
    [
        pytest.param(
            ["*** in database main ***", "Page 3: btreeInitPage() returns error"],
            (
                "verify_mismatch",
                (
                    "{db} integrity_check gives '*** in database main ***; Page 3: "
                    "btreeInitPage() returns error'; rank 0 also failed, "
                    "scenario_error: {db} read failed: disk I/O error"
                ),
            ),
            id="damage-then-raise",
        ),
        pytest.param(
            [], ("scenario_error", "{db} read failed: disk I/O error"), id="raise-only"
        ),
        pytest.param(
            ["ok"],
            ("scenario_error", "{db} read failed: disk I/O error"),
            id="ok-then-raise",
        ),
    ],
)
def test_integrity_damage_survives_a_later_raise(
    rows: list[str],
    want: tuple[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The integrity check's cursor yields `rows` and then raises
    OperationalError. A damage row it gave is still wrong data, which leads the
    raise of the unread database; with none, or with `ok`, the database stays
    unread, a `scenario_error` that names it."""
    db = str(tmp_path / "n000.sqlite")
    home = harness(tmp_path, per_call=0, every=0, db=db)
    run_turns(home)
    home.disconnect()
    real = sqlite3.connect

    class Conn:
        def __init__(self, conn: sqlite3.Connection) -> None:
            self.conn = conn

        def execute(self, sql: str, *args: Any) -> Any:
            if sql != "PRAGMA integrity_check":
                return self.conn.execute(sql, *args)

            def cursor() -> Any:
                yield from ((row,) for row in rows)
                raise sqlite3.OperationalError("disk I/O error")

            return cursor()

        def close(self) -> None:
            self.conn.close()

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: Conn(real(*a, **k)))

    assert verified(home, 4) == (want[0], want[1].format(db=db))


def test_a_damaged_database_whose_cursor_raises_counts_as_one_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The integrity check's cursor yields one damage row and then raises the
    plain `DatabaseError` of a malformed image, and the session file's read meets
    EIO. Verify judges the database once, by the row, so the storage error counts
    2 files, the database judged and the session file unread, and no second
    judgment of the same damage follows."""
    db = str(tmp_path / "n000.sqlite")
    home = harness(tmp_path, every=0, db=db)
    run_turns(home)
    home.disconnect()
    real = sqlite3.connect

    class Conn:
        def __init__(self, conn: sqlite3.Connection) -> None:
            self.conn = conn

        def execute(self, sql: str, *args: Any) -> Any:
            if sql != "PRAGMA integrity_check":
                return self.conn.execute(sql, *args)

            def cursor() -> Any:
                yield ("Page 3: btreeInitPage() returns error",)
                raise sqlite3.DatabaseError("database disk image is malformed")

            return cursor()

        def close(self) -> None:
            self.conn.close()

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: Conn(real(*a, **k)))
    fail_on_call(
        monkeypatch,
        prism_bench.scenarios.home,
        "read_whole_and_close",
        1,
        "fault",
        lambda path: path.endswith(".jsonl"),
    )

    assert verified(home, 4) == (
        "verify_mismatch",
        (
            f"{db} integrity_check gives 'Page 3: btreeInitPage() returns error'; "
            f"verify faults: read EIO 1, first verify: read of {home.transcript} "
            "raised EIO; 1 of 2 files checked"
        ),
    )


def stale_state(root: Path) -> None:
    (root / "agent3/state.json").write_bytes(state_bytes(POOL, 3, 1))


def drop_record_and_stale_state(root: Path) -> None:
    drop_last_record(root)
    stale_state(root)


def unlink_transcript_and_stale_state(root: Path) -> None:
    (root / "sessions/agent3.jsonl").unlink()
    stale_state(root)


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize(
    ("fault", "message"),
    [
        pytest.param(
            drop_record_and_stale_state,
            "{root}/sessions/agent3.jsonl: holds 11 records, 12 written",
            id="both-differ",
        ),
        pytest.param(
            unlink_transcript_and_stale_state,
            "{root}/sessions/agent3.jsonl is missing",
            id="missing-and-stale",
        ),
    ],
)
def test_verify_keeps_a_mismatch_through_a_later_raise(
    fault: Any,
    message: str,
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The session file and the state file both differ, and the stat of the
    state's temporary file after them raises, for EMFILE, ENFILE, a raised EIO,
    or a bug. Verify still fails with `verify_mismatch` naming the session file,
    read first, with the raise after it."""
    home = harness(tmp_path)
    run_turns(home)
    fault(tmp_path)
    stats = fail_on_call(monkeypatch, prism_bench.scenarios.home, "stat_size", 1, kind)

    got = verified(home, 4)

    assert got is not None
    lead, later = got[1].split("; rank 0 ", 1)
    assert (got[0], lead, stats) == (
        "verify_mismatch",
        message.format(root=tmp_path),
        [f"{tmp_path}/agent3/state.json.tmp"],
    )
    assert later.startswith(later_words(kind, stats[0])), later


@pytest.mark.parametrize("kind", LATER)
def test_verify_keeps_a_judged_hook_through_a_later_raise(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hook judged wrong during its turn still fails the run with
    `verify_mismatch` naming it when verify's stat then raises."""
    home = harness(tmp_path, per_call=0, every=0, hooks=1)

    def wrong(stdin: bytes) -> Any:
        if json.loads(stdin)["t"] == 1:
            return SimpleNamespace(stdout=b"0 0 0\n")
        return hook(stdin)

    stats = fail_on_call(monkeypatch, prism_bench.scenarios.home, "stat_size", 1, kind)

    def turns_then_verify(check: Check) -> None:
        run_turns(home, run_hook=wrong, check=check)
        home.verify(check, 4, "verify")

    got = judged(turns_then_verify)

    assert got is not None
    lead, later = got.message.split("; rank 0 ", 1)
    assert got.kind is ErrorKind.VERIFY_MISMATCH
    assert lead.startswith("agent 3 turn 1 call 0 hook 0: printed"), lead
    assert later.startswith(later_words(kind, stats[0])), later


@pytest.mark.parametrize(
    ("fault", "helper", "kind", "want"),
    [
        pytest.param(None, "stat_size", "none", None, id="healthy"),
        *(
            pytest.param(
                None, "stat_size", kind, ("scenario_error", words), id=f"stat-{kind}"
            )
            for kind, words in [
                ("EMFILE", "raised EMFILE"),
                ("ENFILE", "raised ENFILE"),
                ("EIO", "Input/output error"),
                ("bug", "bug while reading"),
            ]
        ),
        pytest.param(
            stale_state,
            "stat_size",
            "none",
            ("verify_mismatch", "state.json is not version 2 of the state"),
            id="stale",
        ),
        pytest.param(
            drop_last_record,
            "read_whole_and_close",
            "fault",
            ("verify_mismatch", "12 written; verify faults: read EIO 1"),
            id="stale-then-fault",
        ),
        pytest.param(
            None,
            "read_whole_and_close",
            "fault",
            ("scenario_error", "verify faults: read EIO 1"),
            id="fault",
        ),
    ],
)
def test_verify_outcome_without_a_mismatch_and_a_raise(
    fault: Any,
    helper: str,
    kind: str,
    want: tuple[str, str] | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A healthy home passes, a raise of the stat with nothing differing fails
    with that error's words, a stale state file alone fails with
    `verify_mismatch`, and a read of the state file that returns its EIO counts
    as a verify fault, after the mismatch when the session file differs."""
    home = harness(tmp_path)
    run_turns(home)
    if fault is not None:
        fault(tmp_path)
    module = prism_bench.scenarios.home
    n = 0 if kind == "none" else 1 if helper == "stat_size" else 2
    fail_on_call(monkeypatch, module, helper, n, kind)

    got = verified(home, 4)

    if want is None:
        assert got is None
        return
    assert got is not None
    assert (got[0], want[1] in got[1]) == (want[0], True), got
