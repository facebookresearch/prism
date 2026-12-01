# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The independent rename race tool of `tools/xcheck/rename_race.c` and its bash
variant `tools/xcheck/rename_race.sh`, run as processes on a local directory, where
a rename over a name never leaves it missing. Its own `gap` writer and the shim's
`rename` mode must make readers miss the name. Skips off Linux or without cc."""

import contextlib
import errno
import fcntl
import json
import os
import platform
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import time
from array import array
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from support.ranks import HANG_S
from support.signals import default_stops

from prism_bench.scenarios.coord import mount_class
from prism_bench.storage.posix import target_info

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform != "linux", reason="needs Linux"),
]

XCHECK = Path(__file__).resolve().parents[2] / "tools" / "xcheck"
SHIM = XCHECK.parent / "negative_controls" / "shim.c"
SH = ["bash", str(XCHECK / "rename_race.sh")]
MANY = str(10**9)
SHIM_WRITER_S = 3 * HANG_S
"""The `--seconds` of each shim test's writer, which the test stops with SIGTERM.
It outlasts the test's reader waits, at most two of HANG_S each."""


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """`rename_race` and the negative-control shim, built with cc."""
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("needs cc")
    out = tmp_path_factory.mktemp("rename_race")
    tool, shim = out / "rename_race", out / "shim.so"
    cflags = ["-O2", "-Wall", "-Wextra", "-Werror"]
    subprocess.run([cc, *cflags, "-o", tool, XCHECK / "rename_race.c"], check=True)
    subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", "-o", shim, SHIM, "-ldl"], check=True
    )
    return {"tool": tool, "shim": shim}


@pytest.fixture
def local_dir(tmp_path: Path) -> Path:
    """`tmp_path` without symlinks, which the shim's root must match, on a `local`
    mount, whose rename replaces a name atomically."""
    if mount_class(target_info(str(tmp_path)).fs_type) != "local":
        pytest.skip("needs a local filesystem")
    return tmp_path.resolve()


_STARTED: list[subprocess.Popen[str]] = []
"""Each process `_start` started in the current test, which `reaped` ends."""


@pytest.fixture(autouse=True)
def reaped() -> Iterator[None]:
    """After each test, kill the session of each process it started that is still
    unreaped, its children included, such as a stand-in `sleep` that holds its
    output open, so a test that fails before it stops a tool leaves no process
    behind."""
    yield
    while _STARTED:
        proc = _STARTED.pop()
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate(timeout=HANG_S)


def _start(argv: list[Any], env: dict[str, str] | None = None) -> subprocess.Popen[str]:
    """Start `argv` in a session of its own, which `reaped` ends after the test."""
    proc = subprocess.Popen(
        [str(a) for a in argv],
        env={**os.environ, **(env or {})},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        preexec_fn=default_stops,  # noqa: PLW1509, the hook takes no lock
    )
    _STARTED.append(proc)
    return proc


def _limited(limit: str, argv: list[Any]) -> subprocess.Popen[str]:
    """Start `argv` in place of a bash that first runs `limit`, such as `ulimit -n
    16`."""
    return _start(["bash", "-c", f'{limit}; exec "$@"', "bash", *argv])


def _doc(proc: subprocess.Popen[str]) -> dict[str, Any]:
    out, err = proc.communicate(timeout=HANG_S)
    assert proc.returncode == 0, err
    doc: dict[str, Any] = json.loads(out, object_pairs_hook=_unique)
    return doc


def _until_error(start: Callable[[], subprocess.Popen[str]]) -> dict[str, Any]:
    deadline = time.monotonic() + HANG_S
    while True:
        doc = _doc(start())
        if doc["errors"]:
            return doc
        assert time.monotonic() < deadline, "no run of the reader counted an error"


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    assert len(set(keys)) == len(keys), f"repeated keys in {keys}"
    return dict(pairs)


def _run(argv: list[Any]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(a) for a in argv],
        capture_output=True,
        text=True,
        check=False,
        timeout=HANG_S,
    )


def _version(path: Path, version: int) -> int:
    """Write version `version` of a 4096-byte file as the C writer does, and return
    its inode."""
    path.write_bytes(struct.pack("<QQ", version, 0) + bytes(4096 - 16))
    return path.stat().st_ino


def _until(done: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + HANG_S
    while not done():
        assert time.monotonic() < deadline, what
        time.sleep(0.001)


def _wait_for(path: Path) -> None:
    _until(path.exists, f"{path} never appeared")


def _links(proc: subprocess.Popen[str]) -> set[str]:
    """The paths that the descriptors of `proc` name."""
    out = set()
    for fd in Path(f"/proc/{proc.pid}/fd").iterdir():
        # A descriptor of the lookup in flight can close before its readlink.
        with contextlib.suppress(FileNotFoundError):
            out.add(os.readlink(fd))
    return out


@pytest.fixture
def pause() -> Iterator[Callable[[Path], int]]:
    """Make each FIFO a `--pause-fifo` names and return a descriptor of it that the
    test holds read-write, so a byte written while the tool has the FIFO closed
    between its polls stays in it. The descriptors close after the test."""
    fds: list[int] = []

    def make(path: Path) -> int:
        os.mkfifo(path)
        fds.append(os.open(path, os.O_RDWR))
        return fds[-1]

    yield make
    for fd in fds:
        os.close(fd)


def _step(fd: int, n: int, proc: subprocess.Popen[str]) -> None:
    """Give `proc`, a tool that waits on the FIFO of `fd`, `n` bytes, one at a time,
    each once it took the one before, and return once it took the last. Each byte
    lets a reader make one lookup, so after two the first lookup has ended. A tool
    that has ended takes no byte, which fails at once."""
    for _ in range(n):
        os.write(fd, b".")
        _until(
            lambda: _unread(fd) == 0 or proc.poll() is not None,
            "the tool never took its byte",
        )
        assert _unread(fd) == 0, f"the tool ended with {proc.returncode} untaken"


def _unread(fd: int) -> int:
    """The bytes in the FIFO of `fd` that no one has read yet (FIONREAD, pipe(7))."""
    got = array("i", [0])
    fcntl.ioctl(fd, termios.FIONREAD, got)
    return got[0]


def _reader(
    built: dict[str, Path], d: Path, syscall: str, *args: Any
) -> subprocess.Popen[str]:
    return _start(
        [built["tool"], "--role", "reader", "--dir", d, "--syscall", syscall, *args]
    )


def _writer(built: dict[str, Path], d: Path, *args: Any) -> subprocess.Popen[str]:
    return _start([built["tool"], "--role", "writer", "--dir", d, *args])


READER = ["--role", "reader", "--dir", "{dir}"]
WRITER = ["--role", "writer", "--dir", "{dir}"]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "--role must be writer or reader"),
        (["--role", "nobody"], "--role must be writer or reader"),
        (["--role"], "--role needs a value"),
        (["--bogus", "1"], "unknown option --bogus"),
        (["--errname", "x"], "--errname needs an integer"),
        (
            ["--role", "reader", "--dir", "."],
            "--dir must be an existing absolute directory",
        ),
        (
            ["--role", "reader", "--dir", "{dir}/f"],
            "--dir must be an existing absolute directory",
        ),
        ([*READER, "--name", "a/b"], "--name must be a file name without /"),
        ([*READER, "--name", ""], "--name must be a file name without /"),
        (
            [*READER, "--label", "a b"],
            "--label must hold only letters, digits, '.', '_', or '-'",
        ),
        ([*READER, "--seconds", "0"], "--seconds must be above 0 and below 1e9"),
        ([*READER, "--seconds", "x"], "--seconds must be above 0 and below 1e9"),
        ([*READER, "--seconds", "1e9"], "--seconds must be above 0 and below 1e9"),
        ([*READER, "--seconds", "inf"], "--seconds must be above 0 and below 1e9"),
        ([*READER, "--seconds", "1x"], "--seconds must be above 0 and below 1e9"),
        ([*READER, "--lookups", "0"], "--lookups must be above 0"),
        ([*READER, "--lookups", "5x"], "--lookups must be above 0"),
        ([*READER, "--lookups", "9" * 20], "--lookups must be above 0"),
        ([*WRITER, "--renames", "0"], "--renames must be above 0"),
        ([*WRITER, "--renames", "5x"], "--renames must be above 0"),
        ([*WRITER, "--renames", "9" * 20], "--renames must be above 0"),
        ([*WRITER, "--interval-us", "-1"], "--interval-us must be 0 or more"),
        ([*WRITER, "--interval-us", ""], "--interval-us must be 0 or more"),
        (["--errname", "5x"], "--errname needs an integer"),
        ([*READER, "--size", "15"], "--size must be at least 16, the header's bytes"),
        ([*WRITER, "--writer-mode", "fast"], "--writer-mode must be rename or gap"),
        ([*READER, "--syscall", "write"], "--syscall must be stat, open, or read"),
        ([*READER, "--hold"], "--hold needs --syscall open or read for a reader"),
    ],
)
def test_rename_race_usage(
    built: dict[str, Path], tmp_path: Path, args: list[str], message: str
) -> None:
    """Each bad argument exits 2 with its message and prints no document."""
    (tmp_path / "f").touch()
    proc = _run([built["tool"], *(a.format(dir=tmp_path) for a in args)])
    assert (proc.returncode, proc.stdout, proc.stderr) == (
        2,
        "",
        f"rename_race: {message}\n",
    )


@pytest.mark.parametrize(
    ("number", "name"),
    [(2, "ENOENT"), (116, "ESTALE"), (5, "EIO"), (9999, "errno 9999")],
)
def test_rename_race_errname(built: dict[str, Path], number: int, name: str) -> None:
    """`--errname` prints the name the tool gives an errno, which the gap and shim
    runs cannot show for ESTALE, since a local mount never returns it."""
    proc = _run([built["tool"], "--errname", number])
    assert (proc.returncode, proc.stdout) == (0, f"{name}\n")


def test_rename_race_errnames_match_python(built: dict[str, Path]) -> None:
    """Every errno the tool names has Python's name, which PRISM's
    `faults.classify` gives too, and the others read `errno N`."""
    wrong = {}
    for number in range(1, 134):
        got = _run([built["tool"], "--errname", number]).stdout.strip()
        if got not in (errno.errorcode.get(number), f"errno {number}"):
            wrong[number] = got
    assert wrong == {}


def test_rename_race_setup_failure(built: dict[str, Path], tmp_path: Path) -> None:
    """A writer that cannot create its temp file exits 1 naming the call, the path,
    and the errno, and prints no document."""
    if os.geteuid() == 0:
        pytest.skip("root writes to a read-only directory")
    tmp_path.chmod(0o555)
    try:
        proc = _writer(built, tmp_path)
        out, err = proc.communicate(timeout=HANG_S)
    finally:
        tmp_path.chmod(0o755)
    assert (proc.returncode, out) == (1, "")
    assert err == f"rename_race: open of {tmp_path}/.f0.tmp.{proc.pid} raised EACCES\n"


def test_rename_race_local_negative(built: dict[str, Path], local_dir: Path) -> None:
    """On a local mount no lookup misses the name or sees a torn or older version."""
    writer = _writer(built, local_dir, "--seconds", 3)
    _wait_for(local_dir / "f0")
    readers = {
        s: _reader(built, local_dir, s, "--lookups", 50000)
        for s in ("stat", "open", "read")
    }
    docs = {s: _doc(p) for s, p in readers.items()}
    w = _doc(writer)
    head = {
        "tool": "rename_race",
        "format": 1,
        "label": "A",
        "dir_fs": target_info(str(local_dir)).fs_type,
        "size": 4096,
        "hold": False,
    }
    assert w.pop("renames") > 0 and 3 * 10**9 <= w.pop("elapsed_ns") < 60 * 10**9
    assert w == head | {
        "role": "writer",
        "mode": "rename",
        "interval_us": 0,
        "errors": {},
    }
    for s, doc in docs.items():
        del doc["elapsed_ns"]
        assert doc == head | {
            "role": "reader",
            "syscall": s,
            "lookups": 50000,
            "ok": 50000,
            "torn": 0,
            "older": 0 if s == "read" else None,
            "errors": {},
            "first": {},
        }, s


def test_rename_race_gap_positive(
    built: dict[str, Path], local_dir: Path, pause: Callable[[Path], int]
) -> None:
    """The gap writer's time without the name makes every syscall miss it, and the
    first miss's witness holds the inode or version read before and after it. Each
    process waits on a FIFO of its own, so every reader makes lookups at version
    0, in the gap, which the gap writer holds until the test lets it go on, and at
    version 1."""
    f0 = local_dir / "f0"
    _version(f0, 0)
    syscalls = ("stat", "open", "read")
    fifos = {s: pause(local_dir / f"pause-{s}") for s in syscalls}
    readers = {
        s: _reader(
            built,
            local_dir,
            s,
            *("--seconds", 60, "--lookups", MANY),
            *("--pause-fifo", local_dir / f"pause-{s}"),
        )
        for s in syscalls
    }
    gap = pause(local_dir / "pause-gap")
    for s, fd in fifos.items():
        _step(fd, 2, readers[s])
    writer = _writer(
        built,
        local_dir,
        *("--writer-mode", "gap", "--seconds", 60),
        *("--pause-fifo", local_dir / "pause-gap"),
    )
    _until(lambda: not f0.exists(), "the gap writer never removed f0")
    for s, fd in fifos.items():
        _step(fd, 2, readers[s])
    _step(gap, 1, writer)
    _wait_for(f0)
    for s, fd in fifos.items():
        _step(fd, 2, readers[s])
    for proc in (*readers.values(), writer):
        proc.send_signal(signal.SIGTERM)
    docs = {s: _doc(p) for s, p in readers.items()}
    assert _doc(writer)["errors"] == {}
    for s, key in [
        ("stat", "stat ENOENT"),
        ("open", "open ENOENT"),
        ("read", "open ENOENT"),
    ]:
        doc = docs[s]
        assert (list(doc["errors"]), list(doc["first"]), doc["torn"]) == (
            [key],
            [key],
            0,
        ), s
        assert doc["errors"][key] + doc["ok"] == doc["lookups"], s
    for s in ("stat", "open"):
        first = docs[s]["first"][f"{s} ENOENT"]
        assert first["ino_after"] not in (None, first["ino_before"]), s
        assert first["ino_before"] > 0, s
    first = docs["read"]["first"]["open ENOENT"]
    assert first["ver_after"] > first["ver_before"]


@pytest.mark.parametrize("held", [True, False], ids=["held", "unheld"])
@pytest.mark.parametrize("role", ["reader", "writer"])
def test_rename_race_pause_ends_at_seconds(
    built: dict[str, Path],
    local_dir: Path,
    pause: Callable[[Path], int],
    role: str,
    held: bool,
) -> None:
    """A tool that waits on its `--pause-fifo` for a byte that never comes ends
    once `--seconds` pass, as its loop does, both while the test holds the FIFO
    open and while no process holds it open for writing, so that each read finds
    EOF. The reader makes no lookup, and the writer only its first rename."""
    fifo = local_dir / "pause"
    if held:
        pause(fifo)
    else:
        os.mkfifo(fifo)
    _version(local_dir / "f0", 1)
    timed = ("--seconds", 0.2, "--pause-fifo", fifo)
    if role == "reader":
        doc = _doc(_reader(built, local_dir, "stat", "--lookups", MANY, *timed))
        counts = {"lookups": doc["lookups"], "ok": doc["ok"]}
    else:
        doc = _doc(_writer(built, local_dir, *timed))
        counts = {"renames": doc["renames"]}
    assert counts == ({"lookups": 0, "ok": 0} if role == "reader" else {"renames": 1})
    assert 2 * 10**8 <= doc["elapsed_ns"] < 60 * 10**9


def test_rename_race_gap_waits(built: dict[str, Path]) -> None:
    """The gap writer waits 1 ms before each rename. Its 100 renames take at least
    0.1 s, even on a tmpfs, where an unlink and a rename take microseconds."""
    if not os.path.isdir("/dev/shm") or target_info("/dev/shm").fs_type != "tmpfs":
        pytest.skip("needs a tmpfs at /dev/shm")
    d = Path(tempfile.mkdtemp(dir="/dev/shm", prefix="prism-test-"))
    try:
        w = _doc(_writer(built, d, "--writer-mode", "gap", "--renames", 100))
    finally:
        shutil.rmtree(d)
    assert (w["mode"], w["dir_fs"], w["renames"], w["errors"]) == (
        "gap",
        "tmpfs",
        100,
        {},
    )
    assert 10**8 <= w["elapsed_ns"] < 60 * 10**9


@pytest.mark.parametrize("size", [10, 4097])
@pytest.mark.parametrize(
    ("syscall", "older"), [("stat", None), ("open", None), ("read", 0)]
)
def test_rename_race_torn(
    built: dict[str, Path], local_dir: Path, size: int, syscall: str, older: int | None
) -> None:
    """A lookup that sees fewer or more bytes than `--size` is torn, not ok."""
    (local_dir / "f0").write_bytes(bytes(size))
    doc = _doc(_reader(built, local_dir, syscall, "--lookups", 5))
    got = [doc[k] for k in ("lookups", "ok", "torn", "older", "errors")]
    assert got == [5, 0, 5, older, {}]


def test_rename_race_missing_name(built: dict[str, Path], tmp_path: Path) -> None:
    """A miss before any ok lookup has no inode before or after it, and `first`
    keeps the first miss of its key."""
    doc = _doc(_reader(built, tmp_path, "stat", "--lookups", 3))
    assert (doc["ok"], doc["errors"]) == (0, {"stat ENOENT": 3})
    assert doc["first"]["stat ENOENT"] | {"t_ns": 0} == {
        "lookup": 1,
        "t_ns": 0,
        "ino_before": None,
        "ino_after": None,
    }


@pytest.mark.parametrize(("existing", "version"), [(False, 2), (True, 1)])
def test_rename_race_writer_versions(
    built: dict[str, Path], local_dir: Path, existing: bool, version: int
) -> None:
    """A writer's first rename in its loop puts version 1 over a name that exists,
    and version 2 over the version 1 it writes first when the name is missing. The
    header holds the writer's pid after the version, each version holds `--size`
    bytes, and the interval follows the rename."""
    if existing:
        _version(local_dir / "g1", 10**6)
    writer = _writer(
        built,
        local_dir,
        *("--name", "g1", "--label", "B-1.x", "--size", 32),
        *("--renames", 1, "--interval-us", 10**6),
    )
    w = _doc(writer)
    got = (w["label"], w["size"], w["interval_us"], w["renames"])
    assert got == ("B-1.x", 32, 10**6, 1)
    assert 10**9 <= w["elapsed_ns"] < 60 * 10**9
    data = (local_dir / "g1").read_bytes()
    assert (len(data), struct.unpack("<QQ", data[:16])) == (32, (version, writer.pid))


@pytest.mark.parametrize("slow_setup", [False, True], ids=["normal", "slow-setup"])
def test_rename_race_writer_starts_clock_after_setup(
    built: dict[str, Path], local_dir: Path, slow_setup: bool
) -> None:
    """With f0 missing, the writer makes three path calls before its loop: stat,
    open, and rename. The knee shim delays each by 100 ms, so a 0.2 s cap that
    included their 300 ms would end before the first rename."""
    env = None
    if slow_setup:
        _, glibc = platform.libc_ver()
        if glibc and tuple(map(int, glibc.split(".")[:2])) < (2, 33):
            pytest.skip("the knee shim needs glibc 2.33 or later")
        env = {
            "LD_PRELOAD": str(built["shim"]),
            "PRISM_NC_MODE": "knee",
            "PRISM_NC_ROOT": str(local_dir),
            "PRISM_NC_KNEE_K": "0",
            "PRISM_NC_KNEE_US": "100000",
            "PRISM_NC_KNEE_FILE": str(local_dir / "counts"),
        }
    doc = _doc(
        _start(
            [
                built["tool"],
                "--role",
                "writer",
                "--dir",
                local_dir,
                "--seconds",
                0.2,
                "--renames",
                1,
            ],
            env,
        )
    )
    assert (doc["renames"], doc["errors"]) == (1, {})


def test_rename_race_older(
    built: dict[str, Path], local_dir: Path, pause: Callable[[Path], int]
) -> None:
    """A read of a version below the highest the reader has read is older. Here a
    writer starts on a name that holds version 1000000 and puts its own versions,
    which count from 1, at the name, the stale file that the README tells a run to
    avoid, since a local mount gives no other way to make the versions fall. The
    reader and the writer wait on FIFOs of their own, so the reader makes lookups
    at version 1000000 and then at the writer's version 1, which the writer holds
    after its first rename."""
    f0 = local_dir / "f0"
    _version(f0, 10**6)
    lookups = pause(local_dir / "pause-reader")
    pause(local_dir / "pause-writer")
    reader = _reader(
        built,
        local_dir,
        "read",
        *("--seconds", 60, "--lookups", MANY),
        *("--pause-fifo", local_dir / "pause-reader"),
    )
    _step(lookups, 2, reader)
    writer = _writer(
        built,
        local_dir,
        *("--seconds", 60, "--pause-fifo", local_dir / "pause-writer"),
    )
    _until(lambda: f0.read_bytes()[:8] == struct.pack("<Q", 1), "no version 1")
    _step(lookups, 2, reader)
    for proc in (reader, writer):
        proc.send_signal(signal.SIGTERM)
    doc = _doc(reader)
    assert _doc(writer)["renames"] > 0
    assert (doc["torn"], doc["errors"]) == (0, {})
    assert doc["ok"] >= 1 and doc["older"] >= 1
    assert doc["ok"] + doc["older"] == doc["lookups"]


def test_rename_race_first_per_key(
    built: dict[str, Path], local_dir: Path, pause: Callable[[Path], int]
) -> None:
    """Each error key keeps the witness of its own first failure: opens that miss
    the name before any ok read, then reads of a directory put at the name between
    versions 1 and 2. The reader waits on a FIFO, so it makes lookups in each
    state of the name: absent, version 1, a directory, and version 2."""
    f0, new = local_dir / "f0", local_dir / "new"
    lookups = pause(local_dir / "pause")
    reader = _reader(
        built,
        local_dir,
        "read",
        *("--seconds", 60, "--lookups", MANY, "--pause-fifo", local_dir / "pause"),
    )
    _step(lookups, 2, reader)
    _version(new, 1)
    new.replace(f0)
    _step(lookups, 2, reader)
    f0.unlink()
    f0.mkdir()
    _step(lookups, 2, reader)
    f0.rmdir()
    _version(new, 2)
    new.replace(f0)
    _step(lookups, 2, reader)
    reader.send_signal(signal.SIGTERM)
    doc = _doc(reader)
    assert list(doc["errors"]) == ["open ENOENT", "read EISDIR"]
    missed, isdir = doc["first"]["open ENOENT"], doc["first"]["read EISDIR"]
    assert missed | {"t_ns": 0} == {
        "lookup": 1,
        "t_ns": 0,
        "ver_before": None,
        "ver_after": 1,
    }
    assert (isdir["ver_before"], isdir["ver_after"]) == (1, 2)
    assert (missed["t_ns"] < isdir["t_ns"], isdir["lookup"] > 1) == (True, True)


def test_rename_race_inode_order(built: dict[str, Path], local_dir: Path) -> None:
    """A stat or open lookup never counts older, even when the name's inode number
    falls, since inode numbers carry no order."""
    a, b = local_dir / "a", local_dir / "b"
    by_ino = {_version(a, 1): a, _version(b, 1): b}
    low, high = by_ino[min(by_ino)], by_ino[max(by_ino)]
    high.replace(local_dir / "f0")
    readers = {
        s: _reader(built, local_dir, s, "--seconds", 1, "--lookups", MANY)
        for s in ("stat", "open")
    }
    time.sleep(0.3)
    low.replace(local_dir / "f0")
    for s, reader in readers.items():
        doc = _doc(reader)
        assert (doc["ok"], doc["older"]) == (doc["lookups"], None), s


def test_rename_race_unknown_fs(built: dict[str, Path]) -> None:
    """A filesystem whose magic number the tool does not know is named by the
    number, here /proc's."""
    doc = _doc(_reader(built, Path("/proc"), "stat", "--lookups", 1))
    assert (doc["dir_fs"], doc["errors"]) == ("0x9fa0", {"stat ENOENT": 1})


def test_rename_race_writer_sigint(built: dict[str, Path], local_dir: Path) -> None:
    """SIGINT ends a writer's loop, and it prints its document and exits 0."""
    writer = _writer(built, local_dir, "--seconds", 60)
    _wait_for(local_dir / "f0")
    writer.send_signal(signal.SIGINT)
    assert _doc(writer)["role"] == "writer"


def test_rename_race_writer_rename_error(
    built: dict[str, Path], local_dir: Path
) -> None:
    """A rename or a gap's unlink that fails, here at a directory at the name,
    counts under its call and not as a rename: by its name in the C writer, and as
    `rename other` and `unlink other` in the bash writer, whose `mv -T` never moves
    the file into the directory and whose gap goes on after its rm fails."""
    (local_dir / "f0").mkdir()
    once = ("--renames", 1)
    c = _doc(_writer(built, local_dir, *once))
    gap = _doc(_writer(built, local_dir, "--writer-mode", "gap", *once))
    sh = _doc(_start([*SH, "writer", local_dir, 60, 0, "rename", 1]))
    sh_gap = _doc(_start([*SH, "writer", local_dir, 60, 0, "gap", 1]))
    assert (c["renames"], c["errors"]) == (0, {"rename EISDIR": 1})
    assert (gap["renames"], gap["errors"]) == (
        0,
        {"rename EISDIR": 1, "unlink EISDIR": 1},
    )
    assert (sh["renames"], sh["errors"]) == (0, {"rename other": 1})
    assert (sh_gap["renames"], sh_gap["errors"]) == (
        0,
        {"rename other": 1, "unlink other": 1},
    )
    assert list((local_dir / "f0").iterdir()) == []


def test_rename_race_write_failure(built: dict[str, Path], local_dir: Path) -> None:
    """A writer whose write of its temp file fails, here at a file size limit of
    1 KiB after a short write, exits 1 naming the write."""
    proc = _limited(
        "ulimit -f 1; trap '' XFSZ",
        [built["tool"], "--role", "writer", "--dir", local_dir],
    )
    out, err = proc.communicate(timeout=HANG_S)
    tmp = local_dir / f".f0.tmp.{proc.pid}"
    assert (proc.returncode, out, tmp.stat().st_size) == (1, "", 1024)
    assert err == f"rename_race: write of {tmp} raised EFBIG\n"


@pytest.mark.parametrize("interval_us", [0, 250000], ids=["fast", "slowed"])
def test_rename_race_hold_closes(
    built: dict[str, Path], local_dir: Path, interval_us: int
) -> None:
    """A holding writer closes each held descriptor after its rename, and a holding
    reader once it holds the next, so more renames or opens than their 8 allowed
    descriptors all succeed."""
    hold = [built["tool"], "--dir", local_dir, "--hold"]
    writer = [*hold, "--role", "writer", "--renames", 20, "--seconds", 60]
    w = _doc(_limited("ulimit -n 8", [*writer, "--interval-us", interval_us]))
    reader = [*hold, "--role", "reader", "--syscall", "open", "--lookups", 100]
    r = _doc(_limited("ulimit -n 8", reader))
    assert (w["errors"], r["errors"], r["ok"]) == ({}, {}, 100)
    assert w["renames"] == 20


@pytest.mark.parametrize(
    ("chunks", "ok"), [((2048, 2048), 1), ((4096, 1), 0)], ids=["whole", "long"]
)
def test_rename_race_short_reads(
    built: dict[str, Path], tmp_path: Path, chunks: tuple[int, int], ok: int
) -> None:
    """A read lookup reads until the end of the file or one byte past `--size`, so
    a file that arrives in short reads, here through a FIFO, is ok only when it
    holds `--size` bytes."""
    os.mkfifo(tmp_path / "f0")
    reader = _reader(built, tmp_path, "read", "--lookups", 1)
    with (tmp_path / "f0").open("wb", buffering=0) as fifo:
        for chunk in chunks:
            fifo.write(bytes(chunk))
            time.sleep(0.2)
    doc = _doc(reader)
    assert (doc["ok"], doc["torn"], doc["errors"]) == (ok, 1 - ok, {})


def test_rename_race_reader_hold(
    built: dict[str, Path], local_dir: Path, pause: Callable[[Path], int]
) -> None:
    """A holding reader keeps its last descriptor of the name after the name is
    gone, and SIGTERM still ends it with its document. The reader waits on a FIFO,
    so it makes lookups while the name is there and then after it is gone."""
    f0 = local_dir / "f0"
    ino = _version(f0, 1)
    lookups = pause(local_dir / "pause")
    reader = _reader(
        built,
        local_dir,
        "open",
        "--hold",
        *("--seconds", 60, "--lookups", MANY, "--pause-fifo", local_dir / "pause"),
    )
    _step(lookups, 2, reader)
    f0.unlink()
    _step(lookups, 2, reader)
    assert f"{f0} (deleted)" in _links(reader)
    reader.send_signal(signal.SIGTERM)
    doc = _doc(reader)
    assert (doc["hold"], list(doc["errors"])) == (True, ["open ENOENT"])
    assert doc["first"]["open ENOENT"] | {"t_ns": 0} == {
        "lookup": doc["ok"] + 1,
        "t_ns": 0,
        "ino_before": ino,
        "ino_after": None,
    }


def test_rename_race_writer_hold(built: dict[str, Path], local_dir: Path) -> None:
    """A holding writer opens the name before each rename, so its open in a gap
    writer's gap misses. Each writer waits on its own FIFO: the holder after its
    first rename, and the gap writer in its first gap, with the name missing. The
    holder's second open falls in that gap, and its rename brings the name back
    before the gap writer goes on."""
    f0 = local_dir / "f0"
    first = _version(f0, 1)
    for fifo in ("hold", "gap"):
        os.mkfifo(local_dir / fifo)
    hold = ("--hold", "--pause-fifo", local_dir / "hold")
    procs = [_writer(built, local_dir, *hold)]
    _until(lambda: f0.stat().st_ino != first, "the holder never renamed")
    gap = ("--writer-mode", "gap", "--pause-fifo", local_dir / "gap")
    procs.append(_writer(built, local_dir, *gap))
    _until(lambda: not f0.exists(), "the gap writer never removed f0")
    (local_dir / "hold").write_bytes(b"x")
    _wait_for(f0)
    for proc in procs:
        proc.send_signal(signal.SIGTERM)
    docs = [_doc(p) for p in procs]
    assert (docs[0]["hold"], docs[0]["renames"], docs[0]["errors"]) == (
        True,
        2,
        {"hold ENOENT": 1},
    )
    assert (docs[1]["mode"], docs[1]["renames"], docs[1]["errors"]) == ("gap", 1, {})


def test_rename_race_shim_positive(built: dict[str, Path], local_dir: Path) -> None:
    """Under the shim's rename mode, which removes the target before it copies the
    new file in, a stat reader finds the name missing."""
    env = {
        "LD_PRELOAD": str(built["shim"]),
        "PRISM_NC_MODE": "rename",
        "PRISM_NC_ROOT": str(local_dir),
    }
    writer = _start(
        [
            built["tool"],
            "--role",
            "writer",
            "--dir",
            local_dir,
            "--seconds",
            SHIM_WRITER_S,
        ],
        env,
    )
    _wait_for(local_dir / "f0")
    doc = _until_error(
        lambda: _reader(built, local_dir, "stat", "--seconds", 1.5, "--lookups", MANY)
    )
    writer.send_signal(signal.SIGTERM)
    _doc(writer)
    assert doc["errors"]["stat ENOENT"] >= 1


def test_rename_race_shim_estale(built: dict[str, Path], local_dir: Path) -> None:
    """Under the shim's estale mode, which fails a read-only open with ESTALE when the
    name holds a new file, both read readers count `open ESTALE`."""
    env = {
        "LD_PRELOAD": str(built["shim"]),
        "PRISM_NC_MODE": "estale",
        "PRISM_NC_ROOT": str(local_dir),
    }
    writer = _writer(
        built, local_dir, "--seconds", SHIM_WRITER_S, "--interval-us", 1000
    )
    _wait_for(local_dir / "f0")
    docs = [
        _until_error(
            lambda: _start(
                [built["tool"], "--role", "reader", "--dir", local_dir]
                + ["--syscall", "read", "--seconds", 1.5, "--lookups", MANY],
                env,
            )
        ),
        _until_error(lambda: _start([*SH, "reader", local_dir, 20000, "read"], env)),
    ]
    writer.send_signal(signal.SIGTERM)
    _doc(writer)
    for doc in docs:
        assert list(doc["errors"]) == ["open ESTALE"], doc["tool"]


def test_rename_race_open_other(built: dict[str, Path], tmp_path: Path) -> None:
    """An open that fails with another errno counts by its name in the C reader and
    as `open other` in the bash reader."""
    if os.geteuid() == 0:
        pytest.skip("root opens a file of mode 000")
    _version(tmp_path / "f0", 1)
    (tmp_path / "f0").chmod(0)
    c = _doc(_reader(built, tmp_path, "read", "--lookups", 3))
    sh = _doc(_start([*SH, "reader", tmp_path, 3, "read"]))
    assert (c["errors"], c["torn"]) == ({"open EACCES": 3}, 0)
    assert (sh["errors"], sh["torn"]) == ({"open other": 3}, 0)


def test_rename_race_read_error(built: dict[str, Path], tmp_path: Path) -> None:
    """A read(2) that fails after its open worked counts under `read`, by its name
    in the C reader and as `read other` in the bash reader."""
    (tmp_path / "f0").mkdir()
    c = _doc(_reader(built, tmp_path, "read", "--lookups", 3))
    sh = _doc(_start([*SH, "reader", tmp_path, 3, "read"]))
    assert (c["errors"], c["torn"]) == ({"read EISDIR": 3}, 0)
    assert (sh["errors"], sh["torn"]) == ({"read other": 3}, 0)


def test_rename_race_sh_german(tmp_path: Path) -> None:
    """The bash reader keys a failed read(2) as `read other` also where the
    caller's locale asks bash for German messages. Skips where bash prints English
    under that locale, since the run then cannot tell."""
    german = {"LC_ALL": "C.UTF-8", "LANGUAGE": "de"}
    probe = subprocess.run(
        ["bash", "-c", ": </nonexistent"],
        env={**os.environ, **german},
        capture_output=True,
        text=True,
        check=False,
    )
    if "line 1:" in probe.stderr:
        pytest.skip("bash has no German messages")
    (tmp_path / "f0").mkdir()
    sh = _doc(_start([*SH, "reader", tmp_path, 3, "read"], german))
    assert (sh["errors"], sh["torn"]) == ({"read other": 3}, 0)


@pytest.mark.parametrize(
    "args",
    [
        ["bogus", "{dir}"],
        ["reader"],
        ["reader", "{dir}/missing"],
        ["reader", "{dir}", "many"],
        ["reader", "{dir}", "10", "open"],
        ["writer", "{dir}", "1", "0", "fast"],
        ["writer", "{dir}", "x"],
        ["writer", "{dir}", "1", "x"],
        ["writer", "{dir}", "1", "0.5x"],
        *(
            ["writer", "{dir}", "1", "0", "rename", count]
            for count in ("0", "03", "x", "", "1000000000")
        ),
        ["silly", "{dir}", "1.5"],
        ["silly", "{dir}", "1", "x"],
        *(
            ["silly", "{dir}", "1", "0", count]
            for count in ("0", "03", "x", "", "1000000000")
        ),
    ],
)
def test_rename_race_sh_usage(tmp_path: Path, args: list[str]) -> None:
    """The bash variant exits 2 on each bad argument."""
    proc = _run([*SH, *(a.format(dir=tmp_path) for a in args)])
    usage = "usage: rename_race.sh writer|reader|facts|silly DIR [ARGS]\n"
    assert (proc.returncode, proc.stdout, proc.stderr) == (2, "", usage)


@pytest.mark.parametrize(
    ("mode", "errors"),
    [
        ("rename", {"stat": [], "read": []}),
        ("gap", {"stat": ["stat absent"], "read": ["open ENOENT"]}),
    ],
)
def test_rename_race_sh_negative_and_gap(
    local_dir: Path,
    tmp_path_factory: pytest.TempPathFactory,
    mode: str,
    errors: dict[str, list[str]],
) -> None:
    """The bash readers see no miss beside a renaming writer on a local mount, and
    miss in the gap writer's gap. The gap writer's first `sleep 0.001` marks that
    it waits and waits for one line from a FIFO, so the readers run while f0 is
    missing, as the C writer's --pause-fifo holds its gap, and the writer goes on
    once they are done. The test waits for that mark, not for f0, which the gap
    writer makes and removes before a poll may look. The writer runs for SECONDS,
    and each document holds its loop's time."""
    fifo = tmp_path_factory.mktemp("gap") / "go"
    os.mkfifo(fifo)
    first = f'[ -e "{fifo}.held" ] || {{ : >"{fifo}.held"; read -r _ <"{fifo}"; }}'
    env, _ = _logged_sleep(tmp_path_factory, first)
    writer = _start([*SH, "writer", local_dir, 3, 0, mode], env)
    _wait_for(Path(f"{fifo}.held") if mode == "gap" else local_dir / "f0")
    docs = {
        s: _doc(_start([*SH, "reader", local_dir, n, s]))
        for s, n in [("stat", 20000), ("read", 5000)]
    }
    if mode == "gap":
        fifo.write_text("go\n")
    w = _doc(writer)
    assert (w["format"], w["mode"]) == (1, mode)
    assert list(w) == [
        *("tool", "format", "role", "mode", "renames", "errors", "elapsed_ns")
    ]
    assert 3 * 10**9 <= w["elapsed_ns"] < 60 * 10**9
    for s, doc in docs.items():
        assert (doc["format"], list(doc["errors"])) == (1, errors[s]), s
        assert doc["ok"] + sum(doc["errors"].values()) == doc["lookups"]
        assert list(doc) == [
            *("tool", "format", "role", "syscall", "lookups", "ok", "torn", "older"),
            *("errors", "elapsed_ns"),
        ]
        # Neither reader's lookups fit in 1 ms, so a count in microseconds fails.
        assert 10**6 <= doc["elapsed_ns"] < 60 * 10**9, s
    assert (docs["read"]["torn"], docs["read"]["older"]) == (0, 0)


def _logged_sleep(
    factory: pytest.TempPathFactory, then: str = ""
) -> tuple[dict[str, str], Path]:
    """The environment of a `sleep` on PATH that only logs its arguments and runs
    the shell line `then`, and its log."""
    bin_dir = factory.mktemp("bin")
    log = bin_dir / "sleep.log"
    (bin_dir / "sleep").write_text(f'#!/bin/sh\necho "$@" >>"{log}"\n{then}\n')
    (bin_dir / "sleep").chmod(0o755)
    return {"PATH": f"{bin_dir}:{os.environ['PATH']}"}, log


@pytest.mark.parametrize(
    ("interval", "sleeps"), [("0", ["0.001"]), ("0.25", ["0.001", "0.25"])]
)
def test_rename_race_sh_gap_waits(
    local_dir: Path,
    tmp_path_factory: pytest.TempPathFactory,
    interval: str,
    sleeps: list[str],
) -> None:
    """The bash gap writer runs `sleep 0.001` between its rm and each mv, and
    `sleep INTERVAL_S` after each mv unless INTERVAL_S is 0. The n of its last
    version is its count of moves."""
    env, log = _logged_sleep(tmp_path_factory)
    writer = _start([*SH, "writer", local_dir, 60, interval, "gap", 3], env)
    w = _doc(writer)
    assert w["renames"] == 3
    assert log.read_text().splitlines() == sleeps * w["renames"]
    header = (local_dir / "f0").read_text().split("\n")[0]
    assert header == f"v{writer.pid}-{w['renames']}"


@pytest.mark.parametrize("existing", [False, True])
def test_rename_race_sh_writer_first(tmp_path: Path, existing: bool) -> None:
    """The bash writer first moves version 0 to a missing name and keeps a name
    that exists, and removes its error log when it ends."""
    d, logs = tmp_path / "d", tmp_path / "logs"
    d.mkdir()
    logs.mkdir()
    if existing:
        (d / "f0").write_text("v1-7\n")
    writer = _start([*SH, "writer", d, 0], {"TMPDIR": str(logs)})
    w = _doc(writer)
    header = (d / "f0").read_text().split("\n")[0]
    first = "v1-7" if existing else f"v{writer.pid}-0"
    assert (w["renames"], header, list(logs.iterdir())) == (0, first, [])


def test_rename_race_sh_error_keys(
    local_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """The bash read reader counts missing opens and directory reads under their
    own keys and removes each error log. The gap case of
    test_rename_race_writer_rename_error checks that errors_json keeps two keys
    separate in one document."""
    logs = tmp_path_factory.mktemp("logs")
    argv = [*SH, "reader", local_dir, 20, "read"]
    env = {"TMPDIR": str(logs)}
    doc = _doc(_start(argv, env))
    assert (doc["lookups"], doc["ok"], doc["torn"]) == (20, 0, 0)
    assert doc["errors"] == {"open ENOENT": 20}
    assert list(logs.iterdir()) == []

    (local_dir / "f0").mkdir()
    doc = _doc(_start(argv, env))
    assert (doc["lookups"], doc["ok"], doc["torn"]) == (20, 0, 0)
    assert doc["errors"] == {"read other": 20}
    assert list(logs.iterdir()) == []


@pytest.mark.parametrize(
    "content",
    [b"short\n", b"v12-3", b"v12-3x\n"],
    ids=["no-header", "no-newline", "tail"],
)
def test_rename_race_sh_torn(tmp_path: Path, content: bytes) -> None:
    """A bash read of anything but a whole header line is torn."""
    (tmp_path / "f0").write_bytes(content)
    doc = _doc(_start([*SH, "reader", tmp_path, 10, "read"]))
    assert [doc[k] for k in ("lookups", "ok", "torn", "older", "errors")] == [
        10,
        0,
        10,
        0,
        {},
    ]


def test_rename_race_sh_older(local_dir: Path) -> None:
    """A bash read of a version below the highest read so far is older. The first
    lookup reads version 1000000 from a FIFO at f0, and the later ones read version
    5 from the file that replaced it."""
    f0 = local_dir / "f0"
    os.mkfifo(f0)
    new = local_dir / "new"
    new.write_text("v1-5\n")
    reader = _start([*SH, "reader", local_dir, 20, "read"])
    deadline = time.monotonic() + HANG_S
    while True:
        try:
            fd = os.open(f0, os.O_WRONLY | os.O_NONBLOCK)
            break
        except OSError as exc:
            if exc.errno != errno.ENXIO:
                raise
            assert time.monotonic() < deadline, "the reader never opened f0"
            time.sleep(0.001)
    try:
        os.replace(new, f0)
        os.write(fd, b"v1-1000000\n")
    finally:
        os.close(fd)
    doc = _doc(reader)
    assert (doc["lookups"], doc["ok"], doc["older"]) == (20, 1, 19)
    assert (doc["torn"], doc["errors"]) == (0, {})


def _module(name: str, field: str) -> str | None:
    path = Path("/sys/module") / name / field
    return path.read_text().strip() if path.exists() else None


def test_rename_race_sh_facts_local(tmp_path: Path) -> None:
    """facts reads this host's kernel, mount, and modules, with null for the Lustre
    and NFS counters of a mount that has none."""
    info = target_info(str(tmp_path))
    doc = _doc(_start([*SH, "facts", tmp_path]))
    modules = {
        m: {"version": _module(m, "version"), "srcversion": _module(m, "srcversion")}
        for m in ("nfs", "nfsv4", "lustre")
    }
    assert doc == doc | {
        "role": "facts",
        "kernel": os.uname().release,
        "fs_type": info.fs_type,
        "lustre_version": None,
        "modules": modules,
        "ldlm": None,
        "nfs_ops": None,
    }
    assert set(doc["mount_options"].split(",")) == {
        k if v == "" else f"{k}={v}" for k, v in info.mount_options.items()
    }


MOUNTSTATS = """device /dev/sda1 mounted on / with fstype ext4
device old:/x mounted on {mp} with fstype nfs4 statvers=1.1
\tper-op statistics
\t      LOOKUP: 1 1 0 1 1 0 1 1 0
device server:/export mounted on {mp} with fstype nfs4 statvers=1.1
\topts:\trw,vers=4.1
\tper-op statistics
\t        NULL: 0 0 0 0 0 0 0 0
\t        READ: 5 5 0 100 200 0 1 2 0
\t      LOOKUP: 12 12 0 1200 2400 0 3 4 0
\t     GETATTR: 30 30 0 1 1 0 1 1 0
\t      RENAME: 7 7 0 1 1 0 1 1 0
\t        OPEN: 9 9 0 1 1 0 1 1 0
\t       CLOSE: 8 8 0 1 1 0 1 1 0
device other:/x mounted on /other with fstype nfs4 statvers=1.1
\tper-op statistics
\t      LOOKUP: 99 99 0 1 1 0 1 1 0
device inner:/y mounted on {mp}/su with fstype nfs4 statvers=1.1
\tper-op statistics
\t      LOOKUP: 77 77 0 1 1 0 1 1 0
"""

NFS_FACTS = {
    "fs_type": "nfs4",
    "mount_options": "rw,relatime,rw,vers=4.1",
    "lustre_version": None,
    "modules": {
        "nfs": {"version": None, "srcversion": "A1B2"},
        "nfsv4": {"version": None, "srcversion": "C3D4"},
        "lustre": {"version": None, "srcversion": None},
    },
    "ldlm": None,
    "nfs_ops": {"LOOKUP": 12, "GETATTR": 30, "RENAME": 7, "OPEN": 9, "CLOSE": 8},
}

LUSTRE_FACTS = {
    "fs_type": "lustre",
    "mount_options": "rw,relatime,rw,flock",
    "lustre_version": "2.15.4",
    "modules": {
        "nfs": {"version": None, "srcversion": None},
        "nfsv4": {"version": None, "srcversion": None},
        "lustre": {"version": "2.15.4", "srcversion": "E5F6"},
    },
    "ldlm": {
        "fsx-MDT0000-mdc-ffff8881": {"lock_count": 5, "lru_size": 100},
        "fsx-OST0001-osc-ffff8882": {"lock_count": 2, "lru_size": 50},
        "fsx-OST0002-osc-ffff8885": {"lock_count": 0, "lru_size": None},
    },
    "nfs_ops": None,
}


NFS_MODULES = {
    "sys/module/nfs/srcversion": "A1B2\n",
    "sys/module/nfsv4/srcversion": "C3D4\n",
}


@pytest.mark.parametrize(
    ("mount", "files", "expected"),
    [
        (
            "nfs4 server:/export rw,vers=4.1",
            {"proc/self/mountstats": MOUNTSTATS, **NFS_MODULES},
            NFS_FACTS,
        ),
        (
            "nfs server:/export rw,vers=3",
            {
                "proc/self/mountstats": "device /dev/sda1 mounted on / with fstype ext4\n",
                **NFS_MODULES,
            },
            NFS_FACTS
            | {"fs_type": "nfs", "mount_options": "rw,relatime,rw,vers=3"}
            | {"nfs_ops": {}},
        ),
        (
            "lustre 10.0.0.1@o2ib:/fsx/sub rw,flock",
            {
                "sys/fs/lustre/version": "2.15.4\n",
                "sys/module/lustre/version": "2.15.4\n",
                "sys/module/lustre/srcversion": "E5F6\n",
                "sys/fs/lustre/ldlm/namespaces/fsx-MDT0000-mdc-ffff8881/lock_count": "5\n",
                "sys/fs/lustre/ldlm/namespaces/fsx-MDT0000-mdc-ffff8881/lru_size": "100\n",
                "sys/fs/lustre/ldlm/namespaces/fsx-OST0001-osc-ffff8882/lock_count": "2\n",
                "sys/fs/lustre/ldlm/namespaces/fsx-OST0001-osc-ffff8882/lru_size": "50\n",
                "sys/fs/lustre/ldlm/namespaces/fsx-OST0002-osc-ffff8885/lock_count": "0\n",
                "sys/fs/lustre/ldlm/namespaces/fsxx-MDT0000-mdc-ffff8883/lock_count": "7\n",
                "sys/fs/lustre/ldlm/namespaces/fsy-MDT0000-mdc-ffff8884/lock_count": "9\n",
            },
            LUSTRE_FACTS,
        ),
    ],
    ids=["nfs4", "nfs", "lustre"],
)
def test_rename_race_sh_facts_clients(
    tmp_path: Path, mount: str, files: dict[str, str], expected: dict[str, Any]
) -> None:
    """facts takes DIR's mount as the last of the longest mount points that hold
    DIR, the NFS op counts of the last block of that mount point, or none when it
    has no block, and the lock namespaces of its Lustre filesystem only. It reads
    the space of a mount point that both files write as `\\040`, and escapes quotes
    and backslashes in the text it prints."""
    mp = tmp_path / "m nt"
    (mp / "sub").mkdir(parents=True)
    esc = str(mp).replace(" ", "\\040")
    root = tmp_path / "root"
    mountinfo = (
        "22 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw\n"
        f"39 22 0:39 / {esc} rw,relatime shared:4 master:1 - autofs systemd-1 rw\n"
        f"40 39 0:40 / {esc} rw,relatime - {mount}\n"
        f"41 22 0:41 / {tmp_path} rw shared:3 - tmpfs tmpfs rw\n"
        f"42 40 0:42 / {esc}/su rw shared:5 - tmpfs tmpfs rw\n"
    )
    files = {
        "proc/self/mountinfo": mountinfo,
        "proc/sys/kernel/osrelease": '6.1.0-"t"\\x\n',
        **files,
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text.format(mp=esc))
    for d in (mp, mp / "sub"):
        proc = _start([*SH, "facts", d], {"RENAME_RACE_ROOT": str(root)})
        assert _doc(proc) == {
            "tool": "rename_race.sh",
            "format": 1,
            "role": "facts",
            "kernel": '6.1.0-"t"\\x',
            **expected,
        }, d


@pytest.mark.parametrize(
    ("names", "expected"), [([], (1, 0, 0)), ([".nfs01", ".nfs02"], (1, 1, 2))]
)
def test_rename_race_sh_silly(
    tmp_path: Path, names: list[str], expected: tuple[int, ...]
) -> None:
    """silly counts the .nfs names of DIR in each sample, here the one sample of a
    zero-second run."""
    for name in [*names, "f0"]:
        (tmp_path / name).touch()
    doc = _doc(_start([*SH, "silly", tmp_path, 0]))
    assert doc["format"] == 1
    assert (doc["samples"], doc["samples_with_silly"], doc["max_silly"]) == expected


def test_rename_race_sh_silly_most(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """silly sleeps PERIOD_S between samples and reports the most .nfs names any
    sample held, here the first, before the stand-in sleep removes them."""
    for name in (".nfs01", ".nfs02"):
        (tmp_path / name).touch()
    env, log = _logged_sleep(tmp_path_factory, f'rm -f "{tmp_path}"/.nfs*')
    doc = _doc(_start([*SH, "silly", tmp_path, 60, 0.07, 3], env))
    assert doc["samples"] == 3
    assert (doc["samples_with_silly"], doc["max_silly"]) == (1, 2)
    assert log.read_text().splitlines() == ["0.07", "0.07"]
