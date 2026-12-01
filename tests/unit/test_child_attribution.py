# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`run_child` on real children: it returns a child whose exit code it expects,
raises on any other with the code, the codes it expected, and the last 20 lines of
stderr, keeps at most 4,096 characters of them, reaps the child once with wait4(2)
and reports the CPU the kernel charged it, and counts the pipe bytes and the read
and write calls the rank made for it, one read(2) per stat file, when asked
reads the child's run-queue wait before the reap, and says whether the child's
group was still live when the wait for the group ended. `ChildTally` sums the
children of a phase and counts a failed one before the failure is raised, and
`finish` gives the children's CPU, exits, and IO, the rise of the rank's
/proc/self/io less the rank's own reads and writes, exact to the byte and call."""

import errno
import gc
import os
import re
import resource
import signal
import subprocess
import sys
import warnings
from contextlib import nullcontext, suppress
from pathlib import Path
from types import SimpleNamespace

import pytest

from prism_bench.errors import ErrorKind, ScenarioError
from prism_bench.record import ChildIo, ChildRecord
from prism_bench.scenarios import child
from prism_bench.scenarios.child import ChildTally, ProcCpu, run_child
from prism_bench.storage.clientstats import read_proc_io

ENV = {"PATH": os.environ["PATH"]}
PY = [sys.executable, "-I", "-S", "-c"]


@pytest.fixture(autouse=True)
def no_child_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PRISM_CHILD_GROUPS", raising=False)


@pytest.fixture
def stat_reads(monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    """The lines that `child._read_proc` returns from here on, in order."""
    read_proc, seen = child._read_proc, []

    def counted(path: str, size: int = 4096) -> bytes:
        seen.append(stat := read_proc(path, size))
        return stat

    monkeypatch.setattr(child, "_read_proc", counted)
    return seen


_FIO_ENTRY = b"PRISM_FIO_RUN=tag"


def _fio_stat(state: str, start: int) -> bytes:
    fields = [state] + ["0"] * 16 + ["1", "0", str(start)]
    return f"123 (fio) {' '.join(fields)}\n".encode()


def _script_kill_environ(
    monkeypatch: pytest.MonkeyPatch,
    scans: list[tuple[bytes | OSError, bytes | OSError]],
) -> tuple[bool, list[tuple[int, int]], list[tuple[int, str]]]:
    """Run `child._kill_environ` over one PID's stat and environ as of each
    /proc scan."""
    uid = os.getuid()
    scan = 0
    kills: list[tuple[int, int]] = []
    reads: list[tuple[int, str]] = []

    def listdir(path: str) -> list[str]:
        nonlocal scan
        assert path == "/proc"
        scan += 1
        reads.append((scan, "listdir"))
        return ["123"] if scan <= len(scans) else []

    def stat(path: str) -> SimpleNamespace:
        assert path == "/proc/123"
        return SimpleNamespace(st_uid=uid)

    def read_proc(path: str, size: int = 4096) -> bytes:
        directory, name = path.rsplit("/", 1)
        assert directory == "/proc/123" and name in ("stat", "environ")
        assert size == (4096 if name == "stat" else -1)
        reads.append((scan, name))
        if scan > len(scans):
            raise FileNotFoundError(errno.ENOENT, "gone")
        stat_line, environ = scans[scan - 1]
        value = stat_line if name == "stat" else environ
        if isinstance(value, OSError):
            raise value
        return value

    with monkeypatch.context() as patch:
        patch.setattr(os, "listdir", listdir)
        patch.setattr(os, "stat", stat)
        patch.setattr(child, "_read_proc", read_proc)
        patch.setattr(os, "kill", lambda pid, sig: kills.append((pid, sig)))
        found = child._kill_environ(_FIO_ENTRY, 5)
    return found, kills, reads


def test_kill_environ_waits_for_a_killed_pid_whose_environ_reads_eacces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    denied = PermissionError(errno.EACCES, "environ is unreadable")
    found, kills, reads = _script_kill_environ(
        monkeypatch,
        [
            (_fio_stat("S", 100), _FIO_ENTRY + b"\0"),
            (_fio_stat("D", 100), denied),
            (_fio_stat("D", 100), denied),
            (FileNotFoundError(errno.ENOENT, "gone"), denied),
        ],
    )

    assert found
    assert kills == [
        (123, signal.SIGKILL),
        (123, signal.SIGKILL),
        (123, signal.SIGKILL),
    ]
    assert reads == [
        (1, "listdir"),
        (1, "stat"),
        (1, "environ"),
        (1, "stat"),
        (2, "listdir"),
        (2, "stat"),
        (3, "listdir"),
        (3, "stat"),
        (4, "listdir"),
        (4, "stat"),
        (5, "listdir"),
    ]


def test_kill_environ_neither_signals_nor_waits_on_a_reused_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reused = (_fio_stat("S", 200), b"OTHER=value\0")
    found, kills, reads = _script_kill_environ(
        monkeypatch,
        [(_fio_stat("S", 100), _FIO_ENTRY + b"\0"), reused, reused],
    )

    assert found
    assert kills == [(123, signal.SIGKILL)]
    assert reads == [
        (1, "listdir"),
        (1, "stat"),
        (1, "environ"),
        (1, "stat"),
        (2, "listdir"),
        (2, "stat"),
        (3, "listdir"),
        (3, "stat"),
        (3, "environ"),
    ]


def test_kill_environ_neither_signals_nor_finds_a_pid_whose_environ_reads_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live pid whose environ reads empty in the only scan, as one does during
    part of an exec, is neither signaled nor reported found."""
    found, kills, reads = _script_kill_environ(
        monkeypatch, [(_fio_stat("S", 100), b"")]
    )

    assert not found
    assert kills == []
    assert reads == [(1, "listdir"), (1, "stat"), (1, "environ")]


def test_expected_exit_returns_the_run() -> None:
    """Two pipe reads of stdout, the data and EOF, one of stderr, and Popen's read
    of its exec-status pipe."""
    run = run_child(["sh", "-c", "echo x; exit 1"], ENV, expect={0, 1})

    got = (run.code, run.stdout, run.stderr_tail, run.pipe_bytes)
    own = (run.own_rchar, run.own_reads, run.own_writes)
    assert (got, own) == ((1, b"x\n", "", 2), (0, 4, 0))


@pytest.mark.parametrize(
    ("script", "expect", "first"),
    [
        ("exit 1", {0}, "sh -c 'exit 1' exited 1"),
        ("exit 2", {1, 0}, "sh -c 'exit 2' exited 2, expected 0 or 1"),
        ("exit 2", {1}, "sh -c 'exit 2' exited 2, expected 1"),
        ("kill -9 $$", {0}, "sh -c 'kill -9 $$' exited -9"),
    ],
)
def test_unexpected_exit_names_its_code(
    script: str, expect: set[int], first: str
) -> None:
    with pytest.raises(ScenarioError) as raised:
        run_child(["sh", "-c", script], ENV, expect=expect)

    assert (raised.value.kind, raised.value.message) == (
        ErrorKind.SCENARIO_ERROR,
        first,
    )


def test_stderr_tail_keeps_the_last_20_lines() -> None:
    script = "import sys; sys.stderr.write(''.join(f'e{i}\\n' for i in range(30)))"
    tail = [f"e{i}" for i in range(10, 30)]

    run = run_child([*PY, script], ENV)
    with pytest.raises(ScenarioError) as raised:
        run_child([*PY, f"{script}; sys.exit(3)"], ENV)

    assert run.stderr_tail == "\n".join(tail)
    assert raised.value.message.splitlines()[1:] == tail


def test_stderr_tail_keeps_the_last_4096_characters() -> None:
    line = "".join(str(i % 10) for i in range(10_000))

    run = run_child([*PY, f"import sys; sys.stderr.write({line!r})"], ENV)

    assert run.stderr_tail == line[-4096:]


def test_tally_counts_each_child_before_its_failure() -> None:
    tally = ChildTally()
    run_child(["sh", "-c", "echo x"], ENV, tally=tally)
    run_child(["sh", "-c", "exit 1"], ENV, expect={0, 1}, tally=tally)
    with pytest.raises(ScenarioError):
        run_child(["sh", "-c", "exit 2"], ENV, tally=tally)

    counts = (tally.pipe_bytes, tally.own_rchar, tally.own_reads, tally.own_writes)
    assert (tally.codes, len(tally.cpus), counts) == ([0, 1, 2], 3, (2, 0, 10, 0))


def test_child_cpu_matches_the_children_rusage() -> None:
    """The kernel truncates each child's user and system time to whole
    microseconds, and each of the two RUSAGE_CHILDREN sums once, so the sum of 3
    children is within 2 x 3 + 2 us of the rise of RUSAGE_CHILDREN."""
    tally = ChildTally()

    def children_us() -> int:
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        return round((usage.ru_utime + usage.ru_stime) * 10**6)

    before = children_us()
    for _ in range(3):
        run_child([*PY, "for i in range(200_000): pass"], ENV, tally=tally)
    rise = children_us() - before
    summed = sum(cpu["user_us"] + cpu["system_us"] for cpu in tally.cpus)

    assert rise > 0
    assert abs(summed - rise) <= 8, (summed, rise)


def test_tally_counts_a_child_whose_output_is_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(child, "_DRAIN_S", 0.1)
    tally = ChildTally()

    with pytest.raises(ScenarioError, match="still holds its output"):
        run_child(["sh", "-c", "sleep 5 & echo x"], ENV, tally=tally)

    assert tally.codes == [0]


@pytest.mark.parametrize(
    ("end", "code", "held"),
    [("exit 3", 3, False), ("kill -TERM $$", -15, False), ("sleep 5 &", 0, True)],
    ids=["exit", "signal", "held"],
)
def test_failed_child_hands_back_what_it_wrote(
    monkeypatch: pytest.MonkeyPatch, end: str, code: int, held: bool
) -> None:
    """A child that fails after it starts, by an exit code its caller does not
    expect, a signal, or a process it started that holds its output past the
    drain bound, raises an error that holds everything it wrote and says which."""
    monkeypatch.setattr(child, "_DRAIN_S", 0.1)

    with pytest.raises(child.ChildFailed) as raised:
        run_child(["sh", "-c", f"echo out; echo err >&2; {end}"], ENV)

    failed = raised.value
    got = (failed.run.code, failed.run.stdout, failed.run.stderr, failed.held)
    assert got == (code, b"out\n", b"err\n", held)
    assert failed.kind is ErrorKind.SCENARIO_ERROR


@pytest.mark.parametrize(
    ("argv", "code"), [(["true"], 0), (["sh", "-c", "kill -9 $$"], -9)]
)
def test_child_is_reaped_once(argv: list[str], code: int) -> None:
    """`Popen` warns when an object of a child it never saw end is freed, and a
    second reap would raise `ChildProcessError`."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run = run_child(argv, ENV, expect={code})
        gc.collect()

    assert run.code == code
    assert [w for w in caught if issubclass(w.category, ResourceWarning)] == []


def test_stdin_counts_its_writes() -> None:
    run = run_child(["cat"], ENV, stdin=b"hello")

    got = (run.stdout, run.pipe_bytes, run.own_reads, run.own_writes)
    assert got == (b"hello", 10, 4, 1)


def test_stdin_counts_the_writes_a_child_stopped() -> None:
    """A blocking write to a pipe returns only once all is written or the reader
    has gone (pipe(7)), so the first write returns short when `head` exits, and
    the second fails with EPIPE."""
    run = run_child(["head", "-c", "1"], ENV, stdin=bytes(2**20))

    assert (run.code, run.stdout, run.own_writes) == (0, b"\0", 2)
    assert 1 < run.pipe_bytes < 1 + 2**20


def test_child_group_record_counts_its_stat_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stat_reads: list[bytes]
) -> None:
    monkeypatch.setenv("PRISM_CHILD_GROUPS", str(tmp_path))

    run = run_child(["true"], ENV)

    assert (run.own_rchar, run.own_reads) == (len(stat_reads[0]), 4)
    assert (len(stat_reads), os.listdir(tmp_path)) == (1, [])


def test_child_inherits_group_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "recorded groups").mkdir()
    argv = [*PY, "import os; print(os.getenv('PRISM_CHILD_GROUPS', '<unset>'))"]
    without = run_child(argv, ENV)
    monkeypatch.setenv("PRISM_CHILD_GROUPS", "recorded groups")
    with_group = run_child(argv, ENV)

    assert (without.stdout, with_group.stdout) == (b"<unset>\n", b"recorded groups\n")


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
@pytest.mark.parametrize(
    ("timed", "stuck", "expected", "groups_live"),
    [
        pytest.param(True, True, (True, 1), 1, id="stuck"),
        pytest.param(True, False, (False, 0), 0, id="healthy"),
        pytest.param(False, False, (None, 0), None, id="unchecked"),
    ],
)
def test_child_group_live_after_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timed: bool,
    stuck: bool,
    expected: tuple[bool | None, int],
    groups_live: int | None,
) -> None:
    groups, pidfile = tmp_path / "groups", tmp_path / "pid"
    groups.mkdir()
    monkeypatch.setenv("PRISM_CHILD_GROUPS", str(groups))
    monkeypatch.setattr(child, "_REAP_S", 0.2)
    if stuck:
        monkeypatch.setattr(child, "_kill_group", lambda pgid: None)
    argv = ["sh", "-c", "sleep 30 </dev/null >/dev/null 2>&1 & echo $! > pid"]
    tally = ChildTally()
    try:
        run = run_child(
            argv, ENV, nullcontext() if timed else None, cwd=str(tmp_path), tally=tally
        )
    finally:
        with suppress(FileNotFoundError, ProcessLookupError):
            os.kill(int(pidfile.read_text()), signal.SIGKILL)

    assert (run.group_live, len(os.listdir(groups))) == expected
    assert tally.record(None, None).groups_live == groups_live


def test_group_scan_counts_its_stat_reads(stat_reads: list[bytes]) -> None:
    tally = ChildTally()
    sleeper = subprocess.Popen(["sleep", "5"], start_new_session=True)
    try:
        live = child._group_live(sleeper.pid, tally)
    finally:
        sleeper.kill()
        sleeper.wait()

    assert live and stat_reads
    reads = (len(stat_reads), sum(map(len, stat_reads)))
    assert (tally.own_reads, tally.own_rchar) == reads


@pytest.mark.skipif(
    not Path("/proc/self/schedstat").exists(), reason="needs /proc/<pid>/schedstat"
)
def test_child_wait_is_read_before_reap(monkeypatch: pytest.MonkeyPatch) -> None:
    """With `run_delay` the run's wait is the second field of the child's
    schedstat as the zombie holds it when wait4(2) reaps it, and the tally counts
    that read of the line as the rank's own, if there is a tally. Without it no
    wait is read."""
    lines, wait4 = [], os.wait4

    def reap(pid: int, options: int) -> tuple[int, int, resource.struct_rusage]:
        lines.append(Path(f"/proc/{pid}/schedstat").read_bytes())
        return wait4(pid, options)

    monkeypatch.setattr(os, "wait4", reap)
    tally = ChildTally()
    run = run_child(["true"], ENV, nullcontext(), tally=tally, run_delay=True)
    untallied = run_child(["true"], ENV, nullcontext(), run_delay=True)
    unread = run_child(["true"], ENV, nullcontext())

    assert run.run_delay_ns == int(lines[0].split()[1])
    assert (tally.run_delay_ns, tally.own_rchar, tally.own_reads) == (
        run.run_delay_ns,
        len(lines[0]),
        run.own_reads + 1,
    )
    assert untallied.run_delay_ns == int(lines[1].split()[1])
    assert unread.run_delay_ns is None


def test_wait_of_a_gone_process_is_unknown() -> None:
    """A process that does not exist has no schedstat, so its wait is None and the
    tally counts no read. No process has pid 2**22, above the kernel's largest
    `pid_max` (proc(5))."""
    tally = ChildTally()

    assert child._run_delay(2**22, tally) is None
    assert (tally.own_rchar, tally.own_reads) == (0, 0)


def test_tally_sums_child_waits() -> None:
    """A tally's wait is the sum of its children's, and unknown once one child's
    is."""
    run = run_child(["true"], ENV)
    known, unknown = ChildTally(), ChildTally()
    for known_wait in (5, 3):
        known.add(run._replace(run_delay_ns=known_wait))
    for wait in (5, None, 3):
        unknown.add(run._replace(run_delay_ns=wait))

    assert (known.run_delay_ns, unknown.run_delay_ns) == (8, None)


@pytest.mark.skipif(not Path("/proc/self/io").exists(), reason="needs /proc/self/io")
def test_stat_read_is_one_read_call() -> None:
    """Each reading of /proc/self/io counts the read that made it only in the next,
    so one read(2) between two readings raises syscr by 2. The fewest of 5 tries is
    taken, because another thread of this process may read in between."""

    def syscr() -> int:
        fd = os.open("/proc/self/io", os.O_RDONLY)
        try:
            text = os.read(fd, 4096).decode()
        finally:
            os.close(fd)
        return int(text.split("syscr: ")[1].split()[0])

    rises = []
    for _ in range(5):
        before = syscr()
        child._read_proc("/proc/self/stat")
        rises.append(syscr() - before)

    assert min(rises) == 2, rises


PROC_IO_BEFORE = (
    b"rchar: 1000000\nwchar: 2000\nsyscr: 500\nsyscw: 10\n"
    b"read_bytes: 0\nwrite_bytes: 0\ncancelled_write_bytes: 0\n"
)
PROC_IO_AFTER = (
    b"rchar: 6246054\nwchar: 1054672\nsyscr: 2069\nsyscw: 300\n"
    b"read_bytes: 4096\nwrite_bytes: 8192\ncancelled_write_bytes: 0\n"
)


def cpu(user_us: int, system_us: int, voluntary: int, involuntary: int) -> ProcCpu:
    return {
        "user_us": user_us,
        "system_us": system_us,
        "voluntary_switches": voluntary,
        "involuntary_switches": involuntary,
    }


def three_children() -> ChildTally:
    """A tally of an exit 0, an exit 1, and a SIGKILL, whose rank drained 1 MiB of
    pipes and made 265 reads of 3,072 bytes of its own."""
    return ChildTally(
        codes=[0, 1, -9],
        cpus=[cpu(100, 10, 1, 0), cpu(200, 20, 2, 1), cpu(300, 30, 3, 2)],
        pipe_bytes=1048576,
        own_rchar=3072,
        own_reads=265,
    )


def test_finish_subtracts_the_ranks_io() -> None:
    """rchar rises by 102 bytes of the first reading, 3,072 of the rank's own reads,
    1 MiB of pipes, and 4 MiB of the children's; syscr by the first reading's one
    call, the rank's 265, and the children's 1,303; wchar by 1 MiB of pipes and 4
    KiB of the children's."""
    record = three_children().finish((PROC_IO_BEFORE, PROC_IO_AFTER))

    assert record == ChildRecord(
        children=3,
        exit_codes={"0": 1, "1": 1, "signal 9": 1},
        user_us=600,
        system_us=60,
        voluntary_switches=6,
        involuntary_switches=3,
        io=ChildIo(
            rchar=4194304,
            wchar=4096,
            syscr=1303,
            syscw=290,
            read_bytes=4096,
            write_bytes=8192,
            cancelled_write_bytes=0,
        ),
        io_unknown=None,
        groups_live=0,
    )


@pytest.mark.parametrize(
    ("before", "after", "why"),
    [
        (None, PROC_IO_AFTER, "/proc/self/io could not be read"),
        (PROC_IO_BEFORE, None, "/proc/self/io could not be read"),
        (
            PROC_IO_BEFORE,
            PROC_IO_AFTER.replace(b"rchar: 6246054", b"rchar: 2051749"),
            "the rank's own reads and writes exceed the rise of /proc/self/io",
        ),
    ],
    ids=["no-before", "no-after", "own-exceeds-rise"],
)
def test_finish_without_io_says_why(
    before: bytes | None, after: bytes | None, why: str
) -> None:
    """rchar 2,051,749 is one byte short of the rank's own reads and pipes."""
    record = three_children().finish((before, after))

    assert (record.children, record.user_us, record.io, record.io_unknown) == (
        3,
        600,
        None,
        why,
    )


needs_proc_io = pytest.mark.skipif(read_proc_io() is None, reason="needs /proc/self/io")


def least_io(argv: list[str]) -> tuple[int, ...]:
    """The least rchar, wchar, syscr, and syscw that `finish` gives the child of
    `argv`, run as an op is with its group scan, over 3 runs, since another thread
    of this process that reads between the readings can only add to a run's."""
    runs = []
    for _ in range(3):
        tally, before = ChildTally(), read_proc_io()
        run_child(argv, ENV, nullcontext(), tally=tally)
        io = tally.finish((before, read_proc_io())).io
        assert io is not None
        runs.append((io.rchar, io.wchar, io.syscr, io.syscw))
    return tuple(map(min, zip(*runs)))


@needs_proc_io
def test_readings_alone_give_no_child_io() -> None:
    """One try of 3 suffices, since another thread of this process may read
    between the readings."""
    runs = []
    for _ in range(3):
        before = read_proc_io()
        runs.append(ChildTally().finish((before, read_proc_io())).io)

    assert ChildIo(**dict.fromkeys(ChildIo.model_fields, 0)) in runs, runs


@needs_proc_io
def test_child_io_counts_each_byte_the_child_reads(tmp_path: Path) -> None:
    """A child that reads 1 MiB in 4 KiB reads makes 256 more read calls than one
    that reads an empty file, and both make one read that meets the end."""
    (tmp_path / "a").write_bytes(os.urandom(1 << 20))
    (tmp_path / "b").write_bytes(b"")
    read_all = (
        "import os\nfd = os.open(%r, os.O_RDONLY)\nwhile os.read(fd, 4096):\n    pass\n"
    )

    full = least_io([*PY, read_all % str(tmp_path / "a")])
    empty = least_io([*PY, read_all % str(tmp_path / "b")])

    assert (full[0] - empty[0], full[2] - empty[2]) == (1 << 20, 256)
    assert empty[0] > 0  # the interpreter reads its own files as it starts


@needs_proc_io
def test_child_io_leaves_out_its_pipe_bytes() -> None:
    small = least_io([*PY, "import os; os.write(1, b'x' * 1000)"])
    large = least_io([*PY, "import os; os.write(1, b'x' * 1001000)"])

    assert small == large


@pytest.mark.parametrize(
    ("script", "allowed", "code", "held", "matched"),
    [
        pytest.param(r"printf 'a\nb\n' >&2; exit 1", "a|b", 1, False, True, id="all"),
        pytest.param(
            r"printf 'a\302\205b\n' >&2; exit 1", "a\x85b", 1, False, True, id="nel"
        ),
        pytest.param(
            r"printf 'a\nc\n' >&2; exit 1", "a|b", 1, False, False, id="mixed"
        ),
        pytest.param(
            r"printf 'c\n' >&2; n=0; while [ $n -lt 21 ]; do "
            r"printf 'a\n' >&2; n=$((n+1)); done; exit 1",
            "a",
            1,
            False,
            False,
            id="outside-tail",
        ),
        pytest.param(r"printf 'xa\n' >&2; exit 1", "a", 1, False, False, id="partial"),
        pytest.param(r"printf 'ax\n' >&2; exit 1", "a", 1, False, False, id="prefix"),
        pytest.param(
            r"printf 'a\n' >&2; kill -TERM $$", "a", -15, False, False, id="term"
        ),
        pytest.param("exit 1", "a", 1, False, False, id="empty"),
        pytest.param(
            r"printf 'a\n' >&2; sleep 5 & exit 1", "a", 1, True, False, id="held"
        ),
    ],
)
def test_only_lines(
    script: str,
    allowed: str,
    code: int,
    held: bool,
    matched: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A match requires every complete line, a positive exit, and no held output."""
    if held:
        monkeypatch.setattr(child, "_DRAIN_S", 0.1)
    with pytest.raises(child.ChildFailed) as caught:
        run_child(["sh", "-c", script], ENV)
    failed = caught.value
    assert (
        failed.run.code,
        failed.held,
        child.only_lines(failed, re.compile(allowed)),
    ) == (
        code,
        held,
        matched,
    )
