# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`FakeStorage`, an in-memory `os` whose every call advances a `FakeClock` by a prime
cost naming the lifecycle step that made it. A phase's `wall_ns` is then a sum of
primes, so a test reads off which untimed step leaked into the phase window.
`run_fake_phase` runs one scenario phase through `run_job` on a fresh one,
`TickingClock` is a `FakeClock` that each reading moves, so no window reads as
empty, `PacedClock` is a rank's clock that only its own readings and sleeps move,
`SteppedClock` is the run clock plus the steps a test's fault hooks take,
`unqueued_clock` gives a clock that leaves out a thread's waits for a CPU,
`SharedCount` is a count that forked processes share and wait on,
`run_on_fake_clock` gives the CLI's runs a `FakeClock`, `fail_scan` plants a
directory listing error, `cut_scan` ends a listing with EIO after the entries it
names, `untyped_scan` gives listed entries whose type cannot be read, and
`stale_lookups` hides new names as an NFS client's negative lookup cache does."""

from __future__ import annotations

import errno
import functools
import gc
import itertools
import json
import mmap
import multiprocessing
import os
import stat
import struct
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any, TypeVar, cast

import pytest

import prism_bench.runner
import prism_bench.storage.faults
import prism_bench.storage.posix
from prism_bench.clock import FakeClock, MonotonicClock
from prism_bench.record import CacheInfo
from prism_bench.runner import run_job
from prism_bench.scenarios import load_scenario
from prism_bench.storage.cache import CachePolicy, Cursor, Prepared
from prism_bench.storage.faults import Fault
from support.ranks import HANG_S

PRIME_COSTS = {
    "setup": 11,
    "cache": 13,
    "measured": 7,
    "verify": 17,
    "teardown": 19,
    "runner": 23,
    # A call inside `run_phase` but outside every op span. The fakes never set this
    # mode; `tools/check_scenario.py` does.
    "gap": 29,
    # A call of `child._group_live`, the scan after a child op for processes it
    # left, which `tools/check_scenario.py` logs in this step.
    "cleanup": 31,
}

F = TypeVar("F", bound=Callable[..., Any])


class HeldDescriptors:
    """An `os` whose `/dev/fd` lists `held` open descriptors."""

    def __init__(self, held: int) -> None:
        self.held = held

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def listdir(self, path: str) -> list[str]:
        if path == "/dev/fd":
            return [str(fd) for fd in range(self.held)]
        return os.listdir(path)


class NumberedNames:
    """An `os` on which each name of a file has its own inode number, as on a FUSE
    filesystem of high-level libfuse without `use_ino`, whose `set_stat` in lib/fuse.c
    reports the id of a name's node as `st_ino`. `lstat` of a name and `fstat` of a
    descriptor opened through it give that name's number, a hard link gets a new number,
    as `fuse_lib_link` looks the new name up as a node of its own. Every other attribute
    is the real `os`'s, and `link` raises `link_errno` when set."""

    def __init__(self, link_errno: int | None = None) -> None:
        self.link_errno = link_errno
        self._next = itertools.count(1)
        self._numbers: defaultdict[str, int] = defaultdict(self._next.__next__)
        self._opened: dict[int, str] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def _numbered(self, path: str, st: os.stat_result) -> os.stat_result:
        return os.stat_result((st.st_mode, self._numbers[path], *st[2:10]))

    def lstat(self, path: str | os.PathLike[str]) -> os.stat_result:
        return self._numbered(os.fspath(path), os.lstat(path))

    def open(self, path: str | os.PathLike[str], flags: int, mode: int = 0o777) -> int:
        fd = os.open(path, flags, mode)
        self._opened[fd] = os.fspath(path)
        return fd

    def fstat(self, fd: int) -> os.stat_result:
        st = os.fstat(fd)
        if fd in self._opened:
            return self._numbered(self._opened[fd], st)
        return st

    def link(self, src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if self.link_errno is not None:
            raise OSError(self.link_errno, os.strerror(self.link_errno), src, None, dst)
        os.link(src, dst)
        self._numbers[os.fspath(dst)] = next(self._next)

    def unlink(self, path: str | os.PathLike[str]) -> None:
        os.unlink(path)
        self._numbers.pop(os.fspath(path), None)


@dataclass(frozen=True)
class FakeCall:
    """One call `FakeStorage` served, whether it returned or raised: the mode in
    force, the `os` function name, the path it named (the destination for `rename`,
    the fd's file for fd calls, None for an fd that is not open), the bytes a
    returning `write`, `read`, or `readv` moved, else 0, and the `flags` of `open`,
    else 0."""

    mode: str
    op: str
    path: str | None
    nbytes: int
    flags: int


@dataclass(frozen=True)
class FakeEntry:
    """What `FakeStorage.os.scandir` yields, the `os.DirEntry` subset PRISM reads."""

    name: str
    path: str
    _dir: bool

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        return self._dir

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        return not self._dir


class FakeListing(list[FakeEntry]):
    """What `FakeStorage.os.scandir` returns, its entries, closed by a `with` block as
    an `os.scandir` iterator is."""

    def __enter__(self) -> list[FakeEntry]:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@dataclass
class FakeHandle:
    """An open fd of `FakeStorage`: the file it names and its offset."""

    path: str
    pos: int = 0


class FakeStorage:
    """Files, directories, and open fds held in memory, timed on `clock`.

    `mode` names the step running, one key of `PRIME_COSTS`. It is `runner` outside
    every method `instrument` wraps. `calls` logs every call in order, including one
    that raised, so each clock advance has its `FakeCall`.
    """

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.mode = "runner"
        self.files: dict[str, bytearray] = {}
        self.dirs: set[str] = set()
        self.fds: dict[int, FakeHandle] = {}
        self.calls: list[FakeCall] = []
        self.os = _FakeOs(self)

    def instrument(
        self, monkeypatch: pytest.MonkeyPatch, scenario: type, prepare_cache: F
    ) -> F:
        """Make the `scenario` class's `setup`, `run_phase`, `verify`, and `teardown`
        run in modes `setup`, `measured`, `verify`, and `teardown` until the test
        ends, and return `prepare_cache` wrapped to run in mode `cache`."""
        for method, mode in [
            ("setup", "setup"),
            ("run_phase", "measured"),
            ("verify", "verify"),
            ("teardown", "teardown"),
        ]:
            monkeypatch.setattr(
                scenario, method, self._in_mode(mode, getattr(scenario, method))
            )
        return self._in_mode("cache", prepare_cache)

    def patch_os(self, monkeypatch: pytest.MonkeyPatch, module: ModuleType) -> None:
        """Bind `module.os` to `self.os` until the test ends, and, when `module`
        imports `sync_filesystems`, bind it to `self.os.sync_filesystems`."""
        monkeypatch.setattr(module, "os", self.os)
        if hasattr(module, "sync_filesystems"):
            monkeypatch.setattr(module, "sync_filesystems", self.os.sync_filesystems)

    def _in_mode(self, mode: str, fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            self.mode = mode
            try:
                return fn(*args, **kwargs)
            finally:
                self.mode = "runner"

        return cast(F, wrapper)


class TickingClock(FakeClock):
    """A `FakeClock` that each reading moves `step_ns`, 1 ns unless given, so no
    window is empty."""

    def __init__(self, start_ns: int = 0, step_ns: int = 1) -> None:
        super().__init__(start_ns)
        self._step_ns = step_ns

    def now_ns(self) -> int:
        ns = super().now_ns()
        self.advance(self._step_ns)
        return ns


class SharedClock:
    """A clock that `advance` moves and each reading moves 1 ns, like
    `TickingClock`, whose time lives in memory shared with the processes forked
    after it is made, under one lock, so a rank and the agents it forks read one
    time that never goes back, and a host that stalls the test moves no
    reading."""

    def __init__(self) -> None:
        self._mem = mmap.mmap(-1, 8)
        self._lock = multiprocessing.get_context("fork").Lock()

    def _move(self, ns: int) -> int:
        with self._lock:
            (now,) = struct.unpack("q", self._mem[:8])
            self._mem[:8] = struct.pack("q", now + ns)
        return int(now)

    def now_ns(self) -> int:
        return self._move(1)

    def advance(self, ns: int) -> None:
        """Move the clock forward by `ns`. Raises `ValueError` when `ns` is negative."""
        if ns < 0:
            raise ValueError(f"a clock cannot go back, got advance({ns})")
        self._move(ns)


class SharedCount:
    """A count in memory shared with the processes forked after it is made. `add`
    raises it by one and wakes every waiter, and `wait(n)` returns once it has
    reached `n`, or raises `AssertionError` naming the count after `HANG_S`,
    which only a hung run reaches."""

    def __init__(self) -> None:
        fork = multiprocessing.get_context("fork")
        self._value = fork.RawValue("q", 0)
        self._changed = fork.Condition()

    def add(self) -> None:
        with self._changed:
            self._value.value += 1
            self._changed.notify_all()

    def wait(self, n: int) -> None:
        with self._changed:
            reached = self._changed.wait_for(lambda: self._value.value >= n, HANG_S)
            assert reached, f"the count stayed at {self._value.value} of {n}"


class PacedClock(FakeClock):
    """A clock for one rank that each reading moves 1 ns and `advance`, the rank's
    sleep, moves as far as it sleeps for real, so the other rank threads get the
    time a real sleep gives them. A window on it counts the rank's own sleeps, so
    a host that stalls the test moves no reading and cannot time a rank out early."""

    def now_ns(self) -> int:
        ns = super().now_ns()
        super().advance(1)
        return ns

    def advance(self, ns: int) -> None:
        time.sleep(ns / 10**9)
        super().advance(ns)


class HeldClock:
    """Stands in for `time` in a module that reads only `time.monotonic()`. It
    reads the instant it was made plus each `advance`, so no time passes for that
    module while the host stalls it, and a deadline that module hands to code on
    the real clock counts from when the clock was made. A callable set as `then`
    runs once, before the next reading."""

    def __init__(self) -> None:
        self.now = time.monotonic()
        self.then: Callable[[], object] | None = None
        self._lock = threading.Lock()

    def monotonic(self) -> float:
        with self._lock:
            then, self.then = self.then, None
        if then is not None:
            then()
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class SteppedClock(MonotonicClock):
    """The monotonic clock plus every step that rank threads, and the processes
    forked after the clock is made, took. The steps live in shared memory under one
    lock, so a step in a rank's forked poller moves the rank's readings too, steps
    from two threads or processes both count, and no reading goes back."""

    def __init__(self) -> None:
        self._mem = mmap.mmap(-1, 8)
        self._lock = multiprocessing.get_context("fork").Lock()

    @property
    def stepped_ns(self) -> int:
        """The sum of every step so far."""
        return int(struct.unpack("q", self._mem[:8])[0])

    def now_ns(self) -> int:
        return super().now_ns() + self.stepped_ns

    def step(self, ns: int) -> None:
        with self._lock:
            self._mem[:8] = struct.pack("q", self.stepped_ns + ns)


SCHEDSTAT = Path("/proc/thread-self/schedstat")
"""The scheduler counters of the thread that opens it (proc(5)). The second field
is the nanoseconds the thread has waited on a run queue, which the kernel adds
each time the thread gets a CPU after a wait."""


class UnqueuedClock:
    """`time.perf_counter_ns` less the time one thread has waited on a run queue,
    read from `fd`, that thread's open `SCHEDSTAT`. It moves while the thread runs,
    sleeps, or blocks, as on a child, but not while the thread waits for a CPU, so
    the time between two of that thread's readings does not grow when a loaded
    host preempts it. Only that thread's readings mean anything. A reading that a
    wait for a CPU splits is taken again, so no reading is off by the wait."""

    def __init__(self, fd: int) -> None:
        self._fd = fd

    def _queued_ns(self) -> int:
        return int(os.pread(self._fd, 64, 0).split()[1])

    def now_ns(self) -> int:
        while True:
            queued = self._queued_ns()
            now = time.perf_counter_ns()
            if self._queued_ns() == queued:
                return now - queued


@contextmanager
def unqueued_clock() -> Iterator[UnqueuedClock]:
    """Yield an `UnqueuedClock` of the calling thread, with the garbage collector
    off until the block ends, so neither a host that preempts the thread nor a
    collection moves a bound on the time a run spends outside its spans. Skips the
    test where the kernel has no `SCHEDSTAT`."""
    if not SCHEDSTAT.exists():
        pytest.skip(f"needs {SCHEDSTAT}")
    fd = os.open(SCHEDSTAT, os.O_RDONLY)
    gc.disable()
    try:
        yield UnqueuedClock(fd)
    finally:
        gc.enable()
        os.close(fd)


def as_is(
    policy: CachePolicy, paths: Sequence[str], sizes: Sequence[int] | None
) -> Prepared:
    """A `prepare_cache` that leaves the cache as it is and makes no call."""
    info = CacheInfo(policy="as-is", drop_method="none", residency_before_pct=0.0)
    return Prepared(info, [0] * len(paths))


def fail_scan(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    callers: Sequence[str] | None = ("walk", "_walk"),
    *,
    once: bool = False,
) -> list[str]:
    """Make each `os.scandir` of a directory named `name` that a function named in
    `callers`, or any function for None, makes raise EIO, only the first such call
    when `once`, and return the paths it failed. The default callers are
    `os.walk`'s, which lists through `_walk` before Python 3.12. Other callers list
    the directory."""
    real = os.scandir
    fired: list[str] = []

    def scandir(path: Any = ".") -> Any:
        listed = str(path) if isinstance(path, (str, Path)) else ""
        if (
            not (once and fired)
            and (callers is None or sys._getframe(1).f_code.co_name in callers)
            and os.path.basename(listed.rstrip("/")) == name
        ):
            fired.append(listed)
            raise OSError(errno.EIO, "planted scan failure", listed)
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    return fired


class CutScan:
    """A listing that returns `entries`, then raises `err`, EIO by default, naming
    `path` when `cut`, as a directory stream that fails partway does. Like the
    result of `os.scandir`, it is an iterator and a context manager."""

    def __init__(
        self,
        entries: Sequence[Any],
        path: str,
        *,
        cut: bool = True,
        err: int = errno.EIO,
    ) -> None:
        self.entries, self.path, self.cut, self.err = iter(entries), path, cut, err

    def __enter__(self) -> CutScan:  # noqa: PYI034, no subclass reuses it
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def close(self) -> None:
        return None

    def __iter__(self) -> CutScan:
        return self

    def __next__(self) -> Any:
        for entry in self.entries:
            return entry
        if self.cut:
            raise OSError(self.err, os.strerror(self.err), self.path)
        raise StopIteration


def cut_scan(
    monkeypatch: pytest.MonkeyPatch,
    match: Callable[[str], bool],
    lead: Sequence[str],
    err: int = errno.EIO,
) -> list[str]:
    """Make each `os.scandir` of a directory whose path `match` accepts return a
    `CutScan` of its entries named in `lead`, in that order, that raises `err`, and
    return the paths it cut."""
    real = os.scandir
    cut: list[str] = []

    def scandir(path: Any = ".") -> Any:
        listed = os.fspath(path)
        if not match(listed):
            return real(path)
        cut.append(listed)
        with real(path) as listing:
            entries = {e.name: e for e in listing}
        return CutScan([entries[name] for name in lead], listed, err=err)

    monkeypatch.setattr(os, "scandir", scandir)
    return cut


class Untyped:
    """A listed entry whose type the listing did not give and whose `stat` raises
    `err`, EIO by default, as `os.DirEntry` does for a DT_UNKNOWN entry it cannot
    stat."""

    def __init__(self, entry: os.DirEntry[str], err: int = errno.EIO) -> None:
        self.name, self.path, self.err = entry.name, entry.path, err

    def is_dir(self, follow_symlinks: bool = True) -> bool:
        raise OSError(self.err, os.strerror(self.err), self.path)

    is_file = is_symlink = is_dir


def untyped_scan(
    monkeypatch: pytest.MonkeyPatch,
    match: Callable[[str], bool],
    names: set[str],
    err: int = errno.EIO,
) -> None:
    """Make each `os.scandir` of a directory whose path `match` accepts return all
    its entries, each of `names` as an `Untyped` that raises `err`."""
    real = os.scandir

    def scandir(path: Any = ".") -> Any:
        listed = os.fspath(path)
        if not match(listed):
            return real(path)
        with real(path) as listing:
            entries = [Untyped(e, err) if e.name in names else e for e in listing]
        return CutScan(entries, listed, cut=False)

    monkeypatch.setattr(os, "scandir", scandir)


def stale_lookups(monkeypatch: pytest.MonkeyPatch, *paths: str | Path) -> set[str]:
    """Make each `os.stat`, `os.open`, and `os.scandir` of a path at or under one of
    `paths` raise ENOENT until an `os.scandir` of the directory that holds it lists
    it, as an NFS client answers from a cached negative lookup of a name that
    another node created, and return the paths still hidden."""
    hidden = {str(p) for p in paths}
    real_stat, real_open, real_scandir = os.stat, os.open, os.scandir

    def check(path: Any) -> None:
        if isinstance(path, (str, Path)):
            full = os.path.abspath(path)
            if any(full == h or full.startswith(h + os.sep) for h in hidden):
                raise _missing(str(path))

    def stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        check(path)
        return real_stat(path, *args, **kwargs)

    def open_(path: Any, *args: Any, **kwargs: Any) -> int:
        check(path)
        return real_open(path, *args, **kwargs)

    def scandir(path: Any = os.curdir) -> Any:
        check(path)
        directory = os.path.abspath(path)
        hidden.difference_update(os.path.join(directory, n) for n in os.listdir(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "scandir", scandir)
    return hidden


def run_on_fake_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make each `run_job` that the CLI calls time its rank on a `FakeClock` that
    only the scenario's sleeps advance, so a `selftest.sleep` op takes exactly the
    sleep it asked for and its verify never reads the host's clock."""
    clock = FakeClock()
    monkeypatch.setattr(
        prism_bench.runner,
        "run_job",
        functools.partial(run_job, clock=clock, sleep=clock.advance),
    )


def run_fake_phase(
    scenario: str,
    params: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[int, dict[str, Any], FakeStorage]:
    """Run the one-phase `scenario` through `run_job` on one rank over a fresh
    `FakeStorage` holding the directory `tmp_path/target`, with `as_is` as the cache
    step, and return the exit code, the record's phase, and the storage."""
    cls = load_scenario(scenario)
    fs = FakeStorage(FakeClock())
    for module in (
        sys.modules[cls.__module__],
        prism_bench.storage.faults,
        prism_bench.storage.posix,
        prism_bench.runner,
    ):
        fs.patch_os(monkeypatch, module)
    target = tmp_path / "target"
    target.mkdir()
    fs.dirs.add(str(target))
    code = run_job(
        scenario,
        str(target),
        params,
        tmp_path / "out",
        environ={},
        clock=fs.clock,
        sleep=fs.clock.advance,
        prepare_cache=fs.instrument(monkeypatch, cls, as_is),
    )
    [path] = (tmp_path / "out").glob("*.json")
    [phase] = json.loads(path.read_text())["phases"]
    return code, phase, fs


_FIRST_FD = 1000
"""The first fd `FakeStorage` hands out, above the fds a test process holds."""


def _missing(path: str) -> FileNotFoundError:
    return FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)


class _FakeOs:
    """The calls PRISM makes on files, served from a `FakeStorage`. Every other
    attribute, such as `os.path` and the `O_*` flags, is the real `os`'s.
    The null device, which holds no file on the fake storage, opens on the real `os`."""

    def __init__(self, fs: FakeStorage) -> None:
        self._fs = fs
        self._next_fd = itertools.count(_FIRST_FD)

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def _call(self, op: str, path: str | None, flags: int = 0) -> FakeStorage:
        # Log before the call can raise: a call that raises still costs time, and
        # the checker's window rule needs one `FakeCall` per clock advance.
        self._fs.clock.advance(PRIME_COSTS[self._fs.mode])
        self._fs.calls.append(FakeCall(self._fs.mode, op, path, 0, flags))
        return self._fs

    def _fd_call(self, op: str, fd: int) -> FakeHandle:
        h = self._fs.fds.get(fd)
        self._call(op, h.path if h else None)
        if h is None:
            raise OSError(errno.EBADF, os.strerror(errno.EBADF))
        return h

    def _moved(self, nbytes: int) -> int:
        """Set the bytes moved on the call just logged, and return them."""
        self._fs.calls[-1] = replace(self._fs.calls[-1], nbytes=nbytes)
        return nbytes

    def open(self, path: str | os.PathLike[str], flags: int, mode: int = 0o777) -> int:
        p = os.fspath(path)
        if p == os.devnull:
            return os.open(p, flags, mode)
        fs = self._call("open", p, flags)
        if p not in fs.files and p not in fs.dirs:
            if not flags & os.O_CREAT:
                raise _missing(p)
            fs.files[p] = bytearray()
        elif flags & os.O_CREAT and flags & os.O_EXCL:
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), p)
        if flags & os.O_TRUNC:
            fs.files[p].clear()
        fd = next(self._next_fd)
        fs.fds[fd] = FakeHandle(p)
        return fd

    def write(self, fd: int, data: bytes | memoryview) -> int:
        h = self._fd_call("write", fd)
        self._fs.files[h.path][h.pos : h.pos + len(data)] = data
        h.pos += len(data)
        return self._moved(len(data))

    def read(self, fd: int, n: int) -> bytes:
        h = self._fd_call("read", fd)
        data = bytes(self._fs.files[h.path][h.pos : h.pos + n])
        h.pos += len(data)
        self._moved(len(data))
        return data

    def readv(self, fd: int, buffers: Iterable[memoryview]) -> int:
        h = self._fd_call("readv", fd)
        total = 0
        for buf in buffers:
            chunk = self._fs.files[h.path][h.pos : h.pos + len(buf)]
            buf[: len(chunk)] = chunk
            h.pos += len(chunk)
            total += len(chunk)
        return self._moved(total)

    def close(self, fd: int) -> None:
        if fd not in self._fs.fds and fd < _FIRST_FD:
            # A real fd of this process, such as the record's, which the runner
            # writes through `faults` and closes there after the run.
            os.close(fd)
            return
        self._fd_call("close", fd)
        del self._fs.fds[fd]

    def fsync(self, fd: int) -> None:
        self._fd_call("fsync", fd)

    def sync_filesystems(
        self,
        paths: Sequence[str],
        cursor: Cursor | None,
        keep: Callable[[Fault], object],
    ) -> dict[str, Fault]:
        """Stand in for `cache.sync_filesystems`, which calls libc's `syncfs`, not
        `os`. `FakeStorage` is one filesystem, so this logs one `syncfs` call on the
        first existing directory, keeps no `syncfs` fault, and returns missing
        directories with their stat faults."""
        directories = dict.fromkeys(os.path.dirname(p) for p in paths)
        for directory in directories:
            if directory in self._fs.dirs:
                self._call("syncfs", directory)
                break
        return {
            d: Fault("stat", "ENOENT", d) for d in directories if d not in self._fs.dirs
        }

    def lstat(self, path: str | os.PathLike[str]) -> os.stat_result:
        return self.stat(path, follow_symlinks=False)

    def stat(
        self, path: str | os.PathLike[str], *, follow_symlinks: bool = True
    ) -> os.stat_result:
        p = os.fspath(path)
        fs = self._call("stat", p)
        if p in fs.files:
            return os.stat_result(
                (stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, len(fs.files[p]), 0, 0, 0)
            )
        if p in fs.dirs:
            return os.stat_result((stat.S_IFDIR | 0o755, 0, 0, 2, 0, 0, 0, 0, 0, 0))
        raise _missing(p)

    def scandir(self, path: str | os.PathLike[str]) -> FakeListing:
        p = os.fspath(path)
        fs = self._call("scandir", p)
        if p not in fs.dirs:
            raise _missing(p)
        children = [(f, False) for f in fs.files] + [(d, True) for d in fs.dirs]
        return FakeListing(
            FakeEntry(os.path.basename(c), c, is_dir)
            for c, is_dir in sorted(children)
            if os.path.dirname(c) == p
        )

    def rename(self, src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        s, d = os.fspath(src), os.fspath(dst)
        fs = self._call("rename", d)
        if s not in fs.files:
            raise _missing(s)
        fs.files[d] = fs.files.pop(s)

    def link(self, src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        s, d = os.fspath(src), os.fspath(dst)
        fs = self._call("link", d)
        if s not in fs.files:
            raise _missing(s)
        if d in fs.files or d in fs.dirs:
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), d)
        fs.files[d] = fs.files[s]

    def unlink(self, path: str | os.PathLike[str]) -> None:
        p = os.fspath(path)
        fs = self._call("unlink", p)
        if p not in fs.files:
            raise _missing(p)
        del fs.files[p]

    def mkdir(self, path: str | os.PathLike[str], mode: int = 0o777) -> None:
        p = os.fspath(path)
        fs = self._call("mkdir", p)
        if p in fs.dirs or p in fs.files:
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), p)
        fs.dirs.add(p)

    def rmdir(self, path: str | os.PathLike[str]) -> None:
        p = os.fspath(path)
        fs = self._call("rmdir", p)
        if p not in fs.dirs:
            raise _missing(p)
        if any(os.path.dirname(c) == p for c in [*fs.files, *fs.dirs]):
            raise OSError(errno.ENOTEMPTY, os.strerror(errno.ENOTEMPTY), p)
        fs.dirs.remove(p)
