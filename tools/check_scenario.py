# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Check that a scenario reports honest numbers: run it through `run_job` on thread
ranks over a temporary directory, time the file calls that the scenario modules make
through `os` and `open` on a `FakeClock`, compare its record with the calls its op
spans made, and rerun it to test its stonewall and its verify. The cache stays as it
is, and `syncfs` returns at once, so no case waits for the writeback of other
processes' dirty pages on the temporary directory's filesystem. Usage:
`python tools/check_scenario.py <name> [--set K=V]... [--root DIR] [--json]`."""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import fnmatch
import functools
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypeVar, cast

import pytest
from gen_docs import GENERATED, ROOT_PAGES, page_sections
from smoke import lockstep

import prism_bench.runner
import prism_bench.scenarios.child
import prism_bench.storage.cache
import prism_bench.storage.faults
import prism_bench.storage.posix
from prism_bench.cli import JsonArgumentParser, parse_param
from prism_bench.clock import FakeClock
from prism_bench.errors import ErrorKind, PrismError, UsageError
from prism_bench.measure import OpHandle, Recorder
from prism_bench.record import CacheInfo
from prism_bench.runner import run_job, validate_model
from prism_bench.scenarios import load_scenario
from prism_bench.scenarios.base import ParamsBase, PhaseSpec, RunContext, Scenario
from prism_bench.storage.cache import CachePolicy, Durability, Prepared

ROOT = Path(__file__).resolve().parents[1]
# pytest puts tests/ on the path through tests/conftest.py; the command needs it too.
sys.path.insert(0, str(ROOT / "tests"))
from support.fakes import PRIME_COSTS, FakeCall
from support.ranks import RankGone, run_thread_ranks

# The package tree whose contract file and docs the checks read. `--root` rebinds
# it and `CONTRACT_PATH`; the fakes imported above stay this tree's.
TREE = ROOT
CONTRACT_FILE = "tests/fixtures/scenario_contract.json"
CONTRACT_PATH = TREE / CONTRACT_FILE
SCENARIOS_MD = "docs/scenarios.md"
SCENARIO_PKG = "prism_bench.scenarios."

CheckId = Literal[
    "params",
    "version",
    "docs",
    "lifecycle",
    "clean",
    "reads",
    "window",
    "gap",
    "bytes",
    "ops",
    "durability",
    "child",
    "stonewall",
    "verify",
]
# The checks that need a finished run, besides `lifecycle`.
RUN_CHECKS: tuple[CheckId, ...] = (
    "clean",
    "reads",
    "window",
    "gap",
    "bytes",
    "ops",
    "durability",
    "child",
    "stonewall",
    "verify",
)
# The call a span must hold, for each span holding the first call, so that the
# record's durability ran inside the timed op.
DURABILITY_CALLS = {
    Durability.FSYNC: ("write", "fsync"),
    Durability.CLOSE: ("open", "close"),
}
UNSTONEWALLED: Mapping[str, frozenset[str]] = {"swarm.board": frozenset({"race"})}
"""The measured phases, by scenario, that take no stonewall by design, as the
scenario's `duration_s` docstring says."""
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC


@dataclass(frozen=True)
class Check:
    """One check's result. `phase` is the measured phase it covers, the names of a
    lead phase and its co-phases joined by `+` for a shared window, or None for
    the whole case. `ok` is None when the check does not apply, and `detail` says
    why or gives the observed and wanted values."""

    id: CheckId
    phase: str | None
    ok: bool | None
    detail: str


@dataclass(frozen=True)
class PhaseShape:
    """What one measured phase, or one shared window named as `Check.phase` names
    it, did. `calls_per_op` counts the storage calls inside its op spans by `os`
    function, divided by `ops`."""

    name: str
    ops: int
    bytes: int
    wall_ns: int
    calls_per_op: dict[str, float]


@dataclass(frozen=True)
class CaseVerdict:
    """Every check of one run with `params` on `ranks` thread ranks. `ok` is true
    when no check is false. `phases` holds the shape of each measured phase of rank
    0, then of rank 1, and so on."""

    params: dict[str, Any]
    ok: bool
    checks: tuple[Check, ...]
    phases: tuple[PhaseShape, ...]
    ranks: int = 1


@dataclass(frozen=True)
class Verdict:
    """A scenario's verdict over its cases. `exempt` is its reason from the contract
    file, or None when it is checked."""

    scenario: str
    exempt: str | None
    ok: bool
    cases: tuple[CaseVerdict, ...]


class Span(NamedTuple):
    """The indices `[start, end)` into a rank's `calls` of the calls it made during
    one op span, or one `run_phase` call, and the index `phase` of that `run_phase`
    call. Each rank's runner calls `run_phase` once per phase window, a record phase
    and the co-phases that share its window, in order, so the index finds a span's
    window even when phase names repeat."""

    phase: int
    start: int
    end: int


_OpSpan = Callable[
    [Recorder, int, str | None], contextlib.AbstractContextManager[OpHandle]
]
"""The signature of `Recorder.op`, which `_traced_op` wraps."""


_current = threading.local()
"""Holds `rank`, the `_Rank` whose `run_job` runs on this thread, during a run."""


class _Rank:
    """One rank of a run over the directory `target`, on its own thread and its own
    `FakeClock`: the step it runs, a key of `PRIME_COSTS`, the storage calls it
    made, the argv of each `spawn` call by the call's index, the storage fds it
    holds open with their paths, whether each path outside `target` that it named
    existed before its first call, the index of the `run_phase` call it is in, its
    op spans, the spans of those that raised with the errno name of each `OSError`
    or None, or that `OpHandle.fail` failed with the name it gave, those that
    `OpHandle.discard` discarded and that neither raised nor failed, the errno
    name that `Recorder.end_at_last_op` gave each `run_phase` call that called it,
    its `run_phase` windows and the name of each one's phase, the ns each window
    slept, and the context its `setup` was given."""

    def __init__(self, index: int, target: str) -> None:
        self.index = index
        self.target = target
        self.clock = FakeClock()
        self.mode = "runner"
        self.calls: list[FakeCall] = []
        self.argvs: dict[int, list[str]] = {}
        self.fds: dict[int, str] = {}
        self.outside: dict[str, bool] = {}
        self.phase: int | None = None
        self.spans: list[Span] = []
        self.raised: dict[Span, str | None] = {}
        self.discarded: set[Span] = set()
        self.cut: dict[int, str] = {}
        self.windows: list[Span] = []
        self.phase_names: list[str] = []
        self.sleep_ns: Counter[int] = Counter()
        self.ctx: RunContext | None = None

    def saw(self, path: str) -> None:
        """Note, for a `path` outside the target, whether it existed before the
        rank's first call on it, so the clean check can tell what the run made."""
        full = os.path.abspath(path)
        if os.path.commonpath([full, self.target]) != self.target:
            self.outside.setdefault(full, os.path.lexists(full))

    def log(self, op: str, path: str, flags: int = 0) -> None:
        """Advance the clock by the cost of `mode` and log the call. A call logs
        before it runs, because a call that raises still costs time, and the window
        rule needs one `FakeCall` per clock advance."""
        self.clock.advance(PRIME_COSTS[self.mode])
        self.calls.append(FakeCall(self.mode, op, path, 0, flags))

    def moved(self, nbytes: int) -> None:
        """Set the bytes that the call just logged moved."""
        self.calls[-1] = dataclasses.replace(self.calls[-1], nbytes=nbytes)

    def sleep(self, ns: int) -> None:
        self.clock.advance(ns)
        if self.phase is not None:
            self.sleep_ns[self.phase] += ns


def _this_rank() -> _Rank | None:
    """The `_Rank` whose `run_job` runs on this thread, or None on any other thread."""
    rank: _Rank | None = getattr(_current, "rank", None)
    return rank


def _path_call(name: str, path_arg: int = 0) -> Callable[..., Any]:
    """`os.<name>`, which on a rank's thread first logs the call on the path in
    argument `path_arg`."""
    real = getattr(os, name)

    def call(self: _TracedOs, *args: Any, **kwargs: Any) -> Any:
        if (rank := _this_rank()) is not None:
            path = os.fspath(args[path_arg])
            rank.saw(path)
            rank.log(name, path)
        return real(*args, **kwargs)

    return call


def _fd_call(name: str, moves: bool = False, fd_arg: int = 0) -> Callable[..., Any]:
    """`os.<name>`, which on a rank's thread and an fd in argument `fd_arg` that the
    rank's `open` returned first logs the call on the fd's path, and with `moves`
    then sets the bytes that the call returned or moved."""
    real = getattr(os, name)

    def call(self: _TracedOs, *args: Any, **kwargs: Any) -> Any:
        rank = _this_rank()
        path = None if rank is None else rank.fds.get(args[fd_arg])
        if rank is None or path is None:
            return real(*args, **kwargs)
        rank.log(name, path)
        result = real(*args, **kwargs)
        if moves:
            rank.moved(len(result) if isinstance(result, bytes) else result)
        return result

    return call


class _TracedOs:
    """The `os` of the traced modules during a run. On a rank's thread, each call
    this class defines is logged on the rank and then runs on the kernel, except an
    open of the null device, which holds no file on the target, a call on an fd
    that the rank's `open` did not return, such as a pipe's, and `fdopen`, which
    logs nothing itself and, in a mode of `OPEN_FLAGS`, returns a file object over
    a storage fd whose IO logs. Every other attribute, such as `os.walk`, is the
    real `os`'s."""

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def open(self, path: str | os.PathLike[str], flags: int, mode: int = 0o777) -> int:
        rank = _this_rank()
        if rank is None or os.fspath(path) == os.devnull:
            return os.open(path, flags, mode)
        name = os.fspath(path)
        rank.saw(name)
        rank.log("open", name, flags)
        fd = os.open(name, flags, mode)
        rank.fds[fd] = name
        return fd

    def close(self, fd: int) -> None:
        rank = _this_rank()
        if rank is not None and (path := rank.fds.pop(fd, None)) is not None:
            rank.log("close", path)
        os.close(fd)

    def fdopen(self, fd: int, mode: str = "r", buffering: int = -1, **kw: Any) -> Any:
        rank = _this_rank()
        if rank is None or fd not in rank.fds or mode not in OPEN_FLAGS:
            return os.fdopen(fd, mode, buffering, **kw)
        return _file_object(fd, mode, buffering, kw.get("closefd", True))

    read = _fd_call("read", moves=True)
    readv = _fd_call("readv", moves=True)
    pread = _fd_call("pread", moves=True)
    write = _fd_call("write", moves=True)
    writev = _fd_call("writev", moves=True)
    pwrite = _fd_call("pwrite", moves=True)
    # A copy logs on the fd its bytes land in, the file a perturbation should change.
    sendfile = _fd_call("sendfile", moves=True)
    # CPython has `os.copy_file_range` only where the C library has the call, so the
    # traced `os` lacks it there too, as `workflow.require_copy_file_range` checks.
    if hasattr(os, "copy_file_range"):
        copy_file_range = _fd_call("copy_file_range", moves=True, fd_arg=1)
    fsync = _fd_call("fsync")
    fdatasync = _fd_call("fdatasync")
    fstat = _fd_call("fstat")
    stat = _path_call("stat")
    lstat = _path_call("lstat")
    readlink = _path_call("readlink")
    utime = _path_call("utime")
    scandir = _path_call("scandir")
    listdir = _path_call("listdir")
    mkdir = _path_call("mkdir")
    # One call however many directories it makes, as the scenario sees it.
    makedirs = _path_call("makedirs")
    rmdir = _path_call("rmdir")
    unlink = _path_call("unlink")
    # A call that makes a name logs on that name.
    rename = _path_call("rename", path_arg=1)
    replace = _path_call("replace", path_arg=1)
    link = _path_call("link", path_arg=1)


_OS = _TracedOs()


class _TracedFile(io.RawIOBase):
    """The raw file under a file object that a traced module opens on a rank's
    thread with `open` or `os.fdopen`, in mode `rb` or a write mode of `OPEN_FLAGS`.
    It reads, writes, and closes its fd through `_TracedOs`, so IO that a library
    such as torch does through the file object logs as `readv`, `write`, and `close`
    calls."""

    def __init__(self, fd: int, mode: str, closefd: bool) -> None:
        super().__init__()
        self._fd, self._mode, self._closefd = fd, mode, closefd

    def readable(self) -> bool:
        return self._mode == "rb"

    def writable(self) -> bool:
        return self._mode != "rb"

    def seekable(self) -> bool:
        return True

    def fileno(self) -> int:
        return self._fd

    def readinto(self, buffer: Any) -> int:
        nbytes: int = _OS.readv(self._fd, [buffer])
        return nbytes

    def write(self, data: Any) -> int:
        nbytes: int = _OS.write(self._fd, data)
        return nbytes

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        return os.lseek(self._fd, offset, whence)

    def close(self) -> None:
        if not self.closed and self._closefd:
            _OS.close(self._fd)
        super().close()


def _file_object(fd: int, mode: str, buffering: int, closefd: bool) -> Any:
    """A file object in `mode` over the storage fd `fd`, buffered as `open` buffers
    it unless `buffering` is 0."""
    raw = _TracedFile(fd, mode, closefd)
    if buffering == 0:
        return raw
    return io.BufferedReader(raw) if mode == "rb" else io.BufferedWriter(raw)


# The binary modes whose file objects the checker logs, and the flags `open` passes
# to open(2) for each.
OPEN_FLAGS = {
    "rb": os.O_RDONLY,
    "wb": os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
    "ab": os.O_WRONLY | os.O_CREAT | os.O_APPEND,
    "xb": os.O_WRONLY | os.O_CREAT | os.O_EXCL,
}


def _traced_open(
    file: Any, mode: str = "r", buffering: int = -1, *args: Any, **kwargs: Any
) -> Any:
    """The builtin `open` of the traced modules during a run. On a rank's thread, an
    open of a path in a mode of `OPEN_FLAGS`, with no other argument but
    `buffering`, opens the path through `_TracedOs` and returns a file object over
    it. Any other open is the builtin's, unlogged."""
    plain = mode in OPEN_FLAGS and not isinstance(file, int) and not (args or kwargs)
    if _this_rank() is None or not plain:
        return open(file, mode, buffering, *args, **kwargs)
    fd = _OS.open(file, OPEN_FLAGS[mode] | os.O_CLOEXEC, 0o666)
    return _file_object(fd, mode, buffering, True)


class _TracedSubprocess:
    """The `subprocess` of the traced modules during a run. On a rank's thread
    `Popen` first logs one `spawn` call on the program it starts, and keeps its argv,
    while the child's own calls run unlogged. Every other attribute is the real
    `subprocess`'s."""

    def __getattr__(self, name: str) -> Any:
        return getattr(subprocess, name)

    def Popen(self, args: Any, *rest: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        if (rank := _this_rank()) is not None:
            argv = [args] if isinstance(args, str | bytes | os.PathLike) else args
            rank.log("spawn", os.fsdecode(argv[0]))
            rank.argvs[len(rank.calls) - 1] = [os.fsdecode(a) for a in argv]
        return subprocess.Popen(args, *rest, **kwargs)


F = TypeVar("F", bound=Callable[..., Any])


def _in_mode(mode: str, fn: F) -> F:
    """`fn`, run with its rank in step `mode` and then back in the step it was
    called in."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        rank = _this_rank()
        assert rank is not None, f"{fn.__name__} off a rank's thread"
        caller, rank.mode = rank.mode, mode
        try:
            return fn(*args, **kwargs)
        finally:
            rank.mode = caller

    return cast(F, wrapper)


def _errno_name(err: BaseException) -> str | None:
    """The errno name `Recorder` records for `err`, or None when it is no
    `OSError`."""
    if not isinstance(err, OSError):
        return None
    return (
        "OSError"
        if err.errno is None
        else errno.errorcode.get(err.errno, str(err.errno))
    )


def _window_end(rank: _Rank, index: int) -> int:
    """The index into `rank.calls` where the window of `run_phase` call `index`
    ends: after its last call, or, when it called `Recorder.end_at_last_op`, after
    its last span that completed or raised an `OSError` of another errno, or its
    first span when none did, as `Recorder.finish` ends that window. A discarded
    span counts as no span, since `Recorder.finish` knows no end of it."""
    if index not in rank.cut:
        return len(rank.calls)
    spans = [s for s in rank.spans if s.phase == index and s not in rank.discarded]
    kept = [
        s
        for s in spans
        if s not in rank.raised or rank.raised[s] not in (None, rank.cut[index])
    ]
    return kept[-1].end if kept else spans[0].end if spans else len(rank.calls)


def _traced_end_at_last_op(end_at_last_op: Callable[[Recorder, str], None]) -> Any:
    """`Recorder.end_at_last_op`, with the `run_phase` call it ends noted on its
    rank."""

    def traced(rec: Recorder, errno_name: str) -> None:
        rank = _this_rank()
        assert rank is not None and rank.phase is not None, (
            "end_at_last_op outside run_phase"
        )
        rank.cut[rank.phase] = errno_name
        end_at_last_op(rec, errno_name)

    return traced


def _traced_run_phase(run_phase: Callable[..., None]) -> Callable[..., None]:
    """`run_phase` in step `gap`, with its window logged on its rank."""

    def traced(scenario: Any, phase: PhaseSpec, *args: Any) -> None:
        rank = _this_rank()
        assert rank is not None, "run_phase off a rank's thread"
        start, index = len(rank.calls), len(rank.windows)
        rank.phase, rank.mode = index, "gap"
        rank.phase_names.append(phase.name)
        try:
            run_phase(scenario, phase, *args)
        finally:
            rank.phase, rank.mode = None, "runner"
            rank.windows.append(Span(index, start, _window_end(rank, index)))

    return traced


def _traced_op(op: _OpSpan) -> _OpSpan:
    """`Recorder.op` with each span in step `measured`, logged on its rank."""

    @contextlib.contextmanager
    def traced(
        rec: Recorder, nbytes: int, path: str | None = None
    ) -> Iterator[OpHandle]:
        rank = _this_rank()
        assert rank is not None and rank.phase is not None, (
            "an op span outside run_phase"
        )
        with op(rec, nbytes, path) as handle:
            start = len(rank.calls)
            rank.mode = "measured"
            raised: BaseException | None = None
            try:
                yield handle
            except BaseException as err:
                raised = err
                raise
            finally:
                rank.mode = "gap"
                span = Span(rank.phase, start, len(rank.calls))
                rank.spans.append(span)
                if raised is not None:
                    rank.raised[span] = _errno_name(raised)
                elif handle._failed is not None:
                    rank.raised[span] = handle._failed
                elif handle._discarded:
                    rank.discarded.add(span)

    return traced


def _no_syncfs(fd: int) -> int:
    """Stand in for libc's `syncfs`, which waits for every dirty page of the
    filesystem of `fd` (syncfs(2)), those of other processes too, so its time is
    theirs. The checker logs and times no `syncfs`, so this returns 0 at once."""
    return 0


def _as_is(
    policy: CachePolicy,
    paths: Sequence[str],
    sizes: Sequence[int] | None,
) -> Prepared:
    info = CacheInfo(policy="as-is", drop_method="none", residency_before_pct=0.0)
    return Prepared(info, [0] * len(paths))


def _contract() -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(CONTRACT_PATH.read_text())
    return doc


def _params_check(cls: type[Scenario[Any]]) -> Check:
    if not issubclass(cls.Params, ParamsBase):
        return Check("params", None, False, f"{cls.Params.__name__} is no ParamsBase")
    fields = cls.Params.model_fields
    bare = sorted(name for name, f in fields.items() if not f.description)
    if bare:
        return Check("params", None, False, f"no description: {', '.join(bare)}")
    return Check("params", None, True, f"{len(fields)} fields, each with a description")


def _version_check(cls: type[Scenario[Any]]) -> Check:
    version = getattr(cls, "version", None)
    if type(version) is int and version >= 1:
        return Check("version", None, True, f"version {version}")
    return Check("version", None, False, f"version is {version!r}, want an int >= 1")


def _docs_check(name: str) -> Check:
    current = (TREE / SCENARIOS_MD).read_text()
    if GENERATED[SCENARIOS_MD](current) == current:
        return Check("docs", None, True, f"{SCENARIOS_MD} is current")
    detail = f"{SCENARIOS_MD} is stale, run python tools/gen_docs.py"
    page = TREE / ROOT_PAGES / f"{name}.md"
    if page.is_file():
        # tools/gen_docs.py stops at a page that it refuses, so name the page first.
        try:
            page_sections(name, page.read_text())
        except ValueError as exc:
            detail += f", which first exits 1 because {ROOT_PAGES}/{exc}"
    return Check("docs", None, False, detail)


def _lockstep_reads(
    calls: Sequence[FakeCall], window: Span, workdir: Path, globs: Sequence[str]
) -> set[int]:
    """The indices of the calls in `window` that the `reads` of a row of
    `smoke.LOCKSTEP_PHASES` let sit between op spans: a `stat`, or an open without
    write flags and a `read`, `pread`, or `close` on its path, of a path that matches
    one of `globs` relative to `workdir`."""
    allowed: set[int] = set()
    read_only: dict[str, bool] = {}
    for i in range(window.start, window.end):
        op, path = calls[i].op, calls[i].path
        if path is None or not any(
            fnmatch.fnmatchcase(os.path.relpath(path, workdir), g) for g in globs
        ):
            continue
        if op == "open":
            read_only[path] = not calls[i].flags & WRITE_FLAGS
        if op == "stat" or (
            op in ("open", "read", "pread", "close") and read_only.get(path, False)
        ):
            allowed.add(i)
    return allowed


def _phase_checks(
    phase: Mapping[str, Any],
    window: Span,
    rank: _Rank,
    child_op: bool,
    globs: Sequence[str],
) -> tuple[list[Check], PhaseShape]:
    """Return the `window`, `gap`, `bytes`, and `ops` checks of one measured phase
    window on `rank`, given in `phase` its name, its lead's `child` record, the
    rank's `wall_ns`, and `bytes` and `ops` summed over the window's phases, and
    given the rank's `run_phase` call `window`, whether the lead's op is one child
    process, and the `reads` globs of the lead's `smoke.LOCKSTEP_PHASES` row, and its
    shape."""
    name, calls = phase["name"], rank.calls
    spans = [s for s in rank.spans if s.phase == window.phase and s.end <= window.end]
    in_span = [c for s in spans for c in calls[s.start : s.end]]
    gaps = [i for i in range(window.start, window.end) if calls[i].mode == "gap"]
    cleanup = sum(calls[i].mode == "cleanup" for i in range(window.start, window.end))
    sleep_ns = rank.sleep_ns[window.phase]

    want = (
        PRIME_COSTS["measured"] * len(in_span)
        + PRIME_COSTS["gap"] * len(gaps)
        + PRIME_COSTS["cleanup"] * cleanup
        + sleep_ns
    )
    sign = "=" if phase["wall_ns"] == want else "!="
    window_detail = (
        f"wall {phase['wall_ns']} ns {sign} {len(in_span)} span calls x "
        f"{PRIME_COSTS['measured']} + {len(gaps)} gap calls x {PRIME_COSTS['gap']} "
    )
    if cleanup:
        window_detail += f"+ {cleanup} cleanup calls x {PRIME_COSTS['cleanup']} "
    window_detail += f"+ {sleep_ns} ns sleep"
    first, last = (spans[0].start, spans[-1].end) if spans else (window.end, window.end)
    before = sum(i < first for i in gaps)
    after = sum(i >= last for i in gaps)
    reads: set[int] = set()
    if globs:
        assert rank.ctx is not None, f"rank {rank.index} ran no setup"
        reads = _lockstep_reads(calls, window, rank.ctx.workdir, globs)
    allowed = sum(first <= i < last for i in reads.intersection(gaps))
    between = len(gaps) - before - after - allowed
    allowance = f"{allowed} lockstep reads allowed, " if globs else ""
    gap_detail = (
        f"{between} calls between op spans, {allowance}{before} before the first, "
        f"{after} after the last"
    )
    moved = sum(c.nbytes for c in in_span)
    empty = sum(s.start == s.end for s in spans)
    checks = [
        Check("window", name, sign == "=", window_detail),
        Check("gap", name, between == 0, gap_detail),
        _child_bytes_check(name, phase["bytes"], phase["child"])
        if child_op
        else Check(
            "bytes",
            name,
            phase["bytes"] == moved,
            f"record {phase['bytes']} bytes, moved {moved} in op spans",
        ),
        Check(
            "ops",
            name,
            empty == 0,
            f"{len(spans)} ops, {empty} without a storage call",
        ),
    ]
    ops = phase["ops"]
    per_op = Counter(c.op for c in in_span)
    shape = PhaseShape(
        name,
        ops,
        phase["bytes"],
        phase["wall_ns"],
        {op: n / ops for op, n in sorted(per_op.items())} if ops else {},
    )
    return checks, shape


def _child_bytes_check(
    name: str, nbytes: int, child: Mapping[str, Any] | None
) -> Check:
    """The `bytes` check of child phase `name`, whose children's calls no rank logs:
    want the rank's `nbytes` at most what the phase's children read and wrote. The
    checker's ranks are threads of one process, so `child.io` holds every rank's
    children, and the rule is only an upper bound."""
    if child is None or child["io"] is None:
        why = "no child record" if child is None else child["io_unknown"]
        return Check("bytes", name, None, f"child io not recorded: {why}")
    read, wrote = child["io"]["rchar"], child["io"]["wchar"]
    return Check(
        "bytes",
        name,
        nbytes <= read + wrote,
        f"the rank records {nbytes} bytes; the children of all ranks read {read} "
        f"and wrote {wrote}",
    )


def _child_check(
    phase: Mapping[str, Any], window: Span, rank: _Rank, child_op: bool
) -> Check:
    """The `child` check of one measured phase window on `rank`, given the record of
    its lead `phase` under the window's name, the rank's `run_phase` call `window`,
    and whether the lead's op is one child process. Such a phase wants one spawn in each op span, a `child` record,
    with io, that counts one child per op, and `cleanup` calls only after an op.
    Any other phase wants no `cleanup` call."""
    name, calls = phase["name"], rank.calls
    spans = [s for s in rank.spans if s.phase == window.phase]
    spawns = [sum(c.op == "spawn" for c in calls[s.start : s.end]) for s in spans]
    cleanup = [i for i in range(window.start, window.end) if calls[i].mode == "cleanup"]
    if not child_op:
        if cleanup:
            detail = (
                f"{len(cleanup)} cleanup calls in a phase whose op is not one child"
            )
            return Check("child", name, False, detail)
        if sum(spawns):
            detail = (
                f"{sum(spawns)} spawns in {len(spans)} ops, whose op is not one child"
            )
            return Check("child", name, None, detail)
        return Check("child", name, None, "no child op")
    if wrong := sum(n != 1 for n in spawns):
        detail = f"{wrong} of {len(spans)} ops hold other than one spawn"
        return Check("child", name, False, detail)
    child = phase["child"]
    if child is None:
        return Check("child", name, False, "no child record")
    if child["children"] != phase["ops"]:
        detail = (
            f"the child record of all ranks counts {child['children']} children for "
            f"{phase['ops']} ops"
        )
        return Check("child", name, False, detail)
    if child["io"] is None:
        return Check(
            "child", name, False, f"child io not recorded: {child['io_unknown']}"
        )
    first_end = spans[0].end if spans else window.end
    if early := sum(i < first_end for i in cleanup):
        detail = f"{early} cleanup calls before the first op ends"
        return Check("child", name, False, detail)
    return Check(
        "child",
        name,
        True,
        f"{len(spans)} ops of the rank hold one spawn each, {len(cleanup)} cleanup "
        f"calls follow them; the child record of all ranks counts "
        f"{child['children']} children for {phase['ops']} ops, io recorded",
    )


def _named(calls: Sequence[FakeCall]) -> Iterator[tuple[FakeCall, str]]:
    """Yield each call that names a path, with the path, from the last call back."""
    for call in reversed(calls):
        if call.path is not None:
            yield call, call.path


def _flip_first_byte(path: str) -> str:
    with open(path, "r+b") as f:
        first = f.read(1)[0]
        f.seek(0)
        f.write(bytes([first ^ 0xFF]))
    return path


def _flip_content(calls: Sequence[FakeCall]) -> str | None:
    for call, path in _named(calls):
        if call.nbytes and os.path.isfile(path) and os.path.getsize(path):
            return _flip_first_byte(path)
    return None


def _remove_created(calls: Sequence[FakeCall]) -> str | None:
    for call, path in _named(calls):
        if call.op == "open" and call.flags & os.O_CREAT and os.path.isfile(path):
            os.unlink(path)
            return path
        if call.op == "mkdir" and os.path.isdir(path) and not os.listdir(path):
            os.rmdir(path)
            return path
    return None


def _remove_read(calls: Sequence[FakeCall]) -> str | None:
    for call, path in _named(calls):
        if call.op in ("stat", "open") and os.path.isfile(path):
            os.unlink(path)
            return path
        if call.op == "scandir" and os.path.isdir(path):
            listed = sorted(e.path for e in os.scandir(path) if e.is_file())
            if listed:
                os.unlink(listed[-1])
                return listed[-1]
    return None


def _recreate_removed(calls: Sequence[FakeCall]) -> str | None:
    for call, path in _named(calls):
        if call.op == "unlink" and not os.path.lexists(path):
            Path(path).touch()
            return path
        if call.op == "rmdir" and not os.path.lexists(path):
            os.mkdir(path)
            return path
    return None


def _remove_renamed(calls: Sequence[FakeCall]) -> str | None:
    for call, path in _named(calls):
        if call.op in ("rename", "replace") and os.path.isfile(path):
            os.unlink(path)
            return path
    return None


Perturbation = Callable[[Sequence[FakeCall]], str | None]
# The `verify` check's ways to change the state on disk that the measured calls left,
# tried in order. Each scans the calls from the last back, changes the state for the
# first one it matches, and returns the path it changed, or returns None.
PERTURBATIONS: tuple[tuple[str, Perturbation], ...] = (
    ("content", _flip_content),
    ("created", _remove_created),
    ("read", _remove_read),
    ("removed", _recreate_removed),
    ("renamed", _remove_renamed),
)


def _flip_child_output(
    ranks: Sequence[_Rank], child_phases: frozenset[str]
) -> str | None:
    """Scan the spawns in the op spans of `child_phases`, from the last back, and in
    each its argv from the last item back, for a directory under the target. Flip
    the first byte of the last nonempty file of the first one found, in a sorted
    walk that skips `.git` and `__pycache__`, and return its path, or None when no
    argv names such a directory. No verify checks git's own files or Python's
    bytecode, which Python rebuilds when it changes."""
    argvs = [
        rank.argvs[i]
        for rank in ranks
        for s in rank.spans
        if rank.phase_names[s.phase] in child_phases
        for i in range(s.start, s.end)
        if i in rank.argvs
    ]
    target = ranks[0].target
    for item in (item for argv in reversed(argvs) for item in reversed(argv)):
        top = os.path.abspath(item)
        if not os.path.isdir(top) or os.path.commonpath([top, target]) != target:
            continue
        last = None
        for d, dirs, files in os.walk(top):
            dirs[:] = sorted(n for n in dirs if n not in (".git", "__pycache__"))
            for path in (os.path.join(d, name) for name in sorted(files)):
                if not os.path.islink(path) and os.path.getsize(path):
                    last = path
        if last is not None:
            return _flip_first_byte(last)
    return None


def _perturb(ranks: Sequence[_Rank], child_phases: frozenset[str]) -> str | None:
    """Apply the first perturbation that matches the measured calls of `ranks`, rank
    by rank, then `_flip_child_output` on the spawns of `child_phases`, and return
    `<rule> <basename>`, or None when none matches."""
    measured = [c for rank in ranks for c in rank.calls if c.mode == "measured"]
    for rule, perturb in PERTURBATIONS:
        path = perturb(measured)
        if path is not None:
            return f"{rule} {os.path.basename(path)}"
    path = _flip_child_output(ranks, child_phases)
    return None if path is None else f"child {os.path.basename(path)}"


@dataclass(frozen=True)
class _Run:
    """One `run_job` of a case on thread ranks. `record` is None when a rank's
    `run_job` raised, `lifecycle` describes the outcome, `kept` says whether the
    target survived, `left` names each path the run left relative to the target,
    under it or created outside it by a logged call, `open_fds` counts the storage
    fds it left open, and `perturbed` names the perturbation applied before
    `verify`, if any."""

    code: int | None
    record: dict[str, Any] | None
    lifecycle: str
    ranks: tuple[_Rank, ...]
    kept: bool
    left: tuple[str, ...]
    open_fds: int
    perturbed: str | None

    @property
    def ok(self) -> bool:
        return (
            self.code == 0 and self.record is not None and self.record["status"] == "ok"
        )


def _left(target: Path, ranks: Sequence[_Rank]) -> list[str]:
    """Return each path under `target`, and each path outside it that a rank named
    in a logged call, that did not exist before, and that exists now, relative to
    `target`."""
    under = [
        os.path.join(d, name)
        for d, dirs, files in os.walk(target)
        for name in [*dirs, *files]
    ]
    made = {
        path
        for rank in ranks
        for path, existed in rank.outside.items()
        if not existed and os.path.lexists(path)
    }
    return sorted(os.path.relpath(p, target) for p in [*under, *made])


def _run(
    name: str,
    cls: type[Scenario[Any]],
    params: Mapping[str, Any],
    ranks: int,
    perturb: bool,
) -> _Run:
    """Run the case once on `ranks` thread ranks over a temporary target and trace
    it. With `perturb`, apply `_perturb` once every rank has reached `verify` and
    before any rank verifies."""
    errors: dict[int, Exception] = {}
    perturbed: str | None = None
    barrier = threading.Barrier(ranks)
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        target, out = Path(tmp) / "target", Path(tmp) / "out"
        target.mkdir()
        state = tuple(_Rank(index, str(target)) for index in range(ranks))
        # A scenario's inherited methods call the `os` of the module defining them,
        # and its helpers the `os` of any scenario module or of the storage modules
        # its reads and writes go through.
        modules = {sys.modules[c.__module__] for c in cls.__mro__}
        modules |= {m for n, m in [*sys.modules.items()] if n.startswith(SCENARIO_PKG)}
        modules |= {
            prism_bench.storage.faults,
            prism_bench.storage.posix,
            prism_bench.runner,
        }
        traced = {"os": _OS, "subprocess": _TracedSubprocess()}
        for module in modules:
            for attr, stand_in in traced.items():
                if hasattr(module, attr):
                    mp.setattr(module, attr, stand_in)
            # Shadows the builtin `open`, in each module but `builtins` itself,
            # the module of `object`, which binds it.
            if not hasattr(module, "open"):
                mp.setattr(module, "open", _traced_open, raising=False)
        run_phase = cls.run_phase
        for method in ("setup", "verify", "teardown"):
            mp.setattr(cls, method, _in_mode(method, getattr(cls, method)))
        if (release := getattr(cls, "release", None)) is not None:
            mp.setattr(cls, "release", _in_mode("teardown", release))
        mp.setattr(cls, "run_phase", _traced_run_phase(run_phase))
        setup = cls.setup

        def keeping_ctx(scenario: Any, ctx: RunContext, params: Any) -> None:
            rank = _this_rank()
            assert rank is not None, "setup off a rank's thread"
            rank.ctx = ctx
            setup(scenario, ctx, params)

        mp.setattr(cls, "setup", keeping_ctx)
        mp.setattr(Recorder, "op", _traced_op(Recorder.op))
        mp.setattr(prism_bench.storage.cache._libc, "syncfs", _no_syncfs)
        mp.setattr(
            Recorder, "end_at_last_op", _traced_end_at_last_op(Recorder.end_at_last_op)
        )
        if perturb:
            verify = cls.verify

            def perturbing(scenario: Any, ctx: RunContext, params: ParamsBase) -> Any:
                nonlocal perturbed
                barrier.wait()
                if _this_rank() is state[0]:
                    perturbed = _perturb(state, _child_phases(cls, params))
                barrier.wait()
                return verify(scenario, ctx, params)

            mp.setattr(cls, "verify", perturbing)
        child = prism_bench.scenarios.child
        mp.setattr(child, "_group_live", _in_mode("cleanup", child._group_live))
        mp.setattr(child, "_run_delay", _in_mode("cleanup", child._run_delay))
        # With PRISM_CHILD_GROUPS set, each child op also reads the child's stat
        # inside its span, so the window detail would depend on the caller's
        # environment.
        mp.delenv("PRISM_CHILD_GROUPS", raising=False)
        prepare = _in_mode("cache", _as_is)

        def rank_main(index: int, rdzv: str) -> int:
            rank = _current.rank = state[index]
            environ = {
                "PRISM_RANK": str(index),
                "PRISM_WORLD_SIZE": str(ranks),
                "PRISM_LOCAL_RANK": str(index),
                "PRISM_LOCAL_WORLD_SIZE": str(ranks),
                "PRISM_RDZV": rdzv,
            }
            try:
                return run_job(
                    name,
                    str(target),
                    params,
                    out,
                    environ=environ,
                    clock=rank.clock,
                    sleep=rank.sleep,
                    prepare_cache=prepare,
                )
            except Exception as err:
                errors[index] = err
                raise RankGone from err
            finally:
                _current.rank = None

        # The lifecycle detail carries the error the runner prints.
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            codes = run_thread_ranks(ranks, rank_main)
        code: int | None
        if errors:
            index = min(errors)
            err = errors[index]
            code, record = None, None
            lifecycle = f"run_job raised {type(err).__name__}: {err}"
            if ranks > 1:
                lifecycle = f"rank {index} {lifecycle}"
        else:
            # Raw tool output, if kept, sits in a directory beside the record.
            [path] = out.glob("*.json")
            record = json.loads(path.read_text())
            code = codes[0]
            lifecycle = f"exit {code}, status {record['status']}"
            if record["error"] is not None:
                lifecycle += (
                    f", {record['error']['kind']}: {record['error']['message']}"
                )
        kept, left = target.is_dir(), _left(target, state)
    open_fds = sum(len(rank.fds) for rank in state)
    return _Run(code, record, lifecycle, state, kept, tuple(left), open_fds, perturbed)


def _child_phases(cls: type[Scenario[Any]], params: ParamsBase) -> frozenset[str]:
    """The phases of `cls` whose op is one child process under `params`, none when
    it names none."""
    phases = getattr(cls, "child_phases", ())
    return frozenset(phases(params) if callable(phases) else phases)


def _reads_check(ranks: Sequence[_Rank]) -> Check:
    """Want each rank's `verify` to make a call on each path of its `verify` read
    set, or on a path under it."""
    named = 0
    for rank in ranks:
        assert rank.ctx is not None, f"rank {rank.index} ran no setup"
        paths = [os.path.abspath(p) for p in rank.ctx.read_sets.get("verify", [])]
        reached = {
            os.path.abspath(c.path)
            for c in rank.calls
            if c.mode == "verify" and c.path is not None
        }
        unread = [
            p
            for p in paths
            if not any(r == p or r.startswith(p + os.sep) for r in reached)
        ]
        if unread:
            first = os.path.relpath(unread[0], rank.ctx.workdir)
            return Check(
                "reads",
                None,
                False,
                f"rank {rank.index}: verify reads {len(paths) - len(unread)} of "
                f"{len(paths)} paths of its read set, first unread {first}",
            )
        named += len(paths)
    if not named:
        return Check("reads", None, None, "no verify read set")
    return Check(
        "reads", None, True, f"verify reads {named} of {named} paths of its read sets"
    )


def _durability_check(
    name: str, durability: str | None, spans: list[set[str]], after: Sequence[FakeCall]
) -> Check:
    """The `durability` check of measured phase `name`, given the record's
    `durability`, the `os` functions each op span called, and the calls between the
    phase's `run_phase` and the next."""
    if durability is None:
        return Check("durability", name, None, "no durability recorded")
    rule = Durability(durability)
    if rule is Durability.NONE:
        closing = sum("close" in span for span in spans)
        closed = sum(c.mode == "runner" and c.op == "close" for c in after)
        detail = f"runner closed {closed} fds after t1"
        if closing:
            detail = f"{closing} of {len(spans)} ops close inside the span, {detail}"
        return Check("durability", name, closing == 0 and closed > 0, detail)
    trigger, action = DURABILITY_CALLS[rule]
    holding = [span for span in spans if trigger in span]
    lacking = sum(action not in span for span in holding)
    return Check(
        "durability",
        name,
        lacking == 0,
        f"{lacking} of {len(holding)} ops lack {action} inside the span",
    )


def _stonewall_check(
    name: str,
    cls: type[Scenario[Any]],
    params: Mapping[str, Any],
    ranks: int,
    phases: Sequence[Mapping[str, Any]],
) -> Check:
    """Rerun the case with `duration_s: 1e-09`, a 1 ns stonewall. `op_range` always
    yields op 0 and the first op costs at least 7 ns, so in each compliant measured
    phase each rank that runs ops stops after exactly one, which the detail gives as
    the ops of each rank joined by `+`. `_check_co_phases` in the runner requires a
    co-phase to have its lead's `stonewall_ns`, and the phases of one window share
    its stonewall, so each rank's ops summed over the window's phases must be at
    most 1: a co-phase op that starts after the stonewall, as a second look in a
    consumer's pass would, counts as a second. A lead in `UNSTONEWALLED` wants no
    stonewall and has no op limit in its window. The
    check is n/a for a case whose params refuse `duration_s` while each phase of
    the clean run, `phases`, has a `stonewall_ns` of its own, as `metadata.stat`
    with `revisit_s` has."""
    if "duration_s" not in cls.Params.model_fields:
        return Check("stonewall", None, None, "no duration_s param")
    capped = {**params, "duration_s": 1e-09}
    if all(p["stonewall_ns"] is not None for p in phases):
        try:
            validate_model(cls.Params, capped, f"params for {name}")
        except UsageError as err:
            refused = "; ".join(d["msg"] for d in err.details)
            return Check(
                "stonewall", None, None, f"phases set their own stonewall: {refused}"
            )
    run = _run(name, cls, capped, ranks, perturb=False)
    if run.record is None or not run.ok:
        return Check("stonewall", None, False, f"duration_s 1e-09: {run.lifecycle}")
    wrong: list[str] = []
    skipped: list[str] = []
    unstonewalled = UNSTONEWALLED.get(name, ())
    leads = sorted(
        {
            p["window"]
            for p in run.record["phases"]
            if p["window"] and p["window"] not in unstonewalled
        }
    )
    for lead in leads:
        shared = [p for p in run.record["phases"] if lead in (p["name"], p["window"])]
        rows = [sorted(p["per_rank"], key=lambda r: r["rank"]) for p in shared]
        ops = [sum(r["ops"] for r in rank) for rank in zip(*rows)]
        if max(ops) > 1:
            wrong.append(
                f"window of {lead}: ops {'+'.join(map(str, ops))} over its "
                f"{len(shared)} phases, want at most 1 on each rank"
            )
    for p in run.record["phases"]:
        if p["kind"] != "measured":
            continue
        if p["window"] is not None:
            skipped.append(f"{p['name']} (window of {p['window']})")
            continue
        if p["name"] in unstonewalled:
            if p["stonewall_ns"] is not None:
                wrong.append(
                    f"{p['name']}: stonewall_ns {p['stonewall_ns']}, but "
                    "UNSTONEWALLED says it takes none"
                )
            skipped.append(f"{p['name']} (no stonewall by design)")
            continue
        ops = [r["ops"] for r in sorted(p["per_rank"], key=lambda r: r["rank"])]
        if (max(ops), p["stonewall_ns"], p["exhausted_ranks"]) != (1, 1, 0):
            wrong.append(
                f"{p['name']}: ops {'+'.join(map(str, ops))}, stonewall_ns "
                f"{json.dumps(p['stonewall_ns'])}, exhausted_ranks "
                f"{json.dumps(p['exhausted_ranks'])}, want 1, 1, 0"
            )
    if wrong:
        return Check("stonewall", None, False, "; ".join(wrong))
    judged = "every measured phase"
    if skipped:
        judged += f" but {', '.join(skipped)}"
    windows = ", and at most 1 over the phases of each window" if leads else ""
    return Check(
        "stonewall",
        None,
        True,
        f"{judged}: ops 1 on each rank that runs ops, stonewall_ns 1, "
        f"exhausted_ranks 0{windows}",
    )


def _verify_check(
    name: str, cls: type[Scenario[Any]], params: Mapping[str, Any], ranks: int
) -> Check:
    """Rerun the case, perturb the state its measured calls left once every rank
    reaches `verify`, and want exit 4 with kind `verify_mismatch`."""
    run = _run(name, cls, params, ranks, perturb=True)
    if run.perturbed is None:
        return Check("verify", None, None, "no measured state to perturb")
    if run.record is None:
        return Check(
            "verify", None, False, f"perturbed {run.perturbed}: {run.lifecycle}"
        )
    error = run.record["error"]
    kind = None if error is None else error["kind"]
    if run.code == 4 and kind == "verify_mismatch":
        return Check(
            "verify", None, True, f"perturbed {run.perturbed}: verify_mismatch"
        )
    got = f"exit {run.code}" if kind is None else f"exit {run.code} {kind}"
    return Check(
        "verify",
        None,
        False,
        f"perturbed {run.perturbed}: {got}, want exit 4 verify_mismatch",
    )


def run_case(name: str, params: Mapping[str, Any], ranks: int = 1) -> CaseVerdict:
    """Run scenario `name` with `params` through `run_job` on `ranks` ranks over a
    temporary target, and return every check of the run. A passing run is rerun
    once for `verify` and, when `Params` has `duration_s`, once for `stonewall`,
    unless the case's phases set their own stonewall (`_stonewall_check`).

    Each rank is a thread of this process with its own `FakeClock`, so a lock that
    excludes only other processes, as an `fcntl` record lock does (fcntl(2)),
    excludes nothing between ranks. With more than one rank, the `window`, `gap`,
    `bytes`, `ops`, `durability`, and `child` checks of each measured phase run once
    per rank, on its `per_rank` entry and the phase's `child` record, and their
    details start with the rank.

    Raises `UsageError` with kind `unknown_scenario` for a name not in `REGISTRY`, and
    kind `validation` for params the scenario's `Params` rejects. A failed run is the
    `lifecycle` check's verdict, not an exception, and leaves every check that needs
    a finished run n/a.
    """
    cls = load_scenario(name)
    parsed = validate_model(cls.Params, params, f"params for {name}")
    checks = [_params_check(cls), _version_check(cls), _docs_check(name)]
    run = _run(name, cls, params, ranks, perturb=False)
    checks.append(Check("lifecycle", None, run.ok, run.lifecycle))
    if run.record is None or not run.ok:
        checks += [Check(i, None, None, "run failed") for i in RUN_CHECKS]
        return CaseVerdict(dict(params), False, tuple(checks), (), ranks)

    clean = run.kept and not run.left and not run.open_fds
    if clean:
        detail = "storage holds only the target, no open fd"
    else:
        detail = f"left {', '.join(run.left) or 'no path'} and {run.open_fds} open fd"
        if not run.kept:
            detail = f"target removed, {detail}"
    checks.append(Check("clean", None, clean, detail))
    checks.append(_reads_check(run.ranks))
    child_phases = _child_phases(cls, parsed)
    shapes = []
    # Each `run_phase` call runs one window: a lead phase and its co-phases.
    groups: list[list[dict[str, Any]]] = []
    for phase in run.record["phases"]:
        if phase["window"] is None:
            groups.append([phase])
        else:
            groups[-1].append(phase)
    for rank in run.ranks:
        calls, windows = rank.calls, rank.windows
        starts = [w.start for w in windows[1:]] + [len(calls)]
        for group, window, next_start in zip(groups, windows, starts, strict=True):
            if group[0]["kind"] != "measured":
                continue
            shares = [
                r for p in group for r in p["per_rank"] if r["rank"] == rank.index
            ]
            label = "+".join(p["name"] for p in group)
            mine = {
                "name": label,
                "wall_ns": shares[0]["duration_ns"],
                "bytes": sum(r["bytes"] for r in shares),
                "ops": sum(r["ops"] for r in shares),
                "child": group[0]["child"],
            }
            child_op = group[0]["name"] in child_phases
            row = lockstep(name, group[0]["name"], run.record["params"])
            globs = () if row is None else row.reads
            phase_checks, shape = _phase_checks(mine, window, rank, child_op, globs)
            spans = [
                {c.op for c in calls[s.start : s.end]}
                for s in rank.spans
                if s.phase == window.phase
            ]
            phase_checks.append(
                _durability_check(
                    label,
                    run.record["durability"],
                    spans,
                    calls[window.end : next_start],
                )
            )
            lead = {**group[0], "name": label}
            phase_checks.append(_child_check(lead, window, rank, child_op))
            if ranks > 1:
                phase_checks = [
                    dataclasses.replace(c, detail=f"rank {rank.index}: {c.detail}")
                    for c in phase_checks
                ]
            checks += phase_checks
            shapes.append(shape)
    checks += [
        _stonewall_check(name, cls, params, ranks, run.record["phases"]),
        _verify_check(name, cls, params, ranks),
    ]
    ok = all(c.ok is not False for c in checks)
    return CaseVerdict(dict(params), ok, tuple(checks), tuple(shapes), ranks)


def split_case(case: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    """Split a case of the contract file into its params and its `ranks`, the number
    of thread ranks it runs on, 1 when the case has no `ranks`. Raises `UsageError`
    with kind `validation` when `ranks` is not a positive integer."""
    params = dict(case)
    ranks = params.pop("ranks", 1)
    if type(ranks) is not int or ranks < 1:
        raise UsageError(
            ErrorKind.VALIDATION, f"ranks must be a positive integer, got {ranks!r}"
        )
    return params, ranks


def check_scenario(
    name: str, cases: Sequence[Mapping[str, Any]] | None = None
) -> Verdict:
    """Return the verdict of scenario `name` over `cases`, or over its rows in
    `CONTRACT_PATH` when `cases` is None. Each case is params plus an optional
    `ranks`, as `split_case` reads it. An exempt scenario gets only the `params` and
    `docs` checks, in one case with no params.

    Raises `UsageError` with kind `unknown_scenario` for a name not in `REGISTRY`,
    kind `usage` when no case resolves (empty `cases`, or no `cases` and an empty or
    missing contract row) or a case sets `api=fsspec`, and kind `validation` for a
    case whose `ranks` is not a positive integer or whose params its `Params`
    rejects. For a case read from `CONTRACT_PATH`, that message names the case, so
    a module whose params changed points at the row to fit.
    """
    cls = load_scenario(name)
    contract = _contract()
    if name in contract["exempt"]:
        checks = (_params_check(cls), _version_check(cls), _docs_check(name))
        ok = all(c.ok for c in checks)
        case = CaseVerdict({}, ok, checks, ())
        return Verdict(name, contract["exempt"][name], ok, (case,))
    from_contract = cases is None
    if cases is None:
        cases = contract["checked"].get(name, [])
    if not cases:
        # An empty case list would pass with no run at all.
        rel = os.path.relpath(CONTRACT_PATH, TREE)
        raise UsageError(
            ErrorKind.USAGE,
            f"{name} has no case in {rel}; add a row, as python tools/new_scenario.py "
            "does, or pass --set",
        )
    if any(case.get("api") == "fsspec" for case in cases):
        # fsspec calls its own `os`, which no run traces, so the run checks would
        # have no storage calls to compare with the record.
        raise UsageError(
            ErrorKind.USAGE,
            "api=fsspec cannot be checked: the checker does not log fsspec's file "
            "calls; check the posix path",
        )
    runs = []
    for i, case in enumerate(cases, 1):
        try:
            runs.append(run_case(name, *split_case(case)))
        except UsageError as err:
            if from_contract and err.kind is ErrorKind.VALIDATION:
                rel = os.path.relpath(CONTRACT_PATH, TREE)
                where = f"case {i} of {name} in {rel}"
                message = f"{err.message}; fit {where} to the params"
                raise UsageError(err.kind, message, err.rank, err.details) from err
            raise
    verdicts = tuple(runs)
    return Verdict(name, None, all(v.ok for v in verdicts), verdicts)


def main(argv: Sequence[str] | None = None) -> int:
    """Check one scenario and return 0 when it passes, 1 when a check fails, and 2
    with kind `unknown_scenario`, `usage`, or `validation` on bad input. With `--set`,
    it runs one case, the first contract case with the pairs set, or the pairs alone
    for a scenario with no row, where `ranks=N` sets the case's ranks. `--root DIR` reads the contract file and the docs of
    the package tree at DIR for the rest of the process, while the fakes stay this
    tree's, so a scorer can check a copy with a pristine checker. `--json` prints the
    verdict, or the error document, as one JSON document on stdout."""
    global CONTRACT_PATH, TREE
    args_list = sys.argv[1:] if argv is None else list(argv)
    parser = JsonArgumentParser(prog="check_scenario.py", description=__doc__)
    parser.add_argument("name", help="scenario name, as `prism list` prints it")
    parser.add_argument(
        "--set",
        type=parse_param,
        action="append",
        default=[],
        metavar="K=V",
        help="run one case with param K set to V, repeatable",
    )
    parser.add_argument(
        "--root",
        type=Path,
        metavar="DIR",
        help="package tree whose contract file and docs to read, by default this one",
    )
    parser.add_argument("--json", action="store_true", help="print one JSON document")
    try:
        args = parser.parse_args(args_list)
        if args.root is not None:
            TREE = args.root
            CONTRACT_PATH = TREE / CONTRACT_FILE
        cases = None
        if args.set:
            first = (_contract()["checked"].get(args.name) or [{}])[0]
            cases = [{**first, **dict(args.set)}]
        verdict = check_scenario(args.name, cases)
    except PrismError as err:
        if "--json" in args_list:
            error = {"kind": err.kind.value, "message": err.message, "rank": err.rank}
            print(json.dumps({"error": {**error, "details": err.details}}))
        else:
            print(f"check_scenario.py: error: {err.message}", file=sys.stderr)
        return err.kind.exit_code
    if args.json:
        print(json.dumps(dataclasses.asdict(verdict), sort_keys=True))
    else:
        status = {True: "ok", False: "FAIL", None: "n/a"}
        for case in verdict.cases:
            for c in case.checks:
                print(f"{status[c.ok]:<5} {c.id:<10} {c.phase or '-':<7} {c.detail}")
    return 0 if verdict.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
