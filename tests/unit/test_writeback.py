# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A writeback error counts against a run only when a file of the run reports it.
`syncfs` reports the writeback errors of its whole filesystem (syncfs(2),
fs/sync.c), so a `data.read` run with `cache=cold` passes when a `syncfs` fails and
every file of the run fsyncs clean, and the record keeps each `syncfs` error: before
the job writes as the mount's prior error, and during setup or the cache
preparation of a phase as one the mount reported during the run. When a file of
the run fails its fsync, the run fails with kind `io_error` naming that file.

A stand-in for libc's `syncfs` keeps each node's writeback error as lib/errseq.c
keeps a superblock's, with a cursor per fd that its open sets, so a `syncfs`
reports an error to each fd whose cursor came before it, whichever fd reported it
first. The real `syncfs` would wait for every dirty page of the temp dir's
filesystem, other processes' too, so the stand-in fsyncs the files under the
directory it is given, and the cold drop finds them clean. The text report and the
evidence page fold the records' writeback errors per node into one line per
target."""

import ctypes
import errno
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from support.dashboard import section
from support.fakes import PacedClock
from support.ranks import HANG_S, drop_rank, run_thread_ranks
from support.records import T0, make_phase, make_record
from test_runner import DeferredCloseScenario
from test_runner import _run_ranks as _run_job_ranks
from test_swarm import _run_publish_cache

from prism_bench import runner
from prism_bench.dashboard.page import render_evidence
from prism_bench.dist.comm import Comm
from prism_bench.dist.context import RankContext
from prism_bench.errors import ErrorKind, Terminated
from prism_bench.measure import Recorder, SpanKind
from prism_bench.plan.model import JobSpec
from prism_bench.record import (
    ErrorInfo,
    Role,
    RunRecord,
    WorkloadInfo,
    WritebackError,
    WritebackStage,
)
from prism_bench.report import render_answers
from prism_bench.runner import run_job
from prism_bench.scenarios import REGISTRY
from prism_bench.scenarios.base import ParamsBase, PhaseSpec, RunContext
from prism_bench.scenarios.data import DataRead
from prism_bench.scenarios.selftest import SleepScenario
from prism_bench.storage import cache
from prism_bench.storage.cache import CachePolicy, Cursor
from prism_bench.storage.faults import Fault
from prism_bench.summary import build_summary

COLD_READ = {
    "file_size": 4096,
    "block_size": 4096,
    "files_per_rank": 4,
    "cache": "cold",
    "duration_s": None,
}

_MAX_ERRNO, _SEEN, _STEP = 4095, 1 << 12, 1 << 13
"""The parts of an errseq_t (lib/errseq.c): the errno, the flag that a caller saw
it, and one step of its counter."""


class Superblock:
    """One node's filesystem as `syncfs` and fsync report its writeback errors: its
    errseq_t, the cursor of each fd, which the fd's open sets as `errseq_sample`
    does, and the path ends of the files whose own writeback error no fsync has
    reported yet."""

    def __init__(self) -> None:
        self.err = 0
        self.cursors: dict[int, int] = {}
        self.unreported: set[str] = set()

    def fail(self, name: str | None = None) -> None:
        """Fail a writeback with EIO, of the file whose path ends in `name`, or of
        another process's file when None, as `mapping_set_error` records it."""
        err = (self.err & ~(_MAX_ERRNO | _SEEN)) | errno.EIO
        self.err = err + _STEP if self.err & _SEEN else err
        if name is not None:
            self.unreported.add(name)

    def opened(self, fd: int) -> None:
        self.cursors[fd] = self.err if self.err & _SEEN else 0

    def syncfs(self, fd: int) -> int:
        """Return the errno that a `syncfs` through `fd` reports, 0 for none, as
        `errseq_check_and_advance` does."""
        if self.cursors[fd] == self.err:
            return 0
        self.err |= _SEEN
        self.cursors[fd] = self.err
        return self.err & _MAX_ERRNO


Hook = Callable[[int, int, Superblock], None]


def _rank() -> int:
    """Return the rank of the calling thread, `rank<r>`, and 0 for any other."""
    name = threading.current_thread().name
    return int(name.removeprefix("rank")) if name.startswith("rank") else 0


def _kernel(
    monkeypatch: pytest.MonkeyPatch,
    per_node: int = 1,
    before: Hook = lambda rank, nth, sb: None,
    after: Callable[[int, int], None] = lambda rank, nth: None,
    fault: tuple[str, str] | None = None,
    nodes: int = 2,
) -> list[Superblock]:
    """Stand in for libc's `syncfs` and for `os.open` and `os.fsync` until the test
    ends, with `nodes` superblocks, rank r on node `r // per_node`, and return them.
    A rank's `nth` `syncfs` fsyncs each file under the directory of its fd, calls
    `before(rank, nth, superblock)`, reports what the superblock gives for the fd,
    and then calls `after(rank, nth)`. An fsync of an unreported file raises EIO
    once. `fault`, `("open", name)` or `("close", name)`, makes each open of a file
    whose path ends in `name` raise ESTALE, or each close of its fd raise EIO after
    the close."""
    sbs = [Superblock() for _ in range(nodes)]
    real_open, real_fsync, real_close = os.open, os.fsync, os.close
    lock = threading.Lock()
    calls: dict[int, int] = {}

    def mine() -> Superblock:
        return sbs[_rank() // per_node]

    def opened(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if fault is not None and fault[0] == "open" and str(path).endswith(fault[1]):
            raise OSError(errno.ESTALE, os.strerror(errno.ESTALE), str(path))
        fd = real_open(path, flags, *args, **kwargs)
        with lock:
            mine().opened(fd)
        return fd

    def fsync(fd: int) -> None:
        path = os.readlink(f"/proc/self/fd/{fd}")
        with lock:
            sb = mine()
            failed = next((n for n in sb.unreported if path.endswith(n)), None)
            sb.unreported.discard(failed or "")
        if failed is not None:
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        real_fsync(fd)

    def close(fd: int) -> None:
        path = os.readlink(f"/proc/self/fd/{fd}")
        real_close(fd)
        if fault is not None and path.endswith(fault[1]):
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    def syncfs(fd: int) -> int:
        rank, directory = _rank(), os.readlink(f"/proc/self/fd/{fd}")
        for root, _, names in os.walk(directory):
            for name in names:
                try:
                    file = real_open(os.path.join(root, name), os.O_RDONLY)
                except FileNotFoundError:
                    continue
                try:
                    real_fsync(file)
                finally:
                    real_close(file)
        with lock:
            nth = calls[rank] = calls.get(rank, 0) + 1
        before(rank, nth, mine())
        with lock:
            err = mine().syncfs(fd)
        after(rank, nth)
        if err:
            ctypes.set_errno(err)
            return -1
        return 0

    monkeypatch.setattr(os, "open", opened)
    monkeypatch.setattr(os, "fsync", fsync)
    if fault is not None and fault[0] == "close":
        monkeypatch.setattr(os, "close", close)
    monkeypatch.setattr(cache._libc, "syncfs", syncfs)
    return sbs


def _at(rank: int, nth: int, name: str | None = None) -> Hook:
    """Return a `before` hook that fails a writeback of the file whose path ends in
    `name`, or of another process's file for None, at the `nth` `syncfs` of
    `rank`. The baseline is 1."""

    def hook(r: int, n: int, sb: Superblock) -> None:
        if (r, n) == (rank, nth):
            sb.fail(name)

    return hook


def _run(
    tmp_path: Path, code: int, params: dict[str, Any] = COLD_READ
) -> dict[str, Any]:
    """Run `data.read` with `params` on one rank in `tmp_path`, check its exit
    code, and return its record."""
    out = tmp_path / "out"
    environ = {"PRISM_RANK": "0", "PRISM_WORLD_SIZE": "1"}
    assert run_job("data.read", str(tmp_path), params, out, environ=environ) == code
    [path] = out.glob("*.json")
    record: dict[str, Any] = json.loads(path.read_text())
    return record


def _run_ranks(
    tmp_path: Path,
    per_node: int,
    params: dict[str, Any] = COLD_READ,
    scenario: str = "data.read",
) -> tuple[dict[int, int], dict[str, Any]]:
    """Run `scenario` with `params` on two thread ranks, `per_node` to a node, and
    return their exit codes and the record."""
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": "2",
            "PRISM_LOCAL_RANK": str(rank % per_node),
            "PRISM_LOCAL_WORLD_SIZE": str(per_node),
            "PRISM_RDZV": rdzv,
        }
        return run_job(scenario, str(tmp_path), params, out, environ=environ)

    codes = run_thread_ranks(2, rank_main)
    [path] = out.glob("*.json")
    return codes, json.loads(path.read_text())


def _entry(rank: int, node: int, stage: str, path: Path) -> dict[str, Any]:
    return {
        "rank": rank,
        "node": node,
        "stage": stage,
        "errno": "EIO",
        "path": str(path),
    }


def _dataset(tmp_path: Path, record: dict[str, Any]) -> str:
    return f"{tmp_path}/prism-data-{record['run_id']}"


def _io_error(message: str, rank: int) -> dict[str, Any]:
    return {"kind": "io_error", "message": message, "rank": rank, "capability": None}


@pytest.mark.usefixtures("real_syncfs")
@pytest.mark.parametrize(
    ("payload", "name", "rank_node", "history_attempts", "duration_s", "browses"),
    [
        pytest.param("tree", None, (0, 0), 1, None, 0, id="healthy"),
        pytest.param("tree", None, (0, 0), 1, None, 1, id="browse"),
        pytest.param(
            "tree", "attempts/p0/h0/MANIFEST", (0, 0), 1, None, 1, id="browse-history"
        ),
        pytest.param("tree", "published/p0", (0, 0), 1, 1e-9, 0, id="stonewall-count"),
        pytest.param(
            "tree", "published/p2", (2, 1), 1, 1e-9, 0, id="rank-2-stonewall-count"
        ),
        pytest.param(
            "tree", "attempts/p0/a0/d0000/f00000000", (0, 0), 1, None, 0, id="file"
        ),
        pytest.param(
            "tree", "attempts/p0/a0/MANIFEST", (0, 0), 1, None, 0, id="receipt"
        ),
        pytest.param(
            "tree", "attempts/p2/a0/MANIFEST", (2, 1), 1, None, 0, id="rank-2-receipt"
        ),
        pytest.param(
            "tree", "attempts/p0/h0/MANIFEST", (0, 0), 1, None, 0, id="history"
        ),
        pytest.param("blob", "attempts/p0/CURRENT", (0, 0), 1, None, 0, id="pointer"),
        pytest.param(
            "tree",
            "attempts/p0/a1/MANIFEST",
            (0, 0),
            1,
            None,
            0,
            id="second-attempt-receipt",
        ),
        pytest.param(
            "tree",
            "attempts/p0/a0/d0000/f00000001",
            (0, 0),
            1,
            None,
            0,
            id="second-tree-file",
        ),
        pytest.param(
            "tree",
            "attempts/p0/h1/MANIFEST",
            (0, 0),
            2,
            None,
            0,
            id="second-past-receipt",
        ),
    ],
)
def test_publish_own_writeback_error_fails_on_publisher_node(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: str,
    name: str | None,
    rank_node: tuple[int, int],
    history_attempts: int,
    duration_s: float | None,
    browses: int,
) -> None:
    """A publisher's failed write-back for cold `evaluate` makes every rank exit 4.
    The record names the failed file and publisher and keeps the publisher's
    `syncfs` error on its node at stage `prepare`. It keeps only `publish` and has
    no `failed_phase`. Under the 1 ns stonewall, `publish` records one op per
    publisher. In a healthy run, with or without `browse`, rank 0 calls `syncfs`
    only at the baseline and at the write-back."""
    fault_rank, fault_node = rank_node
    cross_node = fault_rank == 2
    syncs: list[int] = []

    def keep_sync(rank: int, nth: int) -> None:
        if rank == 0:
            syncs.append(nth)

    _kernel(
        monkeypatch,
        per_node=2,
        before=_at(fault_rank, 2, name) if name is not None else lambda r, n, sb: None,
        after=keep_sync,
    )
    codes, record = _run_publish_cache(
        tmp_path,
        monkeypatch,
        2,
        placement="cross_node" if cross_node else "same_node",
        evaluators=2 if cross_node else 1,
        payload=payload,
        num_files=1 if payload == "blob" else 2,
        history_attempts=history_attempts,
        duration_s=duration_s,
        browses=browses,
        own_clock=PacedClock if duration_s is not None else None,
    )
    if name is None:
        assert (
            codes,
            record["status"],
            record["error"],
            record["writeback_errors"],
        ) == (
            [0, 0, 0, 0],
            "ok",
            None,
            [],
        )
        assert syncs == [1, 2]
        if browses:
            assert [p["name"] for p in record["phases"]] == [
                "publish",
                "evaluate",
                "browse",
            ]
    else:
        path = tmp_path / f"prism-{record['run_id']}" / name
        assert codes == [4, 4, 4, 4], record["error"]
        assert record["status"] == "failed"
        assert record["error"] == _io_error(
            f"fsync of {path} raised EIO after syncfs of {tmp_path} raised EIO",
            fault_rank,
        )
        assert [e for e in record["writeback_errors"] if e["rank"] == fault_rank] == [
            _entry(fault_rank, fault_node, "prepare", tmp_path)
        ]
        assert [p["name"] for p in record["phases"]] == ["publish"]
        assert record["failed_phase"] is None
        if duration_s is not None:
            assert record["phases"][0]["ops"] == (2 if cross_node else 3)


@pytest.mark.usefixtures("real_syncfs")
def test_stale_error_before_the_job_is_the_mounts_prior_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The filesystem holds a writeback error that another job left unseen, so the
    baseline `syncfs` before the job writes reports it, the run passes, and the
    record keeps it as the stage `start` of rank 0's node."""
    [sb, _] = _kernel(monkeypatch)
    sb.fail()

    record = _run(tmp_path, 0)

    assert (record["status"], record["writeback_errors"]) == (
        "ok",
        [_entry(0, 0, "start", tmp_path)],
    )


@pytest.mark.usefixtures("real_syncfs")
def test_a_ranks_prior_error_comes_before_its_later_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The filesystem holds a writeback error from before the job, and another
    process's writeback fails before the `syncfs` of the cold preparation. The run
    passes, and the record keeps the baseline's error first and the preparation's
    second, in the order the rank met them."""
    [sb, _] = _kernel(monkeypatch, before=_at(0, 3))
    sb.fail()

    record = _run(tmp_path, 0)

    assert (record["status"], record["writeback_errors"]) == (
        "ok",
        [_entry(0, 0, "start", tmp_path), _entry(0, 0, "prepare", tmp_path)],
    )


@pytest.mark.parametrize(("nth", "stage"), [(2, "setup"), (3, "prepare")])
@pytest.mark.usefixtures("real_syncfs")
def test_foreign_error_during_the_run_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nth: int, stage: str
) -> None:
    """Another process's writeback fails before the `syncfs` that ends setup under
    `durability=fsync`, or before the one of the cold preparation. That `syncfs`
    reports it, every file of the run fsyncs clean, so the run passes, and the
    record keeps the error with its stage."""
    _kernel(monkeypatch, before=_at(0, nth))

    record = _run(tmp_path, 0)

    assert (record["status"], record["writeback_errors"]) == (
        "ok",
        [_entry(0, 0, stage, tmp_path)],
    )


@pytest.mark.parametrize("call", ["fsync", "open", "close"])
@pytest.mark.parametrize(("nth", "stage"), [(2, "setup"), (3, "prepare")])
@pytest.mark.parametrize(
    ("dir_files", "name"),
    [(None, "/d0/f2-s4096.bin"), (2, "/d0/f0-s4096.bin")],
    ids=["one-dir", "two-dirs"],
)
@pytest.mark.usefixtures("real_syncfs")
def test_own_file_writeback_error_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dir_files: int | None,
    name: str,
    nth: int,
    stage: str,
    call: str,
) -> None:
    """A `syncfs` reports a writeback error in setup or in the cold preparation, and
    the check of one file of the run then fails: its fsync raises EIO, as the file
    whose writeback failed reports it, or the open of the check raises ESTALE, or
    its close raises EIO. The run fails with kind `io_error` naming that file, and
    the record keeps the `syncfs` error. With `dir_files` 2 the files of the run
    lie in d0 and d1 and the file is in d0, so the check covers each directory of
    the filesystem whose `syncfs` failed."""
    params = COLD_READ if dir_files is None else {**COLD_READ, "dir_files": dir_files}
    failed = name if call == "fsync" else None
    fault = None if call == "fsync" else (call, name)
    _kernel(monkeypatch, before=_at(0, nth, failed), fault=fault)

    record = _run(tmp_path, 4, params)

    raised = {"fsync": "EIO", "open": "ESTALE", "close": "EIO"}[call]
    file = f"{_dataset(tmp_path, record)}{name}"
    assert (record["error"], record["writeback_errors"]) == (
        _io_error(
            f"{call} of {file} raised {raised} after syncfs of {tmp_path} raised EIO",
            0,
        ),
        [_entry(0, 0, stage, tmp_path)],
    )


@pytest.mark.usefixtures("real_syncfs")
def test_a_syncfs_error_survives_a_later_failure_of_its_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cold preparation's `syncfs` reports another process's writeback error,
    every file of the run fsyncs clean, and then the fadvise of f1 raises EIO. The
    run fails with that fadvise, and the record still keeps the `syncfs` error."""
    _kernel(monkeypatch, before=_at(0, 3))
    real = os.posix_fadvise

    def fadvise(fd: int, *args: Any) -> None:
        if os.readlink(f"/proc/self/fd/{fd}").endswith("/d0/f1-s4096.bin"):
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        real(fd, *args)

    monkeypatch.setattr(os, "posix_fadvise", fadvise)

    record = _run(tmp_path, 4)

    file = f"{_dataset(tmp_path, record)}/d0/f1-s4096.bin"
    assert (record["error"], record["writeback_errors"]) == (
        _io_error(f"cold preparation: fadvise of {file} raised EIO", 0),
        [_entry(0, 0, "prepare", tmp_path)],
    )


@pytest.mark.usefixtures("real_syncfs")
def test_an_error_that_another_rank_saw_first_still_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two ranks share a node. The writeback of rank 1's file f5 fails while rank 0's
    `syncfs` that ends setup writes it back, so that `syncfs` reports the error
    first, and rank 1 syncs only after it. Rank 1's `syncfs` still reports the
    error, since it goes through the fd that rank 1 opened before the job wrote,
    and rank 1 fsyncs f5, which fails the run with kind `io_error` naming f5. A
    fd opened after rank 0's `syncfs` would report nothing."""
    written, seen = threading.Event(), threading.Event()
    real_link = os.link

    def link(src: Any, dst: Any) -> None:
        real_link(src, dst)
        if str(dst).endswith("/d1/f5-s4096.bin"):
            written.set()
        if str(dst).endswith("/d1/f7-s4096.bin"):
            assert seen.wait(HANG_S), "rank 0 never ended its setup syncfs"

    def before(rank: int, nth: int, sb: Superblock) -> None:
        if (rank, nth) == (0, 2):
            assert written.wait(HANG_S), "rank 1 never wrote f5"
            sb.fail("/d1/f5-s4096.bin")

    def after(rank: int, nth: int) -> None:
        if (rank, nth) == (0, 2):
            seen.set()

    _kernel(monkeypatch, per_node=2, before=before, after=after)
    monkeypatch.setattr(os, "link", link)

    codes, record = _run_ranks(tmp_path, per_node=2)

    file = f"{_dataset(tmp_path, record)}/d1/f5-s4096.bin"
    assert (codes, record["error"], record["writeback_errors"]) == (
        {0: 4, 1: 4},
        _io_error(
            f"fsync of {file} raised EIO after syncfs of {tmp_path} raised EIO", 1
        ),
        [_entry(0, 0, "setup", tmp_path), _entry(1, 0, "setup", tmp_path)],
    )


@pytest.mark.usefixtures("real_syncfs")
def test_an_error_of_a_file_that_its_node_does_not_read_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two ranks on two nodes each read the other's files (`assign=peer`,
    `read_peer=1`) under `durability=none`. The writeback of rank 0's own file f0
    fails at node 0's first `syncfs` after its baseline. Node 0's cold preparation
    fsyncs only the files that node 0 reads, so under `cache=cold` setup syncs the
    files it wrote, and rank 0 fsyncs f0, which fails the run with kind `io_error`
    naming f0."""
    _kernel(monkeypatch, before=_at(0, 2, "/d0/f0-s4096.bin"))
    params = {**COLD_READ, "durability": "none", "assign": "peer", "read_peer": 1}

    codes, record = _run_ranks(tmp_path, per_node=1, params=params)

    file = f"{_dataset(tmp_path, record)}/d0/f0-s4096.bin"
    assert (codes, record["error"], record["writeback_errors"]) == (
        {0: 4, 1: 4},
        _io_error(
            f"fsync of {file} raised EIO after syncfs of {tmp_path} raised EIO", 0
        ),
        [_entry(0, 0, "setup", tmp_path)],
    )


class WriteBackScenario(DeferredCloseScenario):
    """The last rank writes three files that rank 0 reads."""

    name = "test.write_back"
    workload = WorkloadInfo(
        op_unit="one file write or read", synchronized=False, param_scale={}
    )
    read_policy = CachePolicy.COLD
    name_missing = False

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [
            PhaseSpec("write", SpanKind.MEASURED, CachePolicy.AS_IS, 3, ops_vary=True),
            PhaseSpec("read", SpanKind.MEASURED, self.read_policy, 3, ops_vary=True),
        ]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        self.root = ctx.workdir / "written"
        self.files = [self.root / f"f{i}" for i in range(3)]
        ctx.cache_trees("read", [])
        if ctx.rank.rank == 0:
            ctx.cache_files("read", [str(p) for p in self.files])
        if ctx.rank.rank == ctx.rank.world_size - 1:
            self.root.mkdir()
            ctx.write_back("read", [str(self.root / "replaced")])

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        if phase.name == "write" and ctx.rank.rank == ctx.rank.world_size - 1:
            for path in self.files:
                with rec.op(65536):
                    path.write_bytes(b"x" * 65536)
            paths = [str(p) for p in self.files]
            if self.name_missing:
                paths[:0] = [str(self.root / "missing"), str(self.root / "gone" / "f")]
            ctx.defer_call(lambda: ctx.write_back("read", paths))
        if phase.name == "read" and ctx.rank.rank == 0:
            for path in self.files:
                with rec.op(65536):
                    path.read_bytes()


@pytest.fixture
def write_back(monkeypatch: pytest.MonkeyPatch) -> type[WriteBackScenario]:
    cls = WriteBackScenario
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    return cls


@pytest.fixture
def writeback_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[int, tuple[str, ...]]]:
    calls: list[tuple[int, tuple[str, ...]]] = []
    real_sync = cache.sync_filesystems

    def sync(
        paths: Sequence[str], cursor: Cursor | None, keep: Callable[[Fault], object]
    ) -> dict[str, Fault]:
        calls.append((_rank(), tuple(Path(path).name for path in paths)))
        return real_sync(paths, cursor, keep)

    monkeypatch.setattr(runner, "sync_filesystems", sync)
    return calls


@pytest.mark.integration
@pytest.mark.usefixtures("real_syncfs")
def test_named_writeback_failure_keeps_the_write_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_back: type[WriteBackScenario],
    writeback_calls: list[tuple[int, tuple[str, ...]]],
) -> None:
    """A file's EIO at the writer's preparation sync fails all four ranks and
    keeps the completed write phase and the syncfs error in the record. The
    writer skips the sync of its ordinary cold share after its failure. The
    four-rank startup and failure agreement can take more than 2 s."""
    _kernel(monkeypatch, per_node=2, before=_at(3, 2, "/written/f1"))

    record = _run_job_ranks(tmp_path, 4, 2, write_back.name, code=4)

    path = tmp_path / f"prism-{record['run_id']}" / "written" / "f1"
    assert record["error"] == _io_error(
        f"fsync of {path} raised EIO after syncfs of {tmp_path} raised EIO", 3
    )
    assert record["writeback_errors"] == [_entry(3, 1, "prepare", tmp_path)]
    assert [(p["name"], p["ops"]) for p in record["phases"]] == [("write", 3)]
    assert record["failed_phase"] is None
    assert [paths for rank, paths in writeback_calls if rank == 3] == [
        ("f0", "f1", "f2")
    ]


@pytest.mark.usefixtures("real_syncfs")
def test_named_writeback_succeeds_before_cold_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_back: type[WriteBackScenario]
) -> None:
    """The writer syncs after its baseline and both phases pass without a
    writeback error when all three files are healthy."""
    calls: list[tuple[int, int]] = []
    _kernel(monkeypatch, per_node=2, after=lambda r, n: calls.append((r, n)))

    record = _run_job_ranks(tmp_path, 4, 2, write_back.name)

    assert sorted(n for r, n in calls if r == 3) == [1, 2]
    assert record["writeback_errors"] == []
    assert [(p["name"], p["ops"]) for p in record["phases"]] == [
        ("write", 3),
        ("read", 3),
    ]


def _writeback_drop_job(tmp_path: Path, scenario: str, ranks: int) -> JobSpec:
    return JobSpec(
        job_id="0123456789ab",
        scenario=scenario,
        params={},
        target=str(tmp_path),
        ranks=ranks,
        repeat_index=0,
        cache_drop=[
            sys.executable,
            "-I",
            "-c",
            "import sys; open(sys.argv[1], 'a').write('x')",
            str(tmp_path / "drops"),
        ],
    )


@pytest.mark.usefixtures("real_syncfs")
def test_named_writeback_precedes_drops_and_advice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_back: type[WriteBackScenario]
) -> None:
    """The writer's sync ends before it joins cache planning, ahead of either
    node's drop hook and every fadvise for the cold read phase."""
    events: list[tuple[str, int]] = []
    real_plan = runner._cache_plan
    real_advise = os.posix_fadvise

    def synced(rank: int, nth: int) -> None:
        if (rank, nth) == (3, 2):
            events.append(("sync", rank))

    def plan(
        comm: Comm,
        rank: RankContext,
        role: Role,
        policy: CachePolicy | None,
        files: list[str] | None,
        trees: list[str] | None,
    ) -> runner._CachePlan:
        if rank.rank == 3 and policy is CachePolicy.COLD:
            events.append(("plan", rank.rank))
        return real_plan(comm, rank, role, policy, files, trees)

    def drop(argv: Sequence[str]) -> None:
        events.append(("drop", _rank()))
        cache.run_drop_hook(argv)

    def advise(fd: int, offset: int, length: int, advice: int) -> None:
        events.append(("fadvise", _rank()))
        real_advise(fd, offset, length, advice)

    _kernel(monkeypatch, per_node=2, after=synced)
    monkeypatch.setattr(runner, "_cache_plan", plan)
    monkeypatch.setattr(runner, "run_drop_hook", drop)
    monkeypatch.setattr(os, "posix_fadvise", advise)
    marker = tmp_path / "drops"
    job = _writeback_drop_job(tmp_path, write_back.name, 4)

    record = _run_job_ranks(tmp_path, 4, 2, job.scenario, job)

    assert marker.read_text() == "xx"
    assert record["phases"][1]["cache"]["drop_method"] == "hook"
    assert events[:2] == [("sync", 3), ("plan", 3)]
    assert sorted(events[2:4]) == [("drop", 0), ("drop", 2)]
    assert set(events[4:]) == {("fadvise", 0), ("fadvise", 1)}


@pytest.mark.parametrize(
    ("ranks", "per_node", "writer", "droppers", "advisers"),
    [
        pytest.param(2, 1, 1, [0, 1], {0}, id="one-rank-per-node"),
        pytest.param(4, 2, 3, [0, 2], {0, 1}, id="two-ranks-per-node"),
    ],
)
@pytest.mark.usefixtures("real_syncfs")
def test_slow_writeback_ends_before_every_drop_and_advice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_back: type[WriteBackScenario],
    ranks: int,
    per_node: int,
    writer: int,
    droppers: list[int],
    advisers: set[int],
) -> None:
    """Both nodes wait for the slow writer before running the drop hook and
    advising any file, with either one or two ranks per node."""
    events: dict[str, list[tuple[int, int]]] = {
        "write-back start": [],
        "write-back end": [],
        "drop": [],
        "fadvise": [],
    }
    lock = threading.Lock()
    real_sync, real_advise = cache.sync_filesystems, os.posix_fadvise

    def at(event: str) -> None:
        with lock:
            events[event].append((_rank(), time.monotonic_ns()))

    def sync(
        paths: Sequence[str], cursor: Cursor | None, keep: Callable[[Fault], object]
    ) -> dict[str, Fault]:
        if _rank() != writer or not paths:
            return real_sync(paths, cursor, keep)
        at("write-back start")
        missing = real_sync(paths, cursor, keep)
        time.sleep(0.3)
        at("write-back end")
        return missing

    def drop(argv: Sequence[str]) -> None:
        at("drop")
        cache.run_drop_hook(argv)

    def advise(fd: int, offset: int, length: int, advice: int) -> None:
        at("fadvise")
        real_advise(fd, offset, length, advice)

    _kernel(monkeypatch, per_node=per_node)
    monkeypatch.setattr(runner, "sync_filesystems", sync)
    monkeypatch.setattr(runner, "run_drop_hook", drop)
    monkeypatch.setattr(os, "posix_fadvise", advise)
    job = _writeback_drop_job(tmp_path, write_back.name, ranks)

    _run_job_ranks(tmp_path, ranks, per_node, job.scenario, job)

    assert (tmp_path / "drops").read_text() == "xx"
    [(starter, started)] = events["write-back start"]
    [(finisher, ended)] = events["write-back end"]
    assert (starter, finisher) == (writer, writer)
    assert started < ended
    assert sorted(rank for rank, _ in events["drop"]) == droppers
    assert {rank for rank, _ in events["fadvise"]} == advisers
    assert all(when > ended for _, when in events["drop"]), events
    assert all(when > ended for _, when in events["fadvise"]), events


@pytest.mark.usefixtures("real_syncfs")
def test_named_writeback_skips_missing_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_back: type[WriteBackScenario]
) -> None:
    """After a foreign writeback error, the writer fsyncs the existing files
    and skips an absent file and parent directory without counting missing reads."""
    monkeypatch.setattr(write_back, "name_missing", True)
    _kernel(monkeypatch, per_node=2, before=_at(3, 2))
    synced: list[str] = []
    real_fsync = os.fsync

    def fsync(fd: int) -> None:
        if _rank() == 3:
            path = Path(os.readlink(f"/proc/self/fd/{fd}"))
            if path.parent.name == "written":
                synced.append(path.name)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)

    record = _run_job_ranks(tmp_path, 4, 2, write_back.name)

    assert synced == ["f0", "f1", "f2"]
    assert record["writeback_errors"] == [_entry(3, 1, "prepare", tmp_path)]
    read = record["phases"][1]
    assert (read["name"], read["ops"], read["cache"]["missing"]) == ("read", 3, 0)
    assert read["cache"]["missing_first"] is None


def test_named_writeback_runs_under_as_is(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_back: type[WriteBackScenario],
    writeback_calls: list[tuple[int, tuple[str, ...]]],
) -> None:
    """An as-is read phase syncs the writer's latest list and leaves the earlier
    list unused."""
    monkeypatch.setattr(write_back, "read_policy", CachePolicy.AS_IS)

    record = _run_job_ranks(tmp_path, 4, 2, write_back.name)

    assert record["phases"][1]["cache"]["policy"] == "as-is"
    assert writeback_calls == [(3, ("f0", "f1", "f2"))]


def test_named_writeback_skips_ranks_with_no_paths(
    tmp_path: Path,
    write_back: type[WriteBackScenario],
    writeback_calls: list[tuple[int, tuple[str, ...]]],
) -> None:
    """Only the writer makes a write-back call, and each rank still syncs its
    ordinary cold share, including the empty shares on the writer's node."""
    _run_job_ranks(tmp_path, 4, 2, write_back.name)

    assert sorted(writeback_calls) == [
        (0, ("f0", "f1")),
        (1, ("f2",)),
        (2, ()),
        (3, ()),
        (3, ("f0", "f1", "f2")),
    ]


@pytest.mark.usefixtures("real_syncfs")
def test_each_nodes_prior_error_reaches_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each of two nodes holds a writeback error from before the job, so each rank's
    baseline reports it, and the record keeps both, each with its rank and node."""
    for sb in _kernel(monkeypatch):
        sb.fail()

    codes, record = _run_ranks(tmp_path, per_node=1)

    assert (codes, record["writeback_errors"]) == (
        {0: 0, 1: 0},
        [_entry(0, 0, "start", tmp_path), _entry(1, 1, "start", tmp_path)],
    )


@pytest.mark.usefixtures("real_syncfs")
def test_a_failed_run_keeps_another_ranks_prior_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Node 1 holds a writeback error from before the job, and rank 0's own file f2
    fails its fsync after its setup `syncfs` reports a writeback error. The run
    fails with kind `io_error` naming f2, and the record still keeps rank 1's prior
    error, after rank 0's own."""
    sbs = _kernel(monkeypatch, before=_at(0, 2, "/d0/f2-s4096.bin"))
    sbs[1].fail()

    codes, record = _run_ranks(tmp_path, per_node=1)

    file = f"{_dataset(tmp_path, record)}/d0/f2-s4096.bin"
    assert (codes, record["error"], record["writeback_errors"]) == (
        {0: 4, 1: 4},
        _io_error(
            f"fsync of {file} raised EIO after syncfs of {tmp_path} raised EIO", 0
        ),
        [_entry(0, 0, "setup", tmp_path), _entry(1, 1, "start", tmp_path)],
    )


@pytest.mark.usefixtures("real_syncfs")
def test_the_record_before_teardown_keeps_rank_0s_own_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's own file f2 fails its fsync after its setup `syncfs` reports a
    writeback error, so the run fails before rank 0 gathers any rank's errors, and
    a stop in rank 0's teardown leaves only the record written before teardown.
    That record keeps rank 0's setup error."""
    _kernel(monkeypatch, before=_at(0, 2, "/d0/f2-s4096.bin"))

    def stopped(self: DataRead, ctx: RunContext, params: Any) -> None:
        raise Terminated

    monkeypatch.setattr(DataRead, "teardown", stopped)
    out = tmp_path / "out"
    environ = {"PRISM_RANK": "0", "PRISM_WORLD_SIZE": "1"}

    with pytest.raises(Terminated):
        run_job("data.read", str(tmp_path), COLD_READ, out, environ=environ)

    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    file = f"{_dataset(tmp_path, record)}/d0/f2-s4096.bin"
    assert (record["teardown"], record["error"], record["writeback_errors"]) == (
        "pending",
        _io_error(
            f"fsync of {file} raised EIO after syncfs of {tmp_path} raised EIO", 0
        ),
        [_entry(0, 0, "setup", tmp_path)],
    )


@pytest.mark.usefixtures("real_syncfs")
def test_a_rank_lost_in_teardown_keeps_its_setup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's `syncfs` that ends setup reports another process's writeback error,
    and rank 1 is lost in teardown, after the last pass verified, so its end doc
    never comes. Rank 0 gathered every rank's errors with that pass's stage times,
    so its record still keeps rank 1's error."""
    _kernel(monkeypatch, before=_at(1, 2))
    teardown = DataRead.teardown

    def lost(self: DataRead, ctx: RunContext, params: Any) -> None:
        if ctx.rank.rank == 1:
            drop_rank(ctx.comm)
        teardown(self, ctx, params)

    monkeypatch.setattr(DataRead, "teardown", lost)

    codes, record = _run_ranks(tmp_path, per_node=1)

    assert (codes, record["error"]["kind"], record["writeback_errors"]) == (
        {0: 4},
        ErrorKind.RANK_LOST.value,
        [_entry(1, 1, "setup", tmp_path)],
    )


@pytest.mark.usefixtures("real_syncfs")
def test_a_lost_ranks_prior_error_reaches_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Node 1 holds a writeback error from before the job, and rank 1 is lost in the
    measured phase, before it sends rank 0 anything after setup. Its baseline error
    rode with the first gather of the job, so rank 0's record of the lost rank
    keeps it."""
    sbs = _kernel(monkeypatch)
    sbs[1].fail()
    run_phase = SleepScenario.run_phase

    def lost(self: SleepScenario, phase: Any, ctx: RunContext, *args: Any) -> None:
        if ctx.rank.rank == 1:
            drop_rank(ctx.comm)
        run_phase(self, phase, ctx, *args)

    monkeypatch.setattr(SleepScenario, "run_phase", lost)
    params = {"sleep_ns": 1000, "ops": 2, "tolerance_ns": 10**9}

    codes, record = _run_ranks(tmp_path, 1, params, "selftest.sleep")

    assert (codes, record["error"]["kind"], record["writeback_errors"]) == (
        {0: 4},
        ErrorKind.RANK_LOST.value,
        [_entry(1, 1, "start", tmp_path)],
    )


def _failed_syncfs(
    r: RunRecord, *entries: tuple[int, int, WritebackStage]
) -> RunRecord:
    """Return `r` with one `writeback_errors` entry per `(rank, node, stage)` of
    `entries`, in that order, each an EIO of the target."""
    return r.model_copy(
        update={
            "writeback_errors": [
                WritebackError(
                    rank=rank, node=node, stage=stage, errno="EIO", path="/mnt/a"
                )
                for rank, node, stage in entries
            ]
        }
    )


def test_report_folds_writeback_errors_per_node_into_one_line() -> None:
    """Five records on hosts h0 and h1. The first lists h1's entry before h0's and
    h0's cache preparation before its baseline, the second holds the baselines of
    two ranks of h0, and the fourth, a failed try of the job that the fifth
    retried, is not selected. The answers of the text report and the evidence
    page's Unpromised hazards section both end in one line that sorts the nodes by
    host and each node's errors by stage, and counts the records of each over
    every record, selected or not."""
    two_nodes = make_phase([(0, 10**8, 4096, 1), (1, 10**8, 4096, 1)])
    three_ranks = make_phase(
        [(0, 10**8, 4096, 1), (0, 10**8, 4096, 1), (1, 10**8, 4096, 1)]
    )
    failed = ErrorInfo(kind=ErrorKind.IO_ERROR, message="planted", rank=0)
    records = [
        _failed_syncfs(
            make_record(two_nodes, path="/mnt/a", started_at=T0),
            (1, 1, "setup"),
            (0, 0, "prepare"),
            (0, 0, "start"),
        ),
        _failed_syncfs(
            make_record(
                three_ranks, path="/mnt/a", started_at=T0 + timedelta(minutes=1)
            ),
            (1, 0, "start"),
            (0, 0, "start"),
        ),
        make_record(two_nodes, path="/mnt/a", started_at=T0 + timedelta(minutes=2)),
        _failed_syncfs(
            make_record(
                two_nodes,
                path="/mnt/a",
                job_id="j1",
                status="failed",
                error=failed,
                started_at=T0 + timedelta(minutes=3),
            ),
            (0, 0, "setup"),
        ),
        make_record(
            two_nodes, path="/mnt/a", job_id="j1", started_at=T0 + timedelta(minutes=4)
        ),
    ]
    summary = build_summary(records)
    line = (
        "writeback errors that syncfs reported on ext4:/mnt/a: h0 EIO before the "
        "job wrote (2 records), EIO during setup (1 record), EIO during cache "
        "preparation (1 record); h1 EIO during setup (1 record)"
    )

    answers = render_answers(summary, {f"r{i}.json": r for i, r in enumerate(records)})
    hazards = section(render_evidence(summary), "Unpromised hazards")
    assert (
        [r.selected for r in summary.runs],
        [w for w in answers.splitlines() if "writeback errors" in w],
        re.findall(r"<li>(.*?)</li>", hazards),
    ) == ([True, True, True, False, True], [f"  {line}"], [line])
