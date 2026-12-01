# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`data.write` and `data.read` on a real temporary directory: short writes still
complete each file, each size is its own phase, a default phase stops at 300 s, a
stonewall read starts another pass over its files except cold and buffered and
stops at the reread cap after at least one pass, verify checks each reread file
once, `io_mode=direct` rejects unaligned sizes, a size listed twice is refused before
any file exists, files of one block still differ, a
corrupted file fails verify, verify checks a seeded sample of 1,024 files or every
file with `verify=full`, `assign` picks each rank's files and their order,
`list=true` times a walk that stats every dataset file before the reads with every
directory read inside an op and closes a walk the stonewall cuts short after the
phase, one kept dataset serves other rank counts and block sizes, its manifest
rejects other params before a dataset file is opened and counts the files a run
adds, a `data.write` under a stonewall writes it only when every rank wrote all
its files, setup writes by temp file and link with one sync and none for a counted
dataset, refuses a file or link that no manifest counts, and a failed run removes
what setup wrote, a stop in a setup write leaves no part of the file, a file another
process renames over a name that setup creates with `O_EXCL` stays, `hot` reads one
file, `warm` caches what it reads, `pool_bytes` sets where
each grain comes from, a read op ends at its first short read, a read that moves
another size than the file's is wrong data, a `dataset_dir` on another mount than the
target is rejected, `truncate=false` writes over a laid-out file in place and keeps
the tail of a longer one, teardown unlinks each rank's own files by name without
listing a directory, a sparse read plans its ranges in setup, counts their bytes,
fails when a range lies past the end of a cut file, and leaves whole-file records'
cells as they were, and the record bounds the distinct data by the pool's bytes."""

import errno
import json
import os
import random
import resource
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from check_scenario import check_scenario
from pydantic import ValidationError
from support.fakes import HeldDescriptors, NumberedNames, TickingClock, run_fake_phase
from support.mounts import other_mount
from support.raises import LATER, fail_on_call, later_words
from support.ranks import HANG_S, run_thread_ranks
from support.records import T0, make_phase, make_record

import prism_bench.scenarios.base
import prism_bench.scenarios.data
import prism_bench.storage.faults
import prism_bench.storage.posix
from prism_bench.cli import main
from prism_bench.clock import FakeClock
from prism_bench.errors import Terminated
from prism_bench.measure import RankPhase, Recorder
from prism_bench.plan.evaluate import evaluate
from prism_bench.plan.expand import expand
from prism_bench.plan.model import QualificationPlan
from prism_bench.record import RunRecord
from prism_bench.runner import run_job
from prism_bench.scenarios import load_scenario
from prism_bench.scenarios.api import local_fsspec
from prism_bench.scenarios.base import PhaseSpec, RunContext, VerifyContext
from prism_bench.scenarios.data import (
    DataParams,
    DataRead,
    DataReadParams,
    DataWrite,
    _pool_for,
    _range_plan,
    expected_digest,
)
from prism_bench.storage.posix import DirectIOUnsupported, mount_entry, read_full
from prism_bench.summary import build_summary
from prism_bench.units import format_rate


def run(
    tmp_path: Path,
    scenario: str,
    params: dict[str, Any],
    clock: FakeClock | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run `scenario` on `tmp_path/target`, as fixed work unless `params` sets
    `duration_s`, on `clock` when given, and return the exit code and record."""
    target, out = tmp_path / "target", tmp_path / "out" / scenario
    target.mkdir(exist_ok=True)
    before = set(out.glob("*.json")) if out.exists() else set()
    params = {"duration_s": None, **params}
    timing: dict[str, Any] = {}
    if clock is not None:
        timing = {"clock": clock, "sleep": clock.advance}
    code = run_job(scenario, str(target), params, out, environ={}, **timing)
    [path] = set(out.glob("*.json")) - before
    return code, json.loads(path.read_text())


def dataset_root(tmp_path: Path, record: dict[str, Any]) -> Path:
    return tmp_path / "target" / f"prism-data-{record['run_id']}"


def dataset(tmp_path: Path, record: dict[str, Any]) -> Path:
    return dataset_root(tmp_path, record) / "d0"


def flip_byte(path: Path, offset: int = 4096) -> None:
    with open(path, "r+b") as f:
        f.seek(offset)
        flipped = f.read(1)[0] ^ 1
        f.seek(offset)
        f.write(bytes([flipped]))


class ShortWrites:
    """An `os` whose `write` moves at most 65536 bytes per call."""

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    @staticmethod
    def write(fd: int, data: memoryview) -> int:
        return os.write(fd, data[:65536])


def test_short_writes_still_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(prism_bench.storage.posix, "os", ShortWrites())
    params = {"files_per_rank": 3, "file_size": [1048576], "block_size": 262144}
    code, record = run(tmp_path, "data.write", {**params, "keep": True})

    [phase] = record["phases"]
    root = dataset(tmp_path, record)
    sizes = [os.stat(root / f"f{i}-s1048576.bin").st_size for i in range(3)]
    assert (code, phase["bytes"], phase["ops"]) == (0, 3145728, 3)
    assert sizes == [1048576, 1048576, 1048576]


def test_one_phase_per_size(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = ["run", "data.write", "--target", str(tmp_path), "--out", "out"]
    argv += ["--set", "file_size=4KiB,1MiB", "--set", "files_per_rank=3"]
    argv += ["--set", "duration_s=null"]
    monkeypatch.chdir(tmp_path)
    assert main(argv) == 0

    path, *rows = capsys.readouterr().out.splitlines()
    record = json.loads(Path(path).read_text())
    phases = record["phases"]
    assert [p["name"] for p in phases] == ["write-4096", "write-1048576"]
    assert [p["bytes"] for p in phases] == [12288, 3145728]
    assert (record["io_mode"], record["durability"], record["data_pattern"]) == (
        "buffered",
        "fsync",
        f"seeded:0; distinct<={prism_bench.scenarios.data.POOL_TARGET}",
    )
    assert rows == [
        f"{p['name']}  3 ops  {p['bytes']} bytes  "
        + "  ".join(format_rate(p["throughput_bps"]))
        for p in phases
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


@pytest.mark.parametrize(
    ("name", "extra"),
    [
        pytest.param("data.write", [], id="data.write"),
        pytest.param("data.read", ["--set", "cache=as-is"], id="data.read"),
    ],
)
def test_file_size_listed_twice_is_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    extra: list[str],
) -> None:
    """`4KiB` and `4096` are one size, whose two phases would share one name and one
    set of files, so params validation refuses the list before any file exists."""
    target = tmp_path / "target"
    target.mkdir()
    argv = ["run", name, "--target", str(target), "--out", str(tmp_path / "out")]
    argv += ["--set", "file_size=4KiB,4096", "--set", "files_per_rank=1"]
    argv += ["--set", "duration_s=null", *extra, "--json"]
    code = main(argv)

    error = json.loads(capsys.readouterr().out).get("error")
    assert (code, error and error["kind"]) == (2, "validation")
    assert "file_size lists 4096 twice" in error["message"]
    assert list(target.iterdir()) == []


@pytest.mark.parametrize(
    ("params", "error"),
    [
        pytest.param({"block_size": 1000}, "not block_size=1000", id="block_size=1000"),
        pytest.param({"file_size": 12345}, "not file_size=12345", id="file_size=12345"),
        pytest.param({"file_size": 64000000}, None, id="file_size=64000000"),
    ],
)
def test_direct_alignment_rule(params: dict[str, Any], error: str | None) -> None:
    if error is None:
        parsed = DataParams.model_validate({"io_mode": "direct", **params})
        assert parsed.file_size == [64000000]
        return
    with pytest.raises(ValidationError, match=error):
        DataParams.model_validate({"io_mode": "direct", **params})


def test_files_differ_when_file_equals_block(tmp_path: Path) -> None:
    params = {"file_size": "1MiB", "block_size": "1MiB", "files_per_rank": 2}
    code, record = run(tmp_path, "data.write", {**params, "keep": True})

    root = dataset(tmp_path, record)
    first, second = (root / f"f{i}-s1048576.bin" for i in (0, 1))
    assert code == 0
    assert first.read_bytes() != second.read_bytes()


def test_verify_mismatch_names_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_phase = DataWrite.run_phase

    def run_then_flip(self: DataWrite, *args: Any) -> None:
        run_phase(self, *args)
        ctx = next(a for a in args if isinstance(a, RunContext))
        flip_byte(ctx.target / f"prism-data-{ctx.run_id}/d0/f1-s8192.bin")

    monkeypatch.setattr(DataWrite, "run_phase", run_then_flip)
    params = {"file_size": "8KiB", "block_size": "4KiB", "files_per_rank": 2}
    code, record = run(tmp_path, "data.write", params)

    assert (code, record["status"], record["error"]["kind"]) == (
        4,
        "failed",
        "verify_mismatch",
    )
    assert record["error"]["message"].endswith(
        "/d0/f1-s8192.bin differs from its seeded payload (blake2b)"
    )
    assert [(p["name"], p["bytes"]) for p in record["phases"]] == [
        ("write-8192", 16384)
    ]
    assert list((tmp_path / "target").iterdir()) == []


def test_verify_catches_flipped_byte(tmp_path: Path) -> None:
    params = {"file_size": "1MiB", "files_per_rank": 2}
    _, written = run(tmp_path, "data.write", {**params, "keep": True})
    flip_byte(dataset(tmp_path, written) / "f1-s1048576.bin")

    root = str(dataset_root(tmp_path, written))
    read = {**params, "dataset_dir": root, "cache": "as-is"}
    code, record = run(tmp_path, "data.read", read)

    assert (code, record["status"]) == (4, "failed")
    assert "/d0/f1-s1048576.bin differs" in record["error"]["message"]


MANY_FILES = {
    "file_size": "4KiB",
    "block_size": "4KiB",
    "files_per_rank": 1040,
    "durability": "close",
    "cache": "as-is",
    "assign": "peer",
}
SAMPLED = random.Random(0).sample(range(1040), 1024)
"""The 1,024 files of a verify sample of `MANY_FILES`, which leaves out 16 files
from across the 1,040, so neither the first 1,024 nor every file is the sample."""
FEW_FILES = {**MANY_FILES, "files_per_rank": 32}
FEW_SAMPLED = random.Random(0).sample(range(32), 16)
"""Twice the verify sample of 16 that a test sets."""


def verify_opens(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Return the list that collects each path `DataRead.verify` opens."""
    verify = DataRead.verify
    opened: list[str] = []

    def logged(self: DataRead, *args: Any) -> None:
        log = log_os(monkeypatch)
        # Verify reads each file through `read_and_close`.
        monkeypatch.setattr(prism_bench.storage.faults, "os", log)
        try:
            verify(self, *args)
        finally:
            opened.extend(path for name, path in log.calls if name == "open")

    monkeypatch.setattr(DataRead, "verify", logged)
    return opened


def test_verify_opens_a_seeded_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One rank reads 1,040 files, and verify opens the 1,024 that
    `random.Random(seed).sample` picks."""
    opened = verify_opens(monkeypatch)
    code, record = run(tmp_path, "data.read", MANY_FILES)

    root = dataset(tmp_path, record)
    assert (code, record["phases"][0]["ops"]) == (0, 1040)
    assert sorted(opened) == sorted(f"{root}/f{i}-s4096.bin" for i in SAMPLED)


def test_full_verify_opens_every_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `verify=full` verify opens all 32 files a rank read, though a sample
    of 16 would leave half out."""
    monkeypatch.setattr(prism_bench.scenarios.data, "VERIFY_SAMPLE", 16)
    opened = verify_opens(monkeypatch)
    code, record = run(tmp_path, "data.read", {**FEW_FILES, "verify": "full"})

    root = dataset(tmp_path, record)
    assert (code, record["phases"][0]["ops"]) == (0, 32)
    assert sorted(opened) == sorted(f"{root}/f{i}-s4096.bin" for i in range(32))


def test_verify_checks_each_reread_file_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a 1 us stonewall on a `TickingClock`, which only the run's readings
    move, one rank reads its 2 files pass after pass, and verify opens each of them
    once. So no host stall can end the phase before the second file."""
    opened = verify_opens(monkeypatch)
    params = {"file_size": "4KiB", "files_per_rank": 2, "durability": "close"}
    params |= {"cache": "as-is", "duration_s": 1e-6}
    code, record = run(tmp_path, "data.read", params, TickingClock())

    root = dataset(tmp_path, record)
    [phase] = record["phases"]
    assert (code, phase["exhausted_ranks"], phase["ops"] > 2) == (0, 0, True)
    assert sorted(opened) == [f"{root}/f0-s4096.bin", f"{root}/f1-s4096.bin"]


def test_sampled_verify_catches_a_corrupt_sampled_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(prism_bench.scenarios.data, "VERIFY_SAMPLE", 16)
    run_phase, corrupt = DataRead.run_phase, max(FEW_SAMPLED)

    def run_then_flip(self: DataRead, *args: Any) -> None:
        run_phase(self, *args)
        ctx = next(a for a in args if isinstance(a, RunContext))
        flip_byte(ctx.target / f"prism-data-{ctx.run_id}/d0/f{corrupt}-s4096.bin", 0)

    monkeypatch.setattr(DataRead, "run_phase", run_then_flip)
    code, record = run(tmp_path, "data.read", FEW_FILES)

    assert (code, record["error"]["kind"]) == (4, "verify_mismatch")
    assert record["error"]["message"].endswith(
        f"/d0/f{corrupt}-s4096.bin differs from its seeded payload (blake2b)"
    )


class LoggedListing:
    """What `OsLog.scandir` returns: a `with` block over it iterates `os.scandir(path)`
    and logs `("closedir", path)` to `calls` when it closes the iterator."""

    def __init__(self, path: str, calls: list[tuple[str, str]]) -> None:
        self._entries = os.scandir(path)
        self._path, self._calls = path, calls

    def __enter__(self) -> Iterator[os.DirEntry[str]]:
        return self._entries

    def __exit__(self, *exc: object) -> None:
        self._calls.append(("closedir", self._path))
        self._entries.close()


class OsLog:
    """An `os` that logs each `open`, `stat`, `lstat`, and `scandir` as its name and
    path, and the close of each `scandir` iterator as `closedir`, and counts `fsync`
    calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.fsyncs = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def open(self, path: str, *args: Any) -> int:
        self.calls.append(("open", path))
        return os.open(path, *args)

    def stat(self, path: str, *args: Any, **kwargs: Any) -> os.stat_result:
        self.calls.append(("stat", path))
        return os.stat(path, *args, **kwargs)

    def lstat(self, path: str, *args: Any, **kwargs: Any) -> os.stat_result:
        self.calls.append(("lstat", path))
        return os.lstat(path, *args, **kwargs)

    def scandir(self, path: str) -> LoggedListing:
        self.calls.append(("scandir", path))
        return LoggedListing(path, self.calls)

    def fsync(self, fd: int) -> None:
        self.fsyncs += 1
        os.fsync(fd)


def log_os(monkeypatch: pytest.MonkeyPatch) -> OsLog:
    log = OsLog()
    monkeypatch.setattr(prism_bench.scenarios.data, "os", log)
    monkeypatch.setattr(prism_bench.storage.posix, "os", log)
    return log


def run_world(
    tmp_path: Path,
    scenario: str,
    params: dict[str, Any],
    world: int,
    monkeypatch: pytest.MonkeyPatch,
    target: str | None = None,
) -> tuple[dict[int, int], dict[str, Any]]:
    """Run `scenario` on `world` thread ranks on `target`, by default
    `tmp_path/target`, as fixed work unless `params` sets `duration_s`, and return
    each rank's exit code and the record."""
    params = {"duration_s": None, **params}
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    out = tmp_path / "out" / scenario
    if target is None:
        target = str(tmp_path / "target")
        os.makedirs(target, exist_ok=True)
    before = set(out.glob("*.json")) if out.exists() else set()

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": str(world),
            "PRISM_RDZV": rdzv,
        }
        return run_job(scenario, target, params, out, environ=environ)

    codes = run_thread_ranks(world, rank_main)
    [path] = set(out.glob("*.json")) - before
    return codes, json.loads(path.read_text())


def bin_mtimes(root: Path) -> dict[str, int]:
    return {
        str(p.relative_to(root)): p.stat().st_mtime_ns
        for p in sorted(root.rglob("*.bin"))
    }


def test_kept_dataset_serves_other_rank_counts_and_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dataset that 2 ranks x 100 files wrote with 8 KiB blocks is read by 4 ranks
    x 50 files with 32 KiB blocks without a stat or a write in setup, and a read
    with another seed fails before it opens any dataset file."""
    common = {"file_size": "32KiB", "dataset_dir": "ds", "cache": "as-is"}
    write = {**common, "block_size": "8KiB", "files_per_rank": 100, "keep": True}
    del write["cache"]
    written, _ = run_world(tmp_path, "data.write", write, 2, monkeypatch)
    ds = tmp_path / "target" / "ds"
    mtimes = bin_mtimes(ds)

    log = log_os(monkeypatch)
    verified: list[str] = []
    read_and_close = prism_bench.storage.faults.read_and_close

    def logged(path: str, *args: Any) -> Any:
        verified.append(path)
        return read_and_close(path, *args)

    # Verify reads each file through `read_and_close`, outside the log's `os`.
    monkeypatch.setattr(prism_bench.scenarios.data, "read_and_close", logged)
    read = {**common, "block_size": "32KiB", "files_per_rank": 50, "dir_files": 100}
    codes, record = run_world(tmp_path, "data.read", read, 4, monkeypatch)
    calls = Counter(name for name, path in log.calls if path.startswith(str(ds)))
    log.calls.clear()
    failed, rejected = run_world(
        tmp_path, "data.read", {**read, "seed": 1}, 4, monkeypatch
    )

    assert (written, codes) == ({0: 0, 1: 0}, {0: 0, 1: 0, 2: 0, 3: 0})
    assert (record["status"], record["phases"][0]["ops"]) == ("ok", 200)
    assert set(mtimes) == {f"d{i // 100}/f{i}-s32768.bin" for i in range(200)}
    assert bin_mtimes(ds) == mtimes
    # The 200 timed reads, and verify's read of each kept file once.
    assert calls == {"open": 200}
    assert (len(verified), len(set(verified))) == (200, 200)
    assert all(path.startswith(str(ds)) for path in verified)
    assert failed == {0: 2, 1: 2, 2: 2, 3: 2}
    assert rejected["error"]["kind"] == "context_conflict"
    assert rejected["error"]["message"] == (
        f"dataset_dir {ds} holds seed=0 in prism-dataset.json, but this run has seed=1"
    )
    assert [path for _, path in log.calls if path.startswith(str(ds))] == []


def read_lists(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[int]]:
    """Return the dict that collects, per rank thread, the global index of each file
    `DataRead.run_phase` opens under either `api`, in open order."""
    lists: dict[str, list[int]] = {}
    reading: set[str] = set()
    open_for, run_phase = prism_bench.storage.posix.open_for, DataRead.run_phase

    def log(path: str) -> None:
        name = threading.current_thread().name
        if name in reading:
            index = path.rsplit("/f", 1)[1].split("-")[0]
            lists.setdefault(name, []).append(int(index))

    def logged_open(path: str, *args: Any) -> int:
        log(path)
        return open_for(path, *args)

    def logged_fsspec() -> SimpleNamespace:
        fs = local_fsspec()

        def fs_open(path: str, *args: Any) -> Any:
            log(path)
            return fs.open(path, *args)

        return SimpleNamespace(open=fs_open)

    def logged_run(self: DataRead, *args: Any) -> None:
        reading.add(threading.current_thread().name)
        try:
            run_phase(self, *args)
        finally:
            reading.discard(threading.current_thread().name)

    monkeypatch.setattr(prism_bench.scenarios.data, "open_for", logged_open)
    monkeypatch.setattr(prism_bench.scenarios.data, "local_fsspec", logged_fsspec)
    monkeypatch.setattr(DataRead, "run_phase", logged_run)
    return lists


# random.Random(0).shuffle orders 8 files as [4, 1, 5, 2, 0, 3, 7, 6], and seeds 1
# to 3 as [3, 6, 1, 5, 7, 0, 4, 2], [5, 3, 4, 1, 2, 6, 7, 0], and
# [0, 5, 7, 2, 1, 6, 4, 3]. It orders 2 files as [0, 1] for seed 0 and [1, 0] for
# seeds 1 to 3.
@pytest.mark.parametrize(
    ("params", "lists"),
    [
        pytest.param(
            {},
            {"rank0": [4, 0], "rank1": [1, 3], "rank2": [5, 7], "rank3": [2, 6]},
            id="global",
        ),
        pytest.param(
            {"assign": "all"},
            {
                "rank0": [4, 1, 5, 2, 0, 3, 7, 6],
                "rank1": [3, 6, 1, 5, 7, 0, 4, 2],
                "rank2": [5, 3, 4, 1, 2, 6, 7, 0],
                "rank3": [0, 5, 7, 2, 1, 6, 4, 3],
            },
            id="all",
        ),
        pytest.param(
            {"assign": "peer", "read_peer": 1, "order": "shuffled"},
            {"rank0": [2, 3], "rank1": [5, 4], "rank2": [7, 6], "rank3": [1, 0]},
            id="peer",
        ),
        pytest.param(
            {"assign": "all", "hot": True, "layout": "shared"},
            {"rank0": [0, 0], "rank1": [0, 0], "rank2": [0, 0], "rank3": [0, 0]},
            id="all-hot",
        ),
    ],
)
def test_assign_read_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    lists: dict[str, list[int]],
) -> None:
    """4 ranks x 2 files: `global`, the default, deals one `seed` permutation out
    by position, `all` gives each rank every file in its `seed + rank` order,
    `peer` reads the files of rank r + 1 in its `seed + rank` order, and `hot` reads
    file 0 twice on each rank whatever `assign` says."""
    read = read_lists(monkeypatch)
    common = {"file_size": "4KiB", "files_per_rank": 2, "cache": "as-is"}
    codes, record = run_world(
        tmp_path, "data.read", {**common, **params}, 4, monkeypatch
    )

    assert (codes, record["scenario_version"]) == (
        {0: 0, 1: 0, 2: 0, 3: 0},
        load_scenario("data.read").version,
    )
    assert dict(sorted(read.items())) == lists


@pytest.mark.parametrize(
    ("assign", "api", "ops", "copies"),
    [
        ("global", "posix", 100, 1),
        ("all", "posix", 400, 4),
        ("all", "fsspec", 400, 4),
    ],
)
def test_assign_covers_every_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    assign: str,
    api: str,
    ops: int,
    copies: int,
) -> None:
    """4 ranks x 100 files: `global` reads each of the 400 files once, `all` reads
    each on every rank under either `api`, and every rank reads files of at least 3
    of the 4 ranks that wrote them."""
    read = read_lists(monkeypatch)
    params = {"file_size": "4KiB", "files_per_rank": 100, "cache": "as-is"}
    codes, record = run_world(
        tmp_path, "data.read", {**params, "assign": assign, "api": api}, 4, monkeypatch
    )

    [phase] = record["phases"]
    assert codes == {0: 0, 1: 0, 2: 0, 3: 0}
    assert [r["ops"] for r in phase["per_rank"]] == [ops] * 4
    assert Counter(i for files in read.values() for i in files) == dict.fromkeys(
        range(400), copies
    )
    assert min(len({i // 100 for i in files}) for files in read.values()) >= 3


def test_default_phases_stop_at_300_s() -> None:
    write = DataWrite().phases(DataParams())
    read = DataRead().phases(DataReadParams())
    assert [(p.name, p.iterations, p.stonewall_ns) for p in write + read] == [
        ("write-67108864", 4, 300_000_000_000),
        ("read-67108864", 4, 300_000_000_000),
    ]


@pytest.mark.parametrize(
    ("cache", "io_mode", "ops", "wall_ns", "exhausted", "files"),
    [
        pytest.param("as-is", "buffered", 3, 105, 0, [0, 1, 0], id="as-is"),
        pytest.param("warm", "buffered", 3, 105, 0, [0, 1, 0], id="warm"),
        pytest.param("cold", "direct", 3, 105, 0, [0, 1, 0], id="cold-direct"),
        pytest.param("cold", "buffered", 2, 70, 1, [0, 1], id="cold-buffered"),
    ],
)
def test_stonewall_read_starts_another_pass(
    cache: str,
    io_mode: str,
    ops: int,
    wall_ns: int,
    exhausted: int,
    files: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On `FakeStorage`, where reading a file of two blocks costs 35 ns, 1 rank x 2
    files under an 80 ns stonewall reads files 0 and 1, then file 0 again, and stops
    at 105 ns with no rank exhausted. Under `cold` with `buffered` IO it reads each
    file once and the rank is exhausted, because the page cache would serve the
    second pass. `FakeStorage` has no filesystem for the O_DIRECT probe to ask."""
    read = read_lists(monkeypatch)
    monkeypatch.setattr(prism_bench.scenarios.data, "probe_direct", lambda _: None)
    params = {"files_per_rank": 2, "file_size": [8192], "block_size": 4096}
    params |= {"cache": cache, "io_mode": io_mode, "duration_s": 8e-08}
    code, phase, _ = run_fake_phase("data.read", params, tmp_path, monkeypatch)

    assert (code, phase["ops"], phase["wall_ns"]) == (0, ops, wall_ns)
    assert (phase["stonewall_ns"], phase["exhausted_ranks"]) == (80, exhausted)
    assert read == {"MainThread": files}


@pytest.mark.parametrize(
    ("cap", "ops", "wall_ns", "files"),
    [
        pytest.param(3, 3, 105, [0, 1, 0], id="cap"),
        pytest.param(1, 2, 70, [0, 1], id="first-pass"),
    ],
)
def test_reread_cap_ends_the_phase(
    cap: int,
    ops: int,
    wall_ns: int,
    files: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On `FakeStorage`, where reading a file of two blocks costs 35 ns, 1 rank x 2
    files under a 1000 ns stonewall stops after `REREAD_CAP` reads, set to 3, or at
    the end of its first pass when the cap is 1, and the rank is exhausted."""
    read = read_lists(monkeypatch)
    monkeypatch.setattr(prism_bench.scenarios.data, "REREAD_CAP", cap)
    params = {"files_per_rank": 2, "file_size": [8192], "block_size": 4096}
    params |= {"cache": "as-is", "duration_s": 1e-06}
    code, phase, _ = run_fake_phase("data.read", params, tmp_path, monkeypatch)

    assert (code, phase["ops"], phase["wall_ns"]) == (0, ops, wall_ns)
    assert (phase["stonewall_ns"], phase["exhausted_ranks"]) == (1000, 1)
    assert read == {"MainThread": files}


def test_list_phase_precedes_the_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2 ranks x 100 files of 32 KiB under `per_rank` with `dir_files=50`: with
    `list=true` the record has a phase `list` of 200 ops per rank before
    `read-32768`, as-is under `cache=warm`, both while the run markers sit in the
    root and once the manifest does. Without `list` it has no such phase."""
    params = {"file_size": "32KiB", "block_size": "32KiB", "files_per_rank": 100}
    params |= {"dir_files": 50, "cache": "warm", "dataset_dir": "ds", "list": True}
    _, marked = run_world(tmp_path, "data.read", params, 2, monkeypatch)
    _, manifested = run_world(tmp_path, "data.read", params, 2, monkeypatch)
    _, plain = run_world(
        tmp_path, "data.read", {**params, "list": False}, 2, monkeypatch
    )

    for record in (marked, manifested):
        shape = [
            (p["name"], [r["ops"] for r in p["per_rank"]], p["bytes"], p["cache"])
            for p in record["phases"]
        ]
        assert [(n, ops, b, c["policy"]) for n, ops, b, c in shape] == [
            ("list", [200, 200], 0, "as-is"),
            ("read-32768", [100, 100], 6553600, "warm"),
        ]
    assert (tmp_path / "target" / "ds" / "prism-dataset.json").is_file()
    assert [p["name"] for p in plain["phases"]] == ["read-32768"]


def test_list_walk_reads_each_directory_as_it_reaches_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1 rank x 100 files with `dir_files=50`: the walk lists the root, then each
    directory just before it stats that directory's 50 files, once each, and stats
    no directory."""
    log = log_os(monkeypatch)
    params = {"file_size": "4KiB", "files_per_rank": 100, "dir_files": 50}
    code, record = run(
        tmp_path, "data.read", {**params, "cache": "as-is", "list": True}
    )

    root = str(dataset_root(tmp_path, record))
    start = log.calls.index(("scandir", root))
    walk = [(n, p) for n, p in log.calls[start:] if n in ("scandir", "stat")]
    first, second = (p for n, p in walk[1:] if n == "scandir")
    files = {f"{root}/d{i // 50}/f{i}-s4096.bin" for i in range(100)}
    assert code == 0
    assert {first, second} == {f"{root}/d0", f"{root}/d1"}
    assert [(n, p if n == "scandir" else os.path.dirname(p)) for n, p in walk] == [
        ("scandir", root),
        ("scandir", first),
        *[("stat", first)] * 50,
        ("scandir", second),
        *[("stat", second)] * 50,
    ]
    assert {p for n, p in walk if n == "stat"} == files


def test_list_times_every_directory_read_inside_an_op() -> None:
    """On `FakeStorage`, 2 files with `dir_files=1`: the walk's 5 calls, a scandir of
    the root and of each directory and a stat of each file, all fall inside op spans,
    the first two included."""
    case = {"file_size": [8192], "block_size": 4096, "files_per_rank": 2}
    case |= {"dir_files": 1, "list": True, "duration_s": None}
    [verdict] = check_scenario("data.read", [case]).cases
    details = {c.id: c.detail for c in verdict.checks if c.phase == "list"}
    assert (details["window"], details["gap"]) == (
        "wall 35 ns = 5 span calls x 7 + 0 gap calls x 29 + 0 ns sleep",
        "0 calls between op spans, 0 before the first, 0 after the last",
    )


def test_list_cut_by_the_stonewall_closes_its_directories_after_the_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1 rank x 4 files with `dir_files=1` and a 1 ns stonewall: the `list` phase
    stops after its first op, which names the dataset root in `slow_ops` and leaves
    the root and a second directory open, and both close after the phase ends,
    outside its window."""
    log = log_os(monkeypatch)
    finish = Recorder.finish

    def logged_finish(self: Recorder, t1_ns: int) -> RankPhase:
        phase = finish(self, t1_ns)
        log.calls.append(("finish", phase.name))
        return phase

    monkeypatch.setattr(Recorder, "finish", logged_finish)
    params = {"file_size": "4KiB", "files_per_rank": 4, "dir_files": 1}
    params |= {"cache": "as-is", "list": True, "duration_s": 1e-9}
    code, record = run(tmp_path, "data.read", params)

    root = str(dataset_root(tmp_path, record))
    start = log.calls.index(("scandir", root))
    end = log.calls.index(("finish", "read-4096"))
    walk = [(n, p) for n, p in log.calls[start:end] if n != "open"]
    _, (_, first), (_, file), _, (_, second), *_ = walk
    listing = record["phases"][0]
    [op] = listing["slow_ops"]
    assert (code, listing["ops"], op["path"]) == (0, 1, os.path.basename(root))
    assert os.path.dirname(file) == first != second
    assert {first, second} <= {f"{root}/d{i}" for i in range(4)}
    assert walk == [
        ("scandir", root),
        ("scandir", first),
        ("stat", file),
        ("closedir", first),
        ("scandir", second),
        ("finish", "list"),
        ("closedir", second),
        ("closedir", root),
    ]


def test_hot_read_one_file(tmp_path: Path) -> None:
    params = {"layout": "shared", "hot": True, "files_per_rank": 3}
    code, record = run(
        tmp_path, "data.read", {**params, "file_size": "1MiB", "keep": True}
    )

    [phase] = record["phases"]
    names = [p.name for p in dataset_root(tmp_path, record).glob("*.bin")]
    assert (code, phase["ops"], phase["bytes"]) == (0, 3, 3145728)
    assert names == ["f0-s1048576.bin"]
    with pytest.raises(ValidationError, match="hot needs layout=shared"):
        DataReadParams.model_validate({"hot": True})


def test_warm_read_caches_the_files_it_reads(tmp_path: Path) -> None:
    params = {"file_size": "1MiB", "files_per_rank": 2, "cache": "warm"}
    code, record = run(tmp_path, "data.read", params)

    assert (code, record["phases"][0]["cache"]["residency_before_pct"]) == (0, 100.0)
    assert list((tmp_path / "target").iterdir()) == []


def test_default_pool_is_64_mib() -> None:
    # The session fixture shrinks the default pool in this process, not in a child.
    code = "from prism_bench.scenarios.data import DataParams, _pool_for; "
    code += "print(_pool_for(DataParams()).period)"
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout == "67108864\n"


@pytest.mark.parametrize(
    ("pool_bytes", "block_size", "index", "digest"),
    [
        pytest.param(
            8192, 4096, 0, "7edd1bd621063d4b4345931bee0a7990", id="two-grains"
        ),
        pytest.param(
            2**20, 4096, 0, "7edd1bd621063d4b4345931bee0a7990", id="same-below"
        ),
        pytest.param(8192, 4096, 1, "b33f43b310ed27514390cf7d105ad97f", id="wraps"),
        pytest.param(2**20, 4096, 1, "4f171ee29c9c3f98350d29ab1ba49a0a", id="no-wrap"),
        pytest.param(12289, 4096, 2, "97ac7c977f6260cb2e72dcc059431613", id="rounded"),
        pytest.param(8192, 8192, 1, "b33f43b310ed27514390cf7d105ad97f", id="wraps-8k"),
        pytest.param(2**20, 1, 1, "4f171ee29c9c3f98350d29ab1ba49a0a", id="no-wrap-1b"),
    ],
)
def test_grain_layout_known_answer(
    pool_bytes: int, block_size: int, index: int, digest: str
) -> None:
    # Two 4096-byte grains of the seed-7 stream: grains 0, 1 for file 0, and for
    # file 1 grains 1, 0 in a two-grain pool, 1, 2 in a larger one. 12289 bytes
    # round down to three grains, so file 2 takes grains 2, 0. The block size
    # changes how the bytes are cut, not which bytes a file holds.
    params = {"seed": 7, "block_size": block_size, "pool_bytes": pool_bytes}
    pool = _pool_for(DataParams.model_validate(params))
    assert expected_digest(pool, index, 8192).hex()[:32] == digest


@pytest.mark.parametrize(
    ("params", "error"),
    [
        pytest.param(
            {"pool_bytes": 8191},
            "pool_bytes needs at least two 4096-byte grains, 8192 bytes, not 8191",
            id="pool-8191",
        ),
        pytest.param({"pool_bytes": 8192, "block_size": "1MiB"}, None, id="pool-8192"),
        pytest.param(
            {"dir_files": 10, "layout": "shared"},
            "dir_files needs layout=per_rank",
            id="dir_files-shared",
        ),
        pytest.param(
            {"read_peer": 1},
            "read_peer needs assign=peer, not assign=global",
            id="read_peer-global",
        ),
        pytest.param(
            {"order": "shuffled", "assign": "all"},
            "order=shuffled needs assign=peer, not assign=all",
            id="shuffled-all",
        ),
        pytest.param({"read_fraction": 0}, "greater than 0", id="read_fraction-0"),
        pytest.param(
            {"read_fraction": 1.5}, "less than or equal to 1", id="read_fraction-1.5"
        ),
        pytest.param(
            {"range_bytes": 4096},
            "range_bytes needs read_fraction below 1 or access=random",
            id="range_bytes-whole-file",
        ),
        pytest.param(
            {"api": "fsspec", "access": "random"},
            "read_fraction below 1 or access=random needs api=posix, not api=fsspec",
            id="sparse-fsspec",
        ),
        pytest.param(
            {"io_mode": "direct", "read_fraction": 0.5, "range_bytes": 1000},
            "io_mode=direct needs multiples of 4096 bytes, not range_bytes=1000",
            id="direct-range_bytes-1000",
        ),
    ],
)
def test_param_rules(params: dict[str, Any], error: str | None) -> None:
    if error is None:
        assert DataReadParams.model_validate(params).pool_bytes == 8192
        return
    with pytest.raises(ValidationError, match=error):
        DataReadParams.model_validate(params)


FOUR_FILES = {
    "file_size": "8KiB",
    "block_size": "4KiB",
    "files_per_rank": 4,
    "durability": "close",
}


def write_kept(tmp_path: Path, **params: Any) -> Path:
    """Write a kept 1-rank dataset of `FOUR_FILES` at `target/ds`, return its root."""
    code, _ = run(
        tmp_path,
        "data.write",
        {**FOUR_FILES, "dataset_dir": "ds", "keep": True, **params},
    )
    assert code == 0
    return tmp_path / "target" / "ds"


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        pytest.param(
            {"seed": 1},
            "seed=0 in prism-dataset.json, but this run has seed=1",
            id="seed",
        ),
        pytest.param(
            {"pool_bytes": 8192},
            "pool_bytes=1048576 in prism-dataset.json, but this run has pool_bytes=8192",
            id="pool_bytes",
        ),
        pytest.param(
            {"layout": "shared"},
            "layout=per_rank in prism-dataset.json, but this run has layout=shared",
            id="layout",
        ),
        pytest.param(
            {"dir_files": 2},
            "dir_files=4 in prism-dataset.json, but this run has dir_files=2",
            id="dir_files",
        ),
    ],
)
@pytest.mark.parametrize("scenario", ["data.read", "data.write"])
def test_manifest_rejects_other_params_before_any_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    changed: dict[str, Any],
    message: str,
) -> None:
    ds = write_kept(tmp_path)
    log = log_os(monkeypatch)
    params = {**FOUR_FILES, "dataset_dir": "ds", **changed}
    code, record = run(tmp_path, scenario, params)

    assert (code, record["error"]["kind"]) == (2, "context_conflict")
    assert record["error"]["message"] == f"dataset_dir {ds} holds {message}"
    assert [path for _, path in log.calls if path.startswith(str(ds))] == []
    assert (ds / "prism-dataset.json").exists()


@pytest.mark.parametrize(
    ("scenario", "params", "files"),
    [
        pytest.param("data.write", {"keep": True}, {"8192": 4}, id="write-keep"),
        pytest.param("data.write", {"dataset_dir": "ds"}, {"8192": 4}, id="write-dir"),
        pytest.param(
            "data.write",
            {"keep": True, "duration_s": 60.0},
            {"8192": 4},
            id="write-stonewall",
        ),
        pytest.param(
            "data.write", {"keep": True, "duration_s": 1e-9}, None, id="write-cut-short"
        ),
        pytest.param("data.read", {"keep": True}, {"8192": 4}, id="read-keep"),
        pytest.param(
            "data.read",
            {"keep": True, "hot": True, "layout": "shared"},
            {"8192": 1},
            id="read-hot",
        ),
    ],
)
def test_manifest_counts_what_a_kept_run_wrote(
    tmp_path: Path, scenario: str, params: dict[str, Any], files: dict[str, int] | None
) -> None:
    run_params = {**FOUR_FILES, "cache": "as-is", **params}
    if scenario == "data.write":
        del run_params["cache"]
    code, record = run(tmp_path, scenario, run_params)
    root = (
        tmp_path
        / "target"
        / params.get("dataset_dir", f"prism-data-{record['run_id']}")
    )
    manifest = root / "prism-dataset.json"

    assert code == 0
    if files is None:
        assert not manifest.exists()
        return
    shared = params.get("layout") == "shared"
    assert json.loads(manifest.read_text()) == {
        "seed": 0,
        "pool_bytes": 1048576,
        "grain": 4096,
        "layout": "shared" if shared else "per_rank",
        "dir_files": None if shared else 4,
        "files": files,
    }


@pytest.mark.parametrize(
    ("files_per_rank", "count", "added"),
    [
        pytest.param(6, 6, ["d1/f4-s8192.bin", "d1/f5-s8192.bin"], id="more"),
        pytest.param(2, 4, [], id="fewer"),
    ],
)
def test_read_adds_files_the_manifest_lacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    files_per_rank: int,
    count: int,
    added: list[str],
) -> None:
    ds = write_kept(tmp_path)
    mtimes = bin_mtimes(ds)
    manifest = ds / "prism-dataset.json"
    inode = manifest.stat().st_ino
    log = log_os(monkeypatch)
    params = {**FOUR_FILES, "files_per_rank": files_per_rank, "dir_files": 4}
    code, _ = run(
        tmp_path, "data.read", {**params, "dataset_dir": "ds", "cache": "as-is"}
    )
    after = bin_mtimes(ds)
    looked_up = [
        path for name, path in log.calls if name == "lstat" and path.startswith(str(ds))
    ]

    assert code == 0
    assert sorted(set(after) - set(mtimes)) == added
    assert {k: after[k] for k in mtimes} == mtimes
    assert looked_up == [str(ds / name) for name in added] * 2
    assert json.loads(manifest.read_text())["files"] == {"8192": count}
    assert (manifest.stat().st_ino == inode) == (added == [])


def test_read_without_manifest_keeps_every_file(tmp_path: Path) -> None:
    """With no manifest, as after a run cut short, nothing says which files the dataset
    holds, so setup refuses the rank's first file and keeps every file, a short one
    included."""
    ds = write_kept(tmp_path)
    (ds / "prism-dataset.json").unlink()
    os.truncate(ds / "d0" / "f1-s8192.bin", 100)
    inodes = {p: p.stat().st_ino for p in ds.rglob("*.bin")}
    code, record = run(
        tmp_path, "data.read", {**FOUR_FILES, "dataset_dir": "ds", "cache": "as-is"}
    )

    assert (code, record["error"]) == (
        2,
        {
            "kind": "context_conflict",
            "message": unclaimed(ds / "d0" / "f0-s8192.bin", ds),
            "rank": 0,
            "capability": None,
        },
    )
    assert {p: p.stat().st_ino for p in inodes} == inodes
    assert (ds / "d0" / "f1-s8192.bin").stat().st_size == 100
    assert not (ds / "prism-dataset.json").exists()


def test_read_of_unmanifested_dataset_keeps_the_file_it_holds(
    tmp_path: Path,
) -> None:
    """A data.write that the stonewall cut short leaves its dataset without a
    manifest. A data.read of it with another seed fails setup naming the file
    that the write left, and keeps it."""
    common = {"dataset_dir": "ds", "file_size": "64KiB", "files_per_rank": 4}
    code, wrote = run(tmp_path, "data.write", {**common, "duration_s": 0.000001})
    assert (code, wrote["phases"][0]["ops"]) == (0, 1)
    ds = tmp_path / "target" / "ds"
    assert not (ds / "prism-dataset.json").exists()
    path = ds / "d0" / "f0-s65536.bin"
    before = path.read_bytes()
    params = {**common, "seed": 1, "cache": "as-is", "duration_s": None}
    code, read = run(tmp_path, "data.read", params)
    assert (code, read["status"], read["error"]["kind"], read["error"]["message"]) == (
        2,
        "failed",
        "context_conflict",
        unclaimed(path, ds),
    )
    assert path.read_bytes() == before


def tree_state(root: Path) -> dict[str, tuple[int, bytes]]:
    return {
        str(path.relative_to(root)): (path.stat().st_ino, path.read_bytes())
        for path in root.rglob("*")
        if path.is_file() and not path.is_symlink()
    }


def unclaimed(path: Path, ds: Path) -> str:
    return (
        f"{path} exists, but {ds}/prism-dataset.json does not count it; "
        "remove it or choose another dataset_dir"
    )


PLANTED = b"\xcd" * 8192


class PlantingOs:
    """An `os` that writes `PLANTED` at the first `link`, `rename`, or `replace` onto
    a path that ends with `suffix`. Its `link` raises `link_errno` when set, as on a
    filesystem without hard links."""

    def __init__(self, suffix: str | None, link_errno: int | None) -> None:
        self._suffix = suffix
        self.link_errno = link_errno
        self.planted: Path | None = None
        self.inode: int | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def _plant(self, dst: str) -> None:
        if (
            self._suffix is not None
            and dst.endswith(self._suffix)
            and self.planted is None
        ):
            path = Path(dst)
            path.write_bytes(PLANTED)
            self.planted = path
            self.inode = path.stat().st_ino

    def link(self, src: str, dst: str) -> None:
        self._plant(dst)
        if self.link_errno is not None:
            raise OSError(self.link_errno, os.strerror(self.link_errno), src, None, dst)
        os.link(src, dst)

    def rename(self, src: str, dst: str) -> None:
        self._plant(dst)
        os.rename(src, dst)

    def replace(self, src: str, dst: str) -> None:
        self._plant(dst)
        os.replace(src, dst)


@pytest.mark.parametrize(
    ("kept", "planted", "data", "files_per_rank", "extra"),
    [
        pytest.param(False, "d0/f0-s8192.bin", b"\xab" * 8192, 1, {}, id="same-size"),
        pytest.param(False, "d0/f0-s8192.bin", b"\xab" * 100, 1, {}, id="wrong-size"),
        pytest.param(
            False, "d0/f2-s8192.bin", b"\xab" * 100, 4, {}, id="among-missing"
        ),
        pytest.param(
            False,
            "d1/f3-s8192.bin",
            b"\xab" * 8192,
            4,
            {"dir_files": 2},
            id="later-dir",
        ),
        pytest.param(
            False,
            "d1/f3-s4096.bin",
            b"\xab" * 4096,
            4,
            {"dir_files": 2, "file_size": "8KiB,4KiB"},
            id="second-size",
        ),
        pytest.param(
            True,
            "d1/f5-s8192.bin",
            b"\xab" * 8192,
            6,
            {"dir_files": 4},
            id="beyond-count",
        ),
        pytest.param(
            True,
            "d1/f4-s8192.bin",
            b"\xab" * 100,
            6,
            {"dir_files": 4},
            id="beyond-count-wrong-size",
        ),
    ],
)
def test_read_refuses_a_file_no_manifest_counts(
    tmp_path: Path,
    kept: bool,
    planted: str,
    data: bytes,
    files_per_rank: int,
    extra: dict[str, Any],
) -> None:
    """A file under one of the rank's names that the manifest does not count fails setup
    with `context_conflict` naming it, of the file's size or another, with a manifest or
    without one. The name may be of a later `file_size` than the first. Setup refuses
    it before the rank writes any file or makes any directory, so the dataset dir
    stays as it was."""
    ds = write_kept(tmp_path) if kept else tmp_path / "target" / "ds"
    path = ds / planted
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    before = tree_state(ds)
    entries = sorted(str(p.relative_to(ds)) for p in ds.rglob("*"))

    code, record = run(
        tmp_path,
        "data.read",
        {
            **FOUR_FILES,
            "files_per_rank": files_per_rank,
            **extra,
            "dataset_dir": "ds",
            "cache": "as-is",
        },
    )

    assert (code, record["status"], record["phases"]) == (2, "failed", [])
    assert record["error"] == {
        "kind": "context_conflict",
        "message": unclaimed(path, ds),
        "rank": 0,
        "capability": None,
    }
    assert tree_state(ds) == before
    assert sorted(str(p.relative_to(ds)) for p in ds.rglob("*")) == entries


@pytest.mark.parametrize(
    "pointee",
    [pytest.param("nowhere", id="dangling"), pytest.param("f2-s8192.bin", id="loop")],
)
def test_read_refuses_a_symlink_no_manifest_counts(
    tmp_path: Path, pointee: str
) -> None:
    """A symbolic link under one of the rank's names counts as an entry there, also
    when it leads nowhere or to itself, so setup fails with `context_conflict` naming
    it before the rank writes any file, and keeps it."""
    ds = tmp_path / "target" / "ds"
    link = ds / "d0" / "f2-s8192.bin"
    link.parent.mkdir(parents=True)
    os.symlink(pointee, link)

    code, record = run(
        tmp_path, "data.read", {**FOUR_FILES, "dataset_dir": "ds", "cache": "as-is"}
    )

    assert (code, record["status"], record["phases"]) == (2, "failed", [])
    assert record["error"] == {
        "kind": "context_conflict",
        "message": unclaimed(link, ds),
        "rank": 0,
        "capability": None,
    }
    assert tree_state(ds) == {}
    assert os.readlink(link) == pointee


def test_read_refused_on_one_rank_leaves_no_file_of_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0 finds a file that no manifest counts and fails setup, while rank 1
    writes its 2 files. No rank's verify ran, so no manifest counts them, and rank 1's
    teardown removes them, so the dataset dir holds only the file it held before."""
    ds = tmp_path / "target" / "ds"
    f0 = ds / "d0" / "f0-s8192.bin"
    f0.parent.mkdir(parents=True)
    f0.write_bytes(b"\xab" * 8192)
    before = tree_state(ds)

    codes, record = run_world(
        tmp_path,
        "data.read",
        {**FOUR_FILES, "files_per_rank": 2, "dataset_dir": "ds", "cache": "as-is"},
        2,
        monkeypatch,
    )

    assert codes == {0: 2, 1: 2}
    assert record["error"] == {
        "kind": "context_conflict",
        "message": unclaimed(f0, ds),
        "rank": 0,
        "capability": None,
    }
    assert tree_state(ds) == before


@pytest.mark.parametrize(
    "link_errno",
    [pytest.param(None, id="link"), pytest.param(errno.EPERM, id="no-links")],
)
@pytest.mark.parametrize(
    "dataset_dir",
    [pytest.param("ds", id="dataset_dir"), pytest.param(None, id="run-named")],
)
def test_read_never_replaces_a_file_that_appears_before_its_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    link_errno: int | None,
    dataset_dir: str | None,
) -> None:
    """A file that another process creates under a name after setup checked it, just
    before setup publishes its own file there, is not replaced, by `link` or, without
    hard links, by the `O_EXCL` create. Setup fails naming it, its temp file goes, and
    teardown removes the file that setup published before it, in a `dataset_dir` and
    in a run-named root, and keeps the other process's file."""
    planting_os = PlantingOs("/d0/f1-s8192.bin", link_errno)
    monkeypatch.setattr(prism_bench.scenarios.data, "os", planting_os)
    params = {**FOUR_FILES, "cache": "as-is"}
    if dataset_dir is not None:
        params["dataset_dir"] = dataset_dir
    code, record = run(tmp_path, "data.read", params)
    ds = (
        tmp_path / "target" / dataset_dir
        if dataset_dir is not None
        else dataset_root(tmp_path, record)
    )
    f1 = planting_os.planted

    assert (code, record["status"]) == (2, "failed")
    assert f1 is not None
    assert record["error"] == {
        "kind": "context_conflict",
        "message": unclaimed(f1, ds),
        "rank": 0,
        "capability": None,
    }
    assert (f1.stat().st_ino, f1.read_bytes()) == (planting_os.inode, PLANTED)
    assert not any(path.name.endswith(".tmp") for path in f1.parent.iterdir())
    assert not (ds / "d0" / "f0-s8192.bin").exists()


@pytest.mark.parametrize(
    "err",
    [
        pytest.param(errno.EPERM, id="EPERM"),
        pytest.param(errno.EOPNOTSUPP, id="EOPNOTSUPP"),
        pytest.param(errno.EXDEV, id="EXDEV"),
        pytest.param(errno.ENOSYS, id="ENOSYS"),
    ],
)
def test_read_without_hard_links_creates_each_file_exclusively(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, err: int
) -> None:
    """On a filesystem without hard links, where `link` fails with EPERM, EOPNOTSUPP, or
    EXDEV, or on a FUSE filesystem whose daemon has no link op, where Linux before
    6.15 fails it with ENOSYS, setup creates each file under its own name with
    `O_EXCL`, so the run still passes."""
    ds = tmp_path / "target" / "ds"
    monkeypatch.setattr(prism_bench.scenarios.data, "os", PlantingOs(None, err))
    code, record = run(
        tmp_path, "data.read", {**FOUR_FILES, "dataset_dir": "ds", "cache": "as-is"}
    )

    assert (code, record["status"]) == (0, "ok")
    manifest = json.loads((ds / "prism-dataset.json").read_text())
    assert manifest["files"] == {"8192": 4}
    assert sorted(path.name for path in (ds / "d0").iterdir()) == [
        "f0-s8192.bin",
        "f1-s8192.bin",
        "f2-s8192.bin",
        "f3-s8192.bin",
    ]


class FullAfterExclusiveCreate:
    """An `os` whose `link` fails with EPERM, as on a filesystem without hard links,
    and whose second `write` to the file that `open` creates at `path` with `O_EXCL`
    raises ENOSPC. It keeps the temp names that the directory of `path` holds when
    that create starts."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._writes: dict[int, int] = {}
        self.temps_at_create: list[str] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def link(self, src: str, dst: str) -> None:
        raise OSError(errno.EPERM, os.strerror(errno.EPERM), src, None, dst)

    def open(self, path: str, flags: int, mode: int = 0o777) -> int:
        if (
            Path(path) == self._path
            and flags & os.O_EXCL
            and self.temps_at_create is None
        ):
            self.temps_at_create = sorted(
                p.name for p in self._path.parent.iterdir() if p.name.endswith(".tmp")
            )
            fd = os.open(path, flags, mode)
            self._writes[fd] = 0
            return fd
        return os.open(path, flags, mode)

    def write(self, fd: int, data: memoryview) -> int:
        if fd in self._writes:
            self._writes[fd] += 1
            if self._writes[fd] == 2:
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return os.write(fd, data)


def test_read_without_hard_links_removes_a_file_it_could_not_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without hard links, setup removes the temp name before it creates the file
    under its own name, and a write of that file that fails with ENOSPC removes the
    file, so no part of it stays and a retry passes."""
    f0 = tmp_path / "target" / "ds" / "d0" / "f0-s8192.bin"
    fake = FullAfterExclusiveCreate(f0)
    params = {**FOUR_FILES, "dataset_dir": "ds", "cache": "as-is"}
    with monkeypatch.context() as m:
        m.setattr(prism_bench.scenarios.data, "os", fake)
        m.setattr(prism_bench.storage.posix, "os", fake)
        code, record = run(tmp_path, "data.read", params)
    left = sorted(p.name for p in f0.parent.iterdir())
    retry, retried = run(tmp_path, "data.read", params)

    assert (code, record["error"]) == (
        4,
        {
            "kind": "io_error",
            "message": "write gave ENOSPC after 0 of 4096 bytes",
            "rank": 0,
            "capability": None,
        },
    )
    assert fake.temps_at_create == []
    assert left == []
    assert (retry, retried["status"]) == (0, "ok")


@pytest.mark.parametrize(
    ("link_errno", "suffix"),
    [
        pytest.param(None, ".tmp", id="link"),
        pytest.param(errno.EPERM, "f0-s8192.bin", id="no-links"),
    ],
)
def test_read_stopped_in_a_setup_write_leaves_no_part_of_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_errno: int | None, suffix: str
) -> None:
    """A stop in the second write of the first file leaves its directory empty,
    whether setup writes a temp file to link or, without hard links, creates the
    file under its own name with `O_EXCL`."""
    d0 = tmp_path / "target" / "ds" / "d0"

    class StopOnSecondWrite(PlantingOs):
        writes = 0

        def write(self, fd: int, data: memoryview) -> int:
            path = os.readlink(f"/proc/self/fd/{fd}")
            if path.startswith(f"{d0}/") and path.endswith(suffix):
                self.writes += 1
                if self.writes == 2:
                    raise Terminated
            return os.write(fd, data)

    fake = StopOnSecondWrite(None, link_errno)
    monkeypatch.setattr(prism_bench.scenarios.data, "os", fake)
    monkeypatch.setattr(prism_bench.storage.posix, "os", fake)
    with pytest.raises(Terminated):
        run(
            tmp_path, "data.read", {**FOUR_FILES, "dataset_dir": "ds", "cache": "as-is"}
        )

    assert sorted(p.name for p in d0.iterdir()) == []


@pytest.mark.parametrize(
    ("fail_write", "kind", "message"),
    [
        pytest.param(
            True, "io_error", "write gave ENOSPC after 0 of 4096 bytes", id="ENOSPC"
        ),
        pytest.param(
            False,
            "verify_mismatch",
            "{f0} differs from its seeded payload (blake2b)",
            id="verify",
        ),
    ],
)
def test_read_keeps_a_file_renamed_over_an_exclusive_create(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_write: bool,
    kind: str,
    message: str,
) -> None:
    """A file renamed over an `O_EXCL` create between writes keeps its name,
    inode and bytes when the second write fails or verify reads the replacement."""
    f0 = tmp_path / "target" / "ds" / "d0" / "f0-s8192.bin"

    class ReplacingWrite(FullAfterExclusiveCreate):
        inode: int | None = None

        def write(self, fd: int, data: memoryview) -> int:
            if self._writes.get(fd) == 1:
                foreign = f0.with_name("foreign.bin")
                foreign.write_bytes(b"\xee" * 8192)
                self.inode = foreign.stat().st_ino
                os.rename(foreign, f0)
                if not fail_write:
                    del self._writes[fd]
            return super().write(fd, data)

    fake = ReplacingWrite(f0)
    monkeypatch.setattr(prism_bench.scenarios.data, "os", fake)
    monkeypatch.setattr(prism_bench.storage.posix, "os", fake)
    code, record = run(
        tmp_path, "data.read", {**FOUR_FILES, "dataset_dir": "ds", "cache": "as-is"}
    )

    assert (code, record["error"]) == (
        4,
        {"kind": kind, "message": message.format(f0=f0), "rank": 0, "capability": None},
    )
    assert sorted(p.name for p in f0.parent.iterdir()) == ["f0-s8192.bin"]
    assert (f0.stat().st_ino, f0.read_bytes()) == (fake.inode, b"\xee" * 8192)


def test_read_leaves_an_exclusive_create_when_fstat_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed `fstat` after an `O_EXCL` create reports the path and errno.
    The empty file stays, and a retry refuses it because no manifest counts it."""
    ds = tmp_path / "target" / "ds"
    f0 = ds / "d0" / "f0-s8192.bin"

    class FailingFstat(PlantingOs):
        exclusive_fd: int | None = None

        def open(self, path: str, flags: int, mode: int = 0o777) -> int:
            fd = os.open(path, flags, mode)
            if path == str(f0) and flags & os.O_EXCL:
                self.exclusive_fd = fd
            elif fd == self.exclusive_fd:
                self.exclusive_fd = None
            return fd

        def fstat(self, fd: int) -> os.stat_result:
            if fd == self.exclusive_fd:
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return os.fstat(fd)

    fake = FailingFstat(None, errno.EPERM)
    params = {**FOUR_FILES, "dataset_dir": "ds", "cache": "as-is"}
    with monkeypatch.context() as m:
        m.setattr(prism_bench.scenarios.data, "os", fake)
        m.setattr(prism_bench.storage.posix, "os", fake)
        code, record = run(tmp_path, "data.read", params)
    retry, retried = run(tmp_path, "data.read", params)

    assert (code, record["error"]) == (
        4,
        {
            "kind": "io_error",
            "message": f"fstat of {f0} raised EIO",
            "rank": 0,
            "capability": None,
        },
    )
    assert sorted(p.name for p in f0.parent.iterdir()) == ["f0-s8192.bin"]
    assert f0.stat().st_size == 0
    assert (retry, retried["error"]["message"]) == (2, unclaimed(f0, ds))


@pytest.mark.parametrize("operation", ["lstat", "unlink"])
def test_read_keeps_the_write_error_when_exclusive_create_cleanup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """When cleanup of an `O_EXCL` create fails, the write error keeps its kind,
    the cleanup error follows it, and the partly written file stays."""
    f0 = tmp_path / "target" / "ds" / "d0" / "f0-s8192.bin"
    fake = FullAfterExclusiveCreate(f0)
    cleanup = os.lstat if operation == "lstat" else os.unlink

    def fail_cleanup(path: str) -> os.stat_result | None:
        if path == str(f0) and 2 in fake._writes.values():
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return cleanup(path)

    monkeypatch.setattr(fake, operation, fail_cleanup)
    monkeypatch.setattr(prism_bench.scenarios.data, "os", fake)
    monkeypatch.setattr(prism_bench.storage.posix, "os", fake)
    code, record = run(
        tmp_path, "data.read", {**FOUR_FILES, "dataset_dir": "ds", "cache": "as-is"}
    )

    assert (code, record["error"]) == (
        4,
        {
            "kind": "io_error",
            "message": (
                "write gave ENOSPC after 0 of 4096 bytes; "
                f"[Errno 5] Input/output error: '{f0}'"
            ),
            "rank": 0,
            "capability": None,
        },
    )
    assert sorted(p.name for p in f0.parent.iterdir()) == ["f0-s8192.bin"]
    assert f0.stat().st_size == 4096


# A 1 us stonewall on a clock that each reading moves 1 ms ends a read phase after
# its first file.
FIRST_FILE = {"cache": "as-is", "duration_s": 0.000001}


def test_kept_read_verifies_each_file_its_manifest_adds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kept `data.read` whose stonewall stops it after its first file still
    counts the 4 files it wrote in its manifest, so verify reads each of them. With
    the last one damaged before verify, the run fails naming it, writes no manifest,
    and removes the 4 files it wrote, an unchanged retry writes them again, passes,
    and writes the manifest, and a plan job with both attempts fails its `verify`
    check."""
    params: dict[str, Any] = {**FOUR_FILES, **FIRST_FILE, "dataset_dir": "ds"}
    ds = tmp_path / "target" / "ds"
    damaged = ds / "d0" / "f3-s8192.bin"
    manifest = ds / "prism-dataset.json"
    verify = DataRead.verify

    def damage_then_verify(self: DataRead, ctx: Any, model: Any) -> None:
        flip_byte(damaged)
        verify(self, ctx, model)

    with monkeypatch.context() as m:
        m.setattr(DataRead, "verify", damage_then_verify)
        code, first = run(tmp_path, "data.read", params, TickingClock(0, 10**6))
    kept = manifest.exists()
    left = sorted(p.name for p in (ds / "d0").glob("*.bin"))
    retry, second = run(tmp_path, "data.read", params, TickingClock(0, 10**6))
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "kept",
            "intent": "keep a damaged dataset file that a clean retry follows",
            "targets": {"t": str(tmp_path / "target")},
            "jobs": [
                {
                    "name": "read",
                    "scenario": "data.read",
                    "target": "t",
                    "ranks": 1,
                    "params": params,
                }
            ],
        }
    )
    [planned] = expand(plan, require_paths=False)
    verdict = evaluate(
        plan,
        [
            RunRecord.model_validate({**r, "job_id": planned.spec.job_id})
            for r in (first, second)
        ],
    )

    assert (code, first["phases"][0]["ops"], first["error"], kept, left) == (
        4,
        1,
        {
            "kind": "verify_mismatch",
            "message": f"{damaged} differs from its seeded payload (blake2b)",
            "rank": 0,
            "capability": None,
        },
        False,
        [],
    )
    assert (retry, second["error"], json.loads(manifest.read_text())["files"]) == (
        0,
        None,
        {"8192": 4},
    )
    assert (verdict.verdict, [(r.metric, r.verdict) for r in verdict.results]) == (
        "fail",
        [("verify", "fail")],
    )


KEPT_READ_PAIR = {
    **FOUR_FILES,
    "files_per_rank": 2,
    "dataset_dir": "ds",
    "cache": "as-is",
}


def before_read_verify(
    monkeypatch: pytest.MonkeyPatch, damage: Callable[[], None]
) -> None:
    verify = DataRead.verify

    def damage_then_verify(
        self: DataRead, ctx: VerifyContext, params: DataReadParams
    ) -> None:
        damage()
        verify(self, ctx, params)

    monkeypatch.setattr(DataRead, "verify", damage_then_verify)


def patch_data_os(
    monkeypatch: pytest.MonkeyPatch, **calls: Callable[..., object]
) -> None:
    monkeypatch.setattr(
        prism_bench.scenarios.data, "os", SimpleNamespace(**(vars(os) | calls))
    )


def test_failed_kept_read_preserves_a_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After setup publishes file 0, another process renames its own file over it.
    The run fails verify on file 0. Teardown removes file 1, which the run
    published. It keeps the replacement because file 0 now names the other
    process's file."""
    f0 = tmp_path / "target" / "ds" / "d0" / "f0-s8192.bin"
    replacement = tmp_path / "replacement.bin"
    replacement.write_bytes(PLANTED)
    before_read_verify(monkeypatch, lambda: os.replace(replacement, f0))
    code, record = run(tmp_path, "data.read", KEPT_READ_PAIR)

    assert (code, record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"{f0} differs from its seeded payload (blake2b)",
            "rank": 0,
            "capability": None,
        },
    )
    assert sorted(p.name for p in f0.parent.iterdir()) == ["f0-s8192.bin"]
    assert f0.read_bytes() == PLANTED


@pytest.mark.parametrize(
    "link_errno",
    [pytest.param(None, id="link"), pytest.param(errno.EPERM, id="no-links")],
)
def test_failed_kept_read_removes_files_with_per_name_inodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_errno: int | None
) -> None:
    """When each name has its own inode number and file 1 fails verify, teardown
    removes both files that setup published."""
    f1 = tmp_path / "target" / "ds" / "d0" / "f1-s8192.bin"
    fake = NumberedNames(link_errno)
    monkeypatch.setattr(prism_bench.scenarios.data, "os", fake)
    monkeypatch.setattr(prism_bench.storage.posix, "os", fake)
    before_read_verify(monkeypatch, lambda: flip_byte(f1))
    code, record = run(tmp_path, "data.read", KEPT_READ_PAIR)

    assert (code, record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"{f1} differs from its seeded payload (blake2b)",
            "rank": 0,
            "capability": None,
        },
    )
    assert list(f1.parent.iterdir()) == []


def test_failed_kept_read_counts_a_missing_file_as_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Teardown succeeds when another process has already removed a published file."""
    d0 = tmp_path / "target" / "ds" / "d0"
    f1 = d0 / "f1-s8192.bin"
    teardown = DataRead.teardown

    def unlink_then_teardown(
        self: DataRead, ctx: RunContext, params: DataReadParams
    ) -> None:
        (d0 / "f0-s8192.bin").unlink()
        teardown(self, ctx, params)

    before_read_verify(monkeypatch, lambda: flip_byte(f1))
    monkeypatch.setattr(DataRead, "teardown", unlink_then_teardown)
    code, record = run(tmp_path, "data.read", KEPT_READ_PAIR)

    assert code == 4
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": f"{f1} differs from its seeded payload (blake2b)",
        "rank": 0,
        "capability": None,
    }
    assert record["teardown"] == "done"
    assert list(d0.iterdir()) == []


def test_failed_kept_read_removes_files_after_unlink_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Teardown removes file 1 even when the rank marker and file 0 fail to unlink.
    The record names the file that failed verify."""
    f1 = tmp_path / "target" / "ds" / "d0" / "f1-s8192.bin"

    def fail_unlink(path: str) -> None:
        if path.endswith((".rank0", "f0-s8192.bin")):
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        os.unlink(path)

    patch_data_os(monkeypatch, unlink=fail_unlink)
    before_read_verify(monkeypatch, lambda: flip_byte(f1))
    code, record = run(tmp_path, "data.read", KEPT_READ_PAIR)

    assert (code, record["teardown"]) == (4, "failed")
    error = record["error"]
    assert (error["kind"], error["rank"], error["capability"]) == (
        "verify_mismatch",
        0,
        None,
    )
    marker = f1.parent.parent / f".{record['run_id']}.rank0"
    f0 = f1.with_name("f0-s8192.bin")
    assert error["message"] == (
        f"{f1} differs from its seeded payload (blake2b); rank 0 also failed, "
        f"scenario_error: [Errno 5] Input/output error: '{marker}'; "
        f"also failed, scenario_error: [Errno 5] Input/output error: '{f0}'"
    )
    assert sorted(p.name for p in f1.parent.iterdir()) == ["f0-s8192.bin"]


def test_kept_read_preserves_a_file_when_lstat_fails_after_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An lstat error after setup publishes file 0 stops setup before file 1.
    Teardown keeps file 0 because setup could not record its device and inode."""
    f0 = tmp_path / "target" / "ds" / "d0" / "f0-s8192.bin"
    f0_lookups = 0

    def lstat(path: str) -> os.stat_result:
        nonlocal f0_lookups
        if path.endswith("f0-s8192.bin"):
            f0_lookups += 1
            if f0_lookups == 2:
                raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return os.lstat(path)

    patch_data_os(monkeypatch, lstat=lstat)
    code, record = run(tmp_path, "data.read", KEPT_READ_PAIR)

    assert code == 4
    assert record["error"] == {
        "kind": "scenario_error",
        "message": f"[Errno 5] Input/output error: '{f0}'",
        "rank": 0,
        "capability": None,
    }
    assert sorted(p.name for p in f0.parent.iterdir()) == ["f0-s8192.bin"]


def test_read_removes_its_run_named_root_when_lstat_fails_after_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setup fails when lstat cannot read the published file's device and inode
    numbers. Teardown unlinks the file by name and removes the run-named root."""
    f0_lookups = 0

    def lstat(path: str) -> os.stat_result:
        nonlocal f0_lookups
        if path.endswith("/d0/f0-s8192.bin"):
            f0_lookups += 1
            if f0_lookups == 2:
                raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return os.lstat(path)

    patch_data_os(monkeypatch, lstat=lstat)
    params = {**FOUR_FILES, "files_per_rank": 2, "cache": "as-is"}
    code, record = run(tmp_path, "data.read", params)

    f0 = dataset_root(tmp_path, record) / "d0" / "f0-s8192.bin"
    assert code == 4
    assert record["error"] == {
        "kind": "scenario_error",
        "message": f"[Errno 5] Input/output error: '{f0}'",
        "rank": 0,
        "capability": None,
    }
    assert record["teardown"] == "done"
    assert list((tmp_path / "target").iterdir()) == []


@pytest.mark.parametrize(
    ("operation", "message", "left"),
    [
        pytest.param("lstat", "'{f1}'", [], id="lstat"),
        pytest.param("link", "'{temp}' -> '{f1}'", ["d0"], id="link"),
        pytest.param(
            "unlink", "'{temp}'", ["d0", "d0/f1-s8192.bin.{run_id}.tmp"], id="unlink"
        ),
    ],
)
def test_kept_read_reports_setup_io_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    message: str,
    left: list[str],
) -> None:
    """An EIO from the existence check, the link, or the temp name's unlink fails
    setup with `scenario_error` naming its path. Teardown removes the files that
    setup published, and only a temp name whose unlink failed stays."""
    ds = tmp_path / "target" / "ds"
    f1 = ds / "d0" / "f1-s8192.bin"
    first_lookup = True

    def lstat(path: str) -> os.stat_result:
        nonlocal first_lookup
        if path == str(f1) and first_lookup:
            first_lookup = False
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return os.lstat(path)

    def link(src: str, dst: str) -> None:
        if dst == str(f1):
            raise OSError(errno.EIO, os.strerror(errno.EIO), src, None, dst)
        os.link(src, dst)

    def unlink(path: str) -> None:
        name = os.path.basename(path)
        if name.startswith("f1-s8192.bin.") and name.endswith(".tmp"):
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        os.unlink(path)

    calls: dict[str, Callable[..., object]] = {
        "lstat": lstat,
        "link": link,
        "unlink": unlink,
    }
    patch_data_os(monkeypatch, **{operation: calls[operation]})
    code, record = run(tmp_path, "data.read", KEPT_READ_PAIR)

    assert code == 4
    assert record["status"] == "failed"
    run_id = record["run_id"]
    temp = f"{f1}.{run_id}.tmp"
    assert record["error"] == {
        "kind": "scenario_error",
        "message": f"[Errno 5] Input/output error: {message.format(f1=f1, temp=temp)}",
        "rank": 0,
        "capability": None,
    }
    assert record["phases"] == []
    assert sorted(str(p.relative_to(ds)) for p in ds.rglob("*")) == [
        path.format(run_id=run_id) for path in left
    ]


def test_kept_read_reports_lstat_and_temp_unlink_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When lstat of the linked name and unlink of the temp name both fail, setup
    reports the errors in that order and leaves both names in place."""
    f0 = tmp_path / "target" / "ds" / "d0" / "f0-s8192.bin"
    f0_lookups = 0

    def lstat(path: str) -> os.stat_result:
        nonlocal f0_lookups
        if path == str(f0):
            f0_lookups += 1
            if f0_lookups == 2:
                raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return os.lstat(path)

    def unlink(path: str) -> None:
        name = os.path.basename(path)
        if name.startswith("f0-s8192.bin.") and name.endswith(".tmp"):
            raise OSError(errno.EACCES, os.strerror(errno.EACCES), path)
        os.unlink(path)

    patch_data_os(monkeypatch, lstat=lstat, unlink=unlink)
    code, record = run(tmp_path, "data.read", KEPT_READ_PAIR)

    assert code == 4
    temp = f"{f0}.{record['run_id']}.tmp"
    assert record["error"] == {
        "kind": "scenario_error",
        "message": (
            f"[Errno 5] Input/output error: '{f0}'; "
            f"[Errno 13] Permission denied: '{temp}'"
        ),
        "rank": 0,
        "capability": None,
    }
    assert sorted(p.name for p in f0.parent.iterdir()) == [
        "f0-s8192.bin",
        f"f0-s8192.bin.{record['run_id']}.tmp",
    ]


def test_short_read_fails_a_plan_after_a_clean_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A short read fails a plan's verify check even after a retry meets its
    throughput criterion."""
    params = {
        "file_size": "8KiB",
        "block_size": "4KiB",
        "files_per_rank": 1,
        "cache": "as-is",
        "duration_s": None,
    }
    setup = DataRead.setup

    def setup_then_cut(self: DataRead, ctx: RunContext, params: DataReadParams) -> None:
        setup(self, ctx, params)
        [(path, _)] = self._reads[8192]
        os.truncate(path, 4096)

    with monkeypatch.context() as m:
        m.setattr(DataRead, "setup", setup_then_cut)
        code, first = run(tmp_path, "data.read", params)

    assert (code, [(p["name"], p["ops"]) for p in first["phases"]]) == (
        4,
        [("read-8192", 0)],
    )
    assert first["error"] == {
        "kind": "verify_mismatch",
        "message": f"{dataset(tmp_path, first)}/f0-s8192.bin gave 4096 of 8192 bytes",
        "rank": 0,
        "capability": None,
    }

    retry, second = run(tmp_path, "data.read", params)
    assert (retry, second["error"]) == (0, None)

    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "short-read",
            "intent": "judge a short read followed by a clean retry",
            "targets": {"t": str(tmp_path / "target")},
            "jobs": [
                {
                    "name": "read",
                    "scenario": "data.read",
                    "target": "t",
                    "ranks": 1,
                    "params": params,
                }
            ],
            "criteria": [
                {
                    "job": "read",
                    "phase": "read-8192",
                    "metric": "throughput_bps",
                    "op": ">=",
                    "value": 1,
                    "unit": "B/s",
                    "aggregate": "median",
                }
            ],
        }
    )
    [planned] = expand(plan, require_paths=False)
    records = [
        RunRecord.model_validate({**r, "job_id": planned.spec.job_id})
        for r in (first, second)
    ]

    verdict = evaluate(plan, records)
    assert (verdict.verdict, [(r.metric, r.verdict) for r in verdict.results]) == (
        "fail",
        [("throughput_bps", "pass"), ("verify", "fail")],
    )
    verdict = evaluate(plan, records[1:])
    assert (verdict.verdict, [(r.metric, r.verdict) for r in verdict.results]) == (
        "pass",
        [("throughput_bps", "pass")],
    )


def test_kept_read_on_two_ranks_verifies_rank_1s_added_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On two ranks, a kept `data.read` whose stonewall stops each rank after its
    first file, file 4 on rank 0 and file 1 on rank 1, counts the 8 files the
    ranks wrote in its manifest, so each rank's verify reads the 4 files it wrote.
    With rank 1's last file, which no rank read in the phase, damaged before
    verify, the run fails under rank 1 naming it, and rank 0 writes no
    manifest."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    params: dict[str, Any] = {**FOUR_FILES, **FIRST_FILE, "dataset_dir": "ds"}
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    damaged = target / "ds" / "d1" / "f7-s8192.bin"
    verify = DataRead.verify

    def damage_then_verify(self: DataRead, ctx: Any, model: Any) -> None:
        if ctx.rank.rank == 1:
            flip_byte(damaged)
        verify(self, ctx, model)

    monkeypatch.setattr(DataRead, "verify", damage_then_verify)

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": "2", "PRISM_RDZV": rdzv}
        clock = TickingClock(0, 10**6)
        return run_job(
            "data.read",
            str(target),
            params,
            out,
            environ=environ,
            clock=clock,
            sleep=clock.advance,
        )

    codes = run_thread_ranks(2, rank_main)

    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert (codes, record["phases"][0]["ops"], record["error"]) == (
        {0: 4, 1: 4},
        2,
        {
            "kind": "verify_mismatch",
            "message": f"{damaged} differs from its seeded payload (blake2b)",
            "rank": 1,
            "capability": None,
        },
    )
    assert sorted(p.name for p in (target / "ds").iterdir()) == ["d0", "d1"]


def test_kept_read_refuses_an_uncounted_file_of_the_right_size(tmp_path: Path) -> None:
    """A kept dataset whose manifest counts 2 files also holds file 3 at the right
    size with file 0's valid payload. The manifest does not count it, so setup fails
    naming it before it writes any file, and the manifest still counts 2 files."""
    ds = write_kept(tmp_path, files_per_rank=2, dir_files=2)
    copied = ds / "d1" / "f3-s8192.bin"
    copied.parent.mkdir()
    copied.write_bytes((ds / "d0" / "f0-s8192.bin").read_bytes())
    params = {**FOUR_FILES, **FIRST_FILE, "dir_files": 2, "dataset_dir": "ds"}
    original = (ds / "d0" / "f0-s8192.bin").read_bytes()
    code, record = run(tmp_path, "data.read", params, TickingClock(0, 10**6))

    assert (code, record["phases"], record["error"]) == (
        2,
        [],
        {
            "kind": "context_conflict",
            "message": unclaimed(copied, ds),
            "rank": 0,
            "capability": None,
        },
    )
    assert copied.read_bytes() == original
    assert sorted(p.name for p in (ds / "d1").iterdir()) == ["f3-s8192.bin"]
    assert json.loads((ds / "prism-dataset.json").read_text())["files"] == {"8192": 2}


def test_kept_read_of_a_short_file_fails(tmp_path: Path) -> None:
    """A short file counted in the manifest stays short and fails as wrong data."""
    params = {
        "dataset_dir": "ds",
        "file_size": "8KiB",
        "block_size": "4KiB",
        "files_per_rank": 1,
        "cache": "as-is",
    }
    ds = tmp_path / "target" / "ds"
    code, record = run(tmp_path, "data.read", params)
    assert (code, record["status"], record["error"]) == (0, "ok", None)
    assert json.loads((ds / "prism-dataset.json").read_text())["files"] == {"8192": 1}

    path = ds / "d0" / "f0-s8192.bin"
    os.truncate(path, 4096)
    code, record = run(tmp_path, "data.read", params)

    assert code == 4
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": f"{path} gave 4096 of 8192 bytes",
        "rank": 0,
        "capability": None,
    }
    assert path.stat().st_size == 4096


def test_failed_manifest_replace_leaves_verified_files_unclaimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When rank 0 cannot publish the manifest, teardown keeps both verified files.
    An unchanged retry refuses the first file because no manifest counts it."""
    ds = tmp_path / "target" / "ds"
    manifest = ds / "prism-dataset.json"

    def fail_manifest_replace(src: str, dst: str) -> None:
        if dst.endswith("prism-dataset.json"):
            raise OSError(errno.EIO, os.strerror(errno.EIO), src, None, dst)
        os.replace(src, dst)

    with monkeypatch.context() as m:
        patch_data_os(m, replace=fail_manifest_replace)
        code, record = run(tmp_path, "data.read", KEPT_READ_PAIR)

    tmp = f"{manifest}.{record['run_id']}.tmp"
    assert code == 4
    assert record["error"] == {
        "kind": "scenario_error",
        "message": f"[Errno 5] Input/output error: '{tmp}' -> '{manifest}'",
        "rank": 0,
        "capability": None,
    }
    assert sorted(p.name for p in (ds / "d0").iterdir()) == [
        "f0-s8192.bin",
        "f1-s8192.bin",
    ]
    assert not manifest.exists()

    retry, retried = run(tmp_path, "data.read", KEPT_READ_PAIR)
    assert retry == 2
    assert retried["error"] == {
        "kind": "context_conflict",
        "message": unclaimed(ds / "d0" / "f0-s8192.bin", ds),
        "rank": 0,
        "capability": None,
    }


def test_unreadable_manifest_fails_setup(tmp_path: Path) -> None:
    ds = write_kept(tmp_path)
    (ds / "prism-dataset.json").write_text('{"seed": 0}')
    code, record = run(tmp_path, "data.read", {**FOUR_FILES, "dataset_dir": "ds"})

    assert (code, record["error"]["kind"]) == (2, "context_conflict")
    assert record["error"]["message"].startswith(
        f"{ds}/prism-dataset.json is not a dataset manifest: 5 validation errors"
    )


def test_write_drops_the_manifest_while_it_rewrites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = write_kept(tmp_path)
    monkeypatch.setattr(prism_bench.storage.posix, "os", FailingSecondWrite())
    code, record = run(tmp_path, "data.write", {**FOUR_FILES, "dataset_dir": "ds"})

    assert (code, record["error"]["kind"]) == (4, "io_error")
    assert not (ds / "prism-dataset.json").exists()


def test_write_again_restores_the_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A matching data.write over a kept dataset writes the manifest it removed,
    keeping the larger count, so a read with another seed still fails before it
    opens a dataset file."""
    ds = write_kept(tmp_path, files_per_rank=6)
    write_kept(tmp_path, dir_files=6)
    log = log_os(monkeypatch)
    params = {**FOUR_FILES, "dataset_dir": "ds", "dir_files": 6, "seed": 1}
    code, record = run(tmp_path, "data.read", params)

    assert json.loads((ds / "prism-dataset.json").read_text())["files"] == {"8192": 6}
    assert (code, record["error"]["kind"]) == (2, "context_conflict")
    assert [path for _, path in log.calls if path.startswith(str(ds))] == []


class SizeAtWrite:
    """An `os` that logs the path, inode, and size of the file each `write` goes
    to, as they are before that write."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, int, int]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def write(self, fd: int, data: memoryview) -> int:
        st = os.fstat(fd)
        self.seen.append((os.readlink(f"/proc/self/fd/{fd}"), st.st_ino, st.st_size))
        return os.write(fd, data)


@pytest.mark.parametrize(
    ("laid_out", "params", "sizes"),
    [
        pytest.param(True, {"truncate": False}, [8192, 8192] * 4, id="rewrite"),
        pytest.param(True, {}, [0, 4096] * 4, id="default-truncates"),
        pytest.param(False, {"truncate": False}, [0, 4096] * 4, id="rewrite-creates"),
    ],
)
def test_truncate_false_rewrites_files_in_place(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    laid_out: bool,
    params: dict[str, Any],
    sizes: list[int],
) -> None:
    """With `truncate=false`, each write of a laid-out dataset meets its file at its
    full 8192 bytes, as fio's write meets a file its layout made. By default, each
    open cuts the file to 0 bytes, and a file that does not exist is created either
    way. Each file keeps its inode, and the phase moves 4 x 8192 bytes."""
    d0 = tmp_path / "target" / "ds" / "d0"
    names = [d0 / f"f{i}-s8192.bin" for i in range(4)]
    if laid_out:
        write_kept(tmp_path)
    before = [p.stat().st_ino for p in names if p.exists()]
    log = SizeAtWrite()
    monkeypatch.setattr(prism_bench.storage.posix, "os", log)
    code, record = run(
        tmp_path, "data.write", {**FOUR_FILES, "dataset_dir": "ds", **params}
    )

    inodes = [p.stat().st_ino for p in names]
    assert (code, record["phases"][0]["bytes"]) == (0, 32768)
    seen = [
        (ino, size)
        for path, ino, size in log.seen
        if path.startswith(str(d0.resolve()))
    ]
    writes = [ino for ino in inodes for _ in range(2)]
    assert seen == list(zip(writes, sizes, strict=True))
    assert before == (inodes if laid_out else [])
    assert [p.stat().st_size for p in names] == [8192] * 4


@pytest.mark.parametrize(
    ("params", "outcome"),
    [
        pytest.param({"truncate": False}, (4, "verify_mismatch", 12288), id="rewrite"),
        pytest.param({}, (0, None, 8192), id="default-truncates"),
    ],
)
def test_rewrite_keeps_the_tail_of_a_longer_file(
    tmp_path: Path, params: dict[str, Any], outcome: tuple[int, str | None, int]
) -> None:
    """A kept file of 12288 bytes rewritten at 8192 keeps its last 4096 bytes under
    `truncate=false`, and verify fails with exit 4. By default the open cuts it."""
    longer = write_kept(tmp_path) / "d0" / "f1-s8192.bin"
    with longer.open("ab") as f:
        f.write(b"x" * 4096)
    code, record = run(
        tmp_path, "data.write", {**FOUR_FILES, "dataset_dir": "ds", **params}
    )
    kind = (record.get("error") or {}).get("kind")
    assert (code, kind, longer.stat().st_size) == outcome


def test_stonewall_write_keeps_the_seed_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2 ranks write all their files before a 300 s stonewall, the default, so
    rank 0 writes the manifest, and a read of the dataset with another seed exits 2
    with context_conflict before it opens a dataset file."""
    params = {**FOUR_FILES, "dataset_dir": "ds", "duration_s": 300.0}
    codes, record = run_world(tmp_path, "data.write", params, 2, monkeypatch)
    ds = tmp_path / "target" / "ds"
    [phase] = record["phases"]

    assert codes == {0: 0, 1: 0}
    assert (phase["stonewall_ns"], phase["exhausted_ranks"]) == (300_000_000_000, 2)
    assert json.loads((ds / "prism-dataset.json").read_text())["files"] == {"8192": 8}
    log = log_os(monkeypatch)
    read = {**FOUR_FILES, "dataset_dir": "ds", "seed": 1, "duration_s": 300.0}
    code, record = run(tmp_path, "data.read", read)

    assert (code, record["error"]["kind"]) == (2, "context_conflict")
    assert [path for _, path in log.calls if path.startswith(str(ds))] == []


def test_rank_short_of_its_files_leaves_no_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1 writes all its 8 KiB files but only three of its four 16 KiB files,
    as when the stonewall stops a slow rank in one phase, so rank 0 writes no
    manifest that would count rank 1's missing file."""
    run_phase = DataWrite.run_phase

    def rank_1_stops(self: Any, phase: PhaseSpec, ctx: RunContext, *args: Any) -> None:
        if ctx.rank.rank == 1 and phase.name == "write-16384":
            phase = replace(phase, iterations=3)
        run_phase(self, phase, ctx, *args)

    monkeypatch.setattr(DataWrite, "run_phase", rank_1_stops)
    params = {**FOUR_FILES, "file_size": "8KiB,16KiB", "dataset_dir": "ds"}
    codes, _ = run_world(
        tmp_path, "data.write", {**params, "duration_s": 300.0}, 2, monkeypatch
    )
    ds = tmp_path / "target" / "ds"

    assert codes == {0: 0, 1: 0}
    assert sorted(os.listdir(ds)) == ["d0", "d1"]
    assert sorted(bin_mtimes(ds)) == sorted(
        [f"d{i // 4}/f{i}-s8192.bin" for i in range(8)]
        + [f"d{i // 4}/f{i}-s16384.bin" for i in range(7)]
    )


WRITE_AND_READ = [
    pytest.param("data.write", {}, id="write"),
    pytest.param("data.read", {"cache": "as-is", "assign": "peer"}, id="read"),
]


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({}, id="global"),
        pytest.param({"hot": True, "layout": "shared", "list": True}, id="hot-list"),
    ],
)
def test_global_read_needs_one_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, Any]
) -> None:
    """Under a per-rank target, `global` reads files that only another rank's root
    holds, and so does `hot` on rank 1, whose root stays empty, after a `list` phase
    whose walk finds no entry. The run fails with exit 4 naming a missing file."""
    for r in range(2):
        (tmp_path / f"n{r}").mkdir()
    params = {**FOUR_FILES, "cache": "as-is", **params}
    codes, record = run_world(
        tmp_path, "data.read", params, 2, monkeypatch, f"{tmp_path}/n${{PRISM_RANK}}"
    )

    assert codes == {0: 4, 1: 4}
    assert record["error"]["kind"] == "scenario_error"
    assert record["error"]["message"].startswith("[Errno 2] No such file or directory")


@pytest.mark.parametrize(("scenario", "params"), WRITE_AND_READ)
def test_failed_verify_on_another_rank_writes_no_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
) -> None:
    """Rank 0 passes its own verify, but rank 1 fails its, so no manifest counts any
    rank's files. A `data.read` then removes the files that its setup wrote, while a
    `data.write` keeps the files that its ops wrote."""
    cls = DataWrite if scenario == "data.write" else DataRead
    run_phase = cls.run_phase

    def run_then_flip(self: Any, *args: Any) -> None:
        run_phase(self, *args)
        ctx = next(a for a in args if isinstance(a, RunContext))
        if ctx.rank.rank == 1:
            flip_byte(ctx.target / "ds/d1/f5-s8192.bin")

    monkeypatch.setattr(cls, "run_phase", run_then_flip)
    run_params = {**FOUR_FILES, "dataset_dir": "ds", **params}
    codes, record = run_world(tmp_path, scenario, run_params, 2, monkeypatch)

    assert codes == {0: 4, 1: 4}
    assert (record["error"]["kind"], record["error"]["rank"]) == ("verify_mismatch", 1)
    written = [f"d{i // 4}/f{i}-s8192.bin" for i in range(8)]
    assert sorted(bin_mtimes(tmp_path / "target" / "ds")) == (
        written if scenario == "data.write" else []
    )
    assert not (tmp_path / "target" / "ds" / "prism-dataset.json").exists()


@pytest.mark.parametrize(("scenario", "params"), WRITE_AND_READ)
def test_ranks_on_one_root_write_the_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
) -> None:
    run_params = {**FOUR_FILES, "dataset_dir": "ds", **params}
    codes, _ = run_world(tmp_path, scenario, run_params, 2, monkeypatch)
    ds = tmp_path / "target" / "ds"

    assert codes == {0: 0, 1: 0}
    assert sorted(os.listdir(ds)) == ["d0", "d1", "prism-dataset.json"]
    assert json.loads((ds / "prism-dataset.json").read_text())["files"] == {"8192": 8}


@pytest.mark.parametrize(("scenario", "params"), WRITE_AND_READ)
def test_ranks_with_own_roots_write_no_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
) -> None:
    """Under a per-rank target, rank 1's files sit in its own root, so rank 0's
    root gets no manifest that counts them, and a later 1-rank read of 8 files
    there fails setup on the files that no manifest counts, and keeps them."""
    for r in range(2):
        (tmp_path / f"n{r}").mkdir()
    run_params = {**FOUR_FILES, "dataset_dir": "ds", **params}
    codes, _ = run_world(
        tmp_path, scenario, run_params, 2, monkeypatch, f"{tmp_path}/n${{PRISM_RANK}}"
    )

    assert codes == {0: 0, 1: 0}
    assert [sorted(os.listdir(tmp_path / f"n{r}/ds")) for r in range(2)] == [
        ["d0"],
        ["d1"],
    ]
    more = {**run_params, "files_per_rank": 8, "dir_files": 4, "cache": "as-is"}
    ds = tmp_path / "n0/ds"
    before = bin_mtimes(ds)
    codes, record = run_world(
        tmp_path, "data.read", more, 1, monkeypatch, f"{tmp_path}/n0"
    )

    assert codes == {0: 2}
    assert record["error"]["message"] == unclaimed(ds / "d0/f0-s8192.bin", ds)
    assert bin_mtimes(ds) == before


def test_cut_short_write_on_own_root_leaves_no_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1 rewrites files in a root whose manifest counts 8 files and fails
    after part of file 5, so the manifest goes and a 1-rank read there fails setup
    on the files that no manifest counts instead of reading file 5 short."""
    for r in range(2):
        (tmp_path / f"n{r}").mkdir()
    params = {**FOUR_FILES, "dataset_dir": "ds", "dir_files": 4}
    eight = {**params, "files_per_rank": 8}
    n1 = f"{tmp_path}/n1"
    assert run_world(tmp_path, "data.write", eight, 1, monkeypatch, n1)[0] == {0: 0}
    write_blocks = prism_bench.scenarios.data._write_blocks

    def fail_in_file_5(fd: int, pool: Any, index: int, size: int) -> int:
        if index == 5:
            os.write(fd, b"x" * 100)
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return write_blocks(fd, pool, index, size)

    with monkeypatch.context() as m:
        m.setattr(prism_bench.scenarios.data, "_write_blocks", fail_in_file_5)
        codes, _ = run_world(
            tmp_path,
            "data.write",
            params,
            2,
            monkeypatch,
            f"{tmp_path}/n${{PRISM_RANK}}",
        )
    f5 = tmp_path / "n1/ds/d1/f5-s8192.bin"

    assert codes == {0: 4, 1: 4}
    assert f5.stat().st_size == 100
    assert sorted(os.listdir(tmp_path / "n1/ds")) == ["d0", "d1"]
    read = {**eight, "cache": "as-is"}
    assert run_world(tmp_path, "data.read", read, 1, monkeypatch, n1)[0] == {0: 2}
    assert f5.stat().st_size == 100


def test_rank_that_sets_up_last_keeps_the_larger_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1 moves the manifest of 16 files aside before rank 0 reads it, and the
    manifest rank 0 writes still counts 16."""
    params = {**FOUR_FILES, "dataset_dir": "ds", "dir_files": 4}
    sixteen = {**params, "files_per_rank": 16}
    assert run_world(tmp_path, "data.write", sixteen, 1, monkeypatch)[0] == {0: 0}
    ds = tmp_path / "target" / "ds"
    setup = DataWrite.setup

    def rank_0_last(self: Any, ctx: RunContext, run_params: Any) -> None:
        deadline = time.monotonic() + HANG_S
        while ctx.rank.rank == 0 and (ds / "prism-dataset.json").exists():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        setup(self, ctx, run_params)

    monkeypatch.setattr(DataWrite, "setup", rank_0_last)
    codes, _ = run_world(tmp_path, "data.write", params, 2, monkeypatch)

    assert codes == {0: 0, 1: 0}
    assert sorted(os.listdir(ds)) == ["d0", "d1", "d2", "d3", "prism-dataset.json"]
    assert json.loads((ds / "prism-dataset.json").read_text())["files"] == {"8192": 16}


@pytest.mark.parametrize(
    ("durability", "cache", "keep", "counted", "syncs"),
    [
        ("fsync", "as-is", True, False, 1),
        ("fsync", "as-is", False, False, 1),
        ("close", "as-is", True, False, 0),
        ("none", "as-is", True, False, 0),
        ("close", "cold", True, False, 1),
        ("none", "cold", True, False, 1),
        ("fsync", "as-is", True, True, 0),
    ],
)
def test_read_setup_syncs_once_for_fsync_or_cold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    durability: str,
    cache: str,
    keep: bool,
    counted: bool,
    syncs: int,
) -> None:
    """A rank that wrote files syncs them once under `fsync` or `cold`, and a read of
    a kept dataset whose manifest counts every file writes none and syncs
    nothing."""
    params = {**FOUR_FILES, "durability": durability, "keep": keep, "cache": cache}
    if counted:
        write_kept(tmp_path)
        params["dataset_dir"] = "ds"
    synced: list[list[str]] = []

    def sync(paths: list[str], cursor: object, keep: object) -> None:
        synced.append(paths)

    monkeypatch.setattr(prism_bench.scenarios.data, "sync_filesystems", sync)
    log = log_os(monkeypatch)
    code, record = run(tmp_path, "data.read", params)

    files = [str(dataset(tmp_path, record) / f"f{i}-s8192.bin") for i in range(4)]
    assert (code, log.fsyncs) == (0, 0)
    assert synced == [files] * syncs


def test_read_setup_leaves_no_part_of_a_failed_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While setup writes a file, only a temp name exists, so a reader of the
    file's name never sees part of it, and the temp file goes when a write fails."""
    d0 = tmp_path / "target" / "ds" / "d0"
    seen: list[str] = []

    class SeeingSecondWrite(FailingSecondWrite):
        def write(self, fd: int, data: memoryview) -> int:
            if self.writes == 1:
                seen.extend(p.name for p in d0.iterdir())
            return super().write(fd, data)

    monkeypatch.setattr(prism_bench.storage.posix, "os", SeeingSecondWrite())
    params = {**FOUR_FILES, "dataset_dir": "ds", "cache": "as-is"}
    code, record = run(tmp_path, "data.read", params)

    assert (code, record["error"]["kind"]) == (4, "io_error")
    assert seen == [f"f0-s8192.bin.{record['run_id']}.tmp"]
    assert list(d0.iterdir()) == []


@pytest.mark.parametrize(
    ("params", "ops", "moved", "reads"),
    [
        pytest.param(
            {"file_size": "4KiB", "files_per_rank": 2},
            2,
            8192,
            [4096, 4096],
            id="under-one-block",
        ),
        pytest.param(
            {"file_size": "6KiB", "block_size": "4KiB", "files_per_rank": 1},
            1,
            6144,
            [4096, 2048],
            id="block-and-a-half",
        ),
    ],
)
def test_read_ends_at_a_short_read(
    params: dict[str, Any],
    ops: int,
    moved: int,
    reads: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`read_full` returns short only at end of file, so an op reads nothing after a
    short read. A 4 KiB file takes one call with the default 1 MiB buffer, and a
    6 KiB file read 4 KiB at a time takes two."""
    returns: list[int] = []
    run_phase = DataRead.run_phase

    def counted(fd: int, view: memoryview) -> int:
        returns.append(read_full(fd, view))
        return returns[-1]

    def run_phase_counting_reads(self: DataRead, *args: Any) -> None:
        with monkeypatch.context() as m:
            m.setattr(prism_bench.scenarios.data, "read_full", counted)
            run_phase(self, *args)

    monkeypatch.setattr(DataRead, "run_phase", run_phase_counting_reads)
    code, record = run(tmp_path, "data.read", {**params, "cache": "as-is"})

    assert (code, record["status"]) == (0, "ok")
    [phase] = record["phases"]
    assert (phase["ops"], phase["bytes"], returns) == (ops, moved, reads)


@pytest.mark.parametrize(
    ("call", "returns", "moved"),
    [
        pytest.param(2, 0, 4096, id="ends-early"),
        pytest.param(3, 4096, 12288, id="runs-long"),
    ],
)
def test_read_of_another_size_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: int, returns: int, moved: int
) -> None:
    """A timed read of another size is wrong data, its op does not count, and its
    phase still completes."""
    calls = 0

    def read(fd: int, view: memoryview) -> int:
        nonlocal calls
        calls += 1
        return returns if calls == call else read_full(fd, view)

    monkeypatch.setattr(prism_bench.scenarios.data, "read_full", read)
    params = {"file_size": "8KiB", "block_size": "4KiB", "files_per_rank": 1}
    code, record = run(tmp_path, "data.read", {**params, "cache": "as-is"})

    assert (
        code,
        record["status"],
        [(p["name"], p["ops"]) for p in record["phases"]],
    ) == (4, "failed", [("read-8192", 0)])
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"{dataset(tmp_path, record)}/f0-s8192.bin gave {moved} of 8192 bytes"
        ),
        "rank": 0,
        "capability": None,
    }


def test_read_of_another_size_ends_its_ranks_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rank reads no more files of that size after a read of another length, so
    its second file is never read and the 16 KiB phase still runs."""
    run_phase = DataRead.run_phase

    def cut_then_read(
        self: DataRead,
        phase: PhaseSpec,
        ctx: RunContext,
        params: DataReadParams,
        rec: Recorder,
    ) -> None:
        if phase.name == "read-8192":
            os.truncate(self._reads[8192][0][0], 4096)
        run_phase(self, phase, ctx, params, rec)

    monkeypatch.setattr(DataRead, "run_phase", cut_then_read)
    params = {
        "file_size": ["8KiB", "16KiB"],
        "block_size": "4KiB",
        "files_per_rank": 2,
        "cache": "as-is",
    }
    code, record = run(tmp_path, "data.read", params)

    assert (code, [(p["name"], p["ops"]) for p in record["phases"]]) == (
        4,
        [("read-8192", 0), ("read-16384", 2)],
    )
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": f"{dataset(tmp_path, record)}/f0-s8192.bin gave 4096 of 8192 bytes",
        "rank": 0,
        "capability": None,
    }


def test_read_of_another_size_on_two_ranks_names_each_rank_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each rank's read of another length is named once as `verify_mismatch`, with
    no `io_error` note."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    params = {
        "file_size": "8KiB",
        "block_size": "4KiB",
        "files_per_rank": 1,
        "duration_s": None,
        "cache": "as-is",
    }
    run_phase = DataRead.run_phase

    def cut_then_read(
        self: DataRead,
        phase: PhaseSpec,
        ctx: RunContext,
        params: DataReadParams,
        rec: Recorder,
    ) -> None:
        if phase.name == "read-8192":
            os.truncate(self._reads[8192][0][0], 4096)
        run_phase(self, phase, ctx, params, rec)

    monkeypatch.setattr(DataRead, "run_phase", cut_then_read)

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": "2", "PRISM_RDZV": rdzv}
        return run_job("data.read", str(target), params, out, environ=environ)

    codes = run_thread_ranks(2, rank_main)

    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    root = dataset_root(tmp_path, record)
    assert codes == {0: 4, 1: 4}
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"{root}/d0/f0-s8192.bin gave 4096 of 8192 bytes; rank 1 also failed, "
            f"verify_mismatch: {root}/d1/f1-s8192.bin gave 4096 of 8192 bytes"
        ),
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize(
    ("params", "size", "index", "plan"),
    [
        pytest.param(
            {"read_fraction": 0.25, "access": "random", "block_size": 4096},
            65536,
            0,
            [(53248, 4096), (36864, 4096), (45056, 4096), (12288, 4096)],
            id="random-quarter",
        ),
        pytest.param(
            {"read_fraction": 0.25, "access": "random", "block_size": 4096},
            65536,
            1,
            [(4096, 4096), (36864, 4096), (32768, 4096), (20480, 4096)],
            id="random-quarter-next-file",
        ),
        pytest.param(
            {"read_fraction": 0.5, "block_size": 2500},
            10000,
            0,
            [(0, 2500), (2500, 2500)],
            id="sequential-half",
        ),
        pytest.param(
            {"read_fraction": 0.5, "access": "random", "block_size": 4096},
            10000,
            0,
            [(4096, 4096), (8192, 1808)],
            id="random-half-short-tail",
        ),
        pytest.param(
            {"read_fraction": 0.064, "range_bytes": 4096},
            65536,
            0,
            [(0, 4096), (4096, 4096)],
            id="rounds-up",
        ),
        pytest.param(
            {"read_fraction": 0.07, "range_bytes": 1},
            100,
            0,
            [(i, 1) for i in range(7)],
            id="exact-decimal",
        ),
        pytest.param(
            {"read_fraction": 0.001, "range_bytes": 4096},
            8192,
            0,
            [(0, 4096)],
            id="at-least-one",
        ),
    ],
)
def test_range_plan_known_answer(
    params: dict[str, Any], size: int, index: int, plan: list[tuple[int, int]]
) -> None:
    assert _range_plan(DataReadParams.model_validate(params), size, index) == plan


@pytest.mark.parametrize(
    ("access", "order"), [("random", "random"), ("sequential", "offset")]
)
def test_sparse_read_counts_the_ranges_bytes(
    tmp_path: Path, access: str, order: str
) -> None:
    """Each 4 KiB range takes four reads of the 1 KiB block."""
    params = {"file_size": "64KiB", "files_per_rank": 2, "block_size": "1KiB"}
    params |= {"read_fraction": 0.25, "access": access, "range_bytes": "4KiB"}
    code, record = run(tmp_path, "data.read", {**params, "cache": "as-is"})

    [phase] = record["phases"]
    assert (code, phase["name"], phase["ops"], phase["bytes"]) == (
        0,
        "read-65536",
        2,
        32768,
    )
    assert record["workload"]["phase_op_unit"]["read-65536"] == (
        f"one read of 0.25 of one file's 4096-byte ranges, in {order} order"
    )


def test_whole_file_reads_share_cells_with_older_records() -> None:
    whole: dict[str, Any] = {"file_size": [4096]}
    docs = [
        whole,
        whole | {"read_fraction": 1.0, "access": "sequential"},
        whole | {"read_fraction": 0.5},
    ]
    records = [
        make_record(
            make_phase([(1, 10**9, 4096, 1)], name="read-4096"),
            scenario="data.read",
            params=params,
            started_at=T0 + timedelta(minutes=minute),
        ).model_copy(update={"scenario_version": 5})
        for minute, params in enumerate(docs)
    ]
    cells = [r.cell for r in build_summary(records).runs]
    assert cells[0] == cells[1] != cells[2]


def test_sparse_read_past_the_end_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """File 0's ranges are slots 13, 9, 11, and 3 of 16, so cut to 32 KiB it gives
    only slot 3's 4 KiB, which the run records as wrong data."""
    run_phase = DataRead.run_phase

    def cut_then_run(self: DataRead, *args: Any) -> None:
        [path] = [p for p, i in self._reads[65536] if i == 0]
        os.truncate(path, 32768)
        run_phase(self, *args)

    monkeypatch.setattr(DataRead, "run_phase", cut_then_run)
    params = {"file_size": "64KiB", "files_per_rank": 2, "block_size": "4KiB"}
    params |= {"read_fraction": 0.25, "access": "random", "cache": "as-is"}
    code, record = run(tmp_path, "data.read", params)

    assert code == 4
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"{dataset(tmp_path, record)}/f0-s65536.bin"
            " gave 4096 of 16384 bytes in 4 ranges"
        ),
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize("via_link", [False, True], ids=["dir", "symlink"])
def test_read_rejects_dataset_on_another_mount(tmp_path: Path, via_link: bool) -> None:
    shm = Path("/dev/shm")
    if not shm.is_dir() or shm.stat().st_dev == tmp_path.stat().st_dev:
        pytest.skip("needs /dev/shm on another mount than the test's tmp dir")
    with tempfile.TemporaryDirectory(dir=shm) as real:
        dataset_dir = real
        if via_link:
            dataset_dir = str(tmp_path / "link")
            os.symlink(real, dataset_dir)
        params = {"file_size": "4KiB", "files_per_rank": 1, "cache": "warm"}
        code, record = run(
            tmp_path, "data.read", {**params, "dataset_dir": dataset_dir}
        )
        files = list(Path(real).rglob("*.bin"))

    assert (code, record["status"], files) == (2, "failed", [])
    error = record["error"]
    assert error["kind"] == "context_conflict"
    assert error["message"].startswith(
        f"dataset_dir {dataset_dir} is on mount /dev/shm (tmpfs), not on the --target "
        "mount "
    )
    assert error["message"].endswith(f" ({record['target']['fs_type']})")


@pytest.mark.parametrize("scenario", ["data.write", "data.read"])
@pytest.mark.parametrize(
    "dataset_dir",
    ["link", "link/sub", "dangling/sub", "mnt/ds"],
    ids=["symlink", "below-symlink", "dangling-symlink", "mount-below-target"],
)
def test_dataset_on_another_mount_makes_nothing_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str, dataset_dir: str
) -> None:
    """A relative `dataset_dir` that resolves to another mount fails setup with
    `context_conflict` before the dataset root, or anything in it, is made there."""
    target, elsewhere = tmp_path / "target", tmp_path / "elsewhere"
    (target / "mnt").mkdir(parents=True)
    elsewhere.mkdir()
    (target / "link").symlink_to(elsewhere, target_is_directory=True)
    (target / "dangling").symlink_to(elsewhere / "gone")
    mount = other_mount(monkeypatch, elsewhere)
    if dataset_dir == "mnt/ds":
        mount = other_mount(monkeypatch, target / "mnt")
    params = {"file_size": "4KiB", "files_per_rank": 1, "dataset_dir": dataset_dir}

    code, record = run(tmp_path, scenario, params)

    made = [*elsewhere.rglob("*"), *(target / "mnt").rglob("*")]
    own = mount_entry(Path("/proc/self/mountinfo").read_text(), str(target))
    assert (code, record["status"], record["phases"], made) == (2, "failed", [], [])
    assert record["error"]["kind"] == "context_conflict"
    assert record["error"]["message"] == (
        f"dataset_dir {target / dataset_dir} is on mount {mount} (tmpfs), not on "
        f"the --target mount {own.mount_point} ({own.fs_type})"
    )


def test_read_rejects_dataset_on_another_mount_of_the_same_type() -> None:
    # Two tmpfs mounts: the check compares mounts, not filesystem types.
    shm, run_dir = Path("/dev/shm"), Path(f"/run/user/{os.getuid()}")
    mountinfo = Path("/proc/self/mountinfo").read_text()
    if (
        not (shm.is_dir() and run_dir.is_dir())
        or shm.stat().st_dev == run_dir.stat().st_dev
    ):
        pytest.skip("needs /dev/shm and /run/user/<uid> on two mounts")
    if {mount_entry(mountinfo, str(p)).fs_type for p in (shm, run_dir)} != {"tmpfs"}:
        pytest.skip("needs /dev/shm and /run/user/<uid> both on tmpfs")
    with (
        tempfile.TemporaryDirectory(dir=run_dir) as base,
        tempfile.TemporaryDirectory(dir=shm) as dataset_dir,
    ):
        params = {"file_size": "4KiB", "files_per_rank": 1, "cache": "warm"}
        code, record = run(
            Path(base), "data.read", {**params, "dataset_dir": dataset_dir}
        )

    assert (code, record["error"]["kind"]) == (2, "context_conflict")
    assert record["error"]["message"] == (
        f"dataset_dir {dataset_dir} is on mount /dev/shm (tmpfs), not on the --target "
        f"mount {run_dir} (tmpfs)"
    )


class UnlinkLog:
    """An `os` that logs each unlink it is asked for by thread name and file name,
    except of the temp files that setup links into place, and fails any directory
    listing."""

    def __init__(self) -> None:
        self.unlinks: dict[str, list[str]] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def unlink(self, path: str) -> None:
        if not path.endswith(".tmp"):
            name = threading.current_thread().name
            self.unlinks.setdefault(name, []).append(os.path.basename(path))
        os.unlink(path)

    @staticmethod
    def scandir(path: str) -> Any:
        raise AssertionError(f"listed {path}")


TWO_FILES = {"file_size": "4KiB", "files_per_rank": 2, "layout": "shared"}
OWN_FILES = {
    "rank0": ["f0-s4096.bin", "f1-s4096.bin"],
    "rank1": ["f2-s4096.bin", "f3-s4096.bin"],
}


@pytest.mark.parametrize(
    ("scenario", "params", "unlinks"),
    [
        pytest.param("data.write", TWO_FILES, OWN_FILES, id="write"),
        pytest.param(
            "data.read",
            {**TWO_FILES, "assign": "peer", "read_peer": 1, "cache": "as-is"},
            OWN_FILES,
            id="read-peer",
        ),
        pytest.param(
            "data.read",
            {**TWO_FILES, "hot": True, "cache": "as-is"},
            {"rank0": ["f0-s4096.bin"]},
            id="read-hot",
        ),
        pytest.param(
            "data.write",
            {**TWO_FILES, "files_per_rank": 1000, "duration_s": 1e-9},
            {"rank0": ["f0-s4096.bin"], "rank1": ["f1000-s4096.bin"]},
            id="write-stonewall",
        ),
        pytest.param(
            "data.write",
            {**TWO_FILES, "layout": "per_rank", "dir_files": 4},
            OWN_FILES,
            id="write-one-dir",
        ),
    ],
)
def test_teardown_unlinks_own_files_by_name(
    scenario: str,
    params: dict[str, Any],
    unlinks: dict[str, list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two ranks share one directory, and each unlinks only the files it created,
    without listing the directory, whose cost grows with every rank's files. The
    last rank out removes the directory."""
    log = UnlinkLog()
    monkeypatch.setattr(prism_bench.scenarios.data, "os", log)
    codes, record = run_world(tmp_path, scenario, params, 2, monkeypatch)

    assert (codes, record["status"], record["teardown"]) == ({0: 0, 1: 0}, "ok", "done")
    assert log.unlinks == unlinks
    assert list((tmp_path / "target").iterdir()) == []


class FailingSecondWrite:
    """An `os` whose second `write` fails with ENOSPC, the first being the O_DIRECT
    probe of the target. Writes in the capability probe directory, which every job
    probes before it, do not count."""

    def __init__(self) -> None:
        self.writes = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def write(self, fd: int, data: memoryview) -> int:
        if "/.prism-cap-" not in os.readlink(f"/proc/self/fd/{fd}"):
            self.writes += 1
            if self.writes == 2:
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return os.write(fd, data)


def test_teardown_removes_the_file_of_a_failed_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(prism_bench.storage.posix, "os", FailingSecondWrite())
    params = {"file_size": "4KiB", "block_size": "4KiB", "files_per_rank": 3}
    code, record = run(tmp_path, "data.write", params)

    assert (code, record["error"], record["teardown"]) == (
        4,
        {
            "kind": "io_error",
            "message": "write gave ENOSPC after 0 of 4096 bytes",
            "rank": 0,
            "capability": None,
        },
        "done",
    )
    assert list((tmp_path / "target").iterdir()) == []


def refuse_direct(_: str) -> None:
    raise DirectIOUnsupported("target rejects O_DIRECT: open gave EINVAL")


@pytest.mark.parametrize(
    ("patch", "params", "code", "error"),
    [
        pytest.param(
            (prism_bench.scenarios.data, "probe_direct", refuse_direct),
            {"io_mode": "direct", "file_size": "4KiB", "files_per_rank": 4},
            3,
            {
                "kind": "direct_io_unsupported",
                "message": "target rejects O_DIRECT: open gave EINVAL",
                "capability": "direct_io",
            },
            id="failed-setup",
        ),
        pytest.param(
            (prism_bench.storage.posix, "os", FailingSecondWrite()),
            {
                "file_size": "4KiB",
                "block_size": "4KiB",
                "files_per_rank": 3,
                "dir_files": 1,
            },
            4,
            {
                "kind": "io_error",
                "message": "write gave ENOSPC after 0 of 4096 bytes",
                "capability": None,
            },
            id="unreached-directory",
        ),
    ],
)
def test_write_teardown_removes_the_directories_setup_made(
    patch: tuple[Any, str, Any],
    params: dict[str, Any],
    code: int,
    error: dict[str, str | None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Teardown removes every `d<k>` directory setup made for the rank, also one
    that holds no file because setup failed or no op reached it, then the root.
    A refused O_DIRECT names the capability `direct_io`."""
    monkeypatch.setattr(*patch)
    got, record = run(tmp_path, "data.write", params)

    assert (got, record["error"], record["teardown"]) == (
        code,
        {**error, "rank": 0},
        "done",
    )
    assert list((tmp_path / "target").iterdir()) == []


def test_write_none_fits_its_open_files(tmp_path: Path) -> None:
    """Under `none` all 200 files of the phase stay open beside 100 descriptors the
    process already holds, with the soft limit leaving room for 50 more, so setup
    raises the soft limit and every write gets a descriptor."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    held = [os.open(os.devnull, os.O_RDONLY) for _ in range(100)]
    params = {"file_size": "4KiB", "files_per_rank": 200, "durability": "none"}
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (max(held) + 51, hard))
        code, record = run(tmp_path, "data.write", params)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
        for fd in held:
            os.close(fd)

    ops = [phase["ops"] for phase in record["phases"]]
    assert (code, record["status"], ops) == (0, "ok", [200])


@pytest.mark.parametrize(
    ("durability", "soft", "hard", "code", "raised"),
    [
        # 5 files, 40 held descriptors, and a margin of 64 need 109.
        ("none", 32, 1 << 20, 0, [(resource.RLIMIT_NOFILE, (109, 1 << 20))]),
        ("none", 32, 109, 0, [(resource.RLIMIT_NOFILE, (109, 109))]),
        ("none", 109, 1 << 20, 0, []),
        ("none", 32, 108, 2, []),
        ("close", 32, 32, 0, []),
        ("fsync", 32, 32, 0, []),
    ],
)
def test_write_none_reserves_a_descriptor_per_file(
    durability: str,
    soft: int,
    hard: int,
    code: int,
    raised: list[tuple[int, tuple[int, int]]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `none` setup raises the soft limit to fit every file of a phase beside
    the descriptors the rank holds, and fails with `validation` before any write
    when the hard limit is too low. `close` and `fsync` leave the limits alone."""
    calls: list[tuple[int, tuple[int, int]]] = []
    monkeypatch.setattr(prism_bench.scenarios.base, "os", HeldDescriptors(40))
    monkeypatch.setattr(resource, "getrlimit", lambda _: (soft, hard))
    monkeypatch.setattr(resource, "setrlimit", lambda *a: calls.append(a))
    params = {"file_size": "4KiB", "files_per_rank": 5, "durability": durability}

    got, record = run(tmp_path, "data.write", params)

    assert (got, calls) == (code, raised)
    if code:
        assert (record["error"]["kind"], record["phases"]) == ("validation", [])
        assert record["error"]["message"] == (
            "durability=none keeps 5 files open until the phase "
            "ends, beside the 40 file descriptors this rank holds, so it needs 109, "
            "but the hard RLIMIT_NOFILE is 108: lower files_per_rank or raise it "
            "with ulimit -Hn"
        )


@pytest.mark.parametrize("scenario", ["data.write", "data.read"])
def test_record_bounds_the_distinct_data(scenario: str, tmp_path: Path) -> None:
    """Every file is cut from one pool, so the record's `data_pattern` bounds the
    distinct data by the pool's bytes, and the 4 KiB blocks of the files fit it."""
    params = {"pool_bytes": 16384, "files_per_rank": 8, "file_size": "64KiB"}
    code, record = run(tmp_path, scenario, {**params, "keep": True})

    blocks = {
        data[k : k + 4096]
        for path in dataset(tmp_path, record).iterdir()
        for data in [path.read_bytes()]
        for k in range(0, len(data), 4096)
    }
    assert (code, record["phases"][0]["bytes"]) == (0, 524288)
    assert record["data_pattern"] == "seeded:0; distinct<=16384"
    assert len(blocks) * 4096 <= 16384


def write_with_faults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sizes: list[str],
    flips: list[str],
    n: int,
    kind: str,
) -> tuple[int, dict[str, Any], list[str]]:
    """Run `data.write` of 3 files per size in `sizes`, flip a byte of each file
    of `flips` before verify, make the `n`th verify read fail as `kind` says, none
    when `n` is 0, and return the exit code, the record, and the paths verify read."""
    verify = DataWrite.verify

    def flip_then_verify(self: DataWrite, ctx: RunContext, params: Any) -> None:
        for name in flips:
            flip_byte(ctx.target / f"prism-data-{ctx.run_id}/d0/{name}", 0)
        verify(self, ctx, params)

    monkeypatch.setattr(DataWrite, "verify", flip_then_verify)
    read = fail_on_call(
        monkeypatch, prism_bench.scenarios.data, "_file_digest", n, kind
    )
    params = {"file_size": sizes, "block_size": "4KiB", "files_per_rank": 3}
    code, record = run(tmp_path, "data.write", params)
    return code, record, read


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize(
    ("sizes", "flips", "first"),
    [
        pytest.param(["8KiB"], ["f0-s8192.bin", "f1-s8192.bin"], 0, id="one-size"),
        pytest.param(
            ["4KiB", "8KiB"], ["f0-s4096.bin", "f0-s8192.bin"], 0, id="two-sizes"
        ),
        pytest.param(
            ["8KiB", "4KiB"], ["f0-s4096.bin", "f0-s8192.bin"], 1, id="reversed"
        ),
    ],
)
def test_verify_keeps_a_mismatch_through_a_later_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sizes: list[str],
    flips: list[str],
    first: int,
    kind: str,
) -> None:
    """Two files differ and a later verify read raises, for EMFILE, ENFILE, a
    raised EIO, or a bug, and the run still fails with `verify_mismatch` naming
    the first file verify found differing, with the raise after it. With two
    sizes the raise comes in the second size's files, and the first size read
    names the witness."""
    n = 3 if len(sizes) == 1 else 5
    code, record, read = write_with_faults(tmp_path, monkeypatch, sizes, flips, n, kind)

    message = record["error"]["message"]
    witness = f"/d0/{flips[first]} differs from its seeded payload (blake2b)"
    assert (code, record["error"]["kind"], len(read)) == (4, "verify_mismatch", n)
    assert message.split(";")[0].endswith(witness)
    assert later_words(kind, read[-1]) in message


@pytest.mark.parametrize(
    ("flips", "kind", "want"),
    [
        pytest.param([], "none", (0, None, None), id="healthy"),
        pytest.param([], "EMFILE", (4, "scenario_error", "raised EMFILE"), id="emfile"),
        pytest.param([], "ENFILE", (4, "scenario_error", "raised ENFILE"), id="enfile"),
        pytest.param([], "EIO", (4, "scenario_error", "Input/output error"), id="eio"),
        pytest.param([], "bug", (4, "scenario_error", "bug while reading"), id="bug"),
        pytest.param(
            ["f0-s8192.bin"], "none", (4, "verify_mismatch", "differs"), id="corrupt"
        ),
        pytest.param(
            ["f0-s8192.bin"],
            "fault",
            (4, "verify_mismatch", "verify faults: read EIO 1"),
            id="corrupt-then-fault",
        ),
        pytest.param([], "fault", (4, "scenario_error", "read EIO 1"), id="fault"),
    ],
)
def test_verify_outcome_without_a_mismatch_and_a_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flips: list[str],
    kind: str,
    want: tuple[int, str | None, str | None],
) -> None:
    """A healthy write passes, a raise of the third verify read with no file
    differing keeps its own kind, a differing file alone fails with
    `verify_mismatch`, and a read that returns its EIO counts as a verify
    fault, after the mismatch when a file differed."""
    n = 0 if kind == "none" else 3
    code, record, _ = write_with_faults(tmp_path, monkeypatch, ["8KiB"], flips, n, kind)

    error = record["error"] or {}
    assert (code, error.get("kind")) == want[:2]
    assert want[2] is None or want[2] in error["message"]


EMFILE_WORDS = (
    "raised EMFILE: the client ran out of file descriptors, a client limit and not "
    "a storage error; raise RLIMIT_NOFILE or fs.file-max"
)


@pytest.mark.parametrize(
    ("flips", "kind", "message"),
    [
        pytest.param(
            ["f0-s8192.bin"],
            "verify_mismatch",
            "{d}/f0-s8192.bin differs from its seeded payload (blake2b); {faults}; "
            "rank 0 also failed, scenario_error: open of {d}/f2-s8192.bin {emfile}",
            id="corrupt",
        ),
        pytest.param(
            [],
            "scenario_error",
            "open of {d}/f2-s8192.bin {emfile}; rank 0 also failed, scenario_error: "
            "{faults}",
            id="clean",
        ),
    ],
)
def test_verify_keeps_its_storage_errors_through_a_later_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flips: list[str],
    kind: str,
    message: str,
) -> None:
    """The second of three verify reads meets EIO and the third raises EMFILE, and
    the run's error still names the EIO after what leads it, the first file that
    differs or else the EMFILE."""
    fail_on_call(monkeypatch, prism_bench.scenarios.data, "_file_digest", 2, "fault")
    code, record, read = write_with_faults(
        tmp_path, monkeypatch, ["8KiB"], flips, 3, "EMFILE"
    )

    d = dataset(tmp_path, record)
    faults = (
        f"verify faults: read EIO 1, first verify: read of {d}/f1-s8192.bin raised "
        "EIO; 1 of 3 files checked"
    )
    want = message.format(d=d, faults=faults, emfile=EMFILE_WORDS)
    assert (code, record["error"]["kind"], record["error"]["message"], len(read)) == (
        4,
        kind,
        want,
        3,
    )


@pytest.mark.parametrize("holder", [0, 2])
def test_verify_names_the_rank_whose_file_differs_before_its_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, holder: int
) -> None:
    """On three ranks, the first file of rank `holder` differs and that rank's third
    verify read raises EMFILE, and the run fails with `verify_mismatch` naming the
    rank and the file, with the EMFILE as that rank's own note."""
    verify = DataWrite.verify

    def flip_then_verify(self: DataWrite, ctx: RunContext, params: Any) -> None:
        if ctx.rank.rank == holder:
            root = ctx.target / f"prism-data-{ctx.run_id}"
            flip_byte(root / f"d{holder}/f{3 * holder}-s8192.bin", 0)
        verify(self, ctx, params)

    monkeypatch.setattr(DataWrite, "verify", flip_then_verify)
    mine = f"/d{holder}/"
    fail_on_call(
        monkeypatch,
        prism_bench.scenarios.data,
        "_file_digest",
        3,
        "EMFILE",
        lambda path: mine in path,
    )
    params = {"file_size": ["8KiB"], "block_size": "4KiB", "files_per_rank": 3}

    codes, record = run_world(tmp_path, "data.write", params, 3, monkeypatch)

    d = dataset_root(tmp_path, record) / f"d{holder}"
    first, third = 3 * holder, 3 * holder + 2
    assert (codes, record["error"]) == (
        dict.fromkeys(range(3), 4),
        {
            "kind": "verify_mismatch",
            "message": f"{d}/f{first}-s8192.bin differs from its seeded payload "
            f"(blake2b); rank {holder} also failed, scenario_error: open of "
            f"{d}/f{third}-s8192.bin {EMFILE_WORDS}",
            "rank": holder,
            "capability": None,
        },
    )
