# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism selfcheck`: the file size rule, missing fio and dd, denied creates and
deletes, and what failed cleanup reports after an earlier error. Also the tool
invocations and dd throughput, the rotated round schedule, the median of paired
ratios on a virtual clock with a slow window, the inclusive fio band and the interval
that makes a check pass, inconclusive, or out of band, with the JSON document, text
table, and exit codes. Also each sample's timing
and NFS client counters, the writeback errors of the records of PRISM's runs, the
packaged fio jobs' fresh buffers, the selfcheck fio jobs' shared, unpreallocated
file, and the write shapes that match a fio job that writes over the file its
layout made."""

import configparser
import errno
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import pytest

from prism_bench import selfcheck
from prism_bench.cli import main
from prism_bench.errors import ErrorKind, PrismError, Terminated
from prism_bench.record import WritebackError
from prism_bench.storage.clientstats import MountCounters
from prism_bench.storage.faults import Fault


@pytest.mark.parametrize(
    ("free", "size"), [(996147200, 123731968), (8 * 2**30, 1073741824)]
)
def test_file_size_from_free_bytes(free: int, size: int) -> None:
    assert selfcheck.file_size(free) == size


def test_selfcheck_missing_fio_exits_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    empty, target = tmp_path / "bin", tmp_path / "target"
    empty.mkdir()
    target.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    for steps in (selfcheck._WRITE, selfcheck._READ):
        for tool in steps:
            monkeypatch.setitem(steps, tool, lambda *_: pytest.fail("a tool ran"))
    assert main(["selfcheck", "--target", str(target), "--json"]) == 3
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "missing_dependency"
    assert "fio" in error["message"]
    assert os.listdir(target) == []


def test_selfcheck_missing_dd_exits_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    patch_target(monkeypatch)
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/fio" if name == "fio" else None
    )
    for steps in (selfcheck._WRITE, selfcheck._READ):
        for tool in steps:
            monkeypatch.setitem(steps, tool, lambda *_: pytest.fail("a tool ran"))

    assert main(["selfcheck", "--target", str(tmp_path), "--json"]) == 3
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "missing_dependency"
    assert (
        error["message"] == "requirement dd is not met: install dd and put it on PATH"
    )
    assert os.listdir(tmp_path) == []


ORDER = [
    ["prism", "fio", "dd"],
    ["fio", "prism", "dd"],
    ["dd", "prism", "fio"],
    ["dd", "fio", "prism"],
] * 3
FIO = (1000e6, 600e6, 800e6)
DD = (1005e6, 600e6, 800e6)
HEADER = (
    "{}: 1 file of 1073741824 bytes per tool in each of 12 rounds, rates are "
    "medians, rel_diff is from the median per-round ratio, interval is the 3rd to "
    "10th smallest ratio to fio\n"
)


def patch_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """Find every tool on PATH and give the target 8 GiB free, so files are 1 GiB."""
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(selfcheck, "free_bytes", lambda path: 8 * 2**30)


def test_selfcheck_statvfs_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail_statvfs(_: str) -> int:
        raise OSError(errno.EIO, "Input/output error", str(tmp_path))

    patch_target(monkeypatch)
    monkeypatch.setattr(selfcheck, "free_bytes", fail_statvfs)
    for steps in (selfcheck._WRITE, selfcheck._READ):
        for tool in steps:
            monkeypatch.setitem(steps, tool, lambda *_: pytest.fail("a tool ran"))

    assert main(["selfcheck", "--target", str(tmp_path), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "io_error"
    assert error["message"] == f"statvfs of {tmp_path} raised EIO"
    assert os.listdir(tmp_path) == []


@pytest.mark.skipif(
    os.geteuid() == 0, reason="root can create in a mode 0555 directory"
)
def test_selfcheck_denied_workdir_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    patch_target(monkeypatch)
    for steps in (selfcheck._WRITE, selfcheck._READ):
        for tool in steps:
            monkeypatch.setitem(steps, tool, lambda *_: pytest.fail("a tool ran"))

    target.chmod(0o555)
    try:
        assert main(["selfcheck", "--target", str(target), "--json"]) == 4
        error = json.loads(capsys.readouterr().out)["error"]
        assert error["kind"] == "io_error"
        assert error["message"] == f"target {target} denies create: EACCES"
        assert os.listdir(target) == []
    finally:
        target.chmod(0o755)


def test_selfcheck_workdir_create_runs_out_of_fds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail_mkdtemp(*, prefix: str, dir: Path) -> str:
        raise OSError(
            errno.EMFILE, "Too many open files", os.path.join(dir, prefix + "x")
        )

    patch_target(monkeypatch)
    monkeypatch.setattr(tempfile, "mkdtemp", fail_mkdtemp)
    for steps in (selfcheck._WRITE, selfcheck._READ):
        for tool in steps:
            monkeypatch.setitem(steps, tool, lambda *_: pytest.fail("a tool ran"))

    assert main(["selfcheck", "--target", str(tmp_path), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    message = (
        f"mkdir of {tmp_path}/prism-selfcheck-x raised EMFILE: the client ran out of file descriptors, "
        "a client limit and not a storage error; raise RLIMIT_NOFILE or fs.file-max"
    )
    assert (error["kind"], error["message"]) == ("scenario_error", message)


def test_selfcheck_workdir_create_no_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail_mkdtemp(*, prefix: str, dir: Path) -> str:
        raise OSError(
            errno.ENOSPC, "No space left on device", os.path.join(dir, prefix + "x")
        )

    patch_target(monkeypatch)
    monkeypatch.setattr(tempfile, "mkdtemp", fail_mkdtemp)
    for steps in (selfcheck._WRITE, selfcheck._READ):
        for tool in steps:
            monkeypatch.setitem(steps, tool, lambda *_: pytest.fail("a tool ran"))

    assert main(["selfcheck", "--target", str(tmp_path), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "io_error"
    assert error["message"] == f"mkdir of {tmp_path}/prism-selfcheck-x raised ENOSPC"


@pytest.mark.skipif(
    os.geteuid() == 0, reason="root can create in a mode 0555 directory"
)
def test_selfcheck_denied_round_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mkdtemp = tempfile.mkdtemp

    def readonly_workdir(*, prefix: str, dir: Path) -> str:
        workdir = mkdtemp(prefix=prefix, dir=dir)
        Path(workdir).chmod(0o555)
        return workdir

    patch_target(monkeypatch)
    monkeypatch.setattr(tempfile, "mkdtemp", readonly_workdir)
    for steps in (selfcheck._WRITE, selfcheck._READ):
        for tool in steps:
            monkeypatch.setitem(steps, tool, lambda *_: pytest.fail("a tool ran"))

    try:
        code = main(["selfcheck", "--target", str(tmp_path), "--json"])
    finally:
        for workdir in tmp_path.glob("prism-selfcheck-*"):
            workdir.chmod(0o700)

    assert code == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "io_error"
    target = re.escape(str(tmp_path))
    assert re.fullmatch(
        rf"mkdir of {target}/prism-selfcheck-[a-z0-9_]+/round-0 raised EACCES",
        error["message"],
    )


STALE = WritebackError(rank=0, node=0, stage="start", errno="EIO", path="/t")
"""A writeback error that the target's mount held from before PRISM's first run."""


def fake_tools(
    monkeypatch: pytest.MonkeyPatch,
    target: Path,
    prism: tuple[float, ...],
    dd: tuple[float, ...] = DD,
    stale: bool = False,
) -> list[tuple[str, str, int]]:
    """Fake the three tools, each sample 1 s long and back to back from 0 s, off NFS.
    In round r a tool writes and reads at its rate `r % 3` from `prism`, `FIO`, or
    `dd`. With `stale`, the record of PRISM's write in round 0 holds `STALE`.
    Return the tool, direction, and round of every sample in run order."""
    rates: dict[selfcheck.Tool, tuple[float, ...]] = {
        "prism": prism,
        "fio": FIO,
        "dd": dd,
    }
    calls: list[tuple[str, str, int]] = []

    def step(
        tool: selfcheck.Tool, direction: str
    ) -> Callable[[Path, int, float], selfcheck.Sample]:
        def run(rundir: Path, size: int, began: float) -> selfcheck.Sample:
            assert (rundir.name, rundir.parent.parent.parent, size) == (
                tool,
                target,
                2**30,
            )
            if direction == "write":
                assert os.listdir(rundir) == []
                (rundir / "file").touch()
                # Earlier rounds' files are gone, so the target holds at most 3.
                assert len(list(target.rglob("file"))) <= 3
            else:
                assert os.listdir(rundir) == ["file"]
            r = int(rundir.parent.name.removeprefix("round-"))
            calls.append((tool, direction, r))
            first = stale and (tool, direction, r) == ("prism", "write", 0)
            return selfcheck.Sample(
                rates[tool][r % 3],
                len(calls) - 1.0,
                10**9,
                None,
                (STALE,) if first else (),
            )

        return run

    patch_target(monkeypatch)
    for tool in rates:
        monkeypatch.setitem(selfcheck._WRITE, tool, step(tool, "write"))
        monkeypatch.setitem(selfcheck._READ, tool, step(tool, "read"))
    return calls


def lock(rundir: Path) -> None:
    locked = rundir / "locked"
    locked.mkdir()
    (locked / "data").touch()
    locked.chmod(0o555)


def unlock(target: Path) -> None:
    for locked in target.glob("prism-selfcheck-*/round-*/*/locked"):
        locked.chmod(0o755)


@pytest.mark.skipif(
    os.geteuid() == 0, reason="root can delete in a mode 0555 directory"
)
@pytest.mark.parametrize("round_dir", [False, True], ids=["workdir", "round"])
def test_selfcheck_denied_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    round_dir: bool,
) -> None:
    fake_tools(monkeypatch, tmp_path, FIO)
    tool: selfcheck.Tool = "dd" if round_dir else "prism"
    read = selfcheck._READ[tool]
    mode = tmp_path.stat().st_mode

    def deny_delete(rundir: Path, size: int, began: float) -> selfcheck.Sample:
        sample = read(rundir, size, began)
        if round_dir and rundir.parent.name == "round-0":
            lock(rundir)
        elif not round_dir and rundir.parent.name == "round-11":
            tmp_path.chmod(0o555)
        return sample

    monkeypatch.setitem(selfcheck._READ, tool, deny_delete)
    try:
        code = main(["selfcheck", "--target", str(tmp_path), "--json"])
    finally:
        tmp_path.chmod(mode)
        unlock(tmp_path)

    assert code == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "io_error"
    target = re.escape(str(tmp_path))
    assert re.fullmatch(
        rf"target {target} denies delete: EACCES, "
        rf"remove {target}/prism-selfcheck-[a-z0-9_]+ by hand",
        error["message"],
    )


def test_selfcheck_workdir_removal_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = fake_tools(monkeypatch, tmp_path, FIO)
    real_rmdir = os.rmdir

    def rmdir(path: str | os.PathLike[str], *, dir_fd: int | None = None) -> None:
        workdir = Path(path)
        if workdir.parent == tmp_path and workdir.name.startswith("prism-selfcheck-"):
            assert len(calls) == 72
            raise OSError(errno.EIO, "Input/output error", path)
        real_rmdir(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "rmdir", rmdir)

    assert main(["selfcheck", "--target", str(tmp_path), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "io_error", error
    assert re.fullmatch(
        rf"rmdir of (?P<workdir>{re.escape(str(tmp_path))}/prism-selfcheck-[a-z0-9_]+) "
        r"raised EIO, remove (?P=workdir) by hand",
        error["message"],
    ), error


def test_selfcheck_round_removal_fault_names_nested_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = fake_tools(monkeypatch, tmp_path, FIO)
    read = selfcheck._READ["prism"]
    real_unlink = os.unlink
    failed = False

    def read_then_rename(rundir: Path, size: int, began: float) -> selfcheck.Sample:
        sample = read(rundir, size, began)
        (rundir / "file").rename(rundir / "prism-file")
        return sample

    def unlink(path: str | os.PathLike[str], *, dir_fd: int | None = None) -> None:
        nonlocal failed
        if path == "prism-file" and not failed:
            assert dir_fd is not None
            failed = True
            raise OSError(errno.EIO, "Input/output error", path)
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setitem(selfcheck._READ, "prism", read_then_rename)
    monkeypatch.setattr(os, "unlink", unlink)

    assert main(["selfcheck", "--target", str(tmp_path), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "io_error", error
    assert re.fullmatch(
        rf"unlink of {re.escape(str(tmp_path))}/prism-selfcheck-[a-z0-9_]+"
        r"/round-0/prism/prism-file raised EIO",
        error["message"],
    ), error
    assert len(calls) == 6
    assert list(tmp_path.iterdir()) == []


def test_selfcheck_workdir_removal_runs_out_of_fds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = fake_tools(monkeypatch, tmp_path, FIO)
    real_open = os.open

    def open_workdir(path: str | os.PathLike[str], *args: Any, **kwargs: Any) -> int:
        workdir = Path(path)
        if workdir.parent == tmp_path and workdir.name.startswith("prism-selfcheck-"):
            assert len(calls) == 72
            raise OSError(errno.EMFILE, "Too many open files", workdir)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_workdir)

    assert main(["selfcheck", "--target", str(tmp_path), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "scenario_error", error
    workdir = rf"{re.escape(str(tmp_path))}/prism-selfcheck-[a-z0-9_]+"
    assert re.fullmatch(
        rf"open of {workdir} raised EMFILE: "
        "the client ran out of file descriptors, a client limit and not a storage error; "
        rf"raise RLIMIT_NOFILE or fs\.file-max, remove {workdir} by hand",
        error["message"],
    ), error


@pytest.mark.skipif(
    os.geteuid() == 0, reason="root can delete in a mode 0555 directory"
)
def test_selfcheck_denied_delete_keeps_tool_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def reject(rundir: Path, *_: object) -> selfcheck.Sample:
        lock(rundir)
        raise PrismError(ErrorKind.DIRECT_IO_UNSUPPORTED, "direct I/O rejected")

    fake_tools(monkeypatch, tmp_path, FIO)
    monkeypatch.setitem(selfcheck._WRITE, "prism", reject)

    try:
        code = main(["selfcheck", "--target", str(tmp_path), "--json"])
    finally:
        unlock(tmp_path)

    assert code == 3
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "direct_io_unsupported"
    target = re.escape(str(tmp_path))
    assert re.fullmatch(
        rf"direct I/O rejected; target {target} denies delete: EACCES, "
        rf"remove {target}/prism-selfcheck-[a-z0-9_]+ by hand",
        error["message"],
    )


@pytest.mark.skipif(
    os.geteuid() == 0, reason="root can delete in a mode 0555 directory"
)
@pytest.mark.parametrize(
    ("earlier", "code", "message"),
    [
        pytest.param(KeyboardInterrupt(), 130, "prism: interrupted", id="interrupt"),
        pytest.param(Terminated(), 143, "prism: terminated", id="terminated"),
        pytest.param(
            ValueError("planted"),
            70,
            "prism: error: ValueError: planted",
            id="internal",
        ),
    ],
)
def test_selfcheck_denied_delete_warns_after_earlier_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    earlier: BaseException,
    code: int,
    message: str,
) -> None:
    def reject(rundir: Path, *_: object) -> selfcheck.Sample:
        lock(rundir)
        raise earlier

    fake_tools(monkeypatch, tmp_path, FIO)
    monkeypatch.setitem(selfcheck._WRITE, "prism", reject)

    try:
        actual = main(["selfcheck", "--target", str(tmp_path)])
    finally:
        unlock(tmp_path)

    assert actual == code
    lines = capsys.readouterr().err.splitlines()
    assert message in lines
    warnings = [line for line in lines if line.startswith("prism: warning:")]
    assert len(warnings) == 1
    target = re.escape(str(tmp_path))
    assert re.fullmatch(
        rf"prism: warning: target {target} denies delete: EACCES, "
        rf"remove {target}/prism-selfcheck-[a-z0-9_]+ by hand",
        warnings[0],
    )


PLACEMENT = "1 file per rank, 1 rank, in its own directory"
POPULATION = "1073741824 bytes in 1048576-byte sequential requests"
WRITE_SHAPE = {
    "creation": "in the timed write",
    "cache": "bypassed with O_DIRECT",
    "durability": "fsync before close",
    "buffer": "filled before timing",
    "placement": PLACEMENT,
    "population": POPULATION,
}
READ_SHAPE = {
    **WRITE_SHAPE,
    "creation": "before the read",
    "durability": "none",
    "buffer": "none",
}


def check_row(
    prism: tuple[float, ...], dd: tuple[float, ...], **fields: Any
) -> dict[str, Any]:
    """The `write` row of a run of `fake_tools` without its `name`, with `fields`."""
    rates = {"prism": prism, "fio": FIO, "dd": dd}
    detail = [
        {
            "tool": tool,
            "round": r,
            "t_start_s": float(6 * r + k),
            "seconds": 1.0,
            "bps": rates[tool][r % 3],
            "client": None,
        }
        for r, order in enumerate(ORDER)
        for k, tool in enumerate(order)
    ]
    return {
        "file_size": 1073741824,
        **fields,
        "order": ORDER,
        "ratios": {
            tool: [prism[r % 3] / rates[tool][r % 3] for r in range(12)]
            for tool in ("fio", "dd")
        },
        "samples": {tool: [v[r % 3] for r in range(12)] for tool, v in rates.items()},
        "shapes": {
            "prism": WRITE_SHAPE,
            "fio": WRITE_SHAPE,
            "dd": {**WRITE_SHAPE, "buffer": "filled per write"},
        },
        "shape_differs": {"fio": [], "dd": ["buffer"]},
        "sample_detail": detail,
        "writeback_errors": [],
    }


def both_rows(
    prism: tuple[float, ...], dd: tuple[float, ...], **fields: Any
) -> list[dict[str, Any]]:
    """Both rows of a run of `fake_tools`. Each read starts 3 s after its write."""
    write = {"name": "write", **check_row(prism, dd, **fields)}
    read = {**write, "name": "read"}
    read["shapes"] = dict.fromkeys(("prism", "fio", "dd"), READ_SHAPE)
    read["shape_differs"] = {"fio": [], "dd": []}
    read["sample_detail"] = [
        {**d, "t_start_s": d["t_start_s"] + 3} for d in write["sample_detail"]
    ]
    return [write, read]


# Round r pairs each tool's rate r % 3, so the 12 ratios are 4 copies of 3. Their
# median is not PRISM's median rate over fio's, which is 950/800 in the in-band case.
@pytest.mark.parametrize(
    ("prism", "dd", "prism_bps", "dd_bps", "rel_fio", "rel_dd", "lo"),
    [
        ((950e6, 570e6, 1200e6), DD, 950e6, 800e6, 0.05, 0.05, 0.95),
        ((900e6, 540e6, 1200e6), DD, 900e6, 800e6, 0.1, 0.1, 0.9),
        ((950e6, 570e6, 1200e6), (500e6, 300e6, 400e6), 950e6, 400e6, 0.05, 0.9, 0.95),
    ],
    ids=["in-band", "boundary", "dd-out-of-band"],
)
def test_selfcheck_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    prism: tuple[float, float, float],
    dd: tuple[float, float, float],
    prism_bps: float,
    dd_bps: float,
    rel_fio: float,
    rel_dd: float,
    lo: float,
) -> None:
    fake_tools(monkeypatch, tmp_path, prism, dd)
    assert main(["selfcheck", "--target", str(tmp_path), "--json"]) == 0
    fields = {
        "prism_bps": prism_bps,
        "fio_bps": 800e6,
        "dd_bps": dd_bps,
        "rel_diff_fio": rel_fio,
        "rel_diff_dd": rel_dd,
        "pass": True,
        "interval": [lo, 1.5],
        "verdict": "pass",
    }
    assert json.loads(capsys.readouterr().out) == {
        "target": str(tmp_path),
        "file_size": 1073741824,
        "rounds": 12,
        "tolerance": 0.1,
        "provisional": True,
        "checks": both_rows(prism, dd, **fields),
        "verdict": "pass",
    }
    assert os.listdir(tmp_path) == []

    assert main(["selfcheck", "--target", str(tmp_path)]) == 0
    rates = (
        f"prism {prism_bps / 1e9:.2f} GB/s  fio 0.80 GB/s  dd {dd_bps / 1e9:.2f} GB/s"
    )
    line = (
        f"{rates}  rel_diff_fio {rel_fio:.4f}  rel_diff_dd {rel_dd:.4f}  "
        f"interval {lo:.4f} to 1.5000  pass"
    )
    assert capsys.readouterr() == (
        HEADER.format(tmp_path) + f"write  {line}\nread  {line}\nverdict: pass\n",
        "",
    )


# The ratios of both checks are 0.85 in every round, or 0.85 in 8 rounds and 1.5 in 4.
@pytest.mark.parametrize(
    ("prism", "prism_bps", "hi", "verdict", "message"),
    [
        (
            (850e6, 510e6, 680e6),
            680e6,
            0.85,
            "out_of_band",
            (
                "write rel_diff_fio=0.15 rel_diff_dd=0.15; read rel_diff_fio=0.15 "
                "rel_diff_dd=0.15, rel_diff_fio above the provisional band of 0.1"
            ),
        ),
        (
            (850e6, 510e6, 1200e6),
            850e6,
            1.5,
            "inconclusive",
            (
                "write PRISM/fio ratio 0.8500, interval 0.8500 to 1.5000; read "
                "PRISM/fio ratio 0.8500, interval 0.8500 to 1.5000: the median ratio "
                "is outside the provisional band of 0.9 to 1.1 and the interval "
                "crosses it, so the ratios spread too widely to decide"
            ),
        ),
    ],
    ids=["out_of_band", "inconclusive"],
)
def test_selfcheck_not_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    prism: tuple[float, float, float],
    prism_bps: float,
    hi: float,
    verdict: str,
    message: str,
) -> None:
    """A check outside the band or inconclusive exits 5, and the error's details
    hold both check rows, the write row with the writeback error that the record
    of PRISM's first write kept, which the text output also prints."""
    fake_tools(monkeypatch, tmp_path, prism, stale=True)
    assert main(["selfcheck", "--target", str(tmp_path), "--json"]) == 5
    fields = {
        "prism_bps": prism_bps,
        "fio_bps": 800e6,
        "dd_bps": 800e6,
        "rel_diff_fio": 0.15,
        "rel_diff_dd": 0.15,
        "pass": False,
        "interval": [0.85, hi],
        "verdict": verdict,
    }
    rows = both_rows(prism, DD, **fields)
    rows[0]["writeback_errors"] = [
        {"tool": "prism", "round": 0, "stage": "start", "errno": "EIO", "path": "/t"}
    ]
    assert json.loads(capsys.readouterr().out)["error"] == {
        "kind": f"selfcheck_{verdict}",
        "message": message,
        "rank": None,
        "details": rows,
    }

    assert main(["selfcheck", "--target", str(tmp_path)]) == 5
    line = (
        f"prism {prism_bps / 1e9:.2f} GB/s  fio 0.80 GB/s  dd 0.80 GB/s  "
        f"rel_diff_fio 0.1500  rel_diff_dd 0.1500  interval 0.8500 to {hi:.4f}  "
        f"{verdict}"
    )
    stale = "write  prism round 0: syncfs of /t raised EIO in stage start"
    assert capsys.readouterr() == (
        HEADER.format(tmp_path) + f"write  {line}\n{stale}\nread  {line}\n",
        f"prism: error: {message}\n",
    )


def paired(name: Literal["write", "read"], ratios: list[float]) -> selfcheck.Check:
    """A check whose 12 rounds give PRISM/fio `ratios`, with fio and dd at 1 GB/s."""
    tool = selfcheck.Sample(1e9, 0.0, 10**9, None)
    prism = tuple(selfcheck.Sample(round(r * 1e9), 0.0, 10**9, None) for r in ratios)
    samples: dict[selfcheck.Tool, tuple[selfcheck.Sample, ...]] = {
        "prism": prism,
        "fio": (tool,) * 12,
        "dd": (tool,) * 12,
    }
    shapes = selfcheck.declared_shapes(2**30)[name]
    return selfcheck.Check(name, 2**30, tuple(selfcheck.ORDERS) * 3, samples, shapes)


@pytest.mark.parametrize(
    ("prism_bps", "fio_bps", "expected"),
    [
        pytest.param(7.7, 7.0, (True, "pass"), id="counts-on-the-upper-edge"),
        pytest.param(1.1000000005, 1.0, (True, "pass"), id="within-the-slack-above"),
        pytest.param(0.8999999996, 1.0, (True, "pass"), id="within-the-slack-below"),
        pytest.param(1.100000002, 1.0, (False, "out_of_band"), id="past-the-slack"),
    ],
)
def test_check_at_the_band_edge(
    prism_bps: float, fio_bps: float, expected: tuple[bool, str]
) -> None:
    """PRISM moved 77 bytes and fio 70 in each 10 s round, exactly 1.1 times fio,
    but the float 7.7 lies above 77/10, so the exact ratio of the two floats lies a
    few ulps over 1.1. The check reads it as on the band's edge, so it passes. So
    does a ratio a relative 4.5e-10 over 1.1 or 4.4e-10 under 0.9 in all 12 rounds,
    within the 1e-9 slack of the edge, while one a relative 1.8e-9 over is out of
    the band. The verdict and `passed` read each edge with the same slack."""
    fio = selfcheck.Sample(fio_bps, 0.0, 10**10, None)
    prism = selfcheck.Sample(prism_bps, 0.0, 10**10, None)
    samples: dict[selfcheck.Tool, tuple[selfcheck.Sample, ...]] = {
        "prism": (prism,) * 12,
        "fio": (fio,) * 12,
        "dd": (fio,) * 12,
    }
    shapes = selfcheck.declared_shapes(2**30)["write"]
    check = selfcheck.Check(
        "write", 2**30, tuple(selfcheck.ORDERS) * 3, samples, shapes
    )
    assert (check.passed, check.verdict) == expected


TIGHT = [1.12] * 12
SPREAD = [0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.12, 1.15, 1.2, 1.25, 1.3, 1.35]


# Each list is in ascending order, so the interval is its 3rd and 10th entries.
@pytest.mark.parametrize(
    ("ratios", "interval", "verdict"),
    [
        ([1.12] * 3 + [1.13] * 6 + [1.14] * 3, [1.12, 1.14], "out_of_band"),
        (SPREAD, [0.95, 1.25], "inconclusive"),
        (
            [0.8, 0.85, 0.9, 0.95, 1.0, 1.04, 1.06, 1.1, 1.2, 1.3, 1.4, 1.5],
            [0.9, 1.3],
            "pass",
        ),
        (
            [0.95, 1.0, 1.12, 1.13, 1.14, 1.15, 1.16, 1.17, 1.18, 1.19, 1.2, 1.21],
            [1.12, 1.19],
            "out_of_band",
        ),
        (
            [0.8, 0.81, 0.82, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88, 0.89, 1.0, 1.05],
            [0.82, 0.89],
            "out_of_band",
        ),
        (
            [1.0, 1.05, 1.1, 1.12, 1.13, 1.14, 1.15, 1.16, 1.17, 1.18, 1.19, 1.2],
            [1.1, 1.18],
            "inconclusive",
        ),
        (
            [0.7, 0.72, 0.74, 0.76, 0.78, 0.8, 0.82, 0.84, 0.86, 0.9, 1.0, 1.05],
            [0.74, 0.9],
            "inconclusive",
        ),
    ],
    ids=[
        "tight",
        "spread",
        "median-in-band",
        "low-outliers",
        "below",
        "touches-band",
        "touches-band-below",
    ],
)
def test_check_verdict(
    ratios: list[float], interval: list[float], verdict: str
) -> None:
    check = paired("write", ratios)
    assert (check.to_json()["interval"], check.verdict) == (interval, verdict)


@pytest.mark.parametrize(
    ("write", "read", "verdict"),
    [
        ([1.0] * 12, SPREAD, "inconclusive"),
        (SPREAD, TIGHT, "out_of_band"),
        (TIGHT, SPREAD, "out_of_band"),
        ([1.0] * 12, [1.05] * 12, "pass"),
    ],
)
def test_report_verdict_is_worst_check(
    write: list[float], read: list[float], verdict: str
) -> None:
    report = selfcheck.SelfcheckReport(
        "/t", 2**30, (paired("write", write), paired("read", read))
    )
    assert report.verdict == verdict
    if verdict == "pass":
        report.require_pass()
        return
    with pytest.raises(PrismError) as raised:
        report.require_pass()
    assert (raised.value.kind.value, raised.value.kind.exit_code) == (
        f"selfcheck_{verdict}",
        5,
    )


def test_selfcheck_schedule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = fake_tools(monkeypatch, tmp_path, FIO)
    assert main(["selfcheck", "--target", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["checks"][0]["order"] == ORDER
    rounds = [calls[6 * r : 6 * r + 6] for r in range(12)]
    # Each round writes in its order, then reads in the same order.
    assert rounds == [
        [(tool, d, r) for d in ("write", "read") for tool in order]
        for r, order in enumerate(ORDER)
    ]
    orders = [[tool for tool, *_ in calls[6 * r : 6 * r + 3]] for r in range(12)]
    assert all(abs(o.index("prism") - o.index("fio")) == 1 for o in orders)
    assert all(o.index("dd") in (0, 2) for o in orders)
    assert sum(o.index("prism") < o.index("fio") for o in orders) == 6


GIB = 2**30


def clocked_tools(
    monkeypatch: pytest.MonkeyPatch, slow_from_s: float, prism_penalty: float
) -> None:
    """Fake the three tools on a virtual clock where storage moves 1 GiB/s, and a
    third of that for 10 s from `slow_from_s`. PRISM moves `1 - prism_penalty` of the
    storage rate. Each sample is followed by 0.5 s of untimed setup."""
    now = 0.0
    edges = [slow_from_s, slow_from_s + 10]

    def storage_bps(t: float) -> float:
        return GIB / 3 if slow_from_s <= t < slow_from_s + 10 else GIB

    def step(tool: str) -> Callable[[Path, int, float], selfcheck.Sample]:
        scale = 1 - prism_penalty if tool == "prism" else 1.0

        def run(rundir: Path, size: int, began: float) -> selfcheck.Sample:
            nonlocal now
            start = t = now
            left = float(size)
            while left > 1e-6:
                bps = storage_bps(t) * scale
                dt = min([left / bps, *(e - t for e in edges if e > t)])
                left -= bps * dt
                t += dt
            now = t + 0.5
            return selfcheck.Sample(
                size / (t - start), start, int((t - start) * 1e9), None
            )

        return run

    patch_target(monkeypatch)
    for tool in ("prism", "fio", "dd"):
        monkeypatch.setitem(selfcheck._WRITE, tool, step(tool))
        monkeypatch.setitem(selfcheck._READ, tool, step(tool))


# One round takes 9 s of virtual time and the run 108 s.
@pytest.mark.parametrize("slow_from_s", [0.0, 4.25, 19.5, 40.0, 61.75, 98.0])
def test_selfcheck_slow_window_keeps_ratio_in_band(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slow_from_s: float
) -> None:
    clocked_tools(monkeypatch, slow_from_s, 0.0)
    report = selfcheck.run_selfcheck(tmp_path)
    slowed = [s.bps < GIB for c in report.checks for v in c.samples.values() for s in v]
    assert any(slowed)
    assert [float(c.rel_diff_fio) <= 0.05 for c in report.checks] == [True, True]


def test_selfcheck_steady_prism_penalty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clocked_tools(monkeypatch, 40.0, 0.15)
    report = selfcheck.run_selfcheck(tmp_path)
    assert [float(c.rel_diff_fio) for c in report.checks] == pytest.approx(
        [0.15, 0.15], abs=0.01
    )


# 2001-09-09T01:46:40Z, 10**9 s after the epoch.
T0 = 10**9
OFF_NFS = [{"node": 0, "target": None, "op_class": None}]


def phase(
    bps: float, started_at: str = "2001-09-09T01:46:41.500000Z", **fields: Any
) -> dict[str, Any]:
    """A phase of the run record `run_job` prints, 4 s long and off NFS unless
    `fields` say otherwise."""
    return {
        "throughput_bps": bps,
        "started_at": started_at,
        "wall_ns": 4 * 10**9,
        "client": OFF_NFS,
        **fields,
    }


def nfs(rtt_ns: float, queue_ns: float, exe_ns: float) -> list[dict[str, Any]]:
    """A phase's `client` on NFS: 1000 data ops with 1 retransmission and the given
    means, and metadata ops whose means must not show."""
    means = ("rtt_mean_ns", "queue_mean_ns", "exe_mean_ns")
    return [
        {"node": 0, "op_class": "data", "rpc_ops": 1000, "rpc_retrans": 1}
        | dict(zip(means, (rtt_ns, queue_ns, exe_ns))),
        {"node": 0, "op_class": "metadata", "rpc_ops": 5, "rpc_retrans": 0}
        | dict.fromkeys(means, 9e9),
    ]


@pytest.mark.parametrize("on_nfs", [True, False])
def test_selfcheck_sample_detail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    on_nfs: bool,
) -> None:
    stale = [{"rank": 0, "node": 0, "stage": "start", "errno": "EIO", "path": "/t"}]

    def run_job(
        scenario: str, target: str, params: Mapping[str, Any], *_: Any, **__: Any
    ) -> int:
        prism, fio = (
            (nfs(2.5e6, 1e4, 3e6), nfs(1.5e6, 2e4, 2e6)) if on_nfs else 2 * [OFF_NFS]
        )
        # The first run's record keeps the stale error that its baseline took.
        writeback = stale if not ran else []
        ran.append(scenario)
        if scenario == "data.write":
            (Path(target) / "prism-data-x").mkdir()
        job = Path(params.get("job", "")).name
        phases = {
            "data.write": phase(1e9, client=prism),
            "data.read": phase(1.2e9),
            "selfcheck-write.fio": phase(
                1.1e9, "2001-09-09T01:46:46.000000Z", wall_ns=35 * 10**8, client=fio
            ),
            "selfcheck-read.fio": phase(1.3e9),
        }[job or scenario]
        print(json.dumps({"phases": [phases], "writeback_errors": writeback}))
        return 0

    ran: list[str] = []

    def run(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if argv[2].startswith("of="):
            Path(argv[2][3:]).touch()
        return subprocess.CompletedProcess(argv, 0, "", "")

    # Around each dd batch: 1000 data ops, 2 retransmissions, and 5, 2000, and
    # 3000 ms of queue, round trip, and execute time, in 4 s.
    idle = MountCounters(0, 0, 0, 0, 0)
    before = {"data": MountCounters(100, 100, 10, 200, 300), "metadata": idle}
    after = {"data": MountCounters(1100, 1102, 15, 2200, 3300), "metadata": idle}
    stats = itertools.cycle([before, after] if on_nfs else [None])
    perf = itertools.cycle([10**9, 5 * 10**9])
    wall = itertools.chain([T0, T0 + 9.25], itertools.repeat(T0 + 30))
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(selfcheck, "free_bytes", lambda path: 8 * 2**30)
    monkeypatch.setattr(selfcheck, "run_job", run_job)
    monkeypatch.setattr(selfcheck, "read_mountstats", lambda mount: next(stats))
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(time, "perf_counter_ns", lambda: next(perf))
    monkeypatch.setattr(time, "time", lambda: next(wall))

    assert main(["selfcheck", "--target", str(tmp_path), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    write, read = doc["checks"]
    assert (write["writeback_errors"], read["writeback_errors"]) == (
        [{"tool": "prism", "round": 0, "stage": "start", "errno": "EIO", "path": "/t"}],
        [],
    )
    expected = [
        ("prism", 1.5, 4.0, 1e9, (2.5, 0.01, 1.0, 1000, 1)),
        ("fio", 6.0, 3.5, 1.1e9, (1.5, 0.02, 1.5, 1000, 1)),
        ("dd", 9.25, 4.0, 2**28, (2.0, 0.005, 1.0, 1000, 2)),
    ]
    keys = ("rtt_ms_per_op", "queue_ms_per_op", "gap_ms_per_op", "ops", "retrans")
    assert write["sample_detail"][:3] == [
        {
            "tool": tool,
            "round": 0,
            "t_start_s": t_start_s,
            "seconds": seconds,
            "bps": bps,
            "client": dict(zip(keys, client)) if on_nfs else None,
        }
        for tool, t_start_s, seconds, bps, client in expected
    ]
    rows = write["sample_detail"] + read["sample_detail"]
    assert [(d["tool"], d["round"]) for d in rows] == [
        (tool, r) for r, order in enumerate(ORDER) for tool in order
    ] * 2
    if on_nfs:
        assert (write["rtt_range_ms"], read["rtt_range_ms"]) == ([1.5, 2.5], [2.0, 2.0])
    else:
        assert "rtt_range_ms" not in write and "rtt_range_ms" not in read


# Round 0 runs PRISM first, so a failed write stops every tool, and a failed read
# comes after the other tools' writes only.
@pytest.mark.parametrize(
    ("failing", "kind", "others"),
    [
        ("data.write", "direct_io_unsupported", []),
        ("data.read", "cache_not_cold", ["fio write", "dd write"]),
    ],
)
def test_selfcheck_failed_run_exits_3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failing: str,
    kind: str,
    others: list[str],
) -> None:
    def run_job(scenario: str, target: str, *_: Any, **__: Any) -> int:
        if scenario != failing:
            (Path(target) / "prism-data-x").mkdir()
            print(json.dumps({"phases": [phase(1e9)], "writeback_errors": []}))
            return 0
        print(json.dumps({"error": {"kind": kind, "message": "refused", "rank": 0}}))
        return 3

    ran: list[str] = []

    def other(name: str) -> Callable[[Path, int, float], selfcheck.Sample]:
        def run(*_: Any) -> selfcheck.Sample:
            ran.append(name)
            return selfcheck.Sample(1e9, 0.0, 10**9, None)

        return run

    patch_target(monkeypatch)
    monkeypatch.setattr(selfcheck, "run_job", run_job)
    for tool in ("fio", "dd"):
        monkeypatch.setitem(selfcheck._WRITE, tool, other(f"{tool} write"))
        monkeypatch.setitem(selfcheck._READ, tool, other(f"{tool} read"))

    assert main(["selfcheck", "--target", str(tmp_path), "--json"]) == 3
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": kind,
            "message": f"{failing}: refused",
            "rank": 0,
            "details": [],
        }
    }
    assert ran == others
    assert os.listdir(tmp_path) == []


def test_selfcheck_sigterm_in_prism_run_exits_143(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """SIGTERM in PRISM's run, which `run_job` raises as `Terminated` on its way
    out, ends selfcheck with 143, not 70, and removes selfcheck's workdir."""

    def run_job(scenario: str, target: str, *_: Any, **__: Any) -> int:
        (Path(target) / "prism-data-x").mkdir()
        raise Terminated

    patch_target(monkeypatch)
    monkeypatch.setattr(selfcheck, "run_job", run_job)
    monkeypatch.setitem(selfcheck._WRITE, "fio", lambda *_: pytest.fail("fio ran"))

    assert main(["selfcheck", "--target", str(tmp_path), "--json"]) == 143
    assert capsys.readouterr() == ("", "prism: terminated\n")
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("returncode", [0, 1])
def test_selfcheck_tool_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    returncode: int,
) -> None:
    jobs: list[tuple[str, str, Mapping[str, Any], str | None]] = []
    argvs: list[list[str]] = []

    def run_job(
        scenario: str, target: str, params: Mapping[str, Any], *_: Any, **__: Any
    ) -> int:
        size_var = os.environ.get("PRISM_SELFCHECK_FILE_SIZE")
        jobs.append((scenario, target, params, size_var))
        if scenario == "data.write":
            (Path(target) / "prism-data-x").mkdir()
        print(json.dumps({"phases": [phase(2**30)], "writeback_errors": []}))
        return 0

    def run(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        argvs.append(argv)
        if argv[2].startswith("of="):
            Path(argv[2][3:]).touch()
        return subprocess.CompletedProcess(argv, returncode, "", "dd: No space\n")

    def fadvise_dontneed(path: str) -> tuple[int, None]:
        argvs.append(["fadvise", path])
        return 0, None

    # Each dd read starts from a dropped cache, as PRISM's and fio's do.
    monkeypatch.setattr(selfcheck, "fadvise_dontneed", fadvise_dontneed)
    # Every dd writes its 1 GiB in 4 s and reads it in 2 s.
    clock = itertools.cycle([10**9, 5 * 10**9, 6 * 10**9, 8 * 10**9])
    patch_target(monkeypatch)
    monkeypatch.setattr(selfcheck, "run_job", run_job)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(time, "perf_counter_ns", lambda: next(clock))

    code = main(["selfcheck", "--target", str(tmp_path), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert os.listdir(tmp_path) == []
    assert "PRISM_SELFCHECK_FILE_SIZE" not in os.environ
    workdir = Path(argvs[0][2][3:]).parent.parent.parent
    if returncode:
        assert code == 4
        assert doc["error"]["kind"] == "scenario_error"
        assert doc["error"]["message"] == (
            f"dd if=/dev/zero of={workdir}/round-0/dd/selfcheck-dd bs=1M count=1024 "
            "oflag=direct conv=fsync exited 1: dd: No space"
        )
        return
    assert code == 0
    assert [c["dd_bps"] for c in doc["checks"]] == [268435456.0, 536870912.0]
    files = {
        "file_size": [2**30],
        "files_per_rank": 1,
        "block_size": 2**20,
        "pool_bytes": 2**21,
        "io_mode": "direct",
        "duration_s": None,
    }
    fio_jobs = Path(selfcheck.__file__).parent / "fio_jobs"
    prism, fio = f"{workdir}/round-0/prism", f"{workdir}/round-0/fio"
    assert jobs[:4] == [
        ("data.write", prism, {**files, "durability": "fsync", "keep": True}, None),
        (
            "fio.job",
            fio,
            {"job": str(fio_jobs / "selfcheck-write.fio")},
            "1073741824",
        ),
        (
            "data.read",
            prism,
            {**files, "cache": "cold", "dataset_dir": f"{prism}/prism-data-x"},
            None,
        ),
        ("fio.job", fio, {"job": str(fio_jobs / "selfcheck-read.fio")}, "1073741824"),
    ]
    assert len(jobs) == 48
    write = ["bs=1M", "count=1024", "oflag=direct", "conv=fsync"]
    read = ["of=/dev/null", "bs=1M", "iflag=direct"]
    expected: list[list[str]] = []
    for r in range(12):
        dd_file = workdir / f"round-{r}" / "dd" / "selfcheck-dd"
        expected += [["dd", "if=/dev/zero", f"of={dd_file}", *write]]
        expected += [["fadvise", str(dd_file)], ["dd", f"if={dd_file}", *read]]
    assert argvs == expected


def fio_job(name: str) -> configparser.ConfigParser:
    path = Path(selfcheck.__file__).parent / "fio_jobs" / f"{name}.fio"
    parser = configparser.ConfigParser(allow_no_value=True, interpolation=None)
    parser.read_string(path.read_text())
    return parser


@pytest.mark.parametrize(
    ("job", "refill", "scramble", "fallocate"),
    [
        ("selfcheck-write", None, "0", "none"),
        ("fast", "1", None, None),
        ("full", "1", None, None),
        ("tiny", "1", None, None),
    ],
)
def test_packaged_fio_job_writes_like_prism(
    job: str, refill: str | None, scramble: str | None, fallocate: str | None
) -> None:
    parser = fio_job(job)
    job_global = parser["global"]
    assert job_global.get("refill_buffers") == refill
    assert job_global.get("scramble_buffers") == scramble
    assert job_global.get("fallocate") == fallocate
    if job == "selfcheck-write":
        # No section may make fio's data compressible or duplicate again.
        data_keys = (
            "refill_buffers",
            "scramble_buffers",
            "buffer_compress_percentage",
            "dedupe_percentage",
        )
        overrides = {
            (s, k): parser[s][k]
            for s in parser.sections()
            if s != "global"
            for k in data_keys
            if k in parser[s]
        }
        assert (overrides, job_global.get("buffer_compress_percentage")) == ({}, None)


def test_selfcheck_fio_jobs_read_the_written_file() -> None:
    # fio's layout writes data for a read section without create_on_open and for a
    # write section with overwrite=1. Neither may happen here, so the write creates
    # and extends a fresh file inside its timed run, and the read reads that file.
    jobs = {name: fio_job(f"selfcheck-{name}") for name in ("write", "read")}
    layout = {
        (name, s): tuple(job[s].get(k) for k in ("rw", "create_on_open", "overwrite"))
        for name, job in jobs.items()
        for s in job.sections()
    }
    assert layout == {
        ("write", "global"): (None, None, None),
        ("write", "seq-write"): ("write", "1", None),
        ("read", "global"): (None, None, None),
        ("read", "seq-read"): ("read", "1", None),
    }
    files = {
        name: tuple(job["global"].get(k) for k in ("nrfiles", "filename_format"))
        for name, job in jobs.items()
    }
    assert files == dict.fromkeys(jobs, ("1", "../../selfcheck.fio.data"))


@pytest.mark.parametrize(
    ("job", "old", "new", "message"),
    [
        pytest.param(
            "selfcheck-write",
            "create_on_open=1\n",
            "",
            "write: fio differs from PRISM in ['creation']",
            id="fio-file-laid-out-first",
        ),
        pytest.param(
            "selfcheck-write",
            "fsync_on_close=1\n",
            "",
            "write: fio differs from PRISM in ['durability']",
            id="no-fsync",
        ),
        pytest.param(
            "selfcheck-write",
            "scramble_buffers=0\n",
            "refill_buffers=1\n",
            "write: fio differs from PRISM in ['buffer']",
            id="refill-per-write",
        ),
        pytest.param(
            "selfcheck-read",
            "direct=1\n",
            "direct=0\n",
            "read: fio differs from PRISM in ['cache']",
            id="buffered-read",
        ),
        pytest.param(
            "selfcheck-read",
            "bs=1M\n",
            "bs=64k\nrandrepeat=0\n",
            "read: fio differs from PRISM in ['population']",
            id="smaller-requests",
        ),
    ],
)
def test_selfcheck_refuses_unmatched_shapes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    job: str,
    old: str,
    new: str,
    message: str,
) -> None:
    jobs = tmp_path / "jobs"
    shutil.copytree(Path(selfcheck.__file__).parent / "fio_jobs", jobs)
    path = jobs / f"{job}.fio"
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))
    target = tmp_path / "target"
    target.mkdir()
    fake_tools(monkeypatch, target, (1e9, 1e9, 1e9))
    monkeypatch.setattr(selfcheck, "_FIO_JOBS", jobs)
    assert main(["selfcheck", "--target", str(target), "--json"]) == 70
    assert capsys.readouterr().err.endswith(f"UnmatchedShapes: {message}\n")
    assert os.listdir(target) == []


REFUSED = "write: fio differs from PRISM in ['creation']"
REWRITE = {"dataset_dir": "ds", "truncate": False}
OVERWRITE = [("rw=write\n", "rw=write\noverwrite=1\n")]
PREALLOCATED = [("fallocate=none\n", "")]


@pytest.mark.parametrize(
    ("edits", "dataset", "fio_creation", "outcome"),
    [
        pytest.param(
            OVERWRITE,
            REWRITE,
            "before the timed write",
            {**WRITE_SHAPE, "creation": "before the timed write"},
            id="overwrite-rewrite-in-place",
        ),
        pytest.param(
            [("rw=write\n", "rw=write\noverwrite=0x1\n")],
            REWRITE,
            "before the timed write",
            {**WRITE_SHAPE, "creation": "before the timed write"},
            id="overwrite-hex-rewrite-in-place",
        ),
        pytest.param(
            OVERWRITE,
            {"dataset_dir": "ds"},
            "before the timed write",
            REFUSED,
            id="overwrite-truncates-at-open",
        ),
        pytest.param(
            OVERWRITE,
            {"truncate": False},
            "before the timed write",
            REFUSED,
            id="overwrite-new-dataset",
        ),
        pytest.param(
            [],
            REWRITE,
            "created empty before the timed write",
            REFUSED,
            id="no-overwrite-creates-empty",
        ),
        pytest.param(
            PREALLOCATED,
            REWRITE,
            "preallocated before the timed write",
            REFUSED,
            id="no-overwrite-preallocates",
        ),
        # fio reads fallocate up to its first `,` or `:`.
        pytest.param(
            [("fallocate=none\n", "fallocate=none,x\n")],
            REWRITE,
            "created empty before the timed write",
            REFUSED,
            id="no-overwrite-fallocate-comma",
        ),
    ],
)
def test_rewrite_shape_matches_fio_over_laid_out_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    edits: list[tuple[str, str]],
    dataset: dict[str, Any],
    fio_creation: str,
    outcome: dict[str, str] | str,
) -> None:
    """A fio write job without `create_on_open`, with `rw=write` and
    `fallocate=none` as a fio job over files laid out before has them, writes over a
    whole file in place only with `overwrite=1`. Without it fio's layout leaves an
    empty file, or a preallocated one under fio's default `fallocate`. Only a
    `data.write` over a dataset laid out before with `truncate=false` declares the
    in-place shape, and selfcheck refuses every other pair."""
    jobs = tmp_path / "jobs"
    shutil.copytree(Path(selfcheck.__file__).parent / "fio_jobs", jobs)
    path = jobs / "selfcheck-write.fio"
    # The write options of a fio job over files laid out before: rw=write and
    # fallocate=none, without create_on_open.
    text = path.read_text().replace("create_on_open=1\n", "")
    assert (text.count("rw=write\n"), text.count("fallocate=none\n")) == (1, 1)
    for old, new in edits:
        text = text.replace(old, new)
    path.write_text(text)
    monkeypatch.setattr(selfcheck, "_FIO_JOBS", jobs)
    write = selfcheck._prism_write_params
    monkeypatch.setattr(
        selfcheck, "_prism_write_params", lambda size: {**write(size), **dataset}
    )
    got: dict[str, str] | str
    try:
        got = asdict(selfcheck.declared_shapes(2**30)["write"]["prism"])
    except selfcheck.UnmatchedShapes as err:
        got = str(err)
    fio = selfcheck._fio_shape("write", "selfcheck-write.fio", 2**30)
    assert (got, fio.creation) == (outcome, fio_creation)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param("fsync_on_close=1\n", "fsync_on_close=0x1\n", id="fsync-hex"),
        pytest.param("fsync_on_close=1\n", "fsync_on_close=1_0\n", id="fsync-1_0"),
        pytest.param(
            "scramble_buffers=0\n",
            "scramble_buffers=0\nrefill_buffers=00\n",
            id="refill-00",
        ),
        pytest.param("rw=write\n", "rw=write,x\n", id="rw-comma"),
    ],
)
def test_fio_write_shape_reads_options_as_fio_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old: str, new: str
) -> None:
    """selfcheck reads a flag of its fio write job as fio does, by the number that
    leads its value, and its `rw` up to the first `,` or `:`, so with
    `fsync_on_close=0x1` or `1_0` fio still fsyncs before close, with
    `refill_buffers=00` it still fills its buffer once before timing, with
    `rw=write,x` it still creates the file in its timed write, and fio's write
    shape still matches PRISM's."""
    jobs = tmp_path / "jobs"
    shutil.copytree(Path(selfcheck.__file__).parent / "fio_jobs", jobs)
    path = jobs / "selfcheck-write.fio"
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))
    monkeypatch.setattr(selfcheck, "_FIO_JOBS", jobs)

    assert asdict(selfcheck.declared_shapes(2**30)["write"]["fio"]) == WRITE_SHAPE


def test_fio_shape_reads_rw_through_its_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """selfcheck reads the `rw` of its fio write job through its alias
    `readwrite`, as `fio.job` does, so `readwrite=randwrite` declares a timed
    create and random requests."""
    jobs = tmp_path / "jobs"
    shutil.copytree(Path(selfcheck.__file__).parent / "fio_jobs", jobs)
    path = jobs / "selfcheck-write.fio"
    text = path.read_text()
    assert text.count("rw=write\n") == 1
    path.write_text(text.replace("rw=write\n", "readwrite=randwrite\n"))
    monkeypatch.setattr(selfcheck, "_FIO_JOBS", jobs)
    shape = selfcheck._fio_shape("write", "selfcheck-write.fio", 2**30)
    assert (shape.creation, shape.population) == (
        "in the timed write",
        "1073741824 bytes in 1048576-byte random requests",
    )


def _transcript(command: str) -> tuple[str, list[str]]:
    """The console command of docs/guides.md that starts with `command`, whole, and
    the output lines the page shows under it."""
    page = (Path(__file__).resolve().parents[2] / "docs" / "guides.md").read_text()
    rest, *after = page.split(f"\n{command}", 1)[1].splitlines()
    shown = itertools.takewhile(lambda line: not line.startswith(("$ ", "```")), after)
    return command + rest, list(shown)


def test_guides_selfcheck_transcript_has_the_report_keys() -> None:
    """The selfcheck output that docs/guides.md shows has the keys that the report
    holds now, less the ones its jq command deletes, so a row that gains or loses a
    field breaks the example."""
    report = selfcheck.SelfcheckReport(
        "/t", 2**30, (paired("write", [1.0] * 12), paired("read", [1.0] * 12))
    ).to_json()
    command, shown = _transcript("$ jq 'del(.checks[] | ")
    doc = json.loads("\n".join(shown))
    deleted = {n.strip(" .") for n in command.split("| ")[1].split(")")[0].split(",")}
    shape = json.loads(_transcript("$ jq -c '.checks[0].shapes.prism'")[1][0])
    sample = json.loads(_transcript("$ jq -c '.checks[0].sample_detail[:3][]'")[1][0])
    assert (list(doc), [list(c) for c in doc["checks"]], list(shape), list(sample)) == (
        list(report),
        [[k for k in c if k not in deleted] for c in report["checks"]],
        list(report["checks"][0]["shapes"]["prism"]),
        list(report["checks"][0]["sample_detail"][0]),
    )


@pytest.mark.parametrize("call", ["fadvise", "close"])
def test_dd_read_cache_drop_fault_is_an_io_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    call: str,
) -> None:
    """A fadvise or a close that fails as the dd read's file drops its cache is a
    storage error, so the selfcheck fails as `io_error` naming the call."""

    def run_job(scenario: str, target: str, *_: Any, **__: Any) -> int:
        if scenario == "data.write":
            (Path(target) / "prism-data-x").mkdir()
        print(json.dumps({"phases": [phase(2**30)], "writeback_errors": []}))
        return 0

    def run(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if argv[2].startswith("of="):
            Path(argv[2][3:]).touch()
        return subprocess.CompletedProcess(argv, 0, "", "")

    def fadvise_dontneed(path: str) -> tuple[int | Fault, Fault | None]:
        fault = Fault("fadvise" if call == "fadvise" else "close", "EIO", path)
        return (fault, None) if call == "fadvise" else (0, fault)

    clock = itertools.cycle([10**9, 5 * 10**9, 6 * 10**9, 8 * 10**9])
    patch_target(monkeypatch)
    monkeypatch.setattr(selfcheck, "fadvise_dontneed", fadvise_dontneed)
    monkeypatch.setattr(selfcheck, "run_job", run_job)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(time, "perf_counter_ns", lambda: next(clock))

    assert main(["selfcheck", "--target", str(tmp_path), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "io_error"
    assert re.fullmatch(
        rf"dd read: {call} of \S+/selfcheck-dd raised EIO", error["message"]
    )
