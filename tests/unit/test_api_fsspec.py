# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The `api` param of `metadata.create`, `metadata.rename`, `metadata.delete`,
`metadata.list`, and `data.read` on a real temporary directory: under `fsspec` each
op calls the fsspec methods the scenario names, inside its span, and does the work
the `posix` path does, a create stays exclusive, a read of the wrong size fails,
`fsync` reaches each file's descriptor, `none` still writes inside the op, O_DIRECT is
refused, a missing fsspec exits 3, a `data.read` stonewall rereads under either api,
and a default run records the params it recorded before `api` existed, plus `api`.
An fsspec rename that fell back to copy and unlink fails the run, and a failed stat
of a file's device and inode fails it as `io_error` in setup and as a verify fault
in verify. A renamed file that is gone after the phase fails the run naming only
the missing entry."""

import contextlib
import errno
import json
import os
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import prism_bench.scenarios.data
import prism_bench.scenarios.metadata
from prism_bench.cli import main
from prism_bench.measure import OpHandle, Recorder
from prism_bench.runner import run_job
from prism_bench.scenarios.api import local_fsspec
from prism_bench.scenarios.base import Check, PhaseSpec, RunContext
from prism_bench.scenarios.data import DataRead, DataReadParams
from prism_bench.scenarios.metadata import (
    CreateParams,
    CreateScenario,
    Layout,
    MutateParams,
    RenameScenario,
)

InOp = Callable[[], bool]


@pytest.fixture
def in_op(monkeypatch: pytest.MonkeyPatch) -> InOp:
    """Track `Recorder.op` spans, and return whether one is open now."""
    open_now = [False]
    op = Recorder.op

    @contextlib.contextmanager
    def tracked(
        self: Recorder, nbytes: int, path: str | None = None
    ) -> Iterator[OpHandle]:
        with op(self, nbytes, path) as handle:
            open_now[0] = True
            try:
                yield handle
            finally:
                open_now[0] = False

    monkeypatch.setattr(Recorder, "op", tracked)
    return lambda: open_now[0]


class CountedFs:
    """`fsspec.filesystem("file")` that counts each call a scenario makes on it,
    keyed by the method, its keyword arguments, and `outside op` for a call that no
    op span holds."""

    def __init__(self, fs: Any, in_op: InOp) -> None:
        self.fs, self.in_op = fs, in_op
        self.calls: Counter[str] = Counter()

    def __getattr__(self, name: str) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            words = [name, *(f"{k}={v}" for k, v in kwargs.items())]
            if not self.in_op():
                words.append("outside op")
            self.calls[" ".join(words)] += 1
            return getattr(self.fs, name)(*args, **kwargs)

        return call


@pytest.fixture
def counted(monkeypatch: pytest.MonkeyPatch, in_op: InOp) -> list[CountedFs]:
    """Make every scenario's `local_fsspec` return a `CountedFs`, and return the list
    of those handed out."""
    handed: list[CountedFs] = []

    def counting() -> CountedFs:
        handed.append(CountedFs(local_fsspec(), in_op))
        return handed[-1]

    for module in (prism_bench.scenarios.metadata, prism_bench.scenarios.data):
        monkeypatch.setattr(module, "local_fsspec", counting)
    return handed


def run(
    tmp_path: Path, scenario: str, params: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    """Run `scenario` on a new target under `tmp_path`, return the exit code and
    record."""
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    code = run_job(scenario, str(target), params, out, environ={})
    [path] = out.glob("*.json")
    return code, json.loads(path.read_text())


CASES = [
    pytest.param(
        "metadata.create",
        {"files_per_rank": 3, "file_size": "4KiB"},
        (3, 12288),
        {"open": 3},
        id="create",
    ),
    pytest.param(
        "metadata.rename", {"files_per_rank": 3}, (3, 0), {"mv": 3}, id="rename"
    ),
    pytest.param(
        "metadata.rename",
        {"files_per_rank": 3, "duration_s": 1e-09},
        (1, 0),
        {"mv": 1},
        id="rename-stonewall",
    ),
    pytest.param(
        "metadata.delete", {"files_per_rank": 3}, (3, 0), {"rm": 3}, id="delete"
    ),
    pytest.param(
        "metadata.list",
        {"files_per_rank": 3, "listings": 2, "stat_entries": True},
        (2, 0),
        {"ls detail=False": 2, "info": 6},
        id="list",
    ),
    pytest.param(
        "data.read",
        {
            "file_size": "8KiB",
            "files_per_rank": 3,
            "block_size": 4096,
            "cache": "as-is",
            "duration_s": None,
        },
        (3, 24576),
        {"open": 3},
        id="read",
    ),
]


@pytest.mark.parametrize(("scenario", "params", "ops_bytes", "calls"), CASES)
@pytest.mark.parametrize("api", ["posix", "fsspec"])
def test_both_apis_do_the_same_work(
    scenario: str,
    params: dict[str, Any],
    ops_bytes: tuple[int, int],
    calls: dict[str, int],
    api: str,
    tmp_path: Path,
    counted: list[CountedFs],
) -> None:
    """Both apis run the same ops over the same bytes and pass the same verify, and
    only `fsspec` loads fsspec, whose methods it calls inside the op spans, once per
    op, or once per listed entry for `info`."""
    code, record = run(tmp_path, scenario, {**params, "api": api})

    [phase] = record["phases"]
    assert (code, record["params"]["api"], (phase["ops"], phase["bytes"])) == (
        0,
        api,
        ops_bytes,
    )
    assert [dict(fs.calls) for fs in counted] == ([calls] if api == "fsspec" else [])


@pytest.mark.parametrize("api", ["posix", "fsspec"])
def test_stonewall_read_rereads_under_either_api(api: str, tmp_path: Path) -> None:
    """One rank reads its one file again and again until a 0.2 s stonewall under
    either api, so it never runs out of reads."""
    params = {"file_size": "4KiB", "files_per_rank": 1, "cache": "as-is"}
    params |= {"durability": "close", "api": api, "duration_s": 0.2}
    code, record = run(tmp_path, "data.read", params)

    [phase] = record["phases"]
    assert (code, phase["stonewall_ns"], phase["exhausted_ranks"]) == (
        0,
        200_000_000,
        0,
    )


@pytest.mark.parametrize("api", ["posix", "fsspec"])
def test_create_that_finds_its_file_fails(
    api: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A create is exclusive under both apis, so a file already in place fails the
    op instead of being truncated."""
    setup = CreateScenario.setup

    def setup_then_plant(
        self: CreateScenario, ctx: RunContext, params: CreateParams
    ) -> None:
        setup(self, ctx, params)
        (ctx.workdir / "rank-00000" / "f0000001").touch()

    monkeypatch.setattr(CreateScenario, "setup", setup_then_plant)

    code, record = run(tmp_path, "metadata.create", {"files_per_rank": 3, "api": api})

    error = record["error"]
    assert (code, error["kind"]) == (4, "scenario_error")
    assert error["message"].endswith("/rank-00000/f0000001'")


@pytest.mark.parametrize(
    ("api", "wrong_bytes", "name"),
    [
        pytest.param("posix", False, "f0000001", id="posix"),
        pytest.param("fsspec", False, "f0000001", id="fsspec"),
        pytest.param("fsspec", False, "f0000000", id="fsspec-first"),
        pytest.param("fsspec", False, "f0000002", id="fsspec-last"),
        pytest.param("fsspec", True, "f0000001", id="fsspec-wrong-bytes"),
    ],
)
def test_rename_that_fell_back_to_copy_fails(
    api: str,
    wrong_bytes: bool,
    name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed rename fails the `posix` phase. Under `fsspec`, `fs.mv` copies the
    file instead, and verify fails the run on the changed device and inode.
    Verify compares every renamed file, the first and the last included.
    Wrong bytes in the copy lead as wrong data, with the fallback as a note."""
    rename, unlink, stat = os.rename, os.unlink, os.stat
    failed: list[tuple[str, int, int]] = []
    copied: list[tuple[int, int]] = []

    def fail_rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        if not failed and os.fsdecode(dst).endswith(f"/rank-00000/{name}.renamed"):
            original = stat(src)
            failed.append((os.fsdecode(src), original.st_dev, original.st_ino))
            raise OSError(errno.EIO, os.strerror(errno.EIO), src)
        rename(src, dst, *args, **kwargs)

    def capture_copy(path: Any, *args: Any, **kwargs: Any) -> None:
        if failed and path == failed[0][0] and not copied:
            dst = f"{path}.renamed"
            if os.path.exists(dst):
                entry = stat(dst)
                copied.append((entry.st_dev, entry.st_ino))
                if wrong_bytes:
                    with open(dst, "r+b") as copy:
                        first_byte = copy.read(1)
                        copy.seek(0)
                        copy.write(bytes([first_byte[0] ^ 0xFF]))
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "rename", fail_rename)
    monkeypatch.setattr(os, "unlink", capture_copy)

    params = {"files_per_rank": 3, "api": api}
    if wrong_bytes:
        params["file_size"] = "4KiB"
    code, record = run(tmp_path, "metadata.rename", params)

    [(src, src_dev, src_ino)] = failed
    if api == "fsspec":
        dst = f"{src}.renamed"
        [(dst_dev, dst_ino)] = copied
        kind = "io_error"
        message = (
            f"rename of {src} to {dst} fell back to copy and unlink: "
            f"{src} was device {src_dev} inode {src_ino} and "
            f"{dst} is device {dst_dev} inode {dst_ino}"
        )
        if wrong_bytes:
            kind = "verify_mismatch"
            message = (
                f"{dst} differs from the seeded payload; rank 0 also failed, "
                f"io_error: {message}"
            )
        assert [(p["name"], p["ops"]) for p in record["phases"]] == [("rename", 3)]
    else:
        kind = "scenario_error"
        message = f"[Errno 5] Input/output error: '{src}'"
        assert (record["phases"], copied) == ([], [])
    assert (code, record["status"]) == (4, "failed")
    assert record["error"] == {
        "kind": kind,
        "message": message,
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize(
    ("api", "stage", "code"),
    [
        pytest.param("fsspec", "setup", "EIO", id="fsspec-setup"),
        pytest.param("fsspec", "verify", "EIO", id="fsspec-verify"),
        pytest.param("fsspec", "second", "EIO", id="fsspec-second-EIO"),
        pytest.param("fsspec", "second", "ENOENT", id="fsspec-second-ENOENT"),
        pytest.param("posix", "setup", "EIO", id="posix-setup"),
    ],
)
def test_rename_identity_stat_fault(
    api: str, stage: str, code: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed stat of a file's device and inode is `io_error` in setup.
    In verify, a failed stat of a renamed file's size leaves the file unchecked.
    Verify skips its second stat, so the fault counts once. A failed second stat
    counts as one verify fault, including ENOENT, and the file still counts as checked.
    Under `posix` setup makes no such stat, so the run passes."""
    stat = os.stat
    active = False
    stat_calls = 0
    fault_path = ""
    suffix = "/rank-00000/f0000001" + ("" if stage == "setup" else ".renamed")
    errnum = getattr(errno, code)

    def fail_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        nonlocal fault_path, stat_calls
        if active and not isinstance(path, int) and os.fsdecode(path).endswith(suffix):
            stat_calls += 1
            if stage != "second" or stat_calls == 2:
                fault_path = os.fsdecode(path)
                raise OSError(errnum, os.strerror(errnum), path)
        return stat(path, *args, **kwargs)

    if stage == "setup":
        setup = RenameScenario.setup

        def arm_during_setup(
            self: RenameScenario, ctx: RunContext, params: MutateParams
        ) -> None:
            nonlocal active
            active = True
            try:
                setup(self, ctx, params)
            finally:
                active = False

        monkeypatch.setattr(RenameScenario, "setup", arm_during_setup)
    else:
        run_phase = RenameScenario.run_phase

        def arm_after_phase(
            self: RenameScenario,
            phase: PhaseSpec,
            ctx: RunContext,
            params: MutateParams,
            rec: Recorder,
        ) -> None:
            nonlocal active
            run_phase(self, phase, ctx, params, rec)
            active = True

        monkeypatch.setattr(RenameScenario, "run_phase", arm_after_phase)
    monkeypatch.setattr(os, "stat", fail_stat)

    exit_code, record = run(
        tmp_path, "metadata.rename", {"files_per_rank": 3, "api": api}
    )

    if api == "posix":
        assert (exit_code, record["status"], record["error"], fault_path) == (
            0,
            "ok",
            None,
            "",
        )
        assert [(p["name"], p["ops"]) for p in record["phases"]] == [("rename", 3)]
        return
    assert (exit_code, record["status"]) == (4, "failed")
    if stage == "setup":
        kind = "io_error"
        message = f"stat of {fault_path} raised EIO"
    else:
        assert [(p["name"], p["ops"]) for p in record["phases"]] == [("rename", 3)]
        kind = "scenario_error"
        checked = 3 if stage == "second" else 2
        message = (
            f"verify faults: stat {code} 1, first verify: stat of {fault_path} "
            f"raised {code}; {checked} of 3 files checked"
        )
    assert record["error"] == {
        "kind": kind,
        "message": message,
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize("layout", ("per_rank", "shared"))
@pytest.mark.parametrize("api", ("posix", "fsspec"))
def test_rename_of_a_lost_file_names_only_the_missing_entry(
    api: str, layout: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under either api and layout, a renamed file that is gone after the phase fails
    the run with `verify_mismatch` naming only the missing entry. Verify stats a
    renamed file again only after it reads the file's size."""
    run_phase = RenameScenario.run_phase

    def run_phase_then_unlink(
        self: RenameScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        params: MutateParams,
        rec: Recorder,
    ) -> None:
        run_phase(self, phase, ctx, params, rec)
        os.unlink(Layout.of(ctx, params.layout).path(1) + ".renamed")

    monkeypatch.setattr(RenameScenario, "run_phase", run_phase_then_unlink)

    params = {"files_per_rank": 3, "file_size": "4KiB", "api": api, "layout": layout}
    code, record = run(tmp_path, "metadata.rename", params)

    directory, name = (
        ("rank-00000", "f0000001")
        if layout == "per_rank"
        else ("shared", "r00000-f0000001")
    )
    d = tmp_path / "target" / f"prism-{record['run_id']}" / directory
    assert (code, record["status"]) == (4, "failed")
    assert [(p["name"], p["ops"]) for p in record["phases"]] == [("rename", 3)]
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": (
            f"expected 3 entries in {d}: 1 missing ['{name}.renamed'], 0 unexpected []"
        ),
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize("size", [4096, 12288, 8192], ids=["short", "long", "same"])
@pytest.mark.parametrize("api", ["posix", "fsspec"])
def test_read_of_another_size_fails(
    api: str, size: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_op: InOp
) -> None:
    """Under both apis, a file cut short or grown after setup fails its read as
    wrong data with a check outside the op followed by the verify check, and an
    unchanged file has only the verify check."""
    setup = DataRead.setup
    check: Callable[..., Check] = RunContext.check
    checks: list[tuple[str, bool]] = []

    def setup_then_resize(
        self: DataRead, ctx: RunContext, params: DataReadParams
    ) -> None:
        setup(self, ctx, params)
        [(path, _)] = self._reads[8192]
        os.truncate(path, size)

    def track_check(self: RunContext, stage: str, *args: Any, **kwargs: Any) -> Check:
        checks.append((stage, in_op()))
        return check(self, stage, *args, **kwargs)

    monkeypatch.setattr(DataRead, "setup", setup_then_resize)
    monkeypatch.setattr(RunContext, "check", track_check)
    params = {
        "file_size": "8KiB",
        "block_size": "4KiB",
        "files_per_rank": 1,
        "duration_s": None,
    }

    code, record = run(tmp_path, "data.read", {**params, "cache": "as-is", "api": api})

    if size == 8192:
        assert (code, record["error"]) == (0, None)
        assert checks == [("verify", False)]
    else:
        assert code == 4
        path = (
            tmp_path / "target" / f"prism-data-{record['run_id']}" / "d0/f0-s8192.bin"
        )
        assert record["error"] == {
            "kind": "verify_mismatch",
            "message": f"{path} gave {size} of 8192 bytes",
            "rank": 0,
            "capability": None,
        }
        assert checks == [("read-8192", False), ("verify", False)]


def test_fsspec_create_fsyncs_each_file_descriptor_inside_its_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_op: InOp
) -> None:
    synced: list[tuple[str, bool]] = []
    fsync = os.fsync

    def named_fsync(fd: int) -> None:
        synced.append((os.path.basename(os.readlink(f"/proc/self/fd/{fd}")), in_op()))
        fsync(fd)

    monkeypatch.setattr(os, "fsync", named_fsync)
    params = {"files_per_rank": 3, "file_size": "4KiB", "durability": "fsync"}

    code, _ = run(tmp_path, "metadata.create", {**params, "api": "fsspec"})

    # Writing the record fsyncs more files after the run.
    assert (code, synced[:3]) == (
        0,
        [("f0000000", True), ("f0000001", True), ("f0000002", True)],
    )


def open_paths() -> set[str]:
    """Return the paths of this process's open fds."""
    paths = set()
    for fd in os.listdir("/proc/self/fd"):
        # The fd that listed the directory is closed by now.
        with contextlib.suppress(FileNotFoundError):
            paths.add(os.readlink(f"/proc/self/fd/{fd}"))
    return paths


def test_fsspec_create_without_close_still_writes_inside_the_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `durability=none` each file holds its bytes when the op ends, and stays
    open until the end of the phase."""
    seen: list[tuple[list[int], int]] = []
    defer_call = RunContext.defer_call

    def observed_defer_call(self: RunContext, fn: Callable[[], None]) -> None:
        files = sorted(self.workdir.rglob("f*"))
        open_files = len({os.path.realpath(f) for f in files} & open_paths())
        seen.append(([f.stat().st_size for f in files], open_files))
        defer_call(self, fn)

    monkeypatch.setattr(RunContext, "defer_call", observed_defer_call)
    params = {"files_per_rank": 2, "file_size": "4KiB", "durability": "none"}

    code, _ = run(tmp_path, "metadata.create", {**params, "api": "fsspec"})

    assert (code, seen) == (0, [([4096], 1), ([4096, 4096], 2)])


@pytest.mark.parametrize(("scenario", "params", "ops_bytes", "calls"), CASES)
def test_missing_fsspec_exits_3(
    scenario: str,
    params: dict[str, Any],
    ops_bytes: tuple[int, int],
    calls: dict[str, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The run exits 3 with the rank's error, and stderr holds only that error and
    the stage lines, so the teardown that follows the failed setup raises nothing."""
    monkeypatch.setitem(sys.modules, "fsspec", None)

    code, record = run(tmp_path, scenario, {**params, "api": "fsspec"})

    err = capsys.readouterr().err.splitlines()
    message = (
        "requirement fsspec is not met: run pip install '.[fsspec]' from the "
        "repository root, or set install.python to a Python that has fsspec"
    )
    assert (
        code,
        record["error"],
        [e for e in err if not e.startswith("prism: rank")],
    ) == (
        3,
        {
            "kind": "missing_dependency",
            "message": message,
            "rank": 0,
            "capability": None,
        },
        [f"prism: error: {message}"],
    )


def test_fsspec_refuses_o_direct(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sets = ["--set", "api=fsspec", "--set", "io_mode=direct"]

    args = ["--target", str(tmp_path), "--out", str(tmp_path / "out"), *sets]

    code = main(["run", "data.read", *args, "--json"])

    error = json.loads(capsys.readouterr().out)["error"]
    assert (code, error["kind"]) == (2, "validation")
    assert error["message"].endswith("api=fsspec needs io_mode=buffered")


@pytest.mark.parametrize(
    ("scenario", "params", "before"),
    [
        pytest.param(
            "metadata.create",
            {"files_per_rank": 3, "file_size": "4KiB"},
            {
                "durability": "close",
                "duration_s": None,
                "file_size": 4096,
                "files_per_rank": 3,
                "fsync_dir": False,
                "layout": "per_rank",
            },
            id="create",
        ),
        pytest.param(
            "metadata.rename",
            {"files_per_rank": 3},
            {
                "duration_s": None,
                "file_size": 0,
                "files_per_rank": 3,
                "fsync_dir": False,
                "layout": "per_rank",
            },
            id="rename",
        ),
        pytest.param(
            "metadata.list",
            {"files_per_rank": 3, "listings": 10},
            {
                "duration_s": 300.0,
                "fanout": 4,
                "file_size": 0,
                "files_per_rank": 3,
                "layout": "per_rank",
                "listings": 10,
                "stat_entries": False,
                "tree_depth": 0,
                "scan_rate": None,
                "entries_per_dir": None,
                "dirs": None,
                "fresh": False,
                "dataset_dir": None,
            },
            id="list",
        ),
        pytest.param(
            "metadata.delete",
            {"files_per_rank": 3},
            {
                "duration_s": None,
                "file_size": 0,
                "files_per_rank": 3,
                "fsync_dir": False,
                "layout": "per_rank",
            },
            id="delete",
        ),
        pytest.param(
            "data.read",
            {
                "file_size": "4KiB",
                "files_per_rank": 1,
                "cache": "as-is",
                "duration_s": None,
            },
            {
                "access": "sequential",
                "assign": "global",
                "block_size": 1048576,
                "cache": "as-is",
                "dataset_dir": None,
                "dir_files": None,
                "durability": "fsync",
                "duration_s": None,
                "file_size": [4096],
                "files_per_rank": 1,
                "hot": False,
                "io_mode": "buffered",
                "keep": False,
                "layout": "per_rank",
                "list": False,
                "node_sweep": None,
                "order": "index",
                "pool_bytes": None,
                "range_bytes": None,
                "read_fraction": 1.0,
                "read_peer": 0,
                "seed": 0,
                "verify": "sample",
            },
            id="read",
        ),
    ],
)
def test_default_run_records_its_old_params_plus_api(
    scenario: str, params: dict[str, Any], before: dict[str, Any], tmp_path: Path
) -> None:
    """`before` is the record's `params` from the commit before `api` existed, plus
    `dir_files`, `verify`, `assign`, `list`, `read_fraction`, `access`, and
    `range_bytes`, which data.read gained later, the scan params, which
    metadata.list gained later, and the `duration_s` default of 300 s, which
    metadata.list gained later."""
    code, record = run(tmp_path, scenario, params)

    assert (code, record["params"]) == (0, {**before, "api": "posix"})
