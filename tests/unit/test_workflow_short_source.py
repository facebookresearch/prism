# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The plant cuts a tree file after setup while `lstat` and `fstat` in the scenario
module keep its size from before the cut. `workflow.tar`, and `workflow.copy_tree`
with `method=copy_file_range`, finish the op on that file, and verify records the
archive member or the copy as wrong data (`verify_mismatch`), so a clean retry
leaves the plan failed. A read that raises EIO, and a `copy_file_range` call
that returns 0 early while it copies the offload probe's own file or an
`agent.session` workspace file, still fail the run as storage faults."""

import errno
import io
import os
import tarfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from support.planted import run_ranks
from support.workflow_runs import run, run_dir

from prism_bench.plan.evaluate import evaluate
from prism_bench.plan.expand import expand
from prism_bench.plan.model import QualificationPlan
from prism_bench.record import RunRecord
from prism_bench.scenarios import workflow
from prism_bench.scenarios.base import RunContext

SMALL = {"num_files": 10, "total_bytes": 10000, "size_distribution": "fixed"}
VICTIM = "d0000/f00000000"
CUT = 500

needs_copy_file_range = pytest.mark.skipif(
    not hasattr(os, "copy_file_range"), reason="no os.copy_file_range in this Python"
)


class _Job(NamedTuple):
    scenario: type[workflow.TarScenario] | type[workflow.CopyTreeScenario]
    params: dict[str, Any]
    phase: str
    output: str
    cut_bytes: int | None
    whole_bytes: int | None
    cut_at: int = CUT
    file_size: int = 1000


_ONE_EVENT = {**SMALL, "events": 1, "keep": True}
# A 512-byte directory header, ten 1536-byte members, and 1024 bytes of end
# blocks round up to 20480 bytes at tar's 10240-byte record size.
_TAR = _Job(workflow.TarScenario, _ONE_EVENT, "tar", "archive-0.tar", 20480, 20480)
_GZ = _Job(
    workflow.TarScenario,
    {**_ONE_EVENT, "compression": "gz"},
    "tar",
    "archive-0.tar.gz",
    None,
    None,
)
_LARGE_EVENT = {**_ONE_EVENT, "total_bytes": 120000}
_LARGE_TAR = _TAR._replace(
    params=_LARGE_EVENT,
    cut_bytes=133120,
    whole_bytes=133120,
    cut_at=500,
    file_size=12000,
)
_LARGE_GZ = _GZ._replace(
    params={**_LARGE_EVENT, "compression": "gz"}, cut_at=500, file_size=12000
)
_TAR_MEMBERS = {
    1000: [
        ("d0000", 0),
        ("d0000/f00000000", 1000),
        ("d0000/f00000001", 1000),
        ("d0000/f00000002", 1000),
        ("d0000/f00000003", 1000),
        ("d0000/f00000004", 1000),
        ("d0000/f00000005", 1000),
        ("d0000/f00000006", 1000),
        ("d0000/f00000007", 1000),
        ("d0000/f00000008", 1000),
        ("d0000/f00000009", 1000),
    ],
    12000: [
        ("d0000", 0),
        ("d0000/f00000000", 12000),
        ("d0000/f00000001", 12000),
        ("d0000/f00000002", 12000),
        ("d0000/f00000003", 12000),
        ("d0000/f00000004", 12000),
        ("d0000/f00000005", 12000),
        ("d0000/f00000006", 12000),
        ("d0000/f00000007", 12000),
        ("d0000/f00000008", 12000),
        ("d0000/f00000009", 12000),
    ],
}
_COPY = _Job(
    workflow.CopyTreeScenario,
    {**_ONE_EVENT, "method": "copy_file_range"},
    "copy",
    f"copy0/{VICTIM}",
    9500,
    10000,
)
_COPY_CASE = pytest.param(_COPY, marks=needs_copy_file_range, id="copy-file-range")


class _WorkflowOS:
    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)


class _ShortCopy(_WorkflowOS):
    def __init__(self, suffix: str, end: int) -> None:
        self.suffix = suffix
        self.end = end

    def copy_file_range(self, src: int, dst: int, count: int) -> int:
        if os.readlink(f"/proc/self/fd/{src}").endswith(self.suffix):
            left = self.end - os.lseek(src, 0, os.SEEK_CUR)
            if left <= 0:
                return 0
            count = min(count, left)
        return os.copy_file_range(src, dst, count)


class _KeptSize(_WorkflowOS):
    def __init__(self) -> None:
        self.original = b""
        self.before_cut: os.stat_result | None = None
        self.stale_threads: set[threading.Thread] = set()

    def _stat(self, st: os.stat_result) -> os.stat_result:
        old = self.before_cut
        if (
            old is not None
            and threading.current_thread() in self.stale_threads
            and os.path.samestat(st, old)
        ):
            return os.stat_result((*st[:6], old.st_size, *st[7:10]))
        return st

    def lstat(self, path: str) -> os.stat_result:
        return self._stat(os.lstat(path))

    def fstat(self, fd: int) -> os.stat_result:
        return self._stat(os.fstat(fd))


def _after_setup(
    monkeypatch: pytest.MonkeyPatch,
    job: _Job,
    action: Callable[[RunContext, Path], None],
) -> None:
    real_setup = job.scenario.setup

    def setup(self: Any, ctx: RunContext, params: Any) -> None:
        real_setup(self, ctx, params)
        action(ctx, ctx.target / "prism-workflow" / ctx.run_id / "src" / VICTIM)

    monkeypatch.setattr(job.scenario, "setup", setup)


def _cut_source(
    monkeypatch: pytest.MonkeyPatch, job: _Job, stale_rank: int
) -> _KeptSize:
    plant = _KeptSize()

    def cut(ctx: RunContext, victim: Path) -> None:
        if ctx.rank.rank == 0:
            plant.original = victim.read_bytes()
            plant.before_cut = victim.stat()
            os.truncate(victim, job.cut_at)
        if ctx.rank.rank == stale_rank:
            plant.stale_threads.add(threading.current_thread())

    monkeypatch.setattr(workflow, "os", plant)
    _after_setup(monkeypatch, job, cut)
    return plant


def _phases(record: dict[str, Any]) -> list[tuple[str, int, int]]:
    return [(p["name"], p["ops"], p["bytes"]) for p in record["phases"]]


def _phase_bytes(job: _Job, output: Path, cut: bool) -> int:
    expected = job.cut_bytes if cut else job.whole_bytes
    return output.stat().st_size if expected is None else expected


def _mismatch(job: _Job, output: Path) -> str:
    name = f"{output} member {VICTIM}" if job.phase == "tar" else str(output)
    return f"{name} differs from the tree manifest (blake2b)"


def _member(path: Path, name: str = VICTIM) -> tuple[int, bytes]:
    with tarfile.open(path, mode="r:gz" if path.suffix == ".gz" else "r:") as archive:
        member = archive.getmember(name)
        data = archive.extractfile(member)
        assert data is not None
        with data:
            return member.size, data.read()


@pytest.mark.parametrize(
    ("job", "cut"),
    [
        pytest.param(_TAR, True, id="tar-cut"),
        pytest.param(_TAR, False, id="tar-whole"),
        pytest.param(_GZ, True, id="tar-gz-cut"),
        pytest.param(_GZ, False, id="tar-gz-whole"),
        pytest.param(_LARGE_TAR, True, id="tar-large-cut"),
        pytest.param(_LARGE_GZ, True, id="tar-gz-large-cut"),
        pytest.param(
            _COPY, True, marks=needs_copy_file_range, id="copy-file-range-cut"
        ),
        pytest.param(
            _COPY, False, marks=needs_copy_file_range, id="copy-file-range-whole"
        ),
    ],
)
def test_kept_size_of_a_cut_tree_file_is_wrong_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job: _Job, cut: bool
) -> None:
    """Tar pads a cut file's member with zeros up to the size in its header, and the
    copy ends at the call that returns 0, so verify names the member or the copy as
    wrong data. The same job on the whole file passes. An archive keeps every
    member's name and size, and the member after the cut file holds its source's
    bytes."""
    plant = _cut_source(monkeypatch, job, stale_rank=0) if cut else None
    code, record = run(tmp_path, job.scenario.name, job.params)

    root = run_dir(tmp_path, record)
    output = root / "rank0" / job.output
    if plant is not None:
        assert (code, record["status"], record["error"]) == (
            4,
            "failed",
            {
                "kind": "verify_mismatch",
                "message": _mismatch(job, output),
                "rank": 0,
                "capability": None,
            },
        )
        prefix = plant.original[: job.cut_at]
        if job.phase == "tar":
            assert _member(output) == (
                job.file_size,
                prefix + bytes(job.file_size - job.cut_at),
            )
        else:
            assert output.read_bytes() == prefix
    else:
        assert (code, record["status"], record["error"]) == (0, "ok", None)
    assert _phases(record) == [(job.phase, 1, _phase_bytes(job, output, cut))]
    if job.phase == "tar":
        with tarfile.open(output) as archive:
            members = [(member.name, member.size) for member in archive]
            assert members == _TAR_MEMBERS[job.file_size]
        next_member = "d0000/f00000001"
        source = root / "src" / next_member
        assert _member(output, next_member)[1] == source.read_bytes()


@pytest.mark.parametrize(
    "job",
    [pytest.param(_TAR, id="tar"), pytest.param(_GZ, id="tar-gz"), _COPY_CASE],
)
def test_cut_tree_file_fails_a_plan_after_a_clean_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job: _Job
) -> None:
    """A cut file fails the plan's verify check even when a clean retry meets its
    op rate criterion.
    """
    with monkeypatch.context() as m:
        _cut_source(m, job, stale_rank=0)
        code, first = run(tmp_path, job.scenario.name, job.params)
    retry, second = run(tmp_path, job.scenario.name, job.params)

    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "short-source",
            "intent": "judge a cut tree file followed by a clean retry",
            "targets": {"t": str(tmp_path / "target")},
            "jobs": [
                {
                    "name": "tree",
                    "scenario": job.scenario.name,
                    "target": "t",
                    "ranks": 1,
                    "params": job.params,
                }
            ],
            "criteria": [
                {
                    "job": "tree",
                    "phase": job.phase,
                    "metric": "ops_per_s",
                    "op": ">=",
                    "value": 0.001,
                    "unit": "ops/s",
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
        [("ops_per_s", "pass"), ("verify", "fail")],
    )
    verdict = evaluate(plan, records[1:])
    assert (verdict.verdict, [(r.metric, r.verdict) for r in verdict.results]) == (
        "pass",
        [("ops_per_s", "pass")],
    )

    first_output = run_dir(tmp_path, first) / "rank0" / job.output
    second_output = run_dir(tmp_path, second) / "rank0" / job.output
    assert (code, first["status"], first["error"]) == (
        4,
        "failed",
        {
            "kind": "verify_mismatch",
            "message": _mismatch(job, first_output),
            "rank": 0,
            "capability": None,
        },
    )
    assert _phases(first) == [(job.phase, 1, _phase_bytes(job, first_output, True))]
    assert (retry, second["status"], second["error"]) == (0, "ok", None)
    assert _phases(second) == [(job.phase, 1, _phase_bytes(job, second_output, False))]


@pytest.mark.parametrize(
    ("job", "phase"),
    [
        pytest.param(_TAR, ("tar", 2, 40960), id="tar"),
        pytest.param(
            _COPY, ("copy", 2, 19000), marks=needs_copy_file_range, id="copy-file-range"
        ),
    ],
)
def test_cut_tree_file_on_two_ranks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    job: _Job,
    phase: tuple[str, int, int],
) -> None:
    """When only rank 1 keeps the size from before the cut, both ranks finish their
    ops, and the record leads with rank 0's mismatch and notes rank 1's."""
    plant = _cut_source(monkeypatch, job, stale_rank=1)
    codes, record = run_ranks(job.scenario.name, tmp_path, job.params, 2, monkeypatch)

    root = tmp_path / "prism-workflow" / record["run_id"]
    rank0, rank1 = (root / f"rank{i}" / job.output for i in (0, 1))
    assert (codes, record["status"], record["error"]) == (
        [4, 4],
        "failed",
        {
            "kind": "verify_mismatch",
            "message": (
                f"{_mismatch(job, rank0)}; "
                f"rank 1 also failed, verify_mismatch: {_mismatch(job, rank1)}"
            ),
            "rank": 0,
            "capability": None,
        },
    )
    assert _phases(record) == [phase]
    prefix = plant.original[:CUT]
    if job.phase == "tar":
        assert _member(rank0) == (500, prefix)
        assert _member(rank1) == (1000, prefix + bytes(500))
    else:
        assert rank1.read_bytes() == prefix


class _EioReader(io.BufferedReader):
    def read(self, size: int | None = -1, /) -> bytes:
        raise OSError(errno.EIO, "Input/output error")


class _SourceReadError(_WorkflowOS):
    victim: os.stat_result | None = None

    def _is_victim(self, fd: int) -> bool:
        return self.victim is not None and os.path.samestat(os.fstat(fd), self.victim)

    def sendfile(self, dst: int, src: int, offset: int, count: int) -> int:
        if self._is_victim(src):
            raise OSError(errno.EIO, "Input/output error")
        return os.sendfile(dst, src, offset, count)

    def fdopen(self, fd: int, *args: Any, **kwargs: Any) -> Any:
        if self._is_victim(fd):
            return _EioReader(io.FileIO(fd, "rb", closefd=False))
        return os.fdopen(fd, *args, **kwargs)

    def copy_file_range(self, src: int, dst: int, count: int) -> int:
        if self._is_victim(src):
            raise OSError(errno.EIO, "Input/output error")
        return os.copy_file_range(src, dst, count)


@pytest.mark.parametrize(
    ("job", "kind", "message"),
    [
        pytest.param(
            _TAR,
            "io_error",
            "sendfile of {victim} gave [Errno 5] Input/output error",
            id="tar",
        ),
        pytest.param(
            _GZ, "scenario_error", "[Errno 5] Input/output error", id="tar-gz"
        ),
        pytest.param(
            _COPY,
            "io_error",
            "copy_file_range of {victim} gave [Errno 5] Input/output error",
            marks=needs_copy_file_range,
            id="copy-file-range",
        ),
    ],
)
def test_source_read_error_stays_a_storage_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job: _Job, kind: str, message: str
) -> None:
    """EIO while reading a whole source file ends the job without a completed
    phase and keeps the read error in the record.
    """
    fault = _SourceReadError()

    def mark_victim(ctx: RunContext, victim: Path) -> None:
        fault.victim = victim.stat()

    monkeypatch.setattr(workflow, "os", fault)
    _after_setup(monkeypatch, job, mark_victim)
    code, record = run(tmp_path, job.scenario.name, job.params)

    victim = run_dir(tmp_path, record) / "src" / VICTIM
    assert (code, record["status"], _phases(record), record["error"]) == (
        4,
        "failed",
        [],
        {
            "kind": kind,
            "message": message.format(victim=victim),
            "rank": 0,
            "capability": None,
        },
    )


@needs_copy_file_range
def test_offload_probe_that_copies_short_fails_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A short copy of the offload probe file fails setup with the byte counts
    and path of the probe.
    """

    monkeypatch.setattr(workflow, "read_nfs_ops", lambda path: {})
    monkeypatch.setattr(workflow, "os", _ShortCopy("/.prism-offload-probe", 4194304))
    code, record = run(
        tmp_path, "workflow.copy_tree", {**SMALL, "method": "copy_file_range"}
    )

    workdir = tmp_path / "target" / f"prism-{record['run_id']}"
    assert (code, record["status"], _phases(record), record["error"]) == (
        4,
        "failed",
        [],
        {
            "kind": "io_error",
            "message": (
                f"{workdir}/.prism-offload-probe ended after 4194304 of 8388608 bytes"
            ),
            "rank": 0,
            "capability": None,
        },
    )


@needs_copy_file_range
@pytest.mark.parametrize("short", [False, True], ids=["whole", "short"])
@pytest.mark.parametrize("share", ["private", "dir"])
def test_agent_start_copy_that_ends_early_fails_the_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, share: str, short: bool
) -> None:
    """`agent.session` does not judge the workspace as copied. A `copy_file_range`
    call that ends the copy early must fail the startup op.
    """
    if short:
        monkeypatch.setattr(workflow, "os", _ShortCopy(f"/src/{VICTIM}", 2048))
    code, record = run(
        tmp_path,
        "agent.session",
        {
            "num_files": 4,
            "total_bytes": "16KiB",
            "size_distribution": "fixed",
            "duration_s": None,
            "iterations": 1,
            "search_files": 0,
            "edit_files": 4,
            "peer_reads": 0,
            "start_method": "copy_file_range",
            "share": share,
        },
    )

    if short:
        workdir = tmp_path / "target" / "prism-agent" / record["run_id"]
        assert (code, record["status"], _phases(record), record["error"]) == (
            4,
            "failed",
            [],
            {
                "kind": "io_error",
                "message": f"{workdir}/src/{VICTIM} ended after 2048 of 4096 bytes",
                "rank": 0,
                "capability": None,
            },
        )
    else:
        assert (code, record["status"], _phases(record), record["error"]) == (
            0,
            "ok",
            [("startup", 1, 16384), ("steady", 1, 16640)],
            None,
        )
