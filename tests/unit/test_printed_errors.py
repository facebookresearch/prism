# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Check the errors and tracebacks that ranks print when a scenario fails."""

import errno
import json
import logging
from pathlib import Path
from typing import ClassVar

import pytest
from support.custody import said
from support.ranks import run_thread_ranks

from prism_bench import cli
from prism_bench.errors import IoError
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import WorkloadInfo
from prism_bench.runner import run_job
from prism_bench.scenarios import REGISTRY
from prism_bench.scenarios.base import ParamsBase, PhaseSpec, Requirement, RunContext
from prism_bench.storage.cache import CachePolicy


class TeardownOSErrorScenario:
    """Run one op and raise a raw `OSError` in teardown on every rank."""

    name: ClassVar[str] = "test.teardown_os_error"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one empty span",
        synchronized=False,
        param_scale={},
    )
    Params: ClassVar[type[ParamsBase]] = ParamsBase
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("op", SpanKind.MEASURED, CachePolicy.AS_IS, 1)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        raise OSError(errno.ENOTEMPTY, "planted ENOTEMPTY", f"d{ctx.rank.rank}")


class PhaseAndTeardownOSErrorScenario(TeardownOSErrorScenario):
    """Raise a raw `OSError` in both the measured op and teardown on every rank."""

    name: ClassVar[str] = "test.phase_and_teardown_os_error"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            raise OSError(errno.EIO, "planted EIO", f"r{ctx.rank.rank}")


class OneTeardownIoErrorScenario(TeardownOSErrorScenario):
    """Raise an `IoError` in teardown on rank 1 only."""

    name: ClassVar[str] = "test.one_teardown_io_error"

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 1:
            raise IoError("cannot remove d1: planted")


def _run_ranks(tmp_path: Path, scenario: str, world_size: int) -> dict[int, int]:
    def rank_main(rank: int, rdzv: str) -> int:
        return run_job(
            scenario,
            str(tmp_path),
            {},
            tmp_path / "out",
            environ={
                "PRISM_RANK": str(rank),
                "PRISM_WORLD_SIZE": str(world_size),
                "PRISM_LOCAL_RANK": str(rank),
                "PRISM_LOCAL_WORLD_SIZE": str(world_size),
                "PRISM_RDZV": rdzv,
            },
        )

    return run_thread_ranks(world_size, rank_main)


PHASE_ERROR = (
    f"[Errno {errno.EIO}] planted EIO: 'r0'"
    f"; rank 1 also failed, scenario_error: [Errno {errno.EIO}] planted EIO: 'r1'"
    f"; rank 2 also failed, scenario_error: [Errno {errno.EIO}] planted EIO: 'r2'"
    f"; rank 3 also failed, scenario_error: [Errno {errno.EIO}] planted EIO: 'r3'"
    "; 2 more failed otherwise"
)
TEARDOWN_ERROR = (
    f"[Errno {errno.ENOTEMPTY}] planted ENOTEMPTY: 'd0'"
    f"; rank 1 also failed, scenario_error: [Errno {errno.ENOTEMPTY}] planted ENOTEMPTY: 'd1'"
    f"; rank 2 also failed, scenario_error: [Errno {errno.ENOTEMPTY}] planted ENOTEMPTY: 'd2'"
    f"; rank 3 also failed, scenario_error: [Errno {errno.ENOTEMPTY}] planted ENOTEMPTY: 'd3'"
    "; 2 more failed otherwise"
)


@pytest.mark.parametrize(
    ("cls", "record_message", "printed_message"),
    [
        pytest.param(
            PhaseAndTeardownOSErrorScenario,
            PHASE_ERROR
            + (
                "; rank 0 also failed, scenario_error: "
                f"[Errno {errno.ENOTEMPTY}] planted ENOTEMPTY: 'd0'"
                "; rank 1 also failed, scenario_error: "
                f"[Errno {errno.ENOTEMPTY}] planted ENOTEMPTY: 'd1'"
                "; rank 2 also failed, scenario_error: "
                f"[Errno {errno.ENOTEMPTY}] planted ENOTEMPTY: 'd2'"
                "; rank 3 also failed, scenario_error: "
                f"[Errno {errno.ENOTEMPTY}] planted ENOTEMPTY: 'd3'"
                "; rank 4 also failed, scenario_error: "
                f"[Errno {errno.ENOTEMPTY}] planted ENOTEMPTY: 'd4'"
                "; rank 5 also failed, scenario_error: "
                f"[Errno {errno.ENOTEMPTY}] planted ENOTEMPTY: 'd5'"
            ),
            f"{PHASE_ERROR}; and 6 more failed (scenario_error)",
            id="teardown-after-a-failed-phase",
        ),
        pytest.param(
            TeardownOSErrorScenario,
            TEARDOWN_ERROR,
            TEARDOWN_ERROR,
            id="teardown-only",
        ),
    ],
)
def test_every_rank_names_three_failures_and_counts_the_rest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    cls: type[TeardownOSErrorScenario],
    record_message: str,
    printed_message: str,
) -> None:
    """When all six ranks fail, the record keeps the agreed error in full. Each
    rank names the first three other failures, counts the rest, and prints no
    traceback at the default log level, warning. The test sets that level, since
    an earlier `prism` command in this process may have left the root logger at
    another."""
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    caplog.set_level(logging.WARNING)

    assert _run_ranks(tmp_path, cls.name, 6) == dict.fromkeys(range(6), 4)
    [path] = (tmp_path / "out").glob("*.json")
    assert json.loads(path.read_text())["error"] == {
        "kind": "scenario_error",
        "message": record_message,
        "rank": 0,
        "capability": None,
    }
    err = capsys.readouterr().err
    assert said(err) == [printed_message] * 6
    assert "Traceback" not in err


def test_one_failed_rank_prints_its_error_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rank 1 alone fails in teardown and leads the record. Every rank exits 4
    and prints rank 1's whole error."""
    cls = OneTeardownIoErrorScenario
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")

    assert _run_ranks(tmp_path, cls.name, 3) == {0: 4, 1: 4, 2: 4}
    [path] = (tmp_path / "out").glob("*.json")
    assert json.loads(path.read_text())["error"] == {
        "kind": "io_error",
        "message": "cannot remove d1: planted",
        "rank": 1,
        "capability": None,
    }
    assert said(capsys.readouterr().err) == ["cannot remove d1: planted"] * 3


def test_a_scenario_os_error_prints_its_traceback_only_under_debug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A teardown `OSError` prints its error line at the default log level.
    Its traceback prints only under `--log-level debug`, not under `info`."""
    cls = TeardownOSErrorScenario
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    options = ["--target", str(tmp_path), "--out", str(tmp_path / "out")]
    args = ["run", cls.name, *options]
    root = logging.getLogger()
    level = root.level
    monkeypatch.setattr(root, "handlers", [])

    try:
        assert cli.main(args) == 4
        err = capsys.readouterr().err
        assert (
            f"prism: error: [Errno {errno.ENOTEMPTY}] planted ENOTEMPTY: 'd0'"
            in err.splitlines()
        )
        assert "Traceback" not in err

        assert cli.main(["--log-level", "info", *args]) == 4
        assert "Traceback" not in capsys.readouterr().err

        assert cli.main(["--log-level", "debug", *args]) == 4
        assert "Traceback (most recent call last):" in capsys.readouterr().err
    finally:
        root.setLevel(level)
