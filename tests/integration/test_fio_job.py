# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The packaged `fast` fio job, cut to 2 s sections after a 3 s ramp on 8 MiB files,
run by a real fio on a loop-mounted ext4 bed, records each phase as at least 2 s and
under 5 s, so the ramp stays out of the phase, and a job whose json+ holds a raw tab
and whose output file holds a parse warning runs, with its raw output keeping both.
A section bound kills a job that blocks in its prerun, and a run whose fio main
process is killed ends while its job writes, each leaving no process of the run.
A flipped byte between a write and a read is wrong data on either fio exit path.
Each skips without fio on PATH."""

import json
import os
import shutil
import signal
import threading
import time
from pathlib import Path

import pytest
from support.fio_processes import kill_live_fio_processes, live_fio_processes

from prism_bench.errors import ScenarioError
from prism_bench.measure import Recorder
from prism_bench.runner import run_job
from prism_bench.scenarios.base import PhaseSpec, RunContext
from prism_bench.scenarios.fio import FioJob, FioParams, read_job

pytestmark = pytest.mark.integration


@pytest.mark.skipif(shutil.which("fio") is None, reason="needs fio on PATH")
def test_fast_job_phase_leaves_out_its_ramp(ext4: Path, tmp_path: Path) -> None:
    text = read_job("fast")[0].read_text()
    for old, new in [
        ("size=8G", "size=8M"),
        ("ramp_time=30s", "ramp_time=3s"),
        ("runtime=300", "runtime=2"),
    ]:
        assert text.count(f"\n{old}\n") == 1
        text = text.replace(f"\n{old}\n", f"\n{new}\n")
    job = tmp_path / "fast-2s.fio"
    job.write_text(text)
    out = tmp_path / "out"
    assert run_job("fio.job", str(ext4), {"job": str(job)}, out, environ={}) == 0
    [record] = [json.loads(p.read_text()) for p in out.glob("*.json")]
    walls = {p["name"]: p["wall_ns"] for p in record["phases"]}
    assert walls.keys() == {"read-throughput", "write-throughput"}
    assert all(2 * 10**9 <= ns < 5 * 10**9 for ns in walls.values()), walls


@pytest.mark.skipif(shutil.which("fio") is None, reason="needs fio on PATH")
def test_raw_tab_and_parse_warning_leave_the_run_ok(tmp_path: Path) -> None:
    """fio writes the tab of `description=a<TAB>b` unescaped into its json+, and the
    warning of `end_fsync=0,2`, a bool part above 1 of an option PRISM does not
    read, into its output file ahead of the JSON (fio 3.41)."""
    target = tmp_path / "target"
    target.mkdir()
    job = tmp_path / "tab.fio"
    job.write_text("[w]\nrw=write\nsize=64m\nbs=4k\ndescription=a\tb\nend_fsync=0,2\n")
    out = tmp_path / "out"
    assert run_job("fio.job", str(target), {"job": str(job)}, out, environ={}) == 0
    [record] = [json.loads(p.read_text()) for p in out.glob("*.json")]
    assert record["status"] == "ok"
    raw = json.loads((out / f"{record['run_id']}-fio" / "r0-w.json").read_text())
    assert raw["jobs"][0]["job options"]["description"] == "a\tb"
    assert raw["prism_text"] == ["max value out of range: 2 (1 max)"]


@pytest.mark.skipif(shutil.which("fio") is None, reason="needs fio on PATH")
@pytest.mark.parametrize(
    ("verify_line", "continue_on_error", "flip", "exit_code", "status", "phases"),
    [
        pytest.param("verify=crc32c", True, True, 4, "failed", ["w", "r"], id="i1"),
        pytest.param("verify=crc32c", False, True, 4, "failed", ["w"], id="i2"),
        pytest.param("verify=crc32c", True, False, 0, "ok", ["w", "r"], id="i3"),
        pytest.param(
            "verify_pattern=0xff", True, True, 4, "failed", ["w", "r"], id="i4"
        ),
    ],
)
def test_fio_verify_failure_is_wrong_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    verify_line: str,
    continue_on_error: bool,
    flip: bool,
    exit_code: int,
    status: str,
    phases: list[str],
) -> None:
    """A byte flipped between sections w and r, which fio finds with crc32c or
    `verify_pattern`, leads the record as verify_mismatch whether fio continues
    past it or exits 1.
    fio writes its verify state file into its working directory, so the test runs
    from tmp_path."""
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "target"
    target.mkdir()
    job = tmp_path / "verify.fio"
    text = (
        "[global]\nioengine=psync\nbs=4k\nsize=16m\nfilename_format=data.bin\n"
        f"{verify_line}\n\n[w]\nrw=write\n\n[r]\nrw=read\n"
    )
    if continue_on_error:
        text += "continue_on_error=verify\n"
    job.write_text(text)

    run_phase = FioJob.run_phase

    def run_and_flip(
        self: FioJob,
        phase: PhaseSpec,
        ctx: RunContext,
        params: FioParams,
        rec: Recorder,
    ) -> None:
        run_phase(self, phase, ctx, params, rec)
        if flip and phase.name == "w":
            fd = os.open(self._dir / "data.bin", os.O_RDWR)
            try:
                [byte] = os.pread(fd, 1, 2500)
                assert os.pwrite(fd, bytes([byte ^ 1]), 2500) == 1
            finally:
                os.close(fd)

    monkeypatch.setattr(FioJob, "run_phase", run_and_flip)
    out = tmp_path / "out"
    code = run_job("fio.job", str(target), {"job": str(job)}, out, environ={})
    [record] = [json.loads(p.read_text()) for p in out.glob("*.json")]
    assert (code, record["status"]) == (exit_code, status)
    assert [phase["name"] for phase in record["phases"]] == phases
    error = record["error"]
    if not flip:
        assert error is None
    else:
        assert error["kind"] == "verify_mismatch"
        if continue_on_error:
            assert error["message"] == (
                "fio --section=r job 0 failed its verify: "
                "error EILSEQ, first_error EILSEQ, total_err 1"
            )
        else:
            assert error["message"].startswith(
                "fio --section=r job 0 failed its verify: error EILSEQ; "
                "rank 0 also failed, scenario_error: fio --section=r exited 1: "
            )
            assert error["message"].endswith(
                "; rank 0 keeps fio's output file beside the record, as prism_output "
                "in this rank's raw output of phase r"
            )


@pytest.mark.skipif(shutil.which("fio") is None, reason="needs fio on PATH")
def test_bound_kills_a_blocked_job_in_its_own_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fio runs the prerun as `sleep 60 > w.prerun.txt 2>&1` (fio 3.41 backend.c
    `exec_string`), so `w.prerun.txt` shows that the job reached its prerun before
    the 5 s bound fired."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAKE_FIO_MARK", str(tmp_path))
    marker = os.fsencode(f"FAKE_FIO_MARK={tmp_path}")
    job = FioJob()
    job._fio = "fio"

    try:
        with pytest.raises(
            ScenarioError, match=r"^fio --name=w did not exit within 5 s"
        ):
            job._run(
                "--name=w",
                "--rw=write",
                "--size=1M",
                "--exec_prerun=sleep 60",
                f"--directory={tmp_path}",
                f"--output={tmp_path}/out.json",
                "--output-format=json+",
                bound_ns=5 * 10**9,
            )
        assert (tmp_path / "w.prerun.txt").exists()
        assert live_fio_processes(marker) == []
    finally:
        kill_live_fio_processes(marker)


@pytest.mark.skipif(shutil.which("fio") is None, reason="needs fio on PATH")
def test_jobs_that_outlive_a_killed_fio_end_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SIGKILL of fio's main process reaches none of its children, so fio's job
    process keeps writing after the test kills that process. The job's session of
    its own matters only to a kill of fio's process group."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAKE_FIO_MARK", str(tmp_path))
    marker = os.fsencode(f"FAKE_FIO_MARK={tmp_path}")
    job = FioJob()
    job._fio = "fio"
    errors: list[ScenarioError] = []

    def run() -> None:
        try:
            job._run(
                "--name=w",
                "--rw=write",
                "--bs=64k",
                "--size=4M",
                "--time_based",
                "--runtime=60",
                f"--directory={tmp_path}",
                f"--output={tmp_path}/out.json",
                "--output-format=json+",
            )
        except ScenarioError as err:
            errors.append(err)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        deadline = time.monotonic() + 20
        pids = live_fio_processes(marker)
        while len(pids) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
            pids = live_fio_processes(marker)
        assert len(pids) == 2
        parents = {}
        for pid in pids:
            stat = Path(f"/proc/{pid}/stat").read_bytes()
            parents[pid] = int(stat.rsplit(b") ", 1)[1].split()[1])
        [main] = [pid for pid, parent in parents.items() if parent == os.getpid()]
        os.kill(main, signal.SIGKILL)
        worker.join(20)
        assert not worker.is_alive()
        [error] = errors
        assert error.message == "fio --name=w did not wait for its jobs to exit"
        assert live_fio_processes(marker) == []
    finally:
        kill_live_fio_processes(marker)
