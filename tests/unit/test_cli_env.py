# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism env` in process: its eight blocks, calibration at one and two ranks, and
the launcher environments it rejects with exit 2."""

from __future__ import annotations

import json
import os
import platform
import threading
from pathlib import Path

import pytest
from support.ranks import HANG_S, free_port
from test_capabilities import fail_tmpfile_close

import prism_bench.cli
import prism_bench.storage.clientstats
import prism_bench.toolchain
from prism_bench.cli import main
from prism_bench.clock import MonotonicClock
from prism_bench.dist.calibrate import calibrate
from prism_bench.dist.comm import TcpHubComm
from prism_bench.record import TimingInfo

LOCAL = {
    "rank": 0,
    "world_size": 1,
    "local_rank": 0,
    "local_world_size": 1,
    "node_rank": 0,
    "num_nodes": 1,
    "launcher": "local",
    "rdzv": None,
    "job_id": None,
    "job_token": None,
}


@pytest.fixture(autouse=True)
def cleared_env(empty_path: None, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in set(os.environ) - {"PATH"}:
        monkeypatch.delenv(name)


def setenv(monkeypatch: pytest.MonkeyPatch, environ: str) -> None:
    """Set each `NAME=value` of `environ`. A later pair overrides an earlier one, as
    in `env A=1 A=2`."""
    for pair in environ.split():
        monkeypatch.setenv(*pair.split("=", 1))


def test_env_json_local(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["env", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert sorted(doc) == [
        "client",
        "context",
        "host",
        "requirements",
        "target",
        "timing",
        "tool",
        "toolchain",
    ]
    assert (doc["context"], doc["timing"], doc["target"]) == (LOCAL, None, None)
    assert sorted(doc["host"]) == ["cpu_count", "hostname", "python"]


def test_env_prints_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The kernel release and each filesystem client module that `/sys/module`
    shows, here an `nfs` module with a version file and no srcversion."""
    version = tmp_path / "sys/module/nfs/version"
    version.parent.mkdir(parents=True)
    version.write_text("1.2.0\n")
    monkeypatch.setattr(prism_bench.storage.clientstats, "ROOT", tmp_path)

    assert main(["env", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["client"] == {
        "kernel": platform.release(),
        "modules": {"nfs": {"version": "1.2.0", "srcversion": None}},
    }


def test_env_prints_toolchain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every tool of `ENV_TOOLS`, in name order, found or not on this PATH. `sh` is
    a script here, because the host's /bin/sh may reject `--version`."""
    git, sh = tmp_path / "git", tmp_path / "sh"
    git.write_text("#!/bin/sh\necho git version 2.43.0\n")
    sh.write_text("#!/bin/sh\necho sh 1.0\n")
    for script in (git, sh):
        script.chmod(0o755)
    monkeypatch.setitem(prism_bench.toolchain.ENV_TOOLS, "sh", str(sh))
    monkeypatch.setenv("PATH", str(tmp_path))

    assert main(["env", "--json"]) == 0
    chain = json.loads(capsys.readouterr().out)["toolchain"]

    assert chain["tool_path"] == str(tmp_path)
    assert [(t["name"], t["path"], t["error"]) for t in chain["tools"]] == [
        ("conda", None, "not found on PATH"),
        ("find", None, "not found on PATH"),
        ("fio", None, "not found on PATH"),
        ("git", str(git), None),
        ("grep", None, "not found on PATH"),
        ("python3", None, "not found on PATH"),
        ("sed", None, "not found on PATH"),
        ("sh", str(sh), None),
    ]
    assert (chain["tools"][3]["version"], chain["tools"][7]["version"]) == (
        "git version 2.43.0",
        "sh 1.0",
    )


def test_env_reports_a_tmpfile_close_error_as_an_unknown_fact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`prism env --target` exits 0 and reports a failed close of the
    `tmpfile_link` probe's file as an unknown fact noted with the error."""
    failed = fail_tmpfile_close(monkeypatch)
    assert main(["env", "--target", str(tmp_path), "--json"]) == 0
    [path] = failed
    doc = json.loads(capsys.readouterr().out)
    assert doc["target"]["capabilities"]["facts"]["tmpfile_link"] == {
        "supported": None,
        "errno": None,
        "note": f"close of {path} raised EIO",
    }


def test_env_calibrate_world_one(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["env", "--calibrate", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert (doc["context"], doc["timing"]) == (
        LOCAL,
        {
            "clock": "perf_counter_ns",
            "barrier_spread_ns": 0,
            "rtt_p99_ns": 0,
            "skew_bound_ns": 0,
        },
    )


@pytest.mark.parametrize("cli_rank", [0, 1])
def test_env_calibrate_two_ranks(
    cli_rank: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The CLI runs one rank over real loopback sockets, and a thread runs the other.
    port = free_port()
    setenv(
        monkeypatch,
        f"RANK={cli_rank} WORLD_SIZE=2 LOCAL_RANK={cli_rank} LOCAL_WORLD_SIZE=2 "
        f"MASTER_ADDR=127.0.0.1 MASTER_PORT={port} PRISM_RDZV_TIMEOUT_S={HANG_S}",
    )

    def other_rank() -> None:
        comm = TcpHubComm(1 - cli_rank, 2, ("127.0.0.1", port), timeout_s=HANG_S)
        calibrate(comm, MonotonicClock())
        comm.close()

    thread = threading.Thread(target=other_rank, daemon=True)
    thread.start()
    assert main(["env", "--calibrate", "--json"]) == 0
    thread.join(timeout=HANG_S)
    assert not thread.is_alive(), "the other rank hung"
    out = capsys.readouterr().out
    if cli_rank == 1:
        assert out == ""
        return
    doc = json.loads(out)
    assert (doc["context"]["world_size"], doc["context"]["rdzv"]) == (
        2,
        ["127.0.0.1", port],
    )
    timing = TimingInfo.model_validate(doc["timing"])
    # The bound widens rank 1's mapped release by half its smallest round trip on
    # each side, so it adds more than 0 and at most the p99, rounded up.
    spread = timing.barrier_spread_ns
    assert spread < timing.skew_bound_ns <= spread + timing.rtt_p99_ns + 1


def test_env_calibrate_shared_clock_domain(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(prism_bench.cli, "clock_domain", lambda: "k")
    port = free_port()
    setenv(
        monkeypatch,
        "RANK=0 WORLD_SIZE=2 LOCAL_RANK=0 LOCAL_WORLD_SIZE=2 "
        f"MASTER_ADDR=127.0.0.1 MASTER_PORT={port} PRISM_RDZV_TIMEOUT_S={HANG_S}",
    )

    def other_rank() -> None:
        comm = TcpHubComm(1, 2, ("127.0.0.1", port), timeout_s=HANG_S)
        try:
            calibrate(comm, MonotonicClock(), domain="k")
        finally:
            comm.close()

    thread = threading.Thread(target=other_rank, daemon=True)
    thread.start()
    assert main(["env", "--calibrate", "--json"]) == 0
    thread.join(timeout=HANG_S)
    assert not thread.is_alive(), "the other rank hung"
    timing = TimingInfo.model_validate(json.loads(capsys.readouterr().out)["timing"])
    assert timing.rtt_p99_ns == 0
    assert timing.skew_bound_ns == timing.barrier_spread_ns


SLURM = (
    "SLURM_PROCID=5 SLURM_NTASKS=16 SLURM_LOCALID=1 SLURM_NODEID=1 "
    "SLURM_JOB_NODELIST=gpu[001-004] SLURM_JOB_ID=4242 SLURM_STEP_ID=0 "
    "SLURM_STEP_NODELIST=gpu[001-004] SLURM_STEP_TASKS_PER_NODE=4(x4)"
)


@pytest.mark.parametrize(
    "environ",
    [
        pytest.param("", id="no_ntasks"),
        pytest.param("SLURM_NTASKS=8", id="ntasks"),
    ],
)
def test_env_in_sbatch_script_is_local(
    environ: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An sbatch script with no srun has SLURM_PROCID=0 and no SLURM_STEP_ID, and
    is one process, not rank 0 of SLURM_NTASKS."""
    setenv(
        monkeypatch,
        "SLURM_PROCID=0 SLURM_LOCALID=0 SLURM_NODEID=0 "
        f"SLURM_JOB_NODELIST=gpu[001-002] SLURM_JOB_ID=4242 {environ}",
    )
    assert main(["env", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["context"] == LOCAL


@pytest.mark.parametrize(
    ("environ", "message"),
    [
        pytest.param(
            "RANK=4 WORLD_SIZE=4 LOCAL_RANK=0 LOCAL_WORLD_SIZE=4 "
            "MASTER_ADDR=127.0.0.1 MASTER_PORT=29500",
            "launcher env: RANK=4 is not below WORLD_SIZE=4",
            id="rank_out_of_range",
        ),
        pytest.param(
            "RANK=0", "RANK is set but WORLD_SIZE is missing", id="rank_alone"
        ),
        pytest.param(
            f"{SLURM} SLURM_NTASKS=6",
            "SLURM_STEP_TASKS_PER_NODE='4(x4)' does not place SLURM_NTASKS=6 evenly "
            "over the 4 nodes of SLURM_STEP_NODELIST",
            id="slurm_uneven",
        ),
        pytest.param(
            f"{SLURM} SLURM_STEP_NODELIST=gpu[001-003",
            "SLURM_STEP_NODELIST: malformed hostlist 'gpu[001-003'",
            id="slurm_nodelist",
        ),
        pytest.param(
            "PRISM_RANK=1",
            "PRISM_RANK is set but PRISM_WORLD_SIZE is missing",
            id="override_alone",
        ),
        pytest.param(
            "PMIX_RANK=2",
            "PMIX_RANK is set but PRISM_WORLD_SIZE is missing",
            id="pmix_alone",
        ),
        pytest.param(
            "PRISM_RANK=1 PRISM_WORLD_SIZE=2 PRISM_RDZV=fd00::1:29700",
            "PRISM_RDZV='fd00::1:29700' is not host:port, or [addr]:port for an "
            "IPv6 address",
            id="rdzv_bare_ipv6",
        ),
    ],
)
def test_conflict(
    environ: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    setenv(monkeypatch, environ)
    assert main(["env", "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "context_conflict",
            "message": message,
            "rank": None,
            "details": [],
        }
    }
