# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Checkpoints on GPUs: the op span of `checkpoint.torch_load` holds the device work
a load enqueues, a rank's tensors land on its own GPU, not the one that saved them,
DCP runs on ranks that each see only their own GPU, a DCP rank that fails its GPU
check fails every rank, and NCCL's log stays off the `--json` stdout, each bounded
setup call of DCP makes its rank's GPU current in its own thread, and a probe whose
first collective a GPU never runs on one rank fails every rank naming where each
waits."""

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, TypeVar

import pytest

from prism_bench.cli import main
from prism_bench.clock import MonotonicClock
from prism_bench.dist.comm import LocalComm
from prism_bench.dist.context import RankContext
from prism_bench.measure import Recorder
from prism_bench.runner import precise_sleep
from prism_bench.scenarios.base import RunContext
from prism_bench.scenarios.checkpoint import TorchLoadParams, TorchLoadScenario

pytestmark = [pytest.mark.integration, pytest.mark.gpu]
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

from prism_bench.scenarios.synthetic_model import build

LAUNCH = [sys.executable, "-m", "prism_bench", "launch"]
# torch.cuda._sleep spins for a count of GPU cycles, 100 ms on an H100 at its
# 1980 MHz SM clock (measured).
SLEEP_CYCLES = 200_000_000
T = TypeVar("T")


class _FourRanks(LocalComm):
    """Rank 3's comm in a world of four ranks on one node, which one launch starts
    with a shared CPU mask and quota. A gather answers as rank 0 would, with four
    copies of the rank's own object, so `_bound_threads` sees four ranks that share
    this rank's CPUs and gives rank 3 a quarter of them."""

    def gather(self, obj: T, keep_late: bool = False) -> list[T]:
        entries: list[T] = []
        for _ in range(4):
            entries += super().gather(obj)
        return entries


def test_load_span_includes_device_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # CUDA loads the sleep kernel on its first launch, which blocks the host, so a
    # cold first launch inside the span would pass the bound without a synchronize.
    torch.cuda.set_device(0)
    torch.cuda._sleep(1000)
    torch.cuda.synchronize()
    real_load = torch.load
    events = []

    def load_then_sleep(*args: Any, **kwargs: Any) -> Any:
        state = real_load(*args, **kwargs)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        torch.cuda._sleep(SLEEP_CYCLES)
        end.record()
        events.append((start, end))
        return state

    monkeypatch.setattr(torch, "load", load_then_sleep)
    argv = ["run", "checkpoint.torch_load", "--target", str(tmp_path)]
    argv += ["--out", str(tmp_path / "out"), "--set", "target_bytes=1MiB"]
    code = main([*argv, "--set", "cache=as-is", "--set", "events=1", "--json"])
    record = json.loads(capsys.readouterr().out)

    assert code == 0
    [(start, end)] = events
    end.synchronize()
    sleep_ns = start.elapsed_time(end) * 1e6
    assert sleep_ns > 50e6
    assert record["phases"][0]["latency"]["max_ns"] >= 0.95 * sleep_ns


def test_torch_load_maps_to_local_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if torch.cuda.device_count() < 4:
        pytest.skip("needs 4 GPUs")
    params = TorchLoadParams(
        target_bytes=1048576, writer="rank0", checkpoint_dir=str(tmp_path), events=1
    )
    state = build(params.target_bytes, torch.bfloat16, "lognormal", 0, "cuda:0")
    torch.save(state, tmp_path / "rank0.pt")
    real_load = torch.load
    loaded = []

    def keep_load(*args: Any, **kwargs: Any) -> Any:
        loaded.append(real_load(*args, **kwargs))
        return loaded[-1]

    monkeypatch.setattr(torch, "load", keep_load)
    rank = RankContext(3, 4, 3, 4, 0, 1, "env", ("127.0.0.1", 0), None)
    clock = MonotonicClock()
    ctx = RunContext(rank, _FourRanks(), clock, precise_sleep, tmp_path, "run")
    scenario = TorchLoadScenario()
    [phase] = scenario.phases(params)
    scenario.setup(ctx, params)
    rec = Recorder(clock, rank=3, name=phase.name, kind=phase.kind, t0_ns=0)
    scenario.run_phase(phase, ctx, params, rec)
    scenario.verify(ctx, params)

    [got] = loaded
    assert {t.device for t in got.values()} == {torch.device("cuda:3")}


@pytest.mark.parametrize("scenario", ["checkpoint.dcp_save", "checkpoint.dcp_load"])
def test_dcp_runs_on_task_bound_gpus(tmp_path: Path, scenario: str) -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    run = [sys.executable, "-m", "prism_bench", "run", scenario]
    run += ["--target", str(tmp_path), "--out", str(tmp_path / "out"), "--json"]
    run += ["--set", "target_bytes=1MiB", "--set", "cache=as-is", "--set", "events=1"]
    # As under Slurm's GPU binding, each rank sees only its own GPU, as cuda:0.
    script = f"CUDA_VISIBLE_DEVICES=$LOCAL_RANK exec {shlex.join(run)}"
    argv = [*LAUNCH, "--ranks", "2", "--", "sh", "-c", script]
    proc = subprocess.run(
        argv, check=False, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    record = json.loads(proc.stdout)
    assert [r["ops"] for r in record["phases"][0]["per_rank"]] == [1, 1]


GPU_STALL_RANK1_FIRST_GATHER = """
import os
import sys
import torch
import torch.distributed as dist
from prism_bench.__main__ import main

real = dist.gather_object
stalled = []


def gather_object(*args, **kwargs):
    if not stalled:
        stalled.append(1)
        torch.cuda._sleep(60_000_000_000)
    return real(*args, **kwargs)


if os.environ["RANK"] == "1":
    dist.gather_object = gather_object
raise SystemExit(main(sys.argv[1:]))
"""


def test_dcp_load_bounded_setup_calls_use_each_ranks_gpu(tmp_path: Path) -> None:
    """With both GPUs visible, a bounded call without its rank's GPU made current
    runs on cuda:0 in its thread, so rank 1's probe fails on a tensor on the wrong
    device, which torch 2.7.1 words `Tensor found on device cuda:0 but backend
    constrained to cuda:1`. With each rank's GPU current, the job passes."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    run = [sys.executable, "-m", "prism_bench", "run", "checkpoint.dcp_load"]
    run += ["--target", str(tmp_path), "--out", str(tmp_path / "out"), "--json"]
    run += ["--set", "target_bytes=1MiB", "--set", "cache=as-is", "--set", "events=1"]
    proc = subprocess.run(
        [*LAUNCH, "--ranks", "2", "--", *run],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["status"] == "ok"


def test_a_gpu_that_never_runs_the_first_collective_names_where_each_rank_waits(
    tmp_path: Path,
) -> None:
    """Rank 1's GPU spins before the first collective of the probe that precedes
    the first save for about 30 s on an H100 at 1980 MHz. The job exits 4 after the
    5 s wait and names both frames."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    run = [sys.executable, "-c", GPU_STALL_RANK1_FIRST_GATHER]
    run += ["run", "checkpoint.dcp_load"]
    run += ["--target", str(tmp_path), "--out", str(tmp_path / "out"), "--json"]
    run += ["--set", "target_bytes=1MiB", "--set", "cache=as-is", "--set", "events=1"]
    proc = subprocess.run(
        [*LAUNCH, "--ranks", "2", "--", *run],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PRISM_RDZV_TIMEOUT_S": "5"},
    )
    assert proc.returncode == 4, proc.stderr
    record = json.loads(proc.stdout)
    assert record["status"] == "failed"
    error = record["error"]
    assert error["kind"] == "scenario_error"
    assert error["rank"] == 0
    pattern = (
        r"setup's probe of the save's collectives did not finish within 5 s "
        r"on rank 0 in "
        r"(all_gather|gather_object) \(distributed_c10d\.py:\d+\) and rank 1 in "
        r"_object_to_tensor \(distributed_c10d\.py:\d+\), PRISM_RDZV_TIMEOUT_S"
    )
    assert re.fullmatch(pattern, error["message"]), error["message"]


GPU0 = f"GPU-{torch.cuda.get_device_properties(0).uuid}"


@pytest.mark.parametrize(
    ("nodes", "visible", "rank", "detail"),
    [
        # Each rank stands in for a node of its own, so rank 0, which sees one
        # GPU, passes the check, and rank 1, which sees none, fails it.
        (2, '$([ "$RANK" = 0 ] && echo 0)', 1, "torch sees no CUDA device"),
        (1, "0", 1, f"it selected {GPU0}, which rank 0 already uses"),
    ],
)
def test_dcp_gpu_check_on_one_rank_fails_every_rank(
    tmp_path: Path, nodes: int, visible: str, rank: int, detail: str
) -> None:
    run = [sys.executable, "-m", "prism_bench", "run", "checkpoint.dcp_save"]
    run += ["--target", str(tmp_path), "--out", str(tmp_path / "out"), "--json"]
    script = f"CUDA_VISIBLE_DEVICES={visible} exec {shlex.join(run)}"
    argv = [*LAUNCH, "--nodes", str(nodes), "--ranks", "2", "--", "sh", "-c", script]
    proc = subprocess.run(
        argv, check=False, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 3, proc.stderr
    assert json.loads(proc.stdout)["error"] == {
        "kind": "missing_dependency",
        "message": f"requirement gpu is not met on rank {rank}: {detail}",
        "rank": rank,
        "capability": None,
    }


# NCCL 2.30.7 logs `RAS thread terminating` and more from its exit-time threads
# with subsystem ALL, after `main` returns (measured).
@pytest.mark.parametrize("subsys", [None, "ALL"])
def test_dcp_json_stdout_holds_only_the_record(
    tmp_path: Path, subsys: str | None
) -> None:
    # PYTHONUNBUFFERED unbuffers C stdio too, which would hide NCCL lines sitting
    # in the C stdout buffer, so the child runs without it.
    drop = {"PYTHONUNBUFFERED", "NCCL_DEBUG_SUBSYS"}
    env = {k: v for k, v in os.environ.items() if k not in drop}
    if subsys is not None:
        env["NCCL_DEBUG_SUBSYS"] = subsys
    run = [sys.executable, "-m", "prism_bench", "run", "checkpoint.dcp_save"]
    run += ["--target", str(tmp_path), "--out", str(tmp_path / "out")]
    run += ["--set", "target_bytes=1MiB", "--json"]
    proc = subprocess.run(
        run,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        env={**env, "NCCL_DEBUG": "INFO"},
    )
    assert proc.returncode == 0, proc.stderr
    assert "NCCL INFO" in proc.stderr
    assert json.loads(proc.stdout)["status"] == "ok"
