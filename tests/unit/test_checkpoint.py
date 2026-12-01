# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Checkpoint contracts: the device table, the DCP GPU check that each rank holds a
GPU of its own, exit 3 without torch, setup kept out of the phase window, logical
bytes times the ops, one save per event into its own checkpoint, each cold load
event reading its own checkpoint that the runner dropped before the phase, exit 2
for cold events of one kept checkpoint and for `save_ranks` with one, the ranks that
write a DCP save under each `writers` and `writer_placement`, exit 2 for `spread` without
a count of writers and for more writers than ranks, the dim-0 chunk layout of a rank's slice of the
state dict and its blocks of seeded values, DCP saves and sharded loads that never build
the whole state dict, exit 2 for a tensor cap under one element, a load setup that
fsyncs its save before close, teardown after a failed setup save, a DCP shard count
checked before the group starts, a failed DCP save or load exiting 4 with the lowest
failed rank's error, verify catching one flipped byte in a checkpoint a save wrote or a
load read and a wrong or empty load among the last two DCP loads, every load scenario
holding at most two state dicts, a torch load freeing each load outside the spans
before the next one starts, the DCP save agreement inside each op, the scale claims of
each checkpoint workload, a failed DCP metadata write leaving an empty target, and
the record bounding the distinct data by one checkpoint, whose bytes every event
repeats, which only rank 0 reads. A shard stat that fails fails the DCP save's byte
count with its storage error. A DCP load counts, prepares, and bounds only the shard
files that the checkpoint's `.metadata` names, takes a kept checkpoint's rank count from
them, and fails on a `.metadata` it cannot read or decode. A save's verify judges every
checkpoint before it raises the first error it held, so a checkpoint that cannot be
decoded never hides a later one that differs. A torch save's fd closes when its byte
count fails. A `checkpoint_dir` on another mount on one rank ends every rank with that
rank's conflict. Only a digest or a fresh save shows wrong checkpoint bytes: a timed
save whose second decode returns other tensors, or fails too where a fresh save
decodes, a DCP `.metadata` that names a file no save wrote, whose open raises ENOENT,
EISDIR, or ENOTDIR, and a file that a load setup saved whose bytes changed since setup
read them back, are verify mismatches,
and an error of torch or DCP alone, a failed read, a missing file that the save
wrote, or a fresh save that fails is a storage error. An open or a read of a saved
checkpoint that runs out of file descriptors is a client limit, never wrong
data."""

import errno
import functools
import gc
import importlib
import io
import itertools
import json
import os
import re
import resource
import subprocess
import sys
import threading
import time
import traceback
import weakref
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from datetime import timedelta
from pathlib import Path
from traceback import StackSummary
from types import FrameType, FunctionType, ModuleType, SimpleNamespace
from typing import Any, BinaryIO, Literal

import pytest
from support.custody import findings
from support.fakes import fail_scan, unqueued_clock
from support.mounts import other_mount
from support.planted import run_ranks
from support.raises import EMFILE_WORDS, later_error
from support.ranks import free_port
from support.readdir import PositionalReaddir
from support.syncs import synced_writes

import prism_bench.scenarios.base as scenario_base
from prism_bench import runner
from prism_bench.cli import main
from prism_bench.clock import FakeClock
from prism_bench.dashboard.catalog import IdleRanks
from prism_bench.dashboard.common import OpMeaning, op_meaning
from prism_bench.dashboard.stragglers import reduce_stragglers
from prism_bench.dist import comm as comm_module
from prism_bench.dist.comm import LocalComm
from prism_bench.dist.context import ContextConflict, RankContext
from prism_bench.errors import (
    ErrorKind,
    PrismError,
    ScenarioError,
    error_chain,
    error_words,
)
from prism_bench.measure import OpHandle, RankPhase, Recorder, SpanKind
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import RunRecord
from prism_bench.runner import drain_deferred, run_job
from prism_bench.scenarios import checkpoint, load_scenario
from prism_bench.scenarios.base import Check, RunContext, Store, workload_for
from prism_bench.scenarios.checkpoint import (
    CheckpointParams,
    DcpSaveParams,
    DcpSaveScenario,
    Distribution,
    GpuCheck,
    TorchLoadScenario,
    TorchSaveParams,
    TorchSaveScenario,
    _dcp_errors,
    device_for,
    first_gpu_failure,
    writer_ranks,
)
from prism_bench.storage import cache, faults
from prism_bench.storage.faults import Fault
from prism_bench.storage.posix import MOUNTINFO, mount_entry, open_for
from prism_bench.verdict import Failure, Finding, Held, Kept, merge, outcome


def test_device_for_table() -> None:
    assert device_for(0, 4) == "cuda:0"
    assert device_for(5, 4) == "cuda:1"
    assert device_for(3, 1) == "cuda:0"
    assert device_for(2, 0) == "cpu"


NO_GPU = ("requirement gpu is not met on rank 1: torch sees no CUDA device", 1)
SHARED = (
    "requirement gpu is not met on rank 2: it selected GPU-a, which rank 0 already uses"
)


@pytest.mark.parametrize(
    ("checks", "first"),
    [
        pytest.param([(None, "a"), (None, "b")], None, id="task-bound"),
        pytest.param([(None, None), (None, None)], None, id="cpu"),
        pytest.param(
            [(None, "a"), (None, "b"), (None, "a")],
            (SHARED, 2),
            id="shared",
        ),
        pytest.param(
            [(None, "a"), (NO_GPU, None), (None, "a")], NO_GPU, id="own-first"
        ),
    ],
)
def test_first_gpu_failure(
    checks: list[GpuCheck], first: tuple[str, int] | None
) -> None:
    assert first_gpu_failure(checks) == first


def run(
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    tmp_path: Path,
    *sets: str,
    spelled: str | None = None,
) -> tuple[int, Any]:
    """Run `scenario` on one rank against `tmp_path/target`, passed to `--target`
    as `spelled` when given, and return the exit code and the record."""
    target = tmp_path / "target"
    target.mkdir(exist_ok=True)
    path = str(target) if spelled is None else spelled
    argv = ["run", scenario, "--target", path, "--out", str(tmp_path / "out")]
    for s in sets:
        argv += ["--set", s]
    code = main([*argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


def run_unqueued(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    tmp_path: Path,
    *sets: str,
) -> tuple[int, Any]:
    """`run` with the rank timed on `unqueued_clock`, which leaves out the time
    this thread, the rank's, waited for a CPU, with the garbage collector off, so
    a host that preempts the rank moves no reading of its window."""
    with unqueued_clock() as clock:
        monkeypatch.setattr(runner, "run_job", functools.partial(run_job, clock=clock))
        return run(capsys, scenario, tmp_path, *sets)


CHECKPOINTS = [
    ("checkpoint.torch_save", "save"),
    ("checkpoint.torch_load", "load"),
    ("checkpoint.dcp_save", "save"),
    ("checkpoint.dcp_load", "load"),
    ("checkpoint.dcp_load_full", "load"),
]


def ranks(
    count: int,
    cpus: int,
    *,
    node: int = 0,
    bound: bool = False,
    quota: tuple[str, int] | None = None,
) -> list[checkpoint.RankCpus]:
    """`count` ranks of `node`, each on all `cpus` CPUs, or with `bound` each on
    its own `cpus // count`, all under `quota`, a `(key, cpus)` or None."""
    each = cpus // count
    masks = [
        range(r * each, (r + 1) * each) if bound else range(cpus) for r in range(count)
    ]
    return on(*masks, node=node, quota=quota)


def on(
    *masks: Iterable[int], node: int = 0, quota: tuple[str, int] | None = None
) -> list[checkpoint.RankCpus]:
    """One rank of `node` on each of `masks`, all under `quota`."""
    key, limit = (None, None) if quota is None else quota
    return [checkpoint.RankCpus(node, sorted(m), key, limit) for m in masks]


@pytest.mark.parametrize(
    ("layout", "shares"),
    [
        pytest.param(ranks(8, 184), 8 * [(184, 23)], id="unbound-ranks-split-the-node"),
        pytest.param(
            ranks(8, 64, bound=True), 8 * [(64, 8)], id="each-rank-on-its-own-8"
        ),
        pytest.param(
            ranks(8, 184, quota=("a", 32)), 8 * [(32, 4)], id="ranks-share-one-quota"
        ),
        pytest.param(
            ranks(4, 184, quota=("a", 32)) + ranks(4, 184, quota=("b", 32)),
            8 * [(64, 8)],
            id="two-quotas-on-one-node",
        ),
        pytest.param(
            ranks(7, 184, quota=("a", 8)) + ranks(1, 184, quota=("b", 56)),
            7 * [(64, 1)] + [(64, 23)],
            id="a-small-quota-with-many-ranks-leaves-its-cpus-unused",
        ),
        pytest.param(
            ranks(4, 184, quota=("a", 32)) + ranks(4, 184),
            4 * [(184, 8)] + 4 * [(184, 23)],
            id="ranks-with-and-without-a-quota",
        ),
        pytest.param(
            ranks(2, 16, quota=("a", 32)) + ranks(2, 16, node=1, quota=("a", 32)),
            4 * [(16, 8)],
            id="one-key-on-two-nodes-is-two-cgroups",
        ),
        pytest.param(
            ranks(1, 184, quota=("a", 8))
            + ranks(1, 184, quota=("b", 8))
            + ranks(1, 184, quota=("c", 8)),
            3 * [(24, 8)],
            id="sibling-quotas-under-a-shared-parent",
        ),
        pytest.param(ranks(8, 4), 8 * [(4, 1)], id="more-ranks-than-cpus"),
        pytest.param(ranks(1, 16), [(16, 16)], id="one-rank"),
        pytest.param(
            on({0, 1}, range(2, 6)), [(6, 2), (6, 4)], id="disjoint-masks-of-two-sizes"
        ),
        pytest.param(on({0, 1}, {0, 1}), 2 * [(2, 1)], id="identical-masks"),
        pytest.param(
            on({0, 1}, {0, 1}, range(2, 10), range(2, 10)),
            2 * [(10, 1)] + 2 * [(10, 4)],
            id="two-pairs-of-identical-masks",
        ),
        pytest.param(
            on({0, 1}, range(8)), [(8, 1), (8, 7)], id="a-mask-inside-another"
        ),
        pytest.param(
            on({0}, {0, 1}, range(10), range(10)),
            2 * [(10, 1)] + 2 * [(10, 4)],
            id="nested-masks",
        ),
        pytest.param(
            on({0, 1}, {1, 2}, range(3, 11)),
            2 * [(11, 1)] + [(11, 8)],
            id="partly-overlapping-masks",
        ),
        pytest.param(on({0, 1, 2}, {2, 3, 4}), 2 * [(5, 2)], id="overlap-of-one-cpu"),
        pytest.param(on(*4 * [{0}]), 4 * [(1, 1)], id="many-ranks-on-one-cpu"),
        pytest.param(
            on(*3 * [{0}], range(4)),
            3 * [(4, 1)] + [(4, 3)],
            id="many-ranks-on-one-cpu-beside-a-wider-mask",
        ),
        pytest.param(
            on(range(4), range(4), quota=("a", 2)) + on(range(4)),
            3 * [(4, 1)],
            id="a-quota-beside-a-rank-on-its-cpus",
        ),
        pytest.param(
            on({0, 1, 2}, {0}, {1}),
            [(3, 2), (3, 1), (3, 1)],
            id="ranks-raised-to-1-run-past-their-cpus",
        ),
    ],
)
def test_thread_shares_table(
    layout: list[checkpoint.RankCpus], shares: list[tuple[int, int]]
) -> None:
    assert checkpoint.thread_shares(layout) == shares


def fits(layout: list[checkpoint.RankCpus], threads: list[int]) -> bool:
    """Whether, on each node of `layout`, the `threads` of the ranks confined to
    any set of CPUs and quotas, each rank's mask inside the CPUs or its quota among
    them, are at most the CPUs of the set plus the quotas' CPUs."""
    for node in {r.node for r in layout}:
        members = [i for i, r in enumerate(layout) if r.node == node]
        cpus = sorted({c for i in members for c in layout[i].cpus})
        scopes = ((layout[i].quota_key, layout[i].quota_cpus or 0) for i in members)
        quotas = {key: q for key, q in scopes if key is not None}
        for n in range(len(cpus) + 1):
            for cpu_set in itertools.combinations(cpus, n):
                for m in range(len(quotas) + 1):
                    for keys in itertools.combinations(sorted(quotas), m):
                        confined = [
                            i
                            for i in members
                            if set(layout[i].cpus) <= set(cpu_set)
                            or layout[i].quota_key in keys
                        ]
                        limit = n + sum(quotas[k] for k in keys)
                        if sum(threads[i] for i in confined) > limit:
                            return False
    return True


def layouts() -> Iterator[list[checkpoint.RankCpus]]:
    """Every small layout: 1 to 3 ranks on masks over 3 CPUs, 4 ranks on masks
    over 2 CPUs, 3 ranks on runs of CPUs over 6, where a rank can get 2 threads
    beside others, and 2 or 3 ranks over 2 or 3 CPUs, each under no quota or one of
    two of 1 or 2 CPUs, plus 2 ranks on each of 2 nodes."""

    def masks(cpus: int) -> list[tuple[int, ...]]:
        return [
            m
            for n in range(1, cpus + 1)
            for m in itertools.combinations(range(cpus), n)
        ]

    for count in (1, 2, 3):
        for picked in itertools.combinations_with_replacement(masks(3), count):
            yield on(*picked)
    for picked in itertools.combinations_with_replacement(masks(2), 4):
        yield on(*picked)
    runs = [tuple(range(a, b)) for a in range(6) for b in range(a + 1, 7)]
    for picked in itertools.combinations_with_replacement(runs, 3):
        yield on(*picked)
    for cpus, count in ((3, 2), (2, 3)):
        slots = list(itertools.product(masks(cpus), (None, "a", "b")))
        for chosen in itertools.combinations_with_replacement(slots, count):
            for qa, qb in itertools.product((1, 2), repeat=2):
                limits = {None: None, "a": qa, "b": qb}
                yield [checkpoint.RankCpus(0, list(m), k, limits[k]) for m, k in chosen]
    for a, b in itertools.product(masks(2), repeat=2):
        yield on(a, b) + on(b, a, node=1)


def test_thread_shares_never_oversubscribe_a_small_layout() -> None:
    """Over every small layout, each rank gets at least 1 thread and at most its
    mask and quota allow, and no set of CPUs or quotas runs more threads than it
    holds, counting the ranks raised to 1 thread as none."""
    seen = 0
    for layout in layouts():
        threads = [t for _, t in checkpoint.thread_shares(layout)]
        for rank, t in zip(layout, threads, strict=True):
            assert 1 <= t <= min(len(rank.cpus), rank.quota_cpus or len(rank.cpus))
        assert fits(layout, [t if t > 1 else 0 for t in threads]), layout
        seen += 1
    assert seen == 3498


@pytest.mark.parametrize(("scenario", "phase"), CHECKPOINTS)
def test_torch_threads_take_the_ranks_cpu_share(
    scenario: str,
    phase: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Setup bounds torch's intra-op threads to the rank's share of its node's
    CPUs, here the 3 CPUs the rank may run on, so the ops never run one thread per
    host core, and keeps the counts in the rank's raw doc of the phase."""
    torch = pytest.importorskip("torch")
    from prism_bench.dist.launch import quota_scope

    before = torch.get_num_threads()
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2})
    quota = quota_scope()
    usable = 3 if quota is None else min(3, quota[1])
    try:
        sets = ["device=cpu", "target_bytes=1MiB", "events=2", "cache=as-is"]
        code, record = run(capsys, scenario, tmp_path, *sets)
        threads = torch.get_num_threads()
    finally:
        torch.set_num_threads(before)
    raw = tmp_path / "out" / f"{record['run_id']}-checkpoint" / f"r0-{phase}.json"
    assert (code, threads) == (0, usable)
    # A DCP save's doc also holds the rank's place among the writers.
    dcp_save = scenario == "checkpoint.dcp_save"
    layout = {"writers": 1, "writer_index": 0} if dcp_save else {}
    assert json.loads(raw.read_text()) == {
        "node_cpus": usable,
        "usable_cpus": usable,
        "quota_cpus": None if quota is None else quota[1],
        "intra_op_threads": usable,
        "interop_threads": torch.get_num_interop_threads(),
        **layout,
    }


def flip_middle_byte(path: Path) -> None:
    # Tensor data fills all but a few KiB of the file, and torch.load checks no CRC.
    with open(path, "r+b") as f:
        middle = f.seek(0, 2) // 2
        f.seek(middle)
        flipped = f.read(1)[0] ^ 1
        f.seek(middle)
        f.write(bytes([flipped]))


@pytest.mark.parametrize(
    "scenario",
    [
        "checkpoint.torch_save",
        "checkpoint.torch_load",
        "checkpoint.dcp_save",
        "checkpoint.dcp_load",
        "checkpoint.dcp_load_full",
    ],
)
def test_missing_torch_exits_3(
    scenario: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    target = tmp_path / "target"
    target.mkdir()
    argv = ["run", scenario, "--target", str(target), "--out", str(tmp_path / "out")]
    code = main([*argv, "--json"])
    out, err = capsys.readouterr()
    record = json.loads(out)
    error = record["error"]
    assert (code, record["status"], error["kind"]) == (
        3,
        "skipped",
        "missing_dependency",
    )
    message = (
        "requirement torch is not met on rank 0: run pip install '.[torch]' from the "
        "repository root, or set install.python to a Python that has torch"
    )
    assert error["message"] == message
    assert [
        line for line in err.splitlines() if not line.startswith("prism: rank")
    ] == [f"prism: error: {message}"]


@pytest.mark.parametrize(
    "scenario",
    ["checkpoint.dcp_save", "checkpoint.dcp_load", "checkpoint.dcp_load_full"],
)
def test_dcp_without_numpy_exits_3(
    scenario: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "numpy", None)
    target = tmp_path / "target"
    target.mkdir()
    argv = ["run", scenario, "--target", str(target), "--out", str(tmp_path / "out")]
    sets = ["--set", "device=cpu", "--set", "target_bytes=1MiB", "--set", "events=1"]
    code = main([*argv, *sets, "--json"])
    out, err = capsys.readouterr()
    record = json.loads(out)
    error = record["error"]
    assert (code, record["status"]) == (3, "skipped")
    assert error["kind"] == "missing_dependency"
    message = (
        "requirement numpy is not met on rank 0: run pip install '.[torch]' from the "
        "repository root, or set install.python, or rank_python when set, to a "
        "Python that has numpy"
    )
    assert error["message"] == message
    assert [
        line for line in err.splitlines() if not line.startswith("prism: rank")
    ] == [f"prism: error: {message}"]


@pytest.mark.parametrize("scenario", ["checkpoint.torch_save", "checkpoint.torch_load"])
def test_torch_checkpoint_without_numpy_runs(
    scenario: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "numpy", None)
    target = tmp_path / "target"
    target.mkdir()
    argv = ["run", scenario, "--target", str(target), "--out", str(tmp_path / "out")]
    sets = ["--set", "device=cpu", "--set", "target_bytes=1MiB", "--set", "events=1"]
    if scenario == "checkpoint.torch_load":
        sets += ["--set", "cache=as-is"]
    code = main([*argv, *sets, "--json"])
    record = json.loads(capsys.readouterr().out)
    assert (code, record["status"]) == (0, "ok")


@pytest.mark.parametrize(
    "scenario",
    [
        "checkpoint.torch_save",
        "checkpoint.torch_load",
        "checkpoint.dcp_save",
        "checkpoint.dcp_load",
        "checkpoint.dcp_load_full",
    ],
)
def test_phase_window_and_logical_bytes(
    scenario: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("torch")
    from prism_bench.scenarios import synthetic_model

    build_shard = synthetic_model.build_shard

    def slow_build(*args: Any, **kwargs: Any) -> Any:
        time.sleep(0.3)
        return build_shard(*args, **kwargs)

    monkeypatch.setattr(synthetic_model, "build_shard", slow_build)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", "events=2"]
    code, record = run_unqueued(capsys, monkeypatch, scenario, tmp_path, *sets)
    [phase] = record["phases"]
    assert (code, phase["ops"], phase["logical_bytes"]) == (0, 2, 2097152)
    # A window that held setup would hold the 0.3 s sleep besides the two ops.
    latency = phase["latency"]
    assert (latency["n"], latency["method"]) == (2, "exact")
    op_ns = latency["n"] * latency["mean_ns"]
    assert op_ns <= phase["wall_ns"] < op_ns + 300_000_000


@pytest.mark.parametrize(
    ("scenario", "files", "version"),
    [
        pytest.param("checkpoint.torch_save", ["rank0.pt"], 8, id="torch_save"),
        pytest.param(
            "checkpoint.dcp_save", [".metadata", "__0_0.distcp"], 10, id="dcp_save"
        ),
    ],
)
def test_each_save_event_writes_its_own_checkpoint(
    scenario: str,
    files: list[str],
    version: int,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("torch")
    sets = ["device=cpu", "target_bytes=1MiB", "events=3", "keep=true"]
    code, record = run(capsys, scenario, tmp_path, *sets)
    run_dir = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
    written = {d.name: sorted(f.name for f in d.iterdir()) for d in run_dir.iterdir()}
    assert (code, record["scenario_version"], record["phases"][0]["ops"]) == (
        0,
        version,
        3,
    )
    assert written == {"ckpt-0": files, "ckpt-1": files, "ckpt-2": files}


EVENTS = ["ckpt-0", "ckpt-1", "ckpt-2"]
DCP_FILES = [f"{c}/{f}" for c in EVENTS for f in ["__0_0.distcp", ".metadata"]]


@pytest.mark.parametrize(
    ("scenario", "named", "dropped", "loaded", "version"),
    [
        pytest.param(
            "checkpoint.torch_load",
            [],
            [f"{c}/rank0.pt" for c in EVENTS],
            [f"{c}/rank0.pt" for c in EVENTS],
            9,
            id="torch_load",
        ),
        pytest.param(
            "checkpoint.dcp_load", EVENTS, DCP_FILES, EVENTS, 9, id="dcp_load"
        ),
        pytest.param(
            "checkpoint.dcp_load_full", EVENTS, DCP_FILES, EVENTS, 9, id="dcp_full"
        ),
    ],
)
def test_each_cold_load_event_reads_its_own_dropped_checkpoint(
    scenario: str,
    named: list[str],
    dropped: list[str],
    loaded: list[str],
    version: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With the default `cache=cold`, the runner drops every file of each event's
    checkpoint once before the phase, after setup read the `.metadata` that names
    a DCP checkpoint's files, and op i loads only event i's checkpoint, so no load
    reads a file that an earlier load read."""
    torch = pytest.importorskip("torch")
    from torch.distributed.checkpoint import filesystem

    log: list[tuple[str, str]] = []
    drop, load, reader = cache.fadvise_dontneed, torch.load, filesystem.FileSystemReader

    def logged_reader(path: str) -> Any:
        log.append(("load", str(path)))
        return reader(path)

    def logged_drop(path: str) -> tuple[int | Fault, Fault | None]:
        log.append(("drop", path))
        return drop(path)

    def logged_load(f: BinaryIO, *args: Any, **kwargs: Any) -> Any:
        log.append(("load", os.readlink(f"/proc/self/fd/{f.fileno()}")))
        return load(f, *args, **kwargs)

    monkeypatch.setattr(cache, "fadvise_dontneed", logged_drop)
    # DCP reads its shards with torch.load too, so only torch_load logs that call.
    if scenario == "checkpoint.torch_load":
        monkeypatch.setattr(torch, "load", logged_load)
    monkeypatch.setattr(filesystem, "FileSystemReader", logged_reader)
    sets = ["device=cpu", "target_bytes=1MiB", "events=3"]
    code, record = run(capsys, scenario, tmp_path, *sets)
    run_dir = f"{tmp_path}/target/prism-checkpoint/{record['run_id']}/"
    [phase] = record["phases"]
    assert (code, record["scenario_version"], phase["ops"]) == (0, version, 3)
    assert [(kind, path.removeprefix(run_dir)) for kind, path in log] == [
        *[("load", p) for p in named],
        *[("drop", p) for p in dropped],
        *[("load", p) for p in loaded],
    ]
    assert list((tmp_path / "target").iterdir()) == []


@pytest.mark.parametrize("scenario", ["checkpoint.torch_load", "checkpoint.dcp_load"])
def test_cold_events_of_one_kept_checkpoint_exit_2(
    scenario: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sets = [f"checkpoint_dir={tmp_path}", "events=2"]
    code, record = run(capsys, scenario, tmp_path, *sets)
    assert (code, record["error"]["kind"]) == (2, "validation")
    assert record["error"]["details"] == [
        {
            "loc": "",
            "msg": "Value error, checkpoint_dir is one checkpoint, so only the first "
            "of events=2 loads would read it cold. Set events=1, or cache=warm or "
            "as-is",
        }
    ]


def test_save_ranks_with_a_kept_checkpoint_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`save_ranks` sets the layout of the checkpoint that setup saves, so a run
    that loads a kept `checkpoint_dir` and saves nothing refuses it."""
    sets = [f"checkpoint_dir={tmp_path}", "events=1", "save_ranks=2"]
    code, record = run(capsys, "checkpoint.dcp_load_full", tmp_path, *sets)
    assert (code, record["error"]["kind"]) == (2, "validation")
    assert record["error"]["details"] == [
        {
            "loc": "",
            "msg": "Value error, save_ranks sets the ranks that save the checkpoint "
            "of each event, and a checkpoint_dir is loaded as kept, so set only "
            "one of them",
        }
    ]


Model = tuple[int, Any, Distribution, int, str, float]


@pytest.mark.parametrize(
    ("world", "lengths"),
    [(1, [5]), (2, [3, 2]), (4, [2, 2, 1, 0]), (7, [1, 1, 1, 1, 1, 0, 0])],
)
def test_shard_layout_is_the_chunk_layout(world: int, lengths: list[int]) -> None:
    torch = pytest.importorskip("torch")
    from prism_bench.scenarios.synthetic_model import build_shard

    # 10 bytes of bfloat16, uniform, seed 5, and a share of 1 is one 5-element tensor.
    model: Model = (10, torch.bfloat16, "uniform", 5, "cpu", 1.0)
    shards = [build_shard(*model, rank, world) for rank in range(world)]
    assert [{n: t.numel() for n, t in s.items()} for s in shards] == [
        {"layer0000.weight": length} for length in lengths
    ]


@pytest.mark.parametrize("world", [2, 3, 4, 7])
def test_shards_concatenate_to_the_whole_state_dict(world: int) -> None:
    torch = pytest.importorskip("torch")
    from prism_bench.scenarios.synthetic_model import build, build_shard

    model: Model = (1048576, torch.bfloat16, "lognormal", 3, "cpu", 0.5)
    whole = build(*model)
    shards = [build_shard(*model, rank, world) for rank in range(world)]
    # Three tensors span more than one 65536-element block, and no size divides by
    # 3 or 7.
    assert [t.numel() for t in whole.values()] == [
        24442,
        37313,
        82550,
        38222,
        197332,
        86789,
        57640,
    ]
    for name, tensor in whole.items():
        assert torch.equal(torch.cat([s[name] for s in shards]), tensor), name


def test_values_differ_per_seed_tensor_and_block() -> None:
    torch = pytest.importorskip("torch")
    from prism_bench.scenarios.synthetic_model import build

    seed3 = build(1048576, torch.bfloat16, "lognormal", 3, "cpu", 0.5)
    seed4 = build(1048576, torch.bfloat16, "lognormal", 4, "cpu", 0.5)
    heads = [
        seed3["layer0000.weight"][:8],
        seed3["layer0001.weight"][:8],
        seed3["layer0004.weight"][:8],
        seed3["layer0004.weight"][65536:65544],
        seed4["layer0000.weight"][:8],
    ]
    assert len({tuple(h.tolist()) for h in heads}) == 5


def test_value_blocks_seed_from_a_fixed_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under the payload contract of `synthetic_model._values`, block b of tensor
    `index` draws from a generator seeded with an 8-byte blake2b of `seed/index/b`, in
    65,536-element blocks, so a range across one boundary draws exactly these two
    seeds."""
    torch = pytest.importorskip("torch")
    from prism_bench.scenarios import synthetic_model

    seeds: list[int] = []
    real = torch.Generator

    class Recording:
        def manual_seed(self, seed: int) -> object:
            seeds.append(seed)
            return real().manual_seed(seed)

    monkeypatch.setattr(torch, "Generator", Recording)
    synthetic_model._values(3, 1, 65546, 65535, 65537, torch.float32)
    assert seeds == [15762588904003006654, 9061916638855075216]


@pytest.mark.parametrize("scenario", ["checkpoint.dcp_save", "checkpoint.dcp_load"])
def test_sharded_scenarios_never_build_the_whole_state_dict(
    scenario: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("torch")
    from prism_bench.scenarios import synthetic_model

    def whole(*args: Any) -> Any:
        raise MemoryError("built the whole state dict")

    monkeypatch.setattr(synthetic_model, "build", whole)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is"]
    code, record = run(capsys, scenario, tmp_path, *sets)
    assert (code, record["status"], record["error"]) == (0, "ok", None)


@pytest.mark.parametrize(
    ("sets", "message"),
    [
        pytest.param(
            ["target_bytes=16"],
            "max_tensor_share=0.05 of target_bytes=16 is 0 bytes, less than one "
            "bfloat16 element of 2 bytes",
            id="bfloat16-share",
        ),
        pytest.param(
            ["target_bytes=1", "max_tensor_share=1"],
            "max_tensor_share=1.0 of target_bytes=1 is 1 bytes, less than one "
            "bfloat16 element of 2 bytes",
            id="target-under-one-element",
        ),
        pytest.param(
            ["target_bytes=79", "dtype=float32"],
            "max_tensor_share=0.05 of target_bytes=79 is 3 bytes, less than one "
            "float32 element of 4 bytes",
            id="float32-share",
        ),
        pytest.param(
            ["target_bytes=39", "dtype=float16"],
            "max_tensor_share=0.05 of target_bytes=39 is 1 bytes, less than one "
            "float16 element of 2 bytes",
            id="float16-share",
        ),
    ],
)
def test_tensor_cap_under_one_element_exits_2(
    sets: list[str], message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, record = run(capsys, "checkpoint.torch_save", tmp_path, *sets)
    assert (code, record["error"]["kind"]) == (2, "validation")
    assert record["error"]["details"] == [{"loc": "", "msg": f"Value error, {message}"}]


def test_tensor_cap_takes_the_exact_product_of_the_share() -> None:
    """The cap is the exact product of the share as written and `target_bytes`, so
    4e-11 of 1e11 bytes holds one float32 element of 4 bytes, where the float
    product, 3.9999999999999996, would fail validation as 3 bytes."""
    params = checkpoint.TorchSaveParams(
        target_bytes=10**11, max_tensor_share=4e-11, dtype="float32"
    )
    assert (params.target_bytes, params.max_tensor_share) == (10**11, 4e-11)


@pytest.mark.parametrize(
    ("sets", "logical_bytes"),
    [
        pytest.param(["target_bytes=40"], 40, id="bfloat16"),
        pytest.param(["target_bytes=80", "dtype=float32"], 80, id="float32"),
        pytest.param(["target_bytes=40", "dtype=float16"], 40, id="float16"),
    ],
)
def test_tensor_cap_of_one_element_runs(
    sets: list[str],
    logical_bytes: int,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("torch")
    sets += ["device=cpu", "events=1"]
    code, record = run(capsys, "checkpoint.torch_save", tmp_path, *sets)
    [phase] = record["phases"]
    assert (code, phase["logical_bytes"]) == (0, logical_bytes)


def test_load_setup_save_failure_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    torch = pytest.importorskip("torch")

    def partial_save(obj: object, f: BinaryIO) -> None:
        f.write(bytes(4096))
        raise RuntimeError("No space left on device")

    monkeypatch.setattr(torch, "save", partial_save)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is"]
    code, record = run(capsys, "checkpoint.torch_load", tmp_path, *sets)
    assert (code, record["error"]["kind"]) == (4, "scenario_error")
    assert list((tmp_path / "target").iterdir()) == []


def test_load_setup_syncs_before_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("torch")
    synced = synced_writes(monkeypatch)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", "keep=true", "events=2"]
    code, record = run(capsys, "checkpoint.torch_load", tmp_path, *sets)
    paths = [f"prism-checkpoint/{record['run_id']}/ckpt-{i}/rank0.pt" for i in (0, 1)]
    sizes = {p: (tmp_path / "target" / p).stat().st_size for p in paths}
    assert (code, synced(tmp_path / "target")) == (0, sizes)


@pytest.mark.parametrize("scenario", ["checkpoint.dcp_save", "checkpoint.dcp_load"])
def test_dcp_save_failure_exits_4(
    scenario: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("torch")
    from torch.distributed.checkpoint.filesystem import FileSystemWriter

    def full_disk(*args: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(FileSystemWriter, "write_data", full_disk)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is"]
    code, record = run(capsys, scenario, tmp_path, *sets)
    error = record["error"]
    assert (code, record["status"], error["kind"]) == (4, "failed", "scenario_error")
    assert error["message"].startswith(
        "DCP failed on rank 0: OSError: [Errno 28] No space left on device "
        f"(checkpoint {tmp_path / 'target'}/"
    )
    assert list((tmp_path / "target").iterdir()) == []


@pytest.mark.parametrize(
    "scenario",
    ["checkpoint.dcp_save", "checkpoint.dcp_load", "checkpoint.dcp_load_full"],
)
def test_dcp_metadata_write_failure_leaves_nothing(
    scenario: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("torch")
    from torch.distributed.checkpoint import filesystem

    def full_disk(obj: object, f: BinaryIO) -> None:
        f.write(bytes(100))
        raise OSError(errno.ENOSPC, "No space left on device")

    # FileSystemWriter.finish pickles the metadata into .metadata.tmp and renames it.
    monkeypatch.setattr(filesystem, "pickle", SimpleNamespace(dump=full_disk))
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", "events=1"]
    code, record = run(capsys, scenario, tmp_path, *sets)
    assert (code, record["error"]["kind"]) == (4, "scenario_error")
    assert list((tmp_path / "target").iterdir()) == []


@pytest.mark.integration
def test_dcp_save_agreement_sits_inside_each_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each dcp_save op holds its agreement's gather, and the window holds nothing
    else, on a clock that a host's preemption of the rank does not move
    (`run_unqueued`). It took 4.7 s on the floor-check job's torch, so it runs
    with the integration tests, which that job runs for this file."""
    pytest.importorskip("torch")
    gather = LocalComm.gather

    def slow_gather(self: LocalComm, obj: object, keep_late: bool = False) -> Any:
        time.sleep(0.05)
        return gather(self, obj, keep_late)

    monkeypatch.setattr(LocalComm, "gather", slow_gather)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", "events=2"]
    code, record = run_unqueued(
        capsys, monkeypatch, "checkpoint.dcp_save", tmp_path, *sets
    )
    [phase] = record["phases"]
    latency = phase["latency"]
    op_ns = latency["n"] * latency["mean_ns"]
    # Each op holds its agreement's 50 ms gather, and the window nothing else.
    assert (code, latency["n"]) == (0, 2)
    assert op_ns >= 100_000_000
    assert phase["wall_ns"] - op_ns < 50_000_000


NULL_SCALE = {"target_bytes": None, "events": None}
PER_RANK = {"target_bytes": "per_rank", "events": "per_rank"}


@pytest.mark.parametrize(
    ("scenario", "params", "scale"),
    [
        pytest.param("checkpoint.torch_save", {}, NULL_SCALE, id="torch_save-rank0"),
        pytest.param("checkpoint.torch_load", {}, NULL_SCALE, id="torch_load-rank0"),
        pytest.param("checkpoint.dcp_load_full", {}, NULL_SCALE, id="dcp_load_full"),
        pytest.param(
            "checkpoint.torch_save",
            {"writer": "all_ranks"},
            PER_RANK,
            id="torch_save-all_ranks",
        ),
        pytest.param(
            "checkpoint.torch_load",
            {"writer": "all_ranks"},
            PER_RANK,
            id="torch_load-all_ranks",
        ),
        pytest.param("checkpoint.dcp_save", {}, PER_RANK, id="dcp_save"),
        pytest.param(
            "checkpoint.dcp_save",
            {"writers": "per_node"},
            {"target_bytes": None, "events": "per_rank"},
            id="dcp_save-per_node",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            {"writers": 2},
            {"target_bytes": None, "events": "per_rank"},
            id="dcp_save-count",
        ),
        pytest.param("checkpoint.dcp_load", {}, PER_RANK, id="dcp_load"),
    ],
)
def test_workload_scale_claims(
    scenario: str, params: dict[str, Any], scale: dict[str, str | None]
) -> None:
    cls = load_scenario(scenario)
    typed = cls.Params.model_validate(params)
    assert workload_for(cls(), typed, cls().phases(typed)).param_scale == scale


@pytest.mark.parametrize(
    ("scenario", "description"),
    [
        (
            "checkpoint.dcp_save",
            (
                "Each rank's share of the state dict's tensor bytes, such as `1GiB`. "
                "The state\n"
                "dict holds `target_bytes` times the rank count, sharded over the "
                "writers, so under\n"
                "`writers=all` each rank's shard holds `target_bytes`, and under "
                "other `writers` each\n"
                "writer's shard holds the state dict over the writer count."
            ),
        ),
        (
            "checkpoint.dcp_load",
            (
                "Bytes of tensor data in each rank's shard, such as `1GiB`. "
                "The sharded state\n"
                "dict holds `target_bytes` times the rank count."
            ),
        ),
    ],
)
def test_describe_dcp_target_bytes(
    scenario: str, description: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["describe", scenario, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    field = data["params_schema"]["properties"]["target_bytes"]
    assert field["description"] == description
    assert data["defaults"]["target_bytes"] == 1073741824


@pytest.mark.parametrize(
    ("obj", "literal"),
    [
        (
            checkpoint._sharded,
            (
                "Each tensor is a `DTensor` whose local part this rank built alone "
                "with `synthetic_model.build_shard`, so no rank holds more than its "
                "own shard."
            ),
        ),
        (
            DcpSaveParams.unscaled,
            (
                "Under `writers` other than `all`, name `target_bytes`: the writers "
                "split the state dict of every rank's `target_bytes` and the other "
                "ranks write nothing, so a writer's bytes depend on the writer count."
            ),
        ),
        (
            DcpSaveScenario,
            "Save the state dict sharded over the writer ranks with DCP.",
        ),
        (
            DcpSaveScenario,
            (
                "Under other `writers`, each writer's shard holds the state dict's "
                "bytes over the writer count, and DCP names its files by its position "
                "among the writers (`writer_ranks`)."
            ),
        ),
        (
            DcpSaveScenario,
            (
                "When the writers are fewer than the ranks, they save through a group "
                "of their own, which setup starts and probes (`_probe`)."
            ),
        ),
        (
            DcpSaveScenario,
            (
                "Setup raises `ContextConflict` (`context_conflict`, exit 2) on every "
                "rank before it creates anything when a count of `writers` exceeds "
                "the rank count (`world_error`)."
            ),
        ),
        (
            DcpSaveScenario,
            (
                "When every rank writes, setup takes the same probe over the group of "
                "all ranks, so every layout's first timed save starts after it."
            ),
        ),
        (
            _dcp_errors,
            (
                "When given, `group_ranks` lists the job ranks of the save's group "
                "in group rank order, and the error names each failed rank "
                "by its job rank."
            ),
        ),
        (
            writer_ranks,
            (
                "so N writers on k nodes of equal rank counts put `ceil(N / k)` or "
                "fewer on each."
            ),
        ),
        (
            reduce_stragglers,
            (
                "A working rank ran ops, and on a B/s card other than "
                "`node_credited` of a part whose `IDLE_RANKS` row sets "
                "`zero_bytes_idle`, it moved bytes."
            ),
        ),
        (
            IdleRanks,
            (
                "Under `zero_bytes_idle`, a rank whose ops moved no bytes is idle too "
                "on a B/s card that does not credit bytes once per node."
            ),
        ),
    ],
)
def test_docstrings_state_the_writer_layout_rules(obj: object, literal: str) -> None:
    assert obj.__doc__ is not None
    assert literal in " ".join(obj.__doc__.split())


@pytest.mark.parametrize("writers", ["all", "per_node", 2, 4])
def test_dcp_save_op_meaning_across_writer_layouts(writers: str | int) -> None:
    """The op of phase `save` holds the wait for the writers on a rank that
    writes nothing, and every writer layout names the same op."""
    scenario = DcpSaveScenario()
    defaults = DcpSaveParams()
    params = DcpSaveParams.model_validate({"writers": writers})
    default = workload_for(scenario, defaults, scenario.phases(defaults))
    workload = workload_for(scenario, params, scenario.phases(params))
    op = "one rank's part in the save of one checkpoint"
    assert workload.op_unit == op
    assert workload.phase_op_unit == {}
    assert workload.synchronized is True
    meaning = op_meaning([("save", default), ("save", workload)])
    assert meaning == OpMeaning(op, True, "")


# Each rank's (node_rank, local_rank), in rank order.
TWO_BY_FOUR = [(n, lr) for n in range(2) for lr in range(4)]
THREE_BY_TWO = [(n, lr) for n in range(3) for lr in range(2)]


@pytest.mark.parametrize(
    ("places", "writers", "placement", "ranks"),
    [
        pytest.param(TWO_BY_FOUR, "all", "packed", list(range(8)), id="all"),
        pytest.param(TWO_BY_FOUR, "per_node", "packed", [0, 4], id="per_node"),
        pytest.param(TWO_BY_FOUR, 1, "packed", [0], id="one"),
        pytest.param(TWO_BY_FOUR, 1, "spread", [0], id="one-spread"),
        pytest.param(TWO_BY_FOUR, 4, "packed", [0, 1, 2, 3], id="packed-one-node"),
        pytest.param(TWO_BY_FOUR, 4, "spread", [0, 1, 4, 5], id="spread"),
        pytest.param(TWO_BY_FOUR, 5, "packed", [0, 1, 2, 3, 4], id="packed-spills"),
        pytest.param(TWO_BY_FOUR, 8, "spread", list(range(8)), id="spread-all"),
        pytest.param(THREE_BY_TWO, 4, "spread", [0, 1, 2, 4], id="spread-uneven"),
        pytest.param(THREE_BY_TWO, "per_node", "packed", [0, 2, 4], id="three-nodes"),
    ],
)
def test_writer_ranks_table(
    places: list[tuple[int, int]],
    writers: Any,
    placement: Any,
    ranks: list[int],
) -> None:
    assert checkpoint.writer_ranks(places, writers, placement) == ranks


def test_spread_without_a_count_of_writers_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sets = ["writers=per_node", "writer_placement=spread"]
    code, record = run(capsys, "checkpoint.dcp_save", tmp_path, *sets)
    assert (code, record["error"]["kind"]) == (2, "validation")
    assert record["error"]["details"] == [
        {
            "loc": "",
            "msg": "Value error, writer_placement=spread places a count of writers, "
            "and writers=per_node places its own, so set writers to a count",
        }
    ]


def test_more_writers_than_ranks_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("torch")
    sets = ["writers=2", "device=cpu", "target_bytes=1KiB", "events=1"]
    code, record = run(capsys, "checkpoint.dcp_save", tmp_path, *sets)
    assert (code, record["error"]["kind"]) == (2, "context_conflict")
    assert record["error"]["message"] == "writers=2 needs at least 2 ranks"


@pytest.mark.parametrize(
    ("group_ranks", "failures", "rank", "message"),
    [
        pytest.param(
            None,
            {
                3: (OSError(errno.EIO, "Input/output error"), StackSummary()),
                1: (OSError(errno.ENOSPC, "No space left on device"), StackSummary()),
            },
            1,
            "DCP failed on rank 1: OSError: [Errno 28] No space left on device; "
            "rank 3: OSError: [Errno 5] Input/output error (checkpoint ck/e0)",
            id="all",
        ),
        pytest.param(
            [0, 2],
            {
                1: (OSError(errno.ENOSPC, "No space left on device"), StackSummary()),
                0: (OSError(errno.EIO, "Input/output error"), StackSummary()),
            },
            0,
            "DCP failed on rank 0: OSError: [Errno 5] Input/output error; "
            "rank 2: OSError: [Errno 28] No space left on device (checkpoint ck/e0)",
            id="writers",
        ),
    ],
)
def test_dcp_failure_keeps_the_lowest_failed_rank(
    group_ranks: list[int] | None,
    failures: dict[int, tuple[BaseException, StackSummary]],
    rank: int,
    message: str,
) -> None:
    pytest.importorskip("torch")
    from torch.distributed.checkpoint.api import CheckpointException

    with (
        pytest.raises(ScenarioError) as raised,
        checkpoint._dcp_errors("ck/e0", group_ranks),
    ):
        raise CheckpointException("save failed", failures)

    error = raised.value
    assert (error.kind, error.rank, error.message) == (
        ErrorKind.SCENARIO_ERROR,
        rank,
        message,
    )


@pytest.mark.parametrize(
    "rank3",
    [
        pytest.param(ValueError("bad pickle"), id="decode"),
        pytest.param(OSError(errno.EIO, "Input/output error"), id="storage"),
        pytest.param(AssertionError("unread .metadata"), id="assertion"),
    ],
)
def test_dcp_failure_is_a_storage_error_whatever_its_class(
    rank3: BaseException,
) -> None:
    """A failed DCP save or load, where one rank's failure is a decoder error, an
    `OSError`, or an `AssertionError` beside another rank's ENOSPC, is the lowest
    failed rank's `scenario_error`, since an error of DCP says nothing of the bytes
    it read."""
    pytest.importorskip("torch")
    from torch.distributed.checkpoint.api import CheckpointException

    enospc = OSError(errno.ENOSPC, "No space left on device")
    failures: dict[int, tuple[BaseException, StackSummary]] = {
        3: (rank3, StackSummary()),
        1: (enospc, StackSummary()),
    }

    with pytest.raises(ScenarioError) as raised, checkpoint._dcp_errors("ck/e0"):
        raise CheckpointException("load failed", failures)

    words = traceback.format_exception_only(rank3)[-1].strip()
    assert (raised.value.kind, raised.value.rank, raised.value.message) == (
        ErrorKind.SCENARIO_ERROR,
        1,
        (
            "DCP failed on rank 1: OSError: [Errno 28] No space left on device; "
            f"rank 3: {words} (checkpoint ck/e0)"
        ),
    )


LIMIT = (
    "the client ran out of file descriptors, a client limit and not a storage "
    "error; raise RLIMIT_NOFILE or fs.file-max"
)
"""The words of `errors.fd_exhaustion` after the errno's name."""


def test_shard_reader_keeps_each_failed_open_and_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a list, a `_shard_reader` keeps the `Fault` of each failed open of a
    file that a save wrote, whether it raises ENOENT or EISDIR, also when the
    checkpoint and the saved names begin with a `./` that the path DCP opens
    drops, and of each failed call on an open file's stream, however DCP or torch
    then word the error, and marks the error with the file. An open of a file
    that no save wrote keeps nothing, whether it raises ENOENT or EISDIR. An open
    that raises EMFILE or ENFILE keeps the client limit's `ScenarioError`, of a
    saved file or not. The calls that work return what the stream returns, and a
    seek with a whence that the stream refuses with a `ValueError` keeps
    nothing."""
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ckpt").mkdir()
    (tmp_path / "ckpt" / "__0_0.distcp").write_bytes(b"shard")
    (tmp_path / "ckpt" / "__0_2.distcp").mkdir()
    (tmp_path / "ckpt" / "__0_3.distcp").mkdir()
    spent = {"__0_4.distcp": errno.EMFILE, "__0_5.distcp": errno.ENFILE}
    real_open = Path.open

    def out_of_fds(self: Path, *args: Any, **kwargs: Any) -> Any:
        if (code := spent.get(self.name)) is not None:
            raise OSError(code, os.strerror(code))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", out_of_fds)
    failed: list[Fault | ScenarioError] = []
    wrote = [".metadata", "__0_0.distcp", "__0_3.distcp", "__0_4.distcp"]
    reader = checkpoint._shard_reader("./ckpt", failed, {f"./ckpt/{n}" for n in wrote})

    def opened(name: str) -> Any:
        """The stream of `name` that DCP's reader opens, at the path it joins."""
        return reader.fs.create_stream(reader.fs.concat_path(reader.path, name), "rb")

    marks = []
    for name, error in [
        (".metadata", FileNotFoundError),
        ("__0_1.distcp", FileNotFoundError),
        ("__0_2.distcp", IsADirectoryError),
        ("__0_3.distcp", IsADirectoryError),
        ("__0_4.distcp", OSError),
        ("__0_5.distcp", OSError),
    ]:
        with pytest.raises(error) as raised, opened(name):
            pass
        marks.append(getattr(raised.value, checkpoint._SHARD))
    with opened("__0_0.distcp") as stream:
        head = stream.read(2)
        with pytest.raises(ValueError):
            stream.seek(0, 7)

    kept = [f if isinstance(f, Fault) else (type(f), str(f)) for f in failed]
    assert (marks, head, kept) == (
        [
            "ckpt/.metadata",
            "ckpt/__0_1.distcp",
            "ckpt/__0_2.distcp",
            "ckpt/__0_3.distcp",
            "ckpt/__0_4.distcp",
            "ckpt/__0_5.distcp",
        ],
        b"sh",
        [
            Fault("open", "ENOENT", "ckpt/.metadata"),
            Fault("open", "EISDIR", "ckpt/__0_3.distcp"),
            (ScenarioError, f"open of ckpt/__0_4.distcp raised EMFILE: {LIMIT}"),
            (ScenarioError, f"open of ckpt/__0_5.distcp raised ENFILE: {LIMIT}"),
        ],
    )


def test_shard_reader_keeps_a_failed_close_after_the_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `_shard_reader` keeps the `Fault` of an `OSError` that the close of a
    file's stream raises as a close of the file, after the fault of a read that
    failed in the block, and the fault of that read once, though its `OSError`
    leaves the block through the close."""
    pytest.importorskip("torch")
    from torch.distributed.checkpoint.filesystem import FileSystem

    class Stream:
        def __init__(self, path: Path) -> None:
            self.path = path

        def read(self, size: int) -> bytes:
            if self.path.name.startswith("read"):
                raise OSError(errno.EIO, "Input/output error")
            return b"shard"[:size]

    @contextmanager
    def opened(self: Any, path: Any, mode: str) -> Iterator[Stream]:
        try:
            yield Stream(Path(path))
        finally:
            if Path(path).name.endswith("close"):
                raise OSError(errno.ESTALE, "Stale file handle")

    monkeypatch.setattr(FileSystem, "create_stream", opened)
    failed: list[Fault | ScenarioError] = []
    reader = checkpoint._shard_reader("/w", failed)
    raised = []
    for name in ["read", "close", "read-close", "whole"]:
        try:
            with reader.fs.create_stream(f"/w/{name}", "rb") as stream:
                stream.read(2)
        except OSError as err:
            raised.append((name, err.strerror))

    assert (raised, failed) == (
        [
            ("read", "Input/output error"),
            ("close", "Stale file handle"),
            ("read-close", "Stale file handle"),
        ],
        [
            Fault("read", "EIO", "/w/read"),
            Fault("close", "ESTALE", "/w/close"),
            Fault("read", "EIO", "/w/read-close"),
            Fault("close", "ESTALE", "/w/read-close"),
        ],
    )


@pytest.mark.parametrize("file", ["__0_0.distcp", ".metadata"])
def test_dcp_verify_counts_a_failed_close_of_a_read_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    file: str,
) -> None:
    """The close of the read stream of a shard file or of `.metadata` that raises
    EIO in `dcp_save`'s verify, after every read of the file returned, is a
    storage fault of verify, so the run fails with `scenario_error` naming the
    close and no fresh save judges the checkpoint as wrong data."""
    pytest.importorskip("torch")
    from torch.distributed.checkpoint.filesystem import FileSystem

    target = tmp_path / "target"
    real, verify = FileSystem.create_stream, DcpSaveScenario.verify
    verifying: list[bool] = []

    @contextmanager
    def close_fails(self: Any, path: Any, mode: str) -> Iterator[Any]:
        with real(self, path, mode) as stream:
            yield stream
        planted = Path(path).name == file and Path(path).is_relative_to(target)
        if verifying and mode == "rb" and planted:
            raise OSError(errno.EIO, "planted close failure")

    def verify_closing_with_eio(self: Any, ctx: RunContext, params: Any) -> None:
        verifying.append(True)
        verify(self, ctx, params)

    monkeypatch.setattr(FileSystem, "create_stream", close_fails)
    monkeypatch.setattr(DcpSaveScenario, "verify", verify_closing_with_eio)
    sets = ["device=cpu", "target_bytes=64KiB", "events=1", "cache=as-is"]
    code, record = run(capsys, "checkpoint.dcp_save", tmp_path, *sets)

    closed = target / "prism-checkpoint" / record["run_id"] / "ckpt-0" / file
    words = (
        f"verify faults: close EIO 1, first verify: close of {closed} raised EIO; "
        "0 of 1 checkpoints checked"
    )
    error = record["error"]
    assert (code, error["kind"], error["message"]) == (4, "scenario_error", words)


@pytest.mark.parametrize(
    ("call", "code", "raised", "kept"),
    [
        pytest.param(
            "readinto",
            errno.EIO,
            (OSError, "[Errno 5] Input/output error"),
            [Fault("read", "EIO", "/w/rank0.pt")],
            id="read-eio",
        ),
        pytest.param(
            "seek",
            errno.ESTALE,
            (OSError, "[Errno 116] Stale file handle"),
            [Fault("read", "ESTALE", "/w/rank0.pt")],
            id="seek-estale",
        ),
        pytest.param(
            "seek",
            errno.EINVAL,
            (ValueError, "seek to an offset the file cannot have"),
            [],
            id="seek-before-start",
        ),
        pytest.param(
            "readinto",
            errno.EMFILE,
            (OSError, "[Errno 24] Too many open files"),
            [(ScenarioError, f"read of /w/rank0.pt raised EMFILE: {LIMIT}")],
            id="read-out-of-fds",
        ),
    ],
)
def test_a_failed_read_of_the_stream_is_kept(
    call: str,
    code: int,
    raised: tuple[type[Exception], str],
    kept: list[Fault | tuple[type[Exception], str]],
) -> None:
    """A call on a `_Reads` stream that raises an `OSError` keeps its `Fault`, as a
    read of the stream's file, or for an EMFILE the client limit's
    `ScenarioError`, before it raises the `OSError`, but a seek that lseek(2)
    refuses with EINVAL, to an offset before the file's start, keeps nothing and
    raises the decode's `ValueError`."""

    class Failing:
        def readinto(self, buffer: bytearray) -> int:
            raise OSError(code, os.strerror(code))

        def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
            raise OSError(code, os.strerror(code))

    failed: list[Fault | ScenarioError] = []
    stream = checkpoint._Reads(Failing(), "/w/rank0.pt", failed)

    with pytest.raises(Exception) as error:
        getattr(stream, call)(bytearray(4) if call == "readinto" else -649)

    got = [f if isinstance(f, Fault) else (type(f), str(f)) for f in failed]
    assert ((type(error.value), str(error.value)), got) == (raised, kept)


class _FailsOnce:
    """A file object over `file` whose first `readinto` raises `error`, with each
    method that torch's zip reader calls defined on the class and its attributes
    in `__slots__`, as `_Reads` keeps them. `reads_after` counts the calls of
    `read` after that `readinto`. With `stale`, that `readinto` first sets and
    deletes an attribute of the class `stale`, which gives the class a new type
    version, so the next lookup of each name on it misses CPython's type cache."""

    __slots__ = ("_error", "_file", "_stale", "reads_after")

    def __init__(
        self, file: io.BufferedReader, error: OSError, stale: Any = None
    ) -> None:
        self._file = file
        self._error: OSError | None = error
        self._stale = stale
        self.reads_after = 0

    def read(self, size: int = -1) -> bytes:
        if self._error is None:
            self.reads_after += 1
        return self._file.read(size)

    def readinto(self, buffer: Any) -> int:
        if (error := self._error) is not None:
            self._error = None
            if (stale := self._stale) is not None:
                stale.prism_stale = None
                del stale.prism_stale
            raise error
        return self._file.readinto(buffer)

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        return self._file.seek(offset, whence)

    def tell(self) -> int:
        return self._file.tell()


@pytest.mark.parametrize("stale", [False, True], ids=["cache-as-is", "cache-missed"])
def test_a_readinto_that_torch_reads_past_fails_the_load(
    tmp_path: Path, stale: bool
) -> None:
    """torch.load of a `_Reads` whose stream's first `readinto` raises EIO raises
    that error, or an error raised from it, though torch's zip reader then reads
    again with `read`, once, while that error is pending, and the list keeps the
    read's `Fault` once. With `stale`, the failed `readinto` first gives `_Reads`
    a new type version, so each lookup on the `_Reads` in that `read` misses
    CPython's type cache. The load runs with the garbage collector off, because a
    collection while that error is pending reports it as unraisable and clears
    it, and torch.load then raises nothing."""
    torch = pytest.importorskip("torch")
    path = tmp_path / "rank0.pt"
    torch.save({"layer0000.weight": torch.arange(4096.0)}, path)
    planted = OSError(errno.EIO, os.strerror(errno.EIO))
    failed: list[Fault | ScenarioError] = []
    cls = checkpoint._Reads if stale else None

    with open(path, "rb") as file, pytest.raises(Exception) as raised:
        fails = _FailsOnce(file, planted, cls)
        stream = checkpoint._Reads(fails, str(path), failed)
        gc.disable()
        try:
            torch.load(stream, map_location="cpu", weights_only=True)
        finally:
            gc.enable()

    chained = any(e is planted for e in error_chain(raised.value))
    kept = [Fault("read", "EIO", str(path))]
    assert (chained, failed, fails.reads_after) == (True, kept, 1)


UNREAD = {
    Finding(None, "verify", "unjudged", None, "read EIO"): Kept(
        1, "verify: read of /w/rank0.pt raised EIO"
    ),
    Finding(None, "verify", "unread", None, "read EIO"): Kept(
        1, "verify: read of /w/rank0.pt raised EIO"
    ),
}
"""The findings of one file whose read's EIO left it unjudged: the check's own
`unjudged`, and the stage's read that the fault left `unread`."""

JUDGED_NONE = Finding(None, "verify", "judged", None, "")
"""The `judged` finding of a check of wrong data, which counts 0 when it is made."""

READ_FILES = Finding(None, "verify", "read", None, "", "files")
"""The stage's reads in `files` that a check judged, 0 when it is made."""

JUDGED = {JUDGED_NONE: Kept(1, ""), READ_FILES: Kept(1, "")}
"""The findings of one file that a check judged and found holding the seeded state:
the check's own `judged`, and the stage's read in `files`."""

CHANGED = {
    **JUDGED,
    Finding(None, "verify", "wrong", None, ""): Kept(
        1, "/w/rank0.pt differs from the seeded state dict at tensor layer0000.weight"
    ),
}
"""The findings of one file that a check judged and found changed."""

MET = {
    Finding(None, "verify", "fault", None, "read EIO"): Kept(
        1, "verify: read of /w/rank0.pt raised EIO"
    )
}
"""The finding of a read's EIO that a check counts beside a judged read."""

KEPT: dict[str, Fault | ScenarioError] = {
    "eio": Fault("read", "EIO", "/w/rank0.pt"),
    "estale": Fault("read", "ESTALE", "/w/rank0.pt"),
    "emfile": ScenarioError(
        ErrorKind.SCENARIO_ERROR, f"read of /w/rank0.pt raised EMFILE: {LIMIT}"
    ),
    "enfile": ScenarioError(
        ErrorKind.SCENARIO_ERROR, f"read of /w/rank0.pt raised ENFILE: {LIMIT}"
    ),
}
"""What a decode's list gets for each failed call that a load row names before
its end, as `eio+intact`."""


@pytest.mark.parametrize(
    ("loads", "fresh_fails", "calls", "result", "found"),
    [
        pytest.param(["intact"], False, ["load 1", "judge"], True, JUDGED, id="intact"),
        pytest.param(
            ["changed"], False, ["load 1", "judge"], False, CHANGED, id="changed"
        ),
        pytest.param(
            ["bad"],
            True,
            ["load 1", "fresh"],
            (ScenarioError, "cannot decode /w/rank0.pt: RuntimeError: bad zip 1"),
            {},
            id="fresh-fails",
        ),
        pytest.param(["read"], False, ["load 1"], False, UNREAD, id="read-failed"),
        pytest.param(
            ["stale"],
            False,
            ["load 1"],
            (OSError, "[Errno 116] Stale file handle"),
            {},
            id="unread-oserror",
        ),
        pytest.param(
            ["bad", "bad"],
            False,
            ["load 1", "fresh", "load 2"],
            False,
            {
                **JUDGED,
                Finding(None, "verify", "wrong", None, ""): Kept(
                    1,
                    "/w/rank0.pt does not decode, but a fresh save of the same state "
                    "does: cannot decode /w/rank0.pt: RuntimeError: bad zip 2",
                ),
            },
            id="fails-again",
        ),
        pytest.param(
            ["bad", "changed"],
            False,
            ["load 1", "fresh", "load 2", "judge"],
            (ScenarioError, "cannot decode /w/rank0.pt: RuntimeError: bad zip 1"),
            CHANGED,
            id="decodes-again",
        ),
        pytest.param(
            ["bad", "intact"],
            False,
            ["load 1", "fresh", "load 2", "judge"],
            (ScenarioError, "cannot decode /w/rank0.pt: RuntimeError: bad zip 1"),
            JUDGED,
            id="decodes-again-intact",
        ),
        pytest.param(
            ["bad", "read"],
            False,
            ["load 1", "fresh", "load 2"],
            False,
            UNREAD,
            id="read-fails-again",
        ),
        pytest.param(
            ["bad", "stale"],
            False,
            ["load 1", "fresh", "load 2"],
            (OSError, "[Errno 116] Stale file handle"),
            {},
            id="unread-oserror-again",
        ),
        pytest.param(
            ["spent"],
            False,
            ["load 1"],
            (ScenarioError, f"read of /w/rank0.pt raised EMFILE: {LIMIT}"),
            {},
            id="out-of-fds",
        ),
        pytest.param(
            ["bad", "spent"],
            False,
            ["load 1", "fresh", "load 2"],
            (ScenarioError, f"read of /w/rank0.pt raised EMFILE: {LIMIT}"),
            {},
            id="out-of-fds-again",
        ),
        pytest.param(
            ["eio+intact"],
            False,
            ["load 1", "judge"],
            False,
            {**JUDGED, **MET},
            id="read-again-intact",
        ),
        pytest.param(
            ["eio+changed"],
            False,
            ["load 1", "judge"],
            False,
            {**CHANGED, **MET},
            id="read-again-changed",
        ),
        pytest.param(
            ["eio+garbled"],
            False,
            ["load 1", "judge"],
            (ScenarioError, "cannot judge /w/rank0.pt: MemoryError: "),
            UNREAD,
            id="read-again-unjudged",
        ),
        pytest.param(
            ["emfile+intact"],
            False,
            ["load 1", "judge"],
            (ScenarioError, f"read of /w/rank0.pt raised EMFILE: {LIMIT}"),
            JUDGED,
            id="out-of-fds-read-again",
        ),
        pytest.param(
            ["emfile+eio+bad"],
            False,
            ["load 1"],
            (ScenarioError, f"read of /w/rank0.pt raised EMFILE: {LIMIT}"),
            UNREAD,
            id="out-of-fds-then-read-failed",
        ),
        pytest.param(
            ["eio+emfile+bad"],
            False,
            ["load 1"],
            (ScenarioError, f"read of /w/rank0.pt raised EMFILE: {LIMIT}"),
            UNREAD,
            id="read-failed-then-out-of-fds",
        ),
        pytest.param(
            ["emfile+enfile+bad"],
            False,
            ["load 1"],
            (ScenarioError, f"read of /w/rank0.pt raised EMFILE: {LIMIT}"),
            {},
            id="out-of-fds-twice",
        ),
        pytest.param(
            ["eio+estale+bad"],
            False,
            ["load 1"],
            False,
            {
                **UNREAD,
                Finding(None, "verify", "fault", None, "read ESTALE"): Kept(
                    1, "verify: read of /w/rank0.pt raised ESTALE"
                ),
            },
            id="two-reads-failed",
        ),
        pytest.param(
            ["bad", "eio+intact"],
            False,
            ["load 1", "fresh", "load 2", "judge"],
            (ScenarioError, "cannot decode /w/rank0.pt: RuntimeError: bad zip 1"),
            {**JUDGED, **MET},
            id="decodes-again-after-a-read-failed",
        ),
        pytest.param(
            ["bad", "emfile+intact"],
            False,
            ["load 1", "fresh", "load 2", "judge"],
            (ScenarioError, "cannot decode /w/rank0.pt: RuntimeError: bad zip 1"),
            JUDGED,
            id="decodes-again-out-of-fds",
        ),
    ],
)
def test_failed_decode_is_judged_by_a_fresh_save(
    loads: list[str],
    fresh_fails: bool,
    calls: list[str],
    result: bool | tuple[type[Exception], str],
    found: dict[Finding, Kept],
) -> None:
    """A decode of a saved file that returns a state is judged, and the judgment
    is returned. One that fails after a read failed counts the read's fault and no
    judgment, one that fails after a read ran out of file descriptors raises the
    read's client limit and judges nothing, and an `OSError` of the decode that no
    read raised is raised. One that fails after every read returned is judged by
    a fresh save of the same state and a second decode of the file: wrong data, in
    the second decode's words, when the fresh save decodes and the file fails
    again, and a failed read of the second decode counts or raises as one of the
    first does. When the fresh save fails, nothing is judged and the first
    decode's `scenario_error` is raised, and when the file decodes the second
    time, its state is judged and then that error is raised.

    A decode that returns a state after a read failed, as a reader that reads
    again does, has the state judged and the read's fault counted beside it, and
    returns False, or raises the client limit of a read that ran out of file
    descriptors once the state is judged. Every fault of a decode counts, the
    first as a read left unjudged when no state of the decode was judged, also
    when the judgment raises, and the list's first client limit is raised
    whatever the list holds before or after it. A second decode that returns a
    state after a read failed counts the fault beside its judgment, and the first
    decode's error is raised, not the second decode's client limit."""
    store = Store()
    check = Check(store, "verify", None, frozenset(), frozenset(), "files")
    made: list[str] = []
    outcomes = iter(loads)
    count = itertools.count(1)

    def load(failed: list[Fault | ScenarioError]) -> dict[str, str]:
        n = next(count)
        made.append(f"load {n}")
        *calls, outcome = next(outcomes).split("+")
        failed.extend(KEPT[c] for c in calls)
        if outcome in ("intact", "changed", "garbled"):
            return {"layer0000.weight": outcome}
        if outcome == "stale":
            raise OSError(errno.ESTALE, os.strerror(errno.ESTALE))
        if outcome == "spent":
            limit = f"read of /w/rank0.pt raised EMFILE: {LIMIT}"
            failed.append(ScenarioError(ErrorKind.SCENARIO_ERROR, limit))
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))
        if outcome == "read":
            failed.append(Fault("read", "EIO", "/w/rank0.pt"))
        words = f"cannot decode /w/rank0.pt: RuntimeError: bad zip {n}"
        raise ScenarioError(ErrorKind.SCENARIO_ERROR, words)

    def fresh() -> None:
        made.append("fresh")
        if fresh_fails:
            raise MemoryError

    def judge(state: dict[str, str]) -> bool:
        made.append("judge")
        if state["layer0000.weight"] == "garbled":
            words = "cannot judge /w/rank0.pt: MemoryError: "
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, words)
        words = (
            "/w/rank0.pt differs from the seeded state dict at tensor layer0000.weight"
        )
        check.read(
            state, lambda s: None if s["layer0000.weight"] == "intact" else words
        )
        return state["layer0000.weight"] == "intact"

    got: Any = "unset"
    if isinstance(result, bool):
        got = checkpoint._decoded(check, "/w/rank0.pt", load, fresh, judge)
    else:
        with pytest.raises(result[0]) as error:
            checkpoint._decoded(check, "/w/rank0.pt", load, fresh, judge)
        assert (type(error.value), str(error.value)) == result
    own, named = findings(store)
    assert (got, made, own, named) == (
        result if isinstance(result, bool) else "unset",
        calls,
        {JUDGED_NONE: Kept(0, ""), READ_FILES: Kept(0, ""), **found},
        {},
    )


def _named_in_metadata(ckpt: Path, *names: str) -> None:
    """Write a DCP `.metadata` in `ckpt` whose storage data names each file of
    `names`, through DCP's own `FileSystemWriter.finish`, and create each file."""
    from torch.distributed.checkpoint.filesystem import FileSystemWriter, _StorageInfo
    from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex
    from torch.distributed.checkpoint.storage import WriteResult

    results = [
        [WriteResult(MetadataIndex(f"t{i}"), 0, _StorageInfo(name, 0, 0))]
        for i, name in enumerate(names)
    ]
    FileSystemWriter(str(ckpt)).finish(Metadata(state_dict_metadata={}), results)
    for name in names:
        (ckpt / name).touch()


def test_dcp_load_checks_shard_count_before_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A kept checkpoint whose `.metadata` names the shards of 2 ranks fails a
    1-rank load with `validation` before the GPU check."""
    torch = pytest.importorskip("torch")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _named_in_metadata(ckpt, "__0_0.distcp", "__1_0.distcp")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)

    sets = [f"checkpoint_dir={ckpt}", "events=1"]
    code, record = run(capsys, "checkpoint.dcp_load", tmp_path, *sets)
    message = (
        f"{ckpt} holds the shards of 2 ranks, not 1; checkpoint.dcp_load_full loads "
        "it on any number of ranks"
    )
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        2,
        "validation",
        message,
    )


def test_dcp_load_truncated_shard_exits_4(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("torch")
    sets = ["device=cpu", "target_bytes=1MiB"]
    _, saved = run(capsys, "checkpoint.dcp_save", tmp_path, *sets, "keep=true")
    ckpt = tmp_path / "target" / "prism-checkpoint" / saved["run_id"] / "ckpt-0"
    os.truncate(ckpt / "__0_0.distcp", 1000)

    sets += [f"checkpoint_dir={ckpt}", "cache=as-is"]
    code, record = run(capsys, "checkpoint.dcp_load", tmp_path, *sets)
    error = record["error"]
    # torch raises EOFError with a CUDA device visible and RuntimeError without one
    # (measured with torch 2.14.1), and PRISM must fail the run the same way.
    assert (code, record["status"], error["kind"]) == (4, "failed", "scenario_error")
    assert error["message"].startswith("DCP failed on rank 0: ")
    assert error["message"].endswith(
        f" reading {ckpt / '__0_0.distcp'} (checkpoint {ckpt})"
    )


def test_torch_load_truncated_file_names_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("torch")
    sets = ["device=cpu", "target_bytes=1MiB", "events=1"]
    _, saved = run(capsys, "checkpoint.torch_save", tmp_path, *sets, "keep=true")
    path = (
        tmp_path
        / "target"
        / "prism-checkpoint"
        / saved["run_id"]
        / "ckpt-0"
        / "rank0.pt"
    )
    os.truncate(path, 1000)

    sets += [f"checkpoint_dir={path.parent}", "cache=as-is"]
    code, record = run(capsys, "checkpoint.torch_load", tmp_path, *sets)
    error = record["error"]
    assert (code, record["status"], error["kind"]) == (4, "failed", "scenario_error")
    assert error["message"].startswith(f"cannot decode {path}: ")


@pytest.mark.parametrize(
    ("cls", "file", "source"),
    [
        pytest.param(TorchSaveScenario, "rank0.pt", "/ckpt-0/rank0.pt", id="torch"),
        pytest.param(DcpSaveScenario, "__0_0.distcp", "/ckpt-0", id="dcp"),
    ],
)
def test_verify_catches_flipped_byte(
    cls: Any,
    file: str,
    source: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("torch")
    verify = cls.verify

    def flip_then_verify(self: Any, ctx: RunContext, params: CheckpointParams) -> None:
        for path in ctx.target.rglob(file):
            flip_middle_byte(path)
        verify(self, ctx, params)

    monkeypatch.setattr(cls, "verify", flip_then_verify)
    code, record = run(capsys, cls.name, tmp_path, "device=cpu", "target_bytes=1MiB")
    error = record["error"]
    assert (code, error["kind"]) == (4, "verify_mismatch")
    assert f"{source} differs from the seeded state dict at tensor" in error["message"]
    assert list((tmp_path / "target").iterdir()) == []


def test_dcp_verify_keeps_an_earlier_mismatch_over_a_later_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A checkpoint whose digest differs fails the run as `verify_mismatch` even
    when a later checkpoint's digest raises another error."""
    pytest.importorskip("torch")
    verify, differs = DcpSaveScenario.verify, checkpoint._differs

    def flip_then_verify(self: Any, ctx: RunContext, params: DcpSaveParams) -> None:
        for path in ctx.target.rglob("ckpt-0/__0_0.distcp"):
            flip_middle_byte(path)
        verify(self, ctx, params)

    def differs_or_fail(digests: Any, ckpt: str, local: Any) -> str | None:
        if ckpt.endswith("ckpt-1"):
            raise OSError(errno.EIO, "Input/output error")
        return differs(digests, ckpt, local)

    monkeypatch.setattr(DcpSaveScenario, "verify", flip_then_verify)
    monkeypatch.setattr(checkpoint, "_differs", differs_or_fail)
    sets = ["device=cpu", "target_bytes=1MiB", "events=2"]
    code, record = run(capsys, "checkpoint.dcp_save", tmp_path, *sets)
    error = record["error"]
    assert (code, error["kind"]) == (4, "verify_mismatch")
    assert "/ckpt-0 differs from the seeded state dict at tensor" in error["message"]


def test_torch_save_verify_keeps_a_later_mismatch_over_a_read_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A first checkpoint whose read raises EIO leaves verify to load the second,
    whose changed tensor fails the run as `verify_mismatch`, with the read fault of
    the first after it, as verify's storage faults, since the first was never read
    whole. A first checkpoint that cannot be decoded is itself a mismatch when a
    fresh save decodes (`test_timed_save_that_does_not_decode_is_a_mismatch`)."""
    torch = pytest.importorskip("torch")
    verify = TorchSaveScenario.verify
    reads = checkpoint._Reads

    class Eio:
        def __getattr__(self, name: str) -> Any:
            def call(*args: Any, **kwargs: Any) -> Any:
                raise OSError(errno.EIO, os.strerror(errno.EIO))

            return call

    def damage_then_verify(self: Any, ctx: RunContext, params: TorchSaveParams) -> None:
        [first] = ctx.target.rglob("ckpt-0/rank0.pt")
        [second] = ctx.target.rglob("ckpt-1/rank0.pt")
        state = torch.load(second, weights_only=True)
        state["layer0000.weight"].view(-1)[0] += 1
        torch.save(state, second)

        def eio_on_first(
            stream: Any, path: str, failed: list[Fault | ScenarioError]
        ) -> Any:
            return reads(Eio() if path == str(first) else stream, path, failed)

        monkeypatch.setattr(checkpoint, "_Reads", eio_on_first)
        verify(self, ctx, params)

    monkeypatch.setattr(TorchSaveScenario, "verify", damage_then_verify)
    sets = ["device=cpu", "target_bytes=1MiB", "events=2"]
    code, record = run(capsys, "checkpoint.torch_save", tmp_path, *sets)

    ckpt = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
    error = record["error"]
    assert (code, error["kind"]) == (4, "verify_mismatch")
    assert error["message"] == (
        f"{ckpt}/ckpt-1/rank0.pt differs from the seeded state dict at tensor "
        "layer0000.weight (blake2b); verify faults: read EIO 1, first verify: read "
        f"of {ckpt}/ckpt-0/rank0.pt raised EIO; 1 of 2 files checked"
    )


def test_torch_save_verify_counts_a_failed_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A close of a saved file's fd that fails with EIO in `torch_save`'s verify
    is a storage fault of verify, though the file decoded and matched: the run
    fails with `scenario_error` naming the close and records no bound on the
    distinct data."""
    pytest.importorskip("torch")
    real, verify = faults.close_fault, TorchSaveScenario.verify

    def close_with_eio(fd: int, path: str | Path) -> Fault | None:
        return real(fd, path) or Fault("close", "EIO", str(path))

    def verify_closing_with_eio(self: Any, ctx: RunContext, params: Any) -> None:
        monkeypatch.setattr(checkpoint, "close_fault", close_with_eio)
        verify(self, ctx, params)

    monkeypatch.setattr(TorchSaveScenario, "verify", verify_closing_with_eio)
    sets = ["device=cpu", "target_bytes=64KiB", "events=1", "cache=as-is"]
    code, record = run(capsys, "checkpoint.torch_save", tmp_path, *sets)

    run_dir = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
    words = (
        f"verify faults: close EIO 1, first verify: close of {run_dir}/ckpt-0/"
        "rank0.pt raised EIO; 1 of 1 files checked"
    )
    error = record["error"]
    assert (code, error["kind"], error["message"], record["data_pattern"]) == (
        4,
        "scenario_error",
        words,
        "seeded:0",
    ), error


def test_torch_save_verify_counts_a_file_whose_open_raised_as_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Of 2 saved files, verify's open of the first meets EIO and its open of the
    second runs out of descriptors. The run fails with the raise, followed by the
    EIO as a storage error of verify, which counts the first file unread and the
    second as skipped."""
    pytest.importorskip("torch")
    real, verify = faults.open_fd, TorchSaveScenario.verify

    def open_fd(path: str | Path, flags: int = os.O_RDONLY) -> int | Fault:
        if "/ckpt-0/" in str(path):
            return Fault("open", "EIO", str(path))
        if "/ckpt-1/" in str(path):
            later_error("EMFILE", str(path))
        return real(path, flags)

    def verify_planted(self: Any, ctx: RunContext, params: Any) -> None:
        monkeypatch.setattr(checkpoint, "open_fd", open_fd)
        verify(self, ctx, params)

    monkeypatch.setattr(TorchSaveScenario, "verify", verify_planted)
    sets = ["device=cpu", "target_bytes=64KiB", "events=2", "cache=as-is"]
    code, record = run(capsys, "checkpoint.torch_save", tmp_path, *sets)

    run_dir = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
    error = record["error"]
    assert (code, error["kind"], error["message"]) == (
        4,
        "scenario_error",
        (
            f"open of {run_dir}/ckpt-1/rank0.pt {EMFILE_WORDS}; rank 0 also failed, "
            f"scenario_error: verify faults: open EIO 1, first verify: open of "
            f"{run_dir}/ckpt-0/rank0.pt raised EIO; 0 of 2 files checked"
        ),
    ), error


def test_dcp_save_verify_counts_a_checkpoint_whose_judgment_raised_as_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Of 2 DCP checkpoints, verify's decode of the first meets an EIO that its
    reader keeps, and its decode of the second raises EIO before any read. The
    run fails with the second's error, followed by the first's EIO as a storage
    error of verify, which counts the first checkpoint checked and the second,
    whose judgment raised before it counted, as skipped. Without the plan of
    each judgment, the second would leave the total, as `1 of 1 checkpoints`."""
    pytest.importorskip("torch")
    real = checkpoint._shard_reader

    def reader(ckpt: str, failed: list[Any] | None = None, saved: Any = ()) -> Any:
        name = os.path.basename(ckpt)
        if failed is not None and name == "ckpt-0":
            failed.append(Fault("read", "EIO", f"{ckpt}/.metadata"))
        if failed is not None and name == "ckpt-1":
            raise OSError(errno.EIO, "planted", f"{ckpt}/.metadata")
        return real(ckpt, failed, saved)

    monkeypatch.setattr(checkpoint, "_shard_reader", reader)
    sets = ["device=cpu", "target_bytes=64KiB", "events=2", "cache=as-is"]
    code, record = run(capsys, "checkpoint.dcp_save", tmp_path, *sets)

    run_dir = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
    error = record["error"]
    assert (code, error["kind"], error["message"]) == (
        4,
        "scenario_error",
        (
            f"[Errno 5] planted: '{run_dir}/ckpt-1/.metadata'; rank 0 also failed, "
            f"scenario_error: verify faults: read EIO 1, first verify: read of "
            f"{run_dir}/ckpt-0/.metadata raised EIO; 1 of 2 checkpoints checked"
        ),
    ), error


@pytest.mark.parametrize(
    ("save", "load", "file", "source"),
    [
        ("torch_save", "torch_load", "rank0.pt", "/rank0.pt"),
        ("dcp_save", "dcp_load", "__0_0.distcp", ""),
        ("dcp_save", "dcp_load_full", "__0_0.distcp", ""),
    ],
)
def test_load_verify_catches_flipped_byte(
    save: str,
    load: str,
    file: str,
    source: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("torch")
    sets = ["device=cpu", "target_bytes=1MiB", "events=1"]
    _, saved = run(capsys, f"checkpoint.{save}", tmp_path, *sets, "keep=true")
    ckpt = tmp_path / "target" / "prism-checkpoint" / saved["run_id"] / "ckpt-0"
    flip_middle_byte(ckpt / file)

    sets += [f"checkpoint_dir={ckpt}", "cache=as-is"]
    code, record = run(capsys, f"checkpoint.{load}", tmp_path, *sets)
    error = record["error"]
    assert (code, error["kind"]) == (4, "verify_mismatch")
    assert error["message"].startswith(f"load 1 of {ckpt}{source} differs")
    assert (ckpt / file).exists()


LOADER = "torch.distributed.checkpoint.state_dict_loader"


@pytest.mark.parametrize(
    ("save", "load", "owner", "file", "events", "damaged"),
    [
        ("torch_save", "torch_load", "torch", "/rank0.pt", 2, 1),
        ("dcp_save", "dcp_load", LOADER, "", 2, 1),
        ("dcp_save", "dcp_load", LOADER, "", 3, 2),
        ("dcp_save", "dcp_load_full", LOADER, "", 2, 1),
        ("dcp_save", "dcp_load_full", LOADER, "", 3, 2),
        (None, "torch_load", "torch", "/rank0.pt", 2, 2),
        (None, "dcp_load", LOADER, "", 3, 3),
        (None, "torch_load", "torch", "/rank0.pt", 5, 3),
        (None, "dcp_load", LOADER, "", 5, 2),
        (None, "dcp_load_full", LOADER, "", 5, 2),
    ],
)
def test_load_verify_catches_a_wrong_load(
    save: str | None,
    load: str,
    owner: str,
    file: str,
    events: int,
    damaged: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Load `damaged` returns one changed element and the others load whole, so only
    a judgment of that load fails the run, and the error names the
    checkpoint of that load: the kept one `save` wrote, or without `save` the
    load's own `ckpt-<i>`. The record keeps no distinct bound, which only a
    checkpoint whose loads verify passed may give."""
    pytest.importorskip("torch")
    module = importlib.import_module(owner)
    real = module.load
    calls = itertools.count(1)

    def damaged_load(*args: Any, **kwargs: Any) -> Any:
        got = real(*args, **kwargs)
        if next(calls) == damaged:
            state = got if got is not None else args[0]
            tensor = next(iter(state.values()))
            local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
            local.view(-1)[0] += 1
        return got

    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", f"events={events}"]
    runs = tmp_path / "target" / "prism-checkpoint"
    kept = None
    if save is not None:
        _, saved = run(capsys, f"checkpoint.{save}", tmp_path, *sets, "keep=true")
        kept = runs / saved["run_id"] / "ckpt-0"
        sets.append(f"checkpoint_dir={kept}")
    monkeypatch.setattr(module, "load", damaged_load)
    code, record = run(capsys, f"checkpoint.{load}", tmp_path, *sets)
    ckpt = kept or runs / record["run_id"] / f"ckpt-{damaged - 1}"
    error = record["error"]
    assert (code, error["kind"], record["data_pattern"]) == (
        4,
        "verify_mismatch",
        "seeded:0",
    )
    assert error["message"].startswith(f"load {damaged} of {ckpt}{file} differs")


@pytest.mark.parametrize("scenario", ["dcp_load", "dcp_load_full"])
@pytest.mark.parametrize(
    ("events", "skipped"), [(1, 1), (2, 1), (3, 3), (5, 2), (5, 4)]
)
def test_dcp_load_that_writes_nothing_fails_verify(
    scenario: str,
    events: int,
    skipped: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Only a copy that held zeros before load `skipped` shows that it wrote nothing.
    pytest.importorskip("torch")
    loader = importlib.import_module(LOADER)
    real = loader.load
    calls = itertools.count(1)

    def skipping_load(*args: Any, **kwargs: Any) -> None:
        if next(calls) != skipped:
            real(*args, **kwargs)

    sets = ["device=cpu", "target_bytes=1MiB"]
    _, saved = run(capsys, "checkpoint.dcp_save", tmp_path, *sets, "keep=true")
    ckpt = tmp_path / "target" / "prism-checkpoint" / saved["run_id"] / "ckpt-0"
    monkeypatch.setattr(loader, "load", skipping_load)
    sets += [f"checkpoint_dir={ckpt}", "cache=as-is", f"events={events}"]
    code, record = run(capsys, f"checkpoint.{scenario}", tmp_path, *sets)
    assert (code, record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"load {skipped} of {ckpt} differs from the seeded state dict "
            "at tensor layer0000.weight (blake2b)",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize("scenario", ["dcp_load", "dcp_load_full"])
@pytest.mark.parametrize("events", [1, 2, 3])
def test_dcp_last_load_that_decodes_a_non_tensor_fails_verify(
    scenario: str,
    events: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When `.metadata` types a key as bytes, DCP's `DefaultLoadPlanner.load_bytes`
    assigns the result of `torch.load` to that key in the destination state dict.
    A successful load can thus leave a non-tensor. The phase still counts the
    seeded state's bytes."""
    pytest.importorskip("torch")
    loader = importlib.import_module(LOADER)
    real = loader.load
    calls = itertools.count(1)

    def non_tensor_load(state: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        real(state, *args, **kwargs)
        if next(calls) == events:
            state[min(state)] = b"not a tensor"

    monkeypatch.setattr(loader, "load", non_tensor_load)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", f"events={events}"]
    code, record = run(capsys, f"checkpoint.{scenario}", tmp_path, *sets)
    ckpt = (
        tmp_path
        / "target"
        / "prism-checkpoint"
        / record["run_id"]
        / f"ckpt-{events - 1}"
    )
    assert (
        code,
        [(p["ops"], p["logical_bytes"]) for p in record["phases"]],
        record["error"],
    ) == (
        4,
        [(events, events * 1048576)],
        {
            "kind": "verify_mismatch",
            "message": f"load {events} of {ckpt} decodes to a dict, not a state dict of tensors",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("scenario", "owner", "file"),
    [
        pytest.param("torch_load", "torch", "/rank0.pt", id="torch_load"),
        pytest.param("dcp_load", LOADER, "", id="dcp_load"),
    ],
)
def test_a_wrong_load_takes_precedence_over_a_later_load_error(
    scenario: str,
    owner: str,
    file: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A mismatch in load 2 leads the error, with load 3's EIO in its notes."""
    pytest.importorskip("torch")
    module = importlib.import_module(owner)
    real = module.load
    calls = itertools.count(1)

    def damaged_load(*args: Any, **kwargs: Any) -> Any:
        call = next(calls)
        if call == 3:
            raise OSError(errno.EIO, "planted")
        got = real(*args, **kwargs)
        if call == 2:
            state = got if got is not None else args[0]
            tensor = next(iter(state.values()))
            local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
            local.view(-1)[0] += 1
        return got

    monkeypatch.setattr(module, "load", damaged_load)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", "events=5"]
    code, record = run(capsys, f"checkpoint.{scenario}", tmp_path, *sets)
    ckpt = tmp_path / "target" / "prism-checkpoint" / record["run_id"] / "ckpt-1"
    source = f"{ckpt}{file}"
    assert (code, record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"load 2 of {source} differs from the seeded state dict at tensor "
            "layer0000.weight (blake2b); rank 0 also failed, scenario_error: [Errno 5] planted",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("scenario", "owner", "file"),
    [
        pytest.param("torch_load", "torch", "/rank0.pt", id="torch_load"),
        pytest.param("dcp_load", LOADER, "", id="dcp_load"),
    ],
)
@pytest.mark.parametrize(
    ("events", "fail_digests", "damaged", "failed"),
    [
        pytest.param(3, (2,), 2, None, id="wrong-load-in-phase"),
        pytest.param(2, (2,), 2, None, id="wrong-load-in-verify"),
        pytest.param(4, (2, 3), None, 3, id="failed-load"),
    ],
)
def test_a_load_judgment_error_hides_no_later_load(
    scenario: str,
    owner: str,
    file: str,
    events: int,
    fail_digests: tuple[int, ...],
    damaged: int | None,
    failed: int | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unfinished judgment lets the loads continue and a later mismatch take
    precedence, whether judged in the phase or in verify. If a later load itself
    fails, its error names the first unfinished judgment."""
    pytest.importorskip("torch")
    module = importlib.import_module(owner)
    real = module.load
    digests = checkpoint._digests
    calls = itertools.count(1)
    digest_calls = itertools.count(1)

    def failing_digests(state: Any) -> dict[str, bytes]:
        if next(digest_calls) in fail_digests:
            raise MemoryError("planted")
        return digests(state)

    def damaged_load(*args: Any, **kwargs: Any) -> Any:
        call = next(calls)
        if call == failed:
            raise OSError(errno.EIO, "planted")
        got = real(*args, **kwargs)
        if call == damaged:
            state = got if got is not None else args[0]
            tensor = next(iter(state.values()))
            local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
            local.view(-1)[0] += 1
        return got

    monkeypatch.setattr(checkpoint, "_digests", failing_digests)
    monkeypatch.setattr(module, "load", damaged_load)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", f"events={events}"]
    code, record = run(capsys, f"checkpoint.{scenario}", tmp_path, *sets)
    run_dir = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
    judged = f"cannot judge load 1 of {run_dir}/ckpt-0{file}: MemoryError: planted"
    assert (code, record["error"]) == (
        4,
        {
            "kind": "verify_mismatch" if failed is None else "scenario_error",
            "message": (
                f"load 2 of {run_dir}/ckpt-1{file} differs from the seeded state dict at "
                f"tensor layer0000.weight (blake2b); rank 0 also failed, scenario_error: {judged}"
                if failed is None
                else f"[Errno 5] planted; also failed, scenario_error: {judged}"
            ),
            "rank": 0,
            "capability": None,
        },
    )


def live_tensor_bytes(torch: Any) -> int:
    """Return the bytes of the distinct storages of the plain tensors that the
    caller's frames reach, which include the local shard of each DTensor. The walk
    follows references from the frames' locals and enters no module or function."""
    # gc.get_objects() also returns tensors that only C++ holds, such as a finished
    # gloo collective's. When a gloo worker frees one while the list holds it, torch
    # stubs out the Python object (torch/csrc/PyInterpreter.cpp), and touching it
    # raises "Cannot access storage of UndefinedTensorImpl". Modules and functions
    # lead to every module's globals, which hold no state dict.
    todo: list[Any] = []
    frame: FrameType | None = sys._getframe(1)
    while frame is not None:
        todo.extend(frame.f_locals.values())
        frame = frame.f_back
    seen: set[int] = set()
    storages: dict[int, int] = {}
    while todo:
        obj = todo.pop()
        if id(obj) in seen or isinstance(obj, (ModuleType, FunctionType)):
            continue
        seen.add(id(obj))
        if type(obj) is torch.Tensor:
            storage = obj.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
        todo.extend(gc.get_referents(obj))
    return sum(storages.values())


@pytest.mark.parametrize(
    ("save", "load", "owner"),
    [
        ("torch_save", "torch_load", "torch"),
        ("dcp_save", "dcp_load", LOADER),
        ("dcp_save", "dcp_load_full", LOADER),
    ],
)
@pytest.mark.parametrize("events", [1, 5])
@pytest.mark.integration
def test_loads_hold_one_state_dict(
    save: str,
    load: str,
    owner: str,
    events: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A load holds one whole state dict at once. It takes 4 to 11 s
    per case on the floor-check job's torch, so it runs with the integration tests,
    which that job runs for this file."""
    # Sampled around each state dict build, at setup's last call, where every copy
    # and every local of setup is alive, and around each load. DCP and DTensor keep
    # a few small tensors, so the count is of whole 1 MiB state dicts.
    torch = pytest.importorskip("torch")
    module = importlib.import_module(owner)
    sets = ["device=cpu", "target_bytes=1MiB"]
    _, saved = run(capsys, f"checkpoint.{save}", tmp_path, *sets, "keep=true")
    ckpt = tmp_path / "target" / "prism-checkpoint" / saved["run_id"] / "ckpt-0"
    base = live_tensor_bytes(torch)
    samples = []

    def sampled(fn: Any) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            samples.append(live_tensor_bytes(torch) - base)
            got = fn(*args, **kwargs)
            samples.append(live_tensor_bytes(torch) - base)
            return got

        return call

    monkeypatch.setattr(checkpoint, "_build", sampled(checkpoint._build))
    monkeypatch.setattr(RunContext, "cache_files", sampled(RunContext.cache_files))
    monkeypatch.setattr(module, "load", sampled(module.load))
    sets += [f"checkpoint_dir={ckpt}", "cache=as-is", f"events={events}"]
    code, record = run(capsys, f"checkpoint.{load}", tmp_path, *sets)
    assert (code, record["phases"][0]["ops"]) == (0, events)
    assert max(samples) // 1048576 == 1


def test_torch_load_frees_each_load_before_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The loader judges each of loads 1 to 4 after its span and frees it before
    the next span opens. Load 5 lives past `t1`."""
    torch = pytest.importorskip("torch")
    log: list[str] = []
    load, op, finish = torch.load, Recorder.op, Recorder.finish
    matched = checkpoint._matched
    loads = itertools.count(1)

    def logged_load(*args: Any, **kwargs: Any) -> Any:
        state = load(*args, **kwargs)
        weakref.finalize(next(iter(state.values())), log.append, f"free {next(loads)}")
        return state

    @contextmanager
    def logged_op(self: Recorder, nbytes: int) -> Iterator[OpHandle]:
        log.append("open")
        with op(self, nbytes) as handle:
            yield handle
        log.append("close")

    def logged_finish(self: Recorder, t1_ns: int) -> RankPhase:
        log.append("t1")
        return finish(self, t1_ns)

    def logged_matched(*args: Any, **kwargs: Any) -> bool:
        result = matched(*args, **kwargs)
        log.append("judge")
        return result

    monkeypatch.setattr(torch, "load", logged_load)
    monkeypatch.setattr(Recorder, "op", logged_op)
    monkeypatch.setattr(Recorder, "finish", logged_finish)
    monkeypatch.setattr(checkpoint, "_matched", logged_matched)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", "events=5"]
    code, record = run(capsys, "checkpoint.torch_load", tmp_path, *sets)
    assert (code, record["phases"][0]["ops"]) == (0, 5)
    assert log[: log.index("t1") + 1] == [
        *["open", "close", "judge", "free 1"],
        *["open", "close", "judge", "free 2"],
        *["open", "close", "judge", "free 3"],
        *["open", "close", "judge", "free 4"],
        *["open", "close"],
        "t1",
    ]


@pytest.mark.parametrize("chained", [False, True], ids=["plain", "chained"])
def test_torch_load_frees_load_when_judgment_raises(
    chained: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A load whose judgment cannot finish is freed before the next span opens.
    The kept error carries no traceback through either its cause or the error it
    was raised while handling. Frames in either traceback can keep the load alive."""
    torch = pytest.importorskip("torch")
    log: list[str] = []
    load, op, finish = torch.load, Recorder.op, Recorder.finish
    digests = checkpoint._digests
    loads = itertools.count(1)
    digest_calls = itertools.count(1)

    def logged_load(*args: Any, **kwargs: Any) -> Any:
        state = load(*args, **kwargs)
        weakref.finalize(next(iter(state.values())), log.append, f"free {next(loads)}")
        return state

    @contextmanager
    def logged_op(self: Recorder, nbytes: int) -> Iterator[OpHandle]:
        log.append("open")
        with op(self, nbytes) as handle:
            yield handle
        log.append("close")

    def logged_finish(self: Recorder, t1_ns: int) -> RankPhase:
        log.append("t1")
        return finish(self, t1_ns)

    def failing_digests(state: Any) -> dict[str, bytes]:
        if next(digest_calls) == 2:
            if chained:
                try:
                    raise KeyError("handled")
                except KeyError:
                    raise MemoryError("planted") from ValueError("cause")
            raise MemoryError("planted")
        return digests(state)

    monkeypatch.setattr(torch, "load", logged_load)
    monkeypatch.setattr(Recorder, "op", logged_op)
    monkeypatch.setattr(Recorder, "finish", logged_finish)
    monkeypatch.setattr(checkpoint, "_digests", failing_digests)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", "events=3"]
    code, record = run(capsys, "checkpoint.torch_load", tmp_path, *sets)
    assert code == 4
    assert log[: log.index("t1") + 1] == [
        *["open", "close", "free 1"],
        *["open", "close", "free 2"],
        *["open", "close"],
        "t1",
    ]
    run_dir = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
    path = run_dir / "ckpt-0/rank0.pt"
    assert record["error"] == {
        "kind": "scenario_error",
        "message": f"cannot judge load 1 of {path}: MemoryError: planted",
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize("scenario", ["dcp_load", "dcp_load_full"])
@pytest.mark.parametrize("events", [1, 5])
def test_dcp_load_judges_and_zeroes_after_each_span_except_the_last(
    scenario: str,
    events: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A DCP load with a successor judges and zeroes its state dict in one step
    after its span closes. The final span closes just before `t1`, so a single
    load takes no step in the phase."""
    pytest.importorskip("torch")
    log: list[str] = []
    op, finish = Recorder.op, Recorder.finish

    @contextmanager
    def logged_op(
        self: Recorder, nbytes: int, path: str | None = None
    ) -> Iterator[OpHandle]:
        log.append("open")
        with op(self, nbytes, path) as handle:
            yield handle
        log.append("close")

    def logged_finish(self: Recorder, t1_ns: int) -> RankPhase:
        log.append("t1")
        return finish(self, t1_ns)

    def logged(fn: Callable[..., Any], event: str) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            result = fn(*args, **kwargs)
            log.append(event)
            return result

        return call

    monkeypatch.setattr(
        checkpoint, "_zero_local", logged(checkpoint._zero_local, "zero")
    )
    sets = ["device=cpu", "target_bytes=1MiB"]
    _, saved = run(capsys, "checkpoint.dcp_save", tmp_path, *sets, "keep=true")
    ckpt = tmp_path / "target" / "prism-checkpoint" / saved["run_id"] / "ckpt-0"
    monkeypatch.setattr(Recorder, "op", logged_op)
    monkeypatch.setattr(Recorder, "finish", logged_finish)
    monkeypatch.setattr(checkpoint, "_matched", logged(checkpoint._matched, "judge"))
    monkeypatch.setattr(RunContext, "step", logged(RunContext.step, "step"))
    sets += [f"checkpoint_dir={ckpt}", "cache=as-is", f"events={events}"]
    code, record = run(capsys, f"checkpoint.{scenario}", tmp_path, *sets)
    assert (code, record["phases"][0]["ops"]) == (0, events)
    assert log[log.index("open") : log.index("t1") + 1] == [
        *["open", "close", "judge", "zero", "step"] * (events - 1),
        "open",
        "close",
        "t1",
    ]


@pytest.mark.parametrize("scenario", [name for name, _ in CHECKPOINTS])
def test_record_bounds_the_distinct_data(
    scenario: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every event saves or loads the same state dict, so every event's `.pt` or
    `.distcp` files hold the same bytes as event 0's, and the record's
    `data_pattern` bounds the distinct counted bytes by one checkpoint's files and,
    for a DCP save, each event's own `.metadata`."""
    pytest.importorskip("torch")
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", "events=3"]
    code, record = run(capsys, scenario, tmp_path, *sets, "keep=true")
    run_dir = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
    events = ["ckpt-0", "ckpt-1", "ckpt-2"]
    data = sorted(
        p.name for p in (run_dir / "ckpt-0").iterdir() if p.suffix in (".pt", ".distcp")
    )
    one = sum((run_dir / "ckpt-0" / f).stat().st_size for f in data)
    metadata = 0
    if scenario == "checkpoint.dcp_save":
        metadata = sum((run_dir / e / ".metadata").stat().st_size for e in events)
    [done] = record["phases"]
    assert (code, done["ops"], done["bytes"]) == (0, 3, 3 * one + metadata)
    assert record["data_pattern"] == f"seeded:0; distinct<={one + metadata}"
    for event in events[1:]:
        for f in data:
            same = (run_dir / event / f).read_bytes()
            assert same == (run_dir / "ckpt-0" / f).read_bytes()


def test_torch_load_error_names_missing_file_after_cold_preparation_skips_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A kept `checkpoint_dir` without `rank0.pt` records no bound. The load
    reports the missing file after cold preparation skips it."""
    pytest.importorskip("torch")
    kept = tmp_path / "kept"
    kept.mkdir()
    sets = ["device=cpu", "target_bytes=1MiB", "writer=rank0", "events=1"]
    sets += [f"checkpoint_dir={kept}"]
    code, record = run(capsys, "checkpoint.torch_load", tmp_path, *sets)
    assert (code, record["data_pattern"]) == (4, "seeded:0")
    assert record["error"]["kind"] == "scenario_error"
    assert record["error"]["message"] == (
        f"[Errno 2] No such file or directory: '{kept}/rank0.pt'"
    )


@pytest.mark.parametrize("scenario", [name for name, _ in CHECKPOINTS])
def test_bound_stat_failure_records_no_bound(
    scenario: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stat that fails while the scenario learns its bound leaves `seeded:<seed>`
    alone and raises nothing, so no rank leaves the others in a collective."""
    pytest.importorskip("torch")
    real = checkpoint._size

    def size(paths: list[str]) -> int:
        if sys._getframe(1).f_code.co_name == "_bound":
            raise OSError(errno.ESTALE, "injected stale handle")
        return real(paths)

    monkeypatch.setattr(checkpoint, "_size", size)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", "events=2"]
    code, record = run(capsys, scenario, tmp_path, *sets)
    assert (code, record["status"], record["data_pattern"]) == (0, "ok", "seeded:0")


def test_torch_load_bound_reads_no_file_of_another_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `writer=rank0` rank 1 sets up while rank 0 may still be saving, so only
    rank 0 reads the file size that bounds the distinct data."""
    pytest.importorskip("torch")
    monkeypatch.setattr(checkpoint, "_bound_threads", lambda ctx, phase: None)
    rank = RankContext(1, 2, 1, 2, 0, 1, "env", ("127.0.0.1", 1), None)
    ctx = RunContext(rank, LocalComm(), FakeClock(), lambda ns: None, tmp_path, "r")
    scenario = load_scenario("checkpoint.torch_load")
    params = scenario.Params.model_validate({"device": "cpu", "target_bytes": 4096})
    scenario().setup(ctx, params)
    assert ctx.data_fields["data_pattern"] == "seeded:0"
    assert not (tmp_path / "prism-checkpoint").exists()


@pytest.mark.parametrize(
    "scenario",
    ["checkpoint.torch_load", "checkpoint.dcp_load", "checkpoint.dcp_load_full"],
)
@pytest.mark.parametrize(
    "kept",
    ["target/link/ckpt-0", "elsewhere/ckpt-0", "target/dangling/ckpt-0", "target/mnt"],
    ids=["symlink", "absolute", "dangling-symlink", "mount-below-target"],
)
def test_load_refuses_checkpoint_on_another_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str, kept: str
) -> None:
    """A load whose `checkpoint_dir` resolves to another mount than the target fails
    setup with `context_conflict` on every rank before it imports torch or reads a
    file there, so the record never credits the target with another mount's loads."""
    target, elsewhere = tmp_path / "target", tmp_path / "elsewhere"
    (target / "mnt").mkdir(parents=True)
    (elsewhere / "ckpt-0").mkdir(parents=True)
    (target / "link").symlink_to(elsewhere, target_is_directory=True)
    (target / "dangling").symlink_to(elsewhere / "gone")
    mount = other_mount(monkeypatch, elsewhere)
    if kept == "target/mnt":
        mount = other_mount(monkeypatch, target / "mnt")
    monkeypatch.setitem(sys.modules, "torch", None)
    rank = RankContext.resolve({})
    ctx = RunContext(rank, LocalComm(), FakeClock(), lambda ns: None, target, "r")
    cls = load_scenario(scenario)
    params = cls.Params.model_validate(
        {"device": "cpu", "events": 1, "checkpoint_dir": str(tmp_path / kept)}
    )

    with pytest.raises(PrismError) as raised:
        cls().setup(ctx, params)

    own = mount_entry(Path(MOUNTINFO).read_text(), str(target))
    assert raised.value.kind is ErrorKind.CONTEXT_CONFLICT
    assert raised.value.message == (
        f"checkpoint_dir {tmp_path / kept} is on mount {mount} (tmpfs), not on the "
        f"--target mount {own.mount_point} ({own.fs_type})"
    )


@pytest.mark.integration
@pytest.mark.parametrize("name", ["checkpoint.torch_save", "checkpoint.torch_load"])
def test_torch_teardown_removes_each_ranks_run_directory(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A torch checkpoint job with a separate target on each rank removes both
    checkpoint run directories during teardown.
    Integration: it runs two thread ranks with torch, which took up to 1.9 s here,
    at the edge of a unit test's 2 s."""
    pytest.importorskip("torch")
    n0, n1 = tmp_path / "n0", tmp_path / "n1"
    n0.mkdir()
    n1.mkdir()
    params = {
        "device": "cpu",
        "target_bytes": "64KiB",
        "events": 2,
        "cache": "as-is",
        "writer": "all_ranks",
    }
    codes, record = run_ranks(
        name, Path(f"{tmp_path}/n${{PRISM_RANK}}"), params, 2, monkeypatch
    )

    assert (
        codes,
        record["status"],
        record["error"],
        record["teardown"],
        os.listdir(n0),
        os.listdir(n1),
    ) == ([0, 0], "ok", None, "done", [], [])


def test_torch_save_fails_when_its_run_directory_mkdir_fails_after_making_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When rank 0's mkdir creates the run directory and reports EIO, both
    ranks fail and the record names the directory."""
    pytest.importorskip("torch")
    params = {
        "device": "cpu",
        "target_bytes": "64KiB",
        "events": 1,
        "cache": "as-is",
        "writer": "rank0",
    }
    parent = tmp_path / "prism-checkpoint"
    real_mkdir = os.mkdir
    fired: list[str] = []

    def mkdir(path: Any, mode: int = 0o777, *, dir_fd: int | None = None) -> None:
        real_mkdir(path, mode, dir_fd=dir_fd)
        if not fired and Path(os.fsdecode(path)).parent == parent:
            fired.append(threading.current_thread().name)
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)

    monkeypatch.setattr(os, "mkdir", mkdir)
    codes, record = run_ranks("checkpoint.torch_save", tmp_path, params, 2, monkeypatch)

    run_dir = parent / record["run_id"]
    assert (codes, record["status"], record["error"], fired) == (
        [4, 4],
        "failed",
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] Input/output error: '{run_dir}'",
            "rank": 0,
            "capability": None,
        },
        ["rank0"],
    )


@pytest.mark.integration
def test_torch_save_teardown_meets_every_rank_after_its_own_unlink_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EIO on rank 1's first checkpoint unlink ends both ranks with its error.
    Teardown still removes the run directory.
    Integration: it runs two thread ranks with torch, which took up to 1.9 s here,
    at the edge of a unit test's 2 s."""
    pytest.importorskip("torch")
    params = {
        "device": "cpu",
        "target_bytes": "64KiB",
        "events": 1,
        "cache": "as-is",
        "writer": "all_ranks",
    }
    real_unlink = os.unlink
    faulted = False

    def unlink(path: Any, *, dir_fd: int | None = None) -> None:
        nonlocal faulted
        rank = threading.current_thread().name
        if not faulted and rank == "rank1" and os.fsdecode(path).endswith("/rank1.pt"):
            faulted = True
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", unlink)
    codes, record = run_ranks("checkpoint.torch_save", tmp_path, params, 2, monkeypatch)

    pt = tmp_path / "prism-checkpoint" / record["run_id"] / "ckpt-0" / "rank1.pt"
    assert (
        codes,
        record["status"],
        record["error"],
        record["teardown"],
        os.listdir(tmp_path),
    ) == (
        [4, 4],
        "failed",
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] Input/output error: '{pt}'",
            "rank": 1,
            "capability": None,
        },
        "failed",
        ["out"],
    )


def _checkpoint_teardown_rank(
    name: str, tmp_path: Path, r: int, world: int
) -> tuple[
    scenario_base.Scenario[CheckpointParams], RunContext, CheckpointParams, list[str]
]:
    cls: type[scenario_base.Scenario[CheckpointParams]] = load_scenario(name)
    scenario = cls()
    params = cls.Params.model_validate({"events": 1, "device": "cpu"})
    rank = RankContext(r, world, r, world, 0, 1, "env", ("127.0.0.1", 1), None)
    ctx = RunContext(rank, LocalComm(), FakeClock(), lambda ns: None, tmp_path, "r1")
    assert isinstance(
        scenario,
        (
            TorchSaveScenario,
            TorchLoadScenario,
            DcpSaveScenario,
            checkpoint.DcpLoadScenario,
        ),
    )
    checkpoint._make_run_dir(ctx, scenario._created)
    ckpt = str(tmp_path / "prism-checkpoint" / "r1" / "ckpt-0")
    Path(ckpt).mkdir(parents=True, exist_ok=True)
    if isinstance(scenario, (TorchSaveScenario, TorchLoadScenario)):
        files = [f"{ckpt}/rank{r}.pt"]
        if isinstance(scenario, TorchSaveScenario):
            scenario._files = files
        else:
            scenario._written = files
    else:
        files = [f"{ckpt}/__{r}_0.distcp"]
        if r == 0:
            files.append(f"{ckpt}/.metadata")
        if isinstance(scenario, DcpSaveScenario):
            scenario._index = r
            scenario._dirs = [ckpt]
            scenario._saved = 1
            scenario._files = {ckpt: files}
        else:
            scenario._saved = {ckpt: {path: b"" for path in files}}
            # A teardown that reads `_written` reaches the same listing.
            vars(scenario)["_written"] = [ckpt]
    for path in files:
        Path(path).touch()
    return scenario, ctx, params, files


@pytest.mark.parametrize(
    "name", ["checkpoint.dcp_save", "checkpoint.dcp_load", "checkpoint.dcp_load_full"]
)
def test_dcp_teardown_removes_a_shard_a_listing_leaves_out(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 3 removes its own shard by name, even where a listing of the checkpoint
    would skip it, before rank 0 removes the run directory."""
    ranks = [_checkpoint_teardown_rank(name, tmp_path, r, 4) for r in range(4)]
    ckpt = tmp_path / "prism-checkpoint" / "r1" / "ckpt-0"
    real_scandir, real_listdir, real_unlink = os.scandir, os.listdir, os.unlink

    def teardown(r: int) -> None:
        scenario, ctx, params, _ = ranks[r]
        scenario.teardown(ctx, params)

    def between() -> None:
        for _, _, _, files in ranks[:3]:
            for path in files:
                with suppress(FileNotFoundError):
                    real_unlink(path)

    def scandir(path: Any = None) -> Any:
        if path in (ckpt, str(ckpt)):
            return PositionalReaddir(str(ckpt), 2, between)
        return real_scandir(path)

    def listdir(path: Any = None) -> Any:
        if path in (ckpt, str(ckpt)):
            return [entry.name for entry in PositionalReaddir(str(ckpt), 2, between)]
        return real_listdir(path)

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", scandir)
        patch.setattr(os, "listdir", listdir)
        teardown(3)
        shard_left = (ckpt / "__3_0.distcp").exists()
    for r in (1, 2, 0):
        teardown(r)

    assert (shard_left, os.listdir(tmp_path)) == (False, [])


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
@pytest.mark.parametrize("name", [name for name, _ in CHECKPOINTS])
def test_checkpoint_teardown_fails_on_an_entry_it_cannot_remove(
    name: str, tmp_path: Path
) -> None:
    """Rank 0 reports the file it cannot remove and leaves no checkpoint files."""
    from prism_bench.storage.posix import IoError

    scenario0, ctx0, params0, _ = _checkpoint_teardown_rank(name, tmp_path, 0, 2)
    scenario1, ctx1, params1, _ = _checkpoint_teardown_rank(name, tmp_path, 1, 2)
    run = tmp_path / "prism-checkpoint" / "r1"
    ro = run / "ro"
    ro.mkdir()
    (ro / "f").touch()
    ro.chmod(0o500)
    try:
        scenario1.teardown(ctx1, params1)
        with pytest.raises(IoError) as raised:
            scenario0.teardown(ctx0, params0)
    finally:
        ro.chmod(0o700)

    assert raised.value.message == (
        f"cannot remove {run}: [Errno 13] Permission denied: '{run}/ro/f'"
    )
    assert sorted(
        str(path.relative_to(tmp_path))
        for path in tmp_path.rglob("*")
        if path.is_file()
    ) == ["prism-checkpoint/r1/ro/f"]


def test_dcp_save_counts_its_named_files_without_a_shard_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 0 of a checkpoint with two 4,096-byte shards and a 128-byte `.metadata`
    counts its shard and the metadata, 4,224 bytes, without listing the directory."""
    pytest.importorskip("torch")
    from torch.distributed.checkpoint import FileSystemReader, state_dict_saver

    monkeypatch.setattr(checkpoint, "_join_group", lambda *args: "cpu")
    monkeypatch.setattr(checkpoint, "_save_group_start", lambda *args: None)
    monkeypatch.setattr(checkpoint, "_sharded", lambda *args: {})
    clock = FakeClock()
    ctx = RunContext(
        RankContext.resolve({}), LocalComm(), clock, lambda _: None, tmp_path, "r"
    )
    scenario = DcpSaveScenario()
    params = DcpSaveParams(events=1, device="cpu")
    scenario.setup(ctx, params)
    ckpt = tmp_path / "prism-checkpoint/r/ckpt-0"
    _named_in_metadata(ckpt, "__0_0.distcp", "__0_0.distcp", "__1_0.distcp")
    metadata = FileSystemReader(ckpt).read_metadata()
    monkeypatch.setattr(state_dict_saver, "save", lambda *args, **kwargs: metadata)
    (ckpt / "__0_0.distcp").write_bytes(b"x" * 4096)
    (ckpt / "__1_0.distcp").write_bytes(b"y" * 4096)
    (ckpt / ".metadata").write_bytes(b"m" * 128)
    [phase] = scenario.phases(params)
    rec = Recorder(clock, rank=0, name="save", kind=SpanKind.MEASURED, t0_ns=0)
    with monkeypatch.context() as timed:
        scans = fail_scan(timed, ckpt.name, None)
        scenario.run_phase(phase, ctx, params, rec)
    saved = rec.finish(clock.now_ns())
    assert (saved.bytes, saved.ops, scans) == (4224, 1, [])


def test_dcp_shard_stat_error_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A save that counts its bytes fails on a shard stat that raises once, and
    teardown removes the checkpoints."""
    pytest.importorskip("torch")
    real_stat = os.stat
    fired: list[str] = []

    def stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if (
            not fired
            and isinstance(path, str)
            and path.endswith("/ckpt-0/__0_0.distcp")
        ):
            fired.append(path)
            raise OSError(errno.EIO, "planted stat failure", path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", "events=2"]
    code, record = run(capsys, "checkpoint.dcp_save", tmp_path, *sets)
    root = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
    shard = root / "ckpt-0" / "__0_0.distcp"
    assert (code, record["status"], record["error"]) == (
        4,
        "failed",
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] planted stat failure: '{shard}'",
            "rank": 0,
            "capability": None,
        },
    )
    assert list((tmp_path / "target").iterdir()) == []


@pytest.mark.parametrize("scenario", ["dcp_load", "dcp_load_full"])
@pytest.mark.parametrize(
    ("planted", "kind", "words"),
    [
        pytest.param(
            OSError(errno.EIO, "planted read failure"),
            "io_error",
            "[Errno 5] planted read failure",
            id="eio",
        ),
        pytest.param(
            ValueError("planted decode failure"),
            "scenario_error",
            "ValueError: planted decode failure",
            id="decode",
        ),
    ],
)
def test_dcp_load_metadata_read_error_fails_the_run(
    scenario: str,
    planted: Exception,
    kind: str,
    words: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A load setup takes the files it counts and caches from each checkpoint's
    `.metadata`, so a read of it that raises EIO once fails the run with
    `io_error` naming the file, though the timed load's later read would
    succeed, and one that does not decode fails it with `scenario_error`, though
    the run's own save wrote the file, since an error of the decode says nothing
    of the bytes it read. Teardown removes every saved file."""
    pytest.importorskip("torch")
    from torch.distributed.checkpoint.filesystem import FileSystemReader

    real = FileSystemReader.read_metadata
    calls: list[str] = []

    def read_metadata(self: FileSystemReader, *args: Any, **kwargs: Any) -> Any:
        calls.append(str(self.path))
        if len(calls) == 1:
            raise planted
        return real(self, *args, **kwargs)

    monkeypatch.setattr(FileSystemReader, "read_metadata", read_metadata)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", "events=2"]
    code, record = run(capsys, f"checkpoint.{scenario}", tmp_path, *sets)
    ckpt = calls[0]
    assert ckpt.endswith("/ckpt-0")
    assert (code, record["status"], record["error"]) == (
        4,
        "failed",
        {
            "kind": kind,
            "message": f"cannot read {ckpt}/.metadata: {words}",
            "rank": 0,
            "capability": None,
        },
    )
    assert list((tmp_path / "target").iterdir()) == []


@pytest.mark.parametrize(
    ("metadata", "kind", "words"),
    [
        pytest.param(
            None,
            "io_error",
            "[Errno 2] No such file or directory: '{path}'",
            id="missing",
        ),
        pytest.param(
            b"not a pickle",
            "scenario_error",
            "UnpicklingError: invalid load key, 'n'.",
            id="garbage",
        ),
    ],
)
def test_dcp_load_kept_checkpoint_metadata_error_exits_4(
    metadata: bytes | None,
    kind: str,
    words: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A kept `checkpoint_dir` whose `.metadata` cannot be read fails in setup
    with that rank's `io_error`, before the group starts, since setup takes the
    checkpoint's rank count from the shard files `.metadata` names, and one whose
    `.metadata` does not decode with `scenario_error`, since an error of the
    decode says nothing of the bytes it read."""
    pytest.importorskip("torch")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "__0_0.distcp").touch()
    path = ckpt / ".metadata"
    if metadata is not None:
        path.write_bytes(metadata)
    sets = [f"checkpoint_dir={ckpt}", "events=1", "device=cpu"]
    code, record = run(capsys, "checkpoint.dcp_load", tmp_path, *sets)
    assert (code, record["error"]) == (
        4,
        {
            "kind": kind,
            "message": f"cannot read {path}: {words.format(path=path)}",
            "rank": 0,
            "capability": None,
        },
    )


def _kept_with(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, stray: str
) -> tuple[Path, int]:
    """Save a 1 MiB DCP checkpoint on one rank, keep it, add a 100,000-byte file
    named `stray` beside its shard, and return the checkpoint and the size of its
    shard file `__0_0.distcp`, which differs between torch versions."""
    sets = ["device=cpu", "target_bytes=1MiB", "events=1", "keep=true"]
    code, saved = run(capsys, "checkpoint.dcp_save", tmp_path, *sets)
    assert code == 0
    ckpt = tmp_path / "target" / "prism-checkpoint" / saved["run_id"] / "ckpt-0"
    (ckpt / stray).write_bytes(bytes(100_000))
    return ckpt, (ckpt / "__0_0.distcp").stat().st_size


@pytest.mark.parametrize("scenario", ["dcp_load", "dcp_load_full"])
def test_dcp_load_counts_only_the_shards_the_metadata_names(
    scenario: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A load reads only the shard files that the checkpoint's `.metadata` names,
    so a `__0_99.distcp` beside them adds nothing to the bytes the op counts, the
    distinct-data bound, or the files the runner prepares for the cache, which
    are the shard and `.metadata`."""
    pytest.importorskip("torch")
    ckpt, shard = _kept_with(capsys, tmp_path, "__0_99.distcp")
    sets = ["device=cpu", "target_bytes=1MiB", "events=1", "cache=as-is"]
    code, record = run(
        capsys, f"checkpoint.{scenario}", tmp_path, *sets, f"checkpoint_dir={ckpt}"
    )
    [load] = record["phases"]
    assert (code, load["bytes"], load["cache"]["sample_files"]) == (0, shard, 2)
    assert record["data_pattern"] == f"seeded:0; distinct<={shard}"


def test_dcp_load_takes_its_rank_count_from_the_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A kept checkpoint whose `.metadata` names the shards of one rank loads on
    one rank, though a `__1_0.distcp` that it does not name sits beside them."""
    pytest.importorskip("torch")
    ckpt, shard = _kept_with(capsys, tmp_path, "__1_0.distcp")
    sets = ["device=cpu", "target_bytes=1MiB", "events=1", "cache=as-is"]
    code, record = run(
        capsys, "checkpoint.dcp_load", tmp_path, *sets, f"checkpoint_dir={ckpt}"
    )
    [load] = record["phases"]
    assert (code, record["status"], load["bytes"]) == (0, "ok", shard)


@pytest.mark.parametrize(
    ("durability", "fails", "raised"),
    [
        pytest.param("none", None, None, id="healthy-none"),
        pytest.param("none", "stat", errno.EIO, id="stat-eio-none"),
        pytest.param("none", "save", errno.EIO, id="save-eio-none"),
        pytest.param("close", "stat", errno.EIO, id="stat-eio-close"),
    ],
)
def test_torch_save_closes_its_fd_when_the_byte_count_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    durability: str,
    fails: str | None,
    raised: int | None,
) -> None:
    """A torch save's fd is closed once the phase's deferred closes run, also when
    the `stat` that counts the saved bytes raises EIO under durability `none`.
    The save is a stand-in that writes 16 bytes, so the test runs without torch."""
    path = str(tmp_path / "rank0.pt")
    fds: list[int] = []
    real_stat = os.stat

    def save(_state: object, stream: BinaryIO) -> None:
        stream.write(b"saved-checkpoint")
        if fails == "save":
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)

    def logged_open(*args: Any) -> int:
        fds.append(open_for(*args))
        return fds[-1]

    def stat(name: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if name == path and fails == "stat":
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return real_stat(name, *args, **kwargs)

    torch = ModuleType("torch")
    torch.save = save  # type: ignore[attr-defined]
    model = ModuleType("prism_bench.scenarios.synthetic_model")
    model.logical_bytes = lambda _: 16  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "prism_bench.scenarios.synthetic_model", model)
    monkeypatch.setattr(checkpoint, "open_for", logged_open)
    monkeypatch.setattr(os, "stat", stat)
    clock = FakeClock()
    ctx = RunContext(
        RankContext.resolve({}), LocalComm(), clock, lambda _: None, tmp_path, "fd"
    )
    params = checkpoint.TorchSaveParams.model_validate(
        {"events": 1, "target_bytes": 4096, "device": "cpu", "durability": durability}
    )
    scenario = checkpoint.TorchSaveScenario()
    scenario._files = [path]
    [phase] = scenario.phases(params)
    rec = Recorder(clock, rank=0, name=phase.name, kind=SpanKind.MEASURED, t0_ns=0)
    error: OSError | None = None
    try:
        scenario.run_phase(phase, ctx, params, rec)
    except OSError as err:
        error = err
    drain_deferred(ctx, error)
    scenario.teardown(ctx, params)

    with pytest.raises(OSError) as closed:
        os.fstat(fds[0])
    assert (len(fds), None if error is None else error.errno, closed.value.errno) == (
        1,
        raised,
        errno.EBADF,
    )


@pytest.mark.integration
@pytest.mark.parametrize("scenario", ["checkpoint.torch_load", "checkpoint.dcp_load"])
def test_checkpoint_dir_conflict_on_one_rank_ends_every_rank_with_it(
    scenario: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `checkpoint_dir` that only rank 1 finds on another mount ends both ranks
    with exit 2 and rank 1's `context_conflict`. Integration: it runs two thread
    ranks with torch, which takes over 2 s."""
    pytest.importorskip("torch")
    kept = tmp_path / "ckpt-0"
    kept.mkdir()

    def check(name: str, path: str, target: str) -> None:
        if threading.current_thread().name == "rank1":
            raise ContextConflict(f"{name} {path} is on another mount on rank 1")

    monkeypatch.setattr(checkpoint, "check_on_target", check)
    params = {
        "device": "cpu",
        "events": 1,
        "cache": "as-is",
        "target_bytes": "64KiB",
        "checkpoint_dir": str(kept),
    }

    codes, record = run_ranks(scenario, tmp_path, params, 2, monkeypatch)

    assert (codes, record["error"]["kind"], record["error"]["rank"]) == (
        [2, 2],
        "context_conflict",
        1,
    ), record["error"]


@pytest.mark.integration
@pytest.mark.parametrize("scenario", ["checkpoint.torch_save", "checkpoint.dcp_save"])
def test_cpu_read_failure_on_one_rank_ends_every_rank_with_it(
    scenario: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read of rank 1's CPU quota that fails as setup splits the node's CPUs
    over the ranks' torch threads ends both ranks with exit 4 and rank 1's error.
    Integration: it runs two thread ranks with torch, which takes over 2 s."""
    pytest.importorskip("torch")
    from prism_bench.dist import launch

    real = launch.quota_scope

    def quota() -> tuple[str, int] | None:
        if threading.current_thread().name == "rank1":
            raise OSError(errno.EIO, "planted cgroup read failure")
        return real()

    monkeypatch.setattr(launch, "quota_scope", quota)
    params = {"device": "cpu", "events": 1, "cache": "as-is", "target_bytes": "64KiB"}

    codes, record = run_ranks(scenario, tmp_path, params, 2, monkeypatch)

    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": "[Errno 5] planted cgroup read failure",
            "rank": 1,
            "capability": None,
        },
    )


@pytest.mark.integration
def test_store_failure_on_rank_0_ends_every_rank_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store server that rank 0 cannot start as the ranks join the torch group
    ends both ranks with exit 4 and rank 0's error. Integration: it runs two
    thread ranks with torch, which takes over 2 s."""
    pytest.importorskip("torch")
    from torch._C import _distributed_c10d as c10d

    class Store(c10d.TCPStore):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            if kwargs.get("is_master"):
                raise RuntimeError("planted store failure")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(c10d, "TCPStore", Store)
    params = {"device": "cpu", "events": 1, "cache": "as-is", "target_bytes": "64KiB"}

    codes, record = run_ranks("checkpoint.dcp_save", tmp_path, params, 2, monkeypatch)

    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": "planted store failure",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("rank", "size", "savers", "fds"),
    [
        (0, 2, [], 22),
        (0, 64, [], 208),
        (0, 64, range(31), 239),
        (0, 1024, [], 3088),
        (0, 1024, range(7), 3095),
        (1, 64, [], 66),
        (31, 64, range(32), 98),
        (32, 64, range(32), 66),
        (1023, 1024, [], 1026),
        # A save group of one rank per node of 8, as `writers=per_node` starts.
        (8, 64, range(0, 64, 8), 74),
        (9, 64, range(0, 64, 8), 66),
    ],
)
def test_each_rank_counts_its_descriptors_per_group(
    rank: int, size: int, savers: Iterable[int], fds: int
) -> None:
    assert checkpoint._rank_fds(rank, size, list(savers)) == fds


def _soft_fd_limit_after_checkpoint_store_check() -> int:
    code = f"""
import resource
import sys

sys.path[:] = {sys.path!r}
resource.setrlimit(resource.RLIMIT_NOFILE, (90, 4096))
from prism_bench.dist.comm import RankLost, TcpHubComm, raise_fd_limit
from prism_bench.scenarios.checkpoint import _rank_fds

try:
    TcpHubComm(0, 4, ("127.0.0.1", {free_port()}), 1e-9)
except RankLost:
    pass
else:
    raise AssertionError("rank 0 joined without peers")

raise_fd_limit(
    _rank_fds(0, 4, []),
    0,
    "rank 0 of 4 ranks with the checkpoint store",
    "rank 0 cannot start the checkpoint store",
)
print(resource.getrlimit(resource.RLIMIT_NOFILE)[0])
"""
    done = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return int(done.stdout)


def test_the_checkpoint_store_keeps_the_starting_soft_fd_limit_after_the_hub() -> None:
    """Base the checkpoint store's soft limit on the limit before the hub joined,
    so rank 0 of a 4-rank `checkpoint.dcp_save` keeps the 90 descriptors it
    started with beside the 28 that the hub, the store, and its group hold."""
    assert _soft_fd_limit_after_checkpoint_store_check() == 118


@pytest.fixture
def dcp_rendezvous_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop DCP setup after the real rendezvous, since torch's default process group
    is process-global, and hold the stores through the job."""
    stores: list[object] = []

    def setup(self: DcpSaveScenario, ctx: RunContext, params: DcpSaveParams) -> None:
        stores.append(checkpoint._rendezvous(ctx, params, []))

    monkeypatch.setattr(DcpSaveScenario, "setup", setup)
    monkeypatch.setattr(DcpSaveScenario, "run_phase", lambda *args: None)


@pytest.mark.integration
@pytest.mark.usefixtures("dcp_rendezvous_only")
@pytest.mark.parametrize(
    ("start", "limits", "expected_calls"),
    [
        pytest.param(
            None,
            (100, 4096),
            {"rank0": [(102, 4096), (122, 4096)], "rank1": [(104, 4096)]},
            id="raised",
        ),
        pytest.param(
            None,
            (40, 50),
            {"rank0": [(42, 50), (50, 50)], "rank1": [(44, 50)]},
            id="capped-at-hard",
        ),
        pytest.param(
            100, (1024, 4096), {"rank0": [], "rank1": []}, id="already-raised"
        ),
    ],
)
def test_each_rank_raises_its_soft_fd_limit_before_the_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start: int | None,
    limits: tuple[int, int],
    expected_calls: dict[str, list[tuple[int, int]]],
) -> None:
    """Integration: it runs two thread ranks with torch."""
    pytest.importorskip("torch")
    from torch._C import _distributed_c10d as c10d

    calls: dict[str, list[tuple[int, int]]] = {"rank0": [], "rank1": []}
    calls_before_master: list[dict[str, list[tuple[int, int]]]] = []

    def setrlimit(which: int, requested: tuple[int, int]) -> None:
        assert which == resource.RLIMIT_NOFILE
        calls[threading.current_thread().name].append(requested)

    monkeypatch.setattr(comm_module, "_fd_start_soft", start)
    monkeypatch.setattr(resource, "getrlimit", lambda which: limits)
    monkeypatch.setattr(resource, "setrlimit", setrlimit)
    real_store = c10d.TCPStore

    def store(*args: Any, **kwargs: Any) -> object:
        if kwargs.get("is_master"):
            calls_before_master.append(
                {rank: requests.copy() for rank, requests in calls.items()}
            )
        return real_store(*args, **kwargs)

    monkeypatch.setattr(c10d, "TCPStore", store)
    params = {"device": "cpu", "events": 1, "cache": "as-is", "target_bytes": "64KiB"}

    codes, record = run_ranks("checkpoint.dcp_save", tmp_path, params, 2, monkeypatch)

    assert (codes, record["status"], calls, calls_before_master) == (
        [0, 0],
        "ok",
        expected_calls,
        [expected_calls],
    )


@pytest.mark.integration
@pytest.mark.usefixtures("dcp_rendezvous_only")
def test_each_dcp_store_uses_the_rendezvous_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server and client both receive a 7 s timeout and both ranks exit 0.
    Integration: it runs two thread ranks with torch."""
    pytest.importorskip("torch")
    from torch._C import _distributed_c10d as c10d

    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "7")
    timeouts: list[tuple[str, bool, timedelta | None]] = []
    real_store = c10d.TCPStore

    def store(*args: Any, **kwargs: Any) -> object:
        timeouts.append(
            (
                threading.current_thread().name,
                bool(kwargs.get("is_master")),
                kwargs.get("timeout"),
            )
        )
        return real_store(*args, **kwargs)

    monkeypatch.setattr(c10d, "TCPStore", store)
    params = {"device": "cpu", "events": 1, "cache": "as-is", "target_bytes": "64KiB"}

    codes, _ = run_ranks("checkpoint.dcp_save", tmp_path, params, 2, monkeypatch)

    assert codes == [0, 0]
    assert timeouts == [
        ("rank0", True, timedelta(seconds=7)),
        ("rank1", False, timedelta(seconds=7)),
    ]


@pytest.mark.integration
@pytest.mark.usefixtures("dcp_rendezvous_only")
@pytest.mark.parametrize(
    (
        "scenario",
        "extra_params",
        "failed_rank",
        "limits",
        "failed_call",
        "code",
        "kind",
        "message",
    ),
    [
        pytest.param(
            "checkpoint.dcp_save",
            {},
            0,
            (20, 30),
            None,
            2,
            "context_conflict",
            "rank 0 of 2 ranks with the checkpoint store needs 38 file descriptors, "
            "but the hard RLIMIT_NOFILE is 30: raise it with ulimit -Hn",
            id="hard-below-need",
        ),
        pytest.param(
            "checkpoint.dcp_load_full",
            {"save_ranks": 1},
            0,
            (20, 38),
            None,
            2,
            "context_conflict",
            "rank 0 of 2 ranks with the checkpoint store needs 39 file descriptors, "
            "but the hard RLIMIT_NOFILE is 38: raise it with ulimit -Hn",
            id="save-group-below-need",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            {},
            0,
            (64, 4096),
            "setrlimit",
            4,
            "scenario_error",
            "rank 0 cannot start the checkpoint store: setrlimit(RLIMIT_NOFILE): "
            "Operation not permitted",
            id="setrlimit-EPERM",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            {},
            0,
            (64, 4096),
            "getrlimit",
            4,
            "scenario_error",
            "rank 0 cannot start the checkpoint store: getrlimit(RLIMIT_NOFILE): "
            "Input/output error",
            id="getrlimit-EIO",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            {},
            1,
            (16, 19),
            None,
            2,
            "context_conflict",
            "rank 1 of 2 ranks with the checkpoint store needs 20 file descriptors, "
            "but the hard RLIMIT_NOFILE is 19: raise it with ulimit -Hn",
            id="peer-hard-below-need",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            {},
            1,
            (64, 4096),
            "getrlimit",
            4,
            "scenario_error",
            "rank 1 cannot start the checkpoint store: getrlimit(RLIMIT_NOFILE): "
            "Input/output error",
            id="peer-getrlimit-EIO",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            {},
            1,
            (64, 4096),
            "setrlimit",
            4,
            "scenario_error",
            "rank 1 cannot start the checkpoint store: setrlimit(RLIMIT_NOFILE): "
            "Operation not permitted",
            id="peer-setrlimit-EPERM",
        ),
    ],
)
def test_fd_limit_failure_stops_every_rank_before_the_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    extra_params: dict[str, int],
    failed_rank: int,
    limits: tuple[int, int],
    failed_call: Literal["getrlimit", "setrlimit"] | None,
    code: int,
    kind: str,
    message: str,
) -> None:
    """Integration: it runs two thread ranks with torch."""
    pytest.importorskip("torch")
    from torch._C import _distributed_c10d as c10d

    rank_name = f"rank{failed_rank}"
    hub_raised = False

    def getrlimit(which: int) -> tuple[int, int]:
        if threading.current_thread().name != rank_name:
            return 64, 4096
        if failed_call == "getrlimit" and (failed_rank != 0 or hub_raised):
            raise OSError(errno.EIO, "Input/output error")
        return limits

    def setrlimit(which: int, requested: tuple[int, int]) -> None:
        nonlocal hub_raised
        if threading.current_thread().name != rank_name:
            return
        if failed_call == "setrlimit" and (failed_rank != 0 or hub_raised):
            raise PermissionError(errno.EPERM, "Operation not permitted")
        hub_raised = True

    built: list[bool] = []

    def store(*args: Any, **kwargs: Any) -> None:
        built.append(bool(kwargs.get("is_master")))
        raise AssertionError("unexpected TCPStore construction")

    monkeypatch.setattr(resource, "getrlimit", getrlimit)
    monkeypatch.setattr(resource, "setrlimit", setrlimit)
    monkeypatch.setattr(c10d, "TCPStore", store)
    params = {
        "device": "cpu",
        "events": 1,
        "cache": "as-is",
        "target_bytes": "64KiB",
        **extra_params,
    }

    codes, record = run_ranks(scenario, tmp_path, params, 2, monkeypatch)

    assert (codes, record["error"], built) == (
        [code, code],
        {"kind": kind, "message": message, "rank": failed_rank, "capability": None},
        [],
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("extra", "nodes", "rank0_hard", "rank1_hard", "error_rank", "message"),
    [
        pytest.param(
            {"save_ranks": 2},
            1,
            37,
            4096,
            0,
            "rank 0 of 2 ranks with the checkpoint store needs 38 file descriptors, "
            "but the hard RLIMIT_NOFILE is 37: raise it with ulimit -Hn",
            id="explicit-world",
        ),
        pytest.param(
            {},
            1,
            37,
            4096,
            0,
            "rank 0 of 2 ranks with the checkpoint store needs 38 file descriptors, "
            "but the hard RLIMIT_NOFILE is 37: raise it with ulimit -Hn",
            id="default-world",
        ),
        pytest.param(
            {},
            2,
            37,
            4096,
            0,
            "rank 0 of 2 ranks with the checkpoint store needs 39 file descriptors, "
            "but the hard RLIMIT_NOFILE is 37: raise it with ulimit -Hn",
            id="default-subgroup",
        ),
        pytest.param(
            {},
            1,
            4096,
            19,
            1,
            "rank 1 of 2 ranks with the checkpoint store needs 20 file descriptors, "
            "but the hard RLIMIT_NOFILE is 19: raise it with ulimit -Hn",
            id="default-world-peer",
        ),
    ],
)
def test_a_save_group_of_the_world_adds_no_descriptors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: dict[str, int],
    nodes: int,
    rank0_hard: int,
    rank1_hard: int,
    error_rank: int,
    message: str,
) -> None:
    """Integration: it runs two thread ranks with torch."""
    pytest.importorskip("torch")
    from torch._C import _distributed_c10d as c10d

    hard_limits = {"rank0": rank0_hard, "rank1": rank1_hard}

    def getrlimit(which: int) -> tuple[int, int]:
        return 16, hard_limits[threading.current_thread().name]

    built = False

    def store(*args: Any, **kwargs: Any) -> None:
        nonlocal built
        built = True
        raise AssertionError("unexpected TCPStore construction")

    monkeypatch.setattr(resource, "getrlimit", getrlimit)
    monkeypatch.setattr(resource, "setrlimit", lambda *args: None)
    monkeypatch.setattr(c10d, "TCPStore", store)
    params = {
        "device": "cpu",
        "events": 1,
        "cache": "as-is",
        "target_bytes": "64KiB",
        **extra,
    }

    codes, record = run_ranks(
        "checkpoint.dcp_load_full", tmp_path, params, 2, monkeypatch, nodes=nodes
    )

    assert (codes, record["error"], built) == (
        [2, 2],
        {
            "kind": "context_conflict",
            "message": message,
            "rank": error_rank,
            "capability": None,
        },
        False,
    )


@pytest.mark.integration
def test_a_failed_device_check_outranks_the_same_ranks_fd_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Integration: it runs two thread ranks with torch."""
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("requires torch without a visible CUDA device")

    def getrlimit(which: int) -> tuple[int, int]:
        return (16, 19) if threading.current_thread().name == "rank1" else (64, 4096)

    monkeypatch.setattr(resource, "getrlimit", getrlimit)
    monkeypatch.setattr(resource, "setrlimit", lambda *args: None)
    params = {"device": "cuda", "events": 1, "cache": "as-is", "target_bytes": "64KiB"}

    codes, record = run_ranks("checkpoint.dcp_save", tmp_path, params, 2, monkeypatch)

    assert (codes, record["error"]) == (
        [3, 3],
        {
            "kind": "missing_dependency",
            "message": "requirement gpu is not met on rank 0: torch sees no CUDA device",
            "rank": 0,
            "capability": None,
        },
    )


SAVE_ALL = {
    "device": "cpu",
    "writer": "all_ranks",
    "events": 2,
    "cache": "as-is",
    "target_bytes": "64KiB",
}
"""The params of a 3-rank `checkpoint.torch_save` in which every rank saves."""


def _plan_verdict(
    root: Path,
    records: list[dict[str, Any]],
    scenario: str = "checkpoint.torch_save",
    ranks: int = 3,
    params: dict[str, Any] = SAVE_ALL,
) -> str:
    """Return the verdict of a plan of one job of `scenario` on `ranks` ranks with
    `params`, a 3-rank `checkpoint.torch_save` of `SAVE_ALL` unless they say
    otherwise, with no criteria, on `records`, each one attempt of that job."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "attempts",
            "intent": "judge every attempt of one job",
            "targets": {"target": str(root)},
            "jobs": [
                {
                    "name": "job",
                    "scenario": scenario,
                    "target": "target",
                    "ranks": ranks,
                    "params": params,
                }
            ],
        }
    )
    [planned] = expand(plan)
    runs = [
        RunRecord.model_validate({**r, "job_id": planned.spec.job_id}) for r in records
    ]
    return evaluate(plan, runs).verdict


@pytest.fixture(scope="module")
def healthy_save(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The record of a 3-rank `checkpoint.torch_save` of `SAVE_ALL` with nothing
    planted, as a healthy retry."""
    pytest.importorskip("torch")
    root = tmp_path_factory.mktemp("healthy")
    with pytest.MonkeyPatch.context() as monkeypatch:
        codes, record = run_ranks(
            "checkpoint.torch_save", root, SAVE_ALL, 3, monkeypatch
        )
    assert (codes, record["status"]) == ([0, 0, 0], "ok")
    return record


@pytest.mark.integration
@pytest.mark.parametrize("holder", [0, 2])
@pytest.mark.parametrize("later", ["raise", "eio"])
def test_a_torch_save_finding_outlives_a_later_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    healthy_save: dict[str, Any],
    holder: int,
    later: str,
) -> None:
    """Rank `holder` of 3 finds its first checkpoint changed in verify, and then
    rank 1's verify raises, or the holder's open of its second checkpoint fails
    with EIO. The record still leads with the holder's wrong data and rank, the
    later failure after it, and a healthy retry leaves the plan failed.
    Integration: it runs three thread ranks with torch, which takes over 2 s."""
    torch = pytest.importorskip("torch")
    verify, open_fd = TorchSaveScenario.verify, faults.open_fd
    mine = f"rank{holder}"

    def failing_open(path: str | Path, flags: int = os.O_RDONLY) -> int | Fault:
        if threading.current_thread().name == mine and "/ckpt-1/" in str(path):
            return faults.classify(OSError(errno.EIO, "planted"), "open", path)
        return open_fd(path, flags)

    def planted(self: Any, ctx: RunContext, params: TorchSaveParams) -> None:
        me = threading.current_thread().name
        if me == mine:
            [first] = ctx.target.rglob(f"ckpt-0/rank{holder}.pt")
            state = torch.load(first, weights_only=True)
            state["layer0000.weight"].view(-1)[0] += 1
            torch.save(state, first)
        verify(self, ctx, params)
        if later == "raise" and me == "rank1":
            raise RuntimeError("planted verify failure")

    monkeypatch.setattr(TorchSaveScenario, "verify", planted)
    if later == "eio":
        monkeypatch.setattr(checkpoint, "open_fd", failing_open)

    codes, record = run_ranks(
        "checkpoint.torch_save", tmp_path, SAVE_ALL, 3, monkeypatch
    )

    run = tmp_path / "prism-checkpoint" / record["run_id"]
    found = (
        f"{run}/ckpt-0/rank{holder}.pt differs from the seeded state dict at tensor "
        "layer0000.weight (blake2b)"
    )
    after = {
        "raise": "rank 1 also failed, scenario_error: planted verify failure",
        "eio": f"verify faults: open EIO 1, first verify: open of {run}/ckpt-1/"
        f"rank{holder}.pt raised EIO; 1 of 2 files checked",
    }[later]
    error = {"kind": "verify_mismatch", "message": f"{found}; {after}"}
    assert (codes, record["error"]) == (
        [4, 4, 4],
        {**error, "rank": holder, "capability": None},
    )
    assert _plan_verdict(tmp_path, [record, healthy_save]) == "fail"


@pytest.mark.integration
@pytest.mark.parametrize("holder", [0, 2])
def test_a_torch_save_finding_follows_an_earlier_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    healthy_save: dict[str, Any],
    holder: int,
) -> None:
    """Rank `holder` of 3 runs out of memory in its first decode in verify, of its
    intact first checkpoint, and then finds its second checkpoint changed. The
    record leads with the holder's wrong data and rank, the failed decode after
    it, and a healthy retry leaves the plan failed. Integration: it runs three
    thread ranks with torch, which takes over 2 s."""
    torch = pytest.importorskip("torch")
    verify, load = TorchSaveScenario.verify, torch.load
    mine, loads = f"rank{holder}", itertools.count()

    def out_of_memory_first(*args: Any, **kwargs: Any) -> Any:
        loaded = load(*args, **kwargs)
        if threading.current_thread().name == mine and next(loads) == 0:
            raise MemoryError
        return loaded

    def planted(self: Any, ctx: RunContext, params: TorchSaveParams) -> None:
        if threading.current_thread().name == mine:
            [second] = ctx.target.rglob(f"ckpt-1/rank{holder}.pt")
            state = load(second, weights_only=True)
            state["layer0000.weight"].view(-1)[0] += 1
            torch.save(state, second)
        verify(self, ctx, params)

    monkeypatch.setattr(TorchSaveScenario, "verify", planted)
    monkeypatch.setattr(torch, "load", out_of_memory_first)

    codes, record = run_ranks(
        "checkpoint.torch_save", tmp_path, SAVE_ALL, 3, monkeypatch
    )

    run = tmp_path / "prism-checkpoint" / record["run_id"]
    message = (
        f"{run}/ckpt-1/rank{holder}.pt differs from the seeded state dict at tensor "
        f"layer0000.weight (blake2b); rank {holder} also failed, scenario_error: "
        f"cannot decode {run}/ckpt-0/rank{holder}.pt: MemoryError: "
    )
    error = {"kind": "verify_mismatch", "message": message}
    assert (codes, record["error"]) == (
        [4, 4, 4],
        {**error, "rank": holder, "capability": None},
    )
    assert _plan_verdict(tmp_path, [record, healthy_save]) == "fail"


def _zero_synced(path: Path) -> None:
    """Overwrite `path` with zeros of its size and fsync it, a lost write."""
    with open(path, "r+b") as f:
        f.write(bytes(path.stat().st_size))
        os.fsync(f.fileno())


def _cut_half(path: Path) -> None:
    os.truncate(path, path.stat().st_size // 2)


def _other_state(path: Path) -> None:
    """Overwrite `path` with another valid torch checkpoint, of a state dict that
    the run never saved, and fsync it."""
    import torch

    with open(path, "r+b") as f:
        f.truncate(0)
        torch.save({"layer0000.weight": torch.zeros(4)}, f)
        f.flush()
        os.fsync(f.fileno())


def _metadata_bytes(path: Path) -> None:
    """Overwrite `path`, a shard file, with the bytes of its checkpoint's
    `.metadata` and fsync it, another file's valid payload."""
    with open(path, "r+b") as f:
        f.truncate(0)
        f.write((path.parent / ".metadata").read_bytes())
        os.fsync(f.fileno())


def _rewritten(path: Path, data: bytes) -> None:
    """Overwrite `path` with `data` and fsync it."""
    with open(path, "r+b") as f:
        f.truncate(0)
        f.write(data)
        os.fsync(f.fileno())


def _flip_tensor_byte(path: Path) -> None:
    """Flip the lowest bit of the first byte of tensor data in `path`, a
    `torch.save` file or a DCP shard file, and fsync it. Each holds its tensors'
    bytes in zip members named `<archive>/data/<n>`, stored uncompressed after
    their 30-byte local header, name, and extra field, and the first one holds
    layer0000.weight. torch.load checks no CRC, so the file still decodes."""
    data = bytearray(path.read_bytes())
    for header in re.finditer(rb"PK\x03\x04", data):
        at = header.start()
        name_len = int.from_bytes(data[at + 26 : at + 28], "little")
        extra_len = int.from_bytes(data[at + 28 : at + 30], "little")
        if re.fullmatch(rb"[^/]+/data/\d+", data[at + 30 : at + 30 + name_len]):
            data[at + 30 + name_len + extra_len] ^= 1
            _rewritten(path, bytes(data))
            return
    raise AssertionError(f"{path} holds no tensor data")


def _renamed_in_metadata(old: bytes, new: bytes) -> Callable[[Path], None]:
    """Return a damage that replaces each `old` in `path`, a DCP `.metadata`, with
    `new` of the same length, and fsyncs it: a `.metadata` that still unpickles but
    names a file in place of another."""

    def rename(path: Path) -> None:
        data = path.read_bytes()
        assert old in data, path
        _rewritten(path, data.replace(old, new))

    return rename


def _damage_at(
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    stage: str,
    file: str,
    damage: Any,
) -> list[Path]:
    """Patch `stage`, `run_phase` or `verify`, of `scenario` to apply `damage` to
    the one file named `file` under the target before it runs, and return the list
    that gets the damaged path."""
    cls = load_scenario(scenario)
    real = getattr(cls, stage)
    damaged: list[Path] = []

    def damage_then(self: Any, *args: Any) -> None:
        ctx = next(a for a in args if isinstance(a, RunContext))
        [path] = ctx.target.rglob(file)
        damage(path)
        damaged.append(path)
        real(self, *args)

    monkeypatch.setattr(cls, stage, damage_then)
    return damaged


@pytest.mark.integration
@pytest.mark.parametrize("damage", [_zero_synced, _cut_half], ids=["zeros", "cut"])
@pytest.mark.parametrize(
    ("scenario", "file"),
    [
        pytest.param("checkpoint.torch_load", "rank0.pt", id="load"),
        pytest.param("checkpoint.dcp_load", "__0_0.distcp", id="dcp-load"),
        pytest.param("checkpoint.dcp_load", ".metadata", id="dcp-load-metadata"),
        pytest.param("checkpoint.dcp_load_full", "__0_0.distcp", id="dcp-load-full"),
    ],
)
def test_saved_checkpoint_read_back_wrong_is_a_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    file: str,
    damage: Any,
) -> None:
    """A file that setup saved and read back, and that the load then finds zeroed
    or cut short, fails the run with `verify_mismatch` naming the file, which the
    rank that saved it judges by its digest after the failed load, with the load's
    own error after it. Integration: each case saves and loads with torch, about
    2 s."""
    pytest.importorskip("torch")
    damaged = _damage_at(monkeypatch, scenario, "run_phase", file, damage)

    code, record = run(
        capsys, scenario, tmp_path, "device=cpu", "target_bytes=1MiB", "events=1"
    )

    [path] = damaged
    error = record["error"]
    assert (code, error["kind"], error["rank"]) == (4, "verify_mismatch", 0), error
    assert error["message"].startswith(
        f"{path} changed since setup read it back (blake2b); rank 0 also failed, "
        "scenario_error: "
    ), error


def _judged_out_of_fds(
    monkeypatch: pytest.MonkeyPatch, scenario: str, spent: str
) -> None:
    """Patch `run_phase` of `scenario` so that each open of a file named `spent`
    by `faults.open_fd`, the open of `read_digest_and_close`, runs out of file
    descriptors."""
    cls = load_scenario(scenario)
    run_phase, real_open = cls.run_phase, faults.open_fd

    def out_of_fds(path: str | Path, flags: int = os.O_RDONLY) -> int | Fault:
        if Path(path).name != spent:
            return real_open(path, flags)
        return faults.classify(
            OSError(errno.EMFILE, "Too many open files"), "open", path
        )

    def run_phase_out_of_fds(self: Any, *args: Any) -> None:
        monkeypatch.setattr(faults, "open_fd", out_of_fds)
        run_phase(self, *args)

    monkeypatch.setattr(cls, "run_phase", run_phase_out_of_fds)


@pytest.mark.parametrize(
    "op", ["load", "open"], ids=["load-out-of-memory", "open-out-of-fds"]
)
def test_a_torch_load_judgment_out_of_descriptors_follows_the_load_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    op: str,
) -> None:
    """A torch_load whose first load runs out of memory, or whose open of the file
    to load runs out of file descriptors, reads its saved file again to judge it,
    and that open runs out of file descriptors: the run fails with the load's
    `scenario_error`, and the judgment's client limit follows it, so the record
    names the limit's words once."""
    torch = pytest.importorskip("torch")
    run_phase = TorchLoadScenario.run_phase

    def out_of_memory(*args: Any, **kwargs: Any) -> Any:
        raise MemoryError

    def open_out_of_fds(path: str, mode: Any, io_mode: Any) -> int:
        if mode != "r":
            return open_for(path, mode, io_mode)
        raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), path)

    def run_phase_failing(self: Any, *args: Any) -> None:
        if op == "load":
            monkeypatch.setattr(torch, "load", out_of_memory)
        else:
            monkeypatch.setattr(checkpoint, "open_for", open_out_of_fds)
        run_phase(self, *args)

    monkeypatch.setattr(TorchLoadScenario, "run_phase", run_phase_failing)
    _judged_out_of_fds(monkeypatch, "checkpoint.torch_load", "rank0.pt")
    sets = ["device=cpu", "target_bytes=64KiB", "events=1", "cache=as-is"]

    code, record = run(capsys, "checkpoint.torch_load", tmp_path, *sets)

    path = tmp_path / "target" / "prism-checkpoint" / record["run_id"] / "ckpt-0"
    message = {
        "load": (
            f"cannot decode {path}/rank0.pt: MemoryError: ; open of {path}/rank0.pt "
            f"raised EMFILE: {LIMIT}"
        ),
        "open": (
            f"[Errno 24] Too many open files: '{path}/rank0.pt'; open of "
            f"{path}/rank0.pt raised EMFILE: {LIMIT}"
        ),
    }[op]
    error = {"kind": "scenario_error", "message": message, "rank": 0}
    assert (code, record["error"]) == (4, {**error, "capability": None})


UNDECODED = "cannot decode a.pt: MemoryError: "
"""The words of a load's error that `_judge_saved` follows in the tests below."""


def test_a_load_judgment_notes_the_first_open_out_of_descriptors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A judgment after a failed load whose opens of both saved files run out of
    file descriptors judges neither file, counts both as skipped reads of its
    stage, and only the first file's client limit joins the notes of the load's
    error."""
    saved = {str(tmp_path / name): b"" for name in ("a.pt", "b.pt")}

    def out_of_fds(path: str | Path, flags: int = os.O_RDONLY) -> int | Fault:
        return faults.classify(
            OSError(errno.EMFILE, "Too many open files"), "open", path
        )

    monkeypatch.setattr(faults, "open_fd", out_of_fds)
    store = Store()
    check = Check(store, "load", None, frozenset(), frozenset(), "files")
    err = ScenarioError(ErrorKind.SCENARIO_ERROR, UNDECODED)

    checkpoint._judge_saved(check, saved, "load", err)

    words = f"{UNDECODED}; open of {tmp_path}/a.pt raised EMFILE: {LIMIT}"
    skipped = {
        Finding(None, "load", "judged", None, ""): Kept(0, ""),
        Finding(None, "load", "read", None, "", "files"): Kept(0, ""),
        Finding(None, "load", "skipped", None, "", "files"): Kept(2, ""),
    }
    assert (error_words(err), findings(store)) == (words, (skipped, {}))


def test_a_load_judgment_counts_a_file_a_client_limit_left_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A judgment after a failed load over 2 saved files, whose read of the first
    meets EIO and whose open of the second runs out of file descriptors, judges
    neither. The words of the load's storage error count both files, the first
    unread and the second skipped, `0 of 2 files checked`, and the second's
    client limit joins the notes of the load's error."""
    for name in ("a.pt", "b.pt"):
        (tmp_path / name).write_bytes(b"saved")
    saved = {str(tmp_path / name): b"" for name in ("a.pt", "b.pt")}
    real_open = faults.open_fd

    def eio(fd: int) -> Iterator[bytes]:
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    def second_out_of_fds(path: str | Path, flags: int = os.O_RDONLY) -> int | Fault:
        if str(path).endswith("/b.pt"):
            err = OSError(errno.EMFILE, "Too many open files")
            return faults.classify(err, "open", path)
        return real_open(path, flags)

    monkeypatch.setattr(faults, "_chunks", eio)
    monkeypatch.setattr(faults, "open_fd", second_out_of_fds)
    store = Store()
    check = Check(store, "load", None, frozenset(), frozenset(), "files")
    err = ScenarioError(ErrorKind.SCENARIO_ERROR, UNDECODED)

    checkpoint._judge_saved(check, saved, "load", err)

    held: Held = {}
    merge(held, 0, store.doc())
    words = (
        f"load faults: read EIO 1, first load: read of {tmp_path}/a.pt raised EIO; "
        "0 of 2 files checked"
    )
    assert (error_words(err), outcome({}, held, [], frozenset())) == (
        f"{UNDECODED}; open of {tmp_path}/b.pt raised EMFILE: {LIMIT}",
        Failure(kind=ErrorKind.IO_ERROR, message=words, rank=0),
    )


@pytest.mark.parametrize(
    ("scenario", "owner", "files"),
    [
        pytest.param("torch_load", "torch", 1, id="torch_load"),
        pytest.param("dcp_load", LOADER, 2, id="dcp_load"),
    ],
)
@pytest.mark.parametrize(("events", "failed"), [(1, 1), (3, 3)])
def test_a_failed_load_reports_the_judged_loads_and_files(
    scenario: str,
    owner: str,
    files: int,
    events: int,
    failed: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failed load whose saved files cannot be reread reports zero files
    checked. The error includes a load tally only if the phase judged a load."""
    pytest.importorskip("torch")
    module = importlib.import_module(owner)
    real = module.load
    calls = itertools.count(1)
    cls = load_scenario(f"checkpoint.{scenario}")
    run_phase = cls.run_phase

    def failing_load(*args: Any, **kwargs: Any) -> Any:
        if next(calls) == failed:
            raise OSError(errno.EIO, "planted")
        return real(*args, **kwargs)

    def eio(fd: int) -> Iterator[bytes]:
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    def run_phase_with_unreadable_files(self: Any, *args: Any) -> None:
        with monkeypatch.context() as phase_patch:
            phase_patch.setattr(faults, "_chunks", eio)
            run_phase(self, *args)

    monkeypatch.setattr(module, "load", failing_load)
    monkeypatch.setattr(cls, "run_phase", run_phase_with_unreadable_files)
    sets = ["device=cpu", "target_bytes=1MiB", "cache=as-is", f"events={events}"]
    code, record = run(capsys, f"checkpoint.{scenario}", tmp_path, *sets)
    assert code == 4
    message = record["error"]["message"]
    if events == 1:
        assert f"; 0 of {files} files checked" in message
        assert "loads" not in message
    else:
        assert f"; 2 of 2 loads, 0 of {files} files checked" in message


@pytest.mark.parametrize("held", [False, True], ids=["alone", "after-a-held-limit"])
def test_a_load_judgment_raises_a_failed_close_after_a_read_out_of_descriptors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: bool
) -> None:
    """A judgment after a failed load whose read of saved file b.pt runs out of
    file descriptors, and whose close of that file then raises EIO, raises the
    `IoError` that names the read and the close, a storage error and no client
    limit, with the load's error after it as a note. When the open of a.pt ran
    out of file descriptors before, a.pt counts as skipped and that client limit
    follows the load's error in the note."""
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    b.write_bytes(b"saved")
    real_open, real_close = faults.open_fd, faults.close_fault

    def open_a_out_of_fds(path: str | Path, flags: int = os.O_RDONLY) -> int | Fault:
        if Path(path) != a:
            return real_open(path, flags)
        return faults.classify(
            OSError(errno.EMFILE, "Too many open files"), "open", path
        )

    def read_out_of_fds(fd: int) -> Iterator[bytes]:
        raise OSError(errno.EMFILE, "Too many open files")

    def close_with_eio(fd: int, closed: str | Path) -> Fault | None:
        return real_close(fd, closed) or Fault("close", "EIO", str(closed))

    monkeypatch.setattr(faults, "open_fd", open_a_out_of_fds)
    monkeypatch.setattr(faults, "_chunks", read_out_of_fds)
    monkeypatch.setattr(faults, "close_fault", close_with_eio)
    store = Store()
    check = Check(store, "load", None, frozenset(), frozenset(), "files")
    err = ScenarioError(ErrorKind.SCENARIO_ERROR, UNDECODED)
    saved = {str(b): b""} | ({str(a): b""} if held else {})

    with pytest.raises(PrismError) as raised:
        checkpoint._judge_saved(check, saved, "load", err)

    failed = f"read of {b} raised EMFILE: {LIMIT}; close of {b} raised EIO"
    limit = f"; open of {a} raised EMFILE: {LIMIT}" if held else ""
    words = f"{failed}; also failed, scenario_error: {UNDECODED}{limit}"
    nothing = {
        Finding(None, "load", "judged", None, ""): Kept(0, ""),
        Finding(None, "load", "read", None, "", "files"): Kept(0, ""),
    }
    skipped = {Finding(None, "load", "skipped", None, "", "files"): Kept(1, "")}
    assert (raised.value.kind, error_words(raised.value)) == (ErrorKind.IO_ERROR, words)
    assert findings(store) == (nothing | (skipped if held else {}), {})


def test_a_dcp_load_judgment_out_of_descriptors_judges_the_next_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A dcp_load whose load of a shard file cut to half fails reads each file that
    rank 0 saved again to judge it, `.metadata` first, whose open runs out of file
    descriptors. The rank still judges the shard file, so the run fails with
    `verify_mismatch` naming it, with the load's error and the client limit after
    it."""
    pytest.importorskip("torch")
    damaged = _damage_at(
        monkeypatch, "checkpoint.dcp_load", "run_phase", "__0_0.distcp", _cut_half
    )
    _judged_out_of_fds(monkeypatch, "checkpoint.dcp_load", ".metadata")
    sets = ["device=cpu", "target_bytes=64KiB", "events=1", "cache=as-is"]

    code, record = run(capsys, "checkpoint.dcp_load", tmp_path, *sets)

    [shard] = damaged
    lead = (
        f"{shard} changed since setup read it back (blake2b); rank 0 also failed, "
        "scenario_error: DCP failed on rank 0: "
    )
    tail = f"; open of {shard.parent}/.metadata raised EMFILE: {LIMIT}"
    error = record["error"]
    assert (code, error["kind"], error["rank"]) == (4, "verify_mismatch", 0), error
    assert error["message"].startswith(lead), error
    assert error["message"].endswith(tail), error


_LOAD_VERIFY_SETS = (
    "device=cpu",
    "events=5",
    "cache=as-is",
    "target_bytes=64KiB",
    "max_tensor_share=0.5",
)


def _zero_first_tensor(path: Path) -> None:
    """Zero up to 4 KiB of the first tensor record and keep the ZIP structure intact."""
    data = path.read_bytes()
    local_header = b"PK\x03\x04"
    for header in re.finditer(local_header, data):
        at = header.start()
        name_len = int.from_bytes(data[at + 26 : at + 28], "little")
        extra_len = int.from_bytes(data[at + 28 : at + 30], "little")
        if not re.fullmatch(rb"[^/]+/data/\d+", data[at + 30 : at + 30 + name_len]):
            continue
        start = at + 30 + name_len + extra_len
        next_header = data.find(local_header, start)
        boundary = len(data) if next_header == -1 else next_header
        payload_end = data.find(b"PK\x07\x08", start, boundary)
        assert payload_end - start >= 512, f"{path} has fewer than 512 tensor bytes"
        end = min(start + 4096, payload_end)
        assert any(data[start:end]), f"{path} already holds zeros in the damage range"
        with path.open("r+b") as stream:
            stream.seek(start)
            stream.write(bytes(end - start))
            stream.flush()
            os.fsync(stream.fileno())
        return
    raise AssertionError(f"{path} holds no tensor data")


def _patch_load_verify(
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    target: object,
    name: str,
    replacement: object,
) -> None:
    """Apply a patch only during the scenario's verify call."""
    cls = load_scenario(scenario)
    verify = cls.verify

    def verify_with_patch(self: Any, ctx: RunContext, params: Any) -> None:
        with monkeypatch.context() as patch:
            patch.setattr(target, name, replacement)
            verify(self, ctx, params)

    monkeypatch.setattr(cls, "verify", verify_with_patch)


@pytest.mark.parametrize("damaged", [True, False], ids=["damaged", "healthy"])
@pytest.mark.parametrize(
    ("scenario", "file", "bound_event"),
    [
        pytest.param("checkpoint.torch_load", "rank0.pt", "ckpt-0", id="torch-load"),
        pytest.param("checkpoint.dcp_load", "__0_0.distcp", "ckpt-4", id="dcp-load"),
        pytest.param(
            "checkpoint.dcp_load_full", "__0_0.distcp", "ckpt-4", id="dcp-load-full"
        ),
    ],
)
def test_load_verify_judges_the_saved_file_of_every_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    file: str,
    bound_event: str,
    damaged: bool,
) -> None:
    """Verify finds damage in a middle load's file even when all loads succeed.

    Only a run with intact files records a bound on distinct bytes.
    """
    pytest.importorskip("torch")
    damaged_paths = (
        _damage_at(
            monkeypatch, scenario, "run_phase", f"ckpt-2/{file}", _zero_first_tensor
        )
        if damaged
        else []
    )
    keep = () if damaged else ("keep=true",)
    code, record = run(capsys, scenario, tmp_path, *_LOAD_VERIFY_SETS, *keep)

    if damaged:
        [path] = damaged_paths
        source = path if file == "rank0.pt" else path.parent
        assert (code, record["status"], record["error"]) == (
            4,
            "failed",
            {
                "kind": "verify_mismatch",
                "message": (
                    f"load 3 of {source} differs from the seeded state dict at tensor "
                    "layer0000.weight (blake2b); "
                    f"rank 0 also failed, verify_mismatch: {path} changed since setup "
                    "read it back (blake2b)"
                ),
                "rank": 0,
                "capability": None,
            },
        )
        assert record["data_pattern"] == "seeded:0"
    else:
        assert (code, record["status"], record["error"]) == (0, "ok", None)
        run_dir = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
        bound = (run_dir / bound_event / file).stat().st_size
        assert record["data_pattern"] == f"seeded:0; distinct<={bound}"
    [load] = record["phases"]
    assert (load["name"], load["ops"]) == ("load", 5)


@pytest.mark.parametrize(
    ("scenario", "file", "syscall", "checked"),
    [
        pytest.param(
            "checkpoint.torch_load",
            "rank0.pt",
            "read",
            "4 of 5 files, 1 of 1 loads",
            id="torch-load-read",
        ),
        pytest.param(
            "checkpoint.torch_load",
            "rank0.pt",
            "close",
            "5 of 5 files, 1 of 1 loads",
            id="torch-load-close",
        ),
        pytest.param(
            "checkpoint.dcp_load",
            "__0_0.distcp",
            "read",
            "9 of 10 files, 1 of 1 loads",
            id="dcp-load-read",
        ),
        pytest.param(
            "checkpoint.dcp_load",
            "__0_0.distcp",
            "close",
            "10 of 10 files, 1 of 1 loads",
            id="dcp-load-close",
        ),
    ],
)
def test_a_load_verify_read_that_fails_is_a_storage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    file: str,
    syscall: str,
    checked: str,
) -> None:
    """A read or a close that fails in verify's reread of a saved file is a
    storage fault of verify, and the record keeps no distinct bound.
    """
    pytest.importorskip("torch")
    read = faults.read_digest_and_close
    suffix = f"ckpt-2/{file}"

    def read_with_eio(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        if not str(path).endswith(suffix):
            return read(path)
        if syscall == "read":
            return Fault("read", "EIO", str(path)), None
        digest, _ = read(path)
        return digest, Fault("close", "EIO", str(path))

    _patch_load_verify(
        monkeypatch, scenario, checkpoint, "read_digest_and_close", read_with_eio
    )
    code, record = run(capsys, scenario, tmp_path, *_LOAD_VERIFY_SETS)

    path = tmp_path / "target" / "prism-checkpoint" / record["run_id"] / suffix
    assert (code, record["status"], record["error"]) == (
        4,
        "failed",
        {
            "kind": "scenario_error",
            "message": (
                f"verify faults: {syscall} EIO 1, first verify: {syscall} of {path} "
                f"raised EIO; {checked} checked"
            ),
            "rank": 0,
            "capability": None,
        },
    )
    assert record["data_pattern"] == "seeded:0"


@pytest.mark.parametrize(
    ("scenario", "file", "load_number", "source"),
    [
        pytest.param(
            "checkpoint.torch_load", "rank0.pt", 5, "ckpt-4/rank0.pt", id="torch-load"
        ),
        pytest.param("checkpoint.dcp_load", "__0_0.distcp", 5, "ckpt-4", id="dcp-load"),
    ],
)
def test_a_changed_saved_file_outlives_a_load_judgment_that_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    file: str,
    load_number: int,
    source: str,
) -> None:
    """Verify reports a changed file even if checking a loaded state raises."""
    pytest.importorskip("torch")
    damaged = _damage_at(
        monkeypatch, scenario, "run_phase", f"ckpt-2/{file}", _zero_first_tensor
    )

    def digests_out_of_memory(state: object) -> None:
        raise MemoryError("planted")

    _patch_load_verify(
        monkeypatch, scenario, checkpoint, "_digests", digests_out_of_memory
    )
    code, record = run(capsys, scenario, tmp_path, *_LOAD_VERIFY_SETS)

    [path] = damaged
    load_source = path if file == "rank0.pt" else path.parent
    judged = path.parent.parent / source
    assert (code, record["status"], record["error"]) == (
        4,
        "failed",
        {
            "kind": "verify_mismatch",
            "message": (
                f"load 3 of {load_source} differs from the seeded state dict at tensor "
                "layer0000.weight (blake2b); "
                f"rank 0 also failed, verify_mismatch: {path} changed since setup "
                "read it back (blake2b); "
                f"rank 0 also failed, scenario_error: cannot judge load "
                f"{load_number} of {judged}: "
                "MemoryError: planted"
            ),
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize("mode", ["damaged", "healthy", "raising"])
@pytest.mark.parametrize(
    ("scenario", "file", "load_number", "source"),
    [
        pytest.param(
            "checkpoint.torch_load", "rank0.pt", 5, "ckpt-4/rank0.pt", id="torch-load"
        ),
        pytest.param("checkpoint.dcp_load", "__0_0.distcp", 5, "ckpt-4", id="dcp-load"),
    ],
)
def test_a_load_verify_out_of_descriptors_judges_the_next_saved_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    file: str,
    load_number: int,
    source: str,
    mode: str,
) -> None:
    """Verify checks later files after an open runs out of file descriptors.

    The open failure still fails the run when the other files are intact, and its
    words join the error of a load judgment that raises.
    """
    pytest.importorskip("torch")
    real_open = faults.open_fd
    suffix = f"ckpt-1/{file}"

    def out_of_fds(path: str | Path, flags: int = os.O_RDONLY) -> int | Fault:
        if str(path).endswith(suffix):
            return faults.classify(
                OSError(errno.EMFILE, "Too many open files"), "open", path
            )
        return real_open(path, flags)

    def digests_out_of_memory(state: object) -> None:
        raise MemoryError("planted")

    damaged_paths = (
        _damage_at(
            monkeypatch, scenario, "run_phase", f"ckpt-2/{file}", _zero_first_tensor
        )
        if mode == "damaged"
        else []
    )
    _patch_load_verify(monkeypatch, scenario, faults, "open_fd", out_of_fds)
    if mode == "raising":
        _patch_load_verify(
            monkeypatch, scenario, checkpoint, "_digests", digests_out_of_memory
        )
    code, record = run(capsys, scenario, tmp_path, *_LOAD_VERIFY_SETS)

    run_dir = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
    spent = run_dir / suffix
    limit = f"open of {spent} raised EMFILE: {LIMIT}"
    if mode == "damaged":
        [path] = damaged_paths
        load_source = path if file == "rank0.pt" else path.parent
        kind = "verify_mismatch"
        message = (
            f"load 3 of {load_source} differs from the seeded state dict at tensor "
            "layer0000.weight (blake2b); "
            f"rank 0 also failed, verify_mismatch: {path} changed since setup "
            "read it back (blake2b); "
            f"rank 0 also failed, scenario_error: {limit}"
        )
    elif mode == "raising":
        judged = run_dir / source
        kind = "scenario_error"
        message = (
            f"cannot judge load {load_number} of {judged}: MemoryError: planted; "
            f"also failed, scenario_error: {limit}"
        )
    else:
        kind = "scenario_error"
        message = limit
    assert (code, record["status"], record["error"]) == (
        4,
        "failed",
        {
            "kind": kind,
            "message": message,
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("scenario", "file", "damage", "words"),
    [
        pytest.param(
            "checkpoint.torch_save", "rank0.pt", _zero_synced, "", id="save-zeros"
        ),
        pytest.param("checkpoint.torch_save", "rank0.pt", _cut_half, "", id="save-cut"),
        pytest.param(
            "checkpoint.torch_save",
            "rank0.pt",
            _other_state,
            " differs from the seeded state dict at tensor layer0000.weight (blake2b)",
            id="save-other",
        ),
        pytest.param(
            "checkpoint.dcp_save", "__0_0.distcp", _zero_synced, "", id="dcp-zeros"
        ),
        pytest.param(
            "checkpoint.dcp_save", "__0_0.distcp", _cut_half, "", id="dcp-cut"
        ),
        pytest.param(
            "checkpoint.dcp_save", "__0_0.distcp", _metadata_bytes, "", id="dcp-other"
        ),
    ],
)
def test_timed_save_that_does_not_decode_is_a_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    file: str,
    damage: Any,
    words: str,
) -> None:
    """A file that a timed save wrote, which verify then finds zeroed, cut short,
    or holding another file's valid payload, fails the run with `verify_mismatch`
    naming the file, or the checkpoint and its shard file under DCP: by a fresh
    save of the same state that decodes where the file does not, or by the tensor
    digests of a file that decodes to another state dict. Integration: each case
    saves and loads with torch, about 2 s."""
    pytest.importorskip("torch")
    damaged = _damage_at(monkeypatch, scenario, "verify", file, damage)

    code, record = run(
        capsys, scenario, tmp_path, "device=cpu", "target_bytes=1MiB", "events=1"
    )

    [path] = damaged
    what = path if scenario == "checkpoint.torch_save" else path.parent
    lead = words or " does not decode, but a fresh save of the same state does: "
    error = record["error"]
    assert (code, error["kind"], error["rank"]) == (4, "verify_mismatch", 0), error
    assert error["message"].startswith(f"{what}{lead}"), error
    assert str(path) in error["message"], error


@pytest.mark.integration
@pytest.mark.parametrize("scenario", [name for name, _ in CHECKPOINTS])
def test_torch_failure_on_intact_bytes_is_a_storage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
) -> None:
    """A `RuntimeError` that torch raises in every load of a checkpoint whose bytes
    are intact, the loads of a fresh save included, fails the run with
    `scenario_error`, since torch's error says nothing of the bytes. Integration:
    each case saves with torch, about 2 s."""
    torch = pytest.importorskip("torch")

    def fails(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("planted")

    monkeypatch.setattr(torch, "load", fails)
    code, record = run(
        capsys, scenario, tmp_path, "device=cpu", "target_bytes=1MiB", "events=1"
    )

    assert (code, record["error"]["kind"]) == (4, "scenario_error"), record["error"]
    assert "RuntimeError: planted" in record["error"]["message"], record["error"]


def _no_memory(*args: Any, **kwargs: Any) -> Any:
    raise MemoryError


def _no_space(*args: Any, **kwargs: Any) -> Any:
    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))


@pytest.mark.integration
@pytest.mark.parametrize(
    ("scenario", "file", "owner", "name", "fails"),
    [
        pytest.param(
            "checkpoint.torch_save", "rank0.pt", "torch", "save", _no_memory, id="torch"
        ),
        pytest.param(
            "checkpoint.dcp_save",
            "__0_0.distcp",
            "prism_bench.scenarios.checkpoint",
            "_save_alone",
            _no_memory,
            id="dcp-memory",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            "__0_0.distcp",
            "tempfile",
            "TemporaryDirectory",
            _no_space,
            id="dcp-temp",
        ),
    ],
)
def test_fresh_save_that_runs_out_leaves_a_storage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    file: str,
    owner: str,
    name: str,
    fails: Any,
) -> None:
    """A saved file that does not decode, judged by a fresh save that runs out of
    memory or of temp space, fails the run with the decode's `scenario_error`
    naming the file, since the reference that failed shows nothing of the bytes.
    Integration: each case saves and loads with torch, about 2 s."""
    pytest.importorskip("torch")
    damaged = _damage_at(monkeypatch, scenario, "verify", file, _cut_half)
    module = importlib.import_module(owner)
    real = getattr(module, name)

    def fails_in_verify(*args: Any, **kwargs: Any) -> Any:
        # The timed save runs before verify cuts the file.
        return real(*args, **kwargs) if not damaged else fails(*args, **kwargs)

    monkeypatch.setattr(module, name, fails_in_verify)
    code, record = run(
        capsys, scenario, tmp_path, "device=cpu", "target_bytes=1MiB", "events=1"
    )

    [path] = damaged
    error = record["error"]
    assert (code, error["kind"]) == (4, "scenario_error"), error
    assert str(path) in error["message"], error


@pytest.mark.parametrize(
    ("scenario", "events", "failing", "words"),
    [
        pytest.param(
            "checkpoint.torch_save",
            1,
            {0},
            "cannot decode {ckpt}/rank0.pt: MemoryError: ",
            id="torch",
        ),
        pytest.param(
            "checkpoint.torch_save",
            2,
            {0, 3},
            "cannot decode {ckpt}/rank0.pt: MemoryError: ",
            id="torch-both",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            1,
            {0},
            "DCP failed on rank 0: MemoryError reading {ckpt}/__0_0.distcp "
            "(checkpoint {ckpt})",
            id="dcp",
        ),
    ],
)
def test_a_decode_that_runs_out_once_is_a_storage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    events: int,
    failing: set[int],
    words: str,
) -> None:
    """A first decode in verify that runs out of memory once it read the file, of
    a checkpoint whose bytes are intact, fails the run with that decode's
    `scenario_error`, though the fresh save and the decode after it work, since
    torch's error says nothing of the bytes. When the first decode of each of two
    such checkpoints runs out, the first checkpoint's error is the run's: a torch
    save's verify calls torch.load three times per file, for the first decode,
    the fresh save, and the second decode, so calls 0 and 3 are the first
    decodes of its two files."""
    torch = pytest.importorskip("torch")
    real, loads = torch.load, itertools.count()
    cls = load_scenario(scenario)
    verify = cls.verify

    def out_of_memory_first(*args: Any, **kwargs: Any) -> Any:
        loaded = real(*args, **kwargs)
        if next(loads) in failing:
            raise MemoryError
        return loaded

    def verify_out_of_memory_first(self: Any, ctx: RunContext, params: Any) -> None:
        monkeypatch.setattr(torch, "load", out_of_memory_first)
        verify(self, ctx, params)

    monkeypatch.setattr(cls, "verify", verify_out_of_memory_first)
    sets = ["device=cpu", "target_bytes=64KiB", f"events={events}", "cache=as-is"]
    code, record = run(capsys, scenario, tmp_path, *sets)

    ckpt = tmp_path / "target" / "prism-checkpoint" / record["run_id"] / "ckpt-0"
    error = record["error"]
    assert (code, error["kind"], error["message"]) == (
        4,
        "scenario_error",
        words.format(ckpt=ckpt),
    ), error


@pytest.mark.parametrize(
    ("damage", "cause"),
    [
        pytest.param(_zero_synced, "invalid load key, '\\x00'.", id="zeros"),
        pytest.param(_cut_half, "pickle data was truncated", id="cut"),
    ],
)
def test_dcp_save_metadata_that_does_not_decode_is_a_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    damage: Any,
    cause: str,
) -> None:
    """A `.metadata` that a timed DCP save wrote, which verify then finds zeroed
    or cut short, fails the run with `verify_mismatch` naming the checkpoint and
    the unpickling error, in torch's words of the failed read, by a fresh save of
    the same state that decodes where the checkpoint does not. No read of a
    rank-local `__0.metadata`, which no save writes, turns it into a storage
    error."""
    pytest.importorskip("torch")
    damaged = _damage_at(
        monkeypatch, "checkpoint.dcp_save", "verify", ".metadata", damage
    )
    sets = ["device=cpu", "target_bytes=64KiB", "events=1", "cache=as-is"]

    code, record = run(capsys, "checkpoint.dcp_save", tmp_path, *sets)

    [path] = damaged
    ckpt = path.parent
    lead = (
        f"{ckpt} does not decode, but a fresh save of the same state does: DCP "
        "failed on rank 0: "
    )
    error = record["error"]
    message = error["message"]
    assert (code, error["kind"], error["rank"]) == (4, "verify_mismatch", 0), error
    assert message.startswith(lead), error
    assert message.endswith(f" (checkpoint {ckpt})"), error
    assert (cause in message, "__0.metadata" in message) == (True, False), error


def test_small_torch_save_file_cut_to_half_is_a_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A file of a 64 KiB torch save that verify finds cut to half, so short that
    torch's zip reader seeks before its start, which lseek(2) refuses with EINVAL,
    fails the run with `verify_mismatch` naming the file, in the words of the
    decode's `ValueError`, by a fresh save of the same state that decodes where
    the file does not, since no storage call failed."""
    pytest.importorskip("torch")
    damaged = _damage_at(
        monkeypatch, "checkpoint.torch_save", "verify", "rank0.pt", _cut_half
    )
    sets = ["device=cpu", "target_bytes=64KiB", "events=1", "cache=as-is"]

    code, record = run(capsys, "checkpoint.torch_save", tmp_path, *sets)

    [path] = damaged
    message = (
        f"{path} does not decode, but a fresh save of the same state does: "
        f"cannot decode {path}: ValueError: seek to an offset the file cannot have"
    )
    error = {"kind": "verify_mismatch", "message": message}
    assert (code, record["error"]) == (4, {**error, "rank": 0, "capability": None})


def _deleted(path: Path) -> None:
    path.unlink()


DCP_SAVE = {"device": "cpu", "target_bytes": "64KiB", "events": 1, "cache": "as-is"}
"""The params of a 1-rank `checkpoint.dcp_save` of one small checkpoint."""


@pytest.fixture(scope="module")
def healthy_dcp_save(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The record of a 1-rank `checkpoint.dcp_save` of `DCP_SAVE` with nothing
    planted, as a healthy retry."""
    pytest.importorskip("torch")
    root = tmp_path_factory.mktemp("healthy-dcp")
    with pytest.MonkeyPatch.context() as monkeypatch:
        codes, record = run_ranks("checkpoint.dcp_save", root, DCP_SAVE, 1, monkeypatch)
    assert (codes, record["status"]) == ([0], "ok")
    return record


UNSAVED = (
    "{ckpt} does not decode, but a fresh save of the same state does: DCP failed on "
    "rank 0: {error}: '{ckpt}/{name}' reading {ckpt}/{name} (checkpoint {ckpt})"
)
"""The words of a DCP checkpoint whose `.metadata` names `name`, a path that no
save wrote, whose open raised `error`."""

ENOENT = "FileNotFoundError: [Errno 2] No such file or directory"
EISDIR = "IsADirectoryError: [Errno 21] Is a directory"
ENOTDIR = "NotADirectoryError: [Errno 20] Not a directory"
DELETED = (
    "verify faults: open ENOENT 1, first verify: open of {ckpt}/{name} raised "
    "ENOENT; 0 of 1 checkpoints checked"
)
"""The words of a DCP checkpoint whose file `name`, which the save wrote, is
gone before verify."""


@pytest.mark.parametrize(
    ("spelled", "file", "damage", "kind", "words", "verdict"),
    [
        pytest.param(
            None,
            ".metadata",
            _deleted,
            "scenario_error",
            DELETED.replace("{name}", ".metadata"),
            "pass",
            id="metadata-deleted",
        ),
        pytest.param(
            ".",
            ".metadata",
            _deleted,
            "scenario_error",
            DELETED.replace("{name}", ".metadata"),
            "pass",
            id="metadata-deleted-dot",
        ),
        pytest.param(
            None,
            "__0_0.distcp",
            _deleted,
            "scenario_error",
            DELETED.replace("{name}", "__0_0.distcp"),
            "pass",
            id="shard-deleted",
        ),
        pytest.param(
            ".",
            "__0_0.distcp",
            _deleted,
            "scenario_error",
            DELETED.replace("{name}", "__0_0.distcp"),
            "pass",
            id="shard-deleted-dot",
        ),
        pytest.param(
            None,
            ".metadata",
            _renamed_in_metadata(b"__0_0.distcp", b"__0_1.distcp"),
            "verify_mismatch",
            UNSAVED.replace("{error}", ENOENT).replace("{name}", "__0_1.distcp"),
            "fail",
            id="names-0_1",
        ),
        pytest.param(
            None,
            ".metadata",
            _renamed_in_metadata(b"__0_0.distcp", b"__1_0.distcp"),
            "verify_mismatch",
            UNSAVED.replace("{error}", ENOENT).replace("{name}", "__1_0.distcp"),
            "fail",
            id="names-1_0",
        ),
        pytest.param(
            None,
            ".metadata",
            _renamed_in_metadata(b"__0_0.distcp", b"../../../../"),
            "verify_mismatch",
            UNSAVED.replace("{error}", EISDIR).replace("{name}", "../../../.."),
            "fail",
            id="names-a-directory",
        ),
        pytest.param(
            None,
            ".metadata",
            _renamed_in_metadata(b"__0_0.distcp", b".metadata/xy"),
            "verify_mismatch",
            UNSAVED.replace("{error}", ENOTDIR).replace("{name}", ".metadata/xy"),
            "fail",
            id="names-a-path-through-a-file",
        ),
    ],
)
def test_dcp_save_failed_open_is_storage_only_when_the_save_wrote_the_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    healthy_dcp_save: dict[str, Any],
    spelled: str | None,
    file: str,
    damage: Callable[[Path], None],
    kind: str,
    words: str,
    verdict: str,
) -> None:
    """In dcp_save's verify, an open of `.metadata` or of a shard file that the
    save wrote that raises ENOENT is a storage fault, also under `--target .`,
    where DCP names each file without the `./` that the run's paths begin with,
    so the run fails with `scenario_error` and a healthy retry passes the plan. A
    `.metadata` that still unpickles but names, in place of the shard file, a
    path that no save wrote, one bit from the real name, a directory, or a path
    through a file, fails the run with `verify_mismatch` naming the checkpoint,
    whether the open raised ENOENT, EISDIR, or ENOTDIR, by a fresh save that
    decodes where the checkpoint does not, and a healthy retry leaves the plan
    failed."""
    pytest.importorskip("torch")
    damaged = _damage_at(monkeypatch, "checkpoint.dcp_save", "verify", file, damage)
    sets = [f"{k}={v}" for k, v in DCP_SAVE.items()]
    if spelled is not None:
        (tmp_path / "target").mkdir()
        monkeypatch.chdir(tmp_path / "target")

    code, record = run(capsys, "checkpoint.dcp_save", tmp_path, *sets, spelled=spelled)

    # The checkpoint as the target's walk spells it, so under `--target .` with no
    # `./`, as DCP names the files in it.
    [path] = damaged
    error = {"kind": kind, "message": words.format(ckpt=path.parent)}
    assert (code, record["error"]) == (4, {**error, "rank": 0, "capability": None})
    runs = [record, healthy_dcp_save]
    assert _plan_verdict(tmp_path, runs, "checkpoint.dcp_save", 1, DCP_SAVE) == verdict


class _FailingReads:
    """A file object that hands each call on to `stream`, but whose reads raise an
    `OSError` of `code`."""

    def __init__(self, stream: Any, code: int) -> None:
        self._stream = stream
        self._code = code

    def __enter__(self) -> "_FailingReads":  # noqa: PYI034, no subclass reuses it
        return self

    def __exit__(self, *exc: object) -> None:
        self._stream.close()

    def __getattr__(self, name: str) -> Any:
        if name not in ("read", "readinto", "read1", "readinto1", "readline", "peek"):
            return getattr(self._stream, name)

        def fail(*args: Any, **kwargs: Any) -> Any:
            raise OSError(self._code, os.strerror(self._code))

        return fail


@pytest.mark.parametrize(
    ("scenario", "damage", "call", "file", "code"),
    [
        pytest.param(
            "checkpoint.torch_save",
            None,
            "read",
            "rank0.pt",
            errno.EMFILE,
            id="torch-read",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            None,
            "read",
            ".metadata",
            errno.EMFILE,
            id="dcp-read",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            None,
            "open",
            ".metadata",
            errno.EMFILE,
            id="dcp-open-metadata",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            None,
            "open",
            "__0_0.distcp",
            errno.ENFILE,
            id="dcp-open-shard",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            _renamed_in_metadata(b"__0_0.distcp", b"__0_1.distcp"),
            "open",
            "__0_1.distcp",
            errno.EMFILE,
            id="dcp-open-unsaved",
        ),
    ],
)
def test_a_save_verify_out_of_descriptors_raises_the_client_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    damage: Callable[[Path], None] | None,
    call: str,
    file: str,
    code: int,
) -> None:
    """In a save's verify, each open or each read of one file of the checkpoint
    that raises EMFILE or ENFILE, a client out of file descriptors, fails the run
    with `scenario_error` naming the call, the file, and the client limit, and no
    fresh save judges the checkpoint as wrong data: a read of the file a torch save
    wrote, a read or an open of a DCP `.metadata`, an open of a shard file, and an
    open of a file that no save wrote, which a `.metadata` names in place of the
    shard file."""
    pytest.importorskip("torch")
    cls = load_scenario(scenario)
    verify = cls.verify
    real_open, real_fdopen = Path.open, os.fdopen

    def planted(path: Path) -> bool:
        return path.parent.name == "ckpt-0" and path.name == file

    def path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if planted(self) and call == "open":
            raise OSError(code, os.strerror(code))
        stream = real_open(self, *args, **kwargs)
        return _FailingReads(stream, code) if planted(self) else stream

    def fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
        stream = real_fdopen(fd, *args, **kwargs)
        linked = Path(os.readlink(f"/proc/self/fd/{fd}"))
        return _FailingReads(stream, code) if planted(linked) else stream

    def verify_out_of_fds(self: Any, ctx: RunContext, params: Any) -> None:
        monkeypatch.setattr(Path, "open", path_open)
        monkeypatch.setattr(os, "fdopen", fdopen)
        verify(self, ctx, params)

    monkeypatch.setattr(cls, "verify", verify_out_of_fds)
    if damage is not None:
        _damage_at(monkeypatch, scenario, "verify", ".metadata", damage)
    sets = ["device=cpu", "target_bytes=64KiB", "events=1", "cache=as-is"]

    exit_code, record = run(capsys, scenario, tmp_path, *sets)

    run_dir = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
    name = errno.errorcode[code]
    message = f"{call} of {run_dir}/ckpt-0/{file} raised {name}: {LIMIT}"
    error = {"kind": "scenario_error", "message": message, "rank": 0}
    assert (exit_code, record["error"]) == (4, {**error, "capability": None})


TORCH_SAVE = {"device": "cpu", "target_bytes": "64KiB", "events": 1, "cache": "as-is"}
"""The params of a 1-rank `checkpoint.torch_save` of one small checkpoint."""


@pytest.mark.parametrize(
    "code", [errno.EIO, errno.ESTALE, errno.EMFILE], ids=["eio", "estale", "emfile"]
)
@pytest.mark.parametrize(
    ("again", "judged"), [(False, 0), (True, 1)], ids=["torch", "read-again"]
)
def test_a_save_verify_read_that_fails_once_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    again: bool,
    judged: int,
    code: int,
) -> None:
    """In torch_save's verify, the first `readinto` of the file the save wrote
    raises an `OSError` of `code` once. torch's zip reader then reads again with
    `read`, and the load fails, or with `again` the load first reads the head
    and goes on past that error, as a reader that reads again does, and returns
    the saved state. Either way the run fails with exit 4 and the plan does not
    pass on it: an EIO or an ESTALE as verify's storage fault, with the file
    judged only when its load returned, and an EMFILE as the client limit."""
    torch = pytest.importorskip("torch")
    verify, real_fdopen, real_load = TorchSaveScenario.verify, os.fdopen, torch.load

    def fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
        stream = real_fdopen(fd, *args, **kwargs)
        if not os.readlink(f"/proc/self/fd/{fd}").endswith("/ckpt-0/rank0.pt"):
            return stream
        return _FailsOnce(stream, OSError(code, os.strerror(code)))

    def load_reading_again(f: Any, *args: Any, **kwargs: Any) -> Any:
        with suppress(OSError):
            f.readinto(bytearray(4))
        f.seek(0)
        return real_load(f, *args, **kwargs)

    def verify_failing_once(self: Any, ctx: RunContext, params: Any) -> None:
        monkeypatch.setattr(os, "fdopen", fdopen)
        if again:
            monkeypatch.setattr(torch, "load", load_reading_again)
        verify(self, ctx, params)

    monkeypatch.setattr(TorchSaveScenario, "verify", verify_failing_once)
    sets = [f"{k}={v}" for k, v in TORCH_SAVE.items()]

    exit_code, record = run(capsys, "checkpoint.torch_save", tmp_path, *sets)

    run_dir = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
    path, name = run_dir / "ckpt-0" / "rank0.pt", errno.errorcode[code]
    message = (
        f"read of {path} raised EMFILE: {LIMIT}"
        if code == errno.EMFILE
        else f"verify faults: read {name} 1, first verify: read of {path} raised "
        f"{name}; {judged} of 1 files checked"
    )
    error = {"kind": "scenario_error", "message": message, "rank": 0}
    verdict = _plan_verdict(tmp_path, [record], "checkpoint.torch_save", 1, TORCH_SAVE)
    assert (exit_code, record["error"], verdict) == (
        4,
        {**error, "capability": None},
        "inconclusive",
    )


NO_COPY = "DefaultCPUAllocator: can't allocate memory"
"""The words of torch's `RuntimeError` for a CPU allocation that fails."""


@pytest.mark.parametrize(
    ("scenario", "file", "owner", "name", "error", "first"),
    [
        pytest.param(
            "checkpoint.torch_save",
            "rank0.pt",
            "torch",
            "load",
            MemoryError(),
            "cannot decode {ckpt}/rank0.pt: MemoryError: ",
            id="torch",
        ),
        pytest.param(
            "checkpoint.torch_save",
            "rank0.pt",
            "os",
            "fdopen",
            MemoryError(),
            "cannot decode {ckpt}/rank0.pt: MemoryError: ",
            id="torch-stream",
        ),
        pytest.param(
            "checkpoint.torch_save",
            "rank0.pt",
            "os",
            "open",
            OSError(errno.EMFILE, os.strerror(errno.EMFILE)),
            "open of {ckpt}/rank0.pt raised EMFILE: the client ran out of file "
            "descriptors, a client limit and not a storage error; raise "
            "RLIMIT_NOFILE or fs.file-max",
            id="torch-open-out-of-fds",
        ),
        pytest.param(
            "checkpoint.torch_save",
            "rank0.pt",
            "torch",
            "load",
            OSError(errno.EIO, "planted"),
            "[Errno 5] planted",
            id="torch-oserror",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            "__0_0.distcp",
            "torch",
            "load",
            MemoryError(),
            "DCP failed on rank 0: MemoryError reading {ckpt}/__0_0.distcp "
            "(checkpoint {ckpt})",
            id="dcp",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            "__0_0.distcp",
            "torch",
            "zeros_like",
            RuntimeError(NO_COPY),
            f"cannot decode {{ckpt}}: RuntimeError: {NO_COPY}",
            id="dcp-copy",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            "__0_0.distcp",
            "torch",
            "zeros_like",
            OSError(errno.EIO, "planted"),
            "[Errno 5] planted",
            id="dcp-oserror",
        ),
    ],
)
def test_a_load_that_fails_once_leaves_later_checkpoints_judged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    file: str,
    owner: str,
    name: str,
    error: BaseException,
    first: str,
) -> None:
    """A first load in verify of an intact first checkpoint whose call `name` of
    `owner` fails once, an open that runs out of file descriptors, a decode or an
    allocation of the stream or of the copy the load fills that runs out of
    memory, or a call that raises an `OSError` no read raised, leaves the second
    checkpoint judged: one cut short fails the run with `verify_mismatch` naming
    it, with the first load's error after it. A failed allocation is that decode's
    `scenario_error`."""
    pytest.importorskip("torch")
    module = importlib.import_module(owner)
    real, calls = getattr(module, name), itertools.count()
    damaged = _damage_at(monkeypatch, scenario, "verify", f"ckpt-1/{file}", _cut_half)
    cls = load_scenario(scenario)
    verify = cls.verify

    def fails_first(*args: Any, **kwargs: Any) -> Any:
        if next(calls) == 0:
            raise error
        return real(*args, **kwargs)

    def verify_failing_first(self: Any, ctx: RunContext, params: Any) -> None:
        monkeypatch.setattr(module, name, fails_first)
        verify(self, ctx, params)

    monkeypatch.setattr(cls, "verify", verify_failing_first)
    sets = ["device=cpu", "target_bytes=64KiB", "events=2", "cache=as-is"]

    code, record = run(capsys, scenario, tmp_path, *sets)

    [path] = damaged
    what = path if scenario == "checkpoint.torch_save" else path.parent
    lead = f"{what} does not decode, but a fresh save of the same state does: "
    ckpt = path.parent.parent / "ckpt-0"
    tail = f"; rank 0 also failed, scenario_error: {first.format(ckpt=ckpt)}"
    error_doc = record["error"]
    assert (code, error_doc["kind"], error_doc["rank"]) == (4, "verify_mismatch", 0)
    assert error_doc["message"].startswith(lead), error_doc
    assert error_doc["message"].endswith(tail), error_doc


@pytest.mark.parametrize(
    ("scenario", "file", "decode", "error", "first"),
    [
        pytest.param(
            "checkpoint.torch_save",
            "rank0.pt",
            False,
            RuntimeError(NO_COPY),
            f"cannot judge {{ckpt}}/rank0.pt: RuntimeError: {NO_COPY}",
            id="torch",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            "__0_0.distcp",
            False,
            RuntimeError(NO_COPY),
            f"cannot judge {{ckpt}}: RuntimeError: {NO_COPY}",
            id="dcp",
        ),
        pytest.param(
            "checkpoint.torch_save",
            "rank0.pt",
            True,
            MemoryError("planted"),
            "cannot decode {ckpt}/rank0.pt: MemoryError: ",
            id="torch-second-decode",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            "__0_0.distcp",
            True,
            MemoryError("planted"),
            "DCP failed on rank 0: MemoryError reading {ckpt}/__0_0.distcp "
            "(checkpoint {ckpt})",
            id="dcp-second-decode",
        ),
    ],
)
def test_a_judgment_that_runs_out_once_leaves_later_checkpoints_judged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    file: str,
    decode: bool,
    error: Exception,
    first: str,
) -> None:
    """Digests of the first checkpoint's state in verify that run out of memory
    once, by `error`, torch's allocator error for a tensor's copy or Python's
    `MemoryError`, leave the second checkpoint judged: one cut short fails the
    run with `verify_mismatch` naming it, with the judgment's `scenario_error`
    naming the first checkpoint after it. With `decode`, the first decode of the
    first checkpoint ran out of memory once too, so the digests that fail are
    those of its second decode's state, and that first decode's error comes after
    the mismatch instead."""
    torch = pytest.importorskip("torch")
    damaged = _damage_at(monkeypatch, scenario, "verify", f"ckpt-1/{file}", _cut_half)
    cls = load_scenario(scenario)
    verify = cls.verify
    digests, load = checkpoint._digests, torch.load
    digested, loaded = itertools.count(), itertools.count()

    def digests_fail_first(state: Any) -> Any:
        if next(digested) == 0:
            raise error
        return digests(state)

    def load_fails_first(*args: Any, **kwargs: Any) -> Any:
        if next(loaded) == 0:
            raise MemoryError
        return load(*args, **kwargs)

    def verify_failing_first(self: Any, ctx: RunContext, params: Any) -> None:
        monkeypatch.setattr(checkpoint, "_digests", digests_fail_first)
        if decode:
            monkeypatch.setattr(torch, "load", load_fails_first)
        verify(self, ctx, params)

    monkeypatch.setattr(cls, "verify", verify_failing_first)
    sets = ["device=cpu", "target_bytes=64KiB", "events=2", "cache=as-is"]

    code, record = run(capsys, scenario, tmp_path, *sets)

    [path] = damaged
    what = path if scenario == "checkpoint.torch_save" else path.parent
    lead = f"{what} does not decode, but a fresh save of the same state does: "
    ckpt = path.parent.parent / "ckpt-0"
    tail = f"; rank 0 also failed, scenario_error: {first.format(ckpt=ckpt)}"
    error_doc = record["error"]
    assert (code, error_doc["kind"], error_doc["rank"]) == (4, "verify_mismatch", 0)
    assert error_doc["message"].startswith(lead), error_doc
    assert error_doc["message"].endswith(tail), error_doc


@pytest.mark.parametrize(
    ("scenario", "source"),
    [
        ("checkpoint.torch_load", "{run}/ckpt-0/rank0.pt"),
        ("checkpoint.dcp_load", "{run}/ckpt-0"),
    ],
)
def test_a_load_verify_judgment_that_runs_out_names_the_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    source: str,
) -> None:
    """Digests of a load's state in a load's verify that run out of memory fail
    the run with `scenario_error` naming the load whose state they judged."""
    pytest.importorskip("torch")
    cls = load_scenario(scenario)
    verify = cls.verify

    def digests_out_of_memory(state: Any) -> Any:
        raise MemoryError("planted")

    def verify_out_of_memory(self: Any, ctx: RunContext, params: Any) -> None:
        monkeypatch.setattr(checkpoint, "_digests", digests_out_of_memory)
        verify(self, ctx, params)

    monkeypatch.setattr(cls, "verify", verify_out_of_memory)
    sets = ["device=cpu", "target_bytes=64KiB", "events=1", "cache=as-is"]

    code, record = run(capsys, scenario, tmp_path, *sets)

    run_dir = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
    judged = source.format(run=run_dir)
    message = f"cannot judge load 1 of {judged}: MemoryError: planted"
    error = {"kind": "scenario_error", "message": message, "rank": 0}
    assert (code, record["error"]) == (4, {**error, "capability": None})


@pytest.mark.parametrize(
    ("scenario", "file", "first"),
    [
        pytest.param(
            "checkpoint.torch_save",
            "rank0.pt",
            "cannot decode {path}: MemoryError: ",
            id="torch",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            "__0_0.distcp",
            "DCP failed on rank 0: MemoryError reading {path} (checkpoint {ckpt})",
            id="dcp",
        ),
    ],
)
def test_a_changed_checkpoint_whose_second_decode_works_is_a_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    file: str,
    first: str,
) -> None:
    """A checkpoint whose bytes changed but still decode, whose first decode in
    verify runs out of memory once it read the file, is judged by its second
    decode: the run fails with `verify_mismatch` naming the file, or the
    checkpoint under DCP, and the changed tensor, with the first decode's
    `scenario_error` after it, and a healthy retry leaves the plan failed."""
    torch = pytest.importorskip("torch")
    real, loads = torch.load, itertools.count()
    cls = load_scenario(scenario)
    verify = cls.verify

    def out_of_memory_first(*args: Any, **kwargs: Any) -> Any:
        loaded = real(*args, **kwargs)
        if next(loads) == 0:
            raise MemoryError
        return loaded

    def verify_out_of_memory_first(self: Any, ctx: RunContext, params: Any) -> None:
        monkeypatch.setattr(torch, "load", out_of_memory_first)
        verify(self, ctx, params)

    monkeypatch.setattr(cls, "verify", verify_out_of_memory_first)
    damaged = _damage_at(monkeypatch, scenario, "verify", file, _flip_tensor_byte)
    params = {"device": "cpu", "target_bytes": "64KiB", "events": 1, "cache": "as-is"}
    sets = [f"{k}={v}" for k, v in params.items()]

    (tmp_path / "changed").mkdir()
    (tmp_path / "healthy").mkdir()
    code, record = run(capsys, scenario, tmp_path / "changed", *sets)
    monkeypatch.undo()
    healthy_code, healthy = run(capsys, scenario, tmp_path / "healthy", *sets)

    [path] = damaged
    what = path if scenario == "checkpoint.torch_save" else path.parent
    message = (
        f"{what} differs from the seeded state dict at tensor layer0000.weight "
        "(blake2b); rank 0 also failed, scenario_error: "
        + first.format(path=path, ckpt=path.parent)
    )
    error = {"kind": "verify_mismatch", "message": message}
    assert (code, record["error"], healthy_code) == (
        4,
        {**error, "rank": 0, "capability": None},
        0,
    )
    verdict = _plan_verdict(tmp_path, [record, healthy], scenario, 1, params)
    assert verdict == "fail"


def test_dcp_save_verify_raises_the_first_held_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When the first decode of each of two intact DCP checkpoints runs out of
    memory, and the second decode of each works, dcp_save's verify raises the
    first checkpoint's error after it judged both."""
    pytest.importorskip("torch")
    real = checkpoint._shard_reader
    failing: set[str] = set()

    def out_of_memory_first(ckpt: str, *args: Any) -> Any:
        reader = real(ckpt, *args)
        name = os.path.basename(ckpt)
        if name.startswith("ckpt-") and name not in failing:
            failing.add(name)
            reader.read_data = _no_memory
        return reader

    monkeypatch.setattr(checkpoint, "_shard_reader", out_of_memory_first)
    sets = ["device=cpu", "target_bytes=64KiB", "events=2", "cache=as-is"]

    code, record = run(capsys, "checkpoint.dcp_save", tmp_path, *sets)

    ckpt = tmp_path / "target" / "prism-checkpoint" / record["run_id"] / "ckpt-0"
    error = record["error"]
    assert (code, error["kind"], error["message"], failing) == (
        4,
        "scenario_error",
        f"DCP failed on rank 0: MemoryError (checkpoint {ckpt})",
        {"ckpt-0", "ckpt-1"},
    )


@pytest.mark.parametrize(
    ("scenario", "file"),
    [
        ("checkpoint.torch_load", "rank0.pt"),
        ("checkpoint.dcp_load", "__0_0.distcp"),
        ("checkpoint.dcp_load_full", "__0_0.distcp"),
    ],
)
def test_setup_read_back_failure_is_a_storage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    file: str,
) -> None:
    """A read back of a saved file that fails in setup fails the run with
    `io_error` naming the read, before any load."""
    pytest.importorskip("torch")
    real = faults.read_digest_and_close

    def eio(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        if Path(path).name == file:
            return Fault("read", "EIO", str(path)), None
        return real(path)

    monkeypatch.setattr(checkpoint, "read_digest_and_close", eio)
    code, record = run(
        capsys, scenario, tmp_path, "device=cpu", "target_bytes=1MiB", "events=1"
    )

    error = record["error"]
    assert (code, error["kind"], record["phases"]) == (4, "io_error", []), error
    assert error["message"].startswith("read of ") and error["message"].endswith(
        f"/ckpt-0/{file} raised EIO"
    ), error


@pytest.mark.integration
def test_user_checkpoint_read_back_wrong_stays_a_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `checkpoint_dir` that this run did not write and that does not decode
    fails the run with `scenario_error`, since no save of the run acknowledged
    its bytes. Integration: it saves and loads with torch."""
    torch = pytest.importorskip("torch")
    kept = tmp_path / "target" / "kept" / "ckpt-0"
    kept.mkdir(parents=True)
    torch.save({"w": torch.zeros(4)}, kept / "rank0.pt")
    _cut_half(kept / "rank0.pt")

    code, record = run(
        capsys,
        "checkpoint.torch_load",
        tmp_path,
        "device=cpu",
        "events=1",
        f"checkpoint_dir={kept}",
    )

    assert (code, record["error"]["kind"]) == (4, "scenario_error"), record["error"]


def _retyped(state: Any) -> Any:
    """Return `state` with every tensor's bytes viewed as float16."""
    import torch

    return {name: t.view(torch.float16) for name, t in state.items()}


def _unsqueezed(state: Any) -> Any:
    return {**state, "layer0000.weight": state["layer0000.weight"].unsqueeze(0)}


def _needs_grad(state: Any) -> Any:
    first = state["layer0000.weight"].clone().requires_grad_(True)
    return {**state, "layer0000.weight": first}


def _sparse(state: Any) -> Any:
    return {**state, "layer0000.weight": state["layer0000.weight"].to_sparse()}


def _no_state(state: Any) -> Any:
    return "not a state dict"


def _renamed(state: Any) -> Any:
    """Return `state` with `layer0000.weight` under the key 0."""
    renamed = dict(state)
    renamed[0] = renamed.pop("layer0000.weight")
    return renamed


DIFFERS = "differs from the seeded state dict at tensor layer0000.weight (blake2b)"


@pytest.mark.parametrize(
    ("change", "words"),
    [
        pytest.param(dict, None, id="same"),
        pytest.param(_retyped, f"w {DIFFERS}", id="dtype"),
        pytest.param(_unsqueezed, f"w {DIFFERS}", id="shape"),
        pytest.param(_needs_grad, f"w {DIFFERS}", id="grad"),
        pytest.param(_sparse, f"w {DIFFERS}", id="sparse"),
        pytest.param(
            _renamed,
            "w differs from the seeded state dict at tensor 0 (blake2b)",
            id="int-key",
        ),
        pytest.param(
            _no_state, "w decodes to a str, not a state dict of tensors", id="str"
        ),
        pytest.param(
            lambda state: {**state, "layer0000.weight": 1.0},
            "w decodes to a dict, not a state dict of tensors",
            id="no-tensor",
        ),
    ],
)
def test_digests_judge_dtype_shape_grad_layout_and_what_decodes(
    change: Any, words: str | None
) -> None:
    """A state dict differs from the seeded one at a tensor whose dtype, shape,
    `requires_grad`, or layout differs, though its values are the same, and at
    the key that stands first as text when keys of two types differ, and
    anything but a dict of tensors is wrong data in words of its type."""
    torch = pytest.importorskip("torch")
    from prism_bench.scenarios import synthetic_model

    seeded = synthetic_model.build(65536, torch.bfloat16, "lognormal", 0, "cpu", 0.05)

    got = checkpoint._differs(checkpoint._digests(seeded), "w", change(seeded))

    assert got == words


@pytest.mark.parametrize(
    ("scenario", "change", "words"),
    [
        pytest.param("checkpoint.torch_load", _retyped, DIFFERS, id="load-float16"),
        pytest.param("checkpoint.torch_load", _unsqueezed, DIFFERS, id="load-shape"),
        pytest.param("checkpoint.torch_load", _needs_grad, DIFFERS, id="load-grad"),
        pytest.param(
            "checkpoint.torch_load",
            _no_state,
            "decodes to a str, not a state dict of tensors",
            id="load-str",
        ),
        pytest.param("checkpoint.torch_save", _retyped, DIFFERS, id="save-float16"),
    ],
)
def test_torch_verify_judges_what_a_file_decodes_to(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    change: Any,
    words: str,
) -> None:
    """A torch checkpoint that holds the seeded bytes of a tensor under another
    dtype or shape, or with `requires_grad` set, differs from the seeded state
    dict, and one that decodes to anything but a state dict of tensors is wrong
    data too: a kept file that `torch_load` loads, and a file that `torch_save`
    wrote and verify then finds rewritten."""
    torch = pytest.importorskip("torch")
    from prism_bench.scenarios import synthetic_model

    sets = ["device=cpu", "target_bytes=64KiB", "events=1", "cache=as-is"]
    lead = ""
    if scenario == "checkpoint.torch_load":
        kept = tmp_path / "target" / "kept"
        kept.mkdir(parents=True)
        seeded = synthetic_model.build(
            65536, torch.bfloat16, "lognormal", 0, "cpu", 0.05
        )
        torch.save(change(seeded), kept / "rank0.pt")
        sets.append(f"checkpoint_dir={kept}")
        lead, paths = "load 1 of ", [kept / "rank0.pt"]
    else:

        def rewrite(path: Path) -> None:
            torch.save(change(torch.load(path, weights_only=True)), path)

        paths = _damage_at(monkeypatch, scenario, "verify", "rank0.pt", rewrite)

    code, record = run(capsys, scenario, tmp_path, *sets)

    [path] = paths
    error = record["error"] or {}
    assert (code, error.get("kind"), error.get("message")) == (
        4,
        "verify_mismatch",
        f"{lead}{path} {words}",
    ), error
