# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Checkpoint byte accounting on 2 CPU ranks started by `prism launch`: each rank's
bytes are the on-disk size of the files it wrote or read, a DCP save leaves a stray
shard with a writer's prefix out of its count, a rank that writes nothing
reports 0 and keeps an empty window, a file every rank on a node loads counts once per
node in each of two cold load events, which read their own checkpoints, and no warmup
phase runs. A DCP save and a sharded load move `target_bytes` on each rank. Under `writers`
on 4 ranks of 2 nodes, only the writers write, each the shard file of its position
among them, only the writers take one probe of the save's collectives in setup,
and a flipped shard fails verify on the writer that wrote it. A DCP
checkpoint saved on 2 ranks loads in full anywhere, and sharded only on 2 ranks, and
one saved by 2 writers on 4 ranks loads sharded only on 2 at twice the save's
`target_bytes` or whole at four times the save's `target_bytes`. A shard
corrupted under one rank fails verify, and so does a lost `.metadata` on every rank, a
byte count that fails after a save on one rank stops both before the next
save, and a shard count that one rank rejects, a kept checkpoint whose `.metadata` one
rank cannot read, or a checkpoint directory that one rank cannot create fails both in
setup, each without stranding the other rank. So does a shard, or the whole state dict of a full load, that one rank
cannot build in setup, or a verify buffer that one rank cannot allocate or hash, and a
save that fails on rank 1 alone names rank 1, and one that fails on rank 2 under a
writer layout names rank 2. A full load saves its checkpoint with one
node's ranks, or `save_ranks`, at any node count, and a save that fails on one saving
rank stops the ranks that save nothing. Four loads pass verify, and a fourth load
that writes nothing fails it. Teardown leaves the group while a gloo worker needs the
GIL. Each rank bounds its torch threads to its share of its node's CPUs. A rank that
fails or stops in a setup call that waits on the other ranks inside torch, the group
start, the device mesh start, the saving group's start, or the probe of the save's
collectives before the first setup save, ends every rank after PRISM_RDZV_TIMEOUT_S
with a record that names the call, each rank still in it, and where each waits. A
setup save slower than PRISM_RDZV_TIMEOUT_S still passes, and a kept checkpoint takes
no probe. A digest error on one rank lets every load finish, and a load error on one
rank stops both ranks before the next load."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from support.signals import default_stops

pytestmark = pytest.mark.integration
torch = pytest.importorskip("torch")

LAUNCH = [sys.executable, "-m", "prism_bench", "launch"]
TARGET_BYTES = 67108864
EVENTS = ["ckpt-0", "ckpt-1"]
SETS = ["device=cpu", f"target_bytes={TARGET_BYTES}", "dtype=float32", "events=1"]


# Rank 0 flips one byte in the middle of rank 1's shard of ckpt-0 and the ranks
# meet before the real verify runs, so only rank 1 reads the corrupt shard.
FLIP_RANK1_SHARD = """
import sys
import torch.distributed as dist
from prism_bench.cli import main
from prism_bench.scenarios.checkpoint import DcpSaveScenario

real = DcpSaveScenario.verify

def verify(self, ctx, params):
    if ctx.rank.rank == 0:
        with open(f"{self._dirs[0]}/__1_0.distcp", "r+b") as f:
            f.seek(f.seek(0, 2) // 2)
            flipped = f.read(1)[0] ^ 0xFF
            f.seek(-1, 1)
            f.write(bytes([flipped]))
    dist.barrier()
    real(self, ctx, params)

DcpSaveScenario.verify = verify
raise SystemExit(main(sys.argv[1:]))
"""

# Rank 0 flips one byte in the middle of its own shard of ckpt-0, the ranks meet,
# and rank 1 dies before the real verify runs, so no rank 1 joins a collective.
FLIP_RANK0_SHARD_KILL_RANK1 = """
import os
import signal
import sys
import torch.distributed as dist
from prism_bench.cli import main
from prism_bench.scenarios.checkpoint import DcpSaveScenario

real = DcpSaveScenario.verify

def verify(self, ctx, params):
    if ctx.rank.rank == 0:
        with open(f"{self._dirs[0]}/__0_0.distcp", "r+b") as f:
            f.seek(f.seek(0, 2) // 2)
            flipped = f.read(1)[0] ^ 0xFF
            f.seek(-1, 1)
            f.write(bytes([flipped]))
    dist.barrier()
    if ctx.rank.rank == 1:
        os.kill(os.getpid(), signal.SIGKILL)
    real(self, ctx, params)

DcpSaveScenario.verify = verify
raise SystemExit(main(sys.argv[1:]))
"""

# After the save phase, rank 0 removes ckpt-0's .metadata, as storage that lost it
# would, and the ranks meet before the real verify runs.
DROP_METADATA = """
import os
import sys
import torch.distributed as dist
from prism_bench.cli import main
from prism_bench.scenarios.checkpoint import DcpSaveScenario

real = DcpSaveScenario.verify

def verify(self, ctx, params):
    if ctx.rank.rank == 0:
        os.remove(f"{self._dirs[0]}/.metadata")
    dist.barrier()
    real(self, ctx, params)

DcpSaveScenario.verify = verify
raise SystemExit(main(sys.argv[1:]))
"""

# On rank 1, counting the bytes of the first save raises EIO.
FAIL_RANK1_COUNT = """
import errno
import os
import sys
from prism_bench.cli import main
from prism_bench.scenarios import checkpoint

def size(paths):
    raise OSError(errno.EIO, "injected post-save stat failure")

if os.environ["RANK"] == "1":
    checkpoint._size = size
raise SystemExit(main(sys.argv[1:]))
"""

ADD_STRAY_SHARD = """
import sys
from pathlib import Path
from torch.distributed.checkpoint.filesystem import FileSystemWriter
from prism_bench.cli import main

real = FileSystemWriter.finish

def finish(self, metadata, results):
    real(self, metadata, results)
    (Path(self.path) / "__0_9.distcp").write_bytes(b"x" * 4096)

FileSystemWriter.finish = finish
raise SystemExit(main(sys.argv[1:]))
"""

# On rank 1, creating the checkpoint directory ckpt-0 raises EIO.
FAIL_RANK1_MKDIR = """
import errno
import os
import sys
from prism_bench.cli import main

real = os.makedirs

def makedirs(path, *args, **kwargs):
    if os.path.basename(path) == "ckpt-0":
        raise OSError(errno.EIO, "injected mkdir failure")
    real(path, *args, **kwargs)

if os.environ["RANK"] == "1":
    os.makedirs = makedirs
raise SystemExit(main(sys.argv[1:]))
"""

FAIL_RANK3_STORE_CONNECT = """
import os
import sys
from torch._C import _distributed_c10d as c10d
from torch.distributed import DistNetworkError
from prism_bench.cli import main

real = c10d.TCPStore

def store(*args, **kwargs):
    if os.environ["RANK"] == "3" and not kwargs.get("is_master"):
        raise DistNetworkError("planted: connect to the store: Connection reset by peer")
    return real(*args, **kwargs)

c10d.TCPStore = store
raise SystemExit(main(sys.argv[1:]))
"""

EXHAUST_RANK3_STORE_FDS = """
import os
import resource
import sys
from torch._C import _distributed_c10d as c10d
from prism_bench.cli import main

real = c10d.TCPStore

def store(*args, **kwargs):
    if os.environ["RANK"] != "3" or kwargs.get("is_master"):
        return real(*args, **kwargs)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (len(os.listdir("/proc/self/fd")) - 1, hard))
    try:
        return real(*args, **kwargs)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))

c10d.TCPStore = store
raise SystemExit(main(sys.argv[1:]))
"""


FAIL_RANK2_GROUP_START = """
import os
import sys
import torch.distributed.distributed_c10d as c10d
from prism_bench.__main__ import main


class Failing:
    # torch reads the class's attributes before it constructs a backend.
    def __init__(self, real):
        self.real = real

    def __getattr__(self, name):
        return getattr(self.real, name)

    def __call__(self, *args, **kwargs):
        raise RuntimeError("planted: rank 2's gloo backend fails")


if os.environ["RANK"] == "2":
    c10d.ProcessGroupGloo = Failing(c10d.ProcessGroupGloo)
raise SystemExit(main(sys.argv[1:]))
"""

STALL_RANK2_BEFORE_GROUP_START = """
import os
import sys
import time
import torch.distributed as dist
from prism_bench.__main__ import main

real = dist.init_process_group


def init_process_group(*args, **kwargs):
    time.sleep(3600)
    return real(*args, **kwargs)


if os.environ["RANK"] == "2":
    dist.init_process_group = init_process_group
raise SystemExit(main(sys.argv[1:]))
"""

SLOW_RANK2_WRITE = """
import os
import sys
import time
from torch.distributed.checkpoint.filesystem import FileSystemWriter
from prism_bench.__main__ import main

real = FileSystemWriter.write_data
slowed = []


def write_data(self, *args, **kwargs):
    if not slowed:
        slowed.append(1)
        time.sleep(8)
    return real(self, *args, **kwargs)


if os.environ["RANK"] == "2":
    FileSystemWriter.write_data = write_data
raise SystemExit(main(sys.argv[1:]))
"""

STALL_RANK2_FIRST_COLLECTIVE = """
import os
import sys
import time
import torch.distributed.distributed_c10d as c10d
from prism_bench.__main__ import main

real = c10d._object_to_tensor
stalled = []


def _object_to_tensor(*args, **kwargs):
    if not stalled:
        stalled.append(1)
        time.sleep(3600)
    return real(*args, **kwargs)


if os.environ["RANK"] == "2":
    c10d._object_to_tensor = _object_to_tensor
raise SystemExit(main(sys.argv[1:]))
"""

STALL_RANK2_FIRST_CALL = """
import os
import sys
import time
import torch.distributed as dist
from prism_bench.__main__ import main

real = getattr(dist, "{name}")
stalled = []


def {name}(*args, **kwargs):
    if not stalled:
        stalled.append(1)
        time.sleep(3600)
    return real(*args, **kwargs)


if os.environ["RANK"] == "2":
    setattr(dist, "{name}", {name})
raise SystemExit(main(sys.argv[1:]))
"""

NO_GATHER_BEFORE_LOAD = """
import sys
import torch.distributed as dist
from prism_bench.__main__ import main
from prism_bench.scenarios.checkpoint import DcpLoadScenario

real_run_phase = DcpLoadScenario.run_phase
real_gather_object = dist.gather_object
load_started = False


def run_phase(self, *args, **kwargs):
    global load_started
    load_started = True
    return real_run_phase(self, *args, **kwargs)


def gather_object(*args, **kwargs):
    if not load_started:
        raise RuntimeError("planted: a collective before the load phase")
    return real_gather_object(*args, **kwargs)


DcpLoadScenario.run_phase = run_phase
dist.gather_object = gather_object
raise SystemExit(main(sys.argv[1:]))
"""

COUNT_COLLECTIVES_BEFORE_SAVE = """
import os
import sys
import torch.distributed as dist
from prism_bench.cli import main
from prism_bench.scenarios.checkpoint import DcpSaveScenario

counts = dict.fromkeys(
    ("gather_object", "scatter_object_list", "broadcast_object_list"), 0
)
real_run_phase = DcpSaveScenario.run_phase

def counted(name, real):
    def call(*args, **kwargs):
        counts[name] += 1
        return real(*args, **kwargs)
    return call

for name in counts:
    setattr(dist, name, counted(name, getattr(dist, name)))

def run_phase(self, phase, ctx, params, rec):
    calls = " ".join(map(str, counts.values()))
    os.write(2, f"collectives before save {ctx.rank.rank}: {calls}\\n".encode())
    return real_run_phase(self, phase, ctx, params, rec)

DcpSaveScenario.run_phase = run_phase
raise SystemExit(main(sys.argv[1:]))
"""

STALL_AFTER_SAVE_GROUP_START = """
import os
import sys
import time
import torch.distributed as dist
from prism_bench.__main__ import main

real = dist.new_group


def new_group(*args, **kwargs):
    group = real(*args, **kwargs)
    time.sleep(3600)
    return group


if os.environ["RANK"] == "1":
    dist.new_group = new_group
raise SystemExit(main(sys.argv[1:]))
"""

STALL_AFTER_MESH_START = """
import os
import sys
import time
import torch.distributed.device_mesh as device_mesh
from prism_bench.__main__ import main

real = device_mesh.init_device_mesh


def init_device_mesh(*args, **kwargs):
    mesh = real(*args, **kwargs)
    time.sleep(3600)
    return mesh


if os.environ["RANK"] == "2":
    device_mesh.init_device_mesh = init_device_mesh
raise SystemExit(main(sys.argv[1:]))
"""


# On every rank, a scan of ckpt-0 during the save phase raises EIO.
FAIL_SCAN = """
import errno
import os
import sys
from unittest.mock import patch
from prism_bench.cli import main
from prism_bench.scenarios.checkpoint import DcpSaveScenario

real = os.scandir
real_phase = DcpSaveScenario.run_phase

def scandir(path="."):
    if isinstance(path, (str, os.PathLike)) and os.path.basename(path) == "ckpt-0":
        raise OSError(errno.EIO, "injected scan failure", path)
    return real(path)

def run_phase(self, *args, **kwargs):
    with patch.object(os, "scandir", scandir):
        return real_phase(self, *args, **kwargs)

DcpSaveScenario.run_phase = run_phase
raise SystemExit(main(sys.argv[1:]))
"""

# On rank 1, building the seeded state dict raises MemoryError.
FAIL_RANK1_BUILD = """
import os
import sys
from prism_bench.cli import main
from prism_bench.scenarios import checkpoint

def build(*args):
    raise MemoryError("injected allocation failure")

if os.environ["RANK"] == "1":
    checkpoint._build = build
raise SystemExit(main(sys.argv[1:]))
"""

# On rank 1, building the whole seeded state dict raises MemoryError.
FAIL_RANK1_WHOLE_BUILD = """
import os
import sys
from prism_bench.cli import main
from prism_bench.scenarios import synthetic_model

def build(*args):
    raise MemoryError("injected allocation failure")

if os.environ["RANK"] == "1":
    synthetic_model.build = build
raise SystemExit(main(sys.argv[1:]))
"""

# On rank 1, allocating a verify buffer raises RuntimeError.
FAIL_RANK1_VERIFY_ALLOC = """
import os
import sys
import torch
from prism_bench.cli import main
from prism_bench.scenarios.checkpoint import DcpSaveScenario

real = DcpSaveScenario.verify

def zeros_like(*args, **kwargs):
    raise RuntimeError("injected allocation failure")

def verify(self, ctx, params):
    torch.zeros_like = zeros_like
    real(self, ctx, params)

if os.environ["RANK"] == "1":
    DcpSaveScenario.verify = verify
raise SystemExit(main(sys.argv[1:]))
"""

# On rank 1, hashing a loaded checkpoint in verify raises MemoryError.
FAIL_RANK1_VERIFY_DIGEST = """
import os
import sys
from prism_bench.cli import main
from prism_bench.scenarios import checkpoint

real = checkpoint.DcpSaveScenario.verify

def digests(state):
    raise MemoryError("injected allocation failure")

def verify(self, ctx, params):
    checkpoint._digests = digests
    real(self, ctx, params)

if os.environ["RANK"] == "1":
    checkpoint.DcpSaveScenario.verify = verify
raise SystemExit(main(sys.argv[1:]))
"""

FAIL_RANK_WRITE = """
import errno
import os
import sys
from torch.distributed.checkpoint.filesystem import FileSystemWriter
from prism_bench.cli import main

def write_data(*args):
    raise OSError(errno.ENOSPC, "No space left on device")

if os.environ["RANK"] == "{rank}":
    FileSystemWriter.write_data = write_data
raise SystemExit(main(sys.argv[1:]))
"""

# On rank 1, writing its shards raises ENOSPC.
FAIL_RANK1_WRITE = FAIL_RANK_WRITE.format(rank=1)
FAIL_RANK2_WRITE = FAIL_RANK_WRITE.format(rank=2)

# dcp.load call 4, the last op of events=4, returns without writing anything,
# so only a fresh zeroed destination shows the load did not happen. Four ops put a
# middle op before it, so a last op that loaded into the copy the earlier ops
# share would pass.
SKIP_LOAD4 = """
import sys
import torch.distributed.checkpoint.state_dict_loader as loader
from prism_bench.cli import main

real = loader.load
calls = []

def load(*args, **kwargs):
    calls.append(None)
    if len(calls) != 4:
        real(*args, **kwargs)

loader.load = load
raise SystemExit(main(sys.argv[1:]))
"""

FAIL_RANK1_LOAD_DIGEST = """
import os
import sys
from prism_bench.cli import main
from prism_bench.scenarios import checkpoint

real = checkpoint._digests
calls = []

def digests(state):
    calls.append(None)
    if len(calls) == 2:
        raise MemoryError("planted")
    return real(state)

if os.environ["RANK"] == "1":
    checkpoint._digests = digests
raise SystemExit(main(sys.argv[1:]))
"""

FAIL_RANK1_LOAD2 = """
import errno
import os
import sys
import torch.distributed.checkpoint.state_dict_loader as loader
from prism_bench.cli import main

real = loader.load
calls = []

def load(*args, **kwargs):
    calls.append(None)
    real(*args, **kwargs)
    if len(calls) == 2:
        raise OSError(errno.EIO, "planted")

if os.environ["RANK"] == "1":
    loader.load = load
raise SystemExit(main(sys.argv[1:]))
"""

# The ranks in HIDE_RANKS do not see rank 1's shards, so they count the shards of
# 1 rank.
HIDE_RANK1_SHARDS = """
import os
import sys
from prism_bench.cli import main
from prism_bench.scenarios import checkpoint

real = checkpoint._named_shards

def shards(ckpt):
    return [p for p in real(ckpt) if not os.path.basename(p).startswith("__1_")]

if os.environ["RANK"] in os.environ["HIDE_RANKS"].split():
    checkpoint._named_shards = shards
raise SystemExit(main(sys.argv[1:]))
"""

# Each DCP save appends its rank and checkpoint directory to the file SAVES, and on
# rank 1 every read back of a file of ckpt-0 that setup saved fails with EIO.
FAIL_RANK1_READ_BACK = """
import os
import sys
from torch.distributed.checkpoint import state_dict_saver
from prism_bench.cli import main
from prism_bench.scenarios import checkpoint
from prism_bench.storage.faults import Fault

real_save = state_dict_saver.save
real_read = checkpoint.read_digest_and_close

def save(*args, **kwargs):
    with open(os.environ["SAVES"], "a") as f:
        f.write(os.environ["RANK"] + " " + os.path.basename(kwargs["storage_writer"].path) + "\\n")
    return real_save(*args, **kwargs)

def read_digest_and_close(path):
    if os.path.basename(os.path.dirname(path)) == "ckpt-0":
        return Fault("read", "EIO", str(path)), None
    return real_read(path)

state_dict_saver.save = save
if os.environ["RANK"] == "1":
    checkpoint.read_digest_and_close = read_digest_and_close
raise SystemExit(main(sys.argv[1:]))
"""

# On rank 1, the first read of a DCP checkpoint's .metadata raises EIO.
FAIL_RANK1_METADATA = """
import errno
import os
import sys
from torch.distributed.checkpoint.filesystem import FileSystemReader
from prism_bench.cli import main

real = FileSystemReader.read_metadata
fired = []

def read_metadata(self, *args, **kwargs):
    if not fired:
        fired.append(self.path)
        raise OSError(errno.EIO, "injected read failure")
    return real(self, *args, **kwargs)

if os.environ["RANK"] == "1":
    FileSystemReader.read_metadata = read_metadata
raise SystemExit(main(sys.argv[1:]))
"""

# Each rank's release starts an all_reduce with a Python callback on its result.
# Rank 1 starts 0.5 s late, so rank 0's callback runs on a gloo worker thread once
# the all_reduce completes, and it needs the GIL while rank 0 leaves the group.
GLOO_CALLBACK_AT_RELEASE = """
import os
import sys
import time
import torch
import torch.distributed as dist
from prism_bench.cli import main
from prism_bench.scenarios.checkpoint import DcpSaveScenario

real = DcpSaveScenario.release

def release(self, ctx, params):
    if os.environ["RANK"] == "1":
        time.sleep(0.5)
    dist.all_reduce(torch.zeros(1), async_op=True).get_future().then(lambda f: None)
    real(self, ctx, params)

DcpSaveScenario.release = release
raise SystemExit(main(sys.argv[1:]))
"""


def run(
    ranks: int,
    scenario: str,
    target: Path,
    out: Path,
    *sets: str,
    entry: tuple[str, ...] = ("-m", "prism_bench"),
    status: int = 0,
    nodes: int = 1,
    timeout: float = 120,
) -> Any:
    """Run `scenario` on `ranks` CPU ranks split over `nodes` simulated nodes through
    `python <entry>`, assert the exit status and that stdout is one JSON document,
    and return it."""
    record, _ = run_with_stderr(
        ranks,
        scenario,
        target,
        out,
        *sets,
        entry=entry,
        status=status,
        nodes=nodes,
        timeout=timeout,
    )
    return record


def run_with_stderr(
    ranks: int,
    scenario: str,
    target: Path,
    out: Path,
    *sets: str,
    entry: tuple[str, ...] = ("-m", "prism_bench"),
    status: int = 0,
    nodes: int = 1,
    timeout: float = 120,
) -> tuple[Any, str]:
    """Run the job, check its exit status, and return its JSON record and stderr."""
    argv = [*LAUNCH, "--ranks", str(ranks), "--nodes", str(nodes), "--"]
    argv += [sys.executable, *entry]
    argv += ["run", scenario, "--target", str(target), "--out", str(out), "--json"]
    for s in [*SETS, *sets]:
        argv += ["--set", s]
    with subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=default_stops,  # noqa: PLW1509, the hook takes no lock
    ) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # prism launch forwards SIGTERM to every rank. The SIGKILL that
            # subprocess.run sends on timeout would reach the launcher alone.
            proc.terminate()
            proc.communicate()
            raise
    assert proc.returncode == status, stderr
    return json.loads(stdout), stderr


def _rank_exits(stderr: str) -> list[tuple[int, int]]:
    return sorted(
        (int(rank), int(code))
        for rank, code in re.findall(r"^rank=(\d+) exit=(\d+) t=", stderr, re.MULTILINE)
    )


def test_dcp_store_connect_failure_fails_every_rank_gloo_4ranks(tmp_path: Path) -> None:
    """When rank 3's connect to the store raises a planted connection reset, the
    launcher and every rank exit 4, the record holds rank 3's error with kind
    `scenario_error`, and the target stays empty."""
    target = tmp_path / "target"
    target.mkdir()
    record, stderr = run_with_stderr(
        4,
        "checkpoint.dcp_save",
        target,
        tmp_path / "out",
        "target_bytes=1MiB",
        entry=("-c", FAIL_RANK3_STORE_CONNECT),
        status=4,
        timeout=60,
    )

    assert _rank_exits(stderr) == [(0, 4), (1, 4), (2, 4), (3, 4)], stderr
    assert record["status"] == "failed"
    assert record["error"] == {
        "kind": "scenario_error",
        "message": "planted: connect to the store: Connection reset by peer",
        "rank": 3,
        "capability": None,
    }
    assert list(target.iterdir()) == []


def test_dcp_store_connect_timeout_fails_every_rank_gloo_4ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `PRISM_RDZV_TIMEOUT_S=10`, rank 3's connect to the store keeps failing on
    EMFILE, and the job ends within the 60 s run limit. The launcher and every rank
    exit 4, the record holds rank 3's EMFILE error with kind `scenario_error`, and the
    target stays empty."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "10")
    target = tmp_path / "target"
    target.mkdir()
    record, stderr = run_with_stderr(
        4,
        "checkpoint.dcp_save",
        target,
        tmp_path / "out",
        "target_bytes=1MiB",
        entry=("-c", EXHAUST_RANK3_STORE_FDS),
        status=4,
        timeout=60,
    )

    assert _rank_exits(stderr) == [(0, 4), (1, 4), (2, 4), (3, 4)], stderr
    assert record["status"] == "failed"
    error = record["error"]
    assert error["kind"] == "scenario_error"
    assert error["rank"] == 3
    message = re.sub(r"(?<=of )\(\S+, \d+\)", "(HOST, PORT)", error["message"])
    message = re.sub(r"(?<=connect to )\S+(?= \(errno:)", "HOST:PORT", message)
    assert message == (
        "The client socket has failed to connect to any network address of (HOST, PORT). "
        "The client socket cannot be initialized to connect to HOST:PORT "
        "(errno: 24 - Too many open files)."
    )
    assert list(target.iterdir()) == []


def test_dcp_store_connect_succeeds_gloo_4ranks(tmp_path: Path) -> None:
    """A healthy CPU save exits 0 on the launcher and every rank and records an
    `ok` job with one save phase."""
    target = tmp_path / "target"
    target.mkdir()
    record, stderr = run_with_stderr(
        4,
        "checkpoint.dcp_save",
        target,
        tmp_path / "out",
        "target_bytes=1MiB",
        status=0,
        timeout=60,
    )

    assert _rank_exits(stderr) == [(0, 0), (1, 0), (2, 0), (3, 0)], stderr
    assert record["status"] == "ok"
    assert [phase["name"] for phase in record["phases"]] == ["save"]


@pytest.mark.parametrize("scenario", ["dcp_save", "dcp_load", "dcp_load_full"])
def test_dcp_run_leaves_nothing_on_its_target_gloo_2ranks(
    scenario: str, tmp_path: Path
) -> None:
    """A passing DCP job leaves nothing on its target, its checkpoint run
    directory included."""
    target = tmp_path / "target"
    target.mkdir()
    record = run(
        2, f"checkpoint.{scenario}", target, tmp_path / "out", *_whole(scenario)
    )

    assert (
        record["status"],
        record["error"],
        record["teardown"],
        os.listdir(target),
    ) == ("ok", None, "done", [])


def test_a_rank_failing_in_the_group_start_fails_every_rank_gloo_4ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 2's gloo backend raises during group start. The record names where
    the other ranks wait in torch and adds rank 2's error as a note. Every rank
    exits 4 within the run limit."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "5")
    target = tmp_path / "target"
    target.mkdir()
    record, stderr = run_with_stderr(
        4,
        "checkpoint.dcp_save",
        target,
        tmp_path / "out",
        "target_bytes=1MiB",
        entry=("-c", FAIL_RANK2_GROUP_START),
        status=4,
        timeout=60,
    )
    assert _rank_exits(stderr) == [(0, 4), (1, 4), (2, 4), (3, 4)], stderr
    assert record["status"] == "failed"
    error = record["error"]
    assert error["kind"] == "scenario_error"
    assert error["rank"] == 0
    pattern = (
        r"setup's torch group start did not finish within 5 s on ranks 0, 1, 3 in "
        r"\w+ \(distributed_c10d\.py:\d+\), PRISM_RDZV_TIMEOUT_S; rank 2 also failed, "
        r"scenario_error: planted: rank 2's gloo backend fails"
    )
    assert re.fullmatch(pattern, error["message"]), error["message"]
    assert list(target.iterdir()) == []


def test_a_rank_stopped_before_the_group_start_fails_every_rank_gloo_4ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 2 stalls before entering gloo's group start. The record names the
    other ranks' frame in torch and rank 2's frame in the planted call. Every
    rank exits 4 within the run limit."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "5")
    target = tmp_path / "target"
    target.mkdir()
    record, stderr = run_with_stderr(
        4,
        "checkpoint.dcp_save",
        target,
        tmp_path / "out",
        "target_bytes=1MiB",
        entry=("-c", STALL_RANK2_BEFORE_GROUP_START),
        status=4,
        timeout=60,
    )
    assert _rank_exits(stderr) == [(0, 4), (1, 4), (2, 4), (3, 4)], stderr
    assert record["status"] == "failed"
    error = record["error"]
    assert error["kind"] == "scenario_error"
    assert error["rank"] == 0
    pattern = (
        r"setup's torch group start did not finish within 5 s on ranks 0, 1, 3 in "
        r"\w+ \(distributed_c10d\.py:\d+\) and rank 2 in init_process_group "
        r"\(<string>:\d+\), PRISM_RDZV_TIMEOUT_S"
    )
    assert re.fullmatch(pattern, error["message"]), error["message"]
    assert list(target.iterdir()) == []


@pytest.mark.parametrize(
    ("scenario", "sets", "plant", "pattern"),
    [
        pytest.param(
            "checkpoint.dcp_load",
            (),
            STALL_RANK2_FIRST_COLLECTIVE,
            r"setup's probe of the save's collectives did not finish within 5 s on "
            r"ranks 0, 1, 3 in \w+ \(distributed_c10d\.py:\d+\) and rank 2 in "
            r"_object_to_tensor \(<string>:\d+\), PRISM_RDZV_TIMEOUT_S",
            id="load",
        ),
        pytest.param(
            "checkpoint.dcp_load_full",
            ("save_ranks=3",),
            STALL_RANK2_FIRST_COLLECTIVE,
            r"setup's probe of the save's collectives did not finish within 5 s on "
            r"ranks 0, 1 in \w+ \(distributed_c10d\.py:\d+\) and rank 2 in "
            r"_object_to_tensor \(<string>:\d+\), PRISM_RDZV_TIMEOUT_S",
            id="full",
        ),
        pytest.param(
            "checkpoint.dcp_load_full",
            ("save_ranks=4",),
            STALL_RANK2_FIRST_COLLECTIVE,
            r"setup's probe of the save's collectives did not finish within 5 s on "
            r"ranks 0, 1, 3 in \w+ \(distributed_c10d\.py:\d+\) and rank 2 in "
            r"_object_to_tensor \(<string>:\d+\), PRISM_RDZV_TIMEOUT_S",
            id="full-all",
        ),
        pytest.param(
            "checkpoint.dcp_load",
            (),
            STALL_RANK2_FIRST_CALL.format(name="scatter_object_list"),
            r"setup's probe of the save's collectives did not finish within 5 s on "
            r".*\brank 2 in scatter_object_list \(<string>:\d+\).*, "
            r"PRISM_RDZV_TIMEOUT_S",
            id="scatter",
        ),
        pytest.param(
            "checkpoint.dcp_load",
            (),
            STALL_RANK2_FIRST_CALL.format(name="broadcast_object_list"),
            r"setup's probe of the save's collectives did not finish within 5 s on "
            r".*\brank 2 in broadcast_object_list \(<string>:\d+\).*, "
            r"PRISM_RDZV_TIMEOUT_S",
            id="broadcast",
        ),
    ],
)
def test_a_rank_stopped_in_the_probe_names_where_each_rank_waits_gloo_4ranks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    sets: tuple[str, ...],
    plant: str,
    pattern: str,
) -> None:
    """Rank 2 stalls before entering the first collective of the probe that
    precedes the first setup save: under dcp_load over every rank, under
    dcp_load_full over the saving group of three ranks, which leaves rank 3 out
    of the words, or over every rank when all four save, and under dcp_load
    before the probe's scatter or broadcast. It is the CPU form of a GPU that
    never runs a rank's part of a group's first collective. The record names the
    probe and where every rank in the group waits. Every rank exits 4 within the
    run limit."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "5")
    target = tmp_path / "target"
    target.mkdir()
    record, stderr = run_with_stderr(
        4,
        scenario,
        target,
        tmp_path / "out",
        "target_bytes=1MiB",
        *sets,
        entry=("-c", plant),
        status=4,
        timeout=60,
    )
    assert _rank_exits(stderr) == [(0, 4), (1, 4), (2, 4), (3, 4)], stderr
    assert record["status"] == "failed"
    error = record["error"]
    assert error["kind"] == "scenario_error"
    assert error["rank"] == 0
    assert re.fullmatch(pattern, error["message"]), error["message"]
    assert list(target.iterdir()) == []


@pytest.mark.parametrize(
    ("scenario", "sets"),
    [
        pytest.param("checkpoint.dcp_load", (), id="load"),
        pytest.param("checkpoint.dcp_load_full", ("save_ranks=3",), id="full"),
    ],
)
def test_a_setup_save_slower_than_the_bound_passes_gloo_4ranks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    sets: tuple[str, ...],
) -> None:
    """Rank 2's first setup save writes 8 s late with PRISM_RDZV_TIMEOUT_S at 5 s,
    and the save has no PRISM bound, so the run passes."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "5")
    target = tmp_path / "target"
    target.mkdir()
    record, stderr = run_with_stderr(
        4,
        scenario,
        target,
        tmp_path / "out",
        "target_bytes=1MiB",
        *sets,
        entry=("-c", SLOW_RANK2_WRITE),
        status=0,
        timeout=120,
    )
    assert _rank_exits(stderr) == [(0, 0), (1, 0), (2, 0), (3, 0)], stderr
    assert record["status"] == "ok"


@pytest.mark.parametrize(
    ("scenario", "sets", "plant", "rank", "pattern"),
    [
        pytest.param(
            "checkpoint.dcp_load_full",
            ("save_ranks=2",),
            STALL_AFTER_SAVE_GROUP_START,
            1,
            r"setup's save group start did not finish within 5 s on rank 1 in "
            r"new_group \(<string>:\d+\), PRISM_RDZV_TIMEOUT_S",
            id="save-group",
        ),
        pytest.param(
            "checkpoint.dcp_save",
            (),
            STALL_AFTER_MESH_START,
            2,
            r"setup's device mesh start did not finish within 5 s on rank 2 in "
            r"init_device_mesh \(<string>:\d+\), PRISM_RDZV_TIMEOUT_S",
            id="device-mesh",
        ),
    ],
)
def test_a_rank_stopped_in_a_setup_call_is_named_alone_gloo_4ranks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    sets: tuple[str, ...],
    plant: str,
    rank: int,
    pattern: str,
) -> None:
    """One rank stalls after starting the saving group or the device mesh.
    Every other rank finishes the call, so the record names the stalled rank
    alone and where it waits. Every rank exits 4 within the run limit."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "5")
    target = tmp_path / "target"
    target.mkdir()
    record, stderr = run_with_stderr(
        4,
        scenario,
        target,
        tmp_path / "out",
        "target_bytes=1MiB",
        *sets,
        entry=("-c", plant),
        status=4,
        timeout=60,
    )
    assert _rank_exits(stderr) == [(0, 4), (1, 4), (2, 4), (3, 4)], stderr
    assert record["status"] == "failed"
    error = record["error"]
    assert error["kind"] == "scenario_error"
    assert error["rank"] == rank
    assert re.fullmatch(pattern, error["message"]), error["message"]
    assert list(target.iterdir()) == []


@pytest.mark.parametrize(
    "scenario",
    ["checkpoint.dcp_save", "checkpoint.dcp_load", "checkpoint.dcp_load_full"],
)
def test_dcp_without_numpy_exits_3_on_both_ranks(scenario: str, tmp_path: Path) -> None:
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    script = (
        "import sys\n"
        "sys.modules['numpy'] = None\n"
        "from prism_bench.cli import main\n"
        "raise SystemExit(main(sys.argv[1:]))\n"
    )
    record, stderr = run_with_stderr(
        2,
        scenario,
        target,
        out,
        "target_bytes=1MiB",
        entry=("-c", script),
        status=3,
    )
    assert record["status"] == "skipped"
    assert record["error"] == {
        "kind": "missing_dependency",
        "message": (
            "requirement numpy is not met on rank 0: run pip install '.[torch]' from "
            "the repository root, or set install.python, or rank_python when set, to a "
            "Python that has numpy"
        ),
        "rank": 0,
        "capability": None,
    }
    assert "rank=0 exit=3 t=" in stderr
    assert "rank=1 exit=3 t=" in stderr


@pytest.mark.parametrize(
    ("writer", "files", "ops"),
    [
        pytest.param("rank0", ["rank0.pt", None], [1, 0], id="rank0"),
        pytest.param("all_ranks", ["rank0.pt", "rank1.pt"], [1, 1], id="all_ranks"),
    ],
)
def test_torch_save_writer_bytes_gloo_2ranks(
    writer: str, files: list[str | None], ops: list[int], tmp_path: Path
) -> None:
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    sets = ["keep=true", f"writer={writer}"]
    record = run(2, "checkpoint.torch_save", target, out, *sets)

    ckpt = target / "prism-checkpoint" / record["run_id"] / "ckpt-0"
    sizes = [0 if f is None else os.stat(ckpt / f).st_size for f in files]
    assert [p["kind"] for p in record["phases"]] == ["measured"]
    [phase] = record["phases"]
    assert [r["bytes"] for r in phase["per_rank"]] == sizes
    assert [r["ops"] for r in phase["per_rank"]] == ops
    assert phase["bytes"] == sum(sizes)
    assert phase["logical_bytes"] == TARGET_BYTES * sum(ops)
    # Every saved file holds the same bytes, so one file bounds the distinct data.
    assert record["data_pattern"] == f"seeded:0; distinct<={sizes[0]}"
    # A rank that saves nothing keeps an empty window, not its first torch import.
    idle = [r["duration_ns"] for r, n in zip(phase["per_rank"], ops) if n == 0]
    assert all(ns < 100_000_000 for ns in idle)


@pytest.mark.parametrize("nodes", [1, 2])
def test_torch_threads_split_the_node_gloo_2ranks(nodes: int, tmp_path: Path) -> None:
    """Each rank process sets both torch thread pools to its share of its node's
    CPUs, half of them when the 2 ranks share a node and all of them alone, and
    keeps the counts in its raw doc."""
    from prism_bench.dist.launch import quota_scope
    from prism_bench.scenarios.checkpoint import RankCpus, thread_shares

    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    record = run(
        2, "checkpoint.torch_save", target, out, "writer=all_ranks", nodes=nodes
    )
    cpus, quota = sorted(os.sched_getaffinity(0)), quota_scope()
    key, limit = (None, None) if quota is None else quota
    usable = len(cpus) if limit is None else min(len(cpus), limit)
    rank = RankCpus(0, cpus, key, limit)
    node_cpus, threads = thread_shares(
        [rank, rank._replace(node=1 if nodes == 2 else 0)]
    )[0]
    raw = out / f"{record['run_id']}-checkpoint"
    docs = [json.loads((raw / f"r{r}-save.json").read_text()) for r in range(2)]
    assert docs == 2 * [
        {
            "node_cpus": node_cpus,
            "usable_cpus": usable,
            "quota_cpus": limit,
            "intra_op_threads": threads,
            "interop_threads": threads,
        }
    ]


@pytest.mark.parametrize(
    ("nodes", "writer", "files"),
    [
        pytest.param(1, "rank0", ["rank0.pt", None], id="rank0-1node"),
        pytest.param(2, "rank0", ["rank0.pt", "rank0.pt"], id="rank0-2nodes"),
        pytest.param(1, "all_ranks", ["rank0.pt", "rank1.pt"], id="all_ranks-1node"),
    ],
)
def test_torch_load_counts_shared_file_once_per_node_gloo_2ranks(
    nodes: int, writer: str, files: list[str | None], tmp_path: Path
) -> None:
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    sets = ["keep=true", f"writer={writer}", "events=2"]
    record = run(2, "checkpoint.torch_load", target, out, *sets, nodes=nodes)

    run_dir = target / "prism-checkpoint" / record["run_id"]
    sizes = [
        0 if f is None else sum(os.stat(run_dir / c / f).st_size for c in EVENTS)
        for f in files
    ]
    [phase] = record["phases"]
    assert phase["cache"]["policy"] == "cold"
    assert [r["bytes"] for r in phase["per_rank"]] == sizes
    assert [r["ops"] for r in phase["per_rank"]] == [2, 2]
    assert phase["logical_bytes"] == 4 * TARGET_BYTES
    one = os.stat(run_dir / "ckpt-0" / "rank0.pt").st_size
    assert record["data_pattern"] == f"seeded:0; distinct<={one}"


def _whole(scenario: str) -> list[str]:
    """Return the `--set` that sizes `checkpoint.dcp_load_full` to the whole state
    dict of a 2-rank save, whose `target_bytes` is each rank's shard."""
    return [f"target_bytes={2 * TARGET_BYTES}"] if scenario == "dcp_load_full" else []


@pytest.fixture(scope="module")
def dcp_2ranks(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Any]:
    """A 2-rank `checkpoint.dcp_save` with `keep=true`: its `ckpt-0` and record."""
    root = tmp_path_factory.mktemp("dcp")
    target = root / "target"
    target.mkdir()
    record = run(2, "checkpoint.dcp_save", target, root / "out", "keep=true")
    return target / "prism-checkpoint" / record["run_id"] / "ckpt-0", record


@pytest.mark.parametrize("scenario", ["dcp_load", "dcp_load_full"])
def test_a_kept_checkpoint_takes_no_probe_gloo_2ranks(
    dcp_2ranks: tuple[Path, Any], tmp_path: Path, scenario: str
) -> None:
    """With a kept checkpoint_dir, setup saves nothing, so it makes no torch
    collective before the timed load and takes no probe."""
    ckpt, _ = dcp_2ranks
    record = run(
        2,
        f"checkpoint.{scenario}",
        tmp_path,
        tmp_path / "out",
        f"checkpoint_dir={ckpt}",
        *_whole(scenario),
        entry=("-c", NO_GATHER_BEFORE_LOAD),
    )
    assert record["status"] == "ok"


def test_dcp_save_bytes_gloo_2ranks(
    dcp_2ranks: tuple[Path, Any], tmp_path: Path
) -> None:
    from prism_bench.scenarios.synthetic_model import build

    ckpt, saved = dcp_2ranks
    [phase] = saved["phases"]
    assert phase["bytes"] == sum(p.stat().st_size for p in ckpt.iterdir())
    # Both ranks' shards of one checkpoint, and each event's own `.metadata`.
    shards = sum(p.stat().st_size for p in ckpt.glob("__*_0.distcp"))
    metadata = sum(p.stat().st_size for p in ckpt.parent.glob("ckpt-*/.metadata"))
    assert len(list(ckpt.glob("__*_0.distcp"))) == 2
    assert saved["data_pattern"] == f"seeded:0; distinct<={shards + metadata}"
    # A cold DCP import (about 35 ms) inside the phase would put the first op past
    # 5 ms on every rank.
    assert phase["first_op_offset_max_ns"] < 5_000_000
    model = build(2 * TARGET_BYTES, torch.float32, "lognormal", 0, "cpu")
    assert phase["logical_bytes"] == sum(t.nbytes for t in model.values())


@pytest.mark.parametrize("sets", [[], ["writers=1"]], ids=["all", "one"])
def test_dcp_save_bytes_exclude_a_stray_shard_gloo_2ranks(
    sets: list[str], tmp_path: Path
) -> None:
    record = run(
        2,
        "checkpoint.dcp_save",
        tmp_path,
        tmp_path / "out",
        "events=2",
        "keep=true",
        "target_bytes=1MiB",
        *sets,
        entry=("-c", ADD_STRAY_SHARD),
    )
    files: list[Path] = []
    for event in EVENTS:
        ckpt = tmp_path / "prism-checkpoint" / record["run_id"] / event
        assert os.stat(ckpt / "__0_9.distcp").st_size == 4096
        files.extend(p for p in ckpt.glob("*.distcp") if p.name != "__0_9.distcp")
        files.append(ckpt / ".metadata")
    [phase] = record["phases"]
    rank0 = [p for p in files if p.name == ".metadata" or p.name.startswith("__0_")]
    assert phase["bytes"] == sum(os.stat(p).st_size for p in files)
    assert phase["per_rank"][0]["bytes"] == sum(os.stat(p).st_size for p in rank0)


@pytest.mark.parametrize("scenario", ["dcp_save", "dcp_load"])
def test_dcp_shard_per_rank_is_target_bytes_gloo_2ranks(
    tmp_path: Path, scenario: str
) -> None:
    record = run(2, f"checkpoint.{scenario}", tmp_path, tmp_path / "out")
    [phase] = record["phases"]
    # Each rank moves its own target_bytes shard, so the bytes grow with the ranks
    # and a run at any scale times shards of the size it names.
    assert phase["logical_bytes"] == 2 * TARGET_BYTES
    for rank in phase["per_rank"]:
        assert TARGET_BYTES <= rank["bytes"] < TARGET_BYTES * 1.01


@pytest.mark.parametrize(
    ("scenario", "nodes", "files", "models"),
    [
        pytest.param("dcp_load_full", 1, ["*", None], 2, id="full-1node"),
        pytest.param("dcp_load_full", 2, ["*", "*"], 2, id="full-2nodes"),
        pytest.param("dcp_load", 1, ["__0_*", "__1_*"], 1, id="sharded-1node"),
    ],
)
def test_dcp_load_counts_shared_shards_once_per_node_gloo_2ranks(
    dcp_2ranks: tuple[Path, Any],
    scenario: str,
    nodes: int,
    files: list[str | None],
    models: int,
    tmp_path: Path,
) -> None:
    ckpt, saved = dcp_2ranks
    sizes = [
        0 if f is None else sum(p.stat().st_size for p in ckpt.glob(f"{f}.distcp"))
        for f in files
    ]
    sets = [f"checkpoint_dir={ckpt}", *_whole(scenario)]
    record = run(
        2, f"checkpoint.{scenario}", tmp_path, tmp_path / "out", *sets, nodes=nodes
    )
    [phase] = record["phases"]
    assert [r["bytes"] for r in phase["per_rank"]] == sizes
    assert [r["ops"] for r in phase["per_rank"]] == [1, 1]
    assert phase["logical_bytes"] == models * saved["phases"][0]["logical_bytes"]
    shards = sum(p.stat().st_size for p in ckpt.glob("__*_0.distcp"))
    assert record["data_pattern"] == f"seeded:0; distinct<={shards}"


@pytest.mark.parametrize("scenario", ["dcp_load", "dcp_load_full"])
def test_dcp_last_load_that_writes_nothing_fails_verify_gloo_2ranks(
    dcp_2ranks: tuple[Path, Any], tmp_path: Path, scenario: str
) -> None:
    ckpt, _ = dcp_2ranks
    sets = [f"checkpoint_dir={ckpt}", "cache=as-is", "events=4", *_whole(scenario)]
    loaded = run(2, f"checkpoint.{scenario}", tmp_path, tmp_path / "out", *sets)
    assert loaded["status"] == "ok"
    assert [r["ops"] for r in loaded["phases"][0]["per_rank"]] == [4, 4]

    record = run(
        2,
        f"checkpoint.{scenario}",
        tmp_path,
        tmp_path / "out-skip",
        *sets,
        entry=("-c", SKIP_LOAD4),
        status=4,
    )
    assert (record["status"], record["error"]) == (
        "failed",
        {
            "kind": "verify_mismatch",
            "message": f"load 4 of {ckpt} differs from the seeded state dict "
            "at tensor layer0000.weight (blake2b)",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize("scenario", ["dcp_load", "dcp_load_full"])
def test_dcp_load_digest_error_keeps_loading_gloo_2ranks(
    dcp_2ranks: tuple[Path, Any], tmp_path: Path, scenario: str
) -> None:
    """A digest error judging load 1 on rank 1 fails both ranks after all 3 ops."""
    ckpt, _ = dcp_2ranks
    sets = [f"checkpoint_dir={ckpt}", "cache=as-is", "events=3", *_whole(scenario)]
    record, stderr = run_with_stderr(
        2,
        f"checkpoint.{scenario}",
        tmp_path,
        tmp_path / "out",
        *sets,
        entry=("-c", FAIL_RANK1_LOAD_DIGEST),
        status=4,
    )
    assert _rank_exits(stderr) == [(0, 4), (1, 4)], stderr
    assert [r["ops"] for r in record["phases"][0]["per_rank"]] == [3, 3]
    error = record["error"]
    assert (error["kind"], error["rank"]) == ("scenario_error", 1)
    assert error["message"].startswith(
        f"cannot judge load 1 of {ckpt}: MemoryError: planted"
    )


@pytest.mark.parametrize("scenario", ["dcp_load", "dcp_load_full"])
def test_dcp_load_error_stops_both_before_next_load_gloo_2ranks(
    dcp_2ranks: tuple[Path, Any], tmp_path: Path, scenario: str
) -> None:
    """An EIO on rank 1 after load 2 stops both ranks before load 3's collectives."""
    ckpt, _ = dcp_2ranks
    sets = [f"checkpoint_dir={ckpt}", "cache=as-is", "events=3", *_whole(scenario)]
    record, stderr = run_with_stderr(
        2,
        f"checkpoint.{scenario}",
        tmp_path,
        tmp_path / "out",
        *sets,
        entry=("-c", FAIL_RANK1_LOAD2),
        status=4,
        timeout=60,
    )
    assert _rank_exits(stderr) == [(0, 4), (1, 4)], stderr
    assert record["error"] == {
        "kind": "scenario_error",
        "message": "[Errno 5] planted",
        "rank": 1,
        "capability": None,
    }


def test_dcp_load_refuses_other_world_size(
    dcp_2ranks: tuple[Path, Any], tmp_path: Path
) -> None:
    ckpt, _ = dcp_2ranks
    argv = [sys.executable, "-m", "prism_bench", "run", "checkpoint.dcp_load"]
    argv += ["--target", str(tmp_path), "--out", str(tmp_path / "out"), "--json"]
    for s in [*SETS, f"checkpoint_dir={ckpt}"]:
        argv += ["--set", s]
    proc = subprocess.run(argv, check=False, capture_output=True, text=True)
    error = json.loads(proc.stdout)["error"]
    assert (proc.returncode, error["kind"]) == (2, "validation")
    assert error["message"] == (
        f"{ckpt} holds the shards of 2 ranks, not 1; "
        "checkpoint.dcp_load_full loads it on any number of ranks"
    )


def test_dcp_load_kept_checkpoint_from_two_writers_gloo(tmp_path: Path) -> None:
    out = tmp_path / "out"
    saved = run(
        4,
        "checkpoint.dcp_save",
        tmp_path,
        out,
        "writers=2",
        "keep=true",
        "target_bytes=16MiB",
    )
    ckpt = tmp_path / "prism-checkpoint" / saved["run_id"] / "ckpt-0"
    source = f"checkpoint_dir={ckpt}"

    sharded = run(2, "checkpoint.dcp_load", tmp_path, out, source, "target_bytes=32MiB")
    assert sharded["status"] == "ok"
    [phase] = sharded["phases"]
    assert [r["bytes"] for r in phase["per_rank"]] == [
        os.stat(ckpt / "__0_0.distcp").st_size,
        os.stat(ckpt / "__1_0.distcp").st_size,
    ]

    full = run(
        2, "checkpoint.dcp_load_full", tmp_path, out, source, "target_bytes=64MiB"
    )
    assert full["status"] == "ok"

    refused = run(
        4, "checkpoint.dcp_load", tmp_path, out, source, "target_bytes=16MiB", status=2
    )
    assert refused["error"]["kind"] == "validation"
    assert refused["error"]["message"] == (
        f"{ckpt} holds the shards of 2 ranks, not 4; "
        "checkpoint.dcp_load_full loads it on any number of ranks"
    )


def test_dcp_save_verify_mismatch_on_one_rank_gloo_2ranks(tmp_path: Path) -> None:
    record = run(
        2,
        "checkpoint.dcp_save",
        tmp_path,
        tmp_path / "out",
        "events=2",
        entry=("-c", FLIP_RANK1_SHARD),
        status=4,
    )
    error = record["error"]
    assert (record["status"], error["kind"], error["rank"]) == (
        "failed",
        "verify_mismatch",
        1,
    )


@pytest.mark.parametrize(
    ("sets", "expected"),
    [
        pytest.param([], ["0: 1 1 1", "1: 1 1 1", "2: 1 1 1", "3: 1 1 1"], id="all"),
        pytest.param(
            ["writers=4"], ["0: 1 1 1", "1: 1 1 1", "2: 1 1 1", "3: 1 1 1"], id="four"
        ),
        pytest.param(
            ["writers=2"], ["0: 1 1 1", "1: 1 1 1", "2: 0 0 0", "3: 0 0 0"], id="two"
        ),
        pytest.param(
            ["writers=1"], ["0: 1 1 1", "1: 0 0 0", "2: 0 0 0", "3: 0 0 0"], id="one"
        ),
        pytest.param(
            ["writers=per_node"],
            ["0: 1 1 1", "1: 0 0 0", "2: 1 1 1", "3: 0 0 0"],
            id="per_node",
        ),
    ],
)
def test_dcp_save_probes_each_writer_before_the_phase_gloo_4ranks_2nodes(
    sets: list[str], expected: list[str], tmp_path: Path
) -> None:
    _, stderr = run_with_stderr(
        4,
        "checkpoint.dcp_save",
        tmp_path,
        tmp_path / "out",
        "target_bytes=1MiB",
        *sets,
        nodes=2,
        entry=("-c", COUNT_COLLECTIVES_BEFORE_SAVE),
    )
    counts = re.findall(r"^collectives before save (.*)$", stderr, re.MULTILINE)
    assert sorted(counts) == expected


@pytest.mark.parametrize(
    ("sets", "writers"),
    [
        pytest.param(["writers=per_node"], [0, 2], id="per_node"),
        pytest.param(["writers=1"], [0], id="one"),
        pytest.param(["writers=2"], [0, 1], id="packed"),
        pytest.param(["writers=2", "writer_placement=spread"], [0, 2], id="spread"),
    ],
)
def test_dcp_save_writers_gloo_4ranks_2nodes(
    sets: list[str], writers: list[int], tmp_path: Path
) -> None:
    """Under `writers`, only the writer ranks write, each its position's shard
    file of the state dict of every rank's `target_bytes`, the other ranks count 0
    bytes but run every op, and verify passes."""
    record = run(
        4,
        "checkpoint.dcp_save",
        tmp_path,
        tmp_path / "out",
        "keep=true",
        *sets,
        nodes=2,
    )
    assert record["status"] == "ok"
    ckpt = tmp_path / "prism-checkpoint" / record["run_id"] / "ckpt-0"
    shards = sorted(p.name for p in ckpt.glob("*.distcp"))
    assert shards == [f"__{i}_0.distcp" for i in range(len(writers))]
    [phase] = record["phases"]
    per_rank = phase["per_rank"]
    assert [r["ops"] for r in per_rank] == [1] * 4
    rank_bytes = [0] * 4
    for i, rank in enumerate(writers):
        rank_bytes[rank] = os.stat(ckpt / f"__{i}_0.distcp").st_size
    rank_bytes[writers[0]] += os.stat(ckpt / ".metadata").st_size
    assert [r["bytes"] for r in per_rank] == rank_bytes
    node_bytes = [
        sum(r["bytes"] for r in per_rank if r["node"] == node) for node in (0, 1)
    ]
    assert node_bytes == [rank_bytes[0] + rank_bytes[1], rank_bytes[2] + rank_bytes[3]]
    files = [*shards, ".metadata"]
    assert phase["bytes"] == sum(os.stat(ckpt / f).st_size for f in files)
    assert phase["logical_bytes"] == 4 * TARGET_BYTES
    raw = tmp_path / "out" / f"{record['run_id']}-checkpoint"
    docs = [json.loads((raw / f"r{r}-save.json").read_text()) for r in range(4)]
    assert [(d["writers"], d["writer_index"]) for d in docs] == [
        (len(writers), writers.index(r) if r in writers else None) for r in range(4)
    ]


def test_dcp_save_verify_names_the_writer_of_a_flipped_shard_gloo(
    tmp_path: Path,
) -> None:
    """DCP names a writer's shard files by its position among the writers, so the
    shard file `__1_0.distcp` of the second writer, rank 2, reads back wrong on
    rank 2, and the record names rank 2. `FLIP_RANK1_SHARD` flips a byte of that
    file, and teardown removes `prism-checkpoint`."""
    record = run(
        4,
        "checkpoint.dcp_save",
        tmp_path,
        tmp_path / "out",
        "writers=2",
        "writer_placement=spread",
        entry=("-c", FLIP_RANK1_SHARD),
        status=4,
        nodes=2,
    )
    error = record["error"]
    assert (record["status"], error["kind"], error["rank"]) == (
        "failed",
        "verify_mismatch",
        2,
    )
    assert not (tmp_path / "prism-checkpoint").exists()


def test_dcp_save_verify_judges_its_own_shard_when_a_peer_dies_gloo_2ranks(
    tmp_path: Path,
) -> None:
    """Rank 0's shard of ckpt-0 reads back wrong and rank 1 dies before verify, so
    rank 0 judges its shard alone and the record keeps the mismatch, not the lost
    rank."""
    record = run(
        2,
        "checkpoint.dcp_save",
        tmp_path,
        tmp_path / "out",
        entry=("-c", FLIP_RANK0_SHARD_KILL_RANK1),
        status=4,
    )
    ckpt = tmp_path / "prism-checkpoint" / record["run_id"] / "ckpt-0"
    message = (
        f"{ckpt} differs from the seeded state dict at tensor layer0030.weight "
        "(blake2b); rank 1 also failed, rank_lost: lost rank 1"
    )
    error = record["error"]
    assert (error["kind"], error["rank"], error["message"]) == (
        "verify_mismatch",
        0,
        message,
    )


def test_dcp_save_lost_metadata_fails_verify_on_both_gloo_2ranks(
    tmp_path: Path,
) -> None:
    """A `.metadata` lost after the save leaves each rank's verify load of that
    checkpoint unread, a storage fault named by the lowest rank, whatever torch
    makes of the error, and the record keeps no distinct-data bound."""
    record = run(
        2,
        "checkpoint.dcp_save",
        tmp_path,
        tmp_path / "out",
        "events=2",
        entry=("-c", DROP_METADATA),
        status=4,
    )
    error = record["error"]
    assert (record["status"], error["kind"], record["data_pattern"]) == (
        "failed",
        "scenario_error",
        "seeded:0",
    )
    ckpt = tmp_path / "prism-checkpoint" / record["run_id"] / "ckpt-0"
    message = (
        f"verify faults: open ENOENT 1, first verify: open of {ckpt}/.metadata "
        "raised ENOENT; 1 of 2 checkpoints checked"
    )
    assert (error["rank"], error["message"]) == (0, message)


def test_dcp_save_count_failure_on_one_rank_stops_both_gloo_2ranks(
    tmp_path: Path,
) -> None:
    record = run(
        2,
        "checkpoint.dcp_save",
        tmp_path,
        tmp_path / "out",
        "events=2",
        entry=("-c", FAIL_RANK1_COUNT),
        status=4,
    )
    assert (record["status"], record["error"]) == (
        "failed",
        {
            "kind": "scenario_error",
            "message": "[Errno 5] injected post-save stat failure",
            "rank": 1,
            "capability": None,
        },
    )


@pytest.mark.parametrize("sets", [[], ["writers=1"]], ids=["all", "one"])
def test_dcp_save_counts_bytes_without_scanning_the_checkpoint_gloo_2ranks(
    sets: list[str], tmp_path: Path
) -> None:
    (tmp_path / "target").mkdir()
    record = run(
        2,
        "checkpoint.dcp_save",
        tmp_path / "target",
        tmp_path / "out",
        "events=2",
        *sets,
        entry=("-c", FAIL_SCAN),
    )
    [phase] = record["phases"]
    assert (record["status"], record["teardown"]) == ("ok", "done")
    assert [rank["ops"] for rank in phase["per_rank"]] == [2, 2]
    assert os.listdir(tmp_path / "target") == []


def test_dcp_load_kept_metadata_failure_on_one_rank_fails_both_gloo_2ranks(
    dcp_2ranks: tuple[Path, Any], tmp_path: Path
) -> None:
    ckpt, _ = dcp_2ranks
    record = run(
        2,
        "checkpoint.dcp_load",
        tmp_path,
        tmp_path / "out",
        f"checkpoint_dir={ckpt}",
        entry=("-c", FAIL_RANK1_METADATA),
        status=4,
    )
    assert (record["status"], record["error"]) == (
        "failed",
        {
            "kind": "io_error",
            "message": f"cannot read {ckpt}/.metadata: [Errno 5] injected read failure",
            "rank": 1,
            "capability": None,
        },
    )


@pytest.mark.parametrize("scenario", ["dcp_load", "dcp_load_full"])
def test_dcp_setup_read_back_failure_on_one_rank_stops_both_gloo_2ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """Rank 1's read back of its shard of ckpt-0 fails in setup, and both ranks
    stop with rank 1's `io_error` before either saves ckpt-1, since each event's
    save and read back is one step of every rank."""
    saves = tmp_path / "saves"
    monkeypatch.setenv("SAVES", str(saves))
    (tmp_path / "target").mkdir()
    record = run(
        2,
        f"checkpoint.{scenario}",
        tmp_path / "target",
        tmp_path / "out",
        "events=2",
        entry=("-c", FAIL_RANK1_READ_BACK),
        status=4,
    )
    ckpt = tmp_path / "target" / "prism-checkpoint" / record["run_id"] / "ckpt-0"
    assert (record["status"], record["error"], record["teardown"]) == (
        "failed",
        {
            "kind": "io_error",
            "message": f"read of {ckpt}/__1_0.distcp raised EIO",
            "rank": 1,
            "capability": None,
        },
        "done",
    )
    assert sorted(saves.read_text().splitlines()) == ["0 ckpt-0", "1 ckpt-0"]
    assert os.listdir(tmp_path / "target") == []


@pytest.mark.parametrize("scenario", ["dcp_save", "dcp_load"])
def test_dcp_setup_mkdir_failure_on_one_rank_fails_both_gloo_2ranks(
    tmp_path: Path, scenario: str
) -> None:
    (tmp_path / "target").mkdir()
    record = run(
        2,
        f"checkpoint.{scenario}",
        tmp_path / "target",
        tmp_path / "out",
        entry=("-c", FAIL_RANK1_MKDIR),
        status=4,
    )
    ckpt = tmp_path / "target" / "prism-checkpoint" / record["run_id"] / "ckpt-0"
    assert (record["status"], record["error"]) == (
        "failed",
        {
            "kind": "io_error",
            "message": f"cannot create {ckpt}: [Errno 5] injected mkdir failure",
            "rank": 1,
            "capability": None,
        },
    )
    assert os.listdir(tmp_path / "target") == []


@pytest.mark.parametrize(("hide", "rank"), [("1", 1), ("0 1", 0)])
def test_dcp_load_shard_count_rejected_on_any_rank_fails_both_gloo_2ranks(
    dcp_2ranks: tuple[Path, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hide: str,
    rank: int,
) -> None:
    ckpt, _ = dcp_2ranks
    monkeypatch.setenv("HIDE_RANKS", hide)
    record = run(
        2,
        "checkpoint.dcp_load",
        tmp_path,
        tmp_path / "out",
        f"checkpoint_dir={ckpt}",
        entry=("-c", HIDE_RANK1_SHARDS),
        status=2,
    )
    assert (record["status"], record["error"]) == (
        "failed",
        {
            "kind": "validation",
            "message": f"{ckpt} holds the shards of 1 ranks, not 2; "
            "checkpoint.dcp_load_full loads it on any number of ranks",
            "rank": rank,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("scenario", "entry", "message"),
    [
        pytest.param(
            "dcp_save", FAIL_RANK1_BUILD, "injected allocation failure", id="save-build"
        ),
        pytest.param(
            "dcp_load", FAIL_RANK1_BUILD, "injected allocation failure", id="load-build"
        ),
        pytest.param(
            "dcp_load_full",
            FAIL_RANK1_WHOLE_BUILD,
            "injected allocation failure",
            id="load-full-whole-build",
        ),
        pytest.param(
            "dcp_save",
            FAIL_RANK1_VERIFY_ALLOC,
            "cannot decode {run}/ckpt-0: RuntimeError: injected allocation failure",
            id="save-verify-alloc",
        ),
        pytest.param(
            "dcp_save",
            FAIL_RANK1_VERIFY_DIGEST,
            "cannot judge {run}/ckpt-0: MemoryError: injected allocation failure",
            id="save-verify-digest",
        ),
        pytest.param(
            "dcp_save",
            FAIL_RANK1_WRITE,
            "DCP failed on rank 1: OSError: [Errno 28] No space left on device",
            id="save-write",
        ),
    ],
)
def test_dcp_failure_on_rank1_names_rank1_gloo_2ranks(
    tmp_path: Path, scenario: str, entry: str, message: str
) -> None:
    (tmp_path / "target").mkdir()
    record = run(
        2,
        f"checkpoint.{scenario}",
        tmp_path / "target",
        tmp_path / "out",
        "events=2",
        entry=("-c", entry),
        status=4,
    )
    error = record["error"]
    head, _, ckpt = error["message"].partition(" (checkpoint ")
    run_dir = tmp_path / "target" / "prism-checkpoint" / record["run_id"]
    words = message.format(run=run_dir)
    assert (record["status"], {**error, "message": head}, record["teardown"]) == (
        "failed",
        {"kind": "scenario_error", "message": words, "rank": 1, "capability": None},
        "done",
    )
    assert ckpt == "" or ckpt.startswith(str(tmp_path / "target"))
    assert os.listdir(tmp_path / "target") == []


@pytest.mark.parametrize(
    "sets",
    [
        pytest.param(["writers=per_node"], id="per_node"),
        pytest.param(["writers=2", "writer_placement=spread"], id="spread"),
    ],
)
def test_dcp_save_writer_failure_names_job_rank_gloo_4ranks_2nodes(
    tmp_path: Path, sets: list[str]
) -> None:
    (tmp_path / "target").mkdir()
    record = run(
        4,
        "checkpoint.dcp_save",
        tmp_path / "target",
        tmp_path / "out",
        "events=2",
        *sets,
        entry=("-c", FAIL_RANK2_WRITE),
        status=4,
        nodes=2,
    )
    error = record["error"]
    head = error["message"].partition(" (checkpoint ")[0]
    assert (record["status"], {**error, "message": head}, record["teardown"]) == (
        "failed",
        {
            "kind": "scenario_error",
            "message": "DCP failed on rank 2: OSError: [Errno 28] No space left on "
            "device",
            "rank": 2,
            "capability": None,
        },
        "done",
    )
    assert os.listdir(tmp_path / "target") == []


def test_dcp_release_waits_for_a_gloo_worker_that_needs_the_gil_gloo_2ranks(
    tmp_path: Path,
) -> None:
    record = run(
        2,
        "checkpoint.dcp_save",
        tmp_path,
        tmp_path / "out",
        entry=("-c", GLOO_CALLBACK_AT_RELEASE),
    )
    assert (record["status"], record["teardown"]) == ("ok", "done")


@pytest.mark.parametrize(
    ("ranks", "nodes", "sets", "savers"),
    [
        pytest.param(2, 2, [], 1, id="one-rank-per-node"),
        pytest.param(2, 1, [], 2, id="two-ranks-one-node"),
        pytest.param(3, 1, ["save_ranks=2"], 2, id="save_ranks"),
    ],
)
def test_dcp_load_full_saves_with_one_nodes_ranks_gloo(
    ranks: int, nodes: int, sets: list[str], savers: int, tmp_path: Path
) -> None:
    """The checkpoint that setup saves has one shard file per rank of one node, or
    per `save_ranks`, whatever the node count, so adding nodes adds clients that
    load the same layout rather than more and smaller chunks. Every rank loads it
    whole and verify passes."""
    record = run(
        ranks,
        "checkpoint.dcp_load_full",
        tmp_path,
        tmp_path / "out",
        "keep=true",
        *sets,
        nodes=nodes,
    )
    ckpt = tmp_path / "prism-checkpoint" / record["run_id"] / "ckpt-0"
    shards = sorted(p.name for p in ckpt.glob("*.distcp"))
    assert shards == [f"__{r}_0.distcp" for r in range(savers)]
    [phase] = record["phases"]
    assert record["status"] == "ok"
    assert [r["ops"] for r in phase["per_rank"]] == [1] * ranks
    size = sum(os.stat(ckpt / s).st_size for s in shards)
    assert phase["bytes"] == nodes * size


def test_dcp_load_full_save_failure_on_a_saver_stops_every_rank_gloo(
    tmp_path: Path,
) -> None:
    """A save that fails on saver rank 1 fails the run naming rank 1, and rank 2,
    which saves nothing, stops in the same setup instead of waiting for it."""
    (tmp_path / "target").mkdir()
    record = run(
        3,
        "checkpoint.dcp_load_full",
        tmp_path / "target",
        tmp_path / "out",
        "save_ranks=2",
        entry=("-c", FAIL_RANK1_WRITE),
        status=4,
    )
    error = record["error"]
    head = error["message"].partition(" (checkpoint ")[0]
    assert (record["status"], {**error, "message": head}, record["teardown"]) == (
        "failed",
        {
            "kind": "scenario_error",
            "message": "DCP failed on rank 1: OSError: [Errno 28] No space left on "
            "device",
            "rank": 1,
            "capability": None,
        },
        "done",
    )
    assert os.listdir(tmp_path / "target") == []
