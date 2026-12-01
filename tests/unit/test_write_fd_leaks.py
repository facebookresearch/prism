# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A write or a read that fails closes its fd before its error leaves the op, so no fd
stays open after the failed run. The kernel fails each write past a cut RLIMIT_FSIZE
with EFBIG (setrlimit(2)), a planted `read_full` fails each read with EIO, and each
test then lists this process's fds under the target."""

import errno
import functools
import importlib.util
import io
import os
import re
import resource
import shutil
import signal
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest
from support.planted import run_ranks

from prism_bench.errors import PrismError
from prism_bench.scenarios import (
    agent,
    checkpoint,
    coord,
    data,
    metadata,
    swarm_board,
    swarm_checkout,
    swarm_publish,
    swarm_state,
    workflow,
)
from prism_bench.storage.posix import (
    DirectIOUnsupported,
    IoError,
    buffered_writer,
    closing_on_error,
    probe_direct,
)

TREE = {"num_files": 4, "total_bytes": 4096, "size_distribution": "fixed"}
# Tree files of 256 bytes, so a 256-byte limit first fails the larger receipt.
PUBLISH = {
    "placement": "same_node",
    "num_files": 4,
    "total_bytes": 1024,
    "size_distribution": "fixed",
    "timeout_s": 0.2,
    "duration_s": None,
}
NO_TORCH = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="no torch"
)
NO_GIT = pytest.mark.skipif(shutil.which("git") is None, reason="no git")
BOARD = {"placement": "same_node", "flushes": 2, "posts_per_flush": 1, "post_size": 64}
AGENT = {
    **TREE,
    "iterations": 2,
    "search_files": 1,
    "edit_files": 0,
    "peer_reads": 0,
    "note_size": 64,
    "durability": "none",
}


@pytest.fixture(autouse=True)
def _ignore_sigxfsz() -> Iterator[None]:
    # A write past RLIMIT_FSIZE also sends SIGXFSZ, whose default action ends the
    # process; ignored, the write fails with EFBIG instead (setrlimit(2)).
    old = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    yield
    signal.signal(signal.SIGXFSZ, old)


def _limit_writes(
    monkeypatch: pytest.MonkeyPatch, owner: object, attr: str, limit: int
) -> None:
    """Cut RLIMIT_FSIZE to `limit` bytes while any rank thread runs `owner.attr`."""
    real: Callable[..., Any] = getattr(owner, attr)
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    # The limit is per process, so the first rank in sets it and the last rank out
    # restores it; a rank that leaves early must not lift it for one still writing.
    lock = threading.Lock()
    active = 0
    # The limit also cuts a write that another rank makes meanwhile to a regular
    # file, such as its progress line, record path, or traceback to pytest's
    # capture files, so stdout and stderr both go to memory.
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", io.StringIO())

    def enter() -> None:
        nonlocal active
        with lock:
            if active == 0:
                resource.setrlimit(resource.RLIMIT_FSIZE, (limit, hard))
            active += 1

    def leave() -> None:
        nonlocal active
        with lock:
            active -= 1
            if active == 0:
                resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))

    @functools.wraps(real)
    def limited(*args: Any, **kwargs: Any) -> Any:
        enter()
        try:
            return real(*args, **kwargs)
        finally:
            leave()

    monkeypatch.setattr(owner, attr, limited)


def _open_under(root: Path) -> list[str]:
    left = []
    for fd in os.listdir("/proc/self/fd"):
        with suppress(FileNotFoundError):
            if (link := os.readlink(f"/proc/self/fd/{fd}")).startswith(str(root)):
                left.append(link)
    return left


@pytest.mark.parametrize(
    ("scenario", "world", "params", "owner", "attr", "limit", "error"),
    [
        pytest.param(
            "data.write",
            1,
            {"files_per_rank": 2, "file_size": [8192], "durability": "none"},
            data.DataWrite,
            "run_phase",
            16,
            ("io_error", "write gave EFBIG after 16 of 8192 bytes"),
            id="data.write",
        ),
        pytest.param(
            "metadata.create",
            1,
            {"files_per_rank": 2, "file_size": 4096, "durability": "none"},
            metadata.CreateScenario,
            "run_phase",
            16,
            ("io_error", "write gave EFBIG after 16 of 4096 bytes"),
            id="metadata.create",
        ),
        pytest.param(
            "metadata.create",
            1,
            {"files_per_rank": 2, "file_size": 4096, "api": "fsspec"},
            metadata.CreateScenario,
            "run_phase",
            16,
            ("scenario_error", r"\[Errno 27\] File too large"),
            id="metadata.create-fsspec",
        ),
        pytest.param(
            "workflow.tar",
            1,
            {**TREE, "events": 2, "durability": "none"},
            workflow.TarScenario,
            "run_phase",
            16,
            ("io_error", "write gave EFBIG after 16 of 512 bytes"),
            id="workflow.tar",
        ),
        pytest.param(
            "workflow.tar",
            1,
            {**TREE, "events": 2, "compression": "gz"},
            workflow.TarScenario,
            "run_phase",
            16,
            ("scenario_error", r"\[Errno 27\] File too large"),
            id="workflow.tar-gz",
        ),
        pytest.param(
            "workflow.tar",
            1,
            TREE,
            workflow.TarScenario,
            "setup",
            16,
            ("io_error", "write gave EFBIG after 16 of 1024 bytes"),
            id="workflow.build_tree",
        ),
        pytest.param(
            "workflow.untar",
            1,
            {**TREE, "events": 2, "durability": "none"},
            workflow.UntarScenario,
            "run_phase",
            16,
            ("io_error", "write gave EFBIG after 16 of 1024 bytes"),
            id="workflow.untar",
        ),
        pytest.param(
            "workflow.copy_tree",
            1,
            {**TREE, "events": 2, "durability": "none"},
            workflow.CopyTreeScenario,
            "run_phase",
            16,
            ("io_error", "write gave EFBIG after 16 of 1024 bytes"),
            id="workflow.copy_tree",
        ),
        pytest.param(
            "checkpoint.torch_save",
            1,
            {"device": "cpu", "target_bytes": 4096, "durability": "none"},
            checkpoint.TorchSaveScenario,
            "run_phase",
            16,
            # torch's own error of the failed write leads, and the flush that
            # fails behind it joins it as a storage fault of the file.
            ("io_error", r".+; write of \S+/ckpt-0/rank0\.pt raised EFBIG"),
            id="checkpoint.torch_save",
            marks=NO_TORCH,
        ),
        pytest.param(
            "swarm.checkout",
            1,
            {
                "readers": 0,
                "experiments_per_rank": 2,
                "num_files": 4,
                "total_bytes": 4096,
                "size_distribution": "fixed",
                "durability": "none",
            },
            swarm_checkout.CheckoutScenario,
            "_commit",
            16,
            ("io_error", "write gave EFBIG after 16 of 4096 bytes"),
            id="swarm.checkout",
            marks=NO_GIT,
        ),
        pytest.param(
            "swarm.publish",
            2,
            {**PUBLISH, "attempts": 1},
            swarm_publish.PublishScenario,
            "_publish",
            256,
            ("io_error", "write gave EFBIG after 256 of 596 bytes"),
            id="swarm.publish",
        ),
        pytest.param(
            "swarm.publish",
            2,
            # Under a stonewall the publisher writes its count after the phase.
            {**PUBLISH, "attempts": 1, "duration_s": 60},
            swarm_publish,
            "_write_int",
            1,
            ("io_error", "write gave EFBIG after 1 of 2 bytes"),
            id="swarm.publish-count",
        ),
        pytest.param(
            "coord.pingpong",
            2,
            {"rounds": 2, "payload_size": 64, "pairing": "same_node"},
            coord.PingPongScenario,
            "run_phase",
            16,
            ("io_error", "write gave EFBIG after 16 of 64 bytes"),
            id="coord.pingpong",
        ),
        *(
            pytest.param(
                "swarm.board",
                2,
                {**BOARD, "publish": publish},
                swarm_board,
                "_publish",
                16,
                ("io_error", "write gave EFBIG after 16 of 64 bytes"),
                id=f"swarm.board-{publish}",
            )
            for publish in ("rewrite", "replace")
        ),
        pytest.param(
            "swarm.board",
            2,
            {**BOARD, "publish": "append"},
            swarm_board,
            "_publish",
            # An append is one os.write, which a limit above 0 would only shorten.
            0,
            ("scenario_error", r"\[Errno 27\] File too large"),
            id="swarm.board-append",
        ),
        pytest.param(
            "swarm.state",
            1,
            {"placement": "same_node", "keys": 1, "value_size": 64, "ops_per_rank": 2},
            swarm_state.StateScenario,
            "run_phase",
            16,
            ("io_error", "write gave EFBIG after 16 of 64 bytes"),
            id="swarm.state",
        ),
        pytest.param(
            "agent.session",
            1,
            AGENT,
            agent,
            "_step",
            16,
            ("io_error", "write gave EFBIG after 16 of 64 bytes"),
            id="agent.session-note",
        ),
        pytest.param(
            "agent.session",
            1,
            {**AGENT, "edit_files": 1},
            agent,
            "_edit",
            16,
            ("io_error", "write gave EFBIG after 16 of 1024 bytes"),
            id="agent.session-edit",
        ),
        *(
            pytest.param(
                "agent.session",
                1,
                {**AGENT, "probes": [probe]},
                agent,
                "_probe_write",
                limit,
                ("io_error", rf"writev {outcome} of 64 bytes to \S+/\.p-{probe}\S*"),
                id=f"agent.session-probe-{probe}-{limit}",
            )
            for probe in ("append", "edit")
            # A limit of 16 shortens the writev; a limit of 0 fails its first byte.
            for limit, outcome in ((16, "moved 16"), (0, "gave EFBIG after 0"))
        ),
    ],
)
def test_failed_write_closes_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    world: int,
    params: dict[str, Any],
    owner: object,
    attr: str,
    limit: int,
    error: tuple[str, str],
) -> None:
    # swarm.publish builds each publisher's tree under tempfile.gettempdir().
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    _limit_writes(monkeypatch, owner, attr, limit)
    codes, record = run_ranks(scenario, tmp_path, params, world, monkeypatch)
    kind, message = error
    assert (codes, record["error"]["kind"]) == ([4] * world, kind)
    assert re.fullmatch(message, record["error"]["message"])
    assert _open_under(tmp_path) == []


@pytest.mark.parametrize("io_mode", ["buffered", "direct"])
def test_failed_read_closes_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, io_mode: str
) -> None:
    if io_mode == "direct":
        try:
            probe_direct(str(tmp_path))
        except DirectIOUnsupported:
            pytest.skip("the temporary directory rejects O_DIRECT")

    def failing_read(fd: int, view: memoryview) -> int:
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(data, "read_full", failing_read)
    params = {"files_per_rank": 2, "file_size": [8192], "block_size": 4096}
    codes, record = run_ranks(
        "data.read",
        tmp_path,
        {**params, "io_mode": io_mode, "cache": "as-is"},
        1,
        monkeypatch,
    )
    error = record["error"]
    assert (codes, error["kind"], error["message"]) == (
        [4],
        "scenario_error",
        "[Errno 5] Input/output error",
    )
    assert _open_under(tmp_path) == []


@pytest.mark.parametrize(
    ("probe", "message"),
    [
        pytest.param(
            "probe_reflink",
            "write gave EFBIG after 16 of 4096 bytes",
            id="probe_reflink",
        ),
        pytest.param(
            "probe_offload",
            "write gave EFBIG after 16 of 8388608 bytes",
            id="probe_offload",
        ),
    ],
)
def test_failed_probe_write_closes_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: str, message: str
) -> None:
    # probe_offload writes only on NFS, where read_nfs_ops is not None.
    monkeypatch.setattr(workflow, "read_nfs_ops", lambda dir: {})
    _limit_writes(monkeypatch, workflow, probe, 16)
    with pytest.raises(PrismError) as info:
        getattr(workflow, probe)(str(tmp_path))
    assert (info.value.kind.value, str(info.value)) == ("io_error", message)
    assert _open_under(tmp_path) == []


def test_closing_on_error_keeps_the_body_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fd = os.open(tmp_path / "f", os.O_WRONLY | os.O_CREAT, 0o644)
    with closing_on_error(fd):
        pass
    assert os.write(fd, b"open") == 4
    real_close, tried = os.close, []

    def failing_close(n: int) -> None:
        if n != fd:
            real_close(n)
            return
        tried.append(n)
        raise OSError(errno.EIO, "close failed")

    monkeypatch.setattr(os, "close", failing_close)
    with pytest.raises(IoError) as raised, closing_on_error(fd):
        raise ValueError("first")
    monkeypatch.undo()
    # The close's fault makes the body's error a storage error that keeps its words
    # and names the close.
    notes = getattr(raised.value, "__notes__", [])
    assert (raised.value.message, notes) == (
        "first",
        [f"close of {tmp_path / 'f'} raised EIO"],
    )
    assert isinstance(raised.value.__cause__, ValueError)
    assert (tried, _open_under(tmp_path)) == ([fd], [str(tmp_path / "f")])
    with pytest.raises(ValueError, match="^second$"), closing_on_error(fd):
        raise ValueError("second")
    assert _open_under(tmp_path) == []


def test_buffered_writer_flushes_before_the_fd_closes(tmp_path: Path) -> None:
    """The writer flushes what a block left in its buffer as the block ends, before
    `closing_on_error` or the caller closes the fd, and leaves the fd open. A
    flush that fails, here every write to /dev/full, names the write, and behind
    an error of the block joins that error, which leads. The writer is closed
    either way, so its collection flushes nothing to a closed fd."""
    path = tmp_path / "f"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    with closing_on_error(fd), buffered_writer(fd, str(path)) as f:
        f.write(b"held")
    written = path.read_bytes()
    os.close(fd)
    full = os.open("/dev/full", os.O_WRONLY)
    with pytest.raises(IoError) as returned, buffered_writer(full, "/dev/full") as f:
        f.write(b"held")
    with pytest.raises(IoError) as raised, buffered_writer(full, "/dev/full") as g:
        g.write(b"held")
        raise ValueError("first")
    os.fstat(full)
    os.close(full)
    notes = getattr(raised.value, "__notes__", [])
    assert (written, str(returned.value), raised.value.message, notes) == (
        b"held",
        "write of /dev/full raised ENOSPC",
        "first",
        ["write of /dev/full raised ENOSPC"],
    )
    assert (type(raised.value.__cause__), f.closed, g.closed) == (
        ValueError,
        True,
        True,
    )
