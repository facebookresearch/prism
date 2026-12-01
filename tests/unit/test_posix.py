# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`write_full` loops short writes in chunks of at most 1 GiB and maps EINVAL under
O_DIRECT to exit 3 without a buffered retry, `read_full` stops at end of file,
`pread_at` reads on after a short `pread` until it has enough bytes or meets end
of file, `apply_durability` closes per mode, and `probe_direct` names its file
uniquely per host and call, cleans up, and maps every OSError."""

import errno
import fcntl
import os
import re
import secrets
import socket
from pathlib import Path
from typing import Any

import pytest

import prism_bench.storage.posix
from prism_bench.errors import PrismError
from prism_bench.storage.buffers import AlignedBuffer
from prism_bench.storage.cache import Durability, IoMode
from prism_bench.storage.faults import pread_at
from prism_bench.storage.posix import (
    DirectIOUnsupported,
    IoError,
    apply_durability,
    mount_entry,
    open_for,
    probe_direct,
    read_full,
    target_info,
    write_full,
)

DIRECT_EINVAL = (
    "O_DIRECT write gave EINVAL after 0 of 4096 bytes: the target rejects O_DIRECT "
    "or the buffer address, length, or offset is unaligned"
)
DIRECT_READ_EINVAL = (
    "O_DIRECT read of {dir}/{probe} gave EINVAL after 0 of 4096 bytes: the target "
    "rejects O_DIRECT or the buffer address, length, or offset is unaligned"
)


def test_write_full_loops_short_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    buf = AlignedBuffer(2**20)
    buf.fill_seeded(1, 0)
    short = iter([4096, 1, 65536])
    written: list[bytes] = []

    def write(fd: int, data: memoryview) -> int:
        n = next(short, len(data))
        written.append(bytes(data[:n]))
        return n

    monkeypatch.setattr(os, "write", write)
    assert write_full(-1, buf.view) == 1048576
    assert b"".join(written) == bytes(buf.view)


def test_write_full_chunks_at_1gib(monkeypatch: pytest.MonkeyPatch) -> None:
    lengths: list[int] = []

    def write(fd: int, data: memoryview) -> int:
        lengths.append(len(data))
        return len(data)

    monkeypatch.setattr(os, "write", write)
    assert write_full(-1, AlignedBuffer(2147487744).view) == 2147487744
    assert lengths == [1073741824, 1073741824, 4096]


@pytest.mark.parametrize(
    ("result", "flags", "error", "exit_code", "message"),
    [
        (0, 0, IoError, 4, "write moved 0 bytes after 0 of 4096 bytes"),
        (
            OSError(errno.EINVAL, "Invalid argument"),
            os.O_WRONLY | os.O_DIRECT,
            DirectIOUnsupported,
            3,
            DIRECT_EINVAL,
        ),
        (
            OSError(errno.EINVAL, "Invalid argument"),
            os.O_WRONLY,
            IoError,
            4,
            "write gave EINVAL after 0 of 4096 bytes",
        ),
        (
            OSError(errno.EIO, "Input/output error"),
            os.O_WRONLY | os.O_DIRECT,
            IoError,
            4,
            "write gave EIO after 0 of 4096 bytes",
        ),
    ],
    ids=["zero_return", "einval_direct", "einval_buffered", "eio_direct"],
)
def test_write_full_errors(
    monkeypatch: pytest.MonkeyPatch,
    result: int | OSError,
    flags: int,
    error: type[PrismError],
    exit_code: int,
    message: str,
) -> None:
    calls: list[int] = []

    def write(fd: int, data: memoryview) -> int:
        calls.append(len(data))
        if isinstance(result, OSError):
            raise result
        return result

    monkeypatch.setattr(os, "write", write)
    monkeypatch.setattr(fcntl, "fcntl", lambda fd, cmd: flags)
    with pytest.raises(error) as caught:
        write_full(-1, AlignedBuffer(4096).view)
    assert (caught.value.kind.exit_code, caught.value.message) == (exit_code, message)
    assert calls == [4096]


def test_read_full_stops_at_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = os.urandom(10000)
    (tmp_path / "f.bin").write_bytes(data)
    buf = AlignedBuffer(16384)
    readv = os.readv
    # read(2) may return fewer bytes than asked before end of file.
    monkeypatch.setattr(os, "readv", lambda fd, bufs: readv(fd, [bufs[0][:4096]]))
    fd = open_for(str(tmp_path / "f.bin"), "r", IoMode.BUFFERED)
    try:
        assert read_full(fd, buf.view) == 10000
    finally:
        os.close(fd)
    assert bytes(buf.view[:10000]) == data


@pytest.mark.parametrize(
    ("size", "enough", "first", "calls"),
    [
        pytest.param(8, None, 8, [(8, 0)], id="whole"),
        pytest.param(8, None, 3, [(8, 0), (5, 3)], id="short"),
        pytest.param(9, None, 9, [(9, 0), (1, 8)], id="end-of-file"),
        pytest.param(9, 8, 9, [(9, 0)], id="enough"),
        pytest.param(9, 8, 4, [(9, 0), (5, 4)], id="short-then-enough"),
        pytest.param(0, None, 0, [(0, 0)], id="nothing-asked"),
    ],
)
def test_pread_at_reads_on_until_enough(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    size: int,
    enough: int | None,
    first: int,
    calls: list[tuple[int, int]],
) -> None:
    path = tmp_path / "mark"
    path.write_bytes(b"ABCDEFGH")
    real = os.pread
    made: list[tuple[int, int]] = []

    def pread(fd: int, n: int, offset: int) -> bytes:
        made.append((n, offset))
        return real(fd, min(n, first) if len(made) == 1 else n, offset)

    monkeypatch.setattr(os, "pread", pread)
    fd = os.open(path, os.O_RDONLY)
    try:
        got = pread_at(fd, size, 0, path, enough)
    finally:
        os.close(fd)
    assert (got, made) == (b"ABCDEFGH"[:size], calls)


@pytest.mark.parametrize(
    ("err", "io_mode", "mapped"),
    [
        (errno.EINVAL, IoMode.DIRECT, True),
        (errno.EINVAL, IoMode.BUFFERED, False),
        (errno.EIO, IoMode.DIRECT, False),
    ],
    ids=["einval-direct", "einval-buffered", "eio-direct"],
)
def test_read_full_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    err: int,
    io_mode: IoMode,
    mapped: bool,
) -> None:
    def readv(fd: int, bufs: list[memoryview]) -> int:
        raise OSError(err, os.strerror(err))

    path = tmp_path / "f.bin"
    path.write_bytes(bytes(4096))
    fd = open_for(str(path), "r", io_mode)
    monkeypatch.setattr(os, "readv", readv)
    try:
        with pytest.raises((DirectIOUnsupported, OSError)) as caught:
            read_full(fd, AlignedBuffer(4096).view)
    finally:
        os.close(fd)
    got = caught.value
    if mapped:
        assert isinstance(got, DirectIOUnsupported)
        assert (got.kind.exit_code, got.message) == (
            3,
            DIRECT_READ_EINVAL.format(dir=tmp_path, probe="f.bin"),
        )
    else:
        assert isinstance(got, OSError)
        assert (type(got), got.errno) == (OSError, err)


def test_probe_direct_refuses_tmpfs() -> None:
    # tmpfs accepts O_DIRECT and serves it from the page cache, so a probe that only
    # checks the write succeeds would pass it.
    mountinfo = Path("/proc/self/mountinfo").read_text()
    if mount_entry(mountinfo, "/dev/shm").fs_type != "tmpfs":
        pytest.skip("/dev/shm is not tmpfs")
    dir = Path("/dev/shm") / f"prism-test-{secrets.token_hex(4)}"
    dir.mkdir()
    try:
        with pytest.raises(DirectIOUnsupported) as caught:
            probe_direct(str(dir))
        assert caught.value.kind.exit_code == 3
        assert caught.value.message == (
            f"target {dir} is tmpfs, which serves O_DIRECT from the page cache"
        )
        assert os.listdir(dir) == []
    finally:
        dir.rmdir()


@pytest.mark.parametrize(
    ("durability", "fsyncs", "closed"),
    [
        (Durability.FSYNC, 1, True),
        (Durability.CLOSE, 0, True),
        (Durability.NONE, 0, False),
    ],
    ids=["fsync", "close", "none"],
)
def test_apply_durability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    durability: Durability,
    fsyncs: int,
    closed: bool,
) -> None:
    calls: list[int] = []
    fsync = os.fsync

    def counting_fsync(fd: int) -> None:
        calls.append(fd)
        fsync(fd)

    monkeypatch.setattr(os, "fsync", counting_fsync)
    path = str(tmp_path / "f.bin")
    fd = open_for(path, "w", IoMode.BUFFERED)
    apply_durability(fd, durability, path)
    assert len(calls) == fsyncs
    if closed:
        with pytest.raises(OSError) as caught:
            os.fstat(fd)
        assert caught.value.errno == errno.EBADF
    else:
        os.fstat(fd)
        os.close(fd)


def test_apply_durability_fsync_error_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(fd: int) -> None:
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(os, "fsync", fail)
    path = str(tmp_path / "f.bin")
    fd = open_for(path, "w", IoMode.BUFFERED)
    with pytest.raises(IoError) as caught:
        apply_durability(fd, Durability.FSYNC, path)
    message = f"fsync of {path} raised EIO"
    assert (caught.value.kind.exit_code, caught.value.message) == (4, message)
    with pytest.raises(OSError) as closed:
        os.fstat(fd)
    assert closed.value.errno == errno.EBADF


def test_probe_direct_names_unique_across_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_open = os.open
    opened: list[str] = []

    def record(path: str, flags: int, *args: int) -> int:
        if flags & os.O_CREAT:
            opened.append(os.path.basename(path))
        return real_open(path, flags, *args)

    monkeypatch.setattr(os, "getpid", lambda: 4242)
    monkeypatch.setattr(os, "open", record)
    for host in ("node-a", "node-b", "node-b"):
        monkeypatch.setattr(socket, "gethostname", lambda h=host: h)
        probe_direct(str(tmp_path))
    assert [re.sub("[0-9a-f]{8}$", "<hex>", name) for name in opened] == [
        ".prism-direct-probe-node-a-4242-<hex>",
        ".prism-direct-probe-node-b-4242-<hex>",
        ".prism-direct-probe-node-b-4242-<hex>",
    ]
    assert opened[1] != opened[2]


def test_probe_direct_unlink_already_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_unlink = os.unlink

    def raced(path: str) -> None:
        # Another rank deletes the file first, so this unlink meets a real ENOENT.
        real_unlink(path)
        real_unlink(path)

    monkeypatch.setattr(os, "unlink", raced)
    probe_direct(str(tmp_path))
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize(
    ("call", "raised", "error", "exit_code", "message", "left"),
    [
        (
            "open",
            OSError(errno.EINVAL, "Invalid argument"),
            DirectIOUnsupported,
            3,
            "target {dir} rejects O_DIRECT: open gave EINVAL",
            [],
        ),
        (
            "write",
            OSError(errno.EINVAL, "Invalid argument"),
            DirectIOUnsupported,
            3,
            DIRECT_EINVAL,
            [],
        ),
        (
            "readv",
            OSError(errno.EINVAL, "Invalid argument"),
            DirectIOUnsupported,
            3,
            DIRECT_READ_EINVAL,
            [],
        ),
        (
            "open",
            PermissionError(errno.EACCES, "Permission denied"),
            IoError,
            4,
            "target {dir} denies create: EACCES",
            [],
        ),
        (
            "open",
            OSError(errno.EROFS, "Read-only file system"),
            IoError,
            4,
            "target {dir} denies create: EROFS",
            [],
        ),
        (
            "close",
            OSError(errno.EIO, "Input/output error"),
            IoError,
            4,
            "close of {dir}/{probe} raised EIO",
            [],
        ),
        (
            "unlink",
            PermissionError(errno.EACCES, "Permission denied"),
            IoError,
            4,
            "target {dir} denies delete: EACCES, remove {dir}/{probe} by hand",
            ["{probe}"],
        ),
        (
            "unlink",
            OSError(errno.EIO, "Input/output error"),
            IoError,
            4,
            "unlink of {dir}/{probe} raised EIO, remove {dir}/{probe} by hand",
            ["{probe}"],
        ),
    ],
    ids=[
        "einval-open",
        "einval-write",
        "einval-read",
        "eacces-create",
        "erofs-create",
        "eio-close",
        "eacces-unlink",
        "eio-unlink",
    ],
)
def test_probe_direct_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    call: str,
    raised: OSError,
    error: type[PrismError],
    exit_code: int,
    message: str,
    left: list[str],
) -> None:
    real_close = os.close

    def fail(*args: Any) -> None:
        # Linux makes the file before it rejects O_DIRECT at the open.
        if call == "open" and raised.errno == errno.EINVAL:
            open(str(args[0]), "w").close()
        # Linux frees the fd even when close fails (close(2), NOTES).
        if call == "close":
            real_close(args[0])
        raise raised

    monkeypatch.setattr(socket, "gethostname", lambda: "node-a")
    monkeypatch.setattr(os, "getpid", lambda: 4242)
    monkeypatch.setattr(secrets, "token_hex", lambda n: "0badcafe")
    monkeypatch.setattr(os, call, fail)
    with pytest.raises(error) as caught:
        probe_direct(str(tmp_path))
    monkeypatch.undo()
    names = {"dir": tmp_path, "probe": ".prism-direct-probe-node-a-4242-0badcafe"}
    assert caught.value.kind.exit_code == exit_code
    assert caught.value.message == message.format(**names)
    assert os.listdir(tmp_path) == [name.format(**names) for name in left]


@pytest.mark.parametrize("read", [False, True], ids=["read", "read-EINVAL"])
def test_probe_direct_read_close_fault_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: bool
) -> None:
    """A close of the probe's O_DIRECT read fd that raised EIO fails the probe as
    `io_error` naming the close, after a whole read, and after a read that raised
    EINVAL with that read's words, so it is no `DirectIOUnsupported`."""
    real_close, real_readv = os.close, os.readv
    probe = f"{tmp_path}/.prism-direct-probe-node-a-4242-0badcafe"
    closes: list[int] = []

    def close(fd: int) -> None:
        mine = os.readlink(f"/proc/self/fd/{fd}") == probe
        real_close(fd)
        if mine:
            closes.append(fd)
            if len(closes) == 2:
                raise OSError(errno.EIO, "Input/output error")

    def readv(fd: int, buffers: Any) -> int:
        if read:
            raise OSError(errno.EINVAL, "Invalid argument")
        return real_readv(fd, buffers)

    monkeypatch.setattr(socket, "gethostname", lambda: "node-a")
    monkeypatch.setattr(os, "getpid", lambda: 4242)
    monkeypatch.setattr(secrets, "token_hex", lambda n: "0badcafe")
    monkeypatch.setattr(os, "close", close)
    monkeypatch.setattr(os, "readv", readv)
    with pytest.raises(IoError) as caught:
        probe_direct(str(tmp_path))
    monkeypatch.undo()
    shut = f"close of {probe} raised EIO"
    if read:
        message = DIRECT_READ_EINVAL.format(dir=tmp_path, probe=probe.split("/")[-1])
        notes = vars(caught.value).get("__notes__")
        assert (caught.value.message, notes) == (message, [shut])
    else:
        assert caught.value.message == shut
    assert (len(closes), os.listdir(tmp_path)) == (2, [])


@pytest.mark.parametrize(
    ("call", "message"),
    [
        ("_mount_id", "cannot describe target {dir}: ESTALE"),
        ("statvfs", "cannot describe target {dir}: ESTALE"),
        ("_fs_magic", "target {dir} probe gave ESTALE"),
    ],
    ids=["mount_lookup", "statvfs", "probe_statfs"],
)
def test_target_info_maps_os_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str, message: str
) -> None:
    """A mount lookup or statvfs of the target that fails, and an `OSError` that the
    direct IO probe raises unmapped, are kind `io_error` naming the errno, and the
    probe leaves no file."""

    def fail(*args: Any) -> None:
        raise OSError(errno.ESTALE, os.strerror(errno.ESTALE))

    module = os if call == "statvfs" else prism_bench.storage.posix
    monkeypatch.setattr(module, call, fail)
    with pytest.raises(IoError) as caught:
        target_info(str(tmp_path))
    monkeypatch.undo()
    assert (caught.value.kind.value, caught.value.message) == (
        "io_error",
        message.format(dir=tmp_path),
    )
    assert os.listdir(tmp_path) == []
