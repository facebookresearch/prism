# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A read may return fewer bytes than it asked for (read(2)). Each read helper of
`prism_bench.storage` and each `coord.lock` op asks again until it has every
byte, and `pread_full` stays one call when the first one returns what the caller
needs, as a pingpong poll's mark read does."""

import errno
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from prism_bench.errors import ErrorKind, ScenarioError, error_chain
from prism_bench.scenarios import coord
from prism_bench.storage import faults, posix

DATA = bytes(range(256)) * 4
CAP = 100
"""The most bytes a short read returns, a tenth of `DATA`."""


def _short(monkeypatch: pytest.MonkeyPatch, calls: list[int]) -> None:
    """Make every `os.read`, `os.readv`, and `os.pread` return at most `CAP` bytes,
    and record each size asked."""
    real_read, real_readv, real_pread = os.read, os.readv, os.pread

    def read(fd: int, n: int) -> bytes:
        calls.append(n)
        return real_read(fd, min(n, CAP))

    def readv(fd: int, buffers: list[Any]) -> int:
        view = memoryview(buffers[0])
        calls.append(len(view))
        return real_readv(fd, [view[:CAP]])

    def pread(fd: int, n: int, offset: int) -> bytes:
        calls.append(n)
        return real_pread(fd, min(n, CAP), offset)

    monkeypatch.setattr(os, "read", read)
    monkeypatch.setattr(os, "readv", readv)
    monkeypatch.setattr(os, "pread", pread)


def _whole(path: Path) -> bytes | faults.Fault:
    got, shut = faults.read_whole_and_close(path)
    assert shut is None
    return got


def _into(path: Path) -> bytes | faults.Fault:
    buf = bytearray(len(DATA))
    got, shut = faults.read_into_and_close(path, memoryview(buf))
    assert shut is None
    return got if isinstance(got, faults.Fault) else bytes(buf[:got])


def _full(path: Path) -> bytes:
    buf = bytearray(len(DATA))
    fd = os.open(path, os.O_RDONLY)
    try:
        return bytes(buf[: posix.read_full(fd, memoryview(buf))])
    finally:
        os.close(fd)


def _pread_at(path: Path) -> bytes | faults.Fault:
    fd = os.open(path, os.O_RDONLY)
    try:
        return faults.pread_at(fd, len(DATA), 0, path)
    finally:
        os.close(fd)


def _read_from(path: Path) -> bytes | faults.Fault:
    fd = os.open(path, os.O_RDONLY)
    try:
        return faults.read_from(fd, 0, path)
    finally:
        os.close(fd)


@pytest.mark.parametrize(
    "read", [_whole, _into, _full, _pread_at, _read_from], ids=lambda f: f.__name__
)
def test_every_read_helper_absorbs_a_short_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read: Callable[[Path], bytes | faults.Fault],
) -> None:
    path = tmp_path / "f"
    path.write_bytes(DATA)
    _short(monkeypatch, [])
    assert read(path) == DATA


def test_pread_full_loops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each short read asks for the rest, from where the last one ended."""
    path = tmp_path / "f"
    path.write_bytes(DATA)
    calls: list[int] = []
    _short(monkeypatch, calls)
    fd = os.open(path, os.O_RDONLY)
    try:
        got = faults.pread_full(fd, 250, 10)
        assert (got, calls) == (DATA[10:260], [250, 150, 50])
    finally:
        os.close(fd)


@pytest.mark.parametrize(
    ("data", "size", "enough", "calls"),
    [
        pytest.param(b"", 8, None, [8], id="empty-file"),
        pytest.param(DATA[:8], 8, None, [8], id="whole"),
        pytest.param(DATA[:8], 9, 8, [9], id="enough"),
        pytest.param(DATA[:8], 9, None, [9, 1], id="asks-past-the-end"),
    ],
)
def test_pread_full_stops_once_it_has_enough(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data: bytes,
    size: int,
    enough: int | None,
    calls: list[int],
) -> None:
    """A healthy read is one `pread`, also when it asks one byte more than the
    `enough` it expects, as `_read_mark` does to see a longer file. Without
    `enough`, a read past the end asks once more and gets nothing."""
    path = tmp_path / "f"
    path.write_bytes(data)
    real_pread, asked = os.pread, []

    def pread(fd: int, n: int, offset: int) -> bytes:
        asked.append(n)
        return real_pread(fd, n, offset)

    monkeypatch.setattr(os, "pread", pread)
    fd = os.open(path, os.O_RDONLY)
    try:
        got = faults.pread_full(fd, size, 0, enough)
    finally:
        os.close(fd)
    assert (got, asked) == (data, calls)


def test_read_mark_reads_a_mark_in_one_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pingpong poll reads its 8-byte mark by one `pread`, inside the
    initiator's op span, and still sees a longer file."""
    path = tmp_path / "ack"
    path.write_bytes((3).to_bytes(8, "little"))
    real_pread, asked = os.pread, []

    def pread(fd: int, n: int, offset: int) -> bytes:
        asked.append(n)
        return real_pread(fd, n, offset)

    monkeypatch.setattr(os, "pread", pread)
    assert (coord._read_mark(str(path)), asked) == (
        ((3).to_bytes(8, "little"), None),
        [9],
    )


def test_lock_increment_absorbs_a_short_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `coord.lock` op reads the owner slot and the counter whole when each
    read returns 4 bytes, so a counter above 2**32 still goes up by one, and the
    step keeps that its slot read took more than one call."""
    path = tmp_path / "counter-0"
    path.write_bytes((2**40).to_bytes(8, "little") + bytes(8))
    real_pread = os.pread
    monkeypatch.setattr(os, "pread", lambda fd, n, at: real_pread(fd, min(n, 4), at))
    fd = os.open(path, os.O_RDWR)
    try:
        step = coord._increment(fd, str(path), False, coord.owner_mark(0, 1), None)
    finally:
        os.close(fd)
    assert (step, path.read_bytes()) == (
        coord._Step(40, 0, whole=False),
        (2**40 + 1).to_bytes(8, "little") + bytes(8),
    )


def test_a_failed_whole_read_keeps_the_bytes_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A whole read whose third `os.read` raises EIO returns a `CutRead`, the
    read's `Fault` in every other way, that holds the 200 bytes the two reads
    before it got, and an open that fails returns a plain `Fault` that holds
    none."""
    path = tmp_path / "f"
    path.write_bytes(DATA)
    real_read = os.read
    calls: list[int] = []

    def read(fd: int, n: int) -> bytes:
        calls.append(n)
        if len(calls) == 3:
            raise OSError(5, os.strerror(5))
        return real_read(fd, min(n, CAP))

    monkeypatch.setattr(os, "read", read)
    got, shut = faults.read_whole_and_close(path)
    missing, _ = faults.read_whole_and_close(tmp_path / "gone")
    assert (got, shut, faults.read_before(got)) == (
        faults.Fault("read", "EIO", str(path)),
        None,
        DATA[:200],
    )
    assert (missing, faults.read_before(missing)) == (
        faults.Fault("open", "ENOENT", str(tmp_path / "gone")),
        b"",
    )


@pytest.mark.parametrize("at", ["read", "close"])
@pytest.mark.parametrize("keep", [True, False], ids=["with-list", "without-list"])
def test_a_raised_whole_read_error_keeps_chunks_only_without_a_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at: str, keep: bool
) -> None:
    """Plant EMFILE after the first chunk or a close raise after EOF.
    If the caller supplies a list, it keeps the bytes and the error chain
    holds none. Otherwise the raised error keeps the bytes."""
    path = tmp_path / "f"
    path.write_bytes(b"abcdef")
    chunks: list[bytes] | None = [] if keep else None
    real_read = os.read
    first = True

    def read(fd: int, n: int) -> bytes:
        nonlocal first
        if not first:
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))
        first = False
        return real_read(fd, min(n, 3))

    def close(fd: int, path: str | Path) -> faults.Fault | None:
        os.close(fd)
        raise ScenarioError(ErrorKind.SCENARIO_ERROR, "planted close failure")

    with monkeypatch.context() as patch:
        if at == "read":
            patch.setattr(os, "read", read)
        else:
            patch.setattr(faults, "close_fault", close)
        with pytest.raises(ScenarioError) as raised:
            faults.read_whole_and_close(path, chunks)

    want = b"abc" if at == "read" else b"abcdef"
    err = raised.value
    assert (chunks, faults.starts_with_before(b"", err)) == (
        [want] if keep else None,
        keep,
    )
    if keep:
        assert all(faults.starts_with_before(b"", cause) for cause in error_chain(err))
    else:
        assert (
            faults.starts_with_before(want, err),
            faults.starts_with_before(want[:-1], err),
        ) == (True, False)


def _held_pread(path: Path) -> tuple[bytes | faults.Fault, faults.Fault | None]:
    fd = os.open(path, os.O_RDONLY)
    try:
        return faults.pread_at(fd, len(DATA), 0, path), None
    finally:
        os.close(fd)


def _held_from(path: Path) -> tuple[bytes | faults.Fault, faults.Fault | None]:
    fd = os.open(path, os.O_RDONLY)
    try:
        return faults.read_from(fd, 0, path), None
    finally:
        os.close(fd)


def _into_and_close(path: Path) -> tuple[int | faults.Fault, faults.Fault | None]:
    return faults.read_into_and_close(path, memoryview(bytearray(len(DATA))))


@pytest.mark.parametrize(
    ("read", "syscall", "name"),
    [
        (_held_pread, "pread", "pread"),
        (_held_from, "pread", "pread"),
        (_into_and_close, "readv", "read"),
    ],
    ids=["pread_at", "read_from", "read_into_and_close"],
)
def test_a_failed_looping_read_keeps_the_bytes_before_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read: Callable[[Path], tuple[object, faults.Fault | None]],
    syscall: str,
    name: faults.Syscall,
) -> None:
    """A read whose third `os.pread` or `os.readv` raises EIO returns a `CutRead`,
    the read's `Fault` in every other way, that holds the 200 bytes the two calls
    before it got."""
    path = tmp_path / "f"
    path.write_bytes(DATA)
    real = getattr(os, syscall)
    calls: list[int] = []

    def short(fd: int, *args: Any) -> Any:
        calls.append(fd)
        if len(calls) == 3:
            raise OSError(5, os.strerror(5))
        if syscall == "pread":
            n, offset = args
            return real(fd, min(n, CAP), offset)
        view = memoryview(args[0][0])
        return real(fd, [view[:CAP]])

    monkeypatch.setattr(os, syscall, short)
    got, shut = read(path)
    assert (got, shut, faults.read_before(got), len(calls)) == (
        faults.Fault(name, "EIO", str(path)),
        None,
        DATA[:200],
        3,
    )
