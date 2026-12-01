# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`probe_capabilities` over a temporary directory with single calls replaced: the
fact each errno or result gives, the data probes on the real filesystem, the mtime granularity, the NFS-only offload probe,
lock notes from the promise table, a probe directory it cannot make or remove,
`probe_mounts` probing each mount once, and the error of `renameat2`."""

import ctypes
import errno
import fcntl
import json
import os
import re
import shutil
import struct
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import pytest
from support.features import require

import prism_bench.storage.clientstats
from prism_bench.cli import main
from prism_bench.clock import FakeClock
from prism_bench.errors import RequirementMissing
from prism_bench.record import Capabilities, Capability, CapabilityFact
from prism_bench.storage import capabilities, posix
from prism_bench.storage.capabilities import (
    MTIME_SET_NS,
    probe_capabilities,
    probe_mounts,
)
from prism_bench.storage.clientstats import NfsOp
from prism_bench.storage.posix import DirectIOUnsupported, IoError, MountEntry

Patch = Callable[[pytest.MonkeyPatch], None]
REAL_LIBC = capabilities._libc


def gives(code: int) -> Callable[..., int]:
    """A C library call that fails with errno `code`."""

    def call(*args: Any) -> int:
        ctypes.set_errno(code)
        return -1

    return call


def raises(code: int) -> Callable[..., Any]:
    def call(*args: Any, **kwargs: Any) -> Any:
        raise OSError(code, os.strerror(code))

    return call


def libc(**calls: Callable[..., int]) -> Patch:
    """Replace the named calls of the C library the probes use, keeping the rest."""
    names = ("renameat2", "linkat", "fallocate", "statx")
    kept = {n: getattr(REAL_LIBC, n) for n in names}
    return lambda mp: mp.setattr(capabilities, "_libc", SimpleNamespace(**kept | calls))


def rename_ignoring_flags(
    dfd: int, src: bytes, dfd2: int, dst: bytes, flags: int
) -> int:
    os.rename(src, dst)
    return 0


def move_one_side(dfd: int, src: bytes, dfd2: int, dst: bytes, flags: int) -> int:
    """A renameat2 that moves the second name over the first instead of swapping."""
    os.rename(dst, src)
    return 0


def replace_then_refuse(dfd: int, src: bytes, dfd2: int, dst: bytes, flags: int) -> int:
    """A renameat2 that, told not to replace an existing name, replaces it and then
    fails with EEXIST."""
    refused = flags == capabilities.RENAME_NOREPLACE and os.path.exists(dst)
    os.replace(src, dst)
    if refused:
        ctypes.set_errno(errno.EEXIST)
        return -1
    return 0


def statx_without_btime(dfd: int, path: bytes, flags: int, mask: int, buf: Any) -> int:
    struct.pack_into("I", buf, 0, 0x7FF)
    return 0


def statx_as_asked(dfd: int, path: bytes, flags: int, mask: int, buf: Any) -> int:
    """A statx that fills exactly the fields it was asked for."""
    struct.pack_into("I", buf, 0, mask)
    return 0


def link_empty(dfd: int, src: bytes, dfd2: int, dst: bytes, flags: int) -> int:
    """A linkat that makes the name but loses the file's bytes."""
    Path(os.fsdecode(dst)).write_bytes(b"")
    return 0


def tmpfile_refused(real: Callable[..., int]) -> Callable[..., int]:
    def open_(path: str, flags: int, *args: Any, **kwargs: Any) -> int:
        if flags & os.O_TMPFILE == os.O_TMPFILE:
            raise OSError(errno.EOPNOTSUPP, "Operation not supported")
        return real(path, flags, *args, **kwargs)

    return open_


def direct(error: Exception) -> Patch:
    def probe_direct(dir: str) -> None:
        raise error

    return lambda mp: mp.setattr(capabilities, "probe_direct", probe_direct)


def caused(error: DirectIOUnsupported) -> DirectIOUnsupported:
    error.__cause__ = OSError(errno.EINVAL, "Invalid argument")
    return error


@pytest.mark.parametrize(
    ("patch", "cap", "fact"),
    [
        pytest.param(
            libc(renameat2=gives(errno.EINVAL)),
            "rename_noreplace",
            (False, "EINVAL", None),
            id="noreplace-einval",
        ),
        pytest.param(
            libc(renameat2=gives(errno.EIO)),
            "rename_noreplace",
            (None, "EIO", None),
            id="noreplace-eio",
        ),
        pytest.param(
            libc(renameat2=rename_ignoring_flags),
            "rename_noreplace",
            (False, None, "replaced an existing name"),
            id="noreplace-replaces",
        ),
        pytest.param(
            libc(renameat2=replace_then_refuse),
            "rename_noreplace",
            (False, None, "replaced an existing name"),
            id="noreplace-refused-but-replaced",
        ),
        pytest.param(
            libc(renameat2=lambda *args: 0),
            "rename_exchange",
            (False, None, "names did not swap"),
            id="exchange-no-swap",
        ),
        pytest.param(
            libc(renameat2=move_one_side),
            "rename_exchange",
            (False, None, "names did not swap"),
            id="exchange-loses-one-side",
        ),
        pytest.param(
            lambda mp: mp.setattr(os, "open", tmpfile_refused(os.open)),
            "tmpfile_link",
            (False, "ENOTSUP", None),
            id="tmpfile-eopnotsupp",
        ),
        pytest.param(
            libc(linkat=link_empty),
            "tmpfile_link",
            (False, None, "name lacks the written bytes"),
            id="tmpfile-name-empty",
        ),
        pytest.param(
            lambda mp: mp.setattr(os, "copy_file_range", lambda src, dst, count: 0),
            "copy_file_range",
            (False, None, "did not copy the 4096 bytes"),
            id="copy-file-range-short",
        ),
        pytest.param(
            lambda mp: mp.delattr(os, "copy_file_range", raising=False),
            "copy_file_range",
            (False, None, "not in this Python build"),
            id="copy-file-range-missing",
        ),
        pytest.param(
            lambda mp: mp.setattr(fcntl, "ioctl", raises(errno.ENOTTY)),
            "reflink",
            (False, "ENOTTY", None),
            id="reflink-enotty",
        ),
        pytest.param(
            lambda mp: mp.delattr(fcntl, "F_OFD_SETLK", raising=False),
            "ofd_lock",
            (False, None, "F_OFD_SETLK not in this Python build"),
            id="ofd-missing",
        ),
        pytest.param(
            lambda mp: mp.setattr(fcntl, "lockf", raises(errno.EIO)),
            "posix_lock",
            (None, "EIO", None),
            id="lockf-eio",
        ),
        pytest.param(
            lambda mp: mp.setattr(fcntl, "flock", raises(errno.ENOLCK)),
            "flock",
            (False, "ENOLCK", None),
            id="flock-enolck",
        ),
        pytest.param(
            lambda mp: mp.setattr(os, "setxattr", raises(errno.EOPNOTSUPP)),
            "user_xattr",
            (False, "ENOTSUP", None),
            id="xattr-eopnotsupp",
        ),
        pytest.param(
            lambda mp: mp.setattr(os, "getxattr", lambda path, name: b"2"),
            "user_xattr",
            (False, None, "value did not read back"),
            id="xattr-wrong-value",
        ),
        pytest.param(
            libc(fallocate=gives(errno.ENOSYS)),
            "fallocate",
            (False, "ENOSYS", None),
            id="fallocate-enosys",
        ),
        pytest.param(
            libc(fallocate=lambda *args: 0),
            "fallocate",
            (False, None, "file did not read back as expected"),
            id="fallocate-no-size",
        ),
        pytest.param(
            libc(fallocate=gives(errno.EOPNOTSUPP)),
            "punch_hole",
            (False, "ENOTSUP", None),
            id="punch-eopnotsupp",
        ),
        pytest.param(
            libc(fallocate=lambda *args: 0),
            "punch_hole",
            (False, None, "file did not read back as expected"),
            id="punch-no-zeros",
        ),
        pytest.param(
            lambda mp: mp.setattr(os, "lseek", lambda fd, pos, how: 1_052_672),
            "seek_hole",
            (False, None, "reports one data extent"),
            id="seek-hole-fallback",
        ),
        pytest.param(
            lambda mp: mp.setattr(os, "lseek", raises(errno.ENXIO)),
            "seek_hole",
            (False, "ENXIO", None),
            id="seek-hole-enxio",
        ),
        pytest.param(
            libc(statx=statx_as_asked),
            "statx_btime",
            (True, None, None),
            id="statx-btime",
        ),
        pytest.param(
            libc(statx=statx_without_btime),
            "statx_btime",
            (False, None, None),
            id="statx-no-btime",
        ),
        pytest.param(
            direct(caused(DirectIOUnsupported("target x rejects O_DIRECT"))),
            "direct_io",
            (False, "EINVAL", None),
            id="direct-einval",
        ),
        pytest.param(
            direct(DirectIOUnsupported("target x is tmpfs")),
            "direct_io",
            (False, None, "tmpfs serves O_DIRECT from the page cache"),
            id="direct-tmpfs",
        ),
        pytest.param(
            direct(IoError("target x denies create: EACCES")),
            "direct_io",
            (None, None, "target x denies create: EACCES"),
            id="direct-io-error",
        ),
    ],
)
def test_probe_mapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    patch: Patch,
    cap: Capability,
    fact: tuple[bool | None, str | None, str | None],
) -> None:
    patch(monkeypatch)
    caps = probe_capabilities(str(tmp_path), "xfs", {}, FakeClock())
    got = caps.facts[cap]
    assert (got.supported, got.errno, got.note) == fact
    assert list(tmp_path.iterdir()) == []


def test_direct_io_probe_runs_out_of_fds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_open_for = posix.open_for

    def open_for(path: str, *args: Any, **kwargs: Any) -> int:
        if os.path.basename(path).startswith(".prism-direct-probe-"):
            raise OSError(errno.EMFILE, "Too many open files", path)
        return real_open_for(path, *args, **kwargs)

    monkeypatch.setattr(posix, "open_for", open_for)

    caps = probe_capabilities(str(tmp_path), "xfs", {}, FakeClock())
    fact = caps.facts["direct_io"]
    assert (fact.supported, fact.errno) == (None, None)
    assert fact.note is not None
    name = r"[^/]+-\d+-[0-9a-f]{8}"
    assert re.fullmatch(
        rf"open of {re.escape(str(tmp_path))}/\.prism-cap-{name}/\.prism-direct-probe-{name} "
        "raised EMFILE: the client ran out of file descriptors, a client limit and not "
        r"a storage error; raise RLIMIT_NOFILE or fs\.file-max",
        fact.note,
    ), fact
    assert list(tmp_path.iterdir()) == []


def test_data_probes_on_this_filesystem(tmp_path: Path) -> None:
    """The probes that read back the bytes their calls leave read true on a
    filesystem where the calls work, as ext4, xfs, btrfs, and tmpfs."""
    caps = probe_capabilities(str(tmp_path), "xfs", {}, FakeClock())
    checked: tuple[Capability, ...] = (
        "tmpfile_link",
        "copy_file_range",
        "fallocate",
        "punch_hole",
    )
    assert [caps.facts[c] for c in checked] == [CapabilityFact(supported=True)] * 4


def fail_tmpfile_close(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make each close of a capability probe's O_TMPFILE fd close it and raise
    EIO, and return the list of the `<dir>/tmpfile` paths whose close failed."""
    open_file, close = os.open, os.close
    opened: dict[int, str] = {}
    failed: list[str] = []

    def open_tmpfile(path: str, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = open_file(path, flags, *args, **kwargs)
        if flags & os.O_TMPFILE == os.O_TMPFILE and Path(path).name.startswith(
            ".prism-cap-"
        ):
            opened[fd] = f"{path}/tmpfile"
        return fd

    def close_tmpfile(fd: int) -> None:
        close(fd)
        if (path := opened.pop(fd, None)) is not None:
            failed.append(path)
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(os, "open", open_tmpfile)
    monkeypatch.setattr(os, "close", close_tmpfile)
    return failed


def test_tmpfile_close_error_is_an_unknown_fact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed close of the `tmpfile_link` probe's file makes that fact unknown,
    noted with the error, changes no other fact, and leaves no probe directory."""
    before = probe_capabilities(str(tmp_path), "xfs", {}, FakeClock())
    failed = fail_tmpfile_close(monkeypatch)
    after = probe_capabilities(str(tmp_path), "xfs", {}, FakeClock())
    [path] = failed
    assert after.facts["tmpfile_link"].model_dump() == {
        "supported": None,
        "errno": None,
        "note": f"close of {path} raised EIO",
    }
    assert {k: v for k, v in after.facts.items() if k != "tmpfile_link"} == {
        k: v for k, v in before.facts.items() if k != "tmpfile_link"
    }
    assert after.mtime_granularity_ns == before.mtime_granularity_ns
    assert list(tmp_path.iterdir()) == []


def test_tmpfile_close_error_does_not_abort_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run whose `tmpfile_link` probe fails to close its file still ends `ok`."""
    failed = fail_tmpfile_close(monkeypatch)
    code = main(
        [
            "run",
            "selftest.sleep",
            "--target",
            str(tmp_path),
            "--set",
            "ops=1",
            "--set",
            "tolerance_ns=1000000000",
            "--out",
            str(tmp_path / "out"),
            "--json",
        ]
    )
    assert code == 0
    assert len(failed) == 1
    record = json.loads(capsys.readouterr().out)
    assert (record["status"], record["error"]) == ("ok", None)


def test_renameat2_error_names_both_paths(tmp_path: Path) -> None:
    """A failed `renameat2` names both paths, as `os.rename` does, so the
    messages that carry it name the files."""
    with pytest.raises(FileNotFoundError) as err:
        capabilities.renameat2(f"{tmp_path}/a", f"{tmp_path}/b", 0)
    assert str(err.value) == (
        f"[Errno 2] No such file or directory: '{tmp_path}/a' -> '{tmp_path}/b'"
    )


def test_missing_c_calls_read_enosys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A C library without renameat2, linkat, fallocate, or statx, as glibc before
    2.28 lacks renameat2 and statx, gives ENOSYS facts and no failure. Other facts
    follow the runner's filesystem, so only the ENOSYS ones are compared."""
    monkeypatch.setattr(capabilities, "_libc", SimpleNamespace())
    caps = probe_capabilities(str(tmp_path), "ext4", {}, FakeClock())
    assert {
        cap: (f.supported, f.errno)
        for cap, f in caps.facts.items()
        if f.errno == "ENOSYS"
    } == {
        "rename_noreplace": (False, "ENOSYS"),
        "rename_exchange": (False, "ENOSYS"),
        "tmpfile_link": (None, "ENOSYS"),
        "fallocate": (False, "ENOSYS"),
        "punch_hole": (False, "ENOSYS"),
        "statx_btime": (None, "ENOSYS"),
    }


@pytest.mark.parametrize(
    ("stored", "granularity"),
    [
        pytest.param(MTIME_SET_NS, 1, id="ns"),
        pytest.param(1_700_000_001_123_456_000, 1_000, id="us"),
        pytest.param(1_700_000_001_000_000_000, 1_000_000_000, id="s"),
        pytest.param(1_700_000_000_000_000_000, 2_000_000_000, id="even-s"),
        pytest.param(MTIME_SET_NS + 5, None, id="no-step"),
    ],
)
def test_mtime_granularity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stored: int,
    granularity: int | None,
) -> None:
    """The step to which the set time rounds down to give the stored time. The
    filesystem stores `stored` in place of the set time."""
    utime = os.utime
    monkeypatch.setattr(os, "utime", lambda path, ns: utime(path, ns=(stored, stored)))
    caps = probe_capabilities(str(tmp_path), "xfs", {}, FakeClock())
    assert caps.mtime_granularity_ns == granularity


def test_mtime_granularity_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "utime", raises(errno.EPERM))
    caps = probe_capabilities(str(tmp_path), "xfs", {}, FakeClock())
    assert caps.mtime_granularity_ns is None


@pytest.mark.parametrize(
    ("fs_type", "options", "outcome", "fact"),
    [
        pytest.param("xfs", {}, None, (None, None, "judged only on NFS"), id="local"),
        pytest.param(
            "nfs4",
            {"vers": "4.1"},
            None,
            (False, None, "COPY needs NFSv4.2 (RFC 7862)"),
            id="v4.1",
        ),
        pytest.param(
            "nfs4",
            {"vers": "4.2"},
            None,
            (None, None, "no mountstats block for the mount"),
            id="v4.2-no-mountstats",
        ),
        pytest.param("nfs4", {"vers": "4.2"}, "copied", (True, None, None), id="v4.2"),
        pytest.param(
            "nfs4",
            {"vers": "4.2"},
            RequirementMissing("server-side copy not offloaded"),
            (False, None, "server-side copy not offloaded"),
            id="v4.2-not-offloaded",
        ),
        pytest.param(
            "nfs4",
            {"vers": "4.2"},
            IoError("write gave ENOSPC after 0 of 8388608 bytes"),
            (None, None, "write gave ENOSPC after 0 of 8388608 bytes"),
            id="v4.2-write-failed",
        ),
    ],
)
def test_copy_offload_needs_v42(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fs_type: str,
    options: dict[str, str],
    outcome: Exception | str | None,
    fact: tuple[bool | None, str | None, str | None],
) -> None:
    """Only an NFSv4.2 mount with a mountstats block runs the 8 MiB offload
    probe. A case with an `outcome` has the block."""
    probed: list[str] = []

    def probe_offload(dir: str) -> None:
        probed.append(dir)
        if isinstance(outcome, Exception):
            raise outcome

    monkeypatch.setattr(capabilities, "probe_offload", probe_offload)
    ops: dict[str, NfsOp] | None = None if outcome is None else {}
    monkeypatch.setattr(capabilities, "read_nfs_ops", lambda path: ops)
    caps = probe_capabilities(str(tmp_path), fs_type, options, FakeClock())
    got = caps.facts["copy_offload"]
    assert (got.supported, got.errno, got.note) == fact
    assert len(probed) == (outcome is not None)


def test_probe_dir_unwritable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "mkdir", raises(errno.EACCES))
    caps = probe_capabilities(str(tmp_path), "xfs", {}, FakeClock())
    note = "mkdir of the probe directory raised EACCES"
    assert caps.model_dump() == {
        "facts": {
            cap: {"supported": None, "errno": "EACCES", "note": note}
            for cap in get_args(Capability)
        },
        "mtime_granularity_ns": None,
        "probe_ns": 0,
        "left": None,
    }


def test_probe_cleanup_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(shutil, "rmtree", raises(errno.EBUSY))
    caps = probe_capabilities(str(tmp_path), "xfs", {}, FakeClock())
    [left] = tmp_path.iterdir()
    assert re.fullmatch(r"\.prism-cap-.+-[0-9]+-[0-9a-f]{8}", left.name)
    assert caps.left == str(left)
    assert capsys.readouterr().err == (
        f"prism: warning: capability probe left {left}; remove it by hand\n"
    )


@pytest.mark.parametrize(
    ("fs_type", "options", "notes"),
    [
        pytest.param(
            "nfs4",
            {"local_lock": "flock"},
            (None, None, "local to this client: local_lock=flock"),
            id="nfs-local-flock",
        ),
        pytest.param(
            "nfs4",
            {"nolock": ""},
            ("local to this client: nolock",) * 3,
            id="nfs-nolock",
        ),
        pytest.param(
            "lustre",
            {"localflock": ""},
            ("local to this client: localflock",) * 3,
            id="lustre-localflock",
        ),
        pytest.param(
            "lustre",
            {},
            ("local to this client: no flock option",) * 3,
            id="lustre-no-option",
        ),
        pytest.param("lustre", {"flock": ""}, (None,) * 3, id="lustre-flock"),
        pytest.param("xfs", {}, (None,) * 3, id="local"),
    ],
)
def test_lock_note_from_promised(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fs_type: str,
    options: dict[str, str],
    notes: tuple[str | None, ...],
) -> None:
    """A lock that held on this client notes the mount option that keeps it from
    excluding other clients, as the promise table reads it."""
    require(fcntl, "F_OFD_SETLK")
    caps = probe_capabilities(str(tmp_path), fs_type, options, FakeClock())
    locks = [caps.facts[c] for c in ("ofd_lock", "posix_lock", "flock")]
    assert [(f.supported, f.note) for f in locks] == [(True, n) for n in notes]


def test_probe_mounts_once_per_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Paths a and c sit on one mount and b on none this node resolves."""
    a, b, c = (str(tmp_path / n) for n in "abc")
    points = {os.path.realpath(a): "/mnt/x", os.path.realpath(c): "/mnt/x"}

    def mount_entry(mountinfo: str, path: str) -> MountEntry:
        return MountEntry(points[path], "xfs", "/dev/x", {})

    probed: list[str] = []
    x = Capabilities(facts={}, mtime_granularity_ns=1, probe_ns=1)

    def probe(dir: str, *args: Any) -> Capabilities:
        probed.append(dir)
        return x

    monkeypatch.setattr(prism_bench.storage.clientstats, "mount_entry", mount_entry)
    monkeypatch.setattr(capabilities, "probe_capabilities", probe)
    found = probe_mounts([a, b, c], FakeClock())
    assert probed == [a]
    assert found == [x, None, x]
    assert found[0] is found[2]
