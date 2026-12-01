# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Capability facts: whether a target offers each of 15 filesystem features, from
the calls of each feature in a probe directory under the target, with the errno
behind each no, and the resolution at which the target stores a modification time.
`prism env --target` prints them, and the runner records them per node and mount."""

import ctypes
import errno
import fcntl
import os
import secrets
import shutil
import socket
import struct
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import get_args

from prism_bench.clock import Clock
from prism_bench.errors import RequirementMissing, ScenarioError
from prism_bench.record import Capabilities, Capability, CapabilityFact, Property
from prism_bench.scenarios.workflow import FICLONE, probe_offload
from prism_bench.storage.clientstats import mount_holding, read_nfs_ops, root_listing
from prism_bench.storage.faults import close_named
from prism_bench.storage.posix import (
    DirectIOUnsupported,
    IoError,
    closing_on_error,
    errno_name,
    probe_direct,
)

_libc = ctypes.CDLL(None, use_errno=True)
# include/uapi/linux/fcntl.h, include/uapi/linux/falloc.h, include/uapi/linux/stat.h
_AT_FDCWD, _AT_SYMLINK_FOLLOW = -100, 0x400
RENAME_NOREPLACE, _RENAME_EXCHANGE = 1, 2
_FALLOC_FL_KEEP_SIZE, _FALLOC_FL_PUNCH_HOLE = 0x01, 0x02
_STATX_BTIME = 0x800

MTIME_SET_NS = 1_700_000_001_123_456_789
"""The modification time the granularity probe sets, with a nonzero digit at every
power of ten from 1 ns to 1 s."""
MTIME_STEPS_NS = (*(10**k for k in range(10)), 2 * 10**9)
"""The resolutions the granularity probe tries, finest first: each power of ten
from 1 ns to 1 s, then FAT's whole even seconds."""


def _call(name: str, *args: object) -> None:
    """Call the C library's `name` with `args`, and raise `OSError` with its errno
    when it returns nonzero, or with `ENOSYS` when the C library lacks it, as glibc
    before 2.28 lacks `renameat2` and `statx`."""
    fn = getattr(_libc, name, None)
    if fn is None:
        raise OSError(errno.ENOSYS, f"{name} is not in this C library")
    if fn(*args):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def renameat2(src: str, dst: str, flags: int) -> None:
    """Rename `src` to `dst` with `renameat2` and `flags`, where `RENAME_NOREPLACE`
    fails with `FileExistsError` when `dst` exists. Raises `OSError` naming both
    paths on any failure, as `os.rename` does."""
    try:
        _call(
            "renameat2", _AT_FDCWD, os.fsencode(src), _AT_FDCWD, os.fsencode(dst), flags
        )
    except OSError as err:
        raise OSError(err.errno, err.strerror, src, None, dst) from None


def _write(path: str, data: bytes) -> str:
    Path(path).write_bytes(data)
    return path


def _contents(*paths: str) -> list[bytes | None]:
    """Return the bytes of each file of `paths`, None for a missing one."""
    return [Path(p).read_bytes() if os.path.exists(p) else None for p in paths]


def _rename_noreplace(d: str) -> CapabilityFact | None:
    a, b, c = _write(f"{d}/noreplace-a", b"a"), f"{d}/noreplace-b", f"{d}/noreplace-c"
    _write(c, b"c")
    renameat2(a, b, RENAME_NOREPLACE)
    try:
        renameat2(c, b, RENAME_NOREPLACE)
    except FileExistsError:
        if _contents(b) == [b"a"]:
            return None
    return CapabilityFact(supported=False, note="replaced an existing name")


def _rename_exchange(d: str) -> CapabilityFact | None:
    a, b = _write(f"{d}/exchange-a", b"a"), _write(f"{d}/exchange-b", b"b")
    renameat2(a, b, _RENAME_EXCHANGE)
    if _contents(a, b) == [b"b", b"a"]:
        return None
    return CapabilityFact(supported=False, note="names did not swap")


def _tmpfile_link(d: str) -> CapabilityFact | None:
    path = f"{d}/tmpfile"
    fd = os.open(d, os.O_TMPFILE | os.O_WRONLY, 0o600)
    with closing_on_error(fd):
        os.write(fd, b"tmpf")
        # open(2), O_TMPFILE: linkat of /proc/self/fd/N with AT_SYMLINK_FOLLOW gives
        # the file a name. os.link calls link(2), which does not follow it.
        proc, name = f"/proc/self/fd/{fd}".encode(), os.fsencode(path)
        _call("linkat", _AT_FDCWD, proc, _AT_FDCWD, name, _AT_SYMLINK_FOLLOW)
    close_named(fd, path)
    if Path(path).read_bytes() == b"tmpf":
        return None
    return CapabilityFact(supported=False, note="name lacks the written bytes")


def _copy_file_range(d: str) -> CapabilityFact | None:
    if not hasattr(os, "copy_file_range"):
        return CapabilityFact(supported=False, note="not in this Python build")
    data = bytes(range(256)) * 16
    src, dst = _write(f"{d}/range-src", data), f"{d}/range-dst"
    with open(src, "rb") as s, open(dst, "wb") as t:
        os.copy_file_range(s.fileno(), t.fileno(), 4096)
    if Path(dst).read_bytes() == data:
        return None
    return CapabilityFact(supported=False, note="did not copy the 4096 bytes")


def _copy_offload(fs_type: str, options: Mapping[str, str], d: str) -> CapabilityFact:
    if fs_type not in ("nfs", "nfs4"):
        return CapabilityFact(supported=None, note="judged only on NFS")
    if options.get("vers") != "4.2":
        return CapabilityFact(supported=False, note="COPY needs NFSv4.2 (RFC 7862)")
    if read_nfs_ops(d) is None:
        return CapabilityFact(supported=None, note="no mountstats block for the mount")
    try:
        probe_offload(d)
    except RequirementMissing as err:
        return CapabilityFact(supported=False, note=err.message)
    except IoError as err:
        return CapabilityFact(supported=None, note=err.message)
    return CapabilityFact(supported=True)


def _reflink(d: str) -> None:
    src = _write(f"{d}/reflink-src", bytes(4096))
    with open(src, "rb") as s, open(f"{d}/reflink-dst", "wb") as t:
        fcntl.ioctl(t.fileno(), FICLONE, s.fileno())


def _ofd_lock(d: str) -> CapabilityFact | None:
    if not hasattr(fcntl, "F_OFD_SETLK"):
        return CapabilityFact(
            supported=False, note="F_OFD_SETLK not in this Python build"
        )
    with open(f"{d}/ofd-lock", "wb") as f:
        for kind in (fcntl.F_WRLCK, fcntl.F_UNLCK):
            # struct flock over the whole file, with l_pid 0 as fcntl(2) requires of
            # an open file description lock.
            whole = struct.pack("hhqqi", kind, os.SEEK_SET, 0, 0, 0)
            fcntl.fcntl(f, fcntl.F_OFD_SETLK, whole)
    return None


def _lock_twice(lock: Callable[[int, int], object], d: str) -> None:
    with open(f"{d}/lock", "wb") as f:
        lock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock(f.fileno(), fcntl.LOCK_UN)


def _user_xattr(d: str) -> CapabilityFact | None:
    p = _write(f"{d}/xattr", b"")
    os.setxattr(p, "user.prism.probe", b"1")
    value = os.getxattr(p, "user.prism.probe")
    os.removexattr(p, "user.prism.probe")
    if value == b"1":
        return None
    return CapabilityFact(supported=False, note="value did not read back")


def _fallocate(mode: int, before: bytes, after: bytes, d: str) -> CapabilityFact | None:
    """Run `fallocate` with `mode` over the first 4096 bytes of a file that holds
    `before`, and judge it by whether the file then holds `after`."""
    # The libc call, not posix_fallocate, which glibc emulates by writing
    # (posix_fallocate(3)).
    with open(_write(f"{d}/fallocate-{mode}", before), "rb+") as f:
        _call("fallocate", f.fileno(), mode, ctypes.c_long(0), ctypes.c_long(4096))
        if f.read() == after:
            return None
    return CapabilityFact(supported=False, note="file did not read back as expected")


def _seek_hole(d: str) -> CapabilityFact | None:
    with open(f"{d}/sparse", "wb") as f:
        os.pwrite(f.fileno(), bytes(4096), 2**20)
        if os.lseek(f.fileno(), 0, os.SEEK_HOLE) == 0:
            return None
    # lseek(2): a filesystem without hole support reports the whole file as data.
    return CapabilityFact(supported=False, note="reports one data extent")


def _statx_btime(d: str) -> CapabilityFact | None:
    buf = ctypes.create_string_buffer(256)
    path = os.fsencode(_write(f"{d}/statx", b""))
    _call("statx", _AT_FDCWD, path, 0, _STATX_BTIME, buf)
    # stx_mask, the first field of struct statx, says which fields were filled.
    if struct.unpack_from("I", buf)[0] & _STATX_BTIME:
        return None
    return CapabilityFact(supported=False)


def _direct_io(d: str) -> CapabilityFact | None:
    try:
        probe_direct(d)
    except DirectIOUnsupported as err:
        if isinstance(err.__cause__, OSError):
            return CapabilityFact(supported=False, errno=errno_name(err.__cause__))
        return CapabilityFact(
            supported=False, note="tmpfs serves O_DIRECT from the page cache"
        )
    except ScenarioError as err:
        return CapabilityFact(supported=None, note=err.message)
    return None


def _fact(
    probe: Callable[[str], CapabilityFact | None], d: str, unsupported: Collection[int]
) -> CapabilityFact:
    try:
        fact = probe(d)
    except OSError as err:
        no = err.errno in unsupported
        return CapabilityFact(supported=False if no else None, errno=errno_name(err))
    except IoError as err:
        return CapabilityFact(supported=None, note=err.message)
    return CapabilityFact(supported=True) if fact is None else fact


def _lock_note(cap: Capability, fs_type: str, options: Mapping[str, str]) -> str | None:
    """Return why a lock of `cap` that this client took may not exclude another
    client's, naming the mount option that `coord.promised` reads as taking the
    lock's exclusion away, or None when the mount keeps it or its class never
    promised it."""
    # Imported here: coord imports the runner, which imports this module.
    from prism_bench.scenarios.coord import PROMISES, mount_class, promised

    prop: Property = "flock_exclusion" if cap == "flock" else "fcntl_exclusion"
    cls = mount_class(fs_type)
    if prop not in PROMISES[cls] or promised(prop, fs_type, options):
        return None
    if cls == "lustre":
        return "local to this client: " + (
            "localflock" if "localflock" in options else "no flock option"
        )
    if "nolock" in options:
        return "local to this client: nolock"
    return f"local to this client: local_lock={options['local_lock']}"


def _mtime_granularity(d: str) -> int | None:
    path = _write(f"{d}/mtime", b"")
    os.utime(path, ns=(MTIME_SET_NS, MTIME_SET_NS))
    stored = os.stat(path).st_mtime_ns
    steps = (g for g in MTIME_STEPS_NS if stored == MTIME_SET_NS - MTIME_SET_NS % g)
    return next(steps, None)


def probe_capabilities(
    dir: str, fs_type: str, options: Mapping[str, str], clock: Clock
) -> Capabilities:
    """Probe each `Capability` of the directory `dir` on a mount of `fs_type` with
    the mountinfo `options`, and the resolution at which it stores a modification
    time, in a new directory `.prism-cap-<host>-<pid>-<8 hex>` under `dir`, and
    return the facts with the `clock` time the probes took.

    Each probe makes the calls of its feature on files of its own and checks what
    they left, such as the bytes a copy wrote. An errno that a call gives on a
    filesystem without the feature, such as `EOPNOTSUPP`, makes the fact False,
    while any other errno makes it None. `copy_offload` is judged only on NFS, and
    copies an 8 MiB file only on NFSv4.2. A lock fact that held on this client
    carries a note when the mount option makes the lock local to it. The
    resolution is the step of `MTIME_STEPS_NS` to which the set time rounds down
    to give the stored time, else None. When the probe directory cannot be made,
    every fact is None with that errno. The directory is removed on every path,
    and when that fails `left` names it and a warning goes to stderr. Raises
    nothing for a failed call."""
    start = clock.now_ns()
    name = f"{socket.gethostname()}-{os.getpid()}-{secrets.token_hex(4)}"
    d = os.path.join(dir, f".prism-cap-{name}")
    try:
        os.mkdir(d)
    except OSError as err:
        note = f"mkdir of the probe directory raised {errno_name(err)}"
        fact = CapabilityFact(supported=None, errno=errno_name(err), note=note)
        return Capabilities(
            facts=dict.fromkeys(get_args(Capability), fact),
            mtime_granularity_ns=None,
            probe_ns=clock.now_ns() - start,
        )
    no_lock = {errno.EINVAL, errno.ENOLCK, errno.EOPNOTSUPP, errno.ENOSYS}
    no_space_call = {errno.EOPNOTSUPP, errno.ENOSYS}
    punch = _FALLOC_FL_PUNCH_HOLE | _FALLOC_FL_KEEP_SIZE
    probes: dict[
        Capability, tuple[Callable[[str], CapabilityFact | None], Collection[int]]
    ] = {
        "rename_noreplace": (
            _rename_noreplace,
            {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP},
        ),
        "rename_exchange": (
            _rename_exchange,
            {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP},
        ),
        "tmpfile_link": (_tmpfile_link, {errno.EOPNOTSUPP, errno.EISDIR, errno.EINVAL}),
        "copy_file_range": (
            _copy_file_range,
            {errno.EXDEV, errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL},
        ),
        "copy_offload": (partial(_copy_offload, fs_type, options), ()),
        "reflink": (
            _reflink,
            {errno.EOPNOTSUPP, errno.EXDEV, errno.EINVAL, errno.ENOTTY},
        ),
        "ofd_lock": (_ofd_lock, no_lock),
        "posix_lock": (partial(_lock_twice, fcntl.lockf), no_lock),
        "flock": (partial(_lock_twice, fcntl.flock), no_lock),
        "user_xattr": (_user_xattr, {errno.EOPNOTSUPP}),
        "fallocate": (partial(_fallocate, 0, b"", bytes(4096)), no_space_call),
        "punch_hole": (
            partial(_fallocate, punch, b"\xa5" * 8192, bytes(4096) + b"\xa5" * 4096),
            no_space_call,
        ),
        "seek_hole": (_seek_hole, {errno.EINVAL, errno.ENXIO}),
        "statx_btime": (_statx_btime, ()),
        "direct_io": (_direct_io, ()),
    }
    left = None
    try:
        facts = {cap: _fact(probe, d, no) for cap, (probe, no) in probes.items()}
        for cap in ("ofd_lock", "posix_lock", "flock"):
            if facts[cap].supported:
                local = _lock_note(cap, fs_type, options)
                facts[cap] = CapabilityFact(supported=True, note=local)
        try:
            granularity = _mtime_granularity(d)
        except OSError:
            granularity = None
    finally:
        try:
            shutil.rmtree(d)
        except OSError:
            left = d
            print(
                f"prism: warning: capability probe left {d}; remove it by hand",
                file=sys.stderr,
            )
    return Capabilities(
        facts=facts,
        mtime_granularity_ns=granularity,
        probe_ns=clock.now_ns() - start,
        left=left,
    )


def probe_mounts(paths: Sequence[str], clock: Clock) -> list[Capabilities | None]:
    """Return `probe_capabilities` of the mount holding each of `paths`, as
    `clientstats.mount_holding` finds it, None for a path whose mount this node
    cannot resolve. Each distinct mount is probed once, in the first of `paths` on
    it, and the other paths on it share that result. An unreadable mountinfo
    resolves no path."""
    mountinfo = root_listing("proc/self/mountinfo")
    mounts = [mount_holding(mountinfo, p) for p in paths]
    probed: dict[str, Capabilities] = {}
    for path, mount in zip(paths, mounts, strict=True):
        if mount is not None and mount.mount_point not in probed:
            probed[mount.mount_point] = probe_capabilities(
                path, mount.fs_type, mount.options, clock
            )
    return [None if m is None else probed[m.mount_point] for m in mounts]
