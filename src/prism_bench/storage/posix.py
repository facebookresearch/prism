# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""POSIX file IO for data scenarios: opens in buffered or O_DIRECT mode, writes and
reads that loop until done, durability at the end of a write, the close of a write
that fails, the O_DIRECT probe, `target_info`, which describes a target's mount,
`walk_kept`, a walk that keeps what a failed listing returned, and
`raise_walk_error`, which keeps `os.walk` from skipping a listing error. O_DIRECT never
falls back to buffered IO, and a rejected direct op exits 3."""

import ctypes
import errno
import fcntl
import os
import re
import secrets
import socket
import sys
from collections.abc import Callable, Generator, Iterator
from types import TracebackType
from typing import BinaryIO, Literal, NamedTuple, NoReturn

from prism_bench.errors import (
    EnvUnsupportedError,
    ErrorKind,
    RequirementMissing,
)

# Scenarios import `IoError` from here.
from prism_bench.errors import IoError as IoError  # noqa: PLC0414
from prism_bench.hostfiles import host_listing, host_value
from prism_bench.record import TargetInfo
from prism_bench.storage.buffers import AlignedBuffer
from prism_bench.storage.cache import Durability, IoMode
from prism_bench.storage.faults import (
    Fault,
    classify,
    close_failed,
    close_fault,
    close_named,
    limit_or_io_error,
    raise_faults,
    read_whole_and_close,
    refusal_or_fault,
    storage_failed,
)

# Linux moves at most 0x7ffff000 bytes per write call (write(2), NOTES).
WRITE_CHUNK = 2**30

# include/uapi/linux/magic.h
TMPFS_MAGIC = 0x01021994

_libc = ctypes.CDLL(None, use_errno=True)


class DirectIOUnsupported(EnvUnsupportedError):
    """The target rejected an O_DIRECT open, write, or read, or serves O_DIRECT from
    the page cache. Kind `direct_io_unsupported`, exit 3, capability `direct_io`."""

    capability = "direct_io"

    def __init__(self, message: str) -> None:
        super().__init__(ErrorKind.DIRECT_IO_UNSUPPORTED, message)


def errno_name(err: OSError) -> str:
    """Return the errno name of `err`, such as `ENOENT`, or `str(err)` when its
    errno has no name. Raises nothing."""
    return errno.errorcode.get(err.errno or 0, str(err))


def _rejects_direct(fd: int, err: OSError) -> bool:
    # read(2) and write(2) give EINVAL for O_DIRECT when the target does not support
    # it or when the buffer address, length, or file offset is unaligned.
    return err.errno == errno.EINVAL and bool(
        fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT
    )


_DIRECT_CAUSE = (
    "the target rejects O_DIRECT or the buffer address, length, or offset is unaligned"
)


_OPEN_FLAGS = {
    "r": os.O_RDONLY,
    "w": os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
    "rewrite": os.O_WRONLY | os.O_CREAT,
}


def open_for(path: str, mode: Literal["r", "w", "rewrite"], io_mode: IoMode) -> int:
    """Open `path` with `os.open` and return the fd. Mode `"w"` creates or truncates
    it for writing, `"rewrite"` creates it or opens it for writing over the bytes it
    holds, with no `O_TRUNC`, `"r"` opens it read-only, `IoMode.DIRECT` adds
    `O_DIRECT`, and the fd never leaks into a child process. Raises `OSError`
    unmapped, because the caller knows what a failed open means."""
    flags = _OPEN_FLAGS[mode] | os.O_CLOEXEC
    if io_mode is IoMode.DIRECT:
        flags |= os.O_DIRECT
    return os.open(path, flags, 0o666)


def write_full(fd: int, view: memoryview) -> int:
    """Write all of `view` to `fd`, at most `WRITE_CHUNK` bytes per call, and return
    the bytes moved.

    `EINVAL` on an fd opened with `O_DIRECT` raises `DirectIOUnsupported` (kind
    `direct_io_unsupported`, exit 3). Any other `OSError`, or a write that moves 0
    bytes, raises `IoError` (kind `io_error`, exit 4). Both messages name the bytes
    this call moved and the length of `view`. A failed write is never retried
    without `O_DIRECT`.
    """
    moved = 0
    while moved < len(view):
        try:
            n = os.write(fd, view[moved : moved + WRITE_CHUNK])
        except OSError as err:
            if _rejects_direct(fd, err):
                raise DirectIOUnsupported(
                    f"O_DIRECT write gave EINVAL after {moved} of {len(view)} bytes: "
                    f"{_DIRECT_CAUSE}"
                ) from err
            raise IoError(
                f"write gave {errno_name(err)} after {moved} of {len(view)} bytes"
            ) from err
        if n == 0:
            raise IoError(f"write moved 0 bytes after {moved} of {len(view)} bytes")
        moved += n
    return moved


_FILLED = "prism_filled"
"""The attribute that `read_full` sets on an error that one of its calls raised:
the bytes that the calls before it read, which `filled_before` returns."""


def read_full(fd: int, view: memoryview) -> int:
    """Fill `view` from `fd` with `os.readv` until it is full or at end of file, and
    return the bytes read. An error that a call raises carries the bytes that the
    calls before it read into `view`, which `filled_before` returns.

    `EINVAL` on an fd opened with `O_DIRECT` raises `DirectIOUnsupported` (kind
    `direct_io_unsupported`, exit 3) naming the file, the bytes read, and the length
    of `view`. Any other `OSError` is raised unmapped.
    """
    got = 0
    try:
        while got < len(view):
            try:
                n = os.readv(fd, [view[got:]])
            except OSError as err:
                if _rejects_direct(fd, err):
                    path = os.readlink(f"/proc/self/fd/{fd}")
                    raise DirectIOUnsupported(
                        f"O_DIRECT read of {path} gave EINVAL after {got} of "
                        f"{len(view)} bytes: {_DIRECT_CAUSE}"
                    ) from err
                raise
            if n == 0:
                break
            got += n
    except BaseException as err:
        setattr(err, _FILLED, got)
        raise
    return got


def filled_before(err: BaseException) -> int:
    """Return the bytes that `read_full` read into its view before the call that
    raised `err`, or 0 for an error that no `read_full` raised."""
    filled: int = getattr(err, _FILLED, 0)
    return filled


def fd_path(fd: int) -> str:
    """Return the name of the file `fd` holds open, or `fd <n>` when it has none,
    as for an fd that is not open."""
    try:
        return os.readlink(f"/proc/self/fd/{fd}")
    except OSError:
        return f"fd {fd}"


class closing_on_error:
    """Close `fd` and re-raise when the body raises, and leave it open when the body
    returns, for the durability action or close that ends the write. The body's
    error is the one raised, unless the close fails too, when `close_failed` gives
    the error raised, an `IoError` that names the close."""

    # A class, not a contextlib.contextmanager generator, because it runs inside
    # timed spans, where it costs 0.2 us per use and a generator 0.8 us (measured,
    # CPython 3.12).
    __slots__ = ("fd",)

    def __init__(self, fd: int) -> None:
        self.fd = fd

    def __enter__(self) -> None:
        return None

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if kind is not None:
            shut = close_fault(self.fd, fd_path(self.fd))
            if shut is not None and value is not None:
                failed = close_failed(value, shut)
                if failed is not value:
                    raise failed


class buffered_writer:
    """The buffered file object `os.fdopen(fd, "wb", closefd=False)` gives for the
    writes of a `with` block to `path` through `fd`, which it leaves open for the
    durability action or close that ends the write. The block's end closes the
    file object, which flushes what the writes left in its buffer, before any
    close of `fd`, so no later flush writes to `fd` once it is closed or its
    number holds another file. A flush that fails is a storage fault of the
    write, `write of <path> raised <errno>`: after a block that returned it
    raises `IoError` (kind `io_error`, exit 4), and after a block that raised it
    joins the block's error by `close_failed`, so it never replaces it."""

    # A class, as `closing_on_error` is, since it runs inside timed spans.
    __slots__ = ("file", "path")

    def __init__(self, fd: int, path: str) -> None:
        self.file = os.fdopen(fd, "wb", closefd=False)
        self.path = path

    def __enter__(self) -> BinaryIO:
        return self.file

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            self.file.close()
        except OSError as err:
            fault = classify(err, "write", self.path)
        else:
            return
        if value is None:
            raise IoError(fault.text)
        failed = close_failed(value, fault)
        if failed is not value:
            raise failed


def apply_durability(fd: int, durability: Durability, path: str) -> None:
    """End a write to `path` through `fd`: fsync then close `fd` for `FSYNC`, close
    it for `CLOSE`, and leave it open for `NONE`, whose close the caller does
    outside the timed span. The fd is closed even when fsync fails. A failed fsync
    raises `IoError` (kind `io_error`, exit 4) as `fsync of <path> raised
    <errno>`, with a close that failed after it in its notes, and a failed close
    raises `IoError` as `close of <path> raised <errno>`."""
    if durability is Durability.NONE:
        return
    if durability is Durability.FSYNC:
        try:
            os.fsync(fd)
        except OSError as err:
            failed: BaseException = IoError(classify(err, "fsync", path).text)
            if (shut := close_fault(fd, path)) is not None:
                failed = close_failed(failed, shut)
            raise failed from err
    close_named(fd, path)


def close_deferred(fd: int) -> None:
    """Close `fd`, a deferred fd of a write, by `close_named`, naming its file,
    read before the close, since close(2) frees the fd even when it fails. An fd
    that is not open has no name, and its close fails with EBADF."""
    close_named(fd, fd_path(fd))


def write_whole(path: str, data: bytes) -> None:
    """Create or truncate `path`, write all of `data` to it by `write_full`, and
    close it by `apply_durability`. Raises the `OSError` of the `open` unmapped,
    and `IoError` (kind `io_error`, exit 4) naming a write or close that failed,
    a close after a failed write by `close_failed`."""
    fd = open_for(path, "w", IoMode.BUFFERED)
    with closing_on_error(fd):
        write_full(fd, memoryview(data))
    apply_durability(fd, Durability.CLOSE, path)


def read_existing(path: str) -> bytes | None:
    """Return every byte of `path`, read by `read_whole_and_close`, or None when its
    `open` raised ENOENT, so only a missing name reads as no file. Raises `IoError`
    (kind `io_error`, exit 4) naming any other fault of the `open` or read, with a
    close that failed after it in its notes, or naming a close that failed after
    the whole read."""
    got, shut = read_whole_and_close(path)
    if isinstance(got, Fault) and got.key == "open ENOENT":
        return None
    raise_faults(got if isinstance(got, Fault) else None, shut)
    assert not isinstance(got, Fault)
    return got


def _unlink_probe(dir: str, path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError as err:
        raise refusal_or_fault(err, "unlink", path, dir, "delete", left=path) from err


def _unlink_after(dir: str, path: str, err: BaseException) -> BaseException:
    """Remove the probe file `path` in `dir` after `err` ended the probe, and
    return the error to raise: `err`, or, when the delete fails,
    `storage_failed(err, ...)` with the words of `_unlink_probe`, since the probe
    checks that this process can delete its file."""
    try:
        _unlink_probe(dir, path)
    except IoError as failed:
        return storage_failed(err, failed.message)
    return err


def _fs_magic(path: str) -> int:
    # struct statfs starts with f_type, a long on Linux (statfs(2)); 32 longs hold
    # the whole struct on every architecture.
    buf = (ctypes.c_long * 32)()
    if _libc.statfs(os.fsencode(path), buf) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), path)
    return buf[0]


def probe_direct(dir: str) -> None:
    """Check that `dir` bypasses the page cache under O_DIRECT and lets this process
    create and delete a file: create `.prism-direct-probe-<host>-<pid>-<8 hex>`,
    write one aligned 4096-byte block to it with `O_DIRECT`, read it back with
    `O_DIRECT`, and unlink it. The name is unique to the call, so ranks on many
    nodes can probe one shared directory at once.

    A tmpfs `dir` raises `DirectIOUnsupported` (kind `direct_io_unsupported`, exit
    3) naming tmpfs, and so does `EINVAL` at the open, the write, or the read. Any
    other `OSError` at the create, the read, a close, or the unlink raises `IoError`
    (kind `io_error`, exit 4): at the open `target <dir> denies create: <errno name>`
    for an errno of `faults.REFUSALS` and `open of <path> raised <errno name>` for any
    other, `read of <path> raised <errno name>` at the read, `close of <path> raised
    <errno name>` at a close, and at the unlink `target <dir> denies delete: <errno
    name>` for a refusal and `unlink of <path> raised <errno name>` for any other,
    either followed by `, remove <path> by hand`. A close that fails after a write or
    read that raised makes it an `IoError` that names the close, so a rejected O_DIRECT
    op with a failed close behind it is a storage error, not `DirectIOUnsupported`. A
    probe file that is already gone at the unlink counts as deleted. The probe file
    is removed on every path except a failed unlink, which after an earlier error
    makes it an `IoError` that keeps its words and names the delete after them.

    An EMFILE or ENFILE at the create, read, close, or unlink maps to `ScenarioError`
    (kind `scenario_error`, exit 4) with the client limit words of `faults.classify`.
    At the unlink it is followed by `, remove <path> by hand` too.
    """
    name = f"{socket.gethostname()}-{os.getpid()}-{secrets.token_hex(4)}"
    path = os.path.join(dir, f".prism-direct-probe-{name}")
    try:
        fd = open_for(path, "w", IoMode.DIRECT)
    except OSError as err:
        if err.errno != errno.EINVAL:
            raise refusal_or_fault(err, "open", path, dir, "create") from err
        # Linux checks O_DIRECT support after O_CREAT has made the file
        # (fs/open.c, do_dentry_open), so a rejected open still leaves it behind.
        rejected = DirectIOUnsupported(
            f"target {dir} rejects O_DIRECT: open gave EINVAL"
        )
        rejected.__cause__ = err
        raise _unlink_after(dir, path, rejected)
    block = AlignedBuffer(4096).view
    try:
        with closing_on_error(fd):
            # tmpfs keeps every page in the page cache, and a kernel whose
            # shmem_file_open sets FMODE_CAN_ODIRECT (mm/shmem.c) accepts O_DIRECT
            # and serves it from there, as 6.16 does (measured).
            if _fs_magic(dir) == TMPFS_MAGIC:
                raise DirectIOUnsupported(
                    f"target {dir} is tmpfs, which serves O_DIRECT from the page cache"
                )
            write_full(fd, block)
        apply_durability(fd, Durability.CLOSE, path)
        fd = open_for(path, "r", IoMode.DIRECT)
        with closing_on_error(fd):
            try:
                read_full(fd, block)
            except OSError as err:
                raise IoError(classify(err, "read", path).text) from err
        apply_durability(fd, Durability.CLOSE, path)
    except BaseException as err:  # noqa: BLE001, raised after the probe file goes
        raise _unlink_after(dir, path, err)
    _unlink_probe(dir, path)


def direct_io_supported(dir: str) -> bool:
    """Return whether `dir` accepts O_DIRECT, by running `probe_direct`, so False
    only for its `DirectIOUnsupported`. Raises its `IoError` (kind `io_error`, exit
    4), as when `dir` denies the create or the delete or a close fails, and `IoError`
    with the message `target <dir> probe gave <errno name>` for an `OSError` that
    `probe_direct` raises unmapped, as from its statfs.

    The probe's client limit errors pass through, and an unmapped EMFILE or ENFILE
    becomes a client limit `ScenarioError` (kind `scenario_error`, exit 4).
    """
    try:
        probe_direct(dir)
    except DirectIOUnsupported:
        return False
    except OSError as err:
        raise limit_or_io_error(
            err,
            "open",
            err.filename or dir,
            f"target {dir} probe gave {errno_name(err)}",
        ) from err
    return True


class MountEntry(NamedTuple):
    """The mount point, filesystem type, source, and merged options of one mountinfo
    line."""

    mount_point: str
    fs_type: str
    source: str
    options: dict[str, str]


def unescape(field: str) -> str:
    """Return the mountinfo field `field` with its octal escapes decoded. Raises
    nothing."""
    # The kernel writes space, tab, newline, and backslash in a mountinfo field as
    # octal escapes such as \040 (fs/proc_namespace.c, mangle).
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), field)


def parse_options(field: str) -> dict[str, str]:
    """Return the comma-separated options of the mountinfo field `field` by name,
    each with its value after `=`, or `""` for an option without one. Raises
    nothing."""
    return {
        key: value for key, _, value in (o.partition("=") for o in field.split(","))
    }


def _mount_id(path: str) -> int:
    # libc's open rather than os.open: this lookup is no file IO, and the unit
    # tests' fake storage replaces this module's os to see every file op.
    fd = _libc.open(os.fsencode(path), os.O_PATH | os.O_CLOEXEC)
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), path)
    try:
        fdinfo = host_value(f"/proc/self/fdinfo/{fd}")
    finally:
        _libc.close(fd)
    # proc_pid_fdinfo(5): "mnt_id:" holds the ID of the mount the fd is on, since
    # Linux 3.15.
    fields = (line.partition(":") for line in fdinfo.splitlines())
    found = next((int(value) for key, _, value in fields if key == "mnt_id"), None)
    if found is None:
        raise RequirementMissing(
            f"finding the mount of {path} needs the mnt_id line of /proc/self/fdinfo, "
            "which Linux 3.15 and later print; run on a newer kernel"
        )
    return found


def mount_entry(mountinfo: str, path: str) -> MountEntry:
    """Return the entry of `mountinfo`, the text of `/proc/self/mountinfo`, for the
    mount that holds `path`: the line whose mount ID, its first field, is the
    `mnt_id` of an `O_PATH` fd of `path`.

    A mount point prefix would not do: when a mount covers a parent mount, the
    parent's child mounts stay listed, though `path` no longer reaches them. Octal
    escapes are decoded. `options` holds the per-mount options and then the super
    options, so a key in both takes the super value, and a valueless option such as
    `relatime` maps to `""`. Raises `OSError` unmapped when `path` cannot be
    opened, `KeyError` when no line has the ID, as when the mount table changed
    after `mountinfo` was read, and `RequirementMissing` (exit 3) when the
    kernel's fdinfo has no `mnt_id` line.
    """
    mnt_id = _mount_id(path)
    for line in mountinfo.splitlines():
        # proc_pid_mountinfo(5): the optional fields end at a lone "-", followed by
        # the filesystem type, the source, and the super options.
        fields = [unescape(f) for f in line.split()]
        if int(fields[0]) == mnt_id:
            sep = fields.index("-", 6)
            fs_type, source, super_options = fields[sep + 1 : sep + 4]
            options = {**parse_options(fields[5]), **parse_options(super_options)}
            return MountEntry(fields[4], fs_type, source, options)
    raise KeyError(f"mount {mnt_id} of {path} is not in mountinfo")


MOUNTINFO = "/proc/self/mountinfo"
"""Where Linux lists this process's mounts (proc_pid_mountinfo(5)), which
`target_info`, the runner, `prism selfcheck`, and the scenarios read to find a
target's mount. macOS and FreeBSD have no such file."""


def require_mountinfo(command: str) -> None:
    """Raise `RequirementMissing` (kind `missing_dependency`, exit 3) unless this
    host is Linux and can read `MOUNTINFO`, with a message that names `command`,
    such as `run`, this host's `sys.platform`, and the file. `prism run`, `prism
    selfcheck`, and `prism env --target` call it before any rank connects or any
    file is written, so off Linux they stop there and never deep in a run."""
    if sys.platform.startswith("linux") and os.access(MOUNTINFO, os.R_OK):
        return
    raise RequirementMissing(
        f"prism {command} needs Linux mount information from {MOUNTINFO}, which "
        f"this {sys.platform} host cannot read; run it on a Linux host, such as a "
        "cluster node through prism remote"
    )


def known_target(path: str, path_template: str, mount: MountEntry) -> TargetInfo:
    """Return the record's `target` block for the directory `path` on `mount`, its
    `mount_entry`, without the direct-IO probe, so `direct_io_supported` is None.
    `block_size` is statvfs `f_bsize`. Raises `IoError` (kind `io_error`, exit 4)
    as `cannot describe target <path>: <errno name>` when statvfs fails.

    An EMFILE or ENFILE from statvfs instead raises the client limit `ScenarioError`
    (kind `scenario_error`, exit 4).
    """
    try:
        block_size = os.statvfs(path).f_bsize
    except OSError as err:
        raise limit_or_io_error(
            err, "statvfs", path, f"cannot describe target {path}: {errno_name(err)}"
        ) from err
    return TargetInfo(
        path_template=path_template,
        path=path,
        fs_type=mount.fs_type,
        block_size=block_size,
        direct_io_supported=None,
        mount_source=mount.source,
        mount_options=mount.options,
    )


def target_info(path: str, path_template: str | None = None) -> TargetInfo:
    """Return `known_target` of the directory `path`, with `path_template`
    defaulting to `path` and the mount `mount_entry` of `/proc/self/mountinfo`, and
    `direct_io_supported` from `direct_io_supported`, which creates and deletes one
    file in `path`. Raises `IoError` (kind `io_error`, exit 4) when the mount lookup
    or statvfs of `path` fails, with the message `cannot describe target <path>:
    <errno name>`, and when the probe fails.

    An EMFILE or ENFILE at mount lookup or statvfs instead raises the client limit
    `ScenarioError` (kind `scenario_error`, exit 4), and the probe's client limit
    error passes through.
    """
    try:
        mount = mount_entry(host_listing(MOUNTINFO), os.path.realpath(path))
        info = known_target(
            path, path if path_template is None else path_template, mount
        )
    except OSError as err:
        raise limit_or_io_error(
            err,
            "open",
            err.filename or path,
            f"cannot describe target {path}: {errno_name(err)}",
        ) from err
    return info.model_copy(update={"direct_io_supported": direct_io_supported(path)})


def free_bytes(path: str) -> int:
    """Return the bytes an unprivileged process may still write to the filesystem
    holding `path`, statvfs `f_bavail * f_frsize`."""
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def walk_kept(
    root: str, onerror: Callable[[OSError], object]
) -> Iterator[tuple[str, list[str], list[str], list[tuple[str, OSError]]]]:
    """Walk `root` top-down as `os.walk(root, onerror=onerror)` does, yielding each
    directory with the names of its subdirectories, of its other entries, and of
    the entries whose type a `stat` could not read, each with that error, and
    going into each subdirectory left in the first list that is not a symlink. A
    listing that fails partway still yields the entries it returned before the
    error, which `os.walk` drops (Lib/os.py), and passes its error to `onerror`
    only after the caller judged them, so a check never loses an entry it was
    shown, also to an `onerror` that raises. `os.walk` files an entry whose type
    it cannot read as a non-directory, so a check would judge a directory as a
    file. Here it is neither."""
    try:
        listing = os.scandir(root)
    except OSError as err:
        onerror(err)
        return
    dirs: list[str] = []
    names: list[str] = []
    untyped: list[tuple[str, OSError]] = []
    failed = None
    with listing:
        try:
            for entry in listing:
                try:
                    is_dir = entry.is_dir()
                except OSError as err:
                    untyped.append((entry.name, err))
                    continue
                (dirs if is_dir else names).append(entry.name)
        except OSError as err:
            failed = err
    yield root, dirs, names, untyped
    if failed is not None:
        onerror(failed)
    for name in dirs:
        if not os.path.islink(path := os.path.join(root, name)):
            yield from walk_kept(path, onerror)


def close_walk(walk: Generator[str, None, None]) -> None:
    """Close `walk`, a generator that walks a directory tree, which closes each
    listing it holds open, as its `with os.scandir(...)` blocks end. `os.scandir`
    closes a listing without raising (Modules/posixmodule.c,
    ScandirIterator_closedir)."""
    walk.close()


def raise_walk_error(err: OSError) -> NoReturn:
    """Raise `err`. As the `onerror` of `os.walk`, it ends the walk at a directory
    that cannot be listed, which the default `onerror=None` skips (os.walk docs), so
    a storage error does not shorten the walk's result."""
    raise err
