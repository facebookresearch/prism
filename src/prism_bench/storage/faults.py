# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Storage errors that a reader meets during a check, named by syscall and errno.
The read helpers return a `Fault` instead of raising, and `FaultTally` counts each
by name and keeps the first of each name as a witness, so a check records the error
as its own outcome and keeps every check it judged before. `HeldFd` is an fd held
across ops, which an op drops after a storage error so the next op opens it again.
`close_fault` closes a reader's fd and names a close that fails as a `Fault`,
`read_and_close` runs one read between an `open` and that close,
`read_fd_and_close` one read of an fd that the caller holds, `close_after`
closes the fds a caller holds when an error ends its work,
`close_failed` turns the error that ended an op, with a failed close behind
it, into the storage error that names both, `close_named` raises a close's
`Fault` alone, and `cleaning_up` keeps a block's error when its cleanup fails.
`pread_at` and `pwrite_full` finish a positional read or write that a call cut
short, and `pread_full`, the loop under `pread_at`, raises as `os.pread` does.
`exists_listed` and `retry_listed` find a name that another node just
created, which a stat on an NFS client can miss, and `rmtree_counting` removes a
tree and counts the storage errors it meets.

A reader keeps three things apart until it applies its policy: the bytes a read
returned, which it always judges, the `Fault` of a lookup, `open`, or read,
which is evidence about the name or the data, as an ENOENT of an `open` shows
the name absent, and the `Fault` of a close, a storage error of the op that
fails the timed op it belongs to, counts as its own `close <errno>`, and is
never evidence that a name is missing or a read unread. No errno a check expects
of a lookup or read excuses it, so it fails the run in every scenario, ESTALE
included, except that `agent.session` counts a close's ESTALE as a `no_estale`
violation, as docs/metrics.md says. The rule covers the fds
that PRISM opens and closes, a file object that it wraps around one with
`closefd=False` included. Python's `os.scandir` and `os.listdir` drop the error of
the `closedir` that ends a listing, and a file that a library or child process
opens itself, as `torch.load` of a path, DCP's shard streams, SQLite, git, conda,
and fio do, closes where PRISM cannot name the close."""

import errno
import hashlib
import os
import shutil
import sqlite3
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, NamedTuple, TypeGuard, TypeVar, cast

from prism_bench.errors import (
    ErrorKind,
    IoError,
    PrismError,
    ScenarioError,
    StepFailed,
    chain_notes,
    error_chain,
    error_words,
    fd_exhaustion,
)

T = TypeVar("T")

Syscall = Literal[
    "stat",
    "statvfs",
    "lstat",
    "open",
    "read",
    "fstat",
    "fadvise",
    "pread",
    "listdir",
    "pwrite",
    "write",
    "fsync",
    "syncfs",
    "mmap",
    "mincore",
    "close",
    "unlink",
    "mkdir",
    "rmdir",
    "flock",
    "fcntl",
    "ioctl",
]

REFUSALS = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})
"""The errnos by which a target refuses this process a call: no permission, an
operation not permitted, and a read-only filesystem."""


RESIDUE = "pread RESIDUE"
"""The `faults` key of a `coord.lock` check that counts the ops whose `pread` of
the owner slot found a value that a failed clear may have left there, which the
check judges as no event. It counts unjudged lock observations, not storage
errors, so `fault_counts` leaves it out and `unjudged_text` names it."""

SHORT_WRITE = "SHORT_WRITE"
"""The name a `Fault` gives, in place of an errno, to a `pwrite` that returned 0
without an error while bytes were left to write. A write to a regular file moves
fewer bytes than it was given when the file system runs out of room, when the
file reaches the process's `RLIMIT_FSIZE` (setrlimit(2)), or when a signal
interrupts it (write(2)), and the caller writes the rest with another call, so a
call that moves none makes no progress."""


class Fault(NamedTuple):
    """One storage error a reader met: the `syscall` that raised it, the errno's
    symbolic name such as `ESTALE`, or `SHORT_WRITE`, and the `path` it named."""

    syscall: Syscall
    errno: str
    path: str

    @property
    def key(self) -> str:
        """The tally key, `<syscall> <errno>`, such as `stat ESTALE`."""
        return f"{self.syscall} {self.errno}"

    @property
    def text(self) -> str:
        """The fault in words, `<syscall> of <path> raised <errno>`, or `<syscall>
        of <path> moved no bytes` for `SHORT_WRITE`."""
        if self.errno == SHORT_WRITE:
            return f"{self.syscall} of {self.path} moved no bytes"
        return f"{self.syscall} of {self.path} raised {self.errno}"


_PATH_CALLS: frozenset[Syscall] = frozenset(
    {"stat", "lstat", "statvfs", "open", "listdir", "unlink", "rmdir"}
)


def missing(got: object) -> TypeGuard[Fault]:
    """Return whether a path lookup failed with ENOENT. ENOENT from a call on
    an open fd is a storage fault and does not show that a name is missing."""
    return (
        isinstance(got, Fault) and got.errno == "ENOENT" and got.syscall in _PATH_CALLS
    )


def _fd_exhaustion_error(
    err: OSError, syscall: Syscall, path: str | Path, suffix: str = ""
) -> ScenarioError | None:
    """Return `classify`'s `ScenarioError` for `err` on EMFILE or ENFILE, or None."""
    if (spent := fd_exhaustion(err)) is None:
        return None
    error = ScenarioError(
        ErrorKind.SCENARIO_ERROR, f"{syscall} of {path} raised {spent}{suffix}"
    )
    error.__cause__ = err
    return error


def limit_or_io_error(
    err: OSError, syscall: Syscall, path: str | Path, words: str
) -> ScenarioError:
    """Return `_fd_exhaustion_error` of `err`, or `IoError(words)`
    for any other errno."""
    return _fd_exhaustion_error(err, syscall, path) or IoError(words)


def refusal_or_fault(
    err: OSError,
    syscall: Syscall,
    path: str | Path,
    target: str | Path,
    verb: Literal["create", "delete"],
    left: str | Path | None = None,
) -> ScenarioError:
    """Return the error of `err`, raised by `syscall` on `path`.
    For EMFILE or ENFILE, return the client limit `ScenarioError` of `classify`.
    For an errno in `REFUSALS`, return `IoError` with the message
    `target <target> denies <verb>: <errno name>`. Otherwise, return `IoError`
    with the `Fault` text of `classify`. With `left`, each message ends
    `, remove <left> by hand`."""
    suffix = f", remove {left} by hand" if left is not None else ""
    if (exhausted := _fd_exhaustion_error(err, syscall, path, suffix)) is not None:
        return exhausted
    if err.errno in REFUSALS:
        return IoError(
            f"target {target} denies {verb}: {errno.errorcode[err.errno]}" + suffix
        )
    return IoError(classify(err, syscall, path).text + suffix)


def classify(err: OSError, syscall: Syscall, path: str | Path) -> Fault:
    """Return `err`, raised by `syscall` on `path`, as a `Fault`. An errno with no
    symbolic name is `errno <n>`. An EMFILE or ENFILE is no storage fault, since
    the client ran out of file descriptors, so it raises `ScenarioError` (kind
    `scenario_error`, exit 4) with the words of `errors.fd_exhaustion`."""
    if (exhausted := _fd_exhaustion_error(err, syscall, path)) is not None:
        raise exhausted
    code = err.errno or 0
    return Fault(syscall, errno.errorcode.get(code, f"errno {code}"), str(path))


def stat_size(path: str | Path) -> int | Fault:
    """Return the size `os.stat` reports for `path`, or its `Fault`."""
    try:
        return os.stat(path).st_size
    except OSError as err:
        return classify(err, "stat", path)


def open_fd(path: str | Path, flags: int = os.O_RDONLY) -> int | Fault:
    """Return an fd of `path` opened with `flags`, read-only unless they say
    otherwise, which the caller closes, or its `Fault`."""
    try:
        return os.open(path, flags)
    except OSError as err:
        return classify(err, "open", path)


def _listed(path: str) -> bool:
    """Return whether a listing of the directory that holds `path` names it. When
    that directory raises ENOENT, it first asks the same of the directory, so it
    lists each missing directory from the deepest one this node can list. A
    listing that fails answers whether it returned the name before its error.

    An NFS client can answer a lookup of a name that another node just created
    from a cached negative entry until it sees the directory's change attribute or
    mtime change, for up to `acdirmax` (nfs(5), "Directory entry caching"). A
    listing drops that entry in two ways, read from fs/nfs/dir.c of Linux and not
    yet checked on an NFS mount: the open of the directory forces a GETATTR under
    close-to-open, which bumps the directory's cache change attribute when it
    changed (`nfs_lookup_verify_inode`), and a READDIRPLUS reply replaces the
    negative entry (`nfs_prime_dcache`). Under `nocto`, or for the mount's root
    directory, only READDIRPLUS helps, and a listing that the client serves from
    cached readdir pages can miss the name, so the caller's second call fails as
    the first did."""
    parent, name = os.path.split(path)
    names, fault = listed_names(parent or os.curdir)
    if missing(fault) and parent != os.path.dirname(parent) and _listed(parent):
        names, _ = listed_names(parent)
    return name in names


def exists_listed(path: str) -> bool:
    """Return whether `path` exists, by `os.path.exists` or, when that says no, by
    `_listed`, for a name that a rank on another node may have just created."""
    return os.path.exists(path) or _listed(path)


def retry_listed(call: Callable[[str], T], path: str) -> T:
    """Return `call(path)`, a call that looks `path` up, such as `os.stat` or
    `stat_size`. When it raises `FileNotFoundError` or returns a `Fault` of ENOENT,
    and `_listed(path)` then finds `path`, return or raise what a second call gives,
    and otherwise what the first gave. So a name that another node created is found
    though this node held a negative lookup of it or of a directory above it, and a
    missing name fails after the listings, without a wait. Each ENOENT of a missing
    name lists its whole directory, on a failure path."""
    try:
        got = call(path)
    except FileNotFoundError:
        if not _listed(path):
            raise
        return call(path)
    if missing(got) and _listed(path):
        return call(path)
    return got


def close_fault(fd: int, path: str | Path) -> Fault | None:
    """Close the `fd` of `path` and return the `Fault` of the close, or None. A
    reader calls it in `finally`, so a close that raises never escapes as an
    `OSError`, and the reader decides what the close fault means beside what its
    reads returned."""
    try:
        os.close(fd)
    except OSError as err:
        return classify(err, "close", path)
    return None


def close_file(
    f: Any, path: str | Path, after: BaseException | None = None
) -> Fault | None:
    """Close `f`, a file object of `path`, such as fsspec opens, and return the
    `Fault` of a close that failed, or None. After `after`, the error of a write
    or flush that failed, `io.BufferedWriter.close` tries the flush again before
    it closes the fd, and raises that retry's error when the fd's close works, or
    the close's error with the retry's as its `__context__` when it fails, so only
    the second is a close fault."""
    try:
        f.close()
    except OSError as shut:
        if after is None or shut.__context__ is not after:
            return classify(shut, "close", path)
    return None


_KEPT_KINDS = frozenset({ErrorKind.IO_ERROR, ErrorKind.VERIFY_MISMATCH})
"""The kinds that `storage_error` keeps: a storage error, and wrong data, which
outranks one."""


def storage_error(err: BaseException) -> BaseException:
    """Return `err` as a storage error: `err` itself when it is kind `io_error` or
    `verify_mismatch`, or no `Exception`, as `KeyboardInterrupt`, and otherwise an
    `IoError` (kind `io_error`, exit 4) with the words, rank, and details of
    `err`, raised from it. So a caller that reads an `OSError`'s errno, a
    `DirectIOUnsupported`, or a `RequirementMissing` as an outcome never meets
    one with a storage error behind it. Wrong data outranks a storage error, as
    `errors.strongest` says, so a mismatch stays one, and the storage error that
    `storage_failed` adds is a note of it. An `err` that `errors.fd_exhaustion`
    names, a client out of descriptors, also gives a new `IoError`, which keeps
    its notes and the words of `fd_exhaustion` after them, unless the words of
    `err` hold them already, as those of `classify` do, and has `err` as its
    `__context__` but is not raised from it, so the storage error is what the run
    reports and the runner still sees that it follows `err`."""
    spent = fd_exhaustion(err)
    kept = isinstance(err, PrismError) and err.kind in _KEPT_KINDS
    if spent is not None or (isinstance(err, Exception) and not kept):
        failed = IoError(err.message if isinstance(err, PrismError) else str(err))
        if isinstance(err, PrismError):
            failed.rank, failed.details = err.rank, err.details
        if spent is not None:
            spent_words = [] if spent in error_words(err) else [spent]
            vars(failed)["__notes__"] = [*chain_notes(err), *spent_words]
            failed.__context__ = err
        else:
            failed.__cause__ = err
        return failed
    return err


def storage_failed(err: BaseException, words: str) -> BaseException:
    """Return `storage_error(err)` with `words` added to its notes, the error to
    raise when the storage error `words`, as `close of <path> raised EIO`, failed
    while `err` was in flight, a `verify_mismatch` that stays one included.
    `errors.error_notes` puts the notes in the run's error. Behind a
    `StepFailed`, a failure the ranks agreed on, which nothing joins, it is an
    `IoError` in `words` alone."""
    if isinstance(err, StepFailed):
        return IoError(words)
    failed = storage_error(err)
    vars(failed).setdefault("__notes__", []).append(words)
    return failed


def close_failed(err: BaseException, fault: Fault) -> BaseException:
    """Return `storage_failed(err, fault.text)`, the error to raise when the close
    `fault` failed while `err` was in flight. A close fault is a storage error of
    its own, so it fails the run whatever `err` was, and a `verify_mismatch`
    keeps its kind with the close in its notes."""
    return storage_failed(err, fault.text)


def close_named(fd: int, path: str | Path) -> None:
    """Close the `fd` of `path` by `close_fault`, and raise `IoError` (kind
    `io_error`, exit 4) as `close of <path> raised <errno>` when the close fails."""
    if (shut := close_fault(fd, path)) is not None:
        raise IoError(shut.text)


def close_db(conn: sqlite3.Connection) -> None:
    """Close `conn`, a SQLite connection. SQLite logs and drops the error of
    each close(2) that its close makes (`robust_close` in its os_unix.c), so no
    fault of the close reaches the caller."""
    conn.close()


def raise_faults(
    got: Fault | None,
    shut: Fault | None,
    error: Callable[[Fault], BaseException] = lambda fault: IoError(fault.text),
) -> None:
    """Raise `error(got)` for the fault `got` of a call, with the close fault
    `shut` after it by `close_failed`, or `storage_error(error(shut))` for a close
    fault alone, so a close fault is an `io_error` whether or not a fault came
    before it, and nothing when both are None."""
    if got is not None:
        failed = error(got)
        raise failed if shut is None else close_failed(failed, shut)
    if shut is not None:
        raise storage_error(error(shut))


class cleaning_up:
    """Run `cleanup` when the block ends. When the block raised, an error of
    `cleanup` joins the block's error as a note, by `error_words`, and the block's
    error is the one raised, so a cleanup that fails never replaces the error it
    followed or changes its kind. When the block returned, or raised a
    `StepFailed`, a failure the ranks agreed on, which nothing joins, an error of
    `cleanup` is raised."""

    __slots__ = ("cleanup",)

    def __init__(self, cleanup: Callable[[], object]) -> None:
        self.cleanup = cleanup

    def __enter__(self) -> None:
        return None

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if value is None or isinstance(value, StepFailed):
            self.cleanup()
            return
        try:
            self.cleanup()
        except Exception as failure:  # noqa: BLE001, it joins the block's error
            vars(value).setdefault("__notes__", []).append(error_words(failure))


@dataclass
class HeldFd:
    """An fd of `path` that a scenario holds across ops, opened with `flags`, or
    None after `drop`. After a call on a held fd meets a storage error, every
    later call on it can fail the same way, as an NFS client keeps a stale
    handle stale (nfs(5)), so the op that met the error drops the fd and the next
    `get` opens `path` again with `flags`."""

    path: str
    fd: int | None
    flags: int = os.O_RDWR

    def get(self) -> int | Fault:
        """Return the held fd, opening `path` again when an op dropped it, or the
        `Fault` of that `open`."""
        if self.fd is None:
            got = open_fd(self.path, self.flags)
            if isinstance(got, Fault):
                return got
            self.fd = got
        return self.fd

    def drop(self) -> Fault | None:
        """Forget and close the fd after a storage error met a call on it, and
        return the `Fault` of the close, or None, also when an op had dropped
        it. It closes after every errno, EBADF included, since a file system can
        fail a live fd with EBADF and only a close drops the flock it holds. A
        close that raises leaves unknown whether data written through the fd
        reached the file."""
        fd, self.fd = self.fd, None
        return None if fd is None else close_fault(fd, self.path)

    def close(self) -> None:
        """Close the held fd, unless an op dropped it, by `close_named`."""
        fd, self.fd = self.fd, None
        if fd is not None:
            close_named(fd, self.path)


def close_all(held: Iterable[HeldFd]) -> None:
    """Close every fd of `held`, each even after another's close raised, then raise
    the first `IoError` (kind `io_error`, exit 4) of `HeldFd.close`, as `close of
    <path> raised <errno>`. A teardown calls it in a `try` whose `finally` meets
    the closing barrier, so one failed close neither leaves the other fds open nor
    skips the barrier its peers wait in."""
    first: IoError | None = None
    for h in held:
        try:
            h.close()
        except IoError as err:
            first = first or err
    if first is not None:
        raise first


def read_and_close(
    path: str | Path,
    read: Callable[[int], T],
    flags: int = os.O_RDONLY,
    syscall: Syscall = "read",
) -> tuple[T | Fault, Fault | None]:
    """Open `path` with `flags` by `open_fd`, pass the fd to `read`, then
    `close_fault`, and return what `read` returned, or the `Fault` of the `open`,
    or of `syscall` when `read` raised an `OSError`, and the `Fault` of a close
    that failed, or None. The close's `Fault` comes back beside a read's too, so
    the caller keeps both. Any other error of `read` or of `classify` is raised
    with a failed close after it by `close_failed`."""
    fd = open_fd(path, flags)
    if isinstance(fd, Fault):
        return fd, None
    return read_fd_and_close(fd, path, read, syscall)


def read_fd_and_close(
    fd: int, path: str | Path, read: Callable[[int], T], syscall: Syscall = "read"
) -> tuple[T | Fault, Fault | None]:
    """Pass `fd`, an fd of `path` that the caller holds, to `read`, then close it
    and return what `read_and_close` returns. Any other error of `read` or of
    `classify` is raised with a failed close after it by `close_after`."""
    got: T | Fault
    try:
        try:
            got = read(fd)
        except OSError as err:
            got = classify(err, syscall, path)
    except BaseException as err:  # noqa: BLE001, re-raised with its closes
        raise close_after(err, [(fd, path)])
    return got, close_fault(fd, path)


def close_after(
    err: BaseException, held: Iterable[tuple[int, str | Path]]
) -> BaseException:
    """Close each fd of `held`, the `(fd, path)` pairs that a caller still holds
    when `err` ends its work, and return the error to raise: `err` with each
    close that failed after it by `close_failed`, so no fd stays open and no
    failed close is lost. Behind a `StepFailed`, a failure the ranks agreed on,
    the closes that failed make an `IoError` of their own (`storage_failed`),
    and `err` is returned when none failed."""
    for fd, path in held:
        if (shut := close_fault(fd, path)) is not None:
            err = close_failed(err, shut)
    return err


def _chunks(fd: int) -> Iterator[bytes]:
    """Yield the bytes of `fd` from its offset to end of file, by `os.read` calls."""
    while chunk := os.read(fd, 1 << 20):
        yield chunk


class CutRead(Fault):
    """The `Fault` of a `read` or `pread` that failed after `held`, the bytes the
    calls of the same read got before it, which a caller judges for what they
    already show, treating the rest of the file as unread, never as missing:
    through the `prefix` judge of `Check.read`, or by `read_before`, which marks
    them `taken`, before `Check.read` counts the fault. It is a `Fault` in every
    other way, and crosses the hub as one, without `held`."""

    held: bytes = b""
    taken: bool = False


def _cut(fault: Fault, held: bytes) -> CutRead:
    """Return `fault` as a `CutRead` that holds `held`."""
    cut = CutRead(*fault)
    cut.held = held
    return cut


def read_before(got: object) -> bytes:
    """Return the bytes that the read which gave `got` read before it failed, the
    `held` of a `CutRead`, which it marks `taken`, or no bytes for anything else."""
    if isinstance(got, CutRead):
        got.taken = True
        return got.held
    return b""


_HELD = "prism_held"
"""Chunks returned before a raised read or close error, kept without a copy."""

_WHOLE_SIZE = "prism_whole_size"
"""Size of the complete read that preceded a raised close error."""


def whole_size_before(err: BaseException) -> int | None:
    """Return the number of bytes read through EOF before `err`, or None."""
    return cast("int | None", getattr(err, _WHOLE_SIZE, None))


def starts_with_before(want: bytes, err: BaseException) -> bool:
    """Return whether `want` starts with the chunks of `err`, without copying
    them. An error that carries no chunks matches."""
    at = 0
    for chunk in getattr(err, _HELD, ()):
        if not want.startswith(chunk, at):
            return False
        at += len(chunk)
    return True


def read_whole_and_close(
    path: str | Path, chunks: list[bytes] | None = None
) -> tuple[bytes | Fault, Fault | None]:
    """Return every byte of `path`, read by `read_and_close` in `os.read` calls
    until end of file, or the `Fault` of the `open` or `read` that failed, a
    `CutRead` that holds the bytes read before a failed `read`, and the `Fault`
    of a close that failed, or None. Each `os.read` call's bytes go into
    `chunks` as it returns them, so a caller that passes an empty list keeps the
    bytes of a read that raises, such as the `ScenarioError` of an EMFILE
    (`classify`), and its errors carry no chunks (`_read_into`). Without
    `chunks`, an error raised by a read or by a close after EOF carries the
    chunks read before it. `whole_size_before` gives their size after EOF, and
    `starts_with_before` compares them."""
    if chunks is not None:
        return _read_into(path, chunks)
    held: list[bytes] = []
    whole_size: int | None = None

    def read(fd: int) -> bytes:
        nonlocal whole_size
        # `extend` keeps each chunk it took before a read raises.
        try:
            held.extend(_chunks(fd))
        except BaseException as err:
            setattr(err, _HELD, held)
            raise
        got = b"".join(held)
        whole_size = len(got)
        return got

    try:
        got, shut = read_and_close(path, read)
    except BaseException as err:
        if whole_size is not None:
            setattr(err, _HELD, held)
            setattr(err, _WHOLE_SIZE, whole_size)
        elif any(getattr(cause, _HELD, None) is held for cause in error_chain(err)):
            setattr(err, _HELD, held)
        raise
    if isinstance(got, Fault) and got.syscall == "read":
        return _cut(got, b"".join(held)), shut
    return got, shut


def _read_into(
    path: str | Path, chunks: list[bytes]
) -> tuple[bytes | Fault, Fault | None]:
    """Read `path` as `read_whole_and_close` does, each `os.read` call's bytes
    going into `chunks`, the caller's, as it returns them, with no chunks put on
    an error that a read or a close raises."""

    def read(fd: int) -> bytes:
        # `extend` keeps each chunk it took before a read raises.
        chunks.extend(_chunks(fd))
        return b"".join(chunks)

    got, shut = read_and_close(path, read)
    if isinstance(got, Fault) and got.syscall == "read":
        return _cut(got, b"".join(chunks)), shut
    return got, shut


def read_digest_and_close(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
    """Return the blake2b digest of every byte of `path`, read as
    `read_whole_and_close` reads it, or the `Fault` of the `open` or `read` that
    failed, and the `Fault` of a close that failed, or None."""

    def digest(fd: int) -> bytes:
        hashed = hashlib.blake2b()
        for chunk in _chunks(fd):
            hashed.update(chunk)
        return hashed.digest()

    return read_and_close(path, digest)


def read_into_and_close(
    path: str | Path, view: memoryview
) -> tuple[int | Fault, Fault | None]:
    """Fill `view` from `path`, by `read_and_close` in `os.readv` calls until
    `view` is full or at end of file, and return the bytes read, or the `Fault` of
    the `open` or `read` that failed, a `CutRead` that holds the bytes read
    before a failed `read`, and the `Fault` of a close that failed, or None."""
    got = 0

    def fill(fd: int) -> int:
        nonlocal got
        while got < len(view) and (n := os.readv(fd, [view[got:]])):
            got += n
        return got

    filled, shut = read_and_close(path, fill)
    if isinstance(filled, Fault) and filled.syscall == "read":
        return _cut(filled, bytes(view[:got])), shut
    return filled, shut


def pread_full(
    fd: int,
    size: int,
    offset: int,
    enough: int | None = None,
    calls: list[int] | None = None,
) -> bytes:
    """Return up to `size` bytes of `fd` from `offset`, by `os.pread` calls until
    `enough` bytes, `size` when None, have come back or a call returns none, since
    a read may return fewer bytes than asked (read(2)). A caller that asks one byte
    more than it expects, to see a longer file, passes the length it expects as
    `enough`, so a healthy read stays one call. `calls`, when given, gets the bytes
    each call that returned bytes moved. Raises the `OSError` of a call."""
    return b"".join(_preads(fd, size, offset, enough, calls))


def _preads(
    fd: int, size: int, offset: int, enough: int | None, calls: list[int] | None
) -> Iterator[bytes]:
    """Yield the bytes of each `os.pread` call of `pread_full`, which raises the
    `OSError` of a call. The first call is always made."""
    want = size if enough is None else enough
    got = 0
    while chunk := os.pread(fd, size - got, offset + got):
        if calls is not None:
            calls.append(len(chunk))
        yield chunk
        got += len(chunk)
        if got >= want:
            return


def pread_at(
    fd: int,
    size: int,
    offset: int,
    path: str | Path,
    enough: int | None = None,
    calls: list[int] | None = None,
) -> bytes | Fault:
    """Return up to `size` bytes of the `fd` of `path` from `offset`, read as
    `pread_full` reads them, by `os.pread` calls that each start where the one
    before stopped, until `enough` bytes, `size` when None, are read or a call
    returns 0 at end of file, or the `Fault` of the call that failed, a `CutRead`
    that holds the bytes the calls before it read. The first call is always made,
    a read of 0 bytes included. A call that returns `enough` bytes or more is the
    last, so a read that asks for one byte more than a file should hold, to see a
    longer file, makes one call on a file of the right size. `calls`, when given,
    gets the bytes each call that returned bytes moved."""
    held: list[bytes] = []
    try:
        # `extend` keeps each chunk it took before a call raises.
        held.extend(_preads(fd, size, offset, enough, calls))
    except OSError as err:
        return _cut(classify(err, "pread", path), b"".join(held))
    return b"".join(held)


def pwrite_full(
    fd: int,
    data: bytes,
    offset: int,
    path: str | Path,
    calls: list[int] | None = None,
) -> tuple[int, Fault | None]:
    """Write all of `data` to the `fd` of `path` at `offset`, by `os.pwrite` calls,
    each from where the one before stopped, and return the bytes the calls moved
    and None, or the bytes moved before the call that failed and its `Fault`,
    `SHORT_WRITE` for one that moved 0 bytes. After a `Fault` that follows moved
    bytes, the file holds the start of `data` and, after it, the bytes it held
    before. `calls`, when given, gets the bytes each call that moved bytes
    moved."""
    view = memoryview(data)
    done = 0
    while done < len(view):
        try:
            n = os.pwrite(fd, view[done:], offset + done)
        except OSError as err:
            return done, classify(err, "pwrite", path)
        if n == 0:
            return done, Fault("pwrite", SHORT_WRITE, str(path))
        done += n
        if calls is not None:
            calls.append(n)
    return done, None


def read_from(fd: int, offset: int, path: str | Path) -> bytes | Fault:
    """Return the bytes of the held `fd` of `path` from `offset` to the size
    `os.fstat` reports, read by `pread_at`, or the `Fault` of the `fstat` or, as
    a `CutRead`, of the `pread` that failed."""
    try:
        size = os.fstat(fd).st_size
    except OSError as err:
        return classify(err, "fstat", path)
    return pread_at(fd, max(0, size - offset), offset, path)


def listed_names(path: str | Path) -> tuple[list[str], Fault | None]:
    """Return the entry names one `os.scandir` of `path` returned, and the `Fault`
    of the listing or None. A listing that fails partway keeps the names it
    returned before the error, which exist, so a caller that judges a returned
    name never loses it to a later error, and never takes a name it did not
    return as absent."""
    names: list[str] = []
    try:
        with os.scandir(path) as entries:
            for entry in entries:
                names.append(entry.name)
    except OSError as err:
        return names, classify(err, "listdir", path)
    return names, None


@dataclass
class FaultTally:
    """The faults one reader met in one phase: `counts` by `Fault.key`, and
    `firsts`, the first witness of each key, `<where>: ` and the `Fault.text`, such
    as `<syscall> of <path> raised <errno>`, in the order the keys were first
    met."""

    counts: dict[str, int] = field(default_factory=dict)
    firsts: dict[str, str] = field(default_factory=dict)

    def add(self, where: str, fault: Fault) -> None:
        """Count `fault`, met at `where`, such as `reader r1 board b0 round 1`."""
        self.counts[fault.key] = self.counts.get(fault.key, 0) + 1
        self.firsts.setdefault(fault.key, f"{where}: {fault.text}")

    def merge(self, other: "FaultTally") -> None:
        """Count the faults of `other`, met after this tally's, so each key keeps
        its earliest witness."""
        for key, n in other.counts.items():
            self.counts[key] = self.counts.get(key, 0) + n
        for key, witness in other.firsts.items():
            self.firsts.setdefault(key, witness)

    @property
    def first(self) -> str | None:
        """The witness of the first fault met, of any key, or None."""
        return next(iter(self.firsts.values()), None)

    def count(self, name: str) -> int:
        """Return how many faults had errno `name`, such as `ESTALE`."""
        return sum(n for key, n in self.counts.items() if key.endswith(f" {name}"))

    def doc(self) -> dict[str, Any]:
        """Return the raw doc fields: `estale`, the ESTALE count, `faults`, the
        counts by key, and, when any fault was met, `fault_first`, the first
        witness of each key in the order the keys were first met."""
        doc: dict[str, Any] = {
            "estale": self.count("ESTALE"),
            "faults": dict(sorted(self.counts.items())),
        }
        if self.firsts:
            doc["fault_first"] = dict(self.firsts)
        return doc


def _rmtree_syscall(fn: Callable[..., Any]) -> Syscall:
    # `shutil.rmtree` reports the current `os` attribute, including a stand-in.
    calls: dict[Callable[..., Any], Syscall] = {
        os.open: "open",
        os.scandir: "listdir",
        os.lstat: "lstat",
        os.path.islink: "lstat",
        os.rmdir: "rmdir",
        os.unlink: "unlink",
        os.close: "close",
    }
    return calls[fn]


def _rmtree(
    path: str | Path, onexc: Callable[[Callable[..., Any], str, BaseException], None]
) -> None:
    # `onexc` is new in 3.12, which deprecates `onerror`.
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=onexc)
    else:
        shutil.rmtree(path, onerror=lambda fn, at, info: onexc(fn, at, info[1]))


def rmtree_failure(
    path: str | Path, explained: frozenset[int] = frozenset()
) -> tuple[OSError, Syscall, str] | None:
    """Remove `path` as `shutil.rmtree` does, going on past each error whose errno
    is in `explained`, up to its first other error, and return that `OSError` with
    the syscall that raised it and the full path of its entry. Return None if it
    met no other error. If `path` is missing, return the ENOENT error from `lstat`,
    unless `explained` holds ENOENT."""
    first: tuple[OSError, Syscall, str] | None = None

    def onexc(fn: Callable[..., Any], at: str, err: BaseException) -> None:
        nonlocal first
        if isinstance(err, OSError) and err.errno in explained:
            return
        # Python 3.12's shutil._rmtree_safe_fd can report a nested error again.
        if first is None and isinstance(err, OSError):
            first = err, _rmtree_syscall(fn), at
        raise err

    try:
        _rmtree(str(path), onexc)
    except OSError:
        if first is None:
            raise
    return first


def rmtree_counting(path: str, tally: FaultTally, where: str) -> None:
    """Remove `path` as `shutil.rmtree` does, but count each storage error in
    `tally`, met at `where`, and go on, so one entry that cannot be removed leaves
    the rest removed. An EMFILE or ENFILE raises as `classify` says."""

    def onexc(fn: Callable[..., Any], at: str, err: BaseException) -> None:
        # `shutil.rmtree` passes only the OSErrors it caught.
        tally.add(where, classify(cast(OSError, err), _rmtree_syscall(fn), at))

    _rmtree(path, onexc)


def rmtree_missing_ok(path: str | Path) -> None:
    """Remove `path` as `shutil.rmtree` does, but go on past a `FileNotFoundError`,
    of `path` or of an entry that went away during the removal, as `shutil.rmtree`
    does for an entry from Python 3.13 on. Any other OSError propagates."""

    def onexc(fn: Callable[..., Any], at: str, err: BaseException) -> None:
        if not isinstance(err, FileNotFoundError):
            raise err

    _rmtree(path, onexc)


def met_faults(docs: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Return the `faults` of raw docs `docs` summed by key, in key order. A doc
    without the key adds nothing. Raises nothing."""
    total: dict[str, int] = {}
    for doc in docs:
        for k, n in doc.get("faults", {}).items():
            total[k] = total.get(k, 0) + n
    return dict(sorted(total.items()))


def fault_counts(faults: Mapping[str, int] | None) -> str:
    """Return the storage errors of `faults`, counts by syscall and errno, as `read
    ESTALE 1, stat ENOENT 2` in key order, `none` when it holds none, or `not
    recorded` for None, a check written before PRISM recorded them. `RESIDUE`
    counts no storage error, so it is left out. Raises nothing."""
    if faults is None:
        return "not recorded"
    errors = sorted((k, n) for k, n in faults.items() if k != RESIDUE)
    return ", ".join(f"{k} {n}" for k, n in errors) or "none"


def unjudged_text(faults: Mapping[str, int]) -> str:
    """Return `, <n> unjudged lock observations` for the `RESIDUE` count of
    `faults`, which follows a check's `checked` in the report and on the
    evidence page, or "" when it has none. Raises nothing."""
    n = faults.get(RESIDUE, 0)
    if not n:
        return ""
    return f", {n:,} unjudged lock observation{'' if n == 1 else 's'}"
