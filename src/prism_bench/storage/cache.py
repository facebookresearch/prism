# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The IO mode, durability, and cache-policy enums, `run_drop_hook`, which runs a
site's node-wide cache drop, `prepare`, which brings the page cache of a phase's
files toward its cache policy and estimates residency with `mincore` on a seeded,
size-aware sample of them where the kernel lets it, `revalidate`, which holds a
later measurement to that policy's limit, per the cache preparation of
docs/timing-protocol.md, and `pmap`, which spreads the per-file calls of that
preparation over threads. `baseline_sync` opens the `Cursor` through which a rank
runs each `syncfs` of its target's filesystem, and `sync_filesystems` writes back
the filesystems of a run's files and fails the run on a writeback error only when
a file of the run reports one to fsync."""

import ctypes
import errno
import functools
import mmap
import os
import random
import time
from bisect import bisect_right
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from itertools import accumulate, groupby
from typing import NamedTuple, TypeVar

from prism_bench.clock import Clock, MonotonicClock
from prism_bench.command import run_bounded
from prism_bench.errors import EnvUnsupportedError, ErrorKind, IoError
from prism_bench.hostfiles import host_listing, host_value
from prism_bench.record import CacheInfo, DropMethod
from prism_bench.storage.faults import (
    Fault,
    Syscall,
    classify,
    close_after,
    close_fault,
    close_named,
    missing,
    open_fd,
    raise_faults,
    read_fd_and_close,
    retry_listed,
    stat_size,
)

COLD_MAX_PCT = 1.0
WARM_MIN_PCT = 99.0
SAMPLE_FILES = 4096
"""The most files whose residency `prepare` measures."""
# A network client can keep a just-written file's pages resident through a first
# fadvise until its server commits them (inferred, docs/timing-protocol.md), so
# `COLD` advises again on a doubling wait, but starts no retry 30 s or more after
# its first pass ended, a guard whose length is a guess.
COLD_DEADLINE_NS = 30 * 10**9
_FIRST_WAIT_NS = 250_000_000
_MAX_WAIT_NS = 4 * 10**9
# A hook that syncs first writes back every dirty page of the node, which the
# kernel caps at dirty_ratio, 20 percent of memory by default (proc_sys_vm(5)), so
# it can legitimately take minutes. One that runs longer than this has hung.
DROP_HOOK_S = 600.0
_PROC = "/proc"
_CAP_FOWNER = 3  # include/uapi/linux/capability.h
_MONOTONIC = MonotonicClock()
PREPARE_MAX_THREADS = 32
"""The most threads `pmap` runs, whatever CPUs the rank may run on, since its threads
wait on round trips and not on a CPU, and a Slurm task gets 1 CPU by default. A guess
that bounds how many lookups one rank keeps in flight to the storage during the
untimed preparation, the same cap as `ThreadPoolExecutor`'s default."""
WAIT_NS = 20_000
"""The mean time per call that a run of `PROBE_CALLS` calls spends off the CPU,
waiting, above which `pmap` hands the rest to threads. A stat that the client's
caches serve waits for nothing, so its run spends its wall time on the CPU, and a
stat that waits on a network round trip waits tens to hundreds of us (inferred).
Threads only pay where calls wait: on btrfs, whose cached calls do not wait, 32
threads made a walk and the stats of 134,272 files about 5 times slower than one,
because the threads contend for the GIL (measured)."""
PROBE_CALLS = 64
"""How many calls `pmap` times at a time before it decides to stay serial."""
# More slices than threads let a thread that finishes early take another slice, so
# one slice of slow files does not hold the rest. 4 is a guess.
_SLICES_PER_THREAD = 4
_T = TypeVar("_T")
_R = TypeVar("_R")


def pmap(fn: Callable[[_T], _R], items: Sequence[_T]) -> list[_R]:
    """Return `[fn(x) for x in items]`, making the same calls as that loop. It calls
    `fn` in order, `PROBE_CALLS` (64) at a time, until a run of them waits more than
    `WAIT_NS` (20 us) per call, its wall time less the CPU time of the calling
    thread, and then calls it on the rest from up to `PREPARE_MAX_THREADS` (32)
    threads, each over contiguous slices in order. When a call raises, it raises the
    exception of the first item in order whose call raised, as the loop would,
    after the threads may also have called `fn` on later items."""
    out: list[_R] = []
    done = 0
    while done < len(items):
        wall, cpu = time.monotonic_ns(), time.thread_time_ns()
        run = items[done : done + PROBE_CALLS]
        out += [fn(x) for x in run]
        done += len(run)
        waited = time.monotonic_ns() - wall - (time.thread_time_ns() - cpu)
        if waited > WAIT_NS * len(run):
            break
    rest = items[done:]
    workers = min(PREPARE_MAX_THREADS, len(rest))
    if workers <= 1:
        return out + [fn(x) for x in rest]
    k = min(len(rest), workers * _SLICES_PER_THREAD)
    bounds = [len(rest) * i // k for i in range(k + 1)]

    def call(i: int) -> list[_R]:
        return [fn(x) for x in rest[bounds[i] : bounds[i + 1]]]

    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(call, range(k)))
    return out + [r for part in parts for r in part]


class CachePolicy(Enum):
    """The page-cache state `prepare` sets up before a phase."""

    COLD = "cold"
    WARM = "warm"
    AS_IS = "as-is"


class Durability(Enum):
    """What ends a write op: fsync then close, close alone, or nothing."""

    FSYNC = "fsync"
    CLOSE = "close"
    NONE = "none"


class Flush(Enum):
    """What follows each write on a descriptor that a writer keeps open and never
    closes between writes: nothing, fdatasync, or fsync."""

    NONE = "none"
    FDATASYNC = "fdatasync"
    FSYNC = "fsync"


class IoMode(Enum):
    """Buffered IO through the page cache, or `O_DIRECT` IO that bypasses it."""

    BUFFERED = "buffered"
    DIRECT = "direct"


class CachePolicyUnmet(EnvUnsupportedError):
    """The page cache could not be brought to the phase's policy. Kind
    `cache_not_cold` or `cache_not_warm`, exit 3."""


class Prepared(NamedTuple):
    """What `prepare` returns: the `cache` block of its files, `sizes`, the byte
    size of each file in the order given with None for a missing file, `fault`, the
    storage error that left an `AS_IS` residency unknown or None, and the
    `missing` lookup faults a pass met in order."""

    cache: CacheInfo
    sizes: Sequence[int | None]
    fault: Fault | None = None
    missing: tuple[Fault, ...] = ()


class Cursor(NamedTuple):
    """An fd of the directory `path` on the filesystem `dev`, opened before the job
    wrote. Each open file keeps its own cursor into its filesystem's errors, so a
    `syncfs` through the fd reports a writeback error that no `syncfs` had seen
    when the fd was opened, or one that came after the fd's last `syncfs`, even
    when another fd's `syncfs` reported it first, and at most one error per call
    (`errseq_sample` and `errseq_check_and_advance` in lib/errseq.c, called from
    fs/open.c and fs/sync.c, Linux 5.8 and later)."""

    fd: int
    path: str
    dev: int


class _Sample(NamedTuple):
    """The files whose residency is measured, in their order in the input, the weight
    of each one in the estimate, and the sum of the weights."""

    paths: list[str]
    weights: Sequence[int]
    total: int


_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_ubyte),
]
_MAP_FAILED = ctypes.c_void_p(-1).value


def _libc_fault(syscall: Syscall, path: str) -> Fault:
    """Return the `Fault` of the libc call `syscall` on `path` that just failed,
    from the errno that ctypes saved for it."""
    err = ctypes.get_errno()
    return classify(OSError(err, os.strerror(err), path), syscall, path)


def fadvise_dontneed(path: str) -> tuple[int | Fault, Fault | None]:
    """Ask the kernel to drop `path`'s clean pages from the page cache and return the
    file's size in bytes, read with fstat on the same fd, or the `Fault` of the
    `open`, `fadvise`, or `fstat` that failed, and the `Fault` of a close that
    failed after it, or None, as `read_and_close` does, so a caller keeps both.
    The open goes through `retry_listed`, since another node may have just
    created the file. Dirty pages stay, so fsync first."""
    fd = retry_listed(
        functools.partial(open_fd, flags=os.O_RDONLY | os.O_CLOEXEC), path
    )
    if isinstance(fd, Fault):
        return fd, None

    def drop(fd: int) -> int | Fault:
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError as err:
            return classify(err, "fadvise", path)
        return os.fstat(fd).st_size

    return read_fd_and_close(fd, path, drop, "fstat")


def _map_shared(path: str, length: int) -> int | Fault | None:
    """Map the first `length` bytes of `path` read-only and shared and return the
    address, the `Fault` of an `open` that fails, or None when the kernel refuses
    the map with `ENODEV`. A `close` that fails is a storage error of the file
    and no unknown residency, so it raises `IoError` (kind `io_error`, exit 4) as
    `cache preparation: close of <path> raised <errno>`, and so does a map that
    fails with any other errno, as `cache preparation: mmap of <path> raised
    <errno>`."""
    fd = open_fd(path)
    if isinstance(fd, Fault):
        return fd
    try:
        addr = _libc.mmap(None, length, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    except BaseException as err:  # noqa: BLE001, re-raised with its closes
        raise close_after(err, [(fd, path)])
    if (shut := close_fault(fd, path)) is not None:
        if addr not in (None, _MAP_FAILED):
            _libc.munmap(addr, length)
        raise IoError(f"cache preparation: {shut.text}")
    if addr not in (None, _MAP_FAILED):
        return int(addr)
    # FUSE's fuse_file_mmap (fs/fuse/file.c) refuses a shared map with ENODEV for a
    # file opened with FOPEN_DIRECT_IO, whose reads bypass the page cache. Reading
    # this ENODEV as "no page cached" is an inference from that source.
    if ctypes.get_errno() == errno.ENODEV:
        return None
    raise IoError(f"cache preparation: {_libc_fault('mmap', path).text}")


def _resident_bytes(path: str) -> tuple[int, int] | Fault:
    """Return how many bytes of `path` lie in resident pages, a partial last page
    counting only its file bytes, and the file's size, or the `Fault` of the
    `stat` or `open` that failed. Raises `IoError` (kind `io_error`, exit 4) as
    `_map_shared` does, and as `cache preparation: mincore of <path> raised
    <errno>` when `mincore` fails."""
    size = stat_size(path)
    if isinstance(size, Fault):
        return size
    pages = -(-size // mmap.PAGESIZE)
    if pages == 0:
        return 0, 0
    length = pages * mmap.PAGESIZE
    addr = _map_shared(path, length)
    if isinstance(addr, Fault):
        return addr
    if addr is None:
        return 0, size
    try:
        vec = (ctypes.c_ubyte * pages)()
        if _libc.mincore(addr, length, vec) != 0:
            raise IoError(f"cache preparation: {_libc_fault('mincore', path).text}")
    finally:
        _libc.munmap(addr, length)
    tail = size - (pages - 1) * mmap.PAGESIZE
    # mincore(2) reserves every bit but the lowest, which marks a resident page.
    return sum(b & 1 for b in vec[:-1]) * mmap.PAGESIZE + (vec[-1] & 1) * tail, size


def _unmappable(path: str) -> bool:
    """Return whether the kernel refuses a shared map of `path` with `ENODEV`. A
    file whose `open` fails shows no such refusal. Raises `IoError` (kind
    `io_error`, exit 4) as `warm preparation: stat of <path> raised <errno>` when
    its `stat` fails, and as `_map_shared` does."""
    size = stat_size(path)
    if isinstance(size, Fault):
        raise _failed_pass(CachePolicy.WARM, size)
    if size == 0:
        return False
    addr = _map_shared(path, mmap.PAGESIZE)
    if addr is None:
        return True
    if not isinstance(addr, Fault):
        _libc.munmap(addr, mmap.PAGESIZE)
    return False


def _overflow(kind: str) -> int:
    """Return the id that stat shows for every `kind` ("uid" or "gid") with no
    mapping in this process's user namespace (kernel/user_namespace.c,
    from_kuid_munged and from_kgid_munged)."""
    return int(host_value(f"{_PROC}/sys/kernel/overflow{kind}"))


def _mapped(kind: str) -> Callable[[int], bool]:
    """Return a test for whether a `kind` ("uid" or "gid") that stat shows is mapped
    in this process's user namespace, per `/proc/self/<kind>_map`."""
    lines = host_value(f"{_PROC}/self/{kind}_map").splitlines()
    ranges = [range(int(i), int(i) + int(n)) for i, _, n in map(str.split, lines)]
    overflow = _overflow(kind)
    # stat shows an id with no mapping as the overflow id (kernel/user_namespace.c,
    # from_kuid_munged and from_kgid_munged), so that id counts as unmapped.
    return lambda i: i != overflow and any(i in r for r in ranges)


def _fowner_covers() -> Callable[[os.stat_result], bool]:
    """Return a test for whether `CAP_FOWNER` lets this process see a file's residency:
    the capability is effective and the file's owner and group are mapped in its user
    namespace (kernel/capability.c, capable_wrt_inode_uidgid)."""
    lines = host_listing(f"{_PROC}/self/status").splitlines()
    capeff = next(
        int(line.split()[1], 16) for line in lines if line.startswith("CapEff:")
    )
    if not capeff >> _CAP_FOWNER & 1:
        return lambda st: False
    uid, gid = _mapped("uid"), _mapped("gid")
    return lambda st: uid(st.st_uid) and gid(st.st_gid)


def _unobservable(
    path: str, fowner: Callable[[os.stat_result], bool], overflow: int
) -> str | Fault | None:
    """Return why `mincore` might not show the residency of `path`, or None when it can,
    given `fowner`, which tells whether `CAP_FOWNER` covers a file, and `overflow`,
    the overflow uid. A `stat` that fails gives its `Fault`, as `stat of <path>
    raised ESTALE`."""
    # Linux shows page-cache state only to a caller that owns the file, holds
    # CAP_FOWNER over it, or may open it for writing, and reports every page of any
    # other file as resident (mm/mincore.c, can_do_mincore). stat shows every
    # unmapped owner as the overflow uid, so that uid proves no ownership.
    try:
        st = os.stat(path)
    except OSError as err:
        return classify(err, "stat", path)
    uid = os.geteuid()
    owns = st.st_uid == uid and uid != overflow
    if owns or fowner(st) or os.access(path, os.W_OK, effective_ids=True):
        return None
    if uid == overflow:
        return (
            f"uid {uid} is the overflow uid, may not write {path}, "
            "and lacks CAP_FOWNER over it"
        )
    return f"uid {uid} neither owns nor may write {path}, and lacks CAP_FOWNER over it"


def run_drop_hook(argv: Sequence[str]) -> None:
    """Run the site drop hook `argv`, which drops the page cache of the whole node,
    without a shell and with its stdout sent to stderr, so it never joins the JSON
    document on stdout. Raises `CachePolicyUnmet` (kind `cache_not_cold`, exit 3)
    when the hook cannot start, with the argv and the launch error, exits nonzero,
    with `exit=<code>`, or still runs `DROP_HOOK_S` after it started, when it is
    killed, and `TypeError` for a `str` argv."""
    if isinstance(argv, str):
        raise TypeError(f"the drop hook is an argv list, not the string {argv!r}")
    try:
        done = run_bounded(argv, DROP_HOOK_S, stdout=2, stderr=None)
    except OSError as err:
        raise CachePolicyUnmet(
            ErrorKind.CACHE_NOT_COLD, f"drop hook {list(argv)} could not start: {err}"
        ) from err
    if done is None:
        raise CachePolicyUnmet(
            ErrorKind.CACHE_NOT_COLD,
            f"drop hook {list(argv)} did not exit within {DROP_HOOK_S:g} s",
        )
    code = done.returncode
    if code != 0:
        raise CachePolicyUnmet(
            ErrorKind.CACHE_NOT_COLD, f"drop hook {list(argv)} failed with exit={code}"
        )


def _percent(counts: Sequence[tuple[int, int]], sample: _Sample) -> float:
    """Return the residency in percent that the `(resident, size)` byte pair measured
    of each file of `sample` gives: each file's resident fraction of bytes times its
    weight, summed, over the sum of the weights, or 0.0 when the files hold no
    bytes."""
    if not sample.total:
        return 0.0
    resident = 0.0
    for weight, (r, n) in zip(sample.weights, counts):
        if r:
            resident += weight * r / n
    return 100 * resident / sample.total


def _sample(paths: Sequence[str], sizes: Sequence[int]) -> _Sample:
    """Return the files of `paths`, whose byte sizes are `sizes`, to measure. With at
    most `SAMPLE_FILES` files that is every file, weighted by its bytes. Otherwise it
    lays the files end to end in their order and takes the file under each of
    `SAMPLE_FILES` positions spaced total/`SAMPLE_FILES` bytes apart from a start
    drawn with a fixed seed, systematic sampling with probability proportional to
    size. A file of at least one spacing holds a position wherever the start falls,
    so it is always taken. A file is measured once and weighted by the positions it
    holds, so each position counts the resident fraction of the file under it, the
    estimate has the true residency as its mean, and files that are all fully
    resident read 100."""
    total = sum(sizes)
    if len(paths) <= SAMPLE_FILES:
        return _Sample(list(paths), sizes, total)
    if not total:
        return _Sample([], [], 0)
    ends = list(accumulate(sizes))
    start = random.Random(0).randrange(total)
    # Position k lies (start + k * total) / SAMPLE_FILES bytes in, kept in integers
    # so that a file of exactly one spacing always holds one position, and an empty
    # file none. Positions rise with k, so the positions that one file holds form
    # one run.
    under = groupby(
        bisect_right(ends, (start + k * total) // SAMPLE_FILES)
        for k in range(SAMPLE_FILES)
    )
    held = [(i, len(list(run))) for i, run in under]
    return _Sample(
        [paths[i] for i, _ in held],
        [n for _, n in held],
        SAMPLE_FILES,
    )


def sync_filesystems(
    paths: Sequence[str], cursor: Cursor | None, keep: Callable[[Fault], object]
) -> dict[str, Fault]:
    """Write back the dirty pages of the files `paths` with one `syncfs` per
    filesystem they lie on, found from one stat per parent directory through
    `retry_listed`, since another node may have just created the directory. The
    `syncfs` of the filesystem of `cursor` goes through `cursor`, and that of any
    other filesystem through an fd of a directory of `paths` on it, which it opens
    and closes. Pass files, not a directory, because a directory that is a mount
    point would sync the filesystem it is mounted on.

    A `syncfs` reports a writeback error of any file of its filesystem, whichever
    process wrote it, while an fsync reports only the errors of its own file
    (fs/sync.c, lib/errseq.c). So it passes the `Fault` of each `syncfs` that fails
    to `keep` at once, then opens each file of `paths` on that filesystem read-only
    and fsyncs it. It skips a directory whose stat or a file whose open finds it
    missing, and returns those faults by path. The first other failure of a file
    raises `IoError` (kind `io_error`, exit 4) as `fsync of <file> raised EIO after
    syncfs of <dir> raised EIO`. Raises `IoError` as `stat of <dir> raised ESTALE`
    or `open of <dir> raised EACCES` when the stat or the open of a directory
    fails, and as `close of <dir> raised EIO` when its close does."""
    # Linux waits for syncfs to finish, so it gives the same guarantee as an fsync
    # of every file of the filesystem (sync(2), NOTES). A file lies on its
    # directory's filesystem unless it is a mount point itself.
    devices: dict[str, int] = {}
    absent: dict[str, Fault] = {}
    for d in dict.fromkeys(os.path.dirname(p) for p in paths):
        try:
            devices[d] = retry_listed(os.stat, d).st_dev
        except OSError as err:
            stat_fault = classify(err, "stat", d)
            if not missing(stat_fault):
                raise IoError(stat_fault.text) from err
            absent[d] = stat_fault
    for dev, d in {dev: d for d, dev in devices.items()}.items():
        if cursor is not None and cursor.dev == dev:
            fault = _syncfs(cursor.fd, cursor.path, keep)
        else:
            try:
                fd = os.open(d, os.O_RDONLY | os.O_CLOEXEC)
            except OSError as err:
                raise IoError(classify(err, "open", d).text) from err
            fault = _syncfs(fd, d, keep)
            close_named(fd, d)
        if fault is not None:
            for path in paths:
                if (
                    path not in absent
                    and devices.get(os.path.dirname(path)) == dev
                    and (gone := _fsync_own(path, fault)) is not None
                ):
                    absent[path] = gone
    return absent


def _syncfs(fd: int, path: str, keep: Callable[[Fault], object]) -> Fault | None:
    """Run `syncfs` through the fd `fd` of the directory `path`, pass its `Fault`
    to `keep` when it fails, and return that `Fault`, or None."""
    if _libc.syncfs(fd) == 0:
        return None
    fault = _libc_fault("syncfs", path)
    keep(fault)
    return fault


def _fsync_own(path: str, after: Fault) -> Fault | None:
    """Fsync the file `path`, whose filesystem's `syncfs` just failed with the
    fault `after`, through an fd it opens read-only through `retry_listed`. Returns
    the fault of a missing file or None after a successful fsync and close. Raises
    `IoError` (kind `io_error`, exit 4) as `<fault> after <after>` for the open,
    fsync, or close that fails."""
    fd = retry_listed(
        functools.partial(open_fd, flags=os.O_RDONLY | os.O_CLOEXEC), path
    )
    if missing(fd):
        return fd
    if isinstance(fd, Fault):
        raise IoError(f"{fd.text} after {after.text}")
    try:
        os.fsync(fd)
    except OSError as err:
        failed = IoError(f"{classify(err, 'fsync', path).text} after {after.text}")
        raise close_after(failed, [(fd, path)]) from err
    if (shut := close_fault(fd, path)) is not None:
        raise IoError(f"{shut.text} after {after.text}")
    return None


def baseline_sync(path: str) -> tuple[Cursor | None, Fault | None]:
    """Open the directory `path` before a job writes there and run one `syncfs`
    through that fd, and return the fd as a `Cursor`, which the caller passes to
    each later `sync_filesystems` and closes when the job ends, and the `Fault` of
    the `syncfs`, a writeback error that the filesystem held from before the job,
    or None. Raises nothing: it judges no file, so an open or fstat of `path` that
    fails gives None for both."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    except OSError:
        return None, None
    try:
        dev = os.fstat(fd).st_dev
    except OSError:
        close_fault(fd, path)
        return None, None
    fault = None if _libc.syncfs(fd) == 0 else _libc_fault("syncfs", path)
    return Cursor(fd, path, dev), fault


def _retry_cold(
    paths: Sequence[str],
    sizes: Sequence[int],
    sample: _Sample,
    absent: dict[str, Fault],
    start_ns: int,
    first_pass_ns: int,
    clock: Clock,
    sleep: Callable[[float], None],
) -> tuple[float, int, int] | Fault | str:
    """Run the `COLD` retries of `prepare`, after a first fadvise pass that began at
    `start_ns` on `clock` and took `first_pass_ns`, and return the residency of
    `sample` and the nanoseconds from the first fadvise to the measurement that
    ended the retries, and the number of measured files. Returns why a file's
    residency is unknown or the `Fault` of a failed measurement. Each pass and
    measurement skips files that a pass found missing."""
    counts = [(0, 0)] * len(sample.paths)
    resident: Sequence[int] = range(len(sample.paths))
    wait_ns = _FIRST_WAIT_NS
    while True:
        for i in resident:
            got = _resident_bytes(sample.paths[i])
            if isinstance(got, Fault):
                return got
            counts[i] = got
        resident = [i for i in resident if counts[i][0]]
        pct = _percent(counts, sample)
        took_ns = clock.now_ns() - start_ns
        retried_ns = took_ns - first_pass_ns
        if pct <= COLD_MAX_PCT or retried_ns + wait_ns >= COLD_DEADLINE_NS:
            return pct, took_ns, len(sample.paths)
        sleep(wait_ns / 10**9)
        wait_ns = min(2 * wait_ns, _MAX_WAIT_NS)
        # time.sleep can return later than asked (its Python docs), so the cutoff
        # can pass during a wait that was to end before it. Then no pass follows,
        # but the sample is measured again, so cold_after_ns counts the wait.
        if clock.now_ns() - start_ns - first_pass_ns < COLD_DEADLINE_NS:
            before = len(absent)
            _pass(CachePolicy.COLD, paths, absent)
            if len(absent) != before:
                found = [(p, n) for p, n in zip(paths, sizes) if p not in absent]
                sample = _sample([p for p, _ in found], [n for _, n in found])
                if (blind := _blind_sample(sample)) is not None:
                    return blind
                counts = [(0, 0)] * len(sample.paths)
                resident = range(len(sample.paths))


def _warm_shortfall(paths: Sequence[str], pct: float) -> str:
    """Return why reading the sampled `paths` left residency at `pct`, below the
    floor."""
    unmappable = next((p for p in paths if _unmappable(p)), None)
    if unmappable is not None:
        return (
            f": the target serves {unmappable} with direct IO (mmap gave "
            "ENODEV), so no page stays cached"
        )
    sizes = [stat_size(p) for p in paths]
    if pct == 0.0 and any(isinstance(n, int) and n for n in sizes):
        return (
            ": the target dropped every cached page when the file was opened "
            "again, as FUSE does without keep_cache, so no phase can start "
            "warm here"
        )
    return f", below the warm floor of {WARM_MIN_PCT}"


def _blind(policy: CachePolicy, reason: str | None) -> CachePolicyUnmet:
    """Return the failure of a `COLD` or `WARM` policy whose residency `mincore`
    might not show, for `reason`."""
    cold = policy is CachePolicy.COLD
    return CachePolicyUnmet(
        ErrorKind.CACHE_NOT_COLD if cold else ErrorKind.CACHE_NOT_WARM,
        f"{policy.value} needs residency, which mincore might not show: {reason}",
    )


def _pass(
    policy: CachePolicy, paths: Sequence[str], absent: dict[str, Fault]
) -> list[int]:
    """Fadvise every file of `paths` with `fadvise_dontneed` for `COLD`, or read it
    once whole for `WARM`, and return their sizes in bytes, read with fstat on the
    fd the pass opens through `retry_listed`. A missing file adds its open fault
    to `absent` and has a zero in its size slot. Raises `IoError` (kind `io_error`,
    exit 4) naming the file, the syscall and the errno of the first storage error,
    as `cold preparation: open of <path> raised ESTALE`, with a close that failed
    after it, and naming the close for a failed close alone, by
    `faults.raise_faults`."""
    buf = bytearray(2**20)
    sizes: list[int] = []
    failed = functools.partial(_failed_pass, policy)
    for path in paths:
        if path in absent:
            sizes.append(0)
            continue
        if policy is CachePolicy.COLD:
            size, shut = fadvise_dontneed(path)
        else:
            fd = retry_listed(open_fd, path)
            if isinstance(fd, Fault):
                size, shut = fd, None
            else:
                size, shut = read_fd_and_close(
                    fd, path, functools.partial(_read_whole, buf, path), "fstat"
                )
        if missing(size) and shut is None:
            absent[path] = size
            sizes.append(0)
            continue
        raise_faults(size if isinstance(size, Fault) else None, shut, failed)
        assert not isinstance(size, Fault)
        sizes.append(size)
    return sizes


def _read_whole(buf: bytearray, path: str, fd: int) -> int | Fault:
    """Return the size of the `fd` of `path` by `fstat`, after reading it whole
    through `buf`, or the `Fault` of the read that failed."""
    size = os.fstat(fd).st_size
    try:
        while os.readv(fd, [buf]):
            pass
    except OSError as err:
        return classify(err, "read", path)
    return size


def _failed_pass(policy: CachePolicy, fault: Fault) -> IoError:
    """Return the failure of a `policy` pass over the files that met `fault`."""
    return IoError(f"{policy.value} preparation: {fault.text}")


def prepare(
    policy: CachePolicy,
    paths: Sequence[str],
    sizes: Sequence[int] | None = None,
    *,
    clock: Clock = _MONOTONIC,
    sleep: Callable[[float], None] = time.sleep,
) -> Prepared:
    """Bring the page cache for `paths` toward `policy` and return the residency after
    and the byte size of each path. `sizes`, when given, are those sizes, and
    otherwise `COLD` and `WARM` read each with fstat on the fd their pass opens and
    `AS_IS` stats each path. The passes skip a file whose open finds it missing.

    The residency is the percent of the files' bytes whose pages are resident, a
    partial last page counting only its file bytes, 0.0 for no bytes.
    A file the kernel will not map shared (`ENODEV`, as FUSE direct IO gives) counts
    as uncached. It is exact when there are at most `SAMPLE_FILES` (4,096) files.
    Otherwise it is estimated from the files under 4,096 positions spaced evenly
    through their bytes from a seeded start, which always include every file of at
    least 1/4,096 of the bytes, each position counting the resident fraction of the
    file under it, without bias. `sample_files` records how many files were measured.

    When `mincore` might not show the residency of a sampled file, because this process
    neither owns it, nor may write it, nor holds `CAP_FOWNER` over it, or because a
    `stat` or `open` of a file to measure fails, `AS_IS` returns
    `residency_before_pct` None with the reason in `residency_unknown`, as `stat of
    <path> raised ESTALE` for a storage error. After their first pass over the
    files, `COLD` and `WARM` raise `IoError` (kind `io_error`, exit 4)
    for such a storage error, as `cold preparation: stat of <path> raised EIO`,
    and `CachePolicyUnmet` (kind `cache_not_cold` or `cache_not_warm`, exit 3)
    naming the file and the reason otherwise. A process whose uid is the overflow
    uid counts as the owner of no file, since stat shows that uid for every owner
    with no mapping in its user namespace.

    `COLD` opens every path once to fadvise it with `POSIX_FADV_DONTNEED`, which
    leaves dirty pages, so the caller writes them back first, as the runner does by
    `sync_filesystems`, and records how long that first pass took in
    `first_pass_ns`. It then measures
    the sample. While residency is above 1.0 it calls `sleep` with a wait in seconds,
    fadvises every remaining file again, and measures again only the sampled files
    that still have a resident page unless a missing file changed the sample,
    first after 0.25 s, then after twice the last wait, at
    most 4 s, and starts no pass `COLD_DEADLINE_NS` (30 s) or more after the first
    pass ended. It records `drop_method` `fadvise` and, in `cold_after_ns`, how long
    after the first fadvise the last measurement ended. It never runs the site drop
    hook, which `run_drop_hook` runs once for the node. `WARM` reads every file once
    and then measures the sample. `AS_IS` only measures. No policy holds the
    residency to its limit here, because `revalidate` does that once for the node.
    The opens of the passes go through `retry_listed`, so a name that another node
    just created is found on NFS. A storage error in a `COLD` or `WARM` pass over
    the files, or in a map or `mincore` that measures a file raises `IoError`
    naming the path, the syscall and the errno, as `_pass` and `_map_shared` say. The `AS_IS` stats
    and the residency calls of an `AS_IS` or `WARM` measurement run through `pmap`,
    which makes the same calls on threads where they wait. The passes, the
    observability stats, which stop at the first file that `mincore` might not show,
    and the `COLD` measurements stay on this thread.
    """
    first_pass_ns = seen = None
    absent: dict[str, Fault] = {}
    match policy:
        case CachePolicy.COLD:
            start_ns = clock.now_ns()
            seen = _pass(policy, paths, absent)
            first_pass_ns = clock.now_ns() - start_ns
        case CachePolicy.WARM:
            seen = _pass(policy, paths, absent)
    if sizes is not None:
        known = list(sizes)
    elif seen is not None:
        known = seen
    else:
        stats = pmap(stat_size, paths)
        known = [n if isinstance(n, int) else 0 for n in stats]
        fault = next((n for n in stats if isinstance(n, Fault)), None)
        if fault is not None:
            return _unknown(policy, fault, known)
    found_paths, found_sizes = paths, known
    if absent:
        found = [(p, n) for p, n in zip(paths, known) if p not in absent]
        found_paths, found_sizes = [p for p, _ in found], [n for _, n in found]
    sample = _sample(found_paths, found_sizes)
    blind = _blind_sample(sample)
    if blind is not None:
        return _unknown(policy, blind, known)
    drop_method: DropMethod = "none"
    cold_after_ns = None
    sample_files = len(sample.paths)
    if first_pass_ns is None:
        counts = pmap(_resident_bytes, sample.paths)
        fault = next((c for c in counts if isinstance(c, Fault)), None)
        if fault is not None:
            return _unknown(policy, fault, known)
        pct = _percent([c for c in counts if not isinstance(c, Fault)], sample)
    else:
        drop_method = "fadvise"
        retried = _retry_cold(
            found_paths,
            found_sizes,
            sample,
            absent,
            start_ns,
            first_pass_ns,
            clock,
            sleep,
        )
        if isinstance(retried, (Fault, str)):
            return _unknown(policy, retried, known)
        pct, cold_after_ns, sample_files = retried
    info = CacheInfo(
        policy=policy.value,
        drop_method=drop_method,
        residency_before_pct=pct,
        cold_after_ns=cold_after_ns,
        sample_files=sample_files,
        first_pass_ns=first_pass_ns,
    )
    return Prepared(
        info,
        [None if p in absent else n for p, n in zip(paths, known)] if absent else known,
        missing=tuple(absent.values()),
    )


def _blind_sample(sample: _Sample) -> str | Fault | None:
    """Return the first reason that `mincore` might not show a file's residency."""
    fowner, overflow = _fowner_covers(), _overflow("uid")
    return next(
        (
            b
            for p in sample.paths
            if (b := _unobservable(p, fowner, overflow)) is not None
        ),
        None,
    )


def _unknown(policy: CachePolicy, reason: str | Fault, sizes: list[int]) -> Prepared:
    """Return the `AS_IS` preparation whose residency is unknown for `reason`, why
    `mincore` might not show it or the `Fault` of a measurement's `stat` or `open`,
    with the files' `sizes`. For `COLD` or `WARM`, raises `IoError` (kind
    `io_error`, exit 4) for a `Fault`, as a failed pass does, since a storage
    error says nothing of what the target can do, and `CachePolicyUnmet` (kind
    `cache_not_cold` or `cache_not_warm`, exit 3) for any other reason."""
    if policy is not CachePolicy.AS_IS:
        if isinstance(reason, Fault):
            raise _failed_pass(policy, reason)
        raise _blind(policy, reason)
    unknown = CacheInfo(
        policy=policy.value,
        drop_method="none",
        residency_before_pct=None,
        residency_unknown=reason.text if isinstance(reason, Fault) else reason,
    )
    return Prepared(unknown, sizes, reason if isinstance(reason, Fault) else None)


def revalidate(
    prepared: CacheInfo,
    measured: CacheInfo | Fault,
    paths: Sequence[str],
    sizes: Sequence[int],
) -> CacheInfo:
    """Return `prepared`, what `prepare` returned for some files, with the residency
    and `sample_files` of `measured`, an `AS_IS` measurement of `paths`, whose byte
    sizes are `sizes`, taken later. Raises `IoError` (kind `io_error`,
    exit 4) when `measured` is the `Fault` of a storage error that stopped the
    measurement, as a failed pass does. Raises `CachePolicyUnmet` (kind
    `cache_not_cold` or `cache_not_warm`, exit 3) when `measured` holds no
    residency, naming the reason, or when its residency is above 1.0 for a `cold`
    `prepared` or below 99.0 for a `warm` one whose sizes sum to more than 0. A
    warm shortfall names the first sampled file of `paths` that the kernel will not
    map shared, or says the target dropped every page on reopen when residency
    is 0.0, or else names the floor. Both limit failures hold
    `residency_before_pct=<value>`.
    """
    policy = CachePolicy(prepared.policy)
    if isinstance(measured, Fault):
        raise _failed_pass(policy, measured)
    pct = measured.residency_before_pct
    if pct is None:
        raise _blind(policy, measured.residency_unknown)
    reading = f"residency_before_pct={pct} after every preparation on the node"
    if policy is CachePolicy.COLD and pct > COLD_MAX_PCT:
        raise CachePolicyUnmet(
            ErrorKind.CACHE_NOT_COLD,
            f"{reading}, above the cold limit of {COLD_MAX_PCT}",
        )
    if policy is CachePolicy.WARM and pct < WARM_MIN_PCT and sum(sizes) > 0:
        sampled = _sample(paths, sizes).paths
        raise CachePolicyUnmet(
            ErrorKind.CACHE_NOT_WARM, reading + _warm_shortfall(sampled, pct)
        )
    return prepared.model_copy(
        update={"residency_before_pct": pct, "sample_files": measured.sample_files}
    )
