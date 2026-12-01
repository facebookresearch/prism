# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The CPU reads of the agent scenarios: `CpuReads`, which reads a rank's CPU
affinity, cgroup quotas, throttling, and run-queue waits around each phase for
its `cpu` doc, `LimitWatch`, which watches the cgroup files that change those
limits, and the cgroup v1 and v2 quota readers they use."""

from __future__ import annotations

import ctypes
import errno
import os
import resource
import struct
import sys
from collections.abc import Callable, Collection
from contextlib import suppress
from functools import partial
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Any, Literal, NamedTuple, TypedDict

from prism_bench.hostfiles import host_value
from prism_bench.scenarios.base import RunContext
from prism_bench.scenarios.child import ProcCpu, rusage_us
from prism_bench.scenarios.workers import Workers
from prism_bench.storage import clientstats
from prism_bench.storage.clientstats import (
    CgroupKind,
    CgroupMount,
    cgroup_dir,
    cgroup_kind,
    cgroup_line,
    cgroup_mounts,
    in_host_root,
    namespace_root,
    showing_mount,
    v1_line,
    v2_mount,
)


class AgentCpu(ProcCpu):
    """An agent's `ProcCpu` over its steady steps, with the user and system CPU
    time in whole microseconds of the child processes it waited for, such as git
    under `git_status` and `commit`."""

    child_user_us: int
    child_system_us: int


class CpuMax(TypedDict):
    """A cgroup's CPU quota, from cgroup v2 `cpu.max` or cgroup v1
    `cpu.cfs_quota_us` and `cpu.cfs_period_us`: the quota in microseconds per
    period, None for `max` or -1, which set no quota, and the period in
    microseconds, None with the quota for a cgroup v2 cgroup without the cpu
    controller, which has no `cpu.max` and no quota of its own."""

    quota_us: int | None
    period_us: int | None


CgroupVersion = Literal["v1", "v2"]
"""The cgroup version of the hierarchy whose files gave a quota."""


class CpuCgroup(NamedTuple):
    """Where a process reads its quota: its directory in the cgroup hierarchy that
    holds the cpu controller, the `/proc/self/cgroup` line that names it, its
    quota, the quota of each ancestor, `version`, the version of that
    hierarchy, None when the quota was not read, `ns_root`, whether the
    mount point is a cgroup below the hierarchy's root, so the cgroups above it
    are hidden, None without a directory, `root_inode`, the inode number of a
    cgroup v2 mount point that is such a namespace root, else None, and
    `inode`, the inode number of a cgroup v2 directory, else None."""

    path: Path | None
    line: str | None
    cpu_max: CpuMax | None
    ancestors: list[CpuMax | None] | None
    version: CgroupVersion | None
    ns_root: bool | None
    root_inode: int | None = None
    inode: int | None = None


def node_cpu(before: str, after: str, cpus: Collection[int]) -> float | None:
    """Return the busy share in percent of the CPUs `cpus` between two texts of
    `/proc/stat`, summed over their `cpu<N>` lines, or None when no tick passed.

    Busy is `user + nice + system + irq + softirq + steal`, and the total adds `idle`
    and `iowait`, so iowait counts as idle. `guest` and `guest_nice` are already inside
    `user` and `nice` (proc(5)), so they are not added.
    """

    def ticks(text: str) -> tuple[int, int]:
        busy = total = 0
        for line in text.splitlines():
            name, _, rest = line.partition(" ")
            if name[:3] == "cpu" and name[3:].isdigit() and int(name[3:]) in cpus:
                user, nice, system, idle, iowait, irq, softirq, steal = map(
                    int, rest.split()[:8]
                )
                cpu_busy = user + nice + system + irq + softirq + steal
                busy += cpu_busy
                total += cpu_busy + idle + iowait
        return busy, total

    (busy0, total0), (busy1, total1) = ticks(before), ticks(after)
    if total1 == total0:
        return None
    return 100 * (busy1 - busy0) / (total1 - total0)


def _cpu_doc(
    before: str | None,
    after: str | None,
    cpus: Collection[int],
    quota: CpuMax | None,
    ancestors: list[CpuMax | None] | None,
    line: str | None,
    ns_root: bool | None,
) -> dict[str, Any]:
    """Return a phase's `cpu` raw field from the `/proc/stat` texts around it, with
    `cpu_max_ancestors` only when the rank's cgroup is known, the rank's
    `/proc/self/cgroup` line that named its cgroup, and whether the mount point
    above it is a namespace root."""
    busy = None
    if before is not None and after is not None:
        busy = node_cpu(before, after, cpus)
    doc: dict[str, Any] = {
        "busy_pct": busy,
        "cpus": os.cpu_count(),
        "allowed_cpus": len(cpus),
        "cpu_max": quota,
        "cgroup": line,
        "cgroup_ns_root": ns_root,
    }
    if ancestors is not None:
        doc["cpu_max_ancestors"] = ancestors
    return doc


def rusage_delta(
    own: tuple[resource.struct_rusage, resource.struct_rusage],
    children: tuple[resource.struct_rusage, resource.struct_rusage],
) -> AgentCpu:
    """Return the user and system CPU time and the voluntary and involuntary
    context switches between the `own` readings, before and after, of
    `getrusage(RUSAGE_SELF)` of one process, and the user and system CPU time
    between its `children` readings of `getrusage(RUSAGE_CHILDREN)`."""
    a, b = rusage_us(own[1]), rusage_us(own[0])
    ca, cb = rusage_us(children[1]), rusage_us(children[0])
    return {
        "user_us": a["user_us"] - b["user_us"],
        "system_us": a["system_us"] - b["system_us"],
        "voluntary_switches": a["voluntary_switches"] - b["voluntary_switches"],
        "involuntary_switches": a["involuntary_switches"] - b["involuntary_switches"],
        "child_user_us": ca["user_us"] - cb["user_us"],
        "child_system_us": ca["system_us"] - cb["system_us"],
    }


def cpu_max(cgroup: Path | None) -> CpuMax | None:
    """Return the `cpu.max` of the cgroup v2 directory `cgroup`, no quota and no
    period when its `cgroup.controllers` lacks `cpu`, since the kernel then creates
    no `cpu.max` and the nearest ancestor with the controller governs it
    (Documentation/admin-guide/cgroup-v2.rst), or None when `cgroup` is None or
    neither file can be read, so a cgroup without a quota and one not read never
    look alike."""
    if cgroup is None:
        return None
    try:
        quota, period = host_value(cgroup / "cpu.max").split()
    except OSError:
        try:
            controllers = host_value(cgroup / "cgroup.controllers").split()
        except OSError:
            return None
        return None if "cpu" in controllers else {"quota_us": None, "period_us": None}
    return {
        "quota_us": None if quota == "max" else int(quota),
        "period_us": int(period),
    }


def ancestor_cpu_max(cgroup: Path | None) -> list[CpuMax | None] | None:
    """Return the `cpu_max` of each ancestor of the cgroup v2 directory `cgroup`,
    parent first, None for an ancestor whose file cannot be read, or None when
    `cgroup` is None or no `v2_mount` shows this process's cgroup. A parent's
    quota caps its children, so the rank's own `cpu.max` alone does not bound
    its CPUs. The list stops at the `v2_mount` point, such as `/sys/fs/cgroup`,
    or `/sys/fs/cgroup/unified` on a hybrid host. When
    that is the host's root cgroup, which has no `cpu.max` and no `cgroup.type`,
    it adds nothing. Otherwise the mount point is the top cgroup of a cgroup
    namespace, such as a container's own cgroup: the list holds its `cpu_max`,
    unless it is `cgroup` itself, and then None, because the ancestors above it
    are hidden (Documentation/admin-guide/cgroup-v2.rst)."""
    mount = v2_mount()
    if cgroup is None or mount is None:
        return None
    root = mount.point
    found = [cpu_max(d) for d in cgroup.parents if root in d.parents]
    if namespace_root():
        found += [None] if cgroup == root else [cpu_max(root), None]
    return found


def cfs_quota(cgroup: Path) -> CpuMax | None:
    """Return the quota of the cgroup v1 directory `cgroup`, `cpu.cfs_quota_us` per
    `cpu.cfs_period_us`, with quota None for -1, which sets no quota
    (Documentation/scheduler/sched-bwc.rst), or None when either file cannot be
    read."""
    try:
        quota = int(host_value(cgroup / "cpu.cfs_quota_us"))
        period = int(host_value(cgroup / "cpu.cfs_period_us"))
    except OSError:
        return None
    return {"quota_us": None if quota < 0 else quota, "period_us": period}


def cfs_ancestors(cgroup: Path, top: Path) -> list[CpuMax | None]:
    """Return the `cfs_quota` of each ancestor of the cgroup v1 directory `cgroup`
    below the mount point `top` of its hierarchy, parent first, as
    `ancestor_cpu_max` does on cgroup v2. When `top` is the root cgroup of the
    hierarchy, which alone has a `release_agent` file
    (Documentation/admin-guide/cgroup-v1/cgroups.rst) and takes no quota
    (kernel/sched/core.c, tg_set_cfs_bandwidth), it adds nothing. Otherwise
    `top` is a cgroup below the root, as in a container that mounts only its own
    cgroup or has its own cgroup namespace: the list ends with its `cfs_quota`,
    unless it is `cgroup` itself, and then None, because the cgroups above it
    are hidden."""
    found = [cfs_quota(d) for d in cgroup.parents if top in d.parents]
    if not (top / "release_agent").exists():
        found += [None] if cgroup == top else [cfs_quota(top), None]
    return found


def _inode(path: Path) -> int | None:
    """Return the inode number of `path`, or None when it cannot be read. The
    node host and a container in a cgroup namespace see one cgroup directory
    with one inode number, so a collector on the host can name the same one."""
    try:
        return path.stat().st_ino
    except OSError:
        return None


LIMIT_FILES = (
    "cpu.max",
    "cpu.max.burst",
    "cpuset.cpus",
    "cpuset.cpus.exclusive",
    "cpuset.cpus.partition",
    "cgroup.subtree_control",
)
"""The cgroup v2 files whose writes change the CPU limits of a cgroup or of
the cgroups below it: its quota, its burst, its cpuset, the CPUs it takes for
itself alone and the partition that makes them its own, and the controllers
it enables for its children, since disabling `cpu` there removes a child's
`cpu.max` with no write to that file (Documentation/admin-guide/cgroup-v2.rst).
`cpuset.cpus.effective` is left out, since the kernel derives it and gave no
inotify event when a parent's `cpuset.cpus` write changed it (Linux 6.16,
measured)."""

SHARE_FILES = ("cpu.weight", "cpu.weight.nice", "cpu.idle")
"""The cgroup v2 files whose writes change a cgroup's share of CPU time under
contention but no limit: its weight, the same weight on the nice scale, and
whether it runs only on CPU time that no other cgroup wants."""

MEMBER_FILES = ("cgroup.procs", "cgroup.threads")
"""The cgroup v2 files through which a write moves a process or a thread into
a cgroup. A move out of a cgroup writes the files of the cgroup it goes to,
so a watch of these files of the rank's own cgroup sees a move back into it,
and not a move out (Linux 6.16, measured)."""

_IN_MODIFY = 0x2
"""The inotify(7) event of a write to a watched file. A watch gets other events
it did not ask for: `IN_UNMOUNT` (0x2000), `IN_Q_OVERFLOW` (0x4000), with wd
-1, and `IN_IGNORED` (0x8000), when the kernel removes a watch, as when the
watched file goes."""


class LimitWatch:
    """An inotify(7) watch, armed when it is made, of the `LIMIT_FILES` and the
    `SHARE_FILES` that exist in the cgroup v2 directory `cgroup` and in each
    ancestor up to the `v2_mount` point, so the levels a process sees from
    inside its cgroup namespace, and of the `MEMBER_FILES` of `cgroup` alone.
    It counts the events of each group of files apart. On Linux 6.16 the
    kernel gave one `IN_MODIFY` event for each write to such a file, with or
    without `O_TRUNC`, a write of the value already there included, made by a
    shell, by `systemctl set-property`, from the host while the watch was
    armed inside a cgroup namespace, and through another cgroup2 mount
    (measured). inotify(7) merges an event into the last unread one when the
    two are the same, so writes to one file with no other event between them
    and no read of the queue between them give one event. It gave none for
    a value it derives, a file removed by a controller disabled in the
    parent, or a removed cgroup, so the watch records that files were
    written, not every change or every write. Any other event, an overflow of
    the queue, which drops the events after it, a watch the kernel removed, an
    unmounted file system, or a descriptor no watch holds, means writes may have
    gone unseen, so it closes the watch and its counts give None from then on,
    never a count that a lost event could make too low. Without a cgroup v2
    directory, as off Linux, or when inotify or a watch cannot be set up,
    nothing is armed."""

    def __init__(self, cgroup: Path | None) -> None:
        self.cgroup = cgroup
        self._fd: int | None = None
        self._groups: dict[int, tuple[str, ...]] = {}
        self._events = dict.fromkeys((LIMIT_FILES, SHARE_FILES, MEMBER_FILES), 0)
        mount = None if cgroup is None else v2_mount()
        if cgroup is None or mount is None:
            return
        top = mount.point
        levels = [cgroup, *(d for d in cgroup.parents if top in (d, *d.parents))]
        watched = [
            *((d / name, LIMIT_FILES) for d in levels for name in LIMIT_FILES),
            *((d / name, SHARE_FILES) for d in levels for name in SHARE_FILES),
            *((cgroup / name, MEMBER_FILES) for name in MEMBER_FILES),
        ]
        libc = ctypes.CDLL(None, use_errno=True)
        fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if fd < 0:
            return
        for path, group in watched:
            wd = libc.inotify_add_watch(fd, os.fsencode(path), _IN_MODIFY)
            # A level whose parent does not enable a controller has none of its
            # controller files, so ENOENT there means no limit there. Every
            # cgroup has its `MEMBER_FILES`, and any other failure leaves the
            # watch incomplete (Documentation/admin-guide/cgroup-v2.rst).
            # A failed call returns -1, the wd of an overflow, so only a watch
            # that exists gets a group.
            if wd >= 0:
                self._groups[wd] = group
            elif group is MEMBER_FILES or ctypes.get_errno() != errno.ENOENT:
                os.close(fd)
                return
        self._fd = fd

    def writes(self) -> int | None:
        """Return the events on the `LIMIT_FILES` that the watch has queued
        since it was armed, or None when nothing is armed, the watch was
        closed, a read of its queue failed, or the queue held an event that is
        no write to a watched file, such as an overflow (`IN_Q_OVERFLOW`). It
        counts events, not writes: 0 means no write was seen, and repeated
        writes to one file between two reads of the queue, with no other event
        between them, merge into one. Raises nothing."""
        return self._count(LIMIT_FILES)

    def share_writes(self) -> int | None:
        """Return the events on the `SHARE_FILES` as `writes` does. Raises
        nothing."""
        return self._count(SHARE_FILES)

    def member_writes(self) -> int | None:
        """Return the events on the `MEMBER_FILES` as `writes` does. Raises
        nothing."""
        return self._count(MEMBER_FILES)

    def _count(self, group: tuple[str, ...]) -> int | None:
        """Read the queue and return the events of `group` so far, None when
        nothing is armed, or when the read failed or met an event that is no
        write to a watched file, either of which closes the watch."""
        if self._fd is None:
            return None
        while True:
            try:
                buf = os.read(self._fd, 65536)
            except BlockingIOError:
                return self._events[group]
            except OSError:
                with suppress(OSError):
                    self.close()
                return None
            off = 0
            while off < len(buf):
                # inotify(7): a struct inotify_event is wd, mask, cookie, and len,
                # 16 bytes, then len bytes of name.
                wd, mask, _, size = struct.unpack_from("iIII", buf, off)
                off += 16 + size
                if mask != _IN_MODIFY or wd not in self._groups:
                    with suppress(OSError):
                        self.close()
                    return None
                self._events[self._groups[wd]] += 1

    def close(self) -> None:
        """Close the watch if it is armed. Its counts give None afterwards,
        even if the close fails. A failed close raises its `OSError`."""
        fd, self._fd = self._fd, None
        if fd is not None:
            os.close(fd)


def v1_cgroup(controller: str, line: str) -> tuple[Path, CgroupMount] | None:
    """Return the directory of the cgroup that the `/proc/self/cgroup` line `line`
    names, under the `showing_mount` v1 mount whose super options name `controller`,
    with that mount, or None when no such mount shows it."""
    path = line.split(":", 2)[2]
    v1 = [m for m in cgroup_mounts() or [] if not m.v2 and controller in m.options]
    mount = showing_mount(v1, path)
    if mount is None:
        return None
    return mount.point / PurePosixPath(path).relative_to(mount.root), mount


def cpu_cgroup(kind: CgroupKind | None) -> CpuCgroup:
    """Return where this process reads its quota on a host whose cgroup layout is
    `kind`. On a `v1` or `hybrid` host whose `/proc/self/cgroup` puts `cpu` on a
    v1 hierarchy, that is the directory under the `showing_mount` v1 mount whose
    super options name `cpu` for the process's cgroup, its `cfs_quota`, and
    its `cfs_ancestors`, version `v1`, with that line, and whether the mount
    point lacks `release_agent`, so cgroups above it are hidden, and nothing but
    the line when no such mount shows it. Otherwise it is `cgroup_dir`, its
    `cpu_max`, its `ancestor_cpu_max`, version `v2`, the `0::` line, and
    `namespace_root`, with the mount point's inode number when it is one and
    the directory's inode number. A
    process in the host's root cgroup (`in_host_root`) has no quota and no
    ancestors. The version is None whenever the quota was
    not read. Raises nothing."""
    line = v1_line("cpu") if kind in ("v1", "hybrid") else None
    if line is None:
        cgroup = cgroup_dir()
        if in_host_root(cgroup):
            quota: CpuMax | None = {"quota_us": None, "period_us": None}
        else:
            quota = cpu_max(cgroup)
        v2: CgroupVersion | None = None if quota is None else "v2"
        ns_root = None if cgroup is None else namespace_root()
        ancestors = ancestor_cpu_max(cgroup)
        mount = v2_mount() if ns_root else None
        root = None if mount is None else _inode(mount.point)
        own = None if cgroup is None else _inode(cgroup)
        return CpuCgroup(
            cgroup, cgroup_line(), quota, ancestors, v2, ns_root, root, own
        )
    found = v1_cgroup("cpu", line)
    if found is None:
        return CpuCgroup(None, line, None, None, None, None)
    cgroup, mount = found
    quota = cfs_quota(cgroup)
    return CpuCgroup(
        cgroup,
        line,
        quota,
        cfs_ancestors(cgroup, mount.point),
        None if quota is None else "v1",
        not (mount.point / "release_agent").exists(),
    )


def throttled_usec(cgroup: Path | None, stat: str) -> int | None:
    """Return the throttled time in µs of the file `stat` of the cgroup directory
    `cgroup`, its `throttled_usec` on cgroup v2, or its `throttled_time`, in ns,
    on cgroup v1 (Documentation/scheduler/sched-bwc.rst), or None when `cgroup`
    is None, the file cannot be read, or the line is absent. In `cpu.stat` it is
    the total time the cgroup's own quota held its tasks back, absent when the
    cpu controller is off (Documentation/admin-guide/cgroup-v2.rst).
    `cpu.stat.local`, which cgroup v1 lacks, holds the cgroup's own throttled
    time, whose scope the kernel defines (unverified here which kernels have the
    file and whether it counts an ancestor's quota)."""
    if cgroup is None:
        return None
    try:
        text = host_value(cgroup / stat)
    except OSError:
        return None
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        if key == "throttled_usec":
            return int(value)
        if key == "throttled_time":
            return int(value) // 1000
    return None


def run_delay_ns(pid: int | None) -> Callable[[], int | None]:
    """Return a read, for `RunContext.read_around`, of the ns that the threads
    of process `pid`, this process when None, have spent runnable and waiting
    on a run queue: the second field of each
    `/proc/<pid>/task/<tid>/schedstat` summed over its threads
    (Documentation/scheduler/sched-stats.rst). Each call keeps the set of
    thread ids it found. A call returns None when a file cannot be read or
    parsed, as on a kernel without CONFIG_SCHED_INFO, where the file is
    missing, off Linux, or after the process ended, and when a thread id that
    the call before it found is missing. A thread that ends takes its wait
    out of the sum, which would then undercount, so the rise over a phase,
    from the read before it to the read after it, is null when a thread of
    the first read is gone at the second, as it is when the sum falls. A
    thread id that the kernel gives again to a new thread within one phase,
    which needs the ids to wrap around, is not seen. Nor is a thread that
    starts after one read and ends before the next, which is in neither set,
    so its wait is not counted: `agent.session` starts no thread during a
    phase, but a library that an agent calls may. Raises nothing."""
    tasks = clientstats.ROOT / "proc" / ("self" if pid is None else str(pid)) / "task"
    last: frozenset[str] = frozenset()

    def read() -> int | None:
        nonlocal last
        before, last = last, frozenset()
        try:
            tids = frozenset(os.listdir(tasks))
            total = sum(
                int((tasks / t / "schedstat").read_text().split()[1]) for t in tids
            )
        except (OSError, ValueError, IndexError):
            return None
        last = tids
        return total if tids and before <= tids else None

    return read


def limits_digest(found: CpuCgroup, cpus: Collection[int]) -> int:
    """Return a 64-bit digest of what bounds a process's CPUs: `found`, its
    cgroup and the quotas `cpu_cgroup` read there and above it, and its CPU
    affinity `cpus`, so two reads with one digest saw the same limits. Raises
    nothing."""
    path = None if found.path is None else str(found.path)
    text = repr([path, *found[1:], sorted(cpus)])
    return int.from_bytes(sha256(text.encode()).digest()[:8], "big")


def _limits_now(kind: CgroupKind | None) -> int:
    """Return the `limits_digest` of this process's limits as it reads them now
    on a host whose cgroup layout is `kind`. Raises nothing."""
    return limits_digest(cpu_cgroup(kind), allowed_cpus())


LIMITS_READ = "cpu_limits"
"""The name of the `RunContext.read_around` read of `_limits_now`, which gives
each phase's `cpu` doc its `limits_held`."""

LIMIT_WRITES = "cpu_limit_writes"
"""The name of the `RunContext.read_around` read of `LimitWatch.writes`, whose
read after each phase gives the phase's `cpu` doc its `limit_writes`, a count
of inotify events, in which writes to one file between reads merge."""

SHARE_WRITES = "cpu_share_writes"
"""The name of the `RunContext.read_around` read of `LimitWatch.share_writes`,
whose read after each phase gives the phase's `cpu` doc its `share_writes`."""

PROCS_WRITES = "cgroup_procs_writes"
"""The name of the `RunContext.read_around` read of `LimitWatch.member_writes`,
whose read after each phase gives the phase's `cpu` doc its `procs_writes`."""

PROCS_LISTED = "cgroup_procs_listed"
"""The name of the `RunContext.read_around` read of `CpuReads._listed`,
whose reads before and after each phase give the phase's `cpu` doc its
`procs_listed`."""


RUN_DELAY_READ = "run_delay"
"""The start of the name of the `RunContext.read_around` read of `run_delay_ns`
of agent k, `run_delay:<k>`, whose rise over each phase gives the phase's
`cpu` doc its `run_delay_ns` entry for that agent."""


THROTTLE_STATS = {"cpu.stat": "throttled_us", "cpu.stat.local": "throttled_local_us"}
"""The steady `cpu` doc's key for the rise of `throttled_usec` in each file of
the rank's cgroup, which the runner reads outside the phase window through
`RunContext.read_around`."""


def counter_rise(before: int | None, after: int | None) -> int | None:
    """Return `after - before` of a counter, or None when either read failed or
    the counter fell, as a counter of a cgroup made anew between the reads
    does."""
    if before is None or after is None or after < before:
        return None
    return after - before


class CpuReads:
    """What an agent scenario's rank reads of the CPUs that it and its agents
    run on, for the `cpu` doc of a phase's raw doc: `cpus`, its CPU affinity,
    its cgroup and the quotas there and above it, read once when made, in
    setup, and the reads that the runner takes around each phase through
    `RunContext.read_around`. It closes `watch`, the scenario's `LimitWatch`,
    when the watch does not watch the cgroup v2 directory that holds the quota.
    The scenario's release closes it too. `procs_listed` looks for the pids of
    `workers`."""

    def __init__(self, ctx: RunContext, watch: LimitWatch, workers: Workers) -> None:
        self.cpus = allowed_cpus()
        self._kind = cgroup_kind()
        self._found = found = cpu_cgroup(self._kind)
        if found.version != "v2" or found.path != watch.cgroup:
            watch.close()
        self._limits = limits_digest(found, self.cpus)
        self._watch = watch
        self._workers = workers
        for stat in THROTTLE_STATS:
            ctx.read_around(stat, partial(throttled_usec, found.path, stat))
        ctx.read_around(LIMITS_READ, partial(_limits_now, self._kind))
        ctx.read_around(LIMIT_WRITES, watch.writes)
        ctx.read_around(SHARE_WRITES, watch.share_writes)
        ctx.read_around(PROCS_WRITES, watch.member_writes)
        ctx.read_around(PROCS_LISTED, self._listed)

    def doc(
        self,
        ctx: RunContext,
        phase: str,
        run_delay: list[int | None],
        *,
        throttle: bool,
    ) -> dict[str, Any]:
        """Return the `cpu` doc of `phase`, with `run_delay` as its
        `run_delay_ns`, and with `throttle` the rise of each `THROTTLE_STATS`
        counter over the phase."""
        found = self._found
        doc = _cpu_doc(
            *ctx.proc_stat[phase],
            self.cpus,
            found.cpu_max,
            found.ancestors,
            found.line,
            found.ns_root,
        )
        doc["cgroup_layout"] = self._kind
        doc["quota_cgroup"] = found.version
        if found.root_inode is not None:
            doc["cgroup_root_inode"] = found.root_inode
        if found.inode is not None:
            doc["cgroup_inode"] = found.inode
        reads = ctx.counter_reads[phase]
        before, after = reads[LIMITS_READ]
        doc["limits_held"] = before == after == self._limits
        doc["limit_writes"] = reads[LIMIT_WRITES][1]
        doc["share_writes"] = reads[SHARE_WRITES][1]
        doc["procs_writes"] = reads[PROCS_WRITES][1]
        listed = reads[PROCS_LISTED]
        doc["procs_listed"] = None if None in listed else all(listed)
        doc["run_delay_ns"] = run_delay
        if throttle:
            for stat, key in THROTTLE_STATS.items():
                doc[key] = counter_rise(*reads[stat])
        return doc

    def _listed(self) -> int | None:
        """Return 1 when the `cgroup.procs` of the rank's own cgroup v2
        directory, the one its `LimitWatch` watches, lists the rank's pid and
        the pid of each of its agents, else 0, or None when no watch is armed
        or the file cannot be read. The agents run from setup until verify,
        after the last phase, and one that ends sooner fails the run, so at
        every phase edge each agent's pid is listed unless it moved. Raises
        nothing."""
        cgroup = self._watch.cgroup
        if cgroup is None or self._watch.writes() is None:
            return None
        try:
            listed = host_value(cgroup / "cgroup.procs").split()
        except OSError:
            return None
        pids = [os.getpid(), *self._workers.pids]
        return int(all(str(pid) in listed for pid in pids))


def allowed_cpus() -> set[int]:
    """The CPUs this process may run on, every CPU off Linux, which has no affinity.
    `prism launch --ranks cpu` counts them too."""
    # Under Slurm's task/cgroup a rank and its agents share only its task's CPUs.
    if sys.platform == "linux":
        return os.sched_getaffinity(0)
    return set(range(os.cpu_count() or 1))
