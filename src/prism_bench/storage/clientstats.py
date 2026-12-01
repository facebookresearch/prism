# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The client side of each node: NFS counters from `/proc/self/mountstats`, the one
module that parses it, Lustre llite stats, locks, RPC limits, grants, and free
space, the statfs of a target, the CPU, network, memory, dentry cache, client
module, and mount facts of the node, the cgroup layout and memory controller of
this process, and its IO counters. The runner reads them once per run and around
each phase, and `check_copy_offload` checks that an NFSv4.2 server did a
`copy_file_range` itself."""

import os
import platform
import sys
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Literal, NamedTuple, TypeVar, get_args

from prism_bench.command import run_bounded
from prism_bench.errors import RequirementMissing
from prism_bench.evidence import CLIENT_MODULES
from prism_bench.hostfiles import host_listing, host_value
from prism_bench.record import (
    CgroupMemory,
    ClientCounters,
    CopyOffload,
    DentryState,
    FactName,
    FactSource,
    LdlmNamespace,
    LliteCount,
    ModuleIdentity,
    MountState,
    NfsCalls,
    NfsPerCall,
    NicBytes,
    NodeCounters,
    NodeFacts,
    NodeMount,
    OpClass,
    OscState,
    PerRankRecord,
    ScanOp,
    Statfs,
    TransportDelta,
)
from prism_bench.storage.faults import (
    Fault,
    classify,
    listed_names,
    read_whole_and_close,
)
from prism_bench.storage.posix import (
    MOUNTINFO,
    MountEntry,
    mount_entry,
    parse_options,
    unescape,
)

ROOT = Path("/")
_PF_KTHREAD = 0x00200000  # include/linux/sched.h


class NfsOp(NamedTuple):
    """The counters of one per-op line of a mountstats block, cumulative since mount.

    The fields are the first, second, and fourth to ninth numbers of the line, and
    `errors` is 0 on a line of eight numbers, which kernels before statvers 1.1 print
    (net/sunrpc/stats.c, rpc_clnt_show_stats). The skipped third is timeouts.
    """

    ops: int
    trans: int
    bytes_sent: int
    bytes_recv: int
    queue_ms: int
    rtt_ms: int
    execute_ms: int
    errors: int


def _nfs_block(text: str, mount_point: str) -> list[list[str]] | None:
    """Return the split lines after the `device` line of the block of `text`, the
    contents of `/proc/self/mountstats`, mounted on `mount_point`.

    Octal escapes in the block's mount point are decoded, and of two blocks on one
    mount point the later wins, since it hides the earlier. Returns None when no
    block is mounted on `mount_point` or its fstype is neither `nfs` nor `nfs4`.
    """
    block: list[list[str]] | None = None
    mine = False
    for line in text.splitlines():
        fields = line.split()
        if fields[:1] == ["device"]:
            # "device <source> mounted on <mount point> with fstype <type> ..."
            # (fs/proc_namespace.c, show_vfsstat)
            mine = unescape(fields[4]) == mount_point
            if mine:
                block = [] if fields[7] in ("nfs", "nfs4") else None
        elif mine and block is not None:
            block.append(fields)
    return block


NFS_EVENTS = (
    "inode_revalidate",
    "dentry_revalidate",
    "data_invalidate",
    "attr_invalidate",
    "vfs_open",
    "vfs_lookup",
    "vfs_access",
    "vfs_update_page",
    "vfs_read_page",
    "vfs_read_pages",
    "vfs_write_page",
    "vfs_write_pages",
    "vfs_getdents",
    "vfs_setattr",
    "vfs_flush",
    "vfs_fsync",
    "vfs_lock",
    "vfs_release",
    "congestion_wait",
    "setattr_trunc",
    "extend_write",
    "silly_rename",
    "short_read",
    "short_write",
    "delay",
    "pnfs_read",
    "pnfs_write",
)
"""The counters of the `events:` line of a mountstats block, in the kernel's order
(include/linux/nfs_iostat.h, enum nfs_stat_eventcounters)."""


class Transport(NamedTuple):
    """The counters of one `xprt:` line of a mountstats block, cumulative since the
    transport was made, each None when the line's protocol does not print it:
    `req_u` and `bklog_u` sum, over the sends, the requests outstanding and the
    backlog queue length at each send, `max_slots` is the most slots ever in use,
    and `sending_u` and `pending_u` sum the sending and pending queue lengths, which
    a line before statvers 1.1 lacks (net/sunrpc/xprt.c, xprt_request_transmit)."""

    proto: str
    connects: int | None
    sends: int | None
    recvs: int | None
    bad_xids: int | None
    req_u: int | None
    bklog_u: int | None
    max_slots: int | None
    sending_u: int | None
    pending_u: int | None


_TCP = (
    "srcport",
    "bind_count",
    "connects",
    "connect_time",
    "idle_time",
    "sends",
    "recvs",
    "bad_xids",
    "req_u",
    "bklog_u",
    "max_slots",
    "sending_u",
    "pending_u",
)
_XPRT_FIELDS = {"tcp": _TCP, "udp": _TCP[:2] + _TCP[5:]}
"""The numbers after the protocol of an `xprt:` line, by protocol, as
net/sunrpc/xprtsock.c prints them, where `connects` is the connect count. Another
protocol, such as `rdma`, prints its own fields, which are not read."""


class NfsBlock(NamedTuple):
    """The counters of one NFS block of `/proc/self/mountstats`: the per-op counters
    keyed by op name such as `READ`, the numbers of the `events:` line, None when
    the block has none, and the transports in print order."""

    ops: dict[str, NfsOp]
    events: tuple[int, ...] | None
    transports: tuple[Transport, ...]


def _transport(proto: str, numbers: list[str]) -> Transport:
    got = dict(zip(_XPRT_FIELDS.get(proto, ()), map(int, numbers)))
    return Transport(proto, *(got.get(f) for f in Transport._fields[1:]))


def parse_nfs_block(text: str, mount_point: str) -> NfsBlock | None:
    """Return the counters of the block of `text`, the contents of
    `/proc/self/mountstats`, mounted on `mount_point`, or None when no NFS block is
    mounted there, as `_nfs_block` decides. Pure, and raises nothing on well-formed
    text."""
    block = _nfs_block(text, mount_point)
    if block is None:
        return None
    ops = {}
    events = None
    transports = []
    in_ops = False
    for fields in block:
        if fields == ["per-op", "statistics"]:
            in_ops = True
        elif in_ops and fields:
            name, n = fields[0].removesuffix(":"), [int(f) for f in fields[1:]]
            errors = n[8] if len(n) > 8 else 0
            ops[name] = NfsOp(n[0], n[1], n[3], n[4], n[5], n[6], n[7], errors)
        elif fields[:1] == ["events:"]:
            events = tuple(int(f) for f in fields[1:])
        elif fields[:1] == ["xprt:"]:
            transports.append(_transport(fields[1], fields[2:]))
    return NfsBlock(ops, events, tuple(transports))


def parse_nfs_ops(text: str, mount_point: str) -> dict[str, NfsOp] | None:
    """Return the per-op counters of `parse_nfs_block`, keyed by op name such as
    `READ`, or None when it returns None. Pure."""
    block = parse_nfs_block(text, mount_point)
    return None if block is None else block.ops


def parse_mount_opts(text: str, mount_point: str) -> dict[str, str] | None:
    """Return the `opts:` line of the block of `text`, the contents of
    `/proc/self/mountstats`, mounted on `mount_point`, as a dict with a valueless
    option mapped to `""` and each value as the kernel prints it. `lookupcache` is
    `all` when the line leaves it out. Returns None when no NFS block is mounted
    there, as `_nfs_block` decides, or the block has no `opts:` line. Pure."""
    block = _nfs_block(text, mount_point)
    line = next((f for f in block or [] if f[:1] == ["opts:"]), None)
    if line is None:
        return None
    opts = parse_options(line[1])
    # The kernel prints the attribute cache times even at their defaults, but
    # lookupcache only when it is not the default, all (fs/nfs/super.c,
    # nfs_show_mount_options; nfs(5), lookupcache).
    opts.setdefault("lookupcache", "all")
    return opts


DATA_OPS = frozenset(
    {"READ", "READ_PLUS", "WRITE", "COMMIT", "ALLOCATE", "DEALLOCATE", "COPY", "CLONE"}
)
"""The ops on file contents. A Linux client reads with `READ_PLUS` instead of `READ`
from an NFSv4.2 server that supports it (inferred from fs/nfs/nfs4proc.c).
`ALLOCATE` and `DEALLOCATE` serve fallocate(2), and `COPY` and `CLONE` copy or share
a file range on the server without moving it through the client."""
STATE_OPS = frozenset(
    {
        "NULL",
        "RENEW",
        "SEQUENCE",
        "SETCLIENTID",
        "SETCLIENTID_CONFIRM",
        "EXCHANGE_ID",
        "CREATE_SESSION",
        "DESTROY_SESSION",
        "DESTROY_CLIENTID",
        "BIND_CONN_TO_SESSION",
        "RECLAIM_COMPLETE",
        "GET_LEASE_TIME",
        "SERVER_CAPS",
        "FSINFO",
        "PATHCONF",
        "FS_LOCATIONS",
        "SECINFO_NO_NAME",
        "TEST_STATEID",
        "FREE_STATEID",
        "FSID_PRESENT",
        "DELEGRETURN",
        "LAYOUTRETURN",
        "GETDEVICEINFO",
        "LAYOUTSTATS",
        "LAYOUTERROR",
    }
)
"""The ops the NFS client sends on its own, to keep its lease, session, and state, to
probe the server at mount, or to return a delegation the server recalls (inferred
from fs/nfs/nfs4proc.c and fs/nfs/nfs4state.c), and the pNFS upkeep ops, which carry
no file data. `LAYOUTRETURN` gives back a layout, unasked or on a server recall, and
`GETDEVICEINFO` looks up the address of a device a layout names (RFC 8881, sections
18.44 and 18.40). `LAYOUTSTATS` and `LAYOUTERROR` report IO statistics and data
server errors to the metadata server (RFC 7862, sections 15.7 and 15.6). Every other
op counts as use of the mount, so an op this list does not name, such as one a newer
kernel adds, errs toward use."""


class MountCounters(NamedTuple):
    """The `NfsOp` fields of one op class summed over its ops outside `STATE_OPS`,
    cumulative since mount."""

    ops: int
    trans: int
    queue_ms: int
    rtt_ms: int
    execute_ms: int


def _op_class(name: str) -> OpClass | None:
    if name in STATE_OPS:
        return None
    return "data" if name in DATA_OPS else "metadata"


def _class_sums(ops: dict[str, NfsOp]) -> dict[OpClass, MountCounters]:
    zero = MountCounters(0, 0, 0, 0, 0)
    sums: dict[OpClass, MountCounters] = {"data": zero, "metadata": zero}
    for name, op in ops.items():
        if (c := _op_class(name)) is not None:
            picked = (op.ops, op.trans, op.queue_ms, op.rtt_ms, op.execute_ms)
            sums[c] = MountCounters(*(s + n for s, n in zip(sums[c], picked)))
    return sums


def parse_mountstats(
    text: str, mount_point: str
) -> dict[OpClass, MountCounters] | None:
    """Return the counters of the NFS mount on `mount_point` in `text`, the contents
    of `/proc/self/mountstats`, summed per op class: `data` over `DATA_OPS` and
    `metadata` over every other op outside `STATE_OPS`, always both and in that
    order. Splitting the classes keeps metadata RPCs queued behind data out of an
    average that data RPCs dominate. Returns None when `parse_nfs_ops` does. Pure."""
    ops = parse_nfs_ops(text, mount_point)
    return None if ops is None else _class_sums(ops)


def _fell(before: dict[str, NfsOp], after: dict[str, NfsOp]) -> bool:
    """Whether a per-op counter fell between `before` and `after`, two
    `parse_nfs_ops` readings of one mount: a field of an op of `before` is lower in
    `after`, or the op is missing from it. A remount resets every op of the mount,
    so then no per-op delta of the pair is known, even of an op that rose. An op
    missing from `before` counts from 0. Pure."""
    return any(
        name not in after or any(n < o for o, n in zip(op, after[name], strict=True))
        for name, op in before.items()
    )


def used_ops(
    before: dict[str, NfsOp], after: dict[str, NfsOp]
) -> dict[str, int] | Literal["unknown"]:
    """Return how many more times each op outside `STATE_OPS` ran in `after` than in
    `before`, two `parse_nfs_ops` readings of one mount, keyed by op name in name
    order and holding only the ops that rose, or `unknown` when a counter `_fell`,
    since the fall can hide an op that ran. An op missing from `before` counts
    from 0. Pure."""
    if _fell(before, after):
        return "unknown"
    rises = {
        name: op.ops - (before[name].ops if name in before else 0)
        for name, op in sorted(after.items())
        if name not in STATE_OPS
    }
    return {name: n for name, n in rises.items() if n > 0}


def read_mountstats(mount_point: str) -> dict[OpClass, MountCounters] | None:
    """Return `parse_mountstats` of this process's `/proc/self/mountstats` for
    `mount_point`. Raises `OSError` unmapped when the file is unreadable."""
    return parse_mountstats(host_listing("/proc/self/mountstats"), mount_point)


def counters_delta(
    before: dict[OpClass, MountCounters] | None,
    after: dict[OpClass, MountCounters] | None,
    node: int,
    target: int | None,
) -> list[ClientCounters]:
    """Return the counters of `node` on `target` between the readings `before` and
    `after`, one entry per op class with `data` first, or one entry with every
    counter None when either reading is None or a sum of `after` is below the
    same sum of `before`, as after a remount.

    `rpc_retrans` is transmissions minus ops. Each `*_mean_ns` is the summed ms
    times 10**6 over ops, and None at 0 ops. `queue_mean_ns` is the kernel's queue
    column, the wait on the client before the RPC is sent, so it separates client
    time from the round trip to the server in `rtt_mean_ns` (net/sunrpc/stats.c,
    rpc_count_iostats_metrics).
    """
    if (
        before is None
        or after is None
        or any(n < o for c in after for o, n in zip(before[c], after[c], strict=True))
    ):
        return [ClientCounters(node=node, target=target)]
    entries = []
    for c, counters in after.items():
        ops, trans, queue_ms, rtt_ms, execute_ms = (
            a - b for a, b in zip(counters, before[c])
        )
        means = [
            None if ops == 0 else ms * 10**6 / ops
            for ms in (queue_ms, rtt_ms, execute_ms)
        ]
        entries.append(
            ClientCounters(
                node=node,
                target=target,
                op_class=c,
                rpc_ops=ops,
                rpc_retrans=trans - ops,
                queue_mean_ns=means[0],
                rtt_mean_ns=means[1],
                exe_mean_ns=means[2],
            )
        )
    return entries


def read_nfs_block(mount_point: str) -> NfsBlock | None:
    """Return `parse_nfs_block` of `/proc/self/mountstats` for `mount_point`. It
    does not stat the mount, because a stat sends a GETATTR once the attribute cache
    has expired, as it always has under `actimeo=0` or `noac` (nfs(5), "Data and
    metadata coherence"; fs/nfs/inode.c, nfs_getattr). Raises `OSError` unmapped
    when the file is unreadable."""
    return parse_nfs_block(host_listing("/proc/self/mountstats"), mount_point)


def read_mount_ops(mount_point: str) -> dict[str, NfsOp] | None:
    """Return the per-op counters of `read_nfs_block`, or None when it returns
    None."""
    block = read_nfs_block(mount_point)
    return None if block is None else block.ops


def read_nfs_ops(path: str) -> dict[str, NfsOp] | None:
    """Return `read_mount_ops` for the mount that holds `path`, as `mount_entry`
    finds it, or None when that mount is not NFS. Raises `OSError` unmapped when
    either file is unreadable."""
    mount = mount_entry(host_listing(MOUNTINFO), os.path.realpath(path))
    return read_mount_ops(mount.mount_point)


def _rise(before: dict[str, NfsOp], after: dict[str, NfsOp], name: str) -> NfsOp:
    zero = NfsOp(0, 0, 0, 0, 0, 0, 0, 0)
    pairs = zip(after.get(name, zero), before.get(name, zero), strict=True)
    return NfsOp(*(new - old for new, old in pairs))


def _calls(d: NfsOp) -> NfsCalls:
    return NfsCalls(
        ops=d.ops,
        bytes_sent=d.bytes_sent,
        bytes_recv=d.bytes_recv,
        rtt_sum_ns=d.rtt_ms * 10**6,
        execute_sum_ns=d.execute_ms * 10**6,
        errors=d.errors,
    )


class LliteStat(NamedTuple):
    """One counter of a llite `stats` file, cumulative since mount: its sample count,
    its unit, such as `bytes` or `usecs`, and the sum of its samples, None for a
    counter that prints only its count."""

    samples: int
    unit: str
    total: int | None


LLITE_DIRS = ("sys/kernel/debug/lustre/llite", "proc/fs/lustre/llite")
"""Where a Lustre client keeps one directory per mount with its `stats`: debugfs, as
a Lustre 2.15 client does, which only root can read, and procfs, as older clients
did (inferred from lustre/llite/lproc_llite.c)."""


def parse_llite(text: str) -> dict[str, LliteStat]:
    """Return the counters of `text`, a llite `stats` file, keyed by name. A counter
    line is `<name> <count> samples [<unit>]`, followed by min, max, and sum for a
    counter that keeps them (lustre/obdclass/lprocfs_status.c,
    lprocfs_stats_seq_show), and other lines, such as `snapshot_time`, are skipped.
    Pure."""
    stats = {}
    for line in text.splitlines():
        f = line.split()
        if len(f) >= 4 and f[2] == "samples":
            total = int(f[6]) if len(f) > 6 else None
            stats[f[0]] = LliteStat(int(f[1]), f[3].strip("[]"), total)
    return stats


LDLM_DIR = "sys/fs/lustre/ldlm/namespaces"
"""Where a Lustre client keeps one directory per lock namespace, each named
`<fsname>-<target>-<type>-<id>`, which any user can read (lustre/ldlm/
ldlm_resource.c)."""

OSC_DIRS = ("sys/fs/lustre/osc", "proc/fs/lustre/osc")
"""Where a Lustre client keeps one directory per object storage client, each named
`<fsname>-OST<index>-osc-<id>`, which any user can read: sysfs, which holds
`kbytesavail` on Lustre 2.15, and procfs, which holds `cur_grant_bytes` there
(lustre/obdclass/lprocfs_status.c and lustre/osc/lproc_osc.c)."""

MDC_DIR = "sys/fs/lustre/mdc"
"""Where a Lustre client keeps one directory per metadata client, with its
`max_rpcs_in_flight`, which any user can read (lustre/mdc/lproc_mdc.c)."""


def _fsname(source: str) -> str:
    """Return the filesystem name of a Lustre `source`, `<nids>:/<fsname>` with an
    optional subdirectory."""
    return source.rpartition(":/")[2].partition("/")[0]


def _unreadable(fault: Fault) -> str:
    """Return `fault` in words, marked `(needs root)` for EACCES or EPERM, as a
    debugfs directory that only root may read gives."""
    return fault.text + (" (needs root)" if fault.errno in ("EACCES", "EPERM") else "")


def read_llite(source: str) -> dict[str, LliteStat] | str:
    """Return `parse_llite` of the `stats` of the llite directory for the Lustre mount
    of `source` under the first of `LLITE_DIRS` this process can list. A directory
    is named `<fsname>-<id>`. Otherwise return why the stats are not read: each
    directory's listing error, as `listdir of /sys/kernel/debug/lustre/llite raised
    EACCES (needs root)`, joined by `; `, that none or several directories match,
    since two mounts of one filesystem cannot be told apart, or the error of the
    read of `stats`, including `EILSEQ` for invalid UTF-8."""
    fsname = _fsname(source)
    why = []
    for d in LLITE_DIRS:
        names, fault = listed_names(ROOT / d)
        if fault is not None:
            why.append(_unreadable(fault))
            continue
        mine = [n for n in names if n.rpartition("-")[0] == fsname]
        if len(mine) != 1:
            return f"{len(mine)} llite directories of {fsname} in {ROOT / d}"
        path = ROOT / d / mine[0] / "stats"
        got, shut = read_whole_and_close(path)
        if isinstance(got, Fault):
            return _unreadable(got)
        if shut is not None:
            return _unreadable(shut)
        try:
            stats = got.decode("utf-8")
        except UnicodeDecodeError:
            return _unreadable(Fault("read", "EILSEQ", str(path)))
        return parse_llite(stats)
    return "; ".join(why)


def _int(rel: str) -> int | None:
    """Return the integer in file `rel` under `ROOT`, or None when it is
    unreadable."""
    text = root_text(rel)
    return None if text is None else int(text)


def read_ldlm(fsname: str) -> dict[str, LdlmNamespace] | None:
    """Return the `LdlmNamespace` of each lock namespace of filesystem `fsname`
    under `LDLM_DIR`, by name, or None when the directory is unreadable."""
    names, fault = listed_names(ROOT / LDLM_DIR)
    if fault is not None:
        return None
    namespaces = {}
    for n in sorted(names):
        if n.startswith(f"{fsname}-"):
            # Lustre 2.15 prints lru_max_age in ms (ldlm_resource.c,
            # lru_max_age_show).
            max_age_ms = _int(f"{LDLM_DIR}/{n}/lru_max_age")
            namespaces[n] = LdlmNamespace(
                lock_count=_int(f"{LDLM_DIR}/{n}/lock_count"),
                lru_size=_int(f"{LDLM_DIR}/{n}/lru_size"),
                lock_unused_count=_int(f"{LDLM_DIR}/{n}/lock_unused_count"),
                lru_max_age_ns=None if max_age_ms is None else max_age_ms * 10**6,
            )
    return namespaces


class OscReading(NamedTuple):
    """One object storage client's `cur_grant_bytes` and its `kbytesavail` in bytes,
    each None when its file is unreadable."""

    grant_bytes: int | None
    avail_bytes: int | None


def _osc_int(name: str, file: str) -> int | None:
    """Return the integer in `file` of object storage client `name` under the first
    of `OSC_DIRS` that has it, or None."""
    return next(
        (v for d in OSC_DIRS if (v := _int(f"{d}/{name}/{file}")) is not None), None
    )


def read_osc(fsname: str) -> dict[str, OscReading] | str:
    """Return the `OscReading` of each object storage client of filesystem `fsname`
    listed under the first of `OSC_DIRS`, by name, or why that directory is
    unlistable, as `listdir of /sys/fs/lustre/osc raised EACCES (needs root)`."""
    names, fault = listed_names(ROOT / OSC_DIRS[0])
    if fault is not None:
        return _unreadable(fault)
    readings = {}
    for n in sorted(names):
        if n.startswith(f"{fsname}-OST"):
            kbytes = _osc_int(n, "kbytesavail")
            readings[n] = OscReading(
                _osc_int(n, "cur_grant_bytes"),
                None if kbytes is None else kbytes * 1024,
            )
    return readings


def read_mdc(fsname: str) -> dict[str, int | None] | None:
    """Return the `max_rpcs_in_flight` of each metadata client of filesystem
    `fsname` under `MDC_DIR`, by name, or None when the directory is unreadable."""
    names, fault = listed_names(ROOT / MDC_DIR)
    if fault is not None:
        return None
    return {
        n: _int(f"{MDC_DIR}/{n}/max_rpcs_in_flight")
        for n in sorted(names)
        if n.startswith(f"{fsname}-")
    }


class ClientReading(NamedTuple):
    """One reading of a mount's client counters: its NFS per-op counters or its llite
    stats, each None when the mount has none or they are unreadable, why a Lustre
    mount's llite stats are unread, its `read_ldlm` and `read_mdc`, the
    monotonic time `at_ns` of the reading, None when the reader did not
    stamp it, the NFS block's `events` and `transports`, None off NFS, a
    Lustre mount's `read_osc`, None off Lustre, and the `read_statfs` of the
    reader's target, None when the reader did not read it."""

    nfs: dict[str, NfsOp] | None
    llite: dict[str, LliteStat] | None
    llite_unreadable: str | None = None
    ldlm: dict[str, LdlmNamespace] | None = None
    mdc: dict[str, int | None] | None = None
    at_ns: int | None = None
    events: tuple[int, ...] | None = None
    transports: tuple[Transport, ...] | None = None
    osc: dict[str, OscReading] | str | None = None
    statfs: Statfs | str | None = None


def read_statfs(path: str) -> Statfs | str:
    """Return the `Statfs` of `path`, or why its statvfs failed, as `statvfs of
    /mnt/nfs raised ESTALE`. A filesystem that counts no inodes, such as btrfs,
    gives 0 for both inode counts (statfs(2))."""
    try:
        st = os.statvfs(path)
    except OSError as err:
        return _unreadable(classify(err, "statvfs", path))
    return Statfs(
        inodes_total=st.f_files,
        inodes_free=st.f_ffree,
        avail_bytes=st.f_bavail * st.f_frsize,
        total_bytes=st.f_blocks * st.f_frsize,
    )


def read_client(mount: MountEntry) -> ClientReading:
    """Return the client counters of `mount`: `read_nfs_block` for an `nfs` or
    `nfs4` mount, `read_llite`, `read_ldlm`, `read_mdc`, and `read_osc` for a
    `lustre` mount, and none otherwise. Raises `OSError` unmapped when
    `/proc/self/mountstats` is unreadable."""
    if mount.fs_type in ("nfs", "nfs4"):
        block = read_nfs_block(mount.mount_point)
        if block is None:
            return ClientReading(None, None)
        return ClientReading(
            block.ops, None, events=block.events, transports=block.transports
        )
    if mount.fs_type == "lustre":
        llite = read_llite(mount.source)
        fsname = _fsname(mount.source)
        return ClientReading(
            None,
            None if isinstance(llite, str) else llite,
            llite if isinstance(llite, str) else None,
            read_ldlm(fsname),
            read_mdc(fsname),
            osc=read_osc(fsname),
        )
    return ClientReading(None, None)


def client_delta(
    before: ClientReading, after: ClientReading, node: int, target: int | None
) -> list[ClientCounters]:
    """Return the counters of `node` on `target` between two `read_client` readings
    of one mount. On NFS they are `counters_delta` of the op class sums, each entry
    with `calls` holding its class's ops whose calls rose, in name order. The
    kernel counts an error only on a completed call (net/sunrpc/stats.c,
    rpc_count_iostats_metrics), so no op has errors without calls. When a per-op
    counter `_fell`, as after a remount, one entry has every counter None, as
    for a mount without per-op stats.
    Otherwise one entry has every counter None, and `llite` holds each llite
    counter whose samples rose when both readings have llite stats, else
    `llite_unreadable` holds why a reading has none. `ldlm` and
    `mdc_max_rpcs_in_flight` are `after`'s, and every entry's `interval_ns` is
    the time between the readings' `at_ns`, None when either has none. An NFS
    entry's `rpc_depth_mean` is its calls' summed `execute_sum_ns` over
    `interval_ns`, None without an interval above 0. Pure."""
    interval = (
        None
        if before.at_ns is None or after.at_ns is None
        else after.at_ns - before.at_ns
    )
    if before.nfs is not None and after.nfs is not None:
        if _fell(before.nfs, after.nfs):
            return [ClientCounters(node=node, target=target, interval_ns=interval)]
        calls: dict[OpClass, dict[str, NfsCalls]] = {"data": {}, "metadata": {}}
        for name in sorted(after.nfs):
            d = _rise(before.nfs, after.nfs, name)
            if (c := _op_class(name)) is not None and d.ops > 0:
                calls[c][name] = _calls(d)
        sums = counters_delta(
            _class_sums(before.nfs), _class_sums(after.nfs), node, target
        )
        entries = []
        for c, e in zip(calls, sums, strict=True):
            busy_ns = sum(n.execute_sum_ns for n in calls[c].values())
            update = {
                "calls": calls[c],
                "interval_ns": interval,
                "rpc_depth_mean": busy_ns / interval if interval else None,
            }
            entries.append(e.model_copy(update=update))
        return entries
    llite = None
    if before.llite is not None and after.llite is not None:
        llite = {}
        for name, stat in sorted(after.llite.items()):
            old = before.llite.get(name, LliteStat(0, stat.unit, 0))
            if stat.samples > old.samples:
                total = None
                if stat.total is not None:
                    total = stat.total - (old.total or 0)
                llite[name] = LliteCount(
                    samples=stat.samples - old.samples,
                    bytes=total if stat.unit == "bytes" else None,
                    time_ns=None
                    if total is None or stat.unit != "usecs"
                    else total * 1000,
                )
    return [
        ClientCounters(
            node=node,
            target=target,
            llite=llite,
            llite_unreadable=None
            if llite is not None
            else after.llite_unreadable or before.llite_unreadable,
            ldlm=after.ldlm,
            mdc_max_rpcs_in_flight=after.mdc,
            interval_ns=interval,
        )
    ]


_FELL = "counter fell between readings"


def _per_send(total: int | None, sends: int | None) -> float | None:
    return None if total is None or not sends else total / sends


def _transport_deltas(
    before: tuple[Transport, ...], after: tuple[Transport, ...]
) -> list[TransportDelta] | str:
    """Return the `TransportDelta` of each transport between two readings, matched
    by position, or why they cannot be matched."""
    if len(before) != len(after):
        return f"transport count changed from {len(before)} to {len(after)}"
    deltas = []
    for i, (old, new) in enumerate(zip(before, after)):
        if old.proto != new.proto:
            return f"transport {i} changed from {old.proto} to {new.proto}"
        pairs = zip(old[1:], new[1:])
        rises = [None if o is None or n is None else n - o for o, n in pairs]
        if any(r < 0 for r in rises if r is not None):
            return _FELL
        d = Transport(new.proto, *rises)
        deltas.append(
            TransportDelta(
                proto=d.proto,
                connects=d.connects,
                sends=d.sends,
                recvs=d.recvs,
                bad_xids=d.bad_xids,
                slots_mean=_per_send(d.req_u, d.sends),
                backlog_mean=_per_send(d.bklog_u, d.sends),
                sending_mean=_per_send(d.sending_u, d.sends),
                pending_mean=_per_send(d.pending_u, d.sends),
                max_slots=new.max_slots,
            )
        )
    return deltas


def _reason(*readings: object) -> str | None:
    """Return the first of `readings` that is a reason why a source is unread,
    a str, or None."""
    return next((r for r in readings if isinstance(r, str)), None)


def mount_state_delta(
    before: ClientReading, after: ClientReading, node: int, target: int | None
) -> MountState:
    """Return the `MountState` of `node` on `target` between two `read_client`
    readings of one mount, with the `statfs` of each reading. On NFS,
    `state_calls` holds each op of `STATE_OPS` whose calls rose, in name order,
    `events` the rise of every counter of `NFS_EVENTS`, zeros kept, and
    `transports` one `TransportDelta` per transport. When a counter fell, a
    per-op counter of any op for `state_calls`, or the transports differ in
    count or protocol, that field is None and `unread` says why. Off NFS those fields are None. On Lustre, `osc` holds an `OscState` for
    each object storage client of `after`, its values before the phase None when
    it appeared during the phase, or is None when either reading has no OSC state
    and `unread` says why. A statfs that failed is None, and `unread` says why.
    Pure."""
    unread = {}
    if (why := _reason(after.statfs, before.statfs)) is not None:
        unread["statfs"] = why
    state_calls = events = transports = osc = None
    if before.nfs is None or after.nfs is None:
        old, new = before.osc, after.osc
        if isinstance(old, dict) and isinstance(new, dict):
            absent = OscReading(None, None)
            osc = {
                n: OscState(
                    grant_bytes_before=old.get(n, absent).grant_bytes,
                    grant_bytes_after=r.grant_bytes,
                    avail_bytes_before=old.get(n, absent).avail_bytes,
                    avail_bytes_after=r.avail_bytes,
                )
                for n, r in new.items()
            }
        elif (why := _reason(new, old)) is not None:
            unread["osc"] = why
    else:
        if _fell(before.nfs, after.nfs):
            unread["state_calls"] = _FELL
        else:
            state_calls = {
                name: _calls(d)
                for name in sorted(after.nfs)
                if name in STATE_OPS
                and (d := _rise(before.nfs, after.nfs, name)).ops > 0
            }
        if before.events is not None and after.events is not None:
            rises = [new - old for old, new in zip(before.events, after.events)]
            if min(rises, default=0) < 0:
                unread["events"] = _FELL
            else:
                events = dict(zip(NFS_EVENTS, rises))
        if before.transports is not None and after.transports is not None:
            got = _transport_deltas(before.transports, after.transports)
            if isinstance(got, str):
                unread["transports"] = got
            else:
                transports = got
    return MountState(
        node=node,
        target=target,
        statfs_before=None if isinstance(before.statfs, str) else before.statfs,
        statfs_after=None if isinstance(after.statfs, str) else after.statfs,
        state_calls=state_calls,
        events=events,
        transports=transports,
        osc=osc,
        unread=unread,
    )


def with_per_call(c: ClientCounters, entries: int) -> ClientCounters:
    """Return `c` with `per_call` mapping each `ScanOp` in its `calls` to its
    `NfsPerCall` over the readings' `interval_ns`, in which the ranks of `c`'s
    node and target listed `entries` entries, or `c` unchanged when it has no
    `calls` or no `interval_ns` above 0. The calls are counted between the two
    readings, not over the phase's `wall_ns`, so they are divided by the time
    between those readings. Pure."""
    if c.calls is None or not c.interval_ns:
        return c
    per_call = {
        op: NfsPerCall(
            calls_per_s=n.ops * 10**9 / c.interval_ns,
            entries_per_call=entries / n.ops,
            bytes_recv_per_call=n.bytes_recv / n.ops,
            rtt_per_call_ns=n.rtt_sum_ns / n.ops,
            execute_per_call_ns=n.execute_sum_ns / n.ops,
        )
        for op in sorted(get_args(ScanOp))
        if (n := c.calls.get(op)) is not None
    }
    return c.model_copy(update={"per_call": per_call})


CgroupKind = Literal["v2", "v1", "hybrid", "none"]
"""How the host mounts cgroups, from `/proc/self/mountinfo`: only `cgroup2`, only
`cgroup` (v1) hierarchies with controllers, both, or no cgroups, as on every host
that is not Linux and on a Linux kernel built without them."""

_V1_FLAGS = frozenset(
    {"rw", "ro", "xattr", "none", "noprefix", "clone_children", "cpuset_v2_mode"}
)
"""The super options of a cgroup v1 mount that name no controller
(Documentation/admin-guide/cgroup-v1/cgroups.rst), beside `name=` and
`release_agent=`."""


class CgroupMount(NamedTuple):
    """A `cgroup` or `cgroup2` mount of `/proc/self/mountinfo`: its mount point
    under `ROOT`, the cgroup it shows, whether it is v2, and its super options,
    which name the controllers of a v1 hierarchy."""

    point: Path
    root: str
    v2: bool
    options: frozenset[str]

    def controllers(self) -> frozenset[str]:
        """Return the controllers that the super options of a v1 mount name,
        empty for a named hierarchy such as `name=systemd`, which only groups
        processes."""
        return frozenset(
            o
            for o in self.options
            if o not in _V1_FLAGS and not o.startswith(("name=", "release_agent="))
        )


def cgroup_mounts() -> list[CgroupMount] | None:
    """Return the cgroup mounts of `/proc/self/mountinfo`, or None when it cannot
    be read. A cgroup line that holds a byte that is not UTF-8 is left out, since
    PRISM opens files under its mount point. `host_listing` gives such a byte as
    `\\xNN`, and the kernel writes a backslash as `\\134` (fs/proc_namespace.c,
    mangle), so only such a byte puts `\\x` in a line."""
    try:
        text = host_listing(ROOT / "proc/self/mountinfo")
    except OSError:
        return None
    found = []
    for line in text.splitlines():
        fields = line.split()
        # proc_pid_mountinfo(5): the optional fields end at a lone "-", followed by
        # the filesystem type, the source, and the super options.
        sep = fields.index("-", 6)
        fs_type = fields[sep + 1]
        if fs_type in ("cgroup", "cgroup2") and "\\x" not in line:
            # Only cgroup lines are unescaped, since a host can list thousands of
            # mounts and this runs around every phase.
            fields = [unescape(f) for f in fields]
            options = fields[sep + 3]
            point = ROOT / fields[4].lstrip("/")
            v2 = fs_type == "cgroup2"
            found.append(
                CgroupMount(point, fields[3], v2, frozenset(options.split(",")))
            )
    return found


def cgroup_kind() -> CgroupKind | None:
    """Return how this host mounts cgroups: `none` off Linux, which has no
    cgroups, and on a Linux kernel without them, which has no `/proc/self/cgroup`
    (cgroups(7)). Else it comes from the filesystem types of the cgroup mounts of
    `/proc/self/mountinfo`, leaving out v1 mounts that name no controller, such
    as `name=systemd`: `v2` for `cgroup2` only, `v1` for `cgroup` only, and
    `hybrid` for both. Return None when mountinfo cannot be read or shows no such
    mount, as in a container without `/sys/fs/cgroup`, where the process still
    has a cgroup that may hold a quota."""
    if sys.platform != "linux":
        return "none"
    mounts = cgroup_mounts()
    if mounts is None:
        return None
    if not (ROOT / "proc/self/cgroup").exists():
        return "none"
    v2 = {m.v2 for m in mounts if m.v2 or m.controllers()}
    if not v2:
        return None
    return "hybrid" if len(v2) == 2 else "v2" if True in v2 else "v1"


def showing_mount(mounts: list[CgroupMount], path: str) -> CgroupMount | None:
    """Return the mount of `mounts`, all of one hierarchy, that shows the cgroup
    `path`: of those whose root holds it, the one with the shortest root, which
    shows the most ancestors, the first listed on a tie. A host may mount a
    hierarchy more than once, such as a container runtime's mount of one pod's
    subtree beside `/sys/fs/cgroup`, and the first listed need not show the
    process. Return None when no root holds the path, as for a mount whose root
    lies outside the process's cgroup namespace."""
    holders = [m for m in mounts if PurePosixPath(path).is_relative_to(m.root)]
    return min(holders, key=lambda m: len(PurePosixPath(m.root).parts), default=None)


def v2_mount() -> CgroupMount | None:
    """Return the `showing_mount` cgroup2 mount of `/proc/self/mountinfo` for this
    process's cgroup, the `0::` path of `cgroup_line`. Without a `0::` line it is
    the first cgroup2 mount, and when mountinfo cannot be read or lists none, the
    hierarchy's usual mount point `/sys/fs/cgroup`, root `/`."""
    v2 = [m for m in cgroup_mounts() or [] if m.v2]
    if not v2:
        return CgroupMount(ROOT / "sys/fs/cgroup", "/", True, frozenset())
    line = cgroup_line()
    if line is None:
        return v2[0]
    return showing_mount(v2, line[3:])


def _cgroup_lines() -> list[str]:
    """Return the lines of `/proc/self/cgroup`. Raises `OSError` unmapped when the
    file cannot be read, with errno `EILSEQ` when it is not UTF-8."""
    return host_value(ROOT / "proc/self/cgroup").splitlines()


def _v2_line(lines: list[str]) -> str | None:
    return next((line for line in lines if line.startswith("0::")), None)


def cgroup_line() -> str | None:
    """Return the `0::` line of `/proc/self/cgroup`, the process's cgroup v2 path
    as its cgroup namespace shows it, or None when that file cannot be read or has
    no such line (cgroups(7)). A cgroup v1 host can print a `0::` line too, so
    `cpu_cgroup` reads the line only where the cpu controller is not on a v1
    hierarchy."""
    try:
        return _v2_line(_cgroup_lines())
    except OSError:
        return None


def cgroup_dir() -> Path | None:
    """Return this process's cgroup v2 directory under the `v2_mount` that
    shows it, from `cgroup_line`, or None when either gives none."""
    line, mount = cgroup_line(), v2_mount()
    if line is None or mount is None:
        return None
    return mount.point / PurePosixPath(line[3:]).relative_to(mount.root)


def namespace_root() -> bool:
    """Whether the `v2_mount` point is the top cgroup of a cgroup namespace,
    such as a container's own cgroup, rather than the host's root cgroup: the
    root cgroup has no `cgroup.type` and no `cpu.max`, and every other cgroup has
    `cgroup.type` (Documentation/admin-guide/cgroup-v2.rst)."""
    mount = v2_mount()
    if mount is None:
        return False
    return (mount.point / "cgroup.type").exists() or (mount.point / "cpu.max").exists()


def in_host_root(cgroup: Path | None) -> bool:
    """Whether the cgroup v2 directory `cgroup` is the host's root cgroup: the
    `v2_mount` point, which `/proc/self/mountinfo` shows mounted from `/`,
    holds `cgroup.controllers`, and is no `namespace_root`. The root cgroup takes
    no quota and has no `cpu.max` (Documentation/admin-guide/cgroup-v2.rst)."""
    mount = v2_mount()
    return (
        mount is not None
        and mount in [m for m in cgroup_mounts() or [] if m.v2]
        and mount.root == "/"
        and cgroup == mount.point
        and (cgroup / "cgroup.controllers").exists()
        and not namespace_root()
    )


def _v1_line(lines: list[str], controller: str) -> str | None:
    for line in lines:
        if controller in line.split(":", 2)[1].split(","):
            return line
    return None


def v1_line(controller: str) -> str | None:
    """Return the `/proc/self/cgroup` line whose v1 controllers include
    `controller` (cgroups(7)), or None when the file cannot be read or has no
    such line."""
    try:
        return _v1_line(_cgroup_lines(), controller)
    except OSError:
        return None


class MemoryReading(NamedTuple):
    """One reading of a cgroup v2 memory controller: the `0::` line of the
    cgroup, whether its mount shows a cgroup namespace's top, `memory.max`, None
    for `max`, `memory.current`, `memory.peak`, None on a kernel before 5.19,
    which lacks it, and each `memory.events` key's count."""

    cgroup: str
    ns_root: bool
    max_bytes: int | None
    current: int
    peak: int | None
    events: dict[str, int]


def read_memory_cgroup() -> MemoryReading | str:
    """Return the `MemoryReading` of this process's cgroup v2 directory,
    `cgroup_dir`, or why there is none to read: no cgroups on the host, the
    memory controller on a cgroup v1 hierarchy, whose files it does not read,
    no `0::` line in a readable file, no cgroup2 mount that shows the cgroup,
    the host's root cgroup, which has no limit and no `memory.current`, a cgroup
    without the memory controller, or a file's read error."""
    kind = cgroup_kind()
    if kind == "none":
        return "no cgroups on this host"
    try:
        lines = _cgroup_lines()
    except OSError as err:
        return _unreadable(classify(err, "read", err.filename))
    if kind in ("v1", "hybrid") and _v1_line(lines, "memory") is not None:
        return "memory controller on a cgroup v1 hierarchy"
    line = _v2_line(lines)
    if line is None:
        return "no cgroup v2 line in /proc/self/cgroup"
    cgroup = cgroup_dir()
    if cgroup is None:
        return f"no cgroup2 mount shows {line[3:]}"
    if in_host_root(cgroup):
        return "process in the host root cgroup, which has no memory limit"
    if not (cgroup / "memory.current").exists():
        return f"memory controller not enabled for {cgroup}"
    peak = cgroup / "memory.peak"
    try:
        current, limit, events = (
            host_value(cgroup / f)
            for f in ("memory.current", "memory.max", "memory.events")
        )
        peak_text = host_value(peak) if peak.exists() else None
    except OSError as err:
        return _unreadable(classify(err, "read", err.filename))
    return MemoryReading(
        cgroup=line,
        ns_root=namespace_root(),
        max_bytes=None if limit == "max\n" else int(limit),
        current=int(current),
        peak=None if peak_text is None else int(peak_text),
        events={k: int(n) for k, n in map(str.split, events.splitlines())},
    )


class NodeReading(NamedTuple):
    """One reading of a node's cumulative counters: its busy and total CPU ticks,
    each interface's received and sent bytes, the memory in use, the CPU pressure
    `some` total in microseconds, and the `DELEGRETURN` op count of each NFS mount
    point that counts it, each None when its file is unreadable, the monotonic
    time `at_ns` of the reading, its `read_dentries` and `read_memory_cgroup`,
    and the reading process's network namespace and whether it is the host
    init's, as `NodeCounters` holds them."""

    cpu_ticks: tuple[int, int] | None
    net: dict[str, tuple[int, int]] | None
    mem_used_bytes: int | None
    cpu_some_us: int | None
    delegreturns: dict[str, int] | None
    at_ns: int
    dentries: DentryState | str
    memory: MemoryReading | str
    netns: str | None = None
    netns_host: bool | None = None


def root_text(rel: str) -> str | None:
    """Return the text of the file at `rel` under `ROOT`, or None when it cannot
    be read or is not UTF-8. Raises nothing."""
    try:
        return host_value(ROOT / rel)
    except OSError:
        return None


def root_listing(rel: str) -> str | None:
    """Return `host_listing` of the file at `rel` under `ROOT`, or None when it
    cannot be read. Raises nothing."""
    try:
        return host_listing(ROOT / rel)
    except OSError:
        return None


def _link(rel: str) -> str | None:
    try:
        return os.readlink(ROOT / rel)
    except OSError:
        return None


def _meminfo(text: str) -> dict[str, int]:
    """Return each `/proc/meminfo` field in bytes, from its value in kB."""
    fields = {}
    for line in text.splitlines():
        name, _, value = line.partition(":")
        fields[name] = int(value.split()[0]) * (1024 if value.endswith("kB") else 1)
    return fields


def read_proc_io() -> bytes | None:
    """Return the text of this process's `/proc/self/io`, or None where it cannot be
    read, as off Linux. The file is a seq_file far shorter than 4096 bytes, which
    returns its whole text to the first read(2), so a reading counts one read
    call."""
    try:
        with open("/proc/self/io", "rb", buffering=0) as f:
            return f.read(4096)
    except OSError:
        return None


DENTRY_STATE = "proc/sys/fs/dentry-state"
"""The node's dentry cache counts (proc_sys_fs(5))."""


def read_dentries() -> DentryState | str:
    """Return the `DentryState` of `DENTRY_STATE` under `ROOT`, from its first,
    second, and fifth fields, or why it is unreadable. A kernel before 5.0
    prints 0 in the fifth field, which counts negative dentries since 5.0
    (fs/dcache.c)."""
    path = ROOT / DENTRY_STATE
    try:
        fields = host_value(path).split()
    except OSError as err:
        return _unreadable(classify(err, "read", path))
    return DentryState(
        dentries=int(fields[0]),
        dentries_unused=int(fields[1]),
        dentries_negative=int(fields[4]),
    )


def read_node(nfs_mounts: Sequence[str], now_ns: int) -> NodeReading:
    """Return this node's counters at the monotonic time `now_ns`, from `/proc/stat`,
    `/proc/net/dev`, `/proc/meminfo`, `/proc/pressure/cpu`, and, for the NFS mount
    points `nfs_mounts`, `/proc/self/mountstats`, which it reads without a stat of
    any mount, as `read_nfs_block` does. Raises nothing for an unreadable file,
    whose field is None. `cpu_some_us` is None on a kernel without pressure stall
    information, where the file is missing or its read fails with `EOPNOTSUPP`.
    `delegreturns` is None when `nfs_mounts` is empty, and leaves out a mount point
    whose block is absent, not NFS, or has no `DELEGRETURN` line. `netns` is the
    target of `/proc/self/ns/net`, and `netns_host` whether it equals that of
    the host's init, `/proc/1/ns/net` when this process is in the initial PID
    namespace. It is None when either link is unreadable, as PID 1's is to a
    process that may not trace it (proc(5), /proc/pid/ns), and when this process
    is in a PID namespace of its own, as in a container, where PID 1 is the
    container's init and the host's namespace cannot be read. `dentries` and
    `memory` are `read_dentries` and `read_memory_cgroup`."""
    stat, net, mem = (
        root_text("proc/stat"),
        root_listing("proc/net/dev"),
        root_text("proc/meminfo"),
    )
    cpu = None
    if stat is not None:
        # proc(5): guest and guest_nice are already inside user and nice, so the
        # first eight columns hold every tick, and iowait counts as idle.
        user, nice, system, idle, iowait, irq, softirq, steal = map(
            int, stat.partition("\n")[0].split()[1:9]
        )
        busy = user + nice + system + irq + softirq + steal
        cpu = (busy, busy + idle + iowait)
    nics = None
    if net is not None:
        nics = {}
        # Two header lines, then `<name>: <8 receive columns> <8 transmit columns>`.
        for line in net.splitlines()[2:]:
            name, _, counts = line.partition(":")
            f = counts.split()
            nics[name.strip()] = (int(f[0]), int(f[8]))
    used = None
    if mem is not None:
        m = _meminfo(mem)
        if "MemAvailable" in m:
            used = m["MemTotal"] - m["MemAvailable"]
    some_us = None
    if (psi := root_text("proc/pressure/cpu")) is not None:
        # "some avg10=<%> avg60=<%> avg300=<%> total=<us>" comes first
        # (Documentation/accounting/psi.rst).
        some_us = int(psi.partition("\n")[0].rpartition("total=")[2])
    delegs = None
    mountstats = root_listing("proc/self/mountstats") if nfs_mounts else None
    if mountstats is not None:
        delegs = {}
        for mount_point in nfs_mounts:
            ops = parse_nfs_ops(mountstats, mount_point)
            if ops is not None and "DELEGRETURN" in ops:
                delegs[mount_point] = ops["DELEGRETURN"].ops
    netns, host = _link("proc/self/ns/net"), None
    if netns is not None and _host_init():
        init = _link("proc/1/ns/net")
        host = None if init is None else netns == init
    return NodeReading(
        cpu,
        nics,
        used,
        some_us,
        delegs,
        now_ns,
        read_dentries(),
        read_memory_cgroup(),
        netns,
        host,
    )


def _host_init() -> bool:
    """Return whether PID 1 is the host's init: True when PID 2 is a kernel
    thread, since kernel threads are visible only in the initial PID namespace,
    and a process in a container's own PID namespace sees the container's init
    as PID 1 (pid_namespaces(7))."""
    stat = root_listing("proc/2/stat")
    if stat is None:
        return False
    # proc(5): `flags` is the 9th field, the 7th after the parenthesized comm.
    flags = int(stat.rpartition(")")[2].split()[6])
    return bool(flags & _PF_KTHREAD)


def node_delta(before: NodeReading, after: NodeReading, node: int) -> NodeCounters:
    """Return the `NodeCounters` of `node` between two `read_node` readings, with
    `mem_used_bytes`, `netns`, and `netns_host` from `after`. `delegreturns` sums
    the rises of the mount points in both readings, and is None when no mount
    point is in both. `memory_cgroup` holds `after`'s limit and peak and the
    rises of `memory.events`, and is None, as each `dentries_*` is, when a
    reading failed, with why in `unread`. It is also None when the readings come
    from two cgroups, or a count of `memory.events` fell, as when the cgroup was
    removed and made again, and `unread` says which. Pure."""
    busy_pct = None
    if before.cpu_ticks is not None and after.cpu_ticks is not None:
        busy, total = (a - b for a, b in zip(after.cpu_ticks, before.cpu_ticks))
        busy_pct = None if total == 0 else 100 * busy / total
    net = None
    if before.net is not None and after.net is not None:
        net = {
            name: NicBytes(rx_bytes=rx - old[0], tx_bytes=tx - old[1])
            for name, (rx, tx) in sorted(after.net.items())
            if (old := before.net.get(name, (0, 0))) != (rx, tx)
        }
    some_us = None
    if before.cpu_some_us is not None and after.cpu_some_us is not None:
        some_us = after.cpu_some_us - before.cpu_some_us
    delegs = None
    if before.delegreturns is not None and after.delegreturns is not None:
        first = before.delegreturns
        rises = [n - first[m] for m, n in after.delegreturns.items() if m in first]
        delegs = sum(rises) if rises else None
    unread = {}
    if (why := _reason(after.dentries, before.dentries)) is not None:
        unread["dentry_state"] = why
    memory = None
    mem_before, mem_after = before.memory, after.memory
    if isinstance(mem_before, MemoryReading) and isinstance(mem_after, MemoryReading):
        if mem_before.cgroup != mem_after.cgroup:
            unread["memory_cgroup"] = (
                f"cgroup changed from {mem_before.cgroup} to {mem_after.cgroup}"
            )
        elif any(n < mem_before.events[k] for k, n in mem_after.events.items()):
            unread["memory_cgroup"] = _FELL
        else:
            memory = CgroupMemory(
                cgroup=mem_after.cgroup,
                cgroup_ns_root=mem_after.ns_root,
                memory_max_bytes=mem_after.max_bytes,
                memory_current_before_bytes=mem_before.current,
                memory_current_after_bytes=mem_after.current,
                memory_peak_bytes=mem_after.peak,
                memory_events={
                    k: n - mem_before.events[k] for k, n in mem_after.events.items()
                },
            )
    elif (why := _reason(mem_after, mem_before)) is not None:
        unread["memory_cgroup"] = why
    return NodeCounters(
        node=node,
        cpu_busy_pct=busy_pct,
        net=net,
        mem_used_bytes=after.mem_used_bytes,
        cpu_some_us=some_us,
        delegreturns=delegs,
        interval_ns=after.at_ns - before.at_ns,
        netns=after.netns,
        netns_host=after.netns_host,
        dentries_before=None if isinstance(before.dentries, str) else before.dentries,
        dentries_after=None if isinstance(after.dentries, str) else after.dentries,
        memory_cgroup=memory,
        unread=unread,
    )


_T = TypeVar("_T", str, int)


def _first(
    sources: Sequence[tuple[FactSource, Callable[[], _T | None]]],
) -> tuple[_T | None, FactSource | None]:
    """Return the first value that a reader of `sources` gives, in order, with its
    source, taking an empty string, 0, and `unknown` as none, or `(None, None)`."""
    for source, read in sources:
        value = read()
        if value and value != "unknown":
            return value, source
    return None, None


SYSCTL_MODEL = {"darwin": "machdep.cpu.brand_string", "freebsd": "hw.model"}
"""The sysctl that names the CPU model, by the `sys.platform` prefix of a system
without `/proc/cpuinfo` (sysctl(8) of macOS and of FreeBSD)."""
SYSCTL_TIMEOUT_S = 2.0
"""How long `node_facts` waits for `sysctl`, which runs before the idle window."""


def _sysctl_model() -> str | None:
    key = next((k for p, k in SYSCTL_MODEL.items() if sys.platform.startswith(p)), None)
    if key is None:
        return None
    try:
        done = run_bounded(["sysctl", "-n", key], SYSCTL_TIMEOUT_S)
    except OSError:
        return None
    if done is None or done.returncode != 0:
        return None
    return done.stdout.decode(errors="replace").strip()


def read_modules() -> dict[str, ModuleIdentity]:
    """Return the `ModuleIdentity` of each module of `evidence.CLIENT_MODULES`
    whose `/sys/module/<name>` is a directory, as it is for a loaded module and
    for a built-in one with parameters or a version
    (Documentation/ABI/stable/sysfs-module). An in-tree module usually has no
    `version` file and a built-in one no `srcversion`, so either may be None, and
    the kernel release then names the client. Raises nothing."""
    found = {}
    for name in (n for names in CLIENT_MODULES.values() for n in names):
        if (ROOT / "sys/module" / name).is_dir():
            version, srcversion = (
                (root_listing(f"sys/module/{name}/{f}") or "").strip() or None
                for f in ("version", "srcversion")
            )
            found[name] = ModuleIdentity(version=version, srcversion=srcversion)
    return found


def node_facts(node: int, paths: Sequence[str]) -> NodeFacts:
    """Return the `NodeFacts` of this host as node `node`, with `mounts[i]` the
    `mount_entry` of `paths[i]` and its `parse_mount_opts` as `effective_options`.
    Each of `kernel`, `cpus`, and `cpu_model` comes from the first of its sources
    that gives it, which `sources` names, `/proc` before the portable ones.
    Raises nothing for an unreadable file or a failed `sysctl`, and a fact that
    no source gives is None."""
    cpuinfo = root_listing("proc/cpuinfo")
    stat = root_text("proc/stat")
    osrelease = root_listing("proc/sys/kernel/osrelease")
    mem = root_text("proc/meminfo")
    release = None if osrelease is None else osrelease.strip()
    online = None if stat is None else sum(map(_is_cpu_line, stat.splitlines()))
    listed = None if cpuinfo is None else _cpu_model(cpuinfo)
    kernel, kernel_from = _first(
        [
            ("/proc/sys/kernel/osrelease", lambda: release),
            ("platform.release", platform.release),
        ]
    )
    cpus, cpus_from = _first(
        [("/proc/stat", lambda: online), ("os.cpu_count", os.cpu_count)]
    )
    model, model_from = _first(
        [
            ("/proc/cpuinfo", lambda: listed),
            ("sysctl", _sysctl_model),
            ("platform.processor", platform.processor),
            ("platform.machine", platform.machine),
        ]
    )
    found: dict[FactName, FactSource | None] = {
        "kernel": kernel_from,
        "cpus": cpus_from,
        "cpu_model": model_from,
    }
    try:
        nics = sorted(os.listdir(ROOT / "sys/class/net"))
    except OSError:
        nics = []
    speeds: dict[str, int | None] = {}
    for nic in nics:
        # A link without a speed prints -1, and a down link fails the read with
        # EINVAL (Documentation/ABI/testing/sysfs-class-net, speed).
        speed = root_text(f"sys/class/net/{nic}/speed")
        speeds[nic] = None if speed is None or int(speed) < 0 else int(speed)
    mountinfo = root_listing("proc/self/mountinfo")
    mountstats = root_listing("proc/self/mountstats")
    return NodeFacts(
        node=node,
        kernel=kernel,
        cpu_model=model,
        cpus=cpus,
        mem_total_bytes=None if mem is None else _meminfo(mem).get("MemTotal"),
        nic_speeds_mbps=speeds,
        mounts=[_node_mount(mount_holding(mountinfo, p), mountstats) for p in paths],
        sources={k: v for k, v in found.items() if v is not None},
        modules=read_modules(),
    )


def nfs_mount_points(paths: Sequence[str]) -> list[str]:
    """Return the distinct mount points, sorted, of the `nfs` and `nfs4` mounts
    that hold `paths`, leaving out a path whose mount this node cannot resolve, as
    `node_facts` does. Raises nothing, and an unreadable mountinfo gives `[]`."""
    mountinfo = root_listing("proc/self/mountinfo")
    mounts = [mount_holding(mountinfo, p) for p in paths]
    return sorted({m.mount_point for m in mounts if m and m.fs_type in ("nfs", "nfs4")})


_MIDR = ("implementer", "part", "variant", "revision")
MODEL_KEYS = ("cpu", "uarch", "machine")
"""The `/proc/cpuinfo` keys that name the CPU where neither `model name` nor the
ARM MIDR fields appear, in the order `_cpu_model` tries them: ppc64's `cpu`
(arch/powerpc/kernel/setup-common.c), RISC-V's `uarch` (arch/riscv/kernel/cpu.c),
and s390x's `machine` type (arch/s390/kernel/processor.c)."""


def _cpu_model(cpuinfo: str) -> str | None:
    """Return the first `model name` of the `/proc/cpuinfo` text `cpuinfo`, else the
    first CPU's `CPU implementer`, `CPU part`, `CPU variant`, and `CPU revision`,
    which an arm64 kernel and a 32-bit ARM kernel before 3.8 print in place of a
    model name (arch/arm64/kernel/cpuinfo.c, arch/arm/kernel/setup.c), else the
    first line of a `MODEL_KEYS` key, else None."""
    first: dict[str, str] = {}
    for line in cpuinfo.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "model name":
            return value.strip()
        first.setdefault(key.strip(), value.strip())
    midr = [first.get(f"CPU {k}") for k in _MIDR]
    if None not in midr:
        return " ".join(f"{k} {v}" for k, v in zip(_MIDR, midr, strict=True))
    return next((first[k] for k in MODEL_KEYS if first.get(k)), None)


def _is_cpu_line(line: str) -> bool:
    return line.startswith("cpu") and line[3:4].isdigit()


def mount_holding(mountinfo: str | None, path: str) -> MountEntry | None:
    """Return the entry of `mountinfo` for the mount holding `path`, or None."""
    if mountinfo is None:
        return None
    try:
        return mount_entry(mountinfo, os.path.realpath(path))
    except (OSError, KeyError):
        return None


def _node_mount(mount: MountEntry | None, mountstats: str | None) -> NodeMount | None:
    if mount is None:
        return None
    return NodeMount(
        source=mount.source,
        options=mount.options,
        effective_options=None
        if mountstats is None
        else parse_mount_opts(mountstats, mount.mount_point),
        lustre_version=lustre_version() if mount.fs_type == "lustre" else None,
    )


LUSTRE_VERSION_FILES = ("sys/fs/lustre/version", "proc/fs/lustre/version")
"""The files that hold the Lustre client's version, which `lctl get_param -n
version` prints and any user can read: `/sys/fs/lustre/version`, then
`/proc/fs/lustre/version` of older clients, whose first line reads `lustre:
<version>` (inferred from lustre/obdclass/obd_sysfs.c and, in older releases,
lustre/obdclass/linux/linux-module.c)."""


def lustre_version() -> str | None:
    """Return the Lustre client version of this node, the first line of the first
    readable `LUSTRE_VERSION_FILES` file less a `lustre:` prefix, such as
    `2.15.5`, or None when no file is readable or its first line is empty.
    Raises nothing."""
    for rel in LUSTRE_VERSION_FILES:
        text = root_listing(rel)
        if text is not None:
            first = text.partition("\n")[0].strip()
            return first.removeprefix("lustre:").strip() or None
    return None


OFFLOAD_CLIENT_SHARE = 0.1
"""The most bytes, per payload byte copied, that may move through the client in a
copy the server is judged to have done itself, by `check_copy_offload` and
`copy_offload`. A guess until a v4.2 filer with COPY runs the probe."""


def check_copy_offload(
    before: dict[str, NfsOp], after: dict[str, NfsOp], probe_bytes: int
) -> None:
    """Raise `RequirementMissing` (kind `missing_dependency`, exit 3) with the message
    `server-side copy not offloaded` and capability `copy_offload` unless, between
    the snapshots `before` and `after` around a `probe_bytes` copy, a `COPY` op
    succeeded and the `READ` or `READ_PLUS` bytes received plus the `WRITE` bytes
    sent grew by at most `0.1 * probe_bytes`. A counter that `_fell` between the
    snapshots, as after a remount, proves nothing, so it raises too.

    A server without COPY answers the first COPY with NFS4ERR_NOTSUPP, which counts
    as an op and an error, and the client then copies through itself (inferred from
    net/sunrpc/stats.c and fs/nfs/nfs42proc.c), so a grown op count alone proves
    nothing. `OFFLOAD_CLIENT_SHARE` sets the 0.1.
    """
    copy = _rise(before, after, "COPY")
    client_bytes = (
        _rise(before, after, "READ").bytes_recv
        + _rise(before, after, "READ_PLUS").bytes_recv
        + _rise(before, after, "WRITE").bytes_sent
    )
    if (
        _fell(before, after)
        or copy.ops - copy.errors <= 0
        or client_bytes > OFFLOAD_CLIENT_SHARE * probe_bytes
    ):
        raise RequirementMissing(
            "server-side copy not offloaded", capability="copy_offload"
        )


def copy_offload(
    client: Sequence[ClientCounters], per_rank: Sequence[PerRankRecord]
) -> CopyOffload | None:
    """Return the `CopyOffload` of a phase whose ranks copied with
    `copy_file_range`, from the `data` entries of its `client` counters on NFS
    and its `per_rank` shares, whose bytes are the payload each rank copied, or
    None when no `data` entry holds `calls`, as off NFS, where mountstats has no
    block for the mount, or where every node's per-op counters fell between the
    readings. A node and target with `calls` copied the bytes of its ranks;
    one that copied bytes with no `COPY` call that ended without an error, or
    whose `WRITE` calls sent more than `OFFLOAD_CLIENT_SHARE` of them, is a
    fallback node. A node and target whose ranks copied bytes without such an
    entry, as when its counters fell, shows nothing, so the phase is not
    offloaded, and `client_share` is None, since `write_bytes` leaves out its
    writes. Pure."""
    entries = [c for c in client if c.op_class == "data" and c.calls is not None]
    if not entries:
        return None
    counted = {(c.node, c.target) for c in entries}
    unknown = any(r.bytes > 0 and (r.node, r.target) not in counted for r in per_rank)
    zero = NfsCalls(
        ops=0, bytes_sent=0, bytes_recv=0, rtt_sum_ns=0, execute_sum_ns=0, errors=0
    )
    calls = errors = written = 0
    fallback: set[int] = set()
    for c in entries:
        assert c.calls is not None
        copy, write = c.calls.get("COPY", zero), c.calls.get("WRITE", zero)
        ok = copy.ops - copy.errors
        moved = sum(
            r.bytes for r in per_rank if (r.node, r.target) == (c.node, c.target)
        )
        if moved > 0 and (ok <= 0 or write.bytes_sent > OFFLOAD_CLIENT_SHARE * moved):
            fallback.add(c.node)
        calls, errors = calls + ok, errors + copy.errors
        written += write.bytes_sent
    total = sum(r.bytes for r in per_rank)
    return CopyOffload(
        copy_calls=calls,
        copy_errors=errors,
        write_bytes=written,
        client_share=written / total if total and not unknown else None,
        fallback_nodes=sorted(fallback),
        offloaded=not fallback and not unknown and calls > 0,
    )
