# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The client counters on literal `/proc` and `/sys` text: the NFS per-op fields,
the ops that end the idle window, the per-class and per-call deltas, a mount's
state ops, event counters, and transports, the llite stats, locks, grants, and
free space of a Lustre mount, a target's statfs, a node's CPU, pressure, network,
memory, dentry, cgroup memory, and delegation return deltas and its facts with
the effective mount options, and when a `copy_file_range` counts as a server-side
copy."""

import errno
import json
import os
import platform
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pytest
from support.records import make_phase, make_record

import prism_bench.runner
import prism_bench.storage.clientstats
from prism_bench.errors import ErrorKind, RequirementMissing, ScenarioError
from prism_bench.hostfiles import host_value
from prism_bench.record import (
    ClientCounters,
    CopyOffload,
    ModuleIdentity,
    NfsCalls,
    PerRankRecord,
    ScanTally,
    Statfs,
)
from prism_bench.storage import clientstats, faults
from prism_bench.storage.clientstats import (
    ClientReading,
    LliteStat,
    NfsBlock,
    NfsOp,
    Transport,
    check_copy_offload,
    client_delta,
    copy_offload,
    counters_delta,
    mount_state_delta,
    nfs_mount_points,
    node_delta,
    node_facts,
    parse_mount_opts,
    parse_mountstats,
    parse_nfs_block,
    parse_nfs_ops,
    read_client,
    read_llite,
    read_memory_cgroup,
    read_node,
    read_statfs,
    used_ops,
    with_per_call,
)
from prism_bench.storage.faults import Fault
from prism_bench.storage.posix import MountEntry
from prism_bench.summary import build_summary

FIXTURES = Path(__file__).parents[1] / "fixtures" / "mountstats"
NODE = Path(__file__).parents[1] / "fixtures" / "node"

PROBE_BYTES = 8388608


def snapshot(
    copy_ops: int = 0,
    copy_errors: int = 0,
    read_recv: int = 0,
    read_plus_recv: int = 0,
    write_sent: int = 0,
) -> str:
    """A mountstats text with an ext4 mount and an NFSv4.2 mount at `/mnt/nfs`, whose
    counters start from a probe source already written and flushed."""
    return f"""\
device /dev/loop3 mounted on /mnt/ext4 with fstype ext4
device srv:/export mounted on /mnt/nfs with fstype nfs4 statvers=1.1
\topts:\trw,vers=4.2,rsize=1048576,wsize=1048576,hard,proto=tcp,sec=sys
\tage:\t3600
\tevents:\t51 1093 0 0 26 34 1207 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
\tbytes:\t8388608 0 0 0 0 8388608 2048 8
\tRPC iostats version: 1.1  p/v: 100003/4 (nfs)
\txprt:\ttcp 805 1 1 0 0 70 70 0 70 0 2 0 0
\tper-op statistics
\t        NULL: 1 1 0 44 24 0 0 0 0
\t        READ: 0 0 0 0 {read_recv} 0 0 0 0
\t   READ_PLUS: 0 0 0 0 {read_plus_recv} 0 0 0 0
\t       WRITE: 8 8 0 {8389760 + write_sent} 1152 0 41 45 0
\t        COPY: {copy_ops} {copy_ops} 0 {300 * copy_ops} {120 * copy_ops} 0 3 3 \
{copy_errors}

"""


def offload(before: str, after: str, mount_point: str) -> str:
    old, new = parse_nfs_ops(before, mount_point), parse_nfs_ops(after, mount_point)
    if old is None or new is None:
        return "not nfs"
    try:
        check_copy_offload(old, new, PROBE_BYTES)
    except RequirementMissing as err:
        return f"{err.kind.value}: {err.message}"
    return "offloaded"


MISS = "missing_dependency: server-side copy not offloaded"


@pytest.mark.parametrize(
    ("grown", "mount_point", "expected"),
    [
        pytest.param({}, "/mnt/nfs", MISS, id="no-copy-op"),
        pytest.param(
            {"copy_ops": 1, "read_recv": 8388608}, "/mnt/nfs", MISS, id="client-bytes"
        ),
        pytest.param(
            {"copy_ops": 1, "read_plus_recv": 8388608},
            "/mnt/nfs",
            MISS,
            id="read-plus-bytes",
        ),
        pytest.param(
            {"copy_ops": 1, "write_sent": 8388608}, "/mnt/nfs", MISS, id="write-bytes"
        ),
        # A tenth of the 8388608-byte probe is 838860.8 bytes.
        pytest.param(
            {"copy_ops": 1, "read_recv": 838861}, "/mnt/nfs", MISS, id="over-a-tenth"
        ),
        pytest.param(
            {"copy_ops": 1, "write_sent": 838860},
            "/mnt/nfs",
            "offloaded",
            id="under-a-tenth",
        ),
        pytest.param({"copy_ops": 1, "copy_errors": 1}, "/mnt/nfs", MISS, id="notsupp"),
        pytest.param(
            {"copy_ops": 1, "read_recv": 1024, "write_sent": 3072},
            "/mnt/nfs",
            "offloaded",
            id="offloaded",
        ),
        pytest.param({"copy_ops": 1}, "/mnt/ext4", "not nfs", id="local"),
    ],
)
def test_copy_offload(grown: dict[str, int], mount_point: str, expected: str) -> None:
    assert offload(snapshot(), snapshot(**grown), mount_point) == expected


def test_copy_offload_judges_each_node() -> None:
    """Node 1 sent its ranks' bytes as WRITE with no COPY, so it is a fallback
    node, while node 0's COPY calls moved its bytes; node 2 copied nothing, so no
    COPY call is needed of it."""
    data = [
        ClientCounters(
            node=0,
            op_class="data",
            calls={"COPY": NfsCalls(**calls(4, 400, 0, 1, 1))},
        ),
        ClientCounters(
            node=1,
            op_class="data",
            calls={"WRITE": NfsCalls(**calls(3, 3000, 0, 1, 1))},
        ),
        ClientCounters(node=2, op_class="data", calls={}),
        ClientCounters(node=1, op_class="metadata", calls={}),
    ]
    ranks = [
        PerRankRecord(rank=r, duration_ns=1, bytes=b, ops=1, node=n)
        for r, (b, n) in enumerate([(2000, 0), (2000, 0), (2000, 1), (0, 2)])
    ]

    assert copy_offload(data, ranks) == CopyOffload(
        copy_calls=4,
        copy_errors=0,
        write_bytes=3000,
        client_share=0.5,
        fallback_nodes=[1],
        offloaded=False,
    )
    assert copy_offload(data[:1], ranks[:2]) == CopyOffload(
        copy_calls=4,
        copy_errors=0,
        write_bytes=0,
        client_share=0.0,
        fallback_nodes=[],
        offloaded=True,
    )
    assert copy_offload([ClientCounters(node=0)], ranks) is None


def test_parse_nfs_ops_fields() -> None:
    # A statvers 1.0 block prints eight numbers per op, without errors, and the
    # kernel escapes a space in the mount point as \040.
    old = """\
device srv:/a mounted on /mnt/with\\040space with fstype nfs statvers=1.0
\tper-op statistics
\t     GETATTR: 21 22 23 24 25 26 27 28
"""

    assert parse_nfs_ops(old, "/mnt/with space") == {
        "GETATTR": NfsOp(21, 22, 24, 25, 26, 27, 28, 0)
    }
    assert parse_nfs_ops(snapshot(copy_ops=2, copy_errors=1), "/mnt/nfs") == {
        "NULL": NfsOp(1, 1, 44, 24, 0, 0, 0, 0),
        "READ": NfsOp(0, 0, 0, 0, 0, 0, 0, 0),
        "READ_PLUS": NfsOp(0, 0, 0, 0, 0, 0, 0, 0),
        "WRITE": NfsOp(8, 8, 8389760, 1152, 0, 41, 45, 0),
        "COPY": NfsOp(2, 2, 600, 240, 0, 3, 3, 1),
    }


def nfs(text: str) -> ClientReading:
    return ClientReading(parse_nfs_ops(text, "/mnt/with space"), None)


def calls(
    ops: int, sent: int, recv: int, rtt_ms: int, exe_ms: int, errors: int = 0
) -> dict[str, int]:
    return {
        "ops": ops,
        "bytes_sent": sent,
        "bytes_recv": recv,
        "rtt_sum_ns": rtt_ms * 10**6,
        "execute_sum_ns": exe_ms * 10**6,
        "errors": errors,
    }


def test_client_delta_nfs() -> None:
    """Between the snapshots READ grows by 20 ops and 22 transmissions, CREATE by 4,
    and the lease op RENEW by 5, which counts in no class and no `calls`."""
    before = nfs((FIXTURES / "before.txt").read_text())
    after = nfs((FIXTURES / "after.txt").read_text())

    delta = client_delta(before, after, 3, None)

    assert [c.model_dump() for c in delta] == [
        {
            "node": 3,
            "target": None,
            "op_class": "data",
            "rpc_ops": 20,
            "rpc_retrans": 2,
            "queue_mean_ns": 500000,
            "rtt_mean_ns": 1500000,
            "exe_mean_ns": 2000000,
            "calls": {"READ": calls(20, 3168, 20974400, 30, 40)},
            "llite": None,
            "llite_unreadable": None,
            "ldlm": None,
            "mdc_max_rpcs_in_flight": None,
            "per_call": None,
            "interval_ns": None,
            "rpc_depth_mean": None,
        },
        {
            "node": 3,
            "target": None,
            "op_class": "metadata",
            "rpc_ops": 4,
            "rpc_retrans": 0,
            "queue_mean_ns": 500000,
            "rtt_mean_ns": 2000000,
            "exe_mean_ns": 3000000,
            "calls": {"CREATE": calls(4, 1088, 1440, 8, 12)},
            "llite": None,
            "llite_unreadable": None,
            "ldlm": None,
            "mdc_max_rpcs_in_flight": None,
            "per_call": None,
            "interval_ns": None,
            "rpc_depth_mean": None,
        },
    ]
    assert [c.model_dump() for c in client_delta(before, before, 0, 1)] == [
        {
            "node": 0,
            "target": 1,
            "op_class": op_class,
            "rpc_ops": 0,
            "rpc_retrans": 0,
            "queue_mean_ns": None,
            "rtt_mean_ns": None,
            "exe_mean_ns": None,
            "calls": {},
            "llite": None,
            "llite_unreadable": None,
            "ldlm": None,
            "mdc_max_rpcs_in_flight": None,
            "per_call": None,
            "interval_ns": None,
            "rpc_depth_mean": None,
        }
        for op_class in ("data", "metadata")
    ]
    assert parse_mountstats((FIXTURES / "after.txt").read_text(), "/mnt/ext4") is None
    assert counters_delta(None, None, 0, None)[0].rpc_ops is None


def test_client_delta_per_call_errors() -> None:
    """An op's calls hold its errors, an op new in the second reading counts from 0,
    and an op whose calls did not rise is left out."""
    head = (
        "device srv:/x mounted on /mnt/with\\040space with fstype nfs4 statvers=1.1\n"
    )
    before = nfs(
        head + "\tper-op statistics\n"
        "\t  WRITE: 5 5 0 6000 800 1 9 11 0\n"
        "\t   OPEN: 2 2 0 400 600 0 2 2 0\n"
        "\t   LOCK: 1 1 0 100 100 0 1 1 0\n"
        "\tSEQUENCE: 9 9 0 900 900 0 9 9 0\n"
    )
    after = nfs(
        head + "\tper-op statistics\n"
        "\t  WRITE: 7 7 0 8400 1120 1 13 16 1\n"
        "\t   OPEN: 2 2 0 400 600 0 2 2 0\n"
        "\t   LOCK: 2 3 0 200 200 0 1 1 1\n"
        "\tSEQUENCE: 19 19 0 1900 1900 0 19 19 0\n"
        "\t LOOKUP: 3 3 0 300 450 0 6 9 3\n"
    )

    delta = client_delta(before, after, 0, None)

    assert [(c.op_class, c.rpc_ops) for c in delta] == [("data", 2), ("metadata", 4)]
    assert [{n: x.model_dump() for n, x in (c.calls or {}).items()} for c in delta] == [
        {"WRITE": calls(2, 2400, 320, 4, 5, errors=1)},
        {
            "LOCK": calls(1, 100, 100, 0, 0, errors=1),
            "LOOKUP": calls(3, 300, 450, 6, 9, 3),
        },
    ]


def causes(name: str, at_ns: int | None = None) -> ClientReading:
    """The NFS reading of `/mnt/nfs` in fixture `causes_<name>.txt`, two transports
    of one NFSv4.1 mount, a second apart in the `before` and `after` fixtures."""
    block = parse_nfs_block((FIXTURES / f"causes_{name}.txt").read_text(), "/mnt/nfs")
    assert block is not None
    return ClientReading(
        block.ops,
        None,
        at_ns=at_ns,
        events=block.events,
        transports=block.transports,
    )


def test_mount_state_on_nfs() -> None:
    """Every event counter rises by after minus before, zeros kept, each transport's
    means divide its queue sums by its sends, None at no sends, and only the state
    op whose calls rose is kept."""
    state = mount_state_delta(causes("before"), causes("after"), 1, 0)

    # The kernel's order (include/linux/nfs_iostat.h), each rise after minus before.
    events = {
        "inode_revalidate": 20,
        "dentry_revalidate": 500,
        "data_invalidate": 2,
        "attr_invalidate": 5,
        "vfs_open": 100,
        "vfs_lookup": 500,
        "vfs_access": 500,
        "vfs_update_page": 0,
        "vfs_read_page": 0,
        "vfs_read_pages": 0,
        "vfs_write_page": 0,
        "vfs_write_pages": 0,
        "vfs_getdents": 40,
        "vfs_setattr": 0,
        "vfs_flush": 0,
        "vfs_fsync": 0,
        "vfs_lock": 0,
        "vfs_release": 100,
        "congestion_wait": 0,
        "setattr_trunc": 0,
        "extend_write": 0,
        "silly_rename": 7,
        "short_read": 0,
        "short_write": 0,
        "delay": 0,
        "pnfs_read": 0,
        "pnfs_write": 0,
    }
    assert list(state.events or {}) == list(events)
    assert state.model_dump() == {
        "node": 1,
        "target": 0,
        "statfs_before": None,
        "statfs_after": None,
        "state_calls": {"SEQUENCE": calls(60, 9120, 6240, 60, 70)},
        "events": events,
        "transports": [
            {
                "proto": "tcp",
                "connects": 0,
                "sends": 1000,
                "recvs": 1000,
                "bad_xids": 0,
                "slots_mean": 3.0,
                "backlog_mean": 0.5,
                "sending_mean": 1.0,
                "pending_mean": 0.2,
                "max_slots": 9,
            },
            {
                "proto": "tcp",
                "connects": 1,
                "sends": 500,
                "recvs": 499,
                "bad_xids": 1,
                "slots_mean": 3.0,
                "backlog_mean": 0.0,
                "sending_mean": 1.0,
                "pending_mean": 0.0,
                "max_slots": 4,
            },
        ],
        "osc": None,
        "unread": {},
    }
    idle = mount_state_delta(causes("before"), causes("before"), 1, 0)
    assert [t.model_dump() for t in idle.transports or []] == [
        {
            "proto": "tcp",
            "connects": 0,
            "sends": 0,
            "recvs": 0,
            "bad_xids": 0,
            "slots_mean": None,
            "backlog_mean": None,
            "sending_mean": None,
            "pending_mean": None,
            "max_slots": slots,
        }
        for slots in (2, 1)
    ]
    assert mount_state_delta(
        ClientReading(None, None), ClientReading(None, None), 0, None
    ).model_dump() == {
        "node": 0,
        "target": None,
        "statfs_before": None,
        "statfs_after": None,
        "state_calls": None,
        "events": None,
        "transports": None,
        "osc": None,
        "unread": {},
    }


def test_rpc_depth_is_busy_time_over_the_interval() -> None:
    """Over 1.5 s, OPEN's 2,000 ms and GETATTR's 1,000 ms of execute time keep 2
    metadata RPCs in flight on average, and READ's 40 ms keeps 2/75 of a data RPC.
    SEQUENCE, a state op, stays out of both."""
    delta = client_delta(causes("before", 0), causes("after", 1_500_000_000), 0, None)

    assert [
        (c.op_class, c.interval_ns, c.rpc_depth_mean, sorted(c.calls or {}))
        for c in delta
    ] == [
        ("data", 1_500_000_000, 2 / 75, ["READ"]),
        ("metadata", 1_500_000_000, 2.0, ["GETATTR", "OPEN"]),
    ]
    idle = client_delta(causes("before", 0), causes("before", 10**9), 0, None)
    assert [c.rpc_depth_mean for c in idle] == [0.0, 0.0]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        pytest.param(
            "tcp 805 1 1 0 0 70 70 0 70 0",
            Transport("tcp", 1, 70, 70, 0, 70, 0, None, None, None),
            id="tcp-before-statvers-1.1",
        ),
        pytest.param(
            "udp 811 0 70 70 0 70 0 2 0 0",
            Transport("udp", None, 70, 70, 0, 70, 0, 2, 0, 0),
            id="udp",
        ),
        pytest.param(
            "rdma 0 0 1 2 3",
            Transport("rdma", None, None, None, None, None, None, None, None, None),
            id="rdma",
        ),
    ],
)
def test_xprt_line_shapes(line: str, expected: Transport) -> None:
    text = f"device srv:/x mounted on /mnt/x with fstype nfs statvers=1.0\n\txprt:\t{line}\n"

    assert parse_nfs_block(text, "/mnt/x") == NfsBlock({}, None, (expected,))


TCP = Transport("tcp", 1, 70, 70, 0, 70, 0, 2, 0, 0)
UDP = Transport("udp", None, 70, 70, 0, 70, 0, 2, 0, 0)


@pytest.mark.parametrize(
    ("before", "after", "unread"),
    [
        pytest.param(
            ((51, 9), (TCP, TCP)),
            ((52, 9), (TCP,)),
            {"transports": "transport count changed from 2 to 1"},
            id="transport-gone",
        ),
        pytest.param(
            ((51, 9), (TCP, TCP)),
            ((52, 9), (TCP, UDP)),
            {"transports": "transport 1 changed from tcp to udp"},
            id="protocol-changed",
        ),
        pytest.param(
            ((51, 9), (TCP,)),
            ((40, 9), (TCP,)),
            {"events": "counter fell between readings"},
            id="remount",
        ),
        pytest.param(
            ((51, 9), (TCP._replace(sends=900),)),
            ((52, 9), (TCP,)),
            {"transports": "counter fell between readings"},
            id="transport-restarted",
        ),
    ],
)
def test_unmatched_readings_name_why(
    before: tuple[tuple[int, ...], tuple[Transport, ...]],
    after: tuple[tuple[int, ...], tuple[Transport, ...]],
    unread: dict[str, str],
) -> None:
    """A field whose readings cannot be matched is None, and `unread` says why,
    while the other field is still read."""
    old, new = (
        ClientReading({}, None, events=e, transports=t) for e, t in (before, after)
    )

    state = mount_state_delta(old, new, 0, None)

    assert state.unread == unread
    assert (state.events is None, state.transports is None) == (
        "events" in unread,
        "transports" in unread,
    )


@pytest.mark.parametrize(
    ("fs_type", "reads"),
    [("nfs", "nfs"), ("nfs4", "nfs"), ("lustre", "llite"), ("ext4", None)],
)
def test_read_client_reads_by_fs_type(
    monkeypatch: pytest.MonkeyPatch, fs_type: str, reads: str | None
) -> None:
    ops = {"READ": NfsOp(1, 1, 0, 0, 0, 0, 0, 0)}
    block = NfsBlock(ops, (51, 1093), (Transport("tcp", 1, 70, 70, 0, 70, 0, 2, 0, 0),))
    stats = {"open": LliteStat(1, "usecs", 5)}
    monkeypatch.setattr(
        prism_bench.storage.clientstats, "read_nfs_block", lambda _: block
    )
    monkeypatch.setattr(prism_bench.storage.clientstats, "read_llite", lambda _: stats)

    reading = read_client(MountEntry("/mnt/x", fs_type, "srv:/x", {}))

    assert (reading.nfs, reading.llite, reading.events, reading.transports) == (
        (ops, None, block.events, block.transports)
        if reads == "nfs"
        else (None, stats if reads == "llite" else None, None, None)
    )


def test_lustre_llite_counters(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Lustre mount reads the llite `stats` of its filesystem's one instance, and
    the delta keeps each counter whose samples rose, with byte sums as `bytes` and
    usec sums as `time_ns`. Read and write counters that stood still drop out."""
    mount = MountEntry("/mnt/lfs", "lustre", "10.0.0.1@o2ib:10.0.0.2@o2ib:/lfs", {})
    monkeypatch.setattr(prism_bench.storage.clientstats, "ROOT", NODE / "before")
    before = read_client(mount)
    monkeypatch.setattr(prism_bench.storage.clientstats, "ROOT", NODE / "after")
    after = read_client(mount)

    [entry] = client_delta(before, after, 2, 0)

    assert (before.nfs, entry.op_class, entry.rpc_ops) == (None, None, None)
    assert {n: c.model_dump() for n, c in (entry.llite or {}).items()} == {
        "inode_permission": {"samples": 50, "bytes": None, "time_ns": None},
        "mkdir": {"samples": 2, "bytes": None, "time_ns": 30000},
        "open": {"samples": 5, "bytes": None, "time_ns": 200000},
        "read_bytes": {"samples": 20, "bytes": 20971520, "time_ns": None},
    }
    unread = ClientReading(None, None)
    assert client_delta(before, unread, 2, 0)[0].llite is None
    assert client_delta(unread, after, 2, 0)[0].llite is None


PROC_LLITE = "proc/fs/lustre/llite"
DEBUG_LLITE = "sys/kernel/debug/lustre/llite"


@pytest.mark.parametrize(
    ("dirs", "source", "readable", "expected"),
    [
        pytest.param(
            {PROC_LLITE: ["lfs-ffff01"]},
            "nid@tcp:/lfs/projects",
            True,
            {"open": (3, "usecs", 5)},
            id="subdir-mount",
        ),
        pytest.param(
            {PROC_LLITE: ["lfs2-ffff01"]},
            "nid@tcp:/lfs",
            True,
            "0 llite directories of lfs in {root}/" + PROC_LLITE,
            id="other-fs",
        ),
        pytest.param(
            {PROC_LLITE: ["lfs-ffff01", "lfs-ffff02"]},
            "nid@tcp:/lfs",
            True,
            "2 llite directories of lfs in {root}/" + PROC_LLITE,
            id="two",
        ),
        pytest.param(
            {PROC_LLITE: []},
            "nid@tcp:/lfs",
            True,
            "0 llite directories of lfs in {root}/" + PROC_LLITE,
            id="none",
        ),
        pytest.param(
            {},
            "nid@tcp:/lfs",
            True,
            f"listdir of {{root}}/{DEBUG_LLITE} raised ENOENT; listdir of "
            f"{{root}}/{PROC_LLITE} raised ENOENT",
            id="no-listable-dir",
        ),
        pytest.param(
            {PROC_LLITE: ["lfs-ffff01"]},
            "nid@tcp:/lfs",
            False,
            f"read of {{root}}/{PROC_LLITE}/lfs-ffff01/stats raised EISDIR",
            id="stats-unreadable",
        ),
        pytest.param(
            {DEBUG_LLITE: ["lfs2-ffff01"], PROC_LLITE: ["lfs-ffff01"]},
            "nid@tcp:/lfs",
            True,
            "0 llite directories of lfs in {root}/" + DEBUG_LLITE,
            id="first-listable-dir-decides",
        ),
    ],
)
def test_llite_instance_must_be_unique(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dirs: dict[str, list[str]],
    source: str,
    readable: bool,
    expected: dict[str, tuple[int, str, int]] | str,
) -> None:
    """Two mounts of one filesystem cannot be told apart, so neither is read. Without
    a listable llite directory, as for an unprivileged Lustre 2.15 client, or with an
    unreadable `stats`, the stats are not recorded rather than empty, and the
    reading says why."""
    for llite, instances in dirs.items():
        (tmp_path / llite).mkdir(parents=True)
        for name in instances:
            path = tmp_path / llite / name / "stats"
            if readable:
                path.parent.mkdir()
                path.write_text("open 3 samples [usecs] 1 2 5 9\n")
            else:
                path.mkdir(parents=True)
    monkeypatch.setattr(prism_bench.storage.clientstats, "ROOT", tmp_path)

    stats = read_llite(source)

    assert stats == (
        expected.format(root=tmp_path) if isinstance(expected, str) else expected
    )


def test_lustre_signals_without_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user without root on a Lustre 2.15 client reads each lock namespace's
    `lock_count`, `lru_size`, `lock_unused_count`, and `lru_max_age`, in ms, and
    each metadata client's `max_rpcs_in_flight` of the mount's filesystem, and
    records why the debugfs llite stats are unread."""
    ns = "sys/fs/lustre/ldlm/namespaces"
    mdc = "sys/fs/lustre/mdc"
    fake_root(
        tmp_path,
        {
            f"{ns}/lfs-MDT0000-mdc-ff01/lock_count": "31904\n",
            f"{ns}/lfs-MDT0000-mdc-ff01/lru_size": "32000\n",
            f"{ns}/lfs-MDT0000-mdc-ff01/lock_unused_count": "0\n",
            f"{ns}/lfs-MDT0000-mdc-ff01/lru_max_age": "3900000\n",
            f"{ns}/lfs-OST0000-osc-ff01/lock_count": "7\n",
            f"{ns}/lfs-OST0000-osc-ff01/lru_size": "800\n",
            f"{ns}/other-MDT0000-mdc-ff02/lock_count": "1\n",
            f"{mdc}/lfs-MDT0000-mdc-ff01/max_rpcs_in_flight": "8\n",
            f"{mdc}/other-MDT0000-mdc-ff02/max_rpcs_in_flight": "16\n",
        },
    )
    (tmp_path / DEBUG_LLITE).mkdir(parents=True)
    real = faults.listed_names

    def denied(path: str | Path) -> tuple[list[str], Fault | None]:
        if str(path).endswith(DEBUG_LLITE):
            return [], Fault("listdir", "EACCES", str(path))
        return real(path)

    monkeypatch.setattr(clientstats, "ROOT", tmp_path)
    monkeypatch.setattr(clientstats, "listed_names", denied)
    mount = MountEntry("/mnt/lfs", "lustre", "10.0.0.1@tcp:/lfs", {})

    [entry] = client_delta(read_client(mount), read_client(mount), 0, None)

    assert (
        entry.llite,
        entry.llite_unreadable,
        entry.mdc_max_rpcs_in_flight,
    ) == (
        None,
        (
            f"listdir of {tmp_path}/{DEBUG_LLITE} raised EACCES (needs root); "
            f"listdir of {tmp_path}/{PROC_LLITE} raised ENOENT"
        ),
        {"lfs-MDT0000-mdc-ff01": 8},
    )
    assert {n: c.model_dump() for n, c in (entry.ldlm or {}).items()} == {
        "lfs-MDT0000-mdc-ff01": {
            "lock_count": 31904,
            "lru_size": 32000,
            "lock_unused_count": 0,
            "lru_max_age_ns": 3_900_000_000_000,
        },
        "lfs-OST0000-osc-ff01": {
            "lock_count": 7,
            "lru_size": 800,
            "lock_unused_count": None,
            "lru_max_age_ns": None,
        },
    }


OSC_SYS = "sys/fs/lustre/osc"
OSC_PROC = "proc/fs/lustre/osc"
LUSTRE = MountEntry("/mnt/lfs", "lustre", "10.0.0.1@tcp:/lfs", {})


def test_osc_grant_and_space_around_a_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each object storage client of the mount's filesystem gives its grant from
    procfs and its free space from sysfs, in bytes, at both readings, in name
    order, whether or not the llite stats are readable. One that appeared between
    the readings has no values before."""
    before = fake_root(
        tmp_path / "before",
        {
            f"{OSC_SYS}/lfs-OST0000-osc-ffff8a/kbytesavail": "524288000\n",
            f"{OSC_PROC}/lfs-OST0000-osc-ffff8a/cur_grant_bytes": "2097152\n",
            f"{OSC_SYS}/other-OST0000-osc-ffff8b/kbytesavail": "1\n",
        },
    )
    after = fake_root(
        tmp_path / "after",
        {
            f"{DEBUG_LLITE}/lfs-ffff8a/stats": "open 3 samples [usecs] 1 2 5 9\n",
            f"{OSC_SYS}/lfs-OST0000-osc-ffff8a/kbytesavail": "22020096\n",
            f"{OSC_PROC}/lfs-OST0000-osc-ffff8a/cur_grant_bytes": "0\n",
            f"{OSC_SYS}/lfs-OST0001-osc-ffff8a/kbytesavail": "1024\n",
            f"{OSC_PROC}/lfs-OST0001-osc-ffff8a/cur_grant_bytes": "65536\n",
            f"{OSC_SYS}/other-OST0000-osc-ffff8b/kbytesavail": "1\n",
        },
    )
    real = faults.listed_names

    def reversed_names(path: str | Path) -> tuple[list[str], Fault | None]:
        names, fault = real(path)
        return sorted(names, reverse=True), fault

    monkeypatch.setattr(clientstats, "listed_names", reversed_names)
    monkeypatch.setattr(clientstats, "ROOT", before)
    old = read_client(LUSTRE)
    monkeypatch.setattr(clientstats, "ROOT", after)

    state = mount_state_delta(old, read_client(LUSTRE), 0, None)

    assert [(n, o.model_dump()) for n, o in (state.osc or {}).items()] == [
        (
            "lfs-OST0000-osc-ffff8a",
            {
                "grant_bytes_before": 2097152,
                "grant_bytes_after": 0,
                "avail_bytes_before": 536870912000,
                "avail_bytes_after": 22548578304,
            },
        ),
        (
            "lfs-OST0001-osc-ffff8a",
            {
                "grant_bytes_before": None,
                "grant_bytes_after": 65536,
                "avail_bytes_before": None,
                "avail_bytes_after": 1048576,
            },
        ),
    ]
    assert state.unread == {}


def test_osc_unlistable_needs_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """A user who may not list the OSC directory gets no OSC state and the reason,
    taken from whichever reading could not list it."""
    readable = ClientReading(None, None, osc={})
    monkeypatch.setattr(
        clientstats,
        "listed_names",
        lambda path: ([], Fault("listdir", "EACCES", str(path))),
    )
    denied = read_client(LUSTRE)
    why = {"osc": "listdir of /sys/fs/lustre/osc raised EACCES (needs root)"}

    states = [
        mount_state_delta(denied, readable, 0, None),
        mount_state_delta(readable, denied, 0, None),
    ]

    assert [(s.osc, s.unread) for s in states] == [(None, why), (None, why)]


KTHREADD = "2 (kthreadd) S 0 0 0 0 -1 2129984 0 0 0 0 0 1 0 0 20 0 1 0 1 0 0"
# PID 2 of a container's own PID namespace is a user process. Its comm holds a
# space, so the fields count from the last ")".
CONTAINER_PID2 = "2 (sh x) S 1 2 2 0 -1 4194560 90 0 0 0 0 0 0 0 20 0 1 0 5 0 0"


@pytest.mark.parametrize(
    ("own", "init", "pid2", "expected"),
    [
        pytest.param(
            "net:[4026531840]",
            "net:[4026531840]",
            KTHREADD,
            ("net:[4026531840]", True),
            id="host-pid-ns-same-netns",
        ),
        pytest.param(
            "net:[4026532301]",
            "net:[4026531840]",
            KTHREADD,
            ("net:[4026532301]", False),
            id="host-pid-ns-own-netns",
        ),
        pytest.param(
            "net:[4026532301]",
            None,
            KTHREADD,
            ("net:[4026532301]", None),
            id="host-pid-ns-init-link-unreadable",
        ),
        pytest.param(
            "net:[4026536251]",
            "net:[4026536251]",
            CONTAINER_PID2,
            ("net:[4026536251]", None),
            id="own-pid-ns-init-is-the-containers",
        ),
        pytest.param(
            "net:[4026536251]",
            "net:[4026536251]",
            None,
            ("net:[4026536251]", None),
            id="own-pid-ns-no-pid-2",
        ),
    ],
)
def test_network_namespace_beside_the_node_counters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    own: str,
    init: str | None,
    pid2: str | None,
    expected: tuple[str, bool | None],
) -> None:
    """The node counters name the reading process's network namespace, whose
    interfaces they count, and whether it is the host init's. That is PID 1's only
    when PID 2 is a kernel thread, so in a PID namespace of its own, where PID 1 is
    the container's init, it is unknown, as when PID 1's link is unreadable."""
    for pid, link in (("self", own), ("1", init)):
        if link is not None:
            (tmp_path / f"proc/{pid}/ns").mkdir(parents=True)
            (tmp_path / f"proc/{pid}/ns/net").symlink_to(link)
    if pid2 is not None:
        (tmp_path / "proc/2").mkdir(parents=True)
        (tmp_path / "proc/2/stat").write_text(pid2 + "\n")
    monkeypatch.setattr(clientstats, "ROOT", tmp_path)

    counters = node_delta(read_node([], 0), read_node([], 1), 0)

    assert (counters.netns, counters.netns_host) == expected


UNSHARE = ["unshare", "-U", "-r", "-p", "-n", "-m", "--fork", "--mount-proc"]


def _unshare_works() -> bool:
    try:
        done = subprocess.run([*UNSHARE, "true"], check=False, capture_output=True)
    except FileNotFoundError:
        return False
    return done.returncode == 0


@pytest.mark.skipif(not _unshare_works(), reason="needs unprivileged unshare")
def test_container_namespaces_read_as_not_the_host() -> None:
    """A process in its own user, PID and network namespaces, as in a container,
    has PID 1 in its network namespace, and the reading says it cannot tell
    whether that is the host's."""
    probe = (
        "import json; from prism_bench.storage.clientstats import read_node; "
        "r = read_node([], 0); print(json.dumps([r.netns, r.netns_host, sorted(r.net or {})]))"
    )
    host = os.readlink("/proc/self/ns/net")
    out = subprocess.run(
        [*UNSHARE, sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(clientstats.__file__).parents[2])},
    ).stdout

    netns, netns_host, nics = json.loads(out)
    assert (netns != host, netns_host, nics) == (True, None, ["lo"])


def test_node_counters_between_readings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Busy CPU rose by 400 of 1000 ticks, every busy column by a different amount,
    since iowait counts as idle and guest is already inside user. Only interfaces
    whose bytes moved appear, one new since the first reading counts from 0, and
    memory in use is the second reading's. The dentries are fields 1, 2, and 5 of
    each reading's `dentry-state`, and a source that cannot be read says why."""
    monkeypatch.setattr(prism_bench.storage.clientstats, "ROOT", NODE / "before")
    before = read_node([], 0)
    monkeypatch.setattr(prism_bench.storage.clientstats, "ROOT", NODE / "after")
    after = read_node([], 2_000_000_000)

    unread_new = {
        "cpu_some_us": None,
        "delegreturns": None,
        "netns": None,
        "netns_host": None,
        "memory_cgroup": None,
    }
    cgroup_unread_after = {
        "memory_cgroup": f"read of {NODE / 'after/proc/self/cgroup'} raised ENOENT"
    }
    dentries_before = {
        "dentries": 152034,
        "dentries_unused": 120001,
        "dentries_negative": 3012,
    }
    dentries_after = {
        "dentries": 171220,
        "dentries_unused": 133540,
        "dentries_negative": 3890,
    }
    assert node_delta(before, after, 5).model_dump() == {
        "node": 5,
        "cpu_busy_pct": 40.0,
        "net": {
            "eth0": {"rx_bytes": 4194304, "tx_bytes": 65536},
            "ib0": {"rx_bytes": 65536, "tx_bytes": 131072},
        },
        "mem_used_bytes": 16777216000,
        **unread_new,
        "interval_ns": 2_000_000_000,
        "dentries_before": dentries_before,
        "dentries_after": dentries_after,
        "unread": cgroup_unread_after,
    }
    assert node_delta(after, after, 5).model_dump() == {
        "node": 5,
        "cpu_busy_pct": None,
        "net": {},
        "mem_used_bytes": 16777216000,
        **unread_new,
        "interval_ns": 0,
        "dentries_before": dentries_after,
        "dentries_after": dentries_after,
        "unread": cgroup_unread_after,
    }
    monkeypatch.setattr(prism_bench.storage.clientstats, "ROOT", NODE / "missing")
    unread = read_node(["/mnt/nfs"], 7)
    dentry_state = NODE / "missing/proc/sys/fs/dentry-state"
    assert node_delta(unread, unread, 5).model_dump() == {
        "node": 5,
        "cpu_busy_pct": None,
        "net": None,
        "mem_used_bytes": None,
        **unread_new,
        "interval_ns": 0,
        "dentries_before": None,
        "dentries_after": None,
        "unread": {
            "dentry_state": f"read of {dentry_state} raised ENOENT",
            "memory_cgroup": (
                f"read of {NODE / 'missing/proc/self/cgroup'} raised ENOENT"
            ),
        },
    }


PSI = "some avg10=0.00 avg60=0.00 avg300=0.00 total={}\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"


def fake_root(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def test_cpu_pressure_delta_and_interval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The CPU pressure is the rise of the `some` total, not the `full` one, over the
    interval between the two readings (A-psi: 6,000,000 us over 60.0 s)."""
    root = tmp_path / "before"
    monkeypatch.setattr(
        prism_bench.storage.clientstats,
        "ROOT",
        fake_root(root, {"proc/pressure/cpu": PSI.format(1000000)}),
    )
    before = read_node([], 0)
    (root / "proc/pressure/cpu").write_text(PSI.format(7000000))
    after = read_node([], 60_000_000_000)

    counters = node_delta(before, after, 0)

    assert (counters.cpu_some_us, counters.interval_ns) == (6_000_000, 60_000_000_000)


def test_cpu_pressure_absent_is_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A kernel without pressure stall information has no `/proc/pressure/cpu`, and
    one booted with PSI off fails its read with `EOPNOTSUPP`. Either reads None,
    never 0."""
    files = {"proc/pressure/cpu": PSI.format(1000000)}
    monkeypatch.setattr(
        prism_bench.storage.clientstats, "ROOT", fake_root(tmp_path, files)
    )

    def unsupported(path: str | os.PathLike[str]) -> str:
        if Path(path).name == "cpu":
            raise OSError(errno.EOPNOTSUPP, "Operation not supported")
        return host_value(path)

    monkeypatch.setattr(prism_bench.storage.clientstats, "host_value", unsupported)
    off = read_node([], 0)
    monkeypatch.undo()
    monkeypatch.setattr(prism_bench.storage.clientstats, "ROOT", tmp_path / "none")
    missing = read_node([], 0)

    assert (off.cpu_some_us, missing.cpu_some_us) == (None, None)
    assert node_delta(missing, missing, 0).cpu_some_us is None


V2_MOUNT = "30 25 0:26 {root} /sys/fs/cgroup rw,nosuid shared:4 - cgroup2 cgroup2 rw\n"
STEP = "sys/fs/cgroup/job/step_0"
MEMORY = {
    "memory.max": "8589934592\n",
    "memory.current": "3328599654\n",
    "memory.peak": "3500000000\n",
    "memory.events": "low 0\nhigh 0\nmax 12\noom 1\noom_kill 1\noom_group_kill 0\n",
}


def test_memory_cgroup_around_a_phase(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The node reader's cgroup v2 memory controller: the limit and the peak after
    the phase, the usage at both readings, and the rise of each event count. A
    `max` limit reads as None, and so does the peak of a kernel without
    `memory.peak`."""
    files = {
        "proc/self/mountinfo": V2_MOUNT.format(root="/"),
        "proc/self/cgroup": "0::/job/step_0\n",
        **{f"{STEP}/{name}": text for name, text in MEMORY.items()},
    }
    root = fake_root(tmp_path, files)
    monkeypatch.setattr(clientstats, "ROOT", root)
    before = read_node([], 0)
    (root / STEP / "memory.max").write_text("17179869184\n")
    (root / STEP / "memory.current").write_text("3650722201\n")
    (root / STEP / "memory.peak").write_text("3700000000\n")
    (root / STEP / "memory.events").write_text(
        "low 0\nhigh 0\nmax 40\noom 1\noom_kill 1\noom_group_kill 0\n"
    )
    after = read_node([], 1)

    counters = node_delta(before, after, 0)

    assert counters.memory_cgroup is not None
    assert counters.memory_cgroup.model_dump() == {
        "cgroup": "0::/job/step_0",
        "cgroup_ns_root": False,
        "memory_max_bytes": 17179869184,
        "memory_current_before_bytes": 3328599654,
        "memory_current_after_bytes": 3650722201,
        "memory_peak_bytes": 3700000000,
        "memory_events": {
            "low": 0,
            "high": 0,
            "max": 28,
            "oom": 0,
            "oom_kill": 0,
            "oom_group_kill": 0,
        },
    }
    assert "memory_cgroup" not in counters.unread
    (root / STEP / "memory.max").write_text("max\n")
    (root / STEP / "memory.peak").unlink()
    unlimited = read_memory_cgroup()
    assert not isinstance(unlimited, str)
    assert (unlimited.max_bytes, unlimited.peak) == (None, None)


@pytest.mark.parametrize(
    ("rel", "text", "why"),
    [
        (
            "proc/self/cgroup",
            "0::/job/step_1\n",
            "cgroup changed from 0::/job/step_0 to 0::/job/step_1",
        ),
        (
            f"{STEP}/memory.events",
            "low 0\nhigh 0\nmax 3\noom 1\noom_kill 1\noom_group_kill 0\n",
            "counter fell between readings",
        ),
    ],
)
def test_memory_cgroup_unread_when_readings_differ(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rel: str, text: str, why: str
) -> None:
    """Two readings of different cgroups, as when the reader moves during the
    phase, or with a `memory.events` count that fell, as when its cgroup was
    made again, leave `memory_cgroup` None and say why in `unread`."""
    step_1 = "sys/fs/cgroup/job/step_1"
    files = {
        "proc/self/mountinfo": V2_MOUNT.format(root="/"),
        "proc/self/cgroup": "0::/job/step_0\n",
        **{f"{d}/{name}": t for d in (STEP, step_1) for name, t in MEMORY.items()},
    }
    root = fake_root(tmp_path, files)
    monkeypatch.setattr(clientstats, "ROOT", root)
    before = read_node([], 0)
    (root / rel).write_text(text)

    counters = node_delta(before, read_node([], 1), 0)

    assert counters.memory_cgroup is None
    assert counters.unread["memory_cgroup"] == why


def test_memory_cgroup_at_a_namespace_top(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A container's cgroup at the top of its cgroup namespace, `0::/` at the
    mount point, is no host root, since it has `cgroup.type`, so its memory files
    are read and `cgroup_ns_root` marks that a limit above it is not visible."""
    files = {
        "proc/self/mountinfo": V2_MOUNT.format(root="/"),
        "proc/self/cgroup": "0::/\n",
        "sys/fs/cgroup/cgroup.controllers": "cpu io memory pids\n",
        "sys/fs/cgroup/cgroup.type": "domain\n",
        **{f"sys/fs/cgroup/{name}": text for name, text in MEMORY.items()},
    }
    monkeypatch.setattr(clientstats, "ROOT", fake_root(tmp_path, files))
    reading = read_node([], 0)

    counters = node_delta(reading, reading, 0)

    assert counters.memory_cgroup is not None
    assert counters.memory_cgroup.model_dump() == {
        "cgroup": "0::/",
        "cgroup_ns_root": True,
        "memory_max_bytes": 8589934592,
        "memory_current_before_bytes": 3328599654,
        "memory_current_after_bytes": 3328599654,
        "memory_peak_bytes": 3500000000,
        "memory_events": {
            "low": 0,
            "high": 0,
            "max": 0,
            "oom": 0,
            "oom_kill": 0,
            "oom_group_kill": 0,
        },
    }


def test_memory_cgroup_on_an_escaped_mount_point(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A cgroup2 mount point with a space, which mountinfo prints as `\\040`, is
    read at its real path."""
    files = {
        "proc/self/mountinfo": (
            "30 25 0:26 / /sys/fs/my\\040cgroup rw shared:4 - cgroup2 cgroup2 rw\n"
        ),
        "proc/self/cgroup": "0::/job\n",
        **{f"sys/fs/my cgroup/job/{name}": t for name, t in MEMORY.items()},
    }
    monkeypatch.setattr(clientstats, "ROOT", fake_root(tmp_path, files))

    got = read_memory_cgroup()

    assert not isinstance(got, str)
    assert got.current == 3328599654


NO_CGROUP = "22 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw\n"
V1_MEMORY = (
    "36 30 0:31 / /sys/fs/cgroup/memory rw,nosuid shared:9 - cgroup cgroup rw,memory\n"
)
V2_UNIFIED = (
    "30 25 0:26 / /sys/fs/cgroup/unified rw,nosuid shared:4 - cgroup2 cgroup2 rw\n"
)


@pytest.mark.parametrize(
    ("files", "why"),
    [
        ({"proc/self/mountinfo": NO_CGROUP}, "no cgroups on this host"),
        (
            {
                "proc/self/mountinfo": V1_MEMORY + V2_UNIFIED,
                "proc/self/cgroup": "9:memory:/job\n0::/job\n",
            },
            "memory controller on a cgroup v1 hierarchy",
        ),
        (
            {
                "proc/self/mountinfo": V2_MOUNT.format(root="/"),
                "proc/self/cgroup": "9:cpu:/job\n",
            },
            "no cgroup v2 line in /proc/self/cgroup",
        ),
        (
            {
                "proc/self/mountinfo": V2_MOUNT.format(root="/other"),
                "proc/self/cgroup": "0::/job\n",
            },
            "no cgroup2 mount shows /job",
        ),
        (
            {
                "proc/self/mountinfo": V2_MOUNT.format(root="/"),
                "proc/self/cgroup": "0::/\n",
                "sys/fs/cgroup/cgroup.controllers": "cpuset cpu io memory pids\n",
            },
            "process in the host root cgroup, which has no memory limit",
        ),
        (
            {
                "proc/self/mountinfo": V2_MOUNT.format(root="/"),
                "proc/self/cgroup": "0::/job/step_0\n",
                f"{STEP}/cgroup.controllers": "cpu\n",
            },
            "memory controller not enabled for {root}/sys/fs/cgroup/job/step_0",
        ),
    ],
    ids=["no-cgroups", "v1", "no-v2-line", "not-shown", "host-root", "no-controller"],
)
def test_memory_cgroup_unread_names_why(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, files: dict[str, str], why: str
) -> None:
    """A host or cgroup whose v2 memory files this does not read gives the
    reason."""
    monkeypatch.setattr(clientstats, "ROOT", fake_root(tmp_path, files))
    monkeypatch.setattr(sys, "platform", "linux")

    assert read_memory_cgroup() == why.format(root=tmp_path)


def test_an_unreadable_cgroup_file_names_its_read_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A cgroup file that cannot be read gives its read error as the reason."""
    root = fake_root(tmp_path, {"proc/self/mountinfo": V2_MOUNT.format(root="/")})
    monkeypatch.setattr(clientstats, "ROOT", root)
    monkeypatch.setattr(sys, "platform", "linux")
    (root / "proc/self/cgroup").mkdir()

    assert read_memory_cgroup() == f"read of {root / 'proc/self/cgroup'} raised EISDIR"


@pytest.mark.parametrize("code", [errno.EMFILE, errno.ENFILE], ids=["EMFILE", "ENFILE"])
def test_a_cgroup_file_read_that_runs_out_of_fds_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, code: int
) -> None:
    """EMFILE or ENFILE at the read of `/proc/self/cgroup` raises the
    `scenario_error` of a client out of file descriptors, not a reason."""
    files = {
        "proc/self/mountinfo": V2_MOUNT.format(root="/"),
        "proc/self/cgroup": "0::/job\n",
    }
    root = fake_root(tmp_path, files)
    monkeypatch.setattr(clientstats, "ROOT", root)
    monkeypatch.setattr(sys, "platform", "linux")
    path = root / "proc/self/cgroup"

    def out_of_fds(file: str | os.PathLike[str]) -> str:
        if file == path:
            raise OSError(code, os.strerror(code), str(file))
        return host_value(file)

    monkeypatch.setattr(clientstats, "host_value", out_of_fds)
    with pytest.raises(ScenarioError) as raised:
        read_memory_cgroup()

    assert (raised.value.kind, raised.value.message) == (
        ErrorKind.SCENARIO_ERROR,
        (
            f"read of {path} raised {errno.errorcode[code]}: the client ran out of "
            "file descriptors, a client limit and not a storage error; raise "
            "RLIMIT_NOFILE or fs.file-max"
        ),
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
def test_memory_cgroup_read_error_names_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A memory file that cannot be read gives its error as the reason, and the
    run goes on."""
    files = {
        "proc/self/mountinfo": V2_MOUNT.format(root="/"),
        "proc/self/cgroup": "0::/job/step_0\n",
        **{f"{STEP}/{name}": text for name, text in MEMORY.items()},
    }
    monkeypatch.setattr(clientstats, "ROOT", fake_root(tmp_path, files))
    (tmp_path / STEP / "memory.events").chmod(0)

    assert read_memory_cgroup() == (
        f"read of {tmp_path / STEP / 'memory.events'} raised EACCES (needs root)"
    )


def test_statfs_around_a_phase(monkeypatch: pytest.MonkeyPatch) -> None:
    """The inode counts are statvfs's, the space is in units of `f_frsize`, not
    `f_bsize`, and the writable space is `f_bavail`, not `f_bfree`. A statvfs that
    fails leaves its reading None with why, and keeps the other reading."""
    result = os.statvfs_result((4096, 1024, 1000, 400, 300, 2000, 1500, 1400, 0, 255))
    monkeypatch.setattr(os, "statvfs", lambda path: result)
    read = read_statfs("/mnt/t")

    def stale(path: str) -> os.statvfs_result:
        raise OSError(errno.ESTALE, "Stale file handle", path)

    monkeypatch.setattr(os, "statvfs", stale)
    why = read_statfs("/mnt/t")
    state = mount_state_delta(
        ClientReading(None, None, statfs=read),
        ClientReading(None, None, statfs=why),
        0,
        None,
    )

    expected = Statfs(
        inodes_total=2000, inodes_free=1500, avail_bytes=307200, total_bytes=1024000
    )
    assert (read, why) == (expected, "statvfs of /mnt/t raised ESTALE")
    assert (state.statfs_before, state.statfs_after) == (expected, None)
    assert state.unread == {"statfs": why}


def nfs_block(mount_point: str, delegreturn: int | None, fstype: str = "nfs4") -> str:
    """A mountstats block on `mount_point` whose `DELEGRETURN` count is
    `delegreturn`, or which has no `DELEGRETURN` line, as an NFSv3 block has none."""
    line = (
        ""
        if delegreturn is None
        else f"\t DELEGRETURN: {delegreturn} {delegreturn} 0 0 0 0 0 0 0\n"
    )
    return (
        f"device srv:/x mounted on {mount_point} with fstype {fstype} statvers=1.1\n"
        "\tper-op statistics\n"
        "\t     GETATTR: 9 9 0 0 0 0 0 0 0\n"
        f"{line}"
    )


@pytest.mark.parametrize(
    ("before", "after", "mounts", "expected"),
    [
        pytest.param(
            nfs_block("/mnt/nfs", 5),
            nfs_block("/mnt/nfs", 245),
            ["/mnt/nfs"],
            240,
            id="reader-node",
        ),
        pytest.param(
            nfs_block("/mnt/nfs", 7),
            nfs_block("/mnt/nfs", 7),
            ["/mnt/nfs"],
            0,
            id="none-counted",
        ),
        pytest.param(
            nfs_block("/mnt/nfs", 5),
            nfs_block("/mnt/nfs", 245),
            [],
            None,
            id="no-nfs-target",
        ),
        pytest.param(
            nfs_block("/mnt/nfs", None, "nfs"),
            nfs_block("/mnt/nfs", None, "nfs"),
            ["/mnt/nfs"],
            None,
            id="nfsv3",
        ),
        pytest.param(
            nfs_block("/mnt/a", 10) + nfs_block("/mnt/b", 20),
            nfs_block("/mnt/a", 12) + nfs_block("/mnt/b", 23),
            ["/mnt/a", "/mnt/b"],
            5,
            id="two-mounts",
        ),
    ],
)
def test_delegreturns_rise_per_node(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    before: str,
    after: str,
    mounts: list[str],
    expected: int | None,
) -> None:
    """A node's delegation returns are the rise of `DELEGRETURN` summed over its NFS
    target mounts. A rise of 0 reads 0, while a target off NFS, or an NFS mount
    that does not count `DELEGRETURN`, reads None."""
    stats = tmp_path / "proc/self/mountstats"
    monkeypatch.setattr(
        prism_bench.storage.clientstats,
        "ROOT",
        fake_root(tmp_path, {"proc/self/mountstats": before}),
    )
    first = read_node(mounts, 0)
    stats.write_text(after)

    assert node_delta(first, read_node(mounts, 1), 0).delegreturns == expected


D14 = "acregmin=3,acregmax=60,acdirmin=30,acdirmax=60"
REAL_OPTS = (
    "rw,vers=4.1,rsize=1048576,wsize=1048576,namlen=255,acregmin=3,acregmax=60,"
    "acdirmin=30,acdirmax=60,hard,proto=tcp,timeo=600,retrans=2,sec=sys,"
    "lookupcache=pos,local_lock=none"
)


def opts_block(mount: str, opts: str | None, fstype: str = "nfs4") -> str:
    line = "" if opts is None else f"\topts:\t{opts}\n"
    return f"device srv:/x mounted on {mount} with fstype {fstype}\n{line}\tage:\t60\n"


@pytest.mark.parametrize(
    ("text", "mount_point", "expected"),
    [
        pytest.param(
            opts_block("/mnt/nfs", D14),
            "/mnt/nfs",
            {
                "acregmin": "3",
                "acregmax": "60",
                "acdirmin": "30",
                "acdirmax": "60",
                "lookupcache": "all",
            },
            id="default-lookupcache",
        ),
        pytest.param(
            opts_block("/mnt/nfs", REAL_OPTS),
            "/mnt/nfs",
            {
                "rw": "",
                "vers": "4.1",
                "rsize": "1048576",
                "wsize": "1048576",
                "namlen": "255",
                "acregmin": "3",
                "acregmax": "60",
                "acdirmin": "30",
                "acdirmax": "60",
                "hard": "",
                "proto": "tcp",
                "timeo": "600",
                "retrans": "2",
                "sec": "sys",
                "lookupcache": "pos",
                "local_lock": "none",
            },
            id="as-printed",
        ),
        pytest.param(opts_block("/mnt/nfs", None), "/mnt/nfs", None, id="no-opts"),
        pytest.param(
            opts_block("/scratch", "rw,relatime", "ext4"), "/scratch", None, id="ext4"
        ),
        pytest.param(
            opts_block("/mnt/nfs", "rw") + opts_block("/mnt/with\\040space", D14),
            "/mnt/with space",
            {
                "acregmin": "3",
                "acregmax": "60",
                "acdirmin": "30",
                "acdirmax": "60",
                "lookupcache": "all",
            },
            id="escaped",
        ),
    ],
)
def test_parse_mount_opts(
    text: str, mount_point: str, expected: dict[str, str] | None
) -> None:
    """The effective options are the block's `opts:` line as printed, with
    `lookupcache` `all` where the kernel leaves out its default, and None off NFS
    or without the line."""
    assert parse_mount_opts(text, mount_point) == expected


def test_node_facts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A link without a speed and one with no `speed` file both read None, and a
    target whose mount this node cannot resolve has no mount. Unreadable files,
    with no portable source either, leave every fact None and name no source."""
    known = str(tmp_path / "a")

    def entry(mountinfo: str, path: str) -> MountEntry:
        if path != known:
            raise KeyError(path)
        return MountEntry(path, "nfs4", "10.1.0.7:/export", {"vers": "4.2"})

    monkeypatch.setattr(prism_bench.storage.clientstats, "ROOT", NODE / "before")
    monkeypatch.setattr(prism_bench.storage.clientstats, "mount_entry", entry)

    facts = node_facts(1, [known, str(tmp_path / "b")])

    assert facts.model_dump() == {
        "node": 1,
        "kernel": "6.16.1-example",
        "cpu_model": "Example CPU @ 2.00GHz",
        "cpus": 2,
        "mem_total_bytes": 33554432000,
        "nic_speeds_mbps": {"eth0": 100000, "eth1": None, "lo": None},
        "mounts": [
            {
                "source": "10.1.0.7:/export",
                "options": {"vers": "4.2"},
                "effective_options": None,
                "lustre_version": None,
                "capabilities": None,
            },
            None,
        ],
        "sources": {
            "kernel": "/proc/sys/kernel/osrelease",
            "cpus": "/proc/stat",
            "cpu_model": "/proc/cpuinfo",
        },
        "tools": [],
        "tool_path": None,
        "libc": None,
        "tools_digest": None,
        "modules": {},
    }
    monkeypatch.setattr(prism_bench.storage.clientstats, "ROOT", NODE / "missing")
    monkeypatch.setattr(sys, "platform", "linux")
    for name in ("release", "processor", "machine"):
        monkeypatch.setattr(platform, name, lambda: "")
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    unread: dict[str, Any] = node_facts(0, [known]).model_dump()
    assert unread == {
        "node": 0,
        "kernel": None,
        "cpu_model": None,
        "cpus": None,
        "mem_total_bytes": None,
        "nic_speeds_mbps": {},
        "mounts": [None],
        "sources": {},
        "tools": [],
        "tool_path": None,
        "libc": None,
        "tools_digest": None,
        "modules": {},
    }


def test_node_facts_effective_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An NFS target's mount gets the `opts:` line of its mountstats block, a tmpfs
    target's gets None, and only the NFS mount point is one to read
    `DELEGRETURN` on, once however many targets it holds."""
    entries = {
        "/mnt/nfs/a": MountEntry("/mnt/nfs", "nfs4", "srv:/x", {"vers": "4.2"}),
        "/mnt/nfs/b": MountEntry("/mnt/nfs", "nfs4", "srv:/x", {"vers": "4.2"}),
        "/dev/shm/a": MountEntry("/dev/shm", "tmpfs", "tmpfs", {"rw": ""}),
    }
    stats = opts_block("/mnt/nfs", D14) + opts_block("/dev/shm", "rw", "tmpfs")
    files = {"proc/self/mountinfo": "", "proc/self/mountstats": stats}
    monkeypatch.setattr(
        prism_bench.storage.clientstats, "ROOT", fake_root(tmp_path, files)
    )
    monkeypatch.setattr(
        prism_bench.storage.clientstats, "mount_entry", lambda _, p: entries[p]
    )

    on_nfs, on_tmpfs = node_facts(0, ["/mnt/nfs/a", "/dev/shm/a"]).mounts

    assert on_nfs is not None and on_tmpfs is not None
    assert (on_nfs.effective_options, on_tmpfs.effective_options) == (
        {
            "acregmin": "3",
            "acregmax": "60",
            "acdirmin": "30",
            "acdirmax": "60",
            "lookupcache": "all",
        },
        None,
    )
    assert nfs_mount_points(["/dev/shm/a", "/mnt/nfs/b", "/mnt/nfs/a"]) == ["/mnt/nfs"]


def test_node_facts_modules(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A module with a `version` and a `srcversion` file names both, a built-in one
    that shows only its parameters names neither, and a module that
    `/sys/module` does not show is left out."""
    files = {
        "sys/module/nfs/version": "1.2.0\n",
        "sys/module/nfs/srcversion": "8C1F2A0D3B5E6F7A8B9C0D1\n",
        "sys/module/sunrpc/parameters/tcp_slot_table_entries": "2\n",
        "sys/module/ext4/srcversion": "ABC\n",
    }
    monkeypatch.setattr(
        prism_bench.storage.clientstats, "ROOT", fake_root(tmp_path, files)
    )

    assert node_facts(0, []).modules == {
        "nfs": ModuleIdentity(version="1.2.0", srcversion="8C1F2A0D3B5E6F7A8B9C0D1"),
        "sunrpc": ModuleIdentity(version=None, srcversion=None),
    }


@pytest.mark.parametrize(
    ("files", "fs_type", "version"),
    [
        pytest.param(
            {"sys/fs/lustre/version": "2.15.5\n"}, "lustre", "2.15.5", id="sys"
        ),
        pytest.param(
            {"proc/fs/lustre/version": "lustre: 2.10.8\nkernel: patchless_client\n"},
            "lustre",
            "2.10.8",
            id="proc",
        ),
        pytest.param(
            {
                "sys/fs/lustre/version": "2.16.1\n",
                "proc/fs/lustre/version": "lustre: 2.10.8\n",
            },
            "lustre",
            "2.16.1",
            id="sys-first",
        ),
        pytest.param({"sys/fs/lustre/version": "\n"}, "lustre", None, id="empty"),
        pytest.param({}, "lustre", None, id="unreadable"),
        pytest.param({"sys/fs/lustre/version": "2.15.5\n"}, "nfs4", None, id="nfs"),
    ],
)
def test_node_facts_lustre_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    files: dict[str, str],
    fs_type: str,
    version: str | None,
) -> None:
    """A Lustre target's mount names the client version that the node can read,
    from /sys before /proc, and None when neither is readable or off Lustre."""
    files = {"proc/self/mountinfo": "", **files}
    monkeypatch.setattr(
        prism_bench.storage.clientstats, "ROOT", fake_root(tmp_path, files)
    )
    monkeypatch.setattr(
        prism_bench.storage.clientstats,
        "mount_entry",
        lambda _, p: MountEntry("/mnt/fs", fs_type, "10.0.0.1@tcp:/fs", {"rw": ""}),
    )

    (mount,) = node_facts(0, ["/mnt/fs/a"]).mounts

    assert mount is not None and mount.lustre_version == version


CLIENT_STATE_OPS = [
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
]


@pytest.mark.parametrize(
    ("grown", "expected"),
    [
        pytest.param(
            {"READ_PLUS": 17}, [("data", 17), ("metadata", 0)], id="read-plus"
        ),
        pytest.param(
            {"ALLOCATE": 5, "DEALLOCATE": 7},
            [("data", 12), ("metadata", 0)],
            id="fallocate",
        ),
        pytest.param(
            {"COPY": 10, "CLONE": 3}, [("data", 13), ("metadata", 0)], id="offload"
        ),
        pytest.param({"LOCK": 17}, [("data", 0), ("metadata", 17)], id="lock"),
        pytest.param(
            {
                "MKDIR": 3,
                "RMDIR": 5,
                "SYMLINK": 7,
                "MKNOD": 11,
                "LINK": 13,
                "READLINK": 17,
            },
            [("data", 0), ("metadata", 56)],
            id="v3-namespace",
        ),
        pytest.param(
            {"SEEK": 2, "LAYOUTGET": 3, "GETXATTR": 4, "NEW_OP": 8},
            [("data", 0), ("metadata", 17)],
            id="unlisted",
        ),
        pytest.param({"SEQUENCE": 17}, [("data", 0), ("metadata", 0)], id="sequence"),
        pytest.param(
            {name: 1 + i for i, name in enumerate(CLIENT_STATE_OPS)},
            [("data", 0), ("metadata", 0)],
            id="client-state",
        ),
    ],
)
def test_client_caused_ops_count(
    grown: dict[str, int], expected: list[tuple[str, int]]
) -> None:
    """An op count that rises counts in its class, unless the NFS client sends that
    op on its own to keep its lease, session, state, or pNFS layouts."""

    def reading(scale: int) -> str:
        lines = "".join(
            f"\t{op}: {n * scale} 0 0 0 0 0 0 0 0\n" for op, n in grown.items()
        )
        return (
            "device srv:/export mounted on /mnt/nfs with fstype nfs4 statvers=1.1\n"
            f"\tper-op statistics\n{lines}"
        )

    before = parse_mountstats(reading(0), "/mnt/nfs")
    after = parse_mountstats(reading(1), "/mnt/nfs")

    delta = counters_delta(before, after, 0, None)

    assert [(c.op_class, c.rpc_ops) for c in delta] == expected


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        pytest.param("before", "after", {"CREATE": 4, "READ": 20}, id="v4.0"),
        pytest.param("pnfs-before", "pnfs-returns", {}, id="layout-returns"),
        pytest.param("pnfs-returns", "pnfs-read", {"READ": 1}, id="one-read"),
        pytest.param("pnfs-read", "pnfs-before", "unknown", id="counts-fall"),
        pytest.param("before", "pnfs-before", "unknown", id="remount"),
    ],
)
def test_used_ops(
    before: str, after: str, expected: dict[str, int] | Literal["unknown"]
) -> None:
    """Only a rise of an op outside `STATE_OPS` ends the idle window, and each such op
    is named with its rise, in name order. Layout returns, device lookups, layout
    reports, and lease renewals alone leave the window idle. A count that fell,
    as READ and SEQUENCE do from the pNFS read to the pNFS mount reading, or an
    op line that vanished, as the v4.0 lines do from the v4.0 to the pNFS
    reading, a remount, makes the window unknown, since the fall can hide an op
    that ran."""
    old = parse_nfs_ops((FIXTURES / f"{before}.txt").read_text(), "/mnt/with space")
    new = parse_nfs_ops((FIXTURES / f"{after}.txt").read_text(), "/mnt/with space")
    assert old is not None and new is not None

    found = used_ops(old, new)
    assert (found if found == "unknown" else list(found.items())) == (
        expected if expected == "unknown" else list(expected.items())
    )


def nfs_text(**counts: int) -> str:
    """A mountstats text of one NFS mount on `/mnt/nfs` whose per-op lines give
    each op of `counts` that many calls and transmissions, every other number 0."""
    lines = "".join(f"\t{op}: {n} {n} 0 0 0 0 0 0 0\n" for op, n in counts.items())
    return (
        "device srv:/export mounted on /mnt/nfs with fstype nfs4 statvers=1.1\n"
        f"\tper-op statistics\n{lines}"
    )


def nfs_ops(**counts: int) -> dict[str, NfsOp]:
    found = parse_nfs_ops(nfs_text(**counts), "/mnt/nfs")
    assert found is not None
    return found


def test_new_op_line_counts_from_zero() -> None:
    """An op line that only the second reading holds counts from 0, so it is a
    rise and not a fall. The kernel prints a line for every op of the mount's NFS
    version, zero counts included (net/sunrpc/stats.c, rpc_clnt_show_stats), as
    tests/fixtures/mountstats/before.txt shows, so only a change of the op set
    between the two readings gives such a line."""
    assert used_ops(nfs_ops(NULL=1), nfs_ops(NULL=1, READ=1)) == {"READ": 1}


def fallen_class_sums() -> object:
    """The data ops of the mount's class sums went from 30 to 10."""
    before = parse_mountstats(nfs_text(READ=30), "/mnt/nfs")
    after = parse_mountstats(nfs_text(READ=10), "/mnt/nfs")
    return counters_delta(before, after, 0, None)


def fallen_client() -> object:
    """READ went from 9 calls to 4 between two readings 1 s apart."""
    before = ClientReading(nfs_ops(READ=9), None, at_ns=0)
    after = ClientReading(nfs_ops(READ=4), None, at_ns=10**9)
    return client_delta(before, after, 0, None)


def fallen_state() -> object:
    """SEQUENCE, a state op, went from 9 calls to 4."""
    before = ClientReading(nfs_ops(SEQUENCE=9), None)
    after = ClientReading(nfs_ops(SEQUENCE=4), None)
    state = mount_state_delta(before, after, 0, None)
    return state.state_calls, state.unread


def fallen_copy() -> object:
    """The probe's COPY went from 0 to 1 while the READ bytes the client received
    fell from 10 MiB to 0, as after a remount."""
    return offload(snapshot(read_recv=10 * 2**20), snapshot(copy_ops=1), "/mnt/nfs")


@pytest.mark.parametrize(
    ("observe", "expected"),
    [
        pytest.param(
            fallen_class_sums, [ClientCounters(node=0, target=None)], id="class-sums"
        ),
        pytest.param(
            fallen_client,
            [ClientCounters(node=0, target=None, interval_ns=10**9)],
            id="client",
        ),
        pytest.param(
            fallen_state,
            (None, {"state_calls": "counter fell between readings"}),
            id="state-calls",
        ),
        pytest.param(fallen_copy, MISS, id="copy-offload"),
    ],
)
def test_fallen_counters_read_unknown(
    observe: Callable[[], object], expected: object
) -> None:
    """A per-op count that fell between two readings of a mount, as a remount
    resets every count, makes every per-op delta of the pair unknown, never a
    negative count or a proof."""
    assert observe() == expected


def two_nodes(copies_before: int) -> list[ClientCounters]:
    """The client counters of a phase whose readings came 1 s apart, on nodes 0
    and 1, each of which sent 2,000 GETATTR calls. Node 0 sent 10 COPY calls,
    and node 1's COPY count went from `copies_before` to 50, so from 1,000 it
    fell, as after a remount."""
    return [
        *client_delta(
            ClientReading(nfs_ops(COPY=0, GETATTR=0), None, at_ns=0),
            ClientReading(nfs_ops(COPY=10, GETATTR=2000), None, at_ns=10**9),
            0,
            None,
        ),
        *client_delta(
            ClientReading(nfs_ops(COPY=copies_before, GETATTR=0), None, at_ns=0),
            ClientReading(nfs_ops(COPY=50, GETATTR=2000), None, at_ns=10**9),
            1,
            None,
        ),
    ]


def offload_of(client: list[ClientCounters]) -> object:
    """The `copy_offload` of a phase in which ranks 0 and 1, on nodes 0 and 1,
    copied 1 GB each."""
    ranks = [
        PerRankRecord(rank=n, duration_ns=10**9, bytes=10**9, ops=1000, node=n)
        for n in (0, 1)
    ]
    return copy_offload(client, ranks)


def scan_rate_of(client: list[ClientCounters]) -> object:
    """The `md_ops_per_s` that rank 0 records for a paced scan phase."""
    tally = ScanTally(
        scan_rate=1.0, due=1, entries=1, response_ns=[1], per_entry_ns=[1]
    )
    return prism_bench.runner._scan_record([tally], 10**9, client).md_ops_per_s


def md_calls_of(client: list[ClientCounters]) -> object:
    """The summary's `md_calls_per_op` of an nfs4 phase of 1,000 creates on each
    of nodes 0 and 1."""
    phase = make_phase([(0, 10**9, 0, 1000), (1, 10**9, 0, 1000)], name="create")
    record = make_record(
        phase.model_copy(update={"client": client}),
        scenario="metadata.create",
        params={"files_per_rank": 1000},
        fs_type="nfs4",
    )
    return build_summary([record]).phases[0].md_calls_per_op


@pytest.mark.parametrize(
    ("observe", "counted", "fallen"),
    [
        pytest.param(
            offload_of,
            CopyOffload(
                copy_calls=60,
                copy_errors=0,
                write_bytes=0,
                client_share=0.0,
                fallback_nodes=[],
                offloaded=True,
            ),
            CopyOffload(
                copy_calls=10,
                copy_errors=0,
                write_bytes=0,
                client_share=None,
                fallback_nodes=[],
                offloaded=False,
            ),
            id="copy-offload",
        ),
        pytest.param(scan_rate_of, 4000.0, None, id="md-ops-per-s"),
        pytest.param(md_calls_of, 2.0, None, id="md-calls-per-op"),
    ],
)
def test_sums_over_nodes_leave_a_fallen_node_unknown(
    observe: Callable[[list[ClientCounters]], object], counted: object, fallen: object
) -> None:
    """A sum of a phase's NFS calls over its nodes counts both nodes when both
    were read. When node 1's counters fell, its calls are unknown, so a sum that
    would leave them out is None, and the copies of node 0 alone never show the
    phase offloaded."""
    assert (observe(two_nodes(0)), observe(two_nodes(1000))) == (counted, fallen)


def test_delegation_returns_are_not_use() -> None:
    """A rise of `DELEGRETURN` counts in `delegreturns` but not as use of the mount,
    since a client returns a delegation when the server recalls it."""
    before = parse_nfs_ops(nfs_block("/mnt/nfs", 7), "/mnt/nfs")
    after = parse_nfs_ops(nfs_block("/mnt/nfs", 9), "/mnt/nfs")
    assert before is not None and after is not None

    assert used_ops(before, after) == {}


def test_listing_calls_per_second_cover_the_window_of_their_readings() -> None:
    """30 READDIRPLUS calls counted between readings 3 s apart give 10 calls per
    second and 20 entries per call over 600 entries, whatever the phase's wall
    inside that window."""
    zero = NfsOp(0, 0, 0, 0, 0, 0, 0, 0)
    before = ClientReading({"READDIRPLUS": zero}, None, at_ns=10**9)
    after = ClientReading(
        {"READDIRPLUS": NfsOp(30, 30, 0, 30 * 4096, 0, 30, 60, 0)},
        None,
        at_ns=4 * 10**9,
    )
    entries = client_delta(before, after, 0, None)
    [metadata] = [with_per_call(c, 600) for c in entries if c.op_class == "metadata"]
    assert metadata.interval_ns == 3 * 10**9
    assert metadata.per_call is not None
    n = metadata.per_call["READDIRPLUS"]
    assert (n.calls_per_s, n.entries_per_call, n.rtt_per_call_ns) == (10.0, 20.0, 1e6)
