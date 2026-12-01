# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Host values, listings, and tool messages that are not UTF-8."""

import codecs
import errno
import json
import locale
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from support.fakes import run_on_fake_clock

from prism_bench import cli, runner, selfcheck, toolchain
from prism_bench.dist import context, launch
from prism_bench.errors import ScenarioError
from prism_bench.scenarios import (
    agent,
    agent_tools,
    base,
    cpu,
    swarm_checkout,
    workflow,
)
from prism_bench.storage import cache, clientstats, posix

linux_proc = pytest.mark.skipif(sys.platform != "linux", reason="needs Linux /proc")


def test_a_boot_id_that_is_not_utf8_uses_the_hostname(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boot_id = tmp_path / "boot_id"
    boot_id.write_bytes(b"\xff\n")
    monkeypatch.setattr(context, "BOOT_ID", boot_id)
    name = socket.gethostname()
    assert context.host_of() == context.Host(name, name)


def test_an_overflow_id_that_is_not_utf8_raises_eilseq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "sys/kernel/overflowuid"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\xff\n")
    monkeypatch.setattr(cache, "_PROC", tmp_path)
    with pytest.raises(OSError) as raised:
        cache._overflow("uid")
    assert (raised.value.errno, raised.value.filename) == (errno.EILSEQ, str(path))


def test_a_cfs_quota_that_is_not_utf8_reads_as_unreadable(tmp_path: Path) -> None:
    (tmp_path / "cpu.cfs_quota_us").write_bytes(b"\xff\n")
    (tmp_path / "cpu.cfs_period_us").write_bytes(b"100000\n")
    assert cpu.cfs_quota(tmp_path) is None


def test_a_dentry_count_that_is_not_utf8_reads_as_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "proc/sys/fs/dentry-state"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\xff 0 0 0 0 0\n")
    monkeypatch.setattr(clientstats, "ROOT", tmp_path)
    assert clientstats.read_dentries() == f"read of {path} raised EILSEQ"


def test_a_proc_stat_that_is_not_utf8_reads_as_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    stat = root / "proc/stat"
    stat.parent.mkdir(parents=True)
    stat.write_bytes(b"cpu 1 2 3 4 5 6 7 8 9 10\nintr 1\xff\n")
    monkeypatch.setattr(clientstats, "ROOT", root)
    assert clientstats.read_node([], 0).cpu_ticks is None


def test_llite_stats_that_are_not_utf8_read_as_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    stats = root / "sys/kernel/debug/lustre/llite/lfs-ffff9a8b4c3d2000/stats"
    stats.parent.mkdir(parents=True)
    stats.write_bytes(
        b"snapshot_time 1234567890.000000 secs.nsecs\n"
        b"read_bytes 1\xff samples [bytes] 4096 4096 4096\n"
    )
    monkeypatch.setattr(clientstats, "ROOT", root)
    assert (
        clientstats.read_llite("10.0.0.7@tcp:/lfs") == f"read of {stats} raised EILSEQ"
    )


def patch_cgroup_root(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mount_point: bytes = b"/sys/fs/cgroup",
    cgroup_path: bytes = b"/caf\xe9",
) -> None:
    proc = root / "proc/self"
    proc.mkdir(parents=True)
    (proc / "mountinfo").write_bytes(
        b"30 25 0:26 / " + mount_point + b" rw,nosuid shared:4 - cgroup2 cgroup2 rw\n"
    )
    (proc / "cgroup").write_bytes(b"0::" + cgroup_path + b"\n")
    name = mount_point + cgroup_path
    for suffix, current, limit in (
        (name, b"100\n", b"200\n"),
        (name.replace(b"\xe9", b"\\xe9"), b"999\n", b"1999\n"),
    ):
        directory = os.fsencode(root) + suffix
        os.makedirs(directory)
        cgroup = Path(os.fsdecode(directory))
        (cgroup / "memory.current").write_bytes(current)
        (cgroup / "memory.max").write_bytes(limit)
        (cgroup / "memory.events").write_bytes(
            b"low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n"
        )
    monkeypatch.setattr(clientstats, "ROOT", root)


@linux_proc
def test_a_cgroup_path_that_is_not_utf8_reads_as_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    patch_cgroup_root(root, monkeypatch)
    reading = clientstats.read_memory_cgroup()
    assert clientstats.cgroup_dir() is None, reading
    assert reading == f"read of {root / 'proc/self/cgroup'} raised EILSEQ"


@linux_proc
def test_a_cgroup_mount_point_that_is_not_utf8_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    patch_cgroup_root(
        root, monkeypatch, mount_point=b"/sys/fs/cgroup\xe9", cgroup_path=b"/job"
    )
    reading = clientstats.read_memory_cgroup()
    assert clientstats.cgroup_mounts() == [], reading
    assert reading == f"memory controller not enabled for {root / 'sys/fs/cgroup/job'}"


@linux_proc
def test_a_v1_cgroup_path_that_is_not_utf8_gives_no_quota_and_no_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cgroup v1 `/proc/self/cgroup` whose path is not UTF-8 gives a
    `cpu_cgroup` with every field None and no `_cgroup_room` of `pids`, so PRISM
    reads neither that cgroup nor the decoy named by its `\\xe9` escape, each of
    which holds a quota and a pids count."""
    root = tmp_path / "root"
    proc = root / "proc/self"
    proc.mkdir(parents=True)
    (proc / "mountinfo").write_bytes(
        b"40 25 0:30 / /sys/fs/cgroup/cpu,cpuacct rw,nosuid shared:9"
        b" - cgroup cgroup rw,cpu,cpuacct\n"
        b"41 25 0:31 / /sys/fs/cgroup/pids rw,nosuid shared:10 - cgroup cgroup rw,pids\n"
    )
    (proc / "cgroup").write_bytes(b"5:pids:/caf\xe9\n4:cpu,cpuacct:/caf\xe9\n")
    cgroups = os.fsencode(root) + b"/sys/fs/cgroup/"
    for name, quota, pids in (
        (b"caf\xe9", b"50000", b"5"),
        (b"caf\\xe9", b"25000", b"9"),
    ):
        for file, text in (
            (b"cpu,cpuacct/" + name + b"/cpu.cfs_quota_us", quota),
            (b"cpu,cpuacct/" + name + b"/cpu.cfs_period_us", b"100000"),
            (b"pids/" + name + b"/pids.max", b"100"),
            (b"pids/" + name + b"/pids.current", pids),
        ):
            os.makedirs(os.path.dirname(cgroups + file), exist_ok=True)
            with open(cgroups + file, "wb") as f:
                f.write(text + b"\n")
    monkeypatch.setattr(clientstats, "ROOT", root)
    assert (cpu.cpu_cgroup("v1"), agent._cgroup_room("pids")) == (
        cpu.CpuCgroup(None, None, None, None, None, None),
        None,
    )


@linux_proc
@pytest.mark.usefixtures("empty_path")
def test_a_run_records_a_cgroup_path_that_is_not_utf8_as_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "root"
    patch_cgroup_root(root, monkeypatch)
    target = tmp_path / "target"
    target.mkdir()
    run_on_fake_clock(monkeypatch)
    exit_code = cli.main(
        [
            "run",
            "selftest.sleep",
            "--target",
            str(target),
            "--set",
            "ops=1",
            "--out",
            str(tmp_path / "out"),
            "--json",
        ]
    )
    record = json.loads(capsys.readouterr().out)
    assert exit_code == 0, record
    counters = record["phases"][0]["node_counters"][0]
    assert counters["memory_cgroup"] is None, counters["memory_cgroup"]
    assert (
        counters["unread"]["memory_cgroup"]
        == f"read of {root / 'proc/self/cgroup'} raised EILSEQ"
    )


def patch_mountinfo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    table = (
        b"9999 1 0:999 / /caf\xe9 rw,relatime shared:999 - tmpfs tmpfs rw\n"
        + Path("/proc/self/mountinfo").read_bytes()
    )
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_bytes(table)
    root = tmp_path / "root"
    root_mountinfo = root / "proc/self/mountinfo"
    root_mountinfo.parent.mkdir(parents=True)
    root_mountinfo.write_bytes(table)
    for module in (
        posix,
        runner,
        selfcheck,
        clientstats,
        toolchain,
        agent,
        agent_tools,
        base,
        workflow,
    ):
        monkeypatch.setattr(module, "MOUNTINFO", str(mountinfo))
    monkeypatch.setattr(clientstats, "ROOT", root)


def env_target(target: Path, capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    exit_code = cli.main(["env", "--target", str(target), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert exit_code == 0, doc
    facts: dict[str, Any] = doc["target"]
    return facts


@linux_proc
@pytest.mark.usefixtures("empty_path")
def test_env_reads_mountinfo_with_a_mount_point_that_is_not_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    expected = env_target(tmp_path, capsys)
    patch_mountinfo(tmp_path, monkeypatch)
    actual = env_target(tmp_path, capsys)
    fields = ("fs_type", "mount_source", "mount_options")
    assert {key: actual[key] for key in fields} == {
        key: expected[key] for key in fields
    }


@linux_proc
@pytest.mark.usefixtures("empty_path")
def test_run_reads_mountinfo_with_a_mount_point_that_is_not_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    expected = env_target(tmp_path, capsys)["fs_type"]
    patch_mountinfo(tmp_path, monkeypatch)
    run_on_fake_clock(monkeypatch)
    exit_code = cli.main(
        [
            "run",
            "selftest.sleep",
            "--target",
            str(tmp_path),
            "--set",
            "ops=1",
            "--out",
            str(tmp_path / "out"),
            "--json",
        ]
    )
    record = json.loads(capsys.readouterr().out)
    assert exit_code == 0, record
    assert (record["status"], record["target"]["fs_type"]) == ("ok", expected)


@linux_proc
def test_check_on_target_reads_mountinfo_with_a_mount_point_that_is_not_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_mountinfo(tmp_path, monkeypatch)
    base.check_on_target("dataset_dir", str(tmp_path / "sub"), str(tmp_path))


@linux_proc
def test_agent_reads_mountinfo_with_a_mount_point_that_is_not_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = agent._Roots(str(tmp_path), str(tmp_path), None)
    expected = agent._mounts(roots)
    patch_mountinfo(tmp_path, monkeypatch)
    assert agent._mounts(roots) == expected


@pytest.fixture(
    params=[
        pytest.param((b"caf\xe9", "caf\\xe9"), id="byte"),
        pytest.param(
            (("ab" + "é" * 7).encode()[:15], "ab" + "é" * 6 + "\\xc3"), id="cut"
        ),
    ]
)
def proc_table(
    tmp_path: Path, request: pytest.FixtureRequest
) -> tuple[Path, Path, str]:
    name, expected_comm = request.param
    proc = tmp_path / "proc"
    tree = tmp_path / "tree"
    tree.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    parent, uid = os.getpid(), os.getuid()
    for pid, comm, ppid, real_uid, threads, cwd in (
        (100, name, parent, uid, 3, tree),
        (101, b"worker", parent, uid, 2, elsewhere),
        (102, b"other", parent + 1, uid + 1, 7, elsewhere),
    ):
        entry = proc / str(pid)
        (entry / "fd").mkdir(parents=True)
        (entry / "stat").write_bytes(
            f"{pid} (".encode() + comm + f") S {ppid} 0 0 0 0 0\n".encode()
        )
        counts = (
            f"\nUid:\t{real_uid}\t{real_uid}\t{real_uid}\t{real_uid}\n"
            f"Threads:\t{threads}\n"
        )
        (entry / "status").write_bytes(b"Name:\t" + comm + counts.encode())
        (entry / "comm").write_bytes(comm + b"\n")
        (entry / "cwd").symlink_to(os.path.realpath(cwd))
    held = tree / "held"
    held.touch()
    (proc / "101/fd/3").symlink_to(os.path.realpath(held))
    return proc, tree, expected_comm


def test_launch_finds_a_child_whose_name_is_not_utf8(
    proc_table: tuple[Path, Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    proc, _, _ = proc_table
    monkeypatch.setattr(launch, "_PROC", str(proc))
    assert launch._children() == {100, 101}


def test_checkout_reads_a_holder_whose_name_is_not_utf8(
    proc_table: tuple[Path, Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    proc, tree, expected_comm = proc_table
    monkeypatch.setattr(swarm_checkout, "_PROC", str(proc))
    assert swarm_checkout._holders(str(tree)) == [
        {"pid": 100, "comm": expected_comm},
        {"pid": 101, "comm": "worker"},
    ]


def test_agent_counts_threads_of_a_process_whose_name_is_not_utf8(
    proc_table: tuple[Path, Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    proc, _, _ = proc_table
    monkeypatch.setattr(agent, "_PROC", str(proc))
    assert agent._uid_threads(os.getuid()) == 5


@linux_proc
@pytest.mark.skipif(
    codecs.lookup(locale.getpreferredencoding(False)).name != "utf-8",
    reason="needs a UTF-8 locale",
)
@pytest.mark.parametrize("returncode", [0, 1])
def test_a_dd_message_that_is_not_utf8_reads_escaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int
) -> None:
    dd = tmp_path / "dd"
    dd.write_text(f"#!/bin/sh\nprintf 'caf\\351 copied\\n' >&2\nexit {returncode}\n")
    dd.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    path = tmp_path / "data"
    path.touch()
    operands = [f"if={path}", "of=/dev/null"]
    began = time.time()
    if returncode == 0:
        assert isinstance(
            selfcheck._time_dd(path, operands, 1, began), selfcheck.Sample
        )
    else:
        with pytest.raises(ScenarioError) as raised:
            selfcheck._time_dd(path, operands, 1, began)
        assert str(raised.value) == f"dd {' '.join(operands)} exited 1: caf\\xe9 copied"
