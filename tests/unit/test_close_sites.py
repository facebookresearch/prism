# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Every close of an fd in src/ and tools/ is a close that PRISM names when it
fails, by `faults.close_fault` and the helpers on it, or one of the closes below
of an fd that holds no file on the target. The scan does not see a close reached
through `getattr`, an fd that `os.dup2` replaces, a file object's `close`, or the
`close` of a libc held on an attribute or imported from another module. No code
under src/prism_bench makes a bare `close_fault` call, which drops its `Fault`,
outside the listed calls on fds that hold no file data."""

import ast
import contextlib
import errno
import json
import os
import re
import struct
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from support.planted import run_ranks
from support.profiles import small_tree_doc
from support.ranks import Notes, run_process_ranks, run_thread_ranks

from prism_bench.scenarios import cpu, workers

ROOT = Path(__file__).resolve().parents[2]

ALLOWED: dict[tuple[str, str], tuple[int, str]] = {
    ("src/prism_bench/output.py", "discard_stdout"): (
        1,
        "the /dev/null fd copied onto stdout, which holds no file on the target",
    ),
    ("src/prism_bench/runner.py", "run_job.free_spare"): (
        1,
        "rank 0's spare fd on the null device, which holds no file on the target",
    ),
    ("src/prism_bench/storage/faults.py", "close_fault"): (
        1,
        "the close every named close goes through; it returns the close's Fault",
    ),
    ("src/prism_bench/storage/faults.py", "_rmtree_syscall"): (
        1,
        "no close: it names os.close as a call whose error shutil.rmtree reports",
    ),
    ("src/prism_bench/scenarios/cpu.py", "LimitWatch.__init__"): (
        1,
        "an inotify fd on cgroup files, closed when a watch cannot be armed",
    ),
    ("src/prism_bench/scenarios/cpu.py", "LimitWatch.close"): (
        1,
        "the same inotify fd, a diagnostic that reads None once closed",
    ),
    ("src/prism_bench/scenarios/workers.py", "become_worker"): (
        1,
        (
            "the sockets and pipes a forked worker inherits, since every scenario "
            "forks its workers with no fd on the target open "
            "(test_workers_fork_with_no_target_fd_open)"
        ),
    ),
    ("src/prism_bench/scenarios/child.py", "run_child"): (
        2,
        "pipe ends between PRISM and a child process, which hold no file",
    ),
    ("src/prism_bench/storage/posix.py", "_mount_id"): (
        1,
        "an O_PATH fd, which opens no file, so its close flushes nothing",
    ),
    ("tools/check_scenario.py", "_TracedOs.close"): (
        1,
        "the scenario checker's traced os, which logs each close and makes it",
    ),
    ("tools/agent_fidelity.py", "_replay"): (
        2,
        "the fd of the FIFO that releases the harness agents, which holds no file data",
    ),
    ("tools/fault_matrix.py", "_Opens.__init__"): (
        1,
        "an inotify fd of the fault tool, closed when its watch cannot be added",
    ),
    ("tools/fault_matrix.py", "_on_lookups"): (
        1,
        "a read-only fd that a lookup fault breaks after its open, so no caller gets it",
    ),
    ("tools/fault_matrix.py", "_StaleRead.patch.os_open"): (
        1,
        "a read-only fd that the fault tool's stale read swaps for an old copy",
    ),
    ("tools/fault_matrix.py", "_StaleRead.patch.replace_fd"): (
        1,
        "the anonymous copy of a stale read's bytes, which dup2 puts on the reader's fd",
    ),
}
"""Each allowed close site, by file and the qualified name of the function
that holds it: how many it holds, and why its fd holds no file on the target."""

ALLOWED_FAULT_DROPS: dict[tuple[str, str], tuple[int, str]] = {
    ("src/prism_bench/runner.py", "run_job"): (
        1,
        "the writeback cursor's read-only directory fd holds no file data",
    ),
    ("src/prism_bench/storage/cache.py", "baseline_sync"): (
        1,
        "the read-only directory fd closed after fstat fails holds no file data",
    ),
}
"""Each allowed bare `close_fault` call, which drops the `Fault` of a failed close,
by file and the qualified name of the function that holds it: how many it
holds, and why its fd holds no file data."""


_CLOSES = ("close", "closerange")
_MAY_CLOSE = re.compile(r"\bos\.close|\bfrom os import\b|\bos as\b|\bCDLL\b")
"""Text that each form of close needs, so a file without it needs no parse."""


def _os_closes(path: Path) -> Counter[str]:
    """Return how many closes of fds each function of `path` holds, by its
    qualified name: each reference to `close` or `closerange` of the `os` module
    under any name, a call or a callable passed on, each `from os import` of one,
    and each `close` of a libc that `ctypes.CDLL` loaded."""
    text = path.read_text()
    found: Counter[str] = Counter()
    if not _MAY_CLOSE.search(text):
        return found
    tree = ast.parse(text)
    mods, libcs = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.asname or a.name for a in node.names if a.name == "os"}
        elif isinstance(node, ast.Assign) and _loads_libc(node.value):
            libcs |= {t.id for t in node.targets if isinstance(t, ast.Name)}

    def walk(node: ast.AST, names: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                walk(child, [*names, child.name])
                continue
            if isinstance(child, ast.ImportFrom) and child.module == "os":
                found[".".join(names)] += sum(a.name in _CLOSES for a in child.names)
            if isinstance(child, ast.Attribute) and child.attr in _CLOSES:
                owner = child.value
                if (isinstance(owner, ast.Name) and owner.id in mods | libcs) or (
                    _loads_libc(owner)
                ):
                    found[".".join(names)] += 1
            walk(child, names)

    walk(tree, [])
    return +found


def _loads_libc(node: ast.AST) -> bool:
    """Return whether `node` is a call of `ctypes.CDLL` or `CDLL`."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    return (isinstance(func, ast.Attribute) and func.attr == "CDLL") or (
        isinstance(func, ast.Name) and func.id == "CDLL"
    )


def test_every_os_close_is_named_or_allowed() -> None:
    """An `os.close` of a target fd raises the bare `OSError` of a close that fails,
    which the run reports as `scenario_error` with no path, or lets it replace
    the error in flight. Each one outside `ALLOWED` fails this test, and so does
    an `ALLOWED` entry that no longer matches its site. A file object's `close`
    is out of its reach."""
    paths = sorted((ROOT / "src").rglob("*.py")) + sorted(
        (ROOT / "tools").rglob("*.py")
    )
    found = {
        (str(path.relative_to(ROOT)), name): count
        for path in paths
        for name, count in _os_closes(path).items()
    }
    allowed = {site: count for site, (count, _) in ALLOWED.items()}
    assert found == allowed


def test_every_form_of_close_counts(tmp_path: Path) -> None:
    """The scan finds `os.close` under another name of `os`, a `from os import` of
    `close` or `closerange`, `os.closerange`, and the `close` of a libc that
    `ctypes.CDLL` loaded, and no file object's `close`."""
    source = tmp_path / "m.py"
    source.write_text(
        "import ctypes\n"
        "import os as o\n"
        "from os import close as shut, closerange\n"
        "libc = ctypes.CDLL(None)\n"
        "def f(fd, f):\n"
        "    o.close(fd)\n"
        "    o.closerange(3, 9)\n"
        "    libc.close(fd)\n"
        "    ctypes.CDLL(None).close(fd)\n"
        "    f.close()\n"
        "class C:\n"
        "    def g(self, fd):\n"
        "        run(fd, o.close)\n"
    )
    assert _os_closes(source) == {"": 2, "f": 4, "C.g": 1}


def _bare_close_faults(path: Path) -> dict[str, list[int]]:
    """Return the lines of bare `close_fault` calls, by qualified scope name."""
    found: dict[str, list[int]] = {}

    def walk(node: ast.AST, names: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                walk(child, [*names, child.name])
                continue
            if isinstance(child, ast.Expr) and isinstance(child.value, ast.Call):
                func = child.value.func
                if (isinstance(func, ast.Name) and func.id == "close_fault") or (
                    isinstance(func, ast.Attribute) and func.attr == "close_fault"
                ):
                    found.setdefault(".".join(names), []).append(child.lineno)
            walk(child, names)

    walk(ast.parse(path.read_text(), filename=str(path)), [])
    return found


def test_every_close_fault_is_used_or_allowed() -> None:
    """A bare `close_fault` call drops the `Fault` of a failed close, so the run
    never sees it. Each one under src/prism_bench outside `ALLOWED_FAULT_DROPS`
    fails this test, named by file and line, and so does an entry that no longer
    matches its site."""
    found = {
        (str(path.relative_to(ROOT)), name): lines
        for path in sorted((ROOT / "src" / "prism_bench").rglob("*.py"))
        for name, lines in _bare_close_faults(path).items()
    }
    allowed = {site: count for site, (count, _) in ALLOWED_FAULT_DROPS.items()}
    problems = [
        f"{path}:{line}: bare close_fault in {name or '<module>'}"
        for (path, name), lines in found.items()
        if len(lines) > allowed.get((path, name), 0)
        for line in lines
    ]
    problems.extend(
        f"{path}: stale close_fault allowance in {name}"
        for (path, name), count in allowed.items()
        if len(found.get((path, name), [])) < count
    )
    assert not problems, "\n".join(problems)


def test_only_bare_close_fault_calls_count(tmp_path: Path) -> None:
    """Scan a module with bare and kept calls. Find only the two bare calls."""
    source = tmp_path / "m.py"
    source.write_text(
        "def f(fd, p):\n"
        "    close_fault(fd, p)\n"
        "    shut = close_fault(fd, p)\n"
        "    if (shut := close_fault(fd, p)) is not None:\n"
        "        report(shut)\n"
        "    report(close_fault(fd, p))\n"
        "    return close_fault(fd, p)\n"
        "class C:\n"
        "    async def g(self, fd, p):\n"
        "        faults.close_fault(fd, p)\n"
    )
    assert _bare_close_faults(source) == {"f": [2], "C.g": [10]}


@pytest.fixture
def armed_limit_watch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> cpu.LimitWatch:
    """Arm an inotify watch on files in a fake cgroup."""
    group = tmp_path / "cgroup"
    group.mkdir()
    for name in (*cpu.LIMIT_FILES, *cpu.SHARE_FILES, *cpu.MEMBER_FILES):
        (group / name).write_text("")
    monkeypatch.setattr(cpu, "v2_mount", lambda: SimpleNamespace(point=group))
    watch = cpu.LimitWatch(group)
    assert watch._fd is not None
    return watch


@pytest.mark.parametrize(
    ("fail", "expected"),
    [
        pytest.param(True, (("OSError", errno.EIO), None, None, 1), id="eio"),
        pytest.param(False, (None, None, None, 1), id="healthy"),
    ],
)
def test_limit_watch_closes_fd_once(
    armed_limit_watch: cpu.LimitWatch,
    monkeypatch: pytest.MonkeyPatch,
    fail: bool,
    expected: tuple[object, object, object, int],
) -> None:
    """Close a cgroup watch with or without EIO. Its count gives None and a
    second close leaves the fd alone."""
    watch = armed_limit_watch
    fd = watch._fd
    assert fd is not None
    real_close = os.close
    closes = 0

    def close(n: int) -> None:
        nonlocal closes
        if n == fd:
            closes += 1
        real_close(n)
        if n == fd and fail and closes == 1:
            raise OSError(errno.EIO, "planted close failure")

    def outcome(call: Callable[[], int | None]) -> int | None | tuple[str, int | None]:
        try:
            return call()
        except OSError as err:
            return ("OSError", err.errno)

    monkeypatch.setattr(os, "close", close)
    got = (outcome(watch.close), outcome(watch.writes), outcome(watch.close), closes)
    assert got == expected


@pytest.mark.parametrize(
    "event",
    [
        pytest.param(None, id="read-eio"),
        pytest.param(struct.pack("iIII", -1, 0x4000, 0, 0), id="overflow"),
    ],
)
@pytest.mark.parametrize(
    "fail_close",
    [pytest.param(False, id="close-ok"), pytest.param(True, id="close-eio")],
)
def test_limit_watch_counts_are_unknown_after_a_lost_event(
    armed_limit_watch: cpu.LimitWatch,
    monkeypatch: pytest.MonkeyPatch,
    event: bytes | None,
    fail_close: bool,
) -> None:
    """A failed read of the watch, or an overflow event, closes the watch, so
    each count and a later close give None and raise nothing, also when that
    close fails. The fd is closed once."""
    watch = armed_limit_watch
    fd = watch._fd
    assert fd is not None
    real_read, real_close = os.read, os.close
    closes = 0

    def read(n: int, size: int) -> bytes:
        if n != fd:
            return real_read(n, size)
        if event is None:
            raise OSError(errno.EIO, "planted read failure")
        return event

    def close(n: int) -> None:
        nonlocal closes
        if n == fd:
            closes += 1
        real_close(n)
        if n == fd and fail_close:
            raise OSError(errno.EIO, "planted close failure")

    monkeypatch.setattr(os, "read", read)
    monkeypatch.setattr(os, "close", close)

    calls: tuple[Callable[[], int | None], ...] = (
        watch.writes,
        watch.share_writes,
        watch.member_writes,
        watch.close,
    )
    assert [call() for call in calls] == [None, None, None, None]
    assert closes == 1


_AGENTS = {
    "num_files": 10,
    "total_bytes": 10000,
    "iterations": 3,
    "search_files": 2,
    "edit_files": 2,
    "peer_reads": 0,
}
_TOOLS = {
    "duration_s": None,
    "iterations": 4,
    "think_scale": 0,
    "tree_profile": "small",
}


@pytest.mark.parametrize(
    ("scenario", "params", "world"),
    [
        ("agent.session", {**_AGENTS, "agents_per_rank": 2, "durability": "none"}, 1),
        pytest.param(
            "agent.tools",
            {**_TOOLS, "agents_per_rank": 2},
            1,
            marks=pytest.mark.integration,
        ),
        pytest.param(
            "agent.tools",
            {**_TOOLS, "agents_per_rank": 2, "harness": "home"},
            1,
            marks=pytest.mark.integration,
        ),
        ("coord.append", {"records_per_rank": 20, "procs_per_rank": 2}, 1),
        (
            "coord.lock",
            {"duration_s": None, "ops_per_rank": 20, "procs_per_rank": 2},
            1,
        ),
        pytest.param(
            "coord.visibility",
            {
                "duration_s": None,
                "pairing": "same_node",
                "rounds": 4,
                "pollers_per_rank": 2,
            },
            2,
            marks=pytest.mark.integration,
        ),
        pytest.param(
            "swarm.eventlog",
            {
                "consumers": 1,
                "duration_s": None,
                "placement": "same_node",
                "records_per_writer": 20,
                "segment_bytes": "64KiB",
                "timeout_s": 10,
                "writers_per_rank": 2,
            },
            2,
            marks=pytest.mark.integration,
        ),
        pytest.param(
            "swarm.sqlite",
            {
                "duration_s": None,
                "readers_per_rank": 1,
                "sessions_per_rank": 2,
                "share": "host",
                "txns_per_rank": 10,
            },
            1,
            marks=pytest.mark.integration,
        ),
    ],
)
def test_workers_fork_with_no_target_fd_open(
    tmp_path: Path,
    tree_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    world: int,
) -> None:
    """A forked worker closes every fd it inherits by `os.closerange`, which names
    no close that fails, so each scenario forks its workers while its rank holds
    no fd on the target, and no close in a worker can take a writeback error that
    the rank's own close of the file should report. The scan of close sites
    cannot show this: which fds are open at the fork depends on what setup built
    under the params, so each case runs the scenario and reads the rank's fds at
    the fork, on one thread rank, or with more ranks each rank in a process of its
    own, so it reads no other rank's fds, which makes those cases integration
    tests. `agent.tools` builds the test tree `small@1`. Its two agent.tools cases,
    without and with `harness: home`, and its swarm.sqlite case fork worker processes
    and took 1.5 s or more in each of two local 2-CPU runs, so they run with the
    integration tests."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    held = Notes(tmp_path / "held")
    start = workers.Workers.start

    def checked(self: workers.Workers, *args: Any, **kwargs: Any) -> None:
        links = []
        for fd in os.listdir("/proc/self/fd"):
            with contextlib.suppress(OSError):
                links.append(os.readlink(f"/proc/self/fd/{fd}"))
        held.add([link for link in links if link.startswith(str(tmp_path))])
        start(self, *args, **kwargs)

    monkeypatch.setattr(workers.Workers, "start", checked)
    ranks = run_process_ranks if world > 1 else run_thread_ranks
    codes, record = run_ranks(
        scenario, tmp_path, params, world, monkeypatch, ranks=ranks
    )
    assert codes == [0] * world, record["error"]
    assert held.read() and not any(held.read()), held.read()
