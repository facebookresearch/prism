# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The rules of `prism launch`: the rank count and the reason its first line
gives, the line that names a cgroup CPU quota, the visible GPUs, the rank
environment, the group exit code, the processes ranks leave behind, a stop
from outside that ends ranks waiting on a kernel lock, and the launcher's usage
errors. tests/unit/test_platform_limits.py reads the quota on
each cgroup layout."""

import contextlib
import fcntl
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from support.ranks import HANG_S
from support.signals import default_stops

from prism_bench import cli
from prism_bench.dist import launch as launch_module
from prism_bench.dist.context import RankContext
from prism_bench.dist.launch import (
    RankCount,
    group_exit,
    launch,
    rank_env,
    resolve_ranks,
    visible_gpus,
)
from prism_bench.errors import PrismError


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param(("8", 4, 184), RankCount(8, "count", 4, 184), id="count"),
        pytest.param(
            ("200", 4, 184), RankCount(200, "count", 4, 184), id="count-uncapped"
        ),
        pytest.param(("auto", 4, 184), RankCount(4, "gpu", 4, 184), id="auto-gpu"),
        pytest.param(("auto", 0, 184), RankCount(64, "cpu", 0, 184), id="auto-cpu-cap"),
        pytest.param(("auto", 0, 16), RankCount(16, "cpu", 0, 16), id="auto-cpu-small"),
        pytest.param(("cpu", 4, 184), RankCount(64, "cpu", 4, 184), id="cpu-cap"),
        pytest.param(("gpu", 2, 184), RankCount(2, "gpu", 2, 184), id="gpu"),
    ],
)
def test_resolve_ranks(args: tuple[str, int, int], expected: RankCount) -> None:
    assert resolve_ranks(*args) == expected


@pytest.mark.parametrize(
    ("count", "line"),
    [
        pytest.param(
            RankCount(1, "count", 0, 3), "as given (0 GPUs, 3 CPUs)", id="count"
        ),
        pytest.param(
            RankCount(1, "gpu", 2, 3), "one per visible GPU (2 GPUs, 3 CPUs)", id="gpu"
        ),
        pytest.param(
            RankCount(1, "cpu", 0, 1), "one per CPU (0 GPUs, 1 CPUs)", id="cpu"
        ),
        pytest.param(
            RankCount(1, "cpu", 0, 3),
            "one per CPU capped at 1 (0 GPUs, 3 CPUs)",
            id="cpu-capped",
        ),
    ],
)
@pytest.mark.integration
def test_first_line_gives_the_reason(
    count: RankCount,
    line: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The launcher's first line names the rank count and how it was chosen.
    It starts real rank processes, so it carries the `integration` marker."""
    monkeypatch.setattr(launch_module, "CPU_RANK_CAP", 1)
    assert launch(["true"], count, nodes=1, grace_s=1.0) == 0
    assert capsys.readouterr().err.splitlines()[0] == f"prism launch: 1 ranks, {line}"


@pytest.mark.integration
def test_quota_lowers_cpus(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cgroup quota below the affinity mask sets the usable CPUs, and the
    launcher names it on its second line. It starts real rank processes, so it carries the `integration` marker."""
    monkeypatch.setattr(launch_module, "cpu_quota", lambda: 1)
    assert launch_module.usable_cpus() == 1
    assert launch(["true"], RankCount(1, "cpu", 0, 1), nodes=1, grace_s=1.0) == 0
    lines = capsys.readouterr().err.splitlines()
    assert lines[1] == "prism launch: cgroup CPU quota allows 1 CPUs"


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "linux", reason="the subreaper is Linux only")
@pytest.mark.parametrize(
    ("trap", "code"),
    [pytest.param("", 0, id="term"), pytest.param('trap "" TERM;', 3, id="kill")],
)
def test_stops_what_ranks_leave(
    trap: str, code: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process a rank leaves behind is stopped and reaped before launch returns,
    with SIGKILL when it ignores SIGTERM, and the rank's exit code still wins. A
    child the caller started before launch is left alone. It starts real rank processes, so it carries the `integration` marker."""
    monkeypatch.setattr(launch_module, "KILL_AFTER_S", 0.3)
    pidfile = tmp_path / "left"
    script = f'({trap} exec sleep 600) & echo $! > "$0"; exit {code}'
    count = RankCount(1, "count", 0, 1)
    bystander = subprocess.Popen(["sleep", "30"])
    try:
        assert launch(["sh", "-c", script, str(pidfile)], count, 1, 1.0) == code
        with pytest.raises(ProcessLookupError):
            os.kill(int(pidfile.read_text()), 0)
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()
        with contextlib.suppress(ProcessLookupError, ValueError):
            os.kill(int(pidfile.read_text()), signal.SIGKILL)


def _waiters(inode: int) -> set[int]:
    """Return the pids that /proc/locks lists as blocked on a lock of the file
    `inode`, the lines whose type follows `->`, which name the waiter's pid and
    the file as `<major>:<minor>:<inode>` (proc(5)). Only the inode is compared,
    since the device there is the superblock's, which on btrfs is not the
    `st_dev` of a file in a subvolume."""
    pids = set()
    for line in Path("/proc/locks").read_text().splitlines():
        words = line.split()
        if words[1] == "->" and words[6].rsplit(":", 1)[1] == str(inode):
            pids.add(int(words[5]))
    return pids


def _marked(marker: str) -> set[int]:
    """Return the pids of live processes whose environment holds `marker`, which
    every process that a launch starts inherits, whatever its session."""
    found = set()
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit():
            with contextlib.suppress(OSError):
                if marker.encode() in (proc / "environ").read_bytes().split(b"\0"):
                    found.add(int(proc.name))
    return found


def _rank_pids(log: Path) -> set[int]:
    """Return the pid of each rank that a `rank=<r> pid=<pid>` line of the launch
    log `log` names."""
    return {
        int(line.split("pid=")[1])
        for line in log.read_text().splitlines()
        if line.startswith("rank=") and " pid=" in line
    }


def _until(check: Callable[[], bool], what: str) -> None:
    due = time.monotonic() + HANG_S
    while not check():
        if time.monotonic() > due:
            raise AssertionError(f"no {what} within {HANG_S:g} s")
        time.sleep(0.05)


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/locks")
@pytest.mark.parametrize("kind", ["fcntl", "flock"])
@pytest.mark.parametrize(
    ("stop", "group", "code"),
    [
        pytest.param(signal.SIGTERM, True, 128 + signal.SIGTERM, id="term"),
        pytest.param(signal.SIGKILL, True, -signal.SIGKILL, id="kill"),
        pytest.param(signal.SIGKILL, False, -signal.SIGKILL, id="kill-launcher"),
    ],
)
def test_an_external_stop_ends_ranks_waiting_on_a_kernel_lock(
    kind: str, stop: signal.Signals, group: bool, code: int, tmp_path: Path
) -> None:
    """Two `coord.lock` ranks under `prism launch` wait in the kernel for a lock
    that this test holds, a wait that PRISM puts no bound on. A stop from outside,
    sent as GNU timeout sends it to the process group that the launch runs in,
    SIGTERM or SIGKILL, or SIGKILL to the launcher alone, ends the launcher and
    both ranks, and leaves no process of the launch live, while the test still
    holds the lock. Under SIGTERM the launcher exits 143, and under SIGTERM or the
    launcher's death the ranks tear down and write no record. Integration, because
    it runs the launcher and its two ranks as real processes."""
    marker = f"EXTERNAL_STOP_MARK={secrets.token_hex(8)}"
    name, value = marker.split("=")
    target, records = tmp_path / "target", tmp_path / "records"
    target.mkdir()
    prism = [sys.executable, "-m", "prism_bench"]
    argv = [*prism, "launch", "--ranks", "2", "--", *prism, "run", "coord.lock"]
    argv += ["--target", str(target), "--out", str(records)]
    argv += ["--set", f"lock_kind={kind}", "--set", "duration_s=600"]
    log = tmp_path / "launch.log"
    held: list[int] = []
    with log.open("wb") as out:
        launcher = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            env={**os.environ, name: value},
            start_new_session=True,
            preexec_fn=default_stops,  # noqa: PLW1509, the hook takes no lock
        )
    try:
        _until(lambda: any(target.rglob("counter-0")), "counter file")
        counter = next(target.rglob("counter-0"))
        fd = os.open(counter, os.O_RDWR)
        held.append(fd)
        inode = os.fstat(fd).st_ino

        def take() -> None:
            if kind == "fcntl":
                fcntl.lockf(fd, fcntl.LOCK_EX)
            else:
                fcntl.flock(fd, fcntl.LOCK_EX)

        taker = threading.Thread(target=take, daemon=True)
        taker.start()
        taker.join(HANG_S)
        assert not taker.is_alive(), "the test never took the lock"
        # The launcher logs a rank's pid once that rank's start returns, which can
        # be after the rank made the counter file.
        _until(lambda: len(_rank_pids(log)) == 2, "pid line of each rank")
        ranks = _rank_pids(log)
        _until(lambda: _waiters(inode) == ranks, "rank waiting on the lock")
        assert _marked(marker) == ranks | {launcher.pid}
        (os.killpg if group else os.kill)(launcher.pid, stop)
        assert launcher.wait(HANG_S) == code
        _until(lambda: not _marked(marker), "end of every process of the launch")
        assert _waiters(inode) == set()
        assert list(records.glob("*.json")) == []
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(launcher.pid, signal.SIGKILL)
        launcher.wait()
        for fd in held:
            os.close(fd)


@pytest.mark.skipif(sys.platform != "linux", reason="PR_SET_PDEATHSIG is Linux only")
@pytest.mark.parametrize(
    ("depth", "status"),
    [pytest.param(1, 0, id="parent"), pytest.param(2, 9, id="orphan")],
)
def test_a_rank_started_after_its_launcher_died_kills_itself(
    depth: int, status: int
) -> None:
    """The death-signal hook, run in a child whose parent is the launcher, lets the
    child go on. Run one fork deeper, where the parent is no longer the process that
    built the hook, as for a rank whose launcher died between fork and prctl, the
    child SIGKILLs itself, since the death signal will never come."""
    hook = launch_module._parent_death(signal.SIGTERM)
    assert hook is not None
    pid = os.fork()
    if pid == 0:
        if depth == 2:
            inner = os.fork()
            if inner:
                _, code = os.waitpid(inner, 0)
                os._exit(os.WTERMSIG(code) if os.WIFSIGNALED(code) else 100)
        hook()
        os._exit(0)
    _, code = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(code) == status


USAGE_MSG = "--ranks takes a positive integer, auto, gpu, or cpu, got '{}'"


@pytest.mark.parametrize(
    ("args", "kind", "message"),
    [
        pytest.param(
            ("gpu", 0, 184),
            "missing_dependency",
            "--ranks gpu needs a visible GPU; CUDA_VISIBLE_DEVICES and "
            "/proc/driver/nvidia/gpus show none",
            id="gpu-none",
        ),
        pytest.param(("0", 4, 184), "usage", USAGE_MSG.format("0"), id="zero"),
        pytest.param(("-3", 4, 184), "usage", USAGE_MSG.format("-3"), id="negative"),
        pytest.param(("all", 4, 184), "usage", USAGE_MSG.format("all"), id="word"),
    ],
)
def test_resolve_ranks_errors(
    args: tuple[str, int, int], kind: str, message: str
) -> None:
    with pytest.raises(PrismError) as err:
        resolve_ranks(*args)
    assert (err.value.kind.value, err.value.message) == (kind, message)


@pytest.mark.parametrize(
    ("devices", "proc", "expected"),
    [
        pytest.param(None, "gpus", 4, id="proc-4"),
        pytest.param(None, "absent", 0, id="proc-missing"),
        pytest.param("0,1", "gpus", 2, id="list-2"),
        pytest.param("", "gpus", 0, id="empty"),
        pytest.param("-1", "gpus", 0, id="neg"),
        pytest.param("0,-1,2", "gpus", 1, id="neg-stops"),
        pytest.param("GPU-71fb2332,GPU-d9467dab", "gpus", 2, id="uuids"),
        pytest.param("0,,1", "gpus", 1, id="empty-stops"),
    ],
)
def test_visible_gpus(
    devices: str | None, proc: str, expected: int, tmp_path: Path
) -> None:
    for bus in range(4, 8):
        (tmp_path / "gpus" / f"0000:0{bus}:00.0").mkdir(parents=True)
    environ = {} if devices is None else {"CUDA_VISIBLE_DEVICES": devices}
    assert visible_gpus(environ, str(tmp_path / proc)) == expected


@pytest.mark.parametrize(
    ("codes", "expected"),
    [
        pytest.param([0, 0, 0, 0], 0, id="ok"),
        pytest.param([0, 3, 0, 0], 3, id="one-fails"),
        pytest.param([4, 70, 4, 4], 4, id="rank0-wins"),
        pytest.param([0, 1, 2, 3], 3, id="largest"),
        pytest.param([-15, 0], 143, id="sigterm"),
        pytest.param([0, -9], 137, id="sigkill"),
    ],
)
def test_group_exit(codes: list[int], expected: int) -> None:
    assert group_exit(codes) == expected


@pytest.mark.integration
def test_each_launch_gives_its_ranks_one_token_of_its_own(tmp_path: Path) -> None:
    """Every rank of one launch gets the same `PRISM_JOB_TOKEN`, and a second
    launch, which may draw the same port, gets another, so rank 0 of either
    refuses the other's ranks. It starts real rank processes, so it carries the `integration` marker."""
    script = 'echo "$PRISM_RANK $PRISM_JOB_TOKEN" >> "$0"'
    seen: list[tuple[list[str], set[str]]] = []
    for i in range(2):
        out = tmp_path / f"launch{i}"
        launch(["sh", "-c", script, str(out)], RankCount(2, "count", 0, 1), 1, 1.0)
        lines = sorted(out.read_text().splitlines())
        seen.append(
            ([line.split()[0] for line in lines], {line.split()[1] for line in lines})
        )
    [(ranks0, token0), (ranks1, token1)] = seen
    assert (ranks0, ranks1, len(token0), len(token1), token0 == token1) == (
        ["0", "1"],
        ["0", "1"],
        1,
        1,
        False,
    )


def test_rank_env() -> None:
    env = rank_env(
        {"PATH": "/bin", "SLURM_PROCID": "0", "SLURM_STEP_ID": "0"},
        rank=5,
        world=8,
        nodes=2,
        port=29611,
        token="5e1f",
    )
    assert env == {
        "PATH": "/bin",
        "SLURM_PROCID": "0",
        "SLURM_STEP_ID": "0",
        "PRISM_RANK": "5",
        "PRISM_WORLD_SIZE": "8",
        "PRISM_LOCAL_RANK": "1",
        "PRISM_LOCAL_WORLD_SIZE": "4",
        "PRISM_RDZV": "127.0.0.1:29611",
        "PRISM_JOB_TOKEN": "5e1f",
        "RANK": "5",
        "WORLD_SIZE": "8",
        "LOCAL_RANK": "1",
        "LOCAL_WORLD_SIZE": "4",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29611",
    }
    # Rank 5 of 4 per node is local rank 1 under both % and //; rank 6 is not.
    assert rank_env({}, 6, 8, 2, 29611, "5e1f")["LOCAL_RANK"] == "2"
    # SLURM_PROCID with SLURM_STEP_ID alone would select the Slurm source.
    assert RankContext.resolve(env) == RankContext(
        5, 8, 1, 4, 1, 2, "env", ("127.0.0.1", 29611), None, "5e1f"
    )


@pytest.mark.parametrize(
    ("argv", "code", "kind", "message"),
    [
        pytest.param(
            ["--ranks", "4"],
            2,
            "usage",
            "launch needs a command after --",
            id="no-command",
        ),
        pytest.param(
            ["--ranks", "6", "--nodes", "4", "--", "true"],
            2,
            "usage",
            "--ranks 6 is not a multiple of --nodes 4",
            id="nodes",
        ),
        pytest.param(
            ["--ranks", "2", "--grace-s", "nan", "--", "true"],
            2,
            "usage",
            "argument --grace-s: 'nan' is not a finite number of 0 or more",
            id="grace-nan",
        ),
        pytest.param(
            ["--ranks", "2", "--grace-s", "-1", "--", "true"],
            2,
            "usage",
            "argument --grace-s: '-1' is not a finite number of 0 or more",
            id="grace-negative",
        ),
        pytest.param(
            ["--ranks", "4", "--", "no-such-prism-cmd"],
            3,
            "missing_dependency",
            "command not found: no-such-prism-cmd",
            id="not-found",
        ),
    ],
)
def test_launch_cli_errors(
    argv: list[str],
    code: int,
    kind: str,
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["launch", "--json", *argv]) == code
    out, err = capsys.readouterr()
    assert (json.loads(out), err) == (
        {"error": {"kind": kind, "message": message, "rank": None, "details": []}},
        "",
    )
