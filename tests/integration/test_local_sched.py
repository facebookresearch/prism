# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The local scheduler fragment `local.sh` with real processes: one run per
attempt, one run at a time in submit order across campaigns, the wall limit,
cancel of exactly the named run, a run that holds the queue until its process
group is empty, a SIGKILLed run that leaves the queue, a SIGKILLed run whose
workflow child keeps the queue in its own process group, a SIGKILLed queued run
that keeps the order, a recorded group whose zombie leader has a live thread,
concurrent submits that each get their own handle, dead, zombie, and other-boot
spool entries, stale and other-boot group records, members exiting at startup
or at the end of a run, live undumpable members and members with a zombie thread
leader, retries in final cleanup, submit without a boot id, an unsafe spool,
and preflight."""

import contextlib
import ctypes
import fcntl
import os
import platform
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import pytest
import yaml
from support.ranks import HANG_S
from support.signals import default_stops

from prism_bench.plan.model import JobSpec
from prism_bench.remote.exec import read_script
from prism_bench.sites.profile import SiteProfile
from prism_bench.sites.render import render_job

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
FRAGMENT = read_script("workdir.sh") + read_script("local.sh")
# prctl(2)
PR_SET_CHILD_SUBREAPER = 36
SLEEP = "sleep 600"
# How long a test waits for the scheduler to act on its own. It is below the
# watchdog's 30 s KillWait and the jobs' 1 minute limit, so no wait that ends on
# its own is mistaken for one that a timer ended, and far above any act on a
# loaded host.
SOON_S = 25


@pytest.fixture
def spool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point `PRISM_LOCAL_SPOOL` at `tmp_path / "spool"`, and SIGKILL the process
    group of every supervisor still live at teardown in any `tmp_path / "spool*"`."""
    path = tmp_path / "spool"
    monkeypatch.setenv("PRISM_LOCAL_SPOOL", str(path))
    yield path
    for entry in tmp_path.glob("spool*/*/[0-9]*-*"):
        pid, start = entry.name.split("-", 2)[:2]
        if start_time(int(pid)) == start:
            os.killpg(int(pid), signal.SIGKILL)


def call(
    fn: str, *args: str, empty_boot_id: bool = False
) -> subprocess.CompletedProcess[str]:
    """Call `prism_<fn>` of the fragment with `args`, as a step script does."""
    return run_fragment(f'prism_{fn} "$@"', *args, empty_boot_id=empty_boot_id)


def run_fragment(
    body: str, *args: str, empty_boot_id: bool = False
) -> subprocess.CompletedProcess[str]:
    script = f"{FRAGMENT}\n{body}"
    prefix = []
    if empty_boot_id:
        prefix = ["unshare", "-rm"]
        script = (
            "mount --bind /dev/null /proc/sys/kernel/random/boot_id || exit\n" + script
        )
    return subprocess.run(
        [*prefix, "sh", "-c", script, "sh", *args],
        capture_output=True,
        text=True,
        timeout=HANG_S,
        check=False,
        preexec_fn=default_stops,
    )


def make_job(root: Path, job_id: str, command: str, minutes: int | None = 1) -> Path:
    """Render a local `launch.sh` running `command` under `root`, with
    `max_job_minutes` set to `minutes` or no limits, claim attempt 1 as
    `submit.sh` does, and return the job dir."""
    doc = yaml.safe_load((ROOT / "sites" / "local.yaml").read_text())
    doc["launch"]["command"] = command
    doc["limits"] = None
    if minutes is not None:
        doc["limits"] = {
            "max_nodes": 1,
            "max_job_minutes": minutes,
            "max_node_hours": 1,
        }
    job = JobSpec(
        job_id=job_id, scenario="s", params={}, target="/t", ranks=1, repeat_index=0
    )
    job_dir = root / "jobs" / job_id
    (job_dir / "attempts" / "1").mkdir(parents=True)
    script = render_job(SiteProfile.model_validate(doc), job, root)
    (job_dir / "launch.sh").write_text(script)
    return job_dir


def submit(job_dir: Path, campaign: str) -> str:
    """Submit attempt 1 of `job_dir` and return its handle."""
    proc = call("submit", str(job_dir), "1", campaign, job_dir.name)
    assert proc.returncode == 0, proc.stderr
    assert re.fullmatch(rf"[0-9]+-[0-9]+-{re.escape(boot_id())}\n", proc.stdout)
    return proc.stdout.strip()


def queue(campaign: str) -> dict[str, str]:
    """Return `{job_id: state}` from `prism_queue`."""
    proc = call("queue", campaign, "")
    assert proc.returncode == 0, proc.stderr
    return {
        job.removeprefix("prism:"): state
        for _, state, job in (line.split() for line in proc.stdout.splitlines())
    }


def wait_for(check: Callable[[], bool], timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while not check():
        assert time.monotonic() < deadline, f"not true within {timeout_s} s"
        time.sleep(0.05)


def marker(job_dir: Path, name: str) -> str | None:
    path = job_dir / "attempts" / "1" / name
    return path.read_text() if path.exists() else None


def start_time(pid: int) -> str | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return stat.rsplit(") ", 1)[1].split()[19]


def group_alive(pgid: int) -> bool:
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            stat = (entry / "stat").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue  # the process exited after the glob
        if int(stat.rsplit(") ", 1)[1].split()[2]) == pgid:
            return True
    return False


def test_local_submit_once(spool: Path, tmp_path: Path) -> None:
    """One submit runs the job once, and leaves the spool private even when it
    already existed with another mode."""
    spool.mkdir()
    spool.chmod(0o755)
    job = make_job(
        tmp_path, "j1", """sh -c 'echo "$PRISM_ATTEMPT $PRISM_HANDLE" > out'"""
    )
    handle = submit(job, "c1")
    wait_for(lambda: marker(job, "exit_code") == "0\n", SOON_S)
    assert marker(job, "started") == f"{handle}\n"
    assert (job / "out").read_text() == f"1 {handle}\n"
    wait_for(lambda: call("queue", "c1", "").stdout == "", SOON_S)
    assert (spool.stat().st_mode & 0o777) == 0o700


def unshare_works() -> bool:
    """Whether `unshare -rm`, which `empty_boot_id` runs under, works here."""
    if shutil.which("unshare") is None:
        return False
    probe = subprocess.run(
        ["unshare", "-rm", "true"],
        capture_output=True,
        text=True,
        timeout=HANG_S,
        check=False,
    )
    return probe.returncode == 0


def test_local_submit_without_boot_id(spool: Path, tmp_path: Path) -> None:
    """A submit on a host that cannot read the boot id still runs the job."""
    if not unshare_works():
        pytest.skip("unshare -rm true fails here")
    job = make_job(tmp_path, "j1", 'echo "$PRISM_CHILD_GROUPS"')
    proc = call("submit", str(job), "1", "c", "j1", empty_boot_id=True)
    assert (proc.returncode, proc.stderr) == (0, "")
    handle = re.fullmatch(r"([0-9]+)-([0-9]+)-\n", proc.stdout)
    assert handle is not None
    wait_for(lambda: marker(job, "exit_code") is not None, SOON_S)
    assert (marker(job, "exit_code"), marker(job, "log")) == (
        "0\n",
        f"{spool}/c/.groups..{handle[1]}.{handle[2]}\n",
    )


def test_local_fifo_across_campaigns(spool: Path, tmp_path: Path) -> None:
    """Jobs of two campaigns run one at a time in submit order. Each job runs until
    the test touches its `go-<job>` file, so the test reads the queue while a1
    holds it, and again while b1 does."""
    start, end = tmp_path / "start", tmp_path / "end"

    def held(job_id: str) -> str:
        go = tmp_path / f"go-{job_id}"
        return (
            f"sh -c 'date +%s.%N >> {start}; "
            f"until [ -e {go} ]; do sleep 0.05; done; date +%s.%N >> {end}'"
        )

    a1, b1, a2 = (make_job(tmp_path, j, held(j)) for j in ("a1", "b1", "a2"))
    submit(a1, "a")
    submit(b1, "b")
    submit(a2, "a")
    wait_for(lambda: queue("a").get("a1") == "RUNNING", SOON_S)
    assert queue("a") == {"a1": "RUNNING", "a2": "PENDING"}
    assert queue("b") == {"b1": "PENDING"}
    (tmp_path / "go-a1").touch()
    wait_for(lambda: queue("b") == {"b1": "RUNNING"}, SOON_S)
    assert queue("a") == {"a2": "PENDING"}
    (tmp_path / "go-b1").touch()
    (tmp_path / "go-a2").touch()
    wait_for(
        lambda: [marker(j, "exit_code") for j in (a1, b1, a2)] == ["0\n"] * 3, SOON_S
    )
    started = [(j / "attempts" / "1" / "started").stat().st_mtime for j in (a1, b1, a2)]
    assert started == sorted(started)
    starts = [float(t) for t in start.read_text().split()]
    ends = [float(t) for t in end.read_text().split()]
    assert all(s >= e for s, e in zip(starts[1:], ends, strict=False))


def ended(job_dir: Path, pgid: int) -> bool:
    return marker(job_dir, "exit_code") is not None or not group_alive(pgid)


def test_local_time_limit(
    spool: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The watchdog sends SIGTERM to the group at the limit, which leaves exit
    code 143, and SIGKILL 30 s later to a run that ignores it, which leaves no
    exit_code, as Slurm's KillWait does. Nothing of the run outlives either.
    The two runs use two spools so that their waits overlap."""
    cases = {
        "term": (SLEEP, "143\n"),
        "kill": (f"sh -c 'trap \"\" TERM; {SLEEP}'", None),
    }
    runs = {}
    for name, (command, _) in cases.items():
        monkeypatch.setenv("PRISM_LOCAL_SPOOL", str(tmp_path / f"spool-{name}"))
        job = make_job(tmp_path, name, command, minutes=1)
        runs[name] = (job, int(submit(job, "c1").split("-")[0]))
    for name, (job, pgid) in runs.items():  # term ends 30 s before kill
        wait_for(partial(ended, job, pgid), 60 + 30 + SOON_S)
        time.sleep(5)
        assert marker(job, "exit_code") == cases[name][1], name
        assert not group_alive(pgid)


def test_local_cancel_at_start(spool: Path, tmp_path: Path) -> None:
    """A cancel that lands while the supervisor starts the job, the moment its
    entry turns RUNNING, still stops the job, which would otherwise run 600 s."""
    for i in range(5):
        ahead = make_job(tmp_path, f"a{i}", "sleep 0.3")
        job = make_job(tmp_path, f"b{i}", SLEEP)
        submit(ahead, "c")
        handle = submit(job, "c")
        entry = spool / "c" / handle
        deadline = time.monotonic() + SOON_S
        # A busy loop, because the window after the entry turns RUNNING is a
        # few ms, shorter than the poll interval of wait_for.
        while "RUNNING" not in entry.read_text():
            assert time.monotonic() < deadline
        pgid = int(handle.split("-")[0])
        os.killpg(pgid, signal.SIGTERM)
        wait_for(partial(ended, job, pgid), SOON_S)
        assert marker(job, "exit_code") != "0\n", f"run {i} ignored the cancel"


@pytest.mark.parametrize("case", ["running", "pending"])
def test_local_cancel(spool: Path, tmp_path: Path, case: str) -> None:
    """Cancel stops exactly the named run. A queued run that is cancelled leaves
    the queue at once but holds the runs behind it until the run ahead ends."""
    running = make_job(tmp_path, "r", SLEEP)
    queued = make_job(tmp_path, "p", SLEEP)
    r = submit(running, "c")
    p = submit(queued, "c")
    wait_for(lambda: queue("c") == {"r": "RUNNING", "p": "PENDING"}, SOON_S)
    if case == "running":
        assert call("cancel", "", r).returncode == 0
        wait_for(lambda: marker(running, "exit_code") == "143\n", SOON_S)
        wait_for(lambda: queue("c") == {"p": "RUNNING"}, SOON_S)
        return
    last = make_job(tmp_path, "q", SLEEP)
    submit(last, "c")
    assert call("cancel", "", p).returncode == 0
    wait_for(lambda: "p" not in queue("c"), SOON_S)
    time.sleep(10)
    assert queue("c") == {"r": "RUNNING", "q": "PENDING"}
    assert call("cancel", "", r).returncode == 0
    wait_for(lambda: start_time(int(p.split("-")[0])) is None, SOON_S)
    assert marker(queued, "started") is None
    wait_for(lambda: queue("c") == {"q": "RUNNING"}, SOON_S)


def test_local_holds_queue_until_group_exits(spool: Path, tmp_path: Path) -> None:
    """A cancelled run whose job leaves a TERM-ignoring process in the group holds
    the queue until the watchdog's SIGKILL, 30 s after the cancel, ends that
    process, and only then does the run behind it start."""
    pidfile = tmp_path / "straggler"
    command = (
        f"sh -c '(trap \"\" TERM; exec sleep 600) & echo $! > {pidfile}; sleep 600'"
    )
    first = make_job(tmp_path, "first", command)
    behind = make_job(tmp_path, "behind", "true")
    handle = submit(first, "c")
    submit(behind, "c")
    wait_for(lambda: pidfile.exists() and pidfile.read_text().strip() != "", SOON_S)
    straggler = int(pidfile.read_text())
    cancelled = time.monotonic()
    assert call("cancel", "", handle).returncode == 0
    wait_for(lambda: marker(first, "exit_code") == "143\n", SOON_S)
    time.sleep(5)
    assert (marker(behind, "started"), start_time(straggler) is not None) == (
        None,
        True,
    )
    wait_for(lambda: marker(behind, "started") is not None, 30 + SOON_S)
    assert (start_time(straggler), time.monotonic() - cancelled >= 30) == (None, True)


def napping_import_job(root: Path) -> tuple[Path, Path]:
    """Render a job whose one rank, under `prism launch`, runs
    `workflow.python_import` of a module that writes the import child's pid and
    sleeps 600 s, and return the job dir and the file that receives the pid."""
    lib, pidfile = root / "lib", root / "child.pid"
    lib.mkdir()
    (lib / "prism_nap.py").write_text(
        f"import os, time\nopen({str(pidfile)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(600)\n"
    )
    (root / "target").mkdir()
    prism = f"{sys.executable} -m prism_bench"
    command = (
        f"{prism} launch --ranks 1 -- {prism} run workflow.python_import "
        f"--target={root / 'target'} --out={root / 'out'} --set=module=prism_nap "
        f"--set=search_path={lib} --set=events=1"
    )
    return make_job(root, "first", command), pidfile


def alive(pid: int) -> bool:
    """Whether process `pid` runs and is not a zombie (Z) or dying (X)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(") ", 1)[1][0] not in "ZX"


def group_pids(pgid: int) -> list[int]:
    pids = []
    for entry in Path("/proc").glob("[0-9]*"):
        with contextlib.suppress(FileNotFoundError, ProcessLookupError):
            if int((entry / "stat").read_text().rsplit(") ", 1)[1].split()[2]) == pgid:
                pids.append(int(entry.name))
    return pids


@pytest.mark.parametrize(
    ("helper", "gone"),
    [
        pytest.param(start_time, None, id="start_time"),
        pytest.param(alive, False, id="alive"),
    ],
)
def test_reap_mid_read_counts_as_gone(
    monkeypatch: pytest.MonkeyPatch, helper: Callable[[int], object], gone: object
) -> None:
    """`start_time` and `alive` count a process as gone once its parent reaps it,
    also when the reap lands between the open of /proc/<pid>/stat and the read. That
    read fails with ProcessLookupError, from the ESRCH that proc_single_show in
    fs/proc/base.c returns once the task is gone. The process that adopts a
    supervisor, a straggler, or a workflow child can reap it at any moment."""
    proc = subprocess.Popen(["sleep", "600"])
    try:
        running = helper(proc.pid)
        proc.kill()
        os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)

        def reap_mid_read(path: Path) -> str:
            with open(path) as f:
                proc.wait()
                return f.read()

        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_text", reap_mid_read)
            mid_read = helper(proc.pid)
        reaped = helper(proc.pid)
    finally:
        proc.kill()
        proc.wait()
    assert (running != gone, mid_read, reaped) == (True, gone, gone)


@pytest.mark.parametrize("victims", ["group", "prism"])
def test_local_sigkill_waits_for_workflow_child(
    spool: Path, tmp_path: Path, victims: str
) -> None:
    """An import child leads its own process group, so SIGKILL to the run's group
    does not reach it, yet the run behind starts only once it is gone. With
    `group` the supervisor dies too, and the run behind ends the child before it
    starts. With `prism` only the launcher and the rank die, and the supervisor
    holds the queue while the child lives."""
    first, pidfile = napping_import_job(tmp_path)
    behind = make_job(tmp_path, "behind", "true")
    pgid = int(submit(first, "c").split("-")[0])
    submit(behind, "c")
    wait_for(lambda: pidfile.exists() and pidfile.read_text() != "", HANG_S)
    child = int(pidfile.read_text())
    try:
        if victims == "group":
            os.killpg(pgid, signal.SIGKILL)
        else:
            prism = [
                p
                for p in group_pids(pgid)
                if b"prism_bench" in Path(f"/proc/{p}/cmdline").read_bytes()
            ]
            # Stopped first, so the launcher, a subreaper, cannot adopt and end
            # the child between the two kills.
            for sig in (signal.SIGSTOP, signal.SIGKILL):
                for p in prism:
                    os.kill(p, sig)
            wait_for(lambda: marker(first, "exit_code") == "137\n", SOON_S)
            time.sleep(3)
            assert (marker(behind, "started"), alive(child)) == (None, True)
            os.kill(child, signal.SIGKILL)
        wait_for(lambda: marker(behind, "started") is not None, SOON_S)
        assert not alive(child)
        wait_for(lambda: list(spool.glob("c/.groups.*")) == [], SOON_S)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)


def test_local_sigkill_is_lost(spool: Path, tmp_path: Path) -> None:
    """A run killed by SIGKILL writes no exit_code and leaves the queue, which
    `reconcile` turns into `lost`."""
    job = make_job(tmp_path, "j1", SLEEP)
    handle = submit(job, "c1")
    wait_for(lambda: marker(job, "started") is not None, SOON_S)
    pid = int(handle.split("-")[0])
    os.killpg(pid, signal.SIGKILL)
    wait_for(lambda: not group_alive(pid), SOON_S)
    assert marker(job, "exit_code") is None
    assert queue("c1") == {}


def test_local_sigkill_keeps_order(spool: Path, tmp_path: Path) -> None:
    """SIGKILL to a queued run's group removes only that run, and the runs behind
    it still wait for the running one. SIGKILL to the running supervisor alone
    leaves its job holding the queue until the job ends. The runs behind then
    start in submit order across campaigns."""
    running, killed = make_job(tmp_path, "r", SLEEP), make_job(tmp_path, "k", SLEEP)
    behind = [make_job(tmp_path, f"b{i}", "true") for i in range(5)]
    r = submit(running, "c")
    k = submit(killed, "c")
    for i, job in enumerate(behind):
        submit(job, f"c{i % 2}")
    wait_for(lambda: queue("c") == {"r": "RUNNING", "k": "PENDING"}, SOON_S)
    os.killpg(int(k.split("-")[0]), signal.SIGKILL)
    wait_for(lambda: "k" not in queue("c"), SOON_S)
    os.kill(int(r.split("-")[0]), signal.SIGKILL)
    time.sleep(2)
    assert [marker(job, "started") for job in behind] == [None] * 5
    os.killpg(int(r.split("-")[0]), signal.SIGTERM)
    wait_for(lambda: all(marker(job, "exit_code") == "0\n" for job in behind), SOON_S)
    started = [
        (job / "attempts" / "1" / "started").stat().st_mtime_ns for job in behind
    ]
    assert started == sorted(started)


def test_local_submit_rejects_foreign_handle(
    spool: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A handle written by a supervisor other than the one this submit started is
    not returned: a setsid that forks starts the supervisor under another pid."""
    real = shutil.which("setsid")
    fake = tmp_path / "bin" / "setsid"
    fake.parent.mkdir()
    fake.write_text(f'#!/bin/sh\n{real} "$@" &\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:{os.environ['PATH']}")
    job = make_job(tmp_path, "j1", SLEEP)
    proc = call("submit", str(job), "1", "c1", "j1")
    assert (proc.returncode != 0, proc.stdout) == (True, "")
    wait_for(lambda: queue("c1") == {"j1": "RUNNING"}, SOON_S)


def test_local_unreaped_straggler(spool: Path, tmp_path: Path) -> None:
    """A process the job left that exits as a zombie nobody reaps no longer holds
    the queue. Here the test process is the subreaper that adopts it and never
    reaps it, as a container init that does not reap would."""
    libc = ctypes.CDLL(None, use_errno=True)
    assert libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0
    try:
        first = make_job(tmp_path, "first", "sh -c '(sleep 1) & exit 0'")
        behind = make_job(tmp_path, "behind", "true")
        submit(first, "c")
        submit(behind, "c")
        wait_for(lambda: marker(behind, "exit_code") == "0\n", SOON_S)
    finally:
        libc.prctl(PR_SET_CHILD_SUBREAPER, 0, 0, 0, 0)
        with contextlib.suppress(ChildProcessError):
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass


def test_local_zombie_leader_with_live_thread(spool: Path, tmp_path: Path) -> None:
    """A recorded process group holds the queue while a thread of its leader's
    process runs, though the leader is in state Z, as when a SIGKILL leaves a
    thread stuck in the kernel. The leader acts as a workflow child. It
    leads its own group, records the group in `PRISM_CHILD_GROUPS` before the job
    ends, and lacks the run lock's fd 8, which Popen's close_fds closes. Its main
    thread then calls pthread_exit(3) while a second thread sleeps, so the run
    behind starts only once the test kills it."""
    pidfile, script = tmp_path / "pid", tmp_path / "leader.py"
    script.write_text(
        "import ctypes, os, threading, time\n"
        "os.setsid()\n"
        "start = open('/proc/self/stat').read().rsplit(') ', 1)[1].split()[19]\n"
        "groups = os.environ['PRISM_CHILD_GROUPS']\n"
        "open(f'{groups}/{os.getpid()}-{start}', 'w').close()\n"
        "threading.Thread(target=time.sleep, args=(600,)).start()\n"
        f"open({str(pidfile)!r}, 'w').write(str(os.getpid()))\n"
        "ctypes.CDLL(None).pthread_exit(None)\n"
    )
    command = (
        f"{sys.executable} {script} 8>&- </dev/null >/dev/null 2>&1 & "
        f"until [ -s {pidfile} ]; do sleep 0.05; done"
    )
    first = make_job(tmp_path, "first", command)
    behind = make_job(tmp_path, "behind", "true")
    submit(first, "c")
    submit(behind, "c")
    wait_for(lambda: pidfile.exists() and pidfile.read_text() != "", SOON_S)
    leader = int(pidfile.read_text())
    try:
        wait_for(lambda: marker(first, "exit_code") == "0\n", SOON_S)
        time.sleep(2)
        stat = Path(f"/proc/{leader}/stat").read_text().rsplit(") ", 1)[1].split()
        assert ((stat[0], stat[17]), marker(behind, "started")) == (("Z", "2"), None)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(leader, signal.SIGKILL)
    wait_for(lambda: marker(behind, "exit_code") == "0\n", SOON_S)


def test_local_order_lives_in_entries(spool: Path, tmp_path: Path) -> None:
    """The queue order comes from the entries, not from which waiter wins the run
    lock: while the first queued supervisor is stopped, the one behind it does not
    start, and both run in submit order once it continues."""
    running = make_job(tmp_path, "r", SLEEP)
    first, second = (make_job(tmp_path, j, "true") for j in ("p1", "p2"))
    r = submit(running, "c")
    p1 = int(submit(first, "c").split("-")[0])
    submit(second, "c")
    wait_for(
        lambda: queue("c") == {"r": "RUNNING", "p1": "PENDING", "p2": "PENDING"}, SOON_S
    )
    os.killpg(p1, signal.SIGSTOP)
    try:
        assert call("cancel", "", r).returncode == 0
        wait_for(lambda: marker(running, "exit_code") is not None, SOON_S)
        time.sleep(1)
        assert (marker(first, "started"), marker(second, "started")) == (None, None)
    finally:
        os.killpg(p1, signal.SIGCONT)
    wait_for(lambda: marker(second, "exit_code") == "0\n", SOON_S)
    started = [
        (j / "attempts" / "1" / "started").stat().st_mtime_ns for j in (first, second)
    ]
    assert started == sorted(started)


@pytest.mark.parametrize("unread", [False, True], ids=["healthy", "unread"])
def test_local_waits_behind_an_unreadable_older_entry(
    spool: Path, tmp_path: Path, unread: bool
) -> None:
    """A later job stays queued when its supervisor cannot read an older entry.

    The older entry names the live test process and loses read permission in
    the fault case. The supervisor must keep submit order and start the later
    job only after the older entry is removed.
    """
    if unread and os.geteuid() == 0:
        pytest.skip("root reads a file of mode 000")
    boot = boot_id()
    older = spool / "older" / f"1-1-{boot}"
    older.parent.mkdir(parents=True)
    older.write_text(
        f"{os.getpid()} {start_time(os.getpid())} 1 PENDING older {boot}\n"
    )
    (spool / ".ticket").write_text("1\n")
    job = make_job(tmp_path, "later", SLEEP)
    if unread:
        older.chmod(0)
    try:
        handle = submit(job, "c")
        time.sleep(0.5)
        assert (queue("c"), marker(job, "started")) == ({"later": "PENDING"}, None)
        assert (spool / ".ticket").read_text() == "2\n"
    finally:
        older.chmod(0o600)
    older.unlink()
    wait_for(lambda: marker(job, "started") == f"{handle}\n", SOON_S)


@pytest.mark.skipif(sys.platform != "linux", reason="the local scheduler needs Linux")
def test_local_does_not_start_without_time_line(spool: Path, tmp_path: Path) -> None:
    """A job cannot start without a wall limit, even when it passed preflight.

    An older live entry holds the supervisor in the queue while the test
    removes the time line from launch.sh. The attempt log explains the refusal.
    """
    boot = boot_id()
    older = spool / "older" / f"1-1-{boot}"
    older.parent.mkdir(parents=True)
    older.write_text(
        f"{os.getpid()} {start_time(os.getpid())} 1 PENDING older {boot}\n"
    )
    (spool / ".ticket").write_text("1\n")
    job = make_job(tmp_path, "later", "true")
    assert call("preflight", str(job)).returncode == 0
    submit(job, "c")
    assert queue("c") == {"later": "PENDING"}
    launch = job / "launch.sh"
    script, removed = re.subn(
        r"^#PRISM_LOCAL --time=[0-9]+\n", "", launch.read_text(), flags=re.MULTILINE
    )
    assert removed == 1
    launch.write_text(script)
    older.unlink()
    wait_for(lambda: queue("c") == {}, SOON_S)
    assert (
        marker(job, "log")
        == "prism: launch.sh has no time line; the job did not start\n"
    )
    assert marker(job, "started") is None


@pytest.mark.parametrize(
    ("mode", "text", "next_ticket"),
    [
        pytest.param(0o600, "41\n", "42\n", id="healthy"),
        pytest.param(0o600, "", "1\n", id="empty"),
        pytest.param(0o600, "41", "42\n", id="no-newline"),
        pytest.param(0o200, "41\n", None, id="unread"),
    ],
)
def test_local_submit_refuses_an_unreadable_ticket(
    spool: Path, tmp_path: Path, mode: int, text: str, next_ticket: str | None
) -> None:
    """The supervisor can read an empty ticket or a number without a newline.

    A write-only ticket must not reset submit order or let the job start. The
    supervisor leaves it unchanged and writes neither an entry nor a handle.
    Submit waits the full 10 s for a handle before refusing the job.
    For a successful submit, a hard link checks that the ticket was replaced
    whole without having to time a kill during the write.
    """
    if mode == 0o200 and os.geteuid() == 0:
        pytest.skip("root reads a write-only file")
    spool.mkdir()
    ticket = spool / ".ticket"
    ticket.write_text(text)
    previous = tmp_path / "previous-ticket"
    previous.hardlink_to(ticket)
    job = make_job(tmp_path, "j1", SLEEP)
    ticket.chmod(mode)
    try:
        proc = call("submit", str(job), "1", "c", "j1")
    finally:
        ticket.chmod(0o600)
    if next_ticket is None:
        assert (proc.returncode, proc.stdout, proc.stderr) == (
            1,
            "",
            "the supervisor wrote no handle within 10 s\n",
        )
        assert ticket.read_text() == text
        assert queue("c") == {}
        assert marker(job, "started") is None
    else:
        assert (proc.returncode, proc.stderr) == (0, "")
        assert re.fullmatch(rf"[0-9]+-[0-9]+-{re.escape(boot_id())}\n", proc.stdout)
        assert ticket.read_text() == next_ticket
        assert previous.read_text() == text
        wait_for(lambda: queue("c") == {"j1": "RUNNING"}, SOON_S)


def submit_together(barrier: threading.Barrier, job_dir: Path, campaign: str) -> str:
    barrier.wait()
    return submit(job_dir, campaign)


def test_local_concurrent_submits_own_handles(spool: Path, tmp_path: Path) -> None:
    """Two campaigns that submit the same job id and attempt at the same moment
    each get the handle of the supervisor that runs their own job."""
    for i in range(4):
        jobs = {f"{c}{i}": make_job(tmp_path / f"{c}{i}", "same", SLEEP) for c in "ab"}
        together = partial(submit_together, threading.Barrier(2))
        with ThreadPoolExecutor(2) as pool:
            handles = list(pool.map(together, jobs.values(), jobs))
        owned = [[e.name for e in (spool / c).glob("[0-9]*-*")] for c in jobs]
        assert owned == [[h] for h in handles]


def test_local_queue_unlistable_spool(spool: Path) -> None:
    """A campaign dir in the spool that this user cannot list fails the queue
    read, as a scheduler outage does, so a status step ends instead of reading
    an empty queue that starts the lost clock."""
    if os.geteuid() == 0:
        pytest.skip("root reads and enters every path")
    (spool / "c").mkdir(parents=True)
    (spool / "c").chmod(0o300)
    proc = call("queue", "c", "")
    (spool / "c").chmod(0o700)
    assert (proc.returncode, proc.stdout, proc.stderr) == (
        1,
        "",
        f"prism_queue: cannot read {spool}/c\n",
    )


@pytest.mark.parametrize("fault", ["entry", "entry-dir", "campaign", "spool"])
def test_local_queue_refuses_an_unreadable_path(spool: Path, fault: str) -> None:
    """A failed queue read names the path so the queue cannot appear empty.

    The spool case replaces the directory with a file after the fragment has
    checked it, so prism_queue sees the fault. The other cases replace a
    campaign directory with a file, or replace an entry with a directory or
    make it unreadable.
    """
    if fault == "entry" and os.geteuid() == 0:
        pytest.skip("root reads a file of mode 000")
    assert queue("c") == {}
    campaign = spool / "c"
    if fault == "spool":
        spool.mkdir()
        path = spool
        proc = run_fragment(
            'rmdir "$prism_local_spool"\n: >"$prism_local_spool"\nprism_queue "$@"',
            "c",
            "",
        )
    elif fault == "campaign":
        spool.mkdir()
        path = campaign
        path.touch()
        proc = call("queue", "c", "")
    else:
        campaign.mkdir(parents=True)
        boot = boot_id()
        path = campaign / f"1-1-{boot}"
        pid = os.getpid()
        path.write_text(f"{pid} {start_time(pid)} 1 RUNNING j1 {boot}\n")
        assert queue("c") == {"j1": "RUNNING"}
        if fault == "entry-dir":
            path.unlink()
            path.mkdir()
        else:
            path.chmod(0)
        try:
            proc = call("queue", "c", "")
        finally:
            if fault == "entry":
                path.chmod(0o600)
    assert (proc.returncode, proc.stdout, proc.stderr) == (
        1,
        "",
        f"prism_queue: cannot read {path}\n",
    )


def test_local_queue_ignores_an_entry_removed_after_listing(spool: Path) -> None:
    """An entry removed after listing counts as no run and the rest stay visible.

    The liveness stub deletes the second entry while the step checks the first,
    after the shell has expanded the list of entry paths.
    """
    campaign = spool / "c"
    campaign.mkdir(parents=True)
    boot = boot_id()
    first = f"1-1-{boot}"
    gone = campaign / f"2-2-{boot}"
    (campaign / first).write_text(f"1 1 1 RUNNING first {boot}\n")
    gone.write_text(f"2 2 2 RUNNING gone {boot}\n")
    proc = run_fragment(
        'gone=$1\nshift\nprism_local_live() { rm -f "$gone"; }\nprism_queue "$@"',
        str(gone),
        "c",
        "",
    )
    assert (proc.returncode, proc.stdout, proc.stderr) == (
        0,
        f"{first} RUNNING prism:first\n",
        "",
    )
    assert not gone.exists()


def test_local_dead_entry(spool: Path, tmp_path: Path) -> None:
    """An entry whose pid lives with another start time is dead: the queue omits
    it, and a run behind it starts at once."""
    boot = boot_id()
    dead = f"{os.getpid()}-1-{boot}"
    (spool / "c1").mkdir(parents=True)
    (spool / "c1" / dead).write_text(f"{os.getpid()} 1 1 RUNNING x {boot}\n")
    (spool / ".ticket").write_text("1\n")
    assert call("queue", "c1", "").stdout == ""
    job = make_job(tmp_path, "j1", "true")
    submit(job, "c1")
    wait_for(lambda: marker(job, "started") is not None, SOON_S)


def test_local_stale_group_record(spool: Path, tmp_path: Path) -> None:
    """A group record whose leader pid names a process with another start time is
    stale: the next run starts at once and leaves that process alone."""
    other = subprocess.Popen(["sleep", "600"], start_new_session=True)
    try:
        groups = spool / "c0" / ".groups.1.1"
        groups.mkdir(parents=True)
        (groups / f"{other.pid}-1").touch()
        job = make_job(tmp_path, "j1", "true")
        submit(job, "c1")
        wait_for(lambda: marker(job, "exit_code") == "0\n", SOON_S)
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


@pytest.fixture
def subreaper() -> Iterator[None]:
    libc = ctypes.CDLL(None, use_errno=True)
    assert libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0
    try:
        yield
    finally:
        libc.prctl(PR_SET_CHILD_SUBREAPER, 0, 0, 0, 0)
        with contextlib.suppress(ChildProcessError):
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass


def kill_member(pid: int) -> None:
    with contextlib.suppress(ChildProcessError):
        if os.waitpid(pid, os.WNOHANG) == (0, 0):
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)


@pytest.mark.usefixtures("subreaper")
@pytest.mark.parametrize("case", ["stale", "mixed"])
def test_local_orphan_group_checks_members(
    spool: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """The next job starts after a proved member dies and leaves an unproved
    member in the same group running. A line inside another variable is no proof."""
    spool = spool.with_name("spool with spaces")
    monkeypatch.setenv("PRISM_LOCAL_SPOOL", str(spool))
    groups = spool / "c0" / f".groups.{boot_id()}.1.1"
    groups.mkdir(parents=True)
    leader_code = (
        "import os, subprocess, sys\n"
        "for env in sys.argv[2:]:\n"
        "    child_env = {env: os.environ[env]} if env else {}\n"
        "    p = subprocess.Popen(['/bin/sleep', '600'], env=child_env, "
        "stdout=subprocess.DEVNULL)\n"
        "    print(p.pid)\n"
        "start = open('/proc/self/stat').read().rsplit(') ', 1)[1].split()[19]\n"
        "tick = start if len(sys.argv) == 4 else '1'\n"
        "open(f'{sys.argv[1]}/{os.getpid()}-{tick}', 'w').close()\n"
    )
    env = {
        "PRISM_CHILD_GROUPS": str(groups),
        "OTHER": f"first line\nPRISM_CHILD_GROUPS={groups}",
    }
    keys = ["OTHER"] if case == "stale" else ["", "PRISM_CHILD_GROUPS"]
    with subprocess.Popen(
        [sys.executable, "-c", leader_code, str(groups), *keys],
        env=env,
        stdout=subprocess.PIPE,
        start_new_session=True,
    ) as leader:
        out, _ = leader.communicate(timeout=SOON_S)
    unproved, *proved = map(int, out.split())
    try:
        assert (leader.returncode, start_time(leader.pid)) == (0, None)
        assert os.getpgid(unproved) == leader.pid
        check = f'test "$(ps -o state= -p {proved[0]})" = Z && ' if proved else ""
        job = make_job(tmp_path, "j1", f"{check}echo job ran")
        submit(job, "c1")
        wait_for(lambda: marker(job, "exit_code") is not None, SOON_S)
        assert marker(job, "exit_code") == "0\n"
        if proved:
            pid, status = os.waitpid(proved[0], os.WNOHANG)
            assert (pid, os.waitstatus_to_exitcode(status)) == (proved[0], -9)
        assert os.waitpid(unproved, os.WNOHANG) == (0, 0)
        assert marker(job, "log") == (
            f"prism: left pid {unproved} of process group {leader.pid} running, "
            "because its group leader is gone and PRISM could not prove that it "
            "carries the PRISM_CHILD_GROUPS of the run that recorded the group\n"
            "job ran\n"
        )
        assert not groups.exists()
    finally:
        for pid in [unproved, *proved]:
            kill_member(pid)


@pytest.mark.skipif(sys.platform != "linux", reason="group records use Linux /proc")
@pytest.mark.parametrize(
    "case", ["other-boot", "legacy", "wrong-start", "mixed-boots", "current"]
)
def test_local_group_record_boot(spool: Path, tmp_path: Path, case: str) -> None:
    """A current-boot record with a matching leader proves ownership without a
    token. In mixed-boots the wrong current tick puts the group in the scan,
    but only the old boot holds a matching tick. It must not prove ownership."""
    boot = boot_id()
    other_boot = ("1" if boot[0] == "0" else "0") + boot[1:]
    group_name = {
        "other-boot": f".groups.{other_boot}.1.1",
        "legacy": ".groups.1.1",
    }.get(case, f".groups.{boot}.1.1")
    groups = spool / "c0" / group_name
    groups.mkdir(parents=True)
    leader = subprocess.Popen(
        ["sleep", "600"],
        env={} if case == "current" else {"PRISM_CHILD_GROUPS": str(groups)},
        start_new_session=True,
    )
    try:
        start = start_time(leader.pid)
        assert start is not None
        tick = "1" if case in {"wrong-start", "mixed-boots"} else start
        (groups / f"{leader.pid}-{tick}").touch()
        if case == "mixed-boots":
            old = groups.with_name(f".groups.{other_boot}.1.1")
            old.mkdir()
            (old / f"{leader.pid}-{start}").touch()
        job = make_job(tmp_path, "j1", "echo job ran")
        submit(job, "c1")
        wait_for(lambda: marker(job, "exit_code") == "0\n", SOON_S)
        assert leader.poll() == (-9 if case == "current" else None)
        assert marker(job, "log") == "job ran\n"
        assert not groups.exists()
    finally:
        leader.kill()
        leader.wait()


@pytest.mark.parametrize(
    "case", ["queue", "cancel", "order", "legacy-entry", "empty-boot"]
)
def test_local_entry_boot(spool: Path, tmp_path: Path, case: str) -> None:
    """A prior boot's entry cannot claim a live session that reused its pid and
    start ticks, and a legacy handle cannot cancel that session either. An entry
    without a boot id, as an older PRISM wrote, lists no run on a host that can
    read its boot id, and an empty boot id lists one only where the boot id
    cannot be read."""
    if case == "empty-boot" and not unshare_works():
        pytest.skip("unshare -rm true fails here")
    boot = boot_id()
    other_boot = ("1" if boot[0] == "0" else "0") + boot[1:]
    campaign = spool / "c1"
    campaign.mkdir(parents=True)
    leader = subprocess.Popen(["sleep", "600"], start_new_session=True)
    try:
        start = start_time(leader.pid)
        assert start is not None
        legacy_handle = f"{leader.pid}-{start}"
        handle = f"{legacy_handle}-{other_boot}"
        line = f"{leader.pid} {start} 0 RUNNING j1"
        if case == "legacy-entry":
            (campaign / legacy_handle).write_text(f"{line}\n")
        elif case == "empty-boot":
            (campaign / f"{legacy_handle}-").write_text(f"{line} \n")
        else:
            (campaign / handle).write_text(f"{line} {other_boot}\n")
        if case in ("queue", "legacy-entry"):
            proc = call("queue", "c1", "")
            assert (proc.returncode, proc.stdout, proc.stderr) == (0, "", "")
        elif case == "empty-boot":
            proc = call("queue", "c1", "", empty_boot_id=True)
            assert (proc.returncode, proc.stdout, proc.stderr) == (
                0,
                f"{legacy_handle}- RUNNING prism:j1\n",
                "",
            )
        elif case == "cancel":
            for candidate in (handle, legacy_handle):
                assert call("cancel", "", candidate).returncode == 0
                time.sleep(0.1)
                assert leader.poll() is None, candidate
        else:
            job = make_job(tmp_path, "j2", "true")
            proc = call("submit", str(job), "1", "c2", "j2")
            assert proc.returncode == 0, proc.stderr
            wait_for(lambda: marker(job, "exit_code") == "0\n", SOON_S)
    finally:
        leader.kill()
        leader.wait()


@pytest.mark.usefixtures("subreaper")
def test_local_unproved_member_does_not_hold_queue(spool: Path, tmp_path: Path) -> None:
    """A job's recorded group has only an unproved member left. The next job
    starts before the watchdog's kill, and the first attempt logs the member."""
    pidfile, script = tmp_path / "pids", tmp_path / "leader.py"
    script.write_text(
        "import os, subprocess\n"
        "os.setsid()\n"
        "start = open('/proc/self/stat').read().rsplit(') ', 1)[1].split()[19]\n"
        "groups = os.environ['PRISM_CHILD_GROUPS']\n"
        "open(f'{groups}/{os.getpid()}-{start}', 'w').close()\n"
        "p = subprocess.Popen(['/bin/sleep', '600'], env={}, "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        f"open({str(pidfile)!r}, 'w').write(f'{{os.getpid()}} {{p.pid}}\\n')\n"
    )
    first = make_job(tmp_path, "first", f"{sys.executable} {script} 8>&-")
    behind = make_job(tmp_path, "behind", "true")
    submit(first, "c")
    wait_for(lambda: marker(first, "exit_code") == "0\n", SOON_S)
    leader, member = map(int, pidfile.read_text().split())
    try:
        assert start_time(leader) is None
        assert os.getpgid(member) == leader
        submit(behind, "c")
        wait_for(lambda: marker(behind, "exit_code") == "0\n", SOON_S)
        assert os.waitpid(member, os.WNOHANG) == (0, 0)
        assert marker(first, "log") == (
            f"prism: left pid {member} of process group {leader} running, "
            "because its group leader is gone and PRISM could not prove that it "
            "carries the PRISM_CHILD_GROUPS of the run that recorded the group\n"
        )
        assert marker(behind, "log") == ""
    finally:
        kill_member(member)


def make_recorded_job(
    tmp_path: Path, duration: int, members: int = 1
) -> tuple[Path, Path]:
    """Make a job whose recorded group leader exits and leaves token members."""
    pidfile, script = tmp_path / "pids", tmp_path / "leader.py"
    script.write_text(
        "import os, subprocess\n"
        "os.setsid()\n"
        "start = open('/proc/self/stat').read().rsplit(') ', 1)[1].split()[19]\n"
        "groups = os.environ['PRISM_CHILD_GROUPS']\n"
        "open(f'{groups}/{os.getpid()}-{start}', 'w').close()\n"
        f"members = [subprocess.Popen(['/bin/sleep', '{duration}'], "
        f"stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid for _ in range({members})]\n"
        f"with open({str(pidfile)!r}, 'w') as out:\n"
        "    print(os.getpid(), *members, file=out)\n"
    )
    command = shlex.join([sys.executable, str(script)]) + " 8>&-"
    return make_job(tmp_path, "first", command), pidfile


def stub_tr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_environ: str) -> None:
    """Run the fault script on each environ read and pass other input to tr."""
    real_tr = shutil.which("tr")
    assert real_tr is not None
    stub = tmp_path / "tr"
    stub.write_text(
        '#!/bin/sh\ninput=$(readlink /proc/self/fd/0)\ncase "$input" in\n'
        "  /proc/[0-9]*/environ)\n"
        "    pid=${input#/proc/}; pid=${pid%/environ}\n"
        f"{on_environ}\n"
        "    ;;\nesac\n"
        f'exec {shlex.quote(real_tr)} "$@"\n'
    )
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)


@pytest.fixture
def idle_member(tmp_path: Path, subreaper: None) -> Iterator[Path]:
    """Stretch exit with SCHED_IDLE and a busy peer on the same CPU, one member
    at a time."""
    cpu = max(os.sched_getaffinity(0))
    script = tmp_path / "idle_member.py"
    script.write_text(
        "import ctypes, mmap, os, signal, sys, threading, time\n"
        f"os.sched_setaffinity(0, {{{cpu}}})\n"
        "size = 256 << 20\n"
        "mapping = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)\n"
        "mapping.madvise(mmap.MADV_NOHUGEPAGE)\n"
        "for offset in range(0, size, 4096):\n"
        "    mapping[offset] = 1\n"
        "def idle(tid=0):\n"
        "    os.sched_setscheduler(tid, os.SCHED_IDLE, os.sched_param(0))\n"
        "mode = sys.argv[1]\n"
        "if mode == 'unmap':\n"
        "    address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))\n"
        "    def unmap():\n"
        "        idle()\n"
        "        print(f'unmapping {address:x}', flush=True)\n"
        "        mapping.close()\n"
        "        time.sleep(60)\n"
        "    worker = threading.Thread(target=unmap)\n"
        "    worker.start()\n"
        "    worker.join()\n"
        "else:\n"
        "    if mode == 'threads':\n"
        "        for _ in range(3):\n"
        "            threading.Thread(target=time.sleep, args=(60,)).start()\n"
        "    for tid in map(int, os.listdir('/proc/self/task')):\n"
        "        if tid != os.getpid():\n"
        "            idle(tid)\n"
        "    idle()\n"
        "    print('ready', flush=True)\n"
        "    if mode == 'self-kill':\n"
        "        time.sleep(2)\n"
        "        os.kill(os.getpid(), signal.SIGKILL)\n"
        "    else:\n"
        "        time.sleep(60)\n"
    )
    # Two idle members on one CPU would share the little time SCHED_IDLE gets.
    lock_path = Path(tempfile.gettempdir()) / "prism-local-idle-member.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hog = subprocess.Popen(
            [
                sys.executable,
                "-c",
                f"import os\nos.sched_setaffinity(0, {{{cpu}}})\nwhile True: pass",
            ],
            start_new_session=True,
        )
        try:
            yield script
        finally:
            hog.kill()
            hog.wait()
            pidfile = tmp_path / "pids"
            if pidfile.exists():
                leader, member = map(int, pidfile.read_text().split())
                wait_for(lambda: start_time(leader) is None, SOON_S)
                kill_member(member)


def recorded_member_script(
    tmp_path: Path,
    args: list[str],
    *,
    ready: str = "",
    send_kill: bool = False,
    wait_for_unreadable_env: bool = False,
) -> Path:
    """Record a group and leave its member, optionally waiting or sending KILL."""
    pidfile = tmp_path / "pids"
    script = tmp_path / "leader.py"
    command = (
        "import os, signal, subprocess, time\n"
        "os.setsid()\n"
        "start = open('/proc/self/stat').read().rsplit(') ', 1)[1].split()[19]\n"
        "groups = os.environ['PRISM_CHILD_GROUPS']\n"
        "open(f'{groups}/{os.getpid()}-{start}', 'w').close()\n"
        f"child = subprocess.Popen({[sys.executable, *args]!r}, text=True, "
        f"stdout=subprocess.{'PIPE' if ready else 'DEVNULL'})\n"
        f"with open({str(pidfile.with_suffix('.tmp'))!r}, 'w') as out:\n"
        "    print(os.getpid(), child.pid, file=out)\n"
        f"os.replace({str(pidfile.with_suffix('.tmp'))!r}, {str(pidfile)!r})\n"
    )
    if ready == "unmapping":
        command += (
            "address = next(int(line.split()[1], 16) for line in child.stdout "
            "if line.startswith('unmapping '))\n"
            f"deadline = time.monotonic() + {HANG_S}\n"
            "while time.monotonic() < deadline:\n"
            "    with open(f'/proc/{child.pid}/maps') as maps:\n"
            "        if not any(int(line.split('-', 1)[0], 16) == address for line in maps):\n"
            "            break\n"
            "    time.sleep(0.001)\n"
            "else:\n"
            "    raise AssertionError('member did not detach its mapping')\n"
        )
    elif ready:
        expected = ready + "\n"
        command += f"assert any(line == {expected!r} for line in child.stdout)\n"
    if send_kill:
        command += "os.kill(child.pid, signal.SIGKILL)\n"
    if send_kill or wait_for_unreadable_env:
        # Wait for unreadable environ so the end-of-run scan first sees the exit.
        command += (
            f"deadline = time.monotonic() + {HANG_S}\n"
            "while time.monotonic() < deadline:\n"
            "    try:\n"
            "        with open(f'/proc/{child.pid}/environ', 'rb') as env:\n"
            "            if not env.read(1):\n"
            "                break\n"
            "    except (PermissionError, ProcessLookupError, FileNotFoundError):\n"
            "        break\n"
            "    time.sleep(0.001)\n"
            "else:\n"
            "    raise AssertionError('member environment stayed readable')\n"
        )
    script.write_text(command)
    return script


def first_member_job(tmp_path: Path, script: Path) -> Path:
    return make_job(
        tmp_path, "first", shlex.join([sys.executable, str(script)]) + " 8>&-"
    )


def member_state_job(tmp_path: Path, pidfile: Path, fields: str = "3") -> Path:
    return make_job(
        tmp_path,
        "behind",
        f"read -r leader member <{shlex.quote(str(pidfile))}; "
        f"cut -d' ' -f{fields} /proc/$member/stat 2>/dev/null || echo gone",
    )


def assert_exiting_member_logs(tmp_path: Path, first: Path, pidfile: Path) -> None:
    behind = member_state_job(tmp_path, pidfile)
    submit(first, "c")
    submit(behind, "c")
    wait_for(lambda: marker(first, "exit_code") is not None, HANG_S)
    wait_for(lambda: marker(behind, "exit_code") is not None, HANG_S)
    assert (
        marker(first, "exit_code"),
        marker(first, "log"),
        marker(behind, "exit_code"),
        marker(behind, "log"),
    ) == ("0\n", "", "0\n", "Z\n")


def environ_unreadable(pid: int) -> bool:
    try:
        with Path(f"/proc/{pid}/environ").open("rb") as environ:
            return not environ.read(1)
    except (PermissionError, ProcessLookupError, FileNotFoundError):
        return True


def test_local_first_look_startup(
    spool: Path, tmp_path: Path, idle_member: Path
) -> None:
    """The next run waits for all four threads of an orphan already exiting."""
    groups = spool / "c0" / f".groups.{boot_id()}.1.1"
    groups.mkdir(parents=True)
    pidfile = tmp_path / "pids"
    script = recorded_member_script(
        tmp_path, [str(idle_member), "threads"], ready="ready"
    )
    job = member_state_job(tmp_path, pidfile)
    subprocess.run(
        [sys.executable, str(script)],
        env={**os.environ, "PRISM_CHILD_GROUPS": str(groups)},
        timeout=HANG_S,
        check=True,
    )
    leader, member = map(int, pidfile.read_text().split())
    assert start_time(leader) is None
    os.kill(member, signal.SIGKILL)
    wait_for(lambda: environ_unreadable(member), HANG_S)
    submit(job, "c1")
    wait_for(lambda: marker(job, "exit_code") is not None, HANG_S)
    assert (marker(job, "exit_code"), marker(job, "log")) == ("0\n", "Z\n")


def test_local_first_look_end(spool: Path, tmp_path: Path, idle_member: Path) -> None:
    """The supervisor first sees the member after its leader has sent SIGKILL."""
    leader = recorded_member_script(
        tmp_path, [str(idle_member), "sleep"], ready="ready", send_kill=True
    )
    assert_exiting_member_logs(
        tmp_path, first_member_job(tmp_path, leader), tmp_path / "pids"
    )


@pytest.mark.usefixtures("subreaper")
@pytest.mark.parametrize("case", ["readable", "self-kill"])
def test_local_waits_for_exiting_member(
    spool: Path, tmp_path: Path, request: pytest.FixtureRequest, case: str
) -> None:
    """A member holds the queue through a normal exit or a self SIGKILL."""
    if case == "self-kill":
        idle_member: Path = request.getfixturevalue("idle_member")
        leader = recorded_member_script(
            tmp_path,
            [str(idle_member), "self-kill"],
            ready="ready",
            wait_for_unreadable_env=True,
        )
        assert_exiting_member_logs(
            tmp_path, first_member_job(tmp_path, leader), tmp_path / "pids"
        )
        return
    first, pidfile = make_recorded_job(tmp_path, 5)
    try:
        assert_exiting_member_logs(tmp_path, first, pidfile)
    finally:
        if pidfile.exists():
            _, member = map(int, pidfile.read_text().split())
            kill_member(member)


def assert_live_member_left(
    tmp_path: Path, script: Path, fields: str, state: str
) -> None:
    first = first_member_job(tmp_path, script)
    pidfile = tmp_path / "pids"
    behind = member_state_job(tmp_path, pidfile, fields)
    submit(first, "c")
    submit(behind, "c")
    wait_for(pidfile.exists, SOON_S)
    leader, member = map(int, pidfile.read_text().split())
    try:
        wait_for(lambda: marker(first, "exit_code") is not None, SOON_S)
        assert start_time(leader) is None
        wait_for(lambda: marker(behind, "exit_code") is not None, SOON_S)
        assert os.waitpid(member, os.WNOHANG) == (0, 0)
        assert (marker(first, "exit_code"), marker(first, "log")) == (
            "0\n",
            (
                f"prism: left pid {member} of process group {leader} running, "
                "because its group leader is gone and PRISM could not prove that it "
                "carries the PRISM_CHILD_GROUPS of the run that recorded the group\n"
            ),
        )
        assert (marker(behind, "exit_code"), marker(behind, "log")) == ("0\n", state)
    finally:
        kill_member(member)


@pytest.mark.usefixtures("subreaper")
def test_local_undumpable_member_is_left(spool: Path, tmp_path: Path) -> None:
    """A member that becomes undumpable while alive stops holding the queue."""
    flag = tmp_path / "undumpable"
    member = (
        "import ctypes, time\n"
        "from pathlib import Path\n"
        "time.sleep(2)\n"
        "assert ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) == 0\n"
        f"Path({str(flag)!r}).write_text('undumpable\\n')\n"
        "time.sleep(60)\n"
    )
    leader = recorded_member_script(tmp_path, ["-c", member])
    assert_live_member_left(tmp_path, leader, "3", "S\n")
    assert flag.read_text() == "undumpable\n"


@pytest.mark.usefixtures("subreaper")
def test_local_thread_exit_is_not_process_exit(spool: Path, tmp_path: Path) -> None:
    """An exiting main thread does not make a running second thread exiting."""
    machine = platform.machine()
    number = {"x86_64": 60, "aarch64": 93}.get(machine)
    if number is None:
        pytest.skip(f"no raw exit syscall number for {machine}")
    member = (
        "import ctypes, os, threading, time\n"
        "from pathlib import Path\n"
        "def work():\n"
        "    stat = Path(f'/proc/{os.getpid()}/stat')\n"
        "    while stat.read_text().rsplit(') ', 1)[1].split()[0] != 'Z':\n"
        "        time.sleep(0.01)\n"
        "    print('ready', flush=True)\n"
        "    time.sleep(60)\n"
        "threading.Thread(target=work, daemon=False).start()\n"
        f"ctypes.CDLL(None).syscall({number}, 0)\n"
    )
    leader = recorded_member_script(tmp_path, ["-c", member], ready="ready")
    assert_live_member_left(tmp_path, leader, "3,20", "Z 2\n")


def test_local_kill_during_unmap_is_counted(
    spool: Path, tmp_path: Path, idle_member: Path
) -> None:
    """SIGKILL pending on an unmapping worker counts before the worker exits."""
    leader = recorded_member_script(
        tmp_path, [str(idle_member), "unmap"], ready="unmapping", send_kill=True
    )
    assert_exiting_member_logs(
        tmp_path, first_member_job(tmp_path, leader), tmp_path / "pids"
    )


@pytest.mark.usefixtures("subreaper")
def test_local_final_cleanup_retries(
    spool: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The final KILL scan repeats while it finds a member it can prove, so it
    reaches a second one whose environment takes another scan to read."""
    first, pidfile = make_recorded_job(tmp_path, 600, 2)
    stub_tr(
        tmp_path,
        monkeypatch,
        f"read -r leader first second <{shlex.quote(str(pidfile))}\n"
        f"count={shlex.quote(str(tmp_path))}/reads.$pid\n"
        'read -r n 2>/dev/null <"$count" || n=0\n'
        "n=$((n + 1))\n"
        'printf "%s\\n" "$n" >"$count"\n'
        'case "$pid:$n" in "$first:1" | "$second:1" | "$second:2") exit 1 ;; esac',
    )
    handle = submit(first, "c")
    wait_for(lambda: marker(first, "exit_code") == "0\n", SOON_S)
    leader, *members = map(int, pidfile.read_text().split())
    try:
        assert start_time(leader) is None
        wait_for(lambda: not (spool / "c" / handle).exists(), SOON_S)
        wait_for(
            lambda: (
                Path(f"/proc/{members[0]}/stat").read_text().rsplit(") ", 1)[1][0]
                == "Z"
            ),
            SOON_S,
        )
        reaped = [os.waitpid(pid, os.WNOHANG) for pid in members]
        assert [
            os.waitstatus_to_exitcode(status) if pid else None for pid, status in reaped
        ] == [
            -9,
            -9,
        ]
    finally:
        for pid in members:
            kill_member(pid)


@pytest.mark.usefixtures("subreaper")
def test_local_logs_unreadable_group_token(
    spool: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read failure leaves the member running and names the missing proof,
    even though the member still has the token."""
    first, pidfile = make_recorded_job(tmp_path, 600)
    stub_tr(tmp_path, monkeypatch, "exit 1")
    handle = submit(first, "c")
    wait_for(lambda: marker(first, "exit_code") == "0\n", SOON_S)
    leader, member = map(int, pidfile.read_text().split())
    try:
        assert start_time(leader) is None
        wait_for(lambda: not (spool / "c" / handle).exists(), SOON_S)
        pid, start, boot = handle.split("-", 2)
        groups = spool / "c" / f".groups.{boot}.{pid}.{start}"
        env = Path(f"/proc/{member}/environ").read_bytes().split(b"\0")
        assert f"PRISM_CHILD_GROUPS={groups}".encode() in env
        assert os.waitpid(member, os.WNOHANG) == (0, 0)
        assert marker(first, "log") == (
            f"prism: left pid {member} of process group {leader} running, "
            "because its group leader is gone and PRISM could not prove that it "
            "carries the PRISM_CHILD_GROUPS of the run that recorded the group\n"
        )
    finally:
        kill_member(member)


def test_local_reaps_a_group_whose_record_cannot_be_statted(
    spool: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next job starts only after the recorded group dies.

    A record that links to itself fails stat but still appears in the glob.
    The spool path contains a literal star; the record's basename does not.
    """
    spool = spool.with_name("spool*")
    monkeypatch.setenv("PRISM_LOCAL_SPOOL", str(spool))
    other = subprocess.Popen(["sleep", "600"], start_new_session=True)
    try:
        groups = spool / "c0" / f".groups.{boot_id()}.1.1"
        groups.mkdir(parents=True)
        started = start_time(other.pid)
        assert started is not None
        record = groups / f"{other.pid}-{started}"
        record.symlink_to(record.name)
        job = make_job(
            tmp_path,
            "j1",
            f"sh -c 'cat /proc/{other.pid}/stat >group-at-start 2>/dev/null || :'",
        )
        submit(job, "c1")
        wait_for(lambda: marker(job, "exit_code") == "0\n", SOON_S)
        observed = (job / "group-at-start").read_text()
        state = observed.rsplit(") ", 1)[1].split()[0] if observed else ""
        assert state in {"", "Z", "X"}
        assert other.wait(timeout=SOON_S) == -signal.SIGKILL
    finally:
        other.kill()
        other.wait()


def test_local_zombie_entry(spool: Path) -> None:
    """An entry whose process is a zombie that nobody reaps is not live."""
    zombie = subprocess.Popen(["true"])
    try:
        wait_for(
            lambda: Path(f"/proc/{zombie.pid}/stat").read_text().split()[2] == "Z",
            SOON_S,
        )
        (spool / "c1").mkdir(parents=True)
        start = start_time(zombie.pid)
        boot = boot_id()
        entry = f"{zombie.pid} {start} 1 RUNNING x {boot}\n"
        (spool / "c1" / f"{zombie.pid}-{start}-{boot}").write_text(entry)
        assert call("queue", "c1", "").stdout == ""
    finally:
        zombie.wait()


@pytest.mark.parametrize(
    ("case", "code", "stderr"),
    [
        pytest.param("ok", 0, "", id="ok"),
        pytest.param(
            "no-time", 1, "local jobs need limits.max_job_minutes\n", id="no-time"
        ),
        pytest.param("bad-syntax", 2, None, id="bad-syntax"),
    ],
)
def test_local_preflight(
    tmp_path: Path, case: str, code: int, stderr: str | None
) -> None:
    job = make_job(tmp_path, "j1", "true", minutes=None if case == "no-time" else 1)
    if case == "bad-syntax":
        with (job / "launch.sh").open("a") as f:
            f.write("if then\n")
    proc = call("preflight", str(job))
    assert proc.returncode == code
    if stderr is not None:
        assert proc.stderr == stderr


def test_local_accepts_a_spool_created_during_the_check(spool: Path) -> None:
    """A first submit can create the spool while another step checks it.

    The wrapper creates a private spool after the type tests miss it,
    just before the real prism_absent checks whether it is missing.
    """
    script = FRAGMENT.replace(
        "prism_absent() {",
        """prism_absent() {
  (umask 077 && mkdir -p "$1") || exit 1
  real_absent "$1"
}
real_absent() {""",
        1,
    )
    proc = subprocess.run(
        ["sh", "-c", script],
        capture_output=True,
        text=True,
        timeout=HANG_S,
        check=False,
    )
    assert (proc.returncode, proc.stdout, proc.stderr) == (0, "", "")
    assert stat.S_IMODE(spool.stat().st_mode) == 0o700


@pytest.mark.parametrize(
    ("case", "code", "why"),
    [
        pytest.param("link", 4, "is a link", id="link"),
        pytest.param("link-slash", 4, "is a link", id="link-slash"),
        pytest.param("link-after-load", 1, "is a link", id="link-after-load"),
        pytest.param("file", 4, "is not a dir", id="file"),
        pytest.param(
            "other",
            4,
            f"is owned by uid {os.getuid()}, not by this user (uid 4242)",
            id="other",
        ),
        pytest.param("open", 4, "is writable by group or others", id="open"),
        pytest.param("group", 4, "is writable by group or others", id="group"),
        pytest.param("others", 4, "is writable by group or others", id="others"),
    ],
)
def test_local_spool_unsafe_refused(
    spool: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    code: int,
    why: str,
) -> None:
    """A spool that is a link, with or without a trailing slash, is not a dir,
    belongs to another user, or that group or others can write ends the step when
    the fragment loads, with the framed error and exit 4, before a submit, status,
    or cancel reads or writes the spool. `open`, `group`, and `others` are a dir
    of this user at 0777, 0770, and 0707, so the group write bit and the others
    write bit each fail the check alone. A link made after that check fails the
    submit before it changes the link's target."""
    victim = tmp_path / "victim"
    victim.mkdir()
    victim.chmod(0o755)
    job = make_job(tmp_path, "j1", "true")
    load = FRAGMENT
    if case == "link-slash":
        monkeypatch.setenv("PRISM_LOCAL_SPOOL", f"{spool}/")
    if case in ("link", "link-slash"):
        spool.symlink_to(victim)
    elif case == "link-after-load":
        load += f'\nln -s "{victim}" "$PRISM_LOCAL_SPOOL"'
    elif case == "file":
        spool.write_text("x")
    else:
        spool.mkdir()
        spool.chmod({"open": 0o777, "group": 0o770, "others": 0o707}.get(case, 0o700))
        victim = spool
    if case == "other":
        fake = tmp_path / "bin" / "id"
        fake.parent.mkdir()
        fake.write_text("#!/bin/sh\necho 4242\n")
        fake.chmod(0o755)
        monkeypatch.setenv("PATH", f"{fake.parent}:{os.environ['PATH']}")
    mode = stat.S_IMODE(victim.stat().st_mode)
    proc = subprocess.run(
        ["sh", "-c", f'{load}\nprism_submit "$@"', "sh", str(job), "1", "c1", "j1"],
        capture_output=True,
        text=True,
        timeout=HANG_S,
        check=False,
    )
    msg = (
        f"the local spool {spool} {why}; set PRISM_LOCAL_SPOOL to a new dir that "
        "only you can write"
    )
    framed = f"@@prism@@ begin\n@@prism@@ error {msg}\n@@prism@@ end 4\n"
    out, err = (framed, "") if code == 4 else ("", f"{msg}\n")
    assert (proc.returncode, proc.stdout, proc.stderr) == (code, out, err)
    if code == 4:
        for fn, args in (("queue", ["c1", ""]), ("cancel", ["", "1-1"])):
            proc = call(fn, *args)
            assert (proc.returncode, proc.stdout, proc.stderr) == (4, framed, ""), fn
    if case == "file":
        assert spool.read_text() == "x"
    else:
        assert (stat.S_IMODE(victim.stat().st_mode), os.listdir(victim)) == (mode, [])


@pytest.mark.skipif(sys.platform != "linux", reason="the local scheduler needs Linux")
@pytest.mark.parametrize("grep_status", [1, 2, 137])
def test_local_preflight_reports_time_grep_status(
    spool: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grep_status: int
) -> None:
    """Put a failing grep after bash -n to distinguish no match from a read error."""
    job = make_job(tmp_path, "j1", "true")
    stub = tmp_path / "grep"
    body = 'kill -KILL "$$"' if grep_status == 137 else f"exit {grep_status}"
    stub.write_text(f"#!/bin/sh\n{body}\n")
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    proc = call("preflight", str(job))
    detail = (
        "local jobs need limits.max_job_minutes\n"
        if grep_status == 1
        else f"cannot check {job}/launch.sh: grep exited {grep_status}\n"
    )
    # dash, the /bin/sh of CI's runners, reports a child that SIGKILL ended with a
    # "Killed" line of its own, which bash leaves out.
    stderr = proc.stderr.removeprefix("Killed\n")
    assert (proc.returncode, proc.stdout, stderr) == (grep_status, "", detail)


@pytest.mark.skipif(
    sys.platform != "linux", reason="the local scheduler reads Linux /proc"
)
@pytest.mark.parametrize("window", [False, True], ids=["healthy", "window"])
def test_local_queue_reads_campaign_dir_created_during_check(
    spool: Path, monkeypatch: pytest.MonkeyPatch, window: bool
) -> None:
    """Create the campaign dir in prism_absent after prism_queue first misses it."""
    spool.mkdir()
    campaign = spool / "c"
    pid = os.getpid()
    tick = start_time(pid)
    boot = boot_id()
    name = f"1-1-{boot}"
    line = f"{pid} {tick} 1 RUNNING j1 {boot}"
    if window:
        script = FRAGMENT.replace(
            "prism_absent() {",
            f"""prism_absent() {{
  if [ "$1" = {shlex.quote(str(campaign))} ]; then
    mkdir "$1" && echo {shlex.quote(line)} >"$1/{name}" || exit 1
  fi
  real_absent "$1"
}}
real_absent() {{""",
            1,
        )
        monkeypatch.setattr(sys.modules[__name__], "FRAGMENT", script)
    else:
        campaign.mkdir()
        (campaign / name).write_text(f"{line}\n")
    proc = call("queue", "c", "")
    assert (proc.returncode, proc.stdout, proc.stderr) == (
        0,
        f"{pid}-{tick}-{boot} RUNNING prism:j1\n",
        "",
    )
