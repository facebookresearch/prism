# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`workflow.git_clone` and `workflow.python_import` spawn real git and python
children: git never sees `~/.gitconfig`, a status op runs with
`GIT_OPTIONAL_LOCKS=0`, a worktree op checks out an entry setup added, a clone
reads one packed repo brought to `cache`, `repo_url` refuses the local repo's
params, a failing child fails the run with exit 4, imports write bytecode to the
target, a changed checkout fails verify, git gets `checkout_workers` in clone and
worktree mode, and an import op lasts until the interpreter exits and its output
closes. A process the import started that still holds its output a drain bound
later fails the run and is killed, and SIGINT, SIGTERM, or SIGHUP to `prism run`
during the op kills it too. Under `PRISM_CHILD_GROUPS` the import child's process
group is recorded while it runs. A process the import left with its output closed
is killed when the op ends, also without `os.waitid` or /proc or under hidepid=1,
and the record goes once `_group_live` finds only zombies left, where a zombie
leader with a live thread counts as live. A process git left
is killed with no wait, because `run_git` may run inside a caller's span. git ops
run with `HOME` at `rank<r>/home`, a `repo_url` clone with the caller's,
and a worktree op runs the git path setup found. `workflow.conda` runs a conda shim that
never sees the user's `HOME`, and every rank imports rank 0's env. Two ranks
import every module of the environment that `env_profile=venv` builds once."""

import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from support.ranks import HANG_S
from support.signals import default_stops
from support.workflow_runs import run, run_dir

from prism_bench.runner import run_job
from prism_bench.scenarios import child, workflow
from prism_bench.scenarios.base import RunContext
from prism_bench.scenarios.workflow import GitCloneScenario, GitParams
from prism_bench.storage.cache import CachePolicy, Prepared, prepare
from prism_bench.toolchain import GIT_ENV

pytestmark = pytest.mark.integration

# prctl(2) option number, from <linux/prctl.h>.
PR_SET_CHILD_SUBREAPER = 36

TEN_FILES = {"num_files": 10, "total_bytes": 10000, "size_distribution": "fixed"}


def git_shim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Point HOME at a new fake home and put first on PATH a git shim that logs
    `$GIT_CONFIG_GLOBAL $GIT_CONFIG_NOSYSTEM $GIT_OPTIONAL_LOCKS $HOME` of each
    call, with `-` for an unset `GIT_OPTIONAL_LOCKS`, then runs the real git.
    Return the home and the log."""
    home, shim, log = tmp_path / "home", tmp_path / "shim", tmp_path / "git.log"
    home.mkdir()
    shim.mkdir()
    git = shim / "git"
    git.write_text(
        "#!/bin/sh\n"
        'echo "$GIT_CONFIG_GLOBAL $GIT_CONFIG_NOSYSTEM ${GIT_OPTIONAL_LOCKS:--} $HOME"'
        f" >> {log}\n"
        f'exec {shutil.which("git")} "$@"\n'
    )
    git.chmod(0o755)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{shim}{os.pathsep}{os.environ['PATH']}")
    return home, log


@pytest.mark.parametrize(
    ("mode", "setup_calls", "locks", "phase"),
    [
        # init, add, commit, and repack in setup, then one clone per op.
        pytest.param("clone", 4, "-", ("clone", 2, 20000), id="clone"),
        # The same, then a clone and an index refresh in setup, and a status per op.
        pytest.param("status", 6, "0", ("status", 2, 0), id="status"),
    ],
)
def test_git_clone_isolated_from_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    setup_calls: int,
    locks: str,
    phase: tuple[str, int, int],
) -> None:
    home, log = git_shim(tmp_path, monkeypatch)
    sentinel = b"[user]\n\tname = sentinel\n"
    (home / ".gitconfig").write_bytes(sentinel)
    # prism must override a parent environment that points git at the sentinel.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / ".gitconfig"))
    monkeypatch.delenv("GIT_CONFIG_NOSYSTEM", raising=False)

    params = {**TEN_FILES, "events": 2, "mode": mode}

    code, record = run(tmp_path, "workflow.git_clone", params)

    assert (code, record["status"], record["scenario_version"]) == (
        0,
        "ok",
        GitCloneScenario.version,
    )
    # The node facts' version probe, then setup's git with the caller's HOME, then
    # each op with HOME at rank0/home, which no step makes.
    rank_home = run_dir(tmp_path, record) / "rank0" / "home"
    assert log.read_text().splitlines() == [
        "/dev/null 1 - /dev/null",
        *[f"/dev/null 1 - {home}"] * setup_calls,
        *[f"/dev/null 1 {locks} {rank_home}"] * 2,
    ]
    assert (home / ".gitconfig").read_bytes() == sentinel
    # Only git's own files: a site git wrapper may keep its own state in HOME.
    git_files = [n for n in os.listdir(home) if n.startswith(".git")]
    assert (git_files, (home / ".config" / "git").exists()) == ([".gitconfig"], False)
    [ran] = record["phases"]
    assert (ran["name"], ran["ops"], ran["bytes"]) == phase


def test_repo_url_clone_keeps_the_callers_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "remote.git"
    workflow.run_git("init", "--quiet", "--bare", str(repo))
    home, log = git_shim(tmp_path, monkeypatch)

    code, record = run(tmp_path, "workflow.git_clone", {"repo_url": str(repo)})

    assert (code, record["status"], record["phases"][0]["ops"]) == (0, "ok", 5)
    # The node facts' version probe, then one clone per op.
    assert log.read_text().splitlines() == [
        "/dev/null 1 - /dev/null",
        *[f"/dev/null 1 - {home}"] * 5,
    ]


def test_worktree_added_in_setup_then_reset_per_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[object] = []
    run_child, run_phase = child.run_child, GitCloneScenario.run_phase

    def logged_git(argv: Sequence[str], *args: Any, **kwargs: Any) -> child.ChildRun:
        calls.append(list(argv))
        return run_child(argv, *args, **kwargs)

    def logged_phase(self: GitCloneScenario, *args: Any) -> None:
        calls.append("run_phase")
        run_phase(self, *args)

    monkeypatch.setattr(workflow, "run_child", logged_git)
    monkeypatch.setattr(GitCloneScenario, "run_phase", logged_phase)
    params = {**TEN_FILES, "events": 1, "mode": "worktree", "keep": True}
    code, record = run(tmp_path, "workflow.git_clone", params)

    run_root = run_dir(tmp_path, record)
    wt = f"{run_root}/rank0/wt-r0-0"
    assert (code, record["phases"][0]["ops"]) == (0, 1)
    # Setup's git finds git on PATH, and the op runs the path setup found.
    assert calls[-3:] == [
        ["git", f"--git-dir={run_root}/repo.git", "worktree", "add", "--quiet"]
        + ["--no-checkout", "--detach", wt, "HEAD"],
        "run_phase",
        [shutil.which("git"), "-c", "core.hooksPath=/dev/null"]
        + ["-c", "checkout.workers=1"]
        + ["-C", wt, "reset", "--hard", "--quiet"],
    ]


def test_git_clone_reads_one_cold_pack(tmp_path: Path) -> None:
    prepared: list[tuple[CachePolicy, list[str]]] = []

    def recording_prepare(
        policy: CachePolicy,
        paths: Sequence[str],
        sizes: Sequence[int] | None,
    ) -> Prepared:
        prepared.append((policy, list(paths)))
        return prepare(policy, paths, sizes)

    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    params = {**TEN_FILES, "events": 1, "cache": "cold", "keep": True}
    code = run_job(
        "workflow.git_clone",
        str(target),
        params,
        out,
        environ={},
        prepare_cache=recording_prepare,
    )

    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    repo = run_dir(tmp_path, record) / "repo.git"
    git_dir = f"--git-dir={repo}"
    counts = workflow.run_git(git_dir, "count-objects", "-v").decode().splitlines()
    # The runner measures the same files again once every rank has prepared.
    [(policy, paths), (measured, again)] = prepared
    assert (code, record["phases"][0]["cache"]["policy"], policy, measured) == (
        0,
        "cold",
        CachePolicy.COLD,
        CachePolicy.AS_IS,
    )
    assert again == paths
    # 10 blobs, the root and d0000 trees, and one commit, all in one pack.
    assert [c for c in counts if c.split(":")[0] in ("count", "in-pack", "packs")] == [
        "count: 0",
        "in-pack: 13",
        "packs: 1",
    ]
    assert {str(p) for p in repo.rglob("*") if p.is_file()} <= set(paths)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"mode": "worktree"}, "mode=worktree needs the local repo"),
        ({"cache": "cold"}, "cache applies to the local repo"),
    ],
)
def test_repo_url_refuses_local_repo_params(
    params: dict[str, str], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        GitParams.model_validate({"repo_url": "/elsewhere.git", **params})


def test_git_clone_refuses_unmanifested_source_before_git(tmp_path: Path) -> None:
    source = tmp_path / "notatree"
    (source / "sub").mkdir(parents=True)
    (source / "sub" / "big.bin").write_bytes(b"\0" * 4096)

    code, record = run(
        tmp_path,
        "workflow.git_clone",
        {**TEN_FILES, "source_dir": str(source), "keep": True},
    )

    assert (code, record["error"]["kind"]) == (2, "validation")
    assert not (run_dir(tmp_path, record) / "repo.git").exists()


@pytest.mark.parametrize(
    ("scenario", "params", "message"),
    [
        pytest.param(
            "workflow.git_clone",
            {"repo_url": "/nonexistent.git"},
            "exited 128",
            id="git-missing-repo",
        ),
        pytest.param(
            "workflow.python_import",
            {"module": "prism_no_such_module"},
            "No module named 'prism_no_such_module'",
            id="python-missing-module",
        ),
    ],
)
def test_child_failure_exits_4(
    tmp_path: Path, scenario: str, params: dict[str, Any], message: str
) -> None:
    code, record = run(tmp_path, scenario, params)

    assert (code, record["status"], record["error"]["kind"]) == (
        4,
        "failed",
        "scenario_error",
    )
    assert message in record["error"]["message"]


def test_python_import_ops_and_pycache(tmp_path: Path) -> None:
    code, record = run(tmp_path, "workflow.python_import", {"events": 3, "keep": True})

    [phase] = record["phases"]
    assert (code, phase["ops"], phase["latency"]["n"], phase["bytes"]) == (0, 3, 3, 0)
    pycache = run_dir(tmp_path, record) / "pycache"
    assert any(pycache.rglob("*.pyc"))


@pytest.mark.parametrize("mode", ["clone", "worktree"])
def test_checkout_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    params = {**TEN_FILES, "events": 2, "keep": True, "mode": mode}
    code, record = run(tmp_path, "workflow.git_clone", params)

    assert (code, record["phases"][0]["ops"], record["phases"][0]["bytes"]) == (
        0,
        2,
        20000,
    )
    if mode == "worktree":
        git_dir = f"--git-dir={run_dir(tmp_path, record)}/repo.git"
        listed = workflow.run_git(git_dir, "worktree", "list", "--porcelain")
        assert sum(line.startswith(b"worktree ") for line in listed.splitlines()) == 3

    run_phase = GitCloneScenario.run_phase

    def run_then_unlink(self: GitCloneScenario, *args: Any) -> None:
        run_phase(self, *args)
        ctx = next(a for a in args if isinstance(a, RunContext))
        first = "clone0" if mode == "clone" else "wt-r0-0"
        rank_dir = Path(ctx.target, "prism-workflow", ctx.run_id, "rank0")
        (rank_dir / first / "d0000" / "f00000003").unlink()

    monkeypatch.setattr(GitCloneScenario, "run_phase", run_then_unlink)
    code, record = run(tmp_path, "workflow.git_clone", params)

    assert (code, record["error"]["kind"]) == (4, "verify_mismatch")
    assert "d0000/f00000003" in record["error"]["message"]


@pytest.mark.parametrize("mode", ["clone", "worktree"])
def test_checkout_workers_reach_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    events = tmp_path / "trace2.json"
    monkeypatch.setitem(GIT_ENV, "GIT_TRACE2_EVENT", str(events))
    # git checks out in parallel only from checkout.thresholdForParallelism files,
    # 100 by default (git-config(1)).
    tree = {"num_files": 120, "total_bytes": 120, "size_distribution": "fixed"}
    params = {**tree, "events": 1, "mode": mode, "checkout_workers": 4}

    code, _ = run(tmp_path, "workflow.git_clone", params)

    started = [json.loads(line) for line in events.read_text().splitlines()]
    workers = [
        e
        for e in started
        if e["event"] == "child_start" and "checkout--worker" in e["argv"]
    ]
    assert (code, len(workers)) == (0, 4)


def lingering_module(
    tmp_path: Path, seconds: float, child_s: float = 0.3
) -> dict[str, Any]:
    """Write a module whose import starts a sleeper of `seconds` that keeps the
    import child's stdout and stderr and ignores SIGTERM, so only SIGKILL ends it,
    writes the sleeper's pid to `sleeper.txt`, and sleeps `child_s` itself. Return
    the params that import it."""
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "prism_lingering.py").write_text(
        "import subprocess, sys, time\n"
        "cmd = 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); '\n"
        f"cmd += 'time.sleep({seconds})'\n"
        "sleeper = subprocess.Popen([sys.executable, '-c', cmd])\n"
        "with open(" + repr(str(tmp_path / "sleeper.txt")) + ", 'w') as f:\n"
        "    f.write(str(sleeper.pid))\n"
        f"time.sleep({child_s})\n"
    )
    return {"module": "prism_lingering", "search_path": str(lib), "events": 1}


def sleeper_pid(tmp_path: Path) -> int:
    """Wait up to `HANG_S` for `lingering_module`'s sleeper to start, and return its
    pid."""
    pidfile = tmp_path / "sleeper.txt"
    deadline = time.monotonic() + HANG_S
    while not pidfile.exists() or not pidfile.read_text():
        assert time.monotonic() < deadline, "the sleeper never started"
        time.sleep(0.02)
    return int(pidfile.read_text())


def kill_sleeper(tmp_path: Path) -> None:
    """SIGKILL the sleeper `lingering_module` started, if it started."""
    with suppress(FileNotFoundError, ValueError, ProcessLookupError):
        os.kill(int((tmp_path / "sleeper.txt").read_text()), signal.SIGKILL)


def proc_state(pid: int) -> str:
    """Return the state letter of process `pid`, field 3 of /proc/<pid>/stat
    (proc(5)), or "gone" once its parent has reaped it. A reap before the open
    fails the open with FileNotFoundError. A reap between the open and the read
    fails the read with ProcessLookupError, from the ESRCH that proc_single_show in
    fs/proc/base.c returns once the task is gone."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return "gone"
    return stat.rsplit(") ", 1)[1][0]


def exits(pid: int) -> bool:
    """Whether process `pid` is gone or a zombie within `HANG_S`. A killed orphan
    is reaped by whichever process adopts it, so this polls rather than checks once."""
    deadline = time.monotonic() + HANG_S
    while time.monotonic() < deadline:
        if proc_state(pid) in ("gone", "Z", "X"):
            return True
        time.sleep(0.02)
    return False


def reaped_state(pid: int) -> str:
    """Return `proc_state(pid)` once process `pid` is no zombie, or Z after
    `HANG_S`. The process that adopts a killed orphan reaps it when the host runs
    it, which a loaded host does late."""
    deadline = time.monotonic() + HANG_S
    while (state := proc_state(pid)) == "Z" and time.monotonic() < deadline:
        time.sleep(0.02)
    return state


def test_proc_state_counts_a_reap_mid_read_as_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`proc_state` returns Z for a zombie and "gone" once its parent reaps it, also
    when the reap lands between the open of the zombie's stat and the read. The
    process that adopts a killed orphan can reap it at any point of a poll."""
    proc = subprocess.Popen(["sleep", "30"])
    try:
        proc.kill()
        os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
        zombie = proc_state(proc.pid)

        def reap_mid_read(path: Path) -> str:
            with open(path) as f:
                proc.wait()
                return f.read()

        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_text", reap_mid_read)
            mid_read = proc_state(proc.pid)
        reaped = proc_state(proc.pid)
    finally:
        proc.kill()
        proc.wait()

    assert (zombie, mid_read, reaped) == ("Z", "gone", "gone")


def test_python_import_op_lasts_until_its_output_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(child, "_DRAIN_S", 10.0)
    params = lingering_module(tmp_path, 2)

    try:
        code, record = run(tmp_path, "workflow.python_import", params)
    finally:
        kill_sleeper(tmp_path)

    [phase] = record["phases"]
    assert (code, phase["ops"]) == (0, 1)
    assert 2_000_000_000 <= phase["latency"]["max_ns"] < 10_000_000_000


def test_python_import_kills_descendant_holding_its_output(
    tmp_path: Path,
) -> None:
    params = lingering_module(tmp_path, 30)

    start = time.monotonic()
    try:
        code, record = run(tmp_path, "workflow.python_import", params)
        elapsed = time.monotonic() - start
        dead = exits(sleeper_pid(tmp_path))
    finally:
        kill_sleeper(tmp_path)

    assert (code, record["status"]) == (4, "failed")
    assert record["error"]["kind"] == "scenario_error"
    assert "import prism_lingering" in record["error"]["message"]
    assert "still holds its output" in record["error"]["message"]
    # The sleeper runs 30 s, so ending well before it shows the drain bound ended
    # the wait; 20 s leaves room for a loaded host.
    assert elapsed < 20
    assert dead


@pytest.mark.parametrize(
    ("sig", "expected"),
    [
        pytest.param(signal.SIGINT, 130, id="INT"),
        pytest.param(signal.SIGTERM, 143, id="TERM"),
        pytest.param(signal.SIGHUP, -1, id="HUP"),
    ],
)
def test_signal_kills_the_import_childs_descendants(
    tmp_path: Path, sig: signal.Signals, expected: int
) -> None:
    """A signal to `prism run`'s process group during an import op, as Ctrl-C, a
    closed terminal, or timeout(1) sends, ends it with 130 on SIGINT, 143 on
    SIGTERM, and by the signal on SIGHUP, and kills the process the import started,
    which the child's own session keeps from the signal."""
    params = lingering_module(tmp_path, 30, child_s=30)
    target = tmp_path / "target"
    target.mkdir()
    sets = [f"--set={k}={v}" for k, v in params.items()]
    cli = subprocess.Popen(
        [sys.executable, "-m", "prism_bench", "run", "workflow.python_import"]
        + [f"--target={target}", f"--out={tmp_path / 'out'}", *sets],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        preexec_fn=default_stops,  # noqa: PLW1509, the hook takes no lock
    )
    try:
        pid = sleeper_pid(tmp_path)
        os.killpg(cli.pid, sig)
        code = cli.wait(timeout=HANG_S)
        dead = exits(pid)
    finally:
        cli.kill()
        kill_sleeper(tmp_path)

    assert (code, dead) == (expected, True)


def test_python_import_records_child_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The import child finds its own process group recorded in
    `PRISM_CHILD_GROUPS` as `<pid>-<start time>` while it runs, and the record is
    gone once the run ends."""
    groups, seen, lib = tmp_path / "groups", tmp_path / "seen.json", tmp_path / "lib"
    groups.mkdir()
    lib.mkdir()
    (lib / "prism_look.py").write_text(
        "import json, os\n"
        "start = open('/proc/self/stat').read().rsplit(') ', 1)[1].split()[19]\n"
        f"listed = sorted(os.listdir({str(groups)!r}))\n"
        f"json.dump([f'{{os.getpid()}}-{{start}}', listed], open({str(seen)!r}, 'w'))\n"
    )
    monkeypatch.setenv("PRISM_CHILD_GROUPS", str(groups))
    params = {"module": "prism_look", "search_path": str(lib), "events": 1}

    code, _ = run(tmp_path, "workflow.python_import", params)

    me, listed = json.loads(seen.read_text())
    assert (code, listed, os.listdir(groups)) == (0, [me], [])


def hide_proc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make listing /proc fail as it does where there is no /proc."""
    listdir = os.listdir

    def no_proc(path: str) -> list[str]:
        if path == "/proc":
            raise FileNotFoundError(path)
        return listdir(path)

    monkeypatch.setattr(os, "listdir", no_proc)


def hide_foreign_stat(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make `child` reading /proc/<pid>/stat of pid 1 or of this process's parent
    raise EPERM, as the hidepid=1 mount option does for another user's process
    (proc(5)), and return the list of paths refused so far. Neither is ever in a
    workflow child's group, and choosing them by pid rather than by owner also
    works in a single-user container."""
    hidden = {"/proc/1/stat", f"/proc/{os.getppid()}/stat"}
    refused: list[str] = []

    def hidepid_open(path: str | int, *args: Any, **kwargs: Any) -> Any:
        if path in hidden:
            refused.append(str(path))
            raise PermissionError(1, "Operation not permitted", path)
        return open(path, *args, **kwargs)

    monkeypatch.setattr(child, "open", hidepid_open, raising=False)
    return refused


@pytest.mark.parametrize(
    ("subreaper", "stuck", "linux", "hidepid", "expected"),
    [
        pytest.param(False, False, True, False, ("gone", 0), id="reaped"),
        pytest.param(True, False, True, False, ("Z", 0), id="zombie"),
        pytest.param(False, True, True, False, ("gone", 1), id="stuck"),
        pytest.param(False, False, False, False, ("gone", 0), id="no_waitid_no_proc"),
        pytest.param(True, False, True, True, ("Z", 0), id="hidepid1"),
    ],
)
def test_python_import_kills_detached_descendant_before_dropping_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subreaper: bool,
    stuck: bool,
    linux: bool,
    hidepid: bool,
    expected: tuple[str, int],
) -> None:
    """A process the import started with its output on /dev/null, which the drain
    never waits for, is killed once a successful op ends, and the child's group
    record goes once only zombies are left in the group. A zombie that this test
    process, as the subreaper, never reaps (prctl(2) PR_SET_CHILD_SUBREAPER) counts
    as gone, as under `prism launch`. A group that stays live past `_REAP_S`, as a
    process stuck in the kernel would keep it, keeps its record and counts 1 in the
    phase's `child.groups_live`, which is 0 in every other case. Without
    `os.waitid` and a /proc to list, as on macOS before Python 3.13, the op still
    succeeds, its drain bound starts at the child's exit, and the process is
    killed. Where hidepid=1 refuses the stat of other users' processes, the scan
    skips them and the op still succeeds. The kill and the reap wait fall outside
    the op's timed span, so the phase's wall time holds the whole `_REAP_S` of a
    stuck group beyond the op's latency, however long the loaded host makes the
    import itself."""
    if expected[0] == "gone" and os.getpid() == 1:
        pytest.skip("as PID 1 this process adopts the sleeper and never reaps it")
    groups, lib, pidfile = tmp_path / "groups", tmp_path / "lib", tmp_path / "pid"
    groups.mkdir()
    lib.mkdir()
    (lib / "prism_detach.py").write_text(
        f"import subprocess, sys, time\ntime.sleep({0 if linux else 0.3})\n"
        "sleeper = subprocess.Popen([sys.executable, '-c', 'import time; "
        "time.sleep(30)'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
        "stderr=subprocess.DEVNULL)\n"
        f"open({str(pidfile)!r}, 'w').write(str(sleeper.pid))\n"
    )
    params = {"search_path": str(lib), "events": 1}
    monkeypatch.setenv("PRISM_CHILD_GROUPS", str(groups))
    # Only a stuck group waits out the whole `_REAP_S`. Any other wait ends once
    # the orphan's adopter reaps it, which a loaded host may run late.
    monkeypatch.setattr(child, "_REAP_S", 0.3 if stuck else HANG_S)
    if stuck:
        monkeypatch.setattr(child, "_group_live", lambda pgid, tally=None: True)
    if not linux:
        monkeypatch.delattr(os, "waitid")
        hide_proc(monkeypatch)
        monkeypatch.setattr(child, "_DRAIN_S", 0.1)
    refused = hide_foreign_stat(monkeypatch) if hidepid else []
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    if subreaper:
        assert prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0
    try:
        code, record = run(
            tmp_path, "workflow.python_import", {**params, "module": "prism_detach"}
        )
        pid = int(pidfile.read_text())
        state = proc_state(pid) if subreaper else reaped_state(pid)
    finally:
        if subreaper:
            prctl(PR_SET_CHILD_SUBREAPER, 0, 0, 0, 0)
        with suppress(FileNotFoundError, ValueError, ProcessLookupError):
            os.kill(int(pidfile.read_text()), signal.SIGKILL)
        with suppress(ChildProcessError, FileNotFoundError, ValueError):
            os.waitpid(int(pidfile.read_text()), 0)

    assert (code, record["status"]) == (0, "ok")
    assert (state, len(os.listdir(groups))) == expected
    assert bool(refused) == hidepid
    phase = record["phases"][0]
    if stuck:
        assert phase["wall_ns"] - phase["latency"]["max_ns"] >= 300_000_000
        assert phase["child"]["groups_live"] == 1
    else:
        assert phase["child"]["groups_live"] == 0


def test_group_live_ignores_zombies(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_group_live` finds a running member of a process group, also past other
    users' processes that hidepid=1 hides, and none once its only member is a
    zombie, which killpg(2) still finds, or is reaped. Without a /proc to list, it
    takes killpg(2)'s answer and counts the zombie as live."""
    proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        running = child._group_live(proc.pid)
        refused = hide_foreign_stat(monkeypatch)
        running_hidepid = child._group_live(proc.pid)
        proc.kill()
        os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
        os.killpg(proc.pid, 0)
        zombie = child._group_live(proc.pid)
        hide_proc(monkeypatch)
        zombie_no_proc = child._group_live(proc.pid)
    finally:
        proc.kill()
        proc.wait()

    assert bool(refused)
    assert (
        running,
        running_hidepid,
        zombie,
        zombie_no_proc,
        child._group_live(proc.pid),
    ) == (True, True, False, True, False)


def test_group_live_counts_zombie_leader_with_live_thread() -> None:
    """A group whose leader is in state Z is live while another thread of the
    leader's process runs, as when a SIGKILL leaves a thread stuck in the kernel.
    Here the leader's main thread calls pthread_exit(3) and a second thread
    sleeps, so field 20 of /proc/<pid>/stat, num_threads, is 2 (proc(5))."""
    code = (
        "import ctypes, threading, time\n"
        "threading.Thread(target=time.sleep, args=(600,)).start()\n"
        "ctypes.CDLL(None).pthread_exit(None)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    try:
        deadline = time.monotonic() + HANG_S
        stat = Path(f"/proc/{proc.pid}/stat")
        while (state := stat.read_text().rsplit(") ", 1)[1][0]) != "Z":
            assert time.monotonic() < deadline, f"the leader stayed in state {state}"
            time.sleep(0.02)
        live = child._group_live(proc.pid)
    finally:
        proc.kill()
        proc.wait()

    assert live is True


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_run_git_kills_group_without_reap_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run_git`, which swarm.checkout and agent.session call inside their own
    spans, kills a process git left in its group but skips the reap wait, so a
    group that stays live adds nothing to the caller's span, and the record goes
    after the kill."""
    groups, pidfile = tmp_path / "groups", tmp_path / "pid"
    groups.mkdir()
    monkeypatch.setenv("PRISM_CHILD_GROUPS", str(groups))
    monkeypatch.setattr(child, "_REAP_S", HANG_S)
    monkeypatch.setattr(child, "_group_live", lambda pgid, tally=None: True)
    detach = f"alias.detach=!sleep 30 </dev/null >/dev/null 2>&1 & echo $! >{pidfile}"
    start = time.monotonic()
    try:
        workflow.run_git("-c", detach, "detach")
        elapsed = time.monotonic() - start
        deadline = time.monotonic() + HANG_S
        state = "R"
        while state not in ("Z", "gone") and time.monotonic() < deadline:
            state = proc_state(int(pidfile.read_text()))
    finally:
        with suppress(FileNotFoundError, ValueError, ProcessLookupError):
            os.kill(int(pidfile.read_text()), signal.SIGKILL)

    assert elapsed < HANG_S
    assert (state in ("Z", "gone"), os.listdir(groups)) == (True, [])


CONDA_DISTS = [("pkga", "1.0", "h0_0", ".conda"), ("pkgb", "2.1", "py_1", ".tar.bz2")]


def conda_shim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pkgb_version: str = "2.1",
    *,
    spec_name: str = "spec.txt",
) -> tuple[Path, Path, Path]:
    """Point HOME at a fake home and PATH at a conda shim that logs each call, makes
    `-p` envs with a python that logs its path to `python.log`, lists the spec with
    pkgb at `pkgb_version`, and reports `pkgs_dirs` as an empty cache then the full
    one. The shim refuses a `--file` that does not exist, as conda does, and an
    explicit spec named `spec.txt` or `requirements.txt`, as conda 26.3.0 to 26.10.0
    do. Return the home, the spec, named `spec_name`, and the full cache."""
    home, shim, log = tmp_path / "home", tmp_path / "shim", tmp_path / "conda.log"
    (home / ".conda").mkdir(parents=True)
    shim.mkdir()
    python = shim / "python"
    python.write_text(
        f'#!/bin/sh\necho "$0" >> {tmp_path / "python.log"}\nexec {sys.executable} "$@"\n'
    )
    python.chmod(0o755)
    (tmp_path / "empty").mkdir()
    (home / ".conda" / "environments.txt").write_bytes(b"/sentinel/env\n")
    spec, source = tmp_path / spec_name, tmp_path / "source"
    lines = [
        f"https://repo.invalid/noarch/{n}-{v}-{b}{ext}#0"
        for n, v, b, ext in CONDA_DISTS
    ]
    spec.write_text("\n".join(["# platform: linux-64", "@EXPLICIT", *lines]) + "\n")
    for n, v, b, ext in CONDA_DISTS:
        (source / f"{n}-{v}-{b}" / "info").mkdir(parents=True)
        (source / f"{n}-{v}-{b}{ext}").touch()
    listed = [
        {"name": n, "version": v, "build_string": b} for n, v, b, _ in CONDA_DISTS
    ]
    listed[1]["version"] = pkgb_version
    info = {"pkgs_dirs": [str(tmp_path / "empty"), str(source)]}
    conda = shim / "conda"
    conda.write_text(
        "#!/bin/sh\n"
        f'echo "$HOME|$CONDARC|$CONDA_PKGS_DIRS|$*" >> {log}\n'
        f"[ \"$1\" = info ] && echo '{json.dumps(info)}' && exit 0\n"
        'if [ "$1" = create ]; then\n'
        "  previous=\n"
        '  for arg in "$@"; do\n'
        '    if [ "$previous" = --file ]; then\n'
        '      if [ ! -e "$arg" ]; then\n'
        "        printf \"EnvironmentFileNotFound: '%s' file not found\\n\""
        ' "$arg" >&2\n'
        "        exit 1\n"
        "      fi\n"
        '      case "${arg##*/}" in\n'
        "        spec.txt|requirements.txt)\n"
        "          if grep -qs '^[[:space:]]*@EXPLICIT[[:space:]]*$' -- \"$arg\"; then\n"
        '            printf "PluginError: Failed to parse environment specification'
        ' from file: %s is an explicit file.\\n" "$arg" >&2\n'
        "            exit 1\n"
        "          fi\n"
        "          ;;\n"
        "      esac\n"
        "    fi\n"
        "    previous=$arg\n"
        "  done\n"
        "fi\n"
        '[ -d "$CONDA_PKGS_DIRS/pkgb-2.1-py_1/info" ] || exit 9\n'
        f"[ \"$1\" = list ] && echo '{json.dumps(listed)}'\n"
        "while [ $# -gt 0 ]; do\n"
        '  if [ "$1" = -p ] && [ ! -e "$2" ]; then\n'
        f'    mkdir -p "$2/bin" && ln -s {python} "$2/bin/python"\n'
        "  fi\n"
        "  shift\n"
        "done\n"
    )
    conda.chmod(0o755)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{shim}{os.pathsep}{os.environ['PATH']}")
    return home, spec, source


def test_conda_isolated_from_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, spec, _ = conda_shim(tmp_path, monkeypatch)

    params = {"spec": str(spec), "source_pkgs": None, "events": 2}
    code, record = run(tmp_path, "workflow.conda", params)

    assert (code, record["status"]) == (0, "ok")
    phases = [(p["name"], p["ops"], p["bytes"]) for p in record["phases"]]
    assert phases == [("install", 2, 0), ("clone", 2, 0), ("import", 2, 0)]
    probe, info, *calls = (tmp_path / "conda.log").read_text().splitlines()
    # The node facts' version probe runs with HOME at /dev/null, and only the info
    # call that resolves the null source sees the user's HOME.
    assert (probe.split("|")[0], probe.split("|")[-1]) == ("/dev/null", "--version")
    assert (info.split("|")[0], info.split("|")[-1]) == (str(home), "info --json")
    # Two installs, two clones, and conda list on each env and clone in verify.
    assert len(calls) == 8
    assert all(c.split("|")[0].endswith("/conda-home") for c in calls)
    assert all("--offline" in c for c in calls if "create" in c)
    assert sorted(os.listdir(home)) == [".conda"]
    assert (home / ".conda" / "environments.txt").read_bytes() == b"/sentinel/env\n"


@pytest.mark.parametrize(
    "spec_name", ["spec.txt", "requirements.txt", "explicit.txt", "my-env.txt"]
)
def test_conda_runs_a_spec_of_any_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spec_name: str
) -> None:
    """The run passes with any spec filename when conda picks the format of
    `--file` by filename first."""
    _, spec, source = conda_shim(tmp_path, monkeypatch, spec_name=spec_name)

    params = {"spec": str(spec), "source_pkgs": str(source), "events": 1}
    code, record = run(tmp_path, "workflow.conda", params)

    assert (
        code,
        record["status"],
        record["error"],
        [(phase["name"], phase["ops"]) for phase in record["phases"]],
    ) == (0, "ok", None, [("install", 1), ("clone", 1), ("import", 1)])


def test_conda_install_reads_a_copy_named_explicit_txt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Install reads a copy named `explicit.txt` in the rank's directory.
    The copy holds the spec's text."""
    _, spec, source = conda_shim(tmp_path, monkeypatch, spec_name="my-env.txt")

    params = {"spec": str(spec), "source_pkgs": str(source), "events": 1, "keep": True}
    code, record = run(tmp_path, "workflow.conda", params)

    assert (code, record["status"]) == (0, "ok")
    root = run_dir(tmp_path, record)
    [argv] = [
        line.rsplit("|", 1)[-1]
        for line in (tmp_path / "conda.log").read_text().splitlines()
        if "--file" in line
    ]
    assert argv == (
        f"create --offline --quiet --yes -p {root}/rank0/env0 --file {root}/rank0/explicit.txt"
    )
    assert (root / "rank0" / "explicit.txt").read_text() == spec.read_text()


def test_conda_every_rank_imports_rank0_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, spec, source = conda_shim(tmp_path, monkeypatch)
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    argv = [sys.executable, "-m", "prism_bench", "launch", "--ranks", "2", "--"]
    argv += [sys.executable, "-m", "prism_bench", "run", "workflow.conda"]
    argv += ["--target", str(target), "--out", str(out), "--set", f"spec={spec}"]
    argv += ["--set", f"source_pkgs={source}", "--set", "events=2"]

    proc = subprocess.run(argv, check=False, capture_output=True, timeout=HANG_S)

    assert proc.returncode == 0, proc.stderr
    [path] = out.glob("*.json")
    env = run_dir(tmp_path, json.loads(path.read_text())) / "rank0" / "env0"
    imports = (tmp_path / "python.log").read_text().splitlines()
    assert imports == [f"{env}/bin/python"] * 4


def test_env_import_two_ranks(tmp_path: Path) -> None:
    """Two ranks import every module of `env-venv@1`, which rank 0 builds once,
    and each op prints the module count and `EDIT_SLOT` sum the environment
    holds, so verify passes."""
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    argv = [sys.executable, "-m", "prism_bench", "launch", "--ranks", "2", "--"]
    argv += [sys.executable, "-m", "prism_bench", "run", "workflow.python_import"]
    argv += ["--target", str(target), "--out", str(out), "--set", "env_profile=venv"]
    argv += ["--set", "extra_path_entries=2", "--set", "events=2", "--set", "keep=true"]

    proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)

    assert proc.returncode == 0, proc.stderr
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert (record["status"], record["phases"][0]["ops"]) == ("ok", 4)
    envs = run_dir(tmp_path, record) / "envs"
    assert sorted(os.listdir(envs)) == ["env0", "env0.manifest.json"]


@pytest.mark.parametrize(
    ("drop", "pkgb_version", "expected", "message"),
    [
        pytest.param(
            "pkgb-2.1-py_1.tar.bz2",
            "2.1",
            (3, "skipped", "missing_dependency"),
            "conda package pkgb-2.1-py_1.tar.bz2 is missing",
            id="missing-package",
        ),
        pytest.param(
            None,
            "2.2",
            (4, "failed", "verify_mismatch"),
            "rank0/env0 lacks spec package pkgb-2.1-py_1",
            id="verify-mismatch",
        ),
    ],
)
def test_conda_failure_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    drop: str | None,
    pkgb_version: str,
    expected: tuple[int, str, str],
    message: str,
) -> None:
    _, spec, source = conda_shim(tmp_path, monkeypatch, pkgb_version)
    if drop is not None:
        (source / drop).unlink()

    params = {"spec": str(spec), "source_pkgs": str(source), "events": 1}
    code, record = run(tmp_path, "workflow.conda", params)

    assert (code, record["status"], record["error"]["kind"]) == expected
    assert message in record["error"]["message"]
