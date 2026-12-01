# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""No job of the fake slurm in `tests/support/fakeslurm` outlives the test that left
it pending."""

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
FAKESLURM = ROOT / "tests" / "support" / "fakeslurm"

# The first test ends with the hold file and a pending job, and the second, which
# runs after the first one's teardown, finds that job ended and never run.
INNER = """
import os
import subprocess
import time
from pathlib import Path

FAKE = Path(os.environ["INNER_FAKE"])


def _live():
    ps = ["ps", "-A", "-ww", "-o", "args="]
    out = subprocess.run(ps, capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if f"__job {FAKE / 'state'} " in line]


def test_1_ends_with_a_held_job(monkeypatch):
    (FAKE / "state").mkdir(parents=True)
    (FAKE / "state" / "hold").touch()
    monkeypatch.setenv("FAKE", str(FAKE))
    (FAKE / "job.sh").write_text(f"echo ran >{FAKE / 'ran'}\\n")
    subprocess.run(["sbatch", str(FAKE / "job.sh")], check=True)
    assert _live()


def test_2_finds_it_ended():
    deadline = time.monotonic() + 5
    while _live() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert (_live(), (FAKE / "ran").exists()) == ([], False)
"""


def _held(state: Path) -> list[int]:
    """Return the pids of the live fake sbatch processes of the jobs of `state`."""
    ps = ["ps", "-A", "-ww", "-o", "pid=", "-o", "args="]
    out = subprocess.run(ps, capture_output=True, text=True, check=True).stdout
    rows = [line.split(None, 1) for line in out.splitlines()]
    return [int(row[0]) for row in rows if f"__job {state} " in row[-1]]


DELAY_EXEC = r"""#define _GNU_SOURCE
#include <dlfcn.h>
#include <string.h>
#include <unistd.h>

typedef int (*execve_fn)(const char *, char *const[], char *const[]);

int execve(const char *path, char *const argv[], char *const envp[]) {
    execve_fn real = (execve_fn)dlsym(RTLD_NEXT, "execve");
    for (int i = 0; argv[i]; i++)
        if (strcmp(argv[i], "__job") == 0) {
            usleep(1000000);
            break;
        }
    return real(path, argv, envp);
}
"""
"""The process that the fake sbatch forks shows in `ps` with sbatch's args until it
execs. This execve delays that exec, as a loaded host can."""


def test_a_test_that_ends_with_a_held_job_leaves_no_fake_job_running(
    tmp_path: Path,
) -> None:
    """A test that ends with the hold file and a pending fake job, in a pytest session
    that loads this suite's conftest, leaves no live fake sbatch process once its
    teardown has run, and the job never runs. It runs in the integration step,
    because its inner pytest session takes more than 2 s."""
    fake = tmp_path / "fake"
    (tmp_path / "test_inner.py").write_text(INNER)
    path = os.pathsep.join(
        [str(ROOT / "tests"), str(ROOT / "tools"), os.environ.get("PYTHONPATH", "")]
    )
    env = {
        **os.environ,
        "INNER_FAKE": str(fake),
        "PATH": f"{FAKESLURM}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": path,
    }
    argv = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    argv += ["-p", "conftest", "--basetemp", str(tmp_path / "inner")]
    try:
        inner = subprocess.run(
            [*argv, str(tmp_path / "test_inner.py")],
            check=False,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert inner.returncode == 0, inner.stdout[-2000:]
    finally:
        for pid in _held(fake / "state"):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def test_a_held_job_ends_once_its_session_has_exited(tmp_path: Path) -> None:
    """A held fake job whose entry stays ends without running once the process that
    `FAKE_OWNER` names has exited, as when a session dies before any teardown."""
    state = tmp_path / "fake" / "state"
    state.mkdir(parents=True)
    (state / "hold").touch()
    (tmp_path / "job.sh").write_text(f"echo ran >{tmp_path / 'ran'}\n")
    owner = subprocess.Popen(["sleep", "60"])
    env = {
        **os.environ,
        "FAKE": str(tmp_path / "fake"),
        "FAKE_OWNER": str(owner.pid),
        "PATH": f"{FAKESLURM}{os.pathsep}{os.environ['PATH']}",
    }
    try:
        sbatch = ["sbatch", str(tmp_path / "job.sh")]
        subprocess.run(sbatch, env=env, check=True, capture_output=True)
        held = bool(_held(state))
        owner.kill()
        owner.wait()
        deadline = time.monotonic() + 5
        while _held(state) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert (
            held,
            _held(state),
            (tmp_path / "ran").exists(),
            (state / "jobs" / "1001").exists(),
        ) == (True, [], False, True)
    finally:
        owner.kill()
        owner.wait()
        for pid in _held(state):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("cc") is None,
    reason="needs Linux and cc",
)
def test_sbatch_returns_once_its_job_process_shows_the_job(tmp_path: Path) -> None:
    source = tmp_path / "delay_exec.c"
    source.write_text(DELAY_EXEC)
    library = tmp_path / "delay_exec.so"
    cc = ["cc", "-shared", "-fPIC", "-o", str(library), str(source), "-ldl"]
    subprocess.run(cc, check=True)
    state = tmp_path / "fake" / "state"
    state.mkdir(parents=True)
    (state / "hold").touch()
    (tmp_path / "job.sh").write_text(f"echo ran >{tmp_path / 'ran'}\n")
    env = {
        **os.environ,
        "FAKE": str(tmp_path / "fake"),
        "LD_PRELOAD": str(library),
        "PATH": f"{FAKESLURM}{os.pathsep}{os.environ['PATH']}",
    }
    try:
        sbatch = ["sbatch", str(tmp_path / "job.sh")]
        subprocess.run(sbatch, env=env, check=True, capture_output=True)
        assert _held(state) != []
    finally:
        (state / "jobs" / "1001").unlink(missing_ok=True)
        for pid in _held(state):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
