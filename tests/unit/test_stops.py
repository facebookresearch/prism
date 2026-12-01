# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`held_stops` through `run_step` and the workflow scenarios'
`run_child`: a stop signal that lands while the child starts still kills the
child's process group, a held signal outlives a failed start, and an ignored signal
stays ignored. Each case runs in a new Python, since a signal ends that process."""

import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from support.ranks import HANG_S
from support.signals import default_stops

SIGNAL_IN_SPAWN = """
import os, signal, subprocess, sys, time
from pathlib import Path

entry, sig, when, wrapper = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
pidfile = Path(wrapper).with_name("pid")


class Popen(subprocess.Popen):
    def __init__(self, *args, **kwargs):
        if when == "before":
            signal.raise_signal(sig)
        super().__init__(*args, **kwargs)
        while not pidfile.exists() or not pidfile.read_text():
            time.sleep(0.01)
        if when == "after":
            signal.raise_signal(sig)


subprocess.Popen = Popen
if entry == "remote":
    from prism_bench.remote.exec import run_step
    from prism_bench.sites.profile import CommandAccess

    step = "echo '@@prism@@ begin'; echo ok; echo '@@prism@@ end 0'"
    access = CommandAccess(via="command", exec=[wrapper])
    print(run_step(access, "t", step, [], 600).lines)
else:
    from prism_bench.scenarios.child import run_child

    print(run_child([wrapper], os.environ).stdout)
"""
ENTRIES = pytest.mark.parametrize("entry", ["remote", "workflow"])


def signal_in_spawn(
    entry: str, sig: signal.Signals, when: str, wrapper: Path, *prefix: str
) -> subprocess.CompletedProcess[str]:
    """Run, through `prefix`, a new Python that starts `wrapper` through `entry`
    with a `subprocess.Popen` that raises `sig` before the fork, or after it once
    the child wrote its pid, and return how that Python ended. It starts with the
    default action of every stop signal (`default_stops`), which `prefix` may
    change."""
    return subprocess.run(
        [*prefix, sys.executable, "-c", SIGNAL_IN_SPAWN]
        + [entry, str(int(sig)), when, str(wrapper)],
        check=False,
        preexec_fn=default_stops,
        capture_output=True,
        text=True,
        timeout=HANG_S,
    )


def write_wrapper(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\necho $$ > {path.with_name('pid')}\n{body}\n")
    path.chmod(0o755)
    return path


@ENTRIES
@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize(
    "sig",
    [signal.SIGINT, signal.SIGTERM, signal.SIGHUP],
    ids=["INT", "TERM", "HUP"],
)
def test_signal_in_spawn_kills_group(
    entry: str, sig: signal.Signals, when: str, tmp_path: Path
) -> None:
    """A stop signal that lands while `subprocess.Popen` runs, before or after the
    fork, still kills the child's whole process group, and the process still ends
    by that signal."""
    wrapper = write_wrapper(tmp_path / "child", "sleep 600 &\nexec sleep 600")
    pidfile = tmp_path / "pid"
    try:
        assert signal_in_spawn(entry, sig, when, wrapper).returncode == -sig
        # A killed member that left the group's leader is a zombie until init reaps
        # it, and kill(2) still finds a zombie, so poll rather than check once.
        deadline = time.monotonic() + HANG_S
        with pytest.raises(ProcessLookupError):
            while time.monotonic() < deadline:
                os.killpg(int(pidfile.read_text()), 0)
                time.sleep(0.02)
    finally:
        if pidfile.exists():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(int(pidfile.read_text()), signal.SIGKILL)


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["INT", "TERM"])
def test_signal_held_through_failed_spawn(sig: signal.Signals, tmp_path: Path) -> None:
    """A signal held while the child fails to start still ends the process, instead
    of the start's `missing_dependency` error taking its place."""
    proc = signal_in_spawn("remote", sig, "before", tmp_path / "missing")
    assert proc.returncode == -sig


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["INT", "TERM"])
def test_ignored_signal_stays_ignored(sig: signal.Signals, tmp_path: Path) -> None:
    """A signal that the process ignored when it started, as `nohup` and a shell's
    background jobs arrange, stays ignored in it and in the child, which sends the
    signal to itself, so the step ends with its lines."""
    name = sig.name.removeprefix("SIG")
    wrapper = write_wrapper(tmp_path / "child", f'kill -s {name} $$\nexec "$@"')
    ignore = ["sh", "-c", f'trap "" {name}; exec "$@"', "sh"]
    proc = signal_in_spawn("remote", sig, "after", wrapper, *ignore)
    assert (proc.returncode, proc.stdout) == (0, "['ok']\n")
