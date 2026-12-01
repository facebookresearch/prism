# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Threads started back to back install their trace functions one at a time on Python
3.10 and 3.11."""

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING

import pytest
from support.ranks import HANG_S

from prism_bench.scenarios.child import run_child
from prism_bench.storage.cache import pmap

if TYPE_CHECKING:
    from _typeshed import TraceFunction

pytestmark = pytest.mark.skipif(
    sys.version_info >= (3, 12), reason="Python 3.12 allows overlapping installs"
)


def _start_threads() -> None:
    finished: list[int] = []
    threads = [threading.Thread(target=finished.append, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(HANG_S)
    assert sorted(finished) == [0, 1]


def _map_in_threads() -> None:
    def step(i: int) -> int:
        if i == 0 or i >= 64:
            time.sleep(0.2)
        return i + 1

    assert pmap(step, range(68)) == list(range(1, 69))


def _start_readers() -> None:
    run = run_child(["sh", "-c", "echo out; echo err >&2"], {"PATH": os.defpath})
    assert (run.code, run.stdout, run.stderr) == (0, b"out\n", b"err\n")


@pytest.mark.parametrize(
    "start",
    [_start_threads, _map_in_threads, _start_readers],
    ids=["thread", "pmap", "run_child"],
)
def test_thread_trace_installs_do_not_overlap(
    monkeypatch: pytest.MonkeyPatch, start: Callable[[], None]
) -> None:
    """Threads started back to back, by plain `Thread.start` calls, by a pmap pool,
    or as a child's two pipe readers, each give up the GIL while they install their
    trace function. No install starts before the one before it has ended, and the
    starter's result is right."""
    events: list[tuple[str, str]] = []
    real_settrace = sys.settrace

    def settrace(trace: "TraceFunction | None") -> None:
        name = threading.current_thread().name
        events.append(("enter", name))
        time.sleep(0.05)
        events.append(("exit", name))
        real_settrace(trace)

    monkeypatch.setattr(threading, "_trace_hook", lambda *args: None)
    monkeypatch.setattr(sys, "settrace", settrace)
    start()

    assert len({name for _, name in events}) >= 2, events
    for enter, exit_ in zip(events[::2], events[1::2], strict=True):
        assert (enter[0], exit_) == ("enter", ("exit", enter[1])), events


@pytest.fixture
def slow_trace_install(monkeypatch: pytest.MonkeyPatch) -> Iterator[threading.Event]:
    """A thread inside a traced start, whose new thread, `inner`, holds its trace
    install open for 1 s. Yields the event that the end of that install sets."""
    inside, inner_done = threading.Event(), threading.Event()

    def hook(*_args: object) -> None:
        if threading.current_thread().name == "inner" and not inside.is_set():
            inside.set()
            time.sleep(1)
            inner_done.set()

    def start_inner() -> None:
        inner = threading.Thread(name="inner")
        inner.start()
        inner.join(HANG_S)

    monkeypatch.setattr(threading, "_trace_hook", hook)
    starter = threading.Thread(target=start_inner)
    starter.start()
    try:
        assert inside.wait(HANG_S), "the inner thread never began installing its trace"
        yield inner_done
    finally:
        starter.join(HANG_S)


@pytest.mark.usefixtures("slow_trace_install")
def test_a_fork_during_a_start_leaves_the_child_free_to_start_threads() -> None:
    """A child forked while another thread is inside a traced start starts and joins
    a thread within 10 s."""
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            thread = threading.Thread()
            thread.start()
            thread.join()
            code = 0
        finally:
            os._exit(code)

    status = None
    deadline = time.monotonic() + 10
    try:
        while time.monotonic() < deadline:
            waited, result = os.waitpid(pid, os.WNOHANG)
            if waited == pid:
                status = result
                break
            time.sleep(0.01)
    finally:
        if status is None:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
    assert status is not None, "the forked child did not start a thread within 10 s"
    assert os.waitstatus_to_exitcode(status) == 0


def test_a_fork_never_deadlocks_against_a_pool_start() -> None:
    """Forks from one thread finish while another starts pool workers under a trace
    function, as `ThreadPoolExecutor.submit` does while it holds the lock that
    concurrent.futures takes at a fork."""
    script = dedent("""
        import os
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from support.thread_starts import wait_for_trace_installs

        wait_for_trace_installs()
        threading.settrace(lambda *args: None)
        stop = threading.Event()

        def submit():
            while not stop.is_set():
                with ThreadPoolExecutor(1) as pool:
                    pool.submit(lambda: None)

        submitter = threading.Thread(target=submit, daemon=True)
        submitter.start()
        for _ in range(300):
            pid = os.fork()
            if pid == 0:
                os._exit(0)
            os.waitpid(pid, 0)
        stop.set()
        submitter.join()
        """)
    root = Path(__file__).resolve().parents[2]
    pythonpath = os.pathsep.join(str(root / name) for name in ("src", "tests", "tools"))
    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONPATH": pythonpath},
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("fork deadlocked against a thread pool start", pytrace=False)
    assert result.returncode == 0, result.stderr


def test_a_start_without_a_trace_function_never_waits_for_the_start_lock(
    monkeypatch: pytest.MonkeyPatch, slow_trace_install: threading.Event
) -> None:
    """With no trace function set, a start returns while another thread's traced
    start still holds the lock."""
    monkeypatch.setattr(threading, "_trace_hook", None)
    thread = threading.Thread()
    thread.start()
    inner_finished = slow_trace_install.is_set()
    thread.join(HANG_S)
    assert not inner_finished, "the plain start waited for the trace install"
