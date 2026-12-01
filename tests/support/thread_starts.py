# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Thread starts that wait for the new thread's trace install, on CPython 3.10 and
3.11. There `_PyEval_SetTrace` (Python/ceval.c) keeps one process-wide flag while it
runs the `sys.settrace` audit hooks, and a second thread that installs a trace
function meanwhile gets RuntimeError and dies before `run`. Under coverage every new
thread installs twice: `Thread._bootstrap_inner` calls `sys.settrace` before `run`,
and coverage calls it again and starts its C tracer on the thread's first call event.
Walking the audit hooks allocates a GC-tracked iterator even when no hook runs Python
code, and in CI a collection there ran finalizers that gave up the GIL (inferred).
Holding every start until its thread has installed keeps two installs from
overlapping, whatever gives up the GIL inside one. CPython 3.12 has no such flag."""

import os
import sys
import threading
import time

from support.ranks import HANG_S

_patched = False


def wait_for_trace_installs() -> None:
    """On Python before 3.12, replace `Thread.start`, once, with a start that, while
    `threading.settrace` has set a trace function, starts one thread at a time under
    a lock and returns once the new thread has entered its `run`, or has ended.
    `Thread._bootstrap_inner` installs the trace function before it calls `run`, and
    coverage installs its tracer on that call, so both installs have ended by then.
    It raises `AssertionError` when the thread has done neither after `HANG_S`
    seconds. A start with no trace function set takes no lock. A fork takes none
    either, since a fork that waited for the start lock could deadlock against a
    thread that starts a thread while it holds another at-fork lock, as
    `ThreadPoolExecutor.submit` does, and the child gets a new lock."""
    global _patched
    if sys.version_info >= (3, 12) or _patched:
        return
    original_start = threading.Thread.start
    lock = threading.Lock()

    def reset_lock() -> None:
        nonlocal lock
        lock = threading.Lock()

    def start(self: threading.Thread) -> None:
        if threading.gettrace() is None:
            original_start(self)
            return
        with lock:
            installed = threading.Event()
            run = self.run

            def run_after_install() -> None:
                installed.set()
                run()

            self.run = run_after_install  # type: ignore[method-assign]
            original_start(self)
            deadline = time.monotonic() + HANG_S
            while not installed.is_set() and self.is_alive():
                remaining = deadline - time.monotonic()
                assert remaining > 0, f"{self.name} did not install its trace"
                installed.wait(min(0.01, remaining))

    os.register_at_fork(after_in_child=reset_lock)
    threading.Thread.start = start  # type: ignore[method-assign]
    _patched = True
