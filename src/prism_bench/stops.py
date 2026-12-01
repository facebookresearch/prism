# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`held_stops`, which holds SIGINT, SIGTERM, and SIGHUP while PRISM starts a child
in a new session, so a stop that lands during the start still reaches the code that
kills the child."""

from __future__ import annotations

import contextlib
import signal
import threading
from collections.abc import Callable, Iterator
from types import FrameType
from typing import Any

_STOPS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


class Stopped(BaseException):
    """A stop signal at its default action, raised inside a `held_stops` block once
    the block released it."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


def _raise_stopped(signum: int, frame: FrameType | None) -> None:
    raise Stopped(signum)


@contextlib.contextmanager
def held_stops() -> Iterator[Callable[[], None]]:
    """Hold each stop signal in the block until it calls the yielded `release`.

    From the release on, and at once for a signal held before it, a signal runs the
    handler it had before the block, such as `KeyboardInterrupt` for SIGINT, or
    raises `Stopped` where it had the default action. A `Stopped` that leaves the
    block ends the process by its signal, as the default action would. A signal
    still held when the block ends, as when the spawn itself raised, is delivered
    then. A signal ignored before the block stays ignored. Holding keeps a handler
    from raising inside `subprocess.Popen` after the fork, where the exception would
    lose the only handle to the child (CPython Lib/subprocess.py `_execute_child`).
    Only in the main thread, since a handler is per process."""
    before: dict[signal.Signals, Callable[[int, FrameType | None], Any] | int] = {}
    if threading.current_thread() is threading.main_thread():
        for sig in _STOPS:
            handler = signal.getsignal(sig)
            # An ignored signal stays unheld, because exec keeps an ignored signal
            # ignored but resets a caught one to its default (POSIX execve). A child
            # forked while it was held would no longer ignore it.
            if handler is signal.SIG_DFL or callable(handler):
                before[sig] = handler
    held: list[int] = []

    def release() -> None:
        for sig, handler in before.items():
            signal.signal(sig, _raise_stopped if handler is signal.SIG_DFL else handler)
        if held:
            signal.raise_signal(held.pop(0))

    for sig in before:
        signal.signal(sig, lambda signum, frame: held.append(signum))
    try:
        yield release
    except Stopped as stopped:
        signal.signal(stopped.signum, signal.SIG_DFL)
        signal.raise_signal(stopped.signum)
        raise
    finally:
        for sig, handler in before.items():
            signal.signal(sig, handler)
        if held:
            signal.raise_signal(held[0])
