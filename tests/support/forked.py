# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`in_fork`, which runs a function in a child forked from the calling thread and
returns what it returned, so `tracemalloc` in the child traces that function
alone, with no other thread of the test process allocating beside it. It has no
tie to the `forked` fixture of tests/conftest.py, which lists the workers that
`Workers.start` forks."""

import marshal
import os
import select
import signal
from collections.abc import Callable
from typing import Any

from support.ranks import HANG_S


def in_fork(fn: Callable[[], Any]) -> Any:
    """Run `fn` in a child forked from this thread and return what it returned,
    sent back by `marshal`, so it is built of numbers, strings, bytes, and
    tuples, lists, and dicts of them. Raises `AssertionError` with the child's
    error when `fn` raised, with its wait status when it died before it
    answered, or after killing it when it gave no answer within `HANG_S`, which
    only a hung child reaches."""
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read)
        try:
            try:
                answer = marshal.dumps((True, fn()))
            except BaseException as err:  # noqa: BLE001, the parent raises it
                answer = marshal.dumps((False, f"{type(err).__name__}: {err}"))
            with os.fdopen(write, "wb") as out:
                out.write(answer)
        finally:
            os._exit(0)
    os.close(write)
    # The child writes its whole answer at once and exits, so once the pipe is
    # readable the read below ends at the child's exit.
    if not select.select([read], [], [], HANG_S)[0]:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        os.close(read)
        raise AssertionError(f"the forked child gave no answer in {HANG_S} s")
    with os.fdopen(read, "rb") as got:
        answer = got.read()
    _, status = os.waitpid(pid, 0)
    if not answer:
        raise AssertionError(f"the forked child ended with status {status}")
    ok, value = marshal.loads(answer)
    if not ok:
        raise AssertionError(f"in the forked child: {value}")
    return value
