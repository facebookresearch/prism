# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Write and flush stdout, and redirect it to the null device after a failure."""

import errno
import io
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager

from prism_bench.errors import StdoutClosed, StdoutError


def out(text: str = "", *, end: str = "\n", flush: bool = False) -> None:
    """Write text to stdout and flush if requested.

    Raise `StdoutClosed` on EPIPE and `StdoutError` on other IO errors.
    """
    try:
        sys.stdout.write(text + end)
    except OSError as err:
        if err.errno == errno.EPIPE:
            raise StdoutClosed from err
        raise StdoutError(*err.args) from err
    if flush:
        flush_out()


def flush_out() -> None:
    """Flush stdout. Raise `StdoutClosed` on EPIPE and `StdoutError` on other IO errors."""
    try:
        sys.stdout.flush()
    except OSError as err:
        if err.errno == errno.EPIPE:
            raise StdoutClosed from err
        raise StdoutError(*err.args) from err


def discard_stdout() -> None:
    """Point stdout's fd at the null device."""
    try:
        fd = sys.stdout.fileno()
    except (AttributeError, io.UnsupportedOperation):
        pass
    else:
        # Python flushes stdout again at interpreter shutdown (sys.exit).
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, fd)
        finally:
            os.close(devnull)


def cannot_write(err: OSError) -> str:
    """Format a stdout failure with its reason and errno when available."""
    message = "cannot write stdout"
    reason = err.strerror or str(err)
    if reason:
        message += f": {reason}"
    if err.errno is not None:
        message += f" ({errno.errorcode.get(err.errno, str(err.errno))})"
    return message


def end_stdout(err: OSError | None = None) -> None:
    """Discard stdout and report the write error, or a closed pipe, on stderr."""
    discard_stdout()
    if err is None:
        sys.stderr.write("prism: stdout closed\n")
    else:
        sys.stderr.write(f"prism: {cannot_write(err)}\n")


@contextmanager
def keep_code(code: int) -> Iterator[None]:
    """End stdout if a write fails after a nonzero exit code is decided.

    With code 0, propagate `StdoutClosed` or `OSError`. Render text before
    entering the block so only stdout writes can fail here.
    """
    try:
        yield
    except StdoutClosed:
        if code == 0:
            raise
        end_stdout()
    except OSError as err:
        if code == 0:
            raise
        end_stdout(err)
