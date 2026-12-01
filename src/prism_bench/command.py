# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`run_bounded`, which runs a local command such as a probe or a site hook with one
bound on its whole wait, its exit after a kill included."""

from __future__ import annotations

import contextlib
import subprocess
from collections.abc import Mapping, Sequence

# A SIGKILLed child exits at once unless it is stuck in the kernel, so the reap
# after the kill waits this long.
REAP_S = 5.0


def run_bounded(
    argv: Sequence[str],
    timeout_s: float,
    *,
    stdout: int = subprocess.PIPE,
    stderr: int | None = subprocess.PIPE,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[bytes] | None:
    """Run `argv` without a shell, with stdin from /dev/null and the environment
    `env`, this process's when None, and return it once it exits, with its output
    when `stdout` or `stderr` is a pipe. A child still running `timeout_s` later
    gets SIGKILL and None returns once it is reaped, or `REAP_S` later with the
    child left, so the call takes at most `timeout_s` plus `REAP_S`. Any other
    exception out of the wait kills the child before it propagates. Raises
    `OSError` when `argv` cannot start."""
    # subprocess.run with a timeout kills the child, then waits for it without a
    # bound (CPython Lib/subprocess.py), so a child stuck in the kernel holds it.
    proc = subprocess.Popen(
        list(argv), stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, env=env
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.communicate(timeout=REAP_S)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()
        return None
    except BaseException:
        proc.kill()
        raise
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)
