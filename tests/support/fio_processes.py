# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Find and clean up live processes marked by a fio test."""

import os
import signal
from contextlib import suppress
from pathlib import Path


def live_fio_processes(marker: bytes) -> list[int]:
    """Return the live pids that inherited the test's environment marker."""
    pids = []
    for proc in Path("/proc").iterdir():
        if proc.name.isdecimal():
            with suppress(OSError):
                if marker in (proc / "environ").read_bytes().split(b"\0"):
                    pids.append(int(proc.name))
    return pids


def kill_live_fio_processes(marker: bytes) -> None:
    """Send SIGKILL to the live processes that inherited the marker."""
    for pid in live_fio_processes(marker):
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
