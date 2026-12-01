# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`default_stops`, the `preexec_fn` that starts a command with the default action
of SIGINT, SIGTERM, and SIGHUP. A child inherits an ignored signal across exec, a
shell ignores SIGINT in a background job, and `nohup` ignores SIGHUP, so a test of
how a process ends by a stop signal starts it with this hook, however the suite
itself was started. The forked child sets each action with sigaction(2) before it
execs the command, and POSIX keeps a default action across exec, so the hook needs
no tool on PATH and works the same on Linux and macOS."""

import signal

STOPS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def default_stops() -> None:
    """Set the default action of every signal in `STOPS`, in the forked child,
    before it execs. It takes no lock."""
    for sig in STOPS:
        signal.signal(sig, signal.SIG_DFL)
