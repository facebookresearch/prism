# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`fail_on_call`, which makes one call of a verify's read helper raise one of
the `LATER` errors: the `ScenarioError` that `classify` raises for an EMFILE or
ENFILE of the open, an `OSError` EIO the helper raises itself, or a
`RuntimeError` that stands for a bug, or return the `Fault` of an EIO read in
place of raising, with `later_words`, the words each raised error leaves in the
run's error, and `fail_after_phase`, which fails a phase after its reads."""

import errno
import os
from collections.abc import Callable
from typing import Any, NoReturn

import pytest

from prism_bench.scenarios.base import RunContext
from prism_bench.storage.faults import Fault, classify
from prism_bench.storage.posix import IoError

LATER = ["EMFILE", "ENFILE", "EIO", "bug"]

EMFILE_WORDS = (
    "raised EMFILE: the client ran out of file descriptors, a client limit and not "
    "a storage error; raise RLIMIT_NOFILE or fs.file-max"
)
"""The words that follow `open of <path>` in the error of the EMFILE that
`later_error` raises for a read of `<path>`."""


def later_error(kind: str, path: str) -> NoReturn:
    """Raise the `kind` error of `LATER` for a read of `path`."""
    if kind in ("EMFILE", "ENFILE"):
        code = getattr(errno, kind)
        classify(OSError(code, os.strerror(code), path), "open", path)
        raise AssertionError(f"classify returned on {kind}")
    if kind == "EIO":
        raise OSError(errno.EIO, os.strerror(errno.EIO), path)
    raise RuntimeError(f"bug while reading {path}")


def later_words(kind: str, path: str) -> str:
    """Return the words of the `kind` error of `LATER` for `path` as a note of the
    run's error words it: `also failed, <kind>: <words>`."""
    if kind in ("EMFILE", "ENFILE"):
        return f"also failed, scenario_error: open of {path} raised {kind}: the client"
    if kind == "EIO":
        return f"also failed, scenario_error: [Errno 5] Input/output error: '{path}'"
    return f"also failed, scenario_error: bug while reading {path}"


def fail_on_call(
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    name: str,
    n: int,
    kind: str,
    match: Callable[[str], bool] = lambda _: True,
) -> list[str]:
    """Wrap `owner.name`, a read helper whose first argument is a path and which
    returns what it read and the `Fault` of its close, until the test ends, so
    that its `n`th call on a path that `match` accepts raises the `kind` error of
    `LATER` in place of the read, or with `kind` "fault" returns the `Fault` of a
    read that met EIO. Return the list of the paths of those calls, the failed
    one last when it was reached."""
    real = getattr(owner, name)
    paths: list[str] = []

    def wrapped(path: Any, *args: Any, **kwargs: Any) -> Any:
        if match(str(path)):
            paths.append(str(path))
            if len(paths) == n and kind == "fault":
                return Fault("read", "EIO", str(path)), None
            if len(paths) == n:
                later_error(kind, str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(owner, name, wrapped)
    return paths


AFTER_PHASE = "; rank 0 also failed, io_error: EIO planted after the phase"
"""What the error of a run whose phase `fail_after_phase` failed holds after a
witnessed violation."""


def fail_after_phase(
    monkeypatch: pytest.MonkeyPatch, cls: type[Any], phase: str
) -> None:
    """Make rank 0's phase `phase` of scenario class `cls` end with an `IoError`
    (kind `io_error`) after the scenario's own deferred work, which judges the
    phase's reads, so every rank agrees that the phase failed and no verify
    runs."""
    real = cls.run_phase

    def run_phase(self: Any, spec: Any, ctx: RunContext, *rest: Any) -> None:
        real(self, spec, ctx, *rest)
        if spec.name == phase and ctx.rank.rank == 0:
            ctx.defer_call(_planted_eio)

    monkeypatch.setattr(cls, "run_phase", run_phase)


def _planted_eio() -> NoReturn:
    raise IoError("EIO planted after the phase")
