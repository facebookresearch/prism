# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Tool identity: which binary each tool name resolves to on a node, its version and
sha256, and `child_env`, the clean environment its version probe runs in."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from prism_bench.command import run_bounded
from prism_bench.hostfiles import host_listing
from prism_bench.record import ToolIdentity
from prism_bench.storage.clientstats import mount_holding
from prism_bench.storage.posix import MOUNTINFO

GIT_ENV = {
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_TERMINAL_PROMPT": "0",
    # swarm.checkout matches git's English lock message, which a git built with
    # gettext translates under any locale but C (LANGUAGE is ignored only there).
    "LC_ALL": "C",
    # git 2.29 and later can start `git maintenance` after a command, detached since
    # 2.47, and older git runs `gc --auto`. Either writes the repo's objects while
    # PRISM times other work or lists the run's files. These variables set
    # maintenance.auto and gc.auto for git 2.31 and later (git-config(1),
    # ENVIRONMENT), and keep git's command line, which error messages show, as given.
    "GIT_CONFIG_COUNT": "2",
    "GIT_CONFIG_KEY_0": "maintenance.auto",
    "GIT_CONFIG_VALUE_0": "false",
    "GIT_CONFIG_KEY_1": "gc.auto",
    "GIT_CONFIG_VALUE_1": "0",
}
"""The variables that turn off git's global and system config, its prompts, and its
automatic maintenance and gc, which every git child PRISM starts gets."""

# A tool built against libraries outside the system paths, as an environment module
# installs it, starts only with the loader's variables. The library LD_PRELOAD
# names, such as the negative-control shim of tools/negative_controls.sh with its
# PRISM_NC_* settings, loads into the probe as into any other process of the run.
_CHILD_PASS = frozenset({"LD_LIBRARY_PATH", "LD_PRELOAD"})
_CHILD_PASS_PREFIX = "PRISM_NC_"

ENV_TOOLS = {
    "sh": "/bin/sh",
    "git": "git",
    "python3": "python3",
    "conda": "conda",
    "fio": "fio",
    "grep": "grep",
    "sed": "sed",
    "find": "find",
}
"""The tools `prism env` identifies on every node."""

# Python prints its build only with -VV.
_VERSION_ARGS = {"python": "-VV", "python3": "-VV"}
_VERSION_TIMEOUT_S = 10.0
_CHUNK = 1 << 20
_NOT_RUN = frozenset({126, 127})
"""The dynamic loader exits 127 when it cannot load a shared library, and a shell
exits 126 or 127 when it cannot execute a program (POSIX XCU 2.8.2)."""


class NodeTools(NamedTuple):
    """The `NodeFacts` fields of tool identity, as `node_tools` returns them."""

    tools: list[ToolIdentity]
    tool_path: str | None
    libc: str | None
    tools_digest: str | None


def child_env(*, path: str, home: str, seed: int) -> dict[str, str]:
    """Return the environment of a hermetic child: only `LD_LIBRARY_PATH`,
    `LD_PRELOAD`, and the variables starting with `PRISM_NC_` from this process,
    then `PATH`, `HOME`, `LC_ALL=C`, `TZ=UTC`, `PYTHONHASHSEED` (`seed` modulo
    2**32), and `PYTHONNOUSERSITE=1`, then `GIT_ENV`. No `BASH_ENV`, `ENV`, or
    exported shell function reaches the child, because nothing else is copied.
    `prism_bench.scenarios.child.run_child` adds `PRISM_CHILD_GROUPS` when this
    process has a nonempty value for it, as set by the local scheduler."""
    kept = {
        k: v
        for k, v in os.environ.items()
        if k in _CHILD_PASS or k.startswith(_CHILD_PASS_PREFIX)
    }
    return {
        **kept,
        "PATH": path,
        "HOME": home,
        "LC_ALL": "C",
        "TZ": "UTC",
        "PYTHONHASHSEED": str(seed % 2**32),
        "PYTHONNOUSERSITE": "1",
        **GIT_ENV,
    }


def tools_digest(tools: Sequence[ToolIdentity], libc: str | None) -> str:
    """Return 16 hex digits of the sha256 of each tool's name, sha256, and version
    and of `libc`. A missing sha256, version, or libc counts as `-`. Paths count
    only when a version line names one, as `sed --version` does."""
    rows = sorted([t.name, t.sha256 or "-", t.version or "-"] for t in tools)
    doc = json.dumps(
        {"libc": libc or "-", "tools": rows}, separators=(",", ":"), sort_keys=True
    )
    return hashlib.sha256(doc.encode()).hexdigest()[:16]


def node_tools(tools: Mapping[str, str]) -> NodeTools:
    """Identify each tool of `tools`, a name to a command, which is a name to find on
    this process's `PATH` or a path, in name order. On exit 0, a tool's version
    is the first line its version flag prints in `child_env`, `-VV` for python
    and `--version` for any other. A tool that is not found, cannot be hashed,
    or whose probe fails keeps the facts it has, with the reason in `error`.
    `tools_digest` is None if a found tool's sha256 could not be read or its
    version probe could not be executed, did not exit in time, or died by a
    signal. Any nonnegative exit code other than 126 and 127 counts as an answer,
    even without a version line. A tool not found on PATH counts as absent in the
    digest. Every field but `tools` is None when `tools` is empty."""
    if not tools:
        return NodeTools([], None, None, None)
    path = os.environ.get("PATH", os.defpath)
    try:
        mountinfo: str | None = host_listing(MOUNTINFO)
    except OSError:
        mountinfo = None
    identities = [_identify(n, tools[n], path, mountinfo) for n in sorted(tools)]
    found = [tool for tool, _ in identities]
    libc = " ".join(platform.libc_ver()).strip() or None
    digest = tools_digest(found, libc) if all(ok for _, ok in identities) else None
    return NodeTools(found, path, libc, digest)


def _identify(
    name: str, command: str, path: str, mountinfo: str | None
) -> tuple[ToolIdentity, bool]:
    """Return the tool's facts and whether they identify it."""
    resolved = shutil.which(command, path=path)
    if resolved is None:
        return ToolIdentity(name=name, error="not found on PATH"), True
    real = os.path.realpath(resolved)
    errors: list[str] = []
    digest = hashlib.sha256()
    try:
        with open(real, "rb") as f:
            while chunk := f.read(_CHUNK):
                digest.update(chunk)
        sha256: str | None = digest.hexdigest()
    except OSError as err:
        sha256 = None
        errors.append(f"sha256: {err}")
    version, why, answered = _version(name, resolved, path)
    if why is not None:
        errors.append(why)
    mount = mount_holding(mountinfo, real)
    identity = ToolIdentity(
        name=name,
        path=resolved,
        real=real,
        version=version,
        sha256=sha256,
        fs_type=None if mount is None else mount.fs_type,
        error="; ".join(errors) or None,
    )
    return identity, sha256 is not None and answered


def _version(
    name: str, resolved: str, path: str
) -> tuple[str | None, str | None, bool]:
    """Return the version line, any error, and whether the tool answered."""
    env = child_env(path=path, home=os.devnull, seed=0)
    argv = [resolved, _VERSION_ARGS.get(name, "--version")]
    try:
        done = run_bounded(argv, _VERSION_TIMEOUT_S, env=env)
    except OSError as exc:
        return None, f"version: {exc}", False
    if done is None:
        return None, f"version: no exit in {_VERSION_TIMEOUT_S:g} s", False
    out, err = _first_line(done.stdout), _first_line(done.stderr)
    if done.returncode != 0:
        why = f"version: exit {done.returncode}" + (f": {err}" if err else "")
        return None, why, done.returncode >= 0 and done.returncode not in _NOT_RUN
    return out or err or None, None, True


def _first_line(data: bytes) -> str:
    lines = (s.strip() for s in data.decode(errors="replace").splitlines())
    return next((s for s in lines if s), "")
