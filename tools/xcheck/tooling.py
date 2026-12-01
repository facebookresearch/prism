# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Find each independent tool, in a tools directory or on PATH, and record its path,
version, sha256, mount, license, and origin."""

import hashlib
import json
import os
import shutil
from pathlib import Path

from prism_bench.command import run_bounded
from prism_bench.crosscheck import XcheckTool
from prism_bench.storage.posix import MOUNTINFO, mount_entry

LICENSES = {
    "bash": "GPL-3.0-or-later",
    "cp": "GPL-3.0-or-later",
    "find": "GPL-3.0-or-later",
    "fio": "GPL-2.0",
    "flock": "MIT",
    "hyperfine": "MIT OR Apache-2.0",
    "mdtest": "GPL-2.0",
    "parallel": "GPL-3.0-or-later",
    "rm": "GPL-3.0-or-later",
    "sqlite3": "public domain",
    "tail": "GPL-3.0-or-later",
    "xargs": "GPL-3.0-or-later",
}
"""The license of each tool the kit runs, which `kit.py tools` lists. The kit starts
each tool as a separate program and ships none of them, so the license is recorded
for disclosure only."""

_VERSION_TIMEOUT_S = 10.0


def identify(name: str, tools_dir: Path | None) -> XcheckTool:
    """Return the identity of the tool `name`, found in `tools_dir/bin` and then on
    `PATH`. Its version is the first non-empty line `--version` prints on stdout,
    else on stderr. A tool that is not found, cannot be read for its sha256, or
    whose version flag cannot start, exits nonzero, or runs over 10 s, keeps the
    facts read so far, with the first reason in `error`."""
    path = os.environ.get("PATH", os.defpath)
    if tools_dir is not None:
        path = f"{tools_dir / 'bin'}{os.pathsep}{path}"
    license = LICENSES.get(name, "unknown")
    found = shutil.which(name, path=path)
    if found is None:
        return XcheckTool(
            name=name, license=license, error="not found in --tools-dir or on PATH"
        )
    real = os.path.realpath(found)
    sha256: str | None = None
    error: str | None = None
    try:
        sha256 = hashlib.sha256(Path(real).read_bytes()).hexdigest()
    except OSError as exc:
        error = f"sha256: {exc.strerror}"
    version, version_error = _version(found)
    pinned = tools_dir is not None and sha256 in _pinned(tools_dir)
    return XcheckTool(
        name=name,
        license=license,
        path=found,
        real=real,
        version=version,
        sha256=sha256,
        fs_type=mount_entry(Path(MOUNTINFO).read_text(), real).fs_type,
        origin="pinned" if pinned else "host",
        error=error or version_error,
    )


def _version(path: str) -> tuple[str | None, str | None]:
    try:
        done = run_bounded([path, "--version"], _VERSION_TIMEOUT_S)
    except OSError as exc:
        return None, f"version: {exc.strerror}"
    if done is None:
        return None, f"version: no exit in {_VERSION_TIMEOUT_S:g} s"
    out, err = _first_line(done.stdout), _first_line(done.stderr)
    if done.returncode != 0:
        return None, f"version: exit {done.returncode}: {err}"
    return out or err or None, None


def _first_line(data: bytes) -> str:
    lines = (s.strip() for s in data.decode(errors="replace").splitlines())
    return next((s for s in lines if s), "")


def _pinned(tools_dir: Path) -> set[str]:
    """The sha256 of each file `fetch_tools.sh` installed in `tools_dir`, none when
    `tools.json` cannot be read or is not the list of name and sha256 entries the
    script writes."""
    try:
        listed = json.loads((tools_dir / "tools.json").read_text())
        return {entry["sha256"] for entry in listed}
    except (OSError, ValueError, LookupError, TypeError):
        return set()
