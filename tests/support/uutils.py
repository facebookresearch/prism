# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The uutils coreutils that the probe tests put first on PATH: `PRISM_UUTILS`, a
directory with one binary per utility, as Ubuntu 26.04 ships them in /usr/bin. A
`PRISM_UUTILS` whose `timeout` is not uutils' raises FileNotFoundError when a
test module loads, so a run that sets it fails rather than tests GNU twice."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def find_uutils() -> Path | None:
    """Return the `PRISM_UUTILS` directory, None when it is unset."""
    named = os.environ.get("PRISM_UUTILS")
    if not named:
        return None
    timeout = Path(named) / "timeout"
    try:
        version = subprocess.run(
            [timeout, "--version"], capture_output=True, text=True, check=False
        ).stdout
    except OSError:
        version = ""
    if "uutils" not in version:
        raise FileNotFoundError(f"PRISM_UUTILS={named} holds no uutils timeout")
    return Path(named)
