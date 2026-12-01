# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The node binary that runs the dashboards' scripts in tests: `PRISM_NODE` when
set, else `node` on PATH. `needs_node` skips a test without one. A `PRISM_NODE`
that names no executable raises FileNotFoundError when a test module loads, so a
CI job that sets it fails rather than skips."""

from __future__ import annotations

import os
import shutil

import pytest


def find_node() -> str | None:
    """Return the node to run, None when there is none. A `PRISM_NODE` that names
    no executable raises FileNotFoundError."""
    named = os.environ.get("PRISM_NODE")
    if named:
        found = shutil.which(named)
        if found is None:
            raise FileNotFoundError(f"PRISM_NODE={named} is not an executable")
        return found
    return shutil.which("node")


needs_node = pytest.mark.skipif(
    find_node() is None, reason="needs node: set PRISM_NODE or put node on PATH"
)
