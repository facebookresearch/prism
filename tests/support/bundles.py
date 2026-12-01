# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Run a bundle wrapper without inherited overrides or readable workdir imports."""

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def wrapper_env() -> dict[str, str]:
    """Keep the caller's environment except for wrapper overrides and PYTHONPATH."""
    omitted = {"PRISM_PYTHON", "PRISM_STAGE_DIR", "PYTHONPATH"}
    return {key: value for key, value in os.environ.items() if key not in omitted}


@contextmanager
def unreadable_bundle_imports(bundle: Path) -> Iterator[None]:
    """Deny reads of the bundle's source and deps except stage.py until exit."""
    stage = bundle / "src" / "prism_bench" / "remote" / "stage.py"
    modes: dict[Path, int] = {}
    try:
        for directory in (bundle / "src", bundle / "deps"):
            for path in directory.rglob("*"):
                mode = path.lstat().st_mode
                if stat.S_ISREG(mode) and path != stage:
                    modes[path] = stat.S_IMODE(mode)
                    path.chmod(0)
        yield
    finally:
        for path, mode in modes.items():
            path.chmod(mode)
