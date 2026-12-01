# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Each worker of a CI unit shard collects the whole unit suite before its first
test, so the session collects with the cyclic GC off (`tests/conftest.py`).
Coverage measures through `sys.monitoring` on Python 3.12 and later and through its
C tracer on Python 3.10 and 3.11, with no warning (`pyproject.toml`)."""

import gc
import os
import re
import subprocess
import sys
from pathlib import Path

COLLECTED_WITH_GC = gc.isenabled()


def test_collection_runs_with_the_cyclic_gc_off_and_tests_with_it_on() -> None:
    """This module's body runs while pytest collects it, with the cyclic GC off, and
    the test runs with it on."""
    assert (COLLECTED_WITH_GC, gc.isenabled()) == (False, True)


def test_coverage_measures_through_sys_monitoring_from_python_3_12(
    tmp_path: Path,
) -> None:
    """With the settings of pyproject.toml, coverage measures through sys.monitoring
    on Python 3.12 and later and through its C tracer on 3.10 and 3.11, and prints
    no warning."""
    root = Path(__file__).resolve().parents[2]
    script = tmp_path / "sample.py"
    script.write_text("x = 1\n")
    debug_file = tmp_path / "coverage-debug"
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("COVERAGE_")
    }
    env["COVERAGE_DEBUG_FILE"] = str(debug_file)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "coverage",
            "run",
            "--rcfile",
            str(root / "pyproject.toml"),
            "--data-file",
            str(tmp_path / "data"),
            "--debug=sys",
            str(script),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
        env=env,
    )
    cores = re.findall(r"^\s*core: (\S+)$", debug_file.read_text(), re.MULTILINE)
    expected_core = "SysMonitor" if sys.version_info >= (3, 12) else "CTracer"
    assert (result.returncode, result.stdout, result.stderr, cores) == (
        0,
        "",
        "",
        [expected_core],
    )
