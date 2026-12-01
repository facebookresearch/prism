# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Record the files one `prism` command opens in a child Python.

Recording in the child keeps the audit hook out of the test process. A Python
audit hook runs on every later audit event for the life of its process.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

_TIMEOUT_S = 120.0

_CHILD = """\
import json
import os
import sys
from pathlib import Path

paths, root, argv, result = json.loads(sys.argv[1])
sys.path[:] = paths
root = Path(root)
opened = []


def record_open(event, args):
    try:
        if event != "open":
            return
        path = args[0]
        if isinstance(path, (str, bytes)):
            resolved = Path(os.fsdecode(path)).resolve()
            if resolved.is_relative_to(root):
                opened.append(str(resolved))
    except Exception:  # A raise aborts the audited open (Python docs, sys.addaudithook).
        return


sys.addaudithook(record_open)
from prism_bench.cli import main

code = main(argv)
Path(result).write_text(json.dumps(opened), encoding="utf-8")
sys.exit(code)
"""


def run_recording_opens(root: Path, argv: list[str]) -> tuple[int, str, list[Path]]:
    """Return the child's exit code, stderr, and resolved paths it opened
    under `root` in open order, skipping descriptors.
    """
    with tempfile.TemporaryDirectory() as directory:
        result = Path(directory) / "opens.json"
        request = json.dumps([sys.path, str(root.resolve()), argv, str(result)])
        child = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", "-c", _CHILD, request],
            capture_output=True,
            encoding="utf-8",
            check=False,
            timeout=_TIMEOUT_S,
        )
        if not result.is_file():
            raise AssertionError(
                f"prism child exited {child.returncode} without writing opens\n{child.stderr}"
            )
        opened = [Path(path) for path in json.loads(result.read_text(encoding="utf-8"))]
    return child.returncode, child.stderr, opened
