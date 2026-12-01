# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The CLI never imports torch or numpy, so `prism list`, `describe`, `schema`, and
`env` stay fast on hosts that have them, and importing it loads neither yaml nor
pydantic, which only the commands that read plans, records, or params need."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

PROBE = (
    "import sys, prism_bench; print(prism_bench.__file__); "
    "from prism_bench.cli import main; "
    "print([m for m in ('yaml', 'pydantic', 'pydantic_core') if m in sys.modules]); "
    "main(['list', '--json']); main(['schema', 'record']); main(['env', '--json']); "
    "main(['env', '--calibrate', '--json']); "
    "status = main(['describe', 'checkpoint.dcp_save', '--json']); "
    "print([m for m in ('torch', 'numpy') if m in sys.modules]); "
    "import torch, numpy; "
    "print([m for m in ('torch', 'numpy') if m in sys.modules]); sys.exit(status)"
)


@pytest.mark.usefixtures("empty_path")
def test_torch_never_imported(tmp_path: Path) -> None:
    """The child imports this tree's prism_bench ahead of any other on its path.
    Importing the CLI loads neither yaml nor pydantic, and `list`, `describe`, `schema`,
    and `env` never import torch or numpy."""
    # The planted torch and numpy make the final imports succeed without real torch or
    # numpy, so the closing list proves the probe would see a stray import. The planted
    # prism_bench stands for another checkout's, such as an editable install adds.
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "__init__.py").write_text("")
    (tmp_path / "numpy").mkdir()
    (tmp_path / "numpy" / "__init__.py").write_text("")
    (tmp_path / "prism_bench").mkdir()
    (tmp_path / "prism_bench" / "__init__.py").write_text("")
    src = Path(__file__).resolve().parents[2] / "src"
    env = {**os.environ, "PYTHONPATH": f"{src}{os.pathsep}{tmp_path}"}
    result = subprocess.run(
        [sys.executable, "-c", PROBE],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = result.stdout.splitlines()
    assert lines[:1] == [str(src / "prism_bench" / "__init__.py")], result.stderr
    assert result.returncode == 0, result.stderr
    assert [lines[1], *lines[-2:]] == ["[]", "[]", "['torch', 'numpy']"]
