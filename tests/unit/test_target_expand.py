# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism run` expands `${VAR}` in `--target` from the rank's environment and
exits 2 when a variable is unset."""

import json
from pathlib import Path

import pytest
from support.fakes import run_on_fake_clock

from prism_bench.cli import main


def test_target_env_expanded_at_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "alice").mkdir()
    template = f"{tmp_path}/${{TARGET_USER}}"
    argv = ["run", "selftest.sleep", "--target", template, "--set", "ops=1"]
    argv += ["--out", str(tmp_path / "out"), "--json"]
    run_on_fake_clock(monkeypatch)
    monkeypatch.setenv("TARGET_USER", "alice")
    assert main(argv) == 0
    target = json.loads(capsys.readouterr().out)["target"]
    assert (target["path_template"], target["path"]) == (template, f"{tmp_path}/alice")

    monkeypatch.delenv("TARGET_USER")
    assert main(argv) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert (error["kind"], error["details"]) == (
        "validation",
        [{"loc": "target", "msg": "TARGET_USER is not set"}],
    )
