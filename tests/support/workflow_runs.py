# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Run a workflow scenario on a real temporary directory and find the directory its
run left on the target."""

import json
from pathlib import Path
from typing import Any

from prism_bench.runner import PrepareCache, run_job
from prism_bench.storage.cache import prepare


def run(
    tmp_path: Path,
    scenario: str,
    params: dict[str, Any],
    prepare_cache: PrepareCache = prepare,
) -> tuple[int, dict[str, Any]]:
    """Run `scenario` on `tmp_path/target`, with `prepare_cache` as the runner's
    cache preparation, and return the exit code and record."""
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir(exist_ok=True)
    before = set(out.glob("*.json"))
    code = run_job(
        scenario, str(target), params, out, environ={}, prepare_cache=prepare_cache
    )
    [path] = set(out.glob("*.json")) - before
    return code, json.loads(path.read_text())


def run_dir(tmp_path: Path, record: dict[str, Any]) -> Path:
    return tmp_path / "target" / "prism-workflow" / str(record["run_id"])
