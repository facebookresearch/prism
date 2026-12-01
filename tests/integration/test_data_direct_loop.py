# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`data.write` then `data.read` with `io_mode=direct` on a loop-mounted ext4 bed
move and verify every byte, the read from cold pages of the kept dataset."""

import json
from pathlib import Path
from typing import Any

import pytest

from prism_bench.runner import run_job

pytestmark = pytest.mark.integration


def test_direct_write_then_read_on_ext4(ext4: Path, tmp_path: Path) -> None:
    def run(scenario: str, params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        code = run_job(scenario, str(ext4), params, tmp_path / scenario, environ={})
        [path] = (tmp_path / scenario).glob("*.json")
        return code, json.loads(path.read_text())

    params = {"io_mode": "direct", "file_size": "4MiB", "files_per_rank": 4}
    params["duration_s"] = None
    write_code, written = run("data.write", {**params, "keep": True})
    root = ext4 / f"prism-data-{written['run_id']}"
    read_code, read = run("data.read", {**params, "dataset_dir": str(root)})

    for code, record in [(write_code, written), (read_code, read)]:
        assert (code, record["status"], record["io_mode"]) == (0, "ok", "direct")
        assert record["phases"][0]["bytes"] == 16777216
    assert read["phases"][0]["cache"]["policy"] == "cold"
