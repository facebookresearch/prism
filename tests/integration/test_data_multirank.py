# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`data.read` across 2 subprocess ranks started by `prism launch`: with
`assign=peer` and `read_peer=1` rank 0 reads rank 1's files, in index or shuffled
order, and verify names the first corrupted file in that order, and with `hot=true`
and `read_fraction=0.25` each of the 2 ops reads 262144 bytes of one shared file."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from support.ranks import HANG_S

pytestmark = pytest.mark.integration

LAUNCH = [sys.executable, "-m", "prism_bench", "launch"]


def run_ranks(scenario: str, target: Path, out: Path, *sets: str) -> tuple[int, Any]:
    """Run `scenario` on 2 ranks with 4 files of 1 MiB per rank as fixed work and
    `sets`, and return the group exit code and the record."""
    argv = [*LAUNCH, "--ranks", "2", "--", sys.executable, "-m", "prism_bench", "run"]
    argv += [scenario, "--target", str(target), "--out", str(out)]
    for s in ["file_size=1MiB", "files_per_rank=4", "duration_s=null", *sets]:
        argv += ["--set", s]
    proc = subprocess.run(argv, check=False, capture_output=True, timeout=HANG_S)
    [path] = out.glob("*.json")
    return proc.returncode, json.loads(path.read_text())


# random.Random(0).shuffle orders 4 files as [2, 0, 1, 3], so rank 0 reads file 2
# of rank 1, global index 6, first.
@pytest.mark.parametrize(
    ("order", "first_bad"),
    [("index", "f4-s1048576.bin"), ("shuffled", "f6-s1048576.bin")],
)
def test_read_peer_first_mismatch(order: str, first_bad: str, tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    _, written = run_ranks("data.write", target, tmp_path / "w", "keep=true")
    root = target / f"prism-data-{written['run_id']}"
    for i in (0, 2):
        with open(root / "d1" / f"f{4 + i}-s1048576.bin", "r+b") as f:
            f.seek(4096)
            flipped = f.read(1)[0] ^ 1
            f.seek(4096)
            f.write(bytes([flipped]))

    sets = [f"dataset_dir={root}", "assign=peer", "read_peer=1", "cache=as-is"]
    sets.append(f"order={order}")
    code, record = run_ranks("data.read", target, tmp_path / "r", *sets)

    error = record["error"]
    assert (code, error["kind"], error["rank"]) == (4, "verify_mismatch", 0)
    assert f"/d1/{first_bad} differs" in error["message"]


def test_sparse_hot_read(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    sets = ["layout=shared", "hot=true", "files_per_rank=1", "cache=as-is"]
    sets += ["read_fraction=0.25", "access=random", "range_bytes=64KiB"]
    code, record = run_ranks("data.read", target, tmp_path / "r", *sets)

    [phase] = record["phases"]
    assert (code, phase["ops"], phase["bytes"]) == (0, 2, 524288)
