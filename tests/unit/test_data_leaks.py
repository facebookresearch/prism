# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The prime-cost leak wall for `data.write` and `data.read`: each runs through
`run_job` on `FakeStorage`, where every measured call costs 7 ns and every untimed
call a different prime, so the literal `wall_ns` shows any setup, cache, verify, or
teardown call or deferred close that leaked into the phase."""

from pathlib import Path
from typing import Any

import pytest
from support.fakes import run_fake_phase

from prism_bench.scenarios.data import DataRead, DataWrite

# A write op is 5 calls of 7 ns: open, two 4096-byte writes, fsync, and close.
PARAMS = {
    "files_per_rank": 2,
    "file_size": [8192],
    "block_size": 4096,
    "durability": "fsync",
    "duration_s": None,
}


@pytest.mark.parametrize(
    ("scenario", "params", "expected"),
    [
        pytest.param(DataWrite, PARAMS, (70, 35, 2, None, None), id="write"),
        # A read op is 5 calls too: open, three readv calls ending at EOF, and close.
        pytest.param(DataRead, PARAMS, (70, 35, 2, None, None), id="read"),
        # Durability none leaves the close to the runner, after the phase ends.
        pytest.param(
            DataWrite,
            {**PARAMS, "durability": "none"},
            (42, 21, 2, None, None),
            id="write-none",
        ),
        # The first op ends at 35 ns, past the 20 ns deadline, so the phase stops
        # after it, and verify reads only that one file. A p50 needs 2 samples.
        pytest.param(
            DataWrite,
            {**PARAMS, "duration_s": 2e-08},
            (35, None, 1, 20, 0),
            id="write-stonewall",
        ),
    ],
)
def test_data_leak_wall(
    scenario: type[DataWrite | DataRead],
    params: dict[str, Any],
    expected: tuple[int, int | None, int, int | None, int | None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code, phase, fs = run_fake_phase(scenario.name, params, tmp_path, monkeypatch)

    assert (code, phase["cache"]["policy"]) == (0, "as-is")
    assert (
        phase["wall_ns"],
        phase["latency"]["p50_ns"],
        phase["ops"],
        phase["stonewall_ns"],
        phase["exhausted_ranks"],
    ) == expected
    assert (fs.files, fs.dirs, fs.fds) == ({}, {str(tmp_path / "target")}, {})
