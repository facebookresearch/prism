# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The prime-cost leak wall for the metadata scenarios: each runs through `run_job`
on `FakeStorage`, where every measured call costs 7 ns and every untimed call a
different prime, so the literal `wall_ns` shows any setup, verify, teardown, or
deferred close that leaked into the phase, and with `fsync_dir` each scenario
fsyncs every directory its ops changed."""

import os
from pathlib import Path
from typing import Any

import pytest
from support.fakes import run_fake_phase

FIVE = {"files_per_rank": 5}


@pytest.mark.parametrize(
    ("scenario", "params", "expected"),
    [
        pytest.param("metadata.create", FIVE, (70, 5, 0, 14, None), id="create-close"),
        pytest.param(
            "metadata.create",
            {**FIVE, "duration_s": 300},
            (70, 5, 0, 14, 1),
            id="create-capped",
        ),
        pytest.param(
            "metadata.create",
            {**FIVE, "file_size": 4096, "durability": "fsync"},
            (140, 5, 20480, 28, None),
            id="create-fsync",
        ),
        pytest.param(
            "metadata.create",
            {**FIVE, "durability": "none"},
            (35, 5, 0, 7, None),
            id="create-none",
        ),
        pytest.param(
            "metadata.create",
            {**FIVE, "layout": "shared", "fsync_dir": True},
            (91, 5, 0, 14, None),
            id="create-fsync_dir",
        ),
        pytest.param(
            "metadata.create",
            {**FIVE, "durability": "none", "duration_s": 2e-08},
            (21, 3, 0, 7, 0),
            id="create-stonewall",
        ),
        pytest.param("metadata.stat", FIVE, (35, 5, 0, 7, None), id="stat"),
        pytest.param(
            "metadata.stat",
            {**FIVE, "layout": "shared", "hot": True},
            (70, 5, 0, 14, None),
            id="stat-hot",
        ),
        pytest.param("metadata.rename", FIVE, (35, 5, 0, 7, None), id="rename"),
        # One directory fsync is an open, an fsync, and a close: 21 ns.
        pytest.param(
            "metadata.rename",
            {**FIVE, "fsync_dir": True},
            (56, 5, 0, 7, None),
            id="rename-fsync_dir",
        ),
        # The sync ends past the stonewall, but the ops ended before it.
        pytest.param(
            "metadata.rename",
            {**FIVE, "fsync_dir": True, "duration_s": 4e-08},
            (56, 5, 0, 7, 1),
            id="rename-fsync_dir-stonewall",
        ),
        pytest.param("metadata.delete", FIVE, (35, 5, 0, 7, None), id="delete"),
        pytest.param(
            "metadata.delete",
            {**FIVE, "fsync_dir": True},
            (56, 5, 0, 7, None),
            id="delete-fsync_dir",
        ),
        pytest.param(
            "metadata.delete",
            {**FIVE, "fsync_dir": True, "duration_s": 2e-08},
            (42, 3, 0, 7, 0),
            id="delete-fsync_dir-stonewall-cut",
        ),
        pytest.param("metadata.mkdir", FIVE, (35, 5, 0, 7, None), id="mkdir"),
        pytest.param(
            "metadata.mkdir",
            {**FIVE, "fsync_dir": True},
            (56, 5, 0, 7, None),
            id="mkdir-fsync_dir",
        ),
        pytest.param(
            "metadata.mkdir",
            {**FIVE, "duration_s": 300},
            (35, 5, 0, 7, 1),
            id="mkdir-capped",
        ),
        pytest.param(
            "metadata.list", {**FIVE, "listings": 3}, (21, 3, 0, 7, 1), id="list"
        ),
        pytest.param(
            "metadata.list",
            {**FIVE, "listings": 3, "stat_entries": True},
            (126, 3, 0, 42, 1),
            id="list-stat_entries",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            {"tree_depth": 3, "fanout": 4},
            (588, 84, 0, 7, None),
            id="mkdir_tree",
        ),
        # The rank's directory, d0, and d1 gained entries: three directory fsyncs.
        pytest.param(
            "metadata.mkdir_tree",
            {"tree_depth": 2, "fanout": 2, "fsync_dir": True},
            (105, 6, 0, 7, None),
            id="mkdir_tree-fsync_dir",
        ),
        pytest.param(
            "metadata.delete",
            {**FIVE, "duration_s": 300},
            (35, 5, 0, 7, 1),
            id="delete-capped",
        ),
        pytest.param(
            "metadata.delete",
            {**FIVE, "duration_s": 2e-08},
            (21, 3, 0, 7, 0),
            id="delete-stonewall",
        ),
    ],
)
def test_metadata_leak_wall(
    scenario: str,
    params: dict[str, Any],
    expected: tuple[int, int, int, int, int | None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code, phase, fs = run_fake_phase(scenario, params, tmp_path, monkeypatch)

    assert code == 0
    assert (
        phase["wall_ns"],
        phase["ops"],
        phase["bytes"],
        phase["latency"]["max_ns"],
        phase["exhausted_ranks"],
    ) == expected
    assert (fs.files, fs.dirs, fs.fds) == ({}, {str(tmp_path / "target")}, {})


@pytest.mark.parametrize(
    ("scenario", "params", "expected"),
    [
        pytest.param(
            "metadata.create",
            {**FIVE, "layout": "shared", "duration_s": 8e-08},
            (91, 5, 0, 14, 1),
            id="create",
        ),
        pytest.param(
            "metadata.delete",
            {**FIVE, "duration_s": 4e-08},
            (56, 5, 0, 7, 1),
            id="delete",
        ),
        pytest.param(
            "metadata.mkdir",
            {**FIVE, "duration_s": 4e-08},
            (56, 5, 0, 7, 1),
            id="mkdir",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            {"tree_depth": 2, "fanout": 2, "duration_s": 5e-08},
            (105, 6, 0, 7, 1),
            id="mkdir_tree",
        ),
    ],
)
def test_fsync_dir_past_the_stonewall_still_counts_the_rank(
    scenario: str,
    params: dict[str, Any],
    expected: tuple[int, int, int, int, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rank's ops end before the stonewall and its directory fsyncs, 21 ns each,
    end after it, so the rank counts in `exhausted_ranks`."""
    code, phase, _ = run_fake_phase(
        scenario, {**params, "fsync_dir": True}, tmp_path, monkeypatch
    )

    assert code == 0
    assert (
        phase["wall_ns"],
        phase["ops"],
        phase["bytes"],
        phase["latency"]["max_ns"],
        phase["exhausted_ranks"],
    ) == expected


@pytest.mark.parametrize(
    ("scenario", "params"),
    [
        pytest.param("metadata.create", FIVE, id="create"),
        pytest.param(
            "metadata.create", {**FIVE, "layout": "shared"}, id="create-shared"
        ),
        pytest.param("metadata.rename", FIVE, id="rename"),
        pytest.param("metadata.delete", FIVE, id="delete"),
        pytest.param("metadata.mkdir", FIVE, id="mkdir"),
        pytest.param("metadata.mkdir_tree", {"tree_depth": 3, "fanout": 2}, id="tree"),
        pytest.param(
            "metadata.mkdir_tree",
            {"tree_depth": 3, "fanout": 2, "layout": "shared"},
            id="tree-shared",
        ),
        # The rank stops after 5 of its 14 mkdirs, so no level-2 directory gains one.
        pytest.param(
            "metadata.mkdir_tree",
            {"tree_depth": 3, "fanout": 2, "duration_s": 3e-08},
            id="tree-stonewall",
        ),
    ],
)
def test_fsync_dir_syncs_every_directory_that_changed(
    scenario: str,
    params: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With `fsync_dir`, the phase fsyncs once each directory in which an op added
    or removed an entry, as POSIX needs for the entry to be durable, and no other
    directory, after the last op."""
    code, _, fs = run_fake_phase(
        scenario, {**params, "fsync_dir": True}, tmp_path, monkeypatch
    )

    measured = [c for c in fs.calls if c.mode == "measured"]
    changed = [
        c
        for c in measured
        if c.op in ("mkdir", "rename", "unlink")
        or (c.op == "open" and c.flags & os.O_CREAT)
    ]
    synced = [str(c.path) for c in measured if c.op == "fsync"]
    assert code == 0
    assert sorted(synced) == sorted({os.path.dirname(str(c.path)) for c in changed})
    assert measured.index(changed[-1]) < min(
        i for i, c in enumerate(measured) if c.op == "fsync"
    )
