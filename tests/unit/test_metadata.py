# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The metadata scenarios on a real temporary directory: in each scenario an entry
lost, cut short, overwritten, brought back, or of the wrong type before verify fails
the run with `verify_mismatch`, teardown removes every entry once by name, without
listing a directory, before the runner removes the workdir, three ranks share one
directory under `shared` and verify there lists no directory and looks up only the
names a stonewalled rank reached, a rank lost there still leaves one record, a
`stat_peer` rank stats another rank's files, kept outside the workdir, a stat
builds its path outside its span, the tree scenarios build their paths and count
sets outside the phase, a tree listing walks every directory, and paced scans keep
their schedule on a fake clock, time each scan from its due time, reduce to the
record's `scans` and per-call NFS values, keep a dataset across runs, and keep a
`fresh` directory unlisted until its scan. A verify listing that fails partway
keeps the unexpected and wrong-typed entries it returned, through a clean retry
too, and counts no name it did not return as missing."""

import errno
import itertools
import json
import os
import re
import resource
import shutil
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from support.custody import findings
from support.fakes import HeldDescriptors, TickingClock
from support.mounts import other_mount
from support.planted import run_ranks as run_node_ranks
from support.raises import (
    AFTER_PHASE,
    LATER,
    fail_after_phase,
    fail_on_call,
    later_error,
    later_words,
)
from support.ranks import HANG_S, RankGone, drop_rank, run_thread_ranks
from support.records import T0, make_phase, make_record
from support.verdicts import judge_attempts

import prism_bench.runner
import prism_bench.scenarios.base
import prism_bench.scenarios.metadata
import prism_bench.storage.faults
import prism_bench.storage.posix
from prism_bench.cli import describe
from prism_bench.clock import FakeClock
from prism_bench.dist.comm import LocalComm
from prism_bench.dist.context import RankContext
from prism_bench.errors import ErrorKind, UsageError
from prism_bench.measure import Recorder, SpanKind
from prism_bench.plan.evaluate import evaluate, fixed_work, phase_caveats
from prism_bench.plan.expand import _canonical_params, expand
from prism_bench.plan.model import JobSpec, NeighborSpec, QualificationPlan
from prism_bench.record import PhaseRecord, RevisitTally, RunRecord, ScanTally
from prism_bench.report import render_text
from prism_bench.runner import check_job, run_job
from prism_bench.scenarios import load_scenario
from prism_bench.scenarios.base import PhaseSpec, RunContext, Scenario, VerifyContext
from prism_bench.scenarios.metadata import (
    CreateParams,
    CreateScenario,
    Layout,
    ListParams,
    ListScenario,
    StatParams,
    StatScenario,
)
from prism_bench.storage import cache
from prism_bench.storage.cache import CachePolicy
from prism_bench.storage.clientstats import ClientReading, NfsOp
from prism_bench.storage.faults import Fault
from prism_bench.storage.posix import MountEntry
from prism_bench.summary import build_summary


def truncate_to_100(path: Path) -> None:
    os.truncate(path, 100)


def rename_back(path: Path) -> None:
    path.rename(path.with_suffix(""))


def zero_fill(path: Path) -> None:
    path.write_bytes(bytes(path.stat().st_size))


def replace_with_file(path: Path) -> None:
    path.rmdir()
    path.touch()


def link_to_moved_copy(path: Path) -> None:
    copy = path.parent.parent / "copy"
    path.rename(copy)
    path.symlink_to(copy)


def link_to_parent(path: Path) -> None:
    path.rmdir()
    path.symlink_to(path.parent)


def replace_subtree_with_file(path: Path) -> None:
    shutil.rmtree(path)
    path.touch()


CREATE = {"files_per_rank": 5, "file_size": "4KiB"}
SHARED = {"files_per_rank": 5, "layout": "shared"}
SCAN = {"scan_rate": 200, "duration_s": 0.01, "entries_per_dir": 3, "dirs": 2}


def _preparation_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
    listed: dict[int, list[str]] = defaultdict(list)
    statted: dict[int, list[str]] = defaultdict(list)
    real_listing = prism_bench.runner._listing
    real_stats = prism_bench.runner._stat_sizes

    def node() -> int:
        return int(threading.current_thread().name.removeprefix("rank")) // 2

    def listing(path: str) -> list[prism_bench.runner._Listed] | OSError:
        listed[node()].append(path)
        return real_listing(path)

    def stats(
        paths: Sequence[str],
    ) -> tuple[list[int | None], str | None, dict[str, str]]:
        statted[node()].extend(paths)
        return real_stats(paths)

    monkeypatch.setattr(prism_bench.runner, "pmap", lambda fn, xs: [fn(x) for x in xs])
    monkeypatch.setattr(prism_bench.runner, "_listing", listing)
    monkeypatch.setattr(prism_bench.runner, "_stat_sizes", stats)
    return listed, statted


@pytest.mark.parametrize(
    ("nodes", "layout", "listings", "stats"),
    [(2, "per_rank", 2, 10), (4, "per_rank", 2, 10), (2, "shared", 1, 20)],
)
def test_stat_preparation_counts_per_node(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nodes: int,
    layout: str,
    listings: int,
    stats: int,
) -> None:
    """Each node prepares two ranks' files under per_rank and all files under
    shared, which it lists once."""
    listed, statted = _preparation_paths(monkeypatch)
    codes, record = run_node_ranks(
        "metadata.stat",
        tmp_path,
        {"files_per_rank": 5, "layout": layout},
        2 * nodes,
        monkeypatch,
        nodes=nodes,
    )
    assert codes == [0] * (2 * nodes)
    assert {n: len(paths) for n, paths in listed.items()} == dict.fromkeys(
        range(nodes), listings
    )
    assert {n: len(paths) for n, paths in statted.items()} == dict.fromkeys(
        range(nodes), stats
    )
    if layout == "shared":
        assert [[Path(path).name for path in listed[n]] for n in range(nodes)] == [
            ["shared"],
            ["shared"],
        ]
        assert [{Path(path).name for path in statted[n]} for n in range(nodes)] == [
            {f"r{rank:05d}-f{i:07d}" for rank in range(4) for i in range(5)}
        ] * 2
    assert record["phases"][0]["cache"]["sample_files"] == stats


def test_stat_residency_measures_only_its_nodes_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When both nodes cache only files from ranks 0 and 1, the first node
    measures full residency and the second measures zero."""

    def resident_bytes(path: str) -> tuple[int, int]:
        resident = Path(path).parent.name in {"rank-00000", "rank-00001"}
        return int(resident), 1

    monkeypatch.setattr(cache, "_resident_bytes", resident_bytes)
    codes, record = run_node_ranks(
        "metadata.stat",
        tmp_path,
        {"files_per_rank": 5, "file_size": 1},
        4,
        monkeypatch,
        nodes=2,
    )
    assert codes == [0, 0, 0, 0]
    [phase] = record["phases"]
    info = phase["cache"]
    assert (
        info["residency_before_pct"],
        info["residency_min_pct"],
        info["residency_max_pct"],
    ) == (100.0, 0.0, 100.0)


@pytest.mark.parametrize(
    ("fault", "bound"),
    [
        pytest.param(False, 0.0, id="healthy"),
        pytest.param(True, None, id="listdir-eio"),
    ],
)
def test_stat_residency_on_another_node_loses_only_its_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: bool,
    bound: float | None,
) -> None:
    """An unreadable layout on node 1 makes the residency bounds unknown
    while node 0 still supplies the cache block and the run succeeds."""
    real_listing = prism_bench.runner._listing
    failed: list[str] = []

    def listing(path: str) -> list[prism_bench.runner._Listed] | OSError:
        name = Path(path).name
        if fault and name == "rank-00002":
            failed.append(name)
            return OSError(errno.EIO, os.strerror(errno.EIO), path)
        return real_listing(path)

    monkeypatch.setattr(prism_bench.runner, "_listing", listing)
    codes, record = run_node_ranks(
        "metadata.stat", tmp_path, {"files_per_rank": 5}, 4, monkeypatch, nodes=2
    )
    assert failed == (["rank-00002"] if fault else [])
    assert (codes, record["status"], record["semantics"], record["error"]) == (
        [0, 0, 0, 0],
        "ok",
        [],
        None,
    )
    [phase] = record["phases"]
    info = phase["cache"]
    assert (
        info["residency_before_pct"],
        info["sample_files"],
        info["residency_unknown"],
    ) == (
        0.0,
        10,
        None,
    )
    assert (info["residency_min_pct"], info["residency_max_pct"]) == (bound, bound)


@pytest.mark.parametrize(
    ("scenario", "params"),
    [
        ("metadata.create", {"files_per_rank": 1}),
        ("metadata.stat", {"files_per_rank": 1}),
        ("metadata.list", {"files_per_rank": 1, "listings": 1}),
        ("metadata.mkdir", {"files_per_rank": 1}),
        ("metadata.mkdir_tree", {"tree_depth": 1, "fanout": 1}),
        ("metadata.rename", {"files_per_rank": 1}),
        ("metadata.delete", {"files_per_rank": 1}),
    ],
)
def test_metadata_prepares_its_nodes_layout_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, int],
) -> None:
    """Every metadata setup names only its layout directory for preparation."""
    listed, _ = _preparation_paths(monkeypatch)
    codes, _ = run_node_ranks(scenario, tmp_path, params, 4, monkeypatch, nodes=2)
    assert codes == [0, 0, 0, 0]
    assert {n: {Path(path).name for path in paths} for n, paths in listed.items()} == {
        0: {"rank-00000", "rank-00001"},
        1: {"rank-00002", "rank-00003"},
    }


@pytest.mark.parametrize(
    ("scenario", "params", "samples"),
    [
        ("metadata.stat", {"files_per_rank": 1, "stat_peer": 2}, [0]),
        ("metadata.stat", {"files_per_rank": 1, "revisit_s": [0.01]}, [0, 0]),
        ("metadata.list", SCAN, [0]),
    ],
)
def test_metadata_preparation_skips_external_datasets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    samples: list[int],
) -> None:
    """Peer stats, scheduled revisits, and paced scans name an empty tree list."""
    listed, statted = _preparation_paths(monkeypatch)
    codes, record = run_node_ranks(
        scenario, tmp_path, params, 4, monkeypatch, nodes=2, own_clock=TickingClock
    )
    assert codes == [0, 0, 0, 0]
    assert listed == {}
    assert all(not paths for paths in statted.values())
    assert [phase["cache"]["sample_files"] for phase in record["phases"]] == samples


@pytest.mark.parametrize(
    ("scenario", "params"),
    [
        ("metadata.stat", {"files_per_rank": 5}),
        ("metadata.rename", {"files_per_rank": 5}),
        ("metadata.delete", {"files_per_rank": 5}),
        ("metadata.list", {"files_per_rank": 5, "listings": 1, "tree_depth": 1}),
        pytest.param(
            "metadata.stat", {"files_per_rank": 5, "layout": "shared"}, id="stat-shared"
        ),
        pytest.param(
            "metadata.stat",
            {"files_per_rank": 5, "layout": "shared", "hot": True},
            id="stat-shared-hot",
        ),
        pytest.param(
            "metadata.rename",
            {"files_per_rank": 5, "layout": "shared"},
            id="rename-shared",
        ),
        pytest.param(
            "metadata.delete",
            {"files_per_rank": 5, "layout": "shared"},
            id="delete-shared",
        ),
        pytest.param(
            "metadata.list",
            {"files_per_rank": 5, "listings": 1, "layout": "shared"},
            id="list-shared",
        ),
        pytest.param(
            "metadata.list",
            {
                "files_per_rank": 5,
                "listings": 1,
                "layout": "shared",
                "stat_entries": True,
            },
            id="list-shared-stat-entries",
        ),
        pytest.param(
            "metadata.list",
            {"files_per_rank": 2, "listings": 1, "tree_depth": 2, "fanout": 2},
            id="list-tree-depth-two",
        ),
    ],
)
def test_metadata_preparation_primes_the_paths_each_node_touches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, object],
) -> None:
    """Each node prepares every existing workdir path its rank threads touch
    in the phase."""
    listed, statted = _preparation_paths(monkeypatch)
    cls = load_scenario(scenario)
    setup, run_phase = cls.setup, cls.run_phase
    state = threading.local()
    existing: set[str] = set()
    touched: dict[int, set[str]] = {0: set(), 1: set()}
    lock = threading.Lock()

    def snapshot(self: Any, ctx: RunContext, model: Any) -> None:
        setup(self, ctx, model)
        paths = {str(ctx.workdir)}
        for directory, dirs, files in os.walk(ctx.workdir):
            paths.update(os.path.join(directory, name) for name in dirs + files)
        with lock:
            existing.update(paths)

    def traced_phase(
        self: Any,
        phase: PhaseSpec,
        ctx: RunContext,
        model: Any,
        rec: Recorder,
    ) -> None:
        state.node = ctx.rank.node_rank
        try:
            run_phase(self, phase, ctx, model, rec)
        finally:
            del state.node

    for name, arity in [
        ("stat", 1),
        ("lstat", 1),
        ("scandir", 1),
        ("rename", 2),
        ("replace", 2),
        ("unlink", 1),
        ("open", 1),
    ]:
        call = getattr(os, name)

        def trace(
            *args: Any,
            real: Callable[..., Any] = call,
            count: int = arity,
            **kwargs: Any,
        ) -> Any:
            node = getattr(state, "node", None)
            if node is not None:
                found = {os.fsdecode(p) for p in args[:count] if not isinstance(p, int)}
                with lock:
                    touched[node].update(found)
            return real(*args, **kwargs)

        monkeypatch.setattr(os, name, trace)
    monkeypatch.setattr(cls, "setup", snapshot)
    monkeypatch.setattr(cls, "run_phase", traced_phase)
    codes, _ = run_node_ranks(scenario, tmp_path, params, 4, monkeypatch, nodes=2)
    assert codes == [0, 0, 0, 0]
    for node, paths in touched.items():
        primed = set(listed[node]) | set(statted[node])
        need = paths & existing
        assert need, f"node {node} traced no existing paths"
        assert need - primed == set(), f"node {node} touched unprepared paths"


@pytest.mark.parametrize(
    ("scenario", "params", "step", "victim", "damage", "message_end"),
    [
        pytest.param(
            "metadata.create",
            CREATE,
            "run_phase",
            "rank-00000/f0000002",
            os.unlink,
            ": 1 missing ['f0000002'], 0 unexpected []",
            id="unlinked",
        ),
        pytest.param(
            "metadata.create",
            CREATE,
            "run_phase",
            "rank-00000/f0000002",
            truncate_to_100,
            "/f0000002 with 100",
            id="truncated",
        ),
        pytest.param(
            "metadata.create",
            CREATE,
            "run_phase",
            "rank-00000/f0000002",
            link_to_moved_copy,
            "/rank-00000 are not regular files, first f0000002",
            id="symlinked",
        ),
        pytest.param(
            "metadata.create",
            {**CREATE, "layout": "shared"},
            "run_phase",
            "shared/r00000-f0000002",
            link_to_moved_copy,
            "/shared are not regular files, first r00000-f0000002",
            id="symlinked_shared",
        ),
        pytest.param(
            "metadata.stat",
            {"files_per_rank": 5, "layout": "shared", "hot": True},
            "run_phase",
            "shared/hot",
            os.unlink,
            "/shared/hot is missing",
            id="hot_missing",
        ),
        pytest.param(
            "metadata.list",
            {"files_per_rank": 5, "listings": 2},
            "setup",
            "rank-00000/f0000002",
            os.unlink,
            "a listing of {target}/prism-{run_id}/rank-00000 saw 4 entries, not 5; "
            "rank 0 also failed, verify_mismatch: expected 5 entries in "
            "{target}/prism-{run_id}/rank-00000: 1 missing ['f0000002'], 0 "
            "unexpected []",
            id="listing_short",
        ),
        pytest.param(
            "metadata.list",
            SCAN,
            "setup",
            "../prism-list-{run_id}/rank-00000/d0000001/f0000002",
            os.unlink,
            "a listing of {target}/prism-list-{run_id}/rank-00000/d0000001 saw 2 "
            "entries, not 3; rank 0 also failed, verify_mismatch: expected 3 "
            "entries in {target}/prism-list-{run_id}/rank-00000/d0000001: 1 missing "
            "['f0000002'], 0 unexpected []",
            id="scan_short",
        ),
        pytest.param(
            "metadata.stat",
            {"files_per_rank": 5},
            "run_phase",
            "rank-00000/f0000002",
            os.unlink,
            ": 1 missing ['f0000002'], 0 unexpected []",
            id="stat_missing",
        ),
        pytest.param(
            "metadata.stat",
            CREATE,
            "run_phase",
            "rank-00000/f0000002",
            zero_fill,
            "/rank-00000/f0000002 differs from the seeded payload",
            id="stat_zeroed",
        ),
        pytest.param(
            "metadata.stat",
            CREATE,
            "run_phase",
            "rank-00000/f0000002",
            link_to_moved_copy,
            "/rank-00000 are not regular files, first f0000002",
            id="stat_symlinked",
        ),
        pytest.param(
            "metadata.rename",
            {"files_per_rank": 5},
            "run_phase",
            "rank-00000/f0000002.renamed",
            rename_back,
            ": 1 missing ['f0000002.renamed'], 1 unexpected ['f0000002']",
            id="rename_undone",
        ),
        pytest.param(
            "metadata.rename",
            SHARED,
            "run_phase",
            "shared/r00000-f0000002.renamed",
            rename_back,
            ": 1 missing ['r00000-f0000002.renamed'], 1 unexpected ['r00000-f0000002']",
            id="rename_undone_shared",
        ),
        pytest.param(
            "metadata.rename",
            CREATE,
            "run_phase",
            "rank-00000/f0000002.renamed",
            truncate_to_100,
            "/f0000002.renamed with 100",
            id="rename_truncated",
        ),
        pytest.param(
            "metadata.rename",
            CREATE,
            "run_phase",
            "rank-00000/f0000002.renamed",
            zero_fill,
            "/rank-00000/f0000002.renamed differs from the seeded payload",
            id="rename_zeroed",
        ),
        pytest.param(
            "metadata.rename",
            {**CREATE, "duration_s": 1e-9},
            "run_phase",
            "rank-00000/f0000004",
            zero_fill,
            "/rank-00000/f0000004 differs from the seeded payload",
            id="rename_unrenamed_zeroed",
        ),
        pytest.param(
            "metadata.delete",
            {"files_per_rank": 5},
            "run_phase",
            "rank-00000/f0000002",
            Path.touch,
            ": 0 missing [], 1 unexpected ['f0000002']",
            id="delete_undone",
        ),
        pytest.param(
            "metadata.delete",
            SHARED,
            "run_phase",
            "shared/r00000-f0000002",
            Path.touch,
            ": 0 missing [], 1 unexpected ['r00000-f0000002']",
            id="delete_undone_shared",
        ),
        pytest.param(
            "metadata.delete",
            {**CREATE, "duration_s": 1e-9},
            "run_phase",
            "rank-00000/f0000004",
            truncate_to_100,
            "/f0000004 with 100",
            id="delete_survivor_truncated",
        ),
        pytest.param(
            "metadata.delete",
            {**CREATE, "duration_s": 1e-9},
            "run_phase",
            "rank-00000/f0000004",
            zero_fill,
            "/rank-00000/f0000004 differs from the seeded payload",
            id="delete_survivor_zeroed",
        ),
        pytest.param(
            "metadata.mkdir",
            {"files_per_rank": 5},
            "run_phase",
            "rank-00000/d0000002",
            os.rmdir,
            ": 1 missing ['d0000002'], 0 unexpected []",
            id="mkdir_missing",
        ),
        pytest.param(
            "metadata.mkdir",
            {"files_per_rank": 5},
            "run_phase",
            "rank-00000/d0000002",
            replace_with_file,
            "/rank-00000 are not directories, first d0000002",
            id="mkdir_as_file",
        ),
        pytest.param(
            "metadata.mkdir",
            {"files_per_rank": 5},
            "run_phase",
            "rank-00000/d0000002",
            link_to_parent,
            "/rank-00000 are not directories, first d0000002",
            id="mkdir_as_dir_symlink",
        ),
        pytest.param(
            "metadata.mkdir",
            SHARED,
            "run_phase",
            "shared/r00000-d0000002",
            replace_with_file,
            "/shared are not directories, first r00000-d0000002",
            id="mkdir_as_file_shared",
        ),
        pytest.param(
            "metadata.create",
            {**SHARED, "duration_s": 1e-9},
            "run_phase",
            "shared/r00000-f0000001",
            Path.touch,
            ": 0 missing [], 1 unexpected ['r00000-f0000001']",
            id="create_unreached_made_shared",
        ),
        pytest.param(
            "metadata.mkdir",
            {**SHARED, "duration_s": 1e-9},
            "run_phase",
            "shared/r00000-d0000001",
            os.mkdir,
            ": 0 missing [], 1 unexpected ['r00000-d0000001']",
            id="mkdir_unreached_made_shared",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            {"tree_depth": 2, "fanout": 2},
            "run_phase",
            "rank-00000/d1/d0",
            os.rmdir,
            ": 1 missing ['d1/d0'], 0 unexpected []",
            id="mkdir_tree_missing",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            {"tree_depth": 2, "fanout": 2},
            "run_phase",
            "rank-00000/d1/d0",
            replace_with_file,
            "/rank-00000 are not directories, first d1/d0",
            id="mkdir_tree_leaf_as_file",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            {"tree_depth": 2, "fanout": 2},
            "run_phase",
            "rank-00000/d1/d0",
            link_to_parent,
            "/rank-00000 are not directories, first d1/d0",
            id="mkdir_tree_leaf_as_dir_symlink",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            {"tree_depth": 2, "fanout": 2, "layout": "shared"},
            "run_phase",
            "shared/r00000-d1/r00000-d0",
            replace_with_file,
            "are not directories, first r00000-d1/r00000-d0",
            id="mkdir_tree_leaf_as_file_shared",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            {"tree_depth": 2, "fanout": 2, "layout": "shared"},
            "run_phase",
            "shared/r00000-d1",
            replace_subtree_with_file,
            "missing ['r00000-d1/r00000-d0', 'r00000-d1/r00000-d1'], 0 unexpected []",
            id="mkdir_tree_inner_as_file_shared",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            {"tree_depth": 2, "fanout": 2},
            "run_phase",
            "rank-00000/d1",
            replace_subtree_with_file,
            ": 2 missing ['d1/d0', 'd1/d1'], 0 unexpected []",
            id="mkdir_tree_inner_as_file",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            {"tree_depth": 2, "fanout": 2},
            "run_phase",
            "rank-00000/d1",
            link_to_moved_copy,
            ": 2 missing ['d1/d0', 'd1/d1'], 0 unexpected []",
            id="mkdir_tree_inner_as_symlink",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            {"tree_depth": 2, "fanout": 2},
            "run_phase",
            "rank-00000/d0",
            shutil.rmtree,
            ": 3 missing ['d0', 'd0/d0', 'd0/d1'], 0 unexpected []",
            id="mkdir_tree_subtree_removed",
        ),
        pytest.param(
            "metadata.create",
            SHARED,
            "run_phase",
            "shared",
            replace_subtree_with_file,
            ": 5 missing ['r00000-f0000000', 'r00000-f0000001', 'r00000-f0000002'], "
            "0 unexpected []",
            id="create_shared_dir_as_file",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            {"tree_depth": 2, "fanout": 2, "layout": "shared", "duration_s": 1e-9},
            "run_phase",
            "shared/r00000-d1",
            os.mkdir,
            ": 0 missing [], 1 unexpected ['r00000-d1']",
            id="mkdir_tree_unreached_made_shared",
        ),
    ],
)
def test_verify_mismatch_exits_4(
    scenario: str,
    params: dict[str, Any],
    step: str,
    victim: str,
    damage: Callable[[Path], None],
    message_end: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cls = load_scenario(scenario)
    original = getattr(cls, step)

    def step_then_damage(self: object, *args: Any) -> None:
        original(self, *args)
        ctx = next(a for a in args if isinstance(a, RunContext))
        damage(ctx.workdir / victim.format(run_id=ctx.run_id))

    monkeypatch.setattr(cls, step, step_then_damage)
    target = tmp_path / "target"
    target.mkdir()
    # Only the run's readings and sleeps move this clock, so no host stall ends
    # a paced scan's phase before the damaged directory's scan.
    clock = TickingClock()

    code = run_job(
        scenario,
        str(target),
        params,
        tmp_path / "out",
        environ={},
        clock=clock,
        sleep=clock.advance,
    )

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    assert (code, record["status"], record["error"]["kind"]) == (
        4,
        "failed",
        "verify_mismatch",
    )
    # A listing in the phase that saw the damage witnessed it first, so it leads
    # and the verify's own finding follows it. The scenario's removal of a
    # damaged tree can fail in teardown, as an rmdir of a directory that became
    # a file does, which then fails the record's teardown and follows as the
    # last note.
    end = message_end.format(target=target, run_id=record["run_id"])
    words, torn, _ = record["error"]["message"].partition(
        "; rank 0 also failed, scenario_error: [Errno "
    )
    assert words.endswith(end), record["error"]
    assert bool(torn) == (record["teardown"] == "failed"), record["error"]
    assert list(target.iterdir()) == []


def test_list_count_fails_a_listing_that_differs_from_the_entries_at_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A name that the phase's listings saw and that is gone at verify leaves the
    entries matching, so the count of those listings fails the run."""
    cls = load_scenario("metadata.list")
    setup, run_phase = cls.setup, cls.run_phase

    def setup_then_add(self: Any, ctx: RunContext, *args: Any) -> None:
        setup(self, ctx, *args)
        (ctx.workdir / "rank-00000" / "extra").write_bytes(b"")

    def run_phase_then_remove(self: Any, *args: Any) -> None:
        run_phase(self, *args)
        ctx = next(a for a in args if isinstance(a, RunContext))
        (ctx.workdir / "rank-00000" / "extra").unlink()

    monkeypatch.setattr(cls, "setup", setup_then_add)
    monkeypatch.setattr(cls, "run_phase", run_phase_then_remove)
    target = tmp_path / "target"
    target.mkdir()
    params = {"files_per_rank": 5, "listings": 2}
    code = run_job("metadata.list", str(target), params, tmp_path / "out", environ={})

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    assert (code, record["error"]["kind"]) == (4, "verify_mismatch")
    assert record["error"]["message"].endswith("/rank-00000 saw 6 entries, not 5")


@pytest.mark.parametrize("kept", [0, 100])
def test_verify_rejects_file_cut_short_after_size_check(
    kept: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file cut short between verify's size check and its read fails the run, though
    every file holds the same seeded bytes and the file read before it filled the
    buffer."""
    target = tmp_path / "target"
    target.mkdir()
    read_into = prism_bench.storage.faults.read_into_and_close

    def cut_then_read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        [victim] = target.rglob("f0000002")
        if os.path.samefile(path, victim):
            os.truncate(victim, kept)
        return read_into(path, view)

    monkeypatch.setattr(
        prism_bench.scenarios.metadata, "read_into_and_close", cut_then_read
    )

    code = run_job("metadata.create", str(target), CREATE, tmp_path / "out", environ={})

    [path] = (tmp_path / "out").glob("*.json")
    error = json.loads(path.read_text())["error"]
    assert (code, error["kind"]) == (4, "verify_mismatch")
    assert error["message"].endswith(f"/rank-00000/f0000002 read {kept} of 4096 bytes")


class RemovalLog:
    """An `os` that counts each unlink and rmdir it is asked for and fails any
    directory listing."""

    def __init__(self) -> None:
        self.removals = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def unlink(self, path: str) -> None:
        self.removals += 1
        os.unlink(path)

    def rmdir(self, path: str) -> None:
        self.removals += 1
        os.rmdir(path)

    @staticmethod
    def scandir(path: str) -> Any:
        raise AssertionError(f"listed {path}")


# A 1 ns stonewall stops each phase after op 0, so teardown also meets entries that
# no op reached.
ONE_OP = {"files_per_rank": 3, "duration_s": 1e-9}


@pytest.mark.parametrize(
    ("scenario", "params", "entries"),
    [
        ("metadata.create", {"files_per_rank": 3}, 4),
        ("metadata.create", {**ONE_OP, "layout": "shared"}, 2),
        ("metadata.stat", {"files_per_rank": 3}, 4),
        ("metadata.stat", {"files_per_rank": 3, "layout": "shared"}, 4),
        ("metadata.stat", {"files_per_rank": 3, "layout": "shared", "hot": True}, 2),
        (
            "metadata.list",
            {"files_per_rank": 2, "listings": 1, "tree_depth": 1, "fanout": 2},
            7,
        ),
        ("metadata.list", {"files_per_rank": 2, "listings": 1, "layout": "shared"}, 3),
        ("metadata.rename", ONE_OP, 4),
        ("metadata.rename", {**ONE_OP, "layout": "shared"}, 4),
        ("metadata.delete", ONE_OP, 3),
        ("metadata.delete", {**ONE_OP, "layout": "shared"}, 3),
        ("metadata.mkdir", {"files_per_rank": 3}, 4),
        ("metadata.mkdir", {**ONE_OP, "layout": "shared"}, 2),
        ("metadata.mkdir_tree", {"tree_depth": 2, "fanout": 2}, 7),
        ("metadata.mkdir_tree", {"tree_depth": 2, "fanout": 2, "layout": "shared"}, 7),
    ],
)
def test_teardown_removes_each_entry_once_by_name(
    scenario: str,
    params: dict[str, Any],
    entries: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cls = load_scenario(scenario)
    teardown = cls.teardown
    seen: list[tuple[int, int, list[str]]] = []

    def observed_teardown(self: Scenario[Any], ctx: RunContext, params: Any) -> None:
        before = len(list(ctx.workdir.rglob("*")))
        log = RemovalLog()
        with monkeypatch.context() as m:
            m.setattr(prism_bench.scenarios.metadata, "os", log)
            teardown(self, ctx, params)
        left = [str(p.relative_to(ctx.workdir)) for p in ctx.workdir.rglob("*")]
        seen.append((before, log.removals, left))

    monkeypatch.setattr(cls, "teardown", observed_teardown)

    code = run_job(scenario, str(tmp_path), params, tmp_path / "out", environ={})

    assert (code, seen) == (0, [(entries, entries, [])])


def test_shared_create_teardown_unlink_failure_reaches_both_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both ranks exit 4 after rank 1's first shared unlink raises EIO. The record
    names the file in rank 1's scenario_error and marks teardown failed."""
    real_unlink = os.unlink
    planted = f"{tmp_path}/prism-metadata.create-*/shared/r00001-f0000000"

    def unlink(path: str | os.PathLike[str], *, dir_fd: int | None = None) -> None:
        if (
            threading.current_thread().name == "rank1"
            and isinstance(path, str)
            and Path(path).match(planted)
        ):
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", unlink)
    params = {"layout": "shared", "files_per_rank": 2, "duration_s": None}
    codes, record = run_node_ranks("metadata.create", tmp_path, params, 2, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/shared/r00001-f0000000"

    assert (codes, record["error"], record["teardown"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "rank": 1,
            "message": f"[Errno 5] Input/output error: {path!r}",
            "capability": None,
        },
        "failed",
    )


class FailingSecondFsync:
    """An `os` whose second `fsync` fails with ENOSPC."""

    def __init__(self) -> None:
        self.fsyncs = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def fsync(self, fd: int) -> None:
        self.fsyncs += 1
        if self.fsyncs == 2:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        os.fsync(fd)


@pytest.mark.parametrize("api", ["posix", "fsspec"])
@pytest.mark.parametrize("layout", ["per_rank", "shared"])
def test_create_teardown_removes_the_file_of_a_failed_op(
    api: str,
    layout: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The posix op fsyncs through the storage layer, the fsspec op directly.
    failing = FailingSecondFsync()
    monkeypatch.setattr(prism_bench.storage.posix, "os", failing)
    monkeypatch.setattr(prism_bench.scenarios.metadata, "os", failing)
    params = {
        "files_per_rank": 3,
        "file_size": 16,
        "durability": "fsync",
        "api": api,
        "layout": layout,
    }
    target = tmp_path / "target"
    target.mkdir()

    code = run_job("metadata.create", str(target), params, tmp_path / "out", environ={})

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    assert (code, record["teardown"]) == (4, "done")
    message = r"fsync of \S+0000001 raised ENOSPC"
    assert re.fullmatch(message, record["error"]["message"]), record["error"]
    assert list(target.iterdir()) == []


@pytest.mark.parametrize(
    ("durability", "soft", "hard", "code", "raised"),
    [
        # 5 files, 40 held descriptors, and a margin of 64 need 109.
        ("none", 32, 1 << 20, 0, [(resource.RLIMIT_NOFILE, (109, 1 << 20))]),
        ("none", 32, 109, 0, [(resource.RLIMIT_NOFILE, (109, 109))]),
        ("none", 109, 1 << 20, 0, []),
        ("none", 32, 108, 2, []),
        ("close", 32, 32, 0, []),
        ("fsync", 32, 32, 0, []),
    ],
)
def test_create_none_reserves_a_descriptor_per_file(
    durability: str,
    soft: int,
    hard: int,
    code: int,
    raised: list[tuple[int, tuple[int, int]]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Under `none` every file stays open until the phase ends, beside the
    descriptors the rank holds, so setup raises the soft limit to fit them and never
    lowers it. A hard limit too low fails setup after the rank's directory exists,
    so teardown finds it and prints no traceback. `close` and `fsync` leave the
    limits alone."""
    calls: list[tuple[int, tuple[int, int]]] = []
    monkeypatch.setattr(prism_bench.scenarios.base, "os", HeldDescriptors(40))
    monkeypatch.setattr(resource, "getrlimit", lambda _: (soft, hard))
    monkeypatch.setattr(resource, "setrlimit", lambda *a: calls.append(a))
    params = {"files_per_rank": 5, "durability": durability}
    target = tmp_path / "target"
    target.mkdir()

    got = run_job("metadata.create", str(target), params, tmp_path / "out", environ={})

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    assert (got, calls) == (code, raised)
    assert "Traceback" not in capsys.readouterr().err
    if code:
        assert record["error"]["kind"] == "validation"
        assert record["error"]["message"] == (
            "durability=none keeps 5 files open until the phase "
            "ends, beside the 40 file descriptors this rank holds, so it needs 109, "
            "but the hard RLIMIT_NOFILE is 108: lower files_per_rank or raise it "
            "with ulimit -Hn"
        )


@pytest.mark.parametrize("refusal", [ValueError, OSError])
def test_create_none_refused_limit_fails_validation(
    refusal: type[Exception],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """macOS reports a hard RLIMIT_NOFILE of RLIM_INFINITY but refuses a soft limit
    above kern.maxfilesperproc, which CPython raises as ValueError. Setup turns the
    refusal into exit 2 with `validation`, and prints no traceback."""

    def refuse(*_: object) -> None:
        raise refusal("current limit exceeds maximum limit")

    monkeypatch.setattr(prism_bench.scenarios.base, "os", HeldDescriptors(40))
    monkeypatch.setattr(resource, "getrlimit", lambda _: (256, 2**63 - 1))
    monkeypatch.setattr(resource, "setrlimit", refuse)
    params = {"files_per_rank": 1000, "durability": "none"}
    target = tmp_path / "target"
    target.mkdir()

    code = run_job("metadata.create", str(target), params, tmp_path / "out", environ={})

    [path] = (tmp_path / "out").glob("*.json")
    error = json.loads(path.read_text())["error"]
    assert (code, error["kind"]) == (2, "validation")
    assert error["message"] == (
        "durability=none keeps 1000 files open until the phase ends, "
        "beside the 40 file descriptors this rank holds, so it needs 1104, but "
        "setrlimit refused to raise the soft RLIMIT_NOFILE to 1104: lower "
        "files_per_rank"
    )
    assert "Traceback" not in capsys.readouterr().err


def test_create_none_counts_the_descriptors_the_rank_holds(tmp_path: Path) -> None:
    """Job rank 0 holds a hub socket for every peer of the job, while its scenario
    sees only its target group. Here 100 open descriptors stand in for those
    sockets, the soft limit leaves room for 50 more, and all 200 creates under
    `none` still get a descriptor."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    held = [os.open(os.devnull, os.O_RDONLY) for _ in range(100)]
    params = {"files_per_rank": 200, "durability": "none"}
    target = tmp_path / "target"
    target.mkdir()
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (max(held) + 51, hard))
        code = run_job(
            "metadata.create", str(target), params, tmp_path / "out", environ={}
        )
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
        for fd in held:
            os.close(fd)

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    ops = [phase["ops"] for phase in record["phases"]]
    assert (code, record["error"], ops) == (0, None, [200])


FILES = {f"W/rank-00000/f000000{i}" for i in range(3)}


@pytest.mark.parametrize(
    ("scenario", "params", "paths"),
    [
        ("metadata.create", {"files_per_rank": 3}, FILES),
        (
            "metadata.stat",
            {"files_per_rank": 3, "layout": "shared", "hot": True},
            {"W/shared/hot"},
        ),
        ("metadata.stat", {"files_per_rank": 3}, FILES),
        ("metadata.list", {"files_per_rank": 3, "listings": 2}, {"W/rank-00000"}),
        ("metadata.rename", {"files_per_rank": 3}, FILES),
        ("metadata.delete", {"files_per_rank": 3}, FILES),
        (
            "metadata.mkdir",
            {"files_per_rank": 3},
            {f"W/rank-00000/d000000{i}" for i in range(3)},
        ),
        (
            "metadata.mkdir_tree",
            {"tree_depth": 1, "fanout": 2},
            {"W/rank-00000/d0", "W/rank-00000/d1"},
        ),
    ],
)
def test_slow_ops_name_the_entry(
    scenario: str, params: dict[str, Any], paths: set[str], tmp_path: Path
) -> None:
    """Each slow op names the entry its op touched, relative to the target, with W
    for the workdir."""
    out = tmp_path / "out"
    assert run_job(scenario, str(tmp_path), params, out, environ={}) == 0
    [record] = [json.loads(p.read_text()) for p in out.glob("*.json")]
    workdir = f"prism-{record['run_id']}"
    [phase] = record["phases"]
    named = {op["path"] for op in phase["slow_ops"]}
    assert {p.replace(workdir, "W") for p in named} == paths


def test_stat_builds_its_path_outside_the_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Naming the file is not part of the stat. When each name takes 1,000 ns of a
    fake clock, every op's latency is 0 ns, and the phase window still holds the
    three names."""
    clock = FakeClock()
    name = Layout.name

    def slow_name(self: Layout, i: int, kind: str = "f") -> str:
        clock.advance(1000)
        return name(self, i, kind)

    monkeypatch.setattr(Layout, "name", slow_name)
    out = tmp_path / "out"
    params = {"files_per_rank": 3}
    code = run_job("metadata.stat", str(tmp_path), params, out, environ={}, clock=clock)

    [path] = out.glob("*.json")
    [phase] = json.loads(path.read_text())["phases"]
    assert (code, phase["ops"], phase["latency"]["max_ns"], phase["wall_ns"]) == (
        0,
        3,
        0,
        3000,
    )


def test_default_stat_run_names_the_cache_and_outlasts_the_skew() -> None:
    """A default run stats 10,000 files a rank, so at a cached stat of 2 us the phase
    lasts 20 ms and a start skew bound of up to 200 us keeps its timing `good`, and
    what one op is says that the client attribute cache can serve each stat."""
    described = describe("metadata.stat")

    [phase] = described["phases"]
    assert (phase["iterations"], described["workload"]["op_unit"]) == (
        10_000,
        "one file stat, which the client attribute cache can serve",
    )


def test_default_list_run_names_the_cache_and_outlasts_the_skew() -> None:
    """A default run lists one directory of the rank's own files again and again
    after an untimed walk of it, so what one op is says that the client directory
    cache can serve each listing, and the 300 s stonewall keeps its timing `good`
    up to a start skew bound of 3 s."""
    described = describe("metadata.list")

    [phase] = described["phases"]
    assert (phase["stonewall_ns"], described["workload"]["op_unit"]) == (
        300 * 10**9,
        (
            "one directory scan, a full listing of one directory, which the client "
            "directory cache can serve"
        ),
    )


@pytest.mark.parametrize("scenario", ["metadata.create", "metadata.mkdir"])
def test_default_create_and_mkdir_runs_are_fixed_work(scenario: str) -> None:
    """A stonewall phase in which one rank made all its entries while another ran on
    to the stonewall is `work exhausted`, and every plan criterion on it is
    `inconclusive`. A default run sets no stonewall, so a rank that ends first
    leaves a fixed-work phase that a plan can judge, at any rate of the storage. A
    default of 1,000,000 entries under a 300 s stonewall left a phase on storage
    faster than 3,333 ops/s a rank `work exhausted` when another rank was slower."""
    cls = load_scenario(scenario)
    [spec] = cls().phases(cls.Params())
    # The runner counts a rank as exhausted only in a stonewall phase, by whether
    # its ops ended before the stonewall.
    exhausted = None if spec.stonewall_ns is None else 1
    one_ran_out = SimpleNamespace(
        stonewall_ns=spec.stonewall_ns,
        wall_ns=spec.stonewall_ns or 10**12,
        exhausted_ranks=exhausted,
        world_size=2,
    )

    assert (spec.stonewall_ns, fixed_work(one_ran_out)) == (None, True)


def run_on_3_ranks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str = "metadata.create",
    params: dict[str, Any] | None = None,
) -> tuple[dict[int, int], dict[str, Any]]:
    """Run `scenario`, by default `metadata.create` with the `shared` layout, on
    three thread ranks over loopback, and return the exit code of each rank that
    returned, and the record."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))

    def rank_main(rank: int, rdzv: str) -> int:
        return run_job(
            scenario,
            str(tmp_path),
            params or {"files_per_rank": 5, "layout": "shared"},
            tmp_path / "out",
            environ={
                "PRISM_RANK": str(rank),
                "PRISM_WORLD_SIZE": "3",
                "PRISM_RDZV": rdzv,
            },
        )

    codes = run_thread_ranks(3, rank_main)
    [path] = (tmp_path / "out").glob("*.json")
    return codes, json.loads(path.read_text())


class ListingInVerify:
    """An `os` that fails any directory listing a rank makes inside `verify`."""

    def __init__(self) -> None:
        self.verifying = threading.local()

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def scandir(self, path: str) -> Any:
        if getattr(self.verifying, "on", False):
            raise AssertionError(f"verify listed {path}")
        return os.scandir(path)


@pytest.mark.parametrize(
    ("scenario", "params", "ops"),
    [
        ("metadata.create", SHARED, 15),
        ("metadata.stat", SHARED, 15),
        ("metadata.stat", {**SHARED, "names": "missing", "stat_peer": 1}, 15),
        ("metadata.list", {**SHARED, "listings": 2}, 6),
        ("metadata.rename", SHARED, 15),
        ("metadata.rename", {**SHARED, "file_size": "4KiB"}, 15),
        ("metadata.delete", SHARED, 15),
        ("metadata.mkdir", SHARED, 15),
        ("metadata.mkdir_tree", {"tree_depth": 2, "fanout": 2, "layout": "shared"}, 18),
    ],
)
def test_shared_layout_across_ranks(
    scenario: str,
    params: dict[str, Any],
    ops: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guard = ListingInVerify()
    monkeypatch.setattr(prism_bench.scenarios.metadata, "os", guard)
    cls = load_scenario(scenario)
    verify = cls.verify

    def verify_unlisted(self: Scenario[Any], ctx: RunContext, params: Any) -> None:
        guard.verifying.on = True
        try:
            verify(self, ctx, params)
        finally:
            guard.verifying.on = False

    monkeypatch.setattr(cls, "verify", verify_unlisted)

    codes, record = run_on_3_ranks(tmp_path, monkeypatch, scenario, params)

    [phase] = record["phases"]
    assert (codes, record["status"], phase["ops"]) == ({0: 0, 1: 0, 2: 0}, "ok", ops)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


class LstatCount:
    """An `os` that counts each `lstat`."""

    def __init__(self) -> None:
        self.lstats = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def lstat(self, path: str) -> os.stat_result:
        self.lstats += 1
        return os.lstat(path)


@pytest.mark.parametrize(
    ("scenario", "params", "expected"),
    [
        ("metadata.create", {"files_per_rank": 10_000}, 2),
        ("metadata.mkdir", {"files_per_rank": 10_000}, 2),
        ("metadata.mkdir_tree", {"tree_depth": 6, "fanout": 4}, 2),
        ("metadata.stat", {"files_per_rank": 10_000, "names": "missing"}, 1),
    ],
)
def test_shared_verify_looks_up_only_reached_names(
    scenario: str,
    params: dict[str, Any],
    expected: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 1 ns stonewall stops the phase after op 0, so verify looks up only the names
    the phase could have reached, not every name up to the cap: op 0's, and the
    next one too for a scenario that makes entries."""
    cls = load_scenario(scenario)
    verify = cls.verify
    lookups: list[int] = []

    def counted_verify(self: Scenario[Any], ctx: RunContext, params: Any) -> None:
        count = LstatCount()
        with monkeypatch.context() as m:
            m.setattr(prism_bench.scenarios.metadata, "os", count)
            verify(self, ctx, params)
        lookups.append(count.lstats)

    monkeypatch.setattr(cls, "verify", counted_verify)
    params = {**params, "layout": "shared", "duration_s": 1e-9}

    code = run_job(scenario, str(tmp_path), params, tmp_path / "out", environ={})

    assert (code, lookups) == (0, [expected])


def test_lost_rank_under_shared_layout_still_writes_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_phase = CreateScenario.run_phase
    # Rank 2 drops its link only once ranks 0 and 1 have created their files.
    created = threading.Barrier(3, timeout=HANG_S)

    def rank2_dies(
        self: CreateScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        params: CreateParams,
        rec: Recorder,
    ) -> None:
        if ctx.rank.rank == 2:
            created.wait()
            ctx.comm.close()
            raise RankGone
        try:
            run_phase(self, phase, ctx, params, rec)
        except BaseException:
            # An error of a survivor then ends rank 2's wait at once, so the test
            # reports it and not a wait that timed out.
            created.abort()
            raise
        created.wait()

    monkeypatch.setattr(CreateScenario, "run_phase", rank2_dies)

    codes, record = run_on_3_ranks(tmp_path, monkeypatch)
    assert (codes, record["error"]) == (
        {0: 4, 1: 4},
        {"kind": "rank_lost", "message": "lost rank 2", "rank": 2, "capability": None},
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "out",
        f"prism-{record['run_id']}",
    ]


@pytest.mark.parametrize(
    ("layout", "victim"),
    [("per_rank", "rank-00000/f0000002"), ("shared", "shared/r00000-f0000002")],
)
def test_stat_peer_stats_files_another_rank_created(
    layout: str, victim: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = StatScenario.setup

    def rank0_loses_a_file(
        self: StatScenario, ctx: RunContext, params: StatParams
    ) -> None:
        setup(self, ctx, params)
        if ctx.rank.rank == 0:
            os.unlink(ctx.target / f"prism-stat-{ctx.run_id}" / victim)

    monkeypatch.setattr(StatScenario, "setup", rank0_loses_a_file)
    # Only rank 2 stats rank 0's files, since (2 + 4) % 3 == 0.
    params = {"files_per_rank": 5, "layout": layout, "stat_peer": 4}

    codes, record = run_on_3_ranks(tmp_path, monkeypatch, "metadata.stat", params)

    error = record["error"]
    assert (codes, error["kind"], error["rank"]) == (
        {0: 4, 1: 4, 2: 4},
        "scenario_error",
        2,
    )
    assert error["message"].endswith(f"/prism-stat-{record['run_id']}/{victim}'")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


MISSING = {"files_per_rank": 5, "names": "missing"}


def test_names_missing_counts_every_stat(tmp_path: Path) -> None:
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()

    code = run_job("metadata.stat", str(target), MISSING, out, environ={})

    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    [phase] = record["phases"]
    assert (code, phase["name"], phase["ops"], phase["errno_counts"]) == (
        0,
        "stat",
        5,
        {},
    )
    assert record["workload"]["phase_op_unit"]["stat"] == (
        "one stat of a name that does not exist"
    )
    assert list(target.iterdir()) == []


@pytest.mark.parametrize(
    ("params", "step", "victim", "message"),
    [
        pytest.param(
            MISSING,
            "setup",
            "rank-00000/m0000002",
            "missing name {root}/rank-00000/m0000002 existed; rank 0 also failed, "
            "verify_mismatch: 1 of 5 missing names existed during the phase, first "
            "{root}/rank-00000/m0000002",
            id="during",
        ),
        pytest.param(
            MISSING,
            "run_phase",
            "rank-00000/m0000002",
            "expected 0 entries in {root}/rank-00000: 0 missing [], "
            "1 unexpected ['m0000002']",
            id="after",
        ),
        pytest.param(
            {**MISSING, "layout": "shared"},
            "run_phase",
            "shared/r00000-m0000002",
            "expected 0 entries in {root}/shared: 0 missing [], "
            "1 unexpected ['r00000-m0000002']",
            id="after_shared",
        ),
    ],
)
def test_names_missing_found_fails_verify(
    params: dict[str, Any],
    step: str,
    victim: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A name made before the phase is found by its stat, which witnesses it
    first, so its words lead, and then by verify, and one made after the phase is
    found by verify's lookup."""
    original = getattr(StatScenario, step)

    def step_then_create(self: StatScenario, *args: Any) -> None:
        original(self, *args)
        ctx = next(a for a in args if isinstance(a, RunContext))
        (ctx.workdir / victim).touch()

    monkeypatch.setattr(StatScenario, step, step_then_create)
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()

    code = run_job("metadata.stat", str(target), params, out, environ={})

    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    root = target / f"prism-{record['run_id']}"
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        "verify_mismatch",
        message.format(root=root),
    )
    assert list(target.iterdir()) == []


def test_two_names_missing_found_by_the_phase_count_in_its_one_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two names made before the phase are each found by their stat, and the
    phase judges both in its one check, so the first leads and verify's count of
    both follows."""
    original = StatScenario.setup

    def setup_then_create(self: StatScenario, ctx: RunContext, params: Any) -> None:
        original(self, ctx, params)
        for name in ("m0000001", "m0000003"):
            (ctx.workdir / "rank-00000" / name).touch()

    monkeypatch.setattr(StatScenario, "setup", setup_then_create)
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()

    code = run_job("metadata.stat", str(target), MISSING, out, environ={})

    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    root = target / f"prism-{record['run_id']}/rank-00000"
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        "verify_mismatch",
        (
            f"missing name {root}/m0000001 existed; rank 0 also failed, "
            "verify_mismatch: 2 of 5 missing names existed during the phase, first "
            f"{root}/m0000001"
        ),
    )


def test_names_missing_found_survives_a_failed_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing name that the phase's stat finds is wrong data that the rank
    witnesses, so the run still fails with `verify_mismatch` when the phase then
    fails and no verify runs."""
    original = StatScenario.setup

    def setup_then_create(self: StatScenario, ctx: RunContext, params: Any) -> None:
        original(self, ctx, params)
        (ctx.workdir / "rank-00000/m0000002").touch()

    monkeypatch.setattr(StatScenario, "setup", setup_then_create)
    fail_after_phase(monkeypatch, StatScenario, "stat")
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()

    code = run_job("metadata.stat", str(target), MISSING, out, environ={})

    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    root = target / f"prism-{record['run_id']}"
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        "verify_mismatch",
        f"missing name {root}/rank-00000/m0000002 existed{AFTER_PHASE}",
    )


def test_a_failure_under_a_target_list_names_no_group_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a target list each target's group of ranks has its own rank 0, so job
    rank 2, the first rank of target b's nodes, is rank 0 of its group. A name
    made in its directory after the phase fails the run under job rank 2, in
    words that name the directory and no rank, which would be the group's."""
    original = StatScenario.run_phase

    def phase_then_create(self: StatScenario, *args: Any) -> None:
        original(self, *args)
        ctx = next(a for a in args if isinstance(a, RunContext))
        if int(threading.current_thread().name.removeprefix("rank")) == 2:
            (ctx.workdir / "rank-00000/m0000002").touch()

    monkeypatch.setattr(StatScenario, "run_phase", phase_then_create)
    targets = [tmp_path / "a", tmp_path / "b"]
    for target in targets:
        target.mkdir()
    job = JobSpec(
        job_id="0123456789ab",
        scenario="metadata.stat",
        params=MISSING,
        target=[str(t) for t in targets],
        ranks=4,
        repeat_index=0,
    )
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": "4",
            "PRISM_LOCAL_RANK": str(rank % 2),
            "PRISM_LOCAL_WORLD_SIZE": "2",
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            "metadata.stat", job.target, MISSING, out, environ=environ, job=job
        )

    codes = run_thread_ranks(4, rank_main)
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    root = targets[1] / f"prism-{record['run_id']}"
    assert (codes, record["error"]) == (
        dict.fromkeys(range(4), 4),
        {
            "kind": "verify_mismatch",
            "message": f"expected 0 entries in {root}/rank-00000: 0 missing [], 1 "
            "unexpected ['m0000002']",
            "rank": 2,
            "capability": None,
        },
    )


def _touch(path: str) -> Callable[[Path], None]:
    return lambda workdir: (workdir / path).touch()


def _remove(path: str) -> Callable[[Path], None]:
    return lambda workdir: (workdir / path).unlink()


@pytest.mark.parametrize(
    ("scenario", "params", "before", "after", "found"),
    [
        pytest.param(
            "metadata.stat",
            {"hot": True, "layout": "shared", "files_per_rank": 2},
            None,
            _remove("shared/hot"),
            [("verify", "{w}/shared/hot is missing")],
            id="hot-missing",
        ),
        pytest.param(
            "metadata.stat",
            {"names": "missing", "files_per_rank": 3},
            _touch("rank-00000/m0000001"),
            None,
            [
                ("stat", "missing name {w}/rank-00000/m0000001 existed"),
                (
                    "verify",
                    (
                        "1 of 3 missing names existed during the phase, first "
                        "{w}/rank-00000/m0000001"
                    ),
                ),
            ],
            id="missing-found",
        ),
        pytest.param(
            "metadata.list",
            {"files_per_rank": 2, "listings": 1, "duration_s": None},
            _touch("rank-00000/extra"),
            _remove("rank-00000/extra"),
            [
                ("list", "a listing of {w}/rank-00000 saw 3 entries, not 2"),
                ("verify", "a listing of {w}/rank-00000 saw 3 entries, not 2"),
            ],
            id="list-count",
        ),
    ],
)
def test_verify_records_its_finding_and_raises_nothing(
    tmp_path: Path,
    scenario: str,
    params: dict[str, Any],
    before: Callable[[Path], None] | None,
    after: Callable[[Path], None] | None,
    found: list[tuple[str, str]],
) -> None:
    """A finding of a phase or of verify is wrong data that the rank's store keeps,
    in the stage that judged it, and `verify` raises nothing for it, so no later
    step can drop it."""
    clock = FakeClock()
    ctx = RunContext(
        RankContext.resolve({}), LocalComm(), clock, clock.advance, tmp_path, "r1"
    )
    ctx.workdir.mkdir()
    cls = load_scenario(scenario)
    run, spec = cls(), cls.Params.model_validate(params)
    run.setup(ctx, spec)
    if before is not None:
        before(ctx.workdir)
    for phase in run.phases(spec):
        rec = Recorder(clock, rank=0, name=phase.name, kind=phase.kind, t0_ns=0)
        run.run_phase(phase, ctx, spec, rec)
    if after is not None:
        after(ctx.workdir)

    got = run.verify(ctx, spec)

    own, _ = findings(ctx.store)
    wrong = [(f.stage, kept.first) for f, kept in own.items() if f.kind == "wrong"]
    assert (got, wrong) == (
        None,
        [(stage, words.format(w=ctx.workdir)) for stage, words in found],
    )


class StaleStat:
    """An `os` whose `stat` of one path raises ESTALE."""

    def __init__(self, path: str) -> None:
        self.path = path

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def stat(self, path: str) -> os.stat_result:
        if path.endswith(self.path):
            raise OSError(errno.ESTALE, os.strerror(errno.ESTALE), path)
        return os.stat(path)


def test_names_missing_fails_on_any_error_but_enoent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        prism_bench.scenarios.metadata, "os", StaleStat("rank-00000/m0000002")
    )
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()

    code = run_job("metadata.stat", str(target), MISSING, out, environ={})

    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    victim = target / f"prism-{record['run_id']}/rank-00000/m0000002"
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        "scenario_error",
        f"[Errno {errno.ESTALE}] {os.strerror(errno.ESTALE)}: '{victim}'",
    )


def test_names_existing_shares_cells_with_older_records() -> None:
    """A version 2 record from before `names` existed stats existing files, so it
    pools with `names=existing` and not with `names=missing`."""
    base: dict[str, Any] = {"files_per_rank": 5}
    records = [
        make_record(
            make_phase([(1, 10**9, 0, 5)], name="stat"),
            scenario="metadata.stat",
            params=params,
            started_at=T0 + timedelta(minutes=minute),
        ).model_copy(update={"scenario_version": 2})
        for minute, params in enumerate(
            [base, base | {"names": "existing"}, base | {"names": "missing"}]
        )
    ]
    cells = [r.cell for r in build_summary(records).runs]
    assert cells[0] == cells[1] != cells[2]


def test_revisit_null_shares_cells_with_older_records() -> None:
    """A version 4 record from before `revisit_s` existed stats without revisits, so
    it pools with `revisit_s` null and not with a revisit run."""
    base: dict[str, Any] = {"files_per_rank": 5}
    records = [
        make_record(
            make_phase([(1, 10**9, 0, 5)], name="stat"),
            scenario="metadata.stat",
            params=params,
            started_at=T0 + timedelta(minutes=minute),
        ).model_copy(update={"scenario_version": 4})
        for minute, params in enumerate(
            [
                base,
                base | {"names": "existing", "revisit_s": None},
                base | {"revisit_s": [1.0]},
            ]
        )
    ]
    cells = [r.cell for r in build_summary(records).runs]
    assert cells[0] == cells[1] != cells[2]


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {**MISSING, "layout": "shared", "hot": True},
            "names=missing needs hot=false",
        ),
        ({**MISSING, "file_size": 4096}, "file_size does not apply with names=missing"),
    ],
)
def test_names_missing_params_rejected(
    params: dict[str, Any], message: str, tmp_path: Path
) -> None:
    with pytest.raises(UsageError, match=message) as raised:
        run_job("metadata.stat", str(tmp_path), params, tmp_path / "out", environ={})

    assert raised.value.kind is ErrorKind.VALIDATION


@pytest.mark.parametrize(
    ("scenario", "params", "ops", "built"),
    [
        ("metadata.mkdir_tree", {"tree_depth": 2, "fanout": 2}, 6, "_paths"),
        (
            "metadata.list",
            {"tree_depth": 2, "fanout": 2, "files_per_rank": 3, "listings": 1},
            7,
            "_seen",
        ),
    ],
)
def test_tree_phase_builds_no_paths(
    scenario: str,
    params: dict[str, Any],
    ops: int,
    built: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Building the tree's paths, or the listing's count sets, is not an op, so it
    stays out of the phase window: the phase keeps what setup built."""
    cls = load_scenario(scenario)
    run_phase = cls.run_phase
    kept: list[bool] = []

    def run_phase_without_tree(self: Scenario[Any], *args: Any) -> None:
        before = getattr(self, built)
        with monkeypatch.context() as m:
            m.setattr(prism_bench.scenarios.metadata, "_tree", None)
            run_phase(self, *args)
        kept.append(getattr(self, built) is before)

    monkeypatch.setattr(cls, "run_phase", run_phase_without_tree)

    code = run_job(scenario, str(tmp_path), params, tmp_path / "out", environ={})

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    [phase] = record["phases"]
    assert (code, record["status"], phase["ops"], kept) == (0, "ok", ops, [True])


def test_list_tree_walk(tmp_path: Path) -> None:
    code = run_job(
        "metadata.list",
        str(tmp_path),
        {"tree_depth": 2, "fanout": 3, "files_per_rank": 5, "listings": 2},
        tmp_path / "out",
        environ={},
    )

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    [phase] = record["phases"]
    assert (code, record["status"], phase["ops"], phase["latency"]["n"]) == (
        0,
        "ok",
        26,
        26,
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


def test_list_checks_only_entry_counts_below_the_rank_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify accepts a leaf rename and an extra file beside the scan directories
    but rejects an extra file inside a scanned directory."""
    verify = ListScenario.verify

    def rename_leaf_file(
        self: ListScenario, ctx: VerifyContext, params: ListParams
    ) -> None:
        path = ctx.workdir / "rank-00000/d0/d0/f0000000"
        renamed = path.rename(path.with_name("renamed"))
        try:
            verify(self, ctx, params)
        finally:
            renamed.rename(path)

    def plant_foreign(
        self: ListScenario, ctx: VerifyContext, params: ListParams
    ) -> None:
        scanned = Path(self._dirs[0])
        parent = {"shared": scanned, "per_rank": scanned.parent}[params.layout]
        foreign = parent / "foreign"
        foreign.touch()
        try:
            verify(self, ctx, params)
        finally:
            foreign.unlink()

    tree = {
        "layout": "per_rank",
        "tree_depth": 2,
        "fanout": 1,
        "files_per_rank": 1,
        "listings": 1,
        "duration_s": None,
    }
    scan = {"scan_rate": 20, "duration_s": 0.3, "dirs": 2, "entries_per_dir": 2}
    codes = []
    for name, params, wrapped in (
        ("tree", tree, rename_leaf_file),
        ("shared", {**scan, "layout": "shared"}, plant_foreign),
        ("per_rank", {**scan, "layout": "per_rank"}, plant_foreign),
    ):
        target = tmp_path / name
        target.mkdir()
        monkeypatch.setattr(ListScenario, "verify", wrapped)
        clock = TickingClock()
        codes.append(
            run_job(
                "metadata.list",
                str(target),
                params,
                target / "out",
                environ={},
                clock=clock,
                sleep=clock.advance,
            )
        )
    doc = " ".join((ListScenario.__doc__ or "").split())
    assert (
        codes,
        "a deeper directory of a tree being checked only by the counts its listings saw"
        in doc,
        "misses an entry under any other name" in doc,
        "each directory the rank scanned, and under `dataset_dir` "
        "each directory the run built, holds exactly its files" in doc,
        "each directory holds exactly what setup made" in doc,
    ) == ([0, 4, 0], True, True, True, False)


MS = 1_000_000


def run_scans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    scan_ns: int | list[int],
    rank: int = 0,
    world: int = 1,
    late_ns: int = 0,
    stall_ns: int = 0,
) -> tuple[list[tuple[int, str]], Recorder, ScanTally, int]:
    """Run the scan phase of rank `rank` of `world` in this process on a `FakeClock`
    whose sleeps advance it exactly, with each `os.scandir` of the phase taking
    `scan_ns`, or the next time of a list. The first sleep wakes `late_ns` late, and
    the rank stalls `stall_ns` between `t0`, at 0, and its loop. Then run the calls
    it deferred, as the runner does after `t1`, verify, and the calls queued for
    after every rank's verify. Return each scan's start time and directory name, the
    recorder, the rank's tally, and the clock at the end of the phase."""
    env = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": str(world), "PRISM_RDZV": "h:1"}
    clock = FakeClock()
    lateness = iter([late_ns])

    def sleep(ns: int) -> None:
        clock.advance(ns + next(lateness, 0))

    ctx = RunContext(
        RankContext.resolve(env if world > 1 else {}),
        LocalComm(),
        clock,
        sleep,
        tmp_path,
        "r1",
    )
    ctx.workdir.mkdir()
    model = ListParams.model_validate(params)
    scenario = ListScenario()
    scenario.setup(ctx, model)
    [phase] = scenario.phases(model)
    scans: list[tuple[int, str]] = []
    scandir = os.scandir
    times = iter(scan_ns) if isinstance(scan_ns, list) else itertools.repeat(scan_ns)

    def slow_scandir(path: str) -> Any:
        scans.append((clock.now_ns(), os.path.basename(path)))
        clock.advance(next(times))
        return scandir(path)

    rec = Recorder(clock, rank=rank, name="list", kind=phase.kind, t0_ns=0)
    clock.advance(stall_ns)
    with monkeypatch.context() as m:
        m.setattr(os, "scandir", slow_scandir)
        scenario.run_phase(phase, ctx, model, rec)
    end = clock.now_ns()
    for call in ctx.deferred_calls:
        call()
    scenario.verify(ctx, model)
    for call in ctx.verified_calls:
        call()
    return scans, rec, ctx.scan_tallies["list"], end


PACED = {"scan_rate": 10, "duration_s": 1, "entries_per_dir": 3, "dirs": 10}
EVERY_100_MS = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900]


@pytest.mark.parametrize(
    ("scan_ns", "starts", "response_ms", "per_entry_ns"),
    [
        pytest.param(10 * MS, EVERY_100_MS, [10] * 10, [3_333_333] * 10, id="on_time"),
        pytest.param(
            [(k + 1) * MS for k in range(10)],
            EVERY_100_MS,
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [333_333, 666_666, 1_000_000, 1_333_333, 1_666_666]
            + [2_000_000, 2_333_333, 2_666_666, 3_000_000, 3_333_333],
            id="uneven_scans",
        ),
        pytest.param(
            250 * MS,
            [0, 250, 500, 750],
            [250, 400, 550, 700],
            [83_333_333] * 4,
            id="slow_server",
        ),
    ],
)
def test_scans_hold_their_schedule_and_time_from_due(
    scan_ns: int | list[int],
    starts: list[int],
    response_ms: list[int],
    per_entry_ns: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scans start at their due times, 100 ms apart at 10 scans/s. A scan's response
    runs from its due time to its end, so a server slower than the schedule shows
    as longer responses, and its time per entry runs from its start. The scans that
    the stonewall cut are not run, and the window lasts at least the stonewall."""
    scans, rec, tally, end = run_scans(tmp_path, monkeypatch, PACED, scan_ns)

    assert [t // MS for t, _ in scans] == starts
    assert tally == ScanTally(
        scan_rate=10,
        due=10,
        entries=3 * len(starts),
        response_ns=[r * MS for r in response_ms],
        per_entry_ns=per_entry_ns,
    )
    assert (rec.finish(end).ops, end) == (len(starts), 1000 * MS)


def test_paced_scans_with_stat_entries_stat_every_listed_entry_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `stat_entries`, a paced rank still runs every scan due, 10 at 10
    scans/s over 1 s, and each scan lstats every entry it listed, 3 per directory,
    once."""
    stats: list[str] = []
    stat = os.stat

    def counted_stat(path: Any, *, follow_symlinks: bool = True) -> os.stat_result:
        if not follow_symlinks:
            stats.append(os.path.relpath(path, tmp_path))
        return stat(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "stat", counted_stat)
    params = {**PACED, "stat_entries": True}

    scans, rec, tally, end = run_scans(tmp_path, monkeypatch, params, 10 * MS)

    assert (rec.finish(end).ops, tally.due, tally.entries) == (10, 10, 30)
    assert sorted(stats) == sorted(
        f"prism-list-r1/rank-00000/{d}/f{i:07d}" for _, d in scans for i in range(3)
    )


@pytest.mark.parametrize(
    ("scan_rate", "duration_s", "starts"),
    [
        (2.5, 1, [0, 400, 800]),
        (10, 0.3, [0, 100, 200]),
        (3, 0.5, [0, 333]),
        (0.4, 2.5, [0]),
        (1.1, 10, [0, 909, 1818, 2727, 3636, 4545, 5454, 6363, 7272, 8181, 9090]),
        (0.1, 300, list(range(0, 300_000, 10_000))),
        (0.07, 100, [0, 14285, 28571, 42857, 57142, 71428, 85714]),
    ],
)
def test_scan_k_is_due_at_k_over_scan_rate_before_the_stonewall(
    scan_rate: float,
    duration_s: float,
    starts: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job runs every scan k whose due time `k / scan_rate` comes before the
    stonewall, so the schedule never asks for less than `scan_rate`, and a due time
    that equals the stonewall, 300 ms at 10 scans/s over 0.3 s, is not a scan. Due
    times come from the decimal `scan_rate`, not its float. The floats of 0.4, 1.1,
    and 0.1 are a little larger. With them every due time on a whole nanosecond
    would come 1 ns early, and the scan due at the stonewall would run. In float
    arithmetic, 0.07 scans/s for 100 s comes to 7.000000000000001 scans, which
    would round up to 8."""
    params = {**PACED, "scan_rate": scan_rate, "duration_s": duration_s}

    scans, _, tally, _ = run_scans(tmp_path, monkeypatch, params, MS)

    [phase] = ListScenario().phases(ListParams.model_validate(params))
    assert [t // MS for t, _ in scans] == starts
    assert (phase.iterations, tally.due) == (len(starts), len(starts))


@pytest.mark.parametrize(
    ("rank", "world", "late_ms", "stall_ms", "starts", "end_ms"),
    [
        pytest.param(0, 1, 1000, 0, [0], 1100, id="late_wakeup"),
        pytest.param(1, 2, 1000, 0, [], 1100, id="late_first_wakeup"),
        pytest.param(0, 1, 0, 1000, [1000], 1000, id="loop_after_stonewall"),
    ],
)
def test_no_scan_starts_at_or_after_the_stonewall(
    rank: int,
    world: int,
    late_ms: int,
    stall_ms: int,
    starts: list[int],
    end_ms: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rank starts no scan at or after the 1,000 ms stonewall, even when its sleep
    wakes late, so `done` counts only the scans started before it. The scan due at
    `t0` is the exception and always runs, as `op_range` always yields op 0. At 10
    scans/s, rank 0's sleep to 100 ms wakes at 1,100 ms, so scan 0 alone runs. Rank
    1 of 2, whose first scan is due at 100 ms, wakes at 1,100 ms and runs none.
    Rank 0, reaching its loop 1,000 ms after `t0`, runs scan 0 and no other."""
    scans, rec, tally, end = run_scans(
        tmp_path,
        monkeypatch,
        PACED,
        0,
        rank=rank,
        world=world,
        late_ns=late_ms * MS,
        stall_ns=stall_ms * MS,
    )

    assert [t // MS for t, _ in scans] == starts
    assert (len(tally.response_ns), rec.finish(end).ops, end) == (
        len(starts),
        len(starts),
        end_ms * MS,
    )


def run_paced_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    scan_ns: int | list[int],
) -> tuple[int, dict[str, Any]]:
    """Run `metadata.list` with `params` through `run_job` on a `FakeClock` that its
    sleeps advance, with each `os.scandir` of the phase taking `scan_ns`, or the
    next time of a list, and return the exit code and the record."""
    clock = FakeClock()
    scandir, run_phase = os.scandir, ListScenario.run_phase
    times = iter(scan_ns) if isinstance(scan_ns, list) else itertools.repeat(scan_ns)
    in_phase = [False]

    def slow_scandir(path: Any = ".") -> Any:
        if in_phase[0]:
            clock.advance(next(times))
        return scandir(path)

    def timed_run_phase(self: ListScenario, *args: Any) -> None:
        in_phase[0] = True
        try:
            run_phase(self, *args)
        finally:
            in_phase[0] = False

    monkeypatch.setattr(os, "scandir", slow_scandir)
    monkeypatch.setattr(ListScenario, "run_phase", timed_run_phase)
    out = tmp_path / "out"
    code = run_job(
        "metadata.list",
        str(tmp_path),
        params,
        out,
        environ={},
        clock=clock,
        sleep=clock.advance,
    )
    [path] = out.glob("*.json")
    return code, json.loads(path.read_text())


def test_record_scans_time_every_scan_from_its_due_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record's `scans` holds the scans due and done, the entries listed, the
    achieved rate, and nearest-rank percentiles of each scan's response from its
    due time and its time per entry. Scans of 1 to 10 ms over 3 entries give a p50
    of 5 ms and a p90 of 9 ms, p99 is null under 100 scans, and a local target has
    no NFS metadata ops."""
    code, record = run_paced_job(
        tmp_path, monkeypatch, PACED, [(k + 1) * MS for k in range(10)]
    )

    [phase] = record["phases"]
    assert (code, phase["wall_ns"], phase["ops"]) == (0, 1000 * MS, 10)
    assert phase["scans"] == {
        "scan_rate": 10.0,
        "due": 10,
        "done": 10,
        "entries": 30,
        "scans_per_s": 10.0,
        "response": {"p50_ns": 5 * MS, "p90_ns": 9 * MS, "p99_ns": None},
        "per_entry": {"p50_ns": 1_666_666, "p90_ns": 3_000_000, "p99_ns": None},
        "md_ops_per_s": None,
    }
    assert [c["per_call"] for c in phase["client"]] == [None]
    assert phase_caveats(PhaseRecord.model_validate(phase)) == ()


@pytest.mark.parametrize(
    ("scan_ms", "done", "wall_ms", "caveats"),
    [(50, 20, 1000, ()), (52, 20, 1040, ()), (53, 19, 1007, ("rate missed",))],
)
def test_rate_missed_below_19_20ths_of_scan_rate(
    scan_ms: int,
    done: int,
    wall_ms: int,
    caveats: tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A phase misses the rate when its scans done over its wall fall below 19/20 of
    `scan_rate`. At 20 scans/s for 1 s, scans of 52 ms run late but all 20 start
    before the stonewall, the last ending at 1,040 ms, 19.2 scans/s. Scans of 53
    ms start 19, the last ending at 1,007 ms, 18.9 scans/s, which `prism report`
    shows in the phase's timing cell."""
    params = {**PACED, "scan_rate": 20, "dirs": 20}

    _, record = run_paced_job(tmp_path, monkeypatch, params, scan_ms * MS)

    [phase] = record["phases"]
    scans = phase["scans"]
    assert (scans["due"], scans["done"], phase["wall_ns"]) == (20, done, wall_ms * MS)
    assert scans["scans_per_s"] == done * 10**9 / (wall_ms * MS)
    assert phase_caveats(PhaseRecord.model_validate(phase)) == caveats
    report = render_text([RunRecord.model_validate(record)])
    assert ("good; rate missed" in report) == bool(caveats)


def test_per_call_values_use_each_nodes_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each node's directory-listing ops get their calls per second, entries per
    call, and reply bytes, round trip, and execute time per call, from the entries
    that the node's ranks listed. Rank 0 on node 0 runs scans 0 and 2 over 3
    entries each, and rank 1 on node 1 runs scan 1. The record's `scans` pools the
    3 scans of both ranks, and `md_ops_per_s` sums every node's metadata calls,
    here 7 and 4. Each rate is over the `interval_ns` of the client readings that
    counted its calls, which hold more than the phase's `wall_ns`."""
    after = {
        "rank0": {
            "GETATTR": NfsOp(5, 5, 500, 500, 0, 5, 5, 0),
            "READDIRPLUS": NfsOp(2, 2, 400, 4000, 0, 6, 8, 0),
        },
        "rank1": {
            "READDIR": NfsOp(1, 1, 100, 500, 0, 2, 2, 0),
            "READDIRPLUS": NfsOp(3, 3, 300, 3000, 0, 3, 6, 0),
        },
    }
    readings: Counter[str] = Counter()

    def read_client(mount: MountEntry) -> ClientReading:
        name = threading.current_thread().name
        readings[name] += 1
        ops = after[name]
        if readings[name] % 2:
            ops = {op: NfsOp(0, 0, 0, 0, 0, 0, 0, 0) for op in ops}
        return ClientReading(ops, None)

    monkeypatch.setattr(prism_bench.runner, "read_mount_ops", lambda _: None)
    monkeypatch.setattr(prism_bench.runner, "read_client", read_client)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    params = {**PACED, "duration_s": 0.3}

    def rank_main(rank: int, rdzv: str) -> int:
        # Each rank paces its scans on its own clock, which only its readings and
        # sleeps move, so no host stall drops a scan.
        clock = TickingClock()
        return run_job(
            "metadata.list",
            str(tmp_path),
            params,
            tmp_path / "out",
            environ={
                "PRISM_RANK": str(rank),
                "PRISM_WORLD_SIZE": "2",
                "PRISM_LOCAL_RANK": "0",
                "PRISM_LOCAL_WORLD_SIZE": "1",
                "PRISM_RDZV": rdzv,
            },
            clock=clock,
            sleep=clock.advance,
        )

    codes = run_thread_ranks(2, rank_main)

    [path] = (tmp_path / "out").glob("*.json")
    [phase] = json.loads(path.read_text())["phases"]
    span = {c["node"]: c["interval_ns"] / 10**9 for c in phase["client"]}
    per_call = {
        (c["node"], op): {
            **v,
            "calls_per_s": round(v["calls_per_s"] * span[c["node"]], 9),
        }
        for c in phase["client"]
        for op, v in (c["per_call"] or {}).items()
    }
    assert min(span.values()) * 10**9 > phase["wall_ns"]
    scans = phase["scans"]
    assert (codes, scans["due"], scans["done"], scans["entries"]) == (
        {0: 0, 1: 0},
        3,
        3,
        9,
    )
    assert per_call == {
        (0, "READDIRPLUS"): {
            "calls_per_s": 2,
            "entries_per_call": 3.0,
            "bytes_recv_per_call": 2000.0,
            "rtt_per_call_ns": 3e6,
            "execute_per_call_ns": 4e6,
        },
        (1, "READDIR"): {
            "calls_per_s": 1,
            "entries_per_call": 3.0,
            "bytes_recv_per_call": 500.0,
            "rtt_per_call_ns": 2e6,
            "execute_per_call_ns": 2e6,
        },
        (1, "READDIRPLUS"): {
            "calls_per_s": 3,
            "entries_per_call": 1.0,
            "bytes_recv_per_call": 1000.0,
            "rtt_per_call_ns": 1e6,
            "execute_per_call_ns": 2e6,
        },
    }
    assert round(scans["md_ops_per_s"] - 7 / span[0] - 4 / span[1], 9) == 0


@pytest.mark.parametrize(
    ("layout", "dirs", "built"),
    [
        (
            "per_rank",
            ["d0000000", "d0000001", "d0000002", "d0000000", "d0000001"],
            ["d0000000", "d0000001", "d0000002"],
        ),
        (
            "shared",
            ["d0000001", "d0000003", "d0000001", "d0000003", "d0000001"],
            ["d0000001", "d0000003"],
        ),
    ],
)
def test_rank_takes_every_world_size_th_scan(
    layout: str,
    dirs: list[str],
    built: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 1 of 2 runs job scans 1, 3, 5, 7, and 9, each due at k / scan_rate, on
    its own directories in turn under `per_rank` and on directory k % dirs of the
    shared set under `shared`, where it builds the directories j with j % 2 == 1."""
    params = {**PACED, "dirs": 3 if layout == "per_rank" else 4, "layout": layout}

    scans, _, tally, _ = run_scans(tmp_path, monkeypatch, params, MS, rank=1, world=2)

    assert scans == [(t * MS, d) for t, d in zip([100, 300, 500, 700, 900], dirs)]
    assert (tally.due, len(tally.response_ns)) == (5, 5)
    root = (
        tmp_path
        / "prism-list-r1"
        / ("rank-00001" if layout == "per_rank" else "shared")
    )
    assert sorted(p.name for p in root.iterdir()) == built


@pytest.mark.parametrize(
    ("layout", "rank", "manifest"),
    [
        ("shared", 0, "shared/prism-list-dataset.json"),
        ("shared", 1, None),
        ("per_rank", 1, "rank-00001/prism-list-dataset.json"),
    ],
)
def test_one_owner_writes_a_kept_manifest(
    layout: str,
    rank: int,
    manifest: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After every rank's verify, rank 0 alone writes the manifest of a shared kept
    dataset, and under `per_rank` each rank writes its own, so no two ranks write
    one file."""
    params = {**PACED, "dirs": 4, "layout": layout, "dataset_dir": "ds"}

    run_scans(tmp_path, monkeypatch, params, MS, rank=rank, world=2)

    found = sorted(
        str(p.relative_to(tmp_path / "ds")) for p in tmp_path.glob("ds/*/*.json")
    )
    assert found == ([] if manifest is None else [manifest])


def test_half_built_kept_directory_is_completed(tmp_path: Path) -> None:
    """A run that stopped while it built a kept dataset left a directory with one of
    its 3 files and no manifest. The next run keeps that file, adds the other two,
    and passes verify."""
    half = tmp_path / "ds/rank-00000/d0000000"
    half.mkdir(parents=True)
    (half / "f0000000").write_bytes(b"")
    params = {**PACED, "duration_s": 0.2, "dirs": 2, "dataset_dir": "ds"}

    code = run_job("metadata.list", str(tmp_path), params, tmp_path / "out", environ={})

    assert code == 0
    assert sorted(p.name for p in half.iterdir()) == [
        "f0000000",
        "f0000001",
        "f0000002",
    ]


def test_kept_shared_manifest_waits_for_rank_1s_built_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On two ranks under `shared`, a kept dataset of 4 directories, whose 2 scans
    list d0000000 on rank 0 and d0000001 on rank 1, counts every directory in its
    manifest, so each rank's verify reads the 2 directories it built. With the file
    of d0000003, which rank 1 built and no rank scanned, lost before verify, the
    run fails under rank 1 naming that directory, and rank 0 writes no
    manifest."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    params: dict[str, Any] = {
        "scan_rate": 2,
        "duration_s": 1,
        "entries_per_dir": 1,
        "dirs": 4,
        "dataset_dir": "ds",
        "layout": "shared",
    }
    shared = tmp_path / "ds" / "shared"
    lost = shared / "d0000003" / "f0000000"
    verify = ListScenario.verify

    def lose_then_verify(self: ListScenario, ctx: RunContext, model: Any) -> None:
        if ctx.rank.rank == 1:
            lost.unlink()
        verify(self, ctx, model)

    monkeypatch.setattr(ListScenario, "verify", lose_then_verify)

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": "2", "PRISM_RDZV": rdzv}
        clock = TickingClock()
        return run_job(
            "metadata.list",
            str(tmp_path),
            params,
            tmp_path / "out",
            environ=environ,
            clock=clock,
            sleep=clock.advance,
        )

    codes = run_thread_ranks(2, rank_main)

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    assert (codes, record["phases"][0]["ops"], record["error"]) == (
        {0: 4, 1: 4},
        2,
        {
            "kind": "verify_mismatch",
            "message": (
                f"expected 1 entries in {lost.parent}: 1 missing ['f0000000'], 0 "
                "unexpected []"
            ),
            "rank": 1,
            "capability": None,
        },
    )
    assert sorted(p.name for p in shared.iterdir()) == [
        "d0000000",
        "d0000001",
        "d0000002",
        "d0000003",
    ]


def test_kept_manifest_counts_only_directories_verify_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kept dataset of 2 directories whose one scan lists only the first, and
    whose second lost its file before verify, fails verify naming the second and
    writes no manifest, so the next run builds the file again and passes, and a
    plan job with both attempts fails its `verify` check."""
    params: dict[str, Any] = {
        "scan_rate": 1,
        "duration_s": 1,
        "entries_per_dir": 1,
        "dirs": 2,
        "dataset_dir": "ds",
    }
    lost = tmp_path / "ds/rank-00000/d0000001/f0000000"
    manifest = tmp_path / "ds/rank-00000/prism-list-dataset.json"
    verify = ListScenario.verify
    records: list[dict[str, Any]] = []

    def lose_then_verify(self: ListScenario, ctx: RunContext, model: Any) -> None:
        lost.unlink()
        verify(self, ctx, model)

    def run(out: str) -> tuple[int, str | None, str | None]:
        clock = FakeClock()
        code = run_job(
            "metadata.list",
            str(tmp_path),
            params,
            tmp_path / out,
            environ={},
            clock=clock,
            sleep=clock.advance,
        )
        [path] = (tmp_path / out).glob("*.json")
        records.append(json.loads(path.read_text()))
        error = records[-1]["error"] or {}
        return code, error.get("kind"), error.get("message")

    with monkeypatch.context() as m:
        m.setattr(ListScenario, "verify", lose_then_verify)
        first, kept = run("o1"), manifest.exists()
    second = run("o2")
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "kept",
            "intent": "keep a damaged scan directory that a clean retry follows",
            "targets": {"t": str(tmp_path)},
            "jobs": [
                {
                    "name": "list",
                    "scenario": "metadata.list",
                    "target": "t",
                    "ranks": 1,
                    "params": params,
                }
            ],
        }
    )
    [planned] = expand(plan, require_paths=False)
    verdict = evaluate(
        plan,
        [
            RunRecord.model_validate({**r, "job_id": planned.spec.job_id})
            for r in records
        ],
    )

    assert (first, kept) == (
        (
            4,
            "verify_mismatch",
            (
                f"expected 1 entries in {lost.parent}: 1 missing ['f0000000'], 0 "
                "unexpected []"
            ),
        ),
        False,
    )
    assert (second, lost.exists(), json.loads(manifest.read_text())) == (
        (0, None, None),
        True,
        {"entries_per_dir": 1, "file_size": 0, "dirs": 2},
    )
    assert (verdict.verdict, [(r.metric, r.verdict) for r in verdict.results]) == (
        "fail",
        [("verify", "fail")],
    )


@pytest.mark.parametrize(
    ("dataset_dir", "refused"),
    [
        pytest.param("ds", False, id="on-target"),
        pytest.param("link", True, id="symlink"),
        pytest.param("link/sub", True, id="below-symlink"),
        pytest.param("dangling/sub", True, id="dangling-symlink"),
        pytest.param("mnt/ds", True, id="mount-below-target"),
    ],
)
def test_scan_dataset_on_another_mount_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_dir: str, refused: bool
) -> None:
    """A `dataset_dir` that resolves to another mount than the target, through a
    symlink or a mount below the target, fails setup with `context_conflict`
    before any file or directory is made there, and one on the target runs its one
    due scan."""
    target, elsewhere = tmp_path / "target", tmp_path / "elsewhere"
    (target / "ds").mkdir(parents=True)
    (target / "mnt").mkdir()
    elsewhere.mkdir()
    (target / "link").symlink_to(elsewhere, target_is_directory=True)
    (target / "dangling").symlink_to(elsewhere / "gone")
    other_mount(monkeypatch, elsewhere)
    mounted = (
        other_mount(monkeypatch, target / "mnt") if dataset_dir == "mnt/ds" else None
    )
    params = {
        "scan_rate": 1,
        "duration_s": 1,
        "entries_per_dir": 1,
        "dirs": 1,
        "dataset_dir": dataset_dir,
    }
    clock = FakeClock()
    out = tmp_path / "out"

    code = run_job(
        "metadata.list",
        str(target),
        params,
        out,
        environ={},
        clock=clock,
        sleep=clock.advance,
    )

    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    made = sorted(str(p.relative_to(tmp_path)) for p in elsewhere.rglob("*"))
    made += sorted(str(p.relative_to(tmp_path)) for p in (target / "mnt").rglob("*"))
    if not refused:
        assert (code, record["status"], made) == (0, "ok", [])
        assert [(p["name"], p["ops"]) for p in record["phases"]] == [("list", 1)]
        return
    mount = mounted or Path(os.path.realpath(elsewhere))
    own = prism_bench.storage.posix.mount_entry(
        Path(prism_bench.storage.posix.MOUNTINFO).read_text(), str(target)
    )
    assert (code, record["status"], record["phases"], made) == (2, "failed", [], [])
    assert record["error"]["kind"] == "context_conflict"
    assert record["error"]["message"] == (
        f"dataset_dir {target / dataset_dir} is on mount {mount} (tmpfs), not on "
        f"the --target mount {own.mount_point} ({own.fs_type})"
    )


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {"scan_rate": 10, "entries_per_dir": 3, "dirs": 2, "duration_s": None},
            "scan_rate needs duration_s",
        ),
        ({"entries_per_dir": 3}, "entries_per_dir needs scan_rate"),
        ({"fresh": True}, "fresh needs scan_rate"),
        (
            {**PACED, "files_per_rank": 5},
            "files_per_rank does not apply with scan_rate",
        ),
        ({**PACED, "tree_depth": 1}, "scan_rate needs tree_depth=0 and api=posix"),
        (
            {**PACED, "dataset_dir": "/abs"},
            "dataset_dir must be relative to the target",
        ),
        (
            {**PACED, "dataset_dir": "a/../b"},
            "dataset_dir must be relative to the target",
        ),
    ],
)
def test_scan_params_rejected(
    params: dict[str, Any], message: str, tmp_path: Path
) -> None:
    with pytest.raises(UsageError, match=message) as raised:
        run_job("metadata.list", str(tmp_path), params, tmp_path / "out", environ={})

    assert raised.value.kind is ErrorKind.VALIDATION


@pytest.mark.parametrize(
    ("target", "neighbor"),
    [
        pytest.param(["a", "b"], None, id="target_list"),
        pytest.param("a", NeighborSpec(ranks=1, scenario="data.write"), id="neighbor"),
    ],
)
def test_paced_scans_need_one_target_and_no_neighbor(
    target: str | list[str], neighbor: NeighborSpec | None
) -> None:
    """Each group of ranks would pace the whole `scan_rate` on its own."""
    job = JobSpec(
        job_id="j",
        scenario="metadata.list",
        params=PACED,
        target=target,
        ranks=2,
        repeat_index=0,
        neighbor=neighbor,
    )
    with pytest.raises(UsageError) as raised:
        check_job(ListScenario(), ListParams.model_validate(PACED), target, job)

    assert (raised.value.kind, str(raised.value)) == (
        ErrorKind.VALIDATION,
        "metadata.list scan_rate needs one target and no neighbor",
    )


def run_revisit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stat_ns: int,
    oversleep_ns: int = 0,
    tally_ns: int = 0,
) -> tuple[list[tuple[int, str]], dict[str, Any]]:
    """Run `metadata.stat` with `revisit_s=1` over 4 files per rank through
    `run_job` on a `FakeClock` whose sleeps wake `oversleep_ns` late, with each
    `os.stat` of a phase taking `stat_ns`, each `RevisitTally` taking `tally_ns`
    to build, and 41 ms passing after the warmup. Return each timed stat's start,
    from the warmup's first, and path, and the record."""
    clock = FakeClock()
    stat, run_phase = os.stat, StatScenario.run_phase
    stats: list[tuple[int, str]] = []
    in_phase = [False]

    def slow_stat(path: Any, **kwargs: Any) -> os.stat_result:
        if in_phase[0]:
            stats.append((clock.now_ns(), str(path)))
            clock.advance(stat_ns)
        return stat(path, **kwargs)

    def timed_run_phase(self: StatScenario, phase: PhaseSpec, *args: Any) -> None:
        in_phase[0] = True
        try:
            run_phase(self, phase, *args)
        finally:
            in_phase[0] = False
        if phase.kind is SpanKind.WARMUP:
            clock.advance(41 * MS)

    def slow_tally(**kwargs: Any) -> Any:
        clock.advance(tally_ns)
        return RevisitTally(**kwargs)

    monkeypatch.setattr(os, "stat", slow_stat)
    monkeypatch.setattr(StatScenario, "run_phase", timed_run_phase)
    monkeypatch.setattr(prism_bench.scenarios.metadata, "RevisitTally", slow_tally)
    out = tmp_path / "out"
    code = run_job(
        "metadata.stat",
        str(tmp_path / "target"),
        {"files_per_rank": 4, "revisit_s": 1},
        out,
        environ={},
        clock=clock,
        sleep=lambda ns: clock.advance(ns + oversleep_ns),
    )
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert (code, record["status"]) == (0, "ok")
    return [(t - stats[0][0], p) for t, p in stats], record


def test_revisit_stats_each_file_every_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each phase visits file i of 4 at `i / 4` of every 1 s round, the warmup from
    1 s after its `t0`, over three rounds, and the measured phase from its `t0`,
    over four. The measured phase starts 41 ms after the warmup's 4 s stonewall,
    so its first stat comes 3,041 ms after the warmup's first. Each phase sleeps to
    its stonewall after its last stat, and the files sit outside the workdir."""
    (tmp_path / "target").mkdir()

    stats, record = run_revisit(tmp_path, monkeypatch, 1000)

    root = tmp_path / f"target/prism-stat-{record['run_id']}/rank-00000"
    starts = [k * 250 for k in range(12)] + [3041 + k * 250 for k in range(16)]
    assert [(t // MS, p) for t, p in stats] == [
        (t, f"{root}/f{k % 4:07d}") for k, t in enumerate(starts)
    ]
    assert [(p["name"], p["kind"], p["ops"]) for p in record["phases"]] == [
        ("warm-1", "warmup", 12),
        ("stat-1", "measured", 16),
    ]
    assert record["phases"][1]["wall_ns"] == 4000 * MS
    assert list((tmp_path / "target").iterdir()) == []


def test_revisit_builds_its_tally_after_the_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A phase's tally, which checks every stat's times, is built after the phase's
    `t1`, so the 500 ms it takes here leaves the measured phase's wall at its 4 s
    stonewall."""
    (tmp_path / "target").mkdir()

    _, record = run_revisit(tmp_path, monkeypatch, 1000, tally_ns=500 * MS)

    assert record["phases"][1]["wall_ns"] == 4000 * MS


def revisit(
    rounds: int, done: int, late: int, response: list[int | None], bridge: int | None
) -> dict[str, Any]:
    p50, p90, p99 = response
    return {
        "interval_s": 1.0,
        "rounds": rounds,
        "due": 4 * rounds,
        "done": done,
        "late": late,
        "response": {"p50_ns": p50, "p90_ns": p90, "p99_ns": p99},
        "bridge_ns": bridge,
    }


@pytest.mark.parametrize(
    ("stat_ns", "oversleep_ns", "warm", "measured"),
    [
        pytest.param(
            1000,
            0,
            revisit(3, 12, 0, [1000, 1000, None], None),
            revisit(4, 16, 0, [1000, 1000, None], 41 * MS),
            id="on_time",
        ),
        pytest.param(
            1000,
            1000,
            revisit(3, 12, 0, [2000, 2000, None], None),
            revisit(4, 16, 0, [2000, 2000, None], 41 * MS + 1000),
            id="wakes_late",
        ),
        pytest.param(
            600 * MS,
            0,
            revisit(3, 5, 4, [1300 * MS, None, None], None),
            revisit(4, 7, 6, [1650 * MS, None, None], 41 * MS),
            id="behind",
        ),
    ],
)
def test_revisit_tally_times_each_stat_from_its_due_time(
    stat_ns: int,
    oversleep_ns: int,
    warm: dict[str, Any],
    measured: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stat's response runs from its due time to its end. A stat starts late when
    it starts more than one file's share of the interval, 250 ms, after its due
    time, so a sleep that wakes 1 µs late is not late. Stats of 600 ms fall
    behind: the measured phase starts 7 of its 16 stats before its 4 s stonewall,
    the last 6 of them late, with responses of 600 ms to 2,700 ms in steps of
    350 ms, and the warmup, whose rounds start 1 s in, starts 5. The bridge is the
    time from the warmup's stonewall to the measured phase's `t0`."""
    (tmp_path / "target").mkdir()

    _, record = run_revisit(tmp_path, monkeypatch, stat_ns, oversleep_ns)

    assert [p["revisit"] for p in record["phases"]] == [warm, measured]


@pytest.mark.parametrize(
    ("oversleep_ms", "done"),
    [
        pytest.param(300, [12, 15], id="last_sleep_past_stonewall"),
        pytest.param(3500, [1, 16], id="first_sleep_past_stonewall"),
    ],
)
def test_revisit_starts_no_stat_after_the_stonewall(
    oversleep_ms: int, done: list[int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rank starts no stat but its first at or after the 4 s stonewall, even when
    its sleep wakes late. With sleeps that wake 300 ms late, the measured phase's
    sleep to its last stat, due at 3,750 ms, wakes at 4,050 ms, so that stat does
    not run. With sleeps 3.5 s late, the warmup's sleep to its first stat, due at
    1 s, wakes at 4.5 s, and that stat runs alone."""
    (tmp_path / "target").mkdir()

    _, record = run_revisit(tmp_path, monkeypatch, 1000, oversleep_ms * MS)

    assert [p["revisit"]["done"] for p in record["phases"]] == done


def test_revisit_phases_pair_a_warmup_with_each_measured_interval() -> None:
    params = StatParams.model_validate({"files_per_rank": 4, "revisit_s": [1, 4]})

    assert StatScenario().phases(params) == [
        PhaseSpec("warm-1", SpanKind.WARMUP, CachePolicy.AS_IS, 12, 4 * 10**9),
        PhaseSpec("stat-1", SpanKind.MEASURED, CachePolicy.AS_IS, 16, 4 * 10**9),
        PhaseSpec("warm-4", SpanKind.WARMUP, CachePolicy.AS_IS, 12, 16 * 10**9),
        PhaseSpec("stat-4", SpanKind.MEASURED, CachePolicy.AS_IS, 16, 16 * 10**9),
    ]


@pytest.mark.parametrize(
    ("revisit_s", "names"),
    [
        (1, ["warm-1", "stat-1"]),
        (0.5, ["warm-0.5", "stat-0.5"]),
        ("1,4", ["warm-1", "stat-1", "warm-4", "stat-4"]),
        ([1, 4], ["warm-1", "stat-1", "warm-4", "stat-4"]),
    ],
)
def test_revisit_s_takes_a_number_text_or_a_list(
    revisit_s: object, names: list[str]
) -> None:
    params = StatParams.model_validate({"revisit_s": revisit_s})

    assert [p.name for p in StatScenario().phases(params)] == names


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"revisit_s": [0]}, "revisit_s.0: Input should be greater than 0"),
        (
            {"revisit_s": "inf"},
            "revisit_s.0: Input should be a finite number",
        ),
        (
            {"revisit_s": []},
            "revisit_s: List should have at least 1 item after validation, not 0",
        ),
        ({"revisit_s": [4, 4.0]}, "Value error, revisit_s holds 4 twice"),
        (
            {"revisit_s": [1], "layout": "shared", "hot": True},
            "Value error, revisit_s needs hot=false",
        ),
        (
            {"revisit_s": [1], "names": "missing"},
            "Value error, revisit_s needs names=existing",
        ),
        (
            {"revisit_s": [1], "duration_s": 10},
            "Value error, revisit_s sets each phase's length; leave duration_s unset",
        ),
        (
            {"revisit_s": [1, 0.001], "files_per_rank": 1000},
            (
                "Value error, revisit_s 0.001 with files_per_rank 1000 asks "
                "1,000,000 stats per second of each rank; keep files_per_rank / "
                "revisit_s at most 100,000"
            ),
        ),
    ],
)
def test_revisit_params_rejected(
    params: dict[str, Any], message: str, tmp_path: Path
) -> None:
    with pytest.raises(UsageError) as raised:
        run_job("metadata.stat", str(tmp_path), params, tmp_path / "out", environ={})

    assert (raised.value.kind, str(raised.value)) == (
        ErrorKind.VALIDATION,
        f"invalid params for metadata.stat: {message}",
    )


@pytest.mark.parametrize(
    ("scenario", "params", "neighbor"),
    [
        pytest.param(
            "metadata.stat",
            {"revisit_s": [1]},
            NeighborSpec(ranks=1, scenario="selftest.sleep"),
            id="victim",
        ),
        pytest.param(
            "selftest.sleep",
            {"duration_s": 5},
            NeighborSpec(ranks=1, scenario="metadata.stat", params={"revisit_s": [1]}),
            id="neighbor",
        ),
    ],
)
def test_revisit_needs_no_neighbor(
    scenario: str, params: dict[str, Any], neighbor: NeighborSpec
) -> None:
    """A revisit run sets its own phase lengths, so it can neither give a neighbor
    its `duration_s` nor take one."""
    job = JobSpec(
        job_id="j",
        scenario=scenario,
        params=params,
        target="a",
        ranks=2,
        repeat_index=0,
        neighbor=neighbor,
    )
    cls = load_scenario(scenario)
    with pytest.raises(UsageError) as raised:
        check_job(cls(), cls.Params.model_validate(params), "a", job)

    assert (raised.value.kind, str(raised.value)) == (
        ErrorKind.VALIDATION,
        "metadata.stat revisit_s needs no neighbor",
    )


S300 = 300 * 10**9


@pytest.mark.parametrize(
    ("scenario", "params", "version", "phase", "iterations", "stonewall_ns"),
    [
        ("metadata.create", {}, 5, "create", 100_000, None),
        ("metadata.mkdir", {}, 5, "mkdir", 100_000, None),
        ("metadata.list", {}, 6, "list", 10_000_000, S300),
        (
            "metadata.list",
            {"scan_rate": 10, "entries_per_dir": 3, "dirs": 2},
            6,
            "list",
            3000,
            S300,
        ),
        ("metadata.delete", {}, 3, "delete", 1000, None),
        ("metadata.rename", {}, 3, "rename", 1000, None),
        ("metadata.stat", {}, 5, "stat", 10_000, None),
        ("metadata.mkdir_tree", {}, 5, "mkdir_tree", 84, None),
    ],
)
def test_default_phase(
    scenario: str,
    params: dict[str, Any],
    version: int,
    phase: str,
    iterations: int,
    stonewall_ns: int | None,
) -> None:
    """At the defaults list stops at a 300 s stonewall, and paced scans need no
    `duration_s` of their own: 10 scans/s for 300 s is 3000 scans. Create, mkdir,
    delete, rename, stat, and mkdir_tree run their whole fixed set with no
    stonewall. A job id hashes only the params its job sets, so the version keeps
    new records out of the cells of a changed default."""
    cls = load_scenario(scenario)
    assert (cls.version, cls().phases(cls.Params.model_validate(params))) == (
        version,
        [
            PhaseSpec(
                phase, SpanKind.MEASURED, CachePolicy.AS_IS, iterations, stonewall_ns
            )
        ],
    )
    assert _canonical_params(scenario, params) == params


def test_fresh_changes_each_scanned_directory_and_refuses_revisits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `fresh`, setup changes the mtime of every directory the rank will scan and
    of no other, and a job that would list one directory twice fails setup. Rank 1
    of 2 runs scans 1, 3, and 5 of 6 over 5 dirs: under `per_rank` they list three
    of its own directories, and under `shared` scan 5 lists directory 0, which rank
    0's scan 0 lists."""
    kept = {**PACED, "dirs": 12, "dataset_dir": "ds"}
    assert (
        run_job("metadata.list", str(tmp_path), kept, tmp_path / "o1", environ={}) == 0
    )
    root = tmp_path / "ds/rank-00000"
    before = {d.name: d.stat().st_mtime_ns for d in root.iterdir() if d.is_dir()}

    run_scans(tmp_path, monkeypatch, {**kept, "fresh": True}, MS)

    after = {d.name: d.stat().st_mtime_ns for d in root.iterdir() if d.is_dir()}
    changed = sorted(n for n in after if after[n] != before[n])
    assert changed == [f"d{j:07d}" for j in range(10)]
    with pytest.raises(UsageError, match="rank 0 runs 10 scans over 5 dirs"):
        run_scans(tmp_path / "o1", monkeypatch, {**PACED, "dirs": 5, "fresh": True}, MS)
    two = {**PACED, "scan_rate": 3, "duration_s": 2, "dirs": 5, "fresh": True}
    (tmp_path / "o2").mkdir()
    (tmp_path / "o3").mkdir()
    scans, _, _, _ = run_scans(tmp_path / "o2", monkeypatch, two, MS, rank=1, world=2)
    assert [d for _, d in scans] == ["d0000000", "d0000001", "d0000002"]
    shared = {**two, "layout": "shared"}
    with pytest.raises(UsageError, match="the job runs 6 scans over 5 dirs"):
        run_scans(tmp_path / "o3", monkeypatch, shared, MS, rank=1, world=2)


@pytest.mark.parametrize("layout", ["per_rank", "shared"])
def test_fresh_touch_is_the_last_change_before_the_scans(
    layout: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the runner, nothing lists a directory that `fresh` touched before the
    phase starts, so no listing refills an NFS client's cache between the touch and
    the scan, and teardown leaves only the record. Two scans touch two of 10 dirs."""
    events: list[tuple[str, str]] = []
    scandir, rmdir, run_phase = os.scandir, os.rmdir, ListScenario.run_phase

    def logged_scandir(path: Any = ".") -> Any:
        events.append(("list", os.path.normpath(str(path))))
        return scandir(path)

    def logged_rmdir(path: Any, *args: Any, **kwargs: Any) -> None:
        events.append(("rmdir", os.path.normpath(str(path))))
        rmdir(path, *args, **kwargs)

    def logged_run_phase(self: ListScenario, *args: Any) -> None:
        events.append(("phase", ""))
        run_phase(self, *args)

    monkeypatch.setattr(os, "scandir", logged_scandir)
    monkeypatch.setattr(os, "rmdir", logged_rmdir)
    monkeypatch.setattr(ListScenario, "run_phase", logged_run_phase)
    params = {**PACED, "duration_s": 0.2, "fresh": True, "layout": layout}

    code = run_job("metadata.list", str(tmp_path), params, tmp_path / "out", environ={})

    touches = [
        i for i, (op, p) in enumerate(events) if op == "rmdir" and p.endswith("fresh")
    ]
    touched = {os.path.dirname(events[i][1]) for i in touches}
    start = events.index(("phase", ""))
    between = [p for op, p in events[touches[0] : start] if p in touched]
    assert (code, len(touched), between) == (0, 2, [])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


class SlowUnlink:
    """An `os` whose `unlink` of a file outside `rank-00000` takes 50 ms more."""

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def unlink(self, path: str) -> None:
        if "/rank-00000/" not in path:
            time.sleep(0.05)
        os.unlink(path)


def test_scan_root_goes_after_every_rank_tore_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `per_rank`, rank 0 removes `prism-list-<run_id>` only after ranks 1 and
    2, slower to delete their 6 files each, have removed their directories in it,
    so no rank's rmdir meets a directory that is not empty."""
    monkeypatch.setattr(prism_bench.scenarios.metadata, "os", SlowUnlink())
    params = {"scan_rate": 30, "duration_s": 0.1, "entries_per_dir": 3, "dirs": 2}

    codes, record = run_on_3_ranks(tmp_path, monkeypatch, "metadata.list", params)

    assert (codes, record["status"], record["teardown"]) == (
        {0: 0, 1: 0, 2: 0},
        "ok",
        "done",
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


@pytest.mark.parametrize("layout", ["per_rank", "shared"])
def test_refused_revisit_tears_down_clean(
    layout: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run that `fresh` refuses for a revisit exits 2 with `validation`, and its
    teardown passes, prints no traceback, and leaves no work directory."""
    params = {**PACED, "dirs": 5, "fresh": True, "layout": layout}

    code = run_job("metadata.list", str(tmp_path), params, tmp_path / "out", environ={})

    [path] = (tmp_path / "out").iterdir()
    record = json.loads(path.read_text())
    kind, state = record["error"]["kind"], record["teardown"]
    assert (code, kind, state) == (2, "validation", "done")
    assert "Traceback" not in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


def test_empty_scanned_directory_fails_verify(tmp_path: Path) -> None:
    """A scan that lists no entries, here of a kept directory whose one file was
    taken after the first run, fails verify with exit 4."""
    params = {**PACED, "duration_s": 0.2, "entries_per_dir": 1, "dirs": 2}
    kept = {**params, "dataset_dir": "ds"}
    first = run_job("metadata.list", str(tmp_path), kept, tmp_path / "o1", environ={})
    (tmp_path / "ds/rank-00000/d0000000/f0000000").unlink()

    second = run_job("metadata.list", str(tmp_path), kept, tmp_path / "o2", environ={})

    [path] = (tmp_path / "o2").glob("*.json")
    record = json.loads(path.read_text())
    assert (first, second, record["error"]["kind"]) == (0, 4, "verify_mismatch")


def test_malformed_scan_manifest_is_a_context_conflict(tmp_path: Path) -> None:
    """A kept dataset whose manifest is not a `ScanManifest` fails setup with
    `context_conflict`, exit 2, rather than trusting or rebuilding it."""
    ds = tmp_path / "ds/shared"
    ds.mkdir(parents=True)
    (ds / "prism-list-dataset.json").write_text('{"dirs": 2}')
    params = {**PACED, "dirs": 2, "layout": "shared", "dataset_dir": "ds"}

    code = run_job("metadata.list", str(tmp_path), params, tmp_path / "o", environ={})

    [path] = (tmp_path / "o").glob("*.json")
    error = json.loads(path.read_text())["error"]
    assert (code, error["kind"]) == (2, "context_conflict")
    assert "prism-list-dataset.json is not a scan manifest" in error["message"]


def test_kept_dataset_grows_by_its_manifest(tmp_path: Path) -> None:
    """A kept dataset stays after the run with a manifest of what it holds, a later
    run builds only the directories the manifest does not count, and a run of
    another `entries_per_dir` or `file_size` fails setup with `context_conflict`.
    Here the second run trusts the manifest's count of the directory a file was
    taken from, so its verify fails."""
    params = {"scan_rate": 400, "duration_s": 0.01, "entries_per_dir": 3}
    ds = tmp_path / "ds/shared"

    first = run_job(
        "metadata.list",
        str(tmp_path),
        {**params, "dirs": 2, "layout": "shared", "dataset_dir": "ds"},
        tmp_path / "o1",
        environ={},
    )
    (ds / "d0000001/f0000000").unlink()
    second = run_job(
        "metadata.list",
        str(tmp_path),
        {**params, "dirs": 4, "layout": "shared", "dataset_dir": "ds", "fresh": True},
        tmp_path / "o2",
        environ={},
    )
    conflicts = []
    changes: list[dict[str, Any]] = [{"entries_per_dir": 4}, {"file_size": "4KiB"}]
    for i, change in enumerate(changes):
        out = tmp_path / f"c{i}"
        run = {**params, "dirs": 3, "layout": "shared", "dataset_dir": "ds", **change}
        code = run_job("metadata.list", str(tmp_path), run, out, environ={})
        [path] = out.glob("*.json")
        conflicts.append((code, json.loads(path.read_text())["error"]["kind"]))

    assert (first, second) == (0, 4)
    assert conflicts == [(2, "context_conflict"), (2, "context_conflict")]
    assert json.loads((ds / "prism-list-dataset.json").read_text()) == {
        "entries_per_dir": 3,
        "file_size": 0,
        "dirs": 2,
    }
    assert sorted(p.name for p in ds.iterdir()) == [
        "d0000000",
        "d0000001",
        "d0000002",
        "d0000003",
        "prism-list-dataset.json",
    ]


@pytest.mark.parametrize(
    ("scenario", "params"),
    [
        ("metadata.create", {"files_per_rank": 3}),
        ("metadata.create", {"files_per_rank": 3, "layout": "shared"}),
        (
            "metadata.list",
            {
                "files_per_rank": 3,
                "tree_depth": 1,
                "fanout": 2,
                "listings": 2,
                "duration_s": None,
            },
        ),
    ],
)
def test_teardown_leaves_a_name_it_did_not_make(
    scenario: str,
    params: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A name that no rank made, such as an NFS client's .nfs file, in a directory
    that teardown removes keeps that directory without failing the run, and the
    runner's removal of the workdir takes both."""
    real = prism_bench.scenarios.metadata._teardown

    def planted(ctx: Any, layout: Any, files: Any, dirs: Any = (), **kw: Any) -> None:
        dirs = list(dirs)
        Path(dirs[0] if dirs else layout.dir, ".nfs000000000001").touch()
        real(ctx, layout, files, dirs, **kw)

    monkeypatch.setattr(prism_bench.scenarios.metadata, "_teardown", planted)

    code = run_job(scenario, str(tmp_path), params, tmp_path / "out", environ={})

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    assert (code, record["status"], record["teardown"]) == (0, "ok", "done")
    assert "Traceback" not in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


def run_with_faults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    damage: Callable[[RunContext], None],
    helper: str,
    n: int,
    kind: str,
) -> tuple[int, dict[str, Any], list[str]]:
    """Run `scenario` on a `TickingClock`, call `damage` before verify, make the
    `n`th verify call of `metadata.<helper>` fail as `kind` says, none when `n` is
    0, and return the exit code, the record, and the paths of those calls."""
    cls = load_scenario(scenario)
    verify = cls.verify

    def damage_then_verify(self: Any, ctx: RunContext, model: Any) -> None:
        damage(ctx)
        verify(self, ctx, model)

    monkeypatch.setattr(cls, "verify", damage_then_verify)
    read = fail_on_call(monkeypatch, prism_bench.scenarios.metadata, helper, n, kind)
    target = tmp_path / "target"
    target.mkdir()
    clock = TickingClock()
    out = tmp_path / "out"
    code = run_job(
        scenario, str(target), params, out, environ={}, clock=clock, sleep=clock.advance
    )
    [path] = out.glob("*.json")
    return code, json.loads(path.read_text()), read


def flip_first_bytes(*names: str) -> Callable[[RunContext], None]:
    """Return a damage that flips the first byte of each of rank 0's files
    `names`."""

    def damage(ctx: RunContext) -> None:
        for name in names:
            path = ctx.workdir / "rank-00000" / name
            data = bytearray(path.read_bytes())
            data[0] ^= 1
            path.write_bytes(bytes(data))

    return damage


def add_entries(*dirs: str) -> Callable[[RunContext], None]:
    """Return a damage that adds the file `extra` to each scanned directory of
    rank 0 in `dirs`."""

    def damage(ctx: RunContext) -> None:
        for d in dirs:
            [path] = ctx.target.rglob(f"rank-00000/{d}")
            (path / "extra").write_bytes(b"")

    return damage


SCANS = {"scan_rate": 400, "duration_s": 0.01, "entries_per_dir": 2, "dirs": 4}


def reverse_payload_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make verify read rank 0's files in the reverse of their name order."""
    expect = prism_bench.scenarios.metadata._expect_payload

    def reversed_names(directory: str, names: Any, *args: Any) -> Any:
        return expect(directory, list(reversed(names)), *args)

    monkeypatch.setattr(
        prism_bench.scenarios.metadata, "_expect_payload", reversed_names
    )


def reverse_scan_dirs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make verify list the scanned directories in the reverse of their order."""
    verify = ListScenario.verify

    def reversed_dirs(self: ListScenario, ctx: RunContext, model: Any) -> None:
        self._dirs.reverse()
        verify(self, ctx, model)

    monkeypatch.setattr(ListScenario, "verify", reversed_dirs)


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize(
    ("scenario", "params", "damage", "helper", "reverse", "witness"),
    [
        pytest.param(
            "metadata.create",
            CREATE,
            flip_first_bytes("f0000001", "f0000002"),
            "read_into_and_close",
            None,
            "/rank-00000/f0000001 differs from the seeded payload",
            id="payload",
        ),
        pytest.param(
            "metadata.create",
            CREATE,
            flip_first_bytes("f0000002", "f0000003"),
            "read_into_and_close",
            reverse_payload_reads,
            "/rank-00000/f0000003 differs from the seeded payload",
            id="payload-reversed",
        ),
        pytest.param(
            "metadata.list",
            SCANS,
            add_entries("d0000001", "d0000002"),
            "_listed_kinds",
            None,
            "/rank-00000/d0000001: 0 missing [], 1 unexpected ['extra']",
            id="scans",
        ),
        pytest.param(
            "metadata.list",
            SCANS,
            add_entries("d0000001", "d0000002"),
            "_listed_kinds",
            reverse_scan_dirs,
            "/rank-00000/d0000002: 0 missing [], 1 unexpected ['extra']",
            id="scans-reversed",
        ),
    ],
)
def test_verify_keeps_a_mismatch_through_a_later_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    damage: Callable[[RunContext], None],
    helper: str,
    reverse: Callable[[pytest.MonkeyPatch], None] | None,
    witness: str,
    kind: str,
) -> None:
    """Two files hold wrong bytes, or two scanned directories hold a foreign
    entry, and the read or listing after them raises, for EMFILE, ENFILE, a
    raised EIO, or a bug. The run still fails with `verify_mismatch` naming the
    first damage verify met, in either read order, with the raise after it."""
    if reverse is not None:
        reverse(monkeypatch)
    code, record, read = run_with_faults(
        tmp_path, monkeypatch, scenario, params, damage, helper, 4, kind
    )

    message = record["error"]["message"]
    assert (code, record["error"]["kind"], len(read)) == (4, "verify_mismatch", 4)
    assert message.split(";")[0].endswith(witness)
    assert later_words(kind, read[-1]) in message


@pytest.mark.parametrize(
    ("scenario", "params", "damage", "helper", "kind", "want"),
    [
        pytest.param(
            "metadata.create",
            CREATE,
            [],
            "read_into_and_close",
            "none",
            (0, None, None),
            id="payload-healthy",
        ),
        *(
            pytest.param(
                "metadata.create",
                CREATE,
                [],
                "read_into_and_close",
                kind,
                (4, "scenario_error", words),
                id=f"payload-{kind}",
            )
            for kind, words in [
                ("EMFILE", "raised EMFILE"),
                ("ENFILE", "raised ENFILE"),
                ("EIO", "Input/output error"),
                ("bug", "bug while reading"),
            ]
        ),
        pytest.param(
            "metadata.create",
            CREATE,
            ["f0000001"],
            "read_into_and_close",
            "none",
            (4, "verify_mismatch", "f0000001 differs"),
            id="payload-corrupt",
        ),
        pytest.param(
            "metadata.create",
            CREATE,
            ["f0000001"],
            "read_into_and_close",
            "fault",
            (4, "verify_mismatch", "verify faults: read EIO 1"),
            id="payload-corrupt-then-fault",
        ),
        pytest.param(
            "metadata.create",
            CREATE,
            [],
            "read_into_and_close",
            "fault",
            (4, "scenario_error", "read EIO 1"),
            id="payload-fault",
        ),
        pytest.param(
            "metadata.list",
            SCANS,
            [],
            "_listed_kinds",
            "none",
            (0, None, None),
            id="scans-healthy",
        ),
        pytest.param(
            "metadata.list",
            SCANS,
            [],
            "_listed_kinds",
            "EMFILE",
            (4, "scenario_error", "raised EMFILE"),
            id="scans-EMFILE",
        ),
        pytest.param(
            "metadata.list",
            SCANS,
            ["d0000001"],
            "_listed_kinds",
            "none",
            (4, "verify_mismatch", "1 unexpected ['extra']"),
            id="scans-corrupt",
        ),
    ],
)
def test_verify_outcome_without_a_mismatch_and_a_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    damage: list[str],
    helper: str,
    kind: str,
    want: tuple[int, str | None, str | None],
) -> None:
    """A healthy run passes, a raise of the fourth verify read or listing with no
    damage keeps its own kind, damage alone fails with `verify_mismatch`, and a
    read that returns its EIO counts as a verify fault, after the mismatch when a
    file differed."""
    plant = flip_first_bytes if scenario == "metadata.create" else add_entries
    n = 0 if kind == "none" else 4
    code, record, _ = run_with_faults(
        tmp_path, monkeypatch, scenario, params, plant(*damage), helper, n, kind
    )

    error = record["error"] or {}
    assert (code, error.get("kind")) == want[:2]
    assert want[2] is None or want[2] in error["message"]


class Unclassified:
    """A listed entry whose type the listing did not give and whose `lstat` raises
    EIO, as `os.DirEntry` does for a DT_UNKNOWN entry it cannot stat."""

    def __init__(self, entry: os.DirEntry[str]) -> None:
        self.name, self.path = entry.name, entry.path

    def is_dir(self, follow_symlinks: bool = True) -> bool:
        raise OSError(errno.EIO, os.strerror(errno.EIO), self.path)

    is_file = is_dir


def cut_listing(
    path: str, lead: list[str], blind: set[str], cut: bool
) -> Iterator[Any]:
    """Yield the entries `lead` of `path` in that order, each of `blind` as
    `Unclassified`, then raise EIO when `cut`, as a directory stream that fails
    partway does."""
    with os.scandir(path) as listing:
        entries = {e.name: e for e in listing}
    for name in lead:
        yield Unclassified(entries[name]) if name in blind else entries[name]
    if cut:
        raise OSError(errno.EIO, os.strerror(errno.EIO), path)


class CutOs:
    """An `os` whose `scandir` of `path` gives a `cut_listing`."""

    def __init__(self, path: str, lead: list[str], blind: set[str], cut: bool) -> None:
        self.listing = (path, lead, blind, cut)

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def scandir(self, path: str) -> Any:
        if path == self.listing[0]:
            return nullcontext(cut_listing(*self.listing))
        return os.scandir(path)


def run_cut_verify(
    target: Path,
    out: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    plant: Callable[[Path], None],
    where: str,
    lead: list[str],
    blind: set[str] = frozenset(),  # type: ignore[assignment]
    cut: bool = True,
    make_os: Callable[[str, list[str], set[str], bool], Any] = CutOs,
    clock: FakeClock | None = None,
) -> dict[str, Any]:
    """Run `scenario` on one rank, on `clock` when given, call `plant` with rank 0's
    directory before verify, give verify's listing of `where` under that
    directory as `make_os` gives it, `cut_listing` by default, and return the
    record."""
    cls = load_scenario(scenario)
    verify = cls.verify

    def cut_verify(self: Any, ctx: RunContext, model: Any) -> None:
        [rank] = ctx.target.rglob("rank-00000")
        plant(rank)
        with monkeypatch.context() as m:
            fake = make_os(str(rank / where), lead, blind, cut)
            m.setattr(prism_bench.scenarios.metadata, "os", fake)
            verify(self, ctx, model)

    target.mkdir()
    timing: dict[str, Any] = {}
    if clock is not None:
        timing = {"clock": clock, "sleep": clock.advance}
    with monkeypatch.context() as m:
        m.setattr(cls, "verify", cut_verify)
        run_job(scenario, str(target), params, out, environ={}, **timing)
    [path] = out.glob("*.json")
    return dict(json.loads(path.read_text()))


class Starved(Unclassified):
    """A listed entry whose `lstat` raises EMFILE, as for a client out of file
    descriptors, which `classify` raises."""

    def is_dir(self, follow_symlinks: bool = True) -> bool:
        raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), self.path)

    is_file = is_dir


class StarvedOs(CutOs):
    """An `os` whose `scandir` of `path` gives its entries named in `lead`, in that
    order, then the first of its other entries by name as `Starved`."""

    def scandir(self, path: str) -> Any:
        where, lead = self.listing[:2]
        if path != where:
            return os.scandir(path)
        with os.scandir(path) as listing:
            entries = {e.name: e for e in listing}
        starved = Starved(entries[min(entries.keys() - set(lead))])
        return nullcontext(iter([*(entries[n] for n in lead), starved]))


def extra_in(where: str) -> Callable[[Path], None]:
    def plant(rank: Path) -> None:
        (rank / where / "extra").write_bytes(b"")

    return plant


def dir_for(name: str) -> Callable[[Path], None]:
    def plant(rank: Path) -> None:
        (rank / name).unlink()
        (rank / name).mkdir()

    return plant


def file_for(name: str) -> Callable[[Path], None]:
    def plant(rank: Path) -> None:
        (rank / name).rmdir()
        (rank / name).write_bytes(b"")

    return plant


def back(name: str) -> Callable[[Path], None]:
    def plant(rank: Path) -> None:
        (rank / name).write_bytes(b"")

    return plant


def no_damage(rank: Path) -> None:
    return None


TREE = {"tree_depth": 2, "fanout": 2}
LISTED_TREE = {"files_per_rank": 2, "listings": 1, "tree_depth": 1, "fanout": 2}
UNEXPECTED = "0 missing [], 1 unexpected ['{}']"


@pytest.mark.parametrize(
    ("scenario", "params", "plant", "where", "lead", "witness"),
    [
        pytest.param(
            "metadata.create",
            CREATE,
            extra_in(""),
            "",
            ["extra"],
            UNEXPECTED.format("extra"),
            id="create-extra",
        ),
        pytest.param(
            "metadata.create",
            CREATE,
            dir_for("f0000002"),
            "",
            ["f0000002"],
            "1 of 5 entries in {dir} are not regular files, first f0000002",
            id="create-wrong-type",
        ),
        pytest.param(
            "metadata.stat",
            {"files_per_rank": 5},
            extra_in(""),
            "",
            ["extra"],
            UNEXPECTED.format("extra"),
            id="stat-extra",
        ),
        pytest.param(
            "metadata.rename",
            {"files_per_rank": 5},
            back("f0000001"),
            "",
            ["f0000001"],
            UNEXPECTED.format("f0000001"),
            id="rename-back",
        ),
        pytest.param(
            "metadata.delete",
            {"files_per_rank": 5},
            back("f0000000"),
            "",
            ["f0000000"],
            UNEXPECTED.format("f0000000"),
            id="delete-back",
        ),
        pytest.param(
            "metadata.mkdir",
            {"files_per_rank": 5},
            file_for("d0000001"),
            "",
            ["d0000001"],
            "1 of 5 entries in {dir} are not directories, first d0000001",
            id="mkdir-wrong-type",
        ),
        pytest.param(
            "metadata.list",
            LISTED_TREE,
            extra_in(""),
            "",
            ["extra"],
            UNEXPECTED.format("extra"),
            id="list-extra",
        ),
        pytest.param(
            "metadata.list",
            SCANS,
            extra_in("d0000001"),
            "d0000001",
            ["extra"],
            UNEXPECTED.format("extra"),
            id="scans-extra",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            TREE,
            extra_in("d0"),
            "d0",
            ["extra"],
            UNEXPECTED.format("d0/extra"),
            id="tree-extra",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            TREE,
            extra_in("d0"),
            "",
            ["d0"],
            UNEXPECTED.format("d0/extra"),
            id="tree-extra-below-cut",
        ),
    ],
)
def test_partial_listing_keeps_what_it_showed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    plant: Callable[[Path], None],
    where: str,
    lead: list[str],
    witness: str,
) -> None:
    """A verify listing that returns an unexpected entry, or an entry of the wrong
    type, and then fails with EIO fails the run with `verify_mismatch` naming the
    entry, with the EIO after it. A recursive walk goes into each directory a
    failed listing returned."""
    record = run_cut_verify(
        tmp_path / "t",
        tmp_path / "out",
        monkeypatch,
        scenario,
        params,
        plant,
        where,
        lead,
    )

    error = record["error"]
    first, rest = error["message"].split("; ", 1)
    [rank] = re.findall(r"(/\S+/rank-00000)\b", first)[:1]
    cut = f"{rank}/{where}".rstrip("/")
    assert error["kind"] == "verify_mismatch", error
    assert first.endswith(witness.format(dir=rank)), first
    assert rest.startswith(
        f"verify faults: listdir EIO 1, first verify: listdir of {cut} raised EIO"
    ), rest


@pytest.mark.parametrize(
    ("scenario", "params", "where", "witness"),
    [
        pytest.param(
            "metadata.list", SCANS, "d0000001", "extra", id="scans-extra-then-emfile"
        ),
        pytest.param(
            "metadata.mkdir_tree", TREE, "d0", "d0/extra", id="tree-extra-then-emfile"
        ),
    ],
)
def test_listing_keeps_what_it_showed_through_a_raised_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    where: str,
    witness: str,
) -> None:
    """A verify listing that returns an unexpected entry, then an entry whose
    `lstat` raises EMFILE, fails the run with `verify_mismatch` naming the
    unexpected entry, with the EMFILE after it."""
    record = run_cut_verify(
        tmp_path / "t",
        tmp_path / "out",
        monkeypatch,
        scenario,
        params,
        extra_in(where),
        where,
        ["extra"],
        make_os=StarvedOs,
    )

    error = record["error"]
    first, rest = error["message"].split("; ", 1)
    assert error["kind"] == "verify_mismatch", error
    assert first.endswith(UNEXPECTED.format(witness)), first
    assert rest.startswith("rank 0 also failed, scenario_error: lstat of "), rest
    assert "raised EMFILE: the client ran out of file descriptors" in rest


class CutThenStarvedOs(CutOs):
    """An `os` whose `scandir` of `path` gives a `cut_listing`, and whose `scandir`
    of a directory whose path ends in `starved` raises EMFILE."""

    def __init__(
        self, path: str, lead: list[str], blind: set[str], cut: bool, starved: str
    ) -> None:
        super().__init__(path, lead, blind, cut)
        self.starved = starved

    def scandir(self, path: str) -> Any:
        if path.endswith(self.starved):
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), path)
        return super().scandir(path)


EMFILE_WORDS = (
    "raised EMFILE: the client ran out of file descriptors, a client limit and not "
    "a storage error; raise RLIMIT_NOFILE or fs.file-max"
)


@pytest.mark.parametrize(
    ("scenario", "params", "root", "where", "lead", "blind", "cut", "starved", "want"),
    [
        pytest.param(
            "metadata.list",
            SCANS,
            "prism-list-{run_id}/rank-00000",
            "d0000001",
            ["f0000000"],
            set(),
            True,
            "/d0000003",
            (
                "listdir of {rank}/d0000003 {emfile}; rank 0 also failed, "
                "scenario_error: verify faults: listdir EIO 1, first verify: listdir "
                "of {rank}/d0000001 raised EIO; 5 of 8 entries checked"
            ),
            id="scans-cut-then-starved",
        ),
        pytest.param(
            "metadata.list",
            SCANS,
            "prism-list-{run_id}/rank-00000",
            "d0000001",
            ["f0000000"],
            set(),
            True,
            "/d0000002",
            (
                "listdir of {rank}/d0000002 {emfile}; rank 0 also failed, "
                "scenario_error: verify faults: listdir EIO 1, first verify: listdir "
                "of {rank}/d0000001 raised EIO; 3 of 8 entries checked"
            ),
            id="scans-cut-then-starved-before-the-last",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            TREE,
            "prism-{run_id}/rank-00000",
            "",
            ["d0", "d1"],
            {"d1"},
            False,
            "/rank-00000/d0",
            (
                "listdir of {rank}/d0 {emfile}; rank 0 also failed, scenario_error: "
                "verify faults: lstat EIO 1, first verify: lstat of {rank}/d1 raised "
                "EIO; 1 of 6 entries checked"
            ),
            id="tree-unclassified-then-starved",
        ),
        pytest.param(
            "metadata.create",
            CREATE,
            "prism-{run_id}/rank-00000",
            "",
            [f"f000000{i}" for i in range(5)],
            {"f0000003"},
            False,
            None,
            (
                "open of {rank}/f0000004 {emfile}; rank 0 also failed, "
                "scenario_error: verify faults: lstat EIO 1, first verify: lstat of "
                "{rank}/f0000003 raised EIO; 3 of 5 files checked"
            ),
            id="create-unclassified-then-starved-read",
        ),
    ],
)
def test_verify_keeps_its_lookup_faults_through_a_later_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    root: str,
    where: str,
    lead: list[str],
    blind: set[str],
    cut: bool,
    starved: str | None,
    want: str,
) -> None:
    """A verify listing that a fault cuts short, or an entry whose `lstat` meets
    EIO, then a later listing or read that raises EMFILE, fails the run with the
    EMFILE and the earlier fault after it as the rank's note, with the entries
    or files it checked of those it counts."""
    if starved is None:
        make_os: Callable[..., Any] = CutOs
        fail_on_call(
            monkeypatch,
            prism_bench.scenarios.metadata,
            "read_into_and_close",
            4,
            "EMFILE",
        )
    else:

        def make_os(path: str, lead: list[str], blind: set[str], cut: bool) -> Any:
            return CutThenStarvedOs(path, lead, blind, cut, starved)

    record = run_cut_verify(
        tmp_path / "t",
        tmp_path / "out",
        monkeypatch,
        scenario,
        params,
        no_damage,
        where,
        lead,
        blind,
        cut,
        make_os=make_os,
        clock=TickingClock(),
    )

    rank = tmp_path / "t" / root.format(run_id=record["run_id"])
    assert (record["error"]["kind"], record["error"]["message"]) == (
        "scenario_error",
        want.format(rank=rank, emfile=EMFILE_WORDS),
    )


class SuffixCutOs(CutOs):
    """An `os` whose `scandir` of a directory whose path ends in `path` gives a
    `cut_listing` of that directory."""

    def scandir(self, path: str) -> Any:
        where, lead, blind, cut = self.listing
        if path.endswith(where):
            return nullcontext(cut_listing(path, lead, blind, cut))
        return os.scandir(path)


@pytest.mark.parametrize("holder", [0, 2])
def test_verify_keeps_a_ranks_lookup_fault_through_its_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, holder: int
) -> None:
    """On three ranks, rank `holder`'s verify listing shows its second file with a
    type that `lstat` cannot read, and its second payload read then raises EMFILE.
    The run fails under that rank with the EMFILE, and the `lstat` fault follows
    as the rank's own note."""
    mine = f"/rank-{holder:05d}"
    names = ["f0000000", "f0000001", "f0000002"]
    fake = SuffixCutOs(mine, names, {"f0000001"}, False)
    monkeypatch.setattr(prism_bench.scenarios.metadata, "os", fake)
    fail_on_call(
        monkeypatch,
        prism_bench.scenarios.metadata,
        "read_into_and_close",
        2,
        "EMFILE",
        lambda path: f"{mine}/" in path,
    )
    params = {"files_per_rank": 3, "file_size": "4KiB"}
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": "3", "PRISM_RDZV": rdzv}
        return run_job("metadata.create", str(tmp_path), params, out, environ=environ)

    codes = run_thread_ranks(3, rank_main)
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    d = tmp_path / f"prism-{record['run_id']}{mine}"
    assert (codes, record["error"]) == (
        dict.fromkeys(range(3), 4),
        {
            "kind": "scenario_error",
            "message": (
                f"open of {d}/f0000002 {EMFILE_WORDS}; rank {holder} also failed, "
                f"scenario_error: verify faults: lstat EIO 1, first verify: lstat of "
                f"{d}/f0000001 raised EIO; 1 of 3 files checked"
            ),
            "rank": holder,
            "capability": None,
        },
    )


def test_a_wrong_listing_count_keeps_the_verify_faults_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The phase's listing saw a name that is gone at verify, and verify's own
    listing then fails with EIO, so the run fails with `verify_mismatch` in the
    count's words, with the EIO after it as the rank's own note."""
    cls = load_scenario("metadata.list")
    setup = cls.setup

    def setup_then_add(self: Any, ctx: RunContext, *args: Any) -> None:
        setup(self, ctx, *args)
        (ctx.workdir / "rank-00000" / "extra").write_bytes(b"")

    monkeypatch.setattr(cls, "setup", setup_then_add)
    params = {"files_per_rank": 2, "listings": 1, "duration_s": None}

    record = run_cut_verify(
        tmp_path / "t",
        tmp_path / "out",
        monkeypatch,
        "metadata.list",
        params,
        lambda rank: (rank / "extra").unlink(),
        "",
        [],
    )

    rank = tmp_path / "t" / f"prism-{record['run_id']}" / "rank-00000"
    count = f"a listing of {rank} saw 3 entries, not 2"
    faults = (
        f"verify faults: listdir EIO 1, first verify: listdir of {rank} raised EIO; "
        "0 of 2 entries checked"
    )
    assert (record["error"]["kind"], record["error"]["message"]) == (
        "verify_mismatch",
        f"{count}; rank 0 also failed, scenario_error: {faults}",
    )


@pytest.mark.parametrize(
    ("scenario", "params", "where", "lead", "blind", "cut", "want"),
    [
        pytest.param(
            "metadata.create",
            CREATE,
            "",
            ["f0000000", "f0000001"],
            set(),
            True,
            "listdir EIO 1, first verify: listdir of {cut} raised EIO; "
            "2 of 5 files checked",
            id="create-cut",
        ),
        pytest.param(
            "metadata.mkdir",
            {"files_per_rank": 5},
            "",
            ["d0000000"],
            set(),
            True,
            "listdir EIO 1, first verify: listdir of {cut} raised EIO; "
            "1 of 5 entries checked",
            id="mkdir-cut",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            TREE,
            "",
            ["d0"],
            set(),
            True,
            "listdir EIO 1, first verify: listdir of {cut} raised EIO; "
            "3 of 6 entries checked",
            id="tree-cut",
        ),
        pytest.param(
            "metadata.list",
            SCANS,
            "d0000001",
            ["f0000000"],
            set(),
            True,
            "listdir EIO 1, first verify: listdir of {cut} raised EIO; "
            "7 of 8 entries checked",
            id="scans-cut",
        ),
        pytest.param(
            "metadata.create",
            CREATE,
            "",
            [f"f000000{i}" for i in range(5)],
            {"f0000003"},
            False,
            "lstat EIO 1, first verify: lstat of {cut}/f0000003 raised EIO; "
            "4 of 5 files checked",
            id="create-unclassified",
        ),
        pytest.param(
            "metadata.mkdir_tree",
            TREE,
            "",
            ["d0", "d1"],
            {"d1"},
            False,
            "lstat EIO 1, first verify: lstat of {cut}/d1 raised EIO; "
            "3 of 6 entries checked",
            id="tree-unclassified",
        ),
    ],
)
def test_incomplete_listing_alone_invents_no_missing_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    where: str,
    lead: list[str],
    blind: set[str],
    cut: bool,
    want: str,
) -> None:
    """A verify listing that fails partway, or returns an entry whose type its
    `lstat` cannot tell, over an undamaged directory fails the run with
    `scenario_error` naming the storage error, and no entry the listing did not
    show counts as missing. The entries it did show are checked."""
    record = run_cut_verify(
        tmp_path / "t",
        tmp_path / "out",
        monkeypatch,
        scenario,
        params,
        no_damage,
        where,
        lead,
        blind,
        cut,
    )

    error = record["error"]
    [rank] = re.findall(r"(/\S+/rank-00000)\b", error["message"])[:1]
    cut_dir = f"{rank}/{where}".rstrip("/")
    assert (error["kind"], error["message"]) == (
        "scenario_error",
        "verify faults: " + want.format(cut=cut_dir),
    )


def test_unclassified_unexpected_entry_fails_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listed name that the rank never made fails verify with `verify_mismatch`
    though its `lstat` raised EIO, since the listing showed it exists."""
    record = run_cut_verify(
        tmp_path / "t",
        tmp_path / "out",
        monkeypatch,
        "metadata.create",
        CREATE,
        extra_in(""),
        "",
        ["extra", *(f"f000000{i}" for i in range(5))],
        {"extra"},
        False,
    )

    error = record["error"]
    first, rest = error["message"].split("; ", 1)
    assert (error["kind"], first.split(": ", 1)[1]) == (
        "verify_mismatch",
        "0 missing [], 1 unexpected ['extra']",
    )
    assert rest.startswith("verify faults: lstat EIO 1, first verify: lstat of ")


def test_clean_retry_keeps_an_entry_a_cut_listing_showed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A planned `metadata.create` job whose first attempt listed a foreign entry
    before its listing failed with EIO, and whose retry passed, fails the plan's
    `verify` check."""
    target = tmp_path / "t"
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "retry",
            "intent": "keep a foreign entry that a clean retry follows",
            "targets": {"t": str(target)},
            "jobs": [
                {
                    "name": "create",
                    "scenario": "metadata.create",
                    "target": "t",
                    "ranks": 1,
                    "repeat": 1,
                    "params": CREATE,
                }
            ],
        }
    )
    [planned] = expand(plan, require_paths=False)
    failed = run_cut_verify(
        target,
        tmp_path / "a",
        monkeypatch,
        "metadata.create",
        CREATE,
        extra_in(""),
        "",
        ["extra"],
    )
    run_job("metadata.create", str(target), CREATE, tmp_path / "b", environ={})
    [path] = (tmp_path / "b").glob("*.json")
    retry = json.loads(path.read_text())
    records = [
        RunRecord.model_validate({**r, "job_id": planned.spec.job_id})
        for r in (failed, retry)
    ]
    verdict = evaluate(plan, records)

    assert (failed["error"]["kind"], retry["status"]) == ("verify_mismatch", "ok")
    assert verdict.verdict == "fail"
    assert [(r.metric, r.verdict, r.reason) for r in verdict.results] == [
        ("verify", "fail", "verify mismatch")
    ]


class NoFdsBelow:
    """An `os` whose `scandir` of any directory below `top` raises EMFILE."""

    def __init__(self, top: str) -> None:
        self.top = top

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def scandir(self, path: str) -> Any:
        if path != self.top:
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), path)
        return os.scandir(path)


def test_tree_walk_keeps_an_entry_through_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tree walk whose top listing returned a foreign entry, and whose next
    listing raises for EMFILE, fails the run with `verify_mismatch` naming the
    entry, with the EMFILE after it."""
    cls = load_scenario("metadata.mkdir_tree")
    verify = cls.verify

    def starved_verify(self: Any, ctx: RunContext, model: Any) -> None:
        rank = ctx.workdir / "rank-00000"
        (rank / "extra").write_bytes(b"")
        with monkeypatch.context() as m:
            m.setattr(prism_bench.scenarios.metadata, "os", NoFdsBelow(str(rank)))
            verify(self, ctx, model)

    monkeypatch.setattr(cls, "verify", starved_verify)
    run_job("metadata.mkdir_tree", str(tmp_path), TREE, tmp_path / "out", environ={})

    [path] = (tmp_path / "out").glob("*.json")
    error = json.loads(path.read_text())["error"]
    first, rest = error["message"].split("; ", 1)
    assert (error["kind"], first.split(": ", 1)[1]) == (
        "verify_mismatch",
        "0 missing [], 1 unexpected ['extra']",
    )
    assert rest.startswith("rank 0 also failed, scenario_error: listdir of "), rest
    assert "raised EMFILE: the client ran out of file descriptors" in rest


def truncate_second(ctx: RunContext) -> None:
    os.truncate(ctx.workdir / "rank-00000" / "f0000001", 100)


@pytest.mark.parametrize("kind", LATER)
def test_size_check_keeps_a_wrong_size_through_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """A file cut to 100 bytes, then a `stat` of a later file that raises, for
    EMFILE, ENFILE, a raised EIO, or a bug, fails the run with `verify_mismatch`
    naming the cut file, with the raise after it."""
    code, record, read = run_with_faults(
        tmp_path,
        monkeypatch,
        "metadata.create",
        CREATE,
        truncate_second,
        "stat_size",
        4,
        kind,
    )

    message = record["error"]["message"]
    assert (code, record["error"]["kind"], len(read)) == (4, "verify_mismatch", 4)
    assert message.split(";")[0].endswith("/rank-00000/f0000001 with 100")
    assert later_words(kind, read[-1]) in message


class RaisingLstat:
    """An `os` whose `lstat` of a path ending in `name` raises the `kind` error
    of `LATER`."""

    def __init__(self, name: str, kind: str) -> None:
        self.name, self.kind = name, kind

    def __getattr__(self, attr: str) -> Any:
        return getattr(os, attr)

    def lstat(self, path: str) -> os.stat_result:
        if path.endswith(self.name):
            later_error(self.kind, path)
        return os.lstat(path)


@pytest.mark.parametrize("kind", ["EMFILE", "ENFILE", "bug"])
def test_shared_lookups_keep_a_wrong_type_through_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Under `shared`, a directory in place of the rank's second file, then an
    `lstat` of its fourth that raises, for EMFILE, ENFILE, or a bug, fails the
    run with `verify_mismatch` naming the second file, with the raise after it."""
    cls = load_scenario("metadata.create")
    verify = cls.verify

    def planted_verify(self: Any, ctx: RunContext, model: Any) -> None:
        second = ctx.workdir / "shared" / "r00000-f0000001"
        second.unlink()
        second.mkdir()
        with monkeypatch.context() as m:
            raising = RaisingLstat("r00000-f0000003", kind)
            m.setattr(prism_bench.scenarios.metadata, "os", raising)
            verify(self, ctx, model)

    monkeypatch.setattr(cls, "verify", planted_verify)
    params = {**CREATE, "layout": "shared"}
    run_job("metadata.create", str(tmp_path), params, tmp_path / "out", environ={})

    [path] = (tmp_path / "out").glob("*.json")
    error = json.loads(path.read_text())["error"]
    first, rest = error["message"].split("; ", 1)
    words = "bug while reading" if kind == "bug" else f"raised {kind}"
    assert error["kind"] == "verify_mismatch", error
    assert re.fullmatch(
        r"1 of 5 entries in \S+/shared are not regular files, "
        r"first r00000-f0000001",
        first,
    ), first
    assert rest.startswith("rank 0 also failed, scenario_error: ") and words in rest, (
        rest
    )


@pytest.mark.parametrize(
    ("scenario", "name", "tail"),
    [
        pytest.param(
            "metadata.mkdir", "r00000-d0000002", "4 of 5 entries checked", id="mkdir"
        ),
        pytest.param(
            "metadata.create", "r00000-f0000002", "4 of 5 files checked", id="create"
        ),
    ],
)
def test_shared_lookup_fault_counts_its_entry_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    name: str,
    tail: str,
) -> None:
    """Under `shared`, an `lstat` of the rank's third entry that meets EIO fails
    the run with `scenario_error` naming the fault, whose words count that entry
    once in the total of 5, as the read the fault left unread."""
    monkeypatch.setattr(prism_bench.scenarios.metadata, "os", RaisingLstat(name, "EIO"))

    code = run_job(scenario, str(tmp_path), SHARED, tmp_path / "out", environ={})

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    d = tmp_path / f"prism-{record['run_id']}" / "shared"
    assert (code, record["error"]) == (
        4,
        {
            "kind": "scenario_error",
            "message": (
                f"verify faults: lstat EIO 1, first verify: lstat of {d}/{name} "
                f"raised EIO; {tail}"
            ),
            "rank": 0,
            "capability": None,
        },
    )


class LstatErrors:
    """An `os` whose `lstat` of a path that ends in a key of `errors` raises the
    `OSError` of the key's errno."""

    def __init__(self, errors: dict[str, int]) -> None:
        self.errors = errors

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def lstat(self, path: str) -> os.stat_result:
        for end, code in self.errors.items():
            if path.endswith(end):
                raise OSError(code, os.strerror(code), path)
        return os.lstat(path)


def test_shared_lookups_that_raise_count_every_file_left_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `shared`, an `lstat` of the rank's second file that meets EIO, then
    one of its fourth that raises EMFILE, fails the run with the EMFILE and the
    EIO after it. Verify reads no payload after the raise, so the EIO's total
    counts all 5 files: the fault's file, and the 4 others as skipped, the 2
    looked up before the raise among them."""
    errors = {"r00000-f0000001": errno.EIO, "r00000-f0000003": errno.EMFILE}
    monkeypatch.setattr(prism_bench.scenarios.metadata, "os", LstatErrors(errors))

    code = run_job(
        "metadata.create", str(tmp_path), SHARED, tmp_path / "out", environ={}
    )

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    d = tmp_path / f"prism-{record['run_id']}" / "shared"
    assert (code, record["error"]) == (
        4,
        {
            "kind": "scenario_error",
            "message": (
                f"lstat of {d}/r00000-f0000003 {EMFILE_WORDS}; rank 0 also failed, "
                "scenario_error: verify faults: lstat EIO 1, first verify: lstat of "
                f"{d}/r00000-f0000001 raised EIO; 0 of 5 files checked"
            ),
            "rank": 0,
            "capability": None,
        },
    )


class StarvedAt:
    """An `os` whose `scandir` and `lstat` of a path that ends in `end` raise
    EMFILE, as for a client out of file descriptors, which `classify` raises."""

    def __init__(self, end: str) -> None:
        self.end = end

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def scandir(self, path: str) -> Any:
        self._starve(path)
        return os.scandir(path)

    def lstat(self, path: str) -> os.stat_result:
        self._starve(path)
        return os.lstat(path)

    def _starve(self, path: str) -> None:
        if path.endswith(self.end):
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), path)


def run_ranks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    world: int,
) -> tuple[dict[int, int], dict[str, Any]]:
    """Run `scenario` with `params` on `world` thread ranks over loopback, with
    `tmp_path` as the target, and return each rank's exit code and the record."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": str(world),
            "PRISM_RDZV": rdzv,
        }
        return run_job(scenario, str(tmp_path), params, out, environ=environ)

    codes = run_thread_ranks(world, rank_main)
    [path] = out.glob("*.json")
    return codes, json.loads(path.read_text())


LOST_THEN_STARVED = [
    pytest.param(
        "metadata.mkdir_tree",
        TREE,
        "rank-{r:05d}",
        "d1/d1",
        Path.rmdir,
        "d1/d0",
        "listdir",
        6,
        id="tree",
    ),
    pytest.param(
        "metadata.create",
        SHARED,
        "shared",
        "r{r:05d}-f0000001",
        Path.unlink,
        "r{r:05d}-f0000003",
        "lstat",
        5,
        id="shared",
    ),
]
"""Each lookup whose later raise a missing entry must survive: a tree walk, which
lists `d1` to its end without `d1/d1` before its listing of `d1/d0` raises, and
the lookups of `shared`, where the `lstat` of the second file finds no file before
that of the fourth raises."""


@pytest.mark.parametrize(("world", "holder"), [(1, 0), (3, 0), (3, 2)])
@pytest.mark.parametrize(
    ("scenario", "params", "layout", "lost", "lose", "starved", "call", "entries"),
    LOST_THEN_STARVED,
)
def test_lookups_keep_a_missing_entry_through_a_later_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    layout: str,
    lost: str,
    lose: Callable[[Path], None],
    starved: str,
    call: str,
    entries: int,
    world: int,
    holder: int,
) -> None:
    """Rank `holder` of `world` loses an entry its phase made, its verify's lookup
    shows the entry missing, and a later lookup raises EMFILE. The run fails with
    `verify_mismatch` naming the missing entry under that rank, with the EMFILE as
    the rank's own note."""
    mine, gone, raised = (x.format(r=holder) for x in (layout, lost, starved))
    starve = StarvedAt(f"/{mine}/{raised}")
    monkeypatch.setattr(prism_bench.scenarios.metadata, "os", starve)
    cls = load_scenario(scenario)
    verify = cls.verify

    def lose_then_verify(self: Any, ctx: RunContext, model: Any) -> None:
        if ctx.rank.rank == holder:
            lose(ctx.workdir / mine / gone)
        verify(self, ctx, model)

    monkeypatch.setattr(cls, "verify", lose_then_verify)

    codes, record = run_ranks(tmp_path, monkeypatch, scenario, params, world)

    d = tmp_path / f"prism-{record['run_id']}" / mine
    assert (codes, record["error"]) == (
        dict.fromkeys(range(world), 4),
        {
            "kind": "verify_mismatch",
            "message": (
                f"expected {entries} entries in {d}: 1 missing ['{gone}'], 0 "
                f"unexpected []; rank {holder} also failed, scenario_error: {call} "
                f"of {d}/{raised} {EMFILE_WORDS}"
            ),
            "rank": holder,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("scenario", "params", "layout", "starved", "call"),
    [
        pytest.param(
            "metadata.mkdir_tree", TREE, "rank-00000", "d1", "listdir", id="tree"
        ),
        pytest.param(
            "metadata.create",
            SHARED,
            "shared",
            "r00000-f0000003",
            "lstat",
            id="shared",
        ),
    ],
)
def test_a_raised_lookup_alone_invents_no_missing_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    layout: str,
    starved: str,
    call: str,
) -> None:
    """An undamaged verify whose lookup raises EMFILE, the listing of `d1` in a
    tree walk or the `lstat` of the fourth file under `shared`, fails the run with
    the EMFILE alone, since no name below a listing that did not run to its end,
    or that no `lstat` looked up, counts as missing."""
    starve = StarvedAt(f"/{layout}/{starved}")
    monkeypatch.setattr(prism_bench.scenarios.metadata, "os", starve)

    code = run_job(scenario, str(tmp_path), params, tmp_path / "out", environ={})

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    d = tmp_path / f"prism-{record['run_id']}" / layout
    assert (code, record["error"]) == (
        4,
        {
            "kind": "scenario_error",
            "message": f"{call} of {d}/{starved} {EMFILE_WORDS}",
            "rank": 0,
            "capability": None,
        },
    )


def test_a_walk_keeps_an_entry_missing_below_a_cut_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tree walk whose top listing fails with EIO after it returned `d0`, and
    whose listing of `d0` then runs to its end without `d0/d1`, fails the run with
    `verify_mismatch` naming `d0/d1` as missing, with the EIO after it and the
    entries the walk checked."""
    record = run_cut_verify(
        tmp_path / "t",
        tmp_path / "out",
        monkeypatch,
        "metadata.mkdir_tree",
        TREE,
        lambda rank: (rank / "d0" / "d1").rmdir(),
        "",
        ["d0"],
    )

    rank = tmp_path / "t" / f"prism-{record['run_id']}" / "rank-00000"
    assert (record["error"]["kind"], record["error"]["message"]) == (
        "verify_mismatch",
        (
            f"expected 6 entries in {rank}: 1 missing ['d0/d1'], 0 unexpected []; "
            f"verify faults: listdir EIO 1, first verify: listdir of {rank} raised "
            "EIO; 3 of 6 entries checked"
        ),
    )


def test_clean_retry_keeps_an_entry_missing_before_a_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A planned `metadata.mkdir_tree` job whose first attempt's walk listed `d1`
    to its end without `d1/d1` before its listing of `d1/d0` raised EMFILE, and
    whose retry passed, fails the plan's `verify` check."""
    target = tmp_path / "t"
    target.mkdir()
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "retry",
            "intent": "keep a missing entry that a clean retry follows",
            "targets": {"t": str(target)},
            "jobs": [
                {
                    "name": "tree",
                    "scenario": "metadata.mkdir_tree",
                    "target": "t",
                    "ranks": 1,
                    "repeat": 1,
                    "params": TREE,
                }
            ],
        }
    )
    [planned] = expand(plan, require_paths=False)
    cls = load_scenario("metadata.mkdir_tree")
    verify = cls.verify

    def lose_then_verify(self: Any, ctx: RunContext, model: Any) -> None:
        (ctx.workdir / "rank-00000" / "d1" / "d1").rmdir()
        with monkeypatch.context() as m:
            starve = StarvedAt("/rank-00000/d1/d0")
            m.setattr(prism_bench.scenarios.metadata, "os", starve)
            verify(self, ctx, model)

    with monkeypatch.context() as m:
        m.setattr(cls, "verify", lose_then_verify)
        run_job("metadata.mkdir_tree", str(target), TREE, tmp_path / "a", environ={})
    run_job("metadata.mkdir_tree", str(target), TREE, tmp_path / "b", environ={})
    failed, retry = (
        json.loads(next((tmp_path / d).glob("*.json")).read_text()) for d in "ab"
    )
    records = [
        RunRecord.model_validate({**r, "job_id": planned.spec.job_id})
        for r in (failed, retry)
    ]
    verdict = evaluate(plan, records)

    assert (failed["error"]["kind"], retry["status"]) == ("verify_mismatch", "ok")
    assert [(r.metric, r.verdict, r.reason) for r in verdict.results] == [
        ("verify", "fail", "verify mismatch")
    ]


def test_a_hot_file_stat_fault_is_worded_as_a_verify_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `stat` of the hot file that meets EIO in verify fails the run with
    `scenario_error` in the words of a verify read, `first verify: stat of ...`,
    with the hot file left unread."""
    real = prism_bench.storage.faults.stat_size

    def eio_on_hot(path: str | Path) -> int | Fault:
        if str(path).endswith("/shared/hot"):
            return Fault("stat", "EIO", str(path))
        return real(path)

    monkeypatch.setattr(prism_bench.scenarios.metadata, "stat_size", eio_on_hot)
    params = {"hot": True, "layout": "shared", "files_per_rank": 2}

    code = run_job("metadata.stat", str(tmp_path), params, tmp_path / "out", environ={})

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    hot = tmp_path / f"prism-{record['run_id']}" / "shared" / "hot"
    assert (code, record["error"]) == (
        4,
        {
            "kind": "scenario_error",
            "message": (
                f"verify faults: stat EIO 1, first verify: stat of {hot} raised EIO; "
                "0 of 1 files checked"
            ),
            "rank": 0,
            "capability": None,
        },
    )


def fault_stats(monkeypatch: pytest.MonkeyPatch, eio: str, bug: str | None) -> None:
    """Make metadata's `stat_size` return the `Fault` of an EIO for the path that
    ends in `eio`, and raise as a bug for the one that ends in `bug`."""
    real = prism_bench.storage.faults.stat_size

    def faulted(path: str | Path) -> int | Fault:
        if str(path).endswith(eio):
            return Fault("stat", "EIO", str(path))
        if bug is not None and str(path).endswith(bug):
            later_error("bug", str(path))
        return real(path)

    monkeypatch.setattr(prism_bench.scenarios.metadata, "stat_size", faulted)


@pytest.mark.parametrize(
    ("bug", "starved", "lead"),
    [
        pytest.param(
            None, 3, "open of {d}/f0000003 {emfile}", id="stat-eio-then-starved-read"
        ),
        pytest.param(
            "/f0000003", 0, "bug while reading {d}/f0000003", id="stat-eio-then-bug"
        ),
    ],
)
def test_payload_check_counts_every_file_through_a_later_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bug: str | None,
    starved: int,
    lead: str,
) -> None:
    """The `stat` of the second of five files meets EIO, then the third payload read
    raises EMFILE, or the `stat` of the fourth file raises as a bug. The run fails
    with the raise, and the EIO follows as the rank's note with the 2 files it
    checked of all 5, the file whose read or `stat` raised and each file after it
    counted as skipped."""
    fault_stats(monkeypatch, "/f0000001", bug)
    if starved:
        fail_on_call(
            monkeypatch,
            prism_bench.scenarios.metadata,
            "read_into_and_close",
            starved,
            "EMFILE",
        )

    code = run_job(
        "metadata.create", str(tmp_path), CREATE, tmp_path / "out", environ={}
    )

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    d = tmp_path / f"prism-{record['run_id']}" / "rank-00000"
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        "scenario_error",
        lead.format(d=d, emfile=EMFILE_WORDS)
        + "; rank 0 also failed, scenario_error: verify faults: stat EIO 1, first "
        f"verify: stat of {d}/f0000001 raised EIO; 2 of 5 files checked",
    )


@pytest.mark.parametrize("changed", [False, True])
def test_payload_check_judges_bytes_before_eio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: bool
) -> None:
    """A cut payload can prove wrong data while the read still counts as unread."""
    storage = prism_bench.storage.faults
    read = storage.read_into_and_close

    def cut(path: str | Path, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = read(path, view)
        if str(path).endswith("/f0000001"):
            held = bytes(view[:8])
            if changed:
                held = bytes([held[0] ^ 0xFF]) + held[1:]
            return storage._cut(Fault("read", "EIO", str(path)), held), shut
        return got, shut

    monkeypatch.setattr(prism_bench.scenarios.metadata, "read_into_and_close", cut)
    params = {"files_per_rank": 2, "file_size": 4096}
    code = run_job(
        "metadata.create", str(tmp_path), params, tmp_path / "out", environ={}
    )
    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    file = f"{tmp_path}/prism-{record['run_id']}/rank-00000/f0000001"
    fault = f"read of {file} raised EIO"
    words = f"verify faults: read EIO 1, first verify: {fault}; 1 of 2 files checked"
    if changed:
        words = f"{file} differs from the seeded payload before {fault}; {words}"
    assert (code, record["error"]) == (
        4,
        {
            "kind": "verify_mismatch" if changed else "scenario_error",
            "message": words,
            "rank": 0,
            "capability": None,
        },
    )


LOST_STAT = {"names": "missing", "files_per_rank": 20}
"""metadata.stat on 2 ranks, whose verify raises each name it found."""


def _stat_ranks(root: Path) -> dict[str, Any]:
    """Run metadata.stat with `LOST_STAT` on 2 thread ranks under `root`, and
    return the record."""
    target = root / "t"
    target.mkdir(parents=True)
    out = root / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": "2",
            "PRISM_RDZV": rdzv,
        }
        return run_job("metadata.stat", str(target), LOST_STAT, out, environ=environ)

    run_thread_ranks(2, rank_main)
    [path] = out.glob("*.json")
    record: dict[str, Any] = json.loads(path.read_text())
    return record


def _found_then_lost(
    mp: pytest.MonkeyPatch, plant: bool, lose: str | None, eio: bool
) -> None:
    """Plant a name rank 0 looks up as missing when `plant`, make rank 1 raise EIO
    in the phase when `eio`, and drop rank 1's hub link where `lose` says: at the
    start of the phase, in the gather of the failed phase's raw docs, or in
    verify."""
    run_phase = StatScenario.run_phase

    def faulted(
        self: StatScenario, phase: Any, ctx: Any, params: Any, rec: Any
    ) -> None:
        me = threading.current_thread().name
        if me == "rank0" and plant:
            Path(self._peer(ctx, params).path(0, "m")).write_bytes(b"")
        if me == "rank1" and lose == "phase":
            drop_rank(ctx.comm)
        if me == "rank1" and eio:
            raise OSError(errno.EIO, "Input/output error", "planted")
        run_phase(self, phase, ctx, params, rec)

    mp.setattr(StatScenario, "run_phase", faulted)
    if lose == "verify":
        verify = StatScenario.verify

        def lost_in_verify(self: StatScenario, ctx: Any, params: Any) -> None:
            if threading.current_thread().name == "rank1":
                drop_rank(ctx.comm)
            verify(self, ctx, params)

        mp.setattr(StatScenario, "verify", lost_in_verify)
    if lose == "gather":
        gather = prism_bench.runner._gather_failed

        def lost_in_gather(comm: Any, *rest: Any) -> None:
            if threading.current_thread().name == "rank1":
                drop_rank(comm)
            gather(comm, *rest)

        mp.setattr(prism_bench.runner, "_gather_failed", lost_in_gather)


@pytest.mark.parametrize(
    ("plant", "lose", "eio", "kind", "verdict"),
    [
        pytest.param(True, None, False, "verify_mismatch", "fail", id="found-only"),
        pytest.param(
            False, "phase", False, "rank_lost", "inconclusive", id="loss-only"
        ),
        pytest.param(True, "phase", False, "verify_mismatch", "fail", id="found-lost"),
        pytest.param(
            True, "gather", True, "verify_mismatch", "fail", id="found-eio-gather-lost"
        ),
        pytest.param(
            True, "verify", False, "verify_mismatch", "fail", id="mismatch-verify-lost"
        ),
    ],
)
def test_a_found_missing_name_survives_a_rank_lost_later(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    plant: bool,
    lose: str | None,
    eio: bool,
    kind: str,
    verdict: str,
) -> None:
    """Rank 0 finds a planted missing name, which it witnesses in the phase and
    its verify raises, and rank 1 is lost: in the phase, in the gather of the
    failed phase's raw docs after rank 1's EIO, or in verify. Rank 0 judges what
    it knows, so the record keeps `verify_mismatch` and a healthy retry leaves the
    plan failed. A loss alone ends `rank_lost` and leaves the plan inconclusive
    beside the healthy retry, since the lost rank's findings never reached
    rank 0."""
    with monkeypatch.context() as mp:
        _found_then_lost(mp, plant, lose, eio)
        record = _stat_ranks(tmp_path / "faulted")
    healthy = _stat_ranks(tmp_path / "healthy")
    paths = [
        next((tmp_path / d / "out").glob("*.json")) for d in ("faulted", "healthy")
    ]
    judged = judge_attempts(tmp_path, "metadata.stat", 2, LOST_STAT, paths, capsys)
    assert (healthy["status"], record["error"]["kind"], judged.verdict) == (
        "ok",
        kind,
        verdict,
    )


def test_wrong_listing_count_survives_a_failed_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A foreign entry makes each timed listing of `metadata.list` see 6 entries,
    not 5, which the phase judges as each listing ends, and the phase then fails,
    so no verify runs: the run still fails with `verify_mismatch`."""
    setup = ListScenario.setup

    def set_up_then_add(self: ListScenario, ctx: RunContext, params: Any) -> None:
        setup(self, ctx, params)
        (ctx.workdir / "rank-00000" / "foreign").touch()

    monkeypatch.setattr(ListScenario, "setup", set_up_then_add)
    fail_after_phase(monkeypatch, ListScenario, "list")
    target = tmp_path / "target"
    target.mkdir()
    params = {"files_per_rank": 5, "listings": 3, "duration_s": None}
    run_job("metadata.list", str(target), params, tmp_path / "out", environ={})
    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    workdir = f"{target}/prism-{record['run_id']}/rank-00000"
    assert (record["error"]["kind"], record["error"]["message"]) == (
        "verify_mismatch",
        f"a listing of {workdir} saw 6 entries, not 5{AFTER_PHASE}",
    )
