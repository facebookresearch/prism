# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The promise table, the "checked by" column for each scenario that has a module
of its own, promises that every rank's mount must give, the NFS replace
promise that readers on the writer's node drop, the words of a violation counted
by call, rank pairing, the local-target check, op bytes as the syscalls returned them, a
short append as an IO error, the coord.lock verdict on finds of what a failed
clear of the owner slot may have left, the append log's fd that the runner or teardown
closes once, the pure checkers of the `coord.*` scenarios on literal
observations, how a failing or killed rank ends a run, for each check, a run
through `run_job` with a planted fault that the check catches, replace bodies
that the seed fixes, a stale last version that fails only under
close_to_open, a replace reader that follows a writer slower than `timeout_s` and
the failure of one that stopped on it before the writer, a pingpong hand-off that
holds no hashing, the visibility priming and pingpong ready write that lie between
ops, a pingpong that ends at its first timeout, the final pingpong reads of
data and ack that verify judges, a lock verify that
takes no fcntl lock, an excl_file wait that sleeps between creates, polls that
succeed too late, a pingpong teardown that removes
the pair's files, the `durability` and `io_mode` that coord.lock, coord.pingpong,
and coord.append record and the fsyncs that `durability=fsync` makes, the
calls of each visibility `poll`, the `poll=dir_mtime` gate, op spans of the `coord.*` and `swarm.*` scenarios that build no
paths, a claim rank's one pass in the order of a shuffled full listing, tried
with no listing, and its end under a rename that moves nothing, and
the `duration_s` stonewall: its default and the default caps, the ops verify
expects after it, the claim rank that it stops with no listing, the pingpong
initiator and the visibility ranks that end the rounds, the replace reader that
still stops at `timeout_s`, the replace versions a stopped writer left,
the replace writer that starts no round after a pause that wakes at the stonewall,
and the replace writer that `exhausted_ranks` counts and the pingpong partner and
the replace reader without files that it leaves out."""

import contextlib
import errno
import fcntl
import functools
import hashlib
import inspect
import itertools
import json
import multiprocessing
import os
import re
import resource
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path, PurePath
from types import SimpleNamespace
from typing import Any, Literal, get_args

import pytest
from check_scenario import run_case
from pydantic import ValidationError
from support.custody import findings
from support.fakes import (
    PacedClock,
    SharedClock,
    SharedCount,
    SteppedClock,
    TickingClock,
    cut_scan,
)
from support.fds import held
from support.lock_plant import Plant
from support.mounts import thread_rank
from support.planted import run_ranks, sigterm_rank1
from support.raises import (
    AFTER_PHASE,
    EMFILE_WORDS,
    LATER,
    fail_after_phase,
    later_error,
    later_words,
)
from support.ranks import (
    HANG_S,
    Notes,
    drop_rank,
    free_port,
    lose_in_verify,
    reaped,
    run_process_ranks,
    run_thread_ranks,
)
from test_doc_links import ROOT
from test_workers import plant_end

from prism_bench import summary
from prism_bench.cli import main
from prism_bench.clock import Clock, FakeClock, MonotonicClock
from prism_bench.dist.comm import LocalComm
from prism_bench.dist.context import ContextConflict, RankContext
from prism_bench.errors import ErrorKind
from prism_bench.measure import Recorder, SpanKind
from prism_bench.plan.evaluate import evaluate, phase_caveats
from prism_bench.plan.expand import expand
from prism_bench.plan.model import QualificationPlan
from prism_bench.record import (
    PhaseRecord,
    Property,
    RunRecord,
    SemanticsCheck,
    StaleRead,
    TargetInfo,
    violation_counts,
)
from prism_bench.runner import common_promises, precise_sleep
from prism_bench.scenarios import REGISTRY, coord, load_scenario, swarm_board, workers
from prism_bench.scenarios.base import Floor, Json, PhaseSpec, RunContext, VerifyContext
from prism_bench.scenarios.coord import (
    Pairing,
    PingPongParams,
    PingPongScenario,
    PollTally,
    WaitTally,
    append_outcomes,
    bracket,
    check_append,
    check_claim,
    check_lock,
    is_claim,
    lock_wait,
    owner_mark,
    partner,
    promised,
    stale_read,
    task_name,
)
from prism_bench.storage import faults, posix
from prism_bench.storage.buffers import AlignedBuffer
from prism_bench.storage.faults import Fault, Syscall
from prism_bench.storage.posix import IoError
from prism_bench.verdict import Held, Tally, fold, merge, outcome


@pytest.mark.parametrize(
    ("prop", "fs_type", "mount_options", "expected"),
    [
        pytest.param("append_atomic", "ext4", {}, True, id="ext4-append"),
        pytest.param("append_atomic", "nfs4", {}, False, id="nfs4-append"),
        pytest.param("close_to_open", "nfs4", {}, True, id="nfs4-cto"),
        pytest.param("close_to_open", "nfs4", {"nocto": ""}, False, id="nfs4-nocto"),
        pytest.param("fcntl_exclusion", "nfs", {}, True, id="nfs-fcntl"),
        pytest.param("fcntl_exclusion", "nfs", {"nolock": ""}, False, id="nfs-nolock"),
        pytest.param(
            "flock_exclusion",
            "nfs4",
            {"local_lock": "flock"},
            False,
            id="nfs4-local_lock",
        ),
        pytest.param("rename_exclusive", "fuse.sshfs", {}, False, id="fuse-rename"),
        pytest.param("excl_create", "nfs4", {}, False, id="nfs4-excl"),
        pytest.param("rename_exclusive", "nfs4", {}, False, id="nfs4-rename"),
        pytest.param("link_exclusive", "nfs", {}, False, id="nfs-link"),
        pytest.param(
            "fcntl_exclusion",
            "nfs4",
            {"local_lock": "flock"},
            True,
            id="nfs4-local_lock-flock-fcntl",
        ),
        pytest.param("fcntl_exclusion", "lustre", {"flock": ""}, True, id="lu-fcntl"),
        pytest.param("flock_exclusion", "lustre", {"flock": ""}, True, id="lu-flock"),
        pytest.param(
            "fcntl_exclusion", "lustre", {"localflock": ""}, False, id="lu-local-fcntl"
        ),
        pytest.param(
            "flock_exclusion", "lustre", {"localflock": ""}, False, id="lu-local-flock"
        ),
        pytest.param(
            "fcntl_exclusion", "lustre", {"noflock": ""}, False, id="lu-noflock-fcntl"
        ),
        pytest.param(
            "flock_exclusion", "lustre", {"noflock": ""}, False, id="lu-noflock-flock"
        ),
        pytest.param("flock_exclusion", "lustre", {}, False, id="lu-no-option"),
        pytest.param("close_to_open", "lustre", {}, True, id="lu-cto"),
        pytest.param("atomic_replace", "lustre", {}, True, id="lu-replace"),
        pytest.param(
            "rename_exclusive", "lustre", {"flock": ""}, False, id="lu-rename"
        ),
        pytest.param("link_exclusive", "lustre", {"flock": ""}, False, id="lu-link"),
        pytest.param("excl_create", "lustre", {"flock": ""}, False, id="lu-excl"),
        pytest.param("no_estale", "lustre", {"flock": ""}, False, id="lu-estale"),
        pytest.param("append_atomic", "lustre", {"flock": ""}, False, id="lu-append"),
        pytest.param("visible_within_timeout", "lustre", {}, False, id="lu-visible"),
        pytest.param("flock_exclusion", "gpfs", {"flock": ""}, False, id="gpfs-flock"),
        pytest.param("close_to_open", "lustre", {"nocto": ""}, True, id="lu-nocto"),
    ],
)
def test_promised(
    prop: Property, fs_type: str, mount_options: dict[str, str], expected: bool
) -> None:
    assert promised(prop, fs_type, mount_options) is expected


def _mounts(*mounts: tuple[str, dict[str, str]]) -> Callable[[str], TargetInfo]:
    """Return a `target_info` probe that reports `mounts[r]` to rank r of a
    `run_ranks` job, whose ranks are threads."""

    def probe(path: str) -> TargetInfo:
        fs_type, options = mounts[thread_rank()]
        return posix.target_info(path).model_copy(
            update={"fs_type": fs_type, "mount_options": options}
        )

    return probe


@pytest.mark.parametrize(
    ("mounts", "expected"),
    [
        pytest.param([("lustre", {"flock": ""})] * 2, True, id="both-flock"),
        pytest.param(
            [("lustre", {"flock": ""}), ("lustre", {"localflock": ""})],
            False,
            id="one-localflock",
        ),
        pytest.param(
            [("lustre", {"localflock": ""}), ("lustre", {"flock": ""})],
            False,
            id="other-localflock",
        ),
    ],
)
def test_lock_promise_needs_every_rank_mount(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mounts: list[tuple[str, dict[str, str]]],
    expected: bool,
) -> None:
    # mount.lustre(8) keeps flock coherent only among clients that all mount with
    # it, so a client with localflock takes the promise from the whole run.
    params = {"lock_kind": "flock", "ops_per_rank": 2}
    codes, record = run_ranks(
        "coord.lock",
        tmp_path,
        params,
        2,
        monkeypatch,
        probe=_mounts(*mounts),
    )
    [check] = record["semantics"]
    assert (codes, check["promised"]) == ([0, 0], expected)


def test_rank_with_local_mount_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A node that does not mount the shared target resolves it to its own disk, so
    rank 1's local mount fails every rank, not only rank 0's."""
    probe = _mounts(("nfs", {}), ("ext4", {}))
    codes, record = run_ranks(
        "coord.lock", tmp_path, {"ops_per_rank": 2}, 2, monkeypatch, 2, probe
    )
    assert codes == [2, 2]
    assert record["error"] == {
        "kind": "context_conflict",
        "message": "coord.lock needs a target every node shares, ext4 is node-local",
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize("fs_type", ["overlay", "ext2", "ext3", "f2fs"])
@pytest.mark.parametrize(
    ("scenario", "params"),
    [
        pytest.param(
            "coord.lock", {"ops_per_rank": 2, "lock_kind": "flock"}, id="coord.lock"
        ),
        pytest.param(
            "swarm.state",
            {"keys": 1, "ops_per_rank": 2, "duration_s": None},
            id="swarm.state",
        ),
        pytest.param(
            "swarm.checkout",
            {
                "num_files": 4,
                "total_bytes": "16KiB",
                "experiments_per_rank": 1,
                "duration_s": None,
            },
            id="swarm.checkout",
        ),
    ],
)
def test_multi_node_job_refuses_node_local_mounts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fs_type: str,
    scenario: str,
    params: dict[str, object],
) -> None:
    """Both ranks refuse a node-local target before any phase
    when the job spans two nodes."""
    codes, record = run_ranks(
        scenario,
        tmp_path,
        params,
        2,
        monkeypatch,
        nodes=2,
        probe=_mounts((fs_type, {}), (fs_type, {})),
    )
    assert (codes, record["error"], record["phases"]) == (
        [2, 2],
        {
            "kind": "context_conflict",
            "message": (
                f"{scenario} needs a target every node shares, {fs_type} is node-local"
            ),
            "rank": 0,
            "capability": None,
        },
        [],
    )


@pytest.mark.parametrize(("fs_type", "promised"), [("overlay", False), ("ext4", True)])
def test_single_node_lock_records_mount_promise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fs_type: str, promised: bool
) -> None:
    """A one-node lock job succeeds and records the mount's flock promise."""
    codes, record = run_ranks(
        "coord.lock",
        tmp_path,
        {"ops_per_rank": 2, "lock_kind": "flock"},
        2,
        monkeypatch,
        nodes=1,
        probe=_mounts((fs_type, {}), (fs_type, {})),
    )
    checks = [(check["property"], check["promised"]) for check in record["semantics"]]
    assert (codes, record["status"], checks) == (
        [0, 0],
        "ok",
        [("flock_exclusion", promised)],
    )


def test_shared_mount_guard_and_summary_use_same_local_filesystems() -> None:
    """The shared-mount check and the summary use the same set of node-local types."""
    assert summary.LOCAL_FS is coord.LOCAL_FS


@pytest.mark.parametrize(
    ("placement", "nodes", "fs_types", "writers", "holder", "expected"),
    [
        pytest.param("same_node", 2, ["nfs"] * 4, 1, "none", False, id="nfs-same-node"),
        # The one reader, rank 1, is on node 1, apart from the writer.
        pytest.param(
            "same_node", 2, ["nfs"] * 2, 1, "none", True, id="nfs-same-node-apart"
        ),
        # Only writer 2 shares node 1 with a reader, rank 3.
        pytest.param(
            "same_node", 2, ["nfs"] * 4, 3, "none", False, id="nfs-third-writer"
        ),
        pytest.param(
            "cross_node", 2, ["nfs"] * 4, 1, "none", True, id="nfs-cross-node"
        ),
        pytest.param("same_node", 1, ["nfs4"] * 2, 1, "none", True, id="nfs-one-node"),
        pytest.param("same_node", 2, ["lustre"] * 4, 1, "none", True, id="lustre"),
        # Rank 0, which records, is on Lustre; the others' nfs still drops it.
        pytest.param(
            "same_node",
            2,
            ["lustre", "nfs", "nfs", "nfs"],
            1,
            "none",
            False,
            id="mixed",
        ),
        # The writer itself holds the file open as it renames.
        pytest.param(
            "cross_node", 2, ["nfs"] * 4, 1, "writer_node", False, id="nfs-writer"
        ),
        pytest.param(
            "cross_node",
            2,
            ["lustre"] * 4,
            1,
            "writer_node",
            True,
            id="lustre-writer",
        ),
        pytest.param(
            "same_node", 1, ["nfs4"] * 2, 1, "writer_node", True, id="nfs-one-writer"
        ),
        pytest.param(
            "cross_node", 2, ["nfs"] * 4, 1, "reader_node", True, id="nfs-reader"
        ),
    ],
)
def test_replace_drops_nfs_promise_for_writer_node_readers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    placement: str,
    nodes: int,
    fs_types: list[str],
    writers: int,
    holder: str,
    expected: bool,
) -> None:
    params = {
        "placement": placement,
        "replaces": 3,
        "writers": writers,
        "files": writers,
        "holder": holder,
    }
    world = len(fs_types)
    probe = _mounts(*[(fs, {}) for fs in fs_types])
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, world, monkeypatch, nodes, probe
    )
    promised = {c["property"]: c["promised"] for c in record["semantics"]}
    assert (codes, promised["atomic_replace"]) == ([0] * world, expected)


@pytest.mark.parametrize(
    ("violations", "checked", "calls", "misses", "message"),
    [
        pytest.param(
            4_750,
            7_004_750,
            {"stat": 47_500_000, "open": 7_000_000, "read": 7_000_000},
            {"stat ENOENT": 4_750, "open ENOENT": 0, "read ENOENT": 0},
            "atomic_replace violated: stat ENOENT 4,750 in 47,500,000 calls (100 per "
            "1M); open ENOENT 0 in 7,000,000 calls; read ENOENT 0 in 7,000,000 "
            "calls, first e1",
            id="stat-misses",
        ),
        pytest.param(
            9,
            2_002,
            {"stat": 1_500_000, "open": 2_000, "read": 2_000},
            {"stat ENOENT": 7, "open ENOENT": 0, "read ENOENT": 0},
            "atomic_replace violated: stat ENOENT 7 in 1,500,000 calls (4.67 per "
            "1M); open ENOENT 0 in 2,000 calls; read ENOENT 0 in 2,000 calls; 2 "
            "torn or older in 1,995 whole reads, first e1",
            id="misses-and-torn",
        ),
        pytest.param(
            1,
            2,
            {"stat": 1, "open": 1, "read": 1},
            {"open ENOENT": 1},
            "atomic_replace violated: open ENOENT 1 in 1 call (1,000,000 per 1M); "
            "read ENOENT 0 in 1 call; stat ENOENT 0 in 1 call, first e1",
            id="one-call",
        ),
    ],
)
def test_violation_words_count_misses_by_call(
    violations: int,
    checked: int,
    calls: dict[str, int],
    misses: dict[str, int],
    message: str,
) -> None:
    """A check that counts its calls words each syscall's misses over that
    syscall's own calls, never all violations over every judged read, so 4,750
    missing stats read against 47,500,000 stats. Its torn or older reads follow,
    over the whole reads. These are the words of a promised violation that
    `verdict.outcome` fails the run with."""
    check = SemanticsCheck(
        property="atomic_replace",
        promised=True,
        checked=checked,
        violations=violations,
        example="e1",
        calls=calls,
        misses=misses,
    )
    assert f"atomic_replace violated{violation_counts(check)}, first e1" == message


def _promise_table(header: str) -> tuple[str, dict[str, list[str]]]:
    """Return the section "What each mount class promises" of
    docs/posix-semantics.md and the cells of each row of its table under
    `header`, keyed by the row's property."""
    doc = (Path(__file__).parents[2] / "docs" / "posix-semantics.md").read_text()
    section = doc.split("## What each mount class promises")[1].split("\n## ")[0]
    lines = section.splitlines()
    assert header in lines, f"no table under {header!r}"
    table = {}
    for row in itertools.takewhile(
        lambda line: line.startswith("|"), lines[lines.index(header) + 2 :]
    ):
        prop, *cells = (c.strip() for c in row.split("|")[1:-1])
        table[prop.strip("`")] = cells
    return section, table


def test_promise_table_matches_doc() -> None:
    """Each cell of the promise table in docs/posix-semantics.md starts with "yes"
    exactly where `promised` holds with no mount options, and each property the
    `lustre` class promises is named in a Lustre source of the doc."""
    section, rows = _promise_table(
        "| property | `local` | `nfs` | `lustre` | `other` |"
    )
    classes = ["local", "nfs", "lustre", "other"]
    fs_types = {"local": "ext4", "nfs": "nfs4", "lustre": "lustre", "other": "gpfs"}
    table = {
        prop: [cell.startswith("yes") for cell in cells] for prop, cells in rows.items()
    }
    assert table == {
        prop: [promised(prop, fs_types[c], {}) for c in classes]
        for prop in get_args(Property)
    }
    sources = " ".join(
        line
        for line in section.splitlines()
        if line.startswith("- ") and "Lustre" in line
    )
    lustre = {p for p in get_args(Property) if promised(p, "lustre", {"flock": ""})}
    assert {p for p in lustre if f"`{p}`" in sources} == lustre


def test_each_promise_names_its_source() -> None:
    """The sources table of docs/posix-semantics.md names a source in exactly the
    cells where `promised` holds, for `local` and `nfs` with no mount options and
    for `lustre` with `flock`, and a bullet of the section cites each source that
    a cell names, where `; ` separates the sources of one cell."""
    section, table = _promise_table("| property | `local` | `nfs` | `lustre` |")
    mounts: dict[str, tuple[str, dict[str, str]]] = {
        "local": ("ext4", {}),
        "nfs": ("nfs4", {}),
        "lustre": ("lustre", {"flock": ""}),
    }
    named = {
        (cls, prop)
        for prop, cells in table.items()
        for cls, cell in zip(mounts, cells, strict=True)
        if cell
    }
    assert named == {
        (cls, prop)
        for cls, (fs_type, options) in mounts.items()
        for prop in get_args(Property)
        if promised(prop, fs_type, options)
    }
    bullets = " ".join(line for line in section.splitlines() if line.startswith("- "))
    cited = {
        source
        for cells in table.values()
        for cell in cells
        if cell
        for source in cell.split("; ")
    }
    assert {source for source in cited if source not in bullets} == set()


# The property literals of a scenario module that it reads as a promise and never
# records: swarm.state promises close_to_open under lock_replace only with
# excl_create, and agent.session judges a final shared file as wrong data only
# where every mount promises close_to_open.
_PROMISE_ONLY = {("swarm.state", "excl_create"), ("agent.session", "close_to_open")}
# The properties a scenario checks with another module's checker: swarm.eventlog
# judges no_estale with check_held_reads of swarm.publish.
_BORROWED = {("swarm.eventlog", "no_estale")}


def test_checked_by_names_each_scenario_of_its_own_module() -> None:
    """For each scenario that has a module of its own, the properties whose
    "checked by" cell in docs/posix-semantics.md names it are the property
    literals of its module, less those it reads only as a promise, and those it
    checks with another module's checker."""
    doc = (Path(__file__).parents[2] / "docs" / "posix-semantics.md").read_text()
    section = doc.split("## Properties")[1].split("\n## ")[0]
    # A cell can hold an escaped pipe, as `O_CREAT \| O_EXCL` does.
    rows = [
        re.split(r"(?<!\\)\|", row)
        for row in section.splitlines()
        if row.startswith("| `")
    ]
    cells = {row[1].strip(" `"): row[3] for row in rows}
    assert sorted(cells) == sorted(get_args(Property))
    modules: dict[str, list[str]] = {}
    for name in REGISTRY:
        source = inspect.getsourcefile(load_scenario(name))
        assert source is not None
        modules.setdefault(source, []).append(name)
    own = {names[0]: path for path, names in modules.items() if len(names) == 1}
    checked = {}
    for name, path in own.items():
        text = Path(path).read_text()
        literals = {p for p in get_args(Property) if f'"{p}"' in text}
        if literals:
            literals |= {p for s, p in _BORROWED if s == name}
            checked[name] = literals - {p for s, p in _PROMISE_ONLY if s == name}
    assert sorted(checked) == [
        "agent.session",
        "swarm.board",
        "swarm.checkout",
        "swarm.eventlog",
        "swarm.publish",
        "swarm.sqlite",
        "swarm.state",
    ]
    named = {
        name: {p for p, cell in cells.items() if f"`{name}`" in cell}
        for name in checked
    }
    assert named == checked


def _ranks(rank: int, world_size: int, local_world_size: int) -> RankContext:
    return RankContext(
        rank=rank,
        world_size=world_size,
        local_rank=rank % local_world_size,
        local_world_size=local_world_size,
        node_rank=rank // local_world_size,
        num_nodes=world_size // local_world_size,
        launcher="env",
        rdzv=("127.0.0.1", 29555),
        job_id=None,
    )


@pytest.mark.parametrize(
    ("rank", "pairing", "expected"),
    [
        pytest.param(_ranks(1, 8, 4), "cross_node", 5, id="cross"),
        pytest.param(_ranks(5, 8, 4), "cross_node", 1, id="cross-upper"),
        pytest.param(_ranks(2, 8, 4), "same_node", 3, id="same"),
        pytest.param(_ranks(3, 8, 4), "same_node", 2, id="same-upper"),
        pytest.param(_ranks(1, 6, 3), "cross_node", 4, id="cross-odd-local"),
    ],
)
def test_partner(rank: RankContext, pairing: Pairing, expected: int) -> None:
    assert partner(rank, pairing) == expected


@pytest.mark.parametrize(
    ("rank", "pairing", "expected"),
    [
        pytest.param(
            _ranks(0, 3, 3),
            "cross_node",
            "coord.pingpong needs an even world size, got 3; launch an even number "
            "of ranks, at least 2",
            id="odd",
        ),
        pytest.param(
            _ranks(0, 4, 4),
            "cross_node",
            "pairing=cross_node needs at least 2 nodes, the job has 1; "
            "set pairing=same_node",
            id="one-node",
        ),
        pytest.param(
            _ranks(0, 6, 3),
            "same_node",
            "pairing=same_node needs an even local world size, got 3; launch an "
            "even number of ranks per node",
            id="odd-local",
        ),
    ],
)
def test_check_world_pairs(rank: RankContext, pairing: Pairing, expected: str) -> None:
    with pytest.raises(ContextConflict) as err:
        coord.check_world(rank, PingPongParams(pairing=pairing))
    assert err.value.message == expected


@pytest.mark.parametrize("name", ["coord.pingpong", "coord.visibility"])
def test_one_rank_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    params = {"pairing": "same_node"}
    codes, record = run_ranks(name, tmp_path, params, 1, monkeypatch)
    assert (codes, record["error"]) == (
        [2],
        {
            "kind": "context_conflict",
            "message": f"{name} needs an even world size, got 1; launch an even "
            "number of ranks, at least 2",
            "rank": 0,
            "capability": None,
        },
    )


def _setup_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    rank: RankContext,
    fs_type: str,
    **params: str,
) -> tuple[RunContext, Any]:
    def fake(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(update={"fs_type": fs_type})

    monkeypatch.setattr(coord, "target_info", fake)
    cls = load_scenario(name)
    info = fake(str(tmp_path))
    mounts = ((info.fs_type, info.mount_options),) * rank.world_size
    promises = common_promises(mounts)
    ctx = RunContext(
        rank, LocalComm(), FakeClock(), lambda ns: None, tmp_path, "r", promises, mounts
    )
    ctx.workdir.mkdir()
    scenario = cls()
    scenario.setup(ctx, cls.Params.model_validate(params))
    return ctx, scenario


@pytest.mark.parametrize("name", sorted(n for n in REGISTRY if n.startswith("coord.")))
def test_multi_node_local_target_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    with pytest.raises(ContextConflict) as err:
        _setup_on(tmp_path, monkeypatch, name, _ranks(0, 2, 1), "xfs")
    assert (
        err.value.message
        == f"{name} needs a target every node shares, xfs is node-local"
    )
    assert err.value.kind.exit_code == 2
    assert list((tmp_path / "prism-r").iterdir()) == []


@pytest.mark.parametrize(
    ("rank", "fs_type"), [(_ranks(0, 2, 2), "xfs"), (_ranks(0, 4, 2), "nfs")]
)
def test_single_node_or_shared_target_sets_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rank: RankContext, fs_type: str
) -> None:
    ctx, _ = _setup_on(
        tmp_path, monkeypatch, "coord.pingpong", rank, fs_type, pairing="same_node"
    )
    names = sorted(p.name for p in (ctx.workdir / "pair0").iterdir())
    assert names == ["ack", "data", "flag", "ready"]


def test_claim_times_only_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Rank 1 wins t0000000 before rank 0's phase starts, so one of rank 0's four
    # renames fails with ENOENT.
    rank, params = _ranks(0, 2, 2), coord.ClaimParams(tasks_per_rank=2)
    ctx, scenario = _setup_on(
        tmp_path, monkeypatch, "coord.claim", rank, "xfs", tasks_per_rank="2"
    )
    queue, claimed = ctx.workdir / "todo" / "s0", ctx.workdir / "claimed" / "s0"
    (queue / "t0000000").rename(claimed / "t0000000.r1")
    [phase] = scenario.phases(params)
    rec = Recorder(FakeClock(), rank=0, name="claim", kind=phase.kind, t0_ns=0)
    scenario.run_phase(phase, ctx, params, rec)
    assert rec.finish(0).ops == 3
    assert sorted(p.name for p in claimed.iterdir()) == [
        "t0000000.r1",
        "t0000001.r0",
        "t0000002.r0",
        "t0000003.r0",
    ]


def test_claim_window_ends_at_the_last_win(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0 of 2 tries t0000002, t0000000, t0000001, t0000003, the order that
    `random.Random(0)` gives (Python 3.12.15), after rank 1 won every task but
    t0000000. On a clock that each reading moves 1 ns, `t0` reads 0, the first
    loss ends at 2 ns, the win at 4 ns, and the two renames after it end at 6 and
    8 ns, when the queue is already empty. The window ends at the win, and only the
    loss before it counts in `errno_counts`."""
    rank, params = _ranks(0, 2, 2), coord.ClaimParams(tasks_per_rank=2)
    ctx, scenario = _setup_on(
        tmp_path, monkeypatch, "coord.claim", rank, "xfs", tasks_per_rank="2"
    )
    queue, claimed = ctx.workdir / "todo" / "s0", ctx.workdir / "claimed" / "s0"
    for task in ("t0000001", "t0000002", "t0000003"):
        (queue / task).rename(claimed / f"{task}.r1")
    clock = TickingClock()
    [phase] = scenario.phases(params)
    rec = Recorder(clock, rank=0, name="claim", kind=phase.kind, t0_ns=clock.now_ns())
    scenario.run_phase(phase, ctx, params, rec)
    done = rec.finish(clock.now_ns())
    errors = [(end, name) for end, name in done.errors]
    assert (done.ops, done.t1_ns - done.t0_ns, done.errno_counts, errors) == (
        1,
        4,
        {"ENOENT": 1},
        [(2, "ENOENT")],
    )


def test_claim_stonewalled_window_ends_at_the_stonewall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0 of 2 tries t0000002, t0000000, t0000001, t0000003 (`random.Random(0)`,
    Python 3.12.15), after rank 1 won t0000000 and t0000001, under an 8 ns
    stonewall on a clock that each reading moves 1 ns. `op_range` reads its start
    at 1 ns, the win ends at 3 ns, the two losses at 6 and 9 ns, and the check
    before the fourth try reads 10 ns and stops the rank with t0000003 still
    queued. Its window runs to 11 ns, past the stonewall, so the rank does not
    count in `exhausted_ranks`, and both losses count in `errno_counts`."""
    clock = TickingClock()
    params = coord.ClaimParams(tasks_per_rank=2, duration_s=8e-9)
    ctx, scenario = _claim_rank(tmp_path, _ranks(0, 2, 2), params, clock)
    queue, claimed = ctx.workdir / "todo" / "s0", ctx.workdir / "claimed" / "s0"
    for task in ("t0000000", "t0000001"):
        (queue / task).rename(claimed / f"{task}.r1")
    [phase] = scenario.phases(params)
    rec = Recorder(clock, rank=0, name="claim", kind=phase.kind, t0_ns=clock.now_ns())
    scenario.run_phase(phase, ctx, params, rec)
    done = rec.finish(clock.now_ns())
    assert phase.stonewall_ns == 8
    assert (done.ops, done.t1_ns - done.t0_ns, done.errno_counts) == (
        1,
        11,
        {"ENOENT": 2},
    )
    assert sorted(os.listdir(queue)) == ["t0000003"]


def _claim_rank(
    tmp_path: Path, rank: RankContext, params: coord.ClaimParams, clock: Clock
) -> tuple[RunContext, coord.ClaimScenario]:
    """Set up `rank` of `coord.claim` with `params` in `tmp_path` as run r, over a
    `LocalComm` and `clock`."""
    ctx = RunContext(rank, LocalComm(), clock, lambda ns: None, tmp_path, "r")
    ctx.workdir.mkdir(exist_ok=True)
    scenario = coord.ClaimScenario()
    scenario.setup(ctx, params)
    return ctx, scenario


@pytest.mark.parametrize(
    ("duration_s", "expected"),
    [
        pytest.param(5e-9, (2, 8, []), id="stonewall"),
        pytest.param(None, (100, 200, []), id="drained"),
    ],
)
def test_claim_tries_one_pass_and_lists_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    duration_s: float | None,
    expected: tuple[int, int, list[int]],
) -> None:
    """One rank claims 100 tasks on a clock that each reading moves 1 ns and each
    listing 1 s, so the read of `t0` adds 1 ns and each op's span 2 ns. Under the
    5 ns stonewall, `op_range` reads its start at 1 ns, and the check before the
    third try reads 7 ns and stops the rank, whose window ends at 8 ns. Without a
    stonewall the rank wins all 100 tasks of its pass, and its window ends at the
    last win, 200 ns. Neither lists the queue."""
    clock = TickingClock()
    params = coord.ClaimParams(tasks_per_rank=100, duration_s=duration_s)
    ctx, scenario = _claim_rank(tmp_path, _ranks(0, 1, 1), params, clock)
    listing = faults.listed_names
    listed: list[int] = []

    def slow_listing(path: Path) -> tuple[list[str], Fault | None]:
        clock.advance(10**9)
        names = listing(path)
        listed.append(len(names[0]))
        return names

    monkeypatch.setattr(coord, "listed_names", slow_listing)
    [phase] = scenario.phases(params)
    rec = Recorder(clock, rank=0, name="claim", kind=phase.kind, t0_ns=clock.now_ns())
    scenario.run_phase(phase, ctx, params, rec)
    done = rec.finish(clock.now_ns())
    assert (done.ops, done.t1_ns - done.t0_ns, listed) == expected


def _log_renames(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Patch `os.rename` to log each source as `<shard>/<task>` before it renames,
    and return the log."""
    tried: list[str] = []
    rename = os.rename

    def logged_rename(src: str, dst: str) -> None:
        tried.append("/".join(PurePath(src).parts[-2:]))
        rename(src, dst)

    monkeypatch.setattr(os, "rename", logged_rename)
    return tried


def test_claim_first_pass_is_a_shuffled_full_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1 of 2 tries the 6 tasks of a queue over 2 shards in the order that
    `random.Random(1)` gives when it shuffles them sorted by shard and name, as a
    listing of the full queue returns them (computed from `random.Random`, Python
    3.12.15)."""
    params = coord.ClaimParams(tasks_per_rank=3, shards=2)
    _claim_rank(tmp_path, _ranks(0, 2, 2), params, FakeClock())
    ctx, scenario = _claim_rank(tmp_path, _ranks(1, 2, 2), params, FakeClock())
    tried = _log_renames(monkeypatch)
    [phase] = scenario.phases(params)
    rec = Recorder(FakeClock(), rank=1, name="claim", kind=phase.kind, t0_ns=0)
    scenario.run_phase(phase, ctx, params, rec)
    assert tried == [
        "s0/t0000004",
        "s1/t0000001",
        "s1/t0000005",
        "s0/t0000000",
        "s1/t0000003",
        "s0/t0000002",
    ]


def test_claim_rename_that_moves_nothing_ends_the_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rename that reports success and moves nothing wins each of the 3 tasks
    once, in the order `random.Random(0)` shuffles them (Python 3.12.15). The pass
    then ends, though on a clock that each reading moves 1 ns the 1 us stonewall
    is hundreds of tries away."""
    clock = TickingClock()
    params = coord.ClaimParams(tasks_per_rank=3, duration_s=1e-06)
    ctx, scenario = _claim_rank(tmp_path, _ranks(0, 1, 1), params, clock)
    tried: list[str] = []
    monkeypatch.setattr(os, "rename", lambda src, dst: tried.append(PurePath(src).name))
    [phase] = scenario.phases(params)
    rec = Recorder(clock, rank=0, name="claim", kind=phase.kind, t0_ns=clock.now_ns())
    scenario.run_phase(phase, ctx, params, rec)
    done = rec.finish(clock.now_ns())
    assert (done.ops, done.errno_counts, tried) == (
        3,
        {},
        ["t0000000", "t0000002", "t0000001"],
    )


@pytest.mark.parametrize("kind", ["fcntl", "flock", "excl_file"])
def test_lock_bytes_are_what_pread_and_pwrite_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    # The counter file starts empty, so the first increment's pread of the owner
    # slot returns 0 bytes, and every other pread and each of the three pwrites of
    # an increment return 8: 32 bytes, then 40 and 40.
    params = {"lock_kind": kind, "ops_per_rank": 3}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    [phase] = record["phases"]
    assert (codes, phase["ops"], phase["bytes"]) == ([0], 3, 112)


@pytest.mark.parametrize(
    ("kind", "prop", "holds", "writers"),
    [
        ("fcntl", "fcntl_exclusion", [[1, 1], [1, 1], [1, 1]], [1, 1]),
        ("flock", "flock_exclusion", [[1, 1], [1, 1], [1, 1]], [1, 1]),
        ("excl_file", "excl_create", [[1, 0], [0, 1], [1, 0]], [0, 0]),
    ],
)
def test_lock_holds_counter_fds_only_for_fd_locks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    prop: str,
    holds: list[list[int]],
    writers: list[int],
) -> None:
    """Each op's hold counts the fds of the process that name each counter. fcntl and
    flock lock through the fd of each counter that the rank holds from setup to
    teardown. Under excl_file the only one is the fd that the op opened, so no counter
    fd stays open from setup or from an earlier op. Rank 0's verify reread of each
    counter counts the fds open on that counter for writing: fcntl and flock still hold
    theirs, and under excl_file none is open."""
    observed: list[list[int]] = []

    def probe(ns: int) -> None:
        counts = [0, 0]
        for fd in os.listdir("/proc/self/fd"):
            try:
                path = os.readlink(f"/proc/self/fd/{fd}")
            except OSError:
                continue
            for i in range(2):
                if path.endswith(f"/counter-{i}"):
                    counts[i] += 1
        observed.append(counts)

    rereads: list[int] = []

    def count_writers(path: str) -> int:
        count = 0
        for fd in os.listdir("/proc/self/fd"):
            try:
                if os.readlink(f"/proc/self/fd/{fd}") != path:
                    continue
                fdinfo = Path(f"/proc/self/fdinfo/{fd}").read_text(encoding="ascii")
            except OSError:
                continue
            flags = next(
                int(line.removeprefix("flags:"), 8)
                for line in fdinfo.splitlines()
                if line.startswith("flags:")
            )
            if flags & os.O_ACCMODE:
                count += 1
        return count

    read_counter_file = coord._read_counter_file

    def read_counter(
        path: str, lock: coord.FdLock | None
    ) -> tuple[bytes | Fault, Fault | None]:
        rereads.append(count_writers(os.path.realpath(path)))
        return read_counter_file(path, lock)

    monkeypatch.setattr(coord, "_read_counter_file", read_counter)

    params = {
        "lock_kind": kind,
        "lock_files": 2,
        "ops_per_rank": 3,
        "duration_s": None,
        "hold_ms": 1,
    }
    codes, record = run_ranks(
        "coord.lock", tmp_path, params, 1, monkeypatch, sleep=probe
    )
    [check] = record["semantics"]
    assert (
        codes,
        observed,
        rereads,
        check["property"],
        check["checked"],
        check["violations"],
    ) == ([0], holds, writers, prop, 3, 0)


def test_tree_read_bytes_include_the_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every read on a local target sees one whole version: the 10-byte pointer
    # t0.v<n:06d> and two 64-byte files.
    params = {"unit": "tree", "tree_files": 2, "file_size": 64, "replaces": 3}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    [phase] = record["phases"]
    assert (codes, phase["bytes"]) == ([0, 0], phase["ops"] * (10 + 2 * 64))


def test_replace_tree_read_keeps_a_failed_close_through_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader's first tree read reads the first file of the version that the
    pointer names whole, and the close after it raises EIO, and the open of the
    next file runs out of descriptors. The run fails with the raise, followed by
    the close's EIO as a storage error of the phase, and the reader's raw doc
    counts it. The writer may have repointed the tree before that read, so the
    version is the one of the first file planted, any of the 4 the writer
    makes."""
    real = faults.read_into_and_close
    planted: list[str] = []
    lock = threading.Lock()

    def read(path: str, view: memoryview) -> tuple[Any, Fault | None]:
        with lock:
            n = len(planted) if "/t0.v" in path and len(planted) < 2 else None
            if n is not None:
                planted.append(path)
        if n == 1:
            later_error("EMFILE", path)
        got, shut = real(path, view)
        return (got, Fault("close", "EIO", path)) if n == 0 else (got, shut)

    monkeypatch.setattr(coord, "read_into_and_close", read)
    params = {"unit": "tree", "tree_files": 2, "file_size": 64, "replaces": 3}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    version = planted[0].removeprefix(f"{w}/t0.").split("/")[0] if planted else ""
    v = f"{w}/t0.{version}"
    witness = f"reader r1 t0 read 1: close of {v}/f00000 raised EIO"
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r1-replace.json"
    made = [f"v{n:06d}" for n in range(4)]
    got = (codes, version in made, planted, record["error"])
    assert (*got, json.loads(raw.read_text())) == (
        [4, 4],
        True,
        [f"{v}/f00000", f"{v}/f00001"],
        {
            "kind": "scenario_error",
            "message": (
                f"open of {v}/f00001 {EMFILE_WORDS}; rank 1 also failed, "
                f"io_error: replace faults: close EIO 1, first {witness}; 0 of 0 "
                "reads checked"
            ),
            "rank": 1,
            "capability": None,
        },
        {
            "role": "reader",
            "reads": 0,
            "estale": 0,
            "faults": {"close EIO": 1},
            "fault_first": {"close EIO": witness},
        },
    )


@pytest.mark.integration
def test_short_append_is_an_io_error(tmp_path: Path) -> None:
    """RLIMIT_FSIZE in a child cuts the second 1 MiB append to 512 KiB, which the
    kernel returns as a short write (setrlimit(2)). The child is a `prism run` rank
    process, so the test carries the `integration` marker."""
    limit = 3 * 2**19

    def cap() -> None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))

    argv = [sys.executable, "-m", "prism_bench", "run", "coord.append"]
    argv += ["--target", str(tmp_path), "--out", str(tmp_path / "out"), "--json"]
    argv += ["--set", "record_size=1MiB", "--set", "records_per_rank=2"]
    child = subprocess.run(argv, check=False, capture_output=True, preexec_fn=cap)
    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    assert (child.returncode, record["error"]) == (
        4,
        {
            "kind": "io_error",
            "message": (
                f"append of 1048576 bytes to {tmp_path}/prism-{record['run_id']}/log "
                "wrote 524288"
            ),
            "rank": 0,
            "capability": None,
        },
    )


_CLEAR = (8, True)
_MARK = (8, False)
_COUNT = (0, False)


@pytest.mark.parametrize(
    ("call", "moved", "fails", "expected"),
    [
        # Each case cuts the second matching pwrite of three ops on one rank to
        # `moved` bytes, then fails the next `fails` pwrites with EIO: the rest of
        # the transfer, then the clear that follows a failed step. When both
        # clears fail, the op reads back what it left, its mark with the first
        # byte zeroed or the first byte of its mark, and the next op's find of it
        # is unjudged. The phase's ops checked are those whose count landed.
        pytest.param(_CLEAR, 1, 0, (0, None, 3, 0, 3), id="clear-short"),
        pytest.param(
            _CLEAR, 0, 0, (4, "pwrite SHORT_WRITE", 3, 0, 3), id="clear-no-progress"
        ),
        pytest.param(
            _CLEAR, 1, 2, (4, "pwrite EIO", 2, 1, 3), id="clear-short-then-eio"
        ),
        pytest.param(_MARK, 1, 2, (4, "pwrite EIO", 1, 1, 2), id="mark-short-then-eio"),
        # A count that landed in part leaves counter-0 unjudged, as one unread.
        pytest.param(
            _COUNT, 1, 1, (4, "pwrite EIO", 0, 0, 2), id="count-short-then-eio"
        ),
    ],
)
def test_lock_short_write_finds_no_second_holder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    call: tuple[int, bool],
    moved: int,
    fails: int,
    expected: tuple[int, str | None, int, int, int],
) -> None:
    real = os.pwrite
    seen: list[str] = []
    eio = [0]

    def pwrite(fd: int, data: bytes, offset: int) -> int:
        if eio[0]:
            eio[0] -= 1
            raise OSError(errno.EIO, "injected EIO")
        if (offset, bytes(data) == bytes(8)) == call and len(data) == 8:
            seen.append(os.readlink(f"/proc/self/fd/{fd}"))
            if len(seen) == 2:
                eio[0] = fails
                return real(fd, bytes(data)[:moved], offset) if moved else 0
        return real(fd, data, offset)

    monkeypatch.setattr(os, "pwrite", pwrite)
    params = {"ops_per_rank": 3, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    [check] = record["semantics"]
    code, fault, checked, unjudged, ops = expected
    error = None
    if fault is not None:
        words = "moved no bytes" if "SHORT" in fault else "raised EIO"
        message = f"lock faults: {fault} 1, first rank 0 counter-0 op 1: "
        message += f"{fault.split()[0]} of {seen[1]} {words}; {ops} of 3 ops checked"
        error = {
            "kind": "io_error",
            "message": message,
            "rank": 0,
            "capability": None,
        }
    residue = check["faults"].get("pread RESIDUE", 0)
    assert (codes, record["error"], check["checked"], check["violations"]) == (
        [code],
        error,
        checked,
        0,
    )
    assert residue == unjudged


_CUT = 1
"""The zero bytes that the cut clear of `test_a_value_left_behind_leaves_its_finds_
unjudged` leaves at the start of the mark."""


@pytest.mark.parametrize("read_back", [True, False], ids=["read-back", "unread"])
def test_a_value_left_behind_leaves_its_finds_unjudged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_back: bool
) -> None:
    # Op 1 fails and keeps its mark with the first byte zeroed by a cut clear, read
    # back, or with the read back failed, every value that holds the bytes of one
    # of its pins: a zero first byte, or a zero second byte, which the failed rest
    # of the clear may have landed. Ops 2 and 3 each find that value, which no
    # rank can tell from a holder still there, so both are unjudged. Op 4 finds
    # rank 200's mark, whose first two bytes are not 0, which nothing left, so it
    # is an overlap.
    real = coord._increment
    calls = itertools.count(1)
    paths: list[str] = []
    cut = bytes(_CUT) + coord.owner_mark(0, 1).to_bytes(8, "little")[_CUT:]

    def planted(
        fd: int, path: str, fsync: bool, owner: int, hold: Callable[[], None] | None
    ) -> coord._Step:
        n = next(calls)
        if n == 2:
            paths.append(path)
            seen = int.from_bytes(cut, "little") if read_back else None
            # The cut clear reported _CUT bytes, and the rest of it and the clear
            # after it failed, so each may have landed bytes it did not report.
            pins = [(0, [0] * _CUT), (_CUT, [0]), (0, [0])]
            kept = coord._Kept(seen, 0, owner, pins)
            return coord._Step(0, None, Fault("pwrite", "EIO", path), left=kept)
        if n in (3, 4):
            os.pwrite(fd, cut, 8)
        if n == 5:
            os.pwrite(fd, coord.owner_mark(200, 0).to_bytes(8, "little"), 8)
        return real(fd, path, fsync, owner, hold)

    monkeypatch.setattr(coord, "_increment", planted)
    params = {"ops_per_rank": 5, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    [check] = record["semantics"]
    assert (codes, record["error"], check["faults"]) == (
        [4],
        _verify_mismatch(
            f"fcntl_exclusion violated 1 of 2, first rank 0 took {paths[0]} while "
            "rank 200 held it; rank 0 also failed, io_error: lock faults: pwrite "
            f"EIO 1, first rank 0 counter-0 op 1: pwrite of {paths[0]} raised EIO; "
            "4 of 5 ops checked"
        ),
        {"pread RESIDUE": 2, "pwrite EIO": 1},
    )


def _plant_interleaving(
    monkeypatch: pytest.MonkeyPatch, mode: str, gates: Path
) -> None:
    gates.mkdir()
    plant = Plant(mode, gates)
    monkeypatch.setitem(coord._FD_LOCKS, "fcntl", plant.lock(coord._FD_LOCKS["fcntl"]))
    monkeypatch.setattr(os, "pwrite", plant.pwrite(os.pwrite))
    monkeypatch.setattr(os, "pread", plant.pread(os.pread))


@pytest.mark.parametrize(
    ("case", "checked", "violations"),
    [
        # Op 1 finds rank 6's mark, an overlap although op 1 then fails. Its mark
        # and the clear after it meet EIO, so it reads back rank 6's mark, the
        # value it found, and keeps nothing.
        pytest.param("found", 2, 2, id="found"),
        # The same, and the read back fails too, so op 1 keeps every value its
        # writes over rank 6's mark can leave, but that mark itself.
        pytest.param("found-unread", 2, 2, id="found-unread"),
        # Op 1's clear and the clear after it meet EIO, and another writer puts
        # rank 6's mark in the slot first, which op 1's writes cannot leave.
        pytest.param("other-writer", 3, 1, id="other-writer"),
    ],
)
def test_lock_failed_step_keeps_only_values_its_writes_made(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    checked: int,
    violations: int,
) -> None:
    # Rank 6's mark stands in for a holder still there when op 2 starts, and when
    # op 1 starts unless the case is other-writer. Op 2 finds it, an overlap.
    real_increment, real_pwrite, real_pread = coord._increment, os.pwrite, os.pread
    calls = itertools.count(1)
    eio = [0]
    unread = [0]
    clears = [0]

    def planted(
        fd: int, path: str, fsync: bool, owner: int, hold: Callable[[], None] | None
    ) -> coord._Step:
        n = next(calls)
        if n == 3 or (n == 2 and case != "other-writer"):
            return _held_by_rank_6(real_increment, fd, path, fsync, owner, hold)
        return real_increment(fd, path, fsync, owner, hold)

    def pwrite(fd: int, data: bytes, offset: int) -> int:
        mark = bytes(data) == coord.owner_mark(0, 1).to_bytes(8, "little")
        if (bytes(data), offset) == (bytes(8), 8):
            clears[0] += 1
        if eio[0]:
            eio[0] -= 1
            if case == "other-writer":
                real_pwrite(fd, coord.owner_mark(6, 0).to_bytes(8, "little"), 8)
            unread[0] = case == "found-unread"
            raise OSError(errno.EIO, "injected EIO")
        if (case != "other-writer" and mark) or (
            case == "other-writer" and clears[0] == 2
        ):
            eio[0] = 1
            raise OSError(errno.EIO, "injected EIO")
        return real_pwrite(fd, data, offset)

    def pread(fd: int, size: int, offset: int) -> bytes:
        if unread[0] and offset == 8:
            unread[0] = 0
            raise OSError(errno.EIO, "injected EIO")
        return real_pread(fd, size, offset)

    monkeypatch.setattr(coord, "_increment", planted)
    monkeypatch.setattr(os, "pwrite", pwrite)
    monkeypatch.setattr(os, "pread", pread)
    params = {"ops_per_rank": 3, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    [check] = record["semantics"]
    counter = f"{tmp_path}/prism-{record['run_id']}/counter-0"
    assert (codes, check["checked"], check["violations"], check["example"]) == (
        [4],
        checked,
        violations,
        f"rank 0 took {counter} while rank 6 held it",
    )


@pytest.mark.parametrize(
    ("fails", "over", "checked", "violations", "example"),
    [
        # Op 1's mark lands whole, as its pwrite returns, and its counter read
        # fails, so its last write may be the clear after it, which starts the
        # slot with a zero byte, or its mark, whose first byte is not rank 0's
        # mark of op 0.
        pytest.param("read", 0, 2, 1, "rank 0 held it", id="mark-landed"),
        # Op 1's mark moves no byte that its pwrite returned, so it may have left
        # its first byte, which rank 0's mark of op 0 shares, over bytes another
        # holder wrote, so op 2's find is unjudged.
        pytest.param("mark", 0, 1, 0, None, id="mark-unknown"),
        # Op 1 finds rank 6's mark of op 0, an overlap, and its mark lands whole
        # over it. Its first 4 bytes over rank 6's mark would read as rank 0's
        # mark of op 0, but the mark moved all 8 bytes.
        pytest.param("read", 6, 2, 2, "rank 6 held it", id="mark-landed-over-a-mark"),
    ],
)
def test_lock_cut_mark_never_reads_as_another_mark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fails: str,
    over: int,
    checked: int,
    violations: int,
    example: str | None,
) -> None:
    # Op 1's clear after the failed call, and its read back of the slot, meet EIO
    # too, so it keeps the starts of every value it can leave as the last writer.
    # Op 2 finds rank 0's mark of op 0.
    real_increment, real_pwrite, real_pread = coord._increment, os.pwrite, os.pread
    calls = itertools.count(1)
    step = [0]
    mark = coord.owner_mark(0, 1).to_bytes(8, "little")

    def planted(
        fd: int, path: str, fsync: bool, owner: int, hold: Callable[[], None] | None
    ) -> coord._Step:
        n = next(calls)
        if n == 2 and over:
            os.pwrite(fd, coord.owner_mark(over, 0).to_bytes(8, "little"), 8)
        if n == 3:
            os.pwrite(fd, coord.owner_mark(0, 0).to_bytes(8, "little"), 8)
        return real_increment(fd, path, fsync, owner, hold)

    def pwrite(fd: int, data: bytes, offset: int) -> int:
        if step[0] == 2:  # the clear after the failed call
            step[0] = 3
            raise OSError(errno.EIO, "injected EIO")
        if fails == "mark" and bytes(data) == mark:
            step[0] = 2
            raise OSError(errno.EIO, "injected EIO")
        moved = real_pwrite(fd, data, offset)
        if bytes(data) == mark:
            step[0] = 1
        return moved

    def pread(fd: int, size: int, offset: int) -> bytes:
        if step[0] in (1, 3):  # the counter read, then the read back
            step[0] += 1
            raise OSError(errno.EIO, "injected EIO")
        return real_pread(fd, size, offset)

    monkeypatch.setattr(coord, "_increment", planted)
    monkeypatch.setattr(os, "pwrite", pwrite)
    monkeypatch.setattr(os, "pread", pread)
    params = {"ops_per_rank": 3, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    [check] = record["semantics"]
    counter = f"{tmp_path}/prism-{record['run_id']}/counter-0"
    assert (codes, step, check["checked"], check["violations"], check["example"]) == (
        [4],
        [4],
        checked,
        violations,
        example and f"rank 0 took {counter} while {example}",
    )


def test_lock_kept_value_explains_no_earlier_find_of_its_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Op 1 finds op 2's mark with its first byte zeroed, which nothing has left
    # yet. Op 2's clear moves 1 byte and meets EIO, as does the clear after it,
    # and op 2 reads back that very value, which op 3 then finds. Op 3's find is
    # unjudged, but op 1 read the slot before op 2 wrote anything, so op 2 does
    # not explain op 1's find, an overlap.
    real_increment, real_pwrite = coord._increment, os.pwrite
    cut = bytes(1) + coord.owner_mark(0, 2).to_bytes(8, "little")[1:]
    calls = itertools.count(1)
    clears = [0]
    eio = [0]

    def planted(
        fd: int, path: str, fsync: bool, owner: int, hold: Callable[[], None] | None
    ) -> coord._Step:
        if next(calls) == 2:
            os.pwrite(fd, cut, 8)
        return real_increment(fd, path, fsync, owner, hold)

    def pwrite(fd: int, data: bytes, offset: int) -> int:
        if eio[0]:
            eio[0] -= 1
            raise OSError(errno.EIO, "injected EIO")
        if (bytes(data), offset) == (bytes(8), 8):
            clears[0] += 1
            if clears[0] == 3:  # op 2's clear
                eio[0] = 2
                return real_pwrite(fd, bytes(data)[:1], offset)
        return real_pwrite(fd, data, offset)

    monkeypatch.setattr(coord, "_increment", planted)
    monkeypatch.setattr(os, "pwrite", pwrite)
    params = {"ops_per_rank": 4, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    [check] = record["semantics"]
    got = (check["checked"], check["violations"], check["example"], check["faults"])
    counter = f"{tmp_path}/prism-{record['run_id']}/counter-0"
    assert (codes, got) == (
        [4],
        (
            3,
            1,
            f"rank 0 took {counter} while the slot held 0x8000000200000000",
            {"pread RESIDUE": 1, "pwrite EIO": 1},
        ),
    )


def test_lock_cut_mark_over_a_mark_keeps_its_finds_unjudged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two ranks take turns, 1 1 0 1 0 0, three increments each, under swap of
    support.lock_plant. Rank 0's op 0 leaves its first 4 bytes over rank 1's mark,
    which read as rank 0's mark of op 1, and rank 1's op 2 finds them and keeps
    its own mark. Rank 0's op 1 then finds that mark. Rank 1's op 2 found rank 0's
    op 1 mark, but rank 0's op 0 may have left it, so that does not place rank 1's
    op 2 after rank 0's op 1, and all three finds are unjudged with no violation.
    tests/integration/test_coord_multirank.py runs the same turns on process
    ranks with real fcntl locks."""
    _plant_interleaving(monkeypatch, "swap", tmp_path / "gates")
    params = {"ops_per_rank": 3, "duration_s": None}
    root = tmp_path / "target"
    root.mkdir()
    codes, record = run_ranks("coord.lock", root, params, 2, monkeypatch)
    [check] = record["semantics"]
    counter = f"{root}/prism-{record['run_id']}/counter-0"
    message = "lock faults: pwrite EIO 1, first rank 0 counter-0 op 0: pwrite of "
    message += f"{counter} raised EIO; 2 of 3 ops checked; rank 1 also failed, "
    message += "io_error: lock faults: pwrite EIO 2, first rank 1 counter-0 op 1: "
    message += f"pwrite of {counter} raised EIO; 3 of 3 ops checked"
    got = (check["checked"], check["violations"], check["faults"])
    assert (codes, record["error"], got) == (
        [4, 4],
        {"kind": "io_error", "message": message, "rank": 0, "capability": None},
        (3, 0, {"pread RESIDUE": 3, "pwrite EIO": 3}),
    )


def test_a_find_after_the_finder_explains_none_of_its_finds() -> None:
    """Rank 1's op 0 finds rank 0's mark of op 0. Rank 0's op 1 finds rank 1's mark
    of op 0, which no kept step holds, so it read the slot after rank 1's op 0
    did, and so did rank 0's op 2, which runs after it. Both may have left rank
    0's mark of op 0, as a mark cut over another mark, but neither explains rank
    1's find, an overlap, nor does any step explain rank 0's op 1's find. Rank 0's
    op 2 finds the value rank 0's op 0 and rank 1's op 0 kept, and rank 1's op 1
    finds rank 0's mark of op 0, which rank 0's op 1 or op 2 may have left before
    it read the slot: both unjudged."""
    mark = coord.owner_mark
    cut = 1 << 63  # a mark of op 0 with its first 4 bytes zeroed
    # The pins of a mark written whole and a clear cut after 4 bytes, of a mark
    # and a clear that reported no byte, and of a mark cut after 4 bytes.
    cleared_4 = [(0, [0, 0, 0, 0]), (4, [0]), (0, [0])]
    kept = {
        0: [
            coord._Kept(cut, 0, mark(0, 0), cleared_4),
            coord._Kept(None, mark(1, 0), mark(0, 1), [(0, [1]), (0, [0])]),
            coord._Kept(cut, mark(0, 0), mark(1, 0), cleared_4),
            coord._Kept(mark(0, 0), cut, mark(0, 2), [(0, [1, 0, 0, 0]), (4, [2])]),
        ]
    }
    finds = [
        (0, mark(0, 0), mark(1, 0), True),
        (0, mark(1, 0), mark(0, 1), True),
        (0, cut, mark(0, 2), True),
        (0, mark(0, 0), mark(1, 1), True),
    ]
    assert coord._unjudged_finds(finds, kept) == [False, False, True, True]
    # Rank 0's op 1 may have read rank 1's mark of op 0 as bytes of two values:
    # in two calls, or after a call of another op that wrote less than the whole
    # slot left bytes that the value has at the same offset: the first 4 bytes of
    # rank 1's mark of op 1, which name rank 1, the last 4 of rank 0's mark of op
    # 0, which name op 0, or a 0 byte that a failed clear may have landed at byte
    # 1. So its find orders nothing, and rank 1's find of what rank 0's ops 1 and
    # 2 may have left is unjudged too.
    split = [finds[0], finds[1][:3] + (False,), *finds[2:]]
    assert coord._unjudged_finds(split, kept) == [True, False, True, True]
    first = (0, list(mark(1, 1).to_bytes(8, "little")[:4]))
    last = (4, list(mark(0, 0).to_bytes(8, "little")[4:]))
    for cuts in ([(0, mark(1, 1), [first])], [(0, mark(0, 0), [last])]):
        assert coord._unjudged_finds(finds, kept, cuts) == [True, False, True, True]
    zeroed = [(0, mark(0, 2), [(0, [0]), (1, [0])])]
    assert coord._unjudged_finds(finds, kept, zeroed) == [True, False, True, True]
    # Calls whose bytes differ from rank 1's mark of op 0 at their offset make no
    # such value, and neither do calls of rank 1's op 0 itself, nor a clear call
    # at byte 0.
    other = [
        (0, mark(0, 3), [(0, [1, 0, 0, 0]), (4, [3, 0, 0, 128]), (4, [3])]),
        (0, mark(1, 0), [first, last]),
        (0, mark(0, 2), [(0, [0])]),
    ]
    assert coord._unjudged_finds(finds, kept, other) == [False, False, True, True]
    # Rank 0's op 2 found a value that no step may have left, as a write still
    # under way can leave, so it places no op after rank 1's op 0, whose find
    # of the value rank 0's op 3 kept stays unjudged.
    late = (3 << 32) | 1 << 63  # rank 0's mark of op 3 with its first 4 bytes zeroed
    alone = {0: [coord._Kept(late, 0, mark(0, 3), cleared_4)]}
    odd = [(0, late, mark(1, 0), True), (0, 5, mark(0, 2), True)]
    assert coord._unjudged_finds(odd, alone) == [True, False]


def test_a_find_places_its_op_only_when_every_maker_came_later() -> None:
    """Rank 1's op 0 found a value that rank 0's op 2, which runs after rank 0's
    op 1, may have left, so it read the slot after rank 0's op 1 did, and so did
    rank 1's later ops. When rank 2's op 0, which may have come before, may have
    left the value too, the find places no op."""
    assert coord._after((0, 1), [((1, 0), [(0, 2)])]) == {0: 1, 1: 0}
    assert coord._after((0, 1), [((1, 0), [(0, 2), (2, 0)])]) == {0: 1}


def test_an_order_across_three_ranks_takes_a_second_pass() -> None:
    """Rank 0's op 1 finds a value that rank 1's op 1 kept. Rank 2's op 0 found
    rank 0's mark of op 1, so it read the slot after rank 0's op 1 did, and rank
    1's op 0 found rank 2's mark of op 0, so it and rank 1's op 1 came later
    still. Rank 1's op 1 kept its value after rank 0's op 1 read the slot, so
    that find is an overlap. Rank 1's find comes before rank 2's in the list, so
    only a second pass of `_after` places it."""
    mark = coord.owner_mark
    left = 1 << 63 | 1 << 32  # rank 1's mark of op 1 with its first byte zeroed
    kept = {0: [coord._Kept(left, 0, mark(1, 1), [(0, [0]), (1, [0])])]}
    finds = [
        (0, left, mark(0, 1), True),
        (0, mark(2, 0), mark(1, 0), True),
        (0, mark(0, 1), mark(2, 0), True),
    ]
    assert coord._unjudged_finds(finds, kept) == [False, False, False]


def test_lock_failed_clears_leave_equal_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two ranks take turns, 0 1 0 1 0 1, three increments each, and each rank's
    second clear moves 1 byte and then meets EIO, as does the clear after it. Both
    leave 0x8000000100000000, their marks of op 1 with the first byte, which holds
    the rank, zeroed. Rank 1 finds rank 0's value and leaves the same one, and rank
    0's third increment finds it again. Both finds are unjudged and no violation
    counts. tests/integration/test_coord_multirank.py runs the same turns
    on process ranks with real fcntl locks."""
    _plant_interleaving(monkeypatch, "collide", tmp_path / "gates")
    params = {"ops_per_rank": 3, "duration_s": None}
    root = tmp_path / "target"
    root.mkdir()
    codes, record = run_ranks("coord.lock", root, params, 2, monkeypatch)
    [check] = record["semantics"]
    counter = f"{root}/prism-{record['run_id']}/counter-0"
    assert (codes, record["error"], check) == (
        [4, 4],
        {
            "kind": "io_error",
            "message": "lock faults: pwrite EIO 1, first rank 0 counter-0 op 1: pwrite "
            f"of {counter} raised EIO; 3 of 3 ops checked; rank 1 also failed, "
            "io_error: lock faults: pwrite EIO 1, first rank 1 counter-0 op 1: pwrite "
            f"of {counter} raised EIO; 3 of 3 ops checked",
            "rank": 0,
            "capability": None,
        },
        {
            "property": "fcntl_exclusion",
            "promised": True,
            "checked": 4,
            "violations": 0,
            "example": None,
            "timed_out": 0,
            "faults": {"pread RESIDUE": 2, "pwrite EIO": 2},
            "calls": {},
            "misses": {},
        },
    )


@pytest.mark.parametrize(
    ("mode", "error", "checked", "violations", "faults"),
    [
        # Rank 1 reads rank 0's mark while rank 0 is in its clear, so the two hold
        # the lock at once, and a clear that works keeps the overlap.
        pytest.param(
            "overlap",
            "fcntl_exclusion violated 1 of 2, first rank 1 took {counter} while rank "
            "0 held it",
            2,
            1,
            {},
            id="overlap",
        ),
        # Rank 1 cleared the slot before rank 0's clear and the clear after it
        # moved no bytes. Rank 0 reads the slot back as 0, so it keeps nothing and
        # the overlap stays a violation. A value worked out from the bytes the
        # pwrites returned kept rank 0's mark and excused the overlap.
        pytest.param(
            "hide",
            "fcntl_exclusion violated 1 of 2, first rank 1 took {counter} while rank "
            "0 held it; rank 0 also failed, io_error: lock faults: pwrite "
            "SHORT_WRITE 1, first rank 0 counter-0 op 0: pwrite of {counter} moved "
            "no bytes; 1 of 1 ops checked",
            2,
            1,
            {"pwrite SHORT_WRITE": 1},
            id="hide",
        ),
        # Rank 1 reads rank 0's mark and then its own mark meets EIO. The op failed,
        # but it read the slot while rank 0 held the lock, so the find counts.
        pytest.param(
            "seen_fail",
            "fcntl_exclusion violated 1 of 1, first rank 1 took {counter} while rank "
            "0 held it; rank 1 also failed, io_error: lock faults: pwrite EIO 1, "
            "first rank 1 counter-0 op 0: pwrite of {counter} raised EIO; 0 of 1 ops "
            "checked",
            1,
            1,
            {"pwrite EIO": 1},
            id="seen-fail",
        ),
        # Rank 0's op 1 finds rank 1's mark, and its writes then fail with nothing
        # read back, so a part of its mark over rank 1's, which can equal rank 0's
        # mark of op 0, may be in the slot. Rank 1 found rank 0's mark of op 0
        # before it wrote the mark that rank 0's op 1 found, so that step cannot
        # explain the find, and both finds are overlaps.
        pytest.param(
            "mixhide",
            "fcntl_exclusion violated 2 of 3, first rank 0 took {counter} while rank "
            "1 held it; rank 0 also failed, io_error: lock faults: pwrite EIO 1, "
            "first rank 0 counter-0 op 1: pwrite of {counter} raised EIO; 1 of 2 ops "
            "checked",
            3,
            2,
            {"pwrite EIO": 1},
            id="mixhide",
        ),
        # As mixhide, but rank 1's op 0 also keeps its own mark after its clears
        # fail. Rank 0's op 1 found that mark, which rank 1 wrote after its own
        # read, so rank 0's op 1 came after it, and rank 1's find stays an
        # overlap. Rank 0's op 1 may have found the mark rank 1's op 0 kept, after
        # rank 1 released, and so may rank 1's op 1, so both are unjudged.
        pytest.param(
            "mixhide_k",
            "fcntl_exclusion violated 1 of 2, first rank 1 took {counter} while rank "
            "0 held it; rank 0 also failed, io_error: lock faults: pwrite EIO 1, "
            "first rank 0 counter-0 op 1: pwrite of {counter} raised EIO; 1 of 2 ops "
            "checked; rank 1 also failed, io_error: lock faults: pwrite EIO 1, first "
            "rank 1 counter-0 op 0: pwrite of {counter} raised EIO; 2 of 2 ops "
            "checked",
            2,
            1,
            {"pread RESIDUE": 2, "pwrite EIO": 2},
            id="mixhide-k",
        ),
        # Rank 1 read rank 0's mark while rank 0 held the lock, but rank 0 reads
        # the slot back with its mark still there and keeps it. The record then
        # holds the same two facts as when rank 1 reads that mark after rank 0
        # released, with a lock that excludes: rank 0 left its mark, and rank 1
        # found it. No rank's clock orders rank 1's read against rank 0's read
        # back, so the find is unjudged, not an overlap.
        pytest.param(
            "hide_late",
            "lock faults: pwrite SHORT_WRITE 1, first rank 0 counter-0 op 0: pwrite of "
            "{counter} moved no bytes; 1 of 1 ops checked",
            1,
            0,
            {"pread RESIDUE": 1, "pwrite SHORT_WRITE": 1},
            id="hide-late",
        ),
    ],
)
def test_lock_overlap_before_a_failed_clear_stays_a_violation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    error: str,
    checked: int,
    violations: int,
    faults: dict[str, int],
) -> None:
    """Two ranks make one increment each, two under the mixhide modes, under fcntl calls
    that return without locking, so rank 1 runs while rank 0 holds the lock, in
    the order each case says. tests/integration/test_coord_multirank.py runs the
    same cases on process ranks."""
    _plant_interleaving(monkeypatch, mode, tmp_path / "gates")
    ops = 2 if mode.startswith("mixhide") else 1
    params = {"ops_per_rank": ops, "duration_s": None}
    root = tmp_path / "target"
    root.mkdir()
    codes, record = run_ranks("coord.lock", root, params, 2, monkeypatch)
    [check] = record["semantics"]
    counter = f"{root}/prism-{record['run_id']}/counter-0"
    kind = "verify_mismatch" if violations else "io_error"
    assert (codes, record["error"], check["checked"], check["violations"]) == (
        [4, 4],
        {
            "kind": kind,
            "message": error.format(counter=counter),
            "rank": 0,
            "capability": None,
        },
        checked,
        violations,
    )
    assert check["faults"] == faults


def test_lock_unread_slot_keeps_every_value_its_writes_can_leave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Op 1's clear moves 1 byte and then meets EIO, as does the clear after it,
    # and its read back of the slot fails too. Op 2 finds op 1's mark with its
    # first byte zeroed, which op 1's writes can leave, so it is unjudged.
    real_pwrite, real_pread = os.pwrite, os.pread
    clears = [0]
    eio = [0]

    def pwrite(fd: int, data: bytes, offset: int) -> int:
        if eio[0]:
            eio[0] -= 1
            raise OSError(errno.EIO, "injected EIO")
        if (bytes(data), offset) == (bytes(8), 8):
            clears[0] += 1
            if clears[0] == 2:
                eio[0] = 2
                return real_pwrite(fd, bytes(data)[:1], offset)
        return real_pwrite(fd, data, offset)

    def pread(fd: int, size: int, offset: int) -> bytes:
        if clears[0] == 2 and not eio[0] and offset == 8:
            clears[0] += 1
            raise OSError(errno.EIO, "injected EIO")
        return real_pread(fd, size, offset)

    monkeypatch.setattr(os, "pwrite", pwrite)
    monkeypatch.setattr(os, "pread", pread)
    params = {"ops_per_rank": 3, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    [check] = record["semantics"]
    assert (codes, check["checked"], check["violations"], check["faults"]) == (
        [4],
        2,
        0,
        {"pread RESIDUE": 1, "pwrite EIO": 1},
    )


def test_pingpong_short_mark_read_is_read_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The partner's first pread of the flag returns 4 of its 8 bytes, and the read
    # goes on from there rather than judging a torn round.
    real = os.pread
    cut: list[str] = []

    def pread(fd: int, size: int, offset: int) -> bytes:
        path = os.readlink(f"/proc/self/fd/{fd}")
        if not cut and path.endswith("/flag") and (size, offset) == (9, 0):
            cut.append(path)
            return real(fd, 4, offset)
        return real(fd, size, offset)

    monkeypatch.setattr(os, "pread", pread)
    params = {"rounds": 3, "pairing": "same_node"}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    [check] = record["semantics"]
    # checked holds each rank's 3 rounds and verify's two final reads.
    assert (codes, len(cut), check["checked"], check["violations"]) == ([0, 0], 1, 8, 0)


def _log(*records: tuple[int, int]) -> bytes:
    return b"".join(coord._append_record(rank, seq, 64) for rank, seq in records)


def _corrupt(log: bytes, chunk: int) -> bytes:
    at = (chunk - 1) * 64 + 40
    return log[:at] + bytes([log[at] ^ 1]) + log[at + 1 :]


def _fields(got: object) -> object:
    """Return a `Tally` as its first four fields, and `timed_out` when above 0,
    recursively."""
    if isinstance(got, Tally):
        return tuple(got)[:5] if got.timed_out else tuple(got)[:4]
    if isinstance(got, (list, tuple)):
        return tuple(map(_fields, got))
    return got


def _claims(*args: Any) -> Tally:
    """Return what `check_claim` judged of the queue `args` gives it as one tally of
    `rename_exclusive`: the tasks it judged, those it found violated, and the
    first violation's words."""
    judged, _ = check_claim(*args)
    bad = [words for words in judged if words is not None]
    return Tally("rename_exclusive", len(judged), len(bad), bad[0] if bad else None)


def test_check_claim_counts_the_tasks_a_failed_listing_left_unchecked() -> None:
    """Of 4 tasks over 2 shards, with no claimed file listed: after a failed
    listing, task 0, which rank 0 alone won, and task 3, which no listing showed
    and no rank won, are left unchecked, task 1, left in `todo/s1` and won by no
    rank, is a stonewall's leftover and no task to check, and task 2, which ranks
    0 and 1 won, is judged. With every listing whole, tasks 0, 2, and 3 are each
    judged and none is left unchecked."""
    wins = {0: ["t0000000", "t0000002"], 1: ["t0000002"]}

    assert [
        check_claim(4, ["t0000001"], [], wins, "/w", 2, complete)
        for complete in (False, True)
    ] == [
        (["task /w/todo/s0/t0000002 won by ranks 0 and 1"], 2),
        (
            [
                "task /w/todo/s0/t0000000 in neither /w/todo/s0 nor /w/claimed/s0",
                "task /w/todo/s0/t0000002 in neither /w/todo/s0 nor /w/claimed/s0",
                "task /w/todo/s1/t0000003 in neither /w/todo/s1 nor /w/claimed/s1",
            ],
            0,
        ),
    ]


@pytest.mark.parametrize(
    ("check", "expected"),
    [
        pytest.param(
            functools.partial(
                _claims,
                4,
                [],
                ["t0000000.r0", "t0000000.r1", "t0000001.r0", "t0000002.r1"]
                + ["t0000003.r1"],
                {0: ["t0000000", "t0000001"], 1: ["t0000000", "t0000002", "t0000003"]},
                "/w",
                1,
                True,
            ),
            (
                "rename_exclusive",
                4,
                1,
                (
                    "task /w/todo/s0/t0000000 claimed by ranks 0 and 1, as "
                    "/w/claimed/s0/t0000000.r0, /w/claimed/s0/t0000000.r1"
                ),
            ),
            id="claim-double",
        ),
        pytest.param(
            functools.partial(
                _claims,
                2,
                [],
                ["t0000000.r0", "t0000001.r1"],
                {0: [], 1: ["t0000001"]},
                "/w",
                1,
                True,
            ),
            (
                "rename_exclusive",
                2,
                1,
                "task /w/todo/s0/t0000000 claimed by rank 0, won by []",
            ),
            id="claim-lost-reply",
        ),
        pytest.param(
            functools.partial(
                _claims,
                2,
                [],
                ["t0000000.r0", "t0000001.r1"],
                {0: ["t0000000"], 1: ["t0000000", "t0000001"]},
                "/w",
                1,
                True,
            ),
            (
                "rename_exclusive",
                2,
                1,
                (
                    "task /w/todo/s0/t0000000 claimed by rank 0, won by [0, 1], whose "
                    "claims are /w/claimed/s0/t0000000.r0, /w/claimed/s0/t0000000.r1"
                ),
            ),
            id="claim-double-win",
        ),
        pytest.param(
            functools.partial(
                _claims,
                3,
                [],
                [],
                {0: ["t0000000", "t0000002"], 1: ["t0000002"], 2: ["t0000002"]},
                "/w",
                2,
                False,
            ),
            (
                "rename_exclusive",
                1,
                1,
                "task /w/todo/s0/t0000002 won by ranks 0, 1 and 2",
            ),
            id="claim-unlisted-double-win",
        ),
        pytest.param(
            functools.partial(
                _claims, 2, [], [], {0: ["t0000000"], 1: []}, "/w", 1, False
            ),
            ("rename_exclusive", 0, 0, None),
            id="claim-unlisted-one-win",
        ),
        pytest.param(
            functools.partial(
                _claims,
                2,
                ["t0000001"],
                ["t0000000.r0"],
                {0: ["t0000000"], 1: ["t0000001"]},
                "/w",
                2,
                True,
            ),
            (
                "rename_exclusive",
                2,
                1,
                (
                    "task /w/todo/s1/t0000001 claimed by no rank, won by [1], whose "
                    "claims are /w/claimed/s1/t0000001.r1"
                ),
            ),
            id="claim-win-left-in-todo",
        ),
        pytest.param(
            functools.partial(
                _claims,
                2,
                [],
                ["t0000001.r1"],
                {0: [], 1: ["t0000001"]},
                "/w",
                1,
                True,
            ),
            (
                "rename_exclusive",
                2,
                1,
                "task /w/todo/s0/t0000000 in neither /w/todo/s0 nor /w/claimed/s0",
            ),
            id="claim-lost-task",
        ),
        pytest.param(
            functools.partial(
                _claims,
                3,
                [],
                ["t0000000.r0", "t0000001.r1", "t0000002.r0"],
                {0: ["t0000000", "t0000002"], 1: ["t0000001"]},
                "/w",
                1,
                True,
            ),
            ("rename_exclusive", 3, 0, None),
            id="claim-drained",
        ),
        # A stonewall leaves t0000002 queued and won by no rank.
        pytest.param(
            functools.partial(
                _claims,
                3,
                ["t0000002"],
                ["t0000000.r0", "t0000001.r1"],
                {0: ["t0000000"], 1: ["t0000001"]},
                "/w",
                1,
                True,
            ),
            ("rename_exclusive", 2, 0, None),
            id="claim-stonewalled",
        ),
        pytest.param(
            functools.partial(
                _claims,
                3,
                ["t0000001", "t0000002"],
                ["t0000000.r0", "t0000001.r1"],
                {0: ["t0000000"], 1: ["t0000001"]},
                "/w",
                1,
                True,
            ),
            (
                "rename_exclusive",
                2,
                1,
                (
                    "task /w/todo/s0/t0000001 claimed by rank 1, as "
                    "/w/claimed/s0/t0000001.r1, and left in /w/todo/s0"
                ),
            ),
            id="claim-left-in-both",
        ),
        pytest.param(
            functools.partial(
                _claims,
                2,
                ["t0000000", "t0000001"],
                ["t0000000.r0", "t0000000.r1", "t0000001.r1"],
                {0: ["t0000000"], 1: ["t0000000", "t0000001"]},
                "/w",
                1,
                True,
            ),
            (
                "rename_exclusive",
                2,
                2,
                (
                    "task /w/todo/s0/t0000000 claimed by ranks 0 and 1, as "
                    "/w/claimed/s0/t0000000.r0, /w/claimed/s0/t0000000.r1"
                ),
            ),
            id="claim-double-and-left-in-both",
        ),
        pytest.param(
            functools.partial(
                check_lock, "fcntl", [399], [0], [400], [0], {}, [0], ["/w/counter-0"]
            ),
            ("fcntl_exclusion", 400, 1, "/w/counter-0 holds 399, expected 400"),
            id="lock-lost",
        ),
        pytest.param(
            functools.partial(
                check_lock,
                "flock",
                [400, 200],
                [0, 0],
                [400, 200],
                [0, 0],
                {3: [(1, coord.owner_mark(0, 0)), (0, coord.owner_mark(1, 0))]},
                [0, 0],
                ["/w/counter-0", "/w/counter-1"],
            ),
            (
                "flock_exclusion",
                600,
                2,
                "rank 3 took /w/counter-1 while rank 0 held it",
            ),
            id="lock-overlap-without-lost-update",
        ),
        # A value that no mark is, such as a mark whose first byte a cut clear
        # zeroed, is named as it is.
        pytest.param(
            functools.partial(
                check_lock,
                "fcntl",
                [1],
                [0],
                [1],
                [0],
                {2: [(0, 1 << 63 | 1 << 32)]},
                [0],
                ["/w/counter-0"],
            ),
            (
                "fcntl_exclusion",
                1,
                1,
                "rank 2 took /w/counter-0 while the slot held 0x8000000100000000",
            ),
            id="lock-overlap-of-a-value-no-mark-is",
        ),
        pytest.param(
            functools.partial(
                check_lock,
                "fcntl",
                [4],
                [0],
                [4],
                [0],
                {1: [(0, owner_mark(3, 0))]},
                [0],
                ["/w/counter-0"],
                2,
            ),
            (
                "fcntl_exclusion",
                4,
                1,
                "rank 0 proc 1 took /w/counter-0 while rank 1 proc 1 held it",
            ),
            id="lock-overlap-between-processes",
        ),
        pytest.param(
            functools.partial(
                check_lock,
                "excl_file",
                [5],
                [0],
                [6],
                [0],
                {1: [(0, 1)]},
                [0],
                ["/w/counter-0"],
            ),
            ("excl_create", 6, 2, "/w/counter-0 holds 5, expected 6"),
            id="lock-lost-and-overlap",
        ),
        # Two of counter-0's increments found a value left behind, and the
        # unread counter-1 adds no increment either way.
        pytest.param(
            functools.partial(
                check_lock,
                "fcntl",
                [6, None],
                [0, 0],
                [6, 4],
                [0, 0],
                {},
                [2, 1],
                ["/w/counter-0", "/w/counter-1"],
            ),
            ("fcntl_exclusion", 4, 0, None),
            id="lock-unjudged",
        ),
        *(
            pytest.param(
                functools.partial(
                    check_lock,
                    "flock",
                    [held],
                    [0],
                    [10],
                    [1],
                    {},
                    [0],
                    ["/w/counter-0"],
                ),
                ("flock_exclusion", 10, violations, example),
                id=f"lock-unsure-holds-{held}",
            )
            for held, violations, example in [
                (9, 1, "/w/counter-0 holds 9, expected 10 to 11"),
                (10, 0, None),
                (11, 0, None),
                (12, 1, "/w/counter-0 holds 12, expected 10 to 11"),
            ]
        ),
        pytest.param(
            functools.partial(
                check_append,
                64,
                [2, 2],
                _corrupt(_log((0, 0), (1, 0), (0, 1), (1, 1)), 2),
                "/w/log",
            ),
            ("append_atomic", 4, 2, "chunk 2 of /w/log fails its digest"),
            id="append-interleaved",
        ),
        pytest.param(
            functools.partial(
                check_append,
                64,
                [2, 2],
                _log((0, 0), (1, 0), (0, 0), (1, 1)),
                "/w/log",
            ),
            ("append_atomic", 4, 2, "chunk 3 of /w/log repeats record 0 of rank 0"),
            id="append-duplicate",
        ),
        pytest.param(
            functools.partial(check_append, 64, [1, 1], _log((0, 0), (0, 1)), "/w/log"),
            (
                "append_atomic",
                2,
                2,
                "chunk 2 of /w/log holds record 1 of rank 0, never appended",
            ),
            id="append-foreign-seq-hides-missing",
        ),
        pytest.param(
            functools.partial(
                check_append, 64, [1, 1], _log((0, 0), (99, 0)), "/w/log"
            ),
            (
                "append_atomic",
                2,
                2,
                "chunk 2 of /w/log holds record 0 of rank 99, never appended",
            ),
            id="append-foreign-rank-hides-missing",
        ),
        pytest.param(
            functools.partial(
                check_append, 64, [1, 1], _log((0, 0), (1, 0), (99, 0)), "/w/log"
            ),
            (
                "append_atomic",
                2,
                1,
                "chunk 3 of /w/log holds record 0 of rank 99, never appended",
            ),
            id="append-foreign-extra",
        ),
        pytest.param(
            functools.partial(
                check_append, 64, [1, 1], _log((0, 0), (1, 0)) + b"x" * 10, "/w/log"
            ),
            ("append_atomic", 2, 1, "chunk 3 of /w/log holds 10 of 64 bytes"),
            id="append-torn-trailer",
        ),
        pytest.param(
            functools.partial(check_append, 64, [1, 1], _log((1, 0)), "/w/log"),
            ("append_atomic", 2, 1, "record 0 of rank 0 is missing from /w/log"),
            id="append-missing",
        ),
        pytest.param(
            functools.partial(
                check_append, 64, [2, 1], _log((0, 0), (1, 0), (0, 1)), "/w/log"
            ),
            ("append_atomic", 3, 0, None),
            id="append-ranks-stopped-apart",
        ),
    ],
)
def test_check(check: Callable[[], object], expected: tuple[object, ...]) -> None:
    assert _fields(check()) == expected


COUNTERS = ["/w/counter-0", "/w/counter-1", "/w/counter-2"]


@pytest.mark.parametrize(
    ("held", "slots", "overlaps", "procs", "expected"),
    [
        pytest.param(
            [3, 5, None],
            [owner_mark(1, 2), 0, None],
            {},
            1,
            (8, 1, "/w/counter-0 owner slot names rank 1 after the phase, want 0"),
            id="marked",
        ),
        pytest.param(
            [3, 5, 4],
            [0, owner_mark(3, 0), 0],
            {},
            2,
            (
                12,
                1,
                "/w/counter-1 owner slot names rank 1 proc 1 after the phase, want 0",
            ),
            id="marked-by-a-process",
        ),
        pytest.param(
            [3, 5, 4],
            [owner_mark(0, 1), 0, 0],
            {1: [(2, owner_mark(0, 0))]},
            1,
            (12, 2, "rank 1 took /w/counter-2 while rank 0 held it"),
            id="overlap-first",
        ),
    ],
)
def test_check_lock_counts_marked_slots(
    held: list[int | None],
    slots: list[int | None],
    overlaps: dict[int, list[tuple[int, int]]],
    procs: int,
    expected: tuple[int, int, str],
) -> None:
    """A counter whose owner slot is still marked after the phase adds one
    violation, named after any lost update or overlap, and an unread counter,
    counter-2 of the first case, adds neither its increments nor its slot."""
    tally = check_lock(
        "fcntl", held, slots, [3, 5, 4], [0, 0, 0], overlaps, [0, 0, 0], COUNTERS, procs
    )
    assert (tally.checked, tally.violations, tally.example) == expected


@pytest.mark.parametrize(
    ("read", "expected"),
    [
        pytest.param((3, 64, 3, 3, True), None, id="held"),
        pytest.param((3, 64, 2, 2, True), "data stamped 2 and 2", id="older"),
        pytest.param((3, 64, 3, 2, True), "data stamped 3 and 2", id="torn"),
        pytest.param(
            (3, 64, 3, 3, False),
            "data stamped 3 and 3, body is not round 3's",
            id="body",
        ),
        pytest.param((3, 57, 3, 3, True), "read 57 of 64 bytes", id="short"),
    ],
)
def test_misread_names_how_a_data_read_missed_its_round(
    read: tuple[int, int, int, int, bool], expected: str | None
) -> None:
    """A read of round 3's 64-byte data file holds the round only when it read 64
    bytes stamped 3 at both ends around round 3's body, and otherwise the words
    name the first way it missed."""
    assert coord._misread(64, 3, read) == expected


@pytest.mark.parametrize(
    ("mark", "expected"),
    [
        pytest.param((3).to_bytes(8, "little"), None, id="held"),
        pytest.param(bytes(8), "held 0", id="older"),
        pytest.param((3).to_bytes(8, "little")[:4], "read 4 of 8 bytes", id="cut"),
        pytest.param(bytes(9), "read 9 of 8 bytes", id="long"),
    ],
)
def test_final_ack_names_how_an_ack_read_missed_its_round(
    mark: bytes, expected: str | None
) -> None:
    """A read of `ack` holds round 3 only as the 8 bytes of round 3."""
    assert coord._final_ack(3, mark) == expected


LOG_PATH = "/mnt/x/prism-r/log"

# Four ranks on two nodes appended 3 records each. Rank 0 lost record 2, rank 1's
# records are a corrupt chunk and a short tail, rank 2's record 1 repeats, and
# rank 3's records 2 and 1 swap places.
LOG_A = (
    _corrupt(
        _log(
            *[(0, 0), (0, 1), (2, 0), (2, 1), (2, 2), (2, 1)],
            *[(3, 0), (3, 2), (3, 1), (1, 0)],
        ),
        10,
    )
    + coord._append_record(1, 1, 64)[:20]
)


def _node(node: int, **counts: object) -> dict[str, object]:
    """Return one `by_node` entry of 2 writers that appended 6 records."""
    zero = dict.fromkeys(("lost", "torn", "duplicated", "out_of_order"), 0)
    return {"node": node, "writers": 2, "appended": 6, **zero, **counts}


def test_append_outcomes_counts_each_kind() -> None:
    got = append_outcomes(64, [3, 3, 3, 3], LOG_A, (), (), 2, LOG_PATH)
    assert got.model_dump() == {
        "writers": 4,
        "appended": 12,
        "lost": 4,
        "torn": 2,
        "duplicated": 1,
        "out_of_order": 1,
        "foreign": 0,
        "lost_share": 4 / 12,
        "by_node": [
            _node(0, lost=4, torn=1, lost_share=4 / 6),
            _node(1, duplicated=1, out_of_order=1, lost_share=0.0),
        ],
        "witness": {
            "duplicated": f"chunk 6 of {LOG_PATH} repeats record 1 of rank 2, first "
            "at chunk 4",
            "out_of_order": f"chunk 9 of {LOG_PATH} holds record 1 of rank 3 after "
            "record 2 at chunk 8",
            "torn": f"chunk 10 of {LOG_PATH} at byte 576 fails its digest",
            "lost": f"record 2 of rank 0 on node 0 is missing from {LOG_PATH}",
        },
    }
    assert check_append(64, [3, 3, 3, 3], LOG_A, LOG_PATH).violations == 4 + 2 + 1


def test_append_outcomes_clean_log() -> None:
    log = _log(*[(r, s) for r in range(4) for s in range(3)])
    got = append_outcomes(64, [3, 3, 3, 3], log, (), (), 2, LOG_PATH)
    counts = [got.lost, got.torn, got.duplicated, got.out_of_order, got.foreign]
    assert counts == [0] * 5
    assert (got.lost_share, got.witness) == (0.0, {})
    assert [n.model_dump() for n in got.by_node] == [
        _node(0, lost_share=0.0),
        _node(1, lost_share=0.0),
    ]
    empty = append_outcomes(64, [0], b"", (), (), 1, LOG_PATH)
    assert (empty.lost_share, empty.by_node[0].lost_share) == (None, None)


def test_append_outcomes_whole_node_lost() -> None:
    log = _log(*[(1, s) for s in range(5)])
    got = append_outcomes(64, [5, 5], log, (), (), 1, LOG_PATH)
    assert (got.lost, got.lost_share) == (5, 0.5)
    assert [(n.node, n.lost, n.lost_share) for n in got.by_node] == [
        (0, 5, 1.0),
        (1, 0, 0.0),
    ]
    assert check_append(64, [5, 5], log, LOG_PATH).violations == 5


def test_append_outcomes_leave_out_unsure_and_unwritten() -> None:
    """Records 1 and 2 are unsure, so missing record 1 is not lost, and record 3
    was never written, so its chunk is foreign. Only records 0 and 4 count as
    appended, and record 4 is lost."""
    log = _log((0, 0), (0, 2), (0, 3))
    unsure, unwritten = {(0, 1), (0, 2)}, {(0, 3)}
    got = append_outcomes(64, [5], log, unsure, unwritten, 1, LOG_PATH)
    assert (got.appended, got.lost, got.foreign, got.lost_share) == (2, 1, 1, 0.5)
    assert got.witness == {
        "foreign": f"chunk 3 of {LOG_PATH} holds record 3 of rank 0, never appended",
        "lost": f"record 4 of rank 0 on node 0 is missing from {LOG_PATH}",
    }
    tally = check_append(64, [5], log, LOG_PATH, unsure, unwritten)
    assert (tally.checked, tally.violations) == (2, 2)


def test_append_outcomes_judge_each_process() -> None:
    """Two ranks on two nodes run two writers each. Writer 1 appends after writer
    0 of its rank, which is in order for each writer. Writer 1 repeats a record,
    and writer 2, process 0 of rank 1, lost its second record."""
    log = _log((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (3, 0), (1, 0))
    got = append_outcomes(64, [2, 2, 2, 1], log, (), (), 1, LOG_PATH, 2)
    assert (got.writers, got.lost, got.duplicated, got.out_of_order) == (4, 1, 1, 0)
    nodes = [(n.node, n.writers, n.appended, n.lost, n.duplicated) for n in got.by_node]
    assert nodes == [(0, 2, 4, 0, 1), (1, 2, 3, 1, 0)]
    assert got.witness == {
        "duplicated": f"chunk 7 of {LOG_PATH} repeats record 0 of rank 0 proc 1, "
        "first at chunk 3",
        "lost": f"record 1 of rank 1 proc 0 on node 1 is missing from {LOG_PATH}",
    }
    tally = check_append(64, [2, 2, 2, 1], log, LOG_PATH, procs=2)
    assert tuple(tally)[:4] == (
        "append_atomic",
        7,
        2,
        f"chunk 7 of {LOG_PATH} repeats record 0 of rank 0 proc 1",
    )
    missing = check_append(64, [2, 2, 2, 1], log[: 6 * 64], LOG_PATH, procs=2)
    assert missing.example == f"record 1 of rank 1 proc 0 is missing from {LOG_PATH}"


@pytest.mark.parametrize(
    ("params", "missing", "expected"),
    [
        pytest.param({}, None, 0, id="whole"),
        pytest.param({}, "long", coord.MixedTree(0), id="long-file"),
        pytest.param({}, "pointer t1.v000000", coord.MixedTree(None), id="other-tree"),
        pytest.param(
            {"keep_versions": 1},
            "pointer t0.v0",
            coord.MixedTree(None),
            id="torn-pointer",
        ),
        pytest.param(
            {}, "pointer t0.vxyz", coord.MixedTree(None), id="version-not-a-number"
        ),
        pytest.param({}, "pointer bogus", coord.MixedTree(None), id="no-version"),
        pytest.param({}, "t0.CURRENT", ("open", "ENOENT", "t0.CURRENT"), id="pointer"),
        pytest.param(
            {},
            "t0.v000000/f00001",
            ("open", "ENOENT", "t0.v000000/f00001"),
            id="swap-keep-all",
        ),
        pytest.param(
            {"mutate": "none"},
            "t0.v000000/f00001",
            ("open", "ENOENT", "t0.v000000/f00001"),
            id="none",
        ),
        pytest.param(
            {"keep_versions": 1},
            "t0.v000000/f00001",
            ("open", "ENOENT", "t0.v000000/f00001"),
            id="swap-removes",
        ),
        pytest.param(
            {"keep_versions": 1},
            "t0.CURRENT",
            ("open", "ENOENT", "t0.CURRENT"),
            id="swap-removes-pointer",
        ),
    ],
)
def test_read_tree_enoent(
    tmp_path: Path, params: dict[str, Any], missing: str | None, expected: object
) -> None:
    """A pointer replaced other than atomically, or a missing version file, is
    the ENOENT that `atomic_replace` counts, named by its syscall and path, also
    under a swap with `keep_versions` set, since only a phase op takes a version
    file's ENOENT for a retry (`_tree_op`). A file longer than `file_size` makes
    the read a `MixedTree` of the version its pointer named, and a pointer that
    names a version of another tree, that holds the start of a version's name,
    `t0.v0`, which names no directory the writer made, or whose version is no
    number, one of no version."""
    p = coord.ReplaceParams(unit="tree", tree_files=2, file_size=64, **params)
    coord._write_tree(tmp_path / "t0.v000000", p, 0, 0, 0)
    (tmp_path / "t0.CURRENT").write_bytes(b"t0.v000000")
    if missing == "long":
        with open(tmp_path / "t0.v000000/f00001", "ab") as f:
            f.write(b"x")
    elif missing and missing.startswith("pointer "):
        (tmp_path / "t0.CURRENT").write_bytes(missing.split(" ", 1)[1].encode())
    elif missing:
        (tmp_path / missing).unlink()
    view = memoryview(bytearray(130))
    got = coord._tree_obs(
        p, 0, coord._read_tree(str(tmp_path), 0, p, view, []), view, {}
    )
    shown: object = got
    if isinstance(got, Fault):
        shown = (got.syscall, got.errno, os.path.relpath(got.path, tmp_path))
    assert shown == expected


@pytest.mark.parametrize(
    ("params", "first", "expected"),
    [
        pytest.param({}, "whole", ("open", "ENOENT", "t0.v000000/f00001"), id="whole"),
        pytest.param({}, "short", coord.MixedTree(0), id="short"),
        pytest.param({}, "other-version", coord.MixedTree(0), id="other-version"),
        pytest.param(
            {"keep_versions": 1},
            "whole",
            ("open", "ENOENT", "t0.v000000/f00001"),
            id="removed",
        ),
        pytest.param(
            {"keep_versions": 1}, "short", coord.MixedTree(0), id="short-removed"
        ),
    ],
)
def test_read_tree_judges_the_files_before_a_fault(
    tmp_path: Path, params: dict[str, Any], first: str, expected: object
) -> None:
    """File 1 of the version the pointer names is gone. A file 0 read whole at the
    named version leaves the read its ENOENT, whatever `keep_versions` says,
    while a file 0 that is short or holds another version makes the read a
    `MixedTree` of version 0, which the pointer named, since file 0 was read
    whole before the fault."""
    p = coord.ReplaceParams(unit="tree", tree_files=2, file_size=64, **params)
    coord._write_tree(tmp_path / "t0.v000000", p, 0, 0, 0)
    (tmp_path / "t0.CURRENT").write_bytes(b"t0.v000000")
    (tmp_path / "t0.v000000/f00001").unlink()
    f0 = tmp_path / "t0.v000000/f00000"
    if first == "short":
        f0.write_bytes(f0.read_bytes()[:40])
    elif first == "other-version":
        f0.write_bytes(coord._stamped(64, 0, 0, 0, 1, 0))
    view = memoryview(bytearray(130))
    got = coord._tree_obs(
        p, 0, coord._read_tree(str(tmp_path), 0, p, view, []), view, {}
    )
    shown: object = got
    if isinstance(got, Fault):
        shown = (got.syscall, got.errno, os.path.relpath(got.path, tmp_path))
    assert shown == expected


@pytest.mark.parametrize(
    ("err", "keep"),
    [
        pytest.param("EIO", None, marks=pytest.mark.integration),
        ("ENOENT", None),
        ("ENOENT", 0),
        ("ESTALE", None),
    ],
    ids=["EIO", "ENOENT", "ENOENT-keep-0", "ESTALE"],
)
def test_replace_tree_read_keeps_a_short_file_before_a_later_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, err: str, keep: int | None
) -> None:
    """The reader's first tree read gets file 0 short, and the open of file 1
    then raises `err`, with `keep_versions` `keep`. The writer starts its rounds
    only after that read, so the read is of version 0, which setup wrote and no
    round has removed yet, and which round 1 removes under `keep` 0. The read is
    a `MixedTree`, one `atomic_replace` violation, since file 0 was read whole
    before the error, which fails the run. An EIO follows it as a fault of the
    phase, and an ENOENT or ESTALE, which `atomic_replace` and `no_estale`
    judge, counts no second violation and no fault, also where `keep_versions`
    makes an ENOENT of a version file a retry. Its `EIO` case runs coord.replace on
    thread ranks and took over 2 s in a floor-check run on CI, so it runs with the
    integration tests."""
    real = faults.read_into_and_close
    planted: list[str] = []
    read_once = threading.Event()

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if path.endswith("/f00000") and not planted:
            got, shut = real(path, view)
            planted.append(path)
            return (got if isinstance(got, Fault) else got - 1), shut
        if path.endswith("/f00001") and len(planted) == 1:
            planted.append(path)
            read_once.set()
            return Fault("open", err, path), None
        return real(path, view)

    real_mutate = coord.ReplaceScenario._mutate

    def mutate(self: coord.ReplaceScenario, *args: Any) -> None:
        assert read_once.wait(60)
        real_mutate(self, *args)

    monkeypatch.setattr(coord, "read_into_and_close", read)
    monkeypatch.setattr(coord.ReplaceScenario, "_mutate", mutate)
    params: dict[str, object] = {
        "unit": "tree",
        "tree_files": 2,
        "file_size": 64,
        "replaces": 3,
    }
    if keep is not None:
        params["keep_versions"] = keep
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    checked = record["phases"][0]["ops"] + 2
    message = (
        f"atomic_replace violated 1 of {checked}, first reader 1 {w}/t0.CURRENT: "
        "mixed versions on read 1"
    )
    if err == "EIO":
        message += (
            "; replace faults: open EIO 1, first reader r1 t0 read 1: open of "
            f"{planted[1]} raised EIO; {checked - 1} of {checked - 1} reads checked"
        )
    assert (codes, record["error"]) == ([4, 4], _verify_mismatch(message, rank=1))


@pytest.mark.parametrize("unit", ["file", "tree"])
def test_replace_reread_judges_tree_files_read_before_eio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unit: str
) -> None:
    state = threading.local()
    writer_done = threading.Event()
    scenario = coord.ReplaceScenario
    read = faults.read_into_and_close
    method = "_reread_trees" if unit == "tree" else "_reread_files"
    reread = getattr(scenario, method)
    mutate, read_versions = scenario._mutate, scenario._read_versions

    def write(self: Any, *args: Any) -> None:
        mutate(self, *args)
        writer_done.set()

    def read_final(self: Any, *args: Any) -> None:
        assert writer_done.wait(HANG_S)
        read_versions(self, *args)

    def during_verify(self: Any, *args: Any) -> None:
        state.verify = True
        try:
            reread(self, *args)
        finally:
            state.verify = False

    def cut(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if not getattr(state, "verify", False):
            return read(path, view)
        if path.endswith("/f00001"):
            return Fault("open", "EIO", path), None
        got, shut = read(path, view)
        if path.endswith(("/f0", "/f00000")):
            assert isinstance(got, int) and got == 64
            if unit == "file":
                return faults._cut(Fault("read", "EIO", path), bytes(view[:63])), shut
            return 63, shut
        return got, shut

    monkeypatch.setattr(scenario, "_mutate", write)
    monkeypatch.setattr(scenario, "_read_versions", read_final)
    monkeypatch.setattr(scenario, method, during_verify)
    monkeypatch.setattr(coord, "read_into_and_close", cut)
    params = {"unit": unit, "file_size": 64, "replaces": 1}
    if unit == "tree":
        params["tree_files"] = 2
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    [phase] = record["phases"]
    assert (codes, phase["ops"]) == ([4, 4], 1)
    check = {
        c["property"]: (c["checked"], c["violations"]) for c in record["semantics"]
    }
    w = tmp_path / f"prism-{record['run_id']}"
    if unit == "tree":
        assert check == {
            "atomic_replace": (2, 1),
            "no_estale": (2, 0),
            "close_to_open": (1, 0),
        }
        assert record["error"] == _verify_mismatch(
            f"atomic_replace violated 1 of 2, first reader 1 {w}/t0.CURRENT: "
            "mixed versions on read 2; verify faults: open EIO 1, "
            f"first reader r1 t0 reread: open of {w}/t0.v000001/f00001 raised EIO; "
            "1 of 1 reads checked",
            rank=1,
        )
    else:
        assert check == {
            "atomic_replace": (1, 0),
            "no_estale": (1, 0),
            "close_to_open": (1, 0),
        }
        assert (record["error"]["kind"], record["error"]["message"]) == (
            "scenario_error",
            (
                f"verify faults: read EIO 1, first reader r1 f0 reread: "
                f"read of {w}/f0 raised EIO; 0 of 1 reads checked"
            ),
        )
    page = (ROOT / "src/prism_bench/scenarios/docs/coord.replace.md").read_text()
    assert (
        "Under `unit=file`, neither `atomic_replace` nor `no_estale` checks a read "
        "or reread whose `open` or `read` fails with any other storage error, such "
        "as `EIO`, except that `atomic_replace` counts one violation when the bytes "
        "the `read` returned before the error are the first 16 or more bytes of a "
        "version older than one the reader read whole before, as "
        "`reader 1 /mnt/shared/prism/prism-r/f0: "
        "version 1 after 3 before read of /mnt/shared/prism/prism-r/f0 raised EIO`."
        in page
    )
    assert "Under `unit=tree`, a read or reread can still count as a violation" in page
    assert (
        "Without a promised violation or wrong data, such an error fails the run "
        "with exit 4, with kind `io_error` for an op and `scenario_error` for a reread."
        in page
    )
    assert "A promised violation's message ends with the same words" in page
    assert (
        "Neither `atomic_replace` nor `no_estale` checks a read or reread" not in page
    )


@pytest.mark.parametrize(
    ("fs", "stage"),
    [
        pytest.param("nfs", "replace", id="nfs-op"),
        pytest.param("gpfs", "replace", id="gpfs-op"),
        pytest.param("nfs", "verify", id="nfs-reread"),
        pytest.param("gpfs", "verify", id="gpfs-reread"),
    ],
)
def test_replace_cut_tree_read_with_and_without_the_nfs_promise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fs: str,
    stage: Literal["replace", "verify"],
) -> None:
    """A tree read or reread that an EIO cuts after a short file is wrong data
    where NFS across nodes drops the atomic_replace promise. On GPFS it stays an
    unpromised violation, and the EIO fails the run as io_error for an op and
    scenario_error for a reread."""
    scenario = coord.ReplaceScenario
    real_read = faults.read_into_and_close
    real_verify, real_mutate = scenario.verify, scenario._mutate
    state = threading.local()
    read_once = threading.Event()
    short = False

    def verify(
        self: coord.ReplaceScenario, ctx: VerifyContext, params: coord.ReplaceParams
    ) -> Json:
        state.stage = "verify"
        try:
            return real_verify(self, ctx, params)
        finally:
            state.stage = "replace"

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        nonlocal short
        if (
            thread_rank() == 2
            and getattr(state, "stage", "replace") == stage
            and not read_once.is_set()
        ):
            if path.endswith("/f00000") and not short:
                got, shut = real_read(path, view)
                assert isinstance(got, int) and got == 64
                short = True
                return got - 1, shut
            if path.endswith("/f00001") and short:
                read_once.set()
                return Fault("read", "EIO", path), None
        return real_read(path, view)

    def mutate(
        self: coord.ReplaceScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        params: coord.ReplaceParams,
    ) -> None:
        assert read_once.wait(HANG_S)
        real_mutate(self, phase, ctx, params)

    monkeypatch.setattr(scenario, "verify", verify)
    monkeypatch.setattr(coord, "read_into_and_close", read)
    if stage == "replace":
        monkeypatch.setattr(scenario, "_mutate", mutate)
    params = {"unit": "tree", "tree_files": 2, "file_size": 64, "replaces": 1}
    codes, record = run_ranks(
        "coord.replace",
        tmp_path,
        params,
        4,
        monkeypatch,
        nodes=2,
        probe=_mounts(*[(fs, {})] * 4),
    )
    w = tmp_path / f"prism-{record['run_id']}"
    raw = tmp_path / "out" / f"{record['run_id']}-coord/r2-replace.json"
    k = json.loads(raw.read_text())["reads"]
    if stage == "replace":
        mixed = f"reader 2 {w}/t0.CURRENT: mixed versions on read 1"
        message = (
            "replace faults: read EIO 1, first reader r2 t0 read 1: "
            f"read of {w}/t0.v000000/f00001 raised EIO; {k} of {k} reads checked"
        )
    else:
        mixed = f"reader 2 {w}/t0.CURRENT: mixed versions on read {k + 1}"
        message = (
            "verify faults: read EIO 1, first reader r2 t0 reread: "
            f"read of {w}/t0.v000001/f00001 raised EIO; 1 of 1 reads checked"
        )
    expected: tuple[bool, int, str | None]
    if fs == "nfs":
        error = _verify_mismatch(f"{mixed}; {message}", rank=2)
        expected = (False, 0, None)
    else:
        error = {
            "kind": "io_error" if stage == "replace" else "scenario_error",
            "message": message,
            "rank": 2,
            "capability": None,
        }
        expected = (False, 1, mixed)
    assert (codes, record["status"], record["error"]) == ([4, 4, 4, 4], "failed", error)
    [atomic] = [s for s in record["semantics"] if s["property"] == "atomic_replace"]
    assert (atomic["promised"], atomic["violations"], atomic["example"]) == expected


@pytest.mark.parametrize(
    ("rank", "params", "expected"),
    [
        pytest.param(
            _ranks(0, 4, 4),
            {},
            "placement=cross_node needs at least 2 nodes, the job has 1; "
            "set placement=same_node",
            id="one-node",
        ),
        pytest.param(
            _ranks(0, 4, 2),
            {"writers": "3"},
            "writer 2 has no reader on another node",
            id="no-reader",
        ),
    ],
)
def test_replace_cross_node_conflicts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rank: RankContext,
    params: dict[str, str],
    expected: str,
) -> None:
    with pytest.raises(ContextConflict) as err:
        _setup_on(
            tmp_path,
            monkeypatch,
            "coord.replace",
            rank,
            "nfs",
            placement="cross_node",
            **params,
        )
    assert err.value.message == expected


@pytest.mark.parametrize(
    ("params", "world", "nodes", "reads", "owed"),
    [
        pytest.param({}, 4, 2, [False, False, True, True], 2, id="file"),
        pytest.param(
            {"unit": "tree", "tree_files": 2, "keep_versions": 0},
            4,
            2,
            [False, False, True, True],
            2,
            id="tree",
        ),
        # Writers 0 and 1 are on node 0 and writer 2 shares node 1 with reader 3,
        # so reader 3 judges files 0, 1, 3, and 4, of writers 0 and 1, and readers 4
        # and 5 on node 2 judge all 6.
        pytest.param(
            {"writers": 3, "files": 6},
            6,
            3,
            [False, False, False, True, True, True],
            4 + 6 + 6,
            id="file-by-writer",
            marks=pytest.mark.integration,
        ),
    ],
)
def test_replace_cross_node_judges_other_nodes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    world: int,
    nodes: int,
    reads: list[bool],
    owed: int,
) -> None:
    """Ranks sit in blocks of `world // nodes` per node on an NFS-typed target, and
    each reader owes one last version per file it judges, which `close_to_open`
    checks, so `owed` is its `checked`. Its `file-by-writer` case runs coord.replace
    on thread ranks and took 1.5 s or more in each of two local 2-CPU runs, so it runs
    with the integration tests."""

    def nfs(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(update={"fs_type": "nfs"})

    params = {"placement": "cross_node", "replaces": 3, **params}
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, world, monkeypatch, nodes=nodes, probe=nfs
    )
    fresh = {c["property"]: c for c in record["semantics"]}["close_to_open"]
    read = [r["ops"] > 0 for r in record["phases"][0]["per_rank"]]
    assert (codes, record["status"], read) == ([0] * world, "ok", reads)
    assert (fresh["checked"], fresh["violations"]) == (owed, 0)


def _plant(
    monkeypatch: pytest.MonkeyPatch,
    attr: str,
    call: int | frozenset[int],
    fault: Callable[..., Any],
) -> None:
    """Make call number `call` of `coord.<attr>`, or each call whose number `call`
    holds, return `fault(real, *args)`, where `real` is the unpatched function."""
    real = getattr(coord, attr)
    calls = itertools.count(1)
    at = frozenset({call}) if isinstance(call, int) else call

    def planted(*args: Any) -> Any:
        return fault(real, *args) if next(calls) in at else real(*args)

    monkeypatch.setattr(coord, attr, planted)


def _paired(fault: Callable[..., Any]) -> Callable[..., Any]:
    """Return `fault`, a plant of a read that returns the bytes read, as a plant of
    `read_into_and_close` whose close never fails."""
    return lambda real, *args: (fault(lambda *a: real(*a)[0], *args), None)


@pytest.mark.parametrize(
    ("scenario", "attr", "call", "error", "expected"),
    [
        pytest.param(
            "coord.pingpong",
            "write_full",
            7,  # after setup's 4 creates, round 3's data
            IoError("injected EIO"),
            {
                "kind": "io_error",
                "message": "injected EIO",
                "rank": 0,
                "capability": None,
            },
            id="pingpong-initiator",
        ),
        pytest.param(
            "coord.visibility",
            "_create",
            3,
            OSError(errno.EIO, "injected EIO"),
            {
                "kind": "scenario_error",
                "message": "[Errno 5] injected EIO",
                "rank": 0,
                "capability": None,
            },
            id="visibility-initiator",
        ),
    ],
)
def test_failed_rank_names_itself(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    attr: str,
    call: int,
    error: Exception,
    expected: dict[str, object],
) -> None:
    # One rank of a 2-rank run fails in round 3 of 6. timeout_s is above the 5 s
    # rendezvous timeout, so a peer left polling would surface as rank_lost.
    def fail(real: object, *args: object) -> None:
        raise error

    _plant(monkeypatch, attr, call, fail)
    params = {"rounds": 6, "pairing": "same_node"}
    codes, record = run_ranks(scenario, tmp_path, params, 2, monkeypatch)
    assert (codes, record["status"], record["error"], record["phases"]) == (
        [4, 4],
        "failed",
        expected,
        [],
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


@pytest.mark.parametrize(("event", "call"), [("create", 3), ("delete", 2)])
def test_visibility_close_fault_of_a_change_names_the_initiator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event: str, call: int
) -> None:
    """The close of a file that the initiator, rank 0, creates in a round fails
    with EIO: under `create` the close of round 2's change, and under `delete`
    the close of round 1's file before its removal. The round's step carries the
    failure to the partner, so both ranks end the run with rank 0's `io_error`."""

    def fail(real: object, fd: int, path: object) -> None:
        os.close(fd)
        raise IoError("injected close EIO")

    _plant(monkeypatch, "close_named", call, fail)
    params = {"rounds": 6, "pairing": "same_node", "event": event}
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    assert (codes, record["status"], record["error"], record["phases"]) == (
        [4, 4],
        "failed",
        {
            "kind": "io_error",
            "message": "injected close EIO",
            "rank": 0,
            "capability": None,
        },
        [],
    )


def _fail_rank1_close(monkeypatch: pytest.MonkeyPatch) -> None:
    # Rank 1 swaps its counter fd for -1, so release's close gets a real EBADF.
    real = coord.LockScenario.release

    def release(
        self: coord.LockScenario, ctx: RunContext, params: coord.LockParams
    ) -> None:
        held = self._fds[0]
        if ctx.rank.rank == 1 and held.fd is not None:
            os.close(held.fd)
            held.fd = -1
        real(self, ctx, params)

    monkeypatch.setattr(coord.LockScenario, "release", release)


@pytest.mark.parametrize(
    ("scenario", "params", "plant", "message", "rank"),
    [
        pytest.param(
            "coord.lock",
            {"lock_kind": "flock", "ops_per_rank": 2},
            _fail_rank1_close,
            r"close of \S+/counter-0 raised EBADF",
            1,
            id="lock-teardown",
        ),
    ],
)
def test_failure_before_a_collective_reaches_the_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, object],
    plant: Callable[[pytest.MonkeyPatch], None],
    message: str,
    rank: int,
) -> None:
    # The failing rank still meets the others in the agreement of verify or the
    # teardown barrier, so both ranks agree on its error instead of hanging. The
    # ranks share one process, whose fcntl locks would not exclude each other.
    plant(monkeypatch)
    codes, record = run_ranks(scenario, tmp_path, params, 2, monkeypatch)
    error = record["error"]
    assert (
        codes,
        record["status"],
        error["kind"],
        error["rank"],
        error["capability"],
    ) == ([4, 4], "failed", "io_error", rank, None)
    assert re.fullmatch(message, error["message"]), error
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


def _in_rank1(path: object, name: str) -> bool:
    return threading.current_thread().name == "rank1" and str(path).endswith(name)


def _rank0_after(monkeypatch: pytest.MonkeyPatch, failed: threading.Event) -> None:
    # Rank 0 starts its first op once rank 1 has failed, so it must find the file
    # rank 1 left, rather than win every race while rank 1 waits.
    real = coord._increment_excl

    def take_after(*args: Any) -> tuple[int, coord._Step]:
        if threading.current_thread().name == "rank0":
            assert failed.wait(HANG_S), "rank 1 never failed"
        return real(*args)

    monkeypatch.setattr(coord, "_increment_excl", take_after)


def _rank1_unlink_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    # Every unlink of lock-0.held by rank 1 fails, so its first op leaves the file.
    real, failed = os.unlink, threading.Event()

    def unlink(path: Any, *args: Any, **kwargs: Any) -> None:
        if _in_rank1(path, "lock-0.held"):
            failed.set()
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        real(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    _rank0_after(monkeypatch, failed)


def _rank1_create_lost_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    # Rank 1's exclusive create of lock-0.held makes the file and then fails, as
    # when the server applied it and the reply was lost.
    real, failed = os.open, threading.Event()

    def open_(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real(path, flags, *args, **kwargs)
        if flags & os.O_EXCL and _in_rank1(path, "lock-0.held"):
            os.close(fd)
            failed.set()
            raise OSError(errno.EIO, "Input/output error", str(path))
        return fd

    monkeypatch.setattr(os, "open", open_)
    _rank0_after(monkeypatch, failed)


@pytest.mark.parametrize(
    ("plant", "message"),
    [
        pytest.param(
            _rank1_unlink_fails,
            "unlink of lock-0.held raised EACCES, so the lock file may stay",
            id="unlink",
        ),
        pytest.param(
            _rank1_create_lost_reply,
            "open of lock-0.held raised EIO, so the lock file may stay",
            id="create",
        ),
    ],
)
def test_excl_lock_file_left_behind_ends_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: Callable[[pytest.MonkeyPatch], None],
    message: str,
) -> None:
    # Rank 1 fails with lock-0.held in place. Rank 0, with no op cap and no
    # stonewall, can leave its wait only through timeout_s, and the run ends with
    # rank 1's io_error instead of hanging.
    plant(monkeypatch)
    params = {
        "lock_kind": "excl_file",
        "duration_s": None,
        "timeout_s": 0.05,
    }
    codes, record = run_ranks("coord.lock", tmp_path, params, 2, monkeypatch)
    assert (
        codes,
        record["status"],
        record["error"],
        record["phases"],
        record["semantics"],
    ) == (
        [4, 4],
        "failed",
        {"kind": "io_error", "message": message, "rank": 1, "capability": None},
        [],
        [],
    )


def test_excl_lock_file_left_behind_keeps_the_counter_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Rank 1's close of counter-0 fails with EIO, and then its unlink of
    # lock-0.held fails, so the run ends with the unlink's io_error, which names
    # the failed close after it.
    _rank1_unlink_fails(monkeypatch)
    in_op = threading.local()
    increment = coord._increment_excl

    def increment_in_op(*args: Any) -> tuple[int, coord._Step]:
        in_op.on = True
        try:
            return increment(*args)
        finally:
            in_op.on = False

    monkeypatch.setattr(coord, "_increment_excl", increment_in_op)

    real = os.close
    paths: dict[int, str] = {}
    real_open = os.open

    def open_(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        paths[fd] = str(path)
        return fd

    def close(fd: int) -> None:
        # Take the path while the fd is still open, since another rank's open may
        # get the same number once it is closed.
        path = paths.pop(fd, "")
        real(fd)
        if getattr(in_op, "on", False) and _in_rank1(path, "counter-0"):
            raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "close", close)
    params = {"lock_kind": "excl_file", "duration_s": None, "timeout_s": 0.05}
    codes, record = run_ranks("coord.lock", tmp_path, params, 2, monkeypatch)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "io_error",
            "message": (
                "unlink of lock-0.held raised EACCES, so the lock file may stay; "
                f"close of {workdir}/counter-0 raised EIO"
            ),
            "rank": 1,
            "capability": None,
        },
    )


_GONE_LOCK_EXAMPLE = "rank 1 counter-0 op 0: unlink of lock-0.held raised ENOENT"
_STALE_LOCK_MESSAGE = (
    "lock faults: open ESTALE 1, first rank 1 counter-0 op 0: "
    "open of lock-0.held raised ESTALE"
)
_STALLED_LOCK_MESSAGE = (
    "lock waits given up: 2, first rank 0 on lock-0.held, which did not change "
    "in 0.05 s; rank 1 also failed, io_error: "
    f"{_STALE_LOCK_MESSAGE}; 0 of 1 ops checked"
)
_UNLINK_LOCK_MESSAGE = "unlink of lock-0.held raised EACCES, so the lock file may stay"


def _rank1_release_finds_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    real_unlink = os.unlink
    unlinks = 0

    def replay_unlink(path: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal unlinks
        if _in_rank1(path, "lock-0.held"):
            unlinks += 1
            if unlinks == 1:
                real_unlink(path, *args, **kwargs)
                raise FileNotFoundError(
                    errno.ENOENT, "No such file or directory", str(path)
                )
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", replay_unlink)


def _rank1_shares_the_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    held = "lock-0.held"
    real_open, real_unlink = os.open, os.unlink
    made, twin, freed = threading.Event(), threading.Event(), threading.Event()

    def open_twin(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if flags & os.O_EXCL and _in_rank1(path, held) and not twin.is_set():
            assert made.wait(HANG_S), "rank 0 never took the lock"
            try:
                return real_open(path, flags, *args, **kwargs)
            except FileExistsError:
                fd = real_open(path, flags & ~os.O_EXCL, *args, **kwargs)
                twin.set()
                return fd
        if flags == os.O_RDWR and _in_rank1(path, "counter-0"):
            assert freed.wait(HANG_S), "rank 0 never released the lock"
        fd = real_open(path, flags, *args, **kwargs)
        if (
            flags & os.O_EXCL
            and threading.current_thread().name == "rank0"
            and str(path).endswith(held)
        ):
            made.set()
        return fd

    def unlink_after_twin(path: Any, *args: Any, **kwargs: Any) -> None:
        if threading.current_thread().name == "rank0" and str(path).endswith(held):
            assert twin.wait(HANG_S), "rank 1 never opened the lock file"
            real_unlink(path, *args, **kwargs)
            freed.set()
            return
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_twin)
    monkeypatch.setattr(os, "unlink", unlink_after_twin)


def _plant_rank1_stale_create(
    monkeypatch: pytest.MonkeyPatch, *, keep: bool
) -> threading.Event:
    real_open, failed = os.open, threading.Event()

    def stale_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if flags & os.O_EXCL and _in_rank1(path, "lock-0.held") and not failed.is_set():
            if keep:
                os.close(real_open(path, flags, *args, **kwargs))
            failed.set()
            raise OSError(errno.ESTALE, "Stale file handle", str(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", stale_open)
    return failed


def _rank1_create_stale_free(monkeypatch: pytest.MonkeyPatch) -> None:
    _plant_rank1_stale_create(monkeypatch, keep=False)


def _rank1_create_stale_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    failed = _plant_rank1_stale_create(monkeypatch, keep=True)
    _rank0_after(monkeypatch, failed)


def _rank1_gone_then_eacces(monkeypatch: pytest.MonkeyPatch) -> None:
    real_unlink = os.unlink
    unlinks = 0

    def replay_unlink(path: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal unlinks
        if _in_rank1(path, "lock-0.held"):
            unlinks += 1
            if unlinks == 2:
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            if unlinks == 1:
                real_unlink(path, *args, **kwargs)
                raise FileNotFoundError(
                    errno.ENOENT, "No such file or directory", str(path)
                )
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", replay_unlink)
    raised = threading.Event()
    increment = coord._increment_excl

    def signal_on_raise(*args: Any) -> tuple[int, coord._Step]:
        try:
            return increment(*args)
        except BaseException:
            if threading.current_thread().name == "rank1":
                raised.set()
            raise

    monkeypatch.setattr(coord, "_increment_excl", signal_on_raise)
    _rank0_after(monkeypatch, raised)


@pytest.mark.parametrize(
    ("plant", "ops_per_rank", "mount", "expected"),
    [
        pytest.param(
            None,
            3,
            "local",
            ([0, 0], "ok", None, 6, {}, (True, 6, 0, None, {})),
            id="healthy-local",
        ),
        pytest.param(
            None,
            3,
            "nfs",
            ([0, 0], "ok", None, 6, {}, (False, 6, 0, None, {})),
            id="healthy-nfs",
        ),
        pytest.param(
            _rank1_release_finds_gone,
            3,
            "local",
            (
                [4, 4],
                "failed",
                {
                    "kind": "verify_mismatch",
                    "rank": 1,
                    "message": f"excl_create violated 1 of 7, first {_GONE_LOCK_EXAMPLE}",
                    "capability": None,
                },
                6,
                {},
                (True, 7, 1, _GONE_LOCK_EXAMPLE, {}),
            ),
            id="replay-local",
        ),
        pytest.param(
            _rank1_release_finds_gone,
            3,
            "nfs",
            ([0, 0], "ok", None, 6, {}, (False, 7, 1, _GONE_LOCK_EXAMPLE, {})),
            id="replay-nfs",
        ),
        pytest.param(
            _rank1_shares_the_lock,
            1,
            "local",
            (
                [4, 4],
                "failed",
                {
                    "kind": "verify_mismatch",
                    "rank": 1,
                    "message": f"excl_create violated 1 of 3, first {_GONE_LOCK_EXAMPLE}",
                    "capability": None,
                },
                2,
                {},
                (True, 3, 1, _GONE_LOCK_EXAMPLE, {}),
            ),
            id="phantom-local",
        ),
        pytest.param(
            _rank1_shares_the_lock,
            1,
            "nfs",
            ([0, 0], "ok", None, 2, {}, (False, 3, 1, _GONE_LOCK_EXAMPLE, {})),
            id="phantom-nfs",
        ),
        pytest.param(
            _rank1_create_stale_free,
            3,
            "local",
            (
                [4, 4],
                "failed",
                {
                    "kind": "io_error",
                    "rank": 1,
                    "message": f"{_STALE_LOCK_MESSAGE}; 2 of 3 ops checked",
                    "capability": None,
                },
                5,
                {"ESTALE": 1},
                (True, 5, 0, None, {"open ESTALE": 1}),
            ),
            id="stale_free-local",
        ),
        pytest.param(
            _rank1_create_stale_free,
            3,
            "nfs",
            (
                [4, 4],
                "failed",
                {
                    "kind": "io_error",
                    "rank": 1,
                    "message": f"{_STALE_LOCK_MESSAGE}; 2 of 3 ops checked",
                    "capability": None,
                },
                5,
                {"ESTALE": 1},
                (False, 5, 0, None, {"open ESTALE": 1}),
            ),
            id="stale_free-nfs",
        ),
        pytest.param(
            _rank1_create_stale_kept,
            3,
            "local",
            (
                [4, 4],
                "failed",
                {
                    "kind": "scenario_error",
                    "rank": 0,
                    "message": _STALLED_LOCK_MESSAGE,
                    "capability": None,
                },
                0,
                {"ESTALE": 1},
                (True, 0, 0, None, {"open ESTALE": 1}),
            ),
            id="stale_kept-local",
        ),
        pytest.param(
            _rank1_create_stale_kept,
            3,
            "nfs",
            (
                [4, 4],
                "failed",
                {
                    "kind": "scenario_error",
                    "rank": 0,
                    "message": _STALLED_LOCK_MESSAGE,
                    "capability": None,
                },
                0,
                {"ESTALE": 1},
                (False, 0, 0, None, {"open ESTALE": 1}),
            ),
            id="stale_kept-nfs",
        ),
        pytest.param(
            _rank1_gone_then_eacces,
            3,
            "local",
            (
                [4, 4],
                "failed",
                {
                    "kind": "verify_mismatch",
                    "rank": 1,
                    "message": (
                        f"excl_create violated 1 of 1, first {_GONE_LOCK_EXAMPLE}; "
                        f"rank 1 also failed, io_error: {_UNLINK_LOCK_MESSAGE}"
                    ),
                    "capability": None,
                },
                None,
                None,
                (True, 1, 1, _GONE_LOCK_EXAMPLE, {}),
            ),
            id="gone_then_raise-local",
        ),
        pytest.param(
            _rank1_gone_then_eacces,
            3,
            "nfs",
            (
                [4, 4],
                "failed",
                {
                    "kind": "io_error",
                    "rank": 1,
                    "message": _UNLINK_LOCK_MESSAGE,
                    "capability": None,
                },
                None,
                None,
                (False, 1, 1, _GONE_LOCK_EXAMPLE, {}),
            ),
            id="gone_then_raise-nfs",
        ),
    ],
)
def test_excl_gone_lock_file_is_a_violation_and_a_stale_create_an_op_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: Callable[[pytest.MonkeyPatch], None] | None,
    ops_per_rank: int,
    mount: str,
    expected: tuple[object, ...],
) -> None:
    """A release that finds its own lock file gone counts one excl_create
    violation, which fails the run only where the mount promises excl_create,
    also when a later unlink of the rank fails. A create that raises ESTALE
    fails only its op, and a file it made stalls every later wait on it."""
    if plant is not None:
        plant(monkeypatch)
    params = {
        "lock_kind": "excl_file",
        "ops_per_rank": ops_per_rank,
        "duration_s": None,
        "timeout_s": 0.05,
    }
    probe = (
        posix.target_info
        if mount == "local"
        else _mounts(("nfs4", {"noac": ""}), ("nfs4", {"noac": ""}))
    )
    codes, record = run_ranks(
        "coord.lock", tmp_path, params, 2, monkeypatch, probe=probe
    )
    phases = record["phases"]
    assert len(phases) <= 1, record
    assert len(record["semantics"]) == 1, record
    [check] = record["semantics"]
    assert check["property"] == "excl_create", record
    assert (
        codes,
        record["status"],
        record["error"],
        phases[0]["ops"] if phases else None,
        phases[0]["errno_counts"] if phases else None,
        (
            check["promised"],
            check["checked"],
            check["violations"],
            check["example"],
            check["faults"],
        ),
    ) == expected, record


@pytest.mark.parametrize("close_eio", [False, True], ids=["healthy", "eio"])
def test_lock_sigterm_keeps_only_the_rank_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close_eio: bool
) -> None:
    """SIGTERM stops rank 1 as its first phase starts. Release closes its counter
    once. The record keeps only the rank loss even if the close fails."""
    closes = sigterm_rank1(
        monkeypatch,
        coord.LockScenario,
        lambda path, _: path.endswith("/counter-0"),
        close_eio,
    )
    params = {"duration_s": None, "ops_per_rank": 1}
    codes, record = run_ranks("coord.lock", tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"], record["teardown"], len(closes)) == (
        [4, 143],
        {"kind": "rank_lost", "message": "lost rank 1", "rank": 1, "capability": None},
        "failed",
        1,
    )


def test_excl_lock_file_no_rank_removes_fails_at_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A lock-0.held that no rank of the run made stops both ranks at their first
    # op. Each gives up after timeout_s, with no op, and verify records the check
    # before it fails the run.
    real = coord.LockScenario.setup

    def setup(self: coord.LockScenario, ctx: RunContext, p: coord.LockParams) -> None:
        real(self, ctx, p)
        if ctx.rank.rank == 0:
            (ctx.workdir / "lock-0.held").touch()

    monkeypatch.setattr(coord.LockScenario, "setup", setup)
    params = {"lock_kind": "excl_file", "duration_s": None, "timeout_s": 0.05}
    codes, record = run_ranks("coord.lock", tmp_path, params, 2, monkeypatch)
    [phase] = record["phases"]
    [check] = record["semantics"]
    assert (codes, record["error"], phase["ops"], check["checked"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": "lock waits given up: 2, first rank 0 on lock-0.held, which "
            "did not change in 0.05 s",
            "rank": 0,
            "capability": None,
        },
        0,
        0,
    )


def test_excl_wait_survives_failed_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Under contention a stat of the lock file can land between one holder's
    # unlink and the next holder's create, so it fails with ENOENT. Every stat
    # here does, while the file stays for 1.5 timeouts and then goes. The stats
    # failed for less than a timeout, so the rank waits on and takes it.
    held = tmp_path / "lock-0.held"
    held.touch()
    real_stat = os.stat

    def stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if os.fspath(path) == str(held):
            raise FileNotFoundError(errno.ENOENT, "planted", str(held))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)
    clock = FakeClock()

    def sleep(ns: int) -> None:
        clock.advance(1)
        if clock.now_ns() >= 15:
            held.unlink(missing_ok=True)

    why = coord._take_excl(str(held), 10, clock, sleep, lambda: None)
    assert (why, os.listdir(tmp_path)) == (None, ["lock-0.held"])


def test_excl_wait_ends_when_every_stat_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The lock file stays and every stat of it fails with ESTALE, so no reading
    # ever compares equal. The first reading comes 1 s into the wait, each try
    # after it stats again, and once every stat has failed for 1 s the wait
    # ends, 2 s in, as a wait on two equal readings would, naming the count and
    # the errno.
    held = tmp_path / "lock-0.held"
    held.touch()
    real_stat = os.stat

    def stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if os.fspath(path) == str(held):
            raise OSError(errno.ESTALE, "planted", str(held))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)
    clock = FakeClock()

    def sleep(ns: int) -> None:
        clock.advance(10**8)
        if clock.now_ns() > 10 * 10**9:
            raise AssertionError("the wait did not end")

    why = coord._take_excl(str(held), 10**9, clock, sleep, lambda: None)
    assert (why, clock.now_ns()) == (
        "met 11 failed stats of lock-0.held in a row over 1 s, the last with ESTALE",
        2 * 10**9,
    )


def test_excl_wait_restats_after_a_failed_stat(monkeypatch: pytest.MonkeyPatch) -> None:
    # A rank that keeps losing the race: each reading lands between two holders
    # and fails with ENOENT, and the stat at the next try finds the next holder's
    # file, a new inode. No two readings are equal and no stat fails for a whole
    # timeout, so the wait goes on for 20 timeouts, until the test stops it.
    files = itertools.count(1)
    calls = itertools.count()

    def state(path: str) -> tuple[int, int] | str:
        return "ENOENT" if next(calls) % 2 == 0 else (next(files), 0)

    monkeypatch.setattr(coord, "_file_state", state)
    clock = FakeClock()
    watch = coord.StallWatch("lock-0.held", 10, clock)
    for _ in range(200):
        assert not watch.stalled()
        clock.advance(1)


@pytest.mark.parametrize(
    ("fs_type", "options", "expected"),
    [
        pytest.param("nfs", {}, 60, id="defaults"),
        pytest.param("nfs4", {"acregmax": "120"}, 120, id="acregmax"),
        pytest.param("nfs", {"acregmax": "30", "acdirmax": "90"}, 90, id="acdirmax"),
        pytest.param("nfs", {"actimeo": "5"}, 5, id="actimeo"),
        pytest.param("nfs", {"noac": "", "acregmax": "0"}, 0, id="noac"),
        pytest.param("lustre", {}, None, id="lustre"),
        pytest.param("ext4", {}, None, id="local"),
    ],
)
def test_attr_cache_s(
    fs_type: str, options: dict[str, str], expected: int | None
) -> None:
    assert coord.attr_cache_s(fs_type, options) == expected


@pytest.mark.parametrize(
    ("scenario", "params", "mount", "message"),
    [
        pytest.param(
            "coord.lock",
            {"lock_kind": "excl_file", "timeout_s": 90},
            {"acregmax": "120"},
            "coord.lock needs timeout_s above the 120 s that an nfs mount of the "
            "job keeps attributes in its cache (acregmax, acdirmax), got 90",
            id="lock-acregmax",
        ),
        pytest.param(
            "coord.lock",
            {"lock_kind": "excl_file", "timeout_s": 60},
            {},
            "coord.lock needs timeout_s above the 60 s that an nfs mount of the "
            "job keeps attributes in its cache (acregmax, acdirmax), got 60",
            id="lock-default-cache",
        ),
        pytest.param("coord.lock", {"lock_kind": "excl_file"}, {}, None, id="lock"),
        pytest.param(
            "coord.lock",
            {"lock_kind": "fcntl", "timeout_s": 60},
            {"acregmax": "120"},
            None,
            id="lock-fcntl-waits-on-no-stat",
        ),
        pytest.param(
            "swarm.sqlite",
            {"timeout_s": 60},
            {},
            "swarm.sqlite needs timeout_s above the 60 s that an nfs mount of the "
            "job keeps attributes in its cache (acregmax, acdirmax), got 60",
            id="sqlite-default-cache",
        ),
        pytest.param(
            "swarm.sqlite", {}, {}, None, id="sqlite", marks=pytest.mark.integration
        ),
    ],
)
def test_wait_timeout_must_exceed_nfs_attr_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    mount: dict[str, str],
    message: str | None,
) -> None:
    """Its `sqlite` case runs a whole swarm.sqlite job and took 1.5 s or more in each
    of two local 2-CPU runs, so it runs with the integration tests."""
    # Two stats timeout_s apart can both come from an NFS client's attribute
    # cache, so a wait that read them could give up on a file peers change.
    # Setup refuses such a timeout_s before any op, from the mount options.

    def nfs(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(
            update={"fs_type": "nfs", "mount_options": mount}
        )

    small = {"ops_per_rank": 2} if scenario == "coord.lock" else {"txns_per_rank": 2}
    codes, record = run_ranks(
        scenario,
        tmp_path,
        {**params, **small, "duration_s": None},
        1,
        monkeypatch,
        probe=nfs,
    )
    if message is None:
        assert (codes, record["status"]) == ([0], "ok")
    else:
        assert (codes, record["error"]) == (
            [2],
            {
                "kind": "context_conflict",
                "message": message,
                "rank": 0,
                "capability": None,
            },
        )


def test_excl_wait_sleeps_between_creates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A rank that waits on lock-0.held gives up the CPU between its creates with
    # `time.sleep`, 100 us first and then twice the pause before, at most 1 ms, so
    # the wait leaves the cores to the holder. coord's `time` records each pause
    # in place of sleeping and removes the file at the 8th, so the rank then takes
    # it and makes its one op. The rank's clock moves 1 ms at each reading and by
    # the run's own sleeps, never with the host's time, so the 8 pauses pass in a
    # few readings, far inside a `timeout_s` of 1 s, however the host runs the
    # rank, and a wait that never reaches the 8th pause gives up after about 2,000
    # readings.
    real_setup = coord.LockScenario.setup
    held: list[Path] = []
    pauses: list[float] = []

    def setup(self: coord.LockScenario, ctx: RunContext, p: coord.LockParams) -> None:
        real_setup(self, ctx, p)
        held.append(ctx.workdir / "lock-0.held")
        held[-1].touch()

    def pause(seconds: float) -> None:
        pauses.append(seconds)
        if len(pauses) == 8:
            held[-1].unlink()

    monkeypatch.setattr(coord.LockScenario, "setup", setup)
    monkeypatch.setattr(coord, "time", SimpleNamespace(sleep=pause))
    params = {
        "lock_kind": "excl_file",
        "ops_per_rank": 1,
        "duration_s": None,
        "timeout_s": 1,
    }
    clock = TickingClock(step_ns=MS)
    codes, record = run_ranks(
        "coord.lock", tmp_path, params, 1, monkeypatch, sleep=clock.advance, clock=clock
    )
    assert (codes, record["phases"][0]["ops"]) == ([0], 1)
    assert pauses == [0.0001, 0.0002, 0.0004, 0.0008, 0.001, 0.001, 0.001, 0.001]


@pytest.mark.parametrize("foreign", [".nfs000123", "t0000000.r01"])
def test_claim_foreign_entry_fails_with_a_record(
    foreign: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A name in claimed/ that no rank's rename made, such as an NFS client's
    # silly-rename file, or a rank number with a leading zero, is no claim, so
    # verify judges the claims and then fails the run with the entry named, instead
    # of rank 0 raising alone.
    real = coord.ClaimScenario.setup

    def setup(self: coord.ClaimScenario, ctx: RunContext, p: coord.ClaimParams) -> None:
        real(self, ctx, p)
        if ctx.rank.rank == 0:
            (ctx.workdir / "claimed" / "s0" / foreign).touch()

    monkeypatch.setattr(coord.ClaimScenario, "setup", setup)
    codes, record = run_ranks(
        "coord.claim", tmp_path, {"tasks_per_rank": 5}, 2, monkeypatch
    )
    [check] = record["semantics"]
    assert (codes, record["error"], check["checked"], check["violations"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": f"verify: unexpected entries in claimed/: 1, first {foreign}",
            "rank": 0,
            "capability": None,
        },
        10,
        0,
    )


@pytest.mark.parametrize("listing", ["EIO", "EMFILE", "bug"])
@pytest.mark.parametrize("double", [True, False])
def test_claim_listing_failure_keeps_a_double_win(
    listing: str, double: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both ranks report winning task 0, and rank 0's listing of `claimed/`
    returns EIO, or raises out of descriptors or on a bug. The run fails with
    the double win, which the wins alone show, followed by the listing's error,
    and the check counts only that task, since no other claim was listed.
    Without the double win, the listing's error stays the run's
    `scenario_error`. The EIO's words count each of the 10 tasks, those that it
    left unchecked as skipped."""
    real_exchange, real_list = coord.ClaimScenario.exchange, faults.listed_names

    def exchange(
        self: coord.ClaimScenario, ctx: RunContext, p: coord.ClaimParams
    ) -> Any:
        if double and "t0000000" not in self._wins:
            self._wins.append("t0000000")
        return real_exchange(self, ctx, p)

    def listed_names(path: Any) -> Any:
        if "/claimed/" not in str(path):
            return real_list(path)
        if listing == "EIO":
            return [], Fault("listdir", "EIO", str(path))
        later_error(listing, str(path))

    monkeypatch.setattr(coord.ClaimScenario, "exchange", exchange)
    monkeypatch.setattr(coord, "listed_names", listed_names)
    codes, record = run_ranks(
        "coord.claim", tmp_path, {"tasks_per_rank": 5}, 2, monkeypatch
    )
    claimed = f"{tmp_path}/prism-{record['run_id']}/claimed/s0"
    tasks = "1 of 10" if double else "0 of 10"
    later = (
        f"verify faults: listdir EIO 1, first listdir of {claimed} raised EIO; 1 of "
        f"2 directories, {tasks} tasks checked"
        if listing == "EIO"
        else later_words(listing, claimed)
    )
    [check] = record["semantics"]
    witness = (
        f"rename_exclusive violated 1 of 1, first task {tmp_path}/prism-"
        f"{record['run_id']}/todo/s0/t0000000 won by ranks 0 and 1"
    )
    alone = later.removeprefix("also failed, scenario_error: ")
    after = later if listing == "EIO" else f"rank 0 {later}"
    error = record["error"]
    assert (
        codes,
        check["checked"],
        check["violations"],
        error["kind"],
        error["message"].startswith(f"{witness}; {after}" if double else alone),
    ) == (
        [4, 4],
        1 if double else 0,
        1 if double else 0,
        "verify_mismatch" if double else "scenario_error",
        True,
    )


def test_claim_listing_failure_judges_the_claims_it_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task claimed in the phase is put back in `todo/`, and rank 0's listing of
    `claimed/` returns every claimed file and then fails with EIO. The claim it
    returned still shows the task claimed and left open, so the run fails with
    that violation, the listing's error after it."""
    real_verify, real_list = coord.ClaimScenario.verify, faults.listed_names

    def verify(
        self: coord.ClaimScenario, ctx: RunContext, p: coord.ClaimParams
    ) -> None:
        if ctx.rank.rank == 0:
            first = min(os.listdir(ctx.workdir / "claimed" / "s0"))
            (ctx.workdir / "todo" / "s0" / first.split(".")[0]).touch()
        real_verify(self, ctx, p)

    def listed_names(path: Any) -> Any:
        names, fault = real_list(path)
        if "/claimed/" in str(path):
            return names, Fault("listdir", "EIO", str(path))
        return names, fault

    monkeypatch.setattr(coord.ClaimScenario, "verify", verify)
    monkeypatch.setattr(coord, "listed_names", listed_names)
    codes, record = run_ranks(
        "coord.claim", tmp_path, {"tasks_per_rank": 5}, 2, monkeypatch
    )
    claimed = f"{tmp_path}/prism-{record['run_id']}/claimed/s0"
    [check] = record["semantics"]
    message = record["error"]["message"]
    assert (codes, record["error"]["kind"], check["violations"]) == (
        [4, 4],
        "verify_mismatch",
        1,
    )
    assert message.startswith("rename_exclusive violated 1 of "), message
    assert f", and left in {tmp_path}/prism-{record['run_id']}/todo/s0" in message
    assert message.endswith(
        f"verify faults: listdir EIO 1, first listdir of {claimed} raised EIO; 1 of "
        "2 directories, 10 of 10 tasks checked"
    ), message


def test_claim_raised_listing_keeps_the_claims_listed_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over 2 shards, a task claimed in the phase is put back in `todo/s0/`, and
    rank 0's listing of `claimed/s1` raises out of descriptors. The claims of
    `claimed/s0`, listed before it, still show the task claimed and left open,
    so the run fails with that violation over the 5 tasks of `s0`, the listing's
    error after it."""
    real_verify, real_list = coord.ClaimScenario.verify, faults.listed_names
    planted: list[str] = []

    def verify(
        self: coord.ClaimScenario, ctx: RunContext, p: coord.ClaimParams
    ) -> None:
        if ctx.rank.rank == 0:
            planted.append(min(os.listdir(ctx.workdir / "claimed" / "s0")))
            (ctx.workdir / "todo" / "s0" / planted[0].split(".")[0]).touch()
        real_verify(self, ctx, p)

    def listed_names(path: Any) -> Any:
        if str(path).endswith("/claimed/s1"):
            later_error("EMFILE", str(path))
        return real_list(path)

    monkeypatch.setattr(coord.ClaimScenario, "verify", verify)
    monkeypatch.setattr(coord, "listed_names", listed_names)
    params = {"tasks_per_rank": 5, "shards": 2}
    codes, record = run_ranks("coord.claim", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    [claim] = planted
    task, rank = claim.split(".r")
    witness = (
        f"rename_exclusive violated 1 of 5, first task {w}/todo/s0/{task} claimed "
        f"by rank {rank}, as {w}/claimed/s0/{claim}, and left in {w}/todo/s0"
    )
    later = later_words("EMFILE", f"{w}/claimed/s1")
    [check] = record["semantics"]
    error = record["error"]
    assert (codes, error["kind"], error["rank"], check["checked"]) == (
        [4, 4],
        "verify_mismatch",
        0,
        5,
    )
    assert error["message"].startswith(f"{witness}; rank 0 {later}"), error["message"]


def test_claim_verify_counts_each_listing_after_a_raise_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over 2 shards, rank 0's listing of `todo/s1` returns its names and then
    fails with EIO, and its listing of `claimed/s0` raises out of descriptors.
    The run fails with the raise, and the EIO follows as rank 0's note with the 1
    directory it checked of all 4, `claimed/s0`, whose listing raised, and
    `claimed/s1` counted as skipped, and with each of the 10 tasks, whose claims
    no listing showed, counted as skipped."""
    real_list = faults.listed_names

    def listed_names(path: Any) -> Any:
        if str(path).endswith("/claimed/s0"):
            later_error("EMFILE", str(path))
        names, fault = real_list(path)
        if str(path).endswith("/todo/s1"):
            return names, Fault("listdir", "EIO", str(path))
        return names, fault

    monkeypatch.setattr(coord, "listed_names", listed_names)
    params = {"tasks_per_rank": 5, "shards": 2}
    codes, record = run_ranks("coord.claim", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4, 4],
        "scenario_error",
        (
            f"open of {w}/claimed/s0 {EMFILE_WORDS}; rank 0 also failed, "
            f"scenario_error: verify faults: listdir EIO 1, first listdir of "
            f"{w}/todo/s1 raised EIO; 1 of 4 directories, 0 of 10 tasks checked"
        ),
    )


@pytest.mark.parametrize(
    ("i", "name"),
    [
        (0, "t0000000.r1"),
        (9_999_999, "t9999999.r1"),
        (10_000_000, "t10000000.r1"),
        (99_999_999, "t99999999.r1"),
        (100_000_000, "t100000000.r1"),
    ],
)
def test_claim_name_of_every_width_is_a_claim(i: int, name: str) -> None:
    """Rank 1's claim of task i is a claim in a queue of i + 1 tasks over 2 ranks,
    and none in a queue of i tasks, also past the 7 digits that task names are
    padded to, so a queue of 10000001 tasks judges its last task."""
    claim = f"{task_name(i)}.r1"
    assert (claim, is_claim(claim, i + 1, 2), is_claim(claim, i, 2)) == (
        name,
        True,
        False,
    )


@pytest.mark.parametrize(
    "name",
    [
        "t00000000.r0",
        "t010000000.r0",
        "t000000.r0",
        "t0000000.r01",
        "t0000000.r2",
        "t0000000.r",
        "t.r0",
        "t0000000",
        "t0000000.r0.tmp",
        ".nfs000123",
    ],
)
def test_claim_name_no_rank_makes_is_no_claim(name: str) -> None:
    """A name that `task_name` and a rank number of a 2-rank run over 10000001 tasks
    never give, a task number padded wider than it needs, one under 7 digits, a
    rank number with a leading zero or out of range, or a name of another shape,
    is no claim."""
    assert is_claim(name, 10_000_001, 2) is False


@pytest.mark.parametrize(
    ("scenario", "params", "module", "seam"),
    [
        # The board's checks record as its reads are judged, and rank 0's judge
        # step then words the readers' stale reads.
        pytest.param(
            "swarm.board",
            {"placement": "same_node", "post_size": 64, "flushes": 2},
            swarm_board,
            "stale_read",
            id="board",
        ),
    ],
)
def test_rank0_verify_error_reaches_the_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, object],
    module: Any,
    seam: str,
) -> None:
    # Rank 0 raises while it judges, inside the agreement of verify, so the other
    # rank still meets it there and both end with rank 0's error.
    def judge(*args: object) -> None:
        raise RuntimeError("planted")

    monkeypatch.setattr(module, seam, judge)
    codes, record = run_ranks(scenario, tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"]) == (
        [4, 4],
        {"kind": "scenario_error", "message": "planted", "rank": 0, "capability": None},
    )


@pytest.mark.parametrize(
    ("scenario", "params", "checker"),
    [
        # Thread ranks share one process, whose fcntl locks do not exclude each
        # other, so the lock case takes a flock.
        pytest.param(
            "coord.lock",
            {"ops_per_rank": 2, "duration_s": None, "lock_kind": "flock"},
            "judge_lock",
            id="lock",
        ),
        pytest.param(
            "coord.append", {"records_per_rank": 2}, "check_append", id="append"
        ),
    ],
)
def test_a_raise_of_rank_0_while_it_judges_reaches_the_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, object],
    checker: str,
) -> None:
    """The pure checker raises where rank 0 judges, in its judge, or in its verify
    under `coord.append`, and both ranks end with the raise as rank 0's
    `scenario_error`."""

    def planted(*args: object, **kwargs: object) -> None:
        raise RuntimeError("planted")

    monkeypatch.setattr(coord, checker, planted)
    codes, record = run_ranks(scenario, tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"]) == (
        [4, 4],
        {"kind": "scenario_error", "message": "planted", "rank": 0, "capability": None},
    )


@pytest.mark.parametrize(
    ("scenario", "params", "attr"),
    [
        pytest.param(
            "coord.pingpong",
            {"rounds": 2, "pairing": "same_node"},
            "_final_ack",
            id="pingpong",
        ),
        pytest.param("coord.claim", {"tasks_per_rank": 2}, "check_claim", id="claim"),
    ],
)
def test_rank0_judgment_error_reaches_the_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, object],
    attr: str,
) -> None:
    """Rank 0 raises while its verify judges a read, and the other rank's verify
    returns, so both ranks end the run with rank 0's error."""

    def judge(*args: object) -> None:
        raise RuntimeError("planted")

    monkeypatch.setattr(coord, attr, judge)
    codes, record = run_ranks(scenario, tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"]) == (
        [4, 4],
        {"kind": "scenario_error", "message": "planted", "rank": 0, "capability": None},
    )


@pytest.mark.parametrize(
    ("cls", "params", "witnessed"),
    [
        pytest.param(
            coord.PingPongScenario,
            {"rounds": 2, "pairing": "same_node"},
            [("close_to_open", True, 4, 0)],
            id="pingpong",
        ),
        pytest.param(coord.ClaimScenario, {"tasks_per_rank": 2}, [], id="claim"),
    ],
)
def test_a_share_that_a_rank_failed_to_give_is_never_judged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cls: type[coord.PingPongScenario | coord.ClaimScenario],
    params: dict[str, object],
    witnessed: list[tuple[str, bool, int, int]],
) -> None:
    """Rank 1's exchange raises, so its share is missing on every rank. Without
    it, the initiator's final read of ack would be judged against round 0, and
    rank 0's judgment of the queue would take every task rank 1 won for a lost
    reply, so neither is judged, and the run ends with rank 1's error alone: the
    pair keeps each rank's 2 rounds of the phase, and the queue no judgment."""
    real = cls.exchange

    def exchange(self: Any, ctx: Any, p: Any) -> Any:
        if ctx.rank.rank == 1:
            raise RuntimeError("planted")
        return real(self, ctx, p)

    monkeypatch.setattr(cls, "exchange", exchange)
    codes, record = run_ranks(cls.name, tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"], _witnessed(record)) == (
        [4, 4],
        {"kind": "scenario_error", "message": "planted", "rank": 1, "capability": None},
        witnessed,
    )


_LOCK_RANK = """
import sys, time
from pathlib import Path
from prism_bench.runner import run_job
from prism_bench.scenarios import coord

rank, port, root = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
ready = root / "holder-ready"
retrying = root / "survivor-retrying"
take = coord._take_excl

def hold(fd, path, fsync, owner, hold):
    ready.touch()
    time.sleep(60)

def take_after_holder(held, timeout_ns, clock, sleep, check_alive):
    while not ready.exists():
        time.sleep(0.01)

    def sleep_and_say(ns):
        retrying.touch()
        sleep(ns)

    return take(held, timeout_ns, clock, sleep_and_say, check_alive)

if rank == 1:
    coord._increment = hold
else:
    coord._take_excl = take_after_holder
env = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": "2", "PRISM_LOCAL_RANK": str(rank),
       "PRISM_LOCAL_WORLD_SIZE": "2", "PRISM_RDZV": f"127.0.0.1:{port}"}
params = {"lock_kind": "excl_file", "ops_per_rank": 1}
sys.exit(run_job("coord.lock", str(root / "target"), params, root / "out", environ=env))
"""


@pytest.mark.integration
def test_killed_excl_lock_holder_ends_the_run_with_rank_lost(tmp_path: Path) -> None:
    """Rank 1 takes lock-0.held and is SIGKILLed before it unlinks it, once rank 0
    is retrying, so rank 0 keeps finding the file and learns of the loss only from
    its link to rank 1, between tries. It runs its two ranks as subprocesses, so
    it is an integration test."""
    (tmp_path / "target").mkdir()
    port = free_port()
    argv = [sys.executable, "-c", _LOCK_RANK, "", str(port), str(tmp_path)]
    ranks = [subprocess.Popen([*argv[:3], str(r), *argv[4:]]) for r in (0, 1)]
    try:
        deadline = time.monotonic() + HANG_S
        while not (tmp_path / "survivor-retrying").exists():
            assert time.monotonic() < deadline, "rank 0 never retried the lock"
            time.sleep(0.01)
        ranks[1].kill()
        code = ranks[0].wait(HANG_S)
    finally:
        for r in ranks:
            r.kill()
            r.wait()
    [path] = (tmp_path / "out").glob("*.json")
    assert (code, json.loads(path.read_text())["error"]) == (
        4,
        {"kind": "rank_lost", "message": "lost rank 1", "rank": 1, "capability": None},
    )


def _verify_mismatch(message: str, rank: int = 0) -> dict[str, object]:
    return {
        "kind": "verify_mismatch",
        "message": message,
        "rank": rank,
        "capability": None,
    }


def _round_two(real: Callable[..., int], path: str, view: memoryview) -> int:
    data = coord._stamped_round(2, len(view) - 1)
    view[: len(data)] = data
    return len(data)


def _held_by_rank_6(
    real: Callable[..., coord._Step],
    fd: int,
    path: str,
    fsync: bool,
    owner: int,
    hold: Callable[[], None] | None,
) -> coord._Step:
    os.pwrite(fd, coord.owner_mark(6, 0).to_bytes(8, "little"), 8)
    return real(fd, path, fsync, owner, hold)


def _left_marked(
    real: Callable[..., coord._Step],
    fd: int,
    path: str,
    fsync: bool,
    owner: int,
    hold: Callable[[], None] | None,
) -> coord._Step:
    pwrite = os.pwrite

    def keep_mark(f: int, data: bytes, offset: int) -> int:
        if (f, bytes(data), offset) == (fd, bytes(8), 8):
            return len(data)
        return pwrite(f, data, offset)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(os, "pwrite", keep_mark)
        return real(fd, path, fsync, owner, hold)


def _lost_under_rank_5s_mark(
    real: Callable[..., coord._Step],
    fd: int,
    path: str,
    fsync: bool,
    owner: int,
    hold: Callable[[], None] | None,
) -> coord._Step:
    os.pwrite(fd, coord.owner_mark(5, 0).to_bytes(8, "little"), 8)
    return coord._Step(0, 0)


def _marked_on_0_lost_on_1(
    real: Callable[..., coord._Step],
    fd: int,
    path: str,
    fsync: bool,
    owner: int,
    hold: Callable[[], None] | None,
) -> coord._Step:
    """Leave the op's mark in counter-0's owner slot, as `_left_marked` does, and
    lose the op's update of counter-1."""
    if path.endswith("counter-0"):
        return _left_marked(real, fd, path, fsync, owner, hold)
    return coord._Step(0, 0)


def _half_then_eio(
    real: Callable[..., int | Fault], fd: int, record: bytes, path: str
) -> int | Fault:
    os.write(fd, record[: len(record) // 2])
    return Fault("write", "EIO", path)


def _flip_middle(real: Callable[..., int], path: str, view: memoryview) -> int:
    got: int = real(path, view)
    view[len(view) // 2] ^= 0xFF
    return got


@pytest.mark.parametrize(
    ("scenario", "world", "params", "attr", "call", "fault", "message"),
    [
        # A dropped counter write stands in for the update a lock that fails to
        # exclude would lose, which a real no-op lock loses only by chance.
        *(
            pytest.param(
                "coord.lock",
                1,
                {"lock_kind": kind, "ops_per_rank": 5},
                "_increment",
                3,
                lambda real, fd, path, fsync, owner, hold: coord._Step(0, 0),
                f"{prop} violated 1 of 5, first <w>/counter-0 holds 4, expected 5",
                id=f"lock-{kind}-lost-update",
            )
            for kind, prop in coord.LOCK_PROPERTY.items()
        ),
        # A slot marked by rank 6 stands in for a second holder whose increment
        # did not interleave, which loses no update.
        *(
            pytest.param(
                "coord.lock",
                1,
                {"lock_kind": kind, "ops_per_rank": 5},
                "_increment",
                3,
                _held_by_rank_6,
                f"{prop} violated 1 of 5, first rank 0 took <w>/counter-0 while "
                "rank 6 held it",
                id=f"lock-{kind}-overlap",
            )
            for kind, prop in coord.LOCK_PROPERTY.items()
        ),
        # A holder that skips clearing its own mark stands in for one still holding
        # the lock, so the next op must find the mark the real _increment wrote.
        *(
            pytest.param(
                "coord.lock",
                1,
                {"lock_kind": kind, "ops_per_rank": 5},
                "_increment",
                3,
                _left_marked,
                f"{prop} violated 1 of 5, first rank 0 took <w>/counter-0 while "
                "rank 0 held it",
                id=f"lock-{kind}-own-mark",
            )
            for kind, prop in coord.LOCK_PROPERTY.items()
        ),
        # The last holder skips clearing its mark, so verify finds the slot marked.
        *(
            pytest.param(
                "coord.lock",
                1,
                {"lock_kind": kind, "ops_per_rank": 5},
                "_increment",
                5,
                _left_marked,
                f"{prop} violated 1 of 5, first <w>/counter-0 owner slot names "
                "rank 0 after the phase, want 0",
                id=f"lock-{kind}-marked-after-the-phase",
            )
            for kind, prop in coord.LOCK_PROPERTY.items()
        ),
        # The last op loses its update under a mark that rank 5 left, so verify
        # records a count out of range and a slot left on one counter, and the
        # example is the count, as check_lock orders them.
        pytest.param(
            "coord.lock",
            1,
            {"ops_per_rank": 4},
            "_increment",
            4,
            _lost_under_rank_5s_mark,
            "fcntl_exclusion violated 2 of 4, first <w>/counter-0 holds 3, expected 4",
            id="lock-fcntl-lost-update-and-left-slot",
        ),
        # Each of two counters loses one update, so verify records two counts out
        # of range, which the judge's tally leaves out.
        pytest.param(
            "coord.lock",
            1,
            {"lock_kind": "flock", "lock_files": 2, "ops_per_rank": 6},
            "_increment",
            frozenset({3, 4}),
            lambda real, fd, path, fsync, owner, hold: coord._Step(0, 0),
            "flock_exclusion violated 2 of 6, first <w>/counter-0 holds 2, expected 3",
            id="lock-flock-two-counters-lost-updates",
        ),
        # An op that finds rank 6's mark and loses its update: verify records the
        # count out of range, and the judge's tally keeps the overlap.
        pytest.param(
            "coord.lock",
            1,
            {"ops_per_rank": 5},
            "_increment",
            3,
            lambda real, fd, path, fsync, owner, hold: coord._Step(
                0, coord.owner_mark(6, 0)
            ),
            "fcntl_exclusion violated 2 of 5, first <w>/counter-0 holds 4, expected 5",
            id="lock-fcntl-lost-update-and-overlap",
        ),
        # Counter-0's last holder leaves its mark and counter-1's last update is
        # lost, so verify reads a slot left on counter-0 before a count out of
        # range on counter-1, and the example is the count, as check_lock orders
        # them, though the judge's tally keeps no violation of its own.
        pytest.param(
            "coord.lock",
            1,
            {"lock_files": 2, "ops_per_rank": 4},
            "_increment",
            frozenset({3, 4}),
            _marked_on_0_lost_on_1,
            "fcntl_exclusion violated 2 of 4, first <w>/counter-1 holds 1, expected 2",
            id="lock-fcntl-slot-left-before-a-lost-update",
        ),
        # The only update is lost under a mark that rank 5 left, so verify records
        # a count out of range and a slot left on one counter, two violations of
        # one update, and `checked` is those 2.
        pytest.param(
            "coord.lock",
            1,
            {"ops_per_rank": 1},
            "_increment",
            1,
            _lost_under_rank_5s_mark,
            "fcntl_exclusion violated 2 of 2, first <w>/counter-0 holds 0, expected 1",
            id="lock-fcntl-one-update-lost-under-a-left-slot",
        ),
        # The only record's write lands half the record, then raises EIO, so the
        # record is unsure and leaves no record to check, and the short chunk it
        # left is a violation that verify records as 1 checked.
        pytest.param(
            "coord.append",
            1,
            {"records_per_rank": 1, "record_size": 64},
            "_append_to",
            1,
            _half_then_eio,
            "append_atomic violated 1 of 1, first chunk 1 of <w>/log holds 32 of 64 "
            "bytes; rank 0 also failed, io_error: append faults: write EIO 1, first "
            "rank 0 record 0: write of <w>/log raised EIO; 0 of 1 records checked",
            id="append-unsure-record-left-a-short-chunk",
        ),
        pytest.param(
            "coord.append",
            1,
            {"records_per_rank": 3},
            "_append_record",
            2,
            lambda real, *args: real(*args) * 2,
            "append_atomic violated 1 of 3, first chunk 3 of <w>/log repeats record "
            "1 of rank 0",
            id="append-duplicate",
        ),
        pytest.param(
            "coord.append",
            1,
            {"records_per_rank": 3},
            "_append_record",
            2,
            lambda real, rank, seq, size: real(rank, seq, size)[: size // 2],
            "append_atomic violated 4 of 3, first chunk 2 of <w>/log fails its digest",
            id="append-torn",
        ),
    ],
)
def test_planted_fault_fails_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    world: int,
    params: dict[str, object],
    attr: str,
    call: int | frozenset[int],
    fault: Callable[..., Any],
    message: str,
) -> None:
    _plant(monkeypatch, attr, call, fault)
    codes, record = run_ranks(scenario, tmp_path, params, world, monkeypatch)
    message = message.replace("<w>", f"{tmp_path}/prism-{record['run_id']}")
    assert (codes, record["status"], record["error"]) == (
        [4] * world,
        "failed",
        _verify_mismatch(message),
    )


@pytest.mark.parametrize(
    ("fault", "words"),
    [
        pytest.param(_round_two, "data stamped 2 and 2", id="stale-read"),
        pytest.param(
            _flip_middle,
            "data stamped 3 and 3, body is not round 3's",
            id="torn-body",
        ),
    ],
)
def test_planted_pingpong_read_fails_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: Callable[..., Any],
    words: str,
) -> None:
    """The partner's read of round 3 holds round 2's data, or round 3's with a
    flipped body byte, which fails the run with the partner's `close_to_open`
    violation of the 14 judgments: each rank's 6 rounds and the 2 final reads."""
    _plant(monkeypatch, "read_into_and_close", 3, _paired(fault))
    params = {"rounds": 6, "pairing": "same_node"}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    message = f"close_to_open violated 1 of 14, first pair 0-1 round 3: flag 3, {words}"
    assert (codes, record["status"], record["error"]) == (
        [4, 4],
        "failed",
        _verify_mismatch(message, rank=1),
    )


def test_append_hazards_in_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = {"records_per_rank": 5}
    codes, record = run_ranks("coord.append", tmp_path, params, 1, monkeypatch)
    [phase] = record["phases"]
    counts: dict[str, object] = {"writers": 1, "appended": 5, "lost": 0, "torn": 0}
    counts |= {"duplicated": 0, "out_of_order": 0, "lost_share": 0.0}
    assert (codes, phase["hazards"]) == (
        [0],
        {
            "append": {
                **counts,
                "foreign": 0,
                "by_node": [{"node": 0, **counts}],
                "witness": {},
            },
            "lock_wait": None,
            "stale_read": None,
            "leftovers": None,
            "segments": None,
            "sqlite": None,
        },
    )


def test_pingpong_checked_counts_both_ranks_and_final_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = []
    for rounds in (1, 2):
        target = tmp_path / str(rounds)
        target.mkdir()
        codes, record = run_ranks(
            "coord.pingpong",
            target,
            {"rounds": rounds, "payload_size": 64, "pairing": "same_node"},
            2,
            monkeypatch,
        )
        [phase] = record["phases"]
        [check] = record["semantics"]
        assert (codes, phase["ops"], check["property"], check["violations"]) == (
            [0, 0],
            rounds,
            "close_to_open",
            0,
        )
        counts.append(check["checked"])
    assert counts == [4, 6]
    per_round = counts[1] - counts[0]
    final = counts[0] - per_round
    docs = ROOT / "docs/benchmarks"
    page = (ROOT / "src/prism_bench/scenarios/docs/coord.pingpong.md").read_text()
    assert "counts judgments from both ranks of each pair" in page
    assert "counts each pair's rounds that the partner read" not in page
    explainer = json.loads((docs / "figure/coord.pingpong/explain.json").read_text())
    [metric] = [
        m for m in explainer["metrics"] if m["name"] == "semantics[close_to_open]"
    ]
    assert "each rank of a pair counts its own judgments" in metric["formula"]
    assert "the distinct rounds whose data the partner read" not in metric["formula"]
    [row] = [
        r
        for r in explainer["at_32_nodes"]["rows"]
        if r["quantity"] == "close_to_open checked"
    ]
    assert (
        row["expression"]
        == f"128 pairs x (200 rounds x {per_round} ranks + {final} final rereads), with no faults or timeouts"
    )
    assert row["value"] == f"{128 * (200 * per_round + final):,}"
    for view in ("seq", "story"):
        spec = (docs / f"figures/{view}/spec/coord.pingpong.json").read_text()
        assert "checked counts both ranks' judgments, plus the final rereads" in spec
        assert "checked = rounds the partner read" not in spec


def test_append_node_counts_leave_out_foreign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def nfs(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(update={"fs_type": "nfs"})

    codes, record = run_ranks(
        "coord.append",
        tmp_path,
        {"records_per_rank": 5},
        4,
        monkeypatch,
        nodes=2,
        probe=nfs,
    )
    [phase] = record["phases"]
    append = phase["hazards"]["append"]
    counts = {
        "writers": 2,
        "appended": 10,
        "lost": 0,
        "torn": 0,
        "duplicated": 0,
        "out_of_order": 0,
        "lost_share": 0.0,
    }
    assert (codes, append) == (
        [0, 0, 0, 0],
        {
            **counts,
            "writers": 4,
            "appended": 20,
            "foreign": 0,
            "witness": {},
            "by_node": [{"node": 0, **counts}, {"node": 1, **counts}],
        },
    )
    metrics = (ROOT / "docs/metrics.md").read_text()
    assert "Per-node counts omit `foreign`." in metrics
    assert "`by_node` holds the same counts" not in metrics
    schema = json.loads((ROOT / "schemas/record.v2.json").read_text())
    assert "excludes foreign chunks" in schema["$defs"]["AppendNode"]["description"]


@pytest.mark.parametrize("stage", ["verify", "teardown"])
def test_append_hazards_survive_only_after_the_judge_records_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    real = getattr(coord.AppendScenario, stage)

    def fail(self: coord.AppendScenario, ctx: Any, params: Any) -> Any:
        result = real(self, ctx, params)
        if ctx.rank.rank == 1:
            raise RuntimeError(f"planted {stage} failure")
        return result

    monkeypatch.setattr(coord.AppendScenario, stage, fail)
    codes, record = run_ranks(
        "coord.append",
        tmp_path,
        {"records_per_rank": 5},
        2,
        monkeypatch,
    )
    [phase] = record["phases"]
    assert (codes, record["error"]["kind"], record["error"]["rank"], phase["ops"]) == (
        [4, 4],
        "scenario_error",
        1,
        10,
    )
    assert f"planted {stage} failure" in record["error"]["message"]
    if stage == "verify":
        assert phase["hazards"] is None
    else:
        append = phase["hazards"]["append"]
        assert (append["writers"], append["appended"], append["lost"]) == (2, 10, 0)
    metrics = (ROOT / "docs/metrics.md").read_text()
    assert (
        "The record keeps hazards that the judge recorded before a later failure."
        in metrics
    )
    assert "If a rank fails verify, the judge does not run" in metrics
    assert "the record keeps them when the run fails" not in metrics


@pytest.mark.parametrize("benchmark", ["coord.append", "coord.lock"])
@pytest.mark.parametrize("procs", [1, 2])
def test_coord_workers_fork_during_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, benchmark: str, procs: int
) -> None:
    log = tmp_path / "setup-order"
    cls = coord.AppendScenario if benchmark == "coord.append" else coord.LockScenario
    work = (
        {"records_per_rank": 2}
        if benchmark == "coord.append"
        else {
            "ops_per_rank": 2,
            "duration_s": None,
        }
    )
    setup = cls.setup
    start = workers.Workers.start

    def mark(word: str) -> None:
        with log.open("a") as stream:
            stream.write(word + "\n")

    def observed_setup(self: Any, ctx: Any, params: Any) -> None:
        mark("setup enter")
        setup(self, ctx, params)
        mark("setup exit")

    def observed_start(self: workers.Workers, *args: Any, **kwargs: Any) -> Any:
        result = start(self, *args, **kwargs)
        mark(f"{len(self.pids)} worker processes started")
        return result

    monkeypatch.setattr(cls, "setup", observed_setup)
    monkeypatch.setattr(workers.Workers, "start", observed_start)
    codes, record = run_ranks(
        benchmark,
        tmp_path,
        {**work, "procs_per_rank": procs},
        1,
        monkeypatch,
    )
    [phase] = record["phases"]
    assert (codes, record["error"], phase["ops"]) == ([0], None, 2)
    middle = ["2 worker processes started"] if procs == 2 else []
    assert log.read_text().splitlines() == ["setup enter", *middle, "setup exit"]
    page = ROOT / f"src/prism_bench/scenarios/docs/{benchmark}.md"
    explainer = ROOT / f"docs/benchmarks/figure/{benchmark}/explain.json"
    for words in (
        page.read_text(),
        explainer.read_text(),
        inspect.getsource(cls.Params),
    ):
        assert "during setup" in words
        assert "after setup" not in words
    assert workers.__doc__ is not None
    assert "after setup" not in workers.__doc__
    [workers_row] = [
        line
        for line in (ROOT / "AGENTS.md").read_text().splitlines()
        if line.startswith("| `src/prism_bench/scenarios/workers.py` |")
    ]
    assert "forked after setup" not in workers_row


def test_lock_sends_full_states_to_judge_after_counter_reread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = coord.LockScenario
    reread = scenario._read_counters
    judge = scenario.judge
    events: list[Any] = []

    def observed_reread(self: Any, ctx: Any, params: Any) -> Any:
        events.append(("reread", [[len(p) for p in rank] for rank in ctx.shared]))
        return reread(self, ctx, params)

    def observed_judge(ctx: Any, params: Any, docs: Any) -> None:
        events.append(
            (
                "judge",
                [
                    [(len(s["kept"]), bool(s["waits"])) for s in doc["states"]]
                    for doc in docs
                ],
            )
        )
        judge(ctx, params, docs)

    monkeypatch.setattr(scenario, "_read_counters", observed_reread)
    monkeypatch.setattr(scenario, "judge", staticmethod(observed_judge))
    # Each thread holds a distinct fd. flock, unlike lockf, excludes the other fd.
    codes, record = run_ranks(
        "coord.lock",
        tmp_path,
        {"lock_kind": "flock", "ops_per_rank": 2, "duration_s": None},
        2,
        monkeypatch,
    )
    assert (codes, record["error"]) == ([0, 0], None)
    [check] = record["semantics"]
    assert (check["property"], check["checked"], check["violations"]) == (
        "flock_exclusion",
        4,
        0,
    )
    assert events == [("reread", [[4], [4]]), ("judge", [[(8, True)], [(8, True)]])]
    spec = (ROOT / "docs/benchmarks/figures/seq/spec/coord.lock.json").read_text()
    assert "Before the reread, each rank shares completed and unsure updates" in spec
    assert "Rank 0 gets the full reports for judge after the reread" in spec
    assert (
        "the values it found in the owner slot, what its failed clears may have left"
        not in spec
    )


def test_append_planted_drop_counts_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every third write returns the record's length but writes nothing, so records
    2, 5, and 8 are lost, and the failed run still holds the counts."""
    real = coord._append_to
    calls = itertools.count(1)

    def drop(fd: int, record: bytes, path: str) -> int | Fault:
        return len(record) if next(calls) % 3 == 0 else real(fd, record, path)

    monkeypatch.setattr(coord, "_append_to", drop)
    params = {"records_per_rank": 9}
    codes, record = run_ranks("coord.append", tmp_path, params, 1, monkeypatch)
    log = f"{tmp_path}/prism-{record['run_id']}/log"
    append = record["phases"][0]["hazards"]["append"]
    assert (codes, record["error"]) == (
        [4],
        _verify_mismatch(
            f"append_atomic violated 3 of 9, first record 2 of rank 0 is missing "
            f"from {log}"
        ),
    )
    assert (append["lost"], append["witness"]) == (
        3,
        {"lost": f"record 2 of rank 0 on node 0 is missing from {log}"},
    )


def _raise_in(monkeypatch: pytest.MonkeyPatch, owner: object, name: str) -> str:
    """Make `owner.<name>` raise `RuntimeError("planted <name>")`, and return the
    words."""
    planted = f"planted {name}"

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(planted)

    monkeypatch.setattr(owner, name, broken)
    return planted


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        pytest.param(coord, "append_outcomes", id="append_outcomes"),
        pytest.param(RunContext, "record_hazards", id="record_hazards"),
    ],
)
@pytest.mark.parametrize("dropped", [True, False])
def test_append_violation_outranks_a_failed_aggregation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    name: str,
    dropped: bool,
) -> None:
    """On one rank, records lost from the log fail the run with the promised
    append_atomic violation even when the append aggregation raises, whose words
    follow it, and the aggregation alone fails the run with `scenario_error` and
    its own words."""
    planted = _raise_in(monkeypatch, owner, name)
    if dropped:
        real = coord._append_to
        calls = itertools.count(1)

        def drop(fd: int, record: bytes, path: str) -> int | Fault:
            return len(record) if next(calls) % 3 == 0 else real(fd, record, path)

        monkeypatch.setattr(coord, "_append_to", drop)
    params = {"records_per_rank": 9}
    codes, record = run_ranks("coord.append", tmp_path, params, 1, monkeypatch)
    log = f"{tmp_path}/prism-{record['run_id']}/log"
    error = {"kind": "scenario_error", "message": planted, "rank": 0}
    if dropped:
        error = _verify_mismatch(
            f"append_atomic violated 3 of 9, first record 2 of rank 0 is missing "
            f"from {log}; rank 0 also failed, scenario_error: {planted}"
        )
    assert (codes, record["error"]) == ([4], {"capability": None, **error})


def test_append_judges_its_records_once_the_log_fd_closes(tmp_path: Path) -> None:
    """The append phase's check counts the records that each write wrote whole only
    when the deferred close of the log's fd returns, after the phase's window, so
    the window holds no judgment of a healthy record."""
    scenario = coord.AppendScenario()
    ctx = RunContext(
        RankContext.resolve({}),
        LocalComm(),
        FakeClock(),
        lambda ns: None,
        tmp_path,
        "r",
    )
    ctx.workdir.mkdir()
    params = coord.AppendParams(records_per_rank=3, record_size=64)
    scenario.setup(ctx, params)
    (phase,) = scenario.phases(params)
    rec = Recorder(FakeClock(), rank=0, name=phase.name, kind=phase.kind, t0_ns=0)
    scenario._append(phase, ctx, rec)
    before = _counted(ctx.store)
    scenario._close_last()
    assert (before, _counted(ctx.store)) == (
        {},
        {(None, "judged", ""): (3, ""), (None, "read", "", "records"): (3, "")},
    )


@pytest.mark.integration
def test_append_procs_deal_each_rank_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each of 2 ranks forks 3 writers, which append 3, 3, and 2 of its 8
    records. It runs rank processes, so it is an integration test."""
    appended = Notes(tmp_path / "appended")
    real = coord.check_append

    def spy(*args: Any, **kwargs: Any) -> Tally:
        appended.add(list(args[1]))
        return real(*args, **kwargs)

    monkeypatch.setattr(coord, "check_append", spy)
    params = {"procs_per_rank": 3, "records_per_rank": 8}
    codes, record = run_ranks(
        "coord.append", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    [phase] = record["phases"]
    append = phase["hazards"]["append"]
    assert (codes, phase["ops"], [r["ops"] for r in phase["per_rank"]]) == (
        [0, 0],
        16,
        [8, 8],
    )
    assert appended.read() == [[3, 3, 2, 3, 3, 2]]
    assert all(type(r["start_lag_ns"]) is int for r in phase["per_rank"])
    assert (append["writers"], append["by_node"][0]["writers"]) == (6, 6)
    assert (append["appended"], append["lost"], append["torn"]) == (16, 0, 0)
    assert [(c["checked"], c["violations"]) for c in record["semantics"]] == [(16, 0)]


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["fcntl", "flock"])
def test_lock_procs_contend_as_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Each of 2 ranks forks 2 contenders that open the counters themselves, so the
    4 processes exclude each other. Contender w runs its own ops 0 to 4, op n on
    counter (w + n) mod 2, so even contenders make 3 and 2 increments of counters
    0 and 1, and odd ones 2 and 3.
    It runs rank processes, so it is an integration test."""
    uses = Notes(tmp_path / "uses")
    real = coord.LockScenario._keep_raw

    def spy(self: coord.LockScenario, ctx: RunContext) -> None:
        real(self, ctx)
        uses.add([state["kept"][0] for state in self._states])

    monkeypatch.setattr(coord.LockScenario, "_keep_raw", spy)
    params = {"lock_kind": kind, "procs_per_rank": 2, "ops_per_rank": 10}
    params |= {"duration_s": None, "lock_files": 2}
    codes, record = run_ranks(
        "coord.lock", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    [phase] = record["phases"]
    wait = phase["hazards"]["lock_wait"]
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r1-lock.json"
    docs = json.loads(raw.read_text())["contenders"]
    assert (codes, phase["ops"], wait["contenders"], wait["acquisitions"]) == (
        [0, 0],
        20,
        4,
        20,
    )
    assert [(c["checked"], c["violations"]) for c in record["semantics"]] == [(20, 0)]
    assert [(d["attempts"], d["increments"]) for d in docs] == [(5, 5), (5, 5)]
    assert uses.read() == [[[3, 2], [2, 3]], [[3, 2], [2, 3]]]


def _die_as_writer_1(monkeypatch: pytest.MonkeyPatch) -> None:
    real = coord._append_to

    def write(fd: int, record: bytes, path: str) -> int | Fault:
        if coord._STAMP.unpack_from(record)[0] == 1:
            os._exit(3)
        return real(fd, record, path)

    monkeypatch.setattr(coord, "_append_to", write)


_PINGPONG = {"rounds": 3, "payload_size": 64, "pairing": "same_node", "timeout_s": 10}


def _pingpong_arm(root: Path, arm: str, job_id: str) -> tuple[list[int], Path]:
    """Run a 2-rank `coord.pingpong` on `root` with `arm` planted, store its record
    under `job_id`, and return each rank's exit code and the record's path.
    `timeout` counts round 2's flag late after a real read, and `wrong_data`
    reads one flag with a ninth byte."""
    real_wait, real_mark = coord._await_round, coord._read_mark
    fired: set[str] = set()

    def wait(path: str, k: int, *args: Any) -> int | Fault | None:
        held = real_wait(path, k, *args)
        return None if arm == "timeout" and path.endswith("flag") and k == 2 else held

    def read_mark(path: str) -> tuple[bytes | Fault, Fault | None]:
        held, shut = real_mark(path)
        if isinstance(held, Fault) or arm != "wrong_data":
            return held, shut
        if path.endswith("flag") and path not in fired:
            fired.add(path)
            return held + b"x", shut
        return held, shut

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(coord, "_await_round", wait)
        mp.setattr(coord, "_read_mark", read_mark)
        codes, record = run_ranks("coord.pingpong", root, _PINGPONG, 2, mp)
    path = root / "record.json"
    path.write_text(json.dumps({**record, "job_id": job_id}))
    return codes, path


@pytest.mark.parametrize(
    ("arms", "code", "verdict", "results", "findings"),
    [
        pytest.param([("healthy", [0, 0], None)], 0, "pass", [], [], id="healthy"),
        pytest.param(
            [("timeout", [4, 4], "scenario_error")],
            5,
            "inconclusive",
            [
                ("records", "inconclusive", "run failed"),
                ("semantics", "inconclusive", "promised property inconclusive"),
            ],
            ["promise inconclusive"],
            id="timeout-only",
        ),
        pytest.param(
            [("wrong_data", [4, 4], "verify_mismatch")],
            5,
            "fail",
            [
                ("records", "inconclusive", "run failed"),
                ("semantics", "fail", "promised property violated"),
                ("verify", "fail", "verify mismatch"),
            ],
            ["promise broken", "verify mismatch"],
            id="wrong-data",
        ),
        pytest.param(
            [("timeout", [4, 4], "scenario_error"), ("healthy", [0, 0], None)],
            5,
            "inconclusive",
            [("semantics", "inconclusive", "promised property inconclusive")],
            ["promise inconclusive"],
            id="timeout-then-healthy",
        ),
    ],
)
def test_pingpong_timeout_only_leaves_the_plan_inconclusive(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arms: list[tuple[str, list[int], str | None]],
    code: int,
    verdict: str,
    results: list[tuple[str, str, str]],
    findings: list[str],
) -> None:
    """A promised check that only timed out proves no wrong data, so its run fails
    with `scenario_error` and the plan is inconclusive, while a flag read with a
    ninth byte fails with `verify_mismatch` and fails the plan. A later healthy
    attempt keeps the earlier timeout's inconclusive result."""
    plan = {
        "schema": "prism.plan/v1",
        "name": "timeout-control",
        "intent": "Check timeout classification",
        "targets": {"target": str(tmp_path)},
        "jobs": [
            {
                "name": "pingpong",
                "scenario": "coord.pingpong",
                "target": "target",
                "ranks": 2,
                "params": _PINGPONG,
            }
        ],
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    [planned] = expand(QualificationPlan.model_validate(plan))
    runs = []
    for i, (arm, codes, kind) in enumerate(arms):
        root = tmp_path / f"{i}-{arm}"
        root.mkdir()
        got, path = _pingpong_arm(root, arm, planned.spec.job_id)
        error = json.loads(path.read_text())["error"]
        assert (got, None if error is None else error["kind"]) == (codes, kind)
        runs.append(str(path))
    capsys.readouterr()
    out = tmp_path / "report"
    argv = ["report", *runs, "--plan", str(plan_path), "--out", str(out), "--json"]
    exit_code = main(argv)
    report = json.loads(capsys.readouterr().out)
    summary = json.loads((out / "summary.json").read_text())
    promise_kinds = {"promise broken", "promise inconclusive", "verify mismatch"}
    assert (
        exit_code,
        report["verdict"],
        [(c["metric"], c["verdict"], c["reason"]) for c in report["criteria"]],
        sorted(f["kind"] for f in summary["findings"] if f["kind"] in promise_kinds),
    ) == (code, verdict, results, findings)


def _die_as_contender_1(monkeypatch: pytest.MonkeyPatch) -> None:
    real = coord._increment

    def increment(fd: int, path: str, *rest: Any) -> coord._Step:
        if coord._rank_op(rest[1])[0] == 1:
            os._exit(3)
        return real(fd, path, *rest)

    monkeypatch.setattr(coord, "_increment", increment)


def _short_write_as_writer_1(monkeypatch: pytest.MonkeyPatch) -> None:
    real = coord._append_to

    def write(fd: int, record: bytes, path: str) -> int | Fault:
        return 1 if coord._STAMP.unpack_from(record)[0] == 1 else real(fd, record, path)

    monkeypatch.setattr(coord, "_append_to", write)


def _die_at_close(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(coord.AppendScenario, "_close_last", lambda self: os._exit(6))


def _die_in_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    real = coord.AppendScenario._write_as

    def write_as(self: coord.AppendScenario, *args: Any) -> None:
        if args[-1] == 1:
            os._exit(5)
        real(self, *args)

    monkeypatch.setattr(coord.AppendScenario, "_write_as", write_as)


def _fail_fork(monkeypatch: pytest.MonkeyPatch) -> None:
    def fork() -> int:
        raise OSError(errno.EAGAIN, "Resource temporarily unavailable")

    monkeypatch.setattr(os, "fork", fork)


def _fail_socketpair(monkeypatch: pytest.MonkeyPatch) -> None:
    def socketpair() -> tuple[socket.socket, socket.socket]:
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(socket, "socketpair", socketpair)


APPEND_PROCS = {"procs_per_rank": 2, "records_per_rank": 4}


@pytest.mark.parametrize(
    ("scenario", "params", "plant", "kind", "message", "forks"),
    [
        pytest.param(
            "coord.append",
            APPEND_PROCS,
            _die_as_writer_1,
            "rank_lost",
            r"writer 1 of rank 0 \(pid \d+\) died with exit 3 in phase append",
            2,
            id="writer-dies",
        ),
        pytest.param(
            "coord.lock",
            {"procs_per_rank": 2, "ops_per_rank": 4, "duration_s": None},
            _die_as_contender_1,
            "rank_lost",
            r"contender 1 of rank 0 \(pid \d+\) died with exit 3 in phase lock",
            2,
            id="contender-dies",
        ),
        pytest.param(
            "coord.append",
            APPEND_PROCS,
            _short_write_as_writer_1,
            "io_error",
            r"writer 1 of rank 0: append of 512 bytes to /.*/log wrote 1",
            2,
            id="writer-fails",
        ),
        pytest.param(
            "coord.append",
            APPEND_PROCS,
            _die_at_close,
            "rank_lost",
            r"writer 0 of rank 0 \(pid \d+\) died with exit 6 in phase append; also "
            r"failed, rank_lost: writer 1 of rank 0 \(pid \d+\) died with exit 6 "
            r"in phase append",
            2,
            id="writer-dies-after-the-phase",
        ),
        pytest.param(
            "coord.append",
            APPEND_PROCS,
            _die_in_setup,
            "rank_lost",
            r"writer 1 of rank 0 \(pid \d+\) died with exit 5 in setup",
            2,
            id="writer-dies-in-setup",
        ),
        pytest.param(
            "coord.append",
            APPEND_PROCS,
            _fail_fork,
            "io_error",
            r"fork of writer 0 of rank 0 failed: \[Errno 11\] Resource temporarily "
            "unavailable",
            0,
            id="fork-fails",
        ),
        pytest.param(
            "coord.append",
            APPEND_PROCS,
            _fail_socketpair,
            # An EMFILE is a client limit, which the runner reports as such.
            "scenario_error",
            r"socket of writer 0 of rank 0 failed: \[Errno 24\] Too many open files; "
            "EMFILE: the client ran out of file descriptors, a client limit and not a "
            "storage error; raise RLIMIT_NOFILE or fs.file-max",
            0,
            id="socketpair-fails",
        ),
    ],
)
def test_process_failure_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, object],
    plant: Callable[[pytest.MonkeyPatch], None],
    kind: str,
    message: str,
    forks: int,
    forked: list[int],
) -> None:
    plant(monkeypatch)
    codes, record = run_ranks(scenario, tmp_path, params, 1, monkeypatch)
    error = record["error"]
    assert (codes, record["status"], error["kind"], error["rank"]) == (
        [4],
        "failed",
        kind,
        0,
    )
    assert re.fullmatch(message, error["message"]), error["message"]
    assert len(forked) == forks
    for pid in forked:
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)


def test_contender_dead_before_its_report_keeps_no_partial_raw_doc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A contender that dies after phase `lock`, before it reports, fails the run
    with its death, kind `rank_lost`, and the rank keeps no raw doc of `lock`
    built from the other contender's report alone."""
    real = coord.LockScenario._state

    def state(self: coord.LockScenario) -> dict[str, Any]:
        if self._contender == 1:
            os._exit(6)
        return real(self)

    monkeypatch.setattr(coord.LockScenario, "_state", state)
    params = {"procs_per_rank": 2, "ops_per_rank": 4, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)

    assert (codes, record["error"]["kind"]) == ([4], "rank_lost"), record
    assert re.fullmatch(
        r"contender 1 of rank 0 \(pid \d+\) died with exit 6 in phase lock",
        record["error"]["message"],
    ), record["error"]
    assert list((tmp_path / "out").glob("*-coord/r0-lock.json")) == []


def _fault_writer_1(monkeypatch: pytest.MonkeyPatch) -> None:
    real = coord._append_to

    def write(fd: int, record: bytes, path: str) -> int | Fault:
        if coord._STAMP.unpack_from(record)[:2] == (1, 0):
            return Fault("write", "EIO", path)
        return real(fd, record, path)

    monkeypatch.setattr(coord, "_append_to", write)


def _fault_contender_1(monkeypatch: pytest.MonkeyPatch) -> None:
    real = coord._increment

    def increment(fd: int, path: str, *rest: Any) -> coord._Step:
        if rest[1] == owner_mark(1, 0):
            return coord._Step(0, None, Fault("pread", "EIO", path))
        return real(fd, path, *rest)

    monkeypatch.setattr(coord, "_increment", increment)


@pytest.mark.parametrize(
    ("scenario", "params", "plant", "message"),
    [
        pytest.param(
            "coord.append",
            APPEND_PROCS,
            _fault_writer_1,
            "append faults: write EIO 1, first rank 0 proc 1 record 0: write of "
            "<w>/log raised EIO; 3 of 4 records checked",
            id="append",
        ),
        pytest.param(
            "coord.lock",
            {"procs_per_rank": 2, "ops_per_rank": 4, "duration_s": None},
            _fault_contender_1,
            "lock faults: pread EIO 1, first rank 0 proc 1 counter-0 op 0: pread of "
            "<w>/counter-0 raised EIO; 3 of 4 ops checked",
            id="lock",
        ),
    ],
)
def test_process_fault_names_the_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, object],
    plant: Callable[[pytest.MonkeyPatch], None],
    message: str,
) -> None:
    plant(monkeypatch)
    codes, record = run_ranks(scenario, tmp_path, params, 1, monkeypatch)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "io_error",
            "message": message.replace("<w>", workdir),
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize("plant", [False, True], ids=["healthy", "close-eio"])
@pytest.mark.parametrize("lock_files", [1, 2])
def test_contender_counter_close_leaves_increments_unsure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plant: bool, lock_files: int
) -> None:
    """A failed close leaves unsure only that process's increments of that counter."""
    close, contend = os.close, coord.LockScenario._contend
    contender = -1

    def identify(
        self: coord.LockScenario, params: coord.LockParams, rank: int, k: int
    ) -> None:
        nonlocal contender
        contend(self, params, rank, k)
        contender = self._contender

    def close_counter(fd: int) -> None:
        path = os.readlink(f"/proc/self/fd/{fd}") if contender == 1 else ""
        close(fd)
        if path.endswith("/counter-0"):
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    if plant:
        monkeypatch.setattr(coord.LockScenario, "_contend", identify)
        monkeypatch.setattr(os, "close", close_counter)
    params = {
        "lock_kind": "flock",
        "procs_per_rank": 2,
        "ops_per_rank": 4,
        "duration_s": None,
        "lock_files": lock_files,
    }
    codes, record = run_ranks(
        "coord.lock", tmp_path, params, 1, monkeypatch, ranks=run_thread_ranks
    )
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    checked, increments, counts = {
        1: (2, [2, 0], "2 of 2 ops checked"),
        2: (3, [2, 1], "3 of 3 ops checked"),
    }[lock_files]
    error = {
        "kind": "io_error",
        "message": "lock faults: close EIO 1, first rank 0 proc 1 counter-0 close: "
        f"close of {workdir}/counter-0 raised EIO; {counts}",
        "rank": 0,
        "capability": None,
    }
    assert (codes, record["status"], record["error"]) == (
        ([4], "failed", error) if plant else ([0], "ok", None)
    )
    [check] = record["semantics"]
    assert (
        check["property"],
        check["checked"],
        check["violations"],
        check["faults"],
    ) == (
        "flock_exclusion",
        checked if plant else 4,
        0,
        {"close EIO": 1} if plant else {},
    )
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r0-lock.json"
    contenders = json.loads(raw.read_text())["contenders"]
    assert [c["increments"] for c in contenders] == (increments if plant else [2, 2])


@pytest.mark.parametrize("lost", [0, 1])
def test_contender_close_under_fsync_leaves_its_updates_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost: int
) -> None:
    """A failed close under fsync keeps the synced updates checked."""
    close, contend = os.close, coord.LockScenario._contend

    def close_counter(fd: int) -> None:
        path = os.readlink(f"/proc/self/fd/{fd}")
        close(fd)
        if path.endswith("/counter-0"):
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    def identify(
        self: coord.LockScenario, params: coord.LockParams, rank: int, k: int
    ) -> None:
        contend(self, params, rank, k)
        if self._contender == 1:
            monkeypatch.setattr(os, "close", close_counter)

    monkeypatch.setattr(coord.LockScenario, "_contend", identify)
    if lost:
        _before_lock_verify(monkeypatch, _lose_one)
    params = {
        "lock_kind": "flock",
        "procs_per_rank": 2,
        "ops_per_rank": 4,
        "duration_s": None,
        "durability": "fsync",
    }
    codes, record = run_ranks(
        "coord.lock", tmp_path, params, 1, monkeypatch, ranks=run_thread_ranks
    )
    w = f"{tmp_path}/prism-{record['run_id']}"
    faults = (
        "lock faults: close EIO 1, first rank 0 proc 1 counter-0 close: "
        f"close of {w}/counter-0 raised EIO; 4 of 4 ops checked"
    )
    missing = f"{w}/counter-0 holds 3, expected 4"
    kind, message, violations, example = {
        0: ("io_error", faults, 0, None),
        1: (
            "verify_mismatch",
            (
                f"flock_exclusion violated 1 of 4, first {missing}; "
                f"rank 0 also failed, io_error: {faults}"
            ),
            1,
            missing,
        ),
    }[lost]
    assert (codes, record["status"], record["error"]) == (
        [4],
        "failed",
        {"kind": kind, "message": message, "rank": 0, "capability": None},
    )
    [check] = record["semantics"]
    assert (
        check["property"],
        check["checked"],
        check["violations"],
        check["faults"],
        check["example"],
    ) == ("flock_exclusion", 4, violations, {"close EIO": 1}, example)
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r0-lock.json"
    contenders = json.loads(raw.read_text())["contenders"]
    assert [c["increments"] for c in contenders] == [2, 2]


@pytest.mark.parametrize(
    ("lost", "finds"),
    [
        pytest.param(0, False, id="no-lost-updates"),
        pytest.param(2, False, id="lost-updates"),
        pytest.param(0, True, id="finds"),
    ],
)
def test_contender_close_after_a_reopen_leaves_its_earlier_updates_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost: int, finds: bool
) -> None:
    """An earlier close that worked leaves its updates and finds counted."""
    increment = coord._increment
    failing = coord.owner_mark(1, 1)
    value = coord.owner_mark(0, 0)
    finders = {coord.owner_mark(1, 0), coord.owner_mark(1, 2)}

    def planted_increment(
        fd: int, path: str, fsync: bool, owner: int, hold: Callable[[], None] | None
    ) -> coord._Step:
        if owner == failing:
            return coord._Step(0, None, Fault("pread", "EIO", path))
        if finds:
            if owner == value:
                return coord._Step(
                    0,
                    None,
                    Fault("pwrite", "EIO", path),
                    left=coord._Kept(value, 0, owner, []),
                )
            if owner in finders:
                os.pwrite(fd, value.to_bytes(8, "little"), 8)
        return increment(fd, path, fsync, owner, hold)

    close, contend, verify = (
        os.close,
        coord.LockScenario._contend,
        coord.LockScenario.verify,
    )
    contender = -1
    closes = 0

    def identify(
        self: coord.LockScenario, params: coord.LockParams, rank: int, k: int
    ) -> None:
        nonlocal contender
        contend(self, params, rank, k)
        contender = self._contender

    def close_counter(fd: int) -> None:
        nonlocal closes
        path = os.readlink(f"/proc/self/fd/{fd}") if contender == 1 else ""
        close(fd)
        if path.endswith("/counter-0"):
            closes += 1
            if closes == 2:
                raise OSError(errno.EIO, os.strerror(errno.EIO))

    def planted_verify(
        self: coord.LockScenario, ctx: VerifyContext, params: coord.LockParams
    ) -> Json:
        if lost:
            fd = os.open(f"{ctx.workdir}/counter-0", os.O_RDWR)
            try:
                count = int.from_bytes(os.pread(fd, 8, 0), "little")
                os.pwrite(fd, (count - lost).to_bytes(8, "little"), 0)
            finally:
                os.close(fd)
        return verify(self, ctx, params)

    monkeypatch.setattr(coord, "_increment", planted_increment)
    monkeypatch.setattr(coord.LockScenario, "_contend", identify)
    monkeypatch.setattr(os, "close", close_counter)
    monkeypatch.setattr(coord.LockScenario, "verify", planted_verify)
    params = {
        "lock_kind": "flock",
        "procs_per_rank": 2,
        "ops_per_rank": 6,
        "duration_s": None,
    }
    codes, record = run_ranks(
        "coord.lock", tmp_path, params, 1, monkeypatch, ranks=run_thread_ranks
    )
    w = f"{tmp_path}/prism-{record['run_id']}"
    kind, message, check_values, example, increments = {
        (0, False): (
            "io_error",
            (
                "lock faults: close EIO 1, pread EIO 1, first rank 0 proc 1 counter-0 op 1: "
                f"pread of {w}/counter-0 raised EIO; 4 of 5 ops checked"
            ),
            (4, 0, {"close EIO": 1, "pread EIO": 1}),
            None,
            [3, 1],
        ),
        (2, False): (
            "verify_mismatch",
            (
                f"flock_exclusion violated 1 of 4, first {w}/counter-0 holds 3, "
                "expected 4 to 5; rank 0 also failed, io_error: lock faults: close EIO 1, "
                "pread EIO 1, first rank 0 proc 1 counter-0 op 1: "
                f"pread of {w}/counter-0 raised EIO; 4 of 5 ops checked"
            ),
            (4, 1, {"close EIO": 1, "pread EIO": 1}),
            f"{w}/counter-0 holds 3, expected 4 to 5",
            [3, 1],
        ),
        (0, True): (
            "io_error",
            (
                "lock faults: close EIO 1, pread EIO 1, pwrite EIO 1, "
                f"first rank 0 proc 0 counter-0 op 0: pwrite of {w}/counter-0 raised EIO; "
                "3 of 5 ops checked"
            ),
            (
                2,
                0,
                {"close EIO": 1, "pread EIO": 1, "pread RESIDUE": 2, "pwrite EIO": 1},
            ),
            None,
            [2, 1],
        ),
    }[(lost, finds)]
    assert (codes, record["status"], record["error"]) == (
        [4],
        "failed",
        {"kind": kind, "message": message, "rank": 0, "capability": None},
    )
    [check] = record["semantics"]
    assert check["property"] == "flock_exclusion"
    assert (check["checked"], check["violations"], check["faults"]) == check_values
    assert check["example"] == example
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r0-lock.json"
    contenders = json.loads(raw.read_text())["contenders"]
    assert [c["increments"] for c in contenders] == increments


@pytest.mark.parametrize(
    ("plant", "lock_files"),
    [
        pytest.param(True, 1, id="close-eio"),
        pytest.param(False, 1, id="healthy"),
        pytest.param(True, 2, id="other-counter"),
    ],
)
def test_contender_counter_close_leaves_unjudged_finds_out_of_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plant: bool, lock_files: int
) -> None:
    """A contender whose final close fails leaves its unjudged finds of that
    counter out of `checked` along with its increments.
    A failed close of one counter keeps the count of a find on another."""
    increment = coord._increment
    if lock_files == 2:
        value = coord.owner_mark(0, 1)
        finders = {coord.owner_mark(1, 0)}
    else:
        value = coord.owner_mark(0, 0)
        finders = {coord.owner_mark(1, 0), coord.owner_mark(1, 1)}

    def planted_increment(
        fd: int, path: str, fsync: bool, owner: int, hold: Callable[[], None] | None
    ) -> coord._Step:
        if owner == value:
            return coord._Step(
                0,
                None,
                Fault("pwrite", "EIO", path),
                left=coord._Kept(value, 0, owner, []),
            )
        if owner in finders:
            os.pwrite(fd, value.to_bytes(8, "little"), 8)
        return increment(fd, path, fsync, owner, hold)

    close, contend = os.close, coord.LockScenario._contend
    contender = -1

    def identify(
        self: coord.LockScenario, params: coord.LockParams, rank: int, k: int
    ) -> None:
        nonlocal contender
        contend(self, params, rank, k)
        contender = self._contender

    def close_counter(fd: int) -> None:
        path = os.readlink(f"/proc/self/fd/{fd}") if contender == 1 else ""
        close(fd)
        if path.endswith("/counter-0"):
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(coord, "_increment", planted_increment)
    if plant:
        monkeypatch.setattr(coord.LockScenario, "_contend", identify)
        monkeypatch.setattr(os, "close", close_counter)
    params = {
        "lock_kind": "flock",
        "procs_per_rank": 2,
        "ops_per_rank": 4,
        "duration_s": None,
        "lock_files": lock_files,
    }
    codes, record = run_ranks(
        "coord.lock", tmp_path, params, 1, monkeypatch, ranks=run_thread_ranks
    )
    [check] = record["semantics"]
    assert check["checked"] == 1
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    message, faults, increments = {
        (True, 1): (
            (
                "lock faults: close EIO 1, pwrite EIO 1, first rank 0 proc 0 counter-0 op 0: "
                f"pwrite of {workdir}/counter-0 raised EIO; 1 of 2 ops checked"
            ),
            {"close EIO": 1, "pread RESIDUE": 2, "pwrite EIO": 1},
            [1, 0],
        ),
        (False, 1): (
            (
                "lock faults: pwrite EIO 1, first rank 0 proc 0 counter-0 op 0: "
                f"pwrite of {workdir}/counter-0 raised EIO; 3 of 4 ops checked"
            ),
            {"pread RESIDUE": 2, "pwrite EIO": 1},
            [1, 2],
        ),
        (True, 2): (
            (
                "lock faults: close EIO 1, pwrite EIO 1, first rank 0 proc 0 counter-1 op 1: "
                f"pwrite of {workdir}/counter-1 raised EIO; 2 of 3 ops checked"
            ),
            {"close EIO": 1, "pread RESIDUE": 1, "pwrite EIO": 1},
            [1, 1],
        ),
    }[(plant, lock_files)]
    assert (codes, record["status"], record["error"]) == (
        [4],
        "failed",
        {"kind": "io_error", "message": message, "rank": 0, "capability": None},
    )
    assert (check["property"], check["violations"], check["faults"]) == (
        "flock_exclusion",
        0,
        faults,
    )
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r0-lock.json"
    contenders = json.loads(raw.read_text())["contenders"]
    assert [c["increments"] for c in contenders] == increments


@pytest.mark.parametrize(
    ("kind", "prop"), [("flock", "flock_exclusion"), ("excl_file", "excl_create")]
)
def test_lock_verify_takes_no_fcntl_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, prop: str
) -> None:
    # A lustre mount without the flock option fails fcntl locks with ENOSYS
    # (docs/posix-semantics.md), so verify reads each counter as the ops took it.
    def enosys(*args: object) -> None:
        raise OSError(errno.ENOSYS, "Function not implemented")

    monkeypatch.setattr(fcntl, "lockf", enosys)
    monkeypatch.setitem(coord._FD_LOCKS, "fcntl", enosys)
    params = {"lock_kind": kind, "ops_per_rank": 2}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    [check] = record["semantics"]
    assert (codes, check["property"], check["checked"], check["violations"]) == (
        [0],
        prop,
        2,
        0,
    )


def _before_lock_verify(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[Path], object]
) -> None:
    """Run `change` on counter-0 after the phase, before rank 0's verify reads it."""
    real = coord.LockScenario.verify

    def verify(self: coord.LockScenario, ctx: RunContext, params: Any) -> Any:
        if ctx.rank.rank == 0:
            change(ctx.workdir / "counter-0")
        return real(self, ctx, params)

    monkeypatch.setattr(coord.LockScenario, "verify", verify)


def _grow(path: Path) -> None:
    """Append 8 bytes to the counter file `path`."""
    with path.open("ab") as f:
        f.write(bytes(8))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param(
            lambda p: os.truncate(p, 8),
            "<w>/counter-0 holds 8 bytes, where the counter and its owner slot take 16",
            id="short",
        ),
        pytest.param(
            lambda p: os.truncate(p, 0),
            "<w>/counter-0 holds 0 bytes, where the counter and its owner slot take 16",
            id="empty",
        ),
        pytest.param(
            _grow,
            "<w>/counter-0 holds more than 16 bytes, where the counter and its "
            "owner slot take 16",
            id="long",
        ),
    ],
)
def test_lock_verify_rejects_a_damaged_counter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[Path], object],
    message: str,
) -> None:
    """Verify reads each counter again by path. One that lost or gained bytes
    after the phase fails the run naming it, after the check is recorded with the
    counter unread."""
    _before_lock_verify(monkeypatch, change)
    params = {"ops_per_rank": 5, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    message = message.replace("<w>", f"{tmp_path}/prism-{record['run_id']}")
    checks = [(s["checked"], s["violations"]) for s in record["semantics"]]
    assert (codes, record["error"], checks) == (
        [4],
        _verify_mismatch(message),
        [(0, 0)],
    )


@pytest.mark.parametrize(
    ("params", "closes", "message", "checked"),
    [
        pytest.param(
            {"ops_per_rank": 4},
            ("/counter-0",),
            "fcntl_exclusion violated 1 of 4, first <w>/counter-0 holds 3, expected 4; "
            "verify faults: close EIO 1, first verify counter-0: close of "
            "<w>/counter-0 raised EIO; 1 of 1 counters checked",
            4,
            id="one-counter",
        ),
        pytest.param(
            {"ops_per_rank": 4, "lock_files": 2},
            ("/counter-0",),
            "fcntl_exclusion violated 1 of 4, first <w>/counter-0 holds 1, expected 2; "
            "verify faults: close EIO 1, first verify counter-0: close of "
            "<w>/counter-0 raised EIO; 2 of 2 counters checked",
            4,
            id="two-counters",
        ),
        pytest.param(
            {"ops_per_rank": 5, "lock_files": 2, "lock_kind": "flock"},
            ("/counter-0", "/counter-1"),
            "flock_exclusion violated 1 of 5, first <w>/counter-0 holds 2, expected 3; "
            "verify faults: close EIO 2, first verify counter-0: close of "
            "<w>/counter-0 raised EIO; 2 of 2 counters checked",
            5,
            id="every-close",
        ),
    ],
)
def test_lock_verify_faults_count_each_counter_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, object],
    closes: tuple[str, ...],
    message: str,
    checked: int,
) -> None:
    """Op 3 loses its update of counter-0, and the close after rank 0's verify
    reads each counter that `closes` names fails with EIO. Verify's check of the
    lock's property records the count out of range, and its check of the counter
    bytes judges each counter read, so the storage error of verify counts each
    counter once."""
    _plant(
        monkeypatch,
        "_increment",
        3,
        lambda real, fd, path, fsync, owner, hold: coord._Step(0, 0),
    )
    real = coord._read_counter_file

    def read(path: str, lock: Any) -> Any:
        got, shut = real(path, lock)
        return got, Fault("close", "EIO", path) if path.endswith(closes) else shut

    monkeypatch.setattr(coord, "_read_counter_file", read)
    params = {**params, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    message = message.replace("<w>", f"{tmp_path}/prism-{record['run_id']}")
    checks = [(s["checked"], s["violations"]) for s in record["semantics"]]
    assert (codes, record["error"], checks) == (
        [4],
        _verify_mismatch(message),
        [(checked, 1)],
    )


def test_lock_verify_counts_a_missing_counter_as_a_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A counter whose name is gone after the phase is unread: the open's ENOENT
    shows no count, so the run fails with `scenario_error` naming the open, and
    the check is recorded with the counter unread. An open that races a rename
    or looks up a name the client briefly drops can also return ENOENT."""
    _before_lock_verify(monkeypatch, os.unlink)
    params = {"ops_per_rank": 5, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    counter = f"{tmp_path}/prism-{record['run_id']}/counter-0"
    checks = [(s["checked"], s["violations"]) for s in record["semantics"]]
    message = (
        f"verify faults: open ENOENT 1, first verify counter-0: open of {counter} "
        "raised ENOENT; 0 of 1 counters checked"
    )
    assert (codes, record["error"], checks) == (
        [4],
        {"kind": "scenario_error", "message": message, "rank": 0, "capability": None},
        [(0, 0)],
    )


def test_lock_verify_keeps_the_storage_errors_after_a_short_counter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A short counter fails the run with verify_mismatch, whose message ends with
    the storage error the phase met."""

    def fault(real: Callable[..., coord._Step], fd: int, path: str, *rest: Any) -> Any:
        return coord._Step(0, None, Fault("pread", "EIO", path))

    _plant(monkeypatch, "_increment", 2, fault)
    _before_lock_verify(monkeypatch, lambda p: os.truncate(p, 8))
    params = {"ops_per_rank": 5, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    assert (codes, record["error"]) == (
        [4],
        _verify_mismatch(
            f"{w}/counter-0 holds 8 bytes, where the counter and its owner slot "
            "take 16; rank 0 also failed, io_error: "
            f"lock faults: pread EIO 1, first rank 0 counter-0 op 1: pread of "
            f"{w}/counter-0 raised EIO; 4 of 5 ops checked"
        ),
    )


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        pytest.param(coord, "lock_wait", id="lock_wait"),
        pytest.param(RunContext, "record_hazards", id="record_hazards"),
    ],
)
@pytest.mark.parametrize("damaged", [True, False])
def test_lock_damaged_counter_outranks_a_failed_aggregation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    name: str,
    damaged: bool,
) -> None:
    """On one rank, a short counter fails the run with `verify_mismatch` even when
    the lock_wait aggregation raises, whose words follow it, and the aggregation
    alone fails the run with `scenario_error` and its own words."""
    planted = _raise_in(monkeypatch, owner, name)
    if damaged:
        _before_lock_verify(monkeypatch, lambda p: os.truncate(p, 8))
    params = {"ops_per_rank": 5, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    error = {"kind": "scenario_error", "message": planted, "rank": 0}
    if damaged:
        error = _verify_mismatch(
            f"{w}/counter-0 holds 8 bytes, where the counter and its owner slot "
            f"take 16; rank 0 also failed, scenario_error: {planted}"
        )
    assert (codes, record["error"]) == ([4], {"capability": None, **error})


def _lose_one(path: Path) -> None:
    """Lower the count that the counter file `path` holds by 1, as a lost update
    leaves it."""
    data = bytearray(path.read_bytes())
    data[:8] = (int.from_bytes(data[:8], "little") - 1).to_bytes(8, "little")
    path.write_bytes(data)


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize("lost", [True, False])
def test_lock_counter_read_raise_keeps_an_earlier_lost_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost: bool, kind: str
) -> None:
    """Counter-0 short of an update and a verify read of counter-1 that raises,
    out of descriptors, EIO, or a bug, fail the run with the lost update, followed
    by the raise, since rank 0 judges each counter as it reads it, from every
    rank's increments that `exchange` gave it. The violation counts the one
    counter judged, since no judge ran. The raise alone keeps its
    `scenario_error`."""
    if lost:
        _before_lock_verify(monkeypatch, _lose_one)
    real = coord._read_counter_file

    def read_counter(path: str, lock: Any) -> Any:
        if path.endswith("/counter-1"):
            later_error(kind, path)
        return real(path, lock)

    monkeypatch.setattr(coord, "_read_counter_file", read_counter)
    params = {"lock_files": 2, "ops_per_rank": 4, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    witness = (
        f"fcntl_exclusion violated 1 of 1, first {w}/counter-0 holds 1, expected 2"
    )
    later = later_words(kind, f"{w}/counter-1")
    if lost:
        later = f"rank 0 {later}"
    assert (codes, *_kept(record, witness if lost else None, later)) == (
        [4],
        "verify_mismatch" if lost else "scenario_error",
        0,
        True,
    )


def _mark_slot(path: Path) -> None:
    """Leave rank 5's mark of its op 0 in the owner slot of the counter file `path`,
    as a holder that never cleared it would."""
    data = bytearray(path.read_bytes())
    data[8:16] = coord.owner_mark(5, 0).to_bytes(8, "little")
    path.write_bytes(data)


@pytest.mark.parametrize("kind", LATER)
def test_lock_counter_read_raise_keeps_an_earlier_marked_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Counter-0's owner slot still holds a mark after the phase, and verify's read
    of counter-1 raises, out of descriptors, EIO, or a bug. The run fails with the
    marked slot, followed by the raise, since rank 0 judges each slot as it reads
    it. The violation counts the one slot judged, since no judge ran."""
    _before_lock_verify(monkeypatch, _mark_slot)
    real = coord._read_counter_file

    def read_counter(path: str, lock: Any) -> Any:
        if path.endswith("/counter-1"):
            later_error(kind, path)
        return real(path, lock)

    monkeypatch.setattr(coord, "_read_counter_file", read_counter)
    params = {"lock_files": 2, "ops_per_rank": 4, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    witness = (
        f"fcntl_exclusion violated 1 of 1, first {w}/counter-0 owner slot names "
        "rank 5 after the phase, want 0"
    )
    later = f"rank 0 {later_words(kind, f'{w}/counter-1')}"
    assert (codes, *_kept(record, witness, later)) == ([4], "verify_mismatch", 0, True)


def test_lock_counter_read_raise_counts_each_later_counter_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of 3 counters, verify's read of counter-0 meets EIO and its read of
    counter-1 runs out of descriptors. The run fails with the raise, followed by
    the EIO as a storage error of verify, which counts counter-0 unread and
    counter-1 and counter-2 as skipped."""
    real = coord._read_counter_file

    def read_counter(path: str, lock: Any) -> Any:
        if path.endswith("/counter-0"):
            return Fault("read", "EIO", path), None
        if path.endswith("/counter-1"):
            later_error("EMFILE", path)
        return real(path, lock)

    monkeypatch.setattr(coord, "_read_counter_file", read_counter)
    params = {"lock_files": 3, "ops_per_rank": 4, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "scenario_error",
            "message": (
                f"open of {w}/counter-1 {EMFILE_WORDS}; rank 0 also failed, "
                "scenario_error: verify faults: read EIO 1, first verify counter-0: "
                f"read of {w}/counter-0 raised EIO; 0 of 3 counters checked"
            ),
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize("overlap", [True, False])
def test_lock_first_counter_raise_leaves_an_overlap_unjudged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overlap: bool, kind: str
) -> None:
    """Op 2 finds rank 6's mark in the owner slot, and verify's read of the only
    counter raises, out of descriptors, EIO, or a bug. Only rank 0's judge tells
    an overlap from what a failed clear left, from every rank's doc, so with rank
    0's verify failed no judge runs: the run fails with the raise's
    `scenario_error` alone, with the find unjudged and no check recorded, as a
    failed phase leaves it."""
    real_increment = coord._increment
    calls = itertools.count(1)

    def planted(
        fd: int, path: str, fsync: bool, owner: int, hold: Callable[[], None] | None
    ) -> coord._Step:
        if next(calls) == 2 and overlap:
            return _held_by_rank_6(real_increment, fd, path, fsync, owner, hold)
        return real_increment(fd, path, fsync, owner, hold)

    def read_counter(path: str, lock: Any) -> Any:
        later_error(kind, path)

    monkeypatch.setattr(coord, "_increment", planted)
    monkeypatch.setattr(coord, "_read_counter_file", read_counter)
    params = {"ops_per_rank": 3, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    counter = f"{tmp_path}/prism-{record['run_id']}/counter-0"
    assert (
        codes,
        *_kept(record, None, later_words(kind, counter)),
        record["semantics"],
    ) == ([4], "scenario_error", 0, True, [])


def test_lock_verify_accepts_an_untouched_counter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With one op on two counters, no op reaches counter-1, which setup created
    empty, so verify reads it as counter 0 with a clear slot."""
    params = {"lock_files": 2, "ops_per_rank": 1, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    checks = [(s["checked"], s["violations"]) for s in record["semantics"]]
    assert (codes, checks) == ([0], [(1, 0)])


def test_lock_verify_leaves_out_a_mark_whose_clear_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last op's clear of the owner slot, and its second try, fail, so verify
    finds that op's mark, which no other holder left. The run fails with the
    storage error and no violation."""
    real = os.pwrite
    clears = itertools.count(1)

    def pwrite(fd: int, data: bytes, offset: int) -> int:
        if (bytes(data), offset) == (bytes(8), 8) and next(clears) >= 5:
            raise OSError(errno.EIO, "Input/output error")
        return real(fd, data, offset)

    monkeypatch.setattr(os, "pwrite", pwrite)
    params = {"ops_per_rank": 5, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    checks = [(s["checked"], s["violations"]) for s in record["semantics"]]
    assert (codes, checks, record["error"]) == (
        [4],
        [(5, 0)],
        {
            "kind": "io_error",
            "message": "lock faults: pwrite EIO 1, first rank 0 counter-0 op 4: "
            f"pwrite of {w}/counter-0 raised EIO; 5 of 5 ops checked",
            "rank": 0,
            "capability": None,
        },
    )


def test_lock_verify_leaves_out_a_mark_whose_clear_and_read_back_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last op's clear of the owner slot, its second try, and the read back
    of the slot all fail, so the op knows only the bytes it wrote, and verify
    finds that op's mark, which no other holder left. The run fails with the
    storage error and no violation."""
    real_pwrite, real_pread = os.pwrite, os.pread
    clears = itertools.count(1)
    failing = False

    def pwrite(fd: int, data: bytes, offset: int) -> int:
        nonlocal failing
        if (bytes(data), offset) == (bytes(8), 8) and next(clears) >= 5:
            failing = True
            raise OSError(errno.EIO, "Input/output error")
        return real_pwrite(fd, data, offset)

    def pread(fd: int, n: int, offset: int) -> bytes:
        if failing and (n, offset) == (8, 8):
            raise OSError(errno.EIO, "Input/output error")
        return real_pread(fd, n, offset)

    monkeypatch.setattr(os, "pwrite", pwrite)
    monkeypatch.setattr(os, "pread", pread)
    params = {"ops_per_rank": 5, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    checks = [(s["checked"], s["violations"]) for s in record["semantics"]]
    assert (codes, checks, record["error"]["kind"]) == ([4], [(5, 0)], "io_error")


S, MS = 10**9, 10**6


def _tally(*ops: tuple[int, int, int]) -> WaitTally:
    """Return a tally of ops on counter-0, each `(start_ns, wait_ns, hold_ns)`."""
    tally = WaitTally()
    for op in ops:
        tally.add(*op, "counter-0")
    return tally


def test_wait_tally_doc() -> None:
    assert _tally((999 * MS, 11 * S, MS), (12 * S, 2 * MS, MS)).doc() == {
        "acquisitions": 2,
        "window_ns": 12_003_000_000,
        "wait_sum_ns": 11_002_000_000,
        "hold_sum_ns": 2_000_000,
        "wait_max_ns": 11 * S,
        "wait_max_at_ns": 999 * MS,
        "wait_max_on": "counter-0",
        "hold_max_ns": MS,
        "waits_over_1s": 1,
        "waits_over_10s": 1,
        "wait": {"scheme": "log2-linear-32", "counts": {541: 1, 936: 1}},
        "hold": {"scheme": "log2-linear-32", "counts": {509: 2}},
    }
    assert WaitTally().doc()["wait_max_at_ns"] is None
    edges = _tally((0, S, MS), (2 * S, 10 * S, MS)).doc()
    assert (edges["waits_over_1s"], edges["waits_over_10s"]) == (1, 0)


def test_lock_wait_known_answer() -> None:
    """Rank 0 waits 4 s once in a 10 s window, rank 1 never long, rank 2 waits
    11 s for its one op in a 12 s window, so it alone is starved, and rank 3
    never took the lock, so it is no contender. The docs cross the hub as JSON."""
    starts = [0, S, 2 * S, 3 * S, 7_100 * MS, 7_500 * MS, 8 * S, 8_500 * MS, 9 * S]
    waits = [MS] * 3 + [4 * S] + [MS] * 5
    rank0 = _tally(*[(t, w, MS) for t, w in zip(starts, waits)], (9_998 * MS, MS, MS))
    rank1 = _tally(*[(k * S, 2 * MS, MS) for k in range(9)], (9_997 * MS, 2 * MS, MS))
    rank2 = _tally((999 * MS, 11 * S, MS))
    docs = json.loads(json.dumps([t.doc() for t in (rank0, rank1, rank2, WaitTally())]))
    got = lock_wait("fcntl lock of counter-0", docs)
    assert got.model_dump() == {
        "lock": "fcntl lock of counter-0",
        "contenders": 3,
        "acquisitions": 21,
        "wait_p50_ns": 2_031_615,
        "wait_p99_ns": None,
        "wait_p999_ns": None,
        "wait_max_ns": 11 * S,
        "waits_over_1s": 2,
        "waits_over_10s": 1,
        "hold_p50_ns": 1_015_807,
        "hold_p99_ns": None,
        "hold_max_ns": MS,
        "wait_share": 0.9986046511627907,
        "jain_fairness": 0.7208765859284891,
        "starved": 1,
        "witness": "rank 2 waited 11.0 s for the lock of counter-0, 999 ms into the "
        "phase; it took the lock 1 time in a 12.0 s window",
    }
    assert lock_wait("x", docs, 2).witness == (
        "rank 1 proc 0 waited 11.0 s for the lock of counter-0, 999 ms into the "
        "phase; it took the lock 1 time in a 12.0 s window"
    )
    assert lock_wait("x", docs[:1]).jain_fairness is None
    none = lock_wait("x", docs[3:])
    assert (none.contenders, none.wait_max_ns, none.wait_share, none.witness) == (
        0,
        0,
        None,
        None,
    )


@pytest.mark.parametrize(
    ("op", "starved"), [((0, 5 * S, 5 * S), 1), ((0, 5 * S - 1, 5 * S + 1), 0)]
)
def test_lock_wait_starved_from_half_the_window(
    op: tuple[int, int, int], starved: int
) -> None:
    assert lock_wait("x", [_tally(op).doc()]).starved == starved


@pytest.mark.parametrize(
    ("ops", "p99", "p999"),
    [(99, None, None), (100, 1, None), (999, 1, None), (1000, 1, 1)],
)
def test_lock_wait_quantile_floors(ops: int, p99: int | None, p999: int | None) -> None:
    got = lock_wait("x", [_tally(*[(0, 1, 1)] * ops).doc()])
    assert (got.wait_p99_ns, got.wait_p999_ns) == (p99, p999)


def test_hold_follows_the_fsync_and_keeps_the_slot_marked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = str(tmp_path / "counter-0")
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    seen: list[object] = []
    monkeypatch.setattr(os, "fsync", lambda f: seen.append("fsync"))
    try:
        coord._increment(fd, path, True, 7, lambda: seen.append(os.pread(fd, 16, 0)))
        after = os.pread(fd, 16, 0)
    finally:
        os.close(fd)
    assert seen == ["fsync", (1).to_bytes(8, "little") + (7).to_bytes(8, "little")]
    assert after == (1).to_bytes(8, "little") + bytes(8)


@pytest.mark.parametrize(("hold_ms", "holds"), [(0, False), (1, True)])
def test_hold_ms_passes_a_hold_only_when_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hold_ms: int, holds: bool
) -> None:
    seen: list[object] = []

    def record(real: Callable[..., Any], *args: Any) -> Any:
        seen.append(args[-1])
        return real(*args)

    _plant(monkeypatch, "_increment", 1, record)
    params = {"ops_per_rank": 1, "duration_s": None, "hold_ms": hold_ms}
    codes, _ = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    assert (codes, seen[0] is None, callable(seen[0])) == ([0], not holds, holds)


def test_lock_wait_kept_when_a_lost_update_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _plant(
        monkeypatch,
        "_increment",
        3,
        lambda real, fd, path, fsync, owner, hold: coord._Step(0, 0),
    )
    params = {"ops_per_rank": 5, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    got = record["phases"][0]["hazards"]["lock_wait"]
    assert (codes, record["error"]["kind"], got["acquisitions"]) == (
        [4],
        "verify_mismatch",
        5,
    )


def test_lock_waits_and_holds_split_each_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each reading of the clock moves it 1 ns and a sleep moves it as far as it
    sleeps, so each op reads 1 ns of wait and its 2 ms hold plus 1 ns, which sum
    to its latency."""
    params = {"ops_per_rank": 3, "duration_s": None, "hold_ms": 2}
    codes, record = run_ranks(
        "coord.lock", tmp_path, params, 1, monkeypatch, own_clock=TickingClock
    )
    [phase] = record["phases"]
    assert (codes, phase["latency"]["min_ns"], phase["latency"]["max_ns"]) == (
        [0],
        2_000_002,
        2_000_002,
    )
    assert phase["hazards"]["lock_wait"] == {
        "lock": "fcntl lock of counter-0",
        "contenders": 1,
        "acquisitions": 3,
        "wait_p50_ns": 1,
        "wait_p99_ns": None,
        "wait_p999_ns": None,
        "wait_max_ns": 1,
        "waits_over_1s": 0,
        "waits_over_10s": 0,
        "hold_p50_ns": 2_031_615,
        "hold_p99_ns": None,
        "hold_max_ns": 2_000_001,
        "wait_share": 3 / 6_000_006,
        "jain_fairness": None,
        "starved": 0,
        "witness": "rank 0 waited 1 ns for the lock of counter-0, 1 ns into the "
        "phase; it took the lock 3 times in a 6.00 ms window",
    }
    raw = json.loads(next((tmp_path / "out").glob("*-coord/r0-lock.json")).read_text())
    assert (raw["wait_sum_ns"], raw["hold_sum_ns"], raw["window_ns"]) == (
        3,
        6_000_003,
        6_000_009,
    )


def test_lock_wait_names_every_counter_of_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = {"lock_files": 2, "ops_per_rank": 4, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 1, monkeypatch)
    got = record["phases"][0]["hazards"]["lock_wait"]
    assert (codes, got["lock"], got["acquisitions"]) == (
        [0],
        "fcntl locks of 2 counters",
        4,
    )


@pytest.mark.parametrize("kind", ["flock", "excl_file"])
def test_lock_wait_counts_the_wait_for_another_holder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Two ranks share one lock that each holds for 20 ms. The first hold waits,
    holding the lock, until the other rank has asked for it too, so that rank
    waits at least the 20 ms of the hold whatever the host's schedule. Thread
    ranks share fcntl locks, so the test takes the two kinds that exclude
    threads."""
    asks, asked, first = SharedCount(), threading.local(), [True]
    call, take = coord.FdLock.call, coord._take_excl

    def lock_call(self: coord.FdLock, fd: int, op: int, path: str) -> Fault | None:
        if op == fcntl.LOCK_EX:
            asked.on = True
            asks.add()
        return call(self, fd, op, path)

    def take_excl(*args: Any, **kwargs: Any) -> str | Fault | None:
        asked.on = True
        asks.add()
        return take(*args, **kwargs)

    def held(ns: int) -> None:
        if getattr(asked, "on", False) and first[0]:
            first[0] = False
            asks.wait(2)
        precise_sleep(ns)

    monkeypatch.setattr(coord.FdLock, "call", lock_call)
    monkeypatch.setattr(coord, "_take_excl", take_excl)
    params = {"lock_kind": kind, "ops_per_rank": 3, "duration_s": None}
    codes, record = run_ranks(
        "coord.lock", tmp_path, params | {"hold_ms": 20}, 2, monkeypatch, sleep=held
    )
    got = record["phases"][0]["hazards"]["lock_wait"]
    assert (codes, got["lock"], got["contenders"], got["acquisitions"]) == (
        [0, 0],
        f"{kind} lock of counter-0",
        2,
        6,
    )
    assert got["hold_p50_ns"] >= 20 * MS
    assert got["wait_max_ns"] >= 10 * MS


def test_lock_waiter_outlasts_the_stonewall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another holder keeps lock-0.held for the first 50 tries, whose sleeps of
    100 us doubling to 1 ms move the clock 47.5 ms, under a 1 ms stonewall, so
    the rank waits past the stonewall, ends its op once it takes the lock, and
    starts no other."""

    def held_for_50_tries(real: Callable[..., Any], held: str, **kw: Any) -> Any:
        Path(held).touch()
        tries = itertools.count(1)
        clock = kw["clock"]

        def sleep_then_release(ns: int) -> None:
            clock.advance(ns)
            if next(tries) == 50:
                os.unlink(held)

        return real(held, **(kw | {"sleep": sleep_then_release}))

    real = coord._take_excl
    calls = itertools.count(1)

    def planted(held: str, **kw: Any) -> Any:
        if next(calls) == 1:
            return held_for_50_tries(real, held, **kw)
        return real(held, **kw)

    monkeypatch.setattr(coord, "_take_excl", planted)
    params = {"lock_kind": "excl_file", "ops_per_rank": 3, "duration_s": 0.001}
    codes, record = run_ranks(
        "coord.lock", tmp_path, params, 1, monkeypatch, own_clock=TickingClock
    )
    [phase] = record["phases"]
    wait = phase["hazards"]["lock_wait"]
    assert (codes, phase["ops"], phase["stonewall_ns"], phase["wall_ns"]) == (
        [0],
        1,
        MS,
        47_500_056,
    )
    assert (wait["acquisitions"], wait["wait_max_ns"]) == (1, 47_500_051)


_FIVE_OPS = {"ops_per_rank": 5, "duration_s": None}


@pytest.mark.parametrize(
    ("scenario", "params", "world", "synced", "fsyncs", "durability"),
    [
        *(
            pytest.param(
                "coord.lock",
                {"lock_kind": kind, "durability": "fsync", **_FIVE_OPS},
                1,
                "counter-0",
                5,
                "fsync",
                id=f"lock-{kind}-fsync",
            )
            for kind in ("fcntl", "flock", "excl_file")
        ),
        pytest.param(
            "coord.lock",
            {"durability": "close", **_FIVE_OPS},
            1,
            "counter-0",
            0,
            "close",
            id="lock-close",
        ),
        pytest.param(
            "coord.pingpong",
            {"pairing": "same_node", "rounds": 3, "durability": "fsync"},
            2,
            "data",
            3,
            "fsync",
            id="pingpong-fsync",
        ),
        pytest.param(
            "coord.append", {"records_per_rank": 5}, 1, "log", 0, "none", id="append"
        ),
    ],
)
def test_coord_records_name_their_durability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, object],
    world: int,
    synced: str,
    fsyncs: int,
    durability: str,
) -> None:
    names: list[str] = []
    real = os.fsync

    def fsync(fd: int) -> None:
        names.append(PurePath(os.readlink(f"/proc/self/fd/{fd}")).name)
        real(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    codes, record = run_ranks(scenario, tmp_path, params, world, monkeypatch)
    fields = [record[k] for k in ("durability", "io_mode", "data_pattern")]
    assert (codes, names.count(synced), fields) == (
        [0] * world,
        fsyncs,
        [durability, "buffered", None],
    )


@pytest.mark.parametrize(
    ("late", "ops", "judged", "rank"),
    [("flag", 1, 3, 1), ("ack", 1, 4, 0), ("ready", 2, 4, 0)],
)
def test_planted_pingpong_timeout_is_inconclusive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    late: str,
    ops: int,
    judged: int,
    rank: int,
) -> None:
    # The flag, ack, or ready file of round 2 arrives, but its reader counts it
    # late. That ends the exchange, so round 2 times out and rounds 3 to 6 never
    # run, and the peer stops without waiting timeout_s. A late flag or ack leaves
    # round 2's ack wait without the round, so round 2 is not an op. A late ready
    # comes after round 2's ack. Each rank judges each round it read or waited
    # for once, and the late rank leads. Under a late flag the partner, rank 1,
    # stops in round 2, so the initiator's wait for ack 2 finds the stop mark and
    # judges no round 2, 3 rounds in all. Otherwise both ranks judge both rounds.
    real = coord._await_round

    def late_wait(path: str, k: int, *args: Any) -> int | Fault | None:
        held = real(path, k, *args)
        return None if path.endswith(late) and k == 2 else held

    monkeypatch.setattr(coord, "_await_round", late_wait)
    params = {"rounds": 6, "pairing": "same_node", "timeout_s": 10}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    message = (
        f"close_to_open inconclusive, 1 of {judged} timed out, first pair 0-1 round 2"
    )
    [check] = record["semantics"]
    [phase] = record["phases"]
    assert (codes, record["error"], check["violations"], check["timed_out"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": message + ": timed out",
            "rank": rank,
            "capability": None,
        },
        0,
        1,
    )
    assert (phase["ops"], phase["bytes"], phase["wall_ns"] < 10 * 10**9) == (
        ops,
        65536 * ops,
        True,
    )


def test_pingpong_delayed_reader_is_inconclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The partner sees flag 1 and holds its read of the data until the flag
    # changes, which the initiator does only after its ack wait times out. Each
    # try of the stall steps the clock past timeout_s, so that wait is the only one
    # to time out, however slowly the host runs the ranks. Had the initiator
    # written round 2 instead of the stop mark, the read of round 1 would find
    # later data, a false violation.
    clock = SteppedClock()

    def stall(real: Callable[..., int], path: str, view: memoryview) -> int:
        flag = Path(path).with_name("flag")
        deadline = time.monotonic() + HANG_S
        while flag.read_bytes()[:8] == (1).to_bytes(8, "little") and (
            time.monotonic() < deadline
        ):
            clock.step(60 * 10**9)
            time.sleep(0.01)
        return real(path, view)

    _plant(monkeypatch, "read_into_and_close", 1, _paired(stall))
    params = {"rounds": 3, "pairing": "same_node", "timeout_s": 30}
    codes, record = run_ranks(
        "coord.pingpong", tmp_path, params, 2, monkeypatch, clock=clock
    )
    # The partner's late read of round 1 still holds round 1, so both ranks judge
    # round 1, and only the initiator's wait was late.
    message = "close_to_open inconclusive, 1 of 2 timed out, first pair 0-1 round 1"
    [check] = record["semantics"]
    assert (codes, record["error"], check["violations"], check["timed_out"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": message + ": timed out",
            "rank": 0,
            "capability": None,
        },
        0,
        1,
    )


def _costly(clock: FakeClock, real: Callable[..., Any]) -> Callable[..., Any]:
    """Return `real`, made to advance `clock` by 1 s before each call."""

    def call(*args: Any) -> Any:
        clock.advance(10**9)
        return real(*args)

    return call


def test_pingpong_window_excludes_payload_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A seeded fill or a blake2b moves the ranks' clock 1 s, and each reading 1 ns.
    # A window under 1 s holds no fill and no hash, such as the partner's before it
    # acks, however long the host keeps the ranks waiting.
    clock = TickingClock()
    monkeypatch.setattr(coord, "blake2b", _costly(clock, hashlib.blake2b))
    monkeypatch.setattr(
        AlignedBuffer, "fill_seeded", _costly(clock, AlignedBuffer.fill_seeded)
    )
    params = {"rounds": 3, "pairing": "same_node"}
    codes, record = run_ranks(
        "coord.pingpong", tmp_path, params, 2, monkeypatch, clock=clock
    )
    [phase] = record["phases"]
    assert (codes, phase["ops"], phase["wall_ns"] < 10**9) == ([0, 0], 3, True)


@pytest.mark.parametrize("closer", ["runner", "release"])
def test_append_log_fd_closes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, closer: str
) -> None:
    """Setup opens the log. A phase that runs closes its fd in a call it defers to
    the runner, and release closes it only when no phase took it."""
    real_open, real_close = os.open, os.close
    logs: list[int] = []

    def logged_open(path: Any, *args: Any) -> int:
        fd = real_open(path, *args)
        if str(path).endswith("/log"):
            logs.append(fd)
        return fd

    monkeypatch.setattr(os, "open", logged_open)
    ctx, scenario = _setup_on(
        tmp_path, monkeypatch, "coord.append", _ranks(0, 1, 1), "xfs"
    )
    params = coord.AppendParams(records_per_rank=3)
    if closer == "runner":
        [phase] = scenario.phases(params)
        rec = Recorder(FakeClock(), rank=0, name="append", kind=phase.kind, t0_ns=0)
        scenario.run_phase(phase, ctx, params, rec)
    closed: list[int] = []

    def logged_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(os, "close", logged_close)
    for call in ctx.deferred_calls:
        call()
    by_runner, closed[:] = closed[:], []
    scenario.release(ctx, params)
    expected = {"runner": [], "release": [], closer: logs}
    assert {"runner": by_runner, "release": closed} == expected
    assert ctx.deferred_fds == []
    assert len(logs) == 1


def test_append_window_excludes_record_making(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Making a record or opening the log moves the clock 1 s. The window reads the
    # clock at t0, at the start and end of each of the 3 ops, and at t1, so it
    # lasts 7 ns.
    clock = TickingClock()
    monkeypatch.setattr(coord, "_append_record", _costly(clock, coord._append_record))
    real_open = os.open

    def costly_open(path: Any, *args: Any, **kwargs: Any) -> int:
        if str(path).endswith("/log"):
            clock.advance(10**9)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", costly_open)
    params = {"records_per_rank": 3}
    codes, record = run_ranks(
        "coord.append", tmp_path, params, 1, monkeypatch, clock=clock
    )
    [phase] = record["phases"]
    assert (codes, phase["ops"], phase["wall_ns"]) == ([0], 3, 7)


def test_replace_judges_reads_between_ops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A digest check moves the clock 1 s, and each reading 1 ns. Under REVIEW.md I4's
    # exception the judging lies between ops, so no op lasts 1 s, and the window
    # holds 1 s per digest. The reader checks the digest of each of the 4 versions
    # once, so the window stays under 5 s however often the host lets it read one
    # version. `timeout_s` covers 10**6 judged reads, so the reader outlasts a
    # writer thread that the host delays.
    clock = TickingClock()
    monkeypatch.setattr(coord, "_seal_holds", _costly(clock, coord._seal_holds))
    params = {"file_size": 64, "replaces": 3, "timeout_s": 10**6}
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 2, monkeypatch, clock=clock
    )
    [phase] = record["phases"]
    within = phase["latency"]["max_ns"] < 10**9
    assert (codes, within, 1 <= phase["wall_ns"] // 10**9 <= 4) == ([0, 0], True, True)


def test_replace_checks_the_digest_once_per_version_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A read with the bytes of the last read that held a version holds that version
    # without a digest check. A torn read, and a new version, each cost one check,
    # and a torn read leaves the kept bytes alone.
    checks: list[int] = []
    real = coord._seal_holds

    def seal_holds(data: memoryview | bytes) -> bool:
        checks.append(len(data))
        return real(data)

    monkeypatch.setattr(coord, "_seal_holds", seal_holds)
    v1, v2 = (coord._stamped(64, 0, 0, 0, v, 0) for v in (1, 2))
    torn = v1[:40] + v2[40:]
    view = memoryview(bytearray(65))
    held: coord.Held = {}
    got = []
    for data in (v1, v1, torn, v1, v2, v2, v1[:63]):
        view[: len(data)] = data
        got.append(coord._held_version(view, len(data), 0, 3, 0, held, (0, 0)))
    assert (got, len(checks)) == ([1, 1, "digest mismatch", 1, 2, 2, "short file"], 3)


def _slow_priming(monkeypatch: pytest.MonkeyPatch, clock: SharedClock) -> None:
    """Make each `os.stat` of a round's file `n<k>`, the visibility partner's
    priming, step `clock` 1 s."""
    real = os.stat

    def stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if isinstance(path, PurePath) and re.fullmatch(r"n\d+", path.name):
            clock.advance(10**9)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)


def _slow_ready(monkeypatch: pytest.MonkeyPatch, clock: SharedClock) -> None:
    """Make the pingpong partner's write of round 1 or 2 into `ready` step `clock`
    1 s once the initiator waits for that round, so the step falls in no initiator
    span. No initiator waits for round 3's `ready` in a run of 3 rounds."""
    waits = {k: threading.Event() for k in (1, 2)}
    store, wait = coord._store_round, coord._await_round

    def store_round(path: str, k: int) -> None:
        if path.endswith("ready") and k in waits:
            waits[k].wait(HANG_S)
            clock.advance(10**9)
        store(path, k)

    def await_round(path: str, k: int, *args: Any) -> int | Fault | None:
        if path.endswith("ready"):
            waits[k].set()
        return wait(path, k, *args)

    monkeypatch.setattr(coord, "_store_round", store_round)
    monkeypatch.setattr(coord, "_await_round", await_round)


@pytest.mark.parametrize(
    ("scenario", "slow", "steps"),
    [
        pytest.param("coord.visibility", _slow_priming, 3, id="visibility"),
        pytest.param("coord.pingpong", _slow_ready, 2, id="pingpong"),
    ],
)
def test_coord_round_steps_lie_between_ops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    slow: Callable[[pytest.MonkeyPatch, SharedClock], None],
    steps: int,
) -> None:
    # Under REVIEW.md I4's lockstep rounds, the partner's priming stat in
    # coord.visibility and its write of `ready` in coord.pingpong lie between ops.
    # Each moves the ranks' clock 1 s, so no op lasts 1 s and the window holds
    # 1 s per step: 3 primings in 3 rounds, and 2 ready waits before rounds 2 and 3.
    clock = SharedClock()
    slow(monkeypatch, clock)
    params = {"rounds": 3, "pairing": "same_node", "duration_s": None}
    codes, record = run_ranks(
        scenario, tmp_path, params, 2, monkeypatch, sleep=clock.advance, clock=clock
    )
    [phase] = record["phases"]
    within = phase["latency"]["max_ns"] < 10**9
    assert (codes, phase["ops"], within, phase["wall_ns"] >= steps * 10**9) == (
        [0, 0],
        3,
        True,
        True,
    )


@pytest.mark.parametrize(
    ("scenario", "params", "world"),
    [
        pytest.param(
            "coord.replace", {"replaces": 3, "file_size": 64}, 2, id="replace"
        ),
        pytest.param(
            "coord.replace",
            {"replaces": 3, "file_size": 64, "unit": "tree", "tree_files": 2},
            2,
            id="replace-tree",
        ),
        pytest.param(
            "coord.lock", {"lock_kind": "excl_file", "ops_per_rank": 3}, 2, id="lock"
        ),
        pytest.param("coord.claim", {"tasks_per_rank": 3, "shards": 2}, 2, id="claim"),
        pytest.param(
            "swarm.board",
            {
                "boards": 2,
                "flushes": 2,
                "post_size": 64,
                "timeout_s": 5,
                "placement": "same_node",
            },
            3,
            id="board",
        ),
        pytest.param(
            "swarm.checkout",
            {
                "experiments_per_rank": 2,
                "num_files": 4,
                "total_bytes": 4096,
                "size_distribution": "fixed",
                "placement": "same_node",
            },
            2,
            id="checkout",
            marks=[
                pytest.mark.skipif(shutil.which("git") is None, reason="no git"),
                pytest.mark.integration,
            ],
        ),
    ],
)
def test_spans_build_no_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    world: int,
) -> None:
    """No op span reads `ctx.workdir` or joins a `Path`, because setup builds the
    paths that each op uses (I3), and each op still reaches its own file. Its
    `checkout` case starts git children and took 1.5 s or more in each of two local
    2-CPU runs, so it runs with the integration tests."""
    inside = threading.local()
    built: list[str] = []
    real_op = Recorder.op

    @contextlib.contextmanager
    def op(self: Recorder, *args: Any) -> Iterator[Any]:
        inside.span = True
        try:
            with real_op(self, *args) as handle:
                yield handle
        finally:
            inside.span = False

    def noted(what: str, real: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any) -> Any:
            if getattr(inside, "span", False):
                built.append(what)
            return real(*args)

        return call

    monkeypatch.setattr(Recorder, "op", op)
    workdir = noted("workdir", vars(RunContext)["workdir"].fget)
    monkeypatch.setattr(RunContext, "workdir", property(workdir))
    monkeypatch.setattr(PurePath, "__truediv__", noted("join", PurePath.__truediv__))
    codes, record = run_ranks(scenario, tmp_path, params, world, monkeypatch)
    ops = [phase["ops"] > 0 for phase in record["phases"]]
    assert (codes, all(ops), built) == ([0] * world, True, [])


def _truncate(path: str) -> None:
    os.truncate(path, 57)


def _append_byte(path: str) -> None:
    with open(path, "ab") as f:
        f.write(b"\x01")


@pytest.mark.parametrize(
    ("damage", "got"),
    [
        pytest.param(_truncate, 57, id="short"),
        pytest.param(_append_byte, 65, id="long"),
    ],
)
def test_pingpong_wrong_length_is_a_violation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: Callable[[str], None],
    got: int,
) -> None:
    def damaged(real: Callable[..., Any], path: str, view: memoryview) -> Any:
        damage(path)
        return real(path, view)

    _plant(monkeypatch, "read_into_and_close", 1, _paired(damaged))
    params = {"rounds": 1, "payload_size": 64, "pairing": "same_node"}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    # The data file stays damaged, so the partner's final read of it in verify is
    # a second violation, beside each rank's round and the initiator's final read.
    message = (
        "close_to_open violated 2 of 4, first pair 0-1 round 1: flag 1, read "
        f"{got} of 64 bytes"
    )
    assert (codes, record["error"]) == ([4, 4], _verify_mismatch(message, rank=1))


def test_pingpong_judges_a_round_with_two_faults_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The partner's first poll of the flag reads round 99, which no rank wrote,
    and its read of round 1's data returns 10 of its 64 bytes. The partner
    judges round 1 once, as one violation in the data read's words, beside the
    initiator's judgment of the round and the two final reads in verify, so the
    record counts the round once, 1 of 4 named by rank 1, in its check and in its
    one error."""
    real = coord._read_mark
    served: list[str] = []

    def read_mark(path: str) -> tuple[bytes | Fault, Fault | None]:
        got, shut = real(path)
        if path.endswith("/flag") and not served and isinstance(got, bytes):
            served.append(path)
            return (99).to_bytes(8, "little"), shut
        return got, shut

    def cut(real: Callable[..., int], path: str, view: memoryview) -> int:
        return min(real(path, view), 10)

    monkeypatch.setattr(coord, "_read_mark", read_mark)
    _plant(monkeypatch, "read_into_and_close", 1, _paired(cut))
    params = {"rounds": 1, "payload_size": 64, "pairing": "same_node", "timeout_s": 10}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    message = (
        "close_to_open violated 1 of 4, first pair 0-1 round 1: flag 1, read 10 of "
        "64 bytes"
    )
    assert (codes, record["error"], _witnessed(record), served) == (
        [4, 4],
        _verify_mismatch(message, rank=1),
        [("close_to_open", True, 4, 1)],
        [f"{tmp_path}/prism-{record['run_id']}/pair0/flag"],
    )


_STALE_FLAG = Fault("open", "ESTALE", "flag")


@pytest.mark.parametrize(
    ("poll_ns", "polls", "faulted", "expected", "calls"),
    [
        pytest.param(2 * 10**9, 1, set(), 2, 1, id="late-success"),
        pytest.param(4 * 10**8, 3, set(), 2, 3, id="third-try"),
        pytest.param(9 * 10**8, 3, set(), 2, 3, id="miss-ends-late-then-success"),
        pytest.param(4 * 10**8, None, set(), None, 4, id="never"),
        pytest.param(7 * 10**8, None, set(), None, 3, id="never-slow"),
        pytest.param(4 * 10**8, 3, {1, 2}, 2, 3, id="faults-then-success"),
        pytest.param(4 * 10**8, None, {4}, _STALE_FLAG, 4, id="fault-past-timeout"),
    ],
)
def test_await_round_ends_on_a_miss_that_started_past_the_timeout(
    monkeypatch: pytest.MonkeyPatch,
    poll_ns: int,
    polls: int | None,
    faulted: set[int],
    expected: int | Fault | None,
    calls: int,
) -> None:
    """Each try takes `poll_ns` on a 1 s timeout and the flag holds round 2 from
    try `polls` on, or round 1, and the tries in `faulted` meet ESTALE. Tries
    start at 0, `poll_ns`, `2 * poll_ns`, and so on, and only a miss in a try that
    starts at 1 s or later ends the wait. A faulted try counts and the wait goes
    on, and one at or past 1 s ends it with its `Fault`."""
    clock = FakeClock()
    tries = itertools.count(1)
    met: list[Fault] = []
    torn: list[str] = []

    def load(path: str) -> tuple[bytes | Fault, None]:
        n = next(tries)
        clock.advance(poll_ns)
        if n in faulted:
            return _STALE_FLAG, None
        round_ = 2 if polls is not None and n >= polls else 1
        return round_.to_bytes(8, "little"), None

    monkeypatch.setattr(coord, "_read_mark", load)
    got = coord._await_round("flag", 2, 10**9, clock, met.append, torn.append, Floor())
    assert (got, torn) == (expected, [])
    assert (next(tries) - 1, len(met)) == (calls, len(faulted))


_ROUND_1 = (1).to_bytes(8, "little")


@pytest.mark.parametrize(
    ("served", "expected", "torn"),
    [
        pytest.param(
            [(1 << 40).to_bytes(8, "little"), _ROUND_1],
            1,
            ["flag held 1099511627776 at /t/flag"],
            id="round-never-written",
        ),
        pytest.param(
            [bytes(4), bytes(4), _ROUND_1],
            1,
            ["flag read 4 of 8 bytes at /t/flag"],
            id="short",
        ),
        pytest.param(
            [_ROUND_1 + bytes(1)], 1, ["flag read 9 of 8 bytes at /t/flag"], id="long"
        ),
        pytest.param(
            [(2**64 - 1).to_bytes(8, "little")], 2**64 - 1, [], id="stop-mark"
        ),
        pytest.param([bytes(8), _ROUND_1], 1, [], id="earlier-round"),
    ],
)
def test_await_round_keeps_the_first_torn_read(
    monkeypatch: pytest.MonkeyPatch,
    served: list[bytes],
    expected: int,
    torn: list[str],
) -> None:
    """The peer writes only 8 bytes, of the awaited round or the stop mark, so a
    read of another length or of a round above the awaited one is torn. The wait
    keeps the first and goes on until the round shows, using the first 8 bytes of
    a read that returned more."""
    reads = iter(served)
    monkeypatch.setattr(coord, "_read_mark", lambda path: (next(reads), None))
    kept: list[str] = []
    met: list[Fault] = []
    got = coord._await_round(
        "/t/flag", 1, 10**9, FakeClock(), met.append, kept.append, Floor()
    )
    assert (got, kept, met) == (expected, torn, [])


@pytest.mark.parametrize(
    ("served", "expected", "wrong"),
    [
        pytest.param(
            [bytes(8), (4).to_bytes(8, "little")],
            4,
            ["flag held 0 after it held 3 at /t/flag"],
            id="below-floor",
        ),
        pytest.param(
            [(3).to_bytes(8, "little"), (4).to_bytes(8, "little")],
            4,
            [],
            id="at-floor",
        ),
        pytest.param(
            [(2**64 - 1).to_bytes(8, "little")], 2**64 - 1, [], id="stop-mark"
        ),
    ],
)
def test_await_round_judges_a_mark_against_the_floor(
    monkeypatch: pytest.MonkeyPatch,
    served: list[bytes],
    expected: int,
    wrong: list[str],
) -> None:
    """On a floor of 3, a read of round 0 is a stale read that the wait keeps, a
    read of round 3 is an earlier round, and the stop mark never meets the floor."""
    reads = iter(served)
    monkeypatch.setattr(coord, "_read_mark", lambda path: (next(reads), None))
    kept: list[str] = []
    met: list[Fault] = []
    got = coord._await_round(
        "/t/flag", 4, 10**9, FakeClock(), met.append, kept.append, Floor(3)
    )
    assert (got, kept, met) == (expected, wrong, [])


def test_await_round_keeps_the_floor_across_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wait uses the highest mark the previous wait read."""
    reads = iter(value.to_bytes(8, "little") for value in (4, 3, 5))
    monkeypatch.setattr(coord, "_read_mark", lambda path: (next(reads), None))
    floor = Floor(3)
    first: list[str] = []
    second: list[str] = []
    met: list[Fault] = []
    got = coord._await_round(
        "/t/flag", 4, 10**9, FakeClock(), met.append, first.append, floor
    )
    assert (got, first) == (4, [])
    got = coord._await_round(
        "/t/flag", 5, 10**9, FakeClock(), met.append, second.append, floor
    )
    assert (got, second, met) == (5, ["flag held 3 after it held 4 at /t/flag"], [])


def _plant_stale_mark(
    monkeypatch: pytest.MonkeyPatch, name: str, stale: int
) -> list[int]:
    """Plant `coord._read_mark` so that the first read of the file `name` after one
    that held round 3 returns round `stale`, once, and return the list that keeps
    each stale round it served."""
    real = coord._read_mark
    seen: list[int] = []
    planted: list[int] = []

    def read_mark(path: str) -> tuple[bytes | Fault, Fault | None]:
        got, shut = real(path)
        if path.endswith("/" + name) and isinstance(got, bytes) and len(got) == 8:
            if not planted and 3 in seen:
                planted.append(stale)
                return stale.to_bytes(8, "little"), shut
            seen.append(int.from_bytes(got, "little"))
        return got, shut

    monkeypatch.setattr(coord, "_read_mark", read_mark)
    return planted


@pytest.mark.parametrize(
    ("damage", "text"),
    [
        pytest.param(
            lambda b: (0xFF << 32).to_bytes(8, "little"),
            "ack held 1095216660480",
            id="round-never-written",
        ),
        pytest.param(lambda b: b[:4], "ack read 4 of 8 bytes", id="cut"),
    ],
)
def test_pingpong_torn_ack_is_a_close_to_open_violation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: Callable[[bytes], bytes],
    text: str,
) -> None:
    """The initiator's first read of the ack file returns a round the partner never
    wrote, or a cut file. The wait keeps it as a torn read and goes on until the
    partner's ack, so close_to_open finds 1 violation over each rank's 6 rounds
    and the 2 final reads of verify, and names the file and its path."""
    real = coord._read_mark
    served: list[str] = []

    def read_mark(path: str) -> tuple[bytes | Fault, Fault | None]:
        got, shut = real(path)
        if path.endswith("/ack") and not served and isinstance(got, bytes):
            served.append(path)
            return damage(got), shut
        return got, shut

    monkeypatch.setattr(coord, "_read_mark", read_mark)
    params = {"rounds": 6, "pairing": "same_node", "timeout_s": 10}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    [check] = record["semantics"]
    message = record["error"]["message"]
    assert (codes, check["checked"], check["violations"]) == ([4, 4], 14, 1)
    assert re.fullmatch(
        "close_to_open violated 1 of 14, first pair 0-1 round 1: "
        f"{text} at {re.escape(str(tmp_path))}/prism-[^/]+/pair0/ack",
        message,
    ), message


@pytest.mark.parametrize(
    ("name", "stale"),
    [
        pytest.param("ack", 0, id="ack"),
        pytest.param("flag", 1, id="flag"),
        pytest.param("ready", 1, id="ready"),
        pytest.param(None, 0, id="healthy"),
    ],
)
def test_pingpong_mark_below_one_already_read_is_a_close_to_open_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str | None, stale: int
) -> None:
    """A poll that reads a mark older than one it saw violates close_to_open."""
    planted = _plant_stale_mark(monkeypatch, name, stale) if name is not None else []
    params = {"rounds": 6, "pairing": "same_node", "timeout_s": 10}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    [check] = record["semantics"]
    if name is None:
        assert (codes, record["error"], check["checked"], check["violations"]) == (
            [0, 0],
            None,
            14,
            0,
        )
        return

    assert planted == [stale]
    assert (codes, check["checked"], check["violations"]) == ([4, 4], 14, 1)
    message = record["error"]["message"]
    assert re.fullmatch(
        "close_to_open violated 1 of 14, first pair 0-1 round 4: "
        f"{name} held {stale} after it held 3 at "
        f"{re.escape(str(tmp_path))}/prism-[^/]+/pair0/{name}",
        message,
    ), message


def test_pingpong_mark_below_one_already_read_counts_where_close_to_open_is_unpromised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale ack counts as a violation on nocto and the run passes."""
    planted = _plant_stale_mark(monkeypatch, "ack", 0)
    params = {"rounds": 6, "pairing": "same_node", "timeout_s": 10}
    probe = _mounts(("nfs", {"nocto": ""}), ("nfs", {"nocto": ""}))
    codes, record = run_ranks(
        "coord.pingpong", tmp_path, params, 2, monkeypatch, probe=probe
    )
    assert planted == [0]
    assert (codes, record["error"]) == ([0, 0], None)
    assert _witnessed(record) == [("close_to_open", False, 14, 1)]


@pytest.mark.parametrize(
    ("fs_type", "params", "nodes", "codes", "error", "promised"),
    [
        pytest.param(
            "nfs4",
            {"rounds": 3, "pairing": "same_node"},
            1,
            [0, 0],
            None,
            False,
            id="nfs4",
        ),
        pytest.param(
            "ext4",
            {"rounds": 3, "pairing": "same_node"},
            1,
            [4, 4],
            _verify_mismatch(
                "close_to_open violated 1 of 8, first pair 0-1 round 3: "
                "flag 3, data stamped 2 and 2",
                rank=1,
            ),
            True,
            id="ext4",
        ),
        pytest.param(
            "lustre",
            {"rounds": 3, "pairing": "same_node"},
            1,
            [4, 4],
            _verify_mismatch(
                "close_to_open violated 1 of 8, first pair 0-1 round 3: "
                "flag 3, data stamped 2 and 2",
                rank=1,
            ),
            True,
            id="lustre",
        ),
        pytest.param(
            "nfs4", {"rounds": 3}, 2, [0, 0], None, False, id="nfs4-cross-node"
        ),
        pytest.param(
            "lustre",
            {"rounds": 3},
            2,
            [4, 4],
            _verify_mismatch(
                "close_to_open violated 1 of 8, first pair 0-1 round 3: "
                "flag 3, data stamped 2 and 2",
                rank=1,
            ),
            True,
            id="lustre-cross-node",
        ),
    ],
)
def test_pingpong_stale_data_fails_only_where_close_to_open_is_promised(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fs_type: str,
    params: dict[str, object],
    nodes: int,
    codes: list[int],
    error: dict[str, object] | None,
    promised: bool,
) -> None:
    """A stale data read counts on every mount and fails the run on ext4 and Lustre.
    The two-node rows run the default pairing, `cross_node`."""
    _plant(monkeypatch, "read_into_and_close", 3, _paired(_round_two))
    actual_codes, record = run_ranks(
        "coord.pingpong",
        tmp_path,
        params,
        2,
        monkeypatch,
        nodes=nodes,
        probe=_mounts((fs_type, {}), (fs_type, {})),
    )
    [check] = record["semantics"]
    assert (actual_codes, record["error"], _witnessed(record), check["example"]) == (
        codes,
        error,
        [("close_to_open", promised, 8, 1)],
        "pair 0-1 round 3: flag 3, data stamped 2 and 2",
    )


@pytest.mark.parametrize(
    ("mounts", "promised"),
    [
        pytest.param([("nfs", {})] * 2, False, id="nfs"),
        pytest.param([("nfs4", {})] * 2, False, id="nfs4"),
        pytest.param([("lustre", {}), ("nfs4", {})], False, id="lustre-nfs4"),
        pytest.param([("nfs4", {}), ("lustre", {})], False, id="nfs4-lustre"),
        pytest.param([("lustre", {})] * 2, True, id="lustre"),
        pytest.param([("ext4", {})] * 2, True, id="ext4"),
        pytest.param([("xfs", {})] * 2, True, id="xfs"),
        pytest.param([("btrfs", {})] * 2, True, id="btrfs"),
        pytest.param([("tmpfs", {})] * 2, True, id="tmpfs"),
        pytest.param([("zfs", {})] * 2, True, id="zfs"),
    ],
)
def test_pingpong_promises_close_to_open_except_on_nfs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mounts: list[tuple[str, dict[str, str]]],
    promised: bool,
) -> None:
    """Local and Lustre mounts promise close-to-open for pingpong, and NFS does not.
    One NFS rank takes the promise from the whole job."""
    codes, record = run_ranks(
        "coord.pingpong",
        tmp_path,
        {"rounds": 1, "payload_size": 64, "pairing": "same_node"},
        2,
        monkeypatch,
        probe=_mounts(*mounts),
    )
    assert (codes, _witnessed(record)) == ([0, 0], [("close_to_open", promised, 4, 0)])


@pytest.mark.parametrize(
    ("fs_type", "codes", "error", "promised"),
    [
        pytest.param("nfs4", [0, 0], None, False, id="nfs4"),
        pytest.param(
            "ext4",
            [4, 4],
            {
                "kind": "scenario_error",
                "message": "close_to_open inconclusive, 1 of 3 timed out, "
                "first pair 0-1 round 2: timed out",
                "rank": 1,
                "capability": None,
            },
            True,
            id="ext4",
        ),
    ],
)
def test_pingpong_missed_flag_fails_only_where_close_to_open_is_promised(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fs_type: str,
    codes: list[int],
    error: dict[str, object] | None,
    promised: bool,
) -> None:
    """A missed flag counts as a timeout on either mount and fails on ext4."""
    real_read_mark = coord._read_mark
    real_await_round = coord._await_round
    second_flag_written = threading.Event()

    def read_mark(path: str) -> tuple[bytes | Fault, Fault | None]:
        got, shut = real_read_mark(path)
        if path.endswith("/flag") and got == (2).to_bytes(8, "little"):
            return (1).to_bytes(8, "little"), shut
        return got, shut

    def await_round(
        path: str, k: int, timeout_ns: int, *args: Any
    ) -> int | Fault | None:
        if k == 2:
            if path.endswith("/ack"):
                second_flag_written.set()
            elif path.endswith("/flag"):
                assert second_flag_written.wait(HANG_S), (
                    "the initiator never waited for ack 2"
                )
                timeout_ns = 0
        return real_await_round(path, k, timeout_ns, *args)

    monkeypatch.setattr(coord, "_read_mark", read_mark)
    monkeypatch.setattr(coord, "_await_round", await_round)
    actual_codes, record = run_ranks(
        "coord.pingpong",
        tmp_path,
        {"rounds": 3, "pairing": "same_node", "timeout_s": 10},
        2,
        monkeypatch,
        probe=_mounts((fs_type, {}), (fs_type, {})),
    )
    [check] = record["semantics"]
    assert (actual_codes, record["error"], _witnessed(record), check["timed_out"]) == (
        codes,
        error,
        [("close_to_open", promised, 3, 0)],
        1,
    )


def _zero(path: Path) -> None:
    path.write_bytes(bytes(path.stat().st_size))


def _cut(path: Path) -> None:
    os.truncate(path, 4)


@pytest.mark.parametrize(
    ("name", "damage", "text"),
    [
        pytest.param("ack", _zero, "by initiator r0 for round 4: held 0", id="ack"),
        pytest.param(
            "ack", _cut, "by initiator r0 for round 4: read 4 of 8 bytes", id="ack-cut"
        ),
        pytest.param(
            "data",
            _zero,
            "by partner r1 for round 4: data stamped 0 and 0",
            id="data",
        ),
    ],
)
def test_pingpong_verify_rereads_the_final_marks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    damage: Callable[[Path], None],
    text: str,
) -> None:
    """A file damaged after the phase, before the rank that reads it in verify reads
    it, is a close_to_open violation of each rank's 4 rounds and the 2 final
    reads that names the file's path and the rank that read it."""
    real = coord.PingPongScenario.verify

    def verify(self: coord.PingPongScenario, ctx: RunContext, params: Any) -> None:
        assert self._pair is not None
        if self._pair.initiator == (name == "ack"):
            damage(self._pair.dir / name)
        real(self, ctx, params)

    monkeypatch.setattr(coord.PingPongScenario, "verify", verify)
    params = {"rounds": 4, "payload_size": 64, "pairing": "same_node"}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/pair0/{name}"
    message = (
        f"close_to_open violated 1 of 10, first pair 0-1 final read of {path} {text}"
    )
    rank = 0 if name == "ack" else 1
    assert (codes, record["error"]) == ([4, 4], _verify_mismatch(message, rank))


@pytest.mark.parametrize(
    ("failed", "checked", "words"),
    [
        pytest.param(
            ("read",),
            9,
            "read EIO 1, first <at>: read of <path> raised EIO; 0",
            id="read",
        ),
        pytest.param(
            ("read", "close"),
            9,
            "close EIO 1, read EIO 1, first <at>: read of <path> raised EIO; 0",
            id="read-and-close",
        ),
        pytest.param(
            ("close",),
            10,
            "close EIO 1, first <at>: close of <path> raised EIO; 1",
            id="close",
        ),
    ],
)
@pytest.mark.parametrize(
    ("attr", "rank", "where", "name"),
    [
        pytest.param("_read_mark", 0, "initiator r0", "ack", id="ack"),
        pytest.param("read_into_and_close", 1, "partner r1", "data", id="data"),
    ],
)
def test_pingpong_final_read_fault_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attr: str,
    rank: int,
    where: str,
    name: str,
    failed: tuple[str, ...],
    checked: int,
    words: str,
) -> None:
    """A final read in verify whose read raises EIO, whose read and then close
    raise EIO, or whose read returns the file's bytes and whose close raises EIO
    fails the run with scenario_error. A failed read leaves the read unread, and
    the check counts each rank's 4 rounds and the other rank's final read. The
    words name the read's EIO, met first, also when the close raised EIO too.
    A read that returned the bytes is judged, so the check counts both final
    reads with no violation, and the words name the close."""
    real_verify, real_read = coord.PingPongScenario.verify, getattr(coord, attr)

    def faulted(path: str, *rest: Any) -> tuple[Any, Fault | None]:
        shut = Fault("close", "EIO", str(path)) if "close" in failed else None
        if "read" in failed:
            return Fault("read", "EIO", str(path)), shut
        return real_read(path, *rest)[0], shut

    def verify(self: coord.PingPongScenario, ctx: RunContext, params: Any) -> None:
        if ctx.rank.rank == rank:
            monkeypatch.setattr(coord, attr, faulted)
        real_verify(self, ctx, params)

    monkeypatch.setattr(coord.PingPongScenario, "verify", verify)
    params = {"rounds": 4, "payload_size": 64, "pairing": "same_node"}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/pair0/{name}"
    at = f"{where} pair0/{name} final read"
    said = words.replace("<at>", at).replace("<path>", path)
    [check] = record["semantics"]
    assert (codes, check["checked"], check["violations"], record["error"]) == (
        [4, 4],
        checked,
        0,
        {
            "kind": "scenario_error",
            "message": f"verify faults: {said} of 1 files checked",
            "rank": rank,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("attr", "end", "read", "errnos", "message"),
    [
        pytest.param(
            "_read_mark",
            "/ack",
            "pread",
            {"ESTALE": 1},
            "pingpong faults: close EIO 1, pread ESTALE 1, first initiator r0 "
            "pair0/ack round 1: pread of <w>/pair0/ack raised ESTALE; 4 of 4 rounds "
            "checked",
            id="ack-wait",
        ),
        pytest.param(
            "read_into_and_close",
            "/data",
            "read",
            {},
            "pingpong faults: close EIO 1, read ESTALE 1, first partner r1 "
            "pair0/data round 1: read of <w>/pair0/data raised ESTALE; 3 of 4 rounds "
            "checked",
            id="data-read",
        ),
    ],
)
def test_pingpong_phase_read_fault_leads_its_failed_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attr: str,
    end: str,
    read: Syscall,
    errnos: dict[str, int],
    message: str,
) -> None:
    """The first phase read of the initiator's ack, a try of its wait for round 1,
    or of the partner's data, its read of round 1, raises ESTALE, and the close
    after it raises EIO. The initiator's wait goes on and finds the ack, while
    the partner's read leaves its round 1 unread. Either way the run fails on
    both ranks with `io_error`, the read's fault leads the close in the words
    and in the reading rank's raw doc, which counts both, and the initiator's
    op of round 1 fails with the read's ESTALE."""
    real = getattr(coord, attr)
    planted: list[str] = []
    lock = threading.Lock()

    def read_first(path: str, *rest: Any) -> tuple[Any, Fault | None]:
        with lock:
            plant = str(path).endswith(end) and not planted
            if plant:
                planted.append(str(path))
        if plant:
            return Fault(read, "ESTALE", str(path)), Fault("close", "EIO", str(path))
        return real(path, *rest)  # type: ignore[no-any-return]

    monkeypatch.setattr(coord, attr, read_first)
    params = {"rounds": 4, "payload_size": 64, "pairing": "same_node"}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    error = record["error"]
    rank = 0 if end == "/ack" else 1
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / f"r{rank}-pingpong.json"
    doc = json.loads(raw.read_text())
    assert (
        codes,
        record["phases"][0]["errno_counts"],
        error["kind"],
        error["message"],
        doc["faults"],
        list(doc["fault_first"]),
    ) == (
        [4, 4],
        errnos,
        "io_error",
        message.replace("<w>", w),
        {"close EIO": 1, f"{read} ESTALE": 1},
        [f"{read} ESTALE", "close EIO"],
    )


@pytest.mark.parametrize("first", ["read", "close"])
@pytest.mark.parametrize(
    ("name", "rank", "who"), [("ack", 0, "initiator r0"), ("flag", 1, "partner r1")]
)
def test_pingpong_wait_keeps_a_storage_error_through_a_later_raise_in_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: str,
    name: str,
    rank: int,
    who: str,
) -> None:
    """The first try of the initiator's wait for the ack of round 1, or of the
    partner's wait for its flag, meets EIO in its read, or reads round 0 and
    meets EIO in its close, and the next try of the same wait runs out of
    descriptors. The run fails with the raise, followed by the EIO as a storage
    error of the phase, and the waiting rank's raw doc counts it."""
    real = coord._read_mark
    planted: list[str] = []
    lock = threading.Lock()

    def read_mark(path: str) -> tuple[Any, Fault | None]:
        with lock:
            n = len(planted) if path.endswith(f"/{name}") and len(planted) < 2 else None
            if n is not None:
                planted.append(path)
        if n == 1:
            later_error("EMFILE", path)
        got, shut = real(path)
        if n == 0 and first == "read":
            return Fault("read", "EIO", path), shut
        if n == 0:
            return (0).to_bytes(8, "little"), Fault("close", "EIO", path)
        return got, shut

    monkeypatch.setattr(coord, "_read_mark", read_mark)
    params = {"rounds": 4, "payload_size": 64, "pairing": "same_node"}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/pair0/{name}"
    witness = f"{who} pair0/{name} round 1: {first} of {path} raised EIO"
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / f"r{rank}-pingpong.json"
    assert (codes, record["error"], json.loads(raw.read_text())) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": (
                f"open of {path} {EMFILE_WORDS}; rank {rank} also failed, io_error: "
                f"pingpong faults: {first} EIO 1, first {witness}; 0 of 0 rounds "
                "checked"
            ),
            "rank": rank,
            "capability": None,
        },
        {
            "estale": 0,
            "faults": {f"{first} EIO": 1},
            "fault_first": {f"{first} EIO": witness},
        },
    )


@pytest.mark.parametrize(
    ("attr", "end", "rank", "where"),
    [
        pytest.param(
            "read_into_and_close", "/data", 1, "partner r1 pair0/data", id="data-read"
        ),
        pytest.param("_read_mark", "/flag", 1, "partner r1 pair0/flag", id="flag-wait"),
        pytest.param(
            "_read_mark", "/ready", 0, "initiator r0 pair0/ready", id="ready-wait"
        ),
    ],
)
def test_pingpong_failed_close_after_an_untimed_read_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attr: str,
    end: str,
    rank: int,
    where: str,
) -> None:
    """The partner's phase read of round 1's data, the first try of its wait for
    flag 1, or the first try of the initiator's wait for ready 1, none of them
    inside an op, reads the file, and the close after it raises EIO. The read
    counts as any other, so every round holds and no op fails. The close counts
    as a storage error, so the run fails on both ranks with `io_error` naming
    the close, and the reading rank's raw doc counts it."""
    real = getattr(coord, attr)
    planted: list[str] = []
    lock = threading.Lock()

    def close_fails(path: str, *rest: Any) -> tuple[Any, Fault | None]:
        got, shut = real(path, *rest)
        with lock:
            plant = str(path).endswith(end) and not planted
            if plant:
                planted.append(str(path))
        return got, Fault("close", "EIO", str(path)) if plant else shut

    monkeypatch.setattr(coord, attr, close_fails)
    params = {"rounds": 4, "payload_size": 64, "pairing": "same_node"}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / f"r{rank}-pingpong.json"
    [check] = record["semantics"]
    assert (
        codes,
        record["status"],
        record["phases"][0]["errno_counts"],
        (check["checked"], check["violations"], check["faults"]),
        record["error"],
        json.loads(raw.read_text())["faults"],
    ) == (
        [4, 4],
        "failed",
        {},
        (10, 0, {}),
        {
            "kind": "io_error",
            "message": (
                f"pingpong faults: close EIO 1, first {where} round 1: close of "
                f"{w}/pair0{end} raised EIO; 4 of 4 rounds checked"
            ),
            "rank": rank,
            "capability": None,
        },
        {"close EIO": 1},
    )


def test_visibility_lookup_fault_leads_its_failed_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `event=touch` and `poll=open`, the partner's first try of its poll of
    round 0 opens the marker file, its `fstat` raises EIO, and the close after
    it raises ESTALE. The poll goes on and sees the change, and the run fails on
    both ranks with `io_error`: the op of round 0 fails with the `fstat`'s EIO,
    and the words name the `fstat` first."""
    real = faults.read_and_close
    planted: list[str] = []

    def first_fails(path: str, *rest: Any, **kw: Any) -> tuple[Any, Fault | None]:
        if not planted:
            planted.append(path)
            return Fault("fstat", "EIO", path), Fault("close", "ESTALE", path)
        return real(path, *rest, **kw)

    monkeypatch.setattr(coord, "read_and_close", first_fails)
    params = {
        "rounds": 4,
        "pairing": "same_node",
        "poll": "open",
        "event": "touch",
        "duration_s": None,
    }
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    error = record["error"]
    message = error["message"].replace(f"{tmp_path}/prism-{record['run_id']}", "<w>")
    assert (codes, record["phases"][0]["errno_counts"], error["kind"], message) == (
        [4, 4],
        {"EIO": 1},
        "io_error",
        (
            "visibility faults: close ESTALE 1, fstat EIO 1, first partner r1 "
            "pair0/m round 0: fstat of <w>/pair0/m raised EIO; 4 of 4 polls checked"
        ),
    )


@pytest.mark.parametrize("closed", [False, True], ids=["lookup", "lookup-and-close"])
def test_visibility_poll_keeps_a_storage_error_through_a_later_raise_in_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, closed: bool
) -> None:
    """Under `event=touch` and `poll=open`, the first try of the partner's poll of
    round 0 meets EIO in its `fstat`, with or without an ESTALE of the close
    after it, and the next try of the same poll runs out of descriptors. The run
    fails with the raise, followed by the faults as a storage error of the
    phase, the `fstat` first, and the partner's raw doc counts them."""
    real = faults.read_and_close
    planted: list[str] = []

    def fails(path: str, *rest: Any, **kw: Any) -> tuple[Any, Fault | None]:
        planted.append(path)
        if len(planted) == 2:
            later_error("EMFILE", path)
        if len(planted) == 1:
            shut = Fault("close", "ESTALE", path) if closed else None
            return Fault("fstat", "EIO", path), shut
        return real(path, *rest, **kw)

    monkeypatch.setattr(coord, "read_and_close", fails)
    params = {
        "rounds": 4,
        "pairing": "same_node",
        "poll": "open",
        "event": "touch",
        "duration_s": None,
    }
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/pair0/m"
    counts = {"close ESTALE": 1, "fstat EIO": 1} if closed else {"fstat EIO": 1}
    listed = ", ".join(f"{k} {n}" for k, n in counts.items())
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r1-visibility.json"
    doc = json.loads(raw.read_text())
    assert (codes, record["error"], doc["faults"], list(doc["fault_first"])) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": (
                f"open of {path} {EMFILE_WORDS}; rank 1 also failed, io_error: "
                f"visibility faults: {listed}, first partner r1 pair0/m round 0: "
                f"fstat of {path} raised EIO; 0 of 0 polls checked"
            ),
            "rank": 1,
            "capability": None,
        },
        counts,
        ["fstat EIO", *(["close ESTALE"] if closed else [])],
    )


def stale_first_try(
    monkeypatch: pytest.MonkeyPatch,
    raise_next: bool,
    errno_name: str = "ESTALE",
    tries: tuple[int, int] = (0, 1),
) -> None:
    """Give pollers 0 and 1 a fault of `fstat` on their first `tries` calls each.
    With `raise_next`, poller 1 then runs out of descriptors."""
    real, as_poller = faults.read_and_close, coord.VisibilityScenario._poll_as
    poller, calls = -1, 0

    def poll_as(self: coord.VisibilityScenario, rank: int, procs: int, k: int) -> None:
        nonlocal poller, calls
        poller, calls = k, 0
        as_poller(self, rank, procs, k)

    def stale(path: str, *rest: Any, **kw: Any) -> tuple[Any, Fault | None]:
        nonlocal calls
        if poller in (0, 1):
            calls += 1
            if calls <= tries[poller]:
                return Fault("fstat", errno_name, path), None
            if poller == 1 and calls == tries[1] + 1 and raise_next:
                later_error("EMFILE", path)
        return real(path, *rest, **kw)

    monkeypatch.setattr(coord.VisibilityScenario, "_poll_as", poll_as)
    monkeypatch.setattr(coord, "read_and_close", stale)


@pytest.mark.integration
@pytest.mark.parametrize("case", ["complete", "later-raise", "read"])
def test_visibility_raw_counts_every_fault_from_both_pollers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Pollers 0 and 1 meet two and three ESTALEs. The partner keeps all five
    in the full doc, or just the counts if a poller raises or the rank cannot
    read its END report. Rank processes isolate the forked pollers."""
    stale_first_try(monkeypatch, raise_next=case == "later-raise", tries=(2, 3))
    if case == "read":
        plant_end(monkeypatch, "visibility", "read")
    params = {
        "rounds": 2,
        "pairing": "same_node",
        "poll": "open",
        "event": "touch",
        "duration_s": None,
        "pollers_per_rank": 2,
    }
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    path = tmp_path / f"prism-{record['run_id']}" / "pair0" / "m"
    doc = _partner_doc(tmp_path, record)
    counts = {
        "estale": 5,
        "faults": {"fstat ESTALE": 5},
        "fault_first": {
            "fstat ESTALE": f"partner r1 pair0/m round 0: fstat of {path} raised ESTALE"
        },
    }
    if case == "complete":
        assert (codes, record["error"], doc["pollers"], doc["polls"]) == (
            [0, 0],
            None,
            2,
            4,
        )
        assert {k: doc[k] for k in counts} == counts
    else:
        message = (
            f"poller 1 of rank 1: open of {path} {EMFILE_WORDS}"
            if case == "later-raise"
            else "[Errno 5] planted second END report read failure"
        )
        assert (codes, record["error"], doc) == (
            [4, 4],
            {
                "kind": "scenario_error",
                "message": message,
                "rank": 1,
                "capability": None,
            },
            counts,
        )


@pytest.mark.integration
@pytest.mark.parametrize("errno_name", ["ESTALE", "EIO"])
def test_visibility_pollers_keep_a_storage_error_through_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, errno_name: str
) -> None:
    """With `pollers_per_rank=2`, under `event=touch` and `poll=open`, the first
    try of poller 1's poll of round 0 meets ESTALE, which counts as no event, or
    EIO, a storage error of the phase, in its `fstat`, and its next try runs out
    of descriptors, while poller 0 judges its poll. The partner's raw doc holds
    the error, which the poller's frame of its raise brought to the partner, and
    nothing of the polls, which no poller reported. It runs rank processes, so
    it is an integration test."""
    stale_first_try(monkeypatch, raise_next=True, errno_name=errno_name)
    params = {
        "rounds": 2,
        "pairing": "same_node",
        "poll": "open",
        "event": "touch",
        "duration_s": None,
        "pollers_per_rank": 2,
    }
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    path = f"{tmp_path}/prism-{record['run_id']}/pair0/m"
    first = f"partner r1 pair0/m round 0: fstat of {path} raised {errno_name}"
    words = f"poller 1 of rank 1: open of {path} {EMFILE_WORDS}"
    if errno_name == "EIO":
        words += (
            f"; rank 1 also failed, io_error: visibility faults: fstat EIO 1, first "
            f"{first}; 1 of 1 polls checked"
        )
    assert (codes, record["error"], _partner_doc(tmp_path, record)) == (
        [4, 4],
        {"kind": "scenario_error", "message": words, "rank": 1, "capability": None},
        {
            "estale": 1 if errno_name == "ESTALE" else 0,
            "faults": {f"fstat {errno_name}": 1},
            "fault_first": {f"fstat {errno_name}": first},
        },
    )


@pytest.mark.integration
def test_visibility_pollers_keep_a_storage_error_through_a_lost_initiator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `fan_in` over 2 ranks with `pollers_per_rank=2`, the first try of
    poller 1's poll of round 0 meets ESTALE in its `fstat`, and the initiator,
    rank 1, leaves the run before its change of round 1. Rank 0, the partner,
    meets the loss in the rounds and keeps a raw doc of the ESTALE. It runs
    rank processes, so it is an integration test."""
    stale_first_try(monkeypatch, raise_next=False)
    run, change = coord.VisibilityScenario.run_phase, coord._change
    comms = threading.local()

    def run_phase(
        self: coord.VisibilityScenario, phase: Any, ctx: Any, *rest: Any
    ) -> None:
        comms.comm = ctx.comm
        run(self, phase, ctx, *rest)

    def lost(event: Any, path: Path, k: int) -> None:
        if k == 1:
            drop_rank(comms.comm)
        change(event, path, k)

    monkeypatch.setattr(coord.VisibilityScenario, "run_phase", run_phase)
    monkeypatch.setattr(coord, "_change", lost)
    params = {
        "rounds": 2,
        "pairing": "fan_in",
        "poll": "open",
        "event": "touch",
        "duration_s": None,
        "pollers_per_rank": 2,
    }
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    path = f"{tmp_path}/prism-{record['run_id']}/hub/m-r1"
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r0-visibility.json"
    assert (codes, record["error"], json.loads(raw.read_text())) == (
        [4],
        {"kind": "rank_lost", "message": "lost rank 1", "rank": 1, "capability": None},
        {
            "estale": 1,
            "faults": {"fstat ESTALE": 1},
            "fault_first": {
                "fstat ESTALE": f"partner r0 hub/m round 0: fstat of {path} raised ESTALE"
            },
        },
    )


@pytest.mark.integration
@pytest.mark.parametrize("lose_rank", [False, True], ids=["healthy", "rank-loss"])
def test_visibility_rank_loss_keeps_no_other_ranks_raw_doc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lose_rank: bool
) -> None:
    """Ranks 1 and 3 each poll the first change and count an ESTALE. When rank 2
    leaves before its next change, no partner's raw doc reaches rank 0, which
    was an initiator. The partners fork pollers, so their ranks run in processes."""
    stale_first_try(monkeypatch, raise_next=False)
    run, change = coord.VisibilityScenario.run_phase, coord._change
    comms = threading.local()

    def run_phase(
        self: coord.VisibilityScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        comms.comm = ctx.comm
        run(self, phase, ctx, *rest)

    def change_or_leave(event: coord.VisibilityEvent, path: Path, k: int) -> None:
        if lose_rank and k == 1 and path.parent.name == "pair1":
            drop_rank(comms.comm)
        change(event, path, k)

    monkeypatch.setattr(coord.VisibilityScenario, "run_phase", run_phase)
    monkeypatch.setattr(coord, "_change", change_or_leave)
    params = {
        "rounds": 2,
        "pairing": "same_node",
        "poll": "open",
        "event": "touch",
        "duration_s": None,
        "pollers_per_rank": 2,
    }
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 4, monkeypatch, ranks=run_process_ranks
    )
    raw = tmp_path / "out" / f"{record['run_id']}-coord"
    docs = {path.name: json.loads(path.read_text()) for path in raw.glob("*.json")}
    if lose_rank:
        assert (codes, record["error"], docs) == (
            [4, 4, 4],
            {
                "kind": "rank_lost",
                "message": "lost rank 2",
                "rank": 2,
                "capability": None,
            },
            {},
        )
    else:
        assert (codes, record["error"], {k: d["faults"] for k, d in docs.items()}) == (
            [0, 0, 0, 0],
            None,
            {
                "r1-visibility.json": {"fstat ESTALE": 1},
                "r3-visibility.json": {"fstat ESTALE": 1},
            },
        )


@pytest.mark.parametrize("same_try", [True, False], ids=["same-try", "first-try"])
def test_pingpong_wait_that_ends_on_a_read_fault_leads_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same_try: bool
) -> None:
    """The initiator's wait for ack 1 has two tries. The first returns once the
    partner wrote ack 1, reads round 0, and moves the initiator's clock past
    `timeout_s`, so the second, whose pread raises ESTALE, ends the wait and
    leaves round 1 unread. The close of the second try, or of the first, raises
    EIO. The op of round 1 fails with the ESTALE, the check counts the ESTALE as
    the fault that left the round unread, the words name it first, and the
    initiator's raw doc counts both faults with the pread's witness first. The
    run fails on both ranks with `io_error`."""
    clock = _ThreadSkewClock()
    real_mark, real_store = coord._read_mark, coord._store_round
    acked = threading.Event()
    tries: list[str] = []

    def store_round(path: str, k: int) -> None:
        real_store(path, k)
        if path.endswith("/ack") and k == 1:
            acked.set()

    def read_mark(path: str) -> tuple[bytes | Fault, Fault | None]:
        if not path.endswith("/ack") or len(tries) == 2:
            return real_mark(path)
        tries.append(path)
        closed = Fault("close", "EIO", path)
        if len(tries) == 1:
            assert acked.wait(60)
            clock.jump(60 * 10**9)
            return (0).to_bytes(8, "little"), None if same_try else closed
        return Fault("pread", "ESTALE", path), closed if same_try else None

    monkeypatch.setattr(coord, "_store_round", store_round)
    monkeypatch.setattr(coord, "_read_mark", read_mark)
    params = {"rounds": 1, "payload_size": 64, "pairing": "same_node"}
    codes, record = run_ranks(
        "coord.pingpong", tmp_path, params, 2, monkeypatch, clock=clock
    )
    w = f"{tmp_path}/prism-{record['run_id']}"
    doc = json.loads(
        (
            tmp_path / "out" / f"{record['run_id']}-coord" / "r0-pingpong.json"
        ).read_text()
    )
    [check] = record["semantics"]
    assert (
        codes,
        record["phases"][0]["errno_counts"],
        (check["checked"], check["violations"], check["faults"]),
        record["error"],
        doc["faults"],
        list(doc["fault_first"]),
    ) == (
        [4, 4],
        {"ESTALE": 1},
        (1, 0, {"pread ESTALE": 1}),
        {
            "kind": "io_error",
            "message": (
                "pingpong faults: close EIO 1, pread ESTALE 1, first initiator r0 "
                f"pair0/ack round 1: pread of {w}/pair0/ack raised ESTALE; 0 of 1 "
                "rounds checked"
            ),
            "rank": 0,
            "capability": None,
        },
        {"close EIO": 1, "pread ESTALE": 1},
        ["pread ESTALE", "close EIO"],
    )


def test_visibility_failed_close_after_a_delete_poll_found_the_file_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `event=delete` and `poll=open`, the first try of the partner's poll of
    round 0 finds d0 still there, as `_open_plan` makes it, and the close of the
    fd that its open got raises EIO. The poll goes on and sees d0 gone, so every
    round holds, but the close fails the op of round 0 and counts in the
    partner's raw doc, and the run fails on both ranks with `io_error` naming
    the close."""
    _open_plan(monkeypatch, {"d0": ["found"]}, "EIO")
    params = {
        "rounds": 4,
        "pairing": "same_node",
        "event": "delete",
        "poll": "open",
        "duration_s": None,
    }
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r1-visibility.json"
    [phase] = record["phases"]
    [check] = record["semantics"]
    assert (
        codes,
        record["status"],
        phase["ops"],
        phase["errno_counts"],
        (check["checked"], check["violations"], check["faults"]),
        record["error"],
        json.loads(raw.read_text())["faults"],
    ) == (
        [4, 4],
        "failed",
        3,
        {"EIO": 1},
        (4, 0, {}),
        {
            "kind": "io_error",
            "message": (
                "visibility faults: close EIO 1, first partner r1 pair0/d0 round 0: "
                f"close of {w}/pair0/d0 raised EIO; 4 of 4 polls checked"
            ),
            "rank": 1,
            "capability": None,
        },
        {"close EIO": 1},
    )


def _open_plan(
    monkeypatch: pytest.MonkeyPatch,
    steps: dict[str, list[str]],
    shut: str,
    clock: "_ThreadSkewClock | None" = None,
) -> None:
    """Make each `coord.open_fd` of a file whose name `steps` holds take the next
    step of its list, and every other open, or one past the list, go through. A
    step `found` opens /dev/null in its place, so the lookup finds the file, and
    the close of that fd raises `shut`, and moves the closing thread's `clock`
    200 s ahead when one is given. Any other step is the errno that the open
    raises."""
    real_open, real_close = faults.open_fd, faults.close_fault
    found: dict[int, str] = {}

    def open_fd(path: Any, *rest: Any) -> int | Fault:
        plan = steps.get(os.path.basename(str(path)))
        if not plan:
            return real_open(path, *rest)
        step = plan.pop(0)
        if step != "found":
            return Fault("open", step, str(path))
        fd = os.open(os.devnull, os.O_RDONLY)
        found[fd] = str(path)
        return fd

    def close_fault(fd: int, path: Any) -> Fault | None:
        if fd not in found:
            return real_close(fd, path)
        os.close(fd)
        if clock is not None:
            clock.jump(200 * 10**9)
        return Fault("close", shut, found.pop(fd))

    monkeypatch.setattr(coord, "open_fd", open_fd)
    monkeypatch.setattr(coord, "close_fault", close_fault)


@pytest.mark.parametrize(
    ("event", "pairing", "same_try", "seen", "path", "lookup"),
    [
        pytest.param("touch", "same_node", True, "r1 pair0/m", "pair0/m", "fstat"),
        pytest.param("touch", "same_node", False, "r1 pair0/m", "pair0/m", "fstat"),
        pytest.param("delete", "same_node", False, "r1 pair0/d0", "pair0/d0", "open"),
        pytest.param("create", "fan_in", False, "r0 hub/n0", "hub/n0-r2", "open"),
    ],
    ids=["touch-same-try", "touch-first-try", "delete", "fan-in-create"],
)
def test_visibility_undecided_poll_leads_with_its_lookup_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    event: str,
    pairing: str,
    same_try: bool,
    seen: str,
    path: str,
    lookup: str,
) -> None:
    """Under `poll=open`, the partner's poll of round 0 has two tries. Under
    `event=touch` the first finds the marker file's old mtime, and the second's
    `fstat` raises EIO. Under `event=delete` the first finds d0 still there, and
    the second's open raises EIO. Under `fan_in` with `event=create`, partner
    rank 0 polls for the files of initiators 1 and 2: the first try finds the
    first file and not the second, and the second try's open of the second file
    raises EIO. The first try moves the partner's clock past `timeout_s`, so the
    second leaves the poll undecided and the round unread. The close of the
    second try, under touch, or of a file the first try found, raises ESTALE. The
    op fails with the EIO, the check counts the EIO as the fault that left the
    round unread, the words name it first and count the close, and the partner's
    raw doc counts both faults with the lookup's witness first. The run fails on
    every rank with `io_error`."""
    clock = _ThreadSkewClock()
    if event == "touch":
        real = faults.read_and_close
        tries: list[str] = []

        def planted(path: str, *rest: Any, **kw: Any) -> tuple[Any, Fault | None]:
            if not path.endswith("/m") or len(tries) == 2:
                return real(path, *rest, **kw)
            tries.append(path)
            closed = Fault("close", "ESTALE", path)
            if len(tries) == 1:
                clock.jump(200 * 10**9)
                return False, None if same_try else closed
            return Fault("fstat", "EIO", path), closed if same_try else None

        monkeypatch.setattr(coord, "read_and_close", planted)
    elif event == "delete":
        _open_plan(monkeypatch, {"d0": ["found", "EIO"]}, "ESTALE", clock)
    else:
        steps = {"n0-r1": ["found"], "n0-r2": ["ENOENT", "EIO"]}
        _open_plan(monkeypatch, steps, "ESTALE", clock)
    params = {
        "rounds": 1,
        "pairing": pairing,
        "poll": "open",
        "event": event,
        "duration_s": None,
    }
    ranks = 3 if pairing == "fan_in" else 2
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, ranks, monkeypatch, clock=clock
    )
    w = f"{tmp_path}/prism-{record['run_id']}"
    partner = int(seen[1])
    doc = json.loads(
        (
            tmp_path
            / "out"
            / f"{record['run_id']}-coord"
            / f"r{partner}-visibility.json"
        ).read_text()
    )
    [check] = record["semantics"]
    assert (
        codes,
        record["phases"][0]["errno_counts"],
        (check["checked"], check["violations"], check["faults"]),
        record["error"],
        doc["faults"],
        list(doc["fault_first"]),
    ) == (
        [4] * ranks,
        {"EIO": 1},
        (0, 0, {f"{lookup} EIO": 1}),
        {
            "kind": "io_error",
            "message": (
                f"visibility faults: close ESTALE 1, {lookup} EIO 1, first partner "
                f"{seen} round 0: {lookup} of {w}/{path} raised EIO; 0 of 1 polls "
                "checked"
            ),
            "rank": partner,
            "capability": None,
        },
        {"close ESTALE": 1, f"{lookup} EIO": 1},
        [f"{lookup} EIO", "close ESTALE"],
    )


def _kept(
    record: dict[str, Any], witness: str | None, later: str
) -> tuple[str, int, bool]:
    """Return the kind and rank of the run's error, and whether its message is
    `witness` followed by `later`, the words of a later raise as `later_words`
    gives them, or with no `witness`, those words alone."""
    error = record["error"]
    if witness is None:
        message = f"also failed, scenario_error: {error['message']}"
        return error["kind"], error["rank"], message.startswith(later)
    return (
        error["kind"],
        error["rank"],
        error["message"].startswith(f"{witness}; {later}"),
    )


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize("torn", [True, False])
def test_pingpong_final_read_raise_keeps_a_torn_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, torn: bool, kind: str
) -> None:
    """A torn ack read in the phase and a final ack read in verify that raises,
    out of descriptors, EIO, or a bug, fail the run with the phase's
    close_to_open violation, followed by the raise, on both ranks. The raise alone
    keeps its `scenario_error`."""
    real_read, real_verify = coord._read_mark, coord.PingPongScenario.verify
    final = threading.Event()
    served: list[str] = []

    def read_mark(path: str) -> tuple[bytes | Fault, Fault | None]:
        if final.is_set() and path.endswith("/ack"):
            later_error(kind, path)
        got, shut = real_read(path)
        if torn and path.endswith("/ack") and not served and isinstance(got, bytes):
            served.append(path)
            return got[:4], shut
        return got, shut

    def verify(self: coord.PingPongScenario, ctx: RunContext, params: Any) -> None:
        if ctx.rank.rank == 0:
            final.set()
        real_verify(self, ctx, params)

    monkeypatch.setattr(coord, "_read_mark", read_mark)
    monkeypatch.setattr(coord.PingPongScenario, "verify", verify)
    params = {"rounds": 4, "payload_size": 64, "pairing": "same_node", "timeout_s": 5}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    ack = f"{tmp_path}/prism-{record['run_id']}/pair0/ack"
    witness = (
        "close_to_open violated 1 of 9, first pair 0-1 round 1: ack read 4 of 8 "
        f"bytes at {ack}"
    )
    later = later_words(kind, ack)
    assert (
        codes,
        *_kept(record, witness if torn else None, f"rank 0 {later}" if torn else later),
    ) == (
        [4, 4],
        "verify_mismatch" if torn else "scenario_error",
        0,
        True,
    )


def test_pingpong_partner_without_a_round_skips_its_final_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partner whose wait for flag 1 timed out read no round, so it has nothing
    to read the data file again for, and a final read that would fail never runs."""
    real_wait = coord._await_round

    def late_wait(path: str, k: int, *args: Any) -> int | Fault | None:
        held = real_wait(path, k, *args)
        return None if path.endswith("flag") and k == 1 else held

    real_verify = coord.PingPongScenario.verify

    def verify(self: coord.PingPongScenario, ctx: RunContext, params: Any) -> None:
        if ctx.rank.rank == 1:
            monkeypatch.setattr(
                coord,
                "read_into_and_close",
                lambda path, _: (Fault("read", "EIO", str(path)), None),
            )
        real_verify(self, ctx, params)

    monkeypatch.setattr(coord, "_await_round", late_wait)
    monkeypatch.setattr(coord.PingPongScenario, "verify", verify)
    params = {"rounds": 4, "payload_size": 64, "pairing": "same_node"}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    message = "close_to_open inconclusive, 1 of 1 timed out, first pair 0-1 round 1"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": message + ": timed out",
            "rank": 1,
            "capability": None,
        },
    )


def test_visibility_late_success_is_no_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first try for n2 starts in time and finds the file after timeout_s.
    real = coord._visible
    clock = SteppedClock()

    def late(directory: str, met: Any, poll: Any, names: list[str]) -> object:
        if "n2" in names:
            clock.step(60 * 10**9)
        return real(directory, met, poll, names)

    monkeypatch.setattr(coord, "_visible", late)
    params = {"rounds": 3, "pairing": "same_node", "timeout_s": 30}
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, clock=clock
    )
    [check] = record["semantics"]
    assert (codes, check["checked"], check["violations"]) == ([0, 0], 3, 0)


@pytest.mark.parametrize(
    ("step", "pollers", "visible", "timeouts"),
    [
        # The try for n2 starts in time and returns after `timeout_s`: a success
        # in the check and a delay sample in the hazard.
        pytest.param("seeing_try", 1, (3, 0), 0, id="returns-late"),
        # The try for n2 starts in time, misses, and returns after `timeout_s`,
        # so the try that sees it starts past the deadline: late in both.
        pytest.param("missed_try", 1, (3, 1), 1, id="starts-late"),
        # The poll for n2 starts 60 s after the partner's clock reading at the end
        # of the barrier, so its first try is late although it sees the change.
        pytest.param("poll_start", 1, (3, 1), 1, id="poll-starts-late"),
        # Each of 2 pollers judges its own poll of every round by the same rule.
        pytest.param(
            "seeing_try",
            2,
            (6, 0),
            0,
            id="returns-late-2-pollers",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            "missed_try",
            2,
            (6, 2),
            2,
            id="starts-late-2-pollers",
            marks=pytest.mark.integration,
        ),
        # Each poller starts its poll for n2 60 s after the partner's reading, as
        # when the handoff to the poller takes that long: late in both.
        pytest.param(
            "poll_start",
            2,
            (6, 2),
            2,
            id="handed-off-late-2-pollers",
            marks=pytest.mark.integration,
        ),
    ],
)
def test_visibility_judges_a_poll_by_its_last_try_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    pollers: int,
    visible: tuple[int, int],
    timeouts: int,
) -> None:
    """`visible_within_timeout` and the `timeouts` of `stale_read` judge a poll by
    when its last try started, against a deadline `timeout_s` after the partner's
    clock reading at the end of the barrier that follows the change. Under
    `pollers_per_rank=2` the partner hands that reading to each forked poller
    before the poller starts its poll, so the handoff counts against `timeout_s`.
    The pollers of a round meet before the clock steps once and meet again
    after it, so the step falls at the same point of every poller's poll. The
    cases of 2 pollers fork them, so their ranks run as processes, and they are
    integration tests."""
    real_visible = coord._visible
    real_poll = coord.VisibilityScenario._poll
    clock = SteppedClock()
    meet = multiprocessing.get_context("fork").Barrier(pollers)
    stepped = [False]

    def step_once() -> None:
        if meet.wait(timeout=HANG_S) == 0:
            clock.step(60 * 10**9)
        meet.wait(timeout=HANG_S)

    def late(directory: str, met: Any, poll: Any, names: list[str]) -> object:
        if step != "poll_start" and "n2" in names and not stepped[0]:
            stepped[0] = True
            step_once()
            if step == "missed_try":
                return list(names)
        return real_visible(directory, met, poll, names)

    def handed_off(
        self: Any, ctx: Any, params: Any, rec: Any, k: int, *ab: int
    ) -> None:
        if step == "poll_start" and k == 2:
            step_once()
        real_poll(self, ctx, params, rec, k, *ab)

    monkeypatch.setattr(coord, "_visible", late)
    monkeypatch.setattr(coord.VisibilityScenario, "_poll", handed_off)
    params = {
        "rounds": 3,
        "pairing": "same_node",
        "timeout_s": 30,
        "pollers_per_rank": pollers,
    }
    codes, record = run_ranks(
        "coord.visibility",
        tmp_path,
        params,
        2,
        monkeypatch,
        clock=clock,
        ranks=run_process_ranks if pollers > 1 else run_thread_ranks,
    )
    [check] = record["semantics"]
    [phase] = [p for p in record["phases"] if p["name"] == "visibility"]
    read = phase["hazards"]["stale_read"]
    assert (codes, (check["checked"], check["violations"])) == ([0, 0], visible)
    assert (read["polls"], read["timeouts"]) == (visible[0], timeouts)


@pytest.mark.parametrize(
    ("readings", "expected"),
    [
        pytest.param(
            (0, 400_000, 3_010_000_000, 3_011_000_000),
            (3_009_600_000, 3_011_000_000, 1_400_000, 1_000_000),
            id="D1",
        ),
        pytest.param(
            (0, 10_000_000, 11_000_000, 111_000_000),
            (1_000_000, 111_000_000, 110_000_000, 100_000_000),
            id="D2-read-takes-effect-late",
        ),
        pytest.param(
            (0, 500_000, 600_000, 800_000),
            (100_000, 800_000, 700_000, 200_000),
            id="D3",
        ),
        pytest.param(
            (0, 500_000, 400_000, 800_000),
            (0, 800_000, 800_000, 400_000),
            id="clip",
        ),
    ],
)
def test_bracket(
    readings: tuple[int, int, int, int], expected: tuple[int, int, int, int]
) -> None:
    assert bracket(*readings) == expected


def test_poll_tally_counts_polls_not_tries() -> None:
    tally = PollTally()
    where = "reader r1 board b0 round 0"
    tally.add(0, 400_000, 10, (3_010_000_000, 3_011_000_000), 120 * 10**9, where)
    tally.window(0, 400_000)
    # log2-linear-32 by hand: 3_009_600_000 and 3_011_000_000 have 32 bits, so
    # s = 26 and both fall in 32 * 26 + 44; 1_400_000 in 32 * 15 + 42;
    # 1_000_000 in 32 * 14 + 61; the 400_000 publish window in 32 * 13 + 48.
    assert tally.doc({}) == {
        "polls": 1,
        "first_try_stale": 1,
        "stale_tries": 10,
        "timeouts": 0,
        "tries": 0,
        "estale": 0,
        "faults": {},
        "delay_lower": {"scheme": "log2-linear-32", "counts": {876: 1}},
        "delay_upper": {"scheme": "log2-linear-32", "counts": {876: 1}},
        "width": {"scheme": "log2-linear-32", "counts": {522: 1}},
        "try": {"scheme": "log2-linear-32", "counts": {509: 1}},
        "publish_window": {"scheme": "log2-linear-32", "counts": {464: 1}},
        "witness": {},
        "stale_first": (
            "reader r1 board b0 round 0: 10 stale tries, seen at most 3.01 s after "
            "the publish"
        ),
    }


def test_poll_tally_stale_first() -> None:
    deadline = 120 * 10**9
    tally = PollTally()
    tally.add(0, 400_000, 0, (1_000_000, 1_100_000), deadline, "r1 b0 round 1")
    tally.add(
        0, 100_000_000, 3, (3_010_000_000, 3_011_000_000), deadline, "r1 b0 round 2"
    )
    tally.add(0, 400_000, 1, None, deadline, "r1 b0 round 3")
    late = PollTally()
    late.add(0, 400_000, 1, (deadline, deadline + 1), deadline, "r1 b0 round 1")
    # A try that started 1 ns before the deadline sees the change in time, however
    # late it returns.
    slow = PollTally()
    slow.add(0, 400_000, 1, (deadline - 1, deadline + 10**9), deadline, "r1 b0 round 1")
    assert (tally.doc({})["stale_first"], late.doc({})["stale_first"]) == (
        "r1 b0 round 2: 3 stale tries, seen at most 3.01 s after the publish",
        "r1 b0 round 1: 1 stale try, not seen by the deadline",
    )
    assert (late.timeouts, slow.timeouts, slow.doc({})["stale_first"]) == (
        1,
        0,
        "r1 b0 round 1: 1 stale try, seen at most 121 s after the publish",
    )
    assert "stale_first" not in PollTally().doc({})


def _poll_doc(
    polls: int, stale: int, timeouts: int, tries: int, upper: dict[str, int]
) -> dict[str, Any]:
    """Return the fields of a reader's raw poll doc that `stale_read` reads, with
    the histogram keyed by text, as JSON keys it."""
    return {
        "polls": polls,
        "first_try_stale": stale,
        "timeouts": timeouts,
        "tries": tries,
        "delay_upper": {"scheme": "log2-linear-32", "counts": upper},
        "witness": {},
    }


def test_stale_read_known_answer() -> None:
    # Bucket 876 holds 2.99 s and its largest ns is 3_019_898_879; bucket 550 holds
    # 2.5 ms. Rank 4 of 8 falls in 876, and 8 polls are too few for a p99.
    first = "r1 b0 round 0: 9 stale tries, seen at most 3.02 s after the publish"
    a = _poll_doc(4, 4, 0, 40, {"876": 4}) | {"stale_first": first}
    b = _poll_doc(4, 2, 0, 10, {"550": 2, "876": 2}) | {"stale_first": "later"}
    assert stale_read([a, b], "stat").model_dump() == {
        "method": "stat",
        "polls": 8,
        "first_try_stale": 6,
        "first_try_stale_share": 0.75,
        "timeouts": 0,
        "delay_p50_ns": 3_019_898_879,
        "delay_p99_ns": None,
        "delay_max_ns": 3_019_898_879,
        "delay_censored": [],
        "pollers": 2,
        "poller_spread": 4.0,
        "witness": first,
        "missed_by_p99_ns": None,
        "lost_wakeups": None,
    }


@pytest.mark.parametrize(
    ("late", "expected"),
    [(2, 1_006_632_959), (1, None)],
    ids=["p99-in-bucket-827", "below-100-seen-polls"],
)
def test_stale_read_missed_by_and_lost_wakeups(late: int, expected: int | None) -> None:
    # coord.visibility docs: 98 seen polls whose first try saw the change, bucket 0,
    # and `late` seen in bucket 827, whose largest ns is 1_006_632_959. Rank 99 of
    # 100 falls in 827; 99 seen polls are too few for a p99.
    def doc(missed: dict[str, int], lost: int) -> dict[str, Any]:
        seen = sum(missed.values())
        return _poll_doc(seen, 0, 0, seen, {"550": seen}) | {
            "missed_by": {"scheme": "log2-linear-32", "counts": missed},
            "lost_wakeups": lost,
        }

    docs = [doc({"0": 50}, 2), doc({"0": 48, "827": late}, 1)]
    read = stale_read(docs, "dir mtime")
    assert (read.missed_by_p99_ns, read.lost_wakeups) == (expected, 3)


def test_stale_read_without_messaging_fields_loads() -> None:
    """A record written before `missed_by_p99_ns` and `lost_wakeups` loads with
    both None."""
    old = stale_read([_poll_doc(4, 0, 0, 4, {"550": 4})], "open").model_dump()
    del old["missed_by_p99_ns"], old["lost_wakeups"]
    loaded = StaleRead.model_validate(old)
    assert (loaded.missed_by_p99_ns, loaded.lost_wakeups) == (None, None)


def test_stale_read_censored() -> None:
    # Two of four polls timed out, so the max ranks among them, while rank 2 of 4,
    # the p50, is a seen poll. Four polls are below the p99's floor, not censored.
    read = stale_read([_poll_doc(4, 0, 2, 4, {"550": 2})], "open")
    assert (
        read.delay_p50_ns,
        read.delay_p99_ns,
        read.delay_max_ns,
        read.delay_censored,
        read.poller_spread,
        read.witness,
    ) == (2_555_903, None, None, ["max"], None, None)


def test_stale_read_race_phase() -> None:
    # A race doc holds no polls, so only the readers' tries say anything: the most
    # over the lower median, 128. A reader that made no try is no poller.
    docs = [_poll_doc(0, 0, 0, n, {}) for n in (30000, 45, 128, 310, 0)]
    read = stale_read(docs, "stat")
    assert (
        read.polls,
        read.first_try_stale_share,
        read.delay_p50_ns,
        read.delay_max_ns,
        read.pollers,
        read.poller_spread,
    ) == (0, None, None, None, 4, 30000 / 128)


def test_visibility_raw_side_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = {"rounds": 20, "pairing": "same_node", "duration_s": None}
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    raw = tmp_path / "out" / f"{record['run_id']}-coord"
    doc = json.loads((raw / "r1-visibility.json").read_text())
    assert (codes, sorted(p.name for p in raw.iterdir())) == (
        [0, 0],
        ["r1-visibility.json"],
    )
    assert (doc["polls"], doc["timeouts"], doc["witness"]) == (20, 0, {})
    assert sum(doc["delay_upper"]["counts"].values()) == 20


def test_timed_poll_waits_before_each_try() -> None:
    # The wait before each try sees the first try's start, and a wait is never cut
    # short: the try at 120 s, the first at or past the 90 s deadline, is the last.
    clock = FakeClock()
    starts: list[int] = []
    waits: list[int | None] = []

    def probe() -> bool:
        starts.append(clock.now_ns())
        return False

    def wait(first: int | None) -> None:
        waits.append(first)
        clock.advance(40 * 10**9)

    got = coord._timed_poll(probe, 90 * 10**9, clock, lambda fault: None, wait)
    assert (got, starts, waits) == (
        (3, 0, None, True, 40_000_000_000),
        [40_000_000_000, 80_000_000_000, 120_000_000_000],
        [None, 40_000_000_000, 40_000_000_000],
    )


def test_cadence_waits_for_the_first_tries_grid(tmp_path: Path) -> None:
    # The first try waits the 30 ns offset, to 1,030. A try that ends at 1,280
    # waits for 1,330, the next time 1,030 + j * 100, not 100 after its end.
    clock = FakeClock(1000)
    ctx = RunContext(_ranks(1, 2, 2), LocalComm(), clock, clock.advance, tmp_path, "r")
    coord._cadence(ctx, 100, 30, None)
    first = clock.now_ns()
    clock.advance(250)
    coord._cadence(ctx, 100, 30, first)
    assert (first, clock.now_ns()) == (1030, 1330)


def test_visibility_poll_interval_splits_cadence_from_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each rank's clock moves only by its sleeps and 1 ns per reading, and each
    # step of a round sleeps 1 s after its agreement, between the readings around
    # the round's change, which no cadence wait holds. Rank 1's generator draws
    # first waits of 262,753,297, 936,739,779 and 286,263,231 ns, in buckets 766,
    # 823 and 770. The first try for n1 misses, so the next one starts 1 s later,
    # in bucket 827, and that poll lasts 1.94 s, its two sleeps without the
    # steps'. The first try for n2 sees the file but returns 100 s later, past
    # the 90 s timeout. It started in time, so it is no timeout and gives a delay
    # sample and its missed_by sample of 0.
    real_step = RunContext.step

    def slow_step(
        self: RunContext,
        fn: Callable[[], Any],
        combine: Callable[[list[Any]], Any] | None = None,
    ) -> Any:
        got = real_step(self, fn) if combine is None else real_step(self, fn, combine)
        self.sleep(10**9)
        return got

    monkeypatch.setattr(RunContext, "step", slow_step)
    clocks: dict[str, TickingClock] = {}

    def own_clock() -> TickingClock:
        clock = clocks[threading.current_thread().name] = TickingClock()
        return clock

    real = coord._visible
    missed: list[str] = []

    def miss_n1_once_and_stall_n2(
        directory: str, met: Any, poll: Any, names: list[str]
    ) -> object:
        if "n1" in names and not missed:
            missed.append("n1")
            return names
        if "n2" in names:
            clocks[threading.current_thread().name].advance(100 * 10**9)
        return real(directory, met, poll, names)

    monkeypatch.setattr(coord, "_visible", miss_n1_once_and_stall_n2)
    params = {
        "rounds": 3,
        "pairing": "same_node",
        "duration_s": None,
        "poll_interval_ms": 1000,
    }
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, own_clock=own_clock
    )
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r1-visibility.json"
    doc = json.loads(raw.read_text())
    [phase] = record["phases"]
    assert (codes, doc["timeouts"], doc["cadence_wait"], doc["missed_by"]) == (
        [0, 0],
        0,
        {"scheme": "log2-linear-32", "counts": {"766": 1, "770": 1, "823": 1}},
        {"scheme": "log2-linear-32", "counts": {"0": 2, "827": 1}},
    )
    assert (phase["ops"], 10**9 < phase["latency"]["p50_ns"] < 2 * 10**9) == (3, True)


def test_visibility_stonewall_refused_only_for_growing_listings() -> None:
    """A stonewall is refused where a poll lists a directory that grows by one
    file every round: scandir under create and nested_create, which grow the
    pair's directory or sub/, and dir_mtime under create, the one event that
    grows the pair's directory, which is all it lists."""
    refused = set()
    for poll in ("open", "scandir", "stat", "dir_mtime"):
        for event in ("create", "delete", "touch", "nested_create"):
            params = {"poll": poll, "event": event}
            try:
                coord.VisibilityParams.model_validate(params | {"duration_s": 1})
            except ValidationError:
                refused.add((poll, event))
            coord.VisibilityParams.model_validate(params | {"duration_s": None})
    assert refused == {
        ("scandir", "create"),
        ("scandir", "nested_create"),
        ("dir_mtime", "create"),
    }


def test_visibility_params_accept_an_interval_of_half_the_timeout() -> None:
    assert coord.VisibilityParams(poll_interval_ms=45000).poll_interval_ms == 45000


class _Creator(LocalComm):
    """Rank 1's comm in a world of two whose rank 0 creates `n<k>` in `pair`, as
    each `ctx.step` of a round meets it. A step's gather moves `clock` 20 ns and
    returns None, as a gather off rank 0 does, and the gather of the step of a
    round's change, whose doc is None, creates the round's file. The step's two
    broadcasts then give the agreement, no failure and no rank's part raised, and
    what rank 0 made of the docs: True, a round both ranks want, for a doc of
    True, and both docs otherwise."""

    def __init__(self, pair: Path, clock: FakeClock) -> None:
        self.pair, self.clock, self.round = pair, clock, 0
        self.answers: list[Any] = []

    def gather(self, obj: Any, keep_late: bool = False) -> Any:
        self.clock.advance(20)
        doc = obj[2]
        if doc is None:
            (self.pair / f"n{self.round}").touch()
            self.round += 1
        self.answers = [[None, False], True if doc is True else [doc, doc]]
        return None

    def broadcast(self, obj: Any) -> Any:
        return self.answers.pop(0)


def test_visibility_brackets_each_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each round, `a` reads t, the gathers of the round's two steps move the clock
    # 40 ns to `b`, and the one try reads t + 40 before and t + 43 after, so the
    # bracket is [max(0, 40 - 40), 43 - 0], 43 wide.
    clock = FakeClock()
    pair = tmp_path / "prism-r" / "pair0"
    pair.mkdir(parents=True)
    ctx = RunContext(
        _ranks(1, 2, 2), _Creator(pair, clock), clock, lambda ns: None, tmp_path, "r"
    )
    real = coord._visible

    def try_3ns(directory: str, met: Any, poll: Any, names: list[str]) -> object:
        clock.advance(3)
        return real(directory, met, poll, names)

    monkeypatch.setattr(coord, "_visible", try_3ns)
    params = coord.VisibilityParams(rounds=2, pairing="same_node")
    scenario = coord.VisibilityScenario()
    scenario.setup(ctx, params)
    [phase] = scenario.phases(params)
    rec = Recorder(FakeClock(), rank=1, name=phase.name, kind=phase.kind, t0_ns=0)
    scenario.run_phase(phase, ctx, params, rec)
    # In the runner's order: the calls deferred to `t1`, then those to the end of
    # the phase's readings.
    for call in [*ctx.deferred_calls, *ctx.next_calls]:
        call()
    doc = ctx.raw_docs["visibility"]
    assert {
        k: doc[k]["counts"] for k in ("delay_lower", "delay_upper", "width", "try")
    } == {
        "delay_lower": {0: 2},
        "delay_upper": {43: 2},
        "width": {43: 2},
        "try": {3: 2},
    }


def _polls_on_one_clock(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Return the `clock` and `sleep` for `run_ranks` that put every rank of a
    `coord.visibility` run on one `SharedClock`, and move it 10 ms after each try
    of a poll that misses its change or meets a storage error. Only missed tries
    then run a poll's `timeout_s` out, so a host that stalls a rank moves no
    reading. The clock lives in memory shared with forked pollers, whose tries
    move it too."""
    clock = SharedClock()
    real = coord._timed_poll

    def timed(
        probe: Callable[[], bool | Fault],
        deadline: int,
        on: Clock,
        met: Callable[[Fault], None],
        wait: Callable[[int | None], None] | None = None,
    ) -> tuple[int, int, tuple[int, int] | None, bool, int]:
        def tried() -> bool | Fault:
            got = probe()
            if got is not True:
                clock.advance(10 * MS)
            return got

        return real(tried, deadline, on, met, wait)

    monkeypatch.setattr(coord, "_timed_poll", timed)
    return {"clock": clock, "sleep": clock.advance}


def test_visibility_witness_names_the_first_late_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = coord._visible
    monkeypatch.setattr(
        coord,
        "_visible",
        lambda d, met, poll, names: (
            names if "n2" in names else real(d, met, poll, names)
        ),
    )
    params = {"rounds": 4, "pairing": "same_node", "timeout_s": 0.05}
    timing = _polls_on_one_clock(monkeypatch)
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, **timing
    )
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r1-visibility.json"
    doc = json.loads(raw.read_text())
    assert (codes, doc["polls"], doc["timeouts"], doc["witness"]) == (
        [0, 0],
        4,
        1,
        {
            "visible_within_timeout": {
                "kind": "missing",
                "text": "pair0/n2 not visible within 0.05 s",
            }
        },
    )
    assert sum(doc["delay_upper"]["counts"].values()) == 3


@pytest.mark.parametrize(
    ("poll", "method", "opens", "lists", "stats", "mtime_reads", "gate_opens"),
    [
        ("open", "open", 5, 1, 5, 0, 0),
        ("scandir", "listing", 0, 6, 5, 0, 0),
        ("stat", "name stat", 0, 1, 10, 0, 0),
        ("dir_mtime", "dir mtime", 0, 6, 5, 10, 5),
    ],
)
def test_visibility_polls_make_their_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    poll: str,
    method: str,
    opens: int,
    lists: int,
    stats: int,
    mtime_reads: int,
    gate_opens: int,
) -> None:
    # Each poll's one try sees the file. Every partner stats the round's file
    # once to prime its lookup cache, and the stat poll's try stats it again.
    # Only dir_mtime reads the directory's mtime, once to prime each round and
    # once per try, and its try lists the directory because the round's create
    # changed the mtime. The directory's entry count stands in for its mtime,
    # since a coarse kernel timestamp may not move between a prime and a create.
    # The initiator lists the directory once more, in verify.
    listed: list[str] = []
    opened: list[str] = []
    statted: list[str] = []
    read: list[str] = []
    real_list, real_open, real_stat = faults.listed_names, os.open, os.stat

    def list_names(path: str) -> tuple[list[str], Fault | None]:
        listed.append(PurePath(path).name)
        return real_list(path)

    def open_(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if re.search(r"pair0/n\d+$", str(path)) and flags & os.O_ACCMODE == os.O_RDONLY:
            opened.append(str(path))
        return real_open(path, flags, *args, **kwargs)

    def stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if re.search(r"pair0/n\d+$", str(path)):
            statted.append(str(path))
        return real_stat(path, *args, **kwargs)

    def dir_mtime(directory: str) -> int:
        read.append(PurePath(directory).name)
        return len(os.listdir(directory))

    monkeypatch.setattr(coord, "listed_names", list_names)
    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(coord, "_dir_mtime", dir_mtime)
    params = {"rounds": 5, "pairing": "same_node", "duration_s": None, "poll": poll}
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r1-visibility.json"
    doc = json.loads(raw.read_text())
    [phase] = record["phases"]
    [check] = record["semantics"]
    assert (codes, check["checked"], check["violations"]) == ([0, 0], 5, 0)
    assert (
        phase["ops"],
        phase["hazards"]["stale_read"]["method"],
        len(opened),
        listed,
        len(statted),
        read,
    ) == (5, method, opens, ["pair0"] * lists, stats, ["pair0"] * mtime_reads)
    assert {
        k: doc[k]
        for k in ("tries", "gate_opens", "lost_wakeups", "mtime_equal_timeouts")
    } == {
        "tries": 5,
        "gate_opens": gate_opens,
        "lost_wakeups": 0,
        "mtime_equal_timeouts": 0,
    }


def _no_close_fault(fault: Fault) -> None:
    raise AssertionError(fault.text)


def test_visible_stat_finds_the_name(tmp_path: Path) -> None:
    absent = coord._visible(str(tmp_path), _no_close_fault, "stat", ["n0", "n1"])
    (tmp_path / "n0").touch()
    seen = coord._visible(str(tmp_path), _no_close_fault, "stat", ["n0", "n1"])
    assert (absent, seen) == (["n0", "n1"], ["n1"])


def test_dir_mtime_reads_the_directory_mtime(tmp_path: Path) -> None:
    os.utime(tmp_path, ns=(1_000_000_000, 2_000_000_000))
    missing = str(tmp_path / "gone")
    assert (coord._dir_mtime(str(tmp_path)), coord._dir_mtime(missing)) == (
        2_000_000_000,
        Fault("stat", "ENOENT", missing),
    )


@pytest.mark.parametrize(
    ("names", "expected", "opens", "lost_wakeups"),
    [
        pytest.param([], (4, 0, None, True), 1, 1, id="lost-wakeup"),
        pytest.param(["n0"], (0, 0, (0, 20_000_000), True), 1, 0, id="seen"),
    ],
)
def test_mtime_gate_lists_once_per_mtime_change(
    monkeypatch: pytest.MonkeyPatch,
    names: list[str],
    expected: tuple[int, int, tuple[int, int] | None, bool],
    opens: int,
    lost_wakeups: int,
) -> None:
    # Each mtime read takes 20 ms and finds 200, not the primed 100, so the first
    # try lists the directory and keeps 200. When that listing misses n0, the
    # tries at 20, 40, and 60 ms find the mtime unchanged and list nothing, and
    # the try at 60 ms, the first at or past the 50 ms deadline, ends the poll.
    clock = FakeClock()
    listed: list[str] = []

    def dir_mtime(directory: str) -> int:
        clock.advance(20_000_000)
        return 200

    def list_names(directory: str) -> tuple[list[str], None]:
        listed.append(directory)
        return names, None

    monkeypatch.setattr(coord, "_dir_mtime", dir_mtime)
    monkeypatch.setattr(coord, "listed_names", list_names)
    gate = coord._MtimeGate("pair0", last=100)
    look = coord._all_seen(
        functools.partial(coord._visible, "pair0", _no_close_fault, "scandir"), ["n0"]
    )
    probe = functools.partial(gate.probe, look)
    got = coord._timed_poll(probe, 50_000_000, clock, lambda fault: None)
    assert (got[:4], listed, gate.opens, gate.lost_wakeups, gate.last) == (
        expected,
        ["pair0"],
        opens,
        lost_wakeups,
        200,
    )


_EIO = Fault("stat", "EIO", "pair0")


@pytest.mark.parametrize(
    ("steps", "mtimes", "listings", "returned", "counted"),
    [
        pytest.param(["prime"], [100, 100], [["n0"]], None, 1, id="unmoved"),
        pytest.param(["prime"], [100, 100], [[]], None, 0, id="not-listed"),
        pytest.param(["prime"], [100, 300], [["n0"]], None, 0, id="moved-late"),
        pytest.param(["prime"], [100, _EIO], [["n0"]], _EIO, 0, id="stat-fault"),
        pytest.param(
            ["prime", "probe"],
            [100, 200, 200],
            [[], ["n0"]],
            None,
            0,
            id="lost-wakeup",
        ),
        pytest.param(
            ["probe", "prime"],
            [200, 200, 200],
            [["n0"], ["n0"]],
            None,
            1,
            id="reprimed",
        ),
    ],
)
def test_mtime_gate_diagnoses_an_unmoved_mtime(
    monkeypatch: pytest.MonkeyPatch,
    steps: list[str],
    mtimes: list[int | Fault],
    listings: list[list[str]],
    returned: Fault | None,
    counted: int,
) -> None:
    # After a timed-out poll, diagnose counts a create that left the mtime at the
    # primed value while the listing shows the file, and not a lost wake-up of a
    # gate that opened since the round's prime. A failed mtime read is returned.
    next_mtime, next_listing = iter(mtimes), iter(listings)
    monkeypatch.setattr(coord, "_dir_mtime", lambda d: next(next_mtime))
    monkeypatch.setattr(coord, "listed_names", lambda d: (next(next_listing), None))
    gate = coord._MtimeGate("pair0")
    look = coord._all_seen(
        functools.partial(coord._visible, "pair0", _no_close_fault, "scandir"), ["n0"]
    )
    for step in steps:
        _ = gate.prime() if step == "prime" else gate.probe(look)
    assert (gate.diagnose(look), gate.equal_timeouts) == (returned, counted)


def test_dir_mtime_diagnostic_lies_inside_the_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The mtime never moves and each read of it steps the clock 1 s. A poll's
    # tries start at 0, 1, 2, and 3 s, the last past the 2.5 s timeout, and the
    # diagnostic's read ends the span at 5 s. The priming read between ops adds
    # nothing to it.
    clock = SharedClock()

    def unmoved(directory: str) -> int:
        clock.advance(10**9)
        return 0

    monkeypatch.setattr(coord, "_dir_mtime", unmoved)
    params = {
        "rounds": 2,
        "pairing": "same_node",
        "duration_s": None,
        "poll": "dir_mtime",
        "timeout_s": 2.5,
    }
    codes, record = run_ranks(
        "coord.visibility",
        tmp_path,
        params,
        2,
        monkeypatch,
        sleep=clock.advance,
        clock=clock,
    )
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r1-visibility.json"
    doc = json.loads(raw.read_text())
    [phase] = record["phases"]
    [check] = record["semantics"]
    latency = phase["latency"]
    within = 5 * 10**9 <= latency["min_ns"] <= latency["max_ns"] < 6 * 10**9
    assert (codes, phase["ops"], within, check["violations"]) == ([0, 0], 2, True, 2)
    assert (doc["timeouts"], doc["gate_opens"], doc["mtime_equal_timeouts"]) == (
        2,
        0,
        2,
    )


def test_dir_mtime_undecided_poll_is_not_diagnosed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each mtime read steps the clock 1 s. The prime reads 0, and the tries at 0,
    # 1, 2, and 3 s meet ESTALE, so the poll ends undecided past the 2.5 s timeout
    # and no read would follow. A diagnostic would read 0 and find n0 listed.
    clock = SharedClock()
    reads = itertools.count()

    def stale_tries(directory: str) -> int | Fault:
        clock.advance(10**9)
        return Fault("stat", "ESTALE", directory) if 1 <= next(reads) <= 4 else 0

    monkeypatch.setattr(coord, "_dir_mtime", stale_tries)
    params = {
        "rounds": 1,
        "pairing": "same_node",
        "duration_s": None,
        "poll": "dir_mtime",
        "timeout_s": 2.5,
    }
    codes, record = run_ranks(
        "coord.visibility",
        tmp_path,
        params,
        2,
        monkeypatch,
        sleep=clock.advance,
        clock=clock,
    )
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r1-visibility.json"
    doc = json.loads(raw.read_text())
    assert (codes, next(reads), doc["polls"], doc["faults"]) == (
        [0, 0],
        5,
        0,
        {"stat ESTALE": 4},
    )
    assert doc["mtime_equal_timeouts"] == 0


def _partner_doc(root: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Return rank 1's raw `coord.visibility` doc of the run `record` under `root`."""
    raw = root / "out" / f"{record['run_id']}-coord" / "r1-visibility.json"
    doc: dict[str, Any] = json.loads(raw.read_text())
    return doc


def _entries_as_mtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `_dir_mtime` read a directory's entry count, which a create or a
    removal in it moves at once, as a coarse kernel timestamp may not."""
    monkeypatch.setattr(coord, "_dir_mtime", lambda d: len(os.listdir(d)))


@pytest.mark.parametrize(
    ("event", "poll"),
    [
        (event, poll)
        for event in ("create", "delete", "touch", "nested_create")
        for poll in ("open", "stat", "scandir", "dir_mtime")
        if poll != "dir_mtime" or event in ("create", "delete")
    ],
)
def test_visibility_events_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event: str, poll: str
) -> None:
    # Every poll sees its round's change, and the initiator's verify finds each
    # change it made. A touch or a create in sub/ leaves the pair directory as it
    # was, so a dir_mtime poll never sees it, as the controls test shows.
    _entries_as_mtime(monkeypatch)
    params = {
        "rounds": 5,
        "pairing": "same_node",
        "duration_s": None,
        "event": event,
        "poll": poll,
    }
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    doc = _partner_doc(tmp_path, record)
    [check] = record["semantics"]
    assert (codes, record["phases"][0]["ops"], check["checked"]) == ([0, 0], 5, 5)
    assert {
        k: doc[k] for k in ("polls", "timeouts", "faults", "gone_by_estale", "unprimed")
    } == {"polls": 5, "timeouts": 0, "faults": {}, "gone_by_estale": 0, "unprimed": 0}
    assert "pollers" not in doc


@pytest.mark.parametrize(
    ("event", "kind", "text"),
    [
        ("touch", "older", "pair0/m showed no mtime of round 0 within 0.05 s"),
        ("nested_create", "missing", "pair0/sub/n0 not visible within 0.05 s"),
    ],
)
def test_visibility_controls_never_see(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event: str, kind: str, text: str
) -> None:
    # On real calls the pair directory's mtime never moves, so every poll times
    # out, and since the directory's own entries never change no timeout is
    # counted as an unmoved mtime.
    params = {
        "rounds": 3,
        "pairing": "same_node",
        "duration_s": None,
        "event": event,
        "poll": "dir_mtime",
        "timeout_s": 0.05,
    }
    timing = _polls_on_one_clock(monkeypatch)
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, **timing
    )
    doc = _partner_doc(tmp_path, record)
    [check] = record["semantics"]
    assert (codes, check["checked"], check["violations"]) == ([0, 0], 3, 3)
    assert check["example"].startswith(f"{text}, mount options ")
    assert (doc["gate_opens"], doc["mtime_equal_timeouts"], doc["witness"]) == (
        0,
        0,
        {"visible_within_timeout": {"kind": kind, "text": text}},
    )


@pytest.mark.parametrize("poll", ["open", "stat"])
def test_visibility_delete_estale_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, poll: str
) -> None:
    # A removed d<k> raises ESTALE, as a stale NFS handle can. Each poll's one try
    # takes it as gone and counts it apart from the faults, so ESTALE neither
    # takes the op away nor reaches the check's faults.
    def estale(real: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def call(path: Any) -> Any:
            got = real(path)
            gone = isinstance(got, Fault) and got.errno == "ENOENT"
            return got._replace(errno="ESTALE") if gone else got

        return call

    monkeypatch.setattr(coord, "stat_size", estale(faults.stat_size))
    monkeypatch.setattr(coord, "open_fd", estale(faults.open_fd))
    params = {
        "rounds": 5,
        "pairing": "same_node",
        "duration_s": None,
        "event": "delete",
        "poll": poll,
    }
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    doc = _partner_doc(tmp_path, record)
    [check] = record["semantics"]
    assert (codes, record["phases"][0]["ops"]) == ([0, 0], 5)
    assert (check["checked"], check["violations"], check["faults"]) == (5, 0, {})
    assert (doc["gone_by_estale"], doc["estale"], doc["faults"]) == (5, 0, {})


@pytest.mark.parametrize(
    ("errno_name", "expected", "gone_by_estale"),
    [("ESTALE", [], 1), ("ENOENT", [], 0), ("EIO", "fault", 0)],
)
@pytest.mark.parametrize("poll", ["open", "stat"])
def test_gone_reads_estale_and_enoent_as_gone(
    monkeypatch: pytest.MonkeyPatch,
    poll: Literal["open", "stat"],
    errno_name: str,
    expected: object,
    gone_by_estale: int,
) -> None:
    fault = Fault(poll, errno_name, "pair0/d0")
    monkeypatch.setattr(coord, "stat_size", lambda path: fault)
    monkeypatch.setattr(coord, "open_fd", lambda path: fault)
    scenario = coord.VisibilityScenario()
    got = scenario._gone("pair0", _no_close_fault, poll, ["d0"])
    assert (got, scenario._gone_by_estale) == (
        fault if expected == "fault" else expected,
        gone_by_estale,
    )


@pytest.mark.parametrize("poll", ["open", "stat", "scandir"])
def test_gone_sees_a_present_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    poll: Literal["open", "stat", "scandir"],
) -> None:
    # A file still present is a stale try, and an open's fd is closed. Of two
    # names, only the one still present is left.
    (tmp_path / "d1").touch()
    opened: list[int] = []
    real = faults.open_fd

    def open_fd(path: str) -> int | Fault:
        fd = real(path)
        opened.extend([fd] if isinstance(fd, int) else [])
        return fd

    monkeypatch.setattr(coord, "open_fd", open_fd)
    scenario = coord.VisibilityScenario()
    assert scenario._gone(str(tmp_path), _no_close_fault, poll, ["d0", "d1"]) == ["d1"]
    for fd in opened:
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(fd)
    assert len(opened) == (poll == "open")


@pytest.mark.parametrize("poll", ["open", "stat", "scandir"])
def test_touched_needs_the_exact_mtime(
    tmp_path: Path, poll: Literal["open", "stat", "scandir"]
) -> None:
    # Round 0 sets 2001-09-09T01:46:41Z, and round 7 eight seconds after the base.
    # Only round 1's own mtime sees round 1, not an earlier or a later one, so of
    # two markers, m-r1 at round 1, only m-r2 is left while it holds another.
    marker = tmp_path / "m-r2"
    missing = str(tmp_path / "gone")
    marker.touch()
    (tmp_path / "m-r1").touch()
    os.utime(tmp_path / "m-r1", ns=(coord._round_mtime(1),) * 2)
    names = ["m-r1", "m-r2"]
    seen = []
    for k in (0, 1, 2):
        os.utime(marker, ns=(coord._round_mtime(k),) * 2)
        mtime = coord._round_mtime(1)
        seen.append(coord._touched(str(tmp_path), mtime, _no_close_fault, poll, names))
    mtime = coord._round_mtime(1)
    gone = coord._touched(str(tmp_path), mtime, _no_close_fault, poll, ["gone"])
    assert (coord._round_mtime(0), coord._round_mtime(7)) == (
        1_000_000_001_000_000_000,
        1_000_000_008_000_000_000,
    )
    assert seen == [["m-r2"], [], ["m-r2"]]
    assert (
        gone
        == {
            "open": Fault("open", "ENOENT", missing),
            "stat": Fault("stat", "ENOENT", missing),
            "scandir": ["gone"],
        }[poll]
    )


def test_touched_returns_an_fstat_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "m"
    marker.touch()

    def fstat(fd: int) -> os.stat_result:
        raise OSError(errno.EIO, "injected EIO")

    monkeypatch.setattr(os, "fstat", fstat)
    mtime = coord._round_mtime(0)
    got = coord._touched(str(tmp_path), mtime, _no_close_fault, "open", ["m"])
    monkeypatch.undo()
    assert got == Fault("fstat", "EIO", str(marker))


def test_visibility_delete_primes_outside_the_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each listing steps the clock 1 s, and the partner's listings never show d2,
    # so it gives up on d2 at the 2 s timeout and skips that round. Every publish
    # window and every op stays under 1 s, since the priming listing comes before
    # the clock reading that opens the window.
    clock = SharedClock()
    real = faults.listed_names

    def list_names(path: Any) -> tuple[list[str], Fault | None]:
        clock.advance(10**9)
        got, fault = real(path)
        return [n for n in got if n != "d2"], fault

    monkeypatch.setattr(coord, "listed_names", list_names)
    params = {
        "rounds": 5,
        "pairing": "same_node",
        "duration_s": None,
        "event": "delete",
        "poll": "stat",
        "timeout_s": 2,
    }
    codes, record = run_ranks(
        "coord.visibility",
        tmp_path,
        params,
        2,
        monkeypatch,
        sleep=clock.advance,
        clock=clock,
    )
    doc = _partner_doc(tmp_path, record)
    [phase] = record["phases"]
    [check] = record["semantics"]
    # Bucket 827 of log2-linear-32 starts at 1 s.
    windows = {int(b): n for b, n in doc["publish_window"]["counts"].items()}
    assert (codes, phase["ops"], check["checked"], check["violations"]) == (
        [0, 0],
        4,
        4,
        0,
    )
    assert (doc["unprimed"], doc["polls"], sum(windows.values())) == (1, 4, 5)
    assert (max(windows) < 827, phase["latency"]["max_ns"] < 10**9) == (True, True)


def test_visibility_delete_create_fault_ends_the_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The initiator's create of d1 fails, so the partner lists the directory only
    # for d0 and never waits out timeout_s for d1. Each listing steps the clock 1 s
    # past the 2 s timeout's start.
    clock = SteppedClock()
    listed: list[str] = []
    real = faults.listed_names

    def list_names(path: Any) -> tuple[list[str], Fault | None]:
        clock.step(10**9)
        listed.append(Path(path).name)
        return real(path)

    def fail(real: object, *args: object) -> None:
        raise OSError(errno.EIO, "injected EIO")

    monkeypatch.setattr(coord, "listed_names", list_names)
    _plant(monkeypatch, "_create", 2, fail)
    params = {"rounds": 4, "pairing": "same_node", "event": "delete", "timeout_s": 2}
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, clock=clock
    )
    assert (codes, record["error"], listed) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": "[Errno 5] injected EIO",
            "rank": 0,
            "capability": None,
        },
        ["pair0"],
    )


def test_visibility_delete_lag_is_late(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The partner's opens of d2 still find a file after the delete, as a client
    # that has not revalidated its cached name can.
    stand_in = tmp_path / "stand-in"
    stand_in.touch()
    real = faults.open_fd
    monkeypatch.setattr(
        coord,
        "open_fd",
        lambda path: real(stand_in if path.endswith("/d2") else path),
    )
    params = {
        "rounds": 4,
        "pairing": "same_node",
        "duration_s": None,
        "event": "delete",
        "timeout_s": 0.05,
    }
    timing = _polls_on_one_clock(monkeypatch)
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, **timing
    )
    doc = _partner_doc(tmp_path, record)
    [check] = record["semantics"]
    text = "pair0/d2 still present after 0.05 s"
    assert (codes, check["checked"], check["violations"]) == ([0, 0], 4, 1)
    assert check["example"].startswith(f"{text}, mount options ")
    assert doc["witness"] == {"visible_within_timeout": {"kind": "older", "text": text}}


@pytest.mark.parametrize(
    ("event", "perturb", "wrong"),
    [
        pytest.param(
            "create",
            lambda pair: (pair / "n1").unlink(),
            "pair0/n1 is missing, the initiator created it in round 1",
            id="missing",
        ),
        pytest.param(
            "nested_create",
            lambda pair: (pair / "sub" / "n1").unlink(),
            "pair0/sub/n1 is missing, the initiator created it in round 1",
            id="nested-missing",
        ),
        pytest.param(
            "delete",
            lambda pair: (pair / "d1").touch(),
            "pair0/d1 is still present, the initiator deleted it in round 1",
            id="present",
        ),
        pytest.param(
            "touch",
            lambda pair: os.utime(pair / "m", ns=(coord._round_mtime(0),) * 2),
            "pair0/m holds mtime 1000000001000000000 ns, the initiator set "
            "1000000005000000000 ns in round 4",
            id="mtime",
        ),
        pytest.param(
            "touch",
            lambda pair: (pair / "m").unlink(),
            "pair0/m is missing, the initiator created it in setup",
            id="marker-missing",
        ),
        pytest.param(
            "create",
            lambda pair: (pair / "extra").touch(),
            "pair0/extra is not a name any round created",
            id="extra",
        ),
    ],
)
def test_visibility_work_check_messages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    event: str,
    perturb: Callable[[Path], object],
    wrong: str,
) -> None:
    # A change to the pair directory after the phase, which the partner never
    # polls for, fails the run on the initiator's own listing.
    real = coord.VisibilityScenario.verify

    def verify(self: Any, ctx: RunContext, params: Any) -> Any:
        if self._seat.role == "initiator":
            perturb(self._seat.dir)
        return real(self, ctx, params)

    monkeypatch.setattr(coord.VisibilityScenario, "verify", verify)
    params = {"rounds": 5, "pairing": "same_node", "duration_s": None, "event": event}
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    error = record["error"]
    assert (codes, error["kind"]) == ([4, 4], "verify_mismatch")
    assert re.fullmatch(
        f"{re.escape(str(tmp_path))}/prism-[^/]+/{re.escape(wrong)}", error["message"]
    ), error["message"]


def _fail_listing(monkeypatch: pytest.MonkeyPatch, pair: Path) -> None:
    """Make every listing of `pair` fail with EIO."""
    real = faults.listed_names
    failing = Fault("listdir", "EIO", str(pair))
    monkeypatch.setattr(
        coord,
        "listed_names",
        lambda path: ([], failing) if Path(path) == pair else real(path),
    )


def _loop_marker(pair: Path) -> None:
    """Make `m` a symlink to itself, which `os.stat` fails with ELOOP and a
    listing still shows."""
    (pair / "m").unlink()
    (pair / "m").symlink_to("m")


@pytest.mark.parametrize(
    ("event", "plant", "wrong"),
    [
        pytest.param(
            "create",
            _fail_listing,
            "verify faults: listdir EIO 1, first listdir of {pair} raised EIO; 0 of "
            "1 directories checked",
            id="listing",
        ),
        pytest.param(
            "touch",
            lambda monkeypatch, pair: _loop_marker(pair),
            "verify faults: stat ELOOP 1, first stat of {pair}/m raised ELOOP; 0 of "
            "1 directories checked",
            id="marker-stat",
        ),
    ],
)
def test_visibility_work_check_storage_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    event: str,
    plant: Callable[[pytest.MonkeyPatch, Path], None],
    wrong: str,
) -> None:
    real = coord.VisibilityScenario.verify

    def verify(self: Any, ctx: RunContext, params: Any) -> Any:
        if self._seat.role == "initiator":
            plant(monkeypatch, self._seat.dir)
        return real(self, ctx, params)

    monkeypatch.setattr(coord.VisibilityScenario, "verify", verify)
    params = {"rounds": 5, "pairing": "same_node", "duration_s": None, "event": event}
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    error = record["error"]
    pair = f"{re.escape(str(tmp_path))}/prism-[^/]+/pair0"
    assert (codes, error["kind"]) == ([4, 4], "scenario_error")
    assert re.fullmatch(
        re.escape(wrong).replace(re.escape("{pair}"), pair), error["message"]
    ), error["message"]


@pytest.mark.parametrize(
    ("fail_listing", "kind", "wrong"),
    [
        pytest.param(
            False,
            "verify_mismatch",
            "{pair}/n1 is missing, the initiator created it in round 1",
            id="mismatch",
        ),
        pytest.param(
            True,
            "scenario_error",
            "verify faults: listdir EIO 1, first listdir of {pair} raised EIO; 0 of "
            "1 directories checked",
            id="fault",
        ),
    ],
)
def test_visibility_work_check_keeps_partner_faults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_listing: bool,
    kind: str,
    wrong: str,
) -> None:
    # The partner's first try for n1 meets EIO, and the initiator's work check
    # then fails too. Its error names its own finding first and the partner's
    # fault of the phase after it.
    real_verify, real_visible = coord.VisibilityScenario.verify, coord._visible
    met: list[str] = []

    def visible(directory: str, shut: Any, poll: Any, names: list[str]) -> object:
        if "n1" in names and not met:
            met.append("n1")
            return Fault("open", "EIO", f"{directory}/n1")
        return real_visible(directory, shut, poll, names)

    def verify(self: Any, ctx: RunContext, params: Any) -> Any:
        if self._seat.role == "initiator" and fail_listing:
            _fail_listing(monkeypatch, self._seat.dir)
        elif self._seat.role == "initiator":
            (self._seat.dir / "n1").unlink()
        return real_verify(self, ctx, params)

    monkeypatch.setattr(coord, "_visible", visible)
    monkeypatch.setattr(coord.VisibilityScenario, "verify", verify)
    params = {"rounds": 5, "pairing": "same_node", "duration_s": None}
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    error = record["error"]
    pair = f"{re.escape(str(tmp_path))}/prism-[^/]+/pair0"
    tail = (
        "; rank 1 also failed, io_error: visibility faults: open EIO 1, first "
        "partner r1 pair0/n1 round 1: open of {pair}/n1 raised EIO; 5 of 5 polls "
        "checked"
    )
    assert (codes, error["kind"]) == ([4, 4], kind)
    assert re.fullmatch(
        re.escape(wrong + tail).replace(re.escape("{pair}"), pair), error["message"]
    ), error["message"]


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize("extra", [True, False])
def test_visibility_touch_judges_the_listing_before_the_marker_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: bool, kind: str
) -> None:
    """Under `touch`, a name in the pair directory that the initiator never made
    fails the run with `verify_mismatch` naming it even when the stat of the marker
    would raise, out of descriptors, EIO, or a bug, since the listing is judged
    first. The stat alone keeps its error."""
    real_verify, real_stat = coord.VisibilityScenario.verify, os.stat
    marker: list[str] = []

    def stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        if marker and os.fspath(path) == marker[0]:
            later_error(kind, marker[0])
        return real_stat(path, *args, **kwargs)

    def verify(self: Any, ctx: RunContext, params: Any) -> Any:
        if self._seat.role == "initiator":
            if extra:
                (self._seat.dir / "extra").touch()
            marker.append(str(self._seat.dir / "m"))
        return real_verify(self, ctx, params)

    monkeypatch.setattr(coord.VisibilityScenario, "verify", verify)
    monkeypatch.setattr(os, "stat", stat)
    params = {"rounds": 5, "pairing": "same_node", "duration_s": None, "event": "touch"}
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    pair = f"{tmp_path}/prism-{record['run_id']}/pair0"
    error = record["error"]
    if not extra:
        # A raised EIO reaches the check as the stat's `Fault`.
        assert (codes, error["kind"], f"{pair}/m" in error["message"]) == (
            [4, 4],
            "scenario_error",
            True,
        )
        return
    assert (codes, error) == (
        [4, 4],
        _verify_mismatch(f"{pair}/extra is not a name any round created"),
    )


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        pytest.param(coord, "stale_read", id="stale_read"),
        pytest.param(RunContext, "record_hazards", id="record_hazards"),
    ],
)
@pytest.mark.parametrize("extra", [True, False])
def test_visibility_own_changes_outrank_a_failed_aggregation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    name: str,
    extra: bool,
) -> None:
    """A name in the pair directory that the initiator never made fails the run with
    initiator rank 0's `verify_mismatch` even when its stale_read aggregation
    raises, whose words follow it, and the aggregation alone fails the run with
    `scenario_error` and its own words."""
    planted = _raise_in(monkeypatch, owner, name)
    if extra:
        real = coord.VisibilityScenario.verify

        def verify(self: Any, ctx: RunContext, params: Any) -> Any:
            if self._seat.role == "initiator":
                (self._seat.dir / "extra").touch()
            return real(self, ctx, params)

        monkeypatch.setattr(coord.VisibilityScenario, "verify", verify)
    params = {"rounds": 5, "pairing": "same_node", "duration_s": None}
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    pair = f"{tmp_path}/prism-{record['run_id']}/pair0"
    error = {"kind": "scenario_error", "message": planted, "rank": 0}
    if extra:
        error = _verify_mismatch(
            f"{pair}/extra is not a name any round created; rank 0 also failed, "
            f"scenario_error: {planted}"
        )
    assert (codes, record["error"]) == ([4, 4], {"capability": None, **error})


@pytest.mark.parametrize(
    ("scenario", "params", "world", "block", "field", "count"),
    [
        pytest.param(
            "coord.lock",
            {"ops_per_rank": 5, "duration_s": None},
            1,
            "lock_wait",
            "acquisitions",
            5,
            id="lock",
        ),
        pytest.param(
            "coord.append",
            {"records_per_rank": 9},
            1,
            "append",
            "appended",
            9,
            id="append",
        ),
        pytest.param(
            "coord.visibility",
            {"rounds": 5, "pairing": "same_node", "duration_s": None},
            2,
            "stale_read",
            "polls",
            5,
            id="visibility",
        ),
    ],
)
def test_aggregations_record_hazards_of_a_passing_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, object],
    world: int,
    block: str,
    field: str,
    count: int,
) -> None:
    """The runs that the tests above fail pass with nothing planted, and rank 0's
    aggregation still records its hazards."""
    codes, record = run_ranks(scenario, tmp_path, params, world, monkeypatch)
    hazards = record["phases"][0]["hazards"]
    assert (codes, record["status"], hazards[block][field]) == (
        [0] * world,
        "ok",
        count,
    )


@pytest.mark.integration
@pytest.mark.parametrize("event", get_args(coord.VisibilityEvent))
def test_visibility_pollers_poll_every_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event: str
) -> None:
    """The partner forks 3 pollers, and each polls every one of the 5 rounds once,
    so the partner's raw doc merges 15 polls of 3 pollers and the record counts 3
    readers. It runs rank processes, so it is an integration test."""
    params = {
        "rounds": 5,
        "pairing": "same_node",
        "duration_s": None,
        "event": event,
        "poll": "stat",
        "pollers_per_rank": 3,
    }
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    [phase] = record["phases"]
    [check] = record["semantics"]
    doc = _partner_doc(tmp_path, record)
    assert (codes, phase["ops"], [r["ops"] for r in phase["per_rank"]]) == (
        [0, 0],
        15,
        [0, 15],
    )
    assert (check["checked"], check["violations"]) == (15, 0)
    assert phase["hazards"]["stale_read"]["pollers"] == 3
    assert {
        k: doc[k] for k in ("pollers", "polls", "tries", "timeouts", "unprimed")
    } == {"pollers": 3, "polls": 15, "tries": 15, "timeouts": 0, "unprimed": 0}
    assert sum(doc["publish_window"]["counts"].values()) == 15


@pytest.mark.integration
@pytest.mark.parametrize("fail", [False, True], ids=["healthy", "release-fails"])
def test_visibility_poller_release_failure_reaches_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    """Only rank 1 releases pollers. Its failed release must end both ranks with
    that error when they agree on the first round. The test runs rank processes."""
    if fail:
        sendall = socket.socket.sendall

        def send(sock: socket.socket, data: bytes, flags: int = 0) -> None:
            if sock.family == socket.AF_UNIX and len(data) == workers.RELEASE.size:
                raise OSError(errno.ENOBUFS, "planted release send failure")
            sendall(sock, data, flags)

        monkeypatch.setattr(socket.socket, "sendall", send)

    params = {
        "rounds": 3,
        "pairing": "same_node",
        "poll": "open",
        "event": "touch",
        "duration_s": None,
        "pollers_per_rank": 2,
    }
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    if fail:
        assert (codes, record["status"], record["error"], record["phases"]) == (
            [4, 4],
            "failed",
            {
                "kind": "scenario_error",
                "rank": 1,
                "message": "[Errno 105] planted release send failure",
                "capability": None,
            },
            [],
        )
    else:
        [phase] = record["phases"]
        [check] = record["semantics"]
        assert (codes, record["status"], record["error"], phase["ops"]) == (
            [0, 0],
            "ok",
            None,
            6,
        )
        assert (check["checked"], check["violations"]) == (6, 0)


@pytest.mark.integration
@pytest.mark.parametrize("fail", [False, True], ids=["healthy", "release-fails"])
def test_append_worker_release_failure_reaches_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    """A failed release send of coord.append, a `run_phase` caller, ends both ranks
    with that error, kind `scenario_error` (exit 4), raised before the rank reads
    any worker."""
    if fail:
        sendall = socket.socket.sendall

        def send(sock: socket.socket, data: bytes, flags: int = 0) -> None:
            if (
                threading.current_thread().name == "rank1"
                and sock.family == socket.AF_UNIX
                and len(data) == workers.RELEASE.size
            ):
                raise OSError(errno.ENOBUFS, "planted release send failure")
            sendall(sock, data, flags)

        monkeypatch.setattr(socket.socket, "sendall", send)

    params = {"procs_per_rank": 2, "records_per_rank": 4}
    codes, record = run_ranks(
        "coord.append", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    if fail:
        assert (
            codes,
            record["status"],
            record["error"],
            record["phases"],
            record["semantics"],
        ) == (
            [4, 4],
            "failed",
            {
                "kind": "scenario_error",
                "rank": 1,
                "message": "[Errno 105] planted release send failure",
                "capability": None,
            },
            [],
            [],
        )
    else:
        assert (codes, record["status"], record["error"]) == ([0, 0], "ok", None)
        [phase] = record["phases"]
        assert (phase["name"], phase["ops"]) == ("append", 8)
        [check] = record["semantics"]
        assert (check["property"], check["checked"], check["violations"]) == (
            "append_atomic",
            8,
            0,
        )


@pytest.mark.integration
def test_visibility_pollers_count_every_late_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A touch never moves the pair directory's mtime, so each of the 2 pollers
    # times out in each of the 3 rounds, and the check counts all 6.
    params = {
        "rounds": 3,
        "pairing": "same_node",
        "duration_s": None,
        "event": "touch",
        "poll": "dir_mtime",
        "timeout_s": 0.05,
        "pollers_per_rank": 2,
    }
    timing = _polls_on_one_clock(monkeypatch)
    codes, record = run_ranks(
        "coord.visibility",
        tmp_path,
        params,
        2,
        monkeypatch,
        ranks=run_process_ranks,
        **timing,
    )
    [check] = record["semantics"]
    assert (codes, check["checked"], check["violations"]) == ([0, 0], 6, 6)
    assert check["example"].startswith(
        "pair0/m showed no mtime of round 0 within 0.05 s"
    )


@pytest.mark.parametrize(
    ("pairing", "world", "local", "initiators", "partners"),
    [
        ("fan_out", 8, 4, [0], [4, 5, 6, 7]),
        ("fan_out", 4, 4, [0], [1, 2, 3]),
        ("fan_in", 8, 4, [4, 5, 6, 7], [0]),
        ("fan_in", 3, 3, [1, 2], [0]),
        ("cross_node", 8, 4, [0, 1, 2, 3], [4, 5, 6, 7]),
        ("same_node", 4, 4, [0, 2], [1, 3]),
    ],
)
def test_visibility_roles_known_answers(
    pairing: Any, world: int, local: int, initiators: list[int], partners: list[int]
) -> None:
    # On 2 nodes of 4 ranks, ranks 1 to 3 share rank 0's node and are idle.
    got = coord.visibility_roles(pairing, world, local)
    assert got == (initiators, partners)


@pytest.mark.parametrize("pairing", ["fan_out", "fan_in"])
def test_visibility_fan_needs_two_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pairing: str
) -> None:
    params = {"rounds": 4, "pairing": pairing, "duration_s": None}
    codes, record = run_ranks("coord.visibility", tmp_path, params, 1, monkeypatch)
    error = record["error"]
    assert (codes, error["kind"], error["message"]) == (
        [2],
        "context_conflict",
        f"coord.visibility needs at least 2 ranks under pairing={pairing}, got 1",
    )


def test_visibility_fan_out_herd_across_nodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On 2 nodes of 2 ranks, rank 0 creates each round's file in hub/, ranks 2
    and 3 on the other node each poll for it, and rank 1 only joins the rounds.
    The report finds the raw file of each polling rank."""

    def nfs(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(update={"fs_type": "nfs"})

    params = {"rounds": 4, "pairing": "fan_out", "duration_s": None}
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 4, monkeypatch, nodes=2, probe=nfs
    )
    [phase] = record["phases"]
    [check] = record["semantics"]
    raw = sorted(p.name for p in (tmp_path / "out").glob("*-coord/*.json"))
    assert (codes, [r["ops"] for r in phase["per_rank"]]) == ([0] * 4, [0, 0, 4, 4])
    assert (check["checked"], check["violations"]) == (8, 0)
    assert raw == ["r2-visibility.json", "r3-visibility.json"]
    report = tmp_path / "report"
    assert main(["report", str(tmp_path / "out"), "--out", str(report)]) == 0
    summary = json.loads((report / "summary.json").read_text())
    [cell] = summary["cells"]
    [row] = summary["phases"]
    assert (cell["polls"], [c for c in row["caveats"] if "raw" in c]) == (8, [])


@pytest.mark.parametrize(
    ("event", "poll"),
    [
        (event, poll)
        for event in ("create", "delete", "touch", "nested_create")
        for poll in ("open", "stat", "scandir", "dir_mtime")
        if poll != "dir_mtime" or event in ("create", "delete")
    ],
)
def test_visibility_fan_in_sees_every_sender(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event: str, poll: str
) -> None:
    """Ranks 1 and 2 each change their own file in hub/ in every round, and rank
    0's one poll per round waits for both, so 5 rounds give 5 ops, and each
    sender's verify finds its own changes beside the other's."""
    _entries_as_mtime(monkeypatch)
    params = {
        "rounds": 5,
        "pairing": "fan_in",
        "duration_s": None,
        "event": event,
        "poll": poll,
    }
    codes, record = run_ranks("coord.visibility", tmp_path, params, 3, monkeypatch)
    [phase] = record["phases"]
    [check] = record["semantics"]
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r0-visibility.json"
    doc = json.loads(raw.read_text())
    assert (codes, [r["ops"] for r in phase["per_rank"]]) == ([0, 0, 0], [5, 0, 0])
    assert (check["checked"], check["violations"], doc["timeouts"]) == (5, 0, 0)


def test_visibility_fan_in_hub_and_listings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0 primes each round by a stat of both senders' names, 8 stats in
    all. Each scandir try lists hub/ once for both names, so its 4 polls, each
    seeing both names on its first try, make 4 listings, and the two senders'
    verify listings make 2 more. At verify hub/ holds 8 names."""
    listed: list[str] = []
    statted: list[str] = []
    real_list, real_stat = faults.listed_names, os.stat

    def list_names(path: str) -> tuple[list[str], Fault | None]:
        listed.append(PurePath(path).name)
        return real_list(path)

    def stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if re.search(r"hub/n\d+-r\d+$", str(path)):
            statted.append(str(path))
        return real_stat(path, *args, **kwargs)

    real_verify = coord.VisibilityScenario.verify
    held: list[list[str]] = []

    def verify(self: Any, ctx: RunContext, params: Any) -> Any:
        if ctx.rank.rank == 0:
            held.append(sorted(os.listdir(self._seat.dir)))
        return real_verify(self, ctx, params)

    monkeypatch.setattr(coord, "listed_names", list_names)
    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(coord.VisibilityScenario, "verify", verify)
    params = {"rounds": 4, "pairing": "fan_in", "duration_s": None, "poll": "scandir"}
    codes, record = run_ranks("coord.visibility", tmp_path, params, 3, monkeypatch)
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r0-visibility.json"
    doc = json.loads(raw.read_text())
    assert (codes, doc["tries"], listed, len(statted)) == ([0, 0, 0], 4, ["hub"] * 6, 8)
    assert held == [[f"n{k}-r{s}" for k in range(4) for s in (1, 2)]]


def test_visibility_fan_in_names_the_first_unseen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Rank 0 never sees rank 2's n1-r2, and once it saw n1-r1 its later tries
    # look only for n1-r2, so the round times out naming it.
    real = coord._visible
    asked: list[list[str]] = []

    def hide(directory: str, met: Any, poll: Any, names: list[str]) -> object:
        asked.append(list(names))
        shown = [name for name in names if name != "n1-r2"]
        hidden = [name for name in names if name == "n1-r2"]
        return [*real(directory, met, poll, shown), *hidden]

    monkeypatch.setattr(coord, "_visible", hide)
    params = {
        "rounds": 3,
        "pairing": "fan_in",
        "duration_s": None,
        "timeout_s": 0.05,
    }
    timing = _polls_on_one_clock(monkeypatch)
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 3, monkeypatch, **timing
    )
    [check] = record["semantics"]
    assert (codes, check["checked"], check["violations"]) == ([0, 0, 0], 3, 1)
    assert check["example"].startswith("hub/n1-r2 not visible within 0.05 s, ")
    assert asked[1:3] == [["n1-r1", "n1-r2"], ["n1-r2"]]


def test_visibility_fan_teardown_removes_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Rank 0 removes hub/ after every rank reached teardown, so its listing of the
    # workdir after its own teardown is empty.
    real = coord.VisibilityScenario.teardown
    seen: list[tuple[list[str], list[str]]] = []

    def teardown(self: Any, ctx: RunContext, params: Any) -> None:
        def entries() -> list[str]:
            return sorted(
                str(p.relative_to(ctx.workdir)) for p in ctx.workdir.rglob("*")
            )

        if ctx.rank.rank != 0:
            real(self, ctx, params)
            return
        before = entries()
        real(self, ctx, params)
        seen.append((before, entries()))

    monkeypatch.setattr(coord.VisibilityScenario, "teardown", teardown)
    params = {"rounds": 1, "pairing": "fan_in", "duration_s": None}
    codes, _ = run_ranks("coord.visibility", tmp_path, params, 3, monkeypatch)
    assert (codes, seen) == ([0, 0, 0], [(["hub", "hub/n0-r1", "hub/n0-r2"], [])])


def test_visibility_poller_draws_its_own_waits() -> None:
    # Poller 2 of rank 1's 3 is poller 5, so it draws other waits than rank 1's
    # single poller, poller 1, and than poller 3.
    scenario = coord.VisibilityScenario()
    draws = []
    for rank, procs, k in [(1, 3, 2), (1, 1, 0), (1, 3, 0)]:
        scenario._poll_as(rank, procs, k)
        draws.append(scenario._offsets.randrange(10**9))
    assert draws == [691_833_500, 262_753_297, 472_407_329]


def _poller_1_fails(fail: Callable[[], None]) -> Callable[[pytest.MonkeyPatch], None]:
    """Return a plant that makes poller 1 call `fail` when it polls round 2."""

    def plant(monkeypatch: pytest.MonkeyPatch) -> None:
        mine: list[int] = []
        real_as, real_poll = (
            coord.VisibilityScenario._poll_as,
            coord.VisibilityScenario._poll,
        )

        def poll_as(
            self: coord.VisibilityScenario, rank: int, procs: int, k: int
        ) -> None:
            # Each poller process appends to its own copy of `mine`.
            mine.append(k)
            real_as(self, rank, procs, k)

        def poll(self: coord.VisibilityScenario, *args: Any) -> None:
            if mine == [1] and args[3] == 2:
                fail()
            real_poll(self, *args)

        monkeypatch.setattr(coord.VisibilityScenario, "_poll_as", poll_as)
        monkeypatch.setattr(coord.VisibilityScenario, "_poll", poll)

    return plant


def _raise_planted() -> None:
    raise IoError("planted")


@pytest.mark.integration
@pytest.mark.parametrize(
    ("plant", "kind", "message"),
    [
        pytest.param(
            _poller_1_fails(lambda: os._exit(3)),
            "rank_lost",
            r"poller 1 of rank 1 \(pid \d+\) died with exit 3 in phase visibility",
            id="dies",
        ),
        pytest.param(
            _poller_1_fails(_raise_planted),
            "io_error",
            "poller 1 of rank 1: planted",
            id="fails",
        ),
    ],
)
def test_visibility_poller_failure_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: Callable[[pytest.MonkeyPatch], None],
    kind: str,
    message: str,
    forked: list[int],
) -> None:
    # The partner holds the failure until every rank leaves the rounds together,
    # while its other pollers wait for the next step, and teardown kills and
    # reaps them, as each rank notes after its teardown.
    plant(monkeypatch)
    gone = Notes(tmp_path / "gone")
    teardown = coord.VisibilityScenario.teardown

    def noted(self: coord.VisibilityScenario, ctx: Any, params: Any) -> None:
        teardown(self, ctx, params)
        gone.add([reaped(pid) for pid in forked])

    monkeypatch.setattr(coord.VisibilityScenario, "teardown", noted)
    params = {"rounds": 5, "pairing": "same_node", "duration_s": None}
    params |= {"pollers_per_rank": 3}
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    error = record["error"]
    assert (codes, error["kind"], error["rank"]) == ([4, 4], kind, 1)
    assert re.fullmatch(message, error["message"]), error["message"]
    assert sorted(gone.read(), key=len) == [[], [True, True, True]]


def test_merge_poll_docs_sums_and_keeps_firsts() -> None:
    # The second doc, as it comes back from a poller process, keys its buckets
    # as strings.
    first = {
        "polls": 3,
        "tries": 5,
        "faults": {"stat EIO": 1},
        "fault_first": {"stat EIO": "A"},
        "delay_upper": {"scheme": "log2-linear-32", "counts": {877: 2}},
        "witness": {"visible_within_timeout": {"kind": "missing", "text": "A"}},
        "stale_first": "A",
    }
    second = {
        "polls": 2,
        "tries": 9,
        "faults": {"stat EIO": 2, "stat ESTALE": 1},
        "fault_first": {"stat EIO": "B", "stat ESTALE": "B"},
        "delay_upper": {"scheme": "log2-linear-32", "counts": {"877": 1, "983": 1}},
        "witness": {"visible_within_timeout": {"kind": "missing", "text": "B"}},
        "stale_first": "B",
    }
    assert coord.merge_poll_docs([first, second]) == {
        "polls": 5,
        "tries": 14,
        "faults": {"stat EIO": 3, "stat ESTALE": 1},
        "fault_first": {"stat EIO": "A", "stat ESTALE": "B"},
        "delay_upper": {"scheme": "log2-linear-32", "counts": {877: 3, 983: 1}},
        "witness": {"visible_within_timeout": {"kind": "missing", "text": "A"}},
        "stale_first": "A",
    }


def test_pingpong_teardown_removes_the_pair_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    teardown = PingPongScenario.teardown
    seen: list[tuple[list[str], list[str]]] = []

    def observed_teardown(self: PingPongScenario, ctx: RunContext, params: Any) -> None:
        def entries() -> list[str]:
            return sorted(
                str(p.relative_to(ctx.workdir)) for p in ctx.workdir.rglob("*")
            )

        # Only the initiator, rank 0, lists the workdir. On Python 3.10 the
        # partner's rglob raises FileNotFoundError when the initiator removes
        # pair0 mid-walk (3.10 pathlib's _RecursiveWildcardSelector catches only
        # PermissionError; 3.12 walks with Path.walk, which ignores the error).
        if ctx.rank.rank != 0:
            teardown(self, ctx, params)
            return
        before = entries()
        teardown(self, ctx, params)
        seen.append((before, entries()))

    monkeypatch.setattr(PingPongScenario, "teardown", observed_teardown)
    params = {"rounds": 1, "pairing": "same_node"}
    codes, _ = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    pair = ["pair0", "pair0/ack", "pair0/data", "pair0/flag", "pair0/ready"]
    assert (codes, seen) == ([0, 0], [(pair, [])])


def _rename_once(fault: Callable[[Path, Path], None]) -> Callable[[Path, Path], None]:
    """Return an `os.rename` that runs `fault` instead for the first rename of task
    `t0000001`."""
    real = os.rename
    faulted: list[Path] = []

    def rename(src: Path, dst: Path) -> None:
        if faulted or Path(src).name != "t0000001":
            return real(src, dst)
        faulted.append(src)
        fault(src, dst)

    return rename


def _lose_reply(src: Path, dst: Path) -> None:
    os.rename(src, dst)
    raise FileNotFoundError(errno.ENOENT, "planted lost reply", str(src))


def _source_remains(src: Path, dst: Path) -> None:
    os.rename(src, dst)
    Path(src).touch()


def _claim_missing(src: Path, dst: Path) -> None:
    os.rename(src, dst)
    Path(dst).unlink()


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        pytest.param(
            lambda src, dst: None,
            "violated 1 of 3, first task <w>/todo/s1/t0000001 claimed by no rank, "
            "won by [0], whose claims are <w>/claimed/s1/t0000001.r0",
            id="win-left-in-todo",
        ),
        pytest.param(
            _lose_reply,
            "violated 1 of 3, first task <w>/todo/s1/t0000001 claimed by rank 0, "
            "won by []",
            id="lost-reply",
        ),
        pytest.param(
            _source_remains,
            "violated 1 of 3, first task <w>/todo/s1/t0000001 claimed by rank 0, as "
            "<w>/claimed/s1/t0000001.r0, and left in <w>/todo/s1",
            id="source-remains",
        ),
        pytest.param(
            _claim_missing,
            "violated 1 of 3, first task <w>/todo/s1/t0000001 in neither <w>/todo/s1 "
            "nor <w>/claimed/s1",
            id="claim-missing",
        ),
    ],
)
def test_planted_claim_fault_fails_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: Callable[[Path, Path], None],
    message: str,
) -> None:
    # A rename that reports success without moving the task leaves it in todo/,
    # won by a rank that tries it only once, and one that moves it but reports
    # ENOENT leaves no rank owning it. One that moves it and leaves its source
    # name behind leaves it open to another worker, and one whose claimed file
    # vanishes leaves the task in no directory.
    monkeypatch.setattr(os, "rename", _rename_once(fault))
    params = {"tasks_per_rank": 3, "shards": 2}
    codes, record = run_ranks("coord.claim", tmp_path, params, 1, monkeypatch)
    message = message.replace("<w>", f"{tmp_path}/prism-{record['run_id']}")
    expected = _verify_mismatch(f"rename_exclusive {message}")
    assert (codes, record["error"]) == ([4], expected)


def test_drained_claim_queue_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The control of test_planted_claim_fault_fails_run: every task moves from todo/
    # to claimed/ and is won once.
    codes, record = run_ranks(
        "coord.claim", tmp_path, {"tasks_per_rank": 3}, 1, monkeypatch
    )
    [check] = record["semantics"]
    assert (codes, record["status"], record["error"]) == ([0], "ok", None)
    assert (check["checked"], check["violations"], check["example"]) == (3, 0, None)


def test_claim_teardown_rmtree_failure_reaches_both_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both ranks exit 4 after rank 0's rmtree raises EIO on todo/. The record
    names the path in rank 0's scenario_error and marks teardown failed."""
    real_rmtree = shutil.rmtree
    failed_path: str | os.PathLike[str] | None = None

    def rmtree(path: str | os.PathLike[str], *args: Any, **kwargs: Any) -> None:
        nonlocal failed_path
        if Path(os.fsdecode(path)).match(f"{tmp_path}/prism-coord.claim-*/todo"):
            failed_path = path
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    codes, record = run_ranks(
        "coord.claim", tmp_path, {"tasks_per_rank": 5}, 2, monkeypatch
    )

    assert (codes, record["error"], record["teardown"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "rank": 0,
            "message": f"[Errno 5] Input/output error: {failed_path!r}",
            "capability": None,
        },
        "failed",
    )


def _trailing_byte(real: Callable[..., int], path: str, view: memoryview) -> int:
    got = real(path, view)
    view[got] = 0
    return got + 1


def _torn_header(real: Callable[..., int], path: str, view: memoryview) -> int:
    """Read `path`, then give it the first 16 bytes of another version, a tear at
    byte 16 that leaves the digest and the body whole."""
    got = real(path, view)
    other = 0 if int.from_bytes(view[8:16], "little") else 1
    view[8:16] = other.to_bytes(8, "little")
    return got


@pytest.mark.parametrize(
    ("unit", "call", "fault", "prop", "example"),
    [
        (
            "file",
            1,
            "ENOENT",
            "atomic_replace",
            "reader 1 <w>/f0: open of /planted raised ENOENT on read 1",
        ),
        (
            "tree",
            1,
            "ENOENT",
            "atomic_replace",
            "reader 1 <w>/t0.CURRENT: open of /planted raised ENOENT on read 1",
        ),
        (
            "file",
            1,
            "ESTALE",
            "no_estale",
            "reader 1 <w>/f0: open of /planted raised ESTALE on read 1",
        ),
        (
            "tree",
            1,
            "ESTALE",
            "no_estale",
            "reader 1 <w>/t0.CURRENT: open of /planted raised ESTALE on read 1",
        ),
        (
            "file",
            1,
            _trailing_byte,
            "atomic_replace",
            "reader 1 <w>/f0: long file on read 1",
        ),
        (
            "tree",
            2,
            _trailing_byte,
            "atomic_replace",
            "reader 1 <w>/t0.CURRENT: mixed versions on read 1",
        ),
        (
            "file",
            1,
            _torn_header,
            "atomic_replace",
            "reader 1 <w>/f0: digest mismatch on read 1",
        ),
    ],
)
def test_planted_replace_fault_fails_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unit: str,
    call: int,
    fault: str | Callable[..., int],
    prop: str,
    example: str,
) -> None:
    # Read `call` of the reader, the file, the tree's pointer, or the tree's first
    # file, gets `fault`. How many reads it makes before it sees the last version
    # depends on timing.
    plant = (
        fault
        if callable(fault)
        else lambda real, path, view: Fault("open", fault, "/planted")
    )
    _plant(monkeypatch, "read_into_and_close", call, _paired(plant))
    tree = {"tree_files": 2} if unit == "tree" else {}
    params = {"replaces": 3, "unit": unit, **tree}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    checked = {s["property"]: s["checked"] for s in record["semantics"]}
    example = example.replace("<w>", f"{tmp_path}/prism-{record['run_id']}")
    assert (codes, record["error"]) == (
        [4, 4],
        _verify_mismatch(
            f"{prop} violated 1 of {checked[prop]}, first {example}", rank=1
        ),
    )


@pytest.mark.parametrize(
    ("plant", "fs_types", "nodes", "options", "promised", "violations", "reason"),
    [
        pytest.param(
            "zeroed", ("nfs",) * 4, 2, {}, False, 0, "digest mismatch", id="nfs-zeroed"
        ),
        pytest.param(None, ("nfs",) * 4, 2, {}, False, 0, None, id="clean"),
        pytest.param(
            "missing",
            ("nfs",) * 4,
            2,
            {},
            False,
            1,
            "open of <path> raised ENOENT",
            id="missing",
        ),
        pytest.param(
            "zeroed", ("gpfs",) * 4, 2, {}, False, 1, "digest mismatch", id="gpfs"
        ),
        pytest.param(
            "zeroed",
            ("nfs", "nfs", "gpfs", "gpfs"),
            2,
            {},
            False,
            1,
            "digest mismatch",
            id="mixed-mounts",
        ),
        pytest.param(
            "zeroed",
            ("nfs",) * 4,
            2,
            {"placement": "cross_node"},
            True,
            1,
            "digest mismatch",
            id="nfs-cross-node",
        ),
        pytest.param(
            "zeroed", ("ext4",) * 4, 1, {}, True, 1, "digest mismatch", id="ext4"
        ),
        pytest.param(
            "zeroed", ("nfs",) * 4, 1, {}, True, 1, "digest mismatch", id="nfs-one-node"
        ),
    ],
)
def test_replace_zeroed_read_with_and_without_the_nfs_promise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: Literal["missing", "zeroed"] | None,
    fs_types: tuple[str, ...],
    nodes: int,
    options: dict[str, str],
    promised: bool,
    violations: int,
    reason: str | None,
) -> None:
    """A zeroed read is wrong data where NFS across nodes drops the atomic_replace
    promise, and a missing name stays an unpromised atomic_replace violation there.
    Elsewhere a zeroed read stays an atomic_replace violation, promised as the
    mounts say."""
    real = faults.read_into_and_close
    first = True

    def read_into(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        nonlocal first
        if first and thread_rank() == 2 and path.endswith("/f0"):
            first = False
            if plant == "missing":
                return Fault("open", "ENOENT", path), None
            if plant == "zeroed":
                got, shut = real(path, view)
                assert got == 64
                view[32:64] = bytes(32)
                return got, shut
        return real(path, view)

    monkeypatch.setattr(coord, "read_into_and_close", read_into)
    codes, record = run_ranks(
        "coord.replace",
        tmp_path,
        {"replaces": 1, "file_size": 64, "read_interval_ms": 1, **options},
        4,
        monkeypatch,
        nodes=nodes,
        probe=_mounts(*[(fs, {}) for fs in fs_types]),
    )
    [atomic] = [s for s in record["semantics"] if s["property"] == "atomic_replace"]
    path = f"{tmp_path}/prism-{record['run_id']}/f0"
    text = None
    if reason is not None:
        text = f"reader 2 {path}: {reason.replace('<path>', path)} on read 1"
    wrong = text is not None and violations == 0
    assert (atomic["promised"], atomic["violations"], atomic["example"]) == (
        promised,
        violations,
        text if violations else None,
    )
    if promised:
        assert (codes, record["status"], record["error"]) == (
            [4, 4, 4, 4],
            "failed",
            _verify_mismatch(
                f"atomic_replace violated 1 of {atomic['checked']}, first {text}",
                rank=2,
            ),
        )
    elif wrong:
        assert (codes, record["status"], record["error"]) == (
            [4, 4, 4, 4],
            "failed",
            _verify_mismatch(f"reader 2 {path}: digest mismatch on read 1", rank=2),
        )
        raw = tmp_path / "out" / f"{record['run_id']}-coord/r2-replace.json"
        doc = json.loads(raw.read_text())
        assert doc["kinds"] == {"missing": 0, "estale": 0, "torn": 1, "older": 0}
        assert doc["witnesses"]["torn"]["text"] == text
    else:
        assert (codes, record["status"], record["error"]) == ([0, 0, 0, 0], "ok", None)


@pytest.mark.parametrize("damaged", [False, True], ids=["healthy", "fault"])
@pytest.mark.parametrize(
    ("options", "name", "reason", "stage"),
    [
        pytest.param({"lookup": "stat"}, "f0", "short file", "replace", id="stat"),
        pytest.param({"lookup": "open"}, "f0", "long file", "replace", id="open"),
        pytest.param(
            {"unit": "tree", "tree_files": 2},
            "t0.CURRENT",
            "mixed versions",
            "replace",
            id="tree",
        ),
        pytest.param(
            {"holder": "writer_node", "placement": "cross_node"},
            "f0",
            "digest mismatch",
            "replace",
            id="writer-holder",
        ),
        pytest.param({}, "f0", "digest mismatch", "verify", id="file-reread"),
        pytest.param(
            {"unit": "tree", "tree_files": 2},
            "t0.CURRENT",
            "mixed versions",
            "verify",
            id="tree-reread",
        ),
    ],
)
def test_replace_nfs_read_without_a_whole_version_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, Any],
    name: str,
    reason: str,
    stage: Literal["replace", "verify"],
    damaged: bool,
) -> None:
    """A lookup of another size than `file_size`, a tree read of mixed versions, and a
    zeroed read under `holder=writer_node` or in verify's reread are wrong data where
    NFS across nodes drops the atomic_replace promise, and the same runs without the
    fault end ok."""
    real_read, real_lookup = faults.read_into_and_close, coord._look_up
    real_verify = coord.ReplaceScenario.verify
    reading = threading.local()
    first = True
    lookup = options.get("lookup")
    tree = options.get("unit") == "tree"

    def verify(
        self: coord.ReplaceScenario, ctx: VerifyContext, params: coord.ReplaceParams
    ) -> Json:
        reading.stage = "verify"
        try:
            return real_verify(self, ctx, params)
        finally:
            reading.stage = "replace"

    def read_into(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        nonlocal first
        got, shut = real_read(path, view)
        if (
            damaged
            and first
            and thread_rank() == 2
            and path.endswith("/f00001" if tree else "/f0")
            and getattr(reading, "stage", "replace") == stage
        ):
            first = False
            assert got == 64
            if tree:
                version = int(Path(path).parent.name.split(".v")[1])
                view[:64] = coord._stamped(64, 0, 0, 0, 1 - version, 1)
            else:
                view[32:64] = bytes(32)
        return got, shut

    def look_up(
        path: str, how: Literal["stat", "open"]
    ) -> tuple[os.stat_result | Fault, Fault | None]:
        nonlocal first
        got, shut = real_lookup(path, how)
        if (
            damaged
            and first
            and thread_rank() == 2
            and path.endswith("/f0")
            and getattr(reading, "stage", "replace") == stage
        ):
            first = False
            assert isinstance(got, os.stat_result)
            fields = list(got)
            fields[6] += -1 if how == "stat" else 1
            got = os.stat_result(fields)
        return got, shut

    params = {"replaces": 1, "file_size": 64, "read_interval_ms": 1, **options}
    if lookup:
        params["duration_s"] = 0.1
    probe = _mounts(*[("nfs", {})] * 4)
    monkeypatch.setattr(coord.ReplaceScenario, "verify", verify)
    if lookup:
        monkeypatch.setattr(coord, "_look_up", look_up)
    else:
        monkeypatch.setattr(coord, "read_into_and_close", read_into)
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 4, monkeypatch, 2, probe
    )
    if damaged:
        workdir = tmp_path / f"prism-{record['run_id']}"
        n = 1
        if stage == "verify":
            raw = tmp_path / "out" / f"{record['run_id']}-coord/r2-replace.json"
            n += json.loads(raw.read_text())["reads"]
        assert (codes, record["status"], record["error"]) == (
            [4, 4, 4, 4],
            "failed",
            _verify_mismatch(
                f"reader 2 {workdir}/{name}: {reason} on read {n}", rank=2
            ),
        )
    else:
        assert (codes, record["status"], record["error"]) == ([0, 0, 0, 0], "ok", None)
    [atomic] = [s for s in record["semantics"] if s["property"] == "atomic_replace"]
    assert (atomic["promised"], atomic["violations"], atomic["example"]) == (
        False,
        0,
        None,
    )


@pytest.mark.parametrize("damaged", [False, True], ids=["healthy", "fault"])
def test_replace_nfs_torn_temp_file_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damaged: bool
) -> None:
    """A version zeroed on storage after the writer closed its temporary file, which
    every reader reads before the next rename, is wrong data that names each reader,
    and the same schedule without the damage ends ok."""
    real_put, real_read = coord._put, faults.read_into_and_close
    readers = threading.Barrier(4, timeout=HANG_S)
    seen: set[int] = set()
    puts = itertools.count()

    def put(path: Path, data: bytes) -> None:
        real_put(path, data)
        if next(puts) == 0:
            if damaged:
                with path.open("r+b") as file:
                    file.seek(32)
                    file.write(bytes(32))
        else:
            readers.wait()

    def read_into(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got = real_read(path, view)
        rank = thread_rank()
        if rank not in seen:
            seen.add(rank)
            readers.wait()
        return got

    params = {"replaces": 1, "file_size": 64, "read_interval_ms": 1}
    probe = _mounts(*[("nfs", {})] * 4)
    monkeypatch.setattr(coord, "_put", put)
    monkeypatch.setattr(coord, "read_into_and_close", read_into)
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 4, monkeypatch, 2, probe
    )
    if not damaged:
        assert (codes, record["status"], record["error"]) == ([0, 0, 0, 0], "ok", None)
        return
    path = tmp_path / f"prism-{record['run_id']}/f0"
    assert (codes, record["status"], record["error"]) == (
        [4, 4, 4, 4],
        "failed",
        _verify_mismatch(
            f"reader 1 {path}: digest mismatch on read 1; "
            f"rank 2 also failed, verify_mismatch: reader 2 {path}: "
            f"digest mismatch on read 1; rank 3 also failed, verify_mismatch: "
            f"reader 3 {path}: digest mismatch on read 1",
            rank=1,
        ),
    )


def test_replace_witnesses_first_of_each_kind() -> None:
    """The EIO read is judged by no check and numbered by none, so the first
    ENOENT is read 2 of f0. The repeated version 3 is not older, and the version
    before the ESTALE is that of the last read before it, 1, not the highest."""
    log: list[tuple[int, coord.FileObs]] = [
        (0, 0),
        (0, Fault("read", "EIO", "/w/f0")),
        (0, Fault("open", "ENOENT", "/w/f0")),
        (0, 2),
        (1, "short file"),
        (0, 3),
        (0, 3),
        (0, 1),
        (0, Fault("open", "ENOENT", "/w/f0")),
        (0, Fault("read", "ESTALE", "/w/f0")),
        (1, 3),
    ]
    kinds, witnesses = coord.replace_witnesses(1, log, "/w", [None] * len(log))
    missing = "reader 1 /w/f0: open of /w/f0 raised ENOENT on read 2"
    torn = "reader 1 /w/f1: short file on read 1"
    estale = "reader 1 /w/f0: read of /w/f0 raised ESTALE on read 8"
    assert kinds == {"missing": 2, "estale": 1, "torn": 1, "older": 1}
    assert witnesses == {
        "missing": coord.ReplaceWitness(missing, 0, 2, None, None),
        "torn": coord.ReplaceWitness(torn, None, 3, None, None),
        "older": coord.ReplaceWitness(
            "reader 1 /w/f0: version 1 after 3", 3, None, None, None
        ),
        "estale": coord.ReplaceWitness(estale, 1, None, None, None),
    }


@pytest.mark.parametrize("unit", ["file", "tree"])
def test_replace_raw_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unit: str
) -> None:
    """The writer keeps its rounds, loop length, and owned files, and a reader
    under `unit=file` its kinds, all zero on a local target, and no witness."""
    tree = {"tree_files": 2} if unit == "tree" else {}
    params = {"replaces": 3, "file_size": 64, "unit": unit, **tree}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    raw = tmp_path / "out" / f"{record['run_id']}-coord"
    writer = json.loads((raw / "r0-replace.json").read_text())
    reader = json.loads((raw / "r1-replace.json").read_text())
    expected = {"role": "reader", "reads": reader["reads"], "estale": 0, "faults": {}}
    if unit == "file":
        kinds = {"missing": 0, "estale": 0, "torn": 0, "older": 0}
        expected |= {"kinds": kinds, "witnesses": {}}
    assert (codes, reader) == ([0, 0], expected)
    assert writer == {
        "role": "writer",
        "rounds": 3,
        "loop_ns": writer["loop_ns"],
        "owned": 1,
        "hold_faults": {},
    }
    assert writer["loop_ns"] > 0


def test_replace_planted_enoent_names_witness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read 2 of the reader finds f0 missing, and the writer's one round waits for
    read 3, so the reads around the miss both hold version 0. The witness is the
    example the failed check names."""
    real_read, real_write = faults.read_into_and_close, coord.ReplaceScenario._write
    reads = itertools.count(1)
    third = threading.Event()

    def read_into(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        n = next(reads)
        if n == 2:
            return Fault("open", "ENOENT", "/planted"), None
        got = real_read(path, view)
        if n == 3:
            third.set()
        return got

    def write(self: Any, ctx: RunContext, params: Any, i: int, v: int) -> None:
        if v:
            third.wait(HANG_S)
        real_write(self, ctx, params, i, v)

    monkeypatch.setattr(coord, "read_into_and_close", read_into)
    monkeypatch.setattr(coord.ReplaceScenario, "_write", write)
    params = {"replaces": 1, "file_size": 64}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    raw = tmp_path / "out" / f"{record['run_id']}-coord"
    doc = json.loads((raw / "r1-replace.json").read_text())
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    text = f"reader 1 {workdir}/f0: open of /planted raised ENOENT on read 2"
    assert (codes, doc["kinds"], doc["witnesses"]) == (
        [4, 4],
        {"missing": 1, "estale": 0, "torn": 0, "older": 0},
        {
            "missing": {
                "text": text,
                "version_before": 0,
                "version_after": 0,
                "ino_before": None,
                "ino_after": None,
            }
        },
    )
    assert record["error"]["message"].endswith(f", first {text}")


def test_replace_witnesses_keep_inodes_around_a_lookup() -> None:
    """The inodes of a missing lookup's witness come from the lookups of its own
    file around it that found one, past f1's lookup and the ESTALE."""
    enoent = Fault("stat", "ENOENT", "/w/f0")
    log: list[tuple[int, coord.FileObs]] = [
        (0, coord.PRESENT),
        (1, coord.PRESENT),
        (0, enoent),
        (0, Fault("stat", "ESTALE", "/w/f0")),
        (0, coord.PRESENT),
    ]
    kinds, witnesses = coord.replace_witnesses(1, log, "/w", [11, 21, None, None, 13])
    missing = "reader 1 /w/f0: stat of /w/f0 raised ENOENT on read 2"
    assert kinds == {"missing": 1, "estale": 1, "torn": 0, "older": 0}
    assert witnesses["missing"] == coord.ReplaceWitness(missing, None, None, 11, 13)


def test_replace_lookup_names_the_failed_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lookup returns the `Fault` of the call that failed, and an open lookup
    closes its fd after a failed `fstat`."""
    path = str(tmp_path / "f0")
    assert coord._look_up(path, "stat") == (Fault("stat", "ENOENT", path), None)
    assert coord._look_up(path, "open") == (Fault("open", "ENOENT", path), None)
    Path(path).write_bytes(b"x")
    fds = held()

    def fstat(fd: int) -> os.stat_result:
        raise OSError(errno.ESTALE, "Stale file handle")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", fstat)
        got = coord._look_up(path, "open")
    assert (got, held() - fds) == ((Fault("fstat", "ESTALE", path), None), set())


@pytest.mark.parametrize("lookup", ["stat", "open"])
def test_replace_lookup_counts_lookups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lookup: str
) -> None:
    """A lookup moves no bytes and shows no version, so verify rereads the judged
    file, which counts as one more read in `atomic_replace` and `no_estale` and
    shows `close_to_open` its last version."""
    params = {
        "lookup": lookup,
        "duration_s": 0.2,
        "timeout_s": 2,
        "replaces": 10**6,
        "file_size": 64,
    }
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    raw = tmp_path / "out" / f"{record['run_id']}-coord"
    reads = json.loads((raw / "r1-replace.json").read_text())["reads"]
    got = [(s["property"], s["checked"], s["violations"]) for s in record["semantics"]]
    assert (codes, record["phases"][0]["bytes"]) == ([0, 0], 0)
    assert got == [
        ("atomic_replace", reads + 1, 0),
        ("no_estale", reads + 1, 0),
        ("close_to_open", 1, 0),
    ]


@pytest.mark.parametrize(
    ("lookup", "change", "miss"), [("stat", -1, "short file"), ("open", 1, "long file")]
)
def test_replace_lookup_of_another_size_is_torn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lookup: str,
    change: int,
    miss: str,
) -> None:
    """A lookup that finds a size other than `file_size` is a torn file, whose
    witness names the inode of the next lookup. The writer and the reader take
    turns on one clock, so the reader makes a lookup in each of the writer's 10
    rounds of the 0.1 s stonewall."""
    real, inodes = coord._look_up, []

    def look_up(path: str, how: Any) -> Any:
        got, shut = real(path, how)
        assert isinstance(got, os.stat_result)
        inodes.append(got.st_ino)
        if len(inodes) > 1:
            return got, shut
        fields = list(got)
        fields[6] += change
        return os.stat_result(fields), shut

    monkeypatch.setattr(coord, "_look_up", look_up)
    params = {"lookup": lookup, "duration_s": 0.1, "timeout_s": 2, "file_size": 64}
    timing = _replaces_on_one_clock(monkeypatch, 1)
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 2, monkeypatch, **timing
    )
    raw = tmp_path / "out" / f"{record['run_id']}-coord"
    doc = json.loads((raw / "r1-replace.json").read_text())
    text = f"reader 1 {tmp_path}/prism-{record['run_id']}/f0: {miss} on read 1"
    assert (codes, doc["kinds"], doc["witnesses"]) == (
        [4, 4],
        {"missing": 0, "estale": 0, "torn": 1, "older": 0},
        {
            "torn": {
                "text": text,
                "version_before": None,
                "version_after": None,
                "ino_before": None,
                "ino_after": inodes[1],
            }
        },
    )
    checked = record["semantics"][0]["checked"]
    message = f"atomic_replace violated 1 of {checked}, first {text}"
    assert record["error"] == _verify_mismatch(message, rank=1)


@pytest.mark.parametrize(
    ("lookup", "calls"),
    [("stat", {"stat": 1.0}), ("open", {"open": 1.0, "fstat": 1.0, "close": 1.0})],
)
def test_replace_lookup_span_holds_only_the_lookup(
    lookup: str, calls: dict[str, float]
) -> None:
    """Every contract check passes, verify's perturbation included, and the
    reader's op spans hold the lookup's calls and nothing else. The stonewall is
    2 us of the checker's fake clock, which each traced call advances, so the
    reader stops after a few hundred lookups."""
    params = {"lookup": lookup, "duration_s": 2e-6, "timeout_s": 2}
    verdict = run_case("coord.replace", params, ranks=2)
    assert (verdict.ok, verdict.phases[1].calls_per_op) == (True, calls)


def test_replace_writer_holder_holds_at_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `holder=writer_node` the writer renames over f0 with its own fd of f0
    open in each of its 20 rounds. Setup's version 0 creates f0, so it holds
    nothing. Only the writer calls `coord.open_fd` under `lookup=read`."""
    real_open, real_rename = faults.open_fd, os.rename
    last: dict[int, int] = {}
    held: list[bool] = []

    def open_fd(path: str, flags: int = os.O_RDONLY) -> int | Fault:
        fd = real_open(path, flags)
        if isinstance(fd, int):
            last[threading.get_ident()] = fd
        return fd

    def rename(src: str, dst: str) -> None:
        if str(dst).endswith("/f0"):
            fd = last.pop(threading.get_ident(), None)
            held.append(fd is not None and os.fstat(fd).st_ino == os.stat(dst).st_ino)
        real_rename(src, dst)

    monkeypatch.setattr(coord, "open_fd", open_fd)
    monkeypatch.setattr(os, "rename", rename)
    params = {"holder": "writer_node", "replaces": 20, "file_size": 64}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    raw = tmp_path / "out" / f"{record['run_id']}-coord"
    writer = json.loads((raw / "r0-replace.json").read_text())
    assert (codes, held) == ([0, 0], [False] + [True] * 20)
    assert (writer["rounds"], writer["hold_faults"]) == (20, {})


@pytest.mark.parametrize(
    ("attr", "fault", "key"),
    [
        (
            "open_fd",
            lambda _, path, *rest: Fault("open", "EIO", str(path)),
            "open EIO",
        ),
        (
            "close_fault",
            lambda real, fd, path: real(fd, path) or Fault("close", "EIO", str(path)),
            "close EIO",
        ),
    ],
    ids=["open", "close"],
)
def test_replace_writer_hold_storage_fault_is_counted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attr: str,
    fault: Callable[..., Any],
    key: str,
) -> None:
    """A hold whose open fails, or whose close fails after the rename, counts in the
    writer's raw doc, and the writer renames anyway, so the run passes with every
    read judged."""
    _plant(monkeypatch, attr, 2, fault)
    params = {"holder": "writer_node", "replaces": 5, "file_size": 64}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    raw = tmp_path / "out" / f"{record['run_id']}-coord"
    writer = json.loads((raw / "r0-replace.json").read_text())
    checks = [(c["property"], c["violations"]) for c in record["semantics"]]
    assert (codes, record["status"], writer["hold_faults"]) == (
        [0, 0],
        "ok",
        {key: 1},
    )
    assert checks == [("atomic_replace", 0), ("no_estale", 0), ("close_to_open", 0)]


@pytest.mark.parametrize("err", ["EIO", "EMFILE"])
def test_replace_writer_hold_distinguishes_storage_from_descriptor_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, err: str
) -> None:
    real_mutate, real_rename = coord.ReplaceScenario._mutate, os.rename
    state = threading.local()
    renames: list[tuple[Path, Path]] = []

    def mutate(
        self: coord.ReplaceScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        params: coord.ReplaceParams,
    ) -> None:
        state.writing = True
        try:
            real_mutate(self, phase, ctx, params)
        finally:
            state.writing = False

    def rename(src: str | Path, dst: str | Path, **kwargs: Any) -> None:
        if getattr(state, "writing", False) and (Path(src).name, Path(dst).name) == (
            "f0.tmp",
            "f0",
        ):
            renames.append((Path(src), Path(dst)))
        real_rename(src, dst, **kwargs)

    def hold(path: str) -> int | Fault:
        if err == "EMFILE":
            later_error(err, str(path))
        return Fault("open", err, str(path))

    monkeypatch.setattr(coord.ReplaceScenario, "_mutate", mutate)
    monkeypatch.setattr(os, "rename", rename)
    _plant(monkeypatch, "open_fd", 1, lambda real, path: hold(path))
    codes, record = run_ranks(
        "coord.replace",
        tmp_path,
        {
            "holder": "writer_node",
            "replaces": 1,
            "file_size": 64,
            "read_interval_ms": 1,
            "timeout_s": 0.1,
        },
        2,
        monkeypatch,
    )
    raw = tmp_path / "out" / f"{record['run_id']}-coord"
    writer = json.loads((raw / "r0-replace.json").read_text())
    path = tmp_path / f"prism-{record['run_id']}" / "f0"
    if err == "EMFILE":
        assert renames == []
        assert (codes, record["error"]["kind"], record["error"]["message"]) == (
            [4, 4],
            "scenario_error",
            f"open of {path} {EMFILE_WORDS}",
        )
        assert record["phases"] == []
        assert writer["hold_faults"] == {}
    else:
        assert renames == [(path.with_suffix(".tmp"), path)]
        assert (codes, record["error"], writer["hold_faults"]) == (
            [0, 0],
            None,
            {"open EIO": 1},
        )
        assert writer["rounds"] == 1
    page = (ROOT / "src/prism_bench/scenarios/docs/coord.replace.md").read_text()
    explainer = json.loads(
        (ROOT / "docs/benchmarks/figure/coord.replace/explain.json").read_text()
    )
    metrics = (ROOT / "docs/metrics.md").read_text()
    for words, ending in (
        (
            page,
            " with `scenario_error` before the rename and does not count in `hold_faults`.",
        ),
        (
            explainer["phases"][1]["outside"],
            " with `scenario_error` before the rename.",
        ),
        (metrics, " before the rename and does not count in `hold_faults`."),
    ):
        assert f"An `EMFILE` during the hold's open fails the run{ending}" in words
        assert "a failed hold never fails the run" not in words
    assert "storage faults returned by the hold's open or close" in page


def _replaces_on_one_clock(
    monkeypatch: pytest.MonkeyPatch, readers: int
) -> dict[str, Any]:
    """Return the `clock` and `sleep` for `run_ranks` that put every rank of a
    `coord.replace` run on one `SharedClock` and make its writer and its
    `readers`, the ranks that judge a file, take turns. The writer's pause before
    each round after the first waits until each reader has made a look since the
    round before, or ended, and then moves the clock 10 ms, so a stonewall of
    0.2 s ends the writer after 20 rounds. Once the writer has ended, each look
    moves the clock 10 ms, so the readers reach their own stonewall. No stall of
    the host moves a reading."""
    mutate, read_versions = (
        coord.ReplaceScenario._mutate,
        coord.ReplaceScenario._read_versions,
    )
    clock = SharedClock()
    turn = threading.Condition()
    judging: set[int] = set()
    looked: set[int] = set()
    done: set[int] = set()
    wrote = [False]
    writing = threading.local()

    def written(self: coord.ReplaceScenario, *args: Any) -> None:
        writing.on = True
        try:
            mutate(self, *args)
        finally:
            writing.on = False
            with turn:
                wrote[0] = True

    def judged(self: coord.ReplaceScenario, *args: Any) -> None:
        me = threading.get_ident()
        if self._judged:
            with turn:
                judging.add(me)
                turn.notify_all()
        try:
            read_versions(self, *args)
        finally:
            with turn:
                done.add(me)
                turn.notify_all()

    def looking(real: Callable[..., Any]) -> Callable[..., Any]:
        def look(self: coord.ReplaceScenario, *args: Any) -> Any:
            got = real(self, *args)
            with turn:
                looked.add(threading.get_ident())
                turn.notify_all()
                after = wrote[0]
            if after:
                clock.advance(10 * MS)
            return got

        return look

    def sleep(ns: int) -> None:
        if getattr(writing, "on", False):
            with turn:
                assert turn.wait_for(
                    lambda: len(judging) == readers and judging <= looked | done,
                    HANG_S,
                ), f"{readers} readers made no look in {HANG_S} s"
                looked.clear()
            ns += 10 * MS
        clock.advance(ns)

    monkeypatch.setattr(coord.ReplaceScenario, "_mutate", written)
    monkeypatch.setattr(coord.ReplaceScenario, "_read_versions", judged)
    for name in ("_file_op", "_tree_op"):
        op = getattr(coord.ReplaceScenario, name)
        monkeypatch.setattr(coord.ReplaceScenario, name, looking(op))
    return {"clock": clock, "sleep": sleep}


@pytest.mark.parametrize("lookup", ["read", "open"])
def test_replace_reader_holder_keeps_its_last_fd_of_each_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lookup: str
) -> None:
    """Under `holder=reader_node` a reader holds, at the start of each lookup,
    exactly the fd that its last lookup of each file it judges opened, and none
    is left open after the run. Each lookup after a file's first closes the old
    fd inside its op span, and only the 4 fds held at the end close outside one.
    Ranks 2 and 3 on node 1 judge both files of writer 0 on node 0, and rank 1
    beside it judges nothing. The writer and the readers take turns on one clock,
    so each reader makes a look in each of the writer's 20 rounds."""
    real, real_close, real_op = coord._held, os.close, Recorder.op
    held: dict[int, set[int]] = {}
    last: dict[tuple[int, str], int] = {}
    starts: list[bool] = []
    spans: set[int] = set()
    closed_in_span: list[bool] = []

    @contextlib.contextmanager
    def op(self: Recorder, nbytes: int, path: str | None = None) -> Iterator[Any]:
        with real_op(self, nbytes, path) as handle:
            spans.add(threading.get_ident())
            try:
                yield handle
            finally:
                spans.discard(threading.get_ident())

    def opened(path: str, look: Any, syscall: Any) -> Any:
        me = threading.get_ident()
        mine = held.setdefault(me, set())
        starts.append(mine == {fd for (t, _), fd in last.items() if t == me})
        got, shut = real(path, look, syscall)
        if not isinstance(got, Fault):
            mine.add(got[0])
            last[me, path] = got[0]
        return got, shut

    def close(fd: int) -> None:
        me = threading.get_ident()
        if fd in held.get(me, set()):
            closed_in_span.append(me in spans)
            held[me].discard(fd)
        real_close(fd)

    monkeypatch.setattr(coord, "_held", opened)
    monkeypatch.setattr(os, "close", close)
    monkeypatch.setattr(Recorder, "op", op)
    params = {
        "holder": "reader_node",
        "lookup": lookup,
        "files": 2,
        "placement": "cross_node",
        "duration_s": 0.2,
        "replaces": 10**6,
        "file_size": 64,
    }
    probe = _mounts(*[("nfs", {})] * 4)
    timing = _replaces_on_one_clock(monkeypatch, 2)
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 4, monkeypatch, 2, probe, **timing
    )
    read = [r["ops"] > 0 for r in record["phases"][0]["per_rank"]]
    assert (codes, read) == ([0] * 4, [False, False, True, True])
    assert (len(starts) > 4, all(starts)) == (True, True)
    assert [len(fds) for fds in held.values()] == [0, 0]
    assert (closed_in_span.count(True), closed_in_span.count(False)) == (
        len(starts) - 4,
        4,
    )


def test_replace_reader_holder_needs_a_reader_on_another_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = {"holder": "reader_node"}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    assert codes == [2, 2]
    assert record["error"] == {
        "kind": "context_conflict",
        "message": "holder=reader_node needs a judging reader on another node than "
        "writer 0; set placement=cross_node on 2 or more nodes",
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize("unit", ["file", "tree"])
def test_replace_writers_last_swaps_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unit: str
) -> None:
    """Under `writers_at=last` rank 3 on node 1 writes f0 or t0 as writer 0, ranks
    0 and 1 on node 0 judge it, and rank 2, beside the writer, judges nothing. No
    judging reader shares the writer's node, so nfs keeps the `atomic_replace`
    promise."""
    tree = {"tree_files": 2} if unit == "tree" else {}
    params = {
        "writers_at": "last",
        "placement": "cross_node",
        "replaces": 3,
        "file_size": 64,
        "unit": unit,
        **tree,
    }
    probe = _mounts(*[("nfs", {})] * 4)
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 4, monkeypatch, 2, probe
    )
    raw = tmp_path / "out" / f"{record['run_id']}-coord"
    roles = [
        json.loads((raw / f"r{r}-replace.json").read_text())["role"] for r in range(4)
    ]
    read = [r["ops"] > 0 for r in record["phases"][0]["per_rank"]]
    checks = [
        (c["property"], c["promised"], c["violations"]) for c in record["semantics"]
    ]
    assert (codes, roles, read) == (
        [0] * 4,
        ["reader", "reader", "reader", "writer"],
        [True, True, False, False],
    )
    assert checks == [
        ("atomic_replace", True, 0),
        ("no_estale", False, 0),
        ("close_to_open", True, 0),
    ]
    assert record["semantics"][2]["checked"] == 2


def test_replace_siblings_take_the_writer_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `writers_at=last` rank 1 writes as writer 0, so its sibling trees are
    `s0.v<n>` and their files carry writer 0's stamp. The writer and the reader
    take turns on one clock, so both rounds run inside the 0.1 s stonewall."""
    real = coord._write_tree
    siblings: list[tuple[str, int, int]] = []

    def write_tree(
        path: Path, params: coord.ReplaceParams, writer: int, i: int, version: int
    ) -> None:
        if path.name.startswith("s"):
            siblings.append((path.name, writer, i))
        real(path, params, writer, i, version)

    monkeypatch.setattr(coord, "_write_tree", write_tree)
    params = {
        "writers_at": "last",
        "unit": "tree",
        "mutate": "siblings",
        "tree_files": 1,
        "file_size": 64,
        "replaces": 2,
        "duration_s": 0.1,
    }
    timing = _replaces_on_one_clock(monkeypatch, 1)
    codes, _ = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch, **timing)
    assert (codes, siblings) == ([0, 0], [("s0.v000001", 0, 0), ("s0.v000002", 0, 0)])


def test_replace_reader_ends_under_writers_last() -> None:
    """The reader that stopped first is rank 0, and the writer that outran it is
    rank 1."""
    params = coord.ReplaceParams(writers_at="last")
    ends = [(0, 10**9, True, None), (5, 2 * 10**9, False, None)]
    message = (
        "reader 0 saw no newer version for timeout_s 30 s and stopped after 1 s, "
        "while writer 1 ran 2 s; raise timeout_s above one writer round or set "
        "duration_s"
    )
    assert coord.ReplaceScenario._reader_ends(params, ends) == (message, 0)


class _RankClock:
    """A clock that moves only when a test moves it. `step` moves the reading of
    every rank thread, and `advance`, which a test passes to `run_ranks` as the
    ranks' sleep, moves only the calling thread's, so each rank's sleeps pass on its
    own clock."""

    def __init__(self) -> None:
        self.stepped_ns = 0
        self._own = threading.local()

    def now_ns(self) -> int:
        return self.stepped_ns + getattr(self._own, "ns", 0)

    def step(self, ns: int) -> None:
        self.stepped_ns += ns

    def advance(self, ns: int) -> None:
        self._own.ns = getattr(self._own, "ns", 0) + ns


class _Reader:
    """What the `coord.replace` reader has done, for a planted writer to wait on:
    `top`, the highest version its ops read of a file, and `ended`, whether its
    read loop ended."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.top = -1
        self.ended = False
        self._changed = threading.Condition()
        real_version = coord._file_version
        real_loop = coord.ReplaceScenario._read_versions

        def file_version(*args: Any) -> Any:
            got = real_version(*args)
            with self._changed:
                if isinstance(got, int) and not self.ended:
                    self.top = max(self.top, got)
                    self._changed.notify_all()
            return got

        def read_versions(*args: Any) -> None:
            try:
                real_loop(*args)
            finally:
                with self._changed:
                    self.ended = True
                    self._changed.notify_all()

        monkeypatch.setattr(coord, "_file_version", file_version)
        monkeypatch.setattr(coord.ReplaceScenario, "_read_versions", read_versions)

    def wait(self, version: int | None = None) -> None:
        """Return once the read loop ended or, given `version`, once an op read it."""
        with self._changed:
            self._changed.wait_for(
                lambda: self.ended or (version is not None and self.top >= version),
                timeout=HANG_S,
            )


def _paced_rounds(monkeypatch: pytest.MonkeyPatch, clock: _RankClock) -> _Reader:
    """Make each writer round step the clock of both ranks 60 ms once the reader
    read the version before, and return the reader's log."""
    reader = _Reader(monkeypatch)
    real = coord.ReplaceScenario._write

    def paced(
        self: coord.ReplaceScenario, ctx: RunContext, params: Any, i: int, v: int
    ) -> None:
        if v:
            reader.wait(v - 1)
            clock.step(60 * 10**6)
        real(self, ctx, params, i, v)

    monkeypatch.setattr(coord.ReplaceScenario, "_write", paced)
    return reader


def test_replace_reader_follows_a_writer_slower_than_timeout_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a stonewall a reader waits `timeout_s` from its last newer version,
    so it follows a writer that keeps writing. The writer's 5 rounds are paced 60
    ms apart, so the reader reads all 300 ms of them with a `timeout_s` of 0.1 s.
    The base build stopped the reader after 0.1 s, at version 1 or 2."""
    clock = _RankClock()
    reader = _paced_rounds(monkeypatch, clock)
    params = {"file_size": 64, "replaces": 5, "timeout_s": 0.1}
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 2, monkeypatch, clock=clock
    )
    [phase] = record["phases"]
    checks = {
        c["property"]: (c["checked"], c["violations"]) for c in record["semantics"]
    }
    assert (codes, record["status"], checks["close_to_open"], reader.top) == (
        [0, 0],
        "ok",
        (1, 0),
        5,
    )
    assert [r["duration_ns"] for r in phase["per_rank"]] == [300 * 10**6] * 2


def test_replace_reader_under_a_stonewall_stops_timeout_s_after_its_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a stonewall a reader still stops `timeout_s` after its start, however
    many newer versions it read, as a stonewall run documents. With the writer's
    rounds paced 60 ms apart and a 10 s stonewall, the 0.1 s `timeout_s` stops the
    reader at version 1 or 2, by when the writer's second round lands."""
    clock = _RankClock()
    reader = _paced_rounds(monkeypatch, clock)
    params = {"file_size": 64, "replaces": 5, "timeout_s": 0.1, "duration_s": 10}
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 2, monkeypatch, clock=clock
    )
    assert (codes, record["status"], reader.top in (1, 2)) == ([0, 0], "ok", True)


def _slow_swap(round_ms: int) -> Callable[[pytest.MonkeyPatch, _RankClock], None]:
    """Return a plant that makes the writer's rounds take `round_ms` on its own
    clock and publish each version only after the reader's read loop ended."""

    def plant(monkeypatch: pytest.MonkeyPatch, clock: _RankClock) -> None:
        reader = _Reader(monkeypatch)
        real = coord.ReplaceScenario._write

        def slow(
            self: coord.ReplaceScenario, ctx: RunContext, params: Any, i: int, v: int
        ) -> None:
            if v:
                reader.wait()
                clock.advance(round_ms * 10**6)
            real(self, ctx, params, i, v)

        monkeypatch.setattr(coord.ReplaceScenario, "_write", slow)

    return plant


def _slow_siblings(monkeypatch: pytest.MonkeyPatch, clock: _RankClock) -> None:
    """Make each `mutate=siblings` round take 60 ms on the writer's own clock."""
    real = coord._write_tree

    def slow(path: Path, *args: Any) -> None:
        real(path, *args)
        if path.name.startswith("s"):
            clock.advance(60 * 10**6)

    monkeypatch.setattr(coord, "_write_tree", slow)


def _outlasted(reader_s: float, writer_s: float, above: str) -> dict[str, object]:
    message = (
        f"reader 1 saw no newer version for timeout_s 0.1 s and stopped after "
        f"{reader_s} s, while writer 0 ran {writer_s} s; raise timeout_s above "
        f"{above} or set duration_s"
    )
    return {"kind": "scenario_error", "message": message, "rank": 1, "capability": None}


@pytest.mark.parametrize(
    ("params", "slow", "codes", "error"),
    [
        pytest.param(
            {},
            _slow_swap(150),
            [4, 4],
            _outlasted(0.1, 0.15, "one writer round"),
            id="file",
        ),
        pytest.param(
            {"unit": "tree", "tree_files": 2},
            _slow_swap(150),
            [4, 4],
            _outlasted(0.12, 0.15, "one writer round"),
            id="tree",
        ),
        pytest.param(
            {"unit": "tree", "tree_files": 2, "mutate": "siblings", "replaces": 3},
            _slow_siblings,
            [4, 4],
            _outlasted(0.12, 0.18, "the writer's whole run"),
            id="tree-siblings",
        ),
        pytest.param({}, _slow_swap(100), [0, 0], None, id="file-as-long"),
    ],
)
def test_replace_reader_that_times_out_fails_while_the_writer_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    slow: Callable[[pytest.MonkeyPatch, _RankClock], None],
    codes: list[int],
    error: dict[str, object] | None,
) -> None:
    """Without a stonewall, a reader that stopped on `timeout_s` while the writer
    still ran fails every rank after verify rereads and records its checks,
    because its ops cover only part of the phase. Each file read, and each of the 3 reads of a tree op, moves the
    reader's own clock 10 ms, so the reader stops at its first check at or after
    0.1 s, after 10 file ops at 0.1 s or 4 tree ops at 0.12 s, since setup's version
    0 never counts as newer. The writer's one round of 150 ms, or its 3 `siblings`
    rounds of 60 ms, run on. A writer that ends when the reader stops is no
    failure, and the reread judges its version. The base build passed every case."""
    clock = _RankClock()
    slow(monkeypatch, clock)
    real_read = faults.read_into_and_close

    def timed(path: str, view: memoryview) -> object:
        clock.advance(10 * 10**6)
        return real_read(path, view)

    monkeypatch.setattr(coord, "read_into_and_close", timed)
    params = {"replaces": 1, "timeout_s": 0.1, "file_size": 64, **params}
    got, record = run_ranks(
        "coord.replace", tmp_path, params, 2, monkeypatch, clock=clock
    )
    assert (got, record["error"]) == (codes, error)


@pytest.mark.parametrize(
    ("options", "codes", "error"),
    [
        pytest.param({"nocto": ""}, [0, 0], None, id="nocto"),
        pytest.param(
            {},
            [4, 4],
            _verify_mismatch(
                "close_to_open violated 1 of 1, first reader 1 <w>/f0: never saw "
                "version 2",
                rank=1,
            ),
            id="cto",
        ),
    ],
)
def test_replace_stale_last_version_fails_only_under_close_to_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, str],
    codes: list[int],
    error: dict[str, object] | None,
) -> None:
    # Every read, the reread too, gets version 0 whole, as a client that skips the
    # revalidation on open can. nfs(5) nocto turns that revalidation off, so only
    # close_to_open, not atomic_replace, judges the last version.
    stale = coord._stamped(64, 0, 0, 0, 0, 0)

    def cached(path: str, view: memoryview) -> tuple[int, None]:
        view[:64] = stale
        return 64, None

    monkeypatch.setattr(coord, "read_into_and_close", cached)
    params = {"replaces": 2, "file_size": 64, "timeout_s": 0.1, "read_interval_ms": 10}
    probe = _mounts(("nfs", options), ("nfs", options))
    got, record = run_ranks(
        "coord.replace",
        tmp_path,
        params,
        2,
        monkeypatch,
        probe=probe,
        own_clock=PacedClock,
    )
    checks = {
        c["property"]: (c["promised"], c["violations"]) for c in record["semantics"]
    }
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    error = error and {
        **error,
        "message": str(error["message"]).replace("<w>", workdir),
    }
    assert (got, record["error"]) == (codes, error)
    assert checks == {
        "atomic_replace": (True, 0),
        "no_estale": (False, 0),
        "close_to_open": (not options, 1),
    }


@pytest.mark.parametrize(
    "layout",
    [
        pytest.param({"files": 2}, id="file"),
        pytest.param({"unit": "tree", "tree_files": 2}, id="tree"),
    ],
)
def test_replace_bodies_come_from_the_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: dict[str, Any]
) -> None:
    stamped = coord._stamped

    def writes(run: str, seed: int) -> list[bytes]:
        written: list[bytes] = []

        def capture(*args: int) -> bytes:
            written.append(stamped(*args))
            return written[-1]

        monkeypatch.setattr(coord, "_stamped", capture)
        params = {"replaces": 2, "file_size": 64, "seed": seed, **layout}
        root = tmp_path / run
        root.mkdir()
        codes, record = run_ranks("coord.replace", root, params, 2, monkeypatch)
        assert (codes, record["data_pattern"]) == ([0, 0], f"seeded:{seed}")
        return written

    first, again, other = writes("a", 7), writes("b", 7), writes("c", 8)

    bodies = {data[32:] for data in first + other}
    assert first == again
    assert (len(first), len(other), len(bodies)) == (6, 6, 12)


def test_planted_visibility_timeout_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No mount class promises visible_within_timeout, so a file that never shows
    # up is recorded and the run still passes.
    real = coord._visible
    monkeypatch.setattr(
        coord,
        "_visible",
        lambda d, met, poll, names: (
            names if "n2" in names else real(d, met, poll, names)
        ),
    )
    params = {"rounds": 4, "pairing": "same_node", "timeout_s": 0.05}
    timing = _polls_on_one_clock(monkeypatch)
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, **timing
    )
    [check] = record["semantics"]
    assert (codes, record["status"]) == ([0, 0], "ok")
    assert (check["property"], check["promised"], check["checked"]) == (
        "visible_within_timeout",
        False,
        4,
    )
    assert (check["violations"], check["example"].split(", mount options")[0]) == (
        1,
        "pair0/n2 not visible within 0.05 s",
    )
    # The poll that timed out is an op with a latency sample, as op_unit says.
    [phase] = record["phases"]
    assert (phase["ops"], phase["latency"]["n"], phase["errno_counts"]) == (4, 4, {})
    assert record["workload"]["op_unit"] == (
        "one poll until another rank's change to a file is visible or the poll "
        "times out"
    )


def test_visibility_stale_read_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The file n2 never shows up, so its poll misses on every try and times out,
    # and the max of the four polls ranks among the timeouts.
    real = coord._visible
    monkeypatch.setattr(
        coord,
        "_visible",
        lambda d, met, poll, names: (
            names if "n2" in names else real(d, met, poll, names)
        ),
    )
    params = {"rounds": 4, "pairing": "same_node", "timeout_s": 0.05}
    timing = _polls_on_one_clock(monkeypatch)
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, **timing
    )
    read = record["phases"][0]["hazards"]["stale_read"]
    witness = read.pop("witness")
    assert (codes, read.pop("delay_p50_ns") is not None) == ([0, 0], True)
    assert read == {
        "method": "open",
        "polls": 4,
        "first_try_stale": 1,
        "first_try_stale_share": 0.25,
        "timeouts": 1,
        "delay_p99_ns": None,
        "delay_max_ns": None,
        "delay_censored": ["max"],
        "pollers": 1,
        "poller_spread": None,
        "missed_by_p99_ns": None,
        "lost_wakeups": 0,
    }
    assert re.fullmatch(
        r"partner r1 pair0/n2: \d+ stale tries, not seen by the deadline", witness
    ), witness


def test_visibility_failed_run_keeps_stale_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # n2 never shows up for either partner, and the first try of rank 3 for n1
    # meets EIO, which fails the run as a storage error of the phase, naming the
    # 4 polls rank 3 checked. The stale-read block is still recorded, and the
    # check counts both partners' polls. A later try saw n1, so the EIO left no
    # poll unread and the check counts no fault.
    real = coord._visible
    met: list[str] = []

    def visible(directory: str, shut: Any, poll: Any, names: list[str]) -> object:
        if directory.endswith("pair1") and "n1" in names and not met:
            met.append("n1")
            return Fault("open", "EIO", f"{directory}/n1")
        return names if "n2" in names else real(directory, shut, poll, names)

    monkeypatch.setattr(coord, "_visible", visible)
    params = {"rounds": 4, "pairing": "same_node", "timeout_s": 0.05}
    timing = _polls_on_one_clock(monkeypatch)
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 4, monkeypatch, **timing
    )
    read = record["phases"][0]["hazards"]["stale_read"]
    [check] = record["semantics"]
    error = record["error"]
    pair = f"{tmp_path}/prism-{record['run_id']}/pair1"
    assert (codes, error) == (
        [4, 4, 4, 4],
        {
            "kind": "io_error",
            "message": "visibility faults: open EIO 1, first partner r3 pair1/n1 "
            f"round 1: open of {pair}/n1 raised EIO; 4 of 4 polls checked",
            "rank": 3,
            "capability": None,
        },
    )
    assert (check["checked"], check["violations"], check["faults"]) == (8, 2, {})
    assert (read["method"], read["polls"], read["timeouts"]) == ("open", 8, 2)
    assert re.fullmatch(
        r"partner r1 pair0/n2: \d+ stale tries, not seen by the deadline",
        read["witness"],
    ), read["witness"]


@pytest.mark.parametrize(
    ("code", "error", "checked", "counted"),
    [
        pytest.param("ESTALE", None, 4, {"open ESTALE": 1}, id="estale"),
        pytest.param(
            "EIO",
            "visibility faults: open EIO 6, first partner r1 pair0/n1 round 1: open "
            "of {pair}/n1 raised EIO; 3 of 4 polls checked",
            3,
            {"open EIO": 1},
            id="undecided",
        ),
    ],
)
def test_visibility_check_counts_estale_and_the_undecided_poll(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    error: str | None,
    checked: int,
    counted: dict[str, int],
) -> None:
    """The partner's first open for n1 meets ESTALE, which the check counts in its
    `faults` and which fails no run, so all 4 polls are judged. Or every open for
    n1 meets EIO until its deadline, so the poll stays undecided: the check
    counts the last EIO in its `faults`, the run fails as a storage error of the
    phase with all 6 EIOs, and 3 of the 4 polls were checked."""
    real = coord._visible
    met: list[str] = []

    def visible(directory: str, shut: Any, poll: Any, names: list[str]) -> object:
        if "n1" in names and (code == "EIO" or not met):
            met.append("n1")
            return Fault("open", code, f"{directory}/n1")
        return real(directory, shut, poll, names)

    monkeypatch.setattr(coord, "_visible", visible)
    params = {"rounds": 4, "pairing": "same_node", "timeout_s": 0.05}
    timing = _polls_on_one_clock(monkeypatch)
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, **timing
    )
    [check] = record["semantics"]
    pair = f"{tmp_path}/prism-{record['run_id']}/pair0"
    failed = record["error"]
    found = None if failed is None else (failed["kind"], failed["message"])
    assert (codes, found, check["checked"], check["faults"]) == (
        [0, 0] if error is None else [4, 4],
        None if error is None else ("io_error", error.format(pair=pair)),
        checked,
        counted,
    )


@pytest.mark.parametrize(
    ("name", "version", "stonewall_ns", "cap"),
    [
        ("coord.append", 7, None, 1000),
        ("coord.claim", 10, None, 100),
        ("coord.lock", 18, 300 * 10**9, 10**9),
        ("coord.pingpong", 14, None, 200),
        ("coord.replace", 16, None, 200),
        ("coord.visibility", 11, 300 * 10**9, 10**7),
    ],
)
def test_duration_s_sets_the_stonewall(
    name: str, version: int, stonewall_ns: int | None, cap: int
) -> None:
    scenario = load_scenario(name)()
    phases = [
        [(p.stonewall_ns, p.iterations) for p in scenario.phases(params)]
        for params in (scenario.Params(), scenario.Params(duration_s=2))
    ]
    assert (scenario.version, phases) == (
        version,
        [[(stonewall_ns, cap)], [(2 * 10**9, cap)]],
    )


@pytest.mark.parametrize(
    ("name", "params", "prop"),
    [
        ("coord.lock", {"ops_per_rank": 100}, "fcntl_exclusion"),
        ("coord.append", {"records_per_rank": 100}, "append_atomic"),
        ("coord.claim", {"tasks_per_rank": 100}, "rename_exclusive"),
    ],
)
def test_stonewall_ends_the_phase_and_verify_counts_the_ops_made(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    params: dict[str, int],
    prop: str,
) -> None:
    # Each clock reading moves 1 ns. op_range reads its start once and each op's
    # span reads twice, so the check before op 3 finds the 5 ns stonewall passed.
    codes, record = run_ranks(
        name,
        tmp_path,
        {**params, "duration_s": 5e-9},
        1,
        monkeypatch,
        clock=TickingClock(),
    )
    [phase] = record["phases"]
    [check] = record["semantics"]
    assert (codes, phase["ops"], phase["stonewall_ns"], phase["exhausted_ranks"]) == (
        [0],
        2,
        5,
        0,
    )
    assert (check["property"], check["checked"], check["violations"]) == (prop, 2, 0)


class _ThreadSkewClock(MonotonicClock):
    """The monotonic clock, ahead on each thread by what that thread passed to
    `jump`."""

    def __init__(self) -> None:
        self._ahead = threading.local()

    def now_ns(self) -> int:
        return super().now_ns() + getattr(self._ahead, "ns", 0)

    def jump(self, ns: int) -> None:
        self._ahead.ns = getattr(self._ahead, "ns", 0) + ns


@pytest.mark.parametrize(
    ("partner_only", "ops"),
    [pytest.param(False, 2, id="both-ranks"), pytest.param(True, 4, id="partner")],
)
def test_pingpong_initiator_alone_ends_the_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partner_only: bool, ops: int
) -> None:
    # While the partner reads round 2, the clock of both ranks, or of the partner
    # alone, jumps 10 s past the 5 s stonewall. The initiator then starts no round 3
    # and its stop mark releases the partner, or it runs all 4 rounds, because the
    # partner keeps no stonewall. A partner left waiting would time out.
    clock = _ThreadSkewClock() if partner_only else SteppedClock()
    jump = clock.jump if isinstance(clock, _ThreadSkewClock) else clock.step

    def late(real: Callable[..., int], path: str, view: memoryview) -> int:
        jump(10 * 10**9)
        return real(path, view)

    _plant(monkeypatch, "read_into_and_close", 2, _paired(late))
    params = {"rounds": 4, "duration_s": 5, "pairing": "same_node"}
    codes, record = run_ranks(
        "coord.pingpong", tmp_path, params, 2, monkeypatch, clock=clock
    )
    [phase] = record["phases"]
    [check] = record["semantics"]
    # Each rank judges each of the ops rounds, and both ranks finished, so verify's
    # final reads of data and ack check 2 more.
    assert (codes, phase["ops"], check["checked"], check["timed_out"]) == (
        [0, 0],
        ops,
        2 * ops + 2,
        0,
    )


@pytest.mark.parametrize(
    ("attr", "in_round_2", "ops"),
    [
        pytest.param("_create", lambda path, _: path.name == "n1", 2, id="both-ranks"),
        pytest.param("_visible", lambda *args: "n1" in args[-1], 4, id="partner"),
    ],
)
def test_visibility_rounds_end_once_every_rank_passes_the_stonewall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attr: str,
    in_round_2: Callable[..., bool],
    ops: int,
) -> None:
    # In round 2 the initiator's create moves the clock of both ranks 10 s past the
    # 5 s stonewall, and the ranks end after round 2. Or the partner's poll moves
    # its own clock alone, and the ranks run all 4 rounds, because the initiator
    # still wants more.
    clock = SteppedClock() if attr == "_create" else _ThreadSkewClock()
    jump = clock.step if isinstance(clock, SteppedClock) else clock.jump
    real = getattr(coord, attr)
    jumped: list[bool] = []

    def planted(*args: Any) -> Any:
        if in_round_2(*args) and not jumped:
            jumped.append(True)
            jump(10 * 10**9)
        return real(*args)

    monkeypatch.setattr(coord, attr, planted)
    params = {"rounds": 4, "duration_s": 5, "pairing": "same_node"}
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, clock=clock
    )
    [phase] = record["phases"]
    [check] = record["semantics"]
    assert (codes, phase["ops"], check["checked"]) == ([0, 0], ops, ops)


@pytest.mark.parametrize("unit", ["file", "tree"])
def test_replace_judges_the_version_a_stopped_writer_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unit: str
) -> None:
    # Each clock reading moves 1 ns, so the 1 us stonewall stops the writer long
    # before round 1000000, and the readers must see its last version instead. A
    # read reads the clock at least 3 times, so the reader makes at most 334 ops
    # before the stonewall, not the 3,334 that the 10 us timeout_s allows.
    params = {"replaces": 10**6, "duration_s": 1e-6, "timeout_s": 1e-5, "unit": unit}
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 2, monkeypatch, clock=TickingClock()
    )
    checks = {
        c["property"]: (c["checked"], c["violations"]) for c in record["semantics"]
    }
    [phase] = record["phases"]
    assert (codes, checks["close_to_open"], checks["atomic_replace"][1]) == (
        [0, 0],
        (1, 0),
        0,
    )
    assert phase["ops"] <= 334


@pytest.mark.parametrize("size", [64, 65, 4099, 65536])
def test_replace_body_head_is_drawn_first(size: int) -> None:
    """The head that a read's body is compared with, the first `_HEAD` bytes that
    the file's seed draws, is the start of the body that `_stamped` writes at any
    `file_size`, so a judged read never makes the whole body to compare it."""
    for version, i, j in ((0, 0, 0), (3, 1, 0), (2, 0, 5)):
        whole = coord._stamped(size, 7, 1, i, version, j)
        head = coord._body(7, 1, i, version, j, coord._HEAD)
        assert whole[coord._STAMP.size : coord._STAMP.size + coord._HEAD] == head


@pytest.mark.parametrize(
    ("shape", "units", "copied", "where", "miss"),
    [
        ({"files": 2}, 2, ("f1", "f0"), "f0", "wrong file"),
        (
            {"unit": "tree", "tree_files": 2},
            1,
            ("t0.v000003/f00001", "t0.v000003/f00000"),
            "t0.CURRENT",
            "mixed versions",
        ),
    ],
    ids=["file", "tree"],
)
def test_replace_reread_catches_a_sibling_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: dict[str, Any],
    units: int,
    copied: tuple[str, str],
    where: str,
    miss: str,
) -> None:
    """The reader saw the last version in the phase, and before verify another
    file of the same writer and version, f1 or tree member f00001, is copied over
    f0 or member f00000. Its header and digest hold, but its body is the other
    file's, so the reread is `wrong file`, an `atomic_replace` violation, and a
    tree read of it is `mixed`."""
    real = coord.ReplaceScenario.verify

    def verify(self: coord.ReplaceScenario, ctx: RunContext, params: Any) -> Any:
        if ctx.rank.rank == 1:
            src, dst = (ctx.workdir / name for name in copied)
            dst.write_bytes(src.read_bytes())
        return real(self, ctx, params)

    monkeypatch.setattr(coord.ReplaceScenario, "verify", verify)
    params = {"replaces": 3, "file_size": 4096, **shape}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    # The reader reads its `units` files or trees in turn, the copied one first,
    # and rereads each once, so the copied one's reread is its read `nth`.
    ops = record["phases"][0]["ops"]
    nth = (ops + units - 1) // units + 1
    message = (
        f"atomic_replace violated 1 of {ops + units}, first reader 1 {w}/{where}: "
        f"{miss} on read {nth}"
    )
    assert (codes, record["error"]) == ([4, 4], _verify_mismatch(message, rank=1))


@pytest.mark.parametrize(
    ("unit", "name"),
    [("file", "f0"), ("tree", "t0.CURRENT"), ("tree", "t0.v000003/f00000")],
    ids=["file", "tree", "tree-file"],
)
@pytest.mark.parametrize("read_fault", [False, True], ids=["close", "read-and-close"])
def test_replace_reread_close_fault_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unit: str,
    name: str,
    read_fault: bool,
) -> None:
    """The close after reader rank 1's verify reread of f0, of tree 0's pointer, or
    of the first file of tree 0's last version raises EIO, after the read itself
    raised EIO when `read_fault`. The reread is still judged when its read
    returned, so the run fails with the close as a fault of verify, with the one
    reread checked, and otherwise with both faults, whose words name the read's
    EIO, met before the close, with the reread unread. Either way the words count
    the reread once, as one of the reads. Without the close counted in verify's
    check, nothing kept it, since the raw doc was written before verify, and the
    run passed, later the words named the close first, and then `close_to_open`
    counted the reread again, as one of the files."""
    real = faults.read_into_and_close
    armed = threading.local()
    shut: list[str] = []

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, closed = real(path, view)
        if getattr(armed, "on", False) and path.endswith(f"/{name}") and not shut:
            shut.append(path)
            got = Fault("read", "EIO", path) if read_fault else got
            return got, Fault("close", "EIO", path)
        return got, closed

    method = "_reread_files" if unit == "file" else "_reread_trees"
    real_reread = getattr(coord.ReplaceScenario, method)

    def reread(self: Any, *args: Any) -> Any:
        armed.on = True
        try:
            return real_reread(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(coord, "read_into_and_close", read)
    monkeypatch.setattr(coord.ReplaceScenario, method, reread)
    params: dict[str, object] = {"replaces": 3, "file_size": 64}
    if unit == "tree":
        params |= {"unit": "tree", "tree_files": 2}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    where = f"first reader r1 {name[:2]} reread"
    message = (
        f"verify faults: close EIO 1, {where}: close of {w}/{name} raised EIO; "
        "1 of 1 reads checked"
    )
    if read_fault:
        message = (
            f"verify faults: close EIO 1, read EIO 1, {where}: read of {w}/{name} "
            "raised EIO; 0 of 1 reads checked"
        )
    assert (codes, record["error"]) == (
        [4, 4],
        {"kind": "scenario_error", "message": message, "rank": 1, "capability": None},
    )


def _file_ops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: coord.ReplaceParams,
    ops: int,
    planted: Mapping[tuple[str, int], int],
) -> tuple[
    int,
    Mapping[str, int] | None,
    dict[str, int],
    list[tuple[str, int, int, str | None]],
    tuple[ErrorKind, str] | None,
]:
    """Make reader rank 1's `ops` phase ops on f0 of `coord.replace` with `params`,
    as `_read_versions` makes them, then judge them after the window, on a target
    under `tmp_path` that holds version 0 of f0. `planted` maps a call on an fd of
    f0, `readv` or `close`, and its number among such calls to the errno that it
    raises. A close raises only after it frees the fd, as close(2) does on Linux.
    Return the phase's ops and errno counts, the reader's raw `faults`, each check
    that `verdict.fold` makes of the findings under the promises of a local mount,
    its property, checked reads, violations, and example, and the kind and words
    of the outcome that `verdict.outcome` makes of them, or None, with `<w>` for
    `tmp_path` in each example and in the words."""
    (tmp_path / "f0").write_bytes(coord._stamped(params.file_size, 0, 0, 0, 0, 0))
    paths: dict[int, str] = {}
    calls: dict[str, int] = {}
    real_open, real_readv, real_close = os.open, os.readv, os.close

    def hit(call: str, fd: int) -> None:
        if fd in paths:
            calls[call] = calls.get(call, 0) + 1
            if (code := planted.get((call, calls[call]))) is not None:
                raise OSError(code, os.strerror(code), paths[fd])

    def open_(path: Any, flags: int, *rest: Any, **kw: Any) -> int:
        fd = real_open(path, flags, *rest, **kw)
        if str(path).endswith("/f0"):
            paths[fd] = str(path)
        return fd

    def readv(fd: int, buffers: Any) -> int:
        hit("readv", fd)
        return real_readv(fd, buffers)

    def close(fd: int) -> None:
        real_close(fd)
        try:
            hit("close", fd)
        finally:
            paths.pop(fd, None)

    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "readv", readv)
    monkeypatch.setattr(os, "close", close)
    scenario, ctx = _replace_reader(tmp_path, 0)
    rec = Recorder(FakeClock(), rank=0, name="replace", kind=SpanKind.MEASURED, t0_ns=0)
    scenario._checks = coord._ReadChecks.of(ctx, "replace")
    view = scenario._view(params)
    for _ in range(ops):
        scenario._file_op(scenario._checks, params, rec, 0, view)
    for fd in scenario._kept_fds.values():
        real_close(fd)
    phase = rec.finish(10)
    scenario._judge_reads(params, _REPLACE_PROMISES)

    held: Held = {}
    merge(held, 0, ctx.store.doc())
    found = outcome({}, held, (), _REPLACE_PROMISES)
    w = str(tmp_path)
    return (
        phase.ops,
        phase.errno_counts,
        scenario._faults.doc()["faults"],
        [
            (
                c.property,
                c.checked,
                c.violations,
                None if c.example is None else c.example.replace(w, "<w>"),
            )
            for c in fold((), held, _REPLACE_PROMISES, None)
        ],
        None if found is None else (found.kind, found.message.replace(w, "<w>")),
    )


@pytest.mark.parametrize(
    ("params", "ops", "planted", "expected"),
    [
        pytest.param(
            {"lookup": "open", "duration_s": 1},
            1,
            {("close", 1): errno.EIO},
            (
                0,
                {"EIO": 1},
                {"close EIO": 1},
                [("atomic_replace", 1, 0, None), ("no_estale", 1, 0, None)],
                (
                    ErrorKind.IO_ERROR,
                    (
                        "replace faults: close EIO 1, first reader r1 f0 op 1: close "
                        "of <w>/f0 raised EIO; 1 of 1 reads checked"
                    ),
                ),
            ),
            id="open-lookup",
        ),
        pytest.param(
            {"holder": "reader_node"},
            2,
            {("close", 1): errno.EIO},
            (
                1,
                {"EIO": 1},
                {"close EIO": 1},
                [("atomic_replace", 2, 0, None), ("no_estale", 2, 0, None)],
                (
                    ErrorKind.IO_ERROR,
                    (
                        "replace faults: close EIO 1, first reader r1 f0 op 2: close "
                        "of <w>/f0 raised EIO; 2 of 2 reads checked"
                    ),
                ),
            ),
            id="replaced-held-fd",
        ),
        pytest.param(
            {"holder": "reader_node"},
            1,
            {("readv", 1): errno.EIO, ("close", 1): errno.EIO},
            (
                0,
                {"EIO": 1},
                {"close EIO": 1, "read EIO": 1},
                [("atomic_replace", 0, 0, None), ("no_estale", 0, 0, None)],
                (
                    ErrorKind.IO_ERROR,
                    (
                        "replace faults: close EIO 1, read EIO 1, first reader r1 f0 "
                        "op 1: read of <w>/f0 raised EIO; 0 of 1 reads checked"
                    ),
                ),
            ),
            id="failed-held-read",
        ),
    ],
)
def test_replace_lookup_close_fault_fails_its_op(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    ops: int,
    planted: dict[tuple[str, int], int],
    expected: tuple[Any, ...],
) -> None:
    """Reader rank 1 looks f0 up `ops` times, as `_file_ops` makes them, and a close
    raises EIO: the one after a `lookup=open` lookup's `fstat`, the one of the fd
    that a `holder=reader_node` lookup replaces, in the second op, or the one
    after a held read whose `readv` raised EIO. The close fails its op, counts in
    the reader's raw `faults`, and fails the run with `io_error` naming the close,
    or the read's EIO first when the read failed, while a lookup or read that
    returned is still judged."""
    replace = coord.ReplaceParams.model_validate({**params, "file_size": 64})
    got = _file_ops(tmp_path, monkeypatch, replace, ops, planted)
    assert got == expected


def test_replace_stale_final_reread_is_a_close_to_open_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader read version 3, the last, in the phase, and f0 holds version 1
    again when verify rereads it, as a client that serves a stale copy after the
    last rename would. The reread opened f0 after that rename, so it is a
    `close_to_open` violation as well as an older read."""
    real = coord.ReplaceScenario.verify

    def verify(self: coord.ReplaceScenario, ctx: RunContext, params: Any) -> Any:
        if ctx.rank.rank == 1:
            stale = coord._stamped(params.file_size, params.seed, 0, 0, 1, 0)
            (ctx.workdir / "f0").write_bytes(stale)
        return real(self, ctx, params)

    monkeypatch.setattr(coord.ReplaceScenario, "verify", verify)
    params = {"replaces": 3, "file_size": 4096}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    checks = {
        c["property"]: (c["checked"], c["violations"], c["example"])
        for c in record["semantics"]
    }
    assert (codes, record["error"]["kind"], checks["close_to_open"]) == (
        [4, 4],
        "verify_mismatch",
        (1, 1, f"reader 1 {w}/f0: reread version 1, not 3"),
    )


@pytest.mark.parametrize(
    ("shape", "flipped", "where", "miss"),
    [
        ({"unit": "file"}, "f0", "f0", "digest mismatch"),
        (
            {"unit": "tree", "tree_files": 2},
            "t0.v000003/f00001",
            "t0.CURRENT",
            "mixed versions",
        ),
    ],
)
def test_replace_reread_catches_a_flip_after_the_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: dict[str, Any],
    flipped: str,
    where: str,
    miss: str,
) -> None:
    """The reader saw the last version in the phase, and one byte of it flips
    before verify, whose reread of every judged file or tree finds the flip."""
    real = coord.ReplaceScenario.verify

    def verify(self: coord.ReplaceScenario, ctx: RunContext, params: Any) -> Any:
        if ctx.rank.rank == 1:
            path = ctx.workdir / flipped
            data = bytearray(path.read_bytes())
            data[len(data) // 2] ^= 0xFF
            path.write_bytes(data)
        return real(self, ctx, params)

    monkeypatch.setattr(coord.ReplaceScenario, "verify", verify)
    params = {"replaces": 3, "file_size": 4096, **shape}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    reads = record["phases"][0]["ops"] + 1
    w = f"{tmp_path}/prism-{record['run_id']}"
    message = (
        f"atomic_replace violated 1 of {reads}, first reader 1 {w}/{where}: {miss} "
        f"on read {reads}"
    )
    assert (codes, record["error"]) == ([4, 4], _verify_mismatch(message, rank=1))


@pytest.mark.parametrize("leave", ["killed", "link", "terminated"])
@pytest.mark.parametrize("first", ["reread", "loss"])
@pytest.mark.parametrize(
    ("shape", "flipped", "where", "miss"),
    [
        ({"unit": "file"}, "f0", "f0", "digest mismatch"),
        (
            {"unit": "tree", "tree_files": 2},
            "t0.v000003/f00001",
            "t0.CURRENT",
            "mixed versions",
        ),
    ],
    ids=["file", "tree"],
)
def test_replace_reread_flip_survives_a_rank_lost_in_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: dict[str, Any],
    flipped: str,
    where: str,
    miss: str,
    first: str,
    leave: Literal["killed", "link", "terminated"],
) -> None:
    """Under `writers_at=last` reader rank 0 finds a byte flipped after the phase in
    its verify reread, and writer rank 1 leaves as its verify returns, killed,
    with its link broken, or by SIGTERM, and rank 0 meets the loss. Rank
    1 leaves once rank 0's reread returned, or rank 0's reread starts once rank
    1's thread ended, its teardown stage included. The record keeps the flip as
    `verify_mismatch`, with the loss after it, since a rank that left removes no
    file that rank 0 rereads."""

    def flip(self: coord.ReplaceScenario, ctx: RunContext) -> None:
        path = ctx.workdir / flipped
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0xFF
        path.write_bytes(data)

    reread = threading.Event()
    # Rank 1's verify meets no other rank, so rank 1 leaves as it returns.
    lose_in_verify(
        monkeypatch,
        coord.ReplaceScenario,
        flip,
        at=0,
        leave=leave,
        when=reread if first == "reread" else None,
    )
    threads: dict[int, threading.Thread] = {}
    # Rank 0 rereads without waiting for rank 1, so it may get there before rank 1
    # starts its verify and notes its thread.
    noted_1 = threading.Event()
    verify = coord.ReplaceScenario.verify

    def noted(self: coord.ReplaceScenario, ctx: RunContext, params: Any) -> Any:
        threads[ctx.rank.rank] = threading.current_thread()
        if ctx.rank.rank == 1:
            noted_1.set()
        return verify(self, ctx, params)

    def ordered(real: Callable[..., Any]) -> Callable[..., Any]:
        def run(self: coord.ReplaceScenario, *args: Any) -> Any:
            try:
                if first == "loss":
                    assert noted_1.wait(HANG_S), "rank 1 never started its verify"
                    threads[1].join(HANG_S)
                    assert not threads[1].is_alive(), "rank 1 never ended"
                return real(self, *args)
            finally:
                reread.set()

        return run

    monkeypatch.setattr(coord.ReplaceScenario, "verify", noted)
    for name in ("_reread_files", "_reread_trees"):
        real = getattr(coord.ReplaceScenario, name)
        monkeypatch.setattr(coord.ReplaceScenario, name, ordered(real))
    params = {"replaces": 3, "file_size": 4096, "writers_at": "last", **shape}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    # Reader rank 0 judged each of its phase reads and its reread.
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r0-replace.json"
    checked = json.loads(raw.read_text())["reads"] + 1
    message = (
        f"atomic_replace violated 1 of {checked}, first reader 0 {w}/{where}: "
        f"{miss} on read {checked}; rank 1 also failed, rank_lost: lost rank 1"
    )
    assert (codes, record["error"]) == (
        {"killed": [4], "link": [4, 4], "terminated": [4, 143]}[leave],
        _verify_mismatch(message),
    )


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize("flipped", [True, False])
def test_replace_reread_raise_keeps_an_earlier_flip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flipped: bool, kind: str
) -> None:
    """A byte of f0 that flips after the phase, and a verify reread of f1 that
    raises, out of descriptors, EIO, or a bug, fail the run with the flip that the
    reread of f0 judged, followed by the raise, on both ranks. Rank 1's verify
    sends no doc, so no judge runs, and the check counts every read that rank 1
    judged. The raise alone keeps its `scenario_error`."""
    real_verify, real_read = coord.ReplaceScenario.verify, faults.read_into_and_close
    armed = threading.local()
    f0: list[str] = []

    def verify(self: coord.ReplaceScenario, ctx: RunContext, params: Any) -> Any:
        if ctx.rank.rank == 1:
            if flipped:
                path = ctx.workdir / "f0"
                data = bytearray(path.read_bytes())
                data[len(data) // 2] ^= 0xFF
                path.write_bytes(data)
            armed.path = f"{ctx.workdir}/f1"
        return real_verify(self, ctx, params)

    def read(path: Any, *args: Any) -> Any:
        if str(path) == getattr(armed, "path", None):
            later_error(kind, str(path))
        if str(path).endswith("/f0"):
            f0.append(str(path))
        return real_read(path, *args)

    monkeypatch.setattr(coord.ReplaceScenario, "verify", verify)
    monkeypatch.setattr(coord, "read_into_and_close", read)
    params = {"replaces": 3, "file_size": 4096, "files": 2}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    later = later_words(kind, f"{w}/f1")
    if not flipped:
        assert (codes, *_kept(record, None, later)) == (
            [4, 4],
            "scenario_error",
            1,
            True,
        )
        return
    # Rank 1 judged each of its phase reads and its reread of f0.
    raw = tmp_path / "out" / f"{record['run_id']}-coord" / "r1-replace.json"
    checked = json.loads(raw.read_text())["reads"] + 1
    # The reread of f0 is its last read, every read of it judged.
    witness = (
        f"atomic_replace violated 1 of {checked}, first reader 1 {w}/f0: digest "
        f"mismatch on read {len(f0)}"
    )
    assert (codes, *_kept(record, witness, f"rank 1 {later}")) == (
        [4, 4],
        "verify_mismatch",
        1,
        True,
    )


def test_replace_judges_each_file_by_its_own_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Writer 1's clock jumps 10 s past the 5 s stonewall as it writes version 2 of
    # file 1, so it stops there while writer 0 writes file 0 up to version 4. A
    # file judged against the other writer's rounds would miss its last version.
    clock = _ThreadSkewClock()
    real = coord.ReplaceScenario._write

    def planted(
        self: coord.ReplaceScenario, ctx: RunContext, params: Any, i: int, v: int
    ) -> None:
        real(self, ctx, params, i, v)
        if i == 1 and v == 2:
            clock.jump(10 * 10**9)

    monkeypatch.setattr(coord.ReplaceScenario, "_write", planted)
    params = {
        "writers": 2,
        "files": 2,
        "replaces": 4,
        "duration_s": 5,
        "timeout_s": 0.2,
    }
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 3, monkeypatch, clock=clock
    )
    checks = {
        c["property"]: (c["checked"], c["violations"]) for c in record["semantics"]
    }
    assert (codes, record["status"], checks["close_to_open"]) == (
        [0, 0, 0],
        "ok",
        (2, 0),
    )


@pytest.mark.parametrize(
    "interval_ms", [pytest.param(150, id="past"), pytest.param(100, id="on")]
)
def test_replace_writer_starts_no_round_after_its_pause_wakes_at_the_stonewall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interval_ms: int
) -> None:
    """The writer's `replace_interval_ms` pause before round 2 ends past the 0.1 s
    stonewall, or exactly on it, on a clock that only each rank's own pauses move.
    So the writer stops after round 1, and `close_to_open` judges version 1, which
    the file holds. The base build wrote version 2."""
    clock = _RankClock()
    written: list[int] = []
    real = coord.ReplaceScenario._write

    def logged(
        self: coord.ReplaceScenario, ctx: RunContext, params: Any, i: int, v: int
    ) -> None:
        written.append(v)
        real(self, ctx, params, i, v)

    monkeypatch.setattr(coord.ReplaceScenario, "_write", logged)
    params = {
        "replaces": 2,
        "duration_s": 0.1,
        "replace_interval_ms": interval_ms,
        "read_interval_ms": 10,
        "file_size": 64,
    }
    codes, record = run_ranks(
        "coord.replace",
        tmp_path,
        params,
        2,
        monkeypatch,
        sleep=clock.advance,
        clock=clock,
    )
    checks = {
        c["property"]: (c["checked"], c["violations"]) for c in record["semantics"]
    }
    assert (codes, written, checks["close_to_open"]) == ([0, 0], [0, 1], (1, 0))


@pytest.mark.parametrize(
    ("name", "params", "expected"),
    [
        pytest.param(
            "coord.replace",
            {
                "writers": 1,
                "unit": "tree",
                "mutate": "siblings",
                "tree_files": 4,
                "file_size": "4KiB",
                "replaces": 5,
                "duration_s": 5,
            },
            ([0, 1], [False, True], 1),
            id="replace-writer",
        ),
        pytest.param(
            "coord.pingpong",
            {"rounds": 4, "duration_s": 5, "pairing": "same_node"},
            ([4, 0], [False, False], 1),
            id="pingpong-partner",
        ),
    ],
)
def test_exhausted_ranks_count_the_ranks_that_had_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    params: dict[str, Any],
    expected: tuple[list[int], list[bool], int],
) -> None:
    """The `coord.replace` writer records no ops but takes its 5 rounds from
    `op_range`, so it counts when it ends them before the 5 s stonewall, which the
    reader passes when its clock alone jumps 10 s after its first read. The
    `coord.pingpong` partner follows its initiator's 4 rounds without `op_range`
    and records no ops, so it never counts, while its initiator counts."""
    clock = _ThreadSkewClock()

    def late(real: Callable[..., Any], *args: Any) -> Any:
        clock.jump(10 * 10**9)
        return real(*args)

    _plant(monkeypatch, "_tree_obs", 1, late)
    codes, record = run_ranks(name, tmp_path, params, 2, monkeypatch, clock=clock)
    [phase] = record["phases"]
    ranks = phase["per_rank"]
    assert (
        codes,
        [r["ops"] for r in ranks],
        [r["duration_ns"] >= 5 * 10**9 for r in ranks],
        phase["exhausted_ranks"],
    ) == ([0, 0], *expected)


def test_replace_reader_without_files_never_counts_as_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `placement=cross_node` reader 1 shares node 0 with the only writer, so
    it judges no file, takes no index from `op_range`, and has no work. The writer
    and readers 2 and 3 run to the 10 us stonewall of a clock that each reading
    moves 1 ns, so no rank counts in `exhausted_ranks`. The base build counted
    reader 1, and the phase read `work exhausted`."""

    def nfs(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(update={"fs_type": "nfs"})

    params = {"placement": "cross_node", "replaces": 10**6, "duration_s": 1e-5}
    codes, record = run_ranks(
        "coord.replace",
        tmp_path,
        params,
        4,
        monkeypatch,
        nodes=2,
        probe=nfs,
        clock=TickingClock(),
    )
    [phase] = record["phases"]
    caveats = phase_caveats(PhaseRecord.model_validate(phase))
    assert (codes, phase["exhausted_ranks"], "work exhausted" in caveats) == (
        [0] * 4,
        0,
        False,
    )


_NO_FDS = (
    "raised EMFILE: the client ran out of file descriptors, a client limit and not "
    "a storage error; raise RLIMIT_NOFILE or fs.file-max"
)
_REPLACE_FILE = {
    "writers": 1,
    "files": 1,
    "replaces": 4,
    "unit": "file",
    "placement": "cross_node",
    "timeout_s": 0.2,
}
_HELD_CLOSES = {
    "reader-raised-read": (
        "coord.replace",
        {**_REPLACE_FILE, "holder": "reader_node"},
        "_read_versions",
        {"readv": errno.EMFILE, "close": errno.EIO},
        1,
        "io_error",
        f"read of <w>/f0 {_NO_FDS}; close of <w>/f0 raised EIO",
    ),
    "reader-healthy": (
        "coord.replace",
        {**_REPLACE_FILE, "holder": "reader_node"},
        "_read_versions",
        {},
        None,
        None,
        None,
    ),
    "writer-failed-rename": (
        "coord.replace",
        {**_REPLACE_FILE, "holder": "writer_node"},
        "_mutate",
        {"rename": errno.EIO, "close": errno.EIO},
        0,
        "io_error",
        (
            "[Errno 5] Input/output error: '<w>/f0.tmp' -> '<w>/f0'; "
            "close of <w>/f0 raised EIO"
        ),
    ),
    "writer-healthy": (
        "coord.replace",
        {**_REPLACE_FILE, "holder": "writer_node"},
        "_mutate",
        {},
        None,
        None,
        None,
    ),
    "excl-raised-read": (
        "coord.lock",
        {"lock_kind": "excl_file", "ops_per_rank": 2, "duration_s": None},
        "_run_ops",
        {"pread": errno.EMFILE, "close": errno.EIO},
        1,
        "io_error",
        f"pread of <w>/counter-0 {_NO_FDS}; close of <w>/counter-0 raised EIO",
    ),
}
"""Each case: the scenario and params on two ranks, the method whose calls the
faults hit on rank 1 (on rank 0 for the writer of `coord.replace`), the planted
errnos, on `f0` or `counter-0`, and on the temp file the `rename` from, and the
failed rank, kind, and message of the run's error, with the workdir as `<w>`."""


@pytest.mark.parametrize("case", _HELD_CLOSES)
def test_held_fds_close_on_every_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A held read whose classification raises, a rename that fails while the
    writer holds the file it replaces, and an increment whose read raises close
    every fd the faulted method opened, and the run's error names a failed close
    after the error that ended the op. The writer and the reader of
    `coord.replace` take turns on one clock, so the reader's 0.2 s `timeout_s`
    cannot run out between two of the writer's rounds."""
    scenario, params, method, planted, rank, kind, message = _HELD_CLOSES[case]
    armed = threading.local()
    opened: dict[int, str] = {}
    real_open, real_readv, real_pread = os.open, os.readv, os.pread
    real_close, real_rename = os.close, os.rename

    def fail(call: str, path: str) -> None:
        code = planted.get(call)
        target = re.search(r"/(f0|counter-0)(\.tmp)?$", path)
        if getattr(armed, "on", False) and code and target:
            raise OSError(code, os.strerror(code), path)

    def open_(path: Any, flags: int, *rest: Any, **kw: Any) -> int:
        fd = real_open(path, flags, *rest, **kw)
        if getattr(armed, "on", False) and re.search(r"/(f0|counter-0)$", str(path)):
            opened[fd] = str(path)
        return fd

    def readv(fd: int, buffers: Any) -> int:
        fail("readv", opened.get(fd, ""))
        return real_readv(fd, buffers)

    def pread(fd: int, n: int, offset: int) -> bytes:
        fail("pread", opened.get(fd, ""))
        return real_pread(fd, n, offset)

    def rename(src: Any, dst: Any) -> None:
        if getattr(armed, "on", False) and planted.get("rename"):
            code = planted["rename"]
            raise OSError(code, os.strerror(code), str(src), None, str(dst))
        real_rename(src, dst)

    def close(fd: int) -> None:
        path = opened.pop(fd, "")
        real_close(fd)
        fail("close", path)

    owner = coord.ReplaceScenario if scenario == "coord.replace" else coord.LockScenario
    real_method = getattr(owner, method)
    faulted_rank = 0 if method == "_mutate" else 1

    def faulted(self: Any, *args: Any) -> Any:
        ctx = next(a for a in args if isinstance(a, RunContext))
        armed.on = ctx.rank.rank == faulted_rank
        try:
            return real_method(self, *args)
        finally:
            armed.on = False

    for name, fake in (("open", open_), ("readv", readv), ("pread", pread)):
        monkeypatch.setattr(os, name, fake)
    monkeypatch.setattr(os, "rename", rename)
    monkeypatch.setattr(os, "close", close)
    monkeypatch.setattr(owner, method, faulted)

    def nfs(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(update={"fs_type": "nfs"})

    timing = (
        _replaces_on_one_clock(monkeypatch, 1) if scenario == "coord.replace" else {}
    )
    codes, record = run_ranks(
        scenario, tmp_path, params, 2, monkeypatch, nodes=2, probe=nfs, **timing
    )
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    error = record["error"]
    assert opened == {}
    if kind is None or message is None:
        assert (codes, error) == ([0, 0], None)
        return
    assert (codes, error["kind"], error["rank"], error["message"]) == (
        [4, 4],
        kind,
        rank,
        message.replace("<w>", workdir),
    )


def _cut_claim_verify(
    monkeypatch: pytest.MonkeyPatch, plant: Callable[[Path], object]
) -> None:
    """Call `plant` with the workdir before rank 0's claim verify, and make its
    listing of `claimed/s1` fail with EIO before it returns a name."""
    real = coord.ClaimScenario.verify

    def verify(
        self: coord.ClaimScenario, ctx: RunContext, p: coord.ClaimParams
    ) -> None:
        plant(ctx.workdir)
        with monkeypatch.context() as m:
            cut_scan(m, lambda path: path == str(ctx.workdir / "claimed" / "s1"), [])
            real(self, ctx, p)

    monkeypatch.setattr(coord.ClaimScenario, "verify", verify)


def test_claim_cut_listing_keeps_a_claim_it_showed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task claimed in `claimed/s0` and back in `todo/s0` fails the run with
    `verify_mismatch` though the listing of `claimed/s1` failed, with the EIO
    after it."""
    _cut_claim_verify(monkeypatch, lambda w: (w / "todo/s0/t0000000").touch())
    params = {"tasks_per_rank": 3, "shards": 2}

    codes, record = run_ranks("coord.claim", tmp_path, params, 1, monkeypatch)

    w = f"{tmp_path}/prism-{record['run_id']}"
    [check] = record["semantics"]
    first, rest = record["error"]["message"].split("; ", 1)
    assert (codes, record["error"]["kind"], check["checked"], check["violations"]) == (
        [4],
        "verify_mismatch",
        2,
        1,
    )
    assert first.startswith(
        f"rename_exclusive violated 1 of 2, first task {w}/todo/s0/t0000000 "
        f"claimed by rank 0, as {w}/claimed/s0/t0000000.r0, and left in {w}/todo/s0"
    ), first
    assert f"listdir of {w}/claimed/s1 raised EIO" in rest, rest


def test_claim_cut_listing_alone_judges_only_listed_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed listing of `claimed/s1` over a healthy queue leaves its task
    unjudged, never in neither directory, and the run fails with
    `scenario_error` naming the EIO, whose words count that task as skipped,
    `2 of 3 tasks`."""
    _cut_claim_verify(monkeypatch, lambda w: None)
    params = {"tasks_per_rank": 3, "shards": 2}

    codes, record = run_ranks("coord.claim", tmp_path, params, 1, monkeypatch)

    w = f"{tmp_path}/prism-{record['run_id']}"
    [check] = record["semantics"]
    assert (codes, record["error"]["kind"], check["checked"], check["violations"]) == (
        [4],
        "scenario_error",
        2,
        0,
    )
    assert record["error"]["message"] == (
        f"verify faults: listdir EIO 1, first listdir of {w}/claimed/s1 raised EIO; "
        "3 of 4 directories, 2 of 3 tasks checked"
    )


@pytest.mark.parametrize(
    ("event", "perturb", "lead", "wrong"),
    [
        pytest.param(
            "create",
            lambda pair: (pair / "extra").touch(),
            ["extra"],
            "pair0/extra is not a name any round created",
            id="extra",
        ),
        pytest.param(
            "delete",
            lambda pair: (pair / "d1").touch(),
            ["d1"],
            "pair0/d1 is still present, the initiator deleted it in round 1",
            id="present",
            marks=pytest.mark.integration,
        ),
    ],
)
def test_visibility_work_check_keeps_what_a_cut_listing_showed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    event: str,
    perturb: Callable[[Path], object],
    lead: list[str],
    wrong: str,
) -> None:
    """The initiator's listing returns a name that no round left, then fails with
    EIO, and the run fails with `verify_mismatch` naming the name, with the EIO
    after it. A listing that returns only names the rounds left fails with
    `scenario_error` and names no file missing. Each case runs a two-rank
    coord.visibility job of 5 rounds, and the `present` case took over 2 s on CI, so
    it runs with the integration tests."""
    real = coord.VisibilityScenario.verify

    def verify(self: Any, ctx: RunContext, params: Any) -> Any:
        if self._seat.role == "initiator":
            perturb(self._seat.dir)
            with monkeypatch.context() as m:
                cut_scan(m, lambda p: p == str(self._seat.dir), lead)
                return real(self, ctx, params)
        return real(self, ctx, params)

    monkeypatch.setattr(coord.VisibilityScenario, "verify", verify)
    params = {"rounds": 5, "pairing": "same_node", "duration_s": None, "event": event}
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    error = record["error"]
    pair = f"{tmp_path}/prism-{record['run_id']}/pair0"
    assert (codes, error["kind"]) == ([4, 4], "verify_mismatch")
    assert error["message"] == (
        f"{tmp_path}/prism-{record['run_id']}/{wrong}; listdir of {pair} raised EIO"
    )


def test_visibility_work_check_cut_listing_alone_names_nothing_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An initiator listing that returns `n0` of the five files the rounds made,
    then fails with EIO, fails the run with `scenario_error` naming the EIO, and
    no file it did not return counts as missing."""
    real = coord.VisibilityScenario.verify

    def verify(self: Any, ctx: RunContext, params: Any) -> Any:
        if self._seat.role != "initiator":
            return real(self, ctx, params)
        with monkeypatch.context() as m:
            cut_scan(m, lambda p: p == str(self._seat.dir), ["n0"])
            return real(self, ctx, params)

    monkeypatch.setattr(coord.VisibilityScenario, "verify", verify)
    params = {"rounds": 5, "pairing": "same_node", "duration_s": None}
    codes, record = run_ranks("coord.visibility", tmp_path, params, 2, monkeypatch)
    pair = f"{tmp_path}/prism-{record['run_id']}/pair0"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4, 4],
        "scenario_error",
        (
            f"verify faults: listdir EIO 1, first listdir of {pair} raised EIO; 0 of 1 "
            "directories checked"
        ),
    )


def test_claim_cut_listing_keeps_a_foreign_entry_it_showed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A foreign name listed in `claimed/s0` leads the run's error though the
    listing of `claimed/s1` failed, whose EIO follows it."""
    _cut_claim_verify(
        monkeypatch, lambda w: (w / "claimed/s0/.nfs000000000001").touch()
    )
    params = {"tasks_per_rank": 3, "shards": 2}

    codes, record = run_ranks("coord.claim", tmp_path, params, 1, monkeypatch)

    w = f"{tmp_path}/prism-{record['run_id']}"
    message = (
        "verify: unexpected entries in claimed/: 1, first .nfs000000000001; rank 0 "
        f"also failed, scenario_error: verify faults: listdir EIO 1, first listdir "
        f"of {w}/claimed/s1 raised EIO; 3 of 4 directories, 2 of 3 tasks checked"
    )
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "scenario_error",
        message,
    )


def _no_phase_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop each coord.replace reader before its first phase read, so only verify's
    reread can show the writer's last version."""

    def read_versions(self: Any, phase: Any, ctx: Any, params: Any, rec: Any) -> None:
        self._loop_ns = 0

    monkeypatch.setattr(coord.ReplaceScenario, "_read_versions", read_versions)


def _reread_raises(
    monkeypatch: pytest.MonkeyPatch, kind: str | None, suffixes: tuple[str, ...]
) -> None:
    """Make each verify read of a path ending in one of `suffixes` raise the
    `kind` error of `LATER`, and every read go through when `kind` is None."""
    real = faults.read_into_and_close

    def read(path: Any, *args: Any) -> Any:
        if kind is not None and str(path).endswith(suffixes):
            later_error(kind, str(path))
        return real(path, *args)

    monkeypatch.setattr(coord, "read_into_and_close", read)


@pytest.mark.parametrize("unit", ["file", "tree"])
@pytest.mark.parametrize("kind", [None, "EMFILE", "EIO", "bug"])
def test_replace_reread_that_raises_invents_no_close_to_open_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unit: str, kind: str | None
) -> None:
    """Rank 1 reads nothing in the phase, and its verify reread of the only file
    or tree pointer raises an EMFILE, an EIO, or a bug. Nothing of rank 1 ever
    showed that file, so the run fails with the reread's `scenario_error` alone,
    and each check of rank 1's verify judged nothing and found no violation. A
    reread that raises nothing checks the file and passes."""
    _no_phase_reads(monkeypatch)
    _reread_raises(monkeypatch, kind, ("/f0", "/t0.CURRENT"))
    params: dict[str, Any] = {"replaces": 3, "duration_s": 60, "files": 1}
    if unit == "tree":
        params |= {"unit": "tree", "tree_files": 2, "file_size": 64}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    checks = {
        c["property"]: (c["checked"], c["violations"]) for c in record["semantics"]
    }
    if kind is None:
        assert (codes, record["status"], checks["close_to_open"]) == (
            [0, 0],
            "ok",
            (1, 0),
        )
        return
    assert (codes, record["error"]["kind"], checks) == (
        [4, 4],
        "scenario_error",
        {"atomic_replace": (0, 0), "no_estale": (0, 0), "close_to_open": (0, 0)},
    ), record["error"]


@pytest.mark.parametrize("unit", ["file", "tree"])
def test_replace_reread_raise_counts_each_later_reread_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unit: str
) -> None:
    """Rank 1 reads nothing in the phase, and of its verify rereads of 3 files or
    tree pointers the first meets EIO and the second runs out of descriptors.
    The run fails with the raise, followed by the EIO as a storage error of
    verify, which counts the first reread unread and the second and third as
    skipped."""
    _no_phase_reads(monkeypatch)
    real = faults.read_into_and_close
    name = "f" if unit == "file" else "t"
    tail = "" if unit == "file" else ".CURRENT"

    def read(path: Any, *args: Any) -> Any:
        if str(path).endswith(f"/{name}0{tail}"):
            return Fault("read", "EIO", str(path)), None
        if str(path).endswith(f"/{name}1{tail}"):
            later_error("EMFILE", str(path))
        return real(path, *args)

    monkeypatch.setattr(coord, "read_into_and_close", read)
    params: dict[str, Any] = {"replaces": 3, "duration_s": 60, "files": 3}
    if unit == "tree":
        params |= {"unit": "tree", "tree_files": 2, "file_size": 64}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": (
                f"open of {w}/{name}1{tail} {EMFILE_WORDS}; rank 1 also failed, "
                f"scenario_error: verify faults: read EIO 1, first reader r1 "
                f"{name}0 reread: read of {w}/{name}0{tail} raised EIO; 0 of 3 "
                "reads checked"
            ),
            "rank": 1,
            "capability": None,
        },
    )


_EIO_T0 = (
    "verify faults: close EIO 1, first reader r1 t0 reread: close of "
    "<w>/t0.CURRENT raised EIO"
)
"""The storage error words of a `coord.replace` verify whose reread of tree 0 read
the pointer whole and then met EIO on its close, without the reads checked."""

_EMFILE_T0 = f"open of <w>/t0.v000003/f00000 {EMFILE_WORDS}"
"""The error words of the EMFILE of the open of the first file of version 3 of
tree 0."""


def _close_eio_then_emfile(
    path: str, view: memoryview
) -> tuple[int | Fault, Fault | None]:
    """Read `path` into `view`, but give the close of tree 0's pointer EIO, and
    raise the EMFILE of the open of the first file of version 3 of tree 0."""
    if path.endswith("/t0.CURRENT"):
        got, _ = faults.read_into_and_close(path, view)
        return got, Fault("close", "EIO", path)
    if path.endswith("/t0.v000003/f00000"):
        later_error("EMFILE", path)
    return faults.read_into_and_close(path, view)


@pytest.mark.parametrize(
    ("retry", "kind", "message"),
    [
        pytest.param(
            False,
            "scenario_error",
            f"{_EMFILE_T0}; rank 1 also failed, scenario_error: {_EIO_T0}; 0 of 3 "
            "reads checked",
            id="no-retry",
        ),
        pytest.param(
            True,
            "verify_mismatch",
            "atomic_replace violated 1 of 1, first reader 1 <w>/t0.CURRENT: open of "
            f"<w>/t0.v000003/f00000 raised ENOENT on read 1; {_EIO_T0}; 1 of 4 reads "
            f"checked; rank 1 also failed, scenario_error: {_EMFILE_T0}",
            id="retry",
        ),
    ],
)
def test_replace_first_tree_reread_keeps_a_failed_close_through_a_later_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retry: bool,
    kind: str,
    message: str,
) -> None:
    """Rank 1 reads nothing in the phase, and in verify its first tree reread
    reads t0's pointer whole, whose close raises EIO, and then runs out of
    descriptors on the open of the version's first file. The run fails with the
    raise, followed by the close's EIO as a storage error of verify, where each
    of the 3 planned rereads counts as skipped. With a retry of t0 in the phase
    log, of a version that no round removed, verify judges that retry a missing
    file before the first reread, so the run fails with that `atomic_replace`
    violation, followed by the close's EIO, whose words count the judged retry
    among 4 reads, and the raise. The retry arm runs on targets that both ranks
    read as ext4, so the run has a local mount's promises whatever mount holds
    `tmp_path`."""
    _no_phase_reads(monkeypatch)
    real_reread = coord.ReplaceScenario._reread_trees

    def reread_trees(self: coord.ReplaceScenario, *args: Any) -> None:
        if retry:
            first = f"{self._root}/t0.v000003/f00000"
            self._trees[0].append(coord.Retry(3, first, 0))
        real_reread(self, *args)

    monkeypatch.setattr(coord, "read_into_and_close", _close_eio_then_emfile)
    monkeypatch.setattr(coord.ReplaceScenario, "_reread_trees", reread_trees)
    params = {
        "unit": "tree",
        "tree_files": 2,
        "file_size": 64,
        "replaces": 3,
        "duration_s": 60,
        "files": 3,
    }
    probe = _mounts(("ext4", {}), ("ext4", {})) if retry else posix.target_info
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 2, monkeypatch, probe=probe
    )
    w = f"{tmp_path}/prism-{record['run_id']}"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": kind,
            "message": message.replace("<w>", w),
            "rank": 1,
            "capability": None,
        },
    )


@pytest.mark.parametrize("raises", [False, True])
def test_stat_lookup_reread_that_raises_invents_no_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raises: bool
) -> None:
    """Under `lookup=stat` no phase read shows a version, so `close_to_open`
    rests on verify's reread alone. Rank 1's reread of f0 raises EMFILE before it
    reaches f1, so `close_to_open` judges nothing and the run fails with the
    EMFILE's `scenario_error`."""
    _reread_raises(monkeypatch, "EMFILE" if raises else None, ("/f0",))
    params = {"replaces": 5, "duration_s": 0.2, "files": 2, "lookup": "stat"}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    checks = {
        c["property"]: (c["checked"], c["violations"]) for c in record["semantics"]
    }
    want = ([4, 4], "scenario_error", (0, 0)) if raises else ([0, 0], None, (2, 0))
    error = record["error"]
    got = checks.get("close_to_open")
    assert (codes, error and error["kind"], got) == want, error


def test_check_append_judges_only_the_whole_chunks_of_a_cut_read() -> None:
    """A read cut short after 2 whole 64-byte chunks and 10 bytes of a third
    checks those 2 chunks: a chunk that fails its digest counts, while the short
    third chunk and the 2 records no chunk holds count nothing, since the rest
    of the log is unread. A whole read of the same bytes counts the torn and
    short chunks and the 3 records no whole chunk holds."""
    good, torn = coord._append_record(0, 0, 64), coord._append_record(0, 1, 64)
    torn = torn[:40] + bytes([torn[40] ^ 0xFF]) + torn[41:]
    log = good + torn + coord._append_record(1, 0, 64)[:10]
    cut = check_append(64, [2, 2], log, "/w/log", whole=False)
    whole = check_append(64, [2, 2], log, "/w/log")
    assert cut == Tally("append_atomic", 2, 1, "chunk 2 of /w/log fails its digest")
    assert (whole.checked, whole.violations) == (4, 5)


def _read_log_then_eio(monkeypatch: pytest.MonkeyPatch, flip: bool) -> None:
    """Flip a byte of the first record of the coord.append log after the phase
    when `flip`, and make every whole verify read raise EIO after its last
    chunk, so the read returns every byte of the log and then fails."""
    real_verify, real_chunks = coord.AppendScenario.verify, faults._chunks

    def verify(self: Any, ctx: Any, params: Any) -> Any:
        if flip and ctx.rank.rank == 0:
            path = ctx.workdir / "log"
            data = bytearray(path.read_bytes())
            data[40] ^= 0xFF
            path.write_bytes(data)
        return real_verify(self, ctx, params)

    def chunks(fd: int) -> Iterator[bytes]:
        yield from real_chunks(fd)
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(coord.AppendScenario, "verify", verify)
    monkeypatch.setattr(faults, "_chunks", chunks)


def test_append_verify_names_its_read_fault_before_its_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's verify read of the log raises EIO before it got a byte, after
    which the close of the log raises EIO too. The log is unread, so the run
    fails with both faults of verify, whose words name the read's EIO, met
    first, and records no check."""
    real = faults.read_whole_and_close

    def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        if not str(path).endswith("/log"):
            return real(path)
        return Fault("read", "EIO", str(path)), Fault("close", "EIO", str(path))

    monkeypatch.setattr(coord, "read_whole_and_close", read)
    params = {"records_per_rank": 4, "record_size": 64}
    codes, record = run_ranks("coord.append", tmp_path, params, 2, monkeypatch)
    log = f"{tmp_path}/prism-{record['run_id']}/log"
    message = (
        f"verify faults: close EIO 1, read EIO 1, first verify: read of {log} raised "
        "EIO; 0 of 1 files checked"
    )
    assert (codes, record["error"], record["semantics"]) == (
        [4, 4],
        {"kind": "scenario_error", "message": message, "rank": 0, "capability": None},
        [],
    )


@pytest.mark.parametrize("flip", [True, False])
def test_append_torn_record_read_before_an_eio_is_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flip: bool
) -> None:
    """Verify's read of the log gets every byte, a flipped one in the first
    record included, and then raises EIO. `append_atomic`, promised on this
    local mount, fails the run with `verify_mismatch` on the torn chunk, its
    `checked` the 8 whole chunks read, followed by the EIO, which leaves the log
    unread, its one read counted once. A log read whole before the same EIO
    fails with the EIO's `scenario_error` alone and records no check."""
    _read_log_then_eio(monkeypatch, flip)
    params = {"records_per_rank": 4, "record_size": 64}
    codes, record = run_ranks("coord.append", tmp_path, params, 2, monkeypatch)
    log = f"{tmp_path}/prism-{record['run_id']}/log"
    checks = [
        (c["property"], c["checked"], c["violations"]) for c in record["semantics"]
    ]
    eio = (
        f"verify faults: read EIO 1, first verify: read of {log} raised EIO; 0 of 1 "
        "files checked"
    )
    if not flip:
        assert (codes, record["error"]["kind"], checks) == (
            [4, 4],
            "scenario_error",
            [],
        )
        assert record["error"]["message"] == eio
        return
    assert (codes, record["error"]["kind"], checks) == (
        [4, 4],
        "verify_mismatch",
        [("append_atomic", 8, 1)],
    )
    assert record["error"]["message"] == (
        f"append_atomic violated 1 of 8, first chunk 1 of {log} fails its digest; {eio}"
    )


def test_append_cut_read_counts_the_log_read_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify's read of the log gets its first 2 of 8 records, the first with a
    flipped byte, and then raises EIO. `append_atomic` fails the run on the
    torn chunk, its `checked` the 2 whole chunks read, followed by the EIO,
    which leaves the one read of the log unread, as 0 of 1 files."""
    real_verify, real = coord.AppendScenario.verify, faults.read_whole_and_close

    def verify(self: Any, ctx: Any, params: Any) -> Any:
        if ctx.rank.rank == 0:
            path = ctx.workdir / "log"
            data = bytearray(path.read_bytes())
            data[40] ^= 0xFF
            path.write_bytes(data)
        return real_verify(self, ctx, params)

    def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        got, shut = real(path)
        if not str(path).endswith("/log") or not isinstance(got, bytes):
            return got, shut
        cut = faults.CutRead("read", "EIO", str(path))
        cut.held = got[:128]
        return cut, shut

    monkeypatch.setattr(coord.AppendScenario, "verify", verify)
    monkeypatch.setattr(coord, "read_whole_and_close", read)
    params = {"records_per_rank": 4, "record_size": 64}
    codes, record = run_ranks("coord.append", tmp_path, params, 2, monkeypatch)
    log = f"{tmp_path}/prism-{record['run_id']}/log"
    checks = [
        (c["property"], c["checked"], c["violations"]) for c in record["semantics"]
    ]
    message = (
        f"append_atomic violated 1 of 2, first chunk 1 of {log} fails its digest; "
        f"verify faults: read EIO 1, first verify: read of {log} raised EIO; 0 of 1 "
        "files checked"
    )
    assert (codes, record["error"], checks) == (
        [4, 4],
        _verify_mismatch(message),
        [("append_atomic", 2, 1)],
    )


def test_append_repeated_record_is_judged_with_every_ranks_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the phase, a copy of the log's first chunk lands at its end, as a
    client that sends one append twice leaves it. Rank 0 judges the log with
    both ranks' accounts, which `exchange` gave it, so the copy is the one
    violation, a repeated record, and every record of rank 1 counts as one it
    appended, not as one no rank appended."""
    real = coord.AppendScenario.verify
    first: list[tuple[int, int]] = []

    def verify(self: Any, ctx: Any, params: Any) -> Any:
        if ctx.rank.rank == 0:
            path = ctx.workdir / "log"
            data = path.read_bytes()
            first.append(
                (
                    int.from_bytes(data[:8], "little"),
                    int.from_bytes(data[8:16], "little"),
                )
            )
            path.write_bytes(data + data[:64])
        return real(self, ctx, params)

    monkeypatch.setattr(coord.AppendScenario, "verify", verify)
    params = {"records_per_rank": 4, "record_size": 64}
    codes, record = run_ranks("coord.append", tmp_path, params, 2, monkeypatch)
    log = f"{tmp_path}/prism-{record['run_id']}/log"
    [(w, seq)] = first
    [phase] = record["phases"]
    hazards = phase["hazards"]["append"]
    assert (
        codes,
        record["error"],
        _witnessed(record),
        [hazards[k] for k in ("lost", "torn", "duplicated", "foreign")],
    ) == (
        [4, 4],
        _verify_mismatch(
            f"append_atomic violated 1 of 8, first chunk 9 of {log} repeats record "
            f"{seq} of rank {w}"
        ),
        [("append_atomic", True, 8, 1)],
        [0, 0, 1, 0],
    )


def _witnessed(record: dict[str, Any]) -> list[tuple[str, bool, int, int]]:
    return [
        (c["property"], c["promised"], c["checked"], c["violations"])
        for c in record["semantics"]
    ]


@pytest.mark.parametrize(
    ("fs_type", "stamp", "kind", "checked", "violations", "promised"),
    [
        ("ext4", 99, "verify_mismatch", 6, 1, True),
        ("ext4", 0, "verify_mismatch", 6, 1, True),
        ("ext4", 1, "io_error", 5, 0, True),
        ("nfs4", 99, "io_error", 6, 1, False),
        ("nfs4", 0, "io_error", 6, 1, False),
        ("nfs4", 1, "io_error", 5, 0, False),
    ],
)
def test_pingpong_judges_data_before_eio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fs_type: str,
    stamp: int,
    kind: str,
    checked: int,
    violations: int,
    promised: bool,
) -> None:
    """A cut round whose data names another round proves a violation beside EIO.
    The violation leads the run only where close_to_open is promised."""

    def cut(
        real: Callable[..., Any], path: str, view: memoryview
    ) -> tuple[Fault, None]:
        return faults._cut(
            Fault("read", "EIO", path), stamp.to_bytes(8, "little")
        ), None

    _plant(monkeypatch, "read_into_and_close", 1, cut)
    params = {"rounds": 2, "payload_size": 64, "pairing": "same_node", "timeout_s": 10}
    mount: tuple[str, dict[str, str]] = (fs_type, {})
    codes, record = run_ranks(
        "coord.pingpong", tmp_path, params, 2, monkeypatch, probe=_mounts(mount, mount)
    )
    path = f"{tmp_path}/prism-{record['run_id']}/pair0/data"
    fault = (
        "pingpong faults: read EIO 1, first partner r1 pair0/data round 1: "
        f"read of {path} raised EIO; 1 of 2 rounds checked"
    )
    words = (
        "close_to_open violated 1 of 6, first pair 0-1 round 1: flag 1, data read "
        f"8 bytes that are not round 1's before read of {path} raised EIO; {fault}"
        if kind == "verify_mismatch"
        else fault
    )
    assert (codes, record["error"], _witnessed(record)) == (
        [4, 4],
        {"kind": kind, "message": words, "rank": 1, "capability": None},
        [("close_to_open", promised, checked, violations)],
    )
    assert record["semantics"][0]["faults"] == {"read EIO": 1}


@pytest.mark.parametrize(
    ("fs_type", "options", "promised"),
    [
        ("ext4", {}, True),
        ("fuse.sshfs", {}, False),
        ("nfs4", {"nocto": ""}, False),
    ],
)
@pytest.mark.parametrize("torn", [False, True])
def test_pingpong_keeps_fault_beside_torn_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fs_type: str,
    options: dict[str, str],
    promised: bool,
    torn: bool,
) -> None:
    """A torn flag and a data EIO in the same round both reach the record."""
    real_mark = coord._read_mark
    served = False

    def mark(path: str) -> tuple[bytes | Fault, Fault | None]:
        nonlocal served
        if torn and not served and path.endswith("/flag"):
            served = True
            return b"c" + b"\0" * 7, None
        return real_mark(path)

    monkeypatch.setattr(coord, "_read_mark", mark)
    _plant(
        monkeypatch,
        "read_into_and_close",
        1,
        lambda real, path, view: (Fault("read", "EIO", path), None),
    )
    params = {"rounds": 2, "payload_size": 64, "pairing": "same_node", "timeout_s": 10}
    mount = (fs_type, options)
    codes, record = run_ranks(
        "coord.pingpong", tmp_path, params, 2, monkeypatch, probe=_mounts(mount, mount)
    )
    pair = f"{tmp_path}/prism-{record['run_id']}/pair0"
    fault = (
        "pingpong faults: read EIO 1, first partner r1 pair0/data round 1: "
        f"read of {pair}/data raised EIO"
    )
    if torn:
        example = f"pair 0-1 round 1: flag held 99 at {pair}/flag"
        kind = "io_error"
        message = f"{fault}; 2 of 2 rounds checked"
        if promised:
            kind = "verify_mismatch"
            message = f"close_to_open violated 1 of 6, first {example}; {message}"
        semantics = {
            "property": "close_to_open",
            "promised": promised,
            "checked": 6,
            "violations": 1,
            "example": example,
            "timed_out": 0,
            "faults": {},
            "calls": {},
            "misses": {},
        }
    else:
        kind = "io_error"
        message = f"{fault}; 1 of 2 rounds checked"
        semantics = {
            "property": "close_to_open",
            "promised": promised,
            "checked": 5,
            "violations": 0,
            "example": None,
            "timed_out": 0,
            "faults": {"read EIO": 1},
            "calls": {},
            "misses": {},
        }
    assert (codes, record["error"], record["semantics"]) == (
        [4, 4],
        {"kind": kind, "message": message, "rank": 1, "capability": None},
        [semantics],
    )


@pytest.mark.parametrize(
    ("byte", "kind", "violations"),
    [
        (b"c", "verify_mismatch", 1),
        (b"\x02", "verify_mismatch", 1),
        (b"\x01", "io_error", 0),
        (b"\0", "io_error", 0),
        (b"\xff", "io_error", 0),
    ],
)
def test_pingpong_judges_flag_before_eio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    byte: bytes,
    kind: str,
    violations: int,
) -> None:
    """A cut flag can prove a round above the awaited one or start a stop mark."""
    pread = os.pread

    def read(fd: int, n: int, offset: int) -> bytes:
        if n in (8, 9):
            path = os.readlink(f"/proc/self/fd/{fd}")
            if path.endswith("/pair0/ack"):
                return b"\xff" * 8
            if path.endswith("/pair0/flag"):
                if offset == 0:
                    return byte
                raise OSError(errno.EIO, "planted")
        return pread(fd, n, offset)

    monkeypatch.setattr(os, "pread", read)
    params = {"rounds": 2, "payload_size": 64, "pairing": "same_node", "timeout_s": 0.2}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"]["kind"], record["error"]["rank"]) == (
        [4, 4],
        kind,
        1,
    )
    assert _witnessed(record) == [("close_to_open", True, violations, violations)]
    path = f"{tmp_path}/prism-{record['run_id']}/pair0/flag"
    assert f"pread of {path} raised EIO" in record["error"]["message"]
    if violations:
        assert record["semantics"][0]["example"] == (
            f"pair 0-1 round 1: flag read 1 of 8 bytes of a round above 1 "
            f"before pread of {path} raised EIO"
        )


@pytest.mark.parametrize("name", ["ack", "ready"])
@pytest.mark.parametrize(
    ("byte", "kind", "violations"),
    [
        (b"c", "verify_mismatch", 1),
        (b"\x02", "verify_mismatch", 1),
        (b"\x01", "io_error", 0),
        (b"\0", "io_error", 0),
        (b"\xff", "io_error", 0),
    ],
)
def test_pingpong_judges_initiator_waits_before_eio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    byte: bytes,
    kind: str,
    violations: int,
) -> None:
    """The initiator's ack and ready waits judge the bytes of a cut mark as the
    partner's flag wait does. The partner's wait for round 2 may time out before the
    stop mark lands, so the checked count and the notes vary and are not asserted."""
    pread = os.pread

    def read(fd: int, n: int, offset: int) -> bytes:
        if n in (8, 9):
            path = os.readlink(f"/proc/self/fd/{fd}")
            if path.endswith(f"/pair0/{name}"):
                if offset == 0:
                    return byte
                raise OSError(errno.EIO, "planted")
        return pread(fd, n, offset)

    monkeypatch.setattr(os, "pread", read)
    params = {"rounds": 2, "payload_size": 64, "pairing": "same_node", "timeout_s": 0.2}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/pair0/{name}"
    check = record["semantics"][0]
    assert (
        codes,
        record["error"]["kind"],
        record["error"]["rank"],
        check["property"],
        check["promised"],
        check["violations"],
    ) == ([4, 4], kind, 0, "close_to_open", True, violations)
    assert f"pread of {path} raised EIO" in record["error"]["message"]
    if violations:
        assert check["example"] == (
            f"pair 0-1 round 1: {name} read 1 of 8 bytes of a round above 1 "
            f"before pread of {path} raised EIO"
        )


@pytest.mark.parametrize(("name", "rank", "length"), [("data", 1, 8), ("ack", 0, 1)])
@pytest.mark.parametrize("stamp", [1, 2])
def test_pingpong_judges_final_read_before_eio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    rank: int,
    length: int,
    stamp: int,
) -> None:
    """Only the last round's bytes can start the final data or ack read."""
    held = stamp.to_bytes(length, "little")
    if name == "data":
        _plant(
            monkeypatch,
            "read_into_and_close",
            3,
            lambda real, path, view: (
                faults._cut(Fault("read", "EIO", path), held),
                None,
            ),
        )
    else:
        verify, mark = coord.PingPongScenario.verify, coord._read_mark

        def final_ack(
            self: PingPongScenario, ctx: VerifyContext, params: PingPongParams
        ) -> None:
            if ctx.rank.rank == 0:
                monkeypatch.setattr(
                    coord,
                    "_read_mark",
                    lambda path: (faults._cut(Fault("read", "EIO", path), held), None),
                )
            try:
                verify(self, ctx, params)
            finally:
                if ctx.rank.rank == 0:
                    monkeypatch.setattr(coord, "_read_mark", mark)

        monkeypatch.setattr(coord.PingPongScenario, "verify", final_ack)

    params = {"rounds": 2, "payload_size": 64, "pairing": "same_node", "timeout_s": 10}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    defect = stamp == 1
    assert (codes, record["error"]["kind"], record["error"]["rank"]) == (
        [4, 4],
        "verify_mismatch" if defect else "scenario_error",
        rank,
    )
    assert _witnessed(record) == [
        ("close_to_open", True, 6 if defect else 5, int(defect))
    ]
    path = f"{tmp_path}/prism-{record['run_id']}/pair0/{name}"
    assert f"read of {path} raised EIO" in record["error"]["message"]
    if defect:
        who = "partner r1" if rank == 1 else "initiator r0"
        assert record["semantics"][0]["example"] == (
            f"pair 0-1 final read of {path} by {who} for round 2: "
            f"read {length} bytes that are not round 2's before "
            f"read of {path} raised EIO"
        )


@pytest.mark.parametrize("changed", [False, True])
def test_pingpong_keeps_round_before_a_judge_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: bool
) -> None:
    """A raise while judging round 2 keeps the judgment of round 1."""

    def first(
        real: Callable[[str, memoryview], tuple[int | Fault, Fault | None]],
        path: str,
        view: memoryview,
    ) -> tuple[int | Fault, Fault | None]:
        got, shut = real(path, view)
        if changed:
            view[20] ^= 0xFF
        return got, shut

    seen = PingPongScenario._seen

    def second(
        self: PingPongScenario, params: PingPongParams, k: int, got: int
    ) -> tuple[int, int, int, int, bool]:
        if k == 2:
            raise MemoryError
        return seen(self, params, k, got)

    _plant(monkeypatch, "read_into_and_close", 1, first)
    monkeypatch.setattr(PingPongScenario, "_seen", second)
    params = {"rounds": 4, "payload_size": 64, "pairing": "same_node", "timeout_s": 10}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"]["kind"], _witnessed(record)) == (
        [4, 4],
        "verify_mismatch" if changed else "scenario_error",
        [("close_to_open", True, 5, int(changed))],
    )
    if changed:
        assert record["semantics"][0]["example"].startswith("pair 0-1 round 1: flag 1,")


def test_pingpong_torn_wait_survives_a_failed_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The initiator's wait reads 4 of the ack's 8 bytes, a `close_to_open`
    violation it witnesses in the phase, and the phase then fails, so no verify
    runs: the run still fails with `verify_mismatch` and keeps the check."""
    real_read = coord._read_mark
    served: list[str] = []

    def read_mark(path: str) -> tuple[bytes | Fault, Fault | None]:
        got, shut = real_read(path)
        if path.endswith("/ack") and not served and isinstance(got, bytes):
            served.append(path)
            return got[:4], shut
        return got, shut

    monkeypatch.setattr(coord, "_read_mark", read_mark)
    fail_after_phase(monkeypatch, coord.PingPongScenario, "pingpong")
    params = {"rounds": 4, "payload_size": 64, "pairing": "same_node", "timeout_s": 5}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    ack = f"{tmp_path}/prism-{record['run_id']}/pair0/ack"
    assert (codes, record["error"], _witnessed(record)) == (
        [4, 4],
        _verify_mismatch(
            "close_to_open violated 1 of 8, first pair 0-1 round 1: ack read 4 of 8 "
            f"bytes at {ack}{AFTER_PHASE}"
        ),
        [("close_to_open", True, 8, 1)],
    )


def test_pingpong_wrong_data_survives_a_failed_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The partner's read of round 2's data holds another stamp, which it judges
    after the window, and the phase then fails, so no verify runs: the run still
    fails with `verify_mismatch` naming the round and the partner, rank 1, which
    witnessed it."""
    real = faults.read_into_and_close

    def stale(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = real(path, view)
        if str(path).endswith("/data") and int.from_bytes(view[:8], "little") == 2:
            view[:8] = (1).to_bytes(8, "little")
        return got, shut

    monkeypatch.setattr(coord, "read_into_and_close", stale)
    fail_after_phase(monkeypatch, coord.PingPongScenario, "pingpong")
    params = {"rounds": 4, "payload_size": 64, "pairing": "same_node", "timeout_s": 5}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"], _witnessed(record)) == (
        [4, 4],
        _verify_mismatch(
            "close_to_open violated 1 of 8, first pair 0-1 round 2: flag 2, data "
            f"stamped 1 and 2{AFTER_PHASE}",
            rank=1,
        ),
        [("close_to_open", True, 8, 1)],
    )


def test_pingpong_bad_read_survives_a_failed_ack_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The partner's read of round 2's data holds another stamp, and its write of
    the round into `ack` then fails with EIO, which fails the phase. The read is
    still judged after the window, so the run fails with the partner's
    `close_to_open` violation and the write's error after it."""
    real_read, real_store = faults.read_into_and_close, coord._store_round

    def stale(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = real_read(path, view)
        if str(path).endswith("/data") and int.from_bytes(view[:8], "little") == 2:
            view[:8] = (1).to_bytes(8, "little")
        return got, shut

    def store(path: str, k: int) -> None:
        if path.endswith("/ack") and k == 2:
            raise IoError(f"pwrite of {path} raised EIO")
        real_store(path, k)

    monkeypatch.setattr(coord, "read_into_and_close", stale)
    monkeypatch.setattr(coord, "_store_round", store)
    params = {"rounds": 4, "payload_size": 64, "pairing": "same_node", "timeout_s": 5}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    ack = f"{tmp_path}/prism-{record['run_id']}/pair0/ack"
    assert (codes, record["error"], _witnessed(record)) == (
        [4, 4],
        _verify_mismatch(
            "close_to_open violated 1 of 3, first pair 0-1 round 2: flag 2, data "
            f"stamped 1 and 2; rank 1 also failed, io_error: pwrite of {ack} "
            "raised EIO",
            rank=1,
        ),
        [("close_to_open", True, 3, 1)],
    )


def test_pingpong_torn_ack_survives_a_failed_flag_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The initiator's wait in round 1 reads 4 of the ack's 8 bytes, and its write
    of round 3 into `flag` then fails with EIO, which fails the phase. The
    rounds before it are still judged, so the run fails with the initiator's
    `close_to_open` violation and the write's error after it: each rank's 2
    rounds, and no final read, since no verify runs."""
    real_read, real_store = coord._read_mark, coord._store_round
    served: list[str] = []

    def read_mark(path: str) -> tuple[bytes | Fault, Fault | None]:
        got, shut = real_read(path)
        if path.endswith("/ack") and not served and isinstance(got, bytes):
            served.append(path)
            return got[:4], shut
        return got, shut

    def store(path: str, k: int) -> None:
        if path.endswith("/flag") and k == 3:
            raise IoError(f"pwrite of {path} raised EIO")
        real_store(path, k)

    monkeypatch.setattr(coord, "_read_mark", read_mark)
    monkeypatch.setattr(coord, "_store_round", store)
    params = {"rounds": 4, "payload_size": 64, "pairing": "same_node", "timeout_s": 5}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    pair = f"{tmp_path}/prism-{record['run_id']}/pair0"
    assert (codes, record["error"], _witnessed(record)) == (
        [4, 4],
        _verify_mismatch(
            "close_to_open violated 1 of 4, first pair 0-1 round 1: ack read 4 of 8 "
            f"bytes at {pair}/ack; rank 0 also failed, io_error: pwrite of "
            f"{pair}/flag raised EIO"
        ),
        [("close_to_open", True, 4, 1)],
    )


def _torn_flag_then_short_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve the partner's first read of `flag` as 8 bytes that hold 99, a round
    the initiator never wrote, and cut its first read of `data` to 10 bytes."""
    real_mark, real_read = coord._read_mark, faults.read_into_and_close
    marked: list[str] = []
    read: list[str] = []

    def read_mark(path: str) -> tuple[bytes | Fault, Fault | None]:
        got, shut = real_mark(path)
        if path.endswith("/flag") and not marked and isinstance(got, bytes):
            marked.append(path)
            return (99).to_bytes(8, "little"), shut
        return got, shut

    def read_into(path: Any, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = real_read(path, view)
        if str(path).endswith("/data") and not read and isinstance(got, int):
            read.append(str(path))
            return 10, shut
        return got, shut

    monkeypatch.setattr(coord, "_read_mark", read_mark)
    monkeypatch.setattr(coord, "read_into_and_close", read_into)


@pytest.mark.parametrize("phase_fails", [False, True])
def test_pingpong_counts_each_rank_round_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase_fails: bool
) -> None:
    """In the one round of a pair, the partner's wait reads a torn flag and its
    read of the data then returns 10 of 64 bytes. Its judgment of the round counts
    one violation, in the data read's words, beside the initiator's judgment of
    the round and, when verify runs, the two final reads: 1 of 4. When the phase
    then fails, the record counts the same round once: 1 of 2."""
    _torn_flag_then_short_data(monkeypatch)
    if phase_fails:
        fail_after_phase(monkeypatch, coord.PingPongScenario, "pingpong")
    params = {"rounds": 1, "payload_size": 64, "pairing": "same_node", "timeout_s": 10}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    words = "first pair 0-1 round 1: flag 1, read 10 of 64 bytes"
    message = (
        f"close_to_open violated 1 of 2, {words}{AFTER_PHASE}"
        if phase_fails
        else f"close_to_open violated 1 of 4, {words}"
    )
    assert (codes, record["error"], _witnessed(record)) == (
        [4, 4],
        _verify_mismatch(message, rank=1),
        [("close_to_open", True, 2 if phase_fails else 4, 1)],
    )


def test_pingpong_unfinished_pair_judges_no_final_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The partner's wait for flag 3 times out, so the pair's exchange ends
    unfinished, and the initiator's ack is zeroed after the phase. Neither rank
    can know what an unfinished pair left in its files, so neither judges a final
    read, and the run ends with the timeout alone, inconclusive: the partner's
    3 rounds and the initiator's 2 acknowledged ones."""
    real_wait, real_verify = coord._await_round, coord.PingPongScenario.verify

    def late_wait(path: str, k: int, *args: Any) -> int | Fault | None:
        held = real_wait(path, k, *args)
        return None if path.endswith("flag") and k == 3 else held

    def verify(self: coord.PingPongScenario, ctx: RunContext, params: Any) -> None:
        assert self._pair is not None
        if self._pair.initiator:
            _zero(self._pair.dir / "ack")
        real_verify(self, ctx, params)

    monkeypatch.setattr(coord, "_await_round", late_wait)
    monkeypatch.setattr(coord.PingPongScenario, "verify", verify)
    params = {"rounds": 4, "payload_size": 64, "pairing": "same_node"}
    codes, record = run_ranks("coord.pingpong", tmp_path, params, 2, monkeypatch)
    message = "close_to_open inconclusive, 1 of 5 timed out, first pair 0-1 round 3"
    assert (codes, record["error"], _witnessed(record)) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": message + ": timed out",
            "rank": 1,
            "capability": None,
        },
        [("close_to_open", True, 5, 0)],
    )


def _plan_verdict(
    root: Path,
    records: list[dict[str, Any]],
    scenario: str,
    ranks: int,
    params: dict[str, Any],
) -> str:
    """Return the verdict of a plan of one job of `scenario` with `params` on
    `ranks` ranks, with no criteria, on `records`, each the record of one attempt
    of that job, as `plan.evaluate` gives it."""
    job = {"name": "job", "scenario": scenario, "target": "target"}
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "attempts",
            "intent": "judge every attempt of one job",
            "targets": {"target": str(root)},
            "jobs": [{**job, "ranks": ranks, "params": params}],
        }
    )
    [planned] = expand(plan)
    runs = [
        RunRecord.model_validate({**r, "job_id": planned.spec.job_id}) for r in records
    ]
    return evaluate(plan, runs).verdict


@pytest.mark.parametrize(
    ("holder", "victim"),
    [
        pytest.param(0, 2, id="initiator-r0"),
        pytest.param(3, 1, id="partner-r3"),
    ],
)
def test_pingpong_final_read_survives_a_rank_lost_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, holder: int, victim: int
) -> None:
    """Over 4 ranks in pairs 0-1 and 2-3, rank `holder` finds its pair's file
    zeroed after the phase in its final read, and rank `victim` leaves the run as
    it starts verify, after every rank shared its pair's state, so the others meet
    the loss at the agreement after verify. The final read was judged before it,
    so the violation leads the record with the loss after it, and a healthy
    retry leaves the plan failed. Rank 3's finding, which no agreement carried to
    rank 0, reaches it through `Comm.finish` at the end of the run."""
    params = {"rounds": 4, "payload_size": 64, "pairing": "same_node"}
    for root in ("healthy", "lost"):
        (tmp_path / root).mkdir()
    _, healthy = run_ranks(
        "coord.pingpong", tmp_path / "healthy", params, 4, monkeypatch
    )
    real = coord.PingPongScenario.verify

    def verify(self: coord.PingPongScenario, ctx: RunContext, p: Any) -> None:
        assert self._pair is not None
        me = ctx.rank.rank
        if me == victim:
            drop_rank(ctx.comm)
        if me == holder:
            _zero(self._pair.dir / ("ack" if self._pair.initiator else "data"))
        real(self, ctx, p)

    monkeypatch.setattr(coord.PingPongScenario, "verify", verify)
    codes, record = run_ranks(
        "coord.pingpong", tmp_path / "lost", params, 4, monkeypatch
    )
    w = f"{tmp_path}/lost/prism-{record['run_id']}"
    # Rank 0 holds the 16 rounds that the 4 ranks judged, from the phase's
    # agreement, and the final reads of the 3 survivors, its own and the other
    # two's through `Comm.finish`, but never the lost rank's, which leaves
    # before it.
    pair, initiator, name, words = (
        ("0-1", "initiator r0", "pair0/ack", "held 0")
        if holder == 0
        else ("2-3", "partner r3", "pair1/data", "data stamped 0 and 0")
    )
    message = (
        f"close_to_open violated 1 of 19, first pair {pair} final read of "
        f"{w}/{name} by {initiator} for round 4: {words}; rank {victim} also "
        f"failed, rank_lost: lost rank {victim}"
    )
    verdict = _plan_verdict(tmp_path, [record, healthy], "coord.pingpong", 4, params)
    assert (codes, record["error"], verdict) == (
        [4, 4, 4],
        _verify_mismatch(message, rank=holder),
        "fail",
    )


def test_claim_judgment_survives_a_rank_lost_after_the_wins_cross(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both ranks report winning task 0, and rank 1 leaves the run as it starts
    verify, after its wins crossed with the other ranks', so rank 0's listing and
    judgment show the double win, which leads the record with the loss after it,
    and a healthy retry leaves the plan failed."""
    params = {"tasks_per_rank": 2}
    for root in ("healthy", "lost"):
        (tmp_path / root).mkdir()
    _, healthy = run_ranks("coord.claim", tmp_path / "healthy", params, 2, monkeypatch)
    real_phase, real_verify = coord.ClaimScenario.run_phase, coord.ClaimScenario.verify

    def run_phase(self: coord.ClaimScenario, *args: Any) -> None:
        real_phase(self, *args)
        if "t0000000" not in self._wins:
            self._wins.append("t0000000")

    def verify(self: coord.ClaimScenario, ctx: RunContext, p: Any) -> None:
        if ctx.rank.rank == 1:
            drop_rank(ctx.comm)
        real_verify(self, ctx, p)

    monkeypatch.setattr(coord.ClaimScenario, "run_phase", run_phase)
    monkeypatch.setattr(coord.ClaimScenario, "verify", verify)
    codes, record = run_ranks("coord.claim", tmp_path / "lost", params, 2, monkeypatch)
    w = f"{tmp_path}/lost/prism-{record['run_id']}"
    message = record["error"]["message"]
    verdict = _plan_verdict(tmp_path, [record, healthy], "coord.claim", 2, params)
    assert (codes, record["error"]["kind"], record["error"]["rank"], verdict) == (
        [4],
        "verify_mismatch",
        0,
        "fail",
    )
    assert message.startswith(
        f"rename_exclusive violated 1 of 4, first task {w}/todo/s0/t0000000 "
        "claimed by rank "
    ), message
    assert message.endswith(
        f", won by [0, 1], whose claims are {w}/claimed/s0/t0000000.r0, "
        f"{w}/claimed/s0/t0000000.r1; rank 1 also failed, rank_lost: lost rank 1"
    ), message


def test_replace_torn_read_survives_a_failed_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader's read in the phase whose bytes hold no version is an
    `atomic_replace` violation it judges, so the run still fails with
    `verify_mismatch`, naming the reader, rank 1, when the phase then fails and no
    verify runs, and both checks count every read the reader judged."""
    real = faults.read_into_and_close
    served: list[str] = []

    def torn(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = real(path, view)
        served.append(path)
        if len(served) == 1 and isinstance(got, int):
            view[got // 2] ^= 0xFF
        return got, shut

    monkeypatch.setattr(coord, "read_into_and_close", torn)
    fail_after_phase(monkeypatch, coord.ReplaceScenario, "replace")
    params = {"replaces": 3, "file_size": 4096}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    # Only the reader reads in the phase, and no verify reread runs.
    reads = len(served)
    assert (codes, record["error"], _witnessed(record)) == (
        [4, 4],
        _verify_mismatch(
            f"atomic_replace violated 1 of {reads}, first reader 1 {w}/f0: digest "
            f"mismatch on read 1{AFTER_PHASE}",
            rank=1,
        ),
        [("atomic_replace", True, reads, 1), ("no_estale", True, reads, 0)],
    )


def _plant_versions(
    monkeypatch: pytest.MonkeyPatch, unit: str, versions: Sequence[int]
) -> list[str]:
    """Make the first reads of f0, or of tree 0, get whole `versions` of it in
    turn, stamped as writer 0 writes them, whatever the writer wrote, and every
    later read go through. Return the paths of f0 or of tree 0's pointer that
    each read of it read, planted or not."""
    real = faults.read_into_and_close
    pointers: list[str] = []

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        planted = len(pointers) < len(versions)
        if path.endswith(("/f0", "/t0.CURRENT")):
            pointers.append(path)
            if planted and unit == "file":
                data = coord._stamped(64, 0, 0, 0, versions[len(pointers) - 1], 0)
            elif planted:
                data = f"t0.v{versions[len(pointers) - 1]:06d}".encode()
            else:
                return real(path, view)
            view[: len(data)] = data
            return len(data), None
        if unit == "tree" and len(pointers) <= len(versions):
            j = int(path.rpartition("/f")[2])
            data = coord._stamped(64, 0, 0, 0, versions[len(pointers) - 1], j)
            view[: len(data)] = data
            return len(data), None
        return real(path, view)

    monkeypatch.setattr(coord, "read_into_and_close", read)
    return pointers


@pytest.mark.parametrize("unit", ["file", "tree"])
def test_replace_older_read_survives_a_failed_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unit: str
) -> None:
    """The reader's reads of f0, or of tree 0, get versions 2, 1, and 3 whole,
    and the last, `replaces`, ends its reads. The reader judges the second read,
    after the window, as older than the highest it read before, an
    `atomic_replace` violation, so the run still fails with `verify_mismatch`
    naming the reader when the phase then fails and no verify runs."""
    reads = _plant_versions(monkeypatch, unit, [2, 1, 3])
    fail_after_phase(monkeypatch, coord.ReplaceScenario, "replace")
    params: dict[str, object] = {"replaces": 3, "file_size": 64}
    if unit == "tree":
        params |= {"unit": "tree", "tree_files": 2}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    name = "f0" if unit == "file" else "t0.CURRENT"
    assert (codes, len(reads), record["error"], _witnessed(record)) == (
        [4, 4],
        3,
        _verify_mismatch(
            f"atomic_replace violated 1 of 3, first reader 1 {w}/{name}: version 1 "
            f"after 2{AFTER_PHASE}",
            rank=1,
        ),
        [("atomic_replace", True, 3, 1), ("no_estale", True, 3, 0)],
    )


@pytest.mark.parametrize(
    ("versions", "close_at", "judged"),
    [
        pytest.param({1: 1, 3: 1, 4: 2, 5: 3}, 4, 4, id="close-of-a-later-op"),
        pytest.param({1: 1, 3: 2, 4: 3}, 2, 3, id="close-of-the-same-op"),
    ],
)
def test_replace_fault_words_name_the_first_fault_met(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    versions: dict[int, int],
    close_at: int,
    judged: int,
) -> None:
    """The reader's reads of f0 get the version that `versions` gives each read,
    an EIO on read 2, and a close that fails with EIO after read `close_at`, and
    the last read gets version 3, which ends its reads, so the run reads f0
    exactly that many times in the phase. Neither fault is a violation, so the
    run fails with the phase's faults, whose words name the read's EIO, met
    first, also when the close of its own op failed after it, and the reads
    judged of those the phase made, each read counted once."""
    real = faults.read_into_and_close
    served: list[str] = []
    last = max(versions)

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if not path.endswith("/f0"):
            return real(path, view)
        served.append(path)
        n = len(served)
        if n > last:
            return real(path, view)
        shut = Fault("close", "EIO", path) if n == close_at else None
        if n == 2:
            return Fault("read", "EIO", path), shut
        data = coord._stamped(64, 0, 0, 0, versions[n], 0)
        view[: len(data)] = data
        return len(data), shut

    monkeypatch.setattr(coord, "read_into_and_close", read)
    params = {"replaces": 3, "file_size": 64}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    f0 = f"{tmp_path}/prism-{record['run_id']}/f0"
    message = (
        "replace faults: close EIO 1, read EIO 1, first reader r1 f0 op 2: read of "
        f"{f0} raised EIO; {judged} of {judged + 1} reads checked"
    )
    # The last read of f0 is verify's reread.
    assert (len(served), codes, record["error"], _witnessed(record)) == (
        last + 1,
        [4, 4],
        {"kind": "io_error", "message": message, "rank": 1, "capability": None},
        [
            ("atomic_replace", True, judged + 1, 0),
            ("no_estale", True, judged + 1, 0),
            ("close_to_open", True, 1, 0),
        ],
    )


def test_replace_reads_before_a_raise_in_the_phase_stay_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader's first read of f0 holds version 1 with a byte flipped, its
    second holds version 1 whole, and its third raises a bug, which ends the
    phase, since no read showed version 3. The two reads before the raise are
    still judged after the window, so the run fails with `verify_mismatch`
    naming the torn read, then the bug, with both checks counting the two
    reads."""
    real = faults.read_into_and_close
    served: list[str] = []

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if not path.endswith("/f0"):
            return real(path, view)
        served.append(path)
        if len(served) == 3:
            later_error("bug", path)
        data = bytearray(coord._stamped(64, 0, 0, 0, 1, 0))
        if len(served) == 1:
            data[40] ^= 0xFF
        view[: len(data)] = data
        return len(data), None

    monkeypatch.setattr(coord, "read_into_and_close", read)
    params = {"replaces": 3, "file_size": 64}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    assert (len(served), codes, record["error"], _witnessed(record)) == (
        3,
        [4, 4],
        _verify_mismatch(
            f"atomic_replace violated 1 of 2, first reader 1 {w}/f0: digest "
            f"mismatch on read 1; rank 1 also failed, scenario_error: bug while "
            f"reading {w}/f0",
            rank=1,
        ),
        [("atomic_replace", True, 2, 1), ("no_estale", True, 2, 0)],
    )


def test_lock_ops_before_a_raise_in_the_phase_stay_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's first op meets an ESTALE of its counter `pread`, its second
    lands, and the bookkeeping after its third raises, outside the lock, which
    ends the phase. The phase's check still counts the landed op after the
    window, so the faults that follow the raise name 1 of 2 ops checked."""
    real_pread, real_add = os.pread, coord.WaitTally.add
    armed = threading.local()
    calls = {"pread": 0, "add": 0}

    def pread(fd: int, n: int, offset: int) -> bytes:
        if getattr(armed, "on", False) and offset == 0:
            calls["pread"] += 1
            if calls["pread"] == 1:
                raise OSError(errno.ESTALE, "Stale file handle")
        return real_pread(fd, n, offset)

    def add(self: Any, *args: Any) -> None:
        if getattr(armed, "on", False):
            calls["add"] += 1
            if calls["add"] == 2:
                raise RuntimeError("planted")
        real_add(self, *args)

    real_phase = coord.LockScenario.run_phase

    def phase(self: Any, spec: Any, ctx: Any, params: Any, rec: Any) -> None:
        armed.on = ctx.rank.rank == 1
        try:
            real_phase(self, spec, ctx, params, rec)
        finally:
            armed.on = False

    monkeypatch.setattr(os, "pread", pread)
    monkeypatch.setattr(coord.WaitTally, "add", add)
    monkeypatch.setattr(coord.LockScenario, "run_phase", phase)
    params = {"lock_kind": "flock", "ops_per_rank": 5, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 2, monkeypatch)
    counter = f"{tmp_path}/prism-{record['run_id']}/counter-0"
    message = (
        "planted; rank 1 also failed, io_error: lock faults: pread ESTALE 1, first "
        f"rank 1 counter-0 op 0: pread of {counter} raised ESTALE; 1 of 2 ops checked"
    )
    assert (codes, record["error"]) == (
        [4, 4],
        {"kind": "scenario_error", "message": message, "rank": 1, "capability": None},
    )


@pytest.mark.parametrize(
    ("cut_at", "kind", "message"),
    [
        (None, None, None),
        (
            (17, 0),
            "scenario_error",
            (
                "verify faults: pread EIO 1, first verify "
                "counter-0: pread of {path} raised EIO; 0 of 1 counters checked"
            ),
        ),
        (
            (8, 8),
            "io_error",
            (
                "lock faults: pread EIO 1, first rank 1 counter-0 "
                "op 0: pread of {path} raised EIO; 0 of 1 ops checked"
            ),
        ),
        (
            (8, 0),
            "io_error",
            (
                "lock faults: pread EIO 1, first rank 1 counter-0 "
                "op 0: pread of {path} raised EIO; 0 of 1 ops checked"
            ),
        ),
    ],
)
def test_lock_cut_reads_count_as_faults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cut_at: tuple[int, int] | None,
    kind: str | None,
    message: str | None,
) -> None:
    """A cut counter or owner-slot read counts a fault without a violation."""
    pread_at = faults.pread_at

    def read(
        fd: int, size: int, offset: int, path: str, **kwargs: Any
    ) -> bytes | Fault:
        if cut_at == (size, offset) and thread_rank() == (0 if size == 17 else 1):
            return faults._cut(Fault("pread", "EIO", path), b"\xff" * 3)
        return pread_at(fd, size, offset, path, **kwargs)

    monkeypatch.setattr(coord, "pread_at", read)
    params = {"lock_kind": "flock", "ops_per_rank": 1, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 2, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/counter-0"
    error = (
        None
        if message is None
        else {
            "kind": kind,
            "message": message.format(path=path),
            "rank": 0 if kind == "scenario_error" else 1,
            "capability": None,
        }
    )
    assert (codes, record["error"]) == ([0, 0] if kind is None else [4, 4], error)
    assert [(s["property"], s["violations"]) for s in record["semantics"]] == [
        ("flock_exclusion", 0)
    ]


@pytest.mark.parametrize("planted", [False, True], ids=["healthy", "raise"])
@pytest.mark.parametrize(
    "procs",
    [
        pytest.param(1, id="in-process"),
        pytest.param(2, id="forked", marks=pytest.mark.integration),
    ],
)
def test_lock_raw_doc_outlives_a_raise_in_the_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, procs: int, planted: bool
) -> None:
    """The first contender of rank 1, the rank itself or its first forked
    process, meets an ESTALE of its counter `pread` in its op 0, and with
    `planted` the bookkeeping after its op 2 raises, which ends its phase. Each
    rank still writes one raw doc of `lock`, and the contender's doc counts the
    ESTALE beside the ops before the raise: 2 attempts, 1 increment, and 1
    acquisition, or 5, 4, and 4 without the raise. The forked cases fork
    contenders, so their ranks run as processes, and they are integration
    tests."""
    real_pread, real_add = os.pread, coord.WaitTally.add
    real_ops = coord.LockScenario._run_ops
    armed = threading.local()
    calls = {"pread": 0, "add": 0}

    def pread(fd: int, n: int, offset: int) -> bytes:
        if getattr(armed, "on", False) and offset == 0:
            calls["pread"] += 1
            if calls["pread"] == 1:
                raise OSError(errno.ESTALE, "Stale file handle")
        return real_pread(fd, n, offset)

    def add(self: Any, *args: Any) -> None:
        if getattr(armed, "on", False) and planted:
            calls["add"] += 1
            if calls["add"] == 2:
                raise RuntimeError("planted")
        real_add(self, *args)

    def run_ops(self: coord.LockScenario, *args: Any) -> None:
        armed.on = self._contender == procs
        try:
            real_ops(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(os, "pread", pread)
    monkeypatch.setattr(coord.WaitTally, "add", add)
    monkeypatch.setattr(coord.LockScenario, "_run_ops", run_ops)
    params = {"lock_kind": "flock", "procs_per_rank": procs}
    params |= {"ops_per_rank": 5 * procs, "duration_s": None}
    codes, record = run_ranks(
        "coord.lock",
        tmp_path,
        params,
        2,
        monkeypatch,
        ranks=run_process_ranks if procs > 1 else run_thread_ranks,
    )
    raws = sorted((tmp_path / "out").glob("*-coord/r*-lock.json"))
    assert (codes, [p.name for p in raws]) == ([4, 4], ["r0-lock.json", "r1-lock.json"])
    doc = json.loads(raws[1].read_text())
    mine = doc if procs == 1 else doc["contenders"][0]
    where = "rank 1" if procs == 1 else "rank 1 proc 0"
    counter = f"{tmp_path}/prism-{record['run_id']}/counter-0"
    assert (mine["attempts"], mine["increments"], mine["acquisitions"]) == (
        (2, 1, 1) if planted else (5, 4, 4)
    )
    assert (mine["estale"], mine["faults"], mine["fault_first"]) == (
        1,
        {"pread ESTALE": 1},
        {"pread ESTALE": f"{where} counter-0 op 0: pread of {counter} raised ESTALE"},
    )


@pytest.mark.parametrize(
    ("failure", "op_raises", "kept"),
    [
        (None, False, {"r0-lock.json": [(2, 2), (2, 2)]}),
        ("release", False, {}),
        ("end", True, {}),
        ("report", True, {}),
        ("end", False, {}),
        ("report", False, {}),
    ],
    ids=[
        "healthy",
        "release",
        "end",
        "report",
        "end-after-the-ops",
        "report-after-the-ops",
    ],
)
def test_lock_raw_doc_requires_every_contender_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str | None,
    op_raises: bool,
    kept: dict[str, list[tuple[int, int]]],
) -> None:
    """No partial lock doc when release, END send, or the second END report read
    fails, whether the contenders' ops return or raise. A healthy end keeps
    both contenders' reports."""
    real_sendall, real_recv_into = socket.socket.sendall, socket.socket.recv_into
    real_add = coord.WaitTally.add
    ended: list[socket.socket] = []
    fired: list[str] = []

    def sendall(sock: socket.socket, data: bytes, *args: Any) -> None:
        # The rank sends its contenders only the release and the end.
        sent = "end" if data == workers.END else "release"
        if sock.family == socket.AF_UNIX and sent == failure:
            fired.append(sent)
            raise OSError(errno.ENOBUFS, "No buffer space available")
        if sock.family == socket.AF_UNIX and sent == "end":
            ended.append(sock)
        real_sendall(sock, data, *args)

    def recv_into(sock: socket.socket, *args: Any) -> int:
        if failure == "report" and len(ended) == 2 and sock is ended[1] and not fired:
            fired.append(failure)
            raise OSError(errno.EIO, "Input/output error")
        return real_recv_into(sock, *args)

    def add(self: Any, *args: Any) -> None:
        if op_raises:
            raise RuntimeError("planted")
        real_add(self, *args)

    monkeypatch.setattr(socket.socket, "sendall", sendall)
    monkeypatch.setattr(socket.socket, "recv_into", recv_into)
    monkeypatch.setattr(coord.WaitTally, "add", add)
    params = {"lock_kind": "flock", "procs_per_rank": 2, "ops_per_rank": 4}
    codes, _ = run_ranks(
        "coord.lock", tmp_path, params | {"duration_s": None}, 1, monkeypatch
    )
    docs = {
        p.name: [
            (c["attempts"], c["increments"])
            for c in json.loads(p.read_text())["contenders"]
        ]
        for p in (tmp_path / "out").glob("*-coord/r*-lock.json")
    }
    assert (fired, codes, docs) == (
        ([], [0], kept) if failure is None else ([failure], [4], kept)
    )


def _raise_in_first_hold(
    monkeypatch: pytest.MonkeyPatch, marker: Path
) -> list[tuple[int, int, int]]:
    """Make op 0 of contender 0 raise RuntimeError("planted") in its hold, while
    it holds the lock, after it touches `marker`, and keep every other op from
    its lock call until `marker` exists. Return the list that gets the thread
    ident, pid, and fd of the raising op before it raises."""
    real_increment = coord._increment
    real_locked_increment = coord.LockScenario._locked_increment
    first = coord.owner_mark(0, 0)
    raising_fds: list[tuple[int, int, int]] = []

    def raise_in_hold() -> None:
        marker.touch()
        raise RuntimeError("planted")

    def increment(
        fd: int, path: str, fsync: bool, owner: int, hold: Callable[[], None] | None
    ) -> coord._Step:
        if owner == first:
            raising_fds.append((threading.get_ident(), os.getpid(), fd))
            hold = raise_in_hold
        return real_increment(fd, path, fsync, owner, hold)

    def locked_increment(
        self: coord.LockScenario,
        i: int,
        fsync: bool,
        owner: int,
        hold: Callable[[], None] | None,
        now: Callable[[], int],
    ) -> tuple[int, coord._Step]:
        if owner != first:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and not marker.exists():
                time.sleep(0.001)
        return real_locked_increment(self, i, fsync, owner, hold, now)

    monkeypatch.setattr(coord, "_increment", increment)
    monkeypatch.setattr(coord.LockScenario, "_locked_increment", locked_increment)
    return raising_fds


@pytest.mark.parametrize("planted", [False, True], ids=["healthy", "raise"])
@pytest.mark.parametrize(
    ("ranks", "lock_kind", "procs", "ops", "checked", "message"),
    [
        pytest.param(run_thread_ranks, "flock", 1, 1, 2, "planted", id="flock-threads"),
        pytest.param(
            run_process_ranks,
            "fcntl",
            1,
            1,
            2,
            "planted",
            id="fcntl-processes",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            run_process_ranks,
            "fcntl",
            2,
            2,
            4,
            "contender 0 of rank 0: planted",
            id="fcntl-forked-contenders",
            marks=pytest.mark.integration,
        ),
    ],
)
def test_lock_raise_under_the_lock_releases_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ranks: Callable[[int, Callable[[int, str], int]], dict[int, int]],
    lock_kind: str,
    procs: int,
    ops: int,
    checked: int,
    message: str,
    planted: bool,
) -> None:
    """Op 0 of contender 0, the first contender of rank 0, raises in its hold,
    after its counter write and while it holds the lock. Every other contender
    asks for the lock only once that op holds it, so each takes the lock only
    after the raise drops the fd. Both ranks then end with rank 0's
    error, and the record holds no check. Healthy cases check every increment.
    The fcntl cases run rank processes, so they are integration tests."""
    if planted:
        _raise_in_first_hold(monkeypatch, tmp_path / "holding")
    params = {
        "lock_kind": lock_kind,
        "procs_per_rank": procs,
        "ops_per_rank": ops,
        "duration_s": None,
    }
    codes, record = run_ranks(
        "coord.lock", tmp_path, params, 2, monkeypatch, ranks=ranks
    )
    if planted:
        assert (codes, record["error"], record["semantics"]) == (
            [4, 4],
            {
                "kind": "scenario_error",
                "message": message,
                "rank": 0,
                "capability": None,
            },
            [],
        )
    else:
        assert (
            codes,
            record["error"],
            [(s["checked"], s["violations"]) for s in record["semantics"]],
        ) == ([0, 0], None, [(checked, 0)])


@pytest.mark.parametrize("close_eio", [False, True], ids=["raise", "raise-close-eio"])
def test_lock_raise_under_the_lock_keeps_a_failed_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close_eio: bool
) -> None:
    """The raise of test_lock_raise_under_the_lock_releases_it, and with
    `close_eio` an EIO from the close that drops the raising op's fd. Both ranks
    end with rank 0's error, and the record holds no check. The failed close
    makes it an `io_error` that names the close after the raise, as
    `close_failed` joins them."""
    raising_fds = _raise_in_first_hold(monkeypatch, tmp_path / "holding")
    real_close = os.close

    def close(fd: int) -> None:
        key = (threading.get_ident(), os.getpid(), fd)
        real_close(fd)
        if key in raising_fds:
            raising_fds.remove(key)
            raise OSError(errno.EIO, "Input/output error")

    if close_eio:
        monkeypatch.setattr(os, "close", close)
    params = {"lock_kind": "flock", "ops_per_rank": 1, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 2, monkeypatch)
    counter = f"{tmp_path}/prism-{record['run_id']}/counter-0"
    message = f"planted; close of {counter} raised EIO" if close_eio else "planted"
    assert (codes, record["error"], record["semantics"]) == (
        [4, 4],
        {
            "kind": "io_error" if close_eio else "scenario_error",
            "message": message,
            "rank": 0,
            "capability": None,
        },
        [],
    )


@pytest.mark.parametrize(
    (
        "ranks",
        "lock_kind",
        "procs",
        "ops",
        "value",
        "expected_codes",
        "message",
        "expected_semantics",
    ),
    [
        pytest.param(
            run_thread_ranks,
            "flock",
            1,
            1,
            0,
            [0, 0],
            None,
            [(2, 0)],
            id="flock-threads-zero",
        ),
        pytest.param(
            run_thread_ranks,
            "flock",
            1,
            1,
            2**64 - 1,
            [4, 4],
            "flock_exclusion violated 1 of 2, first {counter} holds 1, expected 2",
            [(2, 1)],
            id="flock-threads-all-ones",
        ),
        pytest.param(
            run_thread_ranks,
            "flock",
            1,
            1,
            2**64 - 2,
            [4, 4],
            "flock_exclusion violated 2 of 2, first {counter} holds 0, expected 2",
            [(2, 2)],
            id="flock-threads-one-below",
        ),
        pytest.param(
            run_process_ranks,
            "fcntl",
            1,
            1,
            0,
            [0, 0],
            None,
            [(2, 0)],
            id="fcntl-processes-zero",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            run_process_ranks,
            "fcntl",
            1,
            1,
            2**64 - 1,
            [4, 4],
            "fcntl_exclusion violated 1 of 2, first {counter} holds 1, expected 2",
            [(2, 1)],
            id="fcntl-processes-all-ones",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            run_process_ranks,
            "fcntl",
            2,
            2,
            0,
            [0, 0],
            None,
            [(4, 0)],
            id="fcntl-forked-contenders-zero",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            run_process_ranks,
            "fcntl",
            2,
            2,
            2**64 - 1,
            [4, 4],
            "fcntl_exclusion violated 1 of 4, first {counter} holds 3, expected 4",
            [(4, 1)],
            id="fcntl-forked-contenders-all-ones",
            marks=pytest.mark.integration,
        ),
    ],
)
def test_lock_all_ones_counter_is_wrong_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ranks: Callable[[int, Callable[[int, str], int]], dict[int, int]],
    lock_kind: str,
    procs: int,
    ops: int,
    value: int,
    expected_codes: list[int],
    message: str | None,
    expected_semantics: list[tuple[int, int]],
) -> None:
    """After setup, rank 0 writes the case's counter value and a clear owner slot
    to counter-0. Verify accepts the increments from 0, and judges a counter
    that wraps from 2^64 - 1 to 0 as lost updates, wrong data that fails the
    run. The fcntl cases run rank processes, so they are integration tests."""
    real_setup = coord.LockScenario.setup

    def setup(
        self: coord.LockScenario, ctx: RunContext, params: coord.LockParams
    ) -> None:
        real_setup(self, ctx, params)
        if ctx.rank.rank == 0:
            fd = os.open(ctx.workdir / "counter-0", os.O_WRONLY)
            try:
                os.pwrite(fd, value.to_bytes(8, "little") + bytes(8), 0)
            finally:
                os.close(fd)

    monkeypatch.setattr(coord.LockScenario, "setup", setup)
    params = {
        "lock_kind": lock_kind,
        "procs_per_rank": procs,
        "ops_per_rank": ops,
        "duration_s": None,
    }
    codes, record = run_ranks(
        "coord.lock", tmp_path, params, 2, monkeypatch, ranks=ranks
    )
    counter = f"{tmp_path}/prism-{record['run_id']}/counter-0"
    error = (
        None if message is None else _verify_mismatch(message.format(counter=counter))
    )
    assert (
        codes,
        record["error"],
        [(s["checked"], s["violations"]) for s in record["semantics"]],
    ) == (expected_codes, error, expected_semantics)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(2**64 - 1, bytes(16), id="all-ones"),
        pytest.param(2**63, (2**63 + 1).to_bytes(8, "little") + bytes(8), id="top-bit"),
        pytest.param(5, (6).to_bytes(8, "little") + bytes(8), id="healthy"),
    ],
)
def test_hold_and_add_wraps_an_all_ones_counter(
    tmp_path: Path, value: int, expected: bytes
) -> None:
    """Plant a counter with a clear owner slot. The increment completes and
    clears the slot, writing zero after all ones, 2^63 + 1 after 2^63, and six
    after five. The 2^63 case fails a wrap narrower than 64 bits."""
    path = tmp_path / "counter-0"
    path.write_bytes(value.to_bytes(8, "little") + bytes(8))
    fd = os.open(path, os.O_RDWR)
    try:
        result = coord._hold_and_add(fd, str(path), False, coord.owner_mark(0, 0), [])
    finally:
        os.close(fd)
    assert (result, path.read_bytes()) == ((32, None, "clear", 8), expected)


def _counted(store: Any) -> dict[tuple[str | None, ...], tuple[int, str]]:
    """Return each finding of `store` with a count above 0, by property, kind, and
    detail, and for a read of the stage, a `read`, `unread`, or `skipped`
    finding, by its unit too, with its count and its first words."""
    own, _ = findings(store)
    reads = ("read", "unread", "skipped")
    return {
        (f.prop, f.kind, f.detail, *([f.unit] if f.kind in reads else [])): kept
        for f, kept in own.items()
        if kept.n
    }


def _replace_reader(tmp_path: Path, top: int) -> tuple[coord.ReplaceScenario, Any]:
    """Return a `coord.replace` reader of f0 under `tmp_path`, which read version
    `top` of it in the phase, and a context of one rank."""
    scenario = coord.ReplaceScenario()
    scenario._reader, scenario._rank, scenario._root = "reader r1", 1, str(tmp_path)
    scenario._judged, scenario._top, scenario._seen = [0], [top], [top]
    scenario._pointed = [top]
    rank = RankContext.resolve({})
    ctx = RunContext(rank, LocalComm(), FakeClock(), lambda ns: None, tmp_path, "r")
    return scenario, ctx


def _cut_tree(errno: str, version: int) -> coord.CutTree:
    """Return the `CutTree` of a tree read whose pointer named `version` and whose
    open of that version's first file under `/w` then raised `errno`."""
    cut = coord.CutTree("open", errno, f"/w/t0.v{version:06d}/f00000")
    cut.version = version
    return cut


def _retried(version: int) -> coord.Retry:
    """Return the `Retry` of a tree read whose pointer named `version` and whose
    open of that version's first file under `/w` then raised ENOENT."""
    return coord.Retry(version, f"/w/t0.v{version:06d}/f00000", 0)


_BOTH = {
    ("atomic_replace", "judged", ""): (1, ""),
    ("no_estale", "judged", ""): (1, ""),
    (None, "read", "", "reads"): (1, ""),
}
"""The findings of a read that both `coord.replace` read checks judged, which
counts once as a read of the stage."""


@pytest.mark.parametrize(
    ("got", "top", "found"),
    [
        pytest.param(
            Fault("open", "ESTALE", "/w/f0"),
            0,
            {
                **_BOTH,
                ("no_estale", "violation", ""): (
                    "<r>/f0: open of /w/f0 raised ESTALE on read 4"
                ),
            },
            id="estale",
        ),
        pytest.param(
            Fault("open", "ENOENT", "/w/f0"),
            0,
            {
                **_BOTH,
                ("atomic_replace", "violation", ""): (
                    "<r>/f0: open of /w/f0 raised ENOENT on read 4"
                ),
            },
            id="enoent",
        ),
        pytest.param(
            Fault("read", "EIO", "/w/f0"),
            0,
            {
                ("atomic_replace", "unjudged", "read EIO"): (
                    "reader r1 f0 op 1: read of /w/f0 raised EIO"
                ),
                (None, "unread", "read EIO", "reads"): (
                    "reader r1 f0 op 1: read of /w/f0 raised EIO"
                ),
            },
            id="eio",
        ),
        pytest.param(
            2,
            3,
            {**_BOTH, ("atomic_replace", "violation", ""): "<r>/f0: version 2 after 3"},
            id="older",
        ),
        pytest.param(3, 3, _BOTH, id="same"),
        pytest.param(coord.PRESENT, 0, _BOTH, id="present"),
        pytest.param(_retried(3), 0, {}, id="retry"),
        pytest.param(
            "digest mismatch",
            0,
            {
                **_BOTH,
                (
                    "atomic_replace",
                    "violation",
                    "",
                ): "<r>/f0: digest mismatch on read 4",
            },
            id="torn",
        ),
    ],
)
def test_replace_judges_each_read_by_both_checks(
    tmp_path: Path, got: coord.FileObs, top: int, found: dict[Any, Any]
) -> None:
    """A reader's read counts as judged by both `atomic_replace` and `no_estale`,
    and once as a read of the stage, in unit `reads`. One that raised ESTALE is
    a `no_estale` violation, and one that raised ENOENT, held a version below
    the highest it read before, or held no version is an `atomic_replace`
    violation, worded with the read's number, here 4, except an older version.
    Any other storage error leaves the read unjudged by `atomic_replace` and
    unread, and a retry counts in neither check."""
    scenario, ctx = _replace_reader(tmp_path, top)
    params = coord.ReplaceParams.model_validate({"replaces": 3})
    checks = coord._ReadChecks.of(ctx, "replace")

    below = coord._see_version(got, Floor(top))
    scenario._judge(checks, params, 0, got, below, "f0 op 1", 4)

    root = f"reader 1 {tmp_path}"
    assert _counted(ctx.store) == {
        key: kept if isinstance(kept, tuple) else (1, kept.replace("<r>", root))
        for key, kept in found.items()
    }


@pytest.mark.parametrize(
    ("got", "atomic", "stale", "wrong"),
    [
        pytest.param("short file", None, None, "short file on read 4", id="short"),
        pytest.param("long file", None, None, "long file on read 4", id="long"),
        pytest.param("bad header", None, None, "bad header on read 4", id="header"),
        pytest.param(
            "digest mismatch", None, None, "digest mismatch on read 4", id="digest"
        ),
        pytest.param("wrong file", None, None, "wrong file on read 4", id="wrong-file"),
        pytest.param(
            coord.MixedTree(None), None, None, "mixed versions on read 4", id="pointer"
        ),
        pytest.param(
            coord.MixedTree(3), None, None, "mixed versions on read 4", id="mixed"
        ),
        pytest.param(
            coord.MixedTree(2),
            "version 2 after 3",
            None,
            "mixed versions on read 4",
            id="older-mixed",
        ),
        pytest.param(
            Fault("open", "ENOENT", "/w/f0"),
            "open of /w/f0 raised ENOENT on read 4",
            None,
            None,
            id="missing",
        ),
        pytest.param(
            _retried(3).missing(),
            "open of /w/t0.v000003/f00000 raised ENOENT on read 4",
            None,
            None,
            id="disproved-retry",
        ),
        pytest.param(2, "version 2 after 3", None, None, id="older"),
        pytest.param(
            Fault("open", "ESTALE", "/w/f0"),
            None,
            "open of /w/f0 raised ESTALE on read 4",
            None,
            id="estale",
        ),
        pytest.param(Fault("read", "EIO", "/w/f0"), None, None, None, id="eio"),
        pytest.param(coord.PRESENT, None, None, None, id="present"),
        pytest.param(3, None, None, None, id="same"),
        pytest.param(_retried(3), None, None, None, id="retry"),
    ],
)
def test_replace_judges_each_read_after_nfs_drops_the_promise(
    tmp_path: Path,
    got: coord.FileObs | coord.TreeObs,
    atomic: str | None,
    stale: str | None,
    wrong: str | None,
) -> None:
    """A read of no whole version is wrong data, and an older mixed tree also
    breaks atomic_replace. A retry records no finding and an EIO is unread."""
    scenario, ctx = _replace_reader(tmp_path, 3)
    tree = isinstance(got, (coord.MixedTree, coord.CutTree, coord.Retry))
    params = coord.ReplaceParams(replaces=3, unit="tree" if tree else "file")
    checks = coord._ReadChecks.of(ctx, "replace", True)
    where = "t0 op 1" if tree else "f0 op 1"
    below = coord._see_version(got, Floor(3))
    scenario._judge(checks, params, 0, got, below, where, 4)

    if isinstance(got, coord.Retry):
        assert _counted(ctx.store) == {}
    elif isinstance(got, Fault) and got.errno == "EIO":
        words = "reader r1 f0 op 1: read of /w/f0 raised EIO"
        assert _counted(ctx.store) == {
            ("atomic_replace", "unjudged", "read EIO"): (1, words),
            (None, "unread", "read EIO", "reads"): (1, words),
        }
    else:
        path = tmp_path / ("t0.CURRENT" if tree else "f0")
        expected = {**_BOTH, (None, "judged", ""): (1, "")}
        for prop, kind, text in (
            ("atomic_replace", "violation", atomic),
            ("no_estale", "violation", stale),
            (None, "wrong", wrong),
        ):
            if text is not None:
                expected[prop, kind, ""] = (1, f"reader 1 {path}: {text}")
        assert _counted(ctx.store) == expected


@pytest.mark.parametrize(
    ("version", "top", "defects"),
    [
        pytest.param(
            2,
            1,
            {"close_to_open": "<r>/f0: never saw version 3"},
            id="missed",
        ),
        pytest.param(3, 1, {}, id="final"),
        pytest.param(
            2,
            3,
            {
                "atomic_replace": "<r>/f0: version 2 after 3",
                "close_to_open": "<r>/f0: reread version 2, not 3",
            },
            id="older",
        ),
    ],
)
def test_replace_judges_each_reread(
    tmp_path: Path, version: int, top: int, defects: dict[str, str]
) -> None:
    """Verify's reread of a file whose last version is 3 is judged as a phase
    read is, and once more by `close_to_open`, and counts once as a read of
    verify: a violation when no read showed 3, and when the reread holds a
    version below 3, since it opened the file after the last rename. A reread
    that holds 3 after a phase read of 1 shows no defect."""
    (tmp_path / "f0").write_bytes(coord._stamped(64, 0, 0, 0, version, 0))
    scenario, ctx = _replace_reader(tmp_path, top)
    params = coord.ReplaceParams.model_validate({"replaces": 3, "file_size": 64})

    scenario._reread_files(ctx, params, [3])

    root = f"reader 1 {tmp_path}"
    found: dict[tuple[str | None, ...], tuple[int, str]] = {
        ("atomic_replace", "judged", ""): (1, ""),
        ("no_estale", "judged", ""): (1, ""),
        ("close_to_open", "judged", ""): (1, ""),
        (None, "read", "", "reads"): (1, ""),
    }
    for prop, words in defects.items():
        found[prop, "violation", ""] = (1, words.replace("<r>", root))
    assert _counted(ctx.store) == found


@pytest.mark.parametrize("fs_type", ["ext4", "nfs4"])
@pytest.mark.parametrize(
    ("held", "kind"),
    [
        pytest.param(
            coord._stamped(4096, 0, 0, 0, 1, 0)[:2048], "verify_mismatch", id="older"
        ),
        pytest.param(
            coord._stamped(4096, 0, 0, 0, 3, 0)[:2048], "scenario_error", id="last"
        ),
        pytest.param(
            coord._stamped(4096, 0, 0, 0, 1, 0)[:8], "scenario_error", id="short"
        ),
        pytest.param(
            coord._stamped(4096, 0, 0, 0, 1, 0)[:16]
            + coord._stamped(4096, 0, 0, 0, 3, 0)[16:2048],
            "scenario_error",
            id="mixed",
        ),
    ],
)
def test_replace_judges_version_in_cut_reread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fs_type: str,
    held: bytes,
    kind: str,
) -> None:
    """A cut reread naming an older version breaks both file checks."""
    read = faults.read_into_and_close
    verify = coord.ReplaceScenario.verify
    in_verify = False

    def verifying(
        self: coord.ReplaceScenario, ctx: VerifyContext, params: coord.ReplaceParams
    ) -> Json:
        nonlocal in_verify
        if ctx.rank.rank == 1:
            in_verify = True
        return verify(self, ctx, params)

    def reread(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if in_verify and path.endswith("/f0") and thread_rank() == 1:
            return faults._cut(Fault("read", "EIO", path), held), None
        return read(path, view)

    monkeypatch.setattr(coord.ReplaceScenario, "verify", verifying)
    monkeypatch.setattr(coord, "read_into_and_close", reread)
    mount: tuple[str, dict[str, str]] = (fs_type, {})
    params = {"replaces": 3, "file_size": 4096}
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 2, monkeypatch, probe=_mounts(mount, mount)
    )
    root = f"{tmp_path}/prism-{record['run_id']}"
    checks = {s["property"]: s for s in record["semantics"]}
    assert (codes, record["error"]["kind"], record["error"]["rank"]) == (
        [4, 4],
        kind,
        1,
    )
    assert checks["atomic_replace"]["faults"] == {"read EIO": 1}
    message = record["error"]["message"]
    assert (
        f"verify faults: read EIO 1, first reader r1 f0 reread: "
        f"read of {root}/f0 raised EIO"
    ) in message
    if kind == "verify_mismatch":
        assert (
            checks["atomic_replace"]["violations"],
            checks["atomic_replace"]["example"],
            checks["close_to_open"]["violations"],
            checks["close_to_open"]["example"],
        ) == (
            1,
            (
                f"reader 1 {root}/f0: version 1 after 3 before "
                f"read of {root}/f0 raised EIO"
            ),
            1,
            f"reader 1 {root}/f0: reread version 1, not 3",
        )
    else:
        assert (
            checks["atomic_replace"]["violations"],
            checks["close_to_open"]["violations"],
        ) == (0, 0)


@pytest.mark.parametrize("fs_type", ["ext4", "nfs4"])
@pytest.mark.parametrize(
    ("held", "violated"),
    [
        pytest.param(coord._stamped(4096, 0, 0, 0, 1, 0)[:2048], True, id="older"),
        pytest.param(coord._stamped(4096, 0, 0, 0, 1, 0)[:16], True, id="older16"),
        pytest.param(coord._stamped(4096, 0, 0, 0, 1, 0)[:15], False, id="older15"),
        pytest.param(coord._stamped(4096, 0, 0, 0, 3, 0)[:2048], False, id="last"),
        pytest.param(coord._stamped(4096, 0, 0, 0, 1, 0)[:8], False, id="short"),
    ],
)
def test_replace_cut_reread_counts_when_no_op_saw_the_last_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fs_type: str,
    held: bytes,
    violated: bool,
) -> None:
    """When no op read the last version, a cut reread counts in `close_to_open`
    only when its bytes are the first 16 or more bytes of an older version."""
    read = faults.read_into_and_close
    verify = coord.ReplaceScenario.verify
    in_verify = False

    def verifying(
        self: coord.ReplaceScenario, ctx: VerifyContext, params: coord.ReplaceParams
    ) -> Json:
        nonlocal in_verify
        if ctx.rank.rank == 1:
            in_verify = True
        return verify(self, ctx, params)

    def planted(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if path.endswith("/f0") and thread_rank() == 1:
            if in_verify:
                return faults._cut(Fault("read", "EIO", path), held), None
            view[:4096] = coord._stamped(4096, 0, 0, 0, 1, 0)
            return 4096, None
        return read(path, view)

    monkeypatch.setattr(coord.ReplaceScenario, "verify", verifying)
    monkeypatch.setattr(coord, "read_into_and_close", planted)
    mount: tuple[str, dict[str, str]] = (fs_type, {})
    params = {
        "replaces": 3,
        "file_size": 4096,
        "duration_s": 0.3,
        "read_interval_ms": 5,
    }
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 2, monkeypatch, probe=_mounts(mount, mount)
    )
    root = f"{tmp_path}/prism-{record['run_id']}"
    checks = {s["property"]: s for s in record["semantics"]}
    c2o = checks["close_to_open"]
    atomic = checks["atomic_replace"]
    faulted = (
        "verify faults: read EIO 1, first reader r1 f0 reread: "
        f"read of {root}/f0 raised EIO; 0 of 1 reads checked"
    )
    example = f"reader 1 {root}/f0: never saw version 3"
    assert (
        codes,
        record["error"]["kind"],
        record["error"]["rank"],
        record["error"]["message"],
        c2o["checked"],
        c2o["violations"],
        c2o["example"],
        atomic["violations"],
        atomic["faults"],
    ) == (
        [4, 4],
        "verify_mismatch" if violated else "scenario_error",
        1,
        f"close_to_open violated 1 of 1, first {example}; {faulted}"
        if violated
        else faulted,
        int(violated),
        int(violated),
        example if violated else None,
        0,
        {"read EIO": 1},
    )


@pytest.mark.parametrize("version", [0, 2])
def test_replace_judges_version_in_cut_phase_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int
) -> None:
    """The phase judges a cut file read against the highest whole version it saw."""

    calls = itertools.count(1)

    def planted(
        real: Callable[..., Any], path: str, view: memoryview
    ) -> tuple[int | Fault, None]:
        call = next(calls)
        if call == 2:
            held = coord._stamped(4096, 0, 0, 0, version, 0)[:2048]
            return faults._cut(Fault("read", "EIO", path), held), None
        view[:4096] = coord._stamped(4096, 0, 0, 0, 2 if call == 1 else 3, 0)
        return 4096, None

    _plant(monkeypatch, "read_into_and_close", frozenset({1, 2, 3}), planted)
    params = {"replaces": 3, "file_size": 4096, "read_interval_ms": 1}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    replace = next(s for s in record["semantics"] if s["property"] == "atomic_replace")
    path = f"{tmp_path}/prism-{record['run_id']}/f0"
    assert (
        codes,
        record["error"]["kind"],
        replace["violations"],
        replace["faults"],
    ) == (
        [4, 4],
        "verify_mismatch" if version == 0 else "io_error",
        int(version == 0),
        {"read EIO": 1},
    )
    assert record["phases"][0]["errno_counts"] == {"EIO": 1}
    if version == 0:
        assert replace["example"] == (
            f"reader 1 {path}: version 0 after 2 before read of {path} raised EIO"
        )


@pytest.mark.parametrize(
    ("plan", "expected"),
    [
        pytest.param(
            [2, (0, "EIO"), 3],
            lambda path: (
                [4, 4],
                "verify_mismatch",
                1,
                f"reader 1 {path}: version 0 after 2 before read of {path} raised EIO",
                0,
                None,
                {"missing": 0, "estale": 0, "torn": 0, "older": 0},
                {},
            ),
            id="own",
        ),
        pytest.param(
            [1, (3, "EIO"), 2, 3],
            lambda path: (
                [4, 4],
                "verify_mismatch",
                1,
                f"reader 1 {path}: version 2 after 3",
                0,
                None,
                {"missing": 0, "estale": 0, "torn": 0, "older": 0},
                {},
            ),
            id="later",
        ),
        pytest.param(
            [2, (3, "EIO"), 1, 3],
            lambda path: (
                [4, 4],
                "verify_mismatch",
                1,
                f"reader 1 {path}: version 1 after 3",
                0,
                None,
                {"missing": 0, "estale": 0, "torn": 0, "older": 1},
                {
                    "older": {
                        "text": f"reader 1 {path}: version 1 after 2",
                        "version_before": 2,
                        "version_after": 3,
                        "ino_before": None,
                        "ino_after": None,
                    }
                },
            ),
            id="text",
        ),
        pytest.param(
            [2, (0, "ESTALE"), 3],
            lambda path: (
                [4, 4],
                "verify_mismatch",
                1,
                f"reader 1 {path}: version 0 after 2",
                1,
                f"reader 1 {path}: read of {path} raised ESTALE on read 2",
                {"missing": 0, "estale": 1, "torn": 0, "older": 0},
                {
                    "estale": {
                        "text": (
                            f"reader 1 {path}: read of {path} raised ESTALE on read 2"
                        ),
                        "version_before": 2,
                        "version_after": 3,
                        "ino_before": None,
                        "ino_after": None,
                    }
                },
            ),
            id="estale",
        ),
    ],
)
def test_replace_kinds_leave_out_the_bytes_of_a_cut_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plan: list[int | tuple[int, str]],
    expected: Callable[[str], tuple[object, ...]],
) -> None:
    """The bytes a phase read returned before its error judge `atomic_replace`,
    for its own op, for a later whole read, and beside an ESTALE, while `kinds`
    and `witnesses` judge each op as if the read returned none."""
    reads = iter(plan)

    def planted(
        real: Callable[..., Any], path: str, view: memoryview
    ) -> tuple[int | Fault, None]:
        read = next(reads)
        if isinstance(read, tuple):
            version, errno = read
            held = coord._stamped(4096, 0, 0, 0, version, 0)[:2048]
            return faults._cut(Fault("read", errno, path), held), None
        view[:4096] = coord._stamped(4096, 0, 0, 0, read, 0)
        return 4096, None

    _plant(
        monkeypatch, "read_into_and_close", frozenset(range(1, len(plan) + 1)), planted
    )
    params = {"replaces": 3, "file_size": 4096, "read_interval_ms": 1}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    checks = {s["property"]: s for s in record["semantics"]}
    raw = tmp_path / "out" / f"{record['run_id']}-coord"
    doc = json.loads((raw / "r1-replace.json").read_text())
    path = f"{tmp_path}/prism-{record['run_id']}/f0"
    assert (
        codes,
        record["error"]["kind"],
        checks["atomic_replace"]["violations"],
        checks["atomic_replace"]["example"],
        checks["no_estale"]["violations"],
        checks["no_estale"]["example"],
        doc["kinds"],
        doc["witnesses"],
    ) == expected(path)


def test_replace_reader_holder_op_keeps_no_bytes_after_a_read_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `holder=reader_node` a phase op reads through `_fill`, which keeps
    none of the bytes its `readv` calls returned before one raised, so a read that
    returned the first bytes of an older version and then failed is a storage
    error alone."""
    real = coord._fill
    reads = iter((2, 0, 3))

    def fill(view: memoryview, fd: int) -> int:
        version = next(reads, None) if thread_rank() == 2 else None
        if version is None:
            return real(view, fd)
        data = coord._stamped(4096, 0, 0, 0, version, 0)
        if version == 0:
            view[:2048] = data[:2048]
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        view[:4096] = data
        return 4096

    monkeypatch.setattr(coord, "_fill", fill)
    params = {
        "holder": "reader_node",
        "placement": "cross_node",
        "replaces": 3,
        "file_size": 4096,
        "read_interval_ms": 1,
    }
    probe = _mounts(*[("nfs", {})] * 4)
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 4, monkeypatch, 2, probe
    )
    root = f"{tmp_path}/prism-{record['run_id']}"
    replace = next(s for s in record["semantics"] if s["property"] == "atomic_replace")
    assert (
        codes,
        record["error"]["kind"],
        record["error"]["message"],
        replace["violations"],
        replace["example"],
    ) == (
        [4, 4, 4, 4],
        "io_error",
        (
            f"replace faults: read EIO 1, first reader r2 f0 op 2: read of {root}/f0 "
            "raised EIO; 2 of 3 reads checked"
        ),
        0,
        None,
    )


@pytest.mark.parametrize("stage", ["whole", "replace", "verify"])
def test_replace_cut_tree_pointer_stays_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Three bytes of a tree pointer leave its version unread."""
    read = faults.read_into_and_close
    verify = coord.ReplaceScenario.verify
    current_stage = "replace"
    planted = False

    def verifying(
        self: coord.ReplaceScenario, ctx: VerifyContext, params: coord.ReplaceParams
    ) -> Json:
        nonlocal current_stage
        if ctx.rank.rank == 1:
            current_stage = "verify"
        return verify(self, ctx, params)

    def pointer(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        nonlocal planted
        if (
            path.endswith("t0.CURRENT")
            and thread_rank() == 1
            and stage == current_stage
            and not planted
        ):
            planted = True
            return faults._cut(Fault("read", "EIO", path), b"t0."), None
        return read(path, view)

    monkeypatch.setattr(coord.ReplaceScenario, "verify", verifying)
    monkeypatch.setattr(coord, "read_into_and_close", pointer)
    params = {"replaces": 3, "file_size": 4096, "unit": "tree"}
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    if stage == "whole":
        assert (codes, record["error"]) == ([0, 0], None)
    else:
        path = f"{tmp_path}/prism-{record['run_id']}/t0.CURRENT"
        assert (codes, record["error"]["kind"], record["error"]["rank"]) == (
            [4, 4],
            "io_error" if stage == "replace" else "scenario_error",
            1,
        )
        assert f"read of {path} raised EIO" in record["error"]["message"]
    check = next(s for s in record["semantics"] if s["property"] == "atomic_replace")
    assert (check["violations"], check["faults"]) == (
        0,
        {} if stage == "whole" else {"read EIO": 1},
    )


@pytest.mark.parametrize("code", ["EIO", "ENOENT"])
def test_replace_reread_fault_leaves_close_to_open_unjudged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str
) -> None:
    """A reread whose read meets EIO or ENOENT, of a file that no phase read
    showed at its last version, is left unjudged by `atomic_replace` and unread,
    and `close_to_open` judges nothing, since the reread shows nothing of the
    version."""
    (tmp_path / "f0").write_bytes(coord._stamped(64, 0, 0, 0, 3, 0))
    scenario, ctx = _replace_reader(tmp_path, 1)
    params = coord.ReplaceParams.model_validate({"replaces": 3, "file_size": 64})
    fault = Fault("read", code, f"{tmp_path}/f0")
    monkeypatch.setattr(coord, "read_into_and_close", lambda path, view: (fault, None))

    scenario._reread_files(ctx, params, [3])

    words = f"reader r1 f0 reread: read of {tmp_path}/f0 raised {code}"
    assert _counted(ctx.store) == {
        ("atomic_replace", "unjudged", f"read {code}"): (1, words),
        (None, "unread", f"read {code}", "reads"): (1, words),
    }


@pytest.mark.parametrize(
    ("reread", "cut", "message"),
    [
        pytest.param(
            False,
            False,
            "replace faults: close EIO 1, read EIO 1, first reader r1 t0 read 1: read "
            "of <w>/t0.CURRENT raised EIO; 0 of 1 reads checked",
            id="phase-pointer",
        ),
        pytest.param(
            False,
            True,
            "replace faults: close EIO 1, read EIO 1, first reader r1 t0 read 1: read "
            "of <w>/t0.v000002/f00001 raised EIO; 0 of 0 reads checked",
            id="phase-cut",
        ),
        pytest.param(
            True,
            False,
            "verify faults: close EIO 1, read EIO 1, first reader r1 t0 reread: read "
            "of <w>/t0.CURRENT raised EIO; 0 of 1 reads checked",
            id="reread-pointer",
        ),
        pytest.param(
            True,
            True,
            "verify faults: close EIO 1, read EIO 1, first reader r1 t0 reread: read "
            "of <w>/t0.v000002/f00001 raised EIO; 1 of 1 reads checked",
            id="reread-cut",
        ),
    ],
)
def test_replace_tree_read_names_its_read_fault_before_its_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reread: bool,
    cut: bool,
    message: str,
) -> None:
    """A read of tree 0, in the phase or as verify's reread, meets EIO, on its
    pointer read or, when `cut`, on the read of the version's second file after
    a short first file, which makes the read mixed. The close of the pointer
    then raises EIO too. The words of the stage's storage error name the read's
    EIO, met first, as the reader's raw doc does. The pointer's EIO leaves the
    read unjudged, a mixed read in the phase is judged only after the window,
    and verify judges a mixed reread as it makes it."""
    scenario, ctx = _replace_reader(tmp_path, 0)
    scenario._trees = {0: []}
    params = coord.ReplaceParams.model_validate(
        {"replaces": 3, "unit": "tree", "tree_files": 2, "file_size": 64}
    )
    pointer = f"{tmp_path}/t0.CURRENT"
    read = Fault("read", "EIO", pointer)
    if cut:
        file = coord.CutTree("read", "EIO", f"{tmp_path}/t0.v000002/f00001")
        file.version, file.got = 2, (10,)
        read = file
    closes = [Fault("close", "EIO", pointer)]

    def read_tree(root: str, i: int, p: Any, view: Any, shut: list[Fault]) -> Any:
        shut.extend(closes)
        return read

    monkeypatch.setattr(coord, "_read_tree", read_tree)

    if reread:
        scenario._reread_trees(ctx, params, [2])
    else:
        rec = Recorder(
            FakeClock(), rank=0, name="replace", kind=SpanKind.MEASURED, t0_ns=0
        )
        checks = coord._ReadChecks.of(ctx, "replace")
        scenario._tree_op(checks, params, rec, 0, scenario._view(params))

    held: Held = {}
    merge(held, 0, ctx.store.doc())
    error = outcome({}, held, (), frozenset())
    kind = ErrorKind.SCENARIO_ERROR if reread else ErrorKind.IO_ERROR
    assert error is not None
    assert (error.kind, error.message) == (
        kind,
        message.replace("<w>", str(tmp_path)),
    )


@pytest.mark.parametrize("unit", ["file", "tree"])
def test_replace_verify_faults_count_each_reread_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unit: str
) -> None:
    """Reader rank 1 rereads two files or trees in verify. The reread of the
    first raises EIO, and no read of the phase showed its last version, so no
    check of verify judges it, while every check judges the reread of the
    second, which shows its last version. The storage error of verify counts
    each reread once, as one of the `reads` that `atomic_replace` judges, so 1
    of 2."""
    scenario, ctx = _replace_reader(tmp_path, 1)
    scenario._judged, scenario._top, scenario._seen = [0, 1], [1, 2], [1, 2]
    shape = {"unit": "tree", "tree_files": 2} if unit == "tree" else {}
    params = coord.ReplaceParams.model_validate(
        {"replaces": 2, "files": 2, "file_size": 64, **shape}
    )
    name = "t0.CURRENT" if unit == "tree" else "f0"
    eio = Fault("read", "EIO", f"{tmp_path}/{name}")

    def version(p: Any, i: int, got: Any, *rest: Any) -> Any:
        return got if isinstance(got, Fault) else 2

    if unit == "tree":
        scenario._trees = {0: [1], 1: [2]}
        monkeypatch.setattr(
            coord,
            "_read_tree",
            lambda root, i, p, view, closes: eio if i == 0 else (2, 10, 128),
        )
        monkeypatch.setattr(coord, "_tree_obs", version)
        scenario._reread_trees(ctx, params, [2, 2])
    else:
        monkeypatch.setattr(
            coord,
            "read_into_and_close",
            lambda path, view: (eio if path.endswith("/f0") else 64, None),
        )
        monkeypatch.setattr(coord, "_file_version", version)
        scenario._reread_files(ctx, params, [2, 2])

    held: Held = {}
    merge(held, 0, ctx.store.doc())
    error = outcome({}, held, (), frozenset())
    checks = [
        (c.property, c.checked, c.violations) for c in fold((), held, frozenset(), None)
    ]
    message = (
        f"verify faults: read EIO 1, first reader r1 {name[:2]} reread: read of "
        f"{tmp_path}/{name} raised EIO; 1 of 2 reads checked"
    )
    assert error is not None
    assert (error.message, checks) == (
        message,
        [("atomic_replace", 1, 0), ("no_estale", 1, 0), ("close_to_open", 1, 0)],
    )


_REPLACE_PROMISES: frozenset[Property] = frozenset(
    {"atomic_replace", "no_estale", "close_to_open"}
)
"""The properties a local mount promises to `coord.replace`."""


@pytest.mark.parametrize(
    ("trees", "message"),
    [
        pytest.param(
            1,
            "atomic_replace violated 1 of 1, first reader 1 <w>/t0.CURRENT: version 1 "
            "after 2; verify faults: close EIO 1, first reader r1 t0 reread: close of "
            "<w>/t0.CURRENT raised EIO; 1 of 1 reads checked; rank 0 also failed, "
            "verify_mismatch: close_to_open violated 1 of 1, first reader 1 "
            "<w>/t0.CURRENT: reread version 1, not 2",
            id="alone",
        ),
        pytest.param(
            2,
            "atomic_replace violated 1 of 1, first reader 1 <w>/t0.CURRENT: version 1 "
            "after 2; verify faults: close EIO 1, read EIO 1, first reader r1 t0 "
            "reread: close of <w>/t0.CURRENT raised EIO; 1 of 2 reads checked; rank 0 "
            "also failed, verify_mismatch: close_to_open violated 1 of 2, first reader "
            "1 <w>/t0.CURRENT: reread version 1, not 2",
            id="beside-an-unread-tree",
        ),
    ],
)
def test_replace_verify_judges_a_pointer_to_a_removed_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trees: int, message: str
) -> None:
    """Reader rank 1 rereads tree 0 in verify under a swap that keeps no old
    version. The pointer names version 1, whose first file is gone, while the
    last version is 2, which a phase read showed, and the pointer's close raises
    EIO. No writer removes a version after the phase, so the reread is a stale
    pointer, an `atomic_replace` violation worded by the version it names, since
    the reader read version 2 before, and a `close_to_open` violation, and both
    fail the run, followed by the close's storage error. With a second tree,
    whose pointer read raises EIO, `close_to_open` judges that tree too, and
    `atomic_replace` counts its reread unread, so 1 of 2 reads."""
    scenario, ctx = _replace_reader(tmp_path, 2)
    scenario._judged = list(range(trees))
    scenario._top, scenario._seen = [2] * trees, [2] * trees
    scenario._trees = {i: [2] for i in range(trees)}
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": 2,
            "files": trees,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": 0,
        }
    )
    gone = coord.CutTree("open", "ENOENT", f"{tmp_path}/t0.v000001/f00000")
    gone.version = 1
    close = Fault("close", "EIO", f"{tmp_path}/t0.CURRENT")
    eio = Fault("read", "EIO", f"{tmp_path}/t1.CURRENT")

    def read_tree(root: str, i: int, p: Any, view: Any, closes: list[Fault]) -> Any:
        closes.extend([close] if i == 0 else [])
        return gone if i == 0 else eio

    monkeypatch.setattr(coord, "_read_tree", read_tree)

    scenario._reread_trees(ctx, params, [2] * trees)

    held: Held = {}
    merge(held, 0, ctx.store.doc())
    error = outcome({}, held, (), _REPLACE_PROMISES)
    checks = [
        (c.property, c.checked, c.violations)
        for c in fold((), held, _REPLACE_PROMISES, None)
    ]
    assert error is not None
    assert (error.kind, error.message, checks) == (
        ErrorKind.VERIFY_MISMATCH,
        message.replace("<w>", str(tmp_path)),
        [("atomic_replace", 1, 1), ("no_estale", 1, 0), ("close_to_open", trees, 1)],
    )


_STALE_POINTER = {None: 1, 0: 1, 2: 0}
"""The version that a stale pointer names in a `coord.replace` tree reread after 3
rounds, under each `keep_versions`: version 1, which every version kept leaves
and `keep_versions=0` removed, and under 2 version 0, the one it removed."""


def _stale_or_missing(
    keep: int | None, case: str, w: str, n: int
) -> tuple[str, str | None]:
    """Return the `atomic_replace` and the `close_to_open` example of reader 1's
    reread of tree 0 in `w`, read `n` of the tree, whose last version is 3, which
    a phase read showed, when the pointer names the version of `_STALE_POINTER`,
    whether its files are there or gone, or when the first file of version 3 is
    gone, None for a `close_to_open` that holds."""
    if case == "last-file-missing":
        file = f"{w}/t0.v000003/f00000"
        return (
            f"reader 1 {w}/t0.CURRENT: open of {file} raised ENOENT on read {n}",
            None,
        )
    v = _STALE_POINTER[keep]
    return (
        f"reader 1 {w}/t0.CURRENT: version {v} after 3",
        f"reader 1 {w}/t0.CURRENT: reread version {v}, not 3",
    )


@pytest.mark.parametrize("keep", [None, 0, 2])
@pytest.mark.parametrize("case", ["stale-pointer", "last-file-missing"])
def test_replace_tree_reread_is_never_a_retry(
    tmp_path: Path, keep: int | None, case: str
) -> None:
    """Tree 0 holds what a writer of 3 rounds leaves under `keep_versions` `keep`,
    and a phase read of reader rank 1 showed its last version 3. Its verify
    reread finds the pointer naming an older version, which under `keep` 0 or 2
    is gone, or finds the first file of version 3 gone. No writer removes a
    version after the phase, so under every `keep` the stale pointer is an
    `atomic_replace` and a `close_to_open` violation, worded by the version it
    names, and the missing file an `atomic_replace` violation, each failing the
    run."""
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": 3,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": keep,
        }
    )
    first = 0 if keep is None else 3 - keep
    for v in range(first, 4):
        coord._write_tree(tmp_path / f"t0.v{v:06d}", params, 0, 0, v)
    named = 3 if case == "last-file-missing" else _STALE_POINTER[keep]
    (tmp_path / "t0.CURRENT").write_bytes(f"t0.v{named:06d}".encode())
    if case == "last-file-missing":
        (tmp_path / "t0.v000003" / "f00000").unlink()
    scenario, ctx = _replace_reader(tmp_path, 3)
    scenario._trees = {0: [3]}

    scenario._reread_trees(ctx, params, [3])

    held: Held = {}
    merge(held, 0, ctx.store.doc())
    error = outcome({}, held, (), _REPLACE_PROMISES)
    checks = [
        (c.property, c.checked, c.violations, c.example)
        for c in fold((), held, _REPLACE_PROMISES, None)
    ]
    torn, missed = _stale_or_missing(keep, case, str(tmp_path), 2)
    message = f"atomic_replace violated 1 of 1, first {torn}"
    if missed is not None:
        message += (
            f"; rank 0 also failed, verify_mismatch: close_to_open violated 1 of 1, "
            f"first {missed}"
        )
    assert error is not None
    assert (error.kind, error.message, checks) == (
        ErrorKind.VERIFY_MISMATCH,
        message,
        [
            ("atomic_replace", 1, 1, torn),
            ("no_estale", 1, 0, None),
            ("close_to_open", 1, int(missed is not None), missed),
        ],
    )


_NFS_REPLACE_PROMISES: frozenset[Property] = frozenset(
    {"atomic_replace", "close_to_open"}
)
"""The properties an NFS mount promises to `coord.replace`, which leave out
`no_estale`."""

_NOCTO_REPLACE_PROMISES: frozenset[Property] = frozenset({"atomic_replace"})
"""The properties an NFS mount with `nocto` promises to `coord.replace`, which
leave out `no_estale` and `close_to_open`."""

_ENOENT_V2 = (
    "reader 1 <w>/t0.CURRENT: open of <w>/t0.v000002/f00000 raised ENOENT on read 2"
)
"""The `atomic_replace` example of reader 1's verify reread of tree 0 in `<w>`,
read 2 of the tree, when the open of the first file of version 2 raises ENOENT."""

_ESTALE_V2 = _ENOENT_V2.replace("ENOENT", "ESTALE")
"""The `no_estale` example when that open raises ESTALE instead."""

_EIO_V2 = (
    "verify faults: open EIO 1, first reader r1 t0 reread: open of "
    "<w>/t0.v000002/f00000 raised EIO; 0 of 1 reads checked"
)
"""The words of the storage error of verify when that open raises EIO instead."""

_NEVER_SAW_3 = "reader 1 <w>/t0.CURRENT: never saw version 3"
"""The `close_to_open` example of tree 0, whose last version is 3, when no read of
reader 1 showed version 3."""

_REREAD_2 = "reader 1 <w>/t0.CURRENT: reread version 2, not 3"
"""The `close_to_open` example of tree 0 when a phase read showed version 3 and
the reread's pointer names version 2."""

_OLDER_2 = "reader 1 <w>/t0.CURRENT: version 2 after 3"
"""The `atomic_replace` example of tree 0 when a read's pointer names version 2
after an earlier read showed version 3 or its pointer named it."""

_ESTALE_V2_F1 = (
    "reader 1 <w>/t0.CURRENT: read of <w>/t0.v000002/f00001 raised ESTALE on read 2"
)
"""The `no_estale` example when the read of the second file of version 2 raises
ESTALE after the first was read whole."""

_FIRST_OPEN: tuple[Syscall, str] = ("open", "f00000")
"""The open of the first file of a tree version."""

_SECOND_READ: tuple[Syscall, str] = ("read", "f00001")
"""The read of the second file of a tree version, after the first was read whole."""


@pytest.mark.parametrize(
    ("named", "at", "cut", "seen", "error", "checks"),
    [
        pytest.param(
            2,
            _FIRST_OPEN,
            "ENOENT",
            2,
            (
                ErrorKind.VERIFY_MISMATCH,
                (
                    f"atomic_replace violated 1 of 1, first {_ENOENT_V2}; rank 0 "
                    "also failed, verify_mismatch: close_to_open violated 1 of 1, "
                    f"first {_NEVER_SAW_3}"
                ),
            ),
            [
                ("atomic_replace", 1, 1, _ENOENT_V2),
                ("no_estale", 1, 0, None),
                ("close_to_open", 1, 1, _NEVER_SAW_3),
            ],
            id="stale-enoent-unseen",
        ),
        pytest.param(
            2,
            _FIRST_OPEN,
            "ESTALE",
            2,
            (
                ErrorKind.VERIFY_MISMATCH,
                f"close_to_open violated 1 of 1, first {_NEVER_SAW_3}",
            ),
            [
                ("atomic_replace", 1, 0, None),
                ("no_estale", 1, 1, _ESTALE_V2),
                ("close_to_open", 1, 1, _NEVER_SAW_3),
            ],
            id="stale-estale-unseen",
        ),
        pytest.param(
            2,
            _FIRST_OPEN,
            "ESTALE",
            3,
            (
                ErrorKind.VERIFY_MISMATCH,
                (
                    f"atomic_replace violated 1 of 1, first {_OLDER_2}; rank 0 also "
                    "failed, verify_mismatch: close_to_open violated 1 of 1, first "
                    f"{_REREAD_2}"
                ),
            ),
            [
                ("atomic_replace", 1, 1, _OLDER_2),
                ("no_estale", 1, 1, _ESTALE_V2),
                ("close_to_open", 1, 1, _REREAD_2),
            ],
            id="stale-estale-seen",
        ),
        pytest.param(
            2,
            _FIRST_OPEN,
            "EIO",
            2,
            (
                ErrorKind.VERIFY_MISMATCH,
                f"close_to_open violated 1 of 1, first {_NEVER_SAW_3}; {_EIO_V2}",
            ),
            [
                ("atomic_replace", 0, 0, None),
                ("no_estale", 0, 0, None),
                ("close_to_open", 1, 1, _NEVER_SAW_3),
            ],
            id="stale-eio-unseen",
        ),
        pytest.param(
            2,
            _FIRST_OPEN,
            "EIO",
            3,
            (
                ErrorKind.VERIFY_MISMATCH,
                f"close_to_open violated 1 of 1, first {_REREAD_2}; {_EIO_V2}",
            ),
            [
                ("atomic_replace", 0, 0, None),
                ("no_estale", 0, 0, None),
                ("close_to_open", 1, 1, _REREAD_2),
            ],
            id="stale-eio-seen",
        ),
        pytest.param(
            2,
            _SECOND_READ,
            "ESTALE",
            2,
            (
                ErrorKind.VERIFY_MISMATCH,
                f"close_to_open violated 1 of 1, first {_NEVER_SAW_3}",
            ),
            [
                ("atomic_replace", 1, 0, None),
                ("no_estale", 1, 1, _ESTALE_V2_F1),
                ("close_to_open", 1, 1, _NEVER_SAW_3),
            ],
            id="stale-estale-second-file-unseen",
        ),
        pytest.param(
            2,
            _SECOND_READ,
            "ESTALE",
            3,
            (
                ErrorKind.VERIFY_MISMATCH,
                (
                    f"atomic_replace violated 1 of 1, first {_OLDER_2}; rank 0 also "
                    "failed, verify_mismatch: close_to_open violated 1 of 1, first "
                    f"{_REREAD_2}"
                ),
            ),
            [
                ("atomic_replace", 1, 1, _OLDER_2),
                ("no_estale", 1, 1, _ESTALE_V2_F1),
                ("close_to_open", 1, 1, _REREAD_2),
            ],
            id="stale-estale-second-file-seen",
        ),
        pytest.param(
            3,
            _FIRST_OPEN,
            "ESTALE",
            2,
            None,
            [
                ("atomic_replace", 1, 0, None),
                ("no_estale", 1, 1, _ESTALE_V2.replace("v000002", "v000003")),
                ("close_to_open", 0, 0, None),
            ],
            id="last-estale-unseen",
        ),
        pytest.param(
            3,
            _FIRST_OPEN,
            "EIO",
            2,
            (ErrorKind.SCENARIO_ERROR, _EIO_V2.replace("v000002", "v000003")),
            [
                ("atomic_replace", 0, 0, None),
                ("no_estale", 0, 0, None),
                ("close_to_open", 0, 0, None),
            ],
            id="last-eio-unseen",
        ),
    ],
)
def test_replace_stale_pointer_is_judged_whatever_cuts_its_reread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named: int,
    at: tuple[Syscall, str],
    cut: str,
    seen: int,
    error: tuple[ErrorKind, str] | None,
    checks: list[tuple[str, int, int, str | None]],
) -> None:
    """Tree 0 holds versions 2 and 3, what a writer of 3 rounds under
    `keep_versions` 1 leaves, and phase reads of reader rank 1 showed up to
    version `seen`. Its verify reread finds the pointer naming version `named`,
    and `at`, the open of that version's first file or the read of its second
    after the first was read whole, raises `cut`. On an NFS mount a pointer that
    names version 2, below the last, is a `close_to_open` violation whatever the
    errno, whatever file it cuts, and whatever `seen`, since the reread read it
    after the last rename. When `seen` is 3 it is also an `atomic_replace`
    violation, `version 2 after 3`, unless the errno is one that no check
    judges, such as EIO. A pointer that names version 3 with the open of its
    first file failing on ESTALE or EIO shows nothing of version 3, so
    `close_to_open` leaves the tree out when no phase read showed version 3."""
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": 3,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": 1,
        }
    )
    for v in (2, 3):
        coord._write_tree(tmp_path / f"t0.v{v:06d}", params, 0, 0, v)
    (tmp_path / "t0.CURRENT").write_bytes(f"t0.v{named:06d}".encode())
    real = faults.read_into_and_close
    syscall, file = at
    planted = f"/t0.v{named:06d}/{file}"

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if path.endswith(planted):
            return Fault(syscall, cut, path), None
        return real(path, view)

    monkeypatch.setattr(coord, "read_into_and_close", read)
    scenario, ctx = _replace_reader(tmp_path, seen)
    scenario._trees = {0: [seen]}

    scenario._reread_trees(ctx, params, [3])

    held: Held = {}
    merge(held, 0, ctx.store.doc())
    got = outcome({}, held, (), _NFS_REPLACE_PROMISES)
    w = str(tmp_path)
    assert (
        None if got is None else (got.kind, got.message),
        [
            (c.property, c.checked, c.violations, c.example)
            for c in fold((), held, _NFS_REPLACE_PROMISES, None)
        ],
    ) == (
        None if error is None else (error[0], error[1].replace("<w>", w)),
        [(p, c, v, e if e is None else e.replace("<w>", w)) for p, c, v, e in checks],
    )


@pytest.mark.parametrize(
    ("cut", "message"),
    [
        pytest.param(
            "ESTALE",
            f"close_to_open violated 1 of 1, first {_NEVER_SAW_3}",
            id="estale",
        ),
        pytest.param(
            "EIO",
            f"close_to_open violated 1 of 1, first {_NEVER_SAW_3}; {_EIO_V2}",
            id="eio",
        ),
    ],
)
def test_replace_stale_pointer_fails_an_nfs_run_that_never_saw_the_last_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cut: str, message: str
) -> None:
    """A whole run of one writer and reader rank 1 on an NFS mount, which leaves
    `no_estale` out of its promises, over tree 0 for 3 rounds under
    `keep_versions` 0. The reader's client keeps a stale pointer: each read of
    `t0.CURRENT` that names version 3 returns version 2's name, so no phase read
    shows version 3, and the reader stops at `timeout_s` on a fake clock of its
    own, so no rank sleeps for real. The writer starts round 3 only once the
    reader's phase reads have ended, so no phase read finds version 2 removed: a
    retry of version 2 followed by a read of the stale pointer would be a
    missing file on this mount, which promises `close_to_open`. In verify the
    stale pointer names removed version 2, and the open of its first file raises
    `cut`. The reread read the stale pointer after the last rename, so
    `close_to_open` fails the run on both ranks with exit 4."""
    real_read, real_reread, real_poll, real_write = (
        faults.read_into_and_close,
        coord.ReplaceScenario._reread_trees,
        coord.ReplaceScenario._read_versions,
        coord.ReplaceScenario._write,
    )
    armed = threading.local()
    polled = threading.Event()

    def poll(self: coord.ReplaceScenario, *args: Any) -> None:
        try:
            real_poll(self, *args)
        finally:
            polled.set()

    def write(
        self: coord.ReplaceScenario, ctx: Any, params: Any, i: int, v: int
    ) -> None:
        if v == 3:
            assert polled.wait(HANG_S)
        real_write(self, ctx, params, i, v)

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if getattr(armed, "on", False) and "/t0.v000002/" in path:
            return Fault("open", cut, path), None
        got, shut = real_read(path, view)
        if path.endswith("/t0.CURRENT") and bytes(view[:10]) == b"t0.v000003":
            view[:10] = b"t0.v000002"
        return got, shut

    def reread(self: coord.ReplaceScenario, *args: Any) -> None:
        armed.on = True
        try:
            real_reread(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(coord, "read_into_and_close", read)
    monkeypatch.setattr(coord.ReplaceScenario, "_reread_trees", reread)
    monkeypatch.setattr(coord.ReplaceScenario, "_read_versions", poll)
    monkeypatch.setattr(coord.ReplaceScenario, "_write", write)
    params = {
        "replaces": 3,
        "file_size": 64,
        "unit": "tree",
        "tree_files": 2,
        "keep_versions": 0,
        "timeout_s": 1,
        "read_interval_ms": 100,
    }
    codes, record = run_ranks(
        "coord.replace",
        tmp_path,
        params,
        2,
        monkeypatch,
        probe=_mounts(("nfs", {}), ("nfs", {})),
        own_clock=TickingClock,
    )
    w = f"{tmp_path}/prism-{record['run_id']}"
    cto = [
        (s["promised"], s["checked"], s["violations"], s["example"])
        for s in record["semantics"]
        if s["property"] == "close_to_open"
    ]
    assert (codes, record["error"], cto) == (
        [4, 4],
        _verify_mismatch(message.replace("<w>", w), rank=1),
        [(True, 1, 1, _NEVER_SAW_3.replace("<w>", w))],
    )


_SAME_NODE_NFS_PROMISES: frozenset[Property] = frozenset({"close_to_open"})
"""The properties that an NFS mount across 2 or more nodes promises to
`coord.replace` when a judging reader shares a writer's node, as under
`placement=same_node` with more ranks than nodes, which leave out
`atomic_replace` too."""


@pytest.mark.parametrize(
    ("files", "faults_words"),
    [
        pytest.param("other-version", "", id="other-version"),
        pytest.param(
            "short-then-eio",
            "; verify faults: read EIO 1, first reader r1 t0 reread: read of "
            "<w>/t0.v000001/f00001 raised EIO; 1 of 1 reads checked",
            id="short-then-eio",
        ),
        pytest.param("long", "", id="long"),
    ],
)
def test_replace_stale_pointer_is_judged_whatever_its_files_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: str, faults_words: str
) -> None:
    """Tree 0 holds versions 1 and 3, and a phase read of reader rank 1 showed its
    last version 3. Its verify reread finds the pointer naming version 1, and
    the files of version 1 make the read mixed: the second holds version 2, or
    the first is short and the read of the second then raises EIO, or the
    second is longer than `file_size`. The reread read that stale pointer after
    the last rename, so it is a `close_to_open` violation, `reread version 1,
    not 3`, which fails the run under the promises of an NFS mount across nodes
    where a judging reader shares the writer's node, which keep only
    `close_to_open`, and an unpromised `atomic_replace` violation worded by the
    version the pointer names."""
    params = coord.ReplaceParams.model_validate(
        {"replaces": 3, "unit": "tree", "tree_files": 2, "file_size": 64}
    )
    for v in (1, 3):
        coord._write_tree(tmp_path / f"t0.v{v:06d}", params, 0, 0, v)
    (tmp_path / "t0.CURRENT").write_bytes(b"t0.v000001")
    first, second = tmp_path / "t0.v000001/f00000", tmp_path / "t0.v000001/f00001"
    if files == "other-version":
        second.write_bytes(coord._stamped(64, 0, 0, 0, 2, 1))
    elif files == "long":
        second.write_bytes(second.read_bytes() + b"x")
    else:
        first.write_bytes(first.read_bytes()[:40])
        real = faults.read_into_and_close

        def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
            if path == str(second):
                return Fault("read", "EIO", path), None
            return real(path, view)

        monkeypatch.setattr(coord, "read_into_and_close", read)
    scenario, ctx = _replace_reader(tmp_path, 3)
    scenario._trees = {0: [3]}

    scenario._reread_trees(ctx, params, [3])

    held: Held = {}
    merge(held, 0, ctx.store.doc())
    got = outcome({}, held, (), _SAME_NODE_NFS_PROMISES)
    w = str(tmp_path)
    missed = f"reader 1 {w}/t0.CURRENT: reread version 1, not 3"
    assert got is not None
    assert (
        got.kind,
        got.message,
        [
            (c.property, c.promised, c.checked, c.violations, c.example)
            for c in fold((), held, _SAME_NODE_NFS_PROMISES, None)
        ],
    ) == (
        ErrorKind.VERIFY_MISMATCH,
        f"close_to_open violated 1 of 1, first {missed}"
        + faults_words.replace("<w>", w),
        [
            (
                "atomic_replace",
                False,
                1,
                1,
                f"reader 1 {w}/t0.CURRENT: version 1 after 3",
            ),
            ("no_estale", False, 1, 0, None),
            ("close_to_open", True, 1, 1, missed),
        ],
    )


_OLDER_1 = "reader 1 <w>/t0.CURRENT: version 1 after 3"
"""The `atomic_replace` example of tree 0 when the reader read version 3 whole and
then a pointer that names version 1."""

_OLDER_POINTER = {
    "retry": (0, 3, "ENOENT"),
    "removed": (0, 1, None),
    "estale": (None, 1, "ESTALE"),
    "mixed": (None, 1, None),
    "eio": (None, 1, "EIO"),
}
"""For each case of `test_replace_phase_judges_a_pointer_older_than_a_whole_read`,
the `keep_versions` of tree 0, the version its second pointer names, and the
errno that the open of that version's first file raises, None for no planted
fault."""


@pytest.mark.parametrize(
    ("case", "ops", "errnos", "checks", "error"),
    [
        pytest.param(
            "retry",
            1,
            {},
            [("atomic_replace", 1, 0, None), ("no_estale", 1, 0, None)],
            None,
            id="retry",
        ),
        pytest.param(
            "removed",
            1,
            {"ENOENT": 1},
            [("atomic_replace", 2, 1, _OLDER_1), ("no_estale", 2, 0, None)],
            (
                ErrorKind.VERIFY_MISMATCH,
                f"atomic_replace violated 1 of 2, first {_OLDER_1}",
            ),
            id="removed",
        ),
        pytest.param(
            "estale",
            1,
            {"ESTALE": 1},
            [
                ("atomic_replace", 2, 1, _OLDER_1),
                (
                    "no_estale",
                    2,
                    1,
                    (
                        "reader 1 <w>/t0.CURRENT: open of <w>/t0.v000001/f00000 "
                        "raised ESTALE on read 2"
                    ),
                ),
            ],
            (
                ErrorKind.VERIFY_MISMATCH,
                f"atomic_replace violated 1 of 2, first {_OLDER_1}",
            ),
            id="estale",
        ),
        pytest.param(
            "mixed",
            2,
            {},
            [("atomic_replace", 2, 1, _OLDER_1), ("no_estale", 2, 0, None)],
            (
                ErrorKind.VERIFY_MISMATCH,
                f"atomic_replace violated 1 of 2, first {_OLDER_1}",
            ),
            id="mixed",
        ),
        pytest.param(
            "eio",
            1,
            {"EIO": 1},
            [("atomic_replace", 1, 0, None), ("no_estale", 1, 0, None)],
            (
                ErrorKind.IO_ERROR,
                (
                    "replace faults: open EIO 1, first reader r1 t0 read 2: open of "
                    "<w>/t0.v000001/f00000 raised EIO; 1 of 2 reads checked"
                ),
            ),
            id="eio",
        ),
    ],
)
def test_replace_phase_judges_a_pointer_older_than_a_whole_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    ops: int,
    errnos: dict[str, int],
    checks: list[tuple[str, int, int, str | None]],
    error: tuple[ErrorKind, str] | None,
) -> None:
    """Reader rank 1 makes two phase ops on tree 0 under the `keep_versions` of
    `_OLDER_POINTER`, as `_read_versions` makes them. The first finds the
    pointer naming version 3 and reads version 3 whole. The second finds it
    naming version 1, which `keep_versions` 0 removed, which a planted ESTALE or
    EIO cuts, or whose second file holds version 2, or naming version 3 again,
    whose first file a swap removed since. No swap makes a reader read a pointer
    older than one it read before, so a pointer to version 1 is an
    `atomic_replace` violation, `version 1 after 3`, whatever its files held and
    whatever ENOENT or ESTALE cut the read, whose op fails with its errno, and
    the ESTALE also breaks `no_estale`, which an NFS mount does not promise. An
    EIO leaves the read unjudged and fails the phase with its storage error. The
    ENOENT of a pointer to version 3 is still a retry, which is no op and judges
    nothing."""
    keep, named, plant = _OLDER_POINTER[case]
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": 5,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": keep,
        }
    )
    for v in (3,) if keep == 0 else (1, 3):
        coord._write_tree(tmp_path / f"t0.v{v:06d}", params, 0, 0, v)
    if case == "mixed":
        mixed = coord._stamped(64, 0, 0, 0, 2, 1)
        (tmp_path / "t0.v000001/f00001").write_bytes(mixed)
    names = [b"t0.v000003", f"t0.v{named:06d}".encode()]
    real = faults.read_into_and_close
    planted = f"{tmp_path}/t0.v{named:06d}/f00000"

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if path.endswith("/t0.CURRENT"):
            data = names.pop(0)
            view[: len(data)] = data
            return len(data), None
        if plant is not None and not names and path == planted:
            return Fault("open", plant, path), None
        return real(path, view)

    monkeypatch.setattr(coord, "read_into_and_close", read)
    scenario, ctx = _replace_reader(tmp_path, 0)
    scenario._trees = {0: []}
    rec = Recorder(FakeClock(), rank=0, name="replace", kind=SpanKind.MEASURED, t0_ns=0)
    scenario._checks = coord._ReadChecks.of(ctx, "replace")
    view = scenario._view(params)
    for _ in range(2):
        got = scenario._tree_op(scenario._checks, params, rec, 0, view)
        if isinstance(got, int):
            scenario._top[0] = max(scenario._top[0], got)
    phase = rec.finish(10)
    scenario._judge_reads(params, _NFS_REPLACE_PROMISES)

    held: Held = {}
    merge(held, 0, ctx.store.doc())
    found = outcome({}, held, (), _NFS_REPLACE_PROMISES)
    w = str(tmp_path)
    assert (
        phase.ops,
        phase.errno_counts,
        [
            (c.property, c.checked, c.violations, c.example)
            for c in fold((), held, _NFS_REPLACE_PROMISES, None)
        ],
        None if found is None else (found.kind, found.message),
    ) == (
        ops,
        errnos,
        [(p, c, v, e if e is None else e.replace("<w>", w)) for p, c, v, e in checks],
        None if error is None else (error[0], error[1].replace("<w>", w)),
    )


_GONE_3 = "reader 1 <w>/t0.CURRENT: open of <w>/t0.v000003/f00000 raised ENOENT"
"""The `atomic_replace` example of tree 0 when the open of the first file of
version 3 raised ENOENT, without its read number."""


@pytest.mark.parametrize(
    ("keep", "replaces", "disk", "reads", "ops", "errnos", "checks", "error"),
    [
        pytest.param(
            0,
            5,
            {2: "whole"},
            [("t0.v000002", None), ("t0.v000003", None)],
            1,
            {},
            [("atomic_replace", 1, 0, None), ("no_estale", 1, 0, None)],
            None,
            id="removed-version",
        ),
        pytest.param(
            0,
            3,
            {2: "whole"},
            [("t0.v000002", None), ("t0.v000003", None)],
            1,
            {"ENOENT": 1},
            [
                ("atomic_replace", 2, 1, f"{_GONE_3} on read 2"),
                ("no_estale", 2, 0, None),
            ],
            f"atomic_replace violated 1 of 2, first {_GONE_3} on read 2",
            id="last-version",
        ),
        pytest.param(
            2,
            3,
            {0: "whole"},
            [("t0.v000000", None), ("t0.v000001", None)],
            1,
            {"ENOENT": 1},
            [
                ("atomic_replace", 2, 1, f"{_GONE_3.replace('3', '1')} on read 2"),
                ("no_estale", 2, 0, None),
            ],
            (
                "atomic_replace violated 1 of 2, first "
                f"{_GONE_3.replace('3', '1')} on read 2"
            ),
            id="kept-version",
        ),
        pytest.param(
            0,
            5,
            {},
            [("t0.v000003", None), ("t0.v000002", None)],
            0,
            {"ENOENT": 1},
            [
                ("atomic_replace", 2, 2, f"{_GONE_3} on read 1"),
                ("no_estale", 2, 0, None),
            ],
            f"atomic_replace violated 2 of 2, first {_GONE_3} on read 1",
            id="older-than-a-retry",
        ),
        pytest.param(
            0,
            5,
            {3: "mixed"},
            [("t0.v000003", None), ("t0.v000002", None)],
            1,
            {"ENOENT": 1},
            [
                (
                    "atomic_replace",
                    2,
                    2,
                    "reader 1 <w>/t0.CURRENT: mixed versions on read 1",
                ),
                ("no_estale", 2, 0, None),
            ],
            (
                "atomic_replace violated 2 of 2, first reader 1 <w>/t0.CURRENT: "
                "mixed versions on read 1"
            ),
            id="older-than-a-mixed-read",
        ),
        pytest.param(
            None,
            5,
            {2: "whole", 3: "whole"},
            [("t0.v000003", "EIO"), ("t0.v000002", None)],
            1,
            {"EIO": 1},
            [("atomic_replace", 1, 1, _OLDER_2), ("no_estale", 1, 0, None)],
            (
                f"atomic_replace violated 1 of 1, first {_OLDER_2}; replace faults: "
                "open EIO 1, first reader r1 t0 read 1: open of "
                "<w>/t0.v000003/f00000 raised EIO; 1 of 2 reads checked"
            ),
            id="older-than-a-cut-read",
        ),
        pytest.param(
            0,
            5,
            {},
            [("t0.v0", None)],
            1,
            {},
            [
                (
                    "atomic_replace",
                    1,
                    1,
                    "reader 1 <w>/t0.CURRENT: mixed versions on read 1",
                ),
                ("no_estale", 1, 0, None),
            ],
            (
                "atomic_replace violated 1 of 1, first reader 1 <w>/t0.CURRENT: "
                "mixed versions on read 1"
            ),
            id="torn-pointer",
        ),
        pytest.param(
            0,
            5,
            {3: "whole"},
            [("t0.v000003", None), (None, None)],
            1,
            {"ENOENT": 1},
            [
                (
                    "atomic_replace",
                    2,
                    1,
                    (
                        "reader 1 <w>/t0.CURRENT: open of <w>/t0.CURRENT raised "
                        "ENOENT on read 2"
                    ),
                ),
                ("no_estale", 2, 0, None),
            ],
            (
                "atomic_replace violated 1 of 2, first reader 1 <w>/t0.CURRENT: "
                "open of <w>/t0.CURRENT raised ENOENT on read 2"
            ),
            id="missing-pointer",
        ),
        pytest.param(
            0,
            5,
            {3: "whole"},
            [("t0.v000003", None), ("t0.v000003", "ESTALE")],
            1,
            {"ESTALE": 1},
            [
                ("atomic_replace", 2, 0, None),
                ("no_estale", 2, 1, f"{_GONE_3[:-6]}ESTALE on read 2"),
            ],
            f"no_estale violated 1 of 2, first {_GONE_3[:-6]}ESTALE on read 2",
            id="estale",
        ),
    ],
)
def test_replace_phase_retries_only_what_a_removal_explains(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keep: int | None,
    replaces: int,
    disk: dict[int, str],
    reads: list[tuple[str | None, str | None]],
    ops: int,
    errnos: dict[str, int],
    checks: list[tuple[str, int, int, str | None]],
    error: str | None,
) -> None:
    """Reader rank 1 makes one phase op on tree 0 per entry of `reads`, under
    `keep_versions` `keep` and `replaces` rounds, on a target that holds the
    versions of `disk`, as `_phase_ops` makes them. A missing version file is a
    retry, no op that counts in no check, only when a round up to `replaces`
    removes that version and the pointer names no older version than an earlier
    read's pointer named. So under the promises of a local mount the last
    version's missing file and a kept version's fail the run, as do a pointer
    older than one that a retry, a mixed read, or a read that an EIO cut named, a
    missing pointer, and an ESTALE of a file of the version an earlier read
    named, each op failing with its errno. A local mount promises
    `close_to_open`, so the pointer older than a retry's also takes that retry
    back as a missing file, since it names a version at most `keep` above the
    retry's. A torn pointer, `t0.v0`, names no directory the writer made, so it
    is a mixed read, not the missing file of version 0."""
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": replaces,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": keep,
        }
    )
    got = _phase_ops(tmp_path, monkeypatch, params, disk, reads, _REPLACE_PROMISES)
    assert got == (
        ops,
        errnos,
        checks,
        None if error is None else (ErrorKind.VERIFY_MISMATCH, error),
    )


_GONE_5 = "reader 1 <w>/t0.CURRENT: open of <w>/t0.v000005/f00000 raised ENOENT"
"""The `atomic_replace` example of tree 0 when the open of the first file of
version 5 raised ENOENT, without its read number."""

_GONE_5_F1 = _GONE_5.replace("f00000", "f00001")
"""The `atomic_replace` example of tree 0 when the open of the second file of
version 5 raised ENOENT, without its read number."""


@pytest.mark.parametrize(
    ("disk", "reads", "ops", "errnos", "checks", "error"),
    [
        pytest.param(
            {5: "whole"},
            [("t0.v000005", "ENOENT"), ("t0.v000005", None)],
            1,
            {},
            [
                ("atomic_replace", 2, 1, f"{_GONE_5} on read 1"),
                ("no_estale", 2, 0, None),
            ],
            (
                ErrorKind.VERIFY_MISMATCH,
                f"atomic_replace violated 1 of 2, first {_GONE_5} on read 1",
            ),
            id="read-whole-later",
        ),
        pytest.param(
            {5: "whole"},
            [("t0.v000005", "f00001/ENOENT"), ("t0.v000005", None)],
            1,
            {},
            [
                ("atomic_replace", 2, 1, f"{_GONE_5_F1} on read 1"),
                ("no_estale", 2, 0, None),
            ],
            (
                ErrorKind.VERIFY_MISMATCH,
                f"atomic_replace violated 1 of 2, first {_GONE_5_F1} on read 1",
            ),
            id="second-file-read-whole-later",
        ),
        pytest.param(
            {5: "whole"},
            [
                ("t0.v000005", "ENOENT"),
                ("t0.v000005", None),
                ("t0.v000005", "ENOENT"),
            ],
            1,
            {},
            [
                ("atomic_replace", 2, 1, f"{_GONE_5} on read 1"),
                ("no_estale", 2, 0, None),
            ],
            (
                ErrorKind.VERIFY_MISMATCH,
                f"atomic_replace violated 1 of 2, first {_GONE_5} on read 1",
            ),
            id="read-whole-before-another-retry",
        ),
        pytest.param(
            {5: "mixed"},
            [("t0.v000005", "ENOENT"), ("t0.v000005", None)],
            1,
            {},
            [
                (
                    "atomic_replace",
                    1,
                    1,
                    "reader 1 <w>/t0.CURRENT: mixed versions on read 2",
                ),
                ("no_estale", 1, 0, None),
            ],
            (
                ErrorKind.VERIFY_MISMATCH,
                (
                    "atomic_replace violated 1 of 1, first reader 1 <w>/t0.CURRENT: "
                    "mixed versions on read 2"
                ),
            ),
            id="mixed-read-later",
        ),
        pytest.param(
            {5: "first"},
            [("t0.v000005", "ENOENT"), ("t0.v000005", None)],
            0,
            {},
            [
                ("atomic_replace", 1, 1, f"{_GONE_5} on read 1"),
                ("no_estale", 1, 0, None),
            ],
            (
                ErrorKind.VERIFY_MISMATCH,
                f"atomic_replace violated 1 of 1, first {_GONE_5} on read 1",
            ),
            id="opened-later-before-a-cut",
        ),
        pytest.param(
            {5: "first"},
            [("t0.v000005", None), ("t0.v000005", None)],
            0,
            {},
            [("atomic_replace", 0, 0, None), ("no_estale", 0, 0, None)],
            None,
            id="cut-later-at-the-same-file",
        ),
        pytest.param(
            {6: "whole"},
            [("t0.v000005", "ENOENT"), ("t0.v000006", None)],
            1,
            {},
            [("atomic_replace", 1, 0, None), ("no_estale", 1, 0, None)],
            None,
            id="next-version-read-whole-later",
        ),
        pytest.param(
            {5: "whole"},
            [("t0.v000005", None), ("t0.v000005", "ENOENT")],
            1,
            {},
            [("atomic_replace", 1, 0, None), ("no_estale", 1, 0, None)],
            None,
            id="read-whole-before",
        ),
        pytest.param(
            {},
            [("t0.v000005", "read ENOENT")],
            0,
            {"ENOENT": 1},
            [("atomic_replace", 0, 0, None), ("no_estale", 0, 0, None)],
            (
                ErrorKind.IO_ERROR,
                (
                    "replace faults: read ENOENT 1, first reader r1 t0 read 1: "
                    "read of <w>/t0.v000005/f00000 raised ENOENT; 0 of 1 reads checked"
                ),
            ),
            id="read-enoent",
        ),
    ],
)
def test_replace_retry_stands_until_a_later_read_opens_its_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disk: dict[int, str],
    reads: list[tuple[str | None, str | None]],
    ops: int,
    errnos: dict[str, int],
    checks: list[tuple[str, int, int, str | None]],
    error: tuple[ErrorKind, str] | None,
) -> None:
    """Reader rank 1 makes one phase op on tree 0 per entry of `reads`, under
    `keep_versions` 2 and `replaces` 10, as generation-broadcast runs it, on a
    target that holds the versions of `disk`, as `_phase_ops` makes them. A
    round up to 10 removes version 5, so a missing file of version 5 is a retry,
    no op that counts in no check. No round writes a version again, so a later
    read that opens the retry's file takes the retry back as a missing file, an
    `atomic_replace` violation that fails the run under the promises of an NFS
    mount with `nocto`, which leave out `close_to_open`: a read of version 5
    whole, which opens every file of it, after a retry of its first file or of
    its second, also when another retry of the same file follows that read, or
    a read of its first file whole that the missing second file then cuts,
    itself a retry. A later read cut at the retry's own file, the second, takes
    nothing back, nor does a whole read of version 5 before the retry or of
    version 6 after it, nor a later mixed read of version 5, which opened the
    retry's file but is a violation itself. Only an `open` looks a removed name
    up, so the ENOENT of the file's `read` is no retry: the op fails with it,
    and no check treats the file as missing."""
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": 10,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": 2,
        }
    )
    promises = _NOCTO_REPLACE_PROMISES
    got = _phase_ops(tmp_path, monkeypatch, params, disk, reads, promises)
    assert got == (ops, errnos, checks, error)


@pytest.mark.parametrize(
    ("later", "stale"),
    [
        pytest.param("read ESTALE", "read of <w>/t0.v000005/f00000", id="read-of-it"),
        pytest.param(
            "f00001/ESTALE", "open of <w>/t0.v000005/f00001", id="open-of-the-next"
        ),
    ],
)
def test_replace_retry_whose_file_a_later_read_opened_fails_an_nfs_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later: str, stale: str
) -> None:
    """Under `keep_versions` 2 and `replaces` 10, reader rank 1's first phase op on
    tree 0 finds the first file of version 5 missing, a retry. Its second opens
    that file and meets the ESTALE of `later`: of its read, or, after it read the
    file whole, of the open of the second file, as `_phase_ops` makes them. The
    open found the file after its ENOENT, so the retry is a missing file, which
    fails the run under the promises of an NFS mount, which leave out
    `no_estale`."""
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": 10,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": 2,
        }
    )
    reads: list[tuple[str | None, str | None]] = [
        ("t0.v000005", "ENOENT"),
        ("t0.v000005", later),
    ]
    disk = {5: "whole"}
    got = _phase_ops(tmp_path, monkeypatch, params, disk, reads, _NFS_REPLACE_PROMISES)
    assert got == (
        0,
        {"ESTALE": 1},
        [
            ("atomic_replace", 2, 1, f"{_GONE_5} on read 1"),
            (
                "no_estale",
                2,
                1,
                f"reader 1 <w>/t0.CURRENT: {stale} raised ESTALE on read 2",
            ),
        ],
        (
            ErrorKind.VERIFY_MISMATCH,
            f"atomic_replace violated 1 of 2, first {_GONE_5} on read 1",
        ),
    )


@pytest.mark.parametrize(
    ("reads", "ops", "errnos", "checks", "error"),
    [
        pytest.param(
            [("t0.v000005", "ENOENT"), ("t0.v000005", "ESTALE")],
            0,
            {"ESTALE": 1},
            [
                ("atomic_replace", 1, 0, None),
                ("no_estale", 1, 1, f"{_GONE_5[:-6]}ESTALE on read 2"),
            ],
            None,
            id="estale",
        ),
        pytest.param(
            [("t0.v000005", "ENOENT"), ("t0.v000005", "EIO")],
            0,
            {"EIO": 1},
            [("atomic_replace", 0, 0, None), ("no_estale", 0, 0, None)],
            (
                ErrorKind.IO_ERROR,
                (
                    "replace faults: open EIO 1, first reader r1 t0 read 2: open of "
                    "<w>/t0.v000005/f00000 raised EIO; 0 of 1 reads checked"
                ),
            ),
            id="eio",
        ),
        pytest.param(
            [
                ("t0.v000005", "ENOENT"),
                ("t0.v000005", "ESTALE"),
                ("t0.v000005", None),
            ],
            1,
            {"ESTALE": 1},
            [
                ("atomic_replace", 3, 1, f"{_GONE_5} on read 1"),
                ("no_estale", 3, 1, f"{_GONE_5[:-6]}ESTALE on read 2"),
            ],
            (
                ErrorKind.VERIFY_MISMATCH,
                f"atomic_replace violated 1 of 3, first {_GONE_5} on read 1",
            ),
            id="estale-then-whole",
        ),
    ],
)
def test_replace_failed_open_of_a_retry_file_takes_nothing_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reads: list[tuple[str | None, str | None]],
    ops: int,
    errnos: dict[str, int],
    checks: list[tuple[str, int, int, str | None]],
    error: tuple[ErrorKind, str] | None,
) -> None:
    """Under `keep_versions` 2 and `replaces` 10, reader rank 1's first phase op on
    tree 0 finds the first file of version 5 missing, a retry. Its second op's
    open of that file raises the ESTALE or the EIO of `reads`, as `_phase_ops`
    makes them. That open opened no file, so the retry stands, and the second op
    fails with its errno. Under the promises of an NFS mount with `nocto`, which
    leave out `no_estale` and `close_to_open`, so no later pointer takes a retry
    back, the ESTALE counts only as a `no_estale` violation, so the run passes,
    and the EIO fails the run with `io_error`. A third op that reads version 5
    whole takes the retry back as a missing file all the same, though the failed
    open between them opened none of its files, and the run fails."""
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": 10,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": 2,
        }
    )
    disk = {5: "whole"}
    promises = _NOCTO_REPLACE_PROMISES
    got = _phase_ops(tmp_path, monkeypatch, params, disk, reads, promises)
    assert got == (ops, errnos, checks, error)


@pytest.mark.parametrize(
    ("later", "errnos", "checks", "error"),
    [
        pytest.param(
            "read ESTALE",
            {"ESTALE": 1},
            [
                ("atomic_replace", 2, 1, f"{_GONE_5} on read 1"),
                (
                    "no_estale",
                    2,
                    1,
                    (
                        "reader 1 <w>/t0.CURRENT: read of <w>/t0.v000005/f00000 "
                        "raised ESTALE on read 2"
                    ),
                ),
            ],
            f"atomic_replace violated 1 of 2, first {_GONE_5} on read 1",
            id="estale",
        ),
        pytest.param(
            "read EIO",
            {"EIO": 1},
            [
                ("atomic_replace", 1, 1, f"{_GONE_5} on read 1"),
                ("no_estale", 1, 0, None),
            ],
            (
                f"atomic_replace violated 1 of 1, first {_GONE_5} on read 1; replace "
                "faults: read EIO 1, first reader r1 t0 read 2: read of "
                "<w>/t0.v000005/f00000 raised EIO; 1 of 2 reads checked"
            ),
            id="eio",
        ),
    ],
)
def test_replace_failed_read_of_a_retry_file_takes_the_retry_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    later: str,
    errnos: dict[str, int],
    checks: list[tuple[str, int, int, str | None]],
    error: str,
) -> None:
    """Under `keep_versions` 2 and `replaces` 10, reader rank 1's first phase op on
    tree 0 finds the first file of version 5 missing, a retry. Its second op
    opens that file, and the read of it raises the ESTALE or the EIO of `later`,
    as `_phase_ops` makes them. The open found the file after its ENOENT, so the
    retry is a missing file, an `atomic_replace` violation that fails the run
    under the promises of an NFS mount with `nocto`, which leave out `no_estale`
    and `close_to_open`, so no later pointer takes the retry back and the open
    alone does. The second op fails with its errno, and the EIO adds its replace
    faults to the words."""
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": 10,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": 2,
        }
    )
    reads: list[tuple[str | None, str | None]] = [
        ("t0.v000005", "ENOENT"),
        ("t0.v000005", later),
    ]
    disk = {5: "whole"}
    promises = _NOCTO_REPLACE_PROMISES
    got = _phase_ops(tmp_path, monkeypatch, params, disk, reads, promises)
    assert got == (0, errnos, checks, (ErrorKind.VERIFY_MISMATCH, error))


@pytest.mark.parametrize(
    ("promises", "disk", "reads", "ops", "errnos", "checks", "error"),
    [
        pytest.param(
            _REPLACE_PROMISES,
            {6: "whole"},
            [("t0.v000005", "ENOENT"), ("t0.v000006", None)],
            1,
            {},
            [
                ("atomic_replace", 2, 1, f"{_GONE_5} on read 1"),
                ("no_estale", 2, 0, None),
            ],
            f"atomic_replace violated 1 of 2, first {_GONE_5} on read 1",
            id="next-version",
        ),
        pytest.param(
            _REPLACE_PROMISES,
            {7: "whole"},
            [("t0.v000005", "ENOENT"), ("t0.v000007", None)],
            1,
            {},
            [
                ("atomic_replace", 2, 1, f"{_GONE_5} on read 1"),
                ("no_estale", 2, 0, None),
            ],
            f"atomic_replace violated 1 of 2, first {_GONE_5} on read 1",
            id="last-version-before-the-removal",
        ),
        pytest.param(
            _REPLACE_PROMISES,
            {8: "whole"},
            [("t0.v000005", "ENOENT"), ("t0.v000008", None)],
            1,
            {},
            [("atomic_replace", 1, 0, None), ("no_estale", 1, 0, None)],
            None,
            id="version-of-the-removal",
        ),
        pytest.param(
            _REPLACE_PROMISES,
            {6: "whole", 8: "whole"},
            [
                ("t0.v000005", "ENOENT"),
                ("t0.v000006", None),
                ("t0.v000008", None),
            ],
            2,
            {},
            [
                ("atomic_replace", 3, 1, f"{_GONE_5} on read 1"),
                ("no_estale", 3, 0, None),
            ],
            f"atomic_replace violated 1 of 3, first {_GONE_5} on read 1",
            id="lowest-later-pointer",
        ),
        pytest.param(
            _REPLACE_PROMISES,
            {6: "whole", 8: "whole"},
            [
                ("t0.v000005", "ENOENT"),
                ("t0.v000008", None),
                ("t0.v000006", None),
            ],
            2,
            {},
            [
                ("atomic_replace", 3, 2, f"{_GONE_5} on read 1"),
                ("no_estale", 3, 0, None),
            ],
            f"atomic_replace violated 2 of 3, first {_GONE_5} on read 1",
            id="lowest-later-pointer-last",
        ),
        pytest.param(
            _REPLACE_PROMISES,
            {5: "mixed"},
            [("t0.v000005", "ENOENT"), ("t0.v000005", None)],
            1,
            {},
            [
                ("atomic_replace", 2, 2, f"{_GONE_5} on read 1"),
                ("no_estale", 2, 0, None),
            ],
            f"atomic_replace violated 2 of 2, first {_GONE_5} on read 1",
            id="mixed-read-later",
        ),
        pytest.param(
            _REPLACE_PROMISES,
            {5: "first"},
            [("t0.v000005", None), ("t0.v000005", None)],
            0,
            {},
            [
                ("atomic_replace", 1, 1, f"{_GONE_5_F1} on read 1"),
                ("no_estale", 1, 0, None),
            ],
            f"atomic_replace violated 1 of 1, first {_GONE_5_F1} on read 1",
            id="cut-later-at-the-same-file",
        ),
        pytest.param(
            _NFS_REPLACE_PROMISES,
            {5: "whole"},
            [("t0.v000005", "ENOENT"), ("t0.v000005", "ESTALE")],
            0,
            {"ESTALE": 1},
            [
                ("atomic_replace", 2, 1, f"{_GONE_5} on read 1"),
                ("no_estale", 2, 1, f"{_GONE_5[:-6]}ESTALE on read 2"),
            ],
            f"atomic_replace violated 1 of 2, first {_GONE_5} on read 1",
            id="estale-later",
        ),
        pytest.param(
            _NFS_REPLACE_PROMISES,
            {5: "whole"},
            [("t0.v000005", "ENOENT"), ("t0.v000005", "EIO")],
            0,
            {"EIO": 1},
            [
                ("atomic_replace", 1, 1, f"{_GONE_5} on read 1"),
                ("no_estale", 1, 0, None),
            ],
            (
                f"atomic_replace violated 1 of 1, first {_GONE_5} on read 1; replace "
                "faults: open EIO 1, first reader r1 t0 read 2: open of "
                "<w>/t0.v000005/f00000 raised EIO; 1 of 2 reads checked"
            ),
            id="eio-later",
        ),
        pytest.param(
            _NOCTO_REPLACE_PROMISES,
            {6: "whole"},
            [("t0.v000005", "ENOENT"), ("t0.v000006", None)],
            1,
            {},
            [("atomic_replace", 1, 0, None), ("no_estale", 1, 0, None)],
            None,
            id="nocto",
        ),
    ],
)
def test_replace_later_pointer_within_keep_versions_takes_a_retry_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    promises: frozenset[Property],
    disk: dict[int, str],
    reads: list[tuple[str | None, str | None]],
    ops: int,
    errnos: dict[str, int],
    checks: list[tuple[str, int, int, str | None]],
    error: str | None,
) -> None:
    """Under `keep_versions` 2 and `replaces` 10, reader rank 1's first phase op on
    tree 0 finds a file of version 5 missing, a retry, as `_phase_ops` makes the
    ops of `reads` on a target that holds the versions of `disk`, under
    `promises`. No later op other than a mixed read opens that file. The round
    that writes version 8 renames the pointer to it before it removes version 5,
    and pointer renames only move on, so on a mount that promises
    `close_to_open`, a local or an NFS one, a later op whose pointer names
    version 7 or below shows that version 5 was there when the retry's op ran.
    The retry is then a missing file, an `atomic_replace` violation that fails
    the run, also when that later op's own open fails, with the ESTALE that an
    NFS mount does not promise against or with EIO, and when that op is a mixed
    read. The lowest version that any later pointer names decides, so version 6
    takes the retry back also after an op that named version 8. The mixed read
    and the pointer that goes back from version 8 to 6 are violations of their
    own. A later pointer that names version 8 takes nothing back, nor does any
    later pointer on an NFS mount with `nocto`, which leaves out
    `close_to_open`."""
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": 10,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": 2,
        }
    )
    got = _phase_ops(tmp_path, monkeypatch, params, disk, reads, promises)
    assert got == (
        ops,
        errnos,
        checks,
        None if error is None else (ErrorKind.VERIFY_MISMATCH, error),
    )


@pytest.mark.parametrize(
    ("promises", "pointer", "ops", "errnos", "checks", "error"),
    [
        pytest.param(
            _REPLACE_PROMISES,
            (None, None),
            0,
            {"ENOENT": 1},
            [
                (
                    "atomic_replace",
                    1,
                    1,
                    (
                        "reader 1 <w>/t0.CURRENT: open of <w>/t0.CURRENT raised "
                        "ENOENT on read 2"
                    ),
                ),
                ("no_estale", 1, 0, None),
            ],
            (
                ErrorKind.VERIFY_MISMATCH,
                (
                    "atomic_replace violated 1 of 1, first reader 1 <w>/t0.CURRENT: "
                    "open of <w>/t0.CURRENT raised ENOENT on read 2"
                ),
            ),
            id="missing-pointer",
        ),
        pytest.param(
            _REPLACE_PROMISES,
            ("t0.v0", None),
            1,
            {},
            [
                (
                    "atomic_replace",
                    1,
                    1,
                    "reader 1 <w>/t0.CURRENT: mixed versions on read 2",
                ),
                ("no_estale", 1, 0, None),
            ],
            (
                ErrorKind.VERIFY_MISMATCH,
                (
                    "atomic_replace violated 1 of 1, first reader 1 <w>/t0.CURRENT: "
                    "mixed versions on read 2"
                ),
            ),
            id="torn-pointer",
        ),
        pytest.param(
            _NFS_REPLACE_PROMISES,
            (None, "ESTALE"),
            0,
            {"ESTALE": 1},
            [
                ("atomic_replace", 1, 0, None),
                (
                    "no_estale",
                    1,
                    1,
                    (
                        "reader 1 <w>/t0.CURRENT: open of <w>/t0.CURRENT raised "
                        "ESTALE on read 2"
                    ),
                ),
            ],
            None,
            id="estale-pointer",
        ),
    ],
)
def test_replace_later_read_that_names_no_version_takes_no_retry_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    promises: frozenset[Property],
    pointer: tuple[str | None, str | None],
    ops: int,
    errnos: dict[str, int],
    checks: list[tuple[str, int, int, str | None]],
    error: tuple[ErrorKind, str] | None,
) -> None:
    """Under `keep_versions` 2 and `replaces` 10, reader rank 1's first phase op on
    tree 0 finds the first file of version 5 missing, a retry. Its second op
    finds no pointer that names a version, as `_phase_ops` makes it from
    `pointer` under `promises`: the open of `t0.CURRENT` raises ENOENT or
    ESTALE, or the pointer holds `t0.v0`, a torn name. That op names no version,
    so it takes no retry back, also on a mount that promises `close_to_open`, a
    local or an NFS one, and the retry counts in no check. The second op alone
    decides the run: the missing pointer and the torn one are `atomic_replace`
    violations that fail it on a local mount, and the ESTALE is only a
    `no_estale` violation, which an NFS mount does not promise, so that run
    passes."""
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": 10,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": 2,
        }
    )
    reads = [("t0.v000005", "ENOENT"), pointer]
    disk = {5: "whole"}
    got = _phase_ops(tmp_path, monkeypatch, params, disk, reads, promises)
    assert got == (ops, errnos, checks, error)


def test_replace_retry_counts_the_failed_close_of_a_file_it_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `keep_versions` 0 and `replaces` 5, reader rank 1's first phase op on
    tree 0 reads the first file of version 2 whole, the close after it raises
    EIO, and the open of its second file raises ENOENT, as `_phase_ops` makes
    them. Its second op reads version 3 whole. A round up to 5 removes version 2,
    and no later read opens a file of it or names a version below 3, so the
    first op is a retry that counts in no check, but its failed close fails the
    op: it counts in `errno_counts`, and the run fails with `io_error` naming the
    close."""
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": 5,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": 0,
        }
    )
    reads: list[tuple[str | None, str | None]] = [
        ("t0.v000002", "close EIO"),
        ("t0.v000003", None),
    ]
    disk = {2: "first", 3: "whole"}
    got = _phase_ops(tmp_path, monkeypatch, params, disk, reads, _REPLACE_PROMISES)
    assert got == (
        1,
        {"EIO": 1},
        [("atomic_replace", 1, 0, None), ("no_estale", 1, 0, None)],
        (
            ErrorKind.IO_ERROR,
            (
                "replace faults: close EIO 1, first reader r1 t0 read 1: close of "
                "<w>/t0.v000002/f00000 raised EIO; 1 of 1 reads checked"
            ),
        ),
    )


@pytest.mark.parametrize(
    ("first", "errnos", "checks", "error"),
    [
        pytest.param(
            "ESTALE",
            {"ENOENT": 1, "ESTALE": 1},
            [
                ("atomic_replace", 2, 1, _OLDER_2),
                ("no_estale", 2, 1, f"{_GONE_3[:-6]}ESTALE on read 1"),
            ],
            f"atomic_replace violated 1 of 2, first {_OLDER_2}",
            id="estale",
        ),
        pytest.param(
            "EIO",
            {"EIO": 1, "ENOENT": 1},
            [("atomic_replace", 1, 1, _OLDER_2), ("no_estale", 1, 0, None)],
            (
                f"atomic_replace violated 1 of 1, first {_OLDER_2}; replace faults: "
                "open EIO 1, first reader r1 t0 read 1: open of "
                "<w>/t0.v000003/f00000 raised EIO; 1 of 2 reads checked"
            ),
            id="eio",
        ),
    ],
)
def test_replace_phase_judges_a_pointer_older_than_a_cut_read_under_keep_versions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: str,
    errnos: dict[str, int],
    checks: list[tuple[str, int, int, str | None]],
    error: str,
) -> None:
    """Under `keep_versions` 0 and `replaces` 5, reader rank 1's first phase op on
    tree 0 finds the pointer naming version 3, and the open of that version's
    first file raises `first`. Its second finds the pointer naming version 2,
    whose first file is gone, as `_phase_ops` makes them. A round up to 5
    removes version 2, but no removal explains a pointer older than one that an
    earlier read named, so the ENOENT is no retry: the op fails with it, and
    `atomic_replace` counts `version 2 after 3`, which fails the run under the
    promises of an NFS mount, which leave out `no_estale`."""
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": 5,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": 0,
        }
    )
    reads: list[tuple[str | None, str | None]] = [
        ("t0.v000003", first),
        ("t0.v000002", None),
    ]
    got = _phase_ops(tmp_path, monkeypatch, params, {}, reads, _NFS_REPLACE_PROMISES)
    assert got == (0, errnos, checks, (ErrorKind.VERIFY_MISMATCH, error))


def _phase_ops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: coord.ReplaceParams,
    disk: dict[int, str],
    reads: list[tuple[str | None, str | None]],
    promises: frozenset[Property],
) -> tuple[
    int,
    Mapping[str, int] | None,
    list[tuple[str, int, int, str | None]],
    tuple[ErrorKind, str] | None,
]:
    """Make reader rank 1's phase ops on tree 0 of `coord.replace` with `params`,
    one per entry of `reads`, as `_read_versions` makes them, then judge them
    after the window, on a target under `tmp_path` that holds the versions of
    `disk`, each whole, with its second file holding version 2, or with its first
    file alone. Each entry gives the name that the read of `t0.CURRENT` returns,
    or None for a failed open of it, and a fault, None for none. For a failed
    open of the pointer the fault is the errno that the open raises, ENOENT for
    None. For a name it is the fault of the named version's first file, or of
    the file named before a `/`, as `f00001/ESTALE`: an errno that its open
    raises, `read <errno>` for its read, or `close <errno>` for the close after
    a read that got what the file holds.
    Return the phase's ops and errno counts, each check that
    `verdict.fold` makes of the findings under `promises`, its property, checked
    reads, violations, and example, and the kind and words of the outcome that
    `verdict.outcome` makes of them, or None, with `<w>` for `tmp_path` in each
    example and in the words."""
    for v, files in disk.items():
        coord._write_tree(tmp_path / f"t0.v{v:06d}", params, 0, 0, v)
        if files == "mixed":
            mixed = coord._stamped(64, 0, 0, 0, 2, 1)
            (tmp_path / f"t0.v{v:06d}/f00001").write_bytes(mixed)
        elif files == "first":
            (tmp_path / f"t0.v{v:06d}/f00001").unlink()
    plan = list(reads)
    now: list[tuple[str | None, str | None]] = []
    real = faults.read_into_and_close

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if path.endswith("/t0.CURRENT"):
            now[:] = [plan.pop(0)]
            name, plant = now[0]
            if name is None:
                return Fault("open", plant or "ENOENT", path), None
            view[: len(name)] = name.encode()
            return len(name), None
        name, plant = now[0]
        file, _, fault = (plant or "").rpartition("/")
        if plant is not None and path.endswith(f"/{name}/{file or 'f00000'}"):
            syscall, _, code = fault.rpartition(" ")
            if syscall == "close":
                return real(path, view)[0], Fault("close", code, path)
            return Fault("read" if syscall == "read" else "open", code, path), None
        return real(path, view)

    monkeypatch.setattr(coord, "read_into_and_close", read)
    scenario, ctx = _replace_reader(tmp_path, 0)
    scenario._trees = {0: []}
    rec = Recorder(FakeClock(), rank=0, name="replace", kind=SpanKind.MEASURED, t0_ns=0)
    scenario._checks = coord._ReadChecks.of(ctx, "replace")
    view = scenario._view(params)
    for _ in reads:
        got = scenario._tree_op(scenario._checks, params, rec, 0, view)
        if isinstance(got, int):
            scenario._top[0] = max(scenario._top[0], got)
    phase = rec.finish(10)
    scenario._judge_reads(params, promises)

    held: Held = {}
    merge(held, 0, ctx.store.doc())
    found = outcome({}, held, (), promises)
    w = str(tmp_path)
    return (
        phase.ops,
        phase.errno_counts,
        [
            (
                c.property,
                c.checked,
                c.violations,
                None if c.example is None else c.example.replace(w, "<w>"),
            )
            for c in fold((), held, promises, None)
        ],
        None if found is None else (found.kind, found.message.replace(w, "<w>")),
    )


@pytest.mark.parametrize(
    ("keep", "nfs", "checked"),
    [
        pytest.param(None, False, 6, id="keep-all"),
        pytest.param(0, False, 5, id="keep-0"),
        pytest.param(2, False, 6, id="keep-2"),
        pytest.param(None, True, 6, id="nfs-estale"),
    ],
)
def test_replace_older_pointer_fails_the_run_under_every_keep_versions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keep: int | None,
    nfs: bool,
    checked: int,
) -> None:
    """A whole run of one writer and reader rank 1 over trees 0 and 1 for 3 rounds
    under `keep_versions` `keep`. The reader starts its reads once the writer has
    made its last round, so its first read of tree 0 reads version 3 whole. Its
    first read of tree 1 finds the pointer naming version 2, which keeps the
    reader going, and its second read of tree 0 finds the pointer naming version
    0, which every `keep` but null removed, or, on an NFS-typed target, whose
    first file's open raises ESTALE. No swap makes a reader read a pointer older
    than one it read before, so every case fails the run on both ranks with
    `verify_mismatch` (exit 4), `version 0 after 3`. `checked` counts the judged
    reads and the two rereads, without the retry that the removed version 2 of
    tree 1 makes under `keep` 0."""
    written = threading.Event()
    real_mutate, real_poll = (
        coord.ReplaceScenario._mutate,
        coord.ReplaceScenario._read_versions,
    )

    def mutate(self: coord.ReplaceScenario, *args: Any) -> None:
        try:
            real_mutate(self, *args)
        finally:
            written.set()

    def poll(self: coord.ReplaceScenario, *args: Any) -> None:
        assert written.wait(60)
        real_poll(self, *args)

    stale: dict[str, list[bytes | None]] = {
        "/t0.CURRENT": [None, b"t0.v000000"],
        "/t1.CURRENT": [b"t1.v000002"],
    }
    lock = threading.Lock()
    real_read = faults.read_into_and_close

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        with lock:
            name = path[path.rfind("/") :]
            planted = stale[name].pop(0) if stale.get(name) else None
            if nfs and path.endswith("/t0.v000000/f00000"):
                return Fault("open", "ESTALE", path), None
        if planted is None:
            return real_read(path, view)
        view[: len(planted)] = planted
        return len(planted), None

    monkeypatch.setattr(coord.ReplaceScenario, "_mutate", mutate)
    monkeypatch.setattr(coord.ReplaceScenario, "_read_versions", poll)
    monkeypatch.setattr(coord, "read_into_and_close", read)
    params = {
        "replaces": 3,
        "files": 2,
        "file_size": 64,
        "unit": "tree",
        "tree_files": 2,
        "keep_versions": keep,
    }
    probe = _mounts(("nfs", {}), ("nfs", {})) if nfs else posix.target_info
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 2, monkeypatch, probe=probe
    )
    w = f"{tmp_path}/prism-{record['run_id']}"
    message = (
        f"atomic_replace violated 1 of {checked}, first reader 1 {w}/t0.CURRENT: "
        "version 0 after 3"
    )
    assert (codes, record["error"]) == ([4, 4], _verify_mismatch(message, rank=1))


@pytest.mark.parametrize("keep", [None, 0, 2])
def test_replace_missing_last_version_fails_the_run_under_every_keep_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep: int | None
) -> None:
    """A whole run of one writer and reader rank 1 over tree 0 for 3 rounds under
    `keep_versions` `keep`. The first 3 phase opens of the first file of version
    3, the last, raise ENOENT, and the next opens it. No round removes the last
    version, so each is a missing file, an `atomic_replace` violation, and the run
    fails on both ranks with `verify_mismatch` (exit 4) under every `keep`, naming
    the first of the 3 by its number among the reader's `reads`, the last 4 of
    which are the 3 and the read that found the file. `atomic_replace` checked
    every op, the 3 failed ones, and the reread."""
    real = faults.read_into_and_close
    planted: list[str] = []
    lock = threading.Lock()

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if path.endswith("/t0.v000003/f00000"):
            with lock:
                if len(planted) < 3:
                    planted.append(path)
                    return Fault("open", "ENOENT", path), None
        return real(path, view)

    monkeypatch.setattr(coord, "read_into_and_close", read)
    params = {
        "replaces": 3,
        "file_size": 64,
        "unit": "tree",
        "tree_files": 2,
        "keep_versions": keep,
    }
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    raw = tmp_path / "out" / f"{record['run_id']}-coord"
    reads = json.loads((raw / "r1-replace.json").read_text())["reads"]
    phase = record["phases"][0]
    message = (
        f"atomic_replace violated 3 of {phase['ops'] + 4}, first reader 1 "
        f"{w}/t0.CURRENT: open of {w}/t0.v000003/f00000 raised ENOENT on read "
        f"{reads - 3}"
    )
    assert (codes, phase["errno_counts"], record["error"]) == (
        [4, 4],
        {"ENOENT": 3},
        _verify_mismatch(message, rank=1),
    )


@pytest.mark.parametrize("later", ["whole", "cut"])
@pytest.mark.parametrize(
    ("keep", "errnos"), [(None, {"ENOENT": 1}), (2, {})], ids=["keep-all", "keep-2"]
)
def test_replace_missing_file_that_a_later_read_opens_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keep: int | None,
    errnos: dict[str, int],
    later: str,
) -> None:
    """A whole run of one writer and reader rank 1 over tree 0 of 2 files for 10
    rounds, as generation-broadcast runs it, under `keep_versions` `keep`. The
    reader starts once the writer has written version 5, and the open of the
    first file of version 5 raises ENOENT in its first read. Its second read
    reads that file whole. Under `later` whole, the writer starts round 6 only
    after that read, which reads version 5 whole. Under `later` cut, the writer
    starts round 6 once that read has read the first file, and the read opens
    the second file only after round 8: under `keep` 2 round 8 removed version
    5, so the read is a retry of the second file, and under `keep` null it reads
    version 5 whole. No round writes a version again, so no removal explains
    the first ENOENT, and every run fails on both ranks with `verify_mismatch`,
    a missing file of read 1. Under `keep` 2 read 1 is a retry, no op and no
    errno, until the later read takes it back. The check counts every op, read
    1, and the reread."""
    real_write, real_poll, real_op = (
        coord.ReplaceScenario._write,
        coord.ReplaceScenario._read_versions,
        coord.ReplaceScenario._tree_op,
    )
    five, read_twice = threading.Event(), threading.Event()
    opened, round_8 = threading.Event(), threading.Event()
    ops = itertools.count(1)
    opens = itertools.count(1)
    lock = threading.Lock()
    real_read = faults.read_into_and_close

    def write(
        self: coord.ReplaceScenario, ctx: Any, params: Any, i: int, v: int
    ) -> None:
        if v == 6:
            assert (read_twice if later == "whole" else opened).wait(HANG_S)
        real_write(self, ctx, params, i, v)
        if v == 5:
            five.set()
        if v == 8:
            round_8.set()

    def poll(self: coord.ReplaceScenario, *args: Any) -> None:
        assert five.wait(HANG_S)
        real_poll(self, *args)

    def tree_op(self: coord.ReplaceScenario, *args: Any) -> Any:
        got = real_op(self, *args)
        if next(ops) == 2:
            read_twice.set()
        return got

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if path.endswith("/t0.v000005/f00000"):
            with lock:
                n = next(opens)
            if n == 1:
                return Fault("open", "ENOENT", path), None
            got = real_read(path, view)
            opened.set()
            return got
        if later == "cut" and path.endswith("/t0.v000005/f00001") and opened.is_set():
            assert round_8.wait(HANG_S)
        return real_read(path, view)

    monkeypatch.setattr(coord.ReplaceScenario, "_write", write)
    monkeypatch.setattr(coord.ReplaceScenario, "_read_versions", poll)
    monkeypatch.setattr(coord.ReplaceScenario, "_tree_op", tree_op)
    monkeypatch.setattr(coord, "read_into_and_close", read)
    params = {
        "replaces": 10,
        "file_size": 64,
        "unit": "tree",
        "tree_files": 2,
        "keep_versions": keep,
    }
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    phase = record["phases"][0]
    message = (
        f"atomic_replace violated 1 of {phase['ops'] + 2}, first reader 1 "
        f"{w}/t0.CURRENT: open of {w}/t0.v000005/f00000 raised ENOENT on read 1"
    )
    assert (codes, phase["errno_counts"], record["error"]) == (
        [4, 4],
        errnos,
        _verify_mismatch(message, rank=1),
    )


@pytest.mark.parametrize(
    ("keep", "nocto", "errnos", "fails"),
    [
        pytest.param(None, False, {"ENOENT": 1}, True, id="keep-all"),
        pytest.param(2, False, {}, True, id="keep-2"),
        pytest.param(2, True, {}, False, id="keep-2-nocto"),
    ],
)
def test_replace_retry_before_a_pointer_within_keep_versions_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keep: int | None,
    nocto: bool,
    errnos: dict[str, int],
    fails: bool,
) -> None:
    """A whole run of one writer and reader rank 1 over tree 0 of 2 files for 10
    rounds, as generation-broadcast runs it, under `keep_versions` `keep`, on a
    local target, which promises `close_to_open`, or with `nocto` on a target
    that both ranks mount as NFS with `nocto`, which leaves `close_to_open` out.
    The reader starts once the writer has written version 5, and the open of
    the first file of version 5 raises ENOENT in its first read. The writer
    starts round 6 only after that read, and round 7 only after the second
    read, which starts once round 6 renamed the pointer, so it reads version 6
    whole while version 5 is still there, and no later read opens a file of
    version 5. Under `keep` 2 read 1 is a retry, but the round that removes
    version 5 renames the pointer to version 8 first, so on the local target
    read 2's pointer shows that no removal explains the ENOENT, and every run
    there fails on both ranks with `verify_mismatch`, a missing file of read 1.
    The check counts every op, read 1, and the reread. On the `nocto` mounts no
    pointer takes a retry back, so read 1 stays a retry that counts in no check,
    and the run passes on both ranks with status `ok`, the check counting every
    op and the reread, with no violation."""
    real_write, real_poll, real_op = (
        coord.ReplaceScenario._write,
        coord.ReplaceScenario._read_versions,
        coord.ReplaceScenario._tree_op,
    )
    five, six = threading.Event(), threading.Event()
    read_once, read_twice = threading.Event(), threading.Event()
    ops = itertools.count(1)
    opens = itertools.count(1)
    lock = threading.Lock()
    real_read = faults.read_into_and_close

    def write(
        self: coord.ReplaceScenario, ctx: Any, params: Any, i: int, v: int
    ) -> None:
        if v in (6, 7):
            assert (read_once if v == 6 else read_twice).wait(HANG_S)
        real_write(self, ctx, params, i, v)
        if v in (5, 6):
            (five if v == 5 else six).set()

    def poll(self: coord.ReplaceScenario, *args: Any) -> None:
        assert five.wait(HANG_S)
        real_poll(self, *args)

    def tree_op(self: coord.ReplaceScenario, *args: Any) -> Any:
        n = next(ops)
        if n == 2:
            assert six.wait(HANG_S)
        got = real_op(self, *args)
        if n in (1, 2):
            (read_once if n == 1 else read_twice).set()
        return got

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if path.endswith("/t0.v000005/f00000"):
            with lock:
                n = next(opens)
            if n == 1:
                return Fault("open", "ENOENT", path), None
        return real_read(path, view)

    monkeypatch.setattr(coord.ReplaceScenario, "_write", write)
    monkeypatch.setattr(coord.ReplaceScenario, "_read_versions", poll)
    monkeypatch.setattr(coord.ReplaceScenario, "_tree_op", tree_op)
    monkeypatch.setattr(coord, "read_into_and_close", read)
    params = {
        "replaces": 10,
        "file_size": 64,
        "unit": "tree",
        "tree_files": 2,
        "keep_versions": keep,
    }
    probe = _mounts(*[("nfs", {"nocto": ""})] * 2) if nocto else posix.target_info
    codes, record = run_ranks(
        "coord.replace", tmp_path, params, 2, monkeypatch, probe=probe
    )
    w = f"{tmp_path}/prism-{record['run_id']}"
    phase = record["phases"][0]
    check = next(c for c in record["semantics"] if c["property"] == "atomic_replace")
    message = (
        f"atomic_replace violated 1 of {phase['ops'] + 2}, first reader 1 "
        f"{w}/t0.CURRENT: open of {w}/t0.v000005/f00000 raised ENOENT on read 1"
    )
    assert (
        codes,
        record["status"],
        phase["errno_counts"],
        (check["checked"], check["violations"]),
        record["error"],
    ) == (
        (
            [4, 4],
            "failed",
            errnos,
            (phase["ops"] + 2, 1),
            _verify_mismatch(message, rank=1),
        )
        if fails
        else ([0, 0], "ok", errnos, (phase["ops"] + 1, 0), None)
    )


@pytest.mark.parametrize(
    ("keep", "message"),
    [
        pytest.param(
            None,
            "atomic_replace violated 1 of 4, first reader 1 <w>/t0.CURRENT: version "
            "1 after 2",
            id="keep-all",
        ),
        pytest.param(
            0,
            "atomic_replace violated 2 of 4, first reader 1 <w>/t0.CURRENT: open of "
            "<w>/t0.v000002/f00000 raised ENOENT on read 1",
            id="keep-0",
        ),
    ],
)
def test_replace_older_pointer_after_a_retry_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep: int | None, message: str
) -> None:
    """A whole run of one writer and reader rank 1 over tree 0 for 3 rounds under
    `keep_versions` `keep`. The reader starts once the writer has made its last
    round. Its first read of `t0.CURRENT` returns version 2's name and its second
    version 1's, and later reads read the pointer as it is. Under `keep` 0 both
    versions are gone, and the first read is a retry, but the second names an
    older version than the first named, which no removal explains, so both runs
    fail on both ranks with `verify_mismatch` (exit 4), and `atomic_replace`
    checked every read and the reread. Under `keep` null the error names
    `version 1 after 2`. Under `keep` 0 the second read's pointer names a version
    at most 0 above the retry's, which on the local target, which promises
    `close_to_open`, takes the retry back as a missing file too, so the error
    names the missing file of read 1, one of 2 violations."""
    written = threading.Event()
    real_mutate, real_poll = (
        coord.ReplaceScenario._mutate,
        coord.ReplaceScenario._read_versions,
    )

    def mutate(self: coord.ReplaceScenario, *args: Any) -> None:
        try:
            real_mutate(self, *args)
        finally:
            written.set()

    def poll(self: coord.ReplaceScenario, *args: Any) -> None:
        assert written.wait(60)
        real_poll(self, *args)

    names = [b"t0.v000002", b"t0.v000001"]
    lock = threading.Lock()
    real_read = faults.read_into_and_close

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        with lock:
            name = names.pop(0) if path.endswith("/t0.CURRENT") and names else None
        if name is None:
            return real_read(path, view)
        view[: len(name)] = name
        return len(name), None

    monkeypatch.setattr(coord.ReplaceScenario, "_mutate", mutate)
    monkeypatch.setattr(coord.ReplaceScenario, "_read_versions", poll)
    monkeypatch.setattr(coord, "read_into_and_close", read)
    params = {
        "replaces": 3,
        "file_size": 64,
        "unit": "tree",
        "tree_files": 2,
        "keep_versions": keep,
    }
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    assert (codes, record["error"]) == (
        [4, 4],
        _verify_mismatch(message.replace("<w>", w), rank=1),
    )


@pytest.mark.parametrize(
    ("log", "checks", "error"),
    [
        pytest.param(
            [("retry", 2), ("read", 3)],
            [
                ("atomic_replace", 2, 0, None),
                ("no_estale", 2, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            None,
            id="removed",
        ),
        pytest.param(
            [("read", 3), ("retry", 3)],
            [
                ("atomic_replace", 3, 1, f"{_GONE_3} on read 2"),
                ("no_estale", 3, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            f"atomic_replace violated 1 of 3, first {_GONE_3} on read 2",
            id="never-removed",
        ),
        pytest.param(
            [("retry", 3), ("read", 3)],
            [
                ("atomic_replace", 3, 1, f"{_GONE_3} on read 1"),
                ("no_estale", 3, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            f"atomic_replace violated 1 of 3, first {_GONE_3} on read 1",
            id="taken-back",
        ),
    ],
)
def test_replace_verify_judges_each_retry_by_the_last_version(
    tmp_path: Path,
    log: list[tuple[str, int]],
    checks: list[tuple[str, int, int, str | None]],
    error: str | None,
) -> None:
    """Under `keep_versions` 0, `replaces` 5, and `duration_s` set, the writer of
    tree 0 stopped after round 3, so tree 0's last version is 3, which its
    pointer names. Reader rank 1's phase made the two reads of `log` of tree 0,
    each a retry of the missing first file of a version, which a round up to 5
    removes, or a whole read of a version. The phase's reads are judged after the
    window, then verify judges each retry again with the last version known, and
    rereads the tree. A later read of version 3 opens no file of version 2 and
    names a version above 2, and round 3 removed version 2, so a retry of
    version 2 stands and counts in no check. No round removed version 3, so a
    retry of it that the phase left standing is a missing file in verify, named
    by its phase read, an `atomic_replace` violation that fails the run under
    the promises of a local mount. A retry of version 3 that a later whole read
    took back in the phase is that missing file already, and verify counts it
    no second time."""
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": 5,
            "duration_s": 1,
            "timeout_s": 30,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": 0,
        }
    )
    coord._write_tree(tmp_path / "t0.v000003", params, 0, 0, 3)
    (tmp_path / "t0.CURRENT").write_bytes(b"t0.v000003")
    scenario, ctx = _replace_reader(tmp_path, 3)
    scenario._checks = coord._ReadChecks.of(ctx, "replace")
    scenario._trees = {
        0: [
            coord.Retry(v, f"{tmp_path}/t0.v{v:06d}/f00000", 0)
            if kind == "retry"
            else v
            for kind, v in log
        ]
    }

    scenario._judge_reads(params, _REPLACE_PROMISES)
    scenario._reread_trees(ctx, params, [3])

    held: Held = {}
    merge(held, 0, ctx.store.doc())
    found = outcome({}, held, (), _REPLACE_PROMISES)
    w = str(tmp_path)
    assert (
        [
            (c.property, c.checked, c.violations, c.example)
            for c in fold((), held, _REPLACE_PROMISES, None)
        ],
        None if found is None else (found.kind, found.message),
    ) == (
        [(p, c, v, e if e is None else e.replace("<w>", w)) for p, c, v, e in checks],
        None if error is None else (ErrorKind.VERIFY_MISMATCH, error.replace("<w>", w)),
    )


def _retry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    files: int,
    lost: Sequence[int],
    reads: int = 1,
    ends: Sequence[int] = (3,),
    older: int = 0,
    plant: Callable[[pytest.MonkeyPatch], None] | None = None,
) -> tuple[list[int], dict[str, Any], str, Any]:
    """Run coord.replace on thread ranks, each on a fake clock of its own, over
    `files` trees of 2 files of 64 bytes with `read_interval_ms` 1000 / (`files` *
    `reads`), `keep_versions` 0, `replaces` 5, and `duration_s` 1, on targets that
    every rank reads as ext4, so the run has a local mount's promises whatever
    mount holds `tmp_path`. Writer w, rank w, one per entry of `ends`, moves its
    clock past `duration_s` as its round `ends[w]` writes each tree it owns, so it
    starts no later round, and the reader, the next rank, starts its reads only
    after each writer's last round wrote every tree it owns. The first file of that
    last version of each tree in `lost` is gone, so a read finds the pointer naming
    that version and the open of that file raising ENOENT, which the op takes for a
    retry, since a round up to 5 removes the version. The first `older` reads of
    tree 0's pointer return the name of version 2, whose files round 3 removed,
    which the op takes for a retry too. `plant`, when given, patches in the fault of
    a case while the reader's verify runs. Return each rank's exit code, the record,
    the job's directory, and the reader's store."""
    real_write, real_poll, real_read, real_verify = (
        coord.ReplaceScenario._write,
        coord.ReplaceScenario._read_versions,
        faults.read_into_and_close,
        coord.ReplaceScenario.verify,
    )
    written = [threading.Event() for _ in range(files)]
    olds = itertools.count()
    stores: list[Any] = []

    def write(
        self: coord.ReplaceScenario, ctx: Any, params: Any, i: int, v: int
    ) -> None:
        real_write(self, ctx, params, i, v)
        if v == ends[self._index]:
            if i in lost:
                (ctx.workdir / f"t{i}.v{v:06d}/f00000").unlink()
            written[i].set()
            ctx.sleep(10**9)

    def poll(self: coord.ReplaceScenario, *args: Any) -> None:
        assert all(tree.wait(HANG_S) for tree in written)
        real_poll(self, *args)

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = real_read(path, view)
        if path.endswith("/t0.CURRENT") and next(olds) < older:
            view[:10] = b"t0.v000002"
        return got, shut

    def verify(self: coord.ReplaceScenario, ctx: Any, params: Any) -> Any:
        if self._writer:
            return real_verify(self, ctx, params)
        stores.append(ctx.store)
        with monkeypatch.context() as scoped:
            if plant is not None:
                plant(scoped)
            return real_verify(self, ctx, params)

    monkeypatch.setattr(coord, "read_into_and_close", read)
    monkeypatch.setattr(coord.ReplaceScenario, "verify", verify)
    monkeypatch.setattr(coord.ReplaceScenario, "_write", write)
    monkeypatch.setattr(coord.ReplaceScenario, "_read_versions", poll)
    run = {
        "unit": "tree",
        "files": files,
        "tree_files": 2,
        "file_size": 64,
        "read_interval_ms": 1000 / (files * reads),
        "writers": len(ends),
        "keep_versions": 0,
        "replaces": 5,
        "duration_s": 1,
    }
    world = len(ends) + 1
    codes, record = run_ranks(
        "coord.replace",
        tmp_path,
        run,
        world,
        monkeypatch,
        probe=_mounts(*[("ext4", {})] * world),
        own_clock=TickingClock,
    )
    [store] = stores
    return codes, record, f"{tmp_path}/prism-{record['run_id']}", store


def _stale_t0(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
    """Read `path` into `view`, but give tree 0's pointer the name of version 2."""
    got, shut = faults.read_into_and_close(path, view)
    if path.endswith("/t0.CURRENT"):
        view[:10] = b"t0.v000002"
    return got, shut


_GONE_T1_3 = "reader 1 <w>/t1.CURRENT: open of <w>/t1.v000003/f00000 raised ENOENT"
"""The `atomic_replace` example of tree 1 when the open of the first file of
version 3 raised ENOENT, without its read number."""


@pytest.mark.parametrize(
    ("files", "ends", "lost", "older", "reads", "reread", "kind", "message", "checks"),
    [
        pytest.param(
            1,
            (3,),
            [0],
            0,
            1,
            _close_eio_then_emfile,
            "verify_mismatch",
            f"atomic_replace violated 1 of 1, first {_GONE_3} on read 1; {_EIO_T0}; "
            f"1 of 2 reads checked; rank 1 also failed, scenario_error: {_EMFILE_T0}",
            [
                ("atomic_replace", True, 1, 1),
                ("no_estale", True, 1, 0),
                ("close_to_open", True, 0, 0),
            ],
            id="same-tree",
        ),
        pytest.param(
            2,
            (3,),
            [1],
            0,
            1,
            _close_eio_then_emfile,
            "verify_mismatch",
            f"atomic_replace violated 1 of 2, first {_GONE_T1_3} on read 1; "
            f"{_EIO_T0}; 1 of 3 reads checked; rank 1 also failed, scenario_error: "
            f"{_EMFILE_T0}",
            [
                ("atomic_replace", True, 2, 1),
                ("no_estale", True, 2, 0),
                ("close_to_open", True, 0, 0),
            ],
            id="later-tree",
        ),
        pytest.param(
            1,
            (3,),
            [0],
            1,
            2,
            _close_eio_then_emfile,
            "verify_mismatch",
            f"atomic_replace violated 1 of 1, first {_GONE_3} on read 2; {_EIO_T0}; "
            f"1 of 2 reads checked; rank 1 also failed, scenario_error: {_EMFILE_T0}",
            [
                ("atomic_replace", True, 1, 1),
                ("no_estale", True, 1, 0),
                ("close_to_open", True, 0, 0),
            ],
            id="removed-and-lost",
        ),
        pytest.param(
            1,
            (3,),
            [],
            1,
            1,
            _close_eio_then_emfile,
            "scenario_error",
            f"{_EMFILE_T0}; rank 1 also failed, scenario_error: {_EIO_T0}; 0 of 1 "
            "reads checked",
            [
                ("atomic_replace", True, 0, 0),
                ("no_estale", True, 0, 0),
                ("close_to_open", True, 0, 0),
            ],
            id="removed-raised",
        ),
        pytest.param(
            1,
            (3,),
            [],
            1,
            1,
            None,
            None,
            None,
            [
                ("atomic_replace", True, 1, 0),
                ("no_estale", True, 1, 0),
                ("close_to_open", True, 1, 0),
            ],
            id="removed",
        ),
        pytest.param(
            2,
            (3,),
            [0, 1],
            1,
            1,
            None,
            "verify_mismatch",
            f"atomic_replace violated 3 of 3, first {_GONE_T1_3} on read 1; rank 1 "
            "also failed, verify_mismatch: close_to_open violated 2 of 2, first "
            f"{_NEVER_SAW_3}",
            [
                ("atomic_replace", True, 3, 3),
                ("no_estale", True, 3, 0),
                ("close_to_open", True, 2, 2),
            ],
            id="removed-beside-lost",
        ),
        pytest.param(
            2,
            (3, 2),
            [1],
            1,
            1,
            _close_eio_then_emfile,
            "verify_mismatch",
            "atomic_replace violated 1 of 1, first reader 2 <w>/t1.CURRENT: open of "
            "<w>/t1.v000002/f00000 raised ENOENT on read 1; verify faults: close EIO "
            "1, first reader r2 t0 reread: close of <w>/t0.CURRENT raised EIO; 1 of 3 "
            f"reads checked; rank 2 also failed, scenario_error: {_EMFILE_T0}",
            [
                ("atomic_replace", True, 1, 1),
                ("no_estale", True, 1, 0),
                ("close_to_open", True, 0, 0),
            ],
            id="writers-3-and-2",
        ),
        pytest.param(
            2,
            (3, 2),
            [],
            0,
            1,
            _stale_t0,
            "verify_mismatch",
            "atomic_replace violated 1 of 4, first reader 2 <w>/t0.CURRENT: version 2 "
            "after 3; rank 2 also failed, verify_mismatch: close_to_open violated 1 of "
            "2, first reader 2 <w>/t0.CURRENT: reread version 2, not 3",
            [
                ("atomic_replace", True, 4, 1),
                ("no_estale", True, 4, 0),
                ("close_to_open", True, 2, 1),
            ],
            id="writers-3-and-2-stale",
        ),
    ],
)
def test_replace_judges_each_decided_retry_before_any_reread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    files: int,
    ends: tuple[int, ...],
    lost: list[int],
    older: int,
    reads: int,
    reread: Callable[[str, memoryview], tuple[int | Fault, Fault | None]] | None,
    kind: str | None,
    message: str | None,
    checks: list[tuple[str, bool, int, int]],
) -> None:
    """The writers, one per entry of `ends`, and reader rank `len(ends)` over
    `files` trees, as `_retry_run` runs them, where the reader reads each tree
    `reads` times in the phase, the first `older` reads of tree 0 finding a retry of
    version 2, which round 3 removed, and each other read of a tree in `lost` a
    retry of its last version, whose first file is missing. Verify's reads go
    through `reread` when it is given. Under `_close_eio_then_emfile` tree 0's
    reread reads the pointer whole, whose close meets EIO, and then runs out of
    descriptors on the open of version 3's first file, and under `_stale_t0` it
    finds the pointer naming version 2. Before any reread, verify judges each retry
    by the last round of the tree's writer. A retry of a version that no round
    removed is a missing file, an `atomic_replace` violation that leads the run.
    When tree 0's reread raises, the run's error names that violation, then the
    close's EIO, whose words count only the rereads as skipped, then the EMFILE,
    also when the retry is tree 1's, and under writers that stopped after rounds 3
    and 2, where tree 1's retry of version 2 is missing and tree 0's is not. A
    retry of a version that a round removed counts in no check, with or without the
    raise, also beside a missing file. When both trees miss version 3's first file,
    tree 0's only phase read is a retry of version 2, and no reread raises, tree 1's
    retry is the first of 3 violations, before those of the two rereads. Under
    writers that stopped after rounds 3 and 2, verify judges each reread by the
    versions of its own tree, so tree 0's reread under `_stale_t0` breaks
    `atomic_replace`, as version 2 after 3, and `close_to_open`, while tree 1's
    reread of its last version 2 breaks neither."""

    def plant(scoped: pytest.MonkeyPatch) -> None:
        scoped.setattr(coord, "read_into_and_close", reread)

    codes, record, w, _ = _retry_run(
        tmp_path,
        monkeypatch,
        files=files,
        reads=reads,
        lost=lost,
        ends=ends,
        older=older,
        plant=None if reread is None else plant,
    )
    rank = len(ends)
    error = None
    if message is not None:
        message = message.replace("<w>", w)
        error = {"kind": kind, "message": message, "rank": rank, "capability": None}
    assert (codes, record["error"], _witnessed(record)) == (
        [0 if message is None else 4] * (rank + 1),
        error,
        checks,
    )


def test_replace_reread_buffer_raise_keeps_each_decided_judgment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One writer and reader rank 1 over 2 trees, as `_retry_run` runs them, where
    the reader's only phase read of each tree took the missing first file of
    version 3 for a retry. Verify then runs out of memory on the buffer of its
    rereads. No round removed version 3, so verify judges both retries missing
    files before the buffer, and the run fails with those `atomic_replace`
    violations, followed by the `MemoryError`, while rank 1's store counts both
    planned rereads as skipped."""

    def no_buffer(self: coord.ReplaceScenario, params: Any) -> memoryview:
        raise MemoryError("planted")

    def plant(scoped: pytest.MonkeyPatch) -> None:
        scoped.setattr(coord.ReplaceScenario, "_view", no_buffer)

    codes, record, w, store = _retry_run(
        tmp_path,
        monkeypatch,
        files=2,
        lost=[0, 1],
        plant=plant,
    )
    gone = f"{_GONE_3} on read 1".replace("<w>", w)
    assert (codes, record["error"], _witnessed(record), _counted(store)) == (
        [4, 4],
        {
            "kind": "verify_mismatch",
            "message": (
                f"atomic_replace violated 2 of 2, first {gone}; rank 1 also failed, "
                "scenario_error: planted"
            ),
            "rank": 1,
            "capability": None,
        },
        [
            ("atomic_replace", True, 2, 2),
            ("no_estale", True, 2, 0),
            ("close_to_open", True, 0, 0),
        ],
        {
            ("atomic_replace", "judged", ""): (2, ""),
            ("atomic_replace", "violation", ""): (2, gone),
            ("no_estale", "judged", ""): (2, ""),
            (None, "read", "", "reads"): (2, ""),
            (None, "skipped", "", "reads"): (2, ""),
        },
    )


def test_replace_whole_read_of_another_tree_takes_no_retry_back(tmp_path: Path) -> None:
    """Under `keep_versions` 2, `replaces` 10, and two writers, reader rank 1's
    phase took the missing first file of version 5 of tree 0 for a retry, then
    read version 5 of tree 1 whole, as on a mount where tree 1's writer runs
    behind tree 0's. Only a later read of the same tree takes a retry back, so
    the retry stands, and the phase's checks count the one whole read and no
    violation."""
    params = coord.ReplaceParams.model_validate(
        {
            "replaces": 10,
            "files": 2,
            "writers": 2,
            "unit": "tree",
            "tree_files": 2,
            "file_size": 64,
            "keep_versions": 2,
        }
    )
    scenario, ctx = _replace_reader(tmp_path, 0)
    scenario._judged, scenario._top, scenario._seen = [0, 1], [0, 0], [0, 0]
    scenario._pointed = [0, 0]
    scenario._checks = coord._ReadChecks.of(ctx, "replace")
    retry = coord.Retry(5, f"{tmp_path}/t0.v000005/f00000", 0)
    scenario._trees = {0: [retry], 1: [5]}

    scenario._judge_reads(params, _REPLACE_PROMISES)

    held: Held = {}
    merge(held, 0, ctx.store.doc())
    assert (
        [
            (c.property, c.checked, c.violations)
            for c in fold((), held, _REPLACE_PROMISES, None)
        ],
        outcome({}, held, (), _REPLACE_PROMISES),
    ) == ([("atomic_replace", 1, 0), ("no_estale", 1, 0)], None)


@pytest.mark.integration
@pytest.mark.parametrize("keep", [None, 0, 2])
@pytest.mark.parametrize("case", ["stale-pointer", "last-file-missing"])
def test_replace_tree_reread_fails_the_run_under_every_keep_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep: int | None, case: str
) -> None:
    """A whole run of one writer and reader rank 1 over tree 0 for 3 rounds, under
    `keep_versions` `keep`. The reader's verify reread of `t0.CURRENT` reads a
    stale pointer, which names the version of `_STALE_POINTER`, or its open of
    the first file of version 3 raises ENOENT. Every case fails the run with
    `verify_mismatch` (exit 4) on both ranks, naming the reread as read
    `reads + 1` of the tree, where `reads` counts the reader's phase reads,
    retries included, of which `atomic_replace` checked every op and the reread.
    The reader polls the tree on real time until it shows version 3, and one
    such run took up to 3.4 s on a busy dev host (measured), so the test
    carries the `integration` marker."""
    real_read, real_reread = (
        faults.read_into_and_close,
        coord.ReplaceScenario._reread_trees,
    )
    armed = threading.local()

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if getattr(armed, "on", False):
            if case == "stale-pointer" and path.endswith("/t0.CURRENT"):
                data = f"t0.v{_STALE_POINTER[keep]:06d}".encode()
                view[: len(data)] = data
                return len(data), None
            if case == "last-file-missing" and path.endswith("/t0.v000003/f00000"):
                return Fault("open", "ENOENT", path), None
        return real_read(path, view)

    def reread(self: coord.ReplaceScenario, *args: Any) -> None:
        armed.on = True
        try:
            real_reread(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(coord, "read_into_and_close", read)
    monkeypatch.setattr(coord.ReplaceScenario, "_reread_trees", reread)
    params = {
        "replaces": 3,
        "file_size": 64,
        "unit": "tree",
        "tree_files": 2,
        "keep_versions": keep,
    }
    codes, record = run_ranks("coord.replace", tmp_path, params, 2, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    raw = tmp_path / "out" / f"{record['run_id']}-coord"
    reads = json.loads((raw / "r1-replace.json").read_text())["reads"]
    torn, missed = _stale_or_missing(keep, case, w, reads + 1)
    message = f"atomic_replace violated 1 of {record['phases'][0]['ops'] + 1}, first "
    message += torn
    if missed is not None:
        message += (
            f"; rank 1 also failed, verify_mismatch: close_to_open violated 1 of 1, "
            f"first {missed}"
        )
    assert (codes, record["error"]) == ([4, 4], _verify_mismatch(message, rank=1))


def _reader_judged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unit: str,
    final: list[int],
    log: list[Any],
    reread: dict[int, Any],
) -> list[tuple[str, int, int, str | None]]:
    """Judge `log` as reader 1 of `coord.replace` judges its phase reads after the
    window, each a file index and what the read got under `unit=file`, or what
    each read of tree 0 got under `unit=tree`, then its verify reread of each file
    or tree, which gets what `reread` holds for it, with `final` the last version
    of each, under `unit=tree` with `keep_versions` 0, on a mount that promises
    nothing, and return each check that `verdict.fold` makes of the findings: its
    property, checked reads, violations, and example."""
    scenario = coord.ReplaceScenario()
    scenario._reader, scenario._rank, scenario._root = "reader r1", 1, "/w"
    files = len(final)
    tree = unit == "tree"
    reads = [(0, got) for got in log] if tree else log
    if tree:
        scenario._trees = {0: list(log)}
    else:
        scenario._reads = list(log)
    scenario._judged = list(range(files))
    scenario._top = [
        max([0, *(g for j, g in reads if j == i and isinstance(g, int))])
        for i in range(files)
    ]
    scenario._seen = [-1] * files
    shape = {"unit": "tree", "tree_files": 2, "keep_versions": 0} if tree else {}
    params = coord.ReplaceParams.model_validate(
        {"replaces": max(final) or 1, "files": files, "file_size": 64, **shape}
    )
    ctx = RunContext(
        RankContext.resolve({}),
        LocalComm(),
        FakeClock(),
        lambda ns: None,
        tmp_path,
        "r",
    )
    scenario._checks = coord._ReadChecks.of(ctx, "replace")
    promises: frozenset[Property] = frozenset()
    scenario._judge_reads(params, promises)
    if tree:
        monkeypatch.setattr(
            coord,
            "_read_tree",
            lambda root, i, p, view, closes: (
                reread[i] if isinstance(reread[i], Fault) else coord.MixedTree(None)
            ),
        )
        monkeypatch.setattr(coord, "_tree_obs", lambda p, i, *rest: reread[i])
        scenario._reread_trees(ctx, params, final)
    else:
        monkeypatch.setattr(coord, "read_into_and_close", lambda path, view: (0, None))
        monkeypatch.setattr(coord, "_file_version", lambda p, i, *rest: reread[i])
        scenario._reread_files(ctx, params, final)
    held: Held = {}
    merge(held, 0, ctx.store.doc())
    checks = fold((), held, promises, None)
    return [(c.property, c.checked, c.violations, c.example) for c in checks]


_ESTALE_F0 = Fault("open", "ESTALE", "/w/f0")
_ESTALE_T0 = Fault("open", "ESTALE", "/w/t0.CURRENT")


@pytest.mark.parametrize(
    ("unit", "final", "log", "reread", "expected"),
    [
        pytest.param(
            "file",
            [3],
            [(0, 0), (0, 2), (0, 1), (0, 3)],
            {0: 3},
            [
                ("atomic_replace", 5, 1, "reader 1 /w/f0: version 1 after 2"),
                ("no_estale", 5, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="file-backwards",
        ),
        pytest.param(
            "file",
            [3],
            [(0, 0), (0, _ESTALE_F0), (0, 3)],
            {0: 3},
            [
                ("atomic_replace", 4, 0, None),
                (
                    "no_estale",
                    4,
                    1,
                    "reader 1 /w/f0: open of /w/f0 raised ESTALE on read 2",
                ),
                ("close_to_open", 1, 0, None),
            ],
            id="file-estale",
        ),
        pytest.param(
            "file",
            [3],
            [(0, 0), (0, Fault("open", "ENOENT", "/w/f0")), (0, 3)],
            {0: 3},
            [
                (
                    "atomic_replace",
                    4,
                    1,
                    "reader 1 /w/f0: open of /w/f0 raised ENOENT on read 2",
                ),
                ("no_estale", 4, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="file-enoent",
        ),
        pytest.param(
            "file",
            [3],
            [(0, 0), (0, Fault("read", "EIO", "/w/f0"))],
            {0: Fault("open", "EIO", "/w/f0")},
            [
                ("atomic_replace", 1, 0, None),
                ("no_estale", 1, 0, None),
                ("close_to_open", 0, 0, None),
            ],
            id="file-eio-judges-nothing",
        ),
        pytest.param(
            "file",
            [0],
            [(0, 0), (0, Fault("read", "EIO", "/w/f0")), (0, "digest mismatch")],
            {0: 0},
            [
                ("atomic_replace", 3, 1, "reader 1 /w/f0: digest mismatch on read 2"),
                ("no_estale", 3, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="file-eio-before-a-torn-read",
        ),
        pytest.param(
            "file",
            [0],
            [(0, 0), (0, Fault("read", "EIO", "/w/f0"))],
            {0: "digest mismatch"},
            [
                ("atomic_replace", 2, 1, "reader 1 /w/f0: digest mismatch on read 2"),
                ("no_estale", 2, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="file-eio-before-a-torn-reread",
        ),
        pytest.param(
            "file",
            [0, 0],
            [(0, coord.PRESENT), (1, coord.PRESENT), (0, coord.PRESENT)],
            {0: 0, 1: 0},
            [
                ("atomic_replace", 5, 0, None),
                ("no_estale", 5, 0, None),
                ("close_to_open", 2, 0, None),
            ],
            id="file-lookups-that-found-the-file",
        ),
        pytest.param(
            "file",
            [3, 3],
            [(0, 3), (1, 1)],
            {0: 3, 1: 3},
            [
                ("atomic_replace", 4, 0, None),
                ("no_estale", 4, 0, None),
                ("close_to_open", 2, 0, None),
            ],
            id="file-last-seen-on-reread",
        ),
        pytest.param(
            "file",
            [3, 3],
            [(0, 3), (1, 1)],
            {0: 3, 1: "long file"},
            [
                ("atomic_replace", 4, 1, "reader 1 /w/f1: long file on read 2"),
                ("no_estale", 4, 0, None),
                ("close_to_open", 2, 1, "reader 1 /w/f1: never saw version 3"),
            ],
            id="file-reread-torn",
        ),
        pytest.param(
            "file",
            [3],
            [(0, 0), (0, 0)],
            {0: 0},
            [
                ("atomic_replace", 3, 0, None),
                ("no_estale", 3, 0, None),
                ("close_to_open", 1, 1, "reader 1 /w/f0: never saw version 3"),
            ],
            id="file-reread-stale",
        ),
        pytest.param(
            "file",
            [1],
            [(0, 0)],
            {0: _ESTALE_F0},
            [
                ("atomic_replace", 2, 0, None),
                (
                    "no_estale",
                    2,
                    1,
                    "reader 1 /w/f0: open of /w/f0 raised ESTALE on read 2",
                ),
                ("close_to_open", 0, 0, None),
            ],
            id="file-reread-estale",
        ),
        pytest.param(
            "file",
            [3, 2],
            [(0, 3), (1, 2)],
            {0: 3, 1: 2},
            [
                ("atomic_replace", 4, 0, None),
                ("no_estale", 4, 0, None),
                ("close_to_open", 2, 0, None),
            ],
            id="file-writer-stopped-early",
        ),
        pytest.param(
            "file",
            [3],
            [(0, 1), (0, 3)],
            {0: 2},
            [
                ("atomic_replace", 3, 1, "reader 1 /w/f0: version 2 after 3"),
                ("no_estale", 3, 0, None),
                ("close_to_open", 1, 1, "reader 1 /w/f0: reread version 2, not 3"),
            ],
            id="file-reread-older-than-seen",
        ),
        pytest.param(
            "file",
            [3],
            [(0, 3)],
            {0: Fault("read", "EIO", "/w/f0")},
            [
                ("atomic_replace", 1, 0, None),
                ("no_estale", 1, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="file-reread-eio-after-the-last-version",
        ),
        pytest.param(
            "tree",
            [3],
            [
                1,
                2,
                coord.MixedTree(2),
                _retried(2),
                _ESTALE_T0,
                1,
            ],
            {0: 3},
            [
                (
                    "atomic_replace",
                    6,
                    2,
                    "reader 1 /w/t0.CURRENT: mixed versions on read 3",
                ),
                (
                    "no_estale",
                    6,
                    1,
                    (
                        "reader 1 /w/t0.CURRENT: open of /w/t0.CURRENT raised ESTALE on "
                        "read 5"
                    ),
                ),
                ("close_to_open", 1, 0, None),
            ],
            id="tree-swap",
        ),
        pytest.param(
            "tree",
            [0],
            [0, 0, _ESTALE_T0],
            {0: 0},
            [
                ("atomic_replace", 4, 0, None),
                (
                    "no_estale",
                    4,
                    1,
                    (
                        "reader 1 /w/t0.CURRENT: open of /w/t0.CURRENT raised ESTALE on "
                        "read 3"
                    ),
                ),
                ("close_to_open", 1, 0, None),
            ],
            id="tree-immutable",
        ),
        pytest.param(
            "tree",
            [2],
            [
                1,
                Fault("open", "ENOENT", "/w/t0.CURRENT"),
                Fault("read", "EIO", "/w/x"),
                2,
            ],
            {0: 2},
            [
                (
                    "atomic_replace",
                    4,
                    1,
                    (
                        "reader 1 /w/t0.CURRENT: open of /w/t0.CURRENT raised ENOENT on "
                        "read 2"
                    ),
                ),
                ("no_estale", 4, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="tree-missing-pointer-and-eio",
        ),
        pytest.param(
            "tree",
            [1],
            [1, Fault("read", "EIO", "/w/t0.v000001/f00000"), coord.MixedTree(1)],
            {0: 1},
            [
                (
                    "atomic_replace",
                    3,
                    1,
                    "reader 1 /w/t0.CURRENT: mixed versions on read 3",
                ),
                ("no_estale", 3, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="tree-eio-before-mixed",
        ),
        pytest.param(
            "tree",
            [1],
            [1, Fault("read", "EIO", "/w/t0.v000001/f00000")],
            {0: coord.MixedTree(1)},
            [
                (
                    "atomic_replace",
                    2,
                    1,
                    "reader 1 /w/t0.CURRENT: mixed versions on read 3",
                ),
                ("no_estale", 2, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="tree-eio-before-a-mixed-reread",
        ),
        pytest.param(
            "tree",
            [1],
            [
                _retried(0),
                1,
                Fault("read", "EIO", "/w/t0.v000001/f00000"),
            ],
            {0: coord.MixedTree(1)},
            [
                (
                    "atomic_replace",
                    2,
                    1,
                    "reader 1 /w/t0.CURRENT: mixed versions on read 4",
                ),
                ("no_estale", 2, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="tree-retry-and-eio-before-a-mixed-reread",
        ),
        pytest.param(
            "tree",
            [2],
            [1, 0],
            {0: 1},
            [
                ("atomic_replace", 3, 1, "reader 1 /w/t0.CURRENT: version 0 after 1"),
                ("no_estale", 3, 0, None),
                ("close_to_open", 1, 1, "reader 1 /w/t0.CURRENT: never saw version 2"),
            ],
            id="tree-regression",
        ),
        pytest.param(
            "tree",
            [2],
            [0, 1],
            {0: 2},
            [
                ("atomic_replace", 3, 0, None),
                ("no_estale", 3, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="tree-last-on-reread",
        ),
        pytest.param(
            "tree",
            [2],
            [0, 1],
            {0: coord.MixedTree(2)},
            [
                (
                    "atomic_replace",
                    3,
                    1,
                    "reader 1 /w/t0.CURRENT: mixed versions on read 3",
                ),
                ("no_estale", 3, 0, None),
                ("close_to_open", 1, 1, "reader 1 /w/t0.CURRENT: never saw version 2"),
            ],
            id="tree-reread-mixed",
        ),
        pytest.param(
            "tree",
            [3],
            [coord.MixedTree(3)],
            {0: 2},
            [
                (
                    "atomic_replace",
                    2,
                    2,
                    "reader 1 /w/t0.CURRENT: mixed versions on read 1",
                ),
                ("no_estale", 2, 0, None),
                ("close_to_open", 1, 1, "reader 1 /w/t0.CURRENT: never saw version 3"),
            ],
            id="tree-reread-older-than-a-mixed-read",
        ),
        pytest.param(
            "tree",
            [3],
            [coord.MixedTree(3), 2],
            {0: 3},
            [
                (
                    "atomic_replace",
                    3,
                    2,
                    "reader 1 /w/t0.CURRENT: mixed versions on read 1",
                ),
                ("no_estale", 3, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="tree-older-than-a-mixed-read",
        ),
        pytest.param(
            "tree",
            [3],
            [_cut_tree("ESTALE", 3)],
            {0: 2},
            [
                ("atomic_replace", 2, 1, "reader 1 /w/t0.CURRENT: version 2 after 3"),
                (
                    "no_estale",
                    2,
                    1,
                    (
                        "reader 1 /w/t0.CURRENT: open of /w/t0.v000003/f00000 raised "
                        "ESTALE on read 1"
                    ),
                ),
                ("close_to_open", 1, 1, "reader 1 /w/t0.CURRENT: never saw version 3"),
            ],
            id="tree-reread-older-than-a-cut-read",
        ),
        pytest.param(
            "tree",
            [5],
            [_retried(3)],
            {0: 2},
            [
                ("atomic_replace", 1, 1, "reader 1 /w/t0.CURRENT: version 2 after 3"),
                ("no_estale", 1, 0, None),
                ("close_to_open", 1, 1, "reader 1 /w/t0.CURRENT: never saw version 5"),
            ],
            id="tree-reread-older-than-a-retry",
        ),
        pytest.param(
            "tree",
            [2],
            [0, 1],
            {0: _ESTALE_T0},
            [
                ("atomic_replace", 3, 0, None),
                (
                    "no_estale",
                    3,
                    1,
                    (
                        "reader 1 /w/t0.CURRENT: open of /w/t0.CURRENT raised ESTALE on "
                        "read 3"
                    ),
                ),
                ("close_to_open", 0, 0, None),
            ],
            id="tree-reread-estale",
        ),
        pytest.param(
            "tree",
            [2],
            [0, 2],
            {0: Fault("read", "EIO", "/w/t0.v000002/f00")},
            [
                ("atomic_replace", 2, 0, None),
                ("no_estale", 2, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="tree-reread-eio-after-the-last-version",
        ),
        pytest.param(
            "tree",
            [2],
            [2],
            {0: 1},
            [
                ("atomic_replace", 2, 1, "reader 1 /w/t0.CURRENT: version 1 after 2"),
                ("no_estale", 2, 0, None),
                (
                    "close_to_open",
                    1,
                    1,
                    "reader 1 /w/t0.CURRENT: reread version 1, not 2",
                ),
            ],
            id="tree-reread-older-than-seen",
        ),
        pytest.param(
            "tree",
            [2],
            [2, coord.MixedTree(1)],
            {0: 2},
            [
                ("atomic_replace", 3, 1, "reader 1 /w/t0.CURRENT: version 1 after 2"),
                ("no_estale", 3, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="tree-older-pointer-mixed",
        ),
        pytest.param(
            "tree",
            [2],
            [2, _cut_tree("ESTALE", 1)],
            {0: 2},
            [
                ("atomic_replace", 3, 1, "reader 1 /w/t0.CURRENT: version 1 after 2"),
                (
                    "no_estale",
                    3,
                    1,
                    (
                        "reader 1 /w/t0.CURRENT: open of /w/t0.v000001/f00000 raised "
                        "ESTALE on read 2"
                    ),
                ),
                ("close_to_open", 1, 0, None),
            ],
            id="tree-older-pointer-estale",
        ),
        pytest.param(
            "tree",
            [2],
            [2, _cut_tree("ENOENT", 1)],
            {0: 2},
            [
                ("atomic_replace", 3, 1, "reader 1 /w/t0.CURRENT: version 1 after 2"),
                ("no_estale", 3, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="tree-older-pointer-enoent",
        ),
        pytest.param(
            "tree",
            [2],
            [2],
            {0: coord.MixedTree(1)},
            [
                ("atomic_replace", 2, 1, "reader 1 /w/t0.CURRENT: version 1 after 2"),
                ("no_estale", 2, 0, None),
                (
                    "close_to_open",
                    1,
                    1,
                    "reader 1 /w/t0.CURRENT: reread version 1, not 2",
                ),
            ],
            id="tree-reread-mixed-older-pointer",
        ),
        pytest.param(
            "tree",
            [2],
            [2],
            {0: coord.MixedTree(None)},
            [
                (
                    "atomic_replace",
                    2,
                    1,
                    "reader 1 /w/t0.CURRENT: mixed versions on read 2",
                ),
                ("no_estale", 2, 0, None),
                ("close_to_open", 1, 0, None),
            ],
            id="tree-reread-pointer-names-no-version",
        ),
    ],
)
def test_replace_reader_judges_its_reads_and_rereads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unit: str,
    final: list[int],
    log: list[Any],
    reread: dict[int, Any],
    expected: list[tuple[str, int, int, str | None]],
) -> None:
    """The reader judges each read of the phase and its reread of each file or
    tree, the reread as the last read. An ESTALE is a `no_estale` violation, and
    an ENOENT, a torn file, mixed versions, or a version below the highest that a
    read named before an `atomic_replace` violation, worded with the read's number
    among the file's judged reads, or among every read of the tree, a retry
    included, except an older version. A tree read or reread whose pointer named
    an older version than an earlier read's pointer, a mixed, cut, or retried
    read's included, is worded by that version whatever its files held, also
    when an ENOENT or an ESTALE cut it, and the ESTALE breaks `no_estale` too. A lookup that found the
    file holds, and a fault of another errno and a retry judge nothing.
    `close_to_open` judges each file or tree once: a violation when no read
    showed its last version or the reread names an older one, a tree reread
    whatever its files held, and no judgment when no read showed it and the
    reread of the file, or of the tree's pointer, met a fault other than
    ENOENT."""
    got = _reader_judged(tmp_path, monkeypatch, unit, final, log, reread)
    assert got == expected


def test_visibility_late_poll_survives_a_failed_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partner's poll that never sees a change, or whose seeing try starts at or
    past `timeout_s`, is a `visible_within_timeout` violation it records with
    each poll it judged, which no mount promises, so after the phase fails the
    record keeps the check of its 4 polls unpromised and the phase's error
    stands alone."""
    real = coord._visible
    monkeypatch.setattr(
        coord,
        "_visible",
        lambda d, met, poll, names: (
            names if "n2" in names else real(d, met, poll, names)
        ),
    )
    fail_after_phase(monkeypatch, coord.VisibilityScenario, "visibility")
    params = {"rounds": 4, "pairing": "same_node", "timeout_s": 0.05}
    timing = _polls_on_one_clock(monkeypatch)
    codes, record = run_ranks(
        "coord.visibility", tmp_path, params, 2, monkeypatch, **timing
    )
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4, 4],
        "io_error",
        "EIO planted after the phase",
    )
    options = ",".join(
        k if v == "" else f"{k}={v}"
        for k, v in posix.target_info(str(tmp_path)).mount_options.items()
    )
    assert (_witnessed(record), record["semantics"][0]["example"]) == (
        [("visible_within_timeout", False, 4, 1)],
        f"pair0/n2 not visible within 0.05 s, mount options {options}",
    )
