# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`workflow.tar`, `workflow.untar`, and `workflow.copy_tree` on a real temporary
directory: tree sizes sum exactly, a tar and untar round trip matches the manifest,
each event of a phase writes a fresh output and, under a cold policy, reads its own
copy of the input, named for the runner's drop before the phase, which teardown
removes, archives are byte-identical per seed, tree files are cut in order from the
seeded stream, setup fsyncs the files a cold phase reads, copies included, before it
closes them, through git for a repo, `source_dir` is reused or refused, also when
its files differ from its manifest, when its manifest lists one path twice, or
when the later events of a cold tar or copy phase would read copies on the
target, a changed or extra extracted file fails verify, and so does a first tar
archive with a changed, missing, or extra member or that does not read back, tree
copies count the payload bytes, a hardlink fork links every file, counts none,
and fails verify on a file that is not a link, a reflink copy
fails verify on an extent that is neither shared nor inline unless the filesystem
lacks FIEMAP, a copy the NFS server does not do skips, and so does one in a Python
without `os.copy_file_range`, an import under `pycache=tree` writes no bytecode, an
import child takes its module from `search_path` alone, never from the caller's
directory or `PYTHONPATH`, and gets only the environment PRISM builds, absent
path entries lead its `PYTHONPATH` and are each cached as a miss, an
`env_profile` environment is built, synced under cold, and compiled into the
bytecode prefix once per cold event, verify names a changed module or an op
that loaded stale bytecode and checks the shared trees on rank 0 alone, a
`PYTHONPATH` too long for Linux to start the child fails setup, a tree
benchmark records the durability its ops apply, null for git, every op of a tar,
untar, copy, or git checkout writes the bytes of one op again and the record bounds
the distinct data by them, a git clone of a two-file tree counts its payload, each
child phase records one child per op, and a
`workflow.conda` run on a fake conda removes its run directory and its package
cache, on the target or the node, passes verify on a clone that lacks nothing or
exactly what conda leaves out of a clone, and fails on any other difference. A child's pipe setup and output drain
fall inside its span, and a failed pipe setup leaves no descriptor open. git keeps a
caller's `GIT_` variables that reach a remote and drops the ones that name a repo,
so a caller's repo is left as it was. A storage error of one check of verify never
hides the mismatch that a later check finds, and a failed child reports wrong
data in files setup wrote ahead of its own error."""

import errno
import gzip
import hashlib
import json
import os
import platform
import py_compile
import re
import resource
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from pydantic import ValidationError
from support.checks import judged
from support.fakes import cut_scan, fail_scan, unqueued_clock, untyped_scan
from support.fds import held
from support.mounts import other_mount
from support.planted import run_ranks
from support.profiles import tiny_env_doc
from support.raises import (
    AFTER_PHASE,
    EMFILE_WORDS,
    LATER,
    fail_after_phase,
    fail_on_call,
    later_error,
    later_words,
)
from support.ranks import HANG_S, run_thread_ranks
from support.records import T0, make_phase, make_record
from support.syncs import git_flushes, needs_git_flushes, synced_writes
from support.workflow_runs import run, run_dir
from test_doc_links import ROOT

import prism_bench.runner
from prism_bench.dist.comm import TcpHubComm
from prism_bench.errors import ErrorKind, ScenarioError, UsageError
from prism_bench.record import CacheInfo
from prism_bench.runner import PrepareCache, run_job, validate_model
from prism_bench.scenarios import child, reposhape, workflow
from prism_bench.scenarios.base import PhaseSpec, RunContext, VerifyContext
from prism_bench.scenarios.workflow import (
    CopyTreeScenario,
    PythonImportParams,
    TarScenario,
    TreeManifest,
    UntarScenario,
    build_tree,
    cleanup_left,
    tree_sizes,
)
from prism_bench.stops import held_stops as hold
from prism_bench.storage.buffers import AlignedBuffer
from prism_bench.storage.cache import CachePolicy, Prepared
from prism_bench.storage.faults import (
    CutRead,
    Fault,
    read_and_close,
    read_whole_and_close,
)
from prism_bench.storage.posix import MOUNTINFO, mount_entry, walk_kept
from prism_bench.summary import build_summary
from prism_bench.toolchain import GIT_ENV

TEN_FILES = {"num_files": 10, "total_bytes": 10000, "size_distribution": "fixed"}
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
needs_copy_file_range = pytest.mark.skipif(
    not hasattr(os, "copy_file_range"), reason="no os.copy_file_range in this Python"
)


def blake2b(path: Path) -> str:
    return hashlib.blake2b(path.read_bytes()).hexdigest()


def test_tree_sizes_lognormal_sum_exact() -> None:
    sizes = tree_sizes(20000, 2147483648, "lognormal", 7)

    assert (sum(sizes), len(sizes)) == (2147483648, 20000)
    assert tree_sizes(20000, 2147483648, "lognormal", 7) == sizes
    assert tree_sizes(20000, 2147483648, "lognormal", 8) != sizes


@pytest.mark.parametrize(
    ("num_files", "total_bytes", "distribution", "expected"),
    [(3, 10, "fixed", [3, 3, 4]), (4, 1000, "lognormal", [209, 397, 330, 64])],
)
def test_tree_sizes_remainder_rule(
    num_files: int, total_bytes: int, distribution: Any, expected: list[int]
) -> None:
    assert tree_sizes(num_files, total_bytes, distribution, 7) == expected


def test_tar_untar_round_trip_fixed_tree(tmp_path: Path) -> None:
    params = {**TEN_FILES, "events": 1, "keep": True}
    # A group-writable umask gives tree modes 0775 and 0664, which the archive
    # must not carry.
    umask = os.umask(0o002)
    try:
        code, tarred = run(tmp_path, "workflow.tar", params)
    finally:
        os.umask(umask)

    [phase] = tarred["phases"]
    assert (code, phase["bytes"], phase["ops"]) == (0, 20480, 1)
    archive = run_dir(tmp_path, tarred) / "rank0" / "archive-0.tar"
    with tarfile.open(archive) as tar:
        names = tar.getnames()
        owners = {
            (m.type, m.mode, m.uid, m.gid, m.mtime, m.uname, m.gname) for m in tar
        }
    assert names == ["d0000"] + [f"d0000/f{k:08d}" for k in range(10)]
    assert owners == {
        (tarfile.DIRTYPE, 0o755, 0, 0, 0, "", ""),
        (tarfile.REGTYPE, 0o644, 0, 0, 0, "", ""),
    }

    code, untarred = run(tmp_path, "workflow.untar", params)

    [phase] = untarred["phases"]
    assert (code, phase["bytes"], phase["ops"]) == (0, 10000, 1)
    root = run_dir(tmp_path, untarred)
    manifest = json.loads((root / "src.manifest.json").read_text())
    extracted = root / "rank0" / "extract0"
    files = sorted(p for p in extracted.rglob("*") if p.is_file())
    assert [(str(p.relative_to(extracted)), blake2b(p)) for p in files] == [
        (f["path"], f["blake2b"]) for f in manifest["files"]
    ]
    assert len(files) == 10


def watch_inputs(monkeypatch: pytest.MonkeyPatch, scenario: str) -> list[str]:
    """Patch the call through which each op of `scenario` reads its input, and
    return the list that gets each op's input path, in op order."""
    seen: list[str] = []
    if scenario == "workflow.tar":
        write = workflow.write_archive

        def spy_write(root: str, fd: int, gz: bool) -> int:
            seen.append(root)
            return write(root, fd, gz)

        monkeypatch.setattr(workflow, "write_archive", spy_write)
    elif scenario == "workflow.untar":
        extract = workflow.extract_archive

        def spy_extract(archive: str, *args: Any) -> int:
            seen.append(archive)
            return extract(archive, *args)

        monkeypatch.setattr(workflow, "extract_archive", spy_extract)
    elif scenario == "workflow.copy_tree":
        copy = workflow.copy_tree

        def spy_copy(src: str, dst: str, *args: Any, **kwargs: Any) -> int:
            # Setup copies the tree too, into the run directory, not a rank's.
            if Path(dst).parent.name == "rank0":
                seen.append(src)
            return copy(src, dst, *args, **kwargs)

        monkeypatch.setattr(workflow, "copy_tree", spy_copy)
    else:
        run_child = child.run_child

        def spy_child(
            argv: list[str],
            env: Mapping[str, str],
            op: Any = None,
            stdin: bytes = b"",
            **kwargs: Any,
        ) -> child.ChildRun:
            # Only an op passes a span; setup's git children pass none.
            if op is not None and "clone" in argv:
                seen.append(argv[-2])
            elif op is not None and "status" in argv:
                seen.append(argv[argv.index("-C") + 1])
            elif op is not None:
                checkout = argv[argv.index("-C") + 1]
                gitdir = Path(checkout, ".git").read_text().removeprefix("gitdir: ")
                seen.append(str(Path(gitdir.strip()).parent.parent))
            return run_child(argv, env, op, stdin, **kwargs)

        monkeypatch.setattr(workflow, "run_child", spy_child)
    return seen


def named_paths(seen: list[str], pct: float) -> PrepareCache:
    """A `prepare_cache` that changes nothing, reports `pct` percent resident, and
    puts every path the runner passes it into `seen`."""

    def prepare(
        policy: CachePolicy,
        paths: Sequence[str],
        sizes: Sequence[int] | None,
    ) -> Prepared:
        seen.extend(paths)
        info = CacheInfo(
            policy=policy.value, drop_method="none", residency_before_pct=pct
        )
        return Prepared(info, [0] * len(paths))

    return prepare


TREES = ["src", "events/src1", "events/src2"]
REPOS = ["repo.git", "events/repo1.git", "events/repo2.git"]


@pytest.mark.parametrize(
    ("scenario", "extra", "inputs", "outputs"),
    [
        pytest.param(
            "workflow.tar",
            {},
            TREES,
            ["archive-0.tar", "archive-1.tar", "archive-2.tar"],
            id="tar",
        ),
        pytest.param(
            "workflow.untar",
            {},
            ["rank0/archive.tar", "rank0/archive1.tar", "rank0/archive2.tar"],
            ["extract0", "extract1", "extract2"],
            id="untar",
        ),
        pytest.param(
            "workflow.copy_tree",
            {},
            TREES,
            ["copy0", "copy1", "copy2"],
            id="copy_tree",
        ),
        pytest.param(
            "workflow.copy_tree",
            {"method": "hardlink"},
            TREES,
            ["copy0", "copy1", "copy2"],
            id="copy_tree_hardlink",
        ),
        pytest.param(
            "workflow.git_clone",
            {},
            REPOS,
            ["clone0", "clone1", "clone2"],
            id="git_clone",
            marks=[needs_git, pytest.mark.integration],
        ),
        pytest.param(
            "workflow.git_clone",
            {"mode": "worktree"},
            REPOS,
            ["wt-r0-0", "wt-r0-1", "wt-r0-2"],
            id="git_worktree",
            marks=[needs_git, pytest.mark.integration],
        ),
        pytest.param(
            "workflow.git_clone",
            {"mode": "status"},
            ["rank0/st0", "rank0/st1", "rank0/st2"],
            [],
            id="git_status",
            marks=[needs_git, pytest.mark.integration],
        ),
    ],
)
@pytest.mark.parametrize("cache", ["cold", "warm", "as-is"])
def test_cold_events_read_their_own_named_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    extra: dict[str, str],
    inputs: list[str],
    outputs: list[str],
    cache: str,
) -> None:
    """`events=3` runs three ops per rank into three fresh outputs. Under `cold` event
    i reads its own input, a copy setup made for each event after the first, and
    setup names every event's input for the runner's preparation before the phase.
    Under `warm` and `as-is` every event reads the first input, the only one named.
    Setup makes no copy that no event reads, and the copies share no inode, so no
    event reads pages another event cached. Its `git_clone`, `git_worktree`, and
    `git_status` cases run with the integration tests, since its `cold-git_clone`,
    `cold-git_status`, `cold-git_worktree`, `warm-git_clone`, and `as-is-git_clone`
    cases start git children and took 1.5 s or more in each of two local 2-CPU runs."""
    seen = watch_inputs(monkeypatch, scenario)
    named: list[str] = []
    params = {**TEN_FILES, "events": 3, "cache": cache, "keep": True, **extra}

    pct = 0.0 if cache == "cold" else 100.0

    code, record = run(tmp_path, scenario, params, named_paths(named, pct))

    root = run_dir(tmp_path, record)
    expected = inputs if cache == "cold" else inputs[:1] * 3
    [phase] = record["phases"]
    rank0 = sorted(os.listdir(root / "rank0"))
    kept = [Path(p).name for p in set(expected) if p.startswith("rank0/")]
    assert (code, phase["ops"], rank0) == (0, 3, sorted(kept + outputs))
    assert [str(Path(p).relative_to(root)) for p in seen] == expected
    events = root / "events"
    copies = sorted(os.listdir(events)) if events.exists() else []
    assert copies == sorted(Path(p).name for p in expected if p.startswith("events/"))

    def owner(path: str) -> str:
        rel = str(Path(path).relative_to(root))
        return next((i for i in expected if rel == i or rel.startswith(f"{i}/")), rel)

    assert sorted({owner(p) for p in named}) == sorted(set(expected))

    def inodes(inp: str) -> set[int]:
        path = root / inp
        files = (
            [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
        )
        return {p.stat().st_ino for p in files}

    per_input = [inodes(i) for i in sorted(set(expected))]
    assert len(set().union(*per_input)) == sum(map(len, per_input))


@pytest.mark.parametrize(
    "scenario",
    [
        "workflow.tar",
        "workflow.copy_tree",
        pytest.param("workflow.git_clone", marks=[needs_git, pytest.mark.integration]),
    ],
)
def test_teardown_removes_the_cold_event_copies(tmp_path: Path, scenario: str) -> None:
    """Its `workflow.git_clone` case starts git children and took 1.5 s or more in
    each of two local 2-CPU runs, so it runs with the integration tests."""
    params = {**TEN_FILES, "events": 2, "cache": "cold"}
    code, _ = run(tmp_path, scenario, params, named_paths([], 0.0))
    assert (code, os.listdir(tmp_path / "target")) == (0, [])


TREE = {f"src/d0000/f{k:08d}": 1000 for k in range(10)}
COPY1 = {f"events/src1/d0000/f{k:08d}": 1000 for k in range(10)}
COLD, AS_IS, WORKTREE = {"cache": "cold"}, {"cache": "as-is"}, {"mode": "worktree"}
STATUS_MODE = {"mode": "status"}
TWO = {"events": 2}
GIT_CLONE = "workflow.git_clone"


@pytest.mark.parametrize(
    ("scenario", "extra", "synced", "git_syncs"),
    [
        ("workflow.tar", COLD, TREE, 0),
        ("workflow.tar", {**COLD, **TWO}, TREE | COPY1, 0),
        ("workflow.copy_tree", {**COLD, **TWO}, TREE | COPY1, 0),
        ("workflow.tar", AS_IS, {}, 0),
        ("workflow.untar", AS_IS, {"rank0/archive.tar": 20480}, 0),
        (
            "workflow.untar",
            {**COLD, **TWO},
            TREE | {"rank0/archive.tar": 20480, "rank0/archive1.tar": 20480},
            0,
        ),
        pytest.param(
            GIT_CLONE,
            COLD,
            TREE,
            20,
            marks=[needs_git_flushes, pytest.mark.integration],
        ),
        pytest.param(
            GIT_CLONE,
            {**COLD, **TWO},
            TREE,
            40,
            marks=[needs_git_flushes, pytest.mark.integration],
        ),
        pytest.param(GIT_CLONE, AS_IS, {}, 4, marks=needs_git_flushes),
        pytest.param(
            GIT_CLONE, {**COLD, **WORKTREE}, TREE, 21, marks=needs_git_flushes
        ),
        pytest.param(GIT_CLONE, {**AS_IS, **WORKTREE}, {}, 4, marks=needs_git_flushes),
        pytest.param(
            GIT_CLONE,
            {**COLD, **STATUS_MODE},
            TREE,
            24,
            marks=[needs_git_flushes, pytest.mark.integration],
        ),
        pytest.param(
            GIT_CLONE, {**AS_IS, **STATUS_MODE}, {}, 4, marks=needs_git_flushes
        ),
    ],
    ids=[
        "tar-cold",
        "tar-cold-2-events",
        "copy-tree-cold-2-events",
        "tar-as-is",
        "untar-as-is",
        "untar-cold-2-events",
        "git-clone-cold",
        "git-clone-cold-2-events",
        "git-clone-as-is",
        "git-worktree-cold",
        "git-worktree-as-is",
        "git-status-cold",
        "git-status-as-is",
    ],
)
def test_setup_syncs_what_a_cold_phase_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    extra: dict[str, str],
    synced: dict[str, int],
    git_syncs: int,
) -> None:
    """Setup fsyncs the untar archive, and under `cold` the tree it builds and what
    git can sync of the repo it commits, in the writer before close, so the cold
    drop can evict them, and so each copy it makes for a later event, and under
    `mode=status` each clone and its refreshed index. git syncs packs under any
    policy. Its `git-clone-cold-2-events`, `git-clone-cold`, and `git-status-cold`
    cases start git children and took 1.5 s or more in each of two local 2-CPU runs,
    so they run with the integration tests."""
    under = synced_writes(monkeypatch)
    flushes = git_flushes(monkeypatch, tmp_path / "trace2")
    params = {**TEN_FILES, "events": 1, "keep": True, **extra}
    code, record = run(tmp_path, scenario, params)
    synced_now = (code, under(run_dir(tmp_path, record)), flushes())
    assert synced_now == (0, synced, git_syncs)


# A gzip header with no name, mtime 0, level 9, and OS unknown (RFC 1952, 2.3).
GZIP_HEADER = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff"


@pytest.mark.parametrize(
    ("compression", "header"), [("none", b"d0000"), ("gz", GZIP_HEADER)]
)
def test_tar_byte_identical_per_seed(
    tmp_path: Path, compression: str, header: bytes
) -> None:
    def archive(seed: int) -> Path:
        params = {**TEN_FILES, "files_per_dir": 4, "seed": seed, "events": 1}
        params |= {"keep": True, "compression": compression}
        code, record = run(tmp_path, "workflow.tar", params)
        assert code == 0
        [path] = (run_dir(tmp_path, record) / "rank0").iterdir()
        return path

    first, again, other = archive(7), archive(7), archive(8)
    with tarfile.open(first) as tar:
        names = tar.getnames()

    assert first.read_bytes() == again.read_bytes()
    assert other.read_bytes() != first.read_bytes()
    assert first.read_bytes().startswith(header)
    assert names == [
        name
        for d in range(3)
        for name in [f"d{d:04d}"]
        + [f"d{d:04d}/f{k:08d}" for k in range(4 * d, min(4 * d + 4, 10))]
    ]


def test_build_tree_cuts_files_from_seeded_stream(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    build_tree(str(root), [600000, 0, 600000], 2, 5)
    stream = AlignedBuffer(1200000)
    stream.fill_seeded(5, 0)

    files = [
        root / "d0000/f00000000",
        root / "d0000/f00000001",
        root / "d0001/f00000002",
    ]
    assert b"".join(p.read_bytes() for p in files) == bytes(stream.view)
    manifest = json.loads((tmp_path / "tree.manifest.json").read_text())
    assert (manifest["seed"], manifest["files_per_dir"]) == (5, 2)
    assert [(f["path"], f["size"], f["blake2b"]) for f in manifest["files"]] == [
        (str(p.relative_to(root)), p.stat().st_size, blake2b(p)) for p in files
    ]


def test_source_dir_built_reused_and_refused(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    params = {**TEN_FILES, "source_dir": str(tree), "events": 1}
    code, _ = run(tmp_path, "workflow.tar", params)
    manifest = (tmp_path / "tree.manifest.json").read_bytes()
    inode = (tree / "d0000" / "f00000000").stat().st_ino

    assert code == 0
    assert list((tmp_path / "target").iterdir()) == []

    code, _ = run(tmp_path, "workflow.untar", params)

    assert code == 0
    assert (tree / "d0000" / "f00000000").stat().st_ino == inode

    code, record = run(tmp_path, "workflow.tar", {**params, "seed": 1})

    assert (code, record["status"], record["error"]["kind"]) == (
        2,
        "failed",
        "validation",
    )
    assert (tmp_path / "tree.manifest.json").read_bytes() == manifest
    assert sorted(p.name for p in (tree / "d0000").iterdir()) == [
        f"f{k:08d}" for k in range(10)
    ]

    bare = tmp_path / "bare"
    bare.mkdir()
    code, record = run(tmp_path, "workflow.untar", {**params, "source_dir": str(bare)})

    assert (code, record["error"]["kind"]) == (2, "validation")
    assert "has no manifest" in record["error"]["message"]
    assert list(bare.iterdir()) == []


@pytest.mark.parametrize("scenario", ["workflow.tar", "workflow.copy_tree"])
def test_cold_events_refuse_source_dir(tmp_path: Path, scenario: str) -> None:
    """Cold tar and copy_tree events after the first read copies on the target, so
    with `source_dir` one phase would mix two filesystems: refused before setup."""
    tree = tmp_path / "tree"
    params = {**TEN_FILES, "source_dir": str(tree), "cache": "cold", "events": 2}

    with pytest.raises(UsageError, match=f"source_dir {tree} with cache=cold") as err:
        run(tmp_path, scenario, params, named_paths([], 0.0))

    assert (err.value.kind, tree.exists()) == (ErrorKind.VALIDATION, False)


@pytest.mark.parametrize(
    ("scenario", "cache", "events"),
    [
        ("workflow.tar", "cold", 1),
        ("workflow.tar", "warm", 2),
        ("workflow.untar", "cold", 2),
    ],
)
def test_source_dir_runs_when_every_event_reads_one_place(
    tmp_path: Path, scenario: str, cache: str, events: int
) -> None:
    """One cold event, warm events, and untar's archives in the run directory leave
    every event of the phase reading from one filesystem."""
    tree = tmp_path / "tree"
    params = {**TEN_FILES, "source_dir": str(tree), "cache": cache, "events": events}
    pct = 0.0 if cache == "cold" else 100.0

    code, record = run(tmp_path, scenario, params, named_paths([], pct))

    assert (code, record["phases"][0]["ops"]) == (0, events)


def test_tree_manifest_refuses_a_path_listed_twice() -> None:
    entry = {"path": "d0000/f00000000", "size": 1000, "blake2b": "00"}
    doc = json.dumps({"seed": 0, "files_per_dir": 1000, "files": [entry, entry]})

    with pytest.raises(
        ValidationError, match="the manifest lists d0000/f00000000 twice"
    ):
        TreeManifest.model_validate_json(doc)


@pytest.mark.parametrize(
    "scenario",
    [
        "workflow.tar",
        "workflow.untar",
        "workflow.copy_tree",
        pytest.param("workflow.git_clone", marks=needs_git),
    ],
)
def test_source_dir_refuses_a_path_listed_twice(tmp_path: Path, scenario: str) -> None:
    """A manifest that lists file 0 in place of file 1, beside a tree without file
    1, names the tree's paths as a set, but every byte sum and hash of the list
    would take file 0 twice, so setup fails before it writes a file in the run
    directory, which `keep` leaves in place."""
    tree = tmp_path / "tree"
    build_tree(str(tree), tree_sizes(10, 10000, "fixed", 0), 1000, 0)
    path = tmp_path / "tree.manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"][1] = manifest["files"][0]
    path.write_text(json.dumps(manifest))
    (tree / "d0000" / "f00000001").unlink()

    params = {**TEN_FILES, "source_dir": str(tree), "events": 1, "cache": "as-is"}
    code, record = run(tmp_path, scenario, {**params, "keep": True})

    assert (code, record["status"], record["error"]["kind"]) == (
        2,
        "failed",
        "validation",
    )
    assert "the manifest lists d0000/f00000000 twice" in record["error"]["message"]
    assert [
        n for _, _, names in os.walk(run_dir(tmp_path, record)) for n in names
    ] == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("add", "tree/d0000/extra.bin is not in the tree manifest"),
        ("remove", "tree/d0000/f00000003 is missing, the tree manifest"),
    ],
)
def test_git_clone_refuses_source_dir_unlike_its_manifest(
    tmp_path: Path, change: str, message: str
) -> None:
    tree = tmp_path / "tree"
    build_tree(str(tree), tree_sizes(10, 10000, "fixed", 0), 1000, 0)
    if change == "add":
        (tree / "d0000" / "extra.bin").write_bytes(bytes(2**20))
    else:
        (tree / "d0000" / "f00000003").unlink()

    params = {**TEN_FILES, "source_dir": str(tree), "events": 1, "keep": True}
    code, record = run(tmp_path, "workflow.git_clone", params)

    assert (code, record["status"], record["error"]["kind"]) == (
        2,
        "failed",
        "validation",
    )
    assert message in record["error"]["message"]
    assert not (run_dir(tmp_path, record) / "repo.git").exists()


@needs_git
def test_source_dir_scan_error_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tree directory that the manifest check cannot list fails the run with its
    storage error, not a `validation` error naming its files as missing."""
    tree = tmp_path / "tree"
    build_tree(str(tree), tree_sizes(10, 10000, "fixed", 0), 1000, 0)
    fail_scan(monkeypatch, "d0000")

    params = {**TEN_FILES, "source_dir": str(tree), "events": 1}
    code, record = run(tmp_path, "workflow.git_clone", params)

    assert (code, record["error"]) == (
        4,
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] planted scan failure: '{tree}/d0000'",
            "rank": 0,
            "capability": None,
        },
    )


@needs_git
def test_git_repo_scan_error_fails_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repository that setup cannot list while it names the files a phase reads
    for the cache policy fails the run, not a shorter list."""
    fired = fail_scan(monkeypatch, "repo.git", None)

    code, record = run(tmp_path, "workflow.git_clone", {**TEN_FILES, "events": 1})

    assert (code, record["error"]) == (
        4,
        {
            "kind": "io_error",
            "message": f"listdir of {fired[0]} raised EIO",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("planted", "message"),
    [
        pytest.param(
            "d0000/f00000003",
            "d0000/f00000003 differs from the tree manifest (blake2b)",
        ),
        pytest.param("d0000/extra", "d0000/extra is not in the tree manifest"),
        pytest.param(".git", ".git is not in the tree manifest"),
    ],
    ids=["changed", "extra", "extra-git"],
)
def test_untar_verify_mismatch_names_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, planted: str, message: str
) -> None:
    run_phase = UntarScenario.run_phase

    def run_then_change(self: UntarScenario, *args: Any) -> None:
        run_phase(self, *args)
        ctx = next(a for a in args if isinstance(a, RunContext))
        changed = Path(ctx.target, "prism-workflow", ctx.run_id, "rank0", "extract0")
        (changed / planted).write_bytes(b"x" * 1000)

    monkeypatch.setattr(UntarScenario, "run_phase", run_then_change)
    code, record = run(tmp_path, "workflow.untar", {**TEN_FILES, "events": 1})

    assert (code, record["status"], record["error"]["kind"]) == (
        4,
        "failed",
        "verify_mismatch",
    )
    assert record["error"]["message"].endswith(f"/rank0/extract0/{message}")
    assert list((tmp_path / "target").iterdir()) == []


@pytest.mark.parametrize(
    ("scenario", "output", "extra"),
    [
        pytest.param("workflow.tar", "archive-1.tar", {}, id="tar"),
        pytest.param("workflow.untar", "extract1/d0000/f00000003", {}, id="untar"),
        pytest.param("workflow.copy_tree", "copy1/d0000/f00000003", {}, id="copy"),
        pytest.param(
            "workflow.copy_tree",
            "copy1/d0000/f00000003",
            {"method": "hardlink"},
            id="hardlink",
        ),
        pytest.param(
            "workflow.git_clone",
            "clone1/d0000/f00000003",
            {},
            id="git",
            marks=needs_git,
        ),
    ],
)
def test_verify_checks_every_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    output: str,
    extra: Mapping[str, Any],
) -> None:
    # The second op's output is damaged after the phase, so only a verify that
    # checks more than the first output fails the run. A hard link is replaced by
    # a damaged plain file, the source left whole.
    owner: type[Any] = {
        "workflow.tar": TarScenario,
        "workflow.untar": UntarScenario,
        "workflow.copy_tree": workflow.CopyTreeScenario,
        "workflow.git_clone": workflow.GitCloneScenario,
    }[scenario]
    run_phase = owner.run_phase

    def run_then_damage(self: Any, *args: Any) -> None:
        run_phase(self, *args)
        ctx = next(a for a in args if isinstance(a, RunContext))
        path = Path(ctx.target, "prism-workflow", ctx.run_id, "rank0", output)
        data = path.read_bytes()
        path.unlink()
        path.write_bytes(b"x" * len(data))

    monkeypatch.setattr(owner, "run_phase", run_then_damage)
    params = {**TEN_FILES, "events": 2, **extra}
    code, record = run(tmp_path, scenario, params)

    assert (code, record["error"]["kind"]) == (4, "verify_mismatch")
    assert f"/rank0/{output.split('/')[0]}" in record["error"]["message"]


def fail_verify_read(monkeypatch: pytest.MonkeyPatch, suffix: str) -> None:
    """Make verify's read of the file whose path ends in `suffix`, by
    `verify_tree` or by the index check of `mode=status`, fail with EIO."""
    for name in ("read_digest_and_close", "read_whole_and_close"):
        real = getattr(workflow, name)

        def read(
            path: str | Path,
            real: Callable[[str | Path], tuple[Any, Fault | None]] = real,
        ) -> tuple[Any, Fault | None]:
            if str(path).endswith(suffix):
                return Fault("read", "EIO", str(path)), None
            return real(path)

        monkeypatch.setattr(workflow, name, read)


def overwrite(path: Path) -> None:
    """Put a plain file of as many `x` bytes in the place of `path`."""
    size = path.stat().st_size
    path.unlink()
    path.write_bytes(b"x" * size)


def unlink_copy(path: Path) -> None:
    """Put a plain copy of the same bytes in the place of `path`."""
    data = path.read_bytes()
    path.unlink()
    path.write_bytes(data)


def differs(out: str) -> str:
    return (
        f"{{run}}/rank0/{out}/d0000/f00000003 differs from the tree manifest (blake2b)"
    )


@pytest.mark.parametrize(
    ("scenario", "extra", "damage", "found", "unread", "checked"),
    [
        pytest.param(
            "workflow.untar",
            {},
            overwrite,
            differs("extract1"),
            "extract0/d0000/f00000001",
            "1 of 1 archives, 19 of 20 files",
            id="untar",
        ),
        pytest.param(
            "workflow.copy_tree",
            {},
            overwrite,
            differs("copy1"),
            "copy0/d0000/f00000001",
            "19 of 20 files",
            id="copy",
        ),
        pytest.param(
            "workflow.copy_tree",
            {"method": "hardlink"},
            unlink_copy,
            "{run}/rank0/copy1/d0000/f00000003 is not a hard link of "
            "{run}/src/d0000/f00000003",
            "copy0/d0000/f00000001",
            "19 of 20 files",
            id="hardlink",
        ),
        pytest.param(
            GIT_CLONE,
            {},
            overwrite,
            differs("clone1"),
            "clone0/d0000/f00000001",
            "{read} of {total} files",
            id="git",
            marks=[needs_git, pytest.mark.integration],
        ),
        # One worktree: the index check, which runs first, meets the EIO, and
        # the tree check of the worktree finds the damage.
        pytest.param(
            GIT_CLONE,
            STATUS_MODE,
            overwrite,
            differs("st0"),
            "st0/.git/index",
            "{read} of {total} files",
            id="git-status",
            marks=[needs_git, pytest.mark.integration],
        ),
    ],
)
def test_verify_storage_error_keeps_a_later_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    extra: Mapping[str, Any],
    damage: Callable[[Path], None],
    found: str,
    unread: str,
    checked: str,
) -> None:
    """A verify read that fails with EIO in the first check leaves verify to run
    the later one, whose damage, done after the phase, fails the run as
    `verify_mismatch`, with the storage error of the first check joined after it,
    counted among every file that the rank's verify checked. Its `git-status` and
    `git` cases start git children and took 1.5 s or more in each of two local 2-CPU
    runs, so they run with the integration tests."""
    owner: type[Any] = {
        "workflow.untar": UntarScenario,
        "workflow.copy_tree": CopyTreeScenario,
        GIT_CLONE: workflow.GitCloneScenario,
    }[scenario]
    run_phase = owner.run_phase
    damaged = found.split()[0].removeprefix("{run}/rank0/")

    def run_then_damage(self: Any, *args: Any) -> None:
        run_phase(self, *args)
        ctx = next(a for a in args if isinstance(a, RunContext))
        damage(Path(ctx.target, "prism-workflow", ctx.run_id, "rank0", damaged))

    monkeypatch.setattr(owner, "run_phase", run_then_damage)
    fail_verify_read(monkeypatch, f"/rank0/{unread}")

    total = 0
    if scenario == GIT_CLONE:
        setup = workflow.GitCloneScenario.setup

        def count_git(
            self: workflow.GitCloneScenario, ctx: RunContext, params: workflow.GitParams
        ) -> None:
            nonlocal total
            setup(self, ctx, params)
            if params.mode == "status":
                git = Path(self._worktrees[0], ".git")
                total = params.num_files + sum(
                    path.is_file() for path in git.rglob("*")
                )
            else:
                objects = Path(self._repos[0], "objects")
                copies = 1 + sum(path.is_file() for path in objects.rglob("*"))
                total = params.events * (params.num_files + copies)

        monkeypatch.setattr(workflow.GitCloneScenario, "setup", count_git)

    code, record = run(tmp_path, scenario, {**TEN_FILES, "events": 2, **extra})

    root = run_dir(tmp_path, record)
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        "verify_mismatch",
        (
            f"{found.format(run=root)}; verify faults: read EIO 1, first verify: "
            f"read of {root}/rank0/{unread} raised EIO; "
            f"{checked.format(read=total - 1, total=total)} checked"
        ),
    )


# The plain archive of TEN_FILES: one directory header, then per file a header and
# 1000 bytes padded to 1024, so the end-of-archive blocks start at byte 15872.
END = 512 + 10 * 1536
GZ = {"compression": "gz"}


def reserved_deflate_block(archive: bytes) -> bytes:
    """Re-encode the gzip `archive` as a gzip header, its first 10 KiB of tar
    deflated and flushed to a byte boundary, then a final block of the reserved
    type and the rest of the tar. Inflate rejects that block (RFC 1951, 3.2.3)
    whatever the compressor, after tarfile has opened the stream."""
    tar = gzip.decompress(archive)
    deflate = zlib.compressobj(9, zlib.DEFLATED, -15)
    head = deflate.compress(tar[:10240]) + deflate.flush(zlib.Z_FULL_FLUSH)
    # RFC 1952, 2.3: magic, deflate, no flags, no mtime. 0x07 is BFINAL=1, BTYPE=11.
    header = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"
    return header + head + b"\x07" + tar[10240:]


@pytest.mark.parametrize(
    ("extra", "damage", "message"),
    [
        pytest.param(
            {},
            lambda b: b[:1024] + bytes([b[1024] ^ 1]) + b[1025:],
            "archive-0.tar member d0000/f00000000 differs from the tree manifest",
            id="changed",
        ),
        pytest.param(
            {},
            lambda b: b[: END - 1536] + b[END:],
            "archive-0.tar lacks d0000/f00000009, the tree manifest lists it",
            id="missing",
        ),
        pytest.param(
            {},
            lambda b: b[:END] + tarfile.TarInfo("d0000/extra").tobuf() + b[END:],
            "archive-0.tar holds an extra d0000/extra",
            id="extra",
        ),
        pytest.param(
            {},
            lambda b: b[: len(b) // 2],
            "archive-0.tar does not read back as a tar archive",
            id="truncated",
        ),
        pytest.param(
            GZ,
            lambda b: b[: len(b) // 2],
            "archive-0.tar.gz does not read back as a tar archive",
            id="gz-truncated",
        ),
        # Gzip checks its 8-byte CRC and length trailer only at end of stream,
        # which lies past the end-of-archive blocks.
        pytest.param(
            GZ,
            lambda b: b[:-8] + bytes([b[-8] ^ 1]) + b[-7:],
            "archive-0.tar.gz does not read back as a tar archive",
            id="gz-bad-crc",
        ),
        pytest.param(
            GZ,
            lambda b: b[:-8],
            "archive-0.tar.gz does not read back as a tar archive",
            id="gz-cut-trailer",
        ),
        # One 20000-byte file puts the bad block in member data, whose zlib.error
        # tarfile passes through. From a header read, TarFile.next turns it into a
        # ReadError (CPython Lib/tarfile.py).
        pytest.param(
            {**GZ, "num_files": 1, "total_bytes": 20000},
            reserved_deflate_block,
            "archive-0.tar.gz does not read back as a tar archive",
            id="gz-bad-deflate",
        ),
    ],
)
def test_tar_verify_reads_the_first_archive_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: Mapping[str, Any],
    damage: Callable[[bytes], bytes],
    message: str,
) -> None:
    run_phase = TarScenario.run_phase

    def run_then_damage(self: TarScenario, *args: Any) -> None:
        run_phase(self, *args)
        ctx = next(a for a in args if isinstance(a, RunContext))
        rank0 = Path(ctx.target, "prism-workflow", ctx.run_id, "rank0")
        [archive] = rank0.glob("archive-0.*")
        archive.write_bytes(damage(archive.read_bytes()))

    monkeypatch.setattr(TarScenario, "run_phase", run_then_damage)
    params = {**TEN_FILES, "events": 2, **extra}
    code, record = run(tmp_path, "workflow.tar", params)

    assert (code, record["status"], record["error"]["kind"]) == (
        4,
        "failed",
        "verify_mismatch",
    )
    assert f"/rank0/{message}" in record["error"]["message"]


@pytest.mark.parametrize(
    "method", ["copy", pytest.param("copy_file_range", marks=needs_copy_file_range)]
)
def test_copy_tree_bytes(tmp_path: Path, method: str) -> None:
    params = {**TEN_FILES, "events": 2, "keep": True, "method": method}
    code, record = run(tmp_path, "workflow.copy_tree", params)

    [phase] = record["phases"]
    assert (code, phase["kind"], phase["ops"], phase["bytes"]) == (
        0,
        "measured",
        2,
        20000,
    )
    root = run_dir(tmp_path, record)
    manifest = json.loads((root / "src.manifest.json").read_text())
    copied = root / "rank0" / "copy1"
    files = sorted(p for p in copied.rglob("*") if p.is_file())
    assert len(files) == 10
    assert [(str(p.relative_to(copied)), blake2b(p)) for p in files] == [
        (f["path"], f["blake2b"]) for f in manifest["files"]
    ]


def unlink_copy0_file(ctx: RunContext) -> None:
    """Replace `copy0/d0000/f00000003` with a plain copy of its bytes."""
    path = Path(ctx.target, "prism-workflow", ctx.run_id, "rank0", "copy0")
    path /= "d0000/f00000003"
    data = path.read_bytes()
    path.unlink()
    path.write_bytes(data)


def plant_before_verify(
    monkeypatch: pytest.MonkeyPatch, fault: Callable[[RunContext], None] | None
) -> None:
    verify = CopyTreeScenario.verify

    def fault_then_verify(self: CopyTreeScenario, ctx: RunContext, params: Any) -> None:
        if fault is not None:
            fault(ctx)
        verify(self, ctx, params)

    monkeypatch.setattr(CopyTreeScenario, "verify", fault_then_verify)


@pytest.mark.parametrize(
    ("fault", "code"),
    [pytest.param(None, 0, id="ok"), pytest.param(unlink_copy0_file, 4, id="broken")],
)
def test_copy_tree_hardlink(
    fault: Callable[[RunContext], None] | None,
    code: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plant_before_verify(monkeypatch, fault)
    params = {**TEN_FILES, "events": 2, "keep": True, "method": "hardlink"}
    got, record = run(tmp_path, "workflow.copy_tree", params)

    assert got == code
    assert [(p["name"], p["ops"], p["bytes"]) for p in record["phases"]] == [
        ("copy", 2, 0)
    ]
    copy0 = run_dir(tmp_path, record) / "rank0" / "copy0"
    if fault is None:
        links = [p.stat().st_nlink for p in copy0.rglob("*") if p.is_file()]
        # The source and two copies.
        assert links == [3] * 10
    else:
        assert record["error"]["kind"] == "verify_mismatch"
        assert record["error"]["message"].startswith(
            f"{copy0}/d0000/f00000003 is not a hard link of "
        )


def no_fiemap(fd: int) -> bool:
    raise OSError(errno.EOPNOTSUPP, "FIEMAP not supported")


# The 8 KiB files sit in extents. btrfs stores the 1000-byte files inline and copies
# them on clone, so verify skips them. A filesystem without reflink skips the test.
@pytest.mark.parametrize(
    ("total_bytes", "fault", "fiemap", "code"),
    [
        pytest.param(81920, None, workflow._unshared_extent, 0, id="ok"),
        pytest.param(10000, None, workflow._unshared_extent, 0, id="inline"),
        pytest.param(
            81920, unlink_copy0_file, workflow._unshared_extent, 4, id="unshared"
        ),
        pytest.param(81920, unlink_copy0_file, no_fiemap, 0, id="no-fiemap"),
    ],
)
def test_copy_tree_reflink(
    total_bytes: int,
    fault: Callable[[RunContext], None] | None,
    fiemap: Callable[[int], bool],
    code: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plant_before_verify(monkeypatch, fault)
    monkeypatch.setattr(workflow, "_unshared_extent", fiemap)
    params = {**TEN_FILES, "total_bytes": total_bytes, "method": "reflink"}
    got, record = run(tmp_path, "workflow.copy_tree", params)

    if got == 3 and record["error"]["kind"] == "missing_dependency":
        pytest.skip(record["error"]["message"])
    assert got == code
    if code == 4:
        copy0 = run_dir(tmp_path, record) / "rank0" / "copy0"
        assert record["error"]["kind"] == "verify_mismatch"
        assert record["error"]["message"] == (
            f"{copy0}/d0000/f00000003 has an extent it does not share with the "
            "source (FIEMAP)"
        )


@needs_copy_file_range
def test_copy_file_range_without_offload_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An NFS mount whose counters show no COPY op, as when the server lacks COPY.
    monkeypatch.setattr(workflow, "read_nfs_ops", lambda path: {})
    params = {**TEN_FILES, "method": "copy_file_range"}
    code, record = run(tmp_path, "workflow.copy_tree", params)

    assert (code, record["status"], record["error"]) == (
        3,
        "skipped",
        {
            "kind": "missing_dependency",
            "message": "server-side copy not offloaded",
            "rank": 0,
            "capability": "copy_offload",
        },
    )
    assert list((tmp_path / "target").iterdir()) == []


NO_COPY_FILE_RANGE = "copy_file_range is not in this Python build (os.copy_file_range)"


# On NFS rank 0 runs the offload probe, which copies with the call.
@pytest.mark.parametrize("nfs", [False, True], ids=["local", "nfs"])
def test_copy_file_range_missing_from_python(
    nfs: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Python built without `os.copy_file_range` skips a `copy_file_range` run in
    setup, with exit 3 and kind `missing_dependency`, before any phase."""
    monkeypatch.delattr(os, "copy_file_range", raising=False)
    if nfs:
        monkeypatch.setattr(workflow, "read_nfs_ops", lambda path: {})
    params = {**TEN_FILES, "method": "copy_file_range"}

    code, record = run(tmp_path, "workflow.copy_tree", params)

    assert (code, record["status"], record["phases"], record["error"]) == (
        3,
        "skipped",
        [],
        {
            "kind": "missing_dependency",
            "message": NO_COPY_FILE_RANGE,
            "rank": 0,
            "capability": "copy_file_range",
        },
    )


def test_untar_without_tarfile_data_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Python whose `tarfile` lacks the `data` filter, as CPython before 3.10.12
    and 3.11.4, skips a `workflow.untar` run in setup, with exit 3 and kind
    `missing_dependency` naming the floor, before any phase."""
    monkeypatch.delattr(tarfile, "data_filter")
    monkeypatch.setattr(platform, "python_version", lambda: "3.10.11")

    code, record = run(tmp_path, "workflow.untar", TEN_FILES)

    message = (
        "tarfile has no data extraction filter in Python 3.10.11; "
        "use Python 3.10.12, 3.11.4, or later (PEP 706)"
    )
    assert (code, record["status"], record["phases"], record["error"]) == (
        3,
        "skipped",
        [],
        {
            "kind": "missing_dependency",
            "message": message,
            "rank": 0,
            "capability": None,
        },
    )
    assert list((tmp_path / "target").iterdir()) == []


@needs_copy_file_range
def test_copy_file_range_missing_on_one_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each rank checks its own Python after the setup barrier, so a rank 1 without
    `os.copy_file_range` ends both ranks with exit 3 and its error."""
    load_manifest = workflow.load_manifest
    rank0: list[threading.Thread] = []

    def note_rank0(*args: Any) -> Any:
        # Rank 0 loads the manifest before its probe, while rank 1 waits at the
        # setup barrier.
        rank0[:] = rank0 or [threading.current_thread()]
        return load_manifest(*args)

    class OsOfRank0:
        def __getattr__(self, name: str) -> Any:
            if name == "copy_file_range" and threading.current_thread() not in rank0:
                raise AttributeError(name)
            return getattr(os, name)

    monkeypatch.setattr(workflow, "load_manifest", note_rank0)
    monkeypatch.setattr(workflow, "os", OsOfRank0())
    params = {**TEN_FILES, "method": "copy_file_range"}

    codes, record = run_ranks("workflow.copy_tree", tmp_path, params, 2, monkeypatch)

    assert (codes, record["error"]) == (
        [3, 3],
        {
            "kind": "missing_dependency",
            "message": NO_COPY_FILE_RANGE,
            "rank": 1,
            "capability": "copy_file_range",
        },
    )


def test_python_import_tree(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "prism_tree_probe.py").write_text("VALUE = 1\n")
    params = {
        "pycache": "tree",
        "events": 2,
        "keep": True,
        "module": "prism_tree_probe",
        "search_path": str(lib),
    }

    code, record = run(tmp_path, "workflow.python_import", params)

    assert code == 0, record["error"]
    assert [
        (p["name"], p["ops"], p["bytes"], p["child"]["exit_codes"])
        for p in record["phases"]
    ] == [("import", 2, 0, {"0": 2})]
    assert not (run_dir(tmp_path, record) / "pycache").exists()
    assert not (lib / "__pycache__").exists()


def shadow_module(directory: Path, marker: Path, tag: str) -> None:
    """Write `prism_shadow.py` into the new directory `directory`, a module whose
    import appends `tag` to `marker`."""
    directory.mkdir()
    (directory / "prism_shadow.py").write_text(
        f"with open({str(marker)!r}, 'a') as f:\n    print({tag!r}, file=f)\n"
    )


def test_python_import_ignores_a_shadow_module_in_the_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "marker"
    shadow_module(tmp_path / "lib", marker, "search_path")
    shadow_module(tmp_path / "cwd", marker, "cwd")
    monkeypatch.chdir(tmp_path / "cwd")
    params = {"module": "prism_shadow", "search_path": str(tmp_path / "lib")}

    code, record = run(tmp_path, "workflow.python_import", {**params, "events": 2})

    assert (code, record["status"], marker.read_text()) == (
        0,
        "ok",
        "search_path\nsearch_path\n",
    )


@pytest.mark.parametrize(
    ("search_path", "refused"),
    [
        pytest.param("{t}/lib", None, id="on-target"),
        pytest.param("../../../lib", None, id="relative-on-target"),
        pytest.param("{e}", "{e}", id="absolute"),
        pytest.param("{t}/link", "{t}/link", id="symlink"),
        pytest.param("../../../link", "{r}/../../../link", id="relative-symlink"),
        pytest.param("{t}/lib:{e}", "{e}", id="second-entry"),
        pytest.param("{t}/mnt", "{t}/mnt", id="mount-below-target"),
    ],
)
def test_python_import_refuses_a_search_path_on_another_mount(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    search_path: str,
    refused: str | None,
) -> None:
    """Each `search_path` entry, a relative one taken from the rank directory, has
    to resolve to the target's mount, or setup fails with `context_conflict`
    before any child imports from it."""
    target, elsewhere, marker = (
        tmp_path / "target",
        tmp_path / "elsewhere",
        tmp_path / "m",
    )
    target.mkdir()
    for directory in (target / "lib", target / "mnt", elsewhere):
        shadow_module(directory, marker, directory.name)
    (target / "link").symlink_to(elsewhere, target_is_directory=True)
    other_mount(monkeypatch, elsewhere)
    mount = other_mount(monkeypatch, target / "mnt") if "mnt" in search_path else None
    t, e = str(target), str(elsewhere)
    params = {"module": "prism_shadow", "events": 1}

    code, record = run(
        tmp_path,
        "workflow.python_import",
        {**params, "search_path": search_path.format(t=t, e=e)},
    )

    if refused is None:
        assert (code, record["status"], marker.read_text()) == (0, "ok", "lib\n")
        return
    own = mount_entry(Path(MOUNTINFO).read_text(), t)
    path = refused.format(t=t, e=e, r=run_dir(tmp_path, record) / "rank0")
    assert (code, record["status"], record["phases"], marker.exists()) == (
        2,
        "failed",
        [],
        False,
    )
    assert record["error"] == {
        "kind": "context_conflict",
        "message": f"search_path {path} is on mount {mount or os.path.realpath(e)} "
        f"(tmpfs), not on the --target mount {own.mount_point} ({own.fs_type})",
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize(
    ("where", "search_path", "env_profile", "refused"),
    [
        pytest.param("target", None, "none", False, id="env-on-target"),
        pytest.param("elsewhere", None, "none", True, id="env-elsewhere"),
        pytest.param(
            "elsewhere", "{t}/lib", "none", False, id="elsewhere-with-search-path"
        ),
        pytest.param("elsewhere", None, "venv", False, id="elsewhere-with-profile"),
    ],
)
def test_python_import_binds_the_python_env_without_a_search_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tree_dir: Path,
    where: str,
    search_path: str | None,
    env_profile: str,
    refused: bool,
) -> None:
    """Without `search_path` or `env_profile`, the directory holding `python`, a
    link to this interpreter as a venv's `bin/python` is, has to be on the
    target's mount, or setup fails with `context_conflict` before any child
    starts. With `search_path`, the module comes from there, and with
    `env_profile`, from the env setup builds on the target, so in both `python`
    may sit elsewhere. The profile builds `tinyenv@1`."""
    install_tiny_venv(tree_dir)
    target, elsewhere, marker = (
        tmp_path / "target",
        tmp_path / "elsewhere",
        tmp_path / "m",
    )
    target.mkdir()
    elsewhere.mkdir()
    shadow_module(target / "lib", marker, "lib")
    env_bin = (target if where == "target" else elsewhere) / "bin"
    env_bin.mkdir()
    (env_bin / "python").symlink_to(sys.executable)
    other_mount(monkeypatch, elsewhere)
    params: dict[str, Any] = {"env_profile": env_profile, "events": 1}
    params["python"] = str(env_bin / "python")
    if env_profile == "none":
        params["module"] = "json"
    if search_path is not None:
        params["search_path"] = search_path.format(t=target)

    code, record = run(tmp_path, "workflow.python_import", params)

    if not refused:
        assert (code, record["status"]) == (0, "ok")
        return
    own = mount_entry(Path(MOUNTINFO).read_text(), str(target))
    assert (code, record["status"], record["phases"]) == (2, "failed", [])
    assert record["error"] == {
        "kind": "context_conflict",
        "message": f"python {env_bin} is on mount {os.path.realpath(elsewhere)} "
        f"(tmpfs), not on the --target mount {own.mount_point} ({own.fs_type})",
        "rank": 0,
        "capability": None,
    }


def test_python_import_leaves_the_default_interpreter_unchecked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no `python`, setup checks no interpreter's mount, so the interpreter
    running prism imports from another mount than the target's and the run ends
    ok."""
    other_mount(monkeypatch, Path(sys.executable).parent)
    params = {"module": "json", "events": 1}
    code, record = run(tmp_path, "workflow.python_import", params)
    assert (code, record["status"]) == (0, "ok")


@pytest.mark.parametrize("search_path", [None, "empty"])
def test_python_import_ignores_the_callers_pythonpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search_path: str | None
) -> None:
    marker = tmp_path / "marker"
    shadow_module(tmp_path / "caller", marker, "caller")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "caller"))
    params: dict[str, Any] = {"module": "prism_shadow", "events": 1}
    if search_path is not None:
        (tmp_path / search_path).mkdir()
        params["search_path"] = str(tmp_path / search_path)

    code, record = run(tmp_path, "workflow.python_import", params)

    assert (code, record["error"]["kind"], marker.exists()) == (
        4,
        "scenario_error",
        False,
    )
    assert "ModuleNotFoundError" in record["error"]["message"]


@pytest.mark.parametrize(
    ("pycache", "cache_var"),
    [("prefix", "PYTHONPYCACHEPREFIX"), ("tree", "PYTHONDONTWRITEBYTECODE")],
)
def test_python_import_child_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pycache: str, cache_var: str
) -> None:
    """The child gets only the environment PRISM builds, none of the caller's
    `PYTHON` variables, such as `PYTHONHOME`, `PYTHONUSERBASE`, or
    `PYTHONOPTIMIZE`, and the phase names no staged file, so the runner stats none
    before the timed starts."""
    lib, dump = tmp_path / "lib", tmp_path / "env.json"
    lib.mkdir()
    (lib / "prism_env_probe.py").write_text(
        "import json, os, pathlib\n"
        f"pathlib.Path({str(dump)!r}).write_text(json.dumps(dict(os.environ)))\n"
    )
    for name in [*os.environ]:
        if name in ("LD_LIBRARY_PATH", "LD_PRELOAD") or name.startswith("PRISM_NC_"):
            monkeypatch.delenv(name)
    caller = {
        "HOME": "/caller",
        "BASH_ENV": "/caller/.bashrc",
        "BASH_FUNC_which%%": "() { echo f; }",
        "PYTHONPATH": "/caller/lib",
        "PYTHONPYCACHEPREFIX": "/caller/pycache",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHOME": "/caller/home",
        "PYTHONUSERBASE": "/caller/base",
        "PYTHONOPTIMIZE": "1",
    }
    for name, value in caller.items():
        monkeypatch.setenv(name, value)
    params = {
        "module": "prism_env_probe",
        "search_path": str(lib),
        "pycache": pycache,
        "seed": 7,
        "events": 1,
    }

    code, record = run(tmp_path, "workflow.python_import", params)

    run_root = run_dir(tmp_path, record)
    cache_value = f"{run_root}/pycache" if pycache == "prefix" else "1"
    assert (code, record["scenario_version"], json.loads(dump.read_text())) == (
        0,
        9,
        {
            "PATH": os.environ["PATH"],
            "HOME": f"{run_root}/rank0/home",
            "LC_ALL": "C",
            "TZ": "UTC",
            "PYTHONHASHSEED": "7",
            "PYTHONNOUSERSITE": "1",
            **GIT_ENV,
            cache_var: cache_value,
            "PYTHONPATH": str(lib),
        },
    )
    assert record["phases"][0]["cache"]["sample_files"] == 0


def test_python_import_keeps_allowed_caller_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The workflow child keeps only the allowed caller variables, including
    the local scheduler's group directory."""
    lib, dump, groups = tmp_path / "lib", tmp_path / "env.json", tmp_path / "groups"
    lib.mkdir()
    groups.mkdir()
    (lib / "prism_env_probe.py").write_text(
        "import json, os, pathlib\n"
        f"pathlib.Path({str(dump)!r}).write_text(json.dumps(dict(os.environ)))\n"
    )
    for name in [*os.environ]:
        if name.startswith("PRISM_NC_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("LD_LIBRARY_PATH", str(lib))
    monkeypatch.setenv("LD_PRELOAD", "")
    monkeypatch.setenv("PRISM_NC_TEST", "keep")
    monkeypatch.setenv("PRISM_CHILD_GROUPS", str(groups))
    monkeypatch.setenv("FOO", "drop")
    monkeypatch.setenv("PYTHONHOME", "/caller/home")

    code, record = run(
        tmp_path,
        "workflow.python_import",
        {
            "module": "prism_env_probe",
            "search_path": str(lib),
            "pycache": "tree",
            "seed": 7,
            "events": 1,
        },
    )

    assert (code, record["status"]) == (0, "ok")
    assert json.loads(dump.read_text()) == {
        "LD_LIBRARY_PATH": str(lib),
        "LD_PRELOAD": "",
        "PRISM_NC_TEST": "keep",
        "PRISM_CHILD_GROUPS": str(groups),
        "PATH": os.environ["PATH"],
        "HOME": f"{run_dir(tmp_path, record)}/rank0/home",
        "LC_ALL": "C",
        "TZ": "UTC",
        "PYTHONHASHSEED": "7",
        "PYTHONNOUSERSITE": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "maintenance.auto",
        "GIT_CONFIG_VALUE_0": "false",
        "GIT_CONFIG_KEY_1": "gc.auto",
        "GIT_CONFIG_VALUE_1": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(lib),
    }


def install_tiny_venv(tree_dir: Path) -> None:
    """Install the test env profile `tinyenv@1` as `env-venv@1`, the profile that
    `env_profile=venv` builds."""
    doc = tiny_env_doc() | {"name": "env-venv"}
    (tree_dir / "env-venv@1.json").write_text(json.dumps(doc))


SITE = "lib/python3/site-packages"
EXPECT = b"4 4812038730\n"
"""What the import probe of `tinyenv@1` at seed 0 prints: its site-packages
modules `em0000`, `e000.em0000`, and `e000.em0001`, the package `e000`, and the
sum of the three modules' `EDIT_SLOT` values."""


def test_import_probe_known_answer(tmp_path: Path, tree_dir: Path) -> None:
    """The probe of a built env tree imports every module of its site-packages,
    and prints the count of them and the packages that hold them, and the sum of
    their `EDIT_SLOT` values, which `import_probe` returns as the line to
    expect."""
    install_tiny_venv(tree_dir)
    shape = reposhape.repo_shape("env-venv@1", 0, "text")
    reposhape.build_repo(str(tmp_path / "env"), shape)
    program, expect = reposhape.import_probe(shape)
    done = subprocess.run(
        [sys.executable, "-c", program],
        env={"PYTHONPATH": str(tmp_path / "env" / SITE)},
        capture_output=True,
        check=True,
    )
    assert (expect, done.stdout) == (EXPECT, EXPECT)


def import_pyc_name(module: str) -> str:
    """Return the compiled module's path with this interpreter's cache tag."""
    return f"{module}.{sys.implementation.cache_tag}.pyc"


def test_import_probe_prints_the_bytecode_it_read(
    tmp_path: Path, tree_dir: Path
) -> None:
    """The probe prints each compiled module's path, byte count, and CRC in
    import order, then the count and EDIT_SLOT sum."""
    install_tiny_venv(tree_dir)
    shape = reposhape.repo_shape("env-venv@1", 0, "text")
    reposhape.build_repo(str(tmp_path / "env"), shape)
    site, prefix = tmp_path / "env" / SITE, tmp_path / "pycache"
    env = {"PYTHONPATH": str(site), "PYTHONPYCACHEPREFIX": str(prefix)}
    subprocess.run(
        [sys.executable, "-m", "compileall", "-q", str(site)], env=env, check=True
    )
    lines = []
    for module in ("em0000", "e000/__init__", "e000/em0000", "e000/em0001"):
        rel = import_pyc_name(module)
        data = (Path(f"{prefix}{site}") / rel).read_bytes()
        lines.append(f"{rel} {len(data)} {zlib.crc32(data):08x}\n".encode())

    program, _ = reposhape.import_probe(shape)
    done = subprocess.run(
        [sys.executable, "-c", program], env=env, capture_output=True, check=False
    )

    assert (done.returncode, done.stdout) == (0, b"".join(lines) + EXPECT)


def test_import_probe_compiles_no_module_outside_the_site_packages(
    tmp_path: Path, tree_dir: Path
) -> None:
    """The probe writes bytecode outside the site-packages only for modules
    that an empty interpreter invocation also compiles."""
    install_tiny_venv(tree_dir)
    shape = reposhape.repo_shape("env-venv@1", 0, "text")
    reposhape.build_repo(str(tmp_path / "env"), shape)
    site = tmp_path / "env" / SITE
    probe_prefix, empty_prefix = tmp_path / "probe-cache", tmp_path / "empty-cache"

    program, _ = reposhape.import_probe(shape)
    probe = subprocess.run(
        [sys.executable, "-c", program],
        env={"PYTHONPATH": str(site), "PYTHONPYCACHEPREFIX": str(probe_prefix)},
        capture_output=True,
        check=False,
    )
    empty = subprocess.run(
        [sys.executable, "-c", "pass"],
        env={"PYTHONPATH": str(site), "PYTHONPYCACHEPREFIX": str(empty_prefix)},
        capture_output=True,
        check=False,
    )

    def compiled_outside_site(prefix: Path) -> set[Path]:
        mirror = Path(f"{prefix}{site}")
        return {
            path.relative_to(prefix)
            for path in prefix.rglob("*.pyc")
            if not path.is_relative_to(mirror) and path.is_file()
        }

    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.endswith(EXPECT)
    assert empty.returncode == 0, empty.stderr
    assert compiled_outside_site(probe_prefix) == compiled_outside_site(empty_prefix)


def spy_import_paths(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """Patch `run_child` to keep the `PYTHONPATH` of each op, None when unset."""
    paths: list[str | None] = []
    run_child = child.run_child

    def spy(
        argv: list[str], env: Mapping[str, str], op: Any = None, *args: Any, **kw: Any
    ) -> child.ChildRun:
        if op is not None:
            paths.append(env.get("PYTHONPATH"))
        return run_child(argv, env, op, *args, **kw)

    monkeypatch.setattr(workflow, "run_child", spy)
    return paths


def test_no_pythonpath_without_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without `search_path` or absent entries, the child gets no `PYTHONPATH`,
    setup makes no `path` directory, and the record names no data, since the op
    imports a module that no seed wrote."""
    paths = spy_import_paths(monkeypatch)
    params = {"events": 1, "keep": True}
    code, record = run(tmp_path, "workflow.python_import", params)
    data = [record[k] for k in ("io_mode", "durability", "data_pattern")]
    assert (code, paths, data) == (0, [None], [None, None, None])
    assert sorted(os.listdir(run_dir(tmp_path, record))) == ["pycache", "rank0"]


@pytest.mark.parametrize(
    ("cache", "roots"),
    [pytest.param("cold", [0, 1, 2], marks=pytest.mark.integration), ("as-is", [0])],
)
def test_env_import_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tree_dir: Path,
    cache: str,
    roots: list[int],
) -> None:
    """`env_profile=venv` builds the env tree, one per event under `cold`, each
    file fsynced before its close under `cold` only, and compiles its
    site-packages into the bytecode prefix, so no bytecode lands in the tree. Op
    i imports from its event's tree, after the absent entries, and setup names
    every file of each site-packages and of the prefix for the phase, which takes
    `cache`. The record names the op of the phase and the seed of the trees. Its
    `cold-roots0` case starts Python children and took 1.5 s or more in each of two
    local 2-CPU runs, so it runs with the integration tests."""
    install_tiny_venv(tree_dir)
    paths = spy_import_paths(monkeypatch)
    under = synced_writes(monkeypatch)
    named: list[str] = []
    params = {"env_profile": "venv", "events": 3, "cache": cache, "keep": True}
    params |= {"extra_path_entries": 1}

    code, record = run(
        tmp_path, "workflow.python_import", params, named_paths(named, 0.0)
    )

    root = run_dir(tmp_path, record)
    sites = [f"{root}/envs/env{i}/{SITE}" for i in roots]
    [phase] = record["phases"]
    assert (code, phase["ops"], phase["cache"]["policy"]) == (0, 3, cache)
    data = [record[k] for k in ("io_mode", "durability", "data_pattern")]
    assert data == ["buffered", None, "seeded:0"]
    assert record["workload"]["phase_op_unit"] == {
        "import": "one interpreter start that imports every module of a generated "
        "environment"
    }
    assert paths == [f"{root}/path/p000:{sites[i % len(sites)]}" for i in range(3)]
    files = [p for d in (*sites, f"{root}/pycache") for p in Path(d).rglob("*")]
    assert set(named) == {str(p) for p in files if p.is_file()}
    assert not list((root / "envs").rglob("*.pyc"))
    assert len(list((root / "pycache").rglob("em0001.*.pyc"))) == len(roots)
    synced = {p for p in under(root) if p.startswith("envs/")}
    trees = {
        str(p.relative_to(root))
        for i in roots
        for p in (root / "envs" / f"env{i}").rglob("*")
        if p.is_file()
    }
    assert synced == (trees if cache == "cold" else set())


def test_env_teardown_removes_what_setup_made(tmp_path: Path, tree_dir: Path) -> None:
    """Without `keep`, teardown removes the environments, the bytecode prefix, and
    the directory of the absent entries, and so the run directory."""
    install_tiny_venv(tree_dir)
    params = {"env_profile": "venv", "events": 2, "extra_path_entries": 1}
    code, _ = run(tmp_path, "workflow.python_import", params)
    assert (code, os.listdir(tmp_path / "target")) == (0, [])


def test_absent_entries_lead_pythonpath(tmp_path: Path) -> None:
    """Under `env_profile=none`, `extra_path_entries` puts that many absent
    directories of an existing, empty `path` directory ahead of `search_path`,
    and the interpreter looks each one up and caches it as a miss, None. The
    phase stays `as-is` whatever `cache` says."""
    lib, dump = tmp_path / "lib", tmp_path / "path.json"
    lib.mkdir()
    (lib / "prism_path_probe.py").write_text(
        "import json, os, pathlib, sys\n"
        "entries = os.environ['PYTHONPATH'].split(':')\n"
        "cached = [repr(sys.path_importer_cache.get(p, 'unseen')) for p in entries]\n"
        f"pathlib.Path({str(dump)!r}).write_text(json.dumps([entries, cached]))\n"
    )
    params = {"module": "prism_path_probe", "search_path": str(lib), "events": 1}
    params |= {"extra_path_entries": 2, "cache": "cold", "keep": True}

    code, record = run(tmp_path, "workflow.python_import", params)

    root = run_dir(tmp_path, record)
    entries, cached = json.loads(dump.read_text())
    assert (code, record["phases"][0]["cache"]["policy"]) == (0, "as-is")
    assert entries == [f"{root}/path/p000", f"{root}/path/p001", str(lib)]
    assert cached[:2] == ["None", "None"]
    assert os.listdir(root / "path") == []


@pytest.mark.parametrize(
    ("param", "value"),
    [
        ("module", "os"),
        ("search_path", "/x"),
        ("pycache", "tree"),
    ],
)
def test_env_profile_refuses_params_it_ignores(param: str, value: str) -> None:
    """A param that `env_profile` makes moot fails validation unless it holds its
    default."""
    with pytest.raises(UsageError) as err:
        validate_model(PythonImportParams, {"env_profile": "venv", param: value}, "p")
    assert str(err.value) == (
        f"invalid p: Value error, {param}={value} does not apply with "
        "env_profile=venv, which builds the environment every op imports and "
        "compiles it into the bytecode prefix"
    )
    default = PythonImportParams.model_fields[param].default
    validate_model(PythonImportParams, {"env_profile": "venv", param: default}, "p")


def after_setup(monkeypatch: pytest.MonkeyPatch, then: Callable[[Path], None]) -> None:
    """Call `then` with the run directory once setup of `workflow.python_import`
    has returned."""
    setup = workflow.PythonImportScenario.setup

    def wrapped(self: Any, ctx: RunContext, params: Any) -> None:
        setup(self, ctx, params)
        then(Path(workflow._run_dir(ctx)))

    monkeypatch.setattr(workflow.PythonImportScenario, "setup", wrapped)


def import_pyc_mirror(root: Path, env_index: int = 0) -> Path:
    """Return the bytecode mirror for one environment under the run directory."""
    return Path(f"{root}/pycache{root}/envs/env{env_index}/{SITE}")


def flip_import_value(data: bytes) -> bytes:
    """Flip the low bit of the tiny env's marshalled VALUE_0 without changing
    its type code, header, or EDIT_SLOT."""
    value = (879169).to_bytes(4, "little")
    pattern = re.compile(rb"[i\xe9]" + re.escape(value))
    [match] = pattern.finditer(data, 16)
    offset = match.start() + 1
    return data[:offset] + bytes([data[offset] ^ 1]) + data[offset + 1 :]


def truncate_import_pyc(data: bytes) -> bytes:
    """Keep the compiled file's 16-byte header and half its body."""
    return data[: 16 + (len(data) - 16) // 2]


def change_import_pyc(
    path: Path, change: Callable[[bytes], bytes]
) -> tuple[bytes, bytes]:
    """Change the compiled file and return the bytes read before and after."""
    original = path.read_bytes()
    path.write_bytes(change(original))
    return original, path.read_bytes()


def import_crc_mismatch(
    event: int, rank: int, path: str | Path, original: bytes, changed: bytes
) -> str:
    """Return the expected mismatch for an import that read changed bytecode."""
    return (
        f"event {event} on rank {rank} read {path} as "
        f"{len(changed)} bytes of CRC-32 {zlib.crc32(changed):08x}, "
        f"not the {len(original)} bytes of CRC-32 {zlib.crc32(original):08x} "
        "that setup compiled"
    )


def import_child_output(
    timed: AbstractContextManager[object], tally: child.ChildTally | None, stdout: bytes
) -> child.ChildRun:
    """Complete an import op with a stand-in that exited 0 and printed stdout."""
    with timed:
        usage = resource.struct_rusage((0,) * 16)
        result = child.ChildRun(0, stdout, b"", usage, 0, 0, 0, 0, None, None)
    if tally is not None:
        tally.add(result)
    return result


def change_pyc_during_import(
    monkeypatch: pytest.MonkeyPatch,
    rel: str,
    change: Callable[[bytes], bytes],
    *,
    stand_in_rank0: bool = False,
) -> list[tuple[bytes, bytes]]:
    """Change a compiled module for the length of an import child and restore it
    before the runner can reread it. Return the original and changed bytes of
    each planted fault."""
    reads: list[tuple[bytes, bytes]] = []

    def wrapped(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        *args: Any,
        tally: child.ChildTally | None = None,
        **kwargs: Any,
    ) -> child.ChildRun:
        if timed is None:
            return child.run_child(argv, env, timed, *args, tally=tally, **kwargs)
        if stand_in_rank0 and threading.current_thread().name == "rank0":
            return import_child_output(timed, tally, EXPECT)
        site = os.path.normpath(env["PYTHONPATH"].split(os.pathsep)[-1])
        path = Path(env["PYTHONPYCACHEPREFIX"]) / site.lstrip("/") / rel
        original, changed = change_import_pyc(path, change)
        reads.append((original, changed))
        try:
            return child.run_child(argv, env, timed, *args, tally=tally, **kwargs)
        finally:
            path.write_bytes(original)

    monkeypatch.setattr(workflow, "run_child", wrapped)
    return reads


@pytest.mark.parametrize(
    ("cache", "event"),
    [("as-is", 0), pytest.param("cold", 1, marks=pytest.mark.integration)],
)
def test_import_names_bytecode_with_a_changed_crc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tree_dir: Path,
    cache: str,
    event: int,
) -> None:
    """An import names the changed CRC of the bytecode from its own environment,
    even when the changed constant leaves the count and sum intact. The cold case
    builds two environments and took 1.96 s or more in each of two local 2-CPU
    runs, so it runs with the integration tests."""
    install_tiny_venv(tree_dir)
    rel = import_pyc_name("em0000")
    reads: tuple[bytes, bytes]

    def flip(root: Path) -> None:
        nonlocal reads
        reads = change_import_pyc(
            import_pyc_mirror(root, event) / rel, flip_import_value
        )

    after_setup(monkeypatch, flip)
    code, record = run(
        tmp_path,
        "workflow.python_import",
        {"env_profile": "venv", "events": event + 1, "cache": cache},
        named_paths([], 0.0),
    )

    path = import_pyc_mirror(run_dir(tmp_path, record), event) / rel
    assert (code, record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": import_crc_mismatch(event, 0, path, *reads),
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize("ranks", [1, 2], ids=["rank0", "rank1"])
def test_import_names_bytecode_changed_only_during_the_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path, ranks: int
) -> None:
    """The rank whose interpreter read the changed bytecode reports its CRC
    even after the child returns and the file has its original bytes again."""
    install_tiny_venv(tree_dir)
    rel = import_pyc_name("em0000")
    reads = change_pyc_during_import(
        monkeypatch, rel, flip_import_value, stand_in_rank0=ranks == 2
    )
    params = {"env_profile": "venv", "events": 1, "keep": True}
    if ranks == 1:
        code, record = run(tmp_path, "workflow.python_import", params)
        codes = [code]
        root = run_dir(tmp_path, record)
    else:
        codes, record = run_ranks(
            "workflow.python_import", tmp_path, params, 2, monkeypatch
        )
        root = tmp_path / "prism-workflow" / record["run_id"]

    path = import_pyc_mirror(root) / rel
    [(original, changed)] = reads
    rank = ranks - 1
    assert path.read_bytes() == original
    assert (codes, record["error"]) == (
        [4] * ranks,
        {
            "kind": "verify_mismatch",
            "message": import_crc_mismatch(0, rank, path, original, changed),
            "rank": rank,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    "during_child", [False, True], ids=["after-setup", "during-child"]
)
def test_failed_import_names_the_truncated_bytecode_it_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path, during_child: bool
) -> None:
    """A failed interpreter's stdout names the bytecode it read before the marshal
    error, even if the file is restored before the runner can reread it."""
    install_tiny_venv(tree_dir)
    rel = import_pyc_name("e000/em0001")
    if during_child:
        reads = change_pyc_during_import(monkeypatch, rel, truncate_import_pyc)
    else:
        reads = []

        def truncate(root: Path) -> None:
            path = import_pyc_mirror(root) / rel
            reads.append(change_import_pyc(path, truncate_import_pyc))

        after_setup(monkeypatch, truncate)

    code, record = run(
        tmp_path,
        "workflow.python_import",
        {"env_profile": "venv", "events": 1, "keep": during_child},
    )

    path = import_pyc_mirror(run_dir(tmp_path, record)) / rel
    [(original, changed)] = reads
    if during_child:
        assert path.read_bytes() == original
    prefix = (
        import_crc_mismatch(0, 0, path, original, changed)
        + f"; rank 0 also failed, scenario_error: {shlex.quote(sys.executable)} -c "
    )
    error = record["error"]
    assert (code, error["kind"], error["message"][: len(prefix)]) == (
        4,
        "verify_mismatch",
        prefix,
    ), error
    assert "marshal data" in error["message"]


def test_import_names_missing_bytecode_after_the_child_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """An import that recompiles a missing module and exits zero still reports
    that the bytecode setup compiled was missing when it tried to read it."""
    install_tiny_venv(tree_dir)
    rel = import_pyc_name("e000/em0000")
    after_setup(monkeypatch, lambda root: (import_pyc_mirror(root) / rel).unlink())

    code, record = run(
        tmp_path, "workflow.python_import", {"env_profile": "venv", "events": 1}
    )

    path = import_pyc_mirror(run_dir(tmp_path, record)) / rel
    assert record["phases"][0]["child"]["exit_codes"] == {"0": 1}
    assert (code, record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": f"event 0 on rank 0 found {path} missing, which setup compiled",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(("cache", "event"), [("as-is", 0), ("cold", 1)])
def test_failed_import_rereads_bytecode_when_the_child_printed_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tree_dir: Path,
    cache: str,
    event: int,
) -> None:
    """When an interpreter exits before printing, the rank rereads the compiled
    modules of the failed op's own environment and names the truncated file."""
    install_tiny_venv(tree_dir)
    rel = import_pyc_name("e000/em0001")
    setup = workflow.PythonImportScenario.setup
    lengths: tuple[int, int]
    program: str

    def then_exit(
        self: workflow.PythonImportScenario, ctx: RunContext, params: PythonImportParams
    ) -> None:
        nonlocal lengths, program
        setup(self, ctx, params)
        path = import_pyc_mirror(Path(workflow._run_dir(ctx)), event) / rel
        original, changed = change_import_pyc(path, truncate_import_pyc)
        lengths = len(original), len(changed)
        program = (
            "import os\n"
            f'if "/envs/env{event}/" in os.environ["PYTHONPATH"]:\n'
            f"    raise SystemExit(3)\n{self._program}"
        )
        self._program = program

    monkeypatch.setattr(workflow.PythonImportScenario, "setup", then_exit)
    code, record = run(
        tmp_path,
        "workflow.python_import",
        {"env_profile": "venv", "events": event + 1, "cache": cache},
        named_paths([], 0.0),
    )

    path = import_pyc_mirror(run_dir(tmp_path, record), event) / rel
    command = shlex.join([sys.executable, "-c", program])
    size, short = lengths
    assert (code, record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": (
                f"{path} holds {short} bytes, setup wrote {size}; rank 0 also failed, "
                f"scenario_error: {command} exited 3"
            ),
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read a mode-zero file")
def test_import_leaves_unreadable_bytecode_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """Two imports fall back to source when they cannot read a mode-zero compiled
    module, leaving the compiled file's permissions and bytes intact."""
    install_tiny_venv(tree_dir)
    rel = import_pyc_name("em0000")
    original: bytes
    mode: int

    def deny_read(root: Path) -> None:
        nonlocal original, mode
        path = import_pyc_mirror(root) / rel
        original = path.read_bytes()
        mode = stat.S_IMODE(path.stat().st_mode)
        path.chmod(0)

    after_setup(monkeypatch, deny_read)
    code, record = run(
        tmp_path,
        "workflow.python_import",
        {"env_profile": "venv", "events": 2, "keep": True},
    )

    path = import_pyc_mirror(run_dir(tmp_path, record)) / rel
    found_mode = stat.S_IMODE(path.stat().st_mode)
    path.chmod(mode)
    assert (code, record["status"], record["error"]) == (0, "ok", None)
    assert found_mode == 0
    assert path.read_bytes() == original


def test_import_rewrites_only_bytecode_it_found_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """An import recreates a missing compiled module and leaves a compiled module
    whose header disagrees with its source in place."""
    install_tiny_venv(tree_dir)
    stale = import_pyc_name("em0000")
    missing = import_pyc_name("e000/em0000")
    reads: tuple[bytes, bytes]

    def change_header_and_unlink(root: Path) -> None:
        nonlocal reads
        mirror = import_pyc_mirror(root)
        reads = change_import_pyc(
            mirror / stale, lambda data: data[:8] + bytes([data[8] ^ 1]) + data[9:]
        )
        (mirror / missing).unlink()

    after_setup(monkeypatch, change_header_and_unlink)
    code, record = run(
        tmp_path,
        "workflow.python_import",
        {"env_profile": "venv", "events": 2, "keep": True},
    )

    mirror = import_pyc_mirror(run_dir(tmp_path, record))
    path = mirror / stale
    original, changed = reads
    assert (code, record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": import_crc_mismatch(0, 0, path, original, changed),
            "rank": 0,
            "capability": None,
        },
    )
    assert path.read_bytes() == changed
    assert (mirror / missing).is_file()


def run_import_two_spellings(
    tmp_path: Path, params: dict[str, Any], *, rank1_target: str | None = None
) -> tuple[dict[int, int], dict[str, Any]]:
    """Run the import job on two thread ranks, with the target's symlink as
    rank 1's default path. Return the rank exit codes and record."""
    target = tmp_path / "target"
    target.mkdir()
    if rank1_target is None:
        alias = tmp_path / "alias"
        alias.symlink_to(target, target_is_directory=True)
        rank1_target = str(alias)

    def rank_main(rank: int, rdzv: str) -> int:
        env = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": "2",
            "PRISM_LOCAL_RANK": str(rank),
            "PRISM_LOCAL_WORLD_SIZE": "2",
            "PRISM_RDZV": rdzv,
            "TGT": str(target) if rank == 0 else rank1_target,
        }
        return run_job(
            "workflow.python_import", "${TGT}", params, tmp_path / "out", environ=env
        )

    codes = run_thread_ranks(2, rank_main)
    [path] = (tmp_path / "out").glob("*.json")
    return codes, json.loads(path.read_text())


@pytest.mark.parametrize("fail", [False, True], ids=["healthy", "child-fails"])
def test_import_on_a_rank_that_names_the_target_through_a_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path, fail: bool
) -> None:
    """Rank 1 can compile under its own target spelling. If its interpreter
    fails, the record keeps that interpreter error."""
    install_tiny_venv(tree_dir)
    if fail:
        setup = workflow.PythonImportScenario.setup

        def then_exit(
            self: workflow.PythonImportScenario,
            ctx: RunContext,
            params: PythonImportParams,
        ) -> None:
            setup(self, ctx, params)
            if ctx.rank.rank == 1:
                self._program = "raise SystemExit(3)"

        monkeypatch.setattr(workflow.PythonImportScenario, "setup", then_exit)

    params = {"env_profile": "venv", "events": 2, "keep": True}
    codes, record = run_import_two_spellings(tmp_path, params)

    if fail:
        assert (codes, record["status"], record["error"]) == (
            {0: 4, 1: 4},
            "failed",
            {
                "kind": "scenario_error",
                "message": f"{shlex.quote(sys.executable)} -c 'raise SystemExit(3)' exited 3",
                "rank": 1,
                "capability": None,
            },
        )
    else:
        assert (codes, record["status"], record["error"]) == ({0: 0, 1: 0}, "ok", None)
        target_run = run_dir(tmp_path, record)
        alias_run = tmp_path / "alias" / "prism-workflow" / record["run_id"]
        mirror = Path(f"{target_run}/pycache{alias_run}/envs/env0/{SITE}")
        assert (mirror / import_pyc_name("em0000")).is_file()


@pytest.mark.parametrize("optimized", ["rank1", "every-rank"])
def test_import_on_a_rank_whose_interpreter_runs_optimized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path, optimized: str
) -> None:
    """Rank 1 can import its own optimized bytecode. When setup also runs
    with -O, rank 1 reports a changed compiled module."""
    install_tiny_venv(tree_dir)
    wrapper = tmp_path / "python"
    python = shlex.quote(sys.executable)
    homes = "*/rank1/home" if optimized == "rank1" else "*"
    wrapper.write_text(
        "#!/bin/sh\n"
        'case "$HOME" in\n'
        f'  {homes}) exec {python} -O "$@" ;;\n'
        "esac\n"
        f'exec {python} "$@"\n'
    )
    wrapper.chmod(0o755)
    rel = f"em0000.{sys.implementation.cache_tag}.opt-1.pyc"
    reads: list[tuple[bytes, bytes]] = []
    if optimized == "every-rank":
        reads = change_pyc_during_import(
            monkeypatch, rel, flip_import_value, stand_in_rank0=True
        )
    params = {"env_profile": "venv", "events": 1, "keep": True, "python": str(wrapper)}
    codes, record = run_import_two_spellings(
        tmp_path, params, rank1_target=str(tmp_path / "target")
    )

    mirror = import_pyc_mirror(run_dir(tmp_path, record))
    if optimized == "rank1":
        assert (codes, record["status"], record["error"]) == ({0: 0, 1: 0}, "ok", None)
        assert (mirror / import_pyc_name("em0000")).is_file()
        assert (mirror / rel).is_file()
    else:
        [(original, changed)] = reads
        assert (codes, record["error"]) == (
            {0: 4, 1: 4},
            {
                "kind": "verify_mismatch",
                "message": import_crc_mismatch(0, 1, mirror / rel, original, changed),
                "rank": 1,
                "capability": None,
            },
        )


@pytest.mark.parametrize("case", ["healthy", "changed"])
def test_import_on_a_rank_whose_setup_child_prints_a_line_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path, case: str
) -> None:
    """Rank 1 still checks the bytecode it reads when its setup child prints a
    startup line before the compiled module's file name."""
    install_tiny_venv(tree_dir)
    rel = import_pyc_name("em0000")
    reads: list[tuple[bytes, bytes]] = []
    if case == "changed":
        reads = change_pyc_during_import(
            monkeypatch, rel, flip_import_value, stand_in_rank0=True
        )
    inner: Callable[..., child.ChildRun] = vars(workflow)["run_child"]

    def wrapped(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> child.ChildRun:
        if (
            timed is None
            and argv[1] == "-c"
            and threading.current_thread().name == "rank1"
        ):
            argv = list(argv)
            argv[2] = 'print("startup line")\n' + argv[2]
        return inner(argv, env, timed, *args, **kwargs)

    monkeypatch.setattr(workflow, "run_child", wrapped)
    codes, record = run_import_two_spellings(
        tmp_path,
        {"env_profile": "venv", "events": 1, "keep": True},
        rank1_target=str(tmp_path / "target"),
    )

    if case == "healthy":
        assert (codes, record["status"], record["error"]) == ({0: 0, 1: 0}, "ok", None)
    else:
        [(original, changed)] = reads
        path = import_pyc_mirror(run_dir(tmp_path, record)) / rel
        assert (codes, record["error"]) == (
            {0: 4, 1: 4},
            {
                "kind": "verify_mismatch",
                "message": import_crc_mismatch(0, 1, path, original, changed),
                "rank": 1,
                "capability": None,
            },
        )


@pytest.mark.parametrize("case", ["healthy", "child-fails"])
def test_import_on_a_rank_whose_interpreter_has_another_cache_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path, case: str
) -> None:
    """Rank 1 can compile and use bytecode with its own cache tag on the same
    target. If its interpreter exits 3, the record reports that child error."""
    install_tiny_venv(tree_dir)
    failed_ops: list[list[str]] = []

    def wrapped(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> child.ChildRun:
        if threading.current_thread().name == "rank1" and argv[1] == "-c":
            rewritten = [
                argv[0],
                "-c",
                'import sys; sys.implementation.cache_tag = "prism-other"\n' + argv[2],
            ]
            if case == "child-fails" and timed is not None:
                rewritten[2] += "raise SystemExit(3)\n"
                failed_ops.append(rewritten)
            argv = rewritten
        return child.run_child(argv, env, timed, *args, **kwargs)

    monkeypatch.setattr(workflow, "run_child", wrapped)
    params = {"env_profile": "venv", "events": 2, "keep": True}
    codes, record = run_import_two_spellings(
        tmp_path, params, rank1_target=str(tmp_path / "target")
    )

    if case == "child-fails":
        [argv] = failed_ops
        assert (codes, record["status"], record["error"]) == (
            {0: 4, 1: 4},
            "failed",
            {
                "kind": "scenario_error",
                "message": f"{shlex.join(argv)} exited 3",
                "rank": 1,
                "capability": None,
            },
        )
    else:
        assert (codes, record["status"], record["error"]) == ({0: 0, 1: 0}, "ok", None)
        mirror = import_pyc_mirror(run_dir(tmp_path, record))
        assert (mirror / "em0000.prism-other.pyc").is_file()
        assert (mirror / import_pyc_name("em0000")).is_file()


@pytest.mark.parametrize("case", ["healthy", "changed"])
def test_import_on_a_rank_that_names_the_target_through_a_parent_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path, case: str
) -> None:
    """Rank 1 reads setup's compiled modules through a parent step and reports
    a changed module under its own spelling of the bytecode cache directory."""
    install_tiny_venv(tree_dir)
    (tmp_path / "stage").mkdir()
    rank1_target = f"{tmp_path}/stage/../target"
    rel = import_pyc_name("em0000")
    reads: list[tuple[bytes, bytes]] = []
    if case == "changed":
        reads = change_pyc_during_import(
            monkeypatch, rel, flip_import_value, stand_in_rank0=True
        )
    codes, record = run_import_two_spellings(
        tmp_path,
        {"env_profile": "venv", "events": 1, "keep": True},
        rank1_target=rank1_target,
    )

    root = run_dir(tmp_path, record)
    if case == "healthy":
        assert (codes, record["status"], record["error"]) == ({0: 0, 1: 0}, "ok", None)
        assert not (root / "pycache" / str(tmp_path).lstrip("/") / "stage").exists()
    else:
        [(original, changed)] = reads
        rank1_run = f"{rank1_target}/prism-workflow/{record['run_id']}"
        path = f"{rank1_run}/pycache{root}/envs/env0/{SITE}/{rel}"
        assert Path(path).read_bytes() == original
        assert (codes, record["error"]) == (
            {0: 4, 1: 4},
            {
                "kind": "verify_mismatch",
                "message": import_crc_mismatch(0, 1, path, original, changed),
                "rank": 1,
                "capability": None,
            },
        )


@pytest.mark.parametrize("case", ["healthy", "changed"])
def test_import_on_a_rank_that_names_the_target_with_a_leading_double_slash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path, case: str
) -> None:
    """Rank 1 reads the same compiled modules with a leading double slash in
    its target path. A changed module still produces a CRC finding."""
    install_tiny_venv(tree_dir)
    rel = import_pyc_name("em0000")
    reads: list[tuple[bytes, bytes]] = []
    if case == "changed":
        reads = change_pyc_during_import(
            monkeypatch, rel, flip_import_value, stand_in_rank0=True
        )
    params = {"env_profile": "venv", "events": 1, "keep": True}
    codes, record = run_import_two_spellings(
        tmp_path, params, rank1_target="/" + str(tmp_path / "target")
    )

    if case == "changed":
        [(original, changed)] = reads
        target_run = run_dir(tmp_path, record)
        path = f"/{target_run}/pycache{target_run}/envs/env0/{SITE}/{rel}"
        assert Path(path).read_bytes() == original
        assert (codes, record["error"]) == (
            {0: 4, 1: 4},
            {
                "kind": "verify_mismatch",
                "message": import_crc_mismatch(0, 1, path, original, changed),
                "rank": 1,
                "capability": None,
            },
        )
    else:
        assert (codes, record["status"], record["error"]) == ({0: 0, 1: 0}, "ok", None)


@pytest.mark.parametrize("case", ["healthy", "changed"])
def test_import_on_a_target_whose_path_climbs_past_the_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path, case: str
) -> None:
    """Setup keeps compiled modules under pycache for a target starting with
    `/../`. The import reports a changed module through that target spelling."""
    install_tiny_venv(tree_dir)
    rel = import_pyc_name("em0000")
    reads: tuple[bytes, bytes] | None = None

    def flip(root: Path) -> None:
        nonlocal reads
        path = import_pyc_mirror(Path(os.path.normpath(root))) / rel
        reads = change_import_pyc(path, flip_import_value)

    if case == "changed":
        after_setup(monkeypatch, flip)
    (tmp_path / "target").mkdir()
    params = {"env_profile": "venv", "events": 1, "keep": True}
    code = run_job(
        "workflow.python_import",
        f"/..{tmp_path / 'target'}",
        params,
        tmp_path / "out",
        environ={},
    )
    [record_path] = (tmp_path / "out").glob("*.json")
    record = json.loads(record_path.read_text())

    run = run_dir(tmp_path, record)
    if case == "healthy":
        assert (code, record["status"], record["error"]) == (0, "ok", None)
        assert set(os.listdir(run)) == {"envs", "pycache", "rank0"}
    else:
        assert reads is not None, record["error"]
        path = f"/..{run}/pycache{run}/envs/env0/{SITE}/{rel}"
        assert (code, record["error"]) == (
            4,
            {
                "kind": "verify_mismatch",
                "message": import_crc_mismatch(0, 0, path, *reads),
                "rank": 0,
                "capability": None,
            },
        )


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(
            f"{import_pyc_name('e000/em0009')} 10 0000abcd\n".encode(), id="unknown"
        ),
        pytest.param(b"hello\n", id="malformed"),
        pytest.param(
            f"{import_pyc_name('em0000')} {'9' * 20} 0000abcd\n".encode(),
            id="oversized",
        ),
    ],
)
def test_import_rejects_an_unrecognized_bytecode_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path, line: bytes
) -> None:
    """A successful child with the right count and sum still fails the run when
    an earlier line names no compiled module from setup, or names one with a
    size of more than 19 digits."""
    install_tiny_venv(tree_dir)

    def wrapped(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        *args: Any,
        tally: child.ChildTally | None = None,
        **kwargs: Any,
    ) -> child.ChildRun:
        if timed is not None:
            return import_child_output(timed, tally, line + EXPECT)
        return child.run_child(argv, env, timed, *args, tally=tally, **kwargs)

    monkeypatch.setattr(workflow, "run_child", wrapped)
    code, record = run(
        tmp_path, "workflow.python_import", {"env_profile": "venv", "events": 1}
    )

    mirror = import_pyc_mirror(run_dir(tmp_path, record))
    text = line.decode(errors="replace").removesuffix("\n")
    assert (code, record["error"]) == (
        4,
        {
            "kind": "verify_mismatch",
            "message": (
                f"event 0 on rank 0 printed {text!r}, which names no module that "
                f"setup compiled under {mirror}"
            ),
            "rank": 0,
            "capability": None,
        },
    )


def test_import_accepts_intact_bytecode_on_both_events(
    tmp_path: Path, tree_dir: Path
) -> None:
    """Two imports that read the bytecode setup compiled leave the run healthy."""
    install_tiny_venv(tree_dir)

    code, record = run(
        tmp_path, "workflow.python_import", {"env_profile": "venv", "events": 2}
    )

    assert (code, record["status"], record["error"]) == (0, "ok", None)


def test_import_leaves_no_bytecode_in_the_interpreters_env(
    tmp_path: Path, tree_dir: Path
) -> None:
    """A run whose python is a venv with a .pth that imports a module with no compiled
    file writes that module's compiled file to the bytecode cache directory and
    none into the venv."""
    install_tiny_venv(tree_dir)
    venv = tmp_path / "venv"
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True
    )
    [site] = venv.glob("lib/python3*/site-packages")
    (site / "prism_hook.pth").write_text("import prism_hook\n")
    (site / "prism_hook.py").write_text("VALUE = 1\n")

    code, record = run(
        tmp_path,
        "workflow.python_import",
        {
            "env_profile": "venv",
            "events": 1,
            "keep": True,
            "python": str(venv / "bin" / "python"),
        },
    )

    assert (code, record["status"], record["error"]) == (0, "ok", None)
    assert sorted(str(p.relative_to(venv)) for p in venv.rglob("*.pyc")) == []
    assert (
        Path(f"{run_dir(tmp_path, record)}/pycache{site}")
        / import_pyc_name("prism_hook")
    ).is_file()


def test_failed_import_names_a_missing_setup_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """A failed herd import names the missing module before the interpreter's error."""
    install_tiny_venv(tree_dir)
    module = f"envs/env0/{SITE}/e000/em0001.py"
    after_setup(monkeypatch, lambda root: (root / module).unlink())

    code, record = run(
        tmp_path,
        "workflow.python_import",
        {"env_profile": "venv", "events": 2, "herd": True},
    )

    path = run_dir(tmp_path, record) / module
    prefix = (
        f"{path} is missing, setup wrote it; rank 0 also failed, scenario_error: "
        f"{shlex.quote(sys.executable)} -c "
    )
    error = record["error"]
    assert (code, error["kind"], error["message"][: len(prefix)]) == (
        4,
        "verify_mismatch",
        prefix,
    ), error
    assert "ModuleNotFoundError: No module named 'e000.em0001'" in error["message"]


def test_failed_import_names_a_changed_setup_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """A failed import names a module whose bytes changed size before the
    interpreter's error."""
    install_tiny_venv(tree_dir)
    module = f"envs/env0/{SITE}/e000/em0001.py"
    size: int

    def change(root: Path) -> None:
        nonlocal size
        path = root / module
        size = path.stat().st_size
        path.write_bytes(b"raise SystemExit(5)\n")

    after_setup(monkeypatch, change)
    code, record = run(
        tmp_path, "workflow.python_import", {"env_profile": "venv", "events": 1}
    )

    path = run_dir(tmp_path, record) / module
    prefix = (
        f"{path} holds 20 bytes, setup wrote {size}; rank 0 also failed, "
        f"scenario_error: {shlex.quote(sys.executable)} -c "
    )
    error = record["error"]
    assert (code, error["kind"], error["message"][: len(prefix)]) == (
        4,
        "verify_mismatch",
        prefix,
    ), error
    assert error["message"].endswith(" exited 5")


def test_failed_import_with_an_intact_setup_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """A failed import with an intact environment reports the interpreter's error."""
    install_tiny_venv(tree_dir)
    scenario = workflow.PythonImportScenario
    setup = scenario.setup

    def then_exit(self: workflow.PythonImportScenario, *args: Any) -> None:
        setup(self, *args)
        self._program = "raise SystemExit(3)"

    monkeypatch.setattr(scenario, "setup", then_exit)

    code, record = run(
        tmp_path, "workflow.python_import", {"env_profile": "venv", "events": 1}
    )

    error = record["error"]
    assert (code, error["kind"], error["message"]) == (
        4,
        "scenario_error",
        f"{shlex.quote(sys.executable)} -c 'raise SystemExit(3)' exited 3",
    )


def test_failed_import_on_rank_1_names_its_missing_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """Rank 0's import succeeds through a stand-in, and rank 1's import, which meets
    the module missing from the shared env tree, names it ahead of the interpreter's
    error."""
    install_tiny_venv(tree_dir)
    scenario = workflow.PythonImportScenario
    setup = scenario.setup
    module = f"envs/env0/{SITE}/e000/em0001.py"

    def then_unlink(
        self: workflow.PythonImportScenario, ctx: RunContext, params: PythonImportParams
    ) -> None:
        setup(self, ctx, params)
        if ctx.rank.rank == 1:
            Path(workflow._run_dir(ctx), module).unlink()

    def run_child(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        *args: Any,
        tally: child.ChildTally | None = None,
        **kwargs: Any,
    ) -> child.ChildRun:
        if timed is not None and threading.current_thread().name == "rank0":
            with timed:
                usage = resource.struct_rusage((0,) * 16)
                result = child.ChildRun(0, EXPECT, b"", usage, 0, 0, 0, 0, None, None)
            if tally is not None:
                tally.add(result)
            return result
        return child.run_child(argv, env, timed, *args, tally=tally, **kwargs)

    monkeypatch.setattr(scenario, "setup", then_unlink)
    monkeypatch.setattr(workflow, "run_child", run_child)
    codes, record = run_ranks(
        "workflow.python_import",
        tmp_path,
        {"env_profile": "venv", "events": 1},
        2,
        monkeypatch,
    )

    path = tmp_path / "prism-workflow" / record["run_id"] / module
    prefix = (
        f"{path} is missing, setup wrote it; rank 1 also failed, scenario_error: "
        f"{shlex.quote(sys.executable)} -c "
    )
    error = record["error"]
    assert (codes, error["kind"], error["rank"], error["message"][: len(prefix)]) == (
        [4, 4],
        "verify_mismatch",
        1,
        prefix,
    ), error
    assert "ModuleNotFoundError: No module named 'e000.em0001'" in error["message"]


@pytest.mark.integration
def test_failed_import_of_a_later_cold_event_names_its_own_missing_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """The second of three cold imports names the module missing from env1 ahead of the
    interpreter's error, after the first import succeeds in env0. It builds three
    env trees and starts two interpreters, and took 1.5 s or more in each of
    two local 2-CPU runs, so it runs with the integration tests."""
    install_tiny_venv(tree_dir)
    module = f"envs/env1/{SITE}/e000/em0001.py"
    after_setup(monkeypatch, lambda root: (root / module).unlink())

    code, record = run(
        tmp_path,
        "workflow.python_import",
        {"env_profile": "venv", "events": 3, "cache": "cold"},
        named_paths([], 0.0),
    )

    path = run_dir(tmp_path, record) / module
    prefix = (
        f"{path} is missing, setup wrote it; rank 0 also failed, scenario_error: "
        f"{shlex.quote(sys.executable)} -c "
    )
    error = record["error"]
    assert (code, error["kind"], error["message"][: len(prefix)]) == (
        4,
        "verify_mismatch",
        prefix,
    ), error
    assert "ModuleNotFoundError: No module named 'e000.em0001'" in error["message"]


@pytest.mark.integration
def test_env_verify_names_a_changed_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """A module of the env tree that changes after setup fails the run. The op's
    line that differs, which the phase witnessed first, leads, and verify's
    naming of the module by the tree's manifest follows it. The edit moves the
    module's time on, so the interpreter never loads the bytecode setup compiled
    from the old text. It starts Python children and took 1.5 s or more in each of
    two local 2-CPU runs, so it runs with the integration tests."""
    install_tiny_venv(tree_dir)
    module = f"envs/env0/{SITE}/e000/em0000.py"

    def edit(root: Path) -> None:
        path = root / module
        text, st = path.read_bytes(), path.stat()
        old = text.split(b"EDIT_SLOT = ")[1][:10]
        path.write_bytes(text.replace(old, b'"00000000"'))
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2 * 10**9))

    after_setup(monkeypatch, edit)
    params = {"env_profile": "venv", "events": 1}

    code, record = run(tmp_path, "workflow.python_import", params)

    root = run_dir(tmp_path, record)
    words = (
        re.escape("event 0 on rank 0 printed ")
        + r"4 \d+, the count of the modules it loaded and their EDIT_SLOT sum, not "
        + r"4 \d+ as "
        + re.escape(
            f"{root}/envs/env0/{SITE} holds them; rank 0 also failed, "
            f"verify_mismatch: {root}/{module} differs from the tree manifest "
            "(blake2b)"
        )
    )
    error = record["error"]
    assert (code, error["kind"], re.fullmatch(words, error["message"]) is not None) == (
        4,
        "verify_mismatch",
        True,
    ), error


def test_env_trees_verified_on_rank_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """Rank 0 alone checks the shared env trees against their manifest."""
    install_tiny_venv(tree_dir)
    checked: list[tuple[str, str]] = []
    verify_tree = workflow.verify_tree

    def spy(check: Any, root: str, manifest: Any) -> None:
        checked.append((threading.current_thread().name, root))
        verify_tree(check, root, manifest)

    monkeypatch.setattr(workflow, "verify_tree", spy)
    params = {"env_profile": "venv", "events": 1}

    codes, record = run_ranks(
        "workflow.python_import", tmp_path, params, 2, monkeypatch
    )

    root = f"{tmp_path}/prism-workflow/{record['run_id']}/envs/env0"
    assert (codes, checked) == ([0, 0], [("rank0", root)])


@pytest.mark.parametrize("fail", [False, True], ids=["healthy", "profile-read-fails"])
def test_env_profile_read_failure_reaches_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path, fail: bool
) -> None:
    """When rank 1 fails to read the env profile, both ranks end with its error."""
    install_tiny_venv(tree_dir)
    if fail:
        repo_shape = reposhape.repo_shape

        def read_shape(*args: Any, **kwargs: Any) -> reposhape.RepoShape:
            if threading.current_thread().name == "rank1":
                raise OSError(errno.EIO, "planted profile read failure")
            return repo_shape(*args, **kwargs)

        monkeypatch.setattr(reposhape, "repo_shape", read_shape)

    codes, record = run_ranks(
        "workflow.python_import",
        tmp_path,
        {"env_profile": "venv", "events": 1},
        2,
        monkeypatch,
    )
    if fail:
        assert (codes, record["status"], record["error"], record["phases"]) == (
            [4, 4],
            "failed",
            {
                "kind": "scenario_error",
                "rank": 1,
                "message": "[Errno 5] planted profile read failure",
                "capability": None,
            },
            [],
        )
    else:
        [phase] = record["phases"]
        assert (codes, record["status"], record["error"], phase["ops"]) == (
            [0, 0],
            "ok",
            None,
            2,
        )


def test_env_build_failure_ends_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """When rank 0's build of the env tree fails, every rank raises rank 0's
    error from the step of setup that builds it, so rank 1 never reads the tree
    that rank 0 did not build."""
    install_tiny_venv(tree_dir)

    def fail(root: str, shape: Any, fsync: bool = False) -> None:
        raise OSError(errno.ENOSPC, "No space left on device", root)

    monkeypatch.setattr(reposhape, "build_repo", fail)
    params = {"env_profile": "venv", "events": 1}

    codes, record = run_ranks(
        "workflow.python_import", tmp_path, params, 2, monkeypatch
    )

    root = f"{tmp_path}/prism-workflow/{record['run_id']}/envs/env0"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": f"[Errno 28] No space left on device: '{root}'",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize(
    "made",
    [pytest.param("rank{rank}", id="rank-dir"), pytest.param("path", id="path-dir")],
)
def test_env_setup_failure_of_one_rank_ends_every_rank_with_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tree_dir: Path,
    rank: int,
    made: str,
) -> None:
    """When one rank fails to make its own directory, or the directory of the
    absent path entries, in the setup of an env profile, every rank raises that
    rank's error from the step that builds the env, not a collective mismatch."""
    install_tiny_venv(tree_dir)
    real = os.makedirs
    end = "/" + made.format(rank=rank)

    def makedirs(name: Any, *args: Any, **kwargs: Any) -> None:
        mine = threading.current_thread().name == f"rank{rank}"
        if mine and str(name).endswith(end):
            raise OSError(errno.EIO, "Input/output error", str(name))
        real(name, *args, **kwargs)

    monkeypatch.setattr(os, "makedirs", makedirs)
    params = {"env_profile": "venv", "events": 1, "extra_path_entries": 2}

    codes, record = run_ranks(
        "workflow.python_import", tmp_path, params, 2, monkeypatch
    )

    path = f"{tmp_path}/prism-workflow/{record['run_id']}{end}"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] Input/output error: '{path}'",
            "rank": rank,
            "capability": None,
        },
    )


@pytest.mark.parametrize("scenario", ["workflow.tar", "workflow.git_clone"])
def test_tree_build_failure_ends_every_rank_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """When rank 0's build of the shared tree fails, every rank raises rank 0's
    error from the step of setup that builds it, and no other rank goes on to
    load the manifest that rank 0 never wrote."""

    def fail(root: str, *args: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device", root)

    monkeypatch.setattr(workflow, "build_tree", fail)

    codes, record = run_ranks(scenario, tmp_path, TEN_FILES, 2, monkeypatch)

    root = f"{tmp_path}/prism-workflow/{record['run_id']}/src"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": f"[Errno 28] No space left on device: '{root}'",
            "rank": 0,
            "capability": None,
        },
    )


def test_herd_meets_before_each_op_after_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `herd`, each rank meets the others in one more gather before each op
    after the first, so 2 more at 3 events, and writes the time of each of its
    ops, which holds the op's span and lies in the phase window, to its raw doc of
    the phase. Without `herd` it writes none. Each op starts a shell script in
    place of an interpreter, which keeps the twelve ops cheap."""
    gathers: dict[tuple[bool, str], int] = {}
    gather = TcpHubComm.gather

    def count(self: TcpHubComm, obj: Any, keep_late: bool = False) -> Any:
        key = (herd, threading.current_thread().name)
        gathers[key] = gathers.get(key, 0) + 1
        return gather(self, obj, keep_late)

    monkeypatch.setattr(TcpHubComm, "gather", count)
    records = {}
    for herd in (False, True):
        root = tmp_path / str(herd)
        root.mkdir()
        python = root / "python"
        python.write_text("#!/bin/sh\n")
        python.chmod(0o755)
        params = {"events": 3, "herd": herd, "python": str(python)}
        codes, records[herd] = run_ranks(
            "workflow.python_import", root, params, 2, monkeypatch
        )
        assert codes == [0, 0]

    added = {r: gathers[True, r] - gathers[False, r] for r in ("rank0", "rank1")}
    assert added == {"rank0": 2, "rank1": 2}
    assert not list(tmp_path.glob("False/out/*-workflow"))
    raw = tmp_path / "True" / "out" / f"{records[True]['run_id']}-workflow"
    docs = [json.loads((raw / f"r{r}-import.json").read_text()) for r in (0, 1)]
    op_ns = [ns for doc in docs for ns in doc["op_ns"]]
    phase = records[True]["phases"][0]
    assert [len(doc["op_ns"]) for doc in docs] == [3, 3]
    assert min(op_ns) >= phase["latency"]["min_ns"]
    assert max(op_ns) >= phase["latency"]["max_ns"]
    assert max(sum(doc["op_ns"]) for doc in docs) <= phase["wall_ns"]


@pytest.mark.parametrize(("herd", "starts"), [(True, [2, 2]), (False, [3, 2])])
def test_failed_op_ends_the_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, herd: bool, starts: list[int]
) -> None:
    """When rank 1's second op fails, rank 1 starts no later op. Under `herd`
    neither does rank 0, which learns of the failure before its third op, and
    without `herd` rank 0 runs all three. The record holds rank 1's error."""
    log = tmp_path / "starts"
    python = tmp_path / "python"
    python.write_text(
        "#!/bin/sh\n"
        f"case $PWD in */rank*) echo ${{PWD##*/rank}} >> {log};; esac\n"
        "case $PWD in */rank1) [ -e started ] && exit 1; : > started;; esac\n"
    )
    python.chmod(0o755)
    params = {"events": 3, "herd": herd, "python": str(python)}

    codes, record = run_ranks(
        "workflow.python_import", tmp_path, params, 2, monkeypatch
    )

    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": f"{python} -c 'import json' exited 1",
            "rank": 1,
            "capability": None,
        },
    )
    ranks = log.read_text().split()
    assert [ranks.count("0"), ranks.count("1")] == starts


def test_herd_op_failure_of_any_kind_ends_every_rank_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `herd`, rank 1's second op raises an error that is neither an
    `OSError` nor a `PrismError`, inside its span. Every rank ends with that
    error once the op's step agrees on it, not with a collective mismatch,
    neither rank starts a third op, and each rank's raw doc of the phase holds
    the ops it ended."""
    real = child.run_child
    starts: list[str] = []

    def run_child(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        **kwargs: Any,
    ) -> Any:
        name = threading.current_thread().name
        starts.append(name)
        if name == "rank1" and starts.count(name) == 2:
            with timed or nullcontext():
                raise RuntimeError("planted")
        return real(argv, env, timed, **kwargs)

    monkeypatch.setattr(workflow, "run_child", run_child)
    params = {"events": 3, "herd": True}

    codes, record = run_ranks(
        "workflow.python_import", tmp_path, params, 2, monkeypatch
    )

    assert (codes, record["error"], [starts.count(f"rank{r}") for r in (0, 1)]) == (
        [4, 4],
        {"kind": "scenario_error", "message": "planted", "rank": 1, "capability": None},
        [2, 2],
    )
    # Beside the failure, each rank's raw doc holds the time of each op it ended.
    raw = tmp_path / "out" / f"{record['run_id']}-workflow"
    docs = [json.loads((raw / f"r{r}-import.json").read_text()) for r in (0, 1)]
    assert [len(doc["op_ns"]) for doc in docs] == [2, 1]


@pytest.mark.integration
@pytest.mark.parametrize("holder", [0, 2])
def test_herd_finding_leads_another_ranks_failure_in_its_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path, holder: int
) -> None:
    """Under `herd` on 3 ranks, the `holder` rank's first op prints the wrong
    module count and sum, which the phase judges as wrong data, while rank 1's
    first op raises an error that is neither an `OSError` nor a `PrismError`.
    The op's step carries the finding to rank 0 beside the failure, so every rank
    ends with the holder's `verify_mismatch` and rank 1's error after it. Setup
    builds and compiles an env tree that teardown removes, and two ranks start an
    interpreter, 1.5 to 2.2 s on 2 CPUs, so this runs with the integration
    tests."""
    install_tiny_venv(tree_dir)
    real = child.run_child

    def run_child(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        name = threading.current_thread().name
        if timed is not None and name == "rank1":
            with timed:
                raise RuntimeError("planted")
        run = real(argv, env, timed, *args, **kwargs)
        if timed is not None and name == f"rank{holder}":
            return run._replace(stdout=b"4 0\n")
        return run

    monkeypatch.setattr(workflow, "run_child", run_child)
    params = {"env_profile": "venv", "events": 2, "herd": True}

    codes, record = run_ranks(
        "workflow.python_import", tmp_path, params, 3, monkeypatch
    )

    root = f"{tmp_path}/prism-workflow/{record['run_id']}"
    words = (
        re.escape(f"event 0 on rank {holder} printed 4 0, the count of the modules ")
        + r"it loaded and their EDIT_SLOT sum, not 4 \d+ as "
        + re.escape(
            f"{root}/envs/env0/{SITE} holds them; rank 1 also failed, "
            "scenario_error: planted"
        )
    )
    error = record["error"]
    assert (codes, error["kind"], error["rank"]) == (
        [4, 4, 4],
        "verify_mismatch",
        holder,
    )
    assert re.fullmatch(words, error["message"]), error["message"]


def test_records_without_herd_pool_with_herd_false() -> None:
    """A version 7 record written before `herd` existed shares a cell with one at
    `herd=false`, and one at `herd=true` gets a cell of its own."""
    records = [
        make_record(
            make_phase([(1, 10**9, 0, 5)], name="import"),
            scenario="workflow.python_import",
            params=params,
            started_at=T0 + timedelta(minutes=minute),
        ).model_copy(update={"scenario_version": 7})
        for minute, params in enumerate([{}, {"herd": False}, {"herd": True}])
    ]
    runs = build_summary(records).runs
    label = "workflow.python_import herd={} ranks=1 ext4:/mnt/fixture"
    assert [r.cell_label for r in runs] == [
        label.format("false"),
        label.format("false"),
        label.format("true"),
    ]
    assert runs[0].cell == runs[1].cell != runs[2].cell


@pytest.mark.parametrize(("char", "over"), [("x", 0), ("x", 1), ("\u00e9", 1)])
def test_pythonpath_bounded_by_exec_limit(tmp_path: Path, char: str, over: int) -> None:
    """An environment string of 32 pages or more fails execve with E2BIG, so a
    `PYTHONPATH` that long fails setup with `validation` before any op, and one
    byte shorter runs. The limit counts encoded bytes, so a path of two-byte
    characters fails at half the characters. The path is relative, so it lies on
    the target's mount wherever the test's directory sits, and `x`s pad it to
    exactly `fill` bytes."""
    limit = 32 * os.sysconf("SC_PAGESIZE")
    fill = limit - 1 + over - len("PYTHONPATH=")
    width = len(os.fsencode(char))
    search = char * (fill // width) + "x" * (fill % width)
    params = {"search_path": search, "events": 1}

    code, record = run(tmp_path, "workflow.python_import", params)

    if over:
        assert (code, record["phases"], record["error"]["kind"]) == (
            2,
            [],
            "validation",
        )
        assert record["error"]["message"] == (
            f"the child's PYTHONPATH would make an environment string of {limit} "
            f"bytes, and Linux starts no process with one of {limit} bytes or more; "
            "shorten search_path"
        )
    else:
        assert (code, record["phases"][0]["ops"]) == (0, 1)


def test_env_pythonpath_bounded_on_a_long_target(
    tmp_path: Path, tree_dir: Path
) -> None:
    """With `env_profile`, 1000 absent entries on a target path 100 characters
    longer than the test's directory make a `PYTHONPATH` too long to start a child,
    so setup fails with `validation` before any op."""
    install_tiny_venv(tree_dir)
    deep = tmp_path / ("x" * 100)
    deep.mkdir()
    params = {"env_profile": "venv", "extra_path_entries": 1000, "events": 1}

    code, record = run(deep, "workflow.python_import", params)

    root = run_dir(deep, record)
    entries = [f"{root}/path/p{j:03d}" for j in range(1000)]
    size = len("PYTHONPATH=" + ":".join([*entries, f"{root}/envs/env0/{SITE}"]))
    assert (code, record["phases"], os.listdir(deep / "target")) == (2, [], [])
    assert record["error"] == {
        "kind": "validation",
        "message": f"the child's PYTHONPATH would make an environment string of "
        f"{size} bytes, and Linux starts no process with one of "
        f"{32 * os.sysconf('SC_PAGESIZE')} bytes or more; lower extra_path_entries",
        "rank": 0,
        "capability": None,
    }


def plant_stale_bytecode(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Once setup of `workflow.python_import` has returned, compile `em0000.py` of
    env 0 with another `EDIT_SLOT` into the bytecode the interpreter loads, then
    put the module's text, time, and size back. Return a list that then holds the
    module's own `EDIT_SLOT`."""
    module = f"envs/env0/{SITE}/e000/em0000.py"
    sums: list[int] = []

    def stale(root: Path) -> None:
        path = root / module
        text, st = path.read_bytes(), path.stat()
        old = text.split(b"EDIT_SLOT = ")[1][:10]
        path.write_bytes(text.replace(old, b'"00000000"'))
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
        [pyc] = (root / "pycache").rglob("e000/em0000.*.pyc")
        py_compile.compile(str(path), str(pyc), doraise=True)
        path.write_bytes(text)
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
        sums.append(int(old.strip(b'"'), 16))

    after_setup(monkeypatch, stale)
    return sums


def stale_line(root: Path, slot: int) -> str:
    """The mismatch of event 0, whose op loaded the stale bytecode of
    `plant_stale_bytecode` in place of a module whose `EDIT_SLOT` is `slot`."""
    return (
        f"event 0 on rank 0 printed 4 {4812038730 - slot}, the count of the modules "
        f"it loaded and their EDIT_SLOT sum, not 4 4812038730 as "
        f"{root}/envs/env0/{SITE} holds them"
    )


def test_env_verify_catches_stale_bytecode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """Bytecode of another `EDIT_SLOT` that still matches its module's time and
    size, so the interpreter loads it, fails verify on the op's line, which names
    the site-packages after the absent entry, though the tree matches its
    manifest."""
    install_tiny_venv(tree_dir)
    sums = plant_stale_bytecode(monkeypatch)
    params = {"env_profile": "venv", "events": 2, "extra_path_entries": 1}

    code, record = run(tmp_path, "workflow.python_import", params)

    root = run_dir(tmp_path, record)
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        "verify_mismatch",
        stale_line(root, sums[0]),
    )


def test_stale_line_survives_a_failed_import_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """An op that loaded stale bytecode prints a wrong line, which the phase
    judges as the op ends, and the phase then fails, so no verify runs: the run
    still fails with `verify_mismatch` naming the line."""
    install_tiny_venv(tree_dir)
    sums = plant_stale_bytecode(monkeypatch)
    fail_after_phase(monkeypatch, workflow.PythonImportScenario, "import")
    params = {"env_profile": "venv", "events": 2, "extra_path_entries": 1}

    code, record = run(tmp_path, "workflow.python_import", params)

    root = run_dir(tmp_path, record)
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        "verify_mismatch",
        stale_line(root, sums[0]) + AFTER_PHASE,
    )


@pytest.mark.integration
def test_env_verify_keeps_a_stale_line_over_a_tree_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """When rank 0's read of a module of the env tree fails with EIO, verify still
    checks the ops' lines, and the line of an op that loaded stale bytecode fails
    the run as `verify_mismatch`, with the storage error of the tree joined after
    it. It starts Python children and took 1.5 s or more in each of two local 2-CPU
    runs, so it runs with the integration tests."""
    install_tiny_venv(tree_dir)
    sums = plant_stale_bytecode(monkeypatch)
    unread = f"envs/env0/{SITE}/e000/em0001.py"
    fail_verify_read(monkeypatch, unread)
    params = {"env_profile": "venv", "events": 2, "extra_path_entries": 1}

    code, record = run(tmp_path, "workflow.python_import", params)

    root = run_dir(tmp_path, record)
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        "verify_mismatch",
        (
            f"{stale_line(root, sums[0])}; rank 0 also failed, scenario_error: "
            f"verify faults: read EIO 1, first verify: read of {root}/{unread} "
            "raised EIO; 9 of 10 files checked"
        ),
    )


@pytest.mark.parametrize(
    ("scenario", "durability"),
    [
        ("workflow.tar", "fsync"),
        ("workflow.untar", "fsync"),
        ("workflow.copy_tree", "fsync"),
        pytest.param("workflow.git_clone", None, marks=needs_git),
    ],
)
def test_tree_records_the_durability_its_ops_apply(
    tmp_path: Path, scenario: str, durability: str | None
) -> None:
    """Under `durability=fsync`, a record holds the action its ops apply, and null
    for `workflow.git_clone`, whose git children apply none."""
    params = {"num_files": 2, "total_bytes": 100, "size_distribution": "fixed"}

    code, record = run(
        tmp_path, scenario, {**params, "events": 1, "durability": "fsync"}
    )

    assert (code, record["durability"]) == (0, durability)


@pytest.mark.parametrize(
    ("scenario", "extra", "version"),
    [
        ("workflow.tar", {}, 3),
        ("workflow.tar", {"compression": "gz"}, 3),
        ("workflow.tar", {"cache": "cold"}, 3),
        ("workflow.untar", {}, 4),
        ("workflow.copy_tree", {}, 4),
        ("workflow.copy_tree", {"cache": "cold"}, 4),
        pytest.param("workflow.git_clone", {}, 7, marks=needs_git),
        pytest.param("workflow.git_clone", {"mode": "worktree"}, 7, marks=needs_git),
        pytest.param(
            "workflow.git_clone", {"repo_url": "repo.git"}, 7, marks=needs_git
        ),
    ],
)
def test_tree_record_bounds_the_distinct_data(
    tmp_path: Path, scenario: str, extra: dict[str, Any], version: int
) -> None:
    """Every op writes the same bytes again, so the record bounds the distinct
    bytes by one op's, which every op's output matches, while `bytes` counts each.
    A clone of a `repo_url` counts no bytes, and no seed param sets the repo's, so
    its `data_pattern` is null."""
    params = {**TEN_FILES, "files_per_dir": 4, "events": 3, "keep": True, **extra}
    if "repo_url" in extra:
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "f").write_bytes(b"x" * 100)
        params["repo_url"] = str(tmp_path / extra["repo_url"])
        workflow.commit_tree(str(tmp_path / "src"), params["repo_url"])

    code, record = run(tmp_path, scenario, params)

    [phase] = record["phases"]
    if "repo_url" in extra:
        assert (code, phase["ops"], phase["bytes"]) == (0, 3, 0)
        assert (record["scenario_version"], record["data_pattern"]) == (version, None)
        return
    one = phase["bytes"] // 3
    assert (code, phase["bytes"], record["scenario_version"]) == (0, 3 * one, version)
    assert record["data_pattern"] == f"seeded:0; distinct<={one}"
    rank0 = run_dir(tmp_path, record) / "rank0"
    if scenario == "workflow.tar":
        outputs = [p.read_bytes() for p in sorted(rank0.iterdir())]
        assert [len(o) for o in outputs] == [one] * 3
        assert outputs == [outputs[0]] * 3
    else:
        assert one == TEN_FILES["total_bytes"]


@needs_git
def test_commit_tree_gives_one_commit_id_for_one_tree(tmp_path: Path) -> None:
    """Pin the source commit id so planted faults pick the same object each run."""
    root = tmp_path / "src"
    root.mkdir()
    (root / "f").write_bytes(b"prism\n")

    commit_ids = []
    for name in ("first.git", "second.git"):
        repo = tmp_path / name
        workflow.commit_tree(str(root), str(repo))
        result = subprocess.run(
            ["git", f"--git-dir={repo}", "rev-parse", "main"],
            env=workflow._git_env(),
            check=True,
            capture_output=True,
            text=True,
        )
        commit_ids.append(result.stdout.strip())

    assert commit_ids == [
        "83f6ab77673fcdcf1a95d75d398c09b490f06e73",
        "83f6ab77673fcdcf1a95d75d398c09b490f06e73",
    ]


def test_git_clone_two_file_tree(tmp_path: Path) -> None:
    params = {"num_files": 2, "total_bytes": 100, "size_distribution": "fixed"}

    code, record = run(tmp_path, "workflow.git_clone", {**params, "events": 1})

    assert code == 0, record["error"]
    assert [(p["name"], p["ops"], p["bytes"]) for p in record["phases"]] == [
        ("clone", 1, 100)
    ]


@needs_git
@pytest.mark.parametrize("mode", ["clone", "worktree"])
def test_failed_git_checkout_names_a_changed_setup_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A failed clone or reset names the corrupted repo pack before git's error."""
    scenario = workflow.GitCloneScenario
    setup = scenario.setup
    pack: Path

    def then_flip(self: workflow.GitCloneScenario, *args: Any) -> None:
        nonlocal pack
        setup(self, *args)
        [pack] = Path(self._repos[0], "objects/pack").glob("*.pack")
        pack.chmod(0o600)
        with pack.open("r+b") as stream:
            stream.seek(pack.stat().st_size // 2)
            stream.write(b"\xa5" * 4096)

    monkeypatch.setattr(scenario, "setup", then_flip)
    params = {"mode": mode, "events": 1, "num_files": 1, "total_bytes": "16KiB"}

    code, record = run(tmp_path, GIT_CLONE, params)

    root = run_dir(tmp_path, record)
    git = shlex.quote(str(shutil.which("git")))
    if mode == "clone":
        command = (
            f"clone --quiet --no-hardlinks {shlex.quote(str(root / 'repo.git'))} "
            f"{shlex.quote(str(root / 'rank0/clone0'))}"
        )
    else:
        command = f"-C {shlex.quote(str(root / 'rank0/wt-r0-0'))} reset --hard --quiet"
    message = (
        f"{pack} differs from what setup wrote (blake2b); rank 0 also failed, "
        f"scenario_error: {git} -c core.hooksPath=/dev/null -c checkout.workers=1 "
        f"{command} exited 128"
    )
    error = record["error"]
    assert (code, error["kind"], error["message"].splitlines()[0]) == (
        4,
        "verify_mismatch",
        message,
    ), error


def damage_git_pack(git_dir: Path) -> str:
    """Overwrite the middle of the repository's one pack and keep its size."""
    [pack] = (git_dir / "objects/pack").glob("*.pack")
    size = pack.stat().st_size
    pack.chmod(0o600)
    with pack.open("r+b") as stream:
        stream.seek(size // 2)
        stream.write(b"\xa5" * 4096)
        stream.truncate(size)
    return pack.name


@needs_git
@pytest.mark.parametrize("fault", ["pack", "moved-git", "untouched", "cold-pack"])
def test_verify_judges_each_clone_git_against_its_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Verify names the source file when a clone's pack differs or HEAD is missing,
    and under `cold` the repo of the clone's own event."""
    scenario = workflow.GitCloneScenario
    verify = scenario.verify
    pack_name: str
    clone = "clone1" if fault == "cold-pack" else "clone0"

    def damaged(
        self: workflow.GitCloneScenario, ctx: VerifyContext, params: workflow.GitParams
    ) -> None:
        nonlocal pack_name
        rank_dir = Path(workflow._rank_dir(ctx))
        git_dir = rank_dir / f"{clone}/.git"
        if fault in {"pack", "cold-pack"}:
            pack_name = damage_git_pack(git_dir)
        elif fault == "moved-git":
            git_dir.rename(rank_dir / "moved-git")
        verify(self, ctx, params)

    monkeypatch.setattr(scenario, "verify", damaged)
    params = {"events": 2, "num_files": 1, "total_bytes": "16KiB"}
    if fault == "cold-pack":
        code, record = run(
            tmp_path, GIT_CLONE, {**params, "cache": "cold"}, named_paths([], 0.0)
        )
    else:
        code, record = run(tmp_path, GIT_CLONE, params)

    error = record["error"]
    if fault == "untouched":
        assert (code, error) == (0, None)
        return
    assert code == 4, error
    root = run_dir(tmp_path, record)
    if fault in {"pack", "cold-pack"}:
        repo = "events/repo1.git" if fault == "cold-pack" else "repo.git"
        rel = f"objects/pack/{pack_name}"
        message = (
            f"{root}/rank0/{clone}/.git/{rel} differs from what setup wrote to "
            f"{root}/{repo}/{rel} (blake2b)"
        )
    else:
        message = (
            f"{root}/rank0/clone0/.git/HEAD is missing, setup wrote "
            f"{root}/repo.git/HEAD"
        )
    assert (error["kind"], error["message"]) == ("verify_mismatch", message)


@needs_git
def test_git_verify_counts_each_planned_file_after_a_raise_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over 2 clones of 4 tree files, verify's read of the second tree file of
    clone 0 meets EIO and its read of the third raises EMFILE. The run fails
    with the raise, and the EIO follows as the rank's note with the 1 file it
    checked of all the tree and Git files of both clones, the file whose read
    raised and every file after it counted as skipped."""
    setup = workflow.GitCloneScenario.setup
    total: int

    def count_git(
        self: workflow.GitCloneScenario, ctx: RunContext, params: workflow.GitParams
    ) -> None:
        nonlocal total
        setup(self, ctx, params)
        objects = Path(self._repos[0], "objects")
        copies = 1 + sum(path.is_file() for path in objects.rglob("*"))
        total = params.events * (params.num_files + copies)

    def cloned(path: str) -> bool:
        return "/rank0/clone0/" in path

    monkeypatch.setattr(workflow.GitCloneScenario, "setup", count_git)
    helper = "read_digest_and_close"
    fail_on_call(monkeypatch, workflow, helper, 2, "fault", cloned)
    read = fail_on_call(monkeypatch, workflow, helper, 3, "EMFILE", cloned)
    code, record = run(tmp_path, GIT_CLONE, {**FOUR_FILES, "events": 2})

    tree = run_dir(tmp_path, record) / "rank0" / "clone0" / "d0000"
    assert (code, record["error"]["kind"], record["error"]["message"], read) == (
        4,
        "scenario_error",
        (
            f"open of {tree}/f00000002 {EMFILE_WORDS}; rank 0 also failed, "
            f"scenario_error: verify faults: read EIO 1, first verify: read of "
            f"{tree}/f00000001 raised EIO; 1 of {total} files checked"
        ),
        [f"{tree}/f{i:08d}" for i in range(3)],
    )


@needs_git
@pytest.mark.parametrize("fault", ["pack", "untouched"])
def test_status_verify_judges_each_worktree_git_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Verify names a pack that changed after status ran."""
    scenario = workflow.GitCloneScenario
    run_phase = scenario.run_phase
    pack_name: str

    def then_damage(
        self: workflow.GitCloneScenario, phase: PhaseSpec, ctx: RunContext, *args: Any
    ) -> None:
        nonlocal pack_name
        run_phase(self, phase, ctx, *args)
        if fault == "pack":
            pack_name = damage_git_pack(Path(workflow._rank_dir(ctx), "st0/.git"))

    monkeypatch.setattr(scenario, "run_phase", then_damage)
    code, record = run(tmp_path, GIT_CLONE, STATUS)

    error = record["error"]
    if fault == "untouched":
        assert (code, error) == (0, None)
        return
    assert code == 4, error
    wt = status_dir(tmp_path, record)
    assert (error["kind"], error["message"]) == (
        "verify_mismatch",
        f"{wt}/.git/objects/pack/{pack_name} differs from what setup wrote (blake2b)",
    )


@needs_git
def test_failed_git_clone_with_an_intact_setup_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cloning an intact repo into a nonempty destination reports git's error."""
    scenario = workflow.GitCloneScenario
    setup = scenario.setup

    def then_fill(self: workflow.GitCloneScenario, ctx: RunContext, *args: Any) -> None:
        setup(self, ctx, *args)
        dest = Path(workflow._rank_dir(ctx), "clone0")
        dest.mkdir()
        (dest / "occupied").touch()

    monkeypatch.setattr(scenario, "setup", then_fill)

    code, record = run(
        tmp_path, GIT_CLONE, {"events": 1, "num_files": 1, "total_bytes": 4096}
    )

    root = run_dir(tmp_path, record)
    git = shlex.quote(str(shutil.which("git")))
    message = (
        f"{git} -c core.hooksPath=/dev/null -c checkout.workers=1 clone --quiet "
        f"--no-hardlinks {shlex.quote(str(root / 'repo.git'))} "
        f"{shlex.quote(str(root / 'rank0/clone0'))} exited 128"
    )
    error = record["error"]
    assert (code, error["kind"], error["message"].splitlines()[0]) == (
        4,
        "scenario_error",
        message,
    )


def fail_reads_of(monkeypatch: pytest.MonkeyPatch, suffix: str) -> None:
    """Make each read of a file whose path ends in `suffix`, through
    `workflow.read_and_close`, raise EIO."""

    def bad_read(fd: int) -> Any:
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    def read(name: str | Path, reader: Callable[[int], Any], *a: Any, **k: Any) -> Any:
        return read_and_close(
            name, bad_read if str(name).endswith(suffix) else reader, *a, **k
        )

    monkeypatch.setattr(workflow, "read_and_close", read)


@needs_git
@pytest.mark.parametrize(
    ("mode", "path"),
    [
        pytest.param("clone", "repo.git/HEAD", id="clone"),
        pytest.param(
            "status",
            "rank0/st0/.git/HEAD",
            id="status",
            marks=pytest.mark.integration,
        ),
    ],
)
def test_git_setup_reads_back_each_file_of_its_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, path: str
) -> None:
    """Setup reports an EIO reading the HEAD of its repo, or in status mode of its
    worktree's `.git`, before any phase runs. The status case also clones and
    refreshes a worktree and took 1.5 s or more in each of two local 2-CPU runs, so
    it runs with the integration tests."""
    fail_reads_of(monkeypatch, "/" + path)
    params = {"mode": mode, "events": 1, "num_files": 1, "total_bytes": 4096}

    code, record = run(tmp_path, GIT_CLONE, params)

    root = run_dir(tmp_path, record)
    error = record["error"]
    assert (code, record["phases"]) == (4, [])
    assert (error["kind"], error["message"]) == (
        "io_error",
        f"read of {root}/{path} raised EIO",
    )


def run_two_spellings(
    tmp_path: Path, params: dict[str, Any]
) -> tuple[dict[int, int], dict[str, Any]]:
    """Run `workflow.git_clone` with `params` on two thread ranks whose target
    `${TGT}` names `tmp_path/target` on rank 0 and `tmp_path/alias`, a symlink to it,
    on rank 1, and return each rank's exit code and the record."""
    target, alias = tmp_path / "target", tmp_path / "alias"
    target.mkdir()
    alias.symlink_to(target, target_is_directory=True)

    def rank_main(rank: int, rdzv: str) -> int:
        env = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": "2",
            "PRISM_LOCAL_RANK": str(rank),
            "PRISM_LOCAL_WORLD_SIZE": "2",
            "PRISM_RDZV": rdzv,
            "TGT": str(target if rank == 0 else alias),
        }
        return run_job(GIT_CLONE, "${TGT}", params, tmp_path / "out", environ=env)

    codes = run_thread_ranks(2, rank_main)
    [path] = (tmp_path / "out").glob("*.json")
    return codes, json.loads(path.read_text())


@needs_git
def test_failed_repo_url_clone_reports_gits_error(tmp_path: Path) -> None:
    """A failed `repo_url` clone, of which setup kept no file, reports git's error."""
    absent = tmp_path / "absent.git"

    code, record = run(tmp_path, GIT_CLONE, {"repo_url": str(absent), "events": 1})

    root = run_dir(tmp_path, record)
    git = shlex.quote(str(shutil.which("git")))
    message = (
        f"{git} -c core.hooksPath=/dev/null -c checkout.workers=1 clone --quiet "
        f"--no-hardlinks {shlex.quote(str(absent))} "
        f"{shlex.quote(str(root / 'rank0/clone0'))} exited 128"
    )
    error = record["error"]
    assert (code, error["kind"], error["message"].splitlines()[0]) == (
        4,
        "scenario_error",
        message,
    )


@needs_git
def test_failed_clone_on_a_rank_that_names_the_target_through_a_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1 reaches the target through a symlink, and its clone into an occupied
    directory keeps git's error, since the repo it rereads is intact."""
    scenario = workflow.GitCloneScenario
    setup = scenario.setup

    def then_fill(self: workflow.GitCloneScenario, ctx: RunContext, *args: Any) -> None:
        setup(self, ctx, *args)
        if ctx.rank.rank == 1:
            dest = Path(workflow._rank_dir(ctx), "clone0")
            dest.mkdir()
            (dest / "occupied").touch()

    monkeypatch.setattr(scenario, "setup", then_fill)
    codes, record = run_two_spellings(
        tmp_path, {"events": 1, "num_files": 1, "total_bytes": 4096}
    )

    alias_run = tmp_path / "alias" / "prism-workflow" / record["run_id"]
    git = shlex.quote(str(shutil.which("git")))
    message = (
        f"{git} -c core.hooksPath=/dev/null -c checkout.workers=1 clone --quiet "
        f"--no-hardlinks {shlex.quote(str(alias_run / 'repo.git'))} "
        f"{shlex.quote(str(alias_run / 'rank1/clone0'))} exited 128"
    )
    error = record["error"]
    assert codes == {0: 4, 1: 4}
    assert (error["kind"], error["rank"], error["message"].splitlines()[0]) == (
        "scenario_error",
        1,
        message,
    ), error


@needs_git
def test_failed_reset_names_a_changed_worktree_file_by_the_ranks_own_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1 reaches the target through a symlink, and a reset that fails on its
    changed worktree HEAD names that file, as rank 1 spells it, ahead of git's error."""
    scenario = workflow.GitCloneScenario
    setup = scenario.setup

    def then_change(
        self: workflow.GitCloneScenario, ctx: RunContext, *args: Any
    ) -> None:
        setup(self, ctx, *args)
        if ctx.rank.rank == 1:
            head = Path(self._repos[0], "worktrees/wt-r1-0/HEAD")
            head.write_bytes(b"x" * head.stat().st_size)

    monkeypatch.setattr(scenario, "setup", then_change)
    params = {"mode": "worktree", "events": 1, "num_files": 1, "total_bytes": "16KiB"}
    codes, record = run_two_spellings(tmp_path, params)

    alias_run = tmp_path / "alias" / "prism-workflow" / record["run_id"]
    git = shlex.quote(str(shutil.which("git")))
    message = (
        f"{alias_run}/repo.git/worktrees/wt-r1-0/HEAD differs from what setup wrote "
        f"(blake2b); rank 1 also failed, scenario_error: {git} "
        "-c core.hooksPath=/dev/null -c checkout.workers=1 "
        f"-C {shlex.quote(str(alias_run / 'rank1/wt-r1-0'))} reset --hard --quiet "
        "exited 128"
    )
    error = record["error"]
    assert codes == {0: 4, 1: 4}
    assert (error["kind"], error["rank"], error["message"].splitlines()[0]) == (
        "verify_mismatch",
        1,
        message,
    ), error


def fail_second_timed_child(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run each child for real, then raise ChildFailed after the second timed child."""
    ops = 0

    def fail_second_op(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        stdin: bytes = b"",
        **kwargs: Any,
    ) -> child.ChildRun:
        nonlocal ops
        result = child.run_child(argv, env, timed, stdin, **kwargs)
        if timed is not None:
            ops += 1
            if ops == 2:
                raise child.ChildFailed(
                    result._replace(code=1), f"{shlex.join(argv)} exited 1", held=False
                )
        return result

    monkeypatch.setattr(workflow, "run_child", fail_second_op)


@pytest.mark.integration
@needs_git
@pytest.mark.parametrize("mode", ["worktree", "status"])
def test_failed_op_of_a_later_cold_event_rereads_its_own_git_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A failed reset or status on the second cold input reports git's error
    when that input matches what setup wrote. Its cases start git children over
    two cold inputs and took 1.5 s or more in each of two local 2-CPU runs, so
    they run with the integration tests."""
    fail_second_timed_child(monkeypatch)
    params = {
        "mode": mode,
        "events": 2,
        "cache": "cold",
        "num_files": 1,
        "total_bytes": 4096,
    }
    code, record = run(tmp_path, GIT_CLONE, params, named_paths([], 0.0))

    root = run_dir(tmp_path, record)
    git = shlex.quote(str(shutil.which("git")))
    if mode == "worktree":
        path = shlex.quote(str(root / "rank0/wt-r0-1"))
        message = (
            f"{git} -c core.hooksPath=/dev/null -c checkout.workers=1 "
            f"-C {path} reset --hard --quiet exited 1"
        )
    else:
        path = shlex.quote(str(root / "rank0/st1"))
        message = f"{git} -C {path} status --porcelain exited 1"
    error = record["error"]
    assert (code, error["kind"], error["message"]) == (4, "scenario_error", message)


@pytest.mark.integration
@needs_git
@pytest.mark.parametrize("mode", ["clone", "worktree", "status"])
def test_failed_op_of_a_later_cold_event_names_its_own_changed_git_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A failed clone, reset, or status on the second of three cold inputs names the
    file of that input that changed since setup wrote it, ahead of git's error. Its
    cases start git children over three cold inputs and took 1.5 s or more in each of
    two local 2-CPU runs, so they run with the integration tests."""
    scenario = workflow.GitCloneScenario
    setup = scenario.setup
    pack: Path

    def then_flip(self: workflow.GitCloneScenario, *args: Any) -> None:
        nonlocal pack
        setup(self, *args)
        if mode == "status":
            with Path(self._worktrees[1], ".git/index").open("r+b") as stream:
                stream.write(bytes(12))
        else:
            [pack] = Path(self._repos[1], "objects/pack").glob("*.pack")
            pack.chmod(0o600)
            with pack.open("r+b") as stream:
                stream.seek(pack.stat().st_size // 2)
                stream.write(b"\xa5" * 4096)

    monkeypatch.setattr(scenario, "setup", then_flip)
    params = {
        "mode": mode,
        "events": 3,
        "cache": "cold",
        "num_files": 1,
        "total_bytes": "16KiB",
    }
    code, record = run(tmp_path, GIT_CLONE, params, named_paths([], 0.0))

    root = run_dir(tmp_path, record)
    git = shlex.quote(str(shutil.which("git")))
    if mode == "status":
        wt = root / "rank0/st1"
        changed = wt / ".git/index"
        command = f"{git} -C {shlex.quote(str(wt))} status --porcelain"
    else:
        repo = root / "events/repo1.git"
        changed = repo / "objects/pack" / pack.name
        config = "-c core.hooksPath=/dev/null -c checkout.workers=1"
        if mode == "clone":
            command = (
                f"{git} {config} clone --quiet --no-hardlinks {shlex.quote(str(repo))} "
                f"{shlex.quote(str(root / 'rank0/clone1'))}"
            )
        else:
            wt = root / "rank0/wt-r0-1"
            command = f"{git} {config} -C {shlex.quote(str(wt))} reset --hard --quiet"
    message = (
        f"{changed} differs from what setup wrote (blake2b); rank 0 also failed, "
        f"scenario_error: {command} exited 128"
    )
    error = record["error"]
    assert (code, error["kind"], error["message"].splitlines()[0]) == (
        4,
        "verify_mismatch",
        message,
    )


@needs_git
def test_storage_error_of_a_failed_status_reread_counts_files_apart_from_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A storage error on the reread of a failed status's `.git` counts the files
    that setup wrote apart from the outputs of the statuses before it."""
    fail_second_timed_child(monkeypatch)
    scenario = workflow.GitCloneScenario
    setup = scenario.setup
    kept: int

    def then_fail_read(self: workflow.GitCloneScenario, *args: Any) -> None:
        nonlocal kept
        setup(self, *args)
        git_dir = Path(self._worktrees[0], ".git")
        kept = sum(path.is_file() for path in git_dir.rglob("*"))
        fail_reads_of(monkeypatch, "/rank0/st0/.git/HEAD")

    monkeypatch.setattr(scenario, "setup", then_fail_read)

    code, record = run(tmp_path, GIT_CLONE, STATUS)

    wt = status_dir(tmp_path, record)
    git = shlex.quote(str(shutil.which("git")))
    error = record["error"]
    assert (code, error["kind"], error["message"]) == (
        4,
        "scenario_error",
        (
            f"{git} -C {shlex.quote(str(wt))} status --porcelain exited 1; "
            "rank 0 also failed, io_error: status faults: read EIO 1, "
            f"first status: read of {wt}/.git/HEAD raised EIO; "
            f"1 of 1 outputs, {kept - 1} of {kept} files checked"
        ),
    ), error


def test_storage_error_of_a_failed_import_reread_counts_files_apart_from_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """A storage error on the reread of a failed import's env tree and bytecode
    counts those files apart from the outputs of the imports."""
    install_tiny_venv(tree_dir)
    module = f"envs/env0/{SITE}/e000/em0001.py"
    fail_second_timed_child(monkeypatch)
    after_setup(monkeypatch, lambda _: fail_reads_of(monkeypatch, "/" + module))

    code, record = run(
        tmp_path, "workflow.python_import", {"env_profile": "venv", "events": 2}
    )

    root = run_dir(tmp_path, record)
    error = record["error"]
    head, _, tail = error["message"].partition(" exited 1; ")
    assert (
        code,
        error["kind"],
        head.startswith(f"{shlex.quote(sys.executable)} -c "),
        tail,
    ) == (
        4,
        "scenario_error",
        True,
        (
            "rank 0 also failed, io_error: import faults: read EIO 1, "
            f"first import: read of {root}/{module} raised EIO; "
            "2 of 2 outputs, 15 of 16 files checked"
        ),
    ), error


def test_failed_import_reread_counts_compiled_files_skipped_after_emfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """An EMFILE during the source reread of a failed import counts the remaining
    source and compiled files as skipped."""
    install_tiny_venv(tree_dir)
    setup = workflow.PythonImportScenario.setup
    first: str
    second: str

    def then_exit(
        self: workflow.PythonImportScenario, ctx: RunContext, params: PythonImportParams
    ) -> None:
        nonlocal first, second
        setup(self, ctx, params)
        self._program = "raise SystemExit(3)"
        root = f"{workflow._run_dir(ctx)}/envs/env0"
        manifest = workflow.read_manifest(root)
        first, second = (f"{root}/{file.path}" for file in manifest.files[:2])
        faults = {first: errno.EIO, second: errno.EMFILE}

        def read(
            name: str | Path, reader: Callable[[int], Any], *args: Any, **kwargs: Any
        ) -> Any:
            read_errno = faults.get(os.fspath(name))
            if read_errno is None:
                return read_and_close(name, reader, *args, **kwargs)

            def bad_read(_fd: int) -> None:
                raise OSError(read_errno, os.strerror(read_errno))

            return read_and_close(name, bad_read, *args, **kwargs)

        monkeypatch.setattr(workflow, "read_and_close", read)

    monkeypatch.setattr(workflow.PythonImportScenario, "setup", then_exit)

    code, record = run(
        tmp_path, "workflow.python_import", {"env_profile": "venv", "events": 1}
    )

    cmd = f"{shlex.quote(sys.executable)} -c 'raise SystemExit(3)' exited 3"
    error = record["error"]
    assert (code, error["kind"], error["message"]) == (
        4,
        "scenario_error",
        (
            f"{cmd}; read of {second} {EMFILE_WORDS}; "
            "rank 0 also failed, io_error: import faults: read EIO 1, "
            f"first import: read of {first} raised EIO; "
            "1 of 1 outputs, 0 of 16 files checked"
        ),
    ), error


def test_import_setup_reports_a_compiled_module_read_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree_dir: Path
) -> None:
    """An EIO reading back a compiled module fails setup before any op runs."""
    install_tiny_venv(tree_dir)
    rel = f"e000/__init__.{sys.implementation.cache_tag}.pyc"
    fail_reads_of(monkeypatch, f"/{rel}")

    code, record = run(
        tmp_path, "workflow.python_import", {"env_profile": "venv", "events": 1}
    )

    mirror = import_pyc_mirror(run_dir(tmp_path, record))
    error = record["error"]
    assert (code, record["phases"]) == (4, []), error
    assert (error["kind"], error["message"]) == (
        "io_error",
        f"read of {mirror}/{rel} raised EIO",
    )


@pytest.mark.integration
def test_git_clone_records_its_children(tmp_path: Path) -> None:
    """Each clone is one git child, which writes at least the 16 KiB tree. It starts
    git children and took 1.5 s or more in each of two local 2-CPU runs, so it runs
    with the integration tests."""
    params = {"events": 2, "num_files": 4, "total_bytes": "16KiB"}

    code, record = run(tmp_path, "workflow.git_clone", params)

    assert code == 0, record["error"]
    [child] = [p["child"] for p in record["phases"]]
    assert (child["children"], child["exit_codes"]) == (2, {"0": 2})
    assert child["user_us"] + child["system_us"] > 0
    if sys.platform == "linux":
        assert child["io"]["wchar"] >= 16384, child


@needs_git
def test_index_stats_reads_version_2(tmp_path: Path) -> None:
    """Paths of 1, 2, and 5 bytes take 1, 8, and 5 NULs of padding, so a wrong
    padding misreads the entries after them."""
    workflow.run_git("init", "--quiet", str(tmp_path))
    (tmp_path / "dir").mkdir()
    for name, data in (("a", b"abc"), ("bb", b"hello"), ("dir/c", b"")):
        (tmp_path / name).write_bytes(data)
        os.utime(tmp_path / name, ns=(1_600_000_000_123_456_789,) * 2)
    workflow.run_git("-C", str(tmp_path), "-c", "index.version=2", "add", ".")

    index = tmp_path / ".git" / "index"
    stats = workflow.index_stats(str(index), index.read_bytes())

    def ctime(name: str) -> tuple[int, int]:
        return divmod(os.lstat(tmp_path / name).st_ctime_ns, 10**9)

    mtime = (1_600_000_000, 123_456_789)
    assert stats == {
        "a": (*ctime("a"), *mtime, 3),
        "bb": (*ctime("bb"), *mtime, 5),
        "dir/c": (*ctime("dir/c"), *mtime, 0),
    }


@needs_git
def test_index_stats_refuses_another_version(tmp_path: Path) -> None:
    workflow.run_git("init", "--quiet", str(tmp_path))
    (tmp_path / "a").write_bytes(b"abc")
    workflow.run_git("-C", str(tmp_path), "add", "a")
    workflow.run_git("-C", str(tmp_path), "update-index", "--index-version", "4")
    index = str(tmp_path / ".git" / "index")

    with pytest.raises(ScenarioError) as raised:
        workflow.index_stats(index, Path(index).read_bytes())

    assert str(raised.value) == (
        f"{index} is not a version 2 git index, which index=fresh and stale need"
    )


@pytest.mark.parametrize(
    ("size", "cached"),
    [(0, 0), (7, 7), (2**32 - 1, 2**32 - 1), (2**32, 0x80000000), (2**32 + 7, 7)],
)
def test_index_size_truncates_as_git_does(size: int, cached: int) -> None:
    assert workflow.index_size(size) == cached


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"mode": "status", "repo_url": "x"}, "mode=status needs the local repo"),
        ({"index": "stale"}, "index=stale needs mode=status"),
        (
            {"mode": "status", "checkout_workers": 4},
            "checkout_workers does not apply to mode=status",
        ),
    ],
)
def test_status_params_refused(params: dict[str, Any], message: str) -> None:
    with pytest.raises(UsageError, match=message):
        validate_model(workflow.GitParams, params, "params")


STATUS = {"mode": "status", "num_files": 4, "total_bytes": 4096, "events": 2}


def status_dir(tmp_path: Path, record: dict[str, Any]) -> Path:
    return run_dir(tmp_path, record) / "rank0" / "st0"


@needs_git
@pytest.mark.parametrize(
    ("index", "matched", "moved_s"), [("fresh", 4, 0), ("stale", 0, 1)]
)
def test_status_index_states(
    tmp_path: Path, index: str, matched: int, moved_s: int
) -> None:
    """Setup sets every file's times 10 s back on the wall clock and refreshes the
    index, which caches those times, and `stale` then moves them 1 s on. Two
    statuses, each one git child, leave the index as setup left it, which verify
    checks, and each rank's raw doc counts the entries that matched their files."""
    params = {**STATUS, "index": index, "keep": True}

    started = time.time_ns()
    code, record = run(tmp_path, GIT_CLONE, params)
    ended = time.time_ns()

    assert code == 0, record["error"]
    [phase] = record["phases"]
    assert (phase["name"], phase["ops"], phase["bytes"]) == ("status", 2, 0)
    assert phase["child"]["children"] == 2
    [raw] = [s["path"] for s in record["side_files"] if s["kind"] == "raw"]
    doc = json.loads((tmp_path / "out" / raw).read_text())
    assert doc == {"entries": 4, "matched": matched}
    worktree = status_dir(tmp_path, record)
    index_path = worktree / ".git" / "index"
    stats = workflow.index_stats(str(index_path), index_path.read_bytes())
    _, _, sec, nsec, _ = stats["d0000/f00000000"]
    cached = sec * 10**9 + nsec
    assert started - 10 * 10**9 <= cached <= ended - 10 * 10**9
    tracked = worktree / "d0000" / "f00000000"
    assert tracked.stat().st_mtime_ns - cached == moved_s * 10**9


def _skip_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    git = workflow.run_git
    monkeypatch.setattr(
        workflow, "run_git", lambda *a: b"" if "update-index" in a else git(*a)
    )


def _move_ctimes(monkeypatch: pytest.MonkeyPatch) -> None:
    git = workflow.run_git

    def run_git(*args: str) -> bytes:
        out = git(*args)
        if "update-index" in args:
            for path in Path(args[args.index("-C") + 1]).glob("d*/*"):
                path.chmod(path.stat().st_mode)
        return out

    monkeypatch.setattr(workflow, "run_git", run_git)


def _index_in_the_files_second(monkeypatch: pytest.MonkeyPatch) -> None:
    git = workflow.run_git

    def run_git(*args: str) -> bytes:
        out = git(*args)
        if "update-index" in args:
            worktree = Path(args[args.index("-C") + 1])
            sec = (worktree / "d0000" / "f00000000").stat().st_mtime_ns // 10**9
            last_ns = sec * 10**9 + 999_999_999
            os.utime(worktree / ".git" / "index", ns=(last_ns, last_ns))
        return out

    monkeypatch.setattr(workflow, "run_git", run_git)


def _times_ahead(monkeypatch: pytest.MonkeyPatch) -> None:
    now = time.time_ns
    monkeypatch.setattr(time, "time_ns", lambda: now() + 11 * 10**9)


def _skip_stale_times(monkeypatch: pytest.MonkeyPatch) -> None:
    utime = os.utime
    first: list[tuple[int, int]] = []

    def backdate_only(path: Any, *, ns: tuple[int, int]) -> None:
        # The capability probes, which run before setup, set a time of their own.
        if "/.prism-cap-" in str(path):
            return utime(path, ns=ns)
        if not first:
            first.append(ns)
        if ns == first[0]:
            utime(path, ns=ns)

    monkeypatch.setattr(os, "utime", backdate_only)


NOT_FRESH = (
    "4 of 4 entries do not match their files after the refresh, so index=fresh is "
    "not fresh"
)


@needs_git
@pytest.mark.parametrize(
    ("index", "plant", "message"),
    [
        pytest.param("fresh", _skip_refresh, NOT_FRESH, id="no-refresh"),
        pytest.param("fresh", _move_ctimes, NOT_FRESH, id="ctime-moved"),
        pytest.param(
            "fresh",
            _times_ahead,
            NOT_FRESH,
            id="racily-clean",
            marks=pytest.mark.integration,
        ),
        pytest.param("fresh", _index_in_the_files_second, NOT_FRESH, id="same-second"),
        pytest.param(
            "stale",
            _skip_stale_times,
            "4 of 4 entries still match their files, so index=stale is not stale",
            id="times-kept",
        ),
    ],
)
def test_status_setup_refuses_an_index_in_another_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    index: str,
    plant: Callable[[pytest.MonkeyPatch], None],
    message: str,
) -> None:
    """Setup reads each index back and fails unless every entry matches its file,
    or none does under `stale`. An entry matches when its cached ctime, mtime, and
    size equal the file's and its mtime is older than the index, as git trusts
    it, so a file written in the second the index was written does not match. Its
    `racily-clean` case starts git children and took 1.5 s or more in each of two
    local 2-CPU runs, so it runs with the integration tests."""
    plant(monkeypatch)

    code, record = run(tmp_path, GIT_CLONE, {**STATUS, "index": index})

    index_path = status_dir(tmp_path, record) / ".git" / "index"
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        "scenario_error",
        f"{index_path}: {message}",
    )


@pytest.mark.integration
@needs_git
def test_status_setup_trusts_a_file_of_4_gib_or_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A version 2 index caches the low 32 bits of a file's size, so a tracked file
    that stats 4 GiB larger than its cached size still matches. It starts git
    children and took 1.5 s or more in each of two local 2-CPU runs, so it runs with
    the integration tests."""
    lstat = os.lstat

    def larger(path: Any, **kwargs: Any) -> Any:
        st = lstat(path, **kwargs)
        if "/d0000/" not in str(path):
            return st
        fields = list(st)
        fields[stat.ST_SIZE] += 2**32
        ns = ("st_atime_ns", "st_mtime_ns", "st_ctime_ns")
        return os.stat_result(fields, {k: getattr(st, k) for k in ns})

    monkeypatch.setattr(os, "lstat", larger)

    code, record = run(tmp_path, GIT_CLONE, STATUS)

    [raw] = [s["path"] for s in record["side_files"] if s["kind"] == "raw"]
    doc = json.loads((tmp_path / "out" / raw).read_text())
    assert (code, doc) == (0, {"entries": 4, "matched": 4})


@pytest.mark.integration
@needs_git
def test_status_runs_without_optional_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An op runs the git that setup found, `git status --porcelain` in the
    worktree, with `GIT_OPTIONAL_LOCKS=0`, no global or system config, and `HOME` at
    `rank0/home`. It starts git children and took 1.5 s or more in each of two local
    2-CPU runs, so it runs with the integration tests."""
    ran: list[tuple[list[str], Mapping[str, str]]] = []
    run_child = child.run_child

    def spy(
        argv: list[str], env: Mapping[str, str], op: Any = None, *a: Any, **k: Any
    ) -> Any:
        if op is not None:
            ran.append((argv, env))
        return run_child(argv, env, op, *a, **k)

    monkeypatch.setattr(workflow, "run_child", spy)

    code, record = run(tmp_path, GIT_CLONE, {**STATUS, "events": 1})

    [(argv, env)] = ran
    wt = str(status_dir(tmp_path, record))
    git = shutil.which("git")
    assert (code, argv) == (0, [git, "-C", wt, "status", "--porcelain"])
    keys = ("GIT_OPTIONAL_LOCKS", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM", "HOME")
    home = str(run_dir(tmp_path, record) / "rank0" / "home")
    assert [env[k] for k in keys] == ["0", "/dev/null", "1", home]


@pytest.mark.integration
@needs_git
def test_git_writing_home_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A git that writes a file under `HOME`, as a site git wrapper that keeps its
    own state there does, finds no directory there in an op: the rank directory
    holds only the clones, and teardown leaves nothing on the target. It starts git
    children and took 1.5 s or more in each of two local 2-CPU runs, so it runs with
    the integration tests."""
    home, shim = tmp_path / "home", tmp_path / "shim"
    home.mkdir()
    shim.mkdir()
    (shim / "git").write_text(
        "#!/bin/sh\n"
        'touch "$HOME/.scm.sqlite" 2>/dev/null\n'
        f'exec {shutil.which("git")} "$@"\n'
    )
    (shim / "git").chmod(0o755)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{shim}{os.pathsep}{os.environ['PATH']}")

    code, record = run(tmp_path, GIT_CLONE, {**TEN_FILES, "events": 2, "keep": True})

    root = run_dir(tmp_path, record)
    assert (code, sorted(os.listdir(root / "rank0"))) == (0, ["clone0", "clone1"])
    assert not (root / "rank0" / "home").exists()

    (tmp_path / "again").mkdir()
    code, record = run(tmp_path / "again", GIT_CLONE, {**TEN_FILES, "events": 2})

    assert (code, os.listdir(tmp_path / "again" / "target")) == (0, [])


def _flip(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[0] ^= 0xFF
    path.write_bytes(data)


REWRITTEN = (
    "{index} changed during the phase; git 2.15 or later never rewrites it under "
    "GIT_OPTIONAL_LOCKS=0"
)
CHANGED = (
    '{wt}: git status reported changes, 1 in all, first {wt}/d0000/f00000001 (" M")'
)
ALSO = "; rank 0 also failed, verify_mismatch: "
"""What follows the status a phase judged when verify then finds the change."""


@needs_git
def test_failed_git_status_names_a_changed_setup_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed status names a corrupted index before git's error."""
    scenario = workflow.GitCloneScenario
    setup = scenario.setup

    def then_flip(self: workflow.GitCloneScenario, *args: Any) -> None:
        setup(self, *args)
        with Path(self._worktrees[0], ".git/index").open("r+b") as stream:
            stream.write(bytes(12))

    monkeypatch.setattr(scenario, "setup", then_flip)

    code, record = run(tmp_path, GIT_CLONE, {**STATUS, "events": 1})

    wt = status_dir(tmp_path, record)
    git = shlex.quote(str(shutil.which("git")))
    message = (
        f"{wt}/.git/index differs from what setup wrote (blake2b); rank 0 also failed, "
        f"scenario_error: {git} -C {shlex.quote(str(wt))} status --porcelain exited 128"
    )
    error = record["error"]
    assert (code, error["kind"], error["message"].splitlines()[0]) == (
        4,
        "verify_mismatch",
        message,
    )


@needs_git
def test_failed_status_on_rank_1_names_its_own_changed_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only rank 1's status index changed after setup, and rank 1's failed status
    names that index, as rank 1 spells it, ahead of git's error."""
    scenario = workflow.GitCloneScenario
    setup = scenario.setup

    def then_flip(self: workflow.GitCloneScenario, ctx: RunContext, *args: Any) -> None:
        setup(self, ctx, *args)
        if ctx.rank.rank == 1:
            with Path(self._worktrees[0], ".git/index").open("r+b") as stream:
                stream.write(bytes(12))

    monkeypatch.setattr(scenario, "setup", then_flip)
    codes, record = run_ranks(
        GIT_CLONE, tmp_path, {**STATUS, "events": 1}, 2, monkeypatch
    )

    wt = tmp_path / "prism-workflow" / record["run_id"] / "rank1/st0"
    git = shlex.quote(str(shutil.which("git")))
    message = (
        f"{wt}/.git/index differs from what setup wrote (blake2b); rank 1 also failed, "
        f"scenario_error: {git} -C {shlex.quote(str(wt))} status --porcelain exited 128"
    )
    error = record["error"]
    assert (codes, error["kind"], error["rank"], error["message"].splitlines()[0]) == (
        [4, 4],
        "verify_mismatch",
        1,
        message,
    ), error


@pytest.mark.integration
@needs_git
@pytest.mark.parametrize(
    ("flip", "found"),
    [
        pytest.param(False, REWRITTEN, id="index"),
        pytest.param(True, CHANGED + ALSO + REWRITTEN, id="both"),
    ],
)
def test_status_verify_finds_a_rewritten_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flip: bool, found: str
) -> None:
    """Without `GIT_OPTIONAL_LOCKS=0`, the first status refreshes a stale index, so
    verify finds the index changed, after a status that printed a path, which the
    phase judged first. Each case starts git children and took 1.5 s or more in each
    of two local 2-CPU runs, so it runs with the integration tests."""
    run_child = child.run_child

    def unlocked(argv: list[str], env: Mapping[str, str], *a: Any, **k: Any) -> Any:
        env = {n: v for n, v in env.items() if n != "GIT_OPTIONAL_LOCKS"}
        return run_child(argv, env, *a, **k)

    monkeypatch.setattr(workflow, "run_child", unlocked)
    scenario = workflow.GitCloneScenario
    setup = scenario.setup

    def then_flip(self: Any, *args: Any) -> None:
        setup(self, *args)
        _flip(Path(self._worktrees[0], "d0000", "f00000001"))

    if flip:
        monkeypatch.setattr(scenario, "setup", then_flip)

    code, record = run(tmp_path, GIT_CLONE, {**STATUS, "index": "stale"})

    wt = status_dir(tmp_path, record)
    message = found.format(wt=wt, index=wt / ".git" / "index")
    assert (code, record["error"]["message"]) == (4, message)


@pytest.mark.integration
@needs_git
@pytest.mark.parametrize(
    ("stage", "found"),
    [
        pytest.param(
            "setup",
            CHANGED + ALSO + "{wt}/d0000/f00000001 differs from the tree manifest "
            "(blake2b)",
            id="status",
        ),
        pytest.param("setup", CHANGED + AFTER_PHASE, id="status-failed-phase"),
        pytest.param(
            "run_phase",
            "{wt}/d0000/f00000001 differs from the tree manifest (blake2b)",
            id="tree",
        ),
    ],
)
def test_status_verify_finds_a_changed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, found: str
) -> None:
    """A file changed before the phase shows in the status, whose first printed
    path the phase names as the op ends, and verify's check of every file against
    the manifest finds the file after it. So the run still names that path when
    the phase then fails and no verify runs. One changed after the phase, which no
    status saw, fails the check of every file against the manifest. Each case starts
    git children and took 1.5 s or more in each of two local 2-CPU runs, so it runs
    with the integration tests."""
    scenario = workflow.GitCloneScenario
    step = getattr(scenario, stage)

    def then_flip(self: Any, *args: Any) -> None:
        step(self, *args)
        _flip(Path(self._worktrees[0], "d0000", "f00000001"))

    monkeypatch.setattr(scenario, stage, then_flip)
    if found.endswith(AFTER_PHASE):
        fail_after_phase(monkeypatch, scenario, "status")

    code, record = run(tmp_path, GIT_CLONE, {**STATUS, "index": "stale"})

    wt = status_dir(tmp_path, record)
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        "verify_mismatch",
        found.format(wt=wt),
    )


CUT_INDEX = "verify faults: read EIO 1, first verify: read of {index} raised EIO"
"""The fault of verify's read of the git index at `index` that failed with EIO."""


@needs_git
@pytest.mark.parametrize(
    ("held", "kind", "words"),
    [
        pytest.param(
            b"DIRC\x00\x00\x00\x02",
            "scenario_error",
            CUT_INDEX + "; {read} of {total} files checked",
            id="same",
        ),
        pytest.param(
            b"xIRC\x00\x00\x00\x02",
            "verify_mismatch",
            "{index} changed during the phase, before read of {index} raised EIO; "
            + CUT_INDEX
            + "; {read} of {total} files checked",
            id="differs",
        ),
    ],
)
def test_status_verify_judges_the_bytes_a_cut_index_read_got(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    held: bytes,
    kind: str,
    words: str,
) -> None:
    """Verify's read of the index gets 8 bytes and then fails with EIO, and the
    fault counts. When the index that setup left, a version 2 index, does not
    start with those bytes, they show a change, which fails the run as wrong
    data, and the index counts as checked. When it starts with them, the index
    counts as unread."""
    real = read_whole_and_close
    setup = workflow.GitCloneScenario.setup
    total: int

    def count_git(
        self: workflow.GitCloneScenario, ctx: RunContext, params: workflow.GitParams
    ) -> None:
        nonlocal total
        setup(self, ctx, params)
        git = Path(self._worktrees[0], ".git")
        total = params.num_files + sum(path.is_file() for path in git.rglob("*"))

    def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        _, shut = real(path)
        cut = CutRead("read", "EIO", str(path))
        cut.held = held
        return cut, shut

    monkeypatch.setattr(workflow, "read_whole_and_close", read)
    monkeypatch.setattr(workflow.GitCloneScenario, "setup", count_git)

    code, record = run(tmp_path, GIT_CLONE, STATUS)

    index = status_dir(tmp_path, record) / ".git" / "index"
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        kind,
        words.format(
            index=index,
            read=total - 1 if kind == "scenario_error" else total,
            total=total,
        ),
    )


def conda_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dists: Sequence[str]
) -> dict[str, Any]:
    """Write a spec of `dists` with each package, extracted and as an archive, in a
    source cache, put a `conda` on PATH, and return the params of a one-op run."""
    source, bin_dir = tmp_path / "source", tmp_path / "bin"
    for dist in dists:
        (source / dist / "info").mkdir(parents=True)
        (source / dist / "info" / "index.json").write_text("{}")
        (source / f"{dist}.conda").touch()
    spec = tmp_path / "spec.txt"
    urls = "".join(f"https://repo.invalid/noarch/{dist}.conda\n" for dist in dists)
    spec.write_text(f"@EXPLICIT\n{urls}")
    bin_dir.mkdir()
    # Only the `conda` requirement check looks at PATH; every child goes to the fake.
    (bin_dir / "conda").touch(mode=0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return {"spec": str(spec), "source_pkgs": str(source), "events": 1}


def conda_ran(
    tally: child.ChildTally | None, listed: Sequence[str] = ()
) -> child.ChildRun:
    """Return the `ChildRun` of a conda child that exited 0, counted in `tally` as
    `run_child` counts it, whose stdout is `listed` as `conda list --json` prints
    those dists, or nothing when `listed` is empty."""
    keys = ("name", "version", "build_string")
    rows = [dict(zip(keys, d.rsplit("-", 2))) for d in listed]
    stdout = json.dumps(rows).encode() if listed else b""
    run = child.ChildRun(
        0, stdout, b"", resource.struct_rusage((0,) * 16), 0, 0, 0, 0, None, None
    )
    if tally is not None:
        tally.add(run)
    return run


@pytest.mark.parametrize(
    "plant",
    [
        "spec",
        "held",
        "target-cache",
        "clone",
        "intact",
        "local-cache",
        "read-eio",
        "eio-then-change",
        "read-emfile",
        "eio-then-emfile",
        "close-eio",
    ],
)
def test_failed_conda_child_judges_setup_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plant: str
) -> None:
    """A changed explicit.txt or file of the target package cache leads as wrong data
    ahead of the failed child's error, also when the child is a clone, or failed
    because a process it started still held its output, and a changed urls.txt leads
    after an EIO on the judged read of a package file before it. Intact inputs, a
    changed node-local cache, and an EIO on a judged read or on its close keep the
    child's scenario_error, and so does an EMFILE on a judged read, whose words follow
    the child's, also after an EIO on the judged read of explicit.txt, so that none of
    the three files of the reread counts as checked."""
    params = conda_params(tmp_path, monkeypatch, ["pkga-1.0-h0_0"])
    node = tmp_path / "node"
    node.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(node))
    scenario = workflow.CondaScenario
    setup = scenario.setup
    package = "pkga-1.0-h0_0/info/index.json"

    def then_change(self: workflow.CondaScenario, ctx: RunContext, *args: Any) -> None:
        setup(self, ctx, *args)
        if plant in {"spec", "held"}:
            path = Path(workflow._rank_dir(ctx), "explicit.txt")
            path.write_bytes(b"x" * path.stat().st_size)
        elif plant in {"target-cache", "clone", "local-cache"}:
            (Path(self._env["CONDA_PKGS_DIRS"]) / package).write_bytes(b'{"x":1}')
        elif plant in {
            "read-eio",
            "eio-then-change",
            "read-emfile",
            "eio-then-emfile",
            "close-eio",
        }:
            fault_path = f"{workflow._rank_dir(ctx)}/explicit.txt"
            cache = Path(self._env["CONDA_PKGS_DIRS"])
            if plant == "eio-then-change":
                urls = cache / "urls.txt"
                urls.write_bytes(b"x" * urls.stat().st_size)
                fault_path = str(cache / package)

            def read(
                name: str | Path, reader: Callable[[int], Any], *a: Any, **k: Any
            ) -> Any:
                if name == fault_path:
                    read_errno = errno.EMFILE if plant == "read-emfile" else errno.EIO
                elif plant == "eio-then-emfile" and name == str(cache / package):
                    read_errno = errno.EMFILE
                else:
                    return read_and_close(name, reader, *a, **k)

                def bad_read(fd: int) -> Any:
                    raise OSError(read_errno, os.strerror(read_errno))

                if plant != "close-eio":
                    return read_and_close(name, bad_read, *a, **k)
                got, _ = read_and_close(name, reader, *a, **k)
                return got, Fault("close", "EIO", fault_path)

            monkeypatch.setattr(workflow, "read_and_close", read)

    def fake_conda(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        stdin: bytes = b"",
        *,
        cwd: str | None = None,
        tally: child.ChildTally | None = None,
    ) -> child.ChildRun:
        importing = argv[0].endswith("/bin/python")
        fail_arg = "--clone" if plant == "clone" else "--file"
        fail = importing if plant == "target-cache" else fail_arg in argv
        with timed or nullcontext():
            if "-p" in argv:
                Path(argv[argv.index("-p") + 1]).mkdir()
        if fail:
            if plant == "held":
                raise child.ChildFailed(
                    conda_ran(tally),
                    f"{shlex.join(argv)} exited 0, and a process it started still "
                    "holds its output 1 s later",
                    held=True,
                )
            result = conda_ran(None)._replace(code=1)
            if tally is not None:
                tally.add(result)
            raise child.ChildFailed(result, f"{shlex.join(argv)} exited 1", held=False)
        return conda_ran(tally)

    monkeypatch.setattr(scenario, "setup", then_change)
    monkeypatch.setattr(workflow, "run_child", fake_conda)
    params["pkgs_dir"] = "local" if plant == "local-cache" else "target"

    code, record = run(tmp_path, "workflow.conda", params)

    root = run_dir(tmp_path, record)
    rank = root / "rank0"
    explicit = rank / "explicit.txt"
    outcome = "exited 1"
    if plant == "held":
        outcome = "exited 0, and a process it started still holds its output 1 s later"
    install = (
        f"conda create --offline --quiet --yes -p {shlex.quote(str(rank / 'env0'))} "
        f"--file {shlex.quote(str(explicit))} {outcome}"
    )
    if plant in {"spec", "held"}:
        expected = (
            "verify_mismatch",
            (
                f"{explicit} differs from what setup wrote (blake2b); rank 0 also "
                f"failed, scenario_error: {install}"
            ),
        )
    elif plant == "target-cache":
        expected = (
            "verify_mismatch",
            (
                f"{root}/pkgs/{package} holds 7 bytes, setup wrote 2; rank 0 also "
                f"failed, scenario_error: {shlex.quote(str(rank / 'env0/bin/python'))} "
                "-c 'import json, sqlite3, ssl, decimal' exited 1"
            ),
        )
    elif plant == "clone":
        expected = (
            "verify_mismatch",
            (
                f"{root}/pkgs/{package} holds 7 bytes, setup wrote 2; rank 0 also "
                "failed, scenario_error: conda create --offline --quiet --yes --clone "
                f"{shlex.quote(str(rank / 'env0'))} -p "
                f"{shlex.quote(str(rank / 'clone0'))} exited 1"
            ),
        )
    elif plant == "read-eio":
        expected = (
            "scenario_error",
            (
                f"{install}; rank 0 also failed, io_error: install faults: read EIO 1, "
                f"first install: read of {explicit} raised EIO; 2 of 3 files checked"
            ),
        )
    elif plant == "eio-then-change":
        expected = (
            "verify_mismatch",
            (
                f"{root}/pkgs/urls.txt differs from what setup wrote (blake2b); "
                "install faults: read EIO 1, first install: read of "
                f"{root}/pkgs/pkga-1.0-h0_0/info/index.json raised EIO; "
                f"2 of 3 files checked; rank 0 also failed, scenario_error: {install}"
            ),
        )
    elif plant == "read-emfile":
        expected = (
            "scenario_error",
            (
                f"{install}; read of {explicit} raised EMFILE: the client ran out of "
                "file descriptors, a client limit and not a storage error; raise "
                "RLIMIT_NOFILE or fs.file-max"
            ),
        )
    elif plant == "eio-then-emfile":
        expected = (
            "scenario_error",
            (
                f"{install}; read of {root}/pkgs/{package} {EMFILE_WORDS}; "
                "rank 0 also failed, io_error: install faults: read EIO 1, "
                f"first install: read of {explicit} raised EIO; 0 of 3 files checked"
            ),
        )
    elif plant == "close-eio":
        expected = (
            "scenario_error",
            (
                f"{install}; rank 0 also failed, io_error: "
                f"install faults: close EIO 1, first install: close of {explicit} "
                "raised EIO; 3 of 3 files checked"
            ),
        )
    else:
        expected = ("scenario_error", install)
    error = record["error"]
    assert (code, error["kind"], error["message"]) == (4, *expected), error


def test_failed_conda_install_on_rank_1_names_its_own_changed_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only rank 1's explicit.txt changed after setup, and rank 1's failed install
    names it ahead of the child's error."""
    params = conda_params(tmp_path, monkeypatch, ["pkga-1.0-h0_0"])
    params["pkgs_dir"] = "target"
    scenario = workflow.CondaScenario
    setup = scenario.setup

    def then_change(self: workflow.CondaScenario, ctx: RunContext, *args: Any) -> None:
        setup(self, ctx, *args)
        if ctx.rank.rank == 1:
            explicit = Path(workflow._rank_dir(ctx), "explicit.txt")
            explicit.write_bytes(b"x" * explicit.stat().st_size)

    def fake_conda(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        stdin: bytes = b"",
        *,
        cwd: str | None = None,
        tally: child.ChildTally | None = None,
    ) -> child.ChildRun:
        with timed or nullcontext():
            if "-p" in argv:
                Path(argv[argv.index("-p") + 1]).mkdir()
        if "--file" in argv and threading.current_thread().name == "rank1":
            result = conda_ran(None)._replace(code=1)
            if tally is not None:
                tally.add(result)
            raise child.ChildFailed(result, f"{shlex.join(argv)} exited 1", held=False)
        return conda_ran(tally)

    monkeypatch.setattr(scenario, "setup", then_change)
    monkeypatch.setattr(workflow, "run_child", fake_conda)

    codes, record = run_ranks("workflow.conda", tmp_path, params, 2, monkeypatch)

    rank = tmp_path / "prism-workflow" / record["run_id"] / "rank1"
    explicit = rank / "explicit.txt"
    install = (
        f"conda create --offline --quiet --yes -p {shlex.quote(str(rank / 'env0'))} "
        f"--file {shlex.quote(str(explicit))} exited 1"
    )
    error = record["error"]
    assert (codes, error["kind"], error["rank"], error["message"]) == (
        [4, 4],
        "verify_mismatch",
        1,
        (
            f"{explicit} differs from what setup wrote (blake2b); rank 1 also failed, "
            f"scenario_error: {install}"
        ),
    ), error


def test_conda_setup_error_before_the_seed_ends_every_rank_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1 finds no temporary directory for `pkgs_dir=local` before the package
    cache is seeded, and both ranks end with its error and no lost rank."""
    params = conda_params(tmp_path, monkeypatch, ["pkga-1.0-h0_0"])
    params["pkgs_dir"] = "local"
    node = tmp_path / "node"
    node.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(node))
    real = workflow.local_dir

    def local_dir(ctx: RunContext) -> str:
        if threading.current_thread().name == "rank1":
            raise FileNotFoundError(errno.ENOENT, "No usable temporary directory found")
        return real(ctx)

    monkeypatch.setattr(workflow, "local_dir", local_dir)
    codes, record = run_ranks("workflow.conda", tmp_path, params, 2, monkeypatch)

    error = record["error"]
    assert (codes, error["kind"], error["rank"], error["message"]) == (
        [4, 4],
        "scenario_error",
        1,
        "[Errno 2] No usable temporary directory found",
    ), error


def test_conda_setup_reads_back_no_package_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setup keeps no digest of a package archive, which an offline install never
    reads, so an EIO on reading one leaves a run of healthy children ok."""
    fail_reads_of(monkeypatch, ".conda")

    code, record = run_conda_base(
        tmp_path, monkeypatch, [dist for dist, _, _ in CONDA_BASE], CONDA_CLONED
    )

    assert (code, record["status"]) == (0, "ok"), record["error"]


def test_conda_setup_reads_back_each_extracted_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EIO reading an extracted package's index from the target cache names
    the file and ends setup before any phase runs."""
    dist = "pkga-1.0-h0_0"
    index = f"pkgs/{dist}/info/index.json"
    fail_reads_of(monkeypatch, f"/{index}")

    code, record = run_conda_base(
        tmp_path, monkeypatch, [dist], [dist], base=[(dist, [], None)]
    )

    path = run_dir(tmp_path, record) / index
    error = record["error"]
    assert (code, record["phases"]) == (4, [])
    assert (error["kind"], error["message"]) == (
        "io_error",
        f"read of {path} raised EIO",
    )


@pytest.mark.parametrize(
    ("pkgs_dir", "run_entries"),
    [("target", ["conda-home", "pkgs", "rank0"]), ("local", ["conda-home", "rank0"])],
    ids=["target", "local"],
)
def test_conda_teardown_removes_run_and_package_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pkgs_dir: str,
    run_entries: list[str],
) -> None:
    params = conda_params(tmp_path, monkeypatch, ["pkga-1.0-h0_0"])
    node = tmp_path / "node"
    node.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(node))
    seen: list[tuple[list[str], bool]] = []

    def fake_conda(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        stdin: bytes = b"",
        *,
        cwd: str | None = None,
        tally: child.ChildTally | None = None,
    ) -> child.ChildRun:
        entries = sorted(os.listdir(Path(env["HOME"]).parent))
        seen.append((entries, os.path.isdir(env["CONDA_PKGS_DIRS"])))
        with timed or nullcontext():
            if "-p" in argv:
                os.makedirs(argv[argv.index("-p") + 1], exist_ok=True)
        if argv[1:2] == ["list"]:
            return conda_ran(tally, ["pkga-1.0-h0_0"])
        return conda_ran(tally)

    monkeypatch.setattr(workflow, "run_child", fake_conda)

    code, record = run(tmp_path, "workflow.conda", {**params, "pkgs_dir": pkgs_dir})

    assert code == 0, record["error"]
    # Verify's `conda list` on clone0 is the last child, after every phase.
    assert seen[-1] == (run_entries, True)
    assert (os.listdir(tmp_path / "target"), os.listdir(node)) == ([], [])


def test_conda_refuses_a_spec_that_is_not_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A conda spec with a non-UTF-8 byte fails validation before any child runs."""
    params = conda_params(tmp_path, monkeypatch, ["pkga-1.0-h0_0"])
    calls: list[str] = []

    def fake_conda(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        stdin: bytes = b"",
        *,
        cwd: str | None = None,
        tally: child.ChildTally | None = None,
    ) -> child.ChildRun:
        calls.append(argv[0])
        with timed or nullcontext():
            if "-p" in argv:
                os.makedirs(argv[argv.index("-p") + 1], exist_ok=True)
        if argv[1:2] == ["list"]:
            return conda_ran(tally, ["pkga-1.0-h0_0"])
        return conda_ran(tally)

    monkeypatch.setattr(workflow, "run_child", fake_conda)

    target = tmp_path / "target"
    spec = Path(params["spec"])
    saved = b"# caf\xc3\xa9\n" + spec.read_bytes()
    spec.write_bytes(saved)
    code, record = run(tmp_path, "workflow.conda", params)

    assert (code, record["status"], record["error"]) == (0, "ok", None)
    calls.clear()
    spec.write_bytes(saved.replace(b"\xc3\xa9", b"\xe9", 1))
    code, record = run(tmp_path, "workflow.conda", params)
    assert (code, record["status"], record["error"]) == (
        2,
        "failed",
        {
            "kind": "validation",
            "message": (
                f"spec {spec}: 'utf-8' codec can't decode byte 0xe9 in position 5: "
                "invalid continuation byte"
            ),
            "rank": 0,
            "capability": None,
        },
    )
    assert (record["phases"], calls, list(target.iterdir())) == ([], [], [])


def test_conda_events_run_one_child_per_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`events=4` times four children in each phase, and each `install` and
    `clone` writes a fresh prefix. Each `import` child starts in the rank's
    directory without the caller's python path and bytecode variables."""
    params = conda_params(tmp_path, monkeypatch, ["pkga-1.0-h0_0"])
    caller_vars = ["PYTHONPATH", "PYTHONPYCACHEPREFIX", "PYTHONDONTWRITEBYTECODE"]
    for name in caller_vars:
        monkeypatch.setenv(name, str(tmp_path / "caller"))
    made: list[str] = []
    imports: list[tuple[str | None, list[str]]] = []

    def fake_conda(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        stdin: bytes = b"",
        *,
        cwd: str | None = None,
        tally: child.ChildTally | None = None,
    ) -> child.ChildRun:
        if argv[0].endswith("/bin/python"):
            imports.append((cwd, [name for name in caller_vars if name in env]))
        with timed or nullcontext():
            if argv[1:2] == ["create"]:
                prefix = Path(argv[argv.index("-p") + 1])
                prefix.mkdir()
                made.append(prefix.name)
        if argv[1:2] == ["list"]:
            return conda_ran(tally, ["pkga-1.0-h0_0"])
        return conda_ran(tally)

    monkeypatch.setattr(workflow, "run_child", fake_conda)

    code, record = run(tmp_path, "workflow.conda", {**params, "events": 4})

    phases = [(p["name"], p["ops"], p["child"]["children"]) for p in record["phases"]]
    assert (code, phases, made) == (
        0,
        [("install", 4, 4), ("clone", 4, 4), ("import", 4, 4)],
        ["env0", "env1", "env2", "env3", "clone0", "clone1", "clone2", "clone3"],
    )
    assert imports == [(f"{run_dir(tmp_path, record)}/rank0", [])] * 4


def test_conda_residency_covers_each_phase_read_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The residency of `install` is measured over the extracted packages and
    `urls.txt` of the run's package cache, that of `clone` over the rank's first
    env, and that of `import` over rank 0's first env, which all sit outside the
    runner's workdir, each only on the node that wrote them. For `install` and
    `import`, a node off the writer stats none of those files, measures no file,
    and stays out of min and max. The per-node measurements catch rank 1
    preparing files that rank 0 wrote."""
    params = conda_params(tmp_path, monkeypatch, ["pkga-1.0-h0_0"])

    def fake_conda(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        stdin: bytes = b"",
        *,
        cwd: str | None = None,
        tally: child.ChildTally | None = None,
    ) -> child.ChildRun:
        with timed or nullcontext():
            if argv[1:2] == ["create"]:
                prefix = Path(argv[argv.index("-p") + 1])
                (prefix / "bin").mkdir(parents=True)
                (prefix / "bin" / "python").write_bytes(b"x" * 100)
                (prefix / "bin" / "python3").symlink_to("python")
                (prefix / "lib").mkdir()
                for name in ("a.py", "b.py", "c.py"):
                    (prefix / "lib" / name).write_bytes(b"y" * 10)
        if argv[1:2] == ["list"]:
            return conda_ran(tally, ["pkga-1.0-h0_0"])
        return conda_ran(tally)

    monkeypatch.setattr(workflow, "run_child", fake_conda)

    per_node: list[list[tuple[int | None, float | None]]] = []
    real_residency = prism_bench.runner._node_residency

    def by_node(measured: list[CacheInfo | None]) -> CacheInfo | None:
        per_node.append(
            [
                (c.sample_files, c.residency_before_pct)
                for c in measured
                if c is not None
            ]
        )
        return real_residency(measured)

    monkeypatch.setattr(prism_bench.runner, "_node_residency", by_node)
    codes, record = run_ranks("workflow.conda", tmp_path, params, 2, monkeypatch, 2)

    assert codes == [0, 0], record["error"]
    # install reads the extracted package's index.json and urls.txt, not the
    # archive beside them; an env holds four regular files.
    # Rank 1 wrote its own env0, which clone reads, and neither the cache nor rank
    # 0's env0.
    cached = [
        (p["name"], p["cache"]["sample_files"], p["cache"]["residency_min_pct"])
        for p in record["phases"]
    ]
    assert cached == [("install", 2, 100.0), ("clone", 4, 100.0), ("import", 4, 100.0)]
    assert [p["cache"]["residency_max_pct"] for p in record["phases"]] == [100.0] * 3
    assert per_node == [
        [(2, 100.0), (0, 0.0)],
        [(4, 100.0), (4, 100.0)],
        [(4, 100.0), (0, 0.0)],
    ]


def test_conda_children_drop_the_callers_conda_and_python_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller's `CONDA*` or `PYTHON*` variable or `XDG_CONFIG_HOME` never
    reaches a conda child, so it cannot change what conda or the env's Python
    does, while the package cache and config that PRISM sets do."""
    params = conda_params(tmp_path, monkeypatch, ["pkga-1.0-h0_0"])
    # GitHub's runner images export CONDA as their own miniconda's path.
    monkeypatch.setenv("CONDA", str(tmp_path / "caller-conda"))
    monkeypatch.setenv("CONDA_ALWAYS_COPY", "true")
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path / "caller-env"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "caller"))
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "caller-home"))
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "caller-config"))
    envs: list[tuple[str, list[str]]] = []

    def fake_conda(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        stdin: bytes = b"",
        *,
        cwd: str | None = None,
        tally: child.ChildTally | None = None,
    ) -> child.ChildRun:
        names = ("CONDA", "PYTHON", "XDG_CONFIG_HOME")
        kept = sorted(k for k in env if k.startswith(names))
        envs.append((argv[1] if argv[0] == "conda" else "python", kept))
        with timed or nullcontext():
            if argv[1:2] == ["create"]:
                Path(argv[argv.index("-p") + 1]).mkdir()
        if argv[1:2] == ["list"]:
            return conda_ran(tally, ["pkga-1.0-h0_0"])
        return conda_ran(tally)

    monkeypatch.setattr(workflow, "run_child", fake_conda)

    code, record = run(tmp_path, "workflow.conda", params)

    assert code == 0, record["error"]
    ours = ["CONDARC", "CONDA_PKGS_DIRS", "PYTHONNOUSERSITE"]
    assert envs == [
        ("create", ours),
        ("create", ours),
        ("python", ours),
        ("list", ours),
        ("list", ours),
    ]


# The conda-meta records of a base env, as (dist, depends, constrains). conda before
# 25.7.0 leaves conda out of a clone, with anaconda-anon-usage, which constrains it,
# conda-libmamba-solver, which depends on it, and pkgx, which depends on
# anaconda-anon-usage. It keeps pkgy, which names conda-env, as the env lacks it.
CONDA_BASE = [
    ("python-3.12.4-h5148396_1", [], None),
    ("conda-24.7.1-py312h06a4308_0", ["python >=3.12,<3.13.0a0"], ["conda-env >=2.6"]),
    ("anaconda-anon-usage-0.4.4-py312hfc0e8ea_100", [], ["conda >=23.7"]),
    ("conda-libmamba-solver-24.7.0-pyhd3eb1b0_0", ["conda>=23.7.4"], None),
    ("pkgx-1.0-0", ["defaults::anaconda-anon-usage"], None),
    ("pkgy-1.0-0", [], ["conda-env >=2.6"]),
]
CONDA_DISTS = [dist for dist, _, _ in CONDA_BASE]
CONDA_CLONED = ["python-3.12.4-h5148396_1", "pkgy-1.0-0"]
# An old env that holds conda-env, which a clone leaves out with pkgw.
CONDA_ENV_BASE = [
    ("python-2.7.18-h0_0", [], None),
    ("conda-env-2.6.0-0", [], None),
    ("pkgw-1.0-0", ["conda-env"], None),
]


def run_conda_base(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env0: list[str],
    clone: list[str],
    corrupt: bool = False,
    base: Sequence[tuple[str, list[str], list[str] | None]] = CONDA_BASE,
    second: Mapping[str, list[str]] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run `workflow.conda` on a spec of the dists of `base` with a fake conda whose
    installs write the conda-meta records of `base`, pkgy's cut short when
    `corrupt`, and whose `conda list` prints `clone` for a clone and `env0` for an
    env. With `second` the run makes two of each, and a prefix it names, `env1` or
    `clone1`, lists its entry."""
    params = _fake_conda_base(tmp_path, monkeypatch, env0, clone, corrupt, base, second)
    return run(tmp_path, "workflow.conda", params)


def _fake_conda_base(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env0: list[str],
    clone: list[str],
    corrupt: bool = False,
    base: Sequence[tuple[str, list[str], list[str] | None]] = CONDA_BASE,
    second: Mapping[str, list[str]] | None = None,
    *,
    write_clones: bool = False,
    clone_extra_entries: bool = False,
    cut_prefix: str | None = None,
    failed_output: Callable[[Sequence[str]], tuple[bytes, bytes] | None] | None = None,
) -> dict[str, Any]:
    """Put the fake conda of `run_conda_base` in place and return the params of its
    run. With `write_clones` a clone writes the records of the `clone` dists.
    `cut_prefix`, such as `rank0/env1`, names the env or clone whose pkgy record is
    cut. A child for which `failed_output` returns its stdout and stderr exits 1
    with that output.
    With `clone_extra_entries`, each clone adds non-JSON contents to `history` and
    `sub/junk.json`."""
    params = conda_params(tmp_path, monkeypatch, [dist for dist, _, _ in base])
    if second is not None:
        params["events"] = 2

    def fake_conda(
        argv: Sequence[str],
        env: Mapping[str, str],
        timed: AbstractContextManager[object] | None = None,
        stdin: bytes = b"",
        *,
        cwd: str | None = None,
        tally: child.ChildTally | None = None,
    ) -> child.ChildRun:
        if failed_output is not None and (output := failed_output(argv)) is not None:
            stdout, stderr = output
            result = conda_ran(None)._replace(code=1, stdout=stdout, stderr=stderr)
            if tally is not None:
                tally.add(result)
            raise child.ChildFailed(result, f"{shlex.join(argv)} exited 1", held=False)
        if argv[1:2] == ["list"]:
            name = Path(argv[-1]).name
            if second is not None and name in second:
                return conda_ran(tally, second[name])
            return conda_ran(tally, clone if name.startswith("clone") else env0)
        cloning = "--clone" in argv
        if "--file" not in argv and not (write_clones and cloning):
            return conda_ran(tally)
        prefix = Path(argv[argv.index("-p") + 1])
        meta = prefix / "conda-meta"
        meta.mkdir(parents=True)
        for dist, depends, constrains in base:
            if cloning and dist not in clone:
                continue
            name, version, build = dist.rsplit("-", 2)
            record: dict[str, Any] = {"name": name, "version": version, "build": build}
            record["depends"] = depends
            if constrains is not None:
                record["constrains"] = constrains
            (meta / f"{dist}.json").write_text(json.dumps(record))
        if corrupt or cut_prefix == f"{prefix.parent.name}/{prefix.name}":
            (meta / "pkgy-1.0-0.json").write_text('{"name": "pkgy"')
        if cloning and clone_extra_entries:
            (meta / "history").write_text("# conda history\n")
            (meta / "sub").mkdir()
            (meta / "sub" / "junk.json").write_bytes(b"junk\n")
        return conda_ran(tally)

    monkeypatch.setattr(workflow, "run_child", fake_conda)
    return params


@pytest.mark.parametrize(
    ("base", "clone"),
    [
        pytest.param(CONDA_BASE, CONDA_CLONED, id="conda-rule"),
        pytest.param(CONDA_BASE, CONDA_DISTS, id="full-clone"),
        pytest.param(CONDA_ENV_BASE, ["python-2.7.18-h0_0"], id="conda-env-rule"),
    ],
)
def test_conda_verify_accepts_what_conda_clones(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    base: list[tuple[str, list[str], list[str] | None]],
    clone: list[str],
) -> None:
    env0 = [dist for dist, _, _ in base]
    code, record = run_conda_base(tmp_path, monkeypatch, env0, clone, base=base)

    assert (code, record["status"]) == (0, "ok"), record["error"]


def test_conda_meta_scan_error_fails_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `conda-meta` that verify cannot list fails the run with its storage error,
    not a clone rule that reads no records and expects conda in the clone."""
    planted: list[list[str]] = []
    verify = workflow.CondaScenario.verify

    def failing_verify(self: Any, ctx: Any, params: Any) -> None:
        planted.append(fail_scan(monkeypatch, "conda-meta", None))
        verify(self, ctx, params)

    monkeypatch.setattr(workflow.CondaScenario, "verify", failing_verify)

    code, record = run_conda_base(tmp_path, monkeypatch, CONDA_DISTS, CONDA_CLONED)

    meta = run_dir(tmp_path, record) / "rank0" / "env0" / "conda-meta"
    assert (code, record["error"], planted) == (
        4,
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] planted scan failure: '{meta}'",
            "rank": 0,
            "capability": None,
        },
        [[str(meta)]],
    )


@pytest.mark.parametrize(
    ("env0", "clone", "corrupt", "message"),
    [
        pytest.param(
            CONDA_DISTS,
            ["python-3.12.4-h5148396_1"],
            False,
            "rank0/clone0 lacks spec package pkgy-1.0-0",
            id="clone-lacks-other",
        ),
        pytest.param(
            CONDA_DISTS,
            [*CONDA_CLONED, "anaconda-anon-usage-0.4.4-py312hfc0e8ea_100"],
            False,
            "rank0/clone0 lacks spec package conda-24.7.1-py312h06a4308_0",
            id="clone-part-of-conda",
        ),
        pytest.param(
            CONDA_DISTS,
            [*CONDA_CLONED, "pkgz-1.0-0"],
            False,
            "rank0/clone0 has pkgz-1.0-0, which the spec lacks",
            id="clone-extra",
        ),
        pytest.param(
            CONDA_CLONED,
            CONDA_CLONED,
            False,
            "rank0/env0 lacks spec package anaconda-anon-usage-0.4.4-py312hfc0e8ea_100",
            id="env0-lacks-conda",
        ),
        pytest.param(
            CONDA_DISTS,
            CONDA_CLONED,
            True,
            "rank0/env0/conda-meta/pkgy-1.0-0.json is not a conda package record",
            id="corrupt-record",
        ),
    ],
)
def test_conda_verify_fails_any_other_difference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env0: list[str],
    clone: list[str],
    corrupt: bool,
    message: str,
) -> None:
    code, record = run_conda_base(tmp_path, monkeypatch, env0, clone, corrupt)

    assert (code, record["error"]["kind"]) == (4, "verify_mismatch")
    assert message in record["error"]["message"]


@pytest.mark.parametrize(
    ("prefix", "listed"),
    [("env1", CONDA_DISTS), ("clone1", CONDA_CLONED)],
)
def test_conda_verify_checks_every_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str, listed: list[str]
) -> None:
    # Output 1 lacks pkgy, so a verify that checks only output 0 passes.
    short = [d for d in listed if not d.startswith("pkgy-")]
    code, record = run_conda_base(
        tmp_path, monkeypatch, CONDA_DISTS, CONDA_CLONED, second={prefix: short}
    )

    assert (code, record["error"]["kind"]) == (4, "verify_mismatch")
    assert f"rank0/{prefix} lacks spec package pkgy-1.0-0" in record["error"]["message"]


@pytest.mark.parametrize("failing", [("env0",), ("env0", "clone0")])
def test_conda_verify_keeps_a_later_mismatch_over_a_failed_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: tuple[str, ...]
) -> None:
    """A `conda list` of env 0 that exits 1 leaves verify to list the other
    prefixes, and env 1, which lacks a spec package, fails the run as
    `verify_mismatch`, with the failed list joined after it, and a later failed
    list of clone 0 after that one."""
    child_stdout = workflow._child_stdout

    def list_fails(argv: Sequence[str], env: Mapping[str, str]) -> bytes:
        if argv[1:2] == ["list"] and argv[-1].rsplit("/", 1)[-1] in failing:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR, f"{shlex.join(argv)} exited 1"
            )
        return child_stdout(argv, env)

    monkeypatch.setattr(workflow, "_child_stdout", list_fails)
    short = [d for d in CONDA_DISTS if not d.startswith("pkgy-")]

    code, record = run_conda_base(
        tmp_path, monkeypatch, CONDA_DISTS, CONDA_CLONED, second={"env1": short}
    )

    rank0 = run_dir(tmp_path, record) / "rank0"
    lists = "; ".join(
        f"conda list --json -p {rank0}/{prefix} exited 1" for prefix in failing
    )
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        "verify_mismatch",
        (
            f"{rank0}/env1 lacks spec package pkgy-1.0-0; rank 0 also failed, "
            f"scenario_error: {lists}"
        ),
    )


@pytest.mark.parametrize(
    "plant",
    [
        "a-cut-clone0",
        "a-cut-env1",
        "a-listed-missing",
        "b-list-report",
        "e-other-exception",
        "e-outside-prefix",
        "e-report-not-json",
        "e-intact-clones",
        "f-read-eio",
        "f-read-cut-eio",
        "f-listdir-eio",
        "f-untyped-stat-eio",
        "f-close-eio",
        "f-report-beside-read-eio",
        "g-relative-target",
        "g-unnormalized-target",
    ],
)
def test_conda_verify_judges_the_records_of_every_env_and_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plant: str
) -> None:
    """Verify names bad records it reads or conda reports in the listed prefix.
    It keeps judging after read errors, also one that returned the record's bytes
    first, and judges entries returned before a listing error. A report can name a record through an absolute path.
    It ignores non-JSON names and subdirectories and reports stat and close faults.
    A listed record that vanishes before open is wrong data. A report adds nothing
    to the count of files checked."""
    record_name = "pkgy-1.0-0.json"
    prefix_name = "env1" if plant in {"a-cut-env1", "a-listed-missing"} else "clone0"
    cut_prefix = {
        "a-cut-clone0": "rank0/clone0",
        "a-cut-env1": "rank0/env1",
        "f-listdir-eio": "rank0/env1",
    }.get(plant)

    def failed_output(argv: Sequence[str]) -> tuple[bytes, bytes] | None:
        if plant in {"a-listed-missing", "e-intact-clones"} or (
            plant.startswith("f-") and plant != "f-report-beside-read-eio"
        ):
            return None
        if argv[1:2] != ["list"] or Path(argv[-1]).name != prefix_name:
            return None
        location = os.path.abspath(argv[-1])
        if plant == "e-outside-prefix":
            location = os.path.join(os.path.dirname(location), "env0")
        file_name = "history" if plant == "e-report-not-json" else record_name
        corrupted = os.path.join(location, "conda-meta", file_name)
        exception = (
            "EnvironmentLocationNotFound"
            if plant == "e-other-exception"
            else "CorruptedEnvironmentError"
        )
        message = (
            "The target environment has been corrupted. Corrupted environments most "
            "commonly\noccur when the conda process is force-terminated while in an "
            "unlink-link\ntransaction.\n"
            f"  environment location: {location}\n  corrupted file: {corrupted}\n"
        )
        return (
            json.dumps(
                {
                    "exception_name": exception,
                    "corrupted_file": corrupted,
                    "environment_location": location,
                    "message": message,
                    "error": f"{exception}: {message}",
                }
            ).encode(),
            b"",
        )

    if plant in {
        "a-listed-missing",
        "f-read-eio",
        "f-read-cut-eio",
        "f-close-eio",
        "f-report-beside-read-eio",
    }:

        def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
            if str(path).endswith(f"/rank0/env1/conda-meta/{record_name}"):
                if plant == "a-listed-missing":
                    return Fault("open", "ENOENT", str(path)), None
                if plant in {"f-read-eio", "f-report-beside-read-eio"}:
                    return Fault("read", "EIO", str(path)), None
                if plant == "f-read-cut-eio":
                    whole, _ = read_whole_and_close(path)
                    assert isinstance(whole, bytes)
                    cut = CutRead("read", "EIO", str(path))
                    cut.held = whole
                    return cut, None
                got, _ = read_whole_and_close(path)
                return got, Fault("close", "EIO", str(path))
            return read_whole_and_close(path)

        monkeypatch.setattr(workflow, "read_whole_and_close", read)

    if plant in {"f-listdir-eio", "f-untyped-stat-eio"}:
        verify = workflow.CondaScenario.verify

        def plant_verify(
            self: workflow.CondaScenario,
            ctx: VerifyContext,
            params: workflow.CondaParams,
        ) -> None:
            meta = f"{workflow._rank_dir(ctx)}/env1/conda-meta"
            with monkeypatch.context() as patch:
                if plant == "f-untyped-stat-eio":
                    untyped_scan(patch, lambda p: p == meta, {record_name})
                else:
                    cut_scan(patch, lambda p: p == meta, [record_name])
                verify(self, ctx, params)

        monkeypatch.setattr(workflow.CondaScenario, "verify", plant_verify)

    second: dict[str, list[str]] | None = None
    if prefix_name == "env1" or plant.startswith("f-"):
        second = {}
    if plant in {"f-read-eio", "f-read-cut-eio"}:
        second = {"clone0": ["python-3.12.4-h5148396_1"]}
    params = _fake_conda_base(
        tmp_path,
        monkeypatch,
        CONDA_DISTS,
        CONDA_CLONED,
        second=second,
        write_clones=True,
        clone_extra_entries=plant == "e-intact-clones",
        cut_prefix=cut_prefix,
        failed_output=failed_output,
    )
    if plant in {"g-relative-target", "g-unnormalized-target"}:
        (tmp_path / "target").mkdir()
        if plant == "g-relative-target":
            monkeypatch.chdir(tmp_path)
            target = "target"
        else:
            (tmp_path / "x").mkdir()
            target = f"{tmp_path}/x/../target"
        out = tmp_path / "out"
        code = run_job("workflow.conda", target, params, out, environ={})
        [saved] = out.glob("*.json")
        record = json.loads(saved.read_text())
        rank = f"{target}/prism-workflow/{record['run_id']}/rank0"
    else:
        code, record = run(tmp_path, "workflow.conda", params)
        rank = str(run_dir(tmp_path, record) / "rank0")

    error = record["error"]
    if plant == "e-intact-clones":
        assert (code, record["status"], error) == (0, "ok", None)
        return

    prefix = f"{rank}/{prefix_name}"
    listing = f"conda list --json -p {shlex.quote(prefix)} exited 1"
    if plant in {"e-other-exception", "e-outside-prefix", "e-report-not-json"}:
        assert (code, error["kind"], error["rank"], error["message"]) == (
            4,
            "scenario_error",
            0,
            listing,
        )
        return

    assert code == 4, record
    if plant in {"f-untyped-stat-eio", "f-close-eio"}:
        path = f"{rank}/env1/conda-meta/pkgy-1.0-0.json"
        expected = {
            "f-untyped-stat-eio": (
                "verify faults: stat EIO 1, first verify: stat of "
                f"{path} raised EIO; 19 of 19 files checked"
            ),
            "f-close-eio": (
                "verify faults: close EIO 1, first verify: close of "
                f"{path} raised EIO; 20 of 20 files checked"
            ),
        }[plant]
        assert (error["kind"], error["rank"], error["message"]) == (
            "scenario_error",
            0,
            expected,
        )
        return

    assert (error["kind"], error["rank"]) == ("verify_mismatch", 0), error
    message = error["message"]
    if plant == "a-listed-missing":
        assert message == f"{prefix}/conda-meta/pkgy-1.0-0.json is listed but missing"
    elif plant.startswith("a-"):
        assert message.startswith(
            f"{prefix}/conda-meta/pkgy-1.0-0.json is not a conda package record: "
        )
        assert message.endswith(f"; rank 0 also failed, scenario_error: {listing}")
        assert "conda reports" not in message
    elif plant in {"f-read-eio", "f-read-cut-eio"}:
        assert message == (
            f"{rank}/clone0 lacks spec package pkgy-1.0-0; verify faults: read EIO 1, "
            f"first verify: read of {rank}/env1/conda-meta/pkgy-1.0-0.json raised EIO; "
            "19 of 20 files checked"
        )
    elif plant == "f-report-beside-read-eio":
        assert message == (
            f"{prefix}/conda-meta/pkgy-1.0-0.json is not a conda package record: "
            "conda reports CorruptedEnvironmentError; verify faults: read EIO 1, "
            f"first verify: read of {rank}/env1/conda-meta/pkgy-1.0-0.json raised EIO; "
            f"18 of 19 files checked; rank 0 also failed, scenario_error: {listing}"
        )
    elif plant == "f-listdir-eio":
        assert message.startswith(
            f"{rank}/env1/conda-meta/pkgy-1.0-0.json is not a conda package record: "
        )
        assert message.endswith(
            f"; verify faults: listdir EIO 1, first verify: listdir of "
            f"{rank}/env1/conda-meta raised EIO; 15 of 15 files checked"
        )
        assert "conda reports" not in message
    else:
        assert message == (
            f"{prefix}/conda-meta/pkgy-1.0-0.json is not a conda package record: "
            "conda reports CorruptedEnvironmentError; "
            f"rank 0 also failed, scenario_error: {listing}"
        )


@pytest.mark.parametrize(
    "plant",
    [
        "c-report-and-cut",
        "c-report-only",
        "c-cut-only",
        "e-intact-env0",
        "e-unheaded-report",
        "e-failed-install",
        "e-failed-import",
        "f-read-eio",
        "f-read-cut-eio",
        "f-read-emfile",
        "f-eio-then-emfile",
    ],
)
def test_failed_conda_clone_judges_the_records_of_its_env0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plant: str
) -> None:
    """A failed clone names a bad env0 record, with its own report first.
    A storage read fault follows the child's error, also one that returned the
    record's bytes first, as does a descriptor limit.
    A report needs a CorruptedEnvironmentError header, and EMFILE skips the records
    still to be judged.
    A failed install or import keeps its child error even with a bad env0 record."""
    record_name = "pkgy-1.0-0.json"

    def failed_output(argv: Sequence[str]) -> tuple[bytes, bytes] | None:
        if plant == "e-failed-install":
            if "--file" in argv and Path(argv[argv.index("-p") + 1]).name == "env1":
                return b"", b"install failed\n"
            return None
        if plant == "e-failed-import":
            if argv[0].endswith("/bin/python"):
                return b"", b"import failed\n"
            return None
        if "--clone" not in argv:
            return None
        if plant not in {"c-report-and-cut", "c-report-only", "e-unheaded-report"}:
            return b"", b"clone failed\n"
        env0 = os.path.abspath(argv[argv.index("--clone") + 1])
        error_name = "CorruptedEnvironmentError"
        if plant == "e-unheaded-report":
            error_name = "CondaValueError"
        return (
            b"",
            (
                f"\n{error_name}: The target environment has been "
                "corrupted. Corrupted environments most commonly\n"
                "occur when the conda process is force-terminated while in an "
                "unlink-link\ntransaction.\n"
                f"  environment location: {env0}\n"
                f"  corrupted file: {env0}/conda-meta/{record_name}\n\n"
            ).encode(),
        )

    if plant == "f-eio-then-emfile":

        def raise_eio(fd: int) -> bytes:
            raise OSError(errno.EIO, os.strerror(errno.EIO))

        def read_written(
            path: str | Path, reader: Callable[[int], Any], *args: Any, **kwargs: Any
        ) -> Any:
            if str(path).endswith("/rank0/explicit.txt"):
                return read_and_close(path, raise_eio, *args, **kwargs)
            return read_and_close(path, reader, *args, **kwargs)

        monkeypatch.setattr(workflow, "read_and_close", read_written)

    env0_reads: list[str] = []
    if plant.startswith("f-"):

        def bad_read(fd: int) -> bytes:
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))

        def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
            if plant == "f-eio-then-emfile":
                if Path(path).parent.parts[-3:] == ("rank0", "env0", "conda-meta"):
                    env0_reads.append(str(path))
                    if len(env0_reads) == 1:
                        return read_and_close(path, bad_read)
            elif str(path).endswith(f"/rank0/env0/conda-meta/{record_name}"):
                if plant == "f-read-emfile":
                    return read_and_close(path, bad_read)
                if plant == "f-read-cut-eio":
                    whole, _ = read_whole_and_close(path)
                    assert isinstance(whole, bytes)
                    cut = CutRead("read", "EIO", str(path))
                    cut.held = whole
                    return cut, None
                return Fault("read", "EIO", str(path)), None
            return read_whole_and_close(path)

        monkeypatch.setattr(workflow, "read_whole_and_close", read)

    cut_cases = {
        "c-report-and-cut",
        "c-cut-only",
        "e-failed-install",
        "e-failed-import",
    }
    cut_prefix = "rank0/env0" if plant in cut_cases else None
    params = _fake_conda_base(
        tmp_path,
        monkeypatch,
        CONDA_DISTS,
        CONDA_CLONED,
        write_clones=plant == "e-failed-import",
        cut_prefix=cut_prefix,
        failed_output=failed_output,
    )
    if plant == "e-failed-install":
        params["events"] = 2
    code, record = run(tmp_path, "workflow.conda", params)

    rank = run_dir(tmp_path, record) / "rank0"
    clone = (
        f"conda create --offline --quiet --yes --clone "
        f"{shlex.quote(str(rank / 'env0'))} -p {shlex.quote(str(rank / 'clone0'))} "
        "exited 1"
    )
    path = f"{rank}/env0/conda-meta/pkgy-1.0-0.json"
    error = record["error"]
    message = error["message"]
    if plant.startswith("c-"):
        assert (code, error["kind"], error["rank"]) == (4, "verify_mismatch", 0), error
        if plant == "c-cut-only":
            assert message.startswith(f"{path} is not a conda package record: ")
            assert message.endswith(f"; rank 0 also failed, scenario_error: {clone}")
            assert "conda reports" not in message
        else:
            assert message == (
                f"{path} is not a conda package record: "
                "conda reports CorruptedEnvironmentError; "
                f"rank 0 also failed, scenario_error: {clone}"
            )
    else:
        assert (code, error["kind"], error["rank"]) == (4, "scenario_error", 0), error
        if plant == "e-failed-install":
            assert message == (
                "conda create --offline --quiet --yes -p "
                f"{shlex.quote(str(rank / 'env1'))} --file "
                f"{shlex.quote(str(rank / 'explicit.txt'))} exited 1"
            )
        elif plant == "e-failed-import":
            assert message == (
                f"{shlex.quote(str(rank / 'env0/bin/python'))} "
                "-c 'import json, sqlite3, ssl, decimal' exited 1"
            )
        elif plant in {"f-read-eio", "f-read-cut-eio"}:
            assert message == (
                f"{clone}; rank 0 also failed, io_error: clone faults: read EIO 1, "
                f"first clone: read of {path} raised EIO; 13 of 14 files checked"
            )
        elif plant == "f-read-emfile":
            assert message == f"{clone}; read of {path} {EMFILE_WORDS}"
        elif plant == "f-eio-then-emfile":
            assert len(env0_reads) == 1, message
            assert message == (
                f"{clone}; read of {env0_reads[0]} {EMFILE_WORDS}; "
                "rank 0 also failed, io_error: clone faults: read EIO 1, "
                f"first clone: read of {rank}/explicit.txt raised EIO; "
                "7 of 14 files checked"
            )
        else:
            assert message == clone


@pytest.mark.parametrize("case", ["reread", "report"])
def test_failed_conda_clone_on_rank_1_names_its_own_env0_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Rank 1's failed clone names a bad record in its own env0 on both ranks,
    whether the reread finds it or the child reports it."""

    def failed_output(argv: Sequence[str]) -> tuple[bytes, bytes] | None:
        if "--clone" not in argv or threading.current_thread().name != "rank1":
            return None
        if case == "reread":
            return b"", b"clone failed\n"
        env0 = os.path.abspath(argv[argv.index("--clone") + 1])
        return (
            b"",
            (
                "\nCorruptedEnvironmentError: The target environment has been "
                "corrupted. Corrupted environments most commonly\n"
                "occur when the conda process is force-terminated while in an "
                "unlink-link\ntransaction.\n"
                f"  environment location: {env0}\n"
                f"  corrupted file: {env0}/conda-meta/pkgy-1.0-0.json\n\n"
            ).encode(),
        )

    params = _fake_conda_base(
        tmp_path,
        monkeypatch,
        CONDA_DISTS,
        CONDA_CLONED,
        write_clones=True,
        cut_prefix="rank1/env0" if case == "reread" else None,
        failed_output=failed_output,
    )
    codes, record = run_ranks("workflow.conda", tmp_path, params, 2, monkeypatch)

    rank = tmp_path / "prism-workflow" / record["run_id"] / "rank1"
    error = record["error"]
    assert (codes, error["kind"], error["rank"]) == (
        [4, 4],
        "verify_mismatch",
        1,
    ), error
    message = error["message"]
    if case == "report":
        assert message == (
            f"{rank}/env0/conda-meta/pkgy-1.0-0.json is not a conda package record: "
            "conda reports CorruptedEnvironmentError; "
            "rank 1 also failed, scenario_error: "
            "conda create --offline --quiet --yes --clone "
            f"{shlex.quote(str(rank / 'env0'))} -p {shlex.quote(str(rank / 'clone0'))} "
            "exited 1"
        )
        return
    assert message.startswith(
        f"{rank}/env0/conda-meta/pkgy-1.0-0.json is not a conda package record: "
    )
    assert message.endswith(
        "; rank 1 also failed, scenario_error: "
        f"conda create --offline --quiet --yes --clone "
        f"{shlex.quote(str(rank / 'env0'))} -p {shlex.quote(str(rank / 'clone0'))} "
        "exited 1"
    )
    assert "conda reports" not in message


@pytest.mark.skipif(shutil.which("true") is None, reason="needs true")
def test_child_spans_fill_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each child's span opens before its output pipes are created and closes
    after both pipes have drained, so no pipe setup or drain falls between spans:
    the order of those calls is checked for every child of three runs, which no
    runner's speed can change. The timing then bounds what is left: child spans
    fill all but 10 percent of the median run, apart from the work that runs
    between them by design, the signal hold around each child and the group
    cleanup, the kill, the reap, and the check that the group is empty, each timed
    here and set aside. Every reading is on `unqueued_clock`, which leaves out the
    time this thread waited for a CPU but still moves while it blocks, with the
    garbage collector off. CI runners on Python 3.13 left 4.6 to 5.6 percent
    unaccounted in every run, so the bound catches a gross leak, such as a wait
    between spans, and the order check carries the rest."""
    spans: list[int] = []
    cleanup: list[int] = []
    events: list[str] = []

    @contextmanager
    def timed() -> Iterator[None]:
        events.append("open")
        start = clock.now_ns()
        yield
        spans.append(clock.now_ns() - start)
        events.append("close")

    real_pipe, real_drain = os.pipe, child._drain

    def pipe() -> tuple[int, int]:
        events.append("pipe")
        return real_pipe()

    def drain(*args: Any) -> None:
        try:
            real_drain(*args)
        finally:
            events.append("drained")

    monkeypatch.setattr(os, "pipe", pipe)
    monkeypatch.setattr(child, "_drain", drain)

    def clocked(step: Callable[..., Any]) -> Callable[..., Any]:
        def run_step(*args: Any) -> Any:
            start = clock.now_ns()
            try:
                return step(*args)
            finally:
                cleanup.append(clock.now_ns() - start)

        return run_step

    monkeypatch.setattr(child, "_kill_group", clocked(child._kill_group))
    monkeypatch.setattr(child, "_group_live", clocked(child._group_live))
    monkeypatch.setattr(child, "_reap_child", clocked(child._reap_child))

    @contextmanager
    def held_stops() -> Iterator[Callable[[], None]]:
        held = hold()
        release = clocked(held.__enter__)()
        try:
            yield release
        finally:
            clocked(held.__exit__)(*sys.exc_info())

    monkeypatch.setattr(child, "held_stops", held_stops)
    true = [shutil.which("true") or ""]

    def unaccounted() -> float:
        spans.clear()
        cleanup.clear()
        t0 = clock.now_ns()
        for _ in range(20):
            child.run_child(true, os.environ, timed())
        window = clock.now_ns() - t0
        assert (len(spans), len(cleanup)) == (20, 100)
        return (window - sum(spans) - sum(cleanup)) / window

    with unqueued_clock() as clock:
        shares = [unaccounted() for _ in range(3)]
    # Every pipe and drain of a child lies inside that child's span.
    segments = "".join(
        {"open": "(", "close": ")", "pipe": "p", "drained": "d"}[e] for e in events
    )
    assert segments.count("(") == 60, segments
    assert all(
        s.startswith("pp") and s.count("d") == 2 for s in segments[1:-1].split(")(")
    ), segments
    assert segments.startswith("(") and segments.endswith(")"), segments
    assert sorted(shares)[1] < 0.10, shares


@pytest.mark.parametrize(
    ("owner", "name", "error"),
    [
        (os, "pipe", OSError(errno.EMFILE, "Too many open files")),
        (threading.Thread, "start", RuntimeError("can't start new thread")),
    ],
)
def test_failed_child_setup_closes_its_pipes(
    monkeypatch: pytest.MonkeyPatch, owner: object, name: str, error: Exception
) -> None:
    """A failure of the second pipe(2), or of the second reader's start, reaches
    the caller, and no descriptor that the call opened stays open once a reader
    that started has closed its read end at EOF. One that something else closes
    during the call does not count."""
    real = getattr(owner, name)
    calls: list[object] = []

    def fail_second(*args: object) -> object:
        calls.append(args)
        if len(calls) == 2:
            raise error
        return real(*args)

    monkeypatch.setattr(owner, name, fail_second)
    before = held()
    with pytest.raises(type(error)) as raised:
        child.run_child(["true"], os.environ)
    deadline = time.monotonic() + HANG_S
    while (left := held() - before) and time.monotonic() < deadline:
        time.sleep(0.01)

    assert (raised.value is error, len(calls), left) == (True, 2, set())


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize(
    ("key", "value"), [("maintenance.auto", "false"), ("gc.auto", "0")]
)
def test_run_git_turns_off_upkeep(key: str, value: str) -> None:
    # No git that PRISM starts may run maintenance or gc in the background.
    assert workflow.run_git("config", "--get", key) == f"{value}\n".encode()


@needs_git
def test_run_git_keeps_only_remote_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """git gets a caller's `GIT_SSH`, `GIT_SSH_COMMAND`, `GIT_SSH_VARIANT`,
    `GIT_SSL_CAINFO`, and `GIT_SSL_CAPATH`, which reach a `repo_url`, no other `GIT_` variable, and
    PRISM's `LC_ALL=C` over the caller's. `GIT_NAMESPACE` stands for every `GIT_`
    variable PRISM never names, so a denylist of the other four fails."""
    remote = [
        "GIT_SSH",
        "GIT_SSH_COMMAND",
        "GIT_SSH_VARIANT",
        "GIT_SSL_CAINFO",
        "GIT_SSL_CAPATH",
    ]
    stripped = [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_NAMESPACE",
    ]
    for name in remote + stripped:
        monkeypatch.setenv(name, str(tmp_path / name))
    monkeypatch.setenv("LC_ALL", "C.UTF-8")

    out = workflow.run_git("-C", str(tmp_path), "-c", "alias.vars=!env", "vars")

    assert b"LC_ALL=C" in out.splitlines()
    seen = {line.split(b"=", 1)[0].decode() for line in out.splitlines()}
    assert sorted(seen & {*remote, *stripped}) == [
        "GIT_SSH",
        "GIT_SSH_COMMAND",
        "GIT_SSH_VARIANT",
        "GIT_SSL_CAINFO",
        "GIT_SSL_CAPATH",
    ]


@needs_git
@pytest.mark.parametrize(
    ("scenario", "params", "phases"),
    [
        pytest.param(GIT_CLONE, {"events": 1}, [("clone", 1)], id="git_clone"),
        pytest.param(
            GIT_CLONE,
            {"events": 1, **WORKTREE},
            [("worktree", 1)],
            id="git_worktree",
        ),
        pytest.param(
            GIT_CLONE,
            {"events": 1, "mode": "status"},
            [("status", 1)],
            id="git_status",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            "swarm.checkout",
            {"readers": 0, "experiments_per_rank": 1},
            [("fork", 1), ("commit", 1), ("remove", 1)],
            id="swarm_checkout",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            "agent.session",
            {"start_method": "git_worktree", "commit": True, "git_status": True}
            | {"iterations": 1, "search_files": 2, "edit_files": 2},
            [("startup", 1), ("steady", 1)],
            id="agent_session",
            marks=pytest.mark.integration,
        ),
    ],
)
def test_git_ignores_the_callers_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    phases: list[tuple[str, int]],
) -> None:
    """A caller's `GIT_DIR`, `GIT_WORK_TREE`, and `GIT_INDEX_FILE`, as `git
    --git-dir=<repo> --work-tree=<dir> rebase --exec` exports them, reach no git that
    PRISM starts. The run passes verify on its own repo and leaves every file of the
    caller's repo as it was. Its `agent_session`, `git_status`, and `swarm_checkout`
    cases start git children and took 1.5 s or more in each of two local 2-CPU runs,
    so they run with the integration tests."""
    work, decoy = tmp_path / "decoy", tmp_path / "decoy.git"
    work.mkdir()
    (work / "file").write_bytes(b"decoy\n")
    workflow.commit_tree(str(work), str(decoy))

    def files() -> dict[str, bytes]:
        paths = (p for root in (work, decoy) for p in root.rglob("*"))
        return {str(p): p.read_bytes() for p in paths if p.is_file()}

    before = files()
    monkeypatch.setenv("GIT_DIR", str(decoy))
    monkeypatch.setenv("GIT_WORK_TREE", str(work))
    monkeypatch.setenv("GIT_INDEX_FILE", str(decoy / "index"))

    code, record = run(tmp_path, scenario, {**TEN_FILES, **params})

    assert code == 0, record["error"]
    assert [(p["name"], p["ops"]) for p in record["phases"]] == phases
    assert files() == before


def _phase_nfs(
    monkeypatch: pytest.MonkeyPatch, grown: Mapping[str, tuple[int, int, int]]
) -> None:
    """Make the target an NFS mount whose offload probe passes and whose counters
    around each phase grow each op of `grown` by its calls, errors, and bytes
    sent."""
    from prism_bench import runner
    from prism_bench.storage.clientstats import ClientReading, NfsOp

    monkeypatch.setattr(workflow, "read_nfs_ops", lambda path: {})
    monkeypatch.setattr(workflow, "check_copy_offload", lambda *args: None)
    after = {
        name: NfsOp(n, n, sent, 0, 0, 0, 0, errors)
        for name, (n, errors, sent) in grown.items()
    }
    readings = iter([{}, after])
    monkeypatch.setattr(
        runner, "read_client", lambda mount: ClientReading(next(readings), None)
    )


@needs_copy_file_range
@pytest.mark.parametrize(
    ("grown", "expected", "caveats"),
    [
        pytest.param(
            {"WRITE": (10, 0, 12000)},
            {
                "copy_calls": 0,
                "copy_errors": 0,
                "write_bytes": 12000,
                "client_share": 1.2,
                "fallback_nodes": [0],
                "offloaded": False,
            },
            ["copy not offloaded"],
            id="fallback",
        ),
        pytest.param(
            {"COPY": (1, 1, 300), "WRITE": (10, 0, 12000)},
            {
                "copy_calls": 0,
                "copy_errors": 1,
                "write_bytes": 12000,
                "client_share": 1.2,
                "fallback_nodes": [0],
                "offloaded": False,
            },
            ["copy not offloaded"],
            id="copy-refused",
        ),
        pytest.param(
            {"COPY": (10, 0, 3000)},
            {
                "copy_calls": 10,
                "copy_errors": 0,
                "write_bytes": 0,
                "client_share": 0.0,
                "fallback_nodes": [],
                "offloaded": True,
            },
            [],
            id="offloaded",
        ),
    ],
)
def test_copy_file_range_offload_judged_over_the_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    grown: Mapping[str, tuple[int, int, int]],
    expected: dict[str, Any],
    caveats: list[str],
) -> None:
    """The setup probe copies one file, so the copy phase judges offload again from
    the node's NFS counters around it: a copy that passed the probe but moved its
    bytes through the client records `offloaded` false and the share of the
    payload the client wrote, and the run still ends ok, since no promise covers
    offload."""
    from prism_bench.plan.evaluate import phase_caveats
    from prism_bench.record import PhaseRecord

    _phase_nfs(monkeypatch, grown)
    params = {**TEN_FILES, "method": "copy_file_range", "events": 1}

    code, record = run(tmp_path, "workflow.copy_tree", params)

    [phase] = record["phases"]
    assert (code, record["status"], phase["bytes"]) == (0, "ok", 10000)
    assert phase["copy_offload"] == expected
    assert list(phase_caveats(PhaseRecord.model_validate(phase))) == caveats


def test_copy_offload_only_on_nfs_copy_file_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`copy` moves every byte through the client by design, so its phase records
    no offload judgment, even on NFS."""
    _phase_nfs(monkeypatch, {"WRITE": (10, 0, 12000)})

    code, record = run(tmp_path, "workflow.copy_tree", {**TEN_FILES, "events": 1})

    [phase] = record["phases"]
    assert (code, phase["copy_offload"]) == (0, None)


@needs_copy_file_range
@pytest.mark.parametrize("corrupt", [False, True])
def test_copy_offload_caveat_does_not_override_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corrupt: bool,
) -> None:
    from prism_bench.plan.evaluate import phase_caveats
    from prism_bench.record import PhaseRecord

    _phase_nfs(monkeypatch, {"WRITE": (10, 0, 12000)})
    real = workflow.CopyTreeScenario.verify

    def verify(self: workflow.CopyTreeScenario, ctx: Any, params: Any) -> Any:
        if corrupt:
            path = (
                ctx.target
                / "prism-workflow"
                / ctx.run_id
                / "rank0/copy0/d0000/f00000003"
            )
            data = bytearray(path.read_bytes())
            data[0] ^= 0xFF
            path.write_bytes(bytes(data))
        return real(self, ctx, params)

    monkeypatch.setattr(workflow.CopyTreeScenario, "verify", verify)
    codes, record = run_ranks(
        "workflow.copy_tree",
        tmp_path,
        {**TEN_FILES, "method": "copy_file_range", "events": 1},
        1,
        monkeypatch,
    )
    [phase] = record["phases"]
    assert phase["copy_offload"]["offloaded"] is False
    assert phase_caveats(PhaseRecord.model_validate(phase)) == ("copy not offloaded",)
    if corrupt:
        assert (codes, record["status"], record["error"]["kind"]) == (
            [4],
            "failed",
            "verify_mismatch",
        )
        assert record["error"]["message"].endswith(
            "/rank0/copy0/d0000/f00000003 differs from the tree manifest (blake2b)"
        )
    else:
        assert (codes, record["status"], record["error"]) == ([0], "ok", None)
    for scenario in ("workflow.copy_tree", "agent.session"):
        page = (ROOT / f"src/prism_bench/scenarios/docs/{scenario}.md").read_text()
        assert "The caveat alone does not fail the run." in page
        assert "the run still ends ok" not in page
    metrics = (ROOT / "docs/metrics.md").read_text()
    assert "The caveat alone does not fail the run" in metrics
    assert "a phase that was not offloaded never fails its run" not in metrics
    record_doc = (ROOT / "docs/record.md").read_text()
    assert "The caveat alone does not fail the run." in record_doc
    assert "never fails its run" not in record_doc


@pytest.mark.parametrize("call", ["chmod", "utime"])
def test_untar_attribute_error_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    """A chmod or utime that the storage fails, on a file the op extracted, is a
    storage error: the run fails with `io_error`, where tarfile's default would
    log it and the op would count its bytes."""
    real = getattr(os, call)

    def eio(path: Any, *args: Any, **kwargs: Any) -> None:
        if "/extract0/" in os.fsdecode(path):
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        real(path, *args, **kwargs)

    monkeypatch.setattr(os, call, eio)

    code, record = run(tmp_path, "workflow.untar", {**TEN_FILES, "events": 1})

    assert (code, record["status"], record["error"]["kind"]) == (
        4,
        "failed",
        "io_error",
    )
    assert "Errno 5" in record["error"]["message"]
    assert "/extract0/d0000/f00000000" in record["error"]["message"]


FOUR_FILES = {"num_files": 4, "total_bytes": 4000, "size_distribution": "fixed"}


def flip_member(path: Path) -> None:
    """Flip a bit of the data of the first member of the plain tar at `path`."""
    data = bytearray(path.read_bytes())
    data[1024] ^= 1
    path.write_bytes(data)


def reverse_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `verify_tree` check the files of the manifest last to first."""
    real = workflow.verify_tree

    def reversed_files(check: Any, root: str, manifest: Any, *args: Any) -> None:
        files = manifest.files[::-1]
        real(check, root, manifest.model_copy(update={"files": files}), *args)

    monkeypatch.setattr(workflow, "verify_tree", reversed_files)


def reverse_archives(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `verify_archives` read the archives last to first."""
    real = workflow.verify_archives

    def reversed_archives(
        check: Any, archives: list[str], *args: Any, **kwargs: Any
    ) -> None:
        real(check, archives[::-1], *args, **kwargs)

    monkeypatch.setattr(workflow, "verify_archives", reversed_archives)


def reverse_indexes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the index check of `mode=status` read the indexes last to first."""
    real = workflow.GitCloneScenario._verify_status

    def reversed_indexes(self: Any, check: Any) -> None:
        self._indexes = dict(reversed(self._indexes.items()))
        real(self, check)

    monkeypatch.setattr(workflow.GitCloneScenario, "_verify_status", reversed_indexes)


class Objects(NamedTuple):
    """The 4 objects one verify check reads in order, how a test damages one, the
    read helper of `workflow` that reads them, and the words of a damaged one."""

    scenario: str
    params: dict[str, Any]
    helper: str
    name: Callable[[int], str]
    damage: Callable[[Path], None]
    words: str
    reverse: Callable[[pytest.MonkeyPatch], None]


CHECKED = {
    "tree": Objects(
        "workflow.untar",
        {**FOUR_FILES, "events": 1},
        "read_digest_and_close",
        lambda i: f"extract0/d0000/f{i:08d}",
        overwrite,
        "{path} differs from the tree manifest (blake2b)",
        reverse_tree,
    ),
    "archives": Objects(
        "workflow.tar",
        {**FOUR_FILES, "events": 4},
        "read_and_close",
        lambda i: f"archive-{i}.tar",
        flip_member,
        "{path} member d0000/f00000000 differs from the tree manifest",
        reverse_archives,
    ),
    "indexes": Objects(
        GIT_CLONE,
        {**STATUS, "events": 4, "cache": "cold"},
        "read_whole_and_close",
        lambda i: f"st{i}/.git/index",
        _flip,
        REWRITTEN.replace("{index}", "{path}"),
        reverse_indexes,
    ),
}
OWNERS: dict[str, type[Any]] = {
    "workflow.untar": UntarScenario,
    "workflow.tar": TarScenario,
    GIT_CLONE: workflow.GitCloneScenario,
}


def verify_with_faults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    check: str,
    damaged: list[int],
    n: int,
    kind: str,
    reverse: bool = False,
) -> tuple[int, dict[str, Any], list[str]]:
    """Run the scenario of `CHECKED[check]`, damage its objects `damaged` after
    the phase, make the `n`th read of its check fail as `kind` says, none when
    `n` is 0, with the objects read last to first when `reverse`, and return the
    exit code, the record, and the paths the check read."""
    objects = CHECKED[check]
    owner = OWNERS[objects.scenario]
    run_phase = owner.run_phase

    def run_then_damage(self: Any, *args: Any) -> None:
        run_phase(self, *args)
        ctx = next(a for a in args if isinstance(a, RunContext))
        rank0 = Path(ctx.target, "prism-workflow", ctx.run_id, "rank0")
        for i in damaged:
            objects.damage(rank0 / objects.name(i))

    monkeypatch.setattr(owner, "run_phase", run_then_damage)
    if reverse:
        objects.reverse(monkeypatch)
    names = {objects.name(i) for i in range(4)}
    read = fail_on_call(
        monkeypatch,
        workflow,
        objects.helper,
        n,
        kind,
        lambda path: path.split("/rank0/")[-1] in names,
    )
    code, record = run(tmp_path, objects.scenario, objects.params, named_paths([], 0.0))
    return code, record, read


def needs_git_for(check: str) -> list[pytest.MarkDecorator]:
    return [needs_git] if check == "indexes" else []


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize("reverse", [False, True], ids=["in-order", "reversed"])
@pytest.mark.parametrize(
    "check",
    [
        pytest.param(c, marks=[*needs_git_for(c), pytest.mark.integration])
        if c == "indexes"
        else pytest.param(c, marks=needs_git_for(c))
        for c in CHECKED
    ],
)
def test_verify_keeps_a_mismatch_through_a_later_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    check: str,
    reverse: bool,
    kind: str,
) -> None:
    """Two of the 4 files, archives, or worktree indexes that one verify check
    reads are damaged, and the read of the last one raises, for EMFILE, ENFILE, a
    raised EIO, or a bug. The run still fails with `verify_mismatch` naming the
    first damaged object the check read, the second in order or the third when
    the check reads last to first, with the raise after it. Its `indexes` cases run
    workflow.git_clone and its git children. Its `indexes-reversed-EMFILE` case took
    over 2 s on CI and the other seven took 1.5 s or more in each of two local 2-CPU
    runs, so they run with the integration tests."""
    code, record, read = verify_with_faults(
        tmp_path, monkeypatch, check, [1, 2], 4, kind, reverse
    )

    root = run_dir(tmp_path, record) / "rank0"
    witness = CHECKED[check].words.format(
        path=root / CHECKED[check].name(2 if reverse else 1)
    )
    message = record["error"]["message"]
    assert (code, record["error"]["kind"], len(read)) == (4, "verify_mismatch", 4)
    assert message.startswith(witness)
    assert later_words(kind, read[-1]) in message


def test_tree_verify_counts_each_planned_file_after_a_raise_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over 2 extractions of 4 files, verify's read of the second file of
    extraction 0 meets EIO and its read of the third raises EMFILE. The run fails
    with the raise, and the EIO follows as the rank's note with the 1 file it
    checked of all 8, the file whose read raised, the file after it, and the 4
    files of extraction 1 counted as skipped."""

    def extracted(path: str) -> bool:
        return "/rank0/extract" in path

    helper = "read_digest_and_close"
    fail_on_call(monkeypatch, workflow, helper, 2, "fault", extracted)
    read = fail_on_call(monkeypatch, workflow, helper, 3, "EMFILE", extracted)
    params = {**FOUR_FILES, "events": 2}
    code, record = run(tmp_path, "workflow.untar", params, named_paths([], 0.0))

    tree = run_dir(tmp_path, record) / "rank0" / "extract0" / "d0000"
    assert (code, record["error"]["kind"], record["error"]["message"], read) == (
        4,
        "scenario_error",
        (
            f"open of {tree}/f00000002 {EMFILE_WORDS}; rank 0 also failed, "
            f"scenario_error: verify faults: read EIO 1, first verify: read of "
            f"{tree}/f00000001 raised EIO; 1 of 1 archives, 1 of 8 files checked"
        ),
        [f"{tree}/f{i:08d}" for i in range(3)],
    )


@pytest.mark.parametrize("kind", LATER)
def test_tree_verify_keeps_a_mismatch_through_a_raised_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Two extracted files differ and the walk that looks for extra files then
    raises, for EMFILE, ENFILE, a raised EIO, or a bug, and the run still fails
    with `verify_mismatch` naming the first file that differs, with the raise
    after it."""
    walk = walk_kept

    def raising(top: Any, *args: Any, **kwargs: Any) -> Any:
        if str(top).endswith("/rank0/extract0"):
            later_error(kind, str(top))
        return walk(top, *args, **kwargs)

    monkeypatch.setattr(workflow, "walk_kept", raising)
    code, record, _ = verify_with_faults(tmp_path, monkeypatch, "tree", [1, 2], 0, kind)

    root = run_dir(tmp_path, record) / "rank0"
    message = record["error"]["message"]
    assert (code, record["error"]["kind"]) == (4, "verify_mismatch")
    assert message.startswith(
        CHECKED["tree"].words.format(path=root / CHECKED["tree"].name(1))
    )
    assert later_words(kind, str(root / "extract0")) in message


@pytest.mark.parametrize(
    ("check", "damaged", "kind", "want"),
    [
        pytest.param("tree", [], "none", (0, None, None), id="tree-healthy"),
        pytest.param(
            "tree",
            [],
            "EMFILE",
            (4, "scenario_error", "raised EMFILE"),
            id="tree-emfile",
        ),
        pytest.param(
            "tree",
            [],
            "ENFILE",
            (4, "scenario_error", "raised ENFILE"),
            id="tree-enfile",
        ),
        pytest.param(
            "tree",
            [],
            "EIO",
            (4, "scenario_error", "Input/output error"),
            id="tree-eio",
        ),
        pytest.param(
            "tree", [], "bug", (4, "scenario_error", "bug while reading"), id="tree-bug"
        ),
        pytest.param(
            "tree", [1], "none", (4, "verify_mismatch", "differs"), id="tree-damaged"
        ),
        pytest.param(
            "tree",
            [1],
            "fault",
            (4, "verify_mismatch", "verify faults: read EIO 1"),
            id="tree-damaged-then-fault",
        ),
        pytest.param(
            "tree", [], "fault", (4, "scenario_error", "read EIO 1"), id="tree-fault"
        ),
        pytest.param("archives", [], "none", (0, None, None), id="archives-healthy"),
        pytest.param(
            "archives",
            [],
            "EMFILE",
            (4, "scenario_error", "raised EMFILE"),
            id="archives-emfile",
        ),
        pytest.param(
            "archives",
            [1],
            "none",
            (4, "verify_mismatch", "member d0000/f00000000 differs"),
            id="archives-damaged",
        ),
        pytest.param(
            "archives",
            [1],
            "fault",
            (4, "verify_mismatch", "verify faults: read EIO 1"),
            id="archives-damaged-then-fault",
        ),
        pytest.param(
            "indexes",
            [],
            "EMFILE",
            (4, "scenario_error", "raised EMFILE"),
            id="indexes-emfile",
            marks=[needs_git, pytest.mark.integration],
        ),
        pytest.param(
            "indexes",
            [1],
            "fault",
            (4, "verify_mismatch", "verify faults: read EIO 1"),
            id="indexes-damaged-then-fault",
            marks=[needs_git, pytest.mark.integration],
        ),
    ],
)
def test_verify_outcome_without_a_mismatch_and_a_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    check: str,
    damaged: list[int],
    kind: str,
    want: tuple[int, str | None, str | None],
) -> None:
    """A healthy run passes, a raise of the last read of a check with nothing
    damaged keeps its own kind, a damaged object alone fails with
    `verify_mismatch`, and a read that returns its EIO counts as a verify
    fault, after the mismatch when an object was damaged. Its
    `indexes-damaged-then-fault` and `indexes-emfile` cases run workflow.git_clone
    and its child processes and took 1.5 s or more in each of two local 2-CPU runs,
    so they run with the integration tests."""
    n = 0 if kind == "none" else 4
    code, record, _ = verify_with_faults(tmp_path, monkeypatch, check, damaged, n, kind)

    error = record["error"] or {}
    assert (code, error.get("kind")) == want[:2]
    assert want[2] is None or want[2] in error["message"]


def test_untar_verify_keeps_a_file_a_cut_listing_showed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verify listing that returns a file the tree manifest does not list, then
    fails with EIO, fails the run with `verify_mismatch` naming the file, with
    the EIO after it."""
    verify = UntarScenario.verify

    def plant_then_verify(self: UntarScenario, ctx: RunContext, params: Any) -> None:
        tree = Path(ctx.target, "prism-workflow", ctx.run_id, "rank0", "extract0")
        (tree / "d0000" / "extra").write_bytes(b"x")
        with monkeypatch.context() as m:
            cut_scan(m, lambda p: p == f"{tree}/d0000", ["extra"])
            verify(self, ctx, params)

    monkeypatch.setattr(UntarScenario, "verify", plant_then_verify)
    code, record = run(tmp_path, "workflow.untar", {**TEN_FILES, "events": 1})

    error = record["error"]
    first, rest = error["message"].split("; ", 1)
    assert (code, error["kind"]) == (4, "verify_mismatch")
    assert first.endswith("/rank0/extract0/d0000/extra is not in the tree manifest")
    assert rest.startswith("verify faults: listdir EIO 1, first verify: listdir of ")


def test_untar_verify_keeps_a_file_a_listing_showed_before_emfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verify listing that returns a file the tree manifest does not list, then
    fails with EMFILE, which `classify` raises, fails the run with
    `verify_mismatch` naming the file, with the EMFILE after it."""
    verify = UntarScenario.verify

    def plant_then_verify(self: UntarScenario, ctx: RunContext, params: Any) -> None:
        tree = Path(ctx.target, "prism-workflow", ctx.run_id, "rank0", "extract0")
        (tree / "d0000" / "extra").write_bytes(b"x")
        with monkeypatch.context() as m:
            cut_scan(m, lambda p: p == f"{tree}/d0000", ["extra"], errno.EMFILE)
            verify(self, ctx, params)

    monkeypatch.setattr(UntarScenario, "verify", plant_then_verify)
    code, record = run(tmp_path, "workflow.untar", {**TEN_FILES, "events": 1})

    error = record["error"]
    first, rest = error["message"].split("; ", 1)
    assert (code, error["kind"]) == (4, "verify_mismatch")
    assert first.endswith("/rank0/extract0/d0000/extra is not in the tree manifest")
    assert rest.startswith("rank 0 also failed, scenario_error: listdir of "), rest
    assert "raised EMFILE: the client ran out of file descriptors" in rest


@pytest.mark.parametrize("holder", [0, 1], ids=["rank0", "rank1"])
def test_untar_mismatch_of_any_rank_survives_its_later_emfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, holder: int
) -> None:
    """On 3 ranks, a listing of rank `holder`'s extraction returns a file the tree
    manifest does not list and then fails with EMFILE, which `classify` raises.
    The run fails with `verify_mismatch` naming that file and that rank, with
    the EMFILE after it as that rank's own failure."""
    verify = UntarScenario.verify

    def plant_then_verify(self: UntarScenario, ctx: RunContext, params: Any) -> None:
        if ctx.rank.rank != holder:
            verify(self, ctx, params)
            return
        tree = Path(ctx.target, "prism-workflow", ctx.run_id, f"rank{holder}")
        listing = tree / "extract0" / "d0000"
        (listing / "extra").write_bytes(b"x")
        with monkeypatch.context() as m:
            cut_scan(m, lambda p: p == str(listing), ["extra"], errno.EMFILE)
            verify(self, ctx, params)

    monkeypatch.setattr(UntarScenario, "verify", plant_then_verify)
    params = {**TEN_FILES, "events": 1}
    codes, record = run_ranks("workflow.untar", tmp_path, params, 3, monkeypatch)

    listing = (
        f"{tmp_path}/prism-workflow/{record['run_id']}/rank{holder}/extract0/d0000"
    )
    error = record["error"]
    message = (
        f"{listing}/extra is not in the tree manifest; rank {holder} also failed, "
        f"scenario_error: listdir of {listing} raised EMFILE: the client ran out "
        "of file descriptors, a client limit and not a storage error; raise "
        "RLIMIT_NOFILE or fs.file-max"
    )
    assert (codes, error["kind"], error["rank"], error["message"]) == (
        [4, 4, 4],
        "verify_mismatch",
        holder,
        message,
    )


def test_untar_verify_judges_names_before_a_stat_that_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verify listing that returns a file the tree manifest does not list beside
    an entry whose `stat` raises EMFILE fails the run with `verify_mismatch`
    naming the file, with the EMFILE after it."""
    verify = UntarScenario.verify

    def plant_then_verify(self: UntarScenario, ctx: RunContext, params: Any) -> None:
        tree = Path(ctx.target, "prism-workflow", ctx.run_id, "rank0", "extract0")
        (tree / "extra").write_bytes(b"x")
        with monkeypatch.context() as m:
            untyped_scan(m, lambda p: p == str(tree), {"d0000"}, errno.EMFILE)
            verify(self, ctx, params)

    monkeypatch.setattr(UntarScenario, "verify", plant_then_verify)
    code, record = run(tmp_path, "workflow.untar", {**TEN_FILES, "events": 1})

    error = record["error"]
    first, rest = error["message"].split("; ", 1)
    assert (code, error["kind"]) == (4, "verify_mismatch")
    assert first.endswith("/rank0/extract0/extra is not in the tree manifest")
    assert rest.startswith("rank 0 also failed, scenario_error: stat of "), rest
    assert "raised EMFILE: the client ran out of file descriptors" in rest


def test_cleanup_left_counts_what_a_cut_listing_showed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workspace whose listing returns one file before EIO counts that file as
    left."""
    ws = tmp_path / "ws"
    ws.mkdir()
    for name in ("a", "b"):
        (ws / name).write_bytes(b"")
    cut_scan(monkeypatch, lambda p: p == str(ws), ["b"])

    assert cleanup_left([str(ws)]) == {"files": 1, "dirs": 1, "first": f"{ws}/b"}


def test_untar_verify_judges_no_entry_whose_type_it_cannot_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A healthy extracted directory whose listed type cannot be read, as a
    DT_UNKNOWN entry whose `stat` fails with EIO, fails the run with
    `scenario_error` naming that `stat`, and is never an extra file."""
    verify = UntarScenario.verify

    def untyped_verify(self: UntarScenario, ctx: RunContext, params: Any) -> None:
        tree = Path(ctx.target, "prism-workflow", ctx.run_id, "rank0", "extract0")
        with monkeypatch.context() as m:
            untyped_scan(m, lambda p: p == str(tree), {"d0000"})
            verify(self, ctx, params)

    monkeypatch.setattr(UntarScenario, "verify", untyped_verify)
    code, record = run(tmp_path, "workflow.untar", {**TEN_FILES, "events": 1})

    tree = f"{run_dir(tmp_path, record)}/rank0/extract0"
    message = (
        f"verify faults: stat EIO 1, first verify: stat of {tree}/d0000 raised EIO; "
        "1 of 1 archives, 10 of 10 files checked"
    )
    assert (code, record["error"]["kind"], record["error"]["message"]) == (
        4,
        "scenario_error",
        message,
    )


def test_cleanup_left_counts_an_entry_whose_type_it_cannot_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A left entry whose listed type cannot be read still counts as left, in
    `files`, and the walk does not go into it."""
    ws = tmp_path / "ws"
    (ws / "d").mkdir(parents=True)
    (ws / "d" / "f").write_bytes(b"")
    untyped_scan(monkeypatch, lambda p: p == str(ws), {"d"})

    assert cleanup_left([str(ws)]) == {"files": 1, "dirs": 1, "first": f"{ws}/d"}


def _one_dir_tree(tmp_path: Path) -> tuple[Path, workflow.TreeManifest]:
    """Write a tree of one file, `healthy_dir/file`, and return its root and its
    manifest."""
    root = tmp_path / "tree"
    (root / "healthy_dir").mkdir(parents=True)
    content = b"correct seeded fixture"
    (root / "healthy_dir" / "file").write_bytes(content)
    digest = hashlib.blake2b(content).hexdigest()
    entry = workflow.TreeFile(
        path="healthy_dir/file", size=len(content), blake2b=digest
    )
    return root, workflow.TreeManifest(seed=0, files_per_dir=1, files=[entry])


@pytest.mark.parametrize("untyped", [False, True], ids=["healthy", "type-eio"])
def test_verify_tree_reads_an_unread_type_as_an_error_not_an_extra_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, untyped: bool
) -> None:
    """A healthy tree passes `verify_tree`. When its directory's listed type
    cannot be read, as a DT_UNKNOWN entry whose `stat` fails with EIO, the check
    fails with `scenario_error` naming that `stat`, since the error proves no
    extra file."""
    root, manifest = _one_dir_tree(tmp_path)
    if untyped:
        untyped_scan(monkeypatch, lambda p: p == str(root), {"healthy_dir"})

    got = judged(lambda check: workflow.verify_tree(check, str(root), manifest))

    message = (
        f"verify faults: stat EIO 1, first verify: stat of {root}/healthy_dir "
        "raised EIO; 1 of 1 files checked"
    )
    want = (ErrorKind.SCENARIO_ERROR, message) if untyped else None
    assert (got and (got.kind, got.message)) == want


@pytest.mark.parametrize("compression", ["none", "gz"])
def test_tar_records_no_bound_from_an_archive_that_fails_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compression: str
) -> None:
    """Rank 0's first archive is cut to 1024 bytes before verify, and the run fails
    with `verify_mismatch` while its record keeps no distinct bound, since only an
    archive that verify passed may bound the bytes."""
    real = workflow.TarScenario.verify
    written: list[int] = []

    def verify(self: workflow.TarScenario, ctx: RunContext, params: Any) -> None:
        suffix = ".tar.gz" if params.compression == "gz" else ".tar"
        archive = Path(f"{workflow._rank_dir(ctx)}/archive-0{suffix}")
        if ctx.rank.rank == 0:
            written.append(archive.stat().st_size)
            os.truncate(archive, 1024)
        real(self, ctx, params)

    monkeypatch.setattr(workflow.TarScenario, "verify", verify)
    params = {
        "num_files": 2,
        "total_bytes": 32768,
        "size_distribution": "fixed",
        "events": 2,
        "seed": 7,
        "compression": compression,
    }
    code, record = run(tmp_path, "workflow.tar", params)

    assert (code, record["error"]["kind"]) == (4, "verify_mismatch")
    assert record["phases"][0]["bytes"] == 2 * written[0]
    assert written[0] > 32768
    assert record["data_pattern"] == "seeded:7"
