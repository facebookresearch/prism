# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`agent.session`, the file access of coding agents that share one filesystem. A
measured startup materializes one workspace per agent from a seeded source tree, then
seeded steps search, edit, and append notes in it, and a measured cleanup may remove
it, in one or more waves, with each agent of a rank in its own forked process when a
rank runs more than one."""

from __future__ import annotations

import errno
import math
import os
import random
import re
import resource
import shutil
import struct
import sys
import time
from array import array
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import cache, partial
from hashlib import blake2b
from pathlib import Path
from statistics import NormalDist
from typing import (
    Annotated,
    Any,
    ClassVar,
    Literal,
    NamedTuple,
    cast,
    get_args,
)

from pydantic import (
    Field,
    NonNegativeInt,
    PositiveInt,
    field_validator,
    model_validator,
)

if sys.version_info >= (3, 11):
    from typing import assert_never
else:
    from typing_extensions import assert_never

from prism_bench.dist.context import ContextConflict, RankContext
from prism_bench.errors import (
    ErrorKind,
    PrismError,
    RequirementMissing,
    ScenarioError,
    call_each,
    error_words,
    fd_exhaustion,
    noted,
)
from prism_bench.hostfiles import host_listing, host_value
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import ChildRecord, Property, WorkloadInfo
from prism_bench.runner import (
    check_requirements,
    expand_target,
    make_root,
    remove_empty,
    remove_roots,
    remove_tree,
    say,
    sum_children,
)
from prism_bench.scenarios.access import MAX_ZIPF_S, OpClass, zipf_cum
from prism_bench.scenarios.agent_profiles import resolve
from prism_bench.scenarios.base import (
    ByteCount,
    Check,
    Json,
    Judgment,
    PhaseSpec,
    Requirement,
    RunContext,
    VerifyContext,
    check_on_target,
    held_open_unpromised,
    op_range,
    reserve_fds,
)
from prism_bench.scenarios.child import ChildFailed, ChildTally
from prism_bench.scenarios.coord import check_world
from prism_bench.scenarios.cpu import (
    RUN_DELAY_READ,
    AgentCpu,
    CpuReads,
    LimitWatch,
    counter_rise,
    run_delay_ns,
    rusage_delta,
    v1_cgroup,
)
from prism_bench.scenarios.reposhape import (
    RepoShape,
    build_repo,
    load_repo_manifest,
    repo_shape,
    text_stream,
    tree_profiles,
)
from prism_bench.scenarios.think import (
    MAX_THINK_SCALE,
    installed_profiles,
    stratified_uniforms,
    think_profiles,
)
from prism_bench.scenarios.workers import (
    WORKER_FD,
    Workers,
    release_deadline,
    wait_due,
)
from prism_bench.scenarios.workflow import (
    COPY_CHUNK,
    GIT_AUTHOR,
    GIT_FSYNC,
    Content,
    CopyMethod,
    TreeFile,
    TreeManifest,
    TreeParams,
    build_tree,
    cleanup_left,
    commit_tree,
    copy_tree,
    extract_archive,
    load_manifest,
    place_file,
    probe_route,
    require_copy_file_range,
    require_tar_data_filter,
    run_git,
    tree_sizes,
    verify_archives,
    verify_tree,
    write_archive,
)
from prism_bench.stats import lag_summary
from prism_bench.storage.buffers import SEED_CHUNK, AlignedBuffer, seeded_bytes
from prism_bench.storage.cache import CachePolicy, Durability, IoMode
from prism_bench.storage.clientstats import (
    cgroup_dir,
    cgroup_kind,
    v1_line,
    v2_mount,
)
from prism_bench.storage.faults import (
    Fault,
    FaultTally,
    Syscall,
    classify,
    close_failed,
    close_named,
    exists_listed,
    listed_names,
    missing,
    pread_at,
    read_and_close,
    read_before,
    read_digest_and_close,
    read_whole_and_close,
    rmtree_counting,
    stat_size,
    storage_failed,
)
from prism_bench.storage.posix import (
    MOUNTINFO,
    IoError,
    apply_durability,
    close_deferred,
    closing_on_error,
    mount_entry,
    open_for,
    raise_walk_error,
    read_existing,
    read_full,
    write_full,
)
from prism_bench.units import MAX_WAIT_MS, Millis, PositiveMillis, PositiveSeconds
from prism_bench.verdict import Failure, outcome

StartMethod = Literal[
    "copy", "copy_file_range", "reflink", "hardlink", "untar", "git_worktree"
]
Share = Literal["private", "dir", "tree", "file"]
"""What agents share: own trees, shared directories, one shared tree, or one hot
file."""
# A note is the agent and the step, seeded filler, then a 16-byte blake2b of the rest.
_NOTE_HEAD = struct.Struct("<QQ")
_DIGEST = 16
_PROBE_PHASE: dict[str, OpClass] = {f"op-{cls}": cls for cls in get_args(OpClass)}
# Steady edits write one of this many payloads, cut from one seeded stream made in
# setup, so no payload is generated inside the steady window, where each took
# 2.5 ms, a 1 MiB seeded chunk even for a 4 KiB edit (measured 2026-10-25).
_PAYLOADS = 16
_SMAPS_ROLLUP = "/proc/self/smaps_rollup"
_PROC = "/proc"
"""Process table read by `_uid_threads`, which tests replace with crafted entries."""

PART_CLASS: Mapping[str, tuple[OpClass | None, Literal["workspace", "memory"]]] = {
    "walk": ("stat", "workspace"),
    "lstat_pass": ("stat", "workspace"),
    "git_status": ("stat", "workspace"),
    "search": ("read", "workspace"),
    "scan": ("grep", "workspace"),
    "edit": ("edit", "workspace"),
    "note": ("append", "memory"),
    "memory_scan": ("grep", "memory"),
    "peer": ("read", "memory"),
    "commit": ("edit", "workspace"),
    "read_check": (None, "workspace"),
}
"""Each part of a steady step, in step order, with its op class and the role whose
root it touches. A step looks up its files in one part, `walk` under a `walk` other
than `paths`, `git_status` under `git_status`, and `lstat_pass` otherwise. Edits go
to the scratch root when `scratch_target` is set, as the startup `mounts` doc shows.
`read_check`, the hashing of the search or scan reads of a shared tree, runs after
the step span, so the step's time leaves it out, and it makes no file op and has no
class. A class's share of step time sums its parts, so
no part counts twice."""
PartSums = dict[str, dict[str, int]]
"""`{part: {"n", "ops", "ns"}}`: per step part, the steps that ran it, their file
ops, and their summed ns."""
_CHILD_IO = "children of agent processes; the agents' own file IO cannot be told apart"
"""Why an agent phase's `child.io` is None: the rank's /proc/self/io counters, or
an agent's, hold the agent's own file IO beside its git children's."""


class AgentSessionParams(TreeParams):
    """The params of `agent.session`."""

    iterations: PositiveInt = 30_000
    """Steady steps per agent, a cap when `duration_s` is set."""
    agents_per_rank: PositiveInt = 1
    """Agent processes per rank. Above 1 the rank forks them during setup and only
    coordinates; 1 runs the agent in the rank process."""
    release: Literal["sequential", "deadline"] = "sequential"
    """How the agents of a rank start `startup`, `steady`, and `cleanup`:
    `sequential` starts each agent as soon as its start message arrives, one agent
    after another; `deadline` has every agent wait, outside every op, until one
    shared start time, 2 ms plus 20 us per agent of the rank after the phase start.
    Probe phases always start at a shared time."""
    start_method: StartMethod = "copy"
    """How startup makes each workspace: `copy`, `copy_file_range`, `reflink`,
    `hardlink`, `untar`, or `git_worktree`."""
    share: Share = "private"
    """What agents share in the workspace: `private` own trees, `dir` agent-tagged
    files in shared directories, `tree` one tree all agents read and edit, `file`
    every pick on one file of that tree."""
    share_group: PositiveInt | None = None
    """Agents per sharing group; each group of this many consecutive agents shares
    its own directories or tree. Null puts every agent in one group."""
    setup_rank: NonNegativeInt = 0
    """The rank that makes the run directory and builds the source tree, its archive
    or repo, and the shared trees in setup. A rank on another node moves the client
    that created every file."""
    search_files: NonNegativeInt = 20
    """Files each step reads whole."""
    edit_files: NonNegativeInt = 2
    """Other files each step rewrites at their size."""
    edit_mode: Literal["rename", "inplace"] = "rename"
    """How a step rewrites a file: `rename` writes a temporary file and renames it
    over the file; `inplace` opens the file with `O_TRUNC` and writes it again, as
    most editors save. Under `share=tree` and `file`, `inplace` records
    `inplace_atomic`, which no filesystem promises, in place of `atomic_replace`."""
    peer_reads: NonNegativeInt = 4
    """Peer agents whose last note each step reads."""
    note_size: Annotated[ByteCount, Field(ge=64, le=0x7FFFF000)] = 256
    """Bytes in each step's note, such as `1KiB`, at least 64."""
    zipf_s: Annotated[float, Field(ge=0, le=MAX_ZIPF_S)] = 0.0
    """Skew of a step's picks: 0 draws distinct files uniformly; above 0
    draws with replacement, file k weighted 1/(k+1)^s, so low-index files and their
    directories are hot. At most `MAX_ZIPF_S`, 16."""
    workspace_target: str | None = None
    """Directory for workspaces and the hub repo, a template with `${VAR}` as for
    --target; null uses --target."""
    memory_target: str | None = None
    """Directory for the notes files, the agents' memory; null uses --target."""
    scratch_target: str | None = None
    """Directory where edits are written instead of the workspace, such as node-local
    tmp; null edits in place."""
    commit: bool = False
    """End each step with `git add -A` and `git commit` into the one hub repo; needs
    start_method=git_worktree and share=private."""
    duration_s: PositiveSeconds | None = 300.0
    """Seconds after which each agent stops its steady steps, the stonewall; null
    runs all `iterations` steps."""
    think_ms: Millis = 0.0
    """Mean think time between one agent's steady steps, in ms, drawn by `think_dist`
    per step; 0 runs steps back to back unless `think_dist=profile`, which takes its
    gaps from `think_profile`."""
    think_dist: Literal["exponential", "lognormal", "fixed", "profile"] = "exponential"
    """How each think gap before a steady step is drawn: `exponential` with mean
    `think_ms`; `lognormal` with mean `think_ms` and `think_sigma`; `fixed`, every
    gap `think_ms`; or `profile`, from the quantile table that `think_profile`
    names. `think_scale` then scales every gap and `think_max_ms` caps it."""
    think_sigma: Annotated[float, Field(gt=0, le=3)] | None = None
    """The standard deviation of the natural log of the gaps under
    `think_dist=lognormal`, such as 0.91; null otherwise."""
    think_profile: str | None = None
    """The think profile that `think_dist=profile` draws gaps from, a versioned
    quantile table of the gaps between an agent's tool calls, such as
    `public-openhands@1`. A name without `@<version>` takes the newest installed
    version, and the record holds the version it took."""
    think_scale: Annotated[float, Field(ge=0, le=MAX_THINK_SCALE)] = 1.0
    """A factor on every think gap, after the draw and before `think_max_ms`, at most
    `MAX_THINK_SCALE`, 1000, with `think_ms * think_scale` at most `MAX_WAIT_MS`. 0
    runs steps back to back whatever the distribution; 0.1 keeps its shape at a
    tenth of its time."""
    think_max_ms: PositiveMillis | None = None
    """The longest think gap in ms, after `think_scale`; a longer draw becomes this
    gap. Null caps nothing."""
    probes: tuple[OpClass, ...] = ()
    """Op classes to time alone, one phase `op-<class>` each after steady, in the
    OpClass order."""
    probe_ops: PositiveInt = 1
    """Ops per agent in each probe phase."""
    probe_gap_ms: Millis = 0.0
    """Spacing of op starts in a probe phase: above 0, op i of every agent starts at
    the deadline plus i gaps, one burst per op index; 0 starts op 0 at the deadline
    and runs the rest back to back."""
    probe_root: Literal["workspace", "memory"] = "workspace"
    """Where probes act: the workspace tree, or the notes directory of the memory
    root, the agent-memory path class."""
    episodes: PositiveInt = 1
    """Waves of startup, steady steps, and cleanup; above 1 needs cleanup=true."""
    cleanup: bool = False
    """Remove each agent's workspace in a measured cleanup phase."""
    cleanup_errors: Literal["fail", "count"] = "fail"
    """What a storage error of the cleanup op does: `fail` stops the run; `count`
    counts it by syscall and errno, goes on removing the rest, and reports what was
    left. Needs cleanup=true."""
    search: Literal["pick", "scan"] = "pick"
    """`pick` reads `search_files` seeded files; `scan` walks the workspace and reads
    every regular file, as a recursive grep does."""
    git_status: bool = False
    """Run `git status --porcelain` in the workspace in place of the lstat pass; needs
    start_method=git_worktree."""
    walk: Literal["paths", "readdir", "readdir_shuffled"] = "paths"
    """How a step looks up its files: `paths` lstats each file by its path;
    `readdir` lists each directory of the agent's files and lstats the agent's
    files in listing order, as `ls -l` and `find` do; `readdir_shuffled` lists each
    directory, then lstats the agent's files of it in a seeded order fixed in setup,
    so the order never follows the listing."""
    memory_scan: bool = False
    """After its note, list `notes/` and read notes files whole."""
    memory_files: PositiveInt | None = None
    """Notes files one memory scan reads, a seeded sample; null reads all."""
    tree_profile: str = "flat"
    """The shape of the source tree: `flat`, the tree that `num_files`,
    `total_bytes`, `files_per_dir`, and `size_distribution` describe, or an
    installed tree profile of a public repository or Python environment, such as
    `repo-medium@1`, which sets every file's path and size. A name without
    `@<version>` takes the newest installed version, and the record holds the
    version it took."""
    content: Content = "binary"
    """The bytes of the tree's files and of each edit: `binary`, seeded bytes, or
    `text`, which needs a `tree_profile`: the tree then holds Python modules,
    tests, and text, and each edit writes seeded text."""

    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        v: {
            "think_dist": "exponential",
            "think_sigma": None,
            "think_profile": None,
            "think_scale": 1.0,
            "think_max_ms": None,
            "edit_mode": "rename",
            "walk": "paths",
            "setup_rank": 0,
            "cleanup_errors": "fail",
            "tree_profile": "flat",
            "content": "binary",
            "release": "sequential",
        }
        for v in (8, 12)
    }

    @field_validator("think_profile")
    @classmethod
    def _installed(cls, value: str | None) -> str | None:
        return (
            None if value is None else resolve(think_profiles(), "think_profile", value)
        )

    @field_validator("tree_profile")
    @classmethod
    def _tree_installed(cls, value: str) -> str:
        return resolve(tree_profiles(), "tree_profile", value, ("flat",))

    @model_validator(mode="after")
    def _consistent(self) -> AgentSessionParams:
        broken = next((rule for rule in _RULES if rule.broken(self)), None)
        if broken is None:
            return self
        message = broken.message
        raise ValueError(message if isinstance(message, str) else message(self))

    def world_error(self, world_size: int, nodes: tuple[int, int] | None) -> str | None:
        if self.setup_rank < world_size:
            return None
        return (
            f"setup_rank={self.setup_rank} needs at least {self.setup_rank + 1} "
            f"ranks, the job has {world_size}"
        )

    def tools(self) -> Mapping[str, str]:
        return {"git": "git"} if self.start_method == "git_worktree" else {}

    def unscaled(self) -> frozenset[str]:
        # A profile, not these params, sets the tree, and under `tree` and `file`
        # one tree serves the whole group, not one copy per agent.
        if self.tree_profile == "flat" and self.share not in ("tree", "file"):
            return frozenset()
        return frozenset({"num_files", "total_bytes"})


class _Rule(NamedTuple):
    """A cross-field rule of `AgentSessionParams`: `broken` holds for params that
    break it, and `message`, or `message(params)`, is the validation detail."""

    broken: Callable[[AgentSessionParams], bool]
    message: str | Callable[[AgentSessionParams], str]


# In the order checked, since a params set that breaks two rules reports the first.
_RULES = (
    _Rule(
        lambda p: p.git_status and p.start_method != "git_worktree",
        "git_status=true needs start_method=git_worktree",
    ),
    _Rule(
        lambda p: p.memory_files is not None and not p.memory_scan,
        "memory_files needs memory_scan=true",
    ),
    _Rule(
        lambda p: p.commit and p.start_method != "git_worktree",
        "commit=true needs start_method=git_worktree",
    ),
    _Rule(
        lambda p: p.commit and p.share != "private",
        "commit=true needs share=private, since each agent commits on its own "
        "worktree branch",
    ),
    _Rule(
        lambda p: p.commit and p.scratch_target is not None,
        "commit=true needs scratch_target=null",
    ),
    _Rule(
        lambda p: p.share == "dir" and p.start_method not in get_args(CopyMethod),
        "share=dir needs start_method copy, copy_file_range, reflink, or hardlink, "
        "since untar and git cannot write agent-tagged names",
    ),
    _Rule(
        lambda p: p.share in ("tree", "file") and p.start_method != "copy",
        lambda p: (
            f"share={p.share} needs start_method=copy, since setup makes the "
            "shared tree once"
        ),
    ),
    _Rule(
        lambda p: p.share_group is not None and p.share == "private",
        "share_group needs share other than private",
    ),
    _Rule(
        lambda p: p.scratch_target is not None and p.share != "private",
        "scratch_target needs share=private",
    ),
    _Rule(
        lambda p: p.zipf_s > 0 and p.share == "file",
        "zipf_s > 0 needs share other than file, which sends every pick to one file",
    ),
    _Rule(
        lambda p: p.search_files + p.edit_files > _tree_files(p),
        lambda p: (
            f"search_files + edit_files is {p.search_files + p.edit_files}, "
            f"above {_files_words(p)}"
        ),
    ),
    _Rule(
        lambda p: len(set(p.probes)) < len(p.probes),
        lambda p: (
            f"probes lists {next(c for c in p.probes if p.probes.count(c) > 1)} twice"
        ),
    ),
    _Rule(
        lambda p: (
            not {"rename", "unlink"}.isdisjoint(p.probes) and "create" not in p.probes
        ),
        "probes rename and unlink need create, which makes their names",
    ),
    _Rule(
        lambda p: "rmdir" in p.probes and "mkdir" not in p.probes,
        "probes rmdir needs mkdir, which makes its directories",
    ),
    _Rule(
        lambda p: p.episodes > 1 and not p.cleanup,
        "episodes > 1 needs cleanup=true, since each wave starts from a fresh "
        "workspace",
    ),
    _Rule(
        lambda p: p.cleanup and p.share != "private",
        "cleanup=true needs share=private; time unlinks in a shared directory with "
        'probes=["create","unlink"] under share=dir',
    ),
    _Rule(
        lambda p: bool(p.probes) and p.episodes > 1,
        "probes need episodes=1, since probe phases run once",
    ),
    _Rule(
        lambda p: p.think_dist == "lognormal" and p.think_sigma is None,
        "think_dist=lognormal needs think_sigma, the standard deviation of the log "
        "of the gaps, such as 0.91",
    ),
    _Rule(
        lambda p: p.think_sigma is not None and p.think_dist != "lognormal",
        "think_sigma needs think_dist=lognormal",
    ),
    _Rule(
        lambda p: p.think_dist == "profile" and p.think_profile is None,
        lambda p: (
            f"think_dist=profile needs think_profile; installed: {installed_profiles()}"
        ),
    ),
    _Rule(
        lambda p: p.think_profile is not None and p.think_dist != "profile",
        "think_profile needs think_dist=profile",
    ),
    _Rule(
        lambda p: p.think_ms * p.think_scale > MAX_WAIT_MS,
        f"think_ms * think_scale must be at most {MAX_WAIT_MS}, so a mean gap "
        "stays under MAX_WAIT_S",
    ),
    _Rule(
        lambda p: p.think_dist == "profile" and p.think_ms != 0,
        "think_dist=profile takes its gaps from think_profile; leave think_ms at 0 "
        "and scale the profile with think_scale",
    ),
    _Rule(
        lambda p: (
            p.edit_mode == "inplace"
            and p.start_method == "hardlink"
            and p.scratch_target is None
        ),
        "edit_mode=inplace needs a start_method other than hardlink, or "
        "scratch_target, since an edit in place would write through the link into "
        "the source tree",
    ),
    _Rule(
        lambda p: p.walk != "paths" and p.git_status,
        lambda p: (
            f"walk={p.walk} needs git_status=false, since git status replaces the "
            "lstat pass"
        ),
    ),
    _Rule(
        lambda p: p.cleanup_errors == "count" and not p.cleanup,
        "cleanup_errors=count needs cleanup=true",
    ),
    _Rule(
        lambda p: (
            p.tree_profile != "flat"
            and any(
                getattr(p, k) != AgentSessionParams.model_fields[k].default
                for k in (
                    "num_files",
                    "total_bytes",
                    "files_per_dir",
                    "size_distribution",
                )
            )
        ),
        lambda p: (
            f"tree_profile={p.tree_profile} sets the files, sizes, and directories of "
            "the tree; leave num_files, total_bytes, files_per_dir, and "
            "size_distribution at their defaults"
        ),
    ),
    _Rule(
        lambda p: p.content == "text" and p.tree_profile == "flat",
        "content=text needs a tree_profile, whose tree it fills with source text",
    ),
)


def _tree_files(params: AgentSessionParams) -> int:
    """Return the number of files of the source tree: `num_files`, or the files of
    every part of the `tree_profile`, which no seed changes."""
    if params.tree_profile == "flat":
        return params.num_files
    tree = tree_profiles()[params.tree_profile]
    parts = [tree] if tree.site_packages is None else [tree, tree.site_packages]
    return sum(kind.count for part in parts for kind in part.kinds.values())


def _files_words(params: AgentSessionParams) -> str:
    """Word the source tree's file count for a rule's message."""
    if params.tree_profile == "flat":
        return f"num_files={params.num_files}"
    return f"the {_tree_files(params)} files of tree_profile={params.tree_profile}"


class _Step(NamedTuple):
    """The seeded choices of one step: the manifest indices it reads, the indices it
    rewrites with each payload's index below `_PAYLOADS`, and the note it appends."""

    search: list[int]
    edits: list[tuple[int, int]]
    note: bytes


class _CompactPlan(NamedTuple):
    """The steady steps of one agent as flat arrays, so a step holds no Python
    object: step s's search picks and then its edit picks at
    `picks[s * (search_files + edit_files):]`, its payload indices at
    `payload_ids[s * edit_files:]`, its note at `notes[s * note_size:]`, its
    think gap at `gaps[s]`, with `gaps` None when every gap is 0, and the agents
    whose notes its memory scan reads at `memory[s * m:]`, `m` being
    `_memory_width`, with `memory` None when the scan reads every notes file."""

    picks: memoryview[int]
    payload_ids: memoryview[int]
    notes: memoryview[int]
    gaps: array[int] | None
    memory: memoryview[int] | None = None

    @property
    def nbytes(self) -> int:
        """The bytes the arrays hold."""
        gaps = 0 if self.gaps is None else self.gaps.itemsize * len(self.gaps)
        memory = 0 if self.memory is None else self.memory.nbytes
        arrays = self.picks.nbytes + self.payload_ids.nbytes + self.notes.nbytes
        return arrays + gaps + memory


class _Roots(NamedTuple):
    """This rank's role roots, each `<role target>/prism-agent/<run_id>`: the
    workspace root holds the workspaces, `shared`, and `repo.git`, the memory root
    the notes, and the scratch root, None without `scratch_target`, the edits."""

    workspace: str
    memory: str
    scratch: str | None


class _ProbePlan(NamedTuple):
    """Where an agent's probe ops act and what they write, made in setup: `root`, the
    tree its `grep` scans, `targets`, the picked file and its directory for each op
    i, and `records`, the `_probe_records` of the agent."""

    root: str
    targets: list[tuple[str, str]]
    records: list[tuple[bytes, bytes]]


@dataclass
class SharedFaults:
    """What one agent's steady steps met on the shared tree under `tree` and `file`,
    where peers replace the files it reads: `checked`, the lstats and whole-file
    reads of tree files the checks judge, `temp_reads`, the reads of peers' temp
    files that a scan judged, which hold no version to compare, `estale` and
    `missing`, the tries that raised ESTALE or a path lookup's ENOENT, `torn`, the
    reads of a tree file that held no whole version, with the first of each, and
    `lost_edits`, the edits whose `os.replace` raised ETXTBSY and so never landed.
    `faults` counts the tries that any other fault ended, and each listing of a
    shared directory that any errno ended, by `<syscall> <errno>`, which no check
    judges, `fault_at` names the first of each key, and `unread` counts by key the
    tries of `faults` that ended an lstat or read of a tree file, each an event of the
    checks that its fault left unjudged. At every share level, `unlisted` counts
    the agent's files that a listing of `walk=readdir` did not return, with the
    first in `first_unlisted`, and `repeated` the extra entries of its files that
    a listing returned more than once, with the first in `first_repeated`."""

    checked: int = 0
    temp_reads: int = 0
    estale: int = 0
    missing: int = 0
    torn: int = 0
    lost_edits: int = 0
    unlisted: int = 0
    repeated: int = 0
    first_estale: str | None = None
    first_unlisted: str | None = None
    first_repeated: str | None = None
    first_missing: str | None = None
    first_torn: str | None = None
    faults: dict[str, int] = field(default_factory=dict)
    fault_at: dict[str, tuple[str, str]] = field(default_factory=dict)
    """Who met the first fault of each key of `faults`, such as `agent 0 step 0`,
    and its path."""
    unread: dict[str, int] = field(default_factory=dict)

    def count(self, fault: Fault, where: str) -> bool:
        """Count `fault`, met by the lstat, read, or close of the path that `where`
        names, and return whether the checks judge that try: True for ESTALE, or an
        ENOENT of a lookup, and False for any other fault, counted by
        `count_unjudged`. Each example is `<where>: <syscall> raised <errno>`."""
        witness = f"{where}: {fault.syscall} raised {fault.errno}"
        if fault.errno == "ESTALE":
            self.estale += 1
            self.first_estale = self.first_estale or witness
        elif missing(fault):
            self.missing += 1
            self.first_missing = self.first_missing or witness
        else:
            self.count_unjudged(fault, where)
            return False
        return True

    def count_unjudged(self, fault: Fault, where: str) -> None:
        """Count `fault`, met by the call that `where` names and judged by no
        check, in `faults`, with the first of each key in `fault_at`, where
        `where` loses the `<syscall> <path>` that ends it, so `agent 0 step 0
        read <path>` met it as `agent 0 step 0`."""
        self.faults[fault.key] = self.faults.get(fault.key, 0) + 1
        head = where.removesuffix(f" {fault.path}")
        reader = head.rpartition(" ")[0] if head != where else where
        self.fault_at.setdefault(fault.key, (reader, fault.path))

    def count_torn(self, where: str, why: str) -> None:
        """Count the read that `where` names as torn, with the example `<where>:
        <why>`."""
        self.torn += 1
        self.first_torn = self.first_torn or f"{where}: {why}"


@dataclass
class TreeCheck:
    """How one agent checks its steady lstats and reads of a shared tree under
    `tree` and `file`, where peers replace the files it reads.

    `faults` counts what they meet. `files` maps each tree path to its manifest
    size and the blake2b digests of its whole versions: its manifest version and
    each edit payload that an agent of the group plans to write to that path.
    `kept` holds one step's reads of tree files, one after another, so `judge`
    hashes them after the step span closes. `met` names the errno of the first
    storage error the open step met, which `_steady` fails the step's op with."""

    faults: SharedFaults
    files: Mapping[str, tuple[int, frozenset[bytes]]]
    kept: memoryview
    pending: list[tuple[str, str, int, int]] = field(default_factory=list)
    """Each read since the last `judge`: its path, its `where`, its offset in `kept`,
    and the bytes it read."""
    used: int = 0
    """The bytes of `kept` that the pending reads take."""
    met: str | None = None

    def count(self, fault: Fault, where: str) -> bool:
        """Note `fault` in `met`, count it by `faults.count`, and return what that
        returns."""
        self.met = self.met or fault.errno
        return self.faults.count(fault, where)

    def count_unjudged(self, fault: Fault, where: str) -> None:
        """Note `fault` in `met` and count it by `faults.count_unjudged`."""
        self.met = self.met or fault.errno
        self.faults.count_unjudged(fault, where)

    def count_try(self, fault: Fault, where: str) -> bool:
        """Count `fault`, which ended an lstat or read of a tree file, an event of
        the checks, by `count`, and return what that returns. A try that the
        checks do not judge also counts in `faults.unread`."""
        judged = self.count(fault, where)
        if not judged:
            self.faults.unread[fault.key] = self.faults.unread.get(fault.key, 0) + 1
        return judged

    def count_close(
        self, shut: Fault, where: str, got: int | Fault, judged: bool
    ) -> None:
        """Count `shut`, the fault of the close after a read that returned `got`,
        in a try that the checks judge when `judged`. A try is one event of
        `no_estale` with at most one violation, so the close's ESTALE counts by
        `count` only when the read judged raised no ESTALE of its own. Any other
        errno of the close, or a close after a read that the checks do not judge,
        counts by `count_unjudged`."""
        if not judged or shut.errno != "ESTALE":
            self.count_unjudged(shut, where)
        elif not (isinstance(got, Fault) and got.errno == "ESTALE"):
            self.count(shut, where)

    def read(self, path: str, buf: AlignedBuffer, where: str) -> int | None:
        """Read the tree file `path` whole, in reads of `len(buf.view)` bytes, into
        `kept` after the step's earlier reads, and return the bytes read, or None
        when a storage error ends the read, which `count` counts as `<where> read
        <path>`. The read counts in `faults.checked` unless a fault other than
        ESTALE or an open's ENOENT ended it, and `judge` judges a whole read. A
        close that fails counts by `count_close`, and a whole read is still judged."""
        got, shut = _read_checked_and_close(path, buf, self.kept[self.used :])
        at = f"{where} read {path}"
        judged = not isinstance(got, Fault) or self.count_try(got, at)
        self.faults.checked += judged
        if shut is not None:
            self.count_close(shut, at, got, judged)
        if isinstance(got, Fault):
            return None
        self.pending.append((path, where, self.used, got))
        self.used += self.files[path][0]
        return got

    def judge(self) -> int:
        """Count each read since the last call that holds no whole version, by its
        length or by its digest, in `faults.count_torn`, then empty `kept` for the
        next step and return the reads judged."""
        for path, where, at, got in self.pending:
            size, versions = self.files[path]
            if got != size:
                self.faults.count_torn(f"{where} read {path}", f"{got} of {size} bytes")
            elif blake2b(self.kept[at : at + size]).digest() not in versions:
                why = f"{got} bytes of no whole version (blake2b)"
                self.faults.count_torn(f"{where} read {path}", why)
        judged = len(self.pending)
        self.pending.clear()
        self.used = 0
        return judged

    def prefault(self) -> None:
        """Write a zero to each page of `kept`, so no step span takes the page faults
        of its first touch. Call it in the process that reads into `kept`, since a
        forked child that writes a page its parent touched faults again."""
        page = os.sysconf("SC_PAGESIZE")
        self.kept[::page] = bytes(len(self.kept[::page]))


class _StepEnv(NamedTuple):
    """What one agent's phases share, made in setup, so no phase window holds the
    work of making paths or checks. Each startup and steady phase gets a fresh
    `children`, and each steady phase fresh `parts`."""

    g: int
    ws: str
    view: list[str]
    edit_view: list[str]
    notes: str
    notes_dir: str
    memory_names: list[str]
    peers: list[str]
    scan_root: str
    check: TreeCheck | None
    faults: SharedFaults
    walk: Callable[[_StepEnv, int, int], int]
    edit: Callable[
        [AgentSessionParams, _StepEnv, Sequence[int], Sequence[memoryview]], int
    ]
    buf: AlignedBuffer
    parts: PartSums
    children: ChildTally
    clock: Callable[[], int]
    defer_close: Callable[[int], None]


def _source_sizes(params: AgentSessionParams) -> list[int]:
    """Return the file sizes that `load_manifest` or `load_repo_manifest` checks
    against the source tree."""
    if params.tree_profile == "flat":
        return tree_sizes(
            params.num_files, params.total_bytes, params.size_distribution, params.seed
        )
    return [size for _, size in repo_shape(params.tree_profile, params.seed).files]


def _kept_bytes(params: AgentSessionParams, sizes: Sequence[int]) -> int:
    """Return the bytes of one agent's `TreeCheck.kept` under `tree` and `file`, one
    step's reads, at most `search_files` of the largest file, or every file under
    `scan`, plus one chunk, since `_read_whole` keeps a file's last read only when a
    whole chunk fits."""
    step_reads = sum(sizes)
    if params.search == "pick":
        step_reads = params.search_files * max(sizes)
    return step_reads + COPY_CHUNK


# Allowances for what the other terms of `_preflight_verdict` do not count, each a
# margin over its measurement (Python 3.12). A forked agent's set size less its
# plan, `agent_pss_kib` less `agent_plan_bytes` in the startup raw doc's `harness`,
# was about 2.6 MiB with `agents_per_rank=64`, which splits the shared pages 65
# ways. The margin is for the shared pages an agent copies once it writes them. The
# peak RSS of `prism run agent.session` at the defaults, less the plan, payloads,
# and chunk that the estimate counts, was about 52 MiB. What the rank holds when it
# checks is counted again by the rank's allowance, though `MemAvailable` and the
# cgroup's room already leave it out, so those budgets err toward refusing.
_AGENT_BYTES = 8 << 20
_RANK_BYTES = 64 << 20
# What a Recorder keeps per op: its latency, end, and bytes, each an array("q").
_OP_BYTES = 24


class PreflightFacts(NamedTuple):
    """What `_preflight_facts` reads of a node's limits before any agent forks. A
    limit it cannot read is None, and the check that needs it is skipped."""

    pids_max: int | None
    pids_current: int | None
    pids_path: str | None
    """The cgroup whose `pids.max - pids.current` is the least of the rank's
    cgroup and the levels above it."""
    uid: int
    nproc_soft: int
    nproc_hard: int
    nproc_used: int | None
    """The threads that run as `uid`, None when `RLIMIT_NPROC` does not bind,
    since the soft limit is unlimited or the rank runs as root."""
    nofile_soft: int
    nofile_hard: int
    held_fds: int
    file_max: int
    files_open: int
    phys_bytes: int
    mem_available_bytes: int | None
    cgroup_room_bytes: int | None
    """The least `memory.max - memory.current` of the rank's cgroup v2 and the
    levels above it, with the page cache the kernel can reclaim counted as room."""


class PreflightVerdict(NamedTuple):
    """What `_preflight_verdict` decides: each need, the soft limits to raise by
    name, and the message of the first check that fails, or None."""

    needs: dict[str, int | None]
    raises: dict[str, int]
    failure: str | None


def _plan_bytes(params: AgentSessionParams, agents: int) -> int:
    """Return the bytes of one agent's `_compact_plan` of a run of `agents` agents,
    without building it."""
    code = 2 if params.num_files <= 1 << 16 else 4
    pauses = params.think_ms > 0 or params.think_dist == "profile"
    step = (
        (params.search_files + params.edit_files) * code
        + params.edit_files
        + params.note_size
        + (8 if pauses else 0)
        + _memory_width(params, agents) * (2 if agents <= 1 << 16 else 4)
    )
    return params.episodes * params.iterations * step


def _preflight_verdict(
    facts: PreflightFacts,
    params: AgentSessionParams,
    local_world: int,
    rank: int,
    agents: int = 1,
) -> PreflightVerdict:
    """Return the verdict of the checks, in order, of the processes the rank's node
    may start, the threads its uid may run, the open files of one process and of
    the node, and the memory the rank's share of the node holds, for `rank` of
    `local_world` ranks on its node in a run of `agents` agents. A soft limit
    below a need that the hard limit holds is raised, not failed."""
    a, n = params.agents_per_rank, local_world
    lead = f"agent.session rank {rank}"
    # Under git_worktree an agent runs at most one git child at a time.
    git = params.start_method == "git_worktree"
    # 16 for the threads and helper processes that the ranks start later.
    procs = a * n * (2 if git else 1) + 16
    nproc = None if facts.nproc_used is None else facts.nproc_used + procs
    # The fds a phase leaves open under durability none, which `reserve_fds` makes
    # room for in each process, so only the node's count holds them here.
    deferred = 0
    if params.durability is Durability.NONE:
        deferred = _deferred_fds(params)[0]
    rank_fds = facts.held_fds + a + 64
    # A forked agent keeps only fds 0 to WORKER_FD, and a rank that is its own
    # agent keeps its own.
    agent_fds = (facts.held_fds if a == 1 else WORKER_FD + 1) + 64
    fds = max(rank_fds, agent_fds)
    node_fds = n * (rank_fds + a * (agent_fds + deferred))
    steps = params.iterations
    keeps_reads = params.share in ("tree", "file")
    sizes = _source_sizes(params) if params.edit_files or keeps_reads else []
    kept_bytes = _kept_bytes(params, sizes) if keeps_reads else 0
    agent_bytes = (
        _plan_bytes(params, agents) + _OP_BYTES * steps + COPY_CHUNK + kept_bytes
    )
    rank_bytes = _RANK_BYTES
    if params.edit_files:
        largest = max(sizes)
        rank_bytes += largest + (_PAYLOADS - 1) * min(largest, SEED_CHUNK)
    if a > 1:
        # A forked agent's own pages, and every agent's ops that the rank's
        # Recorder merges. A rank that is its own agent holds neither.
        agent_bytes += _AGENT_BYTES
        rank_bytes += _OP_BYTES * a * steps
    memory = rank_bytes + a * agent_bytes
    terms = {
        "physical": facts.phys_bytes,
        "available": facts.mem_available_bytes,
        "cgroup": facts.cgroup_room_bytes,
    }
    budget, which = min((v // n, k) for k, v in terms.items() if v is not None)
    needs = {
        "pids_need": procs,
        "nproc_need": nproc,
        "nofile_need": fds,
        "node_files_need": node_fds,
        "memory_need_bytes": memory,
        "memory_budget_bytes": budget,
    }
    pids_room = None
    if facts.pids_max is not None and facts.pids_current is not None:
        pids_room = facts.pids_max - facts.pids_current
    nproc_hard = facts.nproc_hard
    nproc_limited = nproc_hard != resource.RLIM_INFINITY
    files_room = facts.file_max - facts.files_open
    failure = None
    if pids_room is not None and procs > pids_room:
        failure = (
            f"{lead} would start {procs} processes on its node ({a} agents x {n} "
            f"ranks per node{' x 2 for git' if git else ''} + 16), but cgroup "
            f"{facts.pids_path} allows {pids_room} more (pids.max {facts.pids_max}, "
            f"pids.current {facts.pids_current}). Lower agents_per_rank or raise "
            "the job's pids limit"
        )
    elif nproc is not None and nproc_limited and nproc > nproc_hard:
        failure = (
            f"{lead} would run {nproc} processes as uid {facts.uid} "
            f"({facts.nproc_used} now, {procs} more), above the hard RLIMIT_NPROC "
            f"{nproc_hard}. Lower agents_per_rank or raise it with ulimit -Hu"
        )
    elif fds > facts.nofile_hard:
        failure = (
            f"{lead} needs {fds} open files in one process ({a} agent sockets "
            f"beside the {facts.held_fds} descriptors the rank holds), above the "
            f"hard RLIMIT_NOFILE {facts.nofile_hard}. Raise it with ulimit -Hn"
        )
    elif node_fds > files_room:
        failure = (
            f"{lead} needs about {node_fds} open files on its node ({n} ranks per "
            f"node x ({rank_fds} + {a} agents x {agent_fds + deferred})), but the "
            f"node allows {files_room} more (fs.file-max {facts.file_max}, "
            f"{facts.files_open} open). Lower agents_per_rank, or iterations under "
            "durability=none"
        )
    elif memory > budget:
        failure = (
            f"{lead} would hold about {memory} bytes of plans and agent memory ({a} "
            f"agents x {agent_bytes} each, plus {rank_bytes} for the rank), more "
            f"than {budget}, its share of the node's {which} memory over {n} ranks "
            f"per node. Lower agents_per_rank ({a}), iterations ({steps}), episodes "
            f"({params.episodes}), or note_size ({params.note_size})"
        )
        if keeps_reads:
            fix = "Use a smaller tree"
            if params.search == "pick":
                fix = f"Lower search_files ({params.search_files})"
            failure += f". Each agent keeps {kept_bytes} bytes for reads. {fix}"
    raises = {}
    if failure is None:
        if nproc is not None and facts.nproc_soft < nproc:
            raises["RLIMIT_NPROC"] = nproc
        if facts.nofile_soft < fds:
            raises["RLIMIT_NOFILE"] = fds
    return PreflightVerdict(needs, raises, failure)


def _cgroup_room(controller: str) -> tuple[int, int, Path] | None:
    """Return the `<controller>.max` and `<controller>.current` of the level with
    the least room between them, of this process's cgroup of `controller` and the
    levels above it that its mount shows, with the level, or None when no level
    sets a number. The `memory.current` of `memory` leaves out the page cache the
    kernel can reclaim, the `file` less the `shmem` of `memory.stat`. A controller
    on a cgroup v1 hierarchy is read there, where only `pids` has these files, so
    `memory` there gives None."""
    line = v1_line(controller) if cgroup_kind() in ("v1", "hybrid") else None
    if line is None:
        cgroup, mount = cgroup_dir(), v2_mount()
    else:
        cgroup, mount = v1_cgroup(controller, line) or (None, None)
    if cgroup is None or mount is None:
        return None
    found = []
    for level in [cgroup, *cgroup.parents]:
        if not level.is_relative_to(mount.point):
            break
        try:
            limit = int((level / f"{controller}.max").read_text())
            used = int((level / f"{controller}.current").read_text())
        except (OSError, ValueError):
            # `max`, or a level without the file, such as the root cgroup, sets
            # no limit.
            continue
        if controller == "memory":
            # The kernel reclaims page cache before a charge fails at memory.max,
            # so only the cache of shmem and tmpfs, which it cannot drop, counts.
            stat = dict(
                row.split() for row in host_value(level / "memory.stat").splitlines()
            )
            used -= int(stat["file"]) - int(stat["shmem"])
        found.append((limit - used, limit, used, level))
    if not found:
        return None
    _, limit, used, level = min(found, key=lambda f: f[0])
    return limit, used, level


def _uid_threads(uid: int) -> int:
    """Return the threads of every process whose real uid is `uid`, which
    `RLIMIT_NPROC` counts (setrlimit(2)), from `/proc/<pid>/status`."""
    total = 0
    for pid in filter(str.isdigit, os.listdir(_PROC)):
        try:
            text = host_listing(f"{_PROC}/{pid}/status")
        except OSError:
            continue
        fields = dict(line.split(":", 1) for line in text.splitlines())
        if int(fields["Uid"].split()[0]) == uid:
            total += int(fields["Threads"])
    return total


def _preflight_facts() -> PreflightFacts:
    """Read the `PreflightFacts` of this rank and its node."""
    pids = _cgroup_room("pids")
    memory = _cgroup_room("memory")
    uid = os.getuid()
    nproc_soft, nproc_hard = resource.getrlimit(resource.RLIMIT_NPROC)
    binds = nproc_soft != resource.RLIM_INFINITY and os.geteuid() != 0
    nofile_soft, nofile_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    file_max = int(host_value("/proc/sys/fs/file-max"))
    files_open = int(host_value("/proc/sys/fs/file-nr").split()[0])
    # Linux before 3.14 has no MemAvailable (proc(5)).
    meminfo = host_value("/proc/meminfo")
    available = re.search(r"^MemAvailable:\s+(\d+) kB", meminfo, re.MULTILINE)
    return PreflightFacts(
        pids_max=None if pids is None else pids[0],
        pids_current=None if pids is None else pids[1],
        pids_path=None if pids is None else str(pids[2]),
        uid=uid,
        nproc_soft=nproc_soft,
        nproc_hard=nproc_hard,
        nproc_used=_uid_threads(uid) if binds else None,
        nofile_soft=nofile_soft,
        nofile_hard=nofile_hard,
        held_fds=len(os.listdir("/dev/fd")),
        file_max=file_max,
        files_open=files_open,
        phys_bytes=os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        mem_available_bytes=None if available is None else int(available[1]) << 10,
        cgroup_room_bytes=None if memory is None else memory[0] - memory[1],
    )


def _preflight(rank: RankContext, params: AgentSessionParams) -> dict[str, Any]:
    """Check that this rank's node can hold its agents, before any forks, raise the
    soft limits the agents need, and return the facts and needs for the startup
    raw doc. A failed check, or a soft limit that setrlimit refuses to raise,
    raises `ContextConflict` (kind `context_conflict`, exit 2)."""
    facts = _preflight_facts()
    agents = rank.world_size * params.agents_per_rank
    verdict = _preflight_verdict(
        facts, params, rank.local_world_size, rank.rank, agents
    )
    if verdict.failure is not None:
        raise ContextConflict(verdict.failure)
    limits = {
        "RLIMIT_NPROC": (facts.nproc_soft, facts.nproc_hard),
        "RLIMIT_NOFILE": (facts.nofile_soft, facts.nofile_hard),
    }
    for name, need in verdict.raises.items():
        soft, hard = limits[name]
        try:
            resource.setrlimit(getattr(resource, name), (need, hard))
        except (ValueError, OSError):
            raise ContextConflict(
                f"agent.session rank {rank.rank} needs a soft {name} of {need}, but "
                f"setrlimit refused to raise it from {soft}. Raise it before the job "
                "starts"
            ) from None
    return {**facts._asdict(), **verdict.needs}


def _add_part(sums: PartSums, part: str, n: int, ops: int, ns: int) -> None:
    """Add `n` steps of `part` with `ops` file ops and `ns` to `sums`."""
    total = sums.setdefault(part, {"n": 0, "ops": 0, "ns": 0})
    total["n"] += n
    total["ops"] += ops
    total["ns"] += ns


def _agent_children(tally: ChildTally) -> ChildRecord | None:
    """Return the children of `tally`, with their IO unknown, or None when it
    counted none."""
    return tally.record(None, _CHILD_IO) if tally.codes else None


def _gitfile(ws: str, g: int) -> str:
    """Return the text of the gitfile of agent g's worktree under `ws`. Raises
    `IoError` (kind `io_error`, exit 4) naming an `open`, read, or close of it
    that failed, as `posix.read_existing` does, and an `open` that found no
    file."""
    path = f"{ws}/rank{g}/ws/.git"
    if (got := read_existing(path)) is None:
        raise IoError(f"open of {path} raised ENOENT")
    return got.decode()


def _shared_ws(root: str, share_group: int | None, g: int) -> str:
    """Return `S`, the workspace that agent g's sharing group shares under `root`."""
    group = "" if share_group is None else f"/g{g // share_group:05d}"
    return f"{root}/shared{group}/ws"


def share_path(
    root: str, share: Share, share_group: int | None, g: int, rel: str
) -> str:
    """Return where agent g sees the tree file `rel` under the run directory `root`.

    Under `private` it is the agent's own `<root>/rank<g>/ws/<rel>`. The other
    levels share `S`, which is `<root>/shared/ws` when `share_group` is None and
    `<root>/shared/g<g // share_group:05d>/ws` otherwise. `dir` tags the file name,
    `S/<dir>/a<g:05d>-<name>`, or `S/a<g:05d>-<name>` for a file at the top of the
    tree, and `tree` and `file` give `S/<rel>`.
    """
    if share == "private":
        return f"{root}/rank{g}/ws/{rel}"
    if share == "dir":
        head, tail = rel.rpartition("/")[::2]
        return os.path.join(_shared_ws(root, share_group, g), head, f"a{g:05d}-{tail}")
    return f"{_shared_ws(root, share_group, g)}/{rel}"


def _plan(params: AgentSessionParams, g: int, step: int) -> _Step:
    """Return the choices of step `step` of agent `g`, which `run_phase` makes and
    `verify` replays without storage. At `zipf_s` 0 the picks are distinct and
    uniform, and above 0 they are drawn with replacement by the weights of
    `access.zipf_cum`. Under `share=file` every pick is file 0, after the same draw,
    so seeds and notes match the other levels. Each edit draws a payload index."""
    rng = random.Random(f"{params.seed}:{g}:{step}")
    files, n = range(_tree_files(params)), params.search_files + params.edit_files
    if params.zipf_s > 0:
        picks = rng.choices(files, cum_weights=zipf_cum(len(files), params.zipf_s), k=n)
    else:
        picks = rng.sample(files, n)
    if params.share == "file":
        picks = [0] * len(picks)
    edits = [(k, rng.getrandbits(64) % _PAYLOADS) for k in picks[params.search_files :]]
    filler = params.note_size - _NOTE_HEAD.size - _DIGEST
    body = _NOTE_HEAD.pack(g, step) + seeded_bytes(rng, filler)
    note = body + blake2b(body, digest_size=_DIGEST).digest()
    return _Step(picks[: params.search_files], edits, note)


def _compact_plan(params: AgentSessionParams, g: int, agents: int = 1) -> _CompactPlan:
    """Return agent g's `episodes * iterations` steady steps of a run of `agents`
    agents as `_plan` draws them, their `_think_gaps`, drawn only when a gap can
    be above 0, and the `memory_picks` of each step's memory scan when it reads
    `memory_files` of the notes files."""
    steps = params.episodes * params.iterations
    edits, size = params.edit_files, params.note_size
    width = params.search_files + edits
    # A pick is a manifest index, below the tree's file count.
    code = "H" if _tree_files(params) <= 1 << 16 else "I"
    # Allocated whole, since an array grown step by step keeps spare room.
    picks = array(code, [0]) * (steps * width)
    payload_ids = array("B", [0]) * (steps * edits)
    notes = bytearray(steps * size)
    for s in range(steps):
        step = _plan(params, g, s)
        edited, ids = [k for k, _ in step.edits], [j for _, j in step.edits]
        picks[s * width : (s + 1) * width] = array(code, step.search + edited)
        payload_ids[s * edits : (s + 1) * edits] = array("B", ids)
        notes[s * size : (s + 1) * size] = step.note
    # At think_ms 0 every gap is 0 unless a profile, which ignores think_ms, draws
    # it, so skipping the draw saves setup time.
    pauses = params.think_ms > 0 or params.think_dist == "profile"
    gaps = array("q", _think_gaps(params, g)) if pauses else None
    memory = None
    if width := _memory_width(params, agents):
        kind = "H" if agents <= 1 << 16 else "I"
        memory = array(kind, [0]) * (steps * width)
        for s in range(steps):
            drawn = memory_picks(params.seed, g, s, agents, width)
            memory[s * width : (s + 1) * width] = array(kind, drawn)
    return _CompactPlan(
        memoryview(picks),
        memoryview(payload_ids),
        memoryview(notes),
        gaps,
        None if memory is None else memoryview(memory),
    )


def _ran_gaps(plan: _CompactPlan, first: int, ran: int) -> list[int] | None:
    """Return the planned gaps of the `ran` steps from step `first` of `plan`, or
    None when every gap is 0."""
    return None if plan.gaps is None else plan.gaps[first : first + ran].tolist()


def _pss_kib() -> int | None:
    """Return this process's proportional set size in KiB, which splits each page
    it shares among the processes that map it, so the values of a rank and its
    agents add up, or None where `/proc/self/smaps_rollup` cannot be read, as on
    Linux before 4.14."""
    try:
        text = host_value(_SMAPS_ROLLUP)
    except OSError:
        return None
    [kib] = [line.split()[1] for line in text.splitlines() if line.startswith("Pss:")]
    return int(kib)


def _payload(seed: int, offset: int, size: int, content: Content) -> memoryview:
    """Return the `size` bytes at `offset` of a run's payload stream, the seeded
    stream of a 64-bit draw of `random.Random(f"{seed}:payload")`, which no file of
    the tree starts as, or for `text` content its `text_stream`. So
    `_payload(seed, 0, n, content)[offset:][:size]` is the same bytes for any n of
    at least `offset + size`."""
    stream = random.Random(f"{seed}:payload").getrandbits(64)
    if content == "text":
        return memoryview(text_stream(stream, offset, max(size, 1)))[:size]
    buf = AlignedBuffer(max(size, 1))
    buf.fill_seeded(stream, offset)
    return buf.view[:size]


def _payload_step(files: Sequence[TreeFile]) -> int:
    """Return the offset between payloads j and j + 1 in the stream: the largest
    file's size, at most `SEED_CHUNK`, so a tree of small files needs one chunk."""
    return min(max(f.size for f in files), SEED_CHUNK)


def _wave(name: str) -> tuple[str, int]:
    """Split a phase name into its kind, `startup`, `steady`, `cleanup`, or an
    `op-<class>` probe phase, and its episode, 0 for a name without one."""
    if name in _PROBE_PHASE:
        return name, 0
    kind, _, episode = name.partition("-")
    return kind, int(episode or 0)


def _nap(ns: int) -> None:
    """Sleep `ns` ns with `time.sleep`, which never spins, unlike `ctx.sleep`."""
    time.sleep(ns / 10**9)


def _await_release(
    ctx: RunContext, params: AgentSessionParams, phase: PhaseSpec, t0: int, cpus: int
) -> dict[str, int]:
    """Under `release=deadline`, in a phase other than a probe phase, wait until the
    shared start time of the phase that started at `t0`, and return the agent's
    `wake_ns`, its first clock read here minus `t0`, its `go_miss_ns`, and its
    `start_lag_ns`, the clock reading its wait ended on minus `t0`. It spins before
    that time only when the rank's agents number at most `cpus`, its allowed CPUs.
    Otherwise return no keys at once."""
    if params.release == "sequential" or phase.name in _PROBE_PHASE:
        return {}
    wake = ctx.clock.now_ns() - t0
    go = release_deadline(t0, params.agents_per_rank)
    # Like a think gap, the wait touches only the clock and sleep, so no span holds
    # it.
    if params.agents_per_rank <= cpus:
        miss = wait_due(ctx.clock, ctx.sleep, go)
    else:
        # A spinning agent would hold a CPU that an agent still waking needs, and
        # `ctx.sleep` spins its last 200 us.
        miss = wait_due(ctx.clock, _nap, go)
    return {"wake_ns": wake, "go_miss_ns": miss, "start_lag_ns": go + miss - t0}


def _last_before_cleanup(params: AgentSessionParams) -> str:
    """Return the kind of each episode's last phase before `cleanup`, the last probe
    phase in `OpClass` order when `probes` is set, which needs `episodes` 1, else
    `steady`."""
    probed = [name for name, cls in _PROBE_PHASE.items() if cls in params.probes]
    return probed[-1] if probed else "steady"


def _step_ids(params: AgentSessionParams, counts: Sequence[int]) -> list[int]:
    """Return the steps an agent ran from its steady steps per episode, `counts`,
    since the steps of episode e start at `e * iterations`."""
    return [e * params.iterations + s for e, n in enumerate(counts) for s in range(n)]


def _think_gaps(params: AgentSessionParams, g: int) -> list[int]:
    """Return the seeded think gap in ns before each of agent `g`'s
    `episodes * iterations` steps: a draw of `think_dist` with mean 1, times
    `think_ms`, or a draw of `think_profile`, then times `think_scale`, capped at
    `think_max_ms`. Lognormal and profile draws take one `stratified_uniforms`
    value per step, so an agent's think total varies less than with independent
    draws."""
    n = params.episodes * params.iterations
    ms = params.think_ms
    match params.think_dist:
        case "exponential":
            draws = [
                random.Random(f"{params.seed}:{g}:{s}:think").expovariate(1.0)
                * ms
                * 1_000_000
                for s in range(n)
            ]
        case "lognormal":
            sigma = params.think_sigma
            assert sigma is not None  # a rule of AgentSessionParams
            # A stratum's draw can round to 0.0 or 1.0, where `inv_cdf` has no value.
            inv_cdf = NormalDist().inv_cdf
            draws = [
                math.exp(
                    sigma * inv_cdf(min(max(u, 2.0**-53), 1 - 2.0**-53))
                    - sigma * sigma / 2
                )
                * ms
                * 1_000_000
                for u in stratified_uniforms(f"{params.seed}:{g}:think", n)
            ]
        case "fixed":
            draws = [ms * 1_000_000] * n
        case "profile":
            assert params.think_profile is not None  # a rule of AgentSessionParams
            table = think_profiles()[params.think_profile]
            draws = [
                table.seconds(u) * 1e9
                for u in stratified_uniforms(f"{params.seed}:{g}:think", n)
            ]
        case _:
            assert_never(params.think_dist)
    cap = math.inf if params.think_max_ms is None else params.think_max_ms * 1_000_000
    return [round(min(d * params.think_scale, cap)) for d in draws]


def memory_picks(seed: int, g: int, s: int, agents: int, k: int) -> list[int]:
    """Return the agents whose notes files step s of agent g reads in its memory
    scan of a run of `agents` agents, a sample of `k` of them drawn with
    `random.Random(f"{seed}:{g}:{s}:memory")`."""
    return random.Random(f"{seed}:{g}:{s}:memory").sample(range(agents), k)


def _memory_width(params: AgentSessionParams, agents: int) -> int:
    """Return how many notes files each memory scan of a run of `agents` agents
    reads by plan, `memory_files` or every agent's when fewer, or 0 when the scan
    reads every notes file that its listing returns, or no scan runs."""
    if not params.memory_scan or params.memory_files is None:
        return 0
    return min(params.memory_files, agents)


def probe_picks(
    params: AgentSessionParams, g: int, agents: int, agents_per_node: int
) -> list[tuple[int, int]]:
    """Return `(owner, index)` for each op i of agent g in a probe phase: the agent
    whose view of manifest file `index` the op acts on.

    Under `private` and `dir` with `probe_root=workspace` the owner is the agent
    `agents_per_node` further on, so on 2 or more nodes the file belongs to an agent
    on another node, whose attributes and pages this node never cached, and under
    `private` one agent still acts per directory. The owner runs on the same local
    rank of the next node, so a per-rank `workspace_target` keyed by the local rank
    names one directory for both. Otherwise the owner is g. The index is
    `(g + i) % n`, n the tree's file count, at `zipf_s` 0, one draw per i by the
    weights of `access.zipf_cum` from `random.Random(f"{seed}:{g}:probe")` above 0,
    and 0 under `file`.
    """
    owner = g
    if params.probe_root == "workspace" and params.share in ("private", "dir"):
        owner = (g + agents_per_node) % agents
    ops, files = range(params.probe_ops), range(_tree_files(params))
    if params.share == "file":
        return [(owner, 0) for _ in ops]
    if params.zipf_s == 0:
        return [(owner, (g + i) % len(files)) for i in ops]
    rng = random.Random(f"{params.seed}:{g}:probe")
    cum = zipf_cum(len(files), params.zipf_s)
    return [(owner, rng.choices(files, cum_weights=cum)[0]) for _ in ops]


def _probe_leftovers(params: AgentSessionParams, d: str, g: int, i: int) -> list[str]:
    """Return the files that op i of agent g leaves in `d` once every probe phase
    before `op-grep` has run, with the names `probe_op` gives them: its `create`
    name, renamed when `rename` is probed and gone when `unlink` is, and the append
    and edit files."""
    left = []
    if "create" in params.probes and "unlink" not in params.probes:
        suffix = ".r" if "rename" in params.probes else ""
        left.append(f"{d}/.p-a{g:05d}-{i}{suffix}")
    tag = "" if params.share in ("tree", "file") else f"-a{g:05d}"
    left += [f"{d}/.p-{cls}{tag}" for cls in ("append", "edit") if cls in params.probes]
    return left


def _probe_records(params: AgentSessionParams, g: int) -> list[tuple[bytes, bytes]]:
    """Return, for each op i of agent g, the `note_size`-byte record that an `append`
    or `edit` probe writes, as two buffers: the 16-byte stamp `(g, i)`, and the
    seeded tail that every op of g shares. Without `append` and `edit` in
    `params.probes` return no records. So an agent holds one tail and one stamp per
    op, and no op makes or copies its record."""
    if "append" not in params.probes and "edit" not in params.probes:
        return []
    size = params.note_size - _NOTE_HEAD.size
    tail = seeded_bytes(random.Random(f"{params.seed}:{g}:append"), size)
    return [(_NOTE_HEAD.pack(g, i), tail) for i in range(params.probe_ops)]


def _unjudged_by(
    check: TreeCheck | None, fault: Fault, where: str, shut: Fault | None = None
) -> None:
    """Count `fault`, met by the call that `where` names, which no check judges,
    and then `shut`, the fault of the close after it, when given, by
    `check.count_unjudged`, so the step goes on and the run fails after the
    checks are recorded. Without `check` raise `ScenarioError` (`scenario_error`,
    exit 4) as `<where>: <syscall> raised <errno>`, the witness that
    `count_unjudged` keeps, with `shut` after it by `close_failed`."""
    if check is None:
        witness = f"{where}: {fault.syscall} raised {fault.errno}"
        failed = ScenarioError(ErrorKind.SCENARIO_ERROR, witness)
        raise failed if shut is None else close_failed(failed, shut)
    check.count_unjudged(fault, where)
    if shut is not None:
        check.count_unjudged(shut, where)


def scan_tree(
    root: str, buf: AlignedBuffer, check: TreeCheck | None = None, where: str = ""
) -> tuple[int, int]:
    """Read every regular file under `root` whole, as a recursive grep does, with one
    `os.scandir` per directory, depth first in sorted name order, and return the
    files and the bytes read. A file that is gone by the time it is opened is
    skipped.

    With `check`, as in a shared tree, `check.read` reads each tree file it maps,
    for `check.judge` to judge after the step. Any other file is a peer's temp
    file, which holds no version to compare. Its read counts in
    `check.faults.temp_reads`, an ENOENT of its `open`, as when the peer
    renamed it away, is skipped, and any other storage error is counted by
    `check.count` as `<where> read <path>`, leaving `temp_reads` unless it is
    ESTALE. A close that fails after a whole read counts by `check.count` too. A
    listing of a directory, which no agent removes or replaces, and the `stat` of
    an entry whose type the listing left unknown are judged by no check: a
    storage error of either goes to `_unjudged_by` as `<where> listdir <root>` or
    `<where> stat <path>`, and the scan skips that directory or entry. Without
    `check`, a storage error of a read other than the ENOENT of its `open`, and
    of a close, goes there too, as `<where> read <path>`, which raises."""
    listed = _listing(root)
    if isinstance(listed, Fault):
        _unjudged_by(check, listed, f"{where} listdir {root}")
        return 0, 0
    files = total = 0
    for entry in listed:
        try:
            is_dir = entry.is_dir(follow_symlinks=False)
            is_file = not is_dir and entry.is_file(follow_symlinks=False)
        except OSError as err:
            fault = classify(err, "stat", entry.path)
            _unjudged_by(check, fault, f"{where} stat {entry.path}")
            continue
        if is_dir:
            sub_files, sub_bytes = scan_tree(entry.path, buf, check, where)
            files, total = files + sub_files, total + sub_bytes
            continue
        if not is_file:
            continue
        got = None
        read_at = f"{where} read {entry.path}"
        if check is None:
            read, shut = _read_checked_and_close(entry.path, buf)
            if isinstance(read, Fault) and not missing(read):
                _unjudged_by(None, read, read_at, shut)
            elif shut is not None:
                _unjudged_by(None, shut, read_at)
            got = None if isinstance(read, Fault) else read
        elif entry.path in check.files:
            got = check.read(entry.path, buf, where)
        else:
            read, shut = _read_checked_and_close(entry.path, buf)
            judged = True
            if isinstance(read, Fault):
                if not missing(read):
                    judged = check.count(read, read_at)
            else:
                got = read
            if shut is not None:
                check.count_close(shut, read_at, read, judged)
            check.faults.temp_reads += judged
        if got is not None:
            files, total = files + 1, total + got
    return files, total


def _listing(root: str) -> list[os.DirEntry[str]] | Fault:
    """Return the entries of `root` by one `os.scandir`, in name order, or its
    `Fault`."""
    try:
        with os.scandir(root) as listing:
            return sorted(listing, key=lambda entry: entry.name)
    except OSError as err:
        return classify(err, "listdir", root)


def probe_op(
    cls: OpClass,
    f: str,
    d: str,
    g: int,
    i: int,
    buf: AlignedBuffer,
    record: Sequence[bytes],
    params: AgentSessionParams,
    defer_close: Callable[[int], None],
) -> int:
    """Run op i of agent g of class `cls` on the picked file `f` and its directory
    `d`, and return the bytes it moved, 0 for a metadata class.

    Names the op makes live in `d` and carry g and i, `.p-a<g:05d>-<i>` for
    `create`, `rename` (to `<name>.r`), and `unlink`, which removes `<name>.r` when
    `rename` is among `params.probes`, and `.p-d-a<g:05d>-<i>` for `mkdir` and
    `rmdir`. `setattr` sets both times of `f` to `(i + 1)` seconds. `append` and
    `edit` write the `note_size` bytes of the buffers in `record` with one
    `os.writev` and `params.durability` to the append file
    `d/.p-append-a<g:05d>`, or the edit name `d/.p-edit-a<g:05d>` by a temp file and
    a rename, and under `tree` and `file` to the one `d/.p-append` or `d/.p-edit`
    that the group shares. Durability `none` hands the open fd to `defer_close`.
    A `writev` that fails, or moves another count than `note_size`, raises
    `IoError` (kind `io_error`, exit 4).
    `grep` reads every file under `d`, which for it is the agent's view of the tree,
    and raises `ScenarioError` as `scan_tree` says on a storage error.
    `lookup` raises `ScenarioError` (kind `scenario_error`, exit 4) when the missing
    name it stats exists. An `OSError` propagates.
    """
    match cls:
        case "stat":
            os.stat(f)
        case "lookup":
            _lookup_missing(f"{d}/.p-a{g:05d}-{i}-missing")
        case "readdir":
            with os.scandir(d) as listing:
                for _ in listing:
                    pass
        case "setattr":
            t = 1_000_000_000 * (i + 1)
            os.utime(f, ns=(t, t))
        case "create":
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC
            made = f"{d}/.p-a{g:05d}-{i}"
            close_named(os.open(made, flags, 0o644), made)
        case "rename":
            os.rename(f"{d}/.p-a{g:05d}-{i}", f"{d}/.p-a{g:05d}-{i}.r")
        case "unlink":
            suffix = ".r" if "rename" in params.probes else ""
            os.unlink(f"{d}/.p-a{g:05d}-{i}{suffix}")
        case "mkdir":
            os.mkdir(f"{d}/.p-d-a{g:05d}-{i}")
        case "rmdir":
            os.rmdir(f"{d}/.p-d-a{g:05d}-{i}")
        case "read":
            return _read_whole(f, buf)
        case "grep":
            return scan_tree(d, buf, where=f"agent {g} probe {i} grep")[1]
        case "append" | "edit":
            return _probe_write(cls, d, g, i, record, params, defer_close)
        case _:
            assert_never(cls)
    return 0


def _lookup_missing(missing: str) -> None:
    """Stat `missing` and raise `ScenarioError` when it exists."""
    try:
        os.stat(missing)
    except FileNotFoundError:
        return
    raise ScenarioError(
        ErrorKind.SCENARIO_ERROR, f"lookup found {missing}, which no agent creates"
    )


def _probe_write(
    cls: Literal["append", "edit"],
    d: str,
    g: int,
    i: int,
    record: Sequence[bytes],
    params: AgentSessionParams,
    defer_close: Callable[[int], None],
) -> int:
    """Write `record` as `probe_op` says for `append` and `edit`; return its bytes."""
    tag = "" if params.share in ("tree", "file") else f"-a{g:05d}"
    if cls == "append":
        path = f"{d}/.p-append{tag}"
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC
    else:
        path = f"{d}/.p-edit.tmp.a{g:05d}-{i}"
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC
    fd = os.open(path, flags, 0o644)
    with closing_on_error(fd):
        try:
            moved = os.writev(fd, record)
        except OSError as err:
            name = errno.errorcode.get(err.errno or 0, str(err))
            raise IoError(
                f"writev gave {name} after 0 of {params.note_size} bytes to {path}"
            ) from err
        if moved != params.note_size:
            raise IoError(f"writev moved {moved} of {params.note_size} bytes to {path}")
    apply_durability(fd, params.durability, path)
    if params.durability is Durability.NONE:
        defer_close(fd)
    if cls == "edit":
        os.replace(path, f"{d}/.p-edit{tag}")
    return moved


def _edit_digest(params: AgentSessionParams, j: int, size: int, step: int) -> str:
    """Return the blake2b hex digest of payload j of `size` bytes."""
    return blake2b(_payload(params.seed, j * step, size, params.content)).hexdigest()


def _group_edits(
    params: AgentSessionParams, group: range, steps: Sequence[Sequence[int]]
) -> dict[int, set[int]]:
    """Return, by manifest index, the payload indices that the agents g of `group`
    write to that file in their steady steps, `steps[g]` per episode."""
    edits: dict[int, set[int]] = {}
    for g in group:
        for s in _step_ids(params, steps[g]):
            for k, j in _plan(params, g, s).edits:
                edits.setdefault(k, set()).add(j)
    return edits


def _replayed_digests(
    params: AgentSessionParams,
    files: Sequence[TreeFile],
    steps: Sequence[Sequence[int]],
    size: int,
) -> list[list[set[str]]]:
    """Return the digests each file may hold per share group of `size` agents."""
    step, wants = _payload_step(files), []
    for first in range(0, len(steps), size):
        group = [{f.blake2b} for f in files]
        edits = _group_edits(params, range(first, min(first + size, len(steps))), steps)
        for k, payloads in edits.items():
            group[k] |= {_edit_digest(params, j, files[k].size, step) for j in payloads}
        wants.append(group)
    return wants


def _edit_digests(
    files: Sequence[TreeFile], payloads: memoryview, step: int
) -> dict[int, list[bytes]]:
    """Return, by each size in `files`, the blake2b digest of each of the
    `_PAYLOADS` edit payloads at that size, payload j being
    `payloads[j * step:][:size]`. One pass over each payload hashes it up to every
    size in ascending order."""
    sizes = sorted({f.size for f in files})
    found: dict[int, list[bytes]] = {size: [] for size in sizes}
    for j in range(_PAYLOADS):
        digest, done = blake2b(), 0
        for size in sizes:
            digest.update(payloads[j * step + done : j * step + size])
            done = size
            found[size].append(digest.copy().digest())
    return found


def _read_whole(path: str, buf: AlignedBuffer, keep: memoryview | None = None) -> int:
    """Read `path` to its end in reads of `len(buf.view)` bytes and return the bytes
    read. With `keep`, each read lands in `keep` at its file offset while `keep` has
    room for the whole read, and in `buf` after. A read that fails raises its
    `OSError`, noting a close that failed after it, and a close that fails after a
    whole read raises `IoError` (kind `io_error`) naming it."""
    fd = open_for(path, "r", IoMode.BUFFERED)
    with closing_on_error(fd):
        got = _read_fd(fd, buf, keep)
    close_named(fd, path)
    return got


def _read_checked_and_close(
    path: str, buf: AlignedBuffer, keep: memoryview | None = None
) -> tuple[int | Fault, Fault | None]:
    """Read `path` as `_read_whole` does, by `read_and_close`, and return the bytes
    read or the `Fault` of the `open` or `read` that failed, and the `Fault` of a
    close that failed, or None."""
    flags = os.O_RDONLY | os.O_CLOEXEC
    return read_and_close(path, lambda fd: _read_fd(fd, buf, keep), flags)


def _read_fd(fd: int, buf: AlignedBuffer, keep: memoryview | None) -> int:
    """Read `fd` to its end as `_read_whole` describes."""
    total, chunk = 0, len(buf.view)
    while True:
        view = buf.view
        if keep is not None and total + chunk <= len(keep):
            view = keep[total : total + chunk]
        got = read_full(fd, view)
        total += got
        # A short `read_full` has met end of file, so no third empty read follows.
        if got < chunk:
            return total


def _verify_objects(check: Check, objects: Mapping[str, str], where: str) -> bool:
    """Read each git object file of `objects`, which maps its path to the blake2b
    setup read, judge each with `check`, a check of wrong data whose words name a
    file that is missing or differs, and return whether any file was. `where`
    names the reader in the words of each fault, such as `verify`. Git never
    rewrites a loose object, and `run_git` turns off automatic gc, so each file
    still holds what setup read. A storage error of a read of a file that is
    there leaves that file unjudged, and a close that fails after a read counts
    as a fault beside the file it judged, each by syscall and errno. A read that
    raises counts as skipped with every object read after it (`Check.planned`)."""
    wrong = False

    def judge(path: str, want: str, got: str | None) -> str | None:
        nonlocal wrong
        words = _object_words(path, want, got)
        wrong |= words is not None
        return words

    with check.planned(len(objects)):
        for path, want in objects.items():
            got, shut = _digest(path)
            check.met(shut, where)
            check.read(got, partial(judge, path, want), where)
    return wrong


def _object_fault(err: ChildFailed, objects: Mapping[str, str]) -> BaseException:
    """Return `err`, a git child of an agent that failed, as the storage error of the
    first file of `objects`, the object files git wrote in setup, in path order, whose
    `stat` fails, so the run names that file whatever words git printed, or `err`
    itself when each one is there."""
    for path in sorted(objects):
        if isinstance(fault := stat_size(path), Fault):
            return storage_failed(err, fault.text)
    return err


def _object_words(path: str, want: str, got: str | None) -> str | None:
    """Return what is wrong with the object file `path`, whose blake2b setup read
    as `want`, from `got`, its digest now, None when it is missing."""
    if got is None:
        return f"{path} is missing, git wrote it in setup"
    if got != want:
        return f"{path} differs from the object git wrote in setup (blake2b)"
    return None


def _archive_digest(fd: int) -> tuple[int, str]:
    """Read `fd` to its end and return the byte count and blake2b hex digest."""
    size = 0
    digest = blake2b()
    while chunk := os.read(fd, COPY_CHUNK):
        size += len(chunk)
        digest.update(chunk)
    return size, digest.hexdigest()


def _archive_words(
    path: str, want: tuple[int, str], got: tuple[int, str] | None
) -> str | None:
    """Return what is wrong with the archive `path`, whose length and blake2b setup
    read as `want`, from `got`, its length and digest now, None when it is
    missing."""
    if got is None:
        return f"{path} is missing, setup wrote it"
    size, digest = got
    want_size, want_digest = want
    if size != want_size:
        return f"{path} holds {size} bytes, not the {want_size} that setup wrote"
    if digest != want_digest:
        return f"{path} differs from the archive setup wrote (blake2b)"
    return None


def _start_storage_error(err: Exception) -> bool:
    """Return whether `err`, which ended a start, is a storage error, which shows
    no wrong data, judged by the error at the end of its `__cause__` chain, the
    one the others were raised from, so the `IoError` of a close that failed
    after a `tarfile` error (`faults.close_failed`) counts as that `tarfile`
    error: a `PrismError`, such as the `IoError` of a failed write, or an
    `OSError` other than ENOENT, EMFILE, or ENFILE. An ENOENT shows a name
    missing (`faults.missing`), as when `tarfile` stops at a broken header and the
    start's lookup of a file that the archive lacked fails. An EMFILE or ENFILE is
    a client limit and no storage error (`errors.fd_exhaustion`)."""
    if isinstance(err.__cause__, Exception):
        return _start_storage_error(err.__cause__)
    return isinstance(err, PrismError) or (
        isinstance(err, OSError)
        and err.errno != errno.ENOENT
        and fd_exhaustion(err) is None
    )


def _append_words(
    path: str, ops: Sequence[int], sent: Sequence[bytes], got: bytes | None
) -> str | None:
    """Return what is wrong with the private append file `path` of one agent, to
    which its probe ops `ops` appended the records `sent` in that order, from
    `got`, its bytes, None when it is missing."""
    size, n = len(sent[0]), len(sent)
    if got is None:
        return f"{path} is missing, not {n} records of {size}"
    if len(got) != n * size:
        return f"{path} holds {len(got)} bytes, not {n} records of {size}"
    for j, (i, record) in enumerate(zip(ops, sent, strict=True)):
        if got[j * size : (j + 1) * size] != record:
            return f"{path} has another record than probe op {i} appended"
    return None


def _edit_words(path: str, last: int, record: bytes, got: bytes | None) -> str | None:
    """Return what is wrong with the private edit file `path` of one agent, over
    which its probe op `last` renamed `record` last, from `got`, its bytes, None
    when it is missing."""
    if got is None:
        return f"{path} is missing, probe op {last} renamed its record there"
    if got != record:
        return f"{path} holds another record than probe op {last} renamed there"
    return None


def _shared_edit_words(
    path: str, wrote: Collection[bytes], got: bytes | None
) -> str | None:
    """Return what is wrong with the shared edit file `path`, over which edit
    probes renamed the records `wrote`, from `got`, its bytes, None when it is
    missing."""
    if got is None:
        return f"{path} is missing, edit probes renamed records there"
    if got not in wrote:
        return f"{path} holds no whole record that an edit probe renamed there"
    return None


_FinalRule = Literal["version", "size"]
"""What the state that every deferred close left rules out for a shared file in
verify: under "version" a digest of no version, and under "size" a byte count
other than the manifest size."""


def _final_words(
    path: str,
    want: Collection[str],
    size: int,
    rule: _FinalRule | None,
    got: _SharedFileRead | None,
) -> str | None:
    """Return what is wrong with the shared file `path` that `rule` rules out,
    from `got`, what rank 0's read of it found, None when it is missing: under
    "version" a digest that is none of `want`, the digests of the versions it
    may hold, and under "size" a byte count other than `size`, its manifest
    size. Return None under no rule, for a missing file, and for a file that
    holds."""
    if got is None or rule is None:
        return None
    if rule == "version" and got.digest not in want:
        return (
            f"{path} matches no version of the tree or of its group's "
            "replayed edits (blake2b)"
        )
    if rule == "size" and got.size != size:
        return f"{path} holds {got.size} bytes, not its manifest size of {size}"
    return None


def _version_words(
    path: str,
    want: Collection[str],
    size: int,
    rule: _FinalRule | None,
    got: _SharedFileRead | None,
) -> str | None:
    """Return `path` when its shared file is missing, `got` None, or holds a
    digest that is none of `want` and no wrong data that `_final_words` finds
    under `rule`, or None."""
    if got is None:
        return path
    if got.digest in want or _final_words(path, want, size, rule, got) is not None:
        return None
    return path


def _file_words(path: str, want: str, got: str | None) -> str | None:
    """Return what is wrong with `path`, whose blake2b is `got`, None for a missing
    file, when it should be `want`, or None when it holds."""
    if got is None:
        return f"{path} is missing, the tree manifest lists it"
    if got != want:
        return f"{path} differs from the tree with the replayed edits (blake2b)"
    return None


def _raise_failed(
    died: Sequence[ScenarioError], frames: Sequence[Mapping[str, Any]]
) -> None:
    """Raise one error for the failures of a rank's forked agents in verify, each
    death of `died` and then each error that a frame of `frames` holds, with the
    kind and message its agent gave, as `verdict.outcome` orders and words the
    failures of a rank's workers, which name no rank, the others after the lead
    as `also failed, <kind>: <words>`, or return when there is none."""
    failed = [
        *died,
        *(
            PrismError(ErrorKind(f["error"][0]), f["error"][1])
            for f in frames
            if f["error"]
        ),
    ]
    failures = {
        i: Failure(kind=err.kind, message=err.message, rank=None)
        for i, err in enumerate(failed)
    }
    if (lead := outcome(failures, {}, [], frozenset(), ranked=False)) is not None:
        raise PrismError(lead.kind, lead.message)


def _digest(path: str) -> tuple[str | None | Fault, Fault | None]:
    """Return the blake2b hex digest of `path`, read by `read_digest_and_close`,
    None when its `open` finds it missing, or the `Fault` of any other storage
    error of its `open` or read, and the `Fault` of a close that failed, or
    None."""
    got, shut = read_digest_and_close(path)
    if isinstance(got, bytes):
        return got.hex(), shut
    return (None if got.key == "open ENOENT" else got), shut


class _SharedFileRead(NamedTuple):
    """What one whole read of a shared file found: its byte count and its
    blake2b hex digest."""

    size: int
    digest: str


def _read_shared_file(path: str) -> tuple[_SharedFileRead | None | Fault, Fault | None]:
    """Return what one whole read of `path` by `read_and_close` found, None when
    its `open` finds the file missing, or the `Fault` of any other storage error
    of its `open` or read, and the `Fault` of a close that failed, or None."""

    def read(fd: int) -> _SharedFileRead:
        digest = blake2b()
        size = 0
        while chunk := os.read(fd, 1 << 20):
            size += len(chunk)
            digest.update(chunk)
        return _SharedFileRead(size, digest.hexdigest())

    got, shut = read_and_close(path, read)
    if isinstance(got, Fault) and got.key == "open ENOENT":
        return None, shut
    return got, shut


def _run_dir(ctx: VerifyContext) -> str:
    return f"{ctx.target}/prism-agent/{ctx.run_id}"


def _agent_ids(ctx: VerifyContext, params: AgentSessionParams) -> range:
    """The agent indices g of this rank's agents, in k order."""
    first = ctx.rank.rank * params.agents_per_rank
    return range(first, first + params.agents_per_rank)


def _source_shape(params: AgentSessionParams) -> RepoShape | None:
    """Return the tree of `tree_profile` with `content`, None for the flat tree."""
    if params.tree_profile == "flat":
        return None
    return repo_shape(params.tree_profile, params.seed, params.content)


def _load_source(
    root: str, params: AgentSessionParams, shape: RepoShape | None
) -> TreeManifest:
    """Return the manifest of the source tree at `root`, checked against `shape`, or
    against `params` for the flat tree."""
    if shape is None:
        return load_manifest(root, params)
    return load_repo_manifest(root, shape)


def _tree_dirs(manifest: TreeManifest) -> set[str]:
    """The directory of each file of `manifest`, relative to the tree."""
    return {f.path.rpartition("/")[0] for f in manifest.files}


def _role_roots(ctx: RunContext, params: AgentSessionParams) -> _Roots:
    """Return this rank's role roots, each set role template expanded from
    `os.environ` by `runner.expand_target`, as the runner expands `--target`, and a
    null workspace or memory template giving the run directory. Raises `UsageError`
    with kind `validation` (exit 2) for a `${VAR}` the environment lacks and kind
    `usage` (exit 2) when a template names no directory."""

    def root(template: str | None) -> str:
        if template is None:
            return _run_dir(ctx)
        return f"{expand_target(template, os.environ)}/prism-agent/{ctx.run_id}"

    scratch = None if params.scratch_target is None else root(params.scratch_target)
    return _Roots(root(params.workspace_target), root(params.memory_target), scratch)


def _shared_roles(
    params: AgentSessionParams, roots: _Roots
) -> list[tuple[str, str, str]]:
    """Return `(cond, role, marker)` for each role whose root every rank must see as
    one directory, `marker` being `<role root>/.shared`: the workspace under a shared
    level or `git_worktree`, whose worktrees the setup rank adds under its own root,
    and the memory when agents read peers' notes, scan them, or probe it under `tree`
    or `file`, which share one append file and one edit name in `notes`."""
    roles, shared = [], ("tree", "file")
    if params.share != "private":
        roles.append((f"share={params.share}", "workspace", roots.workspace))
    elif params.start_method == "git_worktree":
        roles.append(("start_method=git_worktree", "workspace", roots.workspace))
    if params.peer_reads > 0:
        roles.append(("peer_reads > 0", "memory", roots.memory))
    elif params.memory_scan:
        roles.append(("memory_scan=true", "memory", roots.memory))
    elif params.probes and params.probe_root == "memory" and params.share in shared:
        cond = f"probe_root=memory with share={params.share}"
        roles.append((cond, "memory", roots.memory))
    return [(cond, role, f"{root}/.shared") for cond, role, root in roles]


def _judged_targets(params: AgentSessionParams) -> list[tuple[str, str]]:
    """Return `(param, template)` for each role target param that is set and moves
    files that the run's property checks read: `workspace_target` under `tree`
    and `file`, and `memory_target` there when `append` probes the memory. The
    runner gives those checks the promises of every rank's `--target` mount."""
    judged = []
    if params.share in ("tree", "file"):
        if params.workspace_target is not None:
            judged.append(("workspace_target", params.workspace_target))
        if (
            "append" in params.probes
            and params.probe_root == "memory"
            and params.memory_target is not None
        ):
            judged.append(("memory_target", params.memory_target))
    return judged


def _probe_peer(ctx: RunContext, params: AgentSessionParams) -> int | None:
    """Return the rank whose agents' workspaces this rank's agents probe under
    `private` with `probe_root=workspace`, the same local rank of the next node as
    `probe_picks` says, or None without such probes or when that is this rank."""
    if not params.probes or (params.probe_root, params.share) != (
        "workspace",
        "private",
    ):
        return None
    rank = ctx.rank
    peer = (rank.rank + rank.local_world_size) % rank.world_size
    return None if peer == rank.rank else peer


def _rank_marker(workspace: str, run_id: str, rank: int) -> str:
    """Return the marker that `rank` writes beside its workspace root `workspace`,
    in the role's `prism-agent` directory, which any rank may create before the
    setup rank makes the run directory."""
    return f"{os.path.dirname(workspace)}/.{run_id}.rank{rank}"


def _empty(root: str) -> bool:
    """Return whether a listing of the directory `root` gives no entry. Raises the
    listing's `OSError`."""
    with os.scandir(root) as entries:
        return next(entries, None) is None


def _occupied_root(root: str) -> ContextConflict:
    """Return the conflict for a root that already holds files."""
    return ContextConflict(
        f"agent.session will not use {root}, which already holds files that "
        "this run did not write"
    )


def _mounts(roots: _Roots) -> dict[str, dict[str, Any] | None]:
    """Return each role root's `target_info` fields by role, None without a root."""
    # Not `target_info` itself: its direct IO probe names a file by pid, which two
    # ranks on one root can share, as thread ranks in tests do.
    mountinfo = host_listing(MOUNTINFO)

    def mount(root: str) -> dict[str, Any]:
        entry = mount_entry(mountinfo, os.path.realpath(root))
        return {"path": root, "fs_type": entry.fs_type, "mount_options": entry.options}

    return {
        role: None if root is None else mount(root)
        for role, root in roots._asdict().items()
    }


def _deferred_fds(params: AgentSessionParams) -> tuple[int, str]:
    """Return the most fds one agent leaves open until a phase ends under durability
    `none`, with the params that set it: in `steady` each step's edits and note,
    in `startup` each file of the source tree that a copy or an extraction
    writes, `num_files` or the files of the `tree_profile`, and in an `append` or
    `edit` probe phase each op's file."""
    copies = params.share in ("private", "dir") and params.start_method not in (
        "hardlink",
        "git_worktree",
    )
    writes = bool({"append", "edit"} & set(params.probes))
    tree = "num_files" if params.tree_profile == "flat" else "tree_profile"
    return max(
        (params.iterations * (params.edit_files + 1), "iterations or edit_files"),
        (_tree_files(params) if copies else 0, tree),
        (params.probe_ops if writes else 0, "probe_ops"),
        key=lambda count: count[0],
    )


def _lap(env: _StepEnv, part: str, ops: int, t: int) -> int:
    """Add a part that started at `t` to `env.parts`, and return its end, the next
    part's start."""
    now = env.clock()
    _add_part(env.parts, part, 1, ops, now - t)
    return now


def _walker(
    params: AgentSessionParams, view: list[str], g: int
) -> Callable[[_StepEnv, int, int], int]:
    """Return the part of a step that looks up `view`, agent g's files:
    `_lstat_pass` under `walk=paths`, else `_walk` over their directories in
    sorted order, each with its files by name, under `readdir_shuffled` in an
    order seeded by `"<seed>:<g>:walk"`. Setup builds the directories, so no step
    does."""
    if params.walk == "paths":
        return partial(_lstat_pass, view)
    rng = random.Random(f"{params.seed}:{g}:walk")
    dirs: dict[str, list[tuple[str, str]]] = {}
    for path in view:
        d, _, name = path.rpartition("/")
        dirs.setdefault(d, []).append((name, path))
    if params.walk == "readdir_shuffled":
        for d in sorted(dirs):
            rng.shuffle(dirs[d])
    listed = [(d, dict(dirs[d])) for d in sorted(dirs)]
    return partial(_walk, listed, params.walk == "readdir")


def _lstat_pass(paths: list[str], env: _StepEnv, s: int, t: int) -> int:
    """Lstat each of `paths` in step s as the part `lstat_pass` that starts at
    `t`, and return its end."""
    _lstat_all(env, s, paths)
    return _lap(env, "lstat_pass", len(paths), t)


def _walk(
    dirs: list[tuple[str, dict[str, str]]],
    follow: bool,
    env: _StepEnv,
    s: int,
    t: int,
) -> int:
    """List each of `dirs` in step s, each with its files by name, and lstat
    those files, as the part `walk` that starts at `t`, whose ops are the
    listings and the lstats, and return its end.

    When `follow`, the lstats follow the listing, one per name however often the
    listing repeats it, and each file the listing did not return counts in
    `env.faults.unlisted`; otherwise they follow the order of the names. A storage error of a listing goes to `_unjudged`, and the walk skips
    that directory, after it counts a name that the listing repeated before the
    error, which a listing never does, in `env.faults.repeated`."""
    ops = 0
    for d, own in dirs:
        ops += 1
        names, failed = listed_names(d)
        paths: Collection[str] = own.values()
        if follow:
            listed = dict.fromkeys(names)
            paths = [own[name] for name in listed if name in own]
            if failed is None and len(paths) < len(own):
                env.faults.unlisted += len(own) - len(paths)
                if env.faults.first_unlisted is None:
                    left = next(name for name in own if name not in listed)
                    env.faults.first_unlisted = (
                        f"agent {env.g} step {s} listdir {d} left out {left}"
                    )
            if len(listed) < len(names):
                again = [name for name in names if name in own]
                env.faults.repeated += len(again) - len(paths)
                if env.faults.first_repeated is None and len(again) > len(paths):
                    twice = next(n for i, n in enumerate(again) if n in again[:i])
                    env.faults.first_repeated = (
                        f"agent {env.g} step {s} listdir {d} repeated {twice}"
                    )
        if failed is not None:
            _unjudged(env, failed, f"agent {env.g} step {s} listdir {d}")
            continue
        _lstat_all(env, s, paths)
        ops += len(paths)
    return _lap(env, "walk", ops, t)


def _lstat_all(env: _StepEnv, s: int, paths: Collection[str]) -> None:
    """Lstat each of `paths` in step s, counting faults in `env.check.faults`
    when `env.check` is set and otherwise passing them to `_unjudged_by`, which
    raises. Each lstat counts in `faults.checked` unless an errno other than
    ESTALE or ENOENT ended it."""
    judged = 0
    for path in paths:
        try:
            os.lstat(path)
        except OSError as err:
            fault = classify(err, "lstat", path)
            where = f"agent {env.g} step {s} lstat {path}"
            if env.check is None:
                _unjudged_by(None, fault, where)
            else:
                judged += env.check.count_try(fault, where)
            continue
        judged += 1
    if env.check is not None:
        env.check.faults.checked += judged


def _read_picks(env: _StepEnv, s: int, picks: Sequence[int]) -> int:
    """Read whole the files of `env.view` that step s picks, each through
    `env.check.read` when `env.check` is set, and return the bytes read. Without
    `env.check` a storage error goes to `_unjudged`, which raises."""
    moved = 0
    for i in picks:
        path = env.view[i]
        if env.check is None:
            read = _read_checked_and_close(path, env.buf)
            moved += _read_unjudged(env, read, f"agent {env.g} step {s} read {path}")
        else:
            moved += env.check.read(path, env.buf, f"agent {env.g} step {s}") or 0
    return moved


def _unjudged(
    env: _StepEnv, fault: Fault, where: str, shut: Fault | None = None
) -> None:
    """Pass `fault`, met by the call that `where` names, and `shut`, the fault of
    the close after it, to `_unjudged_by` with the agent's `check`."""
    _unjudged_by(env.check, fault, where, shut)


def _read_unjudged(
    env: _StepEnv, read: tuple[int | Fault, Fault | None], where: str
) -> int:
    """Pass the `Fault` of the read that `where` names and of its close, as `read`
    holds them, to `_unjudged`, and return the bytes read, 0 after a failed
    read."""
    got, shut = read
    if isinstance(got, Fault):
        _unjudged(env, got, where, shut)
    elif shut is not None:
        _unjudged(env, shut, where)
    return 0 if isinstance(got, Fault) else got


def _memory_scan(
    env: _StepEnv, s: int, params: AgentSessionParams, planned: Sequence[int]
) -> tuple[int, int]:
    """List the `r*.log` notes files of `env.notes_dir` and read whole for step s
    each of them, or with `memory_files` the notes files of the agents that
    `planned` names, which setup drew, and return the files and the bytes read. A
    storage error of the listing or of a read goes to `_unjudged`, and the scan
    goes on without that listing or file."""
    where = f"agent {env.g} step {s}"
    # A scan reads a whole listing, so a partial one reads nothing.
    listed, fault = listed_names(env.notes_dir)
    if fault is not None:
        _unjudged(env, fault, f"{where} listdir {env.notes_dir}")
        return 0, 0
    if params.memory_files is None:
        picked = sorted(n for n in listed if n.startswith("r") and n.endswith(".log"))
    else:
        picked = [env.memory_names[j] for j in planned]
    moved = 0
    for name in picked:
        path = f"{env.notes_dir}/{name}"
        read = _read_checked_and_close(path, env.buf)
        moved += _read_unjudged(env, read, f"{where} read {path}")
    return len(picked), moved


def _step(
    params: AgentSessionParams,
    env: _StepEnv,
    s: int,
    search: Sequence[int],
    edits: Sequence[int],
    payloads: Sequence[memoryview],
    note: memoryview,
    memory: Sequence[int] = (),
) -> int:
    """Run step s of `env`'s agent, which reads the files `search`, rewrites the
    files `edits` with `payloads`, appends `note`, and with `memory_files` reads
    the notes of the agents `memory` in its memory scan, part by part in
    `PART_CLASS` order, add each part that ran to `env.parts`, and return the
    bytes the step moved."""
    t = env.clock()
    if params.git_status:
        # git's IO is not the agent's own reads, so it adds no bytes.
        status = ("status", "--porcelain", "--untracked-files=normal")
        run_git("-C", env.ws, *status, tally=env.children)
        t = _lap(env, "git_status", 1, t)
    else:
        t = env.walk(env, s, t)
    moved = 0
    if params.search == "scan":
        where = f"agent {env.g} step {s}"
        scanned, moved = scan_tree(env.scan_root, env.buf, env.check, where)
        t = _lap(env, "scan", scanned, t)
    elif search:
        moved = _read_picks(env, s, search)
        t = _lap(env, "search", len(search), t)
    if edits:
        moved += env.edit(params, env, edits, payloads)
        t = _lap(env, "edit", len(edits), t)
    fd = os.open(env.notes, os.O_WRONLY | os.O_APPEND | os.O_CLOEXEC)
    moved += _write_out(fd, env.notes, note, params.durability, env.defer_close)
    t = _lap(env, "note", 1, t)
    if params.memory_scan:
        read, got = _memory_scan(env, s, params, memory)
        moved += got
        t = _lap(env, "memory_scan", read, t)
    for peer in env.peers:
        last = _read_last_note(peer, params.note_size)
        moved += _read_unjudged(env, last, f"agent {env.g} step {s} read {peer}")
    if env.peers:
        t = _lap(env, "peer", len(env.peers), t)
    if params.commit:
        git = ("-C", env.ws, "-c", "gc.auto=0")
        run_git(*git, "add", "-A", tally=env.children)
        commit = ("commit", "-q", "--allow-empty", "-m", f"s{s}")
        run_git(*git, *GIT_AUTHOR, *commit, tally=env.children)
        _lap(env, "commit", 2, t)
    return moved


def _renames_whole_files(params: AgentSessionParams) -> bool:
    """Whether each edit closes, so flushes, its temp file before the rename that
    puts it in place, as `edit_mode=rename` does under `durability` `close` or
    `fsync`, so a reader that finds the name finds a whole version."""
    return params.edit_mode == "rename" and params.durability is not Durability.NONE


def _edit(
    params: AgentSessionParams,
    env: _StepEnv,
    edits: Sequence[int],
    payloads: Sequence[memoryview],
) -> int:
    """Rewrite each edited file by temp file and replace; ETXTBSY counts as lost."""
    moved = 0
    for i, data in zip(edits, payloads, strict=True):
        # A temp name per agent, so agents that edit one shared file never write
        # each other's temp file.
        tmp = f"{env.edit_view[i]}.tmp.{env.g}"
        fd = open_for(tmp, "w", IoMode.BUFFERED)
        moved += _write_out(fd, tmp, data, params.durability, env.defer_close)
        try:
            os.replace(tmp, env.edit_view[i])
        except OSError as err:
            if env.check is None or err.errno != errno.ETXTBSY:
                raise
            env.check.faults.lost_edits += 1
            env.check.met = env.check.met or "ETXTBSY"
    return moved


def _edit_inplace(
    params: AgentSessionParams,
    env: _StepEnv,
    edits: Sequence[int],
    payloads: Sequence[memoryview],
) -> int:
    """Rewrite each edited file in place: open it with `O_TRUNC`, or create it, as
    the first edit of a file under `scratch_target` does, and write it again."""
    moved = 0
    for i, data in zip(edits, payloads, strict=True):
        path = env.edit_view[i]
        fd = open_for(path, "w", IoMode.BUFFERED)
        moved += _write_out(fd, path, data, params.durability, env.defer_close)
    return moved


def _write_out(
    fd: int,
    path: str,
    data: memoryview,
    durability: Durability,
    defer: Callable[[int], None],
) -> int:
    """Write `data` to `fd` of `path`, apply `durability`, hand `fd` to `defer` to
    close later under `none`, and return the bytes written. A failed write closes
    `fd` and raises `write_full`'s `IoError` (kind `io_error`, exit 4)."""
    with closing_on_error(fd):
        moved = write_full(fd, data)
    apply_durability(fd, durability, path)
    if durability is Durability.NONE:
        defer(fd)
    return moved


class _Seen(NamedTuple):
    """The counts of an agent's `SharedFaults` whose rise over one phase
    `_record_steps` records."""

    checked: int
    temp_reads: int
    torn: int
    missing: int
    estale: int
    unlisted: int
    repeated: int
    faults: dict[str, int]
    unread: dict[str, int]


def _seen(faults: SharedFaults) -> _Seen:
    """Return the counts of `faults` that `_record_steps` reads."""
    return _Seen(
        faults.checked,
        faults.temp_reads,
        faults.torn,
        faults.missing,
        faults.estale,
        faults.unlisted,
        faults.repeated,
        dict(faults.faults),
        dict(faults.unread),
    )


def _holds(_: object) -> None:
    """Judge a read that held."""


def _says(words: str | None) -> str | None:
    """Judge a read wrong in `words`, what the step that met it said of it, or as
    held when they are None."""
    return words


def _count_reads(
    check: Check, held: int, broke: Sequence[tuple[int, str | None]]
) -> None:
    """Record in `check` `held` reads that held and, for each `(n, first)` of
    `broke`, `n` reads that broke it, the first in words `first`."""
    check.read(None, _holds, reads=held)
    for n, first in broke:
        if first is not None:
            for _ in range(n):
                check.read(first, _says)


def _count_tree_reads(
    atomic: Check,
    fresh: Check,
    wrong: Check | None,
    checked: int,
    broke: Sequence[tuple[str | None, str | None]],
    stale: int,
    first_stale: str | None,
) -> None:
    """Record in `atomic` `checked` lstats and reads of tree files, each one read
    that `fresh`, and `wrong` when it is a check, judge with it (`Check.read` with
    `also`). `broke` holds a pair for each read that broke a check, the words of
    its violation of the property of `atomic` and of its wrong data in `wrong`,
    one of them None, and `stale` of the reads broke `no_estale`, the first in
    words `first_stale`. The counts do not say which reads met ESTALE, so those
    go first to reads that held for every check, which changes no count."""
    held = checked - len(broke)
    calm = held - min(stale, held)
    also: list[Judgment] = [(fresh, None, _holds)]
    if wrong is not None:
        also.append((wrong, None, _holds))
    atomic.read(None, _holds, reads=calm, also=also)
    verdicts: list[tuple[str | None, str | None]] = [(None, None)] * (held - calm)
    verdicts += broke
    for i, (words, damage) in enumerate(verdicts):
        said = first_stale if i < stale else None
        also = [(fresh, said, _says)]
        if wrong is not None:
            also.append((wrong, damage, _says))
        atomic.read(words, _says, also=also)


def _record_steps(
    ctx: RunContext,
    params: AgentSessionParams,
    stage: str,
    faults: SharedFaults,
    before: _Seen,
) -> None:
    """Record with checks of `stage` what an agent's steady steps of the phase
    judged, the rise of `faults` over `before`, after its last op span. Under
    `tree` and `file` each lstat and read of a tree file is an event of
    `atomic_replace`, or `inplace_atomic` under `edit_mode=inplace`, whose check
    is made with `held_open`, since agents read the files that others replace,
    with each torn read and each path lookup's ENOENT a violation, and each such
    event and each read of a peer's temp file is an event of `no_estale`, with
    each ESTALE a violation. Where the first check's `held_open` mark takes its
    property from the run (`held_open_unpromised`) and each edit closes its temp
    file before its rename (`_renames_whole_files`), the held-open race leaves at
    most a missing name. There a torn read is wrong data of a check of no property
    in `stage` instead, which judges each read with the first check. Each lstat
    and read of a tree file is one read of the first check, which the check of
    `no_estale` judges with it (`_count_tree_reads`), and each read of a peer's
    temp file, which only `search=scan` makes, is one read of a check of
    `no_estale` whose unit is temp file reads, made when the phase read one, so
    the words of the stage's storage error count each read once.
    An lstat or read of a tree file that a fault no check judges ended counts as
    a read of the first check that the fault left unread, and any other such
    fault, of a temp file's or a note's read, a close, a listing, or a stat, as a
    fault of that check. Under `share=private` with `walk=readdir` it judges the
    phase's listings with one check of wrong data in `stage`: no other process
    changes an agent's directory there, so a listing must return each of its
    files once (readdir(3)), and `_listing_words` names a file that one left out
    or repeated. Under `dir`, `tree`, and `file` peers change the listed
    directory meanwhile, and whether a listing stays whole then is a concurrency
    property that not every mount keeps, so there the counts are only reported."""
    now = _seen(faults)
    if params.share in ("tree", "file"):
        prop: Property = (
            "inplace_atomic" if params.edit_mode == "inplace" else "atomic_replace"
        )
        unit = "lstats and reads"
        atomic = ctx.check(stage, prop, held_open=True, unit=unit)
        # It counts no read of its own, and judges each of `atomic`'s with it.
        fresh = ctx.check(stage, "no_estale", unit=unit)
        checked = now.checked - before.checked
        torn, missing = now.torn - before.torn, now.missing - before.missing
        estale, temps = now.estale - before.estale, now.temp_reads - before.temp_reads
        stale = min(estale, checked)
        wrong = None
        torn_words: tuple[str | None, str | None] = (faults.first_torn, None)
        if _renames_whole_files(params) and held_open_unpromised(ctx, prop):
            wrong = ctx.check(stage, unit=unit)
            torn_words = (None, faults.first_torn)
        broke = [torn_words] * torn + [(faults.first_missing, None)] * missing
        _count_tree_reads(
            atomic, fresh, wrong, checked, broke, stale, faults.first_estale
        )
        if temps:
            _count_reads(
                ctx.check(stage, "no_estale", unit="temp file reads"),
                temps - (estale - stale),
                [(estale - stale, faults.first_estale)],
            )
        for key, n in now.faults.items():
            reader, path = faults.fault_at[key]
            syscall, errno_name = key.split(" ", 1)
            fault = Fault(cast(Syscall, syscall), errno_name, path)
            unread = now.unread.get(key, 0) - before.unread.get(key, 0)
            for _ in range(unread):
                atomic.read(fault, _holds, reader)
            for _ in range(n - before.faults.get(key, 0) - unread):
                atomic.met(fault, reader)
    if params.share == "private" and params.walk == "readdir":
        unlisted = now.unlisted - before.unlisted
        repeated = now.repeated - before.repeated
        listings = ctx.check(stage, unit="agent phases")
        listings.read((unlisted, repeated), partial(_listing_words, faults))


def _listing_words(faults: SharedFaults, counts: tuple[int, int]) -> str | None:
    """Return what is wrong with the listings of one phase of an agent's private
    workspace, which left out `counts[0]` of its files and repeated `counts[1]`
    entries, naming the first of each that `faults` holds, or None for none."""
    unlisted, repeated = counts
    lists = "walk=readdir listings of private workspaces"
    if unlisted and faults.first_unlisted is not None:
        return f"{lists} left out files, first {faults.first_unlisted}"
    if repeated and faults.first_repeated is not None:
        return f"{lists} repeated files, first {faults.first_repeated}"
    return None


def _read_last_note(path: str, size: int) -> tuple[int | Fault, Fault | None]:
    """Read the last whole `size`-byte note of `path` by `read_and_close`, and
    return the bytes read, or the `Fault` of the `open`, `fstat`, or `pread` that
    failed, and the `Fault` of a close that failed, or None."""

    def last(fd: int) -> int | Fault:
        end = os.fstat(fd).st_size // size * size
        got = pread_at(fd, size, end - size, path) if end else b""
        return got if isinstance(got, Fault) else len(got)

    return read_and_close(path, last, os.O_RDONLY | os.O_CLOEXEC, "fstat")


AGENT_STEP_MODEL = "closed-loop synthetic step"
"""The name of `agent.session`'s steady step on every page that shows it: each agent
starts its next step when the last ends, and the calls are a seeded mix, not a replay
of a real agent."""


class _AgentRun(NamedTuple):
    """What one agent returned of a phase it ran to its end.

    `ops` counts its steps in steady, a step that failed its op included, and its
    ops in other phases. `lags` holds steady step lags or due probe ops' go misses,
    and `ends` holds due probe ops' ends minus their due times, all in ns. `parts`
    holds the steady step part sums. `cpu` is the process's rusage delta over its
    steady steps, None in other phases. `think` is its pause time in ns, 0 outside
    steady. `child` holds the phase's git children, or None when it ran none.
    `start` holds startup bytes moved, including the tree read-back, and
    offloaded, or None under `git_worktree` or outside startup. `wake` is a forked
    agent's wakeup lag in ns, None for the agent in the rank's process. `miss` is
    its go miss in ns when `_await_release` waited for the phase's shared start,
    else None.
    """

    ops: int
    lags: list[int]
    ends: list[int]
    parts: PartSums
    cpu: AgentCpu | None
    think: int
    child: ChildRecord | None
    start: list[int] | None
    wake: int | None = None
    miss: int | None = None


class _Done(NamedTuple):
    """What the agents of a rank returned of a phase that each of them ran to its
    end, built by `_done` from their `_AgentRun`s in agent order. `coordinator`
    holds the rank's costs of gathering forked agents, None for an agent in the
    rank's process."""

    wakes: list[int]
    ops: list[int]
    lags: list[int]
    ends: list[list[int]]
    parts: PartSums
    cpus: list[AgentCpu | None]
    thinks: list[int]
    children: list[ChildRecord]
    starts: list[list[int] | None]
    misses: list[int]
    coordinator: dict[str, int] | None


def _agent_run(frame: dict[str, Any], steady: bool) -> _AgentRun:
    """Return the `_AgentRun` of one forked agent from the phase `frame` that its
    `_agent_phase` sent."""
    doc, report = frame["phase"], frame["extra"]
    child = report["child"]
    return _AgentRun(
        # A steady step that failed its op still ran, so it counts as one of
        # the agent's steps, as `_run_agent` returns them for one agent.
        ops=report["steps"][-1] if steady else doc["ops"],
        lags=report["lags_ns"],
        ends=report["ends_ns"],
        parts=report["parts"],
        cpu=report["cpu"],
        think=report["think_ns"],
        child=None if child is None else ChildRecord.model_validate(child),
        start=report["startup"],
        wake=report.get("wake_ns", doc["start_lag_ns"]),
        miss=report.get("go_miss_ns"),
    )


def _done(runs: list[_AgentRun], coordinator: dict[str, int] | None) -> _Done:
    lags: list[int] = []
    parts: PartSums = {}
    for run in runs:
        lags.extend(run.lags)
        for part, sums in run.parts.items():
            _add_part(parts, part, sums["n"], sums["ops"], sums["ns"])
    return _Done(
        wakes=[run.wake for run in runs if run.wake is not None],
        ops=[run.ops for run in runs],
        lags=lags,
        ends=[run.ends for run in runs],
        parts=parts,
        cpus=[run.cpu for run in runs],
        thinks=[run.think for run in runs],
        children=[run.child for run in runs if run.child is not None],
        starts=[run.start for run in runs],
        misses=[run.miss for run in runs if run.miss is not None],
        coordinator=coordinator,
    )


class AgentSession:
    """Start a workspace per agent, then run closed-loop synthetic steps in each.

    Phases `startup`, one workspace per agent, `steady`, seeded search, edit, and note
    steps, the `op-<class>` probes, and `cleanup` run in order, as `<phase>-<e>` per
    episode when `episodes` is above 1. The startup and probe phases, the herds, set
    `aligned_start`, so every rank starts them at one instant. Verify replays every step
    against each agent's own files and records each one that differs as wrong data with
    `ctx.check`, which fails the run as `verify_mismatch` (exit 4). Under `share=tree`
    and `file` rank 0 records `atomic_replace`, `no_estale`, and `append_atomic` when
    `append` is probed. Params, roles, or a node that cannot hold the agents exit 2
    (`validation`, `usage`, or `context_conflict`), a start method the host lacks exits
    3 (`missing_dependency`), and a failed agent, cleanup, or verify read exits 4
    (`io_error` or `scenario_error`, and `rank_lost` for an agent that died).

    See the benchmark page.
    """

    name: ClassVar[str] = "agent.session"
    version: ClassVar[int] = 15
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit=(
            "one agent's workspace start, steady step that met no storage error, "
            "probe op, or workspace removal"
        ),
        phase_op_unit={
            "startup": "one agent's workspace start",
            "cleanup": "one agent's workspace removal",
        },
        synchronized=False,
        param_scale={
            "agents_per_rank": "per_rank",
            "iterations": "per_rank",
            "num_files": "per_rank",
            "total_bytes": "per_rank",
            "search_files": "per_rank",
            "edit_files": "per_rank",
            "peer_reads": "per_rank",
            "note_size": "per_rank",
            "probe_ops": "per_rank",
            "episodes": "per_rank",
            "memory_files": "per_rank",
        },
    )
    Params = AgentSessionParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    _manifest: TreeManifest
    _root: str
    _roots: _Roots
    _mounts: dict[str, dict[str, Any] | None]
    """The `mounts` of the startup raw doc, by role."""
    _steps: list[list[int]]
    """The steady steps each agent of this rank ran per episode, by k."""
    _faults: list[SharedFaults]
    """The shared-tree faults of each agent of this rank's steady steps, by k,
    which the steps of the agent this process runs count in place."""
    _workers: Workers
    """This rank's agent processes, none when its one agent runs in the rank's
    process."""
    _k: int
    """The index k of the agent that a forked agent process runs."""
    _objects: dict[str, str]
    """The blake2b of each file under the repo's `objects` by path, read by the
    setup rank once git wrote them, under `git_worktree`, and empty on the other
    ranks."""
    _archive: tuple[int, str] | None
    """The length and blake2b hex digest of `source.tar`, read by the setup rank
    once it wrote the archive under `untar`, and None otherwise."""
    _gitfiles: dict[str, str]
    """The `.git` file of each worktree of this rank by path, which a later
    episode's startup restores, under `git_worktree` with `episodes` above 1."""
    _cpu: CpuReads
    """The rank's CPUs and limits, read before the fork, and its reads around
    each phase."""
    _watch: LimitWatch = LimitWatch(None)
    """The watch of the limit files of the rank's cgroup and the levels above it
    that this rank sees, armed in setup before it reads the limits and closed in
    release, which also runs after a setup that failed before it, so it
    starts unarmed."""
    _probe_plans: list[_ProbePlan]
    """Where each agent of this rank probes, by k."""
    _envs: list[_StepEnv]
    """What each agent of this rank works with in its phases, by k."""
    _steady_plan: _CompactPlan
    """The steady steps of the agent that this process runs: the rank's one agent,
    or a forked agent's own, which it plans after the fork, so the rank of many
    agents holds none."""
    _ran: tuple[int, int] | None
    """The first step and the number of steps that a forked agent ran in its last
    phase, None outside steady, whose `_ran_gaps` its report after `t1` carries
    to the rank, so the gaps are copied outside the window."""
    _count_phase: str | None
    """The kind of phase whose counts still need to go in the END report, None
    once the phase frame has them."""
    _upto: tuple[int, int]
    """The `lost_edits` and `unlisted` of the `_faults` of the agent this process
    runs when `_take_counts` last ran, from which `_counts` gives their rise."""
    _swept: FaultTally
    """The storage errors that the cleanup of the agent this process runs counted
    under `cleanup_errors=count` since `_take_counts` last ran, kept outside the
    op, so a raise in the cleanup leaves each error it counted before the
    raise."""
    _preflight_doc: dict[str, Any]
    """The facts and needs of `_preflight`, which the first startup raw doc keeps."""
    _harness: dict[str, Any]
    """The `harness` of the first startup raw doc: what planning and starting the
    agents cost."""
    _payloads: memoryview
    """`_payload(seed, 0, n, content)`, with n the largest file's size plus
    `(_PAYLOADS - 1) * _step`, so payload j of a file is the slice at
    `j * _step`."""
    _step: int
    """`_payload_step` of the tree."""

    def phases(self, params: AgentSessionParams) -> list[PhaseSpec]:
        stonewall_ns = None
        if params.duration_s is not None:
            stonewall_ns = round(params.duration_s * 10**9)
        agents, as_is = params.agents_per_rank, CachePolicy.AS_IS
        # Every agent of every rank starts a herd phase together, so its ranks
        # start it at one instant, not as the agreement broadcast reaches them.
        startup = PhaseSpec(
            "startup", SpanKind.MEASURED, params.cache, agents, aligned_start=True
        )
        steady = PhaseSpec(
            "steady", SpanKind.MEASURED, as_is, params.iterations * agents, stonewall_ns
        )
        cleanup = PhaseSpec("cleanup", SpanKind.MEASURED, as_is, agents)
        if params.episodes > 1:
            return [
                replace(spec, name=f"{spec.name}-{e}")
                for e in range(params.episodes)
                for spec in (startup, steady, cleanup)
            ]
        probes = [
            PhaseSpec(
                name,
                SpanKind.MEASURED,
                params.cache,
                params.probe_ops * agents,
                aligned_start=True,
            )
            for name, cls in _PROBE_PHASE.items()
            if cls in params.probes
        ]
        return [startup, steady, *probes, *([cleanup] if params.cleanup else [])]

    def setup(self, ctx: RunContext, params: AgentSessionParams) -> None:
        self._steps = [[] for _ in range(params.agents_per_rank)]
        self._faults = [SharedFaults() for _ in range(params.agents_per_rank)]
        self._upto, self._swept = (0, 0), FaultTally()
        self._objects, self._gitfiles = {}, {}
        self._archive = None
        ids = _agent_ids(ctx, params)
        forks = len(ids) if len(ids) > 1 else 0
        # Without `watch_hub` no phase window holds a hub check, and `alive` lets
        # verify's wait, which no window holds, see a lost rank.
        self._workers = Workers(
            forks,
            lambda k: f"agent {ids[k]}",
            watch_hub=False,
            alive=ctx.comm.check_alive,
        )
        run_dir = _run_dir(ctx)
        # Teardown can run before any role template expands.
        self._roots = _Roots(run_dir, run_dir, None)
        self._created: list[str] = []
        self._failed_root_parents: list[str] = []
        self._roots_made = False
        if params.start_method == "git_worktree":
            # Before any work that can fail on one rank, since every rank meets
            # the others in it.
            check_requirements(["git"], str(ctx.target), ctx.comm)
        ctx.step(partial(self._ready_rank, ctx, params))
        self._root = params.source_dir or f"{run_dir}/src"
        self._manifest = self._build_shared(ctx, params)
        if params.durability is Durability.NONE:
            # Before the fork, so each agent process inherits the raised limit.
            reserve_fds(*_deferred_fds(params))
        self._make_workspaces(ctx, params)
        self._cache_sources(ctx, params)
        self._mounts = _mounts(self._roots)
        start = ctx.clock.now_ns()
        self._plan_before_fork(ctx, params)
        planned = ctx.clock.now_ns()
        if params.agents_per_rank > 1:
            self._fork_agents(ctx, params)
            ready: list[dict[str, Any]] = self._workers.ready
            start_ns = ctx.clock.now_ns() - planned
        else:
            ready = [self._ready_agent(ctx, params, 0)]
            start_ns = 0
        self._harness = {
            "preflight": self._preflight_doc,
            "agent_plan_ns": lag_summary([r["plan_ns"] for r in ready]),
            "agent_plan_bytes": [r["plan_bytes"] for r in ready],
            "agent_pss_kib": [r["pss_kib"] for r in ready],
            "coordinator": {
                "plan_ns": planned - start,
                "start_ns": start_ns,
                "pss_kib": _pss_kib(),
            },
        }
        # An agent of 1 runs in the rank's process, so its threads are read.
        pids: list[int | None] = [*self._workers.pids] or [None]
        for k, pid in enumerate(pids):
            ctx.read_around(f"{RUN_DELAY_READ}:{k}", run_delay_ns(pid))

    def _ready_rank(self, ctx: RunContext, params: AgentSessionParams) -> None:
        """Check the world and the platform, watch this rank's CPU limits, start the
        CPU reads around its phases, and record the data the run moves, each of
        which can fail on one rank alone, as when its cgroup files cannot be
        read, so setup runs them as a step that every rank agrees on."""
        self._watch = LimitWatch(cgroup_dir())
        check_world(ctx.rank, params)
        if params.agents_per_rank > 1 and sys.platform != "linux":
            raise RequirementMissing("agents_per_rank > 1 needs Linux")
        self._cpu = CpuReads(ctx, self._watch, self._workers)
        ctx.record_data(IoMode.BUFFERED, params.durability, params.seed)

    def _build_shared(
        self, ctx: RunContext, params: AgentSessionParams
    ) -> TreeManifest:
        """Make the setup rank's roots and markers, refuse a role that a rank does
        not see as one directory, and make each other rank's roots, refusing one
        that holds files other than `.shared`. Build what ranks share on the setup
        rank and return the source manifest, each step agreed by every rank
        (`RunContext.step`)."""
        ctx.step(partial(self._make_roots, ctx, params))
        miss = ctx.step(
            partial(self._check_markers_and_make_roots, ctx, params),
            lambda misses: next(filter(None, misses), None),
        )
        if miss is not None:
            raise ContextConflict(miss)
        self._roots_made = True
        # The setup rank builds only when every rank expanded its roots and sees each
        # shared role, because under `git_worktree` it adds every agent's worktree
        # under its own root, which a refused run's other ranks would never remove.
        built: list[TreeManifest] = []
        ctx.step(partial(self._build_on_setup_rank, ctx, params, built))
        if built:
            # The setup rank parsed the manifest while it built.
            return built[0]
        if params.source_dir is None and not os.path.isdir(self._root):
            raise ContextConflict(
                "agent.session needs one --target directory that every node "
                f"sees, because rank {params.setup_rank} builds the source tree "
                f"there; rank {ctx.rank.rank} does not see {self._root}. Run a "
                "job on node-local disk on 1 node"
            )
        return _load_source(self._root, params, _source_shape(params))

    def _make_roots(self, ctx: RunContext, params: AgentSessionParams) -> None:
        """Check that the node holds the agents, expand the role roots, refuse a
        role root that the run's checks judge by the target's promises on another
        mount than the target, and make the markers, and on the setup rank the run
        directory and the roots, each as `_claim` says."""
        self._preflight_doc = _preflight(ctx.rank, params)
        self._roots = _role_roots(ctx, params)
        for name, template in _judged_targets(params):
            check_on_target(name, expand_target(template, os.environ), str(ctx.target))
        if _probe_peer(ctx, params) is not None:
            marker = _rank_marker(self._roots.workspace, ctx.run_id, ctx.rank.rank)
            os.makedirs(os.path.dirname(marker), exist_ok=True)
            close_named(os.open(marker, os.O_WRONLY | os.O_CREAT, 0o644), marker)
        if ctx.rank.rank == params.setup_rank:
            # Other ranks make their roots in the next step, so a root that holds
            # an entry here held it before the run.
            for root in dict.fromkeys((_run_dir(ctx), *filter(None, self._roots))):
                self._claim(root)
            for _, _, marker in _shared_roles(params, self._roots):
                close_named(os.open(marker, os.O_WRONLY | os.O_CREAT, 0o644), marker)

    def _claim(self, root: str) -> None:
        """Make `root` with `make_root`, and add it to `_created`, the roots this
        rank removes in teardown, when the run owns it: when the mkdir made it, or
        when `root` is an empty directory after the mkdir answered that it exists
        or raised, since an NFS client that retries a mkdir whose reply was lost
        gets EEXIST for its own create (RFC 1813 section 4.5). After a mkdir raises,
        teardown removes the parent when it is empty. Raises `ContextConflict` (kind
        `context_conflict`, exit 2) when the mkdir answered that `root` exists
        (EEXIST, EACCES, or EROFS, as `make_root` says) and it holds an entry, and the
        `OSError` of a mkdir or a listing that failed. If both fail, the mkdir's
        error carries the listing's error in its notes unless the root was missing."""
        try:
            made = make_root(root)
        except OSError as err:
            # The mkdir may have made `root` before it raised.
            try:
                if _empty(root):
                    self._created.append(root)
            except FileNotFoundError:
                pass
            except OSError as more:
                vars(err).setdefault("__notes__", []).append(error_words(more))
            if root not in self._created:
                self._failed_root_parents.append(os.path.dirname(root))
            raise
        if not made and not _empty(root):
            raise _occupied_root(root)
        self._created.append(root)

    def _check_markers_and_make_roots(
        self, ctx: RunContext, params: AgentSessionParams
    ) -> str | None:
        """Return this rank's marker miss, or make this rank's run directory and role
        roots on a rank other than the setup rank. Raise `ContextConflict` when an
        existing root holds an entry other than `.shared`. A rank other than the setup
        rank takes only the roots its own mkdir made. An existing root may be the setup
        rank's, which holds only its `.shared` markers at this step, or a root another
        rank that shares the target made in this step."""
        miss = self._marker_miss(ctx, params)
        if miss is not None or ctx.rank.rank == params.setup_rank:
            return miss
        for root in dict.fromkeys((_run_dir(ctx), *filter(None, self._roots))):
            if make_root(root):
                self._created.append(root)
            else:
                with os.scandir(root) as entries:
                    if any(entry.name != ".shared" for entry in entries):
                        raise _occupied_root(root)
        return None

    def _marker_miss(self, ctx: RunContext, params: AgentSessionParams) -> str | None:
        """Return why this rank refuses the run when it does not see a marker that
        the setup rank or its probe peer made, or None."""
        rank = ctx.rank.rank
        for cond, role, marker in _shared_roles(params, self._roots):
            if not exists_listed(marker):
                return (
                    f"{cond} needs one {role}_target directory on every rank; "
                    f"rank {rank} does not see {marker}"
                )
        peer = _probe_peer(ctx, params)
        if peer is not None:
            marker = _rank_marker(self._roots.workspace, ctx.run_id, peer)
            if not os.path.exists(marker):
                return (
                    "probes with share=private need one workspace_target directory "
                    f"on rank {rank} and rank {peer}, whose agents' files they act "
                    f"on; rank {rank} does not see {marker}"
                )
        return None

    def _build_on_setup_rank(
        self, ctx: RunContext, params: AgentSessionParams, built: list[TreeManifest]
    ) -> None:
        """On the setup rank, build the source tree and the shared trees and add
        the manifest to `built`."""
        if ctx.rank.rank == params.setup_rank:
            manifest = self._build_source(ctx, params)
            self._make_shared_trees(ctx, params, manifest)
            built.append(manifest)

    def _build_source(
        self, ctx: RunContext, params: AgentSessionParams
    ) -> TreeManifest:
        """On the setup rank, build the source tree and start-method inputs."""
        cold = params.cache is CachePolicy.COLD
        shape = _source_shape(params)
        if not os.path.exists(self._root):
            if shape is None:
                sizes = tree_sizes(
                    params.num_files,
                    params.total_bytes,
                    params.size_distribution,
                    params.seed,
                )
                build_tree(self._root, sizes, params.files_per_dir, params.seed, cold)
            else:
                build_repo(self._root, shape, cold)
        manifest = _load_source(self._root, params, shape)
        match params.start_method:
            case "untar":
                archive = f"{_run_dir(ctx)}/source.tar"
                fd = open_for(archive, "w", IoMode.BUFFERED)
                with closing_on_error(fd):
                    write_archive(self._root, fd, gz=False)
                # Synced before close, or a cold drop can miss its pages, as on a
                # network client (inferred, docs/timing-protocol.md).
                apply_durability(fd, Durability.FSYNC, archive)
                fd = open_for(archive, "r", IoMode.BUFFERED)
                with closing_on_error(fd):
                    try:
                        self._archive = _archive_digest(fd)
                    except OSError as err:
                        raise IoError(classify(err, "read", archive).text) from err
                close_named(fd, archive)
            case "git_worktree":
                repo = f"{self._roots.workspace}/repo.git"
                commit_tree(self._root, repo, cold)
                self._objects = {
                    path: blake2b(Path(path).read_bytes()).hexdigest()
                    for d, _, names in os.walk(
                        f"{repo}/objects", onerror=raise_walk_error
                    )
                    for path in (os.path.join(d, name) for name in names)
                }
                # One rank adds every worktree, one at a time, because a
                # `git worktree add` that reads another's half-made
                # `worktrees/<name>` exits 128 on its missing `commondir`
                # (measured 2026-10-20, git 2.53).
                add = ("worktree", "add", "--quiet", "--no-checkout")
                sync = GIT_FSYNC if cold else ()
                for g in range(ctx.rank.world_size * params.agents_per_rank):
                    path = f"{self._roots.workspace}/rank{g}/ws"
                    branch = ("-b", f"agent-r{g}", path, "HEAD")
                    run_git(*sync, f"--git-dir={repo}", *add, *branch)
        return manifest

    def _make_shared_trees(
        self, ctx: RunContext, params: AgentSessionParams, manifest: TreeManifest
    ) -> None:
        """On the setup rank, make each share group's tree."""
        if params.share == "private":
            return
        agents = ctx.rank.world_size * params.agents_per_rank
        for first in range(0, agents, params.share_group or agents):
            shared = _shared_ws(self._roots.workspace, params.share_group, first)
            if params.share == "dir":
                for d in _tree_dirs(manifest):
                    os.makedirs(f"{shared}/{d}", exist_ok=True)
            else:
                os.makedirs(os.path.dirname(shared))
                cold = params.cache is CachePolicy.COLD
                end = Durability.FSYNC if cold else Durability.NONE
                copy_tree(self._root, shared, "copy", end, close_deferred)

    def _make_workspaces(self, ctx: RunContext, params: AgentSessionParams) -> None:
        """Make this rank's agent directories and notes, check this Python's
        `tarfile` for the `data` filter under `untar`, and probe the route of a
        `start_method` copy or link from the source tree into this rank's
        workspaces with `workflow.probe_route`. Under `copy_file_range` with the
        workspaces on the target, each startup phase whose agents copy the tree
        gets its `copy_offload` judged (`RunContext.judge_offload`)."""
        ws, memory, scratch = self._roots
        mine = _agent_ids(ctx, params)
        for g in mine:
            os.makedirs(f"{ws}/rank{g}", exist_ok=True)
        if params.start_method == "git_worktree" and params.episodes > 1:
            self._gitfiles = {f"{ws}/rank{g}/ws": _gitfile(ws, g) for g in mine}
        method = params.start_method
        if method == "untar":
            require_tar_data_filter()
        elif method != "git_worktree":
            if method == "copy_file_range":
                require_copy_file_range()
            first = self._manifest.files[0].path
            probe_route(self._root, first, f"{ws}/rank{mine[0]}", method)
        if (
            method == "copy_file_range"
            and params.share not in ("tree", "file")
            and params.workspace_target is None
        ):
            # The probe copied one file; each startup phase's counters show every
            # copy, on the target that holds the workspaces.
            for spec in self.phases(params):
                if _wave(spec.name)[0] == "startup":
                    ctx.judge_offload(spec.name)
        os.makedirs(f"{memory}/notes", exist_ok=True)
        dirs = set() if scratch is None else _tree_dirs(self._manifest)
        for g in mine:
            for d in dirs:
                os.makedirs(f"{scratch}/rank{g}/ws/{d}", exist_ok=True)
            # Each agent's notes exist before the startup barrier, so a peer's first
            # read finds the file.
            notes = self._notes(g)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            close_named(os.open(notes, flags, 0o644), notes)

    def _cache_sources(self, ctx: RunContext, params: AgentSessionParams) -> None:
        """Name the shared files each startup phase reads, for the cache policy and
        as its read set, in which git's objects stand for the repository under
        `git_worktree`."""
        ws = self._roots.workspace
        if params.start_method == "untar":
            sources = [f"{_run_dir(ctx)}/source.tar"]
        elif params.start_method == "git_worktree":
            sources = [
                os.path.join(d, name)
                for d, _, names in os.walk(f"{ws}/repo.git", onerror=raise_walk_error)
                for name in names
            ]
        elif params.share in ("tree", "file"):
            sources = list(
                dict.fromkeys(
                    share_path(ws, params.share, params.share_group, g, f.path)
                    for g in _agent_ids(ctx, params)
                    for f in self._manifest.files
                )
            )
        else:
            sources = [f"{self._root}/{f.path}" for f in self._manifest.files]
        reads = (
            [f"{ws}/repo.git/objects"]
            if params.start_method == "git_worktree"
            else sources
        )
        for spec in self.phases(params):
            if _wave(spec.name)[0] == "startup":
                ctx.cache_files(spec.name, sources)
                ctx.read_set(spec.name, reads)

    def _plan_before_fork(self, ctx: RunContext, params: AgentSessionParams) -> None:
        """Build zipf weights, edit payloads, probe plans, each agent's `_StepEnv`,
        and the files each probe phase caches, which for `op-grep` steady's end
        replaces."""
        # Made before the fork, so forked agents share the payloads' pages.
        files = self._manifest.files
        largest = max(f.size for f in files)
        step = self._step = _payload_step(files)
        stream = largest + (_PAYLOADS - 1) * step if params.edit_files else 0
        self._payloads = _payload(params.seed, 0, stream, params.content)
        if params.zipf_s > 0:
            # Built once here, so forked agents inherit the cached weights instead
            # of each building them, 12.4 ms at 100,000 files.
            zipf_cum(_tree_files(params), params.zipf_s)
        self._envs = self._step_envs(ctx, params)
        if not params.probes:
            return
        # Picks, paths, and records are made before the fork, so no pick runs in a
        # probe window: a string-seeded `Random` costs 5.8 us, eight times a tmpfs
        # stat.
        self._probe_plans = [
            self._probe_plan(ctx, params, g) for g in _agent_ids(ctx, params)
        ]
        probed = list(
            dict.fromkeys(f for plan in self._probe_plans for f, _ in plan.targets)
        )
        for name, cls in _PROBE_PHASE.items():
            if cls in params.probes:
                ctx.cache_files(name, probed)

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AgentSessionParams,
        rec: Recorder,
    ) -> None:
        kind, episode = _wave(phase.name)
        # What the agents returned of the phase, None while a raise left it
        # unset, which `keep` reads when it runs.
        done: _Done | None = None
        accepted: list[dict[str, Any] | None] | None = None

        def keep() -> None:
            keep_raw = partial(self._keep_raw, ctx, params, phase, rec, done, accepted)
            if kind == "cleanup" and params.cleanup_errors == "count":
                ctx.defer_next(keep_raw)
            else:
                keep_raw()

        if params.agents_per_rank == 1:
            # Queued before the agent runs, so a phase that raises keeps what the
            # agent counted.
            ctx.defer_call(keep)
            released = _await_release(
                ctx, params, phase, rec.t0_ns, len(self._cpu.cpus)
            )
            run = self._run_agent(phase, ctx, params, rec, 0)
            if kind == "steady":
                self._steps[0].append(run.ops)
            done = _done([run._replace(miss=released.get("go_miss_ns"))], None)
        else:
            sending = ctx.clock.now_ns()
            self._workers.begin(rec)
            sent = ctx.clock.now_ns()
            accepted = []
            try:
                frames = self._workers.finish(ctx, phase, rec, None, accepted)
                merged = ctx.clock.now_ns()
            finally:
                # Queued after `finish` queued the end of the phase, which takes
                # each agent's report, a failed agent's too, so a phase that
                # raises keeps what the agents counted.
                ctx.defer_call(keep)
            done = self._gather(phase, rec, frames, sent - sending, merged)
        if kind == "startup":
            ctx.defer_next(partial(self._verify_startup, ctx, params, phase.name))
        if children := done.children:
            ctx.defer_call(
                lambda: ctx.keep_child(
                    phase.name, sum_children(children, None, _CHILD_IO)
                )
            )
        if params.cleanup and kind == _last_before_cleanup(params):
            # Cleanup removes the workspaces, so each episode's are checked after
            # `t1` of the phase before its cleanup, with the probe files in them,
            # by one check of wrong data, which the first call makes.
            check = cache(lambda: ctx.check(phase.name))
            ctx.defer_call(
                lambda: self._verify_episode(ctx, params, episode, phase.name, check())
            )
            ctx.defer_call(
                lambda: self._verify_probe_files(ctx, params, phase.name, check())
            )
        if kind == "steady" and "grep" in params.probes:
            ctx.defer_call(
                lambda: ctx.cache_files("op-grep", self._grep_inputs(ctx, params))
            )

    def _keep_raw(
        self,
        ctx: RunContext,
        params: AgentSessionParams,
        phase: PhaseSpec,
        rec: Recorder,
        done: _Done | None,
        accepted: list[dict[str, Any] | None] | None,
    ) -> None:
        """Keep the raw doc of `phase` from `done`, what the agents of this rank
        returned of it, None when the phase raised first. The doc is built after `t1`.
        Each agent's `_counts` come from `_take_counts` in the rank's process or, for
        each forked agent, from its accepted phase frame or its END report. If any
        agent's counts are missing, keep nothing. Without `done` or without a forked
        steady agent's planned pauses, keep only `_count_fields`. Counted cleanups scan
        for leftovers after the closing counter readings. A cleanup with a full doc
        and a leftover raises `IoError` when another episode follows."""
        kind, episode = _wave(phase.name)
        steady = kind == "steady"
        if accepted is None:
            counts = [self._take_counts(params, kind, 0)]
        else:
            reports = self._workers.reports
            counts = []
            for k in range(params.agents_per_rank):
                frame = accepted[k] if k < len(accepted) else None
                if frame is not None:
                    counts.append(frame["extra"]["counts"])
                elif (
                    k < len(reports)
                    and (report := reports[k]) is not None
                    and (count := report.get("counts")) is not None
                ):
                    counts.append(count)
                else:
                    return
        counted = self._count_fields(counts)
        # The pauses each agent planned for the steps it ran, in steady only.
        planned: list[list[int] | None] | None = None
        if steady and done is not None:
            if accepted is None:
                first = episode * params.iterations
                planned = [_ran_gaps(self._steady_plan, first, done.ops[0])]
            elif (complete := self._workers.complete_reports()) is not None:
                planned = [report["gaps"] for report in complete]
        if done is None or (steady and planned is None):
            # A count of what an agent met without raising, such as a lost edit or
            # a counted cleanup error, has no record but this doc.
            if counted:
                ctx.keep_raw(phase.name, counted)
            return
        raw: dict[str, Any] = {
            "release_ns": lag_summary(done.wakes),
            "agent_ops": done.ops,
        }
        if phase.name in _PROBE_PHASE:
            raw["go_miss_ns"] = lag_summary(done.lags)
            if params.probe_gap_ms > 0 or params.probe_ops == 1:
                raw["burst_ns"] = [max(ends) for ends in zip(*done.ends, strict=True)]
        else:
            raw["lag_ns"] = lag_summary(done.lags)
        if done.misses:
            raw["release_margin_ns"] = (
                release_deadline(rec.t0_ns, params.agents_per_rank) - rec.t0_ns
            )
            raw["release_go_miss_ns"] = lag_summary(done.misses)
        if done.coordinator is not None:
            raw["coordinator"] = done.coordinator
        # A git command that an agent runs is a child process, whose wait no read
        # of the agent's own threads holds.
        git = params.start_method == "git_worktree"
        reads = ctx.counter_reads[phase.name]
        run_delay = [
            None
            if git
            else counter_rise(*reads.get(f"{RUN_DELAY_READ}:{k}", (None, None)))
            for k in range(params.agents_per_rank)
        ]
        if planned is not None:
            raw["step_part_ns"] = done.parts
            raw["agent_cpu"] = done.cpus
            raw["agent_think_ns"] = done.thinks
            raw["think_ns"] = lag_summary(
                [
                    gap
                    for gaps, ran in zip(planned, done.ops, strict=True)
                    for gap in ([0] * ran if gaps is None else gaps)
                ]
            )
        raw["cpu"] = self._cpu.doc(ctx, phase.name, run_delay, throttle=steady)
        if kind == "startup" and episode == 0:
            raw["harness"] = self._harness
        if kind == "startup":
            raw["mounts"] = self._mounts
            raw["startup_moved_bytes"] = [
                None if s is None else s[0] for s in done.starts
            ]
            raw["startup_offloaded_bytes"] = [
                None if s is None else s[1] for s in done.starts
            ]
        raw |= counted
        ctx.keep_raw(phase.name, raw)
        left = raw.get("cleanup_left")
        if left and left["first"] is not None and episode + 1 < params.episodes:
            # The next startup makes each workspace afresh, which a leftover would
            # fail with an error that names no cleanup.
            raise IoError(
                f"{phase.name} left {left['first']}, and startup-{episode + 1} "
                "needs every workspace gone"
            )

    def _grep_inputs(self, ctx: RunContext, params: AgentSessionParams) -> list[str]:
        """Return every file the `grep` probes of this rank's agents will scan, the
        files in their scan roots after steady and the `_probe_leftovers` there.

        It runs after steady's `t1`, when other ranks may still be in their steps,
        so the walk skips the `.tmp.` names of edits in flight and the `.p-` probe
        names, and the leftovers come from replaying the probe plans: of every
        agent when the probed role is one directory on every rank, else of this
        rank's agents, since only they can write into its own role root."""
        roots = tuple(dict.fromkeys(f"{plan.root}/" for plan in self._probe_plans))
        found = [
            os.path.join(d, name)
            for root in roots
            for d, _, names in os.walk(root, onerror=raise_walk_error)
            for name in names
            if not name.startswith(".p-") and ".tmp." not in name
        ]
        agents: range = _agent_ids(ctx, params)
        if any(
            role == params.probe_root
            for _, role, _ in _shared_roles(params, self._roots)
        ):
            agents = range(ctx.rank.world_size * params.agents_per_rank)
        left = [
            path
            for g in agents
            for i, (_, d) in enumerate(self._probe_plan(ctx, params, g).targets)
            for path in _probe_leftovers(params, d, g, i)
            if path.startswith(roots)
        ]
        return list(dict.fromkeys(found + left))

    def _gather(
        self,
        phase: PhaseSpec,
        rec: Recorder,
        frames: list[dict[str, Any]],
        send_ns: int,
        merged: int,
    ) -> _Done:
        """Return what this rank's forked agents returned of `phase`, from the
        frames of their phase that `Workers.finish` merged into `rec`, with the
        rank's own costs as `coordinator`: `release_send_ns`, `send_ns`, the time
        its release writes took, and `gather_tail_ns`, the time from the last agent
        op's end until `merged`, the clock reading after it merged the last frame,
        0 when no agent ran an op."""
        runs: list[_AgentRun] = []
        steady = _wave(phase.name)[0] == "steady"
        for k, frame in enumerate(frames):
            self._steps[k] = frame["extra"]["steps"]
            runs.append(_agent_run(frame, steady))
        # An agent runs its ops one after another, so its last op end is its latest.
        last = max(
            (f["phase"]["op_ends_ns"][-1] for f in frames if f["phase"]["op_ends_ns"]),
            default=None,
        )
        coordinator = {
            "release_send_ns": send_ns,
            "gather_tail_ns": 0 if last is None else merged - rec.t0_ns - last,
        }
        return _done(runs, coordinator)

    def _counts(self, params: AgentSessionParams, kind: str, k: int) -> dict[str, Any]:
        """Return what agent k, which this process runs, met without raising in its
        phase of `kind` since `_take_counts` last ran, which only the raw doc
        keeps: in steady `lost_edits` under `share=tree` and `file` and
        `walk_unlisted` under `walk=readdir`, the rises of its `SharedFaults`
        counters `lost_edits` and `unlisted`, and in a cleanup under
        `cleanup_errors=count` `cleanup_faults`, the storage errors its cleanup
        counted, as a dict of the `FaultTally` fields. It is empty for a phase
        whose raw doc keeps none of them."""
        faults, (lost, unlisted) = self._faults[k], self._upto
        counts: dict[str, Any] = {}
        if kind == "steady" and params.share in ("tree", "file"):
            counts["lost_edits"] = faults.lost_edits - lost
        if kind == "steady" and params.walk == "readdir":
            counts["walk_unlisted"] = faults.unlisted - unlisted
        if kind == "cleanup" and params.cleanup_errors == "count":
            counts["cleanup_faults"] = {
                "counts": self._swept.counts,
                "firsts": self._swept.firsts,
            }
        return counts

    def _take_counts(
        self, params: AgentSessionParams, kind: str | None, k: int
    ) -> dict[str, Any]:
        """After `t1`, return `_counts` if they have not gone in a phase frame
        and start the counts of the next phase from zero."""
        counts = {} if kind is None else self._counts(params, kind, k)
        self._upto = (self._faults[k].lost_edits, self._faults[k].unlisted)
        self._swept = FaultTally()
        return counts

    def _count_fields(self, counts: list[dict[str, Any]]) -> dict[str, Any]:
        """Return the fields of a raw doc that count what this rank's agents met
        without raising, from `counts`, each agent's `_counts`: `lost_edits` and
        `walk_unlisted`, the sums of the agents' counts, and `cleanup_faults`, the
        agents' storage errors merged in agent order, with `cleanup_left`, what
        their workspaces still hold."""
        kept: dict[str, Any] = {}
        for key in ("lost_edits", "walk_unlisted"):
            if key in counts[0]:
                kept[key] = sum(count[key] for count in counts)
        if "cleanup_faults" in counts[0]:
            merged = FaultTally()
            for count in counts:
                merged.merge(FaultTally(**count["cleanup_faults"]))
            kept["cleanup_faults"] = merged.doc()
            kept["cleanup_left"] = cleanup_left([env.ws for env in self._envs])
        return kept

    def exchange(self, ctx: VerifyContext, params: AgentSessionParams) -> Json:
        """Return what rank 0 needs of this rank to judge the shared trees under
        `tree` and `file`: the steady steps that each of its agents ran in each
        episode, whose edits rank 0 replays. Return None at the other share
        levels."""
        return self._steps if params.share in ("tree", "file") else None

    def verify(self, ctx: VerifyContext, params: AgentSessionParams) -> None:
        """Judge the files that the probes left, unless cleanup judged them, rank
        0's shared trees and append files under `tree` and `file`, the source on
        the setup rank under `private` and `dir`, and every agent's own files, each
        judgment recorded with a check where it is made, in that order, each also
        after an earlier one raised, as `errors.call_each` says. The probe files, the
        source, and the files of an agent that this process judges are one check
        of wrong data, whose files are disjoint, so each of their reads counts
        once in the words of the rank's storage error. Rank 0 judges a shared
        tree only when every rank shared its steps. When each edit closes its temp
        file before its rename, or the mounts promise `close_to_open`, that check
        of wrong data also judges the bytes of each shared file, or its size under
        `edit_mode=inplace`, in the reads that the check of shared files counts
        (`_check_shared`)."""
        shared = params.share in ("tree", "file")
        check = ctx.check("verify")
        judgments: list[Callable[[], object]] = []
        if not params.cleanup:
            judgments.append(
                partial(self._verify_probe_files, ctx, params, "verify", check)
            )
        if shared and ctx.rank.rank == 0:
            if ctx.shared and None not in ctx.shared:
                ran = [counts for rank in ctx.shared for counts in rank]
                judgments.append(partial(self._check_shared, ctx, params, ran, check))
            if "append" in params.probes:
                judgments.append(partial(self._check_appends, ctx, params))
        elif not shared and ctx.rank.rank == params.setup_rank:
            judgments.append(partial(self._verify_source, ctx, params, check, "verify"))
        judgments.append(partial(self._verify_agents, ctx, params, check))
        call_each(judgments)

    def release(self, ctx: RunContext, params: AgentSessionParams) -> None:
        # The runner calls release on every rank, also after a lost rank, so it
        # never waits for another rank.
        call_each([partial(self._workers.stop, ctx), self._watch.close])

    def teardown(self, ctx: RunContext, params: AgentSessionParams) -> None:
        if params.keep:
            return
        call_each(
            [
                partial(self._remove_own_files, ctx, params),
                partial(
                    remove_roots,
                    ctx,
                    self._created,
                    count=params.cleanup_errors == "count",
                ),
                partial(self._remove_failed_root_parents, ctx, params),
            ]
        )

    def _remove_failed_root_parents(
        self, ctx: RunContext, params: AgentSessionParams
    ) -> None:
        """Remove the empty parent of each unclaimed root whose mkdir raised on
        this rank, and fail on a storage error as `remove_roots` fails on the
        parent of a root it removes."""

        def remove(parent: str) -> None:
            try:
                remove_empty(parent)
            except OSError as err:
                if params.cleanup_errors == "fail":
                    raise IoError(f"cannot remove {parent}: {err}") from err
                say(f"prism: rank {ctx.rank.rank} teardown left {parent}: {err}")

        call_each(partial(remove, parent) for parent in self._failed_root_parents)

    def _remove_own_files(self, ctx: RunContext, params: AgentSessionParams) -> None:
        """Remove this rank's agents' workspaces, scratch trees, and notes, its probe
        marker, and on rank 0 the source and shared markers, all by name and without
        listing a directory that other ranks unlink from. Only the probe marker goes
        unless every rank made its roots and saw each marker, since no rank writes
        these files in a root before then, and a root that a rank refused can hold
        another job's files under the same names."""
        run_dir, rank = _run_dir(ctx), ctx.rank.rank
        ws, _, scratch = self._roots
        if self._roots_made:
            for g in _agent_ids(ctx, params):
                for root in filter(None, (ws, scratch)):
                    try:
                        remove_tree(f"{root}/rank{g}")
                    except OSError as err:
                        if params.cleanup_errors == "fail":
                            raise
                        say(f"prism: rank {rank} teardown left {root}/rank{g}: {err}")
                # An NFSv3 REMOVE retried after a lost reply can find the name already
                # gone (RFC 1813 section 4.5), so ENOENT here means it is removed.
                with suppress(FileNotFoundError):
                    os.unlink(self._notes(g))
            if rank == 0:
                with suppress(FileNotFoundError):
                    os.unlink(f"{run_dir}/source.tar")
                with suppress(FileNotFoundError):
                    shutil.rmtree(f"{ws}/repo.git")
                for _, _, marker in _shared_roles(params, self._roots):
                    with suppress(FileNotFoundError):
                        os.unlink(marker)
                if params.source_dir is None:
                    remove_tree(f"{run_dir}/src")
                    with suppress(FileNotFoundError):
                        os.unlink(f"{run_dir}/src.manifest.json")
        if _probe_peer(ctx, params) is not None:
            marker = _rank_marker(ws, ctx.run_id, rank)
            with suppress(FileNotFoundError):
                os.unlink(marker)
            # A refused setup may leave only probe markers in this parent.
            remove_empty(os.path.dirname(marker))

    def _run_agent(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AgentSessionParams,
        rec: Recorder,
        k: int,
    ) -> _AgentRun:
        """Run agent k's share of `phase`, each op inside one `rec.op` span, and
        return its `_AgentRun`. Its cleanup under `cleanup_errors=count` counts each
        storage error in `_swept` as it meets it.

        After each start's span the agent judges the bytes that each of its
        read-backs returned, as `_judge_start_reads` says, also when the start
        raised.

        When a start or a git child of a steady step fails, the agent judges the
        input that setup wrote, outside the span, before the error leaves, as
        `_judge_start_input` says.

        The four `getrusage` readings sit outside every span. Each git child of a
        step is waited for inside the step, so its CPU counts in the delta's child
        keys. With `agents_per_rank` 1 the agent runs in the rank's process, so the
        delta also counts the rank's other threads, which idle during steady
        (inferred)."""
        env = self._envs[k]
        n = phase.iterations // params.agents_per_rank
        if (cls := _PROBE_PHASE.get(phase.name)) is not None:
            plan = self._probe_plans[k]
            misses, ends = self._probe(ctx, params, rec, cls, env.g, plan, env.buf)
            return _AgentRun(
                ops=n,
                lags=misses,
                ends=ends,
                parts={},
                cpu=None,
                think=0,
                child=None,
                start=None,
            )
        kind, episode = _wave(phase.name)
        if kind == "cleanup":
            with rec.op(0):
                if params.cleanup_errors == "fail":
                    try:
                        shutil.rmtree(env.ws)
                    except OSError as err:
                        raise IoError(f"cleanup of {env.ws} gave {err}") from err
                else:
                    rmtree_counting(env.ws, self._swept, f"agent {env.g} cleanup")
            return _AgentRun(
                ops=n,
                lags=[],
                ends=[],
                parts={},
                cpu=None,
                think=0,
                child=None,
                start=None,
            )
        env = env._replace(children=ChildTally())
        if kind == "steady":
            env = env._replace(parts={})
            steady_plan = self._steady_plan
            own = resource.getrusage(resource.RUSAGE_SELF)
            children = resource.getrusage(resource.RUSAGE_CHILDREN)
            seen = _seen(env.faults)
            try:
                lags, think = self._steady(
                    phase, ctx, params, rec, env, steady_plan, n, episode
                )
            except ChildFailed as err:
                raise self._judge_start_input(ctx, params, phase.name, err)
            finally:
                if env.check is not None:
                    # The whole reads of a step that raised, which no judge saw.
                    env.check.judge()
                _record_steps(ctx, params, phase.name, env.faults, seen)
            cpu = rusage_delta(
                (own, resource.getrusage(resource.RUSAGE_SELF)),
                (children, resource.getrusage(resource.RUSAGE_CHILDREN)),
            )
            child = _agent_children(env.children)
            return _AgentRun(
                ops=len(lags),
                lags=lags,
                ends=[],
                parts=env.parts,
                cpu=cpu,
                think=think,
                child=child,
                start=None,
            )
        ran = 0
        moved: list[int] | None = None
        tree = sum(f.size for f in self._manifest.files)
        for ran, _ in enumerate(op_range(n, phase, ctx), 1):
            read_backs: list[int] = []
            try:
                with rec.op(tree):
                    start = self._start(
                        ctx, params, env.ws, env.view, env.buf, episode, env.children
                    )
                    for path in env.view:
                        os.lstat(path)
                        read_backs.append(_read_whole(path, env.buf))
            except Exception as err:  # noqa: BLE001, raised again after the judgment
                self._judge_start_reads(ctx, phase.name, env, read_backs)
                raise self._judge_start_input(ctx, params, phase.name, err)
            self._judge_start_reads(ctx, phase.name, env, read_backs)
            moved = None if start is None else [start[0] + sum(read_backs), start[1]]
        return _AgentRun(
            ops=ran,
            lags=[],
            ends=[],
            parts={},
            cpu=None,
            think=0,
            child=_agent_children(env.children),
            start=moved,
        )

    def _judge_start_reads(
        self, ctx: RunContext, stage: str, env: _StepEnv, read_backs: list[int]
    ) -> None:
        """Judge `read_backs`, the bytes that each read of agent `env.g`'s startup
        op in phase `stage` returned, by manifest index, against each file's
        manifest size, with one check of wrong data in `stage` whose unit is
        read-backs, made only when a read returned. A file read short or long is
        wrong data, in the words of the first such file, `agent <g> <stage> read
        <path>: <got> of <size> bytes`."""
        if not read_backs:
            return
        files = self._manifest.files
        wrong = [k for k, got in enumerate(read_backs) if got != files[k].size]
        words = None
        if wrong:
            k = wrong[0]
            words = (
                f"agent {env.g} {stage} read {env.view[k]}: "
                f"{read_backs[k]} of {files[k].size} bytes"
            )
        check = ctx.check(stage, unit="read-backs")
        check.read_events(len(read_backs), len(wrong), words)

    def _judge_start_input(
        self, ctx: RunContext, params: AgentSessionParams, stage: str, err: Exception
    ) -> BaseException:
        """Return the error to raise for `err`, which ended an agent's start or a git
        child of its steady step in phase `stage`, once this process judged the input
        that setup wrote and `err` can come from, outside every op span, with a new
        check of wrong data in `stage`. Under `git_worktree`, after a git child
        failed, the setup rank reads each object file git wrote as `_verify_objects`
        does, and returns `err` when one is missing or differs, else `_object_fault`
        of it. Under `untar`, after an error that is no storage error
        (`_start_storage_error`), the setup rank reads `source.tar` back, judges its
        length and blake2b by `_archive_words`, and returns `err`. Under `copy`,
        `copy_file_range`, `reflink`, or `hardlink` with `share` `private` or `dir`,
        after an error that is no storage error, the setup rank judges the source
        tree against the tree manifest by `verify_tree`, as `_verify_source` does in
        verify, and returns `err`. Another rank returns `err`. A storage fault of
        these reads counts as a fault, never as wrong data. A judgment that raises a
        `PrismError`, such as the `ScenarioError` of an EMFILE, joins the notes of
        `err`, which still leads, unless its kind is `internal`, a bug, which is
        raised in its place with `err` in its notes."""
        try:
            if params.start_method == "git_worktree" and isinstance(err, ChildFailed):
                if self._objects and _verify_objects(
                    ctx.check(stage), self._objects, stage
                ):
                    return err
                return _object_fault(err, self._objects)
            if (
                params.start_method == "untar"
                and self._archive is not None
                and not _start_storage_error(err)
            ):
                archive = f"{_run_dir(ctx)}/source.tar"
                check = ctx.check(stage, unit="archives")
                with check.planned(1):
                    got, shut = read_and_close(archive, _archive_digest)
                    check.met(shut, stage)
                    check.read(
                        None if missing(got) else got,
                        partial(_archive_words, archive, self._archive),
                        stage,
                    )
            elif (
                params.start_method in get_args(CopyMethod)
                and params.share in ("private", "dir")
                and ctx.rank.rank == params.setup_rank
                and not _start_storage_error(err)
            ):
                verify_tree(
                    ctx.check(stage, unit="source files"),
                    self._root,
                    self._manifest,
                    where=stage,
                )
        except PrismError as judged:
            if judged.kind is ErrorKind.INTERNAL:
                return noted(judged, [err])
            return noted(err, [judged])
        return err

    def _probe(
        self,
        ctx: RunContext,
        params: AgentSessionParams,
        rec: Recorder,
        cls: OpClass,
        g: int,
        plan: _ProbePlan,
        buf: AlignedBuffer,
    ) -> tuple[list[int], list[int]]:
        """Run agent g's probe ops of `cls` at `plan`, each in one `rec.op` span, and
        return each due op's go miss and its end minus its due time, in ns."""
        go = release_deadline(rec.t0_ns, params.agents_per_rank)
        gap = round(params.probe_gap_ms * 1_000_000)
        misses: list[int] = []
        ends: list[int] = []
        defer = ctx.defer_close
        for i, (f, d) in enumerate(plan.targets):
            record: Sequence[bytes] = ()
            if cls in ("append", "edit"):
                record = plan.records[i]
            where = plan.root if cls == "grep" else d
            due = go + i * gap
            # The wait, like a think gap, touches only the clock and sleep, so no
            # span holds it.
            if gap > 0 or i == 0:
                misses.append(wait_due(ctx.clock, ctx.sleep, due))
            with rec.op(0) as op:
                # Skipping `set_bytes` for a metadata op's 0 bytes keeps a tmpfs
                # stat span 2 percent shorter (measured 2026-10-20).
                if moved := probe_op(cls, f, where, g, i, buf, record, params, defer):
                    op.set_bytes(moved)
            if gap > 0 or i == 0:
                ends.append(ctx.clock.now_ns() - due)
        return misses, ends

    def _step_envs(self, ctx: RunContext, params: AgentSessionParams) -> list[_StepEnv]:
        """Return what each agent of this rank works with in its phases, by k. Under
        `tree` and `file` each gets a `TreeCheck` of its group's tree, whose path
        map the agents of one group share. A path's versions come from the edits
        that every agent of the group plans for every step of every episode, a
        superset of the steps it runs. Its `kept` holds `_kept_bytes`."""
        roots, agents = self._roots, ctx.rank.world_size * params.agents_per_rank
        files, size = self._manifest.files, params.share_group or agents
        digests: dict[int, list[bytes]] = {}
        if params.share in ("tree", "file") and params.edit_files:
            digests = _edit_digests(files, self._payloads, self._step)
        planned = [[params.iterations] * params.episodes] * agents
        trees: dict[str, dict[str, tuple[int, frozenset[bytes]]]] = {}
        kept_bytes = _kept_bytes(params, [f.size for f in files])
        envs = []
        for k, g in enumerate(_agent_ids(ctx, params)):
            ws = f"{roots.workspace}/rank{g}/ws"
            view = self._view(params, roots.workspace, g)
            scan_root, check = ws, None
            if params.share != "private":
                scan_root = _shared_ws(roots.workspace, params.share_group, g)
            # Only under `tree` and `file` do peers replace the names this agent
            # reads, so elsewhere a fault is a real error and raises.
            if params.share in ("tree", "file"):
                if scan_root not in trees:
                    first = g - g % size
                    group = range(first, min(first + size, agents))
                    edits, tree = _group_edits(params, group, planned), {}
                    for i, (path, f) in enumerate(zip(view, files, strict=True)):
                        written = [digests[f.size][j] for j in edits.get(i, ())]
                        versions = frozenset([bytes.fromhex(f.blake2b), *written])
                        tree[path] = (f.size, versions)
                    trees[scan_root] = tree
                kept = AlignedBuffer(kept_bytes).view
                check = TreeCheck(self._faults[k], trees[scan_root], kept)
            envs.append(
                _StepEnv(
                    g=g,
                    ws=ws,
                    view=view,
                    edit_view=self._view(params, roots.scratch or roots.workspace, g),
                    notes=self._notes(g),
                    notes_dir=f"{roots.memory}/notes",
                    memory_names=[f"r{j:05d}.log" for j in range(agents)],
                    peers=[
                        self._notes((g + j) % agents)
                        for j in range(1, min(params.peer_reads, agents - 1) + 1)
                    ],
                    scan_root=scan_root,
                    check=check,
                    faults=self._faults[k],
                    walk=_walker(params, view, g),
                    edit=_edit_inplace if params.edit_mode == "inplace" else _edit,
                    buf=AlignedBuffer(COPY_CHUNK),
                    parts={},
                    children=ChildTally(),
                    clock=ctx.clock.now_ns,
                    defer_close=ctx.defer_close,
                )
            )
        return envs

    def _steady(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AgentSessionParams,
        rec: Recorder,
        env: _StepEnv,
        plan: _CompactPlan,
        n: int,
        episode: int,
    ) -> tuple[list[int], int]:
        """Run the agent's steady steps of `episode` from `plan`, one op each, judge
        each step's reads of a shared tree after its span as the part `read_check`,
        and return each step's lag and the agent's planned pause time in ns. A step
        that met a storage error, which `env.check` counts and the step goes on
        past, fails its op with the errno of the first, so it counts in
        `errno_counts` and not in ops or latency. The agent starts no step at or
        after the stonewall, even after a pause that wakes late."""
        # Between spans the agent reads only the clock and its plans, judges reads,
        # and sleeps, so its loop adds nothing to the window but steps, judging, and
        # think gaps.
        lags: list[int] = []
        think = 0
        start = ctx.clock.now_ns()
        stop = None if phase.stonewall_ns is None else start + phase.stonewall_ns
        first = episode * params.iterations
        files, stream, step = self._manifest.files, self._payloads, self._step
        width = params.search_files + params.edit_files
        m = _memory_width(params, len(env.memory_names))
        for s in range(first, first + n):
            # Views of the plan's arrays, which copy nothing.
            picks = plan.picks[s * width : (s + 1) * width]
            search, edits = picks[: params.search_files], picks[params.search_files :]
            ids = plan.payload_ids[s * params.edit_files : (s + 1) * params.edit_files]
            payloads = [
                stream[j * step : j * step + files[i].size]
                for i, j in zip(edits, ids, strict=True)
            ]
            note = plan.notes[s * params.note_size : (s + 1) * params.note_size]
            memory = () if plan.memory is None else plan.memory[s * m : (s + 1) * m]
            gap = 0 if plan.gaps is None else plan.gaps[s]
            # Every step, the first too, checks its due time against the deadline.
            now = ctx.clock.now_ns()
            due = now + gap
            if stop is not None and due >= stop:
                # Waiting out the deadline keeps an idle agent's window at least
                # `stonewall_ns` long, as docs/timing-protocol.md promises.
                pause = max(0, stop - now)
                ctx.sleep(pause)
                think += pause
                break
            # A late wakeup is not a pause but busy time, which a real agent on
            # this node would pay too, so only the planned gap counts.
            think += gap
            if due > now:
                ctx.sleep(due - now)
                now = ctx.clock.now_ns()
                if stop is not None and now >= stop:
                    break
            lags.append(max(0, now - due))
            with rec.op(0) as op:
                op.set_bytes(
                    _step(params, env, s, search, edits, payloads, note, memory)
                )
                if env.check is not None and env.check.met is not None:
                    op.fail(env.check.met)
                    env.check.met = None
            if env.check is not None:
                # Judged between steps, as REVIEW.md I4 allows, since keeping every
                # step's reads until verify would take memory without bound.
                t = env.clock()
                if judged := env.check.judge():
                    _add_part(env.parts, "read_check", 1, judged, env.clock() - t)
        return lags, think

    def _verify_source(
        self, ctx: VerifyContext, params: AgentSessionParams, check: Check, stage: str
    ) -> None:
        """Check the source that each startup copies under `private` and `dir`: the
        tree, `source.tar` under `untar`, or the objects git wrote in setup under
        `git_worktree`, and judge it as `verify_tree`, `verify_archives`, and
        `_verify_objects` do, the tree and the objects with `check`, the rank's
        check of wrong data in `stage`, `verify` or a startup phase, which also
        names the reader of each fault, so damage to the source is named at the
        source and not at the first workspace that copied it. Under `hardlink`
        this also shows an edit that wrote through a link."""
        if params.start_method == "git_worktree":
            _verify_objects(check, self._objects, stage)
        elif params.start_method == "untar":
            verify_archives(
                ctx.check(stage, unit="archives"),
                [f"{_run_dir(ctx)}/source.tar"],
                self._manifest,
                where=stage,
            )
        else:
            verify_tree(check, self._root, self._manifest, where=stage)

    def _verify_startup(
        self, ctx: RunContext, params: AgentSessionParams, stage: str
    ) -> None:
        """Judge what the starts of this rank's agents made in startup phase
        `stage` against the tree manifest, before any steady edit can replace a
        file, with one check of wrong data in `stage`. The runner calls it once
        every node has read the phase's closing counters (`ctx.defer_next`), so
        neither those counters nor steady's window hold its reads. Under
        `private` and `dir` the setup rank first judges the source, as
        `_verify_source` does, so damage to the source that keeps each file's
        length is named at the source, and then each agent's workspace files, as
        `_verify_workspace` does. Under `tree` and `file` rank 0 judges each
        group's shared tree once. A storage error of a read leaves that file
        unjudged (`_check`), and each judgment also runs after an earlier one
        raised, as `errors.call_each` says."""
        check = ctx.check(stage)
        judgments: list[Callable[[], object]] = []
        if params.share in ("private", "dir"):
            if ctx.rank.rank == params.setup_rank:
                judgments.append(
                    partial(self._verify_source, ctx, params, check, stage)
                )
            agents = _agent_ids(ctx, params)
        elif ctx.rank.rank == 0:
            total = ctx.rank.world_size * params.agents_per_rank
            agents = range(0, total, params.share_group or total)
        else:
            return
        for g in agents:
            reads = self._workspace_reads(params, g, [])
            judgments.append(partial(self._verify_workspace, reads, check, stage))
        call_each(judgments)

    def _verify_episode(
        self,
        ctx: RunContext,
        params: AgentSessionParams,
        episode: int,
        stage: str,
        check: Check,
    ) -> None:
        """Judge each agent's workspace of this rank against the steps it ran in
        `episode`, alone, since each startup makes the workspace afresh, with
        `check`, the rank's check of wrong data in `stage`, the phase whose end it
        follows, which also names the reader of each fault it meets, each
        workspace also after an earlier one's judgment raised, as
        `errors.call_each` says."""
        first = episode * params.iterations
        judgments: list[Callable[[], object]] = []
        for g, counts in zip(_agent_ids(ctx, params), self._steps, strict=True):
            steps = range(first, first + counts[episode])
            plans = [_plan(params, g, s) for s in steps]
            reads = self._workspace_reads(params, g, plans)
            judgments.append(partial(self._verify_workspace, reads, check, stage))
        call_each(judgments)

    def _verify_agents(
        self, ctx: VerifyContext, params: AgentSessionParams, check: Check
    ) -> None:
        """Replay every agent's steps against its own files, each forked agent in
        its own process and at most one per allowed CPU at once, each agent's
        judgments recorded where it makes them, an agent of this process with
        `check`, the rank's check of wrong data in `verify`, and keep the verify
        raw doc. Then raise for each agent that died before it answered and each
        error that an agent raised, as `_raise_failed` says."""
        start = ctx.clock.now_ns()
        window = 1
        found: list[dict[str, Any]] = []
        died: list[ScenarioError] = []
        frames: list[dict[str, Any]] = []
        try:
            if params.agents_per_rank == 1:
                found.append(self._verify_agent(ctx, params, 0, check))
            else:
                # More processes than CPUs would only queue to hash.
                window = min(params.agents_per_rank, len(self._cpu.cpus))
                frames, died = self._workers.verify(window)
                found += [f["verify"] for f in frames if f["error"] is None]
        finally:
            ctx.keep_raw(
                "verify",
                {
                    "window": window,
                    "agent_verify_ns": [doc["verify_ns"] for doc in found],
                    "agent_pss_kib": [doc["pss_kib"] for doc in found],
                    "coordinator": {
                        "verify_ns": ctx.clock.now_ns() - start,
                        "pss_kib": _pss_kib(),
                    },
                },
            )
        _raise_failed(died, frames)

    def _verify_agent(
        self, ctx: VerifyContext, params: AgentSessionParams, k: int, check: Check
    ) -> dict[str, Any]:
        """Replay the steps that agent k of this rank ran against its notes and,
        under `private` and `dir`, against its workspace files, or with `cleanup`,
        whose `_verify_episode` checked the workspace of each episode before its
        cleanup, check that its workspace is gone unless `cleanup_errors=count`,
        and with `commit` count its branch's commits, with checks of wrong data in
        `verify` whose units are files, workspaces, and branches, the files with
        `check`, this process's check of files there, in that order, each also
        after an earlier one raised, as `errors.call_each` says. A read that raises
        counts as skipped with every file read after it, the notes included, and
        so do a raised listing of a removed workspace and a raised count of
        commits, each in its own unit (`Check.planned`). Return `verify_ns`, the
        time it took, and `pss_kib`, this process's `_pss_kib` after it."""
        start = ctx.clock.now_ns()
        g = _agent_ids(ctx, params)[k]
        steps = _step_ids(params, self._steps[k])
        plans = [_plan(params, g, s) for s in steps]
        reads: list[tuple[str, str]] = []
        judgments: list[Callable[[], object]] = []
        if params.cleanup:
            # A counted cleanup may leave the workspace, which its raw doc reports.
            if params.cleanup_errors == "fail":
                workspaces = ctx.check("verify", unit="workspaces")
                judgments.append(partial(self._verify_removed, g, workspaces))
        elif params.share in ("private", "dir"):
            reads = self._workspace_reads(params, g, plans)

        def files() -> None:
            with check.planned(len(reads) + 1):
                self._verify_workspace(reads, check, "verify")
                self._verify_notes(params, g, steps, plans, check)

        judgments.append(files)
        if params.commit:
            judgments.append(
                lambda: self._verify_commits(
                    g, len(plans), ctx.check("verify", unit="branches")
                )
            )
        call_each(judgments)
        return {"verify_ns": ctx.clock.now_ns() - start, "pss_kib": _pss_kib()}

    def _verify_removed(self, g: int, check: Check) -> None:
        """Judge with `check` that agent g's workspace is gone after cleanup: one
        that is left, also when its listing returned an entry before a storage
        error, is wrong data, and a storage error other than ENOENT of its listing
        that returned no entry leaves it unjudged."""
        ws = f"{self._roots.workspace}/rank{g}/ws"
        with check.planned(1):
            names, fault = listed_names(ws)
        if fault is not None and not missing(fault) and not names:
            check.read(fault, _holds, "verify")
            return
        if fault is not None and not missing(fault):
            check.met(fault, "verify")

        def left(entries: list[str]) -> str | None:
            if fault is not None and not entries:
                return None
            first = min(entries, default="no entry")
            return f"{ws} is left after cleanup, holding {first}"

        check.read(names, left)

    def _workspace_reads(
        self, params: AgentSessionParams, g: int, plans: Sequence[_Step]
    ) -> list[tuple[str, str]]:
        """Return the path and the blake2b of each file of agent g that
        `_verify_workspace` judges against the manifest with the edits of
        `plans`, in the order it reads them."""
        edited = {k: j for step in plans for k, j in step.edits}
        step = _payload_step(self._manifest.files)
        ws, _, scratch = self._roots
        view = self._view(params, ws, g)
        edit_view = self._view(params, scratch or ws, g)
        reads: list[tuple[str, str]] = []
        for k, f in enumerate(self._manifest.files):
            want = f.blake2b
            if k in edited:
                edit = _edit_digest(params, edited[k], f.size, step)
                if scratch is not None:
                    reads.append((edit_view[k], edit))
                else:
                    want = edit
            reads.append((view[k], want))
        return reads

    def _verify_workspace(
        self, reads: Sequence[tuple[str, str]], check: Check, where: str
    ) -> None:
        """Judge each file of `reads`, as `_workspace_reads` gives them, with
        `check` read at `where` as `_check` says. A read that raises counts as
        skipped with every file read after it (`Check.planned`)."""
        with check.planned(len(reads)):
            for path, want in reads:
                self._check(path, want, check, where)

    def _verify_notes(
        self,
        params: AgentSessionParams,
        g: int,
        steps: Sequence[int],
        plans: Sequence[_Step],
        check: Check,
    ) -> None:
        """Judge with `check` whether agent g's notes are those of `plans`: a notes
        file that is missing, has another size, or holds another note is wrong
        data, and a storage error other than ENOENT of its `open` leaves
        it unjudged, unless the notes it read before the error could start no
        whole notes file, which is wrong data. A close that fails after the read
        counts as a fault, and the notes it read are still judged."""
        notes = self._notes(g)
        got, shut = read_whole_and_close(notes)
        check.met(shut, "verify")
        size, written = params.note_size, b"".join(step.note for step in plans)
        if isinstance(got, Fault) and not missing(got):
            # The notes a failed read got before it differ only when no whole
            # notes file could start with them.
            if written.startswith(read_before(got)):
                check.read(got, _holds, "verify")
            else:
                check.met(got, "verify")
                check.read(
                    got.text, lambda text: f"{notes} has another note before {text}"
                )
            return

        def judge(data: bytes | None) -> str | None:
            if data is None:
                return f"{notes} is missing, not {len(plans)} notes of {size}"
            if len(data) != len(plans) * size:
                return (
                    f"{notes} holds {len(data)} bytes, not {len(plans)} notes of {size}"
                )
            for i, (s, step) in enumerate(zip(steps, plans, strict=True)):
                if data[i * size : (i + 1) * size] != step.note:
                    return f"{notes} has another note than step {s} wrote"
            return None

        check.read(None if isinstance(got, Fault) else got, judge)

    def _verify_commits(self, g: int, n: int, check: Check) -> None:
        """Judge with `check` whether agent g's branch is `n` commits past base."""
        # The repo, since cleanup removes the worktree but not its branch.
        repo = f"{self._roots.workspace}/repo.git"
        with check.planned(1):
            branch = f"agent-r{g}"
            count = int(run_git(f"--git-dir={repo}", "rev-list", "--count", branch))

        def judge(got: int) -> str | None:
            if got != n + 1:
                return f"{repo} branch agent-r{g} has {got} commits, not {n + 1}"
            return None

        check.read(count, judge)

    def _verify_probe_files(
        self, ctx: VerifyContext, params: AgentSessionParams, stage: str, check: Check
    ) -> None:
        """Judge the files that the `append` and `edit` probes left, by replaying
        the probe plans, with `check`, the rank's check of wrong data in `stage`.
        Under `private` and `dir` each agent of this rank owns one append file and
        one edit file in each directory it probes: the append file must hold the
        records of the agent's ops there in op order, and the edit file the record
        of the last of them. Under `tree` and `file` the agents of a group share
        each directory's files, so rank 0 checks that each edit file holds one
        whole record that an op wrote there, and `_check_appends` judges the
        append files. A file that is missing is wrong data, a storage error of any
        other read leaves its file unjudged unless the bytes the read returned
        before it are not the start of what the file must hold, which is wrong data
        beside the error, and a close that fails counts as a fault beside the file
        it judged, each in words that start with `stage`. A read that raises counts
        as skipped with every file read after it (`Check.planned`)."""
        probed = [cls for cls in ("append", "edit") if cls in params.probes]
        shared = params.share in ("tree", "file")
        if not probed or (shared and (ctx.rank.rank != 0 or "edit" not in probed)):
            return

        def prefix(path: str, expected: Collection[bytes], held: bytes) -> str | None:
            if any(record.startswith(held) for record in expected):
                return None
            return (
                f"{path} holds {len(held)} bytes that are not the start of "
                "what probe ops wrote there"
            )

        files: dict[
            str,
            tuple[Callable[[bytes | None], str | None], Collection[bytes]],
        ] = {}
        if shared:
            wrote: dict[str, set[bytes]] = {}
            for g in range(ctx.rank.world_size * params.agents_per_rank):
                plan = self._probe_plan(ctx, params, g)
                for (_, d), record in zip(plan.targets, plan.records, strict=True):
                    wrote.setdefault(f"{d}/.p-edit", set()).add(b"".join(record))
            for path, records in wrote.items():
                files[path] = (partial(_shared_edit_words, path, records), records)
        else:
            mine = zip(_agent_ids(ctx, params), self._probe_plans, strict=True)
            for g, plan in mine:
                ops: dict[str, list[int]] = {}
                for i, (_, d) in enumerate(plan.targets):
                    ops.setdefault(d, []).append(i)
                for d, ids in ops.items():
                    sent = [b"".join(plan.records[i]) for i in ids]
                    if "append" in probed:
                        path = f"{d}/.p-append-a{g:05d}"
                        files[path] = (
                            partial(_append_words, path, ids, sent),
                            (b"".join(sent),),
                        )
                    if "edit" in probed:
                        path = f"{d}/.p-edit-a{g:05d}"
                        files[path] = (
                            partial(_edit_words, path, ids[-1], sent[-1]),
                            (sent[-1],),
                        )
        with check.planned(len(files)):
            for path, (judge, expected) in files.items():
                got, shut = read_whole_and_close(path)
                check.met(shut, stage)
                check.read(
                    None if missing(got) else got,
                    judge,
                    stage,
                    prefix=partial(prefix, path, expected),
                )

    def _check_shared(
        self,
        ctx: VerifyContext,
        params: AgentSessionParams,
        steps: Sequence[Sequence[int]],
        check: Check,
    ) -> None:
        """Judge on rank 0 each file of the shared trees as an event of
        `atomic_replace`, or `inplace_atomic` under `edit_mode=inplace`, with a
        check of `verify` made with `held_open` whose unit is shared files, since
        the rank's check of wrong data counts the files of `verify` that other
        judgments read, such as the agent's notes, where `steps` holds the steady
        steps per episode of every agent by g. It replays every agent's edits
        without storage, so file k of group j may hold the manifest's version or
        any payload an agent of group j wrote to k, and it reads each shared file
        once. A missing file is a violation, named by its path, since no tree name
        is ever removed. A present file with another digest is a violation too,
        unless the state that every deferred close left rules it out. Then `check`,
        the rank's check of wrong data, judges the file in the same read
        (`Check.read` with `also`) instead. A phase closes its deferred fds before
        its closing barrier, and verify runs only after every phase passed, so every
        edit wrote and closed its file before this read. When each edit closes its
        temp file before its rename (`_renames_whole_files`), the held-open race can
        leave only a missing name, so a file of no version is wrong data on every
        mount. Where the mounts promise `close_to_open`, this read sees what every
        close left, so a renamed file of no version is wrong data under
        `durability=none` too. Each in-place edit opens its file with `O_TRUNC` and
        writes its payload, cut at the manifest size, whole from offset 0
        (`_edit_inplace`). No write ends past the manifest size, and the writer of
        the last truncate then writes the whole size, so the file ends at its
        manifest size. Where the mounts promise `close_to_open`, an in-place file of
        another size is wrong data. An in-place file of the manifest size that holds
        no version stays a violation, since the writes of two edits can interleave.
        Where `close_to_open` is not promised, as on mount class `other` or on `nfs`
        with `nocto`, this read may see cached data, so those files stay violations.
        A storage error of a read other than an open's ENOENT leaves the file
        unjudged, and a close that fails after a read counts as a fault beside the
        file it judges. A read that raises counts as skipped with every shared file
        read after it (`Check.planned`)."""
        files, size = self._manifest.files, params.share_group or len(steps)
        groups = range(0, len(steps), size)
        wants = _replayed_digests(params, files, steps, size)
        final = "close_to_open" in ctx.promises
        inplace = params.edit_mode == "inplace"
        rule: _FinalRule | None
        if inplace:
            rule = "size" if final else None
        else:
            rule = "version" if final or _renames_whole_files(params) else None
        prop: Property = "inplace_atomic" if inplace else "atomic_replace"
        # Agents on one node read and replace the same files, and the Linux NFS
        # client renames a target it holds open aside first, so other clients find
        # the name missing for a moment (docs/posix-semantics.md).
        atomic = ctx.check("verify", prop, held_open=True, unit="shared files")
        with atomic.planned(sum(len(group) for group in wants)):
            for first, group in zip(groups, wants, strict=True):
                view = self._view(params, self._roots.workspace, first)
                for path, want, file in zip(view, group, files, strict=True):
                    got, shut = _read_shared_file(path)
                    atomic.met(shut, "verify")
                    judge = partial(_version_words, path, want, file.size, rule)
                    wrong = partial(_final_words, path, want, file.size, rule)
                    also = [] if rule is None else [(check, got, wrong)]
                    atomic.read(got, judge, "verify", also=also)

    def _check_appends(self, ctx: VerifyContext, params: AgentSessionParams) -> None:
        """Judge on rank 0 the records of the shared append files of the `append`
        probe phase under `tree` and `file` with a check of `append_atomic` in
        `verify` whose events are records.

        It replays every agent's picks to count the records sent to each file,
        then reads each file once in `note_size` chunks and compares the two as
        multisets. Each sent record that the file holds fewer or more times than
        it was sent is a violation. A file whose records are each held as sent
        but which holds a chunk of no record, or a size that is not a multiple of
        `note_size`, counts one, so the violations never exceed the records
        judged. A read that fails after some records judges the whole records it
        got by the same rule, but only for a sent record held more times than
        sent or a record no rank sent, and a file it proves nothing of leaves each
        of its records unread under the read's fault. A storage error after a
        read that proved a violation, and a close that fails after a read, count
        as faults. Each violation is named by the file's path. A read that raises
        counts the records of its file and of every file read after it as skipped
        (`Check.planned`)."""
        size, agents = params.note_size, ctx.rank.world_size * params.agents_per_rank
        sent: dict[str, Counter[bytes]] = {}
        for g in range(agents):
            plan = self._probe_plan(ctx, params, g)
            for (_, d), (stamp, tail) in zip(plan.targets, plan.records, strict=True):
                digest = blake2b(stamp)
                digest.update(tail)
                sent.setdefault(f"{d}/.p-append", Counter())[digest.digest()] += 1
        check = ctx.check("verify", "append_atomic", unit="records")
        with check.planned(sum(want.total() for want in sent.values())):
            for path, want in sent.items():
                read, shut = read_whole_and_close(path)
                check.met(shut, "verify")
                data = read_before(read) if isinstance(read, Fault) else read
                whole = len(data) // size * size
                got = Counter(
                    blake2b(data[s : s + size]).digest() for s in range(0, whole, size)
                )
                if isinstance(read, Fault) and not missing(read):
                    # The whole records a failed read got before it prove only a sent
                    # record held more times than sent and a record no rank sent, by
                    # the same rule, since the rest of the file is unread, never
                    # missing. A file they prove nothing of leaves its records
                    # unread.
                    broken = sum(n for r, n in want.items() if got[r] > n)
                    bad = broken or int(any(r not in want for r in got))
                    if not bad:
                        check.read(read, _holds, "verify")
                        check.skip(want.total() - 1)
                        continue
                    check.met(read, "verify")
                else:
                    broken = sum(
                        n if got[r] > n else n - got[r] for r, n in want.items()
                    )
                    stray = (got - want).total() > 0 or len(data) != whole
                    bad = broken or int(stray)
                _count_reads(check, want.total() - bad, [(bad, path)])

    def _fork_agents(self, ctx: RunContext, params: AgentSessionParams) -> None:
        """Fork one process per agent of this rank, agent k getting ready with
        `_ready_agent`, then running its share of each phase, and in verify
        replaying its own steps with `_verify_agent`, and wait until each is ready.
        Each agent plans its own steps, so the agents of a rank plan at once."""

        def init(k: int) -> dict[str, Any]:
            self._k = k
            return self._ready_agent(ctx, params, k)

        body = partial(self._agent_phase, ctx, params)

        def report() -> dict[str, Any]:
            ran, kind = self._ran, self._count_phase
            doc: dict[str, Any] = {
                "gaps": None if ran is None else _ran_gaps(self._steady_plan, *ran)
            }
            counts = self._take_counts(params, kind, self._k)
            if kind is not None:
                doc["counts"] = counts
            return doc

        def verify() -> dict[str, Any]:
            return self._verify_agent(ctx, params, self._k, ctx.check("verify"))

        self._workers.start(ctx, self.phases(params), init, body, report, verify)

    def _ready_agent(
        self, ctx: RunContext, params: AgentSessionParams, k: int
    ) -> dict[str, Any]:
        """Plan the steady steps of agent k, which this process runs, and prefault
        its `TreeCheck`, and return `plan_ns`, the time the plan took,
        `plan_bytes`, its `nbytes`, and `pss_kib`, this process's `_pss_kib`
        then."""
        start = ctx.clock.now_ns()
        env = self._envs[k]
        self._steady_plan = _compact_plan(params, env.g, len(env.memory_names))
        plan_ns = ctx.clock.now_ns() - start
        if (check := self._envs[k].check) is not None:
            check.prefault()
        return {
            "plan_ns": plan_ns,
            "plan_bytes": self._steady_plan.nbytes,
            "pss_kib": _pss_kib(),
        }

    def _agent_phase(
        self,
        ctx: RunContext,
        params: AgentSessionParams,
        phase: PhaseSpec,
        rec: Recorder,
    ) -> dict[str, Any]:
        """Run this agent process's share of `phase` and return what the rank reads
        beside its spans: `steps`, the steady steps the agent has run in each
        episode so far; `lags_ns`, the phase's step lags, probe go misses, or
        workspace start lags in ns; `ends_ns`, each due probe op's end minus its
        due time; `parts`, the phase's step part sums; `cpu`, the agent's CPU over
        a steady phase, None in other phases; `think_ns`, the agent's pause time
        over a steady phase; `child`, the git children of the agent's ops, None
        when it ran none; `startup`, the bytes its startup moved and offloaded, None
        in other phases and under `git_worktree`; `counts`, its `_counts`; and
        what `_await_release` returned, whose `start_lag_ns` the worker takes as
        its phase's start lag. If this phase raises, its END report carries the
        counts instead."""
        k = self._k
        kind, episode = _wave(phase.name)
        self._ran, self._count_phase = None, kind
        released = _await_release(ctx, params, phase, rec.t0_ns, len(self._cpu.cpus))
        run = self._run_agent(phase, ctx, params, rec, k)
        if kind == "steady":
            self._steps[k].append(run.ops)
            self._ran = (episode * params.iterations, run.ops)
        extra = {
            "steps": self._steps[k],
            "lags_ns": run.lags,
            "ends_ns": run.ends,
            "parts": run.parts,
            "cpu": run.cpu,
            "think_ns": run.think,
            "child": None if run.child is None else run.child.model_dump(),
            "startup": run.start,
            "counts": self._counts(params, kind, k),
            **released,
        }
        self._count_phase = None
        return extra

    def _start(
        self,
        ctx: RunContext,
        params: AgentSessionParams,
        ws: str,
        view: Sequence[str],
        buf: AlignedBuffer,
        episode: int,
        children: ChildTally,
    ) -> list[int] | None:
        """Make an agent's copy of the shared source with `start_method` for
        `episode`: the tree `ws` under `private`, and each file of `view`, its
        tagged names, under `dir`, counting a git child in `children`. Under
        `tree` and `file` setup made the one tree.

        Return the payload bytes the copy's own reads and writes moved and the
        bytes it asked the kernel or server to copy, from what its calls return,
        or None under `git_worktree`, whose IO is git's."""
        run_dir, method = _run_dir(ctx), params.start_method
        if params.share in ("tree", "file"):
            return [0, 0]
        if method == "untar":
            archive = f"{run_dir}/source.tar"
            written = extract_archive(archive, ws, params.durability, ctx.defer_close)
            return [2 * written, 0]
        if method == "git_worktree":
            if episode > 0:
                # The last cleanup removed the worktree but not its admin dir under
                # `repo.git/worktrees`, so its gitfile registers it again.
                os.mkdir(ws)
                gitfile = f"{ws}/.git"
                fd = open_for(gitfile, "w", IoMode.BUFFERED)
                with closing_on_error(fd):
                    write_full(fd, memoryview(self._gitfiles[ws].encode()))
                close_named(fd, gitfile)
            if episode > 0 and params.commit:
                checkout: tuple[str, ...] = ("read-tree", "--reset", "-u", "main")
            else:
                # The same `reset --hard` that `git worktree add` checks out with.
                checkout = ("reset", "--hard", "--quiet")
            run_git("-C", ws, *checkout, tally=children)
            return None
        if params.share == "dir":
            copied = 0
            for f, dst in zip(self._manifest.files, view, strict=True):
                src, durability = f"{self._root}/{f.path}", params.durability
                copied += place_file(src, dst, method, buf, durability, ctx.defer_close)
        else:
            copied = copy_tree(
                self._root, ws, method, params.durability, ctx.defer_close
            )
        # `copy` reads each byte and writes it. `copy_file_range` and `reflink`
        # ask the kernel or server to copy, and `hardlink` copies 0 bytes.
        return [2 * copied, 0] if method == "copy" else [0, copied]

    @staticmethod
    def _check(path: str, want: str, check: Check, where: str) -> None:
        """Judge with `check` whether `path` is missing or its blake2b is not
        `want`, read at `where`, which names the reader of a fault. A storage
        error of its `open` or read shows no content, so it leaves the file
        unjudged. A close that fails after the read counts as a fault, and the
        file is still judged."""
        got, shut = _digest(path)
        check.met(shut, where)
        check.read(got, partial(_file_words, path, want), where)

    def _view(self, params: AgentSessionParams, root: str, g: int) -> list[str]:
        """The `share_path` under `root` of each tree file, in manifest order, as
        agent g sees it."""
        share, group = params.share, params.share_group
        return [share_path(root, share, group, g, f.path) for f in self._manifest.files]

    def _probe_plan(
        self, ctx: VerifyContext, params: AgentSessionParams, g: int
    ) -> _ProbePlan:
        """Return where agent g's probe ops act, and its `_probe_records`.

        Under `probe_root=workspace` op i acts on the owner's view of its picked
        file from `probe_picks`, `share_path` of it, and in that file's directory,
        and `grep` scans the owner's workspace or the group's shared tree. Under
        `probe_root=memory` every op acts in `<memory root>/notes` on agent g's notes
        file, agent 0's under `file`, and `grep` scans that directory.
        """
        records = _probe_records(params, g)
        if params.probe_root == "memory":
            d = f"{self._roots.memory}/notes"
            f = f"{d}/r{0 if params.share == 'file' else g:05d}.log"
            return _ProbePlan(d, [(f, d)] * params.probe_ops, records)
        agents = ctx.rank.world_size * params.agents_per_rank
        per_node = ctx.rank.local_world_size * params.agents_per_rank
        picks = probe_picks(params, g, agents, per_node)
        ws, files = self._roots.workspace, self._manifest.files
        share, group = params.share, params.share_group
        targets = []
        for owner, index in picks:
            f = share_path(ws, share, group, owner, files[index].path)
            targets.append((f, os.path.dirname(f)))
        owner = picks[0][0]
        if share == "private":
            return _ProbePlan(f"{ws}/rank{owner}/ws", targets, records)
        return _ProbePlan(_shared_ws(ws, group, owner), targets, records)

    def _notes(self, g: int) -> str:
        return f"{self._roots.memory}/notes/r{g:05d}.log"
