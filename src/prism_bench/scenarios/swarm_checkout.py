# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`swarm.checkout`, git worktrees that experimenters fork, commit, and remove on
one hub while readers on other nodes read the commits, judged with the `coord`
promise table."""

from __future__ import annotations

import errno
import fcntl
import io
import os
import random
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from functools import partial
from pathlib import Path
from typing import Annotated, Any, ClassVar, NamedTuple, TypeVar

from pydantic import Field, NonNegativeInt, PositiveInt

from prism_bench.clock import Clock
from prism_bench.errors import ErrorKind, ScenarioError, call_each, noted
from prism_bench.hostfiles import host_listing
from prism_bench.measure import OpHandle, Recorder, SpanKind
from prism_bench.record import Leftovers, PhaseHazards, WorkloadInfo
from prism_bench.scenarios.base import (
    ByteCount,
    Check,
    Json,
    JudgeContext,
    PhaseSpec,
    PropertyCheck,
    Requirement,
    RunContext,
    VerifyContext,
    op_range,
    reserve_fds,
)
from prism_bench.scenarios.child import ChildFailed, only_lines
from prism_bench.scenarios.coord import (
    FdLock,
    Pairing,
    WaitTally,
    check_shared_mounts,
    check_world,
    cross_readers,
    lock_wait,
    nodes_error,
)
from prism_bench.scenarios.swarm import assign_attempts, stonewall_ns
from prism_bench.scenarios.workflow import (
    GIT_AUTHOR,
    TreeShape,
    build_tree,
    commit_tree,
    run_git,
    tree_sizes,
)
from prism_bench.storage.buffers import seeded_bytes
from prism_bench.storage.cache import CachePolicy, Durability, IoMode
from prism_bench.storage.faults import (
    Fault,
    FaultTally,
    HeldFd,
    classify,
    close_all,
    missing,
    read_before,
    read_whole_and_close,
    rmtree_failure,
)
from prism_bench.storage.posix import (
    IoError,
    apply_durability,
    closing_on_error,
    raise_walk_error,
    write_full,
)
from prism_bench.units import PositiveSeconds

# The fault keys of a reader's read: a committed file it finds missing, which
# breaks `close_to_open`, and an ESTALE of its open or read, which is only
# counted. No close shows what the check judges, so a failed close always fails
# the run.
_MISSING = frozenset({"open ENOENT"})
_ESTALE = frozenset({"open ESTALE", "read ESTALE"})
# A whole git object id: 40 hex digits of SHA-1, or 64 of SHA-256 (git-init(1),
# --object-format).
_OID = re.compile(rb"[0-9a-f]{40}(?:[0-9a-f]{24})?")
# The first line of an object's answer in `git cat-file --batch`, `<oid> SP <type>
# SP <size> LF` (git-cat-file(1), BATCH OUTPUT), with the type of one of git's four
# kinds of object (gitglossary(7), object type) and a size in decimal, which a
# 64-bit count writes in at most 20 digits, with no leading zero.
_HEADER = re.compile(
    _OID.pattern + rb" (?:blob|tree|commit|tag) (?:0|[1-9][0-9]{0,19})"
)
# The name of an experiment's branch, as `_experiment` makes it.
_BRANCH = re.compile(rb"exp/r[0-9]+-[0-9]+")
# The line that `git fsck` writes for each object it finds missing (measured on git
# 2.53).
_FSCK_MISSING = re.compile(rb"missing (?:blob|tree|commit|tag) " + _OID.pattern)


def read_defect(where: str, recorded: str, seen: str, short: str | None) -> str | None:
    """Return what breaks `close_to_open` in one read of `swarm.checkout`, named
    `where`, such as `reader r2 read 0`, from `recorded`, the recorded tip of the
    branch read, `seen`, the tip the reader saw, and `short`, the path of the
    first committed file that did not read whole with its content, or None: `<where>
    saw tip <seen>, recorded <recorded>` when the tips differ, else `<where> of
    <recorded>: <short> is short or wrong`, or None when neither."""
    if seen != recorded:
        return f"{where} saw tip {seen}, recorded {recorded}"
    if short is not None:
        return f"{where} of {recorded}: {short} is short or wrong"
    return None


def remove_leftovers(
    fallbacks: Sequence[int],
    retries: Sequence[int],
    samples: Sequence[Sequence[Mapping[str, Any]]],
) -> Leftovers:
    """Return the `leftovers` of phase `remove` from each rank's fallbacks, rmtree
    retries, and sampled leftovers, in rank order: the sums, the `.nfs*` names
    among the samples as `silly_renamed`, and the first sample as `witness`."""
    found = [(r, e) for r, got in enumerate(samples) for e in got]
    witness = None
    if found:
        r, first = found[0]
        witness = f"r{r} {first['path']} left after git worktree remove"
    return Leftovers(
        fallbacks=sum(fallbacks),
        retries=sum(retries),
        silly_renamed=sum(e["silly_rename"] for _, e in found),
        enotempty=0,
        witness=witness,
    )


def _starts(want: bytes, chunks: list[bytes]) -> bool:
    """Return whether `chunks`, read in order from the start of a file, start
    `want`, comparing each at its offset, so no chunk is copied."""
    at = 0
    for chunk in chunks:
        if not want.startswith(chunk, at):
            return False
        at += len(chunk)
    return True


class _Attempt:
    """One read of a committed file: `chunks`, the bytes it got, which a read
    that raises leaves in place, and `got`, what `read_whole_and_close`
    returned, or None until it returns."""

    __slots__ = ("chunks", "got")

    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.got: tuple[bytes | Fault, Fault | None] | None = None

    def differs(self, want: bytes) -> bool:
        """Return whether this read got bytes other than `want`, its file's
        seeded bytes, or, when it failed or raised, bytes that do not start
        `want`."""
        if self.got is None:
            return not _starts(want, self.chunks)
        got = self.got[0]
        if isinstance(got, bytes):
            return got != want
        return not want.startswith(read_before(got))


class _File:
    """The reads of one committed file in one read of its experiment, made before
    it reads: `first`, and `again`, which the reader fills only when
    `read_again` is true."""

    __slots__ = ("again", "first")

    def __init__(self) -> None:
        self.first = _Attempt()
        self.again = _Attempt()

    def read_again(self) -> bool:
        """Return whether the reader reads this file again, which it does when
        its first read returned a `Fault` other than an open's ENOENT."""
        got = self.first.got
        return got is not None and isinstance(got[0], Fault) and not missing(got[0])

    def short_or_wrong(self, want: bytes) -> bool:
        """Return whether either read of this file shows other bytes than `want`,
        its seeded bytes (`_Attempt.differs`)."""
        return self.first.differs(want) or self.again.differs(want)

    def faults(self) -> list[Fault]:
        """Return the storage errors that this file's reads returned: when
        `read_again` is true, the first read's error and close, then the close
        and error of the read again once it returned, and else its close and
        then its error."""
        if self.first.got is None:
            return []
        got, shut = self.first.got
        if not self.read_again():
            return [f for f in (shut, got) if isinstance(f, Fault)]
        found = [got, shut]
        if self.again.got is not None:
            found += [self.again.got[1], self.again.got[0]]
        return [f for f in found if isinstance(f, Fault)]


class _Read(NamedTuple):
    """One read of a committed experiment: the recorded tip of its branch, the tip
    the reader saw or None when it could not tell the tip, the experimenter and
    experiment number, and the reads of each committed file, in file order."""

    recorded: str
    seen: str | None
    experimenter: int
    n: int
    files: list[_File]


def _experiment(rank: int, n: int) -> str:
    """Return the name of experiment n of `rank`, which is both its branch and its
    worktree's path under the workdir."""
    return f"exp/r{rank}-{n}"


_REMOVE_RETRIES = 5
# The errors of the fallback deletion that a lazy delete, a silly rename, or a
# concurrent removal explain: an entry already gone (ENOENT), a directory that
# still lists one (ENOTEMPTY), and a silly-renamed file that a process holds open,
# which the Linux NFS client refuses to delete again (EBUSY, nfs_sillyrename in
# fs/nfs/unlink.c).
_GONE = frozenset({errno.ENOENT, errno.ENOTEMPTY, errno.EBUSY})
_SAMPLES = 10
_PROC = "/proc"
"""Process table read by `_holders`, which tests replace with crafted entries."""
_Sample = TypeVar("_Sample")


# The two add failures that only another git running at the same time explains,
# so a lock that does not exclude: its lock file (unable_to_lock_message in git's
# lockfile.c), or the admin directory of a worktree it is still creating, which
# this add reads while listing worktrees (measured with 8 unlocked processes on
# git 2.52 and 2.53: `failed to read <hub>/worktrees/r7-0/commondir: Success`).
def _competition_lines(branch: str) -> re.Pattern[str]:
    """Return the pattern that each stderr line of an add of `branch` matches whole
    when the add failed only on another git's work: the lock line, with a ref
    lock's `cannot lock ref` prefix (refs/files-backend.c), the empty line and the
    advice after it, five lines in git 2.52 and 2.53 and one line in git 2.56.1,
    which names the holder's pid when it wrote one under core.lockfilePid, and the
    line about another worktree's half-made admin entry."""
    advice = (
        "Another git process seems to be running in this repository, e.g.",
        "an editor opened by 'git commit'. Please make sure all processes",
        "are terminated then try again. If it still fails, a git process",
        "may have crashed in this repository earlier:",
        "remove the file manually to continue.",
        (
            "Another git process seems to be running in this repository, "
            "or the lock file may be stale"
        ),
    )
    # git words an empty commondir that it read as 0 bytes with the errno that earlier
    # calls left (get_common_dir_noenv in git's setup.c): 0, which git's ref reads leave
    # on return (read_ref_internal in git's refs/files-backend.c), or the ENOENT of
    # an entry listed before it that another add made but has not yet written a gitdir
    # in (measured on git 2.53). glibc words errno 0 `Success` and musl `No error
    # information` (src/errno/__strerror.h in musl). Every git child runs with LC_ALL=C
    # (GIT_ENV), so the words are English under any locale of the caller.
    own = re.escape(branch.rpartition("/")[2])
    return re.compile(
        "|".join(
            (
                (
                    r"fatal: (?:cannot lock ref '[^']*': )?"
                    r"Unable to create '.*\.lock': File exists\."
                ),
                "",
                *map(re.escape, advice),
                (
                    r"Lock may be held by process \d+; if no git process is running, "
                    r"the lock file may be stale \(PIDs can be reused\)"
                ),
                (
                    r"Lock was held by process \d+, which is no longer running; "
                    r"the lock file appears to be stale"
                ),
                (
                    rf"fatal: failed to read .*/repo\.git/worktrees/(?!{own}/)"
                    r"[^/]+/commondir: (?:Success|No error information|"
                    r"No such file or directory)"
                ),
            )
        )
    )


def _unknown_revision(branch: str) -> re.Pattern[str]:
    """Return the pattern that each of the three stderr lines git prints for the
    unknown branch `branch` matches whole (die_verify_filename in git's setup.c,
    the same in git 2.52, 2.53, and 2.56.1)."""
    lines = (
        (
            f"fatal: ambiguous argument '{branch}': unknown "
            "revision or path not in the working tree."
        ),
        "Use '--' to separate paths from revisions, like this:",
        "'git <command> [<revision>...] -- [<file>...]'",
    )
    return re.compile("|".join(map(re.escape, lines)))


def _keep(samples: list[_Sample], found: list[_Sample]) -> None:
    """Append the first of `found` to `samples` while it has under `_SAMPLES`."""
    samples.extend(found[: _SAMPLES - len(samples)])


def _present(paths: Sequence[str]) -> list[str]:
    """Omit paths whose stat raises FileNotFoundError. Keep a path on any other
    OSError so preparation can report the error."""
    present = []
    for path in paths:
        try:
            os.stat(path)
        except FileNotFoundError:
            continue
        except OSError:
            pass
        present.append(path)
    return present


def _leftovers(tree: str, workdir: str) -> list[dict[str, str | bool]]:
    """Return every entry still under `tree`, top-down and sorted per directory, each
    as its `path` relative to `workdir` and whether it is an NFS silly rename, a
    `.nfs*` name."""
    found: list[dict[str, str | bool]] = []
    for root, dirs, files in os.walk(tree, onerror=raise_walk_error):
        dirs.sort()
        for name in sorted(dirs + files):
            path = os.path.relpath(f"{root}/{name}", workdir)
            found.append({"path": path, "silly_rename": name.startswith(".nfs")})
    return found


def _holders(tree: str) -> list[dict[str, int | str]]:
    """Return the `pid` and `comm` of each process whose cwd or open fd is under
    `tree`, of the processes whose /proc entries this user can read."""
    real = os.path.realpath(tree)
    found: list[dict[str, int | str]] = []
    for pid in sorted(filter(str.isdigit, os.listdir(_PROC)), key=int):
        proc = f"{_PROC}/{pid}"
        links = []
        # A process that exits or belongs to another user mid-scan is skipped.
        with suppress(OSError):
            links.append(os.readlink(f"{proc}/cwd"))
            for fd in os.listdir(f"{proc}/fd"):
                with suppress(OSError):
                    links.append(os.readlink(f"{proc}/fd/{fd}"))
        if any(link == real or link.startswith(f"{real}/") for link in links):
            with suppress(OSError):
                comm = host_listing(f"{proc}/comm").strip()
                found.append({"pid": int(pid), "comm": comm})
    return found


class CheckoutParams(TreeShape):
    """The params of `swarm.checkout`. The tree params describe the seeded tree that
    rank 0 commits to the hub as `main`."""

    experiments_per_rank: PositiveInt = 4
    """Experiments each experimenter forks, commits, and removes, one op of each, a
    cap when `duration_s` is set (guess)."""
    files_per_commit: PositiveInt = 2
    """Seeded files each experiment writes under `agents/` and commits (guess)."""
    file_size: Annotated[ByteCount, Field(ge=1)] = 4096
    """Bytes in each committed file, such as `4KiB`, at least 1 (guess)."""
    readers: NonNegativeInt = 1
    """Ranks that read committed experiments, the last ones, and 0 runs no phase
    `read`. 1 and a preset's 0.25 times the experimenters are guesses. A reader's
    checks in `read` grow with the number of experimenters, so with readers the
    record's `param_scale` makes no claim for any work param."""
    placement: Pairing = "cross_node"
    """`cross_node` has a reader judge only experimenters on another node, since a
    training job on another node than the hub's reads the commit.
    `same_node` uses every reader. It is ignored when `readers` is 0."""
    duration_s: PositiveSeconds | None = 300.0
    """Seconds after which each rank starts no new op in each phase, the
    stonewall. An add or remove waiting for `hub.lock` then waits until it takes
    it, so a rank can stop long after the stonewall. Null runs every experiment."""

    def unscaled(self) -> frozenset[str]:
        if self.readers:
            return frozenset(
                {
                    "experiments_per_rank",
                    "files_per_commit",
                    "file_size",
                    "num_files",
                    "total_bytes",
                }
            )
        return frozenset()

    def tools(self) -> Mapping[str, str]:
        return {"git": "git"}

    def world_error(self, world_size: int, nodes: tuple[int, int] | None) -> str | None:
        if self.readers >= world_size:
            return (
                "swarm.checkout needs at least one experimenter, got "
                f"{world_size} ranks and {self.readers} readers; launch at least "
                f"{self.readers + 1} ranks or lower readers"
            )
        if self.readers:
            return nodes_error(self.placement, nodes, "placement")
        return None


def _commit_files(params: CheckoutParams, rank: int, n: int) -> list[bytes]:
    """Return the `files_per_commit` files that experiment n of `rank` commits, each
    `file_size` bytes of `random.Random(f"{seed}:{rank}:{n}:{j}")` for file j."""
    return [
        seeded_bytes(random.Random(f"{params.seed}:{rank}:{n}:{j}"), params.file_size)
        for j in range(params.files_per_commit)
    ]


class CheckoutScenario:
    """Fork, commit, read, and remove git worktrees of one hub.

    The last `readers` ranks read, and the others run `experiments_per_rank`
    experiments, each a branch and worktree `exp/r<r>-<n>` of the hub `repo.git`. In
    `fork` an op takes `flock` on `hub.lock`, runs `git worktree add`, and unlocks, and
    an attempt that failed on a competing add still counts. In `commit` an op writes
    `agents/l<j>` through a temporary name and a rename and runs `git add` and `git
    commit`. In `read` an op runs `git rev-parse` and reads every committed file of one
    experiment. In `remove` an op runs `git worktree remove --force` under the lock and
    deletes what git left after it. The readers' checks record `close_to_open` over the
    reads and the experimenters' checks `flock_exclusion` over the adds, and each
    experimenter reads its commits back from the hub. A promised violation, a `git
    fsck` that reports damage, a lost branch, or a committed file that is not its
    seeded bytes fails the run with `verify_mismatch` (exit 4). A reader's ESTALE is
    only counted, and a committed file it finds missing is a `close_to_open`
    violation. Any other storage error or a failed git step fails the run with
    `scenario_error` or `io_error` (exit 4), and so does an experimenter that forked
    none of its experiments, and bad roles or placement raise `context_conflict`
    (exit 2).

    See the benchmark page.
    """

    name: ClassVar[str] = "swarm.checkout"
    version: ClassVar[int] = 14
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit=(
            "one experiment's worktree add attempt, commit, check, or worktree remove"
        ),
        phase_op_unit={
            "fork": (
                "one experiment's worktree add attempt that took the hub lock, "
                "whether git added the worktree or failed on a competing add"
            )
        },
        synchronized=False,
        param_scale={
            "experiments_per_rank": "per_rank",
            "files_per_commit": "per_rank",
            "file_size": "per_rank",
            "num_files": "per_rank",
            "total_bytes": "per_rank",
        },
    )
    Params = CheckoutParams
    requires: ClassVar[frozenset[Requirement]] = frozenset({"git"})

    def __init__(self) -> None:
        self._rank = 0
        self._workdir = ""
        self._hub = ""
        self._git_dir = ""
        self._trees: list[str] = []
        self._agents: list[str] = []
        self._renames: list[list[tuple[str, str]]] = []
        self._read_paths: dict[tuple[int, int], list[Path]] = {}
        self._lock: HeldFd | None = None
        self._flock = FdLock("flock")
        # Whether the job has two or more experimenters, whose adds can overlap.
        self._rivals = False
        # The check of the running phase that counts the storage errors of the hub
        # lock's calls and of the remove fallback's deletion, and the
        # `flock_exclusion` check of the adds, once made.
        self._lock_check: Check | None = None
        self._excl: PropertyCheck | None = None
        # The words of this rank's first lock fault, for an experimenter that
        # forked nothing.
        self._lock_fault: str | None = None
        # The clock reading when the lock call of the running op returned, None
        # when its lock calls met a storage error.
        self._took: int | None = None
        self._waits = {"fork": WaitTally(), "remove": WaitTally()}
        self._adds = 0
        self._failed_add: str | None = None
        self._forked: list[int] = []
        self._committed = 0
        self._files: list[list[bytes]] = []
        self._commits: dict[str, str] = {}
        self._recorded: dict[str, str] = {}
        self._assigned: list[tuple[int, int]] = []
        self._to_read: list[tuple[int, int]] = []
        self._reads: list[_Read] = []
        self._tried = 0
        self._remove_retries = 0
        self._remove_fallbacks = 0
        self._leftovers: list[dict[str, str | bool]] = []
        self._holders: list[dict[str, int | str]] = []

    def phases(self, params: CheckoutParams) -> list[PhaseSpec]:
        names = ["fork", "commit", "read", "remove"]
        if not params.readers:
            names.remove("read")
        return [
            PhaseSpec(
                name,
                SpanKind.MEASURED,
                CachePolicy.AS_IS,
                params.experiments_per_rank,
                stonewall_ns(params.duration_s),
                ops_vary=True,
            )
            for name in names
        ]

    def setup(self, ctx: RunContext, params: CheckoutParams) -> None:
        check_world(ctx.rank, params)
        check_shared_mounts(ctx.rank, ctx.mounts, self.name)
        rank, world = ctx.rank.rank, ctx.rank.world_size
        self._rank = rank
        workdir = self._workdir = str(ctx.workdir)
        self._hub = f"{workdir}/repo.git"
        self._git_dir = f"--git-dir={self._hub}"
        experimenters = range(world - params.readers)
        readers = range(world - params.readers, world)
        self._rivals = len(experimenters) >= 2
        lws = ctx.rank.local_world_size
        if rank in readers:
            judged = [
                e
                for e in experimenters
                if cross_readers(e, readers, lws, params.placement)
            ]
            plan = assign_attempts(
                judged, params.experiments_per_rank, readers, lws, params.placement
            )
            self._assigned = plan[rank]
            self._read_paths = {
                (e, n): [
                    Path(f"{workdir}/{_experiment(e, n)}/agents/l{j}")
                    for j in range(params.files_per_commit)
                ]
                for e, n in self._assigned
            }
            ctx.read_set(
                "read", [p for paths in self._read_paths.values() for p in paths]
            )
        ctx.record_data(IoMode.BUFFERED, params.durability, params.seed)
        # One step, so every rank waits for the hub and each fails with rank 0
        # when its commit fails.
        ctx.step(partial(self._seed_hub, ctx, params))
        if rank in experimenters:
            if params.durability is Durability.NONE:
                # Each commit leaves its agent files open until the phase ends.
                reserve_fds(
                    params.experiments_per_rank * params.files_per_commit,
                    "experiments_per_rank or files_per_commit",
                )
            lock = f"{workdir}/hub.lock"
            self._lock = HeldFd(lock, os.open(lock, os.O_RDWR | os.O_CREAT, 0o644))
            experiments = range(params.experiments_per_rank)
            self._files = [_commit_files(params, rank, n) for n in experiments]
            self._trees = [f"{workdir}/{_experiment(rank, n)}" for n in experiments]
            self._agents = [f"{tree}/agents" for tree in self._trees]
            self._renames = [
                [
                    (f"{agents}/.l{j}.tmp", f"{agents}/l{j}")
                    for j in range(params.files_per_commit)
                ]
                for agents in self._agents
            ]
        for phase in self.phases(params):
            if phase.name == "fork" and self._lock is not None:
                ctx.cache_trees(phase.name, [self._hub])
                ctx.cache_files(phase.name, [self._lock.path])
            else:
                ctx.cache_trees(phase.name, [])

    def _seed_hub(self, ctx: RunContext, params: CheckoutParams) -> None:
        """On rank 0, build the seeded tree and commit it to a new hub."""
        if ctx.rank.rank:
            return
        src = str(ctx.workdir / "src")
        sizes = tree_sizes(
            params.num_files, params.total_bytes, params.size_distribution, params.seed
        )
        build_tree(src, sizes, params.files_per_dir, params.seed)
        commit_tree(src, self._hub)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: CheckoutParams, rec: Recorder
    ) -> None:
        if phase.name == "fork":
            ctx.defer_call(partial(self._name_forked_paths, ctx))
        elif phase.name == "commit":
            # Queued before the first op, so every rank takes the step of
            # `_share_commits`, a reader or an experimenter whose commit fails.
            ctx.defer_call(partial(self._share_commits, ctx, params.readers))
        if phase.name == "read":
            self._read(phase, ctx, params, rec)
        elif self._lock is None:
            return
        elif phase.name == "fork":
            self._fork(phase, ctx, rec)
        elif phase.name == "commit":
            self._commit(phase, ctx, params, rec)
        else:
            self._remove(phase, ctx, rec)

    def _name_forked_paths(self, ctx: RunContext) -> None:
        if not self._forked:
            return
        hub = self._hub
        trees = [self._trees[n] for n in self._forked]
        branches = [_experiment(self._rank, n) for n in self._forked]
        ctx.cache_trees(
            "commit",
            [
                *trees,
                *(f"{hub}/worktrees/{os.path.basename(tree)}" for tree in trees),
                f"{hub}/objects",
                *_present([f"{hub}/hooks"]),
                f"{hub}/logs",
                f"{hub}/refs/tags",
            ],
        )
        ctx.cache_files(
            "commit",
            [
                *(f"{hub}/refs/heads/{branch}" for branch in branches),
                f"{hub}/config",
                *_present([f"{hub}/info/exclude"]),
            ],
        )

    @contextmanager
    def _hub_lock(self, where: str, op: OpHandle, clock: Clock) -> Iterator[bool]:
        """Hold `flock` on the held fd of `hub.lock` through the block of `op` and
        yield True, or yield False after counting at `where` the storage error of
        the lock call, or of the `open` that replaces an fd an op dropped, as
        `_lock_met` does. A storage error of the unlock call counts there too.
        Each such error fails `op`. Either drops the fd, so the next op opens
        `hub.lock` again, and its close drops a lock that a failed unlock left
        held, and a close that fails counts there too. `_took` keeps the reading
        of `clock` when the lock call returned, for `_add_wait`."""
        assert self._lock is not None
        self._took = None
        held = self._lock
        fd = held.get()
        if isinstance(fd, Fault):
            self._lock_met(where, fd)
            op.fail(fd.errno)
            yield False
            return
        locked = self._flock.call(fd, fcntl.LOCK_EX, held.path)
        if locked is not None:
            self._lock_met(where, locked)
            op.fail(locked.errno)
            if (shut := held.drop()) is not None:
                self._lock_met(where, shut)
            yield False
            return
        self._took = clock.now_ns()
        try:
            yield True
        finally:
            unlocked = self._flock.call(fd, fcntl.LOCK_UN, held.path)
            if unlocked is not None:
                self._took = None
                self._lock_met(where, unlocked)
                op.fail(unlocked.errno)
                if (shut := held.drop()) is not None:
                    self._lock_met(where, shut)

    def _lock_met(self, where: str, fault: Fault) -> None:
        """Count `fault`, a storage error of a call on `hub.lock` met at `where`,
        by the lock check of the running phase, which fails the run, and keep the
        first one's words for `verify`."""
        assert self._lock_check is not None
        self._lock_check.met(fault, where)
        if self._lock_fault is None:
            self._lock_fault = fault.text

    def _add_wait(self, phase: str, op: OpHandle, rec: Recorder) -> None:
        """Count the wait for `hub.lock` and the hold of the ended `op` of `phase`,
        split at `_took`, unless its lock calls met a storage error."""
        if self._took is not None:
            wait, hold = self._took - op.t0_ns, op.t1_ns - self._took
            self._waits[phase].add(op.t0_ns - rec.t0_ns, wait, hold, "hub.lock")

    def _fork(self, phase: PhaseSpec, ctx: RunContext, rec: Recorder) -> None:
        rank = ctx.rank.rank
        add = (self._git_dir, "worktree", "add", "--quiet", "-b")
        if self._rivals:
            self._excl = ctx.check(phase.name, "flock_exclusion", unit="adds")
        self._lock_check = self._excl
        if self._excl is None:
            self._lock_check = ctx.check(phase.name, unit="adds")
        for n in op_range(phase.iterations, phase, ctx):
            parent = _experiment(rank, self._forked[-1]) if self._forked else "main"
            branch = _experiment(rank, n)
            failure = None
            with (
                rec.op(0) as op,
                self._hub_lock(f"r{rank} fork {branch}", op, ctx.clock) as locked,
            ):
                if locked:
                    try:
                        run_git(*add, branch, self._trees[n], parent)
                    except ChildFailed as err:
                        if not only_lines(err, _competition_lines(branch)):
                            raise
                        stderr = err.run.stderr.decode(errors="replace")
                        failure = stderr.partition("\n")[0]
            if not locked:
                continue
            self._add_wait("fork", op, rec)
            self._adds += 1
            if failure is None:
                self._forked.append(n)
            elif self._failed_add is None:
                self._failed_add = failure
            self._judge_add(ctx, phase.name, f"r{rank} {branch}", failure)

    def _judge_add(
        self, ctx: RunContext, stage: str, where: str, failure: str | None
    ) -> None:
        """Judge the add named `where` that took the hub lock in phase `stage` by
        the `flock_exclusion` check, as a violation in words `<where>: <failure>`
        when it failed on a competing add, whose line of git's message `failure`
        holds. One experimenter's adds never overlap, so its clean adds could not
        show a lock that fails to exclude: a job of one makes the check at the
        experimenter's first failed add, which first judges each add before it as
        one that held."""
        if self._excl is None:
            if failure is None:
                return
            self._excl = ctx.check(stage, "flock_exclusion", unit="adds")
            for _ in range(self._adds - 1):
                self._excl.read(None, _held)
        self._excl.read(failure, lambda got: None if got is None else f"{where}: {got}")

    def _commit(
        self, phase: PhaseSpec, ctx: RunContext, params: CheckoutParams, rec: Recorder
    ) -> None:
        rank = ctx.rank.rank
        for i in op_range(len(self._forked), phase, ctx):
            n = self._forked[i]
            branch = _experiment(rank, n)
            tree = self._trees[n]
            with rec.op(0) as op:
                if i:
                    # The parent had not committed when this experiment forked. In
                    # the modeled workflow an experiment forks only from a committed
                    # parent, so the branch first moves onto the parent's commit.
                    parent = _experiment(rank, self._forked[i - 1])
                    run_git("-C", tree, "reset", "--quiet", "--soft", parent)
                os.makedirs(self._agents[n], exist_ok=True)
                for (tmp, path), data in zip(self._renames[n], self._files[n]):
                    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                    with closing_on_error(fd):
                        write_full(fd, memoryview(data))
                    apply_durability(fd, params.durability, tmp)
                    if params.durability is Durability.NONE:
                        ctx.defer_close(fd)
                    os.rename(tmp, path)
                run_git("-C", tree, "add", "agents")
                run_git(
                    *GIT_AUTHOR, "-C", tree, "commit", "--quiet", f"--message={branch}"
                )
                op.set_bytes(params.files_per_commit * params.file_size)
            self._committed += 1

    def _share_commits(self, ctx: RunContext, readers: int) -> None:
        """Record the commit each of this rank's committed experiments made and,
        with `readers` above 0, give every rank's to every rank in one step, which
        every rank takes also when a `rev-parse` fails, after `t1` of phase
        `commit`, so phase `read` holds only its ops. Also keep each reader's
        committed experiments and name their files for `read`. Also name
        `remove`'s paths, with `packed-refs` for `read` and `remove` when `commit`
        left one."""
        rev_parse = partial(self._rev_parse, ctx.rank.rank)
        if readers:
            self._recorded = ctx.step(rev_parse, _merged)
        else:
            rev_parse()
        self._to_read = [
            (e, n) for e, n in self._assigned if _experiment(e, n) in self._recorded
        ]
        # An automatic gc of a git older than 2.31 can pack the refs during commit.
        packed = _present([f"{self._hub}/packed-refs"])
        self._name_read_paths(ctx, packed)
        self._name_remove_paths(ctx, packed)

    def _name_read_paths(self, ctx: RunContext, packed: list[str]) -> None:
        if not self._to_read:
            return
        # Listing objects/info looks up objects, which git checks with access(2), without walking every object.
        ctx.cache_trees("read", [f"{self._hub}/refs/tags", f"{self._hub}/objects/info"])
        ctx.cache_files(
            "read",
            [
                *(
                    str(path)
                    for pair in self._to_read
                    for path in self._read_paths[pair]
                ),
                *(
                    f"{self._hub}/refs/heads/{_experiment(e, n)}"
                    for e, n in self._to_read
                ),
                f"{self._hub}/config",
                f"{self._hub}/HEAD",
                *packed,
            ],
        )

    def _name_remove_paths(self, ctx: RunContext, packed: list[str]) -> None:
        """`git worktree remove` reads every worktree's admin entry and branch ref
        (get_worktrees in git's worktree.c), so remove names all of `worktrees` and
        `refs`."""
        if not self._forked:
            return
        hub = self._hub
        ctx.cache_trees(
            "remove",
            [
                *(self._trees[n] for n in self._forked),
                f"{hub}/worktrees",
                f"{hub}/refs",
                f"{hub}/objects/info",
            ],
        )
        ctx.cache_files(
            "remove",
            [f"{self._workdir}/hub.lock", f"{hub}/config", f"{hub}/HEAD", *packed],
        )

    def _rev_parse(self, rank: int) -> dict[str, str]:
        """Record the commit of each committed experiment of `rank`, this rank, and
        return them by branch."""
        for n in self._forked[: self._committed]:
            branch = _experiment(rank, n)
            out = run_git("-C", self._trees[n], "rev-parse", "HEAD")
            self._commits[branch] = out.decode().strip()
        return self._commits

    def _read(
        self, phase: PhaseSpec, ctx: RunContext, params: CheckoutParams, rec: Recorder
    ) -> None:
        recorded = self._recorded
        check = ctx.check(
            phase.name,
            "close_to_open",
            evidence=_MISSING,
            expected=_ESTALE,
            unit="reads",
        )
        # Run once every rank's window has closed, so the seeded draws stay out.
        # Two calls, so a raise in either leaves the other to run.
        ctx.defer_next(partial(self._judge_reads, check, params))
        ctx.defer_next(partial(self._keep_faults, ctx))
        for i in op_range(len(self._to_read), phase, ctx):
            self._tried += 1
            e, n = self._to_read[i]
            branch = _experiment(e, n)
            commit = recorded[branch]
            paths = self._read_paths[e, n]
            files = [_File() for _ in paths]
            unknown = None
            ref = f"{self._hub}/refs/heads/{branch}"
            ref_error: ScenarioError | None = None
            op_error: BaseException | None = None
            before = len(self._reads)
            try:
                with rec.op(0) as op:
                    git_failed = None
                    try:
                        tip = run_git(self._git_dir, "rev-parse", branch)
                        seen = tip.decode().strip()
                    except ChildFailed as err:
                        # git names a branch it cannot find in three stderr lines,
                        # the first `fatal: ambiguous argument '<branch>': unknown
                        # revision or path not in the working tree.` (measured on git
                        # 2.53), and prints the same lines when its read of the loose
                        # ref fails, as on EIO, so only the lstat after the op tells a
                        # missing ref. Each line is matched whole, since other lines
                        # can quote the target's path.
                        if only_lines(err, _unknown_revision(branch)):
                            stderr = err.run.stderr.decode(errors="replace")
                            seen = stderr.partition("\n")[0]
                            unknown = err
                        elif (whole := _whole_tip(err.run.stdout)) is not None:
                            seen, git_failed = whole, err
                        else:
                            raise
                    # Kept before the files are read, so a read that raises leaves
                    # the files read before it to `_judge_reads` and `_keep_faults`.
                    self._reads.append(_Read(commit, seen, e, n, files))
                    if git_failed is not None:
                        raise git_failed
                    for path, file in zip(paths, files):
                        file.first.got = read_whole_and_close(path, file.first.chunks)
                    gots = [f.first.got for f in files if f.first.got is not None]
                    op.set_bytes(
                        sum(len(got) for got, _ in gots if isinstance(got, bytes))
                    )
                    for got, shut in gots:
                        failed = got if isinstance(got, Fault) else shut
                        if failed is not None:
                            op.fail(failed.errno)
            except BaseException as err:
                op_error = err
                raise
            finally:
                # Only a read this iteration kept is looked up, so an error before
                # the append marks no other read.
                if unknown is not None and len(self._reads) > before:
                    lstat_error = None
                    try:
                        os.lstat(ref)
                    except FileNotFoundError:
                        pass
                    except OSError as err:
                        lstat_error = err
                    else:
                        ref_error = unknown
                    if ref_error is not None or lstat_error is not None:
                        self._reads[before] = self._reads[before]._replace(seen=None)
                    if ref_error is not None:
                        vars(ref_error).setdefault("__notes__", []).append(
                            f"{ref} exists"
                        )
                    elif lstat_error is not None:
                        try:
                            check.met(
                                classify(lstat_error, "lstat", ref),
                                f"reader r{self._rank} {branch} ref",
                            )
                        except ScenarioError as other:
                            ref_error = other
                    if isinstance(op_error, Exception) and ref_error is not None:
                        noted(op_error, [ref_error])
            try:
                for path, file in zip(paths, files):
                    # One more read, after the op, so an error that passes leaves
                    # the experiment judged.
                    if file.read_again():
                        file.again.got = read_whole_and_close(path, file.again.chunks)
            except Exception as other:
                if ref_error is None:
                    raise
                raise noted(ref_error, [other])
            if ref_error is not None:
                raise ref_error

    def _keep_faults(self, ctx: RunContext) -> None:
        """Keep this rank's raw doc of phase `read`: `reads`, the reads it tried,
        and the `FaultTally` of the storage errors that its reads returned, in the
        order of `_File.faults`."""
        tally = FaultTally()
        try:
            for read in self._reads:
                branch = _experiment(read.experimenter, read.n)
                paths = self._read_paths[read.experimenter, read.n]
                for path, file in zip(paths, read.files):
                    where = f"reader r{self._rank} {branch} {path.name}"
                    for fault in file.faults():
                        tally.add(where, fault)
        finally:
            ctx.keep_raw("read", {"reads": self._tried, **tally.doc()})

    def _judge_reads(self, check: PropertyCheck, params: CheckoutParams) -> None:
        """Judge each of this reader's `_reads` by `check`, the `close_to_open`
        check of phase `read`, as `_judge_read` says."""
        for i, read in enumerate(self._reads):
            self._judge_read(check, i, read, params)

    def _judge_read(
        self, check: PropertyCheck, i: int, read: _Read, params: CheckoutParams
    ) -> None:
        """Judge `read`, this reader's read `i`, by `check`. A read whose tips
        differ, that found a committed file missing, its open raising ENOENT, or
        that shows a committed file short or wrong (`_File.short_or_wrong`),
        checked in that order, breaks `close_to_open`, as `read_defect` words it,
        or as `reader r<r> read <i> of <tip>: open of <path> raised ENOENT` for a
        missing file. A file's last read is its read again when it has one, and
        its first read otherwise. The storage error of a file's last read that
        `Check.leading` picks, an ENOENT of a read after its open among them,
        leaves a read with no such defect unjudged, an ESTALE as no event and any
        other as a storage error, and so does a raise that cut the read short,
        since a file it did not read may hold the defect. Every other storage
        error the read met, each failed close and the error of a first read that
        the file was read again after, counts as `_note` says, the first before
        the judgment. A read whose tip the reader could not tell is judged only
        by a defect or storage error of its files."""
        name = f"reader r{self._rank} read {i}"
        branch = _experiment(read.experimenter, read.n)
        paths = self._read_paths[read.experimenter, read.n]
        met: list[tuple[str, Fault]] = []
        faults: list[tuple[str, Fault]] = []
        for path, file in zip(paths, read.files):
            if file.first.got is None:
                continue
            where = f"reader r{self._rank} {branch} {path.name}"
            got, shut = file.first.got
            if file.again.got is not None:
                met.extend((where, f) for f in (got, shut) if isinstance(f, Fault))
                got, shut = file.again.got
            if shut is not None:
                met.append((where, shut))
            if isinstance(got, Fault):
                faults.append((where, got))
        for where, fault in met:
            _note(check, fault, where)
        missing = next((got for _, got in faults if got.key in _MISSING), None)
        unread = [(where, got) for where, got in faults if got.key not in _MISSING]
        seen = read.recorded if read.seen is None else read.seen
        if seen == read.recorded and missing is not None:
            check.read(missing, _held, f"{name} of {read.recorded}")
        else:
            wants = _commit_files(params, read.experimenter, read.n)
            short = next(
                (
                    str(path)
                    for path, file, want in zip(paths, read.files, wants)
                    if file.short_or_wrong(want)
                ),
                None,
            )
            defect = read_defect(name, read.recorded, seen, short)
            if defect is None and unread:
                where, fault = unread.pop(check.leading([f for _, f in unread]))
                check.read(fault, _held, where)
            elif defect is not None or (
                read.seen is not None and all(f.first.got for f in read.files)
            ):
                check.read(read, lambda _: defect)
        for where, fault in unread:
            _note(check, fault, where)

    def _remove(self, phase: PhaseSpec, ctx: RunContext, rec: Recorder) -> None:
        rank = ctx.rank.rank
        self._lock_check = ctx.check(phase.name, unit="removes")
        try:
            for i in op_range(len(self._forked), phase, ctx):
                n = self._forked[i]
                with rec.op(0) as op:
                    where = f"r{rank} remove {_experiment(rank, n)}"
                    with self._hub_lock(where, op, ctx.clock) as locked:
                        failure = self._git_remove(n) if locked else None
                    # git has dropped the worktree from the hub, so the fallback
                    # leaves the hub lock to the other experimenters but keeps its
                    # time in the op.
                    if failure is not None:
                        self._remove_leftover(ctx, n, failure, op, where)
                self._add_wait("remove", op, rec)
        finally:
            ctx.keep_raw(
                "remove",
                {
                    "remove_retries": self._remove_retries,
                    "remove_fallbacks": self._remove_fallbacks,
                    "leftovers": self._leftovers,
                    "holders": self._holders,
                },
            )

    def _git_remove(self, n: int) -> str | None:
        """Remove the worktree of this rank's experiment n with `git worktree remove
        --force`, under the hub lock, and return None, or git's message when git
        reports only `Directory not empty` for the worktree. git deletes the
        worktree's admin entry even when deleting the tree fails (remove_worktree
        in git's builtin/worktree.c), so a second `git worktree remove` fails with
        `is not a working tree`, only the directory is left, and `_remove_leftover`
        needs no hub lock. Raises `ChildFailed` (kind `scenario_error`, exit 4)
        when git fails otherwise."""
        try:
            run_git(self._git_dir, "worktree", "remove", "--force", self._trees[n])
        except ChildFailed as err:
            tree = re.escape(_experiment(self._rank, n))
            leftover = re.compile(
                rf"error: failed to delete '.*/{tree}': Directory not empty"
            )
            if not only_lines(err, leftover):
                raise
            return err.message
        return None

    def _remove_leftover(
        self, ctx: RunContext, n: int, failure: str, op: OpHandle, where: str
    ) -> None:
        """Remove the directory that `_git_remove` of this rank's experiment n
        left after `failure`, outside the hub lock. On the rank's first `_SAMPLES`
        such fallbacks it samples the leftovers and holders, up to `_SAMPLES` of
        each per rank, then removes the directory directly, retrying up to
        `_REMOVE_RETRIES` times 1 s apart. A deletion error whose errno is not in
        `_GONE` ends the tries, fails `op` with its errno, and counts at `where`
        by the phase's check, which fails the run. Raises `IoError` (kind `io_error`,
        exit 4) when the directory survives every retry, naming up to `_SAMPLES`
        of what is left and its holders and this rank's counts. Only a directory
        whose lstat raises ENOENT counts as removed, so any other lstat error,
        such as EIO, raises."""
        tree, workdir = self._trees[n], self._workdir
        self._remove_fallbacks += 1
        if self._remove_fallbacks <= _SAMPLES:
            _keep(self._leftovers, _leftovers(tree, workdir))
            _keep(self._holders, _holders(tree))
        for attempt in range(_REMOVE_RETRIES + 1):
            if attempt:
                ctx.sleep(10**9)
                self._remove_retries += 1
            if (failed := rmtree_failure(tree, _GONE)) is not None:
                fault = classify(*failed)
                op.fail(fault.errno)
                assert self._lock_check is not None
                self._lock_check.met(fault, where)
                return
            try:
                os.lstat(tree)
            except FileNotFoundError:
                return
        paths = [str(e["path"]) for e in _leftovers(tree, workdir)[:_SAMPLES]]
        held = [f"{h['comm']} {h['pid']}" for h in _holders(tree)[:_SAMPLES]]
        raise IoError(
            f"{_experiment(ctx.rank.rank, n)} is left after {_REMOVE_RETRIES} "
            "rmtree retries 1 s apart, "
            f"holding {', '.join(paths) or 'nothing'}, held by "
            f"{', '.join(held) or 'no process'}, with remove_retries "
            f"{self._remove_retries} and remove_fallbacks {self._remove_fallbacks} "
            f"on this rank, after {failure}"
        )

    def exchange(self, ctx: VerifyContext, params: CheckoutParams) -> Json:
        """Return the commit each of this rank's committed experiments made, by
        branch, against which rank 0's verify judges the hub's branches."""
        return self._commits

    def verify(self, ctx: VerifyContext, params: CheckoutParams) -> Json:
        """Judge each file this rank committed as the hub holds it, as
        `_check_files` says, and on rank 0 the hub against every rank's recorded
        commits that reached it, as `_check_hub` says, each by a check of verify,
        so each finding stays recorded whatever follows. Rank 0 judges the hub
        also after the file check raised, and then the errors raise as
        `call_each` says. Then an experimenter that forked none of its
        experiments raises `ScenarioError` (kind `scenario_error`, exit 4) as
        `r<r> forked none of its <adds> experiments, first <why>`, where `why` is
        the line of git's message of its first failed add, or else its first lock
        fault, unless `ctx.promises` holds `flock_exclusion`, whose violations,
        the adds that failed on competing adds, explain a failed add. Otherwise
        return, for the judge, this rank's lock waits of `fork` and `remove`, its
        remove fallbacks, rmtree retries, and sampled leftovers."""
        check = ctx.check("verify")
        checks = [partial(self._check_files, check)]
        if ctx.rank.rank == 0:
            shares = [share for share in ctx.shared if share is not None]
            recorded = {b: c for got in shares for b, c in got.items()}
            checks.append(partial(self._check_hub, check, recorded))
        call_each(checks)
        failed = self._failed_add
        explained = failed is not None and "flock_exclusion" in ctx.promises
        if self._lock is not None and not self._forked and not explained:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR,
                f"r{ctx.rank.rank} forked none of its {self._adds} experiments, "
                f"first {failed or self._lock_fault}",
            )
        return {
            "fork": self._waits["fork"].doc(),
            "remove": self._waits["remove"].doc(),
            "fallbacks": self._remove_fallbacks,
            "retries": self._remove_retries,
            "leftovers": self._leftovers,
        }

    @staticmethod
    def judge(ctx: JudgeContext, params: CheckoutParams, docs: Sequence[Json]) -> None:
        """Record the lock waits of `fork` and `remove` and the leftovers of
        `remove` from every rank's doc."""
        lock = "flock lock of hub.lock"
        leftovers = remove_leftovers(
            [doc["fallbacks"] for doc in docs],
            [doc["retries"] for doc in docs],
            [doc["leftovers"] for doc in docs],
        )
        fork = PhaseHazards(lock_wait=lock_wait(lock, [doc["fork"] for doc in docs]))
        remove = PhaseHazards(
            lock_wait=lock_wait(lock, [doc["remove"] for doc in docs]),
            leftovers=leftovers,
        )
        ctx.record_hazards("fork", fork)
        ctx.record_hazards("remove", remove)

    def _check_files(self, check: Check) -> None:
        """Read every file this rank's experiments committed from the hub with one
        `git cat-file --batch`, and judge each with `check` against its seeded
        bytes, so a file that is missing or holds other bytes is wrong data as
        `_committed_words` words it. When `git cat-file` fails after it starts,
        judge only the files that the whole answers at the start of its output
        name, as `_answered` counts them, and then raise its `ChildFailed`. A rank
        that committed nothing, a reader among them, runs no git."""
        if not self._committed:
            return
        rank = self._rank
        files = [
            (_experiment(rank, n), j, data)
            for n in self._forked[: self._committed]
            for j, data in enumerate(self._files[n])
        ]
        names = [f"{self._commits[b]}:agents/l{j}" for b, j, _ in files]
        failed = None
        try:
            out = run_git(
                self._git_dir,
                "cat-file",
                "--batch",
                stdin="".join(f"{name}\n" for name in names).encode(),
            )
        except ChildFailed as err:
            failed, out = err, err.run.stdout
            files = files[: _answered(out, names)]
        batch = io.BytesIO(out)
        for branch, j, data in files:
            # Each object is `<oid> <type> <size>`, its content, and a newline, or
            # `<name> missing` (git-cat-file(1), BATCH OUTPUT).
            header = batch.readline().split()
            got = None
            if header[-1] != b"missing":
                got = batch.read(int(header[2]))
                batch.read(1)
            check.read(got, partial(self._committed_words, branch, j, data))
        if failed is not None:
            raise failed

    def _committed_words(
        self, branch: str, j: int, data: bytes, got: bytes | None
    ) -> str | None:
        """Return None when `got`, what the hub holds as file `agents/l<j>` of
        `branch`'s commit, is `data`, its seeded bytes, or else `<branch>:agents/
        l<j> in <hub> is missing, not its <n> seeded bytes` for no object, and `is
        <m> other bytes` for other bytes."""
        if got == data:
            return None
        found = "missing" if got is None else f"{len(got)} other bytes"
        return (
            f"{branch}:agents/l{j} in {self._hub} is {found}, not its {len(data)} "
            "seeded bytes"
        )

    def _check_hub(self, check: Check, recorded: Mapping[str, str]) -> None:
        """Judge the hub with `check`. A `git fsck --connectivity-only` that
        reports damage, by an exit code from 1 to 127 or a whole line as `_missing`
        reads it, which then ends the judging, or a recorded branch that is missing
        or names another commit is wrong data, as `git fsck --connectivity-only of
        <hub> failed: <first stderr line>` or `branch <b> of <hub> names <tip or
        nothing>, recorded <commit>`. A fsck that a signal ends, that exits with
        another code, or whose output a process it started still holds raises its
        `ChildFailed` after any such damage is judged. When `git for-each-ref`
        fails after it starts, judge only the recorded branches that the whole
        lines at the start of its output name, as `_listed` reads them, so no
        branch counts as missing, and then raise its `ChildFailed`."""
        try:
            run_git(self._git_dir, "fsck", "--connectivity-only")
        except ChildFailed as err:
            # fsck exits with the bits of the damage it found, 2 for a missing blob
            # and 8 for a bad ref name, and git exits 128 when it dies, as on a hub
            # config it cannot read (measured on git 2.53).
            reported = 0 < err.run.code < 128
            if reported or _missing(err.run.stdout):
                first = next(iter(err.message.splitlines()[1:]), "no stderr")
                broken = f"git fsck --connectivity-only of {self._hub} failed: {first}"
                check.read(err, lambda _: broken)
            if err.held or not reported:
                raise
            return
        failed = None
        try:
            listing = run_git(
                self._git_dir,
                "for-each-ref",
                "--format=%(refname:short) %(objectname)",
                "refs/heads/exp/",
            )
        except ChildFailed as err:
            failed, tips = err, _listed(err.run.stdout)
        else:
            tips = dict(line.split(" ") for line in listing.decode().splitlines())
        for branch, commit in recorded.items():
            if failed is None or branch in tips:
                check.read(tips.get(branch), partial(self._tip_words, branch, commit))
        if failed is not None:
            raise failed

    def _tip_words(self, branch: str, commit: str, tip: str | None) -> str | None:
        """Return None when `tip`, what the hub's branch `branch` names, is
        `commit`, the commit recorded for it, or else `branch <branch> of <hub>
        names <tip, or nothing>, recorded <commit>`."""
        if tip == commit:
            return None
        return f"branch {branch} of {self._hub} names {tip or 'nothing'}, recorded {commit}"

    def release(self, ctx: RunContext, params: CheckoutParams) -> None:
        close_all([] if self._lock is None else [self._lock])

    def teardown(self, ctx: RunContext, params: CheckoutParams) -> None:
        # The runner removes the workdir, which holds every file of the run.
        pass


def _merged(commits: list[dict[str, str]]) -> dict[str, str]:
    """Return every rank's commits, `commits` in rank order, as one map by branch."""
    return {b: c for got in commits for b, c in got.items()}


def _answered(out: bytes, names: Sequence[str]) -> int:
    """Return how many whole answers to `names`, the objects asked in order,
    begin `out`, what a `git cat-file --batch` that failed wrote. An answer is
    whole when it is formed as git forms one: `<name> missing`, or `<object id>
    <type> <size>`, `size` bytes, and a newline, each first line ended by a
    newline (git-cat-file(1), BATCH OUTPUT). The count stops at the first answer
    that is cut or formed otherwise."""
    at = 0
    for i, name in enumerate(names):
        end = out.find(b"\n", at)
        if end < 0:
            return i
        header = out[at:end]
        at = end + 1
        if header == f"{name} missing".encode():
            continue
        if not _HEADER.fullmatch(header):
            return i
        at += int(header.split()[2])
        if out[at : at + 1] != b"\n":
            return i
        at += 1
    return len(names)


def _missing(out: bytes) -> bool:
    """Whether `out`, what a `git fsck` that failed wrote, holds a whole line that
    names a missing object, ended by a newline."""
    return any(_FSCK_MISSING.fullmatch(line) for line in out.split(b"\n")[:-1])


def _listed(out: bytes) -> dict[str, str]:
    """Return the tip of each branch listed in `out`, what a `git for-each-ref`
    that failed wrote, up to its first line that lacks a closing newline, is not
    `<branch> <object id>` with the name of an experiment's branch, or lists a
    branch again."""
    tips: dict[str, str] = {}
    for line in out.split(b"\n")[:-1]:
        branch, _, tip = line.partition(b" ")
        name = branch.decode(errors="replace")
        if not _BRANCH.fullmatch(branch) or not _OID.fullmatch(tip) or name in tips:
            break
        tips[name] = tip.decode()
    return tips


def _whole_tip(out: bytes) -> str | None:
    """Return the object id that the first line of `out`, what a `git rev-parse`
    that failed wrote first, holds whole, ended by a newline, or None."""
    first, newline, _ = out.partition(b"\n")
    return first.decode() if newline and _OID.fullmatch(first) else None


def _note(check: PropertyCheck, fault: Fault, where: str) -> None:
    """Count `fault`, which a reader met at `where` outside the read that judges
    its experiment, by `check`: an ESTALE of an open or a read as no event, since
    a reader's ESTALE is only counted, and any other, a failed close's included,
    as a storage error, which fails the run."""
    if fault.key in _ESTALE:
        check.read(fault, _held, where)
    else:
        check.met(fault, where)


def _held(_: object) -> None:
    """Judge a read as one that holds its check's property, as a read whose value
    the check does not judge, such as one judged by its errno."""
