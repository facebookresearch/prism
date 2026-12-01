# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Metadata scenarios, whose ops are single namespace calls timed in-process: their
params, the `per_rank` and `shared` entry layouts, and the seven scenarios that
create, stat, list, rename, and delete files and create directories, with paced
scans of a kept directory dataset in `metadata.list`."""

from __future__ import annotations

import errno
import math
import os
import stat
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    ValidationError,
    model_validator,
)

from prism_bench.dist.comm import RankLost
from prism_bench.dist.context import ContextConflict
from prism_bench.errors import ErrorKind, UsageError
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import RevisitTally, ScanTally, WorkloadInfo
from prism_bench.scenarios.api import Api, local_fsspec
from prism_bench.scenarios.base import (
    ByteCount,
    Check,
    ParamsBase,
    PhaseSpec,
    Requirement,
    RunContext,
    VerifyContext,
    check_on_target,
    op_range,
    reserve_fds,
)
from prism_bench.storage.buffers import AlignedBuffer
from prism_bench.storage.cache import CachePolicy, Durability
from prism_bench.storage.faults import (
    Fault,
    classify,
    close_failed,
    close_fault,
    close_file,
    close_named,
    missing,
    read_into_and_close,
    stat_size,
)
from prism_bench.storage.posix import (
    IoError,
    apply_durability,
    closing_on_error,
    read_existing,
    write_full,
    write_whole,
)
from prism_bench.units import PositiveSeconds

LayoutName = Literal["per_rank", "shared"]
Kind = Literal["f", "d"]
"""A regular file, `f`, or a directory, `d`, the kinds of entry the scenarios make."""

# IO500 sets a 300 s stonewall on its write and create phases (src/phase_dbg.c).
_DURATION_S = 300.0
# The entries each rank of a default create or mkdir run makes, with no stonewall.
# A cap under a stonewall that a fast rank reaches while a slow one runs on to the
# stonewall makes the phase `work exhausted`, which no plan criterion can judge, so
# these defaults are fixed work. At 32 nodes of 8 ranks that is 25,600,000 entries,
# 100,000 in each rank's directory.
_CREATE_ENTRIES = 100_000
# A default metadata.stat run on tmpfs stats about 300,000 files per second, each
# in its own span (the benchmark page), so a third of that leaves each stat of a
# revisit schedule room to start on time.
_MAX_REVISIT_RATE = 100_000
# An hour is far past the client attribute cache timers that revisit_s places a
# stat against, whose defaults nfs(5) gives as 3 s to 60 s.
_MAX_REVISIT_S = 3600
_WARM_ROUNDS = 3
_REVISIT_ROUNDS = 4


class MetadataParams(ParamsBase):
    """The params every metadata scenario on files shares."""

    files_per_rank: PositiveInt = 1000
    """Entries each rank works on, a cap when `duration_s` is set."""
    file_size: ByteCount = 0
    """Bytes in each file, such as `4KiB`."""
    layout: LayoutName = "per_rank"
    """`per_rank` gives each rank its own directory, `shared` puts every rank in one."""
    duration_s: PositiveSeconds | None = None
    """Seconds after which each rank stops its measured ops, the stonewall."""


class MutateParams(MetadataParams):
    """The params of the file scenarios that change the namespace."""

    fsync_dir: bool = False
    """Fsync the directory once after the last op, inside the phase."""
    api: Api = "posix"
    """`posix` runs each op through `os`, `fsspec` through `fsspec.filesystem("file")`,
    which needs the `fsspec` extra."""
    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {1: {"api": "posix"}}


class CreateParams(MutateParams):
    """The params of `metadata.create`."""

    files_per_rank: PositiveInt = _CREATE_ENTRIES
    """Files each rank creates, a cap when `duration_s` is set."""
    durability: Durability = Durability.CLOSE
    """What ends each create: `close`, `fsync` then close, or `none`."""


def _seconds_list(value: object) -> object:
    if isinstance(value, str):
        return value.split(",")
    return [value] if isinstance(value, int | float) else value


class StatParams(MetadataParams):
    """The params of `metadata.stat`."""

    files_per_rank: PositiveInt = 10_000
    """Files each rank stats, or with `hot` opens of the hot file, a cap when
    `duration_s` is set."""
    hot: bool = False
    """Every rank opens and closes one shared file instead, which needs `shared`."""
    stat_peer: NonNegativeInt = 0
    """Rank r stats the files of rank `(r + stat_peer) % world_size`."""
    names: Literal["existing", "missing"] = "existing"
    """`existing` stats the files setup made, `missing` stats names that do not
    exist, in a directory that exists, as a probe for an optional file does."""
    revisit_s: (
        Annotated[
            list[Annotated[float, Field(gt=0, le=_MAX_REVISIT_S)]],
            Field(min_length=1),
            BeforeValidator(_seconds_list),
        ]
        | None
    ) = None
    """Seconds between two stats of the same file, such as `1,4`. For each interval,
    every rank re-stats its files three times unmeasured, then four times measured,
    in phases `warm-<s>` and `stat-<s>`, each stat at its due time."""
    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        2: {"names": "existing"},
        4: {"names": "existing", "revisit_s": None},
    }

    @model_validator(mode="after")
    def _check_modes(self) -> StatParams:
        if self.hot and self.layout != "shared":
            raise ValueError("hot needs layout=shared")
        if self.hot and self.stat_peer:
            raise ValueError("stat_peer needs hot=false")
        if self.names == "missing" and self.hot:
            raise ValueError("names=missing needs hot=false")
        if self.names == "missing" and self.file_size:
            raise ValueError("file_size does not apply with names=missing")
        if self.revisit_s is None:
            return self
        labels = [f"{s:g}" for s in self.revisit_s]
        if twice := next((x for x in labels if labels.count(x) > 1), None):
            raise ValueError(f"revisit_s holds {twice} twice")
        if self.hot:
            raise ValueError("revisit_s needs hot=false")
        if self.names == "missing":
            raise ValueError("revisit_s needs names=existing")
        if self.duration_s is not None:
            raise ValueError(
                "revisit_s sets each phase's length; leave duration_s unset"
            )
        shortest = min(self.revisit_s)
        shortest_ns = round(shortest * 10**9)
        if self.files_per_rank * 10**9 > _MAX_REVISIT_RATE * shortest_ns:
            raise ValueError(
                f"revisit_s {shortest:g} with files_per_rank {self.files_per_rank} "
                f"asks {self.files_per_rank / shortest:,.0f} stats per second of "
                f"each rank; keep files_per_rank / revisit_s at most "
                f"{_MAX_REVISIT_RATE:,}"
            )
        return self

    def phase_op_units(self) -> Mapping[str, str]:
        if self.names == "missing":
            return {"stat": "one stat of a name that does not exist"}
        return {}


class ListParams(MetadataParams):
    """The params of `metadata.list`. With `scan_rate`, `scan_rate` and `duration_s`
    alone set the job's scans, so the record's `param_scale` makes no claim for
    `files_per_rank`, `listings`, `tree_depth`, or `fanout`. Under `layout=shared`
    each listing holds every rank's `files_per_rank` files, so the op grows with the
    ranks and `param_scale` makes no claim for `files_per_rank`."""

    duration_s: PositiveSeconds | None = _DURATION_S
    """Seconds after which each rank stops its measured ops, the stonewall, or null
    for no stonewall."""
    listings: PositiveInt = 10_000_000
    """Times each rank lists its directory, or walks its whole tree, a cap when
    `duration_s` is set."""
    stat_entries: bool = False
    """Also stat every listed entry inside the op, as `ls -l` does."""
    tree_depth: NonNegativeInt = 0
    """Levels of `fanout` subdirectories above the files, which needs `per_rank`."""
    fanout: PositiveInt = 4
    """Subdirectories in each directory of the tree."""
    api: Api = "posix"
    """`posix` runs each op through `os`, `fsspec` through `fsspec.filesystem("file")`,
    which needs the `fsspec` extra."""
    scan_rate: Annotated[float, Field(gt=0)] | None = None
    """Directory scans per second for the whole job, on a fixed schedule. It needs
    `duration_s`, `entries_per_dir`, `dirs`, one target, and no neighbor, and scans
    the scan dataset instead of `files_per_rank` files."""
    entries_per_dir: PositiveInt | None = None
    """Files in each directory of the scan dataset, which needs `scan_rate`."""
    dirs: PositiveInt | None = None
    """Directories in the scan dataset, each rank's own under `per_rank` and the
    job's under `shared`, which needs `scan_rate`."""
    fresh: bool = False
    """Setup changes every directory a rank will scan and no scan revisits one, so
    every scan reaches the server. Needs `scan_rate`."""
    dataset_dir: str | None = None
    """A directory under the target, relative to it and on its mount, that keeps
    the scan dataset across runs. Needs `scan_rate`."""
    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        2: {
            "scan_rate": None,
            "entries_per_dir": None,
            "dirs": None,
            "fresh": False,
            "dataset_dir": None,
        }
    }

    def unscaled(self) -> frozenset[str]:
        if self.scan_rate is not None:
            return frozenset({"files_per_rank", "listings", "tree_depth", "fanout"})
        if self.layout == "shared":
            return frozenset({"files_per_rank"})
        return frozenset()

    @model_validator(mode="after")
    def _check_modes(self) -> ListParams:
        if self.tree_depth and self.layout != "per_rank":
            raise ValueError("tree_depth needs layout=per_rank")
        scan_only = {
            "entries_per_dir": self.entries_per_dir is not None,
            "dirs": self.dirs is not None,
            "fresh": self.fresh,
            "dataset_dir": self.dataset_dir is not None,
        }
        if self.scan_rate is None:
            for name, set_ in scan_only.items():
                if set_:
                    raise ValueError(f"{name} needs scan_rate")
            return self
        for name in ("duration_s", "entries_per_dir", "dirs"):
            if getattr(self, name) is None:
                raise ValueError(f"scan_rate needs {name}")
        for name in ("files_per_rank", "listings"):
            if name in self.model_fields_set:
                raise ValueError(f"{name} does not apply with scan_rate")
        if self.tree_depth or self.api != "posix":
            raise ValueError("scan_rate needs tree_depth=0 and api=posix")
        dataset = self.dataset_dir
        if dataset is not None and (
            os.path.isabs(dataset) or ".." in Path(dataset).parts
        ):
            raise ValueError("dataset_dir must be relative to the target, without ..")
        return self


class MkdirParams(ParamsBase):
    """The params of `metadata.mkdir`."""

    files_per_rank: PositiveInt = _CREATE_ENTRIES
    """Directories each rank creates, a cap when `duration_s` is set."""
    layout: LayoutName = "per_rank"
    """`per_rank` gives each rank its own directory, `shared` puts every rank in one."""
    fsync_dir: bool = False
    """Fsync the parent directory once after the last op, inside the phase."""
    duration_s: PositiveSeconds | None = None
    """Seconds after which each rank stops its measured ops, the stonewall."""


class MkdirTreeParams(ParamsBase):
    """The params of `metadata.mkdir_tree`."""

    tree_depth: PositiveInt = 3
    """Levels of the tree each rank creates."""
    fanout: PositiveInt = 4
    """Subdirectories in each directory of the tree."""
    layout: LayoutName = "per_rank"
    """`per_rank` gives each rank its own tree, `shared` puts every rank's in one."""
    fsync_dir: bool = False
    """Fsync each directory that gained an entry once after the last op, inside the
    phase."""
    duration_s: PositiveSeconds | None = None
    """Seconds after which each rank stops its measured ops, the stonewall."""


@dataclass(frozen=True)
class Layout:
    """Where one rank keeps its entries. Under `per_rank`, rank r's entries are
    `<workdir>/rank-<r:05d>/f<i:07d>`. Under `shared`, every rank's entries are in
    `<workdir>/shared/`, named `r<r:05d>-f<i:07d>`, so names never collide.
    Directories take `d` in place of `f`."""

    dir: str
    prefix: str
    shared: bool

    @classmethod
    def of(cls, ctx: VerifyContext, layout: LayoutName) -> Layout:
        return cls.at(ctx.workdir, layout, ctx.rank.rank)

    @classmethod
    def at(cls, root: Path, layout: LayoutName, rank: int) -> Layout:
        """Return rank `rank`'s layout with `root` in place of the workdir."""
        if layout == "shared":
            return cls(str(root / "shared"), f"r{rank:05d}-", True)
        return cls(str(root / f"rank-{rank:05d}"), "", False)

    def name(self, i: int, kind: str = "f") -> str:
        return f"{self.prefix}{kind}{i:07d}"

    def path(self, i: int, kind: str = "f") -> str:
        return f"{self.dir}/{self.name(i, kind)}"

    def make_dir(self) -> None:
        """Create `dir`. Under `shared` every rank tries, and all but the first get
        EEXIST, so no rank waits for another."""
        with suppress(FileExistsError):
            os.mkdir(self.dir)

    def found(
        self,
        check: Check,
        names: Sequence[str],
        expected: set[str],
        kind: Kind,
        counted: bool,
    ) -> tuple[tuple[dict[str, Kind | None], set[str]], bool]:
        """Look up this rank's entries in `dir`, record by `check` whether they are
        exactly `expected`, each of `kind`, as `_judged` says, and return them as
        it does. Under `per_rank` it lists `dir`, and a listing that fails partway
        keeps the entries it returned and leaves unknown each of `names` it did
        not return. Under `shared` it lstats each of `names` instead, so it misses
        an entry under any other name, because one listing per rank would visit
        P*P*F entries over P ranks of F entries each. Callers pass only the names
        their run could have made, so the lookups cost what the run did, not the
        `files_per_rank` cap."""
        if self.shared:
            look = partial(_lstat_kinds, self.dir, names, check, expected)
        else:
            look = partial(_scan_kinds, self.dir, check, expected)
        return _judged(check, self.dir, names, expected, kind, counted, look)


def _cache_layout(ctx: RunContext, layout: Layout, phases: list[PhaseSpec]) -> None:
    trees = [layout.dir] if Path(layout.dir).parent == ctx.workdir else []
    for phase in phases:
        ctx.cache_trees(phase.name, trees)


def _phase(name: str, iterations: int, duration_s: float | None) -> list[PhaseSpec]:
    """Return the one measured phase of a metadata scenario."""
    stonewall_ns = None if duration_s is None else round(duration_s * 10**9)
    # fadvise drops file pages only, not dentries or inodes (posix_fadvise(2)),
    # so no metadata phase sets a cache policy.
    return [
        PhaseSpec(name, SpanKind.MEASURED, CachePolicy.AS_IS, iterations, stonewall_ns)
    ]


def _payload(size: int, seed: int) -> memoryview | None:
    """Return `size` bytes of the seeded stream of `seed`, or None for 0 bytes."""
    if size == 0:
        return None
    buffer = AlignedBuffer(size)
    buffer.fill_seeded(seed, 0)
    return buffer.view


def _make_files(directory: str, names: Iterable[str], size: int, seed: int) -> None:
    """Create each of `names` in `directory`, untimed, holding `_payload(size, seed)`."""
    payload = _payload(size, seed)
    for name in names:
        path = f"{directory}/{name}"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with closing_on_error(fd):
            if payload is not None:
                write_full(fd, payload)
        close_named(fd, path)


def _end_create(f: Any, path: str) -> None:
    """Close `f`, the fsspec file of `path` that a create wrote whole, and raise
    `IoError` (kind `io_error`, exit 4) as `close of <path> raised <errno>` when
    the close fails."""
    if (shut := close_file(f, path)) is not None:
        raise IoError(shut.text)


def _tree(root: str, prefix: str, fanout: int, depth: int) -> list[str]:
    """Return the directories of a tree under `root`, breadth first, `fanout` per
    directory to `depth` levels, each named `<prefix>d<j>`."""
    paths: list[str] = []
    level = [root]
    for _ in range(depth):
        level = [f"{p}/{prefix}d{j}" for p in level for j in range(fanout)]
        paths += level
    return paths


def _entry_kind(entry: os.DirEntry[str]) -> Kind | None:
    """Return the kind of `entry`, without following a symlink, or None."""
    if entry.is_dir(follow_symlinks=False):
        return "d"
    return "f" if entry.is_file(follow_symlinks=False) else None


def _holds(_: object) -> None:
    """Judge nothing wrong, for a `Check.read` of a `Fault`, which no judge sees."""


def _unread(check: Check, fault: Fault, counted: bool) -> None:
    """Record `fault`, which the lookup of one entry met, by `check`: as one read
    left unread when `counted`, an entry that the check counts, and as a fault
    outside its reads otherwise."""
    if counted:
        check.read(fault, _holds, "verify")
    else:
        check.met(fault, "verify")


def _lstat_kinds(
    directory: str,
    names: Iterable[str],
    check: Check,
    expected: set[str],
    kinds: dict[str, Kind | None],
    unknown: set[str],
    ended: set[str],
) -> None:
    """Put in `kinds` the kind of each of `names` that exists in `directory`, or
    None, by one `os.lstat` each, as it looks it up, and in `unknown` the names
    whose `lstat` met another storage error, each recorded by `check`, as a read
    left unread when `expected` holds the name. A name whose parent is not a
    directory does not exist."""
    for name in names:
        path = f"{directory}/{name}"
        try:
            mode = os.lstat(path).st_mode
        except (FileNotFoundError, NotADirectoryError):
            ended.add(name)
            continue
        except OSError as err:
            _unread(check, classify(err, "lstat", path), name in expected)
            unknown.add(name)
            continue
        kinds[name] = "d" if stat.S_ISDIR(mode) else "f" if stat.S_ISREG(mode) else None


def _scan_kinds(
    directory: str,
    check: Check,
    expected: set[str],
    kinds: dict[str, Kind | None],
    unknown: set[str],
    ended: set[str],
    prefix: str = "",
) -> None:
    """Put in `kinds` the kind of each entry that one `os.scandir` of `directory`
    returns, by `prefix` and its name, as it returns it, and in `unknown` those
    whose kind an `lstat` error left unknown, each with None in `kinds`. `check`
    records each storage error, an `lstat` one as a read left unread when
    `expected` holds the entry. A listing that fails partway keeps the entries it
    returned first, so an entry it showed is never lost to a later error."""
    try:
        with os.scandir(directory) as listing:
            for entry in listing:
                key = prefix + entry.name
                try:
                    kinds[key] = _entry_kind(entry)
                except OSError as err:
                    kinds[key] = None
                    unknown.add(key)
                    fault = classify(err, "lstat", entry.path)
                    _unread(check, fault, key in expected)
    except OSError as err:
        check.met(classify(err, "listdir", directory), "verify")
        return
    ended.add(prefix)


def _listed_kinds(directory: str, names: set[str], check: Check) -> bool:
    """List `directory` by one `os.scandir`, record by `check` whether it holds
    exactly `names`, regular files, as `_judged` says with each name a counted
    read, and return whether it does. When the listing fails partway, every one
    of `names` that it did not return is unknown, since an unread name may still
    exist."""
    look = partial(_scan_kinds, directory, check, names)
    return _judged(check, directory, sorted(names), names, "f", True, look)[1]


def _walk(
    directory: str,
    check: Check,
    expected: set[str],
    kinds: dict[str, Kind | None],
    unknown: set[str],
    ended: set[str],
    prefix: str = "",
) -> None:
    """Put in `kinds` and `unknown`, as `_scan_kinds` does, each entry of
    `directory` and of each directory under it, each directory before its
    children, by `prefix` and its path relative to `directory`. The walk goes
    into every directory a listing returned, also when that listing failed later.
    Each entry reaches `kinds` as its listing returns it, so one that raises
    leaves the entries before it there."""
    start = len(kinds)
    _scan_kinds(directory, check, expected, kinds, unknown, ended, prefix)
    for rel in list(kinds)[start:]:
        if kinds[rel] == "d":
            name = rel[len(prefix) :]
            sub = f"{directory}/{name}"
            _walk(sub, check, expected, kinds, unknown, ended, f"{rel}/")


def _walked(check: Check, root: str, names: list[str], expected: set[str]) -> None:
    """Walk the tree under `root` and record by `check` whether its entries, by
    relative path, are exactly `expected`, directories, as `_judged` says with
    each expected entry a counted read."""
    look = partial(_walk, root, check, expected)
    _judged(check, root, names, expected, "d", True, look)


def _fsync_dir(directory: str) -> None:
    """Fsync `directory`. Raises `IoError` (kind `io_error`, exit 4) naming an
    fsync or close that failed, as `apply_durability` does."""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    apply_durability(fd, Durability.FSYNC, directory)


_KIND_NAMES: dict[Kind, str] = {"f": "regular files", "d": "directories"}


def _expect(
    where: str,
    found: tuple[dict[str, Kind | None], set[str]],
    expected: set[str],
    kind: Kind,
) -> str | None:
    """Return a message when the entries `found` in `where`, as `Layout.found`
    returns them, are not exactly `expected`, each of `kind`, or None when they are.
    An unknown name is never missing and its kind never wrong, but a listed one
    that `expected` lacks is unexpected."""
    kinds, unknown = found
    missing = sorted(expected - kinds.keys() - unknown)
    extra = sorted(kinds.keys() - expected)
    if missing or extra:
        return (
            f"expected {len(expected)} entries in {where}: {len(missing)} missing "
            f"{missing[:3]}, {len(extra)} unexpected {extra[:3]}"
        )
    wrong = sorted(n for n, k in kinds.items() if k != kind and n not in unknown)
    if wrong:
        return (
            f"{len(wrong)} of {len(expected)} entries in {where} are not "
            f"{_KIND_NAMES[kind]}, first {wrong[0]}"
        )
    return None


def _judged(
    check: Check,
    where: str,
    names: Sequence[str],
    expected: set[str],
    kind: Kind,
    counted: bool,
    look: Callable[[dict[str, Kind | None], set[str], set[str]], None],
) -> tuple[tuple[dict[str, Kind | None], set[str]], bool]:
    """Look up the entries of `where` by `look`, which puts in a dict the kind of
    each entry it finds, by name, and in a set the names whose own lookup met a
    storage error. Then record by `check` whether the entries are exactly
    `expected`, each of `kind`, as `_expect` words it, and return them, with every
    unknown or unreached name unknown, and whether they are. When `counted`, each
    expected entry is one of the check's reads: judged when its kind is known and
    skipped when no lookup reached it. Otherwise each expected file is a read of
    its payload that comes later, so the judgment counts none, and only the files
    that no lookup reached are skipped, or every file whose lookup met no fault
    when the entries are not as expected or `look` raised, since then no payload
    is read. When `look` raises, the entries it found are judged before the error
    propagates, with each name it did not reach unknown, so its error never hides
    an entry it showed."""
    kinds: dict[str, Kind | None] = {}
    unknown: set[str] = set()
    ended: set[str] = set()
    raised = True
    try:
        look(kinds, unknown, ended)
        raised = False
    finally:
        blind = {
            n
            for n in names
            if n not in kinds
            and n not in unknown
            and not _absent(n, kinds, unknown, ended)
        }
        found = (kinds, unknown | blind)
        words = _expect(where, found, expected, kind)
        if counted:
            reads, skipped = len(expected - found[1]), len(expected & blind)
        elif words is None and not raised:
            reads, skipped = 0, len(expected & blind)
        else:
            reads, skipped = 0, len(expected - unknown)
        check.read(found, lambda _: words, "verify", reads=reads)
        check.skip(skipped)
    return found, words is None


def _absent(
    name: str, kinds: dict[str, Kind | None], unknown: set[str], ended: set[str]
) -> bool:
    """Return whether a lookup that ran to its end shows `name`, which no lookup
    found, absent, by `ended`, the lookups that ran to their end: `name` when its
    own `lstat` found no entry, `<dir>/` when the listing of the directory `dir`
    did, and "" for the top. A name is absent when its own lookup ended, when the
    listing of its parent, a directory that a lookup found or the top, ended, or
    when its parent is absent or an entry of known kind that is no directory."""
    while name not in ended:
        parent = name.rpartition("/")[0]
        if not parent:
            return "" in ended
        if parent in unknown:
            return False
        if parent in kinds:
            return kinds[parent] != "d" or f"{parent}/" in ended
        name = parent
    return True


def _counts_differ(where: str, want: int, seen: set[int]) -> str | None:
    """Return the words of the listings of `where`, whose entry counts are `seen`,
    when one saw other than `want` entries, naming the smallest such count, or None
    when every one saw `want`."""
    if not (other := seen - {want}):
        return None
    return f"a listing of {where} saw {min(other)} entries, not {want}"


def _judge_counts(
    check: Check, dirs: Sequence[str], seen: Sequence[set[int]], want: list[int]
) -> None:
    """Record by `check`, as `_counts_differ` judges it, whether every listing of
    each directory of `dirs` saw the entries of its count in `want`, by the counts
    in `seen`. The counts are the phase's, so they count as none of the check's
    reads."""
    for where, counts, n in zip(dirs, seen, want):
        check.read(counts, partial(_counts_differ, where, n), reads=0)


def _existed(path: str) -> str:
    """Return the words of a stat that found `path`, a name that should not
    exist."""
    return f"missing name {path} existed"


def _found_during(probed: int, found: list[str]) -> str | None:
    """Return the words of the names of `found`, which this rank's stats found
    among the `probed` missing names of its phase, or None when it found none."""
    if not found:
        return None
    return (
        f"{len(found)} of {probed} missing names existed during the phase, first "
        f"{found[0]}"
    )


def _hot_gone(hot: str, size: int | None) -> str | None:
    """Return the words of the hot file `hot` when its stat found no file, `size`
    None, or None when it found one."""
    return f"{hot} is missing" if size is None else None


def _expect_payload(
    directory: str, names: Sequence[str], size: int, seed: int, check: Check
) -> set[str]:
    """Record by `check` whether each of `names` in `directory` holds `size` bytes
    equal to `_payload(size, seed)`: first whether their sizes are `size`, as one
    judgment of every size read, then each file's bytes as one read, only when
    every size is right and `size` is above 0. A storage error of a `stat`,
    `open`, or `read` leaves its file unread, unless the bytes a read
    returned before it already differ from the payload, which is wrong
    data beside the error, and the files after it are still checked. A
    close that fails after a read counts as a fault, and the file is
    still checked. A `stat` that raises leaves the sizes before it judged.
    Return the names whose `stat_size` returned a size."""
    sizes: dict[str, int] = {}
    payload = _payload(size, seed)

    def wrong_size(_: object) -> str | None:
        wrong = [n for n, got in sizes.items() if got != size]
        if not wrong:
            return None
        return (
            f"{len(wrong)} of {len(sizes)} files are not {size} bytes, "
            f"first {directory}/{wrong[0]} with {sizes[wrong[0]]}"
        )

    done = 0
    try:
        for n in names:
            got_size = stat_size(f"{directory}/{n}")
            if isinstance(got_size, Fault):
                check.read(got_size, _holds, "verify")
            else:
                sizes[n] = got_size
            done += 1
    finally:
        last = done < len(names) or payload is None or wrong_size(None) is not None
        check.read(sizes, wrong_size, "verify", reads=len(sizes) if last else 0)
        check.skip(len(names) - done)
    if last or payload is None:
        return set(sizes)
    want, got = bytes(payload), memoryview(bytearray(size))

    def differs(path: str, read: int) -> str | None:
        if read != size:
            return f"{path} read {read} of {size} bytes"
        return None if bytes(got) == want else f"{path} differs from the seeded payload"

    def prefix(path: str, held: bytes) -> str | None:
        return (
            None if want.startswith(held) else f"{path} differs from the seeded payload"
        )

    left = len(sizes)
    try:
        for n in sizes:
            path = f"{directory}/{n}"
            read, shut = read_into_and_close(path, got)
            check.met(shut, "verify")
            check.read(
                read, partial(differs, path), "verify", prefix=partial(prefix, path)
            )
            left -= 1
    finally:
        check.skip(left)
    return set(sizes)


def _verify_files(
    ctx: VerifyContext,
    layout: Layout,
    names: Sequence[str],
    expected: Sequence[str],
    size: int,
) -> set[str]:
    """Record by one check whether this rank's entries in `layout.dir`, looked up
    among `names`, are exactly `expected`, regular files that each hold `size`
    bytes of the rank's payload, counting each expected file as one read. A
    storage error of a lookup or a read leaves its file unread, and verify checks
    the other files. Return the names whose sizes verify read, or an empty set
    when the entries do not match."""
    check = ctx.check("verify")
    found, matched = layout.found(check, names, set(expected), "f", False)
    if matched:
        readable = [n for n in expected if n not in found[1]]
        return _expect_payload(layout.dir, readable, size, ctx.rank.rank, check)
    return set()


def _rmdir(path: str | Path) -> None:
    """Remove the directory `path`, ignoring ENOTEMPTY. A name in it that no rank
    made, such as the .nfs file an NFS client leaves for a file still open, keeps
    the directory. The runner's removal of the workdir, or the client once the file
    closes, removes it later, so teardown never fails on it."""
    try:
        os.rmdir(path)
    except OSError as err:
        if err.errno != errno.ENOTEMPTY:
            raise


def _teardown(
    ctx: RunContext,
    layout: Layout,
    files: Iterable[str],
    dirs: Iterable[str] = (),
    rank0_unlinks: Sequence[str] = (),
    root: Path | None = None,
) -> None:
    """Unlink `files`, then remove `dirs` in order, children before parents. These
    are the entries the rank may have created, and one already gone counts as
    removed. It lists no directory, so its cost does not grow with the other ranks'
    entries. Under `per_rank` the rank then removes its directory. Under `shared`,
    or with `root`, every rank then meets at a barrier. Only after it does rank 0
    unlink `rank0_unlinks`, remove `shared/` under `shared`, and then remove `root`,
    a directory of the run that holds the layout directories, so rank 0 never races
    another rank's removals."""
    meets = layout.shared or root is not None
    last = False
    try:
        for path in files:
            with suppress(FileNotFoundError):
                os.unlink(path)
        for path in dirs:
            with suppress(FileNotFoundError):
                _rmdir(path)
        if not layout.shared:
            _rmdir(layout.dir)
    finally:
        if meets:
            # Every rank meets here, failed or not, or the runner's next
            # collective would pair with this barrier. After a lost rank the
            # runner removes the workdir itself.
            with suppress(RankLost):
                ctx.comm.barrier()
                last = ctx.rank.rank == 0
    if last and layout.shared:
        for name in rank0_unlinks:
            os.unlink(f"{layout.dir}/{name}")
        _rmdir(layout.dir)
    if last and root is not None:
        _rmdir(root)


class CreateScenario:
    """Create files, empty or of `file_size` seeded bytes.

    An op is `os.open` with `O_WRONLY | O_CREAT | O_EXCL`, then, when `file_size` is
    above 0, one `write_full` of `file_size` bytes of the seeded stream of the rank's
    number, then the `durability` action. With `api=fsspec` the op is `fs.open(path,
    "xb")`, then, when `file_size` is above 0, one `write` and one `flush`, then the
    `durability` action on the file object. The op's bytes are the bytes written. The
    files follow the `per_rank` or `shared` entry layout that `layout` names. Verify
    fails the run with `verify_mismatch` (exit 4) unless the rank holds exactly the
    files its ops created, each a regular file of `file_size` bytes that equal the
    seeded payload, and teardown removes them.

    See the benchmark page.
    """

    name: ClassVar[str] = "metadata.create"
    version: ClassVar[int] = 5
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one file create",
        synchronized=False,
        param_scale={"files_per_rank": "per_rank", "file_size": "per_rank"},
    )
    Params = CreateParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._payload: memoryview | None = None
        self._fs: Any = None
        self._done = 0

    def phases(self, params: CreateParams) -> list[PhaseSpec]:
        return _phase("create", params.files_per_rank, params.duration_s)

    def setup(self, ctx: RunContext, params: CreateParams) -> None:
        layout = Layout.of(ctx, params.layout)
        layout.make_dir()
        _cache_layout(ctx, layout, self.phases(params))
        if params.durability is Durability.NONE:
            reserve_fds(params.files_per_rank, "files_per_rank")
        if params.api == "fsspec":
            self._fs = local_fsspec()
        self._payload = _payload(params.file_size, ctx.rank.rank)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: CreateParams, rec: Recorder
    ) -> None:
        layout = Layout.of(ctx, params.layout)
        payload, fs = self._payload, self._fs
        durability = params.durability
        if params.api == "posix":
            for i in op_range(phase.iterations, phase, ctx):
                path = layout.path(i)
                # Counted before the op, so teardown also removes a file whose
                # write failed. Verify runs only after every op succeeded.
                self._done = i + 1
                with rec.op(0, path) as op:
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                    if payload is not None:
                        with closing_on_error(fd):
                            op.set_bytes(write_full(fd, payload))
                    apply_durability(fd, durability, path)
                if durability is Durability.NONE:
                    ctx.defer_close(fd)
        else:
            for i in op_range(phase.iterations, phase, ctx):
                path = layout.path(i)
                self._done = i + 1
                with rec.op(0, path) as op:
                    f = fs.open(path, "xb")
                    flushed = payload is None
                    try:
                        if payload is not None:
                            op.set_bytes(f.write(payload))
                            # The file object buffers writes (io.BufferedWriter),
                            # so without `flush` a small file reaches the kernel
                            # only at close, which under `none` runs after the phase.
                            f.flush()
                            flushed = True
                        if durability is Durability.FSYNC:
                            try:
                                os.fsync(f.fileno())
                            except OSError as err:
                                text = classify(err, "fsync", path).text
                                raise IoError(text) from err
                    except BaseException as err:
                        shut = close_file(f, path, None if flushed else err)
                        if shut is not None:
                            raise close_failed(err, shut)
                        raise
                    if durability is not Durability.NONE:
                        _end_create(f, path)
                if durability is Durability.NONE:
                    ctx.defer_call(partial(_end_create, f, path))
        if params.fsync_dir:
            rec.end_ops()
            _fsync_dir(layout.dir)

    def verify(self, ctx: VerifyContext, params: CreateParams) -> None:
        layout = Layout.of(ctx, params.layout)
        last = min(self._done + 1, params.files_per_rank)
        names = [layout.name(i) for i in range(last)]
        _verify_files(ctx, layout, names, names[: self._done], params.file_size)

    def teardown(self, ctx: RunContext, params: CreateParams) -> None:
        layout = Layout.of(ctx, params.layout)
        _teardown(ctx, layout, [layout.path(i) for i in range(self._done)])


class StatScenario:
    """Stat files, or with `hot` open and close one shared file.

    An op is one `os.stat` of the rank's next file, or of the next file of rank
    `(r + stat_peer) % world_size`. Setup creates `files_per_rank` files per rank,
    untimed, under `<target>/prism-stat-<run_id>` when `stat_peer` is above 0 or
    `revisit_s` is set, and in the workdir otherwise. With `revisit_s`, each
    interval s gives a phase `warm-<s>` and then a phase `stat-<s>`, and an op stats
    a file at its due time. With `hot=true`, rank 0 creates one empty file, and an
    op of the phase `open` opens and closes it. With `names=missing`, setup creates
    no file, and an op stats a name `m<i:07d>` that does not exist, whose ENOENT is
    the op's result. Verify fails the run with `verify_mismatch` (exit 4) when one
    of the rank's files is missing, is not a regular file, or differs from the
    seeded payload, when the hot file is missing, or under `names=missing` when a
    stat found its name or the rank's directory holds an entry it should not. A
    failed close of the hot file raises `IoError` (`io_error`, exit 4).

    See the benchmark page.
    """

    name: ClassVar[str] = "metadata.stat"
    version: ClassVar[int] = 5
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one file stat, which the client attribute cache can serve",
        phase_op_unit={"open": "one open and close of the shared file"},
        synchronized=False,
        param_scale={"files_per_rank": "per_rank"},
    )
    Params = StatParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._probed = 0
        self._found: list[str] = []
        self._warm_end = 0

    def phases(self, params: StatParams) -> list[PhaseSpec]:
        if params.hot:
            [phase] = _phase("open", params.files_per_rank, params.duration_s)
            return [replace(phase, aligned_start=True)]
        if params.revisit_s is None:
            return _phase("stat", params.files_per_rank, params.duration_s)
        files, specs = params.files_per_rank, []
        for s in params.revisit_s:
            # The warmup's three rounds start one interval in, so both phases last
            # four intervals.
            stonewall_ns = _REVISIT_ROUNDS * round(s * 10**9)
            specs += [
                PhaseSpec(
                    f"warm-{s:g}",
                    SpanKind.WARMUP,
                    CachePolicy.AS_IS,
                    _WARM_ROUNDS * files,
                    stonewall_ns,
                ),
                PhaseSpec(
                    f"stat-{s:g}",
                    SpanKind.MEASURED,
                    CachePolicy.AS_IS,
                    _REVISIT_ROUNDS * files,
                    stonewall_ns,
                ),
            ]
        return specs

    @staticmethod
    def _root(ctx: VerifyContext, params: StatParams) -> Path:
        if params.stat_peer or params.revisit_s is not None:
            return ctx.target / f"prism-stat-{ctx.run_id}"
        return ctx.workdir

    @classmethod
    def _peer(cls, ctx: VerifyContext, params: StatParams) -> Layout:
        """Return the layout of rank `(r + stat_peer) % world_size`, whose files or
        missing names rank r stats."""
        peer = (ctx.rank.rank + params.stat_peer) % ctx.rank.world_size
        return Layout.at(cls._root(ctx, params), params.layout, peer)

    def setup(self, ctx: RunContext, params: StatParams) -> None:
        root = self._root(ctx, params)
        layout = Layout.at(root, params.layout, ctx.rank.rank)
        # All but the first rank get EEXIST, and every rank does for the workdir.
        with suppress(FileExistsError):
            os.mkdir(root)
        layout.make_dir()
        _cache_layout(ctx, layout, self.phases(params))
        if params.names == "missing":
            return
        if not params.hot:
            names = map(layout.name, range(params.files_per_rank))
            _make_files(layout.dir, names, params.file_size, ctx.rank.rank)
            return
        if ctx.rank.rank == 0:
            _make_files(layout.dir, ["hot"], 0, 0)
        close_named(os.open(layout.dir, os.O_RDONLY), layout.dir)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: StatParams, rec: Recorder
    ) -> None:
        layout = self._peer(ctx, params)
        if params.hot:
            hot = f"{layout.dir}/hot"
            for _ in op_range(phase.iterations, phase, ctx):
                with rec.op(0, hot):
                    shut = close_fault(os.open(hot, os.O_RDONLY), hot)
                    if shut is not None:
                        raise IoError(shut.text)
        elif params.revisit_s is not None:
            self._run_revisit(phase, ctx, params, rec, layout)
        elif params.names == "missing":
            # The phase's one check of the names it found, made at the first.
            existed: Check | None = None
            for i in op_range(phase.iterations, phase, ctx):
                path = layout.path(i, "m")
                self._probed = i + 1
                with rec.op(0, path):
                    try:
                        os.stat(path)
                        found = True
                    except FileNotFoundError:
                        found = False
                if found:
                    self._found.append(path)
                    existed = existed or ctx.check(phase.name)
                    existed.read(path, _existed)
        else:
            for i in op_range(phase.iterations, phase, ctx):
                path = layout.path(i)
                with rec.op(0, path):
                    os.stat(path)

    def _run_revisit(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: StatParams,
        rec: Recorder,
        layout: Layout,
    ) -> None:
        """Stat each of the rank's files once a round, each at its due time and in
        one `rec.op` span, and keep the phase's `RevisitTally`. File i of round r
        is due `r * interval + i * interval / files` after `t0`, one interval later
        in the warmup. The rank starts no stat but the first at or after the
        stonewall, then sleeps until it, so the next phase's first round follows
        this one's last by an interval plus the runner's boundary."""
        assert phase.stonewall_ns is not None
        clock, files = ctx.clock, params.files_per_rank
        warm = phase.kind is SpanKind.WARMUP
        interval = phase.stonewall_ns // _REVISIT_ROUNDS
        gap = interval // files
        response: list[int] = []
        late = 0
        t0 = rec.t0_ns
        start_of_rounds = t0 + interval if warm else t0
        stop = t0 + phase.stonewall_ns
        for j in op_range(phase.iterations, phase, ctx):
            i = j % files
            due = start_of_rounds + j // files * interval + i * interval // files
            if (wait := due - clock.now_ns()) > 0:
                ctx.sleep(wait)
            start = clock.now_ns()
            if j and start >= stop:
                break
            if start - due > gap:
                late += 1
            path = layout.path(i)
            with rec.op(0, path):
                os.stat(path)
            response.append(clock.now_ns() - due)
        if (rest := stop - clock.now_ns()) > 0:
            ctx.sleep(rest)
        if warm:
            self._warm_end = stop
        tally = partial(
            RevisitTally,
            interval_s=interval / 10**9,
            rounds=phase.iterations // files,
            due=phase.iterations,
            late=late,
            response_ns=response,
            bridge_ns=None if warm else t0 - self._warm_end,
        )
        # Validating every stat's times is work, so it waits until after `t1`.
        ctx.defer_call(lambda: ctx.keep_revisit(phase.name, tally()))

    def verify(self, ctx: VerifyContext, params: StatParams) -> None:
        if params.names == "missing":
            if self._found:
                judge = partial(_found_during, self._probed)
                ctx.check("verify").read(self._found, judge)
                # The lookups below would find the same names again, in other words.
                return
            peer = self._peer(ctx, params)
            names = [peer.name(i, "m") for i in range(self._probed)]
            _verify_files(ctx, peer, names, [], 0)
            return
        layout = Layout.at(self._root(ctx, params), params.layout, ctx.rank.rank)
        files = 0 if params.hot else params.files_per_rank
        expected = [layout.name(i) for i in range(files)]
        _verify_files(ctx, layout, expected, expected, params.file_size)
        if params.hot:
            hot = f"{layout.dir}/hot"
            size = stat_size(hot)
            gone = missing(size)
            check = ctx.check("verify")
            check.read(None if gone else size, partial(_hot_gone, hot), "verify")

    def teardown(self, ctx: RunContext, params: StatParams) -> None:
        root = self._root(ctx, params)
        layout = Layout.at(root, params.layout, ctx.rank.rank)
        if params.hot:
            _teardown(ctx, layout, [], rank0_unlinks=["hot"])
        else:
            files = 0 if params.names == "missing" else params.files_per_rank
            _teardown(ctx, layout, map(layout.path, range(files)))
        if root == ctx.workdir:
            return
        # The last rank to get here finds the root empty, so no rank waits.
        try:
            os.rmdir(root)
        except OSError as err:
            if err.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
                raise


SCAN_MANIFEST = "prism-list-dataset.json"


class ScanManifest(BaseModel):
    """The content of `prism-list-dataset.json` in the layout directory of a kept scan
    dataset: the params that fix each directory's entries, and `dirs`, the count of
    directories `d0000000` onward that hold all of them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entries_per_dir: int
    file_size: int
    dirs: int


def _counted_dirs(directory: str, params: ListParams) -> int:
    """Return the `dirs` of the scan manifest in `directory`, or 0 when it has none.
    Raises `ContextConflict` (kind `context_conflict`, exit 2) when the manifest is
    not a `ScanManifest`, or when its `entries_per_dir` or `file_size` differs from
    the run's, and `IoError` as `read_existing` does on a storage error of its
    read, a failed close included."""
    path = f"{directory}/{SCAN_MANIFEST}"
    if (text := read_existing(path)) is None:
        return 0
    try:
        found = ScanManifest.model_validate_json(text)
    except ValidationError as err:
        raise ContextConflict(f"{path} is not a scan manifest: {err}") from err
    for field in ("entries_per_dir", "file_size"):
        if getattr(found, field) != getattr(params, field):
            raise ContextConflict(
                f"{path} holds {field}={getattr(found, field)}, but this run has "
                f"{field}={getattr(params, field)}"
            )
    return found.dirs


def _save_manifest(directory: str, doc: ScanManifest) -> None:
    """Write `doc` as the scan manifest of `directory`, by a temp file renamed over
    the old one, so a reader sees the old or the new file."""
    path = f"{directory}/{SCAN_MANIFEST}"
    write_whole(f"{path}.tmp", doc.model_dump_json(indent=2).encode())
    os.replace(f"{path}.tmp", path)


class ListScenario:
    """List directories, each with one `os.scandir` drained to the end.

    An op lists one directory, and with `stat_entries` also stats every entry it
    listed. With `api=fsspec` the op is one `fs.ls(path, detail=False)`, then with
    `stat_entries` one `fs.info` per listed path. Setup creates `files_per_rank`
    files in the rank's directory, untimed, or with `tree_depth` above 0 a tree of
    `fanout` subdirectories per level with the files in its leaves. The runner's
    walk before the phase lists the rank's own directories, or `shared`, on its
    node, so the client's cache can serve the entries of every timed listing.

    With `scan_rate`, an op is one paced scan of the scan dataset instead. It holds
    `dirs` directories `d<j:07d>`, each of `entries_per_dir` files `f<i:07d>`. They
    are in `<root>/rank-<r:05d>` under `per_rank` and in `<root>/shared` under
    `shared`. `<root>` is `dataset_dir` under the target, or else
    `<target>/prism-list-<run_id>`. It lies outside the workdir. The rank names no
    tree there, so the runner lists none of it before the phase.

    Without `scan_rate`, verify fails the run with `verify_mismatch` (exit 4) unless every listing saw the expected entry count and the rank's directory holds exactly what setup made, a deeper directory of a tree being checked only by the counts its listings saw. Under `layout=shared` it looks up each name setup made and lists no directory, so it misses an entry under any other name. With `scan_rate`, it fails the run unless every scan saw the expected entry count and each directory the rank scanned, and under `dataset_dir` each directory the run built, holds exactly its files. A manifest of another `entries_per_dir` or `file_size`, or a `dataset_dir` on another mount than the target, fails setup with `context_conflict` (exit 2).

    See the benchmark page.
    """

    name: ClassVar[str] = "metadata.list"
    version: ClassVar[int] = 6
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit=(
            "one directory scan, a full listing of one directory, which the client "
            "directory cache can serve"
        ),
        synchronized=False,
        param_scale={
            "files_per_rank": "per_rank",
            "listings": "per_rank",
            "tree_depth": "per_rank",
            "fanout": "per_rank",
            "entries_per_dir": "total",
            "scan_rate": "total",
        },
    )
    Params = ListParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._dirs: list[str] = []
        self._seen: list[set[int]] = []
        self._want: list[int] = []
        self._fs: Any = None
        self._built: list[str] = []
        self._names: list[str] = []
        self._counted = 0
        self._dues: list[int] = []
        self._order: list[int] = []
        self._differs: dict[str, Check] = {}

    def phases(self, params: ListParams) -> list[PhaseSpec]:
        if params.scan_rate is not None:
            return _phase("list", _scan_count(params), params.duration_s)
        dirs = sum(params.fanout**i for i in range(params.tree_depth + 1))
        return _phase("list", params.listings * dirs, params.duration_s)

    def setup(self, ctx: RunContext, params: ListParams) -> None:
        if params.scan_rate is not None:
            self._setup_scans(ctx, params)
            return
        layout = Layout.of(ctx, params.layout)
        layout.make_dir()
        _cache_layout(ctx, layout, self.phases(params))
        if params.api == "fsspec":
            self._fs = local_fsspec()
        tree = _tree(layout.dir, layout.prefix, params.fanout, params.tree_depth)
        self._dirs = dirs = [layout.dir, *tree]
        self._seen = [set() for _ in dirs]
        inner = len(dirs) - params.fanout**params.tree_depth
        files = params.files_per_rank * (ctx.rank.world_size if layout.shared else 1)
        self._want = [params.fanout if d < inner else files for d in range(len(dirs))]
        for path in dirs[1:]:
            os.mkdir(path)
        names = [layout.name(i) for i in range(params.files_per_rank)]
        for leaf in dirs[inner:]:
            _make_files(leaf, names, params.file_size, ctx.rank.rank)

    @staticmethod
    def _root(ctx: VerifyContext, params: ListParams) -> Path:
        if params.dataset_dir is None:
            return ctx.target / f"prism-list-{ctx.run_id}"
        return ctx.target / params.dataset_dir

    def _layout(self, ctx: VerifyContext, params: ListParams) -> Layout:
        return Layout.at(self._root(ctx, params), params.layout, ctx.rank.rank)

    def _setup_scans(self, ctx: RunContext, params: ListParams) -> None:
        rank, world = ctx.rank.rank, ctx.rank.world_size
        rate, size, dirs = params.scan_rate, params.entries_per_dir, params.dirs
        assert rate is not None and size is not None and dirs is not None
        layout = self._layout(ctx, params)
        _cache_layout(ctx, layout, self.phases(params))
        n = _scan_count(params)
        jobs = range(rank, n, world)
        if params.dataset_dir is not None:
            root = str(self._root(ctx, params))
            check_on_target("dataset_dir", root, str(ctx.target))
            os.makedirs(os.path.dirname(layout.dir), exist_ok=True)
        else:
            # All but the first rank get EEXIST.
            with suppress(FileExistsError):
                os.mkdir(os.path.dirname(layout.dir))
        layout.make_dir()
        # Under `shared` every rank lists one set, so the job's scans must fit in it.
        scans, who = (n, "the job") if layout.shared else (len(jobs), f"rank {rank}")
        if params.fresh and scans > dirs:
            raise UsageError(
                ErrorKind.VALIDATION,
                f"fresh needs every scan on its own directory, but {who} runs "
                f"{scans} scans over {dirs} dirs",
            )
        self._counted = _counted_dirs(layout.dir, params)
        self._dirs = [f"{layout.dir}/d{j:07d}" for j in range(dirs)]
        self._seen = [set() for _ in self._dirs]
        self._want = [size] * dirs
        self._names = [f"f{i:07d}" for i in range(size)]
        mine = range(rank, dirs, world) if layout.shared else range(dirs)
        built = [j for j in mine if j >= self._counted]
        self._built = [self._dirs[j] for j in built]
        for j in built:
            path = self._dirs[j]
            with suppress(FileExistsError):
                os.mkdir(path)
            # A directory a failed run left half built keeps what it has.
            with os.scandir(path) as listing:
                have = {e.name for e in listing}
            missing = [n for n in self._names if n not in have]
            _make_files(path, missing, params.file_size, j)
        # Exact arithmetic on the decimal rate, as in _scan_count, keeps every due
        # time below the stonewall.
        period = Fraction(10**9) / Fraction(repr(rate))
        self._dues = [int(k * period) for k in jobs]
        self._order = [(k if layout.shared else j) % dirs for j, k in enumerate(jobs)]
        if not params.fresh:
            return
        for d in self._order:
            # A change to a directory makes its NFS client drop the cached listing
            # (fs/nfs/inode.c, nfs_update_inode), so the next scan reads it again.
            os.mkdir(f"{self._dirs[d]}/.prism-fresh")
            os.rmdir(f"{self._dirs[d]}/.prism-fresh")

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ListParams, rec: Recorder
    ) -> None:
        dirs = self._dirs
        if params.scan_rate is not None:
            self._run_scans(phase, ctx, params, rec)
        elif params.api == "posix":
            for i in op_range(phase.iterations, phase, ctx):
                d = i % len(dirs)
                with rec.op(0, dirs[d]):
                    entries = list(os.scandir(dirs[d]))
                    if params.stat_entries:
                        for entry in entries:
                            os.stat(entry.path, follow_symlinks=False)
                self._saw(ctx, phase.name, d, len(entries))
        else:
            fs = self._fs
            for i in op_range(phase.iterations, phase, ctx):
                d = i % len(dirs)
                with rec.op(0, dirs[d]):
                    paths = fs.ls(dirs[d], detail=False)
                    if params.stat_entries:
                        for path in paths:
                            fs.info(path)
                self._saw(ctx, phase.name, d, len(paths))

    def _saw(self, ctx: RunContext, stage: str, d: int, n: int) -> None:
        """Keep that a listing of directory d in phase `stage` saw `n` entries, and
        record a count other than the `_want` of d as wrong data by the phase's
        one check, which the first such count makes, as `_counts_differ` words
        it. The phase window holds only the comparison for a count that
        matches, as it did before any check, so only a count that differs
        reaches the check."""
        self._seen[d].add(n)
        if n != (want := self._want[d]):
            if (check := self._differs.get(stage)) is None:
                check = self._differs[stage] = ctx.check(stage)
            check.read({n}, partial(_counts_differ, self._dirs[d], want))

    def _run_scans(
        self, phase: PhaseSpec, ctx: RunContext, params: ListParams, rec: Recorder
    ) -> None:
        """Run this rank's scans at their due times, each in one `rec.op` span, and
        keep their `ScanTally`. The rank starts no scan at or after the stonewall,
        even after a sleep that wakes late. The scan due at `t0` always runs, as
        `op_range` always yields op 0."""
        assert phase.stonewall_ns is not None and params.scan_rate is not None
        dirs, order, dues, clock = self._dirs, self._order, self._dues, ctx.clock
        response: list[int] = []
        per_entry: list[int] = []
        listed = 0
        t0 = rec.t0_ns
        stop = t0 + phase.stonewall_ns
        for j in op_range(len(dues), phase, ctx):
            due = t0 + dues[j]
            if (wait := due - clock.now_ns()) > 0:
                ctx.sleep(wait)
            start, d = clock.now_ns(), order[j]
            if due > t0 and start >= stop:
                break
            with rec.op(0, dirs[d]):
                entries = list(os.scandir(dirs[d]))
                if params.stat_entries:
                    for entry in entries:
                        os.stat(entry.path, follow_symlinks=False)
            end = clock.now_ns()
            response.append(end - due)
            # An empty listing fails verify, which runs after the tally is kept.
            if entries:
                per_entry.append((end - start) // len(entries))
            self._saw(ctx, phase.name, d, len(entries))
            listed += len(entries)
        if (rest := stop - clock.now_ns()) > 0:
            ctx.sleep(rest)
        tally = partial(
            ScanTally,
            scan_rate=params.scan_rate,
            due=len(dues),
            entries=listed,
            response_ns=response,
            per_entry_ns=per_entry,
        )
        # Validating every scan's times is work, so it waits until after `t1`.
        ctx.defer_call(lambda: ctx.keep_scans(phase.name, tally()))

    def verify(self, ctx: VerifyContext, params: ListParams) -> None:
        if params.scan_rate is not None:
            self._verify_scans(ctx, params)
            return
        layout = Layout.of(ctx, params.layout)
        dirs = self._dirs
        if params.tree_depth:
            top = [os.path.basename(p) for p in dirs[1 : 1 + params.fanout]]
        else:
            top = [layout.name(i) for i in range(params.files_per_rank)]
        kind: Kind = "d" if params.tree_depth else "f"
        check = ctx.check("verify", unit="entries")
        _, matched = layout.found(check, top, set(top), kind, True)
        # An entry check that fails names the entry, which a count does not. It
        # reads only the top directory, so a foreign name deeper in a tree still
        # fails by a count, which names its directory.
        if matched:
            _judge_counts(check, dirs, self._seen, self._want)

    def _verify_scans(self, ctx: VerifyContext, params: ListParams) -> None:
        """Check every scan's count and that each scanned directory still holds
        exactly its files, and queue the manifest of a kept dataset that grew,
        written by its one owner."""
        check = ctx.check("verify", unit="entries")
        names = set(self._names)
        listed = [self._dirs[d] for d in sorted(set(self._order))]
        if params.dataset_dir is not None:
            # The manifest counts every directory this run built, read or not.
            scanned = set(listed)
            listed += [path for path in self._built if path not in scanned]
        matched = True
        left = len(listed)
        try:
            for path in listed:
                left -= 1
                matched = _listed_kinds(path, names, check) and matched
        finally:
            check.skip(left * len(names))
        # An entry check that fails names the entry, which a count does not.
        if matched:
            _judge_counts(check, self._dirs, self._seen, self._want)
        layout = self._layout(ctx, params)
        owner = not layout.shared or ctx.rank.rank == 0
        kept = params.dataset_dir is not None
        if kept and owner and len(self._dirs) > self._counted:
            doc = ScanManifest(
                entries_per_dir=len(self._names),
                file_size=params.file_size,
                dirs=len(self._dirs),
            )
            ctx.after_verify(partial(_save_manifest, layout.dir, doc))

    def teardown(self, ctx: RunContext, params: ListParams) -> None:
        if params.scan_rate is not None:
            if params.dataset_dir is None:
                files = [f"{d}/{n}" for d in self._built for n in self._names]
                layout = self._layout(ctx, params)
                root = self._root(ctx, params)
                _teardown(ctx, layout, files, self._built, root=root)
            return
        layout = Layout.of(ctx, params.layout)
        dirs = self._dirs
        names = [layout.name(i) for i in range(params.files_per_rank)]
        leaves = dirs[len(dirs) - params.fanout**params.tree_depth :]
        files = [f"{leaf}/{name}" for leaf in leaves for name in names]
        _teardown(ctx, layout, files, reversed(dirs[1:]))


def _scan_count(params: ListParams) -> int:
    """Return the scans of the job: each k from 0 whose due time, `k / scan_rate`
    seconds, comes before the stonewall of `round(duration_s * 10**9)` ns, so
    `ceil(scan_rate * stonewall_ns / 10**9)` in exact arithmetic on the decimal
    `scan_rate`."""
    assert params.scan_rate is not None and params.duration_s is not None
    stonewall_ns = round(params.duration_s * 10**9)
    # The float nearest 1.1 is a little larger than 1.1, so at 1.1 scans/s its exact
    # value would add a scan due 1 ns before a 10 s stonewall. A float's repr is the
    # shortest decimal that reads back as it (Python docs, Floating-Point Arithmetic).
    return math.ceil(Fraction(repr(params.scan_rate)) * stonewall_ns / 10**9)


class _FileMutation:
    """The lifecycle `metadata.rename` and `metadata.delete` share: `files_per_rank`
    files made untimed, one `_mutate`, or `_mutate_fsspec` under `api=fsspec`, per
    op, and the optional directory fsync."""

    name: ClassVar[str]
    _phase_name: ClassVar[str]
    Params = MutateParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._done = 0
        self._fs: Any = None

    def _mutate(self, path: str) -> None:
        raise NotImplementedError

    def _mutate_fsspec(self, path: str) -> None:
        raise NotImplementedError

    def phases(self, params: MutateParams) -> list[PhaseSpec]:
        return _phase(self._phase_name, params.files_per_rank, params.duration_s)

    def setup(self, ctx: RunContext, params: MutateParams) -> None:
        layout = Layout.of(ctx, params.layout)
        layout.make_dir()
        _cache_layout(ctx, layout, self.phases(params))
        if params.api == "fsspec":
            self._fs = local_fsspec()
        names = map(layout.name, range(params.files_per_rank))
        _make_files(layout.dir, names, params.file_size, ctx.rank.rank)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: MutateParams, rec: Recorder
    ) -> None:
        layout = Layout.of(ctx, params.layout)
        mutate = self._mutate if params.api == "posix" else self._mutate_fsspec
        for i in op_range(phase.iterations, phase, ctx):
            path = layout.path(i)
            with rec.op(0, path):
                mutate(path)
            self._done = i + 1
        if params.fsync_dir:
            rec.end_ops()
            _fsync_dir(layout.dir)

    def _left(self, layout: Layout, params: MutateParams) -> list[str]:
        """Return the paths of the rank's files once its ops ran."""
        raise NotImplementedError

    def teardown(self, ctx: RunContext, params: MutateParams) -> None:
        layout = Layout.of(ctx, params.layout)
        _teardown(ctx, layout, self._left(layout, params))


class RenameScenario(_FileMutation):
    """Rename files from `<name>` to `<name>.renamed` in their directory.

    Setup creates `files_per_rank` files of `file_size` bytes, untimed. An op is one
    `os.rename`, or one `fs.mv` with `api=fsspec`. With `fsync_dir`, the phase fsyncs
    the directory once after the last op, inside the phase and outside every op. Verify
    fails the run with `verify_mismatch` (exit 4) unless the files the rank's ops
    reached carry the suffix, the rest do not, and every file is a regular file of
    `file_size` bytes that equal the seeded payload. Under `shared`, verify looks up
    each name setup made and lists no directory. Under `api=fsspec`, where `fs.mv`
    copies the file and unlinks the old name when `os.rename` raises, setup records
    each file's device and inode. Verify stats again each renamed file whose size it
    read and fails the run with `io_error` (exit 4) when its device or inode differs.
    Teardown removes them all.

    See the benchmark page.
    """

    name: ClassVar[str] = "metadata.rename"
    version: ClassVar[int] = 3
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one file rename",
        synchronized=False,
        param_scale={"files_per_rank": "per_rank"},
    )
    _phase_name: ClassVar[str] = "rename"

    def __init__(self) -> None:
        super().__init__()
        self._ids: list[tuple[int, int]] = []

    def setup(self, ctx: RunContext, params: MutateParams) -> None:
        super().setup(ctx, params)
        if params.api != "fsspec":
            return
        layout = Layout.of(ctx, params.layout)
        ids = []
        for i in range(params.files_per_rank):
            path = layout.path(i)
            try:
                st = os.stat(path)
            except OSError as err:
                raise IoError(classify(err, "stat", path).text) from err
            ids.append((st.st_dev, st.st_ino))
        self._ids = ids

    def _mutate(self, path: str) -> None:
        os.rename(path, f"{path}.renamed")

    def _mutate_fsspec(self, path: str) -> None:
        self._fs.mv(path, f"{path}.renamed")

    def _left(self, layout: Layout, params: MutateParams) -> list[str]:
        return [
            layout.path(i) + (".renamed" if i < self._done else "")
            for i in range(params.files_per_rank)
        ]

    def verify(self, ctx: VerifyContext, params: MutateParams) -> None:
        layout = Layout.of(ctx, params.layout)
        names = [layout.name(i) for i in range(params.files_per_rank)]
        expected = [n + ".renamed" for n in names[: self._done]] + names[self._done :]
        known = [*names, *(n + ".renamed" for n in names)]
        sized_names = _verify_files(ctx, layout, known, expected, params.file_size)
        if params.api != "fsspec":
            return
        check = ctx.check("verify")
        for i in range(self._done):
            if expected[i] not in sized_names:
                continue
            src = layout.path(i)
            dst = src + ".renamed"
            try:
                st = os.stat(dst)
            except OSError as err:
                check.met(classify(err, "stat", dst), "verify")
                continue
            dev, ino = self._ids[i]
            # fs.mv calls shutil.move, which copies and unlinks on any os.rename
            # OSError (CPython Lib/shutil.py, move).
            if (st.st_dev, st.st_ino) != (dev, ino):
                raise IoError(
                    f"rename of {src} to {dst} fell back to copy and unlink: "
                    f"{src} was device {dev} inode {ino} and "
                    f"{dst} is device {st.st_dev} inode {st.st_ino}"
                )


class DeleteScenario(_FileMutation):
    """Delete files.

    Setup creates `files_per_rank` files of `file_size` bytes, untimed. An op is one
    `os.unlink`, or one `fs.rm` with `api=fsspec`. With `fsync_dir`, the phase fsyncs
    the directory once after the last op, inside the phase and outside every op. Verify
    fails the run with `verify_mismatch` (exit 4) unless the files the rank's ops
    reached are gone and the rest remain, each a regular file of `file_size` bytes that
    equal the seeded payload. Under `shared`, verify looks up each name setup made and
    lists no directory. Teardown removes the rest.

    See the benchmark page.
    """

    name: ClassVar[str] = "metadata.delete"
    version: ClassVar[int] = 3
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one file delete",
        synchronized=False,
        param_scale={"files_per_rank": "per_rank"},
    )
    _phase_name: ClassVar[str] = "delete"

    def _mutate(self, path: str) -> None:
        os.unlink(path)

    def _mutate_fsspec(self, path: str) -> None:
        self._fs.rm(path)

    def _left(self, layout: Layout, params: MutateParams) -> list[str]:
        return [layout.path(i) for i in range(self._done, params.files_per_rank)]

    def verify(self, ctx: VerifyContext, params: MutateParams) -> None:
        layout = Layout.of(ctx, params.layout)
        names = [layout.name(i) for i in range(params.files_per_rank)]
        _verify_files(ctx, layout, names, names[self._done :], params.file_size)


class MkdirScenario:
    """Create directories.

    An op is one `os.mkdir` of `d<i:07d>` in the rank's directory, `files_per_rank`
    times. With `fsync_dir`, the phase fsyncs the parent once after the last op, inside
    the phase and outside every op. Verify fails the run with `verify_mismatch`
    (exit 4) unless the rank holds exactly the directories its ops created, and
    teardown removes them. Under `shared`, verify looks up each name the rank's ops
    reached and the first name they did not reach, and lists no directory.

    See the benchmark page.
    """

    name: ClassVar[str] = "metadata.mkdir"
    version: ClassVar[int] = 5
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one directory create",
        synchronized=False,
        param_scale={"files_per_rank": "per_rank"},
    )
    Params = MkdirParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._done = 0

    def phases(self, params: MkdirParams) -> list[PhaseSpec]:
        return _phase("mkdir", params.files_per_rank, params.duration_s)

    def setup(self, ctx: RunContext, params: MkdirParams) -> None:
        layout = Layout.of(ctx, params.layout)
        layout.make_dir()
        _cache_layout(ctx, layout, self.phases(params))

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: MkdirParams, rec: Recorder
    ) -> None:
        layout = Layout.of(ctx, params.layout)
        for i in op_range(phase.iterations, phase, ctx):
            path = layout.path(i, "d")
            with rec.op(0, path):
                os.mkdir(path)
            self._done = i + 1
        if params.fsync_dir:
            rec.end_ops()
            _fsync_dir(layout.dir)

    def verify(self, ctx: VerifyContext, params: MkdirParams) -> None:
        layout = Layout.of(ctx, params.layout)
        last = min(self._done + 1, params.files_per_rank)
        names = [layout.name(i, "d") for i in range(last)]
        check = ctx.check("verify", unit="entries")
        layout.found(check, names, set(names[: self._done]), "d", True)

    def teardown(self, ctx: RunContext, params: MkdirParams) -> None:
        layout = Layout.of(ctx, params.layout)
        dirs = [layout.path(i, "d") for i in range(self._done)]
        _teardown(ctx, layout, [], dirs)


class MkdirTreeScenario:
    """Create a directory tree breadth first.

    An op is one `os.mkdir`. The tree has `fanout` subdirectories `d<j>` in each
    directory, to `tree_depth` levels below the rank's directory, so each rank runs
    `sum(fanout**d for d in range(1, tree_depth + 1))` ops, 84 at the defaults. With
    `fsync_dir`, the phase fsyncs each directory that gained an entry once after the
    last op, the deepest first, inside the phase and outside every op: the rank's
    directory and every directory above the last level, 21 at the defaults, or only the
    parents of the directories made before a stonewall. Setup builds the list of paths,
    so the phase builds none. Verify fails the run with `verify_mismatch` (exit 4)
    unless the rank's tree holds exactly the directories its ops created, and
    teardown removes them. Under `shared`, verify looks up each path the rank's ops
    reached and the first path they did not reach, and lists no directory.

    See the benchmark page.
    """

    name: ClassVar[str] = "metadata.mkdir_tree"
    version: ClassVar[int] = 5
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one directory create",
        synchronized=False,
        param_scale={"tree_depth": "per_rank", "fanout": "per_rank"},
    )
    Params = MkdirTreeParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._paths: list[str] = []
        self._done = 0

    def phases(self, params: MkdirTreeParams) -> list[PhaseSpec]:
        dirs = sum(params.fanout**d for d in range(1, params.tree_depth + 1))
        return _phase("mkdir_tree", dirs, params.duration_s)

    def setup(self, ctx: RunContext, params: MkdirTreeParams) -> None:
        layout = Layout.of(ctx, params.layout)
        layout.make_dir()
        _cache_layout(ctx, layout, self.phases(params))
        self._paths = _tree(layout.dir, layout.prefix, params.fanout, params.tree_depth)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: MkdirTreeParams, rec: Recorder
    ) -> None:
        paths = self._paths
        for i in op_range(phase.iterations, phase, ctx):
            with rec.op(0, paths[i]):
                os.mkdir(paths[i])
            self._done = i + 1
        if params.fsync_dir:
            rec.end_ops()
            # A new entry is durable once its parent is fsynced, so each directory
            # that gained one is synced, the deepest first.
            parents = dict.fromkeys(os.path.dirname(d) for d in paths[: self._done])
            for parent in reversed(parents):
                _fsync_dir(parent)

    def verify(self, ctx: VerifyContext, params: MkdirTreeParams) -> None:
        layout = Layout.of(ctx, params.layout)
        start = len(layout.dir) + 1
        names = [p[start:] for p in self._paths[: self._done + 1]]
        expected = set(names[: self._done])
        check = ctx.check("verify", unit="entries")
        if layout.shared:
            layout.found(check, names, expected, "d", True)
        else:
            _walked(check, layout.dir, names, expected)

    def teardown(self, ctx: RunContext, params: MkdirTreeParams) -> None:
        layout = Layout.of(ctx, params.layout)
        _teardown(ctx, layout, [], reversed(self._paths[: self._done]))
