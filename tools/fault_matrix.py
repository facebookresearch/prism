# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Run each benchmark once clean, once clean with each fault's extra params, once
per planted fault, and once per compound fault that its cells call for, and check
that each run ends as its cell of tests/fixtures/fault_matrix.json says, or a
compound fault's run as `compound_cell` says, its later error fired unless
tests/fixtures/compound_uncovered.json lists the run. A benchmark is a row of
tests/fixtures/smoke_params.json, a scenario or a mode row of one, such as
`workflow.git_clone@status`, which runs with the row's params.

Usage: `python tools/fault_matrix.py --out DIR [--only NAME]... [--shard K/N] [--jobs
N] [--late lead|others] [--na]`, where `--shard` runs only shard K of N of the
runs it would make, balanced by `COSTS` (`shard`), `--jobs` runs N benchmark runs at a time, one per
CPU it may run on by default, `--late` starts every phase `LATE_S` late on rank 0 or on every other
rank, so a cell whose end depends on which rank moves first fails under one of the
two, and `--na` also runs the `n/a` cells of the stored faults in file bytes. The
`n/a` cells of the call faults and of the stored faults in directory entries run
every time. Each `n/a` run must break nothing or end ok
without meeting what it broke (`verdict`). A run still going at its limit
(`run_limit_s`) is killed and fails its cell as `timed out`, and a run that ends
without a record fails it too, after the port retries (`PORT_TRIES`). Each
benchmark runs clean once more with the params `Place.params` gives a fault, if
any, before that fault's run. Each run's line prints
as soon as it and the runs before it have ended, with `failed_phase kept` when its
record keeps the readings around the phase that failed. It exits 1 when a run does
not end as its cell says, and 2 when `--only` names a benchmark it does not run, or
`--shard` is not K/N or names more shards than benchmarks.
"""

import argparse
import builtins
import ctypes
import errno
import fnmatch
import io
import json
import logging
import math
import os
import pathlib
import re
import shutil
import signal
import stat
import struct
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Literal, NamedTuple, final

import smoke
from pydantic import BaseModel, Field, TypeAdapter, model_validator

from prism_bench.cli import main as prism_main
from prism_bench.errors import ErrorKind
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.scenarios.base import RunContext
from prism_bench.scenarios.cpu import allowed_cpus
from prism_bench.storage.faults import close_named, pread_full

MATRIX = smoke.ROOT / "tests" / "fixtures" / "fault_matrix.json"
UNCOVERED = smoke.ROOT / "tests" / "fixtures" / "compound_uncovered.json"
COSTS = smoke.ROOT / "tests" / "fixtures" / "fault_matrix_costs.json"
"""The seconds that each benchmark's runs took, summed, in a shard on a runner of two
CPUs, which `shard` balances. A stale cost only unbalances the shards."""
PART_S = 300.0
"""The summed run seconds above which `shard` splits a benchmark's runs into parts,
so no one benchmark sets a shard's time on a runner of two CPUs."""
FAULT_ENV = "PRISM_FAULT"
LOG_ENV = "PRISM_FAULT_LOG"
LATE_ENV = "PRISM_FAULT_LATE"
LATE_S = 1.0
"""How late `--late` starts each phase on the ranks it names."""
ELSEWHERE = frozenset({"selftest.sleep", "workflow.conda"})
"""The benchmarks that may name the unit tests that plant their faults in place of
cells, each for the reason its row gives."""


class Place(NamedTuple):
    """Where and when the faults of a benchmark land. A stored fault lands on the
    first files or directories that `paths` names, or when None that match one of
    `globs` by their path relative to the target (`_entries`), at the start of
    phase `phase`, or at the first phase or verify that finds one when None.
    `corrupt_byte` flips the byte of the file at offset `byte`, counting from the
    end when negative, or at the offset that `byte` returns given the file's
    bytes, which breaks nothing when it returns None, or the middle one when
    None. A `reads` call fault breaks a call of rank
    `call_rank`, in phase `call_phase`, or in any phase, deferred call, or verify
    when None, to one of the calls `calls` names, such as `open` or `scandir`, or
    to any call it patches when None. Any other call fault breaks any call it
    patches of rank 0, a writer's in every benchmark that renames, in any of
    them. A call fault that `call_nth` names breaks the n-th such call instead of
    the first, such as the last round's rename, whose loss no later round hides.
    `timed` names the checks whose `checked` count depends on how the ranks'
    calls interleave, not on the params, such as reads that go on until a writer
    finishes, so `judged_fault` needs them only to judge a read, and an absorbed
    run may hold more of their violations, as a board that `publish=copyfile`
    rewrites in place tears as many reads as meet a copy part done. `beyond` maps
    a check that `timed` names to its base, a check each of whose reads it also
    judges. When the clean run judged more reads of the check than of its base, a
    run must too. `params` maps
    a fault to the params its run sets over the benchmark's smoke row, so the fault
    meets a code path that the row does not take, and the matrix runs the
    benchmark clean once more with them. `foreign_entry` never lands by `paths`.
    `entries` gives it its own globs, in place of `globs`, of the directories it
    may land in, where the first leaf of `globs` is one that no phase or verify
    lists, and a directory that one does list or judge exists, maybe only once a
    phase has made it. `copies` names, by glob, the phases whose named reads
    only copy what a later check judges, so a compound fault's read there arms
    nothing."""

    globs: tuple[str, ...] = ("*",)
    phase: str | None = None
    byte: int | Callable[[bytes], int | None] | None = None
    call_rank: int = 0
    call_phase: str | None = None
    calls: tuple[str, ...] | None = None
    timed: tuple[str, ...] = ()
    paths: tuple[str, ...] | None = None
    call_nth: Mapping[str, int] = MappingProxyType({})
    params: Mapping[str, Mapping[str, object]] = {}
    entries: tuple[str, ...] | None = None
    copies: tuple[str, ...] = ()
    beyond: Mapping[str, str] = MappingProxyType({})


def _tensor_byte(data: bytes) -> int | None:
    """Return the offset of the first byte of tensor data in the DCP shard file
    `data`, the data of the first zip member named `<archive>/data/<n>` in the
    torch.save archives that the shard holds one after another, or None when it
    holds none. torch.save stores each member uncompressed after its 30-byte local
    header, its name, and its extra field."""
    for found in re.finditer(rb"PK\x03\x04", data):
        at = found.start()
        if at + 30 > len(data):
            break
        name_len = int.from_bytes(data[at + 26 : at + 28], "little")
        extra_len = int.from_bytes(data[at + 28 : at + 30], "little")
        if re.fullmatch(rb"[^/]+/data/\d+", data[at + 30 : at + 30 + name_len]):
            return at + 30 + name_len + extra_len
    return None


def _counter_byte(data: bytes) -> int | None:
    """Return the offset of the last byte of page 2 of the SQLite database `data`,
    or None when it has no page 2. The `swarm.sqlite` schema creates its counter
    table first, so page 2 is that table's root, and its one row `(0, 0)` ends the
    page, as SQLite writes a page's cells from its end. The byte is the record
    header's serial type of `n`, 8 for the integer 0, which every transaction's
    increment and the counter check read. Bytes 16 and 17 give the page size, 1
    standing for 65536."""
    size = int.from_bytes(data[16:18], "big")
    size = 65536 if size == 1 else size
    return 2 * size - 1 if size and len(data) >= 2 * size else None


PLACES: dict[str, Place] = {
    # Each foreign_entry param below turns on a listing of the directory the
    # fault lands in that the smoke row skips.
    # Startup copies the shared source that verify judges in each workspace.
    "agent.session": Place(
        params={"foreign_entry": {"memory_scan": True}}, copies=("startup*",)
    ),
    # Verify's git status lists a workspace's untracked names; nothing lists the
    # agents' homes, the first leaves.
    "agent.tools": Place(entries=("*/agent0/ws/*",)),
    **{
        f"checkpoint.{name}": Place(byte=_tensor_byte)
        for name in ("dcp_load", "dcp_load_full", "dcp_save")
    },
    # The smoke row takes fcntl locks, which remove nothing, and excl_file removes
    # the lock file after each increment. The other rank's unlink may wait out
    # HOLD_S while it holds the lock, so timeout_s stays above HOLD_S, and short
    # enough that the wait on the lock file the failed unlink leaves ends soon.
    "coord.lock": Place(
        byte=0,
        params={"failed_removal": {"lock_kind": "excl_file", "timeout_s": 20}},
    ),
    # A reader reads each file until it finds the writer's last version, so its
    # read count, the checked count of two checks, depends on the interleaving.
    # The smoke row's writer renames f0 once in each of its 20 rounds. stale_read
    # keeps every version on disk, so no round of the keep_versions row removes
    # the version 0 that its stale pointer names.
    "coord.replace": Place(
        call_rank=1,
        call_phase="replace",
        timed=("atomic_replace", "no_estale"),
        call_nth={"rename_lost": 20},
        params={"stale_read": {"keep_versions": None}},
    ),
    "coord.visibility": Place(
        call_rank=1,
        call_phase="visibility",
        calls=("open", "scandir"),
        params={"foreign_entry": {"poll": "scandir"}},
    ),
    "data.read": Place(params={"foreign_entry": {"list": True}}),
    # The smoke rows make empty files, so a short_transfer run gives each file
    # bytes that the phase or verify reads or writes.
    **{
        f"metadata.{name}": Place(params={"short_transfer": {"file_size": 64}})
        for name in ("create", "rename", "stat")
    },
    # A race reader reads each board until it finds the writer's last generation,
    # so its read count, the race check's `checked`, depends on the interleaving.
    # With `writer_fd=held`, the race check is `write_visible`, which also judges
    # phase `visibility`.
    # The smoke row publishes by replace, whose writes loop until done, and only
    # an append is one write that a short return cuts. Only a growing board
    # takes appends.
    "swarm.board": Place(
        phase="race",
        call_rank=1,
        call_phase="visibility",
        timed=("inplace_atomic", "atomic_replace", "append_atomic", "write_visible"),
        params={"short_transfer": {"publish": "append", "change": "grow"}},
        beyond={"write_visible": "visible_within_timeout"},
    ),
    # Verify's git fsck judges the hub's branch names under refs/heads/exp/.
    "swarm.checkout": Place(
        phase="read",
        call_rank=1,
        call_phase="read",
        entries=("*/repo.git/refs/heads/exp",),
    ),
    # The writer, rank 0, reads only in verify, so read faults go to the
    # consumer's looks and reads. The smoke row runs no phase compact, where each
    # writer unlinks the seals it merged.
    "swarm.eventlog": Place(
        call_rank=1,
        call_phase="append",
        params={"failed_removal": {"compact": 2, "segment_bytes": "4KiB"}},
    ),
    # The smoke row skips phase reap, where rank 0 removes every attempt and then
    # lists what is left.
    "swarm.publish": Place(
        call_rank=1,
        call_phase="publish",
        params={"failed_removal": {"reap": True}, "foreign_entry": {"reap": True}},
    ),
    "swarm.sqlite": Place(byte=_counter_byte),
    # A link that loses its race to another rank's link reads the key again, so
    # the reads that no_estale and close_to_open judge depend on the
    # interleaving. link_exclusive judges one link per op, and atomic_replace
    # one replace per op under the default lock_replace.
    "swarm.state": Place(
        params={"foreign_entry": {"style": "link"}},
        timed=("no_estale", "close_to_open"),
    ),
    # The first leaf is the empty rank0/, which no phase or verify lists. The
    # phase lists the source tree to copy or archive it, and verify judges the
    # copy or the archive it made.
    "workflow.copy_tree": Place(entries=("*/src/*",)),
    "workflow.git_clone": Place(
        ("*/repo.git/objects/pack", "*/repo.git/objects/pack/*.pack")
    ),
    "workflow.tar": Place(entries=("*/src/*",)),
    # Verify lists only the trees the phase extracts, so the fault lands at the
    # start of verify, the first that finds one.
    "workflow.untar": Place(entries=("*/rank0/extract0/*",)),
}
"""The `Place` of each scenario whose faults would otherwise land where no check
reads them, which its mode rows share: a stored fault on files or bytes that no
check reads after the first phase start that finds them, or a call fault on a call
that no check judges, as a writer's call of rank 0 is in a benchmark whose readers
rank above 0, or a stat that only primes a poll, or on a call or a listing that
the smoke row never makes. Any other scenario's faults land as `Place()` says. The
faults of a run whose scenario names its read sets with `RunContext.read_set` land
on the files they name, whatever its `globs`."""

WAIT_PARAMS = {"duration_s": 1.0, "timeout_s": 1.0, "busy_timeout_ms": 1e-3}
"""The params that bound one phase or one wait of a run, each with the factor that
turns its unit into seconds. The params that pace each op, such as
`poll_interval_ms`, add time per op, and every smoke row leaves them at 0."""
RUN_BASE_S = 60.0
"""The part of a run's limit that no param bounds: starting `prism launch` and two
rank processes, imports such as torch's, setup, verify, and teardown."""
WAIT_MARGIN = 3
"""How many times its `WAIT_PARAMS` a run's limit allows, for a run that waits in
more than one phase or more than once."""
PORT_TAKEN = re.compile(r"rank 0 cannot listen on port \d+: Address already in use")
"""What a run's output says when `prism launch` probed a free port and another
process took it before rank 0 listened. Concurrent runs on one host each draw a
port this way, so the tool runs such a run again."""
PORT_TRIES = 3
"""How many times the tool runs a run whose port was taken."""
FIRE_TRIES = 2
"""The tries of a compound run that `UNCOVERED` leaves out, whose later error may
miss a try when it waits on another rank, as a rank-loss compound's does."""
HOLD_S = 10.0
"""How long a rank holds a phase call that would let a planted fault go unseen: a
rewrite of the path a stored fault broke before the phase, until some rank has read
that path, or, on a rank other than the one that plants a call fault, a call that
the fault could break, until it has fired."""

SLOW_S = 2.0
"""How long `slow_call` waits, below every smoke row's wait limit and above any op
the smoke rows time."""

Hit = Callable[[str, str], bool]
"""Says whether a call fault breaks a call, named as `Place.calls` names it, on a
path, and logs the path when it does."""
Hold = Callable[[str, str], None]
"""Waits before a call, named as `Place.calls` names it, on a path that a call fault
could break, as `_plant` says."""


@dataclass(frozen=True)
class StoredFault:
    """A fault in stored data, which rank 0 plants once between two barriers, at the
    start of the first phase, or of verify, at which `plant` breaks something. A
    fault planted at the start of a phase is held in place through it by
    `_hold_rewrites`."""

    does: str
    plant: Callable[[Path, Path, Place], Path | None]
    """Break one file or directory under the target, given the target, the
    runner's workdir, and the `Place` that says which paths it may break
    (`_entries`), and return it, or None when the target holds nothing to break
    or the fault would leave every byte as it was."""
    entry: bool = False
    """Whether the fault changes the directory entry, so a stat or open of the
    broken path, or a listing of the directory that holds it, reads it. A fault
    that changes only bytes is read by a read of them, as `_Opens` sees it."""
    absorbable: bool = False
    """Whether a correct reader absorbs the fault where it lists the directory that
    holds the entry and passes over the entry by its name, as an `absorbed` cell
    whose reason names that listing. The run must read the entry, so it met the
    fault (`verdict`)."""


@dataclass(frozen=True)
class CallFault:
    """A fault in calls, which one rank plants, `Place.call_rank` for a `reads`
    fault and else rank 0, on the first matching call under the target that the
    scenario makes after its setup returns: in a phase, in a call the phase
    deferred, in verify, or in a call queued to run after verify. The runner's own
    calls, such as the residency stats of its cache preparation before each phase,
    never meet the fault, so the fault tests the benchmark and not the runner. In
    a phase, the other ranks hold each matching call until it has fired, so the
    fault never misses its call because another rank moved first, such as by
    renaming every task before rank 0 renames one."""

    does: str
    patch: Callable[[Hit, Hold], None]
    """Wrap the calls the fault breaks, calling `hold` with each call's path before
    the call and asking `hit` whether to break it."""
    judged: str | None = None
    """The errno name, such as `ESTALE`, under which a reader's check counts the
    error the fault raises in its `faults`, so a run that ends ok must show it
    there, in checks that each judged every read of the clean run
    (`judged_fault`), or None when no check counts it."""
    reads: bool = False
    """Whether the fault breaks a reader's call, where `Place` puts it."""
    benign: bool = False
    """Whether a correct reader always absorbs the fault, as it asks again after a
    short read, so the fault's cells are `absorbed` or `n/a`."""
    absorbable: bool = False
    """Whether a correct reader absorbs the fault where it meets a read that the
    scenario retries by design, such as a poll that opens a file again until it
    holds the awaited version, or a call whose rest the scenario moves with more
    calls, as an `absorbed` cell whose reason names that read or call."""
    stage: Callable[[Sequence[Path]], None] | None = None
    """Called on every rank at the start of each phase and of verify, between two
    barriers, with the files the rank named for that stage with
    `RunContext.read_set`, so the fault can keep what they hold before any rank
    changes them."""


def _entries(
    target: Path, workdir: Path, place: Place
) -> tuple[list[Path], list[Path]]:
    """Return the regular files and the leaf directories under `target` that
    `place` names, leaving out `workdir`, the runner's, and names that start with
    a dot, which PRISM gives its markers and manifests. With `paths`, a file is
    named when it is one of them or lies under one, and a leaf directory also when
    it holds one, since a read of the file looks its name up there, each in the
    order of the first path that names it, then in path order. Without, they are
    those whose path relative to `target` matches one of `globs`, in path order."""
    files, leaves = [], []
    for here, dirs, names in os.walk(target):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        base = Path(here)
        files += [base / n for n in names if not n.startswith(".")]
        if not dirs and base not in (target, workdir):
            leaves.append(base)

    # The first index of each named path and of each one's directory, so a lookup
    # walks a path's parents, not every named path, of which a scenario may name
    # thousands.
    index: dict[Path, int] = {}
    holders: dict[Path, int] = {}
    for i, named in enumerate(place.paths or ()):
        index.setdefault(Path(named), i)
        holders.setdefault(Path(named).parent, i)

    def first(path: Path) -> int | None:
        if place.paths is None:
            name = str(path.relative_to(target))
            return 0 if any(fnmatch.fnmatchcase(name, g) for g in place.globs) else None
        found = [index[p] for p in (path, *path.parents) if p in index]
        if path in holders:
            found.append(holders[path])
        return min(found, default=None)

    def ordered(paths: list[Path]) -> list[Path]:
        ranked = [(i, p) for p in paths if (i := first(p)) is not None]
        return [p for _, p in sorted(ranked)]

    return ordered([f for f in files if f.is_file()]), ordered(leaves)


def _data_files(target: Path, workdir: Path, place: Place) -> list[Path]:
    """Return the non-empty files of `_entries`, each made writable by its owner,
    since another process may write a file whose mode forbids it, as git's packs
    do."""
    files = [f for f in _entries(target, workdir, place)[0] if f.stat().st_size]
    for path in files[:2]:
        path.chmod(path.stat().st_mode | stat.S_IWUSR)
    return files


def _corrupt_byte(target: Path, workdir: Path, place: Place) -> Path | None:
    for path in _data_files(target, workdir, place)[:1]:
        data = bytearray(path.read_bytes())
        at = place.byte
        if at is None:
            at = len(data) // 2
        elif not isinstance(at, int):
            at = at(bytes(data))
        if at is None:
            return None
        data[at] ^= 0xFF
        path.write_bytes(data)
        return path
    return None


def _truncate(target: Path, workdir: Path, place: Place) -> Path | None:
    for path in _data_files(target, workdir, place)[:1]:
        os.truncate(path, path.stat().st_size // 2)
        return path
    return None


def _lost_write(target: Path, workdir: Path, place: Place) -> Path | None:
    for path in _data_files(target, workdir, place)[:1]:
        zeros = bytes(path.stat().st_size)
        if path.read_bytes() == zeros:
            return None
        path.write_bytes(zeros)
        return path
    return None


def _other_file(target: Path, workdir: Path, place: Place) -> Path | None:
    files = _data_files(target, workdir, place)
    for path in files[:1]:
        mine = path.read_bytes()
        for other in files[1:]:
            if (theirs := other.read_bytes()) != mine:
                path.write_bytes(theirs)
                return path
    return None


def _deleted(target: Path, workdir: Path, place: Place) -> Path | None:
    for path in _entries(target, workdir, place)[0][:1]:
        path.unlink()
        return path
    return None


def _dir_to_file(target: Path, workdir: Path, place: Place) -> Path | None:
    for path in _entries(target, workdir, place)[1][:1]:
        path.rename(path.with_name(f".{path.name}.moved"))
        path.write_bytes(b"")
        return path
    return None


FOREIGN = ".nfs000000000001"
"""The name `foreign_entry` plants, as an NFS client names a file that one of its
processes still held open when another removed it (a silly rename)."""


def _foreign_entry(target: Path, workdir: Path, place: Place) -> Path | None:
    globs = place.globs if place.entries is None else place.entries
    files, leaves = _entries(target, workdir, place._replace(globs=globs, paths=None))
    holders = leaves or [f.parent for f in files]
    for holder in holders[:1]:
        path = holder / FOREIGN
        path.write_bytes(b"")
        return path
    return None


def _broken(err: int, path: str, other: str | None = None) -> OSError:
    return OSError(err, os.strerror(err), path, None, other)


def _rename(lost: bool) -> Callable[[Hit, Hold], None]:
    """Return the patch of `os.rename` and `os.replace` that skips the rename when
    `lost`, or else renames and then raises ENOENT, as a client that sends one
    rename twice reports. A lost rename logs its destination, the name a check can
    read, which still holds the previous file or nothing, and a rename sent twice
    logs its source, the name that raised."""

    def patch(hit: Hit, hold: Hold) -> None:
        for name in ("rename", "replace"):
            real = getattr(os, name)

            def broken(
                src: Any, dst: Any, *args: Any, real: Any = real, name: str = name
            ) -> None:
                hold(os.fspath(src), name)
                if lost and hit(os.fspath(dst), name):
                    return
                real(src, dst, *args)
                if not lost and hit(os.fspath(src), name):
                    raise _broken(errno.ENOENT, os.fspath(src))

            setattr(os, name, broken)

    return patch


def _at(path: Any, dir_fd: int | None) -> str:
    """The absolute path of `path`, relative to the directory open as `dir_fd`
    when it is set, as `unlinkat(2)` resolves it."""
    name = os.fsdecode(path)
    if dir_fd is None or os.path.isabs(name):
        return os.path.abspath(name)
    return os.path.join(_fd_link(dir_fd), name)


def _failed_removal(hit: Hit, hold: Hold) -> None:
    """Patch `os.unlink` and `os.remove`, `os.rmdir`, both also relative to a
    `dir_fd` as `unlinkat(2)` and `shutil.rmtree` call them, and `os.rename` and
    `os.replace` onto a name that exists, to raise EIO and leave the entry. A
    broken rename names its source and its target, and logs the target, the
    entry it would remove."""
    real_lstat = os.lstat

    def removal(real: Any, call: str) -> Any:
        def removed(path: Any, *, dir_fd: int | None = None) -> None:
            where = _at(path, dir_fd)
            hold(where, call)
            if hit(where, call):
                raise _broken(errno.EIO, os.fsdecode(path))
            real(path, dir_fd=dir_fd)

        return removed

    def rename_of(real: Any, call: str) -> Any:
        def renamed(
            src: Any,
            dst: Any,
            *,
            src_dir_fd: int | None = None,
            dst_dir_fd: int | None = None,
        ) -> None:
            where = _at(dst, dst_dir_fd)
            try:
                real_lstat(where)
            except OSError:
                pass
            else:
                hold(where, call)
                if hit(where, call):
                    raise _broken(errno.EIO, os.fsdecode(src), os.fsdecode(dst))
            real(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

        return renamed

    for name in ("unlink", "remove", "rmdir"):
        setattr(os, name, removal(getattr(os, name), name))
    for name in ("rename", "replace"):
        setattr(os, name, rename_of(getattr(os, name), name))


def _on_lookups(
    before: Callable[[str, str], None],
    lists: bool,
    after: Callable[[str, str], None] | None = None,
    writes: bool = False,
) -> None:
    """Patch `os.open` without write flags, `open` and `Path.open` for reading,
    `os.stat`, and `os.lstat`, and with `lists` also `os.scandir` and `os.listdir`,
    to call `before` with the path and the call's name first, and `after`, when
    given, once the call has returned, closing what it opened when `after` raises.
    With `writes`, opens for writing call them too. `Path.read_text` and
    `Path.read_bytes` call `Path.open`."""
    real_open, real_stat, real_lstat = os.open, os.stat, os.lstat
    real_scandir, real_listdir = os.scandir, os.listdir
    real_builtin, real_path_open = builtins.open, Path.open
    real_close = os.close
    flags_out = 0 if writes else os.O_WRONLY | os.O_RDWR | os.O_CREAT
    modes_out = set() if writes else set("wax+")

    def check(path: str, call: str, result: Any, close: Callable[[Any], Any]) -> None:
        if after is not None:
            try:
                after(path, call)
            except BaseException:
                close(result)
                raise

    def os_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if flags & flags_out:
            return real_open(path, flags, *args, **kwargs)
        name = os.fsdecode(path)
        before(name, "open")
        fd = real_open(path, flags, *args, **kwargs)
        check(name, "open", fd, real_close)
        return fd

    def stat_of(real: Any, call: str) -> Any:
        def stat(path: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(path, int):
                return real(path, *args, **kwargs)
            name = os.fsdecode(path)
            before(name, call)
            result = real(path, *args, **kwargs)
            check(name, call, result, lambda _: None)
            return result

        return stat

    def open_of(real: Any) -> Any:
        def opened(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if isinstance(file, int) or set(mode) & modes_out:
                return real(file, mode, *args, **kwargs)
            name = os.fsdecode(file)
            before(name, "open")
            f = real(file, mode, *args, **kwargs)
            check(name, "open", f, lambda f: f.close())
            return f

        return opened

    def list_of(real: Any, call: str, close: Callable[[Any], Any]) -> Any:
        def listed(path: Any = ".") -> Any:
            if isinstance(path, int):
                return real(path)
            name = os.fsdecode(path)
            before(name, call)
            result = real(path)
            check(name, call, result, close)
            return result

        return listed

    os.open = os_open
    os.stat, os.lstat = stat_of(real_stat, "stat"), stat_of(real_lstat, "lstat")
    if lists:
        os.scandir = list_of(real_scandir, "scandir", lambda it: it.close())
        os.listdir = list_of(real_listdir, "listdir", lambda _: None)
    builtins.open = open_of(real_builtin)
    Path.open = open_of(real_path_open)  # type: ignore[method-assign]


def _lookup_fails(code: int, lists: bool) -> Callable[[Hit, Hold], None]:
    """Return the patch of the calls `_on_lookups` names that raises errno `code`.
    ENOENT breaks only a call that returned, so a path that appears between the
    check of `before` and the call still meets it, and a path that does not exist
    meets the ENOENT its call raises anyway."""
    real_lstat = os.lstat
    absent = code == errno.ENOENT

    def patch(hit: Hit, hold: Hold) -> None:
        def before(path: str, call: str) -> None:
            if absent:
                try:
                    real_lstat(path)
                except OSError:
                    return
            hold(path, call)
            if not absent and hit(path, call):
                raise _broken(code, path)

        def after(path: str, call: str) -> None:
            if hit(path, call):
                raise _broken(code, path)

        _on_lookups(before, lists, after if absent else None)

    return patch


def _path_open(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
    """`Path.open` through the `io.open` of call time, as from Python 3.11. On 3.10,
    `Path.open` calls the `io.open` that `pathlib` bound at import, which a patch of
    `io.open` misses."""
    return io.open(path, mode, *args, **kwargs)  # noqa: UP020, the patched io.open


def _pathlib_through_os() -> None:
    """Point each `os` function that `pathlib._NormalAccessor` bound at import, such
    as `os.rename`, `os.unlink`, `os.mkdir`, or `os.stat`, at the `os` function of
    call time, as from Python 3.11, where `Path` calls `os` itself. On 3.10,
    `Path.rename` and the rest call the functions the accessor bound, which a patch
    of `os` misses, as torch's DCP rename of `.metadata.tmp` through `Path.rename`
    does. Called before any patch of `os`, it tells those functions by identity;
    from 3.11 there is no accessor, and it does nothing."""
    accessor = getattr(pathlib, "_NormalAccessor", None)
    if accessor is None:
        return
    for name, bound in list(vars(accessor).items()):
        if getattr(os, name, None) is bound:
            setattr(accessor, name, staticmethod(_through_os(name)))


def _through_os(name: str) -> Callable[..., Any]:
    """Return a function that calls `os.<name>` as it is at call time."""

    def call(*args: Any, **kwargs: Any) -> Any:
        return getattr(os, name)(*args, **kwargs)

    return call


def _fd_link(fd: int) -> str:
    """The path that `fd` names in /proc/self/fd. After a rename over that path, or
    an unlink or rmdir of it, on a local filesystem, /proc gives the path with
    " (deleted)" after it, as d_path in Linux fs/d_path.c writes it, and this drops
    the marker. Raises the OSError of the readlink."""
    return os.readlink(f"/proc/self/fd/{fd}").removesuffix(" (deleted)")


def _fd_path(fd: int) -> str:
    """`_fd_link` of `fd`, or an empty string when its readlink fails."""
    try:
        return _fd_link(fd)
    except OSError:
        return ""


def _on_reads(before: Callable[[str, str], None]) -> None:
    """Patch `os.read`, `os.readv`, and `os.pread` to call `before` with the path of
    the fd and the call's name, `read` or `pread`, first."""
    for name in ("read", "readv", "pread"):
        real = getattr(os, name)

        def call(fd: int, *args: Any, real: Any = real, name: str = name) -> Any:
            before(_fd_path(fd), "pread" if name == "pread" else "read")
            return real(fd, *args)

        setattr(os, name, call)


def _on_changes(before: Callable[[str, str], None]) -> None:
    """Patch `os.write`, `os.pwrite`, `os.writev`, `os.fsync`, and `os.fdatasync`,
    with the path of the fd, and `os.rename`, `os.replace`, `os.unlink`,
    `os.remove`, `os.rmdir`, and `os.mkdir`, with their first path, to call
    `before` with the path and the call's name first. A call relative to a
    directory fd passes."""
    for name in ("write", "pwrite", "writev", "fsync", "fdatasync"):
        real = getattr(os, name)

        def by_fd(fd: int, *args: Any, real: Any = real, name: str = name) -> Any:
            before(_fd_path(fd), name)
            return real(fd, *args)

        setattr(os, name, by_fd)
    for name in ("rename", "replace", "unlink", "remove", "rmdir", "mkdir"):
        real = getattr(os, name)

        def by_path(
            path: Any, *args: Any, real: Any = real, name: str = name, **kwargs: Any
        ) -> Any:
            if not {"dir_fd", "src_dir_fd"} & kwargs.keys():
                before(os.path.abspath(os.fsdecode(path)), name)
            return real(path, *args, **kwargs)

        setattr(os, name, by_path)


@final
class _FileReads:
    """A file object that calls `before` with its path and `read` before each read,
    and passes every call on to `file`."""

    READS = frozenset(
        {"read", "read1", "readall", "readinto", "readinto1", "readline", "readlines"}
    )

    def __init__(
        self, file: Any, path: str, before: Callable[[str, str], None]
    ) -> None:
        self._file, self._path, self._before = file, path, before

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._file, name)
        if name not in self.READS:
            return attr

        def read(*args: Any, **kwargs: Any) -> Any:
            self._before(self._path, "read")
            return attr(*args, **kwargs)

        return read

    def __enter__(self) -> "_FileReads":
        return self

    def __exit__(self, *exc: object) -> None:
        self._file.close()

    def __iter__(self) -> "_FileReads":
        return self

    def __next__(self) -> Any:
        self._before(self._path, "read")
        return next(self._file)


def _eio(hit: Hit, hold: Hold) -> None:
    """Patch `os.read`, `os.readv`, and `os.pread`, and the reads of a file object
    that `open` or `io.open` opened for reading, which `Path.open` and `os.fdopen`
    call, to raise EIO."""
    real_builtin, real_io = builtins.open, io.open

    def before(path: str, call: str) -> None:
        hold(path, call)
        if hit(path, call):
            raise _broken(errno.EIO, path)

    def open_of(real: Any) -> Any:
        def opened(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            got = real(file, mode, *args, **kwargs)
            if set(mode) & set("wax+"):
                return got
            path = _fd_path(file) if isinstance(file, int) else os.fsdecode(file)
            return _FileReads(got, os.path.abspath(path), before)

        return opened

    _on_reads(before)
    builtins.open, io.open = open_of(real_builtin), open_of(real_io)


def _left(fd: int, offset: int | None) -> int:
    """The bytes of the regular file `fd` from `offset`, or from its file offset when
    None, to its end, or 0 for any other file."""
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        return 0
    return st.st_size - (os.lseek(fd, 0, os.SEEK_CUR) if offset is None else offset)


def _short_read(hit: Hit, hold: Hold) -> None:
    """Patch `os.read`, `os.readv`, and `os.pread` to return half of the bytes the
    call would have returned, when that is at least 2, by asking for fewer."""
    real_read, real_readv, real_pread = os.read, os.readv, os.pread

    def half(fd: int, asked: int, offset: int | None, call: str) -> int | None:
        path = _fd_path(fd)
        hold(path, call)
        would = min(asked, _left(fd, offset))
        return would // 2 if would >= 2 and hit(path, call) else None

    def read(fd: int, n: int) -> bytes:
        return real_read(fd, half(fd, n, None, "read") or n)

    def readv(fd: int, buffers: Any) -> int:
        views = [memoryview(b).cast("B") for b in buffers]
        if (n := half(fd, sum(map(len, views)), None, "read")) is not None:
            trimmed = []
            for view in views:
                trimmed.append(view[:n])
                n -= len(trimmed[-1])
            views = [v for v in trimmed if len(v)]
        return real_readv(fd, views)

    def pread(fd: int, n: int, offset: int) -> bytes:
        return real_pread(fd, half(fd, n, offset, "pread") or n, offset)

    os.read, os.readv, os.pread = read, readv, pread


def _slow_call(hit: Hit, hold: Hold) -> None:
    """Patch the calls `_on_lookups` and `_on_reads` name to wait `SLOW_S` first."""

    def before(path: str, call: str) -> None:
        hold(path, call)
        if hit(path, call):
            time.sleep(SLOW_S)

    _on_lookups(before, lists=True)
    _on_reads(before)


@final
class _StaleRead:
    """The `stale_read` fault. At the start of each phase and of verify, until the
    fault fires, `stage` keeps the bytes of the files the planting rank named for
    it, and `patch` makes that rank's first open for reading of one of them that
    holds other bytes now return the kept bytes, in an anonymous file
    (memfd_create(2)). An open that finds the kept bytes returns the file's own fd,
    and the first `os.read`, `os.readv`, or `os.pread` of that fd in the same stage
    that gets other bytes, as when another rank rewrote the file in place after
    the open, returns the kept bytes instead and leaves the fd on such an
    anonymous file. A read through an fd number that another file has taken since
    is not judged. A file object reads through its own calls, so only its open is
    judged. The bytes are those of the stage start, which no rank's progress moves,
    so the fault meets the reader's first read that would show another rank's
    change, whichever rank moves first. An open for writing forgets a file's
    bytes, since a rank's own write is no stale cache. No rank holds a call for
    it, since the changed bytes it waits for come from another rank's writes."""

    def __init__(self) -> None:
        self._kept: dict[str, bytes] = {}
        self._readers: dict[int, tuple[str, int, int]] = {}

    def stage(self, files: Sequence[Path]) -> None:
        self._kept.clear()
        self._readers.clear()
        self._kept.update((str(path), path.read_bytes()) for path in files)

    def patch(self, hit: Hit, hold: Hold) -> None:
        real_read, real_readv, real_pread = os.read, os.readv, os.pread
        real_open, real_builtin, real_io = os.open, builtins.open, io.open
        writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC
        kept = self._kept
        readers = self._readers

        def forget(file: Any) -> None:
            kept.pop(os.path.abspath(os.fsdecode(file)), None)

        def fire(path: str) -> bool:
            if not hit(path, "open"):
                return False
            kept.clear()
            readers.clear()
            return True

        def stale(file: Any, fd: int) -> bytes | None:
            readers.pop(fd, None)
            path = os.path.abspath(os.fsdecode(file))
            before = kept.get(path)
            if before is None:
                return None
            st = os.fstat(fd)
            if pread_full(fd, st.st_size, 0) == before:
                readers[fd] = path, st.st_dev, st.st_ino
                return None
            return before if fire(path) else None

        def copy(data: bytes) -> int:
            fd = os.memfd_create("prism-stale-read", os.MFD_CLOEXEC)
            os.write(fd, data)
            os.lseek(fd, 0, os.SEEK_SET)
            return fd

        def kept_file(fd: int) -> tuple[str, bytes] | None:
            if (reader := readers.get(fd)) is None:
                return None
            path, dev, ino = reader
            st = os.fstat(fd)
            before = kept.get(path)
            if (st.st_dev, st.st_ino) == (dev, ino) and before is not None:
                return path, before
            readers.pop(fd, None)
            return None

        def replace_fd(fd: int, before: bytes, position: int) -> None:
            memfd = copy(before)
            try:
                os.dup2(memfd, fd, inheritable=False)
            finally:
                os.close(memfd)
            os.lseek(fd, position, os.SEEK_SET)

        def read_bytes(fd: int, n: int, at: int | None) -> bytes:
            file = kept_file(fd)
            position = os.lseek(fd, 0, os.SEEK_CUR) if file is not None else 0
            got = real_read(fd, n) if at is None else real_pread(fd, n, at)
            if file is None:
                return got
            path, before = file
            offset = position if at is None else at
            served = before[offset : offset + n]
            if got == served or not fire(path):
                return got
            replace_fd(fd, before, offset + len(served) if at is None else position)
            return served

        def read(fd: int, n: int) -> bytes:
            return read_bytes(fd, n, None)

        def pread(fd: int, n: int, offset: int) -> bytes:
            return read_bytes(fd, n, offset)

        def readv(fd: int, buffers: Any) -> int:
            if fd not in readers:
                return real_readv(fd, buffers)
            views = [memoryview(b).cast("B") for b in buffers]
            total = sum(map(len, views))
            data = memoryview(read_bytes(fd, total, None))
            offset = 0
            for view in views:
                part = data[offset : offset + len(view)]
                view[: len(part)] = part
                offset += len(part)
            return len(data)

        def os_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            if flags & writes:
                forget(path)
                return real_open(path, flags, *args, **kwargs)
            fd = real_open(path, flags, *args, **kwargs)
            if (old := stale(path, fd)) is None:
                return fd
            os.close(fd)
            return copy(old)

        def open_of(real: Any) -> Any:
            def opened(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
                if isinstance(file, int):
                    return real(file, mode, *args, **kwargs)
                if set(mode) & set("wax+"):
                    forget(file)
                    return real(file, mode, *args, **kwargs)
                got = real(file, mode, *args, **kwargs)
                if (old := stale(file, got.fileno())) is None:
                    return got
                got.close()
                return real(copy(old), mode, *args, **kwargs)

            return opened

        os.open = os_open
        builtins.open, io.open = open_of(real_builtin), open_of(real_io)
        os.read, os.readv, os.pread = read, readv, pread


_STALE_READ = _StaleRead()


def _hold_rewrites(
    broken: str,
    entry: bool,
    seen: Path,
    wait_s: float,
    in_phase: Callable[[], bool],
    in_scenario: Callable[[], bool],
    opens: "_Opens",
) -> None:
    """Patch the calls that open, stat, list, rewrite, rename, or remove the path
    `broken`, so the file `seen` says whether some rank read it while it still held
    the fault. A read is one that `opens` sees, and, when `entry`, an open for
    reading, a stat, or a listing of the path or of a path under it, or a listing
    of the directory that holds it, while `in_scenario()` holds, in a phase, a call
    the scenario queued, or verify. A rewrite, rename, or removal of the path
    creates the file `seen` names with `.released` added, which ends the fault on
    every rank, so no later read counts. In a phase (`in_phase()`) it first waits
    until some rank has read the path, or until `wait_s` passes. A read counts
    once its call has returned or raised, and a listing once it has listed an
    entry or found none, so the rewrite it lets go cannot land between the count
    and the call, as it could when a rank was preempted there, and the read it
    waited for always met the fault.

    Without the hold, a phase that rewrites the broken file races the ranks that
    read it, and the run's end depends on which wins. A writer that replaces a
    deleted file before any reader opens it leaves nothing for a check to see.
    Opens and stats outside the scenario, such as the runner's cache preparation,
    do not count as reads.
    """
    real_open, real_stat, real_lstat = os.open, os.stat, os.lstat
    real_builtin, real_io = builtins.open, io.open
    real_scandir, real_listdir = os.scandir, os.listdir
    writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC

    def names(arg: Any) -> bool:
        return not isinstance(arg, int) and os.path.abspath(os.fsdecode(arg)) == broken

    def reaches(arg: Any, lists: bool) -> bool:
        if isinstance(arg, int):
            return False
        path = os.path.abspath(os.fsdecode(arg))
        holder = lists and path == os.path.dirname(broken)
        return holder or path == broken or path.startswith(broken + os.sep)

    released = seen.with_name(f"{seen.name}.released")

    def mark(path: Path) -> None:
        if not os.path.lexists(path):
            close_named(real_open(path, os.O_WRONLY | os.O_CREAT, 0o644), path)

    def read() -> None:
        if not os.path.lexists(released):
            mark(seen)

    def rewrite() -> None:
        deadline = time.monotonic() + wait_s
        while in_phase() and not (os.path.lexists(seen) or os.path.lexists(released)):
            if opens.drain():
                read()
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.002)
        mark(released)

    def reads(file: Any, lists: bool = False) -> bool:
        return entry and in_scenario() and reaches(file, lists)

    def after(counts: bool, call: Callable[[], Any]) -> Any:
        try:
            return call()
        finally:
            if counts:
                read()

    def accessed(file: Any, rewrites: bool, call: Callable[[], Any]) -> Any:
        if rewrites:
            if names(file):
                rewrite()
            return call()
        return after(reads(file), call)

    def os_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        def call() -> int:
            return real_open(path, flags, *args, **kwargs)

        if "dir_fd" in kwargs:
            return call()
        fd: int = accessed(path, bool(flags & writes), call)
        return fd

    def open_of(real: Any) -> Any:
        def opened(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            rewrites = bool(set(mode) & set("wax+"))
            return accessed(file, rewrites, lambda: real(file, mode, *args, **kwargs))

        return opened

    def stat_of(real: Any) -> Any:
        def stat(file: Any, *args: Any, **kwargs: Any) -> Any:
            counts = "dir_fd" not in kwargs and reads(file)
            return after(counts, lambda: real(file, *args, **kwargs))

        return stat

    def listdir(path: Any = ".") -> Any:
        return after(reads(path, lists=True), lambda: real_listdir(path))

    def scandir(path: Any = ".") -> Any:
        listing = real_scandir(path)
        return _Listing(listing, read) if reads(path, lists=True) else listing

    def held_of(real: Any, argc: int) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            relative = "dir_fd" in kwargs or "src_dir_fd" in kwargs
            if not relative and any(names(a) for a in args[:argc]):
                rewrite()
            return real(*args, **kwargs)

        return call

    for name, argc in (("rename", 2), ("replace", 2), ("unlink", 1), ("remove", 1)):
        setattr(os, name, held_of(getattr(os, name), argc))
    os.rmdir, os.truncate = held_of(os.rmdir, 1), held_of(os.truncate, 1)
    os.open, os.stat, os.lstat = os_open, stat_of(real_stat), stat_of(real_lstat)
    os.scandir, os.listdir = scandir, listdir
    builtins.open, io.open = open_of(real_builtin), open_of(real_io)


@final
class _Listing:
    """An `os.scandir` iterator that calls `read` once, after it has fetched its
    first entry or found none, since the call itself reads no entry."""

    def __init__(self, listing: Any, read: Callable[[], None]) -> None:
        self._listing = listing
        self._read: Callable[[], None] | None = read

    def __iter__(self) -> "_Listing":
        return self

    def __next__(self) -> Any:
        try:
            return next(self._listing)
        finally:
            if self._read is not None:
                read, self._read = self._read, None
                read()

    def __enter__(self) -> "_Listing":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._listing.close()


class _Opens:
    """The reads of one file by any process, a rank's child processes included,
    which the scenario's own calls do not show, through Linux inotify
    (inotify(7)), until the file stops holding the fault. A read is a `read` or
    `pread` that returned bytes of the file (IN_ACCESS), and, for an `entry`
    fault, also an open for reading that was closed again (IN_CLOSE_NOWRITE),
    since the empty file that `dir_to_file` leaves has no bytes to read. A
    write, a rename, or the removal of the file (IN_MODIFY, IN_MOVE_SELF,
    IN_DELETE_SELF) ends the fault, and no read after it counts. So does an
    event that leaves the file's later events unknown, a queue overflow, after
    which the kernel drops events, a removed watch, or an unmounted file system
    (IN_Q_OVERFLOW, IN_IGNORED, IN_UNMOUNT), since a read seen after it may
    follow a write that was lost. An open for writing, a stat, or a read of
    other bytes than the ones the fault changed are no reads it can tell apart,
    so `PLACES` puts a fault on bytes that a check reads. Off Linux, or when the
    path cannot be watched, it sees none."""

    IN_ACCESS, IN_MODIFY, IN_CLOSE_NOWRITE = 0x1, 0x2, 0x10
    IN_DELETE_SELF, IN_MOVE_SELF = 0x400, 0x800
    IN_UNMOUNT, IN_Q_OVERFLOW, IN_IGNORED = 0x2000, 0x4000, 0x8000
    LOST = IN_UNMOUNT | IN_Q_OVERFLOW | IN_IGNORED
    """The events a watch gets unasked, after which its file's events are
    unknown."""
    EVENT = struct.Struct("iIII")
    """`struct inotify_event` without its name: wd, mask, cookie, and len."""

    def __init__(self, path: Path, entry: bool) -> None:
        self._fd = -1
        self._reads = self.IN_ACCESS | (self.IN_CLOSE_NOWRITE if entry else 0)
        self._ends = self.IN_MODIFY | self.IN_DELETE_SELF | self.IN_MOVE_SELF
        self.ended = False
        libc = ctypes.CDLL(None, use_errno=True)
        if not hasattr(libc, "inotify_init1"):
            return
        fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        mask = self._reads | self._ends
        if fd >= 0 and libc.inotify_add_watch(fd, os.fsencode(path), mask) < 0:
            os.close(fd)
            fd = -1
        self._fd = fd

    def drain(self, counts: bool = True) -> bool:
        """Return whether `counts` holds and any process read the file since the
        last drain, before the fault ended. A drain that does not count still
        sees the fault end."""
        seen = False
        while self._fd >= 0:
            try:
                events = os.read(self._fd, 4096)
            except BlockingIOError:
                break
            at = 0
            while at < len(events):
                _, mask, _, size = self.EVENT.unpack_from(events, at)
                at += self.EVENT.size + size
                if mask & (self._ends | self.LOST):
                    self.ended = True
                elif mask & self._reads and not self.ended:
                    seen = seen or counts
        return seen


def _lost_load(hit: Hit, hold: Hold) -> None:
    """Patch `torch.load` and DCP's `_load_state_dict`, which DCP's `load` and a
    load with no collective both call, to return with every loaded tensor zeroed.
    Without torch it patches nothing, since no benchmark can load."""
    try:
        import torch
        from torch.distributed.checkpoint import state_dict_loader
    except ImportError:
        return

    real_load, real_dcp = torch.load, state_dict_loader._load_state_dict

    def load(f: Any, *args: Any, **kwargs: Any) -> Any:
        # DCP's FileSystemReader.read_data in torch/distributed/checkpoint/filesystem.py
        # calls torch.load on a view of the shard file, which has no name.
        name = getattr(f, "name", f)
        if isinstance(name, int):
            # checkpoint.torch_load reads through os.fdopen, whose file object
            # is named by its fd.
            name = _fd_link(name)
        named = isinstance(name, (str, os.PathLike))
        if named:
            hold(os.fspath(name), "torch.load")
        state = real_load(f, *args, **kwargs)
        if named and hit(os.fspath(name), "torch.load"):
            for tensor in state.values():
                tensor.zero_()
        return state

    def dcp_load(**kwargs: Any) -> None:
        hold(str(kwargs["storage_reader"].path), "dcp.load")
        real_dcp(**kwargs)
        if hit(str(kwargs["storage_reader"].path), "dcp.load"):
            for tensor in kwargs["state_dict"].values():
                tensor.zero_()

    torch.load, state_dict_loader._load_state_dict = load, dcp_load


def _short_transfer(hit: Hit, hold: Hold) -> None:
    """Patch `os.read`, `os.pread`, `os.readv`, `os.write`, `os.pwrite`, and
    `os.writev` to move half the bytes that a call on a file would move, rounded
    down, and return that count, as a call that a signal or a full file system
    cuts short does (read(2), write(2)). A write would move the bytes it asks
    for, and a read the fewer of those and the bytes left in the file from where
    it starts (`_left`). A call that would move fewer than 2 bytes passes and
    leaves the fault armed, since a read that returns 0 bytes means end of
    file."""
    real_read, real_pread, real_readv = os.read, os.pread, os.readv
    real_write, real_pwrite, real_writev = os.write, os.pwrite, os.writev

    def cut(
        fd: int, size: int, call: str, left: Callable[[], int] | None = None
    ) -> int:
        if size < 2:
            return size
        if not (path := _fd_path(fd)):
            return size
        hold(path, call)
        moves = size if left is None else min(size, left())
        return moves // 2 if moves >= 2 and hit(path, call) else size

    def head(buffers: Any, size: int) -> list[memoryview]:
        views = [memoryview(b).cast("B") for b in buffers]
        kept = []
        for view in views:
            kept.append(view[:size])
            size -= len(kept[-1])
        return kept

    def read(fd: int, n: int) -> bytes:
        return real_read(fd, cut(fd, n, "read", lambda: _left(fd, None)))

    def pread(fd: int, n: int, offset: int) -> bytes:
        return real_pread(fd, cut(fd, n, "pread", lambda: _left(fd, offset)), offset)

    def readv(fd: int, buffers: Any) -> int:
        size = sum(memoryview(b).nbytes for b in buffers)
        return real_readv(
            fd, head(buffers, cut(fd, size, "readv", lambda: _left(fd, None)))
        )

    def write(fd: int, data: Any) -> int:
        view = memoryview(data).cast("B")
        return real_write(fd, view[: cut(fd, len(view), "write")])

    def pwrite(fd: int, data: Any, offset: int) -> int:
        view = memoryview(data).cast("B")
        return real_pwrite(fd, view[: cut(fd, len(view), "pwrite")], offset)

    def writev(fd: int, buffers: Any) -> int:
        size = sum(memoryview(b).nbytes for b in buffers)
        return real_writev(fd, head(buffers, cut(fd, size, "writev")))

    os.read, os.pread, os.readv = read, pread, readv
    os.write, os.pwrite, os.writev = write, pwrite, writev


# `load` requires each benchmark's cells in this order.
FAULTS: dict[str, StoredFault | CallFault] = {
    "corrupt_byte": StoredFault(
        "One byte of the first non-empty file flips, the middle one unless `PLACES` "
        "names another.",
        _corrupt_byte,
    ),
    "truncate": StoredFault(
        "The first non-empty file loses its second half.", _truncate
    ),
    "lost_write": StoredFault(
        "The first non-empty file reads back as zeros of the same size, as when "
        "the storage acknowledged a write and dropped its data. A file that holds "
        "only zeros is left alone.",
        _lost_write,
    ),
    "other_file": StoredFault(
        "The first non-empty file holds the bytes of the next file whose bytes differ.",
        _other_file,
    ),
    "deleted": StoredFault(
        "Another process deletes the first file.", _deleted, entry=True
    ),
    "dir_to_file": StoredFault(
        "Another process moves the first leaf directory aside and puts an empty "
        "regular file in its place.",
        _dir_to_file,
        entry=True,
    ),
    "foreign_entry": StoredFault(
        f"Another process leaves an empty file named `{FOREIGN}`, as an NFS client "
        "names a file it removed while open, in the first leaf directory, or in "
        "the directory of the first file when there is none, among the "
        "directories that `PLACES` gives it, or else under the whole target, "
        "whatever read sets the benchmark names.",
        _foreign_entry,
        entry=True,
        absorbable=True,
    ),
    "rename_lost": CallFault(
        "A rename or replace returns success without renaming.", _rename(lost=True)
    ),
    "rename_twice": CallFault(
        "A rename or replace renames, then raises ENOENT, as when a client sends "
        "one rename twice.",
        _rename(lost=False),
    ),
    "failed_removal": CallFault(
        "An unlink, an rmdir, or a rename or replace onto a name that exists raises "
        "EIO and leaves the entry.",
        _failed_removal,
    ),
    "estale": CallFault(
        "An open for reading, a stat, an lstat, or a directory listing raises ESTALE.",
        _lookup_fails(errno.ESTALE, lists=True),
        judged="ESTALE",
        reads=True,
    ),
    "lost_load": CallFault(
        "A `torch.load` or DCP load returns with every loaded tensor zeroed.",
        _lost_load,
    ),
    "stale_read": CallFault(
        "An open for reading of a file that the rank names as read in a phase or "
        "in verify (`RunContext.read_set`) returns the bytes the file held when "
        "that stage began, after another rank changed it, as a client cache that "
        "missed the change does.",
        _STALE_READ.patch,
        reads=True,
        absorbable=True,
        stage=_STALE_READ.stage,
    ),
    "enoent_once": CallFault(
        "An open for reading, a stat, or an lstat of an existing file raises "
        "ENOENT, as a lookup that races a rename can.",
        _lookup_fails(errno.ENOENT, lists=False),
        reads=True,
        absorbable=True,
    ),
    "eio": CallFault("A read of a file raises EIO.", _eio, reads=True),
    "short_read": CallFault(
        "A read of a file returns half of the bytes it would have returned, as "
        "read(2) allows, so a correct reader asks again.",
        _short_read,
        reads=True,
        benign=True,
    ),
    "slow_call": CallFault(
        f"An open for reading, a stat, a listing, or a read waits {SLOW_S:g} s "
        "before it runs, as a busy server can make it.",
        _slow_call,
        reads=True,
        benign=True,
    ),
    "short_transfer": CallFault(
        "A read, pread, readv, write, pwrite, or writev that would move 2 bytes or "
        "more moves half of them, rounded down, and returns that count without an "
        "error.",
        _short_transfer,
        absorbable=True,
    ),
}


@dataclass(frozen=True)
class Compound:
    """A stored fault of `FAULTS`, `defect`, that a check reads, then a later error
    in the same stage, before the check can have judged every read. `stage`,
    `phase` or `verify`, limits the stages that count, which are
    otherwise verify and the phases whose reads the rank names with
    `RunContext.read_set`, each judged by a check. Without `peer`, the error breaks
    the next file call that can fail, on another path, of the rank
    that met the defect, a read of the file whose bytes the defect changed or a
    listing that named the entry it added: an open, a read, a write, a sync, a
    rename, a removal, a mkdir, a stat, or a listing, the next step of a scandir
    included. A phase read may only copy or poll what verify judges, as the
    startup copy of `agent.session` and the poll of `coord.visibility` do, so
    `corrupt_byte+eio` and `foreign_entry+eio` count verify only, and
    `corrupt_byte+phase_emfile` counts a phase that names the read, where a reader
    such as a board poll or an evaluator judges it at once, but none that
    `Place.copies` names. `raises` is the errno of the later error, and EMFILE,
    which only a call that takes a descriptor can raise, breaks only an open or a
    listing, a new open of the broken file included, as a poll's next try. With `peer`, an EIO
    ends the stage on a rank that did not read the broken file, once every rank
    has ended it, when
    another rank read the file in it, or a process the rank's calls do not show,
    such as a git child, read it, as a failed phase on another rank does. So a
    timed read that no check judges, such as a phase of `data.read`, arms nothing.
    With `lost`, the peer, never rank 0, which writes the record, dies by SIGKILL
    instead, as soon as another rank has met the defect in the stage, or at the
    stage's end, so its peers meet a lost rank. `compound_cell` gives the end a
    run must reach."""

    does: str
    defect: str
    peer: bool = False
    stage: str = ""
    lost: bool = False
    raises: int = errno.EIO


COMPOUNDS = {
    "corrupt_byte+eio": Compound(
        "`corrupt_byte`, then, once a rank's verify has read the broken file, EIO "
        "on that rank's next file call that can fail on another path in verify: "
        "an open, a read, a write, a sync, a rename, a removal, a mkdir, a stat, "
        "or a listing.",
        "corrupt_byte",
        stage="verify",
    ),
    "corrupt_byte+phase_emfile": Compound(
        "`corrupt_byte`, then, once a rank has read the broken file in a phase "
        "whose reads it names with `RunContext.read_set`, EMFILE on that rank's "
        "next open or listing in that phase, the broken file's included, as a "
        "client out of descriptors gives.",
        "corrupt_byte",
        stage="phase",
        raises=errno.EMFILE,
    ),
    "foreign_entry+eio": Compound(
        "`foreign_entry`, then, once a listing of a rank's verify has named the "
        "planted entry, EIO on that rank's next file call that can fail on another "
        "path in verify, the next step of the listing included.",
        "foreign_entry",
        stage="verify",
    ),
    "corrupt_byte+peer_eio": Compound(
        "`corrupt_byte`, then EIO that ends verify, or a phase whose reads a check "
        "judges, in which a rank read the broken file, on a rank that did not, "
        "once every rank has ended it.",
        "corrupt_byte",
        peer=True,
    ),
    **{
        f"{defect}+{stage}_rank_lost": Compound(
            f"`{defect}`, then, once a rank has met it in "
            f"{'a phase whose reads a check judges' if stage == 'phase' else 'verify'}"
            ", SIGKILL of another rank than 0 that did not, before that rank's "
            "stage ends.",
            defect,
            peer=True,
            stage=stage,
            lost=True,
        )
        # foreign_entry+phase_rank_lost fired on no benchmark, so it is left out.
        for defect, stage in (
            ("corrupt_byte", "phase"),
            ("corrupt_byte", "verify"),
            ("foreign_entry", "verify"),
        )
    },
}
"""The compound faults, each run on the benchmarks whose cell of its defect ends
`verify_mismatch` (`compound_cell`)."""


def load_uncovered(path: Path = UNCOVERED) -> dict[str, frozenset[str]]:
    """Return the benchmarks in `path` whose run of each compound fault of
    `COMPOUNDS` may end with its later error unfired, an empty set for a compound
    that `path` does not name. Raises ValueError when `path` names a compound that
    `COMPOUNDS` lacks or a benchmark whose scenario is not registered, or when a
    list is not sorted with each name once."""
    doc = TypeAdapter(dict[str, list[str]]).validate_json(path.read_text())
    if unknown := sorted(doc.keys() - COMPOUNDS.keys()):
        raise ValueError(f"{path.name} names unknown {', '.join(unknown)}")
    for fault, names in doc.items():
        if names != sorted(set(names)):
            raise ValueError(f"{path.name} {fault}: list each benchmark once, sorted")
        if bad := [n for n in names if smoke.scenario_of(n) not in REGISTRY]:
            raise ValueError(f"{path.name} {fault} names unregistered {', '.join(bad)}")
    return {fault: frozenset(doc.get(fault, ())) for fault in COMPOUNDS}


@final
class _Later:
    """The EIO of `compound` on rank `rank`, which fires at most once and logs the
    path it names to `log`, beside which the ranks leave the `met` and `done`
    markers of each stage. `broken` is the log of the defect's path. `start` names
    each stage as it starts, `end` ends one that returned, and `done` one that
    returned or raised. `arm` gives the target and `judged`, the stages in which
    a read of the defect counts, as `Compound` says. `hit` sees the rank's reads
    through `_eio`, and `lookup` and `_Steps` its other file calls, while
    `in_scenario` holds, as `Compound` says."""

    def __init__(
        self,
        compound: Compound,
        broken: Path,
        log: Path,
        rank: int,
        in_scenario: list[bool],
    ) -> None:
        self.compound, self.log, self.rank = compound, log, rank
        self._defects, self._in_scenario = broken, in_scenario
        self.target = self.path = self._defect = ""
        self.judged: set[str] = set()
        self.name = self.stage = self.met = ""
        self.fired = False
        self._opens: _Opens | None = None
        self._runs: Counter[str] = Counter()
        self._watching = ""
        self._watcher: threading.Thread | None = None
        defect = FAULTS[compound.defect]
        self._in_bytes = isinstance(defect, StoredFault) and not defect.entry

    def broken(self) -> str:
        if not self._defect:
            self._defect = next(iter(self._defects.read_text().splitlines()), "")
        return self._defect

    def patch(self) -> None:
        """Patch every file call that can fail: reads through `_eio`, opens and
        stats through `_on_lookups`, writes, syncs, renames, removals, and mkdirs
        through `_on_changes`, and listings, each step of a scandir included."""
        real_scandir, real_listdir = os.scandir, os.listdir

        def scandir(path: Any = ".") -> Any:
            if isinstance(path, int):
                return real_scandir(path)
            self.lookup(os.fsdecode(path), "scandir")
            return _Steps(real_scandir(path), self, os.fsdecode(path))

        def listdir(path: Any = ".") -> Any:
            if isinstance(path, int):
                return real_listdir(path)
            self.lookup(os.fsdecode(path), "listdir")
            names = real_listdir(path)
            if FOREIGN in names:
                self.meet()
            return names

        _eio(self.hit, lambda path, call: None)
        _on_lookups(self.lookup, lists=False, writes=True)
        _on_changes(self.lookup)
        os.scandir, os.listdir = scandir, listdir

    def arm(
        self, target: str, read_sets: Collection[str], copies: Sequence[str]
    ) -> None:
        """Arm the EIO under `target`, given the stages of the rank's read sets
        and the phases whose reads only copy (`Place.copies`)."""
        self.target = target
        judged = {"verify", *read_sets}
        judged -= {n for n in judged if any(fnmatch.fnmatch(n, g) for g in copies)}
        if self.compound.stage == "phase":
            judged.discard("verify")
        elif self.compound.stage == "verify":
            judged = {"verify"}
        self.judged = judged

    def _marker(self, kind: str, rank: int, stage: str = "") -> Path:
        return self.log.with_name(f"{kind}.{stage or self.stage}.{rank}")

    def _met_elsewhere(self, world: int, stage: str = "") -> bool:
        stage = stage or self.stage
        met = self.met == stage
        return not met and any(
            self._marker("met", r, stage).exists()
            for r in range(world)
            if r != self.rank
        )

    def _may_die_here(self) -> bool:
        """Whether this stage can end in the later error of a peer compound: any
        stage, since the rank that met the defect leaves its marker only in a
        stage whose reads its checks judge, or with `lost` only a stage of that
        kind."""
        if not self.compound.peer:
            return False
        return not self.compound.stage or (self.name == "verify") == (
            self.compound.stage == "verify"
        )

    def _die(self) -> None:
        """Log the rank's loss as its peers word it and SIGKILL this rank."""
        self.fire(f"lost rank {self.rank}")
        os.kill(os.getpid(), signal.SIGKILL)

    def _watch(self, stage: str, world: int) -> None:
        """Kill this rank once another rank has met the defect in `stage`, until
        the stage ends."""
        while self._watching == stage and not self.fired:
            if self._met_elsewhere(world, stage):
                self._die()
            time.sleep(0.002)

    def start(self, name: str, world: int) -> None:
        self._runs[name] += 1
        self.name, self.stage, self.path = name, f"{name}.{self._runs[name]}", ""
        if self.compound.peer and self._opens is None and (broken := self.broken()):
            self._opens = _Opens(Path(broken), False)
        if self._opens is not None:
            self._opens.drain(counts=False)
        if self.compound.lost and self.rank and self._may_die_here() and self.broken():
            self._watching = self.stage
            args = (self.stage, world)
            self._watcher = threading.Thread(target=self._watch, args=args, daemon=True)
            self._watcher.start()

    def done(self) -> None:
        """End the stage: stop the watch, after any kill it began, and mark the
        stage done for the other ranks."""
        self._watching = ""
        if self._watcher is not None:
            self._watcher.join()
        if self.compound.peer:
            self._marker("done", self.rank).touch()

    def end(self, world: int) -> None:
        """With `peer`, wait until each of the `world` ranks has ended the stage,
        up to `HOLD_S`, and raise EIO as `Compound` says."""
        rank_0_lives = self.compound.lost and not self.rank
        if rank_0_lives or not self._may_die_here() or self.fired or not self._opens:
            return
        self.done()
        ranks = range(world)
        deadline = time.monotonic() + HOLD_S
        while time.monotonic() < deadline and not all(
            self._marker("done", r).exists() for r in ranks
        ):
            time.sleep(0.002)
        unseen = self.name in self.judged and self._opens.drain()
        if not (self._met_elsewhere(world) or (unseen and self.met != self.stage)):
            return
        if not self.compound.lost:
            raise _broken(errno.EIO, self.fire(self.sentinel()))
        if self.rank:
            self._die()

    def sentinel(self) -> str:
        """The path that a later error raised at the end of a stage names,
        `.later.<rank>` under the target, which no benchmark makes and `_entries`
        never plants on, so only the later error's report can put it in the
        record."""
        return os.path.join(self.target, f".later.{self.rank}")

    def fire(self, path: str) -> str:
        self.fired = True
        with self.log.open("a") as f:
            f.write(f"{path}\n")
        return path

    def meet(self) -> None:
        """Mark the stage as one in which this rank met the defect, when checks
        judge its reads."""
        if self._in_scenario[0] and self.name in self.judged:
            self.met = self.stage
            if self.compound.peer:
                self._marker("met", self.rank).touch()

    def _armed(self, path: str) -> bool:
        """Whether a call on `path` may meet the EIO now."""
        inside = path == self.target or path.startswith(self.target + os.sep)
        return self._in_scenario[0] and not self.fired and bool(self.target) and inside

    def _fires(self, path: str, call: str) -> bool:
        """Whether `call` on `path` raises the later error of a compound without
        `peer` now, which then fires. EIO breaks a call on another path than the
        broken one, so a reader finishes the file it reads in parts. EMFILE breaks
        only a call that takes a descriptor, and a new open of the broken file
        too, as a poll's next try."""
        if self.compound.peer or self.met != self.stage:
            return False
        if self.compound.raises == errno.EMFILE:
            later = call in ("open", "scandir", "listdir")
        else:
            later = path != self.broken()
        return later and bool(self.fire(path))

    def hit(self, path: str, call: str) -> bool:
        if not self._armed(path):
            return False
        if path == self.broken() and self._in_bytes:
            self.meet()
        self.path = path
        return self._fires(path, call)

    def lookup(self, path: str, call: str) -> None:
        path = os.path.abspath(path)
        if self._armed(path) and self._fires(path, call):
            raise _broken(self.compound.raises, path)


@final
class _Steps:
    """An `os.scandir` iterator of `path` that tells `later` when it yields the
    `foreign_entry` name, and asks `later.lookup` before each step."""

    def __init__(self, listing: Any, later: _Later, path: str) -> None:
        self._listing, self._later, self._path = listing, later, path

    def __iter__(self) -> "_Steps":
        return self

    def __next__(self) -> Any:
        self._later.lookup(self._path, "scandir")
        entry = next(self._listing)
        if entry.name == FOREIGN:
            self._later.meet()
        return entry

    def __enter__(self) -> "_Steps":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._listing.close()


@dataclass(frozen=True)
class _ScenarioCall:
    """A call that a scenario queued on its `RunContext`, which sets `running` while
    it runs, as a phase or verify does, so a call fault can meet it."""

    fn: Callable[[], None]
    running: list[bool]

    def __call__(self) -> None:
        outer, self.running[0] = self.running[0], True
        try:
            self.fn()
        finally:
            self.running[0] = outer


def _plant(name: str, cls: Any, log: Path, rank: int) -> None:
    """Wrap `setup`, `run_phase`, and `verify` of scenario class `cls`, on rank `rank`,
    to plant the fault `name` of `FAULTS` where the benchmark's `Place` says, and append
    each path it breaks to `log`. A call fault breaks only a call that the scenario
    makes, as `CallFault` says, on the rank, in the phase, and to the calls that `Place`
    says, and the other ranks hold their matching calls in that phase until it has
    fired. A call fault with a `stage` gets, between two barriers at the start of each
    phase and of verify, the files the rank named for it with `RunContext.read_set`.
    Rank 0 plants a stored fault at the start of the first phase, or of verify, at which
    it breaks something among the files the `Place` names, after the runner's cache
    preparation for that phase, so the scenario and not the runner meets it. When any
    rank named read sets with `RunContext.read_set`, the files are those every rank
    named for that phase or verify, rank 0's first, and a stage none named breaks
    nothing. Every rank then watches the broken path with `_Opens` and holds the phases'
    rewrites of it until a rank has read it (`_hold_rewrites`), so the file `read`
    beside `log` says whether the scenario read the broken path while it held the fault.
    The file `planted` beside `log` names the phase, or verify, at whose start a stored
    fault landed."""
    Path.open = _path_open  # type: ignore[assignment,method-assign]
    _pathlib_through_os()
    compound = COMPOUNDS.get(name)
    fault = FAULTS[name if compound is None else compound.defect]
    armed: list[str] = []
    fired: list[Path] = []
    met = [0]
    held: list[str] = []
    opens: list[_Opens] = []
    phase_now: list[str | None] = [None]
    in_phase = [False]
    in_scenario = [False]
    seen = log.with_name("read")
    place = PLACES.get(cls.name, Place())
    reads = isinstance(fault, CallFault) and fault.reads
    planter = rank == (place.call_rank if reads else 0)
    call_phase = place.call_phase if reads else None
    calls = place.calls if reads else None
    released = [planter]
    setup, run_phase, verify = cls.setup, cls.run_phase, cls.verify
    later = None
    if compound is not None:
        later = _Later(compound, log, log.with_name("later"), rank, in_scenario)

    def broke(path: Path) -> None:
        fired.append(path)
        with log.open("a") as f:
            f.write(f"{path}\n")

    def under(path: str) -> bool:
        return bool(armed) and os.path.abspath(path).startswith(armed[0] + os.sep)

    def placed(call: str) -> bool:
        return call_phase in (None, phase_now[0]) and (calls is None or call in calls)

    def hit(path: str, call: str) -> bool:
        if planter and in_scenario[0] and placed(call) and under(path) and not fired:
            met[0] += 1
            if met[0] == place.call_nth.get(name, 1):
                broke(Path(path))
                return True
        return False

    def hold(path: str, call: str) -> None:
        if released[0] or not in_phase[0] or not placed(call) or not under(path):
            return
        deadline = time.monotonic() + HOLD_S
        while not log.stat().st_size and time.monotonic() < deadline:
            time.sleep(0.002)
        released[0] = True

    def watched(counts: bool) -> None:
        drained = [o.drain(counts) for o in opens]
        gone = os.path.lexists(seen.with_name(f"{seen.name}.released"))
        if any(drained) and not gone and not seen.exists():
            seen.touch()

    def between_barriers(
        ctx: RunContext,
        stored: StoredFault,
        phase: str | None,
        start: Callable[[], None],
    ) -> None:
        declared = ctx.comm.gather(ctx.read_sets)
        ctx.comm.barrier()
        try:
            if (
                rank == 0
                and declared is not None
                and not fired
                and place.phase in (None, phase)
            ):
                named = [
                    p for sets in declared for p in sets.get(phase or "verify", [])
                ]
                landing = place
                if any(declared):
                    landing = place._replace(paths=tuple(dict.fromkeys(named)))
                path = stored.plant(ctx.target, ctx.workdir, landing)
                if path is not None:
                    broke(path)
                    stage = "verify" if phase is None else f"phase {phase}"
                    log.with_name("planted").write_text(f"{stage}\n")
        finally:
            ctx.comm.barrier()
        new = [b for b in log.read_text().splitlines() if b not in held]
        for broken in new:
            held.append(broken)
            opens.append(_Opens(Path(broken), stored.entry))
            _hold_rewrites(
                broken,
                stored.entry,
                seen,
                HOLD_S,
                lambda: in_phase[0],
                lambda: in_scenario[0],
                opens[-1],
            )
        # Each rank drains its watches in `start` before this barrier, so a read
        # that another rank makes as soon as it leaves the barrier is never
        # drained unseen by a rank that leaves it later.
        start()
        # With a stored fault only rank 0 writes the log, between the barriers
        # above, so every rank reads the same paths. Every rank meets this barrier whatever it read,
        # so no rank reads a broken path before every rank watches it.
        ctx.comm.barrier()

    def own_queued(ctx: RunContext) -> None:
        for queue in (ctx.deferred_calls, ctx.verified_calls):
            queue[:] = [
                f if isinstance(f, _ScenarioCall) else _ScenarioCall(f, in_scenario)
                for f in queue
            ]

    def planted_setup(self: Any, ctx: RunContext, params: Any) -> None:
        try:
            setup(self, ctx, params)
        finally:
            own_queued(ctx)
            if isinstance(fault, CallFault):
                armed.append(str(ctx.target))
            if later is not None:
                later.arm(str(ctx.target), ctx.read_sets, place.copies)

    def staged(
        ctx: RunContext, stage: Callable[[Sequence[Path]], None], name: str
    ) -> None:
        ctx.comm.barrier()
        try:
            named = Place(paths=tuple(ctx.read_sets.get(name, [])))
            # Only the planter compares bytes, and only until its fault fires, so
            # no other open pays for an untimed read inside an op span.
            files = _entries(ctx.target, ctx.workdir, named)[0]
            stage(files if planter and not fired else [])
        finally:
            ctx.comm.barrier()

    def timed_phase(
        self: Any, phase: Any, ctx: RunContext, params: Any, rec: Any
    ) -> None:
        def start() -> None:
            watched(False)
            if later is not None:
                later.start(phase.name, ctx.rank.world_size)

        if isinstance(fault, StoredFault):
            between_barriers(ctx, fault, phase.name, start)
        else:
            if fault.stage is not None:
                staged(ctx, fault.stage, phase.name)
            start()
        phase_now[0] = phase.name
        in_phase[0] = in_scenario[0] = True
        try:
            run_phase(self, phase, ctx, params, rec)
            if later is not None:
                later.end(ctx.rank.world_size)
        finally:
            if later is not None:
                later.done()
            in_phase[0] = in_scenario[0] = False
            phase_now[0] = None
            watched(True)
            own_queued(ctx)

    def planted_verify(self: Any, ctx: RunContext, params: Any) -> Any:
        def start() -> None:
            watched(True)
            if later is not None:
                later.start("verify", ctx.rank.world_size)

        if isinstance(fault, StoredFault):
            between_barriers(ctx, fault, None, start)
        else:
            if fault.stage is not None:
                staged(ctx, fault.stage, "verify")
            start()
        in_scenario[0] = True
        try:
            doc = verify(self, ctx, params)
            if later is not None:
                later.end(ctx.rank.world_size)
            return doc
        finally:
            if later is not None:
                later.done()
            in_scenario[0] = False
            watched(True)
            own_queued(ctx)

    if isinstance(fault, CallFault):
        fault.patch(hit, hold)
    if later is not None:
        later.patch()
    cls.setup, cls.run_phase, cls.verify = planted_setup, timed_phase, planted_verify


def _start_late(cls: Any) -> None:
    """Wrap `run_phase` of scenario class `cls` to sleep `LATE_S` before each phase."""
    run_phase = cls.run_phase

    def late_phase(self: Any, *args: Any) -> None:
        time.sleep(LATE_S)
        run_phase(self, *args)

    cls.run_phase = late_phase


def rank_main(argv: Sequence[str]) -> int:
    """Run `prism` with `argv`, `run <name>` and its options, after planting the
    fault that `PRISM_FAULT` names, if any, in scenario `<name>`, and with each phase
    started late on the ranks that `PRISM_FAULT_LATE` names, `lead` or `others`.
    For the run, it turns on the runner's tracebacks of an `OSError` that nothing
    handled, which `foreign_end` reads."""
    cls = load_scenario(argv[1])
    rank = int(os.environ["PRISM_RANK"])
    if (name := os.environ.get(FAULT_ENV)) is not None:
        _plant(name, cls, Path(os.environ[LOG_ENV]), rank)
    if (late := os.environ.get(LATE_ENV)) is not None and (late == "lead") == (
        rank == 0
    ):
        _start_late(cls)
    runner_log = logging.getLogger("prism_bench.runner")
    level = runner_log.level
    runner_log.setLevel(logging.DEBUG)
    try:
        return prism_main(list(argv))
    finally:
        runner_log.setLevel(level)


class Caught(BaseModel):
    """The run fails with error kind `kind`, naming the broken path."""

    outcome: Literal["caught"]
    kind: ErrorKind


class Counted(BaseModel):
    """The run ends ok, a check counts the error of a `judged` call fault in its
    `faults` and judged every read of the clean run (`judged_fault`), and a
    `fault_first` witness in the run's raw docs names the broken path, for the
    reason given."""

    outcome: Literal["counted"]
    reason: str = Field(min_length=1)


class Absorbed(BaseModel):
    """The run ends ok after a fault that a correct reader absorbs, with no check
    holding more violations or timeouts than in the clean run, and every check of
    the clean run judging as many reads (`judged_fault`). A `benign` fault
    needs no reason. An `absorbable` fault is absorbed only where it met a read
    that the scenario retries by design, a call whose rest it moves with more
    calls, or a listing that passes over a planted entry by its name, which
    `reason` names."""

    outcome: Literal["absorbed"]
    reason: str | None = Field(default=None, min_length=1)


class NotCaught(BaseModel):
    """The run ends with `status`, and with error kind `kind` when it fails, without
    naming the broken path, for the reason given."""

    outcome: Literal["not_caught"]
    status: Literal["ok", "failed"]
    kind: ErrorKind | None = None
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _kind_matches_status(self) -> "NotCaught":
        if self.status == "failed" and self.kind is None:
            raise ValueError("a not_caught cell that ends failed needs its error kind")
        if self.status == "ok" and self.kind is not None:
            raise ValueError("a not_caught cell that ends ok has no error kind")
        return self


class NotApplicable(BaseModel):
    """The run gives the fault nothing to break, or breaks something, a file or
    bytes of one, that no phase or verify reads after the fault lands, for the
    reason given. The matrix runs such a cell of a `CallFault` or of a
    `StoredFault` in a directory entry every time, and of a `StoredFault` in file
    bytes only with `--na`."""

    outcome: Literal["n/a"]
    reason: str = Field(min_length=1)


class Elsewhere(BaseModel):
    """A benchmark whose faults this matrix does not run. `tests` name the unit
    tests, as `<file>::<function>`, that plant faults in it and assert the run's
    status and error kind, and `reason` says why the faults of `FAULTS` are not run
    here and what no test covers."""

    tests: list[str]
    reason: str = Field(min_length=1)


Cell = Annotated[
    Caught | Counted | Absorbed | NotCaught | NotApplicable,
    Field(discriminator="outcome"),
]
Matrix = dict[str, dict[str, Cell] | Elsewhere]


def _missing_tests(row: Elsewhere) -> list[str]:
    missing = []
    for test in row.tests:
        file, _, function = test.partition("::")
        path = smoke.ROOT / file
        if not path.is_file() or f"\ndef {function}(" not in path.read_text():
            missing.append(test)
    return missing


def load(path: Path = MATRIX) -> Matrix:
    """Return the matrix in `path`, each benchmark's cells keyed by fault, or an
    `Elsewhere` row for a benchmark of `ELSEWHERE`.

    Raises ValueError when the file does not parse, when it lacks a `REGISTRY`
    name, when a benchmark's scenario (`smoke.scenario_of`) is not registered,
    when a benchmark outside `ELSEWHERE` has no cells, when an `Elsewhere` row
    names a test function that does not exist, when a benchmark's cells are not
    one per fault of `FAULTS`, when a `counted` cell belongs to a fault that is
    not `judged`, when an `absorbed` cell belongs to a fault that is neither
    `benign` nor `absorbable`, or to an `absorbable` one without a reason, or
    when a `benign` fault's cell is neither `absorbed` nor `n/a`.
    """
    matrix = TypeAdapter(Matrix).validate_json(path.read_text())
    if missing := sorted(REGISTRY.keys() - matrix.keys()):
        raise ValueError(f"{path.name} has no entry for {', '.join(missing)}")
    if unknown := sorted(n for n in matrix if smoke.scenario_of(n) not in REGISTRY):
        raise ValueError(f"{path.name} names unregistered {', '.join(unknown)}")
    for name, cells in matrix.items():
        if isinstance(cells, Elsewhere):
            if name not in ELSEWHERE:
                raise ValueError(f"{name} needs one cell per fault")
            if gone := _missing_tests(cells):
                raise ValueError(f"{name} names missing tests {', '.join(gone)}")
            continue
        if list(cells) != list(FAULTS):
            raise ValueError(f"{name} needs one cell per fault, in FAULTS order")
        for fault, cell in cells.items():
            planted = FAULTS[fault]
            call = planted if isinstance(planted, CallFault) else None
            judged = call is not None and call.judged is not None
            benign = call is not None and call.benign
            absorbable = planted.absorbable
            if isinstance(cell, Counted) and not judged:
                raise ValueError(f"{name} {fault}: only a judged fault can be counted")
            if isinstance(cell, Absorbed) and not (benign or absorbable):
                raise ValueError(
                    f"{name} {fault}: only a benign or absorbable fault can be absorbed"
                )
            if isinstance(cell, Absorbed) and absorbable and cell.reason is None:
                raise ValueError(
                    f"{name} {fault}: an absorbed cell of an absorbable fault names "
                    "the retried read"
                )
            if benign and not isinstance(cell, Absorbed | NotApplicable):
                raise ValueError(
                    f"{name} {fault}: a benign fault's cell is absorbed or n/a"
                )
    return matrix


def compound_cell(cells: Mapping[str, Cell], name: str) -> Cell | None:
    """The end a run of compound fault `name` must reach on a benchmark with
    `cells`, or None when it does not run: the cell of its defect when that cell's
    run ends `verify_mismatch`, caught or not, since a definite witness of wrong
    data must outlive a later error. Any other cell either never saw the defect as
    wrong data or ends on the defect's own error, so a later call has no witness to
    lose."""
    cell = cells.get(COMPOUNDS[name].defect)
    ends = cell.kind if isinstance(cell, Caught | NotCaught) else None
    return cell if ends is ErrorKind.VERIFY_MISMATCH else None


def grade(cell: Cell) -> str:
    """How `cell` detects its fault: `caught` or `counted`, which detect it and name
    the broken path, `not attributed` for a `not_caught` run that fails, which
    detects it without naming the path, `gap` for a `not_caught` run that ends ok,
    which detects nothing, `absorbed`, which a correct reader leaves nothing to
    detect, or `n/a`."""
    if isinstance(cell, NotCaught):
        return "gap" if cell.status == "ok" else "not attributed"
    return cell.outcome


def _names(message: str, path: str) -> bool:
    """Whether `message` names `path` whole, and not only as the start of a longer
    name, as `/t/d00` starts with `/t/d0`."""
    return re.search(re.escape(path) + r"(?![\w.-])", message) is not None


def verdict(
    cell: Cell | None,
    record: dict[str, Any] | None,
    broken: Sequence[str],
    read: bool,
    unseen: str = "",
    met: bool = False,
    witnesses: Sequence[str] = (),
    clean: dict[str, Any] | None = None,
    timed: Collection[str] = (),
    beyond: Mapping[str, str] = MappingProxyType({}),
) -> str:
    """Return an empty string when a run ended as `cell` says, or as `ok` for the
    clean run, where `cell` is None, or else what went wrong. `record` is the run's
    one record, or None, `broken` the paths its fault broke, and `read` whether the
    scenario read the broken path while it held the fault, or `unseen` says why
    the run cannot show that, `nothing read <path> after the fault` when empty. A
    run that fails shows that something met the fault, since the clean run ends
    ok, and a run that ends ok must show the read, or its cell proves nothing
    about a check. `met` says whether the scenario met what the fault changed, as
    a read of a changed directory entry does and a call fault that broke a call
    always does, whether or not a check judged it. An `n/a` cell's run must break
    nothing, or end ok without meeting the fault, so a fired call fault never
    passes an `n/a` cell, and a run that met the fault is told so. A read of a file
    whose bytes the fault changed may have read only other bytes of it (`_Opens`),
    so it leaves the cell `n/a`. Every other cell fixes the run's status and error
    kind, apart from whether the message names the broken path whole, or a path
    under it, and never only the directory that holds it. A run that ends ok
    counts its fault when one of `witnesses`, the `fault_first` witnesses of its
    raw docs, names the broken path the same way. An `absorbed` cell's run must
    read the broken path, so it met the fault, as a listing of the directory
    that holds a planted entry does, and end ok with no check holding more
    violations or timeouts than in `clean`,
    the benchmark's clean record, where a check it lacks holds none, apart from
    the violations of the checks that `timed` names (`Place.timed`), and with
    every check of `clean` judging as many reads as there, apart from those
    checks (`judged_fault`), so a reader that gave up on the fault and judged
    less is never absorbed. When a check that `beyond` maps judged more reads
    than its base in `clean`, it must in `record` too (`Place.beyond`)."""
    if record is None:
        return "the run wrote no single record"
    status = record["status"]
    error = record["error"] or {}
    if cell is None:
        return "" if status == "ok" else f"the clean run ended {status}"
    if status == "skipped":
        return f"the run was skipped ({error['kind']}), so this host cannot run it"
    if isinstance(cell, NotApplicable):
        if not broken or (status == "ok" and not met):
            return ""
        if met:
            return f"the run met the fault at {broken[0]}, so its cell cannot be n/a"
    if len(broken) != 1:
        return f"the fault broke {len(broken)} paths, so its cell is n/a"
    message = error.get("message", "")
    if isinstance(cell, Absorbed):
        if status != "ok":
            return f"absorbed means ok, the run ended {status}: {message!r}"
        if not read:
            unseen = unseen or f"nothing read {broken[0]} after the fault"
            return f"{unseen}, so the run cannot show that a reader absorbs it"
        before = {c["property"]: c for c in (clean or {}).get("semantics", [])}
        for check in record.get("semantics", []):
            for count in ("violations", "timed_out"):
                if count == "violations" and check["property"] in timed:
                    continue
                was = before.get(check["property"], {}).get(count, 0)
                if check[count] > was:
                    return (
                        f"absorbed means no new violation, {check['property']} has "
                        f"{count.replace('_', ' ')} {check[count]}, the clean run {was}"
                    )
        if (short := _short_check(record, clean or {}, timed, beyond)) is not None:
            return f"absorbed means every check judges what the clean run did, {short}"
        return ""
    if status == "ok" and not read:
        unseen = unseen or f"nothing read {broken[0]} after the fault"
        return f"{unseen}, so the run cannot show whether a check catches it"
    if status == "failed":
        caught = _names(message, broken[0])
        seen = f"{'caught' if caught else 'not caught'} ({error['kind']})"
    else:
        counted = any(_names(w, broken[0]) for w in witnesses)
        seen = f"{'counted' if counted else 'not caught'} (ok)"
    if isinstance(cell, Caught):
        want = f"caught ({cell.kind.value})"
    elif isinstance(cell, Counted):
        want = "counted (ok)"
    elif isinstance(cell, NotCaught):
        want = f"not caught ({cell.kind.value if cell.kind else 'ok'})"
    else:
        want = "n/a"
    if seen == want:
        return ""
    return f"{seen}, the matrix says {want}: {status}, {message!r}"


def compound_verdict(
    cell: Cell,
    record: dict[str, Any] | None,
    broken: Sequence[str],
    later: Sequence[str],
    fires: bool = True,
    raises: int | None = errno.EIO,
) -> str:
    """Return an empty string when a run of a compound fault ended as `cell`, the cell
    of its defect (`compound_cell`), as `verdict` judges it, or else what went wrong.
    When its later error fired, its error message must also name `later[0]`, the path
    that error named, or `lost rank <r>` for the loss of a rank, and, unless `raises` is
    None, the errno `raises`, by its `errno.errorcode` name or its `os.strerror` text. A
    cell whose mismatch does not name the broken path also passes a run that names it
    only when the later error named that path itself, as EMFILE on a new open of the
    broken file does. Any other run that names it, its later error unfired or on another
    path, ends as the defect's own run would not, so the cell fails it. A run whose
    later error never fired is a run of its defect alone, so it passes only when `fires`
    is False, as `UNCOVERED` lists it, and no run that the list leaves out passes as
    covered without its later error. A listed run may still fire, as a run whose later
    call depends on timing does."""
    problem = verdict(cell, record, broken, read=True)
    named_later = bool(broken and later and later[0] == broken[0])
    if problem and isinstance(cell, NotCaught) and cell.kind and named_later:
        named = Caught(outcome="caught", kind=cell.kind)
        problem = verdict(named, record, broken, read=True) and problem
    message = ((record or {}).get("error") or {}).get("message", "")
    errno_named = raises is None or any(
        w in message for w in (errno.errorcode[raises], os.strerror(raises))
    )
    if not problem and later and not (_names(message, later[0]) and errno_named):
        return f"the error drops the later error at {later[0]}: {message!r}"
    if not problem and fires and not later:
        return (
            "the later error never fired, so the run proves nothing past its "
            f"defect, and {UNCOVERED.name} does not list it"
        )
    return problem


def judged_fault(
    record: dict[str, Any],
    clean: dict[str, Any] | None,
    errno_name: str,
    timed: Collection[str] = (),
    beyond: Mapping[str, str] = MappingProxyType({}),
) -> bool:
    """Whether a check of `record` counts a storage error of errno `errno_name`,
    such as `ESTALE`, in its `faults`, and every check of `clean`, the benchmark's
    clean run, has a check of the same property in `record` that judged at least
    the reads it judged, so a reader met the fault and read on until every check
    judged what it would have judged without it. A poll that met one tries again,
    and a read that met one is read again. A check that counts only other errors
    shows nothing about the planted one, and a check the fault cost, or cut short,
    fails the run's cell even when another check counts the fault. A check that
    `timed` names, whose count the interleaving of the ranks sets (`Place.timed`),
    must judge at least one read when the clean run's did. When a check that
    `beyond` maps judged more reads than its base in `clean`, it must in `record`
    too (`Place.beyond`)."""
    if clean is None:
        return False
    met = any(
        key.split()[-1] == errno_name
        for s in record.get("semantics", [])
        for key in s.get("faults") or {}
    )
    return met and _short_check(record, clean, timed, beyond) is None


def _short_check(
    record: dict[str, Any],
    clean: dict[str, Any],
    timed: Collection[str],
    beyond: Mapping[str, str] = MappingProxyType({}),
) -> str | None:
    """Return a message for the first check of `clean` that `record` lacks or
    that judged too few reads, or None. A check that `timed` names needs only
    one read when the clean run's had one (`judged_fault`). When a check that
    `beyond` maps judged more reads than its base in `clean`, it must in `record`
    too (`Place.beyond`)."""
    got = {s["property"]: s["checked"] for s in record.get("semantics", [])}
    for check in clean.get("semantics", []):
        name, want = check["property"], check["checked"]
        if name in timed:
            want = min(want, 1)
        if name not in got:
            return f"{name} is missing, the clean run judged {check['checked']}"
        if got[name] < want:
            return f"{name} judged {got[name]}, the clean run {check['checked']}"
    before = {s["property"]: s["checked"] for s in clean.get("semantics", [])}
    for name, base in beyond.items():
        was, was_base = before.get(name, 0), before.get(base, 0)
        checked, checked_base = got.get(name, 0), got.get(base, 0)
        if was > was_base and checked <= checked_base:
            return (
                f"{name} judged {checked}, no more than {base}'s {checked_base}, "
                f"the clean run {was} against {was_base}"
            )
    return None


UNHANDLED = "Traceback (most recent call last)"
"""What a run's output holds when a rank met an exception that is no `PrismError`,
whose traceback the runner prints, at the debug level for an `OSError`, which
`rank_main` sets. It records the run as `scenario_error` unless an earlier failure,
such as verify's, holds the record."""


def foreign_end(record: dict[str, Any] | None, output: str) -> str:
    """Return what is wrong with how a run that met `foreign_entry` ended, given its
    record and output, or an empty string. A benchmark that meets a name it did
    not make must end ok, or fail on a check that names it: never with kind
    `internal`, and with no exception that nothing handled on any rank, in any
    stage, teardown included."""
    if record is None or record["status"] != "failed":
        return ""
    error = record["error"] or {}
    if error.get("kind") == ErrorKind.INTERNAL.value:
        return f"the run ended internal on {FOREIGN}: {error.get('message')!r}"
    if UNHANDLED in output:
        return "a rank met an exception that nothing handled, as its traceback shows"
    if FOREIGN not in error.get("message", ""):
        return f"the run failed without naming {FOREIGN}: {error.get('message')!r}"
    return ""


class _Run(NamedTuple):
    """One run of `_run_one`: how long it took, its record or None, its launcher
    exit code, its output, the paths its fault broke, whether a rank read a broken
    path while it held the fault, whether the fault ended first, the `fault_first`
    witnesses of its raw docs (`_witnesses`), and the limit it reached, or None
    when it ended in time. A run that reached its limit keeps the last lines of its
    stderr as its output and -9 as its code. `port_retries` counts the tries before
    it whose port was taken (`PORT_TAKEN`), `later` holds the paths that the
    EIO of a compound fault named, and `fire_retries` counts the tries before it
    whose later error never fired."""

    took: float
    record: dict[str, Any] | None
    code: int
    output: str
    broken: list[str]
    read: bool
    rewritten: bool
    witnesses: list[str]
    timed_out: float | None = None
    port_retries: int = 0
    later: tuple[str, ...] = ()
    retried: str = ""
    fire_retries: int = 0


def _run_one(
    name: str,
    fault: str | None,
    out: Path,
    params: object,
    late: str | None,
    limit_s: float,
    label: str | None = None,
    fire_tries: int = 1,
    cell: Cell | None = None,
) -> _Run:
    """Run benchmark `name` once, clean when `fault` is None, under `out`, in the
    directory `label`, or the fault's name or `clean` when None, with each
    phase started late on the ranks `late` names, and kill it after `limit_s`. A
    try whose port another process took, which wrote no record, is cleared and
    run again, up to `PORT_TRIES` tries in all, and so is a compound try whose
    later error never fired, when it wrote a record and `_problem` with `fires`
    False finds nothing wrong with it, up to `fire_tries` tries in all."""
    work = out / name / (label or fault or "clean")
    for fired in range(fire_tries):
        for retries in range(PORT_TRIES):
            run = _run_try(name, fault, work, params, late, limit_s)
            if run.record is not None or not PORT_TAKEN.search(run.output):
                break
            if retries + 1 < PORT_TRIES:
                shutil.rmtree(work)
        if run.later or run.record is None or fired + 1 == fire_tries:
            break
        if _problem(name, fault, cell, run, None, fires=False):
            break
        shutil.rmtree(work)
    return run._replace(port_retries=retries, fire_retries=fired)


def _witnesses(record: dict[str, Any], records: Path) -> list[str]:
    """The `fault_first` witnesses of the raw docs that `record` names in its
    `side_files`, read from the directory `records` that holds the record. A
    reader's raw doc names there the first storage error of each syscall and
    errno that it counted, with the path the error came from."""
    docs = [
        json.loads((records / side["path"]).read_text())
        for side in record.get("side_files") or []
        if side["kind"] == "raw"
    ]
    return [witness for doc in docs for witness in doc.get("fault_first", {}).values()]


def _run_try(
    name: str,
    fault: str | None,
    work: Path,
    params: object,
    late: str | None,
    limit_s: float,
) -> _Run:
    """One try of `_run_one` in the directory `work`. A compound fault's run is
    the one job of a plan, whose healthy retry `_retried` judges when its later
    error fired."""
    for directory in (work / "records", work / "target"):
        directory.mkdir(parents=True)
    (work / "params.json").write_text(json.dumps(params))
    log = work / "broken"
    log.touch()
    (work / "later").touch()
    env = {} if fault is None else {FAULT_ENV: fault, LOG_ENV: str(log)}
    if late is not None:
        env[LATE_ENV] = late
    rank = [sys.executable, str(Path(__file__).resolve()), "rank"]
    start = time.monotonic()
    timed_out = None
    scenario, records = smoke.scenario_of(name), work / "records"
    try:
        if fault in COMPOUNDS:
            plan, job = _plan_job(name, work)
            options = ["--job", job]
            run = smoke.launch_run(scenario, options, records, rank, env, limit_s)
        else:
            params_file = work / "params.json"
            run = smoke.run(
                scenario, params_file, work / "target", records, rank, env, limit_s
            )
        record, code, output = run
    except smoke.TimedOut as e:
        record, code, output, timed_out = None, -9, e.tail, e.limit_s
    retried = ""
    # A run whose later error never fired proves nothing, so it gets no retry.
    fired = (work / "later").read_text().strip()
    if fault in COMPOUNDS and record is not None and fired:
        healthy = {k: v for k, v in env.items() if k == LATE_ENV}
        retried = _retried(name, options, work, rank, healthy, limit_s, plan)
    took = time.monotonic() - start
    broken = log.read_text().splitlines()
    rewritten = (work / "read.released").exists()
    read = (work / "read").exists()
    witnesses = [] if record is None else _witnesses(record, work / "records")
    later = tuple((work / "later").read_text().splitlines())
    return _Run(
        took,
        record,
        code,
        output,
        broken,
        read,
        rewritten,
        witnesses,
        timed_out,
        later=later,
        retried=retried,
    )


def _unfired(fault: str) -> str:
    """Why a run of compound fault `fault` whose later error never fired is
    uncovered: no later call came on the rank that met the defect, or no rank
    that may die outlived another rank's meeting of it in its stage."""
    return "peer never died" if COMPOUNDS[fault].lost else "no later call"


def _plan_job(name: str, work: Path) -> tuple[Path, str]:
    """Write the plan of one job, benchmark `name` with the params of
    `work/params.json` against `work/target` (`smoke.plan_doc`), expand it under
    `work/plan`, and return the plan and the job file."""
    plan = work / "plan.yaml"
    rows = {name: json.loads((work / "params.json").read_text())}
    plan.write_text(json.dumps(smoke.plan_doc(rows, work / "target")))
    expand = [*smoke.EXPAND, str(plan), "--out", str(work / "plan"), "--json"]
    done = subprocess.run(
        expand, capture_output=True, text=True, check=True, cwd=smoke.ROOT
    )
    return plan, str(json.loads(done.stdout)["jobs"][0]["path"])


def _retried(
    name: str,
    options: Sequence[str],
    work: Path,
    rank: Sequence[str],
    env: Mapping[str, str],
    limit_s: float,
    plan: Path,
) -> str:
    """Run the job of `options` once more with no fault into the same records,
    then `prism report --plan` over both records, and return an empty string when
    the healthy retry ended ok, `prism launch` exited with the code its record
    gives (`smoke.exit_problem`), and the plan still fails on the verify
    mismatch, so the defect outlives the choice between a job's records, or else
    what went wrong."""
    records = work / "records"
    try:
        for _ in range(PORT_TRIES):
            scenario = smoke.scenario_of(name)
            record, code, output = smoke.launch_run(
                scenario, options, records, rank, env, limit_s
            )
            if record is not None or not PORT_TAKEN.search(output):
                break
    except smoke.TimedOut as e:
        return f"the healthy retry timed out after {e.limit_s:g} s"
    if record is None or record["status"] != "ok":
        end = "with no record" if record is None else record["status"]
        return f"the healthy retry ended {end}"
    if problem := smoke.exit_problem(record, code):
        return f"the healthy retry: {problem}"
    report = [*smoke.PRISM, "report", str(records), "--plan", str(plan), "--json"]
    done = subprocess.run(
        report, check=False, capture_output=True, text=True, cwd=smoke.ROOT
    )
    doc = json.loads(done.stdout)
    reasons = [c["reason"] for c in doc["criteria"] if c["verdict"] == "fail"]
    if doc["verdict"] == "fail" and "verify mismatch" in reasons:
        return ""
    return (
        f"the plan judged the run and its healthy retry {doc['verdict']}, "
        f"failing on {reasons or 'nothing'}"
    )


def _problem(
    name: str,
    fault: str | None,
    cell: Cell | None,
    run: _Run,
    clean: dict[str, Any] | None,
    fires: bool = True,
) -> str:
    """Return what went wrong in `run` of benchmark `name` and `fault`, whose cell
    is `cell`, given the benchmark's clean record `clean`, or an empty string. A run whose launcher exit
    code differs from the one its record's end gives goes wrong too, except a
    rank-loss compound run whose later error fired and whose launcher exited
    128 + SIGKILL. A call fault
    meets only a call of the scenario, so it counts as read, unless it is
    `judged`, whose run must show it in a check's `faults` (`judged_fault`), and
    only such a run's witnesses can show the fault counted. The scenario met the
    fault, as `verdict` says, when a call fault broke a call, which the broken
    paths show apart from any check, or when it read a fault in a directory
    entry. A `foreign_entry` run that planted its name must also end as
    `foreign_end` allows. A compound fault's run ends as `compound_verdict`
    says, its later error firing unless `fires` is False. A run that reached its
    limit is `timed out`, whatever its cell says."""
    if run.timed_out is not None:
        return f"timed out after {run.timed_out:g} s"
    if fault in COMPOUNDS:
        assert cell is not None
        raises = None if COMPOUNDS[fault].lost else COMPOUNDS[fault].raises
        found = compound_verdict(cell, run.record, run.broken, run.later, fires, raises)
        problem = "; ".join(p for p in (found, run.retried) if p)
        if COMPOUNDS[fault].lost and run.later and run.code == 128 + signal.SIGKILL:
            # The launcher exits 128 + SIGKILL for the rank the fault killed.
            return problem
        return problem or smoke.exit_problem(run.record, run.code)
    planted = FAULTS.get(fault or "")
    place = PLACES.get(smoke.scenario_of(name), Place())
    read, unseen, witnesses = run.read, "", []
    met = isinstance(planted, CallFault) or (
        isinstance(planted, StoredFault) and planted.entry and run.read
    )
    if isinstance(planted, CallFault):
        read = planted.judged is None or (
            run.record is not None
            and judged_fault(
                run.record, clean, planted.judged, place.timed, place.beyond
            )
        )
        unseen = (
            "no check counted the fault in its faults, or one that did judged fewer "
            "reads than the clean run"
        )
        witnesses = run.witnesses if planted.judged else []
    elif run.rewritten and run.broken:
        unseen = f"nothing read {run.broken[0]} before it was rewritten"
    problem = verdict(
        cell,
        run.record,
        run.broken,
        read,
        unseen,
        met,
        witnesses,
        clean,
        place.timed,
        place.beyond,
    )
    if not problem and fault == "foreign_entry" and run.broken:
        problem = foreign_end(run.record, run.output)
    return problem or smoke.exit_problem(run.record, run.code)


def run_limit_s(name: str, row: Mapping[str, object]) -> float:
    """The seconds a run of benchmark `name` with the params `row` may take:
    `RUN_BASE_S`, plus the hold and late start the tool may add, `HOLD_S` and
    `LATE_S`, plus `WAIT_MARGIN` times the sum of its `WAIT_PARAMS`, each the row's
    value or the scenario's default, and 0 when None."""
    fields = load_scenario(smoke.scenario_of(name)).Params.model_fields
    waits = 0.0
    for param, to_s in WAIT_PARAMS.items():
        value = row.get(param, fields[param].default) if param in fields else None
        if isinstance(value, int | float):
            waits += value * to_s
    return RUN_BASE_S + HOLD_S + LATE_S + WAIT_MARGIN * waits


def _met_by_default(fault: StoredFault | CallFault) -> bool:
    """Whether a run without `--na` runs the `n/a` cells of `fault`: a call fault,
    or a stored fault in a directory entry, since `verdict` can tell when a run
    met either one, and an `n/a` cell's run that met it fails."""
    return isinstance(fault, CallFault) or fault.entry


def _row(row: Mapping[str, object], name: str, label: str) -> dict[str, object]:
    """The params of the run `label` of benchmark `name`, a fault or `clean`, or
    `clean+<fault>` for the clean run with that fault's params: its smoke row
    `row` with the params that `Place.params` gives the fault set over it. A
    compound fault takes its defect's params."""
    extra = PLACES.get(smoke.scenario_of(name), Place()).params
    fault = label.removeprefix("clean+")
    fault = COMPOUNDS[fault].defect if fault in COMPOUNDS else fault
    return {**row, **extra.get(fault, {})}


def shard(
    names: Collection[str],
    value: str,
    costs: Mapping[str, float] = MappingProxyType({}),
) -> list[tuple[str, int, int]]:
    """The parts of the benchmarks `names` in shard `value`, `K/N` with 1 <= K <= N,
    each as its name, its part p, and its count of parts n, from 1. A benchmark
    whose cost in `costs` exceeds `PART_S` splits into the fewest parts of at most
    `PART_S` each, and each other benchmark is one part. Each part, the costliest
    first, goes to the shard whose parts cost least so far, the lowest K on a tie,
    so the N shards hold each part once, and the split depends only on the names
    and costs. A name without a cost weighs the median cost of the others, or 1.
    Raises ValueError for any other `value`, and when N exceeds the number of
    parts, since a shard with nothing would pass without checking any."""
    k, _, n = value.partition("/")
    index, count = int(k), int(n)
    if not 1 <= index <= count:
        raise ValueError(f"{value!r} is not K/N with 1 <= K <= N")
    known = sorted(costs[name] for name in names if name in costs)
    default = known[len(known) // 2] if known else 1.0
    parts = []
    for name in sorted(names):
        cost = costs.get(name, default)
        split = max(1, math.ceil(cost / PART_S))
        parts += [(cost / split, name, p, split) for p in range(1, split + 1)]
    if count > len(parts):
        raise ValueError(f"{value!r} splits {len(parts)} parts into {count} shards")
    loads = [0.0] * count
    kept: list[tuple[str, int, int]] = []
    for cost, name, p, split in sorted(parts, key=lambda part: (-part[0], part[1:])):
        least = min(range(count), key=lambda i: (loads[i], i))
        loads[least] += cost
        if least == index - 1:
            kept.append((name, p, split))
    return sorted(kept)


def load_costs(path: Path = COSTS) -> dict[str, float]:
    """The cost of each benchmark in `path` (`COSTS`)."""
    return TypeAdapter(dict[str, float]).validate_json(path.read_text())


def main(argv: Sequence[str] | None = None) -> int:
    """Run every cell of the matrix, `--jobs` runs at a time, or the rank program
    with `rank`, and return 1 when a run does not end as its cell says, or a
    compound run's later error does not fire where `UNCOVERED` leaves the run out,
    else 0. Exit 2 when `--only` names a benchmark that the matrix lacks or whose
    row is `Elsewhere`, since no run would check it, or when `--shard` is not K/N
    or names more shards than benchmarks."""
    args_in = list(sys.argv[1:] if argv is None else argv)
    if args_in[:1] == ["rank"]:
        return rank_main(args_in[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="runs and records")
    parser.add_argument("--only", action="append", help="run only this benchmark")
    parser.add_argument("--shard", help="run only shard K/N of the benchmarks")
    parser.add_argument(
        "--jobs", type=int, default=len(allowed_cpus()), help="runs at a time"
    )
    parser.add_argument(
        "--late", choices=["lead", "others"], help="ranks that start each phase late"
    )
    parser.add_argument(
        "--na",
        action="store_true",
        help="run the n/a cells of stored faults in file bytes too",
    )
    args = parser.parse_args(args_in)
    rows: dict[str, dict[str, object]] = json.loads(smoke.PARAMS.read_text())
    matrix, uncovered_runs = load(), load_uncovered()
    if unknown := sorted(set(args.only or ()) - matrix.keys()):
        parser.error(
            f"--only names {', '.join(unknown)}, which has no row in the matrix"
        )
    if elsewhere := sorted(
        n for n in args.only or () if isinstance(matrix[n], Elsewhere)
    ):
        parser.error(f"--only names {', '.join(elsewhere)}, whose faults run elsewhere")
    benchmarks = {
        name: cells
        for name, cells in sorted(matrix.items())
        if not isinstance(cells, Elsewhere) and (not args.only or name in args.only)
    }
    parts = {name: [(1, 1)] for name in benchmarks}
    if args.shard is not None:
        try:
            kept = shard(benchmarks, args.shard, load_costs())
        except ValueError as e:
            parser.error(f"--shard: {e}")
        parts = {name: [(p, n) for b, p, n in kept if b == name] for name, _, _ in kept}
        benchmarks = {name: benchmarks[name] for name in parts}
    runs: list[tuple[str, str | None, str]] = []
    for name, cells in benchmarks.items():
        faults = [
            f
            for f, c in cells.items()
            if args.na or c.outcome != "n/a" or _met_by_default(FAULTS[f])
        ]
        extra = PLACES.get(smoke.scenario_of(name), Place()).params
        # One clean run per set of params, before the fault runs that need it.
        cleans = ["clean", *(f"clean+{f}" for f in faults if f in extra)]
        runs += [(name, None, label) for label in cleans]
        rest = [(name, f, f) for f in faults]
        rest += [(name, c, c) for c in COMPOUNDS if compound_cell(cells, c) is not None]
        # Each part of a split benchmark runs its clean runs and every nth other.
        runs += [run for p, n in parts[name] for run in rest[p - 1 :: n]]
    names = [name for name, _, _ in runs]
    params = [_row(rows[name], name, label) for name, _, label in runs]
    run_cells: list[Cell | None] = []
    for name, fault, _ in runs:
        if fault in COMPOUNDS:
            run_cells.append(compound_cell(benchmarks[name], fault))
        else:
            run_cells.append(None if fault is None else benchmarks[name][fault])
    clean: dict[tuple[str, str], dict[str, Any] | None] = {}
    failed = 0
    uncovered: list[str] = []
    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        ends = pool.map(
            _run_one,
            names,
            [fault for _, fault, _ in runs],
            [args.out.resolve()] * len(runs),
            params,
            [args.late] * len(runs),
            [run_limit_s(name, row) for name, row in zip(names, params)],
            [label for _, _, label in runs],
            [
                FIRE_TRIES
                if fault in COMPOUNDS and name not in uncovered_runs[fault]
                else 1
                for name, fault, _ in runs
            ],
            run_cells,
        )
        for i, ((name, fault, label), run) in enumerate(zip(runs, ends)):
            if fault is None:
                clean[name, label] = run.record
            fires = name not in uncovered_runs.get(fault or "", ())
            own = f"clean+{fault}"
            baseline = clean.get((name, own), clean[name, "clean"])
            problem = _problem(name, fault, run_cells[i], run, baseline, fires)
            line = f"{name:<26} {label:<20} {run.took:5.1f} s"
            if run.port_retries:
                line += f" (port taken, try {run.port_retries + 1})"
            if run.fire_retries:
                line += f" (later error unfired, try {run.fire_retries + 1})"
            if run.record is not None and run.record.get("failed_phase") is not None:
                line += " failed_phase kept"
            end = problem or "ok"
            if fault in COMPOUNDS and not run.later and not problem:
                end = f"uncovered, {_unfired(fault)}"
                uncovered.append(f"{name} {fault}")
            print(f"{line} {end}", flush=True)
            if problem:
                print(run.output, flush=True)
                failed += 1
            if names[i + 1 : i + 2] != [name]:
                tally = Counter(map(grade, benchmarks[name].values()))
                print(
                    f"{name}: {tally['caught']} caught, {tally['counted']} counted, "
                    f"{tally['absorbed']} absorbed, {tally['not attributed']} not "
                    f"attributed, {tally['gap']} gaps, {tally['n/a']} n/a",
                    flush=True,
                )
    if compounds := sum(fault in COMPOUNDS for _, fault, _ in runs):
        print(
            f"fault_matrix: {len(uncovered)} of {compounds} compound runs uncovered, "
            "whose later error never fired, so they prove nothing past their defect",
            flush=True,
        )
    print(f"fault_matrix: {failed} runs failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
