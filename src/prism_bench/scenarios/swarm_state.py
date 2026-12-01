# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`swarm.state`, a keyed state store that every rank updates by lock and replace
or by linking versions, judged with the `coord` promise table."""

from __future__ import annotations

import fcntl
import functools
import os
import random
import struct
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, NamedTuple

from pydantic import Field, PositiveInt, model_validator

from prism_bench.dist.context import RankContext
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import PhaseHazards, Property, WorkloadInfo
from prism_bench.scenarios.access import MAX_ZIPF_S, zipf_cum
from prism_bench.scenarios.base import (
    ByteCount,
    Check,
    Json,
    JudgeContext,
    Mount,
    ParamsBase,
    PhaseSpec,
    PropertyCheck,
    Requirement,
    RunContext,
    VerifyContext,
    op_range,
)
from prism_bench.scenarios.coord import (
    LOCK_PROPERTY,
    FdLock,
    FdLockKind,
    Pairing,
    WaitTally,
    check_shared_mounts,
    check_world,
    lock_wait,
    nodes_error,
    remove_shared,
)
from prism_bench.scenarios.swarm import stonewall_ns
from prism_bench.storage.buffers import seeded_bytes
from prism_bench.storage.cache import CachePolicy, Durability, IoMode
from prism_bench.storage.faults import (
    Fault,
    FaultTally,
    HeldFd,
    close_all,
    listed_names,
    missing,
    read_before,
    read_into_and_close,
    read_whole_and_close,
)
from prism_bench.storage.posix import (
    apply_durability,
    closing_on_error,
    write_full,
)
from prism_bench.units import PositiveSeconds
from prism_bench.verdict import Tally

Style = Literal["lock_replace", "link"]


def zipf_key(seed: int, rank: int, n: int, keys: int, s: float) -> int:
    """Return the key that op `n` of `rank` updates, drawn from `keys` keys with key
    k weighted `1 / (k + 1) ** s` by `random.Random(f"{seed}:{rank}:{n}")`."""
    rng = random.Random(f"{seed}:{rank}:{n}")
    return rng.choices(range(keys), cum_weights=zipf_cum(keys, s))[0]


def state_promised(
    style: Style, lock_kind: FdLockKind, promises: frozenset[Property]
) -> bool:
    """Return whether `promises`, the properties that every rank's mount promises
    (`RunContext.promises`), cover the check of `style`: `link_exclusive` for
    `link`, and for `lock_replace` `close_to_open` together with the exclusion of
    `lock_kind` and `excl_create`.

    A `lock_replace` update reads the key through open-time revalidation after a
    lock on another file, the sidecar. That is the pattern `coord.lock` leaves
    unpromised on NFS for `excl_file`, because a coarse change attribute can miss an
    update inside one timestamp tick, so it is promised on `local` and not on `nfs`.
    Neither `nfs` nor `lustre` promises `link_exclusive`, so `link` is promised
    only on `local`.
    """
    if style == "link":
        return "link_exclusive" in promises
    return {"close_to_open", LOCK_PROPERTY[lock_kind], "excl_create"} <= promises


def check_state_counters(
    ops_by_key: Mapping[int, int],
    counters: Mapping[int, int],
    unwritten: Mapping[int, int],
    paths: Sequence[str],
) -> Tally:
    """Judge `close_to_open` for `lock_replace` from the ops that updated each key,
    its final counter, and the ops on it that wrote nothing, because their read got
    ESTALE, gave a damaged value, or failed. Key k is the file at `paths[k]`.

    `checked` is the updates written, the ops minus the unwritten ones. Each key
    adds the distance between its counter and its updates written, so a lost
    update and a count above the updates written each add one. The example names
    the first key out of step and how many updates it lost or gained."""
    checked = violations = 0
    bad: list[str] = []
    for key, ops in sorted(ops_by_key.items()):
        written = ops - unwritten.get(key, 0)
        held = counters[key]
        checked += written
        violations += abs(written - held)
        if written != held:
            off = (
                f"{written - held} lost"
                if held < written
                else f"{held - written} extra"
            )
            bad.append(
                f"{paths[key]} holds counter {held} after {written} updates, {off}"
            )
    return Tally("close_to_open", checked, violations, next(iter(bad), None))


def check_state_links(
    wins_by_rank: Mapping[int, Sequence[tuple[int, int]]],
    disk: Mapping[int, Mapping[int, int]],
    paths: Sequence[str],
) -> Tally:
    """Judge `link_exclusive` for `link` from each rank's wins, `(key, version)`
    pairs, and `disk`, which maps each key to its versions above 0 and the writer
    stamped in each. Key k is the directory at `paths[k]`, which holds version v as
    `v<v:09d>`. `checked` is the versions on disk and each version won more than
    once, which `disk` may leave out when its read or its key's listing failed. A
    version whose recorded wins are not one win by its stamped writer, a double
    win or a lost reply, is one violation, and so is a recorded win with no
    version on disk, and a version won more than once, by one rank or by more.
    The example names the first violation in key and version order."""
    claims: dict[tuple[int, int], list[int]] = {}
    for rank, wins in wins_by_rank.items():
        for win in wins:
            claims.setdefault(win, []).append(rank)
    bad: list[str] = []
    checked = sum(len(v) for v in disk.values())
    for key, versions in sorted(disk.items()):
        for version, writer in sorted(versions.items()):
            ranks = claims.pop((key, version), [])
            if ranks != [writer]:
                bad.append(
                    f"{paths[key]}/v{version:09d} stamped by rank {writer}, "
                    f"won by {sorted(ranks)}"
                )
    for (key, version), ranks in sorted(claims.items()):
        # Two wins break the property whatever the version's file holds, also
        # when no read of it worked.
        where = "" if len(ranks) > 1 else ", not on disk"
        checked += len(ranks) > 1
        bad.append(f"{paths[key]}/v{version:09d} won by {sorted(ranks)}{where}")
    return Tally("link_exclusive", checked, len(bad), next(iter(bad), None))


def read_property(style: Style) -> Property:
    """Return the property that judges the update reads of `style`."""
    return "close_to_open" if style == "link" else "atomic_replace"


_VALUE = struct.Struct("<QQI")


def _value(version: int, counter: int, writer: int, filler: bytes) -> bytes:
    """Return one value: the header `(version, counter, writer)` little-endian,
    `filler`, and the header again."""
    header = _VALUE.pack(version, counter, writer)
    return header + filler + header


def _key_file(key: int, version: int | None, key_dirs: int) -> str:
    """Return the name of key `key` under `state/`, or of its version `version`,
    in the directory `d<key mod key_dirs>` when `key_dirs` is above 1."""
    name = f"k{key:05d}" if key_dirs == 1 else f"d{key % key_dirs}/k{key:05d}"
    return name if version is None else f"{name}/v{version:09d}"


def _fault(data: bytes, filler: bytes, version: int | None) -> str | None:
    """Return why `data` is not a whole value around `filler`, or None: a wrong
    length, a changed filler byte, two headers that differ, as a write torn between
    two versions leaves, or a header that `_stamp_fault` rejects for `version`."""
    h = _VALUE.size
    if len(data) != 2 * h + len(filler):
        return f"read {len(data)} of {2 * h + len(filler)} bytes"
    if data[h:-h] != filler:
        return "filler differs"
    if data[:h] != data[-h:]:
        return "headers differ"
    return _stamp_fault(data, version)


def _stamp_fault(data: bytes, version: int | None) -> str | None:
    """Return `version <v> counter <c>` when the header that `data` starts with
    holds a version other than its counter, or, for a `link` version `version`,
    a version other than `version`, else None. Every write stamps the version and
    the counter it read plus 1, so no write leaves a header whose two differ."""
    stamped, counter, _ = _VALUE.unpack_from(data)
    if stamped != counter or (version is not None and stamped != version):
        return f"version {stamped} counter {counter}"
    return None


def _prefix_fault(data: bytes, filler: bytes, version: int | None) -> str | None:
    """Return why `data`, the bytes a read of a value got before it failed, are
    already not the start of a whole value around `filler`, or None, in the
    order `_fault` judges a whole value: more bytes than a value holds, a changed
    filler byte, bytes of the second header unlike the start of the first, as a
    write torn between two versions leaves, or a whole first header that
    `_stamp_fault` rejects for `version`."""
    h = _VALUE.size
    end = h + len(filler)
    if len(data) > end + h:
        return f"read {len(data)} of {end + h} bytes"
    if not filler.startswith(data[h:end]):
        return "filler differs"
    if not data.startswith(data[end:]):
        return "headers differ"
    if len(data) >= h:
        return _stamp_fault(data, version)
    return None


def _write_value(path: str, data: bytes, durability: Durability) -> int:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    with closing_on_error(fd):
        moved = write_full(fd, memoryview(data))
    apply_durability(fd, durability, path)
    return moved


_ESTALE = frozenset({"open ESTALE", "read ESTALE", "listdir ESTALE"})
"""The keys of the ESTALE that an update's read or listing can meet, which
`no_estale` counts as a violation and the check of the read's property as no
event."""

_MISSING = frozenset({"open ENOENT"})
"""The keys of a `lock_replace` update read that found no key, a damaged read that
`atomic_replace` counts."""


def _version_numbers(names: Sequence[str]) -> list[int]:
    """Return the versions that the `v<version>` names among `names`, the entries
    of a key's directory under `link`, hold."""
    return [int(name[1:]) for name in names if name.startswith("v")]


class _Facts(NamedTuple):
    """Every rank's updates as rank 0's verify judges the keys by them: the ops on
    each key, the updates that wrote nothing on each key, an estale, an unread,
    or a damaged read, the rank of each win of each `link` version, and the
    versions won of each key."""

    ops: dict[int, int]
    unwritten: dict[int, int]
    claims: dict[tuple[int, int], list[int]]
    won: dict[int, set[int]]

    @classmethod
    def of(cls, shares: Sequence[Json], keys: int) -> _Facts:
        """Return the facts of `shares`, every rank's `exchange` share in rank
        order, over `keys` keys."""
        ops = {k: sum(s["ops"][k] for s in shares) for k in range(keys)}
        corrupt = Counter(key for s in shares for key, _ in s["corrupt"])
        # An unread op wrote nothing, as an estale op or a damaged read did.
        unwritten = {
            k: sum(s["estales"][k] + s["unread"][k] for s in shares) + corrupt[k]
            for k in range(keys)
        }
        claims: dict[tuple[int, int], list[int]] = {}
        won: dict[int, set[int]] = {k: set() for k in range(keys)}
        for rank, share in enumerate(shares):
            # The hub sends JSON, so each win arrives as a list.
            for k, v in share["wins"]:
                claims.setdefault((k, v), []).append(rank)
                won[k].add(v)
        return cls(ops, unwritten, claims, won)

    def doubles(self, key: int) -> set[int]:
        """Return the versions of key `key` won more than once."""
        return {v for v in self.won[key] if len(self.claims[key, v]) > 1}

    def events(self, style: Style, key: int) -> int:
        """Return the events of key `key` that its block of rank 0's verify plans
        in the check of `_store_property` (`_read_store`): under `lock_replace`
        the updates written to the key, and under `link` the versions of it won
        once, since verify judges each version won more than once before it reads
        any key."""
        if style == "lock_replace":
            return self.ops[key] - self.unwritten[key]
        return len(self.won[key]) - len(self.doubles(key))


def _store_property(style: Style) -> Property:
    """Return the property of the check that rank 0's verify judges the keys by:
    `close_to_open` for the counters of `lock_replace` and `link_exclusive` for
    the versions of `link`."""
    return "close_to_open" if style == "lock_replace" else "link_exclusive"


def _judge_events(check: PropertyCheck, tally: Tally) -> None:
    """Record in `check` the events of `tally`, what one key's counter showed: as
    many judged events as the larger of its `checked` and its `violations`, the
    first `violations` of them violations in the words of its example."""
    check.read_events(
        max(tally.checked, tally.violations), tally.violations, tally.example
    )


def _judge_version(
    store: PropertyCheck,
    facts: _Facts,
    key: int,
    version: int,
    writer: int | None,
    paths: Sequence[str],
    *,
    reads: int = 1,
) -> bool:
    """Record in `store` the judgment of version `version` of `link` key `key` by
    `check_state_links`, from its wins and `writer`, the rank stamped in its
    file. The writer is None if a complete listing omitted the version or its
    wins alone prove a violation. Count the version once by default. A later
    whole read uses `reads=0`. Return whether the judgment found a violation."""
    win = (key, version)
    disk = {} if writer is None else {key: {version: writer}}
    ranks = facts.claims.get(win, [])
    wins = {rank: [win] * ranks.count(rank) for rank in ranks}
    words = check_state_links(wins, disk, paths).example
    store.read(words, _itself, reads=reads)
    return words is not None


def _itself(words: str | None) -> str | None:
    """Judge an event by `words`, what is wrong with it, or None when it holds."""
    return words


class StateParams(ParamsBase):
    """The params of `swarm.state`."""

    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        v: {"key_dirs": 1} for v in (5, 9)
    }

    style: Style = "lock_replace"
    """`lock_replace` locks a sidecar, reads the key, and replaces it by temp file
    and rename, as a queue file guarded by a lock is updated. `link` publishes
    write-once versions with `link(tmp, final)`, as a write-once store does."""
    lock_kind: FdLockKind = "flock"
    """The `lock_replace` sidecar lock: `flock`, taken with `fcntl.flock`, or `fcntl`
    record locks with `fcntl.lockf`."""
    keys: PositiveInt = 64
    """Keys in the store. 1 is the queue shape, and the rest are guesses."""
    key_dirs: PositiveInt = 1
    """Directories the keys are spread over, key k with its side file and temporary
    files in `state/d<k mod key_dirs>/`, as a store sharded by directory is. 1
    keeps every key directly in `state/`. A filesystem can serialize creates and
    renames in one directory, and an NFS client revalidates its cached names one
    directory at a time (nfs(5)), so this sets how many directories share the
    updates."""
    zipf_s: Annotated[float, Field(ge=0, le=MAX_ZIPF_S)] = 1.1
    """Skew of key popularity, key k weighted `1 / (k + 1) ** zipf_s`, and 0 is
    uniform, at most `MAX_ZIPF_S`, 16. A guess, since key popularity is not
    measured."""
    value_size: Annotated[ByteCount, Field(ge=64)] = 6144
    """Bytes in each value, such as `6KiB`, at least 64."""
    ops_per_rank: PositiveInt = 200
    """Update attempts each rank makes, one op each, as `coord.lock` makes, a cap
    when `duration_s` is set."""
    durability: Literal["close", "fsync"] = "close"
    """What ends a value's write before its rename or link: `close`, or `fsync` then
    close."""
    placement: Pairing = "cross_node"
    """`cross_node` needs 2 or more nodes, since same-node ranks share one client
    cache and hide faults. Every rank updates, so it places no roles.
    `same_node` runs on 1 node."""
    seed: int = 0
    """Seed of the key draws and the values' filler."""
    duration_s: PositiveSeconds | None = 300.0
    """Seconds after which each rank starts no new update, the stonewall. Under
    `lock_replace` an update waiting for the lock then waits until it takes it, so
    a rank can stop long after the stonewall. Null makes all `ops_per_rank`."""

    @model_validator(mode="after")
    def _dirs_hold_keys(self) -> StateParams:
        if self.key_dirs > self.keys:
            raise ValueError(
                f"key_dirs must be at most keys ({self.keys}), so every directory "
                "holds a key"
            )
        return self

    def world_error(self, world_size: int, nodes: tuple[int, int] | None) -> str | None:
        return nodes_error(self.placement, nodes, "placement")


class StateScenario:
    """Update a keyed state store from every rank.

    In phase `update` an op reads and rewrites one key that `zipf_key` picks, in
    `state/`, or in `state/d<key mod key_dirs>/`. Under `lock_replace` it takes a
    `flock` or `fcntl` lock on `k<i:05d>.lock`, reads `k<i:05d>`, writes
    `k<i:05d>.<rank>.tmp`, renames that over the key, and unlocks. Under `link` it lists
    `k<i:05d>/`, reads the newest version, and hard links `.tmp.<rank>.<op>` to the next
    `v<version:09d>`, retrying when another rank took the name. A read that gets ESTALE,
    a damaged value, or a storage error ends the attempt unwritten. The update reads'
    checks record `no_estale` and `atomic_replace` or `close_to_open` as each read is
    judged, then rank 0's verify reads every key and records `close_to_open` under
    `lock_replace` or `link_exclusive` under `link`. A promised violation, or a damaged
    value that rank 0 reads, fails the run with `verify_mismatch` (exit 4), and a
    mount without the lock with `io_error` (exit 4).
    Setup raises `ContextConflict` (exit 2) for `cross_node` on 1 node or a multi-node
    job on a `local` mount.

    See the benchmark page.
    """

    name: ClassVar[str] = "swarm.state"
    version: ClassVar[int] = 10
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit=(
            "one attempted key update that met no storage error, which a damaged "
            "read ends unwritten"
        ),
        synchronized=False,
        param_scale={"ops_per_rank": "per_rank", "value_size": "per_rank"},
    )
    Params = StateParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._durability = Durability.CLOSE
        self._filler = b""
        self._buf = memoryview(b"")
        self._keys: list[str] = []
        self._draws: list[int] = []
        self._tmps: list[str] = []
        self._lock = FdLock("flock")
        self._locks: list[HeldFd] = []
        # The clock reading when the lock call of the latest `lock_replace` attempt
        # returned, None under `link`, which takes no lock.
        self._took: int | None = None
        self._waits = WaitTally()
        # The first storage error the running update attempt met, which fails its
        # op.
        self._met: Fault | None = None
        self._ops: list[int] = []
        self._estales: list[int] = []
        self._unread: list[int] = []
        self._faults = FaultTally()
        # The checks of the update reads, `no_estale` and the property that
        # `read_property` names, made when phase `update` starts.
        self._fresh: PropertyCheck | None = None
        self._whole: PropertyCheck | None = None
        self._style: Style = "lock_replace"
        self._rank = 0
        self._reads = 0
        self._retries = 0
        self._corrupt: list[tuple[int, str]] = []
        self._wins: list[tuple[int, int]] = []

    def phases(self, params: StateParams) -> list[PhaseSpec]:
        return [
            PhaseSpec(
                "update",
                SpanKind.MEASURED,
                CachePolicy.AS_IS,
                params.ops_per_rank,
                stonewall_ns(params.duration_s),
            )
        ]

    @staticmethod
    def unpromised(
        params: StateParams,
        rank: RankContext,
        mounts: Sequence[Mount],
        promises: frozenset[Property],
    ) -> frozenset[Property]:
        """Return `close_to_open` for a `lock_replace` run whose `promises` do not
        cover its counter check as `state_promised` says, and nothing otherwise."""
        if params.style == "lock_replace" and not state_promised(
            params.style, params.lock_kind, promises
        ):
            return frozenset({"close_to_open"})
        return frozenset()

    def setup(self, ctx: RunContext, params: StateParams) -> None:
        check_world(ctx.rank, params)
        check_shared_mounts(ctx.rank, ctx.mounts, self.name)
        self._style = params.style
        self._rank = ctx.rank.rank
        size = params.value_size
        self._durability = Durability(params.durability)
        ctx.record_data(IoMode.BUFFERED, self._durability, params.seed)
        self._filler = seeded_bytes(random.Random(params.seed), size - 2 * _VALUE.size)
        # One byte longer than a value, so a read that fills the buffer found
        # trailing bytes.
        self._buf = memoryview(bytearray(size + 1))
        root = ctx.workdir / "state"
        self._keys = [
            str(root / _key_file(key, None, params.key_dirs))
            for key in range(params.keys)
        ]
        self._draws = [
            zipf_key(params.seed, ctx.rank.rank, n, params.keys, params.zipf_s)
            for n in range(params.ops_per_rank)
        ]
        self._ops = [0] * params.keys
        self._estales = [0] * params.keys
        self._unread = [0] * params.keys
        for parent in dict.fromkeys(os.path.dirname(path) for path in self._keys):
            os.makedirs(parent, exist_ok=True)
        if ctx.rank.rank == 0:
            ctx.read_set("verify", self._keys)
            first = _value(0, 0, 0, self._filler)
            for path in self._keys:
                if params.style == "link":
                    os.mkdir(path)
                    path = f"{path}/v000000000"
                _write_value(path, first, Durability.CLOSE)
        if params.style == "lock_replace":
            self._lock = FdLock(params.lock_kind)
            self._tmps = [f"{path}.{ctx.rank.rank}.tmp" for path in self._keys]
            for path in self._keys:
                fd = os.open(f"{path}.lock", os.O_RDWR | os.O_CREAT, 0o644)
                self._locks.append(HeldFd(f"{path}.lock", fd))

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: StateParams, rec: Recorder
    ) -> None:
        rank = ctx.rank.rank
        # Queued first, so a phase that raises keeps the raw doc.
        ctx.defer_call(functools.partial(self._keep_raw, ctx))
        self._fresh = ctx.check(phase.name, "no_estale", evidence=_ESTALE, unit="reads")
        missing = _MISSING if params.style == "lock_replace" else frozenset()
        self._whole = ctx.check(
            phase.name,
            read_property(params.style),
            evidence=missing,
            expected=_ESTALE,
            unit="reads",
        )
        update = self._replace if params.style == "lock_replace" else self._link
        for n in op_range(phase.iterations, phase, ctx):
            key = self._draws[n]
            self._met = None
            with rec.op(0) as op:
                op.set_bytes(update(ctx, rank, key, n))
                if self._met is not None:
                    op.fail(self._met.errno)
            self._ops[key] += 1
            if self._took is not None and self._met is None:
                wait, hold = self._took - op.t0_ns, op.t1_ns - self._took
                self._waits.add(op.t0_ns - rec.t0_ns, wait, hold, f"key {key}")

    def _keep_raw(self, ctx: RunContext) -> None:
        """Keep the rank's raw doc of `update`: `reads`, its read attempts,
        `retries`, the `link` tries it made again after another rank took the
        version, and the `FaultTally.doc` fields of the storage errors the reads
        met."""
        doc = {"reads": self._reads, "retries": self._retries}
        ctx.keep_raw("update", doc | self._faults.doc())

    def _read(self, path: str, key: int, n: int, version: int | None) -> int | None:
        """Read `path`, version `version` of `key` under `link`, whole into the
        buffer by `read_into_and_close` and return its length, which the caller
        judges by `_damaged`, or return None when the open or read gets a storage
        error, which `_missed` counts. Each call counts one read attempt. A close
        that fails counts in the faults, in `_met`, and in the read's check apart,
        also after a failed read, and the bytes of a whole read are still
        returned to be judged."""
        assert self._whole is not None
        self._reads += 1
        got, shut = read_into_and_close(path, self._buf)
        where = f"key {key} op {n}"
        if isinstance(got, Fault):
            self._missed(got, key, n, version)
        if shut is not None:
            self._met = self._met or shut
            self._faults.add(where, shut)
            self._whole.met(shut, f"rank {self._rank} {where}")
        if isinstance(got, Fault):
            return None
        return got

    def _missed(
        self, fault: Fault, key: int, n: int, version: int | None = None
    ) -> None:
        """Count `fault`, met by op `n` on `key`, by syscall and errno, and judge it
        by both checks in one read: an ESTALE as one estale of `key`, a violation
        of `no_estale`, under `lock_replace` an open's ENOENT as one missing value
        of `key`, a damaged read of `atomic_replace`, and any other fault as one
        unread of `key`, which fails the run. The bytes that a failed read got
        before it (`read_before`) that `_prefix_fault` finds damaged for
        `version` are instead one damaged read of `key`, judged by the read's
        check as `rank <r> op <n>: <path> holds a damaged value, <why>, before
        <fault>`, with a fault other than ESTALE counted beside it. The op's
        first storage error stays in `_met`."""
        assert self._fresh is not None and self._whole is not None
        where = f"key {key} op {n}"
        said = f"rank {self._rank} {where}"
        self._met = self._met or fault
        self._faults.add(where, fault)
        fresh = fault if fault.errno == "ESTALE" else where
        held = read_before(fault)
        if (cut := _prefix_fault(held, self._filler, version)) is not None:
            why = (
                f"rank {self._rank} op {n}: {fault.path} holds a damaged value, "
                f"{cut}, before {fault.text}"
            )
            self._corrupt.append((key, why))
            self._fresh.read(fresh, _held, said, also=((self._whole, held, _is(why)),))
            if fault.errno != "ESTALE":
                self._whole.met(fault, said)
            return
        self._fresh.read(fresh, _held, said, also=((self._whole, fault, _held),))
        if fault.errno == "ESTALE":
            self._estales[key] += 1
        elif missing(fault) and self._style == "lock_replace":
            self._corrupt.append((key, f"{said}: {fault.text}"))
        else:
            self._unread[key] += 1

    def _damaged(
        self,
        rank: int,
        key: int,
        n: int,
        path: str,
        got: int,
        version: int | None,
    ) -> bool:
        """Judge the `got` bytes read into the buffer from `path` by both checks in
        one read, `no_estale` as held and the read's check for damage, return
        whether they are damaged, as `_fault` says for `version`, and note the
        damage of `key`, which `exchange` shares."""
        assert self._fresh is not None and self._whole is not None
        # A copy to bytes compares by memcmp, where memoryview's == compares item by
        # item (CPython Objects/memoryobject.c), 30 times slower at 6 KiB (measured).
        fault = _fault(bytes(self._buf[:got]), self._filler, version)
        why = None
        if fault is not None:
            why = f"rank {rank} op {n}: {path} holds a damaged value, {fault}"
            self._corrupt.append((key, why))
        self._fresh.read(got, _held, also=((self._whole, got, _is(why)),))
        return fault is not None

    def _replace(self, ctx: RunContext, rank: int, key: int, n: int) -> int:
        """Run one `lock_replace` update attempt of `key` under the lock of its
        held sidecar fd, opened again when an op dropped it, and return the bytes it
        moved. When the lock call returns it keeps the reading of `ctx.clock` in
        `_took`, where the op's hold starts. A storage error of that `open` or of
        the lock call ends the attempt unwritten, counted apart from the reads as
        one unread op of `key`, and a storage error of the unlock call counts there
        too. Either drops the fd, so the next attempt on `key` opens it again, and
        a close of it that fails counts there too."""
        held = self._locks[key]
        where = f"key {key} op {n}"
        fd = held.get()
        if isinstance(fd, Fault):
            self._lock_fault(where, fd)
            self._unread[key] += 1
            return 0
        locked = self._lock.call(fd, fcntl.LOCK_EX, held.path)
        if locked is not None:
            self._lock_fault(where, locked)
            self._unread[key] += 1
            if (shut := held.drop()) is not None:
                self._lock_fault(where, shut)
            return 0
        self._took = ctx.clock.now_ns()
        try:
            path = self._keys[key]
            got = self._read(path, key, n, None)
            if got is None:
                return 0
            if self._damaged(rank, key, n, path, got, None):
                return got
            version, counter, _ = _VALUE.unpack_from(self._buf)
            tmp = self._tmps[key]
            data = _value(version + 1, counter + 1, rank, self._filler)
            moved = got + _write_value(tmp, data, self._durability)
            os.rename(tmp, self._keys[key])
            return moved
        finally:
            unlocked = self._lock.call(fd, fcntl.LOCK_UN, held.path)
            if unlocked is not None:
                self._lock_fault(where, unlocked)
                if (shut := held.drop()) is not None:
                    self._lock_fault(where, shut)

    def _lock_fault(self, where: str, fault: Fault) -> None:
        """Count `fault`, met by the lock calls of the update at `where`, in the
        read's check, which fails the run on it."""
        assert self._whole is not None
        self._met = self._met or fault
        self._whole.met(fault, f"rank {self._rank} {where}")

    def _link(self, ctx: RunContext, rank: int, key: int, n: int) -> int:
        """Run one `link` update attempt of `key` and return the bytes it moved. A
        listing of the key's directory that gets a storage error ends the attempt
        and counts as one read attempt, since it stands for the read it stopped.

        A link that finds its name taken counts one retry, and the next try reads
        the newest version the listing shows, but never one below the name that was
        taken, which exists. So each try links a higher version than the one before,
        a listing that does not show the newest versions cannot hold the op in
        place, and an op retries at most once per version the other ops linked."""
        key_dir = self._keys[key]
        tmp = f"{key_dir}/.tmp.{rank}.{n}"
        moved = 0
        # Setup wrote version 0, so it exists whatever a listing shows.
        taken = 0
        while True:
            # The op links above the newest version of a whole listing, so a
            # partial one ends it as a failed read.
            names, fault = listed_names(key_dir)
            if fault is not None:
                self._reads += 1
                self._missed(fault, key, n)
                return moved
            v = max([taken, *_version_numbers(names)])
            path = f"{key_dir}/v{v:09d}"
            got = self._read(path, key, n, v)
            if got is None:
                return moved
            moved += got
            if self._damaged(rank, key, n, path, got, v):
                return moved
            data = _value(v + 1, v + 1, rank, self._filler)
            moved += _write_value(tmp, data, self._durability)
            try:
                os.link(tmp, f"{key_dir}/v{v + 1:09d}")
            except FileExistsError:
                self._retries += 1
                taken = v + 1
                continue
            os.unlink(tmp)
            self._wins.append((key, v + 1))
            return moved

    def exchange(self, ctx: VerifyContext, params: StateParams) -> Json:
        """Return what rank 0's verify needs of this rank's updates to judge the
        keys it reads: its ops, its estales, its unread and damaged updates by
        key, its `link` wins, and its lock waits."""
        return {
            "ops": self._ops,
            "estales": self._estales,
            "unread": self._unread,
            "corrupt": self._corrupt,
            "wins": self._wins,
            "waits": self._waits.doc(),
        }

    def verify(self, ctx: VerifyContext, params: StateParams) -> Json:
        """On rank 0, read every key, each read judged for damage by a check of
        verify, and judge the keys against every rank's updates by a check of the
        counter property of `lock_replace`, each key read whole as it reads it, or
        of `link_exclusive` under `link`, each version as the exchange, its key's
        listing, or its read decides it, so each finding stays recorded whatever
        follows. Return, when every rank shared its updates, every rank's lock
        waits, for the judge. Every other rank returns None."""
        if ctx.rank.rank:
            return None
        shares = list(ctx.shared)
        facts = None if None in shares else _Facts.of(shares, params.keys)
        unit = "updates" if params.style == "lock_replace" else "versions"
        store = ctx.check("verify", _store_property(params.style), unit=unit)
        self._read_store(ctx.check("verify"), store, params, facts)
        if facts is None:
            return None
        return {"waits": [s["waits"] for s in shares]}

    @staticmethod
    def judge(ctx: JudgeContext, params: StateParams, docs: Sequence[Json]) -> None:
        """Record every rank's lock waits of `lock_replace` from rank 0's doc."""
        if params.style == "lock_replace":
            lock = f"{params.lock_kind} locks of {params.keys} keys"
            if params.keys == 1:
                lock = f"{params.lock_kind} lock of key 0"
            hazards = PhaseHazards(lock_wait=lock_wait(lock, docs[0]["waits"]))
            ctx.record_hazards("update", hazards)

    def _read_store(
        self,
        check: Check,
        store: PropertyCheck,
        params: StateParams,
        facts: _Facts | None,
    ) -> None:
        """Read every key, each read judged by `check` as `_final` says, and with
        `facts`, every rank's updates, judge the keys by `store`, each judgment
        when it is decided, before any later read that can raise. Under
        `lock_replace` a key read whole is judged by its counter as soon as it
        is read, each event that `check_state_counters` tallies one judgment, as
        `_judge_events` records them, and a key whose read got a storage error
        or a damaged value counts its updates written as skipped. Under `link`
        each version won more than once is judged before any read, since two
        wins break `link_exclusive` whatever its file holds, and
        `_read_versions` judges the other versions of each key.

        Each key's block plans its reads in `check`, the key's file under
        `lock_replace`, and under `link` with `facts` the files of the versions
        written to the key, version 0 and each version won, and its events in
        `store` (`_Facts.events`). A read that raises counts as skipped in
        `check`, and so does each later read that the check planned, and in
        `store` each event of its key that no judgment counted and each event of
        every later key (`Check.planned`). Without `facts` a `link` key plans no
        read, so only the versions that its listing returned count there."""
        lock_replace = params.style == "lock_replace"
        # The versions written to each `link` key, whose files its block plans.
        wrote: list[set[int]] = [set() for _ in range(params.keys)]
        events = [0] * params.keys
        if facts is not None:
            events = [facts.events(params.style, k) for k in range(params.keys)]
        if facts is not None and not lock_replace:
            wrote = [{0} | facts.won[k] for k in range(params.keys)]
            for k in range(params.keys):
                for v in sorted(facts.doubles(k)):
                    _judge_version(store, facts, k, v, None, self._keys)
        files = [1 if lock_replace else len(versions) for versions in wrote]
        with check.planned(sum(files)), store.planned(sum(events)):
            for key in range(params.keys):
                path = Path(self._keys[key])
                with check.planned(files[key]), store.planned(events[key]):
                    if not lock_replace:
                        self._read_versions(check, store, key, path, wrote[key], facts)
                        continue
                    got = self._final(check, path, None)
                    if got is None:
                        store.skip(events[key])
                    elif facts is not None:
                        ops, counters = {key: facts.ops[key]}, {key: got[1]}
                        tally = check_state_counters(
                            ops, counters, facts.unwritten, self._keys
                        )
                        _judge_events(store, tally)

    def _read_versions(
        self,
        check: Check,
        store: PropertyCheck,
        key: int,
        path: Path,
        wrote: set[int],
        facts: _Facts | None,
    ) -> None:
        """Read the versions of `link` key `key`, the directory `path`, a version's
        file once for each `v<version>` name of it that the listing returned,
        each read judged for damage by `check` as `_final` says, so two names of
        one version, such as `v1` and `v000000001`, read its file twice. With
        `facts`, every rank's updates, judge by `store` each version won at most
        once, as `_judge_version` says, when it is decided: once the listing
        returns whole, each version won once that the listing did not return,
        and then each version above 0 that the listing returned. Each such
        version counts once in `link_exclusive`, at its first read that returns
        whole. `store` judges each later whole read of that version with `reads=0`
        unless an earlier whole read showed a wrong writer stamp. It records
        each judgment before the next read. Such a version whose every read
        failed or held a damaged value counts as skipped in `store`, and so does
        each one that a read that raises left unjudged.

        A listing that fails partway shows no version missing, so `store` judges
        none of the key's versions and counts as skipped each version above 0
        that it returned and each version won, of those won at most once. The
        versions a partial listing returned exist, so each is judged for damage
        by `check`, and each version of `wrote`, the versions written to the
        key, that the listing did not return counts as skipped in `check`."""
        names, fault = listed_names(path)
        versions = sorted(_version_numbers(names))
        found = {v for v in versions if v}
        doubles = set() if facts is None else facts.doubles(key)
        with check.planned(len(versions)):
            if check.met(fault, "verify"):
                if facts is not None:
                    store.skip(len((found | facts.won[key]) - doubles))
                for v in versions:
                    self._final(check, path / f"v{v:09d}", v)
                check.skip(len(wrote.difference(versions)))
                return
            if facts is not None:
                for v in sorted(facts.won[key] - doubles - found):
                    _judge_version(store, facts, key, v, None, self._keys)
            unjudged = set() if facts is None else found - doubles
            violated = doubles.copy()
            with store.planned(len(unjudged)):
                for v in versions:
                    got = self._final(check, path / f"v{v:09d}", v)
                    if facts is None or got is None or not v or v in violated:
                        continue
                    if _judge_version(
                        store,
                        facts,
                        key,
                        v,
                        got[2],
                        self._keys,
                        reads=int(v in unjudged),
                    ):
                        violated.add(v)
                    unjudged.discard(v)
                store.skip(len(unjudged))

    def _final(
        self, check: Check, path: Path, version: int | None
    ) -> tuple[int, int, int] | None:
        """Return the `(version, counter, writer)` that the key file `path`,
        version `version` of its key under `link`, holds, or None for a read that
        `check` judged damaged or that a storage error left unread. A value that
        `_fault` finds damaged is wrong data, as `<path> holds a damaged value,
        <why>`, and so are the bytes a failed read got before it when
        `_prefix_fault` finds them damaged, with `, before <fault>` after the why
        and the fault counted beside them. A close that fails after the read
        counts as a fault of the check, and the value is still judged."""
        data, shut = read_whole_and_close(path)
        check.met(shut, "verify")
        if isinstance(data, Fault):
            held = read_before(data)
            if (cut := _prefix_fault(held, self._filler, version)) is not None:
                words = f"{path} holds a damaged value, {cut}, before {data.text}"
                check.read(held, lambda _: words)
                check.met(data, "verify")
                return None
        why = None if isinstance(data, Fault) else _fault(data, self._filler, version)
        damage = None if why is None else f"{path} holds a damaged value, {why}"
        got = check.read(data, lambda _: damage, "verify")
        if got is None or damage is not None:
            return None
        stamped, counter, writer = _VALUE.unpack_from(got)
        return stamped, counter, writer

    def release(self, ctx: RunContext, params: StateParams) -> None:
        close_all(self._locks)

    def teardown(self, ctx: RunContext, params: StateParams) -> None:
        remove_shared(ctx, "state")


def _held(_: object) -> None:
    """Judge a read as one that holds its check's property, as a read whose value
    the check does not judge, such as one `no_estale` judges by its errno."""


def _is(words: str | None) -> Callable[[object], str | None]:
    """Return the judge of a read whose value shows `words`, what is wrong with it,
    or None when it holds."""
    return lambda _: words
