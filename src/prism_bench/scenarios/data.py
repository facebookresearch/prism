# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Data scenarios, whose ops move whole files or ranges of them: their params, the
dataset naming and its manifest, the seeded payload pool every file is cut from,
`data.write`, and `data.read`."""

from __future__ import annotations

import errno
import hashlib
import math
import os
import random
import sys
from collections.abc import Generator, Iterable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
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

from prism_bench.dist.context import ContextConflict
from prism_bench.errors import call_each
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import WorkloadInfo
from prism_bench.scenarios.api import Api, local_fsspec
from prism_bench.scenarios.base import (
    ByteCount,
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
from prism_bench.storage.cache import (
    CachePolicy,
    Durability,
    IoMode,
    sync_filesystems,
)
from prism_bench.storage.faults import (
    Fault,
    classify,
    cleaning_up,
    close_failed,
    close_fault,
    close_file,
    close_named,
    read_and_close,
    storage_failed,
)
from prism_bench.storage.posix import (
    IoError,
    apply_durability,
    close_walk,
    closing_on_error,
    open_for,
    probe_direct,
    read_existing,
    read_full,
    write_full,
    write_whole,
)
from prism_bench.units import PositiveSeconds

# open(2), "O_DIRECT": the buffer, length, and offset must be multiples of the
# logical block size, so 4096 fits disks with 512-byte and 4096-byte blocks alike.
DIRECT_ALIGN = 4096
GRAIN = 4096
POOL_TARGET = 64 * 2**20
VERIFY_CHUNK = 2**20
VERIFY_SAMPLE = 1024
# IO500 caps each process at 1,000,000 files in mdtest-easy (src/phase_mdtest_easy.c).
REREAD_CAP = 1_000_000
"""The most ops of a read phase in which a rank reads its files again, or one pass
when that is longer. Each op keeps its latency and end in memory, and rank 0
reduces those of every rank after the phase."""
MANIFEST = "prism-dataset.json"
# link(2), EPERM: "The filesystem containing oldpath and newpath does not support
# the creation of hard links." Before Linux 6.15, link also fails with ENOSYS on a
# FUSE mount whose daemon has no link op, as libfuse's `fuse_fs_link` returns then.
# Commit 8344213571b2 ("fuse: Return EPERM rather than ENOSYS from link()") made
# it EPERM.
_NO_LINK = (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV, errno.ENOSYS)


PositiveBytes = Annotated[ByteCount, Field(ge=1)]


def _split(value: object) -> object:
    if isinstance(value, str):
        return value.split(",")
    return [value] if isinstance(value, int) else value


class DataParams(ParamsBase):
    """The params of `data.write`, which `data.read` extends."""

    file_size: Annotated[list[PositiveBytes], BeforeValidator(_split)] = Field(
        default=[67108864]
    )
    """Bytes in each file, one phase per size, each size once, such as `4KiB,1MiB`."""
    files_per_rank: PositiveInt = 4
    """Files of each size per rank. Under `duration_s`, `data.write` writes at most
    this many, and `data.read` reads its files again until the stonewall or
    1,000,000 ops unless `cache=cold` with `io_mode=buffered`."""
    block_size: PositiveBytes = 1048576
    """Bytes per write or read call, such as `1MiB`."""
    io_mode: IoMode = IoMode.BUFFERED
    """`buffered` through the page cache, or `direct` with `O_DIRECT`."""
    durability: Durability = Durability.FSYNC
    """What ends each file: `fsync` then close, `close`, or `none`."""
    seed: int = 0
    """The seed of the payload stream."""
    pool_bytes: PositiveBytes | None = None
    """Bytes of the seeded pool every file is cut from, at least 8192, or None for
    64 MiB, rounded down to whole 4 KiB grains."""
    layout: Literal["per_rank", "shared"] = "per_rank"
    """`per_rank` puts each `dir_files` files in their own directory, `shared` puts
    every file in one."""
    dir_files: PositiveInt | None = None
    """Files per directory under `per_rank`, or None for `files_per_rank`."""
    keep: bool = False
    """Leave the dataset in place after the run."""
    dataset_dir: str | None = None
    """A dataset root on the target's mount, relative to the target or absolute.
    Never deleted."""
    duration_s: PositiveSeconds | None = 300.0
    """Seconds after which each rank stops each phase's ops, the stonewall, or None
    for fixed work."""
    node_sweep: PositiveInt | None = None
    """Nodes per measured sub-phase, or None for all. The runner reads it by name."""

    @model_validator(mode="after")
    def _direct_alignment(self) -> DataParams:
        if self.io_mode is IoMode.DIRECT:
            sizes = [("block_size", self.block_size)]
            sizes += [("file_size", s) for s in self.file_size]
            bad = [f"{name}={size}" for name, size in sizes if size % DIRECT_ALIGN]
            if bad:
                raise ValueError(
                    f"io_mode=direct needs multiples of {DIRECT_ALIGN} bytes, not "
                    + ", ".join(bad)
                )
        return self

    @model_validator(mode="after")
    def _pool_holds_two_grains(self) -> DataParams:
        floor = 2 * GRAIN
        if self.pool_bytes is not None and self.pool_bytes < floor:
            raise ValueError(
                f"pool_bytes needs at least two {GRAIN}-byte grains, {floor} bytes, "
                f"not {self.pool_bytes}"
            )
        return self

    @model_validator(mode="after")
    def _dir_files_needs_per_rank(self) -> DataParams:
        if self.dir_files is not None and self.layout != "per_rank":
            raise ValueError("dir_files needs layout=per_rank")
        return self

    @model_validator(mode="after")
    def _sizes_once(self) -> DataParams:
        if twice := next((s for s in self.file_size if self.file_size.count(s) > 1), 0):
            raise ValueError(f"file_size lists {twice} twice")
        return self


class DataWriteParams(DataParams):
    """The params of `data.write`."""

    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        3: {"truncate": True}
    }
    truncate: bool = True
    """Open each file with `O_TRUNC`, which cuts a file that exists to 0 bytes before
    the write. `false` writes over the bytes of a file that exists, in place, as fio
    with `overwrite=1` writes a file its layout wrote in full, and still creates a
    file that does not. Over a kept dataset with a manifest those are the bytes the
    file already holds."""


class DataReadParams(DataParams):
    """The params of `data.read`."""

    cache: CachePolicy = CachePolicy.COLD
    """The page-cache state of the files each phase reads: `cold`, `warm`, `as-is`."""
    assign: Literal["peer", "global", "all"] = "global"
    """Which files each rank reads: `global` splits one permutation of every file,
    `peer` reads one rank's files, `all` reads every file on every rank. A rank's
    reads under `all` grow with the world size, so the record's `param_scale` makes
    no claim for `file_size` and `files_per_rank`."""
    read_peer: NonNegativeInt = 0
    """Under `assign=peer`, rank r reads the files of rank `(r + read_peer) %
    world_size`."""
    order: Literal["index", "shuffled"] = "index"
    """Under `assign=peer`, `index`, or `shuffled` by `random.Random(seed +
    rank).shuffle`."""
    hot: bool = False
    """Every rank reads file 0 of each size instead, which needs `shared`."""
    api: Api = "posix"
    """`posix` reads each file through `os`, `fsspec` through
    `fsspec.filesystem("file")`, which needs the `fsspec` extra and
    `io_mode=buffered`."""
    verify: Literal["sample", "full"] = "sample"
    """`sample` checks 1024 of the files a rank read of each size, picked by
    `random.Random(seed).sample`, or every file when it read fewer, and `full` checks
    every file read. Either also checks each of the rank's files that the run adds
    to the manifest of a dataset that stays."""
    list: bool = False
    """Run a phase `list` before the reads, in which each rank walks the dataset root
    and stats every entry that is not a directory, one op per entry. A rank's walk
    holds every rank's files, so with `list` the record's `param_scale` makes no
    claim for `files_per_rank`."""
    read_fraction: Annotated[float, Field(gt=0, le=1)] = 1.0
    """The share of each file's ranges an op reads, rounded up to whole ranges, at
    least one."""
    access: Literal["sequential", "random"] = "sequential"
    """`sequential` reads the first ranges of each file in offset order, `random`
    reads ranges that `random.Random(f"{seed}:{size}:{index}").sample` picks, in
    that order."""
    range_bytes: PositiveBytes | None = None
    """Bytes in each range, such as `1MiB`, or None for `block_size`. Each range is
    read in calls of at most `block_size`."""
    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        v: {"read_fraction": 1.0, "access": "sequential", "range_bytes": None}
        for v in (5, 8)
    }

    @property
    def sparse(self) -> bool:
        """Whether an op reads ranges of the file instead of the whole file."""
        return self.read_fraction < 1 or self.access == "random"

    def unscaled(self) -> frozenset[str]:
        if self.assign == "all":
            return frozenset({"file_size", "files_per_rank"})
        return frozenset({"files_per_rank"}) if self.list else frozenset()

    def phase_op_units(self) -> Mapping[str, str]:
        if not self.sparse:
            return {}
        step = self.range_bytes or self.block_size
        order = "offset" if self.access == "sequential" else "random"
        unit = (
            f"one read of {self.read_fraction:g} of one file's {step}-byte ranges, "
            f"in {order} order"
        )
        return {f"read-{s}": unit for s in self.file_size}

    @model_validator(mode="after")
    def _hot_needs_shared(self) -> DataReadParams:
        if self.hot and self.layout != "shared":
            raise ValueError("hot needs layout=shared")
        return self

    @model_validator(mode="after")
    def _peer_params_need_peer(self) -> DataReadParams:
        if self.assign != "peer" and self.read_peer:
            raise ValueError(f"read_peer needs assign=peer, not assign={self.assign}")
        if self.assign != "peer" and self.order == "shuffled":
            raise ValueError(
                f"order=shuffled needs assign=peer, not assign={self.assign}"
            )
        return self

    @model_validator(mode="after")
    def _fsspec_is_buffered(self) -> DataReadParams:
        # fsspec opens a local file with the builtin open(), which takes no O_DIRECT.
        if self.api == "fsspec" and self.io_mode is IoMode.DIRECT:
            raise ValueError("api=fsspec needs io_mode=buffered")
        return self

    @model_validator(mode="after")
    def _sparse_rules(self) -> DataReadParams:
        if self.range_bytes is not None and not self.sparse:
            raise ValueError("range_bytes needs read_fraction below 1 or access=random")
        if self.sparse and self.api != "posix":
            raise ValueError(
                f"read_fraction below 1 or access=random needs api=posix, not "
                f"api={self.api}"
            )
        if self.io_mode is IoMode.DIRECT and (self.range_bytes or 0) % DIRECT_ALIGN:
            raise ValueError(
                f"io_mode=direct needs multiples of {DIRECT_ALIGN} bytes, not "
                f"range_bytes={self.range_bytes}"
            )
        return self


def _range_plan(params: DataReadParams, size: int, index: int) -> list[tuple[int, int]]:
    """Return the `(offset, length)` ranges that an op reads of the `size`-byte file
    of global index `index`, in read order. The file is cut into ranges of
    `range_bytes`, the last one shorter when they do not divide `size`, and an op
    reads `ceil(read_fraction * ranges)` of them, so at least one."""
    step = params.range_bytes or params.block_size
    n = -(-size // step)
    # From the decimal text, so 0.07 of 100 ranges is 7, where float math gives 8.
    k = math.ceil(Fraction(repr(params.read_fraction)) * n)
    slots: Iterable[int] = range(k)
    if params.access == "random":
        slots = random.Random(f"{params.seed}:{size}:{index}").sample(range(n), k)
    return [(m * step, min(step, size - m * step)) for m in slots]


@dataclass(frozen=True)
class Pool:
    """The seeded payload every file is cut from. `buf` holds the first `period`
    bytes of the stream for the seed, then copies of them up to `block_size` more
    bytes, so a slice that starts below `period` and is at most `block_size` long
    never wraps. `buf` is page-aligned, so every slice at a multiple of 4096 suits
    O_DIRECT."""

    buf: AlignedBuffer
    period: int
    block_size: int

    def blocks(self, index: int, size: int) -> Iterator[memoryview]:
        """Yield the `size` bytes of the file of global index `index`, in slices of
        at most `block_size`. Byte k of the file is byte `(index * GRAIN + k) %
        period` of the stream, so the bytes do not depend on `block_size`."""
        view = self.buf.view
        for start in range(0, size, self.block_size):
            offset = (index * GRAIN + start) % self.period
            yield view[offset : offset + min(self.block_size, size - start)]


def _period(params: DataParams) -> int:
    return (params.pool_bytes or POOL_TARGET) // GRAIN * GRAIN


def _pool_for(params: DataParams) -> Pool:
    period = _period(params)
    buf = AlignedBuffer(period + params.block_size)
    buf.fill_seeded(params.seed, 0)
    view = buf.view
    for start in range(period, len(view), period):
        n = min(period, len(view) - start)
        view[start : start + n] = view[:n]
    return Pool(buf, period, params.block_size)


def expected_digest(pool: Pool, index: int, size: int) -> bytes:
    """Return the blake2b digest of the `size` bytes that `data.write` and
    `data.read` write for the file of global index `index`, without touching
    storage."""
    digest = hashlib.blake2b()
    for block in pool.blocks(index, size):
        digest.update(block)
    return digest.digest()


def _write_blocks(fd: int, pool: Pool, index: int, size: int) -> int:
    """Write the payload of file `index` to `fd` and return the bytes moved."""
    return sum(write_full(fd, b) for b in pool.blocks(index, size))


def _file_digest(path: str) -> tuple[bytes | Fault, Fault | None]:
    """Return the blake2b digest of the file at `path`, read buffered by
    `read_and_close`, or the `Fault` of the `open` or `read` that failed, and the
    `Fault` of a close that failed, or None."""

    def digest(fd: int) -> bytes:
        hashed = hashlib.blake2b()
        view = memoryview(bytearray(VERIFY_CHUNK))
        while n := read_full(fd, view):
            hashed.update(view[:n])
        return hashed.digest()

    return read_and_close(path, digest, os.O_RDONLY | os.O_CLOEXEC)


class _ReadSizeError(Exception):
    """Raised inside the span of a timed read of `path` that moved `moved` bytes where
    it planned `size`, while no read raised, so its op does not count. `shut` is the
    failed close after the read, or None. `DataRead.run_phase` records the read as
    wrong data by `judge` once the span has ended."""

    def __init__(
        self, path: str, moved: int, size: int, shut: Fault | None, unit: str
    ) -> None:
        self.path = path
        self.moved = moved
        self.size = size
        self.unit = unit
        self.shut = shut
        super().__init__(self.judge(moved))

    def judge(self, moved: int) -> str:
        """Return `<path> gave <moved> of <size> <unit>`."""
        return f"{self.path} gave {moved} of {self.size} {self.unit}"


def _end_read(
    path: str, moved: int, size: int, shut: Fault | None, unit: str = "bytes"
) -> None:
    """Raise `_ReadSizeError` when a timed read of `path` moved other than `size` bytes.
    It carries `shut`, the failed close after the read, or None. Raise `IoError` with
    `shut`'s words when only `shut` failed. Verify reopens the file later, so it
    cannot see a read that ended early or ran long."""
    if moved != size:
        raise _ReadSizeError(path, moved, size, shut, unit)
    if shut is not None:
        raise IoError(shut.text)


def _differs(pool: Pool, path: str, index: int, size: int, digest: bytes) -> str | None:
    """Return the words of the file at `path` when its blake2b `digest` is not that
    of the payload of file `index` of `size` bytes, or None when it is."""
    if digest == expected_digest(pool, index, size):
        return None
    return f"{path} differs from its seeded payload (blake2b)"


def _verify_all(
    ctx: VerifyContext, sets: Iterable[tuple[list[tuple[str, int]], int]], pool: Pool
) -> None:
    """Check each `(path, index)` of each `(files, size)` of `sets` against the
    payload of file `index` by blake2b, and record each file's judgment by
    `ctx.check` as it is made, a file that differs as wrong data. A read that meets
    a storage error leaves its file unchecked, and the files after it are still
    checked. A close that fails after a read counts as a storage error too, and the
    file still counts as checked. A read that raises and every file after it
    count as skipped (`Check.planned`)."""
    check = ctx.check("verify")
    reads = [(path, index, size) for files, size in sets for path, index in files]
    with check.planned(len(reads)):
        for path, index, size in reads:
            got, shut = _file_digest(path)
            check.met(shut, "verify")
            check.read(got, partial(_differs, pool, path, index, size), "verify")


def _root(ctx: VerifyContext, params: DataParams) -> str:
    """Return the dataset root: `dataset_dir`, a relative one under the target, or a
    new `<target>/prism-data-<run_id>`."""
    if params.dataset_dir is None:
        return str(ctx.target / f"prism-data-{ctx.run_id}")
    return os.path.join(ctx.target, params.dataset_dir)


def _dir_files(params: DataParams) -> int | None:
    if params.layout == "shared":
        return None
    return params.dir_files or params.files_per_rank


def _file(root: str, dir_files: int | None, size: int, index: int) -> str:
    """Return the path of the file of global index `index` and `size` bytes,
    `f<index>-s<size>.bin` in `root`, or in `root/d<index // dir_files>` when
    `dir_files` is set."""
    name = f"f{index}-s{size}.bin"
    if dir_files is None:
        return f"{root}/{name}"
    return f"{root}/d{index // dir_files}/{name}"


def _rank_dirs(root: str, rank: int, n: int, dir_files: int | None) -> list[str]:
    """Return the `d<k>` directories under `root` that hold the `n` files of `rank`,
    global indices `rank * n` onward, or none when `dir_files` is None."""
    if dir_files is None:
        return []
    first, last = rank * n // dir_files, ((rank + 1) * n - 1) // dir_files
    return [f"{root}/d{d}" for d in range(first, last + 1)]


def _make_dir(path: str) -> None:
    # Ranks that share a directory each create it, and all but the first get
    # EEXIST, so no rank waits for another before writing.
    with suppress(FileExistsError):
        os.mkdir(path)


class DatasetManifest(BaseModel):
    """The content of `prism-dataset.json` in a dataset root: the params that fix
    every file's name and bytes, and `files`, which maps each file size to the
    count of files of that size, global indices 0 up to it, that hold their
    payload."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    pool_bytes: int
    grain: int
    layout: Literal["per_rank", "shared"]
    dir_files: int | None
    files: dict[int, int]


def _manifest_for(params: DataParams, files: dict[int, int]) -> DatasetManifest:
    return DatasetManifest(
        seed=params.seed,
        pool_bytes=_period(params),
        grain=GRAIN,
        layout=params.layout,
        dir_files=_dir_files(params),
        files=files,
    )


def _check_manifest(
    root: str, params: DataParams, name: str = MANIFEST
) -> DatasetManifest | None:
    """Return the manifest `name` of the dataset at `root`, or None when it has none.

    Raises `ContextConflict` (kind `context_conflict`, exit 2) when the manifest is
    not valid JSON of a `DatasetManifest`, or when one of its fields other than
    `files` differs from what `params` would write, naming the first such field
    with both values, and `IoError` as `read_existing` does on a storage error of
    its read, a failed close included.
    """
    path = f"{root}/{name}"
    if (text := read_existing(path)) is None:
        return None
    try:
        found = DatasetManifest.model_validate_json(text)
    except ValidationError as err:
        raise ContextConflict(f"{path} is not a dataset manifest: {err}") from err
    wanted = _manifest_for(params, found.files)
    for field, value in found:
        if value != getattr(wanted, field):
            raise ContextConflict(
                f"dataset_dir {root} holds {field}={value} in {name}, but this "
                f"run has {field}={getattr(wanted, field)}"
            )
    return found


def _merged(found: DatasetManifest | None, files: dict[int, int]) -> dict[int, int]:
    """Return `files` merged into the counts `found` holds, each size keeping the
    larger count."""
    old = {} if found is None else found.files
    return {s: max(old.get(s, 0), files.get(s, 0)) for s in {*old, *files}}


def _set_aside(run_id: str) -> str:
    return f".{run_id}.{MANIFEST}"


def _rank_marker(root: str, run_id: str, rank: int) -> str:
    return f"{root}/.{run_id}.rank{rank}"


def _mark_root(ctx: VerifyContext, root: str) -> None:
    """Create this rank's marker in `root`, which `_save_manifest` on rank 0 looks
    for, unless this is rank 0."""
    if ctx.rank.rank:
        marker = _rank_marker(root, ctx.run_id, ctx.rank.rank)
        close_named(os.open(marker, os.O_WRONLY | os.O_CREAT, 0o644), marker)


def _unmark_root(ctx: RunContext, root: str) -> None:
    with suppress(FileNotFoundError):
        os.unlink(_rank_marker(root, ctx.run_id, ctx.rank.rank))


def _save_manifest(
    ctx: VerifyContext, root: str, params: DataParams, files: dict[int, int]
) -> None:
    """Write the manifest of `root` counting `files`, the files of every rank, when
    `root` holds every other rank's marker, so every rank's files are in it. Write
    nothing otherwise, as when a node-local or `${VAR}` target gives ranks their
    own roots, or when a stonewall stopped a `data.write` rank before its last
    file, so that rank made no marker. A temp file renamed over the old one means a
    reader sees the old or the new file."""
    ranks = range(1, ctx.rank.world_size)
    if not all(os.path.exists(_rank_marker(root, ctx.run_id, r)) for r in ranks):
        return
    path = f"{root}/{MANIFEST}"
    tmp = f"{path}.{ctx.run_id}.tmp"
    write_whole(tmp, _manifest_for(params, files).model_dump_json(indent=2).encode())
    os.replace(tmp, path)


def _unclaimed(path: str, root: str) -> ContextConflict:
    return ContextConflict(
        f"{path} exists, but {root}/{MANIFEST} does not count it; "
        "remove it or choose another dataset_dir"
    )


def _write_payload(fd: int, path: str, pool: Pool, index: int, size: int) -> None:
    with closing_on_error(fd):
        _write_blocks(fd, pool, index, size)
    close_named(fd, path)


def _write_new(
    path: str, pool: Pool, index: int, size: int, tmp: str
) -> tuple[int, int] | None:
    """Write file `index` to `tmp`, link it to `path`, and leave `tmp` for the caller
    to unlink, so a reader of `path` never sees part of a file. Where the link fails
    with an errno of `_NO_LINK`, unlink the temp name first and write `path` itself,
    created with `O_EXCL`, where a reader can see part of the file, and unlink `path`
    when that write fails, while `path` still holds the file it created. Neither
    replaces a file, so a file at `path` raises `FileExistsError`. Return None for a
    link and, for an `O_EXCL` write, the device and inode numbers that `os.fstat` gave
    its descriptor before the first write, or raise `IoError` (kind `io_error`, exit 4)
    and leave the file when that `fstat` fails.
    The temp file goes on any failure."""
    try:
        fd = open_for(tmp, "w", IoMode.BUFFERED)
        _write_payload(fd, tmp, pool, index, size)
        try:
            os.link(tmp, path)
        except OSError as err:
            if err.errno not in _NO_LINK:
                raise
        else:
            return None
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    os.unlink(tmp)
    numbers: tuple[int, int] | None = None
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o666)
    try:
        with closing_on_error(fd):
            try:
                st = os.fstat(fd)
            except OSError as err:
                raise IoError(classify(err, "fstat", path).text) from err
            numbers = (st.st_dev, st.st_ino)
        _write_payload(fd, path, pool, index, size)
    except BaseException as err:
        try:
            _unlink_published(path, numbers)
        except OSError as late:
            raise storage_failed(err, str(late))
        raise
    return numbers


def _unlink_published(path: str, published: tuple[int, int] | None) -> None:
    """Unlink `path` if its device and inode match `published`, counting a
    missing file as removed."""
    with suppress(FileNotFoundError):
        st = os.lstat(path)
        if (st.st_dev, st.st_ino) == published:
            os.unlink(path)


def _remove_files(root: str, paths: Iterable[str], dirs: Iterable[str] = ()) -> None:
    """Unlink `paths`, the files one rank may have created, a file already gone
    counting as removed, then each directory that held them, then each of `dirs`
    not yet tried, then the root, each directory only if empty. It lists no
    directory, so its cost does not grow with the other ranks' files."""
    tried: dict[str, None] = {}
    for path in paths:
        with suppress(FileNotFoundError):
            os.unlink(path)
        tried[os.path.dirname(path)] = None
    tried.update(dict.fromkeys(dirs))
    tried.pop(root, None)
    # Each rank tries to remove each directory once its own files are gone. The
    # last rank to get there finds it empty, so no rank waits for another.
    for path in [*tried, root]:
        try:
            os.rmdir(path)
        except OSError as err:
            if err.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
                raise


def _stonewall_ns(params: DataParams) -> int | None:
    return None if params.duration_s is None else round(params.duration_s * 10**9)


def _phases(kind: str, cache: CachePolicy, params: DataParams) -> list[PhaseSpec]:
    """Return one phase `<kind>-<size>` of `files_per_rank` ops per `file_size`."""
    stonewall_ns = _stonewall_ns(params)
    return [
        PhaseSpec(
            f"{kind}-{s}", SpanKind.MEASURED, cache, params.files_per_rank, stonewall_ns
        )
        for s in params.file_size
    ]


def _listed(directory: str) -> Generator[str, None, None]:
    """Yield the path of every entry below `directory` that is not a directory, except
    the manifest and names that start with a dot, as PRISM's run markers do. It reads
    each directory when the walk reaches it, and closing the generator closes every
    directory it holds open."""
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                yield from _listed(entry.path)
            elif entry.name != MANIFEST and not entry.name.startswith("."):
                yield entry.path


def _read_indices(params: DataReadParams, rank: int, world_size: int) -> list[int]:
    """Return the global indices of the files rank `rank` reads of each size, in read
    order, under `params.assign`, as the `DataRead` docstring defines it."""
    n = params.files_per_rank
    if params.assign == "peer":
        order = list(range(n))
        if params.order == "shuffled":
            random.Random(params.seed + rank).shuffle(order)
        peer = (rank + params.read_peer) % world_size
        return [peer * n + i for i in order]
    indices = list(range(world_size * n))
    if params.assign == "global":
        random.Random(params.seed).shuffle(indices)
        return indices[rank::world_size]
    random.Random(params.seed + rank).shuffle(indices)
    return indices


def _rereads(params: DataReadParams) -> bool:
    """Return whether a rank that has read its files reads them again until the
    stonewall. The cold policy is prepared once per phase, so a buffered second
    pass would read the pages the first pass left."""
    cold_once = params.cache is CachePolicy.COLD and params.io_mode is IoMode.BUFFERED
    return params.duration_s is not None and not cold_once


def _survives(params: DataParams) -> bool:
    return params.keep or params.dataset_dir is not None


class DataWrite:
    """Write `files_per_rank` files of each `file_size` per rank.

    Each size is its own phase, `write-<size>`, and an op opens one file with `io_mode`,
    with `O_TRUNC` unless `truncate` is false, writes it in `block_size` blocks cut from
    the seeded pool that setup builds untimed, and applies `durability`. Rank r writes
    the files of global index `r * files_per_rank` onward, under `dataset_dir` or a new
    dataset. Each rank stops at the `duration_s` stonewall or after its `files_per_rank`
    files, whichever comes first, and never rewrites a file. Verify reads back every
    written file and compares blake2b digests, so under `truncate=false` a file that
    held more than `file_size` bytes keeps its tail and fails verify. Once every rank's
    verify has passed, rank 0 writes the dataset's manifest when the dataset stays. A
    manifest whose params differ from the run's, or a `dataset_dir` on another mount
    than the target, fails setup with `context_conflict` (exit 2), a target that rejects
    O_DIRECT fails with `direct_io_unsupported` (exit 3), a digest mismatch fails the
    run with `verify_mismatch` (exit 4), and a storage error of a verify read fails
    it with `scenario_error` (exit 4).

    See the benchmark page.
    """

    name: ClassVar[str] = "data.write"
    version: ClassVar[int] = 5
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one whole-file write",
        synchronized=False,
        param_scale={"file_size": "per_rank", "files_per_rank": "per_rank"},
    )
    Params = DataWriteParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    _pool: Pool

    def __init__(self) -> None:
        self._opened: dict[int, int] = {}
        # The file counts rank 0 writes in the manifest after verify, or None when
        # it writes none.
        self._files: dict[int, int] | None = None

    def phases(self, params: DataParams) -> list[PhaseSpec]:
        return _phases("write", CachePolicy.AS_IS, params)

    def setup(self, ctx: RunContext, params: DataParams) -> None:
        ctx.record_data(params.io_mode, params.durability, params.seed, _period(params))
        root, rank, n = _root(ctx, params), ctx.rank.rank, params.files_per_rank
        if params.durability is Durability.NONE:
            reserve_fds(n, "files_per_rank")
        if params.dataset_dir is not None:
            check_on_target("dataset_dir", root, str(ctx.target))
        _make_dir(root)
        # The ops rewrite files in place, so a run cut short would leave a
        # half-written file that the manifest still vouched for. Every rank moves
        # it aside, since a per-rank target gives each rank its own root, and a
        # rank that finds it already moved reads it there, so rank 0 still keeps
        # its counts. Teardown removes it.
        aside = _set_aside(ctx.run_id)
        found = _check_manifest(root, params) or _check_manifest(root, params, aside)
        if found is not None:
            with suppress(FileNotFoundError):
                os.rename(f"{root}/{MANIFEST}", f"{root}/{aside}")
        self._files = None
        if _survives(params):
            count = ctx.rank.world_size * n
            self._files = _merged(found, dict.fromkeys(params.file_size, count))
        for path in _rank_dirs(root, rank, n, _dir_files(params)):
            _make_dir(path)
        self._pool = _pool_for(params)
        if params.io_mode is IoMode.DIRECT:
            probe_direct(root)

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: DataWriteParams,
        rec: Recorder,
    ) -> None:
        size = int(phase.name.removeprefix("write-"))
        root, dir_files = _root(ctx, params), _dir_files(params)
        first = ctx.rank.rank * params.files_per_rank
        pool, io_mode, durability = self._pool, params.io_mode, params.durability
        mode: Literal["w", "rewrite"] = "w" if params.truncate else "rewrite"
        for i in op_range(phase.iterations, phase, ctx):
            path = _file(root, dir_files, size, first + i)
            # Counted before the op, so teardown also removes a file whose write
            # failed. Verify runs only after every op succeeded.
            self._opened[size] = i + 1
            with rec.op(size) as op:
                fd = open_for(path, mode, io_mode)
                with closing_on_error(fd):
                    moved = _write_blocks(fd, pool, first + i, size)
                apply_durability(fd, durability, path)
                op.set_bytes(moved)
            if durability is Durability.NONE:
                ctx.defer_close(fd)

    def verify(self, ctx: VerifyContext, params: DataParams) -> None:
        root, dir_files = _root(ctx, params), _dir_files(params)
        first = ctx.rank.rank * params.files_per_rank
        _verify_all(
            ctx,
            (
                (
                    [
                        (_file(root, dir_files, size, first + i), first + i)
                        for i in range(count)
                    ],
                    size,
                )
                for size, count in self._opened.items()
            ),
            self._pool,
        )
        n = params.files_per_rank
        wrote_all = all(self._opened.get(s) == n for s in params.file_size)
        if self._files is not None and wrote_all:
            _mark_root(ctx, root)
            if ctx.rank.rank == 0:
                # Setup moved any manifest aside, so this writes one even when the
                # counts are those it held.
                ctx.after_verify(
                    partial(_save_manifest, ctx, root, params, self._files)
                )

    def teardown(self, ctx: RunContext, params: DataParams) -> None:
        root, dir_files = _root(ctx, params), _dir_files(params)
        if self._files is not None:
            _unmark_root(ctx, root)
        if _survives(params):
            with suppress(FileNotFoundError):
                os.unlink(f"{root}/{_set_aside(ctx.run_id)}")
            return
        first = ctx.rank.rank * params.files_per_rank
        paths = [
            _file(root, dir_files, size, first + i)
            for size, count in self._opened.items()
            for i in range(count)
        ]
        dirs = _rank_dirs(root, ctx.rank.rank, params.files_per_rank, dir_files)
        _remove_files(root, paths, dirs)


class DataRead:
    """Read `files_per_rank` files of each `file_size` per rank.

    Each size is its own phase, `read-<size>`, brought to `cache` first. An op opens one
    file with `io_mode`, reads it to its end in `block_size` calls, and closes it. With
    `read_fraction` below 1 or `access=random`, an op reads the ranges that
    `_range_plan` gives instead, and under `api=fsspec` it reads through `fs.open(path,
    "rb")` and `readinto`. `assign` picks which files a rank reads. With `list=true` a
    phase `list` runs first, and its op is one `os.stat` of an entry of an `os.scandir`
    walk of the dataset root, then the walk to the next entry. The files are those
    `data.write` names, under `dataset_dir` or in a new dataset with the manifest
    `prism-dataset.json`. Setup trusts the files that the manifest counts and the
    files that its earlier pass of the job published, and writes each other file of
    the rank, untimed, to a temp file that it links to the file's name, which never
    replaces a file. A run that ends before every rank's verify has passed
    cannot add files to the manifest. In a dataset that stays, teardown then
    removes each file that setup published in this pass and that its name
    still holds. Verify compares the blake2b digests of a seeded sample of
    1024 of the files read of each size, or of every file read under `verify=full`,
    and of each of the rank's files that the run adds to the manifest of a dataset
    that stays. A manifest whose params differ from the run's, anything else under
    one of the rank's names, a symbolic link included, or a `dataset_dir` on another
    mount than the target, fails setup with `context_conflict` (exit 2), a file that
    stays cached fails with `cache_not_cold` (exit 3), and a target that rejects
    O_DIRECT with `direct_io_unsupported` (exit 3). A read that moves other than the
    file's or the ranges' bytes, while no read raised, is wrong data, which the
    phase's check records after the op's span, and its rank reads no more files in
    that phase. Such a read or a digest mismatch fails the run with `verify_mismatch`
    (exit 4). A close that fails after a timed read raises `IoError` (`io_error`,
    exit 4), and a storage error of a verify read fails the run with `scenario_error`
    (exit 4).

    See the benchmark page.
    """

    name: ClassVar[str] = "data.read"
    version: ClassVar[int] = 8
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one whole-file read",
        phase_op_unit={"list": "one stat of an entry of the dataset root's walk"},
        synchronized=False,
        param_scale={"file_size": "per_rank", "files_per_rank": "per_rank"},
    )
    Params = DataReadParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    _pool: Pool
    _buf: AlignedBuffer

    def __init__(self) -> None:
        self._reads: dict[int, list[tuple[str, int]]] = {}
        # The bytes and ranges of each file a sparse op reads, by size and index.
        self._plans: dict[tuple[int, int], tuple[int, list[tuple[int, int]]]] = {}
        self._done: dict[int, int] = {}
        self._own: list[str] = []
        # The file counts rank 0 writes in the manifest after verify, or None when
        # it writes none.
        self._files: dict[int, int] | None = None
        # This rank's files of each size that the manifest adds to the counts it
        # found, which verify reads before the manifest counts them.
        self._added: dict[int, list[tuple[str, int]]] = {}
        # The device and inode numbers of each file that setup published in any pass
        # of the job, by path.
        self._published: dict[str, tuple[int, int]] = {}
        # The files that setup published in this pass.
        self._written: list[str] = []
        # Whether every rank's verify of this pass has passed.
        self._verified = False
        self._fs: Any = None

    def phases(self, params: DataReadParams) -> list[PhaseSpec]:
        reads = _phases("read", params.cache, params)
        if params.assign == "all" and not params.hot:
            # A pass grows with the world size, so `iterations` counts no rank's ops.
            reads = [replace(p, ops_vary=True) for p in reads]
        elif _rereads(params):
            reads = [
                replace(p, iterations=max(p.iterations, REREAD_CAP)) for p in reads
            ]
        if params.hot:
            reads = [replace(p, aligned_start=True) for p in reads]
        if not params.list:
            return reads
        listing = PhaseSpec(
            "list",
            SpanKind.MEASURED,
            CachePolicy.AS_IS,
            sys.maxsize,  # the walk, not a count, ends the phase
            _stonewall_ns(params),
            ops_vary=True,
        )
        return [listing, *reads]

    def setup(self, ctx: RunContext, params: DataReadParams) -> None:
        self._written, self._verified = [], False
        if params.api == "fsspec":
            self._fs = local_fsspec()
        ctx.record_data(params.io_mode, params.durability, params.seed, _period(params))
        root, rank, n = _root(ctx, params), ctx.rank.rank, params.files_per_rank
        if params.dataset_dir is not None:
            check_on_target("dataset_dir", root, str(ctx.target))
        _make_dir(root)
        found = _check_manifest(root, params)
        counted = {} if found is None else found.files
        self._files = None
        if _survives(params):
            count = 1 if params.hot else ctx.rank.world_size * n
            files = _merged(found, dict.fromkeys(params.file_size, count))
            if files != counted:
                self._files = files
                _mark_root(ctx, root)
        dir_files = _dir_files(params)
        self._pool = _pool_for(params)
        self._buf = AlignedBuffer(params.block_size)
        assigned = _read_indices(params, rank, ctx.rank.world_size)
        self._own = []
        self._added = {}
        missing: list[tuple[str, int, int]] = []
        for size in params.file_size:
            if params.hot:
                own, reads = [0] if rank == 0 else [], [0] * n
            else:
                own, reads = list(range(rank * n, rank * n + n)), assigned
            self._own += [_file(root, dir_files, size, i) for i in own]
            if self._files is not None:
                self._added[size] = [
                    (_file(root, dir_files, size, i), i)
                    for i in own
                    if i >= counted.get(size, 0)
                ]
            for index in own:
                if index < counted.get(size, 0):
                    continue
                path = _file(root, dir_files, size, index)
                # Only the manifest, or the job's earlier pass, says which files are
                # the dataset's, so anything else under one of the rank's names may be
                # another user's, and setup keeps it.
                try:
                    st = os.lstat(path)
                except FileNotFoundError:
                    missing.append((path, index, size))
                else:
                    if self._published.get(path) != (st.st_dev, st.st_ino):
                        raise _unclaimed(path, root)
            self._reads[size] = [(_file(root, dir_files, size, i), i) for i in reads]
            if params.sparse:
                for index in set(reads):
                    plan = _range_plan(params, size, index)
                    self._plans[size, index] = (sum(n for _, n in plan), plan)
            ctx.cache_files(f"read-{size}", sorted({p for p, _ in self._reads[size]}))
        made: set[str] = set()
        for path, index, size in missing:
            if (parent := os.path.dirname(path)) not in made:
                _make_dir(parent)
                made.add(parent)
            tmp = f"{path}.{ctx.run_id}.tmp"
            try:
                numbers = _write_new(path, self._pool, index, size, tmp)
            except FileExistsError:
                raise _unclaimed(path, root) from None
            self._written.append(path)
            if numbers is not None:
                self._published[path] = numbers
            else:
                # The numbers come from the name, not from the temp file's descriptor.
                # Without `use_ino`, high-level libfuse reports a name's node id as
                # `st_ino` (`set_stat` in lib/fuse.c), and a hard link is a node of its
                # own (`fuse_lib_link`), so there only this `lstat` gives the numbers
                # that a later `lstat` of the name gives.
                with cleaning_up(partial(os.unlink, tmp)):
                    st = os.lstat(path)
                    self._published[path] = (st.st_dev, st.st_ino)
        # A cold preparation's syncfs would write these files back, but it fsyncs
        # only files that its node reads, so setup syncs them first, where it can
        # fsync each file it wrote.
        if self._written and (
            params.durability is Durability.FSYNC or params.cache is CachePolicy.COLD
        ):
            sync_filesystems(
                self._written, ctx.cursor, partial(ctx.record_writeback, "setup")
            )
        if params.io_mode is IoMode.DIRECT:
            probe_direct(root)
        if params.hot:
            close_named(os.open(root, os.O_RDONLY), root)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: DataReadParams, rec: Recorder
    ) -> None:
        if phase.name == "list":
            root = _root(ctx, params)
            walk = _listed(root)
            ctx.defer_call(partial(close_walk, walk))
            path: str | None = root
            for k in op_range(phase.iterations, phase, ctx):
                with rec.op(0, path):
                    if k == 0:
                        path = next(walk, None)
                    if path is not None:
                        os.stat(path)
                        path = next(walk, None)
                if path is None:
                    break
            return
        size = int(phase.name.removeprefix("read-"))
        reads, view, io_mode = self._reads[size], self._buf.view, params.io_mode
        ops = max(len(reads), REREAD_CAP) if _rereads(params) else len(reads)
        try:
            if params.sparse:
                for k in op_range(ops, phase, ctx):
                    path, index = reads[k % len(reads)]
                    want, plan = self._plans[size, index]
                    with rec.op(want):
                        fd = open_for(path, "r", io_mode)
                        moved = 0
                        with closing_on_error(fd):
                            for offset, length in plan:
                                os.lseek(fd, offset, os.SEEK_SET)
                                for start in range(0, length, len(view)):
                                    chunk = min(len(view), length - start)
                                    moved += read_full(fd, view[:chunk])
                        shut = close_fault(fd, path)
                        _end_read(
                            path, moved, want, shut, f"bytes in {len(plan)} ranges"
                        )
                    self._done[size] = k + 1
            elif params.api == "posix":
                for k in op_range(ops, phase, ctx):
                    path = reads[k % len(reads)][0]
                    with rec.op(size):
                        fd = open_for(path, "r", io_mode)
                        moved = 0
                        with closing_on_error(fd):
                            while True:
                                n = read_full(fd, view)
                                moved += n
                                if n < len(view):
                                    break
                        _end_read(path, moved, size, close_fault(fd, path))
                    self._done[size] = k + 1
            else:
                fs = self._fs
                for k in op_range(ops, phase, ctx):
                    path = reads[k % len(reads)][0]
                    with rec.op(size):
                        f = fs.open(path, "rb")
                        moved = 0
                        try:
                            while n := f.readinto(view):
                                moved += n
                        except BaseException as err:
                            if (shut := close_file(f, path)) is not None:
                                raise close_failed(err, shut)
                            raise
                        _end_read(path, moved, size, close_file(f, path))
                    self._done[size] = k + 1
        except _ReadSizeError as err:
            ctx.check(phase.name).read(err.moved, err.judge)
            if err.shut is not None:
                raise IoError(err.shut.text) from None

    def verify(self, ctx: VerifyContext, params: DataReadParams) -> None:
        sets = []
        for size in params.file_size:
            # A hot phase reads one file many times, and verify checks it once.
            files = list(dict.fromkeys(self._reads[size][: self._done.get(size, 0)]))
            if params.verify == "sample" and len(files) > VERIFY_SAMPLE:
                files = random.Random(params.seed).sample(files, VERIFY_SAMPLE)
            # The manifest counts each file it adds, read or not.
            checked = set(files)
            files += [f for f in self._added.get(size, []) if f not in checked]
            sets.append((files, size))
        _verify_all(ctx, sets, self._pool)
        ctx.after_verify(self._set_verified)
        if ctx.rank.rank == 0 and self._files is not None:
            root = _root(ctx, params)
            ctx.after_verify(partial(_save_manifest, ctx, root, params, self._files))

    def _set_verified(self) -> None:
        """Note that every rank's verify of this pass has passed, as the runner
        calls this only then."""
        self._verified = True

    def teardown(self, ctx: RunContext, params: DataReadParams) -> None:
        root = _root(ctx, params)
        steps = []
        if self._files is not None:
            steps.append(partial(_unmark_root, ctx, root))
        if not _survives(params):
            dirs = [os.path.dirname(p) for p in self._own]
            steps.append(partial(_remove_files, root, self._written, dirs))
        elif not self._verified:
            # Rank 0 writes the manifest only once every rank's verify has passed,
            # so none counts the files this pass published, and a later run would
            # refuse them.
            steps.extend(
                partial(_unlink_published, path, self._published.get(path))
                for path in self._written
            )
        call_each(steps)
