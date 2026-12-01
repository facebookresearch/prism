# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Workflow scenarios, which time a developer task over a seeded source tree: the
shared `TreeShape`, `TreeParams`, and `WorkflowParams`, `tree_sizes` and
`build_tree`, which make the tree and its manifest, the copy, archive, git, and
probe helpers that `agent.session` reuses, `workflow.tar`, `workflow.untar`,
`workflow.copy_tree`, `workflow.git_clone`, `workflow.python_import`, and
`workflow.conda`, the last three timing a git, python, or conda child process."""

from __future__ import annotations

import errno
import fcntl
import gzip
import hashlib
import io
import json
import os
import platform
import random
import re
import shutil
import stat
import struct
import sys
import tarfile
import tempfile
import time
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, suppress
from functools import partial
from pathlib import Path
from typing import (
    IO,
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Literal,
)

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    PositiveInt,
    ValidationError,
    model_validator,
)

from prism_bench.errors import (
    ErrorKind,
    RequirementMissing,
    ScenarioError,
    UsageError,
    call_each,
    error_words,
    noted,
)
from prism_bench.hostfiles import host_listing
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import WorkloadInfo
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
    prefix_proves_nothing,
    reserve_fds,
)
from prism_bench.scenarios.child import ChildFailed, ChildTally, run_child
from prism_bench.storage.buffers import SEED_CHUNK, AlignedBuffer
from prism_bench.storage.cache import (
    CachePolicy,
    Durability,
    IoMode,
    fadvise_dontneed,
)
from prism_bench.storage.clientstats import check_copy_offload, read_nfs_ops
from prism_bench.storage.faults import (
    Fault,
    classify,
    cleaning_up,
    close_fault,
    close_named,
    missing,
    raise_faults,
    read_and_close,
    read_before,
    read_digest_and_close,
    read_whole_and_close,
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
    walk_kept,
    write_full,
    write_whole,
)
from prism_bench.toolchain import GIT_ENV, child_env

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer, StrOrBytesPath

# The copy unit of file data. tarfile's 16 KiB default made one archive of a
# 20,000-file, 2 GiB tree about 15 percent slower (measured, btrfs, 2026-10-20).
COPY_CHUNK = 2**20
_ZEROS = memoryview(bytes(tarfile.RECORDSIZE))
Distribution = Literal["lognormal", "fixed"]


class TreeShape(ParamsBase):
    """The params of a seeded source tree and of how an op ends each file it writes,
    which the workflow, agent, and swarm tree scenarios share."""

    num_files: PositiveInt = 1000
    """Files in the source tree."""
    total_bytes: ByteCount = 67108864
    """Bytes in all files of the tree together, such as `64MiB`."""
    files_per_dir: PositiveInt = 1000
    """Files in each directory of the tree."""
    size_distribution: Distribution = "lognormal"
    """`lognormal` file sizes, or `fixed`, every file the same size."""
    seed: int = 0
    """The seed of the file sizes and of the payload stream."""
    durability: Durability = Durability.CLOSE
    """What ends each file an op writes: `close`, `fsync` then close, or `none`."""


class TreeParams(TreeShape):
    """The params of a source tree that a scenario reads and of what happens to it
    around the run, which the workflow scenarios and `agent.session` share."""

    cache: CachePolicy = CachePolicy.AS_IS
    """The page-cache state of the files each op reads: `cold`, `warm`, `as-is`."""
    keep: bool = False
    """Leave the tree and the files the ops wrote in place after the run."""
    source_dir: str | None = None
    """A tree to read instead of a new one. It is built when absent and never deleted."""


class WorkflowParams(TreeParams):
    """The params every workflow scenario over a tree shares."""

    events: PositiveInt = 5
    """Tasks each rank runs in each phase, each one op."""


class _CopiedTreeParams(WorkflowParams):
    """The params of `workflow.tar` and `workflow.copy_tree`, whose `cold` events
    after the first read copies of the tree in the run directory."""

    @model_validator(mode="after")
    def _one_storage_per_cold_phase(self) -> _CopiedTreeParams:
        # Event 0 would read `source_dir` and the later events copies on the
        # target, so one phase's numbers would mix two filesystems (REVIEW.md I6).
        cold = self.cache is CachePolicy.COLD
        if cold and self.events > 1 and self.source_dir is not None:
            raise ValueError(
                f"source_dir {self.source_dir} with cache=cold reads only the first "
                "event from source_dir and the others from copies on the target; "
                "set events=1, or drop source_dir"
            )
        return self


class TarParams(_CopiedTreeParams):
    """The params of `workflow.tar`."""

    compression: Literal["none", "gz"] = "none"
    """`none` writes a plain tar, `gz` a gzip-compressed one."""


class TreeFile(BaseModel):
    """One file of a tree manifest, its path relative to the tree root."""

    path: str
    size: int
    blake2b: str


Content = Literal["binary", "text"]
"""What fills a tree's files: the seeded stream of binary bytes, or the text of
`reposhape`."""


class TreeManifest(BaseModel):
    """The manifest `build_tree` or `reposhape.build_repo` writes to
    `<root>.manifest.json`, which lists each path once. A tree of a tree profile
    names it `<name>@<version>` in `profile`, what fills its files in `content`, the
    env profile whose modules its modules import in `env`, the `REPOSHAPE_VERSION`
    that built it in `shape_version`, and records `files_per_dir` 0."""

    seed: int
    files_per_dir: int
    profile: str | None = None
    content: Content = "binary"
    env: str | None = None
    shape_version: int | None = None
    files: list[TreeFile]

    @model_validator(mode="after")
    def _paths_once(self) -> TreeManifest:
        seen: set[str] = set()
        for file in self.files:
            if file.path in seen:
                raise ValueError(f"the manifest lists {file.path} twice")
            seen.add(file.path)
        return self


def tree_sizes(
    num_files: int, total_bytes: int, distribution: Distribution, seed: int
) -> list[int]:
    """Return `num_files` file sizes that sum to exactly `total_bytes`.

    `fixed` gives each file `total_bytes // num_files` and the remainder to the last
    file. `lognormal` scales one `random.Random(seed).lognormvariate(0, 1)` weight
    per file to `total_bytes`, floors each size, and gives the remainder to the
    largest file. `num_files` must be at least 1.
    """
    if distribution == "fixed":
        sizes = [total_bytes // num_files] * num_files
        sizes[-1] += total_bytes % num_files
        return sizes
    rng = random.Random(seed)
    weights = [rng.lognormvariate(0, 1) for _ in range(num_files)]
    scale = total_bytes / sum(weights)
    sizes = [int(w * scale) for w in weights]
    sizes[sizes.index(max(sizes))] += total_bytes - sum(sizes)
    return sizes


def write_tree(
    root: str,
    dirs: Sequence[str],
    files: Sequence[tuple[str, int]],
    stream: int | Sequence[bytes],
    fsync: bool = False,
) -> list[TreeFile]:
    """Create the directory `root`, each of `dirs` under it in order, and each file
    `(path, size)` of `files` in order, and return each file's path, size, and
    blake2b hex digest.

    File n holds `stream[n]` when `stream` lists each file's bytes. When `stream`
    is a seed, the files' bytes are cut in order from the seeded stream of
    `AlignedBuffer.fill_seeded`, so the same files and seed give the same bytes.
    Each file is written buffered, fsynced when `fsync` is set, as a tree read cold
    needs (docs/timing-protocol.md), and closed. Raises `FileExistsError` when
    `root` exists, `IoError` (kind `io_error`, exit 4) on a failed write, and any
    other `OSError` unmapped.
    """
    os.makedirs(root)
    for directory in dirs:
        os.mkdir(f"{root}/{directory}")
    buf = AlignedBuffer(SEED_CHUNK)
    start, pos = -SEED_CHUNK, 0
    written = []
    for n, (rel, size) in enumerate(files):
        digest = hashlib.blake2b()
        path = f"{root}/{rel}"
        fd = open_for(path, "w", IoMode.BUFFERED)
        with closing_on_error(fd):
            if isinstance(stream, int):
                end = pos + size
                while pos < end:
                    if pos >= start + SEED_CHUNK:
                        start = pos - pos % SEED_CHUNK
                        buf.fill_seeded(stream, start)
                    piece = buf.view[pos - start : min(end, start + SEED_CHUNK) - start]
                    pos += write_full(fd, piece)
                    digest.update(piece)
            else:
                write_full(fd, memoryview(stream[n]))
                digest.update(stream[n])
        apply_durability(fd, Durability.FSYNC if fsync else Durability.CLOSE, path)
        written.append(TreeFile(path=rel, size=size, blake2b=digest.hexdigest()))
    return written


def build_tree(
    root: str,
    sizes: Sequence[int],
    files_per_dir: int,
    seed: int,
    fsync: bool = False,
) -> None:
    """Create the directory `root` with one file per entry of `sizes` by
    `write_tree`, and write its manifest to `<root>.manifest.json`.

    File k is `d<k // files_per_dir:04d>/f<k:08d>`, `sizes[k]` bytes. The manifest
    holds `seed`, `files_per_dir`, and each file's path, size, and blake2b hex
    digest. Raises as `write_tree` does.
    """
    dirs = [f"d{d:04d}" for d in range(-(-len(sizes) // files_per_dir))]
    paths = [f"d{k // files_per_dir:04d}/f{k:08d}" for k in range(len(sizes))]
    files = write_tree(root, dirs, list(zip(paths, sizes, strict=True)), seed, fsync)
    manifest = TreeManifest(seed=seed, files_per_dir=files_per_dir, files=files)
    write_whole(f"{root}.manifest.json", manifest.model_dump_json().encode())


def read_manifest(root: str) -> TreeManifest:
    """Return the manifest of the tree at `root`, or raise `UsageError` (kind
    `validation`, exit 2) when it is missing or not a manifest, and `IoError` as
    `read_existing` does on a storage error of its read."""
    path = f"{root}.manifest.json"
    if (data := read_existing(path)) is None:
        raise UsageError(ErrorKind.VALIDATION, f"tree {root} has no manifest {path}")
    try:
        return TreeManifest.model_validate_json(data)
    except ValidationError as err:
        raise UsageError(
            ErrorKind.VALIDATION, f"tree {root} has no valid manifest {path}: {err}"
        ) from err


def check_listing(root: str, manifest: TreeManifest) -> None:
    """Raise `UsageError` (kind `validation`, exit 2) when the tree at `root` holds
    other file paths than `manifest` lists, naming the first differing path.
    Directories are not compared."""
    # Scenarios archive, copy, or commit every file under the root, but count and
    # hash only the manifest's, so the two must name the same files.
    path = f"{root}.manifest.json"
    found = {
        os.path.relpath(f"{directory}/{name}", root)
        for directory, _, names in os.walk(root, onerror=raise_walk_error)
        for name in names
    }
    listed = {f.path for f in manifest.files}
    if diff := sorted(found ^ listed):
        if diff[0] in found:
            message = f"{root}/{diff[0]} is not in the tree manifest {path}"
        else:
            message = f"{root}/{diff[0]} is missing, the tree manifest {path} lists it"
        raise UsageError(ErrorKind.VALIDATION, message)


def load_manifest(root: str, params: TreeShape) -> TreeManifest:
    """Return the manifest of the tree at `root`, or raise `UsageError` (kind
    `validation`, exit 2) when it is unreadable, another tree's than `params`
    describe, or fails `check_listing`."""
    manifest = read_manifest(root)
    sizes = tree_sizes(
        params.num_files, params.total_bytes, params.size_distribution, params.seed
    )
    got = (manifest.seed, manifest.files_per_dir, [f.size for f in manifest.files])
    if got != (params.seed, params.files_per_dir, sizes):
        raise UsageError(
            ErrorKind.VALIDATION,
            f"{root}.manifest.json describes another tree than num_files, "
            "total_bytes, files_per_dir, size_distribution, and seed give",
        )
    check_listing(root, manifest)
    return manifest


def _run_dir(ctx: VerifyContext) -> str:
    return f"{ctx.target}/prism-workflow/{ctx.run_id}"


def _rank_dir(ctx: VerifyContext) -> str:
    return f"{_run_dir(ctx)}/rank{ctx.rank.rank}"


def _child_home(ctx: RunContext) -> str:
    return f"{_rank_dir(ctx)}/home"


def _clean_env(ctx: RunContext, seed: int) -> dict[str, str]:
    """Return the `child_env` of a timed child of this rank, with this process's
    `PATH` and `HOME` at `_child_home`, so a lookup under `HOME`, such as git's
    `~/.config/git/attributes`, finds nothing on the target instead of reading the
    caller's home, which may be on another filesystem. No step makes the
    `_child_home` directory, so a helper that writes `HOME` after its git exits,
    as a site git wrapper may, cannot write a file among the rank's outputs or
    race teardown."""
    path = os.environ.get("PATH", os.defpath)
    return child_env(path=path, home=_child_home(ctx), seed=seed)


def _files_under(root: str) -> list[str]:
    """Return the sorted paths of the regular files under `root`, without following
    a symlink, for a phase that reads them from outside the runner's workdir to
    name with `ctx.cache_files`. Raises `IoError` (kind `io_error`, exit 4) naming
    the listing that failed."""
    files: list[str] = []
    directories = [root]
    while directories:
        directory = directories.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        directories.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        files.append(entry.path)
        except OSError as err:
            raise IoError(classify(err, "listdir", directory).text) from err
    return sorted(files)


def cleanup_left(workspaces: Sequence[str]) -> dict[str, Any]:
    """Return what is left in `workspaces`: `files`, the entries that are not
    known directories, `dirs`, the directories, each workspace that is still there
    included, and `first`, the least such file path, else the least directory path
    under a workspace, else the least workspace path, else None. A directory that
    cannot be listed counts once, with the entries its listing returned before the
    error, as `walk_kept` keeps them. An entry whose type cannot be read counts in
    `files`, since it is left whatever its type, and nothing under it counts."""
    tops = [ws for ws in workspaces if os.path.lexists(ws)]
    files: list[str] = []
    dirs: list[str] = []
    for ws in tops:
        for d, subdirs, names, untyped in walk_kept(ws, lambda _: None):
            dirs += (os.path.join(d, name) for name in subdirs)
            files += (os.path.join(d, name) for name in names)
            files += (os.path.join(d, name) for name, _ in untyped)
    first = min(files or dirs or tops, default=None)
    return {"files": len(files), "dirs": len(dirs) + len(tops), "first": first}


def _tree_root(ctx: RunContext, params: TreeParams) -> str:
    return params.source_dir or f"{_run_dir(ctx)}/src"


def _setup_tree(
    ctx: RunContext,
    params: TreeParams,
    then: Callable[[str], None] | None = None,
    *,
    durability: Durability | None,
    distinct: int | None = None,
) -> TreeManifest:
    """Record `durability`, the action each op applies or None, and `distinct`, the
    bound on the distinct bytes the ops count. Before any other rank goes on, rank 0
    builds the tree when its root is absent, fsyncing each file under a `cold` cache
    policy, and calls `then` with the root once the manifest matches `params`. Then
    make this rank's directory and return the tree's manifest. Raise `UsageError`
    (kind `validation`, exit 2) on a missing or mismatched manifest, before `then`
    runs."""
    ctx.record_data(IoMode.BUFFERED, durability, params.seed, distinct)
    root = _tree_root(ctx, params)

    def build() -> None:
        if ctx.rank.rank != 0:
            return
        if not os.path.exists(root):
            sizes = tree_sizes(
                params.num_files,
                params.total_bytes,
                params.size_distribution,
                params.seed,
            )
            cold = params.cache is CachePolicy.COLD
            build_tree(root, sizes, params.files_per_dir, params.seed, cold)
        if then is not None:
            load_manifest(root, params)
            then(root)

    ctx.step(build)
    # `then` may have made it, as `workflow.git_clone` adds worktrees under it.
    os.makedirs(_rank_dir(ctx), exist_ok=True)
    return load_manifest(root, params)


def _teardown(
    ctx: RunContext,
    params: TreeParams | PythonImportParams | CondaParams,
    shared: Sequence[str] = (),
) -> None:
    """Unless `keep=true`, remove this rank's directory, on rank 0 a tree setup built
    in the run directory and the run directory entries `shared` names, then the run
    directory and `prism-workflow` once empty."""
    if params.keep:
        return
    with suppress(FileNotFoundError):
        shutil.rmtree(_rank_dir(ctx))
    if ctx.rank.rank == 0:
        for name in shared:
            with suppress(FileNotFoundError):
                shutil.rmtree(f"{_run_dir(ctx)}/{name}")
        if isinstance(params, TreeParams) and params.source_dir is None:
            root = _tree_root(ctx, params)
            with suppress(FileNotFoundError):
                shutil.rmtree(root)
                os.unlink(f"{root}.manifest.json")
    # Each rank tries both directories once its own files are gone, and the last
    # rank to get there finds them empty, so no rank waits for another.
    run_dir = _run_dir(ctx)
    for directory in (run_dir, os.path.dirname(run_dir)):
        try:
            os.rmdir(directory)
        except OSError as err:
            if err.errno not in (errno.ENOENT, errno.ENOTEMPTY):
                raise
            return


def _cold_copies(params: WorkflowParams | PythonImportParams) -> range:
    """The events above 0 that read their own copy of the phase's input, made in
    setup: all of them under `cold`, none otherwise. The runner then drops every
    event's input, with its full cold preparation and check, before `t0`, and no
    work runs between two ops (REVIEW.md I4). A scenario lists its input and then
    these copies, and op i reads entry `i % len(list)`, the input itself for every
    op when there are no copies."""
    return range(1, params.events) if params.cache is CachePolicy.COLD else range(0)


def _tree_copies(ctx: RunContext, params: WorkflowParams) -> list[str]:
    """The tree copies that the `_cold_copies` events read, `events/src<i>` in the
    run directory, which `_copy_trees` makes."""
    return [f"{_run_dir(ctx)}/events/src{i}" for i in _cold_copies(params)]


def _copy_trees(root: str, copies: Sequence[str]) -> None:
    """Copy the tree at `root` to each of `copies`, fsyncing each file before its
    close, as a tree read cold needs (docs/timing-protocol.md). Raises what
    `copy_tree` raises."""
    for copy in copies:
        os.makedirs(os.path.dirname(copy), exist_ok=True)
        copy_tree(root, copy, "copy", Durability.FSYNC, close_deferred)


class _CountingWriter(io.BufferedWriter):
    """A buffered writer that sums the return value of every `write` in `written`."""

    written = 0

    def write(self, buffer: ReadableBuffer, /) -> int:
        n = super().write(buffer)
        self.written += n
        return n


def _members(directory: str, prefix: str = "") -> Iterator[tuple[tarfile.TarInfo, str]]:
    """Yield the member header and source path of every directory and regular file
    under `directory`, without `directory`, in the depth-first sorted order of
    `TarFile.add`. Raises `UsageError` (kind `validation`, exit 2) on any other
    file type."""
    for name in sorted(os.listdir(directory)):
        path = f"{directory}/{name}"
        # TarInfo starts with uid and gid 0, empty user and group names, and mtime
        # 0, and the mode is fixed here, so the archive does not depend on who
        # built the tree, when, or under which umask.
        info = tarfile.TarInfo(prefix + name)
        st = os.lstat(path)
        if stat.S_ISDIR(st.st_mode):
            info.type, info.mode = tarfile.DIRTYPE, 0o755
            yield info, path
            yield from _members(path, f"{info.name}/")
        elif stat.S_ISREG(st.st_mode):
            info.mode, info.size = 0o644, st.st_size
            yield info, path
        else:
            raise UsageError(
                ErrorKind.VALIDATION,
                f"{path} in the tree is neither a directory nor a regular file",
            )


def _write_plain(tree: str, fd: int) -> int:
    """Write the uncompressed archive of `tree` to `fd` and return the sum of the
    write and sendfile returns. A source file that ends before the size its `lstat`
    gave, the size in its member's header, is padded with zeros to that size, as
    GNU tar pads a file that shrank. Raises `IoError` (kind `io_error`, exit 4) on
    a failed write or sendfile, or a failed close of a source file after it was
    copied."""
    written = 0
    for info, path in _members(tree):
        header = info.tobuf(tarfile.USTAR_FORMAT, tarfile.ENCODING, "surrogateescape")
        written += write_full(fd, memoryview(header))
        if not info.isreg():
            continue
        src = open_for(path, "r", IoMode.BUFFERED)
        sent = 0
        with closing_on_error(src):
            while sent < info.size:
                try:
                    n = os.sendfile(fd, src, sent, info.size - sent)
                except OSError as err:
                    raise IoError(f"sendfile of {path} gave {err}") from err
                if n == 0:
                    break
                sent += n
        close_named(src, path)
        written += sent
        zeros = info.size - sent + (-info.size % tarfile.BLOCKSIZE)
        while zeros:
            moved = write_full(fd, _ZEROS[:zeros])
            written += moved
            zeros -= moved
    written += write_full(fd, _ZEROS[: 2 * tarfile.BLOCKSIZE])
    return written + write_full(fd, _ZEROS[: -written % tarfile.RECORDSIZE])


class _ZeroPadded:
    """A reader of `src` that makes up a short read with zeros, as GNU tar pads a
    file that shrank (its warning `File shrank by N bytes; padding with zeros`),
    where `tarfile.copyfileobj`, which reads exactly a member's size, would raise
    `OSError("unexpected end of data")` (CPython Lib/tarfile.py)."""

    def __init__(self, src: IO[bytes]) -> None:
        self._src = src

    def read(self, size: int = -1, /) -> bytes:
        return self._src.read(size).ljust(size, b"\0")


def write_archive(tree: str, fd: int, gz: bool) -> int:
    """Write a USTAR archive of every entry under `tree`, without `tree` itself, in
    sorted order, to `fd`, which stays open, and return the archive bytes written.
    A regular file that ends before the size its `lstat` gave is padded with zeros to
    that size, so its member keeps the size in its header. Raises `UsageError` (kind
    `validation`, exit 2) on an entry that is neither a directory nor a regular file. A
    failed write raises `IoError` (kind `io_error`, exit 4) when `gz` is false and
    `OSError` unmapped when it is true, and a failed close of a source file raises
    `IoError` either way."""
    if not gz:
        # Hand-built headers and sendfile, because TarFile.add and its Python copy
        # loop made one archive of a 20,000-file 2 GiB tree 1.4 times slower than
        # GNU tar (measured, ext4, 2026-10-20).
        return _write_plain(tree, fd)
    # An empty name and mtime 0 keep the gzip header the same on every run.
    with (
        _CountingWriter(io.FileIO(fd, "wb", closefd=False)) as out,
        gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as sink,
        tarfile.TarFile(
            fileobj=sink, mode="w", format=tarfile.USTAR_FORMAT, copybufsize=COPY_CHUNK
        ) as tar,
    ):
        for info, path in _members(tree):
            if not info.isreg():
                tar.addfile(info)
                continue
            src = open_for(path, "r", IoMode.BUFFERED)
            with closing_on_error(src):
                tar.addfile(info, _ZeroPadded(os.fdopen(src, "rb", closefd=False)))
            close_named(src, path)
    return out.written


class CountingTar(tarfile.TarFile):
    """A `TarFile` whose extraction writes each regular file with `write_full`, sums
    the write returns in `written`, and ends the file with `durability`, handing the
    fd that `Durability.NONE` leaves open to `defer_close`. `extract_tree` raises
    `tarfile.ReadError` when the archive ends inside a member and `IoError` (kind
    `io_error`, exit 4) on a failed write, chmod, or utime. `errorlevel` 2 makes
    tarfile raise the `ExtractError` of a failed chmod or utime, which its
    default of 1 only logs."""

    written = 0
    durability = Durability.CLOSE
    defer_close: Callable[[int], None]
    errorlevel = 2

    def extract_tree(self, path: str) -> None:
        """Extract every member under `path` with the `data` filter."""
        try:
            self.extractall(path, filter="data")
        except tarfile.ExtractError as err:
            if not isinstance(err.__cause__, OSError):
                raise
            raise IoError(f"extract into {path}: {err}: {err.__cause__}") from err

    def makefile(self, tarinfo: tarfile.TarInfo, targetpath: StrOrBytesPath) -> None:
        self.fileobj.seek(tarinfo.offset_data)
        path = os.fsdecode(targetpath)
        fd = open_for(path, "w", IoMode.BUFFERED)
        left = tarinfo.size
        with closing_on_error(fd):
            while left:
                chunk = self.fileobj.read(min(left, COPY_CHUNK))
                if not chunk:
                    raise tarfile.ReadError(f"archive ends inside {tarinfo.name}")
                self.written += write_full(fd, memoryview(chunk))
                left -= len(chunk)
        apply_durability(fd, self.durability, path)
        if self.durability is Durability.NONE:
            self.defer_close(fd)


def extract_archive(
    archive: str,
    dst: str,
    durability: Durability,
    defer_close: Callable[[int], None],
) -> int:
    """Extract `archive` into `dst` by `CountingTar.extract_tree`, ending each file
    with `durability` and handing an fd it leaves open to `defer_close`, and return
    the payload bytes written. The archive's fd is closed by `close_named`, so a
    failed close raises `IoError` (kind `io_error`, exit 4) naming it, or, after an
    error that ended the extraction, joins that error by `closing_on_error`, as
    `faults.close_failed` says. Raises what `extract_tree` raises."""
    fd = open_for(archive, "r", IoMode.BUFFERED)
    with closing_on_error(fd):
        src = os.fdopen(fd, "rb", closefd=False)
        tar = CountingTar.open(fileobj=src, mode="r:")
        tar.durability, tar.defer_close = durability, defer_close
        tar.extract_tree(dst)
    close_named(fd, archive)
    return tar.written


def verify_tree(
    check: Check,
    root: str,
    manifest: TreeManifest,
    git: bool = False,
    linked: Callable[[str], str | None] | None = None,
    *,
    where: str = "verify",
) -> None:
    """Judge with `check` each manifest file under `root` by blake2b, then walk
    `root` for files the manifest does not list. A manifest file that is missing
    or has another blake2b is wrong data, and so is each file the walk finds that
    the manifest does not list, each named by path. `linked`, when given, judges
    each manifest path whose file has the manifest's blake2b as part of that
    file's judgment, and returns what is wrong with it or None. With `git`, the
    top-level `.git` of a clone or worktree is left out of the walk. A storage
    error of a read, other than the ENOENT of its open, leaves that file
    unread, and verify judges the rest, the entries that a failed listing
    returned before its error included. A close that fails after a read, a
    listing of the walk, and a `stat` of an entry's type count as faults, so the
    file a failed close followed is still judged, and an entry whose type a
    `stat` cannot read is judged neither a file nor a directory. Raises the
    `ScenarioError` of an EMFILE or ENFILE, as `classify` does, after what
    `check` recorded before it. A read that raises and every manifest file after
    it count as skipped (`Check.planned`). `where` names the reader in the
    words of a storage error."""
    listed = {f.path for f in manifest.files}

    def judge(path: str, f: TreeFile, digest: bytes | None) -> str | None:
        if digest is None:
            return f"{path} is missing, the tree manifest lists it"
        if digest.hex() != f.blake2b:
            return f"{path} differs from the tree manifest (blake2b)"
        return None if linked is None else linked(f.path)

    def listing_fault(err: OSError) -> None:
        check.met(classify(err, "listdir", err.filename), where)

    with check.planned(len(manifest.files)):
        for f in manifest.files:
            path = f"{root}/{f.path}"
            got, shut = read_digest_and_close(path)
            check.met(shut, where)
            check.read(None if missing(got) else got, partial(judge, path, f), where)
        for directory, dirs, names, untyped in walk_kept(root, listing_fault):
            if git and directory == root:
                dirs[:] = [d for d in dirs if d != ".git"]
                names = [n for n in names if n != ".git"]
                untyped = [(n, err) for n, err in untyped if n != ".git"]
            for name in names:
                path = os.path.relpath(f"{directory}/{name}", root)
                if path not in listed:
                    check.read(
                        path, lambda p: f"{root}/{p} is not in the tree manifest"
                    )
            # After the names, so a stat error that `classify` raises, such as
            # EMFILE, leaves them judged.
            for name, err in untyped:
                check.met(classify(err, "stat", f"{directory}/{name}"), where)


def _size_and_digest(fd: int) -> tuple[int, str]:
    """Return the size and blake2b of the bytes read from `fd` to EOF."""
    size = 0
    hashed = hashlib.blake2b()
    while chunk := os.read(fd, COPY_CHUNK):
        size += len(chunk)
        hashed.update(chunk)
    return size, hashed.hexdigest()


def _written_files(root: str, paths: Sequence[str]) -> list[TreeFile]:
    """Return a `TreeFile` for each file in `paths`, in the given order, with its
    path relative to `root` and the size and blake2b of its bytes. Each path is
    under `root`. Raises `IoError` (kind `io_error`, exit 4) naming an open, read,
    or close that failed, and the `ScenarioError` of an EMFILE or ENFILE, as
    `classify` does."""
    files: list[TreeFile] = []
    for path in paths:
        got, shut = read_and_close(path, _size_and_digest)
        raise_faults(got if isinstance(got, Fault) else None, shut)
        assert not isinstance(got, Fault)
        size, digest = got
        files.append(
            TreeFile(path=os.path.relpath(path, root), size=size, blake2b=digest)
        )
    return files


def _clone_copies(files: Sequence[TreeFile]) -> list[TreeFile]:
    """Return the entries of `files`, a repo's files as `_written_files` gives them,
    that a local `git clone --no-hardlinks` of the repo holds with the same bytes, in
    the given order. Those are `HEAD`, which the clone writes with the source's bytes,
    and each file under `objects/`, which it copies byte for byte. The clone rewrites
    the paths in `objects/info/alternates`, but no repo that setup builds has one."""
    return [
        file
        for file in files
        if file.path == "HEAD" or file.path.startswith("objects/")
    ]


def _judge_written(
    check: Check,
    root: str,
    files: Sequence[TreeFile],
    where: str,
    *,
    source: str | None = None,
) -> bool:
    """Judge with `check`, at `where`, each of `files`, what setup wrote under `root`,
    by one read of it. A file that is missing, or whose bytes have another size or
    blake2b, is wrong data, named by path. A storage error of a read, other than the
    ENOENT of its open, leaves that file unread, and a close that fails after a read
    counts as a fault, the file still judged. Raises the `ScenarioError` of an EMFILE
    or ENFILE, as `classify` does, after what `check` recorded before it. A read that
    raises and every file after it count as skipped (`Check.planned`).
    With `source`, the words of a file that is missing or differs also name the
    file of the same path under `source`. Return whether a storage error other
    than the ENOENT of an open left a file unread."""

    def judge(path: str, file: TreeFile, got: tuple[int, str] | None) -> str | None:
        wrote = None if source is None else f"{source}/{file.path}"
        to = "" if wrote is None else f" to {wrote}"
        if got is None:
            return f"{path} is missing, setup wrote {wrote or 'it'}"
        size, digest = got
        if size != file.size:
            return f"{path} holds {size} bytes, setup wrote {file.size}{to}"
        if digest != file.blake2b:
            return f"{path} differs from what setup wrote{to} (blake2b)"
        return None

    unread = False
    with check.planned(len(files)):
        for file in files:
            path = f"{root}/{file.path}"
            got, shut = read_and_close(path, _size_and_digest)
            check.met(shut, where)
            value = None if missing(got) else got
            unread = unread or isinstance(value, Fault)
            check.read(value, partial(judge, path, file), where)
    return unread


def _judge_failed_child(err: ChildFailed, judge: Callable[[], object]) -> ChildFailed:
    """Call `judge`, which judges the input of the child that failed with `err`, and
    return `err` to raise, with the words of a `ScenarioError` that `judge` raised,
    such as that of an EMFILE, in its notes."""
    try:
        judge()
    except ScenarioError as more:
        vars(err).setdefault("__notes__", []).append(error_words(more))
    return err


def verify_archives(
    check: Check,
    archives: Sequence[str],
    manifest: TreeManifest,
    first: Callable[[int], None] | None = None,
    *,
    where: str = "verify",
) -> None:
    """Read each of `archives` back to its last byte and judge with `check` that it
    reads as a tar, or as a gzip tar when its name ends in `.gz`, of exactly the
    files of `manifest` by blake2b. `_archive_mismatch` also judges the member
    padding, end blocks, record padding, and tar stream length and names what
    differs. An archive whose `open` fails with ENOENT is missing. It counts as
    wrong data, as a missing file does in `verify_tree`. The words are
    `<archive> is missing`.
    Any other storage error of an archive's `open` or `read` leaves that archive
    unread, and the other archives are still read. A `close` that fails after the
    read counts as a fault and leaves the archive judged. `where` names the reader
    in the words of a storage error. `first`, when given, gets the fd of the first
    archive once it has read back as exactly those files, and never for one that
    differs, and its `OSError` counts as the read's, which leaves that archive
    unread. A read that raises and every archive after it count as skipped
    (`Check.planned`). Raises `ScenarioError` (`scenario_error`, exit 4) on a client
    limit from `classify`."""

    def read(archive: str, call: Callable[[int], None] | None, fd: int) -> str | None:
        src = os.fdopen(fd, "rb", closefd=False)
        wrong = _archive_mismatch(archive, src, manifest)
        if wrong is None and call is not None:
            call(fd)
        return wrong

    with check.planned(len(archives)):
        for i, archive in enumerate(archives):
            call = first if i == 0 else None
            got, shut = read_and_close(archive, partial(read, archive, call))
            check.met(shut, where)
            check.read(
                f"{archive} is missing" if missing(got) else got, lambda w: w, where
            )


def _archive_mismatch(
    archive: str, src: IO[bytes], manifest: TreeManifest
) -> str | None:
    """Return what shows that `archive`, open as `src`, does not read back to
    its last byte as a tar archive, gzip-compressed when its name ends in `.gz`,
    of exactly the files of `manifest`, or None. The block padding after each
    member's data and every byte after the members must be zero. The tar stream
    must end where the two end blocks end, rounded up to `tarfile.RECORDSIZE`.
    This is where `_write_plain` and `tarfile.TarFile.close` end an archive.
    Under gzip the offsets in its words count the decompressed stream.
    Raises the `OSError` of a read that failed."""
    expected = {f.path: f.blake2b for f in manifest.files}
    gz = archive.endswith(".gz")
    try:
        # The reader holds no fd: the caller opened `src` and closes its fd.
        tar = tarfile.open(fileobj=src, mode="r:gz" if gz else "r:")  # noqa: SIM115
        stream = tar.fileobj
        assert stream is not None
        for member in tar:
            if not member.isreg():
                continue
            if member.name not in expected:
                return f"{archive} holds an extra {member.name}"
            digest = hashlib.blake2b()
            data = tar.extractfile(member)
            assert data is not None
            while chunk := data.read(COPY_CHUNK):
                digest.update(chunk)
            if digest.hexdigest() != expected.pop(member.name):
                return (
                    f"{archive} member {member.name} differs from the tree "
                    "manifest (blake2b)"
                )
            if pad_size := -member.size % tarfile.BLOCKSIZE:
                pad_offset = member.offset_data + member.size
                stream.seek(pad_offset)
                padding = stream.read(pad_size)
                if nonzero := padding.lstrip(b"\0"):
                    offset = pad_offset + len(padding) - len(nonzero)
                    return (
                        f"{archive} holds a nonzero byte at offset {offset} of its "
                        f"tar stream, in the padding of {member.name}"
                    )
        if expected:
            return f"{archive} lacks {next(iter(expected))}, the tree manifest lists it"
        # tarfile reads the first block after the members to find their end.
        size = tar.offset
        stream.seek(size)
        while chunk := stream.read(COPY_CHUNK):
            if nonzero := chunk.lstrip(b"\0"):
                offset = size + len(chunk) - len(nonzero)
                return (
                    f"{archive} holds a nonzero byte at offset {offset} of its "
                    "tar stream, after its last member"
                )
            size += len(chunk)
        want = tar.offset + 2 * tarfile.BLOCKSIZE
        want += -want % tarfile.RECORDSIZE
        if size != want:
            return (
                f"{archive} ends its tar stream at offset {size}, where its end "
                f"blocks and padding end at {want}"
            )
    except (tarfile.TarError, EOFError, gzip.BadGzipFile, zlib.error) as err:
        # tarfile passes through the EOFError of a truncated gzip stream, the
        # BadGzipFile of a failed CRC check, and the zlib.error of a corrupt
        # deflate block past the first one (measured, Python 3.12). Its gzopen
        # turns any OSError of the first read into `ReadError("not a gzip
        # file")`, a storage error such as EIO included.
        cause = err.__cause__
        if isinstance(cause, OSError) and not isinstance(cause, gzip.BadGzipFile):
            raise cause from None
        return f"{archive} does not read back as a tar archive: {err}"
    return None


def _status_changes(worktree: str, out: bytes) -> str | None:
    """Name the changes that `git status --porcelain` printed as `out` in
    `worktree`, or None when it printed none."""
    if not out:
        return None
    lines = out.decode().splitlines()
    return (
        f"{worktree}: git status reported changes, {len(lines)} in all, "
        f'first {worktree}/{lines[0][3:]} ("{lines[0][:2]}")'
    )


def _index_change(
    index: str, kept: bytes, data: bytes, cut: Fault | None = None
) -> str | None:
    """Name the change of the git index at `index` when `data`, every byte a read
    of it gave, is not `kept`, the bytes setup left there, or, with `cut`, the
    fault that ended the read, when `kept` does not start with `data`, the bytes
    the read got before it, else return None."""
    if cut is not None:
        if kept.startswith(data):
            return None
        return f"{index} changed during the phase, before {cut.text}"
    if data == kept:
        return None
    return (
        f"{index} changed during the phase; git 2.15 or later never rewrites it "
        "under GIT_OPTIONAL_LOCKS=0"
    )


def _keep_children(ctx: RunContext, phase: str, tally: ChildTally) -> None:
    """Have the runner keep the children of `tally` as this rank's of phase `phase`
    after `t1`, once `ctx.proc_io` holds its readings around the phase."""
    ctx.defer_call(lambda: ctx.keep_child(phase, tally.finish(ctx.proc_io[phase])))


def _child_stdout(
    argv: Sequence[str],
    env: Mapping[str, str],
    timed: AbstractContextManager[object] | None = None,
    stdin: bytes = b"",
    *,
    cwd: str | None = None,
) -> bytes:
    """Return the stdout of `run_child` on these arguments, which must exit 0."""
    return run_child(argv, env, timed, stdin, cwd=cwd).stdout


# By default git fsyncs only packs (core.fsync, git-config(1)), so a git writing a
# repo that is read cold gets every component git can sync. Git before 2.36 knows
# only core.fsyncObjectFiles, which later git still honors with a warning.
GIT_FSYNC = ("-c", "core.fsync=all", "-c", "core.fsyncObjectFiles=true")
# The identity of every commit PRISM makes, so git needs no user config.
GIT_AUTHOR = ("-c", "user.name=prism", "-c", "user.email=prism@localhost")
# Fix the dates so the commit id, like the blob and tree ids, depends
# only on the files. See DATE FORMATS in git-commit-tree(1).
_GIT_SOURCE_DATES = {
    "GIT_AUTHOR_DATE": "1700000000 +0000",
    "GIT_COMMITTER_DATE": "1700000000 +0000",
}


# git reads these to reach a remote `repo_url` (git(1) and git-config(1), http.sslCAInfo
# and http.sslCAPath), and the global config that could set them instead is off.
# None of them names a repository, index, or object store.
_GIT_REMOTE_VARS = frozenset(
    {
        "GIT_SSH",
        "GIT_SSH_COMMAND",
        "GIT_SSH_VARIANT",
        "GIT_SSL_CAINFO",
        "GIT_SSL_CAPATH",
    }
)


def _git_env() -> dict[str, str]:
    """Return the environment `run_git` gives git: this process's without its `GIT_`
    variables but `_GIT_REMOTE_VARS`, so a caller's `GIT_DIR`, `GIT_WORK_TREE`, or
    `GIT_INDEX_FILE` never points git at the caller's repo, and with `GIT_ENV`,
    which turns off global and system config and automatic maintenance and gc."""
    kept = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("GIT_") or k in _GIT_REMOTE_VARS
    }
    return {**kept, **GIT_ENV}


def run_git(*args: str, stdin: bytes = b"", tally: ChildTally | None = None) -> bytes:
    """Run git with `args` in the environment `_git_env` gives, writing a nonempty
    `stdin` to its standard input, count it in `tally` when given, and return its
    stdout. Raises `ChildFailed` (kind `scenario_error`, exit 4) as `run_child`
    does."""
    return run_child(["git", *args], _git_env(), stdin=stdin, tally=tally).stdout


def commit_tree(root: str, repo: str, fsync: bool = False) -> None:
    """Create the bare repo `repo` holding one commit of every file under `root`,
    with the index in `repo`, so nothing is written under `root`. With `fsync`, git
    fsyncs each object, the index, and each ref before it closes them, as a repo
    read cold needs (docs/timing-protocol.md). Raises `ScenarioError` (kind
    `scenario_error`, exit 4) when git exits nonzero. The commit has fixed dates."""
    run_git("init", "--quiet", "--bare", "--initial-branch=main", repo)
    tree = [f"--git-dir={repo}", f"--work-tree={root}"]
    sync = GIT_FSYNC if fsync else ()
    run_git(*sync, *tree, "add", "--all")
    run_child(
        [
            "git",
            *sync,
            *GIT_AUTHOR,
            *tree,
            "commit",
            "--quiet",
            "--message=prism source tree",
        ],
        {**_git_env(), **_GIT_SOURCE_DATES},
    )


# ctime, mtime, and size of a version 2 git index entry, which begins with ten
# 4-byte stat fields: ctime and mtime, then dev, ino, mode, uid, and gid, the 20
# bytes skipped, then size.
_INDEX_STAT = struct.Struct(">IIII20xI")
# The ten stat fields, the 20-byte object id, and the 2-byte flags before the path.
_ENTRY_FIXED_BYTES = 62


def index_size(size: int) -> int:
    """Return the size that a version 2 git index caches for a file of `size` bytes:
    its low 32 bits, or 0x80000000 when those are 0 and `size` is not, so a file
    of 4 GiB never reads as empty (gitformat-index(5), munge_st_size in git's
    read-cache.c)."""
    return size & 0xFFFFFFFF or (0x80000000 if size else 0)


def index_stats(path: str, data: bytes) -> dict[str, tuple[int, int, int, int, int]]:
    """Return, by path, the stat data that `data`, the git index read from `path`,
    caches for each entry: ctime seconds and nanoseconds, mtime seconds and
    nanoseconds, and size, as gitformat-index(5) lays them out for version 2.
    Raises `ScenarioError` (kind `scenario_error`, exit 4) when `data` is not a
    version 2 index."""
    if data[:8] != b"DIRC\0\0\0\x02":
        raise ScenarioError(
            ErrorKind.SCENARIO_ERROR,
            f"{path} is not a version 2 git index, which index=fresh and stale need",
        )
    stats, at = {}, 12
    for _ in range(int.from_bytes(data[8:12], "big")):
        end = data.index(b"\0", at + _ENTRY_FIXED_BYTES)
        stats[data[at + _ENTRY_FIXED_BYTES : end].decode()] = _INDEX_STAT.unpack_from(
            data, at
        )
        # NULs pad each entry, its path's own included, to a multiple of 8 bytes.
        at += (end - at + 8) & ~7
    return stats


class TarScenario:
    """Write a tar archive of the seeded source tree.

    Setup has rank 0 build the tree and its manifest, or reuse `source_dir`, untimed.
    In its one phase, `tar`, an op creates `rank<r>/archive-<i>.tar`, or `.tar.gz`
    under `compression=gz`, writes a byte-identical USTAR archive of the tree into
    it, and applies `durability`. Its bytes are the archive bytes written. Verify
    reads every archive of the rank to its last byte. The run fails with
    `verify_mismatch` (exit 4) when one does not read as a tar, or as a gzip tar
    under `compression=gz`, or when its regular files differ from the manifest's
    paths and blake2b digests. A nonzero byte in member padding, end blocks, or
    record padding also fails the run with that kind. So does a tar stream that
    ends at the wrong offset or a missing archive.
    A storage error of a verify read fails the run with
    `scenario_error` (exit 4) when no archive differs. A tree that does not match
    the params or its manifest raises `UsageError` (`validation`, exit 2).

    A tree file that ends before the size its `lstat` gave is padded with zeros to
    that size in its member, as GNU tar pads a file that shrank, and verify judges
    that member as it judges any other.

    See the benchmark page.
    """

    name: ClassVar[str] = "workflow.tar"
    version: ClassVar[int] = 3
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one archive of the whole tree",
        synchronized=False,
        param_scale={
            "events": "per_rank",
            "num_files": "per_rank",
            "total_bytes": "per_rank",
        },
    )
    Params = TarParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    _manifest: TreeManifest
    _roots: list[str]

    def phases(self, params: TarParams) -> list[PhaseSpec]:
        return [PhaseSpec("tar", SpanKind.MEASURED, params.cache, params.events)]

    def setup(self, ctx: RunContext, params: TarParams) -> None:
        copies = _tree_copies(ctx, params)
        self._manifest = _setup_tree(
            ctx,
            params,
            lambda r: _copy_trees(r, copies),
            durability=params.durability,
        )
        self._roots = [_tree_root(ctx, params), *copies]
        files = [f"{r}/{f.path}" for r in self._roots for f in self._manifest.files]
        ctx.cache_files("tar", files)
        if params.durability is Durability.NONE:
            # Each op leaves its archive open until the phase ends.
            reserve_fds(params.events, "events")

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: TarParams, rec: Recorder
    ) -> None:
        gz = params.compression == "gz"
        suffix = ".tar.gz" if gz else ".tar"
        rank_dir, durability = _rank_dir(ctx), params.durability
        for i in op_range(phase.iterations, phase, ctx):
            path = f"{rank_dir}/archive-{i}{suffix}"
            root = self._roots[i % len(self._roots)]
            with rec.op(0) as op:
                fd = open_for(path, "w", IoMode.BUFFERED)
                with closing_on_error(fd):
                    written = write_archive(root, fd, gz)
                apply_durability(fd, durability, path)
                op.set_bytes(written)
            if durability is Durability.NONE:
                ctx.defer_close(fd)

    def verify(self, ctx: VerifyContext, params: TarParams) -> None:
        suffix = ".tar.gz" if params.compression == "gz" else ".tar"
        archives = [
            f"{_rank_dir(ctx)}/archive-{i}{suffix}" for i in range(params.events)
        ]

        def bound(fd: int) -> None:
            # Every archive of every rank holds the same bytes, so the bytes of one
            # that verify passed bound the distinct bytes counted.
            if ctx.rank.rank == 0:
                size = os.fstat(fd).st_size
                ctx.record_data(IoMode.BUFFERED, params.durability, params.seed, size)

        check = ctx.check("verify", unit="archives")
        verify_archives(check, archives, self._manifest, first=bound)

    def teardown(self, ctx: RunContext, params: TarParams) -> None:
        _teardown(ctx, params, shared=["events"])


class UntarScenario:
    """Extract a tar archive of the seeded source tree.

    Setup builds the tree as `workflow.tar` does, and each rank writes one plain
    archive of it, `rank<r>/archive.tar`, untimed. After fsync and close, each
    rank judges each archive against the tree manifest with `verify_archives`. A
    missing archive, or one that does not read back as the tree's archive, is
    wrong data and fails the run with `verify_mismatch` (exit 4). A storage fault
    of that read leaves the archive unchecked, and unless another failure
    leads, the run then fails with `scenario_error` (exit 4). A client limit
    raises `ScenarioError` (`scenario_error`, exit 4).

    In its one phase, `untar`, an op extracts the archive into a fresh
    directory, `rank<r>/extract<i>`, with the `data` filter of `tarfile`, ending
    each file with `durability`. Its bytes are the payload bytes written.
    If an op raises an error other than an `OSError` or an `IoError`, such as
    `tarfile.ReadError`, the rank judges the archive the same way after the op's
    span. A missing or damaged archive leads the op's error as `verify_mismatch`
    (exit 4). An archive that passes leaves the op's error as it is. A client
    limit on that read joins the op error's notes.

    Verify first judges each archive the same way. It then compares every file
    of every extraction with the manifest, an extra file included, and the run
    fails with `verify_mismatch` (exit 4) on a difference.
    A tree that does not match the
    params or its manifest raises `UsageError` (`validation`, exit 2), and a failed
    write, chmod, or utime of an extracted file, or a failed close of the archive,
    raises `IoError` (`io_error`, exit 4).

    See the benchmark page.
    """

    name: ClassVar[str] = "workflow.untar"
    version: ClassVar[int] = 4
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one extraction of the whole archive",
        synchronized=False,
        param_scale={
            "events": "per_rank",
            "num_files": "per_rank",
            "total_bytes": "per_rank",
        },
    )
    Params = WorkflowParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    _manifest: TreeManifest
    _archives: list[str]

    def phases(self, params: WorkflowParams) -> list[PhaseSpec]:
        return [PhaseSpec("untar", SpanKind.MEASURED, params.cache, params.events)]

    def setup(self, ctx: RunContext, params: WorkflowParams) -> None:
        # Every extraction writes the tree's file bytes again.
        self._manifest = _setup_tree(
            ctx, params, durability=params.durability, distinct=params.total_bytes
        )
        # Each rank extracts with its own Python, so each checks after the barrier.
        require_tar_data_filter()
        if params.durability is Durability.NONE:
            # Each op leaves every file it extracts open until the phase ends.
            reserve_fds(params.num_files * params.events, "num_files or events")
        rank_dir = _rank_dir(ctx)
        copies = (f"{rank_dir}/archive{i}.tar" for i in _cold_copies(params))
        self._archives = [f"{rank_dir}/archive.tar", *copies]
        for archive in self._archives:
            fd = open_for(archive, "w", IoMode.BUFFERED)
            with closing_on_error(fd):
                write_archive(_tree_root(ctx, params), fd, gz=False)
            # Synced before close, or a cold drop can miss its pages, as on a
            # network client (inferred, docs/timing-protocol.md).
            apply_durability(fd, Durability.FSYNC, archive)
        verify_archives(
            ctx.check("setup", unit="archives"),
            self._archives,
            self._manifest,
            where="setup",
        )
        ctx.cache_files("untar", self._archives)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: WorkflowParams, rec: Recorder
    ) -> None:
        rank_dir = _rank_dir(ctx)
        for i in op_range(phase.iterations, phase, ctx):
            archive = self._archives[i % len(self._archives)]
            dst, durability = f"{rank_dir}/extract{i}", params.durability
            try:
                with rec.op(0) as op:
                    op.set_bytes(
                        extract_archive(archive, dst, durability, ctx.defer_close)
                    )
            except (OSError, IoError):
                raise
            except Exception as err:
                check = ctx.check(phase.name, unit="archives")
                try:
                    verify_archives(check, [archive], self._manifest, where=phase.name)
                except ScenarioError as limit:
                    noted(err, [limit])
                raise

    def verify(self, ctx: VerifyContext, params: WorkflowParams) -> None:
        archives = ctx.check("verify", unit="archives")
        check = ctx.check("verify")

        def trees() -> None:
            with check.planned(params.events * len(self._manifest.files)):
                for i in range(params.events):
                    verify_tree(check, f"{_rank_dir(ctx)}/extract{i}", self._manifest)

        call_each(
            [partial(verify_archives, archives, self._archives, self._manifest), trees]
        )

    def teardown(self, ctx: RunContext, params: WorkflowParams) -> None:
        _teardown(ctx, params)


CopyMethod = Literal["copy", "copy_file_range", "reflink", "hardlink"]
# include/uapi/linux/fs.h and include/uapi/linux/fiemap.h.
FICLONE = 0x40049409
FS_IOC_FIEMAP = 0xC020660B
_FIEMAP_FLAG_SYNC = 0x1
_EXTENT_LAST, _EXTENT_INLINE, _EXTENT_SHARED = 0x1, 0x200, 0x2000
# struct fiemap, then fiemap_extent's fe_logical, fe_length, and fe_flags.
_FIEMAP = struct.Struct("=QQIIII")
_EXTENT = struct.Struct("=Q8xQ16xI12x")
_EXTENTS_PER_CALL = 16
OFFLOAD_PROBE_BYTES = 8 * 2**20


def copy_file(
    src: str,
    dst: str,
    method: Literal["copy", "copy_file_range", "reflink"],
    buf: AlignedBuffer,
    *,
    end_at_eof: bool = False,
) -> tuple[int, int]:
    """Copy the file `src` to `dst`, created or truncated, by `method` and return the
    bytes copied and the open fd of `dst`, which the caller ends with a durability
    action. `copy` moves the bytes through `buf`, `copy_file_range` loops
    `os.copy_file_range` until the size that `os.fstat` gave for `src` is copied,
    and `reflink` makes one `FICLONE` ioctl. A `copy_file_range` call that returns
    0 before that size ends the copy when `end_at_eof` is true, for a caller whose
    verify compares each copy with the manifest. Raises `IoError` (kind `io_error`,
    exit 4) when such a call returns 0 and `end_at_eof` is false, or when the close
    of `src` fails after the copy, and `OSError` unmapped on any other failed call,
    which the runner reports with kind `scenario_error`."""
    src_fd = open_for(src, "r", IoMode.BUFFERED)
    with closing_on_error(src_fd):
        dst_fd = open_for(dst, "w", IoMode.BUFFERED)
        with closing_on_error(dst_fd):
            if method == "copy":
                copied = 0
                while got := read_full(src_fd, buf.view):
                    copied += write_full(dst_fd, buf.view[:got])
            elif method == "copy_file_range":
                size, copied = os.fstat(src_fd).st_size, 0
                while copied < size:
                    n = os.copy_file_range(src_fd, dst_fd, size - copied)
                    if n == 0:
                        if end_at_eof:
                            break
                        raise IoError(f"{src} ended after {copied} of {size} bytes")
                    copied += n
            else:
                fcntl.ioctl(dst_fd, FICLONE, src_fd)
                copied = os.fstat(src_fd).st_size
    if (shut := close_fault(src_fd, src)) is not None:
        with closing_on_error(dst_fd):
            raise IoError(shut.text)
    return copied, dst_fd


def place_file(
    src: str,
    dst: str,
    method: CopyMethod,
    buf: AlignedBuffer,
    durability: Durability,
    defer_close: Callable[[int], None],
    *,
    end_at_eof: bool = False,
) -> int:
    """Make `dst` a copy of the file `src` by `method` and return the payload bytes
    copied. `hardlink` calls `os.link` and returns 0 with no durability action, since
    it writes no data. The other methods run `copy_file` with `end_at_eof` and end
    `dst` with `apply_durability(fd, durability, dst)`, and `defer_close` takes the
    fd that `Durability.NONE` leaves open. Raises what `copy_file` and `os.link`
    raise."""
    if method == "hardlink":
        os.link(src, dst)
        return 0
    copied, fd = copy_file(src, dst, method, buf, end_at_eof=end_at_eof)
    apply_durability(fd, durability, dst)
    if durability is Durability.NONE:
        defer_close(fd)
    return copied


def copy_tree(
    src: str,
    dst: str,
    method: CopyMethod,
    durability: Durability,
    defer_close: Callable[[int], None],
    *,
    end_at_eof: bool = False,
) -> int:
    """Copy the tree at `src` into the new directory `dst` and return the payload
    bytes copied.

    It makes `dst` and each directory under it, and places the files of each
    directory with `place_file` in sorted order, which is manifest order for a
    `build_tree` tree, through one `COPY_CHUNK` buffer, passing `end_at_eof` on.
    Raises `FileExistsError` when `dst` exists, and `IoError` (kind `io_error`,
    exit 4), naming the file, on any failed file copy or link.
    """
    buf = AlignedBuffer(COPY_CHUNK)

    def copy_dir(src: str, dst: str) -> int:
        os.mkdir(dst)
        with os.scandir(src) as it:
            entries = sorted((e.name, e.is_dir(follow_symlinks=False)) for e in it)
        copied = 0
        for name, is_dir in entries:
            if is_dir:
                copied += copy_dir(f"{src}/{name}", f"{dst}/{name}")
                continue
            try:
                copied += place_file(
                    f"{src}/{name}",
                    f"{dst}/{name}",
                    method,
                    buf,
                    durability,
                    defer_close,
                    end_at_eof=end_at_eof,
                )
            except OSError as err:
                raise IoError(f"{method} of {src}/{name} gave {err}") from err
        return copied

    return copy_dir(src, dst)


_REFLINK_REFUSED = (errno.EOPNOTSUPP, errno.EXDEV, errno.EINVAL, errno.ENOTTY)


def probe_reflink(dir: str) -> None:
    """Clone one 4096-byte file inside `dir` with `FICLONE`, then remove both files.

    Raises `RequirementMissing` (kind `missing_dependency`, exit 3) with the message
    `reflink not supported on <fs_type>` and capability `reflink` when the clone
    fails with `EOPNOTSUPP`, `EXDEV`, `EINVAL`, or `ENOTTY`, and `IoError` (kind
    `io_error`, exit 4) on any other failure, or when a close failed after the
    refused clone, naming it.
    """
    src = f"{dir}/.prism-reflink-probe-{os.getpid()}"
    buf = AlignedBuffer(4096)
    with cleaning_up(partial(_remove_probes, src, f"{src}.clone")):
        try:
            fd = open_for(src, "w", IoMode.BUFFERED)
            with closing_on_error(fd):
                write_full(fd, buf.view)
            close_named(fd, src)
            _, fd = copy_file(src, f"{src}.clone", "reflink", buf)
            close_named(fd, f"{src}.clone")
        except OSError as err:
            if err.errno in _REFLINK_REFUSED:
                mountinfo = host_listing(MOUNTINFO)
                fs_type = mount_entry(mountinfo, os.path.realpath(dir)).fs_type
                raise RequirementMissing(
                    f"reflink not supported on {fs_type}", capability="reflink"
                ) from err
            raise IoError(f"reflink probe in {dir} gave {err}") from err


def _remove_probes(*paths: str) -> None:
    """Unlink each of the probe files `paths` that exists."""
    for path in paths:
        with suppress(FileNotFoundError):
            os.unlink(path)


def require_copy_file_range() -> None:
    """Raise `RequirementMissing` (kind `missing_dependency`, exit 3) with
    capability `copy_file_range` when this Python lacks `os.copy_file_range`, which
    CPython builds only where its C library has the call (Python docs,
    os.copy_file_range)."""
    if not hasattr(os, "copy_file_range"):
        raise RequirementMissing(
            "copy_file_range is not in this Python build (os.copy_file_range)",
            capability="copy_file_range",
        )


def require_tar_data_filter() -> None:
    """Raise `RequirementMissing` (kind `missing_dependency`, exit 3) when this
    Python's `tarfile` lacks the `data` extraction filter, which CPython added in
    3.10.12 and 3.11.4 (PEP 706)."""
    if not hasattr(tarfile, "data_filter"):
        raise RequirementMissing(
            f"tarfile has no data extraction filter in Python "
            f"{platform.python_version()}; use Python 3.10.12, 3.11.4, or later "
            "(PEP 706)"
        )


def probe_offload(dir: str) -> None:
    """On an NFS mount, copy one `OFFLOAD_PROBE_BYTES` file inside `dir` with the
    `copy_file_range` loop, from a source flushed and dropped from the page cache so
    that a fallback copy shows as `READ` or `READ_PLUS` and `WRITE` bytes, and raise
    `check_copy_offload`'s `RequirementMissing` (kind `missing_dependency`, exit 3)
    unless the server copied it. A failed write or drop raises `IoError` (kind
    `io_error`, exit 4). Does nothing on any other filesystem."""
    if read_nfs_ops(dir) is None:
        return
    src = f"{dir}/.prism-offload-probe"
    buf = AlignedBuffer(OFFLOAD_PROBE_BYTES)
    buf.fill_seeded(0, 0)
    with cleaning_up(partial(_remove_probes, src, f"{src}.copy")):
        fd = open_for(src, "w", IoMode.BUFFERED)
        with closing_on_error(fd):
            write_full(fd, buf.view)
        apply_durability(fd, Durability.FSYNC, src)
        dropped, shut = fadvise_dontneed(src)
        raise_faults(dropped if isinstance(dropped, Fault) else None, shut)
        before = read_nfs_ops(dir)
        _, fd = copy_file(src, f"{src}.copy", "copy_file_range", buf)
        apply_durability(fd, Durability.FSYNC, f"{src}.copy")
        after = read_nfs_ops(dir)
    assert before is not None and after is not None, f"{dir} left its NFS mount"
    check_copy_offload(before, after, OFFLOAD_PROBE_BYTES)


def probe_route(source: str, file: str, dest: str, method: CopyMethod) -> None:
    """Check that `method` works from the tree `source` into the directory `dest`,
    else raise `RequirementMissing` (kind `missing_dependency`, exit 3), so a route
    that cannot work fails setup and not the first op. `copy` works on any route.
    `hardlink` links the tree's `file` into `dest` and removes the link, and
    EXDEV, EPERM, or EOPNOTSUPP refuses it. `reflink` runs `probe_reflink` in
    `dest` on one filesystem, and between two clones the tree's `file` into
    `dest`, which `probe_reflink`'s errnos refuse; a btrfs subvolume has its own
    device number but clones within its filesystem. `copy_file_range` with both on
    one filesystem runs `probe_offload` in `dest`. Between two, where that probe
    cannot follow the copy, a route with NFS on either side is refused with
    capability `copy_offload`, and any other route copies one byte of `file` into
    `dest`, which EXDEV, EOPNOTSUPP, or ENOSYS refuses. A refused `reflink` or
    `copy_file_range` names that capability, and a refused `hardlink` none. Any
    other failure, or a close that failed after a refused call, raises `IoError`
    (kind `io_error`, exit 4), naming the close."""
    if method == "copy":
        return
    src, probe = f"{source}/{file}", f"{dest}/.prism-route-probe-{os.getpid()}"
    same = os.stat(source).st_dev == os.stat(dest).st_dev
    refused: tuple[int, ...] = (errno.EXDEV, errno.EOPNOTSUPP, errno.ENOSYS)
    with cleaning_up(partial(_remove_probes, probe)):
        try:
            if method == "hardlink":
                refused = (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP)
                os.link(src, probe)
            elif method == "reflink":
                if same:
                    probe_reflink(dest)
                    return
                refused = _REFLINK_REFUSED
                _, fd = copy_file(src, probe, "reflink", AlignedBuffer(4096))
                close_named(fd, probe)
            elif same:
                probe_offload(dest)
            elif read_nfs_ops(source) is not None or read_nfs_ops(dest) is not None:
                raise RequirementMissing(
                    f"server-side copy not offloaded: {source} and {dest} are on two "
                    "filesystems, and the offload probe checks one",
                    capability="copy_offload",
                )
            else:
                src_fd = open_for(src, "r", IoMode.BUFFERED)
                with closing_on_error(src_fd):
                    dst_fd = open_for(probe, "w", IoMode.BUFFERED)
                    with closing_on_error(dst_fd):
                        os.copy_file_range(src_fd, dst_fd, 1)
                    close_named(dst_fd, probe)
                close_named(src_fd, src)
        except OSError as err:
            if err.errno not in refused:
                raise IoError(
                    f"{method} probe from {source} to {dest} gave {err}"
                ) from err
            raise RequirementMissing(
                f"{method} from {source} to {dest} gave {errno.errorcode[err.errno]}",
                capability=None if method == "hardlink" else method,
            ) from err


def _unshared_extent(fd: int) -> bool:
    """Return whether an extent of the file `fd` holds open that is not inline
    lacks `FIEMAP_EXTENT_SHARED`, read with `FS_IOC_FIEMAP`. Raises `OSError`
    unmapped."""
    start = 0
    while True:
        req = bytearray(_FIEMAP.size + _EXTENTS_PER_CALL * _EXTENT.size)
        head = (start, 2**64 - 1, _FIEMAP_FLAG_SYNC, 0, _EXTENTS_PER_CALL, 0)
        _FIEMAP.pack_into(req, 0, *head)
        fcntl.ioctl(fd, FS_IOC_FIEMAP, req)
        mapped = _FIEMAP.unpack_from(req)[3]
        extents = [
            _EXTENT.unpack_from(req, _FIEMAP.size + k * _EXTENT.size)
            for k in range(mapped)
        ]
        if any(not f & (_EXTENT_INLINE | _EXTENT_SHARED) for _, _, f in extents):
            return True
        if mapped < _EXTENTS_PER_CALL or extents[-1][2] & _EXTENT_LAST:
            return False
        start = extents[-1][0] + extents[-1][1]


# The faults of an `FS_IOC_FIEMAP` that the file system lacks, as on NFS.
_FIEMAP_REFUSED = [
    f"ioctl {errno.errorcode[e]}" for e in (errno.EOPNOTSUPP, errno.ENOTTY)
]


def _hard_linked(src: str, path: str) -> bool | Fault:
    """Return whether `path` is the file `src` with a link count of at least 2, or
    the `Fault` of the `stat` of either that failed."""
    stats = []
    for p in (src, path):
        try:
            stats.append(os.stat(p))
        except OSError as err:
            return classify(err, "stat", p)
    return os.path.samestat(stats[0], stats[1]) and stats[1].st_nlink >= 2


class CopyTreeParams(_CopiedTreeParams):
    """The params of `workflow.copy_tree`."""

    method: CopyMethod = "copy"
    """How each file is copied: `copy`, `copy_file_range`, `reflink`, or
    `hardlink`."""


class CopyTreeScenario:
    """Copy the seeded source tree into a fresh directory.

    Setup builds or reuses the tree as `workflow.tar` does, untimed, and probes that
    the route from the tree to the target supports `method`. In its one phase,
    `copy`, an op copies the tree file by file into `rank<r>/copy<i>` with `method`,
    ending each file with `durability` except under `hardlink`. Its bytes are the
    payload bytes copied, 0 for `hardlink`. Verify compares every copy with the
    manifest, an extra file included, and for `reflink` and `hardlink` checks that
    its files share the data of the tree it copied, and the run fails with
    `verify_mismatch` (exit 4) on a difference. A target or route that refuses
    `method` raises `RequirementMissing` (`missing_dependency`, exit 3), and a
    failed copy raises `IoError` (`io_error`, exit 4).

    Under `copy_file_range` a call that returns 0 before the size `os.fstat` gave
    ends that file's copy, and verify judges that copy as it judges any other.

    See the benchmark page.
    """

    name: ClassVar[str] = "workflow.copy_tree"
    version: ClassVar[int] = 4
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one copy of the whole tree",
        synchronized=False,
        param_scale={
            "events": "per_rank",
            "num_files": "per_rank",
            "total_bytes": "per_rank",
        },
    )
    Params = CopyTreeParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    _roots: list[str]
    _manifest: TreeManifest

    def phases(self, params: CopyTreeParams) -> list[PhaseSpec]:
        return [PhaseSpec("copy", SpanKind.MEASURED, params.cache, params.events)]

    def setup(self, ctx: RunContext, params: CopyTreeParams) -> None:
        # The probe runs in the workdir, which the runner made on the target, since
        # the run directory may not exist yet when `source_dir` is set.
        workdir = str(ctx.workdir)
        offload = params.method == "copy_file_range"
        copies = _tree_copies(ctx, params)

        def prepare(root: str) -> None:
            if offload:
                require_copy_file_range()
                first = load_manifest(root, params).files[0].path
                probe_route(root, first, workdir, "copy_file_range")
            _copy_trees(root, copies)

        # Every copy holds the tree's file bytes again.
        self._manifest = _setup_tree(
            ctx,
            params,
            then=prepare,
            durability=params.durability,
            distinct=params.total_bytes,
        )
        if offload:
            # Rank 0 checked before its probe, and each rank copies with its own
            # Python, so every rank checks once the setup barrier has passed.
            require_copy_file_range()
            # The probe copied one file; the phase's counters show every copy.
            ctx.judge_offload("copy")
        self._roots = [_tree_root(ctx, params), *copies]
        files = [f"{r}/{f.path}" for r in self._roots for f in self._manifest.files]
        ctx.cache_files("copy", files)
        if params.method in ("reflink", "hardlink"):
            # Event 0 copies from the tree root, maybe a `source_dir` on another
            # filesystem; the copies of later events are on the target.
            first = self._manifest.files[0].path
            probe_route(self._roots[0], first, _rank_dir(ctx), params.method)
        if params.durability is Durability.NONE and params.method != "hardlink":
            # Each op leaves every file it copies open until the phase ends.
            reserve_fds(params.num_files * params.events, "num_files or events")

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: CopyTreeParams, rec: Recorder
    ) -> None:
        rank_dir = _rank_dir(ctx)
        for i in op_range(phase.iterations, phase, ctx):
            with rec.op(0) as op:
                op.set_bytes(
                    copy_tree(
                        self._roots[i % len(self._roots)],
                        f"{rank_dir}/copy{i}",
                        params.method,
                        params.durability,
                        ctx.defer_close,
                        end_at_eof=True,
                    )
                )

    def verify(self, ctx: VerifyContext, params: CopyTreeParams) -> None:
        check = ctx.check("verify")
        # A file system without FIEMAP, as an `ioctl` that raised EOPNOTSUPP or
        # ENOTTY shows, skips the extent check of every file after it.
        fiemap = True

        def linked(copy: str, root: str, name: str) -> str | None:
            nonlocal fiemap
            path, src = f"{copy}/{name}", f"{root}/{name}"
            if params.method == "hardlink":
                got = _hard_linked(src, path)
                if isinstance(got, Fault):
                    check.met(got, "verify")
                    return None
                return None if got else f"{path} is not a hard link of {src}"
            if not fiemap:
                return None
            flags = os.O_RDONLY | os.O_CLOEXEC
            unshared, shut = read_and_close(path, _unshared_extent, flags, "ioctl")
            if isinstance(unshared, Fault) and unshared.key in _FIEMAP_REFUSED:
                fiemap = False
            elif isinstance(unshared, Fault):
                check.met(unshared, "verify")
            check.met(shut, "verify")
            if unshared is True:
                return (
                    f"{path} has an extent it does not share with the source (FIEMAP)"
                )
            return None

        links = params.method in ("hardlink", "reflink")
        with check.planned(params.events * len(self._manifest.files)):
            for i in range(params.events):
                copy = f"{_rank_dir(ctx)}/copy{i}"
                root = self._roots[i % len(self._roots)]
                also = partial(linked, copy, root) if links else None
                verify_tree(check, copy, self._manifest, linked=also)

    def teardown(self, ctx: RunContext, params: CopyTreeParams) -> None:
        _teardown(ctx, params, shared=["events"])


class GitParams(WorkflowParams):
    """The params of `workflow.git_clone`."""

    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        6: {"index": "fresh"}
    }

    mode: Literal["clone", "worktree", "status"] = "clone"
    """`clone` copies the repo per op, `worktree` adds a worktree of the one repo,
    `status` runs `git status` in a populated clone."""
    index: Literal["fresh", "stale"] = "fresh"
    """Under `mode=status`, `fresh` leaves every index entry matching its file, and
    `stale` moves every tracked file's times after the index was written, so each
    status reads and hashes every file."""
    checkout_workers: PositiveInt = 1
    """git's `checkout.workers` for each checkout, a clone or a `reset --hard`."""
    repo_url: str | None = None
    """A repo to clone instead of one committed from the tree."""

    @model_validator(mode="after")
    def _local_repo_only(self) -> GitParams:
        if self.repo_url is None:
            return self
        if self.mode != "clone":
            raise ValueError(f"mode={self.mode} needs the local repo, not repo_url")
        if self.cache is not CachePolicy.AS_IS:
            raise ValueError("cache applies to the local repo, not repo_url")
        return self

    @model_validator(mode="after")
    def _status_params(self) -> GitParams:
        if self.index == "stale" and self.mode != "status":
            raise ValueError("index=stale needs mode=status")
        if self.mode == "status" and "checkout_workers" in self.model_fields_set:
            raise ValueError("checkout_workers does not apply to mode=status")
        return self

    def unscaled(self) -> frozenset[str]:
        # A status moves no bytes, and the tree's bytes do not change its op count.
        return frozenset({"total_bytes"}) if self.mode == "status" else frozenset()

    def tools(self) -> Mapping[str, str]:
        return {"git": "git"}


class GitCloneScenario:
    """Check out a git repo of the seeded source tree, or run `git status` in one.

    Setup has rank 0 commit the tree into one packed bare repo, `repo.git`, untimed.
    In its one phase, named after `mode`, an op is one `git clone` into
    `rank<r>/clone<i>`, one `git reset --hard` in a worktree that setup added, or
    one `git status --porcelain` with `GIT_OPTIONAL_LOCKS=0` in a clone that setup
    made, timed until git has exited and its output has closed. git runs with no
    global or system config, in a clean environment with `HOME` at `home` in the
    rank's directory, but a `repo_url` clone keeps the caller's environment. Its
    bytes are the tree's payload bytes, 0 under `repo_url` or `mode=status`. The
    phase judges each status's output as the op ends. Verify, skipped under
    `repo_url`, compares every checkout with the manifest, an extra file included,
    under `mode=clone` each `HEAD` or `objects/` file that setup read from
    a clone's repo with the clone's copy of it, and under `mode=status`
    each index with the one setup left and each other file that setup
    read under a worktree's `.git` with its digest. The run fails with
    `verify_mismatch` (exit 4) on a difference or a status that printed a path. A
    git exit other than 0 raises `ScenarioError` (`scenario_error`, exit 4) after the
    rank rereads the files setup wrote under the op's repo, or under a status
    worktree's `.git`, where one that is missing or differs leads as `verify_mismatch`.
    A mismatched tree or a bad combination of params raises `UsageError` (`validation`,
    exit 2).

    See the benchmark page.
    """

    name: ClassVar[str] = "workflow.git_clone"
    version: ClassVar[int] = 7
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one checkout of the whole tree",
        phase_op_unit={"status": "one git status of a populated worktree"},
        synchronized=False,
        param_scale={
            "events": "per_rank",
            "num_files": "per_rank",
            "total_bytes": "per_rank",
        },
    )
    Params = GitParams
    requires: ClassVar[frozenset[Requirement]] = frozenset({"git"})
    child_phases: ClassVar[frozenset[str]] = frozenset({"clone", "worktree", "status"})

    _git: str
    _repos: list[str]
    _manifest: TreeManifest | None
    _worktrees: list[str]
    _indexes: dict[str, bytes]
    _written: list[list[TreeFile]]

    def phases(self, params: GitParams) -> list[PhaseSpec]:
        return [PhaseSpec(params.mode, SpanKind.MEASURED, params.cache, params.events)]

    def setup(self, ctx: RunContext, params: GitParams) -> None:
        # check_requirements found git on PATH before setup ran. The op runs this
        # path, so no PATH search falls inside its span.
        self._git = str(shutil.which("git"))
        self._written = []
        if params.repo_url is not None:
            self._repos, self._manifest = [params.repo_url], None
            os.makedirs(_rank_dir(ctx))
            return
        run_dir = _run_dir(ctx)
        status = params.mode == "status"
        # A status's cold events read worktrees of their own, not repos.
        events = () if status else _cold_copies(params)
        copies = (f"{run_dir}/events/repo{i}.git" for i in events)
        self._repos = [f"{run_dir}/repo.git", *copies]

        def make_repos(root: str) -> None:
            cold = params.cache is CachePolicy.COLD
            for repo in self._repos:
                commit_tree(root, repo, cold)
                run_git(f"--git-dir={repo}", "repack", "-a", "-d", "--quiet")
            if params.mode == "worktree":
                add = ("worktree", "add", "--quiet", "--no-checkout", "--detach")
                sync = GIT_FSYNC if cold else ()
                for r in range(ctx.rank.world_size):
                    for i in range(params.events):
                        path = self._checkout(ctx, params, r, i)
                        repo = self._repos[i % len(self._repos)]
                        run_git(*sync, f"--git-dir={repo}", *add, path, "HEAD")

        # Every checkout writes the tree's file bytes again, and a status writes
        # none.
        setup_tree = partial(
            _setup_tree,
            ctx,
            params,
            then=make_repos,
            durability=None,
            distinct=None if status else params.total_bytes,
        )
        inputs = self._repos
        if status:
            self._manifest = setup_tree()
            rank_dir = _rank_dir(ctx)
            self._worktrees = [f"{rank_dir}/st{i}" for i in (0, *_cold_copies(params))]
            self._indexes = {}
            counts = []
            for worktree in self._worktrees:
                counts.append(self._populate(worktree, self._manifest, params))
                git_dir = f"{worktree}/.git"
                self._written.append(_written_files(git_dir, _files_under(git_dir)))
            entries, matched = sum(e for e, _ in counts), sum(m for _, m in counts)
            ctx.keep_raw("status", {"entries": entries, "matched": matched})
            ctx.read_set("status", self._worktrees)
            ctx.read_set("verify", self._worktrees)
            inputs = self._worktrees
        else:

            def make_tree() -> None:
                self._manifest = setup_tree()

            def keep_repos() -> list[list[dict[str, Any]]] | None:
                if ctx.rank.rank != 0:
                    return None
                return [
                    [f.model_dump() for f in _written_files(repo, _files_under(repo))]
                    for repo in self._repos
                ]

            ctx.step(make_tree)
            repos = ctx.step(keep_repos)[0]
            assert repos is not None
            self._written = [
                [TreeFile.model_validate(file) for file in files] for files in repos
            ]
        files = [p for d in inputs for p in _files_under(d)]
        ctx.cache_files(params.mode, files)

    def _populate(
        self, worktree: str, manifest: TreeManifest, params: GitParams
    ) -> tuple[int, int]:
        """Clone the repo into `worktree` with an index in the state `index` names,
        keep the index's bytes, and return its entries and those whose cached stat
        data still match their file, as git compares them."""
        sync = GIT_FSYNC if params.cache is CachePolicy.COLD else ()
        clone = ("clone", "--quiet", "--no-hardlinks", self._repos[0], worktree)
        run_git(*sync, "-c", "index.version=2", *clone)
        # Git cannot trust an entry whose file is not older than the index, and
        # rereads it on every status (Documentation/technical/racy-git.txt in git's
        # source), so the files' times go 10 s back, on the wall clock that
        # utime(2) takes.
        old = time.time_ns() - 10 * 10**9
        tracked = [f"{worktree}/{f.path}" for f in manifest.files]
        for path in tracked:
            os.utime(path, ns=(old, old))
        run_git(*sync, "-C", worktree, "update-index", "--refresh", "-q")
        if params.index == "stale":
            # 1 s, since git compares nanoseconds only when built with USE_NSEC.
            for path in tracked:
                os.utime(path, ns=(old + 10**9, old + 10**9))
        index = f"{worktree}/.git/index"
        written = os.stat(index).st_mtime_ns // 10**9
        if (data := read_existing(index)) is None:
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, f"{index} went missing")
        stats = index_stats(index, data)
        matched = 0
        for name, cached in stats.items():
            st = os.lstat(f"{worktree}/{name}")
            ctime, mtime = divmod(st.st_ctime_ns, 10**9), divmod(st.st_mtime_ns, 10**9)
            if (
                cached == (*ctime, *mtime, index_size(st.st_size))
                and mtime[0] < written
            ):
                matched += 1
        if params.index == "fresh" and matched < len(stats):
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR,
                f"{index}: {len(stats) - matched} of {len(stats)} entries do not match "
                "their files after the refresh, so index=fresh is not fresh",
            )
        if params.index == "stale" and matched:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR,
                f"{index}: {matched} of {len(stats)} entries still match their files, "
                "so index=stale is not stale",
            )
        self._indexes[index] = data
        return len(stats), matched

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: GitParams, rec: Recorder
    ) -> None:
        if params.repo_url is None:
            env = _clean_env(ctx, params.seed)
        else:
            env = _git_env()
        tally = ChildTally()
        if params.mode == "status":
            # So no status rewrites the index and every event finds it as setup
            # left it (git(1), GIT_OPTIONAL_LOCKS, git 2.15 and later).
            env["GIT_OPTIONAL_LOCKS"] = "0"
            check = ctx.check(phase.name, unit="outputs")
            for i in op_range(phase.iterations, phase, ctx):
                worktree = self._worktrees[i % len(self._worktrees)]
                argv = [self._git, "-C", worktree, "status", "--porcelain"]
                try:
                    run = run_child(argv, env, rec.op(0), tally=tally)
                except ChildFailed as err:
                    git_dir = f"{worktree}/.git"
                    raise _judge_failed_child(
                        err,
                        partial(
                            _judge_written,
                            ctx.check(phase.name),
                            git_dir,
                            self._written[i % len(self._written)],
                            phase.name,
                        ),
                    )
                # Judged between ops, as REVIEW.md I4 allows.
                check.read(run.stdout, partial(_status_changes, worktree))
            _keep_children(ctx, phase.name, tally)
            return
        payload = sum(f.size for f in self._manifest.files) if self._manifest else 0
        config = [
            *("-c", "core.hooksPath=/dev/null"),
            *("-c", f"checkout.workers={params.checkout_workers}"),
        ]
        for i in op_range(phase.iterations, phase, ctx):
            path = self._checkout(ctx, params, ctx.rank.rank, i)
            repo = self._repos[i % len(self._repos)]
            if params.mode == "worktree":
                command = ["-C", path, "reset", "--hard", "--quiet"]
            else:
                command = ["clone", "--quiet", "--no-hardlinks", repo, path]
            try:
                run_child(
                    [self._git, *config, *command], env, rec.op(payload), tally=tally
                )
            except ChildFailed as err:
                if params.repo_url is not None:
                    raise
                raise _judge_failed_child(
                    err,
                    partial(
                        _judge_written,
                        ctx.check(phase.name),
                        repo,
                        self._written[i % len(self._written)],
                        phase.name,
                    ),
                )
        _keep_children(ctx, phase.name, tally)

    def verify(self, ctx: VerifyContext, params: GitParams) -> None:
        if self._manifest is None:
            return
        check = ctx.check("verify")
        status = params.mode == "status"
        git_files: list[list[TreeFile]] = []
        if status:
            checkouts = self._worktrees
            git_files = [
                [f for f in files if f.path != "index"] for files in self._written
            ]
        else:
            rank = ctx.rank.rank
            checkouts = [
                self._checkout(ctx, params, rank, i) for i in range(params.events)
            ]
            if params.mode == "clone":
                git_files = [
                    _clone_copies(self._written[i % len(self._written)])
                    for i in range(len(checkouts))
                ]
        indexes = len(self._indexes) if status else 0
        reads = indexes + len(checkouts) * len(self._manifest.files)
        with check.planned(reads + sum(map(len, git_files))):
            if status:
                self._verify_status(check)
            for i, checkout in enumerate(checkouts):
                verify_tree(check, checkout, self._manifest, git=True)
                if git_files:
                    source = None if status else self._repos[i % len(self._repos)]
                    _judge_written(
                        check, f"{checkout}/.git", git_files[i], "verify", source=source
                    )

    def _verify_status(self, check: Check) -> None:
        """Judge with `check` that each index is the one setup left, since the phase
        judged each status's output as it ran. A storage error of a read leaves
        that index unread, unless the bytes the read got before it already show a
        change, which is wrong data with the error counted as a fault, and a close
        that fails after a read counts as a fault and leaves the index judged. A
        read that raises and every index after it count as skipped
        (`Check.planned`)."""
        with check.planned(len(self._indexes)):
            for index, kept in self._indexes.items():
                got, shut = read_whole_and_close(index)
                check.met(shut, "verify")
                held = read_before(got)
                if isinstance(got, Fault) and not kept.startswith(held):
                    # The bytes a failed read got before it show a change only when
                    # the kept index does not start with them.
                    check.read(held, partial(_index_change, index, kept, cut=got))
                    check.met(got, "verify")
                    continue
                check.read(got, partial(_index_change, index, kept), "verify")

    def teardown(self, ctx: RunContext, params: GitParams) -> None:
        _teardown(ctx, params, shared=["repo.git", "events"])

    @staticmethod
    def _checkout(ctx: VerifyContext, params: GitParams, rank: int, i: int) -> str:
        """The path of checkout `i` of `rank`. A worktree's basename carries the rank,
        so the `worktrees/<basename>` entry git names after it stays predictable."""
        if params.mode == "worktree":
            return f"{_run_dir(ctx)}/rank{rank}/wt-r{rank}-{i}"
        return f"{_run_dir(ctx)}/rank{rank}/clone{i}"


ModuleName = Annotated[str, Field(pattern=r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)*$")]
"""The dotted name of a python module, which an import child gets as `-c` text."""


class PythonImportParams(ParamsBase):
    """The params of `workflow.python_import`, which builds no tree."""

    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        7: {"env_profile": "none", "extra_path_entries": 0, "herd": False}
    }

    events: PositiveInt = 5
    """Tasks each rank runs in each phase, each one op."""
    keep: bool = False
    """Leave each rank's directory, the bytecode cache, and the environments in place
    after the run."""
    seed: int = 0
    """The child's `PYTHONHASHSEED`, and the seed of the environment that
    `env_profile` builds."""
    cache: CachePolicy = CachePolicy.AS_IS
    """The page-cache state of the environment and its bytecode under
    `env_profile`: `cold`, `warm`, or `as-is`. Without it the phase is `as-is`."""
    module: ModuleName = "json"
    """The dotted name of the module each op imports."""
    python: str | None = None
    """The interpreter each op runs, by default the one running prism, wherever it
    is installed. Without `search_path` or `env_profile`, the module comes from the
    interpreter's env, so the directory of an interpreter set here, before its own
    symlink resolves, must be on the target's mount."""
    search_path: str | None = None
    """The child's only `PYTHONPATH` entry, which it gets in place of the caller's,
    on the target's mount and relative to the rank's directory when relative."""
    pycache: Literal["prefix", "tree"] = "prefix"
    """`prefix` puts bytecode in a run directory on the target shared by every rank;
    `tree` reads the env's own `__pycache__` and writes none, as agents importing a
    staged shared env do."""
    env_profile: Literal["none", "venv"] = "none"
    """`none` imports `module`. `venv` builds a seeded environment shaped from a
    pinned public venv install, `env-venv@1`, on the target, compiles its modules
    into the bytecode prefix, and makes each op import every module of it."""
    extra_path_entries: Annotated[int, Field(ge=0, le=1000)] = 0
    """Directories that do not exist, put on the child's `PYTHONPATH` ahead of every
    other entry, so each interpreter start looks each one up and finds nothing.
    Setup fails when they make `PYTHONPATH` too long for Linux to start the child,
    as 1000 do on a long target path."""
    herd: bool = False
    """Start op i on every rank together: before each op after the first, every rank
    waits until every rank has ended its previous op. The wait lies between ops, so
    it lowers `ops_per_s` but not the latency."""

    @model_validator(mode="after")
    def _env_params(self) -> PythonImportParams:
        if self.env_profile == "none":
            return self
        for name in ("module", "search_path", "pycache"):
            value = getattr(self, name)
            if value != type(self).model_fields[name].default:
                raise ValueError(
                    f"{name}={value} does not apply with env_profile="
                    f"{self.env_profile}, which builds the environment every op "
                    "imports and compiles it into the bytecode prefix"
                )
        return self

    def phase_op_units(self) -> Mapping[str, str]:
        if self.env_profile == "none":
            return {}
        return {
            "import": "one interpreter start that imports every module of a "
            "generated environment"
        }

    def tools(self) -> Mapping[str, str]:
        return {"python": self.python or sys.executable}


def _conda_env() -> dict[str, str]:
    """Return the caller's environment for a conda child or a Python child of a
    conda env, less the variables that change what the child reads or does, and
    with `PYTHONNOUSERSITE=1`, so no child reads the caller's user site-packages.

    It drops every `PYTHON` variable, such as `PYTHONPATH`, `PYTHONHOME`,
    `PYTHONUSERBASE`, `PYTHONOPTIMIZE`, or `PYTHONVERBOSE`, each variable whose
    name starts with `CONDA`, since `CONDA_ALWAYS_COPY=true` makes `install` and
    `clone` copy files they would hard-link and `CONDA_PREFIX` adds that env's
    `.condarc`, and `XDG_CONFIG_HOME`, which adds the `conda/condarc` under it."""
    kept = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTHON", "CONDA")) and k != "XDG_CONFIG_HOME"
    }
    return {**kept, "PYTHONNOUSERSITE": "1"}


def _check_pythonpath(paths: list[list[str]], params: PythonImportParams) -> None:
    """Raise `UsageError` (kind `validation`, exit 2) when a `PYTHONPATH` of the
    entries of one of `paths` is too long for Linux to start a child with."""
    # execve(2) fails with E2BIG on an environment string of 32 pages or more,
    # MAX_ARG_STRLEN in the kernel's include/uapi/linux/binfmts.h.
    limit = 32 * os.sysconf("SC_PAGESIZE")
    size = max(len(os.fsencode("PYTHONPATH=" + ":".join(path))) for path in paths)
    if size >= limit:
        # An env's site-packages is one path, far shorter than the limit, so with
        # no absent entries only search_path can make PYTHONPATH that long.
        fix = "lower extra_path_entries"
        if params.extra_path_entries == 0:
            fix = "shorten search_path"
        raise UsageError(
            ErrorKind.VALIDATION,
            f"the child's PYTHONPATH would make an environment string of {size} "
            f"bytes, and Linux starts no process with one of {limit} bytes or "
            f"more; {fix}",
        )


class CompiledFile(TreeFile):
    """One compiled module that setup read back under an env's bytecode mirror: its
    path relative to the mirror, its size and blake2b, and the zlib CRC-32 of its
    bytes."""

    crc32: int


def _compiled_files(mirror: str) -> list[CompiledFile]:
    """Read each regular file under `mirror` into a record of its size, blake2b,
    and CRC-32. Raise on open, read, or close faults as `_written_files` does."""

    def read(fd: int) -> tuple[int, str, int]:
        size = crc = 0
        hashed = hashlib.blake2b()
        while chunk := os.read(fd, COPY_CHUNK):
            size += len(chunk)
            hashed.update(chunk)
            crc = zlib.crc32(chunk, crc)
        return size, hashed.hexdigest(), crc

    files: list[CompiledFile] = []
    for path in _files_under(mirror):
        got, shut = read_and_close(path, read)
        raise_faults(got if isinstance(got, Fault) else None, shut)
        assert not isinstance(got, Fault)
        size, digest, crc = got
        files.append(
            CompiledFile(
                path=os.path.relpath(path, mirror), size=size, blake2b=digest, crc32=crc
            )
        )
    return files


_BYTECODE_LINE = re.compile(
    rb"(?P<path>\S+) "
    rb"(?:(?P<size>[0-9]{1,19}) (?P<crc>[0-9a-f]{8})|error (?P<errno>\S+))"
)


class PythonImportScenario:
    """Start a python interpreter that imports one module or a generated environment.

    In its one phase, `import`, an op runs `<python> -c "import <module>"` in the
    rank's empty directory on the target, timed until the child has exited and its
    output has closed. The child gets a clean environment with `HOME` at `home` in
    the rank's directory, `PYTHONNOUSERSITE=1`, and `search_path` as its whole
    `PYTHONPATH`, after `extra_path_entries` absent directories. Its bytes are 0.
    Without `env_profile` no tree is built and nothing is verified. With
    `env_profile`, setup on each rank reads the file name its interpreter gives a
    compiled module. Rank 0 builds and compiles the env profile's tree in setup and reads
    back the size, blake2b, and CRC-32 of each compiled module. An op imports every
    module of its site-packages. The phase judges, as each op ends, its printed module
    count and `EDIT_SLOT` sum and the size and CRC-32 it printed for each compiled
    module its interpreter read. Rank 0's verify checks each tree against its manifest.
    A rank judges only the count and sum if its interpreter names compiled modules
    differently from rank 0's or its target path still differs after resolving `.`,
    `..`, and repeated slashes. The run fails with
    `verify_mismatch` (exit 4) on a
    difference. A child exit other than 0, or a process it started that keeps its
    output a second after it exits, raises `ScenarioError` (`scenario_error`, exit 4),
    after the rank judges the compiled modules the child printed and checks the op's
    tree against its manifest and the op's compiled modules against setup's under
    `env_profile`, where a file that is missing or differs leads as
    `verify_mismatch`. Without `env_profile`, a
    `search_path` on another mount than the target, or with no `search_path` a
    `python` set to an interpreter whose directory is on another mount, raises
    `ContextConflict` (`context_conflict`, exit 2). The default is not checked.

    See the benchmark page.
    """

    name: ClassVar[str] = "workflow.python_import"
    version: ClassVar[int] = 9
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one interpreter start that imports one module",
        synchronized=False,
        param_scale={"events": "per_rank"},
    )
    Params = PythonImportParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()
    child_phases: ClassVar[frozenset[str]] = frozenset({"import"})

    _program: str
    _expect: bytes
    _roots: list[str]
    _manifest: TreeManifest
    _paths: list[list[str]]
    _bytecode: list[tuple[str, dict[str, CompiledFile]]] | None

    def phases(self, params: PythonImportParams) -> list[PhaseSpec]:
        cache = CachePolicy.AS_IS if params.env_profile == "none" else params.cache
        return [PhaseSpec("import", SpanKind.MEASURED, cache, params.events)]

    def setup(self, ctx: RunContext, params: PythonImportParams) -> None:
        run_dir = _run_dir(ctx)
        rank_dir = _rank_dir(ctx)
        # With an env profile the module comes from the tree setup builds on the
        # target, so the interpreter's directory says nothing of where it is read.
        if params.search_path is not None:
            # The child resolves a relative entry from its cwd, `rank_dir`.
            for entry in params.search_path.split(os.pathsep):
                path = os.path.join(rank_dir, entry)
                check_on_target("search_path", path, str(ctx.target))
        elif params.env_profile == "none" and params.python is not None:
            # A venv's bin/python links to an interpreter elsewhere, so its directory,
            # not the link's end, says which env supplies the module.
            found = shutil.which(params.python) or params.python
            where = os.path.dirname(os.path.abspath(found))
            check_on_target("python", where, str(ctx.target))

        def make_dirs() -> None:
            os.makedirs(rank_dir)
            if params.extra_path_entries:
                # The absent entries' directory exists, so each lookup misses on
                # its name.
                os.makedirs(f"{run_dir}/path", exist_ok=True)

        absent = [f"{run_dir}/path/p{j:03d}" for j in range(params.extra_path_entries)]
        if params.env_profile == "none":
            make_dirs()
            self._program = f"import {params.module}"
            search = params.search_path
            self._paths = [[*absent, search] if search is not None else absent]
            _check_pythonpath(self._paths, params)
            return
        # reposhape imports this module, so it cannot be imported at the top.
        from prism_bench.scenarios import reposhape

        ctx.record_data(IoMode.BUFFERED, None, params.seed)
        shape: reposhape.RepoShape
        pyc_name: str
        self._roots = [f"{run_dir}/envs/env{i}" for i in (0, *_cold_copies(params))]
        sites = [f"{root}/{reposhape.SITE_PACKAGES}" for root in self._roots]
        self._paths = [[*absent, site] for site in sites]
        pycache = f"{run_dir}/pycache"
        mirrors = [f"{pycache}/{os.path.normpath(site).lstrip('/')}" for site in sites]

        def build() -> tuple[str, str, list[list[dict[str, Any]]]] | None:
            nonlocal shape, pyc_name
            shape = reposhape.repo_shape("env-venv@1", params.seed, "text")
            make_dirs()
            _check_pythonpath(self._paths, params)
            python = params.python or sys.executable
            env = _clean_env(ctx, params.seed)
            pyc_name_argv = [
                python,
                "-c",
                (
                    "import sys\n"
                    "external = sys.modules['_frozen_importlib_external']\n"
                    "print(external.cache_from_source('m.py').rsplit('/', 1)[-1])"
                ),
            ]
            # Without this, the start writes each compiled module it lacks beside
            # the interpreter's own modules. The file name does not depend on it.
            stdout = _child_stdout(
                pyc_name_argv, {**env, "PYTHONDONTWRITEBYTECODE": "1"}
            )
            pyc_name = stdout.strip().rpartition(b"\n")[2].decode()
            if ctx.rank.rank != 0:
                return None
            cold = params.cache is CachePolicy.COLD
            compiler = [python, "-m", "compileall", "-q"]
            env["PYTHONPYCACHEPREFIX"] = pycache
            records = []
            for root, site, mirror in zip(self._roots, sites, mirrors, strict=True):
                reposhape.build_repo(root, shape, cold)
                _child_stdout([*compiler, os.path.normpath(site)], env)
                records.append([f.model_dump() for f in _compiled_files(mirror)])
            return run_dir, pyc_name, records

        built = ctx.step(build)[0]
        assert built is not None
        rank0_dir, rank0_pyc_name, records = built
        self._bytecode = None
        # Python's site module normalizes each PYTHONPATH entry by name, and
        # cache_from_source strips the leading slashes of a module's directory
        # before joining it to the prefix. A compiled module's file name holds
        # the cache tag and the optimization level.
        if (
            os.path.normpath(run_dir).lstrip("/")
            == os.path.normpath(rank0_dir).lstrip("/")
            and pyc_name == rank0_pyc_name
        ):
            self._bytecode = [
                (
                    mirror,
                    {f.path: f for f in map(CompiledFile.model_validate, files)},
                )
                for mirror, files in zip(mirrors, records, strict=True)
            ]
        self._manifest = read_manifest(self._roots[0])
        self._program, self._expect = reposhape.import_probe(shape)
        files = [p for d in (*sites, pycache) for p in _files_under(d)]
        ctx.cache_files("import", files)

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: PythonImportParams,
        rec: Recorder,
    ) -> None:
        argv = [params.python or sys.executable, "-c", self._program]
        env = _clean_env(ctx, params.seed)
        if params.pycache == "prefix":
            env["PYTHONPYCACHEPREFIX"] = f"{_run_dir(ctx)}/pycache"
        else:
            env["PYTHONDONTWRITEBYTECODE"] = "1"
        envs = [
            {**env, "PYTHONPATH": ":".join(path)} if path else env
            for path in self._paths
        ]
        rank_dir = _rank_dir(ctx)
        tally = ChildTally()
        op_ns: list[int] = []
        check = ctx.check(phase.name, unit="outputs")
        if params.herd:
            ctx.defer_call(lambda: ctx.keep_raw(phase.name, {"op_ns": op_ns}))

        def start(i: int) -> None:
            before = ctx.clock.now_ns()
            try:
                run = run_child(
                    argv, envs[i % len(envs)], rec.op(0), cwd=rank_dir, tally=tally
                )
            except ChildFailed as err:
                if params.env_profile == "none":
                    raise
                if self._bytecode is not None:
                    check.read(
                        err.run.stdout,
                        partial(self._misread_bytecode, ctx.rank.rank, i, failed=True),
                    )
                raise _judge_failed_child(
                    err, partial(self._judge_import_inputs, ctx, phase.name, i)
                )
            op_ns.append(ctx.clock.now_ns() - before)
            if params.env_profile != "none":
                # Judged between ops, as REVIEW.md I4 allows, the output of the
                # n-th op that ran as event n.
                event = len(op_ns) - 1
                check.read(run.stdout, partial(self._misprinted, ctx, event))

        for i in op_range(phase.iterations, phase, ctx):
            if params.herd and i < phase.iterations - 1:
                # Every rank ends op i before any rank starts op i + 1, and a
                # failed op ends the phase on every rank.
                ctx.step(partial(start, i))
            else:
                start(i)
        _keep_children(ctx, phase.name, tally)

    def verify(self, ctx: VerifyContext, params: PythonImportParams) -> None:
        if params.env_profile == "none" or ctx.rank.rank != 0:
            return
        # The trees are shared, so rank 0 alone checks them, and the phase judged
        # each op's output as it ran.
        check = ctx.check("verify")
        with check.planned(len(self._roots) * len(self._manifest.files)):
            for root in self._roots:
                verify_tree(check, root, self._manifest)

    def _misprinted(self, ctx: RunContext, i: int, out: bytes) -> str | None:
        """Name what is wrong with event i's output `out`: its last line when it
        differs from `_expect`, else its first wrong bytecode line, and return None
        when neither is wrong."""
        last_at = out.rfind(b"\n", 0, -1) + 1
        last = out[last_at:]
        if last == self._expect:
            return self._misread_bytecode(ctx.rank.rank, i, out[:last_at])
        site = self._paths[i % len(self._paths)][-1]
        got = last.decode(errors="replace")
        return (
            f"event {i} on rank {ctx.rank.rank} printed {got.strip()}, the count of "
            "the modules it loaded and their EDIT_SLOT sum, not "
            f"{self._expect.decode().strip()} as {site} holds them"
        )

    def _misread_bytecode(
        self, rank: int, i: int, out: bytes, *, failed: bool = False
    ) -> str | None:
        """Name the first wrong bytecode read in the complete lines of `out`.
        Ignore lines of neither bytecode form when the child failed."""
        if self._bytecode is None:
            return None
        mirror, files = self._bytecode[i % len(self._roots)]
        for line in out.split(b"\n")[:-1]:
            match = _BYTECODE_LINE.fullmatch(line)
            if match is None and failed:
                continue
            if (
                match is None
                or (file := files.get(match["path"].decode(errors="replace"))) is None
            ):
                text = line.decode(errors="replace")
                return (
                    f"event {i} on rank {rank} printed {text!r}, which names no module "
                    f"that setup compiled under {mirror}"
                )
            path = f"{mirror}/{file.path}"
            if name := match["errno"]:
                if name == b"ENOENT":
                    return (
                        f"event {i} on rank {rank} found {path} missing, "
                        "which setup compiled"
                    )
                continue
            size = int(match["size"])
            crc = match["crc"]
            if size != file.size or int(crc, 16) != file.crc32:
                return (
                    f"event {i} on rank {rank} read {path} as {size} bytes of CRC-32 "
                    f"{crc.decode()}, not the {file.size} bytes of CRC-32 "
                    f"{file.crc32:08x} that setup compiled"
                )
        return None

    def _judge_import_inputs(self, ctx: RunContext, where: str, i: int) -> None:
        """Reread the failed op's source tree and any recorded bytecode as one
        files check."""
        index = i % len(self._roots)
        trees: list[tuple[str, Sequence[TreeFile]]] = [
            (self._roots[index], self._manifest.files)
        ]
        if self._bytecode is not None:
            mirror, compiled = self._bytecode[index]
            trees.append((mirror, list(compiled.values())))
        check = ctx.check(where)
        with check.planned(sum(len(files) for _, files in trees)):
            for root, files in trees:
                _judge_written(check, root, files, where)

    def teardown(self, ctx: RunContext, params: PythonImportParams) -> None:
        _teardown(ctx, params, shared=["pycache", "envs", "path"])


def _comma_list(value: object) -> object:
    return value.split(",") if isinstance(value, str) else value


class CondaParams(ParamsBase):
    """The params of `workflow.conda`."""

    spec: str
    """The path of an explicit spec, as `conda list --explicit --md5` prints it."""
    source_pkgs: str | None = None
    """The package cache to copy from, null for the first full one in `pkgs_dirs`."""
    pkgs_dir: Literal["target", "local"] = "target"
    """Where the run's package cache goes, `target` or each node's temp directory."""
    modules: Annotated[list[ModuleName], BeforeValidator(_comma_list)] = Field(
        default=["json", "sqlite3", "ssl", "decimal"], min_length=1
    )
    """The modules each import op imports, each module once, such as `json,ssl`."""
    events: PositiveInt = 5
    """Tasks each rank runs in each phase, each one op."""
    keep: bool = False
    """Leave the envs, the clones, and the run's package cache in place after the run."""

    def tools(self) -> Mapping[str, str]:
        return {"conda": "conda"}

    @model_validator(mode="after")
    def _modules_once(self) -> CondaParams:
        if twice := next((m for m in self.modules if self.modules.count(m) > 1), ""):
            raise ValueError(f"modules lists {twice} twice")
        return self


def _read_spec(spec: str) -> tuple[str, list[str]]:
    """Return the text of the explicit spec file `spec` and the package URLs it lists,
    without their `#<md5>` suffixes. Raises `UsageError` (kind `validation`, exit 2)
    when `spec` is unreadable, is not UTF-8, or lists no package."""
    try:
        text = Path(spec).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as err:
        raise UsageError(ErrorKind.VALIDATION, f"spec {spec}: {err}") from err
    urls = [
        line.partition("#")[0].strip()
        for line in text.splitlines()
        if line.strip() and not line.startswith(("#", "@"))
    ]
    if not urls:
        raise UsageError(ErrorKind.VALIDATION, f"spec {spec} lists no package")
    return text, urls


def _dist(url: str) -> str:
    """Return the `<name>-<version>-<build>` of the package archive `url` names."""
    return url.rsplit("/", 1)[-1].removesuffix(".conda").removesuffix(".tar.bz2")


class _PackageRecord(BaseModel):
    """The fields of a `conda-meta/<dist>.json` record that the clone rule reads."""

    name: str
    depends: list[str] = []
    constrains: list[str] = []


def _package_record(path: Path) -> _PackageRecord | str:
    """Return the conda package record at `path`, or the words of why there is
    none: the file is missing, or it holds no record. Raises `IoError` as
    `read_existing` does on a storage error of its read."""
    if (data := read_existing(str(path))) is None:
        return f"{path} is listed but missing"
    return _parse_record(path, data)


def _parse_record(path: str | Path, data: bytes) -> _PackageRecord | str:
    """Return the conda package record that `data`, the bytes read from `path`,
    holds, or the words of why it holds none."""
    try:
        return _PackageRecord.model_validate_json(data)
    except ValidationError as err:
        return f"{path} is not a conda package record: {err}"


def _judge_records(check: Check, prefix: str, where: str) -> None:
    """Judge with `check`, at `where`, each `.json` record in `prefix/conda-meta`
    that one listing returns, by one read of it. A record that is missing or holds
    no conda package record is wrong data, named by path, and a `conda-meta` that
    does not exist holds no records. A storage error of a read, other than the
    ENOENT of its open, leaves that record unread, also after the read returned
    part of it, since only a whole record parses. A close that fails after a read,
    any other error of the listing, and the `stat` error of an entry whose type the
    listing could not read count as faults, after the records that the listing
    returned are judged. Raises the `ScenarioError` of an EMFILE or ENFILE, as
    `classify` does, after what `check` recorded before it. A read that raises and
    every record after it count as skipped (`Check.planned`)."""
    meta = f"{prefix}/conda-meta"

    def listing_fault(err: OSError) -> None:
        if not isinstance(err, FileNotFoundError):
            check.met(classify(err, "listdir", meta), where)

    def judge(path: str, data: bytes | None) -> str | None:
        if data is None:
            return f"{path} is listed but missing"
        record = _parse_record(path, data)
        return record if isinstance(record, str) else None

    for directory, dirs, names, untyped in walk_kept(meta, listing_fault):
        dirs.clear()
        records = [name for name in names if name.endswith(".json")]
        with check.planned(len(records)):
            for name in records:
                path = f"{directory}/{name}"
                got, shut = read_whole_and_close(path)
                check.met(shut, where)
                check.read(
                    None if missing(got) else got,
                    partial(judge, path),
                    where,
                    prefix=prefix_proves_nothing,
                )
        for name, err in untyped:
            check.met(classify(err, "stat", f"{directory}/{name}"), where)


class _CorruptedEnvironmentReport(BaseModel):
    """The fields of the JSON document that a failed conda child prints on stdout
    under `--json` that name a corrupted record. conda raises
    CorruptedEnvironmentError only when a record's bytes fail UTF-8 or JSON decoding
    (`_load_single_record` in conda/core/prefix_data.py), puts `corrupted_file` in
    the document through `CondaError.dump_map` (conda/__init__.py), and prints the
    document on stdout with a nonzero return code (`print_conda_exception` in
    conda/exceptions.py), at 4.14.0 and 26.10.0. 25.7.0 has the same loader and
    message template."""

    exception_name: Literal["CorruptedEnvironmentError"]
    corrupted_file: str


def _judge_report(check: Check, prefix: str, corrupted_file: str | None) -> None:
    """Record with `check`, as wrong data, a failed conda child's report that
    `corrupted_file` is corrupted, when that file is, by `os.path.abspath`, a `.json`
    record directly in `prefix/conda-meta`, in the words `<prefix>/conda-meta/<name>
    is not a conda package record: conda reports CorruptedEnvironmentError`. Any
    other file, or None, records nothing. The report counts as none of the check's
    reads, since PRISM's own read of that record counts where PRISM makes it."""
    # conda makes `-p` absolute with abspath(expanduser(expandvars(path))) (`expand`
    # in conda/common/path) and the clone source with abspath(src_arg) (`clone` in
    # conda/cli/install.py), at 4.14.0 and 26.10.0, so a relative or unnormalized
    # prefix matches only by the abspath of both sides.
    if corrupted_file is None:
        return
    path = os.path.abspath(corrupted_file)
    meta = f"{prefix}/conda-meta"
    if path.endswith(".json") and os.path.dirname(path) == os.path.abspath(meta):
        check.read(
            f"{meta}/{os.path.basename(path)} is not a conda package record: "
            "conda reports CorruptedEnvironmentError",
            lambda w: w,
            reads=0,
        )


def _listed_corrupted_file(stdout: bytes) -> str | None:
    """Return the file that `stdout`, the output of a failed conda child run with
    `--json`, names as corrupted, or None."""
    try:
        return _CorruptedEnvironmentReport.model_validate_json(stdout).corrupted_file
    except ValidationError:
        return None


def _cloned_corrupted_file(stderr: bytes) -> str | None:
    """Return the file that `stderr`, the error output of a failed conda child,
    names on the first `corrupted file: ` line after its first
    `CorruptedEnvironmentError: ` line, leading spaces left out, or None."""
    # Without --json, conda prints "<class name>: <message>" on stderr
    # (print_conda_exception in 4.14.0, _format_leaf_errors in 26.10.0, both
    # in conda/exceptions.py). CorruptedEnvironmentError's template there holds the
    # line "  corrupted file: %(corrupted_file)s" in 4.14.0, 25.7.0, and 26.10.0.
    lines = stderr.decode(errors="replace").splitlines()
    start = next(
        (
            i
            for i, line in enumerate(lines)
            if line.startswith("CorruptedEnvironmentError: ")
        ),
        None,
    )
    if start is None:
        return None
    label = "corrupted file: "
    for line in lines[start + 1 :]:
        if (stripped := line.lstrip(" ")).startswith(label):
            return stripped.removeprefix(label)
    return None


def _left_out_of_clone(check: Check, env: str) -> set[str]:
    """Return the names of the packages that `conda create --clone` of `env` leaves
    out before conda 25.7.0, read from the records in `env/conda-meta`. They are
    conda, conda-env, and each package whose depends or constrains names one left
    out, as `clone_env` in conda/misc.py decides with
    `PackageRecord.combined_depends` (lines 193 to 223 at conda 4.14.0, 224 to 261
    at 23.11.0, 230 to 267 at 24.7.1). conda 25.7.0 clones them all (conda pull
    request 14919). A listed record that is missing or holds no record is wrong
    data, which `check` records, and the rule reads the others. Raises `IoError`
    as `read_existing` does on a storage error of a read, and the `OSError` of
    listing `env/conda-meta`, except ENOENT, since a prefix without it holds no
    records."""
    refs: dict[str, set[str]] = {}
    meta = Path(env, "conda-meta")
    try:
        with os.scandir(meta) as entries:
            names = [e.name for e in entries]
    except FileNotFoundError:
        names = []
    for path in [meta / n for n in names if n.endswith(".json")]:
        record = _package_record(path)
        check.read(record, lambda r: r if isinstance(r, str) else None)
        if isinstance(record, str):
            continue
        # The name in a match spec such as `conda >=23.7` ends at a space or one
        # of `=<>!~[(`, after an optional `channel::` (steps 3 to 6 of
        # `_parse_spec_str` in conda/models/match_spec.py).
        refs[record.name] = {
            re.split(r"[ =<>!~\[(]", spec.rsplit("::", 1)[-1])[0]
            for spec in (*record.depends, *record.constrains)
        }
    left_out = {"conda", "conda-env"} & refs.keys()
    while more := {name for name, named in refs.items() if named & left_out} - left_out:
        left_out |= more
    return left_out


def _first_missing(pkgs: str, urls: Sequence[str]) -> str | None:
    """Return the file name of the first package of `urls` that the package cache
    `pkgs` lacks, extracted or as an archive, or None when it holds them all."""
    for url in urls:
        name = url.rsplit("/", 1)[-1]
        if not (
            os.path.isdir(f"{pkgs}/{_dist(url)}") and os.path.isfile(f"{pkgs}/{name}")
        ):
            return name
    return None


def _seed_cache(source: str | None, urls: Sequence[str], cache: str) -> None:
    """Copy each package of `urls`, its extracted directory and its archive, from the
    package cache `source` into the new directory `cache`, and write `urls` to
    `cache/urls.txt`. With `source` None it copies from the first `pkgs_dirs` entry
    of `conda info --json` that holds every package. Raises `RequirementMissing`
    (kind `missing_dependency`, exit 3) naming the first package file the source
    lacks, before it copies anything."""
    if source is not None:
        dirs = [source]
    else:
        # conda info lists the caller's caches, so it alone runs in the caller's
        # environment. It writes nothing under HOME (measured with strace, conda
        # 4.14.0, 2026-10-19).
        info = json.loads(_child_stdout(["conda", "info", "--json"], os.environ))
        dirs = info["pkgs_dirs"]
    found = next((d for d in dirs if _first_missing(d, urls) is None), None)
    if found is None:
        raise RequirementMissing(
            f"conda package {_first_missing(dirs[0], urls)} is missing from "
            f"{dirs[0]}, which must hold it extracted and as an archive"
        )
    os.makedirs(cache)
    for url in urls:
        name, dist = url.rsplit("/", 1)[-1], _dist(url)
        shutil.copytree(f"{found}/{dist}", f"{cache}/{dist}", symlinks=True)
        shutil.copy2(f"{found}/{name}", f"{cache}/{name}")
    write_whole(f"{cache}/urls.txt", "".join(f"{url}\n" for url in urls).encode())


def local_dir(ctx: RunContext) -> str:
    """Return `<tempdir>/prism-<run_id>`, the run's directory on the node, with
    `<tempdir>` from `tempfile.gettempdir()`, which honors `TMPDIR`."""
    return f"{tempfile.gettempdir()}/prism-{ctx.run_id}"


class CondaScenario:
    """Install, clone, and import from conda envs offline.

    Setup seeds the run's package cache, on the target or per node by `pkgs_dir`,
    with every package of `spec`, untimed. Phase `install` runs `conda create
    --offline` from the spec into `rank<r>/env<i>`, `clone` clones each rank's first
    env into `rank<r>/clone<i>`, and `import` starts the Python of rank 0's first env
    and imports `modules`. Each op is one child, timed until it has exited and its
    output has closed, with conda's home inside the run directory and none of the
    caller's `CONDA` or `PYTHON` variables, and its bytes are 0. Verify reads each
    conda-meta record of every env and clone, then compares every env with the spec,
    and every clone with the spec less the packages that conda before 25.7.0 leaves
    out of a clone. The run fails with `verify_mismatch` (exit 4) on a difference,
    on a record that holds no package record, and on one that a failed `conda list`
    reports as corrupted. A package missing from `source_pkgs`
    raises `RequirementMissing` (`missing_dependency`, exit 3), a bad spec
    `UsageError` (`validation`, exit 2), and a child exit other than 0
    `ScenarioError` (`scenario_error`, exit 4), after the rank rereads its
    `explicit.txt` and, under `pkgs_dir=target`, the files of the package cache's
    extracted packages and its `urls.txt`, where a file that is missing or differs leads
    as `verify_mismatch`. After a failed clone the rank also reads the records of its
    `env0`, where a record that holds no package record, or that the clone reports as
    corrupted, leads the same way.

    See the benchmark page.
    """

    name: ClassVar[str] = "workflow.conda"
    version: ClassVar[int] = 6
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one child process that installs, clones, or imports from an env",
        synchronized=False,
        param_scale={"events": "per_rank"},
    )
    Params = CondaParams
    requires: ClassVar[frozenset[Requirement]] = frozenset({"conda"})
    child_phases: ClassVar[frozenset[str]] = frozenset({"install", "clone", "import"})

    _urls: list[str]
    _env: dict[str, str]
    _explicit: TreeFile
    _cache_written: list[TreeFile] | None

    def phases(self, params: CondaParams) -> list[PhaseSpec]:
        return [
            PhaseSpec(name, SpanKind.MEASURED, CachePolicy.AS_IS, params.events)
            for name in ("install", "clone", "import")
        ]

    def setup(self, ctx: RunContext, params: CondaParams) -> None:
        local = params.pkgs_dir == "local"
        seeds = (ctx.rank.local_rank if local else ctx.rank.rank) == 0
        read: list[str] = []
        text: str

        def seed() -> list[dict[str, Any]] | None:
            nonlocal read, text
            run_dir = _run_dir(ctx)
            home = f"{run_dir}/conda-home"
            cache = f"{local_dir(ctx) if local else run_dir}/pkgs"
            self._env = {
                **_conda_env(),
                "HOME": home,
                "CONDARC": f"{home}/condarc",
                "CONDA_PKGS_DIRS": cache,
            }
            text, self._urls = _read_spec(params.spec)
            if ctx.rank.rank == 0:
                os.makedirs(home)
                Path(f"{home}/condarc").touch()
            if not seeds:
                return None
            _seed_cache(params.source_pkgs, self._urls, cache)
            extracted = (_files_under(f"{cache}/{_dist(url)}") for url in self._urls)
            read = [f for files in extracted for f in files]
            read.append(f"{cache}/urls.txt")
            if local:
                return None
            return [file.model_dump() for file in _written_files(cache, read)]

        written = ctx.step(seed)[0]
        self._cache_written = (
            None
            if written is None
            else [TreeFile.model_validate(file) for file in written]
        )
        os.makedirs(_rank_dir(ctx))
        # conda 26.3.0 to 26.10.0 pick the --file format by name first and refuse an
        # explicit spec named spec.txt or requirements.txt (conda/plugins/manager.py).
        data = text.encode("utf-8")
        write_whole(f"{_rank_dir(ctx)}/explicit.txt", data)
        self._explicit = TreeFile(
            path="explicit.txt",
            size=len(data),
            blake2b=hashlib.blake2b(data).hexdigest(),
        )
        # Each read set is named only by the rank that wrote it. On any other node
        # the runner's as-is stat of each file would warm the names and attributes
        # the op looks up, and that node has read none of these new files, so it
        # holds none of their pages. An offline install links from the extracted
        # packages, so their archives are left out.
        if seeds:
            ctx.cache_files("install", read)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: CondaParams, rec: Recorder
    ) -> None:
        rank_dir = _rank_dir(ctx)
        env0 = f"{rank_dir}/env0"
        explicit = f"{rank_dir}/explicit.txt"
        create = ["conda", "create", "--offline", "--quiet", "--yes"]
        shared = f"{_run_dir(ctx)}/rank0/env0"
        python = [f"{shared}/bin/python", "-c", f"import {', '.join(params.modules)}"]
        tally = ChildTally()
        # A phase's envs exist only once the phase before it has run, so it names
        # them after its `t1`, each by the rank that wrote it: `install` the env
        # `clone` reads, and `clone`, on rank 0, the env `import` reads.
        if phase.name == "install":
            ctx.defer_call(lambda: ctx.cache_files("clone", _files_under(env0)))
        elif phase.name == "clone" and ctx.rank.rank == 0:
            ctx.defer_call(lambda: ctx.cache_files("import", _files_under(shared)))
        for i in op_range(phase.iterations, phase, ctx):
            try:
                if phase.name == "install":
                    argv = [*create, "-p", f"{rank_dir}/env{i}", "--file", explicit]
                    run_child(argv, self._env, rec.op(0), tally=tally)
                elif phase.name == "clone":
                    argv = [*create, "--clone", env0, "-p", f"{rank_dir}/clone{i}"]
                    run_child(argv, self._env, rec.op(0), tally=tally)
                else:
                    run_child(python, self._env, rec.op(0), cwd=rank_dir, tally=tally)
            except ChildFailed as err:

                def judge(stderr: bytes) -> None:
                    check = ctx.check(phase.name)
                    _judge_written(check, rank_dir, [self._explicit], phase.name)
                    if self._cache_written is not None:
                        cache = self._env["CONDA_PKGS_DIRS"]
                        _judge_written(check, cache, self._cache_written, phase.name)
                    if phase.name == "clone":
                        _judge_report(check, env0, _cloned_corrupted_file(stderr))
                        _judge_records(check, env0, phase.name)

                raise _judge_failed_child(err, partial(judge, err.run.stderr))
        _keep_children(ctx, phase.name, tally)

    def verify(self, ctx: VerifyContext, params: CondaParams) -> None:
        want = {tuple(_dist(url).rsplit("-", 2)) for url in self._urls}
        rank_dir = _rank_dir(ctx)
        check = ctx.check("verify")
        env0 = f"{rank_dir}/env0"
        skipped = _left_out_of_clone(check, env0)
        prefixes = [
            *((f"{rank_dir}/env{i}", set()) for i in range(params.events)),
            *((f"{rank_dir}/clone{i}", skipped) for i in range(params.events)),
        ]

        def differs(prefix: str, left_out: set[str], got: set[Any]) -> str | None:
            expected = want
            if not left_out & {name for name, _, _ in got}:
                expected = {p for p in want if p[0] not in left_out}
            if not (diff := sorted(expected ^ got)):
                return None
            package = "-".join(diff[0])
            if diff[0] in want:
                return f"{prefix} lacks spec package {package}"
            return f"{prefix} has {package}, which the spec lacks"

        failed: ScenarioError | None = None
        for prefix, left_out in prefixes:
            if prefix != env0:
                _judge_records(check, prefix, "verify")
            argv = ["conda", "list", "--json", "-p", prefix]
            try:
                listed = _child_stdout(argv, self._env)
            except ScenarioError as err:
                if isinstance(err, ChildFailed):
                    _judge_report(check, prefix, _listed_corrupted_file(err.run.stdout))
                # A list that failed leaves its package set unjudged, and the others
                # are still listed, so a later difference is found. A later
                # failure joins the first one's notes.
                if failed is None:
                    failed = err
                else:
                    vars(failed).setdefault("__notes__", []).append(error_words(err))
                continue
            got = {
                (p["name"], p["version"], p["build_string"]) for p in json.loads(listed)
            }
            check.read(got, partial(differs, prefix, left_out))
        if failed is not None:
            raise failed

    def teardown(self, ctx: RunContext, params: CondaParams) -> None:
        if params.pkgs_dir == "local" and ctx.rank.local_rank == 0 and not params.keep:
            with suppress(FileNotFoundError):
                shutil.rmtree(local_dir(ctx))
        _teardown(ctx, params, shared=["pkgs", "conda-home"])
