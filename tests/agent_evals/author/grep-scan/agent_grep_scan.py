# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The `agent.grep_scan` scenario, which walks each rank's tree of `dirs` directories
of `files_per_dir` files, as a coding agent's grep does: it lists and stats every
directory's entries, then reads every file whole."""

from __future__ import annotations

import os
from typing import Annotated, ClassVar

from pydantic import Field, PositiveInt

from prism_bench.errors import VerifyMismatch
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import WorkloadInfo
from prism_bench.scenarios.base import (
    ByteCount,
    ParamsBase,
    PhaseSpec,
    Requirement,
    RunContext,
    op_range,
)
from prism_bench.storage.buffers import AlignedBuffer
from prism_bench.storage.cache import CachePolicy, Durability, IoMode
from prism_bench.storage.posix import open_for, read_full, write_full


class GrepScanParams(ParamsBase):
    """The params of `agent.grep_scan`."""

    dirs: PositiveInt = 20
    """Directories in each rank's tree, one op of phase `scan` each."""
    files_per_dir: PositiveInt = 50
    """Files in each directory, one op of phase `read` each."""
    file_size: ByteCount = 16384
    """Bytes in each file, such as `16KiB`."""
    duration_s: Annotated[float, Field(gt=0)] | None = None
    """Seconds after which each rank stops each measured phase, the stonewall."""


def _rank_dir(ctx: RunContext) -> str:
    return f"{ctx.workdir}/r{ctx.rank.rank}"


class GrepScanScenario:
    """List, stat, and read whole every file of a directory tree.

    Setup writes each rank's tree, untimed: `dirs` directories of `files_per_dir`
    files of `file_size` bytes of the seeded stream of its rank number. One op of
    phase `scan` is one `os.scandir` of a directory and one `os.stat` per entry. One
    op of phase `read` is `open_for` in mode `r`, one `read_full` of the file, and a
    close. Verify raises `VerifyMismatch` (`verify_mismatch`, exit 4) unless every
    file still holds exactly its bytes, and teardown removes the tree.
    """

    name: ClassVar[str] = "agent.grep_scan"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one directory scan or one whole-file read",
        synchronized=False,
        param_scale={
            "dirs": "per_rank",
            "files_per_dir": "per_rank",
            "file_size": "per_rank",
        },
    )
    Params = GrepScanParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._payload = memoryview(b"")

    def phases(
        self,
        params: GrepScanParams,
    ) -> list[PhaseSpec]:
        duration_s = params.duration_s
        stonewall_ns = None if duration_s is None else round(duration_s * 10**9)
        files = params.dirs * params.files_per_dir
        return [
            PhaseSpec(
                "scan", SpanKind.MEASURED, CachePolicy.AS_IS, params.dirs, stonewall_ns
            ),
            PhaseSpec(
                "read", SpanKind.MEASURED, CachePolicy.AS_IS, files, stonewall_ns
            ),
        ]

    def setup(
        self,
        ctx: RunContext,
        params: GrepScanParams,
    ) -> None:
        seed = ctx.rank.rank
        ctx.record_data(IoMode.BUFFERED, Durability.CLOSE, seed)
        # mmap rejects a 0-byte map, so a 0-byte payload is a slice of one byte.
        buffer = AlignedBuffer(params.file_size or 1)
        buffer.fill_seeded(seed, 0)
        self._payload = buffer.view[: params.file_size]
        root = _rank_dir(ctx)
        os.mkdir(root)
        for d in range(params.dirs):
            os.mkdir(f"{root}/d{d}")
            for f in range(params.files_per_dir):
                fd = open_for(f"{root}/d{d}/f{f}", "w", IoMode.BUFFERED)
                try:
                    write_full(fd, self._payload)
                finally:
                    os.close(fd)

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: GrepScanParams,
        rec: Recorder,
    ) -> None:
        root = _rank_dir(ctx)
        if phase.name == "scan":
            for d in op_range(phase.iterations, phase, ctx):
                with rec.op(0):
                    for entry in os.scandir(f"{root}/d{d}"):
                        os.stat(entry.path)
            return
        buffer = memoryview(bytearray(params.file_size))
        for i in op_range(phase.iterations, phase, ctx):
            d, f = divmod(i, params.files_per_dir)
            with rec.op(params.file_size) as op:
                fd = open_for(f"{root}/d{d}/f{f}", "r", IoMode.BUFFERED)
                try:
                    op.set_bytes(read_full(fd, buffer))
                finally:
                    os.close(fd)

    def verify(
        self,
        ctx: RunContext,
        params: GrepScanParams,
    ) -> None:
        root = _rank_dir(ctx)
        # One byte more than the payload, so a file that grew reads as different.
        buffer = memoryview(bytearray(params.file_size + 1))
        for d in range(params.dirs):
            for f in range(params.files_per_dir):
                path = f"{root}/d{d}/f{f}"
                try:
                    fd = open_for(path, "r", IoMode.BUFFERED)
                except FileNotFoundError:
                    raise VerifyMismatch(f"{path} is missing") from None
                try:
                    n = read_full(fd, buffer)
                finally:
                    os.close(fd)
                if buffer[:n] != self._payload:
                    raise VerifyMismatch(
                        f"{path} holds {n} bytes that differ from its "
                        f"{params.file_size}-byte payload"
                    )

    def teardown(
        self,
        ctx: RunContext,
        params: GrepScanParams,
    ) -> None:
        root = _rank_dir(ctx)
        for d in range(params.dirs):
            for f in range(params.files_per_dir):
                os.unlink(f"{root}/d{d}/f{f}")
            os.rmdir(f"{root}/d{d}")
        os.rmdir(root)
