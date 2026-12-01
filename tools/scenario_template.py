# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The `template.write_files` scenario, which writes `files_per_rank` files of
`file_size` seeded bytes on each rank, one file per op."""

from __future__ import annotations

import errno
import os
from functools import partial
from typing import ClassVar

from pydantic import PositiveInt

from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import WorkloadInfo
from prism_bench.scenarios.base import (
    ByteCount,
    ParamsBase,
    PhaseSpec,
    Requirement,
    RunContext,
    VerifyContext,
    op_range,
)
from prism_bench.storage.buffers import AlignedBuffer
from prism_bench.storage.cache import CachePolicy, Durability, IoMode
from prism_bench.storage.faults import read_and_close
from prism_bench.storage.posix import (
    apply_durability,
    closing_on_error,
    open_for,
    read_full,
    write_full,
)
from prism_bench.units import PositiveSeconds


class WriteFilesParams(ParamsBase):
    """The params of `template.write_files`."""

    files_per_rank: PositiveInt = 100
    """Files each rank writes, one per op, a cap when `duration_s` is set."""
    file_size: ByteCount = 4096
    """Bytes in each file, such as `4KiB`."""
    durability: Durability = Durability.FSYNC
    """What ends each write: `fsync` then close, `close`, or `none`."""
    duration_s: PositiveSeconds | None = None
    """Seconds after which each rank stops its measured ops, the stonewall."""


def _rank_dir(ctx: VerifyContext) -> str:
    return f"{ctx.workdir}/r{ctx.rank.rank}"


class WriteFilesScenario:
    """Write `files_per_rank` files of `file_size` bytes on each rank.

    An op is `open_for` in mode `w`, one `write_full` of the rank's `file_size`
    bytes of the seeded stream of its rank number, and the `durability` action, all
    inside the op span. For `none` the runner closes each fd after the phase. Verify
    reads each written file back and records by `ctx.check` as wrong data each one
    that does not hold exactly those bytes, which fails the run with
    `verify_mismatch` (exit 4). A read or a close there that fails counts as a
    storage error, which fails the run with `scenario_error` (exit 4). Teardown
    removes every file an op created, also one whose write failed.
    """

    name: ClassVar[str] = "template.write_files"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one file write",
        synchronized=False,
        param_scale={"files_per_rank": "per_rank", "file_size": "per_rank"},
    )
    Params = WriteFilesParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._payload = memoryview(b"")
        self._created = 0
        self._written = 0

    def phases(
        self,
        params: WriteFilesParams,
    ) -> list[PhaseSpec]:
        duration_s = params.duration_s
        stonewall_ns = None if duration_s is None else round(duration_s * 10**9)
        return [
            PhaseSpec(
                "write",
                SpanKind.MEASURED,
                CachePolicy.AS_IS,
                params.files_per_rank,
                stonewall_ns,
            )
        ]

    def setup(
        self,
        ctx: RunContext,
        params: WriteFilesParams,
    ) -> None:
        seed = ctx.rank.rank
        ctx.record_data(IoMode.BUFFERED, params.durability, seed)
        os.mkdir(_rank_dir(ctx))
        # mmap rejects a 0-byte map, so a 0-byte payload is a slice of one byte.
        buffer = AlignedBuffer(params.file_size or 1)
        buffer.fill_seeded(seed, 0)
        self._payload = buffer.view[: params.file_size]

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: WriteFilesParams,
        rec: Recorder,
    ) -> None:
        directory = _rank_dir(ctx)
        view = self._payload
        for i in op_range(phase.iterations, phase, ctx):
            with rec.op(params.file_size) as op:
                path = f"{directory}/f{i}"
                fd = open_for(path, "w", IoMode.BUFFERED)
                self._created = i + 1
                with closing_on_error(fd):
                    op.set_bytes(write_full(fd, view))
                apply_durability(fd, params.durability, path)
            if params.durability is Durability.NONE:
                ctx.defer_close(fd)
            self._written = i + 1

    def verify(
        self,
        ctx: VerifyContext,
        params: WriteFilesParams,
    ) -> None:
        directory = _rank_dir(ctx)
        files = ctx.check("verify")
        # One byte more than the payload, so a file that grew reads as different.
        buffer = memoryview(bytearray(params.file_size + 1))
        flags = os.O_RDONLY | os.O_CLOEXEC
        with files.planned(self._written):
            for i in range(self._written):
                path = f"{directory}/f{i}"
                got, shut = read_and_close(path, partial(read_full, view=buffer), flags)
                files.met(shut, "verify")
                judge = partial(self._differs, path, buffer, params.file_size)
                files.read(got, judge, "verify")

    def _differs(self, path: str, buffer: memoryview, size: int, n: int) -> str | None:
        """Return the words of the file at `path` when the `n` bytes that its read
        left in `buffer` are not its payload of `size` bytes, or None when they
        are."""
        if buffer[:n] == self._payload:
            return None
        return f"{path} holds {n} bytes that differ from its {size}-byte payload"

    def teardown(
        self,
        ctx: RunContext,
        params: WriteFilesParams,
    ) -> None:
        directory = _rank_dir(ctx)
        for i in range(self._created):
            os.unlink(f"{directory}/f{i}")
        try:
            os.rmdir(directory)
        except OSError as err:
            # A name this rank did not make, such as the .nfs file an NFS client
            # leaves, keeps the directory, and the runner's removal of the workdir
            # takes both.
            if err.errno != errno.ENOTEMPTY:
                raise
