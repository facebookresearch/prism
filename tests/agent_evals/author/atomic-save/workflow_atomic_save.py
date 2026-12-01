# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The `workflow.atomic_save` scenario, which saves one `file_size` file per rank
`saves_per_rank` times the crash-safe way: write a temp file, fsync it, and rename it
over the target."""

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
from prism_bench.storage.posix import apply_durability, open_for, read_full, write_full


class AtomicSaveParams(ParamsBase):
    """The params of `workflow.atomic_save`."""

    saves_per_rank: PositiveInt = 100
    """Saves each rank makes, one per op, a cap when `duration_s` is set."""
    file_size: ByteCount = 1048576
    """Bytes in each save, such as `1MiB`."""
    duration_s: Annotated[float, Field(gt=0)] | None = None
    """Seconds after which each rank stops its measured ops, the stonewall."""


def _target(ctx: RunContext) -> str:
    return f"{ctx.workdir}/state-r{ctx.rank.rank}"


class AtomicSaveScenario:
    """Save a file by writing a temp file and renaming it over the target.

    An op is `open_for` in mode `w` of `<target>.tmp`, which creates it, one
    `write_full` of the rank's `file_size` bytes of the seeded stream of its rank
    number, `fsync`, close, and `os.rename` over `<target>`, all inside the op span.
    Verify raises `VerifyMismatch` (`verify_mismatch`, exit 4) unless the target
    holds exactly those bytes, and teardown removes it.
    """

    name: ClassVar[str] = "workflow.atomic_save"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one save by temp file and rename",
        synchronized=False,
        param_scale={"saves_per_rank": "per_rank", "file_size": "per_rank"},
    )
    Params = AtomicSaveParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._payload = memoryview(b"")
        self._saved = False

    def phases(
        self,
        params: AtomicSaveParams,
    ) -> list[PhaseSpec]:
        duration_s = params.duration_s
        stonewall_ns = None if duration_s is None else round(duration_s * 10**9)
        return [
            PhaseSpec(
                "save",
                SpanKind.MEASURED,
                CachePolicy.AS_IS,
                params.saves_per_rank,
                stonewall_ns,
            )
        ]

    def setup(
        self,
        ctx: RunContext,
        params: AtomicSaveParams,
    ) -> None:
        seed = ctx.rank.rank
        ctx.record_data(IoMode.BUFFERED, Durability.FSYNC, seed)
        # mmap rejects a 0-byte map, so a 0-byte payload is a slice of one byte.
        buffer = AlignedBuffer(params.file_size or 1)
        buffer.fill_seeded(seed, 0)
        self._payload = buffer.view[: params.file_size]

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AtomicSaveParams,
        rec: Recorder,
    ) -> None:
        target = _target(ctx)
        for _ in op_range(phase.iterations, phase, ctx):
            with rec.op(params.file_size) as op:
                fd = open_for(f"{target}.tmp", "w", IoMode.BUFFERED)
                op.set_bytes(write_full(fd, self._payload))
                apply_durability(fd, Durability.FSYNC, f"{target}.tmp")
                os.rename(f"{target}.tmp", target)
            self._saved = True

    def verify(
        self,
        ctx: RunContext,
        params: AtomicSaveParams,
    ) -> None:
        if not self._saved:
            return
        target = _target(ctx)
        # One byte more than the payload, so a file that grew reads as different.
        buffer = memoryview(bytearray(params.file_size + 1))
        try:
            fd = open_for(target, "r", IoMode.BUFFERED)
        except FileNotFoundError:
            raise VerifyMismatch(f"{target} is missing") from None
        try:
            n = read_full(fd, buffer)
        finally:
            os.close(fd)
        if buffer[:n] != self._payload:
            raise VerifyMismatch(
                f"{target} holds {n} bytes that differ from its "
                f"{params.file_size}-byte payload"
            )

    def teardown(
        self,
        ctx: RunContext,
        params: AtomicSaveParams,
    ) -> None:
        if self._saved:
            os.unlink(_target(ctx))
