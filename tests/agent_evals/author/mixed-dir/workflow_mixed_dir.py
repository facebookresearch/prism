# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The `workflow.mixed_dir` scenario, which writes what a training job's checkpoint
steps leave in one directory per rank: one large file per step in phase `large`, and
`small_per_large` small logs per step in phase `small`."""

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


class MixedDirParams(ParamsBase):
    """The params of `workflow.mixed_dir`."""

    steps: PositiveInt = 10
    """Checkpoint steps, one op of phase `large` each, a cap when `duration_s` is
    set."""
    large_size: ByteCount = 67108864
    """Bytes in each large file, such as `64MiB`."""
    small_size: ByteCount = 4096
    """Bytes in each small log, such as `4KiB`."""
    small_per_large: PositiveInt = 100
    """Small logs per step, so phase `small` has `steps` times as many ops."""
    duration_s: Annotated[float, Field(gt=0)] | None = None
    """Seconds after which each rank stops each measured phase, the stonewall."""


def _rank_dir(ctx: RunContext) -> str:
    return f"{ctx.workdir}/r{ctx.rank.rank}"


class MixedDirScenario:
    """Write one large file and many small logs per step into one directory.

    One op of phase `large` writes file `large<i>` of `large_size` bytes, and one op
    of phase `small` writes log `small<i>` of `small_size` bytes. Each op is
    `open_for` in mode `w`, one `write_full` of the seeded stream of the rank number,
    `fsync`, and close, all inside the op span. Verify raises `VerifyMismatch`
    (`verify_mismatch`, exit 4) unless every written file holds exactly its bytes,
    and teardown removes the files and the directory.
    """

    name: ClassVar[str] = "workflow.mixed_dir"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one large file or small log write",
        synchronized=False,
        param_scale={
            "steps": "per_rank",
            "large_size": "per_rank",
            "small_size": "per_rank",
            "small_per_large": "per_rank",
        },
    )
    Params = MixedDirParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        # The payload and the files written so far, by phase name.
        self._payloads: dict[str, memoryview] = {}
        self._written: dict[str, int] = {}

    def phases(
        self,
        params: MixedDirParams,
    ) -> list[PhaseSpec]:
        duration_s = params.duration_s
        stonewall_ns = None if duration_s is None else round(duration_s * 10**9)
        smalls = params.steps * params.small_per_large
        return [
            PhaseSpec(
                "large",
                SpanKind.MEASURED,
                CachePolicy.AS_IS,
                params.steps,
                stonewall_ns,
            ),
            PhaseSpec(
                "small", SpanKind.MEASURED, CachePolicy.AS_IS, smalls, stonewall_ns
            ),
        ]

    def setup(
        self,
        ctx: RunContext,
        params: MixedDirParams,
    ) -> None:
        seed = ctx.rank.rank
        ctx.record_data(IoMode.BUFFERED, Durability.FSYNC, seed)
        for phase, size in (("large", params.large_size), ("small", params.small_size)):
            # mmap rejects a 0-byte map, so a 0-byte payload is a slice of one byte.
            buffer = AlignedBuffer(size or 1)
            buffer.fill_seeded(seed, 0)
            self._payloads[phase] = buffer.view[:size]
            self._written[phase] = 0
        os.mkdir(_rank_dir(ctx))

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: MixedDirParams,
        rec: Recorder,
    ) -> None:
        prefix = f"{_rank_dir(ctx)}/{phase.name}"
        view = self._payloads[phase.name]
        for i in op_range(phase.iterations, phase, ctx):
            with rec.op(len(view)) as op:
                path = f"{prefix}{i}"
                fd = open_for(path, "w", IoMode.BUFFERED)
                op.set_bytes(write_full(fd, view))
                apply_durability(fd, Durability.FSYNC, path)
            self._written[phase.name] = i + 1

    def verify(
        self,
        ctx: RunContext,
        params: MixedDirParams,
    ) -> None:
        directory = _rank_dir(ctx)
        for phase, view in self._payloads.items():
            # One byte more than the payload, so a file that grew reads as different.
            buffer = memoryview(bytearray(len(view) + 1))
            for i in range(self._written[phase]):
                path = f"{directory}/{phase}{i}"
                fd = open_for(path, "r", IoMode.BUFFERED)
                try:
                    n = read_full(fd, buffer)
                finally:
                    os.close(fd)
                if buffer[:n] != view:
                    raise VerifyMismatch(
                        f"{path} holds {n} bytes that differ from its "
                        f"{len(view)}-byte payload"
                    )

    def teardown(
        self,
        ctx: RunContext,
        params: MixedDirParams,
    ) -> None:
        directory = _rank_dir(ctx)
        for phase, written in self._written.items():
            for i in range(written):
                os.unlink(f"{directory}/{phase}{i}")
        os.rmdir(directory)
