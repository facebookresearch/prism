# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The `agent.append_log` scenario, which appends `records_per_rank` records of
`record_size` seeded bytes to one log per rank and fsyncs each record, as an agent's
transcript or event log does."""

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


class AppendLogParams(ParamsBase):
    """The params of `agent.append_log`."""

    records_per_rank: PositiveInt = 10000
    """Records each rank appends, one per op, a cap when `duration_s` is set."""
    record_size: ByteCount = 512
    """Bytes in each record, such as `512`."""
    duration_s: Annotated[float, Field(gt=0)] | None = None
    """Seconds after which each rank stops its measured ops, the stonewall."""


def _log_path(ctx: RunContext) -> str:
    return f"{ctx.workdir}/log-r{ctx.rank.rank}"


class AppendLogScenario:
    """Append fsynced records to a log.

    Setup opens one log per rank with `O_APPEND`, untimed. An op is one
    `write_full` of the rank's `record_size` bytes of the seeded stream of its rank
    number and one `fsync`, inside the op span. Verify raises `VerifyMismatch`
    (`verify_mismatch`, exit 4) unless the log holds exactly one record for each op,
    and teardown closes and removes it.
    """

    name: ClassVar[str] = "agent.append_log"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one fsynced record append",
        synchronized=False,
        param_scale={"records_per_rank": "per_rank", "record_size": "per_rank"},
    )
    Params = AppendLogParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._payload = memoryview(b"")
        self._fd = -1
        self._appended = 0

    def phases(
        self,
        params: AppendLogParams,
    ) -> list[PhaseSpec]:
        duration_s = params.duration_s
        stonewall_ns = None if duration_s is None else round(duration_s * 10**9)
        return [
            PhaseSpec(
                "append",
                SpanKind.MEASURED,
                CachePolicy.AS_IS,
                params.records_per_rank,
                stonewall_ns,
            )
        ]

    def setup(
        self,
        ctx: RunContext,
        params: AppendLogParams,
    ) -> None:
        seed = ctx.rank.rank
        ctx.record_data(IoMode.BUFFERED, Durability.FSYNC, seed)
        # mmap rejects a 0-byte map, so a 0-byte payload is a slice of one byte.
        buffer = AlignedBuffer(params.record_size or 1)
        buffer.fill_seeded(seed, 0)
        self._payload = buffer.view[: params.record_size]
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC
        self._fd = os.open(_log_path(ctx), flags, 0o666)

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AppendLogParams,
        rec: Recorder,
    ) -> None:
        for i in op_range(phase.iterations, phase, ctx):
            with rec.op(params.record_size) as op:
                op.set_bytes(write_full(self._fd, self._payload))
                os.fsync(self._fd)
            self._appended = i + 1

    def verify(
        self,
        ctx: RunContext,
        params: AppendLogParams,
    ) -> None:
        path = _log_path(ctx)
        want = bytes(self._payload) * self._appended
        # One byte more than the records, so a log that grew reads as different.
        buffer = memoryview(bytearray(len(want) + 1))
        fd = open_for(path, "r", IoMode.BUFFERED)
        try:
            n = read_full(fd, buffer)
        finally:
            os.close(fd)
        if buffer[:n] != want:
            raise VerifyMismatch(
                f"{path} holds {n} bytes that differ from its {self._appended} "
                f"records of {params.record_size} bytes"
            )

    def teardown(
        self,
        ctx: RunContext,
        params: AppendLogParams,
    ) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            os.unlink(_log_path(ctx))
