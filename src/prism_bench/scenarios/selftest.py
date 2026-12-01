# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`selftest.sleep`, a scenario whose ops only sleep, so tests and live checks can
exercise the runner, the timing protocol, and failure handling without storage. Its
`verify` fails a run whose sleeps took the wrong time."""

from statistics import median_low
from typing import Annotated, ClassVar

from pydantic import (
    BeforeValidator,
    Field,
    NonNegativeInt,
    PlainSerializer,
    PositiveInt,
)

from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import WorkloadInfo
from prism_bench.runner import missing_requirement, requirement_met
from prism_bench.scenarios.base import (
    ByteCount,
    ParamsBase,
    PhaseSpec,
    Requirement,
    RunContext,
    VerifyContext,
    op_range,
)
from prism_bench.storage.cache import CachePolicy
from prism_bench.units import MAX_WAIT_NS, PositiveSeconds


def _split(value: object) -> object:
    return value.split(",") if isinstance(value, str) else value


class SleepParams(ParamsBase):
    """The params of `selftest.sleep`."""

    sleep_ns: Annotated[int, Field(ge=0, le=MAX_WAIT_NS)] = 1_000_000
    """How long each op sleeps."""
    ops: PositiveInt = 1000
    """Ops per rank in the measured phase, a cap when `duration_s` is set."""
    warmup_ops: NonNegativeInt = 0
    """Ops per rank in a warmup phase before it, none when 0."""
    bytes_per_op: ByteCount = 0
    """Bytes each op reports without moving any, such as `4KiB`."""
    straggler_rank: NonNegativeInt | None = None
    """The rank whose ops also sleep `straggler_sleep_ns`."""
    straggler_sleep_ns: Annotated[int, Field(ge=0, le=MAX_WAIT_NS)] = 0
    """The extra sleep per op on `straggler_rank`."""
    fail_rank: NonNegativeInt | None = None
    """The rank whose first measured op raises `RuntimeError`."""
    duration_s: PositiveSeconds | None = None
    """Seconds after which each rank stops its measured ops, the stonewall."""
    # Sorted, because job ids hash the dump and set order follows PYTHONHASHSEED.
    require: Annotated[
        frozenset[Requirement],
        BeforeValidator(_split),
        PlainSerializer(sorted, return_type=list[Requirement]),
    ] = frozenset()
    """Requirements `setup` checks on every rank, also as text such as `root,fio`."""
    node_sweep: PositiveInt | None = None
    """Nodes per measured sub-phase, or None for all. The runner reads it by name."""
    tolerance_ns: Annotated[int, Field(ge=0, le=MAX_WAIT_NS)] = 100_000
    """How far a rank's median op may be from its sleep before `verify` fails."""


def _sleep_ns(rank: int, params: SleepParams) -> int:
    if rank == params.straggler_rank:
        return params.sleep_ns + params.straggler_sleep_ns
    return params.sleep_ns


class SleepScenario:
    """Ops that only sleep, to test the runner and the timing protocol."""

    name: ClassVar[str] = "selftest.sleep"
    version: ClassVar[int] = 2
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one sleep",
        synchronized=False,
        param_scale={
            "ops": "per_rank",
            "warmup_ops": "per_rank",
            "bytes_per_op": "per_rank",
        },
    )
    Params = SleepParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def phases(self, params: SleepParams) -> list[PhaseSpec]:
        stonewall_ns = None
        if params.duration_s is not None:
            stonewall_ns = round(params.duration_s * 10**9)
        sleep = PhaseSpec(
            "sleep", SpanKind.MEASURED, CachePolicy.AS_IS, params.ops, stonewall_ns
        )
        if params.warmup_ops == 0:
            return [sleep]
        warmup = PhaseSpec(
            "warmup", SpanKind.WARMUP, CachePolicy.AS_IS, params.warmup_ops
        )
        return [warmup, sleep]

    def setup(self, ctx: RunContext, params: SleepParams) -> None:
        self._op_ns: list[int] = []
        # No collective, because in a neighbor job's later passes only the victim's
        # ranks run setup. The runner fails every rank on the lowest failed rank.
        target = str(ctx.target)
        for name in sorted(params.require):
            met = requirement_met(name, target)
            if not met:
                raise missing_requirement(name, unknown=met is None)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: SleepParams, rec: Recorder
    ) -> None:
        rank = ctx.rank.rank
        fail = phase.kind is SpanKind.MEASURED and rank == params.fail_rank
        sleep_ns = _sleep_ns(rank, params)
        for _ in op_range(phase.iterations, phase, ctx):
            # Timed around the span, so the record's latencies hold only the sleep.
            start = ctx.clock.now_ns()
            with rec.op(params.bytes_per_op):
                if fail:
                    raise RuntimeError("selftest.sleep fails as fail_rank asks")
                ctx.sleep(sleep_ns)
            self._op_ns.append(ctx.clock.now_ns() - start)

    def verify(self, ctx: VerifyContext, params: SleepParams) -> None:
        """Record by `ctx.check` as wrong data this rank's median op, over every
        phase of this pass, when it is more than `tolerance_ns` from the sleep it
        asked for, which fails the run with `verify_mismatch`."""
        want, tolerance = _sleep_ns(ctx.rank.rank, params), params.tolerance_ns

        def judge(got: int) -> str | None:
            if abs(got - want) <= tolerance:
                return None
            return (
                f"median op took {got:,} ns for a {want:,} ns sleep, more than "
                f"tolerance_ns {tolerance:,} off"
            )

        ctx.check("verify").read(median_low(self._op_ns), judge)

    def teardown(self, ctx: RunContext, params: SleepParams) -> None:
        pass
