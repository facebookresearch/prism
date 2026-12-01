# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Run a sleep job that keeps a raw document for each victim pass,
or for its one phase without a neighbor."""

from pathlib import Path
from unittest.mock import patch

from prism_bench.clock import FakeClock
from prism_bench.errors import PrismError
from prism_bench.measure import Recorder
from prism_bench.plan.model import JobSpec, NeighborSpec
from prism_bench.runner import run_job
from prism_bench.scenarios.base import PhaseSpec, RunContext
from prism_bench.scenarios.selftest import SleepParams, SleepScenario
from support.ranks import run_thread_ranks


def run_sleep_with_raw(
    target: Path,
    *,
    with_neighbor: bool = True,
    expected_codes: dict[int, int] | None = None,
) -> tuple[Path, dict[int, str]]:
    """Check each rank's exit code. Return the output directory and raised error kinds."""
    victim_sleep_ns = 1000
    params = {"sleep_ns": victim_sleep_ns, "duration_s": 0.0001}
    neighbor = (
        NeighborSpec(
            ranks=1,
            scenario="selftest.sleep",
            params={"sleep_ns": 2000},
            lead_s=0.00001,
            tail_s=0.00001,
        )
        if with_neighbor
        else None
    )
    ranks = 2 if with_neighbor else 1
    job = JobSpec(
        job_id="0123456789ab",
        scenario="selftest.sleep",
        params=params,
        target=str(target),
        ranks=ranks,
        repeat_index=0,
        neighbor=neighbor,
    )
    out = target / "out"
    run_phase = SleepScenario.run_phase
    calls = 0

    def keep(
        self: SleepScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        p: SleepParams,
        rec: Recorder,
    ) -> None:
        nonlocal calls
        run_phase(self, phase, ctx, p, rec)
        if p.sleep_ns == victim_sleep_ns:
            calls += 1
            ctx.keep_raw(phase.name, {"call": calls})

    raised: dict[int, str] = {}

    def rank_main(rank: int, rdzv: str) -> int:
        clock = FakeClock()
        try:
            return run_job(
                job.scenario,
                str(target),
                params,
                out,
                environ={
                    "PRISM_RANK": str(rank),
                    "PRISM_WORLD_SIZE": str(ranks),
                    "PRISM_LOCAL_RANK": "0",
                    "PRISM_LOCAL_WORLD_SIZE": "1",
                    "PRISM_RDZV": rdzv,
                },
                job=job,
                clock=clock,
                sleep=clock.advance,
            )
        except PrismError as err:
            raised[rank] = err.kind.value
            return err.kind.exit_code

    with patch.object(SleepScenario, "run_phase", keep):
        assert run_thread_ranks(ranks, rank_main) == (
            dict.fromkeys(range(ranks), 0) if expected_codes is None else expected_codes
        )
    return out, raised
