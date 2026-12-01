# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A difference criterion over as many draws as the active hypothesis profile
makes, 50 in the unit suite (`unit_examples`): `observed` is exactly the job's aggregate minus the baseline target's, and
swapping the two sides negates it."""

from collections.abc import Callable, Sequence
from datetime import timedelta
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st
from support.examples import unit_examples
from support.records import with_facts

from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import RunRecord

RECORDS = Path(__file__).resolve().parents[1] / "fixtures" / "records"
BASE = with_facts(
    RunRecord.model_validate_json((RECORDS / "rate-10gbps.json").read_text())
)
AGGREGATES: dict[str, Callable[[Sequence[int]], int]] = {
    "min": min,
    "median": lambda v: sorted(v)[(len(v) - 1) // 2],
    "max": max,
}


def _observed(aggregate: str, own: list[int], base: list[int]) -> float | None:
    """Judge one data.write cell on target a against target b, each repeat's p50
    taken from `own` and `base`, and return the criterion's `observed`."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "difference",
            "intent": "bound a difference",
            "targets": {"a": "/mnt/a", "b": "/mnt/b"},
            "jobs": [
                {
                    "name": "w",
                    "scenario": "data.write",
                    "target": "a",
                    "ranks": 1,
                    "repeat": len(own),
                    "params": {"file_size": 10_000_000, "files_per_rank": 1000},
                }
            ],
            "criteria": [
                {
                    "job": "w",
                    "phase": "write-10000000",
                    "metric": "latency.p50_ns",
                    "op": "<=",
                    "value": 0,
                    "unit": "ns",
                    "aggregate": aggregate,
                    "baseline_target": "b",
                    "compare": "difference",
                }
            ],
        }
    )
    phase = BASE.phases[0]
    records = []
    for p in expand(plan):
        p50 = (own if p.target == "a" else base)[p.spec.repeat_index]
        latency = phase.latency.model_copy(update={"p50_ns": p50})
        update = {
            "run_id": p.spec.job_id,
            "job_id": p.spec.job_id,
            "finished_at": BASE.finished_at + timedelta(minutes=1),
            "phases": [phase.model_copy(update={"latency": latency})],
        }
        records.append(BASE.model_copy(update=update))
    [result] = evaluate(plan, records).results
    return result.observed


P50 = st.integers(min_value=1, max_value=10**12)


@unit_examples(50)
@given(
    st.lists(st.tuples(P50, P50), min_size=1, max_size=5),
    st.sampled_from(sorted(AGGREGATES)),
)
def test_difference_of_aggregates(repeats: list[tuple[int, int]], agg: str) -> None:
    own = [a for a, _ in repeats]
    base = [b for _, b in repeats]
    want = AGGREGATES[agg](own) - AGGREGATES[agg](base)
    assert _observed(agg, own, base) == want
    assert _observed(agg, base, own) == -want
