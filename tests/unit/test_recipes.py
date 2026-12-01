# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The cells that the recipes in `examples/plans/` share, so one run serves two
plans, and the p99 floor of a criterion whose op count `plan_warnings` cannot
check."""

from pathlib import Path

from prism_bench.plan.expand import expand, load_plan

ROOT = Path(__file__).resolve().parents[2]
RL = ROOT / "examples" / "plans" / "rl-fleet.yaml"
STAGE_IN = ROOT / "examples" / "plans" / "image-stage-in.yaml"
STORE = ROOT / "examples" / "plans" / "trajectory-store.yaml"
LOOP = ROOT / "examples" / "plans" / "research-loop.yaml"


def test_trajectory_segments_run_the_store_preset() -> None:
    """rl-fleet's trajectory-segments job is the reopen cell of trajectory-store.yaml's
    trajectory-store job on 4 nodes in place of 2."""
    store = next(
        p.spec
        for p in expand(load_plan(STORE), require_paths=False)
        if p.job == "trajectory-store" and p.spec.params["poll"] == "reopen"
    )
    segments = next(
        p.spec
        for p in expand(load_plan(RL), require_paths=False)
        if p.job == "trajectory-segments"
    )
    assert (segments.params, segments.ranks, store.ranks) == (store.params, 4, 16)


def test_stage_in_cell_shared() -> None:
    """rl-fleet's stage-in job is the image-stage-in cell at read_fraction 0.13 and
    4 ranks under the same job id in each repeat, on the same site, so one run
    serves both plans."""
    fleet = {
        p.spec.repeat_index: p.spec.job_id
        for p in expand(load_plan(RL), require_paths=False)
        if p.job == "stage-in"
    }
    cell = {
        p.spec.repeat_index: p.spec.job_id
        for p in expand(load_plan(STAGE_IN), require_paths=False)
        if (p.spec.params["read_fraction"], p.spec.ranks) == (0.13, 4)
    }
    assert sorted(fleet) == [0, 1, 2]
    assert fleet == cell
    sites = {
        plan.read_text(encoding="utf-8").splitlines()[0] for plan in (RL, STAGE_IN)
    }
    assert sites == {"# site: launch.ranks_per_node=1, every CPU to the rank"}


def test_research_loop_coordination_pools_a_p99() -> None:
    """The coordination job's visibility phase varies its op count by rank, so
    `plan_warnings` makes no claim. Each reader polls once per flush, so the
    readers, the ranks without a board, times `flushes` give the 100 ops a p99
    needs in every repeat."""
    spec = next(
        p.spec
        for p in expand(load_plan(LOOP), require_paths=False)
        if p.job == "coordination"
    )
    params = spec.params
    readers = spec.ranks - params.get("boards", 1)
    assert readers * params["flushes"] >= 100
