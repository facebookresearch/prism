# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""What the agent swarm scenarios share: `evaluator_ranks`, which places the ranks
that judge in `swarm.publish` and `swarm.eventlog`, `assign_attempts`, which deals
the attempts of `swarm.publish` and `swarm.checkout` to the ranks that judge them,
and `stonewall_ns`, which turns `duration_s` into a phase's stonewall. Each scenario
lives in its own `swarm_<leaf>` module and is judged with the `coord` promise table."""

from __future__ import annotations

from collections.abc import Sequence

from prism_bench.scenarios.coord import Pairing, cross_readers


def evaluator_ranks(
    world_size: int, local_world_size: int, evaluators: int, placement: Pairing
) -> list[int]:
    """Return the sorted ranks that evaluate among `world_size` ranks that sit on
    nodes in blocks of `local_world_size`, for `evaluators` below `world_size`.

    Under `cross_node` evaluator k takes the highest free rank of node
    `num_nodes - 1 - k % num_nodes`, so the evaluators of each node differ in
    number by at most one, and with 2 or more evaluators on 2 or more nodes every
    publisher has one on another node. Under `same_node` the last `evaluators` ranks
    evaluate, which `cross_node` also gives on 1 node, at 1 rank per node, and for
    1 evaluator. Rank 0 stays a publisher. Raises nothing."""
    if placement == "same_node":
        return list(range(world_size - evaluators, world_size))
    nodes = world_size // local_world_size
    return sorted(
        (nodes - 1 - k % nodes) * local_world_size + local_world_size - 1 - k // nodes
        for k in range(evaluators)
    )


def assign_attempts(
    publishers: Sequence[int],
    attempts: int,
    evaluators: Sequence[int],
    local_world_size: int,
    placement: Pairing,
) -> dict[int, list[tuple[int, int]]]:
    """Return the `(publisher, n)` attempts each evaluator reads in `evaluate`, with a
    key for every evaluator. Attempt k of the `(publisher, n)` pairs, in publisher
    then `n` order, goes to entry `k % len(judges)` of the evaluators that judge its
    publisher by `cross_readers`, which must hold at least one."""
    plan: dict[int, list[tuple[int, int]]] = {e: [] for e in evaluators}
    k = 0
    for p in publishers:
        judges = cross_readers(p, evaluators, local_world_size, placement)
        for n in range(attempts):
            plan[judges[k % len(judges)]].append((p, n))
            k += 1
    return plan


def stonewall_ns(duration_s: float | None) -> int | None:
    """Return the `PhaseSpec.stonewall_ns` of `duration_s` seconds, None for None."""
    return None if duration_s is None else round(duration_s * 10**9)
