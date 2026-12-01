# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The rate profiles and slowest nodes, ranks, and ops of one measured repeat."""

from collections.abc import Sequence
from statistics import median
from typing import Literal, NamedTuple

from pydantic import BaseModel

from prism_bench.dashboard.catalog import IDLE_RANKS, IdleRanks, left_out_text
from prism_bench.summary import (
    EXPECTED_ERRNOS,
    SLOW_NODE_RATIO,
    NodeRow,
    PhaseRow,
    RankRow,
    SlowOpRow,
    StragglerRatioBasis,
    recorded_straggler_ratio_basis,
    slow_node,
)

_PROFILE_STEPS = 20
_SLOWEST = 5


class SlowNode(NamedTuple):
    """A node's label, rate, and ratio to its peers' median."""

    label: str
    rate: float
    ratio: float | None


class SlowRank(NamedTuple):
    """A working rank's rate and ratio to the lower median working rank's rate."""

    rank: int
    node: str
    rate: float
    ratio: float | None
    ops: int
    duration_ns: int


class IdleRank(NamedTuple):
    """An idle rank, with its node label and duration."""

    rank: int
    node: str
    duration_ns: int


class RecordedSlowOp(NamedTuple):
    """A recorded slow op with its rank and node label, or None for an unknown node."""

    rank: int
    node: str | None
    latency_ns: int
    errno: str | None


RankOmission = Literal["synchronized", "node_credited", "lockstep"]
"""Why a repeat's stragglers chart omits rank rates: its file bytes count once
per node, its ranks finish each op together, or its working ranks run each op
in a lockstep round. A node-credited repeat rates each node without dividing
by its working ranks. A lockstep repeat's working ranks share the round rate,
so it rates no node either."""


class Stragglers(BaseModel):
    """One repeat's 5% profiles of node and working rank ratios and its slowest
    five of each population. Rates use `unit`. When `ranks_omitted` names a
    reason, only nodes are profiled, and under `lockstep` no node is profiled or
    listed either and `slow_nodes` is 0. `slow_nodes` counts the nodes below the
    slow-node test's `slow_node_ratio`. `idle_nodes` counts the phase's nodes
    with no working rank. `first_idle_ranks` lists the first five idle ranks,
    by rank number.
    `slowest_ops` leaves out the ops whose errno `EXPECTED_ERRNOS` names for the
    phase, and is None when fio timed the phase, whose record keeps no slow ops.
    `left_out` says how many slow ops `slowest_ops` leaves out and why, as
    `left_out_text` words it, and is `""` when it leaves out none.
    """

    node_profile: list[float]
    rank_profile: list[float]
    slowest_nodes: list[SlowNode]
    slowest_ranks: list[SlowRank]
    first_idle_ranks: list[IdleRank]
    slowest_ops: list[RecordedSlowOp] | None
    left_out: str
    nodes: int
    ranks: int
    idle_ranks: int
    idle_nodes: int
    slow_nodes: int
    slow_node_ratio: float
    start_spread_ns: int
    exhausted_ranks: int | None
    straggler_ratio: float
    straggler_ratio_basis: StragglerRatioBasis
    unit: str
    ranks_omitted: RankOmission | None = None


def working_rank_rates(
    ranks: Sequence[RankRow], *, by_bytes: bool
) -> list[tuple[float, RankRow]]:
    """Return working ranks with their bytes or ops per ns, slowest first and
    by rank number on ties. Raises nothing for valid rank rows.
    """
    return sorted(
        (
            ((r.bytes if by_bytes else r.ops) / r.duration_ns, r)
            for r in ranks
            if r.ops > 0
        ),
        key=lambda pair: (pair[0], pair[1].rank),
    )


def rank_rate_ratios(ranked: Sequence[tuple[float, RankRow]]) -> list[float] | None:
    """Divide the sorted working rank rates by their lower median. Return None
    if the ranks are absent or the median is zero or less. Raises nothing."""
    if not ranked or (median := ranked[(len(ranked) - 1) // 2][0]) <= 0:
        return None
    return [rate / median for rate, _ in ranked]


def _profile(ratios: Sequence[float | None]) -> list[float]:
    values = [r for r in ratios if r is not None]
    if len(values) != len(ratios) or len(values) < 2:
        return []
    last = len(values) - 1
    return [values[round(i * last / _PROFILE_STEPS)] for i in range(_PROFILE_STEPS + 1)]


def kept_slow_ops(phase: PhaseRow, slow_ops: Sequence[SlowOpRow]) -> list[SlowOpRow]:
    """Return the slow ops of `phase` in order, leaving out each one whose errno
    `EXPECTED_ERRNOS` names for its scenario and phase. Raises nothing."""
    expected = EXPECTED_ERRNOS.get((phase.scenario, phase.phase), frozenset())
    return [o for o in slow_ops if o.errno not in expected]


def reduce_stragglers(
    phase: PhaseRow,
    ranks: Sequence[RankRow],
    nodes: Sequence[NodeRow],
    slow_ops: Sequence[SlowOpRow],
    unit: str,
    *,
    ranks_omitted: RankOmission | None = None,
) -> Stragglers:
    """Reduce an `all` phase and its rank, node, and slow op rows from one repeat.
    `unit` names the dashboard rate and selects bytes when it is `B/s`.
    `ranks_omitted` names why the repeat omits rank rates.
    A working rank ran ops, and on a B/s card other than `node_credited` of a part
    whose `IDLE_RANKS` row sets `zero_bytes_idle`, it moved bytes.
    Each node with working ranks contributes one rate, its rate per working rank.
    Under a `node_credited` omission, one rank carries the node's bytes, so the
    node's rate is its bytes over its longest working rank's duration.
    Under a `lockstep` omission, no node contributes a rate.
    Raises nothing for valid summary rows.
    """
    labels = {n.node: n.label for n in nodes}
    rank_labels = {r.rank: labels.get(r.node, f"node {r.node}") for r in ranks}
    by_bytes = unit == "B/s"
    idle_rule = IDLE_RANKS.get((phase.scenario, phase.phase), IdleRanks())
    rate_ranks = ranks
    if by_bytes and ranks_omitted != "node_credited" and idle_rule.zero_bytes_idle:
        rate_ranks = [r for r in ranks if r.bytes > 0]
    ranked = working_rank_rates(rate_ranks, by_bytes=by_bytes)
    by_node: dict[int, list[RankRow]] = {}
    for _, rank in ranked:
        by_node.setdefault(rank.node, []).append(rank)
    node_rates = sorted(
        (
            sum(r.bytes if by_bytes else r.ops for r in group)
            * 10**9
            / max(r.duration_ns for r in group)
            / (1 if ranks_omitted == "node_credited" else len(group)),
            node,
        )
        for node, group in by_node.items()
        if ranks_omitted != "lockstep"
    )
    node_median = median(rate for rate, _ in node_rates) if node_rates else 0.0
    node_order = [
        SlowNode(
            labels.get(node, f"node {node}"),
            rate,
            rate / node_median if node_median else None,
        )
        for rate, node in node_rates
    ]
    listed = [] if ranks_omitted is not None else ranked
    working = {r.rank for _, r in ranked}
    idle = sorted((r for r in ranks if r.rank not in working), key=lambda r: r.rank)
    ratios: Sequence[float | None] = rank_rate_ratios(listed) or [None] * len(listed)
    kept = kept_slow_ops(phase, slow_ops)
    return Stragglers(
        node_profile=_profile([n.ratio for n in node_order]),
        rank_profile=_profile(ratios),
        slowest_nodes=node_order[:_SLOWEST],
        slowest_ranks=[
            SlowRank(
                r.rank, rank_labels[r.rank], rate * 1e9, ratio, r.ops, r.duration_ns
            )
            for (rate, r), ratio in zip(listed[:_SLOWEST], ratios[:_SLOWEST])
        ],
        first_idle_ranks=[
            IdleRank(r.rank, rank_labels[r.rank], r.duration_ns)
            for r in idle[:_SLOWEST]
        ],
        slowest_ops=None
        if phase.latency_method == "fio_histogram"
        else [
            RecordedSlowOp(o.rank, rank_labels.get(o.rank), o.latency_ns, o.errno)
            for o in sorted(
                kept,
                key=lambda o: (-o.latency_ns, o.rank, o.op_index),
            )[:_SLOWEST]
        ],
        left_out=left_out_text(phase.scenario, phase.phase, len(slow_ops) - len(kept)),
        nodes=len(nodes),
        ranks=len(ranks),
        idle_ranks=len(idle),
        idle_nodes=sum(n.node not in by_node for n in nodes),
        slow_nodes=sum(slow_node(n.rate, node_median) for n in node_order),
        slow_node_ratio=float(SLOW_NODE_RATIO),
        start_spread_ns=phase.start_spread_ns,
        exhausted_ranks=phase.exhausted_ranks,
        straggler_ratio=phase.straggler_ratio,
        straggler_ratio_basis=recorded_straggler_ratio_basis(phase, ranks),
        unit=unit,
        ranks_omitted=ranks_omitted,
    )
