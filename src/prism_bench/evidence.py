# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Decide whether a record's evidence is complete enough to judge. A value is either
known or an `Unknown` with a reason from a fixed list, and the three predicates
here are the only places that decide completeness for client facts, raw agent
files, and CPU allocation, `known_allocation` is the one rule that reads the
last, rank by rank, and `allocation_confound` the one rule that compares two
sides' allocations (docs/summary.md, "Unknown evidence"). `with_cpu_policy`
joins the CPU policy readings of a site's collector to the raw docs, and
`policy_verdict` decides whether they give the allocation hidden above a
cgroup namespace root, or which check failed, over the phase's `work_window`
with each reading's time moved to the record's clock by `record_time`, and
whether the limits held for the whole record: the collector states it for the
levels it read, the rank's own record of writes for the levels below them
that it watched from inside the job, and its record of moves that the rank
stayed in its own cgroup."""

from __future__ import annotations

import posixpath
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

if TYPE_CHECKING:
    # record.py imports plan.model, which imports plan.evaluate, which imports
    # this module, so a runtime import here would be circular.
    from prism_bench.record import PhaseRecord, RunRecord
    from prism_bench.remote.policy import PolicyReading

Reason = Literal["not recorded", "not readable", "not run", "not applicable"]
"""Why a value is unknown: the record lacks it, its source could not be read, the
work that gives it did not run, or it has no meaning for this run."""

CLIENT_FACTS = ("cpu_model", "cpus", "kernel")
"""The `NodeFacts` fields that make two clients the same client."""
ARCH_ONLY = ("platform.processor", "platform.machine")
"""The `NodeFacts.sources` of a `cpu_model` that names only the architecture,
such as `arm` or `riscv64`, which a record shows but no comparison trusts."""
CLIENT_MODULES: dict[str, tuple[str, ...]] = {
    "nfs": ("nfs", "nfsv3", "nfsv4", "sunrpc", "rpcrdma"),
    "lustre": ("lnet", "ptlrpc", "lustre"),
}
"""The kernel modules of the NFS client and of the Lustre client, whose identity
`node_facts` records. A comparison counts a client's modules only for a target
that the client serves, as `record_clients` names them."""

AGENT_SCENARIOS = frozenset({"agent.session", "agent.tools"})
"""The agent scenarios, whose steady cells the capacity tables judge, each
agent being one process that loops over its steps or turns."""

RAW_PHASES: dict[str, tuple[str, ...]] = {
    "agent.session": ("steady",),
    "agent.tools": ("steady",),
    "swarm.board": ("visibility", "race"),
    "coord.visibility": ("visibility",),
    "coord.replace": ("replace",),
}
"""The phases, by scenario, whose raw side files `r<rank>-<phase>.json` `prism
report` reads and `build_summary` summarizes in `cells`, by kind: a phase of
an episode, such as `steady-1` of an agent scenario with `episodes` above 1,
is of its kind's, as `raw_phase` reads it."""

CAVEAT_RAW_PHASES: dict[str, tuple[str, ...]] = {"agent.session": ("cleanup",)}
"""The phases, by scenario and kind as in `RAW_PHASES`, whose raw side files
`prism report` reads only for the caveats of their rows, so no reader of
`RAW_PHASES` takes them for measured raw phases."""

CELL_RAW_PHASES: dict[str, tuple[str, ...]] = {
    "workflow.git_clone": ("status",),
    "workflow.python_import": ("import",),
}
"""The phases, by scenario and kind as in `RAW_PHASES`, whose raw side files
`prism report` reads only for the index and herd fields of their cells
(docs/summary.md, `cells`), so no reader of `RAW_PHASES` takes them for
measured raw phases."""


def raw_phase(
    scenario: str, phase: str, table: Mapping[str, tuple[str, ...]] = RAW_PHASES
) -> bool:
    """Whether `phase` of `scenario` is of a kind that `table` names: the
    name itself, or the name less a `-<episode>` suffix of digits, so
    `steady-0` is a `steady` phase and `op-read` is not. Raises nothing."""
    kind, _, episode = phase.partition("-")
    kinds = table.get(scenario, ())
    return phase in kinds or (episode.isdigit() and kind in kinds)


def fs_client(fs_type: str) -> str | None:
    """Return the `CLIENT_MODULES` client that serves a target on `fs_type`: `nfs`
    for `nfs` or `nfs4` and `lustre` for `lustre`. None for another filesystem,
    such as ext4, which uses none of their modules. Raises nothing."""
    client = "nfs" if fs_type == "nfs4" else fs_type
    return client if client in CLIENT_MODULES else None


def record_clients(r: RunRecord) -> list[str]:
    """Return the sorted `fs_client` clients that serve a target of `r`. Raises
    nothing."""
    return sorted(
        {c for t in r.targets or [r.target] if (c := fs_client(t.fs_type)) is not None}
    )


class Unknown(NamedTuple):
    """A value that the evidence does not give, named by `what`, with its reason."""

    what: str
    reason: Reason

    def __str__(self) -> str:
        return f"{self.what} {self.reason}"


def client_facts_gap(r: RunRecord) -> Unknown | None:
    """Return None when `r` holds exactly one `NodeFacts` per node, nodes 0 to
    `ranks.num_nodes - 1`, each with every `CLIENT_FACTS` field known. Else return
    why not: `not recorded` for missing, empty, short, or repeated entries, and
    `not readable` for a null field, which a node writes when it cannot read the
    file, or for a `cpu_model` from an `ARCH_ONLY` source, which names the
    architecture and not the CPU, so two different CPUs give the same value.
    Raises nothing."""
    facts = r.node_facts or []
    if sorted(f.node for f in facts) != list(range(r.ranks.num_nodes)):
        return Unknown("node_facts", "not recorded")
    if any(getattr(f, k) is None for f in facts for k in CLIENT_FACTS):
        return Unknown("node_facts", "not readable")
    if any((f.sources or {}).get("cpu_model") in ARCH_ONLY for f in facts):
        return Unknown("node_facts", "not readable")
    return None


def missing_ranks(
    docs: Sequence[Mapping[str, Any] | None],
    ranks: Iterable[int],
    agents: int | None = None,
) -> list[int]:
    """Return, ascending, each rank of `ranks`, the ranks that must write a raw
    doc, whose doc in `docs`, indexed by rank, is absent or, when `agents` is
    given, does not list exactly `agents` counts in `agent_ops`. A repeat with
    any such rank gives no fairness, cap hit, scaling, or pooled poll evidence,
    because the missing rank may hold the slowest agent, the one at the cap, or
    the reader that timed out. Raises nothing."""
    return [
        i
        for i in sorted(ranks)
        if (d := docs[i] if i < len(docs) else None) is None
        or (agents is not None and len(d.get("agent_ops", [])) != agents)
    ]


def quota_cpus(cpu_max: Mapping[str, Any] | None) -> float | None:
    """Return the CPUs that one `cpu.max` allows, its quota over its period, or
    None when it has no quota (`max`) or was not read. Raises nothing."""
    if not cpu_max or cpu_max["quota_us"] is None:
        return None
    return float(cpu_max["quota_us"] / cpu_max["period_us"])


NO_CGROUP = "no cgroup"
"""The caveat of a rank on a host without cgroups, `cgroup_layout` `none`."""
V1_QUOTA = "cgroup v1 quota read"
"""The caveat of a rank whose quota came from cgroup v1, `quota_cgroup` `v1`."""


def _no_cgroup(cpu: Mapping[str, Any]) -> bool:
    return cpu.get("cgroup_layout") == "none"


def effective_cpus(limits: Sequence[Mapping[str, Any] | None]) -> float | Unknown:
    """Return the least over the ranks' raw `cpu` docs `limits`, None for a rank's
    doc without one, of each rank's allowed CPUs and the quota CPUs of its cgroup
    and of each ancestor cgroup it read. A rank on a host without cgroups,
    `cgroup_layout` `none`, has no quota, so its allowed CPUs alone bound it.
    Return `Unknown` `not recorded` when there is no doc or a rank has none, and
    `not readable` when a rank on a host with cgroups did not read its own
    `cpu_max`, because an unread quota may be below the affinity. An unread ancestor
    leaves the value to `own_cgroup_only`. Raises nothing."""
    if not limits or None in limits:
        return Unknown("effective_cpus", "not recorded")
    known = [c for c in limits if c is not None]
    if any(c.get("cpu_max") is None and not _no_cgroup(c) for c in known):
        return Unknown("effective_cpus", "not readable")
    return min(_rank_cpus(c) for c in known)


def _rank_cpus(cpu: Mapping[str, Any]) -> float:
    quotas = [cpu["cpu_max"], *cpu.get("cpu_max_ancestors", [])]
    found = [q for q in map(quota_cpus, quotas) if q is not None]
    return float(min([cpu["allowed_cpus"], *found]))


def own_cgroup_only(limits: Sequence[Mapping[str, Any] | None]) -> bool:
    """Whether some rank's `cpu` doc in `limits`, None for a rank without one, did
    not read the `cpu.max` of every ancestor cgroup, so `effective_cpus` bounds the
    allocation by the rank's own cgroup only, as for a doc written before
    ancestors were read or inside a cgroup namespace. A rank on a host without
    cgroups has no ancestor to read. Raises nothing."""
    return any(
        "cpu_max_ancestors" not in c or None in c["cpu_max_ancestors"]
        for c in limits
        if c is not None and not _no_cgroup(c)
    )


def cgroup_caveats(limits: Sequence[Mapping[str, Any] | None]) -> list[str]:
    """Return, sorted, the caveats that name where the ranks' raw `cpu` docs
    `limits`, None for a rank's doc without one, took their allocation from:
    `NO_CGROUP` when a rank's host has no cgroups, and `V1_QUOTA` when a rank
    read its quota from cgroup v1. A quota read from cgroup v2, wherever the host
    mounts other hierarchies, and a quota not read add nothing. Raises nothing."""
    found = set()
    for c in limits:
        if c is not None and _no_cgroup(c):
            found.add(NO_CGROUP)
        if c is not None and c.get("quota_cgroup") == "v1":
            found.add(V1_QUOTA)
    return sorted(found)


def ancestor_unread(limits: Sequence[Mapping[str, Any] | None]) -> bool:
    """Whether some rank's `cpu` doc in `limits`, None for a rank without one, has
    `cgroup_ns_root` false, so its mount point was the root cgroup of its
    hierarchy and no cgroup was hidden, and yet holds None in
    `cpu_max_ancestors`: an ancestor whose quota could not be read. Raises nothing."""
    return any(
        c is not None
        and c.get("cgroup_ns_root") is False
        and None in c.get("cpu_max_ancestors", [])
        for c in limits
    )


def hidden_bounds(
    limits: Sequence[Mapping[str, Any] | None],
) -> tuple[float, ...] | None:
    """Return each rank's CPUs, in rank order, as `known_allocation` would read
    them from the ranks' `cpu` docs `limits`, as upper bounds of a configured
    allocation hidden above a cgroup namespace root: some rank's
    `cpu_max_ancestors` ends with None, the shape a rank writes when the cgroups
    above its namespace root cannot be seen, and so does a doc of a build that
    did not record `cgroup_ns_root`. Return None when `effective_cpus` is
    `Unknown`, no rank's doc has that shape, or `ancestor_unread` holds, which
    a doc whose `cgroup_ns_root` is false and whose list holds None gives,
    since an unread file below the host's root cgroup is no namespace, and
    when `policy_cpus` gives the allocation. Else the allocation stays unknown,
    as `known_allocation` decides. Raises nothing."""
    hidden = any(
        c is not None and c.get("cpu_max_ancestors", [{}])[-1:] == [None]
        for c in limits
    )
    if (
        isinstance(effective_cpus(limits), Unknown)
        or not hidden
        or ancestor_unread(limits)
        or policy_cpus(limits) is not None
    ):
        return None
    return tuple(_rank_cpus(c) for c in limits if c is not None)


def hidden_bound(limits: Sequence[Mapping[str, Any] | None]) -> float | None:
    """Return the least of `hidden_bounds` of `limits`, the bound of a cell whose
    value is `effective_cpus`, or None when `hidden_bounds` gives None. Raises
    nothing."""
    bounds = hidden_bounds(limits)
    return None if bounds is None else min(bounds)


LIMITS_CHANGED = "cgroup limits changed"
"""The caveat of a phase where some rank's own reads of its cgroup limits
differ: `limits_held` false in its `cpu` doc, which a rank writes when its
reads around the phase differ from each other or from its read in setup."""


def limits_changed(limits: Sequence[Mapping[str, Any] | None]) -> str | None:
    """Return why the ranks' `cpu` docs `limits`, None for a rank without one,
    show that a limit changed during the phase, or None when none does:
    `LIMITS_CHANGED` when a rank's `limits_held` is false, else `cpu_policy
    <reason>` for the first rank whose `cpu_policy` verdict has a reason of
    `CHANGE_REASONS`, since its readings then contradict the limits the rank
    read. A doc without `limits_held`, as an older build writes, and a verdict
    whose readings are only missing or incomplete show no change. Raises
    nothing."""
    known = [c for c in limits if c is not None]
    if any(c.get("limits_held") is False for c in known):
        return LIMITS_CHANGED
    found = [
        v["reason"]
        for c in known
        if (v := c.get("cpu_policy")) and v["reason"] in CHANGE_REASONS
    ]
    return f"cpu_policy {found[0]}" if found else None


Allocation = tuple[tuple[float, Hashable], ...]
"""One record's CPU allocation: each rank's CPUs, as `known_allocation` reads
them, with its client, the `CLIENT_FACTS` of its node, sorted, so ranks in
another order on the same CPUs of the same nodes are the same allocation."""


def known_allocation(
    slots: Sequence[Mapping[str, Any] | None],
) -> tuple[float, ...] | None:
    """Return the CPU allocation of each rank, in rank order, that the raw docs
    `slots` of one repeat's phase, one per rank and None for a rank without a
    readable file, give: the rank's allowed CPUs and the quota CPUs of its cgroup
    and of each ancestor cgroup it read, as `effective_cpus` bounds them, or,
    when `own_cgroup_only` holds, what `policy_cpus` gives. Return None when
    the allocation is unknown: `effective_cpus` is `Unknown`, which a missing
    rank, a doc without `cpu`, or an unread `cpu_max` gives, or
    `own_cgroup_only` holds and `policy_cpus` gives None, or `limits_changed`
    finds a change, since the limits a rank read then did not hold for the
    whole phase. The summary's comparisons, its sweeps, and `evaluate` read an
    `agent.session` record through this rule, rank by rank, because a least
    value over ranks reads ranks on 8 and 64 CPUs as ranks on 8 and 8.
    Throttled time and CPU use never enter it. Raises nothing."""
    limits = [None if d is None else d.get("cpu") for d in slots]
    if isinstance(effective_cpus(limits), Unknown) or limits_changed(limits):
        return None
    if own_cgroup_only(limits):
        return policy_cpus(limits)
    return tuple(_rank_cpus(c) for c in limits if c is not None)


def record_allocation(
    r: RunRecord, p: PhaseRecord, slots: Sequence[Mapping[str, Any] | None]
) -> Allocation | None:
    """Return the `Allocation` of phase `p` of record `r` from its raw docs
    `slots`, each rank's `known_allocation` paired with the `CLIENT_FACTS` of
    the node that `p.per_rank` puts it on, None for a node without facts, or
    None when the allocation is unknown. Raises nothing."""
    cpus = known_allocation(slots)
    if cpus is None:
        return None
    node = {k.rank: k.node for k in p.per_rank}
    facts = node_clients(r.node_facts or [])
    return allocation(cpus, [facts.get(node.get(i, -1)) for i in range(len(cpus))])


def node_clients(facts: Iterable[Any]) -> dict[int, tuple[Any, ...]]:
    """Return the `CLIENT_FACTS` of each `NodeFacts` of `facts`, by node. Raises
    nothing."""
    return {f.node: tuple(getattr(f, k) for k in CLIENT_FACTS) for f in facts}


def allocation(cpus: Sequence[float], clients: Sequence[Hashable]) -> Allocation:
    """Return the `Allocation` of a record whose rank i ran on `cpus[i]` CPUs on a
    client of `clients[i]`. Raises nothing."""
    return tuple(sorted(zip(cpus, clients, strict=True), key=repr))


EFFECTIVE_CPUS_UNKNOWN = "effective_cpus unknown"
"""The client confound of an A/B of a `CLIENT_BOUND` scenario where a side's CPU
allocation is unknown, so a ratio may compare two allocations."""
ALLOCATION_HINT = (
    "to decide it, run where every cgroup limit is visible, on bare metal or in "
    "a container that shares the host's cgroup namespace, or configure a "
    "cpu_policy collector and give its site profile to prism report as --site "
    "(docs/remote.md#cpu-policy)"
)
"""How to make an A/B that `EFFECTIVE_CPUS_UNKNOWN` leaves inconclusive
decidable, which its reason states after it."""
UNVERIFIED = "collector unverified without --site"
"""The warning of a `cpu_policy` verdict whose readings no site profile ties
to a collector, so they give no hidden allocation."""
EFFECTIVE_CPUS_DIFFERS = "effective_cpus differs"
"""The start of the client confound of an A/B of a `CLIENT_BOUND` scenario whose
sides ran with different known CPU allocations, so a ratio measures the
allocations as much as the filesystem."""


def allocation_confound(
    a: Sequence[Allocation | None], b: Sequence[Allocation | None]
) -> str | None:
    """Return why the records of side `a` and side `b`, each an `Allocation` or
    None when its allocation is unknown, did not run on the same CPU allocations,
    or None when they did. The sides compare by `shares`, how often each value
    occurs over a side's records, never by the set of values, because a median
    over 4, 8, and 8 CPUs against one over 4, 4, and 8 compares the allocations as
    much as the filesystem. The reason is `EFFECTIVE_CPUS_UNKNOWN` when a record's
    allocation is unknown, `EFFECTIVE_CPUS_DIFFERS: <a> vs <b>` when the least
    CPUs of a rank of each record make up different shares of the two sides,
    each side in `share_text`, `EFFECTIVE_CPUS_DIFFERS by rank: <a> vs <b>` when
    they do not but the records' ranks do, each record as its ranks' CPUs in
    order joined by `/`, such as `8/64 vs 8/8`, and `EFFECTIVE_CPUS_DIFFERS by
    client` when each allocation's CPUs and each client make up the same share
    of both sides but the sides pair them differently. Clients whose shares
    differ are the client confound's to name, not this rule's. A side with no
    record, beside one with records, gives no allocation, so it is unknown too.
    Raises nothing."""
    if None in a or None in b or (not a) != (not b):
        return EFFECTIVE_CPUS_UNKNOWN
    mine = [x for x in a if x is not None]
    theirs = [x for x in b if x is not None]
    least = [[min(c for c, _ in x) for x in side] for side in (mine, theirs)]
    if shares(least[0]) != shares(least[1]):
        return (
            f"{EFFECTIVE_CPUS_DIFFERS}: {share_text(least[0])} vs "
            f"{share_text(least[1])}"
        )
    ranks = [
        ["/".join(sorted((f"{c:g}" for c, _ in x), key=float)) for x in side]
        for side in (mine, theirs)
    ]
    if shares(ranks[0]) != shares(ranks[1]):
        return (
            f"{EFFECTIVE_CPUS_DIFFERS} by rank: {share_text(ranks[0])} vs "
            f"{share_text(ranks[1])}"
        )
    clients = [
        [tuple(sorted((c for _, c in x), key=repr)) for x in side]
        for side in (mine, theirs)
    ]
    if shares(mine) != shares(theirs) and shares(clients[0]) == shares(clients[1]):
        return f"{EFFECTIVE_CPUS_DIFFERS} by client"
    return None


NodeAllocation = tuple[tuple[float, ...], ...]
"""One record's `known_allocation` split into nodes in local rank order."""


def node_allocation_confound(
    a: Sequence[NodeAllocation | None], b: Sequence[NodeAllocation | None]
) -> str | None:
    """Return why the shared records' node allocations `a` and the controls'
    `b` differ, or None when they agree. An unknown allocation on either side,
    or a side with no record beside one with records, gives
    `EFFECTIVE_CPUS_UNKNOWN`. When the controls' node tuples differ, the reason
    names them with their counts. Otherwise it counts the shared nodes whose
    tuples differ from the control's in any repeat, out of the total node count.
    It compares the control's tuple with `share_text` of one name per differing
    node, its distinct differing tuples sorted and joined by `or`. Raises nothing."""
    if None in a or None in b or (not a) != (not b):
        return EFFECTIVE_CPUS_UNKNOWN
    controls = [cpus for record in b if record is not None for cpus in record]
    distinct = set(controls)

    def words(cpus: tuple[float, ...]) -> str:
        return "/".join(f"{c:g}" for c in cpus)

    if len(distinct) > 1:
        return (
            f"{EFFECTIVE_CPUS_DIFFERS} by node: node-local "
            f"{share_text([words(cpus) for cpus in controls])}"
        )
    if not distinct:
        return None
    (control,) = distinct
    different: dict[int, set[tuple[float, ...]]] = {}
    for record in a:
        for node, cpus in enumerate(record or ()):
            if cpus != control:
                different.setdefault(node, set()).add(cpus)
    if not different:
        return None
    count = len(different)
    nodes = max(len(record) for record in a if record is not None)
    shared = share_text(
        [
            " or ".join(words(cpus) for cpus in sorted(tuples))
            for tuples in different.values()
        ]
    )
    return (
        f"{EFFECTIVE_CPUS_DIFFERS} on {count:,} of {nodes:,} nodes "
        f"({shared} vs {words(control)})"
    )


STOP_DIFFERS = "stop differs"
"""The start of the stop confound of an A/B whose sides' phases did not end
alike."""


def stop_confound(a: Sequence[str], b: Sequence[str]) -> str | None:
    """Return why side `a` and side `b`, the stops of their records' phases as
    `evaluate.phase_stop` words them, did not end alike, `STOP_DIFFERS: <a> vs
    <b>`, each side in `share_text`, or None when each stop makes up the same
    share of both sides, because a phase that ran out of work covers other
    seconds than one that the stonewall ended. Raises nothing."""
    if shares(a) == shares(b):
        return None
    return f"{STOP_DIFFERS}: {share_text(a)} vs {share_text(b)}"


def node_toolchains(r: RunRecord) -> list[str]:
    """Return the known `tools_digest` of each node of `r`, in node order."""
    return [d for _, d in node_digests(r) if d is not None]


def node_digests(r: RunRecord) -> list[tuple[tuple[Any, ...], str | None]]:
    """Return the client facts and `tools_digest` of each node of `r` with a
    digest or a nonempty tool list, in node order. A node that lists tools
    without a digest has an unknown toolchain."""
    return [
        (tuple(getattr(f, k) for k in CLIENT_FACTS), f.tools_digest)
        for f in r.node_facts or []
        if f.tools_digest is not None or f.tools
    ]


TOOLS_DIGEST_DIFFERS = "tools_digest differs"
"""The start of the toolchain confound of an A/B whose sides' nodes ran
different tool binaries or C libraries."""

TOOLS_DIGEST_UNKNOWN = "tools_digest unknown"
"""The toolchain confound when both sides list tools and a node's digest is unknown."""


def toolchain_confound(
    a: Sequence[tuple[Hashable, str | None]], b: Sequence[tuple[Hashable, str | None]]
) -> str | None:
    """Compare the `(client, tools_digest)` pairs of sides `a` and `b` from
    `node_digests`. Return None when either side has no node that lists tools,
    then `TOOLS_DIGEST_UNKNOWN` when any node on either side has a None digest.
    With known digests, return
    `TOOLS_DIGEST_DIFFERS: <a> vs <b>`, each side's digests in `share_text`, when
    each digest makes up a different share of the two sides' nodes, and
    `TOOLS_DIGEST_DIFFERS by client` when the digests and the clients each make
    up the same shares of both sides but the sides pair them differently.
    Clients whose shares differ are the client confound's to name, not this
    rule's. Return None otherwise. Raises nothing."""
    if not a or not b:
        return None
    mine, theirs = ([d for _, d in side if d is not None] for side in (a, b))
    if len(mine) != len(a) or len(theirs) != len(b):
        return TOOLS_DIGEST_UNKNOWN
    if shares(mine) != shares(theirs):
        return f"{TOOLS_DIGEST_DIFFERS}: {share_text(mine)} vs {share_text(theirs)}"
    clients = [[c for c, _ in side] for side in (a, b)]
    if shares(a) != shares(b) and shares(clients[0]) == shares(clients[1]):
        return f"{TOOLS_DIGEST_DIFFERS} by client"
    return None


def share_text(values: Sequence[float | str]) -> str:
    """Return how one side of an A/B names the values of its records: its one
    value, such as `8` or `duration`, or each value in order with how many of
    its records hold it, such as `4 (1 of 3) + 8 (2 of 3)`, so two sides that
    `shares` tells apart never read alike. Raises nothing."""
    counts = sorted(Counter(values).items())
    words = [f"{v:g}" if isinstance(v, float) else v for v, _ in counts]
    if len(counts) == 1:
        return words[0]
    return " + ".join(f"{w} ({n} of {len(values)})" for w, (_, n) in zip(words, counts))


def shares(values: Sequence[Hashable]) -> dict[Hashable, Fraction]:
    """Return the share of `values` that each distinct value makes up, so `x, y`
    and `x, x, y, y` have equal shares and `x, x, y` and `x, y, y` do not. Raises
    nothing."""
    return {v: Fraction(n, len(values)) for v, n in Counter(values).items()}


PolicyReason = Literal[
    "reading missing",
    "collector failed",
    "collector timed out",
    "output invalid",
    "collector mismatch",
    "cgroup not bound",
    "top level not host root",
    "chain incomplete",
    "value unreadable",
    "identity changed",
    "quota changed",
    "cpuset changed",
    "chain mismatch",
    "namespace root mismatch",
    "burst",
    "clock unbounded",
    "not bracketed",
    "policy changed between readings",
]
"""Why a rank's CPU policy readings do not give its allocation, the first check
of `policy_verdict` that fails."""

CHANGE_REASONS: frozenset[PolicyReason] = frozenset(
    {
        "identity changed",
        "quota changed",
        "cpuset changed",
        "namespace root mismatch",
        "burst",
        "policy changed between readings",
    }
)
"""The `PolicyReason`s that show the limits differ from those the rank read or
changed while it ran, as against readings that are missing or incomplete."""

OWN_WRITTEN = "cgroup limit written during the run"
"""Why a rank's limits are not proved to have held, though its readings pass:
its levels stop at its namespace root, and the rank's watch of the levels it
sees saw a write to one of their limit files during the run, `limit_writes`
above 0 in a `cpu` doc of the record."""
OWN_UNKNOWN = "cgroup limit writes not recorded"
"""Why a rank's limits are not proved to have held, though its readings pass
and state that the levels they read held: its levels stop at its namespace
root, and a `cpu` doc of the record has no `limit_writes` count, so nothing
records whether the levels below changed, as off Linux, without inotify,
after the watch lost an event, as on a queue overflow, or in a record of an
older build."""

MOVED = "rank moved between cgroups during the run"
"""Why a rank's limits are not proved to have held, whatever its readings
state: its watch saw a write to the `cgroup.procs` or `cgroup.threads` of its
own cgroup, `procs_writes` above 0, as when a process moved out comes back,
or at a phase's edge its own cgroup's `cgroup.procs` did not list the rank or
a running agent, `procs_listed` false, as when they were moved out. A process
in another cgroup runs under that cgroup's limits, which neither the readings
nor the rank's reads of its own chain cover."""
MOVES_UNKNOWN = "cgroup moves not recorded"
"""Why a rank's limits are not proved to have held, though its readings pass
and state that the levels they read held: a `cpu` doc of the record has no
`procs_writes` or no `procs_listed`, so nothing records whether the rank
stayed in its own cgroup, as off Linux, without inotify, after the watch lost
an event, or in a record of an older build."""
SHARES_WRITTEN = "cpu.weight or cpu.idle written during the run"
"""The warning of a rank whose watch saw a write to the `cpu.weight`,
`cpu.weight.nice`, or `cpu.idle` of a level it sees, `share_writes` above 0.
These set a cgroup's share of CPU time under contention, not a limit, so the
write warns and leaves the allocation and its stability as they are."""


class OwnRecord(NamedTuple):
    """What a rank's own watch recorded over every phase of a record:
    `limit_writes`, the most `limit_writes` of its `cpu` docs, `share_writes`,
    the most `share_writes`, each None when a doc lacks it, and `moved`, true
    when a doc gives `procs_writes` above 0 or `procs_listed` false, else
    false when every doc gives both, else None."""

    limit_writes: int | None
    share_writes: int | None
    moved: bool | None


NO_RECORD = OwnRecord(None, None, None)
"""The `OwnRecord` of a rank that recorded nothing, as in a record of an older
build."""

_OUTCOME_REASON: dict[str, PolicyReason] = {
    "failed": "collector failed",
    "timed out": "collector timed out",
    "invalid": "output invalid",
}


def _hidden_shape(cpu: Mapping[str, Any]) -> bool:
    """Whether the `cpu` doc read every ancestor up to a cgroup namespace root
    and nothing above it: `cpu_max_ancestors` ends with its one None, and
    `cgroup_ns_root` is not false. A doc whose `quota_cgroup` is `v1` never
    has it, since a collector reads cgroup v2 levels, which say nothing of a
    cgroup v1 hierarchy."""
    ancestors = cpu.get("cpu_max_ancestors")
    return (
        ancestors is not None
        and ancestors[-1:] == [None]
        and None not in ancestors[:-1]
        and cpu.get("cgroup_ns_root") is not False
        and cpu.get("quota_cgroup") != "v1"
    )


def _visible_shape(cpu: Mapping[str, Any]) -> bool:
    """Whether the `cpu` doc read the `cpu.max` of every ancestor cgroup of a
    cgroup v2 hierarchy, so the rank saw every limit above it and a
    collector's levels reach down to its own cgroup."""
    ancestors = cpu.get("cpu_max_ancestors")
    return (
        ancestors is not None
        and None not in ancestors
        and not _no_cgroup(cpu)
        and cpu.get("quota_cgroup") != "v1"
    )


def _reaches(cpu: Mapping[str, Any], paths: Sequence[str], n: int) -> bool:
    """Whether the levels whose paths are `paths`, from the host's root cgroup
    down, end at the rank's own cgroup, the last of the `n` cgroups whose
    `cpu.max` its `cpu` doc read: for a rank that read every ancestor, exactly
    `n` levels below the host root, the last at the path of its `0::` line, and
    for a rank below a cgroup namespace root, at least `n` levels below it,
    the last `n - 1` named as the last `n - 1` parts of that line's path, which
    is the path below its namespace root. A rank whose own cgroup is its
    namespace root, `n` 1, needs no name."""
    line = cpu.get("cgroup") or ""
    parts = [x for x in line[3:].split("/") if x] if line[:3] == "0::" else None
    if None not in cpu["cpu_max_ancestors"]:
        return (
            parts is not None
            and len(paths) == n + 1
            and paths[-1] == "/" + "/".join(parts)
        )
    below = n - 1
    if below == 0:
        return True
    names = [posixpath.basename(x) for x in paths[-below:]]
    return parts is not None and len(paths) > n and parts[-below:] == names


def policy_verdict(
    cpu: Mapping[str, Any],
    first: PolicyReading | None,
    last: PolicyReading | None,
    start: datetime,
    end: datetime,
    clock: tuple[int, int] | None,
    collector: str | None,
    others: Iterable[PolicyReading] = (),
    whole: tuple[datetime, datetime] | None = None,
    watched: OwnRecord = NO_RECORD,
) -> dict[str, Any]:
    """Return the CPU-policy verdict of one rank, `{"cpus", "reason", "warnings",
    "stable", "own_gap"}`, from its `first` and `last` readings of the cgroup
    levels above it and the readings of `others` between them, for the rank's
    `cpu` doc of work that ran within `start` to `end` on the record's clock.
    `clock` bounds the node's wall clock minus the record's clock, in ns, None
    when the record does not. `collector` is the `argv_digest` of the collector
    the site configures, the empty string for a site without one, and None
    without a site, which the verdict trusts for no proof. `whole` is the span
    whose limits `stable` proves, `start` to `end` when None, and `watched` is
    what the rank's own watch recorded over the record.

    `reason` is the first check that fails, and with one `cpus` is None,
    `warnings` empty, `stable` false, and `own_gap` None. Else `cpus` is the
    least quota of any level in CPUs, None when no level has one, and `own_gap`
    names why the rank's own record leaves the verdict unproved, or None. The
    checks in order, the warnings, and what `stable` and `own_gap` need are
    those of docs/remote.md#cpu-policy. Raises nothing."""

    def gap(reason: PolicyReason) -> dict[str, Any]:
        return {
            "cpus": None,
            "reason": reason,
            "warnings": [],
            "stable": False,
            "own_gap": None,
        }

    if first is None or last is None:
        return gap("reading missing")
    for reading in (first, last):
        if reading.doc is None:
            return gap(_OUTCOME_REASON[reading.outcome])
    a, b = first.doc, last.doc
    assert a is not None and b is not None  # the loop returned for a missing doc
    if collector is not None and {first.argv_sha256, last.argv_sha256} != {collector}:
        return gap("collector mismatch")
    ancestors = cpu["cpu_max_ancestors"]
    hidden = None in ancestors and len(ancestors) > 1
    own = cpu.get("cgroup_inode")
    if None in ancestors:
        bound_to = {own, cpu.get("cgroup_root_inode")} - {None}
        if any(d.root_inode not in bound_to for d in (a, b)):
            return gap("cgroup not bound")
    elif own is not None and any(d.root_inode not in (None, own) for d in (a, b)):
        return gap("cgroup not bound")
    between = [
        r.doc
        for r in others
        if r.doc is not None
        and r is not first
        and r is not last
        and r.doc.identity == a.identity
        and a.read_from <= r.doc.read_from
        and r.doc.read_to <= b.read_to
    ]
    docs = (a, b, *between)
    if any(d.levels[0].path != "/" or d.levels[0].cpu_max.exists for d in docs):
        return gap("top level not host root")
    own_root = ancestors[-2] if hidden else cpu["cpu_max"]
    chain = [*reversed([q for q in ancestors if q is not None]), cpu["cpu_max"]]
    controlled = own_root is not None and own_root["period_us"] is not None
    for d in docs:
        pairs = zip(d.levels, d.levels[1:])
        if (
            len(d.levels) < 2
            or any(
                posixpath.dirname(y.path) != x.path or y.path == x.path
                for x, y in pairs
            )
            or (controlled and not all(lvl.cpu_max.exists for lvl in d.levels[1:]))
        ):
            return gap("chain incomplete")
    if any(f.unreadable for d in docs for lvl in d.levels for f in lvl.files):
        return gap("value unreadable")
    paths = [lvl.path for lvl in a.levels]
    quotas = [lvl.quota for lvl in a.levels]
    cpuset_text = a.levels[-1].cpuset_cpus_effective.text
    if (
        b.identity != a.identity
        or [lvl.path for lvl in b.levels] != paths
        or b.root_inode != a.root_inode
    ):
        return gap("identity changed")
    if [lvl.quota for lvl in b.levels] != quotas:
        return gap("quota changed")
    if b.levels[-1].cpuset_cpus_effective.text != cpuset_text:
        return gap("cpuset changed")
    if any(
        [lvl.path for lvl in d.levels] != paths
        or d.root_inode != a.root_inode
        or [lvl.quota for lvl in d.levels] != quotas
        or d.levels[-1].cpuset_cpus_effective.text != cpuset_text
        for d in between
    ):
        return gap("policy changed between readings")
    at_own = None not in ancestors or (own is not None and a.root_inode == own)
    reaches = at_own and _reaches(cpu, paths, len(chain))
    if at_own and not reaches:
        return gap("chain mismatch")
    bound = chain if reaches else chain[:1]
    cpuset = a.levels[-1].cpuset_count
    if quotas[-len(bound) :] != bound or (
        cpuset is not None and cpu["allowed_cpus"] > cpuset
    ):
        return gap("namespace root mismatch")
    if any(lvl.burst_us for d in docs for lvl in d.levels):
        return gap("burst")
    if clock is None:
        return gap("clock unbounded")
    if (
        record_time(a.read_to, clock, "latest") > start
        or record_time(b.read_from, clock, "earliest") < end
    ):
        return gap("not bracketed")
    least, most = clock
    since = [
        (t - most, t - least) for d in docs if (t := d.unchanged_since_ns) is not None
    ]
    lo, hi = epoch_ns(start), epoch_ns(end)
    if any(latest > lo and earliest <= hi for earliest, latest in since):
        return gap("policy changed between readings")
    warnings = []
    for i, x in enumerate(a.levels):
        if len({d.levels[i].cpu_weight.text for d in docs}) > 1:
            warnings.append(f"cpu.weight changed at {x.path}")
        if quota_cpus(x.quota) is not None and x.shared is not False:
            warnings.append(f"cpu quota on level {x.path}, which may be shared")
    if collector is None:
        warnings.append(UNVERIFIED)
    if watched.share_writes:
        warnings.append(SHARES_WRITTEN)
    held_from, held_to = whole or (start, end)
    levels_held = (
        collector is not None
        and b.unchanged_since_ns is not None
        and record_time(b.read_from, clock, "earliest") >= held_to
        and all(latest <= epoch_ns(held_from) for _, latest in since)
    )
    writes = watched.limit_writes
    own_gap = None
    if watched.moved:
        own_gap = MOVED
    elif not reaches and writes:
        own_gap = OWN_WRITTEN
    elif levels_held and not reaches and writes is None:
        own_gap = OWN_UNKNOWN
    elif levels_held and watched.moved is None:
        own_gap = MOVES_UNKNOWN
    found = [q for lvl in a.levels if (q := quota_cpus(lvl.quota)) is not None]
    return {
        "cpus": min(found, default=None),
        "reason": None,
        "warnings": warnings,
        "stable": levels_held and watched.moved is False and (reaches or writes == 0),
        "own_gap": own_gap,
    }


def epoch_ns(t: datetime) -> int:
    """Return the aware time `t` in ns since the Unix epoch. Raises nothing."""
    delta = t - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86_400 + delta.seconds) * 10**9 + delta.microseconds * 1000


def _micros(ns: int) -> timedelta:
    """Return `ns` nanoseconds as a `timedelta`, rounded up to the microsecond."""
    return timedelta(microseconds=-(-ns // 1000))


def work_window(phase: PhaseRecord) -> tuple[datetime, datetime]:
    """Return the earliest and the latest instant, on the record's clock, at
    which any rank of `phase` can have done its measured work: its
    `started_at` less its `skew_bound_ns`, and its `started_at` plus its
    `wall_ns` and its `skew_bound_ns`, each rounded outward to the
    microsecond. A rank's work lies within `wall_ns` of its own start, and the
    ranks' starts lie within `skew_bound_ns` of each other
    (docs/timing-protocol.md). Raises nothing."""
    skew = phase.skew_bound_ns
    return (
        phase.started_at - _micros(skew),
        phase.started_at + _micros(phase.wall_ns + skew),
    )


def record_time(
    t: datetime, clock: tuple[int, int], bound: Literal["earliest", "latest"]
) -> datetime:
    """Return the `earliest` or the `latest` instant on the record's clock that
    `t`, read on a node's wall clock, can be, where `clock` is the least and
    the greatest that the node's wall clock minus the record's clock can have
    been, in ns, the node's entry of `timing.node_clock_ns`. Each end rounds
    outward to the microsecond. Raises nothing."""
    least, most = clock
    if bound == "earliest":
        return t - _micros(most)
    return t + _micros(-least)


def with_cpu_policy(
    records: Iterable[RunRecord],
    raws: Mapping[str, Mapping[str, list[Any]]],
    readings: Mapping[str, Sequence[PolicyReading]],
    collector: str | None,
) -> dict[str, dict[str, list[Any]]]:
    """Return a copy of `raws`, the raw docs of `records` by run id, phase, and
    rank, that holds only the phases `raw_phase` names, and those of
    `CAVEAT_RAW_PHASES` and `CELL_RAW_PHASES` as they are, and in which no `cpu`
    doc holds a `cpu_policy` key that its file gave, and each `cpu` doc of
    the `_hidden_shape` or the `_visible_shape` holds `cpu_policy`, the
    `policy_verdict` of its rank, whose `stable` covers the
    record's `_measured_span`, so a startup or a probe point that takes its
    record's steady judgment rests on limits that held while it ran too, and
    whose `watched` is the rank's `_own_record` over the record, when
    `readings`, the readings of one policy
    dir by the run id of the record they belong with, hold one of the
    record's job id. `collector` goes to `policy_verdict` as it is. The
    window of the verdict is the phase's `work_window`, and the clock is the
    rank's node's entry of `timing.node_clock_ns`, unbounded for every rank
    when the list does not hold one pair per node of `ranks.num_nodes` or a
    pair's least is above its greatest, since such a record bounds no clock.
    A record's
    readings never come from another dir, since job ids repeat across
    campaigns of one plan. A rank's readings are those of its node, under the
    first of `_node_keys` that names a node of the job's readings and whose
    `_owner` is the rank's node, none when no name is, and of one attempt: the newest whose first reading can have begun by the window's
    end, its document's `read_from` moved to the record's clock by the
    greatest end of the node's clock, or, without a document or a clock, its
    own time, else the newest. Every other reading of that node in the dir,
    of any job and attempt, goes to `policy_verdict` as `others`, which reads
    those of the first reading's identity. Raises nothing."""
    out: dict[str, dict[str, list[Any]]] = {}
    for record in records:
        if record.run_id not in raws:
            continue
        found: dict[str, dict[int, dict[str, PolicyReading]]] = {}
        of_node: dict[str, list[PolicyReading]] = {}
        for r in readings.get(record.run_id, ()):
            of_node.setdefault(r.node, []).append(r)
            if r.job_id == record.job_id:
                found.setdefault(r.node, {}).setdefault(r.attempt, {})[r.when] = r
        clocks = record.timing.node_clock_ns or []
        if len(clocks) != record.ranks.num_nodes or any(lo > hi for lo, hi in clocks):
            clocks = []
        out[record.run_id] = {}
        whole = _measured_span(record)
        for name, docs in raws[record.run_id].items():
            if raw_phase(record.scenario, name, CAVEAT_RAW_PHASES) or raw_phase(
                record.scenario, name, CELL_RAW_PHASES
            ):
                out[record.run_id][name] = docs
                continue
            if not raw_phase(record.scenario, name):
                continue
            phase = next((p for p in record.phases if p.name == name), None)
            nodes = {} if phase is None else {x.rank: x.node for x in phase.per_rank}
            kept = []
            for rank, doc in enumerate(docs):
                if doc is None or not isinstance(doc.get("cpu"), Mapping):
                    kept.append(doc)
                    continue
                cpu = {k: v for k, v in doc["cpu"].items() if k != "cpu_policy"}
                node = nodes.get(rank)
                keys = _node_keys(record, node)
                clock = (
                    clocks[node] if node is not None and node < len(clocks) else None
                )
                shaped = _hidden_shape(cpu) or _visible_shape(cpu)
                if found and phase is not None and keys and shaped:
                    key = next(
                        (k for k in keys if k in found and _owner(record, k) == node),
                        None,
                    )
                    start, end = work_window(phase)
                    pair = _attempt(found[key], end, clock) if key else {}
                    cpu["cpu_policy"] = policy_verdict(
                        cpu,
                        pair.get("first"),
                        pair.get("last"),
                        start,
                        end,
                        clock,
                        collector,
                        of_node.get(key, ()) if key else (),
                        whole,
                        _own_record(record, raws[record.run_id], rank),
                    )
                kept.append({**doc, "cpu": cpu})
            out[record.run_id][name] = kept
    return out


def _measured_span(record: RunRecord) -> tuple[datetime, datetime] | None:
    """Return the span of every measured phase of `record`, from the earliest
    start of any phase's `work_window` to the latest end, or None when it has
    no phase."""
    if not record.phases:
        return None
    windows = [work_window(p) for p in record.phases]
    return min(lo for lo, _ in windows), max(hi for _, hi in windows)


def _own_record(
    record: RunRecord, raws: Mapping[str, list[Any]], rank: int
) -> OwnRecord:
    """Return the `OwnRecord` of rank `rank` over every phase of `record`, from
    `raws`, its raw docs of every phase. Each doc's counts run from setup to
    the end of its phase, so the most of them is what the rank's watch saw
    by the end of its last phase."""
    limits: list[int | None] = []
    shares: list[int | None] = []
    moves: list[bool | None] = []
    for phase in record.phases:
        docs = raws.get(phase.name) or []
        doc = docs[rank] if rank < len(docs) else None
        cpu = doc.get("cpu") if isinstance(doc, Mapping) else None
        cpu = cpu if isinstance(cpu, Mapping) else {}
        limits.append(_count(cpu.get("limit_writes")))
        shares.append(_count(cpu.get("share_writes")))
        procs, listed = _count(cpu.get("procs_writes")), cpu.get("procs_listed")
        if (procs or 0) > 0 or listed is False:
            moves.append(True)
        elif procs is None or not isinstance(listed, bool):
            moves.append(None)
        else:
            moves.append(False)
    moved: bool | None = False
    if True in moves:
        moved = True
    elif None in moves or not moves:
        moved = None
    return OwnRecord(_most(limits), _most(shares), moved)


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _most(counts: Sequence[int | None]) -> int | None:
    known = [c for c in counts if c is not None]
    return max(known) if known and len(known) == len(counts) else None


def _node_keys(record: RunRecord, node: int | None) -> list[str]:
    """Return the names under which a reading of node `node` of `record` can be
    stored, in the order `with_cpu_policy` tries them: the scheduler's name of
    the node in `ranks.node_names`, which a Slurm site's `nodes` marker holds
    too, then its hostname in `ranks.node_hosts` and the hostname up to its
    first dot, each once, none for a node that neither list names."""
    if node is None:
        return []
    names = record.ranks.node_names[node : node + 1]
    hosts = record.ranks.node_hosts[node : node + 1]
    return list(dict.fromkeys([*names, *hosts, *(h.split(".")[0] for h in hosts)]))


def _owner(record: RunRecord, name: str) -> int | None:
    """Return the one node of `record` whose readings are those stored under
    `name`: the node whose scheduler name in `ranks.node_names` is `name`, else
    the node whose hostname in `ranks.node_hosts` is, else the node whose
    hostname up to its first dot is. None when no node holds `name`, or two
    hold it at the first of these that any does, so a short name binds only
    when no node's scheduler name, hostname, or other short name is it. Of
    nodes `h0.a.example` and `h0.b.example`, neither owns `h0`, and a node
    whose scheduler name is `h0` owns it alone. Nothing else, such as an
    equal cgroup inode, which two hosts can share, makes one host's readings
    another's. Raises nothing."""
    names = list(enumerate(record.ranks.node_names))
    hosts = list(enumerate(record.ranks.node_hosts))
    shorts = [(n, h.split(".")[0]) for n, h in hosts]
    for tier in (names, hosts, shorts):
        held = {n for n, v in tier if v == name}
        if held:
            return held.pop() if len(held) == 1 else None
    return None


def _attempt(
    attempts: Mapping[int, Mapping[str, PolicyReading]],
    end: datetime,
    clock: tuple[int, int] | None,
) -> Mapping[str, PolicyReading]:
    """Return the readings of the newest attempt in `attempts` whose first
    reading can have begun by `end` on the record's clock, its document's
    `read_from` at its `record_time` earliest under `clock`, else of the
    newest, else none."""

    def taken(reading: PolicyReading) -> datetime:
        if reading.doc is None:
            return reading.started_at
        if clock is None:
            return reading.doc.read_from
        return record_time(reading.doc.read_from, clock, "earliest")

    newest = sorted(attempts, reverse=True)
    early = [
        n
        for n in newest
        if "first" in attempts[n] and taken(attempts[n]["first"]) <= end
    ]
    chosen = early or newest
    return attempts[chosen[0]] if chosen else {}


def _resolved(cpu: Mapping[str, Any]) -> bool:
    """Whether the `cpu` doc read every ancestor's `cpu.max`, or its readings'
    `cpu_policy` gives the ones above its namespace root. Readings of a
    collector that no `--site` verified give none, as for a frontier."""
    ancestors = cpu.get("cpu_max_ancestors")
    if ancestors is None:
        return False
    if None not in ancestors:
        return True
    verdict = cpu.get("cpu_policy")
    return (
        _hidden_shape(cpu)
        and verdict is not None
        and verdict["reason"] is None
        and UNVERIFIED not in verdict["warnings"]
    )


def policy_cpus(
    limits: Sequence[Mapping[str, Any] | None],
) -> tuple[float, ...] | None:
    """Return the allocation of each rank, in rank order, of the ranks' `cpu`
    docs `limits`, None for a rank without one, when `own_cgroup_only` holds
    and each rank either read every ancestor or holds a `cpu_policy` verdict
    without a reason from a collector that `--site` verified: the rank's CPUs as `known_allocation` bounds them,
    lowered to its own verdict's `cpus`, since each rank's readings are those
    of its own node. Else None, so does a doc without `cpu_policy`. Raises
    nothing."""
    if isinstance(effective_cpus(limits), Unknown) or not own_cgroup_only(limits):
        return None
    known = [c for c in limits if c is not None]
    if not all(_resolved(c) for c in known):
        return None
    return tuple(
        float(min([_rank_cpus(c), *_verdict_cpus(c.get("cpu_policy"))])) for c in known
    )


def _verdict_cpus(verdict: Mapping[str, Any] | None) -> list[float]:
    if not verdict or verdict["cpus"] is None:
        return []
    return [verdict["cpus"]]


def policy_gap(limits: Sequence[Mapping[str, Any] | None]) -> PolicyReason | None:
    """Return the reason of the first rank's `cpu_policy` verdict in `limits`
    that has one, or None. Raises nothing."""
    return next(
        (
            v["reason"]
            for c in limits
            if c is not None and (v := c.get("cpu_policy")) and v["reason"]
        ),
        None,
    )


def policy_stable(limits: Sequence[Mapping[str, Any] | None]) -> bool:
    """Whether each rank's `cpu` doc in `limits`, None for a rank without one,
    holds a `cpu_policy` verdict without a reason whose `stable` is true, so
    its collector states that the limits of the levels it read held for the
    whole record, and they or the rank's own record of writes cover every
    cgroup down to the rank's own. A rank without a verdict, as without
    readings, proves nothing. Raises nothing."""
    known = [c for c in limits if c is not None]
    return bool(known) and all(
        (v := c.get("cpu_policy")) is not None
        and v["reason"] is None
        and v.get("stable") is True
        for c in known
    )


def own_gap(limits: Sequence[Mapping[str, Any] | None]) -> str | None:
    """Return the `own_gap` of the first rank's `cpu_policy` verdict in `limits`,
    None for a rank without a `cpu` doc, that has one, or None. Raises
    nothing."""
    return next(
        (
            v["own_gap"]
            for c in limits
            if c is not None and (v := c.get("cpu_policy")) and v.get("own_gap")
        ),
        None,
    )


def policy_warnings(limits: Sequence[Mapping[str, Any] | None]) -> list[str]:
    """Return each warning of the ranks' `cpu_policy` verdicts in `limits` once,
    in rank order. Raises nothing."""
    found = [
        w
        for c in limits
        if c is not None and (v := c.get("cpu_policy"))
        for w in v["warnings"]
    ]
    return list(dict.fromkeys(found))
