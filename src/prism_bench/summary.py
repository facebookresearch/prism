# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The run summary: `build_summary` turns run records, and optionally their plan and
its verdict, into flat tables of runs, phases, cells, nodes, ranks, seconds,
intervals, slow ops, semantics checks, criteria, and A/B comparisons. It copies
record numbers and reuses `evaluate`'s selection, aggregates, phase checks,
per-repeat rejections, and confound keys. Its only derived numbers are the node
rate, its ratio to the median, the rank load ratio, the statistics of each rate
over a phase's seconds, intervals, and ranks, and a comparison's ratio."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from functools import partial
from itertools import combinations, groupby, pairwise, takewhile
from typing import TYPE_CHECKING, Any, Generic, Literal, NamedTuple, TypeVar, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    model_serializer,
)

from prism_bench.crosscheck import Mode as XcheckMode
from prism_bench.crosscheck import (
    OutcomeResult,
    RatioResult,
    XcheckDocument,
    display_version,
    result_text,
)
from prism_bench.crosscheck import Verdict as XcheckVerdict
from prism_bench.errors import ErrorKind, UsageError
from prism_bench.evidence import (
    AGENT_SCENARIOS,
    ALLOCATION_HINT,
    CAVEAT_RAW_PHASES,
    CLIENT_FACTS,
    CLIENT_MODULES,
    EFFECTIVE_CPUS_DIFFERS,
    EFFECTIVE_CPUS_UNKNOWN,
    LIMITS_CHANGED,
    MOVED,
    MOVES_UNKNOWN,
    NO_CGROUP,
    OWN_UNKNOWN,
    OWN_WRITTEN,
    Unknown,
    ancestor_unread,
    cgroup_caveats,
    client_facts_gap,
    effective_cpus,
    hidden_bound,
    hidden_bounds,
    known_allocation,
    limits_changed,
    missing_ranks,
    node_toolchains,
    own_cgroup_only,
    own_gap,
    policy_cpus,
    policy_gap,
    policy_stable,
    policy_warnings,
    quota_cpus,
    raw_phase,
    record_clients,
)
from prism_bench.measure import SpanKind
from prism_bench.plan.evaluate import (
    AGGREGATES,
    CLIENT_BOUND,
    CLIENT_FACTS_INCOMPLETE,
    FIO_OPEN_BIN_UNDECIDED,
    SERVER_ADDRESS_KEYS,
    SPLIT_TARGET,
    VERIFY_MISMATCH,
    CriterionResult,
    PhaseWindow,
    PlanVerdict,
    Verdict,
    builtin_checks,
    check_state,
    confounds,
    fixed_work,
    over_report,
    own_criteria,
    pace_judged,
    phase_caveats,
    plan_criteria,
    planned_records,
    records_results,
    repeat_value,
    select_records,
    stored_op_count_straggler,
    target_key,
    unsettled,
    unsettled_record,
    wrong_work,
)
from prism_bench.plan.expand import (
    HAZARD_SCENARIOS,
    PlannedJob,
    _names,
    anchor_jobs,
    expand,
)
from prism_bench.plan.model import (
    UNITS,
    JobSpec,
    NeighborSpec,
    Plane,
    PlanJob,
    QualificationPlan,
)
from prism_bench.record import (
    AppendOutcome,
    Capability,
    CapabilityFact,
    ClientCounters,
    LatencyRecord,
    Leftovers,
    LockWait,
    ModuleIdentity,
    NodeCounters,
    Pass,
    PerRankRecord,
    PhaseRecord,
    Property,
    Role,
    RunRecord,
    SegmentOutcome,
    SqliteOutcome,
    StaleRead,
    ToolIdentity,
    WorkloadInfo,
    WritebackStage,
    _UtcTime,
    check_counts,
    rpcs_counted,
)
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.scenarios.access import OP_CLASS_RATE
from prism_bench.scenarios.agent import AGENT_STEP_MODEL, PART_CLASS
from prism_bench.scenarios.agent_profiles import MIX_CLASSES
from prism_bench.scenarios.coord import LOCAL_FS as LOCAL_FS  # noqa: PLC0414, re-export
from prism_bench.scenarios.coord import ReplaceParams, visibility_roles
from prism_bench.scenarios.swarm_eventlog import EventlogParams
from prism_bench.scenarios.swarm_sqlite import SqliteParams
from prism_bench.scenarios.think import THINK_PARAMS, has_think, think_words
from prism_bench.sites.profile import sbatch_words
from prism_bench.stats import (
    RATIO_SLACK,
    above,
    below,
    budget_cdf,
    censored_quantiles,
    fio_loads,
    fixed_work_loads,
    histogram_quantile,
    median_op_ns,
    nearest_rank,
    pool_histograms,
    stonewall_loads,
)
from prism_bench.storage.faults import fault_counts
from prism_bench.units import (
    format_duration,
    format_exact_size,
    format_op_rate,
    latency_text,
    op_rate,
    ratio_text,
    signed_duration,
    two_decimals,
)

if TYPE_CHECKING:
    from prism_bench.sites.profile import LaunchSpec, SiteProfile

SLOW_NODE_RATIO = Fraction(4, 5)
"""Guess (docs/qualification.md): a node below 0.8 of the median node rate has
lost bandwidth of its own."""

MIN_CLEAR_REPEATS = 3
"""Guess (docs/summary.md, `classification`): with fewer repeats per side, two
min-to-max ranges miss each other by chance too often for a gap to count as a
difference."""

SECOND_NS = 10**9
"""The longest median op whose phase gets `rate_per_second` statistics. A longer op
spreads its bytes evenly over its seconds (docs/metrics.md, `bytes_per_s`), so its
seconds are not separate measurements."""
TAIL_RATIO = 100
"""Guess (docs/summary.md, `findings`): an op a hundred times slower than the
median op of its phase stalled, rather than queued behind other ops."""
EXPECTED_ERRNOS: dict[tuple[str, str], frozenset[str]] = {
    ("coord.claim", "claim"): frozenset({"ENOENT"}),
}
"""The errno names that the op of a phase, keyed by scenario and phase, raises by
design, such as the ENOENT of a rename that lost its race in `coord.claim`
(coord.claim.md). `errno_counts` still counts them (docs/metrics.md,
`errno_counts`), and so do the `phases` and `intervals` tables. The `ops finished
without errors` gate, the `op errors` and `slow op` issues, the job page's
timeline, and the graphs page's stragglers chart and compare drawer leave them
out."""

BYTE_RATES = ("data.", "fio.", "checkpoint.")
"""The scenario prefixes whose rate is bytes per second, as each one's page under
"Reading the results" names it. Any other scenario's unit of work is its op, such
as one create, one locked increment, or one clone, so its rate is
`ops_per_s` even when its ops write bytes."""
IO_RATES = ("data.", "fio.")
"""The scenario prefixes that report both rates, bytes and ops per second, since
each op is one file or one IO. A checkpoint op is a rank's whole share, so its op
rate says nothing."""
IOPS_OP_BYTES = 64 * 1024
"""Guess (docs/summary.md, `cells`): a data phase whose mean op moves less than this
is bound by the cost of each op more than by bandwidth, so `ops_per_s` judges it.
The packaged fio jobs' 4 KiB IOPS sections fall below it, and their 64 KiB mixed
and 512 KiB streaming sections do not."""

SCALING_EFFICIENCY = Fraction(4, 5)
"""A choice, not a measurement (docs/summary.md, `agent_scaling`): the least
`rate / (level * R1)` of a passing repeat."""
SCALING_P99 = 2
"""A choice (docs/summary.md, `agent_scaling`): the most step p99 over P1 of a
passing repeat."""
SCALING_SLOWEST = Fraction(1, 2)
"""A choice (docs/summary.md, `agent_scaling`): the least steps of the slowest
agent over those of the median agent in a passing repeat."""
SCALING_MARGIN = Fraction(1, 10)
"""A choice (docs/summary.md, `agent_scaling`): how near its bound a level's
median may lie and still be marginal."""
MIN_FAIR_AGENTS = 3
"""The fewest agents whose slowest-agent ratio can fall below 1: the lower median
of one or two step counts is the smallest of them, so the slowest agent is its
own median."""
SCALING_SPREAD = Fraction(5, 4)
"""A choice (docs/summary.md, `agent_scaling`): the most max over min of the level
1 rates that still gives a reference."""
SIGNAL_RATIO = Fraction(5, 4)
"""A choice (docs/summary.md, `capacity_surface`): the least max over min of a
per-step value at a sweep's lowest and highest solid levels that `signals`
names."""
LEAD_MARGIN = Fraction(5, 4)
"""A choice (docs/summary.md, `lead_map`): the least ratio of the next group's
best median to the leader's at which a lead `stands`; a smaller lead reads
`replicate`, for a second campaign to confirm."""
DEFECT_TESTS = ("promised check", "kept defect")
"""The tests of the slowdown rule that a definite defect fails, not a slowdown,
in the order the rule states them."""

RateKind = Literal["iops", "md_ops", "steps", "ops"]
Direction = Literal["all", "read", "write"]
Classification = Literal[
    "qualification pass",
    "qualification fail",
    "qualification inconclusive",
    "incomplete",
    "first pass",
    "repeatable",
]
MetricFamily = Literal[
    "latency",
    "rate_per_second",
    "rate_per_interval",
    "ops_per_interval",
    "rate_per_rank",
    "ops_per_rank",
]
Statistic = Literal["min", "p1", "p10", "p50", "p90", "p99", "p99.9", "max", "mean"]
PERCENTILE_FLOORS: dict[Statistic, tuple[Fraction, int]] = {
    "p1": (Fraction(1, 100), 100),
    "p10": (Fraction(1, 10), 10),
    "p50": (Fraction(1, 2), 2),
    "p90": (Fraction(9, 10), 10),
    "p99": (Fraction(99, 100), 100),
    "p99.9": (Fraction(999, 1000), 1000),
}
"""Each percentile of `metrics` with its fraction and the sample count it needs,
the nearest-rank floors that docs/metrics.md gives the record's latency
percentiles, mirrored for the low side."""
_INTERVAL_STATS: tuple[Statistic, ...] = ("p1", "p10", "p50", "p90", "p99")
"""The percentiles of each rate over a phase's full intervals that `PhaseRow` and
`CellRow` hold."""
Tier = Literal["execution", "measurement", "qualification"]
GateState = Literal["ok", "warn", "fail", "n/a"]
Severity = Literal["critical", "warning", "info"]
FindingKind = Literal[
    "run failed",
    "job missing",
    "lost attempt",
    "wrong work",
    "promise broken",
    "promise inconclusive",
    "verify mismatch",
    "unsettled record",
    "criterion failed",
    "backend over-report",
    "mount drift",
    "client drift",
    "anchor drift",
    "not replicated",
    "mixed toolchain",
    "cross-check out of band",
    "split target",
    "run skipped",
    "criterion inconclusive",
    "degraded timing",
    "work exhausted",
    "harness ceiling",
    "client not idle",
    "op errors",
    "tail stall",
    "slow op",
    "imbalanced",
    "promise not checked",
    "unpromised violation",
    "confounded comparison",
    "confounded sweep",
    "runs not interleaved",
    "few repeats",
    "superseded record",
    "unattributed record",
    "server addresses",
]
_Row = TypeVar("_Row")

# Keyed by `rate_label`, which owns the choice of rate per scenario.
_RATE_KINDS: dict[str, RateKind] = {
    "IOPS": "iops",
    "MD ops/s": "md_ops",
    "steps/s": "steps",
    "turns/s": "steps",
    "starts/s": "ops",
    "calls/s": "ops",
    "spawns/s": "ops",
    "removals/s": "ops",
    "ops/s": "ops",
}
_PROBE_RATE = {f"op-{name}": kind for name, kind in OP_CLASS_RATE.items()}
_KIND_LABEL = {"md_ops": "MD ops/s", "ops": "ops/s"}
_AGENT_PHASE_LABEL = {"startup": "starts/s", "cleanup": "removals/s"}
_TOOLS_PHASE_LABEL = {
    "startup": "starts/s",
    "spawn": "spawns/s",
    "cleanup": "removals/s",
}
_CELL_METRICS = (
    "throughput_bps",
    "throughput_bps_lower",
    "throughput_steady_bps",
    "ops_per_s",
    "ops_steady_per_s",
    "rate_per_interval_p1",
    "rate_per_interval_p10",
    "rate_per_interval_p50",
    "rate_per_interval_p90",
    "rate_per_interval_p99",
    "ops_per_interval_p1",
    "ops_per_interval_p10",
    "ops_per_interval_p50",
    "ops_per_interval_p90",
    "ops_per_interval_p99",
    "latency_p50_ns",
    "latency_p90_ns",
    "latency_p99_ns",
    "latency_p999_ns",
    "latency_max_ns",
    "wall_ns",
    "wire_per_op",
    "md_calls_per_op",
)
"""The `PhaseRow` fields a `CellRow` aggregates over repeats."""
FLOORED_METRICS = tuple(
    m for m in _CELL_METRICS if m.startswith("latency_p") or "_per_interval_p" in m
)
"""The cell percentiles, of latency and of the rates over intervals, that a repeat
with too few ops or full intervals for them leaves null, so the cell has one only
when every repeat has one, as the dashboard's floor rule reads it."""
_CELL_KEYS = (
    "cell",
    "cell_label",
    "scenario",
    "phase",
    "role",
    "pass_",
    "target",
    "target_label",
    "fs_type",
    "world_size",
    "num_nodes",
    "agents",
    "rate_kind",
    "direction",
    "scope",
)
_NOT_PER_DIRECTION = (
    "logical_bytes",
    "throughput_bps_lower",
    "throughput_steady_bps",
    "throughput_peak_1s_bps",
    "ops_steady_per_s",
    "onset_p50_ns",
    "herd_ratio",
    "wire_per_op",
    "server_observed_bytes",
    "over_report",
    "md_calls_per_op",
    "slowdown_p99",
    "throughput_retained",
    "neighbor_bps",
    "baseline_drift",
    "covered",
)


class _Model(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", validate_by_name=True, serialize_by_alias=True
    )


class _RecordKeys(_Model):
    """The keys of the record a row came from. `cell` names the cell its repeats
    share, `cell_label` says it in words, and `job` is the plan job. `target`
    joins the path templates, and `fs_type` joins the distinct filesystem types,
    in `targets` order. `target_label` joins the names of the targets with commas
    and uses or prefixes the run name with `--run`, as `_runs` describes."""

    run_id: str
    job_id: str | None
    job: str | None
    cell: str
    cell_label: str
    scenario: str
    target: str
    target_label: str
    fs_type: str
    world_size: int
    num_nodes: int


class RankCpus(_Model):
    """One rank's CPU allocation in an `ok` record's raw phase, as
    `evidence.known_allocation` reads it: the rank, the node its phase's
    `per_rank` puts it on, None when absent there, and its CPUs."""

    rank: int
    node: int | None
    cpus: float


class RunRow(_RecordKeys):
    """One record file of any status. `selected` says whether it is the record that
    counts for its `job_id` on its target within its run, as `select_records` picks
    it. `mount_options` is the
    record's `target.mount_options`, which the dashboard compares between targets.
    `client_idle` is the record's, and `tool_version`, `source_digest`, and
    `bundle_digest` name the build that ran, from its `tool`. `run_name` is the
    record's `prism report --run` name, None without runs. `target_names` holds
    each target's name after `--label`, without the run name, empty in a document
    written before the summary carried it. `params`,
    `scenario_version`, `workload`, `neighbor_version`, `durability`, `io_mode`,
    and `teardown` are the record's, so a CSV reader can tell what ran, and a
    page what one op of it is, without the record file. `rank_cpus` is the CPU
    allocation of each rank of an `ok` record's raw phase of a `CLIENT_BOUND`
    scenario, as `evidence.known_allocation` reads its raw docs, None when
    unknown or for any other record, and `effective_cpus` is the least of them,
    for display. `tools_digest` is `evidence.node_toolchains` of the record, so a
    reader can tell apart the records of a `mixed toolchain` finding.
    `wrong_work` is the reason, under a plan, that a record holding a plan job's
    `job_id` ran other work, or other targets than the job runs on the report's
    site, as `evaluate.wrong_work` gives it, such as `job <job_id>: record ran 1
    rank, plan expands 256`, and None otherwise. Such a record is never
    `selected`. `unsettled` says whether the record leaves its cell unsettled,
    as `evaluate.unsettled_record` names it in a cell that `evaluate.unsettled`
    leaves unsettled."""

    status: Literal["ok", "failed", "skipped"]
    error_kind: ErrorKind | None
    error_rank: int | None
    error_message: str | None
    started_at: _UtcTime
    finished_at: _UtcTime
    selected: bool
    mount_options: dict[str, str]
    client_idle: bool | None
    tool_version: str
    source_digest: str | None
    bundle_digest: str | None
    run_name: str | None
    target_names: list[str] = []
    params: dict[str, Any]
    scenario_version: int | None
    workload: WorkloadInfo | None
    neighbor_version: int | None
    durability: Literal["fsync", "close", "none", "fdatasync"] | None
    io_mode: Literal["buffered", "direct"] | None
    teardown: Literal["pending", "done", "failed"] | None
    effective_cpus: float | None
    rank_cpus: list[RankCpus] | None
    tools_digest: list[str]
    wrong_work: str | None
    unsettled: bool = False


class PhaseRow(_Model):
    """One measured phase of a selected `ok` record, its numbers copied from the record,
    nested fields joined by `_`. It holds the `_RecordKeys` fields with the phase keys
    between `scenario` and `target`, the key order of docs/summary.md, which `write_csv`
    writes as CSV columns. `repeat` counts the cell's repeats from 0. A phase with
    `directions` adds a row per direction beside its `all` row, with that direction's
    bytes, ops, rates, and latencies, the phase's timing fields, and None for every
    field the direction does not record. In a neighbor job, `scenario`,
    `world_size`, and `rate_kind` are those of the phase's role and the ranks that
    ran it. `agents` is `world_size * agents_per_rank` for an agent scenario,
    else None. `rate_kind` follows `rate_label` of the scenario and phase,
    `over_report` is `evaluate.over_report` of the phase, and `md_calls_per_op`
    its NFS metadata calls per op, `_md_calls_per_op`. `logical_bytes` is the
    phase's, None on a direction row, `cache_policy` is the phase's
    `cache.policy`. `latency_method`, `latency_relative_error`, and
    `latency_open_from_ns` are those of the row's latency. A percentile at or
    above `latency_open_from_ns` is a lower bound.
    `rate_per_interval_<p>` and `ops_per_interval_<p>` are the p1, p10, p50, p90,
    and p99 of the phase's `metrics` rows of that family, in B/s and ops/s, each
    None where those rows leave it out. `scope` is the `phase_scope` of the
    phase, what its headline number counts when that is narrower than its
    benchmark's name says, such as a rate the client cache can serve."""

    run_id: str
    job_id: str | None
    job: str | None
    cell: str
    cell_label: str
    scenario: str
    phase: str
    role: Role | None
    pass_: Pass | None = Field(alias="pass")
    sweep_nodes: list[int] | None
    target: str
    target_label: str
    fs_type: str
    world_size: int
    num_nodes: int
    agents: int | None
    repeat: int
    rate_kind: RateKind
    direction: Direction
    wall_ns: int
    bytes: int
    logical_bytes: int | None
    ops: int
    throughput_bps: float
    throughput_bps_lower: float | None
    throughput_steady_bps: float | None
    throughput_peak_1s_bps: float | None
    ops_per_s: float
    ops_steady_per_s: float | None
    rate_per_interval_p1: float | None
    rate_per_interval_p10: float | None
    rate_per_interval_p50: float | None
    rate_per_interval_p90: float | None
    rate_per_interval_p99: float | None
    ops_per_interval_p1: float | None
    ops_per_interval_p10: float | None
    ops_per_interval_p50: float | None
    ops_per_interval_p90: float | None
    ops_per_interval_p99: float | None
    latency_p50_ns: int | None
    latency_p90_ns: int | None
    latency_p99_ns: int | None
    latency_p999_ns: int | None
    latency_max_ns: int | None
    latency_method: Literal["exact", "log_histogram", "fio_histogram"]
    latency_relative_error: float
    latency_open_from_ns: int | None = None
    onset_p50_ns: int | None
    herd_ratio: float | None
    straggler_ratio: float
    skew_bound_ns: int
    start_spread_ns: int
    concurrency_ratio: float
    timing_quality: Literal["good", "degraded"]
    cache_policy: Literal["cold", "warm", "as-is"] | None
    stonewall_ns: int | None
    exhausted_ranks: int | None
    wire_per_op: float | None
    server_observed_bytes: int | None
    over_report: bool | None
    md_calls_per_op: float | None
    slowdown_p99: float | None
    throughput_retained: float | None
    neighbor_bps: float | None
    baseline_drift: float | None
    covered: bool | None
    errno_counts: dict[str, int] | None
    caveats: list[str]
    scope: str | None


class FailedPhaseRow(_RecordKeys):
    """One measured phase of a `failed` record, kept as evidence from a failed run.
    `error_kind` is the record's. The numbers are the phase's as the record holds
    them, and for a `swarm.board` or `coord.visibility` phase of `RAW_PHASES`
    `polls`, `tries`, `timeouts`, `estale`, `faults`, and `witnesses` pool its
    readers' raw docs as a `cells` row does, None without them, as do the
    `replace_*` fields for a `coord.replace` phase. No cell, gate, comparison,
    or other table counts it. A latency percentile at or above the phase's
    `latency_open_from_ns` is a lower bound."""

    phase: str
    role: Role | None
    pass_: Pass | None = Field(alias="pass")
    sweep_nodes: list[int] | None
    error_kind: ErrorKind | None
    ops: int
    bytes: int
    wall_ns: int
    latency_p50_ns: int | None
    latency_p99_ns: int | None
    latency_open_from_ns: int | None = None
    polls: int | None = None
    tries: int | None = None
    timeouts: int | None = None
    estale: int | None = None
    faults: dict[str, int] | None = None
    witnesses: dict[str, dict[str, str]] | None = None
    replace_lookups: int | None = None
    replace_missing: int | None = None
    replace_estale: int | None = None
    replace_torn: int | None = None
    replace_older: int | None = None
    replace_first_missing: str | None = None


class _PhaseKeys(_Model):
    """The keys of the `phases` row a node, rank, second, or interval row belongs
    to."""

    run_id: str
    cell: str
    phase: str
    role: Role | None
    pass_: Pass | None = Field(alias="pass")
    sweep_nodes: list[int] | None
    repeat: int


class MetricRow(_PhaseKeys):
    """One statistic of one metric family of a phase, long form, for plotting any
    slice without parsing records. `family` is `latency`, the record's op latency
    in ns, `rate_per_second`, the bytes of each full second of the phase as B/s,
    or, for each of the scenario's `rate_metrics`, `rate_per_interval` and
    `ops_per_interval`, the bytes or ops of each full interval of its `intervals`
    over `width_ns`, as B/s or ops/s, then `rate_per_rank` or `ops_per_rank`, each
    rank's bytes or ops over its own duration, counting only the ranks with bytes
    or ops. `rate_per_second` is left out of a phase whose median op, or one op,
    takes over `SECOND_NS`, or that records no latency, and the interval families
    likewise over `width_ns`, or without `intervals`. `n` counts the samples: ops,
    full seconds, full intervals, or ranks. A percentile is the nearest-rank value,
    and is left out when `n` is below its floor in `PERCENTILE_FLOORS`, as the
    record leaves out its own latency percentiles.
    A latency percentile row's value at or above `open_from_ns` is a lower bound.
    `params` are the scenario params, the neighbor's for a neighbor phase."""

    cell_label: str
    scenario: str
    target_label: str
    world_size: int
    num_nodes: int
    params: dict[str, Any]
    direction: Direction
    family: MetricFamily
    statistic: Statistic
    value: float
    unit: Literal["ns", "B/s", "ops/s"]
    n: int
    open_from_ns: int | None = None


class NodeRow(_PhaseKeys):
    """One node of a phase. `rate` is the node's `node_rates` entry and `vs_median`
    its ratio to the median of the rates it is compared with: the phase's nodes,
    or for a `node_sweep` sub-phase, the nodes of every sub-phase of that record
    and phase name. The median is the mean of the middle two for an even count,
    not the lower median, which in a 2-node sweep is the slow node's own rate. It
    is None when that median is 0. Only a `sweep` row measures node health; any
    other row is a node's share under contention. `below_ratio` is
    `slow_node(rate, median)`, the test `prism report` applies to sweeps, so both
    mark the same nodes. `host` is `ranks.node_hosts[node]`, or None for
    a record without `node_hosts`. `label` names the node for C9 and the node CSV:
    `host`, or `<host> node<k>` when several nodes of the record share that host,
    as under `prism launch --nodes`, or `node <k>` when `host` is None."""

    node: int
    host: str | None
    label: str
    bytes: int
    ops: int
    rate: float
    vs_median: float | None
    below_ratio: bool
    sweep: bool


class ToolRow(_Model):
    """One tool as the nodes of a target's selected `ok` records identified it, a
    row per `tools_digest`, tool, and path: the tool's `version`, `path`, and
    `sha256` as the nodes' `ToolIdentity` gives them, or the nodes' C library as
    the tool `libc`, with its `version` alone. `hosts` counts the distinct hosts
    of `ranks.node_hosts` whose nodes give the row."""

    target_label: str
    tools_digest: str
    name: str
    version: str | None
    path: str | None
    sha256: str | None
    hosts: int


class ClientRow(_Model):
    """One filesystem client as the nodes of a target's selected `ok` records ran
    it, a row per kernel release and `ModuleIdentity` of each module that a
    client of the target uses and every node of the target shows, as
    `_client_readings` reads them, so an ext4 target gives the kernel alone.
    `hosts` counts the distinct hosts of
    `ranks.node_hosts` whose nodes give the row."""

    target_label: str
    kernel: str | None
    modules: dict[str, ModuleIdentity]
    hosts: int


class CapabilityRow(_Model):
    """One `Capability` of one target as the nodes of the target's selected
    records, of any status, probed it, with `value` the facts in words, as
    `_fact_text` writes them."""

    target_label: str
    capability: Capability
    value: str


class CapabilitySkipRow(_RecordKeys):
    """One selected record whose `error.capability` names the feature whose
    absence refused it, and `fact`, what the record's own nodes probed for that
    feature in the words of `CapabilityRow.value`, None when they probed none."""

    capability: Capability
    fact: str | None


class RankRow(_PhaseKeys):
    """One rank of a phase, its numbers copied from `per_rank`, plus its
    `load_ratios` entry. `target` is its index into the record's `targets`, None
    for a one-target job. `host` follows the `NodeRow` rule."""

    rank: int
    node: int
    target: int | None
    host: str | None
    duration_ns: int
    bytes: int
    ops: int
    load_ratio: float
    start_lag_ns: int | None
    exit_lag_ns: int | None


class SecondRow(_PhaseKeys):
    """Bucket `second` of a phase's `bytes_per_s`, kept only when it is a full second of
    the phase's wall (docs/metrics.md, `bytes_per_s`), since a partial last bucket would
    read as a drop."""

    second: int
    bytes: int


class IntervalRow(_PhaseKeys):
    """Interval `interval` of a phase's `intervals`, kept only when it is a full
    interval of the phase's wall, as `SecondRow` keeps full seconds. `errors` sums
    the interval's errors over errno names, and the other fields copy the record."""

    interval: int
    width_ns: int
    ops: int
    bytes: int
    errors: int
    latency_p50_ns: int | None
    latency_p99_ns: int | None


class SlowOpRow(_PhaseKeys):
    """One entry of a phase's `slow_ops`, copied from the record."""

    rank: int
    op_index: int
    latency_ns: int
    started_at: _UtcTime
    path: str | None
    errno: str | None


class Aggregate(_Model):
    """One metric over a cell's repeats: the lower median, the min, and the max, as
    `evaluate.AGGREGATES` computes them."""

    median: float
    min: float
    max: float


class ToolClass(_Model):
    """One tool class of an `agent.tools` steady cell, over the raw docs of all
    its repeats, as `_tool_classes` pools them (docs/summary.md, `cells`)."""

    calls: int
    planned_pct: float
    achieved_pct: float | None
    p50_ns: int | None
    p99_ns: int | None
    cpu_share: float | None
    cdf: list[tuple[int, int]] | None


class CellRow(_Model):
    """The `phases` rows of one cell, phase, role, pass, and direction, aggregated
    over repeats. A metric is None when every repeat had a null value.
    `latency_open_from_ns` is the open top bin edge when any repeat has one.
    Percentile medians, mins, and maxes at or above it are lower bounds.
    `rate_metric` is the rate that judges the cell, as `rate_metric` picks it from
    the rows' bytes over their ops. `repeats` counts the rows, `caveats` is the
    sorted union of theirs, `scope` is their `phase_scope`, `defects` the
    `kept_defects` of the cell's records, and `unsettled` the reason that
    `evaluate.unsettled` gives the cell's records, or None. The fields from
    `agents_per_node` on describe the `all` cells of `RAW_PHASES`, from the phases' raw side files and node counters,
    as `_side_fields` reads them, and are None on every other cell and in a
    summary built without `raws`. Those from `revisit_interval_s` on describe a
    revisit, status, or herd cell, as `_mode_fields` reads them
    (docs/summary.md, `cells`)."""

    cell: str
    cell_label: str
    scenario: str
    phase: str
    role: Role | None
    pass_: Pass | None = Field(alias="pass")
    target: str
    target_label: str
    fs_type: str
    world_size: int
    num_nodes: int
    agents: int | None
    rate_kind: RateKind
    direction: Direction
    throughput_bps: Aggregate | None
    throughput_bps_lower: Aggregate | None
    throughput_steady_bps: Aggregate | None
    ops_per_s: Aggregate | None
    ops_steady_per_s: Aggregate | None
    rate_per_interval_p1: Aggregate | None
    rate_per_interval_p10: Aggregate | None
    rate_per_interval_p50: Aggregate | None
    rate_per_interval_p90: Aggregate | None
    rate_per_interval_p99: Aggregate | None
    ops_per_interval_p1: Aggregate | None
    ops_per_interval_p10: Aggregate | None
    ops_per_interval_p50: Aggregate | None
    ops_per_interval_p90: Aggregate | None
    ops_per_interval_p99: Aggregate | None
    latency_p50_ns: Aggregate | None
    latency_p90_ns: Aggregate | None
    latency_p99_ns: Aggregate | None
    latency_p999_ns: Aggregate | None
    latency_max_ns: Aggregate | None
    latency_open_from_ns: int | None = None
    wall_ns: Aggregate | None
    wire_per_op: Aggregate | None
    md_calls_per_op: Aggregate | None
    rate_metric: Literal["throughput_bps", "ops_per_s"]
    repeats: int
    caveats: list[str]
    scope: str | None
    defects: list[str] = []
    unsettled: str | None = None
    agents_per_node: int | None = None
    slowest_agent_ratio: Aggregate | None = None
    step_part_ms: dict[str, Aggregate] | None = None
    turn_part_ms: dict[str, Aggregate] | None = None
    harness_share: Aggregate | None = None
    cap_hit_repeats: int | None = None
    node_cpu_busy_pct: Aggregate | None = None
    agent_cpu_cores: Aggregate | None = None
    agent_cpu_pct: Aggregate | None = None
    agent_cpu_ms_per_step: Aggregate | None = None
    allowed_cpus: Aggregate | None = None
    quota_cpus: Aggregate | None = None
    effective_cpus: Aggregate | None = None
    throttled_local_us: Aggregate | None = None
    cpu_pressure_pct: Aggregate | None = None
    switches_per_step: Aggregate | None = None
    client_rpcs_per_s: Aggregate | None = None
    tool_classes: dict[str, ToolClass] | None = None
    polls: int | None = None
    first_try_stale: int | None = None
    stale_tries: int | None = None
    timeouts: int | None = None
    estale: int | None = None
    tries: int | None = None
    gate_opens: int | None = None
    lost_wakeups: int | None = None
    mtime_equal_timeouts: int | None = None
    gone_by_estale: int | None = None
    unprimed: int | None = None
    faults: dict[str, int] | None = None
    reader_nodes: int | None = None
    delay_p50_ns: int | None = None
    delay_p90_ns: int | None = None
    delay_p99_ns: int | None = None
    delay_max_ns: int | None = None
    delay_censored: list[str] | None = None
    delay_pooling: Literal["one reader per node", "pooled and correlated"] | None = None
    delay_lower_p50_ns: int | None = None
    delay_lower_p99_ns: int | None = None
    delay_lower_max_ns: int | None = None
    width_p50_ns: int | None = None
    width_p99_ns: int | None = None
    width_max_ns: int | None = None
    try_p50_ns: int | None = None
    try_p99_ns: int | None = None
    try_max_ns: int | None = None
    missed_by_p50_ns: int | None = None
    missed_by_p99_ns: int | None = None
    missed_by_max_ns: int | None = None
    cadence_wait_p50_ns: int | None = None
    cadence_wait_p99_ns: int | None = None
    cadence_wait_max_ns: int | None = None
    delegreturns: dict[str, Aggregate] | None = None
    witnesses: dict[str, dict[str, str]] | None = None
    delay_repeat_p50_ns: Aggregate | None = None
    delay_repeat_p99_ns: Aggregate | None = None
    delay_repeat_max_ns: Aggregate | None = None
    delay_repeat_censored: list[str] | None = None
    delay_cdf: list[tuple[int, int]] | None = None
    attr_timers: dict[str, str] | None = None
    replace_lookups: int | None = None
    replace_missing: int | None = None
    replace_estale: int | None = None
    replace_torn: int | None = None
    replace_older: int | None = None
    replace_first_missing: str | None = None
    revisit_interval_s: float | None = None
    revisit_late: int | None = None
    revisit_bridge_ns: int | None = None
    index_entries: int | None = None
    index_matched: int | None = None
    herd_makespan_p50_ns: int | None = None


class SemanticsRow(_RecordKeys):
    """One `SemanticsCheck` of any record, selected or not. `faults_recorded` is
    false when the record lacks `faults`, as one written before PRISM recorded
    them does, so its empty `faults` means not recorded, not none.
    `hosts` is the record's `host_count`."""

    hosts: int
    property: Property
    promised: bool
    checked: NonNegativeInt
    violations: NonNegativeInt
    example: str | None
    timed_out: NonNegativeInt = 0
    faults: dict[str, NonNegativeInt] = Field(default_factory=dict)
    faults_recorded: bool = True
    calls: dict[str, NonNegativeInt] = Field(default_factory=dict)
    misses: dict[str, NonNegativeInt] = Field(default_factory=dict)


class WritebackRow(_RecordKeys):
    """One entry of a record's `writeback_errors`, of any record, selected or not,
    with `host`, the host that `ranks.node_hosts` names for its node, None when it
    names none."""

    rank: int
    node: int
    host: str | None
    stage: WritebackStage
    errno: str
    path: str


HazardBlock = (
    AppendOutcome | LockWait | StaleRead | Leftovers | SegmentOutcome | SqliteOutcome
)
"""A block of `PhaseHazards`."""


class HazardRow(_Model):
    """The hazards of one kind, a block of `PhaseHazards` such as `append`, in one
    cell and phase of a scenario of `plan.expand.HAZARD_SCENARIOS`, over the
    cell's repeats. `recorded` counts the repeats whose phase holds the block, and
    `affected_repeats` those of them with a nonzero count, as `_affected` reads
    it. `worst` is the block of the worst repeat, as `_severity` ranks them, the
    first of equals, and None when no repeat holds one. `text` words the row as
    `_hazard_text` does (docs/summary.md, `hazards`)."""

    cell: str
    cell_label: str
    scenario: str
    phase: str
    target: str
    target_label: str
    fs_type: str
    world_size: int
    num_nodes: int
    kind: str
    repeats: int
    recorded: int
    affected_repeats: int
    worst: HazardBlock | None
    text: str

    def unplotted_text(self, fields: Collection[str]) -> str:
        """Word the facts of the worst repeat whose fields the chart leaves
        out. Include each append node's loss and group consecutive nodes with
        identical counts. Raises nothing."""
        return _hazard_text(
            self.worst, self.repeats, self.recorded, self.affected_repeats, fields
        )


class RecordPlaneRow(_Model):
    """The record plane of one `swarm.eventlog` cell over its repeats: its
    writers, record rate, append, seal, and tail latencies, the
    seal-to-consume delays of its consumers, and its NFS calls per record
    (docs/summary.md, `record_plane`). Each `Aggregate` holds the lower median,
    min, and max over the repeats. A latency or delay quantile is None when a
    repeat lacks it, as the floor rule of `FLOORED_METRICS` reads it,
    `delay_censored` names each delay quantile that some repeat censored, and
    `unbounded` is None when a repeat's block did not count it."""

    cell: str
    cell_label: str
    target: str
    target_label: str
    fs_type: str
    world_size: int
    num_nodes: int
    repeats: int
    consumers: int
    poll: str
    poll_interval_ms: float
    writers: int
    writer_nodes: int
    records_per_s_per_node: Aggregate
    append_p50_ns: Aggregate | None
    append_p99_ns: Aggregate | None
    seals: Aggregate
    seal_p50_ns: Aggregate | None
    seal_p99_ns: Aggregate | None
    tail_p50_ns: Aggregate | None
    tail_p99_ns: Aggregate | None
    delay_p50_ns: Aggregate | None
    delay_p99_ns: Aggregate | None
    delay_max_ns: Aggregate | None
    delay_censored: list[str]
    clock_err_max_ns: Aggregate
    seen_in_window: Aggregate
    censored: Aggregate
    unseen: Aggregate
    unbounded: Aggregate | None
    writes_per_record: Aggregate | None
    commits_per_record: Aggregate | None


class CriterionRow(CriterionResult):
    """One `CriterionResult` of the plan verdict, as `evaluate` returned it, with
    `target` and `baseline_target` renamed as `prism report --label` renames
    them, and `scenario` and `target_label`, the plan job's scenario and its own
    target so renamed, None for a verdict given without its plan."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario: str | None
    target_label: str | None


class CellPairRow(_Model):
    """Two `judged_cells` rows of one scenario and phase at one placement on two
    target labels whose params read alike (`_cell_pairs`), `baseline_cell` on
    the label that comes first in `--run` order, then by label, and
    `target_cell`, with `confounds`, the sorted
    `Confounds.differences` of `evaluate.confounds` of the two cells' selected
    `ok` records in `phase` with no `vary`, as a `comparisons` row of the pair
    without a plan holds them."""

    baseline_cell: str
    target_cell: str
    phase: str
    confounds: list[str]


class ComparisonRow(_Model):
    """One metric of one benchmark on `target` against `baseline`, two target
    labels. `cell_label` is the baseline's cell label without its target
    label, then `beside <scenario>` for a job run beside a neighbor, then `k=v`
    for each neighbor field or param that differs between the neighbors of that
    label and scenario. The six numbers are each side's `Aggregate`, `ratio` is
    `target_median / baseline_median`, None for a zero baseline, and
    `baseline_repeats` and `target_repeats` count each cell's repeats with a value
    of the metric.
    `baseline_reasons` and `target_reasons` list, sorted, the reasons `evaluate`
    rejects the metric in that side's repeats, as a criterion on it would judge
    each repeat with the `timing` of the plan's criteria whose `metric` it is,
    `any` only when all of them say `any`, else `good`, such as `degraded timing`
    or `work exhausted`. With a plan, the repeats are every planned repeat of the
    side's JobSpecs, so a repeat with no record gives `missing record`, one whose
    record has status `failed` gives `run failed`, and one whose record has status
    `skipped` gives `run skipped`, and a neighbor is judged against the cap the
    plan or the site gives it, as `evaluate` judges it. Each side's reasons
    start with its cell's `unsettled_words`.
    `confounds` lists the `fs_type`, mount option, and client keys that differ
    between the sides' records and that the criterion's `vary` does not cover,
    and `vary unchanged: <key>` for each key `vary` lists that does not differ,
    as `evaluate.confounds` finds them.
    When several criteria compare one pair, a row of one criterion's metric
    takes that criterion's `vary`, and any other row the union of each
    criterion's confounds, so no row hides a confound `evaluate` reports.
    `interleaved` says the plan ran both sides in each repeat pass before
    either side's next pass. `rate_metric` is the baseline cell's, the rate that
    judges the workload, so the row whose `metric` it is counts the workload.
    `baseline_cell` and `target_cell` are the `cell` of each side's
    `judged_cells` row, so a reader finds the rows compared even when the label
    names a neighbor."""

    cell_label: str
    phase: str
    metric: str
    baseline: str
    target: str
    baseline_median: float
    target_median: float
    ratio: float | None
    baseline_min: float
    baseline_max: float
    target_min: float
    target_max: float
    baseline_repeats: int
    target_repeats: int
    baseline_reasons: list[str]
    target_reasons: list[str]
    confounds: list[str]
    interleaved: bool
    rate_metric: Literal["throughput_bps", "ops_per_s"]
    baseline_cell: str
    target_cell: str


class GateRow(_Model):
    """One acceptance gate: its tier, its name, its state, and how many of its
    `total` items `passed`. `unit` is the singular noun of one item, such as
    `phase`. `state` is `n/a` when `total` is 0, `ok` when every item passed,
    else the gate's own miss state, `fail` or `warn`. `detail` says in words
    what missed, empty when nothing did."""

    tier: Tier
    gate: str
    state: GateState
    passed: int
    total: int
    unit: str
    detail: str

    def count(self) -> str:
        """Return the gate's count in words, `<passed> of <total> <unit>`, with
        thousands separators and the unit plural unless `total` is 1, such as
        `97 of 100 phases` or `0 of 1 cell`. Raises nothing."""
        noun = self.unit if self.total == 1 else f"{self.unit}s"
        return f"{self.passed:,} of {self.total:,} {noun}"


class FindingRow(_Model):
    """One entry of the issues register: `kind` on one target, with the severity,
    the phrase, and the consequence `FINDINGS` gives it. `count` counts the items
    found, `detail` gives the numbers of the worst, and `scopes` names every item,
    worst first. `target` is a target label, `<target> against <baseline>` for a
    comparison, and None for a plan job or criterion."""

    severity: Severity
    kind: FindingKind
    target: str | None
    count: int
    title: str
    detail: str
    consequence: str
    scopes: list[str]


class ScalingLevel(_Model):
    """One level of a sweep as `judge_scaling` judges it: its verdict, its
    repeats and how many of them count, and, over the counted repeats, the
    efficiency `rate / (level * R1)`, the p99 over P1, and the slowest agent's
    steps over the median agent's. `slowest_resolution` is one step over the
    median agent's steps, the smallest change of `slowest_ratio` the test can
    see, and `slowest_note` is `n/a: <n> agent(s)` when the level's counted
    repeats ran fewer than `MIN_FAIR_AGENTS` agents, where the test cannot
    fail. `cell` is the level's `CellRow.cell` in an `agent_scaling` row, None
    from `judge_scaling` and for a level that has no record. `unrecorded`
    counts the repeats that a plan holds and that left no record, which count
    as repeats that do not count, `degraded` the repeats whose timing is
    degraded, and `exhausted` the repeats whose phase ran out of work, which
    do not count either, `busy` the repeats whose client was not idle,
    which count, and `unsettled` the repeats of a cell whose records leave it
    unsettled, which do not count. `effective_cpus` lists the distinct
    known CPU allocations of the ranks of the counted repeats, None when one is
    unknown or none counts. `effective_cpus_bound` lists, when every counted
    repeat's allocation is hidden above a cgroup namespace root, the distinct
    visible upper bounds of their ranks that `evidence.hidden_bounds` gives,
    else None. `throttled_local_us` aggregates the counted repeats' throttled
    time diagnostic, None unless each has one. Neither changes a verdict or a
    confound. `cpu_policy` lists, sorted, each distinct reason that a counted
    repeat's CPU policy readings did not give its allocation, as
    `evidence.policy_gap` names it, and a level without one has no
    `cpu_policy` key, so a summary of records without readings stays as it
    was. `confound` says why the level does not compare with level 1: its CPU
    allocation, or level 1's, is not proved for the whole phase or differs
    from level 1's, level 1's client facts differ between its repeats or are
    not recorded, or its records differ from level 1's as `evaluate.confounds`
    compares them, as `scaling_confounds` decides. `failed_tests` counts, by
    test, the counted repeats that fail each test of the slowdown rule, as
    `_failed_tests` names them, and `marginal` lists the tests whose median
    lies within `SCALING_MARGIN` of its bound, both empty on a hollow level. On
    busy time, `pooled_p99_ns` is the p99 of the steps of its counted repeats
    pooled and `pooled_steps` their count, both None on the literal basis, and
    `idle_agents` counts the agents of its counted repeats whose pauses filled
    the phase, so they ran no step."""

    level: int
    verdict: Literal["pass", "fail", "mixed", "hollow"]
    repeats: int
    ok_repeats: int
    efficiency: Aggregate | None
    p99_ratio: Aggregate | None
    slowest_ratio: Aggregate | None
    slowest_resolution: Aggregate | None = None
    slowest_note: str | None = None
    cell: str | None = None
    unrecorded: NonNegativeInt = 0
    degraded: NonNegativeInt = 0
    busy: NonNegativeInt = 0
    exhausted: NonNegativeInt = 0
    unsettled: NonNegativeInt = 0
    effective_cpus: list[float] | None = None
    effective_cpus_bound: list[float] | None = None
    throttled_local_us: Aggregate | None = None
    cpu_policy: list[str] = []
    confound: str | None = None
    failed_tests: dict[str, NonNegativeInt] = {}
    marginal: list[str] = []
    pooled_p99_ns: int | None = None
    pooled_steps: int | None = None
    idle_agents: NonNegativeInt = 0
    _hints: list[str] = PrivateAttr(default=[])
    """The `Confound.hints` of `confound`, which no file holds."""

    @model_serializer(mode="wrap")
    def _without_empty_policy(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        doc: dict[str, Any] = handler(self)
        if not self.cpu_policy:
            doc.pop("cpu_policy", None)
        return doc


ScalingBasis = Literal["literal", "think"]
"""What a sweep's levels are judged on: `literal`, steps per second over the
phase wall and each repeat's step p99, or `think`, for a sweep whose steps run
with think time, busy time, the wall less each agent's planned pauses, and the
step p99 of each level's repeats pooled (docs/summary.md, `agent_scaling`)."""


FrontierKind = Literal[
    "between",
    "fails at",
    "at least",
    "unknown beyond",
    "last good",
    "nonmonotonic",
    "no reference",
    "noisy reference",
    "confounded at 1",
]
"""What a sweep's result states, as `judge_scaling` finds it: a frontier
between `last_good` and `first_slow`, `last_good` before a `first_slow` that
failed only on `DEFECT_TESTS`, at least `last_good`, unknown beyond
`last_good` where the scan stopped, or `last_good` before mixed levels; or no
frontier, because a level above `first_slow` passes or level 1 is no
reference, noisy, or confounded (docs/summary.md, `agent_scaling`)."""


class ScalingResult(_Model):
    """The slowdown rule applied to one sweep: each level, the last good level,
    the first slow level, the mixed levels the scan reached, whether a level
    above the first slow one passed, the max over the min of the level 1 rates,
    what the result states and the result in words, the CPU allocation `scope`
    and the confounded level `stop_confound` where the scan stopped, both None
    when no level is stated, and `basis`, what it judged the levels on, as
    `judge_scaling` describes."""

    levels: list[ScalingLevel]
    last_good: int | None
    first_slow: int | None
    mixed: list[int]
    nonmonotonic: bool
    reference_spread: float | None
    frontier_kind: FrontierKind
    text: str
    scope: str | None
    stop_confound: str | None
    basis: ScalingBasis = "literal"


class HeldLine(_Model):
    """What a cell of agent steps held fixed, in words copied from its records:
    the step model, the think time, the workload words of its params, the ranks
    per node, the effective CPUs, the mount, the client, and the build. `short`
    joins the step, think, file count, tree size, share, peer reads, ranks per
    node, and effective CPUs, and `text` joins them all."""

    step: str
    think: str
    workload: list[str]
    placement: str
    effective_cpus: str
    mount: str
    client: str
    build: str
    short: str
    text: str


class AgentScalingRow(ScalingResult):
    """One sweep of the steady cells of an agent scenario, `agent.session` or
    `agent.tools`, found in `cells`, as `_agent_scaling` finds it, judged by
    `judge_scaling`. `sweep` is `agents` for agents per rank at 1 rank
    on 1 node, or `nodes` for 1 rank per node. `run_name` is the `--run` name,
    None without runs. `phase` is the steady phase it judges, `steady`, or
    `steady-<episode>` for each episode of a record with `episodes` above 1,
    each its own sweep. `held` is what the level 1 cell held fixed, None when
    level 1 has no `ok` record."""

    scenario: str
    target_label: str
    run_name: str | None
    sweep: Literal["agents", "nodes"]
    phase: str = "steady"
    held: HeldLine | None = None


Outcome = Literal[
    "ok",
    "failed",
    "skipped",
    "lost",
    "cancelled",
    "not_started",
    "in_flight",
    "incomplete",
]
"""What one campaign attempt came to, as `survivorship.attempt_rows` decides it."""
ENDED: tuple[Outcome, ...] = ("ok", "failed", "skipped", "lost")
"""The outcomes of an attempt that ran to an end, with or without a record."""
CellState = Literal[
    "in flight", "incomplete", "lost", "complete", "failed", "skipped", "missing"
]
"""The state of a plan cell's attempts, as `survivorship.survivorship` decides it."""


class AttemptRow(_Model):
    """One attempt of one job of a campaign, canaries included. `campaign` is the
    campaign's name in the report, `job` is the plan job or canary name, `outcome`
    and `reason` are what `survivorship.attempt_rows` gives, `exit_code` is the
    attempt's, and `run_id` names the record of the job that its log tail names,
    None when no such record is in the campaign dir. `target_label` is the label
    of the campaign job's system in the report. Without a report plan it is the
    label that `_campaign_coverage` gives the job. With a report plan it is the
    one label of the records of the job id at the job's paths in its run, leaving
    out records of other work, else the target of the job's `missing_jobs` entry
    when the report has no site or its site gives the job the same target paths,
    else None (`_campaign_targets`). Canaries and jobs outside the campaign's
    plan have no label. Without a report plan, `records` lists the run ids of
    the records that `_campaign_coverage` binds to the campaign job with that
    label, ok ones included. It is None with a report plan, for canaries, and
    for jobs outside the campaign's plan."""

    campaign: str
    job_id: str
    job: str
    target_label: str | None = None
    records: list[str] | None = None
    role: Literal["canary", "plan"]
    attempt: int
    outcome: Outcome
    exit_code: int | None
    run_id: str | None
    reason: str | None


class SurvivorshipRow(_Model):
    """The attempts of one plan cell of a campaign: the plan JobSpecs of one plan
    job and target that differ only in `repeat_index`, as `survivorship.survivorship`
    counts them. `attempts` counts the attempts that ended `ok`, `failed`,
    `skipped`, or `lost`. `lost_detail` names each lost attempt as `job <job_id>
    attempt <n>: <reason>`, in campaign order. `campaign` is the campaign's name in
    the report. `scenario` and `ranks` are the benchmark and ranks of the cell's
    plan JobSpecs."""

    campaign: str
    job: str
    target_label: str
    cell_label: str
    scenario: str
    ranks: int
    planned: int
    attempts: int
    ok: int
    failed: int
    skipped: int
    lost: int
    cancelled: int
    not_started: int
    in_flight: int
    incomplete: int
    state: CellState
    lost_detail: list[str]


AnchorState = Literal["ok", "drifted", "unknown", "none"]

ANCHOR_DRIFT = Fraction(5, 4)
"""A choice (docs/qualification.md, Anchors): the most that a campaign's end
anchor may differ from its start anchor, as a ratio of op rates or of p50
latencies, before the campaign reads as drifted."""


class AnchorRow(_Model):
    """One run of the plan's anchor in a campaign named `campaign`: `at` the
    start or the end, its job id, and the record of that job that `evaluate`
    would pick, its run id, status, start, and end, all None without a record.
    `phase` is the first measured phase of an `ok` record, and `ops_per_s` and
    `latency_p50_ns` are its op rate and op latency p50, all None without an
    `ok` record. A p50 at or above the phase's `latency_open_from_ns` says only
    that the p50 is at least that edge."""

    campaign: str
    at: Literal["start", "end"]
    job_id: str
    run_id: str | None
    status: Literal["ok", "failed", "skipped"] | None
    started_at: _UtcTime | None
    finished_at: _UtcTime | None
    phase: str | None
    ops_per_s: float | None
    latency_p50_ns: int | None
    latency_open_from_ns: int | None = None


class XcheckRow(_Model):
    """One `prism.xcheck/v1` document that `prism report --xcheck` read from
    `file`, the fields below copied from it, never judged again. `reference` is
    the tool's name and `display_version`, `license`, `origin`, and `sha256` are
    the tool's, and `result` is `result_text` of the document. A ratio row holds
    the median ratio, its interval, and the band it was judged by, and an outcome
    row each side's count and the bounds of its share, which are None when the
    counts could not be judged. `world_size` and `num_nodes` are those of PRISM's
    runs. Every number a row does not hold is None."""

    case: str
    scenario: str
    scenario_version: int | None
    fs_type: str
    mode: XcheckMode
    row: str
    statistic: str
    reference: str
    license: str
    origin: Literal["pinned", "host"] | None
    sha256: str | None
    verdict: XcheckVerdict
    result: str
    median_ratio: float | None = None
    interval_lo: float | None = None
    interval_hi: float | None = None
    band_lo: float | None = None
    band_hi: float | None = None
    prism_k: int | None = None
    prism_n: int | None = None
    tool_k: int | None = None
    tool_n: int | None = None
    prism_lo: float | None = None
    prism_hi: float | None = None
    tool_lo: float | None = None
    tool_hi: float | None = None
    source_digest: str | None
    params: dict[str, Any]
    world_size: int | None = None
    num_nodes: int | None = None
    file: str


class CampaignRow(_Model):
    """One campaign dir of `prism report`: its `name` in the report,
    its `nonce`, the `records` in its `records` dir, its attempts that ended,
    canaries included, its `lost` and `not_started` attempts, and the `verdict`
    of the plan on its records. `anchor_drift` and `anchor_state` are what
    `anchor_drift` gives for its anchor's runs, and `outside_window` is what
    `outside_window` counts. A true `anchor_drift_lower_bound` means the drift
    is at least `anchor_drift`. `max_job_minutes` is the time limit of each
    attempt from the campaign's `campaign.json`. `sbatch` holds the directives
    that `campaign_sbatch` gives from the campaign dir's site copy, which its
    last submit or a status rebuild wrote."""

    name: str
    nonce: str | None
    records: int
    attempts: int
    lost: int
    not_started: int
    max_job_minutes: int
    sbatch: list[str] = []
    verdict: Verdict
    anchor_drift: float | None
    anchor_drift_lower_bound: bool = False
    anchor_state: AnchorState
    outside_window: int


def campaign_sbatch(launch: LaunchSpec) -> list[str]:
    """Return `--partition=<p>` and `--account=<a>` for those `launch` sets, then
    its sbatch entries in order. An entry with a word from `sbatch_words` that
    is `--nodelist` or `--exclude`, alone or before `=`, or that starts with
    `-w` or `-x`, reads as its words joined by spaces, with each such word and
    its argument replaced by the host count and action, whatever word comes
    before it. A missing, invalid, or file argument gives just the action.
    Other entries keep their text. Raises nothing."""
    actions = {
        "--nodelist": "listed",
        "-w": "listed",
        "--exclude": "excluded",
        "-x": "excluded",
    }
    entries = [
        f"--{name}={value}"
        for name, value in (
            ("partition", launch.partition),
            ("account", launch.account),
        )
        if value is not None
    ]
    for entry in launch.sbatch:
        words = iter(sbatch_words(entry) or ())
        shown = []
        changed = False
        for word in words:
            option, equals, hosts = word.partition("=")
            if word.startswith(("-w", "-x")) and len(option) > 2:
                option, equals, hosts = word[:2], "", word[2:]
            if (action := actions.get(option)) is None:
                shown.append(word)
                continue
            changed = True
            if not (equals or hosts):
                hosts = next(words, "")
            count = None if "/" in hosts else _host_count(hosts)
            if count is None:
                shown.append(f"nodes {action}")
            else:
                noun = "node" if count == 1 else "nodes"
                # A product of valid ranges can exceed Python's int-to-text limit.
                shown.append(f"{Decimal(count)} {noun} {action}")
        entries.append(" ".join(shown) if changed else entry)
    return entries


def _host_count(hostlist: str) -> int | None:
    """Count the hosts in one pass over the list. Sum each name's product of
    bracket group sizes. Return None for a malformed list. Raises nothing."""
    total = 0
    name_size = 1
    name_start = 0
    item_start: int | None = None
    group_size = 0
    for i, char in enumerate(hostlist):
        if item_start is not None:
            if char == "[":
                return None
            if char not in ",]":
                continue
            lo, dash, hi = hostlist[item_start:i].partition("-")
            if not (lo.isascii() and lo.isdecimal()) or (
                dash and not (hi.isascii() and hi.isdecimal())
            ):
                return None
            try:
                low = int(lo)
                high = int(hi) if dash else low
            except ValueError:
                return None
            if high < low:
                return None
            group_size += high - low + 1
            if char == "]":
                name_size *= group_size
                item_start = None
            else:
                item_start = i + 1
        elif char == "[":
            group_size = 0
            item_start = i + 1
        elif char == "]":
            return None
        elif char == ",":
            if i == name_start:
                return None
            total += name_size
            name_size = 1
            name_start = i + 1
    return (
        total + name_size if item_start is None and name_start < len(hostlist) else None
    )


ReplicationMetric = Literal[
    "ops_per_s", "throughput_bps", "latency_p50_ns", "latency_p99_ns"
]
"""The cell metrics that `replication` compares: the cell's `rate_metric`, and
its op latency p50 and p99."""
ReplicationState = Literal[
    "replicated", "differs", "no band", "not comparable", "hollow", "missing"
]
"""How a `replication` row reads, as `replication.replication_rows` decides it."""


class ReplicationRow(_Model):
    """One metric of one `all` cell, phase, role, and pass in the campaigns of
    `prism report --campaign`, as `replication.replication_rows` judges it.
    `export` is the export of the cell's targets, as `target_exports` gives it,
    joined by commas. `medians` holds the cell's median in each campaign, in
    `campaigns` order, None where a campaign lacks the cell. `log_ratio` is the
    natural log of the largest median over the smallest, None when a campaign
    lacks the cell, and `band` the log of the A/A band that judged the row, None
    without one. `pooled_median` is the lower median of the cell's repeats in
    every campaign. `reason` says why the row is neither `replicated` nor
    `differs`."""

    cell: str
    cell_label: str
    scenario: str
    phase: str
    role: Role | None
    pass_: Pass | None = Field(alias="pass")
    target_label: str
    fs_type: str
    export: str
    metric: ReplicationMetric
    medians: list[float | None]
    log_ratio: float | None
    band: float | None
    pooled_median: float
    state: ReplicationState
    reason: str | None


class AgentCostRow(_Model):
    """One agent scenario's steady cell on a shared target beside one node-local
    cell of its run, phase, params but `iterations`, ranks per node, and agents
    per rank, as `_agent_cost` pairs them at the same placement or falls back to
    one node. `world_size` and `num_nodes` are the shared cell's. A shared cell
    with no such partner has `state` `unpaired` with its reason in `reasons`.
    `profile` hashes the run and the params but `iterations` and
    `agents_per_rank`, which the cells of one sweep shape share. Each cost is the
    shared cell's latency aggregate minus the node-local cell's: the medians,
    then the shared min minus the node-local max and the shared max minus the
    node-local min (docs/summary.md, `agent_cost`)."""

    scenario: str
    phase: str
    run_name: str | None
    profile: str
    shared_cell: str
    shared_label: str
    shared_fs_type: str
    world_size: int
    num_nodes: int
    agents_per_rank: int
    local_cell: str | None = None
    local_label: str | None = None
    local_fs_type: str | None = None
    cost_p50_ns: float | None = None
    cost_p50_low_ns: float | None = None
    cost_p50_high_ns: float | None = None
    cost_p99_ns: float | None = None
    cost_p99_low_ns: float | None = None
    cost_p99_high_ns: float | None = None
    cost_share: float | None = None
    share_reason: str | None = None
    think: str | None = None
    think_p50_ns: float | None = None
    part_cost_ms: dict[str, float] | None = None
    local_p99_ratio: float | None = None
    local_verdict: Literal["pass", "fail", "mixed", "hollow"] | None = None
    local_failed_tests: dict[str, NonNegativeInt] = {}
    state: Literal["paired", "hollow", "unpaired"]
    reasons: list[str]
    confounds: list[str] = []
    caveats: list[str] = []


StripState = Literal["pass", "fail", "mixed", "hollow", "not run"]
"""The state of one level of a sweep's strip."""


class StripLevel(_Model):
    """One level of a sweep from 1 to its highest tested level: its verdict, or
    `not run` for a doubling that the sweep did not test."""

    level: int
    state: StripState


class SurfaceLevel(_Model):
    """One tested level of a `capacity_surface` row: its `agent_scaling` level
    beside the numbers of its cell and of the first `agent_cost` row of that
    cell. The cell fields are None for a level with no `ok` record, and the cost
    fields for a node-local or unpaired cell (docs/summary.md,
    `capacity_surface`)."""

    level: int
    cell: str | None
    num_nodes: int
    verdict: Literal["pass", "fail", "mixed", "hollow"]
    failed_tests: dict[str, NonNegativeInt]
    marginal: list[str]
    confound: str | None
    agents_per_node: int | None = None
    p50_ns: Aggregate | None = None
    p99_ns: Aggregate | None = None
    ops_per_s_per_node: Aggregate | None = None
    agent_cpu_pct: Aggregate | None = None
    node_cpu_busy_pct: Aggregate | None = None
    effective_cpus: str = "unknown: not recorded"
    switches_per_step: Aggregate | None = None
    client_rpcs_per_s: Aggregate | None = None
    cost_p50_ns: float | None = None
    cost_p99_ns: float | None = None
    cost_share: float | None = None


class CapacitySurfaceRow(_Model):
    """One `agent_scaling` row with what a capacity view draws of it, as
    `_capacity_surface` gathers it: its levels from 1 to the highest tested,
    each tested level's numbers, the level with the most steps per second per
    node, the tests that failed at the first slow level, the per-step values
    that moved, and for a `nodes` sweep on a shared target its result in agents
    (docs/summary.md, `capacity_surface`)."""

    scenario: str
    phase: str
    target_label: str
    run_name: str | None
    sweep: Literal["agents", "nodes"]
    fs_type: str | None
    role: Literal["shared", "node-local control"] | None
    held: HeldLine | None
    frontier: str
    frontier_kind: FrontierKind
    last_good: int | None
    first_slow: int | None
    peak: int | None
    strip: list[StripLevel]
    levels: list[SurfaceLevel]
    binding: str | None
    signals: str | None
    agents_text: str | None


LeadMetric = Literal["latency_p50_ns", "ops_per_s_per_node"]
"""The metrics of a `lead_map` row: the step p50, where lower leads, and steps
per second per node, where higher leads."""


class LeadEntry(_Model):
    """One shared target's cell at one level of a `lead_map` row, with its value
    of the row's metric."""

    system: str
    cell: str
    value: Aggregate


class LeadLevel(_Model):
    """One level of a `lead_map` row, as `_lead_level` judges it. `entries` are
    in lead order, and `groups` holds their systems by `lead_groups`, best
    first. `leader` and `ratio`, the next group's best median over the
    leader's median for a latency or the leader's over it for a rate, are set
    when `margin` is `stands` or `replicate`. `confounds` holds what any two
    systems' records differ in and each system's confounded sweep level, and
    `hollow` why a system's cell is hollow,
    as `_hollow` names it after `<system>: `."""

    level: int
    entries: list[LeadEntry]
    groups: list[list[str]]
    leader: str | None = None
    margin: Literal["stands", "replicate", "tie", "confounded", "hollow", "one system"]
    ratio: float | None = None
    confounds: list[str] = []
    hollow: list[str] = []


class LeadMapRow(_Model):
    """Which shared target leads each level of one sweep of one `agent.session`
    profile, the params but `iterations` and `agents_per_rank`, that two or
    more shared targets ran, as `_lead_map` finds it. `sweep` is `agents` for
    agents per rank at 1 rank on 1 node, or `nodes` for 1 rank per node at
    `agents_per_node`. `held` is the held line of the profile without its
    effective CPUs, and `text` states the levels each system leads and
    where the lead changes (docs/summary.md, `lead_map`)."""

    phase: str
    sweep: Literal["agents", "nodes"]
    agents_per_node: int | None
    profile: str
    held: str
    metric: LeadMetric
    systems: list[str]
    levels: list[LeadLevel]
    text: str


class Summary(_Model):
    """A summary of run records. `verdict` and `criteria` come from the plan
    verdict, and `missing_jobs` lists the plan's JobSpecs with no `ok` record, as
    the function `missing_jobs` builds it, with each `target` renamed by
    `--label`. Without a report plan, `_campaign_coverage` counts a job once per
    run, target label, target paths, and neighbor paths. Each missing entry also
    lists the run ids of the records bound to the job as `records`.
    `classification`, `gates`, and `findings` judge the other tables, as
    `build_summary` describes. Record units only: ns, bytes, bytes per second."""

    schema_: Literal["prism.summary/v5"] = Field(
        default="prism.summary/v5", alias="schema"
    )
    verdict: Verdict | None
    classification: Classification
    run_names: list[str]
    missing_jobs: list[dict[str, Any]]
    runs: list[RunRow]
    phases: list[PhaseRow]
    failed_phases: list[FailedPhaseRow] = []
    cells: list[CellRow]
    nodes: list[NodeRow]
    ranks: list[RankRow]
    seconds: list[SecondRow]
    intervals: list[IntervalRow]
    slow_ops: list[SlowOpRow]
    metrics: list[MetricRow]
    semantics: list[SemanticsRow]
    hazards: list[HazardRow] = []
    writeback: list[WritebackRow] = []
    record_plane: list[RecordPlaneRow] = []
    criteria: list[CriterionRow]
    comparisons: list[ComparisonRow]
    cell_pairs: list[CellPairRow] = []
    gates: list[GateRow]
    findings: list[FindingRow]
    agent_scaling: list[AgentScalingRow] = []
    attempts: list[AttemptRow] = []
    survivorship: list[SurvivorshipRow] = []
    agent_cost: list[AgentCostRow] = []
    lead_map: list[LeadMapRow] = []
    campaigns: list[CampaignRow] = []
    anchors: list[AnchorRow] = []
    xchecks: list[XcheckRow] = []
    capacity_surface: list[CapacitySurfaceRow] = []
    replication: list[ReplicationRow] = []
    tools: list[ToolRow] = []
    clients: list[ClientRow] = []
    capabilities: list[CapabilityRow] = []
    capability_skips: list[CapabilitySkipRow] = []


class CampaignJobs(NamedTuple):
    """One campaign dir in a report: `name`, the campaign's name in the report,
    as `AttemptRow.campaign` and `CampaignRow.name` give it, `jobs`, its plan
    expanded on its own `site`, anchors included, `run`, its `--run` name or
    None without `--run`, and `records`, the run ids of its own `records` dir."""

    name: str
    site: SiteProfile
    jobs: Sequence[PlannedJob]
    run: str | None
    records: Collection[str]


def build_summary(
    records: Sequence[RunRecord],
    plan: QualificationPlan | None = None,
    verdict: PlanVerdict | None = None,
    site: SiteProfile | None = None,
    labels: Mapping[str, str] | None = None,
    runs: Mapping[str, str] | None = None,
    raws: Mapping[str, Mapping[str, list[Any]]] | None = None,
    attempts: Sequence[AttemptRow] = (),
    survivorship: Sequence[SurvivorshipRow] = (),
    campaigns: Sequence[CampaignRow] = (),
    anchors: Sequence[AnchorRow] = (),
    xchecks: Mapping[str, XcheckDocument] | None = None,
    replication: Sequence[ReplicationRow] = (),
    *,
    campaign_jobs: Sequence[CampaignJobs] = (),
) -> Summary:
    """Return the summary of `records`, every list sorted by its key columns so the
    same records give the same summary.

    `runs` holds every record by `started_at`, then `run_id`. `phases` holds the
    measured phases of each selected `ok` record, so warmups and failed runs never
    reach a chart, and `cells` groups them, leaving out `node_sweep` sub-phases.
    `failed_phases` holds the measured phases of every `failed` record, selected
    or not, as evidence from a failed run, with the poll fields of `raws` where it
    gives them, and no other table counts them.
    `nodes`, `ranks`, `seconds`, `intervals`, and `slow_ops` split those same
    phases by node, rank, full second, full interval, and slow op, and `metrics`
    gives their statistics in long form. `semantics` holds the checks of every
    record, so a promised violation in a failed run still shows, and `writeback`
    the `writeback_errors` entries of every record, each with its node's host.
    `hazards` holds the `HazardRow`s of `cells`, and `record_plane` the
    `RecordPlaneRow`s, both in `cells` order. `comparisons`
    compares the cells that differ only in target, or with `plan` the two sides of each
    `baseline_target` criterion, by baseline, target, label, and phase.
    `cell_pairs` holds the pairs of `_cell_pairs`, each group of cells that it
    pairs in the `cells` order of its first cell. Every other
    table but `runs`, `cells`, and `cell_pairs` is in `runs` order, then in the record's phase or
    check order, then by node, by `per_rank` order, by second, by interval, or in
    `slow_ops` order. With `plan`, a record matches its JobSpec by `job_id` for
    `job`, `repeat`, and `target_label`. A plan target that the selected `ok`
    records measured on two or more `<fs_type>:<path template>` mounts, as on two
    sites, gains ` (<mount>)` in each record's target label, as `_mount_words`
    writes it, and a `split target` finding names it. A `baseline_target`
    criterion pairs by plain plan target name, so it then pairs no cells of it.
    Without `plan`, or for a record of no JobSpec,
    `repeat` is the rank of `started_at` among the cell's selected records and
    `target_label` is `<fs_type>:<path_template>`. Without `plan`, a cell keys on
    the export of each target's `mount_source`, as `_split_source` takes it, so
    repeats pool across hosts that mount one export with different options, which
    a `mount drift` finding names, or reach it through different server
    addresses, which a `server addresses` finding names, and a target label entry
    gains ` (<export>)` when another export shares its path. With or without
    `plan`, repeats and the points of a sweep pool across hosts whose filesystem
    clients differ, which a `client drift` finding names, and the repeats of a
    cell pool records that ran different tool binaries, which a `mixed
    toolchain` finding names, and `tools` lists the tools that the nodes of
    those records identified, per target. `capabilities` gives what the nodes
    of each target's selected records probed for each capability, by target
    label in probe order, and `capability_skips` each selected record whose
    error names a capability, in `runs` order.
    `site` gives the QoS caps that `evaluate` judges a neighbor against, as
    `prism report --plan --site` passes it. `labels` renames each target entry
    as `prism report --label` passes it, including the `target` and
    `baseline_target` of `criteria` and the `target` of `missing_jobs`.
    A `baseline_target` criterion pairs the renamed targets.
    `runs` maps each record's `run_id` to the name of its labelled record set, in
    the order of `prism report --run`, so two runs of one target stay apart. Then
    selection picks within each run, a cell holds one run, `target_label` is the
    run name when each run has one target, else `<run> <target label>`.
    `comparisons` pairs each target of the first run with the target of the same
    name, after `--label`, in each other run.

    `raws` holds the raw side files that `prism report` read for each record of
    a scenario of `RAW_PHASES`, by `run_id`, then phase, then one parsed doc per
    rank, None for a rank with no readable file. With it, each `all` cell of
    those phases gains the fields `_side_fields` reads, a phase of such a record
    whose ranks have no doc gains the caveat `no raw side file`, and
    `agent_scaling` judges each sweep that `_agent_scaling`
    finds among the selected records, a failed or skipped one, or a planned
    repeat with no record, counting as a repeat that does not count, and
    `agent_cost` pairs the shared and node-local cells of those phases as
    `_agent_cost` describes, `capacity_surface` gathers each sweep as
    `_capacity_surface` describes, and `lead_map` ranks their shared targets
    as `_lead_map` describes. Without it those fields are None, no such
    caveat is added, and `agent_scaling`, `agent_cost`, `capacity_surface`,
    and `lead_map` are empty.

    `attempts` and `survivorship` hold the rows of the attempts and plan cells of
    one or more campaigns, as `survivorship.attempt_rows` and
    `survivorship.survivorship` build them, `campaigns` one row per campaign,
    and `anchors` the rows of each campaign's anchor runs, as `anchor_rows`
    builds them, each copied into the table of its name. With attempts, `gates`
    gains `attempts left a record` and `findings` its `lost attempt` and
    `unattributed record` hits. With a campaign whose plan has an anchor,
    `gates` gains `anchors within 1.25x` and `findings` an `anchor drift` hit
    for each campaign whose anchor drifted.
    `campaign_jobs` gives attempts their target labels. Without `plan`, it
    also supplies the jobs for `missing_jobs` and the plan jobs gate.
    `_campaign_coverage` labels each job using its campaign's records, counts
    it once per run, target label, target paths, and neighbor paths, and gives
    its attempts the run ids of the records bound to it.

    `xchecks` maps each file of `prism report --xcheck` to its cross-check
    document, which `xchecks` copies, a row each, sorted by `case`, `fs_type`,
    `mode`, and `row`, and `findings` gains a `cross-check out of band` hit for
    each compare document whose verdict is `out_of_band`.

    `replication` holds the rows that `replication.replication_rows` judged
    over two or more campaigns, copied into the table of its name. With rows,
    `gates` gains `campaigns agree within the A/A band` and `findings` a `not
    replicated` hit for each row that `differs`.

    The records of the plan's anchor runs stay in `runs`, `missing_jobs`,
    `semantics`, and the gates of those tables, so a promise that an anchor run
    broke fails `POSIX promises held`, and leave every other table, so no cell,
    comparison, or sweep pools them.

    `gates` holds the acceptance gates of `_gates` in tier order, counting the
    JobSpecs of `plan` or the jobs of `campaign_jobs`, and `findings`
    the issues register of `_findings`, most severe first. `classification` is
    `qualification <verdict>` with a verdict, else `incomplete` when an execution
    gate fails or `phases` is empty, else `repeatable` when every cell has at
    least `MIN_CLEAR_REPEATS` repeats, or, without cells, every node-sweep
    sub-phase, else `first pass`.

    Pure: no IO. Raises `UsageError` with kind `validation` when `plan` is invalid
    on `site`, as `expand` does, when a key of `labels` names no target of
    `records`, when `labels` gives two targets of one run the same name, or when
    distinct target entries or runs print the same target label.
    """
    every = [] if plan is None else expand(plan, site, require_paths=False)
    jobs = {} if plan is None else {j.name: j for j in [*plan.jobs, *anchor_jobs(plan)]}
    planned = [p for p in every if p.spec.anchor is None]
    found = planned_records(site, every, records)
    wrong = {id(r): why for r, why in wrong_work(site, every, records)}
    renames = labels or {}
    run_of = dict(runs or {})
    names = list(dict.fromkeys(run_of.values()))
    all_rows, split = _runs(records, every, renames, run_of, wrong)
    anchor_ids = {p.spec.job_id for p in every if p.spec.anchor is not None}
    rows = [
        (r, keys, repeat)
        for r, keys, repeat, _ in all_rows
        if r.job_id not in anchor_ids
    ]
    label_runs = {keys["target_label"]: run_of.get(r.run_id, "") for r, keys, _ in rows}
    label_entries = {keys["target_label"]: entries for _, keys, _, entries in all_rows}
    kept: list[tuple[RunRecord, dict[str, Any], int]] = []
    unkept: list[tuple[RunRecord, dict[str, Any]]] = []
    for r, keys, repeat in rows:
        if counts_as_result(repeat is not None, r.status):
            assert repeat is not None  # a counted record is selected
            kept.append((r, keys, repeat))
        elif repeat is not None:
            unkept.append((r, keys))
    counted = [(keys["target_label"], r) for r, keys, _ in kept]
    arms: dict[str, list[tuple[int, RunRecord]]] = {}
    for r, keys, repeat in kept:
        arms.setdefault(keys["cell"], []).append((repeat, r))
    phases = _per_record(kept, _phase_rows)
    scaling: list[AgentScalingRow] = []
    cost: list[AgentCostRow] = []
    surface: list[CapacitySurfaceRow] = []
    leads: list[LeadMapRow] = []
    harness: list[_Hit] = []
    by_id = {r.run_id: r for r, _, _ in kept}
    if raws is not None:
        phases = [_raw_caveats(row, by_id[row.run_id], raws) for row in phases]
        harness = _harness_hits(phases, by_id, raws)
    of_cell: dict[str, list[RunRecord]] = {}
    for r, keys, _, _ in all_rows:
        of_cell.setdefault(keys["cell"], []).append(r)
    left = {cell: unsettled(each) for cell, each in of_cell.items()}
    run_rows = [
        _run_row(
            r,
            keys,
            repeat is not None,
            run_of.get(r.run_id),
            entries,
            raws or {},
            wrong.get(id(r)),
        ).model_copy(
            update={
                "unsettled": left[keys["cell"]] is not None
                and unsettled_record(r) is not None
            }
        )
        for r, keys, repeat, entries in all_rows
    ]
    semantics = [
        SemanticsRow(
            **keys,
            **c.model_dump(),
            hosts=host_count(r),
            faults_recorded="faults" in c.model_fields_set,
        )
        for r, keys, _, _ in all_rows
        for c in r.semantics
    ]
    defects = kept_defects(run_rows, semantics)
    repeats = _cell_groups(phases)
    cells = [
        _mode_fields(
            c.model_copy(
                update={"defects": defects.get(c.cell, []), "unsettled": left[c.cell]}
            ),
            repeats[group_key(c)],
            by_id,
            raws,
        )
        for c in _cells(phases)
    ]
    if raws is not None:
        groups: dict[tuple[Any, ...], list[PhaseRow]] = {}
        for row in phases:
            if raw_phase(row.scenario, row.phase) and (
                row.direction,
                row.sweep_nodes,
            ) == ("all", None):
                groups.setdefault(group_key(row), []).append(row)
        cells = [
            _side_fields(c, groups.get(group_key(c), []), by_id, raws) for c in cells
        ]
        recorded = {r.job_id for r, _, repeat in rows if repeat is not None}
        scaling = _agent_scaling(
            cells,
            groups,
            by_id,
            run_of,
            planned,
            raws,
            unkept,
            [p for p in planned if p.spec.job_id not in recorded],
        )
        cost = _agent_cost(cells, groups, by_id, run_of, raws, scaling, unkept)
        surface = _capacity_surface(scaling, cells, cost)
        leads = _lead_map(cells, groups, by_id, raws, scaling)
    pairs = _pairs(
        cells, arms, plan, planned, renames, label_runs, label_entries, names
    )
    missing = missing_jobs(every, found, renames) if plan is not None else []
    planned_count = len(every)
    if campaign_jobs:
        bound: Mapping[tuple[str, str], list[str]] = {}
        if plan is None:
            targets, bound, missing, planned_count = _campaign_coverage(
                campaign_jobs, records, run_rows, renames
            )
        else:
            targets = _campaign_targets(
                campaign_jobs,
                records,
                run_rows,
                {m["job_id"]: m["target"] for m in missing},
                None
                if site is None
                else {p.spec.job_id: tuple(_names(p.spec.target)) for p in every},
            )
        campaign_names = {c.name for c in campaign_jobs}
        attempts = [
            a.model_copy(
                update={
                    "target_label": targets.get((a.campaign, a.job_id)),
                    "records": bound.get((a.campaign, a.job_id)),
                }
                if a.role == "plan"
                else {"target_label": None, "records": None}
            )
            if a.campaign in campaign_names
            else a
            for a in attempts
        ]
    draft = Summary(
        verdict=None if verdict is None else verdict.verdict,
        classification="incomplete",
        missing_jobs=missing,
        run_names=names,
        runs=run_rows,
        phases=phases,
        failed_phases=[
            row
            for r, keys, _ in rows
            if r.status == "failed"
            for row in _failed_rows(r, keys, raws)
        ],
        cells=cells,
        nodes=_per_record(kept, _node_rows),
        ranks=_per_record(kept, _rank_rows),
        seconds=_per_record(kept, _second_rows),
        intervals=_per_record(kept, _interval_rows),
        slow_ops=_per_record(kept, _slow_op_rows),
        metrics=_per_record(kept, _metric_rows),
        semantics=semantics,
        hazards=_hazard_rows(cells, phases, by_id),
        writeback=[
            WritebackRow(
                **keys,
                **w.model_dump(),
                host=dict(enumerate(r.ranks.node_hosts)).get(w.node),
            )
            for r, keys, _, _ in all_rows
            for w in r.writeback_errors or []
        ],
        record_plane=_record_plane_rows(cells, phases, by_id),
        criteria=[]
        if verdict is None
        else [_criterion_row(c, jobs.get(c.job), renames) for c in verdict.results],
        comparisons=_comparisons(
            pairs,
            phases,
            arms,
            plan,
            _judged_repeats(found, arms, planned),
            raws or {},
        ),
        cell_pairs=_cell_pairs(cells, arms, raws or {}, label_runs, names),
        gates=[],
        findings=[],
        agent_scaling=scaling,
        attempts=list(attempts),
        survivorship=list(survivorship),
        campaigns=list(campaigns),
        anchors=list(anchors),
        agent_cost=cost,
        xchecks=sorted(
            (_xcheck_row(file, doc) for file, doc in (xchecks or {}).items()),
            key=lambda x: (x.case, x.fs_type, x.mode, x.row),
        ),
        capacity_surface=surface,
        lead_map=leads,
        replication=list(replication),
        tools=_tool_rows(kept),
        clients=_client_rows(counted),
        capabilities=_capability_rows(rows),
        capability_skips=_capability_skips(rows),
    )
    gates = _gates(draft, planned_count)
    return draft.model_copy(
        update={
            "classification": _classify(draft, gates),
            "gates": gates,
            "findings": _findings(
                draft,
                [
                    *(_split_hits(split) if planned else _host_hits(counted)),
                    *_client_hits(counted),
                    *_toolchain_hits(kept),
                    *harness,
                ],
            ),
        }
    )


def _criterion_row(
    c: CriterionResult, job: PlanJob | None, renames: Mapping[str, str]
) -> CriterionRow:
    """Return the row of `c`, a result of the plan job `job`, with its `target`,
    each name of a target list, its `baseline_target`, and its own target renamed
    by `renames`, as the cells name them."""
    t, base = c.target, c.baseline_target
    target = renames.get(t, t) if isinstance(t, str) else [renames.get(x, x) for x in t]
    baseline = None if base is None else renames.get(base, base)
    return CriterionRow(
        **{**c.model_dump(), "target": target, "baseline_target": baseline},
        scenario=None if job is None else job.scenario,
        target_label=None if job is None else plan_target_label(job.target, renames),
    )


def _xcheck_row(file: str, doc: XcheckDocument) -> XcheckRow:
    """Return the row of the document `doc` read from `file`."""
    r = doc.result
    numbers: dict[str, Any] = {}
    if isinstance(r, RatioResult):
        numbers = {"median_ratio": r.median_ratio}
        numbers |= dict(zip(("interval_lo", "interval_hi"), r.interval))
        numbers |= dict(zip(("band_lo", "band_hi"), r.band))
    elif isinstance(r, OutcomeResult):
        numbers = {"prism_k": r.prism.k, "prism_n": r.prism.n}
        numbers |= {"tool_k": r.reference.k, "tool_n": r.reference.n}
        numbers |= dict(zip(("prism_lo", "prism_hi"), r.prism_bounds or ()))
        numbers |= dict(zip(("tool_lo", "tool_hi"), r.reference_bounds or ()))
    tool = doc.tool
    return XcheckRow(
        case=doc.case,
        scenario=doc.scenario,
        scenario_version=doc.scenario_version,
        fs_type=doc.fs_type,
        mode=doc.mode,
        row=doc.row,
        statistic=doc.statistic,
        reference=f"{tool.name} {display_version(tool.version)}",
        license=tool.license,
        origin=tool.origin,
        sha256=tool.sha256,
        verdict=doc.verdict,
        result=result_text(doc),
        source_digest=doc.source_digest,
        params=doc.params,
        world_size=doc.world_size,
        num_nodes=doc.num_nodes,
        file=file,
        **numbers,
    )


def xcheck_rows_for(
    scenario: str,
    version: int | None,
    params: Mapping[str, Any],
    world_size: int,
    num_nodes: int,
    fs_type: str,
    source_digest: str | None,
    rows: Sequence[XcheckRow],
) -> list[XcheckRow]:
    """Return the compare rows of `rows` that cover one cell on one filesystem:
    those of `scenario` at `version` on `fs_type` whose PRISM runs ran on the
    cell's `world_size` ranks and `num_nodes` nodes, whose params equal the cell's
    `params`, every one, and whose `source_digest` equals the cell's, both known,
    in `rows` order. A row or a cell that names no build covers or is covered by
    nothing. Raises nothing."""
    cell = (scenario, version, world_size, num_nodes, fs_type)
    return [
        r
        for r in rows
        if r.mode == "compare"
        and (r.scenario, r.scenario_version, r.world_size, r.num_nodes, r.fs_type)
        == cell
        and r.params == dict(params)
        and source_digest is not None
        and r.source_digest == source_digest
    ]


def anchor_rows(
    campaign: str,
    site: SiteProfile | None,
    planned: Sequence[PlannedJob],
    records: Sequence[RunRecord],
) -> list[AnchorRow]:
    """Return the start row and the end row of the anchor runs of `planned`, the
    `expand` list of a plan on `site`, among `records`, the records of the
    campaign named `campaign`, or no row for a plan without an anchor. Raises
    nothing."""
    anchors = [(p, at) for p in planned if (at := p.spec.anchor) is not None]
    found = planned_records(site, [p for p, _ in anchors], records)
    rows = []
    for p, at in anchors:
        r = found[p.spec.job_id][-1] if found[p.spec.job_id] else None
        phase = _measured(r)[0] if r is not None and r.status == "ok" else None
        rows.append(
            AnchorRow(
                campaign=campaign,
                at=at,
                job_id=p.spec.job_id,
                run_id=None if r is None else r.run_id,
                status=None if r is None else r.status,
                started_at=None if r is None else r.started_at,
                finished_at=None if r is None else r.finished_at,
                phase=None if phase is None else phase.name,
                ops_per_s=None if phase is None else phase.ops_per_s,
                latency_p50_ns=None if phase is None else phase.latency.p50_ns,
                latency_open_from_ns=None
                if phase is None
                else phase.latency.open_from_ns,
            )
        )
    return rows


def _drift_ratios(start: AnchorRow, end: AnchorRow) -> dict[str, tuple[float, bool]]:
    """Return each drift ratio of the anchor runs `start` and `end`, with whether the
    drift is at least that ratio rather than equal to it. When both runs know the values
    above 0, divide the larger op rate or p50 by the smaller. A p50 at or above its
    run's `latency_open_from_ns` says only that the p50 is at least that edge. With both
    p50s in the open top bin, their ratio is unknown and left out. With one, the drift
    is at least that p50 over the other run's. Keep that ratio only above `ANCHOR_DRIFT`
    by `stats.above`, since otherwise it cannot decide whether the anchor drifted."""
    ratios: dict[str, tuple[float, bool]] = {}
    start_rate, end_rate = start.ops_per_s, end.ops_per_s
    if start_rate and end_rate:
        ratios["op rate"] = (
            max(start_rate, end_rate) / min(start_rate, end_rate),
            False,
        )
    a, b = start.latency_p50_ns, end.latency_p50_ns
    if not a or not b:
        return ratios
    start_bound = (
        start.latency_open_from_ns is not None and a >= start.latency_open_from_ns
    )
    end_bound = end.latency_open_from_ns is not None and b >= end.latency_open_from_ns
    if not (start_bound or end_bound):
        ratios["p50"] = (max(a, b) / min(a, b), False)
    elif start_bound != end_bound:
        ratio = a / b if start_bound else b / a
        if above(ratio, ANCHOR_DRIFT):
            ratios["p50"] = (ratio, True)
    return ratios


def anchor_drift(rows: Sequence[AnchorRow]) -> tuple[float | None, AnchorState, bool]:
    """Return the drift of one campaign's `anchor_rows`, the largest of their
    `_drift_ratios`, and its state: `none` without rows, `unknown` without a
    ratio, as when a run has no `ok` record, `drifted` above `ANCHOR_DRIFT` by
    `stats.above`, else `ok`. The third value is true when any kept ratio is a
    lower bound on the drift. Raises nothing."""
    if not rows:
        return None, "none", False
    ratios = _drift_ratios(*rows)
    if not ratios:
        return None, "unknown", False
    drift = max(ratio for ratio, _ in ratios.values())
    bound = any(is_bound for _, is_bound in ratios.values())
    return drift, "drifted" if above(drift, ANCHOR_DRIFT) else "ok", bound


def outside_window(
    rows: Sequence[AnchorRow],
    planned: Sequence[PlannedJob],
    records: Sequence[RunRecord],
) -> int:
    """Return how many of `records`, one campaign's records, of the jobs of
    `planned` other than its anchor, started before the start anchor's record
    finished or after the end anchor's record started, by `rows`, the
    campaign's `anchor_rows`, such as a retry submitted after the end anchor.
    Raises nothing."""
    if not rows:
        return 0
    start, end = rows
    jobs = {p.spec.job_id for p in planned if p.spec.anchor is None}
    return sum(
        r.job_id in jobs
        and (
            (start.finished_at is not None and r.started_at < start.finished_at)
            or (end.started_at is not None and r.started_at > end.started_at)
        )
        for r in records
    )


def missing_jobs(
    specs: Sequence[PlannedJob],
    found: Mapping[str, Sequence[RunRecord]],
    renames: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return `{job_id, job, repeat_index, scenario, target, ranks, params}` for
    every JobSpec of `specs`, the `expand` list of a plan, that has no `ok`
    record among its records in `found`, as `evaluate.planned_records` gives
    them, sorted by `job_id`. `target` is the label its records' cells would
    carry, the plan target names after `renames`, joined by commas,
    and `scenario`, `ranks`, and `params` are the JobSpec's. A partial plan
    resumes by running only these jobs. Raises nothing."""
    ok = {i for i, rs in found.items() if any(r.status == "ok" for r in rs)}
    return sorted(
        (
            _missing_job(job, plan_target_label(job.target, renames))
            for job in specs
            if job.spec.job_id not in ok
        ),
        key=lambda m: m["job_id"],
    )


def _missing_job(job: PlannedJob, target: str) -> dict[str, Any]:
    """Return the `missing_jobs` entry of `job` with `target` as its target."""
    spec = job.spec
    return {
        "job_id": spec.job_id,
        "job": job.job,
        "repeat_index": spec.repeat_index,
        "scenario": spec.scenario,
        "target": target,
        "ranks": spec.ranks,
        "params": spec.params,
    }


def job_has_record(m: Mapping[str, Any], job_ids: Collection[str]) -> bool:
    """Whether some record gives the reason of the missing job `m`, so neither
    its gap nor a `job missing` finding names it. A campaign plan's entry,
    which holds `records`, has one when that list of the records its campaigns
    bind is not empty. A report plan's entry has one when `job_ids`, the job ids
    of the report's records, holds its job id. Raises nothing."""
    return bool(m["records"]) if "records" in m else m["job_id"] in job_ids


def _campaign_targets(
    campaigns: Sequence[CampaignJobs],
    records: Sequence[RunRecord],
    rows: Sequence[RunRow],
    missing_targets: Mapping[str, str],
    report_paths: Mapping[str, tuple[str, ...]] | None,
) -> dict[tuple[str, str], str | None]:
    """With a report plan, give each campaign job the label shared by records
    with its job id at its paths in its run, leaving out records of other work.
    Fall back to its target in `missing_targets` when `report_paths`, the target
    paths of each job id on the report's site, is None or holds the job's paths,
    else to None."""
    paths = {
        r.run_id: tuple(r.target_list or [r.target.path_template]) for r in records
    }
    job_labels: dict[tuple[str | None, tuple[str, ...], str], set[str]] = {}
    for row in rows:
        if row.job_id is not None and row.wrong_work is None:
            key = (row.run_name, paths[row.run_id], row.job_id)
            job_labels.setdefault(key, set()).add(row.target_label)
    targets: dict[tuple[str, str], str | None] = {}
    for campaign in campaigns:
        for job in campaign.jobs:
            job_id = job.spec.job_id
            job_paths = tuple(_names(job.spec.target))
            names = job_labels.get((campaign.run, job_paths, job_id))
            targets[campaign.name, job_id] = (
                next(iter(names))
                if names is not None and len(names) == 1
                else missing_targets.get(job_id)
                if report_paths is None or report_paths.get(job_id) == job_paths
                else None
            )
    return targets


_Mount = tuple[str | None, tuple[str, ...]]
"""A `--run` name, None without `--run`, and the paths of one target list."""


def _login(site: SiteProfile) -> str:
    """Return the login node that `site` reaches, as the `via`, `host`, `port`,
    and `jump` of its access, or the command it runs, so the site copies of one
    cluster share it whatever their names, limits, or sbatch options."""
    reach: dict[str, Any] | None = None
    if site.access is not None:
        reach = site.access.model_dump(include={"via", "host", "port", "jump", "exec"})
    return json.dumps(reach, sort_keys=True)


def _campaign_coverage(
    campaigns: Sequence[CampaignJobs],
    records: Sequence[RunRecord],
    rows: Sequence[RunRow],
    renames: Mapping[str, str],
) -> tuple[
    dict[tuple[str, str], str | None],
    dict[tuple[str, str], list[str]],
    list[dict[str, Any]],
    int,
]:
    """Return attempt labels, the run ids bound to each campaign job, missing
    jobs, and the number of planned jobs for a report without a plan. Use the
    unique label of a job's matched records from its own campaign, then of its
    campaign's records at the victim paths. When the campaign has no record
    there, use the unique label at those paths in its run that a record held by
    a campaign with the same `_login` gives, or that only records held by no
    campaign give. Otherwise use its plan target name, unless a record or jobs
    at other paths take that label, else its site paths, which give each pair
    of run and paths one label that no other label repeats.

    Count each run, job id, label, neighbor path tuple, and victim path tuple
    once, so every job of a key binds the same records. A key is covered when
    a record bound by `planned_records` in that run and carrying that label is
    ok. Each campaign job gets the run ids of its key's bound records, and each
    missing entry uses the first job with its key and lists them. Raises
    nothing."""
    row_by_id = {row.run_id: row for row in rows}
    holders: dict[str, set[str]] = {}
    for campaign in campaigns:
        for run_id in campaign.records:
            holders.setdefault(run_id, set()).add(_login(campaign.site))
    by_run: dict[str | None, list[RunRecord]] = {}
    mounts: dict[str, _Mount] = {}
    mount_holders: dict[_Mount, dict[str, list[set[str]]]] = {}
    for record in records:
        row = row_by_id[record.run_id]
        by_run.setdefault(row.run_name, []).append(record)
        mount = (
            row.run_name,
            tuple(record.target_list or [record.target.path_template]),
        )
        mounts[record.run_id] = mount
        mount_holders.setdefault(mount, {}).setdefault(row.target_label, []).append(
            holders.get(record.run_id, set())
        )

    targets: dict[tuple[str, str], str | None] = {}
    proposals: dict[tuple[str, str], tuple[_Mount, str]] = {}
    fallbacks: dict[tuple[_Mount, str], str] = {}
    jobs: list[tuple[CampaignJobs, PlannedJob, tuple[str, ...], list[RunRecord]]] = []
    for campaign in campaigns:
        login = _login(campaign.site)
        own_labels: dict[tuple[str, ...], set[str]] = {}
        for run_id in campaign.records:
            if (own_mount := mounts.get(run_id)) is not None and own_mount[
                0
            ] == campaign.run:
                own_labels.setdefault(own_mount[1], set()).add(
                    row_by_id[run_id].target_label
                )
        matched = planned_records(
            campaign.site, campaign.jobs, by_run.get(campaign.run, [])
        )
        for job in campaign.jobs:
            job_id = job.spec.job_id
            paths = tuple(_names(job.spec.target))
            binding = matched[job_id]
            jobs.append((campaign, job, paths, binding))
            names = {
                row_by_id[r.run_id].target_label
                for r in binding
                if r.run_id in campaign.records
            }
            mount = (campaign.run, paths)
            if len(names) != 1:
                names = own_labels.get(paths) or {
                    label
                    for label, held in mount_holders.get(mount, {}).items()
                    if any(login in logins for logins in held) or not any(held)
                }
            if len(names) == 1:
                targets[campaign.name, job_id] = next(iter(names))
            else:
                name = plan_target_label(job.target, renames)
                if campaign.run is not None:
                    name = f"{campaign.run} {name}"
                proposals[campaign.name, job_id] = (mount, name)
                fallbacks.setdefault((mount, name), campaign.name)

    used = {row.target_label for row in rows}
    proposed = Counter(name for _, name in fallbacks)
    fallback_labels = {
        (mount, name): name
        for mount, name in fallbacks
        if name not in used and proposed[name] == 1
    }
    used.update(fallback_labels.values())
    path_labels: dict[_Mount, str] = {}
    for (mount, name), campaign_name in fallbacks.items():
        if (mount, name) in fallback_labels:
            continue
        if mount not in path_labels:
            run, paths = mount
            label = ",".join(paths)
            if run is not None:
                label = f"{run} {label}"
            while label in used:
                label = f"{label} ({campaign_name})"
            path_labels[mount] = label
            used.add(label)
        fallback_labels[mount, name] = path_labels[mount]

    first: dict[
        tuple[str | None, str, str, tuple[str, ...], tuple[str, ...]],
        dict[str, Any] | None,
    ] = {}
    bound_ids: dict[
        tuple[str | None, str, str, tuple[str, ...], tuple[str, ...]], list[str]
    ] = {}
    bound_of: dict[tuple[str, str], list[str]] = {}
    for campaign, job, paths, binding in jobs:
        job_id = job.spec.job_id
        attempt = (campaign.name, job_id)
        if (target := targets.get(attempt)) is None:
            target = fallback_labels[proposals[attempt]]
            targets[attempt] = target
        neighbor = job.spec.neighbor
        nb = tuple(_names(neighbor.target)) if neighbor and neighbor.target else ()
        key = (campaign.run, job_id, target, nb, paths)
        if key not in first:
            bound = [r for r in binding if row_by_id[r.run_id].target_label == target]
            bound_ids[key] = sorted(r.run_id for r in bound)
            first[key] = (
                None
                if any(r.status == "ok" for r in bound)
                else _missing_job(job, target) | {"records": list(bound_ids[key])}
            )
        bound_of[attempt] = list(bound_ids[key])
    missing = [m for m in first.values() if m is not None]
    return (
        targets,
        bound_of,
        sorted(missing, key=lambda m: (m["job_id"], m["target"])),
        len(first),
    )


def counts_as_result(selected: bool, status: str) -> bool:
    """Whether the numbers of a record count as a result: it is `selected`, the
    record that `select_records` picks for its job, and its `status` is `ok`.
    summary.json holds the per-phase rows (`phases`, `nodes`, `ranks`, and the
    rest) of counted records only, and the text report's share tables print
    the same records. Raises nothing."""
    return selected and status == "ok"


_KeyedRun = tuple[RunRecord, dict[str, Any], int | None, tuple[str, ...]]


def _runs(
    records: Sequence[RunRecord],
    planned: Sequence[PlannedJob],
    renames: Mapping[str, str],
    run_of: Mapping[str, str],
    wrong: Collection[int] = (),
) -> tuple[list[_KeyedRun], dict[str, list[str]]]:
    """Return `records` by start time, with their keys, repeat (None if
    unpicked), and target entries after `renames`, plus the split plan targets
    from `_mount_words`. `_mount_words` under a plan or `_export_words` outside
    one qualifies each entry before `renames` applies. The label joins the
    parts from `label_parts` with commas. Distinct targets or runs that print
    one label raise `UsageError` with kind `validation`. Selection picks within
    each run of `run_of`. A record whose
    `id` is in `wrong`, one that `wrong_work` finds, belongs to no plan job and
    is never picked, so its numbers count nowhere."""
    by_job_id = {p.spec.job_id: p for p in planned}
    # Outside a plan, a job id counts once per export and node count, as `_cell`
    # keys on both there and a job id hashes neither. So one plan run against two
    # exports at one path, or on several node counts, all count.
    groups: dict[tuple[str | None, tuple[str, ...], int], list[RunRecord]] = {}
    for r in records:
        if id(r) in wrong:
            continue
        exports = () if planned else tuple(target_exports(r))
        nodes = 0 if planned else r.ranks.num_nodes
        key = (run_of.get(r.run_id), exports, nodes)
        groups.setdefault(key, []).append(r)
    # By identity, as `select_records` keeps them, so two loads of one file count once.
    selected = {id(r) for group in groups.values() for r in select_records(group)}
    varying = _varying_params(records)
    seen: Counter[str] = Counter()
    runs = []
    for r in sorted(records, key=lambda r: (r.started_at, r.run_id)):
        job = None
        if r.job_id is not None and id(r) not in wrong:
            job = by_job_id.get(r.job_id)
        # A plan pools a job's repeats across exports, as its job ids and `evaluate`
        # do, and a comparison names their mixed mounts among its confounds.
        keys = _record_keys(
            r, job, varying[r.scenario], run_of.get(r.run_id), not planned
        )
        repeat = None
        if id(r) in selected:
            repeat = job.spec.repeat_index if job else seen[keys["cell"]]
            seen[keys["cell"]] += 1
        entries = (
            tuple(f"{t.fs_type}:{t.path_template}" for t in r.targets or [r.target])
            if job is None
            else tuple(_names(job.target))
        )
        runs.append((r, keys, repeat, entries))
    split: dict[str, list[str]] = {}
    if planned:
        runs, split = _mount_words(runs)
    else:
        runs = _export_words(runs, run_of)
    targets = {(run_of.get(r.run_id), t) for r, _, _, entries in runs for t in entries}
    named = {t for _, t in targets}
    if unknown := sorted(set(renames) - named):
        msg = f"--label names no target of the records: {', '.join(unknown)}"
        raise UsageError(ErrorKind.VALIDATION, msg)
    # Per run, as one name may stand for one role on two systems.
    owners = Counter((run, renames.get(t, t)) for run, t in targets)
    if shared := sorted({name for (_, name), n in owners.items() if n > 1}):
        msg = f"--label gives more than one target the name {', '.join(shared)}"
        raise UsageError(ErrorKind.VALIDATION, msg)
    runs = [
        (r, keys, repeat, relabel(entries, renames))
        for r, keys, repeat, entries in runs
    ]
    parts = label_parts([(run_of.get(r.run_id), entries) for r, _, _, entries in runs])
    sources: dict[str, set[tuple[str | None, tuple[str, ...]]]] = {}
    printed: list[_KeyedRun] = []
    for (r, keys, repeat, entries), each in zip(runs, parts):
        run = run_of.get(r.run_id)
        label = ",".join(each)
        sources.setdefault(label, set()).add((run, entries))
        keys = {
            **keys,
            "target_label": label,
            "cell_label": f"{keys['cell_label']} {label}",
        }
        printed.append((r, keys, repeat, entries))
    if shared := sorted(t for t, sides in sources.items() if len(sides) > 1):
        label = shared[0]
        sides = []
        for run, entries in sorted(sources[label], key=lambda s: (s[0] or "", s[1])):
            prefix = "" if run is None else f"run {run!r} "
            target = (
                f"target {entries[0]!r}"
                if len(entries) == 1
                else f"target list {list(entries)!r}"
            )
            sides.append(prefix + target)
        msg = f"{' and '.join(sides)} share the target label {label!r}"
        raise UsageError(ErrorKind.VALIDATION, msg)
    cell_labels = _separated_labels([(r, keys) for r, keys, _, _ in printed])
    for (_, keys, _, _), label in zip(printed, cell_labels):
        keys["cell_label"] = label
    return printed, split


def _mount_words(
    runs: list[_KeyedRun],
) -> tuple[list[_KeyedRun], dict[str, list[str]]]:
    """Return `runs`, under a plan, with each plan target name that the selected
    `ok` records measured on two or more mounts followed by its mount in
    parentheses, so `scratch (ext4:/mnt/a)` reads beside
    `scratch (tmpfs:/dev/shm/x)`. Also return the sorted mounts of each such
    name. A mount is `<fs_type>:<path template>`, the part of `target_key` that
    `_cell` splits a plan target by, so a plan target still pools the exports and
    mount options at one path. A record of no JobSpec keeps its entries."""

    def mounts(r: RunRecord, names: tuple[str, ...]) -> list[tuple[str, str]]:
        if r.targets is None:
            return [(names[0], f"{r.target.fs_type}:{r.target.path_template}")]
        fs_type = {t.path_template: t.fs_type for t in r.targets}
        paths = r.target_list or [t.path_template for t in r.targets]
        return [(name, f"{fs_type[p]}:{p}") for name, p in zip(names, paths)]

    seen: dict[str, set[str]] = {}
    for r, keys, repeat, names in runs:
        if keys["job"] is not None and counts_as_result(repeat is not None, r.status):
            for name, mount in mounts(r, names):
                seen.setdefault(name, set()).add(mount)
    split = {name: sorted(m) for name, m in sorted(seen.items()) if len(m) > 1}
    out = []
    for r, keys, repeat, names in runs:
        found = [] if keys["job"] is None else mounts(r, names)
        if any(name in split for name, _ in found):
            words = tuple(f"{n} ({m})" if n in split else n for n, m in found)
            names = words + names[len(words) :]
        out.append((r, keys, repeat, names))
    return out, split


def _split_hits(split: Mapping[str, list[str]]) -> list[_Hit]:
    """Return one `split target` hit per plan target of `split`, which maps each to
    its sorted mounts, as `_mount_words` returns them. Worst is the mount count."""
    hits = []
    for name, mounts in split.items():
        text = f"{name}: {', '.join(mounts)}"
        hits.append(_Hit("split target", None, text, len(mounts), text))
    return hits


def _export_words(runs: list[_KeyedRun], run_of: Mapping[str, str]) -> list[_KeyedRun]:
    """Return `runs`, outside a plan, with each `<fs_type>:<path template>` entry
    that covers several exports followed by its own in parentheses, so
    `nfs4:/mnt/a (/x)` reads beside `nfs4:/mnt/a (/y)`. With `run_of`, entries
    are compared within each run, as the run name already tells runs apart."""

    seen: dict[tuple[str | None, str], set[str]] = {}
    for r, _, _, names in runs:
        run = run_of.get(r.run_id)
        for name, export in zip(names, target_exports(r)):
            seen.setdefault((run, name), set()).add(export)
    out = []
    for r, keys, repeat, names in runs:
        run = run_of.get(r.run_id)
        words = tuple(
            f"{name} ({export})" if len(seen[run, name]) > 1 else name
            for name, export in zip(names, target_exports(r))
        )
        out.append((r, keys, repeat, words))
    return out


def relabel(entries: Sequence[str], renames: Mapping[str, str]) -> tuple[str, ...]:
    """Return the target entries in order, each renamed by `renames`."""
    return tuple(renames.get(t, t) for t in entries)


def label_parts(
    targets: Sequence[tuple[str | None, tuple[str, ...]]],
) -> list[tuple[str, ...]]:
    """Return, in input order, the parts that each target label joins with commas,
    for targets given as their run name, or None, and their names. The parts are
    the names, or the run name alone when every run has one tuple of names, else
    the run name and a space before the first name, then the other names."""
    per_run: dict[str | None, set[tuple[str, ...]]] = {}
    for run, names in targets:
        per_run.setdefault(run, set()).add(names)
    one_per_run = all(len(tuples) == 1 for tuples in per_run.values())
    parts = []
    for run, names in targets:
        if run is None:
            parts.append(names)
        elif one_per_run:
            parts.append((run,))
        else:
            first, *rest = names
            parts.append((f"{run} {first}", *rest))
    return parts


def _run_row(
    r: RunRecord,
    keys: dict[str, Any],
    selected: bool,
    run_name: str | None,
    entries: tuple[str, ...],
    raws: Mapping[str, Mapping[str, list[Any]]],
    wrong: str | None,
) -> RunRow:
    raw = [
        p
        for p in _measured(r)
        if r.status == "ok"
        and r.scenario in CLIENT_BOUND
        and raw_phase(r.scenario, p.name)
    ]
    cpus = known_allocation(_raw_slots(raws, r, raw[0])) if raw else None
    node = {k.rank: k.node for k in raw[0].per_rank} if raw else {}
    return RunRow(
        **keys,
        run_name=run_name,
        target_names=list(entries),
        status=r.status,
        error_kind=r.error.kind if r.error else None,
        error_rank=r.error.rank if r.error else None,
        error_message=r.error.message if r.error else None,
        started_at=r.started_at,
        finished_at=r.finished_at,
        selected=selected,
        mount_options=r.target.mount_options,
        client_idle=r.client_idle,
        tool_version=r.tool.version,
        source_digest=r.tool.source_digest,
        bundle_digest=r.tool.bundle_digest,
        params=r.params,
        scenario_version=r.scenario_version,
        workload=r.workload,
        neighbor_version=r.neighbor_version,
        durability=r.durability,
        io_mode=r.io_mode,
        teardown=r.teardown,
        wrong_work=wrong,
        effective_cpus=None if cpus is None else min(cpus),
        rank_cpus=None
        if cpus is None
        else [RankCpus(rank=i, node=node.get(i), cpus=c) for i, c in enumerate(cpus)],
        tools_digest=node_toolchains(r),
    )


def _per_record(
    kept: Sequence[tuple[RunRecord, dict[str, Any], int]],
    rows: Callable[[RunRecord, dict[str, Any], int], list[_Row]],
) -> list[_Row]:
    return [row for r, keys, repeat in kept for row in rows(r, keys, repeat)]


def _measured(r: RunRecord) -> list[PhaseRecord]:
    return [p for p in r.phases if p.kind is SpanKind.MEASURED]


def _cell(r: RunRecord, run: str | None, exports: bool) -> str:
    """Return the first 12 hex digits of the sha256 of the canonical JSON of what
    makes two records repeats of one cell: the scenario, params, `target_key`, as
    `select_records` keys on it, world size, neighbor with its target list, its
    `_neighbor_params`, and a null `qos_cap_bps`, which the job id leaves out, and
    node count, so repeats on other client placements never pool, then for a job
    with a neighbor or a target list, the victim's `target_list`. Every record holds
    these fields, so a failed or skipped repeat keys like its `ok` ones, and they
    fix which ranks run each role on each target (`runner.rank_layout`). A record
    without `target_list` keys on `targets` alone, which lists each path once and
    merges the neighbor's paths, so its victim lists that differ only in a
    repeated path, or in a path the neighbor's list also holds, share a cell. A
    record with `scenario_version` also keys on it and `neighbor_version`, so two
    versions never pool and never compare in `_bench`. With `run`, it keys on the
    run name too, so two runs never pool. With `exports`, it keys on the
    `target_exports` of each target, so two exports at one path never pool, while
    hosts that reach one export through different server addresses or mount it
    with different options do."""
    neighbor = None
    if r.neighbor is not None:
        neighbor = neighbor_key(r.neighbor, r.neighbor_version)
    key = [r.scenario, _hashed_params(r), target_key(r), r.ranks.world_size, neighbor]
    if exports:
        key.append(target_exports(r))
    key.append(r.ranks.num_nodes)
    if _keys_on_layout(r) and r.target_list is not None:
        key.append(r.target_list)
    if r.scenario_version is not None:
        key.append({"scenario": r.scenario_version, "neighbor": r.neighbor_version})
    if run is not None:
        key.append({"run": run})
    text = json.dumps(key, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def neighbor_key(neighbor: NeighborSpec, version: int | None) -> dict[str, Any]:
    """Return what the cell of a record keys on of its `neighbor`, whose scenario
    ran at `version`: its fields, its params as `_neighbor_params` gives them,
    and a null `qos_cap_bps`. Nulling the cap, not dropping its key, gives a
    capped and a capless neighbor one key, as the job id leaves the cap out."""
    return neighbor.model_dump(mode="json") | {
        "params": _neighbor_params(neighbor, version),
        "qos_cap_bps": None,
    }


def target_exports(r: RunRecord) -> list[str]:
    """Return the export of each target of `r`, in `targets` order."""
    return [_split_source(t.mount_source)[1] for t in r.targets or [r.target]]


def _split_source(source: str) -> tuple[str | None, str]:
    """Return the server part of mount source `source` and its export, the text
    before and from the first `:/`. So NFS `10.0.0.1:/home` gives `10.0.0.1` and
    `/home`, and Lustre `mgs1@tcp:mgs2@tcp:/scratch` gives its MGS NIDs and
    `/scratch`. A source without `:/`, such as `/dev/sda1` or `tmpfs`, has no
    server part and is its own export."""
    server, found, path = source.partition(":/")
    return (server, f"/{path}") if found else (None, source)


def _keys_on_layout(r: RunRecord) -> bool:
    """Whether `r` is a job with a neighbor or a target list, the jobs whose
    `target_list` `_cell` keys on."""
    return r.neighbor is not None or r.targets is not None


def _separated_labels(keyed: Sequence[tuple[RunRecord, dict[str, Any]]]) -> list[str]:
    """Return the cell label of each record of `keyed`. A label that several cells
    share gains, before its target label, the fields that differ between those
    cells: `nodes=<num_nodes>` among all cells, then `neighbor_version=<v>` and
    `targets=<target_list>` among the cells of records that `_keys_on_layout`
    accepts, since only they key on these fields, then `scenario_version=<v>`
    among all cells, so every record of a cell gets one label. A record without a
    version field gains no word for it."""
    groups: dict[str, dict[str, dict[str, Any]]] = {}
    nodes: dict[str, set[int]] = {}
    versions: dict[str, set[int | None]] = {}
    for r, keys in keyed:
        nodes.setdefault(keys["cell_label"], set()).add(r.ranks.num_nodes)
        versions.setdefault(keys["cell_label"], set()).add(r.scenario_version)
        if _keys_on_layout(r):
            doc: dict[str, Any] = {}
            if r.target_list is not None:
                doc["targets"] = r.target_list
            if r.neighbor_version is not None:
                doc["neighbor_version"] = r.neighbor_version
            groups.setdefault(keys["cell_label"], {})[keys["cell"]] = doc
    vary = {label: _varying(list(cells.values())) for label, cells in groups.items()}
    labels = []
    for r, keys in keyed:
        label, target = keys["cell_label"], keys["target_label"]
        words = [f"nodes={r.ranks.num_nodes}"] if len(nodes[label]) > 1 else []
        doc = groups.get(label, {}).get(keys["cell"], {})
        words += [f"{k}={param_text(doc[k])}" for k in vary.get(label, []) if k in doc]
        if len(versions[label]) > 1 and r.scenario_version is not None:
            words.append(f"scenario_version={r.scenario_version}")
        labels.append(" ".join([label.removesuffix(f" {target}"), *words, target]))
    return labels


def _keyed_params(r: RunRecord | RunRow) -> dict[str, Any]:
    """Return the params of `r`, a record or its row, that its label keys on:
    its params over the entry for its `scenario_version` in its scenario's
    `Params.added_at_defaults`. A record written before its scenario gained such a
    param thus keys like a newer record of its version that holds the default,
    whatever the registry's current version is. A record of an unregistered
    scenario, or without a version, keys on its params as recorded."""
    if r.scenario not in REGISTRY or r.scenario_version is None:
        return r.params
    added = load_scenario(r.scenario).Params.added_at_defaults
    return {**added.get(r.scenario_version, {}), **r.params}


def _hashed_params(r: RunRecord) -> dict[str, Any]:
    """Return the params of `r` that its cell hashes: its params without each one
    whose JSON equals its default in the entry for its `scenario_version` in its
    scenario's `Params.added_at_defaults`. A record thus keeps the cell it had
    before its scenario gained a param, and a newer record that holds the default
    shares it. A record of an unregistered scenario, or without a version, hashes
    its params as recorded."""
    if r.scenario not in REGISTRY or r.scenario_version is None:
        return r.params
    added = load_scenario(r.scenario).Params.added_at_defaults
    return _without_defaults(r.params, added.get(r.scenario_version, {}))


def _without_defaults(
    params: dict[str, Any], defaults: Mapping[str, Any]
) -> dict[str, Any]:
    """Return `params` without each one whose JSON equals its entry in `defaults`."""
    return {
        k: v
        for k, v in params.items()
        if k not in defaults
        or json.dumps(v, sort_keys=True) != json.dumps(defaults[k], sort_keys=True)
    }


def _neighbor_params(neighbor: NeighborSpec, version: int | None) -> dict[str, Any]:
    """Return the params of `neighbor` that the cell and the comparison label of
    its record key on, where `version` is the record's `neighbor_version`. A
    record holds a neighbor's params as its job file gives them, so this drops
    each one whose JSON equals its default at `version`. A neighbor that sets a
    param to its default then keys like one that leaves it out. The defaults at
    `version` are the entry for `version` in the neighbor scenario's
    `Params.added_at_defaults` and, when `version` is the scenario's current
    `version`, also the defaults that `prism describe` prints. A neighbor of an
    unregistered scenario, or without a version, keys on its params as recorded."""
    if neighbor.scenario not in REGISTRY or version is None:
        return neighbor.params
    scenario = load_scenario(neighbor.scenario)
    defaults = dict(scenario.Params.added_at_defaults.get(version, {}))
    if version == scenario.version:
        defaults |= scenario.Params.model_construct().model_dump(mode="json")
    return _without_defaults(neighbor.params, defaults)


def _varying_params(records: Sequence[RunRecord]) -> dict[str, list[str]]:
    params: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        params.setdefault(r.scenario, []).append(_keyed_params(r))
    return {scenario: _varying(docs) for scenario, docs in params.items()}


def _varying(docs: Sequence[dict[str, Any]]) -> list[str]:
    """Return the sorted keys whose values differ between `docs`, a key a doc
    lacks counting as None."""
    return sorted(
        k
        for k in {k for d in docs for k in d}
        if len({json.dumps(d.get(k), sort_keys=True) for d in docs}) > 1
    )


def param_text(value: Any) -> str:
    """Return a param value as a label shows it: a string bare, a list as its items
    joined by commas, so `file_size: [4096]` reads `4096`, else its JSON."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return ",".join(map(param_text, value))
    return json.dumps(value, sort_keys=True)


NOT_SET = "not set"
"""How every page writes a param that a cell leaves unset, so a link from one page
carries the filter value that another page reads."""

SIZES = frozenset(
    {
        "file_size",
        "target_bytes",
        "block_size",
        "range_bytes",
        "record_size",
        "segment_bytes",
        "total_bytes",
    }
)
"""The params that hold a byte count, printed in IEC units."""


def size_label(nbytes: float) -> str:
    """Return a byte count in the largest IEC unit in which it is at least 1, such
    as `64 KiB` or `1.5 MiB`. Raises nothing."""
    for power, unit in ((40, "TiB"), (30, "GiB"), (20, "MiB"), (10, "KiB")):
        if nbytes >= 2**power:
            return f"{nbytes / 2**power:g} {unit}"
    return f"{nbytes:g} B"


def param_label(k: str, v: Any) -> str:
    """Return how the pages name value `v` of param `k`: a size of `SIZES` in
    binary units, `NOT_SET` for None, else `param_text`. Raises nothing."""
    if k in SIZES and isinstance(v, int | float):
        return size_label(v)
    return NOT_SET if v is None else param_text(v)


def run_params(run: RunRecord | RunRow) -> dict[str, Any]:
    """Return the params that the cell of `run` keys on, a one-value list as its
    value, so a record written before its scenario gained a param holds the
    param's default."""
    return {
        k: v[0] if isinstance(v, list) and len(v) == 1 else v
        for k, v in _keyed_params(run).items()
    }


def phase_params(
    c: CellRow, run: RunRecord | RunRow | None
) -> tuple[str, dict[str, Any]]:
    """Return the kind of the phase of cell `c` and the params of `c` as the
    pages read them: the `run_params` of `run`, a selected `ok` record of the
    cell or its run row, none without one. A data phase `<kind>-<bytes>` is
    `<kind>` at that `file_size`, a revisit phase `<kind>-<s>` is `<kind>` at
    the cell's `revisit_interval_s` as `revisit_s`, and any other phase is its
    own kind. Raises nothing."""
    params = {} if run is None else run_params(run)
    head, _, tail = c.phase.rpartition("-")
    if c.scenario.startswith("data.") and tail.isdigit():
        return head, {**params, "file_size": int(tail)}
    if c.revisit_interval_s is not None:
        return head, {**params, "revisit_s": c.revisit_interval_s}
    return c.phase, params


def plan_target_label(
    target: str | list[str], renames: Mapping[str, str] | None = None
) -> str:
    """Return a plan job's target names, each renamed by `renames`, joined by commas."""
    return ",".join(relabel(_names(target), renames or {}))


def _record_keys(
    r: RunRecord,
    job: PlannedJob | None,
    varying: list[str],
    run: str | None,
    exports: bool,
) -> dict[str, Any]:
    """Return the keys of `r` in run `run`, None outside runs, its cell keyed on
    its exports when `exports`. The cell label starts with the scenario, `k=v`
    for each `varying` param, and `ranks=<world_size>`. `_runs` adds the target
    label after it names each target."""
    targets = r.targets or [r.target]
    params = _keyed_params(r)
    words = [
        r.scenario,
        *(f"{k}={param_text(params[k])}" for k in varying if k in params),
    ]
    words.append(f"ranks={r.ranks.world_size}")
    return {
        "run_id": r.run_id,
        "job_id": r.job_id,
        "job": None if job is None else job.job,
        "cell": _cell(r, run, exports),
        "cell_label": " ".join(words),
        "scenario": r.scenario,
        "target": ",".join(t.path_template for t in targets),
        "fs_type": ",".join(dict.fromkeys(t.fs_type for t in targets)),
        "world_size": r.ranks.world_size,
        "num_nodes": r.ranks.num_nodes,
    }


def host_count(r: RunRecord) -> int:
    """Return the number of distinct hosts that ran the ranks of `r`, the
    distinct names of its `ranks.nodes`, or its `ranks.num_nodes` when that
    list is empty. Nodes that share a host, as under `prism launch --nodes`,
    count once. Raises nothing."""
    return len(set(r.ranks.nodes)) or r.ranks.num_nodes


def _phase_rows(r: RunRecord, keys: dict[str, Any], repeat: int) -> list[PhaseRow]:
    """Return, for each measured phase of `r`, its `all` row, then one row per
    direction it records."""
    rows = []
    for p in _measured(r):
        row = _phase_row({**keys, **_role_keys(r, p)}, repeat, p)
        rows += [row, *_direction_rows(row, p)]
    return rows


def _failed_rows(
    r: RunRecord,
    keys: dict[str, Any],
    raws: Mapping[str, Mapping[str, list[Any]]] | None,
) -> list[FailedPhaseRow]:
    rows = []
    for p in _measured(r):
        scenario = phase_scenario(r, p)
        polls: dict[str, Any] = {}
        if raws is not None and raw_phase(scenario, p.name):
            repeat = [(r, p, _raw_docs(raws, r, p))]
            if scenario == "coord.replace":
                polls = _replace_fields(repeat, raws)
            elif scenario not in AGENT_SCENARIOS:
                fields = _poll_fields(repeat, raws)
                polls = {k: fields.get(k) for k in _FAILED_POLL_FIELDS}
        rows.append(
            FailedPhaseRow.model_validate(
                {
                    **keys,
                    "scenario": scenario,
                    "world_size": _role_world_size(r, p),
                    "phase": p.name,
                    "role": p.role,
                    "pass_": p.pass_,
                    "sweep_nodes": p.sweep_nodes,
                    "error_kind": None if r.error is None else r.error.kind,
                    "ops": p.ops,
                    "bytes": p.bytes,
                    "wall_ns": p.wall_ns,
                    "latency_p50_ns": p.latency.p50_ns,
                    "latency_p99_ns": p.latency.p99_ns,
                    "latency_open_from_ns": p.latency.open_from_ns,
                    **polls,
                }
            )
        )
    return rows


_FAILED_POLL_FIELDS = ("polls", "tries", "timeouts", "estale", "faults", "witnesses")
"""The poll fields of a cell that a `FailedPhaseRow` keeps."""


def phase_scenario(r: RunRecord, p: PhaseRecord) -> str:
    """Return the scenario phase `p` of `r` ran: the neighbor's for a `neighbor`
    phase, else the record's. Raises nothing."""
    if p.role == "neighbor" and r.neighbor is not None:
        return r.neighbor.scenario
    return r.scenario


def rate_label(scenario: str, phase: str) -> str:
    """Return the name `render_text` gives the `ops_per_s` of phase `phase` of
    `scenario`: `MD ops/s` for the `list` phase of `data.read`, whose op is one
    stat, `IOPS` for other `data.*` phases and `fio.job`, `MD ops/s` for
    `metadata.*`, and `ops/s` for any other scenario but `agent.session` and
    `agent.tools`. An `agent.session` probe phase `op-<class>` gets `MD ops/s` or
    `ops/s` as `OP_CLASS_RATE` gives its class, a `startup` or `startup-<e>` phase
    `starts/s`, a `cleanup` or `cleanup-<e>` phase `removals/s`, and a `steady`
    phase `steps/s`. An `agent.tools` phase `startup` gets `starts/s`, its phase
    `steady` `turns/s`, a phase `op-<class>` `calls/s`, its phase `spawn`
    `spawns/s`, and its phase `cleanup` `removals/s`."""
    if scenario == "data.read" and phase == "list":
        return "MD ops/s"
    if scenario.startswith("data.") or scenario == "fio.job":
        return "IOPS"
    if scenario.startswith("metadata."):
        return "MD ops/s"
    if scenario == "agent.session":
        kind = _PROBE_RATE.get(phase)
        if kind is not None:
            return _KIND_LABEL[kind]
        return _AGENT_PHASE_LABEL.get(phase.partition("-")[0], "steps/s")
    if scenario == "agent.tools":
        if phase.startswith("op-"):
            return "calls/s"
        return _TOOLS_PHASE_LABEL.get(phase, "turns/s")
    return "ops/s"


_STAT_CACHE_SCOPE = "client cache can serve this rate"
_LIST_CACHE_SCOPE = "client cache can serve the listing's entries"
_GIT_STATUS_CACHE_SCOPE = (
    "client cache can serve tracked file attributes, directory entries, and the index"
)
_SOURCE_READS_CACHED = "client cache can serve the source reads"
_NODE_CREDITED = "bytes credited once per node, not observed client traffic"
_INTERPRETER_START = "interpreter start, module reads may be outside the target"
_TINY_SMOKE_TEST = "packaged tiny job is a smoke test"
_ScopeTest = Callable[[str, Mapping[str, Any], str | None], bool]
_SCOPES: dict[str, dict[str, _ScopeTest]] = {
    "metadata.list": {_LIST_CACHE_SCOPE: lambda _, params, __: not params.get("fresh")},
    "metadata.stat": {
        _STAT_CACHE_SCOPE: lambda phase, params, _: (
            phase == "stat" and not params.get("stat_peer")
        ),
    },
    "workflow.copy_tree": {_SOURCE_READS_CACHED: lambda _, __, cache: cache == "as-is"},
    "workflow.tar": {_SOURCE_READS_CACHED: lambda _, __, cache: cache == "as-is"},
    "workflow.git_clone": {
        _GIT_STATUS_CACHE_SCOPE: lambda phase, _, cache: (
            phase == "status" and cache == "as-is"
        ),
        _SOURCE_READS_CACHED: lambda phase, params, cache: (
            phase != "status" and cache == "as-is" and params.get("repo_url") is None
        ),
    },
    "checkpoint.dcp_load_full": {_NODE_CREDITED: lambda *_: True},
    "checkpoint.torch_load": {
        _NODE_CREDITED: lambda _, params, __: params.get("writer", "rank0") == "rank0",
    },
    "workflow.python_import": {
        _INTERPRETER_START: lambda _, params, __: (
            params.get("python") is None and params.get("search_path") is None
        ),
    },
    "fio.job": {_TINY_SMOKE_TEST: lambda _, params, __: params.get("job") == "tiny"},
}
"""Per scenario, the scopes of its headline numbers and their tests on a phase's
name, its role's params, and its `cache.policy` (docs/summary.md, `scope`)."""

_GATED_SCOPES = {
    _STAT_CACHE_SCOPE,
    _LIST_CACHE_SCOPE,
    _GIT_STATUS_CACHE_SCOPE,
    _TINY_SMOKE_TEST,
}

_LATENCY_SCOPES = {
    _STAT_CACHE_SCOPE: "client cache can serve this op",
    _NODE_CREDITED: "",
}


def phase_scope(r: RunRecord, p: PhaseRecord) -> str | None:
    """Return the scope of the headline number of phase `p` of `r`, by `_SCOPES`
    for the scenario and params of the role that ran it, or None when the number
    has no scope to state. Raises nothing."""
    rules = _SCOPES.get(phase_scenario(r, p))
    if rules is None:
        return None
    cache = None if p.cache is None else p.cache.policy
    params = _role_params(r, p)
    return next(
        (scope for scope, test in rules.items() if test(p.name, params, cache)), None
    )


def shared_scope(cells: Iterable[CellRow], *, latency: bool = False) -> str:
    """Return the shared scope, with latency wording for a latency mark, or empty.
    Raises nothing."""
    scopes = {c.scope for c in cells}
    scope = (scopes.pop() or "") if len(scopes) == 1 else ""
    return _LATENCY_SCOPES.get(scope, scope) if latency else scope


def gated_scope(scope: str) -> bool:
    """Whether this shared phase scope precludes a rate scaling call. Raises nothing."""
    return scope in _GATED_SCOPES


def _role_keys(r: RunRecord, p: PhaseRecord) -> dict[str, Any]:
    """Return the `PhaseRow` scenario, world size, agent count, rate kind,
    `over_report`, and `phase_scope` of phase `p` of `r`, a neighbor job's phase
    counting only its role's ranks and params."""
    scenario = phase_scenario(r, p)
    world_size = _role_world_size(r, p)
    agents = None
    if scenario in AGENT_SCENARIOS:
        # Params without it ran the scenario default, one agent per rank.
        agents = world_size * _role_params(r, p).get("agents_per_rank", 1)
    return {
        "scenario": scenario,
        "world_size": world_size,
        "agents": agents,
        "rate_kind": _RATE_KINDS[rate_label(scenario, p.name)],
        "over_report": over_report(r, p),
        "scope": phase_scope(r, p),
    }


def _role_world_size(r: RunRecord, p: PhaseRecord) -> int:
    return r.ranks.world_size if p.role is None else p.world_size


def _role_params(r: RunRecord, p: PhaseRecord) -> dict[str, Any]:
    """Return the params of the role that ran phase `p` of `r`: the neighbor's
    `_neighbor_params` for a neighbor phase, else the record's `_keyed_params`."""
    if p.role == "neighbor" and r.neighbor is not None:
        return _neighbor_params(r.neighbor, r.neighbor_version)
    return _keyed_params(r)


def _phase_row(keys: dict[str, Any], repeat: int, p: PhaseRecord) -> PhaseRow:
    """Return the `all` row of phase `p` of the record with `keys`, which hold the
    `_role_keys` of `p`."""
    effect = p.neighbor_effect
    return PhaseRow.model_validate(
        {
            **keys,
            "phase": p.name,
            "role": p.role,
            "pass_": p.pass_,
            "sweep_nodes": p.sweep_nodes,
            "repeat": repeat,
            "direction": "all",
            "wall_ns": p.wall_ns,
            "bytes": p.bytes,
            "logical_bytes": p.logical_bytes,
            "ops": p.ops,
            "throughput_bps": p.throughput_bps,
            "throughput_bps_lower": p.throughput_bps_lower,
            "throughput_steady_bps": p.throughput_steady_bps,
            "throughput_peak_1s_bps": p.throughput_peak_1s_bps,
            "ops_per_s": p.ops_per_s,
            "ops_steady_per_s": p.ops_steady_per_s,
            **_interval_fields(p, keys["scenario"]),
            **_latency_fields(p.latency),
            "onset_p50_ns": p.onset_latency.p50_ns,
            "herd_ratio": p.herd_ratio,
            "straggler_ratio": p.straggler_ratio,
            "skew_bound_ns": p.skew_bound_ns,
            "start_spread_ns": p.start_spread_ns,
            "concurrency_ratio": p.concurrency_ratio,
            "timing_quality": p.timing_quality,
            "cache_policy": None if p.cache is None else p.cache.policy,
            "stonewall_ns": p.stonewall_ns,
            "exhausted_ranks": p.exhausted_ranks,
            "wire_per_op": p.wire_per_op,
            "server_observed_bytes": p.server_observed_bytes,
            "md_calls_per_op": _md_calls_per_op(p),
            "slowdown_p99": effect.slowdown_p99 if effect else None,
            "throughput_retained": effect.throughput_retained if effect else None,
            "neighbor_bps": effect.neighbor_bps if effect else None,
            "baseline_drift": effect.baseline_drift if effect else None,
            "covered": effect.covered if effect else None,
            "errno_counts": p.errno_counts,
            "caveats": list(phase_caveats(p)),
        }
    )


def _md_calls_per_op(p: PhaseRecord) -> float | None:
    """Return the NFS metadata calls per op of phase `p`, the summed `rpc_ops` of
    its `metadata` client entries over its `ops`, or None when no entry counts
    them, the phase ran no op, or an entry counts no RPCs (`rpcs_counted`), as
    for a node whose per-op counters fell, since its calls would be missing from
    the sum but its ops not from `ops`."""
    counted = [
        c.rpc_ops
        for c in p.client or []
        if c.op_class == "metadata" and c.rpc_ops is not None
    ]
    if not counted or not p.ops or not rpcs_counted(p.client):
        return None
    return sum(counted) / p.ops


def _direction_rows(row: PhaseRow, p: PhaseRecord) -> list[PhaseRow]:
    blank = dict.fromkeys(_NOT_PER_DIRECTION)
    return [
        row.model_copy(
            update={
                **blank,
                "direction": direction,
                "bytes": d.bytes,
                "ops": d.ops,
                "throughput_bps": d.throughput_bps,
                "ops_per_s": d.ops_per_s,
                **_latency_fields(d.latency),
            }
        )
        for direction, d in sorted((p.directions or {}).items())
    ]


def _latency_fields(latency: LatencyRecord) -> dict[str, Any]:
    return {
        "latency_p50_ns": latency.p50_ns,
        "latency_p90_ns": latency.p90_ns,
        "latency_p99_ns": latency.p99_ns,
        "latency_p999_ns": latency.p999_ns,
        "latency_max_ns": latency.max_ns,
        "latency_method": latency.method,
        "latency_relative_error": latency.relative_error,
        "latency_open_from_ns": latency.open_from_ns,
    }


def _interval_fields(p: PhaseRecord, scenario: str) -> dict[str, float | None]:
    """Return the `PhaseRow` percentiles of each rate over the full intervals of `p`,
    None for a rate that `scenario` does not report and for a percentile that its
    `metrics` rows leave out."""
    fields: dict[str, float | None] = {}
    for metric, (family, _, _) in _RATE_FAMILIES.items():
        found: dict[Statistic, float] = {}
        if metric in rate_metrics(scenario):
            found = _percentiles(_interval_rates(p, metric))
        fields |= {f"{family}_{k}": found.get(k) for k in _INTERVAL_STATS}
    return fields


def group_key(row: PhaseRow | CellRow | MetricRow) -> tuple[Any, ...]:
    """Return the cell, phase, role, pass, and direction that a `CellRow` groups
    its phases and its `metrics` by."""
    return (row.cell, row.phase, row.role, row.pass_, row.direction)


def _cell_groups(phases: Sequence[PhaseRow]) -> dict[tuple[Any, ...], list[PhaseRow]]:
    """Return the rows of `phases` outside node sweeps by `group_key`, the repeats
    of each cell."""
    groups: dict[tuple[Any, ...], list[PhaseRow]] = {}
    for row in phases:
        if row.sweep_nodes is None:
            groups.setdefault(group_key(row), []).append(row)
    return groups


def _cells(phases: Sequence[PhaseRow]) -> list[CellRow]:
    cells = []
    for rows in _cell_groups(phases).values():
        doc = {k: getattr(rows[0], k) for k in _CELL_KEYS}
        for m in _CELL_METRICS:
            values = [getattr(row, m) for row in rows]
            floored = m in FLOORED_METRICS and None in values
            doc[m] = None if floored else _aggregate(values)
        doc["latency_open_from_ns"] = next(
            (
                r.latency_open_from_ns
                for r in rows
                if r.latency_open_from_ns is not None
            ),
            None,
        )
        ops = sum(row.ops for row in rows)
        op_bytes = sum(row.bytes for row in rows) / ops if ops else None
        doc["rate_metric"] = rate_metric(rows[0].scenario, op_bytes)
        doc["repeats"] = len(rows)
        doc["caveats"] = sorted({c for row in rows for c in row.caveats})
        cells.append(CellRow.model_validate(doc))
    return sorted(
        cells,
        key=lambda c: (
            c.cell_label,
            c.cell,
            c.phase,
            c.role or "",
            c.pass_ or "",
            c.direction,
        ),
    )


_HAZARD_KEYS = (
    "cell",
    "cell_label",
    "scenario",
    "phase",
    "target",
    "target_label",
    "fs_type",
    "world_size",
    "num_nodes",
)

_COVERS = {"append_atomic": "append", "visible_within_timeout": "stale_read"}
"""The property whose violations each hazard kind's clause already counts."""


def _hazard_rows(
    cells: Sequence[CellRow],
    phases: Sequence[PhaseRow],
    records: Mapping[str, RunRecord],
) -> list[HazardRow]:
    """Return one `HazardRow` per cell of `cells` and kind that its scenario and
    phase record, by `HAZARD_SCENARIOS`, in `cells` order, then in
    `HAZARD_SCENARIOS` order, from the `phases` rows of the cell and the
    `records` they copy, by `run_id`. A cell of `swarm.state` under `style=link`,
    which takes no lock, gets no `lock_wait` row, and a cell of `swarm.sqlite`
    gets rows only when `SqliteParams.counts_hazards` says its mode records
    them."""
    groups: dict[tuple[Any, ...], list[PhaseRow]] = {}
    for row in phases:
        groups.setdefault(group_key(row), []).append(row)
    rows = []
    for c in cells:
        for kind, scenarios in HAZARD_SCENARIOS.items():
            if c.phase not in scenarios.get(c.scenario, ()):
                continue
            repeats = groups[group_key(c)]
            runs = [records[r.run_id] for r in repeats]
            params = runs[0].params
            if kind == "lock_wait" and params.get("style") == "link":
                continue
            if (
                c.scenario == "swarm.sqlite"
                and not SqliteParams.model_construct(**params).counts_hazards()
            ):
                continue
            hazards = [_record_phase(run, r).hazards for run, r in zip(runs, repeats)]
            found = [getattr(h, kind) for h in hazards if h is not None]
            found = [b for b in found if b is not None]
            worst = max(found, key=_severity, default=None)
            affected = sum(map(_affected, found))
            rows.append(
                HazardRow(
                    **{k: getattr(c, k) for k in _HAZARD_KEYS},
                    kind=kind,
                    repeats=len(hazards),
                    recorded=len(found),
                    affected_repeats=affected,
                    worst=worst,
                    text=_hazard_text(worst, len(hazards), len(found), affected),
                )
            )
    return rows


def _record_plane_rows(
    cells: Sequence[CellRow],
    phases: Sequence[PhaseRow],
    records: Mapping[str, RunRecord],
) -> list[RecordPlaneRow]:
    """Return one `RecordPlaneRow` per `swarm.eventlog` cell of `cells` whose
    records hold a `segments` block, which only phase `append` records, in
    `cells` order, from that cell, the cells of its co-phases `seal` and `tail`,
    its `phases` rows, and the `records` those copy, by `run_id`. So a cell of a
    build before PRISM recorded the block gets no row. Its seals are the block's, each stream's last seal
    after the window included, the seals that its delays rank. Its writers are the
    ranks of the first repeat's `append` with an op, each running
    `writers_per_rank` writers, and its consumers the count that the first
    repeat's `consumers` takes on its nodes."""
    by_key = {group_key(c): c for c in cells}
    groups: dict[tuple[Any, ...], list[PhaseRow]] = {}
    for row in phases:
        groups.setdefault(group_key(row), []).append(row)
    rows = []
    for c in cells:
        if c.scenario != "swarm.eventlog":
            continue
        repeats = groups[group_key(c)]
        appends = [_record_phase(records[r.run_id], r) for r in repeats]
        blocks = [b for p in appends if p.hazards and (b := p.hazards.segments)]
        if not blocks:
            continue
        seal = by_key[(c.cell, "seal", c.role, c.pass_, c.direction)]
        tail = by_key.get((c.cell, "tail", c.role, c.pass_, c.direction))
        writers = [rank for rank in appends[0].per_rank if rank.ops]
        nodes = len({rank.node for rank in writers})
        first = records[repeats[0].run_id]
        params = first.params
        doc: dict[str, Any] = {k: getattr(c, k) for k in _PLANE_KEYS}
        doc |= {k: params[k] for k in ("poll", "poll_interval_ms")}
        eventlog = EventlogParams.model_construct(**params)
        doc["consumers"] = eventlog.consumer_count(first.ranks.ranks_per_node)
        doc |= {
            "writers": len(writers) * params["writers_per_rank"],
            "writer_nodes": nodes,
            "records_per_s_per_node": _aggregate(
                [r.ops_per_s / nodes for r in repeats]
            ),
            "append_p50_ns": c.latency_p50_ns,
            "append_p99_ns": c.latency_p99_ns,
            "seal_p50_ns": seal.latency_p50_ns,
            "seal_p99_ns": seal.latency_p99_ns,
            "tail_p50_ns": None if tail is None else tail.latency_p50_ns,
            "tail_p99_ns": None if tail is None else tail.latency_p99_ns,
            "delay_censored": [
                q
                for q in _DELAY_QUANTILES
                if any(q in b.delay_censored for b in blocks)
            ],
        }
        for q in _DELAY_QUANTILES:
            doc[f"delay_{q}_ns"] = _whole([getattr(b, f"delay_{q}_ns") for b in blocks])
        for name in (
            "seals",
            "clock_err_max_ns",
            "seen_in_window",
            "censored",
            "unseen",
        ):
            doc[name] = _aggregate([getattr(b, name) for b in blocks])
        doc["unbounded"] = _whole([b.unbounded for b in blocks])
        for name, op in (
            ("writes_per_record", "WRITE"),
            ("commits_per_record", "COMMIT"),
        ):
            doc[name] = _whole([_calls_per_op(p, op) for p in appends])
        rows.append(RecordPlaneRow.model_validate(doc))
    return rows


_PLANE_KEYS = (
    "cell",
    "cell_label",
    "target",
    "target_label",
    "fs_type",
    "world_size",
    "num_nodes",
    "repeats",
)


def _append_count(b: AppendOutcome) -> int:
    """Return the appends of `b` that break `append_atomic`."""
    return b.lost + b.torn + b.duplicated + b.foreign


def _left(b: Leftovers) -> int:
    """Return the removals of `b` that left something."""
    return b.fallbacks + b.enotempty


def _segment_total(b: SegmentOutcome) -> int:
    """Return the segment hazards of `b`, the counts that `_segment_counts` names."""
    return sum(n for _, n in _segment_counts(b))


def _severity(b: HazardBlock) -> tuple[float, float]:
    """Return how bad `b` is, for picking the worst repeat or row: its appends
    that break `append_atomic`, its longest lock wait, its removals that left
    something, or its share of first tries that were stale, then its poller
    spread, which alone ranks a phase that polls nothing, or its segment
    hazards, or its sessions' busy retries, then its readers' p99."""
    return _HAZARD_KINDS[type(b)].severity(b)


def _affected(b: HazardBlock) -> bool:
    """Return whether `b` counts an outcome: an append that breaks
    `append_atomic`, a wait over 1 s or a starved contender, a removal that left
    something, a stale first try, a segment hazard, or a session's busy
    retry."""
    return _HAZARD_KINDS[type(b)].affected(b)


def _hazard_text(
    worst: HazardBlock | None,
    repeats: int,
    recorded: int,
    affected: int,
    plotted: Collection[str] | None = None,
) -> str:
    """Return the `text` of a `HazardRow`: the `hazard_clause` of its worst block,
    then `(worst of <n> repeats)` over two or more recorded repeats, with `, in
    <k> of <n>` when only some of them count an outcome, then `; not recorded in
    <m> of <repeats> repeats` when some repeats lack the block. When given
    `plotted`, omit those fields and include every append node's loss."""
    if worst is None:
        return "hazards not recorded (records from a build before PRISM counted them)"
    if plotted is not None and isinstance(worst, AppendOutcome):
        text = _append_clause(worst, plotted, all_nodes=True)
    elif plotted is not None and isinstance(worst, LockWait):
        text = _lock_clause(worst, plotted)
    elif plotted is not None and isinstance(worst, StaleRead):
        text = _stale_clause(worst, plotted)
    else:
        text = hazard_clause(worst)
    if text and recorded > 1:
        some = f", in {affected} of {recorded}" if 0 < affected < recorded else ""
        text += f" (worst of {recorded} repeats{some})"
    if recorded < repeats:
        missing = f"not recorded in {repeats - recorded} of {repeats} repeats"
        text = f"{text}; {missing}" if text else missing
    return text


def hazard_clause(b: HazardBlock) -> str:
    """Return the counts of one phase's hazard block `b` in words, as the run
    summary's `hazards` rows and the text report give them (docs/summary.md,
    `hazards`). Raises nothing."""
    return _HAZARD_KINDS[type(b)].clause(b)


def hazard_witness(b: HazardBlock) -> str | None:
    """Return the first example that hazard block `b` gives, or None when it gives
    none. Raises nothing."""
    return _HAZARD_KINDS[type(b)].witness(b)


def _append_clause(
    b: AppendOutcome, plotted: Collection[str] = (), *, all_nodes: bool = False
) -> str:
    extra = [
        f"{field.replace('_', ' ')} {n:,}"
        for field in ("torn", "duplicated", "foreign", "out_of_order")
        if field not in plotted and (n := getattr(b, field))
    ]
    total = ""
    if not (_append_count(b) or b.out_of_order):
        zero = [f for f in ("lost", "torn", "duplicated") if f not in plotted]
        if zero:
            words = "lost, torn, or duplicated" if len(zero) == 3 else " or ".join(zero)
            total = f"0 of {b.appended:,} appends {words}"
    elif "lost" not in plotted:
        total = f"lost {b.lost:,} of {b.appended:,} appends"
    nodes: list[str] = []
    if all_nodes or (b.lost and len(b.by_node) > 1):
        ordered = sorted(b.by_node, key=lambda n: n.node)
        for (_, lost, appended), group in groupby(
            enumerate(ordered),
            key=lambda item: (
                item[1].node - item[0],
                item[1].lost,
                item[1].appended,
            ),
        ):
            first, *rest = (n.node for _, n in group)
            if rest:
                nodes.append(
                    f"nodes {first}-{rest[-1]} lost {lost:,} of {appended:,} each"
                )
            else:
                nodes.append(f"node {first} lost {lost:,} of {appended:,}")
    if nodes and total:
        total += f" ({', '.join(nodes)})"
    return ", ".join([*([total] if total else nodes), *extra])


def _lock_clause(b: LockWait, plotted: Collection[str] = ()) -> str:
    waits = (
        ("p50", "wait_p50_ns"),
        ("p99", "wait_p99_ns"),
        ("p99.9", "wait_p999_ns"),
        ("max", "wait_max_ns"),
    )
    over = "wait" if b.waits_over_1s == 1 else "waits"
    parts = [
        "lock wait "
        + _durations(
            [
                (label, getattr(b, field))
                for label, field in waits
                if field not in plotted
            ],
            exact=("max",),
        ),
        f"{b.waits_over_1s:,} {over} over 1 s, {b.waits_over_10s:,} over 10 s",
    ]
    if "starved" not in plotted:
        parts.append(
            f"{b.starved:,} of {b.contenders:,} contenders starved "
            "(one wait at least half their time in the phase)"
        )
    if b.jain_fairness is not None and "jain_fairness" not in plotted:
        parts.append(f"fairness {b.jain_fairness:.2f}")
    if b.hold_p50_ns is not None and "hold_p50_ns" not in plotted:
        parts.append("holds " + _durations([("p50", b.hold_p50_ns)]))
    return "; ".join(parts)


def _leftovers_clause(b: Leftovers) -> str:
    counts = [
        f"{word} {n:,}"
        for word, n in (
            ("fallbacks", b.fallbacks),
            ("retries", b.retries),
            ("ENOTEMPTY or EBUSY", b.enotempty),
            (".nfs names", b.silly_renamed),
        )
        if n
    ]
    return f"leftovers: {', '.join(counts)}" if counts else "no leftovers"


def _segment_clause(b: SegmentOutcome) -> str:
    named = [f"{word} {n:,}" for word, n in _segment_counts(b) if n]
    if not named:
        return f"{b.seals:,} seals, no segment hazards"
    return f"{b.seals:,} seals: {', '.join(named)}"


def _sqlite_clause(b: SqliteOutcome) -> str:
    parts = [f"writers {b.writers}, busy retries {b.busy_retries:,}"]
    if b.readers:
        reads = (
            ("p50", b.read_p50_ns),
            ("p99", b.read_p99_ns),
            ("max", b.read_max_ns),
        )
        parts.append(
            f"readers {b.readers}, reads {b.reads:,}, busy retries "
            f"{b.reader_busy_retries:,}, read {_durations(reads, exact=('max',))}"
        )
    else:
        parts.append("no readers")
    if b.wal_bytes_max is not None:
        parts.append(f"WAL up to {format_exact_size(b.wal_bytes_max)}")
    return "; ".join(parts)


def _stale_clause(b: StaleRead, plotted: Collection[str] = ()) -> str:
    if not b.polls:
        if b.poller_spread is None:
            return "fewer than 2 readers polled"
        return f"{b.pollers:,} readers, poller spread {b.poller_spread:.1f}x"
    parts = [] if "first_try_stale" in plotted else [_stale_polls(b)]
    delays = (("p50", b.delay_p50_ns), ("p99", b.delay_p99_ns), ("max", b.delay_max_ns))
    if b.first_try_stale and any(ns is not None for _, ns in delays):
        delay = f"delay {_durations(delays)}"
        if parts:
            parts[0] += f" ({delay})"
        else:
            parts.append(delay)
    if b.timeouts:
        parts.append(f"{b.timeouts:,} timed out")
    if b.poller_spread is not None and b.poller_spread >= 2:
        parts.append(f"poller spread {b.poller_spread:.1f}x")
    return "; ".join(parts)


def _stale_short(b: StaleRead) -> str:
    if b.first_try_stale and b.delay_p50_ns is not None:
        return f"{_stale_polls(b)} (delay {_durations([('p50', b.delay_p50_ns)])})"
    return _stale_polls(b)


def _segment_counts(b: SegmentOutcome) -> list[tuple[str, int]]:
    """Return each count of `b` that `hazard_clause` names, with its words."""
    return [
        ("torn tails", b.torn_tails),
        ("bad lines", b.bad_lines),
        ("duplicated lines", b.duplicated_lines),
        ("dangling lines", b.dangling_lines),
        ("short reads", b.short_reads),
        ("zero-filled reads", b.zero_filled_reads),
        ("mismatched reads", b.mismatched_reads),
        ("ESTALE", b.estale),
        ("replayed renames", b.rename_replays),
        ("zero-filled tail reads", b.tail_zero_filled_reads or 0),
        ("mismatched tail reads", b.tail_mismatched_reads or 0),
    ]


def _durations(
    values: Sequence[tuple[str, int | None]], exact: Collection[str] = ()
) -> str:
    """Return each named duration of `values` that is not None, as `p50 at most
    2.03 ms, max 11.0 s`. A label in `exact` names a value that the record keeps
    exactly, such as the longest lock wait, and reads bare. Every other names the
    top of the histogram bucket that holds the value, so it reads `at most`."""
    return ", ".join(
        f"{label} {'' if label in exact else 'at most '}{format_duration(ns)}"
        for label, ns in values
        if ns is not None
    )


def _stale_polls(b: StaleRead) -> str:
    return f"{b.first_try_stale:,} of {b.polls:,} first {b.method} polls stale"


_B = TypeVar("_B", bound=HazardBlock)


@dataclass(frozen=True)
class _HazardKind(Generic[_B]):
    """How the hazard rows and lines read one `HazardBlock` type: its `severity`
    and whether it is `affected`, as `_severity` and `_affected` give them, its
    `clause` in words, its `short` clause in a target's `hazard_line`, and its
    `witness`."""

    severity: Callable[[_B], tuple[float, float]]
    affected: Callable[[_B], bool]
    clause: Callable[[_B], str]
    short: Callable[[_B], str]
    witness: Callable[[_B], str | None]


_HAZARD_KINDS: dict[type[HazardBlock], _HazardKind[Any]] = {
    AppendOutcome: _HazardKind[AppendOutcome](
        severity=lambda b: (_append_count(b), 0),
        affected=lambda b: _append_count(b) > 0,
        clause=_append_clause,
        short=lambda b: (
            f"lost {b.lost:,} of {b.appended:,} appends"
            if b.lost
            else f"0 of {b.appended:,} appends lost"
        ),
        witness=lambda b: next(iter(b.witness.values()), None),
    ),
    LockWait: _HazardKind[LockWait](
        severity=lambda b: (b.wait_max_ns, 0),
        affected=lambda b: b.waits_over_1s + b.starved > 0,
        clause=_lock_clause,
        short=lambda b: f"lock wait max {format_duration(b.wait_max_ns)}",
        witness=lambda b: b.witness,
    ),
    Leftovers: _HazardKind[Leftovers](
        severity=lambda b: (_left(b), 0),
        affected=lambda b: _left(b) > 0,
        clause=_leftovers_clause,
        short=lambda b: (
            f"removals with leftovers {_left(b):,}" if _left(b) else "no leftovers"
        ),
        witness=lambda b: b.witness,
    ),
    SegmentOutcome: _HazardKind[SegmentOutcome](
        severity=lambda b: (_segment_total(b), 0),
        affected=lambda b: _segment_total(b) > 0,
        clause=_segment_clause,
        short=lambda b: (
            f"segment hazards {_segment_total(b):,}"
            if _segment_total(b)
            else "no segment hazards"
        ),
        witness=lambda b: None,
    ),
    SqliteOutcome: _HazardKind[SqliteOutcome](
        severity=lambda b: (b.busy_retries, b.read_p99_ns or 0),
        affected=lambda b: b.busy_retries > 0,
        clause=_sqlite_clause,
        short=lambda b: (
            f"busy retries {b.busy_retries:,}" if b.busy_retries else "no busy retries"
        ),
        witness=lambda b: None,
    ),
    StaleRead: _HazardKind[StaleRead](
        severity=lambda b: (b.first_try_stale_share or 0, b.poller_spread or 0),
        affected=lambda b: b.first_try_stale > 0,
        clause=_stale_clause,
        short=_stale_short,
        witness=lambda b: b.witness,
    ),
}
"""The `_HazardKind` of each `HazardBlock` type."""


def hazard_line(
    target: str, rows: Sequence[HazardRow], checks: Sequence[SemanticsRow]
) -> str | None:
    """Return the hazard line of target label `target` from its hazard `rows` and
    the POSIX `checks` of its selected records, failed ones included, since a
    promised violation fails its run. The line is `hazards on <target>: <n>
    promised violations`, with each violated promised property's counts summed
    over the checks, then `; unpromised: ` and, for each kind in `HAZARD_SCENARIOS`
    order, the short clause of the worst row that holds a block and, for a stale
    read, polls. The first row of equal severity supplies the clause. A kind's
    clause ends with ` in <benchmark> at <placement>` of its row only when the
    worst block counts an outcome. The line then gives each violated unpromised
    property that no kind clause covers, in order of first appearance among
    the unpromised checks. Each property clause sums the violations and checks
    at the benchmarks and placements where checks found that property broken.
    It ends with ` broken in <benchmark> at <placements>`. The placements are
    joined with ` and ` in ranks then nodes order. Benchmarks come in name order,
    each after the first introduced by ` and in `. The line reads
    `none counted` without clauses. None when `target` has neither rows nor
    checks. Raises nothing."""
    if not rows and not checks:
        return None
    promised = _violations(c for c in checks if c.promised)
    total = sum(v for v, _ in promised.values())
    head = f"hazards on {target}: {total:,} promised "
    head += "violation" if total == 1 else "violations"
    if total:
        head += f" ({', '.join(_violated(promised))})"
    clauses = []
    shown = set()
    for kind in HAZARD_SCENARIOS:
        candidates = [
            (r, block)
            for r in rows
            if r.kind == kind
            and (block := r.worst) is not None
            and not (isinstance(block, StaleRead) and not block.polls)
        ]
        if candidates:
            row, worst = max(candidates, key=lambda item: _severity(item[1]))
            clause = _HAZARD_KINDS[type(worst)].short(worst)
            if _affected(worst):
                clause += f" in {row.scenario} at {row.world_size}r·{row.num_nodes}n"
            clauses.append(clause)
            shown.add(kind)
    unpromised = [
        c for c in checks if not c.promised and _COVERS.get(c.property) not in shown
    ]
    broken: dict[str, dict[str, set[tuple[int, int]]]] = {}
    for c in unpromised:
        by_scenario = broken.setdefault(c.property, {})
        if c.violations:
            by_scenario.setdefault(c.scenario, set()).add((c.world_size, c.num_nodes))
    sums = _violations(
        c
        for c in unpromised
        if (c.world_size, c.num_nodes) in broken[c.property].get(c.scenario, ())
    )
    for prop, by_scenario in broken.items():
        violations, checked = sums.get(prop, (0, 0))
        if violations:
            parts = []
            for scenario, placements in sorted(by_scenario.items()):
                at = " and ".join(f"{r}r·{n}n" for r, n in sorted(placements))
                parts.append(f"in {scenario} at {at}")
            clauses.append(
                f"{prop} {violations:,} of {checked:,} broken {' and '.join(parts)}"
            )
    return f"{head}; unpromised: {', '.join(clauses) or 'none counted'}"


_WRITEBACK_WHEN: dict[WritebackStage, str] = {
    "start": "before the job wrote",
    "setup": "during setup",
    "prepare": "during cache preparation",
}
"""How a writeback line words each stage of `writeback_errors`."""


def writeback_line(target: str, rows: Sequence[WritebackRow]) -> str | None:
    """Return the writeback line of target label `target` from its `writeback`
    rows: `writeback errors that syncfs reported on <target>: `, then per node, by
    host or `node <k>` without one, sorted, the host and each errno and stage it
    reported, in stage order, as `EIO before the job wrote`, `during setup`, or
    `during cache preparation`, with the count of records that hold it, as `h0
    EIO before the job wrote (2 records), EIO during setup (1 record)`, the nodes
    joined by `; `. None when `target` has no rows. Raises nothing."""
    if not rows:
        return None
    found: dict[str, dict[tuple[WritebackStage, str], set[str]]] = {}
    for w in rows:
        seen = found.setdefault(w.host or f"node {w.node}", {})
        seen.setdefault((w.stage, w.errno), set()).add(w.run_id)
    stages = list(_WRITEBACK_WHEN)
    nodes = []
    for host, seen in sorted(found.items()):
        parts = []
        for stage, errno in sorted(seen, key=lambda k: (stages.index(k[0]), k[1])):
            n = len(seen[stage, errno])
            records = "record" if n == 1 else "records"
            parts.append(f"{errno} {_WRITEBACK_WHEN[stage]} ({n} {records})")
        nodes.append(f"{host} {', '.join(parts)}")
    return f"writeback errors that syncfs reported on {target}: {'; '.join(nodes)}"


def _violations(checks: Iterable[SemanticsRow]) -> dict[str, tuple[int, int]]:
    """Return the violations and checked events of `checks`, summed per property,
    in the order the properties first appear."""
    sums: dict[str, tuple[int, int]] = {}
    for c in checks:
        v, n = sums.get(c.property, (0, 0))
        sums[c.property] = v + c.violations, n + c.checked
    return sums


def _violated(sums: Mapping[str, tuple[int, int]]) -> list[str]:
    return [f"{p} {v:,} of {n:,}" for p, (v, n) in sums.items() if v]


def _aggregate(values: Sequence[float | None]) -> Aggregate | None:
    found = [v for v in values if v is not None]
    if not found:
        return None
    return Aggregate(**{name: f(found) for name, f in AGGREGATES.items()})


class ScalingRepeat(NamedTuple):
    """One repeat of one sweep level: its steps per second, or on busy time its
    busy rate, which `judge_scaling` puts in its place, None for a violated
    repeat without busy time, its step p99 in ns, its slowest agent's steps
    over its median agent's, `ok`, whether it ran to its end with every rank's
    raw file and no agent at the iteration cap, its agent count, None when
    unknown, one step over its median agent's steps,
    `violated`, whether a promised check of its record has a violation, the
    CPU allocation of each of its ranks as `evidence.known_allocation` reads
    it, None when unknown,
    the `CLIENT_FACTS` of each of its nodes, None when `client_facts_gap` finds
    them incomplete, `recorded`, False for a planned repeat with no record,
    `degraded`, whether its phase has `degraded timing` (`phase_caveats`),
    because its rate then does not hold to the clock bound, `busy`, whether its
    record's `client_idle` is False, a caveat that leaves the repeat counted,
    since only an NFS client reports it, `exhausted`, whether its phase has
    `work exhausted`, which is never `ok`, since a rank runs out of work only
    when an agent of it ran `iterations` steps, `unproved`, why its
    allocation is not proved for the whole phase, as `_allocation_gap` words
    it, None when it is, `bound`, the visible upper bound of each rank's allocation
    hidden above a cgroup namespace root as `evidence.hidden_bounds` gives it,
    `throttled_local_us`, the most throttled time any rank's `cpu.stat.local`
    gained over the steady phase, None unless every rank read it, and
    `policy`, why its CPU policy readings did not give its allocation, as
    `evidence.policy_gap` names it, or None, and, as `_busy` gives them from
    busy time, `busy_rate`, `progress_ratio`, and `idle`, the first two None
    when its raw docs do not give them, `histogram`, its steady phase's
    latency histogram counts, None in a record of an older build,
    `defect`, whether its cell holds a `kept_defects` entry, `unsettled`,
    whether its cell's records leave it unsettled (`CellRow.unsettled`), and
    `record`, its record, None for a repeat without one."""

    rate: float | None
    p99_ns: int | None
    slowest_ratio: float | None
    ok: bool
    agents: int | None = None
    resolution: float | None = None
    violated: bool = False
    cpus: tuple[float, ...] | None = None
    client: frozenset[tuple[Any, ...]] | None = None
    recorded: bool = True
    unproved: str | None = None
    degraded: bool = False
    busy: bool = False
    exhausted: bool = False
    bound: tuple[float, ...] | None = None
    throttled_local_us: int | None = None
    policy: str | None = None
    busy_rate: float | None = None
    progress_ratio: float | None = None
    idle: int = 0
    histogram: Mapping[int, int] | None = None
    defect: bool = False
    unsettled: bool = False
    record: RunRecord | None = None


def judge_scaling(
    levels: Mapping[int, Sequence[ScalingRepeat]],
    unit: str,
    confounds: Mapping[int, Confound] | None = None,
    scope: str | None = None,
    basis: ScalingBasis = "literal",
) -> ScalingResult:
    """Return the slowdown rule's result for the repeats of each level of one
    sweep, `unit` naming the level in the text, such as `agents/node`, judged
    on `basis`. `confounds` gives why a level does not compare with level 1, as
    `scaling_confounds` finds it, and `scope` the CPU allocation every level
    the scan reaches ran with, as `scaling_scope` words it, which the text
    states after the last good level.

    A repeat counts when it is not `unsettled` and it is `violated`, or when it
    is `ok`, not `degraded`, and has a p99 and, unless it ran fewer than
    `MIN_FAIR_AGENTS` agents, a slowest ratio. The rate of a degraded repeat is not the storage's alone at
    its level, so it extends no frontier. A `busy` repeat counts, and its level names it, because only an
    NFS client reports `client_idle`, so dropping it would judge NFS sweeps by
    a rule that no other filesystem meets. A repeat that does not count is unknown evidence, not a failing
    repeat, so only counted repeats decide a verdict. Level 1 is the reference: R1
    and P1 are the lower medians of the rate and the p99 of its counted repeats. A
    counted repeat at level n passes when it is not `violated`, its cell holds
    no kept defect, `rate / (n * R1)` is at least `SCALING_EFFICIENCY`, its p99
    is at most `SCALING_P99 * P1`, and, with `MIN_FAIR_AGENTS` or more agents,
    its slowest ratio is at least `SCALING_SLOWEST`. Every counted repeat of a
    cell that kept a defect fails, so a definite defect makes a judged level
    `fail`, never `mixed`. A level with fewer than `MIN_CLEAR_REPEATS` counted repeats
    is `hollow`, and so is every level when level 1 is, because R1 and P1 from an
    incomplete reference would judge it, and then no level has an efficiency or p99
    ratio. A level 1 whose R1 is 0, which only `violated` repeats can give, is no
    reference either. Else it is `pass` when every counted repeat passes, `fail`
    when none does, and `mixed` otherwise. The scan goes up the levels and stops
    before the first hollow or confounded one: `last_good` is the largest level up
    to which every level passes, `first_slow` the smallest failing level, `mixed`
    the mixed levels, and `nonmonotonic` says that a level above `first_slow`
    passes. When level 1 is hollow, or the max over the min of its rates is above
    `SCALING_SPREAD` or has no value because a rate is 0, or level 1 is confounded,
    no level is stated: `last_good` and `first_slow` are None, `mixed` is empty, and
    `nonmonotonic` is False. The efficiency and slowest tests and the spread
    compare with their bounds by `stats.below` and `stats.above`. A text that
    names a confound ends with `; ` and each of its `Confound.hints`.

    On busy time, `basis` `think`, a repeat counts with a `busy_rate` in place
    of a p99 and a `progress_ratio` in place of a slowest ratio, and each
    counted repeat is judged as above with those two in place of its rate and
    slowest ratio, and the p99 of its level's counted repeats' steps pooled in
    place of its own p99, so P1 is level 1's pooled p99. A level whose pool
    holds fewer steps than a p99 needs is `hollow`, and so is every level when
    level 1's is, with the text `no reference: level 1 has <n> steps over <k>
    counted repeats; a pooled p99 needs 100`. Raises nothing."""
    confounded = dict(confounds or {})
    counted = {
        n: [r for r in reps if _counts(r, basis)] for n, reps in sorted(levels.items())
    }
    pools: dict[int, tuple[int | None, int]] = {}
    if basis == "think":
        for n, ok in counted.items():
            steps = pool_histograms(r.histogram for r in ok if r.histogram is not None)
            top = histogram_quantile(steps, PERCENTILE_FLOORS["p99"][0])
            pools[n] = (None if top is None else top[1], sum(steps.values()))
        counted = {
            n: [
                r._replace(
                    rate=r.busy_rate, p99_ns=pools[n][0], slowest_ratio=r.progress_ratio
                )
                for r in ok
            ]
            for n, ok in counted.items()
        }
    ref = counted.get(1, [])
    rates = [r.rate for r in ref if r.rate is not None]
    spread = max(rates) / min(rates) if rates and min(rates) > 0 else None
    r1 = (
        statistics.median_low(rates) if len(ref) >= MIN_CLEAR_REPEATS and rates else 0.0
    )
    p99s = [r.p99_ns for r in ref if r.p99_ns]
    p1 = statistics.median_low(p99s) if r1 > 0 and p99s else 0
    whole = r1 > 0 and (basis == "literal" or p1 > 0)
    verdicts: dict[int, Literal["pass", "fail", "mixed", "hollow"]] = {}
    failed: dict[int, dict[str, int]] = {}
    rows = []
    for n, ok in counted.items():
        verdict: Literal["pass", "fail", "mixed", "hollow"] = "hollow"
        failed[n] = {}
        pooled = basis == "literal" or pools[n][0] is not None
        if whole and pooled and len(ok) >= MIN_CLEAR_REPEATS:
            tests = [_failed_tests(r, n, r1, p1) for r in ok]
            fails = [any(f.values()) for f in tests]
            verdict = "fail" if all(fails) else "mixed" if any(fails) else "pass"
            failed[n] = {t: k for t in tests[0] if (k := sum(f[t] for f in tests))}
        verdicts[n] = verdict
        efficiency = _aggregate(
            [r.rate / (n * r1) for r in ok if r1 and r.rate is not None]
        )
        p99_ratio = _aggregate([r.p99_ns / p1 for r in ok if p1 and r.p99_ns])
        slowest = _aggregate([r.slowest_ratio for r in ok])
        marginal = (
            [] if verdict == "hollow" else _marginal(efficiency, p99_ratio, slowest)
        )
        row = ScalingLevel(
            level=n,
            verdict=verdict,
            repeats=len(levels[n]),
            ok_repeats=len(ok),
            efficiency=efficiency,
            p99_ratio=p99_ratio,
            slowest_ratio=slowest,
            slowest_resolution=_aggregate([r.resolution for r in ok]),
            slowest_note=_slowest_note(ok),
            unrecorded=sum(not r.recorded for r in levels[n]),
            degraded=sum(r.degraded for r in levels[n]),
            busy=sum(r.busy for r in levels[n]),
            exhausted=sum(r.exhausted for r in levels[n]),
            unsettled=sum(r.unsettled for r in levels[n]),
            effective_cpus=_distinct([r.cpus for r in ok]),
            effective_cpus_bound=_distinct([r.bound for r in ok]),
            throttled_local_us=_whole([r.throttled_local_us for r in ok]),
            cpu_policy=sorted({r.policy for r in ok if r.policy is not None}),
            confound=confounded[n].text if n in confounded else None,
            failed_tests=failed[n],
            marginal=marginal,
            pooled_p99_ns=pools[n][0] if pools else None,
            pooled_steps=pools[n][1] if pools else None,
            idle_agents=sum(r.idle for r in ok),
        )
        if n in confounded:
            row._hints = confounded[n].hints
        rows.append(row)
    kind: FrontierKind = "no reference"
    if len(ref) < MIN_CLEAR_REPEATS:
        text = f"no reference: fewer than {MIN_CLEAR_REPEATS} ok repeats at level 1"
    elif r1 <= 0:
        text = "no reference: level 1 rate is 0"
    elif not whole:
        text = (
            f"no reference: level 1 has {pools[1][1]} steps over {len(ref)} "
            f"counted repeats; a pooled p99 needs {PERCENTILE_FLOORS['p99'][1]}"
        )
    elif spread is None or above(spread, SCALING_SPREAD):
        kind, text = "noisy reference", "noisy reference"
    elif 1 in confounded:
        kind, text = "confounded at 1", f"confounded at 1: {_hinted(confounded[1])}"
    else:
        scanned = list(
            takewhile(
                lambda n: verdicts[n] != "hollow" and n not in confounded, verdicts
            )
        )
        good = list(takewhile(lambda n: verdicts[n] == "pass", scanned))
        last_good = good[-1] if good else None
        first_slow = next((n for n in scanned if verdicts[n] == "fail"), None)
        passing = [
            n
            for n in scanned
            if first_slow is not None and n > first_slow and verdicts[n] == "pass"
        ]
        mixed = [n for n in scanned if verdicts[n] == "mixed"]
        stop = next((n for n in verdicts if n not in scanned), None)
        stopped = stop is not None
        why = None if stop not in confounded else f"{stop}: {_hinted(confounded[stop])}"
        kind, text = _scaling_text(
            last_good,
            first_slow,
            mixed,
            passing,
            stopped,
            unit,
            list(verdicts),
            why,
            scope,
            None if first_slow is None else _only_defects(failed[first_slow]),
        )
        stated = kind not in ("no reference", "nonmonotonic")
        return ScalingResult(
            levels=rows,
            last_good=last_good,
            first_slow=first_slow,
            mixed=mixed,
            nonmonotonic=bool(passing),
            reference_spread=spread,
            frontier_kind=kind,
            text=text,
            scope=scope if stated else None,
            stop_confound=why if stated else None,
            basis=basis,
        )
    return ScalingResult(
        levels=rows,
        last_good=None,
        first_slow=None,
        mixed=[],
        nonmonotonic=False,
        reference_spread=spread,
        frontier_kind=kind,
        text=text,
        scope=None,
        stop_confound=None,
        basis=basis,
    )


def _counts(r: ScalingRepeat, basis: ScalingBasis) -> bool:
    measured, slowest = (
        (r.p99_ns, r.slowest_ratio)
        if basis == "literal"
        else (r.busy_rate, r.progress_ratio)
    )
    return not r.unsettled and (
        r.violated
        or (
            r.ok
            and not r.degraded
            and measured is not None
            and (slowest is not None or _blind(r))
        )
    )


def _distinct(per_repeat: Sequence[tuple[float, ...] | None]) -> list[float] | None:
    """Return the distinct per-rank values of every repeat, sorted, or None when
    a repeat has none or there is no repeat."""
    if not per_repeat or None in per_repeat:
        return None
    return sorted({v for rank in per_repeat if rank is not None for v in rank})


def _whole(values: Sequence[float | None]) -> Aggregate | None:
    return None if None in values else _aggregate(values)


def _pct(share: float) -> str:
    """Return `share` as a percent with three significant digits, such as
    `0.41%` for 0.0041, `<0.01%` for a share above 0 that would round to
    fewer, by `stats.below`, so a share of exactly 1/10000 in counts reads
    `0.01%` though its float lands an ulp under, and whole percents from 1000%
    up, so it never takes an exponent."""
    pct = 100 * share
    if pct > 0 and below(pct, Fraction(1, 100)):
        return "<0.01%"
    return f"{pct:.3g}%" if pct < 1000 else f"{pct:.0f}%"


class Confound(NamedTuple):
    """Why a level of one sweep does not compare with level 1, in the words of
    `scaling_confounds`, and the `scaling_hints` of the gaps of the allocation
    it leaves unproved."""

    text: str
    hints: list[str]


def scaling_confounds(
    levels: Mapping[int, Sequence[ScalingRepeat]],
    basis: ScalingBasis = "literal",
    phase: str = "steady",
    raws: Mapping[str, Mapping[str, list[Any]]] | None = None,
) -> dict[int, Confound]:
    """Return, by level, why the repeats of a level of one sweep that count on
    `basis` do not compare with level 1's, for each level with a counted repeat
    that has a reason. A frontier claims one CPU allocation across every counted repeat
    of every level it spans, and a level that compares two allocations or two
    clients measures them as much as its level. The reasons, joined with `, `:
    the `_unproved` confound when a counted repeat of the level has an
    `unproved` allocation, such as `allocation unproved: cpu_policy quota
    changed` or `allocation stability unproved`, since what its ranks saw at
    a few instants cannot show the limits they could not see or a change that
    reverted, else, for a level above 1 whose level 1 repeats give no one
    allocation, `ALLOCATION_UNPROVED: level 1 <reason>` with level 1's
    allocation reason, since nothing then proves that the level ran with
    level 1's allocation, else `EFFECTIVE_CPUS_DIFFERS (<cpus> vs <cpus>)` when
    the known allocations of the level's ranks differ from level 1's, or
    `EFFECTIVE_CPUS_DIFFERS (<cpus> + <cpus>)` when level 1's ranks ran with
    two or more, each read rank by rank. A level above 1 compares allocations
    only with a level 1 whose repeats give one known allocation, as level 1
    names any other. Then, for level 1, `CLIENT_FACTS_INCOMPLETE` when a
    counted repeat's facts are incomplete, else `client facts differ
    (<keys>)` naming each `CLIENT_FACTS` field whose values differ between
    its repeats. For a level above 1, when its counted repeats and level 1's
    hold records, the mount keys and the `clients`, `toolchain`, and `stop`
    reasons of `evaluate.confounds`, in that order and each sorted, of level
    1's records against the level's in `phase`, with their raw docs `raws` and
    `clients` in `vary`, since a level whose ranks and nodes ran other mounts,
    client facts, modules, tool binaries, or stops, or paired them otherwise,
    measures them as much as its level. A level 1 without a counted repeat
    leaves its allocation unknown, which the allocation reason names. The
    hints are those of the gaps of the level's unproved allocation, or of
    level 1's allocation reason when the level names it. Raises nothing."""
    counted = {
        n: [r for r in reps if _counts(r, basis)] for n, reps in sorted(levels.items())
    }
    ref = counted.get(1, [])
    ref_why = _allocation_why(ref, 1, None)
    ref_known = _distinct([r.cpus for r in ref])
    ref_cpus = ref_known if ref_why is None and ref_known is not None else None
    base = [r.record for r in ref if r.record is not None]
    out = {}
    for n, ok in counted.items():
        if not ok:
            continue
        why: list[str] = []
        gaps: list[str] = []
        own = ref_why if n == 1 else _allocation_why(ok, n, ref_cpus)
        if own is not None:
            text, gaps = own
            why.append(text)
        elif ref_why is not None:
            # Level 1's gaps, or the CPUs its ranks differ in, are the gap here.
            gaps = ref_why[1] or [ref_why[0]]
            why.append(f"{ALLOCATION_UNPROVED}: level 1 {', '.join(gaps)}")
        if n == 1:
            if _facts(ok) is None:
                why.append(CLIENT_FACTS_INCOMPLETE)
            elif keys := _fact_keys([r.client or frozenset() for r in ok]):
                why.append(f"client facts differ ({', '.join(keys)})")
        elif base and (mine := [r.record for r in ok if r.record is not None]):
            found = confounds(base, mine, {"clients"}, phase, raws)
            for kind in (found.mount, found.clients, found.toolchain, found.stop):
                why += sorted(kind)
        if why:
            out[n] = Confound(", ".join(why), scaling_hints(gaps))
    return out


def _allocation_why(
    ok: Sequence[ScalingRepeat], n: int, ref: list[float] | None
) -> tuple[str, list[str]] | None:
    """Return why the allocation of the counted repeats `ok` of level `n` does
    not compare with level 1's allocation `ref`, None when unknown, and the
    gaps of an unproved one: the `_unproved` confound and the distinct
    `unproved` of its repeats, sorted, or `EFFECTIVE_CPUS_UNKNOWN` for
    repeats that give no allocation and no reason, when a repeat's is
    unproved, `EFFECTIVE_CPUS_DIFFERS` with level 1's two or more
    allocations, or with `ref` and the level's when they differ, and no gap,
    else None."""
    cpus = _distinct([r.cpus for r in ok])
    if any(r.unproved for r in ok) or cpus is None:
        gaps = sorted({r.unproved for r in ok if r.unproved}) or [
            EFFECTIVE_CPUS_UNKNOWN
        ]
        return _unproved(gaps), gaps
    if n == 1 and len(cpus) > 1:
        return f"{EFFECTIVE_CPUS_DIFFERS} ({_cpus_text(cpus)})", []
    if n != 1 and ref is not None and cpus != ref:
        return f"{EFFECTIVE_CPUS_DIFFERS} ({_cpus_text(ref)} vs {_cpus_text(cpus)})", []
    return None


ALLOCATION_UNPROVED = "allocation unproved"
"""The start of the confound of a sweep level where the CPU allocation of a
counted repeat is unknown or changed, so no frontier can claim that the level
ran with level 1's allocation."""
STABILITY_UNPROVED = "allocation stability unproved"
"""Why a repeat whose ranks' limits are known and agree at every reading still
proves no allocation: no collector that the `--site` profile configures
stated that the limits of the levels it read held for the whole record
(`evidence.policy_stable`), and the confound of a level whose counted
repeats all lack only that."""


def _unproved(gaps: list[str]) -> str:
    """Return the confound of counted repeats whose allocation has the `gaps`:
    `STABILITY_UNPROVED` when each lacks only the stability proof, else
    `ALLOCATION_UNPROVED: <gaps>`, `STABILITY_UNPROVED` among them."""
    if gaps == [STABILITY_UNPROVED]:
        return STABILITY_UNPROVED
    return f"{ALLOCATION_UNPROVED}: {', '.join(gaps)}"


SCALING_HINT = (
    "to decide it, configure a cpu_policy collector whose readings reach "
    "each rank's namespace root or own cgroup and state since when their "
    "limits held, and give its site profile to prism report as --site "
    "(docs/remote.md#cpu-policy)"
)
"""How to prove the allocation of a sweep level whose confound names a gap,
which its text and finding state after it. A rank reads its own limits
only at instants, so where it sees every limit it still needs a collector's
statement that they held, unlike the `ALLOCATION_HINT` of a comparison."""
V1_LAYOUT = "cgroup v1"
"""Why no collector can prove the allocation of a rank whose quota is a
cgroup v1 limit: a collector reads cgroup v2 levels."""
LAYOUT_HINT = (
    "no cpu_policy collector reads a cgroup v1 quota or a host without "
    "cgroups, so to decide it, run where the CPU limits are cgroup v2 limits "
    "and configure a cpu_policy collector (docs/remote.md#cpu-policy)"
)
"""How to prove the allocation of a sweep level whose confound names a
cgroup layout that no collector reads, `NO_CGROUP` or `V1_LAYOUT`, where the
`SCALING_HINT` asks for readings that cannot exist."""


WRITTEN_HINT = (
    "a limit file of a cgroup that a rank watches was written while it ran, "
    "so to decide it, run the sweep again where nothing writes those files "
    "(docs/remote.md#cpu-policy)"
)
"""How to prove the allocation of a sweep level whose confound names
`evidence.OWN_WRITTEN`. A collector cannot help there: the write is on the
rank's own record."""
MOVED_HINT = (
    "a process was moved into or out of a rank's own cgroup while it ran, so "
    "to decide it, run the sweep again where nothing moves the ranks or their "
    "agents between cgroups (docs/remote.md#cpu-policy)"
)
"""How to prove the allocation of a sweep level whose confound names
`evidence.MOVED`."""
WATCH_HINT = (
    "each rank needs an inotify watch of its cgroups that loses no event, so to "
    "decide it, run the sweep again on Linux with cgroup v2, where "
    "fs.inotify.max_user_instances leaves one instance and "
    "fs.inotify.max_user_watches one watch per watched file for each rank on a "
    "node, and fs.inotify.max_queued_events is above the events that a rank's "
    "watch queues in one phase (docs/remote.md#cpu-policy)"
)
"""How to prove the allocation of a sweep level whose confound names
`evidence.OWN_UNKNOWN` or `evidence.MOVES_UNKNOWN`, where the rank's record
gives no count. Each limit matches one way to lose it: the rank armed no watch
because `inotify_init1` found the user's instances used up, or because
`inotify_add_watch` found the user's watches used up, or its watch lost an
event on a queue overflow (inotify(7)). The record holds only the null count,
the same as off Linux, on cgroup v1, or from an older build, so the hint names
each limit beside the resource it bounds."""
OWN_HINTS = {
    MOVED: MOVED_HINT,
    OWN_WRITTEN: WRITTEN_HINT,
    OWN_UNKNOWN: WATCH_HINT,
    MOVES_UNKNOWN: WATCH_HINT,
}
"""The hint of each gap that a rank's own record gives, in place of the
`SCALING_HINT`, which asks for a collector."""


def scaling_hints(gaps: Sequence[str]) -> list[str]:
    """Return how to prove the allocation that the `gaps`, a sweep level's,
    leave unproved: `LAYOUT_HINT` when they hold `NO_CGROUP` or `V1_LAYOUT`,
    else the distinct hints of the gaps in their order, the `OWN_HINTS` entry
    of a gap there and `SCALING_HINT` for any other, or none without a gap.
    Raises nothing."""
    if NO_CGROUP in gaps or V1_LAYOUT in gaps:
        return [LAYOUT_HINT]
    return list(dict.fromkeys(OWN_HINTS.get(g, SCALING_HINT) for g in gaps))


def _hinted(confound: Confound) -> str:
    return "; ".join([confound.text, *confound.hints])


def scaling_scope(
    levels: Mapping[int, Sequence[ScalingRepeat]], basis: ScalingBasis = "literal"
) -> str | None:
    """Return the CPU allocation that a frontier of the sweep `levels` holds
    for, as its text states it, `at <cpus> CPUs per rank`, when every rank of
    the level 1 repeats that count on `basis` has that one known allocation,
    else None, when level 1 is confounded and states no frontier.
    `scaling_confounds` stops the
    scan before any level whose allocation is unknown or differs, so the scope
    holds for every level the frontier spans. Raises nothing."""
    cpus = _distinct([r.cpus for r in levels.get(1, ()) if _counts(r, basis)])
    if cpus is None or len(cpus) != 1:
        return None
    return f"at {cpus[0]:g} CPUs per rank"


def _facts(ok: Sequence[ScalingRepeat]) -> frozenset[tuple[Any, ...]] | None:
    """Return the client facts of every node of the repeats `ok`, or None when
    a repeat's are incomplete or `ok` is empty."""
    clients = [r.client for r in ok]
    if not clients or None in clients:
        return None
    return frozenset(f for c in clients if c is not None for f in c)


def _fact_keys(groups: Sequence[frozenset[tuple[Any, ...]]]) -> list[str]:
    """Return each `CLIENT_FACTS` field whose set of values is not the same in
    every group of node facts of `groups`."""
    return [
        k
        for i, k in enumerate(CLIENT_FACTS)
        if len({frozenset(f[i] for f in g) for g in groups}) > 1
    ]


def _cpus_text(cpus: Sequence[float]) -> str:
    return " + ".join(f"{c:g}" for c in cpus)


HIDDEN_ALLOCATION = "configured allocation hidden above the namespace root"
"""Why a visible CPU bound is not the allocation: the cgroups above the rank's
cgroup namespace root, whose quotas may be lower, cannot be seen."""


def _bound_text(bounds: Sequence[float]) -> str:
    return f"at most {_cpus_text(bounds)} CPUs ({HIDDEN_ALLOCATION})"


def _blind(r: ScalingRepeat) -> bool:
    """Whether `r` ran too few active agents for the slowest-agent test to
    fail."""
    return r.agents is not None and r.agents - r.idle < MIN_FAIR_AGENTS


def _slowest_note(ok: Sequence[ScalingRepeat]) -> str | None:
    """Return `n/a: <n> agent(s)`, with the most active agents of any counted
    repeat `ok`, when every one is `_blind`."""
    if not ok or not all(map(_blind, ok)):
        return None
    n = max(r.agents - r.idle for r in ok if r.agents is not None)
    return f"n/a: {n} agent" if n == 1 else f"n/a: {n} agents"


def _failed_tests(r: ScalingRepeat, n: int, r1: float, p1: int) -> dict[str, bool]:
    """Return each test of `judge_scaling`, in the order the rule states them,
    with whether the counted repeat `r` at level `n` fails it against reference
    R1 and P1. The efficiency and slowest tests compare by `stats.below`, so a
    rate of exactly 0.8 of linear passes. A test fails only on a measured value,
    so a `violated` repeat with no rate, p99, or slowest ratio fails only
    `promised check`, and `kept defect` too when its cell kept a defect."""
    return {
        "efficiency": r.rate is not None
        and below(r.rate, SCALING_EFFICIENCY * n * Fraction(r1)),
        "p99": r.p99_ns is not None and r.p99_ns > SCALING_P99 * p1,
        "slowest": r.slowest_ratio is not None
        and below(r.slowest_ratio, SCALING_SLOWEST),
        "promised check": r.violated,
        "kept defect": r.defect,
    }


def _marginal(
    efficiency: Aggregate | None, p99_ratio: Aggregate | None, slowest: Aggregate | None
) -> list[str]:
    """Return the tests whose level median, of `efficiency`, `p99_ratio`, or
    `slowest`, lies within `SCALING_MARGIN` of its bound, plus `RATIO_SLACK`."""
    return [
        test
        for test, (found, bound) in _test_bounds(efficiency, p99_ratio, slowest).items()
        if found is not None
        and abs(found.median / bound - 1) <= float(SCALING_MARGIN + RATIO_SLACK)
    ]


def _test_bounds(
    efficiency: Aggregate | None, p99_ratio: Aggregate | None, slowest: Aggregate | None
) -> dict[str, tuple[Aggregate | None, float]]:
    """Return each test of the slowdown rule that has a bound with its level
    aggregate and that bound."""
    return {
        "efficiency": (efficiency, float(SCALING_EFFICIENCY)),
        "p99": (p99_ratio, float(SCALING_P99)),
        "slowest": (slowest, float(SCALING_SLOWEST)),
    }


def _scaling_text(
    last_good: int | None,
    first_slow: int | None,
    mixed: Sequence[int],
    passing: Sequence[int],
    stopped: bool,
    unit: str,
    tested: Sequence[int],
    confounded: str | None = None,
    scope: str | None = None,
    fails: Sequence[str] | None = None,
) -> tuple[FrontierKind, str]:
    """Return what the result of a sweep with a reference states and the result
    in the words of docs/summary.md, `agent_scaling`. A bound names only the levels in `tested`:
    `at least` adds that the next doubling was not run, and `between` names the
    doublings between its two levels that were not run, since a tested level is
    not a capacity. `fails`, the tests of `first_slow` when it failed only on
    `DEFECT_TESTS`, makes the level no slowdown bound: `between` becomes `fails
    at`, `last good <L> <unit>` and then `; fails at <F>: <tests>`.
    `confounded`, `<level>: <why>`, names the confounded level where the scan
    stopped, and `scope`, when given, follows the stated frontier, before any
    `;` clause, as `_frontier_tail` words them."""
    if last_good is None:
        return "no reference", "no reference: level 1 does not pass"
    if passing:
        return "nonmonotonic", (
            f"nonmonotonic: fails at {first_slow}, passes at {passing[0]}; "
            "no boundary stated"
        )
    kind: FrontierKind
    if first_slow is not None and not mixed and fails:
        kind, head = "fails at", f"last good {last_good} {unit}"
    elif first_slow is not None and not mixed:
        gap = [n for n in _doublings(last_good, first_slow) if n not in tested]
        note = "" if not gap else f" ({_span_text(gap)} not run)"
        kind, head = "between", f"between {last_good} and {first_slow} {unit}{note}"
    elif stopped and first_slow is None:
        kind, head = "unknown beyond", f"unknown beyond {last_good}"
    elif mixed:
        kind, head = "last good", f"last good {last_good}"
    else:
        kind = "at least"
        head = (
            f"at least {last_good} {unit} (highest level tested; "
            f"{2 * last_good} not run)"
        )
    return kind, head + _frontier_tail(
        kind, scope, mixed, first_slow, confounded, fails
    )


def _frontier_tail(
    kind: FrontierKind,
    scope: str | None,
    mixed: Sequence[int],
    first_slow: int | None,
    confounded: str | None,
    fails: Sequence[str] | None,
) -> str:
    """Return what follows the leading words of a stated frontier of `kind`: the
    allocation `scope`, then `; confounded at <confounded>` for `unknown beyond`,
    `; mixed at <mixed>` and the first slow level for `last good`, and the
    first slow level for `fails at`. The first slow level reads `; fails at
    <first_slow>: <fails>` when it failed only on the defect tests `fails`,
    else `; slow at <first_slow>`."""
    tail = "" if scope is None else f" {scope}"
    if kind == "unknown beyond" and confounded is not None:
        tail += f"; confounded at {confounded}"
    if kind == "last good":
        tail += f"; mixed at {', '.join(map(str, mixed))}"
    if kind in ("last good", "fails at") and first_slow is not None:
        tail += (
            f"; fails at {first_slow}: {', '.join(fails)}"
            if fails
            else f"; slow at {first_slow}"
        )
    return tail


def _only_defects(failed: Mapping[str, int]) -> list[str] | None:
    """Return the tests of `failed`, a level's `failed_tests`, when every one of
    them is in `DEFECT_TESTS`, else None."""
    tests = list(failed)
    return tests if tests and all(t in DEFECT_TESTS for t in tests) else None


def defect_tests(row: AgentScalingRow | CapacitySurfaceRow) -> list[str] | None:
    """Return the failed tests of the `first_slow` level of `row`, in the order
    the rule states them, when every one is in `DEFECT_TESTS`, so the level
    failed on a definite defect and not on a slowdown, else None, also when
    `row` has no `first_slow`. Every view that words a failing level reads this
    rule. Raises nothing."""
    level = next((lvl for lvl in row.levels if lvl.level == row.first_slow), None)
    return None if level is None else _only_defects(level.failed_tests)


def _doublings(low: int, high: int) -> list[int]:
    out = []
    n = 2 * low
    while n < high:
        out.append(n)
        n *= 2
    return out


def _span_text(levels: Sequence[int]) -> str:
    return str(levels[0]) if len(levels) == 1 else f"{levels[0]} to {levels[-1]}"


_Docs = list[tuple[int, dict[str, Any]]]
"""The raw docs of one phase of one record, each with the node of its rank, in
rank order."""
_CellRepeat = tuple[RunRecord, PhaseRecord, _Docs]
"""One repeat of a cell: its record, its phase, and the phase's raw docs."""


def _raw_slots(
    raws: Mapping[str, Mapping[str, list[Any]]], r: RunRecord, p: PhaseRecord
) -> list[Any]:
    """Return the raw doc slot of each rank of `r`'s phase `p`, None for a rank
    without a readable file."""
    return raws.get(r.run_id, {}).get(p.name) or []


def _raw_docs(
    raws: Mapping[str, Mapping[str, list[Any]]], r: RunRecord, p: PhaseRecord
) -> _Docs:
    node = {rank.rank: rank.node for rank in p.per_rank}
    docs = _raw_slots(raws, r, p)
    return [(node[i], d) for i, d in enumerate(docs) if d is not None and i in node]


def _missing_ranks(
    raws: Mapping[str, Mapping[str, list[Any]]], r: RunRecord, p: PhaseRecord
) -> list[int]:
    """Return the ranks of `r`'s raw phase `p` whose raw file is missing, or for
    an agent scenario short, as `evidence.missing_ranks` finds them over the
    ranks that write one: every rank of an agent scenario, the readers of
    `swarm.board`, ranks from `boards` on, the readers of `coord.replace` by
    `ReplaceParams.roles`, and the partners of `coord.visibility` by
    `visibility_roles`."""
    slots = _raw_slots(raws, r, p)
    n = r.ranks.world_size
    if r.scenario in AGENT_SCENARIOS:
        return missing_ranks(slots, range(n), r.params.get("agents_per_rank", 1))
    params = load_scenario(r.scenario).Params.model_construct().model_dump(mode="json")
    params |= r.params
    if r.scenario == "swarm.board":
        return missing_ranks(slots, range(params["boards"], n))
    if r.scenario == "coord.replace":
        return missing_ranks(slots, ReplaceParams.model_construct(**params).roles(n)[1])
    partners = visibility_roles(params["pairing"], n, r.ranks.ranks_per_node)[1]
    return missing_ranks(slots, partners)


def phase_index(r: RunRecord, row: PhaseRow) -> int:
    """Return the index in `r.phases` of the measured phase of `r` that `row`, a
    `phases` row of any direction, copies."""
    return next(
        i
        for i, p in enumerate(r.phases)
        if p.kind is SpanKind.MEASURED
        and (p.name, p.role, p.pass_, p.sweep_nodes)
        == (row.phase, row.role, row.pass_, row.sweep_nodes)
    )


def _record_phase(r: RunRecord, row: PhaseRow) -> PhaseRecord:
    return r.phases[phase_index(r, row)]


def _raw_caveats(
    row: PhaseRow, r: RunRecord, raws: Mapping[str, Mapping[str, list[Any]]]
) -> PhaseRow:
    """Return `row`, a phase row of `r`, with the caveats `record_caveats` gives
    its phase."""
    caveats = record_caveats(r, _record_phase(r, row), raws)
    if caveats == row.caveats:
        return row
    return row.model_copy(update={"caveats": caveats})


def _rank_list(ranks: list[int]) -> str:
    runs: list[list[int]] = []
    for rank in ranks:
        if not runs or rank != runs[-1][-1] + 1:
            runs.append([rank])
        else:
            runs[-1].append(rank)
    shown, rest = runs[:8], runs[8:]
    parts = [
        f"{run[0]}–{run[-1]}" if len(run) >= 3 else ", ".join(map(str, run))
        for run in shown
    ]
    if rest:
        parts.append(f"and {sum(map(len, rest)):,} more")
    return ", ".join(parts)


def record_caveats(
    r: RunRecord,
    p: PhaseRecord,
    raws: Mapping[str, Mapping[str, list[Any]]] | None,
) -> list[str]:
    """Return every caveat of phase `p` of `r`, the one list that summary.json
    `phases`, the dashboard, and both `prism report` outputs show: the
    `phase_caveats` of `p`, then, given the raw side files `raws` that
    `build_summary` takes, for a measured phase of `RAW_PHASES`,
    `no raw side file` for a phase of a record in `raws` with no doc, and, for
    a phase with some docs, `missing raw rank <ranks>` for the ranks
    `_missing_ranks` finds, with a range for each run of three or more
    consecutive ranks. The list shows up to eight runs and counts any remaining
    missing ranks. An `agent.session` steady phase of a run with
    `git_status` or `commit` gets `agent CPU leaves out child processes (raw doc
    before child CPU)` when an `agent_cpu` entry of its docs has no child keys,
    as in a doc written before agents counted their children. An agent phase
    with some docs also gets the `evidence.effective_cpus` reason, such as
    `effective_cpus not readable`, when its ranks' docs give no value, and
    `evidence.LIMITS_CHANGED` when a rank's own reads of its limits around the
    phase differ. When a rank's doc did not read every ancestor
    cgroup's `cpu.max`, it gets the caveat `_ancestor_caveat` gives, unless
    `evidence.policy_cpus` gives the allocation. Then come `cpu_policy <reason>`
    with the reason `evidence.policy_gap` gives, if any, for a rank that read
    every ancestor too, and each of `evidence.policy_warnings`, then the
    `evidence.cgroup_caveats` that name a host without cgroups or a quota read
    from cgroup v1. Then comes `THINK_UNRECORDED` for a phase with think time
    whose docs do not record each agent's pauses within the wall, as `_busy`
    checks, and last `HARNESS_CEILING` when the `_gather_tail` of the docs, the
    time a rank took after the last agent op to merge its agents' reports, is
    over 1% of the wall. Given `raws`, a phase of `CAVEAT_RAW_PHASES` gets none of
    these but the `_cleanup_caveats` of its docs. Raises nothing."""
    caveats = list(phase_caveats(p))
    scenario = phase_scenario(r, p)
    measured = p.kind is SpanKind.MEASURED
    if raws is not None and raw_phase(scenario, p.name, CAVEAT_RAW_PHASES):
        return caveats + _cleanup_caveats([d for d in _raw_slots(raws, r, p) if d])
    if raws is None or not measured or not raw_phase(scenario, p.name):
        return caveats
    agent = scenario in AGENT_SCENARIOS
    if r.run_id in raws and not any(raws[r.run_id].get(p.name) or []):
        caveats.append("no raw side file")
    elif r.run_id in raws:
        if missing := _missing_ranks(raws, r, p):
            word = "rank" if len(missing) == 1 else "ranks"
            caveats.append(f"missing raw {word} {_rank_list(missing)}")
        docs = _raw_docs(raws, r, p)
        limits = [d.get("cpu") for _, d in docs]
        cpus = [a for _, d in docs for a in d.get("agent_cpu", [])]
        git = r.params.get("git_status") or r.params.get("commit")
        if git and any("child_user_us" not in a for a in cpus):
            caveats.append(
                "agent CPU leaves out child processes (raw doc before child CPU)"
            )
        if agent and isinstance(effective := effective_cpus(limits), Unknown):
            caveats.append(str(effective))
        if agent and limits_changed(limits) == LIMITS_CHANGED:
            caveats.append(LIMITS_CHANGED)
        if agent and own_cgroup_only(limits) and policy_cpus(limits) is None:
            caveats.append(_ancestor_caveat(limits))
        if agent and (gap := policy_gap(limits)):
            caveats.append(f"cpu_policy {gap}")
        if agent:
            caveats += policy_warnings(limits)
            caveats += cgroup_caveats(limits)
        if agent and _pauses(r) and _busy(docs, p.wall_ns) is None:
            caveats.append(THINK_UNRECORDED)
        if 100 * (tail := _gather_tail(docs)) > p.wall_ns:
            caveats.append(
                f"{HARNESS_CEILING} gathering agent reports took "
                f"{format_duration(tail)}, over 1% of the "
                f"{format_duration(p.wall_ns)} steady window"
            )
    return caveats


def _gather_tail(docs: _Docs) -> int:
    """Return the largest `coordinator.gather_tail_ns` of the raw docs `docs`, or 0
    when none has `coordinator`, as with 1 agent per rank or from a build before
    the gather tail."""
    return max(
        (d["coordinator"]["gather_tail_ns"] for _, d in docs if "coordinator" in d),
        default=0,
    )


def _harness_hits(
    phases: Sequence[PhaseRow],
    by_id: Mapping[str, RunRecord],
    raws: Mapping[str, Mapping[str, list[Any]]],
) -> list[_Hit]:
    """Return a `harness ceiling` hit for each of `phases` with the
    `HARNESS_CEILING` caveat, worst by its `_gather_tail`'s share of the wall,
    where `by_id` holds the phases' records and `raws` their raw docs."""
    hits = []
    for p in phases:
        for caveat in p.caveats:
            if caveat.startswith(HARNESS_CEILING):
                r = by_id[p.run_id]
                share = (
                    _gather_tail(_raw_docs(raws, r, _record_phase(r, p))) / p.wall_ns
                )
                at = f"{workload(p)} repeat {p.repeat}"
                why = caveat.removeprefix(f"{HARNESS_CEILING} ")
                hits.append(
                    _Hit("harness ceiling", p.target_label, at, share, f"{at}: {why}")
                )
    return hits


def _cleanup_caveats(docs: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the caveats of an `agent.session` cleanup phase whose ranks wrote
    the raw docs `docs`, summed over the ranks: `cleanup errors counted:
    <errors>`, as `fault_counts` words them, when the agents counted a storage
    error, and `left after cleanup: <n> files, <m> directories` when they left
    an entry. A doc without the keys of `cleanup_errors=count` adds nothing."""
    faults: Counter[str] = Counter()
    files = dirs = 0
    for doc in docs:
        faults.update(doc.get("cleanup_faults", {}).get("faults", {}))
        left = doc.get("cleanup_left", {})
        files += left.get("files", 0)
        dirs += left.get("dirs", 0)
    caveats = []
    if faults:
        caveats.append(f"cleanup errors counted: {fault_counts(faults)}")
    if files or dirs:
        file_word = "file" if files == 1 else "files"
        dir_word = "directory" if dirs == 1 else "directories"
        caveats.append(f"left after cleanup: {files} {file_word}, {dirs} {dir_word}")
    return caveats


def _allocation_gap(limits: Sequence[Mapping[str, Any] | None]) -> str | None:
    """Return why the ranks' `cpu` docs `limits`, None for a rank without one,
    do not prove one allocation for the whole phase, in the words of the
    phase's caveat: the `evidence.effective_cpus` reason, such as
    `effective_cpus not readable`, else the change `evidence.limits_changed`
    finds, else `cpu_policy <reason>` with the reason `evidence.policy_gap`
    gives, else, when `evidence.policy_cpus` gives no allocation for ranks
    that did not read every ancestor, what `_ancestor_caveat` gives, else,
    unless `evidence.policy_stable` holds, the gap of a rank's own record
    that `evidence.own_gap` gives, such as `evidence.MOVED` or
    `evidence.OWN_WRITTEN`, or `STABILITY_UNPROVED`. Before all
    of these, a rank on a layout that no collector reads gives the
    `_unread_layout` that names it, since readings never join its doc there.
    Return None when the allocation is proved. A rank reads its limits only
    at instants, so even a rank that read every limit, and equal readings
    around the phase, show agreement at those instants and not that no limit
    changed and reverted in between."""
    if layout := _unread_layout(limits):
        return layout
    if isinstance(effective := effective_cpus(limits), Unknown):
        return str(effective)
    if changed := limits_changed(limits):
        return changed
    if gap := policy_gap(limits):
        return f"cpu_policy {gap}"
    if own_cgroup_only(limits) and policy_cpus(limits) is None:
        return _ancestor_caveat(limits)
    if policy_stable(limits):
        return None
    return own_gap(limits) or STABILITY_UNPROVED


def _unread_layout(limits: Sequence[Mapping[str, Any] | None]) -> str | None:
    """Return the cgroup layout of the ranks' `cpu` docs `limits`, None for a
    rank without one, that no cpu_policy collector reads: `NO_CGROUP` when a
    rank's host has no cgroups, `cgroup_layout` `none`, else `V1_LAYOUT`
    when a rank's quota is a cgroup v1 limit, by its `quota_cgroup` `v1` or a
    `cgroup_layout` `v1`, else None. A hybrid host whose quota is a cgroup
    v2 limit is read like a cgroup v2 host."""
    known = [c for c in limits if c is not None]
    if any(c.get("cgroup_layout") == "none" for c in known):
        return NO_CGROUP
    if any("v1" in (c.get("quota_cgroup"), c.get("cgroup_layout")) for c in known):
        return V1_LAYOUT
    return None


def _ancestor_caveat(limits: Sequence[Mapping[str, Any] | None]) -> str:
    """Return the caveat of a phase whose ranks' `cpu` docs `limits` did not read
    every ancestor's `cpu.max`: `effective_cpus ancestor not read` when
    `evidence.ancestor_unread` holds, `effective_cpus at most <cpus> CPUs
    (HIDDEN_ALLOCATION)` with the bound `evidence.hidden_bound` gives, else
    `effective_cpus own cgroup only`, as for a doc without
    `cpu_max_ancestors`."""
    if ancestor_unread(limits):
        return "effective_cpus ancestor not read"
    bound = hidden_bound(limits)
    if bound is None:
        return "effective_cpus own cgroup only"
    return f"effective_cpus {_bound_text([bound])}"


def _side_fields(
    cell: CellRow,
    rows: Sequence[PhaseRow],
    by_id: Mapping[str, RunRecord],
    raws: Mapping[str, Mapping[str, list[Any]]],
) -> CellRow:
    """Return `cell` with the fields of docs/summary.md, `cells`, that its
    repeats' `rows` give from their records and raw docs: `_agent_fields` for an
    agent steady cell, with `_tool_classes` for `agent.tools`, `_replace_fields`
    for a `coord.replace` cell, `_poll_fields` for a board or new-name cell, and
    `cell` itself for any other."""
    if not rows:
        return cell
    repeats = []
    for row in sorted(rows, key=lambda row: row.repeat):
        r = by_id[row.run_id]
        p = _record_phase(r, row)
        repeats.append((r, p, _raw_docs(raws, r, p)))
    if cell.scenario in AGENT_SCENARIOS:
        fields = _agent_fields(repeats, raws)
        if cell.scenario == "agent.tools":
            fields["tool_classes"] = _tool_classes(repeats, raws)
        return cell.model_copy(update=fields)
    if cell.scenario == "coord.replace":
        return cell.model_copy(update=_replace_fields(repeats, raws))
    return cell.model_copy(update=_poll_fields(repeats, raws))


def _mode_fields(
    cell: CellRow,
    rows: Sequence[PhaseRow],
    by_id: Mapping[str, RunRecord],
    raws: Mapping[str, Mapping[str, list[Any]]] | None,
) -> CellRow:
    """Return `cell` with the fields of docs/summary.md, `cells`, that its
    repeats' `rows` give for a mode: from the phases' `revisit` blocks,
    `revisit_interval_s`, `revisit_late` summed over the repeats, and
    `revisit_bridge_ns`, their largest, with the records' `attr_timers`, and
    from the raw docs in `raws`, when every rank of every repeat has one with
    the key read, `index_entries` and `index_matched` of `workflow.git_clone`,
    the sums of the docs' `entries` and `matched`, or `herd_makespan_p50_ns`
    of `workflow.python_import`, the nearest-rank p50 over the ops of every
    repeat of each op's largest `op_ns` over the ranks."""
    repeats = [
        (by_id[row.run_id], _record_phase(by_id[row.run_id], row)) for row in rows
    ]
    fields: dict[str, Any] = {}
    if blocks := [p.revisit for _, p in repeats if p.revisit is not None]:
        bridges = [b.bridge_ns for b in blocks if b.bridge_ns is not None]
        fields["revisit_interval_s"] = blocks[0].interval_s
        fields["revisit_late"] = sum(b.late for b in blocks)
        fields["revisit_bridge_ns"] = max(bridges, default=None)
        fields["attr_timers"] = _attr_timers([r for r, _ in repeats])
    if cell.scenario == "workflow.git_clone" and (
        docs := _whole_docs(repeats, raws, "entries")
    ):
        fields["index_entries"] = sum(d["entries"] for ds in docs for d in ds)
        fields["index_matched"] = sum(d["matched"] for ds in docs for d in ds)
    if cell.scenario == "workflow.python_import" and (
        docs := _whole_docs(repeats, raws, "op_ns")
    ):
        spans = [max(op) for ds in docs for op in zip(*(d["op_ns"] for d in ds))]
        fields["herd_makespan_p50_ns"] = nearest_rank(sorted(spans), Fraction(1, 2))
    return cell.model_copy(update=fields)


def _whole_docs(
    repeats: Sequence[tuple[RunRecord, PhaseRecord]],
    raws: Mapping[str, Mapping[str, list[Any]]] | None,
    key: str,
) -> list[list[dict[str, Any]]]:
    """Return the raw docs in `raws` of each rank of each of `repeats`, or no
    list unless every rank of every repeat has a doc with `key`, so a missing
    count never reads as 0."""
    docs = [_raw_slots(raws or {}, r, p) for r, p in repeats]
    if all(ds and all(d and key in d for d in ds) for ds in docs):
        return docs
    return []


def _replace_fields(
    repeats: Sequence[_CellRepeat], raws: Mapping[str, Mapping[str, list[Any]]]
) -> dict[str, Any]:
    """Return the rename race fields of a `coord.replace` cell, every reader doc of
    every repeat pooled and writer docs left out: `replace_lookups`, the sum of the
    docs' `reads`, `replace_<kind>`, the sum of each of their `kinds`, and
    `replace_first_missing`, the first `missing` witness in repeat and then rank
    order, as `_witness_text` words it. Empty, so each field stays None, when a
    repeat misses a reader's doc, as `_missing_ranks` finds, since the missing
    reader may hold the misses, or when a reader's doc has no `kinds`, as under
    `unit=tree` or from a build before readers counted them. A doc without
    `role`, from such a build, is a reader's, since writers kept none."""
    if any(_missing_ranks(raws, r, p) for r, p, _ in repeats):
        return {}
    docs = [d for _, _, ds in repeats for _, d in ds if d.get("role") != "writer"]
    if any("kinds" not in d for d in docs):
        return {}
    fields: dict[str, Any] = {"replace_lookups": sum(d["reads"] for d in docs)}
    for kind in ("missing", "estale", "torn", "older"):
        fields[f"replace_{kind}"] = sum(d["kinds"][kind] for d in docs)
    first = [d["witnesses"]["missing"] for d in docs if "missing" in d["witnesses"]]
    if first:
        fields["replace_first_missing"] = _witness_text(first[0])
    return fields


def _witness_text(w: Mapping[str, Any]) -> str:
    """Return a `coord.replace` witness `w` as its `text`, then the versions its
    reader read of the file just before and after it, as `(version 41 -> 42)`, or,
    for a stat or open lookup, which reads no version, the inodes, as `(inode 77 ->
    79)`, `-` for a side with none, and neither when both sides have none."""
    for word, key in (("version", "version"), ("inode", "ino")):
        before, after = w.get(f"{key}_before"), w.get(f"{key}_after")
        if before is not None or after is not None:
            sides = ["-" if v is None else str(v) for v in (before, after)]
            return f"{w['text']} ({word} {sides[0]} -> {sides[1]})"
    return str(w["text"])


def _agent_fields(
    repeats: Sequence[_CellRepeat], raws: Mapping[str, Mapping[str, list[Any]]]
) -> dict[str, Any]:
    """Return the agent fields of a steady cell. `agents_per_node` is agents per rank
    times ranks per node. Node CPU busy and CPU pressure are means over the nodes'
    counters, pressure being `cpu_some_us` over `interval_ns`, and client RPCs
    per second is the mean over nodes of each node's `client` `rpc_ops` over
    `client_span`. The rest come from the raw docs of each repeat that has any:
    agent CPU per node over the phase's `wall_ns`, its share of the node's
    `node_facts` CPUs, and CPU ms per step, all means over nodes; voluntary
    switches per step; each rank's allowed CPUs and quota CPUs, the
    minimum of each over ranks, and `evidence.effective_cpus`, or the least
    of `evidence.policy_cpus` when it gives one, which is None for the cell
    unless every repeat gives it with every rank's raw file, as a floored
    percentile is, and `throttled_local_us` likewise; each step or turn
    part's ns over the repeat's steps, in ms; and the harness share, the
    turn parts' ns but the tools' over all of them. `slowest_agent_ratio` comes only from repeats where every rank's raw
    file lists every agent, and `cap_hit_repeats` is None unless every repeat
    does, because a missing rank may hold the slowest agent or one at the cap."""
    r0 = repeats[0][0]
    fields: dict[str, Any] = {
        "agents_per_node": r0.params.get("agents_per_rank", 1)
        * r0.ranks.ranks_per_node,
        "node_cpu_busy_pct": _aggregate(
            [
                _mean([c.cpu_busy_pct for c in p.node_counters or []])
                for _, p, _ in repeats
            ]
        ),
        "cpu_pressure_pct": _aggregate(
            [
                _mean([cpu_pressure(c) for c in p.node_counters or []])
                for _, p, _ in repeats
            ]
        ),
        "client_rpcs_per_s": _aggregate([_client_rpcs_per_s(p) for _, p, _ in repeats]),
    }
    read = [(r, p, docs) for r, p, docs in repeats if docs]
    if not read:
        return fields
    complete = [not _missing_ranks(raws, r, p) for r, p, _ in read]
    stats = [_agent_repeat(r, p, docs) for r, p, docs in read]
    fields["slowest_agent_ratio"] = _aggregate(
        [s["slowest_agent_ratio"] for s, whole in zip(stats, complete) if whole]
    )
    for key in (
        "agent_cpu_cores",
        "agent_cpu_pct",
        "agent_cpu_ms_per_step",
        "switches_per_step",
        "allowed_cpus",
        "quota_cpus",
    ):
        fields[key] = _aggregate([s[key] for s in stats])
    for key in ("step_part_ms", "turn_part_ms"):
        parts = [s[key] for s in stats if s[key] is not None]
        if parts:
            names = sorted({name for p in parts for name in p})
            fields[key] = {
                name: _aggregate([p.get(name) for p in parts]) for name in names
            }
    fields["harness_share"] = _aggregate([s["harness_share"] for s in stats])
    whole = len(read) == len(repeats) and all(complete)
    fields["cap_hit_repeats"] = (
        sum(_cap_hit(r, docs) for r, _, docs in read) if whole else None
    )
    for key in ("effective_cpus", "throttled_local_us"):
        values = [s[key] for s in stats]
        fields[key] = _whole(values) if whole else None
    return fields


def _tool_classes(
    repeats: Sequence[_CellRepeat], raws: Mapping[str, Mapping[str, list[Any]]]
) -> dict[str, ToolClass] | None:
    """Return each tool class of the planned mix, in `MIX_CLASSES` order, pooled
    over the raw docs of every rank of every repeat: its calls, its percent of
    the mix's planned calls and of the calls that ran, None when none ran,
    its turn latency p50 and p99 from the pooled `class_latency` histograms,
    each the upper bound of the bucket that holds its nearest rank and None
    under the floor of `PERCENTILE_FLOORS` or without histograms, and the CPU of
    its children over its summed turn latency. None unless every repeat has
    every rank's raw file listing every agent, since a missing rank may hold
    the slowest calls. `cdf` is the pooled histogram's `budget_cdf`, None
    without histograms."""
    if any(_missing_ranks(raws, r, p) for r, p, _ in repeats):
        return None
    docs = [d for _, _, found in repeats for _, d in found]
    calls: Counter[str] = Counter()
    cpu_us: Counter[str] = Counter()
    span_ns: Counter[str] = Counter()
    latency: dict[str, list[dict[int, int]]] = {}
    for d in docs:
        calls.update(d["class_calls"])
        for cls, used in d["class_cpu"].items():
            cpu_us[cls] += used["user_us"] + used["system_us"]
        for cls, histogram in d["class_latency"].items():
            latency.setdefault(cls, []).append(_bucket_counts(histogram))
        span_ns.update(d["class_span_ns"])
    planned, total = docs[0]["mix_planned"], calls.total()
    out: dict[str, ToolClass] = {}
    for cls in (c for c in MIX_CLASSES if c in planned):
        counts = pool_histograms(latency.get(cls, []))
        p50 = histogram_quantile(counts, PERCENTILE_FLOORS["p50"][0])
        p99 = histogram_quantile(counts, PERCENTILE_FLOORS["p99"][0])
        out[cls] = ToolClass(
            calls=calls[cls],
            planned_pct=planned[cls],
            achieved_pct=100 * calls[cls] / total if total else None,
            p50_ns=None if p50 is None else p50[1],
            p99_ns=None if p99 is None else p99[1],
            cpu_share=cpu_us[cls] * 1000 / span_ns[cls] if span_ns[cls] else None,
            cdf=budget_cdf(counts) or None,
        )
    return out


def _agent_repeat(r: RunRecord, p: PhaseRecord, docs: _Docs) -> dict[str, Any]:
    """Return one repeat's values of the `_agent_fields` that raw docs give."""
    steps = sum(_agent_ops(docs))
    cpu_us: dict[int, int] = {}
    switches = 0
    for node, d in docs:
        if "agent_cpu" in d:
            # A raw doc written before agents counted their children has no
            # child keys.
            us = sum(
                a["user_us"]
                + a["system_us"]
                + a.get("child_user_us", 0)
                + a.get("child_system_us", 0)
                for a in d["agent_cpu"]
            )
            cpu_us[node] = cpu_us.get(node, 0) + us
            switches += sum(a["voluntary_switches"] for a in d["agent_cpu"])
    cores = {node: us * 1000 / p.wall_ns for node, us in cpu_us.items()}
    cpus = {f.node: f.cpus for f in r.node_facts or [] if f.cpus}
    limits = [d["cpu"] for _, d in docs if d.get("cpu")]
    quotas = [q for c in limits if (q := quota_cpus(c.get("cpu_max"))) is not None]
    cpu_docs = [d.get("cpu") for _, d in docs]
    effective = effective_cpus(cpu_docs)
    if (known := policy_cpus(cpu_docs)) is not None:
        effective = min(known)
    parts = {key: _part_ns(docs, key) for key in ("step_part_ns", "turn_part_ns")}
    turn = parts["turn_part_ns"]
    return {
        "slowest_agent_ratio": _slowest_ratio(docs),
        "agent_cpu_cores": _mean(list(cores.values())),
        "agent_cpu_pct": _mean(
            [100 * c / cpus[n] for n, c in cores.items() if n in cpus]
        ),
        "agent_cpu_ms_per_step": sum(cpu_us.values()) / steps / 1000
        if cpu_us and steps
        else None,
        "switches_per_step": switches / steps if cpu_us and steps else None,
        "allowed_cpus": min((c["allowed_cpus"] for c in limits), default=None),
        "quota_cpus": min(quotas, default=None),
        "effective_cpus": None if isinstance(effective, Unknown) else effective,
        "throttled_local_us": _throttled_local([d for _, d in docs]),
        "step_part_ms": _per_step_ms(parts["step_part_ns"], steps),
        "turn_part_ms": _per_step_ms(turn, steps),
        "harness_share": None
        if turn is None or not steps
        else 1 - turn["tools"] / sum(turn.values()),
    }


def _part_ns(docs: _Docs, key: str) -> dict[str, int] | None:
    """Return each part's `ns` of the parts that the raw docs `docs` hold under
    `key`, summed over the docs, or None when no doc has `key`."""
    parts: dict[str, int] | None = None
    for _, d in docs:
        if key in d:
            parts = parts or {}
            for name, part in d[key].items():
                parts[name] = parts.get(name, 0) + part["ns"]
    return parts


def _per_step_ms(parts: dict[str, int] | None, steps: int) -> dict[str, float] | None:
    """Return each part's ns of `parts` over `steps`, in ms, or None without
    parts or steps."""
    if parts is None or not steps:
        return None
    return {name: ns / steps / 10**6 for name, ns in parts.items()}


def _client_rpcs_per_s(p: PhaseRecord) -> float | None:
    """Return the mean over nodes of the node's RPCs per second, each `client`
    entry's `rpc_ops` over its `client_span`, or None when no node counted
    RPCs, as on a local target or Lustre."""
    rates: dict[int, float] = {}
    for c in p.client or []:
        if c.rpc_ops is not None and (span := client_span(c, p.node_counters)):
            rates[c.node] = rates.get(c.node, 0) + c.rpc_ops * 10**9 / span
    return _mean(list(rates.values()))


def client_span(
    c: ClientCounters, node_counters: Sequence[NodeCounters] | None
) -> int | None:
    """Return the time between the two client readings that counted entry `c`:
    its `interval_ns`, else, in a record written before PRISM recorded it, the
    `interval_ns` of its node's entry of `node_counters`, which the runner reads
    just after each client reading, so the two windows span about the same
    time, else None."""
    if c.interval_ns:
        return c.interval_ns
    return next(
        (
            n.interval_ns
            for n in node_counters or []
            if n.node == c.node and n.interval_ns
        ),
        None,
    )


def _throttled_local(docs: Sequence[Mapping[str, Any]]) -> int | None:
    """Return the most `throttled_local_us` of the raw docs `docs`, or None when
    one has none, which an unread `cpu.stat.local` or a doc of an older build
    gives."""
    found = [d.get("cpu", {}).get("throttled_local_us") for d in docs]
    return None if not found or None in found else max(found)


def _slowest_ratio(docs: _Docs) -> float | None:
    """Return the fewest steps of any agent of the docs over the lower median, or
    None with fewer than `MIN_FAIR_AGENTS` agents, where the ratio is 1 by
    construction."""
    ops = _agent_ops(docs)
    median = statistics.median_low(ops) if len(ops) >= MIN_FAIR_AGENTS else 0
    return min(ops) / median if median else None


def _busy(docs: _Docs, wall_ns: int) -> tuple[float | None, float | None, int] | None:
    """Return the busy rate, the progress ratio, and the idle agents of the raw
    docs of a steady phase of wall `wall_ns`, or None when a doc's
    `agent_think_ns` is missing, does not list every agent of its
    `agent_ops`, or holds a pause of the whole wall, so the pauses are not
    recorded. An agent's busy time is the wall less its planned pauses, and
    its progress its steps over its busy time. An agent is idle when it ran no
    step and paused, so its first pause outlasted the phase, and active
    otherwise. The busy rate is the active agents' summed progress times every
    agent over the active ones, so an idle agent leaves the rate per agent as
    it was, and None when no agent is active. The progress ratio is the least
    progress over the lower median, None with fewer than `MIN_FAIR_AGENTS`
    active agents, as `_slowest_ratio` is. Both are taken in exact fractions,
    so without pauses they equal `ops_per_s` and `_slowest_ratio`."""
    agents: list[tuple[int, int]] = []
    for _, d in docs:
        ops, think = d.get("agent_ops", []), d.get("agent_think_ns")
        if think is None or len(think) != len(ops) or any(z >= wall_ns for z in think):
            return None
        agents += zip(ops, think, strict=True)
    active = [Fraction(s * 10**9, wall_ns - z) for s, z in agents if s or not z]
    if not active:
        return None, None, len(agents)
    rate = float(sum(active) * len(agents) / len(active))
    median = statistics.median_low(active) if len(active) >= MIN_FAIR_AGENTS else 0
    progress = float(min(active) / median) if median else None
    return rate, progress, len(agents) - len(active)


def _resolution(docs: _Docs) -> float | None:
    """Return one step over the lower median of the agents' steps of the docs."""
    ops = _agent_ops(docs)
    median = statistics.median_low(ops) if ops else 0
    return 1 / median if median else None


def _cap_hit(r: RunRecord, docs: _Docs) -> bool:
    """Whether an agent of the docs ran `iterations` steps, the most that one
    episode's steady phase plans for it."""
    cap = r.params["iterations"]
    return any(n >= cap for n in _agent_ops(docs))


def _agent_ops(docs: _Docs) -> list[int]:
    return [n for _, d in docs for n in d.get("agent_ops", [])]


def cpu_pressure(c: NodeCounters) -> float | None:
    """Return the percent of `interval_ns` in which some runnable task of the node
    waited for a CPU, `cpu_some_us` over `interval_ns`, None without either.
    Raises nothing."""
    if c.cpu_some_us is None or not c.interval_ns:
        return None
    return c.cpu_some_us * 100_000 / c.interval_ns


def _mean(values: Sequence[float | None]) -> float | None:
    found = [v for v in values if v is not None]
    return sum(found) / len(found) if found else None


_POLL_COUNTS = (
    "polls",
    "first_try_stale",
    "stale_tries",
    "timeouts",
    "estale",
    "tries",
    "gate_opens",
    "lost_wakeups",
    "mtime_equal_timeouts",
    "gone_by_estale",
    "unprimed",
)
_DELAY_RANKS = {
    "p50": Fraction(1, 2),
    "p90": Fraction(9, 10),
    "p99": Fraction(99, 100),
    "max": Fraction(1),
}
_POLL_RANKS = {"p50": Fraction(1, 2), "p99": Fraction(99, 100), "max": Fraction(1)}
_POLL_HISTOGRAMS = ("delay_lower", "width", "try", "missed_by", "cadence_wait")
"""The raw histograms ranked over their own samples, each its cell fields' prefix:
the seen polls, and for `cadence_wait` every poll that a read decided."""
_LOWER_BOUNDS = frozenset({"delay_lower"})
"""The histograms of `_POLL_HISTOGRAMS` that bound a delay from below, whose
values read the floor of their bucket so they never exceed it."""
_DELAY_QUANTILES = ("p50", "p99", "max")
"""The delay ranks of `_DELAY_RANKS` that a cell also gives per repeat, and the
delay quantiles of a `SegmentOutcome`, in the order `delay_repeat_censored` and
`delay_censored` name them."""
ATTR_TIMER_KEYS = (
    "acdirmax",
    "acdirmin",
    "acregmax",
    "acregmin",
    "actimeo",
    "lookupcache",
    "noac",
)
"""The nfs(5) options that set how long a client caches attributes and lookups,
which a cell reports as `attr_timers`."""


def _poll_fields(
    repeats: Sequence[_CellRepeat], raws: Mapping[str, Mapping[str, list[Any]]]
) -> dict[str, Any]:
    """Return the poll fields of a board or new-name cell, every reader rank's
    docs of every repeat pooled. When a repeat misses a reader's doc, as
    `_missing_ranks` finds, only `delegreturns` and `witnesses` are given, since
    the missing reader may hold the timeouts or the slowest polls. Each count is
    the docs' sum and each histogram the sum of their counts, None when a doc
    lacks the key. The delay ranks all polls with the timeouts last, as
    `_censored_delays` does, over the pooled docs and per repeat in
    `_repeat_delays`, `delay_cdf` is the pooled `budget_cdf`, the lower bound,
    width, try time, and `missed_by` rank the seen polls only, and
    `cadence_wait` every poll that a read decided. Each value of the lower
    bound is the smallest ns of the bucket that holds the rank, and every other
    value the largest, as a record's histogram percentiles report it.
    `delegreturns` comes from the phases' node counters,
    by node, with or without docs. `reader_nodes` counts the nodes of the docs
    that hold polls or tries, so a writer's empty doc, a race reader that had no
    board to read, and a race doc of a build before `tries` add no node, and
    `delay_pooling` says whether two readers of one repeat ran on one node, and
    so shared one client cache, where a `coord.visibility` doc with `pollers`
    holds that many readers. `attr_timers` reads the records' node facts, not
    the docs."""
    fields: dict[str, Any] = {"delegreturns": _delegreturns(repeats)}
    docs = [d for _, _, ds in repeats for _, d in ds]
    if not docs:
        return fields
    if any("witness" in d for d in docs):
        witnesses: dict[str, dict[str, str]] = {}
        for d in docs:
            for check, first in d.get("witness", {}).items():
                witnesses.setdefault(check, dict(first))
        fields["witnesses"] = witnesses
    if any(_missing_ranks(raws, r, p) for r, p, _ in repeats):
        return fields
    fields["attr_timers"] = _attr_timers([r for r, _, _ in repeats])
    for key in _POLL_COUNTS:
        if all(key in d for d in docs):
            fields[key] = sum(d[key] for d in docs)
    if all("faults" in d for d in docs):
        faults: Counter[str] = Counter()
        for d in docs:
            faults.update(d["faults"])
        fields["faults"] = dict(sorted(faults.items()))
    readers = [
        (i, node)
        for i, (_, _, ds) in enumerate(repeats)
        for node, d in ds
        if d.get("polls") or d.get("tries")
        for _ in range(d.get("pollers", 1))
    ]
    fields["reader_nodes"] = len({node for _, node in readers})
    if readers:
        shared = len(set(readers)) < len(readers)
        fields["delay_pooling"] = (
            "pooled and correlated" if shared else "one reader per node"
        )
    if all("delay_upper" in d for d in docs) and "polls" in fields:
        upper = pool_histograms(_bucket_counts(d["delay_upper"]) for d in docs)
        fields |= _censored_delays(upper, fields["polls"])
        fields |= _repeat_delays(repeats)
        fields["delay_cdf"] = budget_cdf(upper)
    for key in _POLL_HISTOGRAMS:
        if all(key in d for d in docs):
            counts = pool_histograms(_bucket_counts(d[key]) for d in docs)
            edge = 0 if key in _LOWER_BOUNDS else 1
            for name, p in _POLL_RANKS.items():
                bounds = histogram_quantile(counts, p)
                fields[f"{key}_{name}_ns"] = None if bounds is None else bounds[edge]
    return fields


def _censored_delays(counts: Mapping[int, int], polls: int) -> dict[str, Any]:
    """Return `delay_<p>_ns` for each rank of `_DELAY_RANKS` over `polls`, which
    holds the seen polls that `counts` counts and the timed-out polls ranked
    after them, and `delay_censored`, the names whose rank falls among the
    timeouts, whose values are None. A rank that too few polls give is None and
    not censored."""
    values, censored = censored_quantiles(counts, polls, _DELAY_RANKS)
    return {"delay_censored": censored} | {
        f"delay_{name}_ns": value for name, value in values.items()
    }


def _repeat_delays(repeats: Sequence[_CellRepeat]) -> dict[str, Any]:
    """Return `delay_repeat_<p>_ns` for each name of `_DELAY_QUANTILES`, each
    repeat's `_censored_delays` over its own docs aggregated over the repeats
    that give a value, and `delay_repeat_censored`, the names censored in any
    repeat."""
    per_repeat = []
    for _, _, ds in repeats:
        upper = pool_histograms(_bucket_counts(d["delay_upper"]) for _, d in ds)
        per_repeat.append(_censored_delays(upper, sum(d["polls"] for _, d in ds)))
    censored = {name for f in per_repeat for name in f["delay_censored"]}
    fields: dict[str, Any] = {
        "delay_repeat_censored": [n for n in _DELAY_QUANTILES if n in censored]
    }
    for name in _DELAY_QUANTILES:
        values = [f[f"delay_{name}_ns"] for f in per_repeat]
        fields[f"delay_repeat_{name}_ns"] = _aggregate(values)
    return fields


def _attr_timers(records: Sequence[RunRecord]) -> dict[str, str] | None:
    """Return the `ATTR_TIMER_KEYS` options of the first node's mount of the
    target in `effective_options`, None when a record lacks them or two records
    hold different ones."""
    found = []
    for r in records:
        mounts = r.node_facts[0].mounts if r.node_facts else []
        options = mounts[0].effective_options if mounts and mounts[0] else None
        if options is None:
            return None
        found.append({k: options[k] for k in ATTR_TIMER_KEYS if k in options})
    return found[0] if all(f == found[0] for f in found) else None


def _bucket_counts(histogram: Mapping[str, Any]) -> dict[int, int]:
    """Return a raw `log2-linear-32` histogram's counts by integer bucket, as JSON
    keys them by text."""
    return {int(b): n for b, n in histogram["counts"].items()}


def _delegreturns(repeats: Sequence[_CellRepeat]) -> dict[str, Aggregate] | None:
    """Return each node's `delegreturns` over the repeats, keyed by node index as
    text, leaving out a node with no value, or None when no node has one."""
    values: dict[int, list[float | None]] = {}
    for _, p, _ in repeats:
        for c in p.node_counters or []:
            values.setdefault(c.node, []).append(c.delegreturns)
    found = {str(n): _aggregate(v) for n, v in sorted(values.items())}
    kept = {n: a for n, a in found.items() if a is not None}
    return kept or None


def _agent_scaling(
    cells: Sequence[CellRow],
    groups: Mapping[tuple[Any, ...], Sequence[PhaseRow]],
    by_id: Mapping[str, RunRecord],
    run_of: Mapping[str, str],
    planned: Sequence[PlannedJob],
    raws: Mapping[str, Mapping[str, list[Any]]],
    unkept: Sequence[tuple[RunRecord, dict[str, Any]]],
    lost: Sequence[PlannedJob],
) -> list[AgentScalingRow]:
    """Return one row per sweep of the selected records of an agent scenario,
    judged by `judge_scaling`, sorted by target label, sweep, and level 1 cell.
    An `agents` sweep holds the 1-rank 1-node records that share every key but
    `agents_per_rank`, its level, and a `nodes` sweep the records with one rank
    per node that share every key but the rank and node counts, the node count
    being its level, as `_sweep_key` keys them. An `ok` record gives its steady
    cell's repeats, and a selected record in `unkept`, failed or skipped, adds
    a repeat that does not count, so a level whose repeats all failed is
    `hollow` and the scan stops there. So does each JobSpec of `lost`, the
    planned agent repeats with no selected record, as a job ended by a time
    limit or a lost rank leaves, in each sweep of a record of another
    JobSpec of its plan job and target that differs only in what the sweep
    varies, at its `agents_per_rank` or rank count. `scaling_confounds` stops
    the scan before a level whose CPU allocation differs from level 1's or is
    unknown, at level 1 whose client facts differ between its repeats or are
    unknown, or, above level 1, whose records differ from level 1's as
    `evaluate.confounds` compares them, and `scaling_scope` names the
    allocation the frontier holds for. A sweep whose records' params give
    think time, which all its levels share, is judged on busy time, any other
    on the literal basis. A sweep needs level 1 and another level.
    `planned` and `run_of` key the records as in `_runs`."""
    Key = tuple[Literal["agents", "nodes"], str, str]
    found: dict[Key, dict[int, list[ScalingRepeat]]] = {}
    names: dict[Key, dict[int, str]] = {}
    labels: dict[Key, tuple[str, str | None]] = {}
    exports = not planned
    by_job = {p.spec.job_id: p for p in planned}
    links: dict[str, set[Key]] = {}
    bases: dict[Key, ScalingBasis] = {}
    scenarios: dict[Key, str] = {}

    def place(
        r: RunRecord,
        cell: str,
        label: str,
        repeats: list[ScalingRepeat],
        phases: Sequence[str],
    ) -> None:
        run = run_of.get(r.run_id)
        keys: list[tuple[Key, int]] = []
        for phase in phases:
            if r.ranks.world_size == r.ranks.num_nodes == 1:
                keys.append(
                    (
                        ("agents", _sweep_key(r, "agents", run, exports), phase),
                        r.params.get("agents_per_rank", 1),
                    )
                )
            if r.ranks.world_size == r.ranks.num_nodes:
                keys.append(
                    (
                        ("nodes", _sweep_key(r, "nodes", run, exports), phase),
                        r.ranks.num_nodes,
                    )
                )
        for key, level in keys:
            found.setdefault(key, {}).setdefault(level, []).extend(repeats)
            names.setdefault(key, {}).setdefault(level, cell)
            labels.setdefault(key, (label, run))
            bases.setdefault(key, "think" if _pauses(r) else "literal")
            scenarios.setdefault(key, r.scenario)
            if (job := by_job.get(r.job_id or "")) is not None:
                links.setdefault(_planned_sweep(job, key[0], run), set()).add(key)

    kept: dict[tuple[str, str], tuple[CellRow, list[RunRecord]]] = {}
    for c in cells:
        rows = groups.get(group_key(c), [])
        if c.scenario not in AGENT_SCENARIOS or not rows:
            continue
        repeats = [
            _scaling_repeat(row, by_id[row.run_id], raws)._replace(
                defect=bool(c.defects), unsettled=c.unsettled is not None
            )
            for row in rows
        ]
        place(by_id[rows[0].run_id], c.cell, c.target_label, repeats, [c.phase])
        kept[c.cell, c.phase] = (c, [by_id[row.run_id] for row in rows])
    for r, keys in unkept:
        if r.scenario in AGENT_SCENARIOS:
            place(
                r,
                keys["cell"],
                keys["target_label"],
                [ScalingRepeat(0.0, None, None, False)],
                _steady_phases(r),
            )
    unrecorded = ScalingRepeat(0.0, None, None, False, recorded=False)
    runs: set[str | None] = {*run_of.values()} or {None}
    for job in lost:
        if job.spec.scenario not in AGENT_SCENARIOS:
            continue
        axes: list[tuple[Literal["agents", "nodes"], int]] = [
            ("agents", job.spec.params.get("agents_per_rank", 1)),
            ("nodes", job.spec.ranks),
        ]
        for sweep, level in axes:
            for run in runs:
                for key in links.get(_planned_sweep(job, sweep, run), ()):
                    found[key].setdefault(level, []).append(unrecorded)
    out = []
    for key, levels in found.items():
        if 1 not in levels or len(levels) < 2:
            continue
        sweep, basis = key[0], bases[key]
        result = judge_scaling(
            levels,
            "agents/node" if sweep == "agents" else "nodes",
            scaling_confounds(levels, basis, key[2], raws),
            scaling_scope(levels, basis),
            basis,
        )
        target_label, run_name = labels[key]
        cell_1 = names[key].get(1)
        level_1 = None if cell_1 is None else kept.get((cell_1, key[2]))
        out.append(
            AgentScalingRow(
                **{
                    **dict(result),
                    "levels": [
                        lvl.model_copy(update={"cell": names[key].get(lvl.level)})
                        for lvl in result.levels
                    ],
                },
                scenario=scenarios[key],
                target_label=target_label,
                run_name=run_name,
                sweep=sweep,
                phase=key[2],
                held=None if level_1 is None else _held_line(*level_1),
            )
        )
    return sorted(
        out,
        key=lambda a: (a.target_label, a.sweep, a.levels[0].cell or "", a.phase),
    )


_SHORT_WORDS = (
    "num_files",
    "total_bytes",
    "tree_profile",
    "share",
    "peer_reads",
    "mix",
    "harness",
)
"""The params of `_session_words` and `_tools_words` whose words a short held
line keeps."""


def _held_line(c: CellRow, records: Sequence[RunRecord]) -> HeldLine:
    """Return what the agent cell `c`, whose repeats are `records`, held fixed.
    The step is `AGENT_STEP_MODEL` and the workload words are `_session_words`
    of the params for `agent.session`, and `agent.tools turn` and
    `_tools_words` for `agent.tools`. The think time is worded by `think_words`.
    `effective_cpus` is `unknown: <reason>` with the reason of the first
    `effective_cpus` caveat of `c`, which for `own cgroup only` adds the
    allowed CPUs, else the cell's effective CPUs. Either is `56`, or `56 to 112`
    over its repeats. With neither it is `unknown: not recorded`. The mount is
    the target's type and its options but the `SERVER_ADDRESS_KEYS`, then the
    `ATTR_TIMER_KEYS` of the first node's `effective_options`, the client the
    CPU model, CPU count, and kernel of the one node that level 1 runs on, and
    the build the scenario version and the PRISM version, source digest, and
    bundle digest. Each of these three is the same for every record, or says
    that it differs."""
    r = records[0]
    defaults = (
        load_scenario(r.scenario).Params.model_construct().model_dump(mode="json")
    )
    params = defaults | r.params
    if r.scenario == "agent.tools":
        step, words = "agent.tools turn", _tools_words(params, defaults)
    else:
        step, words = AGENT_STEP_MODEL, _session_words(params, defaults)
    cpus = _held_cpus(c)
    think = think_words(r.scenario, params)
    placement = f"{r.ranks.ranks_per_node} rank/node"
    mount = _one([_held_mount(x) for x in records], "options differ")
    client = _one([_held_client(x) for x in records], "facts differ")
    build = _one([_held_build(x) for x in records], "builds differ")
    short = [w for k, w in words.items() if k in _SHORT_WORDS]
    return HeldLine(
        step=step,
        think=think,
        workload=list(words.values()),
        placement=placement,
        effective_cpus=cpus,
        mount=mount,
        client=client,
        build=build,
        short="held: "
        + " · ".join([step, think, *short, placement, f"effective CPUs {cpus}"]),
        text="held: "
        + " · ".join(
            [
                step,
                think,
                *words.values(),
                placement,
                f"effective CPUs {cpus}",
                f"mount {mount}",
                f"client {client}",
                build,
            ]
        ),
    )


def _pauses(r: RunRecord) -> bool:
    """Return whether the params of `r` pause between steps, with its
    scenario's defaults for the params it lacks, as `has_think` reads them."""
    defaults = (
        load_scenario(r.scenario).Params.model_construct().model_dump(mode="json")
    )
    return has_think(r.scenario, defaults | r.params)


def _session_words(
    params: Mapping[str, Any], defaults: Mapping[str, Any]
) -> dict[str, str]:
    """Return the held line's words of the `agent.session` `params` by param:
    the workload's shape, with the tree's files, size, and directories or its
    tree profile and content, then the `_changed_words` of the other params."""
    n, per_dir = params["num_files"], params["files_per_dir"]
    secs, pick = params["duration_s"], params["search"] == "pick"
    if params["tree_profile"] == "flat":
        words = {
            "num_files": f"{n:,} files",
            "total_bytes": format_exact_size(params["total_bytes"]),
            "files_per_dir": "1 directory"
            if per_dir >= n
            else f"{math.ceil(n / per_dir):,} directories of {per_dir:,}",
        }
    else:
        words = {"tree_profile": f"tree {params['tree_profile']} {params['content']}"}
    words |= {
        "share": params["share"],
        "start_method": f"{params['start_method']} start",
        "search": f"search pick {params['search_files']}" if pick else "search scan",
        "edit_files": f"edit {params['edit_files']}",
        "note_size": f"note {format_exact_size(params['note_size'])}",
        "peer_reads": f"peer reads {params['peer_reads']}",
        "duration_s": "no time limit" if secs is None else f"{secs:g} s",
    }
    return words | _changed_words(params, defaults, {*words, "content", "search_files"})


def _tools_words(
    params: Mapping[str, Any], defaults: Mapping[str, Any]
) -> dict[str, str]:
    """Return the held line's words of the `agent.tools` `params` by param: its
    mix, repo profile, edit mode, and time limit, under `harness=home` each param
    of the harness home, then the `_changed_words` of the other params."""
    secs = params["duration_s"]
    words = {
        "mix": f"mix {params['mix']}",
        "tree_profile": f"repo {params['tree_profile']}",
        "edit_mode": f"edit {params['edit_mode']}",
        "duration_s": "no time limit" if secs is None else f"{secs:g} s",
    }
    if params["harness"] == "home":
        every, home = params["state_every"], params["home_target"]
        words |= {
            "harness": "harness home",
            "records_per_call": f"{params['records_per_call']} records/call",
            "db": f"db {params['db']}",
            "state_every": f"state every {every}" if every else "no state",
            "hooks_per_call": f"{params['hooks_per_call']} hooks/call",
            "home_target": f"home on {home or 'target'}",
        }
    return words | _changed_words(params, defaults, words)


def _changed_words(
    params: Mapping[str, Any], defaults: Mapping[str, Any], worded: Collection[str]
) -> dict[str, str]:
    """Return `<param>=<value>` by param for each param of `params` outside
    `worded` whose value differs from `defaults`. The think params are left
    out, since the think words give them, `iterations`, which only caps the
    work, since a repeat whose agent reaches it does not count, and `seed`,
    which picks the draws of the same workload."""
    left_out = {*worded, *THINK_PARAMS, "iterations", "seed"}
    return {
        k: f"{k}={param_text(v)}"
        for k, v in params.items()
        if k not in left_out and v != defaults.get(k)
    }


def _held_cpus(c: CellRow) -> str:
    for caveat in c.caveats:
        if caveat.startswith("effective_cpus "):
            why = caveat.removeprefix("effective_cpus ")
            if why == "own cgroup only":
                assert c.allowed_cpus is not None
                why += f" (allowed {_cpu_span(c.allowed_cpus)})"
            return f"unknown: {why}"
    if c.effective_cpus is None:
        return "unknown: not recorded"
    return _cpu_span(c.effective_cpus)


def _cpu_span(a: Aggregate) -> str:
    """Return the CPU counts of `a` as `56`, or `56 to 112` when they differ."""
    return f"{a.min:g}" if a.min == a.max else f"{a.min:g} to {a.max:g}"


def _held_mount(r: RunRecord) -> str:
    options = ",".join(
        k if v == "" else f"{k}={v}"
        for k, v in sorted(r.target.mount_options.items())
        if k not in SERVER_ADDRESS_KEYS
    )
    timers = _attr_timers([r])
    if timers:
        options += "; " + ",".join(f"{k}={v}" for k, v in timers.items())
    return f"{r.target.fs_type} {options}"


def _held_client(r: RunRecord) -> str:
    f = r.node_facts[0] if r.node_facts else None
    if f is None or None in (f.cpu_model, f.cpus, f.kernel):
        return "not recorded"
    return f"{f.cpu_model}, {f.cpus} CPUs, kernel {f.kernel}"


def _held_build(r: RunRecord) -> str:
    version = "" if r.scenario_version is None else f" v{r.scenario_version}"
    t = r.tool
    words = ["prism", t.version, t.source_digest, t.bundle_digest]
    prism = " ".join(filter(None, words))
    return f"{r.scenario}{version}, {prism}"


def _one(words: Sequence[str], differ: str) -> str:
    """Return the one text that `words` hold, or `differ` when they hold two."""
    return words[0] if len(set(words)) == 1 else differ


def _steady_phases(r: RunRecord) -> list[str]:
    """Return the steady phases that the params of the agent record `r` run,
    one per episode, as the scenario names them: `steady`, or `steady-<k>` for
    each episode k with `episodes` above 1."""
    episodes = r.params.get("episodes", 1)
    if episodes == 1:
        return ["steady"]
    return [f"steady-{k}" for k in range(episodes)]


RAW_INCOMPLETE = "raw side files incomplete"
"""Why a cell's repeats do not all count for `judge_scaling`: some repeat lacks
a rank's raw file or an agent in it."""
CAP_HIT = "agent at iteration cap"
"""Why a cell's repeats do not all count for `judge_scaling`: in some repeat an
agent ran `iterations` steps, so the phase ran out of work."""
THINK_UNRECORDED = "agent think not recorded"
"""Why the repeats of a cell with think time do not count on busy time: its
raw docs do not give each agent's pauses, as `_busy` reads them."""
HARNESS_CEILING = "harness ceiling:"
"""The start of the caveat of an `agent.session` steady phase whose numbers PRISM's
own harness, not only the storage, shaped."""
SOLID_REPEATS = 3
"""The fewest repeats of a point that gives a peak or a knee (`hollow_reasons`).
With fewer, the min to max cannot show how far the point moves between runs, so
a fall between two points may be noise."""
FEW_REPEATS = f"under {SOLID_REPEATS} repeats"
"""The reason `hollow_reasons` gives for a point with under `SOLID_REPEATS`
repeats."""
HOLLOW_CAVEATS = frozenset(
    {"degraded timing", "work exhausted", RAW_INCOMPLETE, CAP_HIT, THINK_UNRECORDED}
)
"""The caveats that make a point hollow in `hollow_reasons`. `evaluate` can
reject a rate for the first two, the next two are the `scaling_gap` of an agent
cell, the repeats that `judge_scaling` would not count, and `THINK_UNRECORDED`
marks repeats that do not count on busy time. No
other phase or raw-file caveat makes a point hollow. `evaluate` never rejects a
rate for `imbalanced`, `rate missed`, or `copy not offloaded`
(`phase_caveats`), no criterion reads a raw file's caveat, such as `no raw side
file`, and only an NFS client reports `busy client`."""


def scaling_gap(c: CellRow) -> str | None:
    """Return why some repeat of `c` does not count for `judge_scaling`, as
    `_scaling_repeat` decides it, or None when each does or `c` is not an
    agent raw-phase cell: `RAW_INCOMPLETE` when `cap_hit_repeats` is
    None, which some repeat without every rank's raw file listing every agent
    gives, else `CAP_HIT` when some repeat hit the cap. Raises nothing."""
    if c.scenario not in AGENT_SCENARIOS or not raw_phase(c.scenario, c.phase):
        return None
    if c.cap_hit_repeats is None:
        return RAW_INCOMPLETE
    return CAP_HIT if c.cap_hit_repeats else None


def hollow_why(lvl: ScalingLevel) -> str:
    """Return why the hollow level `lvl` of a sweep is hollow: `<n> of <m>
    repeats count` under `MIN_CLEAR_REPEATS`, else, on busy time, `<n> steps
    pooled` when its pool has no p99, else `no reference`, since only a hollow
    level 1 makes a level with enough counted repeats hollow otherwise, then
    its `_dropped` repeats. Raises nothing."""
    if lvl.ok_repeats < MIN_CLEAR_REPEATS:
        return _counted_text(lvl)
    if lvl.pooled_steps is not None and lvl.pooled_p99_ns is None:
        return f"{lvl.pooled_steps} steps pooled{_dropped(lvl)}"
    return f"no reference{_dropped(lvl)}"


def sweep_hollow(rows: Sequence[AgentScalingRow], c: CellRow) -> list[str] | None:
    """Return why the cell `c` is hollow or confounded as a level of the sweeps
    of `rows`, which `hollow_reasons` gives after the cell's `defects`, or None
    when `c` is no level of them. `c` is a level when it is the `all` raw phase of
    its scenario (`raw_phase`), the phase `judge_scaling` judges, and a level
    of some row of that phase names its cell. The reasons are the `hollow_why` of each level
    that is hollow and `confounded: <confound>` of each that is confounded,
    each once, so an empty list is a level that is neither. A level's repeats with
    degraded timing or work exhausted do not count, so they make it hollow
    only when fewer than `MIN_CLEAR_REPEATS` others count. A busy client never
    makes it hollow, since its repeats count.
    Raises nothing."""
    if not raw_phase(c.scenario, c.phase) or c.direction != "all":
        return None
    judged = [
        lvl
        for a in rows
        if a.phase == c.phase
        for lvl in a.levels
        if lvl.cell == c.cell
    ]
    if not judged:
        return None
    return _level_reasons(("", lvl) for lvl in judged)


def level_why(lvl: ScalingLevel) -> str | None:
    """Return why the sweep level `lvl` is hollow or confounded, its
    `hollow_why` when it is hollow, else `confounded: <confound>` when it is
    confounded, or None for a level that is neither, which `solid_level` still
    leaves out when a counted repeat failed one of `DEFECT_TESTS`. Raises
    nothing."""
    if lvl.verdict == "hollow":
        return hollow_why(lvl)
    return None if lvl.confound is None else f"confounded: {lvl.confound}"


def _level_reasons(levels: Iterable[tuple[str, ScalingLevel]]) -> list[str]:
    """Return, each once, the `level_why` of each level of `levels` that has one,
    a hollow level's after its prefix."""
    return list(
        dict.fromkeys(
            f"{prefix}{why}" if lvl.verdict == "hollow" else why
            for prefix, lvl in levels
            if (why := level_why(lvl)) is not None
        )
    )


def solid_level(lvl: ScalingLevel) -> bool:
    """Whether the sweep level `lvl` is neither hollow nor confounded and no
    counted repeat of it failed one of `DEFECT_TESTS`, the levels that give a
    peak, a knee, or an observation, since a level whose cell kept a defect
    measured storage that broke a promise or read back wrong. Raises
    nothing."""
    return (
        lvl.verdict != "hollow"
        and lvl.confound is None
        and not any(t in DEFECT_TESTS for t in lvl.failed_tests)
    )


UNJUDGED = "no sweep judgment"
"""Why a point of an `agent.session` or `agent.tools` phase gives no peak or knee when no
`agent_scaling` sweep judges its record and its ranks or nodes line holds
another point: no rule then compares its CPU allocation and client with those
of the other points of its line, as a sweep needs level 1, another level, and
one rank per node, or 1 rank on 1 node for an `agents` sweep. A lone point
makes no scaling call, and points at one rank and node count, which differ in
params only, make none either, so they need no such rule."""


def _on_line(c: CellRow, cells: Sequence[CellRow]) -> bool:
    """Whether another `all` cell of `cells` has the scenario, phase, role,
    pass, and target label of `c` and another rank or node count, so that a
    view can draw `c` as one point of a ranks or nodes line."""
    return any(
        o.direction == "all"
        and (o.scenario, o.phase, o.role, o.pass_, o.target_label)
        == (c.scenario, c.phase, c.role, c.pass_, c.target_label)
        and (o.world_size, o.num_nodes) != (c.world_size, c.num_nodes)
        for o in cells
    )


def part_confounds(
    rows: Sequence[AgentScalingRow], c: CellRow, cells: Sequence[CellRow]
) -> list[str]:
    """Return, for the `all` cell `c` of an agent phase that is no
    level of the sweeps of `rows` (`sweep_hollow`), why the level of its
    records is hollow or confounded, or that no level judges it, else an empty
    list. For another phase,
    such as `startup` or an `op-<class>` probe, that is each level of them
    that names its cell, `confounded: <confound>` when it is confounded and
    `<phase> hollow: <why>` with the sweep's phase and `hollow_why` when it
    is hollow, each once. The phases of one record ran with the same
    allocation and client, so a point whose record's level compares no
    allocation with level 1, or counts too few repeats to judge, compares
    none either. `UNJUDGED` when no level names its cell, as for a raw phase
    of a record that no sweep holds, and `_on_line` holds over `cells`, the
    summary's cells. Every view draws such a point hollow with the reasons.
    Raises nothing."""
    if c.scenario not in AGENT_SCENARIOS or c.direction != "all":
        return []
    if sweep_hollow(rows, c) is not None:
        return []
    levels = [
        (a.phase, lvl)
        for a in rows
        for lvl in a.levels
        if lvl.cell == c.cell and not raw_phase(c.scenario, c.phase)
    ]
    if not levels:
        return [UNJUDGED] if _on_line(c, cells) else []
    return _level_reasons((f"{phase} hollow: ", lvl) for phase, lvl in levels)


def hollow_reasons(
    rows: Sequence[AgentScalingRow], c: CellRow, cells: Sequence[CellRow]
) -> list[str]:
    """Return why a point of the cell `c` gives no peak or knee, empty for a
    solid point, the rule that the run page, the compare page, and the graphs
    page share: first the cell's `defects` and its `unsettled_words`, then for
    a level of a sweep of `rows`, its `sweep_hollow`, else
    `under 3 repeats` below `SOLID_REPEATS`, each caveat of `c` and its
    `scaling_gap` that `HOLLOW_CAVEATS` holds, and its `part_confounds` over
    `cells`, the summary's cells. A hollow point's cell joins no clean set of
    the scoreboard. The graphs page also draws a `metadata.stat` peer point
    hollow when only some of its ranks stat files another node created, which
    only its `ranks` rows tell. Raises nothing."""
    swept = sweep_hollow(rows, c)
    if swept is not None:
        return [*c.defects, *unsettled_words(c), *swept]
    caveats = [*c.caveats]
    caveats += [gap] if (gap := scaling_gap(c)) is not None else []
    return [
        *c.defects,
        *unsettled_words(c),
        *([FEW_REPEATS] if c.repeats < SOLID_REPEATS else []),
        *(k for k in caveats if k in HOLLOW_CAVEATS),
        *part_confounds(rows, c, cells),
    ]


def _counted_text(lvl: ScalingLevel) -> str:
    return f"{lvl.ok_repeats} of {lvl.repeats} repeats count{_dropped(lvl)}"


def _dropped(lvl: ScalingLevel) -> str:
    """Return `, <k> no record` for the planned repeats of `lvl` that left no
    record, `, <k> degraded timing` for its repeats with degraded timing,
    `, <k> work exhausted` for its repeats that ran out of work, and `, <k>
    unsettled` for its repeats of a cell whose records leave it unsettled, each
    only when k is above 0."""
    words = [
        (lvl.unrecorded, "no record"),
        (lvl.degraded, "degraded timing"),
        (lvl.exhausted, "work exhausted"),
        (lvl.unsettled, "unsettled"),
    ]
    return "".join(f", {k} {w}" for k, w in words if k)


def scaling_answer(row: AgentScalingRow) -> str:
    """Return the one line that every view states an `agent_scaling` row in: the
    sweep as `sweep_words` names it, its target label, its `text`, which
    names the levels not run and where the scan stopped, then each level tested
    with its verdict. A judged level gives each of `DEFECT_TESTS` that a counted
    repeat failed, as `<test> in <k> of <m> counted repeats`, then the medians
    over its counted repeats of the efficiency, the p99 over P1, and the
    slowest agent ratio, or its `slowest_note`, then its `effective_cpus`, `unknown` when not known, then,
    when some of its repeats do not count, `<n> of <m> repeats count` with its
    `_dropped` repeats, then `<k> busy client` when k of its repeats, which
    count, ran on a busy client, and its `confound`. A hollow level gives its
    `hollow_why`, then the same `<k> busy client`. A judged level whose allocation is unknown gives `at most
    <cpus> CPUs (HIDDEN_ALLOCATION)` with its `effective_cpus_bound` in place
    of `unknown` when it has one, then `cpu_policy <reasons>` when its
    `cpu_policy` lists any, followed by `throttled_local_us <us>`, the
    most of any counted repeat, as a cell's is the most of any rank, or
    `throttled_local_us not read`. A row judged on busy time names it after
    the target label, as `, judged on busy time (<think>)` with the think
    words of its `held` line, and its levels name the three tests `busy
    efficiency`, `pooled p99 ratio`, and `slowest progress`. Raises nothing."""
    think = row.basis == "think"
    names = (
        ("busy efficiency", "pooled p99 ratio", "slowest progress")
        if think
        else ("efficiency", "p99 ratio", "slowest ratio")
    )
    levels = []
    for lvl in row.levels:
        busy = [f"{lvl.busy} busy client"] if lvl.busy else []
        if lvl.verdict == "hollow":
            levels.append(f"{lvl.level} hollow ({', '.join([hollow_why(lvl), *busy])})")
            continue
        parts = [
            f"{test} in {k} of {lvl.ok_repeats} counted repeats"
            for test, k in lvl.failed_tests.items()
            if test in DEFECT_TESTS
        ]
        parts += [
            f"{name} {lvl_agg.median:.3g}"
            for name, lvl_agg in zip(
                names, (lvl.efficiency, lvl.p99_ratio, lvl.slowest_ratio), strict=True
            )
            if lvl_agg is not None
        ]
        if lvl.slowest_note is not None:
            parts.append(f"{names[2]} {lvl.slowest_note}")
        cpus = (
            "unknown" if lvl.effective_cpus is None else _cpus_text(lvl.effective_cpus)
        )
        if lvl.effective_cpus is None and lvl.effective_cpus_bound is not None:
            cpus = _bound_text(lvl.effective_cpus_bound)
        parts.append(f"effective_cpus {cpus}")
        if lvl.cpu_policy:
            parts.append(f"cpu_policy {', '.join(lvl.cpu_policy)}")
        if lvl.effective_cpus_bound is not None:
            throttled = lvl.throttled_local_us
            us = "not read" if throttled is None else f"{throttled.max:.0f}"
            parts.append(f"throttled_local_us {us}")
        if lvl.ok_repeats < lvl.repeats:
            parts.append(_counted_text(lvl))
        parts += busy
        if lvl.confound is not None:
            parts.append(f"confounded: {lvl.confound}")
        levels.append(f"{lvl.level} {lvl.verdict} ({', '.join(parts)})")
    judged = ""
    if think:
        held = "" if row.held is None else f" ({row.held.think})"
        judged = f", judged on busy time{held}"
    return f"{sweep_words(row)} on {row.target_label}{judged}: {row.text}; levels {'; '.join(levels)}"


def sweep_words(row: AgentScalingRow) -> str:
    """Return how the views name the sweep of `row`: `agents per node` or
    `nodes`, followed by `in <phase>` for a sweep of one episode's steady
    phase, such as `nodes in steady-1`. Raises nothing."""
    sweep = "agents per node" if row.sweep == "agents" else "nodes"
    return sweep if row.phase == "steady" else f"{sweep} in {row.phase}"


class PairKey(NamedTuple):
    """The placement and workload of an agent cell, as `_pair_key` gives them."""

    profile: str
    phase: str
    world_size: int
    num_nodes: int
    agents_per_rank: int


def _agent_cost(
    cells: Sequence[CellRow],
    groups: Mapping[tuple[Any, ...], Sequence[PhaseRow]],
    by_id: Mapping[str, RunRecord],
    run_of: Mapping[str, str],
    raws: Mapping[str, Mapping[str, list[Any]]],
    scaling: Sequence[AgentScalingRow],
    unkept: Sequence[tuple[RunRecord, dict[str, Any]]],
) -> list[AgentCostRow]:
    """Return one row per agent steady cell of `cells` on a shared
    target, one whose filesystem type is outside `LOCAL_FS`, and node-local
    cell with its `_pair_key`, or, when no node-local cell has its key and it
    ran on two or more nodes, with each node-local cell on one node with its
    ranks per node.
    Rows sort by run, shared target, phase, rank and node counts, agents per
    rank, and node-local target. A pair is `hollow`
    when `_hollow` finds a reason on either side, else `paired`. A shared cell
    without a partner gives one `unpaired` row, whose reason is the first of:
    `node-local records <status> at this level (<kinds>)` when a selected
    record of `unkept`, failed or skipped, on a node-local target has its key,
    `no node-local cell at this level` when a node-local cell of its run has
    its profile, and `no node-local cell in this run`. A node-local cell
    without a shared partner gives no row, since it is the control.
    `groups` holds the phase rows of each steady cell only, so a startup or
    cleanup cell, which has none, gives no row, and `by_id` holds their
    records, `run_of` their runs, and `raws` their raw docs, as
    `build_summary` reads them."""
    shared: list[tuple[CellRow, list[RunRecord], PairKey]] = []
    local: dict[PairKey, list[tuple[CellRow, list[RunRecord]]]] = {}
    for c in cells:
        rows = groups.get(group_key(c), [])
        if c.scenario not in AGENT_SCENARIOS or not rows:
            continue
        records = [by_id[row.run_id] for row in rows]
        key = _pair_key(records[0], run_of, c.phase)
        if c.fs_type in LOCAL_FS:
            local.setdefault(key, []).append((c, records))
        else:
            shared.append((c, records, key))
    failed: dict[PairKey, list[RunRecord]] = {}
    for r, _ in unkept:
        if r.scenario in AGENT_SCENARIOS and r.target.fs_type in LOCAL_FS:
            for phase in _steady_phases(r):
                failed.setdefault(_pair_key(r, run_of, phase), []).append(r)
    profiles = {k.profile for k in local}
    out = []
    for s, s_records, key in shared:
        head: dict[str, Any] = {
            "scenario": s.scenario,
            "phase": s.phase,
            "run_name": run_of.get(s_records[0].run_id),
            "profile": key.profile,
            "shared_cell": s.cell,
            "shared_label": s.target_label,
            "shared_fs_type": s.fs_type,
            "world_size": s.world_size,
            "num_nodes": s.num_nodes,
            "agents_per_rank": key.agents_per_rank,
        }
        partners = local.get(key, [])
        if not partners and key.num_nodes > 1:
            partners = local.get(
                key._replace(world_size=key.world_size // key.num_nodes, num_nodes=1),
                [],
            )
        for l, l_records in partners:
            out.append(_paired(head, s, s_records, l, l_records, scaling, raws))
        if partners:
            continue
        if found := failed.get(key):
            statuses = " and ".join(sorted({r.status for r in found}))
            kinds = sorted({r.error.kind.value if r.error else "error" for r in found})
            why = f"node-local records {statuses} at this level ({', '.join(kinds)})"
        elif key.profile in profiles:
            why = "no node-local cell at this level"
        else:
            why = "no node-local cell in this run"
        out.append(AgentCostRow(**head, state="unpaired", reasons=[why]))
    return sorted(
        out,
        key=lambda a: (
            a.run_name or "",
            a.shared_label,
            a.phase,
            a.world_size,
            a.num_nodes,
            a.agents_per_rank,
            a.local_label or "",
        ),
    )


def _pair_key(r: RunRecord, run_of: Mapping[str, str], phase: str) -> PairKey:
    """Return the key that pairs phase `phase` of the agent record
    `r`: its profile, the first 12 hex digits of the sha256 of the canonical
    JSON of its scenario, scenario version, `_keyed_params` but `iterations`
    and `agents_per_rank`, and run in `run_of`, then the phase, the rank and
    node counts, and `agents_per_rank`. The target is left out, so a shared
    cell and its node-local partner at the same placement share it."""
    # Calibration sets `iterations` per target, and it only caps the work: a
    # repeat whose agent reaches it does not count.
    profile = _profile(r, run_of.get(r.run_id), ("iterations", "agents_per_rank"))
    agents = _keyed_params(r).get("agents_per_rank", 1)
    return PairKey(profile, phase, r.ranks.world_size, r.ranks.num_nodes, agents)


def _profile(r: RunRecord, run: str | None, blank: Collection[str]) -> str:
    """Return the first 12 hex digits of the sha256 of the canonical JSON of
    the scenario, scenario version, and `_keyed_params` but `blank` of `r`,
    and `run`."""
    shape = {k: v for k, v in _keyed_params(r).items() if k not in blank}
    key = [r.scenario, r.scenario_version, shape, run]
    text = json.dumps(key, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _paired(
    head: Mapping[str, Any],
    s: CellRow,
    s_records: Sequence[RunRecord],
    l: CellRow,
    l_records: Sequence[RunRecord],
    scaling: Sequence[AgentScalingRow],
    raws: Mapping[str, Mapping[str, list[Any]]],
) -> AgentCostRow:
    """Return the `agent_cost` row of the shared cell `s` beside the
    node-local cell `l`, with their records and the `agent_scaling` rows
    `scaling`. `cost_share` is the p50 cost over the shared p50, and `think`
    holds the think words of the shared cell. With think time the share is
    over the turn, the shared p50 plus `think_p50_ns`, as `_think_p50` gives
    it. `cost_share` is None with `share_reason` `think not recorded` when a
    repeat lacks that, or `cost not positive`. `part_cost_ms` subtracts the
    medians of each step part both cells hold. `local_verdict`,
    `local_failed_tests`, and `local_p99_ratio` are the verdict, the
    `failed_tests`, and the p99 ratio median of the sweep level that `l` is,
    None, empty, and None when it is none. `confounds` holds the
    `Confounds.differences` of `evaluate.confounds` with every mount key and
    client allowed to differ, so the sides' tool binaries and a `CLIENT_BOUND`
    scenario's client facts and CPU allocations still count, and the
    `confound` of the sweep level that each
    side is, after `<side>: `, since `evaluate.confounds` does not ask
    whether an allocation held for the whole phase. It leaves out
    `EFFECTIVE_CPUS_UNKNOWN` when a side's level confound starts with
    `ALLOCATION_UNPROVED`, which already says why. `caveats` names each
    side's repeats on a busy client, which still count, then gives the hosts
    or host counts when both sides name hosts and no host ran both."""
    p50 = _cost(s.latency_p50_ns, l.latency_p50_ns)
    p99 = _cost(s.latency_p99_ns, l.latency_p99_ns)
    first = s_records[0]
    defaults = (
        load_scenario(first.scenario).Params.model_construct().model_dump(mode="json")
    )
    params = defaults | first.params
    paused = has_think(first.scenario, params)
    think = _think_p50(s.phase, s_records, raws) if paused else None
    share, why = None, None
    if paused and think is None:
        why = "think not recorded"
    elif p50[0] is not None and p50[0] <= 0:
        why = "cost not positive"
    elif p50[0] is not None and s.latency_p50_ns is not None:
        share = p50[0] / (s.latency_p50_ns.median + (think or 0))
    parts = None
    if s.step_part_ms is not None and l.step_part_ms is not None:
        local_parts = l.step_part_ms
        parts = {
            k: v.median - local_parts[k].median
            for k, v in s.step_part_ms.items()
            if k in local_parts
        }
    levels = {"shared": _level(scaling, s), "node-local": _level(scaling, l)}
    level = levels["node-local"]
    reasons = _hollow("shared", s, levels["shared"]) + _hollow("node-local", l, level)
    found = confounds(
        s_records,
        l_records,
        {"*", "clients"},
        s.phase,
        raws,
        by_node=(s.world_size, s.num_nodes) != (l.world_size, l.num_nodes),
    )
    sides = (("shared", s_records), ("node-local", l_records))
    by_side = {side: v.confound for side, v in levels.items() if v and v.confound}
    differ = found.differences()
    if any(v.startswith(ALLOCATION_UNPROVED) for v in by_side.values()):
        differ = differ - {EFFECTIVE_CPUS_UNKNOWN}
    caveats = [
        f"{side}: busy client in {k} of {len(records)} repeats"
        for side, records in sides
        if (k := sum(r.client_idle is False for r in records))
    ]
    shared_hosts, local_hosts = (
        {host for r in records for host in (r.ranks.node_hosts or r.ranks.nodes)}
        for _, records in sides
    )
    if shared_hosts and local_hosts and shared_hosts.isdisjoint(local_hosts):
        shared, local = (
            next(iter(hosts)) if len(hosts) == 1 else f"{len(hosts):,} hosts"
            for hosts in (shared_hosts, local_hosts)
        )
        caveats.append(
            "no host shared with the node-local control "
            f"(shared {shared}, node-local {local})"
        )
    return AgentCostRow(
        **head,
        local_cell=l.cell,
        local_label=l.target_label,
        local_fs_type=l.fs_type,
        cost_p50_ns=p50[0],
        cost_p50_low_ns=p50[1],
        cost_p50_high_ns=p50[2],
        cost_p99_ns=p99[0],
        cost_p99_low_ns=p99[1],
        cost_p99_high_ns=p99[2],
        cost_share=share,
        share_reason=why,
        think=think_words(first.scenario, params),
        think_p50_ns=think,
        part_cost_ms=parts,
        local_p99_ratio=None
        if level is None or level.p99_ratio is None
        else level.p99_ratio.median,
        local_verdict=None if level is None else level.verdict,
        local_failed_tests={} if level is None else level.failed_tests,
        state="hollow" if reasons else "paired",
        reasons=reasons,
        confounds=sorted(differ | {f"{side}: {v}" for side, v in by_side.items()}),
        caveats=caveats,
    )


def _think_p50(
    phase: str,
    records: Sequence[RunRecord],
    raws: Mapping[str, Mapping[str, list[Any]]],
) -> float | None:
    """Return the planned pause p50 of the agent repeats `records` in
    `phase`: the lower median over repeats of the lower median over ranks of
    the raw `think_ns` p50, or None when a repeat has no rank that recorded
    it."""
    found: list[float] = []
    for r in records:
        docs = raws.get(r.run_id, {}).get(phase) or []
        p50s = [d["think_ns"]["p50"] for d in docs if d and "think_ns" in d]
        if not p50s:
            return None
        found.append(statistics.median_low(p50s))
    return statistics.median_low(found)


def _cost(
    a: Aggregate | None, b: Aggregate | None
) -> tuple[float | None, float | None, float | None]:
    """Return `a` minus `b` over repeats that ran at different times: the
    medians, then `a`'s min minus `b`'s max and `a`'s max minus `b`'s min, the
    widest difference the repeats allow, or three Nones when either is
    None."""
    if a is None or b is None:
        return None, None, None
    return a.median - b.median, a.min - b.max, a.max - b.min


def _hollow(side: str, c: CellRow, level: ScalingLevel | None) -> list[str]:
    """Return why the `side` cell `c` of an `agent_cost` pair gives no cost to
    state, each after `<side>: `: first the cell's `defects`, as
    `hollow_reasons` reads them, then the `hollow_why` of `level`, the sweep
    level that `c` is, when that level is hollow, so a confounded level gives
    none, or for a cell that is no sweep level, `<n> repeats`, or `1 repeat`,
    under `MIN_CLEAR_REPEATS`, `degraded timing`, `work exhausted`, its
    `scaling_gap`, and its `unsettled_words`, as `_cell_gaps` gives them, then
    `no p50` for a cell without one."""
    gaps = list(c.defects)
    if level is not None:
        gaps += [hollow_why(level)] if level.verdict == "hollow" else []
    else:
        gaps += _cell_gaps(c)
    if c.latency_p50_ns is None:
        gaps.append("no p50")
    return [f"{side}: {gap}" for gap in gaps]


def _cell_gaps(c: CellRow) -> list[str]:
    """Return why the cell `c`, read on its own rather than as a sweep level,
    gives no rate to state: `<n> repeats`, or `1 repeat`, under
    `MIN_CLEAR_REPEATS`, `degraded timing`, `work exhausted`, its
    `scaling_gap`, and its `unsettled_words`."""
    few = "1 repeat" if c.repeats == 1 else f"{c.repeats} repeats"
    gaps = [few] if c.repeats < MIN_CLEAR_REPEATS else []
    gaps += [k for k in ("degraded timing", "work exhausted") if k in c.caveats]
    gaps += [gap] if (gap := scaling_gap(c)) else []
    return [*gaps, *unsettled_words(c)]


def _level(scaling: Sequence[AgentScalingRow], c: CellRow) -> ScalingLevel | None:
    """Return the level that `c` is in the first row of `scaling` of its phase
    that holds it, so an `agents` sweep's before a `nodes` sweep's, or None."""
    return next(
        (
            level
            for a in scaling
            if a.phase == c.phase
            for level in a.levels
            if level.cell == c.cell
        ),
        None,
    )


def agent_answers(
    scenario: str,
    cost: Sequence[AgentCostRow],
    scaling: Sequence[AgentScalingRow],
    surface: Sequence[CapacitySurfaceRow],
    cells: Sequence[CellRow],
) -> list[str]:
    """Return the capacity lines of one run's rows of the agent scenario
    `scenario`, each after `<scenario>: `, in the order every view states them:
    the `cost_answer` of `cost` with control placements from `cells`, then each
    distinct `held on <target>: <held line>` of `scaling`, then `slowdown rule: `
    and the `scaling_answer` of each row of `scaling`, then the `_agents_line`
    of each row of `surface` with an `agents_text`. Raises nothing."""
    cost = [c for c in cost if c.scenario == scenario]
    scaling = [a for a in scaling if a.scenario == scenario]
    held = dict.fromkeys(
        f"held on {a.target_label}: {a.held.short.removeprefix('held: ')}"
        for a in scaling
        if a.held is not None
    )
    lines = [
        *cost_answer(cost, cells),
        *held,
        *(f"slowdown rule: {scaling_answer(a)}" for a in scaling),
        *(
            _agents_line(s)
            for s in surface
            if s.scenario == scenario and s.agents_text is not None
        ),
    ]
    return [f"{scenario}: {line}" for line in lines]


def format_turn_count(count: int) -> str:
    """Return a count such as `1 turn` or `1,200 turns` for class footnotes and
    the text report's class line."""
    return f"{count:,} turn{'s' if count > 1 else ''}"


def class_answer(c: CellRow) -> str | None:
    """Return the per-class line of the cell `c`: `<workload> on <target> per
    class turn latency: ` then, in `MIX_CLASSES` order, each class that ran, as
    `view p50 9.8 ms, p99 41 ms, child CPU 31% of turn time`, with `n/a · <n>
    turns` for a percentile under its floor. None when `c` has no
    `tool_classes`, which only an `agent.tools` steady cell has, or no class ran.
    Raises nothing."""
    ran = {cls: t for cls, t in (c.tool_classes or {}).items() if t.calls}
    if not ran:
        return None
    head = f"{workload(c)} on {c.target_label} per class turn latency:"
    items = []
    for cls, t in ran.items():
        floor = f"n/a · {format_turn_count(t.calls)}"
        p50, p99 = (
            floor if ns is None else format_duration(ns) for ns in (t.p50_ns, t.p99_ns)
        )
        assert t.cpu_share is not None  # a class that ran has class_span_ns
        items.append(
            f"{cls} p50 {p50}, p99 {p99}, child CPU {_pct(t.cpu_share)} of turn time"
        )
    return f"{head} {'; '.join(items)}"


TURN_PARTS = ("transcript", "hooks", "tools", "db", "state")
"""The parts of an `agent.tools` turn under `harness=home`, in the order a turn
runs them."""


def harness_answer(c: CellRow, harness: str) -> str | None:
    """Return the harness line of the cell `c`, whose params set `harness`:
    `<workload> on <target> turn parts, mean per turn: ` then each part that
    ran, in `TURN_PARTS` order, as `transcript 3.00 ms`, and `; harness 11% of
    turn time`, the median `harness_share`, or `<workload> on <target> turn
    parts: not recorded` when `c` has no turn parts. None unless `harness` is
    `home` and `c` is a steady cell, the one phase with turn parts. Raises
    nothing."""
    if harness != "home" or c.phase != "steady":
        return None
    head = f"{workload(c)} on {c.target_label} turn parts"
    if c.harness_share is None:
        return f"{head}: not recorded"
    parts = c.turn_part_ms
    assert parts is not None  # the share comes from the turn parts
    items = [
        f"{part} {format_duration(parts[part].median * 10**6)}"
        for part in TURN_PARTS
        if part in parts
    ]
    share = _pct(c.harness_share.median)
    return f"{head}, mean per turn: {', '.join(items)}; harness {share} of turn time"


def _agents_line(s: CapacitySurfaceRow) -> str:
    """Return the answer line of the `nodes` sweep `s`: `agents on <target>
    across nodes at <a> agents/node: <agents_text>`, with `in <phase>` after
    `agents/node` for an episode's sweep, then `; client RPCs/s per node <v> at
    1, ... nodes` with each level's median when every level has one."""
    apn = next(lvl.agents_per_node for lvl in s.levels if lvl.agents_per_node)
    phase = "" if s.phase == "steady" else f" in {s.phase}"
    line = (
        f"agents on {s.target_label} across nodes at {apn} agents/node{phase}: "
        f"{s.agents_text}"
    )
    rates = [
        f"{rate.median:,.0f} at {lvl.level}"
        for lvl in s.levels
        if (rate := lvl.client_rpcs_per_s) is not None
    ]
    if len(rates) == len(s.levels):
        line += f"; client RPCs/s per node {', '.join(rates)} nodes"
    return line


def control_placement(
    row: AgentCostRow, cells: Mapping[tuple[str, str], CellRow]
) -> str | None:
    """Return the placement of the node-local cell of `row` in `cells`, keyed
    by cell id and phase, as `<world_size>r·<num_nodes>n`, such as `4r·1n`, when
    it differs from the shared placement of `row`. Return None when it does
    not, when `row` is unpaired, or when `cells` lacks the cell. Raises nothing."""
    local = None if row.local_cell is None else cells.get((row.local_cell, row.phase))
    if local is None or (local.world_size, local.num_nodes) == (
        row.world_size,
        row.num_nodes,
    ):
        return None
    return f"{local.world_size}r·{local.num_nodes}n"


def node_local_label(placement: str | None) -> str:
    """Return `node-local` with the control's `placement` when given."""
    return f"node-local {placement}" if placement else "node-local"


def cost_answer(rows: Sequence[AgentCostRow], cells: Sequence[CellRow]) -> list[str]:
    """Return the lines that state the `agent_cost` rows `rows`: `_sweep_lines`
    of each sweep of one run, pair of targets, profile, and phase, with control
    placements from `cells`. The sweeps are agents per rank at each rank and
    node count, and nodes at each agents per rank with one rank per node,
    when the node counts differ. An agents
    sweep whose every row is in a sweep of nodes gives no lines, unless it is
    one node with more than one level, since only its lines carry the
    verdicts of `agent_scaling`'s sweep of agents per node. Raises nothing."""
    by_ranks: dict[tuple[Any, ...], list[AgentCostRow]] = {}
    by_nodes: dict[tuple[Any, ...], list[AgentCostRow]] = {}
    for row in rows:
        why = row.reasons[0] if row.state == "unpaired" else None
        key = (
            row.run_name,
            row.shared_label,
            row.local_label,
            row.profile,
            row.phase,
            why,
        )
        by_ranks.setdefault((*key, row.world_size, row.num_nodes), []).append(row)
        if row.world_size == row.num_nodes:
            by_nodes.setdefault((*key, row.agents_per_rank), []).append(row)
    node_sweeps = {
        k: g for k, g in by_nodes.items() if len({r.num_nodes for r in g}) > 1
    }
    by_cell = {(c.cell, c.phase): c for c in cells if c.direction == "all"}
    lines = []
    for (*pair, w, n), group in by_ranks.items():
        covered_by_node_sweeps = w == n and all(
            (*pair, r.agents_per_rank) in node_sweeps for r in group
        )
        if covered_by_node_sweeps and (n > 1 or len(group) == 1):
            continue
        unit = _agents_unit(w, n)
        lines += _sweep_lines(
            group, lambda r: r.agents_per_rank, unit, w == n == 1, by_cell
        )
    for group in node_sweeps.values():
        unit = f"nodes at {group[0].agents_per_rank} agents/node"
        lines += _sweep_lines(group, lambda r: r.num_nodes, unit, True, by_cell)
    return lines


def _agents_unit(world_size: int, num_nodes: int) -> str:
    """Return the words of a level of agents per rank at `world_size` ranks on
    `num_nodes` nodes: `agents/node` on 1 rank on 1 node, `agents/node on <n>
    nodes` at 1 rank per node, else `agents_per_rank on <w> ranks and <n>
    nodes`."""
    nodes = "1 node" if num_nodes == 1 else f"{num_nodes} nodes"
    if world_size == num_nodes == 1:
        return "agents/node"
    if world_size == num_nodes:
        return f"agents/node on {nodes}"
    return f"agents_per_rank on {world_size} ranks and {nodes}"


_AGENT_OP = {"agent.session": "step", "agent.tools": "turn"}
"""The op of each agent scenario, one closed-loop step of `agent.session` and
one tool turn of `agent.tools`, as the `agent_cost` lines name it."""


def _sweep_lines(
    group: Sequence[AgentCostRow],
    at: Callable[[AgentCostRow], int],
    unit: str,
    judged: bool,
    cells: Mapping[tuple[str, str], CellRow],
) -> list[str]:
    """Return the p50 and p99 lines of the rows `group` of one sweep, each row
    at level `at(row)` read in `unit`, or one line for unpaired rows that names
    their levels and reason and asks for the same job on node-local disk on
    1 node at their ranks per node and agents per rank. The head names the
    control placement from `cells` when every level uses it and it differs
    from a shared placement. Otherwise `_costs` names each differing control
    placement after its level's cost.
    Each line gives each level's cost of the scenario's `_AGENT_OP` as `_costs`
    words it, with the row's `cost_flags`.
    The p50 line then gives the cost's share of that op, or of the turn with
    think time, at the first and last level with one whose row `cost_flags`
    flags nothing, the lowest level whose node-local control fails the
    slowdown rule on a test that is not one of `DEFECT_TESTS`, since a defect
    does not slow the control, and the hollow reasons, confounds, and caveats
    with the levels that hold them. The p99 line names the levels whose
    node-local p99 ratio is above `SCALING_P99`. The slowdown and p99 clauses
    read the levels above 1, and only when `agent_scaling` `judged` this
    sweep: agents per node on one node, or nodes. When all levels above 1 use
    the same control at another placement, its clauses appear once at its own
    placement and level. Otherwise the clauses read only controls that ran at
    their levels' placements."""
    first = group[0]
    phase = "" if first.phase == "steady" else f" in {first.phase}"
    if first.local_label is None:
        levels = ", ".join(str(at(r)) for r in group)
        ranks_per_node = first.world_size // first.num_nodes
        rank_word = "rank" if ranks_per_node == 1 else "ranks"
        agents_per_rank = ", ".join(
            str(n) for n in dict.fromkeys(r.agents_per_rank for r in group)
        )
        line = (
            f"difference of {first.shared_label} from node-local at "
            f"{levels} {unit}{phase}: "
            f"{first.reasons[0]}; run the same job on node-local disk on 1 node "
            f"at {ranks_per_node} {rank_word} per node and {agents_per_rank} "
            "agents_per_rank, as examples/plans/agents-per-node.yaml does"
        )
        return [line]
    op = _AGENT_OP[first.scenario]
    controls = {
        (control.world_size, control.num_nodes)
        if r.local_cell is not None
        and (control := cells.get((r.local_cell, r.phase))) is not None
        else None
        for r in group
    }
    placements = {
        r.shared_cell: place
        for r in group
        if (place := control_placement(r, cells)) is not None
    }
    on = ""
    if len(controls) == 1 and placements:
        on = f" on {next(iter(placements.values()))}"
        placements.clear()
    head = (
        f"difference of {first.shared_label} from node-local control "
        f"{first.local_label} ({first.local_fs_type}){on} at the same agents per "
        f"node, {op}"
    )
    p50 = [(at(r), r.cost_p50_ns, r) for r in group]
    p99 = [(at(r), r.cost_p99_ns, r) for r in group]
    shares = [
        (at(r), r.cost_share, r)
        for r in group
        if r.cost_share is not None and not cost_flags(r)
    ]
    clauses = []
    if shares:
        (low, s1, row), (high, s2, _) = shares[0], shares[-1]
        noun, loop = (op, "closed loop, ") if row.think_p50_ns is None else ("turn", "")
        words = f"{_pct(s1)} of the {noun} at {low}"
        words += f", {_pct(s2)} at {high}" if len(shares) > 1 else ""
        clauses.append(f"{words} ({loop}{row.think})")
    elif why := next((r.share_reason for r in group if r.share_reason), None):
        clauses.append(f"share of {op} time: {why}")
    # Level 1 is the sweep's reference and never slows, but the 1-node row of
    # a node count sweep carries the verdict and p99 ratio of its agents per
    # node level.
    rated = [r for r in group if at(r) > 1] if judged else []
    common = None
    if (
        rated
        and (local_id := rated[0].local_cell) is not None
        and (place := control_placement(rated[0], cells)) is not None
        and all(
            r.local_cell == local_id and control_placement(r, cells) for r in rated[1:]
        )
    ):
        local = cells[local_id, first.phase]
        agents = rated[0].agents_per_rank * local.world_size // local.num_nodes
        common = f"at {agents} agents/node on {place}, the control of every level"
        rated = rated[:1]
    else:
        rated = [r for r in rated if control_placement(r, cells) is None]
    slow = [
        at(r)
        for r in rated
        if r.local_verdict == "mixed"
        or (r.local_verdict == "fail" and not _only_defects(r.local_failed_tests))
    ]
    if slow:
        where = common or f"from {slow[0]} {unit}"
        clauses.append(
            f"node-local control {first.local_label} fails the slowdown rule "
            f"{where}, so the difference may be smaller than against a "
            "control that kept pace there"
        )
    for levels, reasons in _levels_with(group, at, lambda r: r.reasons).items():
        clauses.append(f"hollow at {levels}: {'; '.join(reasons)}")
    for levels, found in _levels_with(group, at, lambda r: r.confounds).items():
        clauses.append(f"confounded at {levels}: {'; '.join(found)}")
    for levels, caveats in _levels_with(group, at, lambda r: r.caveats).items():
        clauses += [f"{caveat} at {levels}" for caveat in caveats]
    p50_line = f"{head} p50{phase}: {_costs(p50, unit, placements)}" + "".join(
        f"; {c}" for c in clauses
    )
    grew = [
        r
        for r in rated
        if r.local_p99_ratio is not None and r.local_p99_ratio > SCALING_P99
    ]
    tail = ""
    if grew:
        where = common or f"from {at(grew[0])} {unit}"
        ratios = ", ".join(
            f"{r.local_p99_ratio:.3g}x" + ("" if common else f" at {at(r)}")
            for r in grew
        )
        tail = (
            f"; node-local control {first.local_label} p99 grew past "
            f"{SCALING_P99}x its level 1 p99 {where} ({ratios})"
        )
    return [p50_line, f"{head} p99{phase}: {_costs(p99, unit, placements)}{tail}"]


def _costs(
    levels: Sequence[tuple[int, float | None, AgentCostRow]],
    unit: str,
    placements: Mapping[str, str],
) -> str:
    """Return each cost of `levels` with its level, as `+20.0 ms at 1`, and
    the `cost_flags` of its row after it, as `+25.0 ms (hollow) at 128` or
    `+3.00 ms (hollow and confounded) at 1`, joined by commas and followed by
    `unit`, or `n/a` when no level has one. An entry in `placements` for the
    shared cell adds `control <placement>` in the same parentheses, after the
    flags with a comma between them when both are present."""
    found = []
    for n, c, row in levels:
        if c is None:
            continue
        flags = " and ".join(cost_flags(row))
        words = [flags] if flags else []
        if place := placements.get(row.shared_cell):
            words.append(f"control {place}")
        mark = f" ({', '.join(words)})" if words else ""
        found.append(f"{signed_duration(c)}{mark} at {n}")
    return f"{', '.join(found)} {unit}" if found else "n/a"


def _levels_with(
    group: Sequence[AgentCostRow],
    at: Callable[[AgentCostRow], int],
    items: Callable[[AgentCostRow], list[str]],
) -> dict[str, list[str]]:
    """Return the levels `at(row)` of the rows of `group` that hold each of
    their `items`, as `1, 4`, or `every level` when every row of a group of
    more than one does, each with the items those levels hold."""
    found: dict[str, list[int]] = {}
    for row in group:
        for item in items(row):
            found.setdefault(item, []).append(at(row))
    out: dict[str, list[str]] = {}
    for item, levels in found.items():
        every = len(levels) == len(group) > 1
        text = "every level" if every else ", ".join(map(str, levels))
        out.setdefault(text, []).append(item)
    return out


def cell_costs(
    cost: Sequence[AgentCostRow],
) -> dict[tuple[str, str], AgentCostRow]:
    """Return the first row of `cost` of each shared cell, by cell and phase,
    the row a capacity view reads of that cell. Rows sort by node-local
    target, so a cell with two node-local partners reads the first."""
    costs: dict[tuple[str, str], AgentCostRow] = {}
    for row in cost:
        costs.setdefault((row.shared_cell, row.phase), row)
    return costs


def cost_flags(row: AgentCostRow) -> list[Literal["hollow", "confounded"]]:
    """Return why the cost of the `agent_cost` row `row` is no difference from
    node-local that a view states as solid: `hollow` when the row is `hollow`, as when a
    side's cell holds `defects`, then `confounded` when it names `confounds`.
    The rule of every view that states a cost: an empty list is a solid cost,
    or an unpaired row, which has none. Raises nothing."""
    flags: list[Literal["hollow", "confounded"]] = []
    if row.state == "hollow":
        flags.append("hollow")
    if row.confounds:
        flags.append("confounded")
    return flags


def _capacity_surface(
    scaling: Sequence[AgentScalingRow],
    cells: Sequence[CellRow],
    cost: Sequence[AgentCostRow],
) -> list[CapacitySurfaceRow]:
    """Return one `capacity_surface` row per row of `scaling`, in its order.
    `strip` gives each tested level's verdict and `not run` for each doubling
    from 1 to the highest tested level that the sweep did not test, and
    `levels` each tested level beside its steady cell of `cells` and its row
    of `cost` that `cell_costs` gives. `peak` is the level that
    `solid_level` takes with the most steps per second per node, the lowest
    of a tie. `binding` names, at `first_slow`, the counted repeats
    that fail each test and the tests whose median lies within
    `SCALING_MARGIN` of its bound. `signals` is as `_signals` gives it, and
    `agents_text` as `_agents_text` gives it for a `nodes` sweep on a shared
    target only, since on a node-local target each node has its own
    filesystem."""
    by_cell = {(c.cell, c.phase): c for c in cells}
    costs = cell_costs(cost)
    out = []
    for a in scaling:
        found = {
            lvl.level: c
            for lvl in a.levels
            if (c := by_cell.get((lvl.cell or "", a.phase))) is not None
        }
        levels = [
            _surface_level(
                a, lvl, found.get(lvl.level), costs.get((lvl.cell or "", a.phase))
            )
            for lvl in a.levels
        ]
        tested = {lvl.level: lvl.verdict for lvl in a.levels}
        doubled = sorted({*tested, *_doublings(1, max(tested))})
        solid = {lvl.level for lvl in a.levels if solid_level(lvl)}
        rates = {
            s.level: s.ops_per_s_per_node.median
            for s in levels
            if s.level in solid and s.ops_per_s_per_node is not None
        }
        fs_type = next((c.fs_type for c in found.values()), None)
        role: Literal["shared", "node-local control"] | None = None
        if fs_type is not None:
            role = "node-local control" if fs_type in LOCAL_FS else "shared"
        slow = next((lvl for lvl in a.levels if lvl.level == a.first_slow), None)
        agents_text = None
        if a.sweep == "nodes" and role == "shared":
            apn = next(s.agents_per_node for s in levels if s.agents_per_node)
            agents_text = _agents_text(a, apn)
        out.append(
            CapacitySurfaceRow(
                scenario=a.scenario,
                phase=a.phase,
                target_label=a.target_label,
                run_name=a.run_name,
                sweep=a.sweep,
                fs_type=fs_type,
                role=role,
                held=a.held,
                frontier=a.text,
                frontier_kind=a.frontier_kind,
                last_good=a.last_good,
                first_slow=a.first_slow,
                peak=max(rates, key=rates.__getitem__, default=None),
                strip=[
                    StripLevel(level=n, state=tested.get(n, "not run")) for n in doubled
                ],
                levels=levels,
                binding=None if slow is None else _binding(slow),
                signals=_signals(a, found),
                agents_text=agents_text,
            )
        )
    return out


def _surface_level(
    a: AgentScalingRow,
    lvl: ScalingLevel,
    c: CellRow | None,
    paired: AgentCostRow | None,
) -> SurfaceLevel:
    """Return the level `lvl` of the sweep `a` with the numbers of its cell
    `c` and the costs of its `agent_cost` row `paired` when `cost_flags`
    flags nothing in it. Steps per second per node are the cell's `ops_per_s`
    over its nodes, and the effective CPUs are worded as in the sweep's held
    line."""
    fields: dict[str, Any] = {}
    if c is not None:
        rate = c.ops_per_s
        fields = {
            "agents_per_node": c.agents_per_node,
            "p50_ns": c.latency_p50_ns,
            "p99_ns": c.latency_p99_ns,
            "ops_per_s_per_node": None
            if rate is None
            else Aggregate(
                median=rate.median / c.num_nodes,
                min=rate.min / c.num_nodes,
                max=rate.max / c.num_nodes,
            ),
            "agent_cpu_pct": c.agent_cpu_pct,
            "node_cpu_busy_pct": c.node_cpu_busy_pct,
            "effective_cpus": _held_cpus(c),
            "switches_per_step": c.switches_per_step,
            "client_rpcs_per_s": c.client_rpcs_per_s,
        }
    if paired is not None and not cost_flags(paired):
        fields |= {
            "cost_p50_ns": paired.cost_p50_ns,
            "cost_p99_ns": paired.cost_p99_ns,
            "cost_share": paired.cost_share,
        }
    return SurfaceLevel(
        level=lvl.level,
        cell=lvl.cell,
        num_nodes=1 if a.sweep == "agents" else lvl.level,
        verdict=lvl.verdict,
        failed_tests=lvl.failed_tests,
        marginal=lvl.marginal,
        confound=lvl.confound,
        **fields,
    )


def _binding(lvl: ScalingLevel) -> str:
    """Return `slow at <level>: <test> failed in <k> of <m> counted repeats`
    for each test that a counted repeat of the failing level `lvl` fails, with
    `fails at` in place of `slow at` when it failed only on `DEFECT_TESTS`,
    then `; marginal: <test> (median <v> within 10% of <bound>)` for each test
    whose median lies within `SCALING_MARGIN` of its bound."""
    failed = ", ".join(
        f"{test} failed in {k} of {lvl.ok_repeats} counted repeats"
        for test, k in lvl.failed_tests.items()
    )
    near = [
        f"{test} (median {found.median:.3g} within {float(SCALING_MARGIN):.0%} "
        f"of {bound:g})"
        for test, (found, bound) in _test_bounds(
            lvl.efficiency, lvl.p99_ratio, lvl.slowest_ratio
        ).items()
        if test in lvl.marginal and found is not None
    ]
    tail = f"; marginal: {', '.join(near)}" if near else ""
    verb = "fails" if _only_defects(lvl.failed_tests) else "slow"
    return f"{verb} at {lvl.level}: {failed}{tail}"


def _signals(a: AgentScalingRow, cells: Mapping[int, CellRow]) -> str | None:
    """Return the per-step values of the cells of the lowest and highest solid
    levels of the sweep `a`, each step part both hold in `PART_CLASS` order,
    then the agents' CPU and voluntary switches, that moved by `SIGNAL_RATIO`
    or more between them, by `stats.below`, as `observed from <lo> to <hi>
    <unit> (not causes):
    <name> <a> → <b> per step; ...`, or with none `no per-step value moved
    1.25x or more`. None with fewer than two such levels."""
    solid = [lvl.level for lvl in a.levels if solid_level(lvl)]
    if len(solid) < 2:
        return None
    low, high = cells[solid[0]], cells[solid[-1]]
    low_parts, high_parts = low.step_part_ms or {}, high.step_part_ms or {}
    values = [
        *((p, low_parts.get(p), high_parts.get(p), True) for p in PART_CLASS),
        ("agent CPU", low.agent_cpu_ms_per_step, high.agent_cpu_ms_per_step, True),
        ("voluntary switches", low.switches_per_step, high.switches_per_step, False),
    ]
    moved = [
        f"{name} {_per_step(x.median, ms)} → {_per_step(y.median, ms)} per step"
        for name, x, y, ms in values
        if x is not None
        and y is not None
        and max(x.median, y.median) > 0
        and not below(
            max(x.median, y.median), SIGNAL_RATIO * Fraction(min(x.median, y.median))
        )
    ]
    unit = "agents/node" if a.sweep == "agents" else "nodes"
    head = f"observed from {solid[0]} to {solid[-1]} {unit} (not causes): "
    return head + (
        "; ".join(moved) or f"no per-step value moved {float(SIGNAL_RATIO):g}x or more"
    )


def _per_step(value: float, ms: bool) -> str:
    """Return `value`, ms as `format_duration` words them, else a count, with
    separators from 100 up and three significant digits below."""
    if ms:
        return format_duration(value * 10**6)
    return f"{value:,.0f}" if value >= 100 else f"{value:.3g}"


def _agents_text(a: AgentScalingRow, apn: int) -> str:
    """Return the result of the `nodes` sweep `a` at `apn` agents per node in
    agents: a stated frontier of `last_good` L and `first_slow` F reads as
    `between <L*apn> and <F*apn> agents on this filesystem (<L> and <F> nodes
    at <apn> agents/node)`, `at least <L*apn> agents on this filesystem (...)`,
    `unknown beyond <L*apn> agents (...)`, or `last good <L*apn> agents
    (...)`, with `1 node` for an L of 1, by its `frontier_kind`, then its
    `_frontier_tail`, a `fails at` result as `last good <L*apn> agents (...);
    fails at <F*apn> agents: <tests>`, and any other result as `no agent count
    stated: <text>`."""
    good, slow, text, kind = a.last_good, a.first_slow, a.text, a.frontier_kind
    if good is None:
        return f"no agent count stated: {text}"
    at = f"{good} {'node' if good == 1 else 'nodes'} at {apn} agents/node"
    fails = defect_tests(a)
    if kind == "fails at" and slow is not None and fails:
        scope = "" if a.scope is None else f" {a.scope}"
        return (
            f"last good {good * apn} agents ({at}){scope}; fails at "
            f"{slow * apn} agents: {', '.join(fails)}"
        )
    if kind == "between" and slow is not None:
        said = (
            f"between {good * apn} and {slow * apn} agents on this filesystem "
            f"({good} and {slow} nodes at {apn} agents/node)"
        )
    elif kind == "at least":
        said = (
            f"at least {good * apn} agents on this filesystem ({at}; "
            f"{2 * good} nodes not run)"
        )
    elif kind == "unknown beyond":
        said = f"unknown beyond {good * apn} agents ({at})"
    elif kind == "last good":
        said = f"last good {good * apn} agents ({at})"
    else:
        return f"no agent count stated: {text}"
    return said + _frontier_tail(kind, a.scope, a.mixed, slow, a.stop_confound, fails)


def lead_groups(values: Mapping[str, Aggregate], lower: bool) -> list[list[str]]:
    """Return the keys of `values` in lead groups, best first, by the one rule
    that decides a lead in every view, `charts.leadGroups` of
    dashboard/chart.js, ported line for line: in order of min, then max, a key
    joins the group before it when its min is at most the greatest max so far,
    so values whose min to max ranges overlap, directly or through others, tie.
    `lower` says a lower value leads. Raises nothing."""
    groups: list[list[str]] = []
    top = -math.inf
    for key, x in sorted(values.items(), key=lambda kv: (kv[1].min, kv[1].max)):
        if groups and x.min <= top:
            groups[-1].append(key)
        else:
            groups.append([key])
        top = max(top, x.max)
    return groups if lower else groups[::-1]


_LeadCells = list[tuple[CellRow, list[RunRecord]]]
"""The cells of one level of a `lead_map` row, each with its records."""


def _lead_map(
    cells: Sequence[CellRow],
    groups: Mapping[tuple[Any, ...], Sequence[PhaseRow]],
    by_id: Mapping[str, RunRecord],
    raws: Mapping[str, Mapping[str, list[Any]]],
    scaling: Sequence[AgentScalingRow],
) -> list[LeadMapRow]:
    """Return one row per metric of each sweep of each profile of the
    `agent.session` steady cells of `cells` on shared targets, outside
    `LOCAL_FS`, that two or more shared targets ran: `latency_p50_ns`, and
    `ops_per_s_per_node` when the profile has no think time. A profile is the
    `_pair_key` profile without the run, so the same job in two runs shares
    it. An `agents` sweep holds the 1-rank 1-node cells by `agents_per_rank`,
    and a `nodes` sweep the cells with 1 rank per node at one `agents_per_rank`
    by node count, when it has two node counts. Node-local cells are the
    controls of `agent_cost` and are never ranked. Rows are sorted by phase,
    sweep, agents per node, and profile, the latency row first. `groups`,
    `by_id`, and `raws` are as `_agent_cost` reads them."""
    sweeps: dict[
        tuple[str, Literal["agents", "nodes"], int | None, str], dict[int, _LeadCells]
    ] = {}
    for c in cells:
        rows = groups.get(group_key(c), [])
        if c.scenario != "agent.session" or not rows or c.fs_type in LOCAL_FS:
            continue
        records = [by_id[row.run_id] for row in rows]
        # An empty run map leaves the run out of the profile.
        key = _pair_key(records[0], {}, c.phase)
        if c.world_size == c.num_nodes == 1:
            agents = sweeps.setdefault((c.phase, "agents", None, key.profile), {})
            agents.setdefault(key.agents_per_rank, []).append((c, records))
        if c.world_size == c.num_nodes:
            nodes = sweeps.setdefault(
                (c.phase, "nodes", key.agents_per_rank, key.profile), {}
            )
            nodes.setdefault(c.num_nodes, []).append((c, records))
    out = []
    for (phase, sweep, per_node, profile), levels in sweeps.items():
        systems = sorted(
            {c.target_label for found in levels.values() for c, _ in found}
        )
        if len(systems) < 2 or (sweep == "nodes" and len(levels) < 2):
            continue
        c, records = levels[min(levels)][0]
        held = _held_line(c, records)
        metrics: list[LeadMetric] = ["latency_p50_ns"]
        if not _pauses(records[0]):
            metrics.append("ops_per_s_per_node")
        unit = "agents/node" if per_node is None else f"nodes at {per_node} agents/node"
        for metric in metrics:
            judged = [
                _lead_level(n, levels[n], metric, phase, raws, scaling)
                for n in sorted(levels)
            ]
            out.append(
                LeadMapRow(
                    phase=phase,
                    sweep=sweep,
                    agents_per_node=per_node,
                    profile=profile,
                    held=held.short.removesuffix(
                        f" · effective CPUs {held.effective_cpus}"
                    ),
                    metric=metric,
                    systems=systems,
                    levels=judged,
                    text=_lead_text(judged, metric, unit),
                )
            )
    return sorted(
        out, key=lambda r: (r.phase, r.sweep, r.agents_per_node or 0, r.profile)
    )


def _lead_level(
    level: int,
    found: _LeadCells,
    metric: LeadMetric,
    phase: str,
    raws: Mapping[str, Mapping[str, list[Any]]],
    scaling: Sequence[AgentScalingRow],
) -> LeadLevel:
    """Return the `LeadLevel` of the cells `found` at `level`. Its margin is
    `one system` with fewer than two systems, else `hollow` when `_hollow`
    finds a reason on some cell, else `confounded` when two systems' records
    differ by the rule of the `comparisons` `confounds` with `vary` `["*",
    "clients"]`, a system holds two cells, or a cell's sweep level is
    confounded, in that level's words after `<system>: `, since `confounds`
    does not ask whether an allocation held for the whole phase. As in
    `_paired`, `EFFECTIVE_CPUS_UNKNOWN` is left out when such a level's
    confound starts with `ALLOCATION_UNPROVED`, which already says why. Else
    the margin is `tie` when the best lead group holds two or more cells, else
    `stands` when the ratio is at least `LEAD_MARGIN`, by `stats.below`, else
    `replicate`. A cell without a value of `metric` gives no entry."""
    lower = metric == "latency_p50_ns"
    values = {c.cell: v for c, _ in found if (v := _lead_value(c, metric)) is not None}
    names = {c.cell: c.target_label for c, _ in found}
    order = lead_groups(values, lower)
    swept = [(c, _level(scaling, c)) for c, _ in found]
    hollow = [why for c, lvl in swept for why in _hollow(c.target_label, c, lvl)]
    own = {(c.target_label, lvl.confound) for c, lvl in swept if lvl and lvl.confound}
    differ: set[str] = set()
    for (a, a_records), (b, b_records) in combinations(found, 2):
        if a.target_label == b.target_label:
            differ.add(f"two cells on {a.target_label}")
            continue
        got = confounds(a_records, b_records, {"*", "clients"}, phase, raws)
        differ |= got.differences()
    if any(v.startswith(ALLOCATION_UNPROVED) for _, v in own):
        differ.discard(EFFECTIVE_CPUS_UNKNOWN)
    differ |= {f"{name}: {v}" for name, v in own}
    head: dict[str, Any] = {
        "level": level,
        "entries": [
            LeadEntry(system=names[k], cell=k, value=values[k])
            for g in order
            for k in g
        ],
        "groups": [[names[k] for k in g] for g in order],
        "confounds": sorted(differ),
        "hollow": hollow,
    }
    if len(set(names.values())) < 2:
        return LeadLevel(**head, margin="one system")
    if hollow:
        return LeadLevel(**head, margin="hollow")
    if differ:
        return LeadLevel(**head, margin="confounded")
    if len(order[0]) > 1:
        return LeadLevel(**head, margin="tie")
    best = values[order[0][0]].median
    nexts = [values[k].median for k in order[1]]
    ratio = min(nexts) / best if lower else best / max(nexts)
    return LeadLevel(
        **head,
        leader=names[order[0][0]],
        margin="replicate" if below(ratio, LEAD_MARGIN) else "stands",
        ratio=ratio,
    )


def _lead_value(c: CellRow, metric: LeadMetric) -> Aggregate | None:
    """Return the step p50 of `c`, or its steps per second per node, None for
    a cell without a step p50."""
    if metric == "latency_p50_ns":
        return c.latency_p50_ns
    rate, n = c.ops_per_s, c.num_nodes
    assert rate is not None  # every phase row has a rate
    return Aggregate(median=rate.median / n, min=rate.min / n, max=rate.max / n)


def _lead_text(levels: Sequence[LeadLevel], metric: LeadMetric, unit: str) -> str:
    """Return the line that states `levels` read in `unit`: each run of levels
    with the same order, one system that leads alone or a tie, then each
    crossover, between the last level of one system and the first level of
    the next, with the levels between that no system leads and the untested
    doublings between. A level whose margin is `one system` or `hollow` has
    no order, so it ends a run and is named by its margin. When a level is
    confounded, the line says on which system the medians are lower or
    higher, not which system leads, and ends with every confound."""
    lower = metric == "latency_p50_ns"
    noun, better = ("step p50", "lower") if lower else ("steps/s per node", "higher")
    holes = ("one system", "hollow")
    if all(lvl.margin in holes for lvl in levels):
        return f"{better} {noun}: no level has two solid systems"
    confounded = any(lvl.margin == "confounded" for lvl in levels)
    tie, on = ("ranges overlap", f"{better} on ") if confounded else ("tie", "")
    runs: list[tuple[str | None, str, list[int]]] = []
    for lvl in levels:
        leader: str | None = None
        word: str = tie
        if lvl.margin in holes:
            word = lvl.margin
        elif len(lvl.groups[0]) == 1:
            leader = lvl.groups[0][0]
            word = f"{on}{leader}"
        if runs and runs[-1][:2] == (leader, word):
            runs[-1][2].append(lvl.level)
        else:
            runs.append((leader, word, [lvl.level]))
    parts = [f"{word} at {_span_text(ns)}" for _, word, ns in runs]
    tested = {lvl.level for lvl in levels}
    crossings = []
    last: tuple[str, int] | None = None
    between: list[str] = []
    for (leader, _, ns), part in zip(runs, parts, strict=True):
        if leader is None:
            between.append(part)
            continue
        if last is not None and last[0] != leader:
            gap = [n for n in _doublings(last[1], ns[0]) if n not in tested]
            notes = between + ([f"{', '.join(map(str, gap))} not run"] if gap else [])
            paren = f" ({'; '.join(notes)})" if notes else ""
            cross = "medians cross" if confounded else "crossover"
            crossings.append(f"{cross} between {last[1]} and {ns[0]} {unit}{paren}")
        last, between = (leader, ns[-1]), []
    head = f"{noun} medians" if confounded else f"{better} {noun}"
    text = f"{head}: {', '.join(parts)} {unit}" + "".join(f"; {c}" for c in crossings)
    if confounded:
        found = sorted(
            {c for lvl in levels if lvl.margin == "confounded" for c in lvl.confounds}
        )
        text += f"; not a lead: {'; '.join(found)}"
    return text


def lead_answer(row: LeadMapRow) -> list[str]:
    """Return the lines of the text report's lead map section for `row`: a head
    line with its phase, metric, sweep, and which way leads, its held line,
    one line per level with its entries in lead order, each with its median
    and its min to max, and its margin, then its `text`. Raises nothing."""
    lower = row.metric == "latency_p50_ns"
    noun = "step p50" if lower else "steps/s per node"
    same = (
        "agents per node"
        if row.agents_per_node is None
        else f"node count at {row.agents_per_node} agents/node"
    )
    way = "lower" if lower else "higher"
    head = f"lead map: agent.session {row.phase}, {noun} at the same {same}"
    lines = [f"{head} ({way} leads)", row.held]
    fmt = partial(lead_value_text, row)
    for lvl in row.levels:
        name = (
            f"{lvl.level} {'agent' if lvl.level == 1 else 'agents'}/node"
            if row.agents_per_node is None
            else f"{lvl.level} {'node' if lvl.level == 1 else 'nodes'}"
        )
        entries = ", ".join(
            f"{e.system} {fmt(e.value.median)} ({fmt(e.value.min)} to {fmt(e.value.max)})"
            for e in lvl.entries
        )
        lines.append(f"{name}: {entries}; {margin_text(lvl)}")
    return [*lines, row.text]


def lead_value_text(row: LeadMapRow, value: float) -> str:
    """Return `value` of the metric of `lead_map` row `row` in its unit."""
    if row.metric == "latency_p50_ns":
        return format_duration(value)
    return format_op_rate(value, "steps/s")


def margin_text(lvl: LeadLevel) -> str:
    """Return the margin of lead map level `lvl` in words, as the text report's
    level line, the evidence page, and a lead map cell's tooltip give it: the
    leader and its ratio against `LEAD_MARGIN`, or why no system leads. Raises
    nothing."""
    margin = f"{float(LEAD_MARGIN):g}x"
    if lvl.margin == "stands":
        return f"{lvl.leader} leads (stands: {lvl.ratio:.3g}x, margin {margin})"
    if lvl.margin == "replicate":
        return f"{lvl.leader} leads (replicate: {lvl.ratio:.3g}x, under the {margin} margin)"
    if lvl.margin == "tie":
        return "no lead: the min-max ranges overlap"
    if lvl.margin == "confounded":
        return f"no lead: {'; '.join(lvl.confounds)}"
    if lvl.margin == "hollow":
        return f"no lead: hollow ({'; '.join(lvl.hollow)})"
    return "no lead: one system"


def _calls_per_op(p: PhaseRecord, op: str) -> float | None:
    """Return the NFS calls of `op` that every `client` entry of `p` counts over
    the ops of `p`, None when no entry counted calls, as off NFS, no op ran, or
    an entry counts no RPCs (`rpcs_counted`), as for a node whose per-op
    counters fell, since its calls would be missing from the sum."""
    counted = [c.calls for c in p.client or [] if c.calls is not None]
    if not counted or not p.ops or not rpcs_counted(p.client):
        return None
    return sum(calls[op].ops for calls in counted if op in calls) / p.ops


def _scaling_repeat(
    row: PhaseRow, r: RunRecord, raws: Mapping[str, Mapping[str, list[Any]]]
) -> ScalingRepeat:
    """Return the `judge_scaling` repeat of a steady `phases` row of `r`. It is
    `ok` only when every rank's raw file lists every agent and no agent hit the
    cap, `violated` when a promised check of `r` has a violation, `degraded`
    when the phase's timing is, `busy` when `r`'s client was not idle, and
    `exhausted` when the phase ran out of work."""
    p = _record_phase(r, row)
    docs = _raw_docs(raws, r, p)
    caveats = phase_caveats(p)
    slots = _raw_slots(raws, r, p)
    busy_rate, progress, idle = _busy(docs, p.wall_ns) or (None, None, 0)
    histogram = p.latency.histogram
    limits = [None if d is None else d.get("cpu") for d in slots]
    return ScalingRepeat(
        rate=row.ops_per_s,
        p99_ns=row.latency_p99_ns,
        slowest_ratio=_slowest_ratio(docs),
        ok=not _missing_ranks(raws, r, p) and not _cap_hit(r, docs),
        agents=r.params.get("agents_per_rank", 1) * r.ranks.world_size,
        resolution=_resolution(docs),
        violated=any(c.promised and c.violations > 0 for c in r.semantics),
        degraded="degraded timing" in caveats,
        busy=r.client_idle is False,
        exhausted="work exhausted" in caveats,
        cpus=known_allocation(slots),
        unproved=_allocation_gap(limits),
        client=None
        if client_facts_gap(r)
        else frozenset(
            tuple(getattr(f, k) for k in CLIENT_FACTS) for f in r.node_facts or []
        ),
        bound=hidden_bounds(limits),
        throttled_local_us=_throttled_local([d for _, d in docs]),
        policy=policy_gap(limits),
        busy_rate=busy_rate,
        progress_ratio=progress,
        idle=idle,
        histogram=None if histogram is None else histogram.counts,
        record=r,
    )


def _planned_sweep(
    job: PlannedJob, sweep: Literal["agents", "nodes"], run: str | None
) -> str:
    """Return the key of the sweep `sweep` that the JobSpec of `job` belongs to
    within its plan job, target, and run `run`: the JobSpec with its job id and
    repeat blanked and with what `sweep` varies blanked: `agents_per_rank` for
    `agents`, and the rank count for `nodes`."""
    spec = job.spec.model_dump(mode="json", exclude={"job_id", "repeat_index"})
    if sweep == "agents":
        spec["params"] = {**spec["params"], "agents_per_rank": None}
    else:
        spec["ranks"] = None
    key = [sweep, job.job, job.target, spec, run]
    return json.dumps(key, sort_keys=True, separators=(",", ":"))


def _sweep_key(
    r: RunRecord, sweep: Literal["agents", "nodes"], run: str | None, exports: bool
) -> str:
    """Return the `_cell` key of `r` with what `sweep` varies blanked:
    `agents_per_rank` for `agents`, the rank and node counts for `nodes`."""
    if sweep == "agents":
        blank = r.model_copy(update={"params": {**r.params, "agents_per_rank": None}})
    else:
        ranks = r.ranks.model_copy(update={"world_size": 0, "num_nodes": 0})
        blank = r.model_copy(update={"ranks": ranks})
    return _cell(blank, run, exports)


def slow_node(rate: float, median: float) -> bool:
    """Whether a node's `rate` is below `SLOW_NODE_RATIO` of `median`, the median
    of the rates it is compared with, by `stats.below`. The `nodes` table and the
    sweep table of `prism report` both read it, so both mark the same nodes.
    Raises nothing."""
    return below(rate, SLOW_NODE_RATIO * Fraction(median))


_MAX_TABLE_NODES = 32
"""The most nodes a phase shows in the per-node and client causes tables."""


def node_rates(
    per_rank: Sequence[PerRankRecord], moved_bytes: bool
) -> dict[int, float]:
    """Return each node's own rate over `per_rank`, a phase's per-rank shares, by
    node: the sum of its ranks' `bytes` over their largest `duration_ns`, per second
    (docs/summary.md, `nodes`). A phase that moved no bytes, `moved_bytes` false,
    such as `metadata.create`, sums `ops` in place of `bytes`, so it gets an ops
    rate. Raises nothing for a valid record."""
    groups: dict[int, list[PerRankRecord]] = {}
    for rank in per_rank:
        groups.setdefault(rank.node, []).append(rank)
    return {
        node: sum(r.bytes if moved_bytes else r.ops for r in group)
        * 10**9
        / max(r.duration_ns for r in group)
        for node, group in sorted(groups.items())
    }


def _shown_nodes(nodes: set[int], rates: Mapping[int, float] | None) -> list[int]:
    """Return all nodes in number order when they fit in `_MAX_TABLE_NODES`.
    Otherwise return the `_MAX_TABLE_NODES` slowest by `rates`, with nodes
    without rates last and ties by node number, or the `_MAX_TABLE_NODES`
    lowest-numbered when `rates` is None, as for a failed phase."""
    if len(nodes) <= _MAX_TABLE_NODES or rates is None:
        return sorted(nodes)[:_MAX_TABLE_NODES]
    by_rate = sorted(nodes, key=lambda n: (rates.get(n, float("inf")), n))
    return by_rate[:_MAX_TABLE_NODES]


def _shown_nodes_text(nodes: Collection[int], rates: Mapping[int, float] | None) -> str:
    """Describe the nodes that `_shown_nodes` picked with `rates`. With `rates`
    None, the text is "the 32 lowest-numbered" for 32 nodes. Other examples are
    "the 32 slowest", "the 20 slowest and 12 nodes without a rate",
    "the 31 slowest and 1 node without a rate", and "32 nodes without a rate"."""
    if rates is None:
        return f"the {len(nodes)} lowest-numbered"
    rated = sum(node in rates for node in nodes)
    without_rate = len(nodes) - rated
    parts = []
    if rated:
        parts.append(f"the {rated} slowest")
    if without_rate:
        noun = "node" if without_rate == 1 else "nodes"
        parts.append(f"{without_rate} {noun} without a rate")
    return " and ".join(parts)


StragglerRatioBasis = Literal["duration", "ops", "rate"]


def straggler_ratio_basis(phase: PhaseWindow, *, fio: bool) -> StragglerRatioBasis:
    """Return the basis of new records' straggler ratios and the summary's rank loads."""
    if fio:
        return "rate"
    return "duration" if fixed_work(phase) else "ops"


def recorded_straggler_ratio_basis(
    phase: PhaseRow, ranks: Sequence[RankRow]
) -> StragglerRatioBasis:
    """Return the basis for the stored ratio shown on a rank spread or stragglers chart.

    Identify older fixed-work stonewalls by the same comparison as
    `plan.evaluate.op_count_straggler`. Their rank loads already use durations.
    """
    basis = straggler_ratio_basis(phase, fio=phase.latency_method == "fio_histogram")
    if basis == "duration" and stored_op_count_straggler(
        phase, phase.straggler_ratio, (r.load_ratio for r in ranks)
    ):
        return "ops"
    return basis


def load_ratios(phase: PhaseRecord) -> list[float]:
    """Return each rank's load in `phase`, in `per_rank` order, higher meaning
    slower. A fio phase gives its `fio_loads`, any other phase that did
    `fixed_work` its `fixed_work_loads`, and any other stonewall phase its
    `stonewall_loads`. The largest equals the phase's `straggler_ratio`
    (docs/metrics.md), except in a record of fio.job version 6 or below, whose
    `straggler_ratio` compares durations, and in a record written before the runner
    stored the duration ratio for a stonewall phase whose every rank ended before
    the stonewall, which keeps the ops ratio there (`op_count_straggler` in
    plan/evaluate.py). Raises nothing for a valid record."""
    basis = straggler_ratio_basis(phase, fio=phase.latency.method == "fio_histogram")
    if basis == "rate":
        return fio_loads([(r.duration_ns, r.bytes, r.ops) for r in phase.per_rank])
    if basis == "duration":
        return fixed_work_loads([(r.duration_ns, r.ops) for r in phase.per_rank])
    return stonewall_loads([r.ops for r in phase.per_rank])


def _phase_keys(keys: dict[str, Any], p: PhaseRecord, repeat: int) -> dict[str, Any]:
    """Return the `_PhaseKeys` fields of phase `p` of the record with `keys`."""
    return {
        "run_id": keys["run_id"],
        "cell": keys["cell"],
        "phase": p.name,
        "role": p.role,
        "pass_": p.pass_,
        "sweep_nodes": p.sweep_nodes,
        "repeat": repeat,
    }


def _rank_rows(r: RunRecord, keys: dict[str, Any], repeat: int) -> list[RankRow]:
    hosts = dict(enumerate(r.ranks.node_hosts))
    return [
        RankRow(
            **_phase_keys(keys, p, repeat),
            **rank.model_dump(),
            host=hosts.get(rank.node),
            load_ratio=ratio,
        )
        for p in _measured(r)
        for rank, ratio in zip(p.per_rank, load_ratios(p))
    ]


def _second_rows(r: RunRecord, keys: dict[str, Any], repeat: int) -> list[SecondRow]:
    """Return the full seconds of the measured phases of `r`, in phase order."""
    return [
        SecondRow(**_phase_keys(keys, p, repeat), second=k, bytes=b)
        for p in _measured(r)
        for k, b in enumerate(p.bytes_per_s[: p.wall_ns // 10**9])
    ]


def _interval_rows(
    r: RunRecord, keys: dict[str, Any], repeat: int
) -> list[IntervalRow]:
    """Return the full intervals of the measured phases of `r`, in phase order."""
    rows = []
    for p in _measured(r):
        s = p.intervals
        if s is None:
            continue
        rows += [
            IntervalRow(
                **_phase_keys(keys, p, repeat),
                interval=k,
                width_ns=s.width_ns,
                ops=s.ops[k],
                bytes=s.bytes[k],
                errors=sum(c[k] for c in s.errors.values()),
                latency_p50_ns=s.latency_p50_ns[k],
                latency_p99_ns=s.latency_p99_ns[k],
            )
            for k in range(p.wall_ns // s.width_ns)
        ]
    return rows


def _slow_op_rows(r: RunRecord, keys: dict[str, Any], repeat: int) -> list[SlowOpRow]:
    return [
        SlowOpRow(**_phase_keys(keys, p, repeat), **op.model_dump())
        for p in _measured(r)
        for op in p.slow_ops or []
    ]


def _metric_rows(r: RunRecord, keys: dict[str, Any], repeat: int) -> list[MetricRow]:
    """Return the `metrics` rows of the measured phases of `r`, in phase order: per
    phase its latency, of each direction too, then its per-second rate when it
    moved bytes and its median op, or its one op, takes at most `SECOND_NS`, then
    for each of its `rate_metrics` its per-interval rate when it moved bytes or did
    ops and its median op takes at most `width_ns`, and its per-rank rate over the
    ranks that moved bytes or did ops."""
    rows = []
    for p in _measured(r):
        scenario = phase_scenario(r, p)
        head = {
            **_phase_keys(keys, p, repeat),
            "cell_label": keys["cell_label"],
            "scenario": scenario,
            "target_label": keys["target_label"],
            "world_size": _role_world_size(r, p),
            "num_nodes": keys["num_nodes"],
            "params": _role_params(r, p),
            "direction": "all",
        }
        lat = [("all", p.latency)] + [
            (d, x.latency) for d, x in sorted((p.directions or {}).items())
        ]
        for direction, latency in lat:
            rows += _latency_rows({**head, "direction": direction}, latency)
        seconds = p.bytes_per_s[: p.wall_ns // SECOND_NS]
        median = median_op_ns(p.latency.p50_ns, p.latency.max_ns)
        if p.bytes and seconds and median is not None and median <= SECOND_NS:
            rows += _stat_rows(head, "rate_per_second", "B/s", seconds)
        for metric in rate_metrics(scenario):
            by_bytes = metric == "throughput_bps"
            per_interval, per_rank, unit = _RATE_FAMILIES[metric]
            rows += _stat_rows(head, per_interval, unit, _interval_rates(p, metric))
            rates = [
                (x.bytes if by_bytes else x.ops) * SECOND_NS / x.duration_ns
                for x in p.per_rank
                if (x.bytes if by_bytes else x.ops) and x.duration_ns
            ]
            rows += _stat_rows(head, per_rank, unit, rates)
    return rows


_RATE_FAMILIES: dict[
    Literal["throughput_bps", "ops_per_s"],
    tuple[MetricFamily, MetricFamily, Literal["B/s", "ops/s"]],
] = {
    "throughput_bps": ("rate_per_interval", "rate_per_rank", "B/s"),
    "ops_per_s": ("ops_per_interval", "ops_per_rank", "ops/s"),
}
"""The `metrics` interval family, rank family, and unit of each rate."""


UnrankedReason = Literal[
    "the phase did no ops",
    "the phase moved no bytes",
    "not recorded",
    "the median op takes longer than an interval",
]
"""Each reason a phase ranks no intervals, in the order `unranked_reason` tests
them."""


def unranked_reason(
    metric: Literal["throughput_bps", "ops_per_s"],
    ops: int,
    nbytes: int,
    p50_ns: int | None,
    max_ns: int | None,
    width_ns: int,
) -> UnrankedReason | None:
    """Return why the summary ranks no intervals of width `width_ns` for rate
    `metric` of a phase of `ops` ops and `nbytes` bytes whose op latency has p50
    `p50_ns` and max `max_ns`, or None when it ranks them. An op whose median, by
    `median_op_ns`, takes longer than an interval spreads its bytes over the
    intervals it spans and counts in the last one (docs/metrics.md, `intervals`).
    Raises nothing."""
    median = median_op_ns(p50_ns, max_ns)
    if not ops:
        return "the phase did no ops"
    if metric == "throughput_bps" and not nbytes:
        return "the phase moved no bytes"
    if median is None:
        return "not recorded"
    if median > width_ns:
        return "the median op takes longer than an interval"
    return None


def _interval_rates(
    p: PhaseRecord, metric: Literal["throughput_bps", "ops_per_s"]
) -> list[float]:
    """Return the bytes of each full interval of `p` over `width_ns` as B/s for
    `throughput_bps`, or its ops as ops/s for `ops_per_s`. The list is empty when
    `p` has no `intervals` or `unranked_reason` gives a reason."""
    s = p.intervals
    by_bytes = metric == "throughput_bps"
    if s is None or unranked_reason(
        metric, p.ops, p.bytes, p.latency.p50_ns, p.latency.max_ns, s.width_ns
    ):
        return []
    counts = (s.bytes if by_bytes else s.ops)[: p.wall_ns // s.width_ns]
    return [c * SECOND_NS / s.width_ns for c in counts]


def _latency_rows(head: dict[str, Any], latency: LatencyRecord) -> list[MetricRow]:
    """Return the latency rows of one phase or direction: the record's own min,
    mean, percentiles, and max, each one it has."""
    found: list[tuple[Statistic, float | None]] = [
        ("min", latency.min_ns),
        ("p50", latency.p50_ns),
        ("p90", latency.p90_ns),
        ("p99", latency.p99_ns),
        ("p99.9", latency.p999_ns),
        ("max", latency.max_ns),
        ("mean", latency.mean_ns),
    ]
    return [
        MetricRow(
            **head,
            family="latency",
            statistic=k,
            value=v,
            unit="ns",
            n=latency.n,
            open_from_ns=latency.open_from_ns if k in PERCENTILE_FLOORS else None,
        )
        for k, v in found
        if v is not None
    ]


def _stat_rows(
    head: dict[str, Any],
    family: MetricFamily,
    unit: Literal["ns", "B/s", "ops/s"],
    values: Sequence[float],
) -> list[MetricRow]:
    """Return the min, the `PERCENTILE_FLOORS` percentiles that `values` has
    enough samples for, the max, and the mean of `values`, none when empty."""
    if not values:
        return []
    ranked, n = sorted(values), len(values)
    found: list[tuple[Statistic, float]] = [("min", ranked[0])]
    found += _percentiles(ranked).items()
    found += [("max", ranked[-1]), ("mean", statistics.fmean(ranked))]
    return [
        MetricRow(**head, family=family, statistic=k, value=v, unit=unit, n=n)
        for k, v in found
    ]


def _percentiles(values: Sequence[float]) -> dict[Statistic, float]:
    """Return the nearest-rank `PERCENTILE_FLOORS` percentiles that `values` has
    enough samples for."""
    ranked, n = sorted(values), len(values)
    return {
        k: ranked[math.ceil(q * n) - 1]
        for k, (q, floor) in PERCENTILE_FLOORS.items()
        if n >= floor
    }


def _node_rows(r: RunRecord, keys: dict[str, Any], repeat: int) -> list[NodeRow]:
    """Return the node rows of the measured phases of `r`, in phase and node order.
    The sub-phases of one `node_sweep` phase name share one median."""
    measured = _measured(r)
    hosts = dict(enumerate(r.ranks.node_hosts))
    rates = [node_rates(p.per_rank, p.bytes > 0) for p in measured]
    shared = {h for h, k in Counter(hosts.values()).items() if k > 1}
    labels = {n: f"{h} node{n}" if h in shared else h for n, h in hosts.items()}
    rows = []
    for p, by_node, median in zip(measured, rates, _node_medians(measured, rates)):
        ranks_by_node: dict[int, list[PerRankRecord]] = {}
        for rank in p.per_rank:
            ranks_by_node.setdefault(rank.node, []).append(rank)
        for node, rate in by_node.items():
            mine = ranks_by_node[node]
            rows.append(
                NodeRow(
                    **_phase_keys(keys, p, repeat),
                    node=node,
                    host=hosts.get(node),
                    label=labels.get(node, f"node {node}"),
                    bytes=sum(rank.bytes for rank in mine),
                    ops=sum(rank.ops for rank in mine),
                    rate=rate,
                    vs_median=rate / median if median else None,
                    below_ratio=slow_node(rate, median),
                    sweep=p.sweep_nodes is not None,
                )
            )
    return rows


def _node_medians(
    measured: Sequence[PhaseRecord], rates: Sequence[dict[int, float]]
) -> list[float]:
    """Return the median of each phase's node `rates`, pooled over the sub-phases of
    one `node_sweep` phase name."""
    pools: dict[str, list[float]] = {}
    for p, by_node in zip(measured, rates):
        if p.sweep_nodes is not None:
            pools.setdefault(p.name, []).extend(by_node.values())
    return [
        statistics.median(
            list(by_node.values()) if p.sweep_nodes is None else pools[p.name]
        )
        for p, by_node in zip(measured, rates)
    ]


class _Pair(NamedTuple):
    """Two cells of one benchmark and phase to compare, with the criterion's
    `vary`, `metric`, and `timing`."""

    base: CellRow
    mine: CellRow
    vary: list[str]
    metric: str | None
    timing: Literal["good", "any"]


_Repeat = tuple[RunRecord | None, float | None]
"""One repeat that `_rejected` judges: its selected record, None when it has none,
and the `qos_cap_bps` to judge its neighbor against, None for the cap it ran
under."""


class _Claim(NamedTuple):
    """One pair's claim on an A/B row: whether the row is its criterion's metric,
    its confounds, and its criterion's `timing`."""

    owns: bool
    confounds: list[str]
    timing: Literal["good", "any"]


def _comparisons(
    pairs: Sequence[_Pair],
    phases: Sequence[PhaseRow],
    arms: dict[str, list[tuple[int, RunRecord]]],
    plan: QualificationPlan | None,
    judged: dict[str, list[_Repeat]],
    raws: Mapping[str, Mapping[str, list[Any]]],
) -> list[ComparisonRow]:
    """Return the A/B rows of the `_pairs` cells `pairs`, aggregates of `phases`,
    whose selected `ok` records with their repeats are `arms[cell]` and raw docs
    `raws`, sorted by baseline, target, label, and phase. `judged[cell]` holds the repeats whose
    rejections give a side's reasons. Each pair compares its `_pair_metrics`.
    A row's reasons judge its repeats with the `timing` of the criteria whose
    `metric` it is, `any` only when all of them say `any`, else `good`."""
    # A cell's aggregate drops null values, so a side counts only the repeats that
    # have the metric, as `evaluate` judges no criterion a repeat lacks.
    have = _valued_repeats(phases)
    labels = _labels([pair.base for pair in pairs], arms)
    sides: dict[tuple[str, str, str, str], tuple[CellRow, CellRow]] = {}
    claims: dict[tuple[str, str, str, str], list[_Claim]] = {}
    for base, mine, vary, metric, timing in pairs:
        found = _confounds(arms[mine.cell], arms[base.cell], vary, base.phase, raws)
        for m in _pair_metrics(base, mine, metric):
            key = (base.cell, mine.cell, base.phase, m)
            sides.setdefault(key, (base, mine))
            claims.setdefault(key, []).append(_Claim(m == metric, found, timing))
    out = []
    for key, (base, mine) in sides.items():
        m = key[3]
        owned = [c.timing for c in claims[key] if c.owns]
        strict = not owned or "good" in owned
        reasons = [
            [
                *unsettled_words(c),
                *_rejected(judged[c.cell], c.phase, m, "good" if strict else "any"),
            ]
            for c in (base, mine)
        ]
        repeats = [have[group_key(c) + (m,)] for c in (base, mine)]
        interleaved = plan is not None and _interleaved(
            arms[base.cell], arms[mine.cell]
        )
        row = _ab_row(base, mine, m, labels[base.cell], repeats, interleaved, reasons)
        out.append(row.model_copy(update={"confounds": _claimed(claims[key])}))
    return sorted(out, key=lambda r: (r.baseline, r.target, r.cell_label, r.phase))


def _judged_repeats(
    found: Mapping[str, Sequence[RunRecord]],
    arms: dict[str, list[tuple[int, RunRecord]]],
    planned: Sequence[PlannedJob],
) -> dict[str, list[_Repeat]]:
    """Return the repeats of each cell of `arms`, by cell. Without a plan they are
    the cell's selected `ok` records. With one, they are every repeat of the
    JobSpecs of the cell's records, with the last of its records in `found`, as
    `evaluate.planned_records` gives them, of any status, and its JobSpec's
    neighbor cap, as `evaluate` judges a cell, and then each record of the cell
    that no JobSpec planned."""
    if not planned:
        return {cell: [(r, None) for _, r in arm] for cell, arm in arms.items()}
    # The JobSpecs of one cell differ only in `job_id` and `repeat_index`.
    cells: dict[str, dict[str, JobSpec]] = {}
    for p in planned:
        key = p.spec.model_dump_json(exclude={"job_id", "repeat_index"})
        cells.setdefault(key, {})[p.spec.job_id] = p.spec
    judged = {}
    for cell, arm in arms.items():
        ids = {r.job_id for _, r in arm}
        specs = {i: s for c in cells.values() if c.keys() & ids for i, s in c.items()}
        judged[cell] = [
            (
                found[i][-1] if found[i] else None,
                None if s.neighbor is None else s.neighbor.qos_cap_bps,
            )
            for i, s in specs.items()
        ]
        judged[cell] += [(r, None) for _, r in arm if r.job_id not in specs]
    return judged


def _pairs(
    cells: Sequence[CellRow],
    arms: dict[str, list[tuple[int, RunRecord]]],
    plan: QualificationPlan | None,
    planned: Sequence[PlannedJob],
    renames: Mapping[str, str],
    label_runs: Mapping[str, str],
    label_entries: Mapping[str, tuple[str, ...]],
    names: Sequence[str],
) -> list[_Pair]:
    """Return the cell pairs to compare: `judged_cells` of one benchmark."""
    judged = judged_cells(cells)
    bench = {cell: _bench(arm[0][1]) for cell, arm in arms.items()}
    if plan is None:
        return _default_pairs(judged, bench, label_runs, label_entries, names)
    return _criterion_pairs(judged, bench, arms, plan, planned, renames)


def _cell_pairs(
    cells: Sequence[CellRow],
    arms: dict[str, list[tuple[int, RunRecord]]],
    raws: Mapping[str, Mapping[str, list[Any]]],
    label_runs: Mapping[str, str],
    names: Sequence[str],
) -> list[CellPairRow]:
    """Return the `CellPairRow` of each two `judged_cells` of `cells` of one
    scenario and phase at one placement on two target labels whose params read
    alike: each param of their `phase_params` has one `param_label` in both, a
    param that one of them lacks reading `NOT_SET`. So two such cells of one
    part of the graphs page in which `chart_rules.moved` names no param have a
    row, and two cells that ran other work, such as `files_per_rank` 100 and
    101, have none. The cells' selected `ok` records with their repeats are
    `arms[cell]` and raw docs `raws`. `label_runs` names the run of each target
    label, "" outside runs, and `names` holds the runs in `--run` order, which
    orders the two cells of a pair as `_default_pairs` orders a baseline and
    its target."""
    place = {name: i for i, name in enumerate(names)}
    groups: dict[tuple[Any, ...], list[CellRow]] = {}
    for c in judged_cells(cells):
        _, params = phase_params(c, arms[c.cell][0][1])
        held = frozenset(
            (k, text)
            for k, v in params.items()
            if (text := param_label(k, v)) != NOT_SET
        )
        key = (c.scenario, c.phase, c.world_size, c.num_nodes, held)
        groups.setdefault(key, []).append(c)
    out = []
    for group in groups.values():
        group.sort(
            key=lambda c: (place.get(label_runs[c.target_label], 0), c.target_label)
        )
        for base, mine in combinations(group, 2):
            if base.target_label == mine.target_label:
                continue
            found = _confounds(arms[mine.cell], arms[base.cell], [], base.phase, raws)
            out.append(
                CellPairRow(
                    baseline_cell=base.cell,
                    target_cell=mine.cell,
                    phase=base.phase,
                    confounds=found,
                )
            )
    return out


def judged_cells(cells: Sequence[CellRow]) -> list[CellRow]:
    """Return the cells a comparison judges: `all` phases, not a neighbor's, and
    not a quiet pass, so one per cell and phase. Raises nothing."""
    return [
        c
        for c in cells
        if c.direction == "all"
        and c.role != "neighbor"
        and c.pass_ in (None, "contended")
    ]


def _valued_repeats(phases: Sequence[PhaseRow]) -> Counter[tuple[Any, ...]]:
    """Count the rows with a value of each metric, per cell group."""
    return Counter(
        (*group_key(p), m)
        for p in phases
        if p.sweep_nodes is None
        for m in _CELL_METRICS
        if getattr(p, m) is not None
    )


def _default_pairs(
    judged: Sequence[CellRow],
    bench: dict[str, str],
    label_runs: Mapping[str, str],
    label_entries: Mapping[str, tuple[str, ...]],
    names: Sequence[str],
) -> list[_Pair]:
    """Pair each benchmark's baseline with the targets with the same renamed
    entries across runs. When labels are run names alone, or outside runs,
    every target pairs. `names` holds the runs in `--run` order, so the baseline
    is the first run's target, or outside runs the first label."""
    place = {name: i for i, name in enumerate(names)}
    pairs = []
    for by_target in _by_bench(judged, bench):
        same: dict[tuple[str, ...], list[str]] = {}
        for t in sorted(by_target, key=lambda t: (place.get(label_runs[t], 0), t)):
            run = label_runs[t]
            entries = label_entries[t] if run and t != run else ()
            same.setdefault(entries, []).append(t)
        for first, *rest in same.values():
            pairs += [
                _Pair(by_target[first], by_target[t], [], None, "good") for t in rest
            ]
    return pairs


def _criterion_pairs(
    judged: Sequence[CellRow],
    bench: dict[str, str],
    arms: dict[str, list[tuple[int, RunRecord]]],
    plan: QualificationPlan,
    planned: Sequence[PlannedJob],
    renames: Mapping[str, str],
) -> list[_Pair]:
    """Pair each `baseline_target` criterion's baseline with its job's target,
    each named as `renames` names it in the cells."""
    job_cells = _job_cells(arms, planned)
    targets = {j.name: plan_target_label(j.target, renames) for j in plan.jobs}
    pairs = []
    for crit in plan.criteria:
        if crit.baseline_target is None:
            continue
        own = targets[crit.job]
        cells = job_cells.get(crit.job, set())
        in_job = [c for c in judged if c.cell in cells and c.phase == crit.phase]
        metric = crit.metric.replace(".", "_")
        for by_target in _by_bench(in_job, bench):
            base = by_target.get(
                renames.get(crit.baseline_target, crit.baseline_target)
            )
            mine = by_target.get(own)
            if base and mine:
                pairs.append(_Pair(base, mine, crit.vary, metric, crit.timing))
    return pairs


def _job_cells(
    arms: dict[str, list[tuple[int, RunRecord]]], planned: Sequence[PlannedJob]
) -> dict[str, set[str]]:
    """Return the cells of each plan job's JobSpecs, by job name."""
    # Jobs that share a baseline target share its JobSpecs and their job_ids,
    # so a baseline cell belongs to every such job, not to one record's `job`.
    cell_of = {r.job_id: cell for cell, arm in arms.items() for _, r in arm}
    cells: dict[str, set[str]] = {}
    for p in planned:
        if p.spec.job_id in cell_of:
            cells.setdefault(p.job, set()).add(cell_of[p.spec.job_id])
    return cells


def rate_metric(
    scenario: str, op_bytes: float | None = None
) -> Literal["throughput_bps", "ops_per_s"]:
    """Return the rate that judges a phase of `scenario` whose mean op moves
    `op_bytes`: `ops_per_s` for a scenario outside `BYTE_RATES`, whether or not
    its ops move bytes, and for one of `IO_RATES` whose mean op is under
    `IOPS_OP_BYTES`, as a 4 KiB fio section is, else `throughput_bps`."""
    small = op_bytes is not None and op_bytes < IOPS_OP_BYTES
    if not scenario.startswith(BYTE_RATES) or (small and scenario.startswith(IO_RATES)):
        return "ops_per_s"
    return "throughput_bps"


def rate_metrics(scenario: str) -> list[Literal["throughput_bps", "ops_per_s"]]:
    """Return the rates a phase of `scenario` reports: both for `IO_RATES`, else
    its one `rate_metric`."""
    if scenario.startswith(IO_RATES):
        return ["throughput_bps", "ops_per_s"]
    return [rate_metric(scenario)]


def _pair_metrics(base: CellRow, mine: CellRow, metric: str | None) -> list[str]:
    """Return the metrics two paired cells compare, skipping nulls."""
    metrics = [base.rate_metric, "latency_p50_ns", "latency_p90_ns", "latency_p99_ns"]
    if metric in _CELL_METRICS:
        metrics.append(metric)
    return [
        m
        for m in dict.fromkeys(metrics)
        if getattr(base, m) is not None and getattr(mine, m) is not None
    ]


def _ab_row(
    base: CellRow,
    mine: CellRow,
    metric: str,
    label: str,
    repeats: Sequence[int],
    interleaved: bool,
    reasons: Sequence[list[str]],
) -> ComparisonRow:
    """Return the `ComparisonRow` of `metric`, without its confounds. `repeats`
    and `reasons` hold the baseline's and the target's repeat counts and
    `_rejected` lists."""
    a, b = getattr(base, metric), getattr(mine, metric)
    bounded = any(FIO_OPEN_BIN_UNDECIDED in side for side in reasons)
    return ComparisonRow(
        cell_label=label,
        phase=base.phase,
        metric=metric,
        baseline=base.target_label,
        target=mine.target_label,
        baseline_median=a.median,
        target_median=b.median,
        ratio=b.median / a.median if a.median and not bounded else None,
        baseline_min=a.min,
        baseline_max=a.max,
        target_min=b.min,
        target_max=b.max,
        baseline_repeats=repeats[0],
        target_repeats=repeats[1],
        baseline_reasons=reasons[0],
        target_reasons=reasons[1],
        confounds=[],
        interleaved=interleaved,
        rate_metric=base.rate_metric,
        baseline_cell=base.cell,
        target_cell=mine.cell,
    )


def _rejected(
    repeats: Sequence[_Repeat],
    phase: str,
    metric: str,
    timing: Literal["good", "any"],
) -> list[str]:
    """Return, sorted, the reasons `evaluate` rejects `metric` of `phase` in
    `repeats`, judged as a baseline criterion with `timing`."""
    name = metric.replace("latency_", "latency.", 1)
    found = {repeat_value(r, phase, name, timing, cap) for r, cap in repeats}
    return sorted(v for v in found if isinstance(v, str))


def _claimed(claims: Sequence[_Claim]) -> list[str]:
    kept = [c.confounds for c in claims if c.owns] or [c.confounds for c in claims]
    return sorted(set().union(*kept))


def _labels(
    cells: Sequence[CellRow], arms: dict[str, list[tuple[int, RunRecord]]]
) -> dict[str, str]:
    """Return the comparison label of each of `cells`, by cell: its label without
    the target, then for a neighbor job `beside <scenario>` and the `_varying`
    neighbor fields and `_neighbor_params` among the cells of that label and
    scenario, which are separate benchmarks."""
    found: dict[str, tuple[str, dict[str, Any]]] = {}
    for c in cells:
        label = c.cell_label.removesuffix(f" {c.target_label}")
        r = arms[c.cell][0][1]
        neighbor = r.neighbor
        if neighbor is None:
            found[c.cell] = (label, {})
            continue
        doc = neighbor.model_dump(mode="json", exclude={"params"})
        params = _neighbor_params(neighbor, r.neighbor_version)
        found[c.cell] = (f"{label} beside {neighbor.scenario}", doc | params)
    groups: dict[str, list[dict[str, Any]]] = {}
    for label, doc in found.values():
        groups.setdefault(label, []).append(doc)
    return {
        cell: " ".join(
            [
                label,
                *(
                    f"{k}={param_text(doc[k])}"
                    for k in _varying(groups[label])
                    if k in doc
                ),
            ]
        )
        for cell, (label, doc) in found.items()
    }


def _by_bench(
    cells: Sequence[CellRow], bench: dict[str, str]
) -> list[dict[str, CellRow]]:
    """Return `cells` grouped by `bench[cell]` and phase, each group by target
    label. A group in which one target label holds cells of several node counts
    splits by node count, so each target pairs with the other targets on its own
    node count, and else targets pair across node counts, as two systems may
    place one job on different nodes."""
    groups: dict[tuple[str, str], list[CellRow]] = {}
    for c in cells:
        groups.setdefault((bench[c.cell], c.phase), []).append(c)
    out: dict[tuple[str, str, int | None], dict[str, CellRow]] = {}
    for key, found in groups.items():
        split = len({c.target_label for c in found}) < len(found)
        for c in found:
            nodes = c.num_nodes if split else None
            out.setdefault((*key, nodes), {})[c.target_label] = c
    return list(out.values())


def _bench(r: RunRecord) -> str:
    """Return `_cell` of `r` without its targets' paths, file system types,
    exports, and node count, which two records of one benchmark on
    different targets, or on two exports at one path, share. The label
    without the target is not enough, since it leaves out the neighbor."""
    blank = {"path_template": "", "fs_type": ""}
    update: dict[str, Any] = {
        "target": r.target.model_copy(update=blank),
        "ranks": r.ranks.model_copy(update={"num_nodes": 0}),
    }
    if r.targets is not None:
        update["targets"] = [t.model_copy(update=blank) for t in r.targets]
    if r.target_list is not None:
        # Each path's index among the list's distinct paths keeps the order and
        # repeats that `_cell` keys on, so [a, b, a] and [a, a, b] stay separate.
        paths = list(dict.fromkeys(r.target_list))
        update["target_list"] = [str(paths.index(t)) for t in r.target_list]
    return _cell(r.model_copy(update=update), None, False)


def _confounds(
    mine: Sequence[tuple[int, RunRecord]],
    base: Sequence[tuple[int, RunRecord]],
    vary: list[str],
    phase: str,
    raws: Mapping[str, Mapping[str, list[Any]]],
) -> list[str]:
    """Return, sorted, the mount, client, toolchain, and stop keys of
    `evaluate.confounds` of the two sides' records, with their raw docs `raws`,
    under `vary` in `phase`, and `vary unchanged: <key>` for each of its unchanged
    keys."""
    found = confounds([r for _, r in mine], [r for _, r in base], vary, phase, raws)
    unchanged = {f"vary unchanged: {k}" for k in found.unchanged}
    return sorted(found.differences() | unchanged)


def _interleaved(
    base: Sequence[tuple[int, RunRecord]], mine: Sequence[tuple[int, RunRecord]]
) -> bool:
    """Whether every record of either side's repeat pass `k` started before any
    record of pass `k + 1`, as `expand` orders them."""
    passes: dict[int, list[RunRecord]] = {}
    for repeat, r in [*base, *mine]:
        passes.setdefault(repeat, []).append(r)
    order = [passes[k] for k in sorted(passes)]
    return all(
        max(r.started_at for r in p) < min(r.started_at for r in q)
        for p, q in pairwise(order)
    )


def workload(row: PhaseRow | CellRow) -> str:
    """Return what a `phases` or `cells` row measures, in words: its cell label
    without the target label, then its phase, role, pass, and a direction other
    than `all`, such as `data.read ranks=8 read-32768`. Raises nothing."""
    words = [row.cell_label.removesuffix(f" {row.target_label}"), row.phase]
    words += [w for w in (row.role, row.pass_) if w]
    if row.direction != "all":
        words.append(row.direction)
    return " ".join(words)


def kept_defects(
    runs: Iterable[RunRow], checks: Iterable[SemanticsRow]
) -> dict[str, list[str]]:
    """Return, by `cell`, the sorted definite defects that some record of the cell
    holds, whether it counts, failed, or a later attempt replaced it: `verify
    mismatch` for a record that failed with `verify_mismatch`, as
    `evaluate.read_back_wrong` counts it, and `<property> broken` for a promised
    property that one of its checks broke. A later attempt that passes undoes
    neither, so every view reads them from here: the cell's `defects`, which make
    its point hollow (`hollow_reasons`), its scoreboard cell critical, and the
    graphs page's Board and the run page's answers name them, and the gate
    `records hold no kept defect`, which counts no selected record of such a cell. A
    timed-out check is no definite defect. Raises nothing."""
    found: dict[str, set[str]] = {}
    for r in runs:
        if r.error_kind == ErrorKind.VERIFY_MISMATCH:
            found.setdefault(r.cell, set()).add(VERIFY_MISMATCH)
    for c in checks:
        if c.promised and c.violations:
            found.setdefault(c.cell, set()).add(f"{c.property} broken")
    return {cell: sorted(words) for cell, words in found.items()}


UNSETTLED_RECORD: FindingKind = "unsettled record"
"""The words in which a view names a cell whose `unsettled` is set, beside its
`defects`, and the kind of the finding of each record that leaves it so."""


def unsettled_words(c: CellRow) -> list[str]:
    """Return `[UNSETTLED_RECORD]` when the records of cell `c` leave it unsettled
    (`CellRow.unsettled`), else an empty list. Raises nothing."""
    return [] if c.unsettled is None else [UNSETTLED_RECORD]


def unsettled_text(c: CellRow) -> str:
    """Return the words in which the run page's answers and the graphs page's
    Board name a cell whose records leave it unsettled: `<workload> on
    <target>: <unsettled>`, its `unsettled` reason, the workload being its
    `cell_label` without the target. Raises nothing."""
    workload = c.cell_label.removesuffix(f" {c.target_label}")
    return f"{workload} on {c.target_label}: {c.unsettled}"


def unsettled_cells(cells: Iterable[CellRow]) -> list[CellRow]:
    """Return the first `all` row of each cell of `cells` whose `unsettled` is
    set, in order, so a view names each such cell once. Raises nothing."""
    found: dict[str, CellRow] = {}
    for c in cells:
        if c.unsettled is not None and c.direction == "all":
            found.setdefault(c.cell, c)
    return list(found.values())


def defect_text(c: CellRow) -> str:
    """Return the words in which the run page's answers and the graphs page's
    Board name the `defects` of cell `c`: `<workload> on <target>: kept
    <defects>, which no later attempt that passes undoes`, the workload being
    its `cell_label` without the target. Raises nothing."""
    workload = c.cell_label.removesuffix(f" {c.target_label}")
    return (
        f"{workload} on {c.target_label}: kept {', '.join(c.defects)}, which no "
        "later attempt that passes undoes"
    )


def defect_cells(cells: Iterable[CellRow]) -> list[CellRow]:
    """Return the first `all` row of each cell of `cells` that has `defects`, in
    order, so a view names each cell's defects once. Raises nothing."""
    found: dict[str, CellRow] = {}
    for c in cells:
        if c.defects and c.direction == "all":
            found.setdefault(c.cell, c)
    return list(found.values())


def _gates(s: Summary, planned: int) -> list[GateRow]:
    """Return the gates of `s` in tier order. `planned` counts JobSpecs from
    the report plan. Without it, each job of a campaign plan counts once per
    run name, target label, target paths, and neighbor paths
    (`_campaign_coverage`). The gates include, when `s` holds campaign attempts,
    `attempts left a record`, when a campaign's plan has an anchor, `anchors
    within 1.25x`, and when `s` holds `replication` rows, `campaigns agree within
    the A/A band`. The first three gates judge the same selected records. `records
    finished ok` counts those with status `ok`, `records in cells with final
    findings` counts those whose cell no record left unsettled, and `records hold
    no kept defect` counts those in cells without a kept defect. The other gates
    count plan JobSpecs, `all` phases, semantics checks, cells, rate comparisons,
    criteria other than the `records` rows, plan attempts that ended, campaigns
    with an anchor, or replication rows judged against a band. Each row's unit
    names one item of what its gate counts. A held promised check of a record that
    did not finish ok does not count. The criteria gate's detail names the
    built-in checks among its misses. Without a verdict and with campaign rows,
    the criteria gate counts the campaigns in place of the criteria, each by its
    verdict on its own plan."""
    picked = [r for r in s.runs if r.selected]
    defects = kept_defects(s.runs, s.semantics)
    unsettled_at = {r.cell for r in s.runs if r.unsettled}
    ok = [r for r in s.runs if counts_as_result(r.selected, r.status)]
    phases = [p for p in s.phases if p.direction == "all"]
    stonewall = [p for p in phases if not fixed_work(p)]
    paced = [p for p in phases if pace_judged(p)]
    idle = [r.client_idle for r in ok if r.client_idle is not None]
    judged = [p.over_report for p in phases if p.over_report is not None]
    cells = [c for c in s.cells if c.direction == "all"]
    status = {r.run_id: r.status for r in s.runs}
    promised = [
        c
        for c in s.semantics
        if c.promised
        and check_state([c]) != "not checked"
        and (status[c.run_id] == "ok" or c.violations or c.timed_out)
    ]
    rates = rate_confounds(s)
    criteria = plan_criteria(s.criteria)
    miss: GateState = "fail" if any(c.verdict == "fail" for c in criteria) else "warn"
    checks = sum(c.verdict != "pass" for c in builtin_checks(s.criteria))
    said = "failed or inconclusive"
    if checks and checks == sum(c.verdict != "pass" for c in criteria):
        said = f"built-in check{'' if checks == 1 else 's'} {said}"
    elif checks:
        said += f", {checks} of them built-in"
    plan_gate: tuple[GateState, int, int, str, str] = (
        miss,
        sum(c.verdict == "pass" for c in criteria),
        len(criteria),
        "criterion cell",
        said,
    )
    if s.verdict is None and s.campaigns:
        plan_gate = (
            "fail" if any(c.verdict == "fail" for c in s.campaigns) else "warn",
            sum(c.verdict == "pass" for c in s.campaigns),
            len(s.campaigns),
            "campaign",
            "failed or inconclusive on its own plan",
        )
    rows: list[tuple[Tier, str, GateState, int, int, str, str]] = [
        (
            "execution",
            "records finished ok",
            "fail",
            len(ok),
            len(picked),
            "record",
            "failed or skipped",
        ),
        (
            "execution",
            "records in cells with final findings",
            "fail",
            sum(r.cell not in unsettled_at for r in picked),
            len(picked),
            "record",
            "in cells left without final findings",
        ),
        (
            "execution",
            "records hold no kept defect",
            "fail",
            sum(r.cell not in defects for r in picked),
            len(picked),
            "record",
            "with a kept defect",
        ),
        (
            "execution",
            "plan jobs have an ok record",
            "fail",
            planned - len(s.missing_jobs),
            planned,
            "plan job",
            "with no ok record",
        ),
        (
            "execution",
            "ops finished without errors",
            "warn",
            sum(not _op_errors(p) for p in phases),
            len(phases),
            "phase",
            "with ops that raised",
        ),
        (
            "execution",
            "POSIX checks finished in time",
            "warn",
            sum(not c.timed_out for c in s.semantics),
            len(s.semantics),
            "check",
            "timed out",
        ),
        (
            "measurement",
            "timing good",
            "warn",
            sum(p.timing_quality == "good" for p in phases),
            len(phases),
            "phase",
            "degraded",
        ),
        (
            "measurement",
            "ranks kept pace",
            "warn",
            sum("imbalanced" not in p.caveats for p in paced),
            len(paced),
            "phase",
            "imbalanced",
        ),
        (
            "measurement",
            "ranks kept working to the stonewall",
            "warn",
            sum("work exhausted" not in p.caveats for p in stonewall),
            len(stonewall),
            "phase",
            "ran out of work",
        ),
        (
            "measurement",
            "client idle before each job",
            "warn",
            sum(idle),
            len(idle),
            "record",
            "saw another process",
        ),
        (
            "measurement",
            "backend saw every byte",
            "fail",
            judged.count(False),
            len(judged),
            "phase",
            "over-reported",
        ),
        (
            "qualification",
            f"at least {MIN_CLEAR_REPEATS} repeats",
            "warn",
            sum(c.repeats >= MIN_CLEAR_REPEATS for c in cells),
            len(cells),
            "cell",
            "with fewer repeats",
        ),
        (
            "qualification",
            "POSIX promises held",
            "fail",
            sum(not (c.violations or c.timed_out) for c in promised),
            len(promised),
            "promised check",
            "violated or timed out",
        ),
        (
            "qualification",
            "comparisons differ only in target",
            "warn",
            sum(not found for _, found in rates),
            len(rates),
            "comparison",
            "confounded",
        ),
        ("qualification", "plan criteria pass", *plan_gate),
    ]
    if s.attempts:
        ended = [a for a in s.attempts if a.role == "plan" and a.outcome in ENDED]
        left = sum(a.outcome != "lost" for a in ended)
        rows.append(
            (
                "execution",
                "attempts left a record",
                "fail",
                left,
                len(ended),
                "attempt",
                "lost",
            )
        )
    if anchored := [c for c in s.campaigns if c.anchor_state != "none"]:
        rows.append(
            (
                "measurement",
                f"anchors within {float(ANCHOR_DRIFT):g}x",
                "warn",
                sum(c.anchor_state == "ok" for c in anchored),
                len(anchored),
                "campaign",
                "drifted or unknown",
            )
        )
    if s.replication:
        banded = [r for r in s.replication if r.state in ("replicated", "differs")]
        rows.append(
            (
                "qualification",
                "campaigns agree within the A/A band",
                "warn",
                sum(r.state == "replicated" for r in banded),
                len(banded),
                "cell metric",
                "differ",
            )
        )
    return [
        GateRow(
            tier=tier,
            gate=gate,
            state="n/a" if not total else "ok" if passed == total else state,
            passed=passed,
            total=total,
            unit=unit,
            detail=f"{total - passed} {words}" if passed < total else "",
        )
        for tier, gate, state, passed, total, unit, words in rows
    ]


_QUALIFICATION: dict[Verdict, Classification] = {
    "pass": "qualification pass",
    "fail": "qualification fail",
    "inconclusive": "qualification inconclusive",
}


def _classify(s: Summary, gates: Sequence[GateRow]) -> Classification:
    """Return the `classification` of `s` with its `gates`. A summary without
    cells counts the repeats of each node-sweep sub-phase instead."""
    if s.verdict is not None:
        return _QUALIFICATION[s.verdict]
    repeats = [c.repeats for c in s.cells] or list(
        Counter((*group_key(p), tuple(p.sweep_nodes or ())) for p in s.phases).values()
    )
    if not repeats or any(g.tier == "execution" and g.state == "fail" for g in gates):
        return "incomplete"
    if all(n >= MIN_CLEAR_REPEATS for n in repeats):
        return "repeatable"
    return "first pass"


FINDINGS: dict[FindingKind, tuple[Severity, str, str, str, str]] = {
    "run failed": (
        "critical",
        "record",
        "records",
        "failed",
        (
            "A failed record adds no number to any chart or comparison. Fix its error "
            "and run its job again."
        ),
    ),
    "job missing": (
        "critical",
        "plan job",
        "plan jobs",
        "with no ok record",
        (
            "The plan cannot pass until every job has an ok record. Run the missing "
            "jobs and report again."
        ),
    ),
    "lost attempt": (
        "critical",
        "attempt",
        "attempts",
        "left no record",
        (
            "An attempt ended without a record, so a failure it met may hide behind "
            "a later attempt that passed. Its cell's criteria are inconclusive. Read "
            "its log tail, fix the cause, and run the plan again as a new campaign."
        ),
    ),
    "wrong work": (
        "critical",
        "record",
        "records",
        "that hold a plan job's job_id but ran other work or other targets",
        (
            "Such a record counts for no plan job, so its job stays missing. Run the "
            "job file that plan expand wrote, unedited, on the targets of the site "
            "the report names, and report again."
        ),
    ),
    "promise broken": (
        "critical",
        "promised property",
        "promised properties",
        "broke",
        (
            "The mount promises these properties, so the run fails. Software that "
            "relies on them can read stale or lost data."
        ),
    ),
    "promise inconclusive": (
        "critical",
        "promised property",
        "promised properties",
        "timed out with no violation",
        (
            "The mount promises these properties, so the run fails. Their checks "
            "timed out before they judged the property, so the records show "
            "neither that it held nor that it broke."
        ),
    ),
    "verify mismatch": (
        "critical",
        "record",
        "records",
        "failed verify",
        (
            "Verify read back data that differs from what the run wrote, or found a "
            "promised property broken. The message names the file or property. A "
            "later attempt of the job that passes does not undo it."
        ),
    ),
    "unsettled record": (
        "critical",
        "record",
        "records",
        "ended without final findings",
        (
            "Rank 0 wrote the record before every rank's findings reached it, as "
            "after a lost rank, a forked worker that died, or a job that ended in "
            "teardown, so a defect they held may hide behind a later attempt that "
            "passed. Its cell stays inconclusive. Fix the cause and run the plan "
            "again as a new campaign."
        ),
    ),
    "criterion failed": (
        "critical",
        "plan criterion",
        "plan criteria",
        "failed",
        "The target does not meet the plan.",
    ),
    "backend over-report": (
        "critical",
        "phase",
        "phases",
        "counted more bytes than the backend saw",
        (
            "The phase counted more bytes than the backend saw in its window, so its "
            "throughput is above what the backend served. Ranks that did not "
            "overlap as the phase assumes are one cause, which the record does not "
            "test."
        ),
    ),
    "mount drift": (
        "warning",
        "mount option",
        "mount options",
        "differed between hosts",
        (
            "The target is one export, so its repeats pool across hosts whose mounts "
            "differ, and its spread includes any effect of the option. To compare "
            "mount configurations, report each one's records as a --run."
        ),
    ),
    "client drift": (
        "warning",
        "client fact",
        "client facts",
        "differed between hosts",
        (
            "The target's repeats, and the points of a sweep on it, pool across hosts "
            "whose filesystem client differs, so their spread includes any effect of "
            "the client. To compare clients, report each one's records as a --run."
        ),
    ),
    "anchor drift": (
        "warning",
        "campaign",
        "campaigns",
        "drifted between its anchors",
        (
            f"The campaign's first and last runs of its anchor differ by more than "
            f"{float(ANCHOR_DRIFT):g}x, so its other numbers may mix two states of "
            "the system. Find what changed, or run the campaign again."
        ),
    ),
    "not replicated": (
        "warning",
        "cell metric",
        "cell metrics",
        "differed between campaigns beyond the A/A band",
        (
            "Two campaigns of one plan disagree by more than the system's measured "
            "noise, so neither number stands alone. Find what changed between the "
            "campaigns, or run a third."
        ),
    ),
    "mixed toolchain": (
        "warning",
        "toolchain fact",
        "toolchain facts",
        "differed between nodes or repeats",
        (
            "Nodes of one cell ran different tool binaries or C libraries, so its "
            "numbers include any effect of the tools. Install one toolchain on "
            "every node, or report each toolchain's records as a --run."
        ),
    ),
    "cross-check out of band": (
        "warning",
        "cross-check",
        "cross-checks",
        "disagreed with PRISM",
        (
            "An independent tool doing the same work measured a different number. "
            "Trust neither number until the cause is known."
        ),
    ),
    "split target": (
        "warning",
        "plan target",
        "plan targets",
        "mapped to more than one filesystem or path",
        (
            "The report keeps each filesystem and path apart as its own target, named "
            "<plan target> (<fs_type>:<path>), and pairs none of them for a "
            "baseline_target criterion. The plan verdict still judges each job on its "
            "latest ok record, from any of them. For a verdict per site, report each "
            "site's records on their own; to compare them side by side, report the "
            "records without --plan."
        ),
    ),
    "run skipped": (
        "warning",
        "record",
        "records",
        "skipped",
        (
            "The job stopped before it measured, so the workload has no number on "
            "this target. The error names why, such as a missing dependency."
        ),
    ),
    "criterion inconclusive": (
        "warning",
        "plan criterion",
        "plan criteria",
        "inconclusive",
        "The records cannot decide these criteria. The reason names the fix.",
    ),
    "degraded timing": (
        "warning",
        "phase",
        "phases",
        "had degraded timing",
        (
            "The skew bound exceeds 1% of the phase wall, the run had no end "
            "calibration, or the neighbor did not cover the victim window, as the "
            "detail says. Do not quote or compare these numbers."
        ),
    ),
    "work exhausted": (
        "warning",
        "phase",
        "phases",
        "ran out of work",
        (
            "Some ranks ran out of work while others still worked, so the phase ran "
            "below full load for part of its window. To make every rank work until "
            "the stonewall, raise the param that caps each rank's ops, which the "
            "benchmark page names, or lower duration_s."
        ),
    ),
    "harness ceiling": (
        "warning",
        "phase",
        "phases",
        "spent over 1% of the window gathering agent reports",
        (
            "After the last agent op, the rank took this long to read and merge its "
            "agents' reports, and that time is inside the phase's wall, so PRISM's "
            "own harness, not only the storage, shaped these numbers. The repeat "
            "still counts in agent_scaling."
        ),
    ),
    "client not idle": (
        "warning",
        "job",
        "jobs",
        "saw another process on the target",
        (
            "Another process used the target during the 1 s idle window before the "
            "run. Its effect on these numbers was not measured."
        ),
    ),
    "op errors": (
        "warning",
        "phase",
        "phases",
        "had ops that raised",
        (
            "Ops raised an OSError, counted per errno. A raised op's latency runs to "
            "the raise."
        ),
    ),
    "tail stall": (
        "warning",
        "workload",
        "workloads",
        f"had p99.9 at least {TAIL_RATIO}x p50",
        (
            "A few ops stall far longer than the typical op. Synchronized work, such "
            "as a training step, waits for the slowest op."
        ),
    ),
    "slow op": (
        "warning",
        "phase",
        "phases",
        f"had an op at least {TAIL_RATIO}x p50",
        (
            "The slowest op names its rank and path. Look for a slow server, a lock, "
            "or a retry."
        ),
    ),
    "imbalanced": (
        "warning",
        "phase",
        "phases",
        "ran imbalanced",
        (
            "A rank fell behind the others. Either the ranks finished more than "
            "about a tenth of the phase apart, so the slowest rank set the wall, or "
            "a fio rank moved bytes at under 0.9 of the typical rank's rate while "
            "every rank ran for the whole runtime. The rate is the time average."
        ),
    ),
    "promise not checked": (
        "info",
        "promised property",
        "promised properties",
        "not checked",
        (
            "The mount promises these properties, but their checks judged no event "
            "in these records, so the records show neither that they held nor that "
            "they broke."
        ),
    ),
    "unpromised violation": (
        "info",
        "unpromised property",
        "unpromised properties",
        "broke",
        (
            "The mount does not promise these properties, so the run passes. Software "
            "that needs them must not rely on this mount."
        ),
    ),
    "confounded comparison": (
        "info",
        "comparison",
        "comparisons",
        "confounded",
        (
            "The compared cells also differ in these client facts or run "
            "conditions, so the result includes their effect. Mount options, and "
            "other hosts at the same node count, are part of the target."
        ),
    ),
    "confounded sweep": (
        "info",
        "sweep",
        "sweeps",
        "stopped at a level that does not compare with level 1",
        (
            "A level's CPU allocation is not proved, or differs from level 1's or "
            "between level 1's repeats, level 1's client facts differ between its "
            "repeats or are incomplete, or the level's records differ from level "
            "1's in their mounts, clients, tool binaries, or stops, or pair them "
            "otherwise, so the sweep's frontier says nothing about that level or "
            "the levels above it."
        ),
    ),
    "runs not interleaved": (
        "info",
        "comparison",
        "comparisons",
        "of runs that ran one after the other",
        (
            "Slow drift between the two runs counts as a difference between them. "
            "Run the two configurations as four campaigns in the order "
            "A1, B1, A2, B2, and report each campaign as its own run with A1 first. "
            "The comparison of A2 with A1 then shows how far one configuration "
            "moved between campaigns."
        ),
    ),
    "few repeats": (
        "info",
        "workload",
        "workloads",
        f"ran fewer than {MIN_CLEAR_REPEATS} times",
        (
            "Their min to max may not show how far a result moves between runs. "
            f"Run each at least {MIN_CLEAR_REPEATS} times."
        ),
    ),
    "superseded record": (
        "info",
        "record",
        "records",
        "replaced by a later record of the same job",
        (
            "Only the latest ok record of each job_id on its target counts. The others "
            "stay in the evidence ledger."
        ),
    ),
    "unattributed record": (
        "info",
        "record",
        "records",
        "named by no attempt's log tail",
        (
            "No attempt of the campaign names this record, so it may come from a hand "
            "run or a log tail cut short. It still counts as a record of its job."
        ),
    ),
    "server addresses": (
        "info",
        "export",
        "exports",
        "reached through several server addresses",
        (
            "One storage cluster can serve an export through several addresses, such "
            "as its nodes or virtual IPs, so the target pools the hosts of every "
            "address. To compare two addresses, report each one's records as a --run."
        ),
    ),
}
"""Each finding kind's severity, item noun and its plural, title phrase, and
consequence, most severe first, in the order of the issues register."""


class _Hit(NamedTuple):
    """One item a finding counts: its kind and target, the item in words, how bad
    it is, for picking the worst, its numbers, and for a POSIX item its
    benchmark and property."""

    kind: FindingKind
    target: str | None
    scope: str
    worst: float
    text: str
    check: tuple[str, str] | None = None


def _findings(s: Summary, by_host: Sequence[_Hit]) -> list[FindingRow]:
    """Return the issues register of `s` and the `by_host` hits: one finding per
    kind and target that has a hit, in `FINDINGS` order, then by target. The
    title of a POSIX finding counts its properties, and the benchmarks they
    broke in when two or more, such as `1 promised property broke in 2
    benchmarks on nfs`. The `verify mismatch` consequence ends `The plan fails.`
    only when the plan verdict holds a `verify` result with reason `verify
    mismatch`, which `evaluate` gives only for a record of a plan job or of an
    anchor run. The `confounded comparison` consequence
    says what `vary unchanged` means only when `s` holds a plan verdict, since
    only a plan's `vary` gives that confound."""
    groups: dict[tuple[FindingKind, str | None], list[_Hit]] = {}
    hits = [
        *_run_hits(s),
        *_phase_hits(s),
        *_cell_hits(s),
        *_check_hits(s),
        *_order_hits(s),
        *_attempt_hits(s),
        *_anchor_hits(s),
        *_replication_hits(s),
        *_xcheck_hits(s),
    ]
    for hit in [*hits, *by_host]:
        groups.setdefault((hit.kind, hit.target), []).append(hit)
    kinds = list(FINDINGS)
    rows = []
    for (kind, target), hits in sorted(
        groups.items(), key=lambda g: (kinds.index(g[0][0]), g[0][1] or "")
    ):
        hits.sort(key=lambda h: -h.worst)
        severity, noun, plural, phrase, consequence = FINDINGS[kind]
        if kind == "verify mismatch" and any(
            c.reason == VERIFY_MISMATCH for c in s.criteria
        ):
            consequence += " The plan fails."
        if kind == "confounded comparison" and s.verdict is not None:
            consequence += " Vary unchanged names a planned change that did not happen."
        n = len(hits)
        where = f" on {target}" if target else ""
        if checks := {h.check for h in hits if h.check}:
            n = len({prop for _, prop in checks})
            if (benchmarks := len({name for name, _ in checks})) > 1:
                where = f" in {benchmarks} benchmarks{where}"
        rows.append(
            FindingRow(
                severity=severity,
                kind=kind,
                target=target,
                count=len(hits),
                title=f"{n} {noun if n == 1 else plural} {phrase}{where}",
                detail=hits[0].text,
                consequence=consequence,
                scopes=[h.scope for h in hits],
            )
        )
    return rows


def _order_hits(s: Summary) -> list[_Hit]:
    """Return a `runs not interleaved` hit for each pair of `--run` runs that
    `comparisons` compares whose selected records' `started_at` spans do not
    overlap, so the last record of one run started no later than the first of
    the other."""
    run_of = {r.target_label: r.run_name for r in s.runs if r.run_name is not None}
    if not run_of:
        return []
    starts: dict[str, list[datetime]] = {}
    for r in s.runs:
        if r.selected and r.run_name is not None:
            starts.setdefault(r.run_name, []).append(r.started_at)
    hits = []
    for a, b in sorted({(run_of[c.baseline], run_of[c.target]) for c in s.comparisons}):
        a0, a1, b0, b1 = min(starts[a]), max(starts[a]), min(starts[b]), max(starts[b])
        if a0 < b1 and b0 < a1:
            continue
        text = f"{a} ran {_span(a0, a1)}, {b} {_span(b0, b1)}"
        hits.append(_Hit("runs not interleaved", f"{b} against {a}", text, 0, text))
    return hits


def _attempt_hits(s: Summary) -> list[_Hit]:
    """Return a `lost attempt` hit for each lost attempt of a plan cell, and, when
    `s` holds campaign attempts, an `unattributed record` hit for each record
    whose `run_id` no attempt names."""
    hits = []
    for row in s.survivorship:
        for detail in row.lost_detail:
            # `job <job_id> attempt <n>` holds no colon. The campaigns of one plan
            # share job ids, so the campaign tells their attempts apart.
            scope = f"{row.campaign} {row.cell_label} {detail.partition(':')[0]}"
            text = f"{row.campaign} {row.cell_label} {detail}"
            hits.append(_Hit("lost attempt", row.target_label, scope, 0, text))
    if s.attempts:
        named = {a.run_id for a in s.attempts}
        for r in s.runs:
            if r.run_id not in named:
                text = f"{r.run_id} of job {r.job_id}"
                hits.append(
                    _Hit("unattributed record", r.target_label, r.run_id, 0, text)
                )
    return hits


def _anchor_hits(s: Summary) -> list[_Hit]:
    """Return an `anchor drift` hit for each campaign whose anchor drifted, with
    its `_drift_ratios`."""
    hits = []
    for c in s.campaigns:
        if c.anchor_state == "drifted":
            start, end = (a for a in s.anchors if a.campaign == c.name)
            ratios = _drift_ratios(start, end)
            words = ", ".join(
                f"{name} {'at least ' if bound else ''}{ratio:.2f}x"
                for name, (ratio, bound) in ratios.items()
            )
            hits.append(
                _Hit(
                    "anchor drift",
                    None,
                    c.name,
                    max(ratio for ratio, _ in ratios.values()),
                    f"{c.name}: {words}",
                )
            )
    return hits


def _replication_hits(s: Summary) -> list[_Hit]:
    """Return a `not replicated` hit for each `replication` row that `differs`,
    worst by how far its log ratio passes its band."""
    hits = []
    for r in s.replication:
        if r.state == "differs":
            assert r.log_ratio is not None and r.band is not None
            scope = f"{r.cell_label} {r.phase} {r.metric}"
            text = (
                f"{scope}: {math.exp(r.log_ratio):.2f}x between campaigns, beyond "
                f"the {math.exp(r.band):.2f}x band"
            )
            hits.append(
                _Hit(
                    "not replicated", r.target_label, scope, r.log_ratio - r.band, text
                )
            )
    return hits


def _xcheck_hits(s: Summary) -> list[_Hit]:
    """Return a `cross-check out of band` hit for each compare row of `xchecks`
    whose verdict is `out_of_band`. A control's or an A/A run's verdict says
    nothing about PRISM, so neither counts."""
    return [
        _Hit(
            "cross-check out of band",
            None,
            f"{x.case} on {x.fs_type}: {x.row}",
            0,
            f"{x.case} on {x.fs_type}: {x.result}",
        )
        for x in s.xchecks
        if x.mode == "compare" and x.verdict == "out_of_band"
    ]


def _span(start: datetime, end: datetime) -> str:
    """Return `start` to `end` in words, as `2026-11-03 09:00Z to 11:40Z`, with
    the date of `end` only when it differs from that of `start`."""
    last = "%H:%MZ" if end.date() == start.date() else "%Y-%m-%d %H:%MZ"
    return f"{start:%Y-%m-%d %H:%MZ} to {end.strftime(last)}"


def _host_hits(records: Sequence[tuple[str, RunRecord]]) -> list[_Hit]:
    """Return the hits of what differs between the hosts of one target, over
    `records`, the selected `ok` records with their target labels. Each
    record gives one reading of each of its targets, from the host of
    `_mount_hosts`, and a reading whose host the record does not name counts as a
    record with no host recorded.

    A `mount drift` hit names a mount option, but the server address ones, whose
    value differs within one target entry. Its text gives each value with the
    hosts that read it, a valueless option by name and a missing one as
    `absent`, last, so `noac on 2 hosts, absent on 6 hosts`. Worst
    is the readings off the most common value. A `server addresses` hit names a
    target entry whose readings hold several server parts of `mount_source`, as
    `_split_source` takes them, so `reached through 2 server addresses: a on
    3 hosts, b on 1 host`. Worst is the address count. Each text of a target
    list's entry starts with the entry's `<fs_type>:<path template>`."""
    readings: dict[
        tuple[str, int], list[tuple[str | None, str | None, dict[str, str]]]
    ] = {}
    names: dict[tuple[str, int], str] = {}
    for label, r in records:
        targets = r.targets or [r.target]
        for i, (t, host) in enumerate(zip(targets, _mount_hosts(r))):
            options = {
                k: v for k, v in t.mount_options.items() if k not in SERVER_ADDRESS_KEYS
            }
            server = _split_source(t.mount_source)[0]
            readings.setdefault((label, i), []).append((host, server, options))
            entry = f"{t.fs_type}:{t.path_template} " if len(targets) > 1 else ""
            names[label, i] = entry
    hits = []
    for (label, i), found in readings.items():
        for k in sorted({k for _, _, options in found for k in options}):
            drift = _drift(
                [(host, options.get(k)) for host, _, options in found],
                partial(_option_word, k),
            )
            if drift is not None:
                text = f"{names[label, i]}{drift[0]}"
                hits.append(_Hit("mount drift", label, text, drift[1], text))
        servers: dict[str, list[str | None]] = {}
        for host, server, _ in found:
            if server is not None:
                servers.setdefault(server, []).append(host)
        if len(servers) > 1:
            words = [f"{a} on {_hosts_text(servers[a])}" for a in sorted(servers)]
            text = (
                f"{names[label, i]}reached through {len(servers)} server addresses: "
                f"{', '.join(words)}"
            )
            hits.append(_Hit("server addresses", label, text, len(servers), text))
    return hits


def _client_hits(records: Sequence[tuple[str, RunRecord]]) -> list[_Hit]:
    """Return a `client drift` hit for each client fact whose value differs between
    the nodes of one target, over `records`, the selected `ok` records with their
    target labels, with or without a plan, each node read as `_client_readings`
    reads it. The text gives each value with the hosts that read it, a missing
    kernel or module file as `absent`, last, so `nfs version 1.2.0 on 3 hosts,
    1.2.1 on 1 host`. Worst is the readings off the most common value."""
    hits = []
    for label, found in _client_readings(records).items():
        rows = [
            (
                host,
                {
                    "kernel": kernel,
                    **{
                        f"{name} {field}": getattr(m, field)
                        for name, m in modules.items()
                        for field in ("version", "srcversion")
                    },
                },
            )
            for host, kernel, modules in found
        ]
        for k in sorted(rows[0][1]):
            drift = _drift(
                [(host, facts[k]) for host, facts in rows],
                lambda v: "absent" if v is None else v,
            )
            if drift is not None:
                text = f"{k} {drift[0]}"
                hits.append(_Hit("client drift", label, text, drift[1], text))
    return hits


def _client_readings(
    records: Sequence[tuple[str, RunRecord]],
) -> dict[str, list[tuple[str | None, str | None, dict[str, ModuleIdentity]]]]:
    """Return each target label's readings over `records`, the selected `ok`
    records with their target labels, one per node of each record: its host,
    `node_hosts[node]`, its kernel release, and its modules of `modules` that a
    client of `evidence.record_clients` uses and that every node of the target
    shows, by name. So an ext4 target reads no module, and a module that only
    some nodes show, such as `nfsv3` loaded beside an nfs4 mount by an unrelated
    one, is read on none. A record without `modules`, written before PRISM
    recorded it, gives none."""
    found: dict[
        str, list[tuple[str | None, str | None, dict[str, ModuleIdentity]]]
    ] = {}
    for label, r in records:
        hosts = dict(enumerate(r.ranks.node_hosts or []))
        used = {name for c in record_clients(r) for name in CLIENT_MODULES[c]}
        for f in r.node_facts or []:
            if f.modules is not None:
                found.setdefault(label, []).append(
                    (
                        hosts.get(f.node),
                        f.kernel,
                        {k: v for k, v in f.modules.items() if k in used},
                    )
                )
    readings = {}
    for label, nodes in found.items():
        shared = set.intersection(*(set(m) for _, _, m in nodes))
        readings[label] = [
            (host, kernel, {k: m[k] for k in sorted(shared)})
            for host, kernel, m in nodes
        ]
    return readings


def _client_rows(records: Sequence[tuple[str, RunRecord]]) -> list[ClientRow]:
    """Return the `ClientRow`s of `records`, the selected `ok` records with their
    target labels, each node read as `_client_readings` reads it, sorted by
    target label, kernel, and modules."""
    found: dict[
        tuple[str, str, tuple[tuple[str, str, str], ...]],
        tuple[str | None, dict[str, ModuleIdentity], set[str | None]],
    ] = {}
    for label, nodes in _client_readings(records).items():
        for host, kernel, modules in nodes:
            ids = tuple(
                (k, m.version or "", m.srcversion or "") for k, m in modules.items()
            )
            key = (label, kernel or "", ids)
            found.setdefault(key, (kernel, modules, set()))[2].add(host)
    return [
        ClientRow(target_label=label, kernel=kernel, modules=modules, hosts=len(seen))
        for (label, _, _), (kernel, modules, seen) in sorted(found.items())
    ]


def _tool_rows(kept: Sequence[tuple[RunRecord, dict[str, Any], int]]) -> list[ToolRow]:
    """Return the `ToolRow`s of the selected `ok` records `kept`, with their keys,
    sorted by target label, `tools_digest`, name, and path. A node whose
    toolchain is unknown gives no row, as does a record written before PRISM
    identified tools."""
    found: dict[tuple[str, str, str, str], tuple[ToolIdentity, set[str | None]]] = {}
    for r, keys, _ in kept:
        hosts = dict(enumerate(r.ranks.node_hosts or []))
        for f in r.node_facts or []:
            if f.tools_digest is not None:
                for t in [*f.tools, ToolIdentity(name="libc", version=f.libc)]:
                    key = (keys["target_label"], f.tools_digest, t.name, t.path or "")
                    found.setdefault(key, (t, set()))[1].add(hosts.get(f.node))
    return [
        ToolRow(
            target_label=label,
            tools_digest=digest,
            name=t.name,
            version=t.version,
            path=t.path,
            sha256=t.sha256,
            hosts=len(seen),
        )
        for (label, digest, _, _), (t, seen) in sorted(found.items())
    ]


def _capability_facts(
    r: RunRecord,
) -> dict[Capability, list[tuple[str, CapabilityFact]]]:
    """Return, per `Capability` in probe order, the fact that each node of `r`
    probed on each mount of its targets, with the node's host, or `node <k>` for
    a node k that `ranks.node_hosts` names no host for."""
    hosts = dict(enumerate(r.ranks.node_hosts))
    found: dict[Capability, list[tuple[str, CapabilityFact]]] = {}
    for f in r.node_facts or []:
        for m in f.mounts:
            if m is not None and m.capabilities is not None:
                for cap, fact in m.capabilities.facts.items():
                    host = hosts.get(f.node, f"node {f.node}")
                    found.setdefault(cap, []).append((host, fact))
    return found


def _fact_text(facts: Sequence[tuple[str, CapabilityFact]]) -> str:
    """Return `facts`, `(host, fact)` pairs, in words. Each fact reads `yes`,
    `no`, or `unknown`, then its errno, else its note, in parentheses, then the
    count of distinct hosts that probed it, as `no (EINVAL) on 2`. Two or more
    facts read `mixed: ` and each fact, most hosts first, as `mixed: yes on 3, no
    (EOPNOTSUPP) on 1`."""
    words = {True: "yes", False: "no", None: "unknown"}
    hosts: dict[str, set[str]] = {}
    for host, f in facts:
        why = f.errno or f.note
        text = words[f.supported] + (f" ({why})" if why else "")
        hosts.setdefault(text, set()).add(host)
    ordered = sorted(hosts.items(), key=lambda t: -len(t[1]))
    text = ", ".join(f"{text} on {len(seen)}" for text, seen in ordered)
    return text if len(ordered) == 1 else f"mixed: {text}"


def _capability_rows(
    rows: Sequence[tuple[RunRecord, dict[str, Any], int | None]],
) -> list[CapabilityRow]:
    """Return the `CapabilityRow`s of the selected records of `rows`, of any
    status, sorted by target label, then in probe order. A job with a target list
    gives the mounts of all its targets to its one label."""
    found: dict[str, dict[Capability, list[tuple[str, CapabilityFact]]]] = {}
    for r, keys, repeat in rows:
        if repeat is not None:
            caps = found.setdefault(keys["target_label"], {})
            for cap, facts in _capability_facts(r).items():
                caps.setdefault(cap, []).extend(facts)
    return [
        CapabilityRow(target_label=label, capability=cap, value=_fact_text(caps[cap]))
        for label, caps in sorted(found.items())
        for cap in get_args(Capability)
        if cap in caps
    ]


def _capability_skips(
    rows: Sequence[tuple[RunRecord, dict[str, Any], int | None]],
) -> list[CapabilitySkipRow]:
    """Return a `CapabilitySkipRow` per selected record of `rows` whose error
    names a capability, in `rows` order."""
    skips = []
    for r, keys, repeat in rows:
        if repeat is None or r.error is None or r.error.capability is None:
            continue
        facts = _capability_facts(r).get(r.error.capability)
        skips.append(
            CapabilitySkipRow(
                **keys,
                capability=r.error.capability,
                fact=None if facts is None else _fact_text(facts),
            )
        )
    return skips


def _toolchain_hits(
    kept: Sequence[tuple[RunRecord, dict[str, Any], int]],
) -> list[_Hit]:
    """Return a `mixed toolchain` hit for each tool, and for `libc`, whose identity
    differs between the nodes of the selected `ok` records of one cell, `kept`
    with their keys, with or without a plan. Each node with a `tools_digest`
    gives one reading from its host, `node_hosts[node]`: each tool as its
    `version` and the first 12 hex digits of its `sha256`, so two builds of one
    version differ, and its `libc`, each `-` when unread, as `tools_digest`
    reads them, and a tool the node did not name as `-`. A node whose toolchain
    is unknown gives no reading, as does a record written before PRISM
    identified tools. The text gives the cell's workload and
    the tool, then each identity with the hosts that read it, such as
    `workflow.git_clone ranks=1 git: git version 2.39.3 (cccccccccccc) on 1
    host, git version 2.43.0 (aaaaaaaaaaaa) on 3 hosts`. Worst is the readings
    off the most common identity."""
    readings: dict[tuple[str, str, str], list[tuple[str | None, dict[str, str]]]] = {}
    for r, keys, _ in kept:
        label = keys["target_label"]
        at = keys["cell_label"]
        hosts = dict(enumerate(r.ranks.node_hosts or []))
        for f in r.node_facts or []:
            if f.tools_digest is not None:
                ids = {
                    t.name: f"{t.version or '-'} ({(t.sha256 or '-')[:12]})"
                    for t in f.tools
                }
                readings.setdefault((keys["cell"], label, at), []).append(
                    (hosts.get(f.node), {**ids, "libc": f.libc or "-"})
                )
    hits = []
    for (_, label, at), found in readings.items():
        for k in sorted(set().union(*(ids for _, ids in found))):
            drift = _drift([(host, ids.get(k, "-")) for host, ids in found], str)
            if drift is not None:
                text = toolchain_scope(at, label, k) + drift[0]
                hits.append(_Hit("mixed toolchain", label, text, drift[1], text))
    return hits


def toolchain_scope(cell_label: str, target_label: str, tool: str) -> str:
    """Return the words that open the scope of a `mixed toolchain` finding of
    `tool`, or `libc`, on the cell named `cell_label` of `target_label`: the
    cell's workload and the tool, such as `workflow.git_clone ranks=1 git: `,
    so a page finds the scopes of one cell by them."""
    return f"{cell_label.removesuffix(f' {target_label}')} {tool}: "


def _drift(
    readings: Sequence[tuple[str | None, str | None]],
    word: Callable[[str | None], str],
) -> tuple[str, int] | None:
    """Return the values of `readings`, `(host, value)` pairs, each as `word` names
    it with the hosts that read it, in sorted order with None last, such as `noac
    on 2 hosts, absent on 6 hosts`, and the count of readings off the most common
    value. None when every reading holds one value."""
    by_value: dict[str | None, list[str | None]] = {}
    for host, value in readings:
        by_value.setdefault(value, []).append(host)
    if len(by_value) < 2:
        return None
    values = sorted(by_value, key=lambda v: (v is None, v or ""))
    words = ", ".join(f"{word(v)} on {_hosts_text(by_value[v])}" for v in values)
    return words, len(readings) - max(map(len, by_value.values()))


def _mount_hosts(r: RunRecord) -> list[str | None]:
    """Return, for each target of `r` in `targets` order, the host whose mountinfo
    `r` describes it from: that of its lead rank, the victim rank on it of the
    lowest node, else such a neighbor rank, as `runner._targets` takes the lead's
    description when its probe succeeds. A host is `node_hosts[node]`, or the one
    entry of `nodes` on one node. None when no measured phase has a rank on the
    target, or the record predates `node_hosts` and ran on several nodes."""
    leads: dict[tuple[bool, int], int] = {}
    for p in _measured(r):
        for x in p.per_rank:
            key = (p.role == "neighbor", x.target or 0)
            leads[key] = min(leads.get(key, x.node), x.node)
    named = r.ranks.node_hosts or (r.ranks.nodes if r.ranks.num_nodes == 1 else [])
    hosts = dict(enumerate(named))
    out: list[str | None] = []
    for i in range(len(r.targets or [r.target])):
        node = leads.get((False, i), leads.get((True, i)))
        out.append(None if node is None else hosts.get(node))
    return out


def _option_word(key: str, value: str | None) -> str:
    """Return mount option `key` at `value` in words: its name when valueless,
    `absent` when missing, else `key=value`."""
    if value is None:
        return "absent"
    return key if value == "" else f"{key}={value}"


def _hosts_text(hosts: Sequence[str | None]) -> str:
    """Return how many distinct hosts `hosts` names, and how many readings name
    none, in words, such as `2 hosts and 1 record with no host recorded`."""
    named = len({h for h in hosts if h is not None})
    unnamed = hosts.count(None)
    words = [f"{named} host{'s' * (named != 1)}"] if named else []
    if unnamed:
        words.append(f"{unnamed} record{'s' * (unnamed != 1)} with no host recorded")
    return " and ".join(words)


def _run_hits(s: Summary) -> list[_Hit]:
    """Return the hits of runs that did not count or did not finish `ok`, of runs
    whose client was not idle, and of missing jobs without a record by
    `job_has_record`. A run that ran other work than its report plan's job gets
    a `wrong work` hit in place of the `superseded record` one, and its job no
    `job missing` hit. A missing job whose records did not finish `ok` gets the
    hits of those runs instead. Every
    run that failed with `verify_mismatch`, selected or superseded, also gets a
    `verify mismatch` hit, as `evaluate.read_back_wrong` counts it, and every
    run whose `unsettled` is set an `unsettled record` hit. The hit of a
    run in `capability_skips` ends with `; capability <name>`."""
    hits = []
    lacked = {k.run_id: k.capability for k in s.capability_skips}
    for r in s.runs:
        name = f"{r.cell_label.removesuffix(f' {r.target_label}')} {r.run_id}"
        rank = "" if r.error_rank is None else f" on rank {r.error_rank}"
        later = ""
        if not r.selected and r.wrong_work is None:
            later = f"; job {r.job_id} counts a later record"
        if r.error_kind == ErrorKind.VERIFY_MISMATCH:
            text = f"{name}: verify_mismatch{rank}, {r.error_message}{later}"
            hits.append(_Hit("verify mismatch", r.target_label, name, 0, text))
        if r.unsettled:
            ended = (
                f"{r.status}, teardown {r.teardown}"
                if r.error_kind is None
                else f"{r.error_kind.value}{rank}, {r.error_message}"
            )
            text = f"{name}: {ended}{later}"
            hits.append(_Hit(UNSETTLED_RECORD, r.target_label, name, 0, text))
        if r.wrong_work is not None:
            text = f"{r.run_id}: {r.wrong_work}"
            hits.append(_Hit("wrong work", r.target_label, name, 0, text))
        elif not r.selected:
            text = f"{r.run_id}: job {r.job_id} counts a later record"
            hits.append(_Hit("superseded record", r.target_label, name, 0, text))
        elif not counts_as_result(r.selected, r.status):
            kind: FindingKind = "run failed" if r.status == "failed" else "run skipped"
            why = r.error_kind.value if r.error_kind else "error"
            text = f"{name}: {why}{rank}, {r.error_message}"
            if r.run_id in lacked:
                text += f"; capability {lacked[r.run_id]}"
            hits.append(_Hit(kind, r.target_label, name, 0, text))
        elif r.client_idle is False:
            text = f"{name}: client_idle false"
            hits.append(_Hit("client not idle", r.target_label, name, 0, text))
    recorded = {r.job_id for r in s.runs if r.job_id is not None}
    for m in s.missing_jobs:
        if job_has_record(m, recorded):
            continue
        text = f"job {m['job']} repeat {m['repeat_index']}, job_id {m['job_id']}"
        hits.append(_Hit("job missing", None, str(m["job_id"]), 0, text))
    return hits


def _phase_hits(s: Summary) -> list[_Hit]:
    """Return the hits of `all` phases: degraded timing, work exhausted,
    imbalance by one minus the smaller of `concurrency_ratio` and one over
    `straggler_ratio`, so the phase whose ranks were least even is worst, backend
    over-report, ops that raised, and a slowest op of at least `TAIL_RATIO` times
    the phase p50. An op that raised an errno that `EXPECTED_ERRNOS` names for its
    phase counts in neither of the last two."""
    expected = {
        _phase_id(p): EXPECTED_ERRNOS.get((p.scenario, p.phase), frozenset())
        for p in s.phases
    }
    slowest: dict[tuple[object, ...], SlowOpRow] = {}
    for op in s.slow_ops:
        key = _phase_id(op)
        if op.errno in expected[key]:
            continue
        if key not in slowest or op.latency_ns > slowest[key].latency_ns:
            slowest[key] = op
    loads: dict[tuple[object, ...], float] = {}
    rank_ops: dict[tuple[object, ...], list[int]] = {}
    for r in s.ranks:
        key = _phase_id(r)
        loads[key] = max(loads.get(key, 0.0), r.load_ratio)
        rank_ops.setdefault(key, []).append(r.ops)
    hits = []
    for p in s.phases:
        if p.direction != "all":
            continue
        key = _phase_id(p)
        nodes = f" nodes {','.join(map(str, p.sweep_nodes))}" if p.sweep_nodes else ""
        at = f"{workload(p)}{nodes} repeat {p.repeat}"
        t = p.target_label
        if p.timing_quality == "degraded":
            # The runner degrades a phase for these three causes only
            # (docs/metrics.md `timing_quality`, docs/timing-protocol.md).
            share = p.skew_bound_ns / p.wall_ns
            if 100 * p.skew_bound_ns > p.wall_ns:
                why = f"skew bound {100 * share:.2f}% of the wall"
            elif p.covered is False:
                why = "the neighbor did not cover the victim window"
            else:
                why = "the run had no end calibration"
            hits.append(_Hit("degraded timing", t, at, share, f"{at}: {why}"))
        if "work exhausted" in p.caveats:
            n = p.exhausted_ranks
            text = (
                f"{at}: exhausted ranks not recorded"
                if n is None
                else f"{at}: {n} of {p.world_size} ranks ran out of work"
            )
            worst = p.world_size if n is None else n
            hits.append(_Hit("work exhausted", t, at, worst, text))
        if "imbalanced" in p.caveats:
            ops = rank_ops[key]
            idle = ops.count(0)
            if idle and idle < len(ops):
                why = f"{idle} of {len(ops)} ranks did no op"
            elif p.latency_method == "fio_histogram":
                why = f"the median rank moved bytes {loads[key]:.2f}x as fast as the slowest"
            else:
                why = f"the slowest rank took {loads[key]:.2f}x the median rank"
            text = f"{at}: {why}, concurrency_ratio {p.concurrency_ratio:.2f}"
            apart = 1 - min(p.concurrency_ratio, 1 / p.straggler_ratio)
            hits.append(_Hit("imbalanced", t, at, apart, text))
        if p.over_report and p.server_observed_bytes is not None:
            seen = p.server_observed_bytes
            text = f"{at}: {p.bytes:,} bytes counted, {seen:,} seen by the backend"
            hits.append(
                _Hit("backend over-report", t, at, p.bytes / max(seen, 1), text)
            )
        if errors := _op_errors(p):
            raised = ", ".join(f"{k} {v:,}" for k, v in errors.items())
            worst = sum(errors.values())
            hits.append(_Hit("op errors", t, at, worst, f"{at}: {raised}"))
        slow = slowest.get(key)
        if (
            slow
            and p.latency_p50_ns
            and slow.latency_ns >= TAIL_RATIO * p.latency_p50_ns
        ):
            ratio = slow.latency_ns / p.latency_p50_ns
            path = f" on {slow.path}" if slow.path else ""
            raised = f", raised {slow.errno}" if slow.errno else ""
            text = (
                f"{at}: {format_duration(slow.latency_ns)} on rank {slow.rank}{path}"
                f"{raised}, {ratio:,.0f}x the p50 of {format_duration(p.latency_p50_ns)}"
            )
            hits.append(_Hit("slow op", t, at, ratio, text))
    return hits


def _phase_id(row: PhaseRow | _PhaseKeys) -> tuple[object, ...]:
    return (row.run_id, row.phase, row.role, row.pass_, tuple(row.sweep_nodes or ()))


def _op_errors(p: PhaseRow) -> dict[str, int]:
    """Return the `errno_counts` of `p` without the errno names that
    `EXPECTED_ERRNOS` gives its scenario and phase, empty when none is left."""
    expected = EXPECTED_ERRNOS.get((p.scenario, p.phase), frozenset())
    return {k: n for k, n in (p.errno_counts or {}).items() if k not in expected}


def _cell_hits(s: Summary) -> list[_Hit]:
    """Return the hits of `all` cells, a p99.9 of at least `TAIL_RATIO` times the
    p50 and fewer than `MIN_CLEAR_REPEATS` repeats, and of the `rate_confounds`
    rows with a confound, one per pair, benchmark, and phase, and one per
    `agent_scaling` sweep with a confounded level, since each level compares
    with level 1. The text of a pair whose confounds name
    `EFFECTIVE_CPUS_UNKNOWN` ends with `; ALLOCATION_HINT`, and that of a sweep
    with `; ` and each distinct `Confound.hints` entry of its levels."""
    hits = []
    for c in s.cells:
        if c.direction != "all":
            continue
        at, t = workload(c), c.target_label
        p50, p999 = c.latency_p50_ns, c.latency_p999_ns
        edge = c.latency_open_from_ns
        if p50 and p999 and p50.median and p999.median >= TAIL_RATIO * p50.median:
            ratio = p999.median / p50.median
            bound = "at least " if edge is not None and p999.median >= edge else ""
            text = (
                f"{at}: p99.9 {latency_text(p999.median, edge)} against p50 "
                f"{format_duration(p50.median)}, {bound}{ratio:,.0f}x"
            )
            hits.append(_Hit("tail stall", t, at, ratio, text))
        if c.repeats < MIN_CLEAR_REPEATS:
            text = f"{at}: {c.repeats} {'repeat' if c.repeats == 1 else 'repeats'}"
            hits.append(_Hit("few repeats", t, at, -c.repeats, text))
    for r, found in rate_confounds(s):
        if found:
            pair, at = f"{r.target} against {r.baseline}", f"{r.cell_label} {r.phase}"
            hint = f"; {ALLOCATION_HINT}" if EFFECTIVE_CPUS_UNKNOWN in found else ""
            text = f"{at}: differ in {', '.join(found)}{hint}"
            hits.append(_Hit("confounded comparison", pair, at, len(found), text))
    for a in s.agent_scaling:
        levels = [lvl for lvl in a.levels if lvl.confound]
        if levels:
            at = f"{sweep_words(a)} sweep from cell {a.levels[0].cell}"
            text = f"{at}: " + "; ".join(f"at {x.level} {x.confound}" for x in levels)
            hints = dict.fromkeys(h for x in levels for h in x._hints)
            text += "".join(f"; {h}" for h in hints)
            hits.append(_Hit("confounded sweep", a.target_label, at, len(levels), text))
    return hits


def target_identity(
    confound: str, same_nodes: bool, mount_keys: Collection[str]
) -> bool:
    """Whether `confound`, a `comparisons.confounds` entry, is part of what a
    system is: `fs_type`, a key of `mount_keys`, the keys of the records'
    `target.mount_options` (`evaluate.mount_keys`), or `ranks.nodes`, the hosts'
    names, when the two cells' node counts are equal, `same_nodes`. Any other
    key, such as `tool.platform`, `scenario_version`, or a `vary unchanged:
    <key>`, confounds the pair. Raises nothing."""
    if confound == "ranks.nodes":
        return same_nodes
    return confound == "fs_type" or confound in mount_keys


def mount_option_keys(s: Summary) -> frozenset[str]:
    """Return the keys of the `target.mount_options` of the records of `s`, less
    the server addresses, as `evaluate.mount_keys` compares them. Raises nothing."""
    return frozenset(
        k for r in s.runs for k in r.mount_options if k not in SERVER_ADDRESS_KEYS
    )


def side_confounds(r: ComparisonRow, s: Summary) -> list[str]:
    """Return the `confounds` of `r`, a `comparisons` row of `s`, that are not
    `target_identity`, in order, the ones that make its ratio more than a
    comparison of two systems. Raises nothing."""
    nodes = {c.cell: c.num_nodes for c in s.cells}
    same = nodes.get(r.baseline_cell) == nodes.get(r.target_cell)
    keys = mount_option_keys(s)
    return [c for c in r.confounds if not target_identity(c, same, keys)]


def rate_confounds(s: Summary) -> list[tuple[ComparisonRow, list[str]]]:
    """Return each `comparisons` row of `s` whose `metric` is its `rate_metric`,
    one per pair and phase, with its `side_confounds`. The `comparisons differ
    only in target` gate, the `confounded comparison` finding, and the Overview's
    Clean comparisons tile all count these rows, with or without a plan, so they
    judge each pair alike. A plan criterion still judges its pair by its `vary`.
    Raises nothing."""
    return [
        (r, side_confounds(r, s)) for r in s.comparisons if r.metric == r.rate_metric
    ]


def promise_rows(
    rows: Sequence[SemanticsRow], place: tuple[int, int] | None = None
) -> list[SemanticsRow]:
    """Return the rows of `rows`, the promised `semantics` rows of one property
    in one benchmark on one target, at the placement that every line on the
    promise counts: one where a check broke, the `(ranks, nodes)` of `place`
    first, then the one with the largest share of violated checks, else the one
    with the largest share of timed-out checks, the first in `rows` on a tie.
    Returns [] when no check broke or timed out. Raises nothing."""
    places: dict[tuple[int, int], list[SemanticsRow]] = {}
    for r in rows:
        places.setdefault((r.world_size, r.num_nodes), []).append(r)

    def rank(at: tuple[int, int]) -> tuple[bool, bool, float]:
        bad = sum(r.violations for r in places[at])
        late = sum(r.timed_out for r in places[at])
        checked = max(sum(r.checked for r in places[at]), 1)
        return bad > 0, at == place, (bad or late) / checked

    found = [at for at in places if rank(at)[2] > 0]
    return places[max(found, key=rank)] if found else []


def more_placements(rows: Sequence[SemanticsRow], at: Sequence[SemanticsRow]) -> str:
    """Return `, +<k> more placements`, or `, +1 more placement`, where `k`
    counts the other placements of `rows` where a check broke. `rows` are the
    promised `semantics` rows of one property in one benchmark on one target,
    and `at` the rows of the placement that `promise_rows` picks from them.
    Returns "" when the promise broke at no other placement. Raises nothing."""
    here = (at[0].world_size, at[0].num_nodes)
    k = len({(r.world_size, r.num_nodes) for r in rows if r.violations} - {here})
    return f", +{k} more placement{'s' * (k != 1)}" if k else ""


def _check_hits(s: Summary) -> list[_Hit]:
    """Return the hits of POSIX properties, each named `<benchmark> <property>` on
    its target, and of the plan's own criteria that did not pass. A promised
    property that broke, or whose checks only timed out, counts the rows that
    `promise_rows` gives, and its words name their placement after the item. A
    broken one's counts end with `more_placements`. A promised property that no
    check broke or timed out on names the placements of the selected records whose
    checks of it judged no event, as `not checked`, then `in <k> of <n>
    records` when other selected records judged events, as `evaluate` judges
    each planned repeat by its selected record. An unpromised property that
    broke sums every record. A criterion's words start with the scenario of its
    job's records or missing JobSpecs, when the summary holds one. A property's
    violations read as `CheckCounts.text` words its `check_counts`, then `, <n>
    timed out` when some checks timed out, as the verdict band words them. A
    built-in check is no criterion of the plan's own. The POSIX hits here and the
    `verify mismatch` hits of `_run_hits` name what it judged, and the run hits
    name the records of a `records` row."""
    selected = {r.run_id for r in s.runs if r.selected}
    groups: dict[tuple[str, str, str, bool], list[SemanticsRow]] = {}
    for c in s.semantics:
        key = (c.target_label, c.scenario, c.property, c.promised)
        groups.setdefault(key, []).append(c)
    hits = []
    for (t, name, prop, promised), rows in groups.items():
        item = f"{name} {prop}"
        pair = (name, prop)
        counted = promise_rows(rows) if promised else rows
        if not counted:
            by_record: dict[str, list[SemanticsRow]] = {}
            for c in rows:
                if c.run_id in selected:
                    by_record.setdefault(c.run_id, []).append(c)
            if idle := [r for r in by_record.values() if not any(c.checked for c in r)]:
                idle_at = sorted({(r[0].world_size, r[0].num_nodes) for r in idle})
                places = ", ".join(f"{n}r·{k}n" for n, k in idle_at)
                text = f"{item} at {places}: not checked"
                if len(idle) < len(by_record):
                    text += f" in {len(idle)} of {len(by_record)} records"
                hits.append(_Hit("promise not checked", t, item, len(idle), text, pair))
            continue
        head = item
        if promised:
            head += f" at {counted[0].world_size}r·{counted[0].num_nodes}n"
        checked = sum(c.checked for c in counted)
        violations = sum(c.violations for c in counted)
        timed_out = sum(c.timed_out for c in counted)
        text = f"{head}: {check_counts(counted).text()}"
        text += f", {timed_out:,} timed out" if timed_out else ""
        if promised and timed_out and not violations:
            text = f"{head}: {timed_out:,} of {checked:,} checks timed out; the "
            text += "property was not observed to break"
        if promised and violations:
            text += more_placements(rows, counted)
        if example := next((c.example for c in counted if c.example), None):
            text += f", first: {example}"
        if promised and violations:
            hits.append(_Hit("promise broken", t, item, violations, text, pair))
        elif promised and timed_out:
            hits.append(_Hit("promise inconclusive", t, item, timed_out, text, pair))
        elif not promised and violations:
            hits.append(_Hit("unpromised violation", t, item, violations, text, pair))
    scenarios = job_scenarios(s)
    targets = several_targets(s.criteria)
    for crit in own_criteria(s.criteria):
        if crit.verdict != "pass":
            kind: FindingKind = (
                "criterion failed"
                if crit.verdict == "fail"
                else "criterion inconclusive"
            )
            scenario = scenarios.get(crit.job)
            words = (scenario, crit.job, cell_text(crit.cell), crit.phase, crit.metric)
            at = " ".join(w for w in words if w)
            line = criterion_line(crit, targets)
            hits.append(
                _Hit(kind, None, at, 0, f"{scenario} {line}" if scenario else line)
            )
    return hits


def cell_text(cell: Mapping[str, Any]) -> str:
    """Return a criterion's matrix cell as the evidence ledger's cell labels word
    it: `k=v` for each param by name, its value as `param_text` gives it, then
    `ranks=<n>`, such as `fsync_dir=false ranks=4`, and "" for a job without a
    matrix. Raises nothing."""
    keys = sorted(cell, key=lambda k: (k == "ranks", k))
    return " ".join(f"{k}={param_text(cell[k])}" for k in keys)


def criterion_value(v: float, unit: str) -> str:
    """Return `v`, a value in the record's base unit of a criterion in `unit`, as
    the pages print it: a duration as `format_duration` gives it, in the unit
    that keeps it at 1 or more, such as `12.5 ms`, an op rate as `op_rate`, such
    as `1,000,000 ops/s`, a ratio as `ratio_text`, such as `0.80x`, a count as a
    whole number, such as `1,200 count`, and a byte rate in `unit` with
    `two_decimals`, such as `250.00 MB/s`. Raises nothing."""
    dimension, scale = UNITS[unit]
    if dimension == "time":
        return format_duration(v)
    if dimension == "op_rate":
        return op_rate(v, unit)
    if dimension == "ratio":
        return ratio_text(v)
    if dimension == "count":
        return f"{v:,.0f} {unit}"
    return f"{two_decimals(v / scale)} {unit}"


def criterion_target(c: CriterionResult) -> str:
    """Return the plan target that `c` judges: its job's, with the names of a
    target list joined by commas, then ` / <baseline_target>` for a
    `baseline_target` criterion, such as `nfs / local`. Raises nothing."""
    target = plan_target_label(c.target)
    return target if c.baseline_target is None else f"{target} / {c.baseline_target}"


def several_targets(results: Iterable[CriterionResult]) -> bool:
    """Whether `results` name two or more plan targets, counting each name of a
    target list and each `baseline_target`, so the criteria tables and lines
    name each result's target. Raises nothing."""
    names: set[str] = set()
    for r in results:
        names.update(_names(r.target))
        names.update([r.baseline_target] if r.baseline_target else [])
    return len(names) >= 2


def criteria_columns(targets: bool) -> list[str]:
    """Return the headers of the `criterion_cells` columns, with `target` when
    `targets`. Raises nothing."""
    words = ["benchmark", "job", *(["target"] if targets else []), "phase metric"]
    return [*words, "cell", "aggregate", "observed", "op", "value"]


def criterion_cells(
    c: CriterionResult, scenario: str | None, targets: bool
) -> list[str]:
    """Return the `criteria_columns(targets)` of `c` as the text report and the
    evidence page show them: `scenario`, the benchmark of its job, the job,
    `criterion_target` when `targets`, the phase and metric, `cell_text`, the
    aggregate, the observed value, the op, and the bound, the two numbers as
    `criterion_value` gives them, and `-` for a field that is unset. Raises
    nothing."""
    observed, value = _criterion_numbers(c)
    words = [scenario or "-", c.job, *([criterion_target(c)] if targets else [])]
    phase = " ".join(w for w in (c.phase, c.metric) if w)
    return [
        *words,
        phase,
        cell_text(c.cell) or "-",
        c.aggregate or "-",
        observed,
        c.op or "-",
        value,
    ]


def criterion_line(c: CriterionResult, targets: bool) -> str:
    """Return result `c` in the words of the graphs page's Dossier, the issues
    register, the run page's Health strip, and, after its benchmark, the
    `first:` of `criteria_outcome`: its phase and metric, ` on
    <criterion_target>` when `targets`, ` at <cell_text>` for a job with a
    matrix, then `: <aggregate> of <n> repeats, <observed> against <op>
    <bound>`, with the numbers as `criterion_value` gives them and `unknown` for
    an observed value `c` lacks, and `, <reason>` when it has one, such as
    `create ops_per_s at ranks=4: median of 3 repeats, 40,500 ops/s against >=
    100,000 ops/s`. A result on a cell's records gives its reason after the
    colon, as `semantics at ranks=4: promised property violated`. Raises
    nothing."""
    words = [w for w in (c.phase, c.metric) if w]
    words += ["on", criterion_target(c)] if targets else []
    words += ["at", cell_text(c.cell)] if c.cell else []
    if c.op is None:
        return f"{' '.join(words)}: {c.reason}"
    observed, value = _criterion_numbers(c)
    n = f"{c.repeats} repeat{'' if c.repeats == 1 else 's'}"
    seen = "unknown" if c.observed is None else observed
    text = f"{' '.join(words)}: {c.aggregate} of {n}, {seen} against {c.op} {value}"
    return text + (f", {c.reason}" if c.reason else "")


def _criterion_numbers(c: CriterionResult) -> tuple[str, str]:
    """Return the observed value and the bound of `c` as `criterion_value` gives
    them, `-` for one it lacks. An observed time of 1 or more in the bound's
    unit reads in that unit with two decimals, so one just over its bound never
    prints equal to it. A difference criterion signs the observed value, such
    as `+18.28 ms`, and `criterion_target` names its baseline."""
    if c.unit is None or c.value is None:
        return "-", "-"
    unit = UNITS[c.unit]
    difference = c.compare == "difference"
    bound = criterion_value(c.value * unit.scale, c.unit)
    if c.observed is None:
        return "-", bound
    if c.open_from_ns is not None:
        return latency_text(c.observed, c.open_from_ns), bound
    v = abs(c.observed) if difference else c.observed
    seen = criterion_value(v, c.unit)
    if unit.dimension == "time" and v >= unit.scale:
        seen = f"{two_decimals(v / unit.scale)} {c.unit}"
    if difference:
        seen = ("-" if c.observed < 0 else "+") + seen
    return seen, bound


def job_scenarios(s: Summary) -> dict[str, str]:
    """Return the scenario of each plan job of `s` with a record or a missing
    JobSpec, by job name. Raises nothing."""
    scenarios = {m["job"]: m["scenario"] for m in s.missing_jobs}
    return scenarios | {r.job: r.scenario for r in s.runs if r.job is not None}


def criteria_count(results: Sequence[CriterionResult]) -> str:
    """Return how the results of a plan verdict came out, in the words of every
    verdict sentence: `<f> failed, <i> inconclusive, <p> passed of <n> criterion
    cells` over the plan's own criteria and the `campaign` results, which the
    `plan criteria pass` gate counts too, so a worse campaign never leaves the
    count at 0 failed beside a `fail` verdict, else `no criteria of its own`;
    then, over the cells whose `semantics` or `verify` result did not pass,
    `built-in checks failed in <k> cells`, `built-in checks were inconclusive in
    <k> cells`, or both joined by `and`, else, without either kind of counted
    result or a `records` result, `built-in checks passed`; then `<c> cells have a repeat without an
    ok record` for the `records` results of a missing, failed, or skipped
    repeat, `<s> cells have a plan target mapped to more than one filesystem
    or path` for those with reason `split target`, `<l> cells have a lost
    attempt` for the `survivorship` results, and `<w> cells have a worse
    verdict in another campaign` for the `campaign` results; all joined by `, `.
    Raises nothing."""
    counted = [
        *own_criteria(results),
        *(r for r in results if r.metric == "campaign"),
    ]
    words = ["no criteria of its own"]
    if counted:
        f, i, p = (
            sum(r.verdict == v for r in counted)
            for v in ("fail", "inconclusive", "pass")
        )
        noun = "cell" if len(counted) == 1 else "cells"
        words = [
            f"{f} failed, {i} inconclusive, {p} passed of {len(counted)} criterion {noun}"
        ]
    checks = builtin_checks(results)
    failed = {(r.job, json.dumps(r.cell)) for r in checks if r.verdict == "fail"}
    unsure = {
        (r.job, json.dumps(r.cell)) for r in checks if r.verdict == "inconclusive"
    }
    said = [
        f"{verb} in {len(keys)} cell{'' if len(keys) == 1 else 's'}"
        for verb, keys in (("failed", failed), ("were inconclusive", unsure - failed))
        if keys
    ]
    records = records_results(results)
    split = sum(r.reason == SPLIT_TARGET for r in records)
    lost = sum(r.metric == "survivorship" for r in results)
    worse = sum(r.metric == "campaign" for r in results)
    if said:
        words.append("built-in checks " + " and ".join(said))
    elif not counted and not records:
        words.append("built-in checks passed")
    for n, what in (
        (len(records) - split, "a repeat without an ok record"),
        (split, "a plan target mapped to more than one filesystem or path"),
        (lost, "a lost attempt"),
        (worse, "a worse verdict in another campaign"),
    ):
        if n:
            words.append(f"{n} {'cell has' if n == 1 else 'cells have'} {what}")
    return ", ".join(words)


def criteria_outcome(
    results: Sequence[CriterionResult], scenarios: Mapping[str, str]
) -> str:
    """Return `criteria_count(results)`, then `; first: <benchmark> <line>` for
    the first failed result in plan order, other than a `records` one, else the
    first inconclusive one: the job's scenario in `scenarios`, else the job, then
    the result's `criterion_line`, so a criterion reads as the Dossier, the
    issues register, and the Health strip word it, such as `first:
    metadata.create create ops_per_s at ranks=4: median of 3 repeats, 40,500
    ops/s against >= 100,000 ops/s`. Raises nothing."""
    words = criteria_count(results)
    first = next(
        (
            r
            for v in ("fail", "inconclusive")
            for r in plan_criteria(results)
            if r.verdict == v
        ),
        None,
    )
    if first is None:
        return words
    line = criterion_line(first, several_targets(results))
    return f"{words}; first: {scenarios.get(first.job, first.job)} {line}"


LOOP_NOTE = (
    "every requirement must hold; no time is summed across planes; each "
    "requirement was measured by its own job, so contention between planes was "
    "not measured"
)
"""What the loop answer says of every plan whose criteria name planes."""


class LoopRow(NamedTuple):
    """One row of the loop answer: a result of the plan verdict, the plane
    `loop_sheet` files it under, `-` for none, its requirement in words, and its
    cell and observed value as `cell_text` and `criterion_value` give them."""

    result: CriterionRow
    plane: str
    requirement: str
    cell: str
    observed: str


def loop_sheet(summary: Summary) -> list[LoopRow]:
    """Return the loop answer of `summary`: every result of its plan verdict,
    grouped by plane in `Plane` order, then the results that name no plane, or no
    row when no criterion names a plane. A result on a job's records,
    semantics, or verify takes the plane of the job's criteria when they all
    name one. A requirement reads `<scenario> <phase> <metric> <op> <value>`,
    with `to <baseline>` after a ratio's value and `over <baseline>` after a
    difference's. Raises nothing."""
    if not any(c.plane for c in summary.criteria):
        return []
    named: dict[str, set[Plane | None]] = {}
    for c in summary.criteria:
        if c.op is not None:
            named.setdefault(c.job, set()).add(c.plane)
    rows = []
    for c in summary.criteria:
        observed, value = _criterion_numbers(c)
        words = [c.scenario, c.phase, c.metric]
        if c.op is not None:
            words += [c.op, value]
        if c.baseline_target is not None:
            over = "over" if c.compare == "difference" else "to"
            words.append(f"{over} {c.baseline_target}")
        requirement = " ".join(w for w in words if w is not None)
        planes = named.get(c.job, set())
        plane = c.plane or (next(iter(planes)) if len(planes) == 1 else None)
        rows.append(
            LoopRow(c, plane or "-", requirement, cell_text(c.cell) or "-", observed)
        )
    order = [*get_args(Plane), "-"]
    return sorted(rows, key=lambda r: order.index(r.plane))
