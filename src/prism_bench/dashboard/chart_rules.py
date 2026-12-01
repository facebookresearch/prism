# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The encoding rules of the graphs page: `part_charts` turns the cells of one part
of a benchmark into one `ChartSpec` per chart, placing x by value, naming ranks and
nodes on scale ticks, and applying the role, panel, point-count, floor, statistic,
log, and unit rules of docs/dashboards.md, and `entry_charts` picks and builds the
graph catalog's lead and support charts of the part."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from fractions import Fraction
from itertools import groupby
from typing import Any, Literal, NamedTuple, TypeGuard, TypeVar, get_args

from pydantic import Field, PrivateAttr, SerializeAsAny

from prism_bench.crosscheck import Count, share_bounds
from prism_bench.dashboard.catalog import (
    ALLOWED,
    CATALOG,
    HEADLINE,
    IDLE_RANKS,
    LADDER_METRICS,
    LOCKSTEP_PARTS,
    METRIC_DEFS,
    RANK_SPREAD_BENCHMARKS,
    RANK_SPREAD_METRICS,
    RECORDED_SCALES,
    STAT_LINES,
    ChartMetric,
    ChartReq,
    Form,
    Headline,
    IdleRanks,
    LadderStat,
    LineStat,
    RankSpreadStat,
    RecordedScale,
    StatLines,
    metric_unit,
)
from prism_bench.dashboard.common import (
    CHECK_GLYPHS,
    READ_PATTERNS,
    SKIP_CHARS,
    AttemptKey,
    CheckState,
    OpMeaning,
    Ring,
    _count,
    _num,
    _View,
    attempt_key,
    attempt_keys,
    attempt_words,
    bps,
    capacity_ring,
    capacity_sweeps,
    capacity_tick,
    capacity_value,
    check_verdict,
    control_cell,
    delay_gap,
    drawn_repeat,
    drawn_repeat_metric,
    dur,
    failed_repeats,
    one_host,
    op_meaning,
    op_noun,
    op_unit,
    outcome_note,
    per_op,
    race_text,
    read_as,
    repeat_order,
    short_names,
    tick_label,
)
from prism_bench.dashboard.stragglers import (
    RankOmission,
    Stragglers,
    kept_slow_ops,
    rank_rate_ratios,
    reduce_stragglers,
    working_rank_rates,
)
from prism_bench.plan.evaluate import RATE_MISSED_BELOW, fixed_work, rate_missed
from prism_bench.record import Pass, ScanRecord, WorkloadInfo
from prism_bench.record import Role as PhaseRole
from prism_bench.scenarios import load_scenario
from prism_bench.scenarios.agent import PART_CLASS
from prism_bench.scenarios.agent_profiles import MIX_CLASSES
from prism_bench.scenarios.coord import mount_class, visibility_roles
from prism_bench.scenarios.think import THINK_PARAMS, has_think, think_words
from prism_bench.stats import above
from prism_bench.storage.faults import fault_counts, met_faults
from prism_bench.summary import (
    _NODE_CREDITED,
    LOCAL_FS,
    MIN_FAIR_AGENTS,
    NOT_SET,
    SCALING_EFFICIENCY,
    SCALING_P99,
    SCALING_SLOWEST,
    SIZES,
    AgentCostRow,
    AgentScalingRow,
    Aggregate,
    AttemptRow,
    CampaignRow,
    CapacitySurfaceRow,
    CellRow,
    Direction,
    HazardRow,
    LeadMapRow,
    NodeRow,
    PhaseRow,
    RankRow,
    RunRow,
    ScalingLevel,
    SemanticsRow,
    SlowOpRow,
    Summary,
    SurfaceLevel,
    ToolClass,
    cell_costs,
    control_placement,
    cost_flags,
    counts_as_result,
    defect_tests,
    format_turn_count,
    gated_scope,
    group_key,
    hollow_reasons,
    job_has_record,
    lead_value_text,
    margin_text,
    node_local_label,
    param_label,
    param_text,
    part_confounds,
    phase_params,
    run_params,
    scaling_gap,
    shared_scope,
    size_label,
    sweep_hollow,
)
from prism_bench.survivorship import attempt_doubt
from prism_bench.units import decimal_text, efficiency_text, latency_text, percent_text

Role = Literal["numeric-x", "categorical", "held", "variant"]
"""What a varying param does to a chart. A `numeric-x` param may be the x axis, a
`categorical` one makes facet columns or a held select, a `held` one a held select,
and a `variant` one splits the part."""

ROLES: dict[str, Role] = {
    "section": "categorical",
    "access": "categorical",
    "agents_per_rank": "held",
    "api": "categorical",
    "assign": "categorical",
    "attempts": "held",
    "block_size": "numeric-x",
    "boards": "held",
    "browses": "held",
    "busy_timeout_ms": "held",
    "bytes_per_op": "held",
    "cache": "categorical",
    "change": "categorical",
    "check": "categorical",
    "checkout_workers": "held",
    "checkpoint_dir": "held",
    "cleanup": "categorical",
    "cleanup_errors": "held",
    "commit": "categorical",
    "compact": "held",
    "compression": "categorical",
    "consume": "categorical",
    "consumers": "held",
    "content": "categorical",
    "dataset_dir": "held",
    "db": "categorical",
    "device": "categorical",
    "dir_files": "held",
    "dirs": "held",
    "dtype": "categorical",
    "durability": "categorical",
    "duration_s": "variant",
    "edit_files": "held",
    "edit_mode": "categorical",
    "entries_per_dir": "numeric-x",
    "episodes": "held",
    "evaluators": "held",
    "env_profile": "categorical",
    "event": "categorical",
    "events": "held",
    "experiments_per_rank": "held",
    "extra_path_entries": "held",
    "fail_rank": "held",
    "fanout": "held",
    "file_size": "numeric-x",
    "files": "held",
    "files_per_commit": "held",
    "files_per_dir": "held",
    "files_per_rank": "held",
    "flush": "categorical",
    "flush_every": "held",
    "flush_interval_ms": "held",
    "flushes": "held",
    "fresh": "categorical",
    "fsync_dir": "categorical",
    "git_status": "categorical",
    "harness": "categorical",
    "herd": "categorical",
    "herd_classes": "held",
    "herd_gap_ms": "held",
    "herd_ops": "held",
    "herd_warmup": "held",
    "history_attempts": "numeric-x",
    "hold_ms": "numeric-x",
    "holder": "categorical",
    "home_target": "held",
    "hooks_per_call": "held",
    "hot": "categorical",
    "index": "categorical",
    "io_mode": "categorical",
    "iterations": "held",
    "job": "variant",
    "journal": "categorical",
    "keep": "categorical",
    "keep_versions": "held",
    "key_dirs": "numeric-x",
    "keys": "held",
    "layout": "categorical",
    "list": "categorical",
    "listings": "held",
    "lock_files": "held",
    "lock_kind": "categorical",
    "lookup": "categorical",
    "max_tensor_share": "held",
    "memory_files": "held",
    "memory_scan": "categorical",
    "memory_target": "held",
    "method": "categorical",
    "missing_lookups": "held",
    "mix": "categorical",
    "mode": "categorical",
    "module": "held",
    "modules": "held",
    "mutate": "categorical",
    "names": "categorical",
    "node_sweep": "variant",
    "note_size": "held",
    "num_files": "numeric-x",
    "ops": "numeric-x",
    "ops_per_rank": "held",
    "order": "categorical",
    "pairing": "categorical",
    "payload": "categorical",
    "payload_size": "held",
    "peer_reads": "held",
    "pkgs_dir": "categorical",
    "placement": "categorical",
    "poll": "categorical",
    "poll_interval_ms": "held",
    "pollers_per_rank": "numeric-x",
    "pool_bytes": "held",
    "post_size": "held",
    "posts_per_flush": "held",
    "probe_gap_ms": "held",
    "probe_ops": "held",
    "probe_root": "categorical",
    "probes": "held",
    "procs_per_rank": "held",
    "publish": "categorical",
    "pycache": "categorical",
    "python": "held",
    "quiet_ms": "categorical",
    "range_bytes": "numeric-x",
    "read_fraction": "numeric-x",
    "read_interval_ms": "held",
    "read_peer": "held",
    "readers": "held",
    "readers_per_rank": "held",
    "reap": "categorical",
    "reap_holder": "categorical",
    "record_median": "held",
    "record_sigma": "held",
    "record_size": "numeric-x",
    "record_sizes": "categorical",
    "records_per_call": "held",
    "records_per_rank": "held",
    "records_per_s": "numeric-x",
    "records_per_writer": "held",
    "release": "categorical",
    "replace_interval_ms": "held",
    "replaces": "held",
    "repo_url": "held",
    "require": "held",
    "revisit_s": "numeric-x",
    "rounds": "held",
    "row_size": "held",
    "save_ranks": "held",
    "scan_rate": "numeric-x",
    "scratch_target": "held",
    "seal_interval_s": "held",
    "search": "categorical",
    "search_files": "held",
    "search_path": "held",
    "seed": "held",
    "segment_bytes": "numeric-x",
    "sessions_per_rank": "held",
    "setup_rank": "held",
    "shards": "held",
    "share": "categorical",
    "share_group": "held",
    "size_distribution": "categorical",
    "sleep_ns": "held",
    "source_dir": "held",
    "source_pkgs": "held",
    "spawn_control": "categorical",
    "spec": "held",
    "start_method": "categorical",
    "stat_entries": "categorical",
    "stat_peer": "held",
    "state_every": "held",
    "straggler_rank": "held",
    "straggler_sleep_ns": "held",
    "style": "categorical",
    "synchronous": "categorical",
    "target_bytes": "numeric-x",
    "tasks_per_rank": "held",
    "tensor_size_distribution": "categorical",
    "think_dist": "categorical",
    "think_max_ms": "held",
    "think_ms": "held",
    "think_profile": "categorical",
    "think_scale": "categorical",
    "think_sigma": "held",
    "timeout_s": "held",
    "tolerance_ns": "held",
    "total_bytes": "numeric-x",
    "tree_depth": "held",
    "tree_files": "held",
    "tree_profile": "categorical",
    "truncate": "categorical",
    "txns_per_rank": "held",
    "unit": "categorical",
    "value_size": "held",
    "verify": "categorical",
    "walk": "categorical",
    "warmup_ops": "held",
    "workspace_target": "held",
    "writer": "categorical",
    "writer_fd": "categorical",
    "writer_placement": "categorical",
    "writers": "held",
    "writers_at": "categorical",
    "writers_per_rank": "held",
    "zipf_s": "held",
}
"""The `Role` of every `Params` field of every registered scenario. A param a newer
build adds counts as `variant` until it has a row here."""

X_PARAMS = (
    "ranks",
    "nodes",
    "agents_total",
    "file_size",
    "target_bytes",
    "block_size",
    "record_size",
    "range_bytes",
    "read_fraction",
    "num_files",
    "total_bytes",
    "entries_per_dir",
    "key_dirs",
    "history_attempts",
    "hold_ms",
    "records_per_s",
    "segment_bytes",
    "scan_rate",
    "revisit_s",
    "pollers_per_rank",
    "ops",
)
"""The coordinates a line or slope may run along. `ops` is one only for
`selftest.sleep`."""

MOVES_WITH: dict[str, tuple[str, ...]] = {
    "num_files": ("total_bytes", "events", "iterations")
}
"""The params that a sweep along an x may move with it: a tree of more files
holds more bytes, and a plan runs fewer ops, or caps an agent's steps lower, on
a larger tree. Along that x, each of them that takes one value per x value is
neither held nor an x of its own, so the cells draw one line, not one dot per
value, even when the mean file size changes with the file count."""

Stat = Literal["p50", "p90", "p99", "p999", "max"]


class _Floor(NamedTuple):
    minimum: int
    noun: Literal["ops", "working ranks"]


FLOORS: dict[Stat | RankSpreadStat, _Floor] = {
    "p50": _Floor(2, "ops"),
    "p90": _Floor(10, "ops"),
    "p99": _Floor(100, "ops"),
    "p999": _Floor(1000, "ops"),
    "max": _Floor(1, "ops"),
    "slowest rank": _Floor(2, "working ranks"),
    "10th percentile rank": _Floor(10, "working ranks"),
    "fastest rank": _Floor(2, "working ranks"),
}
"""The minimum population each repeat needs for a chart statistic."""


class _FloorMiss(NamedTuple):
    floor: _Floor
    labels: tuple[str, ...]
    observed: int


def _omission_note(subject: str, miss: _FloorMiss | Literal["zero rate"]) -> str:
    if miss == "zero rate":
        return f"{subject} omitted where a repeat has a zero rate"
    where = f" at {', '.join(miss.labels)}" if miss.labels else ""
    return (
        f"{subject} omitted{where}: needs {miss.floor.minimum} {miss.floor.noun} "
        f"per repeat; repeats have {miss.observed}"
    )


_STAT: dict[str, Stat] = {
    "latency_p50_ns": "p50",
    "latency_p90_ns": "p90",
    "latency_p99_ns": "p99",
    "latency_max_ns": "max",
    "cost_p50_ns": "p50",
    "cost_p99_ns": "p99",
}
_RANK_STAT: dict[str, RankSpreadStat] = {m: s for s, m in RANK_SPREAD_METRICS.items()}
_STAT_LINE_METRICS = {
    metric: kind
    for name, kind in STAT_LINES.items()
    for _, metric in kind.metrics
    if name != "first_op" or metric == "onset_p50_ns"
}
_DELAY_STAT: dict[str, LadderStat] = {
    "delay_repeat_p50_ns": "p50",
    "delay_repeat_p99_ns": "p99",
    "delay_repeat_max_ns": "max",
}
"""The statistic of each per-repeat delay metric, which `delay_repeat_censored`
names when a repeat's timed-out polls hold its rank."""
_ORDER: tuple[ChartMetric, ...] = (
    "throughput_bps",
    "ops_per_s",
    "latency_p50_ns",
    "latency_p90_ns",
    "latency_p99_ns",
    "latency_max_ns",
    "delay_repeat_p99_ns",
)
_TOTALS = ("throughput_bps", "ops_per_s")
"""The rates of the whole job, whose ideal on a scale panel grows with the x."""
_UNKNOWN_OP = {
    "differs": "op meaning differs between the records",
    "missing": "op meaning not recorded",
    "some": "op meaning not recorded in every record",
}
"""What a ladder's title says in place of the op when its records name no one op,
by `OpMeaning.why`."""
_WORD = {
    "latency_with_max": "latency",
    "throughput_bps": "throughput",
    "throughput_per_node": "throughput per node",
    "ops_per_s": "op rate",
    "delay_repeat_p50_ns": "delay p50",
    "delay_repeat_p99_ns": "delay p99",
    "delay_repeat_max_ns": "delay max",
    "rank_spread": "rank spread",
    "first_op": "first op vs all ops",
    "onset_p50_ns": "first op p50",
    **_RANK_STAT,
}
_FACET_WORDS = {
    ("fsync_dir", "false"): "No dir fsync",
    ("fsync_dir", "true"): "Dir fsync",
}
_JUDGED_BY_SIZE = ("data.", "fio.")
_SHAPES = ("circle", "square", "triangle", "diamond")
_SPARE_SHAPES = ("triangle-down", "plus", "cross", "triangle-right")


class System(_View):
    """One system of the page, a cell's `target_label`: its name, the shorter
    name a pair phrase prints, color slot 1 to 4, and marker shape, fixed for
    the whole page."""

    name: str
    short: str
    slot: int
    shape: str


def systems_of(names: Mapping[str, Sequence[str]]) -> list[System]:
    """Return one `System` per label, in the order of the keys of `names`.
    `names` gives the entries to shorten per label. Assign slot and shape 1
    through 4, then repeat the slots with the spare shapes. Raises nothing."""
    short = short_names(names)
    return [
        System(
            name=n,
            short=short[n],
            slot=i % 4 + 1,
            shape=(_SHAPES + _SPARE_SHAPES)[i % 8],
        )
        for i, n in enumerate(names)
    ]


class LostLevel(_View):
    """An x value of a `ScaleLine` with no point because every selected record
    there failed or was skipped, and `reason`, what happened to them, such as
    `failed (io_error)`."""

    x: int
    reason: str


class Gap(NamedTuple):
    """The first level of a scale line that its peak, knee, and call cannot step
    across: its x value and, for a level whose every record failed or was
    skipped, the `LostLevel` reason, else None for a hollow point."""

    x: float
    reason: str | None

    def where(self) -> str:
        """Return what holds at the level, as `every record failed (io_error)` or
        `the point is hollow`."""
        if self.reason is None:
            return "the point is hollow"
        return f"every record {self.reason}"

    def past(self, axis: str) -> str:
        """Return the level and what holds there, as `the hollow point at 2
        ranks` or `4 ranks, where every record failed (io_error)`."""
        if self.reason is None:
            return f"the hollow point at {_count(self.x, axis[:-1])}"
        return f"{_count(self.x, axis[:-1])}, where every record {self.reason}"

    def at(self, axis: str) -> str:
        """Return the level and what holds there, as `every record at 4 ranks
        failed (io_error)` or `the point at 4 ranks is hollow`."""
        if self.reason is None:
            return f"the point at {_count(self.x, axis[:-1])} is hollow"
        return f"every record at {_count(self.x, axis[:-1])} {self.reason}"


def first_gap(
    points: Iterable[tuple[float, bool]], lost: Sequence[LostLevel]
) -> Gap | None:
    """Return the `Gap` of a scale line from its points' x values, each with
    whether it is solid, and its `lost` levels: the lowest x of a hollow point or
    a lost level, the lost level on a tie, or None when every point is solid and
    no level is lost. The rate across such a level is unmeasured, so a peak, a
    knee, or a call read past it would claim a step that no solid point shows,
    and `judge_scaling` likewise stops its frontier at the first level that does
    not count."""
    gaps = [Gap(lv.x, lv.reason) for lv in lost]
    gaps += [Gap(at, None) for at, solid in points if not solid]
    return min(gaps, key=lambda g: (g.x, g.reason is None), default=None)


def mixed_windows(fixed: Collection[bool]) -> bool:
    """Return whether some of a line's repeats did `fixed_work` and others ran
    to their time limit, given whether each repeat did `fixed_work`.
    Raises nothing."""
    return 0 < sum(not f for f in fixed) < len(fixed)


def working_ranks(repeats: Iterable[Iterable[int]]) -> int | None:
    """Return the most ranks that did one op or more in one repeat, from each
    repeat's per-rank op counts, or None for no repeat. Raises nothing."""
    return max((sum(n > 0 for n in ops) for ops in repeats), default=None)


NoCall = Literal["lost", "hollow", "mixed", "working"]
"""Why a scale line makes no call, as `scale_call` decides."""


class ScaleCall(NamedTuple):
    """A scale line's first `gap` and `why` it makes no call, or None for `why`
    when the call reads the line's points below the gap."""

    gap: Gap | None
    why: NoCall | None


def scale_call(
    x: str,
    points: Sequence[tuple[float, bool, int | None]],
    lost: Sequence[LostLevel],
    mixed: bool,
) -> ScaleCall:
    """Return the first gap of a line along `x`, such as `ranks`, `nodes`, or
    `agents_total`, and why the line makes no scaling call, the rule that the
    run page's answer and the graphs page's slope label and ideal ray share.
    `points` gives each point of the line in x order as its x, whether it is
    solid, and its working-rank count, and `lost` its levels whose every record
    failed or was skipped. `why` is `lost` when fewer than two solid points lie
    below the first lost level, else `hollow` when fewer than two points lie
    below the gap, else `mixed` when `mixed` says that some of the line's
    repeats ran to their time limit and others ran out of work, else `working`
    when the line runs along `ranks` and every point below the gap had one
    working-rank count, else None, and the call then reads the points below the
    gap. Raises nothing."""
    gap = first_gap(((at, ok) for at, ok, _ in points), lost)
    stop = min((lv.x for lv in lost), default=None)
    found = [p for p in points if stop is None or p[0] < stop]
    if stop is not None and sum(ok for _, ok, _ in found) < 2:
        return ScaleCall(gap, "lost")
    read = [p for p in points if gap is None or p[0] < gap.x]
    if len(read) < 2:
        return ScaleCall(gap, "hollow")
    if mixed:
        return ScaleCall(gap, "mixed")
    if x == "ranks":
        counts = {w for _, _, w in read}
        if None not in counts and len(counts) == 1:
            return ScaleCall(gap, "working")
    return ScaleCall(gap, None)


class _RankSpread(NamedTuple):
    """Rank rate ratios over repeats, the counts used for floors and footnotes,
    and the slowest rank's readout for the repeat that `drawn_repeat` picks."""

    values: dict[RankSpreadStat, Aggregate]
    min_working: int
    max_idle: int
    slowest_note: str | None


class WorstOp(NamedTuple):
    """The slowest kept slow op of a cell's repeats when another repeat holds it
    and it is slower than every op the chart's repeat kept. It gives the latency,
    the repeat's one-based position in repeat order, and its record ID."""

    latency_ns: int
    repeat: int
    run_id: str


class _StragglerRepeat(NamedTuple):
    """The repeat that `drawn_repeat` picks, with its one-based position.
    `worst` is the cell's `WorstOp` from another repeat, else None."""

    run_id: str
    repeat: int
    median: str
    view: Stragglers
    worst: WorstOp | None


class AttemptNote(_View):
    """A Dossier note about one job's attempts and its link to Evidence."""

    text: str
    href: str


class Cell(NamedTuple):
    """One `cells` row with what the engine reads beside it: its params, a list of
    one value as that value, `file_size` from a data phase's name, its
    `scenario_version`, each repeat's `ops`, whether a repeat ran on a busy
    client, for a `metadata.stat` peer run the repeat with the fewest ranks
    that stat files another node created, `cross_node_ranks` of its `ranks`
    rows of the cell's phase, role, and pass, else None, `sweep`, the
    `summary.sweep_hollow` of a cell that is a level of an `agent_scaling`
    sweep, else None, `confounds`, the `summary.part_confounds` of
    another `agent.session` or `agent.tools` cell, `hollow`, the words of
    `summary.hollow_reasons` joined with commas, `works`, the `workload` of each
    of its records, None for a record that names no op of the cell's scenario,
    as a neighbor job's record names the victim's only, `failed`, its
    `common.failed_repeats` caveat, None when no selected record of its cell
    failed, `fixed`, whether each repeat did `fixed_work`, and `working`, the
    `working_ranks` of its repeats, None for a cell with a role or a direction
    other than `all`. `rank_spread` gives the working ranks' relative rates and
    the spread chart's evidence. `stragglers` gives the profiles and slowest
    nodes, ranks, and ops of the repeat that `drawn_repeat` picks.
    `onset` aggregates the median first-op latency from each repeat.
    `attempts` gives, after failed repeats, the `attempt_words` of the attempts
    that `attempt_keys` finds for the cell's records, leaving the mark solid.
    `attempt_notes` links each affected job to Evidence."""

    row: CellRow
    params: dict[str, Any]
    version: int | None
    ops: list[int]
    busy: bool
    cross_node: tuple[int, int] | None = None
    sweep: list[str] | None = None
    confounds: tuple[str, ...] = ()
    hollow: str = ""
    works: tuple[WorkloadInfo | None, ...] = ()
    failed: str | None = None
    fixed: tuple[bool, ...] = ()
    working: int | None = None
    rank_spread: _RankSpread | None = None
    stragglers: _StragglerRepeat | None = None
    onset: Aggregate | None = None
    attempts: str | None = None
    attempt_notes: tuple[AttemptNote, ...] = ()


class Part(NamedTuple):
    """The cells and footnotes of one part. The footnotes name each param without
    a role that split the part. `reasons` holds the `Reasons` of the benchmark's
    records and planned jobs whose params `holds` its variant. `variant` holds
    the value of each variant param that split the part. A failed record without
    a cell must match those values to join the part's checks. `words` holds the
    part name, then `<param> <value>` for each variant param, then the word
    `card_parts` splits the part off by, if any. For a part from
    `sectioned_job_parts`, `words` holds only the card's name. That name is the
    job's last path name or its whole path if two jobs share that last name."""

    cells: list[Cell]
    notes: list[str]
    reasons: Reasons
    variant: dict[str, Any]
    words: tuple[str, ...]


class SpecPoint(_View):
    """One mark: its x value, None on a chart without x, the median, min, and max
    over repeats, the repeats, the fewest ops of a repeat, whether it is hollow and
    why, and the cell, its `pin_key`, ranks, nodes, ranks per node, agents per
    rank and per node, None without agents, and scenario version it stands for.
    On a capacity chart, `ring` circles a
    shared sweep's first slow level, `slow`, that level as `failing` when it
    failed only on a defect, or a mixed level the scan reached, `mixed`. On the
    rank spread chart, `note` names the slowest rank of the median repeat, and on
    a checkpoint rate chart the median rate of its `DATA_REFS` data cell.
    A fio percentile at or above `open_from_ns` is a lower bound."""

    x: float | None
    median: float
    min: float
    max: float
    repeats: int
    ops_per_repeat: int
    hollow: bool
    why: str = ""
    caveats: list[str]
    cell: str
    pin: str
    ranks: int
    nodes: int
    rpn: float
    agents_per_rank: int | None
    agents_per_node: float | None
    scenario_version: int | None
    ring: Ring | None = None
    note: str | None = None
    open_from_ns: int | None = None


class OutcomePoint(SpecPoint):
    outcome: Count


class Slope(_View):
    """The change along a 2-point series, or from the first to the last point a
    scale line's scaling call reads. It gives the ratio of the medians, the
    ratio an ideal system would show on a scale panel, None on any other x, the
    printed label, and the lever that moved. For a total rate along ranks or
    nodes, it also keeps efficiency as a whole percent for the label."""

    ratio: float
    ideal: float | None
    label: str
    lever: str
    efficiency: str | None = Field(default=None, exclude=True)


class Series(_View):
    """The points of one system at one facet value and held values, as a dot,
    a slope, or a line. `system` and `lane` name it and match its reference
    lines together with `facet` and `held`. A `control`
    series is a node-local control, drawn gray and dashed beside the shared
    systems. An `open` series is drawn with open marks, so on its chart a
    hollow point keeps its fill or openness and takes a dashed outline. `stat`
    names the statistic of a stat line."""

    system: str
    slot: int
    shape: str
    facet: str | None
    held: dict[str, str]
    form: Literal["dots", "slope", "line"]
    slope: Slope | None
    points: list[SerializeAsAny[SpecPoint]]
    control: bool = False
    open: bool = False
    lane: str = ""
    stat: LineStat | None = None


_ScaleValues = dict[tuple[str | None, LineStat | None], dict[str, SpecPoint]]


class Ref(_View):
    """A thin line of the series at `system`, `lane`, `facet`, and `held`, or of
    the whole chart when `system` is None, from (`x0`, `y0`) to (`x1`, `y1`): the
    `ideal` ray of a scale panel, from the first point its scaling call reads
    to the value an ideal system would reach at the last point the call reads,
    or of a capacity chart, from the 1-agent rate to that rate times the
    highest level, a horizontal `bound` of the slowdown rule, or a vertical
    `timer`, a client attribute cache time on a chart along `revisit_s`."""

    kind: Literal["ideal", "bound", "timer", "curve"]
    system: str | None = None
    lane: str = ""
    facet: str | None
    held: dict[str, str]
    x0: float
    y0: float
    x1: float
    y1: float
    label: str


class Curve(Ref):
    curve: tuple[tuple[float, float], ...]


class XAxis(_View):
    """The x axis: the coordinate, its kind, log2 or none, its values in order, one
    tick label per value, the short label of each tick of a scale axis, which a
    chart draws where the tick labels would come within 6 px of each other, empty
    on any other axis, and its title."""

    param: str | None
    kind: Literal["scale", "size", "count", "none"]
    scale: Literal["log2", "none"]
    values: list[float]
    ticks: list[str]
    short: list[str]
    title: str


class YAxis(_View):
    """The y axis: the metric, its record unit, log or linear from 0, the least and
    greatest plotted value with whiskers, which way is better, and for a latency
    its statistic and population. A derived metric names its formula."""

    metric: str
    unit: str
    scale: Literal["log", "linear"]
    lo: float
    hi: float
    stat: Stat | None
    stat_label: str | None
    direction: Literal["higher", "lower", "none"]
    population: str | None
    derived: bool
    formula: str | None
    title: str = ""


class Facet(_View):
    """The categorical param whose values are the chart's columns, with each
    column's heading."""

    param: str
    values: list[str]
    labels: list[str]


class Held(_View):
    """A param that varies in the part but not along a series, with its values and
    the one shown by default."""

    param: str
    values: list[str]
    default: str


class Coverage(_View):
    """The systems with a point in the chart, of the systems on the page, and why
    each other system has none: `no record`, or its `missing_reasons`, such as
    `failed: <error_kind>`, `skipped: <error_kind>`, or `missing record`, with
    the `attempt_words` of the attempts that `attempt_keys` finds for the
    records and jobs that give the reason on that system.
    `places` gives, by placement label, why each system that has a reason there
    has no cell there, so a chart read at one placement never takes the reason
    of another."""

    have: list[str]
    of: list[str]
    reasons: dict[str, str]
    places: dict[str, dict[str, str]]


class Reasons(NamedTuple):
    """Why each target has no cell of one benchmark, by target label: `anywhere`,
    its `missing_reasons` over every placement, and `at`, by placement label, its
    `missing_reasons` at that placement."""

    anywhere: dict[str, str]
    at: dict[str, dict[str, str]]

    def coverage(
        self,
        have: Sequence[str],
        order: Sequence[str],
        reasons: Mapping[str, str] | None = None,
    ) -> Coverage:
        """Return the `Coverage` of a chart in which the systems `have`, of the
        systems `order`, have a point, each other system's reason from
        `reasons`, when given, else from `anywhere`. Raises nothing."""
        given = self.anywhere if reasons is None else reasons
        return Coverage(
            have=list(have),
            of=list(order),
            reasons={n: given.get(n, "no record") for n in order if n not in have},
            places={
                p: {n: why[n] for n in order if n in why}
                for p, why in self.at.items()
                if any(n in why for n in order)
            },
        )


class ChartSpec(_View):
    """One chart of a part, in the shape of docs/dashboards.md. `type` is `line`
    when a series has 3 or more points, `slope` when one has 2, else `dots`. A
    chart whose every point is under its percentile floor keeps no series and
    says why in `footnotes`. `stats` names the statistics in the legend of a
    stat-lines chart in display order. `stat_legend` replaces `the median over
    repeats` in the legend. `stat_note` replaces `Each value is the median over
    repeats.` under statistic panels. None keeps the default in each case.
    When this chart leads, `separate_numbers` makes the card's claim, its answer
    tiles, and the Dossier numbers table read the part's headline, keeps the
    chart's own Numbers toggle, and lets a capacity chart that draws the
    selected cells take the lead when only support charts draw them. Each
    horizontal reference line gives a value and a label.
    `lane_labels` lets line ends name just the lanes when one system is drawn.
    `scope` is shared by the chart's cells."""

    id: str
    benchmark: str
    part: str
    type: Literal["dots", "slope", "line", "outcome_share"]
    panel: Literal["pack", "spread"] | None
    title: str
    x: XAxis
    y: YAxis
    series: list[Series]
    facets: Facet | None
    held: list[Held]
    refs: list[SerializeAsAny[Ref]]
    coverage: Coverage
    footnotes: list[str]
    scope: str
    stats: tuple[LineStat, ...] = ()
    stat_legend: str | None = None
    stat_note: str | None = None
    separate_numbers: bool = False
    reference_lines: tuple[tuple[float, str], ...] = ()
    lane_labels: bool = False

    _miss: _FloorMiss | Literal["zero rate"] | None = PrivateAttr(default=None)


def _part_field(text: str) -> str:
    """Escaping `%` and spaces in a free-text field keeps a part id injective
    because spaces and ` · ` separate its fields."""
    return text.replace("%", "%25").replace(" ", "%20")


class PhasePart(NamedTuple):
    """The phase, role, pass, and direction that identify a benchmark part."""

    phase: str
    role: PhaseRole | None
    pass_: Pass | None
    direction: Direction

    def suffix(self) -> tuple[str, ...]:
        """Return the role, pass, and direction other than `all`."""
        return tuple(
            w
            for w in (
                self.role,
                self.pass_,
                None if self.direction == "all" else self.direction,
            )
            if w is not None
        )

    @property
    def id(self) -> str:
        """Return the part's URL id with its phase escaped."""
        return " ".join((_part_field(self.phase), *self.suffix()))

    @property
    def label(self) -> str:
        """Return the phase, then the role, pass, and direction other than `all`.
        The words stay unescaped for display on the page."""
        return " ".join((self.phase, *self.suffix()))


_PhaseRunKey = tuple[str, str, PhaseRole | None, Pass | None]


def _phase_run_key(row: PhaseRow | RankRow | NodeRow | SlowOpRow) -> _PhaseRunKey:
    return row.run_id, row.phase, row.role, row.pass_


def _campaign_context(row: CampaignRow | None) -> str:
    """Return the note's time limit and placement, or no context without a row."""
    if row is None:
        return ""
    phrases = re.compile(
        r"(?:^|(?<= ))(?:(?:\d+ )?nodes? (?:listed|excluded)(?= |$)"
        r"|--constraint[= ]\S+|-C ?\S+)"
    )
    placement = ", ".join(
        m.group() for entry in row.sbatch for m in phrases.finditer(entry)
    )
    return f" ({row.max_job_minutes} min limit, {placement or 'placement unknown'})"


def _attempt_notes(
    summary: Summary, keys: Collection[AttemptKey], counted: Sequence[RunRow]
) -> tuple[AttemptNote, ...]:
    """Return one note per job and target of the attempts of `keys` that were
    lost or of unknown outcome. Give each campaign's attempt numbers, time
    limit, and placement. For a counted record, name each campaign whose plan
    attempt names it, in summary order then attempt order. Each note links to
    the job's first Evidence row."""
    campaigns = {c.name: _campaign_context(c) for c in summary.campaigns}
    by_run: dict[str, dict[str, None]] = {}
    for a in summary.attempts:
        if a.role == "plan" and a.run_id is not None:
            by_run.setdefault(a.run_id, {})[a.campaign] = None
    kept = {(r.job_id, r.target_label): by_run.get(r.run_id, {}) for r in counted}
    named = [a for a in summary.attempts if attempt_key(a) in keys]
    notes = []
    for key in sorted({(a.job_id, a.target_label) for a in named}):
        groups: dict[str, dict[str, list[int]]] = {}
        for a in named:
            if (a.job_id, a.target_label) != key or (
                doubt := attempt_doubt(a.outcome)
            ) is None:
                continue
            outcome = "lost" if doubt == "lost" else "outcome unknown"
            groups.setdefault(a.campaign, {}).setdefault(outcome, []).append(a.attempt)
        if not groups:
            continue
        clauses = []
        for name in dict.fromkeys((*campaigns, *groups)):
            for outcome in ("lost", "outcome unknown"):
                if numbers := groups.get(name, {}).get(outcome):
                    noun = "attempt" if len(numbers) == 1 else "attempts"
                    attempts = ", ".join(str(n) for n in sorted(numbers))
                    clauses.append(
                        f"{outcome} in {name} {noun} {attempts}"
                        f"{campaigns.get(name, '')}"
                    )
        if key in kept:
            names = kept[key]
            source = " and ".join(
                name + campaigns.get(name, "")
                for name in dict.fromkeys((*campaigns, *names))
                if name in names
            )
            clauses.append(f"counted record from {source or 'an unknown campaign'}")
        job_id, _ = key
        notes.append(
            AttemptNote(
                text=f"job {job_id}: " + "; ".join(clauses),
                href=f"../evidence.html#job-{job_id}",
            )
        )
    return tuple(notes)


def _worst_op(
    repeats: Sequence[PhaseRow],
    slow_ops: Mapping[_PhaseRunKey, Sequence[SlowOpRow]],
    picked: int,
) -> WorstOp | None:
    """Return the `WorstOp` of `repeats`, given in repeat order, against repeat
    `picked`, else None."""
    maxima = [
        max(
            (
                o.latency_ns
                for o in kept_slow_ops(p, slow_ops.get(_phase_run_key(p), ()))
            ),
            default=None,
        )
        for p in repeats
    ]
    highest = maxima[picked]
    worst = None
    for i, latency in enumerate(maxima):
        if latency is not None and (highest is None or latency > highest):
            worst = WorstOp(latency, i + 1, repeats[i].run_id)
            highest = latency
    return worst


def parts_of(summary: Summary) -> dict[str, dict[str, Part]]:
    """Return the `Part`s of `summary` by benchmark and part id, with cells in
    `cells` order. A part is a phase, role, pass, and direction. It includes a
    direction only where its phase has two. A data phase `read-<bytes>` counts
    as `read` at that `file_size`. A `metadata.stat` phase `stat-<s>` counts as
    `stat` at that `revisit_s`. A variant param that varies, or one without a
    role, splits a part into one per value. A param without a role gets a
    footnote. The key is the part's `PhasePart.id` followed by
    ` · <param> <value>` for each splitting param. The key escapes `%` and
    spaces in each param and value. `words` holds the same words unescaped.
    A neighbor job's load, a cell of role `neighbor`, forms no part because
    its record holds the victim's params. The cell's records give the job ids
    and target labels for its attempts. Raises ValueError when the summary
    gives a stragglers cell a median value that none of its repeats holds."""
    runs: dict[str, list[RunRow]] = {}
    others: dict[str, list[RunRow]] = {}
    for r in summary.runs:
        if counts_as_result(r.selected, r.status):
            runs.setdefault(r.cell, []).append(r)
        else:
            others.setdefault(r.cell, []).append(r)
    ops: dict[tuple[Any, ...], list[int]] = {}
    fixed: dict[tuple[Any, ...], list[bool]] = {}
    spread_keys: set[_PhaseRunKey] = set()
    spread_repeats: dict[tuple[Any, ...], list[PhaseRow]] = {}
    for p in summary.phases:
        if p.sweep_nodes is None:
            key = group_key(p)
            ops.setdefault(key, []).append(p.ops)
            fixed.setdefault(key, []).append(fixed_work(p))
            if p.scenario in RANK_SPREAD_BENCHMARKS and p.direction == "all":
                spread_keys.add(_phase_run_key(p))
                spread_repeats.setdefault(key, []).append(p)
    ranks: dict[_PhaseRunKey, list[RankRow]] = {}
    for k in summary.ranks:
        if k.sweep_nodes is None:
            ranks.setdefault(_phase_run_key(k), []).append(k)
    nodes: dict[_PhaseRunKey, list[NodeRow]] = {}
    for n in summary.nodes:
        if n.sweep_nodes is None and (key_run := _phase_run_key(n)) in spread_keys:
            nodes.setdefault(key_run, []).append(n)
    slow_ops: dict[_PhaseRunKey, list[SlowOpRow]] = {}
    for o in summary.slow_ops:
        if o.sweep_nodes is None and (key_run := _phase_run_key(o)) in spread_keys:
            slow_ops.setdefault(key_run, []).append(o)
    split = Counter(
        (c.cell, c.phase, c.role, c.pass_)
        for c in summary.cells
        if c.direction != "all"
    )
    found: dict[str, dict[PhasePart, list[Cell]]] = {}
    for c in summary.cells:
        if c.role == "neighbor":
            continue
        if c.direction != "all" and split[(c.cell, c.phase, c.role, c.pass_)] < 2:
            continue
        rows = runs.get(c.cell, [])
        other = others.get(c.cell, [])
        job_keys = attempt_keys(summary.attempts, (*rows, *other))
        attempts = attempt_words(summary.attempts, job_keys)
        kind, params = phase_params(c, rows[0] if rows else None)
        peer = params.get("stat_peer") if c.scenario == "metadata.stat" else None
        run_keys = [(r.run_id, c.phase, c.role, c.pass_) for r in rows]
        rank_repeats = [ranks.get(k, []) for k in run_keys]
        key = group_key(c)
        works = tuple(r.workload for r in rows)
        by_bytes = c.rate_metric == "throughput_bps"
        ranks_omitted: RankOmission | None = None
        if c.scope == _NODE_CREDITED:
            ranks_omitted = "node_credited"
        elif any(w is not None and w.synchronized for w in works):
            ranks_omitted = "synchronized"
        elif (c.scenario, c.phase) in LOCKSTEP_PARTS:
            ranks_omitted = "lockstep"
        repeats = sorted(spread_repeats.get(key, ()), key=repeat_order)
        repeat_view = None
        if repeats:
            i = drawn_repeat(c, repeats)
            phase = repeats[i]
            key_run = _phase_run_key(phase)
            unit = (
                "B/s"
                if by_bytes
                else op_unit(
                    c.scenario, c.phase, op_meaning((c.phase, w) for w in works)
                )
            )
            repeat_view = _StragglerRepeat(
                phase.run_id,
                i + 1,
                {
                    "latency_p99_ns": "median p99",
                    "latency_p50_ns": "median p50",
                    "latency_max_ns": "median max",
                }.get(drawn_repeat_metric(c), "median rate"),
                reduce_stragglers(
                    phase,
                    ranks.get(key_run, ()),
                    nodes.get(key_run, ()),
                    slow_ops.get(key_run, ()),
                    unit,
                    ranks_omitted=ranks_omitted,
                ),
                worst=_worst_op(repeats, slow_ops, i),
            )
        cell = Cell(
            row=c,
            params=params,
            version=rows[0].scenario_version if rows else None,
            ops=ops.get(key, []),
            busy=any(r.client_idle is False for r in rows),
            cross_node=min(cross_node_ranks(p, peer) for p in rank_repeats)
            if isinstance(peer, int) and peer > 0 and rows
            else None,
            sweep=sweep_hollow(summary.agent_scaling, c),
            confounds=tuple(part_confounds(summary.agent_scaling, c, summary.cells)),
            hollow=", ".join(hollow_reasons(summary.agent_scaling, c, summary.cells)),
            works=works,
            failed=failed_repeats(other, c.repeats),
            attempts=attempts,
            attempt_notes=_attempt_notes(summary, job_keys, rows) if attempts else (),
            fixed=tuple(fixed.get(key, ())),
            working=working_ranks([k.ops for k in p] for p in rank_repeats)
            if c.role is None and c.direction == "all"
            else None,
            rank_spread=_rank_spread(
                rank_repeats, repeat_view, c.repeats, by_bytes=by_bytes
            )
            if repeats and ranks_omitted is None
            else None,
            stragglers=repeat_view,
            onset=_onset(repeats)
            if "onset_p50_ns" in ALLOWED.get(c.scenario, ())
            else None,
        )
        part = PhasePart(kind, c.role, c.pass_, c.direction)
        found.setdefault(c.scenario, {}).setdefault(part, []).append(cell)
    out: dict[str, dict[str, Part]] = {}
    for name, parts in found.items():
        out[name] = {}
        for part, cells in parts.items():
            head = part.id
            keys = [k for k in _varying(cells) if ROLES.get(k, "variant") == "variant"]
            notes = [
                f"{k} varies and has no role in this build, so each value is its "
                "own part"
                for k in keys
                if k not in ROLES
            ]
            for one in cells:
                fields = [(k, _text(one.params.get(k))) for k in keys]
                part_id = " · ".join(
                    [head, *(f"{_part_field(k)} {_part_field(v)}" for k, v in fields)]
                )
                if part_id not in out[name]:
                    variant = {k: one.params.get(k) for k in keys}
                    out[name][part_id] = Part(
                        [],
                        notes,
                        reasons_of(summary, name, texts(variant)),
                        variant,
                        (part.label, *(f"{k} {v}" for k, v in fields)),
                    )
                out[name][part_id].cells.append(one)
    return out


def _onset(repeats: Sequence[PhaseRow]) -> Aggregate | None:
    values = sorted(p.onset_p50_ns for p in repeats if p.onset_p50_ns is not None)
    if not values or len(values) != len(repeats):
        return None
    median, lo, hi = _spread(values)
    return Aggregate(median=median, min=lo, max=hi)


def _rank_spread(
    repeats: Sequence[Sequence[RankRow]],
    drawn: _StragglerRepeat | None,
    repeat_count: int,
    *,
    by_bytes: bool,
) -> _RankSpread:
    """Divide each repeat's rank rates by its lower median and aggregate the
    ratios of the repeats that all meet a statistic's floor."""
    ratios: list[dict[RankSpreadStat, float]] = []
    working: list[int] = []
    idle: list[int] = []
    for ranks in repeats:
        ranked = working_rank_rates(ranks, by_bytes=by_bytes)
        n = len(ranked)
        working.append(n)
        idle.append(len(ranks) - n)
        values = rank_rate_ratios(ranked)
        if values is None:
            continue
        ratios.append(
            {
                "slowest rank": values[0],
                "10th percentile rank": values[(n - 1) // 10],
                "fastest rank": values[-1],
            }
        )
    min_working = min(working, default=0)
    aggregates: dict[RankSpreadStat, Aggregate] = {}
    if len(ratios) == len(repeats):
        for stat in RANK_SPREAD_METRICS:
            if min_working >= FLOORS[stat].minimum:
                median, lo, hi = _spread(sorted(values[stat] for values in ratios))
                aggregates[stat] = Aggregate(median=median, min=lo, max=hi)
    note = None
    if "slowest rank" in aggregates and drawn is not None and drawn.view.slowest_ranks:
        view = drawn.view
        rank = view.slowest_ranks[0]
        if rank.ratio is not None:
            note = (
                f"repeat {drawn.repeat} of {repeat_count}, "
                f"rank {rank.rank} on {rank.node} at {rank.ratio:.3g}×, "
                f"straggler_ratio {view.straggler_ratio:.3g} ({view.straggler_ratio_basis} ratio)"
            )
    return _RankSpread(aggregates, min_working, max(idle, default=0), note)


def missing_reasons(
    summary: Summary,
    scenario: str,
    placement: str | None = None,
    variant: Mapping[str, str] | None = None,
    phase: str | None = None,
    among: Collection[str] | None = None,
) -> dict[str, str]:
    """Return, by target label, why a target has no cell of `scenario`: each
    distinct reason of `reason_sets` once, joined by `, `. Without `placement`,
    when the reasons of a target hold at different placements, each names its
    placements, as `failed: verify_mismatch at 2r·2n, skipped: reflink not
    supported at 4r·2n`, a planned job's as its ranks, such as `missing record
    at 2r`. A target that the map leaves out has no record of `scenario` there,
    or only `ok` records, which hold `phase` when it is given. When `variant`
    holds a scenario version under `_VERSION`, a record must match it and a
    planned job ignores it. Raises nothing."""
    out = {}
    for target, whys in reason_sets(
        summary, scenario, placement, variant, among, phase
    ).items():
        ordered = sorted(whys.items(), key=lambda w: (min(w[1]), w[0]))
        placed = placement is None and len({frozenset(a) for a in whys.values()}) > 1
        out[target] = ", ".join(
            f"{why} at {', '.join(map(_place_text, sorted(at)))}" if placed else why
            for why, at in ordered
        )
    return out


def _run_values(run: RunRow) -> dict[str, Any]:
    return run_params(run) | {_VERSION: _version(run.scenario_version)}


def reason_sets(
    summary: Summary,
    scenario: str,
    placement: str | None = None,
    variant: Mapping[str, str] | None = None,
    among: Collection[str] | None = None,
    phase: str | None = None,
    *,
    word_reason: Callable[[Mapping[str, Any], str, bool], str] | None = None,
) -> dict[str, dict[str, set[tuple[int, int]]]]:
    """Return, by target label, why a target has no cell of `scenario` at
    `placement`, a label such as `2r·2n`, when given, else at the placements
    `among`, when given, among its records and jobs whose values hold
    `variant`, when given, each reason with the ranks and nodes where it holds:
    the `failure_reason` of each of its selected failed or skipped records and
    of each selected ok record that ran a node sweep, `missing record` from
    each planned job of `summary.missing_jobs` that left no record, and, with
    `phase`, `no <phase> phase` where its selected `ok` records hold no phase of
    that name, as `agent.tools` records that ran only its herd phases hold no
    `steady`. Failed, skipped, and missing reasons end with the `attempt_words`
    of the attempts that `attempt_keys` finds for the records and jobs that
    share the reason on the target and placement.
    A planned job's node count is unknown before it runs, so it gives its
    reason at every placement of its ranks, with nodes 0.
    `word_reason`, when given, words each record's `failure_reason` and
    each job's `missing record` from its params, a record's scenario version
    under `_VERSION`, the reason, and whether it is planned. When `variant`
    holds a scenario version under `_VERSION`, a record must match it and a
    planned job ignores it. Raises nothing."""

    def here(label: str) -> bool:
        return placement in (None, label) and (among is None or label in among)

    found: dict[str, dict[str, set[tuple[int, int]]]] = {}
    record_groups: dict[tuple[str, str, tuple[int, int]], list[RunRow]] = {}
    for r in cellless_runs(summary, scenario, placement, variant, among):
        why = failure_reason(r)
        if word_reason is not None:
            why = word_reason(_run_values(r), why, False)
        runs = record_groups.setdefault(
            (r.target_label, why, (r.world_size, r.num_nodes)), []
        )
        if r.status != "ok":
            runs.append(r)
    _add_reasons(
        found,
        {k: attempt_keys(summary.attempts, rs) for k, rs in record_groups.items()},
        summary.attempts,
    )
    if phase is not None:
        has = {x.run_id for x in summary.phases if x.phase == phase}
        ran: dict[str, dict[tuple[int, int], bool]] = {}
        for r in summary.runs:
            at = (r.world_size, r.num_nodes)
            if (
                r.scenario == scenario
                and counts_as_result(r.selected, r.status)
                and here(_place_text(at))
                and holds(_run_values(r), variant or {})
            ):
                seen = ran.setdefault(r.target_label, {})
                seen[at] = seen.get(at, False) or r.run_id in has
        for target, seen in ran.items():
            if bare := {at for at, held in seen.items() if not held}:
                found.setdefault(target, {})[f"no {phase} phase"] = bare
    missing_groups: dict[tuple[str, str, tuple[int, int]], list[dict[str, Any]]] = {}
    for m in recordless_jobs(summary, scenario, placement, variant, among):
        why = "missing record"
        if word_reason is not None:
            why = word_reason(m["params"], why, True)
        missing_groups.setdefault((m["target"], why, (m["ranks"], 0)), []).append(m)
    _add_reasons(
        found,
        {k: attempt_keys(summary.attempts, (), ms) for k, ms in missing_groups.items()},
        summary.attempts,
    )
    return found


def _add_reasons(
    found: dict[str, dict[str, set[tuple[int, int]]]],
    groups: Mapping[tuple[str, str, tuple[int, int]], set[AttemptKey]],
    attempts: Sequence[AttemptRow],
) -> None:
    """Add each group's reason and any attempt counts at its placement."""
    for (target, why, at), keys in groups.items():
        if keys and (words := attempt_words(attempts, keys)):
            why += f", {words}"
        found.setdefault(target, {}).setdefault(why, set()).add(at)


def cellless_runs(
    summary: Summary,
    scenario: str,
    placement: str | None = None,
    variant: Mapping[str, str] | None = None,
    among: Collection[str] | None = None,
) -> list[RunRow]:
    """Return the selected records of `scenario` that give no cell, at
    `placement` when given, else at the placements `among` when given, whose
    values hold `variant` when given, as `reason_sets` reads them. A record's
    scenario version must match when `variant` holds it under `_VERSION`.
    Planned jobs ignore that key in `reason_sets`. Raises nothing."""

    def here(label: str) -> bool:
        return placement in (None, label) and (among is None or label in among)

    return [
        r
        for r in summary.runs
        if r.scenario == scenario
        and without_cell(r)
        and here(_place_text((r.world_size, r.num_nodes)))
        and holds(_run_values(r), variant or {})
    ]


def recordless_jobs(
    summary: Summary,
    scenario: str,
    placement: str | None = None,
    variant: Mapping[str, str] | None = None,
    among: Collection[str] | None = None,
) -> Iterable[dict[str, Any]]:
    """Yield missing jobs of `scenario` without a record by `job_has_record`.
    Their ranks match `placement` and a placement in `among`, when given.
    Their params hold `variant`. Raises nothing."""
    job_ids = {r.job_id for r in summary.runs if r.job_id is not None}
    for m in summary.missing_jobs:
        ranks = f"{m['ranks']}r·"
        if (
            not job_has_record(m, job_ids)
            and m["scenario"] == scenario
            and (placement is None or placement.startswith(ranks))
            and (among is None or any(p.startswith(ranks) for p in among))
            and holds(m["params"], variant or {}, planned=True)
        ):
            yield m


def failure_reason(run: RunRow) -> str:
    """Return why `run`, a selected record without a cell, gives no point:
    `node sweep: see the run page` for an ok one, `skipped: <message>` for a
    skipped one, its `error_message` cut to `SKIP_CHARS` characters and `…`,
    else `failed: <error_kind>`, `error` for one without a kind. Raises
    nothing."""
    kind = run.error_kind.value if run.error_kind else "error"
    if run.status == "ok":
        return "node sweep: see the run page"
    if run.status == "skipped":
        text = run.error_message or kind
        cut = text if len(text) <= SKIP_CHARS else f"{text[:SKIP_CHARS].rstrip()}…"
        return f"skipped: {cut}"
    return f"failed: {kind}"


def reason_messages(summary: Summary) -> dict[str, dict[str, dict[str, str]]]:
    """Return, by scenario and target label, the whole message behind each
    `failure_reason` that a selected failed or skipped record gives, from the
    first such record: every `failed: <error_kind>`, and each skip whose reason
    cuts its message, so a page can name the message in that reason's tooltip.
    Raises nothing."""
    out: dict[str, dict[str, dict[str, str]]] = {}
    for r in summary.runs:
        if r.status == "ok" or not without_cell(r) or not r.error_message:
            continue
        why = failure_reason(r)
        if why != f"skipped: {r.error_message}":
            by_target = out.setdefault(r.scenario, {})
            by_target.setdefault(r.target_label, {}).setdefault(why, r.error_message)
    return out


def without_cell(run: RunRow) -> bool:
    """Whether `run` is a selected record that gives no cell: one that failed or
    was skipped, or an ok one that ran with `node_sweep`, whose measured phases
    are all node-sweep sub-phases, which `cells` leaves out. Raises nothing."""
    return run.selected and (
        not counts_as_result(run.selected, run.status)
        or run.params.get("node_sweep") is not None
    )


def _place_text(at: tuple[int, int]) -> str:
    """Return the label of placement `at`, its ranks and nodes, as `2r·2n`, or
    `2r` for the nodes 0 of a planned job, whose node count is unknown."""
    ranks, nodes = at
    return f"{ranks}r·{nodes}n" if nodes else f"{ranks}r"


def holds(
    params: Mapping[str, Any], variant: Mapping[str, str], planned: bool = False
) -> bool:
    """Whether `params`, a record's, hold each value of `variant`, by param the
    text `param_text` gives its value, a list param holding each of its items.
    The params of a planned job, with `planned`, also hold a value of a param
    they leave to its default, which only the run reads. Raises nothing."""
    for k, want in variant.items():
        if planned and k not in params:
            continue
        v = params.get(k)
        if all(param_label(k, x) != want for x in (v if isinstance(v, list) else [v])):
            return False
    return True


def texts(variant: Mapping[str, Any]) -> dict[str, str]:
    """Return the `param_label` of each value of `variant`. Raises nothing."""
    return {k: param_label(k, v) for k, v in variant.items()}


def reasons_of(
    summary: Summary, scenario: str, variant: Mapping[str, str] | None = None
) -> Reasons:
    """Return the `Reasons` of `scenario` in `summary` among the records and
    planned jobs whose params `holds` `variant`, with a placement for each
    placement of a record of any benchmark, so a planned job without a record
    has its reason at each placement of its ranks that the page shows. Raises
    nothing."""
    places = sorted({(r.world_size, r.num_nodes) for r in summary.runs})
    labels = [f"{r}r·{n}n" for r, n in places]
    return Reasons(
        anywhere=missing_reasons(summary, scenario, None, variant),
        at={p: missing_reasons(summary, scenario, p, variant) for p in labels},
    )


class _RecordedScale(NamedTuple):
    metric: str
    definition: RecordedScale
    values: dict[str, list[tuple[str, float | Count]]]
    notes: list[str]


_RECORDED_REPEAT_LABELS = {
    None: "pooled over repeats",
    "append": "worst repeat",
    "stale_read": "worst repeat",
    "lock_wait": "repeat with the longest wait",
}


def part_charts(
    benchmark: str,
    part: str,
    found: Part,
    systems: Sequence[System],
    summary: Summary,
    *,
    recorded: _RecordedScale | None = None,
    stat_request: ChartReq | None = None,
) -> list[ChartSpec]:
    """Return the charts of one part: for each x option, the scale first, then each
    numeric-x param that varies and is a number in every cell, one chart per
    allowed metric that a cell holds, the headline first, and per scale panel. A
    numeric-x param that some cell leaves unset is held instead. A recorded
    metric uses the same variant layout and draws only along nodes. A
    `stat_request` builds its statistics along its x with the requested facet.
    A param that takes one value in each facet column moves with the columns and
    stays free, and so does a held param that moves with the system or the placement
    (`rides`). A `MOVES_WITH` param that takes one value at each value of its x
    is no x of its own, and stays free wherever that x is the chart's x or held.
    An agent cell's `agents_per_rank` is held along every x but the scale.
    Every chart carries the part's footnotes, and its coverage reads
    `summary`'s records by `_panel_reasons`. Raises nothing."""
    cells = [c for c in found.cells if not control_cell(c.params)]
    if not cells:
        return []
    varying = _varying(cells)
    agents = any(c.row.agents is not None for c in cells)
    scale = len({(c.row.world_size, c.row.num_nodes, c.row.agents) for c in cells}) > 1
    xs = [
        k
        for k in X_PARAMS[3:]
        if k in varying
        and ROLES.get(k) == "numeric-x"
        and (k != "ops" or benchmark == "selftest.sleep")
        and all(_sort_key(c.params.get(k))[0] == 0 for c in cells)
    ]
    xs = [k for k in xs if not any(_follows(cells, k, x) for x in xs)]
    options: list[str | None] = [*(["scale"] if scale else []), *xs] or [None]
    facet = next(
        (
            k
            for k in varying
            if ROLES.get(k) == "categorical" and 2 <= len(varying[k]) <= 3
        ),
        None,
    )
    entry = CATALOG.get(benchmark)
    if entry is not None and entry.facet in varying:
        facet = entry.facet
    if recorded and recorded.definition.facet in varying:
        facet = recorded.definition.facet
    if stat_request:
        facet = next((k for k in stat_request.facets if k in varying), None)
    held = [
        k
        for k in varying
        if k != facet
        and k not in xs
        and ROLES.get(k) in ("held", "categorical", "numeric-x")
        and not (facet and _moves_with(cells, k, facet))
        and not rides(cells, k)
    ]
    charts = []
    for opt in ["scale"] if recorded else options:
        if stat_request and opt != stat_request.x:
            continue
        # The agents of the scale x move with agents per rank, which any other
        # x holds, so a line along it keeps one agent count.
        pins = [
            k
            for k in held
            if not (agents and opt == "scale" and k == "agents_per_rank")
        ] + [o for o in options if o not in (opt, None)]
        layout = _Layout(
            facet=facet,
            pinned=[
                k
                for k in pins
                if not any(_follows(cells, k, x) for x in (opt, *pins) if x)
            ],
            versions=len({c.version for c in cells}) > 1,
            notes=found.notes + recorded.notes if recorded else found.notes,
            reasons=found.reasons,
        )
        drawn = []
        metrics = [recorded.metric] if recorded else _metrics(benchmark, cells, opt)
        if stat_request:
            requested = {
                metric for _, metric in STAT_LINES[stat_request.metric].metrics
            }
            metrics = [metric for metric in metrics if metric in requested]
        panels = _panels(opt, cells, agents, nodes_only=recorded is not None)
        for metric in metrics:
            for panel, x, members in panels:
                chart = _chart(
                    benchmark, part, metric, panel, x, members, layout, recorded
                )
                if chart.series or (not recorded and chart.footnotes):
                    drawn.append((chart, members))
        best = _held_default([c for c, _ in drawn], cells, layout)
        at = {k: v for k, v in zip(layout.pinned, best) if k != "scale"}
        variant = {**texts(found.variant), **at}
        charts += [
            _finish(
                c,
                cells,
                layout,
                systems,
                best,
                _panel_reasons(summary, benchmark, variant, c, members, found),
            )
            for c, members in drawn
        ]
    return charts


def _panel_reasons(
    summary: Summary,
    benchmark: str,
    variant: Mapping[str, str],
    chart: ChartSpec,
    members: Sequence[Cell],
    found: Part,
) -> dict[str, str]:
    """Return why each system has no point in axis chart `chart` of the cells
    `members`: the `missing_reasons` of its records and planned jobs whose
    params hold `variant`, the part's variant and the chart's held values, at
    the placements of the chart's Pack or Spread panel, or at every placement
    for a chart without panels. A system without a reason there and without a
    cell among `members`, whose part has a cell or a reason at another
    placement, reads `no cell at <placements>`. Raises nothing."""
    if chart.panel is None:
        return missing_reasons(summary, benchmark, None, variant)
    places = list(dict.fromkeys(place_of(c) for c in sorted(members, key=_place_key)))
    elsewhere = {c.row.target_label for c in found.cells} | set(found.reasons.anywhere)
    elsewhere -= {c.row.target_label for c in members}
    return {
        **{n: f"no cell at {', '.join(places)}" for n in elsewhere},
        **missing_reasons(summary, benchmark, None, variant, among=places),
    }


STAT_PEER_CAVEAT = "ranks stat files another node created"
"""The words of the caveat that makes a `metadata.stat` peer point hollow, after
`<k> of <n>`, from `cross_node_ranks`."""


def cross_node_ranks(ranks: Sequence[RankRow], stat_peer: int) -> tuple[int, int]:
    """Return how many of the ranks of one `metadata.stat` phase stat files another
    node created, and how many ranks the phase has. The scenario numbers each
    group, the ranks of one role on one target, by node and then by rank, as
    `runner.rank_layout` does, and the rank at index i of a group of g stats the
    files of index `(i + stat_peer) % g` (`StatParams.stat_peer`). Raises
    nothing."""
    groups: dict[int | None, list[RankRow]] = {}
    for k in ranks:
        groups.setdefault(k.target, []).append(k)
    cross = 0
    for group in groups.values():
        nodes = [k.node for k in sorted(group, key=lambda k: (k.node, k.rank))]
        g = len(nodes)
        cross += sum(nodes[i] != nodes[(i + stat_peer) % g] for i in range(g))
    return cross, len(ranks)


PER_NODE = "throughput_bps / num_nodes, same cell"
"""The formula of the derived `throughput_per_node` metric (rule 14)."""


def slope_of(
    first: SpecPoint, second: SpecPoint, metric: str, x: str, lever: str
) -> Slope | None:
    """Return the slope of `metric` from `first` to `second` along `x`, whose
    medians are not 0. Only a scale panel, x `ranks` or `nodes`, has an ideal: the
    ratio of the x values for a total rate, as perfect scaling would give, and 1
    for a per-node rate, a latency, or a time. A total rate on a scale panel also
    keeps its efficiency, the gain of its unrounded medians over the ideal,
    in whole percent for the label. Along any other x the label is the
    measured ratio alone. Return None if either median is a lower bound.
    Raises nothing."""
    if any(
        p.open_from_ns is not None and p.median >= p.open_from_ns
        for p in (first, second)
    ):
        return None
    assert first.x is not None and second.x is not None
    ratio = round(second.median / first.median, 3)
    if x not in ("ranks", "nodes"):
        return Slope(ratio=ratio, ideal=None, label=f"×{_times(ratio)}", lever=lever)
    efficiency = None
    if metric in _TOTALS:
        ideal = second.x / first.x
        label = f"×{_times(ratio)} of ideal ×{_times(ideal)}"
        efficiency = efficiency_text(first.median, second.median, first.x, second.x)
    else:
        ideal = 1.0
        label = f"×{_times(ratio)} (ideal ×1)"
    return Slope(
        ratio=ratio, ideal=ideal, label=label, lever=lever, efficiency=efficiency
    )


def y_scale(values: Sequence[float]) -> Literal["log", "linear"]:
    """Return `log` when the largest positive value is over 10 times the smallest,
    by `stats.above`, so values exactly 10 times apart in counts, such as 1/3 and
    10/3, stay `linear` though 10 times the float 1/3 lands under the float 10/3,
    else `linear`. Raises nothing."""
    pos = [v for v in values if v > 0]
    return "log" if pos and above(max(pos), 10 * Fraction(min(pos))) else "linear"


_STRIP_MAX_MARKS = 1024
"""The most marks a strip row draws."""

_STRIP_TAIL_MARKS = 32
"""How many marks a capped strip row keeps at each end."""


_StripItem = TypeVar("_StripItem")


def _strip_values(ranked: list[_StripItem]) -> list[_StripItem]:
    """Return all of `ranked`, which is in ascending order, when it holds at most
    `_STRIP_MAX_MARKS` items. For a longer list, keep `_STRIP_TAIL_MARKS` from
    each end and fill the remaining places with evenly spaced items between
    them, rounding indices down."""
    if len(ranked) <= _STRIP_MAX_MARKS:
        return ranked
    tail = _STRIP_TAIL_MARKS
    middle = len(ranked) - 2 * tail
    count = _STRIP_MAX_MARKS - 2 * tail
    return (
        ranked[:tail]
        + [ranked[tail + i * (middle - 1) // (count - 1)] for i in range(count)]
        + ranked[-tail:]
    )


def population(scenario: str, paced: bool, synchronized: bool | None) -> str:
    """Return what one latency sample of `scenario` is: the time from scan start
    of a paced scan, one fio request, a per-rank completion time where the
    records say every rank ends each op together, one op where they say not,
    and either where they do not agree on it, `synchronized` None. Raises
    nothing."""
    if paced:
        return "time from scan start"
    if scenario == "fio.job":
        return "per request"
    if synchronized is None:
        return "per op or per-rank completion time"
    return "per-rank completion time" if synchronized else "per op"


def meaning_of(cells: Sequence[Cell]) -> OpMeaning:
    """Return the `OpMeaning` of the records of `cells`, each read at its cell's
    phase. Raises nothing."""
    return op_meaning((c.row.phase, w) for c in cells for w in c.works)


def _scan_paced(cells: Sequence[Cell]) -> bool:
    """Return True when a cell of `cells` sets `scan_rate`, so its latency is
    the time from scan start that `population` names. Raises nothing."""
    return any(c.params.get("scan_rate") is not None for c in cells)


def _varying(cells: Sequence[Cell]) -> dict[str, list[Any]]:
    """Return each param with two or more values over `cells`, by name, its values
    sorted. The name order keeps the facet and held choice the same on every run."""
    keys = sorted({k for c in cells for k in c.params})
    values: dict[str, dict[str, Any]] = {}
    for c in cells:
        for k in keys:
            v = c.params.get(k)
            values.setdefault(k, {})[_text(v)] = v
    return {
        k: sorted(vs.values(), key=_sort_key) for k, vs in values.items() if len(vs) > 1
    }


def _metrics(
    benchmark: str, cells: Sequence[Cell], opt: str | None
) -> list[ChartMetric]:
    head = HEADLINE.get(benchmark)
    lead = "throughput_bps" if head is None else headline_metric(head, cells[0])
    allowed = ALLOWED.get(benchmark, frozenset(_ORDER))
    order = (
        (*_ORDER, "throughput_per_node", "onset_p50_ns", *RANK_SPREAD_METRICS.values())
        if opt == "scale"
        else _ORDER
    )
    rows = [c.row for c in cells]
    return [
        m
        for m in dict.fromkeys((lead, *order))
        if m in allowed
        and read_as(m, rows) == m
        and any(_value(benchmark, m, c) or _floored(m, c) for c in cells)
    ]


def _short_repeat(metric: str, c: Cell) -> int | None:
    """The smallest repeat population when it falls below the metric's floor."""
    stat = _STAT.get(metric) or _RANK_STAT.get(metric)
    if stat not in FLOORS:
        return None
    floor = FLOORS[stat]
    if floor.noun == "ops":
        count = min(c.ops, default=0)
    elif c.rank_spread is not None:
        count = c.rank_spread.min_working
    else:
        return None
    return count if count < floor.minimum else None


def _floored(metric: str, c: Cell) -> bool:
    """Whether a repeat of cell `c` falls below the metric's floor."""
    return _short_repeat(metric, c) is not None


def _value(benchmark: str, metric: ChartMetric, c: Cell) -> tuple[float, ...] | None:
    """Return the median, min, and max of `metric` in cell `c`, None when it has
    none, when an op rate does not judge a data or fio cell, when a byte rate
    does not judge a fio section, or when a per-repeat delay's rank falls among
    a repeat's timed-out polls, which no value of the other repeats bounds."""
    if metric == "throughput_per_node":
        a = c.row.throughput_bps
        n = c.row.num_nodes
        return None if a is None else (a.median / n, a.min / n, a.max / n)
    if (
        metric == "ops_per_s"
        and benchmark.startswith(_JUDGED_BY_SIZE)
        and c.row.rate_metric != "ops_per_s"
    ):
        return None
    if (
        metric == "throughput_bps"
        and benchmark == "fio.job"
        and (c.row.rate_metric != "throughput_bps")
    ):
        return None
    if _DELAY_STAT.get(metric) in (c.row.delay_repeat_censored or []):
        return None
    if metric == "onset_p50_ns":
        a = c.onset
    elif (stat := _RANK_STAT.get(metric)) is not None:
        a = c.rank_spread.values.get(stat) if c.rank_spread is not None else None
    else:
        a = getattr(c.row, metric)
    return None if a is None else (a.median, a.min, a.max)


def _panels(
    opt: str | None, cells: Sequence[Cell], agents: bool, *, nodes_only: bool = False
) -> list[tuple[Literal["pack", "spread"] | None, str | None, list[Cell]]]:
    """Return the panels of x option `opt`: one Spread panel, x = nodes, per ranks
    per node that two or more node counts share, and one Pack panel, x = ranks, per
    node count that has two or more rank counts or a cell that no Spread panel
    shows. With `nodes_only`, every density gets a Spread panel. Agent cells
    split the same way along x = agents, so no line joins a
    step in ranks per node to a step in nodes."""
    if opt is None or opt != "scale":
        return [(None, opt, list(cells))]
    lanes: dict[float, list[Cell]] = {}
    for c in cells:
        lanes.setdefault(c.row.world_size / c.row.num_nodes, []).append(c)
    if nodes_only:
        return [("spread", "nodes", lanes[k]) for k in sorted(lanes)]
    spreads = {
        k: at for k, at in lanes.items() if len({c.row.num_nodes for c in at}) > 1
    }
    shown = {id(c) for at in spreads.values() for c in at}
    out: list[tuple[Literal["pack", "spread"] | None, str | None, list[Cell]]] = []
    for n in sorted({c.row.num_nodes for c in cells}):
        at = [c for c in cells if c.row.num_nodes == n]
        if len({c.row.world_size for c in at}) > 1 or any(
            id(c) not in shown for c in at
        ):
            out.append(("pack", "ranks", at))
    out += [("spread", "nodes", spreads[k]) for k in sorted(spreads)]
    if agents:
        return [(panel, "agents_total", at) for panel, _, at in out]
    return out


def _x(c: Cell, x: str | None) -> float | None:
    r = c.row
    if x is None:
        return None
    if x == "ranks":
        return r.world_size
    if x == "nodes":
        return r.num_nodes
    if x == "agents_total":
        return r.agents
    return float(c.params[x])


def _timer_refs(
    series: Sequence[Series], members: Sequence[Cell], lo: float, hi: float
) -> list[Ref]:
    """Return, for each series of a chart along `revisit_s` whose cells all hold
    one `attr_timers`, a line from `lo` to `hi` at its `acregmin` and its
    `acregmax` that lies within the tested intervals: the least and the most
    seconds an NFS client may keep a file's attributes before it asks the
    server again (nfs(5)). A timer comes only from a record."""
    timers = {pin_key(c.row): c.row.attr_timers for c in members}
    xs = [p.x for s in series for p in s.points if p.x is not None]
    refs: list[Ref] = []
    for s in series:
        found = [timers[p.pin] for p in s.points]
        if found[0] is None or any(t != found[0] for t in found):
            continue
        refs += [
            Ref(
                kind="timer",
                system=s.system,
                lane=s.lane,
                facet=s.facet,
                held=s.held,
                x0=float(v),
                y0=lo,
                x1=float(v),
                y1=hi,
                label=f"{k} {v} s",
            )
            for k in ("acregmin", "acregmax")
            if (v := found[0].get(k)) is not None and min(xs) <= float(v) <= max(xs)
        ]
    return refs


class _Layout(NamedTuple):
    """What every chart of one x option of a part shares: the facet param, the held
    params, whether the scenario version varies, the part's footnotes, and the
    `Reasons` of its benchmark."""

    facet: str | None
    pinned: list[str]
    versions: bool
    notes: list[str]
    reasons: Reasons


def _scale_read(x: str, group: Sequence[tuple[Cell, SpecPoint]]) -> list[SpecPoint]:
    """Return the points that the scaling call of a series along `x` reads."""
    call = scale_call(
        x,
        [(p.x, not p.hollow, c.working) for c, p in group if p.x is not None],
        (),
        mixed_windows([f for c, _ in group for f in c.fixed]),
    )
    if call.why is not None:
        return []
    return [
        p
        for _, p in group
        if call.gap is None or (p.x is not None and p.x < call.gap.x)
    ]


def _chart(
    benchmark: str,
    part: str,
    metric: str,
    panel: Literal["pack", "spread"] | None,
    x: str | None,
    members: Sequence[Cell],
    layout: _Layout,
    recorded: _RecordedScale | None = None,
) -> ChartSpec:
    """Return the chart of `metric` over `members` along `x`: its points under the
    percentile floors and the log rule, grouped into series, with forms, slopes,
    ideal rays, and footnotes. `_finish` adds the systems, held defaults, and
    coverage."""
    definition = METRIC_DEFS[metric]
    stat_lines = _STAT_LINE_METRICS.get(metric) if _is_metric(metric) else None
    fixed_log = stat_lines is not None and stat_lines.scale == "log"
    stat = _STAT.get(metric)
    rank_stat = _RANK_STAT.get(metric)
    floor_stat = stat or rank_stat
    footnotes = list(layout.notes)
    points: list[tuple[Cell, SpecPoint, str]] = []
    omitted_ticks: dict[float, str] = {}
    omitted_counts: list[int] = []
    zero_rate = False
    for c in members:
        if recorded is not None:
            for lane, value in recorded.values.get(pin_key(c.row), ()):
                if isinstance(value, Count):
                    lo, hi = share_bounds(value.k, value.n)
                    vals = (value.k / value.n, lo, hi)
                else:
                    vals = (value, value, value)
                p = _point(c, x, vals).model_copy(update={"hollow": False, "why": ""})
                if isinstance(value, Count):
                    p = OutcomePoint(**p.model_dump(), outcome=value)
                points.append((c, p, lane))
            continue
        if (count := _short_repeat(metric, c)) is not None:
            at = _x(c, x)
            if at is not None:
                omitted_ticks[at] = _tick(x, at, members)[1].replace("\n", " · ")
            omitted_counts.append(count)
            continue
        assert _is_metric(metric)
        v = _value(benchmark, metric, c)
        if v is None:
            continue
        p = _point(c, x, v, metric=metric)
        if fixed_log and p.min <= 0:
            zero_rate = True
            continue
        if rank_stat == "slowest rank" and c.rank_spread is not None:
            p = p.model_copy(update={"note": c.rank_spread.slowest_note})
        points.append((c, p, ""))
    miss: _FloorMiss | Literal["zero rate"] | None = None
    if omitted_counts and floor_stat:
        labels = dict.fromkeys(omitted_ticks[v] for v in sorted(omitted_ticks))
        miss = _FloorMiss(FLOORS[floor_stat], tuple(labels), min(omitted_counts))
        footnotes.append(_omission_note(floor_stat, miss))
    if zero_rate and floor_stat:
        miss = miss or "zero rate"
        footnotes.append(_omission_note(floor_stat, "zero rate"))
    elif zero_rate:
        footnotes.append("A zero value has no mark on the log axis.")
    scale: Literal["log", "linear"] = (
        "log"
        if fixed_log
        else y_scale([v for _, p, _ in points for v in (p.median, p.min, p.max)])
    )
    meaning = meaning_of(members)
    unit = metric_unit(metric, op_unit(benchmark, members[0].row.phase, meaning))
    if recorded:
        scale = (
            "log"
            if recorded.definition.log
            or (unit == "share" and all(p.median < 0.1 for _, p, _ in points))
            else "linear"
        )
    if scale == "log" and unit != "share" and any(p.median <= 0 for _, p, _ in points):
        footnotes.append("A zero value has no mark on the log axis.")
        points = [(c, p, lane) for c, p, lane in points if p.median > 0]
    # An agents series holds one agents per rank, so 2 ranks × 4 and 8 ranks × 1
    # never share a line; ranks per node splits it only where two of its points
    # would sit at one x. A panel of one placement and two or more agents per rank
    # has no step in ranks, so its series is the system along the agents.
    lanes = (
        len({(c.row.world_size, c.row.num_nodes) for c, _, _ in points}) > 1
        or len({c.row.agents for c, _, _ in points}) < 2
    )
    for by_node in (False, True):
        groups: dict[tuple[Any, ...], list[tuple[Cell, SpecPoint]]] = {}
        for c, p, field in points:
            extra: list[str] = []
            if layout.versions:
                extra.append(f"v{c.version}")
            if x == "agents_total" and lanes and c.row.agents is not None:
                extra.append(f"{_num(c.row.agents / c.row.world_size)}/rank")
                if by_node:
                    extra.append(f"{_count(_num(p.rpn), 'rank')}/node")
            if field:
                extra.append(field)
            f = _text(c.params.get(layout.facet)) if layout.facet else None
            held = tuple(_held_text(c, k) for k in layout.pinned)
            groups.setdefault((c.row.target_label, f, held, *extra), []).append((c, p))
        if all(len({p.x for _, p in g}) == len(g) for g in groups.values()):
            break
    series: list[Series] = []
    refs: list[Ref] = []
    shapes = (
        dict(
            zip(
                (lane for lane, _ in recorded.definition.fields),
                ("circle", "diamond", "triangle", "square"),
            )
        )
        if recorded and len(recorded.definition.fields) > 1
        else {}
    )
    for key, group in groups.items():
        group.sort(key=lambda pair: pair[1].x or 0)
        pts = [p for _, p in group]
        lane = " · ".join(key[3:])
        # A scale line keeps the ratio and ideal of the first to the last point
        # its scaling call reads (`scale_call`), and draws neither when that call
        # makes none.
        slope = None
        measured = len(pts) == 2 or (len(pts) > 2 and x in ("ranks", "nodes"))
        gated_rate = (
            panel is not None
            and metric in _TOTALS
            and gated_scope(shared_scope(c.row for c, _ in group))
        )
        if (
            recorded is None
            and (stat_lines is None or stat_lines.change)
            and x is not None
            and measured
            and not gated_rate
        ):
            read = _scale_read(x, group) if panel is not None else pts
            if read and read[0].median > 0:
                slope = slope_of(
                    read[0], read[-1], metric, x, _lever(x, read[0], read[-1])
                )
        if slope is not None and slope.ideal is not None:
            refs.append(
                Ref(
                    kind="ideal",
                    system=key[0],
                    lane=lane,
                    facet=key[1],
                    held=dict(zip(layout.pinned, key[2])),
                    x0=read[0].x or 0,
                    y0=read[0].median,
                    x1=read[-1].x or 0,
                    y1=read[0].median * slope.ideal,
                    label=f"ideal ×{_times(slope.ideal)}",
                )
            )
        series.append(
            Series(
                system=key[0],
                slot=0,
                shape=shapes.get(key[-1], "") if len(key) > 3 else "",
                lane=lane,
                facet=key[1],
                held=dict(zip(layout.pinned, key[2])),
                form="dots" if x is None else _series_form(pts),
                slope=slope,
                points=pts,
            )
        )
    forms = {s.form for s in series}
    values = sorted({p.x for s in series for p in s.points if p.x is not None})
    whiskers = [v for s in series for p in s.points for v in (p.min, p.max)]
    paced = _scan_paced(members)
    curve: tuple[tuple[float, float], ...] = ()
    if recorded and recorded.definition.reference and values:
        label, reference_value = recorded.definition.reference
        left, right = values[0], values[-1]
        samples = {*values, *(left * (right / left) ** (i / 32) for i in range(1, 32))}
        curve = tuple((v, reference_value(v)) for v in sorted(samples))
        refs.append(
            Curve(
                kind="curve",
                facet=None,
                held={},
                x0=left,
                x1=right,
                y0=curve[0][1],
                y1=curve[-1][1],
                label=label,
                curve=curve,
            )
        )
    # The page cuts an ideal ray at the plot edge, so refs set the y range only
    # when no point has a value.
    ends = (whiskers or [v for r in refs for v in (r.y0, r.y1)]) + [v for _, v in curve]
    hi = (
        1.0
        if scale == "linear" and unit in ("share", "index")
        else max(ends, default=0.0)
    )
    lo = min((v for v in ends if v > 0), default=0.0) if scale == "log" else 0.0
    derived = metric == "throughput_per_node"
    y = YAxis(
        metric=metric,
        unit=unit,
        scale=scale,
        lo=lo,
        hi=hi,
        stat=stat,
        stat_label=f"median of repeat {stat}" if stat else None,
        direction=definition.direction,
        population=population(benchmark, paced, meaning.synchronized) if stat else None,
        derived=derived,
        formula=PER_NODE if derived else None,
    )
    if x == "revisit_s":
        refs += _timer_refs(series, members, lo, hi)
    kind: Literal["scale", "size", "count", "none"] = (
        "none"
        if x is None
        else "scale"
        if x in X_PARAMS[:3]
        else "size"
        if x in SIZES
        else "count"
    )
    nodes = members[0].row.num_nodes
    rpn = members[0].row.world_size / nodes
    lane = f"{nodes}" if panel == "pack" else "" if rpn == 1 else f"{_num(rpn)}"
    ticks = [_tick(x, v, members) for v in values]
    chart = ChartSpec(
        id=":".join([benchmark, part, metric, x or "none"])
        + (f":{panel}{lane}" if panel else ""),
        benchmark=benchmark,
        part=part,
        type=(
            "outcome_share"
            if unit == "share"
            else "line"
            if "line" in forms
            else "slope"
            if "slope" in forms
            else "dots"
        ),
        panel=panel,
        title=(
            f"{recorded.definition.title} · "
            f"{_RECORDED_REPEAT_LABELS[recorded.definition.hazard]} · {scale}"
            if recorded
            else _title(part, metric, y)
        ),
        x=XAxis(
            param=x,
            kind=kind,
            scale="none" if x is None else "log2",
            values=values,
            ticks=[long for long, _ in ticks],
            short=[short for _, short in ticks] if kind == "scale" else [],
            title=_x_title(x, panel, rpn, nodes),
        ),
        y=y,
        series=series,
        facets=None,
        held=[],
        refs=refs,
        coverage=Coverage(have=[], of=[], reasons={}, places={}),
        footnotes=footnotes,
        scope=shared_scope((c.row for c in members), latency=unit == "ns"),
        lane_labels=bool(shapes),
    )
    chart._miss = miss
    return chart


def _held_default(
    charts: Sequence[ChartSpec], cells: Sequence[Cell], layout: _Layout
) -> tuple[str, ...]:
    """Return the held values that the most systems share, then the most points,
    over the series of all `charts` of one x option, so every chart of a card
    draws the value its one held select shows."""
    found: dict[tuple[str, ...], tuple[set[str], int]] = {}
    for s in (s for c in charts for s in c.series):
        key = tuple(s.held[k] for k in layout.pinned)
        names, n = found.get(key, (set(), 0))
        found[key] = (names | {s.system}, n + len(s.points))
    return max(
        found,
        key=lambda k: (len(found[k][0]), found[k][1]),
        default=tuple(_held_values(cells, k)[0] for k in layout.pinned),
    )


def _finish(
    chart: ChartSpec,
    cells: Sequence[Cell],
    layout: _Layout,
    systems: Sequence[System],
    best: tuple[str, ...],
    reasons: Mapping[str, str],
) -> ChartSpec:
    """Return `chart` with each series' system slot and shape, in system order,
    its facets, each held param's values over the part with default `best`, and
    its coverage, with the reason each system without a point has none, from
    `reasons` by system, else `no record`."""
    by_name = {s.name: s for s in systems}
    order = [s.name for s in systems]
    series = sorted(
        (
            s.model_copy(
                update={
                    "slot": by_name[s.system].slot,
                    "shape": s.shape or by_name[s.system].shape,
                }
            )
            for s in chart.series
        ),
        key=lambda s: (order.index(s.system), s.lane),
    )
    have = [n for n in order if any(s.system == n for s in series)]
    facet = None
    if layout.facet:
        values = [_text(v) for v in _varying(cells)[layout.facet]]
        facet = Facet(
            param=layout.facet,
            values=values,
            labels=[
                _FACET_WORDS.get((layout.facet, v), f"{layout.facet} {v}")
                for v in values
            ],
        )
    return chart.model_copy(
        update={
            "series": series,
            "facets": facet,
            "held": [
                Held(param=k, values=_held_values(cells, k), default=d)
                for k, d in zip(layout.pinned, best)
            ],
            "coverage": layout.reasons.coverage(have, order, reasons),
        }
    )


def _point(
    c: Cell, x: str | None, v: tuple[float, ...], *, metric: str | None = None
) -> SpecPoint:
    """Return the mark of cell `c` with median, min, and max `v`. The mark is
    hollow when `Cell.hollow` says so, by the rule of the run page, or when `c`
    is a `metadata.stat` peer run in which some rank stats files its own node
    created, so the point mixes same-node and cross-node stats. Its caveats are
    the cell's `defects`, which make it hollow, then its caveats and
    `summary.scaling_gap`, its `Cell.confounds`, for such
    a peer run how many ranks stat another node's files, `busy client` when a
    busy client ran some repeat, `Cell.failed`, `Cell.attempts`, and the reasons
    of its `Cell.sweep`. So `imbalanced`, `busy client`, failed repeats, and
    lost attempts or attempts of unknown outcome are listed and leave the mark
    solid. With a latency percentile `metric`, `open_from_ns` is the cell's
    `latency_open_from_ns`."""
    r = c.row
    caveats = [*r.defects, *r.caveats]
    caveats += [gap] if (gap := scaling_gap(r)) is not None else []
    caveats += [w for w in c.confounds if w not in caveats]
    why = c.hollow
    if c.cross_node is not None and c.cross_node[0] < c.cross_node[1]:
        peer = f"{c.cross_node[0]} of {c.cross_node[1]} {STAT_PEER_CAVEAT}"
        caveats.append(peer)
        why = f"{why}, {peer}" if why else peer
    caveats += ["busy client"] if c.busy else []
    caveats += [c.failed] if c.failed else []
    caveats += [c.attempts] if c.attempts else []
    caveats += [w for w in c.sweep or [] if w not in caveats]
    return SpecPoint(
        x=_x(c, x),
        median=v[0],
        min=v[1],
        max=v[2],
        repeats=r.repeats,
        ops_per_repeat=min(c.ops, default=0),
        hollow=bool(why),
        why=why,
        caveats=caveats,
        cell=r.cell,
        pin=pin_key(r),
        ranks=r.world_size,
        nodes=r.num_nodes,
        rpn=r.world_size / r.num_nodes,
        agents_per_rank=None if r.agents is None else r.agents // r.world_size,
        agents_per_node=None if r.agents is None else r.agents / r.num_nodes,
        scenario_version=c.version,
        open_from_ns=(
            r.latency_open_from_ns
            if metric is not None and metric.startswith("latency_p")
            else None
        ),
    )


def _lever(x: str, a: SpecPoint, b: SpecPoint) -> str:
    """Return what moved between the two points of a slope."""
    if x == "ranks":
        return f"{_num(a.rpn)} to {_num(b.rpn)} ranks/node on {_count(a.nodes, 'node')}"
    if x == "nodes":
        return f"{a.nodes} to {b.nodes} nodes at {_count(_num(a.rpn), 'rank')}/node"
    assert a.x is not None and b.x is not None
    if x == "agents_total":
        return f"{_num(a.x)} to {_num(b.x)} agents"
    if x in SIZES:
        return f"{size_label(a.x)} to {size_label(b.x)}"
    return f"{a.x:,g} to {b.x:,g} {x}"


def _tick(x: str | None, v: float, members: Sequence[Cell]) -> tuple[str, str]:
    """Return the tick of value `v` along `x` and its short form. A Spread tick
    names the nodes over the ranks, as `8 nodes` over `32 ranks`. A scale tick's
    short form is its placement, such as `8r·2n`. An agents tick names the ranks,
    nodes, agents per rank, and agents per node of every cell at `v`, one
    placement a line, and its short form leaves out the agents per rank and per
    node. A pollers tick names, per placement of the cells at `v`, the pollers
    on each node that polls, then the ranks and nodes."""
    if x == "ranks":
        ranks, nodes = int(v), members[0].row.num_nodes
        return tick_label(ranks, nodes), _place_text((ranks, nodes))
    if x == "nodes":
        nodes = int(v)
        (ranks,) = {c.row.world_size for c in members if c.row.num_nodes == nodes}
        return (
            f"{_count(nodes, 'node')}\n{_count(ranks, 'rank')}",
            _place_text((ranks, nodes)),
        )
    if x == "agents_total":
        # Placements are short, `2r·2n · 4/rank · 4/node`, so two at one tick
        # still fit beside the next tick.
        cells = [
            c
            for c in sorted(members, key=lambda c: (c.row.world_size, c.row.num_nodes))
            if c.row.agents == v
        ]
        places = [_place_text((c.row.world_size, c.row.num_nodes)) for c in cells]
        per = [
            f"{_num((c.row.agents or 0) / c.row.world_size)}/rank"
            f" · {_num((c.row.agents or 0) / c.row.num_nodes)}/node"
            for c in cells
        ]
        head = _count(int(v), "agent")
        return (
            "\n".join([head, *dict.fromkeys(map(" · ".join, zip(places, per)))]),
            "\n".join([head, *dict.fromkeys(places)]),
        )
    if x == "pollers_per_rank":
        at = sorted(
            (c for c in members if c.params[x] == v),
            key=lambda c: (c.row.world_size, c.row.num_nodes),
        )
        text = "\n".join(
            dict.fromkeys(
                f"{_count(int(v), 'poller')}/rank · {_num(_pollers_per_node(c))}/node"
                f"\n{tick_label(c.row.world_size, c.row.num_nodes)}"
                for c in at
            )
        )
        return text, text
    text = size_label(v) if x in SIZES else f"{v:,g}"
    return text, text


def _pollers_per_node(c: Cell) -> float:
    """Return the poller processes on each node that polls in `coord.visibility`
    cell `c`: its partners (`visibility_roles`) times `pollers_per_rank`, over
    the nodes that hold them."""
    rpn = c.row.world_size // c.row.num_nodes
    partners = visibility_roles(c.params["pairing"], c.row.world_size, rpn)[1]
    pollers = int(c.params["pollers_per_rank"]) * len(partners)
    return pollers / len({i // rpn for i in partners})


def param_word(param: str) -> str:
    """Return how a title names `param`: its `PARAM_WORDS` entry, else the name
    with spaces for underscores and a `_s` or `_ms` suffix dropped. Raises
    nothing."""
    if param in PARAM_WORDS:
        return PARAM_WORDS[param]
    for suffix in ("_ms", "_s"):
        if param.endswith(suffix):
            param = param[: -len(suffix)]
            break
    return param.replace("_", " ")


PARAM_WORDS = {
    "cache": "client cache",
    "fsync_dir": "dir fsync",
    "io_mode": "I/O mode",
    "file_size": "file size",
    "block_size": "block size",
    "record_size": "record size",
    "target_bytes": "checkpoint size",
    "checkpoint.dcp_save:target_bytes": "state dict tensor bytes per rank",
    "checkpoint.dcp_load:target_bytes": "shard tensor bytes per rank",
    "checkpoint.dcp_load_full:target_bytes": "whole state dict tensor bytes",
    "checkpoint.torch_save:target_bytes": "tensor bytes per writer file",
    "checkpoint.torch_load:target_bytes": "tensor bytes per checkpoint file",
    "agents_total": "agents",
    "num_files": "files",
    "entries_per_dir": "entries per dir",
    "scan_rate": "scan rate",
    "revisit_s": "revisit interval in s",
}
"""How a chart title, axis, chip, or select names a param, where its name is not
plain words. A `<benchmark>:<param>` key names the param on that benchmark's
chips and selects."""


def _x_title(
    x: str | None, panel: Literal["pack", "spread"] | None, rpn: float, nodes: int
) -> str:
    if x == "agents_total":
        lane = (
            f" on {_count(nodes, 'node')}"
            if panel == "pack"
            else f" at {_count(_num(rpn), 'rank')}/node"
            if panel == "spread"
            else ""
        )
        return (
            f"Agents{lane}, log2"
            " (Nr·Mn: N ranks on M nodes · agents per rank · agents per node)"
        )
    if x == "pollers_per_rank":
        return "Pollers per rank (log2; pollers per node, ranks, and nodes under each)"
    if panel == "pack":
        return "Ranks, log2 (nodes × ranks per node)"
    if panel == "spread":
        return f"Nodes, log2 ({_count(_num(rpn), 'rank')} per node)"
    if x in SIZES:
        return f"{param_word(x)[:1].upper()}{param_word(x)[1:]} (log2)"
    return f"{param_word(x)}, log2" if x else ""


def _title(part: str, metric: str, y: YAxis) -> str:
    """Return a chart's title: the part and metric, the statistic and population
    of a latency, the unit, and the scale. A time or byte-rate axis names no
    unit, since its ticks carry theirs and the series it shows, at the held
    values, can sit in another unit than its largest value."""
    kind = part.split(" · ")[0]
    head = kind[:1].upper() + kind[1:]
    words = [f"{head} {y.stat or _WORD[metric]}"]
    if y.stat_label and y.population:
        words += [y.stat_label, y.population]
    if y.unit not in ("ns", "B/s"):
        words.append(y.unit)
    words.append("log" if y.scale == "log" else "linear from 0")
    return " · ".join(words)


def _held_text(c: Cell, k: str) -> str:
    """Return the value of held param `k` of cell `c`, where `scale` is the cell's
    ranks and nodes."""
    if k == "scale":
        r = c.row
        return f"{_count(r.world_size, 'rank')} · {_count(r.num_nodes, 'node')}"
    return param_label(k, c.params.get(k))


def _held_values(cells: Sequence[Cell], k: str) -> list[str]:
    def key(c: Cell) -> tuple[Any, ...]:
        r = c.row
        if k == "scale":
            return (0, r.world_size, r.num_nodes)
        return _sort_key(c.params.get(k))

    return list(dict.fromkeys(_held_text(c, k) for c in sorted(cells, key=key)))


def _text(v: Any) -> str:
    return NOT_SET if v is None else param_text(v)


def _sort_key(v: Any) -> tuple[Any, ...]:
    """Numbers by value first, then text, then None, which reads `NOT_SET`."""
    if v is None:
        return (2, 0, "")
    if isinstance(v, int | float) and not isinstance(v, bool):
        return (0, v, "")
    return (1, 0, _text(v))


def _change(old: float, new: float) -> str:
    """Return the change from `old` to `new` as a whole signed percent, such as
    `-22%`, the `units.percent_text` of the exact ratio of the two floats, so a
    change of exactly 0.5% in counts reads `+1%` or `-1%` though the floats land
    it a few ulps short, and a change under 0.5% reads `0%`, never `-0%`."""
    return percent_text(Fraction(new) / Fraction(old) - 1, signed=True)


def _short(n: int) -> str:
    """Return a count in k or M where it divides evenly, such as `20k`."""
    for div, unit in ((1_000_000, "M"), (1_000, "k")):
        if n >= div and n % (div // 10) == 0:
            return f"{n / div:g}{unit}"
    return f"{n:,}"


def _times(v: float) -> str:
    return f"{v:.2g}" if v < 10 else f"{v:.0f}"


FORMS: frozenset[Form] = frozenset(
    {
        "scale",
        "size",
        "dots",
        "pair",
        "group",
        "ladder",
        "strip",
        "checks",
        "stragglers",
        "bullet",
        "controls",
        "cumulative",
        "outcome_share",
        "agents",
        "parts",
        "counters",
        "leadmap",
        "classes",
        "mix",
    }
)
"""The catalog forms the page draws. `entry_charts` leaves out a chart of any
other form."""

_UNDRAWN: dict[str, str] = {
    "time": "per-interval series are in the compare drawer (pin a cell)",
    "cdf": "the latency CDF is in the compare drawer (pin a cell)",
}
"""Why a catalog chart of a form the page does not draw is left out, by form."""

_VISIBILITY: dict[str, tuple[tuple[str, str, str, float], ...]] = {
    "coord.visibility": (
        ("poll_interval_ms", "poll interval", "ms", 1e6),
        ("timeout_s", "timeout", "s", 1e9),
    ),
    "swarm.board": (
        ("poll_interval_ms", "poll interval", "ms", 1e6),
        ("timeout_s", "timeout", "s", 1e9),
        ("duration_s", "duration", "s", 1e9),
    ),
}
"""The benchmarks whose `visibility` part's ladder draws each poll's time until
it saw the new state, with the limits it draws a line at, each as its param,
word, unit, and ns per unit. A swarm.board race part times one try and its
append part one append with its flush, so neither polls. A coord.visibility
poll runs past `duration_s`, which only stops later rounds, so its ladder draws
no duration line."""

DATA_REFS: dict[tuple[str, str], tuple[str, str]] = {
    ("checkpoint.dcp_save", "throughput_bps"): (
        "data.write",
        "data.write 64 MiB direct",
    ),
    ("checkpoint.dcp_load_full", "throughput_per_node"): (
        "data.read",
        "data.read 64 MiB direct, cold, per node",
    ),
}
"""The data rate a checkpoint rate point is read against, by benchmark and metric:
the source benchmark, read at its `HEADLINE` held values on the same system and
placement, and the reference label."""

RowForm = Literal["dots", "pair", "group", "ladder", "strip", "parts", "classes"]
_ROW_TYPES: dict[Form, RowForm] = {
    f: f for f in ("dots", "pair", "group", "ladder", "strip")
}


def _is_metric(metric: str) -> TypeGuard[ChartMetric]:
    return metric in get_args(ChartMetric)


class RowMark(_View):
    """One mark of a row chart: its system, color slot, and shape, what it shows
    (a percentile, a level, or `median`), its value, min, and max over repeats,
    whether it is the open mark of a pair's first level, whether it is hollow and
    why, its repeats, the fewest ops of a repeat, and its cell's `pin_key`.
    A fio percentile at or above `open_from_ns` is a lower bound."""

    system: str
    slot: int
    shape: str
    stat: str
    value: float
    min: float
    max: float
    open: bool
    hollow: bool
    caveats: list[str]
    repeats: int
    ops_per_repeat: int
    pin: str
    open_from_ns: int | None = None


class Row(_View):
    """One row of a row chart, a system or a level, at one placement and panel:
    its marks, the note at its end (a pair's change, or a ladder's `floor`
    followed by what its polls observed), why each system without a mark has
    none, such as `skipped: reflink not supported on ext4` for a skipped level,
    the value of each of its chart's `held` params, and on a ladder the
    percentiles under their floor, such as `p99 n/a · 40 ops`, which an answer
    tile shows for an absent rung, on a delay ladder its cell's `pin_key`,
    which its timer ticks and a row without marks need, and whether it is a
    node-local control, drawn gray."""

    label: str
    place: str
    panel: str | None
    marks: list[RowMark]
    note: str
    missing: dict[str, str]
    held: dict[str, str] = Field(default_factory=dict)
    floor: str = ""
    pin: str = ""
    control: bool = False


class RowAxis(_View):
    """The value axis of a row chart: the metric, its record unit, log or linear
    from 0, the least and greatest value with whiskers, and for a latency the
    statistic and population, and for a derived ratio its formula."""

    metric: str
    unit: str
    scale: Literal["log", "linear"]
    lo: float
    hi: float
    stat_label: str | None
    population: str | None
    derived: bool = False
    formula: str | None = None


class RowRef(_View):
    """A reference value on a row chart's axis, in the axis's record unit: a line
    across every row when `system` is None, such as a `timeout_s` limit, else a
    tick on the row of `system` at `place`, such as that system's data.write
    64 MiB direct rate beside its checkpoint save rate. A ref with `held` values
    shows only while the page's selection reads them, such as the asked rate of
    one `scan_rate`."""

    system: str | None
    place: str | None
    value: float
    label: str
    held: dict[str, str] = Field(default_factory=dict)


class RowSpec(_View):
    """A chart of rows on one value axis. `dots` has a row per system, `pair` a
    row per system with its two `levels`, open then filled, or for an
    `agent.tools` mix a panel per tool class with a row per cell, `group` a row
    per level with a mark per system, `ladder` a row per system with a mark per
    percentile, `strip` a row per system with a mark per rank and repeat,
    `parts` a panel per step part with a row per sweep and its two levels, open
    then filled, where a hollow mark takes a dashed outline, and `classes` a
    panel per tool class with a row per cell and its p50 and p99 marks. Rows
    hold every placement, and the page shows those of the picked one, or every
    one when `by_place`. `refs` are its reference lines and ticks. Rows hold
    every value of each `held` param too, and the page shows those of the held
    values its selection reads. `separate_numbers` has the meaning of the field
    on `ChartSpec`. A row chart from `ChartReq.fallback` carries the scope
    that the part's cells share."""

    id: str
    benchmark: str
    part: str
    type: RowForm
    title: str
    x: RowAxis
    levels: list[str]
    panels: list[str]
    rows: list[Row]
    by_place: bool
    coverage: Coverage
    footnotes: list[str]
    refs: list[RowRef]
    held: list[Held] = Field(default_factory=list)
    separate_numbers: bool = False
    scope: str = ""


class CheckCell(_View):
    """One property on one system at one placement, judged by `check_verdict`
    over every record, superseded attempts included, with the counts of the rows
    that decide `state` and whether those rows promised the property. `runs`
    counts the records with a check of the property there, `event_runs` those
    with a violation or timeout, and `superseded_runs` the superseded records
    among them. `one_host` is True when the property held and the `one_host`
    rule finds its checks on one host. `example` is the example of the rows'
    `_witness`, which the numbers table's witness note also uses. `misses` is
    the violations by call, as `CheckVerdict.counts` gives them, which the page
    shows in place of violations over checked, or None when none of the rows
    count their calls."""

    system: str
    slot: int
    shape: str
    place: str
    promised: bool
    checked: int
    violations: int
    timed_out: int
    misses: str | None = None
    state: CheckState
    runs: int
    event_runs: int
    superseded_runs: int
    one_host: bool
    example: str | None


class CheckRow(_View):
    """One POSIX property and its cells, and when the matrix gives each
    `agents_per_rank` level a row, the level of its records, such as `agents
    per rank 4`, else ""."""

    property: str
    level: str = ""
    cells: list[CheckCell]


class ChecksSpec(_View):
    """The check matrix of a part: a row per property in catalog order, a column
    per system and placement, never drawn as bars."""

    id: str
    benchmark: str
    part: str
    type: Literal["checks"]
    title: str
    rows: list[CheckRow]
    by_place: bool
    coverage: Coverage
    footnotes: list[str]


class StragglerRow(_View):
    """One cell's stragglers with its placement, held values, and repeat position.
    `pin` finds the repeat's job page links and `run_id` names its record.
    `worst` is the slowest kept slow op of another repeat of the cell when it
    is slower than every kept slow op of this repeat, else None.
    """

    system: str
    place: str
    held: dict[str, str]
    pin: str
    run_id: str
    repeat: int
    repeats: int
    median: str
    view: Stragglers
    op_noun: str
    worst: WorstOp | None = None


class StragglersSpec(_View):
    """The stragglers of a part, with a row per cell and the card's held picks.
    `idle_words` names what idle ranks did and `idle_note` explains why ranks
    and nodes may be idle by design.
    The card lists the ranks that did no op only when `idle_note` is empty.
    A section chart also lists the other sections' cell keys by placement."""

    id: str
    benchmark: str
    part: str
    type: Literal["stragglers"] = "stragglers"
    title: str
    rows: list[StragglerRow]
    coverage: Coverage
    held: list[Held]
    idle_words: str
    idle_note: str
    section_links: list[tuple[str, dict[str, list[str]]]] = Field(default_factory=list)
    footnotes: list[str] = Field(default_factory=list)


class ControlRow(_View):
    """One harness control cell, at one system and placement: the value of each
    other param that varies over the part's cells, such as a straggler's extra
    sleep, the sleep its records ask for, its op latency p50 as the median,
    min, and max over repeats, its repeats and how many of them had good
    timing, the largest `skew_bound_ns` of those repeats, and its cell's
    `pin_key`."""

    system: str
    slot: int
    shape: str
    place: str
    params: dict[str, str]
    sleep_ns: int | None
    p50_ns: float | None
    p50_min_ns: float | None
    p50_max_ns: float | None
    repeats: int
    good_timing: int
    skew_bound_ns: int | None
    pin: str


class ControlsSpec(_View):
    """The controls table of a `selftest.sleep` part: a row per cell, by system
    and placement, of what was asked beside what was measured. It holds no
    rank or fill, because a control judges the harness, not storage."""

    id: str
    benchmark: str
    part: str
    type: Literal["controls"]
    title: str
    rows: list[ControlRow]
    coverage: Coverage
    footnotes: list[str]


class CumulativeLine(_View):
    """The polls of one cell of a poll benchmark that saw the new state by each
    delay upper bound: its system and color slot, placement, read pattern, the
    value of each of its chart's `held` params, each step of its `delay_cdf` as
    the step's top in ns and the share of all its polls up to it, its timed-out
    polls, which no step holds, its polls, its repeats, which the steps pool,
    and its cell's `pin_key`."""

    system: str
    slot: int
    place: str
    panel: str
    held: dict[str, str]
    points: list[tuple[int, float]]
    timeouts: int
    polls: int
    repeats: int
    pin: str


class CumulativeSpec(_View):
    """The cumulative chart of a poll benchmark's part: a panel per read pattern,
    in `panels` order, and a step line per cell, which the page shows at the
    picked placement and the held values its selection reads."""

    id: str
    benchmark: str
    part: str
    type: Literal["cumulative"]
    title: str
    panels: list[str]
    lines: list[CumulativeLine]
    held: list[Held]
    coverage: Coverage
    footnotes: list[str]


class CounterRow(_View):
    """One level of a capacity sweep in a counters table: its system, the
    sweep's label, and the level's agents per node and the median of each
    counter of its cell, as text, `-` when not recorded."""

    system: str
    label: str
    values: list[str]


class CountersSpec(_View):
    """The counters table of a capacity card: a row per level of each
    sweep under `columns`, and each sweep's `signals` in `footnotes`."""

    id: str
    benchmark: str
    part: str
    type: Literal["counters"]
    title: str
    columns: list[str]
    rows: list[CounterRow]
    footnotes: list[str]


class LeadCell(_View):
    """One level of a lead map row as its grid draws it: its text, the system
    that leads it, None without a leader, whether the leader's color fills
    it, only when the lead stands, and the margin in words."""

    text: str
    system: str | None
    fill: bool
    tip: str


class LeadGridRow(_View):
    """One `lead_map` row in a lead map grid: its title, a cell per level, and
    its `text`."""

    title: str
    cells: list[LeadCell]
    text: str


class LeadGrid(_View):
    """The `lead_map` rows of one sweep of one `agent.session` profile, the
    step p50 row first: the sweep's title, its held line, the tick of each
    level, and the rows."""

    title: str
    held: str
    columns: list[str]
    rows: list[LeadGridRow]


class LeadMapSpec(_View):
    """The lead map of a capacity card: a grid per sweep of the `lead_map`
    rows."""

    id: str
    benchmark: str
    part: str
    type: Literal["leadmap"]
    title: str
    grids: list[LeadGrid]
    footnotes: list[str]


_UNTITLED = ("iterations", "agents_per_rank")
"""The params a lead map grid's title never names: calibration sets one and the
sweep varies the other."""
_VERSION = " version"
"""The key of a profile's scenario version among its params or a variant's
scenario version among its held values, which no param can be."""


def _version(version: int | None) -> str:
    """Return how the graphs page names scenario version `version`, as `v12`,
    or `unversioned` for a record written before records held one."""
    return "unversioned" if version is None else f"v{version}"


def _variant_param(k: str) -> bool:
    """Whether each value of param `k` makes a variant row when it varies: a
    categorical or variant param of `ROLES`, or one without a role."""
    return ROLES.get(k, "variant") in ("categorical", "variant")


def lead_grids(rows: Sequence[LeadMapRow], runs: Sequence[RunRow]) -> list[LeadGrid]:
    """Return a `LeadGrid` per sweep of `lead_map` rows `rows`, whose rows of
    one sweep and profile follow each other, as `lead_map` sorts them. Its
    title names the phase, each param whose value, by the cell params of
    `runs`, differs between the profiles of `rows` at that phase and sweep,
    as a part id names it, such as `steady · duration_s 60.0`, after its
    scenario version, such as `v12` or `unversioned`, when the profiles'
    versions differ, and the sweep. A profile whose rows hold no entry, and so no cell to read, is
    left out, and its grid names no param. A cell reads `<leader> <median> ·
    stands 1.50x` or `· replicate 1.10x`, `tie: <systems>` for the systems
    whose ranges overlap the best one, `≠ <system> <median>, ...` in lead
    order when the systems' records differ, `◐ hollow`, or `—` for one
    system, with the margin as the text report words it in its tooltip.
    Raises nothing."""
    by_cell = {r.cell: (run_params(r), r.scenario_version) for r in runs}
    profiles: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for r in rows:
        sweep = profiles.setdefault((r.phase, r.sweep, r.agents_per_node), {})
        for e in (e for lvl in r.levels for e in lvl.entries):
            params, version = by_cell[e.cell]
            kept = {k: v for k, v in params.items() if k not in _UNTITLED}
            sweep.setdefault(r.profile, kept | {_VERSION: version})
    grids = []
    for _, group in groupby(
        rows, key=lambda r: (r.phase, r.agents_per_node, r.profile)
    ):
        found = list(group)
        first = found[0]
        others = profiles[(first.phase, first.sweep, first.agents_per_node)]
        keys = sorted({k for p in others.values() for k in p})
        own = others.get(first.profile)
        apart = [
            _version(own[k]) if k == _VERSION else f"{k} {_text(own.get(k))}"
            for k in keys
            if own is not None and len({_text(p.get(k)) for p in others.values()}) > 1
        ]
        if first.sweep == "agents":
            x = "agents per node"
            columns = [capacity_tick(lvl.level) for lvl in first.levels]
        else:
            per_node = f"{_count(str(first.agents_per_node), 'agent')}/node"
            x = f"nodes at {per_node}"
            columns = [
                f"{_count(lvl.level, 'node')} · {_count(lvl.level, 'rank')}\n{per_node}"
                for lvl in first.levels
            ]
        grids.append(
            LeadGrid(
                title=" · ".join([f"agent.session {first.phase}", *apart, x]),
                held=first.held,
                columns=columns,
                rows=[_lead_row(r) for r in found],
            )
        )
    return grids


def _lead_row(row: LeadMapRow) -> LeadGridRow:
    cells = []
    for lvl in row.levels:
        tip = margin_text(lvl)
        if lvl.margin in ("stands", "replicate"):
            best = lvl.entries[0]
            text = f"{best.system} {lead_value_text(row, best.value.median)} · "
            text += f"{lvl.margin} {lvl.ratio:.3g}x"
            fill = lvl.margin == "stands"
            cells.append(LeadCell(text=text, system=best.system, fill=fill, tip=tip))
            continue
        if lvl.margin == "tie":
            text = f"tie: {', '.join(lvl.groups[0])}"
        elif lvl.margin == "confounded":
            text = "≠ " + ", ".join(
                f"{e.system} {lead_value_text(row, e.value.median)}"
                for e in lvl.entries
            )
        else:
            text = "◐ hollow" if lvl.margin == "hollow" else "—"
        cells.append(LeadCell(text=text, system=None, fill=False, tip=tip))
    title = (
        "step p50 (lower leads)"
        if row.metric == "latency_p50_ns"
        else "steps/s per node (higher leads)"
    )
    return LeadGridRow(title=title, cells=cells, text=row.text)


class TwinRow(_View):
    """One row of a chart's numbers table, one per drawn mark: the system, the x
    the mark sits at, the median, min, and max, the repeats, the caveats, on a
    scale chart the ranks, nodes, ranks per node, and agents per node, None
    without agents, and the cell's `pin_key`. The note comes from the chart's
    row or axis point. An axis chart's row also names its series' lane. A fio
    percentile at or above `open_from_ns` is a lower bound."""

    system: str
    x: str
    median: float
    min: float
    max: float
    repeats: int
    caveats: list[str]
    ranks: int | None
    nodes: int | None
    rpn: float | None
    agents_per_node: float | None
    pin: str
    note: str = ""
    lane: str = ""
    open_from_ns: int | None = None


class OutcomeTwinRow(TwinRow):
    outcome: Count


_NfsCallsMissing = Literal["not NFS", "not recorded"]


class SectionChartsSpec(_View):
    """One chart with a named panel per section. A panel can have more than
    one plot when a section splits by direction or by Pack and Spread."""

    id: str
    type: Literal["sections"] = "sections"
    title: str
    panels: list[tuple[str, list[Drawn]]]


class Drawn(_View):
    """One chart of a card: its spec, the caption printed under it, and its
    numbers table, empty for a check matrix, stragglers chart, controls table,
    counters table, or lead map, which has its own tables. `nfs_calls` gives
    each system's range of cell medians or why its gated rate has none."""

    spec: (
        ChartSpec
        | RowSpec
        | ChecksSpec
        | StragglersSpec
        | ControlsSpec
        | CumulativeSpec
        | CountersSpec
        | LeadMapSpec
        | SectionChartsSpec
    )
    caption: str
    table: list[SerializeAsAny[TwinRow]]
    nfs_calls: list[tuple[str, tuple[float, float] | _NfsCallsMissing]] = Field(
        default_factory=list
    )


class EntryCharts(NamedTuple):
    """What `entry_charts` returns for one part: the lead, the support charts that
    have data, the reason each other support chart is left out, whether the
    lead is the entry's one-point fallback, and whether the part's catalog
    support names the mount table, which the Dossier's side panel draws."""

    lead: Drawn
    support: list[Drawn]
    footnotes: list[str]
    fallback_used: bool
    mounts: bool


def card_held(charts: Sequence[Drawn], cells: Sequence[Cell]) -> list[Held]:
    """Return the held params of a card whose charts are `charts`, the lead
    first, and whose cells are `cells`: each param that any chart holds, in the
    order the charts first hold it, with every value any chart holds, in the
    order of `_held_values`, and the default of the first chart that holds it.
    So a support chart that holds a param the lead does not, as the steady op
    rate dots hold `agents_per_rank` beside a lead along the agents, gets the
    card's picker too. `scale` counts only when the lead holds it, since the
    placement picker reaches every placement. Raises nothing."""
    first: dict[str, Held] = {}
    values: dict[str, set[str]] = {}
    for i, d in enumerate(charts):
        plots = (
            [p for _, section in d.spec.panels for p in section]
            if isinstance(d.spec, SectionChartsSpec)
            else [d]
        )
        for plot in plots:
            if not isinstance(plot.spec, ChartSpec | RowSpec | StragglersSpec):
                continue
            for h in plot.spec.held:
                if h.param == "scale" and i:
                    continue
                first.setdefault(h.param, h)
                values.setdefault(h.param, set()).update(h.values)
    return [
        Held(
            param=k,
            values=[v for v in _held_values(cells, k) if v in values[k]],
            default=h.default,
        )
        for k, h in first.items()
    ]


def parts_of_cells(parts: Mapping[str, dict[str, Part]], benchmark: str) -> list[Cell]:
    """Return every cell of `benchmark` across its `parts`. Raises nothing."""
    return [c for p in parts.get(benchmark, {}).values() for c in p.cells]


def phase_run_order(summary: Summary) -> dict[tuple[str, str], int]:
    """Return each cell and phase's position among the measured phases of its
    record, starting at 0. Raises nothing."""
    names: dict[str, list[str]] = {}
    out: dict[tuple[str, str], int] = {}
    for row in summary.phases:
        ran = names.setdefault(row.run_id, [])
        if row.phase not in ran:
            ran.append(row.phase)
        out.setdefault((row.cell, row.phase), ran.index(row.phase))
    return out


def sectioned_job_parts(parts: dict[str, Part], param: str) -> dict[str, Part]:
    """Return one card per sectioned job. Each card takes the job's last path
    name or its whole path if two jobs share that last name. Each cell's
    section coordinate `param` is the `PhasePart.id` of its phase, role, pass, and
    direction. The `parts_of` key also holds the job when it splits the part.
    Mixed sections keep their read and write rows. Raises nothing."""
    split = {
        (c.row.cell, c.row.phase)
        for found in parts.values()
        for c in found.cells
        if c.row.direction != "all"
    }
    jobs: dict[str, tuple[Part, list[Cell]]] = {}
    for found in parts.values():
        for c in found.cells:
            row = c.row
            if row.direction == "all" and (row.cell, row.phase) in split:
                continue
            job = str(c.params.get("job", "job"))
            _, cells = jobs.setdefault(job, (found, []))
            section = PhasePart(row.phase, row.role, row.pass_, row.direction).id
            cells.append(c._replace(params={**c.params, param: section}))
    names = {path: path.rsplit("/", 1)[-1] for path in jobs}
    counts = Counter(names.values())
    cards: dict[str, Part] = {}
    for path, (found, cells) in jobs.items():
        last = names[path]
        name = last if counts[last] == 1 else path
        cards[name] = Part(cells, found.notes, found.reasons, found.variant, (name,))
    return cards


_MATCH = re.compile(r"^(read|write)-(\d+)([kmg])$")
_SIZE_WORD = re.compile(r"(\d+(?:\.\d+)?)\s*([kmgt])(?:i?b)?(?![a-z])", re.IGNORECASE)


def level_key(level: object) -> tuple[str, float, str]:
    """Return the sort key of a level or section name that holds a size, such as
    `seqread-64k` or `read 1 MiB`: the text before the size, the size in bytes,
    then the rest, so `64k` sorts before `1m`; other names sort as text. Raises
    nothing."""
    text = str(level)
    m = _SIZE_WORD.search(text)
    if m is None:
        return (text, 0.0, "")
    scale = 1024.0 ** ("kmgt".index(m.group(2).lower()) + 1)
    return (text[: m.start()], float(m.group(1)) * scale, text[m.end() :])


def catalog_order(levels: Iterable[str], panels: Sequence[str]) -> list[str]:
    """Return `levels` in catalog order: those that `panels`, a catalog chart's
    levels, names in its order, then the others by `level_key`, as a pair or
    group draws its levels and the run page orders a categorical param's
    values. Raises nothing."""
    found = set(levels)
    return [lv for lv in panels if lv in found] + sorted(
        found - set(panels), key=level_key
    )


def _twin_coverage(
    summary: Summary,
    cells: Sequence[Cell],
    mode: str,
    rows: Sequence[Row],
    systems: Sequence[System],
) -> Coverage:
    """Return the `Coverage` of a fio match job's ratio chart of `rows`: why each
    system has no mark, over every placement and at each, from the
    `missing_reasons` of both operands, the job's `fio.job` records and the
    `data.<dir>` records of each direction its sections read or write at io_mode
    `mode`, each named by its benchmark, as `data.read failed: io_error`, else
    `no data.* twin`."""
    dirs = sorted(
        {m[1] for c in cells if (m := _MATCH.match(str(c.params["section"])))}
    )
    operands = [("fio.job", {"job": param_label("job", cells[0].params.get("job"))})]
    operands += [(f"data.{d}", {"io_mode": mode}) for d in dirs]
    found = [(b, reasons_of(summary, b, v)) for b, v in operands]
    order = [s.name for s in systems]

    def why(n: str, place: str | None) -> str:
        words = [
            f"{b} {got}"
            for b, r in found
            if (got := (r.anywhere if place is None else r.at.get(place, {})).get(n))
        ]
        return ", ".join(words) or "no data.* twin"

    def marked(place: str | None) -> set[str]:
        return {m.system for r in rows if place in (None, r.place) for m in r.marks}

    have = marked(None)
    places = dict.fromkeys(
        [r.place for r in rows] + [p for _, r in found for p in r.at]
    )
    return Coverage(
        have=[n for n in order if n in have],
        of=order,
        reasons={n: why(n, None) for n in order if n not in have},
        places={
            p: {n: why(n, p) for n in order if n not in marked(p)}
            for p in places
            if set(order) - marked(p)
        },
    )


def fio_match(
    job: str,
    cells: Sequence[Cell],
    summary: Summary,
    systems: Sequence[System],
    parts: Mapping[str, dict[str, Part]],
) -> Drawn | str | None:
    """Return the RATIO chart of a fio match job, one with a section
    `read-<n>k|m|g` or `write-...`, and None for any other job. The chart has
    a row per matching section and placement, a mark per system at the same
    system's data.read or data.write GB/s at that file size, placement, and
    io_mode, over its fio GB/s, on a log axis with lines at 0.9 and 1.1.
    Read io_mode from the job's counted fio records. If a counted record
    lacks io_mode or the counted records differ in io_mode, return the
    reason only when a section whose fio repeats all moved bytes has a data.read or
    data.write cell of its direction, system, placement, and file size at any io_mode,
    else None. Return None when no row gets a mark. Raises nothing."""
    data = {b: parts_of_cells(parts, b) for b in ("data.read", "data.write")}
    sections = []
    for c in sorted(
        cells, key=lambda c: (_place_key(c), level_key(c.params["section"]))
    ):
        m = _MATCH.match(str(c.params["section"]))
        fio = c.row.throughput_bps
        if m is None or fio is None or fio.min <= 0:
            continue
        direction = m[1]
        size = int(m[2]) * 1024 ** "kmg".index(m[3]) * 1024
        candidates = [
            d
            for d in data[f"data.{direction}"]
            if d.row.target_label == c.row.target_label
            and place_of(d) == place_of(c)
            and d.params.get("file_size") == size
        ]
        if candidates:
            sections.append((c, fio, direction, size, candidates))
    if not sections:
        return None
    cell_ids = {c.row.cell for c in cells}
    modes = {
        r.io_mode
        for r in summary.runs
        if r.cell in cell_ids and counts_as_result(r.selected, r.status)
    }
    if None in modes:
        return (
            "PRISM / fio ratio omitted: a fio record has no io_mode, "
            "as when its sections mix buffered and direct or an older build wrote it"
        )
    if len(modes) > 1:
        return "PRISM / fio ratio omitted: the fio records differ in io_mode"
    mode = next(iter(modes), None)
    if mode is None:
        return None
    rows: list[Row] = []
    for c, fio, direction, size, candidates in sections:
        twin = next((d for d in candidates if d.params.get("io_mode") == mode), None)
        if twin is None or twin.row.throughput_bps is None:
            continue
        a = twin.row.throughput_bps
        s = next(x for x in systems if x.name == c.row.target_label)
        p = _point(c, None, (0.0, 0.0, 0.0))
        q = _point(twin, None, (0.0, 0.0, 0.0))
        mark = RowMark(
            system=s.name,
            slot=s.slot,
            shape=s.shape,
            stat="ratio",
            value=a.median / fio.median,
            min=a.min / fio.max,
            max=a.max / fio.min,
            open=False,
            # A ratio is only as solid as both of its operands.
            hollow=p.hollow or q.hollow,
            caveats=sorted(set(p.caveats) | set(q.caveats)),
            repeats=min(c.row.repeats, twin.row.repeats),
            ops_per_repeat=p.ops_per_repeat,
            pin=p.pin,
        )
        label = f"{direction} {size_label(size)}"
        row = next(
            (r for r in rows if (r.label, r.place) == (label, place_of(c))), None
        )
        if row is None:
            row = Row(
                label=label,
                place=place_of(c),
                panel=None,
                marks=[],
                note="",
                missing={},
            )
            rows.append(row)
        row.marks.append(mark)
    if not rows:
        return None
    ends = [v for r in rows for m in r.marks for v in (m.min, m.max)] + [0.9, 1.1]
    spec = RowSpec(
        id=f"fio.job:{job}:ratio:data_over_fio",
        benchmark="fio.job",
        part=job,
        type="dots",
        title=f"PRISM / fio throughput, {mode} · data.* GB/s ÷ fio GB/s · log, "
        "band 0.9-1.1",
        x=RowAxis(
            metric="ratio",
            unit=metric_unit("ratio"),
            scale="log",
            lo=min(ends),
            hi=max(ends),
            stat_label=None,
            population=None,
            derived=True,
            formula="data.<dir> throughput_bps / fio throughput_bps, same system, "
            "placement, file size, and io_mode",
        ),
        levels=[],
        panels=[],
        rows=rows,
        by_place=False,
        coverage=_twin_coverage(summary, cells, mode, rows, systems),
        footnotes=[],
        refs=[
            RowRef(system=None, place=None, value=0.9, label="0.9"),
            RowRef(system=None, place=None, value=1.1, label="1.1"),
        ],
    )
    return _drawn(spec, "derived: each mark is a ratio of two recorded medians")


_NO_SWEEP = "no agents-per-node sweep of 3 or more levels"
"""Why a card or a system has no capacity chart."""

_PAIRED: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {
    "cpu": (("node_cpu_busy_pct", "whole node"), ("agent_cpu_pct", "agents")),
    "cost": (("cost_p50_ns", "p50"), ("cost_p99_ns", "p99")),
}
"""The two metrics of a `cpu` or `cost` capacity chart, each with its lane
words. Each sweep has a line of each, the second with open marks."""

_NO_MARK = {
    "cpu": "CPU chart omitted: CPU not recorded by these records",
    "cpu_pressure_pct": "CPU pressure chart omitted: not recorded, as on a kernel "
    "without pressure stall information",
    "cost": "cost chart omitted: no level has a cost over a node-local cell",
    "slowest_ratio": "slowest-agent chart omitted: no level has a slowest-agent "
    f"ratio, which needs {MIN_FAIR_AGENTS} or more active agents",
}
"""Why a capacity chart is left out when no sweep has a mark of it: its metric
is one that only some records hold, or the slowest agent, which a level of
few agents does not have."""

_LINEAR = frozenset({"efficiency", "slowest_ratio", "cpu", "cpu_pressure_pct"})
"""The capacity charts on a linear axis from 0, whatever their span."""

_TOPS = {"cpu": 100.0, "cpu_pressure_pct": 100.0, "slowest_ratio": 1.0}
"""The least top of a capacity chart's axis: a whole node's CPUs, or the slowest
agent keeping pace with the median one."""

_FEW_AGENTS = (
    f"A level of fewer than {MIN_FAIR_AGENTS} active agents has no mark, "
    "since the slowest-agent test does not apply there."
)

_RULES = {"efficiency": SCALING_EFFICIENCY, "slowest_ratio": SCALING_SLOWEST}
"""The bound of the slowdown rule's test that a capacity chart draws across."""


def _series_form(points: Sequence[SpecPoint]) -> Literal["dots", "slope", "line"]:
    """Return the form of a series of `points`: a dot, a slope, or a line."""
    return "dots" if len(points) == 1 else "slope" if len(points) == 2 else "line"


COST_FORMULA = "shared cell's median − node-local cell's median, same agents per node"
"""How the difference from node-local at the same density is derived,
as its charts state it."""

SAME_AS_LOCAL = "same as node-local"
"""The label of a cost chart's line at 0."""

_Costs = Mapping[tuple[str, str], AgentCostRow]
"""The `agent_cost` row of each shared cell, by cell and phase, as `cell_costs`
gives it."""


CAPACITY_METRICS = (
    "ops_per_s_per_node",
    "efficiency",
    "latency_p50_ns",
    "latency_p99_ns",
)
"""The metrics of the run page's Agents panel's four charts, in the order the
capacity card draws them."""


def _capacity_value(
    metric: str, s: SurfaceLevel, lvl: ScalingLevel, c: Cell
) -> tuple[float, float, float] | None:
    """Return the median, min, and max of `metric` at one level of a capacity
    sweep, whose cell is `c`: the `capacity_value` of a metric of
    `CAPACITY_METRICS` at its `capacity_surface` level `s` and its
    slowdown rule's level `lvl`, the slowest-agent ratio of `lvl`, and any
    other metric as the cell's."""
    if metric in CAPACITY_METRICS:
        agg = capacity_value(metric, s, lvl)
    elif metric == "slowest_ratio":
        agg = lvl.slowest_ratio
    else:
        agg = getattr(c.row, metric)
    return None if agg is None else (agg.median, agg.min, agg.max)


def _cost_value(metric: str, cost: AgentCostRow) -> tuple[float, float, float] | None:
    """Return the difference from node-local of `metric`, `cost_p50_ns` or
    `cost_p99_ns`, in the `agent_cost` row `cost`: the difference of the medians
    with its low and high ends."""
    if metric == "cost_p50_ns":
        mid, low, high = cost.cost_p50_ns, cost.cost_p50_low_ns, cost.cost_p50_high_ns
    else:
        mid, low, high = cost.cost_p99_ns, cost.cost_p99_low_ns, cost.cost_p99_high_ns
    if mid is None:
        return None
    assert low is not None and high is not None  # set with the median
    return mid, low, high


def _cost_mark(
    cost: AgentCostRow, cells: Mapping[tuple[str, str], CellRow]
) -> tuple[bool, list[str]]:
    """Return whether a mark of the `agent_cost` row `cost` is hollow, as it is
    when `summary.cost_flags` flags the row, and its caveats, the row's
    reasons, confounds, and caveats, followed by the control's placement from
    `cells` when it differs, so every cost chart marks a cost alike."""
    caveats = [*cost.reasons, *cost.confounds, *cost.caveats]
    if place := control_placement(cost, cells):
        caveats.append(f"control {place}")
    return bool(cost_flags(cost)), caveats


def pair_words(cost: AgentCostRow) -> str:
    """Return ` · hollow pair`, ` · confounded pair`, or ` · hollow and
    confounded pair` for the `summary.cost_flags` of the `agent_cost` row
    `cost`, else an empty string, so a table that states the cost marks it as
    a chart does."""
    flags = cost_flags(cost)
    return f" · {' and '.join(flags)} pair" if flags else ""


def _capacity_points(
    metric: str,
    row: CapacitySurfaceRow,
    a: AgentScalingRow,
    by_cell: dict[str, Cell],
    costs: _Costs | None,
    cost_cells: Mapping[tuple[str, str], CellRow],
) -> tuple[list[SpecPoint], list[int]]:
    """Return the points of the sweep `row`, judged in `a`, on a capacity chart
    of `metric`, one per level with a value, drawn from its cell among
    `by_cell` as `_point` draws it, and the fewest ops of a repeat of
    each level that the metric's floor leaves out. A shared sweep's point is
    ringed at its first slow level, or first failing level when it failed only
    on a defect, and at each mixed level the scan reached.
    With `costs`, a point is the difference from node-local of its `agent_cost`
    row there, left out when its shared or node-local cell is under the floor,
    and hollow, naming why, as the row judges it. Raises nothing."""
    points: list[SpecPoint] = []
    short: list[int] = []
    for s, lvl in zip(row.levels, a.levels, strict=True):
        # A level without an ok record has no cell on the card.
        if s.cell not in by_cell:
            continue
        c = by_cell[s.cell]
        cells = [c]
        if costs is None:
            cost = None
            v = _capacity_value(metric, s, lvl, c)
        else:
            cost = costs[(s.cell, row.phase)]
            v = _cost_value(metric, cost)
            if cost.local_cell is not None:
                cells.append(by_cell[cost.local_cell])
        if v is None:
            continue
        if any(_floored(metric, x) for x in cells):
            short.append(min(min(x.ops, default=0) for x in cells))
            continue
        update: dict[str, Any] = {"x": s.level, "ring": capacity_ring(row, a, s.level)}
        if cost is not None:
            hollow, caveats = _cost_mark(cost, cost_cells)
            update.update(
                hollow=hollow,
                why=", ".join([*cost.reasons, *cost.confounds]) if hollow else "",
                caveats=caveats,
            )
        points.append(_point(c, None, v).model_copy(update=update))
    return points, short


def _node_ticks(
    sweeps: Sequence[tuple[CapacitySurfaceRow, AgentScalingRow]],
    values: Sequence[float],
) -> list[str]:
    """Return the tick of each node count of `values` on a chart of the nodes
    sweeps `sweeps`: its nodes and ranks over the agents per node that the
    sweeps reaching it hold, at one rank per node."""
    held = [
        (row, next(s.agents_per_node for s in row.levels if s.agents_per_node))
        for row, _ in sweeps
    ]
    ticks = []
    for n in values:
        at = sorted({k for row, k in held if any(s.level == n for s in row.levels)})
        agents = _count(", ".join(map(str, at)), "agent")
        ticks.append(
            f"{_count(_num(n), 'node')} · {_count(_num(n), 'rank')}\n{agents}/node"
        )
    return ticks


def _capacity_refs(
    metric: str,
    line: Series,
    row: CapacitySurfaceRow,
    a: AgentScalingRow,
    by_cell: dict[str, Cell],
) -> tuple[list[Ref], list[str]]:
    """Return the reference line of the shared sweep `row`, judged in `a`, on a
    capacity chart of `metric`, drawn for its `line`, and the footnotes it
    needs: the `ideal` ray labeled `linear` from its level-1 rate to that rate
    times its highest level, of steps/s per node or of the op rate along
    nodes, whose level 1 is one node, or the `bound` of the p99 test at
    `SCALING_P99` times its 1-agent p99. A reference value is the lower median
    of every ok level-1 repeat, so a footnote names a sweep whose slowdown
    rule counted fewer. A sweep judged on busy time, `basis` `think`, has no
    p99 bound, since the rule pools each level's steps for its p99, which a
    footnote says, and neither does a sweep whose level-1 repeats are under
    the p99 floor, which the floor's footnote names. Raises nothing."""
    level1, top = row.levels[0], row.levels[-1].level
    if metric == "latency_p99_ns" and a.basis == "think":
        why = "the slowdown rule judges this sweep's p99 pooled over each level's steps"
        return [], [f"{row.target_label}: no {SCALING_P99}x 1-agent line, since {why}"]
    if level1.cell not in by_cell:
        # Without an ok level-1 record the sweep has no reference.
        return [], []
    c1 = by_cell[level1.cell]
    r1, p1 = level1.ops_per_s_per_node, level1.p99_ns
    if metric in ("ops_per_s_per_node", "ops_per_s"):
        assert r1 is not None  # an ok level-1 cell has a rate
        ref = Ref(
            kind="ideal",
            system=line.system,
            lane=line.lane,
            facet=None,
            held=line.held,
            x0=1,
            y0=r1.median,
            x1=top,
            y1=r1.median * top,
            label="linear",
        )
    elif metric == "latency_p99_ns" and not _floored(metric, c1):
        assert p1 is not None  # a cell over the p99 floor has a p99
        bound = SCALING_P99 * p1.median
        ref = Ref(
            kind="bound",
            system=line.system,
            lane=line.lane,
            facet=None,
            held=line.held,
            x0=1,
            y0=bound,
            x1=top,
            y1=bound,
            label=f"{SCALING_P99}x 1-agent",
        )
    else:
        return [], []
    counted, repeats = a.levels[0].ok_repeats, c1.row.repeats
    if counted < repeats:
        note = (
            f"{row.target_label}: reference lines from all {repeats} ok level-1 "
            f"repeats; {counted} of them count for the slowdown rule"
        )
        return [ref], [note]
    return [ref], []


_SPLITS = {"scan_rate": "paced", "revisit_s": "revisit"}
"""The params whose set cells `card_parts` splits from a part, with the word
that names their part."""


def card_parts(parts: dict[str, Part]) -> dict[str, Part]:
    """Return `parts` with the paced cells of each part, those that set
    `scan_rate`, as `<part> · paced`, and the revisit cells, those that set
    `revisit_s`, as `<part> · revisit`, each split from the cells that set
    neither. A paced scan answers a schedule question and an unpaced one a rate
    question (rule 10), and a revisit ladder runs along an interval that the
    other cells lack. Raises nothing."""
    out: dict[str, Part] = {}
    for name, found in parts.items():
        groups: dict[str | None, list[Cell]] = {None: []}
        groups |= {word: [] for word in _SPLITS.values()}
        for c in found.cells:
            word = next(
                (w for k, w in _SPLITS.items() if c.params.get(k) is not None),
                None,
            )
            groups[word].append(c)
        out |= {
            (name if word is None else f"{name} · {word}"): found._replace(
                cells=cells,
                words=found.words if word is None else (*found.words, word),
            )
            for word, cells in groups.items()
            if cells
        }
    return out


def catalog_key(part: str) -> str:
    """Return the key of card part `part` in a catalog entry's `parts`: the
    word of a part that `card_parts` split off, such as `paced`, else the
    part's first word, its phase."""
    return next(
        (w for w in _SPLITS.values() if part.endswith(f" · {w}")), part.split()[0]
    )


def entry_charts(
    benchmark: str,
    part: str,
    found: Part,
    charts: Sequence[ChartSpec],
    systems: Sequence[System],
    summary: Summary,
    scans: Mapping[str, Sequence[ScanRecord]],
    parts: Mapping[str, dict[str, Part]],
) -> EntryCharts | None:
    """Return the lead and support charts of one part, or None when nothing draws.

    Use the part's catalog row when present. If its capacity lead lacks a sweep,
    use the entry's lead and support, keeping the part's capacity charts for the
    other axis. For a missing lead or a one-point lead without statistics or a
    capacity axis, try the entry's fallback. If neither draws, use the first
    chart of the part or return None. A fio match chart leads if the catalog has
    no lead and comes first in support otherwise. If the requested lead names
    one chart metric and no scale chart without statistics draws among the lead
    and support, try the part's scale line of that metric. Use the line's charts
    with a series of two or more points. If any qualify and the entry's fallback
    leads, the first qualifying chart replaces the fallback and the rest join
    support. Otherwise every qualifying chart joins support. If all cells share a
    gated scope, latency takes the place of a rate lead when both are drawn.
    Reasons for omitted requests go in the part's footnotes, and requests left
    out for one reason share one note that names each of them. Raises nothing."""
    entry = CATALOG[benchmark]
    lead_req, support_reqs = entry.parts.get(
        catalog_key(part), (entry.lead, entry.support)
    )
    build = _Builder(benchmark, part, found, charts, systems, summary, scans, parts)
    drawn, notes = build(lead_req)
    if not drawn and lead_req.form == "agents":
        other_agents_charts = tuple(
            req for req in support_reqs if req.form == "agents" and req.x != lead_req.x
        )
        lead_req, support_reqs = entry.lead, other_agents_charts + entry.support
        drawn, omitted = build(lead_req)
        notes.extend(omitted)
    match = (
        fio_match(part, found.cells, summary, systems, parts)
        if entry.section_param
        else None
    )
    if isinstance(match, str):
        notes.append(match)
        match = None
    notes += per_system_notes(found.cells)
    fallback_used = False
    if not drawn or (
        _one_point(drawn[0]) and lead_req.form != "agents" and not lead_req.stats
    ):
        fallback, _ = build(entry.fallback)
        if fallback:
            fallback_used = True
            drawn = fallback + [
                d
                for d in drawn
                if lead_req.form == "scale"
                and (entry.fallback.form == "checks" or not _one_point(d))
            ]
    drawn_req = entry.fallback if fallback_used else lead_req
    support: list[Drawn] = []
    if drawn:
        lead, *panels = drawn
        if match is not None:
            support.append(match)
        support += panels
    elif match is not None:
        lead = match
    elif charts:
        lead = _drawn(charts[0], "")
    else:
        return None
    section_reqs = (
        tuple(req for req in support_reqs if req.form in ("scale", "stragglers"))
        if entry.section_param
        else ()
    )
    for req in support_reqs:
        if req in (lead_req, drawn_req) or req.form == "mounts" or req in section_reqs:
            continue
        if req.metric == "rank_spread" and all(
            c.rank_spread is None for c in found.cells
        ):
            continue
        if req.form == "outcome_share" or req.metric in RECORDED_SCALES:
            recorded = build._recorded_scale(req, found)
            if isinstance(recorded, str):
                notes.append(recorded)
            else:
                support += recorded
            continue
        got, omitted = build(req, efficiency=req.metric in _TOTALS)
        support += got
        notes += omitted
    if entry.section_param and section_reqs:
        section_charts, section_notes = build._section_charts(
            entry.section_param, section_reqs
        )
        support += section_charts
        notes += section_notes
    # This scale line plots one chart metric. A ladder's metric names several
    # statistics.
    metric = build._metric(lead_req.metric)
    if _is_metric(metric) and not any(
        isinstance(d.spec, ChartSpec) and d.spec.x.kind == "scale" and not d.spec.stats
        for d in (lead, *support)
    ):
        scale, omitted = build._axis(ChartReq("scale", metric, "scale"))
        notes += omitted
        line = [d for d in scale if not _one_point(d)]
        if line and fallback_used:
            lead, fallback_used = line[0], False
        support += line
    unique: dict[str, Drawn] = {lead.spec.id: lead}
    for d in support:
        unique.setdefault(d.spec.id, d)
    support = list(unique.values())[1:]
    spec = lead.spec
    scope = shared_scope(c.row for c in found.cells)
    if (
        lead_req == entry.lead
        and (
            isinstance(spec, ChartSpec)
            and spec.y.metric in _TOTALS
            or isinstance(spec, RowSpec)
            and spec.x.metric in _TOTALS
        )
        and gated_scope(scope)
    ):
        latency = next(
            (
                d
                for d in support
                if (
                    isinstance(d.spec, ChartSpec)
                    and d.spec.y.metric == "latency"
                    and d.spec.series
                    or isinstance(d.spec, RowSpec)
                    and d.spec.type == "ladder"
                    and d.spec.x.metric == "latency"
                )
            ),
            None,
        )
        if latency is not None:
            rate_chart = spec.model_copy(
                update={
                    "footnotes": [
                        *spec.footnotes,
                        f"The {scope}, so the chart draws no ideal ray or efficiency.",
                    ]
                }
            )
            moved = lead.model_copy(
                update={
                    "spec": rate_chart,
                    "nfs_calls": _gated_rate_calls(lead.table, found.cells, systems),
                }
            )
            support = [moved, *(d for d in support if d is not latency)]
            lead, fallback_used = latency, False
    return EntryCharts(
        lead,
        support,
        _fold_footnotes(notes),
        fallback_used,
        any(req.form == "mounts" for req in support_reqs),
    )


def _fold_footnotes(notes: Sequence[str]) -> list[str]:
    """Return each of `notes` once, and fold the notes that share their text from
    the first ` omitted` on into the first of them, which names each of their
    charts, such as `throughput size chart and latency size chart omitted: one
    file size (1 MiB) in the records`. A note without ` omitted` stays as it is.
    Raises nothing."""
    groups: dict[str, list[str]] = {}
    for note in dict.fromkeys(notes):
        name, marker, reason = note.partition(" omitted")
        if marker:
            groups.setdefault(marker + reason, []).append(name)
        else:
            groups[note] = []
    folded = []
    for suffix, names in groups.items():
        if len(names) > 2:
            label = ", ".join(names[:-1]) + ", and " + names[-1]
        else:
            label = " and ".join(names)
        folded.append(label + suffix)
    return folded


def _gated_rate_calls(
    marks: Sequence[TwinRow], cells: Sequence[Cell], systems: Sequence[System]
) -> list[tuple[str, tuple[float, float] | _NfsCallsMissing]]:
    """Return each drawn system's range of cell medians in system order."""
    pins = {m.pin for m in marks}
    by_system: dict[str, list[Aggregate | _NfsCallsMissing]] = {}
    for c in cells:
        if pin_key(c.row) in pins:
            by_system.setdefault(c.row.target_label, []).append(_nfs_calls(c.row))
    rows: list[tuple[str, tuple[float, float] | _NfsCallsMissing]] = []
    for s in systems:
        if calls := by_system.get(s.name):
            medians = [a.median for a in calls if isinstance(a, Aggregate)]
            value: tuple[float, float] | _NfsCallsMissing
            if medians:
                value = min(medians), max(medians)
            else:
                value = "not recorded" if "not recorded" in calls else "not NFS"
            rows.append((s.name, value))
    return rows


def table_twin(spec: ChartSpec | RowSpec | CumulativeSpec) -> list[TwinRow]:
    """Return the numbers table of `spec`, one row per mark it draws, with the
    ranks, nodes, and ranks per node on a scale chart, or one row per step of a
    cumulative line, its share of polls in percent. Raises nothing."""
    if isinstance(spec, CumulativeSpec):
        return [
            TwinRow(
                system=line.system,
                x=" · ".join([line.panel, *line.held.values(), line.place, dur(top)]),
                median=share * 100,
                min=share * 100,
                max=share * 100,
                repeats=line.repeats,
                caveats=[],
                ranks=None,
                nodes=None,
                rpn=None,
                agents_per_node=None,
                pin=line.pin,
                note=f"{line.timeouts} of {line.polls} polls timed out",
            )
            for line in spec.lines
            for top, share in line.points
        ]
    if isinstance(spec, RowSpec):
        return [
            TwinRow(
                system=m.system,
                x=" · ".join(
                    w
                    for w in (
                        r.panel,
                        r.label if spec.type == "group" else None,
                        *r.held.values(),
                        r.place,
                        m.stat,
                    )
                    if w
                ),
                median=m.value,
                min=m.min,
                max=m.max,
                repeats=m.repeats,
                caveats=m.caveats,
                ranks=None,
                nodes=None,
                rpn=None,
                agents_per_node=None,
                pin=m.pin,
                note=r.note,
                open_from_ns=m.open_from_ns,
            )
            for r in spec.rows
            for m in r.marks
        ]
    scale = spec.x.kind == "scale"
    rows = []
    for s in spec.series:
        for p in s.points:
            row = TwinRow(
                system=s.system,
                lane=" · ".join(filter(None, (s.lane, s.stat))),
                x=" · ".join(
                    w
                    for w in (
                        s.facet,
                        *s.held.values(),
                        (
                            spec.x.ticks[spec.x.values.index(p.x)].replace("\n", " · ")
                            if p.x is not None
                            else None
                        ),
                    )
                    if w
                ),
                median=p.median,
                min=p.min,
                max=p.max,
                repeats=p.repeats,
                caveats=p.caveats,
                ranks=p.ranks if scale else None,
                nodes=p.nodes if scale else None,
                rpn=p.rpn if scale else None,
                agents_per_node=p.agents_per_node if scale else None,
                pin=p.pin,
                note=p.note or "",
                open_from_ns=p.open_from_ns,
            )
            if isinstance(p, OutcomePoint):
                row = OutcomeTwinRow(**row.model_dump(), outcome=p.outcome)
            rows.append(row)
    return rows


def pin_key(row: CellRow) -> str:
    """Return the key the compare drawer pins cell `row` by, `<cell>:<phase>`,
    then any role, pass, and direction other than `all`. Escape colons and
    percent signs in the phase. Raises nothing."""
    part = PhasePart(row.phase, row.role, row.pass_, row.direction)
    phase = part.phase.replace("%", "%25").replace(":", "%3A")
    return ":".join((row.cell, phase, *part.suffix()))


def place_of(c: Cell) -> str:
    """Return the placement label of cell `c`, such as `8r·2n`. Raises nothing."""
    return f"{c.row.world_size}r·{c.row.num_nodes}n"


def _drawn(
    spec: ChartSpec
    | RowSpec
    | ChecksSpec
    | StragglersSpec
    | ControlsSpec
    | CumulativeSpec
    | CountersSpec
    | LeadMapSpec,
    caption: str,
) -> Drawn:
    table = (
        []
        if isinstance(
            spec,
            ChecksSpec | StragglersSpec | ControlsSpec | CountersSpec | LeadMapSpec,
        )
        else table_twin(spec)
    )
    return Drawn(spec=spec, caption=caption, table=table)


def _one_point(d: Drawn) -> bool:
    """Whether `d` is an axis chart whose every series has one point."""
    return isinstance(d.spec, ChartSpec) and d.spec.type == "dots"


def _first_try_cost(benchmark: str, params: Mapping[str, Any]) -> str:
    """Return what the delay upper bound of a poll that ended on its first try
    measures, under a poll benchmark's `params`, such as `the method's round
    plus one try`: the bound runs from before the collective ahead of the
    change to the end of the try that saw it (`coord.bracket`). Raises
    nothing."""
    once = {
        "scandir": "one listing",
        "dir_mtime": "one directory stat and one listing",
    }.get(params.get("poll", ""), "one try")
    if benchmark == "coord.visibility" and params.get("poll_interval_ms"):
        # Its poll sleeps before the first try, inside the op.
        return f"the method's round, the wait for the poll's first try, and {once}"
    return f"the method's round plus {once}"


def _spread(vs: Sequence[float]) -> tuple[float, float, float]:
    """Return the lower median, min, and max of sorted `vs`."""
    return vs[(len(vs) - 1) // 2], vs[0], vs[-1]


def _row_mark(
    s: System, p: SpecPoint, stat: str, repeats: int, ops: int, open_: bool = False
) -> RowMark:
    """Return the mark of point `p` of system `s` on a row chart."""
    return RowMark(
        system=s.name,
        slot=s.slot,
        shape=s.shape,
        stat=stat,
        value=p.median,
        min=p.min,
        max=p.max,
        open=open_,
        hollow=p.hollow,
        caveats=p.caveats,
        repeats=repeats,
        ops_per_repeat=ops,
        pin=p.pin,
        open_from_ns=p.open_from_ns,
    )


class _Builder:
    def __init__(
        self,
        benchmark: str,
        part: str,
        found: Part,
        charts: Sequence[ChartSpec],
        systems: Sequence[System],
        summary: Summary,
        scans: Mapping[str, Sequence[ScanRecord]],
        parts: Mapping[str, dict[str, Part]],
    ) -> None:
        self.benchmark = benchmark
        self.part = part
        self.found = found
        self.cells = found.cells
        self.reasons = found.reasons
        self.variant = found.variant
        self.charts = charts
        self.systems = systems
        self.summary = summary
        self.scans = scans
        self.parts = parts
        self.polls = benchmark in _VISIBILITY and part.split()[0] == "visibility"
        self.idle = IDLE_RANKS.get((benchmark, part.split()[0]), IdleRanks())
        self.costs = cell_costs(summary.agent_cost)
        self.local_cells = {row.local_cell for row in self.costs.values()}
        self.cost_cells = {
            (c.cell, c.phase): c
            for c in summary.cells
            if c.cell in self.local_cells and c.direction == "all"
        }
        self.one_placement = (
            len({place_of(c) for c in self.cells if not control_cell(c.params)}) == 1
        )

    def _by_place(self, cells: Iterable[Cell]) -> list[Cell]:
        """Return `cells` by placement, then in the page's system order, so a
        chart's row per system reads as the legend and the scoreboard do."""
        order = {s.name: i for i, s in enumerate(self.systems)}
        return sorted(
            cells, key=lambda c: (_place_key(c), order.get(c.row.target_label, -1))
        )

    def _system(self, c: Cell) -> System | None:
        return next((s for s in self.systems if s.name == c.row.target_label), None)

    def __call__(
        self, req: ChartReq, *, efficiency: bool = False
    ) -> tuple[list[Drawn], list[str]]:
        fallback = req.fallback
        drawn: list[Drawn]
        if req.form not in FORMS:
            drawn, notes = [], [f"{_req_name(req)} omitted: {_UNDRAWN[req.form]}"]
        elif req.form in ("scale", "size"):
            drawn, notes = self._axis(req, efficiency=efficiency)
            kind = STAT_LINES.get(req.metric)
            if (
                fallback is None
                and not (drawn or notes)
                and kind is not None
                and kind.fallback is not None
                and req.form == "scale"
                and (
                    req.stats
                    or not any(c.x.kind in ("scale", "size") for c in self.charts)
                )
            ):
                fallback = kind.fallback._replace(
                    stats=req.stats or kind.fallback.stats
                )
        else:
            build = {
                "checks": self._checks,
                "stragglers": self._stragglers,
                "controls": self._controls,
                "cumulative": self._cumulative,
                "agents": self._agents,
                "parts": self._parts,
                "counters": self._counters,
                "leadmap": self._leadmap,
                "classes": self._classes,
                "mix": self._mix,
            }
            got = (
                self._think_grid(req)
                if req.metric == "cost_p50_ns"
                else build.get(req.form, self._rows)(req)
            )
            drawn, notes = ([], [got]) if isinstance(got, str) else ([got], [])
        if fallback is not None and all(_one_point(d) for d in drawn):
            replacement, omitted = self(
                fallback._replace(caption=req.caption or fallback.caption)
            )
            if req.form in ("scale", "size"):
                scope = shared_scope(c.row for c in self.cells)
                replacement = [
                    d.model_copy(
                        update={"spec": d.spec.model_copy(update={"scope": scope})}
                    )
                    if isinstance(d.spec, RowSpec)
                    else d
                    for d in replacement
                ]
            if replacement or not drawn:
                return replacement, notes + omitted
        if drawn or notes:
            return drawn, notes
        if req.metric == "first_op" and any(c.x.kind == "scale" for c in self.charts):
            return [], ["First op comparison omitted. No cell has both medians."]
        metric = self._metric(req.metric)
        what = _STAT.get(metric) or _WORD.get(metric, metric)
        sizes = {_held_text(c, req.x) for c in self.cells} if req.x else set()
        if req.form == "size" and len(sizes) == 1:
            why = f"one {param_word(req.x or '')} ({sizes.pop()}) in the records"
        elif len({place_of(c) for c in self.cells}) == 1:
            why = "one placement in the records"
        else:
            why = "no cells"
        return [], [f"{what} {req.form} chart omitted: {why}"]

    def _axis(
        self, req: ChartReq, *, efficiency: bool = False
    ) -> tuple[list[Drawn], list[str]]:
        """Return panels and omissions for a scale or size request, with
        efficiency on slope labels when requested and available."""
        metric = self._metric(req.metric)
        if req.form == "scale":
            build = {
                "cost": self._scale_cost,
                "class_latency": self._scale_classes,
                "step_part_ms": self._scale_step_parts,
                "slowest_ratio": self._scale_slowest,
            }
            if metric in build:
                return build[metric](req)
        kind = STAT_LINES.get(metric)
        if metric == "latency" and kind is not None and req.stats:
            kind = kind._replace(
                metrics=tuple((stat, LADDER_METRICS[stat]) for stat in req.stats)
            )
        metrics = {m for _, m in kind.metrics} if kind else {metric}
        charts = (
            part_charts(
                self.benchmark,
                self.part,
                self.found,
                self.systems,
                self.summary,
                stat_request=req,
            )
            if kind and req.facets
            else self.charts
        )
        found = [
            c
            for c in charts
            if c.y.metric in metrics
            and (
                (req.form == "scale" and c.x.kind == "scale")
                or (req.form == "size" and c.x.param == req.x)
            )
        ]
        omitted = []
        if kind:
            panels: dict[str, list[ChartSpec]] = {}
            for c in found:
                suffix = c.id.removeprefix(f"{c.benchmark}:{c.part}:{c.y.metric}:")
                panels.setdefault(suffix, []).append(c)
            if (
                req.form == "scale"
                and metric == "latency"
                and req.stats
                and not any(
                    len({x for c in charts for x in c.x.values}) > 1
                    for charts in panels.values()
                )
            ):
                return [], []
            found = []
            for suffix, charts in panels.items():
                spec = self._stat_lines(req, suffix, charts, kind)
                if spec.series:
                    found.append(spec)
                elif metric != "first_op":
                    omitted.append(self._stat_omission(req.metric, charts))
        # A Spread panel leads only when no Pack panel draws a line or slope.
        found.sort(key=lambda c: (c.type == "dots", c.panel == "spread"))
        if efficiency:
            found = [
                c.model_copy(
                    update={
                        "series": [
                            s.model_copy(
                                update={
                                    "slope": slope.model_copy(
                                        update={
                                            "label": (
                                                f"{slope.label} · "
                                                f"{slope.efficiency} efficiency"
                                            )
                                        }
                                    )
                                }
                            )
                            if (slope := s.slope) is not None
                            and slope.efficiency is not None
                            else s
                            for s in c.series
                        ]
                    }
                )
                for c in found
            ]
        label, rates = self._data_rate_refs(metric)
        if rates:
            found = self._with_reference_notes(found, label, rates)
        return [_drawn(c, self._caption(req.caption, c)) for c in found], omitted

    @staticmethod
    def _stat_omission(metric: str, charts: Sequence[ChartSpec]) -> str:
        name = _WORD.get(metric, metric)
        misses: list[_FloorMiss] = [
            miss
            for c in charts
            if (miss := c._miss) is not None and miss != "zero rate"
        ]
        if misses:
            lowest = min(misses, key=lambda m: m.floor.minimum)
            return _omission_note(name, lowest)
        if any(c._miss == "zero rate" for c in charts):
            return _omission_note(name, "zero rate")
        return f"{name} omitted: no drawable points"

    def _data_rate_refs(self, metric: str) -> tuple[str, dict[tuple[str, str], float]]:
        want = DATA_REFS.get((self.benchmark, metric))
        if want is None:
            return "", {}
        source, label = want
        rate: ChartMetric = (
            "throughput_per_node"
            if metric == "throughput_per_node"
            else "throughput_bps"
        )
        held = HEADLINE[source].held
        refs: dict[tuple[str, str], float] = {}
        for cell in parts_of_cells(self.parts, source):
            if (
                all(_held_text(cell, k) == v for k, v in held.items())
                and read_as(rate, [cell.row]) == rate
                and (value := _value(source, rate, cell))
            ):
                refs.setdefault((cell.row.target_label, place_of(cell)), value[0])
        return label, refs

    @staticmethod
    def _with_reference_notes(
        charts: list[ChartSpec], label: str, rates: Mapping[tuple[str, str], float]
    ) -> list[ChartSpec]:
        def with_reference(series: Series, point: SpecPoint) -> SpecPoint:
            value = rates.get((series.system, f"{point.ranks}r·{point.nodes}n"))
            return (
                point
                if value is None
                else point.model_copy(
                    update={"note": f"Reference {label} at {bps(value)}"}
                )
            )

        return [
            c.model_copy(
                update={
                    "series": [
                        s.model_copy(
                            update={"points": [with_reference(s, p) for p in s.points]}
                        )
                        for s in c.series
                    ]
                }
            )
            for c in charts
        ]

    def _stat_lines(
        self,
        req: ChartReq,
        suffix: str,
        charts: Sequence[ChartSpec],
        kind: StatLines,
    ) -> ChartSpec:
        """Combine the statistic charts of one panel on a shared y axis."""
        base = charts[0]
        x = base.x.param
        assert x is not None
        points = [p for c in charts for s in c.series for p in s.points]
        metrics: dict[str, LineStat] = {m: s for s, m in kind.metrics}
        stats = tuple(metrics.values())
        rank_spread = req.metric == "rank_spread"
        paired = (
            set.intersection(
                *(
                    {p.pin for s in c.series for p in s.points if p.min > 0}
                    for c in charts
                )
            )
            if req.metric == "first_op" and len(charts) == len(stats)
            else set()
        )
        notes = list(dict.fromkeys(w for c in charts for w in c.footnotes))
        references = kind.reference_lines
        poll_latency = self.polls and req.metric == "latency"
        poll_notes: dict[str, str] = {}
        if poll_latency:
            limits, limit_notes = self._poll_limits()
            references += tuple((ref.value, ref.label) for ref in limits)
            notes += limit_notes
        values = [v for p in points for v in (p.median, p.min, p.max)]
        values.extend(v for v, _ in references)
        scale = "log" if kind.scale == "log" else y_scale(values)
        if scale == "log" and any(p.median <= 0 for p in points):
            note = "A zero value has no mark on the log axis."
            if note not in notes:
                notes.append(note)
        cells = {pin_key(c.row): c for c in self.cells}
        series = []
        for c in charts:
            for s in c.series:
                kept = [
                    p
                    for p in s.points
                    if (scale != "log" or p.median > 0)
                    and (req.metric != "first_op" or p.pin in paired)
                ]
                if not kept:
                    continue
                if poll_latency:
                    for p in kept:
                        if p.pin not in poll_notes:
                            cell = cells[p.pin]
                            observed = self._poll_notes(cell)
                            poll_notes[p.pin] = " · ".join(w for w in observed if w)
                            late = self._poll_timeout_note(
                                cell,
                                self._selected_poll_checks(cell),
                                f"polls of {s.system} at {place_of(cell)}",
                            )
                            if late:
                                notes.append(late)
                    if metrics[c.y.metric] == stats[0]:
                        kept = [
                            p.model_copy(update={"note": poll_notes[p.pin] or None})
                            for p in kept
                        ]
                slope = None
                if kind.change:
                    read = _scale_read(x, [(cells[p.pin], p) for p in kept])
                    if read and read[0].median > 0:
                        first, last = read[0], read[-1]
                        slope = slope_of(
                            first, last, c.y.metric, x, _lever(x, first, last)
                        )
                        if slope is not None:
                            slope = slope.model_copy(
                                update={
                                    "ideal": None,
                                    "label": f"×{_times(slope.ratio)}",
                                }
                            )
                series.append(
                    self._control_line(
                        s.model_copy(
                            update={
                                "stat": metrics[c.y.metric],
                                "points": kept,
                                "form": _series_form(kept),
                                "slope": slope,
                            }
                        )
                    )
                )
        series.sort(key=lambda s: (s.slot, stats.index(s.stat) if s.stat else -1))
        values = sorted({p.x for s in series for p in s.points if p.x is not None})
        ticks = {v: t for c in charts for v, t in zip(c.x.values, c.x.ticks)}
        short = {v: t for c in charts for v, t in zip(c.x.values, c.x.short)}
        if rank_spread:
            idle: dict[float, int] = {}
            for s in series:
                for p in s.points:
                    spread = cells[p.pin].rank_spread
                    if p.x is not None and spread is not None and spread.max_idle:
                        idle[p.x] = max(idle.get(p.x, 0), spread.max_idle)
            if idle:
                counts = ", ".join(f"{idle[v]} at {short[v]}" for v in sorted(idle))
                reason = f" ({self.idle.note})" if self.idle.note else ""
                notes.append(
                    f"ranks that {self.idle.words} are left out{reason}: {counts}"
                )
        ends = [v for s in series for p in s.points for v in (p.min, p.max)]
        ends.extend(value for value, _ in references)
        y = base.y.model_copy(
            update={
                "metric": req.metric,
                "scale": scale,
                "lo": min((v for v in ends if v > 0), default=0.0)
                if scale == "log"
                else 0.0,
                "hi": max(ends, default=0.0),
                "stat": None,
                "stat_label": f"median of repeat {', '.join(stats)}"
                if not rank_spread
                else None,
                "population": population(
                    self.benchmark,
                    _scan_paced(self.cells),
                    meaning_of(self.cells).synchronized,
                )
                if not rank_spread
                else None,
                "title": kind.y_title,
            }
        )
        forms = {s.form for s in series}
        have = {s.system for s in series}
        if kind.title_summary is None:
            title = self._row_title(
                req._replace(form="ladder", metric="latency"), "latency", y, ()
            )
        else:
            head = self.part.split(" · ")[0]
            title = (
                f"{head[:1].upper()}{head[1:]} {_WORD[req.metric]} · "
                f"{kind.title_summary} · {scale}"
            )
        return base.model_copy(
            update={
                "id": f"{self.benchmark}:{self.part}:{req.metric}:{suffix}",
                "type": "line"
                if "line" in forms
                else "slope"
                if "slope" in forms
                else "dots",
                "title": title,
                "x": base.x.model_copy(
                    update={
                        "values": values,
                        "ticks": [ticks[v] for v in values],
                        "short": [short[v] for v in values] if short else [],
                    }
                ),
                "y": y,
                "series": series,
                "refs": [],
                "reference_lines": references,
                "stats": stats,
                "coverage": base.coverage.model_copy(
                    update={
                        "have": [s for s in base.coverage.of if s in have],
                        "reasons": {
                            s: base.coverage.reasons.get(s, "no record")
                            for s in base.coverage.of
                            if s not in have
                        },
                    }
                ),
                "footnotes": notes,
            }
        )

    def _control_line(self, series: Series) -> Series:
        if series.points and all(p.cell in self.local_cells for p in series.points):
            return series.model_copy(
                update={"control": True, "lane": "node-local control"}
            )
        return series

    def _ops_scale_panels(self) -> list[ChartSpec]:
        return [
            c for c in self.charts if c.x.kind == "scale" and c.y.metric == "ops_per_s"
        ]

    def _scale_cost(self, req: ChartReq) -> tuple[list[Drawn], list[str]]:
        """Draw paired steady costs in the same panels as the latency lines."""
        bases = self._ops_scale_panels()
        cells = {c.row.cell: c for c in self.cells}
        costs = {
            cell: self.costs[(cell, c.row.phase)]
            for cell, c in cells.items()
            if (cell, c.row.phase) in self.costs
        }
        points: dict[tuple[str, str], tuple[float, float, float]] = {}
        missing: set[str] = set()
        for cell, cost in costs.items():
            if cost.local_cell is None:
                missing.add(place_of(cells[cell]))
                continue
            pair = [cells[c] for c in (cell, cost.local_cell) if c in cells]
            for metric in ("cost_p50_ns", "cost_p99_ns"):
                value = _cost_value(metric, cost)
                if value is not None and all(not _floored(metric, c) for c in pair):
                    points[cell, metric] = value
        placed = sorted({place_of(cells[cell]) for cell, _ in points}, key=_place_sort)
        if len(placed) < 2:
            if placed:
                controls = {
                    control_placement(costs[cell], self.cost_cells) or placed[0]
                    for cell, _ in points
                }
                if controls == {placed[0]}:
                    why = f"a node-local cell at {placed[0]} only"
                else:
                    where = " and ".join(sorted(controls, key=_place_sort))
                    why = (
                        f"a paired cost at {placed[0]} only, against node-local {where}"
                    )
            elif any(row.local_cell is not None for row in costs.values()):
                why = "no paired latency above its floor"
            else:
                why = "no node-local cell in the records"
            return [], [f"difference from node-local along nodes omitted: {why}"]

        footnotes = (
            ["no node-local cell at " + ", ".join(sorted(missing, key=_place_sort))]
            if missing
            else []
        )
        found = []
        for base in bases:
            lines = []
            control_places: dict[str, set[str]] = {}
            for line in base.series:
                for i, (metric, label) in enumerate(_PAIRED["cost"]):
                    marks = []
                    for p in line.points:
                        if (value := points.get((p.cell, metric))) is None:
                            continue
                        row = costs[p.cell]
                        hollow, caveats = _cost_mark(row, self.cost_cells)
                        if row.local_label and (
                            place := control_placement(row, self.cost_cells)
                        ):
                            control_places.setdefault(row.local_label, set()).add(place)
                        marks.append(
                            p.model_copy(
                                update={
                                    "median": value[0],
                                    "min": value[1],
                                    "max": value[2],
                                    "hollow": hollow,
                                    "why": ", ".join([*row.reasons, *row.confounds]),
                                    "caveats": caveats,
                                }
                            )
                        )
                    if marks:
                        lines.append(
                            line.model_copy(
                                update={
                                    "points": marks,
                                    "slope": None,
                                    "form": _series_form(marks),
                                    "lane": " · ".join(
                                        filter(None, (line.lane, label))
                                    ),
                                    "open": i == 1,
                                }
                            )
                        )
            if not lines:
                continue
            ends = [v for line in lines for p in line.points for v in (p.min, p.max)]
            scale = "linear" if min(ends) <= 0 else y_scale(ends)
            if scale == "linear":
                ends.append(0)
            axis_words = "log" if scale == "log" else "linear through 0"
            title = (
                "Steady difference from node-local · shared minus node-local · "
                f"filled: p50 · open: p99 · {axis_words}"
            )
            y = base.y.model_copy(
                update={
                    "metric": "cost",
                    "unit": "ns",
                    "scale": scale,
                    "lo": min(ends),
                    "hi": max(ends),
                    "direction": "lower",
                }
            )
            refs = ((0.0, SAME_AS_LOCAL),) if scale == "linear" else ()
            spec = self._scale_series(base, title, y, lines, footnotes, refs=refs)
            have = set(spec.coverage.have)
            control = {
                c.row.target_label for c in self.cells if c.row.fs_type in LOCAL_FS
            } - have
            control_reasons = {}
            for name in control:
                places = sorted(control_places.get(name, ()), key=_place_sort)
                at = f", at {' and '.join(places)}" if places else ""
                control_reasons[name] = f"the node-local control of each cost{at}"
            spec = spec.model_copy(
                update={
                    "coverage": spec.coverage.model_copy(
                        update={
                            "reasons": {
                                name: control_reasons.get(
                                    name,
                                    base.coverage.reasons.get(name, "no paired cost"),
                                )
                                for name in spec.coverage.of
                                if name not in have
                            },
                        }
                    ),
                }
            )
            found.append(_drawn(spec, req.caption))
        return found, []

    def _scale_classes(self, req: ChartReq) -> tuple[list[Drawn], list[str]]:
        if len({place_of(c) for c in self.cells}) == 1:
            return [], []
        values: _ScaleValues = {}
        notes = []
        for cls, c, tool in self._class_cells():
            turns, note = _turns(tool)
            if not turns and tool.calls:
                note = f"p50 and p99 n/a · {format_turn_count(tool.calls)}"
            if note:
                notes.append(f"{cls} · {c.row.target_label} · {place_of(c)}: {note}")
            cost = self.costs.get((c.row.cell, c.row.phase))
            for stat, value in turns:
                point = _point(c, None, (value,) * 3)
                updates: dict[str, Any] = {}
                if cost is not None and c.row.fs_type not in LOCAL_FS:
                    if stat == "p50":
                        updates["note"] = _over_local(cls, value, cost, self.cost_cells)
                    if cost.local_cell is not None:
                        hollow, caveats = _cost_mark(cost, self.cost_cells)
                        why = dict.fromkeys(
                            filter(None, (point.why, *cost.reasons, *cost.confounds))
                        )
                        updates.update(
                            hollow=point.hollow or hollow,
                            why=", ".join(why),
                            caveats=list(dict.fromkeys([*point.caveats, *caveats])),
                        )
                values.setdefault((cls, stat), {})[c.row.cell] = point.model_copy(
                    update=updates
                )
        drawn = self._scale_agent_values(
            req,
            "Steady turn latency by tool class · p50 and p99 of the turns "
            "pooled over repeats · log",
            values,
            notes,
            columns=("tool class", MIX_CLASSES),
            stat_legend="pooled over repeats",
            stat_note="Each statistic pools the class's turns over repeats.",
            separate_numbers=True,
        )
        return drawn, []

    def _scale_step_parts(self, req: ChartReq) -> tuple[list[Drawn], list[str]]:
        values: _ScaleValues = {}
        notes = []
        for c in self.cells:
            for part, value in (c.row.step_part_ms or {}).items():
                if value.median <= 0:
                    notes.append("A part with no time has no mark on the log axis.")
                    continue
                times = tuple(v * 10**6 for v in (value.median, value.min, value.max))
                values.setdefault((part, None), {})[c.row.cell] = _point(c, None, times)
        drawn = self._scale_agent_values(
            req,
            "Step time by part along nodes · mean per step · log",
            values,
            notes,
            columns=("step part", tuple(PART_CLASS)),
        )
        omitted = (
            "step time by part along nodes omitted: no scale panel with step parts"
        )
        return drawn, [] if drawn else [omitted]

    def _scale_slowest(self, req: ChartReq) -> tuple[list[Drawn], list[str]]:
        values: _ScaleValues = {
            (None, None): {
                c.row.cell: _point(c, None, (v.median, v.min, v.max))
                for c in self.cells
                if (v := c.row.slowest_agent_ratio) is not None
            }
        }
        notes = (
            [
                (
                    f"A placement with fewer than {MIN_FAIR_AGENTS} active agents "
                    "has no mark, since the slowest-agent test does not apply there."
                )
            ]
            if any(c.row.slowest_agent_ratio is None for c in self.cells)
            else []
        )
        unit = op_unit(self.benchmark, self.cells[0].row.phase, meaning_of(self.cells))
        noun = unit.removesuffix("/s")
        drawn = self._scale_agent_values(
            req,
            f"Slowest agent ÷ median agent along nodes · {noun} · linear from 0",
            values,
            notes,
            refs=((1.0, "median agent"),),
        )
        return drawn, [] if drawn else [_NO_MARK["slowest_ratio"]]

    def _scale_agent_values(
        self,
        req: ChartReq,
        title: str,
        values: _ScaleValues,
        footnotes: list[str],
        *,
        columns: tuple[str, Sequence[str]] | None = None,
        refs: tuple[tuple[float, str], ...] = (),
        stat_legend: str | None = None,
        stat_note: str | None = None,
        separate_numbers: bool = False,
    ) -> list[Drawn]:
        if len({place_of(c) for c in self.cells}) < 2:
            return []
        found = []
        for base in self._ops_scale_panels():
            lines = []
            for line in base.series:
                held = line.held
                if columns and base.facets and line.facet is not None:
                    held = {**held, base.facets.param: line.facet}
                for (facet, stat), by_cell in values.items():
                    marks = [
                        mark.model_copy(update={"x": p.x})
                        for p in line.points
                        if (mark := by_cell.get(p.cell)) is not None
                    ]
                    if marks:
                        series = line.model_copy(
                            update={
                                "facet": facet if columns else line.facet,
                                "held": held,
                                "points": marks,
                                "slope": None,
                                "form": _series_form(marks),
                                "stat": stat,
                            }
                        )
                        lines.append(self._control_line(series))
            if not lines:
                continue
            ends = [v for line in lines for p in line.points for v in (p.min, p.max)]
            linear = req.metric in _LINEAR
            if req.metric in _TOPS:
                ends.append(_TOPS[req.metric])
            lo = min([0.0, *ends]) if linear else min(v for v in ends if v > 0)
            y = base.y.model_copy(
                update={
                    "metric": req.metric,
                    "unit": metric_unit(req.metric),
                    "scale": "linear" if linear else "log",
                    "lo": lo,
                    "hi": max(ends),
                    "direction": METRIC_DEFS[req.metric].direction,
                }
            )
            spec = self._scale_series(base, title, y, lines, footnotes, refs=refs)
            if columns:
                param, order = columns
                present = [f for f in order if any(s.facet == f for s in lines)]
                facets = Facet(param=param, values=present, labels=present)
                held_picks = base.held
                if base.facets:
                    f = base.facets
                    held_picks = [
                        *held_picks,
                        Held(param=f.param, values=f.values, default=f.values[0]),
                    ]
                spec = spec.model_copy(update={"facets": facets, "held": held_picks})
            spec = spec.model_copy(
                update={
                    "stats": req.stats,
                    "stat_legend": stat_legend,
                    "stat_note": stat_note,
                    "separate_numbers": separate_numbers,
                }
            )
            found.append(_drawn(spec, req.caption))
        return found

    def _scale_series(
        self,
        base: ChartSpec,
        title: str,
        y: YAxis,
        lines: list[Series],
        footnotes: list[str],
        *,
        refs: tuple[tuple[float, str], ...] = (),
    ) -> ChartSpec:
        """Set the series and value axis while keeping the scale ticks and picks."""
        have = {s.system for s in lines}
        coverage = base.coverage
        return base.model_copy(
            update={
                "id": base.id.replace(":ops_per_s:", f":{y.metric}:", 1),
                "title": title,
                "type": max(
                    (s.form for s in lines), key=("dots", "slope", "line").index
                ),
                "y": y,
                "series": lines,
                "refs": [],
                "reference_lines": refs,
                "coverage": coverage.model_copy(
                    update={
                        "have": [s for s in coverage.of if s in have],
                        "reasons": {
                            s: coverage.reasons.get(s, "no record")
                            for s in coverage.of
                            if s not in have
                        },
                    }
                ),
                "footnotes": list(dict.fromkeys([*base.footnotes, *footnotes])),
            }
        )

    def _metric(self, metric: str) -> str:
        """Return the metric that a request for `metric` plots on this part: the
        first cell's `rate_metric` for `rate_metric`, `read_as` of a chart
        metric that some cell of the part holds, else `metric`."""
        if metric == "rate_metric":
            return self.cells[0].row.rate_metric
        if _is_metric(metric) and any(
            _value(self.benchmark, metric, c) is not None for c in self.cells
        ):
            return read_as(metric, [c.row for c in self.cells])
        return metric

    def _caption(self, caption: str, chart: ChartSpec) -> str:
        """Return `caption` with `{dir}` read as the shared directory's file count,
        `files_per_rank` times ranks, at the fewest and most ranks, or no caption
        when the cells do not share one directory or hold no `files_per_rank`.
        A chart with a `STAT_PEER_CAVEAT` point says why those marks are hollow,
        with each such point's count and placement."""
        peers = sorted(
            {
                (p.ranks, p.nodes, w)
                for s in chart.series
                for p in s.points
                for w in p.caveats
                if w.endswith(STAT_PEER_CAVEAT)
            }
        )
        if peers:
            counts = ", ".join(
                f"{w.removesuffix(STAT_PEER_CAVEAT).strip()} at {r}r·{n}n"
                for r, n, w in peers
            )
            return f"Hollow marks, ranks that stat files another node created: {counts}"
        if "{dir}" not in caption:
            return caption
        sizes = sorted(
            {
                c.params["files_per_rank"] * c.row.world_size
                for c in self.cells
                if isinstance(c.params.get("files_per_rank"), int)
                and c.params.get("layout", "shared") == "shared"
            }
        )
        if len(sizes) < 2:
            return ""
        return caption.format(dir=f"{_short(sizes[0])}→{_short(sizes[-1])}")

    def _strip(self, req: ChartReq) -> Drawn | str:
        """Draw one duration per rank of every selected repeat at the
        `HEADLINE` values. Each system and placement gets a row with its median
        and population, such as `10 rank observations: 2 ranks × 5 repeats`.
        A row with more than `_STRIP_MAX_MARKS` observations keeps
        `_STRIP_TAIL_MARKS` at each end and
        fills the remaining places with evenly spaced observations between them.
        Its note counts every observation and says how many are left out. The
        chart then points to csv/ranks.csv for every rank of every repeat."""
        selected = {r.run_id for r in self.summary.runs if r.selected}
        held, groups = _variants(self.benchmark, self.cells, [])
        cells = [c for g in groups for c in g]
        by_cell: dict[tuple[Any, ...], dict[str, list[float]]] = {}
        for r in self.summary.ranks:
            if r.run_id in selected and r.sweep_nodes is None:
                runs = by_cell.setdefault((r.cell, r.phase, r.role, r.pass_), {})
                runs.setdefault(r.run_id, []).append(float(r.duration_ns))
        rows: list[Row] = []
        capped = False
        for c in self._by_place(cells):
            runs = by_cell.get((c.row.cell, c.row.phase, c.row.role, c.row.pass_), {})
            vs = sorted(v for run in runs.values() for v in run)
            s = self._system(c)
            if not vs or s is None:
                continue
            p = _point(c, None, (vs[0], vs[0], vs[0]))
            shown = _strip_values(vs)
            marks = [
                RowMark(
                    system=s.name,
                    slot=s.slot,
                    shape=s.shape,
                    stat="rank",
                    value=v,
                    min=v,
                    max=v,
                    open=False,
                    hollow=p.hollow,
                    caveats=p.caveats,
                    repeats=1,
                    ops_per_repeat=p.ops_per_repeat,
                    pin=p.pin,
                )
                for v in shown
            ]
            value = dur(vs[(len(vs) - 1) // 2])
            sizes = {len(run) for run in runs.values()}
            repeats = _count(len(runs), "repeat")
            note = f"median {value} · {_count(len(vs), 'rank observation')}" + (
                f": {_count(sizes.pop(), 'rank')} × {repeats}"
                if len(sizes) == 1
                else f" over {repeats}"
            )
            if len(shown) < len(vs):
                capped = True
                note += f" · {len(shown)} shown, {len(vs) - len(shown)} left out"
            rows.append(
                Row(
                    label=s.name,
                    place=place_of(c),
                    panel=None,
                    marks=marks,
                    note=note,
                    missing={},
                    held={h.param: _held_text(c, h.param) for h in held},
                )
            )
        if not rows:
            return f"{_req_name(req)} omitted: no per-rank rows in the records"
        ends = [m.value for r in rows for m in r.marks]
        kind = self.part.split(" · ")[0]
        have = list(dict.fromkeys(r.label for r in rows))
        order = [s.name for s in self.systems]
        footnotes = []
        if capped:
            footnotes.append(
                f"A row of more than {_STRIP_MAX_MARKS} rank observations shows its "
                f"{_STRIP_TAIL_MARKS} lowest, its {_STRIP_TAIL_MARKS} highest, and "
                f"{_STRIP_MAX_MARKS - 2 * _STRIP_TAIL_MARKS} evenly spaced between; "
                "csv/ranks.csv holds every rank of every repeat."
            )
        spec = RowSpec(
            id=f"{self.benchmark}:{self.part}:strip:duration_ns",
            benchmark=self.benchmark,
            part=self.part,
            type="strip",
            title=f"{kind[:1].upper()}{kind[1:]} per-rank time"
            " · each rank of every repeat · log",
            x=RowAxis(
                metric="duration_ns",
                unit="ns",
                scale="log",
                lo=min(ends),
                hi=max(ends),
                stat_label=None,
                population=None,
            ),
            levels=[],
            panels=[],
            rows=rows,
            by_place=False,
            coverage=self.reasons.coverage(have, order),
            footnotes=footnotes,
            refs=[],
            held=held,
        )
        return _drawn(spec, req.caption)

    def _stragglers(self, req: ChartReq) -> Drawn | str:
        held, groups = _variants(
            self.benchmark, [c for c in self.cells if not control_cell(c.params)], []
        )
        rows = [
            StragglerRow(
                system=c.row.target_label,
                place=place_of(c),
                held={h.param: _held_text(c, h.param) for h in held},
                pin=pin_key(c.row),
                run_id=rep.run_id,
                repeat=rep.repeat,
                repeats=c.row.repeats,
                median=rep.median,
                view=rep.view,
                op_noun=op_noun(self.benchmark, c.row.phase, meaning_of([c])),
                worst=rep.worst,
            )
            for group in groups
            for c in self._by_place(group)
            if (rep := c.stragglers) is not None
        ]
        if not rows:
            return f"{_req_name(req)} omitted: no cells"
        order = [s.name for s in self.systems]
        have = {r.system for r in rows}
        phase = self.part.split(" · ")[0]
        head = phase[:1].upper() + phase[1:]
        spec = StragglersSpec(
            id=f"{self.benchmark}:{self.part}:stragglers",
            benchmark=self.benchmark,
            part=self.part,
            title=f"{head} stragglers · "
            + (
                "median repeat"
                if any(r.view.ranks_omitted is not None for r in rows)
                else "slowest nodes, ranks and ops of the median repeat"
            ),
            rows=rows,
            coverage=self.reasons.coverage([s for s in order if s in have], order),
            held=held,
            idle_words=self.idle.words,
            idle_note=self.idle.note,
        )
        return _drawn(spec, req.caption)

    def _recorded_scale(self, req: ChartReq, found: Part) -> list[Drawn] | str:
        definition = RECORDED_SCALES[req.metric]
        if self.one_placement:
            return f"{definition.title.split(' · ')[0]} omitted: one placement in the records"
        blocks = {
            (h.cell, h.phase): h.worst
            for h in self.summary.hazards
            if h.kind == definition.hazard and h.worst is not None
        }
        cells = [c for c in self.cells if not control_cell(c.params)]
        values: dict[str, list[tuple[str, float | Count]]] = {}
        notes = []
        skipped: dict[str, set[str]] = {}
        sources = [
            (c, source)
            for c in cells
            if (
                source := blocks.get((c.row.cell, c.row.phase))
                if definition.hazard
                else c.row
            )
            is not None
        ]
        if definition.zero_note and sources:
            fields, note = definition.zero_note
            if all(
                getattr(source, field) == 0
                for _, source in sources
                for _, field in fields
            ):
                notes.append(note)
        trial_field = definition.trials
        for c, source in sources:
            pin = pin_key(c.row)
            trials = getattr(source, trial_field) if trial_field else None
            for lane, field in definition.fields:
                value = getattr(source, field)
                if value is None:
                    continue
                if trial_field:
                    if trials is None:
                        continue
                    if not 0 <= value <= trials:
                        relation = "exceeds" if value > trials else "is below zero for"
                        skipped.setdefault(place_of(c), set()).add(
                            f"{field} {value} {relation} {trials} {trial_field}"
                        )
                        continue
                    if trials == 0:
                        continue
                    value = Count(value, trials)
                values.setdefault(pin, []).append((lane, value))
        if skipped:
            details = ", ".join(
                f"{place} ({', '.join(sorted(skipped[place]))})"
                for place in sorted(skipped, key=_place_sort)
            )
            notes.append(f"Outcome counts skipped at {details}.")
        if not values:
            if skipped:
                return notes[-1]
            return f"{definition.title.split(' · ')[0]} omitted: no values recorded"
        if definition.omit_all_zero and not any(
            value for points in values.values() for _, value in points
        ):
            return []
        have = {place_of(c) for c in cells if pin_key(c.row) in values}
        missing: dict[str, bool] = {}
        for c in cells:
            place = place_of(c)
            if place in have or place in skipped:
                continue
            incomplete = any(
                w == "no raw side file"
                or w.startswith(("missing raw rank ", "missing raw ranks "))
                for w in c.row.caveats
            )
            missing[place] = missing.get(place, True) and incomplete
        if missing:
            labels = [
                f"{p} (incomplete raw side files)" if missing[p] else p
                for p in sorted(missing, key=_place_sort)
            ]
            where = (
                ", ".join(labels[:-1]) + f" or {labels[-1]}"
                if len(labels) > 1
                else labels[0]
            )
            notes.append(f"No {definition.missing_noun} were recorded at {where}.")
        recorded = _RecordedScale(req.metric, definition, values, notes)
        return [
            _drawn(chart, req.caption)
            for chart in part_charts(
                self.benchmark,
                self.part,
                found,
                self.systems,
                self.summary,
                recorded=recorded,
            )
        ]

    def _section_charts(
        self, param: str, reqs: Sequence[ChartReq]
    ) -> tuple[list[Drawn], list[str]]:
        def reads_section_row(req: ChartReq, *, mixed: bool, whole: bool) -> bool:
            return not mixed or whole == (req.metric in ("rank_spread", "stragglers"))

        sections: dict[PhasePart, dict[str, list[Cell]]] = {}
        split = set()
        for c in self.cells:
            if control_cell(c.params):
                continue
            row = c.row
            section = PhasePart(row.phase, row.role, row.pass_, "all")
            sections.setdefault(section, {}).setdefault(
                str(c.params[param]), []
            ).append(c)
            if row.direction != "all":
                split.add(group_key(row)[:-1])
        for c in parts_of_cells(self.parts, self.benchmark):
            row = c.row
            if row.direction == "all" and group_key(row)[:-1] in split:
                section = PhasePart(row.phase, row.role, row.pass_, "all")
                sections[section].setdefault(section.id, []).append(c)

        order = phase_run_order(self.summary)
        ordered = sorted(
            sections,
            key=lambda section: min(
                order[(c.row.cell, c.row.phase)]
                for cells in sections[section].values()
                for c in cells
            ),
        )
        if not ordered:
            return [], []
        rates = ("throughput_bps", "ops_per_s")
        panels: dict[str, list[tuple[str, list[Drawn]]]] = {}
        stragglers_req = next((req for req in reqs if req.form == "stragglers"), None)
        blended_caption = "Rank and node rates cover both directions."
        stragglers: Drawn | str | None = None
        links: list[tuple[str, dict[str, list[str]]]] = []
        for section in ordered:
            groups = sections[section]
            mixed = any(k != section.id for k in groups)
            plots: dict[str, list[Drawn]] = {}
            for key, cells in groups.items():
                whole = key == section.id
                blended = mixed and whole
                section_part = f"{key} · {self.part}"
                one = self.found._replace(cells=cells)
                multiple = len({place_of(c) for c in cells}) > 1
                charts = (
                    part_charts(
                        self.benchmark, section_part, one, self.systems, self.summary
                    )
                    if multiple
                    else []
                )
                build = _Builder(
                    self.benchmark,
                    section_part,
                    one,
                    charts,
                    self.systems,
                    self.summary,
                    self.scans,
                    self.parts,
                )
                for req in reqs:
                    if (
                        req.form != "scale"
                        or not multiple
                        or not reads_section_row(req, mixed=mixed, whole=whole)
                    ):
                        continue
                    for metric in (
                        rates if req.metric == "rate_metric" else (req.metric,)
                    ):
                        ask = req._replace(
                            metric=metric,
                            caption=blended_caption if blended else req.caption,
                        )
                        axis, _ = build._axis(ask, efficiency=metric in rates)
                        plots.setdefault(metric, []).extend(axis)
                if stragglers_req is not None and reads_section_row(
                    stragglers_req, mixed=mixed, whole=whole
                ):
                    if section == ordered[0]:
                        ask = (
                            stragglers_req._replace(caption=blended_caption)
                            if blended
                            else stragglers_req
                        )
                        stragglers = build._stragglers(ask)
                    else:
                        places: dict[str, list[str]] = {}
                        for c in cells:
                            places.setdefault(place_of(c), []).append(pin_key(c.row))
                        links.append((section.label, places))
            for metric, group in plots.items():
                if group:
                    panels.setdefault(metric, []).append((section.label, group))

        out = []
        notes = []
        names = {
            "latency": "Section latency",
            "rank_spread": "Section rank spread",
            "throughput_bps": "Section throughput",
            "ops_per_s": "Section op rate",
        }
        for req in reqs:
            if req.form == "stragglers":
                if isinstance(stragglers, Drawn):
                    assert isinstance(stragglers.spec, StragglersSpec)
                    spec_with_links = stragglers.spec.model_copy(
                        update={"section_links": links}
                    )
                    out.append(stragglers.model_copy(update={"spec": spec_with_links}))
                elif stragglers:
                    notes.append(stragglers)
                continue
            metrics = rates if req.metric == "rate_metric" else (req.metric,)
            for metric in metrics:
                if section_panels := panels.get(metric):
                    spec = SectionChartsSpec(
                        id=f"{self.benchmark}:{self.part}:sections:{metric}",
                        title=names[metric],
                        panels=section_panels,
                    )
                    out.append(Drawn(spec=spec, caption="", table=[]))
            if not any(m in panels for m in metrics):
                notes.append(
                    f"{_WORD.get(req.metric, req.metric)} scale chart omitted: "
                    "no section with data at multiple placements"
                )
        return out, notes

    def _rows(self, req: ChartReq) -> Drawn | str:
        """Return the dots, pair, group, ladder, or strip chart of `req`, its rows
        at every placement, or why it has none."""
        if req.form == "strip":
            return self._strip(req)
        if req.form == "bullet" or req.metric == "scans":
            return self._paced(req)
        metric = self._metric(req.metric)
        level = req.x if req.form in ("pair", "group") else None
        panel = None
        if req.form == "ladder":
            panel = req.x or next((f for f in req.facets if f != "placement"), None)
        pool = self.cells
        if req.metric == "scans.response":
            pool = [c for c in pool if self.scans.get(c.row.cell)]
        # A control's timeouts are not a storage result, so no row draws them.
        controls = sum(control_cell(c.params) for c in pool)
        pool = [c for c in pool if not control_cell(c.params)]
        held, groups = _variants(self.benchmark, pool, [p for p in (level, panel) if p])
        cells = groups[0] if groups else []
        if level == "steady":
            return self._steady(req, held, groups)
        levels = self._levels(req, pool) if level else []
        if level and len(levels) < (1 if level == "section" else 2):
            level_word = _footnote_param_word(level)
            return f"{_req_name(req)} omitted: one {level_word} level in the records"
        rows: list[Row] = []
        short: list[int] = []
        for group in groups:
            tag = {h.param: _held_text(group[0], h.param) for h in held}
            mine_levels = self._levels(req, group) if level else []
            built: list[Row] = []
            for place in dict.fromkeys(
                place_of(c) for c in sorted(group, key=_place_key)
            ):
                here = [c for c in group if place_of(c) == place]
                values: list[str | None] = (
                    [None] if panel is None else [*_ordered(here, panel)]
                )
                for value in values:
                    at = [
                        c
                        for c in here
                        if value is None or _held_text(c, panel or "") == value
                    ]
                    if req.form == "group":
                        built += self._group_rows(
                            metric, at, level or "", mine_levels, place, value, tag
                        )
                        continue
                    for s in self.systems:
                        mine = [c for c in at if c.row.target_label == s.name]
                        row = self._system_row(
                            req, metric, mine, s, mine_levels, place, value
                        )
                        if row is not None:
                            built.append(row)
                        elif mine:
                            short.append(min(mine[0].ops, default=0))
            rows += [r.model_copy(update={"held": tag}) for r in built]
        rows = [
            r
            for r in rows
            if r.marks or any(why != "no record" for why in r.missing.values())
        ]
        if req.metric == "delay":
            words = READ_PATTERNS[self.benchmark][1]
            rows = [
                r.model_copy(update={"panel": words.get(r.panel or "", r.panel)})
                for r in rows
            ]
            if not rows:
                return "delay ladder omitted: no per-repeat delays in these records"
        elif not any(r.marks for r in rows):
            if self.benchmark == "fio.job" and metric in (
                "ops_per_s",
                "throughput_bps",
            ):
                word = "IOPS" if metric == "ops_per_s" else "GB/s"
                return f"{word} section rows omitted: no section is judged by {word}"
            stat = _STAT.get(metric)
            if short and stat in FLOORS:
                return (
                    f"{stat} omitted: needs {FLOORS[stat].minimum} ops per repeat; "
                    f"repeats have {min(short)}"
                )
            return f"{_req_name(req)} omitted: no cells"
        sizes = [
            _held_text(cells[0], k)
            for k in _varying(self.cells)
            if k in SIZES and len({_held_text(c, k) for c in cells}) == 1
        ]
        size = sizes[0] if sizes and req.form in ("pair", "group") else ""
        if req.form == "group":
            # The title names only the levels the chart draws a row for.
            labels = {r.label for r in rows}
            levels = [lv for lv in levels if self._word(level or "", lv) in labels]
        spec = self._row_spec(req, metric, rows, levels, size)
        refs, notes = self._refs(req, rows)
        if controls:
            notes.append(
                f"{_count(controls, 'control cell')} not drawn: a dir mtime poll "
                "never sees a touch or a nested_create, which leave the mtime of "
                "the directory it watches as it was"
            )
        return _drawn(
            spec.model_copy(update={"refs": refs, "footnotes": notes, "held": held}),
            req.caption,
        )

    def _steady(
        self, req: ChartReq, held: Sequence[Held], groups: Sequence[Sequence[Cell]]
    ) -> Drawn | str:
        """Return the dumbbell of each cell's mean write rate, open, and its
        steady rate, filled, with the change, so a write cache that fills shows
        as a steady rate under the mean, a row per cell of every held group. A
        cell without a steady rate keeps its mean and reads `steady n/a`, with
        `the phase is under 2 s` when every repeat's wall is, the one reason
        the summary's columns can prove. A steady mark counts only the repeats
        with a steady rate, so it is hollow under 3 of them, and the note says
        `from <k> of <n> repeats` when some repeat has none."""
        rows: list[Row] = []
        cells = groups[0] if groups else []
        steady_repeats = Counter(
            group_key(p)
            for p in self.summary.phases
            if p.sweep_nodes is None and p.throughput_steady_bps is not None
        )
        for c in self._by_place(c for g in groups for c in g):
            s = self._system(c)
            steady = c.row.throughput_steady_bps
            mean = (
                None if s is None else self._mark("throughput_bps", c, s, "mean", True)
            )
            if s is None or mean is None:
                continue
            marks = [mean]
            if steady is None:
                wall = c.row.wall_ns
                short = wall is not None and wall.max < 2 * 10**9
                note = "steady n/a" + (" · the phase is under 2 s" if short else "")
            else:
                have = steady_repeats[group_key(c.row)]
                marks.append(
                    mean.model_copy(
                        update={
                            "stat": "steady",
                            "value": steady.median,
                            "min": steady.min,
                            "max": steady.max,
                            "open": False,
                            "repeats": have,
                            "hollow": mean.hollow or have < 3,
                        }
                    )
                )
                words = [
                    _change(mean.value, steady.median) if mean.value else "",
                    f"from {have} of {c.row.repeats} repeats"
                    if have < c.row.repeats
                    else "",
                ]
                note = " · ".join(w for w in words if w)
            rows.append(
                Row(
                    label=s.name,
                    place=place_of(c),
                    panel=None,
                    marks=marks,
                    note=note,
                    missing={},
                    held={h.param: _held_text(c, h.param) for h in held},
                )
            )
        if not rows:
            return f"{_req_name(req)} omitted: no cells"
        size = next(
            (_held_text(cells[0], k) for k in _varying(self.cells) if k in SIZES), ""
        )
        spec = self._row_spec(req, "throughput_bps", rows, ["mean", "steady"], size)
        return _drawn(spec.model_copy(update={"held": list(held)}), req.caption)

    def _paced(self, req: ChartReq) -> Drawn | str:
        """Return the paced scan schedule of each cell with `scans`: a bullet, a
        row per system of its achieved scans/s against the asked `scan_rate` and
        the 19/20 line under which a repeat counts its rate missed, or the due,
        done, and not started scan counts as a group, each the median over
        repeats with its min to max."""
        held, groups = _variants(
            self.benchmark, [c for c in self.cells if self.scans.get(c.row.cell)], []
        )
        cells = [c for g in groups for c in g]
        if not cells:
            return f"{_req_name(req)} omitted: no paced scans in the records"
        bullet = req.form == "bullet"
        fields: list[tuple[str, Callable[[ScanRecord], float]]] = (
            [("achieved", lambda sc: sc.scans_per_s)]
            if bullet
            else [
                ("due", lambda sc: sc.due),
                ("done", lambda sc: sc.done),
                ("not started", lambda sc: sc.due - sc.done),
            ]
        )
        rows: dict[tuple[str, ...], Row] = {}
        rates: dict[tuple[str, ...], tuple[dict[str, str], set[float]]] = {}
        for c in self._by_place(cells):
            s = self._system(c)
            if s is None:
                continue
            tag = {h.param: _held_text(c, h.param) for h in held}
            scans = self.scans[c.row.cell]
            rates.setdefault(tuple(tag.values()), (tag, set()))[1].update(
                sc.scan_rate for sc in scans
            )
            for word, read in fields:
                vs = sorted(float(read(sc)) for sc in scans)
                p = _point(c, None, _spread(vs))
                stat = "median" if bullet else word
                mark = _row_mark(s, p, stat, len(vs), min(sc.done for sc in scans))
                key = (s.name if bullet else word, place_of(c), *tag.values())
                row = rows.setdefault(
                    key,
                    Row(
                        label=key[0],
                        place=key[1],
                        panel=None,
                        marks=[],
                        note=_paced_note(scans) if bullet else "",
                        missing={},
                        held=tag,
                    ),
                )
                row.marks.append(mark)
        ends = [v for r in rows.values() for m in r.marks for v in (m.min, m.max)]
        # Each held group of one asked rate, such as one scan_rate of a sweep,
        # draws its own asked and rate-missed lines.
        refs = [
            RowRef(system=None, place=None, value=v, label=label, held=tag)
            for tag, asked in rates.values()
            if bullet and len(asked) == 1
            for rate in asked
            for v, label in (
                (rate, f"asked {rate:,g}"),
                (float(rate * RATE_MISSED_BELOW), "rate missed below"),
            )
        ]
        unit = metric_unit(req.metric)
        order = [s.name for s in self.systems]
        have = [
            n
            for n in order
            if any(m.system == n for r in rows.values() for m in r.marks)
        ]
        title = (
            "Paced scan rate · achieved vs asked scan_rate · median of repeats · "
            "scans/s · linear from 0"
            if bullet
            else "Paced scans · due, done, and not started per repeat · median of "
            "repeats · scans · linear from 0"
        )
        spec = RowSpec(
            id=f"{self.benchmark}:{self.part}:{req.form}:{req.metric}",
            benchmark=self.benchmark,
            part=self.part,
            type="dots" if bullet else "group",
            title=title,
            x=RowAxis(
                metric=req.metric,
                unit=unit,
                scale="linear",
                lo=0.0,
                hi=max([*ends, *(r.value for r in refs)], default=0.0),
                stat_label=None,
                population=None,
            ),
            levels=[] if bullet else [w for w, _ in fields],
            panels=[],
            rows=list(rows.values()),
            by_place=False,
            coverage=self.reasons.coverage(have, order),
            footnotes=[],
            refs=refs,
            held=held,
        )
        return _drawn(spec, req.caption)

    def _poll_limits(self) -> tuple[list[RowRef], list[str]]:
        """Return limits held at one value and the note for continuous polling."""
        refs = []
        # A coord.visibility cell without poll_interval_ms comes from a record
        # older than the param, whose tries each started when the last one
        # ended (scenarios/docs/coord.visibility.md).
        continuous = self.benchmark == "coord.visibility" and not any(
            "poll_interval_ms" in c.params for c in self.cells
        )
        for k, word, unit, ns in _VISIBILITY[self.benchmark]:
            found = {c.params.get(k) for c in self.cells}
            if len(found) == 1 and isinstance(v := found.pop(), int | float):
                if v == 0 and k == "poll_interval_ms":
                    continuous = True
                elif v > 0:
                    refs.append(
                        RowRef(
                            system=None,
                            place=None,
                            value=v * ns,
                            label=f"{word} {v:g} {unit}",
                        )
                    )
        notes = ["poll interval 0 (continuous polling)"] if continuous else []
        return refs, notes

    def _refs(
        self, req: ChartReq, rows: Sequence[Row]
    ) -> tuple[list[RowRef], list[str]]:
        """Return a poll ladder's limits and notes, with attribute-cache timers
        for a delay ladder. A checkpoint rate row can instead show the matching
        data rate for its system, as named by `DATA_REFS`."""
        if req.form == "ladder" and self.polls:
            refs, notes = self._poll_limits()
            if req.metric == "delay":
                timers, unknown = self._timers(rows)
                refs += timers
                if unknown:
                    notes.append(
                        f"no timer line for {', '.join(unknown)}: its records hold "
                        "no one set of mount options"
                    )
            return refs, notes
        label, rates = self._data_rate_refs(req.metric)
        return [
            RowRef(system=m.system, place=r.place, value=v, label=f"tick: {label}")
            for r in rows
            for m in r.marks
            if (v := rates.get((m.system, r.place))) is not None
        ], []

    def _timers(self, rows: Sequence[Row]) -> tuple[list[RowRef], list[str]]:
        """Return the ticks of a delay ladder at the `acregmin` and `acdirmin`
        of its rows' cells' `attr_timers`, one per system, placement, and held
        values, which the page draws on that system's row in every read
        pattern's panel, and the systems whose cells there hold no one set of
        them, as when a cell has no `attr_timers` or two read patterns' cells
        differ. A node-local filesystem has no client attribute cache, so its
        rows get neither. A timer comes only from a record, never from a
        default."""
        cells = {pin_key(c.row): c for c in self.cells}
        same: dict[tuple[str, ...], list[Row]] = {}
        for row in rows:
            same.setdefault((row.label, row.place, *row.held.values()), []).append(row)
        refs: list[RowRef] = []
        unknown: list[str] = []
        for first, *others in same.values():
            if cells[first.pin].row.fs_type in LOCAL_FS:
                continue
            timers = cells[first.pin].row.attr_timers
            if timers is None or any(
                cells[r.pin].row.attr_timers != timers for r in others
            ):
                unknown.append(first.label)
                continue
            refs += [
                RowRef(
                    system=first.label,
                    place=first.place,
                    value=float(timers[k]) * 1e9,
                    label=f"{k} {timers[k]} s",
                    held=first.held,
                )
                for k in ("acregmin", "acdirmin")
                if k in timers
            ]
        return refs, list(dict.fromkeys(unknown))

    def _levels(self, req: ChartReq, cells: Sequence[Cell]) -> list[str]:
        """Return the levels of a pair or group that a cell or a failed or skipped
        record holds, `req.panels` first, in its order."""
        level = req.x or ""
        found = {_held_text(c, level) for c in cells}
        found |= {lv for lv, _, _ in self._not_ok(level)}
        return catalog_order(found, req.panels)

    def _not_ok(self, level: str) -> list[tuple[str, str, str]]:
        """Return the level, target label, and placement of each selected failed or
        skipped record of the benchmark that sets `level`."""
        out = []
        for r in self.summary.runs:
            v = run_params(r).get(level)
            if (
                r.scenario != self.benchmark
                or not r.selected
                or counts_as_result(r.selected, r.status)
            ):
                continue
            if v is None:
                continue
            out.append((_text(v), r.target_label, f"{r.world_size}r·{r.num_nodes}n"))
        return out

    def _mark(
        self, metric: str, c: Cell, s: System, stat: str, open_: bool = False
    ) -> RowMark | None:
        """Return the mark of `metric` in cell `c`, None under its percentile
        floor or without a value."""
        if not _is_metric(metric) or _floored(metric, c):
            return None
        v = _value(self.benchmark, metric, c)
        if v is None:
            return None
        p = _point(c, None, v, metric=metric)
        return _row_mark(s, p, stat, p.repeats, p.ops_per_repeat, open_)

    def _system_row(
        self,
        req: ChartReq,
        metric: str,
        mine: Sequence[Cell],
        s: System,
        levels: Sequence[str],
        place: str,
        panel: str | None,
    ) -> Row | None:
        """Return the row of system `s` at `place` and `panel`, None when it has
        no mark. A pair row's note is the change from the first level to the
        second, ending ` · ranges overlap` when their min to max ranges overlap."""
        if not mine:
            return None
        row = Row(label=s.name, place=place, panel=panel, marks=[], note="", missing={})
        if req.form == "dots":
            m = self._mark(metric, mine[0], s, "median")
            return None if m is None else row.model_copy(update={"marks": [m]})
        if req.form == "pair":
            level = req.x or ""
            marks = []
            for i, lv in enumerate(levels[:2]):
                c = next((c for c in mine if _held_text(c, level) == lv), None)
                m = (
                    None
                    if c is None
                    else self._mark(metric, c, s, self._word(level, lv), i == 0)
                )
                if m is not None:
                    marks.append(m)
            if not marks:
                return None
            note = ""
            if len(marks) == 2 and marks[0].value > 0:
                a, b = marks
                note = _change(a.value, b.value)
                if a.min <= b.max and b.min <= a.max:
                    note += " · ranges overlap"
            return row.model_copy(update={"marks": marks, "note": note})
        return self._ladder_row(req, mine[0], s, row)

    def _ladder_row(self, req: ChartReq, c: Cell, s: System, row: Row) -> Row | None:
        """Return the ladder row of cell `c`: one mark per stat of `req`, each
        percentile under its floor named in the note with the fewest ops. The
        note also names fio percentiles whose medians are lower bounds. A response
        ladder's floor counts done scans, any other the cell's ops."""
        if req.metric == "delay":
            return self._delay_row(req, c, s, row)
        marks: list[RowMark] = []
        short: list[str] = []
        edge = c.row.latency_open_from_ns
        # Only a response ladder reads the paced scans; a latency ladder of the
        # same cell plots the cell's own scan time.
        scans = self.scans.get(c.row.cell, []) if req.metric == "scans.response" else []
        ops = (
            min((sc.done for sc in scans), default=0)
            if scans
            else min(c.ops, default=0)
        )
        for stat in req.stats:
            if scans:
                vs = [getattr(sc.response, f"{stat}_ns") for sc in scans]
                if any(v is None for v in vs) or (
                    stat in FLOORS and ops < FLOORS[stat].minimum
                ):
                    short.append(stat)
                    continue
                p = _point(c, None, _spread(sorted(float(v) for v in vs)))
                marks.append(_row_mark(s, p, stat, len(vs), ops))
                continue
            m = self._mark(LADDER_METRICS[stat], c, s, stat)
            if m is None:
                short.append(stat)
            else:
                marks.append(m)
        if not marks:
            return None
        floor = f"{', '.join(short)} n/a · {_count(ops, 'op')}" if short else ""
        bounds = [
            m.stat
            for m in marks
            if m.open_from_ns is not None and m.value >= m.open_from_ns
        ]
        bound = ""
        if bounds:
            names = bounds[0]
            if len(bounds) > 1:
                conjunction = ", and " if len(bounds) > 2 else " and "
                names = ", ".join(bounds[:-1]) + conjunction + bounds[-1]
            bound = f"{names} {latency_text(edge, edge)}, in fio's open top latency bin"
        note = " · ".join(n for n in [floor, bound, *self._poll_notes(c)] if n)
        return row.model_copy(update={"marks": marks, "note": note, "floor": floor})

    def _delay_row(self, req: ChartReq, c: Cell, s: System, row: Row) -> Row | None:
        """Return the delay ladder row of cell `c`, None when it has neither a
        delay to mark nor a censored one: one mark per stat of `req`, the median
        over repeats of each repeat's delay upper bound, and for each stat
        without one either `censored`, or the polls a repeat needs for it. The
        note then counts the polls whose first try missed the new state and the
        reader nodes, says what the bound measures when no first try missed it,
        `_first_try_cost`, and gives each node's delegation returns where the
        client counts them, which a count of 0 does not show none granted. A row whose
        every stat is censored, the slowest result, keeps no mark and names them
        as the system's `missing` reason, so the page still draws it."""
        r = c.row
        marks = [
            m
            for stat in req.stats
            if (m := self._mark(f"delay_repeat_{stat}_ns", c, s, stat)) is not None
        ]
        if not marks and not r.delay_repeat_censored:
            return None
        drawn = {m.stat for m in marks}
        floor = " · ".join(
            delay_gap(self.benchmark, r, c.params, stat)
            for stat in req.stats
            if stat not in drawn
        )
        words = [
            f"first read stale: {r.first_try_stale:,} of {r.polls:,} polls · "
            + _count(f"{r.reader_nodes}", "reader node"),
        ]
        if r.first_try_stale == 0:
            words.append(
                "every poll ended on its first try, so the bound is "
                + _first_try_cost(self.benchmark, c.params)
            )
        if r.delegreturns:
            counts = {node: a.median for node, a in r.delegreturns.items()}
            words.append(
                "delegation returns by node: "
                + " · ".join(f"{node}: {n:g}" for node, n in counts.items())
                + (
                    ""
                    if any(counts.values())
                    else " (none counted; this does not show none were granted)"
                )
            )
        row = row.model_copy(update={"pin": pin_key(r), "floor": floor})
        if not marks:
            # The page leaves out a row that has neither a mark nor a reason.
            note = " · ".join(words)
            return row.model_copy(update={"note": note, "missing": {s.name: floor}})
        note = " · ".join(w for w in [floor, *words] if w)
        return row.model_copy(update={"marks": marks, "note": note})

    def _selected_poll_checks(self, c: Cell) -> list[SemanticsRow]:
        selected = {r.run_id for r in self.summary.runs if r.selected}
        return [
            s
            for s in self.summary.semantics
            if s.cell == c.row.cell and s.run_id in selected
        ]

    @staticmethod
    def _poll_timeout_note(
        c: Cell, checks: Sequence[SemanticsRow], noun: str = "polls"
    ) -> str | None:
        visible = [s for s in checks if s.property == "visible_within_timeout"]
        asked = c.params.get("timeout_s")
        limit = "the timeout" if asked is None else f"the {float(asked):g} s timeout"
        return outcome_note(
            sum(s.violations + s.timed_out for s in visible),
            sum(s.checked for s in visible),
            noun,
            f"did not see the new state within {limit}",
        )

    def _poll_notes(self, c: Cell) -> list[str | None]:
        """Return the observations of cell `c` for a part that `polls`, else nothing.
        The notes say how many polls did not see the new state within `timeout_s`,
        from its `visible_within_timeout` violations and timeouts, how many of
        its repeats' latency max ran past `timeout_s`
        in whole ns, `round(timeout_s * 10**9)`, the deadline the scenarios
        set, since a poll's last try can return long after it, then, from the
        summary's poll fields, how many saw the new state on the first try
        before the timeout, or missed it, how many the record's `timeouts`
        counts, the delay ranks those polls censor, the delay p50 that bounds
        the rest, and how many of its `close_to_open` checks, or `write_visible`
        checks under a held writer, which also count race reads, found a torn or
        wrong read. Such a read also ends a poll on its first try, so beside one
        a fresh first try reads as one that ended the poll. The counts are the
        row's own, so a row at another held value, system, or placement never
        carries them."""
        if not self.polls:
            return []
        # duration_s stops later rounds and never ends a poll. The check and
        # the record's `timeouts` both count a poll as late when it saw nothing
        # new by the deadline or saw it only on a try that started at or after
        # it (_poll in coord.py, PollTally.add). A try that started in time
        # gives a delay sample however late it returns, so the row also counts
        # the repeats whose latency max ran past timeout_s.
        mine = self._selected_poll_checks(c)
        reads = [s for s in mine if s.property in ("close_to_open", "write_visible")]
        noun = "close_to_open checks"
        if any(s.property == "write_visible" for s in reads):
            noun = "write_visible checks, over the visibility polls and race reads,"
        wrong = outcome_note(
            sum(s.violations for s in reads),
            sum(s.checked for s in reads),
            noun,
            "found a torn or wrong read",
        )
        r = c.row
        # A record without `timeout_s` names no timeout, and the build's default
        # may not be the one it ran with, so the row names no number for it.
        asked = c.params.get("timeout_s")
        timeout = None if asked is None else float(asked)
        same = (r.cell, r.phase, r.role, r.pass_, r.direction)
        repeats = [
            p
            for p in self.summary.phases
            if (p.cell, p.phase, p.role, p.pass_, p.direction) == same
            and p.sweep_nodes is None
        ]
        notes = [
            self._poll_timeout_note(c, mine),
            None
            if timeout is None
            else outcome_note(
                sum((p.latency_max_ns or 0) > round(timeout * 10**9) for p in repeats),
                len(repeats),
                "repeats",
                f"ran a poll past the {timeout:g} s timeout",
            ),
        ]
        # A storage error ends its poll unjudged, so no count below holds it.
        if faults := met_faults(
            {"faults": s.faults} for s in mine if s.property == "visible_within_timeout"
        ):
            notes.append(
                f"the readers also met storage errors that judged no poll: "
                f"{fault_counts(faults)}"
            )
        if not r.polls or r.first_try_stale is None:
            return [*notes, wrong]
        upper, lower = r.delay_p50_ns, r.delay_lower_p50_ns
        late = r.timeouts or 0
        censored = r.delay_censored or []
        timed_out = [
            outcome_note(
                late,
                r.polls,
                "polls",
                "saw nothing new by the timeout or saw it only on a try that "
                "started at or after it, so they give no delay sample",
            ),
            None
            if not censored
            else (
                f"no delay {', '.join(censored)}, since "
                f"{'its rank falls' if len(censored) == 1 else 'their ranks fall'} "
                "among the timed-out polls"
            ),
        ]
        if r.first_try_stale == 0:
            seen = (
                "ended on the first try"
                if wrong
                else "saw the new state on the first try"
            )
            if late:
                seen += " before the timeout"
            notes += [outcome_note(r.polls - late, r.polls, "polls", seen), *timed_out]
            if upper is not None:
                notes.append(
                    f"delay p50 upper bound {dur(upper)} is "
                    + _first_try_cost(self.benchmark, c.params)
                )
            return [*notes, wrong]
        notes += [
            outcome_note(
                r.first_try_stale,
                r.polls,
                "polls",
                "missed the new state on the first try",
            ),
            *timed_out,
        ]
        if upper is not None and lower is not None:
            notes.append(
                f"delay p50 {dur(lower)} to {dur(upper)}, the lower a bucket floor, "
                "low by at most 1/32, and the upper a bucket top, high by at most 1/32"
            )
        return [*notes, wrong]

    def _group_rows(
        self,
        metric: str,
        at: Sequence[Cell],
        level: str,
        levels: Sequence[str],
        place: str,
        panel: str | None,
        held: Mapping[str, str],
    ) -> list[Row]:
        """Return one row per level at `place` and `panel`, a mark per system with
        a cell, and for each other system its reason: the `missing_reasons` at
        `place` of its records and planned jobs that hold the part's variant,
        the `held` values, and the level, else `no record`."""
        held = {k: v for k, v in held.items() if k != "scale"}
        rows = []
        for lv in levels:
            marks: list[RowMark] = []
            missing: dict[str, str] = {}
            whys = missing_reasons(
                self.summary,
                self.benchmark,
                place,
                {**texts(self.variant), **held, level: lv},
            )
            for s in self.systems:
                c = next(
                    (
                        c
                        for c in at
                        if c.row.target_label == s.name and _held_text(c, level) == lv
                    ),
                    None,
                )
                m = None if c is None else self._mark(metric, c, s, "median")
                if m is not None:
                    marks.append(m)
                    continue
                if s.name in whys:
                    missing[s.name] = whys[s.name]
                elif any(c.row.target_label == s.name for c in at):
                    missing[s.name] = "no record"
            rows.append(
                Row(
                    label=self._word(level, lv),
                    place=place,
                    panel=panel,
                    marks=marks,
                    note="",
                    missing=missing,
                )
            )
        return rows

    def _think_grid(self, req: ChartReq) -> Drawn | str:
        """Return the p50 difference from node-local along each `_think_rows` row
        that holds a cell of the part: a row per think time, in the order of the
        least planned pause p50 of its cells, with a mark per shared system
        whose cell there has a cost, its low and high ends and hollow state as
        on the cost ladder, and a note that gives each marked system's frontier
        of the agents sweep its cell is a level of. A think row runs 1 rank on
        1 node, and its cells differ only in the think params, `duration_s`,
        `iterations`, and `agents_per_rank`, so the rows hold each other param
        that varies over the marked cells, and `agents_per_rank`, as
        `_variants` holds them, and `iterations` where it clashes
        (`_think_clash`). A think row's cells may span parts, as when a longer
        think time runs a longer `duration_s`, but in a group whose
        `duration_s` clashes the grid keeps only the part's own cells, so a
        rerun at another `duration_s` or `iterations` does not mark its
        system twice in a row. A clashing group without a cell of the part
        is left out with a footnote that names it and its durations."""
        mine = {(c.row.cell, c.row.phase) for c in self.cells}
        benchmark_cells = parts_of_cells(self.parts, self.benchmark)
        think_rows = [
            r
            for r in _think_rows(self.summary, benchmark_cells)
            if any((p.cell, r.phase) in mine for p in r.points)
        ]
        cells = {(c.row.cell, c.row.phase): c for c in benchmark_cells}
        costs = cell_costs(self.summary.agent_cost)
        frontiers = {
            (lvl.cell, s.phase): s.frontier
            for s in self.summary.capacity_surface
            if s.sweep == "agents"
            for lvl in s.levels
        }
        systems = {s.name: s for s in self.systems}
        marked: list[tuple[Cell, str, float, RowMark, str | None]] = []
        for r in think_rows:
            for p in r.points:
                cost = costs.get((p.cell, r.phase))
                v = None if cost is None else _cost_value("cost_p50_ns", cost)
                if cost is None or v is None:
                    continue
                c, s = cells[(p.cell, r.phase)], systems[r.system]
                hollow, caveats = _cost_mark(cost, self.cost_cells)
                q = _point(c, None, v).model_copy(
                    update={"hollow": hollow, "caveats": caveats}
                )
                mark = _row_mark(s, q, "p50", q.repeats, q.ops_per_repeat)
                assert p.x is not None  # set on every think row
                frontier = frontiers.get((p.cell, r.phase))
                marked.append((c, p.label, p.x, mark, frontier))
        free = [*THINK_AXIS, "iterations"]
        # A rerun of one think time at another duration sits on the card of
        # that duration, so each card marks its own cells of such a group.
        clash = _think_clash(
            [(c, label) for c, label, *_ in marked], "duration_s", free
        )
        here = [(c.row.cell, c.row.phase) in mine for c, *_ in marked]
        drawn = {g for g, h in zip(clash, here) if g and h}
        lost: dict[tuple[str, ...], set[Any]] = {}
        for (c, *_), g in zip(marked, clash):
            if g and g not in drawn:
                lost.setdefault(g, set()).add(c.params.get("duration_s"))
        notes = [
            f"{' · '.join(g)} omitted: run at duration_s "
            f"{' and '.join(_text(d) for d in sorted(ds, key=_sort_key))}, each on "
            "the card of its duration"
            for g, ds in lost.items()
        ]
        marked = [m for m, g, h in zip(marked, clash, here) if not g or h]
        if not marked:
            return f"{_req_name(req)} omitted: no think row has a cost"
        if any(
            _think_clash([(c, label) for c, label, *_ in marked], "iterations", free)
        ):
            free.remove("iterations")
        held, _ = _variants(self.benchmark, [c for c, *_ in marked], free)
        found: dict[tuple[tuple[str, ...], str], list[tuple[RowMark, str | None]]] = {}
        pause: dict[str, float] = {}
        for c, label, x, mark, frontier in marked:
            key = tuple(_held_text(c, h.param) for h in held)
            found.setdefault((key, label), []).append((mark, frontier))
            # Systems at one think setting draw different pauses, so a label
            # sorts by the least of them.
            pause[label] = min(x, pause.get(label, x))
        labels = sorted(pause, key=lambda label: pause[label])
        rows = [
            Row(
                label=label,
                place="1r·1n",
                panel=None,
                marks=[m for m, _ in at],
                note=" · ".join(f"{m.system}: {f}" for m, f in at if f),
                missing={},
                held={h.param: v for h, v in zip(held, key)},
            )
            for (key, label), at in sorted(
                found.items(),
                key=lambda kv: (
                    [h.values.index(v) for h, v in zip(held, kv[0][0])],
                    labels.index(kv[0][1]),
                ),
            )
        ]
        ends = [v for r in rows for m in r.marks for v in (m.min, m.max)]
        have = {m.system for r in rows for m in r.marks}

        def why(c: Cell) -> str:
            if c.row.fs_type in LOCAL_FS:
                return "the node-local control of each cost"
            return "no difference from node-local on a think row"

        anywhere = {c.row.target_label: why(c) for c in self.cells}
        reasons = self.reasons._replace(anywhere=self.reasons.anywhere | anywhere)
        order = [s.name for s in self.systems]
        spec = RowSpec(
            id=f"{self.benchmark}:{self.part}:group:cost_p50_ns:think",
            benchmark=self.benchmark,
            part=self.part,
            type="group",
            title="Difference from node-local p50 by think time · "
            "shared minus node-local · linear through 0",
            x=RowAxis(
                metric="cost_p50_ns",
                unit=metric_unit("cost_p50_ns"),
                scale="linear",
                lo=min([0.0, *ends]),
                hi=max(ends),
                stat_label="median of repeat p50",
                population=None,
                derived=True,
                formula=COST_FORMULA,
            ),
            levels=labels,
            panels=[],
            rows=rows,
            by_place=False,
            coverage=reasons.coverage([n for n in order if n in have], order),
            footnotes=notes,
            refs=[RowRef(system=None, place=None, value=0.0, label=SAME_AS_LOCAL)],
            held=held,
        )
        return _drawn(spec, req.caption)

    def _word(self, param: str, value: str) -> str:
        """Return the level's facet heading from `_FACET_WORDS`, else the value."""
        return _FACET_WORDS.get((param, value), value)

    def _row_spec(
        self,
        req: ChartReq,
        metric: str,
        rows: list[Row],
        levels: Sequence[str],
        at: str = "",
    ) -> RowSpec:
        """Return the row chart of `rows` with its axis, title, and coverage; `at`
        names the size a pair or group is read at, such as `64 MiB`."""
        meaning = meaning_of(self.cells)
        unit = metric_unit(
            metric, op_unit(self.benchmark, self.cells[0].row.phase, meaning)
        )
        ends = [v for r in rows for m in r.marks for v in (m.min, m.max)]
        scale: Literal["log", "linear"] = (
            "log" if unit == "ns" and req.form in ("pair", "ladder") else y_scale(ends)
        )
        if scale == "log":
            ends = [v for v in ends if v > 0]
        stats = (
            req.stats if req.form == "ladder" else [s for s in [_STAT.get(metric)] if s]
        )
        scans = req.metric == "scans.response"
        axis = RowAxis(
            metric=req.metric if req.form == "ladder" else metric,
            unit=unit,
            scale=scale,
            lo=min(ends, default=0.0) if scale == "log" else 0.0,
            hi=max(ends, default=0.0),
            stat_label=f"median of repeat {', '.join(stats)}" if stats else None,
            population=(
                "response from due time"
                if scans
                else "per poll"
                if req.metric == "delay"
                else population(
                    self.benchmark,
                    _scan_paced(self.cells),
                    meaning.synchronized,
                )
                if stats
                else None
            ),
            derived=metric == "throughput_per_node",
            formula=PER_NODE if metric == "throughput_per_node" else None,
        )
        have = [
            s.name
            for s in self.systems
            if any(m.system == s.name for r in rows for m in r.marks)
        ]
        order = [s.name for s in self.systems]
        return RowSpec(
            id=":".join(
                [
                    self.benchmark,
                    self.part,
                    req.form,
                    self._metric(req.metric),
                    req.x or "none",
                ]
            ),
            benchmark=self.benchmark,
            part=self.part,
            type=_ROW_TYPES[req.form],
            title=self._row_title(req, metric, axis, levels, at),
            x=axis,
            levels=[self._word(req.x or "", lv) for lv in levels],
            panels=list(dict.fromkeys(r.panel for r in rows if r.panel)),
            rows=rows,
            by_place="placement" in req.facets,
            coverage=self.reasons.coverage(have, order),
            footnotes=[],
            refs=[],
        )

    def _row_title(
        self,
        req: ChartReq,
        metric: str,
        axis: RowAxis | YAxis,
        levels: Sequence[str],
        at: str = "",
    ) -> str:
        """Return a row chart's title: the part and what it shows, the op of a
        ladder, the statistic and population of a latency, the unit, and the
        scale. A time or byte-rate axis names no unit, since its ticks carry
        theirs and the rows it shows, at the picked placement and held
        values, can sit in another unit than its largest row."""
        kind = self.part.split(" · ")[0]
        head = kind[:1].upper() + kind[1:]
        what = (
            "scan response"
            if req.metric == "scans.response"
            else "observation delay, upper bound r − a (reader clock)"
            if req.metric == "delay"
            else "poll time"
            if req.form == "ladder" and self.polls
            else "latency"
            if req.form == "ladder"
            else _STAT.get(metric) or _WORD.get(metric, metric)
        )
        words = [f"{head} {what}"]
        if req.form in ("pair", "group"):
            words.append(
                f"by {param_word(req.x or '')}: "
                + " vs ".join(self._word(req.x or "", lv) for lv in levels)
                + (f" at {at}" if at else "")
            )
        if req.form == "ladder" and req.metric in ("latency", "latency_with_max"):
            m = meaning_of(self.cells)
            words.append(m.op or _UNKNOWN_OP[m.why])
        if axis.stat_label and axis.population:
            words += [axis.stat_label, axis.population]
        if axis.unit not in ("ns", "B/s"):
            words.append(axis.unit)
        words.append("log" if axis.scale == "log" else "linear from 0")
        return " · ".join(words)

    def _part_checks(self) -> list[SemanticsRow]:
        """Return the `semantics` rows of every record of the part's own cells, and
        of each record of its benchmark whose cell has none, a job whose attempts
        all failed, whose params hold the part's variant values. Superseded and
        failed attempts count, as the findings count them, so a promised violation
        that failed its run still shows after a retry of its job passes."""
        mine = {c.row.cell for c in self.cells}
        celled = {c.cell for c in self.summary.cells}
        mine |= {
            r.cell
            for r in self.summary.runs
            if r.scenario == self.benchmark
            and r.cell not in celled
            and holds(run_params(r), texts(self.variant))
        }
        return [
            s
            for s in self.summary.semantics
            if s.scenario == self.benchmark and s.cell in mine
        ]

    def _checks(self, req: ChartReq) -> Drawn | str:
        """Return the check matrix of the `_part_checks` rows of the part's
        own cells, so each variant part (a job file, `duration_s`, or `scan_rate`)
        shows only its records' checks, summed per property, system, and
        placement."""
        rows = self._part_checks()
        if not rows:
            return "checks omitted: the records hold no semantics rows"
        spec = check_matrix(
            self.summary,
            self.systems,
            self.benchmark,
            self.part,
            rows,
            "placement" in req.facets,
            self.reasons,
        )
        return _drawn(spec, req.caption)

    def _agents(self, req: ChartReq) -> Drawn | str:
        """Return the capacity chart of `req.metric` along agents per node, or
        with `req.x` `nodes` along the nodes of nodes sweeps, or why it is left
        out: a line per sweep of `capacity_sweeps`, from `_sweep_line`, or a
        line of each metric of `_PAIRED`, the second open, with the reference
        lines of `_capacity_refs`, and across the chart the bound of a test of
        `_RULES` or the 0 line of a cost on a linear axis. A cost has lines of
        the shared sweeps only, and is linear through 0 unless every value is
        above 0. A chart of `_NO_MARK` is left out when no sweep has a mark of
        it, and so is a cost chart whose every cost is under its floor, which
        its reason names. The params other than the x that vary over the
        sweeps' cells are held. A system with cells on the card but no mark
        says why in the coverage line, and the chart along nodes is captioned
        by each sweep's result in agents. When a card with no nodes sweep has a
        cell of more than 1 rank per node, the reason it leaves out the chart
        along nodes says that a nodes sweep needs 1 rank per node."""
        nodes = req.x == "nodes"
        by_cell = {c.row.cell: c for c in self.cells}
        sweeps = capacity_sweeps(
            self.summary.capacity_surface,
            self.summary.agent_scaling,
            by_cell,
            "nodes" if nodes else "agents",
        )
        if not sweeps:
            if nodes:
                if any(c.row.world_size != c.row.num_nodes for c in self.cells):
                    return (
                        "agents across nodes chart omitted: no nodes sweep, "
                        "which needs 1 rank per node"
                    )
                return "agents across nodes chart omitted: no nodes sweep"
            return f"capacity grid omitted: {_NO_SWEEP}"
        drawn_cells, held = self._sweep_held(
            sweeps, () if nodes else ("agents_per_rank",)
        )
        cost = req.metric == "cost"
        costs = cell_costs(self.summary.agent_cost) if cost else None
        lines: list[Series] = []
        refs: list[Ref] = []
        footnotes: list[str] = []
        short: dict[str, list[int]] = {}
        for row, a in sweeps:
            control = row.role == "node-local control"
            if cost and control:
                continue
            for i, (metric, lane) in enumerate(
                _PAIRED.get(req.metric, [(req.metric, "")])
            ):
                line, left = self._sweep_line(metric, row, a, by_cell, held, costs)
                if lane:
                    line = line.model_copy(
                        update={
                            "lane": " · ".join(filter(None, (line.lane, lane))),
                            "open": i == 1,
                        }
                    )
                lines.append(line)
                short.setdefault(metric, []).extend(left)
            if not control:
                got, notes = _capacity_refs(req.metric, lines[-1], row, a, by_cell)
                refs += got
                footnotes += notes
        if req.metric == "slowest_ratio" and any(
            lvl.slowest_note for _, a in sweeps for lvl in a.levels
        ):
            footnotes.append(_FEW_AGENTS)
        floors = {_STAT[m]: min(ops) for m, ops in short.items() if ops}
        if req.metric in _NO_MARK and not any(s.points for s in lines):
            if floors:
                # Only a cost has a floor among these charts, and its p50's is
                # the lower.
                stat, ops = next(iter(floors.items()))
                return (
                    f"cost chart omitted: {stat} needs {FLOORS[stat].minimum} ops per "
                    f"repeat; repeats have {ops}"
                )
            return _NO_MARK[req.metric]
        for stat, ops in floors.items():
            footnotes.append(
                f"{stat} omitted: needs {FLOORS[stat].minimum} ops per repeat; "
                f"repeats have {ops}"
            )
        values = sorted({float(s.level) for row, _ in sweeps for s in row.levels})
        whiskers = [v for s in lines for p in s.points for v in (p.min, p.max)]
        scale: Literal["log", "linear"] = (
            "linear"
            if req.metric in _LINEAR or (cost and min(whiskers) <= 0)
            else y_scale(whiskers)
        )
        if scale == "log" and any(p.median <= 0 for s in lines for p in s.points):
            footnotes.append("A zero value has no mark on the log axis.")
            for i, s in enumerate(lines):
                kept = [p for p in s.points if p.median > 0]
                lines[i] = s.model_copy(
                    update={"points": kept, "form": _series_form(kept)}
                )
        bound: tuple[float, str] | None = None
        if req.metric in _RULES:
            rule = float(_RULES[req.metric])
            bound = (rule, f"rule {rule:g}")
        elif cost and scale == "linear":
            bound = (0.0, SAME_AS_LOCAL)
        if bound is not None:
            refs.append(
                Ref(
                    kind="bound",
                    facet=None,
                    held={},
                    x0=values[0],
                    y0=bound[0],
                    x1=values[-1],
                    y1=bound[0],
                    label=bound[1],
                )
            )
        # A bound is drawn across the plot, so it sets the y range too.
        ends = whiskers + [r.y0 for r in refs if r.kind == "bound"]
        if req.metric in _TOPS:
            ends.append(_TOPS[req.metric])
        busy = any(a.basis == "think" for _, a in sweeps)
        y, title = self._capacity_axis(req.metric, scale, ends, drawn_cells, busy)
        forms = {s.form for s in lines if s.points}
        drawn = {s.system for s in lines if s.points}
        if nodes:
            ticks = _node_ticks(sweeps, values)
            x_title = "Nodes, log2 (1 rank per node)"
        else:
            ticks = [capacity_tick(n) for n in values]
            x_title = "Agents per node, log2 (Nr·Mn: N ranks on M nodes)"
        spec = ChartSpec(
            id=f"{self.benchmark}:{self.part}:{req.metric}:{req.x}",
            benchmark=self.benchmark,
            part=self.part,
            type="line" if "line" in forms else "slope" if "slope" in forms else "dots",
            panel=None,
            title=title,
            x=XAxis(
                param=req.x,
                kind="scale",
                scale="log2",
                values=values,
                ticks=ticks,
                # The first line names the level; the rest repeats its placement.
                short=[t.split("\n")[0] for t in ticks],
                title=x_title,
            ),
            y=y,
            series=lines,
            facets=None,
            held=held,
            refs=refs,
            coverage=self._sweep_coverage(
                sweeps,
                drawn,
                "no nodes sweep" if nodes else _NO_SWEEP,
                "the node-local control of each cost" if cost else None,
            ),
            footnotes=footnotes,
            scope=shared_scope(c.row for c in drawn_cells),
        )
        caption = " · ".join(
            f"{row.target_label}: {row.agents_text}"
            for row, _ in sweeps
            if row.agents_text
        )
        return _drawn(spec, caption)

    def _sweep_held(
        self,
        sweeps: Sequence[tuple[CapacitySurfaceRow, AgentScalingRow]],
        x: Sequence[str],
    ) -> tuple[list[Cell], list[Held]]:
        """Return the cells of `sweeps` on the card and the params other than
        `x` that vary over them. The cells of a sweep share every param but
        the one it sweeps, so those params tell its sweeps apart."""
        by_cell = {c.row.cell: c for c in self.cells}
        cells = [
            by_cell[s.cell]
            for row, _ in sweeps
            for s in row.levels
            if s.cell in by_cell
        ]
        held, _ = _variants(self.benchmark, cells, x)
        return cells, held

    def _sweep_coverage(
        self,
        sweeps: Sequence[tuple[CapacitySurfaceRow, AgentScalingRow]],
        drawn: Collection[str],
        none: str,
        control: str | None = None,
    ) -> Coverage:
        """Return the coverage of a chart of `sweeps` on which the systems
        `drawn` have a mark. Each other system with cells on the card has no
        such sweep, `none`, is a node-local control, `control` when given, or
        has no level with a mark."""
        roles = {row.target_label: row.role for row, _ in sweeps}

        def why(system: str) -> str:
            if system not in roles:
                return none
            if control is not None and roles[system] == "node-local control":
                return control
            return "no level of its sweep has a mark"

        anywhere = {c.row.target_label: why(c.row.target_label) for c in self.cells}
        reasons = self.reasons._replace(anywhere=self.reasons.anywhere | anywhere)
        order = [s.name for s in self.systems]
        return reasons.coverage([n for n in order if n in drawn], order)

    def _sweep_line(
        self,
        metric: str,
        row: CapacitySurfaceRow,
        a: AgentScalingRow,
        by_cell: dict[str, Cell],
        held: Sequence[Held],
        costs: _Costs | None,
    ) -> tuple[Series, list[int]]:
        """Return the line of the sweep `row`, judged in `a`, on a capacity
        chart of `metric`, its points from `_capacity_points` with the costs
        `costs`, and the fewest ops of a repeat of each level that the
        metric's floor leaves out. A node-local control's line is a `control`
        series with lane `node-local control`. The line holds its
        cells' values of `held`."""
        points, short = _capacity_points(
            metric, row, a, by_cell, costs, self.cost_cells
        )
        control = row.role == "node-local control"
        first = next(by_cell[s.cell] for s in row.levels if s.cell in by_cell)
        system = self._system(first)
        assert system is not None  # every cell's target is a system of the page
        line = Series(
            system=system.name,
            slot=system.slot,
            shape=system.shape,
            lane="node-local control" if control else "",
            facet=None,
            held={h.param: _held_text(first, h.param) for h in held},
            form=_series_form(points),
            slope=None,
            points=points,
            control=control,
        )
        return line, short

    def _capacity_axis(
        self,
        metric: str,
        scale: Literal["log", "linear"],
        ends: Sequence[float],
        cells: Sequence[Cell],
        busy: bool,
    ) -> tuple[YAxis, str]:
        """Return the y axis over `ends` and the title of a capacity chart of
        `metric` on `scale`, whose unit, latency population, and the noun the
        slowest-agent ratio counts, such as `turns`, follow the op meaning of
        `cells`. With `busy`, when a sweep with think time is among
        the chart's, the efficiency is of busy steps/s, which its title and
        formula name. A linear axis starts at 0, or below it for a cost under
        0."""
        meaning = meaning_of(cells)
        stat = _STAT.get(metric)
        unit = op_unit(self.benchmark, cells[0].row.phase, meaning)
        noun = unit.removesuffix("/s")
        # Without pauses a sweep's busy rate is its steps/s, so the busy words
        # hold for every sweep of the chart.
        words, rate = (
            (f"busy {unit}", "steps / (wall − planned pauses)")
            if busy
            else (unit, "ops_per_s")
        )
        formulas = {
            "ops_per_s_per_node": "ops_per_s / num_nodes, same cell",
            "efficiency": f"{rate} / (agents per node × R1), R1 = lower median "
            "of the counted level-1 repeats",
            "slowest_ratio": f"slowest agent's {noun} / median agent's {noun}",
            "cost": COST_FORMULA,
        }
        y = YAxis(
            metric=metric,
            unit=metric_unit(metric, unit),
            scale=scale,
            lo=min((v for v in ends if v > 0), default=0.0)
            if scale == "log"
            else min([0.0, *ends]),
            hi=max(ends, default=0.0),
            stat=stat,
            stat_label=f"median of repeat {stat}" if stat else None,
            direction=METRIC_DEFS[metric].direction,
            population=population(self.benchmark, False, meaning.synchronized)
            if stat
            else None,
            derived=metric in formulas,
            formula=formulas.get(metric),
        )
        if stat:
            return y, _title(self.part, metric, y)
        axis = "log" if scale == "log" else "linear from 0"
        head = f"{unit[:1].upper()}{unit[1:]}"
        titles = {
            "efficiency": f"Efficiency · {words} ÷ (agents × 1-agent {words}) · "
            "linear from 0",
            "slowest_ratio": f"Slowest agent ÷ median agent · {noun} · linear from 0",
            "cpu": "CPU · % of the node's CPUs · filled: whole node · open: agents "
            "· linear from 0",
            "cpu_pressure_pct": "CPU pressure · % of time some task of the node "
            "waited for a CPU · linear from 0",
            "cost": "Difference from node-local at the same density · "
            "shared minus node-local · filled: p50 · open: p99 · "
            + ("log" if scale == "log" else "linear through 0"),
            "ops_per_s": f"{head} across nodes · median of repeats · {unit} · {axis}",
        }
        return y, titles.get(
            metric, f"{head} per node · median of repeats · {unit} · {axis}"
        )

    def _parts(self, req: ChartReq) -> Drawn | str:
        """Return the step time by part of each sweep of `capacity_sweeps`, or
        why it is left out: a panel per step part in `PART_CLASS` order and a
        row per sweep, whose marks are the part's mean time per step in the
        cells of the sweep's last good level, open, and its first slow level,
        filled, or, without both, of level 1 and its highest tested level, with
        a footnote that names the missing level. A first slow level that failed
        only on a defect, as `summary.defect_tests` decides, slowed nothing, so
        it counts as missing. A part with no time has no mark on the log
        axis."""
        by_cell = {c.row.cell: c for c in self.cells}
        sweeps = capacity_sweeps(
            self.summary.capacity_surface, self.summary.agent_scaling, by_cell
        )
        _, held = self._sweep_held(sweeps, ("agents_per_rank",))
        rows: list[Row] = []
        footnotes: list[str] = []
        for row, _ in sweeps:
            slow = None if defect_tests(row) else row.first_slow
            if row.last_good is not None and slow is not None:
                levels = (row.last_good, slow)
            else:
                levels = (row.levels[0].level, row.levels[-1].level)
                missing = " or ".join(
                    name
                    for name, n in (("last good", row.last_good), ("first slow", slow))
                    if n is None
                )
                footnotes.append(
                    f"{row.target_label}: no {missing} level, so level 1 and the "
                    "highest level"
                )
            cell_at = {
                s.level: by_cell[s.cell] for s in row.levels if s.cell in by_cell
            }
            first = next(iter(cell_at.values()))
            system = self._system(first)
            assert system is not None  # every cell's target is a system of the page
            for part in PART_CLASS:
                marks = []
                for i, n in enumerate(levels):
                    # A level whose records all failed has no cell.
                    c = cell_at.get(n)
                    if c is None:
                        continue
                    v = (c.row.step_part_ms or {}).get(part)
                    if v is None:
                        continue
                    if v.median <= 0:
                        footnotes.append(
                            "A part with no time has no mark on the log axis."
                        )
                        continue
                    ns = (v.median * 10**6, v.min * 10**6, v.max * 10**6)
                    p = _point(c, None, ns)
                    stat = f"{_count(n, 'agent')}/node"
                    marks.append(
                        _row_mark(system, p, stat, p.repeats, p.ops_per_repeat, i == 0)
                    )
                if not marks:
                    continue
                note = ""
                if len(marks) == 2:
                    note = _change(marks[0].value, marks[1].value)
                rows.append(
                    Row(
                        label=system.name,
                        place=place_of(first),
                        panel=part,
                        marks=marks,
                        note=note,
                        missing={},
                        held={h.param: _held_text(first, h.param) for h in held},
                    )
                )
        if not rows:
            return "step time by part omitted: no step parts recorded"
        ends = [v for r in rows for m in r.marks for v in (m.min, m.max)]
        spec = RowSpec(
            id=f"{self.benchmark}:{self.part}:parts:{req.metric}",
            benchmark=self.benchmark,
            part=self.part,
            type="parts",
            title="Step time by part · mean per step · log",
            x=RowAxis(
                metric=req.metric,
                unit=metric_unit(req.metric),
                scale="log",
                lo=min(ends),
                hi=max(ends),
                stat_label=None,
                population=None,
            ),
            levels=[
                "last good level, else level 1",
                "first slow level, else the highest",
            ],
            panels=list(dict.fromkeys(r.panel for r in rows if r.panel)),
            rows=rows,
            by_place=False,
            coverage=self._sweep_coverage(
                sweeps, {m.system for r in rows for m in r.marks}, _NO_SWEEP
            ),
            footnotes=list(dict.fromkeys(footnotes)),
            refs=[],
            held=held,
        )
        return _drawn(spec, req.caption)

    def _counters(self, req: ChartReq) -> Drawn:
        """Return the counters of each sweep of `capacity_sweeps`, a row per
        level with a cell: its voluntary switches per step, client RPCs per
        second, wire RPCs per op, agents' CPU per step, and the most throttled
        time of any rank over the steady phase, each its cell's median, and
        each sweep's `signals` as a footnote. A row names its sweep by its
        system and its values of the params that tell the sweeps apart."""
        by_cell = {c.row.cell: c for c in self.cells}
        sweeps = capacity_sweeps(
            self.summary.capacity_surface, self.summary.agent_scaling, by_cell
        )
        _, held = self._sweep_held(sweeps, ("agents_per_rank",))
        rows: list[CounterRow] = []
        for row, _ in sweeps:
            first = next(by_cell[s.cell] for s in row.levels if s.cell in by_cell)
            label = " · ".join(
                [row.target_label, *(_held_text(first, h.param) for h in held)]
            )
            for s in row.levels:
                if s.cell not in by_cell:
                    continue
                c = by_cell[s.cell].row
                counters: list[tuple[Aggregate | None, Callable[[float], str]]] = [
                    (c.switches_per_step, per_op),
                    (c.client_rpcs_per_s, per_op),
                    (c.wire_per_op, per_op),
                    (c.agent_cpu_ms_per_step, lambda ms: dur(ms * 10**6)),
                    (c.throttled_local_us, lambda us: dur(us * 10**3)),
                ]
                values = ["-" if v is None else text(v.median) for v, text in counters]
                rows.append(
                    CounterRow(
                        system=row.target_label,
                        label=label,
                        values=[str(s.level), *values],
                    )
                )
        spec = CountersSpec(
            id=f"{self.benchmark}:{self.part}:counters",
            benchmark=self.benchmark,
            part=self.part,
            type="counters",
            title="Counters per level · median of repeats",
            columns=[
                "agents/node",
                "switches/step",
                "client RPCs/s",
                "wire RPCs/op",
                "agents' CPU/step",
                "throttled in phase (most of any rank)",
            ],
            rows=rows,
            footnotes=[
                f"{row.target_label}: {row.signals}" for row, _ in sweeps if row.signals
            ],
        )
        return _drawn(spec, req.caption)

    def _classes(self, req: ChartReq) -> Drawn | str:
        """Return the turn latency of each tool class of the cells'
        `tool_classes`, a panel per class and a row per cell in the order of
        `_class_cells`, at every held value: the class's turn p50 and p99, pooled over the repeats, on a
        log axis, a p99 under its floor named with the class's turns. A
        node-local cell's row is a control, under the shared rows of its class.
        A shared row ends as `_over_local` gives, and with a node-local partner
        its marks also take the pair's `_cost_mark`, as every cost chart does."""
        held, _ = _variants(self.benchmark, self.cells, [])
        costs = cell_costs(self.summary.agent_cost)
        rows: list[Row] = []
        for cls, c, t in self._class_cells():
            values, note = _turns(t)
            if not values:
                continue
            p = _point(c, None, (0.0, 0.0, 0.0))
            hollow, caveats = p.hollow, p.caveats
            control = c.row.fs_type in LOCAL_FS
            if control:
                end = "node-local control"
            else:
                cost = costs[(c.row.cell, c.row.phase)]
                end = _over_local(cls, values[0][1], cost, self.cost_cells)
                if cost.local_cell is not None:
                    pair_hollow, pair_caveats = _cost_mark(cost, self.cost_cells)
                    hollow = hollow or pair_hollow
                    caveats = list(dict.fromkeys([*caveats, *pair_caveats]))
            note = " · ".join(w for w in (note, end) if w)
            rows.append(
                self._class_row(
                    cls,
                    c,
                    held,
                    values,
                    note,
                    hollow=hollow,
                    caveats=caveats,
                    control=control,
                )
            )
        if not rows:
            return "per-class turn latency omitted: no class latency in these cells"
        ends = [m.value for r in rows for m in r.marks]
        x = RowAxis(
            metric=req.metric,
            unit=metric_unit(req.metric),
            scale="log",
            lo=min(ends),
            hi=max(ends),
            stat_label="pooled p50, p99 over repeats",
            population="per turn of the class",
        )
        title = (
            f"{self._head()} turn latency by tool class · p50 and p99 of the turns "
            "pooled over repeats · per turn of the class · log"
        )
        return self._class_spec(req, rows, held, "classes", title, x, [])

    def _mix(self, req: ChartReq) -> Drawn | str:
        """Return the tool mix of the cells' `tool_classes`, a panel per class
        and a row per cell in the order of `_class_cells`, at every held value:
        the class's planned
        share of the calls, open, and the share that ran, filled, on a linear
        axis, with the change in percentage points. The mix is not judged, so
        its marks are never hollow and no row is a control. A class without a
        call that ran has no row."""
        held, _ = _variants(self.benchmark, self.cells, [])
        rows: list[Row] = []
        for cls, c, t in self._class_cells():
            values, note = _shares(t)
            if not values:
                continue
            caveats = _point(c, None, (0.0, 0.0, 0.0)).caveats
            rows.append(
                self._class_row(
                    cls,
                    c,
                    held,
                    values,
                    note,
                    hollow=False,
                    caveats=caveats,
                    open_first=True,
                )
            )
        if not rows:
            return "tool mix omitted: no class calls in these cells"
        x = RowAxis(
            metric=req.metric,
            unit=metric_unit(req.metric),
            scale="linear",
            lo=0.0,
            hi=max(m.value for r in rows for m in r.marks),
            stat_label=None,
            population=None,
        )
        title = f"{self._head()} tool mix · % of calls · linear from 0"
        levels = ["planned", "achieved"]
        return self._class_spec(req, rows, held, "pair", title, x, levels)

    def _class_cells(self) -> list[tuple[str, Cell, ToolClass]]:
        """Return each tool class of each cell's `tool_classes`, in
        `MIX_CLASSES` order and, within a class, in the cells' place order with
        the node-local cells last, so a control row sits under the shared
        rows."""
        cells = sorted(
            self._by_place(self.cells), key=lambda c: c.row.fs_type in LOCAL_FS
        )
        return [
            (cls, c, t)
            for cls in MIX_CLASSES
            for c in cells
            if (t := (c.row.tool_classes or {}).get(cls)) is not None
        ]

    def _class_row(
        self,
        cls: str,
        c: Cell,
        held: Sequence[Held],
        values: Sequence[tuple[str, float]],
        note: str,
        *,
        hollow: bool,
        caveats: list[str],
        control: bool = False,
        open_first: bool = False,
    ) -> Row:
        """Return the row of tool class `cls` of cell `c` in panel `cls`: a mark
        per stat and value of `values`, each `hollow` with `caveats`, the first
        open with `open_first` and every other filled, ending with `note`, at
        the cell's value of each param of `held`, a control with `control`."""
        s = self._system(c)
        assert s is not None  # every cell's target is a system of the page
        flags = {"hollow": hollow, "caveats": caveats}
        marks = []
        for i, (stat, v) in enumerate(values):
            p = _point(c, None, (v, v, v)).model_copy(update=flags)
            marks.append(
                _row_mark(
                    s, p, stat, p.repeats, p.ops_per_repeat, open_first and i == 0
                )
            )
        return Row(
            label=s.name,
            place=place_of(c),
            panel=cls,
            marks=marks,
            note=note,
            missing={},
            held={h.param: _held_text(c, h.param) for h in held},
            control=control,
        )

    def _class_spec(
        self,
        req: ChartReq,
        rows: list[Row],
        held: list[Held],
        kind: Literal["classes", "pair"],
        title: str,
        x: RowAxis,
        levels: list[str],
    ) -> Drawn:
        """Return the class chart of `rows`, of type `kind`, titled `title`, on
        axis `x`, a panel per class that has a row, holding the params `held`."""
        spec = RowSpec(
            id=f"{self.benchmark}:{self.part}:{req.form}:{req.metric}",
            benchmark=self.benchmark,
            part=self.part,
            type=kind,
            title=title,
            x=x,
            levels=levels,
            panels=list(dict.fromkeys(r.panel for r in rows if r.panel)),
            rows=rows,
            by_place=False,
            coverage=self.reasons.coverage(
                [s.name for s in self.systems if any(r.label == s.name for r in rows)],
                [s.name for s in self.systems],
            ),
            footnotes=[],
            refs=[],
            held=held,
            separate_numbers=kind == "classes",
        )
        return _drawn(spec, req.caption)

    def _head(self) -> str:
        """Return the part's kind, such as `Steady`, to open a chart title."""
        kind = self.part.split(" · ")[0]
        return kind[:1].upper() + kind[1:]

    def _leadmap(self, req: ChartReq) -> Drawn | str:
        """Return the `lead_grids` of the `lead_map` rows that hold a cell of
        the part, so a part split by a variant param draws only its own."""
        here = {c.row.cell for c in self.cells}
        rows = [
            r
            for r in self.summary.lead_map
            if any(e.cell in here for lvl in r.levels for e in lvl.entries)
        ]
        if not rows:
            return "lead map omitted: no sweep that two or more shared targets ran"
        spec = LeadMapSpec(
            id=f"{self.benchmark}:{self.part}:leadmap",
            benchmark=self.benchmark,
            part=self.part,
            type="leadmap",
            title="Lead map · which shared target leads each level",
            grids=lead_grids(rows, self.summary.runs),
            footnotes=[],
        )
        return _drawn(spec, req.caption)

    def _cumulative(self, req: ChartReq) -> Drawn | str:
        """Return the share of each cell's polls that saw the new state by each
        delay upper bound, its `delay_cdf` over its `polls`, a line per cell in
        a panel per read pattern, with every held value's lines. A timed-out
        poll joins no step, so a line ends at the share of polls that saw the
        new state by the timeout."""
        param, words = READ_PATTERNS[self.benchmark]
        held, groups = _variants(self.benchmark, self.cells, [param])
        lines = []
        for c in self._by_place(c for g in groups for c in g):
            s = self._system(c)
            if s is None or not c.row.delay_cdf or not c.row.polls:
                continue
            value = _held_text(c, param)
            lines.append(
                CumulativeLine(
                    system=s.name,
                    slot=s.slot,
                    place=place_of(c),
                    panel=words.get(value, value),
                    held={h.param: _held_text(c, h.param) for h in held},
                    points=[(top, n / c.row.polls) for top, n in c.row.delay_cdf],
                    timeouts=c.row.polls - c.row.delay_cdf[-1][1],
                    polls=c.row.polls,
                    repeats=c.row.repeats,
                    pin=pin_key(c.row),
                )
            )
        if not lines:
            return "cumulative omitted: no per-poll delays in these records"
        found = {line.panel for line in lines}
        panels = [
            w for v in _ordered(self.cells, param) if (w := words.get(v, v)) in found
        ]
        spec = CumulativeSpec(
            id=f"{self.benchmark}:{self.part}:{req.form}:{req.metric}",
            benchmark=self.benchmark,
            part=self.part,
            type="cumulative",
            title="Share of polls that saw the new state by each observation delay "
            "upper bound · log",
            panels=panels,
            lines=lines,
            held=held,
            coverage=self.reasons.coverage(
                [
                    s.name
                    for s in self.systems
                    if any(x.system == s.name for x in lines)
                ],
                [s.name for s in self.systems],
            ),
            footnotes=[],
        )
        return _drawn(spec, req.caption)

    def _controls(self, req: ChartReq) -> Drawn | str:
        """Return the controls table of the part's cells: each cell's asked
        `sleep_ns`, its params' value, None when they lack it, beside its
        measured p50, with the timing quality and skew bound of its selected
        `phases` rows. No expected fault outcome is shown, as the records hold
        none."""
        by_name = {s.name: s for s in self.systems}
        vary = [k for k in _varying(self.cells) if k != "sleep_ns"]
        rows = []
        for c in sorted(self.cells, key=_place_key):
            r = c.row
            s = by_name.get(r.target_label)
            if s is None:
                continue
            # A neighbor job's passes share the cell and phase; each is its own
            # cell row, so the phase rows match it on role, pass, and direction too.
            same = (r.cell, r.phase, r.role, r.pass_, r.direction)
            phases = [
                p
                for p in self.summary.phases
                if (p.cell, p.phase, p.role, p.pass_, p.direction) == same
            ]
            p50 = r.latency_p50_ns
            asked = c.params.get("sleep_ns")
            rows.append(
                ControlRow(
                    system=s.name,
                    slot=s.slot,
                    shape=s.shape,
                    place=place_of(c),
                    params={k: _held_text(c, k) for k in vary},
                    sleep_ns=None if asked is None else int(asked),
                    p50_ns=None if p50 is None else p50.median,
                    p50_min_ns=None if p50 is None else p50.min,
                    p50_max_ns=None if p50 is None else p50.max,
                    repeats=r.repeats,
                    good_timing=sum(p.timing_quality == "good" for p in phases),
                    skew_bound_ns=max((p.skew_bound_ns for p in phases), default=None),
                    pin=pin_key(r),
                )
            )
        if not rows:
            return "controls omitted: no cells"
        order = [s.name for s in self.systems]
        have = [n for n in order if any(r.system == n for r in rows)]
        spec = ControlsSpec(
            id=f"{self.benchmark}:{self.part}:controls",
            benchmark=self.benchmark,
            part=self.part,
            type="controls",
            title="Harness controls · asked sleep vs measured p50 per system and "
            "placement · not ranked",
            rows=rows,
            coverage=self.reasons.coverage(have, order),
            footnotes=[],
        )
        return _drawn(spec, req.caption)


def _turns(t: ToolClass) -> tuple[list[tuple[LadderStat, float]], str]:
    """Return the p50 and p99 of tool class `t` that it has, and a note that
    names a p99 under its floor with the class's turns, such as `p99 n/a · 40
    turns`. A class under the p50 floor is under the p99 floor too, so it has
    neither."""
    if t.p50_ns is None:
        return [], ""
    if t.p99_ns is None:
        return [("p50", float(t.p50_ns))], f"p99 n/a · {format_turn_count(t.calls)}"
    return [("p50", float(t.p50_ns)), ("p99", float(t.p99_ns))], ""


def _over_local(
    cls: str,
    p50: float,
    cost: AgentCostRow,
    cells: Mapping[tuple[str, str], CellRow],
) -> str:
    """Return a shared cell's turn p50 `p50` of tool class `cls` over the same
    class's p50 on the node-local partner of its `agent_cost` row `cost`, such
    as `×4 over node-local at p50`, `node-local: no p50` when the partner has
    none, or, without a partner, the reason `cost` gives, such as `no
    node-local cell at this level`. With a partner the end adds the pair's
    `pair_words`, whose caveats say why. `cells` holds the node-local cells
    by id and phase. The partner's entry gives its class p50 and, when its
    placement differs, the placement in the words, as in
    `×4 over node-local 4r·1n at p50`."""
    if cost.local_cell is None:
        return cost.reasons[0]
    pair = pair_words(cost)
    local = (cells[cost.local_cell, cost.phase].tool_classes or {}).get(cls)
    label = node_local_label(control_placement(cost, cells))
    if local is None or local.p50_ns is None:
        return f"{label}: no p50{pair}"
    return f"×{_times(p50 / local.p50_ns)} over {label} at p50{pair}"


def _shares(t: ToolClass) -> tuple[list[tuple[str, float]], str]:
    """Return the planned and achieved shares of the calls of tool class `t`
    and the change in percentage points, such as `+0.4 pt`, or nothing when
    no call ran. The change is the `units.decimal_text` at one decimal of the
    exact difference of the two floats, so a change of exactly 0.05 pt in
    counts reads `+0.1 pt` or `-0.1 pt` though the floats land it a few ulps
    short, and a change that rounds to 0 reads `0.0 pt`, never `-0.0 pt`."""
    if t.achieved_pct is None:
        return [], ""
    values = [("planned", t.planned_pct), ("achieved", t.achieved_pct)]
    change = Fraction(t.achieved_pct) - Fraction(t.planned_pct)
    return values, f"{decimal_text(change, 1, signed=True)} pt"


def check_matrix(
    summary: Summary,
    systems: Sequence[System],
    benchmark: str,
    part: str,
    rows: Sequence[SemanticsRow],
    by_place: bool,
    reasons: Reasons,
) -> ChecksSpec:
    """Return the check matrix of `rows`, `semantics` rows of `benchmark`: a row
    per property in catalog order, then by name, and a cell per system of
    `systems` and placement that has rows, by `_check_cell`, with the coverage
    that `reasons` gives the systems without a cell. Raises nothing."""
    entry = CATALOG[benchmark]
    props = sorted(
        {s.property for s in rows},
        key=lambda p: (entry.checks.index(p) if p in entry.checks else 99, p),
    )
    by_name = {s.name: s for s in systems}
    order = [s.name for s in systems]
    superseded = {r.run_id for r in summary.runs if not r.selected}
    level = _agents_levels(summary, rows)
    out = []
    for prop, agents in sorted(
        {(s.property, level.get(s.run_id)) for s in rows},
        key=lambda pa: (props.index(pa[0]), pa[1] or 0),
    ):
        cells: dict[tuple[str, str], list[SemanticsRow]] = {}
        for s in rows:
            if (
                s.property == prop
                and level.get(s.run_id) == agents
                and s.target_label in by_name
            ):
                key = (s.target_label, f"{s.world_size}r·{s.num_nodes}n")
                cells.setdefault(key, []).append(s)
        ordered = sorted(
            cells.items(),
            key=lambda kv: (order.index(kv[0][0]), _place_sort(kv[0][1])),
        )
        out.append(
            CheckRow(
                property=prop,
                level=""
                if agents is None
                else f"{param_word('agents_per_rank')} {agents}",
                cells=[
                    _check_cell(by_name[name], place, found, superseded)
                    for (name, place), found in ordered
                ],
            )
        )
    have = [n for n in order if any(c.system == n for r in out for c in r.cells)]
    return ChecksSpec(
        id=f"{benchmark}:{part}:checks",
        benchmark=benchmark,
        part=part,
        type="checks",
        title="POSIX checks · violations / checked per system and placement",
        rows=out,
        by_place=by_place,
        coverage=reasons.coverage(have, order),
        footnotes=[],
    )


def _paced_note(scans: Sequence[ScanRecord]) -> str:
    """Return the note of a paced scan rate row: how many repeats are
    `rate_missed`, the `rate missed` caveat's rule, and the asked rates when the
    row holds more than one, which then get no asked line."""
    rates = sorted({sc.scan_rate for sc in scans})
    missed = sum(map(rate_missed, scans))
    words = [f"asked {' / '.join(f'{r:,g}' for r in rates)}"] if len(rates) > 1 else []
    if missed:
        words.append(f"rate missed in {missed} of {len(scans)}")
    return " · ".join(words)


def _agents_levels(
    summary: Summary, rows: Sequence[SemanticsRow]
) -> dict[str, int | None]:
    """Return the `agents_per_rank` of each record of `rows` by run id when one
    system and placement holds records of two or more levels, which the check
    matrix then gives a row each, else an empty map, so no level splits a
    row. Raises nothing."""
    level = {r.run_id: r.params.get("agents_per_rank") for r in summary.runs}
    found: dict[tuple[str, int, int], set[Any]] = {}
    for s in rows:
        key = (s.target_label, s.world_size, s.num_nodes)
        found.setdefault(key, set()).add(level.get(s.run_id))
    if all(len(levels) < 2 for levels in found.values()):
        return {}
    return {s.run_id: level.get(s.run_id) for s in rows}


def _check_cell(
    s: System,
    place: str,
    rows: Sequence[SemanticsRow],
    superseded: Collection[str],
) -> CheckCell:
    """Return the cell of `rows`, one property on system `s` at `place`, with
    how many of its records hold a violation or timeout, and how many of those
    are in `superseded`, the run ids of superseded records."""
    v = check_verdict(rows)
    w = _witness(rows)
    events = {r.run_id for r in rows if r.violations or r.timed_out}
    return CheckCell(
        system=s.name,
        slot=s.slot,
        shape=s.shape,
        place=place,
        promised=v.promised,
        checked=v.checked,
        violations=v.violations,
        timed_out=v.timed_out,
        misses=v.counts() if v.calls else None,
        state=v.state,
        runs=len({r.run_id for r in rows}),
        event_runs=len(events),
        superseded_runs=len(events & set(superseded)),
        one_host=v.state == "held" and one_host((r.hosts, r.checked) for r in rows),
        example=None if w is None else w.example,
    )


def _witness(rows: Sequence[SemanticsRow]) -> SemanticsRow | None:
    """Return the row whose `example` explains the `check_verdict` of `rows`:
    among the rows that promised the property when the verdict's rows did, else
    among the rest, the first with an example, a row with violations before one
    that only timed out. Returns None when none of them has an example. Raises
    nothing."""
    side = check_verdict(rows).promised
    ranked = sorted(
        (r for r in rows if r.promised == side), key=lambda r: r.violations == 0
    )
    return next((r for r in ranked if r.example), None)


def _follows(cells: Sequence[Cell], k: str, x: str) -> bool:
    """Return True when `MOVES_WITH` lets `k` move with x `x` and it takes one
    value at each value of `x` over `cells`. Raises nothing."""
    return k in MOVES_WITH.get(x, ()) and _moves_with(cells, k, x)


THINK_AXIS = ("duration_s", *THINK_PARAMS)
"""The `agent.session` params whose values the cells of one think row may differ
in, besides `iterations` and `agents_per_rank`. A longer think time needs a
longer `duration_s` for the same steps."""


class _ThinkPoint(NamedTuple):
    """A cell of a think row: its planned pause p50 in ms, None when its
    `agent_cost` row is unpaired, and its think words."""

    cell: str
    x: float | None
    label: str


class _ThinkRow(NamedTuple):
    """The cells of one think row: their phase, system, and points."""

    phase: str
    system: str
    points: list[_ThinkPoint]


def _think_rows(summary: Summary, cells: Sequence[Cell]) -> list[_ThinkRow]:
    """Return the think rows of `summary` over `cells`, each the shared `agent.session`
    steady cells at 1 rank of one phase and target label, so of one run, whose
    scenario version and params differ only in `THINK_AXIS`, `iterations`, and
    `agents_per_rank`, at two or more think words, sorted by system. A cell's
    pause p50 is the `think_p50_ns` of its `agent_cost` row, 0 at think 0. A
    paired cell with think time but no pause p50 recorded joins no row. Points
    sort by pause p50, words, agents per rank, and cell. Raises nothing."""
    costs = cell_costs(summary.agent_cost)
    defaults = load_scenario("agent.session").Params.model_construct()
    base = defaults.model_dump(mode="json")
    blank = {*THINK_AXIS, "iterations", "agents_per_rank"}
    found: dict[tuple[str, str, str], list[tuple[_ThinkPoint, int]]] = {}
    for c in cells:
        cost = costs.get((c.row.cell, c.row.phase))
        if cost is None or c.row.world_size != 1:
            continue
        params = base | c.params
        x = None if cost.think_p50_ns is None else cost.think_p50_ns / 10**6
        if x is None and cost.state != "unpaired":
            if has_think("agent.session", params):
                continue
            x = 0.0
        shape = {k: v for k, v in c.params.items() if k not in blank}
        key = json.dumps([c.version, shape], sort_keys=True, default=str)
        point = _ThinkPoint(c.row.cell, x, think_words("agent.session", params))
        found.setdefault((c.row.target_label, key, c.row.phase), []).append(
            (point, params["agents_per_rank"])
        )
    rows = []
    for (system, _, phase), points in sorted(found.items()):
        if len({p.label for p, _ in points}) < 2:
            continue
        points.sort(key=lambda pl: (pl[0].x or 0, pl[0].label, pl[1], pl[0].cell))
        rows.append(_ThinkRow(phase, system, [p for p, _ in points]))
    return rows


def _think_clash(
    marked: Sequence[tuple[Cell, str]], k: str, free: Sequence[str]
) -> list[tuple[str, ...] | None]:
    """Return, for each cell of `marked`, each with its think label, its group,
    the cells of its system at its label alike in every param that varies over
    them outside `free`, as its system, its label, and `<param> <value>` of
    each such param, when two cells of the group differ in `k`, as a rerun at
    another `duration_s` or `iterations` does, else None. Raises nothing."""
    same = [p for p in _varying([c for c, _ in marked]) if p not in free]
    groups = [
        (c.row.target_label, label, *(f"{p} {_held_text(c, p)}" for p in same))
        for c, label in marked
    ]
    seen: dict[tuple[str, ...], set[str]] = {}
    for g, (c, _) in zip(groups, marked):
        seen.setdefault(g, set()).add(_held_text(c, k))
    return [g if len(seen[g]) > 1 else None for g in groups]


def _moves_with(cells: Sequence[Cell], k: str, level: str) -> bool:
    """Return True when `k` takes one value among `cells` at each value of
    `level`, so `k` moves with `level` and holding it would empty every other
    level. Raises nothing."""
    return all(
        len({_held_text(c, k) for c in cells if _held_text(c, level) == lv}) == 1
        for lv in {_held_text(c, level) for c in cells}
    )


def per_system(cells: Sequence[Cell], k: str) -> bool:
    """Return True when `k` is a held param that takes one value in each
    system's cells of `cells`, as `iterations` does when a plan sizes each
    target's run to its speed. It then moves with the system: holding it would
    leave one system per value, so it stays free, and two systems whose cells
    differ in it name it as a confound. Raises nothing."""
    return ROLES.get(k) == "held" and all(
        len({_held_text(c, k) for c in cells if c.row.target_label == s}) == 1
        for s in {c.row.target_label for c in cells}
    )


def per_place(cells: Sequence[Cell], k: str) -> bool:
    """Return True when `k` is a held param that takes one value at each of two
    or more placements of `cells`, as `agents_per_rank` does when a plan runs 1
    agent a rank at 1r·1n and 16 at 2r·2n. It then moves with the placement:
    holding it would leave one placement per value, so a row chart at another
    placement would show no row beside the Overview's cell there. It stays
    free. Raises nothing."""
    places = {place_of(c) for c in cells}
    return (
        ROLES.get(k) == "held"
        and len(places) > 1
        and all(
            len({_held_text(c, k) for c in cells if place_of(c) == p}) == 1
            for p in places
        )
    )


def pick_cells(here: Sequence[Cell]) -> dict[str, Cell]:
    """Return each system's cell of `here`, the cells of one placement, as every
    view of them picks it: the values of the varying params, but those that move
    with the system (`per_system`), that the most systems share, then the first
    in `here` order, and for a system without a cell at those values, its own
    cell that matches them in the most params, then the first. So every system
    that has a cell here keeps one, and two picked cells that differ in a param,
    such as `iterations` when a plan sizes each run to its target's speed, ran
    different work, which `moved` names. Raises nothing."""
    keys = [k for k in _varying(here) if not per_system(here, k)]
    sigs: dict[tuple[str, ...], dict[str, Cell]] = {}
    for c in here:
        sig = tuple(_held_text(c, k) for k in keys)
        sigs.setdefault(sig, {}).setdefault(c.row.target_label, c)
    if not sigs:
        return {}
    best = max(sigs, key=lambda sig: len(sigs[sig]))
    out = dict(sigs[best])
    for c in sorted(
        here,
        key=lambda c: -sum(_held_text(c, k) == v for k, v in zip(keys, best)),
    ):
        out.setdefault(c.row.target_label, c)
    return out


def moved(a: Cell, b: Cell) -> list[str]:
    """Return the params whose values differ between cells `a` and `b`, two
    systems' `pick_cells` at one placement, sorted: the work the two ran
    differs in them, so no ratio of their values compares the storage alone.
    Raises nothing."""
    return sorted(
        k for k in {*a.params, *b.params} if _held_text(a, k) != _held_text(b, k)
    )


def rides(cells: Sequence[Cell], k: str) -> bool:
    """Return True when held param `k` moves with the system (`per_system`) or
    with the placement (`per_place`) over `cells`, so no chart, scoreboard, or
    selection picks a value of it. Raises nothing."""
    return per_system(cells, k) or per_place(cells, k)


def per_system_notes(cells: Sequence[Cell]) -> list[str]:
    """Return a footnote for each varying param of `cells` that `rides` holds
    free, naming each system's value, such as `iterations differs by system: fs
    7000, local 60000`, or each placement's, such as `agents_per_rank differs
    by placement: 1r·1n 1, 2r·2n 16`. Raises nothing."""
    notes = []
    for k in _varying(cells):
        if per_system(cells, k):
            each = {c.row.target_label: _held_text(c, k) for c in cells}
            values = ", ".join(f"{s} {v}" for s, v in sorted(each.items()))
            notes.append(f"{k} differs by system: {values}")
        elif per_place(cells, k):
            at = {place_of(c): _held_text(c, k) for c in cells}
            values = ", ".join(f"{p} {at[p]}" for p in sorted(at, key=_place_sort))
            notes.append(f"{k} differs by placement: {values}")
    return notes


def _hold(benchmark: str, cells: Sequence[Cell], free: Sequence[str]) -> list[Cell]:
    """Return the cells at one value of each param that varies outside `free`: the
    `HEADLINE` held value when a cell has it, else the value that the most
    systems have, then the first in sort order. A param that takes one value at
    each level of `free[0]` moves with that level, as `journal` moves with
    `share` in `swarm.sqlite`, so it stays free, and so does one that moves with
    the system or the placement (`rides`)."""
    held = HEADLINE[benchmark].held if benchmark in HEADLINE else {}
    out = list(cells)
    for k in _varying(cells):
        if k in free or rides(cells, k):
            continue
        if free and _moves_with(out, k, free[0]):
            continue
        here = sorted({_held_text(c, k) for c in out})
        if len(here) < 2:
            continue
        want = held.get(k)
        if want not in here:
            want = max(
                here,
                key=lambda v: len(
                    {c.row.target_label for c in out if _held_text(c, k) == v}
                ),
            )
        out = [c for c in out if _held_text(c, k) == want]
    return out


def _variants(
    benchmark: str, cells: Sequence[Cell], free: Sequence[str]
) -> tuple[list[Held], list[list[Cell]]]:
    """Return the params that `_hold` fixes over `cells`, each with its values and
    the held one as default, and the cells at each combination of their values,
    the `_hold` cells first, so a row chart has rows for every held value the
    page can select. A `MOVES_WITH` param that takes one value at each value of
    a fixed param it moves with is left to that param."""
    default = _hold(benchmark, cells, free)
    if not default:
        return [], []
    keys = [
        k
        for k in _varying(cells)
        if k not in free and len({_held_text(c, k) for c in default}) == 1
    ]
    keys = [k for k in keys if not any(_follows(cells, k, x) for x in keys)]
    groups: dict[tuple[str, ...], list[Cell]] = {
        tuple(_held_text(default[0], k) for k in keys): []
    }
    for c in cells:
        groups.setdefault(tuple(_held_text(c, k) for k in keys), []).append(c)
    held = [
        Held(param=k, values=_held_values(cells, k), default=_held_text(default[0], k))
        for k in keys
    ]
    return held, list(groups.values())


def _ordered(cells: Sequence[Cell], param: str) -> list[str]:
    """Return the values of `param` over `cells`, numbers by size, then text."""
    found: dict[str, Any] = {_held_text(c, param): c.params.get(param) for c in cells}
    return sorted(found, key=lambda t: _sort_key(found[t]))


def _place_key(c: Cell) -> tuple[int, int]:
    return (c.row.world_size, c.row.num_nodes)


def _place_sort(place: str) -> tuple[int, int]:
    ranks, nodes = place.rstrip("n").split("r·")
    return (int(ranks), int(nodes))


def _footnote_param_word(param: str) -> str:
    """Name a param in a footnote, spelling out an implicit time unit."""
    word = param_word(param)
    if param not in PARAM_WORDS and param.endswith(("_ms", "_s")):
        return f"{word} ({param.rsplit('_', 1)[-1]})"
    return word


def _req_name(req: ChartReq) -> str:
    """Return how a footnote names an omitted chart, such as `dir fsync pair`."""
    if req.form == "time":
        return f"{req.metric} over time"
    return (
        f"{_footnote_param_word(req.x)} {req.form}"
        if req.x and req.form in ("pair", "group")
        else req.form
    )


Outcome = Literal["hazards", "rename race", "witness", "ops per repeat"]
"""A kind of note the Dossier prints under a cell's numbers, an outcome of the
cell or the ops per repeat of a synchronized cell."""


def _nfs_calls(c: CellRow) -> Aggregate | _NfsCallsMissing:
    if mount_class(c.fs_type) != "nfs":
        return "not NFS"
    return c.md_calls_per_op or "not recorded"


class NumberRow(_View):
    """One row of a Dossier's numbers table, one cell of the part: its system, its
    `pin_key`, placement, the values of its categorical params that vary, the
    headline metric's median, min, and max, the p50, p90, and p99, None under their
    floor, the fewest ops of a repeat, the repeats, the median `wall_ns`, the
    caveats, the total agents of a multi-agent cell, the `floor_text` of a cell
    whose headline percentile is under its floor, the median max latency, which
    a max line or a ladder's max rung draws, and the text of each
    `Outcome` note beneath the row, followed by `attempt_notes` linking each
    affected job on the cell's target to Evidence. `nfs_calls` is the cell's
    `md_calls_per_op`, `not NFS` off NFS, or `not recorded` when its records
    hold no NFS metadata counters. It is None unless the catalog entry sets
    `nfs_calls`."""

    system: str
    pin: str
    place: str
    params: dict[str, str]
    median: float | None
    min: float | None
    max: float | None
    p50: float | None
    p90: float | None
    p99: float | None
    latency_open_from_ns: int | None = None
    ops: int
    repeats: int
    wall: float | None
    caveats: list[str]
    agents: int | None
    floor: str | None
    peak: float | None
    outcomes: dict[Outcome, str]
    nfs_calls: Aggregate | _NfsCallsMissing | None
    attempt_notes: list[AttemptNote] = Field(default_factory=list)


def headline_metric(head: Headline, c: Cell) -> ChartMetric:
    """Return the metric `head` reads at cell `c`: the cell's own rate metric when
    `head` names `rate_metric`, and its `cell_metric` for a difference from node-local,
    which no cell holds, so the cards, the rail's dots, and the default placement
    read an `agent.session` cell by its own latency max and an `agent.tools`
    cell by its turn p50. It returns the op rate in place of a bytes rate for a
    cell that moved no bytes (`read_as` in `common.py`). Raises nothing."""
    if head.metric == "rate_metric":
        return c.row.rate_metric
    return read_as(
        head.cell_metric if head.metric == "cost_p50_ns" else head.metric, [c.row]
    )


def floor_text(benchmark: str, c: Cell) -> str | None:
    """Return why cell `c` has no `HEADLINE` value although it exists: its
    percentile under the floor, the fewest ops of a repeat, and the max beside
    it, such as `p99 n/a · 8 ops · max 3.1 ms`, or None when the headline is
    not a floored percentile of `c`. A per-repeat delay without a value reads
    as `censored` words it, else as the polls a repeat needs, such as `p99 n/a
    · needs 100 polls a repeat`, or `delay not recorded` for records without
    their readers' poll docs. Raises nothing."""
    metric = headline_metric(HEADLINE[benchmark], c)
    if (stat := _DELAY_STAT.get(metric)) is not None:
        return (
            delay_gap(benchmark, c.row, c.params, stat)
            if c.row.polls
            else "delay not recorded"
        )
    if not _floored(metric, c):
        return None
    words = [f"{metric.split('_')[1]} n/a", _count(min(c.ops, default=0), "op")]
    if c.row.latency_max_ns is not None:
        words.append(f"max {dur(c.row.latency_max_ns.median)}")
    return " · ".join(words)


def headline_unit(benchmark: str, cells: Sequence[Cell]) -> str:
    """Return the record unit of `benchmark`'s headline metric in the first of
    `cells`, a card's cells of every system: `ns`, `B/s`, or the op rate unit,
    as the records of every one of `cells` name their op."""
    c = cells[0]
    metric = headline_metric(HEADLINE[benchmark], c)
    return metric_unit(metric, op_unit(benchmark, c.row.phase, meaning_of(cells)))


def numbers_table(
    benchmark: str,
    cells: Sequence[Cell],
    semantics: Sequence[SemanticsRow],
    hazards: Sequence[HazardRow],
    charts: Sequence[Drawn],
) -> list[NumberRow]:
    """Return the numbers table of a part, one row per cell, with the values of
    its categorical and numeric-x params that vary, its headline metric as the
    `HEADLINE` row names it, and each percentile under its floor None. A cell's
    `witness` is the example of the `_witness` of the rows of `semantics` of its
    records, superseded and failed attempts included as the check matrix counts
    them, after the property it names. Its `rename race` is its `race_text`
    where the card plots no lookup counts for the cell.
    Its `hazards` joins each recorded hazard's text in order with ` · `, after
    `ⓘ ` when some repeat counts an outcome, omitting fields plotted by the
    card for the cell. Append hazards include each node's loss. A synchronized
    cell of one or more ranks whose fewest ops of a repeat are a whole multiple
    of its ranks gets an `ops per repeat` note that splits them into ranks ×
    events, such as `7,200 = 2,400 ranks × 3 events`. Raises
    nothing."""
    by_cell: dict[str, list[SemanticsRow]] = {}
    for s in semantics:
        by_cell.setdefault(s.cell, []).append(s)
    plotted: dict[tuple[str, str | None], set[str]] = {}
    for d in charts:
        if not isinstance(d.spec, ChartSpec):
            continue
        recorded = RECORDED_SCALES.get(d.spec.y.metric)
        if recorded is None:
            continue
        fields = dict(recorded.fields)
        for series in d.spec.series:
            field = fields.get(series.lane.rsplit(" · ", 1)[-1], fields.get(""))
            if field is not None:
                for point in series.points:
                    plotted.setdefault((point.pin, recorded.hazard), set()).add(field)
    hazard_rows: dict[tuple[str, str], list[HazardRow]] = {}
    for h in hazards:
        if h.worst is not None:
            hazard_rows.setdefault((h.cell, h.phase), []).append(h)
    varying = {
        k
        for k in {k for c in cells for k in c.params}
        if ROLES.get(k) in ("categorical", "numeric-x")
        and len({_held_text(c, k) for c in cells}) > 1
    }
    out = []
    for c in cells:
        v = _value(benchmark, headline_metric(HEADLINE[benchmark], c), c)
        p50, p90, p99 = (
            None
            if _floored(m, c) or getattr(c.row, m) is None
            else getattr(c.row, m).median
            for m in ("latency_p50_ns", "latency_p90_ns", "latency_p99_ns")
        )
        outcomes: dict[Outcome, str] = {}
        pin = pin_key(c.row)
        texts = []
        for h in hazard_rows.get((c.row.cell, c.row.phase), []):
            if words := h.unplotted_text(plotted.get((pin, h.kind), ())):
                mark = f"{CHECK_GLYPHS['info']} " if h.affected_repeats else ""
                texts.append(mark + words)
        if texts:
            outcomes["hazards"] = " · ".join(texts)
        race_fields = plotted.get((pin, None), set())
        covered = "replace_missing" in race_fields and (
            not c.row.replace_estale or "replace_estale" in race_fields
        )
        if not covered and (race := race_text(c.row)) is not None:
            outcomes["rename race"] = race
        if (w := _witness(by_cell.get(c.row.cell, []))) is not None:
            outcomes["witness"] = f"{w.property}: {w.example}"
        ops = min(c.ops, default=0)
        ranks = c.row.world_size
        if meaning_of([c]).synchronized and ranks > 0 and ops % ranks == 0:
            events = ops // ranks
            outcomes["ops per repeat"] = (
                f"{ops:,} = {_count(f'{ranks:,}', 'rank')} × "
                f"{_count(f'{events:,}', 'event')}"
            )
        out.append(
            NumberRow(
                system=c.row.target_label,
                pin=pin,
                place=place_of(c),
                params={k: _held_text(c, k) for k in sorted(varying)},
                median=None if v is None else v[0],
                min=None if v is None else v[1],
                max=None if v is None else v[2],
                p50=p50,
                p90=p90,
                p99=p99,
                latency_open_from_ns=c.row.latency_open_from_ns,
                ops=ops,
                repeats=c.row.repeats,
                wall=None if c.row.wall_ns is None else c.row.wall_ns.median,
                caveats=_point(c, None, (0.0, 0.0, 0.0)).caveats,
                agents=c.row.agents,
                floor=None if v is not None else floor_text(benchmark, c),
                peak=None
                if c.row.latency_max_ns is None
                else c.row.latency_max_ns.median,
                outcomes=outcomes,
                nfs_calls=_nfs_calls(c.row) if CATALOG[benchmark].nfs_calls else None,
                attempt_notes=list(c.attempt_notes),
            )
        )
    return out


class DrawerAxis(_View):
    """The x axis of a compare drawer chart: latency in ns on a log10 axis, or
    seconds since the phase's start, and its title, which names a time chart's
    bucket width."""

    param: Literal["latency_ns", "elapsed_s"]
    title: str


class DrawerSpec(_View):
    """One chart of the compare drawer for one pinned cell. `cdf` points are each
    histogram bucket's top latency in ns and the count of ops up to it, `time`
    points are the end of each interval in seconds and its rate or latency, None
    where the record left the interval's latency null, and `scatter` points are
    an op's start offset in seconds and its latency in ns. `unit` is the y unit,
    and `caption` is printed under the chart. For a `cdf`, `open_floor_ns` is the
    last step's floor in ns when its bucket is open, else None."""

    type: Literal["cdf", "time", "scatter"]
    title: str
    x: DrawerAxis
    unit: str
    points: list[tuple[float, float | None]]
    caption: str
    open_floor_ns: int | None = None


_SINCE_START = "seconds since phase start"


def time_allowed(benchmark: str) -> bool:
    """Whether the drawer draws rate and latency over time for `benchmark`: not
    for `checkpoint.*` and `workflow.*`. The rule is per benchmark, so the
    drawer says TIME is disabled, never that an op outlasts a bucket. The job
    page's Over time follows it for `checkpoint.*` (`job_page._over_time`).
    Raises nothing."""
    return not benchmark.startswith(("checkpoint.", "workflow."))


def width_text(width_ns: int) -> str:
    """Return a bucket width as a title names it, such as `100 ms` or `1.5 s`.
    Raises nothing."""
    return (
        f"{width_ns / 10**9:g} s" if width_ns >= 10**9 else f"{width_ns / 10**6:g} ms"
    )


def cdf_spec(
    cdf: Sequence[tuple[int, int]], cohort: str, *, open_floor_ns: int | None = None
) -> DrawerSpec:
    """Return the latency CDF of `cdf`, `[top, count up to it]` pairs, titled with
    `cohort`, such as `median repeat` or `pooled 3 repeats`. Raises nothing."""
    return DrawerSpec(
        type="cdf",
        title=f"Latency CDF · {cohort}",
        x=DrawerAxis(param="latency_ns", title="latency (log10)"),
        unit=metric_unit("ops"),
        points=[(top, n) for top, n in cdf],
        caption="",
        open_floor_ns=open_floor_ns,
    )


def rate_time_spec(
    elapsed_s: Sequence[float],
    rates: Sequence[float],
    width_ns: int,
    unit: str,
    title: str = "Rate over time",
    caption: str = "",
) -> DrawerSpec:
    """Return the rate over time of one repeat, titled `title`: `rates` in `unit`
    at the ends `elapsed_s` of intervals `width_ns` wide, with `caption` under
    the chart. Raises nothing."""
    return DrawerSpec(
        type="time",
        title=title,
        x=DrawerAxis(
            param="elapsed_s", title=f"{_SINCE_START} ({width_text(width_ns)} buckets)"
        ),
        unit=unit,
        points=list(zip(elapsed_s, rates, strict=True)),
        caption=caption,
    )


def latency_time_spec(
    elapsed_s: Sequence[float],
    latency_ns: Sequence[int | None],
    width_ns: int,
    stat: Literal["p50", "p99"],
    merged: int,
) -> DrawerSpec:
    """Return latency `stat` over time of one repeat at the ends `elapsed_s` of
    intervals `width_ns` wide, None where the record left an interval's value null.
    When each point merges `merged` recorded intervals, it is the largest of their
    values, and the caption says so. Raises nothing."""
    caption = (
        f"Each point is the largest of {merged} recorded intervals."
        if merged > 1
        else ""
    )
    return DrawerSpec(
        type="time",
        title=f"Latency {stat} over time · linear from 0",
        x=DrawerAxis(
            param="elapsed_s", title=f"{_SINCE_START} ({width_text(width_ns)} buckets)"
        ),
        unit=metric_unit("latency"),
        points=list(zip(elapsed_s, latency_ns, strict=True)),
        caption=caption,
    )


def slow_ops_spec(points: Sequence[tuple[float, int]]) -> DrawerSpec:
    """Return the recorded slow operations of one repeat: each op's start offset
    from the phase's `started_at` in seconds and its `latency_ns`. Raises nothing."""
    return DrawerSpec(
        type="scatter",
        title="Recorded slow operations",
        x=DrawerAxis(param="elapsed_s", title=_SINCE_START),
        unit=metric_unit("latency"),
        points=list(points),
        caption="The slowest ops the record kept, not every request.",
    )
