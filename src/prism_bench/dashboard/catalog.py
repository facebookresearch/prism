# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The reviewed benchmark registry of the graphs page: each benchmark's headline
metric, the metrics its charts may plot, its family on the rail, and its graph
catalog entry. `chart_rules`, `overview`, `graphs_page`, and `common.headline`
read them, and none is inferred from the records."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal, NamedTuple

from prism_bench.scenarios.agent import AGENT_STEP_MODEL
from prism_bench.summary import NOT_SET

ChartMetric = Literal[
    "throughput_bps",
    "throughput_per_node",
    "ops_per_s",
    "latency_p50_ns",
    "latency_p90_ns",
    "latency_p99_ns",
    "latency_max_ns",
    "onset_p50_ns",
    "delay_repeat_p50_ns",
    "delay_repeat_p99_ns",
    "delay_repeat_max_ns",
    "rank_rate_slowest",
    "rank_rate_p10",
    "rank_rate_fastest",
]
"""A metric a chart plots: a `cells` column, or `throughput_per_node`, which
`chart_rules` derives from `throughput_bps` and `num_nodes`. A `delay_repeat_*`
column is the median over repeats of a poll benchmark's per-repeat delay."""

RankSpreadStat = Literal["slowest rank", "10th percentile rank", "fastest rank"]
"""The three statistics of the rank spread chart, named as its legend names them."""

RANK_SPREAD_METRICS: dict[RankSpreadStat, ChartMetric] = {
    "slowest rank": "rank_rate_slowest",
    "10th percentile rank": "rank_rate_p10",
    "fastest rank": "rank_rate_fastest",
}
"""The metric of each rank spread statistic, in legend order."""


class MetricDef(NamedTuple):
    """The dimension of a plotted value and which direction favors it."""

    dimension: Literal[
        "ns",
        "B/s",
        "op_rate",
        "op_count",
        "×",
        "ratio",
        "%",
        "scans",
        "scans/s",
        "RPCs/op",
        "share",
        "index",
        "records",
    ]
    direction: Literal["higher", "lower", "none"]


METRIC_DEFS: dict[str, MetricDef] = {
    "append_lost_share": MetricDef("share", "lower"),
    "append_chunk_counts": MetricDef("records", "lower"),
    "replace_lookup_share": MetricDef("share", "lower"),
    "first_try_stale_share": MetricDef("share", "lower"),
    "lock_wait_hold": MetricDef("ns", "lower"),
    "lock_starved_share": MetricDef("share", "lower"),
    "lock_jain_fairness": MetricDef("index", "higher"),
    "throughput_bps": MetricDef("B/s", "higher"),
    "throughput_per_node": MetricDef("B/s", "higher"),
    "throughput_steady_bps": MetricDef("B/s", "higher"),
    "rate_per_interval_p1": MetricDef("B/s", "higher"),
    "rate_per_interval_p10": MetricDef("B/s", "higher"),
    "rate_per_interval_p50": MetricDef("B/s", "higher"),
    "rate_per_interval_p90": MetricDef("B/s", "higher"),
    "rate_per_interval_p99": MetricDef("B/s", "higher"),
    "ops_per_s": MetricDef("op_rate", "higher"),
    "ops_per_s_per_node": MetricDef("op_rate", "higher"),
    "ops_steady_per_s": MetricDef("op_rate", "higher"),
    "ops_per_interval_p1": MetricDef("op_rate", "higher"),
    "ops_per_interval_p10": MetricDef("op_rate", "higher"),
    "ops_per_interval_p50": MetricDef("op_rate", "higher"),
    "ops_per_interval_p90": MetricDef("op_rate", "higher"),
    "ops_per_interval_p99": MetricDef("op_rate", "higher"),
    "latency": MetricDef("ns", "lower"),
    "latency_with_max": MetricDef("ns", "lower"),
    "latency_p50_ns": MetricDef("ns", "lower"),
    "latency_p90_ns": MetricDef("ns", "lower"),
    "latency_p99_ns": MetricDef("ns", "lower"),
    "latency_p999_ns": MetricDef("ns", "lower"),
    "latency_max_ns": MetricDef("ns", "lower"),
    "onset_p50_ns": MetricDef("ns", "lower"),
    "first_op": MetricDef("ns", "lower"),
    "delay": MetricDef("ns", "lower"),
    "delay_repeat_p50_ns": MetricDef("ns", "lower"),
    "delay_repeat_p99_ns": MetricDef("ns", "lower"),
    "delay_repeat_max_ns": MetricDef("ns", "lower"),
    "delay_cdf": MetricDef("ns", "lower"),
    "duration_ns": MetricDef("ns", "lower"),
    "scans.response": MetricDef("ns", "lower"),
    "response": MetricDef("ns", "lower"),
    "per_entry": MetricDef("ns", "lower"),
    "step_part_ms": MetricDef("ns", "lower"),
    "class_latency": MetricDef("ns", "lower"),
    "cost_p50_ns": MetricDef("ns", "lower"),
    "cost_p99_ns": MetricDef("ns", "lower"),
    "cost": MetricDef("ns", "lower"),
    "efficiency": MetricDef("×", "higher"),
    "slowest_ratio": MetricDef("×", "higher"),
    "ratio": MetricDef("×", "none"),
    **{
        m: MetricDef("ratio", "none")
        for m in ("rank_spread", *RANK_SPREAD_METRICS.values())
    },
    "cpu": MetricDef("%", "none"),
    "node_cpu_busy_pct": MetricDef("%", "none"),
    "agent_cpu_pct": MetricDef("%", "none"),
    "cpu_pressure_pct": MetricDef("%", "lower"),
    "mix": MetricDef("%", "none"),
    "ops": MetricDef("op_count", "none"),
    "scans": MetricDef("scans", "none"),
    "scans_per_s": MetricDef("scans/s", "higher"),
    "wire_per_op": MetricDef("RPCs/op", "lower"),
}


def metric_unit(metric: str, op_rate: str = "ops/s", op_count: str = "ops") -> str:
    """Return the plotted unit of `metric`, using `op_rate` or `op_count` for ops.
    Raise `KeyError` for an unknown metric."""
    dimension = METRIC_DEFS[metric].dimension
    if dimension == "op_rate":
        return op_rate
    if dimension == "op_count":
        return op_count
    return dimension


class Headline(NamedTuple):
    """The numbers a benchmark is read by. `metric` is the one the graphs page
    ranks, a `ChartMetric`, `rate_metric` for the cell's own judged rate, as a
    fio section has, or `cost_p50_ns` for the p50 difference from node-local of
    a shared cell's `agent_cost` row, read at an agents-per-node level beside the
    node-local cells as controls. `ranks_systems` is False for a control or a
    latency that times the client, so no claim, fill, or pair phrase ranks the
    systems by it. `held` names the params or phase at which the number is read.
    `checks` says whether the benchmark records POSIX checks. `answers` maps
    each phase whose answer,
    scaling table, and side-by-side row lead with another metric than its judged
    rate to that metric, or to None where nothing leads, and `common.headline`
    reads it; a key that ends in `-` maps every phase that starts with it.
    `ranked` is False for a control, which the scoreboard leaves out. `why`
    says, where an answer at the `held` values leads with another metric than `metric`,
    what each reads, so a reader sees why the two can rank systems apart; the scoreboard
    label's tooltip gives it, and so do the card and the run page note
    of each phase that `why_for` names. `cell_metric` is what the
    cards, the rail's dots, and the default placement read a cell by
    under a difference from node-local, which no cell holds. `otherwise` names the
    phases the scoreboard, the rail, and the Dossier read when no cell of the
    benchmark is of the `held` phase, in the order they lead, each phase a variant
    read by `cell_metric` as a plain cell, never as a difference from node-local."""

    metric: ChartMetric | Literal["rate_metric", "cost_p50_ns"]
    held: dict[str, str]
    checks: bool
    answers: Mapping[str, str | None]
    ranked: bool = True
    why: str = ""
    cell_metric: ChartMetric = "latency_max_ns"
    otherwise: tuple[str, ...] = ()
    ranks_systems: bool = True

    def answer_key(self, phase: str) -> str | None:
        """Return the key of `answers` that maps `phase`: the phase itself, else
        a key ending in `-` that it starts with, else None."""
        if phase in self.answers:
            return phase
        prefixes = (k for k in self.answers if k.endswith("-"))
        return next((k for k in prefixes if phase.startswith(k)), None)

    def why_for(self, phase: str) -> str:
        """Return `why` where a view of phase `phase` gives it: the row's held
        `phase`, or any phase when the row holds none, else the empty string.
        Raises nothing."""
        held = self.held.get("phase")
        if held is None or phase == held:
            return self.why
        return ""


_CPU = {"device": "cpu"}
_CREATE = {"fsync_dir": "false", "layout": "shared"}
_RATE: Mapping[str, str | None] = {}
_P50 = "latency_p50_ns"

HEADLINE: dict[str, Headline] = {
    "checkpoint.dcp_save": Headline(
        "latency_p50_ns",
        _CPU,
        False,
        _RATE,
        why="Answers and side-by-side rows read the save throughput; the scoreboard "
        "ranks the p50, the median save. With two or more saves per rank, the p50 "
        "leaves out the first save when it is the slowest.",
    ),
    "checkpoint.dcp_load": Headline(
        "latency_max_ns",
        _CPU,
        False,
        _RATE,
        why="Answers and side-by-side rows read the load throughput; the scoreboard "
        "ranks the max, the slowest load of any rank and event.",
    ),
    "checkpoint.dcp_load_full": Headline(
        "throughput_per_node",
        _CPU,
        False,
        _RATE,
        why="Answers and side-by-side rows read the load throughput, which counts "
        "the checkpoint once per node; the scoreboard ranks the throughput per "
        "node, which compares with data.read on large files at the same node count.",
    ),
    "checkpoint.torch_save": Headline(
        "latency_max_ns",
        {"writer": "all_ranks", **_CPU},
        False,
        {"save": _P50},
        why="Answers and side-by-side rows read the p50, the typical save; the "
        "scoreboard ranks the max, the slowest whole save, commit included, since "
        "a checkpoint lasts until its last save ends.",
    ),
    "checkpoint.torch_load": Headline(
        "latency_max_ns",
        {"writer": "rank0", **_CPU},
        False,
        {"load": _P50},
        why="Answers and side-by-side rows read the p50, the typical load; the "
        "scoreboard ranks the max, the slowest load, since it gates a job restart.",
    ),
    "data.read": Headline(
        "throughput_bps",
        {
            "file_size": "64 MiB",
            "io_mode": "direct",
            "read_fraction": "1.0",
            "access": "sequential",
        },
        False,
        _RATE,
    ),
    "data.write": Headline(
        "throughput_bps",
        {"file_size": "64 MiB", "io_mode": "direct"},
        False,
        _RATE,
    ),
    "fio.job": Headline("rate_metric", {}, False, _RATE),
    "metadata.create": Headline("ops_per_s", _CREATE, False, _RATE),
    "metadata.delete": Headline("ops_per_s", _CREATE, False, _RATE),
    "metadata.mkdir": Headline("ops_per_s", _CREATE, False, _RATE),
    "metadata.mkdir_tree": Headline("ops_per_s", _CREATE, False, _RATE),
    "metadata.rename": Headline("ops_per_s", _CREATE, False, _RATE),
    "metadata.list": Headline("ops_per_s", {"scan_rate": NOT_SET}, False, _RATE),
    "metadata.stat": Headline(
        "ops_per_s",
        {"scan_rate": NOT_SET, "names": "existing", "revisit_s": NOT_SET},
        False,
        {"stat-": _P50},
    ),
    "coord.append": Headline(
        "latency_p99_ns", {}, True, {"append": None}, ranks_systems=False
    ),
    "coord.claim": Headline(
        "latency_p99_ns",
        {},
        True,
        _RATE,
        why="Answers and side-by-side rows read the claim rate; the scoreboard ranks "
        "the p99, which at least 99% of winning renames are at or below, since a "
        "slow p99 sets how fast workers can pick up tasks.",
    ),
    "coord.lock": Headline(
        "latency_p99_ns",
        {"lock_kind": "fcntl"},
        True,
        _RATE,
        why="Answers and side-by-side rows read the update rate; the scoreboard ranks "
        "the p99, which at least 99% of locked updates are at or below, since a p99 "
        "far above the p50 means some updates took far longer than the typical one.",
    ),
    "coord.pingpong": Headline(
        "latency_p99_ns",
        {},
        True,
        _RATE,
        why="Answers and side-by-side rows read the hand-off rate; the scoreboard "
        "ranks the p99, which at least 99% of hand-offs are at or below, since a "
        "p99 far above the p50 means some hand-offs took far longer than the typical "
        "one.",
    ),
    "coord.replace": Headline(
        "latency_p99_ns",
        {},
        True,
        {"replace": _P50},
        why="Answers and side-by-side rows read the p50, the typical fresh read; "
        "the scoreboard ranks the p99, which at least 99% of reads are at or "
        "below, since a slow read delays when a reader sees the new version.",
    ),
    "coord.visibility": Headline(
        "latency_p50_ns", {"poll": "open"}, True, {"visibility": _P50}
    ),
    "agent.session": Headline(
        "cost_p50_ns",
        {"phase": "steady", "share": "private"},
        True,
        _RATE,
        why="The scoreboard ranks the p50 difference from node-local at one "
        "agents-per-node level, the shared step p50 minus the node-local "
        "control's, which names no cause; answers read each phase's step rate.",
    ),
    # A herd run times each tool class in an `op-<class>` phase and runs no
    # `steady` turns, so its scoreboard row reads each class's call p50, led by
    # the first class present in the scenario's own order.
    "agent.tools": Headline(
        "cost_p50_ns",
        {"phase": "steady"},
        False,
        {"steady": _P50},
        why="Answers and side-by-side rows read the turn p50; the scoreboard ranks "
        "the p50 difference from node-local at one agents-per-node level, the "
        "shared turn p50 minus the node-local control's, which names no cause.",
        cell_metric="latency_p50_ns",
        otherwise=(
            "op-view",
            "op-search",
            "op-find",
            "op-list",
            "op-run",
            "op-test",
            "op-git",
            "op-edit",
        ),
    ),
    "swarm.board": Headline(
        "latency_p50_ns",
        {"phase": "visibility", "check": "size", "publish": "replace", "quiet_ms": "0"},
        True,
        {"visibility": _P50, "race": None, "race-publish": _P50, "append": _P50},
    ),
    "swarm.publish": Headline(
        "latency_p99_ns",
        {"phase": "publish"},
        True,
        {"publish": _P50, "reap": _P50},
        why="Answers and side-by-side rows read the p50, the typical publish; the "
        "scoreboard ranks the p99, which at least 99% of publishes are at or below, "
        "since an evaluator waits for each publisher's receipt.",
    ),
    "swarm.eventlog": Headline(
        "latency_p50_ns",
        {"phase": "append"},
        True,
        {
            phase: _P50
            for phase in ("append", "sync", "seal", "poll", "query", "tail", "compact")
        },
    ),
    "swarm.state": Headline(
        "latency_p99_ns",
        {},
        True,
        _RATE,
        why="Answers and side-by-side rows read the rate of update attempts that met "
        "no storage error; the scoreboard ranks the p99, which at least 99% of those "
        "attempts, lock and retries included, are at or below.",
    ),
    "swarm.sqlite": Headline(
        "latency_p99_ns",
        {"share": "private", "journal": "wal"},
        True,
        _RATE,
        why="Answers and side-by-side rows read the commit rate; the scoreboard ranks "
        "the p99, which at least 99% of commits, lock waits and retries included, "
        "are at or below.",
    ),
    "swarm.checkout": Headline(
        "latency_p50_ns",
        {"phase": "fork"},
        True,
        _RATE,
        why="Answers and side-by-side rows read the rate of worktree add attempts; "
        "the scoreboard ranks the p50, the typical add attempt, which includes the "
        "wait for the lock and so grows with the number of experimenters.",
    ),
    "workflow.conda": Headline(
        "latency_max_ns",
        {"phase": "install", "pkgs_dir": "target"},
        False,
        _RATE,
        why="Answers and side-by-side rows read the install rate; the scoreboard "
        "ranks the max, the slowest rank's install.",
    ),
    "workflow.copy_tree": Headline(
        "latency_p50_ns", {"method": "copy"}, False, {"copy": _P50}
    ),
    "workflow.git_clone": Headline(
        "latency_p50_ns",
        {"mode": "clone"},
        False,
        {"clone": _P50, "worktree": _P50, "status": _P50},
    ),
    "workflow.python_import": Headline(
        "latency_p50_ns",
        {"env_profile": "none", "herd": "false"},
        False,
        {"import": _P50},
    ),
    "workflow.tar": Headline("latency_p50_ns", {}, False, {"tar": _P50}),
    "workflow.untar": Headline("latency_p50_ns", {}, False, {"untar": _P50}),
    "selftest.sleep": Headline(
        "latency_p50_ns",
        {"straggler_rank": NOT_SET},
        False,
        {"sleep": None},
        ranked=False,
        ranks_systems=False,
    ),
}
"""One reviewed `Headline` per `REGISTRY` name, with `_RATE` where every phase
leads its answers with its judged rate. An answer leads with the op latency p50
where the benchmark's page calls it the main number, or where the rate follows
the params: the turns of `agent.tools` with think gaps, every phase of
`swarm.eventlog` with paced writers or lockstep rounds, `race-publish` of
`swarm.board` with its writer cadence, and each `stat-<s>` phase of `metadata.stat`
with `revisit_s` with its schedule. It leads with
nothing for the
`race` phase of `swarm.board`, whose rate and latency follow its poll and flush
intervals, the `append` phase of `coord.append`, whose buffered write times the
client, and the `sleep` phase of `selftest.sleep`, a control."""

_ALL: frozenset[ChartMetric] = frozenset(
    {
        "throughput_bps",
        "ops_per_s",
        "latency_p50_ns",
        "latency_p90_ns",
        "latency_p99_ns",
        "latency_max_ns",
    }
)
_NO_BYTES = _ALL - {"throughput_bps"}
_NO_BYTES_PREFIXES = ("metadata.", "coord.")
_NO_BYTES_NAMES = frozenset(
    {
        "swarm.board",
        "swarm.state",
        "swarm.sqlite",
        "workflow.conda",
        "workflow.python_import",
        "selftest.sleep",
    }
)

WORKFLOW_CHECKPOINT_BENCHMARKS = frozenset(
    name for name in HEADLINE if name.startswith(("workflow.", "checkpoint."))
)

RANK_SPREAD_BENCHMARKS = WORKFLOW_CHECKPOINT_BENCHMARKS | frozenset(
    name
    for name in HEADLINE
    if name.startswith(("metadata.", "agent.", "swarm.", "coord."))
    or name in ("data.read", "data.write", "fio.job")
)
"""Benchmarks with stragglers and, where rank rates apply, rank spread."""

_EXTRA_METRICS: dict[str, tuple[ChartMetric, ...]] = {
    "coord.visibility": ("delay_repeat_p99_ns",),
    **{
        name: ("onset_p50_ns", "throughput_per_node")
        if name.startswith("checkpoint.")
        else ("onset_p50_ns",)
        for name in WORKFLOW_CHECKPOINT_BENCHMARKS - {"workflow.conda"}
    },
}

ALLOWED: dict[str, frozenset[ChartMetric]] = {
    name: (
        _NO_BYTES
        if name.startswith(_NO_BYTES_PREFIXES) or name in _NO_BYTES_NAMES
        else _ALL
    ).union(
        _EXTRA_METRICS.get(name, ()),
        RANK_SPREAD_METRICS.values() if name in RANK_SPREAD_BENCHMARKS else (),
    )
    for name in HEADLINE
}
"""The metrics each benchmark's axis charts may plot. A bytes rate is left out
where the op moves no file data the reader would compare, and only the
checkpoint cards chart the bytes per node. Only `coord.visibility` charts a
per-repeat delay, its p99, so its herd chart can draw it against the pollers
per rank. The delay ladder and the quiet pair draw the other per-repeat delays.
The metadata, data, agent, swarm, coordination, fio, workflow, and checkpoint
cards also plot working rank rates relative to their median where rank rates
apply. The workflow and checkpoint cards but `workflow.conda` plot the first-op p50."""

RAIL_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Metadata", ("metadata.",)),
    ("Data", ("data.",)),
    ("fio", ("fio.",)),
    ("Checkpoint", ("checkpoint.",)),
    ("Coord", ("coord.",)),
    ("Agent and swarm", ("agent.", "swarm.")),
    ("Workflow", ("workflow.",)),
    ("Controls", ("selftest.",)),
)
"""The families of the graphs page's rail and scoreboard, in order, with the name
prefixes each holds. Every `HEADLINE` name falls in one, and Controls, last, holds
the harness controls."""

FEATURED: tuple[str, ...] = (
    "data.read",
    "data.write",
    "fio.job",
    "metadata.create",
    "metadata.stat",
    "checkpoint.dcp_save",
    "coord.lock",
    "swarm.board",
    "agent.session",
    "agent.tools",
)
"""The benchmarks of the Benchmarks picker's `Featured benchmarks` option."""

Form = Literal[
    "scale",
    "size",
    "dots",
    "pair",
    "group",
    "ladder",
    "checks",
    "stragglers",
    "strip",
    "bullet",
    "time",
    "cdf",
    "cumulative",
    "outcome_share",
    "mounts",
    "controls",
    "agents",
    "parts",
    "counters",
    "leadmap",
    "classes",
    "mix",
]
"""A chart form of the graph catalog. `chart_rules.FORMS` names the forms the page
draws, and a chart of any other form is left out of its card."""

LadderStat = Literal["p50", "p90", "p99", "max"]
"""A mark of a ladder row: a latency percentile or the max."""

LineStat = LadderStat | RankSpreadStat | Literal["first op p50"]
LADDER_METRICS: dict[LadderStat, ChartMetric] = {
    "p50": "latency_p50_ns",
    "p90": "latency_p90_ns",
    "p99": "latency_p99_ns",
    "max": "latency_max_ns",
}


class ChartReq(NamedTuple):
    """One chart that a catalog entry asks for. `metric` is the plotted
    `ChartMetric`, `latency`, `delay`, or `scans.response` for a ladder, whose
    marks are `stats`, or a key of `STAT_LINES` for a scale or size chart with
    one line per system and statistic. It is the form's name for `checks`,
    `controls`, `counters`, `mix`, and `stragglers`, `lead_map` for `leadmap`,
    `step_part_ms` for `parts`, `class_latency` for `classes`, or for an
    `agents` chart a capacity sweep's
    `ops_per_s_per_node`, `efficiency`, `latency_p50_ns`, `latency_p99_ns`,
    `slowest_ratio`, `cpu_pressure_pct`, `cpu`, `cost`, or, along nodes,
    `ops_per_s`. A `scale` request also takes `cost`, `class_latency`,
    `step_part_ms`, or `slowest_ratio` from the agent records along nodes.
    On a `latency` scale request, `stats` sets the plotted statistics and the
    marks on its default ladder. `fallback` supplies a replacement request
    when no chart draws or each chart has one point per system.
    `x` is `scale` or the size param of an axis chart,
    `agents_per_node` or `nodes` for an `agents` chart, the param whose levels
    a pair or group compares, in the order of `panels`, or the param whose
    values split a ladder into panels. A ladder or checks matrix with
    `placement` in `facets` keeps a row per placement. Another facet splits a
    ladder into panels. A scale request for
    statistic lines uses the first varying param in `facets` for its columns.
    `caption` prints under the chart word for word, with `{dir}` read as the
    shared directory's file count at the fewest and most ranks. The fallback
    inherits the caption when the request has one."""

    form: Form
    metric: str
    x: str | None = None
    facets: tuple[str, ...] = ()
    panels: tuple[str, ...] = ()
    caption: str = ""
    stats: tuple[LadderStat, ...] = ()
    fallback: ChartReq | None = None


class Entry(NamedTuple):
    """One benchmark of the graph catalog: the question its card answers, the lead
    chart, the support charts in order, the chart drawn when the lead's panel has
    one point per system, the POSIX properties it checks, what its card leaves out
    on purpose, the captions the card must print, by the first word of a part or
    `paced`, the lead and support of a part that reads differently, and whether
    its numbers table and lead tooltip give each NFS cell's `md_calls_per_op`.

    `work_params` names the params whose values describe what work the records did.
    `facet` names the categorical param that splits the part's axis charts into
    columns where it varies, in place of the first categorical param with two
    or three values.
    `section_param` names the param that splits a job card's section charts.
    Like `parts`, `part_left_out` is keyed by a part's `catalog_key`. Each value of
    `part_left_out` is added to `left_out` on every card of its part, even if
    `parts` has no row for the key.
    """

    question: str
    lead: ChartReq
    support: tuple[ChartReq, ...]
    fallback: ChartReq
    checks: tuple[str, ...]
    left_out: str
    work_params: tuple[str, ...]
    captions: tuple[str, ...] = ()
    parts: Mapping[str, tuple[ChartReq, tuple[ChartReq, ...]]] = {}
    nfs_calls: bool = False
    facet: str | None = None
    section_param: str | None = None
    part_left_out: Mapping[str, str] = {}


class RecordedScale(NamedTuple):
    """A scale chart whose values come directly from one worst hazard block or
    the cell's pooled counters. Each field names its line. With trials, the
    fields count outcomes and the chart plots shares and exact bounds.
    `missing_noun` names what the note says was absent at an unplotted placement."""

    title: str
    fields: tuple[tuple[str, str], ...]
    hazard: str | None = None
    trials: str | None = None
    reference: tuple[str, Callable[[float], float]] | None = None
    facet: str | None = None
    log: bool = False
    omit_all_zero: bool = False
    zero_note: tuple[tuple[tuple[str, str], ...], str] | None = None
    missing_noun: str = "counts"


_APPEND_CHUNK_FIELDS = (
    ("torn", "torn"),
    ("duplicated", "duplicated"),
    ("foreign", "foreign"),
    ("out of order", "out_of_order"),
)
RECORDED_SCALES = {
    "append_lost_share": RecordedScale(
        "Lost append share · appended records",
        (("", "lost"),),
        hazard="append",
        trials="appended",
        reference=("one node keeps its records", lambda nodes: 1 - 1 / nodes),
        zero_note=(
            _APPEND_CHUNK_FIELDS,
            "No torn, duplicated, foreign, or out-of-order records were recorded.",
        ),
    ),
    "append_chunk_counts": RecordedScale(
        "Append log outcomes",
        _APPEND_CHUNK_FIELDS,
        hazard="append",
        omit_all_zero=True,
    ),
    "replace_lookup_share": RecordedScale(
        "Missing-name and ESTALE lookup shares · lookups",
        (("missing name", "replace_missing"), ("ESTALE", "replace_estale")),
        trials="replace_lookups",
        log=True,
        missing_noun="lookup counts",
    ),
    "first_try_stale_share": RecordedScale(
        "First-try stale share · polls",
        (("", "first_try_stale"),),
        hazard="stale_read",
        trials="polls",
        facet="poll",
    ),
    "lock_wait_hold": RecordedScale(
        "Lock wait and hold",
        (
            ("wait p50", "wait_p50_ns"),
            ("wait p99", "wait_p99_ns"),
            ("hold p50", "hold_p50_ns"),
            ("hold p99", "hold_p99_ns"),
        ),
        hazard="lock_wait",
        log=True,
        missing_noun="wait and hold percentiles",
    ),
    "lock_starved_share": RecordedScale(
        "Starved contender share · contenders",
        (("", "starved"),),
        hazard="lock_wait",
        trials="contenders",
    ),
    "lock_jain_fairness": RecordedScale(
        "Jain fairness index",
        (("", "jain_fairness"),),
        hazard="lock_wait",
        missing_noun="fairness values",
    ),
}


_P50_P99: tuple[LadderStat, ...] = ("p50", "p90", "p99")
_ALL_STATS: tuple[LadderStat, ...] = ("p50", "p90", "p99", "max")
DELAY_STATS: tuple[LadderStat, ...] = ("p50", "p99", "max")
"""The per-repeat delays of the delay ladder and the run page's Delays panel."""
_FSYNC = ("fsync_dir",)
_FSYNC_PAIR = ChartReq(
    "pair",
    "ops_per_s",
    "fsync_dir",
    panels=("false", "true"),
    caption="Dir fsync syncs each directory a rank's ops changed once, after its last "
    "op. The sync counts in the rate, not in per-op latency.",
)
_LADDER = ChartReq("ladder", "latency", stats=_P50_P99)
_FULL_LADDER = ChartReq("ladder", "latency", stats=_ALL_STATS)
_LATENCY_SCALE = ChartReq("scale", "latency", "scale")
_TAIL = _LATENCY_SCALE._replace(stats=_ALL_STATS)
_LATENCY_WITH_MAX = ChartReq("scale", "latency_with_max", "scale")
_PLACEMENT_LATENCY = _LATENCY_SCALE._replace(fallback=_LADDER)
_FULL_PLACEMENT_LATENCY = _LATENCY_WITH_MAX._replace(fallback=_FULL_LADDER)
_REPLACE_LATENCY = _FULL_PLACEMENT_LATENCY._replace(facets=("unit",))
_RANK_SPREAD = ChartReq("scale", "rank_spread", "scale")
_STRAGGLERS = ChartReq("stragglers", "stragglers")
LOCKSTEP_PARTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("swarm.board", "visibility"),
        ("swarm.publish", "reap"),
        ("swarm.eventlog", "compact"),
    }
)
"""The parts, by scenario and phase, whose working ranks run each op in a
lockstep round and share its rate. Their cards draw no rank spread, and their
stragglers charts rate no node or rank."""

_LOCKSTEP_LEFT_OUT = (
    "The {part} part draws no rank spread, and its stragglers chart gives no node "
    "or rank rates, since its working ranks share the lockstep round rate."
)


def _lockstep_left_out(benchmark: str) -> dict[str, str]:
    """Return the `part_left_out` of `benchmark`'s parts in `LOCKSTEP_PARTS`."""
    return {
        phase: _LOCKSTEP_LEFT_OUT.format(part=phase)
        for scenario, phase in LOCKSTEP_PARTS
        if scenario == benchmark
    }


_TOOL_RANK_RATE = (
    "a rank's turn rate also depends on which tool classes its agents drew"
)
_APPEND_CLIENT = (
    "Append latency and rate count appends the client accepted, not "
    "appends that reached the server."
)
_CLAIM_SPREAD = "Each rank's rate is the tasks it won divided by its run time."
_VISIBILITY_SPREAD = "A slow rank here is a poller that saw the change later."


class IdleRanks(NamedTuple):
    """What the stragglers card calls a part's idle ranks, and the
    reason when their role records no op by design. A part with a reason lists
    none of those ranks. Under `zero_bytes_idle`, a rank whose ops moved no bytes
    is idle too on a B/s card that does not credit bytes once per node."""

    words: str = "did no op"
    note: str = ""
    zero_bytes_idle: bool = False


IDLE_RANKS: dict[tuple[str, str], IdleRanks] = {
    ("checkpoint.dcp_save", "save"): IdleRanks(
        words="wrote no bytes", zero_bytes_idle=True
    ),
    ("coord.claim", "claim"): IdleRanks(words="won no tasks"),
    ("coord.lock", "lock"): IdleRanks(words="completed no locked increment"),
    ("coord.pingpong", "pingpong"): IdleRanks(note="partners record no ops by design"),
    ("coord.replace", "replace"): IdleRanks(note="writers record no ops by design"),
    ("coord.visibility", "visibility"): IdleRanks(note="only pollers record ops"),
    ("swarm.board", "visibility"): IdleRanks(
        note="only readers that judge a board record ops"
    ),
    ("swarm.board", "race"): IdleRanks(
        note="only readers that judge a board record ops"
    ),
    ("swarm.board", "race-publish"): IdleRanks(note="only writers record publishes"),
    ("swarm.board", "append"): IdleRanks(note="only writers record appends"),
    ("swarm.checkout", "fork"): IdleRanks(note="only experimenters record ops"),
    ("swarm.checkout", "commit"): IdleRanks(note="only experimenters record ops"),
    ("swarm.checkout", "remove"): IdleRanks(note="only experimenters record ops"),
    ("swarm.checkout", "read"): IdleRanks(note="only readers record ops"),
    ("swarm.eventlog", "append"): IdleRanks(note="only writers record ops"),
    ("swarm.eventlog", "sync"): IdleRanks(note="only writers record ops"),
    ("swarm.eventlog", "seal"): IdleRanks(note="only writers record ops"),
    ("swarm.eventlog", "poll"): IdleRanks(note="only consumers record ops"),
    ("swarm.eventlog", "query"): IdleRanks(note="only consumers record ops"),
    ("swarm.eventlog", "tail"): IdleRanks(note="only consumers record ops"),
    ("swarm.eventlog", "compact"): IdleRanks(note="only writers record ops"),
    ("swarm.publish", "publish"): IdleRanks(note="only publishers record ops"),
    ("swarm.publish", "evaluate"): IdleRanks(note="only evaluators record ops"),
    ("swarm.publish", "browse"): IdleRanks(note="only evaluators record ops"),
    ("swarm.publish", "reap"): IdleRanks(note="only publishers record ops"),
}
"""The `IdleRanks` of each part, by scenario and phase.
Any other part reads "did no op" with no reason."""


LEFT_OUT_OPS: dict[tuple[str, str], tuple[str, str]] = {
    ("coord.claim", "claim"): ("lost race", "a lost rename is not an op"),
}
"""What the stragglers card and the compare drawer call the slow ops that they
leave out of a part because `EXPECTED_ERRNOS` names their errno, as a noun and
the reason, by scenario and phase. Each part of `EXPECTED_ERRNOS` has one."""


def left_out_text(scenario: str, phase: str, count: int) -> str:
    """Return how many slow ops of a part the stragglers card and the compare drawer
    leave out and why, as in `2 lost races left out, since a lost rename is not an
    op`, or `""` when `count` is 0. Raises KeyError for a positive `count` of a part
    that `LEFT_OUT_OPS` lacks."""
    if count == 0:
        return ""
    noun, reason = LEFT_OUT_OPS[scenario, phase]
    suffix = "" if count == 1 else "s"
    return f"{count:,} {noun}{suffix} left out, since {reason}"


_POLL_TIME = "poll time: the time to the try that saw the change"
_FIO_IOPS = ChartReq("group", "ops_per_s", "section")
_FIRST_OP = ChartReq("scale", "first_op", "scale")


class StatLines(NamedTuple):
    """The statistics in legend order and the chart rules an axis request shares
    across its statistic lines. Without a title summary, use the ladder title."""

    metrics: tuple[tuple[LineStat, ChartMetric], ...]
    scale: Literal["auto", "log"]
    change: bool
    y_title: str = ""
    title_summary: str | None = None
    reference_lines: tuple[tuple[float, str], ...] = ()
    fallback: ChartReq | None = None


_LATENCY_LINES = StatLines(
    tuple((stat, LADDER_METRICS[stat]) for stat in _P50_P99),
    scale="auto",
    change=True,
    fallback=_LADDER,
)

STAT_LINES: dict[str, StatLines] = {
    "latency": _LATENCY_LINES,
    "latency_with_max": _LATENCY_LINES._replace(
        metrics=(*_LATENCY_LINES.metrics, ("max", LADDER_METRICS["max"])),
        fallback=_FULL_LADDER,
    ),
    "rank_spread": StatLines(
        tuple(RANK_SPREAD_METRICS.items()),
        scale="log",
        change=False,
        y_title="rank rate ÷ median rank",
        title_summary="median of repeats",
        reference_lines=((1, "median rank"),),
    ),
    "first_op": StatLines(
        (("first op p50", "onset_p50_ns"), ("p50", "latency_p50_ns")),
        scale="log",
        change=False,
        title_summary="median of repeats",
    ),
}


_BOARD_APPEND_LADDER = _FULL_LADDER._replace(
    x="flush", caption="one append with its flush, readers idle"
)
_P50_MAX_LADDER = ChartReq("ladder", "latency", stats=("p50", "max"))
_WORKFLOW_LADDER = ChartReq("ladder", "latency", stats=("p50", "p90", "max"))
_P99_SCALE = ChartReq("scale", "latency_p99_ns", "scale")
_P50_SCALE = ChartReq("scale", "latency_p50_ns", "scale")
_CHECKS = ChartReq("checks", "checks")
_PLACED_CHECKS = ChartReq("checks", "checks", facets=("placement",))
_OPS_DOTS = ChartReq("dots", "ops_per_s")
_PLACEMENT_RATE = ChartReq(
    "scale",
    "ops_per_s",
    "scale",
    fallback=_OPS_DOTS._replace(caption="one placement: no scaling read"),
)
_BYTES_DOTS = ChartReq("dots", "throughput_bps")
_NODE_DOTS = ChartReq("dots", "throughput_per_node")
_OPS_SCALE = ChartReq("scale", "ops_per_s", "scale", fallback=_OPS_DOTS)
_BYTES_SCALE = ChartReq("scale", "throughput_bps", "scale", fallback=_BYTES_DOTS)
_NODE_RATE = ChartReq("scale", "throughput_per_node", "scale", fallback=_NODE_DOTS)
_SPREAD = (_RANK_SPREAD, _STRAGGLERS)
_P50_DOTS = ChartReq("dots", "latency_p50_ns")
_MOUNTS = ChartReq("mounts", "mount_options")
_FORK_SIZE = (
    ChartReq("size", "latency_p50_ns", "num_files"),
    ChartReq("size", "latency_max_ns", "num_files"),
)
"""How a fork's p50 and largest op grow with the tree. Most fork cells hold too
few ops for a p99, so the max stands in for the tail."""
_APN = "agents_per_node"
_CAPACITY = (
    ChartReq("agents", "ops_per_s_per_node", _APN),
    ChartReq("agents", "efficiency", _APN),
    ChartReq("agents", "latency_p50_ns", _APN),
    ChartReq("agents", "latency_p99_ns", _APN),
    ChartReq("agents", "cost", _APN),
    ChartReq("agents", "cpu", _APN),
    ChartReq("agents", "cpu_pressure_pct", _APN),
    ChartReq("agents", "slowest_ratio", _APN),
)
"""The capacity charts along agents per node that both agent benchmarks'
steady cards draw, from the sweeps of `capacity_surface`."""
_COST_SCALE = ChartReq("scale", "cost", "scale")
_STEP_PART_SCALE = ChartReq("scale", "step_part_ms", "scale")
_SLOWEST_SCALE = ChartReq("scale", "slowest_ratio", "scale")
_ACROSS_NODES = ChartReq("agents", "ops_per_s", "nodes")
_AGENT_SUPPORT = (_OPS_DOTS, ChartReq("group", "latency_p99_ns", "probe"), _CHECKS)


def _namespace(question: str, left_out: str, work_params: tuple[str, ...]) -> Entry:
    """Return the entry of a `metadata.*` op that `fsync_dir` splits, with the
    op rate by scale, the latency lines, and the fsync pair."""
    return Entry(
        question=question,
        lead=ChartReq("scale", "ops_per_s", "scale", facets=_FSYNC),
        support=(_LATENCY_SCALE, _RANK_SPREAD, _STRAGGLERS, _FSYNC_PAIR),
        fallback=_OPS_DOTS,
        checks=(),
        left_out=left_out,
        work_params=work_params,
    )


CONDITIONAL_WORK_PARAMS: dict[tuple[str, str], tuple[str, Callable[[str], bool]]] = {
    ("checkpoint.dcp_save", "writer_placement"): (
        "writers",
        lambda value: value not in ("all", "per_node"),
    ),
    ("swarm.sqlite", "placement"): ("share", lambda value: value == "file"),
    ("swarm.board", "flush"): ("writer_fd", lambda value: value == "held"),
    ("workflow.python_import", "cache"): ("env_profile", lambda value: value != "none"),
    ("metadata.list", "fanout"): ("tree_depth", lambda value: value != "0"),
    ("data.read", "read_peer"): ("assign", lambda value: value == "peer"),
}
"""By benchmark and work param, the other param and a test of its `param_text`
value that says whether the work param applies."""


CATALOG: dict[str, Entry] = {
    "checkpoint.dcp_save": Entry(
        question="How long does a sharded save stall training as ranks grow?",
        lead=_LATENCY_WITH_MAX,
        support=(
            _BYTES_SCALE,
            _NODE_RATE,
            _FIRST_OP._replace(
                caption="The first op is each rank's part in the first save."
            ),
            *_SPREAD,
        ),
        fallback=_LATENCY_WITH_MAX,
        checks=(),
        left_out="A shard size axis and saves/s.",
        work_params=(
            "target_bytes",
            "writers",
            "writer_placement",
            "durability",
            "device",
        ),
        facet="device",
    ),
    "checkpoint.dcp_load": Entry(
        question="How long does a restart take, with each rank reading its own shards?",
        lead=_LATENCY_WITH_MAX,
        support=(
            _BYTES_SCALE,
            _NODE_RATE,
            _FIRST_OP._replace(
                caption="The first op is the first sharded load on each rank."
            ),
            *_SPREAD,
        ),
        fallback=_LATENCY_WITH_MAX,
        checks=(),
        left_out="A shard size axis and loads/s.",
        work_params=("target_bytes", "cache", "device"),
        facet="device",
    ),
    "checkpoint.dcp_load_full": Entry(
        question="Can storage serve the whole checkpoint to every node at once?",
        lead=_NODE_RATE,
        support=(
            _LATENCY_WITH_MAX,
            _FIRST_OP._replace(
                caption="The first op is the first load of the whole state dict on each rank."
            ),
            *_SPREAD,
        ),
        fallback=_NODE_DOTS,
        checks=(),
        left_out="Aggregate GB/s. File bytes count once per node.",
        work_params=("target_bytes", "cache", "device"),
        facet="device",
    ),
    "checkpoint.torch_save": Entry(
        question="What does a single-file save cost as ranks grow?",
        lead=ChartReq(
            "pair",
            "latency_max_ns",
            "writer",
            panels=("rank0", "all_ranks"),
            caption="With writer rank0, one rank saves. With writer all_ranks, every rank saves its own file.",
        ),
        support=(
            _LATENCY_WITH_MAX,
            _BYTES_SCALE,
            _NODE_RATE,
            _FIRST_OP._replace(
                caption="The first op is each writer's first save of a checkpoint file."
            ),
            *_SPREAD,
        ),
        fallback=_LATENCY_WITH_MAX,
        checks=(),
        left_out="Saves/s and a comparison at equal total work across writer modes.",
        work_params=("target_bytes", "writer", "durability", "device"),
        facet="writer",
    ),
    "checkpoint.torch_load": Entry(
        question="Can storage serve whole checkpoint files to many nodes at once?",
        lead=ChartReq(
            "pair", "latency_max_ns", "writer", panels=("rank0", "all_ranks")
        ),
        support=(
            _LATENCY_WITH_MAX,
            _NODE_RATE,
            _FIRST_OP._replace(
                caption="The first op is each rank's first load of a checkpoint file."
            ),
            *_SPREAD,
        ),
        fallback=_LATENCY_WITH_MAX,
        checks=(),
        left_out="Aggregate GB/s and a comparison that pools writer modes.",
        work_params=("target_bytes", "writer", "cache", "device"),
        captions=(
            "With writer rank0, ranks on a node read the same file and can share its cached pages.",
        ),
        facet="writer",
    ),
    "data.read": Entry(
        question="What read bandwidth does each system give a loader?",
        lead=ChartReq("size", "throughput_bps", "file_size", facets=("io_mode",)),
        support=(
            _LATENCY_SCALE,
            ChartReq("size", "latency", "file_size"),
            _RANK_SPREAD,
            _STRAGGLERS,
            ChartReq(
                "pair", "throughput_bps", "io_mode", panels=("buffered", "direct")
            ),
            ChartReq("size", "throughput_bps", "read_fraction"),
        ),
        fallback=_BYTES_DOTS,
        checks=(),
        left_out="A files/s chart, which falls by construction, an IOPS label, a "
        "cold-storage claim, pooled assign modes, and fio clat on the same axis.",
        work_params=(
            "io_mode",
            "cache",
            "layout",
            "access",
            "file_size",
            "files_per_rank",
            "hot",
            "read_peer",
        ),
    ),
    "data.write": Entry(
        question="What write bandwidth does each system give, and does a write cache "
        "hide a slow backend?",
        lead=ChartReq("size", "throughput_bps", "file_size", facets=("io_mode",)),
        support=(
            _LATENCY_SCALE,
            _RANK_SPREAD,
            _STRAGGLERS,
            ChartReq("pair", "throughput_steady_bps", "steady"),
            ChartReq("pair", "throughput_bps", "direction"),
            ChartReq("time", "throughput_bps"),
        ),
        fallback=_BYTES_DOTS,
        checks=(),
        left_out="A files/s line, throughput_bps_lower outside the tooltip, and a "
        "sustained backend ceiling from a short fixed-work run.",
        work_params=("io_mode", "durability", "layout", "file_size", "files_per_rank"),
    ),
    "fio.job": Entry(
        question="What throughput, IOPS, and latency does each fio section reach on "
        "each system?",
        lead=ChartReq("group", "throughput_bps", "section"),
        support=(
            _FIO_IOPS,
            ChartReq(
                "ladder", "latency", "section", stats=_P50_P99, caption="per request"
            ),
            _LATENCY_SCALE,
            _RANK_SPREAD,
            _STRAGGLERS,
            ChartReq("scale", "rate_metric", "scale"),
        ),
        fallback=_FIO_IOPS,
        checks=(),
        left_out="Rate over time and blended read and write latency.",
        work_params=("job",),
        section_param="section",
    ),
    "metadata.create": Entry(
        question="Does create rate hold as ranks grow?",
        lead=ChartReq(
            "scale",
            "ops_per_s",
            "scale",
            facets=_FSYNC,
            caption="weak scaling: dir grows {dir}",
        ),
        support=(_LATENCY_SCALE, _RANK_SPREAD, _STRAGGLERS, _FSYNC_PAIR),
        fallback=_OPS_DOTS,
        checks=(),
        left_out="A line through false and true, and bytes/s.",
        work_params=(
            "layout",
            "fsync_dir",
            "durability",
            "files_per_rank",
            "file_size",
        ),
    ),
    "metadata.delete": Entry(
        question="Does delete rate hold as ranks grow?",
        lead=ChartReq("scale", "ops_per_s", "scale", facets=_FSYNC),
        support=(
            _LATENCY_SCALE,
            _RANK_SPREAD,
            _STRAGGLERS,
            _FSYNC_PAIR,
            ChartReq("time", "ops_per_s"),
        ),
        fallback=_OPS_DOTS,
        checks=(),
        left_out="Deleted-bytes bandwidth, a file-size axis, and create rates, "
        "which the metadata.create card shows.",
        work_params=("layout", "fsync_dir", "files_per_rank", "file_size"),
    ),
    "metadata.list": Entry(
        question="How fast can clients scan directories as ranks grow?",
        lead=ChartReq("scale", "ops_per_s", "scale", panels=("pack", "spread")),
        support=(_LATENCY_SCALE, _RANK_SPREAD, _STRAGGLERS),
        fallback=_OPS_DOTS,
        checks=(),
        left_out="Time from scan start as the paced lead, a duration_s picker, and "
        "scans called entries or RPCs.",
        work_params=(
            "layout",
            "files_per_rank",
            "stat_entries",
            "file_size",
            "tree_depth",
            "fanout",
        ),
        parts={
            "paced": (
                ChartReq("ladder", "scans.response", stats=_P50_P99),
                (
                    ChartReq("bullet", "scans_per_s"),
                    ChartReq("group", "scans"),
                    _LADDER,
                ),
            )
        },
    ),
    "metadata.mkdir": _namespace(
        "Does directory create rate hold as ranks grow?",
        "bytes/s, nested-tree claims, and file create rates, "
        "which the metadata.create card shows.",
        ("layout", "fsync_dir", "files_per_rank"),
    ),
    "metadata.mkdir_tree": _namespace(
        "Does the rate of directory creates inside fresh directories "
        "hold as ranks grow?",
        "A fanout or depth axis, calling one op a whole tree, and flat mkdir rates, "
        "which the metadata.mkdir card shows.",
        ("layout", "fsync_dir", "tree_depth", "fanout"),
    ),
    "metadata.rename": _namespace(
        "Does rename, the commit-by-rename primitive, limit namespace updates?",
        "A rename-exclusivity badge, which is coord.claim, and atomic-replace claims.",
        ("layout", "fsync_dir", "files_per_rank", "file_size"),
    ),
    "metadata.stat": Entry(
        question="Am I measuring server lookups or the client cache, and does the "
        "tail grow with clients?",
        lead=ChartReq("scale", "ops_per_s", "scale", panels=("pack", "spread")),
        support=(
            _LATENCY_SCALE,
            _RANK_SPREAD,
            _STRAGGLERS,
            ChartReq("pair", "latency_p50_ns", "names", panels=("existing", "missing")),
            _MOUNTS,
        ),
        fallback=_OPS_DOTS,
        checks=(),
        left_out="A cached rate shown as server capacity, stat_peer runs compared "
        "with no-peer runs, an fsync_dir split, and a Pack-panel claim without the "
        "count of ranks that stat another node's files.",
        work_params=(
            "layout",
            "names",
            "hot",
            "stat_peer",
            "files_per_rank",
            "file_size",
        ),
        nfs_calls=True,
        # A revisit phase's rate is its schedule's, so its card leads with the
        # stat time along the revisit interval.
        parts={
            "revisit": (
                ChartReq("size", "latency_p50_ns", "revisit_s"),
                (ChartReq("size", "latency_p99_ns", "revisit_s"), _MOUNTS),
            )
        },
    ),
    "coord.append": Entry(
        question="Can clients share one append log without torn, lost, or "
        "duplicated records?",
        lead=_PLACED_CHECKS,
        support=(
            ChartReq("outcome_share", "append_lost_share"),
            ChartReq("scale", "append_chunk_counts"),
            _PLACEMENT_LATENCY._replace(caption=_APPEND_CLIENT),
            _RANK_SPREAD._replace(caption=_APPEND_CLIENT),
            _STRAGGLERS,
        ),
        fallback=_PLACEMENT_LATENCY._replace(caption=_APPEND_CLIENT),
        checks=("append_atomic",),
        left_out="Append rate along scale, GB/s, and a pass read from exit 0 on "
        "an unpromised mount.",
        work_params=("record_size", "procs_per_rank"),
        captions=(
            "An unpromised violation reads ⓘ: give each client its own file.",
            _APPEND_CLIENT,
        ),
    ),
    "coord.claim": Entry(
        question="Does each task get exactly one owner, and is the share fair?",
        lead=_PLACED_CHECKS,
        support=(
            _PLACEMENT_RATE,
            _PLACEMENT_LATENCY,
            _RANK_SPREAD._replace(caption=_CLAIM_SPREAD),
            _STRAGGLERS._replace(caption=_CLAIM_SPREAD),
        ),
        fallback=_PLACEMENT_LATENCY,
        checks=("rename_exclusive",),
        left_out="Losing renames counted as claims and claims/s per node.",
        work_params=("shards",),
    ),
    "coord.lock": Entry(
        question="Do locks exclude, and what does one locked increment cost under "
        "contention?",
        lead=_PLACED_CHECKS,
        support=(
            ChartReq(
                "scale",
                "lock_wait_hold",
                caption="A percentile reads as at most the largest wait or hold of its "
                "histogram bucket, which is within 1/32 of the true value.",
            ),
            ChartReq(
                "outcome_share",
                "lock_starved_share",
                caption="A contender starved when one of its waits lasted at least "
                "half its time in the phase.",
            ),
            ChartReq("scale", "lock_jain_fairness"),
            _PLACEMENT_RATE,
            _FULL_PLACEMENT_LATENCY,
            _RANK_SPREAD._replace(caption="Rank rates count locked increments."),
            _STRAGGLERS,
        ),
        fallback=_FULL_PLACEMENT_LATENCY,
        checks=("fcntl_exclusion", "flock_exclusion", "excl_create"),
        left_out="Byte throughput, increments/s per node, and the latency CDF.",
        work_params=(
            "lock_kind",
            "lock_files",
            "hold_ms",
            "procs_per_rank",
            "durability",
        ),
        captions=(
            "excl_file times hold its retry sleeps, so compare them with excl_file.",
        ),
    ),
    "coord.pingpong": Entry(
        question="Is a hand-off between two ranks current and whole, and how long does "
        "it take?",
        lead=_PLACED_CHECKS,
        support=(
            _PLACEMENT_LATENCY,
            _RANK_SPREAD._replace(caption="Rank rates cover the initiators."),
            _STRAGGLERS,
            ChartReq(
                "pair", "latency_p99_ns", "pairing", panels=("cross_node", "same_node")
            ),
        ),
        fallback=_PLACEMENT_LATENCY,
        checks=("close_to_open",),
        left_out="Hand-offs/s along scale, latency from 1/rate (the rate holds "
        "untimed ready-file waits), and payload GB/s.",
        work_params=("pairing", "durability"),
    ),
    "coord.replace": Entry(
        question="Do readers ever see a torn, stale, or ESTALE version while writers "
        "run?",
        lead=_PLACED_CHECKS,
        support=(
            ChartReq("outcome_share", "replace_lookup_share"),
            _REPLACE_LATENCY,
            _RANK_SPREAD._replace(caption="Rank rates cover the readers."),
            _STRAGGLERS,
            ChartReq(
                "pair",
                "latency_p99_ns",
                "placement",
                panels=("same_node", "cross_node"),
            ),
        ),
        fallback=_REPLACE_LATENCY,
        checks=("atomic_replace", "no_estale", "close_to_open"),
        left_out="Reads/s as a replace rate, rate as 1/latency, and blending file and tree.",
        work_params=(
            "placement",
            "unit",
            "writers",
            "mutate",
            "lookup",
            "holder",
            "file_size",
        ),
    ),
    "coord.visibility": Entry(
        question="How long until a change that one rank makes is visible to another?",
        lead=_FULL_PLACEMENT_LATENCY._replace(caption=_POLL_TIME),
        support=(
            ChartReq("outcome_share", "first_try_stale_share"),
            _RANK_SPREAD._replace(caption=_VISIBILITY_SPREAD),
            _STRAGGLERS._replace(caption=_VISIBILITY_SPREAD),
            ChartReq(
                "ladder", "delay", facets=("poll", "placement"), stats=DELAY_STATS
            ),
            _CHECKS,
            ChartReq("cumulative", "delay_cdf"),
            ChartReq("size", "delay_repeat_p99_ns", "pollers_per_rank"),
            _MOUNTS,
        ),
        fallback=_CHECKS,
        checks=("visible_within_timeout",),
        left_out="polls/s, bandwidth, a green POSIX pass badge, poll time labelled "
        "as delay, timer lines from assumed defaults, timed-out polls counted "
        "as delays, and control cells as storage results.",
        work_params=(
            "pairing",
            "event",
            "poll",
            "poll_interval_ms",
            "pollers_per_rank",
        ),
    ),
    "agent.session": Entry(
        question="How does a workspace-start herd affect agents, and what stalls "
        f"the {AGENT_STEP_MODEL} as agents grow?",
        lead=_TAIL,
        support=(
            _COST_SCALE,
            _RANK_SPREAD,
            _STRAGGLERS,
            _STEP_PART_SCALE,
            _SLOWEST_SCALE,
            *_AGENT_SUPPORT,
        ),
        fallback=_FULL_LADDER,
        checks=("atomic_replace", "no_estale", "append_atomic"),
        left_out="Startup GB/s, which under start_method copy undercounts the copy, "
        "steps/s as productivity, and pooled share levels.",
        work_params=(
            "share",
            "start_method",
            "release",
            "durability",
            "cache",
            "tree_profile",
        ),
        parts={
            "startup": (_TAIL, (_RANK_SPREAD, _STRAGGLERS)),
            "steady": (
                _CAPACITY[0],
                (
                    *_CAPACITY[1:],
                    ChartReq("parts", "step_part_ms", _APN),
                    ChartReq("counters", "counters", _APN),
                    _ACROSS_NODES,
                    ChartReq("size", "latency_p50_ns", "num_files"),
                    ChartReq("group", "cost_p50_ns", "think"),
                    ChartReq("leadmap", "lead_map"),
                    _TAIL,
                    _COST_SCALE,
                    _RANK_SPREAD,
                    _STRAGGLERS,
                    _STEP_PART_SCALE,
                    _SLOWEST_SCALE,
                    *_AGENT_SUPPORT,
                ),
            ),
        },
    ),
    "agent.tools": Entry(
        question="Which tool class slows first as agents grow, what is each turn's "
        "difference from node-local, and did the run follow its mix?",
        lead=_TAIL,
        support=(_RANK_SPREAD, _STRAGGLERS),
        fallback=_FULL_LADDER,
        checks=(),
        left_out="Turns/s, which count the think gaps, and GB/s.",
        work_params=("mix", "tree_profile"),
        parts={
            "steady": (
                ChartReq(
                    "scale",
                    "class_latency",
                    "scale",
                    stats=("p50", "p99"),
                    fallback=ChartReq("classes", "class_latency", fallback=_TAIL),
                ),
                (
                    _TAIL,
                    _COST_SCALE,
                    _RANK_SPREAD._replace(caption=_TOOL_RANK_RATE),
                    _STRAGGLERS._replace(caption=_TOOL_RANK_RATE),
                    _SLOWEST_SCALE,
                    *_CAPACITY,
                    _ACROSS_NODES,
                    ChartReq("mix", "mix"),
                ),
            ),
        },
    ),
    "swarm.board": Entry(
        question="After one rank publishes a board, how long until a reader on another "
        "rank sees it, and are reads whole and current?",
        lead=_TAIL._replace(caption="poll time: the time to read the new post"),
        support=(
            ChartReq(
                "ladder", "delay", facets=("check", "placement"), stats=DELAY_STATS
            ),
            _CHECKS,
            ChartReq("cumulative", "delay_cdf"),
            ChartReq("pair", "delay_repeat_max_ns", "quiet_ms", panels=("0", "30000")),
            ChartReq("group", "latency_p99_ns", "publish"),
            ChartReq("group", "latency_p99_ns", "change"),
            _MOUNTS,
            _STRAGGLERS,
        ),
        fallback=_FULL_LADDER,
        checks=(
            "close_to_open",
            "visible_within_timeout",
            "atomic_replace",
            "append_atomic",
            "inplace_atomic",
            "write_visible",
        ),
        left_out="poll ops/s, race and append latency labelled as poll time, poll "
        "time labelled as delay, timer lines from assumed defaults, and timed-out "
        "polls counted as delays. The writer's cadence sets the race-publish rate, "
        "so the card leaves it out.",
        work_params=(
            "placement",
            "check",
            "publish",
            "writer_fd",
            "durability",
            "flush",
            "poll_interval_ms",
        ),
        parts={
            "race": (
                _TAIL._replace(caption="one try under poll load"),
                (_RANK_SPREAD, _STRAGGLERS),
            ),
            "race-publish": (
                _TAIL._replace(caption="one publish while readers poll"),
                (_RANK_SPREAD, _STRAGGLERS),
            ),
            "append": (
                _TAIL._replace(
                    caption=_BOARD_APPEND_LADDER.caption, fallback=_BOARD_APPEND_LADDER
                ),
                (_RANK_SPREAD, _STRAGGLERS),
            ),
        },
        part_left_out=_lockstep_left_out("swarm.board"),
    ),
    "swarm.checkout": Entry(
        question="How costly is one shared git hub as experimenters add, commit, "
        "check, and remove worktrees?",
        lead=_TAIL,
        support=(_RANK_SPREAD, _STRAGGLERS, _CHECKS),
        fallback=_FULL_LADDER,
        checks=("flock_exclusion", "close_to_open"),
        left_out="GB/s, and summed phase percentiles.",
        work_params=("placement", "readers", "durability", "file_size"),
    ),
    "swarm.publish": Entry(
        question="How long does one attempt take to publish and be evaluated, and "
        "is the receipt intact?",
        lead=_TAIL,
        support=(
            _CHECKS,
            _RANK_SPREAD,
            _STRAGGLERS,
            ChartReq("group", "latency_p99_ns", "layout"),
            ChartReq(
                "size",
                "latency_p50_ns",
                "history_attempts",
                caption="past attempts per publisher",
            ),
        ),
        fallback=_FULL_LADDER,
        checks=("close_to_open", "visible_within_timeout", "no_estale"),
        left_out="Publish throughput, whose wall waits for evaluators.",
        parts={"reap": (_TAIL, (_CHECKS, _STRAGGLERS))},
        part_left_out=_lockstep_left_out("swarm.publish"),
        work_params=(
            "placement",
            "payload",
            "layout",
            "cache",
            "durability",
            "poll_interval_ms",
        ),
    ),
    "swarm.eventlog": Entry(
        question="How fast do single writers append and seal records, and how soon and "
        "how safely do any consumers read them?",
        lead=_TAIL,
        support=(_PLACED_CHECKS, _RANK_SPREAD, _STRAGGLERS, _OPS_DOTS),
        fallback=_FULL_LADDER,
        checks=("close_to_open", "visible_within_timeout", "no_estale"),
        left_out="Reads of a growing segment from the last offset, columnar formats, "
        "crash consistency, and the seal-to-consume delay.",
        work_params=(
            "placement",
            "consumers",
            "consume",
            "poll",
            "flush",
            "poll_interval_ms",
            "writer_fd",
        ),
        parts={
            "seal": (
                _TAIL,
                (
                    _RANK_SPREAD,
                    _STRAGGLERS,
                    ChartReq("size", "latency", "segment_bytes", stats=_ALL_STATS),
                ),
            ),
            "poll": (_TAIL, (_RANK_SPREAD, _STRAGGLERS)),
            "query": (_TAIL, (_RANK_SPREAD, _STRAGGLERS)),
            "tail": (_TAIL, (_RANK_SPREAD, _STRAGGLERS)),
            "compact": (_TAIL, (_STRAGGLERS,)),
        },
        part_left_out=_lockstep_left_out("swarm.eventlog"),
    ),
    "swarm.sqlite": Entry(
        question="What does one committed transaction cost, and where ranks share a "
        "database, are updates lost?",
        lead=_TAIL._replace(
            caption=(
                "share: private gives each session its own database, host one database "
                "per node, and file one database for every rank"
            ),
        ),
        support=(
            _CHECKS,
            _RANK_SPREAD,
            _STRAGGLERS,
            ChartReq(
                "group", "latency_p99_ns", "share", panels=("private", "host", "file")
            ),
            _OPS_DOTS,
        ),
        fallback=_FULL_LADDER,
        checks=("fcntl_exclusion",),
        left_out="A plain share axis, a line between the configs, a journal facet, "
        "GB/s, retries counted as commits, and reader reads counted as ops.",
        work_params=("share", "journal", "synchronous", "placement"),
    ),
    "swarm.state": Entry(
        question="Can agents keep shared key-value state on files without lost "
        "updates, and at what latency?",
        lead=_TAIL,
        support=(
            _CHECKS,
            _RANK_SPREAD,
            _STRAGGLERS,
            ChartReq(
                "size",
                "latency_p99_ns",
                "key_dirs",
                caption="keys spread over directories",
            ),
        ),
        fallback=_FULL_LADDER,
        checks=("close_to_open", "atomic_replace", "link_exclusive", "no_estale"),
        left_out="A made-up flock_exclusion row, bytes/s, and retries counted as "
        "updates.",
        work_params=("style", "lock_kind", "placement", "durability"),
        captions=("Lost updates on a mount that does not promise them read ⓘ.",),
    ),
    "workflow.conda": Entry(
        question="How long do env install, clone, and import take?",
        lead=ChartReq("strip", "duration_ns"),
        support=(
            _LATENCY_WITH_MAX,
            *_SPREAD,
            ChartReq("pair", "latency_max_ns", "pkgs_dir"),
        ),
        fallback=ChartReq("strip", "duration_ns"),
        checks=(),
        left_out="Rates, a line joining phases, and a filesystem comparison across different specs.",
        work_params=("pkgs_dir",),
        captions=(
            (
                "With pkgs_dir target, installs link files from the package cache. "
                "With pkgs_dir local, installs copy files to the target."
            ),
        ),
    ),
    "workflow.copy_tree": Entry(
        question="How long does a tree copy take?",
        lead=ChartReq(
            "group",
            "latency_p50_ns",
            "method",
            panels=("copy", "copy_file_range", "reflink", "hardlink"),
        ),
        support=(
            _LATENCY_SCALE,
            _OPS_SCALE,
            _BYTES_SCALE._replace(
                caption="The rate counts the payload bytes of the copied files. "
                "With method reflink, or copy_file_range on a filesystem that shares blocks, "
                "the copy shares those bytes instead of moving them. With method hardlink, it counts no bytes.",
            ),
            _FIRST_OP._replace(
                caption="The first op is each rank's first tree copy. "
                "With client cache as-is, the first copy can fetch data that later copies read from cache.",
            ),
            *_SPREAD,
            *_FORK_SIZE,
        ),
        fallback=_LATENCY_SCALE,
        checks=(),
        left_out="A line through method names, a skipped method shown as zero, "
        "files/s inferred from p50, and logical GB/s shown as wire bandwidth.",
        work_params=("method", "cache", "durability"),
    ),
    "workflow.git_clone": Entry(
        question="How long does one git op take as ranks grow?",
        lead=_LATENCY_SCALE,
        support=(
            _OPS_SCALE,
            _FIRST_OP._replace(caption="The first op is each rank's first checkout."),
            *_SPREAD,
            ChartReq("pair", "latency_p50_ns", "mode", panels=("clone", "worktree")),
            *_FORK_SIZE,
        ),
        fallback=_LATENCY_SCALE,
        checks=(),
        left_out="Tree bytes/s and a line through mode names.",
        work_params=("mode", "cache"),
        parts={
            "status": (
                _LATENCY_SCALE,
                (
                    _OPS_SCALE,
                    _FIRST_OP._replace(
                        caption="The first op is each rank's first git status."
                    ),
                    *_SPREAD,
                    ChartReq(
                        "pair", "latency_p50_ns", "index", panels=("fresh", "stale")
                    ),
                ),
            )
        },
    ),
    "workflow.python_import": Entry(
        question="Does concurrent interpreter start plus import stall with ranks?",
        lead=_LATENCY_SCALE,
        support=(
            _FIRST_OP._replace(
                caption="The first op is each rank's first interpreter start and import."
            ),
            *_SPREAD,
            ChartReq("pair", "latency_p50_ns", "herd", panels=("false", "true")),
        ),
        fallback=_LATENCY_SCALE,
        checks=(),
        left_out="GB/s, starts/s, and a separate rate for target reads.",
        work_params=("env_profile", "cache", "herd"),
        captions=(
            (
                "With env_profile venv, the interpreter imports from a generated environment on the target. "
                "With env_profile none, the interpreter environment and search path determine where modules load from."
            ),
        ),
    ),
    "workflow.tar": Entry(
        question="How long does packing a whole tree into one archive take?",
        lead=_LATENCY_SCALE,
        support=(
            _OPS_SCALE,
            _BYTES_SCALE,
            _FIRST_OP._replace(
                caption="The first op packs the first archive on each rank. "
                "With client cache as-is, the first pack can fetch tree data that later packs read from cache.",
            ),
            *_SPREAD,
        ),
        fallback=_LATENCY_SCALE,
        checks=(),
        left_out="A bandwidth line that pools different compression settings.",
        work_params=("compression", "cache", "durability"),
    ),
    "workflow.untar": Entry(
        question="How long does extraction, a create storm, take?",
        lead=_LATENCY_SCALE,
        support=(
            _OPS_SCALE,
            _BYTES_SCALE,
            _FIRST_OP._replace(
                caption="The first op is each rank's first archive extraction."
            ),
            *_SPREAD,
        ),
        fallback=_LATENCY_SCALE,
        checks=(),
        left_out="Files/s as a measured create rate.",
        work_params=("cache", "durability"),
    ),
    "selftest.sleep": Entry(
        question="Is the harness's timing and scheduling trustworthy here?",
        lead=ChartReq("controls", "controls"),
        support=(_P50_DOTS,),
        fallback=ChartReq("controls", "controls"),
        checks=(),
        left_out="Any ranking, ops/s as performance, a reciprocal rate for zero "
        "sleep, and duration_s as an axis.",
        work_params=(),
    ),
}
"""The graph catalog: one reviewed `Entry` per `REGISTRY` name, with no baseline
system, so a dots row ends in its value and a ratio compares exactly two shown
systems."""

CLAIMS: dict[str, str] = {
    "lead": "{best} leads {metric} at {place}: {v_best} vs {v_next}",
    "tie": "No lead on {metric} at {place}: the min-max ranges of {systems} overlap",
    "cover": "{k} of {n} systems have this cell at {place}",
    "broken": "Promise broken: {property} on {system}{where}",
    "inconclusive": "Promise inconclusive: {property} on {system}{where}, checks "
    "timed out with no violation",
    "kept": "Kept defect: {defect} on {system}; a later attempt that passes does "
    "not undo it",
}
"""The claim templates of a Board tile and a Dossier header, filled only from the
summary's tables: `lead` for a row that the comparison rule, `charts.rowView`,
ranks, `tie` when its best group holds two or more systems, `cover` for a row
the rule does not rank, `broken` for a promised violation, `inconclusive` for a
promised check that only timed out, and `kept` for a cell whose records hold
`defects` that no broken check names, with `where` giving, as ` in <variant>`,
the variant that the selected cell's check line names, if any."""
