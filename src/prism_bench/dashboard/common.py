# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""What the pages and the text report share: the names of targets, the order of
compared pairs, the number formats of rates and latencies, the cells of a
side-by-side row and of a replication row, and the words of a failed repeat."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from functools import cache, partial
from typing import Any, Literal, NamedTuple, TypeVar
from urllib.parse import urlencode

from pydantic import BaseModel, ConfigDict

from prism_bench.crosscheck import share_text
from prism_bench.dashboard.catalog import (
    HEADLINE,
    METRIC_DEFS,
    Headline,
    LadderStat,
    metric_unit,
)
from prism_bench.plan.evaluate import MODULES_KEYS
from prism_bench.record import (
    CgroupMemory,
    CheckCounts,
    MountState,
    Role,
    TransportDelta,
    WorkloadInfo,
    check_counts,
)
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.scenarios.coord import POLL_METHODS, VisibilityParams
from prism_bench.scenarios.data import DataReadParams
from prism_bench.scenarios.swarm_board import BOARD_METHODS
from prism_bench.summary import (
    LOCAL_FS,
    PERCENTILE_FLOORS,
    AgentScalingRow,
    Aggregate,
    AttemptRow,
    CapacitySurfaceRow,
    CellRow,
    ComparisonRow,
    FailedPhaseRow,
    PhaseRow,
    RecordPlaneRow,
    ReplicationRow,
    RunRow,
    ScalingLevel,
    SemanticsRow,
    Summary,
    SurfaceLevel,
    counts_as_result,
    defect_tests,
    label_parts,
    rate_label,
    rate_metric,
    side_confounds,
)
from prism_bench.survivorship import attempt_doubt
from prism_bench.units import (
    format_duration,
    format_exact_size,
    format_op_rate,
    format_rate,
    op_rate,
    ratio_text,
)

_SHORT = 24
"""The longest target name a page prints whole."""

SKIP_CHARS = 40
"""The most characters printed before `…` in a skipped record's message or
one sbatch directive. The skipped record's tooltip holds the whole message
(`reason_messages`)."""


def sbatch_cell(entries: Sequence[str]) -> str:
    """Return the campaigns table's sbatch cell, with entries separated by spaces.
    Shorten each past `SKIP_CHARS` to that many characters and `…`. Return `-`
    for no entries. Raises nothing."""
    return (
        " ".join(s[:SKIP_CHARS] + "…" if len(s) > SKIP_CHARS else s for s in entries)
        or "-"
    )


class _View(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


JOB_ID = re.compile(r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}")


def job_link(run_id: str, scenario: str, phase: int | None = None) -> str | None:
    """Return the explorer's job URL, optionally at a phase, for a run id of
    `scenario` in the form that `new_run_id` writes, else None."""
    if JOB_ID.fullmatch(run_id) is None or not run_id.startswith(scenario + "-"):
        return None
    query = {"rid": run_id}
    if phase is not None:
        query["ph"] = str(phase)
    return f"job.html?{urlencode(query)}"


def repeat_order(phase: PhaseRow) -> tuple[int, str]:
    """Order a cell's repeats by repeat number, then record ID. Raises nothing."""
    return phase.repeat, phase.run_id


_Metric = TypeVar("_Metric", bound=str)


def moves_no_bytes(rows: Iterable[CellRow]) -> bool:
    """Return whether no repeat of any of `rows` moved a byte, read from each
    row's `throughput_bps` max, which is 0 exactly when none of its repeats
    moved a byte. Raises nothing."""
    return not any(
        row.throughput_bps is not None and row.throughput_bps.max > 0 for row in rows
    )


def read_as(metric: _Metric, rows: Iterable[CellRow]) -> _Metric | Literal["ops_per_s"]:
    """Return the metric that reads `rows` in place of `metric`: `ops_per_s` when
    `metric` is a bytes rate, `B/s` in `METRIC_DEFS`, and `rows` move no bytes,
    else `metric`. Raises nothing."""
    definition = METRIC_DEFS.get(metric)
    if (
        definition is not None
        and definition.dimension == "B/s"
        and moves_no_bytes(rows)
    ):
        return "ops_per_s"
    return metric


def headline_reads(head: Headline | None, rows: Iterable[CellRow]) -> bool:
    """Return whether the metric of `head` reads `rows` as itself, as it does
    unless it is a bytes rate and `rows` move no bytes (`read_as`), so that a
    part of them may lead its benchmark's scoreboard rows and cards. True
    without `head`. Raises nothing."""
    return head is None or read_as(head.metric, rows) == head.metric


def drawn_repeat_metric(cell: CellRow) -> str:
    """Return the cell column whose median picks the displayed repeat. A storage
    cost headline reads its cell metric and per-node throughput reads whole-phase
    throughput because every repeat has the same node count. A bytes rate
    reads a cell that moved no bytes by its op rate, as `read_as` says. A missing
    headline or value reads the cell's rate. Raises nothing."""
    head = HEADLINE.get(cell.scenario)
    metric = cell.rate_metric if head is None else head.metric
    if head is not None and metric == "cost_p50_ns":
        metric = head.cell_metric
    metric = read_as(metric, [cell])
    column = {
        "rate_metric": cell.rate_metric,
        "throughput_per_node": "throughput_bps",
    }.get(metric, metric)
    return cell.rate_metric if getattr(cell, column) is None else column


def drawn_repeat(cell: CellRow, phases: Sequence[PhaseRow]) -> int:
    """Return the index of the first phase with the cell's lower median of
    `drawn_repeat_metric`. Pass the phases in `repeat_order`. Raises ValueError
    when no repeat has the cell's value."""
    column = drawn_repeat_metric(cell)
    return [getattr(p, column) for p in phases].index(getattr(cell, column).median)


def has_plan(summary: Summary) -> bool:
    """Return whether the report has a plan, as shown by its verdict."""
    return summary.verdict is not None


def report_input_notes(summary: Summary) -> list[str]:
    """Return what the report cannot show without a plan or a campaign, in that
    order. A campaign report needs neither sentence."""
    if summary.campaigns:
        return []
    notes = []
    if not has_plan(summary):
        notes.append(
            "No plan was given, so jobs that never ran, such as a whole placement, "
            "are not shown, and a missing cell has no known cause."
        )
    notes.append(
        "No campaign was given, so attempts that left no record, such as ones a "
        "later retry replaced, are not shown."
    )
    return notes


def by_pair(
    rows: Iterable[ComparisonRow], summary: Summary
) -> dict[tuple[str, str], list[ComparisonRow]]:
    """Return `rows` grouped by baseline and target, in the pair order of the text
    report's side-by-side tables, taken from all of `summary`'s `judged_rate`
    rows: a pair with a target outside `LOCAL_FS` before a pair of node-local
    targets, as the shared filesystem is what a study compares, then the pair that
    compares more workloads, then by baseline and target, the order of
    `comparisons`."""
    pairs: dict[tuple[str, str], list[ComparisonRow]] = {}
    for r in rows:
        pairs.setdefault((r.baseline, r.target), []).append(r)
    judged = Counter(
        (r.baseline, r.target) for r in summary.comparisons if judged_rate(r)
    )
    fs = {r.target_label: r.fs_type.split(",") for r in summary.runs}

    def local(pair: tuple[str, str]) -> bool:
        return all(f in LOCAL_FS for t in pair for f in fs.get(t, []))

    return dict(sorted(pairs.items(), key=lambda kv: (local(kv[0]), -judged[kv[0]])))


def targets(summary: Summary) -> dict[str, tuple[str, ...]]:
    """Return the parts of each target label, as `label_parts` gives them, in
    `--run` order then by label."""
    place = {name: i for i, name in enumerate(summary.run_names)}
    rows = sorted(
        summary.runs, key=lambda r: (place.get(r.run_name or "", 0), r.target_label)
    )
    parts = label_parts([(r.run_name, tuple(r.target_names)) for r in rows])
    return {r.target_label: each for r, each in zip(rows, parts)}


def target_names(summary: Summary) -> dict[str, str]:
    """Return the `short_names` of every target of `summary`, which the evidence
    page prints."""
    return short_names(targets(summary))


def short_names(labels: Mapping[str, Sequence[str]]) -> dict[str, str]:
    """Return the short name of each label. Shorten each of its entries on its
    own, keeping names of at most 24 characters whole, and join them with commas.
    Use the fewest trailing path parts that keep the labels distinct."""
    parts = {label: labels[label] for label in sorted(labels)}
    deepest = max((p.count("/") for ps in parts.values() for p in ps), default=0)
    for k in range(1, 1 + deepest):
        names = {
            label: ",".join(_short(p, k) for p in ps) for label, ps in parts.items()
        }
        if len(set(names.values())) == len(parts):
            return names
    return {label: label for label in parts}


def _short(label: str, k: int) -> str:
    """Return `label` whole when short, else its prefix and last `k` path parts."""
    if len(label) <= _SHORT or "/" not in label:
        return label
    head, _, path = label.partition(":") if ":" in label else ("", "", label)
    tail = "/".join(path.rstrip("/").split("/")[-k:])
    return f"{head}:…/{tail}" if head else f"…/{tail}"


OP_UNITS = {
    "data.read": "files/s",
    "data.write": "files/s",
    "coord.append": "appends/s",
    "coord.claim": "claims/s",
    "coord.lock": "updates/s",
    "coord.pingpong": "hand-offs/s",
    "coord.replace": "reads/s",
    "coord.visibility": "polls/s",
    "metadata.create": "creates/s",
    "metadata.delete": "deletes/s",
    "metadata.list": "listings/s",
    "metadata.mkdir": "dirs/s",
    "metadata.mkdir_tree": "dirs/s",
    "metadata.rename": "renames/s",
    "metadata.stat": "lookups/s",
    "swarm.eventlog": "records/s",
}
"""The op rate unit of each data, coordination, and metadata scenario, and of
`swarm.eventlog`, as its page names `ops_per_s` under "Reading the results". One
`data.read` or `data.write` op moves one whole file, one `metadata.list` op lists
a whole directory, and one `swarm.eventlog` op appends one record."""


PHASE_OP_UNITS = {
    ("data.read", "list"): "entries/s",
    ("metadata.stat", "open"): "opens/s",
    ("swarm.eventlog", "sync"): "flushes/s",
    ("swarm.eventlog", "seal"): "seals/s",
    ("swarm.eventlog", "poll"): "polls/s",
    ("swarm.eventlog", "query"): "reads/s",
    ("swarm.eventlog", "tail"): "reads/s",
    ("swarm.eventlog", "compact"): "merges/s",
}
"""The op rate unit of each phase whose op is not its scenario's `OP_UNITS` op, as
the scenario's `workload.phase_op_unit` says: one op of the `list` phase of
`data.read` stats one entry of the dataset, one op of the `open` phase of
`metadata.stat` opens and closes the shared file, the co-phases of
`swarm.eventlog` flush, seal, look at a manifest, or read a segment, and its phase
`compact` merges segments."""


HEADLINES: dict[tuple[str, str], str | None] = {
    (name, phase): metric
    for name, head in HEADLINE.items()
    for phase, metric in head.answers.items()
}
"""The `Headline.answers` of every benchmark, keyed by scenario and phase."""


def headline(scenario: str, phase: str, rate_metric: str) -> str | None:
    """Return the metric that leads phase `phase` of `scenario`: the
    `Headline.answers` entry that maps it, else `rate_metric`, the rate that
    judges it. None means no metric leads it, so it gets no answer clause,
    scaling table, or side-by-side row."""
    head = HEADLINE.get(scenario)
    if head is None or (key := head.answer_key(phase)) is None:
        return rate_metric
    return head.answers[key]


OP_NOUNS = {"data.read": "reads", "data.write": "writes", "fio.job": "IO requests"}
"""The noun of a count of ops where it differs from the op rate unit's. A rank
can read its files many times, so 240,925 ops of 2 files per rank are 240,925
reads. One fio op is one IO request."""


def op_noun(scenario: str, phase: str, meaning: OpMeaning) -> str:
    """Return the noun of a count of ops of `phase` of `scenario` whose records'
    op is `meaning`, such as `reads` for `data.read` or `creates` for
    `metadata.create`: its `PHASE_OP_UNITS` entry, else its `OP_NOUNS` entry,
    else its `op_unit`, less `/s`, each written for this build's op, so `ops`
    when `meaning` names another op or none. Raises nothing."""
    if not built_for(scenario, phase, meaning):
        return "ops"
    if (scenario, phase) not in PHASE_OP_UNITS and scenario in OP_NOUNS:
        return OP_NOUNS[scenario]
    return op_unit(scenario, phase, meaning).removesuffix("/s")


def op_unit(scenario: str, phase: str, meaning: OpMeaning) -> str:
    """Return the unit of the op rate of `phase` of `scenario` whose records'
    op is `meaning`: its `PHASE_OP_UNITS` entry, else its scenario's
    `OP_UNITS` entry, each written for this build's op, so only when `meaning`
    names that op, else `rate_label`, such as `IOPS`, `MD ops/s`, or
    `steps/s`. Raises nothing."""
    if not built_for(scenario, phase, meaning):
        return rate_label(scenario, phase)
    return (
        PHASE_OP_UNITS.get((scenario, phase))
        or OP_UNITS.get(scenario)
        or rate_label(scenario, phase)
    )


@cache
def installed_op(scenario: str, phase: str) -> str | None:
    """Return what one op of `phase` of `scenario` is in this build, its
    `workload.phase_op_unit` entry, else its `op_unit`, None for a scenario this
    build does not register."""
    if scenario not in REGISTRY:
        return None
    work = load_scenario(scenario).workload
    return work.phase_op_unit.get(phase, work.op_unit)


def this_build(scenario: str, phase: str) -> OpMeaning:
    """Return the `OpMeaning` of `phase` of `scenario` in records that this build
    writes, as a benchmark page states its unit, `missing` for a scenario this
    build does not register. Raises nothing."""
    if scenario not in REGISTRY:
        return OpMeaning(None, None, "missing")
    return op_meaning([(phase, load_scenario(scenario).workload)])


def built_for(scenario: str, phase: str, meaning: OpMeaning) -> bool:
    """Return whether the records' op `meaning` of `phase` of `scenario` is this
    build's op, the one the `OP_UNITS`, `PHASE_OP_UNITS`, and `OP_NOUNS` words
    describe. Raises nothing."""
    return meaning.op is not None and meaning.op == installed_op(scenario, phase)


def runs_meaning(
    summary: Summary, scenario: str, phase: str, cells: Iterable[str]
) -> OpMeaning:
    """Return the `OpMeaning` of `phase` of the records of `cells` that count as
    results, as `counts_as_result` picks them, a record of another scenario, as
    a neighbor job's is, naming none. Raises nothing."""
    keep = set(cells)
    return op_meaning(
        (phase, r.workload if r.scenario == scenario else None)
        for r in summary.runs
        if r.cell in keep and counts_as_result(r.selected, r.status)
    )


class OpMeaning(NamedTuple):
    """What one op of a phase is, as the `workload` of the records of the phase
    says: `op` and `synchronized` when every record names one op and one
    `synchronized`, else None for both, and `why` says why: `differs` when two
    records name different ones, `missing` when no record names one, and `some`
    when only some do, so the records of an older PRISM or scenario version are
    never given the op of a newer one."""

    op: str | None
    synchronized: bool | None
    why: Literal["", "differs", "missing", "some"]


def op_meaning(works: Iterable[tuple[str, WorkloadInfo | None]]) -> OpMeaning:
    """Return the `OpMeaning` of the records whose phase name and `workload`
    `works` holds, one pair per record, with None for a record that names no
    op of the phase's scenario. A phase's op is its `phase_op_unit` entry, else
    `op_unit`. Raises nothing."""
    named: set[tuple[str, bool]] = set()
    unnamed = False
    for phase, w in works:
        if w is None:
            unnamed = True
        else:
            named.add((w.phase_op_unit.get(phase, w.op_unit), w.synchronized))
    if len(named) > 1:
        return OpMeaning(None, None, "differs")
    if not named:
        return OpMeaning(None, None, "missing")
    if unnamed:
        return OpMeaning(None, None, "some")
    ((op, synchronized),) = named
    return OpMeaning(op, synchronized, "")


def unknown_meaning(m: OpMeaning, role: Role | None) -> str:
    """Return why the records of `m`, whose `op` is None, of a phase of `role`,
    name no one op, as `Op meaning differs between the records`. A neighbor
    job's record names the victim's op only. Raises nothing."""
    if m.why == "differs":
        return "Op meaning differs between the records"
    if role == "neighbor":
        return (
            "Op meaning not recorded: a neighbor job's record says what one op is "
            "for the victim's scenario only"
        )
    if m.why == "some":
        return "Op meaning not recorded in every record: some come from an older PRISM"
    return "Op meaning not recorded: the records come from an older PRISM"


FIO_LOG = "fio's 1 s bandwidth log"
"""What the pages call the seconds of a fio phase's `bytes_per_s`, which PRISM
sums from the 1 s bandwidth log of each fio job clone."""


def fio_log(
    bytes_per_s: Sequence[int], gap: str | None, wall_ns: int
) -> tuple[list[int], str]:
    """Return the full seconds of a fio phase of `wall_ns` from its `bytes_per_s`,
    as `SecondRow` keeps them, and why the pages draw no `FIO_LOG`, "" when it
    has a full second: `the phase is under 1 s`, else the phase's
    `throughput_steady_gap` `gap`, or `not recorded by this record's build` when
    that is null too, as in a record written before PRISM recorded it. Raises
    nothing."""
    seconds = list(bytes_per_s[: wall_ns // 10**9])
    if seconds:
        return seconds, ""
    if wall_ns < 10**9:
        why = "the phase is under 1 s"
    else:
        why = gap or "not recorded by this record's build"
    return [], f"{FIO_LOG} is not drawn: {why}"


def judging(c: CellRow | PhaseRow) -> str:
    """Return the rate that judges cell or phase `c`: a cell's `rate_metric`, or
    `rate_metric` of a phase's scenario and mean op."""
    if isinstance(c, CellRow):
        return c.rate_metric
    return rate_metric(c.scenario, c.bytes / c.ops if c.ops else None)


def metric_text(metric: str | None, v: float, unit: str) -> str:
    """Return value `v` of `metric` as the pages and the text report print it.
    `metric` is a `cells` field, such as `latency_p99_ns`, `throughput_bps`, or
    `ops_steady_per_s`, or the `rate` of a run page `Metric`, which is None for a
    latency. Use `unit` for op rates. Raise `KeyError` for an unknown metric."""
    name = (
        "latency"
        if metric is None
        else {
            "throughput": "throughput_bps",
            "ops": "ops_per_s",
            "per_op": "wire_per_op",
        }.get(metric, metric)
    )
    dimension = METRIC_DEFS[name].dimension
    if dimension == "ns":
        return dur(v)
    if dimension == "RPCs/op":
        return per_op(v)
    if dimension == "B/s":
        return bps(v)
    return op_rate(v, metric_unit(name, unit))


def rate_text(c: CellRow | PhaseRow, v: float, meaning: OpMeaning) -> str:
    """Return a rate `v` of cell or phase `c`, whose records' op is `meaning`, as
    `metric_text` gives the rate that `judging` picks, in bytes per second or in
    the `op_unit`, such as `creates/s` or `IOPS`."""
    return metric_text(judging(c), v, op_unit(c.scenario, c.phase, meaning))


def bps(v: float) -> str:
    """Return a rate in bytes per second with two decimals in the largest of B/s,
    kB/s, MB/s, GB/s, and TB/s that keeps it at 1 or more, so 290,000 B/s
    reads `290.00 kB/s`."""
    units = ("B/s", "kB/s", "MB/s", "GB/s", "TB/s")
    for power in range(len(units) - 1, 0, -1):
        if v >= 1000**power:
            return f"{v / 1000**power:.2f} {units[power]}"
    return f"{v:.2f} B/s"


def per_op(v: float) -> str:
    """Return a count per op with one decimal from 1, else with two significant
    digits, so 0.0023 RPCs per op do not read as 0.0."""
    return f"{v:,.1f}" if v >= 1 else f"{v:.2g}"


def transport_load(t: TransportDelta) -> tuple[float, float]:
    """Return the key that orders NFS transports by load: the backlog per send,
    then the requests outstanding per send, 0 for a mean the transport lacks."""
    return t.backlog_mean or 0.0, t.slots_mean or 0.0


def space_change(m: MountState) -> tuple[str, str]:
    """Return the rises of the free inodes and of the available bytes of mount `m`
    over its phase, each signed, or `?` without both statfs readings."""
    before, after = m.statfs_before, m.statfs_after
    if before is None or after is None:
        return "?", "?"
    space = after.avail_bytes - before.avail_bytes
    sign = "-" if space < 0 else "+"
    inodes = after.inodes_free - before.inodes_free
    return f"{inodes:+,}", sign + format_exact_size(abs(space))


def memory_max(cg: CgroupMemory) -> str:
    """Return the `memory.max` of cgroup `cg` after its phase, `max` for no limit in
    that cgroup, which inside a cgroup namespace does not show a limit above the
    namespace root."""
    if cg.memory_max_bytes is not None:
        return format_exact_size(cg.memory_max_bytes)
    if cg.cgroup_ns_root:
        return "max (namespace root: a limit above it is not visible)"
    return "max"


def dur(ns: float | None) -> str:
    """Return `format_duration(ns)`, or `-` for None."""
    return "-" if ns is None else format_duration(ns)


def _num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.2f}".rstrip("0")


def _count(n: float | str, noun: str) -> str:
    return f"{n} {noun}" if str(n) == "1" else f"{n} {noun}s"


def tick_label(ranks: int, nodes: int) -> str:
    """Return a scale tick, ranks over nodes times ranks per node, such as
    `8 ranks\\n2 nodes × 4`. Raises nothing."""
    return f"{_count(ranks, 'rank')}\n{_count(nodes, 'node')} × {_num(ranks / nodes)}"


def capacity_tick(level: float) -> str:
    """Return the tick of level `level` of an agents sweep, its agents per node
    over its placement, such as `64/node\\n1r·1n`, since the summary sweeps
    agents only on 1 rank on 1 node. Raises nothing."""
    return f"{_num(level)}/node\n1r·1n"


def capacity_sweeps(
    surface: Sequence[CapacitySurfaceRow],
    scaling: Sequence[AgentScalingRow],
    here: Collection[str],
    sweep: Literal["agents", "nodes"] = "agents",
) -> list[tuple[CapacitySurfaceRow, AgentScalingRow]]:
    """Return each `sweep` sweep of the `capacity_surface` rows `surface` with
    a level whose cell id is in `here`, an agents sweep only with 3 or more
    tested levels, beside the `agent_scaling` row of `scaling` it gathers: the
    sweeps that the capacity charts of the Dossier and the run page draw.
    Raises nothing."""
    return [
        (row, a)
        for row, a in zip(surface, scaling, strict=True)
        if row.sweep == sweep
        and (sweep == "nodes" or len(row.levels) >= 3)
        and any(lvl.cell in here for lvl in row.levels)
    ]


def capacity_value(metric: str, s: SurfaceLevel, lvl: ScalingLevel) -> Aggregate | None:
    """Return `metric` at one level of a capacity sweep, its `capacity_surface`
    level `s` beside its `agent_scaling` level `lvl`: the surface's number, or
    for `efficiency` the slowdown rule's. Raises nothing."""
    if metric == "efficiency":
        return lvl.efficiency
    if metric == "latency_p50_ns":
        return s.p50_ns
    if metric == "latency_p99_ns":
        return s.p99_ns
    return s.ops_per_s_per_node


Ring = Literal["slow", "failing", "mixed"]
"""The ring of a capacity mark: a shared sweep's first slow level, its first
failing level when that level failed only on `summary.DEFECT_TESTS`, or a
mixed level."""


def capacity_ring(
    row: CapacitySurfaceRow, a: AgentScalingRow, level: int
) -> Ring | None:
    """Return the ring of level `level` of the sweep `row`, judged in `a`: `slow`
    at a shared sweep's first slow level, `failing` there instead when that level
    failed only on a defect, as `summary.defect_tests` decides, `mixed` at each
    mixed level its scan reached, else None, and None on a node-local control.
    Raises nothing."""
    if row.role == "node-local control":
        return None
    if level == a.first_slow:
        return "failing" if defect_tests(a) else "slow"
    return "mixed" if level in a.mixed else None


CONFOUND_WORDS = {
    "node_facts.cpu_model": "CPU model",
    "node_facts.cpus": "CPU count",
    "node_facts.kernel": "kernel",
    **{key: f"client module {name}" for name, key in MODULES_KEYS.items()},
    "ranks.nodes": "hosts",
    "ranks.world_size": "rank count",
    "tool.platform": "platform",
    "scenario_version": "benchmark version",
}
"""How a page names each client key of `comparisons.confounds`, such as `CPU
model`; a key without an entry, such as a mount option, keeps its name."""


CheckState = Literal["broken", "inconclusive", "info", "unchecked", "held"]
"""The state of one property's checks: a promised violation, a promised
timeout without one, an unpromised violation or timeout only, every check
held, or no check judged an event."""

CheckGlyph = Literal["✕", "!", "ⓘ", "✓", "?"]

CHECK_GLYPHS: dict[CheckState, CheckGlyph] = {
    "broken": "✕",
    "inconclusive": "!",
    "info": "ⓘ",
    "held": "✓",
    "unchecked": "?",
}
"""The one glyph of each check state on every page, from worst to best, the
order a row or rail takes the worst of its cells by. A promised timeout reads
`!`, apart from a violation's `✕`: both fail the `POSIX promises held` gate,
but a timeout shows no violation."""


def outcome_note(count: int, total: int, noun: str, outcome: str) -> str | None:
    """Return the one sentence a page prints about a limit or a cause, from an
    outcome count of the records, such as `2 of 60 polls did not see the new
    state within the 90 s timeout`, or None when `count` is 0, so no page names a
    limit that no record reached. Raises nothing."""
    if not count:
        return None
    return f"{count:,} of {total:,} {noun} {outcome}"


def judged_rate(r: ComparisonRow) -> bool:
    """Whether `r` compares the metric that leads its workload, the `headline` of
    the scenario its `cell_label` starts with, such as IOPS for a 4 KiB fio
    section or the op latency p50 of `coord.replace`. A plan criterion on another
    rate, such as `throughput_steady_bps`, adds a second rate row for the
    workload, and counts of workloads skip it, as they skip every row of a phase
    that no metric leads."""
    scenario = r.cell_label.split(" ")[0]
    return r.metric == headline(scenario, r.phase, r.rate_metric)


def side_workload(r: ComparisonRow) -> str:
    """Return the workload of `r` as its side-by-side row names it: its cell label
    and phase, then `latency p50` when `r` compares the p50, such as
    `coord.replace ranks=2 replace latency p50`. Raises nothing."""
    p50 = " latency p50" if r.metric == "latency_p50_ns" else ""
    return f"{r.cell_label} {r.phase}{p50}"


def side_cells(
    r: ComparisonRow, summary: Summary, shared: Collection[str]
) -> list[str]:
    """Return the nine cells that follow the workload in the side-by-side row of
    `r`, a `comparisons` row of `summary`: the baseline's median, `<min> to
    <max>`, and repeats, the target's, the `ratio_text`, its `side_confounds`
    outside `shared` joined by `, `, `-` for none, and each side's reasons, then
    its cell's `failed_repeats` and `attempt_words`, `-` when neither side has a
    reason. Numbers read as `metric_text` gives `r.metric` in the `op_unit` of
    the row's scenario and phase, as both sides' records name its op. A range
    gives its unit once when both ends have it, such as `1.20 to 1.35 GB/s`, and
    both units otherwise, such as `500.00 kB/s to 1.00 MB/s`. Raises `KeyError`,
    as `metric_text` does, when `r.metric` has no `METRIC_DEFS` row, but every
    headline metric has one, so no row that `judged_rate` keeps raises."""
    sides = []
    for label, why, cell, repeats in (
        (r.baseline, r.baseline_reasons, r.baseline_cell, r.baseline_repeats),
        (r.target, r.target_reasons, r.target_cell, r.target_repeats),
    ):
        records = [x for x in summary.runs if x.cell == cell]
        failed = failed_repeats(records, repeats)
        attempts = attempt_words(
            summary.attempts, attempt_keys(summary.attempts, records)
        )
        sides.append((label, [*why, *(w for w in (failed, attempts) if w is not None)]))
    reasons = "; ".join(f"{t}: {', '.join(why)}" for t, why in sides if why)
    scenario = r.cell_label.split(" ")[0]
    meaning = runs_meaning(summary, scenario, r.phase, (r.baseline_cell, r.target_cell))
    fmt = partial(metric_text, r.metric, unit=op_unit(scenario, r.phase, meaning))

    def spread(low: float, high: float) -> str:
        lo, hi = fmt(low), fmt(high)
        number, _, unit = lo.partition(" ")
        return f"{number if hi.partition(' ')[2] == unit else lo} to {hi}"

    others = [c for c in side_confounds(r, summary) if c not in shared]
    return [
        fmt(r.baseline_median),
        spread(r.baseline_min, r.baseline_max),
        str(r.baseline_repeats),
        fmt(r.target_median),
        spread(r.target_min, r.target_max),
        str(r.target_repeats),
        ratio_text(r.ratio),
        ", ".join(others) or "-",
        reasons or "-",
    ]


def replication_cells(r: ReplicationRow) -> list[str]:
    """Return the cells of the replication row `r` between its metric and its
    state: its median in each campaign, its ratio and band as factors, such as
    `1.10x`, and its pooled median, `-` for a None. A rate reads in the unit
    that `rate_label` gives its scenario and phase, a byte rate in GB/s, and a
    latency as `dur` gives it. Raises nothing, since every `ReplicationMetric`
    has a `METRIC_DEFS` row."""
    unit = metric_unit(r.metric, rate_label(r.scenario, r.phase))

    def value(v: float | None) -> str:
        if v is None:
            return "-"
        if unit == "B/s":
            return format_rate(v)[0]
        if unit == "ns":
            return dur(v)
        return format_op_rate(v, unit)

    def factor(log: float | None) -> str:
        return "-" if log is None else f"{math.exp(log):.2f}x"

    medians = [value(m) for m in r.medians]
    return [*medians, factor(r.log_ratio), factor(r.band), value(r.pooled_median)]


READ_PATTERNS: dict[str, tuple[str, dict[str, str]]] = {
    "swarm.board": ("check", {**BOARD_METHODS, "size": "stat poll"}),
    "coord.visibility": ("poll", POLL_METHODS),
}
"""How the readers of a poll benchmark look for the new state: by benchmark, the
param that picks it and the word of each of its values. Each word is the
record's `stale_read.method` for that value, except `stat poll` for
`swarm.board`'s `stat`, which would read as the stat of a new name that
`coord.visibility` calls `name stat`."""


def timeout_s(benchmark: str, params: Mapping[str, Any]) -> float:
    """Return the `timeout_s` of a poll benchmark's cell with `params`, its
    scenario's default when a record predates the param. Raises nothing."""
    default = load_scenario(benchmark).Params.model_fields["timeout_s"].default
    return float(params.get("timeout_s", default))


def censored(stat: str, timeout: float) -> str:
    """Return how a per-repeat delay percentile reads when a repeat's timed-out
    polls hold its rank, such as `p99 > 120 s in a repeat`: that repeat saw
    nothing new by the timeout at that rank, so no median over repeats bounds
    it. Raises nothing."""
    return f"{stat} > {timeout:g} s in a repeat"


def delay_gap(
    benchmark: str, row: CellRow, params: Mapping[str, Any], stat: LadderStat
) -> str:
    """Return why poll benchmark cell `row`, of params `params`, has no
    per-repeat delay `stat`: `censored` words it when a repeat's timed-out polls
    hold its rank, else it names the polls a repeat needs, such as `p99 n/a ·
    needs 100 polls a repeat`. Raises nothing."""
    if stat in (row.delay_repeat_censored or []):
        return censored(stat, timeout_s(benchmark, params))
    return f"{stat} n/a · needs {PERCENTILE_FLOORS[stat][1]} polls a repeat"


def pattern_lines(
    benchmark: str, cells: Sequence[tuple[CellRow, Mapping[str, Any]]]
) -> list[str]:
    """Return the read-pattern lines of a poll benchmark's `cells`, each a cell
    row and its params: one line per target and per rank layout and set of the
    other params under which two or more `READ_PATTERNS` ran, such as `swarm.board
    read patterns on shared_a: reopen p50 8.00 ms, p99 9.00 ms, 0 of 300 first
    reads stale; stat poll p50 3.00 s, p99 3.10 s, 300 of 300 first reads stale
    (observation delay upper bound, reader clock)`, one clause per pattern in
    the order of `cells`. The delays are the medians over repeats of each
    repeat's p50 and p99 delay, a censored one as `censored` words it and one
    under its floor left out. A target with several such sets names each line's
    by the rank layout and params in which they differ, such as `on shared_a at
    2r·2n · placement same_node`. Raises nothing."""
    if benchmark not in READ_PATTERNS:
        return []
    param, words = READ_PATTERNS[benchmark]
    # The rank layout keys a set beside the params, never among them, since
    # swarm.board has a `placement` param of its own.
    groups: dict[
        tuple[str, str, tuple[tuple[str, str], ...]],
        dict[str, tuple[CellRow, Mapping[str, Any]]],
    ] = {}
    for row, params in cells:
        word = words.get(params.get(param, ""))
        if row.phase != "visibility" or row.first_try_stale is None or word is None:
            continue
        place = f"{row.world_size}r·{row.num_nodes}n"
        rest = tuple((k, str(v)) for k, v in sorted(params.items()) if k != param)
        groups.setdefault((row.target_label, place, rest), {})[word] = (row, params)
    lines = []
    for (target, place, rest), found in sorted(groups.items()):
        if len(found) < 2:
            continue
        others = [
            (p, dict(items))
            for (t, p, items), mine in groups.items()
            if t == target and len(mine) > 1
        ]
        where = [place] if len({p for p, _ in others}) > 1 else []
        where += [f"{k} {v}" for k, v in rest if len({o.get(k) for _, o in others}) > 1]
        clauses = [
            _pattern_clause(benchmark, word, *cell) for word, cell in found.items()
        ]
        on = f"on {target}" + (f" at {' · '.join(where)}" if where else "")
        lines.append(
            f"{benchmark} read patterns {on}: {'; '.join(clauses)} "
            "(observation delay upper bound, reader clock)"
        )
    return lines


def _pattern_clause(
    benchmark: str, word: str, row: CellRow, params: Mapping[str, Any]
) -> str:
    """Return the clause of one read pattern's cell in a `pattern_lines` line."""
    found = []
    for stat in ("p50", "p99"):
        value = getattr(row, f"delay_repeat_{stat}_ns")
        if stat in (row.delay_repeat_censored or []):
            found.append(censored(stat, timeout_s(benchmark, params)))
        elif value is not None:
            found.append(f"{stat} {dur(value.median)}")
    found.append(f"{row.first_try_stale:,} of {row.polls:,} first reads stale")
    return f"{word} {', '.join(found)}"


class SideTable(NamedTuple):
    """The side-by-side table of one baseline and target pair, as the text report
    prints it and the compare page draws it: its caption, its column names, and
    its rows, each the workload, then its nine `side_cells`."""

    caption: str
    columns: list[str]
    rows: list[list[str]]


def side_table(
    baseline: str, target: str, rows: Sequence[ComparisonRow], summary: Summary
) -> SideTable:
    """Return the `SideTable` of the `baseline` and `target` pair over its `rows`
    of `summary`, in order, each named by `side_workload`. With two or more rows,
    the `side_confounds` that every row has are named once, in the caption
    `<baseline> and <target>, confounds on every row: <confounds>`, and each row's
    confounds column, headed `other confounds`, holds the rest. Otherwise the
    caption is `<baseline> and <target>` and the column is headed `confounds`.
    Raises `KeyError` as `side_cells` does."""
    shared: list[str] = []
    if len(rows) > 1:
        first, *rest = (side_confounds(r, summary) for r in rows)
        shared = [c for c in first if all(c in other for other in rest)]
    caption = f"{baseline} and {target}"
    if shared:
        caption += f", confounds on every row: {', '.join(shared)}"
    columns = ["workload"]
    columns += [
        f"{t} {c}"
        for t in (baseline, target)
        for c in ("median", "min to max", "repeats")
    ]
    columns += ["ratio", "other confounds" if shared else "confounds", "reasons"]
    body = [[side_workload(r), *side_cells(r, summary, shared)] for r in rows]
    return SideTable(caption, columns, body)


def failed_repeats(runs: Iterable[RunRow], repeats: int) -> str | None:
    """Return the caveat of a cell with `repeats` repeats that count, whose
    other records are `runs`: `<k> of <n> repeats failed: <kinds>` when k of
    the selected ones failed, their error kinds sorted and joined by `, `,
    `error` for one without a kind, else None. Raises nothing."""
    failed = [x for x in runs if x.selected and x.status == "failed"]
    if not failed:
        return None
    kinds = sorted({x.error_kind.value if x.error_kind else "error" for x in failed})
    total = len(failed) + repeats
    return f"{len(failed)} of {total} repeats failed: {', '.join(kinds)}"


AttemptKey = tuple[str, str, int]
"""The campaign, job id, and attempt number of an `AttemptRow`."""


def attempt_key(attempt: AttemptRow) -> AttemptKey:
    """Return the `AttemptKey` of `attempt`. Raises nothing."""
    return attempt.campaign, attempt.job_id, attempt.attempt


def attempt_keys(
    attempts: Iterable[AttemptRow],
    runs: Iterable[RunRow],
    missing: Iterable[Mapping[str, Any]] = (),
) -> set[AttemptKey]:
    """Return the keys of the attempts that `runs` or the `missing_jobs` entries
    `missing` name, for `attempt_words`. A run of other work names none. An
    attempt with `records` is named by a run it lists and by an entry of its job
    id and target that lists the same records. An attempt without `records` is
    named by a run or an entry of its job id and target label. Raises nothing."""
    ids: set[str] = set()
    pairs: set[tuple[str, str | None]] = set()
    for r in runs:
        if r.job_id is not None and r.wrong_work is None:
            ids.add(r.run_id)
            pairs.add((r.job_id, r.target_label))
    listed: set[tuple[str, str | None, tuple[str, ...]]] = set()
    for m in missing:
        pairs.add((m["job_id"], m["target"]))
        if "records" in m:
            listed.add((m["job_id"], m["target"], tuple(m["records"])))
    return {
        attempt_key(a)
        for a in attempts
        if (
            (a.job_id, a.target_label) in pairs
            if a.records is None
            else (
                not ids.isdisjoint(a.records)
                or (a.job_id, a.target_label, tuple(a.records)) in listed
            )
        )
    }


def attempt_words(
    attempts: Iterable[AttemptRow], keys: Collection[AttemptKey]
) -> str | None:
    """Count the attempts whose `attempt_key` is in `keys`. Use `attempt_doubt`
    to count lost attempts first and unknown outcomes second. Join nonzero
    counts with `, ` and use singular words for one. Return None when both
    counts are zero. Raises nothing."""
    lost = unknown = 0
    for row in attempts:
        if attempt_key(row) in keys:
            doubt = attempt_doubt(row.outcome)
            lost += doubt == "lost"
            unknown += doubt == "unknown"
    words = []
    if lost:
        words.append(f"{lost} lost attempt{'s' if lost != 1 else ''}")
    if unknown:
        words.append(
            f"{unknown} attempt{'s' if unknown != 1 else ''} of unknown outcome"
        )
    return ", ".join(words) or None


_PATH = re.compile(r"(?:/[^\s:,;'\"]+)+")
"""A path in an error message: `/`-led parts up to a space, colon, comma,
semicolon, or quote."""


def masked(message: str) -> str:
    """Return `message` with each path and each run of digits masked, so the
    messages of one failure that differ only in a file, a count, or a rank,
    such as `publisher 4 has no evaluator` and `publisher 6 has no evaluator`,
    read alike. Raises nothing."""
    return re.sub(r"\d+", "#", _PATH.sub("/…", message))


class CheckVerdict(NamedTuple):
    """The state of some `semantics` rows and the counts of the rows that decide
    it, as `check_verdict` returns them."""

    state: CheckState
    promised: bool
    checked: int
    violations: int
    timed_out: int
    split: CheckCounts

    @property
    def calls(self) -> Mapping[str, int]:
        """The calls summed over the rows that count them, empty without any."""
        return self.split.calls

    def counts(self) -> str:
        """Return the violations as `CheckCounts.text` words `split`,
        `<violations> of <checked>` when no row counts its calls, as the issues
        register words them. Raises nothing."""
        return self.split.text()


def check_verdict(rows: Sequence[SemanticsRow]) -> CheckVerdict:
    """Return the verdict of `rows`: `broken` when a promised row has a
    violation, `inconclusive` when a promised row timed out and none broke,
    `info` when only unpromised rows violated or timed out, `unchecked` when
    the promised rows (every row, without promised rows) checked nothing, else
    `held`, with the counts of the promised rows, of every unpromised row for
    `info`, so the repeats whose checks held count too, or of every row without
    promised rows. An unpromised event never breaks a promise or makes it
    inconclusive. `split` is those rows' `check_counts`. Raises nothing."""
    promised = [r for r in rows if r.promised]
    loose = [r for r in rows if not r.promised]
    counted = promised or list(rows)
    state: CheckState
    if any(r.violations for r in promised):
        state = "broken"
    elif any(r.timed_out for r in promised):
        state = "inconclusive"
    elif any(r.violations or r.timed_out for r in loose):
        state, counted = "info", loose
    else:
        state = "held" if sum(r.checked for r in counted) else "unchecked"
    return CheckVerdict(
        state=state,
        promised=bool(promised) and state != "info",
        checked=sum(r.checked for r in counted),
        violations=sum(r.violations for r in counted),
        timed_out=sum(r.timed_out for r in counted),
        split=check_counts(counted),
    )


def control_cell(params: Mapping[str, Any]) -> bool:
    """Return whether a `coord.visibility` cell with `params` is a control of its
    checker: a `touch` or a `nested_create` leaves the mtime of the directory a
    `dir_mtime` poll watches as it was, so the poll never sees it, by design.
    Raises nothing."""
    return params.get("poll") == "dir_mtime" and params.get("event") in (
        "touch",
        "nested_create",
    )


_PAIRINGS = {
    "cross_node": "cross-node pairs",
    "same_node": "same-node pairs",
    "fan_out": "fan-out herd",
    "fan_in": "fan-in inbox",
}
"""How a messaging line names each `pairing` of `coord.visibility`."""


class Messaging(NamedTuple):
    """One `coord.visibility` cell as the messaging lines give it, each field as
    it prints but the counts. `lost_wakeups` is None outside `poll=dir_mtime`."""

    target: str
    layout: str
    event: str
    pattern: str
    cadence: str
    polls: int
    first_try_stale: int
    p50: str
    p99: str
    max: str
    storage: str
    lost_wakeups: int | None
    timeouts: int
    control: bool


def messaging(row: CellRow, params: Mapping[str, Any]) -> Messaging | None:
    """Return the messaging fields of the cell `row` with `params`, from that cell
    alone, or None unless it is a `coord.visibility` cell with pooled polls. The
    layout is the ranks and nodes, the pairing, and the pollers per rank above 1.
    A delay percentile that `delay_censored` names reads `> <timeout_s> s`, one
    that too few polls give `n/a`. The cadence is `continuous` at
    `poll_interval_ms` 0, else `every <interval> (wait p50 <cadence_wait>)`.
    `storage` is the p99 of `missed_by`, its max below the 100 seen polls a p99
    needs, or `n/a` when the cell has neither. Raises nothing."""
    if (
        row.scenario != "coord.visibility"
        or row.polls is None
        or row.first_try_stale is None
        or row.timeouts is None
    ):
        return None
    p = VisibilityParams.model_construct().model_dump(mode="json") | dict(params)

    def na(ns: int | None) -> str:
        return "n/a" if ns is None else format_duration(ns)

    def delay(stat: str, ns: int | None) -> str:
        if stat in (row.delay_censored or []):
            return f"> {p['timeout_s']:g} s"
        return na(ns)

    layout = f"{row.world_size}r·{row.num_nodes}n {_PAIRINGS[p['pairing']]}"
    if p["pollers_per_rank"] > 1:
        layout += f", {p['pollers_per_rank']} pollers/rank"
    cadence = "continuous"
    if p["poll_interval_ms"]:
        cadence = f"every {format_duration(p['poll_interval_ms'] * 10**6)}"
        cadence += f" (wait p50 {na(row.cadence_wait_p50_ns)})"
    storage = "n/a"
    if row.missed_by_p99_ns is not None:
        storage = f"p99 {format_duration(row.missed_by_p99_ns)}"
    elif row.missed_by_max_ns is not None:
        storage = f"max {format_duration(row.missed_by_max_ns)}"
    return Messaging(
        target=row.target_label,
        layout=layout,
        event=p["event"],
        pattern=POLL_METHODS[p["poll"]],
        cadence=cadence,
        polls=row.polls,
        first_try_stale=row.first_try_stale,
        p50=delay("p50", row.delay_p50_ns),
        p99=delay("p99", row.delay_p99_ns),
        max=delay("max", row.delay_max_ns),
        storage=storage,
        lost_wakeups=row.lost_wakeups if p["poll"] == "dir_mtime" else None,
        timeouts=row.timeouts,
        control=control_cell(p),
    )


def messaging_lines(cells: Sequence[tuple[CellRow, Mapping[str, Any]]]) -> list[str]:
    """Return one answer line per `messaging` cell of `cells`, each a cell row and
    its params, in their order, such as `coord.visibility: create seen by open on
    nfs at 2r·2n cross-node pairs: 180 of 200 polls stale on the first try; delay
    p50 2.10 s, p99 3.40 s; cadence continuous; storage added p99 3.30 s`, then
    `; <n> lost wake-ups` under `poll=dir_mtime`, `; <n> timed out` when a poll
    timed out, and `; control: never seen by design` for a `control_cell`.
    Raises nothing."""
    lines = []
    for row, params in cells:
        m = messaging(row, params)
        if m is None:
            continue
        line = (
            f"coord.visibility: {m.event} seen by {m.pattern} on {m.target} at "
            f"{m.layout}: {m.first_try_stale:,} of {m.polls:,} polls stale on the "
            f"first try; delay p50 {m.p50}, p99 {m.p99}; cadence {m.cadence}; "
            f"storage added {m.storage}"
        )
        if m.lost_wakeups is not None:
            line += f"; {_count(f'{m.lost_wakeups:,}', 'lost wake-up')}"
        if m.timeouts:
            line += f"; {m.timeouts:,} timed out"
        if m.control:
            line += "; control: never seen by design"
        lines.append(line)
    return lines


def mode_text(row: CellRow, params: Mapping[str, Any]) -> str | None:
    """Return what the mode of the cell `row` with `params` did, which its
    answer clause does not say, or None for a cell of no such mode:
    `revisit every <s> s: wire ops per lookup <n>; late <n>; bridge <ns>` for
    a revisit cell, its `wire_per_op` median `unknown` without one, `index
    <index>, <matched> of <entries> entries matched` for a status cell,
    `herd makespan p50 <ns>` for a herd cell, and `reads <read_fraction> of
    each file in <range> ranges, <access> order` for a `read-<size>` cell of a
    `data.read` of sparse reads, the range being `range_bytes`, else
    `block_size`. Raises nothing."""
    if row.revisit_interval_s is not None:
        wire = "unknown" if row.wire_per_op is None else per_op(row.wire_per_op.median)
        return (
            f"revisit every {row.revisit_interval_s:g} s: wire ops per lookup "
            f"{wire}; late {row.revisit_late:,}; bridge {dur(row.revisit_bridge_ns)}"
        )
    if row.index_entries is not None:
        return (
            f"index {params['index']}, {row.index_matched:,} of "
            f"{row.index_entries:,} entries matched"
        )
    if row.herd_makespan_p50_ns is not None:
        return f"herd makespan p50 {dur(row.herd_makespan_p50_ns)}"
    if row.scenario != "data.read" or not row.phase.startswith("read-"):
        return None
    p = DataReadParams.model_construct(**params)
    if not p.sparse:
        return None
    step = format_exact_size(p.range_bytes or p.block_size)
    return f"reads {p.read_fraction:g} of each file in {step} ranges, {p.access} order"


def race_text(row: CellRow | FailedPhaseRow) -> str | None:
    """Return the rename race counts of a `coord.replace` cell or failed phase,
    such as `113 of 1,087,342 lookups found the name missing, 1.04e-4 [8.56e-5,
    1.25e-4] at 95% if lookups are independent`, the share with its
    `crosscheck.share_bounds`, or `< 4.05e-6 at 95% if lookups are independent`
    when none did, then `, <n> got a stale file handle` when any did, or None
    when the row has no counts or no lookup, which gives no share. The bounds
    treat each lookup as an independent trial, which lookups that share a
    reader or a client cache need not be. Raises nothing."""
    if not row.replace_lookups or row.replace_missing is None:
        return None
    text = (
        f"{row.replace_missing:,} of {row.replace_lookups:,} lookups found the name "
        f"missing, {share_text(row.replace_missing, row.replace_lookups)} at 95% "
        "if lookups are independent"
    )
    if row.replace_estale:
        text += f", {row.replace_estale:,} got a stale file handle"
    return text


def record_plane_text(row: RecordPlaneRow) -> str:
    """Return the record plane of a `swarm.eventlog` cell in words, from the
    medians over its repeats of `row`: the records per second per node with the
    writers and their nodes, the append latency, the seals with their latency,
    the tail read latency under `consume=tail`, the consumers' poll and its
    interval with the seal-to-consume delay p50 and p99 and the largest clock
    error of any repeat, or `no consumers`, then the NFS WRITE and COMMIT calls per record
    when the records count them, such as `10,000 records/s per node from 14
    writers on 2 nodes; append p50 4.00 µs, p99 40.0 µs; 2,000 seals, p50 12.0
    ms, p99 40.0 ms; consumers stat every 100 ms: seal-to-consume delay p50 3.00
    s, p99 6.00 s (upper bounds, clock error up to 200 µs); 0.0025 WRITE and
    0.0005 COMMIT calls per record`. A latency quantile that too few ops give is
    left out, a delay of a repeat with a seal bounded below 0 reads `unknown,
    clock offsets out of bounds` with the most such seals of any repeat, a delay
    quantile that some repeat censored reads `censored`, and a delay with
    neither quantile reads `too few seals for a delay quantile`. Raises
    nothing."""
    rate = op_rate(row.records_per_s_per_node.median, "records/s")
    writers = f"{_count(row.writers, 'writer')} on {_count(row.writer_nodes, 'node')}"
    parts = [f"{rate} per node from {writers}"]
    if append := _quantiles((("p50", row.append_p50_ns), ("p99", row.append_p99_ns))):
        parts.append(f"append {append}")
    seals = _count(f"{row.seals.median:,.0f}", "seal")
    if timed := _quantiles((("p50", row.seal_p50_ns), ("p99", row.seal_p99_ns))):
        seals += f", {timed}"
    parts.append(seals)
    if tail := _quantiles((("p50", row.tail_p50_ns), ("p99", row.tail_p99_ns))):
        parts.append(f"tail reads {tail}")
    parts.append(_delay_text(row))
    if (w := row.writes_per_record) and (c := row.commits_per_record):
        parts.append(
            f"{per_op(w.median)} WRITE and {per_op(c.median)} COMMIT calls per record"
        )
    return "; ".join(parts)


def _delay_text(row: RecordPlaneRow) -> str:
    if not row.consumers:
        return "no consumers"
    every = (
        f"consumers {row.poll} every {format_duration(row.poll_interval_ms * 10**6)}"
    )
    if row.unbounded and row.unbounded.max:
        seals = _count(f"{row.unbounded.max:,.0f}", "seal")
        return (
            f"{every}: seal-to-consume delay unknown, clock offsets out of bounds "
            f"({seals} bounded below 0)"
        )
    delays = _quantiles(
        (("p50", row.delay_p50_ns), ("p99", row.delay_p99_ns)), row.delay_censored
    )
    if not delays:
        return f"{every}, too few seals for a delay quantile"
    err = format_duration(row.clock_err_max_ns.max)
    return f"{every}: seal-to-consume delay {delays} (upper bounds, clock error up to {err})"


def _quantiles(
    values: Iterable[tuple[str, Aggregate | None]], censored: Collection[str] = ()
) -> str:
    """Return each quantile of `values` as its name and median duration, or as
    `<name> censored` when `censored` names it, joined by commas, leaving out
    one that is None."""
    words = []
    for name, a in values:
        if name in censored:
            words.append(f"{name} censored")
        elif a is not None:
            words.append(f"{name} {format_duration(a.median)}")
    return ", ".join(words)


def one_host(placed: Iterable[tuple[int, int]]) -> bool:
    """Return whether each check of `placed`, `(hosts, checked)` pairs, that
    judged an event ran in a record on one host, by `summary.host_count`. Ranks
    on one host share one client and every POSIX property is between clients,
    so a property that held there reads `held on one host` on every page.
    Raises nothing."""
    return all(hosts == 1 for hosts, checked in placed if checked)
