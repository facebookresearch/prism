# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Render run records, and a plan's verdict on them, as the text tables and the
JSON document `prism report` prints, and a run summary as the answers and the
side-by-side tables of compared targets that open the text report."""

from __future__ import annotations

import statistics
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from prism_bench.crosscheck import mode_note, share_text
from prism_bench.dashboard.common import (
    by_pair,
    dur,
    judged_rate,
    memory_max,
    messaging,
    one_host,
    op_meaning,
    op_noun,
    per_op,
    replication_cells,
    sbatch_cell,
    side_table,
    space_change,
    transport_load,
)
from prism_bench.dashboard.explorer import ExplorerCell, ExplorerRun, build_explorer
from prism_bench.dashboard.run_page import run_benchmarks
from prism_bench.disclosure import Disclosure, text_rows
from prism_bench.measure import SpanKind
from prism_bench.plan.evaluate import (
    CriterionResult,
    PlanVerdict,
    Verdict,
    check_state,
)
from prism_bench.plan.expand import HAZARD_SCENARIOS
from prism_bench.record import (
    ClientCounters,
    DirectionRecord,
    MountState,
    NeighborEffect,
    NodeCounters,
    Pass,
    PerRankRecord,
    PhaseHazards,
    PhaseRecord,
    Role,
    RunRecord,
    SemanticsCheck,
    SlowOpRecord,
    TeardownState,
    TransportDelta,
    call_misses,
    nfs_state,
)
from prism_bench.replication import NoiseDoc
from prism_bench.storage.faults import fault_counts, unjudged_text
from prism_bench.summary import (
    _MAX_TABLE_NODES,
    LOOP_NOTE,
    AgentCostRow,
    AgentScalingRow,
    Aggregate,
    CampaignRow,
    CapacitySurfaceRow,
    CellRow,
    FailedPhaseRow,
    LeadMapRow,
    ReplicationRow,
    Summary,
    SurvivorshipRow,
    XcheckRow,
    _shown_nodes,
    _shown_nodes_text,
    counts_as_result,
    criteria_columns,
    criteria_outcome,
    criterion_cells,
    hazard_clause,
    hazard_witness,
    host_count,
    lead_answer,
    loop_sheet,
    node_rates,
    phase_scenario,
    phase_scope,
    rate_label,
    record_caveats,
    several_targets,
    slow_node,
)
from prism_bench.units import format_op_rate, format_rate, latency_text, op_rate

_PHASE_COLUMNS = [
    "scenario",
    "phase",
    "ranks",
    "GB/s",
    "GiB/s",
    "ops/s",
    "p99",
    "timing",
    "status",
]
_LOOP_COLUMNS = ["plane", "requirement", "cell", "observed", "verdict"]
_MESSAGING_COLUMNS = [
    "target",
    "layout",
    "event",
    "pattern",
    "cadence",
    "polls",
    "first_stale",
    "p50",
    "p99",
    "max",
    "storage_added",
    "lost_wakeups",
    "timeouts",
    "note",
]
_RACE_COLUMNS = [
    "target",
    "cell",
    "repeats",
    "lookups",
    "missing",
    "estale",
    "torn",
    "older",
    "missing (95%, independent)",
    "first missing",
]
_SEMANTICS_COLUMNS = [
    "scenario",
    "fs_type",
    "property",
    "promised",
    "checked",
    "violations",
    "storage errors",
    "result",
    "misses by call",
]
_PLANE_COLUMNS = [
    "target",
    "cell",
    "repeats",
    "rate per node",
    "append p99",
    "seal p99",
    "delay p50",
    "delay p99",
    "seen/censored/unseen",
    "WRITE/record",
    "COMMIT/record",
]
_HAZARD_COLUMNS = ["scenario", "phase", "hazard", "outcome", "witness"]
_REVISIT_COLUMNS = [
    "phase",
    "rounds",
    "due",
    "done",
    "late",
    "response p50",
    "response p99",
    "bridge",
]
_TARGET_COLUMNS = ["phase", "target", "bytes", "GB/s"]
_NODE_COLUMNS = [
    "phase",
    "node",
    "bytes",
    "GB/s",
    "class",
    "target",
    "rpc_retrans",
    "queue_mean",
    "rtt_mean",
]
_CAUSE_COLUMNS = [
    "phase",
    "node",
    "target",
    "wire/op",
    "md depth",
    "data depth",
    "slots/send",
    "backlog/send",
    "retrans",
    "state ops",
    "revalidations",
    "silly renames",
    "inodes free",
    "avail",
    "memory.max",
]
_SWEEP_COLUMNS = ["phase", "node", "GB/s", "health"]
_ERROR_COLUMNS = ["status", "error", "rank", "message"]
_CAMPAIGN_COLUMNS = [
    "name",
    "records",
    "attempts",
    "lost",
    "not started",
    "time limit",
    "sbatch",
    "anchors",
    "outside",
    "verdict",
]
_SURVIVORSHIP_COLUMNS = [
    "cell",
    "benchmark",
    "ranks",
    "planned",
    "attempts",
    "ok",
    "failed",
    "skipped",
    "lost",
    "cancelled",
    "not started",
    "in flight",
    "incomplete",
    "state",
]
_ATTEMPT_COLUMNS = ["campaign", "job", "job_id", "attempt", "outcome", "reason"]
_ANCHOR_COLUMNS = ["campaign", "at", "run_id", "status", "rate", "p50"]
_REPLICATION_COLUMNS = ["cell", "phase", "metric"]
_XCHECK_COLUMNS = ["case", "fs", "mode", "reference", "verdict", "result"]
_SKIP_COLUMNS = ["cell", "target", "capability", "fact on target", "run_id"]


class _SweepNode(NamedTuple):
    """One node's `summary.node_rates` entry in a `node_sweep` phase, as the text
    `render_text` prints, and whether `summary.slow_node` finds it below the
    median over every node of that phase."""

    record: RunRecord
    phase: str
    node: int
    rate: str
    slow: bool


class _RecordIdentity(NamedTuple):
    targets: Mapping[str, str] | None
    show_run_id: bool

    def cells(self, r: RunRecord) -> list[str]:
        cells = [r.job_id or "-"]
        if self.targets is not None:
            cells.append(self.targets.get(r.run_id, "-"))
        if self.show_run_id:
            cells.append(r.run_id)
        return cells

    def columns(self) -> list[str]:
        columns = ["job_id"]
        if self.targets is not None:
            columns.append("target_label")
        if self.show_run_id:
            columns.append("run_id")
        return columns


def render_text(
    records: Sequence[RunRecord],
    verdict: PlanVerdict | None = None,
    targets: Mapping[str, str] | None = None,
    superseded: Collection[str] = (),
    raws: Mapping[str, Mapping[str, list[Any]]] | None = None,
    disclosure: Disclosure | None = None,
    wrong: Collection[str] = (),
    scenarios: Mapping[str, str] | None = None,
    *,
    nodes_csv: Path | None = None,
    node_runs: Collection[str] = (),
) -> str:
    """Return the text report of `records`, in the order given, and of the plan
    `verdict` on them when given, laid out as docs/qualification.md describes.
    `targets` maps a record's `run_id` to its target label, as the summary's
    `runs` give it. `superseded` holds the `run_id` of each record that the
    summary does not select, because a later record of its job counts, and
    `wrong` the `run_id` of each of them that ran other work than its plan job,
    as the summary's `wrong_work` says. `raws` holds the raw side files that
    `build_summary` takes, by `run_id`. `scenarios` maps a plan job to its
    scenario, as `summary.job_scenarios` gives it.

    The report holds the target lines, the phase table, the table of records
    that did not finish `ok` with their errors, the share and neighbor tables the
    records carry, the client causes table of the phases with `mount_state` and
    of each `failed_phase`, the criteria table and the closing line `verdict:
    <verdict>, <outcome>`, the `criteria_outcome` of the results, when `verdict`
    is given, the semantics table when any record has `semantics` entries, the
    `hazards` table when any phase has `hazards`: one row per `append`,
    `lock_wait`, `stale_read`, `leftovers`, `segments`, or `sqlite` block of
    each such phase, with the block's `summary.hazard_clause` and its witness,
    the first one for `append`, the `revisit schedules` table when any phase has
    `revisit`: one row per such phase with its `revisit` block, and the
    `disclosure` block of `disclosure` when given, before the closing line. A
    phase row's `status` is its record's, a row of a `failed` or
    `skipped` record reads `<status>, diagnostic`, and a row of an `ok` record in
    `superseded` reads `ok, superseded`, or `ok, wrong work` when it is in
    `wrong`, since their numbers are not a result. In the phase table and the
    error table, the status of a record whose `teardown` is `pending` or
    `failed` ends in `, teardown pending` or `, teardown failed`, and a pending
    teardown changes nothing else. A phase row's `timing` cell holds its
    `timing_quality`, then the `summary.record_caveats` of the phase with `raws`.
    When any phase has a `summary.phase_scope`, the phase table ends in a `scope`
    column that holds it, `-` for a phase without one. The share, client causes,
    sweep, and neighbor tables print only the records that
    `summary.counts_as_result` keeps, those outside `superseded` that finished
    `ok`, as summary.json `nodes` does, apart from the client causes rows of a
    `failed_phase`. In the error table, the `status` of a record in `superseded`
    reads `<status>, superseded`, or `<status>, wrong work` when it is in
    `wrong`. A row or line that names a record gives its `job_id`, then
    `target_label` when `targets` names two or more target labels for `records`,
    then `run_id` when two of `records` share a job id, a missing one counting as
    one value. The error table always shows `run_id`. Direction and counter rows
    leave these cells empty. A missing job id, p99, or criterion cell prints as `-`.
    `nodes_csv` is the path of the csv/nodes.csv the report wrote, or None.
    `node_runs` holds the `run_id` of each record with rows in summary.json `nodes`.
    Raises nothing.
    """
    kept = _counted(records, superseded)
    labels = targets or {}
    show_target = len({labels[r.run_id] for r in records if r.run_id in labels}) > 1
    identity = _RecordIdentity(
        labels if show_target else None, len({r.job_id for r in records}) < len(records)
    )
    sections = [
        _phase_table(records, identity, superseded, raws, wrong),
        _error_table(records, identity._replace(show_run_id=True), superseded, wrong),
        _target_table(kept, identity),
        _node_table(kept, identity, nodes_csv, node_runs),
        _cause_table(records, kept, identity),
        _sweep_table(kept, identity),
        _neighbor_lines(kept, identity),
        [] if verdict is None else _criteria_table(verdict, scenarios or {}),
        _semantics_table(records, identity),
        _hazard_table(records, identity),
        _revisit_table(records, identity),
        [] if disclosure is None else _disclosure_lines(disclosure),
        []
        if verdict is None
        else [
            f"verdict: {verdict.verdict}, "
            + criteria_outcome(verdict.results, scenarios or {})
        ],
    ]
    lines = list(dict.fromkeys(_target_line(r) for r in records))
    for section in sections:
        if section:
            lines += ["", *section]
    return "\n".join(lines) + "\n"


def render_answers(summary: Summary, records: Mapping[str, RunRecord]) -> str:
    """Return the part of the text report that answers, from `summary` and the
    `records` it was built from, keyed by their file paths. Per run of
    `build_explorer`, a line `answers for run <name>` then the run page's answer
    lines, each indented: one per benchmark, or one per benchmark and target when
    the benchmark ran on two or more targets, then its lines of `_client_lines`,
    and after the last benchmark the run's `hazard_lines`. Then, per baseline
    and target pair of the summary's comparisons, in `by_pair` order, a line
    `side by side: <caption>` and a table of the metric that leads each
    workload, its `headline`, both as `side_table` gives them: each side's
    median, min to max, and repeats, the `ratio`, the confounds outside target
    identity, and each side's reasons. A latency row's workload ends in
    `latency p50`, and a phase that no metric leads has no row. Then, when a
    `coord.visibility` cell has pooled polls, a line `messaging patterns` and its
    `messaging_table`, and when a `coord.replace` cell or failed phase has rename
    race counts, a line `rename race` and its `_race_table`, and when the summary
    has a `record_plane` row, a line `record plane` and its
    `_record_plane_table`, and when the summary has a `capability_skips` row,
    a line `capabilities by target` and its `_capability_table` when the
    skipped targets probed any capability, then a line `skipped for a
    capability` and its `_skip_table`. Then, per `lead_map` row, the head line
    of `summary.lead_answer` and its other lines, indented. Then, when a
    criterion names a plane, a line `loop answer: <verdict> (<LOOP_NOTE>)` and a
    table of `summary.loop_sheet`: each result's plane, `-` for none,
    requirement, cell, observed, and verdict with its reason. Targets read as
    the summary names them, by `--label` and `--run`. Each part ends with a
    blank line, and the result is "" for a summary of no record and no plane.
    Raises nothing."""
    lines = []
    runs = build_explorer(summary, records)
    by_id = {r.run_id: r for r in records.values()}
    for run in runs:
        lines += [f"answers for run {run.name}"]
        for b in run_benchmarks(run):
            lines += [
                f"  {a}" for a in [*b.answers, *_client_lines(run, b.name, by_id)]
            ]
        lines += [f"  {line}" for line in run.hazard_lines]
        lines += [""]
    pairs = by_pair((r for r in summary.comparisons if judged_rate(r)), summary)
    for (baseline, target), rows in pairs.items():
        side = side_table(baseline, target, rows, summary)
        lines += [f"side by side: {side.caption}", *_table(side.columns, side.rows)]
        lines += [""]
    if table := messaging_table([(c.summary, c.params) for r in runs for c in r.cells]):
        lines += ["messaging patterns", *table, ""]
    if table := _race_table(summary):
        lines += ["rename race", *table, ""]
    if table := _record_plane_table(summary):
        lines += ["record plane", *table, ""]
    if table := _capability_table(summary):
        lines += ["capabilities by target", *table, ""]
    if table := _skip_table(summary):
        lines += ["skipped for a capability", *table, ""]
    for lead in summary.lead_map:
        first, *rest = lead_answer(lead)
        lines += [first, *(f"  {line}" for line in rest), ""]
    if sheet := loop_sheet(summary):
        loop = [
            [r.plane, r.requirement, r.cell, r.observed, _verdict(r.result)]
            for r in sheet
        ]
        lines.append(f"loop answer: {summary.verdict} ({LOOP_NOTE})")
        lines += [*_table(_LOOP_COLUMNS, loop), ""]
    return "\n".join(lines) + "\n" if lines else ""


def messaging_table(cells: Sequence[tuple[CellRow, Mapping[str, Any]]]) -> list[str]:
    """Return the messaging patterns table of `cells`, each a cell row and its
    params: a header and one row per `messaging` cell, sorted by target, event,
    pattern, and layout, with `-` for `lost_wakeups` outside `poll=dir_mtime`
    and `control` as the note of a `control_cell`. Empty when no cell is a
    messaging cell. Raises nothing."""
    found = [m for row, params in cells if (m := messaging(row, params))]
    body = [
        [
            m.target,
            m.layout,
            m.event,
            m.pattern,
            m.cadence,
            f"{m.polls:,}",
            f"{m.first_try_stale:,}",
            m.p50,
            m.p99,
            m.max,
            m.storage,
            "-" if m.lost_wakeups is None else f"{m.lost_wakeups:,}",
            f"{m.timeouts:,}",
            "control" if m.control else "",
        ]
        for m in sorted(found, key=lambda m: (m.target, m.event, m.pattern, m.layout))
    ]
    return _table(_MESSAGING_COLUMNS, body) if body else []


def _race_table(summary: Summary) -> list[str]:
    """Return the rename race table of `summary`: a header and a row per
    `coord.replace` cell and failed phase with rename race counts, sorted by target
    and cell. The cell is its label without the scenario and the target, then
    `from failed run <run_id>` for a failed phase, which is 1 repeat. `missing
    (95%, independent)` is the share of lookups that found the name missing with
    its `crosscheck.share_text` bounds, which hold if the lookups are independent
    trials, `-` without a lookup, and `first missing` the
    `replace_first_missing` witness, `-` without one. Empty when no row has
    counts. Raises nothing."""
    rows: list[CellRow | FailedPhaseRow] = [*summary.cells, *summary.failed_phases]
    body = []
    for row in rows:
        if row.replace_missing is None:
            continue
        cell = row.cell_label.removeprefix(f"{row.scenario} ")
        cell = cell.removesuffix(f" {row.target_label}")
        if isinstance(row, FailedPhaseRow):
            cell, repeats = f"{cell} from failed run {row.run_id}", 1
        else:
            repeats = row.repeats
        lookups, missing = row.replace_lookups, row.replace_missing
        body.append(
            [row.target_label, cell, str(repeats), f"{lookups:,}", f"{missing:,}"]
            + [f"{row.replace_estale:,}", f"{row.replace_torn:,}"]
            + [f"{row.replace_older:,}"]
            + [share_text(missing, lookups) if lookups else "-"]
            + [row.replace_first_missing or "-"]
        )
    return _table(_RACE_COLUMNS, sorted(body)) if body else []


def _record_plane_table(summary: Summary) -> list[str]:
    """Return the record plane table of `summary`: a header and a row per
    `record_plane` row, sorted by target and cell. The cell is its label without
    the scenario and the target, and each number is the median over its
    repeats, `unbounded` for a delay quantile of a cell with a repeat that
    bounded a seal below 0, `censored` for one that some repeat censored, and
    `-` for a null. Empty without rows. Raises nothing."""
    body = []
    for row in summary.record_plane:
        cell = row.cell_label.removeprefix("swarm.eventlog ")
        cell = cell.removesuffix(f" {row.target_label}")
        delays = [
            "censored" if q in row.delay_censored else dur(_median_of(a))
            for q, a in (("p50", row.delay_p50_ns), ("p99", row.delay_p99_ns))
        ]
        if row.unbounded and row.unbounded.max:
            delays = ["unbounded", "unbounded"]
        seen = (row.seen_in_window, row.censored, row.unseen)
        wire = (row.writes_per_record, row.commits_per_record)
        body.append(
            [row.target_label, cell, str(row.repeats)]
            + [op_rate(row.records_per_s_per_node.median, "records/s")]
            + [dur(_median_of(row.append_p99_ns)), dur(_median_of(row.seal_p99_ns))]
            + delays
            + [" / ".join(f"{a.median:,.0f}" for a in seen)]
            + ["-" if a is None else per_op(a.median) for a in wire]
        )
    return _table(_PLANE_COLUMNS, sorted(body)) if body else []


def _capability_table(summary: Summary) -> list[str]:
    """Return the capability table of the targets in `summary`'s
    `capability_skips`: a header of `capability` and each such target label,
    then a row per capability with its `value` on each target, `-` where that
    target's nodes probed none. Empty without such rows. Raises nothing."""
    skipped = {k.target_label for k in summary.capability_skips}
    rows = [c for c in summary.capabilities if c.target_label in skipped]
    labels = list(dict.fromkeys(c.target_label for c in rows))
    values = {(c.capability, c.target_label): c.value for c in rows}
    body = [
        [cap, *(values.get((cap, label), "-") for label in labels)]
        for cap in dict.fromkeys(c.capability for c in rows)
    ]
    return _table(["capability", *labels], body) if body else []


def _skip_table(summary: Summary) -> list[str]:
    """Return the table of `summary`'s `capability_skips`: a header and a row
    per skip with its cell label without the target, target, capability, the
    fact its nodes probed, `-` when none, and run id. Empty without rows. Raises
    nothing."""
    body = [
        [
            k.cell_label.removesuffix(f" {k.target_label}"),
            k.target_label,
            k.capability,
            k.fact or "-",
            k.run_id,
        ]
        for k in summary.capability_skips
    ]
    return _table(_SKIP_COLUMNS, body) if body else []


def _median_of(a: Aggregate | None) -> float | None:
    return None if a is None else a.median


def _client_lines(
    run: ExplorerRun, scenario: str, records: Mapping[str, RunRecord]
) -> list[str]:
    """Return one line per target label, sorted, on which `scenario` has an `all`
    cell outside a `contended` pass whose repeats all hold `mount_state`.
    `records` holds the repeats' records, keyed by `run_id`.

    A line reads the cell and phase whose repeats did the most ops by median, the
    first in `run.cells` order on a tie. It starts `<scenario>: client on <target>
    at <cell words> · phase <phase>: `, where the cell words are the `k=v` words
    of the cell label as `k v`, joined by ` · `. It gives the cell's median
    `wire_per_op` per op, the op named by `op_noun` less its plural `s`, or by
    `_ONE_OP`, or without one `wire ops per <op> not recorded on <fs_type>`. It
    ends with the detail of the target's `client drift` finding, or `client drift
    none`. Each node's RPC depths, transport, and retransmits are in the client
    causes table, as the record holds them, so the line derives none of them."""
    found: dict[str, list[tuple[ExplorerCell, list[PhaseRecord]]]] = {}
    for c in run.cells:
        s = c.summary
        phases = [records[r.summary.run_id].phases[r.phase_index] for r in c.repeats]
        if (
            s.scenario == scenario
            and s.direction == "all"
            and s.pass_ != "contended"
            and all(p.mount_state for p in phases)
        ):
            found.setdefault(s.target_label, []).append((c, phases))
    lines = []
    for target, cells in sorted(found.items()):
        c, phases = max(
            cells, key=lambda cell: statistics.median(p.ops for p in cell[1])
        )
        s = c.summary
        meaning = op_meaning(
            (s.phase, records[r.summary.run_id].workload) for r in c.repeats
        )
        noun = op_noun(scenario, s.phase, meaning)
        op = _ONE_OP.get(noun, noun.removesuffix("s"))
        if s.wire_per_op is None:
            clauses = [f"wire ops per {op} not recorded on {s.fs_type}"]
        else:
            clauses = [f"{per_op(s.wire_per_op.median)} wire ops per {op}"]
        drift = next(
            (
                f.detail
                for f in run.findings
                if f.kind == "client drift" and f.target == target
            ),
            None,
        )
        clauses.append(
            "client drift none" if drift is None else f"client drift: {drift}"
        )
        label = s.cell_label.removeprefix(f"{scenario} ").removesuffix(f" {target}")
        words = [w.replace("=", " ", 1) for w in label.split()]
        at = " · ".join([*words, f"phase {s.phase}"])
        lines.append(f"{scenario}: client on {target} at {at}: {'; '.join(clauses)}")
    return lines


_ONE_OP = {"entries": "entry", "flushes": "flush"}
"""The singular of each `op_noun` whose plural uses more than an added `s`."""


def _busiest(transports: Iterable[TransportDelta]) -> TransportDelta | None:
    """Return the transport of `transports` that sent with the largest
    `transport_load`, None when none sent."""
    return max((t for t in transports if t.sends), key=transport_load, default=None)


def _fixed(v: float | None, spec: str) -> str:
    return "?" if v is None else format(v, spec)


def render_xchecks(summary: Summary) -> str:
    """Return the part of the text report on the cross-check documents of
    `summary`: an `independent cross-checks` table with a row per document, its
    case, filesystem, mode, reference tool, verdict, and result, which a control
    or A/A run follows with `mode_note`, then a blank line, or "" without a
    document. Raises nothing."""
    rows = [
        [x.case, x.fs_type, x.mode, x.reference, x.verdict]
        + [x.result + mode_note(x.mode, x.verdict)]
        for x in summary.xchecks
    ]
    section = _section(_XCHECK_COLUMNS, rows, "independent cross-checks")
    return "\n".join(section) + "\n\n" if section else ""


def render_campaigns(summary: Summary) -> str:
    """Return the part of the text report on the campaigns of `summary`: the
    `campaigns` table, then per campaign a `survivorship of <name>` table of its
    plan cells, then the `attempts not ok` table and the `anchors` table of every
    campaign, then the `replication` table, each followed by a blank line and
    left out without rows, so the result is "" for a summary of no campaign. A
    campaign's `anchors` cell is its drift and state, such as `1.06x ok`, or its
    state alone without a drift. A campaign's `time limit` cell is its
    `max_job_minutes`, such as `30 min`. The next cell shows its sbatch directives
    as `sbatch_cell` words them. A `replication` row gives its cell, phase,
    metric, median in each campaign, ratio and band as factors, pooled median,
    and state with its reason. Raises nothing."""
    campaigns = [
        [
            c.name,
            str(c.records),
            str(c.attempts),
            str(c.lost),
            str(c.not_started),
            f"{c.max_job_minutes} min",
            sbatch_cell(c.sbatch),
        ]
        + [
            c.anchor_state
            if c.anchor_drift is None
            else (
                ("at least " if c.anchor_drift_lower_bound else "")
                + f"{c.anchor_drift:.2f}x {c.anchor_state}"
            )
        ]
        + [str(c.outside_window), c.verdict]
        for c in summary.campaigns
    ]
    sections = [_section(_CAMPAIGN_COLUMNS, campaigns, "campaigns")]
    for c in summary.campaigns:
        cells = [
            [r.cell_label, r.scenario, str(r.ranks)]
            + [str(r.planned), str(r.attempts), str(r.ok), str(r.failed)]
            + [str(r.skipped), str(r.lost), str(r.cancelled), str(r.not_started)]
            + [str(r.in_flight), str(r.incomplete), r.state]
            for r in summary.survivorship
            if r.campaign == c.name
        ]
        title = f"survivorship of {c.name}"
        sections.append(_section(_SURVIVORSHIP_COLUMNS, cells, title))
    attempts = [
        [a.campaign, a.job, a.job_id, str(a.attempt), a.outcome, a.reason or "-"]
        for a in summary.attempts
        if a.outcome != "ok"
    ]
    sections.append(_section(_ATTEMPT_COLUMNS, attempts, "attempts not ok"))
    anchors = [
        [a.campaign, a.at, a.run_id or "-", a.status or "-"]
        + ["-" if a.ops_per_s is None else format_op_rate(a.ops_per_s, "ops/s")]
        + [latency_text(a.latency_p50_ns, a.latency_open_from_ns)]
        for a in summary.anchors
    ]
    sections.append(_section(_ANCHOR_COLUMNS, anchors, "anchors"))
    replication = [
        [r.cell_label, r.phase, r.metric, *replication_cells(r)]
        + [r.state if r.reason is None else f"{r.state}: {r.reason}"]
        for r in summary.replication
    ]
    columns = [*_REPLICATION_COLUMNS, *(c.name for c in summary.campaigns)]
    columns += ["ratio", "band", "pooled", "state"]
    sections.append(_section(columns, replication, "replication"))
    return "".join("\n".join(section) + "\n\n" for section in sections if section)


class _Model(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", validate_by_name=True, serialize_by_alias=True
    )


class ReportTarget(_Model):
    """The keys of a record's `TargetInfo` that the JSON report copies."""

    path: str
    fs_type: str
    mount_source: str
    mount_options: dict[str, str]


class ReportDirection(_Model):
    """One IO direction of a phase: its `DirectionRecord` rates, `p99_ns`, and
    its latency's `open_from_ns`."""

    throughput_bps: float
    ops_per_s: float
    p99_ns: int | None
    open_from_ns: int | None = None


class ReportPhase(_Model):
    """The unformatted values of the phase, ranks, rate, p99, and timing cells
    of a phase's text row. `open_from_ns` is the latency's, so a
    `p99_ns` at or above it is the lower bound that the p99 cell prints as
    `at least`. `role`, `pass_`, `pass` in JSON, `sweep_nodes`, and
    `window` copy the phase's record fields, which the text row adds to `name`
    (`_phase_name`). `ranks` is the phase's `world_size`, `caveats` the list
    `summary.record_caveats` gives, and `directions`, `slow_ops`,
    `errno_counts`, `hazards`, and `wire_per_op` are None when the record has
    none."""

    name: str
    role: Role | None = None
    pass_: Annotated[Pass | None, Field(alias="pass")] = None
    sweep_nodes: list[int] | None = None
    window: str | None = None
    ranks: int
    throughput_bps: float
    ops_per_s: float
    p99_ns: int | None
    open_from_ns: int | None = None
    timing_quality: Literal["good", "degraded"]
    caveats: list[str]
    directions: dict[Literal["read", "write"], ReportDirection] | None
    slow_ops: list[SlowOpRecord] | None
    errno_counts: dict[str, int] | None
    hazards: PhaseHazards | None = None
    wire_per_op: float | None = None


class ReportRecord(_Model):
    """One run record in the JSON report. `teardown` is the record's, None in a
    record written before PRISM recorded it. `semantics` is the record's own list
    of POSIX checks, an unpromised violation included, empty when it has none."""

    run_id: str
    job_id: str | None
    scenario: str
    status: Literal["ok", "failed", "skipped"]
    teardown: TeardownState | None
    target: ReportTarget
    phases: list[ReportPhase]
    semantics: list[SemanticsCheck]


class MissingJob(_Model):
    """A planned JobSpec with no `ok` record, as the summary's `missing_jobs`
    lists it, its `target` renamed by `--label`. The report document leaves out
    the summary entry's `records` key."""

    job_id: str
    job: str
    repeat_index: int
    scenario: str
    target: str
    ranks: int
    params: dict[str, Any]


class SlowNode(_Model):
    """A node of a `node_sweep` phase that `render_text` marks `slow`."""

    job_id: str | None
    phase: str
    node: int


class ReportDocument(_Model):
    """The `prism.report/v1` document that `prism report --json` prints.
    `criteria` and `verdict` come from the plan verdict, empty and None without a
    plan, each `target` and `baseline_target` of `criteria` renamed by `--label`,
    as in summary.json. `written` lists the paths `--out` wrote, relative to its
    directory, empty without `--out`, `agent_scaling` holds the summary's judged
    agents-per-node and nodes sweeps, `agent_cost` its shared agent cells beside
    their node-local cells, `capacity_surface` its capacity surface of each
    sweep, and `lead_map`, `campaigns`, `survivorship`, `replication`, and
    `xchecks` its tables of those names, each empty without a summary.
    `disclosure` is the report's `prism.disclosure/v1` document, None when the
    caller gives none, and `noise` the `prism.noise/v1` document of two or more
    campaigns, None for fewer."""

    schema_: Literal["prism.report/v1"] = Field(
        default="prism.report/v1", alias="schema"
    )
    records: list[ReportRecord]
    criteria: list[CriterionResult]
    verdict: Verdict | None
    missing_jobs: list[MissingJob]
    slow_nodes: list[SlowNode]
    written: list[str]
    agent_scaling: list[AgentScalingRow] = []
    agent_cost: list[AgentCostRow] = []
    capacity_surface: list[CapacitySurfaceRow] = []
    lead_map: list[LeadMapRow] = []
    campaigns: list[CampaignRow] = []
    survivorship: list[SurvivorshipRow] = []
    replication: list[ReplicationRow] = []
    xchecks: list[XcheckRow] = []
    disclosure: Disclosure | None = None
    noise: NoiseDoc | None = None


def render_json(
    records: Sequence[RunRecord],
    verdict: PlanVerdict | None = None,
    missing: Sequence[dict[str, Any]] = (),
    written: Sequence[str] = (),
    summary: Summary | None = None,
    raws: Mapping[str, Mapping[str, list[Any]]] | None = None,
    disclosure: Disclosure | None = None,
    noise: NoiseDoc | None = None,
) -> dict[str, Any]:
    """Return the `ReportDocument` of `records` as JSON data, with the keys
    `schema`, `records`, `criteria`, `verdict`, `missing_jobs`, `slow_nodes`,
    `written`, `agent_scaling`, `agent_cost`, `capacity_surface`, `lead_map`,
    `campaigns`, `survivorship`, `replication`,
    `xchecks`, `disclosure`, and `noise`.

    Each `records` entry holds the record's `run_id`, `job_id`, `scenario`,
    `status`, `teardown`, `target` (`path`, `fs_type`, `mount_source`, `mount_options`), per
    phase the values of its text row that `ReportPhase` describes,
    its caveats read with `raws`, the raw side files `build_summary` takes, and
    `semantics`, every POSIX check of the record, promised or not. `criteria`
    lists the `CriterionResult` documents of `verdict` and `verdict` is its
    `pass`, `fail`, or `inconclusive`, empty and None without a verdict.
    `missing_jobs` is `missing` without each entry's `records` key. `prism report`
    passes the summary's criteria and `missing_jobs`, so each target reads by
    its `--label` name, as in summary.json. `slow_nodes` lists each node that
    `render_text` marks `slow` in the records that `summary.counts_as_result`
    keeps: every `ok` record without `summary`, and the `ok` records it selects
    with one. `written` is `written`, and `agent_scaling`, `agent_cost`,
    `capacity_surface`, `lead_map`, `campaigns`, `survivorship`, `replication`,
    and `xchecks` are the tables of `summary` of those names, empty without one,
    `disclosure` is `disclosure`, and `noise` is `noise`.
    Raises `pydantic.ValidationError` when a `missing` entry lacks `job_id`,
    `job`, or `repeat_index`.
    """
    superseded: set[str] = set()
    if summary is not None:
        superseded = {row.run_id for row in summary.runs if not row.selected}
    doc = ReportDocument(
        records=[
            ReportRecord(
                run_id=r.run_id,
                job_id=r.job_id,
                scenario=r.scenario,
                status=r.status,
                teardown=r.teardown,
                target=ReportTarget(
                    path=r.target.path,
                    fs_type=r.target.fs_type,
                    mount_source=r.target.mount_source,
                    mount_options=r.target.mount_options,
                ),
                phases=[_report_phase(r, p, raws) for p in r.phases],
                semantics=r.semantics,
            )
            for r in records
        ],
        criteria=[] if verdict is None else verdict.results,
        verdict=None if verdict is None else verdict.verdict,
        missing_jobs=[
            MissingJob.model_validate({k: v for k, v in m.items() if k != "records"})
            for m in missing
        ],
        slow_nodes=[
            SlowNode(job_id=n.record.job_id, phase=n.phase, node=n.node)
            for n in _sweep_nodes(_counted(records, superseded))
            if n.slow
        ],
        written=list(written),
        agent_scaling=[] if summary is None else summary.agent_scaling,
        agent_cost=[] if summary is None else summary.agent_cost,
        capacity_surface=[] if summary is None else summary.capacity_surface,
        lead_map=[] if summary is None else summary.lead_map,
        campaigns=[] if summary is None else summary.campaigns,
        survivorship=[] if summary is None else summary.survivorship,
        replication=[] if summary is None else summary.replication,
        xchecks=[] if summary is None else summary.xchecks,
        disclosure=disclosure,
        noise=noise,
    )
    return doc.model_dump(mode="json", by_alias=True)


def _counted(
    records: Sequence[RunRecord], superseded: Collection[str]
) -> list[RunRecord]:
    return [
        r for r in records if counts_as_result(r.run_id not in superseded, r.status)
    ]


def _sweep_nodes(records: Sequence[RunRecord]) -> list[_SweepNode]:
    """Return each node's rate in each `node_sweep` phase of `records`, in record,
    phase, and node order."""
    found = []
    for r in records:
        rates: dict[str, dict[int, tuple[float, str]]] = {}
        for p in (p for p in r.phases if p.sweep_nodes is not None):
            label = rate_label(r.scenario, p.name)
            for node, rate in node_rates(p.per_rank, p.bytes > 0).items():
                cell = format_rate(rate)[0] if p.bytes else format_op_rate(rate, label)
                rates.setdefault(p.name, {})[node] = (rate, cell)
        for phase, by_node in rates.items():
            median = statistics.median(rate for rate, _ in by_node.values())
            found += [
                _SweepNode(r, phase, node, cell, slow_node(rate, median))
                for node, (rate, cell) in sorted(by_node.items())
            ]
    return found


def _phase_name(p: PhaseRecord) -> str:
    if p.window is not None:
        return f"{p.name} (window of {p.window})"
    if p.sweep_nodes is not None:
        return f"{p.name} nodes {','.join(map(str, p.sweep_nodes))}"
    if p.pass_ is not None:
        return f"{p.name} {p.role} {p.pass_}"
    return p.name


def _shares(
    ranks: Iterable[PerRankRecord], key: Literal["node", "target"]
) -> dict[int, tuple[int, float]]:
    """Return the bytes and the throughput of the ranks grouped by `key`, a group's
    throughput being its bytes over its ranks' longest duration (docs/metrics.md),
    in key order. Ranks whose `key` is None are left out."""
    groups: dict[int, list[PerRankRecord]] = {}
    for rank in ranks:
        if (k := getattr(rank, key)) is not None:
            groups.setdefault(k, []).append(rank)
    shares = {}
    for k, group in sorted(groups.items()):
        total = sum(rank.bytes for rank in group)
        longest = max(rank.duration_ns for rank in group)
        shares[k] = (total, total * 10**9 / longest if longest else 0.0)
    return shares


def _phase_table(
    records: Sequence[RunRecord],
    identity: _RecordIdentity,
    superseded: Collection[str],
    raws: Mapping[str, Mapping[str, list[Any]]] | None,
    wrong: Collection[str],
) -> list[str]:
    server = any(p.server_observed_bytes is not None for r in records for p in r.phases)
    scoped = any(phase_scope(r, p) for r in records for p in r.phases)
    rows = [
        row
        for r in records
        for p in r.phases
        for row in _phase_rows(
            r,
            p,
            server,
            scoped,
            identity,
            r.run_id not in superseded,
            raws,
            r.run_id in wrong,
        )
    ]
    head = [*identity.columns(), *_PHASE_COLUMNS, *(["bytes/server"] if server else [])]
    head += ["scope"] if scoped else []
    return _table(head, rows)


def _phase_rows(
    r: RunRecord,
    p: PhaseRecord,
    server: bool,
    scoped: bool,
    identity: _RecordIdentity,
    selected: bool,
    raws: Mapping[str, Mapping[str, list[Any]]] | None,
    wrong: bool = False,
) -> list[list[str]]:
    """Return the row of phase `p` of `r` and one indented row per direction under
    it, each with a `bytes/server` cell when `server`, a last `scope` cell, the
    `summary.phase_scope` of `p` or `-` and empty on direction rows, when
    `scoped`. The `timing`
    cell holds the `record_caveats` of `p` with `raws`. The `status` cell is the
    status of `r` when `summary.counts_as_result` counts `r`, whose selection
    `selected` gives, else `ok, wrong work` for an `ok` record that ran other
    work than its plan job, as `wrong` says, `ok, superseded` for another `ok`
    record, and `<status>, diagnostic` for any other, then `_teardown_note` of
    `r`. The `bytes/server` cell is `-` without backend bytes, and flags a backend
    that saw 0 bytes of a phase that moved some."""
    scenario = phase_scenario(r, p)
    label = rate_label(scenario, p.name)
    timing = "; ".join((p.timing_quality, *record_caveats(r, p, raws)))
    status: str = r.status
    if not counts_as_result(selected, r.status):
        why = "wrong work" if wrong else "superseded"
        status += f", {why}" if r.status == "ok" else ", diagnostic"
    status += _teardown_note(r)
    cells = identity.cells(r)
    job = [*cells, scenario, _phase_name(p), str(p.world_size)]
    row = [*job, *_rate_cells(p, label), timing, status]
    directions = [
        [*([""] * len(cells)), "", f"  {name}", "", *_rate_cells(d, label), "", ""]
        for name, d in sorted((p.directions or {}).items())
    ]
    if server:
        observed = p.server_observed_bytes
        ratio = "-"
        if observed:
            ratio = f"{p.bytes / observed:.2f}"
        elif observed == 0 and p.bytes:
            ratio = "inf, backend saw 0 bytes"
        row, directions = [*row, ratio], [[*d, ""] for d in directions]
    if scoped:
        row = [*row, phase_scope(r, p) or "-"]
        directions = [[*d, ""] for d in directions]
    return [row, *directions]


def _teardown_note(r: RunRecord) -> str:
    return f", teardown {r.teardown}" if r.teardown in ("pending", "failed") else ""


def _replaced(r: RunRecord, superseded: Collection[str], wrong: Collection[str]) -> str:
    """Return the error table's status of `r`: `<status>, wrong work` when it is in
    `wrong`, `<status>, superseded` when it is in `superseded`, else its status."""
    if r.run_id in wrong:
        return f"{r.status}, wrong work"
    return f"{r.status}, superseded" if r.run_id in superseded else r.status


def _error_table(
    records: Sequence[RunRecord],
    identity: _RecordIdentity,
    superseded: Collection[str],
    wrong: Collection[str],
) -> list[str]:
    rows = [
        [
            *identity.cells(r),
            _replaced(r, superseded, wrong) + _teardown_note(r),
            "-" if r.error is None else r.error.kind,
            "-" if r.error is None or r.error.rank is None else str(r.error.rank),
            "-" if r.error is None else r.error.message,
        ]
        for r in records
        if r.status != "ok"
    ]
    return _section(
        identity.columns() + _ERROR_COLUMNS, rows, "records that did not finish ok"
    )


def _target_table(records: Sequence[RunRecord], identity: _RecordIdentity) -> list[str]:
    rows = [
        [
            *identity.cells(r),
            _phase_name(p),
            r.targets[k].path if r.targets else str(k),
            str(total),
            format_rate(bps)[0],
        ]
        for r in records
        for p in r.phases
        for k, (total, bps) in _shares(p.per_rank, "target").items()
    ]
    return _section(identity.columns() + _TARGET_COLUMNS, rows)


def _node_table(
    records: Sequence[RunRecord],
    identity: _RecordIdentity,
    nodes_csv: Path | None,
    node_runs: Collection[str],
) -> list[str]:
    """Return a row per node of each phase, with its rank share, then its counter
    rows. The nodes are those with ranks in the phase and those with counters,
    which in a neighbor job sit on the victim's phase for the ranks of both roles.
    A phase over `_MAX_TABLE_NODES` nodes shows its slowest nodes up to the cap,
    plus nodes without a rate to fill any remaining places,
    then a line that says where every node is."""
    rows = []
    omitted = []
    for r in records:
        ident = identity.cells(r)
        for p in r.phases:
            shares = _shares(p.per_rank, "node")
            counters = [c for c in p.client or [] if c.op_class is not None]
            if p.sweep_nodes is not None or (len(shares) < 2 and not counters):
                continue
            phase = _phase_name(p)
            nodes = shares.keys() | {c.node for c in counters}
            rates = node_rates(p.per_rank, p.bytes > 0)
            shown = _shown_nodes(nodes, rates)
            for node in shown:
                share = shares.get(node)
                cells = ["-", "-"]
                if share is not None:
                    cells = [str(share[0]), format_rate(share[1])[0]]
                job = [*ident, phase, str(node)]
                rows.append([*job, *cells, "", "", "", "", ""])
                rows += [
                    _counter_row(r, c, len(ident)) for c in counters if c.node == node
                ]
            if len(nodes) > _MAX_TABLE_NODES:
                where = " ".join([*ident, phase])
                if p.kind is not SpanKind.MEASURED or r.run_id not in node_runs:
                    pointer = "each record's phases[].per_rank holds every node"
                elif nodes_csv is None:
                    pointer = (
                        "prism report --out DIR writes every node's bytes and rate "
                        "to DIR/csv/nodes.csv"
                    )
                else:
                    pointer = f"{nodes_csv} has every node's bytes and rate"
                omitted.append(
                    f"left out: {where}: {len(nodes) - _MAX_TABLE_NODES} of "
                    f"{len(nodes)} nodes; {_shown_nodes_text(shown, rates)} are shown, "
                    f"and {pointer}"
                )
    title = "per node: share under contention, not node health"
    return [*_section(identity.columns() + _NODE_COLUMNS, rows, title), *omitted]


def _counter_row(r: RunRecord, c: ClientCounters, identity_width: int) -> list[str]:
    target = "-" if c.target is None or r.targets is None else r.targets[c.target].path
    cells = [str(c.op_class), target, str(c.rpc_retrans)]
    return [""] * (identity_width + 4) + [
        *cells,
        dur(c.queue_mean_ns),
        dur(c.rtt_mean_ns),
    ]


def _cause_table(
    records: Sequence[RunRecord], kept: Sequence[RunRecord], identity: _RecordIdentity
) -> list[str]:
    """Return a row per `mount_state` entry of each phase of `kept`, then of the
    `failed_phase` of each of `records`, whose phase reads `<name> (failed)`, then a
    line `unread: <identity> <phase> node <n> <source>: <reason>` per distinct reason
    in the `unread` of those entries and of their `node_counters`. A cell is `-`
    where its source does not apply, as an NFS cell off NFS, and `?` where an
    `unread` reason says why it is missing.
    A phase over `_MAX_TABLE_NODES` nodes shows its slowest nodes up to the cap,
    plus nodes without a rate to fill any remaining places,
    with their unread lines, or its `_MAX_TABLE_NODES` lowest-numbered for a
    failed phase. A capped phase adds a `left out:` line after the unread lines."""
    phases = [(r, _phase_name(p), p.wire_per_op, p) for r in kept for p in r.phases] + [
        (r, f"{f.name} (failed)", None, f)
        for r in records
        if (f := r.failed_phase) is not None
    ]
    rows = []
    reasons = []
    omitted = []
    for r, phase, wire_per_op, p in phases:
        nodes = {n.node: n for n in p.node_counters or []}
        ident = identity.cells(r)
        where = " ".join([*ident, phase])
        mounts = p.mount_state or []
        mount_nodes = {m.node for m in mounts}
        shown: dict[int, int] = {}
        visible = mounts
        if len(mount_nodes) > _MAX_TABLE_NODES:
            rates = (
                node_rates(p.per_rank, p.bytes > 0)
                if isinstance(p, PhaseRecord)
                else None
            )
            shown = {node: i for i, node in enumerate(_shown_nodes(mount_nodes, rates))}
            visible = sorted(
                (m for m in mounts if m.node in shown), key=lambda m: shown[m.node]
            )
            field = "failed_phase" if rates is None else "phases[]"
            omitted.append(
                f"left out: {where}: {len(mount_nodes) - _MAX_TABLE_NODES} of "
                f"{len(mount_nodes)} nodes; {_shown_nodes_text(shown, rates)} are shown, "
                f"and each record's {field}.mount_state and {field}.node_counters "
                "hold every node"
            )
        for m in visible:
            target = r.target
            if m.target is not None and r.targets is not None:
                target = r.targets[m.target]
            rows.append(
                [*ident, phase, str(m.node), target.path]
                + [*_nfs_cells(wire_per_op, p.client or [], m), *space_change(m)]
                + [_memory_cell(nodes.get(m.node))]
            )
        read: list[MountState | NodeCounters] = [
            *mounts,
            *(p.node_counters or []),
        ]
        reasons += [
            f"unread: {where} node {x.node} {k}: {why}"
            for x in read
            if not shown or x.node in shown
            for k, why in sorted(x.unread.items())
        ]
    title = "client causes per phase: read before and after each phase, not inside it"
    return [
        *_section(identity.columns() + _CAUSE_COLUMNS, rows, title),
        *dict.fromkeys(reasons),
        *omitted,
    ]


def _nfs_cells(
    wire_per_op: float | None, client: list[ClientCounters], m: MountState
) -> list[str]:
    """Return the NFS cells of mount `m` of a phase with `wire_per_op` and `client`,
    each `-` off NFS (`nfs_state`), a depth or the retransmits `?` when the
    node's counters of an op class were not read, and the state ops `?` when
    they fell between the readings."""
    if not nfs_state(m):
        return ["-"] * 9
    by_class = {
        c.op_class: c for c in client if (c.node, c.target) == (m.node, m.target)
    }
    unread = ClientCounters(node=m.node)
    md, data = by_class.get("metadata", unread), by_class.get("data", unread)
    slots = backlog = "?" if "transports" in m.unread else "-"
    if (busy := _busiest(m.transports or [])) is not None:
        slots = _fixed(busy.slots_mean, ".1f")
        backlog = _fixed(busy.backlog_mean, ".2f")
    revalidations = silly = "?"
    if (events := m.events) is not None:
        revalidations = f"{events['inode_revalidate'] + events['dentry_revalidate']:,}"
        silly = f"{events['silly_rename']:,}"
    return [
        "-" if wire_per_op is None else per_op(wire_per_op),
        _fixed(md.rpc_depth_mean, ".2f"),
        _fixed(data.rpc_depth_mean, ".2f"),
        slots,
        backlog,
        "?"
        if md.rpc_retrans is None or data.rpc_retrans is None
        else f"{md.rpc_retrans + data.rpc_retrans:,}",
        "?"
        if m.state_calls is None
        else f"{sum(c.ops for c in m.state_calls.values()):,}",
        revalidations,
        silly,
    ]


def _memory_cell(node: NodeCounters | None) -> str:
    """Return the `memory_max` of the node reader's cgroup, `?` when unread, and
    `-` without node counters."""
    if node is None:
        return "-"
    return "?" if node.memory_cgroup is None else memory_max(node.memory_cgroup)


def _sweep_table(records: Sequence[RunRecord], identity: _RecordIdentity) -> list[str]:
    rows = [
        [
            *identity.cells(n.record),
            n.phase,
            str(n.node),
            n.rate,
            "slow" if n.slow else "ok",
        ]
        for n in _sweep_nodes(records)
    ]
    return _section(identity.columns() + _SWEEP_COLUMNS, rows)


def _neighbor_lines(
    records: Sequence[RunRecord], identity: _RecordIdentity
) -> list[str]:
    return [
        _neighbor_line(" ".join(identity.cells(r)), p.name, p.neighbor_effect)
        for r in records
        for p in r.phases
        if p.neighbor_effect is not None
    ]


def _criteria_table(verdict: PlanVerdict, scenarios: Mapping[str, str]) -> list[str]:
    targets = several_targets(verdict.results)
    rows = [
        [
            *criterion_cells(c, scenarios.get(c.job), targets),
            _verdict(c),
        ]
        for c in verdict.results
    ]
    return _table([*criteria_columns(targets), "verdict"], rows)


def _result(check: SemanticsCheck, hosts: int) -> str:
    """Return the `check_state` of `check`, read `held on one host` when it held in
    a record of `hosts` hosts that `one_host` finds on one host."""
    state = check_state([check])
    if state == "held" and one_host([(hosts, check.checked)]):
        return "held on one host"
    return state


def _semantics_table(
    records: Sequence[RunRecord], identity: _RecordIdentity
) -> list[str]:
    """Return the semantics table of `records`, then one line for each check with
    violations that its mount does not promise, `<identity> <scenario> <property>:
    <violations> of <checked> violated, not promised on <fs_type>, so they do not
    fail the run`, then `, first <example>` when the check names one, so a run
    whose status is `ok` is never read as one without violations."""
    rows = [
        [
            *identity.cells(r),
            r.scenario,
            r.target.fs_type,
            c.property,
            "yes" if c.promised else "no",
            f"{c.checked}{unjudged_text(c.faults)}",
            str(c.violations),
            fault_counts(c.faults if "faults" in c.model_fields_set else None),
            _result(c, host_count(r)),
            call_misses(c.calls, c.misses) or "-",
        ]
        for r in records
        for c in r.semantics
    ]
    loose = [
        f"{' '.join(identity.cells(r))} {r.scenario} {c.property}: {c.violations:,} of "
        f"{c.checked:,} violated, not promised on {r.target.fs_type}, so they do "
        "not fail the run" + (f", first {c.example}" if c.example else "")
        for r in records
        for c in r.semantics
        if c.violations and not c.promised
    ]
    return _section(identity.columns() + _SEMANTICS_COLUMNS, rows) + loose


def _hazard_table(records: Sequence[RunRecord], identity: _RecordIdentity) -> list[str]:
    found = [
        (r, p.name, kind, block)
        for r in records
        for p in r.phases
        if p.hazards is not None
        for kind in HAZARD_SCENARIOS
        if (block := getattr(p.hazards, kind)) is not None
    ]
    rows = [
        [*identity.cells(r), r.scenario, phase, kind.replace("_", " ")]
        + [hazard_clause(block), hazard_witness(block) or "-"]
        for r, phase, kind, block in found
    ]
    return _section(identity.columns() + _HAZARD_COLUMNS, rows, "hazards")


def _revisit_table(
    records: Sequence[RunRecord], identity: _RecordIdentity
) -> list[str]:
    rows = [
        [*identity.cells(r), p.name, str(v.rounds), f"{v.due:,}", f"{v.done:,}"]
        + [f"{v.late:,}", dur(v.response.p50_ns), dur(v.response.p99_ns)]
        + [dur(v.bridge_ns)]
        for r in records
        for p in r.phases
        if (v := p.revisit) is not None
    ]
    return _section(identity.columns() + _REVISIT_COLUMNS, rows, "revisit schedules")


def _disclosure_lines(d: Disclosure) -> list[str]:
    rows = text_rows(d)
    width = max(len(name) for name, _ in rows)
    return ["disclosure", *(f"  {name.ljust(width)}  {value}" for name, value in rows)]


def _neighbor_line(ident: str, phase: str, e: NeighborEffect) -> str:
    ratios = {
        "slowdown_p99": e.slowdown_p99,
        "throughput_retained": e.throughput_retained,
        "baseline_drift": e.baseline_drift,
        "qos_cap_ratio": e.qos_cap_ratio,
    }
    values = " ".join(
        f"{k}={'-' if v is None else f'{v:.2f}'}" for k, v in ratios.items()
    )
    covered = "yes" if e.covered else "no"
    return (
        f"neighbor {ident} {phase}: covered={covered} {values} "
        f"neighbor_bps={format_rate(e.neighbor_bps)[0]}"
    )


def _target_line(r: RunRecord) -> str:
    """Return the target line of `r`: its path, fs type, mount source, and
    options, then `lustre_version` and each distinct Lustre client version that
    its `node_facts` mounts name, comma separated."""
    t = r.target
    options = sorted(t.mount_options.items())
    joined = ",".join(f"{k}={v}" if v else k for k, v in options) or "-"
    line = f"target {t.path} {t.fs_type} {t.mount_source} {joined}"
    mounts = [m for f in r.node_facts or [] for m in f.mounts if m is not None]
    versions = sorted({m.lustre_version for m in mounts if m.lustre_version})
    return f"{line} lustre_version {','.join(versions)}" if versions else line


def _verdict(c: CriterionResult) -> str:
    return c.verdict if c.reason is None else f"{c.verdict} ({c.reason})"


def _rate_cells(x: PhaseRecord | DirectionRecord, label: str) -> list[str]:
    """Return the GB/s, GiB/s, op rate, and p99 cells of `x`, with `-` in both byte
    rate cells when `x` counted no bytes, as the run page leaves out a zero rate."""
    rates = format_rate(x.throughput_bps) if x.bytes else ("-", "-")
    p99 = latency_text(x.latency.p99_ns, x.latency.open_from_ns)
    return [*rates, format_op_rate(x.ops_per_s, label), p99]


def _section(columns: list[str], rows: list[list[str]], *title: str) -> list[str]:
    """Return `title` and the table of `rows`, or no line when there is no row, which
    leaves the section out of the report."""
    return [*title, *_table(columns, rows)] if rows else []


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(map(len, column)) for column in zip(header, *rows)]
    return [
        "  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip()
        for row in [header, *rows]
    ]


def _report_phase(
    r: RunRecord, p: PhaseRecord, raws: Mapping[str, Mapping[str, list[Any]]] | None
) -> ReportPhase:
    directions = None
    if p.directions is not None:
        directions = {
            name: ReportDirection(
                throughput_bps=d.throughput_bps,
                ops_per_s=d.ops_per_s,
                p99_ns=d.latency.p99_ns,
                open_from_ns=d.latency.open_from_ns,
            )
            for name, d in p.directions.items()
        }
    return ReportPhase(
        name=p.name,
        role=p.role,
        pass_=p.pass_,
        sweep_nodes=p.sweep_nodes,
        window=p.window,
        ranks=p.world_size,
        throughput_bps=p.throughput_bps,
        ops_per_s=p.ops_per_s,
        p99_ns=p.latency.p99_ns,
        open_from_ns=p.latency.open_from_ns,
        timing_quality=p.timing_quality,
        caveats=record_caveats(r, p, raws),
        directions=directions,
        slow_ops=p.slow_ops,
        errno_counts=p.errno_counts,
        hazards=p.hazards,
        wire_per_op=p.wire_per_op,
    )
