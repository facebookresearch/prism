# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The run explorer's data: `build_explorer` splits a run summary and its records
into one `ExplorerRun` per run, and `render_index` draws the run index that
`prism report --out` writes as `explorer/index.html`."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from html import escape
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from prism_bench.dashboard.common import (
    attempt_key,
    attempt_keys,
    check_verdict,
    repeat_order,
)
from prism_bench.dashboard.glossary import term_links
from prism_bench.dashboard.page import STYLE
from prism_bench.evidence import Reason, client_facts_gap
from prism_bench.record import (
    CacheInfo,
    ClientCounters,
    FailedPhase,
    IntervalRecord,
    LatencyRecord,
    MountState,
    NodeCounters,
    NodeFacts,
    PerRankRecord,
    RunRecord,
    ScanRecord,
    SideFile,
    SlowOpRecord,
    TargetInfo,
    _UtcTime,
)
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.stats import SteadyBytesGap
from prism_bench.summary import (
    AgentCostRow,
    AgentScalingRow,
    AttemptRow,
    CapacitySurfaceRow,
    CellRow,
    FailedPhaseRow,
    FindingRow,
    HazardRow,
    PhaseRow,
    RecordPlaneRow,
    RunRow,
    SemanticsRow,
    Summary,
    _role_params,
    _split_source,
    group_key,
    hazard_line,
    kept_defects,
    load_ratios,
    more_placements,
    phase_index,
    promise_rows,
    writeback_line,
)

Slice = Literal[
    "histogram",
    "intervals",
    "node_counters",
    "mount_state",
    "node_facts",
    "side_files",
    "workload",
]
"""The record fields that PRISM added after the first records, which an older record
lacks: a phase's latency histogram, 100 ms intervals, node counters, and mount
state, and a record's node facts, side files, and workload meaning."""

Coverage = Literal["all", "some", "none", "n/a"]
"""Whether every, some, or none of the entries that can hold a slice hold it, or
`n/a` when no entry can."""

_ID_CHARS = 64
"""The longest run id, so a run named after a long list of targets still gets a
short id. No limit is known to need it. The report names no file after a run id,
and the pages carry it, as in `run.html?run=<id>`."""

RUN_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
"""What every run id that `build_explorer` gives matches whole: runs of lower-case
letters and digits joined by single hyphens."""


class _Model(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", validate_by_name=True, serialize_by_alias=True
    )


class ExplorerRecord(_Model):
    """One record of a run: its row of the summary's `runs` table, then the record
    fields the summary does not carry: `platform`, the `tool.platform` of its rank 0
    host, and `hosts`, the hostnames of its ranks, then the rest, each null in a
    record written before PRISM recorded it. `torch_version` is the
    `tool.torch_version`, null when torch is not installed. `targets` holds the
    record's `targets`, or its `target` for a one-target job. `side_files` paths
    are relative to the record file's directory. `failed_phase` is the record's,
    and `phase_count` is the length of its `phases`, the index the job page
    gives the failed phase."""

    summary: RunRow
    platform: str = ""
    hosts: list[str] = []
    torch_version: str | None = None
    targets: list[TargetInfo] = []
    node_facts: list[NodeFacts] | None
    side_files: list[SideFile] | None
    failed_phase: FailedPhase | None = None
    phase_count: int = 0


class ExplorerRepeat(_Model):
    """One repeat of a cell, or one sub-phase of a node sweep: its row of the summary's
    `phases` table, the index of its phase in the record's `phases`, which also
    indexes the phases of the record's ranks side file, and the phase fields the
    summary does not carry. `latency` is the record's, with its histogram.
    `load_ratios` holds `summary.load_ratios` of the phase, one per entry of
    `per_rank`, as the summary's `ranks` table gives them. A `read` or `write`
    repeat of a fio phase holds that direction's latency, and null `intervals`,
    `node_counters`, `client`, `scans`, `slow_ops`, `per_rank`, `load_ratios`,
    and `mount_state`, which the phase's `all` repeat holds. `scans` is null on a
    phase that ran no paced scans. `cache` is the phase's page-cache state
    before it, and `mount_state` its mount state. `bytes_per_s` and
    `throughput_steady_gap` are the phase's on every repeat, so a `read` or
    `write` repeat holds both directions' seconds. Otherwise a null field
    is one the record did not hold."""

    summary: PhaseRow
    phase_index: int
    started_at: _UtcTime
    latency: LatencyRecord
    intervals: IntervalRecord | None
    node_counters: list[NodeCounters] | None
    client: list[ClientCounters] | None
    scans: ScanRecord | None
    slow_ops: list[SlowOpRecord] | None
    per_rank: list[PerRankRecord] | None
    load_ratios: list[float] | None
    cache: CacheInfo | None = None
    mount_state: list[MountState] | None = None
    bytes_per_s: list[int] = []
    throughput_steady_gap: SteadyBytesGap | None = None


class ExplorerCell(_Model):
    """One cell of a run: its row of the summary's `cells` table, whose `cell` keys on
    the scenario, params, ranks, nodes, and target, as docs/summary.md defines it,
    then the params, and one entry per repeat, by repeat index."""

    summary: CellRow
    params: dict[str, Any]
    repeats: list[ExplorerRepeat]


class ExplorerTarget(_Model):
    """One export a run measured: its `fs_type`, the export part of `mount_source`,
    the path it was mounted at, and the server parts that hosts reached it through,
    sorted, empty for a source with no server part, such as a local disk."""

    fs_type: str
    export: str
    path: str
    servers: list[str]


class RunHealth(_Model):
    """How far a run's numbers can be trusted. The record counts cover the run's
    selected records, as the Execution gates do, by `status` and by `client_idle`.
    `without_final_findings` counts every record of the run whose `RunRow.unsettled` is
    true, superseded ones included, as the `unsettled record` finding does.
    `with_kept_defect` counts selected records in cells where `kept_defects` finds a
    defect in any record of the run. `superseded` counts the unselected records without
    `wrong_work`, and `wrong_work` counts the records that hold one. `with_kept_defect`,
    `superseded`, and `wrong_work` read as 0 in a document written before they existed.
    `phases` and `degraded` count the `all` rows of its cells' repeats and of its
    sweeps, and those with degraded `timing_quality`."""

    records: int
    finished: int
    failed: int
    skipped: int
    without_final_findings: int
    with_kept_defect: int = 0
    superseded: int = 0
    wrong_work: int = 0
    client_busy: int
    client_idle: int
    phases: int
    degraded: int


class ExplorerRun(_Model):
    """One run: the records of one `--run` of `prism report`, or all of its records
    without `--run`.

    - `id` is the name in lowercase letters, digits, and hyphens, cut to 64
      characters, with `-2`, `-3`, and so on added to keep it unique in one report.
    - `name` is the `--run` name, else the target labels of the records.
    - `hosts` lists the hostnames of every record, `started_at` and `finished_at`
      span the records, and `benchmarks` lists their scenarios.
    - `recorded` gives the `Coverage` of each `Slice`. A phase slice counts the
      `all` rows of the cells' repeats and of the sweeps, and a record slice counts
      every record. PRISM never records `intervals` for a phase that an external
      tool timed, whose latency `method` is `fio_histogram`, or `node_counters`
      or `mount_state` for a neighbor phase, so those slices leave such phases
      out.
    - `node_facts_gaps` lists, sorted, the reasons `client_facts_gap` gives for
      the records whose node facts are not complete, so a record that holds
      `node_facts` with a fact it could not read counts in `recorded` and names
      `not readable` here.
    - `findings` holds the summary's findings about the run's targets, and those
      about no target.
    - `records` follow the summary's `runs` order, and `cells` its `cells` order.
    - `attempts` holds the summary's attempts that `attempt_keys` finds for the
      run's records, in summary order.
    - `sweeps` holds the sub-phases of node sweeps, which the summary's `cells`
      leave out, one entry per row of its `phases`, in that order.
    - `failed_phases` holds the summary's `failed_phases` rows of the run's
      records, in that order.
    - `agent_scaling` holds the summary's `agent_scaling` rows of the run, and
      `agent_cost` and `capacity_surface` its rows of those tables likewise.
    - `hazards` holds the summary's `hazards` rows of the run's cells, in that
      order, and `hazard_lines` the `summary.hazard_line` of each target label of
      the run that has one, sorted by label, over the checks of its selected
      records, then the `summary.writeback_line` of each target label of the run
      that has one, sorted by label, over every record of the run.
    - `record_plane` holds the summary's `record_plane` rows of the run's cells,
      in that order.
    - `semantics` holds the summary's `semantics` rows of the run's records,
      failed and superseded ones included, in that order.
    """

    schema_: Literal["prism.explorer/v2"] = Field(
        default="prism.explorer/v2", alias="schema"
    )
    id: str
    name: str
    targets: list[ExplorerTarget]
    hosts: list[str]
    started_at: _UtcTime
    finished_at: _UtcTime
    benchmarks: list[str]
    health: RunHealth
    recorded: dict[Slice, Coverage]
    node_facts_gaps: list[Reason] = []
    findings: list[FindingRow]
    records: list[ExplorerRecord]
    cells: list[ExplorerCell]
    sweeps: list[ExplorerRepeat]
    failed_phases: list[FailedPhaseRow] = []
    agent_scaling: list[AgentScalingRow] = []
    agent_cost: list[AgentCostRow] = []
    capacity_surface: list[CapacitySurfaceRow] = []
    hazards: list[HazardRow] = []
    hazard_lines: list[str] = []
    record_plane: list[RecordPlaneRow] = []
    semantics: list[SemanticsRow] = []
    attempts: list[AttemptRow] = []


def build_explorer(
    summary: Summary, records: Mapping[str, RunRecord]
) -> list[ExplorerRun]:
    """Return one `ExplorerRun` per run of `summary`, in `run_names` order, or one for
    all its records when it has no run names, and none when it has no records.
    `records` holds the records `summary` was built from, and only its values are read.
    Pure: no IO. Raises nothing for a summary of `records`."""
    by_id = {r.run_id: r for r in records.values()}
    names: list[str | None] = [*summary.run_names] or [None]
    grouped = [
        (name, rows)
        for name in names
        if (rows := [row for row in summary.runs if row.run_name == name])
    ]
    runs = []
    taken: set[str] = set()
    for name, rows in grouped:
        name = name or ", ".join(sorted({row.target_label for row in rows}))
        base = re.sub(r"[^a-z0-9]+", "-", name.lower())[:_ID_CHARS].strip("-") or "run"
        slug, n = base, 1
        while slug in taken:
            n += 1
            slug = f"{base}-{n}"
        taken.add(slug)
        runs.append(_run(summary, rows, by_id, slug, name))
    return runs


def _run(
    summary: Summary,
    rows: list[RunRow],
    by_id: dict[str, RunRecord],
    slug: str,
    name: str,
) -> ExplorerRun:
    ids = {row.run_id for row in rows}
    job_keys = attempt_keys(summary.attempts, rows)
    groups: dict[tuple[Any, ...], list[PhaseRow]] = {}
    sweeps = []
    for p in summary.phases:
        if p.run_id not in ids:
            continue
        if p.sweep_nodes is None:
            groups.setdefault(group_key(p), []).append(p)
        else:
            sweeps.append(_repeat(p, by_id[p.run_id]))
    cells = [
        _cell(c, groups[group_key(c)], by_id)
        for c in summary.cells
        if group_key(c) in groups
    ]
    labels = {row.target_label for row in rows}
    made = {c.summary.cell for c in cells}
    hazards = [h for h in summary.hazards if h.cell in made]
    selected_rows = [row for row in rows if row.selected]
    selected = {row.run_id for row in selected_rows}
    checks = [c for c in summary.semantics if c.run_id in selected]
    defects = kept_defects(rows, (c for c in summary.semantics if c.run_id in ids))
    lines = [
        hazard_line(
            label,
            [h for h in hazards if h.target_label == label],
            [c for c in checks if c.target_label == label],
        )
        for label in sorted(labels)
    ]
    writeback = [w for w in summary.writeback if w.run_id in ids]
    lines += [
        writeback_line(label, [w for w in writeback if w.target_label == label])
        for label in sorted(labels)
    ]
    repeats = [rep for c in cells for rep in c.repeats] + sweeps
    plain = [rep for rep in repeats if rep.summary.direction == "all"]
    records = [by_id[row.run_id] for row in rows]
    gaps = [client_facts_gap(r) for r in records]
    servers: dict[tuple[str, str, str], set[str]] = {}
    for r in records:
        for t in r.targets or [r.target]:
            server, export = _split_source(t.mount_source)
            found = servers.setdefault((t.fs_type, export, t.path_template), set())
            found.update([server] if server else [])
    return ExplorerRun(
        id=slug,
        name=name,
        targets=[
            ExplorerTarget(fs_type=f, export=e, path=p, servers=sorted(s))
            for (f, e, p), s in sorted(servers.items())
        ],
        hosts=sorted({h for r in records for h in r.ranks.nodes}),
        started_at=min(row.started_at for row in rows),
        finished_at=max(row.finished_at for row in rows),
        benchmarks=sorted({row.scenario for row in rows}),
        health=RunHealth(
            records=len(selected_rows),
            finished=sum(row.status == "ok" for row in selected_rows),
            failed=sum(row.status == "failed" for row in selected_rows),
            skipped=sum(row.status == "skipped" for row in selected_rows),
            without_final_findings=sum(row.unsettled for row in rows),
            with_kept_defect=sum(row.cell in defects for row in selected_rows),
            superseded=sum(not row.selected and row.wrong_work is None for row in rows),
            wrong_work=sum(row.wrong_work is not None for row in rows),
            client_busy=sum(row.client_idle is False for row in selected_rows),
            client_idle=sum(row.client_idle is True for row in selected_rows),
            phases=len(plain),
            degraded=sum(rep.summary.timing_quality == "degraded" for rep in plain),
        ),
        recorded={
            "histogram": _coverage(
                [rep.latency.histogram is not None for rep in plain]
            ),
            "intervals": _coverage(
                [
                    rep.intervals is not None
                    for rep in plain
                    if rep.latency.method != "fio_histogram"
                ]
            ),
            "node_counters": _coverage(
                [
                    rep.node_counters is not None
                    for rep in plain
                    if rep.summary.role != "neighbor"
                ]
            ),
            "mount_state": _coverage(
                [
                    rep.mount_state is not None
                    for rep in plain
                    if rep.summary.role != "neighbor"
                ]
            ),
            "node_facts": _coverage([r.node_facts is not None for r in records]),
            "side_files": _coverage([r.side_files is not None for r in records]),
            "workload": _coverage([r.workload is not None for r in records]),
        },
        node_facts_gaps=sorted({g.reason for g in gaps if g is not None}),
        findings=[
            f for f in summary.findings if f.target is None or f.target in labels
        ],
        records=[
            ExplorerRecord(
                summary=row,
                platform=r.tool.platform,
                hosts=r.ranks.nodes,
                torch_version=r.tool.torch_version,
                targets=r.targets or [r.target],
                node_facts=r.node_facts,
                side_files=r.side_files,
                failed_phase=r.failed_phase,
                phase_count=len(r.phases),
            )
            for row, r in zip(rows, records)
        ],
        cells=cells,
        sweeps=sweeps,
        failed_phases=[p for p in summary.failed_phases if p.run_id in ids],
        agent_scaling=[
            a for a in summary.agent_scaling if a.run_name == rows[0].run_name
        ],
        agent_cost=[c for c in summary.agent_cost if c.run_name == rows[0].run_name],
        capacity_surface=[
            s for s in summary.capacity_surface if s.run_name == rows[0].run_name
        ],
        hazards=hazards,
        hazard_lines=[line for line in lines if line is not None],
        record_plane=[x for x in summary.record_plane if x.cell in made],
        semantics=[s for s in summary.semantics if s.run_id in ids],
        attempts=[a for a in summary.attempts if attempt_key(a) in job_keys],
    )


def _cell(
    cell: CellRow, rows: list[PhaseRow], by_id: dict[str, RunRecord]
) -> ExplorerCell:
    repeats = [
        _repeat(row, by_id[row.run_id]) for row in sorted(rows, key=repeat_order)
    ]
    first = by_id[repeats[0].summary.run_id]
    params = _role_params(first, first.phases[repeats[0].phase_index])
    return ExplorerCell(summary=cell, params=params, repeats=repeats)


def _repeat(row: PhaseRow, r: RunRecord) -> ExplorerRepeat:
    index = phase_index(r, row)
    phase = r.phases[index]
    whole = row.direction == "all"
    latency = phase.latency
    for direction, d in (phase.directions or {}).items():
        if direction == row.direction:
            latency = d.latency
    return ExplorerRepeat(
        summary=row,
        phase_index=index,
        started_at=phase.started_at,
        latency=latency,
        intervals=phase.intervals if whole else None,
        node_counters=phase.node_counters if whole else None,
        client=phase.client if whole else None,
        scans=phase.scans if whole else None,
        slow_ops=phase.slow_ops if whole else None,
        per_rank=phase.per_rank if whole else None,
        load_ratios=load_ratios(phase) if whole else None,
        bytes_per_s=list(phase.bytes_per_s),
        throughput_steady_gap=phase.throughput_steady_gap,
        cache=phase.cache,
        mount_state=phase.mount_state if whole else None,
    )


def _coverage(held: Sequence[bool]) -> Coverage:
    if not held:
        return "n/a"
    if all(held):
        return "all"
    return "some" if any(held) else "none"


_SLICE_WORDS: dict[Slice, str] = {
    "histogram": "latency histograms",
    "intervals": "100 ms series",
    "node_counters": "node counters",
    "mount_state": "client causes",
    "node_facts": "node facts",
    "side_files": "side files",
    "workload": "op meaning",
}
_TERMS = (
    "Run",
    "Export",
    "Record",
    "Benchmark",
    "Phase",
    "Degraded timing",
    "Idle client",
    "Not recorded",
    "Partly recorded",
)
"""The glossary terms the index's table uses."""
_SCRIPT = (
    "const boxes=[...document.querySelectorAll('input[name=run]')],"
    "go=document.getElementById('compare');"
    "const chosen=()=>boxes.filter(b=>b.checked).map(b=>b.value);"
    "for(const b of boxes)b.onchange=()=>{go.disabled=chosen().length<2};"
    "go.onclick=()=>{location.href='compare.html?runs='+chosen().join(',')+'&side=all'};"
)
"""The index's only script: the Compare button, enabled at two or more ticked runs,
opens `compare.html?runs=<id>,<id>&side=all`, so Side by side shows every
benchmark's rows."""


def render_index(runs: Sequence[ExplorerRun], input_notes: Sequence[str]) -> str:
    """Return the run index as one HTML document that loads nothing: a top bar that
    links to the glossary page and to the evidence page, `../evidence.html`, the
    `input_notes` in one note when present, and a table with one row per run of
    `runs`, in order, giving its name, linked to `run.html?run=<id>`,
    its filesystems and exports, hosts, dates, benchmarks, health, and the slices its
    records did not record, then links from each term the table uses to the glossary
    page. With two or more
    runs, each row has a checkbox, and the Compare button and its script, the page's
    only one, open the ticked runs. Beside the button, a `Compare every run` link
    opens every run. Every string from a document is escaped. Raises nothing."""
    picker = len(runs) > 1
    head = ["Run", "Filesystem and export", "Hosts", "Dates (UTC)", "Benchmarks"]
    head = (["Compare"] if picker else []) + [*head, "Health", "Data"]
    note = f'<p class="note">{escape(" ".join(input_notes))}</p>' if input_notes else ""
    body = "".join(_row(run, picker) for run in runs) or (
        f'<tr><td colspan="{len(head)}">No records.</td></tr>'
    )
    button, script = "", ""
    if picker:
        ids = ",".join(escape(run.id) for run in runs)
        button = (
            '<p><button id="compare" type="button" disabled>Compare the ticked runs'
            f'</button> <a href="compare.html?runs={ids}&amp;side=all">'
            "Compare every run</a></p>"
        )
        script = f"<script>{_SCRIPT}</script>"
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>PRISM runs</title>"
        f"<style>{STYLE}</style></head><body>"
        '<header class="bar"><b>PRISM runs</b>'
        '<nav><a href="graphs.html">Graphs</a><a href="glossary.html">Glossary</a>'
        '<a href="../evidence.html">Verdict and evidence</a></nav></header><main>'
        '<section id="runs"><h2>Runs</h2><p class="q">Which runs are here, what did '
        "each one measure, and how far can its numbers be trusted?</p>"
        f"{note}<table><thead><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr></thead>"
        f"<tbody>{body}</tbody></table>{button}{term_links(_TERMS)}</section></main>"
        f"{script}</body></html>\n"
    )


def _row(run: ExplorerRun, picker: bool) -> str:
    cells = []
    if picker:
        cells.append(
            f'<input type="checkbox" name="run" value="{escape(run.id)}" '
            f'aria-label="compare {escape(run.name)}">'
        )
    cells.append(f'<a href="run.html?run={escape(run.id)}">{escape(run.name)}</a>')
    cells.append(
        "<br>".join(
            escape(f"{t.fs_type} {t.export}") + f"<small> at {escape(t.path)}</small>"
            for t in run.targets
        )
    )
    nodes = sorted({r.summary.num_nodes for r in run.records})
    jobs = f"{nodes[0]}" if len(nodes) == 1 else f"{nodes[0]} to {nodes[-1]}"
    cells.append(
        f"{len(run.hosts)} {'host' if len(run.hosts) == 1 else 'hosts'}"
        f"<br><small>jobs on {jobs} {'node' if nodes == [1] else 'nodes'}</small>"
    )
    cells.append(_dates(run.started_at, run.finished_at))
    cells.append(
        f"{len(run.benchmarks)}<br><small>{escape(', '.join(run.benchmarks))}</small>"
    )
    older = [f"{n} v{v} (current v{now})" for n, v, now, _ in older_versions(run)]
    health = [escape(line) for line in broken_promises(run)] + _health(run.health)
    if older:
        health.append(escape(f"Older scenario versions: {', '.join(older)}"))
    cells.append("<br>".join(health))
    cells.append("<br>".join(_data(run)) or "All recorded")
    return f"<tr>{''.join(f'<td>{c}</td>' for c in cells)}</tr>"


def older_versions(run: ExplorerRun) -> list[tuple[str, int, int, int]]:
    """Return, for each scenario and `scenario_version` of the selected records of
    `run` below the version of that scenario in this PRISM, the scenario, the
    recorded version, the installed one, and the count of records, by scenario
    then version. A scenario that this PRISM does not register, or a record
    without a version, gives none. Raises nothing."""
    found = Counter(
        (r.summary.scenario, r.summary.scenario_version)
        for r in run.records
        if r.summary.selected
    )
    out = []
    for (name, v), n in sorted(found.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        if (
            v is not None
            and name in REGISTRY
            and v < (now := load_scenario(name).version)
        ):
            out.append((name, v, now, n))
    return out


def names_targets(run: ExplorerRun) -> bool:
    """Return whether the records of `run` hold two or more target labels, so
    each line about its POSIX checks names its target. Raises nothing."""
    return len({r.summary.target_label for r in run.records}) > 1


def broken_promises(run: ExplorerRun) -> list[str]:
    """Return one line per promised property that broke in a benchmark of `run`
    on a target, `Promise broken: <property> in <benchmark> at <placement>,
    <counts>`, with `on <target>` after the benchmark when `names_targets`. As
    in the verdict band, `, <n> timed out` follows the counts when some checks
    timed out, then `more_placements`. The line counts the placement where the
    largest share of checks broke, as `promise_rows` picks it from the
    property's promised `semantics` rows on that target in every record of the
    run, failed and superseded ones included, as `check_verdict` counts them.
    The largest share of violated checks comes first. Raises nothing."""
    named = names_targets(run)
    groups: dict[tuple[str, str, str], list[SemanticsRow]] = {}
    for s in run.semantics:
        if s.promised:
            groups.setdefault((s.scenario, s.property, s.target_label), []).append(s)
    found = []
    for (scenario, prop, target), rows in groups.items():
        at = promise_rows(rows)
        if at and (v := check_verdict(at)).state == "broken":
            share = v.violations / max(v.checked, 1)
            where = f"{scenario} on {target}" if named else scenario
            where += f" at {at[0].world_size}r·{at[0].num_nodes}n"
            words = f"{where}, {v.counts()}"
            words += f", {v.timed_out:,} timed out" if v.timed_out else ""
            words += more_placements(rows, at)
            found.append((-share, f"Promise broken: {prop} in {words}"))
    return [line for _, line in sorted(found)]


def _dates(start: datetime, end: datetime) -> str:
    if start.date() == end.date():
        return f"{start:%Y-%m-%d %H:%M} to {end:%H:%M}"
    return f"{start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}"


def _health(h: RunHealth) -> list[str]:
    lines = [f"{h.finished} of {h.records} records finished"]
    lines[0] += "".join(
        f", {n} {word}"
        for n, word in (
            (h.failed, "failed"),
            (h.skipped, "skipped"),
            (h.without_final_findings, "without final findings"),
            (h.with_kept_defect, "with a kept defect"),
            (h.superseded, "superseded"),
            (h.wrong_work, "wrong work"),
        )
        if n
    )
    if h.phases == 1:
        lines.append(f"Timing {'degraded' if h.degraded else 'good'} in its one phase")
    elif h.phases:
        lines.append(
            f"Timing degraded in {h.degraded} of {h.phases} phases"
            if h.degraded
            else f"Timing good in all {h.phases} phases"
        )
    unknown = h.records - h.client_busy - h.client_idle
    words = [f"busy on {h.client_busy}"] if h.client_busy else []
    words += [f"idle on {h.client_idle}"] if h.client_idle else []
    words += [f"unknown on {unknown}"] if unknown else []
    lines.append(
        f"Idle client: {', '.join(words)} of {h.records} records"
        if h.records
        else "Idle client: no records"
    )
    return lines


def _data(run: ExplorerRun) -> list[str]:
    """Return the index's data lines for `run`: the slices that no record or only
    some records hold, node facts with each reason of `node_facts_gaps` that the
    line's own words do not already give, then node facts as incomplete when every
    record holds them and some lack a fact."""
    lines = []
    for coverage, words in (("none", "Not recorded"), ("some", "Partly recorded")):
        found = []
        for s, c in run.recorded.items():
            if c != coverage:
                continue
            why = [g for g in run.node_facts_gaps if g.capitalize() != words]
            note = f" ({', '.join(why)})" if s == "node_facts" and why else ""
            found.append(_SLICE_WORDS[s] + note)
        if found:
            lines.append(f"{words}: {', '.join(found)}")
    if run.recorded.get("node_facts") == "all" and run.node_facts_gaps:
        lines.append(f"Incomplete: node facts ({', '.join(run.node_facts_gaps)})")
    return lines
