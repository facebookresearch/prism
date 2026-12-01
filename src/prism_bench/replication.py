# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Compare the cells of two or more campaigns of one plan, judge each against a
system's A/A band, and write that band from the campaigns themselves as a
`prism.noise/v1` document (docs/qualification.md#replication)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from itertools import combinations, pairwise
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from prism_bench.plan.evaluate import (
    AGGREGATES,
    Raws,
    _full_params,
    confound_reason,
    confounds,
)
from prism_bench.plan.expand import PlannedJob
from prism_bench.plan.model import JobSpec
from prism_bench.record import RunRecord, _UtcTime
from prism_bench.scenarios import load_scenario
from prism_bench.stats import above
from prism_bench.summary import (
    MIN_CLEAR_REPEATS,
    Aggregate,
    CellRow,
    PhaseRow,
    ReplicationMetric,
    ReplicationRow,
    ReplicationState,
    RunRow,
    Summary,
    _without_defaults,
    group_key,
    neighbor_key,
    scaling_gap,
    target_exports,
)

_KEYS = {
    "cell",
    "cell_label",
    "scenario",
    "phase",
    "role",
    "pass_",
    "target_label",
    "fs_type",
}
"""The `CellRow` fields that a `ReplicationRow` copies."""

MIN_BAND_OPS = 100
"""A choice: the fewest ops a cell's repeat may hold for its campaign-to-campaign
ratio to count toward or be judged by an A/A band, the sample count a p99
needs."""


class _Model(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", validate_by_name=True, serialize_by_alias=True
    )


class NoiseCampaign(_Model):
    """One campaign a noise document was measured from: its name in the report,
    its nonce, its records, and the least `started_at` and greatest
    `finished_at` of them, None without a record."""

    name: str
    nonce: str | None
    first_start: _UtcTime | None
    last_end: _UtcTime | None
    records: int


class NoiseBand(_Model):
    """The A/A band of one target and metric: `band`, the largest `log_ratio` of
    the target's `replication` rows of the metric that are not `missing`,
    `hollow`, or `not comparable`, `factor`, its exponential, `cells`, how many
    rows it was taken over, and `worst`, the cell and phase of the row that set
    it."""

    target_label: str
    fs_type: str
    export: str
    metric: ReplicationMetric
    band: float
    factor: float
    cells: int
    worst: str


class NoiseExcluded(_Model):
    """A `replication` row that no band was taken over, with its state and
    reason."""

    cell_label: str
    phase: str
    metric: ReplicationMetric
    reason: str


class NoiseDoc(_Model):
    """The `prism.noise/v1` document that `prism report --campaign` writes as
    `noise.json` for two or more campaigns of the plan `plan`, and that
    `--noise` reads. `source_digest` is the one build of every record, None
    when they ran several or name none. `days_apart` is the least number of UTC
    days between the campaigns' first starts, None when fewer than two
    campaigns have a record. `valid` is false, with `why`, when `days_apart` is
    None or 0, when a record names no build, or when the records ran more than
    one build, because then the campaigns' spread is not known to be the
    system's day-to-day noise."""

    schema_: Literal["prism.noise/v1"] = Field(default="prism.noise/v1", alias="schema")
    plan: str
    source_digest: str | None
    campaigns: list[NoiseCampaign]
    days_apart: int | None
    valid: bool
    why: str | None
    bands: list[NoiseBand]
    excluded: list[NoiseExcluded]


class CampaignSummary(NamedTuple):
    """One campaign of a report: its name in the report, its nonce, its records,
    their summary, their raw docs, keyed by run id and phase, the reasons that
    `evaluate.retained_reasons` gives each job id of its plan, and every planned
    job in the plan's `expand` list on that site except the anchor's jobs. A
    `JobSpec` that two plan jobs share appears under both."""

    name: str
    nonce: str | None
    records: Sequence[RunRecord]
    summary: Summary
    raws: Raws
    retained: Mapping[str, Sequence[str]]
    planned: Sequence[PlannedJob]


def replication_rows(
    campaigns: Sequence[CampaignSummary], noise: tuple[str, NoiseDoc] | None
) -> list[ReplicationRow]:
    """Return a row per metric of each `all` cell, phase, role, and pass of
    `campaigns`, in the order the campaigns' `cells` first give them: its
    `rate_metric`, then `latency_p50_ns` and `latency_p99_ns`, each left out
    when a campaign that holds the cell has no positive median of it or its
    latency median is a lower bound. A row's
    state is the first that holds of `missing`, when a campaign lacks the cell,
    `hollow`, when `_plan_reasons` gives the cell a reason in a campaign, else
    when `_hollow` gives the campaign's cell one, with that reason for the first
    such campaign, after its name, `not comparable`, when the cell's
    records of two campaigns hold a reason that `evaluate.confound_reason`
    gives for their `evaluate.confounds` with `clients` in `vary`, in the phase
    that `_judged_phase` names, the reason after the two campaigns' names, `no
    band`, without a band of the cell's filesystem type, export, and metric in
    `noise`, the file it was read from and its document, else `replicated` when
    the row's `log_ratio` is at most the greatest such band, within 1e-9 by
    `stats.above`, and `differs` above it. An invalid `noise` judges no row.
    Raises nothing."""
    found: dict[tuple[Any, ...], list[CellRow | None]] = {}
    for k, c in enumerate(campaigns):
        for cell in c.summary.cells:
            if cell.direction == "all":
                found.setdefault(group_key(cell), [None] * len(campaigns))[k] = cell
    groups = [_groups(c.summary.phases) for c in campaigns]
    by_id = [{r.run_id: r for r in c.records} for c in campaigns]
    plan_reasons = _plan_reasons(campaigns)
    rows = []
    for key, cells in found.items():
        repeats = [g.get(key, []) for g in groups]
        shown, k = next((c, k) for k, c in enumerate(cells) if c is not None)
        export = ",".join(target_exports(by_id[k][repeats[k][0].run_id]))
        records = [[ids[p.run_id] for p in ps] for ps, ids in zip(repeats, by_id)]
        phase = _judged_phase(shown, records)
        judged = _cell_state(campaigns, plan_reasons, cells, repeats, records, phase)
        metrics: list[ReplicationMetric] = [
            shown.rate_metric,
            "latency_p50_ns",
            "latency_p99_ns",
        ]
        for metric in metrics:
            medians = [None if c is None else _median(c, metric) for c in cells]
            if any(c is not None and not m for c, m in zip(cells, medians)):
                continue
            values = [m for m in medians if m is not None]
            log_ratio = None
            if len(values) == len(medians):
                log_ratio = math.log(max(values) / min(values))
            band: float | None = None
            reason: str | None
            if judged is None:
                assert log_ratio is not None  # every campaign holds the cell
                band, reason = _band(noise, shown.fs_type, export, metric)
                state = _state(log_ratio, band)
            else:
                state, reason = judged
            pooled = [getattr(p, metric) for ps in repeats for p in ps]
            rows.append(
                ReplicationRow(
                    **shown.model_dump(include=_KEYS),
                    export=export,
                    metric=metric,
                    medians=medians,
                    log_ratio=log_ratio,
                    band=band,
                    pooled_median=AGGREGATES["median"](
                        [v for v in pooled if v is not None]
                    ),
                    state=state,
                    reason=reason,
                )
            )
    return rows


def _state(log_ratio: float, band: float | None) -> ReplicationState:
    """Return `no band` without a band, else `differs` when `log_ratio` lies more
    than 1e-9 above `band`, by `above` of one plus their difference against 1,
    and `replicated` otherwise. A median is a float rounded from counts, so a
    ratio that the counts put exactly at the band's own lands a few ulps of the
    ratio away, an error that is absolute on its log. A slack relative to the
    band would leave no room for it near a band of 0."""
    if band is None:
        return "no band"
    return "differs" if above(1 + (log_ratio - band), 1) else "replicated"


def _groups(phases: Sequence[PhaseRow]) -> dict[tuple[Any, ...], list[PhaseRow]]:
    """Return the `phases` rows of each cell group, as `summary` pools them into
    its cells."""
    groups: dict[tuple[Any, ...], list[PhaseRow]] = {}
    for p in phases:
        if p.sweep_nodes is None:
            groups.setdefault(group_key(p), []).append(p)
    return groups


def _median(c: CellRow, metric: ReplicationMetric) -> float | None:
    found: Aggregate | None = getattr(c, metric)
    if found is None:
        return None
    edge = c.latency_open_from_ns
    if metric.startswith("latency_") and edge is not None and found.median >= edge:
        return None
    return found.median


def _judged_phase(cell: CellRow, records: Sequence[Sequence[RunRecord]]) -> str:
    """Return the phase whose configurations the records of `cell` compare in:
    the cell's own, or for a neighbor's cell the victim's contended phase of
    its records, which holds the neighbor's nodes too, as `evaluate.confounds`
    reads a neighbor job only there."""
    if cell.role != "neighbor":
        return cell.phase
    return next(
        (
            p.name
            for rs in records
            for r in rs
            for p in r.phases
            if p.role == "victim" and p.pass_ == "contended"
        ),
        cell.phase,
    )


def _cell_state(
    campaigns: Sequence[CampaignSummary],
    plan_reasons: Sequence[Mapping[str, str]],
    cells: Sequence[CellRow | None],
    repeats: Sequence[Sequence[PhaseRow]],
    records: Sequence[Sequence[RunRecord]],
    phase: str,
) -> tuple[ReplicationState, str] | None:
    """Return why the cell's rows of every metric are not judged, `missing`,
    `hollow`, or `not comparable` with its reason, or None when they are. Each
    campaign holds the cell's `repeats` rows and their `records`, and
    `plan_reasons` the `_plan_reasons` of its cells. Two campaigns are not
    comparable when their records, measured in `phase`, hold a reason that
    `evaluate.confound_reason` gives for their `evaluate.confounds` with
    `clients` in `vary`, because a scheduler picks each campaign's nodes."""
    if None in cells:
        held = [a.name for a, c in zip(campaigns, cells) if c is not None]
        return "missing", "only in " + ", ".join(held)
    for a, reasons, c, ps in zip(campaigns, plan_reasons, cells, repeats):
        assert c is not None
        if why := reasons.get(c.cell) or _hollow(c, ps):
            return "hollow", f"{a.name} {why}"
    for (a, x), (b, y) in combinations(zip(campaigns, records), 2):
        found = confounds(x, y, ["clients"], phase, {**a.raws, **b.raws})
        if reason := confound_reason(found):
            return "not comparable", f"{a.name} and {b.name}: {reason}"
    return None


def _plan_reasons(campaigns: Sequence[CampaignSummary]) -> list[dict[str, str]]:
    """Return, for each campaign of `campaigns`, why its plan passes no summary
    cell, for each cell of its summary that it cannot pass, judged by the jobs
    that `_members` gives the cell: the reasons that `retained` gives them, each
    once, else `no ok record: job <job_id>` for the first of them that the
    summary's `missing_jobs` lists and `; <k> more` for the others."""
    found = []
    for a, members in zip(campaigns, _members(campaigns)):
        missing = {m["job_id"] for m in a.summary.missing_jobs}
        reasons: dict[str, str] = {}
        for cell, jobs in members.items():
            held = [w for i in jobs for w in a.retained.get(i, ())]
            unrun = [i for i in jobs if i in missing]
            if held:
                reasons[cell] = ", ".join(dict.fromkeys(held))
            elif unrun:
                more = f"; {len(unrun) - 1} more" if len(unrun) > 1 else ""
                reasons[cell] = f"no ok record: job {unrun[0]}{more}"
        found.append(reasons)
    return found


def _members(campaigns: Sequence[CampaignSummary]) -> list[dict[str, list[str]]]:
    """Return the job ids of each summary cell of each campaign of `campaigns`,
    each once in `planned` order. A job is of a cell in a campaign when one of its
    records there, of any status, keys on the cell, as the runs of the
    campaign's summary bind records to jobs, which bind no record that ran
    other work. A job with no such record there is of each cell that such a
    record of one of its repeats keys on, in any campaign. A shared baseline
    can find repeats through each plan job that lists it. Repeats match by
    `_repeats`, including the paths expanded on each site. With no matching
    repeat record, a job is of each cell whose bound job in this campaign
    has the same `_work` at the record's scenario and neighbor versions.
    The records come first because a cell also keys on the mount and the
    versions, which only a record holds."""
    bound: list[dict[str, list[RunRow]]] = []
    seen: dict[str, set[str]] = {}
    for a in campaigns:
        rows: dict[str, list[RunRow]] = {}
        for row in a.summary.runs:
            if row.job is not None and row.job_id is not None:
                rows.setdefault(row.job_id, []).append(row)
        for p in a.planned:
            for row in rows.get(p.spec.job_id, ()):
                seen.setdefault(_repeats(p), set()).add(row.cell)
        bound.append(rows)
    found = []
    for a, rows in zip(campaigns, bound):
        by_work: dict[tuple[int | None, int | None], dict[str, set[str]]] = {}
        placed = {job: {row.cell for row in rs} for job, rs in rows.items()}
        for p in a.planned:
            job = p.spec.job_id
            if job not in rows and (cells := seen.get(_repeats(p))):
                placed.setdefault(job, set()).update(cells)
            for row in rows.get(job, ()):
                versions = row.scenario_version, row.neighbor_version
                work = by_work.setdefault(versions, {})
                work.setdefault(_work(p.spec, *versions), set()).add(row.cell)
        members: dict[str, list[str]] = {}
        for p in a.planned:
            cells = placed.get(p.spec.job_id)
            if cells is None:
                cells = {
                    c
                    for versions, work in by_work.items()
                    for c in work.get(_work(p.spec, *versions), ())
                }
            for cell in cells:
                members.setdefault(cell, []).append(p.spec.job_id)
        found.append(
            {cell: list(dict.fromkeys(jobs)) for cell, jobs in members.items()}
        )
    return found


def _repeats(p: PlannedJob) -> str:
    """Return the repeat key for `p`: its plan job and target, params, rank
    count, and the expanded paths of its victim and neighbor."""
    s = p.spec
    neighbor = None if s.neighbor is None else s.neighbor.target
    return json.dumps(
        [p.job, p.target, s.params, s.ranks, s.target, neighbor], sort_keys=True
    )


def _work(
    s: JobSpec, scenario_version: int | None, neighbor_version: int | None
) -> str:
    """Return the canonical JSON of what JobSpec `s` fixes of the cell that a
    record keys on: its scenario, params, rank count, target paths, and
    neighbor as `summary.neighbor_key` gives it at `neighbor_version`. Fill
    victim defaults for the current `scenario_version` or a versionless
    record. At other versions, ignore only known defaults from
    `Params.added_at_defaults`. Text tells `-0.0` from `0.0`, as the cell's
    hash does."""
    scenario = load_scenario(s.scenario)
    if scenario_version is None or scenario_version == scenario.version:
        params = _full_params(s.scenario, s.params)
    else:
        params = _without_defaults(
            s.params, scenario.Params.added_at_defaults.get(scenario_version, {})
        )
    neighbor = None
    if s.neighbor is not None:
        neighbor = neighbor_key(s.neighbor, neighbor_version)
    target = [s.target] if isinstance(s.target, str) else s.target
    doc = [s.scenario, params, s.ranks, target, neighbor]
    return json.dumps(doc, sort_keys=True)


def _hollow(c: CellRow, repeats: Sequence[PhaseRow]) -> str | None:
    """Return why cell `c`, with its `repeats` rows, measured too little for a
    band to count or judge its ratio, or None."""
    if c.repeats < MIN_CLEAR_REPEATS:
        return f"repeats {c.repeats}, below {MIN_CLEAR_REPEATS}"
    gap = scaling_gap(c)
    caveats = c.caveats if gap is None else [*c.caveats, gap]
    if caveats:
        return ", ".join(caveats)
    ops = min(p.ops for p in repeats)
    if ops < MIN_BAND_OPS:
        return f"ops per repeat {ops}, below {MIN_BAND_OPS}"
    return None


def _band(
    noise: tuple[str, NoiseDoc] | None,
    fs_type: str,
    export: str,
    metric: ReplicationMetric,
) -> tuple[float | None, str | None]:
    """Return the greatest band of `noise` for `fs_type`, `export`, and `metric`,
    or None with the reason there is none."""
    if noise is not None and not noise[1].valid:
        return None, f"{noise[0]}: {noise[1].why}"
    bands = [
        b.band
        for b in ([] if noise is None else noise[1].bands)
        if (b.fs_type, b.export, b.metric) == (fs_type, export, metric)
    ]
    if not bands:
        return None, f"no A/A band for {fs_type} {export} {metric}"
    return max(bands), None


def noise_doc(
    plan: str, campaigns: Sequence[CampaignSummary], rows: Sequence[ReplicationRow]
) -> NoiseDoc:
    """Return the noise document of `campaigns`, two or more campaigns of the plan
    named `plan`, and their `replication_rows`: per target label, filesystem
    type, export, and metric, the band over the rows that are not `missing`,
    `hollow`, or `not comparable`, and those rows in `excluded`. Raises
    nothing."""
    starts = sorted(
        min(r.started_at for r in c.records).date() for c in campaigns if c.records
    )
    days = min((b - a).days for a, b in pairwise(starts)) if len(starts) > 1 else None
    builds = {r.tool.source_digest for c in campaigns for r in c.records}
    why = None
    if days is None:
        why = "fewer than two campaigns have records"
    elif days < 1:
        why = "the campaigns started on one UTC day"
    elif None in builds:
        why = "a record names no build"
    elif len(builds) > 1:
        why = f"the campaigns ran {len(builds)} builds"
    judged: dict[tuple[str, str, str, ReplicationMetric], list[tuple[float, str]]] = {}
    excluded = []
    for r in rows:
        if r.state in ("missing", "hollow", "not comparable"):
            reason = f"{r.state}: {r.reason}"
            excluded.append(
                NoiseExcluded(
                    cell_label=r.cell_label,
                    phase=r.phase,
                    metric=r.metric,
                    reason=reason,
                )
            )
        else:
            assert r.log_ratio is not None  # every campaign holds the cell
            key = (r.target_label, r.fs_type, r.export, r.metric)
            judged.setdefault(key, []).append(
                (r.log_ratio, f"{r.cell_label} {r.phase}")
            )
    bands = []
    for (label, fs_type, export, metric), ratios in judged.items():
        band, worst = max(ratios)
        bands.append(
            NoiseBand(
                target_label=label,
                fs_type=fs_type,
                export=export,
                metric=metric,
                band=band,
                factor=math.exp(band),
                cells=len(ratios),
                worst=worst,
            )
        )
    return NoiseDoc(
        plan=plan,
        source_digest=next(iter(builds)) if len(builds) == 1 else None,
        campaigns=[
            NoiseCampaign(
                name=c.name,
                nonce=c.nonce,
                first_start=min((r.started_at for r in c.records), default=None),
                last_end=max((r.finished_at for r in c.records), default=None),
                records=len(c.records),
            )
            for c in campaigns
        ],
        days_apart=days,
        valid=why is None,
        why=why,
        bands=bands,
        excluded=excluded,
    )
