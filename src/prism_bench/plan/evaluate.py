# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Judge run records against a plan's criteria: `evaluate` turns a plan and its
records into one `CriterionResult` per criterion and matrix cell and one
`PlanVerdict` of pass, fail, or inconclusive (docs/qualification.md).
`check_state` decides the state of a POSIX property for the verdict, the text
report, the summary's gates, and the dashboard. `fixed_work` decides whether a
phase did a fixed amount of work, and `pace_judged` whether its `imbalanced`
caveat is tested, for its caveats and the summary."""

from __future__ import annotations

import json
import math
from collections.abc import (
    Callable,
    Collection,
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)
from datetime import datetime
from fractions import Fraction
from itertools import groupby
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, get_args

from pydantic import BaseModel, ConfigDict, ValidationError

from prism_bench.errors import ErrorKind
from prism_bench.evidence import (
    AGENT_SCENARIOS,
    ALLOCATION_HINT,
    CLIENT_MODULES,
    EFFECTIVE_CPUS_DIFFERS,
    EFFECTIVE_CPUS_UNKNOWN,
    STOP_DIFFERS,
    TOOLS_DIGEST_DIFFERS,
    Allocation,
    NodeAllocation,
    allocation_confound,
    client_facts_gap,
    known_allocation,
    node_allocation_confound,
    node_digests,
    raw_phase,
    record_allocation,
    record_clients,
    shares,
    stop_confound,
    toolchain_confound,
)
from prism_bench.measure import SpanKind
from prism_bench.plan.expand import PlannedJob, _names, anchor_jobs, expand
from prism_bench.plan.model import (
    UNITS,
    Criterion,
    JobSpec,
    NeighborSpec,
    Plane,
    PlanJob,
    QualificationPlan,
)
from prism_bench.scenarios import load_scenario
from prism_bench.stats import above, below, fixed_work_loads, percentile_bounds

if TYPE_CHECKING:
    # record.py imports plan.model, which loads this package, so a runtime import
    # here would be circular.
    from prism_bench.record import (
        PerRankRecord,
        PhaseRecord,
        RunRecord,
        ScanRecord,
        SemanticsCheck,
    )
    from prism_bench.sites.profile import SiteProfile

Verdict = Literal["pass", "fail", "inconclusive"]
Raws = Mapping[str, Mapping[str, Sequence[Any]]]
"""The raw side docs of records by `run_id`, then phase, one per rank and None for
a rank without a readable file, as `prism report` reads them."""
Held = Sequence[Sequence[Mapping[str, Any]]]
"""What one record of a side holds for an A/B: lists of configurations, such as
the two of `_configurations`, or one list of one `client_keys` doc."""
CheckState = Literal["held", "not checked", "timed out", "violated"]
"""The state of one POSIX property over its checks, as `check_state` decides."""
CellMetric = Literal["records", "semantics", "verify", "survivorship", "campaign"]
"""The metric of a result that `evaluate` gives on a cell's records rather than on
a criterion, or that `prism report` adds for a later campaign with a worse
verdict, which docs/summary.md `criteria` and docs/qualification.md list."""

# Guess (docs/qualification.md): under timing good the ranks start within 1 percent
# of the wall, so a concurrency_ratio under 0.9 means the ranks finished more than
# about a tenth of the wall apart. A fio straggler_ratio over 1 / 0.9 means the
# slowest rank moved bytes at under 0.9 of the typical rank's rate. Under degraded
# timing a large skew bound alone can push the ratio below 0.9, so the `imbalanced`
# caveat shows only under good timing. It decides only when the caveat shows, and
# no criterion reads it.
IMBALANCED_BELOW = Fraction(9, 10)
RATE_MISSED_BELOW = Fraction(19, 20)
"""Guess (docs/qualification.md): a paced scan phase whose `scans_per_s` is below
19/20 of its `scan_rate` did not hold the rate. The 1/20 margin covers a `wall_ns`
that the last scan or the sleep to the stonewall stretched a little. It decides
only when the caveat shows, and no criterion reads it."""
# Guess (docs/qualification.md): first ops can pile up only if every rank starts
# its first op within half of one op latency of the others.
START_WINDOW_K = Fraction(1, 2)
# Guess (docs/qualification.md): a victim whose quiet passes before and after the
# neighbor differ by over 10 percent saw the target's own load change during the job.
MAX_BASELINE_DRIFT = Fraction(1, 10)
# Guess: a neighbor below 90 percent of the QoS cap never tested the cap
# (docs/qualification.md, `neighbor below cap`).
MIN_QOS_CAP_RATIO = Fraction(9, 10)
OVER_REPORT = (105, 100)
"""Guess (docs/qualification.md): a phase whose bytes exceed 105/100 of the
bytes the backend saw over-reports. A ratio of integers keeps the limit exact."""
# Inferred from nfs(5): these name the server and the client's address, which differ
# between any two filers, so an A/B never compares them.
SERVER_ADDRESS_KEYS = frozenset({"addr", "clientaddr", "mountaddr", "mountport"})
_RATE_METRICS = frozenset(
    {"throughput_bps", "throughput_bps_lower", "throughput_steady_bps", "ops_per_s"}
)
_ONE_WAY: dict[str, Literal["read", "write"]] = {
    "data.read": "read",
    "checkpoint.torch_load": "read",
    "checkpoint.dcp_load": "read",
    "checkpoint.dcp_load_full": "read",
    "data.write": "write",
    "checkpoint.torch_save": "write",
    "checkpoint.dcp_save": "write",
    "workflow.tar": "write",
    "workflow.untar": "write",
}
"""The direction of the bytes a phase counts, for the scenarios whose measured
phases count one direction only, the only ones `over_report` judges under buffered
IO. `workflow.tar` and `workflow.untar` read their sources but count only the bytes
they write. A phase of any other scenario may count both directions and reread a
file from the page cache, as `agent.session` probes under `probe_root=memory` do."""
_REREADS = frozenset(
    {"checkpoint.torch_load", "checkpoint.dcp_load", "checkpoint.dcp_load_full"}
)
"""The `_ONE_WAY` read scenarios whose version 2 records reread one checkpoint in
every op of a phase, so after a `cold` cache only the first op's reads reached the
backend, and such a record is judged only at `iterations` 1. A version 3 load reads
each event's own checkpoint, and its `params` hold `events` with no `iterations`."""


def _lower_median(values: Sequence[float]) -> float:
    return sorted(values)[(len(values) - 1) // 2]


AGGREGATES: dict[str, Callable[[Sequence[float]], float]] = {
    "min": min,
    "median": _lower_median,
    "max": max,
}
"""How a criterion, or a summary cell, reduces one metric over a cell's repeats.
`median` is the lower median, so it is always one of the values."""


class CriterionResult(BaseModel):
    """The outcome of one criterion on one matrix cell of its job, the cell given as
    its matrix values, such as `{"ranks": 4}`. `target` is the job's plan target,
    a name or a list of names, `baseline_target` the criterion's, and `repeats`
    the cell's planned repeats on `target`. `observed` is the aggregate over the
    cell's repeats in the record's base unit, or for a `baseline_target` criterion
    the ratio of the two targets' aggregates, or their difference under `compare`
    `difference`, None unless every repeat gave a value. A latency percentile
    enters it as each repeat's recorded value held inside the range that
    `stats.percentile_bounds` gives. `reason` says why the result is
    `inconclusive`, or why a `fail` came from semantics or verify, and is None
    otherwise. `open_from_ns` is the edge when `observed` is a fio latency lower
    bound. A result that judges the cell's records rather than a criterion has
    metric `records`, `semantics`, `verify`, or `survivorship` and None for every
    criterion field."""

    model_config = ConfigDict(frozen=True)

    job: str
    cell: dict[str, Any]
    target: str | list[str]
    baseline_target: str | None
    repeats: int
    phase: str | None
    metric: str
    aggregate: Literal["min", "median", "max"] | None
    observed: float | None
    op: Literal[">=", "<="] | None
    value: float | None
    unit: str | None
    verdict: Verdict
    reason: str | None
    compare: Literal["ratio", "difference"] | None = None
    plane: Plane | None = None
    open_from_ns: int | None = None


class PlanVerdict(BaseModel):
    """The verdict of a plan: `fail` if any result fails, else `inconclusive` if any
    result is inconclusive, else `pass`."""

    model_config = ConfigDict(frozen=True)

    verdict: Verdict
    results: list[CriterionResult]


def evaluate(
    plan: QualificationPlan,
    records: Sequence[RunRecord],
    site: SiteProfile | None = None,
    raws: Raws | None = None,
    lost: Mapping[str, Sequence[str]] | None = None,
) -> PlanVerdict:
    """Return the verdict of `records` against the criteria of `plan` on `site`,
    judged as docs/qualification.md "How a criterion is judged" describes.

    Records match the jobs of `expand(plan, site)` as `planned_records` matches
    them, and of a job's records the latest `ok` one by `finished_at` counts,
    else the latest. Each criterion gets one result per matrix cell of its job,
    and each run of the plan's anchor is a cell of one repeat that no criterion
    judges, as `_cells` gives it.
    A cell with a planned repeat, on any of its targets, whose selected record is
    missing or not `ok` also gets one `inconclusive` result with metric
    `records`, so a plan passes only on records that cover it. Its reason is
    `missing record`, or the `wrong_work` reason, such as `job <job_id>: record
    ran 1 rank, plan expands 256`, when the repeat's only records ran other
    work, else the `target_mismatch` reason, such as `job <job_id>: record ran
    target 2 at /c, job runs /b`, when they ran other targets. When the `ok`
    records of one plan target of a cell measured more than one `target_key`, as
    two sites that mount the target on two filesystems give, each result on that
    target is `inconclusive` with reason `split target`, and so is the cell's
    `records` result when no repeat is missing or not `ok`. A cell whose
    records hold a promised `semantics` violation also gets one `fail` result
    with metric `semantics`, else one `inconclusive` result with metric `semantics`
    if they hold a promised check that timed out, or if the selected record of a
    planned repeat holds a promised property whose checks judged no event. A
    cell where any record, a replaced retry included, failed with
    `verify_mismatch` also gets one `fail` result with metric `verify` and
    reason `verify mismatch`, because a retry that passes does not undo data
    that read back wrong. A cell whose records, a replaced retry included, leave
    it unsettled gets one `inconclusive` result with metric `verify` and the
    reason that `unsettled` gives. A neighbor is judged against the `qos_cap_bps` that
    `expand` gives its job, the plan's, else the site mount's. `raws` holds the records' raw side docs, as
    `prism report` reads them, for the allocation rule of `confounds`. `lost`
    maps a job id to its campaign attempts that ended without a record, or
    whose outcome is unknown, each as `survivorship.lost_by_job` words it. A
    cell with such a job gets one `inconclusive` result with metric
    `survivorship` and reason `lost attempt:` and the first of them, then `; <k>
    more` for the others, even when a later attempt passed, because the failure
    it met may not happen again.

    Raises `UsageError` with kind `validation` (exit 2) when the plan is invalid, as
    `expand` does.
    """
    every = expand(plan, site, require_paths=False)
    found, wrong, elsewhere = _bind(site, every, records)
    # In `recency` order, so each job keeps the reason of its latest record, a
    # record of other work on the site's targets over one of other targets.
    wrong_by_job = {r.job_id or "": why for r, why in [*elsewhere, *wrong]}
    results = []
    for job, cell, planned in _cells(plan, every):
        own = _repeats(planned, job.target, found)
        cap = _cap(planned, job.target)
        n = sum(p.target == job.target for p in planned)
        for c in plan.criteria:
            if c.job != job.name:
                continue
            baseline, baseline_cap = None, None
            if c.baseline_target is not None:
                baseline = _repeats(planned, c.baseline_target, found)
                baseline_cap = _cap(planned, c.baseline_target)
            results.append(
                _judge(c, job, cell, n, own, baseline, cap, baseline_cap, raws or {})
            )
        if (unrun := _records_reason(planned, found, wrong_by_job)) is not None:
            results.append(_cell_result(job, cell, n, "records", "inconclusive", unrun))
        if (state := _semantics_reason(planned, found)) is not None:
            results.append(_cell_result(job, cell, n, "semantics", *state))
        ran = [r for p in planned for r in found[p.spec.job_id]]
        if any(read_back_wrong(r) for r in ran):
            results.append(
                _cell_result(job, cell, n, "verify", "fail", VERIFY_MISMATCH)
            )
        if (why := unsettled(ran)) is not None:
            results.append(_cell_result(job, cell, n, "verify", "inconclusive", why))
        if gone := [t for p in planned for t in (lost or {}).get(p.spec.job_id, [])]:
            more = f"; {len(gone) - 1} more" if len(gone) > 1 else ""
            reason = f"lost attempt: {gone[0]}{more}"
            results.append(
                _cell_result(job, cell, n, "survivorship", "inconclusive", reason)
            )
    return PlanVerdict(
        verdict=worst_verdict(r.verdict for r in results), results=results
    )


def plan_criteria(results: Iterable[CriterionResult]) -> list[CriterionResult]:
    """Return the results of `results` that count as criteria: all but the
    `records` results, which judge whether a cell's records cover it and are no
    criterion, as docs/qualification.md says. The `plan criteria pass` gate
    counts these, the criterion findings count the `own_criteria`, and each
    page's verdict sentence counts its `own_criteria` and `builtin_checks` apart.
    Raises nothing."""
    return [r for r in results if r.metric != "records"]


def records_results(results: Iterable[CriterionResult]) -> list[CriterionResult]:
    """Return the `records` results of `results`, the ones `plan_criteria` leaves
    out, one per cell whose planned repeats lack an `ok` record or whose plan
    target's `ok` records split, by the reason `_records_reason` gives. Raises
    nothing."""
    return [r for r in results if r.metric == "records"]


def own_criteria(results: Iterable[CriterionResult]) -> list[CriterionResult]:
    """Return the results of `results` that judge one of the plan's own criteria:
    all but the `CellMetric` results, which `evaluate` adds on a cell's records
    for every plan. Raises nothing."""
    return [r for r in results if _own(r)]


def _own(r: CriterionResult) -> bool:
    """Whether result `r` judges one of the plan's own criteria, as `own_criteria`
    tells them."""
    return r.metric not in get_args(CellMetric)


def builtin_checks(results: Iterable[CriterionResult]) -> list[CriterionResult]:
    """Return the `semantics` and `verify` results of `results`, the built-in
    checks that count as criteria of every plan, as `plan_criteria` counts them,
    without being any of its own criteria. Raises nothing."""
    return [r for r in results if r.metric in ("semantics", "verify")]


RETAINED: tuple[CellMetric, ...] = ("semantics", "verify", "survivorship")
"""The metrics of the results that `evaluate` gives a cell on what the records
and attempts of its jobs hold, other than `records`, as the docstring of
`evaluate` describes them."""


def retained_reasons(
    plan: QualificationPlan, every: list[PlannedJob], verdict: PlanVerdict
) -> dict[str, list[str]]:
    """Return each job id of `every`, the `expand` list of `plan` that `evaluate`
    judged as `verdict`, with the reasons of the results of its cell that hold
    it, in `verdict` order: each `RETAINED` result that did not pass, and each
    result of one of the plan's `own_criteria` that failed on the job's plan
    target, as its `target` or `baseline_target`, as `criterion <phase>
    <metric> failed`. Raises nothing."""
    held: dict[str, list[tuple[str, list[Any] | None]]] = {}
    for r in verdict.results:
        sides: list[Any] | None = None
        if r.metric in RETAINED and r.verdict != "pass" and r.reason is not None:
            reason = r.reason
        elif _own(r) and r.verdict == "fail":
            words = " ".join(w for w in (r.phase, r.metric) if w)
            reason, sides = f"criterion {words} failed", [r.target, r.baseline_target]
        else:
            continue
        held.setdefault(json.dumps([r.job, r.cell]), []).append((reason, sides))
    found: dict[str, list[str]] = {}
    for job, cell, planned in _cells(plan, every):
        for reason, sides in held.get(json.dumps([job.name, cell]), []):
            for p in planned:
                if sides is None or p.target in sides:
                    found.setdefault(p.spec.job_id, []).append(reason)
    return found


def worst_verdict(verdicts: Iterable[Verdict]) -> Verdict:
    """Return the worst of `verdicts`, `fail` before `inconclusive` before `pass`,
    and `pass` when there is none, since a verdict holds only when every part
    of it agrees. Raises nothing."""
    found = set(verdicts)
    if "fail" in found:
        return "fail"
    if "inconclusive" in found:
        return "inconclusive"
    return "pass"


def _cells(
    plan: QualificationPlan, every: list[PlannedJob]
) -> list[tuple[PlanJob, dict[str, Any], list[PlannedJob]]]:
    """Return `(job, matrix values, planned jobs)` per cell of `plan`, whose
    `expand` list is `every`, in that order. Each run of the anchor is a cell of
    its own `anchor_jobs` job, which no criterion names, so it takes only the
    checks of a cell's records."""
    jobs = {job.name: job for job in [*plan.jobs, *anchor_jobs(plan)]}
    cells: dict[tuple[str, str], tuple[dict[str, Any], list[PlannedJob]]] = {}
    for planned in every:
        cell = cell_values(jobs[planned.job], planned.spec)
        cells.setdefault((planned.job, json.dumps(cell)), (cell, []))[1].append(planned)
    return [(jobs[name], cell, group) for (name, _), (cell, group) in cells.items()]


def cell_values(job: PlanJob, spec: JobSpec) -> dict[str, Any]:
    """Return the matrix values of `spec`, a JobSpec of the plan job `job`, in
    matrix order: the cell of `job` it belongs to. Raises nothing."""
    return {k: spec.ranks if k == "ranks" else spec.params[k] for k in job.matrix}


# The reason a planned repeat gives when it has no selected record, or by the
# status of a record that did not finish `ok`. `_records_reason` tries them in
# this order.
_UNRUN: dict[str | None, str] = {
    None: "missing record",
    "failed": "run failed",
    "skipped": "run skipped",
}


VERIFY_MISMATCH = "verify mismatch"
"""The reason of the `fail` result of a cell where a record, superseded or not,
failed with `verify_mismatch`."""


def read_back_wrong(r: RunRecord) -> bool:
    """Whether `r` failed with `verify_mismatch`: its verify read back data that
    differs from what it wrote, or found a promised property violated. A later
    attempt of its job that passes never undoes it, so `evaluate` and the
    summary's `verify mismatch` finding count every such record, selected or
    superseded. Raises nothing."""
    return r.error is not None and r.error.kind == ErrorKind.VERIFY_MISMATCH


UNSETTLED = "unsettled"
"""The start of the reason of the `inconclusive` `verify` result of a cell whose
records leave it unsettled, as `unsettled` gives it."""


def known_defect(r: RunRecord) -> bool:
    """Whether `r` read back wrong data (`read_back_wrong`) or holds a promised
    check with a violation. Raises nothing."""
    return read_back_wrong(r) or any(c.promised and c.violations for c in r.semantics)


def unsettled_record(r: RunRecord) -> str | None:
    """Return the words `job <job_id>: <kind>: <message>` of the error of `r`, or
    `job <job_id>: <status>, teardown <teardown>` without one, when `r` says that
    not every rank's findings reached rank 0 (`findings_complete` false), whatever
    its kind, a usage error or a skip included, since such a record cannot show
    that it ended before any rank's work. Else None. `unsettled` counts the words
    only in a cell where no record holds a known defect. Raises nothing."""
    if r.findings_complete is not False:
        return None
    if r.error is None:
        return f"job {r.job_id}: {r.status}, teardown {r.teardown}"
    return f"job {r.job_id}: {r.error.kind.value}: {r.error.message}"


def unsettled(records: Iterable[RunRecord]) -> str | None:
    """Return why `records`, every record of one cell, selected or superseded,
    leave it unsettled: `unsettled: ` and the `unsettled_record` words of the
    first record that has them, then `; <k> more` for the others. Return None
    when no record has them, or when one holds a known defect (`known_defect`),
    which fails the cell instead. A later record that passes never settles the
    cell. Raises nothing."""
    every = list(records)
    if any(known_defect(r) for r in every):
        return None
    why = [w for r in every if (w := unsettled_record(r)) is not None]
    if not why:
        return None
    more = f"; {len(why) - 1} more" if len(why) > 1 else ""
    return f"{UNSETTLED}: {why[0]}{more}"


TIMEOUTS_UNDECIDED = "timeouts undecided"
"""The reason of a `semantics.` violation count or share whose bound holds if its
checks' timed-out events were no violations and fails if they all were, or the
other way round, so only the timed-out events decide it."""

FIO_OPEN_BIN_UNDECIDED = "in fio's open top latency bin"
LATENCY_BIN_UNDECIDED = "latency bin undecided"
"""The reason of a `log_histogram` or `fio_histogram` percentile criterion whose
low end and high end, or the two ends of its ratio or difference with a baseline,
give different verdicts, with no repeat in fio's open top bin."""

_LATENCY_PERCENTILES = {
    "latency.p50_ns",
    "latency.p90_ns",
    "latency.p99_ns",
    "latency.p999_ns",
}

SPLIT_TARGET = "split target"
"""The reason of a result on a plan target whose `ok` records measured more than
one `target_key`, as the summary's `split target` finding reads them."""


def planned_records(
    site: SiteProfile | None,
    every: Sequence[PlannedJob],
    records: Sequence[RunRecord],
) -> dict[str, list[RunRecord]]:
    """Return the records of each job of `every`, the `expand` list of a plan on
    `site`, by `job_id`, from the one least to the one most fit to count by
    `recency`. A record is a job's when it holds the job's `job_id`, ran the
    job's work, as `work_mismatch` finds no difference, and, with `site`, ran
    the targets the job runs on that site, as `target_mismatch` finds no
    difference, so the records of a run of the plan on another site never count
    for this one. Without `site`, records on every mount count, because a site's
    mount replaces a plan's path at run time without changing the job id, and
    `evaluate` reads more than one `target_key` as a `split target`. Raises
    nothing."""
    return _bind(site, every, records)[0]


def wrong_work(
    site: SiteProfile | None,
    every: Sequence[PlannedJob],
    records: Sequence[RunRecord],
) -> list[tuple[RunRecord, str]]:
    """Return each record of `records` that holds the `job_id` of a job of `every`
    but ran other work, or with `site` other targets than the job runs there,
    with the reason `job <job_id>: <difference>` that `work_mismatch` or
    `target_mismatch` gives. `planned_records` never counts these, so the job
    stays missing. Raises nothing."""
    _, wrong, elsewhere = _bind(site, every, records)
    return [*elsewhere, *wrong]


def _bind(
    site: SiteProfile | None,
    every: Sequence[PlannedJob],
    records: Sequence[RunRecord],
) -> tuple[
    dict[str, list[RunRecord]], list[tuple[RunRecord, str]], list[tuple[RunRecord, str]]
]:
    """Return what `planned_records` and `wrong_work` return, then each record
    that holds a job's `job_id` but ran other targets than the job runs on
    `site`, with the reason `job <job_id>: <difference>` that `target_mismatch`
    gives, in `recency` order."""
    specs = {p.spec.job_id: p.spec for p in every}
    found: dict[str, list[RunRecord]] = {i: [] for i in specs}
    wrong, elsewhere = [], []
    for r in sorted(records, key=recency):
        if (spec := specs.get(r.job_id or "")) is None:
            continue
        if site is not None and (why := target_mismatch(spec, r)) is not None:
            elsewhere.append((r, f"job {r.job_id}: {why}"))
        elif (why := work_mismatch(spec, r)) is not None:
            wrong.append((r, f"job {r.job_id}: {why}"))
        else:
            found[spec.job_id].append(r)
    return found, wrong, elsewhere


def target_mismatch(spec: JobSpec, r: RunRecord) -> str | None:
    """Return how record `r` ran other targets than the expanded job `spec`, or
    None when it ran them. The record's target list and its neighbor's must hold
    the paths of the job's, in order and as templates, so a `$VAR` path compares
    unexpanded and a list in another order differs. A neighbor without its own
    targets runs on the victim's, which already compare. A list of another
    length compares nothing here, since `work_mismatch` names its count. The
    reason names the first entry that differs, counted from 1, as `record ran
    target 2 at /c, job runs /b`. Raises nothing."""
    ran_nb = None if r.neighbor is None else r.neighbor.target
    planned_nb = None if spec.neighbor is None else spec.neighbor.target
    sides = [
        ("target", r.target_list or [r.target.path_template], spec.target),
        ("neighbor target", ran_nb or [], planned_nb or []),
    ]
    for what, ran, planned in sides:
        ran, planned = _names(ran), _names(planned)
        if len(ran) != len(planned):
            continue
        for k, (got, want) in enumerate(zip(ran, planned), 1):
            if got != want:
                return f"record ran {what} {k} at {got}, job runs {want}"
    return None


def work_mismatch(spec: JobSpec, r: RunRecord) -> str | None:
    """Return how record `r` ran other work than the expanded job `spec`, or None
    when it ran the job's work. The record must hold the job's scenario, rank
    count, params, number of targets, and neighbor. Params compare as the
    scenario's params model reads them, every default filled in, so `4KiB` and
    `4096`, or a default left out and written, are the same work. A neighbor
    compares its scenario, ranks, placement, `lead_s`, `tail_s`, params, and
    number of targets, without `qos_cap_bps`, which a site gives, and without
    paths, which a site's mounts and each rank's `$VAR` expansion change. The
    reason names the first field that differs, as `record ran 1 rank, plan
    expands 256`. Raises nothing."""
    if r.scenario != spec.scenario:
        return f"record ran scenario {r.scenario}, plan expands {spec.scenario}"
    if (ranks := r.ranks.world_size) != spec.ranks:
        return f"record ran {_count(ranks, 'rank')}, plan expands {spec.ranks}"
    if diff := _param_diff(spec.scenario, r.params, spec.params):
        return f"record ran params {diff[0]}, plan expands {diff[1]}"
    ran = len(r.target_list or [r.target.path_template])
    planned = len(_names(spec.target))
    if ran != planned:
        return f"record ran {_count(ran, 'target')}, plan expands {planned}"
    return _neighbor_diff(r.neighbor, spec.neighbor)


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'s' * (n != 1)}"


def _full_params(scenario: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Return `params` as `scenario`'s params model dumps them with every default,
    or as they are when the model rejects them, as an older record's may be."""
    try:
        model = load_scenario(scenario).Params
        dumped: dict[str, Any] = model.model_validate(params).model_dump(mode="json")
    except ValidationError:
        return dict(params)
    return dumped


def _param_diff(
    scenario: str, ran: Mapping[str, Any], planned: Mapping[str, Any]
) -> tuple[str, str] | None:
    """Return the `k=v` words of the params whose values differ between `ran` and
    `planned` once `_full_params` fills them, the record's then the plan's, or
    None. A param one side lacks reads `absent`."""
    a, b = _full_params(scenario, ran), _full_params(scenario, planned)
    keys = sorted(
        k for k in a.keys() | b.keys() if a.get(k, _ABSENT) != b.get(k, _ABSENT)
    )
    if not keys:
        return None
    words = [
        ", ".join(f"{k}={_word(side.get(k, _ABSENT))}" for k in keys) for side in (a, b)
    ]
    return words[0], words[1]


_ABSENT = object()


def _word(value: Any) -> str:
    return "absent" if value is _ABSENT else json.dumps(value, sort_keys=True)


def _neighbor_diff(
    ran: NeighborSpec | None, planned: NeighborSpec | None
) -> str | None:
    """Return how the neighbor of a record, `ran`, differs from the job's,
    `planned`, as `work_mismatch` compares them, or None."""
    if ran is None or planned is None:
        if ran is planned:
            return None
        words = [
            "no neighbor" if n is None else f"neighbor {n.scenario}"
            for n in (ran, planned)
        ]
        return f"record ran {words[0]}, plan expands {words[1]}"
    if ran.scenario != planned.scenario:
        return f"record ran neighbor {ran.scenario}, plan expands {planned.scenario}"
    fields = ("ranks", "placement", "lead_s", "tail_s")
    if keys := [k for k in fields if getattr(ran, k) != getattr(planned, k)]:
        words = [
            ", ".join(f"{k}={_word(getattr(n, k))}" for k in keys)
            for n in (ran, planned)
        ]
        return f"record ran neighbor {words[0]}, plan expands {words[1]}"
    if diff := _param_diff(planned.scenario, ran.params, planned.params):
        return f"record ran neighbor params {diff[0]}, plan expands {diff[1]}"
    counts = [0 if t is None else len(_names(t)) for t in (ran.target, planned.target)]
    if counts[0] != counts[1]:
        words = [
            "the victim's target" if n == 0 else _count(n, "target") for n in counts
        ]
        return f"record ran neighbor on {words[0]}, plan expands {words[1]}"
    return None


def _latest(found: list[RunRecord]) -> RunRecord | None:
    return found[-1] if found else None


def _split(planned: list[PlannedJob], found: dict[str, list[RunRecord]]) -> bool:
    """Whether the `ok` records of one plan target of `planned` measured more than
    one `target_key`."""
    keys: dict[str, set[tuple[tuple[str, str], ...]]] = {}
    for p in planned:
        mounts = keys.setdefault(json.dumps(p.target), set())
        mounts.update(target_key(r) for r in found[p.spec.job_id] if r.status == "ok")
    return any(len(mounts) > 1 for mounts in keys.values())


def _records_reason(
    planned: list[PlannedJob],
    found: dict[str, list[RunRecord]],
    wrong: Mapping[str, str],
) -> str | None:
    """Return the `wrong_work` reason of the first planned repeat of the cell
    with no selected record and a record of other work, the latest of its
    `wrong` by job id, else `missing record` if a planned repeat has no selected
    record, else `run failed` if a selected record has status `failed`, else
    `run skipped` if one has status `skipped`, else `split target` if the `ok`
    records of a plan target of the cell are split, else None."""
    repeats = [_latest(found[p.spec.job_id]) for p in planned]
    for p, r in zip(planned, repeats):
        if r is None and p.spec.job_id in wrong:
            return wrong[p.spec.job_id]
    statuses = {None if r is None else r.status for r in repeats}
    reason = next((reason for s, reason in _UNRUN.items() if s in statuses), None)
    if reason is None and _split(planned, found):
        return SPLIT_TARGET
    return reason


class CheckCounts(Protocol):
    """The counts of one POSIX check, as a record's `SemanticsCheck` and a summary's
    `SemanticsRow` hold them."""

    @property
    def checked(self) -> int: ...
    @property
    def violations(self) -> int: ...
    @property
    def timed_out(self) -> int: ...


def check_state(checks: Iterable[CheckCounts]) -> CheckState:
    """Return the state of one property over `checks`: `violated` if any check has a
    violation, else `timed out` if any has a timeout, else `not checked` if no
    check judged an event, else `held`. A check of zero events tested nothing, so
    it never reads held. Raises nothing."""
    checked = violations = timed_out = 0
    for c in checks:
        checked += c.checked
        violations += c.violations
        timed_out += c.timed_out
    if violations:
        return "violated"
    if timed_out:
        return "timed out"
    return "held" if checked else "not checked"


_SEMANTICS_RESULTS: tuple[tuple[CheckState, Verdict, str], ...] = (
    ("violated", "fail", "promised property violated"),
    ("timed out", "inconclusive", "promised property inconclusive"),
    ("not checked", "inconclusive", "promised property not checked"),
)
"""The verdict and reason of a cell where a promised property is in a state that
did not hold, the most severe state first."""


def _semantics_reason(
    planned: list[PlannedJob], found: dict[str, list[RunRecord]]
) -> tuple[Verdict, str] | None:
    """Return the verdict and reason of the first `_SEMANTICS_RESULTS` state that a
    promised property of the cell is in, else None. A property is violated or timed
    out when a promised check of any record of the cell is, a replaced retry
    included, and not checked when its promised checks in the selected record of
    any planned repeat judged no event, as a missing record is judged per repeat."""
    ids = {p.spec.job_id for p in planned}
    every = [c for i in ids for r in found[i] for c in r.semantics if c.promised]
    states = {check_state(every)} & {"violated", "timed out"}
    for p in planned:
        if (r := _latest(found[p.spec.job_id])) is not None:
            groups: dict[str, list[SemanticsCheck]] = {}
            for check in r.semantics:
                if check.promised:
                    groups.setdefault(check.property, []).append(check)
            states |= {check_state(checks) for checks in groups.values()}
    for state, verdict, reason in _SEMANTICS_RESULTS:
        if state in states:
            return verdict, reason
    return None


def _cell_result(
    job: PlanJob,
    cell: dict[str, Any],
    repeats: int,
    metric: CellMetric,
    verdict: Verdict,
    reason: str,
) -> CriterionResult:
    """Return the result with `metric` of one cell of `job`, of `repeats` planned
    repeats, on the cell's records, not on a criterion."""
    return CriterionResult(
        job=job.name,
        cell=cell,
        target=job.target,
        baseline_target=None,
        repeats=repeats,
        phase=None,
        metric=metric,
        aggregate=None,
        observed=None,
        op=None,
        value=None,
        unit=None,
        verdict=verdict,
        reason=reason,
    )


def select_records(records: Sequence[RunRecord]) -> list[RunRecord]:
    """Return the records that count, in the order given: of the records with one
    `job_id` on one target, the latest `ok` one by `finished_at`, else the latest
    one, so a retried job counts once, and every record whose `job_id` is None.
    A target is the `fs_type` and `path_template` of each of `targets`, so the
    records of one plan run on two sites, whose job ids match because the site
    profiles give one plan target two mounts, all count."""
    latest: dict[tuple[str, tuple[tuple[str, str], ...]], RunRecord] = {}
    for r in sorted(records, key=recency):
        if r.job_id is not None:
            latest[(r.job_id, target_key(r))] = r
    return [
        r for r in records if r.job_id is None or latest[(r.job_id, target_key(r))] is r
    ]


def recency(r: RunRecord) -> tuple[bool, datetime]:
    """Return the sort key that orders a job's records from the one least to the
    one most fit to count: failed before `ok`, then by `finished_at`."""
    return r.status == "ok", r.finished_at


def target_key(r: RunRecord) -> tuple[tuple[str, str], ...]:
    """Return the `fs_type` and `path_template` of each of the targets of `r`, in
    `targets` order, which `select_records` and the summary's cells key on."""
    return tuple((t.fs_type, t.path_template) for t in r.targets or [r.target])


class PhaseWindow(Protocol):
    """The timing quality, stonewall, wall, and exhausted ranks of one phase, as a
    record's `PhaseRecord` and a summary's `PhaseRow` hold them."""

    @property
    def timing_quality(self) -> str: ...
    @property
    def stonewall_ns(self) -> int | None: ...
    @property
    def wall_ns(self) -> int: ...
    @property
    def exhausted_ranks(self) -> int | None: ...
    @property
    def world_size(self) -> int: ...


def fixed_work(phase: PhaseWindow) -> bool:
    """Whether `phase` did a fixed amount of work, as a phase without a stonewall
    does, and as a stonewall phase does when every rank ran out of ops before the
    stonewall. That holds when `wall_ns`, the longest rank duration, is below
    `stonewall_ns`, or when `exhausted_ranks` equals `world_size`, which also
    covers ranks whose `fsync_dir` sync ended after the stonewall
    (docs/metrics.md, `exhausted_ranks`). Raises nothing."""
    return (
        phase.stonewall_ns is None
        or phase.wall_ns < phase.stonewall_ns
        or phase.exhausted_ranks == phase.world_size
    )


def pace_judged(phase: PhaseWindow) -> bool:
    """Whether `phase` has good timing and did `fixed_work`, which are the phases
    that `phase_caveats` tests for `imbalanced` and the summary's `ranks kept
    pace` gate counts. A large skew bound alone lowers `concurrency_ratio`, so on
    a degraded phase the caveat would claim uneven finishes that did not happen,
    and a rank that ran to the stonewall makes fewer ops rather than finishing
    later. Raises nothing."""
    return phase.timing_quality == "good" and fixed_work(phase)


def stored_op_count_straggler(
    phase: PhaseWindow, ratio: float, duration_loads: Iterable[float]
) -> bool:
    """Detect an older fixed-work stonewall's op-count ratio by comparing it
    with the largest duration load. With no loads the basis cannot be inferred.
    See `stonewall_ns` in docs/metrics.md. Raises nothing for valid inputs."""
    if phase.stonewall_ns is None or not fixed_work(phase):
        return False
    duration_ratio = max(duration_loads, default=None)
    return duration_ratio is not None and not math.isclose(
        ratio, duration_ratio, rel_tol=1e-9
    )


def op_count_straggler(phase: PhaseRecord) -> bool:
    """Whether a fixed-work stonewall record stores its op-count straggler ratio.
    Raises nothing for a valid record."""
    loads = fixed_work_loads([(r.duration_ns, r.ops) for r in phase.per_rank])
    return stored_op_count_straggler(phase, phase.straggler_ratio, loads)


def rate_missed(scans: ScanRecord) -> bool:
    """Whether the paced scans `scans` did not hold their rate: `scans_per_s`
    below `RATE_MISSED_BELOW` of `scan_rate`, by `stats.below`. Raises
    nothing."""
    return below(scans.scans_per_s, RATE_MISSED_BELOW * Fraction(scans.scan_rate))


def phase_caveats(phase: PhaseRecord) -> tuple[str, ...]:
    """Return the caveats of `phase` alone, in `evaluate`'s words and this order:
    `degraded timing` when its timing is degraded, `work exhausted` when some ranks
    of a stonewall phase ran out of work while another ran to the stonewall, or
    when such a phase does not record how many ranks ran out,
    `imbalanced` when the phase is `pace_judged` and has
    `concurrency_ratio` below `IMBALANCED_BELOW`, or is a fio phase whose slowest
    rank's rate is below `IMBALANCED_BELOW` of the typical rank's, by its
    `straggler_ratio`, `rate missed` when a paced scan phase is `rate_missed`, and
    `copy not offloaded` when the phase's `copy_offload` judged that the NFS
    server did not do all of its `copy_file_range` copies itself. Each ratio
    compares with its bound by `stats.below` and `stats.above`.
    `evaluate` can reject a metric for the first two, and never for
    `imbalanced`, `rate missed`, or `copy not offloaded`, because a rate over the
    phase window is the time average of what the storage delivered, a missed rate
    is what it delivered, and so is a copy that moved through the client."""
    fixed = fixed_work(phase)
    degraded = phase.timing_quality == "degraded"
    scans = phase.scans
    # A time_based fio rank runs for its runtime however slow it is, and then
    # drains its queued IO, so a slow rank shows as fewer bytes, a longer duration,
    # or both, which `fio_loads` turns into its straggler_ratio (docs/metrics.md,
    # fio phases).
    slow_rate = phase.latency.method == "fio_histogram" and above(
        phase.straggler_ratio, 1 / IMBALANCED_BELOW
    )
    checks = (
        ("degraded timing", degraded),
        ("work exhausted", not fixed and phase.exhausted_ranks != 0),
        (
            "imbalanced",
            pace_judged(phase)
            and (below(phase.concurrency_ratio, IMBALANCED_BELOW) or slow_rate),
        ),
        ("rate missed", scans is not None and rate_missed(scans)),
        (
            "copy not offloaded",
            phase.copy_offload is not None and not phase.copy_offload.offloaded,
        ),
    )
    return tuple(reason for reason, found in checks if found)


def _repeats(
    planned: list[PlannedJob],
    target: str | list[str],
    found: dict[str, list[RunRecord]],
) -> list[RunRecord | None] | str:
    """Return the selected record of each repeat of one cell on plan `target`,
    or `SPLIT_TARGET` when that target's `ok` records are split."""
    mine = [p for p in planned if p.target == target]
    if _split(mine, found):
        return SPLIT_TARGET
    return [_latest(found[p.spec.job_id]) for p in mine]


def _cap(planned: list[PlannedJob], target: str | list[str]) -> float | None:
    """Return the neighbor's `qos_cap_bps` in one cell's jobs on plan `target`: the
    plan's, else the site mount's that `expand` filled in, else None. Every cell
    has a job on each of its targets."""
    neighbor = next(p.spec.neighbor for p in planned if p.target == target)
    return None if neighbor is None else neighbor.qos_cap_bps


def _judge(
    c: Criterion,
    job: PlanJob,
    cell: dict[str, Any],
    repeats: int,
    own: list[RunRecord | None] | str,
    baseline: list[RunRecord | None] | str | None,
    cap: float | None,
    baseline_cap: float | None,
    raws: Raws,
) -> CriterionResult:
    """Judge `c` on one cell of `job`, of `repeats` planned repeats, `cap` and
    `baseline_cap` being the `qos_cap_bps` of the neighbor beside the `own` and
    the `baseline` repeats, or None when neither the plan nor the site gives
    one. A side given as a reason, such as `SPLIT_TARGET`, makes the result
    inconclusive with that reason."""
    observed = _observed(c, own, baseline, cap, baseline_cap, raws)
    open_from_ns = None
    if isinstance(observed, tuple):
        observed, open_from_ns = observed
    reason = observed if isinstance(observed, str) else None
    verdict: Verdict = "inconclusive"
    if not isinstance(observed, str):
        verdict = "pass" if _holds(c, observed) else "fail"
    return CriterionResult(
        job=c.job,
        cell=cell,
        target=job.target,
        baseline_target=c.baseline_target,
        repeats=repeats,
        phase=c.phase,
        metric=c.metric,
        aggregate=c.aggregate,
        observed=None if isinstance(observed, str) else observed,
        op=c.op,
        value=c.value,
        unit=c.unit,
        verdict=verdict,
        reason=reason,
        compare=c.compare,
        plane=c.plane,
        open_from_ns=open_from_ns,
    )


def _observed(
    c: Criterion,
    own: list[RunRecord | None] | str,
    baseline: list[RunRecord | None] | str | None,
    cap: float | None,
    baseline_cap: float | None,
    raws: Raws,
) -> float | tuple[float, int] | str:
    """Return the observed value, with the bin edge for a fio lower bound,
    or the reason the criterion is inconclusive. Judge a semantics count or
    a latency percentile at both ends of its aggregate range. A baseline
    comparison needs a semantics value without a bound and no percentile in
    fio's open top bin in every repeat. It judges a percentile's ratio or
    difference at two ends, the job's low ends against the baseline's high
    ends and its high ends against the baseline's low ends."""
    if isinstance(own, str):
        return own
    if isinstance(baseline, str):
        return baseline
    records = [r for r in [*own, *(baseline or [])] if r is not None]
    if len({(r.scenario_version, r.neighbor_version) for r in records}) > 1:
        return "scenario versions differ"
    values = _values(c, own, cap, high=False if baseline is None else None)
    if isinstance(values, str):
        return values
    aggregate = AGGREGATES[c.aggregate]
    semantics = c.metric.startswith("semantics.")
    percentile = c.metric in _LATENCY_PERCENTILES
    if baseline is None:
        highs = _values(c, own, cap, high=True) if semantics or percentile else values
        if isinstance(highs, str):
            return highs
        low = aggregate(values)
        if _holds(c, low) != _holds(c, aggregate(highs)):
            if semantics:
                return TIMEOUTS_UNDECIDED
            if _values(c, own, cap) == FIO_OPEN_BIN_UNDECIDED:
                return FIO_OPEN_BIN_UNDECIDED
            return LATENCY_BIN_UNDECIDED
        if not percentile:
            return low
        # `_values` returned numbers, so every repeat has a record with the phase.
        phases = [p for r in own if r and (p := _criterion_phase(r, c.phase))]
        recorded = [float(_metric(p, c.metric)) for p in phases]
        observed = aggregate(_held(recorded, values, highs))
        for phase in phases:
            edge = phase.latency.open_from_ns
            if edge is not None and observed >= edge:
                return observed, edge
        return observed
    base = _values(c, baseline, baseline_cap)
    if isinstance(base, str):
        return base
    base_highs = _values(c, baseline, baseline_cap, high=True) if semantics else base
    own_highs = _values(c, own, cap, high=True) if semantics else values
    if own_highs != values or base_highs != base:
        return TIMEOUTS_UNDECIDED
    # `_values` returned numbers, so every repeat on both sides has a record.
    reason = _confound(c, [r for r in own if r], [r for r in baseline if r], raws)
    if reason is not None:
        return reason
    difference = c.compare == "difference"
    if not difference and aggregate(base) == 0:
        return "null metric"
    if percentile:
        own_lo = _values(c, own, cap, high=False)
        if isinstance(own_lo, str):
            return own_lo
        own_hi = _values(c, own, cap, high=True)
        if isinstance(own_hi, str):
            return own_hi
        base_lo = _values(c, baseline, baseline_cap, high=False)
        if isinstance(base_lo, str):
            return base_lo
        base_hi = _values(c, baseline, baseline_cap, high=True)
        if isinstance(base_hi, str):
            return base_hi
        if difference:
            low = aggregate(own_lo) - aggregate(base_hi)
            high = aggregate(own_hi) - aggregate(base_lo)
        else:
            low = aggregate(own_lo) / aggregate(base_hi)
            high = aggregate(own_hi) / aggregate(base_lo)
        if _holds(c, low) != _holds(c, high):
            return LATENCY_BIN_UNDECIDED
        values = _held(values, own_lo, own_hi)
        base = _held(base, base_lo, base_hi)
    if difference:
        return aggregate(values) - aggregate(base)
    return aggregate(values) / aggregate(base)


def _holds(c: Criterion, observed: float) -> bool:
    """Whether `observed`, in the record's base unit, meets the bound of `c`, by
    `stats.below` for `>=` and `stats.above` for `<=`, so a ratio or difference
    that its counts put exactly at the bound meets it though its float lands a few
    ulps past."""
    bound = Fraction(c.value) * UNITS[c.unit].scale
    if c.op == ">=":
        return not below(observed, bound)
    return not above(observed, bound)


def _values(
    c: Criterion,
    repeats: list[RunRecord | None],
    cap: float | None,
    high: bool | None = None,
) -> list[float] | str:
    """Return the metric of every repeat, or the first repeat's reason to be
    inconclusive, with `high` as `repeat_value` takes it."""
    values = []
    for record in repeats:
        value = repeat_value(record, c.phase, c.metric, c.timing, cap, high)
        if isinstance(value, str):
            return value
        values.append(value)
    return values


def _held(recorded: list[float], lows: list[float], highs: list[float]) -> list[float]:
    """Hold each repeat's recorded percentile inside its range from `_values`."""
    return [
        min(max(value, lo), hi)
        for value, lo, hi in zip(recorded, lows, highs, strict=True)
    ]


def _confound(
    c: Criterion, own: list[RunRecord], base: list[RunRecord], raws: Raws
) -> str | None:
    """Return why the two sides of a `baseline_target` criterion differ in more than
    its `vary` says, or agree on a mount key it lists, or None, as
    `confound_reason` words their `confounds`."""
    return confound_reason(confounds(own, base, c.vary, c.phase, raws))


def confound_reason(found: Confounds) -> str | None:
    """Return the first reason of `found` as `<label>: <keys>`, its keys sorted:
    `confounded mount options`, `confounded clients` with the `cpus` keys,
    `confounded toolchain`, `confounded stop`, then `vary keys did not change`,
    or None when it holds none. A reason that names `EFFECTIVE_CPUS_UNKNOWN`
    ends with `; ALLOCATION_HINT`. Raises nothing."""
    for label, keys in (
        ("confounded mount options", found.mount),
        ("confounded clients", found.clients | found.cpus),
        ("confounded toolchain", found.toolchain),
        ("confounded stop", found.stop),
        ("vary keys did not change", found.unchanged),
    ):
        if keys:
            hint = f"; {ALLOCATION_HINT}" if EFFECTIVE_CPUS_UNKNOWN in keys else ""
            return f"{label}: {', '.join(sorted(keys))}{hint}"
    return None


class Confounds(NamedTuple):
    """What the two sides of an A/B differ in beyond its `vary`. `mount` and
    `clients` hold the keys that `confounded_keys` finds in the sides' records,
    each as `_configurations` gives it, without the keys of `PAIRED` and the
    keys that `confounds` leaves out of the configurations. `clients` also
    holds the client keys that `confounds` finds in the `client_keys` of the
    sides' records and `CLIENT_FACTS_INCOMPLETE`, which under `clients` in
    `vary` it names with the client keys above as one `AGENT_CLIENT_DIFFERS`
    reason. `cpus` holds the `evidence.allocation_confound` of the sides' CPU
    allocations, or when that is None and `_paired` finds `CPUS_KEY`, its
    `PAIRED` reason. `toolchain` holds the `evidence.toolchain_confound` of the
    sides' `node_digests`, each digest paired with its node's client facts, or
    when that is None and `_paired` finds `TOOLS_KEY`, its `PAIRED` reason. It
    is empty when `vary` lists `toolchain`. `stop` holds the
    `evidence.stop_confound` of how each side's phase ended, as `phase_stop`
    words it, or when that is None and `_paired` finds `STOP_KEY`, its `PAIRED`
    reason. `unchanged` holds each key that `vary` lists, other than `"*"`,
    `clients`, and `toolchain`, that is a client key or whose values make up
    the same `_mixture` of both sides' records, among their measured ranks and
    among their nodes."""

    mount: set[str]
    clients: set[str]
    cpus: set[str]
    toolchain: set[str]
    unchanged: set[str]
    stop: set[str]

    def differences(self) -> set[str]:
        """Return every key and reason that the sides differ in: `mount`,
        `clients`, `cpus`, `toolchain`, and `stop` together, without the
        `unchanged` keys of `vary`. Raises nothing."""
        return self.mount | self.clients | self.cpus | self.toolchain | self.stop


def confounds(
    own: Sequence[RunRecord],
    base: Sequence[RunRecord],
    vary: Collection[str],
    phase: str,
    raws: Raws | None = None,
    *,
    by_node: bool = False,
) -> Confounds:
    """Return the `Confounds` of an A/B whose sides ran the records `own` and
    `base`, judged on the measured phase named `phase`, with the records' raw
    docs in `raws`. Each record of a side holds the configurations of its
    measured ranks and those of its nodes (`_configurations`), and a record
    without that phase counts for nothing. A record counts once on its side,
    each configuration an equal share of its list, and two records are alike
    only when both of their lists are (`_record_shares`). So a rank that ran no
    op beside one that did counts for nothing among the measured ranks, a
    node's share of those is its share of its record's ranks that ran an op,
    each node of a rank on a measured target counts once among the nodes,
    whether its ranks ran ops or not, and the measured ranks of a record are
    compared together with its nodes. A configuration's host is its node's own
    when every record of both sides holds `ranks.node_hosts`, else its
    record's `ranks.nodes`. `clients` in `vary` only permits a client change,
    because a scheduler picks the nodes and both sides landing on the same ones
    is the best case. It first finds the client keys that differ in the
    records' `client_keys`: every such key unless `vary` lists `clients`, and
    under `clients` only those of `NODE_FACT_KEYS` and `MODULES_KEYS`, and
    only when a record of either side is of a `CLIENT_BOUND` scenario. That
    check also gives `CLIENT_FACTS_INCOMPLETE` when a record on either side has
    facts that `client_facts_gap` finds incomplete, because unknown facts on
    both sides are no evidence of the same client. A client's modules count
    only when every record of both sides measured a target that the client
    serves and every node shows it, as `drop_unshared_modules` keeps them. The
    configurations leave out the keys that check found and each key that
    `vary` allows: the keys it lists but those of `PAIRED`, every mount key
    under `"*"`, the client keys under `clients` but those that check
    compares, and `TOOLS_KEY` under `toolchain`. So no vary entry but
    `toolchain` leaves out a key of `PAIRED`. Under `clients`, the client keys
    that differ in the `client_keys` or in the configurations of an A/B with a
    `CLIENT_BOUND` record, and `CLIENT_FACTS_INCOMPLETE`, make one
    `AGENT_CLIENT_DIFFERS: <keys>` reason, because such a scenario's rate
    measures the client's CPUs as much as the filesystem. For the same reason,
    whatever `vary` lists, the `CLIENT_BOUND` records of the two sides whose
    phase `phase` is a raw phase give as `cpus` the
    `evidence.allocation_confound` of their CPU allocations, each read by
    `evidence.record_allocation` from its docs in `raws`, rank by rank with each
    rank's node facts: `EFFECTIVE_CPUS_UNKNOWN` when one is unknown, else a
    reason when the allocations, their ranks, or their pairing with the clients
    make up different shares of the two sides. With `by_node`, the CPU
    comparison is `evidence.node_allocation_confound` of the two sides' CPU
    allocations in local rank order on each node. The `PAIRED` CPU reason
    still applies when that comparison finds no difference. A record without
    docs in `raws` counts as unknown. A neighbor's rank adds its node on the
    neighbor's target to its record's nodes (`_configurations`). Raises nothing."""
    raws = raws or {}
    clients = drop_unshared_modules(
        [client_keys(r) for r in own], [client_keys(r) for r in base]
    )
    names = {k for doc in clients[0] + clients[1] for k in doc}
    bound = "clients" in vary and any(r.scenario in CLIENT_BOUND for r in [*own, *base])
    shown = (
        names
        if "clients" not in vary
        else names & {*NODE_FACT_KEYS, *MODULES_KEYS.values()}
        if bound
        else set()
    )
    own_docs, base_docs = (
        [[[{k: v for k, v in d.items() if k in shown}]] for d in side]
        for side in clients
    )
    client = confounded_keys(own_docs, base_docs, ())
    if shown and any(client_facts_gap(r) for r in [*own, *base]):
        client.add(CLIENT_FACTS_INCOMPLETE)
    hosts = all(r.ranks.node_hosts for r in [*own, *base])
    mine, theirs = (
        [
            held
            for r, doc in zip(side, docs)
            if (held := _configurations(r, phase, doc, hosts, raws))[0]
        ]
        for side, docs in zip((own, base), clients)
    )
    allowed = ({*vary} | (names - shown) | client) - set(PAIRED)
    if "toolchain" in vary:
        allowed.add(TOOLS_KEY)
    if "*" in vary:
        keys = {k for held in [*mine, *theirs] for cs in held for c in cs for k in c}
        allowed |= keys - names - set(PAIRED)
    found = confounded_keys(mine, theirs, allowed | set(PAIRED))
    paired = _paired(mine, theirs, allowed | found)
    client |= found & names
    if bound and client:
        client = {f"{AGENT_CLIENT_DIFFERS}: {', '.join(sorted(client))}"}
    if by_node:
        cpus = node_allocation_confound(
            _node_allocations(own, phase, raws), _node_allocations(base, phase, raws)
        )
    else:
        cpus = allocation_confound(
            _allocations(own, phase, raws), _allocations(base, phase, raws)
        )
    cpus = cpus or (PAIRED[CPUS_KEY] if CPUS_KEY in paired else None)
    stops = [
        [phase_stop(p) for r in side if (p := _criterion_phase(r, phase))]
        for side in (own, base)
    ]
    tools = toolchain_confound(
        *([t for r in side for t in node_digests(r)] for side in (own, base))
    ) or (PAIRED[TOOLS_KEY] if TOOLS_KEY in paired else None)
    stop = stop_confound(*stops) or (PAIRED[STOP_KEY] if STOP_KEY in paired else None)
    return Confounds(
        mount=found - names,
        clients=client,
        cpus=set() if cpus is None else {cpus},
        toolchain=set() if tools is None or "toolchain" in vary else {tools},
        unchanged={
            k
            for k in set(vary) - {"*", "clients", "toolchain"}
            if k in names or _mixture(mine, k) == _mixture(theirs, k)
        },
        stop=set() if stop is None else {stop},
    )


def _allocations(
    side: Sequence[RunRecord], phase: str, raws: Raws
) -> list[Allocation | None]:
    """Return the `record_allocation` of each `CLIENT_BOUND` record of `side`
    whose raw phase is `phase`, from its docs in `raws`, None for a record whose
    allocation is unknown."""
    return [
        None
        if (p := _criterion_phase(r, phase)) is None
        else record_allocation(r, p, raws.get(r.run_id, {}).get(phase) or [])
        for r in side
        if r.scenario in CLIENT_BOUND and raw_phase(r.scenario, phase)
    ]


def _node_allocations(
    side: Sequence[RunRecord], phase: str, raws: Raws
) -> list[NodeAllocation | None]:
    """Return the `NodeAllocation` of each `CLIENT_BOUND` record of `side` whose
    raw phase is `phase`, from its docs in `raws`, or None when its
    `known_allocation` is unknown or misses a rank."""
    out: list[NodeAllocation | None] = []
    for r in side:
        if r.scenario not in CLIENT_BOUND or not raw_phase(r.scenario, phase):
            continue
        slots = raws.get(r.run_id, {}).get(phase) or []
        cpus = known_allocation(slots) if _criterion_phase(r, phase) else None
        if cpus is None or len(cpus) != r.ranks.world_size:
            out.append(None)
            continue
        ranks_per_node = r.ranks.world_size // r.ranks.num_nodes
        out.append(
            tuple(
                cpus[i : i + ranks_per_node]
                for i in range(0, len(cpus), ranks_per_node)
            )
        )
    return out


def phase_stop(phase: PhaseWindow) -> str:
    """Return how `phase` ended: `fixed work` without a stonewall, `work cap` when
    its ranks ran out of work before the stonewall (`fixed_work`), and `duration`
    when the stonewall ended it. Raises nothing."""
    if phase.stonewall_ns is None:
        return "fixed work"
    return "work cap" if fixed_work(phase) else "duration"


def mount_keys(fs_type: str, mount_options: Mapping[str, str]) -> dict[str, str]:
    """Return what an A/B compares of a mount: `fs_type` and every mount option but
    `SERVER_ADDRESS_KEYS`. Raises nothing."""
    kept = {k: v for k, v in mount_options.items() if k not in SERVER_ADDRESS_KEYS}
    return {"fs_type": fs_type, **kept}


def _configurations(
    r: RunRecord, phase: str, doc: Mapping[str, Any], hosts: bool, raws: Raws
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the configurations of record `r` in its measured phase `phase`,
    the victim's in a neighbor job: one for each measured rank, a rank of that
    phase that ran an op, or every rank of it when none did, and one for each
    node and target of a rank of any phase of `r` on a target that a measured
    rank measured, or of a neighbor's rank on the neighbor's target, each pair
    once. So a target list entry that no rank measured never counts, and a
    record without that phase has none. A rank's configuration is `doc`, the
    `client_keys` of `r` that a side kept, as the rank's node gives them, with
    the `mount_keys` of its target and its node's `tools_digest` under
    `TOOLS_KEY` when known. As the node gives them, `ranks.nodes` is the node's
    own host when `hosts` and `ranks.node_hosts` names it, and each of
    `NODE_FACT_KEYS` and each key of `MODULES_KEYS` in `doc` is the node's own
    value, None for a node without facts or without that module. A rank's
    `target` indexes `targets`, and a rank without one, of a one-target job or
    of a record written before ranks held it, ran on `target`. The rank reads
    the options of that mount as its own node recorded it in
    `node_facts[].mounts`, or the target's `mount_options`, which rank 0's node
    recorded, when its node recorded no such mount. A measured rank's
    configuration also holds how the phase ended, as `phase_stop` words it,
    under `STOP_KEY`, and in a `CLIENT_BOUND` record whose phase is a raw
    phase, the rank's CPUs as `evidence.known_allocation` reads them from its
    docs in `raws`, when it does, under `CPUS_KEY`."""
    found = _criterion_phase(r, phase)
    if found is None:
        return [], []
    facts = {f.node: f for f in r.node_facts or []}
    targets = r.targets or [r.target]

    def config(x: PerRankRecord) -> dict[str, Any]:
        f = facts.get(x.node)
        held = dict(doc)
        if hosts and x.node < len(r.ranks.node_hosts):
            held["ranks.nodes"] = (r.ranks.node_hosts[x.node],)
        for key in NODE_FACT_KEYS:
            held[key] = (
                None if f is None else getattr(f, key.removeprefix("node_facts."))
            )
        for name, key in MODULES_KEYS.items():
            if key in doc:
                modules = None if f is None else f.modules
                held[key] = None if modules is None else modules.get(name)
        if f is not None and f.tools_digest is not None:
            held[TOOLS_KEY] = f.tools_digest
        i = x.target or 0
        t = r.target if x.target is None else targets[i]
        mounts = [] if f is None else f.mounts
        mount = mounts[i] if i < len(mounts) else None
        options = t.mount_options if mount is None else mount.options
        return held | mount_keys(t.fs_type, options)

    cpus: Sequence[float] = ()
    if r.scenario in CLIENT_BOUND and raw_phase(r.scenario, phase):
        cpus = known_allocation(raws.get(r.run_id, {}).get(phase) or []) or ()
    allocated = dict(enumerate(cpus))
    measured = [x for x in found.per_rank if x.ops > 0] or found.per_rank
    ranks = []
    for x in measured:
        entry = config(x) | {STOP_KEY: phase_stop(found)}
        if x.rank in allocated:
            entry[CPUS_KEY] = allocated[x.rank]
        ranks.append(entry)
    on = {x.target for x in measured}
    on |= {x.target for p in r.phases if p.role == "neighbor" for x in p.per_rank}
    nodes = {(x.node, x.target): x for p in r.phases for x in p.per_rank}
    return ranks, [config(x) for x in nodes.values() if x.target in on]


def _paired(
    a: Sequence[Held], b: Sequence[Held], excluded: Collection[str]
) -> set[str]:
    """Return each key of `PAIRED` outside `excluded` whose values sides `a`
    and `b`, each record as `_configurations` gives it, pair differently: the
    configurations without the keys of `excluded` and of `PAIRED`, but with the
    key and with each key of `PAIRED` before it that did not differ, make up a
    different share of the two sides by `_record_shares`, which counts a
    configuration without the key as holding None, both as the records hold
    them and as `_guessed` fills their missing tools digests. So a side whose
    measured ranks pair their tools digests, CPUs, or stops differently with
    their hosts, client facts, modules, or mounts, with one another, or with
    the configurations of their records' nodes differs, and a crossing of two
    keys of `PAIRED` names the later one. A key that no configuration of one
    side holds, as for a side whose records name no tools digest, or that has
    one value in every configuration of both sides that holds it, as for a node
    without a digest beside nodes that all ran the same tools, never differs.
    Raises nothing."""
    configs = [c for held in [*a, *b] for cs in held for c in cs]
    keys = {k for c in configs for k in c} - set(excluded) - set(PAIRED)
    sides = [(a, b), _guessed(a, b)]
    found: set[str] = set()
    for key in PAIRED:
        held = [
            {c[key] for h in side for cs in h for c in cs if key in c}
            for side in (a, b)
        ]
        if key in excluded or not all(held) or len(held[0] | held[1]) < 2:
            continue
        if any(
            _record_shares(x, keys | {key}) == _record_shares(y, keys | {key})
            for x, y in sides
        ):
            keys.add(key)
        else:
            found.add(key)
    return found


def _guessed(a: Sequence[Held], b: Sequence[Held]) -> tuple[list[Held], list[Held]]:
    """Return the records of sides `a` and `b` with each configuration holding
    the one tools digest that the configurations of both sides with its
    `ranks.nodes`, its node's host when every record names its nodes' hosts,
    hold, when they hold exactly one. So a configuration without a digest takes
    its host's, a configuration with one keeps it, and a host that names no
    digest or two leaves its configurations as they were. Raises nothing."""
    digests: dict[Any, set[Any]] = {}
    for c in (c for h in [*a, *b] for cs in h for c in cs if TOOLS_KEY in c):
        digests.setdefault(c.get("ranks.nodes"), set()).add(c[TOOLS_KEY])

    def guess(c: Mapping[str, Any]) -> Mapping[str, Any]:
        found = digests.get(c.get("ranks.nodes"), set())
        return {**c, TOOLS_KEY: next(iter(found))} if len(found) == 1 else c

    def fill(side: Sequence[Held]) -> list[Held]:
        return [[[guess(c) for c in cs] for cs in h] for h in side]

    return fill(a), fill(b)


TOOLS_KEY = "node_facts.tools_digest"
"""The key of the `tools_digest` of a rank's node in its `_configurations`."""
CPUS_KEY = "rank.effective_cpus"
"""The key of a measured rank's CPUs in its `_configurations`."""
STOP_KEY = "phase.stop"
"""The key of how a measured rank's phase ended in its `_configurations`."""
PAIRED = {
    TOOLS_KEY: f"{TOOLS_DIGEST_DIFFERS} by client",
    CPUS_KEY: f"{EFFECTIVE_CPUS_DIFFERS} by client",
    STOP_KEY: f"{STOP_DIFFERS} by client",
}
"""The keys of `_configurations` that `confounded_keys` leaves to `_paired`, in
the order `_paired` judges them, each with the reason that `confounds` gives
when `_paired` finds it and the rule of its kind finds nothing."""
NODE_FACT_KEYS = ("node_facts.cpu_model", "node_facts.cpus", "node_facts.kernel")
"""The `client_keys` names of the `NodeFacts` fields an A/B compares."""
MODULES_KEYS = {
    name: f"node_facts.modules.{name}"
    for names in CLIENT_MODULES.values()
    for name in names
}
"""The `client_keys` name of each module of `evidence.CLIENT_MODULES`, such as
`node_facts.modules.nfs`."""
CLIENT_FACTS_INCOMPLETE = "node_facts incomplete"
"""The client confound of an A/B with a record whose facts are incomplete."""
CLIENT_BOUND = AGENT_SCENARIOS
"""The scenarios whose agents spend most of their time on the client's CPUs, so
that `clients` in `vary` cannot waive a difference in the clients' CPUs,
kernels, or modules."""
AGENT_CLIENT_DIFFERS = "agent client differs"
"""The start of the client confound of a `CLIENT_BOUND` A/B under `clients` in
`vary` whose clients' CPUs, kernels, or modules differ or are unknown."""


def client_keys(r: RunRecord) -> dict[str, Any]:
    """Return what an A/B compares of the client side of record `r`: its hosts,
    rank count, `tool.platform`, the rank 0 host's kernel release, under
    `NODE_FACT_KEYS`, each node's CPU model, CPU count, and kernel, None for a
    record whose `node_facts` is missing or empty, and, under `MODULES_KEYS`,
    for each module of the clients of
    `record_clients`, each node's `ModuleIdentity` of it, None also when a node
    lacks `modules` or that module. A record on ext4 has no module key, as its
    targets use no client module. With the nodes sorted by the three node facts
    together, a fact is its runs of equal values, each with its share of the
    nodes. So records whose nodes hold each combination of the facts in the same
    shares are the same client, on other hosts, in another order, or at another
    node count, while nodes that pair the facts differently are not. A module
    key sorts the nodes by the three facts and that module together and is its
    runs of equal module values in that order, each with its share, so a module
    that the sides pair differently with the node facts differs too. Raises
    nothing."""
    found: dict[str, Any] = {
        "ranks.nodes": tuple(r.ranks.nodes),
        "ranks.world_size": r.ranks.world_size,
        "tool.platform": r.tool.platform,
    }
    fields = [k.removeprefix("node_facts.") for k in NODE_FACT_KEYS]
    facts = [tuple(getattr(f, x) for x in fields) for f in r.node_facts or []]
    nodes = sorted(facts, key=repr)
    for i, key in enumerate(NODE_FACT_KEYS):
        found[key] = _runs([n[i] for n in nodes]) if nodes else None
    for name in (n for c in record_clients(r) for n in CLIENT_MODULES[c]):
        shown = [
            None if f.modules is None else f.modules.get(name)
            for f in r.node_facts or []
        ]
        paired = sorted(zip(facts, shown), key=repr)
        found[MODULES_KEYS[name]] = (
            _runs([m for _, m in paired]) if shown and None not in shown else None
        )
    return found


def _runs(values: Sequence[Any]) -> tuple[tuple[Any, Fraction], ...]:
    """Return the runs of equal values of `values`, in order, each with its share
    of `values`."""
    return tuple((v, Fraction(len(list(g)), len(values))) for v, g in groupby(values))


def drop_unshared_modules(
    a: list[dict[str, Any]], b: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the `client_keys` docs of sides `a` and `b` without each of
    `MODULES_KEYS` that a doc of either side lacks or holds None for. So a module
    counts only when every record of both sides measured a target that its client
    serves and every node shows it: NFS against Lustre compares no modules, a
    record written before PRISM recorded modules never reads as another client,
    and a module that an unrelated mount loads on some nodes, such as `rpcrdma`
    beside a TCP mount, is no difference. Raises nothing."""
    unshared = {
        k for k in MODULES_KEYS.values() if any(d.get(k) is None for d in a + b)
    }
    return (
        [{k: v for k, v in d.items() if k not in unshared} for d in a],
        [{k: v for k, v in d.items() if k not in unshared} for d in b],
    )


def _record_shares(
    side: Sequence[Held], keys: Collection[str]
) -> dict[Hashable, Fraction]:
    """Return the `shares` of the records of `side` by what each holds of
    `keys`: for each of its lists of configurations, in order, the share of the
    list that holds each combination of their values, a key a configuration
    lacks counting as the value None. So two records are alike only when each
    of their lists is. Raises nothing."""
    return shares(
        [
            tuple(
                frozenset(
                    shares([frozenset((k, c.get(k)) for k in keys) for c in cs]).items()
                )
                for cs in held
            )
            for held in side
        ]
    )


def _mixture(side: Sequence[Held], key: str) -> tuple[dict[Hashable, Fraction], ...]:
    """Return, for the first list of configurations of the records of `side`,
    then for the second, and so on, the share of each value of `key` over the
    configurations of those lists, each record counting once and each
    configuration an equal part of its list, a key a configuration lacks
    counting as the value None. So one record of `x` and `y` holds the same
    shares as a record of `x` and a record of `y`. Raises nothing."""
    found = []
    for lists in zip(*side):
        values: dict[Hashable, Fraction] = {}
        for cs in lists:
            for c in cs:
                value = c.get(key)
                values[value] = values.get(value, Fraction(0)) + Fraction(
                    1, len(lists) * len(cs)
                )
        found.append(values)
    return tuple(found)


def differing_keys(a: Sequence[Held], b: Sequence[Held]) -> set[str]:
    """Return the keys whose values make up a different share of the records of
    side `a` than of side `b`, as `_record_shares` counts them. So hosts `x, x,
    y` against `x, y, y`, one configuration per record, differ, `x` three
    times against `x` once does not, one record of `x` and `y` differs from a
    record of `x` and a record of `y`, and a record with `x` in both of its
    lists beside one with `y` in both differs from a record with `x` in its
    first list and `y` in its second beside one with the reverse. A key with
    one value in every configuration of both sides differs exactly when the
    sides' records make up different shares by which of their lists are empty,
    so those keys share one comparison. Raises nothing."""
    configs = [c for held in [*a, *b] for cs in held for c in cs]
    keys = {k for c in configs for k in c}
    varied = {k for k in keys if len({c.get(k) for c in configs}) > 1}
    found = {k for k in varied if _record_shares(a, {k}) != _record_shares(b, {k})}
    if varied != keys and _list_shapes(a) != _list_shapes(b):
        found |= keys - varied
    return found


def _list_shapes(side: Sequence[Held]) -> dict[Hashable, Fraction]:
    """Return the `shares` of the records of `side` by which of their lists of
    configurations are empty. Raises nothing."""
    return shares([tuple(bool(cs) for cs in held) for held in side])


def confounded_keys(
    a: Sequence[Held], b: Sequence[Held], allowed: Collection[str]
) -> set[str]:
    """Return the keys outside `allowed` that `differing_keys` finds. When the
    whole configurations, without `allowed` and those keys, make up a different
    share of side `a` than of side `b` by `_record_shares`, also return each
    other key whose value is not the same in every configuration of both sides,
    because the sides pair its values differently. So `{x: 0, y: 1}, {x: 1, y:
    0}` against `{x: 0, y: 0}, {x: 1, y: 1}`, one configuration per record or
    all in one list of one record, gives `x` and `y`, though each key alone has
    the same shares. Raises nothing."""
    found = differing_keys(a, b) - set(allowed)
    configs = [c for held in [*a, *b] for cs in held for c in cs]
    left = {k for c in configs for k in c} - set(allowed) - found
    if _record_shares(a, left) == _record_shares(b, left):
        return found
    return found | {k for k in left if len({c.get(k) for c in configs}) > 1}


def repeat_value(
    record: RunRecord | None,
    phase_name: str,
    metric: str,
    timing: Literal["good", "any"],
    cap: float | None,
    high: bool | None = None,
) -> float | str:
    """Return `metric` of the measured phase `phase_name` in one repeat, or the
    reason the repeat makes a criterion on it with `timing` inconclusive, with `cap`
    the neighbor cap as `_run_condition` takes it and `high` the high end of a
    `semantics.` count or of a latency percentile's range. For a `log_histogram`
    or `fio_histogram` percentile, `high=True` gives the high end and `high=False`
    the low end of `stats.percentile_bounds`, and both give `null metric` when the
    record lacks `min_ns` or `max_ns`. An `exact` percentile is its own low and high
    end. `high=None` gives the recorded value, or the reason a comparison cannot
    use a repeat in fio's open top bin.
    A repeat with no record gives `missing record`, and one whose record has
    status `failed` or `skipped` gives
    `run failed` or `run skipped`. A stonewall phase whose every rank ended before
    the stonewall did `fixed_work`, so a `straggler_ratio` criterion judges its
    stored duration ratio as on a fixed-work phase. It gets `work exhausted` when
    that phase's record holds the op-count ratio instead, as `op_count_straggler`
    finds in a record written before the runner stored the duration ratio, because
    a rank that ran out made all its ops however slow it was (docs/metrics.md,
    `stonewall_ns`)."""
    if record is None or record.status != "ok":
        return _UNRUN[None if record is None else record.status]
    phase = _criterion_phase(record, phase_name)
    if phase is None:
        return "null metric"
    good = timing == "good"
    caveats = phase_caveats(phase)
    if good and (reason := _run_condition(record, phase, caveats, cap)):
        return reason
    if "work exhausted" in caveats or (
        metric == "straggler_ratio" and op_count_straggler(phase)
    ):
        return "work exhausted"
    if metric.startswith("semantics."):
        value = _semantics_value(record, metric, high is True)
    else:
        value = _metric(phase, metric)
        if metric in _LATENCY_PERCENTILES and value is not None:
            latency = phase.latency
            edge = latency.open_from_ns
            if high is None:
                if edge is not None and value >= edge:
                    return FIO_OPEN_BIN_UNDECIDED
            elif latency.method != "exact":
                if latency.min_ns is None or latency.max_ns is None:
                    return "null metric"
                lo, hi = percentile_bounds(
                    value, latency.method, latency.min_ns, latency.max_ns, edge
                )
                value = hi if high else lo
    if value is None:
        return "null metric"
    if good and (reason := _rank_overlap(metric, record, phase)):
        return reason
    if good and metric in _RATE_METRICS and over_report(record, phase):
        return "backend over-report"
    return float(value)


def _criterion_phase(record: RunRecord, name: str) -> PhaseRecord | None:
    """Return the measured phase `name`; in a neighbor job, the victim's."""
    return next(
        (
            p
            for p in record.phases
            if p.name == name
            and p.kind is SpanKind.MEASURED
            and p.sweep_nodes is None
            and p.role != "neighbor"
            and p.pass_ in (None, "contended")
        ),
        None,
    )


def _run_condition(
    record: RunRecord, phase: PhaseRecord, caveats: tuple[str, ...], cap: float | None
) -> str | None:
    """Return why the run makes `phase` inconclusive under `timing: good`. The
    neighbor's rate is judged against `cap`, the plan's or the site's, when one is
    declared, since the job id leaves the cap out and a record can predate a raised
    cap. Otherwise the record's `qos_cap_ratio` is to the cap the job ran under."""
    if "degraded timing" in caveats:
        return "degraded timing"
    if record.client_idle is False:
        return "client not idle"
    effect = phase.neighbor_effect
    if effect is None:
        return None
    if above(effect.baseline_drift, MAX_BASELINE_DRIFT):
        return "baseline drift"
    ratio = effect.qos_cap_ratio if cap is None else effect.neighbor_bps / cap
    if ratio is not None and below(ratio, MIN_QOS_CAP_RATIO):
        return "neighbor below cap"
    return None


def over_report(record: RunRecord, phase: PhaseRecord) -> bool | None:
    """Whether `phase` of `record` counts more bytes than its backend saw: its
    `bytes` above `OVER_REPORT` times its `server_observed_bytes`. Zero observed
    bytes over-report any positive claim.

    None when the backend bytes are null, or when the backend need not see every
    byte the phase counts inside its window, so that a deficit says nothing about
    the window. The backend sees them all under `io_mode` `direct`. Under
    `buffered` only a `_ONE_WAY` scenario is judged. Its writes reach the backend
    inside the window only under `durability` `fsync`, and its reads only after a
    `cold` cache in a run without `hot` or `assign` `all` whose ops read each file
    once. A version 2 `_REREADS` record reread one checkpoint, so it does that only
    at `iterations` 1. A version 3 load reads each event's own checkpoint, so it
    does that at any `events`. A record whose `io_mode` is null names no IO mode to
    judge, and the record's `io_mode` and `durability` are the victim's, so a
    neighbor's phase is never judged. Raises nothing."""
    observed = phase.server_observed_bytes
    if observed is None or record.io_mode is None or phase.role == "neighbor":
        return None
    if record.io_mode == "buffered":
        way = _ONE_WAY.get(record.scenario)
        if way == "write":
            seen = record.durability == "fsync"
        elif way == "read":
            cold = phase.cache is not None and phase.cache.policy == "cold"
            once = (
                record.scenario not in _REREADS
                or record.params.get("iterations", 1) == 1
            )
            seen = (
                cold
                and once
                and record.params.get("hot") is not True
                and record.params.get("assign") != "all"
            )
        else:
            seen = False
        if not seen:
            return None
    num, den = OVER_REPORT
    return phase.bytes * den > observed * num


def _rank_overlap(metric: str, record: RunRecord, phase: PhaseRecord) -> str | None:
    """Return why `phase`'s ranks started too far apart for `metric`, or None."""
    rate = metric in _RATE_METRICS
    herd = metric == "herd_ratio" or metric.startswith("onset_latency.")
    if herd and _window_too_wide(phase, phase.onset_latency.p50_ns):
        return "start window wider than op"
    hot = record.params.get("hot") is True
    if rate and hot and _window_too_wide(phase, phase.latency.p50_ns):
        return "start window wider than op"
    return None


def _window_too_wide(phase: PhaseRecord, op_ns: int | None) -> bool:
    """Whether the ranks' first ops started too far apart to overlap: the start
    window `skew_bound_ns + first_op_offset_max_ns` exceeds `op_ns *
    START_WINDOW_K`, or an input is null."""
    offset = phase.first_op_offset_max_ns
    if offset is None or op_ns is None:
        return True
    return phase.skew_bound_ns + offset > op_ns * START_WINDOW_K


def _metric(phase: PhaseRecord, metric: str) -> Any:
    value: Any = phase
    for part in metric.split("."):
        value = None if value is None else getattr(value, part)
    return value


def _semantics_value(
    record: RunRecord, metric: str, high: bool = False
) -> float | None:
    """Return the `semantics.<property>.<field>` metric of `record`, or None when
    the record has no check of the property, for `violations` and
    `violation_share` when its checks judged no event, and for `faults` when they
    judged no event, met no timeout, and met no fault. A checker counts a
    timed-out event in `checked`, so with `high` the violations and their share
    count every timed-out event as a violation, the high end of what the checks
    allow."""
    _, prop, field = metric.split(".")
    checks = [c for c in record.semantics if c.property == prop]
    if not checks:
        return None
    sums = {
        "violations": sum(c.violations for c in checks),
        "checked": sum(c.checked for c in checks),
        "timed_out": sum(c.timed_out for c in checks),
        "faults": sum(sum(c.faults.values()) for c in checks),
    }
    if field in ("checked", "timed_out"):
        return sums[field]
    if field == "faults":
        tried = sums["checked"] + sums["timed_out"] + sums["faults"]
        return sums["faults"] if tried else None
    if not sums["checked"]:
        return None
    violations = sums["violations"] + (sums["timed_out"] if high else 0)
    if field == "violation_share":
        return violations / sums["checked"]
    return violations
