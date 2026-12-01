# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Account for every attempt of a campaign: classify each attempt by the markers
that fetch brought to the campaign dir and the record its log tail names, and
count the attempts of each plan cell, so a failure that a later attempt hid stays
visible (docs/summary.md#survivorship)."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from prism_bench.pathcheck import naming
from prism_bench.plan.evaluate import cell_values
from prism_bench.plan.expand import PlannedJob, distinct_jobs
from prism_bench.plan.model import QualificationPlan
from prism_bench.record import RunRecord
from prism_bench.remote.campaign import (
    RECORD_LINE,
    Campaign,
    CampaignJob,
    job_dir,
    named_records,
)
from prism_bench.summary import (
    ENDED,
    AttemptRow,
    CellState,
    Outcome,
    SurvivorshipRow,
    param_text,
    plan_target_label,
)

# 128 plus the signal number (bash(1), EXIT STATUS), for the signals that the
# launch preamble traps and that a scheduler's kill sends. These numbers are the
# same on every POSIX system.
_SIGNALS = {129: "SIGHUP", 130: "SIGINT", 137: "SIGKILL", 143: "SIGTERM"}
# The line each rank prints when it starts or ends a stage, which says nothing of
# why an attempt ended.
_STAGE_LINE = re.compile(r"prism: rank \d+ \w+ (start|end)( \S+ s)?")
_SETUP_START = re.compile(r"^prism: rank \d+ setup start$", re.MULTILINE)
_EVIDENCE_MISSING = (
    "evidence missing: the attempt was submitted but left no marker, so it may have run"
)
_REFUSAL_MISSING = (
    "evidence missing: the attempt left no marker and no refusal or fence of it is"
    " recorded, so it may have run"
)
_CLAIMED_FENCED = (
    "evidence missing: a step may have claimed the attempt before a later"
    " attempt's claim fenced it, so it may have run"
)
_UNANSWERED = (
    "submit unanswered: no answer from the scheduler is recorded for an attempt"
    " that a submit step may have claimed, so it may have run"
)
_REFUSAL_GONE = (
    "evidence missing: the refused marker of the attempt is gone, and a failed"
    " scheduler call may still have queued a run, so it may have run"
)
_COUNT_UNSETTLED = "no exit code, so a rank may have started after the count was read"
# The first line of a `log.tail` that fetch wrote from a log it read whole.
_COUNT_LINE = re.compile(r"ranks_started (\d+)")
# The name of an attempt dir, its number.
_ATTEMPT = re.compile(r"[1-9][0-9]*")


@dataclass(frozen=True)
class AttemptMarkers:
    """The markers of one attempt dir in a campaign dir, as fetch writes them:
    `exit_code` None and `started` and `cancel` False when the file is absent, or
    for a number that does not parse, `ranks_started` the count on the first line
    of `log.tail`, None without that line, and `tail` the rest of `log.tail`, None
    when absent."""

    exit_code: int | None = None
    started: bool = False
    cancel: bool = False
    ranks_started: int | None = None
    tail: str | None = None


def classify(
    job: CampaignJob, n: int, m: AttemptMarkers, own: RunRecord | None
) -> tuple[Outcome, str | None]:
    """Return the outcome of attempt `n` of `job`, whose markers are `m` and whose
    log tail names `own`, a record of the job, and the reason it is not `ok`,
    None for `ok` and `in_flight`. The first match wins:

    1. `own`: its `status`, with its error kind and message.
    2. An attempt that `job.submitting` lists, whose scheduler call may still
       answer: `in_flight`. One that `job.unresolved` lists, which a submit
       step may have claimed with no answer from the scheduler since, or whose
       refusal no `refused` marker shows any more: `incomplete`, as status
       reads them, a `cancel` marker included, since no cancel stops a run
       that the call queues later.
    3. A `cancel` marker, or the newest attempt of a cancelled job: `cancelled`.
    4. The newest attempt of a submitted or running job, or an attempt without
       an `exit_code` of a job whose `other_runs` lists a live run, which may be
       that attempt's: `in_flight`.
    5. The newest attempt of a job that status found fetched `incomplete`, and
       every attempt of a job that status found fetched `older_attempt`, since
       `job` does not name the older attempt that lacks evidence: `incomplete`,
       because one more fetch may bring its record or its markers.
    6. The newest attempt of a job whose `exit_code` status read and whose
       `exit_code` marker is not here: `incomplete`, because fetch has not
       brought its markers.
    7. An attempt that `job.submitted` lists and that has no marker at all:
       `incomplete`, because the scheduler took it and the evidence of whether
       it ran is gone, as after a purge, or after someone outside the campaign
       cancelled it while it was pending, which no marker tells apart.
    8. An attempt without an `exit_code` that has a `started` marker or a log
       tail and that a non-null `job.submitted` does not list: `incomplete`.
       Status adds each attempt in which it reads a `handle`, a `started` marker
       other than `unset`, or an `exit_code`, so no status has found such a
       marker in this attempt, as when a fetch brought the markers of a run that
       a hung submit step queued after the last status, and the run may still be
       live.
    9. `ranks_started` 0 and an `exit_code`: `not_started`, because no rank
       reached setup before the attempt ended, so it ran no benchmark code,
       unless the log tail holds a rank's setup start line, which contradicts
       that count: `incomplete`. Fetch tests for the `exit_code` before it
       reads the log and sends no `exit_code` while the log tail of its
       attempt waits, so such a count describes the log that the attempt left
       when it ended. Without an `exit_code` the count may come from a read
       while the attempt ran, before a rank started: `incomplete`.
    10. No `started` marker and no sign that a rank started, `ranks_started`
       above 0 or a rank's setup start line in the log tail: `not_started` when
       the attempt has no marker at all and `job.refused` lists it, because its
       scheduler call failed, or `job.fenced` does and `job.claimed` does not,
       because a later attempt's claim created its dir, else `incomplete`. A
       fence of an attempt that `job.claimed` lists proves nothing, because a
       later claim also fences an attempt whose dir a purge removed. An attempt
       without a marker that neither list names may have run, as one whose
       claim never had an answer, one of a `campaign.json` whose null
       `job.submitted` says nothing of it, or one whose acceptance no poll saw
       before a purge. An exit code or a tail shows the preamble ran, and one
       more fetch may count its ranks. A sign that a rank started outranks a
       missing `started` marker, which a purge or a failed stat can leave.
    11. An `exit_code` with no log tail: `incomplete`.
    12. Otherwise: `lost`, with the exit code and the tail's last line that says
       why, because a failure the attempt met may not happen again.

    Pure, and raises nothing."""
    if own is not None:
        if own.status == "ok":
            return "ok", None
        e = own.error
        why = "error" if e is None else f"{e.kind.value}: {e.message}"
        return own.status, _cut(why)
    if n in job.submitting:
        return "in_flight", None
    if n in job.unresolved:
        return "incomplete", _REFUSAL_GONE if n in job.refused else _UNANSWERED
    newest = n == job.attempt
    if m.cancel or (newest and job.state == "cancelled"):
        return "cancelled", "cancelled"
    if (newest and job.state in ("submitted", "running")) or (
        job.other_runs and m.exit_code is None
    ):
        return "in_flight", None
    if job.incomplete is not None and (newest or job.incomplete == "older_attempt"):
        return "incomplete", f"fetched incomplete: {job.incomplete}"
    if newest and m.exit_code is None and job.exit_code is not None:
        return "incomplete", "markers not fetched"
    if m == AttemptMarkers() and n in (job.submitted or ()):
        return "incomplete", _EVIDENCE_MISSING
    if (
        m.exit_code is None
        and (m.started or m.tail is not None)
        and job.submitted is not None
        and n not in job.submitted
    ):
        return "incomplete", "markers not read by status"
    shown = bool(m.tail and _SETUP_START.search(m.tail))
    if m.ranks_started == 0:
        if shown:
            return "incomplete", "rank count contradicts the log tail"
        if m.exit_code is None:
            return "incomplete", _COUNT_UNSETTLED
        return "not_started", "no rank started"
    if not m.started and not (m.ranks_started or shown):
        if m.exit_code is None and m.tail is None:
            if n in job.refused:
                return "not_started", "submit refused"
            if n in job.fenced and n not in job.claimed:
                return "not_started", "fenced by a later attempt's claim"
            if n in job.fenced:
                return "incomplete", _CLAIMED_FENCED
            return "incomplete", _REFUSAL_MISSING
        return "incomplete", "rank start not known"
    if m.exit_code is not None and m.tail is None:
        return "incomplete", "log tail not fetched"
    if m.exit_code is None:
        head = "no exit code"
    else:
        signal = _SIGNALS.get(m.exit_code)
        head = f"exit {m.exit_code}" + (f" ({signal})" if signal else "")
    last = _last_line(m.tail or "")
    return "lost", f"{head}, no record" + (f": {last}" if last else "")


def _last_line(tail: str) -> str | None:
    """Return the last line of `tail` that is not blank, does not name a record,
    and is no rank's stage line, stripped and cut, or None."""
    lines = [
        line
        for line in map(str.strip, tail.splitlines())
        if line and not RECORD_LINE.search(line) and not _STAGE_LINE.fullmatch(line)
    ]
    return _cut(lines[-1]) if lines else None


def _cut(text: str) -> str:
    return text if len(text) <= 160 else text[:160] + "..."


def attempt_rows(
    directory: Path, campaign: Campaign, name: str, records: Iterable[RunRecord]
) -> list[AttemptRow]:
    """Return one row per attempt of each job of `campaign`, whose campaign dir is
    `directory` and whose name in the report is `name`, in `campaign.json` job
    then attempt order, each classified by `classify` from the markers fetch
    wrote there and the first record of the job that its log tail names. The
    attempts run from 1 to the greatest of the job's `attempt`, the number of
    its highest attempt dir in `directory`, and 1 for a job that `records`, the
    records that the report judges, hold a record of. An attempt with no dir
    there reads as one with no marker. An attempt above the job's `attempt`
    reads `incomplete` with the `_unlisted` reason instead, because its evidence
    shows that `campaign.json` is older than the records, as in a copy of the
    campaign dir that missed another copy's submit, so `classify` would judge it
    on lists that lack it. Raises `OSError` when a marker exists and cannot be
    read, and what `named_records` raises."""
    ran = {r.job_id for r in records}
    unlisted: tuple[Outcome, str | None] = ("incomplete", _unlisted(directory))
    rows = []
    for job in campaign.jobs:
        here = directory / job_dir(job) / "attempts"
        dirs = [int(p.name) for p in _listed(here) if _ATTEMPT.fullmatch(p.name)]
        top = max([job.attempt, *dirs, int(job.job_id in ran)])
        for n in range(1, top + 1):
            m = _markers(here / str(n))
            own = next(
                (
                    r
                    for i, r in named_records(directory, job, n)
                    if (r.run_id, r.job_id) == (i, job.job_id)
                ),
                None,
            )
            outcome, reason = unlisted if n > job.attempt else classify(job, n, m, own)
            rows.append(
                AttemptRow(
                    campaign=name,
                    job_id=job.job_id,
                    job=job.job,
                    role=job.role,
                    attempt=n,
                    outcome=outcome,
                    exit_code=m.exit_code,
                    run_id=None if own is None else own.run_id,
                    reason=reason,
                )
            )
    return rows


def _listed(directory: Path) -> list[Path]:
    """Return the entries of `directory` that are dirs, none when it is absent.
    Raises `OSError` when it exists and cannot be listed."""
    try:
        return [p for p in directory.iterdir() if p.is_dir()]
    except FileNotFoundError:
        return []


def _unlisted(directory: Path) -> str:
    """The reason of an attempt that the `campaign.json` of the campaign dir
    `directory` does not list."""
    return (
        "campaign.json is older than its records: it lists no such attempt; run"
        f" prism remote status --campaign {directory}, which merges the"
        " campaign.json that submit uploaded"
    )


def _markers(attempt: Path) -> AttemptMarkers:
    def number(name: str) -> int | None:
        try:
            with naming(attempt / name):
                return int((attempt / name).read_text())
        except (FileNotFoundError, ValueError):
            return None

    path = attempt / "log.tail"
    count, tail = None, None
    if path.is_file():
        with naming(path):
            tail = path.read_text("utf-8", errors="replace")
        first, _, rest = tail.partition("\n")
        if (line := _COUNT_LINE.fullmatch(first)) is not None:
            count, tail = int(line[1]), rest
    return AttemptMarkers(
        exit_code=number("exit_code"),
        started=(attempt / "started").is_file(),
        cancel=(attempt / "cancel").is_file(),
        ranks_started=count,
        tail=tail,
    )


def survivorship(
    name: str,
    plan: QualificationPlan,
    planned: Sequence[PlannedJob],
    attempts: Sequence[AttemptRow],
    labels: Mapping[str, str],
) -> list[SurvivorshipRow]:
    """Return one row per plan cell of `planned`, the `expand` list of `plan`, in
    expansion order, counting the plan attempts of `attempts`, the attempts of the
    campaign named `name`. A cell is the JobSpecs of one plan job and target that
    differ only in `repeat_index`, and a job id that two plan jobs share counts in
    the first one's cell, and each run of the plan's anchor is a cell of its own.
    Its label is the job, `k=v` for each matrix value, and the target, renamed by `labels` as `prism report --label` names it. Its state
    is the first of `in flight` and `incomplete` when an attempt is, `lost` when
    one is, `complete` when the last attempt that ended of every job id is `ok`,
    `failed` or `skipped` when that of some job id is, else `missing`. Pure, and
    raises nothing."""
    jobs = {j.name: j for j in plan.jobs}
    cells: dict[str, tuple[PlannedJob, dict[str, Any], list[str]]] = {}
    for p in distinct_jobs(planned):
        values = {} if p.spec.anchor else cell_values(jobs[p.job], p.spec)
        key = json.dumps([p.job, p.target, values])
        cells.setdefault(key, (p, values, []))[2].append(p.spec.job_id)
    lost = lost_by_job(attempts)
    rows = []
    for p, values, ids in cells.values():
        mine = [a for a in attempts if a.job_id in ids]
        counts = Counter(a.outcome for a in mine)
        last = {a.job_id: a.outcome for a in mine if a.outcome in ENDED}
        target = plan_target_label(p.target, labels)
        words = [p.job, *(f"{k}={param_text(v)}" for k, v in values.items()), target]
        rows.append(
            SurvivorshipRow(
                campaign=name,
                job=p.job,
                target_label=target,
                cell_label=" ".join(words),
                scenario=p.spec.scenario,
                ranks=p.spec.ranks,
                planned=len(ids),
                attempts=sum(counts[o] for o in ENDED),
                ok=counts["ok"],
                failed=counts["failed"],
                skipped=counts["skipped"],
                lost=counts["lost"],
                cancelled=counts["cancelled"],
                not_started=counts["not_started"],
                in_flight=counts["in_flight"],
                incomplete=counts["incomplete"],
                state=_state(counts, [last.get(i) for i in ids]),
                lost_detail=[t for i in ids for t in lost.get(i, [])],
            )
        )
    return rows


def _state(counts: Counter[Outcome], ends: Sequence[Outcome | None]) -> CellState:
    if counts["in_flight"]:
        return "in flight"
    if counts["incomplete"]:
        return "incomplete"
    if counts["lost"]:
        return "lost"
    if all(e == "ok" for e in ends):
        return "complete"
    if "failed" in ends:
        return "failed"
    if "skipped" in ends:
        return "skipped"
    return "missing"


def attempt_doubt(outcome: Outcome) -> Literal["lost", "unknown"] | None:
    """Return `lost` for a lost attempt and `unknown` for an incomplete or
    in-flight attempt. Return None for other outcomes. Pure. Raises nothing."""
    if outcome == "lost":
        return "lost"
    if outcome in ("incomplete", "in_flight"):
        return "unknown"
    return None


def lost_by_job(
    attempts: Sequence[AttemptRow], unknown: bool = False
) -> dict[str, list[str]]:
    """Return each job id of `attempts` with a lost attempt and its lost attempts
    in order, each as `job <job_id> attempt <n>: <reason>`. With `unknown`, an
    `incomplete` or `in_flight` attempt counts too, as `job <job_id> attempt <n>
    (outcome unknown): <reason>`, with `in flight` for the reason of an
    `in_flight` one, because the `lost` input of `evaluate` must not let a retry
    that passed hide an attempt whose outcome no evidence settles yet. Pure, and
    raises nothing."""
    lost: dict[str, list[str]] = {}
    for a in attempts:
        doubt = attempt_doubt(a.outcome)
        if doubt == "lost":
            text = f"job {a.job_id} attempt {a.attempt}: {a.reason}"
        elif unknown and doubt == "unknown":
            why = a.reason or "in flight"
            text = f"job {a.job_id} attempt {a.attempt} (outcome unknown): {why}"
        else:
            continue
        lost.setdefault(a.job_id, []).append(text)
    return lost
