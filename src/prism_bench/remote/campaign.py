# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`Campaign`, the `prism.campaign/v1` document of one plan run on a cluster, the
pure state machine over it, where `reconcile` derives each job's state from the
markers and queue of a `Snapshot` and `next_action` names the next command, and the
campaign commands `submit`, `status`, `cancel`, and `list_campaigns`."""

from __future__ import annotations

import base64
import binascii
import contextlib
import errno
import fcntl
import functools
import hashlib
import itertools
import json
import math
import os
import posixpath
import re
import secrets
import shutil
import stat
import sys
import threading
import time
import zlib
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal, NoReturn, TypedDict, get_args

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
)

import prism_bench
from prism_bench.errors import (
    EnvUnsupportedError,
    ErrorKind,
    IoError,
    ScenarioError,
    UsageError,
    load_model,
)
from prism_bench.pathcheck import naming
from prism_bench.plan.evaluate import target_mismatch, work_mismatch
from prism_bench.plan.expand import PlannedJob, distinct_jobs, expand, load_plan
from prism_bench.plan.model import JobSpec, PlanJob, QualificationPlan
from prism_bench.record import (
    RunRecord,
    TargetInfo,
    publish_file,
    sync_dir,
    warn_unsynced,
)
from prism_bench.remote.bundle import deployed_digest
from prism_bench.remote.exec import (
    Access,
    StepResult,
    StepTimeout,
    int_line,
    read_script,
    run_step,
)
from prism_bench.remote.facts import is_shared
from prism_bench.remote.policy import Collector, job_nodes, reading_path
from prism_bench.remote.sched import QUEUE_PARSERS, Phase, QueueEntry
from prism_bench.scenarios import load_scenario
from prism_bench.sites.profile import (
    LOCAL_KILL_GRACE_S,
    Limits,
    SiteProfile,
    load_site,
)
from prism_bench.sites.render import nodes_for
from prism_bench.source import source_digest
from prism_bench.storage.faults import cleaning_up, close_named
from prism_bench.storage.posix import closing_on_error

State = Literal[
    "planned",
    "submitted",
    "running",
    "succeeded",
    "failed",
    "lost",
    "cancelled",
    "ambiguous",
]

# Row 11 of docs/remote.md#states: two misses this far apart on the cluster clock
# outlast squeue lag and NFS attribute caching.
LOST_AFTER_S = 60

# Rows 4, 5, and 7 of docs/remote.md#states. A terminal phase counts as not in the
# queue.
_QUEUED_STATE: Mapping[Phase, State] = {
    "pending": "submitted",
    "active": "running",
    "unknown": "ambiguous",
}
_FINISHED = frozenset({"succeeded", "failed"})
RETRYABLE = ("failed", "lost", "ambiguous")
_STUCK = (*RETRYABLE, "cancelled")
Incomplete = Literal["stale_tail", "missing_record", "older_attempt"]
_INCOMPLETE_WHY: Mapping[Incomplete, str] = {
    "stale_tail": "whose log.tail here is missing or not the one the log on the"
    " cluster gives now, or whose last read failed",
    "missing_record": "whose log.tail names a record that the cluster holds and"
    " this campaign dir lacks",
    "older_attempt": "whose job has an older attempt with a marker or a record on"
    " the cluster that this campaign dir lacks, or with a log.tail here that is"
    " missing or not the one the log on the cluster gives now",
}


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class JudgedRecord(_Model):
    """One `run_id` that the log tail of the job's newest attempt names.
    `dev`, `ino`, `size`, `mtime_ns`, and `ctime_ns` are the device, inode,
    byte size, modification time in ns, and change time in ns from a stat
    before the read.
    `spec` is the SHA-256 hex digest of the job's JobSpec as JSON if the record
    has status `ok`, that run id, and the job's id, and null otherwise. `ok`
    says whether it is an ok record of the job's work on its targets
    (row 2 of docs/remote.md#states)."""

    run_id: str
    dev: int
    ino: int
    size: NonNegativeInt
    mtime_ns: int
    ctime_ns: int
    spec: str | None
    ok: bool


class CampaignJob(_Model):
    """One job of a campaign. `role` `canary` marks the jobs that run before any plan
    job. `attempt` is 0 until the first submit, `handle` is the scheduler's job id
    alone, and `absent_since` is the cluster epoch second of the first poll that
    missed the handle. `log_tail` is the local path fetch writes when it brings the
    attempt's markers, log tail, and record back, so it is null until then.
    `judged` holds the verdicts from the last check of records named by the
    newest attempt's log tail. Status and fetch reuse a verdict while the
    record file's stat fields and any JobSpec digest in the verdict match.
    `incomplete` says why the fetched evidence of the attempts of a job that is not
    submitted or running is known to be incomplete, as status finds it, so
    `next_action` names a fetch before any retry or report, and is null otherwise.
    `submitted` lists the attempts the scheduler took, from submit's `submitted`
    lines, and from each attempt in which status finds a `handle`, a `started`
    marker other than `unset`, or an `exit_code`, or whose run it adopts from the
    queue while `submitting` and `unresolved` are empty, so the report can tell
    an attempt whose markers are gone from one that never went out. A new job
    starts with it empty, and it is null in a
    campaign.json that a PRISM before it wrote, which says nothing of the
    attempts before. `claimed` lists each attempt that submit sent a step to
    claim, written to campaign.json before the step can claim it, unless the
    step's `unclaimed` line says that it did not (`_Release`). Submit adds none
    once the step's timeout has passed or its kill on a stop has begun, but a
    write that was already running can still complete, so an attempt can be
    listed that the step never got. The copy that a step uploads lists each
    attempt that the step may claim. It is empty in a
    campaign.json that a PRISM before it wrote. `refused` lists the
    attempts whose scheduler call failed, from submit's `rejected` lines and the
    `refused` markers status finds, and `fenced` the attempts in which status
    finds the `fenced` marker that a later attempt's claim writes when it
    creates the attempt's dir, which it also does for a claimed attempt whose
    dir a purge removed. So the report reads an attempt without a marker as not
    started only when `refused` lists it, or when `fenced` lists it and
    `claimed` does not. A failed call may still have queued a run, so a refusal
    settles an older attempt only while status finds its `refused` marker.
    Each poll also adds to `submitted`, `refused`, and `fenced` the attempts
    that the same lists of the job in the uploaded copy name, and to `claimed`
    those of the copy's `claimed` unless the copy's newest `uploads` id is one
    that this campaign.json lists (`_merged`). `other_runs` lists the handles
    of the job's live queued runs other than its newest attempt's, as status
    finds them, such as a run of an older attempt that a hung submit step
    started after a retry, so `next_action` reads the job as in flight, submit
    sends it no new attempt, and cancel stops each of those runs that the queue
    lists with the job's tag. `submitting` lists the older attempts whose
    submit step status.sh found running before it read the queue, with no
    answer then and no `exit_code` or refusal since, so `next_action` reads the
    job as in flight, because that step may still queue a run, and the report
    reads each as in flight. `unresolved` lists the other older attempts that
    have a dir, or that `claimed` or `refused` lists, with no `handle`,
    `started` other than `unset`, `exit_code`, or `refused` marker, that
    `submitted` does not list, and that `fenced` lists only when `claimed` or
    `refused` does too, so `next_action` asks the user and the report reads each
    as incomplete."""

    job_id: str
    job: str
    role: Literal["canary", "plan"]
    nodes: PositiveInt
    state: State = "planned"
    attempt: NonNegativeInt = 0
    handle: str | None = None
    absent_since: int | None = None
    exit_code: int | None = None
    log_tail: str | None = None
    judged: list[JudgedRecord] = Field(default_factory=list)
    incomplete: Incomplete | None = None
    submitted: list[PositiveInt] | None = None
    claimed: list[PositiveInt] = Field(default_factory=list)
    refused: list[PositiveInt] = Field(default_factory=list)
    fenced: list[PositiveInt] = Field(default_factory=list)
    other_runs: list[str] = Field(default_factory=list)
    submitting: list[PositiveInt] = Field(default_factory=list)
    unresolved: list[PositiveInt] = Field(default_factory=list)


class CampaignDeploy(_Model):
    """The PRISM `version` the campaign runs, and the bundle `digest`, null in
    preinstalled mode."""

    version: str
    digest: str | None


class Campaign(_Model):
    """One campaign, cached in `<campaign dir>/campaign.json`. `site` and `plan` are
    the absolute paths of their copies in the campaign dir, `remote_dir` is
    `<workdir>/campaigns/<name>`, and `nonce` is a random id that tells this
    campaign from another one staged under the same name. `max_job_minutes` and
    `kill_grace_s` are the site limits the node-hour bound counts per run.
    `mounts` holds the site mount path of each plan target that has one, and
    `cache_drop` the site's cache drop, as the canary ran them. `cluster` is the
    qualifier of the first `id;cluster` handle line. `spend_unknown` is true when
    status rebuilt the campaign from a copy that an earlier PRISM uploaded without
    job attempts, so submit refuses it. `max_node_hours` is the
    `--max-node-hours` of the newest submit that selected a job to send, null
    before one. `deferred_side_files` counts the records and side files, and
    `deferred_markers` the attempt markers, that the cluster offered to the newest
    fetch and that its caps left for a later one, so `next_action` names a fetch
    before the report while any is left, because the report reads them.
    `deferred_markers` is 0 in a campaign.json that a PRISM before it wrote.
    `uploads` lists the random id of each submit that selected a job and
    ended with a write of this campaign.json, the newest last, after the list
    of the uploaded copy in a campaign that a rebuild wrote (`_rebuild`). The
    copy of campaign.json that a submit's first step uploads ends with that
    submit's id, and the submit adds the id here only in the write that ends
    it, which records each job that its steps took (`_submit_jobs`). So a poll
    trusts each job's `attempt` and `claimed` here over the copy's only when
    this list holds the copy's newest id (`_merged`). It is empty in a
    campaign.json that a PRISM before it wrote. Unknown fields fail validation.

    A campaign.json that a PRISM before these four fields wrote loads with
    `nonce` and `mounts` null, `cache_drop` null for unknown, and `kill_grace_s`
    30, so a campaign in flight across an upgrade keeps running. Submit then skips
    the checks that need the missing values, with a warning
    (docs/remote.md#cancel-and-resume). A new campaign records all four."""

    schema_: Literal["prism.campaign/v1"] = Field(alias="schema")
    name: Annotated[str, Field(pattern=r"^[a-z0-9-]{1,40}$")]
    nonce: Annotated[str, Field(pattern=r"^[0-9a-f]{16}$")] | None = None
    site: str
    plan: str
    plan_sha256: str
    remote_dir: str
    deploy: CampaignDeploy
    max_job_minutes: PositiveInt
    kill_grace_s: NonNegativeInt = LOCAL_KILL_GRACE_S
    mounts: dict[str, str] | None = None
    cache_drop: list[str] | None = None
    cluster: str | None = None
    jobs: list[CampaignJob]
    records: list[str] = []
    spend_unknown: bool = False
    max_node_hours: PositiveFloat | None = None
    deferred_side_files: NonNegativeInt = 0
    deferred_markers: NonNegativeInt = 0
    uploads: list[Annotated[str, Field(pattern=r"^[0-9a-f]{16}$")]] = []


@dataclass(frozen=True)
class Attempt:
    """The markers one `attempts/<n>/` dir holds. `handle` is the raw
    `sbatch --parsable` line, `id` or `id;cluster`, `started` the
    `SLURM_JOB_ID` the launch preamble wrote, None when it wrote `unset`, and
    `nodes` the node names of the `nodes` marker that the preamble of a site
    with `cpu_policy` writes, as `policy.job_nodes` reads them. `stale` is true
    when status.sh found no log.tail, or one that the next fetch writes again, for
    an attempt with an exit_code and a log.tail or a `started` marker or a log
    and no exit_code, and `tailed` is otherwise the `log.tail.stamp` that
    vouches for the log.tail. `held` is the run_id of the record that the first
    line of the cluster's log.tail other than its count line names when the
    cluster holds it. `refused` is true for the `refused` marker that submit.sh
    writes when the scheduler call fails, `fenced` for the `fenced` marker of an
    attempt dir that a later attempt's claim created, which no step submits,
    and `live` when status.sh, before it read the queue, found the attempt with
    no `handle`, `refused`, or `exit_code` and the submit step that claimed it
    running on the login node it ran on."""

    handle: str | None = None
    started: str | None = None
    exit_code: int | None = None
    cancel: bool = False
    nodes: tuple[str, ...] = ()
    stale: bool = False
    tailed: str | None = None
    held: str | None = None
    refused: bool = False
    fenced: bool = False
    live: bool = False


@dataclass(frozen=True)
class Snapshot:
    """One poll of the cluster: its clock `now` in epoch seconds, the parsed queue,
    and each job's attempt dirs keyed by attempt number. `queue_read` is False for
    a poll that read no queue, whose empty `queue` says nothing of the runs, so no
    row concludes from it that a run ended."""

    now: int
    queue: list[QueueEntry]
    attempts: Mapping[str, Mapping[int, Attempt]]
    queue_read: bool = True


@dataclass(frozen=True)
class Owner:
    """The owner file line of a campaign dir (docs/remote.md#campaigns), as the
    laptop reads it: the owner's `nonce`, `-` for a campaign without one, its
    `plan_sha256`, and the `bundle` digest its jobs run on, None in preinstalled
    mode. owner.sh alone compares the source digest between them."""

    nonce: str
    plan_sha256: str
    bundle: str | None

    @classmethod
    def parse(cls, line: bytes) -> Owner | None:
        """Return the owner of `line`, or None for a line that is not UTF-8 or
        has not four fields, which no PRISM writes."""
        try:
            fields = line.decode().split()
        except UnicodeDecodeError:
            return None
        if len(fields) != 4:
            return None
        nonce, plan_sha256, _, bundle = fields
        return cls(nonce, plan_sha256, None if bundle == "-" else bundle)

    def owns(self, campaign: Campaign) -> bool:
        """Whether this owner line names the nonce and plan of `campaign`."""
        return (self.nonce, self.plan_sha256) == (
            campaign.nonce or "-",
            campaign.plan_sha256,
        )


class NextAction(TypedDict):
    """The command an agent runs next, or `ask_user` true when the user must
    decide after reading `why`. `argv` is then null, except for the question
    about an attempt in `unresolved`, where it is the status that reads the
    campaign again."""

    argv: list[str] | None
    ask_user: bool
    why: str


def write_campaign(campaign: Campaign, path: Path) -> None:
    """Write `campaign` to `path` as `_published` does, and print the warning
    that `write_record` prints in place of each directory fsync it skipped.
    Only the write that releases a job refuses such a write instead
    (`_Release`). Raises what `_published` raises."""
    warn_unsynced(_published(campaign, path))


def _published(campaign: Campaign, path: Path) -> list[str]:
    """Write `campaign` to `path` by `publish_file`, so a reader sees the old
    document or the new one, and return what `publish_file` returns, the words
    of each warning that `write_record` prints in place of a directory's fsync,
    unprinted. When it returns none, the new document was fsynced before its
    rename over `path`, and the dir after it. Raises `IoError` (kind
    `io_error`, exit 4) naming `path` for an `OSError`, as on a full disk of
    this host, and what `publish_file` raises otherwise."""
    data = campaign.model_dump_json(by_alias=True, indent=2) + "\n"
    try:
        return publish_file(path, data.encode())
    except OSError as err:
        raise IoError(f"cannot write {path}: {err.strerror or err}") from err


def _write_bytes(path: Path, data: bytes) -> None:
    """Write `data` to `path`, a file of a campaign dir on this host. Raises
    `IoError` (kind `io_error`, exit 4) naming `path` for an `OSError`, as on
    a full disk."""
    try:
        path.write_bytes(data)
    except OSError as err:
        raise IoError(f"cannot write {path}: {err.strerror or err}") from err


def _make_dir(directory: Path) -> None:
    """Create `directory`, an absolute path, and its missing parents. Then, from
    `directory` up and as long as this user may write the parent and the parent
    is on the device of the dir, fsync the parent of each dir on the path.
    Those are the dirs that a PRISM command of this user could have created,
    since mkdir(2) needs write permission on the parent and creates the dir on
    the parent's device. A writable ancestor can sit on another device, such as
    the dir that holds a mount point, and the device check stops the walk below
    it. The fsyncs keep the path to the campaign.json in `directory` through a
    crash of the OS, which a release needs. They run whether or not this call
    created the dirs, so a rerun after a command that created them and failed
    or was stopped before their fsyncs makes them durable. Raises `IoError`
    (kind `io_error`, exit 4) naming the mkdir, the stat, or the fsync that
    failed, or with the words of the warning that `write_record` prints,
    unprinted, when the open of a parent for its fsync raises
    `PermissionError`."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as err:
        failed = err.filename or directory
        raise IoError(f"cannot create {failed}: {err.strerror or err}") from err
    chain = []
    d = directory
    device: int | None = None
    try:
        while d.parent != d and os.access(d.parent, os.W_OK):
            parent = os.stat(d.parent).st_dev
            if device is None:
                device = os.stat(directory).st_dev
            if parent != device:
                break
            chain.append(d)
            d = d.parent
    except OSError as err:
        raise IoError(f"cannot stat {err.filename}: {err.strerror or err}") from err
    for d in reversed(chain):
        try:
            skipped = sync_dir(d.parent, d)
        except OSError as err:
            words = f"cannot fsync {d.parent}: {err.strerror}"
            raise IoError(f"{words}, so {d} may not survive a crash") from err
        if skipped is not None:
            raise IoError(skipped)


def reconcile(campaign: Campaign, snapshot: Snapshot) -> Campaign:
    """Return `campaign` with each job's state derived from its newest attempt by
    the first matching row of docs/remote.md#states, and `cluster` set from the first
    `id;cluster` handle line when it was null. Row 2's case of a nonzero exit with
    a fetched record needs the campaign dir, so `kept_record` applies it after
    this. A queued run tagged with another campaign's nonce, such as one of the
    same name under another workdir, is not this campaign's, so no row reads it.
    Pure, and raises nothing."""
    queue = [e for e in snapshot.queue if e.nonce in (None, campaign.nonce)]
    snapshot = replace(snapshot, queue=queue)
    jobs = [_reconcile_job(job, snapshot) for job in campaign.jobs]
    newest = [
        a[max(a)] for j in campaign.jobs if (a := snapshot.attempts.get(j.job_id))
    ]
    cluster = _cluster(campaign.cluster, (m.handle for m in newest if m.handle))
    return campaign.model_copy(update={"jobs": jobs, "cluster": cluster})


def _reconcile_job(job: CampaignJob, snapshot: Snapshot) -> CampaignJob:
    attempts = snapshot.attempts.get(job.job_id, {})
    job = _newest(job, attempts, snapshot)
    went = {n for n, a in attempts.items() if n and _went(a)}
    refused = sorted(
        {*job.refused, *(n for n, a in attempts.items() if n and a.refused)}
    )
    fenced = sorted({*job.fenced, *(n for n, a in attempts.items() if n and a.fenced)})
    # A step claims an attempt before its scheduler call, and a later claim also
    # fences a claimed attempt whose dir a purge removed, so a fence settles only
    # an attempt that no step claimed. A failed call may still have queued a
    # run, as a killed `sbatch` may, so a refusal settles an attempt only while
    # the poll finds its `refused` marker: a purge that removed the marker may
    # have removed the markers of that run too.
    claims = {*job.claimed, *refused}
    settled = {n for n in fenced if n not in claims}
    shown = {n for n, a in attempts.items() if n and a.refused}
    known = {*(job.submitted or ()), *went, *shown, *settled}
    older = [(n, a) for n, a in sorted(attempts.items()) if 0 < n < job.attempt]
    # A live step may have queued its run after the poll read the queue.
    submitting = [
        n for n, a in older if a.live and a.exit_code is None and n not in refused
    ]
    gone = {n for n in claims if n < job.attempt and n not in attempts}
    unresolved = sorted(({n for n, a in older if not a.live} | gone) - known)
    if job.handle is not None and job.attempt and not (submitting or unresolved):
        # The newest attempt's handle also comes from the cached handle of its
        # `submitted` line or from the one live run of its job id that rows 8,
        # 12, and 13 adopt. An adopted run may be that of an older attempt whose
        # scheduler call has not answered, so it counts only while no older
        # attempt is in `submitting` or `unresolved`.
        went.add(job.attempt)
    submitted = sorted({*(job.submitted or ()), *went}) if went else job.submitted
    return job.model_copy(
        update={
            "other_runs": _other_runs(job, attempts, snapshot.queue),
            "submitted": submitted,
            "refused": refused,
            "fenced": fenced,
            "submitting": submitting,
            "unresolved": unresolved,
        }
    )


def _went(marker: Attempt) -> bool:
    """Whether `marker` shows that the scheduler took its attempt: a `handle`, a
    `started` marker other than `unset`, or an `exit_code`."""
    return bool(marker.handle or marker.started) or marker.exit_code is not None


def _newest(
    job: CampaignJob, attempts: Mapping[int, Attempt], snapshot: Snapshot
) -> CampaignJob:
    """Rows 1 to 13: `job` with the state, handle, absence, and exit code of its
    newest attempt."""
    if not attempts or max(attempts) < job.attempt:
        return _without_newest(job, attempts, snapshot)
    n = max(attempts)
    if n > job.attempt:
        # The fields a poll derives belong to an older attempt, and the others,
        # the lists of attempts included, stay.
        job = CampaignJob(
            **job.model_dump(exclude=_POLL_FIELDS | {"attempt"}),
            attempt=n,
            state="submitted",
        )
    state, handle, absent_since = _evidence(job, attempts, snapshot)
    return job.model_copy(
        update={
            "state": state,
            "handle": handle,
            "absent_since": absent_since,
            "exit_code": attempts[n].exit_code,
        }
    )


def _evidence(
    job: CampaignJob, attempts: Mapping[int, Attempt], snapshot: Snapshot
) -> tuple[State, str | None, int | None]:
    """Rows 1 to 11 for `job.attempt`, the newest attempt: its state, handle, and
    `absent_since`. A handle that an older attempt's `handle` or `started` marker
    names is that attempt's run, and one other than the run that the newest
    attempt's own `started` marker names is another run, so the newest attempt
    never keeps either, as one an earlier poll adopted by row 8 before those
    markers were written."""
    marker = attempts[job.attempt]
    kept = _split_handle(job.handle)[0] if job.handle else None
    if kept in _older_handles(job, attempts) or marker.started not in (None, kept):
        kept = None
    handle = _split_handle(marker.handle)[0] if marker.handle else kept
    # cancel.sh writes the marker before scancel, so only an exit_code or a queue
    # that no longer lists the job shows the cancel took.
    if marker.cancel:
        live = (
            _queued(handle, snapshot.queue)
            if handle
            else _live_runs(job, None, attempts, snapshot.queue)
        )
        if marker.exit_code is not None or (snapshot.queue_read and not live):
            return "cancelled", handle, None
    if marker.exit_code is not None:
        return ("succeeded" if marker.exit_code == 0 else "failed"), handle, None
    if handle is None:
        handle = _adopt(job, attempts, snapshot.queue)
    if handle is None:
        if marker.started:
            return "running", marker.started, None
        return "ambiguous", None, None
    entry = _queued(handle, snapshot.queue)
    if entry is not None:
        return _QUEUED_STATE[entry.phase], handle, None
    since = snapshot.now if job.absent_since is None else job.absent_since
    lost = snapshot.now - since >= LOST_AFTER_S
    return ("lost" if lost else job.state), handle, since


def _without_newest(
    job: CampaignJob, attempts: Mapping[int, Attempt], snapshot: Snapshot
) -> CampaignJob:
    """Rows 12 and 13, where the dir of `job.attempt` is gone: the state rows 4, 5,
    and 7 give the one live run of the attempt that the queue lists, else
    `ambiguous` with no handle for two or more such runs or for a tagged run of a
    job this campaign never submitted, else `planned` when no attempt dir is left
    and `ambiguous` when only older ones are, or when the poll read no queue and
    the campaign submitted an attempt of the job. An older attempt's markers never
    stand in for the newest one's."""
    live = _live_runs(job, job.handle, attempts, snapshot.queue)
    if len(live) == 1 and job.attempt:
        ((handle, phase),) = live.items()
        return job.model_copy(
            update={
                "state": _QUEUED_STATE[phase],
                "handle": handle,
                "absent_since": None,
            }
        )
    if live:
        return job.model_copy(update={"state": "ambiguous", "handle": None})
    unknown = bool(attempts) or (job.attempt > 0 and not snapshot.queue_read)
    return job.model_copy(update={"state": "ambiguous" if unknown else "planned"})


def _queued(handle: str | None, queue: list[QueueEntry]) -> QueueEntry | None:
    """The entry of `handle` in `queue`, or None when it is absent or terminal."""
    return next(
        (e for e in queue if e.handle == handle and e.phase != "terminal"), None
    )


def _adopt(
    job: CampaignJob, attempts: Mapping[int, Attempt], queue: list[QueueEntry]
) -> str | None:
    """Row 8: the one live queued run tagged with this job id, or None when there
    is none or more than one."""
    live = _live_runs(job, None, attempts, queue)
    return next(iter(live)) if len(live) == 1 else None


def _live_runs(
    job: CampaignJob,
    handle: str | None,
    attempts: Mapping[int, Attempt],
    queue: list[QueueEntry],
) -> dict[str, Phase]:
    """The phase of each live queued run that may be `job`'s newest attempt, by
    handle: `handle` and every run tagged with the job id. It skips terminal runs
    and the handles that older attempts recorded in `handle` or `started`, because
    `squeue -t all` keeps listing finished runs for `MinJobAge`."""
    older = _older_handles(job, attempts)
    return {
        e.handle: e.phase
        for e in queue
        if (e.handle == handle or e.job_id == job.job_id)
        and e.phase != "terminal"
        and e.handle not in older
    }


def _older_handles(job: CampaignJob, attempts: Mapping[int, Attempt]) -> set[str]:
    """The handles that the `handle` and `started` markers of the attempts of
    `job` other than its newest name."""
    return {
        _split_handle(h)[0]
        for n, a in attempts.items()
        if n != job.attempt
        for h in (a.handle, a.started)
        if h
    }


def _other_runs(
    job: CampaignJob, attempts: Mapping[int, Attempt], queue: list[QueueEntry]
) -> list[str]:
    """Row 14: the handles of the live queued runs of `job`, each run tagged with
    its job id or whose handle an attempt's `handle` or `started` marker names,
    other than the run of its newest attempt that rows 1 to 13 read, so a run of
    an older attempt that is still queued keeps the job in flight."""
    named = {
        _split_handle(h)[0]
        for a in attempts.values()
        for h in (a.handle, a.started)
        if h
    }
    own = _split_handle(job.handle)[0] if job.handle else None
    return sorted(
        e.handle
        for e in queue
        if e.phase != "terminal"
        and e.handle != own
        and (e.job_id == job.job_id or e.handle in named)
    )


def _flying(job: CampaignJob) -> bool:
    """Whether a run of `job` may still be live: its newest attempt is submitted
    or running, `other_runs` lists a run, or `submitting` lists an attempt, so
    `next` names status for it and a status with `--wait-s` keeps polling."""
    return job.state in ("submitted", "running") or bool(
        job.other_runs or job.submitting
    )


def _cluster(known: str | None, handles: Iterable[str]) -> str | None:
    """Return `known`, else the qualifier of the first `id;cluster` handle line."""
    return known or next(filter(None, (_split_handle(h)[1] for h in handles)), None)


def _split_handle(line: str) -> tuple[str, str | None]:
    handle, _, qualifier = line.strip().partition(";")
    return handle, qualifier or None


def next_action(
    campaign: Campaign, wait_s: int, *, bundle_ready: bool, allowed: float | None
) -> NextAction:
    """Return the first match of the docs/remote.md#next-action order: a deploy when the
    bundle is not ready, then the canary jobs, then every job, each through submit,
    status, fetch, or a question to the user, then a fetch while
    `deferred_side_files` or `deferred_markers` is above 0, then a question to the
    user while any job lists an attempt in `unresolved`, and else the report. So
    a canary's attempt in `unresolved` holds back the report but not the submit
    of the plan jobs. A status argv carries `--wait-s
    <wait_s>`, a submit argv carries the node-hour cap the agent confirms with
    the user, and the report argv names the campaign dir, so the report reads
    its plan, its site, whose collector each CPU policy reading is checked
    against, and its attempts. When the bound of a planned submit, or of the
    retry a question names, is above `allowed`, the `limits.max_node_hours` of
    the campaign's site copy, `why` names that limit to raise, and the planned
    submit becomes a question with no argv. Pure, and raises nothing."""
    campaign_dir = str(Path(campaign.plan).parent)
    if not bundle_ready:
        return _run(
            ["prism", "remote", "deploy", "--site", campaign.site, "--json"],
            "the bundle this laptop submits is missing or stale on the cluster",
        )
    canaries = [j for j in campaign.jobs if j.role == "canary"]
    for jobs, noun in ((canaries, "canary"), (campaign.jobs, "")):
        if action := _group_action(campaign, campaign_dir, jobs, noun, wait_s, allowed):
            return action
    if deferred := campaign.deferred_side_files + campaign.deferred_markers:
        return _run(
            ["prism", "remote", "fetch", "--campaign", campaign_dir, "--json"],
            f"{deferred} file{'' if deferred == 1 else 's'} that the cluster holds"
            " did not fit in the last fetch, so fetch again before the report",
        )
    if unsettled := [(j, n) for j in campaign.jobs for n in j.unresolved]:
        why = "; ".join(_unsettled(j, n) for j, n in unsettled)
        return NextAction(
            argv=_status_argv(campaign_dir, wait_s), ask_user=True, why=why
        )
    return _run(
        ["prism", "report", "--campaign", campaign_dir, "--json"],
        "every job succeeded and is fetched",
    )


def _unsettled(job: CampaignJob, n: int) -> str:
    """Return why attempt `n` of `job`, which `unresolved` lists, holds back the
    report."""
    if n in job.refused:
        return (
            f"job {job.job_id} attempt {n} no longer has the `refused` marker of its"
            " failed scheduler call, and a failed call may still have queued a run,"
            " so whether it ran is unknown"
        )
    return (
        f"job {job.job_id} attempt {n} has no answer from the scheduler, and status"
        " finds no submit step running that claimed it, so whether it runs is"
        " unknown"
    )


def _group_action(
    campaign: Campaign,
    campaign_dir: str,
    jobs: list[CampaignJob],
    noun: str,
    wait_s: int,
    allowed: float | None,
) -> NextAction | None:
    """The first action `jobs` need, or None when all succeeded and are fetched."""
    planned = sum(j.state == "planned" and not j.other_runs for j in jobs)
    if planned and campaign.spend_unknown:
        why = f"{noun or _jobs(planned)} planned; submit refuses this campaign: "
        return NextAction(argv=None, ask_user=True, why=why + _SPEND_UNKNOWN)
    if planned:
        bound = _bound(campaign)
        cap = suggested_cap(bound, campaign.max_node_hours, allowed)
        if cap is None:
            assert allowed is not None
            return NextAction(
                argv=None,
                ask_user=True,
                why=f"{noun or _jobs(planned)} planned; "
                + _site_limit_note(campaign, bound, allowed),
            )
        return _run(
            _submit_argv(campaign, cap),
            f"{noun or _jobs(planned)} planned; the bound is {hours_text(bound)} "
            f"node-hours, so confirm the limit of {hours_text(cap)} with the user "
            "before you submit",
        )
    flying = sum(map(_flying, jobs))
    if flying:
        return _run(
            _status_argv(campaign_dir, wait_s),
            f"{noun or _jobs(flying)} in flight"
            + _runs_left(jobs, campaign_dir)
            + "".join(
                f"; job {j.job_id} attempt {n} waits for the scheduler to answer"
                " the submit step that claimed it"
                for j in jobs
                for n in j.submitting
            ),
        )
    fetch = ["prism", "remote", "fetch", "--campaign", campaign_dir, "--json"]
    unfetched = sum(j.state in _FINISHED and j.log_tail is None for j in jobs)
    if unfetched:
        return _run(fetch, f"{noun or _jobs(unfetched)} finished and not fetched")
    if incomplete := [(j, r) for j in jobs if (r := j.incomplete) is not None]:
        notes = "; ".join(
            f"{j.job} attempt {j.attempt}, {_INCOMPLETE_WHY[r]}" for j, r in incomplete
        )
        return _run(
            fetch,
            f"{noun or _jobs(len(incomplete))} fetched incomplete, so fetch again"
            f" before any retry or report: {notes}",
        )
    stuck = [j for j in jobs if j.state in _STUCK]
    if stuck:
        return NextAction(
            argv=None, ask_user=True, why=_why_stuck(campaign, stuck, allowed)
        )
    return None


def _run(argv: list[str], why: str) -> NextAction:
    return NextAction(argv=argv, ask_user=False, why=why)


def _status_argv(campaign_dir: str, wait_s: int) -> list[str]:
    argv = ["prism", "remote", "status", "--campaign", campaign_dir]
    return [*argv, "--wait-s", str(wait_s), "--json"]


def _runs_left(jobs: list[CampaignJob], campaign_dir: str) -> str:
    """The `why` text, such as `; job <job_id> ended, but its run <handle> is still
    queued; prism remote cancel --campaign <dir> --only <job_id> cancels it if
    the queue lists it with the job's tag, and skips it otherwise`, for each of
    `jobs` whose `other_runs` lists runs and whose state cancel does not select,
    so the cancel it names marks no newest attempt and stops only the runs that
    cancel.sh finds in the queue with the job's tag."""
    notes = []
    for job in jobs:
        if job.other_runs and job.state not in _CANCELLABLE:
            one = len(job.other_runs) == 1
            runs = ("run " if one else "runs ") + ", ".join(job.other_runs)
            stops = (
                "it if the queue lists it with the job's tag, and skips it otherwise"
                if one
                else "each of them that the queue lists with the job's tag, and"
                " skips the others"
            )
            notes.append(
                f"; job {job.job_id} ended, but its {runs} "
                f"{'is' if one else 'are'} still queued; prism remote cancel "
                f"--campaign {campaign_dir} --only {job.job_id} cancels {stops}"
            )
    return "".join(notes)


def retry_submit(
    campaign: Campaign, load_limit: Callable[[str], float | None]
) -> list[str] | None:
    """Return the submit argv that retries every job in a `RETRYABLE` state,
    with the cap that `suggested_cap` gives for that submit's bound, or None
    when no job is in such a state, submit refuses the campaign because
    `spend_unknown` is set, or the retry's bound is above the site limit that
    `load_limit` returns for the campaign's `site`, as `suggested_cap` says.
    A state that holds a job fetched `incomplete` is left out, because a fetch
    may still show that job measured. It calls `load_limit` only after it finds
    a job to retry, and raises what `load_limit` raises."""
    held = {j.state for j in campaign.jobs if j.incomplete is not None}
    retry = [s for s in _retry_states(campaign.jobs) if s not in held]
    if not retry or campaign.spend_unknown:
        return None
    cap = suggested_cap(
        _bound(campaign, retry), campaign.max_node_hours, load_limit(campaign.site)
    )
    return None if cap is None else _submit_argv(campaign, cap, retry)


def _submit_argv(
    campaign: Campaign, cap: float, retry: Sequence[str] = ()
) -> list[str]:
    argv = ["prism", "remote", "submit", "--site", campaign.site, "--plan"]
    argv += [campaign.plan, "--campaign", str(Path(campaign.plan).parent)]
    if retry:
        argv += ["--retry", ",".join(retry)]
    return [*argv, "--max-node-hours", hours_text(cap), "--json"]


def _retry_states(jobs: Iterable[CampaignJob]) -> list[str]:
    states = {j.state for j in jobs}
    return [s for s in RETRYABLE if s in states]


def _jobs(count: int) -> str:
    return f"{count} job" if count == 1 else f"{count} jobs"


def _bound(campaign: Campaign, retry: Collection[str] = ()) -> float:
    """The `node_hour_bound` of a submit with `retry` and no `only`."""
    return node_hour_bound(
        campaign.jobs, campaign.max_job_minutes, campaign.kill_grace_s, retry=retry
    )


def suggested_cap(
    bound: float, approved: float | None, allowed: float | None
) -> float | None:
    """Return the `--max-node-hours` that `next` and `retry_submit` suggest for a
    submit whose rounded node-hour bound is `bound`: the `approved` limit of the
    newest submit when it covers the bound, capped at the bound plus
    `NODE_HOUR_BUFFER_PERCENT`, so `follow` runs the submit without asking again,
    and the bound plus that buffer, rounded up to 0.01, otherwise. The result is
    never above `allowed`, the site's `limits.max_node_hours`, rounded down to
    0.01, so the limit `hours_text` prints passes submit's check against the
    site's limit, and is None when the bound is above that, because no limit
    then passes. `allowed` None, for a site without limits, caps nothing.
    Pure, and raises nothing."""
    cents = round(bound * 100)
    buffered = -(-cents * (100 + NODE_HOUR_BUFFER_PERCENT) // 100) / 100
    cap = (
        min(buffered, approved)
        if approved is not None and approved >= bound
        else buffered
    )
    if allowed is None:
        return cap
    most = round(allowed, 2)
    if most > allowed:
        most = float(Decimal(repr(most)) - Decimal("0.01"))
    return None if bound > most else min(cap, most)


def site_limit(site: SiteProfile) -> float | None:
    """Return the site's `limits.max_node_hours`, or None when it has no limits."""
    return site.limits.max_node_hours if site.limits is not None else None


def hours_text(node_hours: float) -> str:
    """Return `node_hours`, a count rounded to 0.01, as text with every digit it
    holds, such as `72.85` or `16`, so a limit typed from it equals it. Pure, and
    raises nothing."""
    return f"{node_hours:.2f}".rstrip("0").rstrip(".")


def round_up_hours(node_hours: float) -> float:
    """Return `node_hours`, a count of whole node-seconds over 3600, rounded up to
    0.01. Pure, and raises nothing."""
    # Rounding the float back to whole node-seconds keeps an exact bound such as
    # 3960 / 3600 at 1.1 instead of 1.11.
    seconds = round(node_hours * 3600)
    return math.ceil(seconds * 100 / 3600) / 100


def _site_limit_note(campaign: Campaign, bound: float, allowed: float) -> str:
    hours = hours_text(bound)
    return (
        f"the bound is {hours} node-hours, above the limits.max_node_hours "
        f"of {allowed} in {campaign.site}, so raise that limit to at least {hours} first"
    )


def _why_stuck(
    campaign: Campaign, stuck: list[CampaignJob], allowed: float | None
) -> str:
    notes = []
    for state in _STUCK:
        hit = [j for j in stuck if j.state == state]
        if not hit:
            continue
        notes.append(f"{_jobs(len(hit))} {state}")
        if state == "failed":
            notes.append("log tail at " + ", ".join(str(j.log_tail) for j in hit))
        if state == "lost":
            notes += [_lost_canary(campaign, j) for j in hit if j.role == "canary"]
    retry = _retry_states(stuck)
    if campaign.spend_unknown:
        notes.append("submit refuses this campaign: " + _SPEND_UNKNOWN)
    elif retry:
        notes.append("retry with --retry " + ",".join(retry))
        if allowed is not None:
            bound = _bound(campaign, retry)
            if suggested_cap(bound, campaign.max_node_hours, allowed) is None:
                notes.append(_site_limit_note(campaign, bound, allowed))
    return "; ".join(notes)


def _lost_canary(campaign: Campaign, job: CampaignJob) -> str:
    head = f"canary {job.job_id} left the queue with no exit_code"
    if job.log_tail is not None:
        return f"{head}; log tail at {job.log_tail}"
    # The launch preamble writes `started` under the workdir before any rank runs,
    # so a missing file points at a workdir compute nodes do not mount.
    workdir = _workdir(campaign.remote_dir)
    started = (
        f"{campaign.remote_dir}/canary/jobs/{job.job_id}/attempts/{job.attempt}/started"
    )
    return (
        f"{head}; if {started} is missing, compute nodes may not see the workdir "
        f"{workdir}"
    )


_CAMPAIGN_NAME = re.compile(r"^[a-z0-9-]{1,40}$")
# A log line that names a record, as fetch.sh picks it, with the record name that
# fetch accepts (docs/remote.md#fetch).
RECORD_LINE = re.compile(r"/records/([A-Za-z0-9._-]{1,120})\.json$", re.MULTILINE)
_RECORD_FILE = re.compile(r"([A-Za-z0-9._-]{1,120})\.json")
# Why submit refuses a `spend_unknown` campaign, which `next` repeats in place of a
# submit argv.
_SPEND_UNKNOWN = (
    "status rebuilt it from a campaign.json that an earlier PRISM uploaded without "
    "job attempts, so the bound cannot count what they spent; submit once from the "
    "campaign dir that wrote it, then rebuild into a new dir, or start a new campaign"
)
# The fields that status and fetch derive from the markers, the queue, and the
# fetched files, which the remote copy of `campaign.json` leaves out
# (docs/remote.md#campaigns). The copy keeps `attempt`,
# which a rebuild counts as spent even when the attempt dirs are gone.
_POLL_FIELDS = {
    "state",
    "handle",
    "absent_since",
    "exit_code",
    "log_tail",
    "judged",
    "incomplete",
    "other_runs",
    "submitting",
    "unresolved",
}
# The default `--wait-s` of `remote status`, which the next status argv carries,
# and the cap on any wait.
WAIT_S = 540
# The margin, in percent of the node-hour bound, that the `--max-node-hours` of a
# suggested submit holds above the bound when no approved limit covers it
# (docs/remote.md#budget).
NODE_HOUR_BUFFER_PERCENT = 5
_MARKERS = (
    "attempt",
    "handle",
    "started",
    "exit_code",
    "cancel",
    "nodes",
    "refused",
    "fenced",
    "stale",
    "tailed",
    "live",
)
_VALUED_MARKERS = frozenset({"handle", "started", "exit_code", "nodes"})
_CANCELLABLE = frozenset({"submitted", "running", "lost", "ambiguous"})
_SUMMARY_ORDER: tuple[State, ...] = (
    "running",
    "submitted",
    "failed",
    "lost",
    "cancelled",
    "ambiguous",
    "planned",
)
_SUMMARY_WORD = {"submitted": "pending"}


CANARY_TOLERANCE_NS = 10**9
"""The canaries' `tolerance_ns`: a sleep median 1 s off its ask still proves the
bundle, rendezvous, markers, and records, which is what a canary checks."""


def canary_plan(
    plan: QualificationPlan,
    site: SiteProfile,
    tolerance_ns: int | None = CANARY_TOLERANCE_NS,
) -> QualificationPlan:
    """Return the plan of the canary jobs that run before any job of `plan` on `site`.

    It holds one `selftest.sleep` job per distinct target of `plan`'s jobs and their
    neighbors, each at the smallest rank count of any job. When some job spans more
    than one node of `site` and no such canary does, it adds one at
    `2 * ranks_per_node` ranks on that job's target, so cross-node rendezvous on
    `PRISM_PORT` fails one canary instead of every plan job. Each canary requires
    the union of the scenarios' `requires`, plus `gpu` when a job's resolved
    `device` is `cuda`. They take `tolerance_ns`, `CANARY_TOLERANCE_NS` by default,
    since a busy node's sleep accuracy is not what they prove, or none when it is
    None, as before canaries took one. The canaries run 10 ops, or
    the first count above 10 that gives no canary the job id of a plan job,
    because every remote step names a job of the campaign by its id alone, so a
    plan job that is one of the canaries would read the canary's markers as its
    own and never run. Raises the `UsageError` that `expand` raises for an invalid
    plan."""
    jobs = expand(plan, site)
    canaries = _canary_targets(plan, jobs, site.launch.ranks_per_node)
    requires = sorted(_canary_requires(jobs))
    names = {n for t, _ in canaries for n in ([t] if isinstance(t, str) else t)}
    taken = {job.spec.job_id for job in jobs}
    for ops in itertools.count(10):
        params: dict[str, Any] = (
            {"ops": ops}
            | ({} if tolerance_ns is None else {"tolerance_ns": tolerance_ns})
            | ({"require": requires} if requires else {})
        )
        canary = QualificationPlan(
            schema="prism.plan/v1",
            name=f"{plan.name}-canary",
            intent="Prove the bundle, rendezvous, markers, and records on each target.",
            targets={n: path for n, path in plan.targets.items() if n in names},
            jobs=[
                PlanJob(
                    name=f"canary-{i}",
                    scenario="selftest.sleep",
                    params=params,
                    target=target,
                    ranks=ranks,
                )
                for i, (target, ranks) in enumerate(canaries, 1)
            ],
        )
        if taken.isdisjoint(job.spec.job_id for job in expand(canary, site)):
            return canary
    raise AssertionError("unreachable: itertools.count never ends")


def _canary_targets(
    plan: QualificationPlan, jobs: list[PlannedJob], per_node: int | None
) -> list[tuple[str | list[str], int]]:
    """The target and rank count of each canary job."""
    smallest = min(job.spec.ranks for job in jobs)
    neighbors = {
        j.name: j.neighbor.target
        for j in plan.jobs
        if j.neighbor is not None and j.neighbor.target is not None
    }
    targets: dict[str, str | list[str]] = {}
    for job in jobs:
        for target in (job.target, neighbors.get(job.job)):
            if target is not None:
                targets.setdefault(str(target), target)
    canaries = [(target, smallest) for target in targets.values()]
    wide = next((j for j in jobs if nodes_for(j.spec.ranks, per_node)[0] > 1), None)
    if wide is not None and per_node is not None and smallest <= per_node:
        canaries.append((wide.target, 2 * per_node))
    return canaries


def _canary_requires(jobs: list[PlannedJob]) -> set[str]:
    """What a canary requires so that it fails where a job or its neighbor would."""
    requires: set[str] = set()
    for job in jobs:
        loads = [(job.spec.scenario, job.spec.params)]
        if (neighbor := job.spec.neighbor) is not None:
            loads.append((neighbor.scenario, neighbor.params))
        for name, params in loads:
            scenario = load_scenario(name)
            requires |= scenario.requires
            # The checkpoint scenarios check for GPUs in setup, and the scenarios
            # with an `api` param check for fsspec in setup.
            parsed = scenario.Params.model_validate(params)
            if getattr(parsed, "device", None) == "cuda":
                requires.add("gpu")
            if getattr(parsed, "api", None) == "fsspec":
                requires.add("fsspec")
    return requires


def node_hour_bound(
    jobs: Sequence[CampaignJob],
    max_job_minutes: int,
    kill_grace_s: int,
    only: Collection[str] = (),
    retry: Collection[str] = (),
) -> float:
    """Return the campaign's node-hour bound once `submit` has run:
    `nodes * (max_job_minutes * 60 + kill_grace_s) / 3600` for each attempt a job
    has had, plus one run of each canary job and each plan job this submit selects.
    A job is selected when it is `planned` or in a `retry` state and lists no run
    in `other_runs`, and a plan job, with `only`, when its id is listed. A run that
    ignores SIGTERM ends by SIGKILL `kill_grace_s` after its wall limit, so each run
    counts both, and a run with a process that SIGKILL cannot end
    (docs/launch-your-own.md#what-sigkill-cannot-end) holds its nodes past what it
    counts (docs/remote.md#budget).
    The sum is rounded up to 0.01 by `round_up_hours`, and submit compares, prints, and
    `next` suggests that same number, so `--max-node-hours <bound>` passes. Pure,
    and raises nothing."""
    runs = 0
    for job in jobs:
        picked = _selected(job, () if job.role == "canary" else only, retry)
        runs += job.nodes * (job.attempt + int(picked))
    return round_up_hours(runs * _run_hours(max_job_minutes, kill_grace_s))


def used_node_hours(campaign: Campaign) -> float:
    """Return the node-hours that `node_hour_bound` counts for the attempts the
    campaign's jobs have had, the most that those runs can have used when SIGKILL
    ended each one (docs/remote.md#budget). Pure, and raises nothing."""
    runs = sum(job.nodes * job.attempt for job in campaign.jobs)
    return runs * _run_hours(campaign.max_job_minutes, campaign.kill_grace_s)


def _run_hours(max_job_minutes: int, kill_grace_s: int) -> float:
    return (max_job_minutes * 60 + kill_grace_s) / 3600


def _selected(job: CampaignJob, only: Collection[str], retry: Collection[str]) -> bool:
    picked = job.state == "planned" or job.state in retry
    return picked and not job.other_runs and (not only or job.job_id in only)


def check_canary_targets(
    site: SiteProfile, targets: Sequence[TargetInfo], login: Sequence[str]
) -> list[str]:
    """Compare the filesystem type each canary rank saw at a target with the
    `FSTYPE SOURCE` line `targets.sh` printed for its path on the login node, and
    return one warning per path the login node cannot see, `- -`, cannot check
    without `findmnt`, `? findmnt`, or sees as another non-shared type. Equal types
    pass silently.

    Raises `UsageError` kind `context_conflict` at `mounts.<name>`, or at `target`
    for a path no site mount gives, when the login node sees a shared type that
    differs from the rank's, such as a container rank writing into its image
    rootfs under an NFS path. Pure otherwise."""
    warnings = []
    for target, line in zip(targets, login):
        fstype, _, source = line.partition(" ")
        if fstype == target.fs_type:
            continue
        if fstype == "?":
            warnings.append(
                "the login node lacks findmnt, so prism did not compare "
                f"{target.path}, where ranks see {target.fs_type}"
            )
        elif fstype == "-":
            warnings.append(
                f"the login node cannot see {target.path}, where ranks see "
                f"{target.fs_type}"
            )
        elif is_shared(fstype, source):
            raise _target_conflict(site, target, fstype)
        else:
            warnings.append(
                f"ranks see {target.fs_type} at {target.path}, the login node sees "
                f"{fstype}"
            )
    return warnings


def _target_conflict(site: SiteProfile, target: TargetInfo, fstype: str) -> UsageError:
    """The error for a target the login node sees as the shared `fstype`."""
    names = [
        n
        for n in site.mounts
        if (mount := site.mount(n)) and mount.path == target.path_template
    ]
    loc = f"mounts.{names[0]}" if names else "target"
    msg = (
        f"ranks see {target.fs_type} at {target.path}, the login node sees "
        f"{fstype}; bind the path or fix the mount"
    )
    return UsageError(
        ErrorKind.CONTEXT_CONFLICT,
        "ranks and the login node see different filesystems",
        details=[{"loc": loc, "msg": msg}],
    )


def submit(
    site_path: str,
    plan_path: str,
    campaign_dir: str,
    max_node_hours: float,
    only: Collection[str] = (),
    retry: Collection[str] = (),
) -> dict[str, Any]:
    """Run `prism remote submit` (docs/remote.md#campaigns) and return its
    document: `campaign`, the `submitted` jobs with `job_id`, `role`, `attempt`, and
    `handle`, `next`, and `warnings` when there are any: one per check skipped
    because an earlier PRISM wrote campaign.json without the field it needs, the
    poll's, as `campaign_step` gives them, from the canary target check, and one per
    job whose scheduler submit failed, which becomes `ambiguous` because a killed
    submit may still have queued it. The jobs go out in as many steps as
    `access.timeout_s` needs, and `campaign.json` records each step's jobs before
    the next step starts. The first step uploads its copy of `campaign.json` after
    the staging pass and before its first claim. The copy names each selected job at
    its next attempt, so a rebuild from it counts that run.

    Nothing is written before the budget checks pass. The second budget check and
    the job selection run on the markers that one `status.sh` poll reads, unless
    this submit creates the campaign. Each job's attempt there is the greatest of
    its markers', this campaign.json's, and, unless this campaign.json lists the
    copy's newest `uploads` id, the uploaded copy's. The copy's lists of attempts
    merge in as `_merged` gives them. A submit that selects a job to send records
    `max_node_hours` before its first step, so the copy each step uploads holds it
    too, and a rerun that sends nothing keeps the limit it finds. A submit that
    returns copies its site to the campaign's `site.yaml`, so `next` names the
    site this submit accepted. In deploy mode, each submit before the campaign's
    first job goes out pins the digest of this laptop's deploy record for the
    site. Raises `UsageError` kind
    `validation` at `limits` for a site without limits, at `--max-node-hours` for a
    limit above the site's or a bound above the limit, at `access`,
    `access.workdir`, `--campaign`, or `--only` for a site or argument submit
    cannot use, and at `launch` when the scheduler's preflight rejects a canary
    job. Raises kind `context_conflict` at `campaign` when status rebuilt the
    campaign from a copy that records no attempts, at `plan` for a plan that
    differs from the campaign's or expands to other job ids on the login node, at
    `--campaign` when the cluster holds another campaign of this name, as
    `campaign_step` raises, and when `controlling` finds the campaign dir in use,
    at `launch.ranks_per_node` for a site that gives a job other nodes than the
    campaign counted, at `limits.max_job_minutes` or `limits.kill_grace_s` for other
    values, at `mounts.<name>` for a target at another path, at `cache_drop` for
    another cache drop, at `canary` when a fetched canary's newest attempt left no
    ok record, and as `check_canary_targets` does. A `--retry` that selects a job
    whose fetched evidence the poll finds `incomplete` still sends it, with a
    warning that names the job and why. Raises
    `EnvUnsupportedError` kind `missing_dependency` at `install.bin` when this
    laptop has not deployed this
    PRISM to the site, the bundle is not deployed or is damaged, or a preinstalled
    PRISM is another version, `ScenarioError` kind `io_error` at `remote.status`
    when the uploaded campaign.json is not a `prism.campaign/v1` document,
    `IoError` (kind `io_error`, exit 4) naming the campaign dir or its
    campaign.json when this host cannot open the dir or read the file, as for a
    dir or file this user may not read, `UsageError` kind `validation` at
    `campaign` when that file is not a `prism.campaign/v1` document, and what
    `_make_dir`, `write_campaign`, `_write_bytes`, `deployed_digest`, and
    `run_step` raise. A step past `access.timeout_s` raises `StepTimeout` once
    `campaign.json` records the jobs the step took, with a second detail that
    counts the recorded jobs and says that no step took the rest."""
    site = load_site(site_path)
    plan = load_plan(plan_path)
    plan_text = Path(plan_path).read_text(encoding="utf-8")
    directory = campaign_path(campaign_dir)
    with contextlib.ExitStack() as held:
        held.enter_context(controlling(directory))
        new, access, limits, legacy = _checked_campaign(
            site, site_path, plan, plan_text, directory, max_node_hours, only, retry
        )
        _make_dir(directory)
        # A first submit locks the dir it just created.
        held.enter_context(controlling(directory))
        campaign = _open_campaign(directory, new, plan_text, site_path, plan_path)
        polled: list[str] = []
        retried: list[str] = []
        if campaign is not new:
            # The check above ran on the cached copy, and this one on the polled
            # view runs before the pin, so that a refused submit writes nothing.
            resumed, polled = _resumed(site, access, campaign)
            _check_budget(resumed.jobs, limits, max_node_hours, only, retry)
            campaign = _repinned(resumed, new.deploy, directory)
            retried = _retry_warnings(campaign.jobs, only, retry)
        campaign, doc = _submit_jobs(
            site,
            site_path,
            access,
            campaign,
            plan,
            plan_text,
            directory,
            only,
            retry,
            max_node_hours,
        )
        _write_bytes(directory / "site.yaml", Path(site_path).read_bytes())
        write_campaign(campaign, directory / "campaign.json")
    if warnings := [*legacy, *polled, *retried, *doc.get("warnings", [])]:
        doc["warnings"] = warnings
    return doc


def _checked_campaign(
    site: SiteProfile,
    site_path: str,
    plan: QualificationPlan,
    plan_text: str,
    directory: Path,
    max_node_hours: float,
    only: Collection[str],
    retry: Collection[str],
) -> tuple[Campaign, Access, Limits, list[str]]:
    """Run the checks `submit` makes before it writes anything, and return the
    campaign it creates when `directory` holds none, the site's access, its
    limits, and a warning per check that an earlier PRISM's campaign.json lacks
    the values for."""
    campaign = _read_campaign(directory / "campaign.json")
    limits = site.limits
    if limits is None:
        msg = "remote submit needs site limits"
        raise _invalid(f"site {site.name} has no limits", "limits", msg)
    fresh = _new_jobs(plan, site)
    # A plan path is pinned by `plan_sha256`, a site mount here.
    mounts = {n: m.path for n in plan.targets if (m := site.mount(n)) is not None}
    legacy = []
    if campaign is not None and campaign.spend_unknown:
        raise UsageError(
            ErrorKind.CONTEXT_CONFLICT,
            f"campaign {campaign.name} does not record its attempts",
            details=[{"loc": "campaign", "msg": _SPEND_UNKNOWN}],
        )
    if campaign is not None:
        legacy = _check_placement(campaign, fresh, site, limits, mounts)
    jobs = campaign.jobs if campaign else fresh
    _check_budget(jobs, limits, max_node_hours, only, retry)
    access, workdir = site_access(site)
    if not _CAMPAIGN_NAME.match(directory.name):
        msg = f"the dir name must match {_CAMPAIGN_NAME.pattern}"
        raise _invalid(f"cannot name a campaign {directory.name}", "--campaign", msg)
    _check_only(only, [j for j in jobs if j.role == "plan"], "plan job")
    digest = _pinned_digest(site, site_path, access, campaign)
    new = Campaign(
        schema="prism.campaign/v1",
        name=directory.name,
        nonce=secrets.token_hex(8),
        site=str(directory / "site.yaml"),
        plan=str(directory / "plan.yaml"),
        plan_sha256=hashlib.sha256(plan_text.encode()).hexdigest(),
        remote_dir=f"{workdir}/campaigns/{directory.name}",
        deploy=CampaignDeploy(version=prism_bench.__version__, digest=digest),
        max_job_minutes=limits.max_job_minutes,
        kill_grace_s=limits.kill_grace_s,
        mounts=mounts,
        cache_drop=site.cache_drop,
        jobs=jobs,
    )
    return new, access, limits, legacy


def _check_placement(
    campaign: Campaign,
    fresh: Sequence[CampaignJob],
    site: SiteProfile,
    limits: Limits,
    mounts: Mapping[str, str],
) -> list[str]:
    """Refuse a resume on a site that gives a job other nodes than `campaign`
    counted, gives jobs other minutes or kill grace than its budget holds, or runs
    a plan target at another path or drops caches otherwise than the canary
    checked. The values in `campaign.json` are the reference, not the campaign's
    site copy, which each submit that returns and each status rebuild overwrite
    with the site they were given. Return a warning for each of the last two
    checks when an earlier PRISM's campaign.json records no value to check."""
    nodes = {j.job_id: j.nodes for j in fresh}
    moved = [j for j in campaign.jobs if nodes.get(j.job_id, j.nodes) != j.nodes]
    fix = "submit with the site the campaign was costed on or start a new campaign"
    details = []
    if moved:
        job = moved[0]
        msg = (
            f"the campaign counted {job.nodes} node(s) for job {job.job_id}, this "
            f"site gives {nodes[job.job_id]}; {fix}"
        )
        details.append({"loc": "launch.ranks_per_node", "msg": msg})
    for field in ("max_job_minutes", "kill_grace_s"):
        counted, given = getattr(campaign, field), getattr(limits, field)
        if counted != given:
            msg = f"the campaign counted {counted}, this site has {given}; {fix}"
            details.append({"loc": f"limits.{field}", "msg": msg})
    warnings = []
    if campaign.mounts is None:
        # An earlier PRISM recorded neither field, so a null cache_drop here is
        # unknown, not "no cache drop".
        warnings = [
            _unrecorded(
                "mounts",
                "this site runs each plan target at the path the canary checked",
            ),
            _unrecorded("cache_drop", "this site drops caches as the canary did"),
        ]
    else:
        for name in sorted(campaign.mounts.keys() | mounts.keys()):
            pinned, given = campaign.mounts.get(name), mounts.get(name)
            if pinned != given:
                msg = (
                    f"the campaign runs target {name} at {pinned or 'its plan path'}, "
                    f"this site gives {given or 'its plan path'}; start a new "
                    "campaign to measure another path"
                )
                details.append({"loc": f"mounts.{name}", "msg": msg})
        if site.cache_drop != campaign.cache_drop:
            msg = (
                f"the campaign drops caches with {json.dumps(campaign.cache_drop)}, "
                f"this site with {json.dumps(site.cache_drop)}; start a new "
                "campaign to drop caches another way"
            )
            details.append({"loc": "cache_drop", "msg": msg})
    if details:
        raise UsageError(
            ErrorKind.CONTEXT_CONFLICT,
            f"site places jobs otherwise than campaign {campaign.name}",
            details=details,
        )
    return warnings


def _unrecorded(field: str, check: str) -> str:
    """The warning for the `check` that submit skipped because an earlier PRISM
    wrote campaign.json without `field`."""
    return (
        f"campaign.json has no {field} because an earlier PRISM wrote it, so "
        f"submit skipped the check that {check}"
    )


def _check_budget(
    jobs: Sequence[CampaignJob],
    limits: Limits,
    max_node_hours: float,
    only: Collection[str],
    retry: Collection[str],
) -> None:
    if max_node_hours > limits.max_node_hours:
        msg = (
            f"limit given is {max_node_hours:g}, site allows {limits.max_node_hours:g}"
        )
        raise _invalid("the limit exceeds the site's", "--max-node-hours", msg)
    bound = node_hour_bound(
        jobs, limits.max_job_minutes, limits.kill_grace_s, only, retry
    )
    if bound > max_node_hours:
        msg = (
            f"bound is {hours_text(bound)} node-hours, limit given is "
            f"{max_node_hours:g}"
        )
        raise _invalid("node-hour bound exceeds the limit", "--max-node-hours", msg)


def _retry_warnings(
    jobs: Iterable[CampaignJob], only: Collection[str], retry: Collection[str]
) -> list[str]:
    """Return a warning for each job that `retry` selects whose fetched evidence
    is `incomplete`, which names the job and why, because the retry may run again
    a job that measured (docs/remote.md#next-action)."""
    return [
        f"{j.job} attempt {j.attempt}, {_INCOMPLETE_WHY[r]}, was retried though"
        " a fetch may still show that it measured"
        for j in jobs
        if (r := j.incomplete) is not None
        and _selected(j, () if j.role == "canary" else only, retry)
    ]


def _check_only(only: Collection[str], jobs: Iterable[CampaignJob], noun: str) -> None:
    unknown = sorted(set(only) - {j.job_id for j in jobs})
    if unknown:
        msg = f"no {noun} {', '.join(unknown)}"
        raise _invalid("--only names unknown jobs", "--only", msg)


def _pinned_digest(
    site: SiteProfile, site_path: str, access: Access, campaign: Campaign | None
) -> str | None:
    """Return the digest of this laptop's deploy record for `site` in deploy mode
    while no job of `campaign` has gone out, else None."""
    if not site.install.platforms or (
        campaign is not None and not _unsubmitted(campaign)
    ):
        return None
    digest = deployed_digest(site, access)
    if digest is None:
        _missing_bin(
            f"this laptop has not deployed prism {prism_bench.__version__} to "
            f"site {site.name}; run prism remote deploy --site {site_path}"
        )
    return digest


def _open_campaign(
    directory: Path, new: Campaign, plan_text: str, site_path: str, plan_path: str
) -> Campaign:
    """Return `new`, written with copies of the plan and site, when `directory`
    holds no campaign, else the cached one, which must run the same plan."""
    path = directory / "campaign.json"
    campaign = _read_campaign(path)
    if campaign is None:
        _write_bytes(directory / "plan.yaml", plan_text.encode())
        _write_bytes(directory / "site.yaml", Path(site_path).read_bytes())
        write_campaign(new, path)
        return new
    if campaign.plan_sha256 != new.plan_sha256:
        msg = f"{plan_path} differs from {campaign.plan}; start a new campaign"
        raise UsageError(
            ErrorKind.CONTEXT_CONFLICT,
            f"campaign {campaign.name} runs another plan",
            details=[{"loc": "plan", "msg": msg}],
        )
    return campaign


def _repinned(campaign: Campaign, deploy: CampaignDeploy, directory: Path) -> Campaign:
    """Return `campaign` with `deploy`, this laptop's deploy record, pinned while
    the markers and the uploaded copy show that no job has gone out, written to
    campaign.json before the step that publishes it in the owner file, so a step
    cut after its claim leaves both on one bundle. Return `campaign` unchanged in
    preinstalled mode and once a job has gone out, when it keeps the bundle the
    owner file names."""
    if deploy.digest is None or not _unsubmitted(campaign) or campaign.deploy == deploy:
        return campaign
    campaign = campaign.model_copy(update={"deploy": deploy})
    write_campaign(campaign, directory / "campaign.json")
    return campaign


def _unsubmitted(campaign: Campaign) -> bool:
    return all(j.attempt == 0 for j in campaign.jobs)


def _submit_jobs(
    site: SiteProfile,
    site_path: str,
    access: Access,
    campaign: Campaign,
    plan: QualificationPlan,
    plan_text: str,
    directory: Path,
    only: Collection[str],
    retry: Collection[str],
    max_node_hours: float,
) -> tuple[Campaign, dict[str, Any]]:
    """Submit the canary jobs until every one has succeeded and been fetched, then
    check that every canary's newest attempt left an ok record, check its targets,
    and submit the selected plan jobs. Each `submit.sh` step takes the jobs that
    `_Release` sends it one at a time, each written to campaign.json as claimed
    at its new attempt before the step can claim it, and the campaign with the
    jobs the step took is written before the next step sends the rest. Only a
    job's own lines narrow that record, so a step that ends in any error, and a
    process that ends before the step returns, leave each job the step took
    claimed. When it selects a job, the campaign records `max_node_hours` before the
    first step, and every step gets it with this submit's one random id at the end
    of `uploads`, so the copy that the first step uploads holds both. Only the
    campaign this returns, and the one it writes when a step raises or takes no job,
    once `_Release.record` has written the jobs that step took, list that id, so a
    campaign.json that lists it records each job that a step of this submit took.
    The write of the id after a step raised or took no job joins that error as a
    note when it fails, by `cleaning_up`, so the error keeps its exit code and
    campaign.json lacks the id. Return the updated campaign and the submit document,
    or raise `ScenarioError` kind `io_error` at `remote.submit` when a step takes
    none of the jobs left."""
    canaries = [j for j in campaign.jobs if j.role == "canary"]
    if all(j.state == "succeeded" and j.log_tail for j in canaries):
        spec_of = campaign_specs(campaign, site)
        warnings = _target_check(site, access, directory, canaries, spec_of)
        picked = [
            j for j in campaign.jobs if j.role == "plan" and _selected(j, only, retry)
        ]
        preflight = False
    else:
        warnings = []
        picked = [j for j in canaries if _selected(j, (), retry)]
        preflight = all(j.attempt == 0 for j in canaries)
    if picked:
        campaign = campaign.model_copy(update={"max_node_hours": max_node_hours})
    if campaign.nonce is None and picked:
        check = (
            "tells this campaign from another campaign dir of this name and plan "
            "that an earlier PRISM wrote"
        )
        warnings.append(_unrecorded("nonce", check))
    path = directory / "campaign.json"
    upload = secrets.token_hex(8)

    def with_id(done: Campaign) -> Campaign:
        return done.model_copy(update={"uploads": [*done.uploads, upload]})

    def ending(done: Campaign) -> cleaning_up:
        # Writes the id once the error in flight ends the submit. A write that
        # fails leaves the id out, so a poll keeps the uploaded claims and
        # attempts, and joins that error as a note, so it keeps its exit code.
        return cleaning_up(functools.partial(write_campaign, with_id(done), path))

    handles: dict[str, str] = {}
    rejected: dict[str, str] = {}
    left, stage, step = picked, True, 0
    while left:
        step += 1
        # The budget counts from before the access connect, and half of the
        # timeout leaves the other half for the job that may start just before it
        # ends.
        release = _Release(
            campaign, left, path, access.timeout_s // 2, access.timeout_s
        )
        try:
            _submit_step(
                site,
                site_path,
                access,
                with_id(campaign),
                plan,
                plan_text,
                left,
                # The first step preflights every canary it was given, which are
                # all the canaries this submit selected.
                preflight=preflight and stage,
                stage=stage,
                on_line=release.line,
                release=release.ready,
            )
        except BaseException as exc:
            before = len(left)
            campaign, left, _, _ = release.record()
            if isinstance(exc, StepTimeout):
                done = len(picked) - len(left)
                msg = (
                    f"campaign.json records {done} of the {len(picked)} jobs this "
                    f"submit selected, and no step took the other {len(left)}. "
                    "Rerun the same submit, which adopts each job the cluster "
                    "already has and submits the rest"
                )
                exc.details.append({"loc": "remote.submit", "msg": msg})
                if len(left) == before:
                    msg = (
                        f"step {step} took no job before its timeout: the access "
                        "connect hung before sh started, its checks on the login "
                        "node ran past access.timeout_s, or the access command "
                        "reads all of stdin before it starts sh, which a submit "
                        "step cannot run under"
                    )
                    exc.details.append({"loc": "access", "msg": msg})
            with ending(campaign):
                raise
        campaign, rest, sent, refused = release.record()
        if len(rest) == len(left):
            # A step that takes no job broke, and running it again would loop
            # without end.
            n = len(left)
            msg = f"step {step} took none of the {n} job{'s' if n > 1 else ''} left"
            details = [{"loc": "remote.submit", "msg": msg}]
            if release.error is not None:
                why = f"submit sent the step no job: {release.error}"
                details.append({"loc": "remote.submit", "msg": why})
            failed = ScenarioError(
                ErrorKind.IO_ERROR, "the remote step submit failed", details=details
            )
            with ending(campaign):
                raise failed
        left = rest
        handles |= sent
        rejected |= refused
        stage = False
    if picked:
        campaign = with_id(campaign)
    for job_id, reason in rejected.items():
        warnings.append(f"submitting job {job_id} failed: {reason or '(no message)'}")
    doc = _changed_doc(campaign, "submitted", handles, site_limit(site))
    if warnings:
        doc["warnings"] = warnings
    return campaign, doc


class _Release:
    """The jobs of one `submit.sh` step, which `ready` releases one at a time
    from the thread that reads the step's stdout, at each `@@prism@@ ready`
    line, while `line` takes each payload line from that thread. `ready` first
    writes, by `_published`, the campaign that `_after_step` gives for the lines
    so far and the jobs released so far with the next job, and only then
    returns True, so `run_step` sends the line that claims that job once
    campaign.json lists it claimed at its new attempt. It returns False, which
    ends the step, once every job is released, once a job is released and
    `budget_s` seconds have passed since this object was made, once `timeout_s`
    seconds have passed, after `record`, and when that write fails or skips the
    fsync of a directory, whose error it keeps in `error` and prints no warning
    for. `record` stops the releases and writes, by `write_campaign`, and
    returns what `_after_step` gives for the lines and the released jobs."""

    def __init__(
        self,
        campaign: Campaign,
        jobs: list[CampaignJob],
        path: Path,
        budget_s: int,
        timeout_s: int,
    ):
        self._campaign, self._jobs, self._path = campaign, jobs, path
        self._budget_s, self._timeout_s = budget_s, timeout_s
        self._start = time.monotonic()
        self._lines: list[bytes] = []
        self._released: list[CampaignJob] = []
        self._lock = threading.Lock()
        self._open = True
        self.error: IoError | None = None

    def line(self, line: bytes) -> None:
        with self._lock:
            self._lines.append(line)

    def ready(self) -> bool:
        with self._lock:
            n = len(self._released)
            limit = min(self._budget_s, self._timeout_s) if n else self._timeout_s
            spent = time.monotonic() - self._start >= limit
            if not self._open or n == len(self._jobs) or spent:
                return False
            released = [*self._released, self._jobs[n]]
            new = _after_step(self._campaign, self._jobs, self._lines, released)[0]
            try:
                skipped = _published(new, self._path)
            except IoError as err:
                # An error must not stop the thread that drains the step's
                # stdout, and a job is released only once it is recorded.
                self.error = err
                return False
            if skipped:
                # fsync(2): a crash can lose a rename whose dir was not fsynced,
                # and with it the claim.
                self.error = IoError("; ".join(skipped))
                return False
            self._released = released
            return True

    def record(
        self,
    ) -> tuple[Campaign, list[CampaignJob], dict[str, str], dict[str, str]]:
        with self._lock:
            self._open = False
            stepped = _after_step(
                self._campaign, self._jobs, self._lines, self._released
            )
            write_campaign(stepped[0], self._path)
            return stepped


def _after_step(
    campaign: Campaign,
    jobs: list[CampaignJob],
    lines: list[bytes],
    released: Sequence[CampaignJob],
) -> tuple[Campaign, list[CampaignJob], dict[str, str], dict[str, str]]:
    """Return `campaign` with each job of `released`, those of `jobs` that the
    laptop sent one `submit.sh` step, at its next attempt, as `_resubmitted`
    gives it, except a job whose `unclaimed` line in `lines` says that the step
    did not claim that attempt. The `submitted` and `rejected` lines give the
    handle of each job the scheduler took and its message for each job it
    refused. Skip a line whose job id is not UTF-8 and a `submitted` line whose
    handle is not UTF-8, and replace the bytes of a `rejected` message that are
    not UTF-8 with U+FFFD. Return that campaign, the jobs of `jobs` it left as
    they were, the handle line of each submitted job, and the scheduler's
    message for each rejected one."""
    handles: dict[str, str] = {}
    rejected: dict[str, str] = {}
    unclaimed: set[str] = set()
    for line in lines:
        raw_kind, raw_id, _, value = (*line.split(b" ", 3), b"", b"", b"")[:4]
        try:
            kind, job_id = raw_kind.decode(), raw_id.decode()
            if kind == "submitted":
                handles[job_id] = value.decode()
            elif kind == "rejected":
                rejected[job_id] = value.decode(errors="replace")
            elif kind == "unclaimed":
                unclaimed.add(job_id)
        except UnicodeDecodeError:
            continue
    taken = {j.job_id for j in released} - unclaimed
    campaign = _resubmitted(
        campaign, [j for j in jobs if j.job_id in taken], handles, rejected
    )
    return campaign, [j for j in jobs if j.job_id not in taken], handles, rejected


def _resubmitted(
    campaign: Campaign,
    picked: list[CampaignJob],
    handles: Mapping[str, str],
    rejected: Collection[str],
) -> Campaign:
    """Return `campaign` with each `picked` job at its next attempt, listed in
    `claimed`, listed in `submitted` when the scheduler took it, and `ambiguous`
    and listed in `refused` when the scheduler rejected it, and `cluster` set
    from the handle lines when it was null."""
    ids = {j.job_id for j in picked}
    jobs = [
        j.model_copy(
            update={
                "state": "ambiguous" if j.job_id in rejected else "submitted",
                "attempt": j.attempt + 1,
                "claimed": sorted({*j.claimed, j.attempt + 1}),
                "handle": _split_handle(handles[j.job_id])[0]
                if j.job_id in handles
                else None,
                "absent_since": None,
                "exit_code": None,
                "log_tail": None,
                "judged": [],
                "submitted": [*(j.submitted or []), j.attempt + 1]
                if j.job_id in handles
                else j.submitted,
                "refused": [*j.refused, j.attempt + 1]
                if j.job_id in rejected
                else j.refused,
            }
        )
        if j.job_id in ids
        else j
        for j in campaign.jobs
    ]
    cluster = _cluster(campaign.cluster, handles.values())
    return campaign.model_copy(update={"jobs": jobs, "cluster": cluster})


def _changed_doc(
    campaign: Campaign, key: str, ids: Collection[str], allowed: float | None
) -> dict[str, Any]:
    """Return the document of a command that changed the jobs in `ids`: `campaign`,
    those jobs under `key`, and `next`."""
    changed = [
        {"job_id": j.job_id, "role": j.role, "attempt": j.attempt, "handle": j.handle}
        for j in campaign.jobs
        if j.job_id in ids
    ]
    return {
        "campaign": campaign.name,
        key: changed,
        "next": next_action(campaign, WAIT_S, bundle_ready=True, allowed=allowed),
    }


def _submit_step(
    site: SiteProfile,
    site_path: str,
    access: Access,
    campaign: Campaign,
    plan: QualificationPlan,
    plan_text: str,
    jobs: list[CampaignJob],
    *,
    preflight: bool,
    stage: bool,
    on_line: Callable[[bytes], bool | None],
    release: Callable[[], bool],
) -> list[str]:
    """Run one `submit.sh` step for `jobs`, which checks the workdir, then checks
    the PRISM and stages the campaign first when `stage` is set, and claims and
    submits the next of `jobs` at each `release` that returns True, with
    `on_line` and `release` as `run_step` takes them. Return its payload lines,
    or raise the error its first line names. A workdir that another user owns or
    can write ends the step with kind `io_error` at `remote.submit`."""
    workdir = _workdir(campaign.remote_dir)
    digest = campaign.deploy.digest
    bin_ = site.install.bin if digest is None else f"{workdir}/prism/{digest}/bin/prism"
    pinned = site.model_copy(
        update={"install": site.install.model_copy(update={"bin": bin_})}
    )
    # The copy names each job this step may claim at its next attempt, before the
    # claim, and lists that attempt in `claimed`, so a rebuild counts that run
    # whether or not the claim happens, and no fence of it proves to the rebuild
    # that it never went out.
    ids = {j.job_id for j in jobs}
    ledger = [
        j.model_copy(
            update={
                "attempt": j.attempt + 1,
                "claimed": sorted({*j.claimed, j.attempt + 1}),
            }
        )
        if j.job_id in ids
        else j
        for j in campaign.jobs
    ]
    remote = campaign.model_copy(update={"jobs": ledger}).model_dump_json(
        by_alias=True,
        exclude={
            "cluster": True,
            "records": True,
            "spend_unknown": True,
            "jobs": {"__all__": _POLL_FIELDS},
        },
    )
    args = [
        workdir,
        campaign.remote_dir,
        campaign.name,
        digest or "",
        bin_,
        prism_bench.__version__,
        plan_text,
        _yaml(pinned),
        remote,
        _yaml(_held_canary(campaign, plan, site)),
        str(int(preflight)),
        str(int(stage)),
        str(campaign.max_job_minutes),
        str(access.timeout_s),
    ]
    for job in jobs:
        args += [
            f"{campaign.remote_dir}/{job_dir(job)}",
            str(job.attempt + 1),
            job.job_id,
            str(job.nodes),
        ]
    scripts = (f"{site.scheduler}.sh", "submit.sh")
    lines = campaign_step(
        access,
        "submit",
        scripts,
        campaign.remote_dir,
        identity(campaign),
        args,
        on_line=on_line,
        release=release,
    ).lines
    _raise_refusal(lines, campaign, bin_, site_path)
    return lines


def _held_canary(
    campaign: Campaign, plan: QualificationPlan, site: SiteProfile
) -> QualificationPlan:
    """Return the canary plan that expands to the campaign's canary jobs: that of
    `canary_plan`, or, for a campaign whose first submit came from a PRISM whose
    canaries took no `tolerance_ns`, that of such canaries, so a retry of its
    canary runs the job it counted."""
    canary = canary_plan(plan, site)
    held = {j.job_id for j in campaign.jobs if j.role == "canary"}
    if held <= {job.spec.job_id for job in expand(canary, site)}:
        return canary
    earlier = canary_plan(plan, site, None)
    if held <= {job.spec.job_id for job in expand(earlier, site)}:
        return earlier
    return canary


def _yaml(model: BaseModel) -> str:
    return yaml.safe_dump(model.model_dump(by_alias=True, mode="json"), sort_keys=False)


def _raise_refusal(
    lines: list[str], campaign: Campaign, bin_: str, site_path: str
) -> None:
    """Raise the error the first line of the `submit.sh` output names, if any."""
    first = lines[0].split(" ", 1) if lines else [""]
    digest = campaign.deploy.digest
    deploy = f"run prism remote deploy --site {site_path}"
    match first[0]:
        case "not-deployed":
            _missing_bin(f"bundle {digest} is not deployed; {deploy}")
        case "damaged":
            _missing_bin(
                f"bundle {digest} is damaged, maybe by a scratch purge; {deploy}"
            )
        case "version":
            printed = first[1] if len(first) > 1 else ""
            _missing_bin(
                f"{bin_} --version printed {printed!r}, and this laptop runs prism "
                f"{prism_bench.__version__}"
            )
        case "missing":
            missing = [line.split()[1] for line in lines]
            msg = (
                f"the login node expanded no job {', '.join(missing)}; its PRISM "
                "expands this plan differently"
            )
            raise UsageError(
                ErrorKind.CONTEXT_CONFLICT,
                "the login node expands the plan into other jobs",
                details=[{"loc": "plan", "msg": msg}],
            )
        case "preflight":
            reason = lines[1] if len(lines) > 1 else "(no message)"
            raise _invalid(f"the scheduler rejects job {first[1]}", "launch", reason)


def identity(campaign: Campaign) -> str:
    """Return the identity a step of `campaign` sends, `<nonce or -> <plan_sha256>
    <source digest>`: the first three fields of the owner line, with this
    process's `source_digest`, so a controller with another PRISM tree is another
    caller."""
    return f"{campaign.nonce or '-'} {campaign.plan_sha256} {source_digest()}"


@dataclass(frozen=True)
class StepOutput(StepResult):
    """The lines a campaign step printed after its ownership check, and the
    warnings of that check."""

    warnings: list[str]


def campaign_step(
    access: Access,
    step: str,
    scripts: Sequence[str],
    remote_dir: str,
    owner: str,
    args: list[str],
    max_bytes: int | None = None,
    on_line: Callable[[bytes], bool | None] | None = None,
    release: Callable[[], bool] | None = None,
) -> StepOutput:
    """Run `workdir.sh`, the fragments in `scripts[:-1]`, `owner.sh`, then
    the step script `scripts[-1]`. Pass the identity `owner` before `args` and
    return the step's lines, read up to `max_bytes` when given, else `run_step`'s
    default. Pass `on_line` and `release` as `run_step` takes them. Every step that
    reads or changes the campaign dir `remote_dir` runs through here, so each
    checks that it acts for the campaign that owns the dir before it touches the
    dir. A campaign's nonce and plan own the dir from any PRISM source, so the
    step goes on with a warning that names both source digests once a job went
    out from another source. Raises `UsageError` kind `context_conflict` at
    `--campaign` when another campaign of this name owns the dir, or, for a
    submit, on another bundle once a job has gone out, or while another submit
    of this campaign holds the claim before its first job, and what
    `read_script` and `run_step` raise."""
    *fragments, main = scripts
    names = ("workdir.sh", *fragments, "owner.sh", main)
    script = "".join(read_script(s) for s in names)
    extra: dict[str, Any] = {} if max_bytes is None else {"max_bytes": max_bytes}
    if on_line is not None:
        extra["on_line"] = on_line
    if release is not None:
        extra["release"] = release
    raw_lines = run_step(
        access, step, script, [owner, *args], access.timeout_s, **extra
    ).raw_lines
    warnings: list[str] = []
    if raw_lines and raw_lines[0].startswith(b"source "):
        theirs = raw_lines[0].removeprefix(b"source ").decode(errors="replace")
        mine = owner.rsplit(" ", 1)[-1]
        raw_lines = raw_lines[1:]
        warnings.append(
            f"the jobs of {remote_dir} went out from PRISM source {theirs}, and "
            f"this PRISM's source is {mine}; the step went on, because the "
            "campaign's nonce and plan own the dir"
        )
    name = posixpath.basename(remote_dir)
    match raw_lines[0].split(b" ") if raw_lines else [b""]:
        case [b"conflict", b"bundle", bundle]:
            theirs = bundle.decode(errors="replace")
            message = f"campaign {name} runs its jobs on another bundle"
            msg = (
                f"{remote_dir} runs this campaign on bundle {theirs}, which a "
                "submit of this campaign started after this one polled; submit "
                "again, which adopts that bundle"
            )
        case [b"held", claim]:
            holder = claim.decode(errors="replace")
            message = f"another submit of campaign {name} runs"
            msg = (
                f"{holder} holds the claim of {remote_dir} for a submit of this "
                "campaign that has not started a job; let that submit end and "
                f"submit again, or, once no submit of this name runs, remove {holder}"
            )
        case [b"conflict"]:
            message = f"campaign {name} exists on the cluster"
            msg = (
                f"{remote_dir} holds another campaign of this name, which another "
                "campaign dir created. A campaign dir keeps the name of its first "
                "submit, so submit from a new campaign dir with another name"
            )
        case _:
            return StepOutput(raw_lines, warnings)
    raise UsageError(
        ErrorKind.CONTEXT_CONFLICT,
        message,
        details=[{"loc": "--campaign", "msg": msg}],
    )


def job_dir(job: CampaignJob) -> str:
    """Return the dir of `job` relative to its campaign dir, here and on the
    cluster."""
    sub = "canary/jobs" if job.role == "canary" else "jobs"
    return f"{sub}/{job.job_id}"


def _workdir(remote_dir: str) -> str:
    """The workdir of the campaign at `remote_dir`, `<workdir>/campaigns/<name>`."""
    return posixpath.dirname(posixpath.dirname(remote_dir))


def _missing_bin(msg: str) -> NoReturn:
    raise EnvUnsupportedError(
        ErrorKind.MISSING_DEPENDENCY, msg, details=[{"loc": "install.bin", "msg": msg}]
    )


def _target_check(
    site: SiteProfile,
    access: Access,
    directory: Path,
    canaries: list[CampaignJob],
    spec_of: SpecOf,
) -> list[str]:
    """Run `targets.sh` on every path the `_ok_record` of each canary's newest
    attempt saw and return the warnings of `check_canary_targets`.

    Raises `UsageError` kind `context_conflict` at `canary`, naming the attempt,
    when a canary's newest attempt has no such record, such as one fetch
    quarantined, and as `check_canary_targets` does."""
    targets: dict[str, TargetInfo] = {}
    for job in canaries:
        record = _ok_record(directory, job, spec_of)
        if record is None:
            tail = local_tail(directory, job)
            msg = (
                f"canary {job.job_id} attempt {job.attempt} exited 0 and left no ok "
                f"record in {directory}/canary/records that its log tail names; read "
                f"the log tail at {tail} and any file in {directory}/quarantine"
            )
            raise UsageError(
                ErrorKind.CONTEXT_CONFLICT,
                "a canary job left no ok record",
                details=[{"loc": "canary", "msg": msg}],
            )
        for target in record.targets or [record.target]:
            targets.setdefault(target.path, target)
    script = read_script("targets.sh")
    lines = run_step(access, "targets", script, list(targets), access.timeout_s).lines
    return check_canary_targets(site, list(targets.values()), lines)


def _ok_record(directory: Path, job: CampaignJob, spec_of: SpecOf) -> RunRecord | None:
    """Return the `ok` record of `job` in the campaign dir `directory` whose
    `run_id` the fetched `log.tail` of its newest attempt names and that ran the
    work and the targets of the job's JobSpec in `spec_of`, or None. `prism run`
    prints the path of the record it writes, `<run_id>.json`, and fetch keeps the
    last line that names a record after the count line of `log.tail`, so an `ok`
    record of an earlier attempt never stands in for a newer one. Raises nothing
    for a missing log tail or record."""
    return next(
        (
            r
            for run_id, r in named_records(directory, job, job.attempt)
            if _ok(job, run_id, r, spec_of)
        ),
        None,
    )


def named_records(
    directory: Path, job: CampaignJob, attempt: int
) -> Iterator[tuple[str, RunRecord]]:
    """Yield each `run_id` from the fetched `log.tail` of `attempt` of `job` once,
    with its record in the campaign dir `directory`. Skip a run id whose record
    is not there. Raises nothing for a missing log tail, and what `read_record`
    raises."""
    for run_id, path in _named_record_paths(directory, job, attempt):
        if path.is_file():
            yield run_id, read_record(path)


def _named_record_paths(
    directory: Path, job: CampaignJob, attempt: int
) -> Iterator[tuple[str, Path]]:
    """Yield each run id and local record path once, in the order the fetched
    log tail first names them. A fetched log tail names the record it keeps
    once after its count line and again among the log's lines. A missing log
    tail names none."""
    tail = directory / job_dir(job) / "attempts" / str(attempt) / "log.tail"
    if not tail.is_file():
        return
    records = directory / PurePosixPath(job_dir(job)).parents[1] / "records"
    with naming(tail):
        text = tail.read_text("utf-8", errors="replace")
    for run_id in dict.fromkeys(RECORD_LINE.findall(text)):
        yield run_id, records / f"{run_id}.json"


def read_record(path: Path) -> RunRecord:
    """Return the record that fetch wrote at `path`. Raises `UsageError` kind
    `validation` at `record`, naming the file, when it is not a valid `RunRecord`,
    such as an empty one."""
    try:
        with naming(path):
            data = path.read_bytes()
        return load_model(RunRecord, data)
    except ValueError:
        raise invalid_record(path) from None


def invalid_record(path: Path) -> UsageError:
    """Return the `validation` error at `record` for an invalid fetched file."""
    msg = f"{path} is not a valid record; remove it and fetch again"
    return _invalid("a fetched record is invalid", "record", msg)


SpecOf = Callable[[str], JobSpec]
"""The JobSpec of a campaign's job, by its job id."""


def _own_record(job: CampaignJob, run_id: str, record: RunRecord) -> bool:
    """Whether `record` has status `ok` and the given run and job ids."""
    return (record.status, record.run_id, record.job_id) == ("ok", run_id, job.job_id)


def _matches_spec(spec: JobSpec, record: RunRecord) -> bool:
    """Whether `record` ran the work and targets of `spec`."""
    return target_mismatch(spec, record) is None and work_mismatch(spec, record) is None


def _ok(
    job: CampaignJob, run_id: str, record: RunRecord, spec_of: SpecOf | None
) -> bool:
    """Whether `record` is the `ok` record `run_id` of `job` and, unless `spec_of`
    is None, ran the work and the targets of the job's JobSpec in it, as
    `work_mismatch` and `target_mismatch` judge them for `prism report --plan
    --site`."""
    return _own_record(job, run_id, record) and (
        spec_of is None or _matches_spec(spec_of(job.job_id), record)
    )


def campaign_specs(campaign: Campaign, site: SiteProfile) -> SpecOf:
    """Return the JobSpec of each canary and plan job of `campaign` on `site`, by
    job id, as submit expands them: the canaries of the canary plan that
    `_held_canary` gives, also for a campaign that an earlier PRISM started, then
    the plan. It reads and expands the plan copy on its first call, so a poll that
    judges no record reads no plan. That call raises what `load_plan` and `expand`
    raise, and `KeyError` for a job id the campaign does not plan."""

    @functools.cache
    def specs() -> dict[str, JobSpec]:
        plan = load_plan(campaign.plan)
        return {
            p.spec.job_id: p.spec
            for q in (_held_canary(campaign, plan, site), plan)
            for p in expand(q, site)
        }

    return lambda job_id: specs()[job_id]


def kept_record(job: CampaignJob, directory: Path, spec_of: SpecOf) -> CampaignJob:
    """Return `job` as `succeeded` when it is `failed` or `lost` and the campaign
    dir `directory` holds an ok record of its newest attempt, as when the
    time limit or SIGKILL ended it in teardown (row 2 of docs/remote.md#states).
    Keep the verdicts for the records considered. Status and fetch both apply it,
    so `--retry failed` or `--retry lost` never selects a job that measured.
    A record of other work or targets than the job's JobSpec in `spec_of`, which
    `prism report --plan --site` never counts, never turns a job `succeeded`. Raises
    nothing for a missing log tail or record, and what `read_record` and `stat`
    raise."""
    if job.state not in ("failed", "lost"):
        return job
    judged = list(_judge_records(job, directory, spec_of))
    return _kept(job.model_copy(update={"judged": judged}), (r.ok for r in judged))


def _judge_records(
    job: CampaignJob, directory: Path, spec_of: SpecOf
) -> Iterator[JudgedRecord]:
    """Yield one verdict per named record of the newest attempt, in the order
    the log tail first names each. Stop after the first ok verdict. `ok` depends
    only on the record file that the five fields of a stat before the read
    stamp, and, for a record of the job, its JobSpec that `spec` digests."""

    @functools.cache
    def current_spec() -> tuple[JobSpec, str]:
        spec = spec_of(job.job_id)
        return spec, hashlib.sha256(spec.model_dump_json().encode()).hexdigest()

    prior = {r.run_id: r for r in job.judged}
    for run_id, path in _named_record_paths(directory, job, job.attempt):
        try:
            info = path.stat()
        except OSError as err:
            # One stat keeps the errnos that Path.is_file treats as no file.
            if err.errno in (errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP):
                continue
            raise
        if not stat.S_ISREG(info.st_mode):
            continue
        verdict = prior.get(run_id)
        if (
            verdict is None
            or (
                verdict.dev,
                verdict.ino,
                verdict.size,
                verdict.mtime_ns,
                verdict.ctime_ns,
            )
            != (
                info.st_dev,
                info.st_ino,
                info.st_size,
                info.st_mtime_ns,
                info.st_ctime_ns,
            )
            or (verdict.spec is not None and verdict.spec != current_spec()[1])
        ):
            record = read_record(path)
            digest = None
            ok = False
            if _own_record(job, run_id, record):
                spec, digest = current_spec()
                ok = _matches_spec(spec, record)
            verdict = JudgedRecord(
                run_id=run_id,
                dev=info.st_dev,
                ino=info.st_ino,
                size=info.st_size,
                mtime_ns=info.st_mtime_ns,
                ctime_ns=info.st_ctime_ns,
                spec=digest,
                ok=ok,
            )
        yield verdict
        if verdict.ok:
            return


def _incomplete(
    directory: Path, job: CampaignJob, attempts: Mapping[int, Attempt]
) -> Incomplete | None:
    """Return why the evidence in the campaign dir `directory` of `job`, a job that
    is not submitted or running, is known to be incomplete, by the markers and the
    `stale` or `tailed` lines that status.sh printed for `attempts`, its attempt
    dirs on the cluster, or None, which it always is for a submitted or running
    job. The newest attempt of a finished or lost job comes first. A failed job
    with a fetched `log_tail` and a log tail on the cluster, and a lost job whose
    attempt started, are `stale_tail` when the cluster's log.tail is stale,
    missing, or not the local `log.tail`, by its `cksum`, as when the log outgrew
    it, a read failed, a fetch from another machine wrote it again during this
    one's, or the job never exited. A succeeded job, by exit_code 0 or by an ok
    record that its local tail names, never is, because no newer tail changes its
    state. Else a finished or lost job is `missing_record` when the record that
    the first line of the cluster's tail other than its count line names is on the
    cluster and neither the job's records dir nor `quarantine/` holds it, as when
    the fetch listed the records before the job wrote its own. Else a job, also a
    cancelled or ambiguous one, is `older_attempt` when an older attempt holds
    evidence that `_lacks` finds, as when a run of that attempt ended after the
    last fetch."""
    if job.state in ("submitted", "running"):
        return None
    marker = attempts.get(job.attempt)
    # status.sh prints `stale` or `tailed` only for an attempt with an exit_code
    # and a log.tail, or a `started` marker or a log and no exit_code.
    if (
        job.state in (*_FINISHED, "lost")
        and marker is not None
        and (marker.stale or marker.tailed is not None)
        and (job.log_tail is not None or job.state == "lost")
    ):
        tail = local_tail(directory, job)
        if job.state != "succeeded" and not _current(tail, marker):
            return "stale_tail"
        if not _has_record(directory, job, marker.held):
            return "missing_record"
    here = directory / job_dir(job) / "attempts"
    if any(
        _lacks(directory, job, here / str(n), a)
        for n, a in attempts.items()
        if n < job.attempt
    ):
        return "older_attempt"
    return None


def _current(tail: Path, marker: Attempt) -> bool:
    """Whether the local `tail` is the log.tail that the `tailed` stamp of
    `marker` vouches for, by its `cksum`."""
    here = _cksum(tail.read_bytes()) if tail.is_file() else None
    stamp = marker.tailed
    return stamp is not None and stamp.partition(" ")[2] == here


def _has_record(directory: Path, job: CampaignJob, held: str | None) -> bool:
    """Whether the record `held` that a cluster tail of `job` names, if any, is in
    the job's records dir or `quarantine/` in the campaign dir `directory`."""
    records = directory / PurePosixPath(job_dir(job)).parents[1] / "records"
    return held is None or any(
        (d / f"{held}.json").is_file() for d in (records, directory / "quarantine")
    )


def _lacks(directory: Path, job: CampaignJob, here: Path, marker: Attempt) -> bool:
    """Whether the attempt dir `here` in the campaign dir `directory` lacks
    evidence that `marker`, the same attempt of `job` on the cluster, holds: an
    `exit_code` it lacks or holds with another number, a `cancel` marker, a
    log.tail that the next fetch writes again or that is not the local one, or a
    record that the cluster's tail names."""
    try:
        code: int | None = int((here / "exit_code").read_text())
    except (FileNotFoundError, ValueError):
        code = None
    return (
        (marker.exit_code is not None and marker.exit_code != code)
        or (marker.cancel and not (here / "cancel").is_file())
        or marker.stale
        or (marker.tailed is not None and not _current(here / "log.tail", marker))
        or not _has_record(directory, job, marker.held)
    )


# Each byte with its bits in reverse order, so `zlib.crc32`, a CRC that reads
# bits least significant first, computes the CRC that POSIX `cksum` defines.
_REVERSED = bytes(int(f"{b:08b}"[::-1], 2) for b in range(256))


def _cksum(data: bytes) -> str:
    """Return what POSIX `cksum` prints for `data` on stdin, `<crc> <bytes>`: the
    CRC-32 of polynomial 0x04C11DB7 over the data and then its length in the
    fewest bytes, least significant first, complemented."""
    size = len(data)
    message = (data + size.to_bytes((size.bit_length() + 7) // 8, "little")).translate(
        _REVERSED
    )
    crc = zlib.crc32(message, 0xFFFFFFFF) ^ 0xFFFFFFFF
    return f"{int(f'{crc:032b}'[::-1], 2) ^ 0xFFFFFFFF} {size}"


def local_tail(directory: Path, job: CampaignJob) -> Path:
    """Return the path of the log tail of `job`'s newest attempt in the campaign
    dir `directory`, where fetch writes it. Pure, and raises nothing."""
    return directory / job_dir(job) / "attempts" / str(job.attempt) / "log.tail"


def _kept(job: CampaignJob, oks: Iterable[bool]) -> CampaignJob:
    """In row 2 of docs/remote.md#states, a `failed` or `lost` job turns
    `succeeded` when any of `oks` is true. Status, fetch, and `list_campaigns`
    decide it here."""
    if job.state in ("failed", "lost") and any(oks):
        return job.model_copy(update={"state": "succeeded"})
    return job


def _new_jobs(plan: QualificationPlan, site: SiteProfile) -> list[CampaignJob]:
    """Return the canary jobs, then the plan's jobs, in expansion order, which is
    the order `plan expand` writes to `manifest.json`, each job id once, so a
    baseline cell that two jobs share runs and is tracked once, each with an
    empty `submitted` list."""
    per_node = site.launch.ranks_per_node
    roles: list[tuple[Literal["canary", "plan"], QualificationPlan]] = [
        ("canary", canary_plan(plan, site)),
        ("plan", plan),
    ]
    return [
        CampaignJob(
            job_id=job.spec.job_id,
            job=job.job,
            role=role,
            nodes=nodes_for(job.spec.ranks, per_node)[0],
            submitted=[],
        )
        for role, p in roles
        for job in distinct_jobs(expand(p, site))
    ]


def status(
    campaign_dir: str,
    site_path: str | None = None,
    wait_s: int | None = None,
    *,
    collector: Collector | None = None,
) -> dict[str, Any]:
    """Run `prism remote status` and return its document (docs/remote.md#status):
    `campaign`, the `counts` of the eight states, `changed`, true when a state differs
    from the cached campaign, `next`, `summary`, every job, and `warnings` when
    there are any, as `campaign_step` gives them.

    Each poll runs `status.sh` and `reconcile`, as `_poll` does, which first
    gives each job what the campaign.json that submit uploaded knows of its
    attempts. With `wait_s`, capped at 540, it
    polls again after 2, 4, 8, and 16 s, then every 30 s, while a job is in flight,
    and returns on the first changed state or once `wait_s` has passed since the
    call began. It starts a poll only when one as long as the last ends by then,
    and a later poll gets the whole seconds left as its step timeout when they
    are fewer than `access.timeout_s`. Such a poll still running then is stopped,
    and the poll before it stands. So the call returns by `wait_s` plus 1 s of
    rounding and the 7 s `run_child` takes to stop a step, unless the initial
    polls run longer: at most three steps, the deploy probe and a second poll
    before the first job goes out, and a rebuild step before them with
    `site_path` and no local campaign.json, each ending by `access.timeout_s`
    plus that 7 s. Under a
    site with `cpu_policy`, each poll queues the readings due on `collector`, a
    `policy.Collector`, and returns without waiting for them, and the next poll
    comes after the site's `cpu_policy.fast_poll_s` while a job waits in the
    queue or a running job lacks a first reading of a node. Without `collector`,
    status uses its own and closes it before it returns: with `wait_s` its runs end
    by `wait_s`, so the bound above holds, and without `wait_s` it starts no run. A
    reading cut at the wait, or not started, stays due and gets a warning that names
    it. A collector that fails
    leaves only its reading failed (docs/remote.md#cpu-policy). `next.argv`
    carries the capped `wait_s`, or 540 without one. With `site_path` and no local
    campaign.json, it rebuilds the campaign dir from the copy submit uploaded to
    `<workdir>/campaigns/<name>` and the markers. Raises what `load_campaign`,
    `site_access`, and `run_step` raise, so a failed queue read is `io_error` at
    `remote.status` and writes nothing, `UsageError` kind
    `validation` at `--campaign` when the cluster has no campaign of that name to
    rebuild from, and `ScenarioError` kind `io_error` at `remote.status` when its
    uploaded campaign.json is not a `prism.campaign/v1` document, what `_rebuild`
    raises, what `campaign_step` and `controlling` raise for a campaign dir
    that does not own its remote dir or that another process drives, what
    `deployed_digest` raises before the first job goes out, what
    `read_record` raises for a record that a failed or lost job's log tail
    names, and, without `collector`, `OSError` when a CPU policy reading cannot
    be written."""
    directory = campaign_path(campaign_dir)
    path = directory / "campaign.json"
    with contextlib.ExitStack() as held:
        held.enter_context(controlling(directory))
        cached = _read_campaign(path)
        if cached is not None:
            stored = cached
        elif site_path is not None:
            stored = _rebuild(directory, site_path)
            held.enter_context(controlling(directory))
        else:
            stored = load_campaign(directory)
        site = load_site(stored.site)
        access, _ = site_access(site)
        wait = min(wait_s or 0, WAIT_S)
        deadline = time.monotonic() + wait
        own = collector is None
        if collector is None:
            collector = Collector(wait)
        current, ready, warnings = _watch(site, access, stored, deadline, collector)
        write_campaign(current, path)
        if own:
            collector.close()
            warnings += _cut_readings(
                site, wait, collector.cut(), collector.unstarted()
            )
    doc = {
        "campaign": current.name,
        "counts": _counts(current),
        "changed": _states(current) != _states(stored),
        "next": next_action(
            current,
            WAIT_S if wait_s is None else wait,
            bundle_ready=ready,
            allowed=site_limit(site),
        ),
        "summary": _summary(current),
        "jobs": [job.model_dump(exclude={"judged"}) for job in current.jobs],
    }
    if warnings:
        doc["warnings"] = warnings
    return doc


def _cut_readings(
    site: SiteProfile,
    wait: int,
    cut: Sequence[tuple[str, int, str, str]],
    unstarted: Sequence[tuple[str, int, str, str]],
) -> list[str]:
    """Return one warning for each reading in `cut`, whose collector run status
    stopped at its `--wait-s` of `wait`, and for each in `unstarted`, which no
    run of status started, as `Collector.cut` and `Collector.unstarted` give
    them."""
    if not cut and not unstarted:
        return []
    assert site.cpu_policy is not None
    cure = (
        f"so it stays due; pass a --wait-s above cpu_policy.timeout_s "
        f"{site.cpu_policy.timeout_s:g}, or run prism remote follow"
    )
    late = (
        f"did not start within --wait-s {wait}"
        if wait
        else "did not start, since status without --wait-s starts no collector run"
    )
    return [
        f"the {when} CPU policy reading of node {node} for job {job_id} attempt "
        f"{attempt} was still running at --wait-s {wait} and was stopped, {cure}"
        for job_id, attempt, node, when in cut
    ] + [
        f"the {when} CPU policy reading of node {node} for job {job_id} attempt "
        f"{attempt} {late}, {cure}"
        for job_id, attempt, node, when in unstarted
    ]


def _watch(
    site: SiteProfile,
    access: Access,
    stored: Campaign,
    deadline: float,
    collector: Collector,
) -> tuple[Campaign, bool, list[str]]:
    """Poll until a job state changes, no job is in flight, or the
    `time.monotonic()` instant `deadline` passes, and return the last poll that
    finished, with the warnings of every one. A poll starts only when one as long
    as the last ends by `deadline`, and a later poll times out at `deadline`,
    rounded up to the whole second. The next poll comes after the wait `_poll`
    returns when it returns one, else after the next wait of 2, 4, 8, and 16 s,
    then 30 s."""
    start = time.monotonic()
    digest = stored.deploy.digest
    current, ready, warnings, eager = _poll(
        site, access, stored, digest, collector=collector
    )
    if digest is not None and _unsubmitted(current):
        # Submit pins this laptop's deploy record until the first job goes out.
        # Decided on the poll, which reads the markers and the uploaded copy as
        # the poll of submit does, since a campaign rebuilt from an earlier
        # PRISM's copy has no attempts in campaign.json.
        digest = deployed_digest(site, access) or ""
        start = time.monotonic()
        current, ready, warnings, eager = _poll(
            site, access, stored, digest, collector=collector
        )
    took = time.monotonic() - start
    backoff = itertools.chain((2, 4, 8, 16), itertools.repeat(30))
    while True:
        left = deadline - time.monotonic() - took
        flying = any(map(_flying, current.jobs))
        if left <= 0 or not flying or _states(current) != _states(stored):
            break
        time.sleep(min(next(backoff) if eager is None else eager, left))
        start = time.monotonic()
        left_s = math.ceil(deadline - start)
        cut = left_s < access.timeout_s
        bounded = access.model_copy(update={"timeout_s": min(access.timeout_s, left_s)})
        try:
            current, ready, more, eager = _poll(
                site, bounded, current, digest, collector=collector
            )
        except StepTimeout:
            if not cut:
                raise
            break
        took = time.monotonic() - start
        warnings = list(dict.fromkeys([*warnings, *more]))
    return current, ready, warnings


def _poll(
    site: SiteProfile,
    access: Access,
    campaign: Campaign,
    digest: str | None,
    *,
    collector: Collector | None = None,
) -> tuple[Campaign, bool, list[str], float | None]:
    """Run one `status.sh` step and return the campaign that `reconcile` and
    `kept_record` give, whether the bundle submit runs on is READY, always true
    in preinstalled mode, and the warnings of `campaign_step`. Before it
    reconciles, each job takes what the same job in the uploaded campaign.json
    knows of its attempts, as `_merged` gives it. So, unless this campaign.json
    lists the copy's newest `uploads` id, a job that the copy names at a greater
    attempt is reconciled at that attempt, as a rebuild from that copy reads it.
    Once a job has gone out, the campaign takes the bundle
    that the owner file of its remote dir names. With `collector` and a site
    with `cpu_policy`, it then queues on `collector` the readings due for
    each job's newest attempt in the campaign dir, and returns as its last
    item the site's `cpu_policy.fast_poll_s` when a job waits in the queue, or
    is running and a node of its newest attempt had no `first` reading when the
    poll read the markers, else None, so a queued job's first reading comes soon
    after it starts.
    Raises `ScenarioError` kind `io_error` at `remote.status` for a bad or missing
    now line or a queue line that is not UTF-8, and what `campaign_step`,
    `_read_uploaded`, and `_attempts` raise."""
    result = _status_lines(
        site, access, campaign.remote_dir, identity(campaign), campaign.cluster, digest
    )
    lines, warnings = result.lines, result.warnings
    found = _found(result.raw_lines)
    attempts = _attempts(result.raw_lines, "status")
    owner = Owner.parse(found.get(b"owner", b""))
    if attempts and owner is not None and owner.owns(campaign):
        # Once a job has gone out, the owner file names the bundle the
        # campaign's jobs run on, which a submit cut after its claim did not
        # record here.
        deploy = campaign.deploy.model_copy(update={"digest": owner.bundle})
        campaign = campaign.model_copy(update={"deploy": deploy})
    if copy := found.get(b"campaign"):
        uploaded = _read_uploaded(copy, campaign.remote_dir)
        own = bool(uploaded.uploads) and uploaded.uploads[-1] in campaign.uploads
        held = {j.job_id: j for j in uploaded.jobs}
        jobs = [
            _merged(j, held[j.job_id], own) if j.job_id in held else j
            for j in campaign.jobs
        ]
        campaign = campaign.model_copy(update={"jobs": jobs})
    queue_lines = []
    for line in result.raw_lines:
        if not line.startswith(b"queue "):
            continue
        raw = line.removeprefix(b"queue ")
        try:
            queue_lines.append(raw.decode() + "\n")
        except UnicodeDecodeError as err:
            raise _status_error(
                f"the queue listed a line that is not UTF-8: {raw!r}"
            ) from err
    snapshot = Snapshot(
        now=int_line(result.raw_lines, 0, "now", "status"),
        queue=QUEUE_PARSERS[site.scheduler]("".join(queue_lines)),
        attempts=attempts,
    )
    ready = campaign.deploy.digest is None or "ready 1" in lines
    current = reconcile(campaign, snapshot)
    directory = Path(campaign.plan).parent
    spec_of = campaign_specs(campaign, site)
    jobs = [kept_record(job, directory, spec_of) for job in current.jobs]
    jobs = [
        j.model_copy(
            update={"incomplete": _incomplete(directory, j, attempts.get(j.job_id, {}))}
        )
        for j in jobs
    ]
    eager = None
    if collector is not None and site.cpu_policy is not None:
        due = [
            (j, m)
            for j in current.jobs
            if (m := attempts.get(j.job_id, {}).get(j.attempt)) is not None
        ]
        if any(j.state == "submitted" for j in current.jobs) or any(
            j.state == "running"
            and not reading_path(directory, j.job_id, j.attempt, node, "first").exists()
            for j, m in due
            for node in m.nodes
        ):
            eager = site.cpu_policy.fast_poll_s
        newest = [
            (j.job_id, j.attempt, m.nodes, m.exit_code is not None) for j, m in due
        ]
        collector.start(site.cpu_policy, directory, newest)
    return current.model_copy(update={"jobs": jobs}), ready, warnings, eager


def _merged(job: CampaignJob, held: CampaignJob, own: bool) -> CampaignJob:
    """Return `job` with what `held`, the same job in the uploaded campaign.json,
    knows of its attempts: unless `own`, `job` at `held.attempt` when that is
    greater, without the fields a poll derives, which belong to an older attempt,
    and each attempt that `held` lists in `submitted`, `refused`, `fenced`, or,
    unless `own`, `claimed` added to the same list of `job`, with `submitted`
    null only when both are. The copy's `claimed` lists each attempt that the
    submit that uploaded it may claim, sent to a step or not. `own` says that
    this campaign.json lists the copy's newest `uploads` id, which a submit
    adds only in the write that ends it, which records each job that its steps
    took (`_submit_jobs`), and which a rebuild copies with the copy's whole
    `claimed` (`_rebuild`), so `job.claimed` already lists each attempt of the
    copy's `claimed` that a step of that submit took, and `job.attempt` is at
    least each of them. Pure, and raises nothing."""
    if held.attempt > job.attempt and not own:
        job = CampaignJob(
            **job.model_dump(exclude=_POLL_FIELDS | {"attempt"}), attempt=held.attempt
        )
    submitted = job.submitted
    if held.submitted is not None:
        submitted = sorted({*(job.submitted or ()), *held.submitted})
    return job.model_copy(
        update={
            "submitted": submitted,
            "claimed": job.claimed if own else sorted({*job.claimed, *held.claimed}),
            "refused": sorted({*job.refused, *held.refused}),
            "fenced": sorted({*job.fenced, *held.fenced}),
        }
    )


def _resumed(
    site: SiteProfile, access: Access, campaign: Campaign
) -> tuple[Campaign, list[str]]:
    """Return `campaign` as the cluster holds it, from one `_poll`, which also
    reads the uploaded campaign.json. The markers can hold an attempt that
    the cached campaign.json missed, as after a submit step cut between its claim
    and its answer, and the uploaded copy may hold the only count of an attempt
    whose markers a scratch purge removed. So each job is at its newest attempt,
    with the handle its markers give or, by row 8, its one live run tagged with
    its job id and this campaign's nonce. Submit, its `--retry`, and cancel act on
    this view, never on the cached campaign.json. Return it with the warnings of
    the poll. Raises what `_poll` raises."""
    current, _, warnings, _ = _poll(site, access, campaign, campaign.deploy.digest)
    return current, warnings


def _status_lines(
    site: SiteProfile,
    access: Access,
    remote_dir: str,
    owner: str,
    cluster: str | None,
    digest: str | None,
) -> StepOutput:
    workdir = _workdir(remote_dir)
    name = posixpath.basename(remote_dir)
    scripts = (f"{site.scheduler}.sh", "markers.sh", "status.sh")
    # The last 1 makes status.sh print the uploaded campaign.json, which each
    # poll merges, and the plan if readable, which a rebuild writes.
    args = [workdir, remote_dir, name, cluster or "", digest or "", "1"]
    return campaign_step(access, "status", scripts, remote_dir, owner, args)


def _rebuild(directory: Path, site_path: str) -> Campaign:
    """Write the local campaign dir from the campaign.json and plan that submit
    uploaded, with a copy of `site_path`, and return the campaign as
    `_read_uploaded` reads it. Raises `UsageError` kind `validation` at
    `--campaign` when the cluster holds no campaign.json of that name, with what a
    claimed name without one needs, and kind `context_conflict` there when the
    copy names another nonce or plan than the owner file or the owner line does
    not parse, `ScenarioError` kind `io_error` at `remote.status` when the
    login node cannot read the uploaded plan, the plan line is not base64, or
    the plan's sha256 differs from `plan_sha256`, and what `_unread`,
    `_read_uploaded`, `_make_dir`, and `_write_bytes` raise."""
    site = load_site(site_path)
    access, workdir = site_access(site)
    remote_dir = f"{workdir}/campaigns/{directory.name}"
    # A rebuild has no identity until it reads the copy, so it sends none and
    # checks the copy against the owner line below.
    result = _status_lines(site, access, remote_dir, "", None, None)
    for line in result.lines:
        _unread(line, "status")
    found = _found(result.raw_lines)
    raw_owner = found.get(b"owner")
    if b"campaign" not in found:
        msg = f"{remote_dir}/campaign.json does not exist"
        if raw_owner is not None:
            msg = _claimed(remote_dir, raw_owner.decode(errors="replace"))
        raise _invalid(
            f"no campaign {directory.name} on site {site.name}", "--campaign", msg
        )
    remote = _read_uploaded(found[b"campaign"], remote_dir)
    owner = None if raw_owner is None else Owner.parse(raw_owner)
    if raw_owner is not None and (owner is None or not owner.owns(remote)):
        theirs = owner.nonce if owner is not None else "(unreadable)"
        msg = (
            f"{remote_dir}/campaign.json names nonce {remote.nonce or '-'} and "
            f"its owner file nonce {theirs}, so a rebuild cannot adopt the copy; "
            "drive the campaign from the campaign dir that holds the owner's nonce"
        )
        raise UsageError(
            ErrorKind.CONTEXT_CONFLICT,
            f"campaign {directory.name} exists on the cluster",
            details=[{"loc": "--campaign", "msg": msg}],
        )
    path = f"{remote_dir}/plan.yaml"
    if b"plan" not in found:
        raise _status_error(f"cannot read {path}")
    try:
        plan = base64.b64decode(found[b"plan"], validate=True)
    except binascii.Error:
        raise _status_error(f"the uploaded {path} is not valid") from None
    if hashlib.sha256(plan).hexdigest() != remote.plan_sha256:
        raise _status_error(
            f"the uploaded {path} does not match the plan_sha256 of the uploaded campaign.json"
        )
    _make_dir(directory)
    _write_bytes(directory / "plan.yaml", plan)
    _write_bytes(directory / "site.yaml", Path(site_path).read_bytes())
    return _rebased(remote, directory)


def _claimed(remote_dir: str, line: str) -> str:
    """The message for the campaign dir `remote_dir` whose owner file reads `line`
    and that holds no campaign.json."""
    nonce = line.split(" ", 1)[0]
    return (
        f"{remote_dir}/owner names nonce {nonce}, and {remote_dir}/campaign.json "
        "does not exist. A first submit claimed the name and has not staged a "
        "job. Submit again from the campaign dir that holds that nonce, or, once "
        f"no submit of this name runs, remove {remote_dir}/owner"
    )


def _found(lines: Iterable[bytes]) -> dict[bytes, bytes]:
    """Return the bytes of the `owner`, `campaign`, and `plan` lines of a
    `status.sh` poll by their first word."""
    return dict(
        line.split(b" ", 1)
        for line in lines
        if line.startswith((b"owner ", b"campaign ", b"plan "))
    )


def _read_uploaded(data: bytes, remote_dir: str) -> Campaign:
    """Return what `_uploaded` reads from `data`, the campaign.json that submit
    uploaded to `remote_dir`. Raises `ScenarioError` kind `io_error` at
    `remote.status` when it is not a `prism.campaign/v1` document."""
    try:
        return _uploaded(data)
    except ValueError:
        raise _status_error(
            f"the uploaded {remote_dir}/campaign.json is not valid"
        ) from None


def _status_error(msg: str) -> ScenarioError:
    return ScenarioError(
        ErrorKind.IO_ERROR,
        "the remote step status failed",
        details=[{"loc": "remote.status", "msg": msg}],
    )


def _uploaded(data: bytes) -> Campaign:
    """Return the campaign of `data`, a campaign.json that submit uploaded, with
    each job that has an attempt `submitted` until `reconcile` reads its markers,
    because the copy holds no states, and `spend_unknown` set when it names no
    job's attempt, as an earlier PRISM's copy. Raises `ValueError` when it is
    not a `prism.campaign/v1` document."""
    campaign = load_model(Campaign, data)
    unknown = any("attempt" not in j.model_fields_set for j in campaign.jobs)
    jobs = [
        j.model_copy(update={"state": "submitted"}) if j.attempt else j
        for j in campaign.jobs
    ]
    return campaign.model_copy(update={"jobs": jobs, "spend_unknown": unknown})


def _rebased(campaign: Campaign, directory: Path) -> Campaign:
    """Return `campaign` with `site` and `plan` naming the copies in `directory`,
    which submit and the rebuild write there, so a moved or copied campaign dir
    names itself in `next`."""
    return campaign.model_copy(
        update={
            "site": str(directory / "site.yaml"),
            "plan": str(directory / "plan.yaml"),
        }
    )


def _named_on_cluster(
    lines: Iterable[bytes],
) -> dict[tuple[str, int], list[tuple[str, RunRecord]]]:
    """Return the `record <job_id> <n> <run_id> <json>` lines of `campaigns.sh`
    by job id and attempt number, skipping a record that is not a valid
    `RunRecord`."""
    found: dict[tuple[str, int], list[tuple[str, RunRecord]]] = {}
    for line in lines:
        parts = line.split(b" ", 4)
        if len(parts) != 5 or parts[0] != b"record" or not parts[2].isdigit():
            continue
        _, job_id, n, run_id, doc = parts
        try:
            record = load_model(RunRecord, doc)
        except ValueError:
            continue
        key = (job_id.decode(errors="replace"), int(n))
        found.setdefault(key, []).append((run_id.decode(errors="replace"), record))
    return found


def _attempts(lines: Iterable[bytes], step: str) -> dict[str, dict[int, Attempt]]:
    """Return the markers of the `attempt` and marker lines that `status.sh` and
    `campaigns.sh` print, by job id and attempt number, skipping every other line,
    any attempt dir not named by a number, an `exit_code` that is not one, a line whose
    job id is not UTF-8, and a `handle`, `started`, or `nodes` line whose value is not
    UTF-8. The `attempt`, `cancel`, `refused`, `fenced`, and `live` markers count
    whatever they hold. A record name that is not UTF-8 reads as none, and a `tailed`
    line whose value is not UTF-8 reads as `stale`. Raises what `_unread` raises for an
    `unread <path>` line."""
    found: dict[str, dict[int, Attempt]] = {}
    for line in lines:
        if line.startswith(b"unread "):
            _unread(line.decode(errors="replace"), step)
        raw_kind, raw_id, raw_n, raw_value = (*line.split(b" ", 3), b"", b"", b"")[:4]
        try:
            kind, job_id, n = raw_kind.decode(), raw_id.decode(), raw_n.decode()
            if kind not in _MARKERS or not n.isdecimal():
                continue
            value = raw_value.decode() if kind in _VALUED_MARKERS else ""
        except UnicodeDecodeError:
            continue
        if kind == "exit_code" and not value.isdecimal():
            continue
        attempts = found.setdefault(job_id, {})
        marker = attempts.get(int(n), Attempt())
        if kind == "handle":
            marker = replace(marker, handle=value or None)
        elif kind == "started":
            # The launch preamble writes `unset` when no scheduler set a handle,
            # as cancel.sh also reads it.
            marker = replace(
                marker, started=None if value == "unset" else value or None
            )
        elif kind == "exit_code":
            marker = replace(marker, exit_code=int(value))
        elif kind == "cancel":
            marker = replace(marker, cancel=True)
        elif kind == "refused":
            marker = replace(marker, refused=True)
        elif kind == "fenced":
            marker = replace(marker, fenced=True)
        elif kind == "live":
            marker = replace(marker, live=True)
        elif kind == "nodes":
            marker = replace(marker, nodes=tuple(job_nodes(value)))
        elif kind in ("stale", "tailed"):
            held, _, stamp = raw_value.partition(b" ")
            name = None
            tailed = None
            try:
                name = _RECORD_FILE.fullmatch(held.decode())
                if kind == "tailed":
                    tailed = stamp.decode()
            except UnicodeDecodeError:
                pass
            marker = replace(
                marker,
                stale=tailed is None,
                tailed=tailed,
                held=name[1] if name else None,
            )
        attempts[int(n)] = marker
    return found


def _unread(line: str, step: str) -> None:
    """Raise `ScenarioError` kind `io_error` at `remote.<step>` for the line
    `unread <path>` from a remote step, a dir the cluster could not list or
    enter or a file it could not read, so the command writes nothing and the
    next one reads the path again."""
    if line.startswith("unread "):
        raise ScenarioError(
            ErrorKind.IO_ERROR,
            f"the remote step {step} failed",
            details=[{"loc": f"remote.{step}", "msg": f"cannot read {line[7:]}"}],
        )


def _states(campaign: Campaign) -> list[State]:
    return [job.state for job in campaign.jobs]


def _counts(campaign: Campaign) -> dict[str, int]:
    return {s: sum(j.state == s for j in campaign.jobs) for s in get_args(State)}


def _summary(campaign: Campaign) -> str:
    """One sentence an agent relays on each poll, such as `14 of 18 jobs done, 1
    running, 2 pending, 1 failed.`, with `, <n> exited nonzero after writing its
    record` after the done count when succeeded jobs did, `, <n> other runs
    queued` when jobs list runs in `other_runs`, `, <n> unanswered submits` when
    jobs list attempts in `submitting`, or in `unresolved` and not in `refused`,
    and `, <n> refused submits whose marker is gone` last when jobs list
    attempts in both `unresolved` and `refused`."""
    counts = _counts(campaign)
    parts = [f"{counts['succeeded']} of {len(campaign.jobs)} jobs done"]
    late = sum(j.state == "succeeded" and bool(j.exit_code) for j in campaign.jobs)
    if late:
        parts.append(f"{late} exited nonzero after writing its record")
    parts += [
        f"{counts[s]} {_SUMMARY_WORD.get(s, s)}" for s in _SUMMARY_ORDER if counts[s]
    ]
    if runs := sum(len(j.other_runs) for j in campaign.jobs):
        parts.append(f"{runs} other run{'' if runs == 1 else 's'} queued")
    gone = sum(n in j.refused for j in campaign.jobs for n in j.unresolved)
    calls = sum(len(j.submitting) + len(j.unresolved) for j in campaign.jobs) - gone
    if calls:
        parts.append(f"{calls} unanswered submit{'' if calls == 1 else 's'}")
    if gone:
        parts.append(
            f"{gone} refused submit{'' if gone == 1 else 's'} whose marker is gone"
        )
    return ", ".join(parts) + "."


_CANCEL_LINES = {
    "cancelled": re.compile(r"cancelled ([^ ]+) ([0-9]+) (.+)"),
    "stopped": re.compile(r"stopped ([^ ]+) ([0-9]+|-) (.+)"),
}


def _cancel_line(line: str, kind: str, jobs: Collection[str]) -> tuple[str, str, str]:
    """Return the job id, attempt digits (`-` also for stopped), and handle.
    The handle is the rest of the line because its marker can contain spaces.
    Raise `io_error` at `remote.cancel` for any other form or an unknown job."""
    match = _CANCEL_LINES[kind].fullmatch(line)
    if match is None:
        msg = f"the {kind} line holds no job, attempt, and handle: {line}"
    elif match[1] not in jobs:
        msg = f"the {kind} line names a job outside the campaign: {line}"
    else:
        return match[1], match[2], match[3]
    raise ScenarioError(
        ErrorKind.IO_ERROR,
        "the remote step cancel failed",
        details=[{"loc": "remote.cancel", "msg": msg}],
    )


def cancel(campaign_dir: str, only: Collection[str] = ()) -> dict[str, Any]:
    """Run `prism remote cancel` and return `campaign`, the `cancelled` jobs with
    `job_id`, `role`, `attempt`, and `handle`, `next`, and `warnings` when there
    are any: the poll's, as `campaign_step` gives them, and one per job below.

    It first reads the campaign as `_resumed` gives it, as submit does, so a job
    whose submit or retry step was cut after the scheduler took it is selected at
    that attempt with that run's handle. It selects each submitted, running, lost,
    or ambiguous job, with `only` just the listed ones among them, except a job
    fetched `stale_tail` or `missing_record`, which keeps its state and gets a
    warning that names the fetch, as a lost job may have written its ok record. A
    job fetched `older_attempt` is selected too, since what a fetch brings of an
    older attempt cannot change the state of the newest attempt, which cancel acts
    on. It writes a `cancel` marker in its newest attempt, the one the cluster holds
    when the step runs, unless that attempt already has an exit_code, then cancels
    through `prism_cancel` the handles of the attempts it marked that the queue
    lists with this campaign's tag, never by name or user: the handle of the newest
    attempt, else the attempt's `handle` or `started` marker. A marked attempt whose
    handle the queue no longer lists counts as cancelled. A job with none of them
    keeps its state and gets a warning, because its run may still be queued. Each
    run in the `other_runs` of a job, with `only` a listed one, goes to cancel.sh
    too, which, when the queue still lists the run with the job's tag, writes a
    `cancel` marker in the attempt whose `handle` or `started` marker names the run
    unless that attempt has an exit_code, cancels the run, and has it listed in
    `cancelled` with that attempt, None when no marker names it. It skips each
    `cancel.sh` line that is not UTF-8. Raises `UsageError`
    kind `validation` at `--only` for an unknown job id, what `_resumed`,
    `campaign_step`, and `controlling` raise for a campaign dir that does not own
    its remote dir or that another process drives, and what `load_campaign` and
    `run_step` raise, so a failed queue read is `io_error` at `remote.status` and a
    failed cancel `io_error` at `remote.cancel`, each with campaign.json unchanged.
    The job stays in the state the queue gives it, so a rerun cancels it again. A
    malformed `cancelled` or `stopped` line, or one naming a job outside the
    campaign, is `io_error` at `remote.cancel` with campaign.json unchanged."""
    directory = campaign_path(campaign_dir)
    with controlling(directory):
        cached = load_campaign(directory)
        _check_only(only, cached.jobs, "job")
        site = load_site(cached.site)
        access, _ = site_access(site)
        campaign, warnings = _resumed(site, access, cached)
        named = [j for j in campaign.jobs if not only or j.job_id in only]
        chosen = [j for j in named if j.state in _CANCELLABLE]
        picked = [j for j in chosen if j.incomplete in (None, "older_attempt")]
        others = [j for j in named if j.other_runs]
        warnings += [
            f"{j.job} attempt {j.attempt} was fetched incomplete, so cancel left it;"
            f" run prism remote fetch --campaign {directory}, then prism remote"
            " status, and cancel again if it is still lost"
            for j in chosen
            if j.incomplete not in (None, "older_attempt")
        ]
        lines = []
        if picked or others:
            for raw in _cancel_step(site, access, campaign, picked, others):
                try:
                    lines.append(raw.decode())
                except UnicodeDecodeError:
                    continue
        job_ids = {j.job_id for j in campaign.jobs}
        cancelled = [
            _cancel_line(line, "cancelled", job_ids)
            for line in lines
            if line.partition(" ")[0] == "cancelled"
        ]
        stopped = [
            _cancel_line(line, "stopped", job_ids)
            for line in lines
            if line.partition(" ")[0] == "stopped"
        ]
        marked = {
            job_id: (int(attempt), handle) for job_id, attempt, handle in cancelled
        }
        jobs = [
            _cancelled(j, *marked[j.job_id]) if j.job_id in marked else j
            for j in campaign.jobs
        ]
        campaign = campaign.model_copy(update={"jobs": jobs})
        if campaign != cached:
            write_campaign(campaign, directory / "campaign.json")
    doc = _changed_doc(campaign, "cancelled", marked, site_limit(site))
    roles = {j.job_id: j.role for j in campaign.jobs}
    doc["cancelled"] += [
        {
            "job_id": i,
            "role": roles[i],
            "attempt": None if n == "-" else int(n),
            "handle": h,
        }
        for i, n, h in stopped
    ]
    unconfirmed = [
        line.split(" ")[1] for line in lines if line.startswith("unconfirmed ")
    ]
    warnings += [
        f"no handle of job {job_id} is known and the queue lists no one live "
        "run tagged with it, so its run may still be queued; run status, and "
        "cancel again once it names a handle"
        for job_id in unconfirmed
    ]
    if warnings:
        doc["warnings"] = warnings
    return doc


def _cancelled(job: CampaignJob, attempt: int, handle: str) -> CampaignJob:
    """Return `job` cancelled at `attempt`, which cancel.sh found newer than the
    poll's when another controller's retry claimed it in between, with that
    attempt's `handle`."""
    if attempt == job.attempt:
        return job.model_copy(update={"state": "cancelled"})
    return job.model_copy(
        update={
            "state": "cancelled",
            "attempt": attempt,
            "handle": handle,
            "absent_since": None,
            "exit_code": None,
            "log_tail": None,
        }
    )


def _cancel_step(
    site: SiteProfile,
    access: Access,
    campaign: Campaign,
    picked: list[CampaignJob],
    others: list[CampaignJob],
) -> list[bytes]:
    """Run `cancel.sh` for the newest attempts of `picked` and the `other_runs` of
    `others`, and return its `cancelled <job_id> <attempt> <handle>`, `unconfirmed
    <job_id>`, and `stopped <job_id> <attempt or -> <handle>` lines."""
    triples = [
        arg
        for job in picked
        for arg in (
            f"{campaign.remote_dir}/{job_dir(job)}/attempts/{job.attempt}",
            job.job_id,
            job.handle or "",
        )
    ]
    runs = [
        arg
        for job in others
        for handle in job.other_runs
        for arg in (f"{campaign.remote_dir}/{job_dir(job)}", job.job_id, handle)
    ]
    remote_dir = campaign.remote_dir
    name = posixpath.basename(remote_dir)
    args = [remote_dir, name, campaign.cluster or "", *triples, "--", *runs, "--"]
    scripts = (f"{site.scheduler}.sh", "cancel.sh")
    return campaign_step(
        access, "cancel", scripts, remote_dir, identity(campaign), args
    ).raw_lines


def list_campaigns(site_path: str) -> dict[str, Any]:
    """Run `prism remote campaigns` and return `{"campaigns": [...]}`, one entry per
    `<workdir>/campaigns/*/campaign.json` with its `name`, `plan_sha256`, and the
    `counts` that `reconcile` gives from its markers alone, with no queue read: a
    job whose newest attempt left no dir counts as `ambiguous`, and a job whose
    newest attempt has a `cancel` marker and no `exit_code` never counts as
    `cancelled`, but as `submitted`, `running`, or `ambiguous` by its other markers,
    since only the queue shows whether its run ended. Row 2 reads the record that a
    failed attempt's log names on the cluster. `list_campaigns` has no plan copy
    of another machine's campaign, so it matches a record's job id alone. The
    status that resumes the campaign also judges the work. `warnings`, when there
    are any, names each campaign dir whose owner file has no campaign.json beside
    it, with what clears the claim. Raises what
    `site_access`, `read_script`, and `run_step` raise, and `ScenarioError` kind
    `io_error` at `remote.campaigns` for a bad or missing now line, an uploaded
    campaign.json that is not a `prism.campaign/v1` document, or a dir, marker,
    log, or record the login node cannot read. The step reads `workdir.sh` and
    `markers.sh` before `campaigns.sh`."""
    site = load_site(site_path)
    access, workdir = site_access(site)
    script = "".join(
        read_script(s) for s in ("workdir.sh", "markers.sh", "campaigns.sh")
    )
    lines = run_step(access, "campaigns", script, [workdir], access.timeout_s).raw_lines
    now = int_line(lines, 0, "now", "campaigns")
    groups: list[tuple[bytes, list[bytes]]] = []
    warnings = []
    for line in lines[1:]:
        text = line.decode(errors="replace")
        _unread(text, "campaigns")
        if text.startswith("claimed "):
            name, _, held = text.removeprefix("claimed ").partition(" ")
            warnings.append(_claimed(f"{workdir}/campaigns/{name}", held))
        elif line.startswith(b"campaign "):
            groups.append((line.removeprefix(b"campaign "), []))
        elif groups:
            groups[-1][1].append(line)
    campaigns = []
    for doc, markers in groups:
        try:
            campaign = _uploaded(doc)
        except ValueError:
            msg = f"an uploaded campaign.json under {workdir}/campaigns is not valid"
            raise ScenarioError(
                ErrorKind.IO_ERROR,
                "the remote step campaigns failed",
                details=[{"loc": "remote.campaigns", "msg": msg}],
            ) from None
        attempts = _attempts(markers, "campaigns")
        snapshot = Snapshot(now=now, queue=[], attempts=attempts, queue_read=False)
        named = _named_on_cluster(markers)
        jobs = []
        for job in reconcile(campaign, snapshot).jobs:
            records = named.get((job.job_id, job.attempt), [])
            verdicts = (
                _ok(job, run_id, record, spec_of=None) for run_id, record in records
            )
            jobs.append(_kept(job, verdicts))
        campaigns.append(
            {
                "name": campaign.name,
                "plan_sha256": campaign.plan_sha256,
                "counts": _counts(campaign.model_copy(update={"jobs": jobs})),
            }
        )
    if warnings:
        return {"campaigns": campaigns, "warnings": warnings}
    return {"campaigns": campaigns}


def campaign_path(campaign_dir: str) -> Path:
    """Return the resolved campaign dir. A symlink loop stays in the path so
    the first open in `controlling` reports `io_error` on every Python version.
    `Path.resolve` raises `RuntimeError` for a loop on Python 3.10 to 3.12."""
    return Path(os.path.realpath(campaign_dir))


_HELD = threading.local()


@contextlib.contextmanager
def controlling(directory: Path) -> Iterator[bool]:
    """Hold the controller lock of the campaign dir `directory` for the block, and
    yield whether this thread holds it: an exclusive flock(2) on the dir, which
    the kernel drops when the process ends, so one process drives a campaign dir
    at a time (docs/remote.md#campaigns). A dir that does not exist yet holds
    nothing and yields False, and a thread that holds the lock enters again, as
    follow does through status, fetch, and submit. Raises `UsageError` kind
    `context_conflict` at `--campaign` when another process or thread holds it,
    and `IoError` (kind `io_error`, exit 4) naming the dir for any other
    `OSError` of its open, as for a dir this user may not read."""
    held: set[Path] = _HELD.__dict__.setdefault("dirs", set())
    if directory in held:
        yield True
        return
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except (FileNotFoundError, NotADirectoryError):
        yield False
        return
    except OSError as err:
        raise IoError(f"cannot open {directory}: {err.strerror or err}") from err
    with closing_on_error(fd):
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            msg = (
                f"another prism remote command, such as a follow, drives "
                f"{directory}; let it end or stop it, then run this command again"
            )
            raise UsageError(
                ErrorKind.CONTEXT_CONFLICT,
                f"campaign dir {directory.name} is in use",
                details=[{"loc": "--campaign", "msg": msg}],
            ) from None
        held.add(directory)
        try:
            yield True
        finally:
            held.discard(directory)
    close_named(fd, directory)


def site_access(site: SiteProfile) -> tuple[Access, str]:
    """Return the access model and workdir of `site`, with a `~/` workdir expanded.
    Raises `UsageError` kind `validation` at `access` or `access.workdir` when
    either is not set, `EnvUnsupportedError` kind `missing_dependency` at
    `scheduler` when the site runs its jobs on this host through `local.sh` and
    this host lacks what that script needs (`_local_scheduler_gaps`), and what
    `workdir_path` raises. Every campaign command calls it before its first step,
    so a local campaign off Linux stops there and never as a failed submit."""
    access = site.access
    workdir = None if access is None else access.workdir_path()
    if access is None or workdir is None:
        loc = "access" if access is None else "access.workdir"
        raise _invalid(
            f"site {site.name} cannot run campaigns", loc, f"{loc} is not set"
        )
    local = site.scheduler == "local" and access.via == "local"
    if local and (gaps := _local_scheduler_gaps()):
        raise EnvUnsupportedError(
            ErrorKind.MISSING_DEPENDENCY,
            f"scheduler local runs jobs on this {sys.platform} host, which "
            f"{gaps}; run the campaign on a Linux host, or use a Slurm site",
            details=[{"loc": "scheduler", "msg": _LOCAL_NEEDS}],
        )
    return access, workdir


_LOCAL_NEEDS = "scheduler local needs Linux, a readable /proc, and setsid and flock"
_PROC_STAT = "/proc/self/stat"


def _local_scheduler_gaps() -> str:
    """Return what this host lacks to run `remote/scripts/local.sh`, which reads
    `/proc/<pid>/stat` and calls `setsid` and `flock` from util-linux, such as
    `is not Linux and lacks /proc, setsid, flock`, or `''` when it has them all,
    with the tools looked up on this process's PATH."""
    lacks = [] if os.access(_PROC_STAT, os.R_OK) else ["/proc"]
    lacks += [tool for tool in ("setsid", "flock") if shutil.which(tool) is None]
    parts = [] if sys.platform.startswith("linux") else ["is not Linux"]
    parts += [f"lacks {', '.join(lacks)}"] if lacks else []
    return " and ".join(parts)


def load_campaign(directory: Path) -> Campaign:
    """Return the campaign cached in `<directory>/campaign.json`. Raises `UsageError`
    kind `validation` at `--campaign` when there is none, and at `campaign` when it
    is not a `prism.campaign/v1` document, and `IoError` (kind `io_error`, exit 4)
    naming the file for any other `OSError` of its read, as for a file this user
    may not read."""
    campaign = _read_campaign(directory / "campaign.json")
    if campaign is None:
        msg = f"{directory / 'campaign.json'} does not exist"
        raise _invalid(f"no campaign at {directory}", "--campaign", msg)
    return campaign


def _read_campaign(path: Path) -> Campaign | None:
    """Return the campaign cached at `path`, with `site` and `plan` in its dir, or
    None when there is none. Raises `IoError` (kind `io_error`, exit 4) naming
    `path` for any other `OSError` of its read, as for a file this user may not
    read, and `UsageError` kind `validation` at `campaign` when it is not a
    `prism.campaign/v1` document, as when it is not UTF-8 text or names a key
    twice."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as err:
        raise IoError(f"cannot read {path}: {err.strerror or err}") from err
    try:
        campaign = load_model(Campaign, data)
    except ValueError:
        msg = f"{path} is not a prism.campaign/v1 document"
        raise _invalid("campaign.json is invalid", "campaign", msg) from None
    return _rebased(campaign, path.parent)


def _invalid(message: str, loc: str, msg: str) -> UsageError:
    return UsageError(ErrorKind.VALIDATION, message, details=[{"loc": loc, "msg": msg}])
