# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The campaign state machine: `reconcile` over the rows of docs/remote.md#states, the
docs/remote.md#next-action order of `next_action`, the queue parsers, and the atomic
`campaign.json` write. Then `remote submit`: the canary plan, the node-hour bound,
the canary target check, and submit's refusals and submits through
`access: {via: local}` with the fakeslurm `sbatch` on PATH."""

import builtins
import contextlib
import errno
import hashlib
import io
import json
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, get_args

import pytest
import yaml
from support.fakes import HeldClock
from support.ranks import HANG_S
from support.records import make_phase, make_record, ran_job
from support.signals import default_stops

import prism_bench
from prism_bench import cli
from prism_bench.clock import FakeClock
from prism_bench.errors import ErrorKind, IoError, ScenarioError, UsageError
from prism_bench.plan import evaluate
from prism_bench.plan.expand import expand, load_plan
from prism_bench.plan.model import JobSpec, QualificationPlan
from prism_bench.record import ErrorInfo, RunRecord, TargetInfo, publish_file
from prism_bench.remote import bundle as bundle_module
from prism_bench.remote import campaign as campaign_module
from prism_bench.remote import exec as remote_exec
from prism_bench.remote import follow as follow_module
from prism_bench.remote import policy as policy_module
from prism_bench.remote.bundle import RUNTIME_DISTS, deployed_digest
from prism_bench.remote.campaign import (
    RETRYABLE,
    Attempt,
    Campaign,
    CampaignDeploy,
    CampaignJob,
    Snapshot,
    State,
    _cancel_line,
    campaign_specs,
    canary_plan,
    check_canary_targets,
    hours_text,
    kept_record,
    load_campaign,
    next_action,
    node_hour_bound,
    read_record,
    reconcile,
    retry_submit,
    site_limit,
    suggested_cap,
    write_campaign,
)
from prism_bench.remote.exec import (
    Access,
    StepCut,
    StepResult,
    StepTimeout,
    Unreachable,
    int_line,
    read_script,
    run_step,
)
from prism_bench.remote.follow import Stop, decide
from prism_bench.remote.sched import QUEUE_PARSERS, QueueEntry
from prism_bench.sites.profile import (
    LocalAccess,
    Scheduler,
    SshAccess,
    load_site,
    parse_site,
)
from prism_bench.sites.render import nodes_for, write_expansion
from prism_bench.source import source_digest
from prism_bench.summary import AttemptRow
from prism_bench.survivorship import AttemptMarkers, attempt_rows, classify

JOB = "475554858914"
CANARY = "0a1b2c3d4e5f"
CAMPAIGN_DIR = "/work/prism-work/c1/campaigns/q1"
REMOTE = "/scratch/u/w/campaigns/q1"
NOW = 1_700_000_000
NONCE = "0123456789abcdef"

# The end-to-end cases that repeat a path a unit case already pins run in the
# integration step, which keeps the unit step's growth under 3 s.
_SLOW = pytest.mark.integration


def _campaign(*jobs: CampaignJob) -> Campaign:
    return Campaign(
        schema="prism.campaign/v1",
        name="q1",
        site=f"{CAMPAIGN_DIR}/site.yaml",
        plan=f"{CAMPAIGN_DIR}/plan.yaml",
        nonce=NONCE,
        plan_sha256="ab" * 32,
        remote_dir=REMOTE,
        deploy=CampaignDeploy(version="0.1.0", digest=None),
        max_job_minutes=70,
        kill_grace_s=30,
        mounts={"scratch": "/mnt/scratch"},
        cache_drop=None,
        jobs=list(jobs),
    )


def _job(job_id: str = JOB, **fields: Any) -> CampaignJob:
    return CampaignJob(job_id=job_id, job="read", role="plan", nodes=1, **fields)


SUBMITTED: dict[str, Any] = {"state": "submitted", "attempt": 1, "handle": "8812345"}
RUNNING: dict[str, Any] = {"state": "running", "attempt": 1, "handle": "8812345"}
HANDLE = Attempt(handle="8812345")
STARTED = Attempt(handle="8812345", started="8812345")


@pytest.mark.parametrize(
    ("start", "attempts", "queue", "want"),
    [
        pytest.param(
            SUBMITTED,
            {1: HANDLE},
            f"8812345 PENDING prism:{JOB}",
            ("submitted", "8812345", None, 1, None, None),
            id="pending",
        ),
        pytest.param(
            SUBMITTED,
            {1: STARTED},
            f"8812345 RUNNING prism:{JOB}",
            ("running", "8812345", None, 1, None, None),
            id="running",
        ),
        pytest.param(
            RUNNING,
            {1: Attempt(handle="8812345", exit_code=0)},
            "",
            ("succeeded", "8812345", None, 1, 0, None),
            id="exit-0",
        ),
        pytest.param(
            RUNNING,
            {1: Attempt(handle="8812345", exit_code=3)},
            f"8812345 COMPLETING prism:{JOB}",
            ("failed", "8812345", None, 1, 3, None),
            id="exit-3",
        ),
        pytest.param(
            RUNNING,
            {1: Attempt(handle="8812345", cancel=True)},
            "",
            ("cancelled", "8812345", None, 1, None, None),
            id="cancel",
        ),
        pytest.param(
            RUNNING,
            {1: Attempt(handle="8812345", cancel=True, exit_code=143)},
            f"8812345 COMPLETING prism:{JOB}",
            ("cancelled", "8812345", None, 1, 143, None),
            id="cancel-exit",
        ),
        pytest.param(
            RUNNING,
            {1: Attempt(handle="8812345", cancel=True)},
            f"8812345 RUNNING prism:{JOB}",
            ("running", "8812345", None, 1, None, None),
            id="cancel-still-queued",
        ),
        pytest.param(
            RUNNING,
            {1: Attempt(handle="8812345", cancel=True)},
            f"8812345 CANCELLED prism:{JOB}",
            ("cancelled", "8812345", None, 1, None, None),
            id="cancel-listed-terminal",
        ),
        pytest.param(
            {"state": "ambiguous", "attempt": 1},
            {1: Attempt(cancel=True)},
            f"8812345 PENDING prism:{JOB}",
            ("submitted", "8812345", None, 1, None, None),
            id="cancel-adoptable",
        ),
        pytest.param(
            {"state": "ambiguous", "attempt": 1},
            {1: Attempt(cancel=True)},
            f"8812344 PENDING prism:{JOB}\n8812345 PENDING prism:{JOB}",
            ("ambiguous", None, None, 1, None, None),
            id="cancel-unconfirmed-two-runs",
        ),
        pytest.param(
            RUNNING,
            {1: STARTED},
            "",
            ("running", "8812345", NOW, 1, None, None),
            id="absent-first",
        ),
        pytest.param(
            {**RUNNING, "absent_since": NOW - 30},
            {1: STARTED},
            "",
            ("running", "8812345", NOW - 30, 1, None, None),
            id="absent-30s",
        ),
        pytest.param(
            {**RUNNING, "absent_since": NOW - 60},
            {1: STARTED},
            "",
            ("lost", "8812345", NOW - 60, 1, None, None),
            id="absent-60s",
        ),
        pytest.param(
            {**RUNNING, "absent_since": NOW - 61},
            {1: STARTED},
            f"8812345 NODE_FAIL prism:{JOB}",
            ("lost", "8812345", NOW - 61, 1, None, None),
            id="absent-61s",
        ),
        pytest.param(
            {**SUBMITTED, "absent_since": NOW - 60},
            {1: HANDLE},
            f"8812345 CANCELLED prism:{JOB}",
            ("lost", "8812345", NOW - 60, 1, None, None),
            id="cancelled-outside-prism",
        ),
        pytest.param(
            {**RUNNING, "absent_since": NOW - 61},
            {1: Attempt(handle="8812345", started="8812345", exit_code=0)},
            "",
            ("succeeded", "8812345", None, 1, 0, None),
            id="exit-after-absence",
        ),
        pytest.param(
            {**RUNNING, "absent_since": NOW - 30},
            {1: STARTED},
            f"8812345 RUNNING prism:{JOB}",
            ("running", "8812345", None, 1, None, None),
            id="reappears",
        ),
        pytest.param(
            {},
            {1: Attempt()},
            f"8812300 PENDING other\n8812345 PENDING prism:{JOB}",
            ("submitted", "8812345", None, 1, None, None),
            id="claim-adopt",
        ),
        pytest.param(
            {"state": "submitted", "attempt": 1},
            {1: Attempt(started="8812345")},
            "",
            ("running", "8812345", None, 1, None, None),
            id="claim-started",
        ),
        pytest.param(
            {"state": "submitted", "attempt": 1},
            {1: Attempt()},
            "8812300 PENDING other",
            ("ambiguous", None, None, 1, None, None),
            id="claim-ambiguous",
        ),
        pytest.param(
            {"state": "submitted"},
            {},
            "",
            ("planned", None, None, 0, None, None),
            id="no-attempt",
        ),
        pytest.param(
            RUNNING,
            {},
            f"8812345 RUNNING prism:{JOB}",
            ("running", "8812345", None, 1, None, None),
            id="no-attempt-queued",
        ),
        pytest.param(
            {"state": "submitted", "attempt": 1},
            {},
            f"8812399 PENDING prism:{JOB}",
            ("submitted", "8812399", None, 1, None, None),
            id="no-attempt-tagged",
        ),
        pytest.param(
            {"state": "submitted", "attempt": 1},
            {},
            f"8812398 PENDING prism:{JOB}\n8812399 PENDING prism:{JOB}",
            ("ambiguous", None, None, 1, None, None),
            id="no-attempt-two-runs",
        ),
        pytest.param(
            RUNNING,
            {},
            f"8812345 COMPLETED prism:{JOB}",
            ("planned", "8812345", None, 1, None, None),
            id="no-attempt-finished",
        ),
        pytest.param(
            {},
            {},
            f"8812399 PENDING prism:{JOB}",
            ("ambiguous", None, None, 0, None, None),
            id="no-attempt-rebuilt-queued",
        ),
        pytest.param(
            {"state": "failed", "attempt": 2, "handle": "8812346", "exit_code": 3},
            {1: Attempt(handle="8812345", exit_code=0)},
            "",
            ("ambiguous", "8812346", None, 2, 3, None),
            id="newest-gone",
        ),
        pytest.param(
            {"state": "submitted", "attempt": 2, "handle": "8812346"},
            {1: Attempt(handle="8812345", exit_code=3)},
            f"8812346 RUNNING prism:{JOB}",
            ("running", "8812346", None, 2, None, None),
            id="newest-gone-queued",
        ),
        pytest.param(
            {"state": "ambiguous", "attempt": 2},
            {1: STARTED},
            f"8812345 RUNNING prism:{JOB}\n8812399 PENDING prism:{JOB}",
            ("submitted", "8812399", None, 2, None, None),
            id="newest-gone-tagged",
        ),
        pytest.param(
            {"state": "submitted", "attempt": 2},
            {1: Attempt(exit_code=3), 2: Attempt()},
            f"8812344 FAILED prism:{JOB}\n8812345 PENDING prism:{JOB}",
            ("submitted", "8812345", None, 2, None, None),
            id="adopt-skips-terminal",
        ),
        pytest.param(
            {"state": "submitted", "attempt": 2},
            {1: Attempt(started="8812344"), 2: Attempt()},
            f"8812344 RUNNING prism:{JOB}\n8812345 PENDING prism:{JOB}",
            ("submitted", "8812345", None, 2, None, None),
            id="adopt-skips-older-started",
        ),
        pytest.param(
            {"state": "submitted", "attempt": 1},
            {1: Attempt()},
            f"8812344 PENDING prism:{JOB}\n8812345 PENDING prism:{JOB}",
            ("ambiguous", None, None, 1, None, None),
            id="adopt-two-runs",
        ),
        pytest.param(
            {"state": "failed", "attempt": 1, "handle": "8812344", "exit_code": 3},
            {1: Attempt(handle="8812344", exit_code=3), 2: Attempt()},
            f"8812344 FAILED prism:{JOB}\n8812345 RUNNING prism:{JOB}",
            ("running", "8812345", None, 2, None, None),
            id="newest-attempt",
        ),
        pytest.param(
            {**RUNNING, "state": "lost", "absent_since": NOW - 100},
            {1: STARTED, 2: Attempt(handle="8812346")},
            "",
            ("submitted", "8812346", NOW, 2, None, None),
            id="retry-absent",
        ),
        pytest.param(
            {"state": "submitted", "attempt": 1},
            {1: Attempt(handle="8812345;c2")},
            f"8812345 RUNNING prism:{JOB}",
            ("running", "8812345", None, 1, None, "c2"),
            id="multi-cluster",
        ),
        pytest.param(
            RUNNING,
            {1: STARTED},
            f"8812345 SPECIAL_EXIT prism:{JOB}",
            ("ambiguous", "8812345", None, 1, None, None),
            id="unknown-state",
        ),
    ],
)
def test_reconcile(
    start: dict[str, Any],
    attempts: dict[int, Attempt],
    queue: str,
    want: tuple[str, str | None, int | None, int, int | None, str | None],
) -> None:
    snapshot = Snapshot(NOW, QUEUE_PARSERS["slurm"](queue), {JOB: attempts})
    got = reconcile(_campaign(_job(**start)), snapshot)
    (job,) = got.jobs
    got_job = (job.state, job.handle, job.absent_since, job.attempt, job.exit_code)
    assert (*got_job, got.cluster) == want


@pytest.mark.parametrize(
    ("start", "queue", "runs"),
    [
        pytest.param(
            {"state": "submitted", "attempt": 1},
            f"8812398 PENDING prism:{JOB}\n8812399 PENDING prism:{JOB}",
            ["8812398", "8812399"],
            id="two-runs",
        ),
        pytest.param(
            {}, f"8812399 PENDING prism:{JOB}", ["8812399"], id="rebuilt-queued"
        ),
    ],
)
def test_ambiguous_job_without_an_attempt_dir_lists_its_live_runs(
    start: dict[str, Any], queue: str, runs: list[str]
) -> None:
    """With no attempt dir, two live runs tagged with the job id, or one of a job
    at attempt 0, leave the job `ambiguous` with no handle and those runs in
    `other_runs`, so a submit with `--retry ambiguous` does not select it."""
    snapshot = Snapshot(NOW, QUEUE_PARSERS["slurm"](queue), {JOB: {}})
    (job,) = reconcile(_campaign(_job(**start)), snapshot).jobs
    picked = campaign_module._selected(job, (), ("ambiguous",))
    assert (job.state, job.handle, job.other_runs, picked) == (
        "ambiguous",
        None,
        runs,
        False,
    )


@pytest.mark.parametrize(
    ("start", "status", "named_by", "ranks", "path", "state"),
    [
        ("failed", "ok", 2, 1, "/mnt/fixture", "succeeded"),
        ("failed", "failed", 2, 1, "/mnt/fixture", "failed"),
        ("failed", "ok", 1, 1, "/mnt/fixture", "failed"),
        ("lost", "ok", 2, 1, "/mnt/fixture", "succeeded"),
        ("lost", "ok", 1, 1, "/mnt/fixture", "lost"),
        ("cancelled", "ok", 2, 1, "/mnt/fixture", "cancelled"),
        ("failed", "ok", 2, 2, "/mnt/fixture", "failed"),
        ("failed", "ok", 2, 1, "/mnt/other", "failed"),
    ],
    ids=[
        "ok-record",
        "failed-record",
        "other-attempt",
        "lost-ok-record",
        "lost-other-attempt",
        "not-failed-or-lost",
        "ok-record-of-other-work",
        "ok-record-of-other-target",
    ],
)
def test_kept_record_counts_a_run_killed_after_its_record(
    tmp_path: Path,
    start: Literal["failed", "lost", "cancelled"],
    status: Literal["ok", "failed"],
    named_by: int,
    ranks: int,
    path: str,
    state: str,
) -> None:
    """Only a `failed` or `lost` job whose newest attempt's log tail names an `ok`
    record of the job turns `succeeded`, and only when the record ran the job's
    work on its target: a record of 2 ranks of a 1-rank job, or one at
    `/mnt/other` of a job on `/mnt/fixture`, leaves it `failed`."""
    job = _job(state=start, attempt=2, exit_code=143)
    spec = JobSpec(
        job_id=JOB,
        scenario="selftest.sleep",
        params={"ops": 10},
        target="/mnt/fixture",
        ranks=1,
        repeat_index=0,
    )
    phase = make_phase([(0, 10**9, 0, 10)], name="sleep")
    record = ran_job(make_record(phase, status=status), spec)
    record = record.model_copy(
        update={
            "ranks": record.ranks.model_copy(update={"world_size": ranks}),
            "target": record.target.model_copy(update={"path_template": path}),
        }
    )
    (tmp_path / "records").mkdir()
    (tmp_path / "records" / f"{record.run_id}.json").write_text(
        record.model_dump_json()
    )
    for n in (1, 2):
        (tmp_path / "jobs" / JOB / "attempts" / str(n)).mkdir(parents=True)
    tail = tmp_path / "jobs" / JOB / "attempts" / str(named_by) / "log.tail"
    tail.write_text(f"/w/records/{record.run_id}.json\nsleep  10 ops\n")
    assert kept_record(job, tmp_path, {JOB: spec}.__getitem__).state == state


def test_reconcile_keeps_cluster() -> None:
    campaign = _campaign(_job(**SUBMITTED)).model_copy(update={"cluster": "c2"})
    snapshot = Snapshot(NOW, [], {JOB: {1: Attempt(handle="8812345;c3")}})
    assert reconcile(campaign, snapshot).cluster == "c2"


def _canary(**fields: Any) -> CampaignJob:
    return CampaignJob(
        job_id=CANARY, job="canary", role="canary", **{"nodes": 1, **fields}
    )


DONE = {"state": "succeeded", "attempt": 1, "log_tail": f"{CAMPAIGN_DIR}/logs/x.1.tail"}
TAIL = f"{CAMPAIGN_DIR}/logs/{JOB}.1.tail"
SUBMIT = [
    "prism",
    "remote",
    "submit",
    "--site",
    f"{CAMPAIGN_DIR}/site.yaml",
    "--plan",
    f"{CAMPAIGN_DIR}/plan.yaml",
    "--campaign",
    CAMPAIGN_DIR,
    "--max-node-hours",
]
STATUS = ["prism", "remote", "status", "--campaign", CAMPAIGN_DIR, "--wait-s"]
FETCH = ["prism", "remote", "fetch", "--campaign", CAMPAIGN_DIR, "--json"]
LOST_WHY = (
    f"canary {CANARY} left the queue with no exit_code; if "
    f"{REMOTE}/canary/jobs/{CANARY}/attempts/2/started is missing, compute nodes "
    "may not see the workdir /scratch/u/w"
)


@pytest.mark.parametrize(
    ("canary", "plans", "kwargs", "argv", "why"),
    [
        pytest.param(
            DONE,
            [{}, {}],
            {"bundle_ready": False},
            [
                "prism",
                "remote",
                "deploy",
                "--site",
                f"{CAMPAIGN_DIR}/site.yaml",
                "--json",
            ],
            "missing or stale",
            id="deploy-missing",
        ),
        pytest.param(
            {"nodes": 2},
            [{}, {}],
            {},
            [*SUBMIT, "4.94", "--json"],
            "canary planned; the bound is 4.7 node-hours, so confirm the limit of 4.94",
            id="canary-planned",
        ),
        pytest.param(
            {"state": "running", "attempt": 1},
            [{}, {}],
            {},
            [*STATUS, "540", "--json"],
            "canary in flight",
            id="canary-running",
        ),
        pytest.param(
            {"state": "succeeded", "attempt": 1},
            [{}, {}],
            {},
            FETCH,
            "canary finished",
            id="canary-unfetched",
        ),
        pytest.param(
            {"state": "failed", "attempt": 1},
            [{}, {}],
            {},
            FETCH,
            "canary finished",
            id="canary-failed-unfetched",
        ),
        pytest.param(
            {"state": "failed", "attempt": 1, "log_tail": TAIL},
            [{}, {}],
            {},
            None,
            f"1 job failed; log tail at {TAIL}; retry with --retry failed",
            id="canary-failed",
        ),
        pytest.param(
            {"state": "lost", "attempt": 2},
            [{}, {}],
            {},
            None,
            f"1 job lost; {LOST_WHY}; retry with --retry lost",
            id="canary-lost",
        ),
        pytest.param(
            {"state": "lost", "attempt": 2, "log_tail": TAIL},
            [{}, {}],
            {},
            None,
            f"1 job lost; canary {CANARY} left the queue with no exit_code; log tail"
            f" at {TAIL}; retry with --retry lost",
            id="canary-lost-tailed",
        ),
        pytest.param(
            DONE,
            [{}, {}],
            {},
            [*SUBMIT, "3.71", "--json"],
            "2 jobs planned; the bound is 3.53 node-hours, so confirm the limit of 3.71",
            id="plan-planned",
        ),
        pytest.param(
            DONE,
            [DONE, {}],
            {},
            [*SUBMIT, "3.71", "--json"],
            "1 job planned; the bound is 3.53 node-hours, so confirm the limit of 3.71",
            id="plan-planned-after-a-run",
        ),
        pytest.param(
            DONE,
            [{"state": "running", "attempt": 1}, {"state": "submitted", "attempt": 1}],
            {"wait_s": 25},
            [*STATUS, "25", "--json"],
            "2 jobs in flight",
            id="running",
        ),
        pytest.param(
            DONE,
            [{"state": "succeeded", "attempt": 1}, {"state": "failed", "attempt": 1}],
            {},
            FETCH,
            "2 jobs finished",
            id="unfetched",
        ),
        pytest.param(
            DONE,
            [{"state": "failed", "attempt": 1, "log_tail": TAIL}, DONE],
            {},
            None,
            f"1 job failed; log tail at {TAIL}; retry with --retry failed",
            id="failed",
        ),
        pytest.param(
            DONE,
            [{"state": "cancelled", "attempt": 1}, DONE],
            {},
            None,
            "1 job cancelled",
            id="cancelled",
        ),
        pytest.param(
            DONE,
            [DONE, DONE],
            {},
            ["prism", "report", "--campaign", CAMPAIGN_DIR, "--json"],
            "every job succeeded",
            id="done",
        ),
    ],
)
def test_next_action(
    canary: dict[str, Any],
    plans: list[dict[str, Any]],
    kwargs: dict[str, Any],
    argv: list[str] | None,
    why: str,
) -> None:
    first, second = plans
    campaign = _campaign(_canary(**canary), _job(**first), _job("1" * 12, **second))
    got = next_action(
        campaign, **{"wait_s": 540, "bundle_ready": True, "allowed": None, **kwargs}
    )
    assert (got["argv"], got["ask_user"]) == (argv, argv is None)
    assert why in got["why"]


@pytest.mark.parametrize(
    ("side_files", "markers", "unresolved", "files"),
    [
        pytest.param(1, 0, [], "1 file", id="side-files"),
        pytest.param(0, 2, [], "2 files", id="markers"),
        pytest.param(1, 2, [], "3 files", id="both"),
        pytest.param(0, 2, [1], "2 files", id="beside-an-unanswered-claim"),
    ],
)
def test_next_action_fetches_deferred_members(
    side_files: int, markers: int, unresolved: list[int], files: str
) -> None:
    """A campaign whose jobs all succeeded and are fetched names a fetch before the
    report while the last fetch left records or side files, attempt markers, or
    both for a later fetch, and counts both kinds in its `why`. The fetch also
    comes before the question about an attempt in `unresolved`."""
    done: dict[str, Any] = DONE
    asked = _job("1" * 12, **{**done, "attempt": 2, "unresolved": unresolved})
    campaign = _campaign(_canary(**done), _job(**done), asked)
    campaign = campaign.model_copy(
        update={"deferred_side_files": side_files, "deferred_markers": markers}
    )
    got = next_action(campaign, 540, bundle_ready=True, allowed=None)
    why = (
        f"{files} that the cluster holds did not fit in the last fetch, so fetch "
        "again before the report"
    )
    assert got == {"argv": FETCH, "ask_user": False, "why": why}


SPEND_UNKNOWN = (
    "submit refuses this campaign: status rebuilt it from a campaign.json that an "
    "earlier PRISM uploaded without job attempts, so the bound cannot count what "
    "they spent; submit once from the campaign dir that wrote it, then rebuild into "
    "a new dir, or start a new campaign"
)


@pytest.mark.parametrize(
    ("canary", "why"),
    [
        ({}, f"canary planned; {SPEND_UNKNOWN}"),
        (
            {"state": "failed", "attempt": 1, "log_tail": TAIL},
            f"1 job failed; log tail at {TAIL}; {SPEND_UNKNOWN}",
        ),
    ],
    ids=["planned", "failed"],
)
def test_next_action_spend_unknown(canary: dict[str, Any], why: str) -> None:
    """A campaign rebuilt from a copy that names no attempts gets a question to the
    user with submit's refusal, not a submit argv or a retry flag that submit
    would refuse."""
    campaign = _campaign(_canary(**canary), _job())
    campaign = campaign.model_copy(update={"spend_unknown": True})
    got = next_action(campaign, 540, bundle_ready=True, allowed=None)
    assert got == {"argv": None, "ask_user": True, "why": why}


def test_next_action_exact_bound() -> None:
    """A bound with two decimals stays exact, and the buffer goes on top of it:
    two 1-node runs of 16 minutes and a 30 s kill grace give 1980 node-seconds,
    0.55 node-hours, and 5% more is 0.5775, rounded up to 0.58, not 0.59."""
    campaign = _campaign(_canary(), _job()).model_copy(update={"max_job_minutes": 16})
    got = next_action(campaign, 540, bundle_ready=True, allowed=None)
    assert got["argv"] == [*SUBMIT, "0.58", "--json"]
    assert "the bound is 0.55 node-hours" in got["why"]


@pytest.mark.parametrize(
    ("jobs", "want"),
    [
        (
            [
                {"state": "planned"},
                {"state": "failed"},
                {"state": "submitted"},
                {"state": "running"},
                {"state": "succeeded"},
            ],
            "1 of 5 jobs done, 1 running, 1 pending, 1 failed, 1 planned.",
        ),
        (
            [
                {"state": "succeeded", "other_runs": ["1005"]},
                {"state": "failed", "other_runs": ["1006", "1007"]},
            ],
            "1 of 2 jobs done, 1 failed, 3 other runs queued.",
        ),
    ],
    ids=["states", "other-runs"],
)
def test_summary(jobs: list[dict[str, Any]], want: str) -> None:
    """The summary counts done jobs first, then the other states, running before
    pending, each only when some job holds it, then the queued runs that
    `other_runs` lists, which a done job may still have."""
    campaign = _campaign(*(_job(str(i), **job) for i, job in enumerate(jobs)))
    assert campaign_module._summary(campaign) == want


@pytest.mark.parametrize(
    ("state", "runs", "why"),
    [
        (
            "succeeded",
            ["1005"],
            (
                f"1 job in flight; job {JOB} ended, but its run 1005 is still queued;"
                f" prism remote cancel --campaign {CAMPAIGN_DIR} --only {JOB} cancels"
                " it if the queue lists it with the job's tag, and skips it otherwise"
            ),
        ),
        (
            "failed",
            ["1005", "1006"],
            (
                f"1 job in flight; job {JOB} ended, but its runs 1005, 1006 are still"
                f" queued; prism remote cancel --campaign {CAMPAIGN_DIR} --only {JOB}"
                " cancels each of them that the queue lists with the job's tag, and"
                " skips the others"
            ),
        ),
        (
            "cancelled",
            ["1005"],
            (
                f"1 job in flight; job {JOB} ended, but its run 1005 is still queued;"
                f" prism remote cancel --campaign {CAMPAIGN_DIR} --only {JOB} cancels"
                " it if the queue lists it with the job's tag, and skips it otherwise"
            ),
        ),
        ("running", ["1005"], "1 job in flight"),
        ("lost", ["1005"], "1 job in flight"),
    ],
    ids=["succeeded", "failed", "cancelled", "running", "lost"],
)
def test_next_action_names_the_queued_runs_of_an_ended_job(
    state: State, runs: list[str], why: str
) -> None:
    """A succeeded, failed, or cancelled job while `other_runs` lists queued runs
    keeps `next` on status, and `why` names those runs with the cancel that stops
    each of them that the queue lists with the job's tag and skips the others. A
    running or lost job's runs get no cancel there, because cancel selects that
    job too and would also mark its newest attempt."""
    done: dict[str, Any] = DONE
    job = _job(state=state, attempt=2, handle="1004", log_tail=TAIL, other_runs=runs)
    campaign = _campaign(_canary(**done), job, _job("1" * 12, **done))
    got = next_action(campaign, 540, bundle_ready=True, allowed=None)
    assert got == {"argv": [*STATUS, "540", "--json"], "ask_user": False, "why": why}


def test_next_action_waits_for_an_unanswered_submit() -> None:
    """An older attempt in `submitting` keeps a done job in flight, with `why`
    naming it, and one in `unresolved` makes `next` ask the user, with the status
    that reads it again, in place of the report. The summary counts both. A
    canary's attempt in `unresolved` holds back the report the same way, and not
    the submit of a planned plan job."""
    done: dict[str, Any] = DONE
    waiting = _job(state="succeeded", attempt=2, log_tail=TAIL, submitting=[1])
    asked = waiting.model_copy(update={"submitting": [], "unresolved": [1]})
    got = [
        next_action(
            _campaign(_canary(**done), job), 540, bundle_ready=True, allowed=None
        )
        for job in (waiting, asked)
    ]
    canary = _canary(**{**done, "attempt": 2, "unresolved": [1]})
    held = [
        next_action(_campaign(canary, job), 540, bundle_ready=True, allowed=None)
        for job in (_job(), _job(**done))
    ]
    assert held == [
        {
            "argv": [*SUBMIT, "3.71", "--json"],
            "ask_user": False,
            "why": "1 job planned; the bound is 3.53 node-hours, so confirm the"
            " limit of 3.71 with the user before you submit",
        },
        {
            "argv": [*STATUS, "540", "--json"],
            "ask_user": True,
            "why": f"job {CANARY} attempt 1 has no answer from the scheduler, and"
            " status finds no submit step running that claimed it, so whether it"
            " runs is unknown",
        },
    ]
    summary = campaign_module._summary(_campaign(_canary(**done), waiting))
    assert (got, summary) == (
        [
            {
                "argv": [*STATUS, "540", "--json"],
                "ask_user": False,
                "why": f"1 job in flight; job {JOB} attempt 1 waits for the scheduler"
                " to answer the submit step that claimed it",
            },
            {
                "argv": [*STATUS, "540", "--json"],
                "ask_user": True,
                "why": f"job {JOB} attempt 1 has no answer from the scheduler, and"
                " status finds no submit step running that claimed it, so whether"
                " it runs is unknown",
            },
        ],
        "2 of 2 jobs done, 1 unanswered submit.",
    )


def test_next_action_names_a_refusal_whose_marker_is_gone() -> None:
    """An older attempt that `refused` and `unresolved` both list makes `next`
    ask the user, with the status that reads it again, and `why` and the
    summary say that its `refused` marker is gone, not that the scheduler never
    answered."""
    done: dict[str, Any] = DONE
    job = _job(state="succeeded", attempt=2, log_tail=TAIL, refused=[1])
    job = job.model_copy(update={"unresolved": [1]})
    campaign = _campaign(_canary(**done), job)
    got = next_action(campaign, 540, bundle_ready=True, allowed=None)
    assert (got, campaign_module._summary(campaign)) == (
        {
            "argv": [*STATUS, "540", "--json"],
            "ask_user": True,
            "why": f"job {JOB} attempt 1 no longer has the `refused` marker of its"
            " failed scheduler call, and a failed call may still have queued a run,"
            " so whether it ran is unknown",
        },
        "2 of 2 jobs done, 1 refused submit whose marker is gone.",
    )


def test_parse_slurm_queue() -> None:
    text = (
        f"8812345 PENDING prism:{JOB}\n\n8812346 RUNNING\n8812347\n"
        "CLUSTER: c2\n8812348 COMPLETED prism-x:y\n8812349 SPECIAL_EXIT prism:a b\n"
    )
    assert QUEUE_PARSERS["slurm"](text) == [
        QueueEntry("8812345", "pending", JOB),
        QueueEntry("8812346", "active", None),
        QueueEntry("8812347", "unknown", None),
        QueueEntry("CLUSTER:", "unknown", None),
        QueueEntry("8812348", "terminal", None),
        QueueEntry("8812349", "unknown", "a b"),
    ]


def test_parse_local_queue() -> None:
    text = (
        "123-456 PENDING prism:475554858914\n124-457 RUNNING prism:475554858915\n"
        "125-458 DONE prism:x\n126-459\n127-460 RUNNING foreign\n\n"
    )
    assert QUEUE_PARSERS["local"](text) == [
        QueueEntry("123-456", "pending", "475554858914"),
        QueueEntry("124-457", "active", "475554858915"),
        QueueEntry("125-458", "unknown", "x"),
        QueueEntry("126-459", "unknown", None),
        QueueEntry("127-460", "active", None),
    ]


def test_scheduler_table_covers_every_kind() -> None:
    """A new `Scheduler` value fails here until it adds its queue parser row."""
    assert set(QUEUE_PARSERS) == set(get_args(Scheduler)) == {"local", "slurm"}


def test_write_campaign(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "campaign.json"
    first = _campaign(_canary())
    write_campaign(first, path)
    assert Campaign.model_validate_json(path.read_text()) == first

    def crash(src: str, dst: str) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(IoError) as info:
        write_campaign(_campaign(_canary(state="running")), path)
    assert str(info.value) == f"cannot write {path}: No space left on device"
    assert Campaign.model_validate_json(path.read_text()) == first
    assert os.listdir(tmp_path) == ["campaign.json"]


def test_a_campaign_write_that_releases_no_job_warns_of_a_skipped_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`write_campaign`, the write of status, fetch, cancel, and the record of a
    submit step, renames the new document into place when the open of its dir
    for the fsync raises `PermissionError`, and prints the warning that
    `write_record` prints in place of that fsync, since it releases no job."""
    path = tmp_path / "campaign.json"
    campaign = _campaign(_canary())
    _fail_dir_sync(monkeypatch, tmp_path, "open")
    write_campaign(campaign, path)
    words = f"cannot fsync {tmp_path}: Permission denied, so {path} may not survive"
    assert (
        Campaign.model_validate_json(path.read_text()),
        capsys.readouterr().err,
    ) == (campaign, f"prism: warning: {words} a crash\n")


def _plan(*jobs: dict[str, Any]) -> QualificationPlan:
    return QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "q1",
            "intent": "test",
            "targets": {"scratch": "/mnt/scratch", "other": "/mnt/other"},
            "jobs": list(jobs),
        }
    )


SLEEP = {"name": "s", "scenario": "selftest.sleep", "target": "scratch"}
TOLERANT = {"tolerance_ns": 1_000_000_000}
"""The `tolerance_ns` of every canary, which a plan job needs to share its id."""
SITE = parse_site(
    {
        "schema": "prism.site/v1",
        "name": "c1",
        "scheduler": "slurm",
        "mounts": {"scratch": "/mnt/scratch"},
        "launch": {"command": "srun {prism}", "ranks_per_node": 8},
    }
)


@pytest.mark.parametrize(
    ("jobs", "want", "require"),
    [
        pytest.param(
            [{**SLEEP, "matrix": {"ranks": [1, 8]}}],
            [("selftest.sleep", 1, 1, "scratch")],
            None,
            id="one-node",
        ),
        pytest.param(
            [{**SLEEP, "matrix": {"ranks": [1, 8, 16]}}],
            [("selftest.sleep", 1, 1, "scratch"), ("selftest.sleep", 16, 2, "scratch")],
            None,
            id="two-node",
        ),
        pytest.param(
            [{**SLEEP, "matrix": {"ranks": [8, 16]}}],
            [("selftest.sleep", 8, 1, "scratch"), ("selftest.sleep", 16, 2, "scratch")],
            None,
            id="full-node",
        ),
        pytest.param(
            [{**SLEEP, "ranks": 16}],
            [("selftest.sleep", 16, 2, "scratch")],
            None,
            id="all-wide",
        ),
        pytest.param(
            [
                {
                    **SLEEP,
                    "ranks": 2,
                    "params": {"duration_s": 1},
                    "neighbor": {
                        "scenario": "selftest.sleep",
                        "target": "other",
                        "ranks": 1,
                    },
                }
            ],
            [("selftest.sleep", 2, 1, "scratch"), ("selftest.sleep", 2, 1, "other")],
            None,
            id="neighbor-target",
        ),
        pytest.param(
            [
                {
                    **SLEEP,
                    "ranks": 2,
                    "params": {"duration_s": 1},
                    "neighbor": {
                        "scenario": "selftest.sleep",
                        "target": ["scratch", "other"],
                        "ranks": 1,
                    },
                }
            ],
            [
                ("selftest.sleep", 2, 1, "scratch"),
                ("selftest.sleep", 2, 1, ["scratch", "other"]),
            ],
            None,
            id="neighbor-target-list",
        ),
        pytest.param(
            [{**SLEEP, "scenario": "checkpoint.torch_save", "ranks": 1}],
            [("selftest.sleep", 1, 1, "scratch")],
            ["gpu", "torch"],
            id="checkpoint-gpu",
        ),
        pytest.param(
            [
                {
                    **SLEEP,
                    "scenario": "checkpoint.dcp_save",
                    "ranks": 1,
                    "params": {"device": "cpu"},
                }
            ],
            [("selftest.sleep", 1, 1, "scratch")],
            ["numpy", "torch"],
            id="dcp-cpu",
        ),
        pytest.param(
            [
                {
                    **SLEEP,
                    "scenario": "metadata.list",
                    "ranks": 1,
                    "params": {"api": "fsspec"},
                }
            ],
            [("selftest.sleep", 1, 1, "scratch")],
            ["fsspec"],
            id="fsspec-api",
        ),
        pytest.param(
            [
                {
                    **SLEEP,
                    "ranks": 2,
                    "params": {"duration_s": 1},
                    "neighbor": {
                        "scenario": "metadata.list",
                        "params": {"api": "fsspec"},
                        "ranks": 1,
                    },
                }
            ],
            [("selftest.sleep", 2, 1, "scratch")],
            ["fsspec"],
            id="neighbor-fsspec-api",
        ),
    ],
)
def test_canary_plan(
    jobs: list[dict[str, Any]],
    want: list[tuple[str, int, int, str | list[str]]],
    require: list[str] | None,
) -> None:
    """One canary per target of a job or its neighbor at the plan's smallest rank
    count, a neighbor's target list as one canary's, one more at two nodes when a
    plan job spans nodes and no canary does, and the union of the requirements of
    each job and neighbor plus gpu for a cuda checkpoint and fsspec for
    api=fsspec."""
    canary = canary_plan(_plan(*jobs), SITE)
    got = [
        (j.spec.scenario, j.spec.ranks, nodes_for(j.spec.ranks, 8)[0], j.target)
        for j in expand(canary, SITE)
    ]
    assert got == want
    assert canary.jobs[0].params.get("require") == require


@pytest.mark.parametrize(
    "target",
    [[], ["other"], ["other", "other"]],
    ids=["empty", "one-path", "repeated-path"],
)
def test_canary_plan_refuses_a_neighbor_list_at_its_plan_job(
    target: list[str],
) -> None:
    """A neighbor target list without two distinct paths, which a canary would run
    as a victim's, fails the plan at the job that holds it, so `canary_plan`
    reports the user's job and never a canary job that the user did not write."""
    plan = _plan(
        {
            **SLEEP,
            "ranks": 2,
            "params": {"duration_s": 1},
            "neighbor": {"scenario": "selftest.sleep", "target": target, "ranks": 1},
        }
    )
    with pytest.raises(UsageError) as raised:
        canary_plan(plan, SITE)
    assert (raised.value.message, raised.value.details) == (
        "plan has 1 error",
        [
            {
                "loc": "jobs[0].neighbor",
                "msg": "a neighbor target list needs two distinct paths",
            }
        ],
    )


@_SLOW
def test_canary_ids_ignore_hash_seed() -> None:
    """The laptop and the login node give a checkpoint plan's canary, which requires
    gpu and torch, one job id under any PYTHONHASHSEED."""
    code = (
        "import sys\n"
        "from prism_bench.plan.expand import expand, load_plan\n"
        "from prism_bench.remote.campaign import canary_plan\n"
        "from prism_bench.sites.profile import load_site\n"
        "site = load_site(sys.argv[2])\n"
        "print(expand(canary_plan(load_plan(sys.argv[1]), site), site)[0].spec.job_id)"
    )
    paths = [ROOT / "examples/plans/torch-save-rank0.yaml", ROOT / "sites/slurm.yaml"]
    ids = [
        subprocess.run(
            [sys.executable, "-c", code, *paths],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("0", "1")
    ]
    assert ids == ["97bab6cf629e\n", "97bab6cf629e\n"]


@pytest.mark.parametrize(
    ("ops", "want"),
    [
        pytest.param([3], [("e4ffe6018c13", {"ops": 10, **TOLERANT})], id="free"),
        pytest.param(
            [10], [("06b4afbc82ae", {"ops": 11, **TOLERANT})], id="plan-job-is-canary"
        ),
        pytest.param(
            [10, 11], [("576274648f34", {"ops": 12, **TOLERANT})], id="two-taken"
        ),
    ],
)
def test_canary_ids_leave_plan_ids(
    ops: list[int], want: list[tuple[str, dict[str, Any]]]
) -> None:
    """A canary runs 10 ops, or the first count above 10 that gives it no plan
    job's id, because every remote step names a job by its id alone."""
    plan = _plan(
        *(
            {**SLEEP, "name": f"s{n}", "ranks": 1, "params": {"ops": n, **TOLERANT}}
            for n in ops
        )
    )
    canary = expand(canary_plan(plan, SITE), SITE)
    assert [(j.spec.job_id, j.spec.params) for j in canary] == want


def _target(fs_type: str, path_template: str = "/mnt/scratch") -> TargetInfo:
    return TargetInfo(
        path_template=path_template,
        path=path_template,
        fs_type=fs_type,
        block_size=4096,
        direct_io_supported=True,
        mount_source="src",
        mount_options={},
    )


CONFLICT = "; bind the path or fix the mount"


@pytest.mark.parametrize(
    ("target", "login", "want"),
    [
        pytest.param(_target("nfs"), "nfs host:/export", [], id="same"),
        pytest.param(
            _target("overlay"),
            "nfs host:/export",
            (
                "mounts.scratch",
                "ranks see overlay at /mnt/scratch, the login node sees nfs",
            ),
            id="rootfs-under-nfs",
        ),
        pytest.param(
            _target("ext4"),
            "xfs /dev/sdb",
            ["ranks see ext4 at /mnt/scratch, the login node sees xfs"],
            id="login-local",
        ),
        pytest.param(
            _target("nfs"),
            "- -",
            ["the login node cannot see /mnt/scratch, where ranks see nfs"],
            id="login-unseen",
        ),
        pytest.param(
            _target("nfs"),
            "? findmnt",
            [
                (
                    "the login node lacks findmnt, so prism did not compare "
                    "/mnt/scratch, where ranks see nfs"
                )
            ],
            id="login-without-findmnt",
        ),
        pytest.param(
            _target("ext4", "/raw"),
            "fuse.sshfs host:/export",
            ("target", "ranks see ext4 at /raw, the login node sees fuse.sshfs"),
            id="raw-path-fuse-host",
        ),
        pytest.param(
            _target("ext4"),
            "fuse.squashfuse /dev/loop0",
            ["ranks see ext4 at /mnt/scratch, the login node sees fuse.squashfuse"],
            id="fuse-local",
        ),
    ],
)
def test_canary_target(
    target: TargetInfo, login: str, want: list[str] | tuple[str, str]
) -> None:
    """A login node on another shared type than the ranks is a context_conflict at
    the target's mount, any other difference is a warning, and equal types pass."""
    if isinstance(want, list):
        assert check_canary_targets(SITE, [target], [login]) == want
        return
    with pytest.raises(UsageError) as err:
        check_canary_targets(SITE, [target], [login])
    assert err.value.kind.value == "context_conflict"
    assert err.value.details == [{"loc": want[0], "msg": want[1] + CONFLICT}]


def test_target_lines_without_findmnt(tmp_path: Path) -> None:
    """`targets.sh` on a login node without findmnt prints `? findmnt` for each
    path, which the check words as a missing tool."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    argv = [str(shutil.which("sh")), "-c", read_script("targets.sh"), "sh"]
    result = subprocess.run(
        [*argv, "/mnt/scratch", "/mnt/other"],
        env={"PATH": str(bin_dir)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode, result.stdout, result.stderr) == (
        0,
        "@@prism@@ begin\n? findmnt\n? findmnt\n@@prism@@ end 0\n",
        "",
    )


BOUND_JOBS = [
    CampaignJob(job_id="c", job="canary-1", role="canary", nodes=1),
    _job("p").model_copy(update={"nodes": 2}),
    _job("f", state="failed", attempt=1),
    _job("s", state="succeeded", attempt=2),
]


@pytest.mark.parametrize(
    ("grace", "only", "retry", "want"),
    [
        pytest.param(30, (), (), 3.05, id="planned"),
        pytest.param(30, (), ("failed",), 3.56, id="retry"),
        pytest.param(30, ("f",), ("failed",), 2.55, id="only"),
        pytest.param(0, (), (), 3.0, id="no-grace"),
        pytest.param(150, (), (), 3.25, id="long-grace"),
    ],
)
def test_node_hour_bound(
    grace: int, only: tuple[str], retry: tuple[str], want: float
) -> None:
    """At 30 minutes per node, every attempt already submitted, two of `s` and one
    of `f`, plus one run of the planned canary and of each selected plan job. Each
    run counts the kill grace too, the worst case of a run that ignores SIGTERM,
    as the `kill` case of `test_local_time_limit` shows. The sum is rounded up to
    0.01, so 7 * 1830 / 3600, 3.5583, is 3.56."""
    assert node_hour_bound(BOUND_JOBS, 30, grace, only, retry) == want


ROOT = Path(__file__).resolve().parents[2]
FAKESLURM = ROOT / "tests" / "support" / "fakeslurm"
REMOTE_SCRIPTS = ROOT / "src" / "prism_bench" / "remote" / "scripts"
PRISM = str(Path(sys.executable).with_name("prism"))
CANARY_ID = "e4ffe6018c13"
EARLIER_CANARY_ID = "4491da27c778"
PLAN_IDS = ["8ebd2d97e3e7", "b656a6a63d9d"]
QUICK_IDS = ["9ffc1a7d90a5", "b9ef5d090079"]
PLAN_SHA256 = "4342e7c61781f32fdb1d5e12ddd4b2e9c07f37180484b973f7e484b72bcc933b"
DIR = "prism-work/c1/campaigns/q1"
LOOP_PLAN = {
    "schema": "prism.plan/v1",
    "name": "loop",
    "intent": "two sleeps",
    "targets": {"scratch": None},
    "jobs": [
        {**SLEEP, "name": "a", "ranks": 1, "params": {"ops": 2}},
        {**SLEEP, "name": "b", "ranks": 1, "params": {"ops": 3}},
    ],
}


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run in `tmp_path` with fakeslurm first on PATH, held jobs, `site.yaml`, and
    `plan.yaml`, and return the fake's state dir. The conftest's
    `pytest_runtest_teardown` ends the jobs a test leaves."""
    state = tmp_path / "fake" / "state"
    state.mkdir(parents=True)
    (state / "hold").touch()
    monkeypatch.setenv("PATH", f"{FAKESLURM}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE", str(tmp_path / "fake"))
    monkeypatch.chdir(tmp_path)
    _write_site(tmp_path)
    Path("plan.yaml").write_text(yaml.safe_dump(LOOP_PLAN))
    return state


def _write_site(tmp_path: Path, file: str = "site.yaml", **fields: Any) -> None:
    site = {
        "schema": "prism.site/v1",
        "name": "c1",
        "scheduler": "slurm",
        "mounts": {"scratch": str(tmp_path / "scratch")},
        "launch": {"command": "{bin} launch --ranks {ranks} -- {prism}"},
        "install": {"bin": PRISM},
        "access": {"via": "local", "workdir": str(tmp_path / "w")},
        "limits": {"max_nodes": 4, "max_job_minutes": 30, "max_node_hours": 16},
        **fields,
    }
    Path(file).write_text(yaml.safe_dump(site))


def _submit(
    capsys: pytest.CaptureFixture[str],
    *args: str,
    hours: str = "10",
    site: str = "site.yaml",
    campaign: str = DIR,
) -> tuple[int, Any]:
    argv = ["remote", "submit", "--site", site, "--plan", "plan.yaml", *args]
    code = cli.main(
        [*argv, "--campaign", campaign, "--max-node-hours", hours, "--json"]
    )
    return code, json.loads(capsys.readouterr().out)


def _first_campaign(root: Path) -> Campaign:
    """Return the campaign the first submit of `plan.yaml` in `root` leaves: the
    canary claimed and submitted as attempt 1 with handle 1001, and the plan jobs
    planned with an empty `submitted` list."""
    canary = CampaignJob(
        job_id=CANARY_ID,
        job="canary-1",
        role="canary",
        nodes=1,
        state="submitted",
        attempt=1,
        handle="1001",
        submitted=[1],
        claimed=[1],
    )
    plan = [
        CampaignJob(job_id=job_id, job=job, role="plan", nodes=1, submitted=[])
        for job_id, job in zip(PLAN_IDS, ("a", "b"), strict=True)
    ]
    return Campaign(
        schema="prism.campaign/v1",
        name="q1",
        site=str(root / DIR / "site.yaml"),
        plan=str(root / DIR / "plan.yaml"),
        nonce=NONCE,
        plan_sha256=PLAN_SHA256,
        remote_dir=str(root / "w" / "campaigns" / "q1"),
        deploy=CampaignDeploy(version=prism_bench.__version__, digest=None),
        max_job_minutes=30,
        kill_grace_s=30,
        mounts={"scratch": str(root / "scratch")},
        cache_drop=None,
        jobs=[canary, *plan],
    )


def _exited(root: Path, job_dir: str, attempt: int, code: int) -> None:
    """Write `exit_code` `code` in attempt `attempt` of the job at `job_dir`, such
    as `canary/jobs/<job_id>`, in the campaign dir on the cluster."""
    attempt_dir = root / "w" / "campaigns" / "q1" / job_dir / "attempts" / str(attempt)
    attempt_dir.mkdir(parents=True, exist_ok=True)
    (attempt_dir / "exit_code").write_text(f"{code}\n")


def _seed_campaign(root: Path) -> Path:
    """Write `_first_campaign` as the local campaign.json, with its copies of the
    site and plan, and return its path. A case that starts from it skips the first
    submit, because every submit stages the plan again."""
    path = root / DIR / "campaign.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_campaign(_first_campaign(root), path)
    for name in ("site.yaml", "plan.yaml"):
        (path.parent / name).write_bytes((root / name).read_bytes())
    return path


@pytest.mark.parametrize(
    ("site", "hours", "args", "loc", "msg"),
    [
        pytest.param(
            {},
            "1",
            (),
            "--max-node-hours",
            "bound is 1.53 node-hours, limit given is 1",
            id="over-given",
        ),
        pytest.param(
            {},
            "20",
            (),
            "--max-node-hours",
            "limit given is 20, site allows 16",
            id="over-site",
        ),
        pytest.param(
            {"limits": None},
            "10",
            (),
            "limits",
            "remote submit needs site limits",
            id="no-limits",
        ),
        pytest.param(
            {},
            "10",
            ("--only", "nope"),
            "--only",
            "no plan job nope",
            id="only-unknown",
        ),
        pytest.param(
            {},
            "10",
            ("--only", CANARY_ID),
            "--only",
            f"no plan job {CANARY_ID}",
            id="only-canary",
        ),
    ],
)
def test_budget_refusal(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    site: dict[str, Any],
    hours: str,
    args: tuple[str, ...],
    loc: str,
    msg: str,
) -> None:
    """A refused submit exits 2 before it calls the scheduler or writes anything."""
    _write_site(tmp_path, **site)
    code, doc = _submit(capsys, *args, hours=hours)
    assert (code, doc["error"]["kind"]) == (2, "validation")
    assert doc["error"]["details"] == [{"loc": loc, "msg": msg}]
    assert not (fake / "sbatch.count").exists()
    assert not (tmp_path / "prism-work").exists()


def test_budget_local_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The shipped local site puts every job on one node, so the bound is one
    canary and two plan jobs at `max_job_minutes` and the 30 s kill grace each, and
    a submit over the limit writes nothing."""
    monkeypatch.chdir(tmp_path)
    site = yaml.safe_load((ROOT / "sites" / "local.yaml").read_text())
    site["limits"]["max_job_minutes"] = 90
    Path("site.yaml").write_text(yaml.safe_dump(site))
    plan = ROOT / "tests" / "fixtures" / "plans" / "remote-loop.yaml"
    Path("plan.yaml").write_text(plan.read_text())
    code, doc = _submit(capsys, hours="0.5")
    assert (code, doc["error"]["details"]) == (
        2,
        [
            {
                "loc": "--max-node-hours",
                "msg": "bound is 4.53 node-hours, limit given is 0.5",
            }
        ],
    )
    assert not (tmp_path / DIR).exists()


# 94 node-runs of 46 minutes and a 30 s kill grace sum, in floats, to
# 72.85000000000001 node-hours, though they hold exactly 72.85.
TAIL_JOBS = [
    CampaignJob(job_id="c", job="canary-1", role="canary", nodes=2),
    _job("p").model_copy(update={"nodes": 92}),
]


def _tail_campaign(approved: float | None) -> Campaign:
    campaign = _campaign(*TAIL_JOBS)
    return campaign.model_copy(
        update={"max_job_minutes": 46, "max_node_hours": approved}
    )


@_SLOW
def test_float_tail_bound_rounds_to_its_printed_value(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bound whose float sum has a tail is the rounded number submit prints, so a
    limit equal to it passes. One canary and two plan jobs of 11 minutes and a
    60 s kill grace sum to 0.6000000000000001 node-hours: 0.59 is refused with
    `bound is 0.6`, and 0.6 passes. After the canary, `next` suggests 0.6, the
    approved limit, which passes its own check, and follow runs it. Its two
    staging submits start 6 prism processes, about 2 s, so it runs with the
    integration tests."""
    assert 94 * ((46 * 60 + 30) / 3600) == 72.85000000000001
    assert node_hour_bound(TAIL_JOBS, 46, 30) == 72.85
    assert 3 * ((11 * 60 + 60) / 3600) == 0.6000000000000001
    limits = {
        "max_nodes": 4,
        "max_job_minutes": 11,
        "kill_grace_s": 60,
        "max_node_hours": 16,
    }
    _write_site(tmp_path, limits=limits)
    code, doc = _submit(capsys, hours="0.59")
    assert (code, doc["error"]["details"]) == (
        2,
        [
            {
                "loc": "--max-node-hours",
                "msg": "bound is 0.6 node-hours, limit given is 0.59",
            }
        ],
    )
    assert _submit(capsys, hours="0.6")[0] == 0
    canary_dir = tmp_path / "w" / "campaigns" / "q1" / "canary" / "jobs" / CANARY_ID
    (canary_dir / "attempts" / "1" / "exit_code").write_text("0\n")
    (fake / "jobs" / "1001").unlink()
    _fetch_canary(tmp_path, monkeypatch)
    code, doc = _status(capsys)
    argv = doc["next"]["argv"]
    assert (code, argv[-3:]) == (0, ["--max-node-hours", "0.6", "--json"])
    campaign = Campaign.model_validate_json(
        (tmp_path / DIR / "campaign.json").read_text()
    )
    assert (
        decide(doc["next"], campaign, lambda path: site_limit(load_site(path)))
        == "submit"
    )
    assert cli.main(argv[1:]) == 0
    submitted = json.loads(capsys.readouterr().out)["submitted"]
    assert [j["job_id"] for j in submitted] == PLAN_IDS


@_SLOW
@pytest.mark.parametrize(
    ("allowed", "cap"),
    [
        pytest.param(1.6051, "1.6", id="between-bound-and-buffer"),
        pytest.param(1.5, None, id="under-the-bound"),
    ],
)
def test_next_never_names_a_limit_the_campaign_site_refuses(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    allowed: float,
    cap: str | None,
) -> None:
    """After an `--only` submit approves 1.02 node-hours, plan job b needs 1.53
    and the 5% buffer puts the cap at 1.61, above 1.6051 and 1.5. At 1.6051, the
    `next` from submit, status, and cancel and the follow stop offer a submit that
    passes with the site's limit rounded down to 1.6. At 1.5, below the bound,
    all four ask the user to raise `limits.max_node_hours` in the campaign's site
    file to at least 1.53. The case that submits job b starts sh and prism
    children of the fake cluster and takes over 2 s of CPU time.
    """
    _write_site(
        tmp_path,
        limits={"max_nodes": 4, "max_job_minutes": 30, "max_node_hours": allowed},
    )
    path = _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    code, doc = _submit(capsys, "--only", PLAN_IDS[0], hours="1.02")
    assert code == 0, doc
    assert [(job["job_id"], job["attempt"]) for job in doc["submitted"]] == [
        (PLAN_IDS[0], 1)
    ]

    directory = path.parent
    site = directory / "site.yaml"
    argv: list[str] | None
    if cap is None:
        argv = None
        why = (
            "1 job planned; the bound is 1.53 node-hours, above the "
            f"limits.max_node_hours of 1.5 in {site}, so raise that limit to at least "
            "1.53 first"
        )
        stop_why = why
    else:
        argv = ["prism", "remote", "submit", "--site", str(site), "--plan"]
        argv += [str(directory / "plan.yaml"), "--campaign", str(directory)]
        argv += ["--max-node-hours", cap, "--json"]
        why = (
            "1 job planned; the bound is 1.53 node-hours, so confirm the limit of "
            f"{cap} with the user before you submit"
        )
        stop_why = (
            "The next submit needs a limit of 1.6 node-hours, and the newest "
            "submit approved 1.02. Confirm the limit, then run the command."
        )
    expected_next = {"argv": argv, "ask_user": cap is None, "why": why}
    assert doc["next"] == expected_next
    code, doc = _status(capsys)
    assert (code, doc["next"]) == (0, expected_next)

    resume = ["prism", "remote", "follow", "--campaign", DIR, "--wait-s", "1", "--json"]
    assert cli.main(resume[1:]) == 0
    stop = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert stop == {"event": "stop", "why": stop_why, "argv": argv, "resume": resume}

    cancel = ["remote", "cancel", "--campaign", DIR, "--only", PLAN_IDS[0], "--json"]
    assert cli.main(cancel) == 0
    assert json.loads(capsys.readouterr().out)["next"] == expected_next

    if argv is not None:
        assert cli.main(argv[1:]) == 0
        submitted = json.loads(capsys.readouterr().out)["submitted"]
        assert [(job["job_id"], job["attempt"]) for job in submitted] == [
            (PLAN_IDS[1], 1)
        ]


@_SLOW
def test_follow_runs_the_plan_submit_at_the_site_limit(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first submit approves 1.61 node-hours, then the campaign's site copy
    allows only 1.55, as after a rebuild with another site. The plan submit
    needs 1.53, within both, so follow runs it without asking at the site's
    1.55, and the campaign then holds 1.55 as its limit. Both plan jobs then
    fail, and their retry needs 2.55, above the site's limit, so follow stops
    with no command. The test starts sh and prism children of the fake cluster
    and takes over 2 s of CPU time.
    """
    limits = {"max_nodes": 4, "max_job_minutes": 30, "max_node_hours": 1.61}
    _write_site(tmp_path, limits=limits)
    assert _submit(capsys, hours="1.61")[0] == 0
    canary_dir = tmp_path / "w" / "campaigns" / "q1" / "canary" / "jobs" / CANARY_ID
    (canary_dir / "attempts" / "1" / "exit_code").write_text("0\n")
    (fake / "jobs" / "1001").unlink()
    _fetch_canary(tmp_path, monkeypatch)

    local = tmp_path / DIR
    copy = local / "site.yaml"
    site = yaml.safe_load(copy.read_text())
    site["limits"]["max_node_hours"] = 1.55
    copy.write_text(yaml.safe_dump(site))

    jobs = tmp_path / "w" / "campaigns" / "q1" / "jobs"

    def submit_then_fail(*args: Any) -> dict[str, Any]:
        """Run the real submit, then end both plan jobs with exit code 3, as
        their EXIT traps and slurmctld would."""
        doc = campaign_module.submit(*args)
        for job_id in PLAN_IDS:
            (jobs / job_id / "attempts" / "1" / "exit_code").write_text("3\n")
        for entry in (fake / "jobs").glob("*"):
            entry.unlink()
        return doc

    monkeypatch.setattr(follow_module, "submit", submit_then_fail)
    code = cli.main(["remote", "follow", "--campaign", DIR, "--wait-s", "1", "--json"])
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert code == 0
    assert [line["event"] for line in lines] == [
        "poll",
        "ran",
        "poll",
        "ran",
        "poll",
        "stop",
    ]
    argv = ["prism", "remote", "submit", "--site", str(copy), "--plan"]
    argv += [str(local / "plan.yaml"), "--campaign", str(local)]
    argv += ["--max-node-hours", "1.55", "--json"]
    assert lines[0]["next"]["argv"] == lines[1]["argv"] == argv
    assert [job["job_id"] for job in lines[1]["doc"]["submitted"]] == PLAN_IDS
    campaign = Campaign.model_validate_json((local / "campaign.json").read_text())
    assert campaign.max_node_hours == 1.55
    assert lines[2]["node_hours"]["limit"] == 1.55
    assert lines[5]["argv"] is None
    assert lines[5]["why"].endswith(
        "; retry with --retry failed; the bound is 2.55 node-hours, above the "
        f"limits.max_node_hours of 1.55 in {copy}, so raise that limit to at least "
        "2.55 first"
    )


def test_suggested_cap_passes_and_follow_runs_it() -> None:
    """With an approved limit that covers the bound, `next` suggests the smaller of
    that limit and the bound plus 5%, so follow runs the submit unattended: an
    approved 72.85 stays 72.85, and an approved 100 gives 72.85 plus 5%, 76.5."""
    for approved, cap in ((72.85, "72.85"), (100.0, "76.5")):
        campaign = _tail_campaign(approved)
        action = next_action(campaign, 540, bundle_ready=True, allowed=None)
        assert action["argv"] == [*SUBMIT, cap, "--json"]
        assert decide(action, campaign, load_limit=lambda _: None) == "submit"


def test_suggested_cap_holds_the_buffer_without_an_approved_limit() -> None:
    """With no approved limit, `next` and the retry submit carry the bound plus
    5%, rounded up to 0.01, and follow stops to ask for it."""
    campaign = _tail_campaign(None)
    action = next_action(campaign, 540, bundle_ready=True, allowed=None)
    assert action["argv"] == [*SUBMIT, "76.5", "--json"]
    assert action["why"] == (
        "canary planned; the bound is 72.85 node-hours, so confirm the limit of "
        "76.5 with the user before you submit"
    )
    assert decide(action, campaign, load_limit=lambda _: None) == Stop(
        why="The next submit needs a limit of 76.5 node-hours, and no submit "
        "recorded a limit. Confirm the limit, then run the command.",
        argv=[*SUBMIT, "76.5", "--json"],
    )
    failed = TAIL_JOBS[1].model_copy(update={"state": "failed", "attempt": 1})
    done = TAIL_JOBS[0].model_copy(update={"state": "succeeded", "attempt": 1})
    retry = _tail_campaign(None).model_copy(update={"jobs": [done, failed]})
    assert retry_submit(retry, load_limit=lambda _: None) == [
        *SUBMIT[:-1],
        "--retry",
        "failed",
        "--max-node-hours",
        "151.36",
        "--json",
    ]


@pytest.mark.parametrize(
    ("bound", "approved", "allowed", "cap"),
    [
        pytest.param(1.53, 1.61, None, 1.61, id="no-site-limit"),
        pytest.param(1.53, 1.61, 16.0, 1.61, id="site-above"),
        pytest.param(1.53, 1.02, 1.6051, 1.6, id="rounds-down"),
        pytest.param(1.53, 10.0, 1.55, 1.55, id="approved-above-site"),
        pytest.param(2.04, 1.61, 2.04, 2.04, id="least-value"),
        pytest.param(2.04, 1.61, 1.61, None, id="bound-above-site"),
        pytest.param(0.28, None, 0.29, 0.29, id="inexact-hundredths"),
        pytest.param(
            34000000000000.0,
            None,
            35184372088832.015625,
            35184372088832.01,
            id="coarse-floats",
        ),
        pytest.param(1.53, None, 1e300, 1.61, id="huge-limit"),
    ],
)
def test_suggested_cap_never_passes_the_site_limit(
    bound: float, approved: float | None, allowed: float | None, cap: float | None
) -> None:
    """The suggested cap and its argv text stay within the site limit.
    A limit below the bound leaves no cap, and a limit of 0.29, whose float
    times 100 is 28.999999999999996, still gives a cap of 0.29."""
    assert suggested_cap(bound, approved, allowed) == cap
    if cap is not None and allowed is not None:
        assert float(hours_text(cap)) <= allowed


@pytest.mark.parametrize("state", RETRYABLE)
def test_retry_question_names_the_site_limit(state: str) -> None:
    """Four runs of 70 minutes plus 30 seconds give a retry bound of 4.7 node-hours.
    A lower limit leaves no retry argv, and a limit within the buffer caps it."""
    fields = {"log_tail": TAIL} if state == "failed" else {}
    campaign = _campaign(
        _canary(**DONE),
        _job("1" * 12, **DONE),
        _job(state=state, attempt=1, **fields),
    )
    why = f"1 job {state}"
    if state == "failed":
        why += f"; log tail at {TAIL}"
    why += (
        f"; retry with --retry {state}; the bound is 4.7 node-hours, above the "
        "limits.max_node_hours of 4.69 in /work/prism-work/c1/campaigns/q1/site.yaml, "
        "so raise that limit to at least 4.7 first"
    )
    assert next_action(campaign, 540, bundle_ready=True, allowed=4.69) == {
        "argv": None,
        "ask_user": True,
        "why": why,
    }
    assert retry_submit(campaign, lambda _: 4.69) is None
    retry = retry_submit(campaign, lambda _: 4.8)
    assert retry is not None
    assert retry[-3:] == ["--max-node-hours", "4.8", "--json"]


def test_planned_canary_question_names_the_site_limit() -> None:
    """Two planned 1-node runs of 70 minutes plus 30 s give a bound of 2.35
    node-hours, so a site limit of 2.34 leaves `next` a question with no argv."""
    campaign = _campaign(_canary(), _job())
    assert next_action(campaign, 540, bundle_ready=True, allowed=2.34) == {
        "argv": None,
        "ask_user": True,
        "why": (
            "canary planned; the bound is 2.35 node-hours, above the "
            "limits.max_node_hours of 2.34 in /work/prism-work/c1/campaigns/q1/site.yaml, "
            "so raise that limit to at least 2.35 first"
        ),
    }


@_SLOW
def test_submit_canary(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first submit stages the campaign on the login node and submits only the
    canary, once, with the scheduler adapter's argv, which sets the job's nodes
    and time limit and drops an array the login environment asks for. Each job
    starts with empty `submitted`, `refused`, and `fenced` lists, also in the
    copy that the step uploads before its claim, which lists the canary's
    attempt 1 in `claimed`, as the attempt the step may claim. The campaign
    lists one `uploads` id, and so does the copy. A rerun submits nothing."""
    monkeypatch.setenv("FAKE_CLUSTER", "c9")
    monkeypatch.setenv("SBATCH_ARRAY_INX", "0-99")
    code, doc = _submit(capsys)
    remote = tmp_path / "w" / "campaigns" / "q1"
    job_dir = remote / "canary" / "jobs" / CANARY_ID
    assert code == 0
    assert doc == {
        "campaign": "q1",
        "submitted": [
            {"job_id": CANARY_ID, "role": "canary", "attempt": 1, "handle": "1001"}
        ],
        "next": {
            "argv": ["prism", "remote", "status", "--campaign", str(tmp_path / DIR)]
            + ["--wait-s", "540", "--json"],
            "ask_user": False,
            "why": "canary in flight",
        },
    }
    nonce = Campaign.model_validate_json(
        (tmp_path / DIR / "campaign.json").read_text()
    ).nonce
    assert (fake / "sbatch.argv").read_text() == (
        "--parsable --no-requeue --export=ALL --job-name=prism-q1 "
        f"--dependency=singleton --comment=prism:{CANARY_ID}:{nonce} "
        f"--nodes=1 --time=30 --output={job_dir}/attempts/1/log launch.sh\n"
    )
    assert (job_dir / "attempts" / "1" / "handle").read_text() == "1001;c9\n"
    assert sorted(p.name for p in (remote / "jobs").iterdir()) == PLAN_IDS
    uploaded = json.loads((remote / "campaign.json").read_text())
    assert uploaded["jobs"][0] == {
        "job_id": CANARY_ID,
        "job": "canary-1",
        "role": "canary",
        "nodes": 1,
        "attempt": 1,
        "submitted": [],
        "claimed": [1],
        "refused": [],
        "fenced": [],
    }
    assert [j["attempt"] for j in uploaded["jobs"][1:]] == [0, 0]
    assert "spend_unknown" not in uploaded
    assert uploaded["max_node_hours"] == 10.0
    site = yaml.safe_load((remote / "site.yaml").read_text())
    assert site["install"]["bin"] == PRISM
    local = Campaign.model_validate_json((tmp_path / DIR / "campaign.json").read_text())
    want = {"cluster": "c9", "nonce": local.nonce, "max_node_hours": 10.0}
    assert local == _first_campaign(tmp_path).model_copy(
        update={**want, "uploads": local.uploads}
    )
    assert (len(local.uploads), uploaded["uploads"]) == (1, local.uploads)
    assert Path(local.plan).read_text() == Path("plan.yaml").read_text()
    assert Path(local.site).read_text() == Path("site.yaml").read_text()

    # A submit killed before it saved campaign.json reruns into the claimed attempt.
    path = tmp_path / DIR / "campaign.json"
    reset = local.jobs[0].model_copy(update={"state": "planned", "attempt": 0})
    write_campaign(local.model_copy(update={"jobs": [reset, *local.jobs[1:]]}), path)
    code, doc = _submit(capsys)
    assert (code, doc["submitted"]) == (0, [])
    assert (fake / "sbatch.count").read_text() == "x\n"


def test_prism_submit_hands_the_attempt_to_the_job_without_an_export_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Slurm `prism_submit` sends `--export=ALL` with no variable list, since a
    list makes slurmd load the user's login environment with su - before the batch
    step starts, and the job still gets `PRISM_ATTEMPT` from sbatch's environment."""
    job = tmp_path / "job"
    (job / "attempts" / "3").mkdir(parents=True)
    (job / "launch.sh").write_text('printf "%s\\n" "${PRISM_ATTEMPT-unset}" >seen\n')
    state = tmp_path / "fake" / "state"
    monkeypatch.setenv("PATH", f"{FAKESLURM}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE", str(tmp_path / "fake"))
    monkeypatch.delenv("PRISM_ATTEMPT", raising=False)
    monkeypatch.delenv("FAKE_CLUSTER", raising=False)
    script = read_script("slurm.sh") + '\nprism_submit "$@"'
    argv = ["sh", "-c", script, "sh", str(job), "3", "q1", "j1:n1", "2", "10"]
    out = subprocess.run(
        argv, capture_output=True, text=True, timeout=HANG_S, check=False
    )
    assert (out.returncode, out.stdout, out.stderr) == (0, "1001\n", "")
    deadline = time.monotonic() + HANG_S
    while (state / "jobs" / "1001").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    sent = (state / "sbatch.argv").read_text().split()
    assert [a for a in sent if a.startswith("--export")] == ["--export=ALL"]
    assert (job / "seen").read_text() == "3\n"


@pytest.mark.parametrize("var", ["SBATCH_GET_USER_ENV", "SLURM_GET_USER_ENV"])
def test_prism_submit_drops_the_get_user_env_variables(
    var: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Slurm `prism_submit` unsets `SBATCH_GET_USER_ENV`, which sbatch reads as
    `--get-user-env`, and `SLURM_GET_USER_ENV`, which `--export=ALL` would copy into
    the job, so neither reaches sbatch from the submit environment."""
    job = tmp_path / "job"
    job.mkdir()
    seen = tmp_path / "seen"
    body = f'printf "%s\\n" "${{{var}-unset}}" >"{seen}"\necho 1001\n'
    bin_dir = _stub(tmp_path / "bin", "sbatch", body).parent
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv(var, "1")
    script = read_script("slurm.sh") + '\nprism_submit "$@"'
    argv = ["sh", "-c", script, "sh", str(job), "3", "q1", "j1:n1", "2", "10"]
    out = subprocess.run(
        argv, capture_output=True, text=True, timeout=HANG_S, check=False
    )
    assert (out.returncode, out.stdout, out.stderr) == (0, "1001\n", "")
    assert seen.read_text() == "unset\n"


def _canary_tail(tmp_path: Path, attempt: int, run_id: str | None) -> Path:
    """Write the fetched log tail of canary attempt `attempt`, which names the
    record of `run_id` as `prism run` prints its path, or none for None, and return
    its path."""
    dir_ = tmp_path / DIR / "canary" / "jobs" / CANARY_ID / "attempts" / str(attempt)
    dir_.mkdir(parents=True, exist_ok=True)
    printed = "" if run_id is None else f"/w/canary/records/{run_id}.json\n"
    (dir_ / "log.tail").write_text(f"{printed}sleep  10 ops\n")
    return dir_ / "log.tail"


def _run_of(tmp_path: Path, job_id: str, **fields: Any) -> RunRecord:
    """A record of 10 sleeps with `fields`, of the work of job `job_id` of the
    campaign seeded under `tmp_path`, as its `prism run --job` writes it."""
    seeded = Campaign.model_validate_json(
        (tmp_path / DIR / "campaign.json").read_text()
    )
    spec = campaign_specs(seeded, load_site(seeded.site))(job_id)
    phase = make_phase([(0, 10**9, 0, 10)], name="sleep")
    return ran_job(make_record(phase, **fields), spec)


def _fetch_canary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    login: str = "ext4 /dev/sda",
    targets: dict[str, tuple[str, str]] | None = None,
    status: Literal["ok", "failed"] = "ok",
    job_id: str = CANARY_ID,
) -> Path:
    """Mark the submitted canary succeeded on the cluster and fetched, with a
    `status` record of the work of job `job_id` whose
    targets are `targets`, each dir under `tmp_path` mapped to the type the rank saw
    and the `findmnt` line of the login node, by default an ext4 `scratch` the login
    node sees as `login`, and no record for `{}`. The record carries `job_id`, and
    the log tail of the canary's newest attempt names it. Put that `findmnt` first
    on PATH and return its dir."""
    seen = {"scratch": ("ext4", login)} if targets is None else targets
    infos = [
        _target(fs_type, str(tmp_path / name)) for name, (fs_type, _) in seen.items()
    ]
    (tmp_path / DIR / "canary" / "records").mkdir(parents=True)
    run_id = None
    if infos:
        record = _run_of(tmp_path, job_id, status=status).model_copy(
            update={"target": infos[0], "targets": infos if len(infos) > 1 else None}
        )
        (tmp_path / DIR / "canary" / "records" / f"{record.run_id}.json").write_text(
            record.model_dump_json()
        )
        run_id = record.run_id
    path = tmp_path / DIR / "campaign.json"
    local = Campaign.model_validate_json(path.read_text())
    tail = _canary_tail(tmp_path, local.jobs[0].attempt, run_id)
    _exited(tmp_path, f"canary/jobs/{CANARY_ID}", local.jobs[0].attempt, 0)
    done = local.jobs[0].model_copy(
        update={"state": "succeeded", "log_tail": str(tail)}
    )
    write_campaign(local.model_copy(update={"jobs": [done, *local.jobs[1:]]}), path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Answers only the argv targets.sh sends, else fails as for a missing path.
    cases = "".join(
        f"  '-rno FSTYPE,SOURCE --target {tmp_path / name}') echo '{line}' ;;\n"
        for name, (_, line) in seen.items()
    )
    (bin_dir / "findmnt").write_text(
        f'#!/bin/sh\ncase "$*" in\n{cases}  *) exit 1 ;;\nesac\n'
    )
    (bin_dir / "findmnt").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    return bin_dir


@_SLOW
@pytest.mark.parametrize(
    ("login", "warnings"),
    [
        pytest.param("ext4 /dev/sda", [], id="same"),
        pytest.param("xfs /dev/sdb", ["the login node sees xfs"], id="login-local"),
    ],
)
def test_submit_plan_jobs(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    login: str,
    warnings: list[str],
) -> None:
    """Once the canary is fetched, the target check runs before any plan job, then
    the plan jobs go out in manifest order, with a warning when the login node
    sees another non-shared type."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch, login)
    code, doc = _submit(capsys)
    assert (code, [s["job_id"] for s in doc["submitted"]]) == (0, PLAN_IDS)
    scratch = tmp_path / "scratch"
    assert doc.get("warnings", []) == [
        f"ranks see ext4 at {scratch}, {w}" for w in warnings
    ]
    argv = (fake / "sbatch.argv").read_text().splitlines()
    assert [line.split()[5] for line in argv] == [
        f"--comment=prism:{job_id}:{NONCE}" for job_id in PLAN_IDS
    ]


def test_submit_target_conflict(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plan jobs wait until the canary succeeded and its record is fetched, and the
    login node seeing a shared type where the ranks saw their rootfs stops submit
    before any plan job."""
    path = _seed_campaign(tmp_path)
    local = Campaign.model_validate_json(path.read_text())
    done = local.jobs[0].model_copy(update={"state": "succeeded"})
    write_campaign(local.model_copy(update={"jobs": [done, *local.jobs[1:]]}), path)
    _exited(tmp_path, f"canary/jobs/{CANARY_ID}", 1, 0)
    assert _submit(capsys)[1]["submitted"] == []  # succeeded, not yet fetched
    _fetch_canary(tmp_path, monkeypatch, "nfs host:/export")
    code, doc = _submit(capsys)
    msg = f"ranks see ext4 at {tmp_path / 'scratch'}, the login node sees nfs{CONFLICT}"
    assert (code, doc["error"]["kind"]) == (2, "context_conflict")
    assert doc["error"]["details"] == [{"loc": "mounts.scratch", "msg": msg}]
    assert not (fake / "sbatch.count").exists()


GATE_NO_RECORD = (
    "canary {canary} attempt {attempt} exited 0 and left no ok record in "
    "{dir}/canary/records that its log tail names; read the log tail at "
    "{dir}/canary/jobs/{canary}/attempts/{attempt}/log.tail and any file in "
    "{dir}/quarantine"
)


@pytest.mark.parametrize(
    ("targets", "status", "loc", "msg"),
    [
        pytest.param(
            {
                "scratch": ("ext4", "ext4 /dev/sda"),
                "other": ("overlay", "nfs host:/export"),
            },
            "ok",
            "target",
            "ranks see overlay at {tmp}/other, the login node sees nfs" + CONFLICT,
            id="second-target",
        ),
        pytest.param({}, "ok", "canary", GATE_NO_RECORD, id="no-record"),
        pytest.param(None, "failed", "canary", GATE_NO_RECORD, id="failed-record"),
    ],
)
def test_submit_canary_gate(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    targets: dict[str, tuple[str, str]] | None,
    status: Literal["ok", "failed"],
    loc: str,
    msg: str,
) -> None:
    """Plan jobs need an ok record of every canary, and the login node check covers
    every target of that record, so a fetched canary whose only record went to
    quarantine or failed, or whose second target the login node sees as another
    shared type, stops submit before any plan job."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch, targets=targets, status=status)
    code, doc = _submit(capsys)
    assert (code, doc["error"]["kind"]) == (2, "context_conflict")
    want = msg.format(tmp=tmp_path, dir=tmp_path / DIR, canary=CANARY_ID, attempt=1)
    assert doc["error"]["details"] == [{"loc": loc, "msg": want}]
    assert not (fake / "sbatch.count").exists()


def test_submit_canary_gate_record_not_valid(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fetched canary record that is not valid, such as one cut short, stops the
    canary check of submit with exit 2 and kind `validation` at `record`, naming
    the file, before any plan job."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    (record,) = (tmp_path / DIR / "canary" / "records").glob("*.json")
    record.write_bytes(record.read_bytes()[:-1])
    code, doc = _submit(capsys)
    assert (code, doc) == (
        2,
        {
            "error": {
                "kind": "validation",
                "message": "a fetched record is invalid",
                "rank": None,
                "details": [
                    {
                        "loc": "record",
                        "msg": f"{record} is not a valid record; remove it and fetch"
                        " again",
                    }
                ],
            }
        },
    )
    assert not (fake / "sbatch.count").exists()


def test_submit_plan_job_that_is_the_canary(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plan job that matches the canary job for job gets its own job id, so the
    first submit sends the canary alone and the plan job waits for the canary,
    instead of reading the canary's attempt as its own and never running."""
    plan = {
        **LOOP_PLAN,
        "jobs": [{**SLEEP, "name": "a", "ranks": 1, "params": {"ops": 10, **TOLERANT}}],
    }
    Path("plan.yaml").write_text(yaml.safe_dump(plan))
    code, doc = _submit(capsys)
    assert (code, doc["submitted"]) == (
        0,
        [{"job_id": "06b4afbc82ae", "role": "canary", "attempt": 1, "handle": "1001"}],
    )
    local = Campaign.model_validate_json((tmp_path / DIR / "campaign.json").read_text())
    assert [(j.job_id, j.role, j.state, j.attempt) for j in local.jobs] == [
        ("06b4afbc82ae", "canary", "submitted", 1),
        ("e4ffe6018c13", "plan", "planned", 0),
    ]
    remote = tmp_path / "w" / "campaigns" / "q1"
    assert len((fake / "sbatch.argv").read_text().splitlines()) == 1
    assert [p.name for p in (remote / "canary" / "jobs").iterdir()] == ["06b4afbc82ae"]
    assert [p.name for p in (remote / "jobs").iterdir()] == ["e4ffe6018c13"]


def test_submit_canary_gate_attempt(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a record the canary's newest attempt wrote opens the gate: attempt 1
    left an ok record and exited nonzero, and attempt 2 exited 0 with its record in
    quarantine, so submit stops before any plan job, names attempt 2, and keeps the
    campaign's site copy."""
    path = _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    local = Campaign.model_validate_json(path.read_text())
    run_id = "selftest.sleep-20260101T010000Z-00000000"
    tail = _canary_tail(tmp_path, 2, run_id)
    retried = local.jobs[0].model_copy(update={"attempt": 2, "log_tail": str(tail)})
    write_campaign(local.model_copy(update={"jobs": [retried, *local.jobs[1:]]}), path)
    _exited(tmp_path, f"canary/jobs/{CANARY_ID}", 2, 0)
    quarantine = tmp_path / DIR / "quarantine"
    quarantine.mkdir()
    (quarantine / f"{run_id}.json").write_text("{}")
    limits = {"max_nodes": 4, "max_job_minutes": 30, "max_node_hours": 20}
    _write_site(tmp_path, "roomy.yaml", limits=limits)
    code, doc = _submit(capsys, site="roomy.yaml")
    assert (code, doc["error"]["kind"]) == (2, "context_conflict")
    want = GATE_NO_RECORD.format(dir=tmp_path / DIR, canary=CANARY_ID, attempt=2)
    assert doc["error"]["details"] == [{"loc": "canary", "msg": want}]
    assert not (fake / "sbatch.count").exists()
    assert Path(local.site).read_text() == Path("site.yaml").read_text()


SECOND_CANARY = "5" * 12


@pytest.mark.parametrize(
    ("record_job", "canaries", "named"),
    [
        pytest.param(CANARY_ID, 2, SECOND_CANARY, id="other-canary"),
        pytest.param(PLAN_IDS[0], 1, CANARY_ID, id="plan-job"),
    ],
)
def test_submit_canary_gate_per_job(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    record_job: str,
    canaries: int,
    named: str,
) -> None:
    """Only a record carrying a canary's own job id releases that canary, so an ok
    record of the first canary or of a plan job leaves the gate closed."""
    path = _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch, job_id=record_job)
    local = Campaign.model_validate_json(path.read_text())
    second = local.jobs[0].model_copy(
        update={"job_id": SECOND_CANARY, "job": "canary-2", "handle": "1002"}
    )
    jobs = [*local.jobs[:1], second][:canaries] + local.jobs[1:]
    write_campaign(local.model_copy(update={"jobs": jobs}), path)
    _exited(tmp_path, f"canary/jobs/{SECOND_CANARY}", 1, 0)
    code, doc = _submit(capsys)
    assert (code, doc["error"]["kind"]) == (2, "context_conflict")
    want = GATE_NO_RECORD.format(dir=tmp_path / DIR, canary=named, attempt=1)
    assert doc["error"]["details"] == [{"loc": "canary", "msg": want}]
    assert not (fake / "sbatch.count").exists()


@pytest.mark.parametrize(
    ("rebuilt", "minutes"),
    [(False, 45), pytest.param(True, 30, marks=pytest.mark.integration)],
)
def test_submit_changed_placement(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    rebuilt: bool,
    minutes: int,
) -> None:
    """Resuming with a site that puts a job, here the 2-rank canary, on other nodes,
    or caps jobs at other minutes, than the campaign counted exits 2 at each changed
    field, and submits and writes nothing, also from a dir that a status with that
    site rebuilt. Its `True-30` case also runs that status through the remote scripts
    under sh against the fake cluster and took over 2 s on CI, so it runs with the
    integration tests."""
    plan = {
        **LOOP_PLAN,
        "jobs": [{**SLEEP, "name": "a", "ranks": 2, "params": {"ops": 2}}],
    }
    Path("plan.yaml").write_text(yaml.safe_dump(plan))
    assert _submit(capsys)[0] == 0
    launch = {"command": "{prism}", "ranks_per_node": 1}
    limits = {"max_nodes": 4, "max_job_minutes": minutes, "max_node_hours": 16}
    _write_site(tmp_path, "moved.yaml", launch=launch, limits=limits)
    directory = DIR
    if rebuilt:
        directory = "laptop2/campaigns/q1"
        argv = ["remote", "status", "--campaign", directory, "--site", "moved.yaml"]
        assert cli.main([*argv, "--json"]) == 0
        capsys.readouterr()
    path = tmp_path / directory / "campaign.json"
    before = path.read_text()
    site_before = (path.parent / "site.yaml").read_text()
    code, doc = _submit(capsys, site="moved.yaml", campaign=directory)
    fix = "submit with the site the campaign was costed on or start a new campaign"
    nodes = (
        f"the campaign counted 1 node(s) for job 4c534b90a98b, this site gives 2; {fix}"
    )
    want = [{"loc": "launch.ranks_per_node", "msg": nodes}]
    if minutes != 30:
        msg = f"the campaign counted 30, this site has {minutes}; {fix}"
        want.append({"loc": "limits.max_job_minutes", "msg": msg})
    assert (code, doc["error"]["kind"]) == (2, "context_conflict")
    assert doc["error"]["details"] == want
    assert (fake / "sbatch.count").read_text() == "x\n"
    assert path.read_text() == before
    assert (path.parent / "site.yaml").read_text() == site_before


@pytest.mark.parametrize(
    ("pinned", "fields", "loc", "msg"),
    [
        pytest.param(
            {},
            {"mounts": {"scratch": "/mnt/other"}},
            "mounts.scratch",
            "the campaign runs target scratch at {scratch}, this site gives "
            "/mnt/other; start a new campaign to measure another path",
            id="mount",
        ),
        pytest.param(
            {"mounts": {}},
            {},
            "mounts.scratch",
            "the campaign runs target scratch at its plan path, this site gives "
            "{scratch}; start a new campaign to measure another path",
            id="mount-added",
        ),
        pytest.param(
            {},
            {"cache_drop": ["drop"]},
            "cache_drop",
            'the campaign drops caches with null, this site with ["drop"]; start a '
            "new campaign to drop caches another way",
            id="cache-drop",
        ),
        pytest.param(
            {},
            {
                "limits": {"max_nodes": 4, "max_job_minutes": 30, "max_node_hours": 16}
                | {"kill_grace_s": 90}
            },
            "limits.kill_grace_s",
            "the campaign counted 30, this site has 90; submit with the site the "
            "campaign was costed on or start a new campaign",
            id="kill-grace",
        ),
    ],
)
def test_submit_changed_target(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    pinned: dict[str, Any],
    fields: dict[str, Any],
    loc: str,
    msg: str,
) -> None:
    """Resuming with a site that runs a plan target at another path, also a
    target the campaign ran at its plan path, or drops caches otherwise than the
    campaign's canary checked, or that claims another kill grace than its bound
    counted, exits 2 at that field and submits and writes nothing, because the
    job ids name targets, not paths."""
    path = _seed_campaign(tmp_path)
    write_campaign(_first_campaign(tmp_path).model_copy(update=pinned), path)
    before = path.read_text()
    _write_site(tmp_path, "moved.yaml", **fields)
    code, doc = _submit(capsys, site="moved.yaml")
    assert (code, doc["error"]["kind"]) == (2, "context_conflict")
    want = msg.format(scratch=tmp_path / "scratch")
    assert doc["error"]["details"] == [{"loc": loc, "msg": want}]
    assert not (fake / "sbatch.count").exists()
    assert path.read_text() == before


def test_submit_pins_site(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Submit sends a job's own node count on the sbatch command line, which beats
    an `#SBATCH --nodes` line, here 2 for the 2-rank canary at one rank per node,
    and campaign.json keeps the site's cache_drop, so a resume with that site
    goes through."""
    plan = {
        **LOOP_PLAN,
        "jobs": [{**SLEEP, "name": "a", "ranks": 2, "params": {"ops": 2}}],
    }
    Path("plan.yaml").write_text(yaml.safe_dump(plan))
    launch = {"command": "{prism}", "ranks_per_node": 1}
    _write_site(tmp_path, launch=launch, cache_drop=["drop"])
    assert _submit(capsys)[0] == 0
    assert " --nodes=2 --time=30 " in (fake / "sbatch.argv").read_text()
    path = tmp_path / DIR / "campaign.json"
    assert Campaign.model_validate_json(path.read_text()).cache_drop == ["drop"]
    code, doc = _submit(capsys)
    assert (code, doc["submitted"]) == (0, [])


def test_submit_same_name_elsewhere(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A campaign dir of the same name as a campaign that another dir staged on the
    cluster exits 2 at `--campaign` before it writes anything there, so the
    uploaded campaign.json that a rebuild reads stays the first campaign's."""
    _seed_remote(tmp_path)
    remote = tmp_path / "w" / "campaigns" / "q1"
    before = {f: (remote / f).read_bytes() for f in ("campaign.json", "plan.yaml")}
    code, doc = _submit(capsys, campaign="laptop2/campaigns/q1")
    msg = (
        f"{remote} holds another campaign of this name, which another campaign dir "
        "created. A campaign dir keeps the name of its first submit, so submit "
        "from a new campaign dir with another name"
    )
    assert (code, doc["error"]["details"]) == (2, [{"loc": "--campaign", "msg": msg}])
    assert {f: (remote / f).read_bytes() for f in before} == before
    assert not (remote / "site.yaml").exists()
    assert not (fake / "sbatch.count").exists()


@_SLOW
def test_resume_site_wins(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A canary retry on a site with a higher `max_node_hours` than the campaign's
    first site replaces the campaign's site copy, so once the canary is fetched,
    the submit that status names in `next` runs under the new cap and submits the
    plan jobs. Its limit is the 2.1 that the canary retry approved, which covers
    the 2.04 bound and sits below the bound plus the buffer, 2.15. Its two
    staging submits start 6 prism processes, about 2 s, so it runs with the
    integration tests."""
    limits = {"max_nodes": 4, "max_job_minutes": 30, "max_node_hours": 1.5}
    _write_site(tmp_path, limits=limits)
    path = _seed_campaign(tmp_path)
    local = Campaign.model_validate_json(path.read_text())
    failed = local.jobs[0].model_copy(update={"state": "failed", "log_tail": "t"})
    write_campaign(local.model_copy(update={"jobs": [failed, *local.jobs[1:]]}), path)
    _write_site(tmp_path, "roomy.yaml", limits={**limits, "max_node_hours": 2.5})
    code, doc = _submit(capsys, "--retry", "failed", hours="2.1", site="roomy.yaml")
    assert (code, doc["submitted"]) == (
        0,
        [{"job_id": CANARY_ID, "role": "canary", "attempt": 2, "handle": "1001"}],
    )
    (fake / "jobs" / "1001").unlink()
    canary_dir = tmp_path / "w" / "campaigns" / "q1" / "canary" / "jobs" / CANARY_ID
    (canary_dir / "attempts" / "2" / "exit_code").write_text("0\n")
    _fetch_canary(tmp_path, monkeypatch)
    code, doc = _status(capsys)
    argv = doc["next"]["argv"]
    assert (code, argv) == (
        0,
        ["prism", "remote", "submit", "--site", str(path.parent / "site.yaml")]
        + ["--plan", str(path.parent / "plan.yaml"), "--campaign", str(path.parent)]
        + ["--max-node-hours", "2.1", "--json"],
    )
    assert cli.main(argv[1:]) == 0
    submitted = json.loads(capsys.readouterr().out)["submitted"]
    assert [(j["job_id"], j["attempt"]) for j in submitted] == [
        (PLAN_IDS[0], 1),
        (PLAN_IDS[1], 1),
    ]
    assert Campaign.model_validate_json(path.read_text()).max_node_hours == 2.1


@_SLOW
@pytest.mark.parametrize("skip", ["claimed", "only"])
def test_submit_skips(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    skip: str,
) -> None:
    """A rerun after a crash between the remote claim and the campaign.json write
    reads the claimed attempt from the markers, leaves that job alone, and still
    submits the next one, and `--only` submits only the listed plan jobs, the ones
    the bound counted."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    args: tuple[str, ...] = ("--only", PLAN_IDS[1])
    if skip == "claimed":
        jobs = tmp_path / "w" / "campaigns" / "q1" / "jobs"
        (jobs / PLAN_IDS[0] / "attempts" / "1").mkdir(parents=True)
        args = ()
    code, doc = _submit(capsys, *args)
    assert (code, doc["submitted"]) == (
        0,
        [{"job_id": PLAN_IDS[1], "role": "plan", "attempt": 1, "handle": "1001"}],
    )
    argv = (fake / "sbatch.argv").read_text().splitlines()
    assert [line.split()[5] for line in argv] == [
        f"--comment=prism:{PLAN_IDS[1]}:{NONCE}"
    ]


@_SLOW
def test_two_copies_pass_the_cap(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two copies of one campaign dir driven at once can pass the node-hour cap
    and leave the uploaded campaign.json behind the attempts that went out, the
    gap that docs/remote.md#campaigns states. It drives two whole submits through
    the fake cluster, so it runs with the integration tests. After the canary,
    each copy submits one plan job under a cap of 1.02 node-hours, which fits the
    canary run and one more: 2 * 1830 node-seconds is 1.0167 node-hours. Copy
    B's whole submit runs between copy A's poll and A's step, so A's bound leaves
    out B's run, both exit 0, and three runs go out, 5490 node-seconds, a bound
    of 1.53. A's step uploads its copy over campaign.json, which names B's job at
    attempt 0, where it went out at attempt 1. A's rerun reads B's attempt from
    the markers and is refused at the bound of 1.53."""
    assert _submit(capsys)[0] == 0
    _fetch_canary(tmp_path, monkeypatch)
    other = "laptopB/campaigns/q1"
    shutil.copytree(DIR, other)
    real = campaign_module._submit_step
    seen: dict[str, Any] = {}

    def racing(*args: Any, **kwargs: Any) -> list[str]:
        if "b" not in seen:
            # B's own steps run the real step.
            seen["b"] = None
            code, doc = _submit(
                capsys, "--only", PLAN_IDS[1], hours="1.02", campaign=other
            )
            seen["b"] = (code, [(j["job_id"], j["attempt"]) for j in doc["submitted"]])
        return real(*args, **kwargs)

    monkeypatch.setattr(campaign_module, "_submit_step", racing)
    code, doc = _submit(capsys, "--only", PLAN_IDS[0], hours="1.02")
    uploaded = Campaign.model_validate_json(
        (tmp_path / "w" / "campaigns" / "q1" / "campaign.json").read_text()
    )
    assert seen["b"] == (0, [(PLAN_IDS[1], 1)])
    assert (code, [(j["job_id"], j["attempt"]) for j in doc["submitted"]]) == (
        0,
        [(PLAN_IDS[0], 1)],
    )
    assert (fake / "sbatch.count").read_text() == "x\nx\nx\n"
    assert [(j.job_id, j.attempt) for j in uploaded.jobs] == [
        (CANARY_ID, 1),
        (PLAN_IDS[0], 1),
        (PLAN_IDS[1], 0),
    ]
    code, doc = _submit(capsys, "--only", PLAN_IDS[0], hours="1.02")
    msg = "bound is 1.53 node-hours, limit given is 1.02"
    assert (code, doc["error"]["kind"], doc["error"]["details"]) == (
        2,
        "validation",
        [{"loc": "--max-node-hours", "msg": msg}],
    )
    assert (fake / "sbatch.count").read_text() == "x\nx\nx\n"


def test_submit_reads_markers(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A campaign.json whose plan jobs are still planned, while the markers hold
    five attempts of the first one, costs those five: 1 canary run, 5 attempts,
    and 1 run of the second job, 7 * 1830 node-seconds, over a limit of 2 that the
    cached bound of 3 runs fits. Under a limit of 4 the second job goes out."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    for n in range(1, 6):
        _exited(tmp_path, f"jobs/{PLAN_IDS[0]}", n, 3)
    code, doc = _submit(capsys, hours="2")
    msg = "bound is 3.56 node-hours, limit given is 2"
    assert (code, doc["error"]["details"]) == (
        2,
        [{"loc": "--max-node-hours", "msg": msg}],
    )
    assert not (fake / "sbatch.count").exists()
    code, doc = _submit(capsys, hours="4")
    assert (code, [(j["job_id"], j["attempt"]) for j in doc["submitted"]]) == (
        0,
        [(PLAN_IDS[1], 1)],
    )


@pytest.mark.integration
def test_uploaded_copy_counts_every_attempt(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The uploaded campaign.json names attempt 1 of the first plan job, which
    neither the local campaign.json nor the markers hold, as after a purge of its
    attempt dir. A submit of the second plan job keeps that attempt: its bound
    counts 3 runs, at 1830 node-seconds, so a limit that fits only the 2 the
    markers show is refused, and its `next` counts 4. A campaign rebuilt after a
    purge of every attempt dir bounds the same 3 runs. Its submits and its status
    rebuild run the remote scripts under sh against the fake cluster and take over 2
    s on CI, so it runs with the integration tests."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    first = _first_campaign(tmp_path)
    jobs = [
        j.model_copy(update={"attempt": n})
        for j, n in zip(first.jobs, [1, 1, 0], strict=True)
    ]
    remote = tmp_path / "w" / "campaigns" / "q1"
    (remote / "campaign.json").write_text(
        _upload_text(first.model_copy(update={"jobs": jobs}))
    )
    code, doc = _submit(capsys, "--only", PLAN_IDS[1], hours="1.02")
    msg = "bound is 1.53 node-hours, limit given is 1.02"
    assert (code, doc["error"]["details"]) == (
        2,
        [{"loc": "--max-node-hours", "msg": msg}],
    )
    code, doc = _submit(capsys, "--only", PLAN_IDS[1])
    assert (code, doc["next"]["argv"][-3:]) == (
        0,
        ["--max-node-hours", "2.15", "--json"],
    )
    assert not list(remote.glob("jobs/*/attempts/2"))
    assert _uploaded_attempts(tmp_path) == [1, 1, 1]
    _purge(fake, tmp_path)
    assert _rebuilt(capsys, "rebuilt") == (
        [("planned", 1)] * 3,
        ["--max-node-hours", "3.21", "--json"],
    )


def test_uploaded_attempt_drops_older_state(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A canary that the uploaded campaign.json names at attempt 2, whose dir a
    step claimed before its handle, does not inherit the success of attempt 1, so
    submit reads it as ambiguous and sends no plan job."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    first = _first_campaign(tmp_path)
    jobs = [j.model_copy(update={"attempt": 2}) for j in first.jobs[:1]]
    (tmp_path / "w" / "campaigns" / "q1" / "campaign.json").write_text(
        _upload_text(first.model_copy(update={"jobs": [*jobs, *first.jobs[1:]]}))
    )
    canary = tmp_path / "w" / "campaigns" / "q1" / "canary" / "jobs" / CANARY_ID
    (canary / "attempts" / "2").mkdir(parents=True)
    code, doc = _submit(capsys)
    assert (code, doc["submitted"]) == (0, [])
    assert not (fake / "sbatch.count").exists()
    assert _status(capsys)[1]["jobs"][0]["state"] == "ambiguous"


_DONE = {"handle": "1003", "started": "1003", "exit_code": "0"}
# The `uploads` ids of the merge cases: this campaign dir's, and a newer one.
_MINE, _NEWER = "a" * 16, "b" * 16
_ANOTHER = ([_MINE], [_MINE, _NEWER])


@pytest.mark.parametrize(
    ("local", "copy", "ids", "dirs", "want"),
    [
        pytest.param(
            {},
            {"attempt": 2, "claimed": [1, 2]},
            _ANOTHER,
            {1: {"fenced": "2"}, 2: _DONE},
            (2, "succeeded", [1, 2], [2], [], [1], [1]),
            id="claim-of-another-dir",
        ),
        pytest.param(
            {"state": "succeeded", "attempt": 2, "handle": "1003"}
            | {"claimed": [2], "submitted": [2]},
            {"attempt": 2, "claimed": [1, 2]},
            _ANOTHER,
            {1: {"fenced": "2"}, 2: _DONE},
            (2, "succeeded", [1, 2], [2], [], [1], [1]),
            id="claim-of-another-dir-at-the-same-attempt",
        ),
        pytest.param(
            {},
            {"attempt": 2, "claimed": [2], "submitted": [2], "fenced": [1]},
            _ANOTHER,
            {2: _DONE},
            (2, "succeeded", [2], [2], [], [1], []),
            id="fence-of-another-dir",
        ),
        pytest.param(
            {},
            {"attempt": 2, "claimed": [1, 2], "refused": [1]},
            _ANOTHER,
            {2: _DONE},
            (2, "succeeded", [1, 2], [2], [1], [], [1]),
            id="refusal-of-another-dir",
        ),
        pytest.param(
            {"submitted": None},
            {"attempt": 1, "claimed": [1], "submitted": [1]},
            _ANOTHER,
            {},
            (1, "planned", [1], [1], [], [], []),
            id="answer-of-another-dir",
        ),
        pytest.param(
            {"submitted": None},
            {"attempt": 1, "claimed": [1], "submitted": None},
            ([_MINE], [_MINE]),
            {},
            (0, "planned", [], None, [], [], []),
            id="unsent-claim-of-this-dir",
        ),
        pytest.param(
            {"submitted": None},
            {"attempt": 1, "claimed": [1], "submitted": None},
            ([_MINE, _NEWER], [_MINE]),
            {},
            (0, "planned", [], None, [], [], []),
            id="unsent-claim-of-this-dir-before-a-newer-id",
        ),
        pytest.param(
            {},
            {"attempt": 2, "claimed": [1, 2]},
            ([], []),
            {1: {"fenced": "2"}, 2: _DONE},
            (2, "succeeded", [1, 2], [2], [], [1], [1]),
            id="claim-of-a-copy-without-ids",
        ),
        pytest.param(
            {"state": "succeeded", "attempt": 2, "handle": "1003"}
            | {"claimed": [1, 2], "submitted": [2]},
            {"attempt": 2, "claimed": [1, 2], "submitted": [1, 2], "refused": [1]},
            _ANOTHER,
            {2: _DONE},
            (2, "succeeded", [1, 2], [1, 2], [1], [], []),
            id="lists-of-another-dir-at-the-same-attempt",
        ),
        pytest.param(
            {"state": "succeeded", "attempt": 2, "handle": "1003"}
            | {"claimed": [2], "submitted": [2]},
            {"attempt": 2, "claimed": [2], "submitted": [2], "fenced": [1]},
            _ANOTHER,
            {2: _DONE},
            (2, "succeeded", [2], [2], [], [1], []),
            id="fence-of-another-dir-at-the-same-attempt",
        ),
        pytest.param(
            {},
            {"attempt": 2, "claimed": [1, 2], "submitted": [1, 2]},
            _ANOTHER,
            {1: {"fenced": "2"}, 2: _DONE},
            (2, "succeeded", [1, 2], [1, 2], [], [1], []),
            id="answer-of-another-dir-beside-a-local-list",
        ),
        pytest.param(
            {"attempt": 1, "claimed": [1], "submitted": [1]},
            {"attempt": 1, "claimed": [1], "submitted": None},
            _ANOTHER,
            {},
            (1, "planned", [1], [1], [], [], []),
            id="local-answer-beside-a-copy-without-a-list",
        ),
        pytest.param(
            {"attempt": 1, "claimed": [1], "submitted": [1]},
            {"attempt": 1, "claimed": [1], "submitted": []},
            _ANOTHER,
            {},
            (1, "planned", [1], [1], [], [], []),
            id="local-answer-beside-a-copy-that-lacks-it",
        ),
    ],
)
def test_each_poll_keeps_what_the_uploaded_copy_knows_of_each_attempt(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    local: dict[str, Any],
    copy: dict[str, Any],
    ids: tuple[list[str], list[str]],
    dirs: dict[int, dict[str, str]],
    want: tuple[Any, ...],
) -> None:
    """Status reads the campaign.json that a submit uploaded, and plan job a
    takes what the copy's job a knows of its attempts before the markers are
    reconciled. It takes each attempt that the copy lists in `submitted`,
    `refused`, or `fenced`, also when both name the same
    attempt (`lists-of-another-dir-at-the-same-attempt`,
    `fence-of-another-dir-at-the-same-attempt`) and beside the attempts that
    this campaign.json lists in `submitted`
    (`answer-of-another-dir-beside-a-local-list`), which it keeps
    (`local-answer-beside-a-copy-that-lacks-it`), with `submitted` null only
    when both are (`answer-of-another-dir`,
    `local-answer-beside-a-copy-without-a-list`). It also takes the copy's greater
    attempt and each attempt it lists in `claimed`, unless this campaign.json's
    `uploads`, the first list of `ids`, holds the copy's newest id, also when a
    newer id follows it there (`unsent-claim-of-this-dir`,
    `unsent-claim-of-this-dir-before-a-newer-id`). So a claim in a copy whose
    newest id this campaign.json lacks, as when another campaign dir uploaded
    it, keeps attempt 1, whose dir a later claim fenced or a purge removed, in
    `unresolved`, and so does a claim in a copy that lists no id
    (`claim-of-a-copy-without-ids`)."""
    _seed_remote(tmp_path)
    first = _first_campaign(tmp_path)
    held = first.model_copy(
        update={
            "jobs": [first.jobs[0], first.jobs[1].model_copy(update=copy)]
            + first.jobs[2:],
            "uploads": ids[1],
        }
    )
    ours = first.model_copy(
        update={
            "jobs": [first.jobs[0], first.jobs[1].model_copy(update=local)]
            + first.jobs[2:],
            "uploads": ids[0],
        }
    )
    remote = tmp_path / "w" / "campaigns" / "q1"
    (remote / "campaign.json").write_text(_upload_text(held))
    write_campaign(ours, tmp_path / DIR / "campaign.json")
    for n, markers in dirs.items():
        attempt = remote / "jobs" / PLAN_IDS[0] / "attempts" / str(n)
        attempt.mkdir(parents=True)
        for name, text in markers.items():
            (attempt / name).write_text(f"{text}\n")
    job = _status(capsys)[1]["jobs"][1]
    keys = ("attempt", "state", "claimed", "submitted", "refused", "fenced")
    assert tuple(job[k] for k in (*keys, "unresolved")) == want


@pytest.mark.integration
def test_failed_stage_keeps_uploaded_copy(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step whose `plan expand` fails claims nothing and leaves the uploaded
    campaign.json as it was, however often it is rerun, so the submit that then
    goes out claims attempt 1 of each plan job, and the uploaded copy names the
    same attempts. A rebuild reads both jobs as queued at attempt 1, and after a
    purge bounds the 3 runs, at 1830 node-seconds each. Its four submits start 16
    processes, about 2 s, so it runs with the integration tests."""
    flag = tmp_path / "fail-expand"
    bin_ = _stub(
        tmp_path / "prism-bin",
        "prism",
        f'if [ -e "{flag}" ] && [ "$1 $2" = "plan expand" ]; then exit 1; fi\n'
        f'exec "{PRISM}" "$@"\n',
    )
    _write_site(tmp_path, install={"bin": str(bin_)})
    _seed_campaign(tmp_path)
    (tmp_path / DIR / "site.yaml").write_bytes((tmp_path / "site.yaml").read_bytes())
    _fetch_canary(tmp_path, monkeypatch)
    uploaded = tmp_path / "w" / "campaigns" / "q1" / "campaign.json"
    uploaded.write_text(_upload_text(_first_campaign(tmp_path)))
    flag.touch()
    for _ in range(3):
        code, doc = _submit(capsys)
        assert (code, doc["error"]["details"][0]["loc"]) == (4, "remote.submit")
        assert _uploaded_attempts(tmp_path) == [1, 0, 0]
    flag.unlink()
    code, doc = _submit(capsys)
    assert (code, [j["attempt"] for j in doc["submitted"]]) == (0, [1, 1])
    assert _uploaded_attempts(tmp_path) == [1, 1, 1]
    assert _rebuilt(capsys, "kept")[0] == [
        ("succeeded", 1),
        ("submitted", 1),
        ("submitted", 1),
    ]
    _purge(fake, tmp_path)
    assert _rebuilt(capsys, "purged") == (
        [("planned", 1)] * 3,
        ["--max-node-hours", "3.21", "--json"],
    )


@pytest.mark.parametrize(
    ("octal", "display"),
    [(r"\145", "cafe"), (r"\351", "caf\ufffd")],
    ids=["ascii", "non-utf8"],
)
def test_submit_reports_last_plan_expand_error_line(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    octal: str,
    display: str,
) -> None:
    """Submit reports the last line from a failed plan expansion on the site."""
    bin_ = _stub(
        tmp_path / "bin",
        "prism",
        'if [ "$1 $2" = "plan expand" ]; then\n'
        f"  printf 'warning\\ncannot expand caf{octal}\\n' >&2\n"
        "  exit 1\n"
        "fi\n"
        f'exec "{PRISM}" "$@"\n',
    )
    _write_site(tmp_path, install={"bin": str(bin_)})
    _strict_text_tool(tmp_path, monkeypatch, "sed")

    remote = tmp_path / "w" / "campaigns" / "q1"
    message = f"plan expand {remote}/plan.yaml failed: cannot expand {display}"
    assert _submit(capsys) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": "the remote step submit failed",
                "rank": None,
                "details": [{"loc": "remote.submit", "msg": message}],
            },
        },
    )
    assert not (remote / "owner").exists()
    assert not (fake / "sbatch.count").exists()


@pytest.mark.parametrize(
    "octal",
    [
        pytest.param(r"\145", id="ascii"),
        pytest.param(
            r"\351",
            id="non-utf8",
            marks=pytest.mark.skipif(
                sys.platform != "linux",
                reason="the byte reaches the ls -di of same() only where the "
                "filesystem allows a file name that is not UTF-8",
            ),
        ),
    ],
)
def test_first_submit_takes_owner_with_node_bytes(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    octal: str,
) -> None:
    """The first submit takes over an abandoned owner file and stages the campaign."""
    monkeypatch.setattr(
        campaign_module, "secrets", SimpleNamespace(token_hex=lambda _: NONCE)
    )
    _on_path(tmp_path, monkeypatch, "uname", f"printf 'nod{octal}\\n'")
    _strict_text_tool(tmp_path, monkeypatch, "awk")
    remote = tmp_path / "w" / "campaigns" / "q1"
    remote.mkdir(parents=True)
    owner = remote / "owner"
    owner.write_text(f"{NONCE} {PLAN_SHA256} 000000000000 -\n")

    code, doc = _submit(capsys)
    assert (code, doc.get("error"), doc.get("submitted")) == (
        0,
        None,
        [{"job_id": CANARY_ID, "role": "canary", "attempt": 1, "handle": "1001"}],
    )
    assert owner.read_text() == f"{NONCE} {PLAN_SHA256} {source_digest()} -\n"
    assert (remote / "plan.yaml").read_bytes() == Path("plan.yaml").read_bytes()
    assert sorted(p.name for p in (remote / "jobs").iterdir()) == PLAN_IDS


def _one_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    budget_s: int = 60,
    timeout_s: int = 60,
    *,
    preflight: bool = False,
    stage: bool = False,
    **fields: Any,
) -> tuple[list[str], Path, Campaign]:
    """Run one `submit.sh` step for both plan jobs of `_first_campaign`, whose job
    dirs it creates, under `via: local` with an `access.timeout_s` of
    `timeout_s` and the other site fields `fields`, which the laptop sends the
    jobs in turn with a budget of `budget_s` seconds and that timeout, and return
    the step's lines, the campaign dir on the cluster, and the campaign the laptop
    recorded. The step preflights the jobs when `preflight` is set, and claims
    and stages the campaign first, as the first step of a submit does, when
    `stage` is set."""
    access = {"via": "local", "workdir": str(tmp_path / "w"), "timeout_s": timeout_s}
    _write_site(tmp_path, access=access, **fields)
    site = load_site("site.yaml")
    campaign = _first_campaign(tmp_path)
    remote = Path(campaign.remote_dir)
    for job_id in PLAN_IDS:
        (remote / "jobs" / job_id).mkdir(parents=True, exist_ok=True)
        (remote / "jobs" / job_id / "launch.sh").touch()
    jobs = campaign.jobs[1:]
    path = tmp_path / "step.json"
    release = campaign_module._Release(campaign, jobs, path, budget_s, timeout_s)
    lines = campaign_module._submit_step(
        site,
        "site.yaml",
        campaign_module.site_access(site)[0],
        campaign,
        load_plan("plan.yaml"),
        "",
        jobs,
        preflight=preflight,
        stage=stage,
        on_line=release.line,
        release=release.ready,
    )
    return lines, remote, release.record()[0]


@pytest.mark.skipif(os.geteuid() == 0, reason="mode 0o555 need not stop root's mkdir")
def test_submit_claim_fails(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An attempt dir that mkdir cannot create, as on a full or read-only
    filesystem, ends the step with `io_error` at `remote.submit` instead of
    counting as a claim, so no job goes out and both plan jobs stay planned."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    attempts = tmp_path / "w" / "campaigns" / "q1" / "jobs" / PLAN_IDS[0] / "attempts"
    attempts.mkdir(parents=True)
    attempts.chmod(0o555)
    try:
        code, doc = _submit(capsys)
    finally:
        attempts.chmod(0o755)
    (detail,) = doc["error"]["details"]
    assert (code, doc["error"]["kind"], detail["loc"]) == (
        4,
        "io_error",
        "remote.submit",
    )
    assert detail["msg"].startswith(f"cannot claim {attempts}/1: mkdir: ")
    local = Campaign.model_validate_json((tmp_path / DIR / "campaign.json").read_text())
    assert [(j.state, j.attempt) for j in local.jobs[1:]] == [
        ("planned", 0),
        ("planned", 0),
    ]
    assert not (fake / "sbatch.count").exists()


QOS = "sbatch: error: Batch job submission failed: Invalid qos specification"


@_SLOW
@pytest.mark.parametrize("octal", [r"\145", r"\351"], ids=["ascii", "non-utf8"])
def test_submit_preflight_finds_error_after_scheduler_warning(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    octal: str,
) -> None:
    """Submit preflight reports the scheduler error after a warning and sends no job.

    It runs in the integration step because staging expands both plans in subprocesses.
    """
    _on_path(
        tmp_path,
        monkeypatch,
        "sbatch",
        f"printf 'sbatch: warning: caf{octal}\\nsbatch: error: Invalid account\\n' >&2\nexit 1",
    )
    _strict_text_tool(tmp_path, monkeypatch, "awk")

    assert _submit(capsys) == (
        2,
        {
            "error": {
                "kind": "validation",
                "message": f"the scheduler rejects job {CANARY_ID}",
                "rank": None,
                "details": [{"loc": "launch", "msg": "sbatch: error: Invalid account"}],
            },
        },
    )
    remote = tmp_path / "w" / "campaigns" / "q1"
    assert not (remote / "canary" / "jobs" / CANARY_ID / "attempts").exists()


@pytest.mark.parametrize(
    ("body", "reason", "stderr"),
    [
        (f"echo '{QOS}' >&2\necho x >&2\nexit 1", QOS, f"{QOS}\nx\n"),
        ("exit 7", "prism_submit exited 7 and printed nothing on stderr", ""),
    ],
    ids=["stderr", "silent"],
)
def test_submit_rejected(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    body: str,
    reason: str,
    stderr: str,
) -> None:
    """A plan job whose sbatch fails becomes ambiguous with no handle, keeps the
    scheduler's stderr in its attempt dir, and gets a warning that quotes the
    first line, or names the exit status when stderr is empty, so the next step
    asks the user instead of waiting on it. The attempt's `refused` marker holds
    the same text, and `refused` lists the attempt."""
    _seed_campaign(tmp_path)
    bin_dir = _fetch_canary(tmp_path, monkeypatch)
    (bin_dir / "sbatch").write_text(f"#!/bin/sh\n{body}\n")
    (bin_dir / "sbatch").chmod(0o755)
    code, doc = _submit(capsys)
    assert (code, doc) == (
        0,
        {
            "campaign": "q1",
            "submitted": [],
            "next": {
                "argv": None,
                "ask_user": True,
                "why": "2 jobs ambiguous; retry with --retry ambiguous",
            },
            "warnings": [f"submitting job {i} failed: {reason}" for i in PLAN_IDS],
        },
    )
    local = Campaign.model_validate_json((tmp_path / DIR / "campaign.json").read_text())
    assert [(j.state, j.attempt, j.handle, j.refused) for j in local.jobs[1:]] == [
        ("ambiguous", 1, None, [1]),
        ("ambiguous", 1, None, [1]),
    ]
    attempt = tmp_path / "w" / "campaigns" / "q1" / "jobs" / PLAN_IDS[0] / "attempts"
    assert (
        (attempt / "1" / "submit.err").read_text(),
        (attempt / "1" / "refused").read_text(),
    ) == (stderr, f"{reason}\n")


def _stub(bin_dir: Path, name: str, body: str) -> Path:
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / name).write_text(f"#!/bin/sh\n{body}")
    (bin_dir / name).chmod(0o755)
    return bin_dir / name


@pytest.mark.parametrize(
    "suffix", [pytest.param("", id="healthy"), pytest.param(r"\351", id="not-utf8")]
)
def test_submit_ignores_a_non_utf8_handle(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
) -> None:
    """Both cases leave the canary claimed and `submitted`. A handle that is not UTF-8
    leaves the handle unset, and neither `submitted` list names the attempt."""
    sbatch = shutil.which("sbatch")
    assert sbatch is not None
    bin_dir = tmp_path / "bin"
    _stub(
        bin_dir,
        "sbatch",
        f'out=$({shlex.quote(sbatch)} "$@") || exit $?\n'
        'if [ -n "$out" ]; then\n'
        f"  printf '%s{suffix}\\n' \"$out\"\n"
        "fi\n",
    )
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    code, doc = _submit(capsys)
    assert code == 0, doc
    saved = json.loads((tmp_path / DIR / "campaign.json").read_text())
    canary = saved["jobs"][0]
    facts = tuple(
        canary[k] for k in ("state", "attempt", "handle", "claimed", "submitted")
    )
    if suffix:
        assert doc["submitted"] == []
        assert facts == ("submitted", 1, None, [1], [])
        assert "\ufffd" not in json.dumps((doc, saved), ensure_ascii=False)
        remote = tmp_path / "w" / "campaigns" / "q1"
        handle = remote / "canary" / "jobs" / CANARY_ID / "attempts" / "1" / "handle"
        assert handle.read_bytes() == b"1001\xe9\n"
    else:
        assert doc["submitted"] == [
            {"job_id": CANARY_ID, "role": "canary", "attempt": 1, "handle": "1001"}
        ]
        assert facts == ("submitted", 1, "1001", [1], [1])


def _stub_base64(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    base64 = shutil.which("base64")
    assert base64 is not None
    bin_dir = tmp_path / "bin"
    _stub(bin_dir, "base64", body.format(base64=base64))
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")


def _strict_text_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Model a text tool that refuses invalid UTF-8 outside the C locale."""
    real = shutil.which(tool)
    assert real is not None
    bin_dir = tmp_path / "strict-bin"
    bin_dir.mkdir()
    stub = bin_dir / tool
    stub.write_text(
        f"""#!{sys.executable}
import os, subprocess, sys
from pathlib import Path

real = {os.path.abspath(real)!r}
argv = [real, *sys.argv[1:]]
locale = next((os.environ[k] for k in ('LC_ALL', 'LC_CTYPE', 'LANG')
               if os.environ.get(k)), 'C')
if locale in ('C', 'POSIX'):
    os.execv(real, argv)
for arg in sys.argv[1:]:
    path = Path(arg)
    if path.is_file():
        try:
            path.read_bytes().decode('utf-8')
        except UnicodeDecodeError:
            print('{tool}: Illegal byte sequence', file=sys.stderr)
            sys.exit(2 if {tool!r} == 'grep' else 1)
        os.execv(real, argv)
data = sys.stdin.buffer.read()
try:
    data.decode('utf-8')
except UnicodeDecodeError as exc:
    subprocess.run(argv, input=data[:exc.start], check=False)
    sys.exit('{tool}: Illegal byte sequence')
sys.exit(subprocess.run(argv, input=data, check=False).returncode)
"""
    )
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")


@pytest.fixture
def step_lines(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[bytes]]:
    """Collect the actual remote step payloads during a CLI call."""
    lines: dict[str, list[bytes]] = {}

    def run(access: Access, step: str, *args: Any, **kwargs: Any) -> StepResult:
        result = run_step(access, step, *args, **kwargs)
        lines.setdefault(step, []).extend(result.raw_lines)
        return result

    monkeypatch.setattr(campaign_module, "run_step", run)
    return lines


@pytest.mark.parametrize(
    ("suffix", "display"),
    [(b"e", "cafe"), (b"\xe9", "caf\ufffd")],
    ids=["ascii", "non-utf8"],
)
def test_submit_keeps_rejected_stderr_bytes(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    step_lines: dict[str, list[bytes]],
    suffix: bytes,
    display: str,
) -> None:
    """A rejected canary submit keeps the first stderr line in its payload and marker."""
    _on_path(
        tmp_path,
        monkeypatch,
        "sbatch",
        'if [ "$1" = --test-only ]; then exit 0; fi\n'
        f"printf 'sbatch: error: caf\\{suffix[0]:03o}\\nmore\\n' >&2\nexit 1",
    )
    _strict_text_tool(tmp_path, monkeypatch, "sed")

    code, doc = _submit(capsys)
    assert (code, doc.get("error")) == (0, None)
    assert (doc.get("submitted"), doc.get("warnings")) == (
        [],
        [f"submitting job {CANARY_ID} failed: sbatch: error: {display}"],
    )
    reason = b"sbatch: error: caf" + suffix
    canary = tmp_path / "w" / "campaigns" / "q1" / "canary" / "jobs" / CANARY_ID
    attempt = canary / "attempts" / "1"
    assert [line for line in step_lines["submit"] if line.startswith(b"rejected ")] == [
        f"rejected {CANARY_ID} 1 ".encode() + reason
    ]
    assert (attempt / "refused").read_bytes() == reason + b"\n"
    assert (attempt / "submit.err").read_bytes() == reason + b"\nmore\n"


def _plan_campaign(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    repeat: int,
    hours: str,
    **site: Any,
) -> list[str]:
    """Run the first submit of a plan of `repeat` sleep jobs on a site with `site`,
    mark its canary fetched, and return the plan job ids."""
    _write_site(tmp_path, **site)
    plan = {**LOOP_PLAN, "jobs": [{**SLEEP, "name": "a", "ranks": 1, "repeat": repeat}]}
    Path("plan.yaml").write_text(yaml.safe_dump(plan))
    assert _submit(capsys, hours=hours)[0] == 0
    _fetch_canary(tmp_path, monkeypatch)
    local = Campaign.model_validate_json((tmp_path / DIR / "campaign.json").read_text())
    return [j.job_id for j in local.jobs[1:]]


class _FileClock:
    """Stands in for `time` in `campaign.py`: `monotonic` reads the clock file of
    the stubs, which counts tenths of a second."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def monotonic(self) -> float:
        return int(self.path.read_text()) / 10


@_SLOW
@pytest.mark.parametrize("via", ["local", "command"])
def test_submit_fits_step_timeout(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    via: str,
) -> None:
    """24 plan jobs at 2.5 s per sbatch, 60 s in all, go out under a 60 s
    `access.timeout_s` in steps to which the laptop sends no job once 30 s have
    passed, under `via: local` and `via: command` alike, and every handle is
    recorded: 11 jobs in the first step, 12 in the second, and 1 in the third.
    The first step also spends 3 s in its three PRISM calls, the version check
    and two `plan expand` runs, and later steps make none. Stubs of `sbatch` and
    `install.bin` keep a clock in a file in tenths of a second, which stands in
    for the laptop's clock, so the test does not wait 60 s."""
    clock, count = tmp_path / "clock", tmp_path / "count"
    clock.write_text("0\n")
    count.write_text("0\n")
    tick = f'echo $(($(cat "{clock}") + 10)) >"{clock}"\n'
    bin_ = _stub(tmp_path / "prism-bin", "prism", f'{tick}exec "{PRISM}" "$@"\n')
    way = {"via": "local"} if via == "local" else {"via": "command", "exec": ["env"]}
    _plan_campaign(
        tmp_path,
        capsys,
        monkeypatch,
        24,
        "13",
        install={"bin": str(bin_)},
        access={**way, "workdir": str(tmp_path / "w"), "timeout_s": 60},
        limits={"max_nodes": 4, "max_job_minutes": 30, "max_node_hours": 200},
    )
    clock.write_text("0\n")
    _stub(
        tmp_path / "slow",
        "sbatch",
        f'echo $(($(cat "{clock}") + 25)) >"{clock}"\n'
        f'n=$(($(cat "{count}") + 1)); echo "$n" >"{count}"; echo $((5000 + n))\n',
    )
    monkeypatch.setenv("PATH", f"{tmp_path / 'slow'}:{os.environ['PATH']}")
    steps: list[float] = []

    def timed(access: Access, step: str, *args: Any, **kwargs: Any) -> StepResult:
        start = int(clock.read_text())
        result = run_step(access, step, *args, **kwargs)
        if step == "submit":
            steps.append((int(clock.read_text()) - start) / 10)
        return result

    monkeypatch.setattr(campaign_module, "run_step", timed)
    monkeypatch.setattr(campaign_module, "time", _FileClock(clock))
    code, doc = _submit(capsys, hours="13")
    handles = [str(5001 + i) for i in range(24)]
    assert (code, [s["handle"] for s in doc["submitted"]]) == (0, handles)
    assert steps == [30.5, 30.0, 2.5]
    local = Campaign.model_validate_json((tmp_path / DIR / "campaign.json").read_text())
    assert [(j.state, j.attempt, j.handle) for j in local.jobs[1:]] == [
        ("submitted", 1, h) for h in handles
    ]


def test_a_step_whose_budget_is_spent_still_takes_its_first_job(
    fake: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step whose budget is spent before its first job still takes that job and
    leaves the rest to the next step, so every step moves a submit on: with a
    budget of 0 s the laptop sends the step plan job a and then ends it, so only
    a has an attempt dir, and campaign.json records a alone."""
    out, remote, local = _one_step(tmp_path, monkeypatch, 0)
    claimed = [(remote / "jobs" / i / "attempts").exists() for i in PLAN_IDS]
    assert (out, claimed, [(j.state, j.attempt, j.handle) for j in local.jobs[1:]]) == (
        [f"submitted {PLAN_IDS[0]} 1 1001"],
        [True, False],
        [("submitted", 1, "1001"), ("planned", 0, None)],
    )


@pytest.mark.parametrize(
    ("error", "words"),
    [
        pytest.param(
            OSError(errno.ENOSPC, "No space left on device"),
            "cannot write {path}: No space left on device",
            id="full",
        ),
        pytest.param(
            IoError("close of campaign.json raised EIO"),
            "close of campaign.json raised EIO",
            id="close",
        ),
    ],
)
def test_a_job_whose_record_fails_to_write_is_never_sent(
    fake: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    words: str,
) -> None:
    """When the write of campaign.json fails, as on a full disk, which is an
    `io_error` naming the file, or in a close that fails, the laptop sends the
    step no job, so no attempt dir exists and the scheduler is never called,
    and the write's error reaches the caller once the step returned."""

    def full(*_: Any) -> list[str]:
        raise error

    monkeypatch.setattr(campaign_module, "publish_file", full)
    with pytest.raises(IoError) as info:
        _one_step(tmp_path, monkeypatch)
    jobs = tmp_path / "w" / "campaigns" / "q1" / "jobs"
    assert (
        str(info.value),
        sorted(p.name for p in jobs.glob("*/*")),
        (fake / "sbatch.count").exists(),
    ) == (
        words.format(path=tmp_path / "step.json"),
        ["launch.sh", "launch.sh"],
        False,
    )


@pytest.mark.parametrize("fault", ["full", "unsynced"])
def test_a_step_that_takes_no_job_names_the_write_that_failed(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    """The write of campaign.json that would send a plan submit's step its first
    job fails once with ENOSPC (`full`), or renames the new document into place
    while the open of the campaign dir for its fsync raises `PermissionError`,
    as once this user may no longer read the dir that the submit locked, so the
    fsync of the dir is skipped (`unsynced`). The later writes of the submit
    meet neither fault, so the write of the step's record succeeds. The step is
    sent no job, so it claims none and the scheduler is never called, and the
    error says, after that count, that submit sent the step no job and names
    the failed write or the skipped fsync, which prints no warning beside the
    error; both jobs stay planned."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    calls: list[int] = []

    def flaky(final: Path, data: bytes) -> list[str]:
        calls.append(1)
        if len(calls) > 1:
            return publish_file(final, data)
        if fault == "full":
            raise OSError(errno.ENOSPC, "No space left on device")
        with monkeypatch.context() as patch:
            _fail_dir_sync(patch, final.parent, "open")
            return publish_file(final, data)

    monkeypatch.setattr(campaign_module, "publish_file", flaky)
    code = cli.main([*_SUBMIT_ARGV, "--campaign", DIR, "--json"])
    out, err = capsys.readouterr()
    doc = json.loads(out)
    path = (tmp_path / DIR).resolve() / "campaign.json"
    local = Campaign.model_validate_json(path.read_text())
    remote = tmp_path / "w" / "campaigns" / "q1" / "jobs"
    why = {
        "full": f"cannot write {path}: No space left on device",
        "unsynced": f"cannot fsync {path.parent}: Permission denied, so {path} may "
        "not survive a crash",
    }
    assert (
        code,
        doc["error"]["details"],
        err,
        [(j.state, j.attempt, j.claimed) for j in local.jobs[1:]],
        [(remote / i / "attempts").exists() for i in PLAN_IDS],
        (fake / "sbatch.count").exists(),
    ) == (
        4,
        [
            {"loc": "remote.submit", "msg": "step 1 took none of the 2 jobs left"},
            {
                "loc": "remote.submit",
                "msg": f"submit sent the step no job: {why[fault]}",
            },
        ],
        "",
        [("planned", 0, []), ("planned", 0, [])],
        [False, False],
        False,
    )


def test_a_step_whose_first_ready_line_comes_past_the_access_timeout_takes_no_job(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Submit bounds the releases of each step by `access.timeout_s`, 60 s
    here: a clock that reads 60 s later at each look puts the first ready line
    of the plan submit's step 60 s after its releases began, so the laptop
    sends the step no job. The submit exits 4, since the step took none of the
    2 jobs left, both jobs stay planned with nothing in `claimed`, and the
    scheduler is never called."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    monkeypatch.setattr(campaign_module, "time", _SteppedClock(60))
    code, doc = _submit(capsys)
    local = campaign_module.load_campaign(tmp_path / DIR)
    assert (
        code,
        doc["error"]["details"],
        [(j.state, j.attempt, j.claimed) for j in local.jobs[1:]],
        (fake / "sbatch.count").exists(),
    ) == (
        4,
        [{"loc": "remote.submit", "msg": "step 1 took none of the 2 jobs left"}],
        [("planned", 0, []), ("planned", 0, [])],
        False,
    )


def _after_a_crash(
    monkeypatch: pytest.MonkeyPatch, root: Path
) -> Callable[[Path], dict[str, bytes | None]]:
    """Patch `os.fsync` and return a function that gives what a dir at or below
    `root` holds after a crash of the OS, by fsync(2): each name that the dir
    held at its own last fsync, with the bytes that its file held at the file's
    last fsync, or None for a dir or a file never fsynced. `root` stands, and a
    dir below it stands only while its parent held its name at the parent's last
    fsync, so a dir that does not stand holds nothing."""
    synced: dict[int, bytes] = {}
    names: dict[int, dict[str, int]] = {}
    fsync = os.fsync

    def tracked(fd: int) -> None:
        fsync(fd)
        ino = os.fstat(fd).st_ino
        if ino == root.stat().st_ino:
            names[ino] = {e.name: e.inode() for e in os.scandir(root)}
        dirs = [root]
        while dirs:
            for e in os.scandir(dirs.pop()):
                if e.is_dir(follow_symlinks=False):
                    dirs.append(Path(e.path))
                    if e.inode() == ino:
                        names[ino] = {f.name: f.inode() for f in os.scandir(e)}
                elif e.inode() == ino:
                    synced[ino] = Path(e.path).read_bytes()

    def kept(directory: Path) -> dict[str, bytes | None]:
        ino: int | None = root.stat().st_ino
        for part in directory.relative_to(root).parts:
            ino = names.get(ino or 0, {}).get(part)
        return {n: synced.get(i) for n, i in names.get(ino or 0, {}).items()}

    monkeypatch.setattr(os, "fsync", tracked)
    return kept


def _fail_dir_sync(
    monkeypatch: pytest.MonkeyPatch, directory: Path, call: Literal["open", "fsync"]
) -> None:
    """Make the open of `directory` for an fsync raise `PermissionError`, as once
    this user may no longer read it, or the fsync of `directory` raise EIO. The
    fsync fails for the device and inode that `directory` has at this call."""
    if call == "open":
        real_open = os.open

        def opening(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            if flags & os.O_DIRECTORY and Path(path) == directory:
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", opening)
        return
    real_fsync, st = os.fsync, directory.stat()

    def syncing(fd: int) -> None:
        synced = os.fstat(fd)
        if (synced.st_dev, synced.st_ino) == (st.st_dev, st.st_ino):
            raise OSError(errno.EIO, "Input/output error")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", syncing)


def test_a_job_goes_out_only_once_a_crash_would_keep_its_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The laptop sends a step the line that claims a job only once a crash of
    the OS would leave campaign.json listing that job claimed at its next
    attempt: when `_Release.ready` returns True, the new document was fsynced
    before its rename over campaign.json, and the dir after it, by the crash
    model of `_after_a_crash`."""
    kept = _after_a_crash(monkeypatch, tmp_path)
    campaign = _campaign(_job("a" * 12), _job("b" * 12))
    path = tmp_path / "campaign.json"
    release = campaign_module._Release(campaign, list(campaign.jobs), path, 60, 60)
    assert release.ready()
    after = kept(tmp_path)
    assert sorted(after) == ["campaign.json"]
    doc = Campaign.model_validate_json(after["campaign.json"] or b"")
    assert [(j.job_id, j.attempt, j.claimed) for j in doc.jobs] == [
        ("a" * 12, 1, [1]),
        ("b" * 12, 0, []),
    ]


@pytest.mark.parametrize(
    ("call", "words"),
    [
        pytest.param(
            "open",
            "cannot fsync {root}: Permission denied, so {path} may not survive a crash",
            id="open",
        ),
        pytest.param("fsync", "cannot write {path}: Input/output error", id="fsync"),
    ],
)
def test_no_job_goes_out_unless_the_dir_of_its_claim_is_fsynced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    call: Literal["open", "fsync"],
    words: str,
) -> None:
    """The write that would release job a renames campaign.json into place, but
    the open of its dir for the fsync raises `PermissionError`, as once this user
    may no longer read the dir, so `publish_file` skips the fsync (`open`), or the
    fsync of the dir raises EIO (`fsync`). Either way a crash of the OS could
    lose the claim, so `_Release.ready` releases no job, as when the write
    fails, and its error holds the words of the warning that `write_record`
    prints in place of such an fsync, or names the write that met the EIO. It
    prints no warning, since the release refuses."""
    root = tmp_path / "c"
    root.mkdir()
    path = root / "campaign.json"
    campaign = _campaign(_job("a" * 12), _job("b" * 12))
    _fail_dir_sync(monkeypatch, root, call)
    release = campaign_module._Release(campaign, list(campaign.jobs), path, 60, 60)
    sent = release.ready()
    error = words.format(root=root, path=path)
    assert (sent, str(release.error), capsys.readouterr().err) == (False, error, "")


def _claims_at_first_release(
    monkeypatch: pytest.MonkeyPatch,
    kept: Callable[[Path], dict[str, bytes | None]],
    directory: Path,
) -> list[list[tuple[str, int, list[int]]] | None]:
    """Patch `_Release.ready` to take, when it first returns True, each job's id,
    attempt, and `claimed` in the campaign.json that `kept` gives in
    `directory`, or None when it gives none, and return the list it fills."""
    ready = campaign_module._Release.ready
    claims: list[list[tuple[str, int, list[int]]] | None] = []

    def releasing(self: Any) -> bool:
        sent = ready(self)
        if sent and not claims:
            data = kept(directory).get("campaign.json")
            doc = None if data is None else Campaign.model_validate_json(data)
            claims.append(
                None
                if doc is None
                else [(j.job_id, j.attempt, j.claimed) for j in doc.jobs]
            )
        return sent

    monkeypatch.setattr(campaign_module._Release, "ready", releasing)
    return claims


def test_a_first_submit_makes_its_new_dirs_durable_before_its_first_release(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first submit creates the campaign dir and its missing parents below
    `tmp_path`, then locks the dir and writes the first campaign.json there. It
    fsyncs the parent of each dir it created, so when the laptop releases the
    canary job to its step, a crash of the OS would keep, by the crash model of
    `_after_a_crash`, the path from `tmp_path` to campaign.json and the canary
    claimed there at attempt 1."""
    kept = _after_a_crash(monkeypatch, tmp_path)
    claims = _claims_at_first_release(monkeypatch, kept, tmp_path / DIR)
    code = _submit(capsys)[0]
    assert (code, claims) == (
        0,
        [[(CANARY_ID, 1, [1]), (PLAN_IDS[0], 0, []), (PLAN_IDS[1], 0, [])]],
    )


@pytest.mark.parametrize(
    ("call", "why"),
    [
        pytest.param("open", "Permission denied", id="open"),
        pytest.param("fsync", "Input/output error", id="fsync"),
    ],
)
def test_a_first_submit_whose_new_dir_cannot_be_made_durable_sends_no_job(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    call: Literal["open", "fsync"],
    why: str,
) -> None:
    """The open of `tmp_path` for the fsync that keeps the name of the new
    `prism-work` dir of a first submit raises `PermissionError`, as in a dir
    that this user may write but not read (`open`), or that fsync raises EIO
    (`fsync`). The submit exits 4 with `io_error` naming that fsync before it
    writes a campaign.json, so before any job goes out and with the scheduler
    never called, and prints no warning beside the error."""
    _fail_dir_sync(monkeypatch, tmp_path, call)
    code = cli.main([*_SUBMIT_ARGV, "--campaign", DIR, "--json"])
    out, err = capsys.readouterr()
    doc = json.loads(out)
    made = tmp_path / "prism-work"
    words = f"cannot fsync {tmp_path}: {why}, so {made} may not survive a crash"
    assert (
        code,
        doc["error"]["kind"],
        doc["error"]["message"],
        doc["error"]["details"],
        err,
        (tmp_path / DIR / "campaign.json").exists(),
        (fake / "sbatch.count").exists(),
    ) == (4, "io_error", words, [], "", False, False)


_SUBMIT_ARGV = [
    *("remote", "submit", "--site", "site.yaml", "--plan", "plan.yaml"),
    *("--max-node-hours", "10"),
]


@pytest.mark.parametrize(
    ("fault", "first"),
    [
        pytest.param("open", 4, id="parent-open-denied", marks=pytest.mark.integration),
        pytest.param("fsync", 4, id="parent-fsync-failed"),
        pytest.param("stop", 130, id="stopped-after-mkdir"),
    ],
)
def test_a_rerun_makes_the_dirs_of_a_cut_first_submit_durable(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    first: int,
) -> None:
    """A first submit creates the campaign dir and its parents below
    `tmp_path`, but the open of `tmp_path` for the fsync that keeps the name of
    the new `prism-work` dir raises `PermissionError` (`open`), that fsync
    raises EIO (`fsync`), or Ctrl-C lands after the mkdir and before any fsync
    (`stop`). The submit exits 4, or 130 for the stop, and leaves the dirs. The
    same submit run again finds them, fsyncs the parent of each all the same,
    and only then releases the canary job, so a crash of the OS at that release
    would keep, by the crash model of `_after_a_crash`, the path from
    `tmp_path` to campaign.json and the canary claimed there at attempt 1. Each
    case's rerun submits the canary through the remote scripts under sh against the
    fake cluster, and the `parent-open-denied` case took over 2 s on CI, so it runs
    with the integration tests."""

    def stop(directory: Path, entry: Path) -> str | None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if fault == "stop":
            patch.setattr(campaign_module, "sync_dir", stop)
        else:
            _fail_dir_sync(patch, tmp_path, "open" if fault == "open" else "fsync")
        code = cli.main([*_SUBMIT_ARGV, "--campaign", DIR, "--json"])
    capsys.readouterr()
    left = (tmp_path / DIR).is_dir()
    kept = _after_a_crash(monkeypatch, tmp_path)
    claims = _claims_at_first_release(monkeypatch, kept, tmp_path / DIR)
    assert (code, left, _submit(capsys)[0], claims) == (
        first,
        True,
        0,
        [[(CANARY_ID, 1, [1]), (PLAN_IDS[0], 0, []), (PLAN_IDS[1], 0, [])]],
    )


@pytest.mark.parametrize(
    ("fault", "words", "sent"),
    [
        pytest.param(
            "mkdir", "cannot create {dir}: No space left on device", False, id="mkdir"
        ),
        pytest.param(
            "plan",
            "cannot write {dir}/plan.yaml: No space left on device",
            False,
            id="plan-copy",
        ),
        pytest.param(
            "first",
            "cannot write {dir}/campaign.json: No space left on device",
            False,
            id="first-campaign-json",
        ),
        pytest.param(
            "record",
            "cannot write {dir}/campaign.json: No space left on device",
            True,
            id="step-record",
        ),
    ],
)
def test_a_failed_write_of_the_campaign_dir_is_an_io_error(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    words: str,
    sent: bool,
) -> None:
    """A first submit meets ENOSPC in a write of the campaign dir on this host:
    the mkdir of the campaign dir (`mkdir`), the copy of the plan into it
    (`plan`), the first campaign.json (`first`), or the campaign.json that
    records the canary's step once the step took the canary (`record`). That is
    a storage error, not a bug, so the submit exits 4 with `io_error` naming the
    dir or file and no `loc`, and the scheduler was called only when the step
    took the canary before the failed write."""
    directory = (tmp_path / DIR).resolve()
    mkdir, opening = Path.mkdir, Path.open
    record = campaign_module._Release.record
    recording: list[bool] = []

    def full_mkdir(self: Path, *args: Any, **kwargs: Any) -> None:
        # Path.mkdir, not os.mkdir: Python 3.10's pathlib bound os.mkdir at import.
        if self == directory:
            raise OSError(errno.ENOSPC, "No space left on device", str(self))
        mkdir(self, *args, **kwargs)

    def full_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self == directory / "plan.yaml" and "w" in mode:
            raise OSError(errno.ENOSPC, "No space left on device")
        return opening(self, mode, *args, **kwargs)

    def full_publish(final: Path, data: bytes) -> list[str]:
        if fault == "first" or recording:
            raise OSError(errno.ENOSPC, "No space left on device")
        return publish_file(final, data)

    def recorded(self: Any) -> Any:
        recording.append(True)
        return record(self)

    if fault == "mkdir":
        monkeypatch.setattr(Path, "mkdir", full_mkdir)
    elif fault == "plan":
        monkeypatch.setattr(Path, "open", full_open)
    else:
        monkeypatch.setattr(campaign_module, "publish_file", full_publish)
        monkeypatch.setattr(campaign_module._Release, "record", recorded)
    code, doc = _submit(capsys)
    assert (code, doc["error"], (fake / "sbatch.count").exists()) == (
        4,
        {
            "kind": "io_error",
            "message": words.format(dir=directory),
            "rank": None,
            "details": [],
        },
        sent,
    )


def test_a_failed_write_of_campaign_json_names_the_temp_file_left_behind(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fsync of the temp file of the first campaign.json of a first submit
    fails with ENOSPC, and the removal of that temp file fails with EACCES. The
    submit exits 4 with `io_error`, and its message names the failed write and
    then the temp file that stays in the campaign dir."""
    directory = (tmp_path / DIR).resolve()
    real_fsync, unlink = os.fsync, Path.unlink
    failed: Path | None = None

    def syncing(fd: int) -> None:
        nonlocal failed
        for temp in directory.glob(".campaign.json.*.tmp"):
            if failed is None and os.path.samestat(os.fstat(fd), temp.stat()):
                failed = temp
                raise OSError(errno.ENOSPC, "No space left on device")
        real_fsync(fd)

    def unlinking(self: Path, *args: Any, **kwargs: Any) -> None:
        if self == failed:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        unlink(self, *args, **kwargs)

    monkeypatch.setattr(os, "fsync", syncing)
    monkeypatch.setattr(Path, "unlink", unlinking)
    code, doc = _submit(capsys)
    words = (
        f"cannot write {directory / 'campaign.json'}: No space left on device; "
        f"[Errno 13] Permission denied: '{failed}'"
    )
    assert (code, doc["error"], list(directory.glob(".campaign.json.*.tmp"))) == (
        4,
        {"kind": "io_error", "message": words, "rank": None, "details": []},
        [failed],
    )


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(argv, id=argv[1])
        for argv in (
            _SUBMIT_ARGV,
            ["remote", "status"],
            ["remote", "fetch"],
            ["remote", "cancel"],
            ["remote", "follow"],
        )
    ]
    + [pytest.param(["report"], id="report")],
)
def test_a_campaign_json_that_is_not_utf8_is_invalid(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    """The campaign.json of the campaign dir puts its scratch mount at
    `/mnt/données`. In UTF-8 it loads. Saved as Latin-1 text, it is not a
    `prism.campaign/v1` document, since JSON text is UTF-8 (RFC 8259, section
    8.1). Each command that reads it exits 2 with `validation` at `campaign`,
    naming it."""
    path = _seed_campaign(tmp_path).resolve()
    scratch = str(tmp_path / "scratch")
    text = path.read_text(encoding="utf-8").replace(scratch, "/mnt/données")
    path.write_text(text, encoding="utf-8")
    assert load_campaign(path.parent).mounts == {"scratch": "/mnt/données"}
    path.write_text(text, encoding="latin-1")
    code = cli.main([*argv, "--campaign", str(path.parent), "--json"])
    detail = {"loc": "campaign", "msg": f"{path} is not a prism.campaign/v1 document"}
    assert (code, json.loads(capsys.readouterr().out)["error"]) == (
        2,
        {
            "kind": "validation",
            "message": "campaign.json is invalid",
            "rank": None,
            "details": [detail],
        },
    )


@pytest.mark.parametrize(
    ("argv", "fault"),
    [
        pytest.param(argv, fault, id=f"{argv[1]}-{fault}")
        for argv in (
            _SUBMIT_ARGV,
            ["remote", "status"],
            ["remote", "fetch"],
            ["remote", "cancel"],
            ["remote", "follow"],
        )
        for fault in ("open", "read")
    ]
    + [pytest.param(["report"], "read", id="report-read")],
)
def test_a_campaign_dir_this_host_cannot_read_is_an_io_error(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    fault: str,
) -> None:
    """The open of the campaign dir for its lock (`open`), or the read of its
    campaign.json (`read`), raises `PermissionError`, as once this user may no
    longer read it. Each command that locks the dir or reads the file exits 4
    with `io_error` naming that dir or file."""
    path = _seed_campaign(tmp_path).resolve()
    directory = path.parent
    opening = Path.open

    def denied(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self == path and "r" in mode:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return opening(self, mode, *args, **kwargs)

    if fault == "open":
        _fail_dir_sync(monkeypatch, directory, "open")
    else:
        monkeypatch.setattr(Path, "open", denied)
    code = cli.main([*argv, "--campaign", str(directory), "--json"])
    words = {
        "open": f"cannot open {directory}: Permission denied",
        "read": f"cannot read {path}: Permission denied",
    }
    assert (code, json.loads(capsys.readouterr().out)["error"]) == (
        4,
        {"kind": "io_error", "message": words[fault], "rank": None, "details": []},
    )


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(argv, id=argv[1])
        for argv in (
            _SUBMIT_ARGV,
            ["remote", "status"],
            ["remote", "fetch"],
            ["remote", "cancel"],
            ["remote", "follow"],
        )
    ],
)
def test_a_campaign_dir_behind_a_symlink_loop_is_an_io_error(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    """The campaign dir is a symlink to itself. Each command exits 4 with
    `io_error` naming the dir that it cannot open."""
    directory = tmp_path / DIR
    directory.parent.mkdir(parents=True)
    directory.symlink_to(directory)
    code = cli.main([*argv, "--campaign", str(directory), "--json"])
    resolved = tmp_path.resolve() / DIR
    assert (code, json.loads(capsys.readouterr().out)["error"]) == (
        4,
        {
            "kind": "io_error",
            "message": f"cannot open {resolved}: Too many levels of symbolic links",
            "rank": None,
            "details": [],
        },
    )


def test_a_deploy_record_this_host_cannot_read_is_an_io_error(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Submit names the digest from a readable deploy record, then fails before
    creating a campaign dir when the record's path is a directory, and status
    returns the same error without changing the first campaign's campaign.json."""
    house = _deploy_site(tmp_path, monkeypatch)
    _probe_libc(monkeypatch, "2.28")
    digest = _stub_deploy(capsys, monkeypatch, house)
    [record] = (tmp_path / "cache" / "prism" / "deployed").iterdir()
    msg = f"bundle {digest} is not deployed; run prism remote deploy --site site.yaml"
    assert _submit(capsys) == (
        3,
        {
            "error": {
                "kind": "missing_dependency",
                "message": msg,
                "rank": None,
                "details": [{"loc": "install.bin", "msg": msg}],
            }
        },
    )
    record.unlink()
    record.mkdir()
    other = "laptop2/campaigns/q1"
    want: tuple[int, dict[str, Any]] = (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": f"cannot read {record}: Is a directory",
                "rank": None,
                "details": [],
            }
        },
    )
    assert _submit(capsys, campaign=other) == want
    assert not (tmp_path / other).exists()
    path = tmp_path / DIR / "campaign.json"
    before = path.read_bytes()
    assert _status(capsys) == want
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("fault", "number", "reason"),
    [
        pytest.param(
            "probe", errno.ENOENT, "No such file or directory", id="probe-enoent"
        ),
        pytest.param("probe", errno.EIO, "Input/output error", id="probe-eio"),
        pytest.param(
            "dir", errno.ENOENT, "No such file or directory", id="package-dir"
        ),
    ],
)
def test_a_package_this_host_cannot_read_is_an_io_error(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    number: int,
    reason: str,
) -> None:
    """Before the first job goes out, status and submit name an unreadable
    packaged probe or a package dir lost during hashing, without writing a
    campaign.json. The test stubs the probe until it plants the fault. The
    probe faults stop the real probe at its read of `probe.sh`, and the
    package-dir fault keeps the stub because only the walk matters there."""
    house = _deploy_site(tmp_path, monkeypatch)
    with monkeypatch.context() as patched:
        _probe_libc(patched, "2.28")
        digest = _stub_deploy(capsys, monkeypatch, house)
        msg = (
            f"bundle {digest} is not deployed; run prism remote deploy --site site.yaml"
        )
        assert _submit(capsys) == (
            3,
            {
                "error": {
                    "kind": "missing_dependency",
                    "message": msg,
                    "rank": None,
                    "details": [{"loc": "install.bin", "msg": msg}],
                }
            },
        )
    local = tmp_path / DIR / "campaign.json"
    before = local.read_bytes()
    package = Path(prism_bench.__file__).parent
    path = package / ("dashboard" if fault == "dir" else "remote/scripts/probe.sh")
    opening, listing = Path.open, Path.iterdir

    def unread(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self == path and "r" in mode:
            raise OSError(number, os.strerror(number), str(self))
        return opening(self, mode, *args, **kwargs)

    def vanished(self: Path) -> Iterator[Path]:
        if self == path:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(self))
        return listing(self)

    if fault == "dir":
        _probe_libc(monkeypatch, "2.28")
        monkeypatch.setattr(Path, "iterdir", vanished)
    else:
        monkeypatch.setattr(Path, "open", unread)
    want: tuple[int, dict[str, Any]] = (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": f"cannot read {path}: {reason}",
                "rank": None,
                "details": [],
            }
        },
    )
    polled = _status(capsys)
    assert local.read_bytes() == before
    other = "laptop2/campaigns/q1"
    submitted = _submit(capsys, campaign=other)
    assert not (tmp_path / other).exists()
    assert (polled, submitted) == (want, want)


@pytest.mark.parametrize(
    ("argv", "state"),
    [
        pytest.param(argv, state, id=f"{argv[1]}-{state}")
        for argv in (
            _SUBMIT_ARGV,
            ["remote", "status"],
            ["remote", "fetch"],
            ["remote", "cancel"],
            ["remote", "follow"],
        )
        for state in ("missing", "invalid")
        if (argv[1], state) != ("submit", "missing")
    ],
)
def test_a_missing_or_invalid_campaign_json_is_a_validation_error(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    state: str,
) -> None:
    """The campaign dir holds no campaign.json (`missing`), which only a first
    submit expects, or one that is UTF-8 text but not a `prism.campaign/v1`
    document (`invalid`). Neither is an I/O failure, so the command exits 2 with
    `validation`, at `--campaign` for a missing file and at `campaign` for an
    invalid one."""
    path = _seed_campaign(tmp_path).resolve()
    if state == "missing":
        path.unlink()
    else:
        path.write_text('{"schema": "x"}\n')
    code = cli.main([*argv, "--campaign", str(path.parent), "--json"])
    errors = {
        "missing": (
            f"no campaign at {path.parent}",
            {"loc": "--campaign", "msg": f"{path} does not exist"},
        ),
        "invalid": (
            "campaign.json is invalid",
            {"loc": "campaign", "msg": f"{path} is not a prism.campaign/v1 document"},
        ),
    }
    message, detail = errors[state]
    assert (code, json.loads(capsys.readouterr().out)["error"]) == (
        2,
        {"kind": "validation", "message": message, "rank": None, "details": [detail]},
    )


def test_a_skipped_fsync_in_the_record_of_a_step_warns_and_the_submit_goes_on(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The open of the campaign dir for the fsync of the campaign.json that
    records the canary's step, once the step took the canary, raises
    `PermissionError`. The canary went out under a claim that a crash keeps,
    so the submit prints the warning that `write_record` prints in place of
    that fsync and exits 0."""
    directory = (tmp_path / DIR).resolve()
    record = campaign_module._Release.record

    def recorded(self: Any) -> Any:
        with monkeypatch.context() as patch:
            _fail_dir_sync(patch, directory, "open")
            return record(self)

    monkeypatch.setattr(campaign_module._Release, "record", recorded)
    code = cli.main([*_SUBMIT_ARGV, "--campaign", DIR, "--json"])
    path = directory / "campaign.json"
    words = f"cannot fsync {directory}: Permission denied, so {path} may not survive"
    assert (code, capsys.readouterr().err, (fake / "sbatch.count").read_text()) == (
        0,
        f"prism: warning: {words} a crash\n",
        "x\n",
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write a dir of mode 0555")
def test_a_first_submit_fsyncs_no_dir_above_the_dirs_this_user_may_write_in(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The campaign dir `ro/own/q1` sits below `own`, a dir this user owns, in
    `ro`, a dir this user may not write, as a home dir in /home. No PRISM
    command of this user could have created `own`, so the first submit fsyncs
    the parents of `q1` and of nothing above `own`: it never opens `ro`, whose
    open for an fsync would raise `PermissionError` here, and its canary goes
    out."""
    ro = tmp_path / "ro"
    (ro / "own").mkdir(parents=True)
    _fail_dir_sync(monkeypatch, ro, "open")
    ro.chmod(0o555)
    try:
        code = _submit(capsys, campaign="ro/own/q1")[0]
    finally:
        ro.chmod(0o755)
    assert (code, (fake / "sbatch.count").read_text()) == (0, "x\n")


@pytest.mark.parametrize("step", [1, -1], ids=["higher", "lower"])
def test_a_first_submit_fsyncs_no_dir_above_a_device_boundary(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    step: int,
) -> None:
    """Every write check passes, so each dir above `tmp_path` is a writable
    ancestor. The parent of `tmp_path` reads as a dir on another device, whose
    number is one above (`higher`) or one below (`lower`) that of `tmp_path`, as
    /home does for a home dir that autofs mounts there. The fsync of that
    parent, and of each dir above it, fails with EIO, matched by its real device
    and inode. `tmp_path` is then the root of its device, which no mkdir makes,
    so the first submit fsyncs the parents of the dirs below `tmp_path` and no
    dir above `tmp_path`, and its canary goes out. When the laptop releases the
    canary to its step, a crash of the OS would keep, by the crash model of
    `_after_a_crash`, the path from `tmp_path` to campaign.json and the canary
    claimed there at attempt 1."""
    boundary = tmp_path.parent
    access, real_stat = os.access, os.stat

    def writable(path: Any, mode: int, **kwargs: Any) -> bool:
        return mode == os.W_OK or access(path, mode, **kwargs)

    def moved(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        st = real_stat(path, *args, **kwargs)
        if isinstance(path, int) or Path(os.fsdecode(path)) != boundary:
            return st
        return os.stat_result((st.st_mode, st.st_ino, st.st_dev + step, *tuple(st)[3:]))

    monkeypatch.setattr(os, "access", writable)
    kept = _after_a_crash(monkeypatch, tmp_path)
    claims = _claims_at_first_release(monkeypatch, kept, tmp_path / DIR)
    for above in tmp_path.parents:
        _fail_dir_sync(monkeypatch, above, "fsync")
    monkeypatch.setattr(os, "stat", moved)
    code = _submit(capsys)[0]
    count = fake / "sbatch.count"
    assert (code, count.read_text() if count.exists() else None, claims) == (
        0,
        "x\n",
        [[(CANARY_ID, 1, [1]), (PLAN_IDS[0], 0, []), (PLAN_IDS[1], 0, [])]],
    )


@pytest.mark.parametrize("which", ["campaign", "parent"])
def test_a_first_submit_names_a_dir_on_its_path_whose_stat_fails(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    which: str,
) -> None:
    """The stat that gives the device of the new campaign dir of a first submit
    (`campaign`), or of its parent (`parent`), fails with EIO. The submit exits
    4 with `io_error` naming that dir, before it writes a campaign.json."""
    directory = (tmp_path / DIR).resolve()
    failed = directory if which == "campaign" else directory.parent
    real_stat = os.stat

    def failing(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if not isinstance(path, int) and Path(os.fsdecode(path)) == failed:
            raise OSError(errno.EIO, "Input/output error", str(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", failing)
    code, doc = _submit(capsys)
    words = f"cannot stat {failed}: Input/output error"
    assert (code, doc["error"], (directory / "campaign.json").exists()) == (
        4,
        {"kind": "io_error", "message": words, "rank": None, "details": []},
        False,
    )


@pytest.mark.parametrize("writable", [False, True], ids=["unwritable", "writable"])
def test_a_submit_stats_its_campaign_dir_only_when_this_user_may_write_its_parent(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    writable: bool,
) -> None:
    """The campaign dir `q1` exists, as on a rerun, and within `_make_dir`, each
    stat of `q1` after the mkdir of it raises EIO. When this user may not write
    `tmp_path`, its parent (`unwritable`), the submit fsyncs no dir and makes no
    such stat, so its canary goes out. When this user may (`writable`), the
    submit reads the device of `q1` to bound its fsyncs, so it exits 4 with
    `io_error` naming `q1` and sends no job."""
    directory = (tmp_path / "q1").resolve()
    directory.mkdir()
    access, real_stat = os.access, os.stat
    mkdir, make_dir = Path.mkdir, campaign_module._make_dir
    walking, armed = [False], [False]

    def checked(path: Any, mode: int, **kwargs: Any) -> bool:
        if mode == os.W_OK and Path(path) == tmp_path:
            return writable
        return access(path, mode, **kwargs)

    def walked(path: Path) -> None:
        walking[0] = True
        try:
            make_dir(path)
        finally:
            walking[0] = armed[0] = False

    def making(self: Path, *args: Any, **kwargs: Any) -> None:
        mkdir(self, *args, **kwargs)
        armed[0] = walking[0] and self == directory

    def failing(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        named = not isinstance(path, int) and Path(os.fsdecode(path)) == directory
        if armed[0] and named:
            raise OSError(errno.EIO, "Input/output error", str(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "access", checked)
    monkeypatch.setattr(campaign_module, "_make_dir", walked)
    monkeypatch.setattr(Path, "mkdir", making)
    monkeypatch.setattr(os, "stat", failing)
    code, doc = _submit(capsys, campaign="q1")
    words = f"cannot stat {directory}: Input/output error"
    error: dict[str, Any] = {
        "kind": "io_error",
        "message": words,
        "rank": None,
        "details": [],
    }
    assert (code, doc.get("error"), (fake / "sbatch.count").exists()) == (
        (4, error, False) if writable else (0, None, True)
    )


def test_no_job_goes_out_when_the_parent_of_a_recreated_campaign_dir_is_unsynced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The campaign dir `c` is gone when the write that would release job a
    starts, so `publish_file` creates it again, but the open of `tmp_path` for
    the fsync that keeps the name of `c` raises `PermissionError`, as in a dir
    that this user may write but not read. A crash of the OS could lose `c` and
    the claim in it, so `_Release.ready` releases no job, and its error holds
    the words of the warning that `write_record` prints in place of that fsync,
    and only those, since the fsync of `c` after the rename succeeded. It
    prints no warning."""
    path = tmp_path / "c" / "campaign.json"
    campaign = _campaign(_job("a" * 12), _job("b" * 12))
    _fail_dir_sync(monkeypatch, tmp_path, "open")
    release = campaign_module._Release(campaign, list(campaign.jobs), path, 60, 60)
    sent = release.ready()
    words = (
        f"cannot fsync {tmp_path}: Permission denied, so {tmp_path / 'c'} may not "
        "survive a crash"
    )
    assert (sent, str(release.error), path.is_file(), capsys.readouterr().err) == (
        False,
        words,
        True,
        "",
    )


@pytest.mark.parametrize("cut", [False, True], ids=["first", "after-a-cut-rebuild"])
def test_a_rebuild_makes_its_new_dirs_durable(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    cut: bool,
) -> None:
    """A status that rebuilds the campaign from the cluster into the new dir
    `rebuilt/q1` fsyncs the parent of each dir on that path, so that once it
    returns, a crash of the OS would keep, by the crash model of
    `_after_a_crash`, the path from `tmp_path` to the campaign.json it wrote,
    which a later submit records its claims in. So does a rebuild after one
    that exited 4 and left the dirs without campaign.json, because the open of
    `tmp_path` for the fsync that keeps the name of `rebuilt` raised
    `PermissionError` (`after-a-cut-rebuild`)."""
    assert _submit(capsys)[0] == 0
    if cut:
        argv = ["remote", "status", "--campaign", "rebuilt/q1", "--site", "site.yaml"]
        with monkeypatch.context() as patch:
            _fail_dir_sync(patch, tmp_path, "open")
            assert cli.main([*argv, "--json"]) == 4
        capsys.readouterr()
    kept = _after_a_crash(monkeypatch, tmp_path)
    _rebuilt(capsys, "rebuilt")
    data = kept(tmp_path / "rebuilt" / "q1").get("campaign.json")
    doc = None if data is None else Campaign.model_validate_json(data)
    jobs = None if doc is None else [(j.job_id, j.attempt) for j in doc.jobs]
    assert jobs == [(CANARY_ID, 1), (PLAN_IDS[0], 0), (PLAN_IDS[1], 0)]


def test_each_release_records_the_lines_that_arrived_before_it(tmp_path: Path) -> None:
    """The release of job b writes campaign.json with the `submitted` line of job
    a that arrived after a's release, so a holds its handle and b its claim."""
    a, b = "a" * 12, "b" * 12
    path = tmp_path / "campaign.json"
    campaign = _campaign(_job(a), _job(b))
    release = campaign_module._Release(campaign, list(campaign.jobs), path, 60, 60)
    assert release.ready()
    release.line(f"submitted {a} 1 1001".encode())
    assert release.ready()
    doc = Campaign.model_validate_json(path.read_bytes())
    assert [(j.job_id, j.state, j.attempt, j.claimed, j.handle) for j in doc.jobs] == [
        (a, "submitted", 1, [1], "1001"),
        (b, "submitted", 1, [1], None),
    ]


def test_no_job_goes_out_after_the_record_of_its_step(tmp_path: Path) -> None:
    """Once `record` has written a step's campaign, a ready line of that step
    releases no job and leaves campaign.json as `record` wrote it, byte for
    byte."""
    path = tmp_path / "campaign.json"
    campaign = _campaign(_job("a" * 12), _job("b" * 12))
    release = campaign_module._Release(campaign, list(campaign.jobs), path, 60, 60)
    assert release.ready()
    release.record()
    recorded = path.read_bytes()
    assert (release.ready(), path.read_bytes()) == (False, recorded)


@pytest.mark.parametrize(
    ("timeout_s", "want"),
    [
        pytest.param(60, ((True, True), [[1], [1]]), id="in-time"),
        pytest.param(20, ((False, False), None), id="first-past-the-timeout"),
        pytest.param(30, ((True, False), [[1], []]), id="later-past-the-timeout"),
    ],
)
def test_no_job_goes_out_once_the_step_timeout_has_passed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timeout_s: int,
    want: tuple[tuple[bool, bool], list[list[int]] | None],
) -> None:
    """A clock that reads 20 s later at each look puts the first ready line of
    a step 20 s after its releases began and the second 40 s after. A job goes
    out only before the step's timeout, the first job too, which no budget
    holds back, and a later job within the budget of 60 s too: under a timeout
    of 60 s both jobs go out, under 20 s neither does and no campaign.json is
    written, and under 30 s job a goes out and job b does not."""
    monkeypatch.setattr(campaign_module, "time", _SteppedClock(20))
    path = tmp_path / "campaign.json"
    campaign = _campaign(_job("a" * 12), _job("b" * 12))
    release = campaign_module._Release(
        campaign, list(campaign.jobs), path, 60, timeout_s
    )
    sent = (release.ready(), release.ready())
    claimed = None
    if path.exists():
        doc = Campaign.model_validate_json(path.read_bytes())
        claimed = [j.claimed for j in doc.jobs]
    assert (sent, claimed) == want


# A submit step for the controls of a step's kill below. After `staged` and a
# ready line, at each `next` it reads it adds a line to the file "$1", prints job
# "$2"'s answer and a ready line in one write, and sleeps until it is killed.
_KILLED_STEP = """\
main() {
  echo '@@prism@@ begin'
  printf 'staged\\n@@prism@@ ready\\n'
  while read -r line && [ "$line" = next ]; do
    echo next >>"$1"
    printf 'submitted %s 1 2001\\n@@prism@@ ready\\n' "$2"
    sleep 30
  done
}
main "$@"
"""


def _run_killed_step(
    tmp_path: Path, ready: Callable[[], bool], on_line: Callable[[bytes], None]
) -> None:
    """Run `_KILLED_STEP` for job `"a" * 12` under `via: local` with a timeout of
    10 s, `on_line`, and `ready` as its release, and its `next` lines added to
    `tmp_path / "got"`."""
    args = [str(tmp_path / "got"), "a" * 12]
    access = LocalAccess(via="local")
    run_step(access, "submit", _KILLED_STEP, args, 10, on_line=on_line, release=ready)


@pytest.mark.parametrize(
    ("at", "b_claimed"),
    [
        pytest.param("answer", [], id="before-the-release-of-b"),
        pytest.param("write", [1], id="while-the-release-of-b-writes"),
    ],
)
def test_a_stop_ends_the_releases_of_its_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at: str, b_claimed: list[int]
) -> None:
    """Ctrl-C lands in a submit step after the laptop sent it job a, and the
    thread that reads the step's output goes on only once the step's process
    group is killed. When the stop landed at a's answer, before the release of
    job b, b's ready line, already in the pipe, releases nothing, so b stays
    unclaimed. When it landed while the release of b wrote campaign.json, that
    write completes and lists b claimed, though the step read only the `next`
    line of a. The step's wait raises KeyboardInterrupt once the stop lands, as
    Ctrl-C does there, so no signal is sent and the case holds however the
    suite was started. The kill returns only once that thread has read the
    rest of the step's output, so b's ready line is read after the kill and
    before the code that called the kill goes on."""
    a, b = "a" * 12, "b" * 12
    path = tmp_path / "campaign.json"
    campaign = _campaign(_job(a), _job(b))
    release = campaign_module._Release(campaign, list(campaign.jobs), path, 60, 60)
    stopped, killed = threading.Event(), threading.Event()
    reader: list[threading.Thread] = []
    kill, write = remote_exec._kill_group, campaign_module._published

    def stop() -> None:
        stopped.set()
        killed.wait(10)

    def line(text: bytes) -> None:
        reader[:] = [threading.current_thread()]
        if at == "answer" and text.startswith(b"submitted"):
            stop()
        release.line(text)

    def writing(new: Campaign, to: Path) -> list[str]:
        if at == "write" and new.jobs[1].claimed and not killed.is_set():
            stop()
        return write(new, to)

    def interrupted(
        proc: subprocess.Popen[bytes],
        readers: list[threading.Thread],
        deadline: float,
        killing: threading.Event,
    ) -> tuple[int, bool]:
        assert stopped.wait(10)
        raise KeyboardInterrupt

    def killing(proc: subprocess.Popen[bytes]) -> None:
        kill(proc)
        killed.set()
        reader[0].join(10)

    monkeypatch.setattr(remote_exec, "_wait", interrupted)
    monkeypatch.setattr(remote_exec, "_kill_group", killing)
    monkeypatch.setattr(campaign_module, "_published", writing)
    with pytest.raises(KeyboardInterrupt):
        _run_killed_step(tmp_path, release.ready, line)
    local = release.record()[0]
    assert (
        [(j.claimed, j.handle) for j in local.jobs],
        (tmp_path / "got").read_text(),
    ) == ([([1], "2001"), (b_claimed, None)], "next\n")


def test_the_deadline_of_a_step_ends_its_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The deadline of a submit step passes while the thread that reads its
    output is on the line before its first ready line, and that thread goes on
    only once the step's process group is killed. The ready line, already in
    the pipe, then releases no job, though no budget holds back a step's first
    job, so neither job is claimed and the step read no `next` line. The test
    ends the step's wait once the reader is on that line, as the deadline
    would. The kill returns only once the reader has read the rest of the
    step's output, so the ready line is read after the kill and before the
    code that called the kill goes on."""
    path = tmp_path / "campaign.json"
    campaign = _campaign(_job("a" * 12), _job("b" * 12))
    release = campaign_module._Release(campaign, list(campaign.jobs), path, 0, 60)
    killed, due = threading.Event(), threading.Event()
    reader: list[threading.Thread] = []
    kill, wait = remote_exec._kill_group, remote_exec._wait

    def line(text: bytes) -> None:
        reader[:] = [threading.current_thread()]
        if text == b"staged":
            due.set()
            killed.wait(10)
        release.line(text)

    def ended(
        proc: subprocess.Popen[bytes],
        readers: list[threading.Thread],
        deadline: float,
        killing: threading.Event,
    ) -> tuple[int, bool]:
        due.wait(10)
        return wait(proc, readers, time.monotonic(), killing)

    def killing(proc: subprocess.Popen[bytes]) -> None:
        kill(proc)
        killed.set()
        reader[0].join(10)

    monkeypatch.setattr(remote_exec, "_wait", ended)
    monkeypatch.setattr(remote_exec, "_kill_group", killing)
    with pytest.raises(StepTimeout):
        _run_killed_step(tmp_path, release.ready, line)
    local = release.record()[0]
    assert ([j.claimed for j in local.jobs], (tmp_path / "got").exists()) == (
        [[], []],
        False,
    )


def test_each_wait_of_a_step_for_its_next_line_is_bounded_by_the_access_timeout(
    fake: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step bounds each of its waits for the laptop's next line by
    `access.timeout_s`, through timeout(1): sent both plan jobs under a timeout
    of 45 s, it waits three times, before each job and before its end, each
    with a bound of 45 s. A stub of timeout(1) first on PATH logs its argv and
    runs the command without the bound."""
    log = tmp_path / "timeout.log"
    _stub(tmp_path / "bound", "timeout", f'echo "$*" >>"{log}"\nshift\nexec "$@"\n')
    monkeypatch.setenv("PATH", f"{tmp_path / 'bound'}:{os.environ['PATH']}")
    out, _, _ = _one_step(tmp_path, monkeypatch, timeout_s=45)
    assert (out, log.read_text().splitlines()) == (
        [f"submitted {PLAN_IDS[0]} 1 1001", f"submitted {PLAN_IDS[1]} 1 1002"],
        ["45 head -n 1"] * 3,
    )


# Prints its args and the fds below 256 that are open in this process and are
# pipes.
_PIPE_FDS = """\
import os, stat, sys

def is_pipe(fd):
    try:
        return stat.S_ISFIFO(os.fstat(fd).st_mode)
    except OSError:
        return False

print(*sys.argv[1:], [fd for fd in range(256) if is_pipe(fd)])
"""


def test_begin_the_jobs_and_the_stop_of_a_step_hold_no_pipe_of_the_laptop(
    fake: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step runs begin, each job, and the stop with stdin from /dev/null, so no
    command in them, or a process one leaves running, can read the laptop's next
    line or hold the step's stdin open. In a first step that preflights and
    submits both plan jobs on a stub PRISM, stubs of sbatch and ls first on PATH
    log their first arg and the fds open in them that are pipes: begin's two
    preflights, whose stderr is the pipe the step reads it through, the two
    submits, and the stop's `ls -di`, which finds the owner file still the file
    of its claim. None holds a pipe of the laptop."""
    log = tmp_path / "pipes.log"
    lister = tmp_path / "pipes.py"
    lister.write_text(_PIPE_FDS)
    stubs = tmp_path / "pipes"
    logged = f'"{sys.executable}" "{lister}" "$1" >>"{log}"'
    _stub(stubs, "sbatch", f'{logged}\nexec "{FAKESLURM / "sbatch"}" "$@"\n')
    ls = shutil.which("ls")
    _stub(stubs, "ls", f'if [ "$1" = -di ]; then {logged}; fi\nexec "{ls}" "$@"\n')
    monkeypatch.setenv("PATH", f"{stubs}:{os.environ['PATH']}")
    version = f'[ "$1" != --version ] || echo "prism {prism_bench.__version__}"\n'
    bin_ = _stub(tmp_path / "bin", "prism", version)
    out, _, _ = _one_step(
        tmp_path, monkeypatch, preflight=True, stage=True, install={"bin": str(bin_)}
    )
    assert (out, log.read_text().splitlines()) == (
        [f"submitted {PLAN_IDS[0]} 1 1001", f"submitted {PLAN_IDS[1]} 1 1002"],
        [
            "--test-only [2]",
            "--test-only [2]",
            "--parsable []",
            "--parsable []",
            "-di []",
        ],
    )


@_SLOW
def test_a_step_waits_out_a_release_whose_record_takes_1_5_s(
    fake: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step keeps waiting for its next line while the laptop writes the
    campaign.json that releases a job, also when that write takes 1.5 s, as an
    fsync on a slow disk can: the laptop's first write returns 1.5 s after the
    step's ready line arrived, and the step still claims and submits both plan
    jobs. It runs in the integration step, because it waits 1.5 s."""
    write = campaign_module._published
    writes: list[Path] = []

    def slow(campaign: Campaign, path: Path) -> list[str]:
        if not writes:
            time.sleep(1.5)
        writes.append(path)
        return write(campaign, path)

    monkeypatch.setattr(campaign_module, "_published", slow)
    out, _, local = _one_step(tmp_path, monkeypatch, timeout_s=30)
    assert (out, [(j.state, j.attempt, j.handle) for j in local.jobs[1:]]) == (
        [f"submitted {PLAN_IDS[0]} 1 1001", f"submitted {PLAN_IDS[1]} 1 1002"],
        [("submitted", 1, "1001"), ("submitted", 1, "1002")],
    )


def test_step_skips_a_claimed_attempt(
    fake: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An attempt dir that already exists is a claim, so the step prints `claimed`
    for that job without calling sbatch and claims and submits the next one, and
    the laptop records the claimed job at that attempt with no handle."""
    remote = tmp_path / "w" / "campaigns" / "q1"
    (remote / "jobs" / PLAN_IDS[0] / "attempts" / "1").mkdir(parents=True)
    out, _, local = _one_step(tmp_path, monkeypatch)
    assert (
        out,
        (fake / "sbatch.count").read_text(),
        [(j.state, j.attempt, j.handle) for j in local.jobs[1:]],
    ) == (
        [f"claimed {PLAN_IDS[0]} 1", f"submitted {PLAN_IDS[1]} 1 1001"],
        "x\n",
        [("submitted", 1, None), ("submitted", 1, "1001")],
    )


def test_submitted_lists_only_the_attempts_the_scheduler_took() -> None:
    """A `submitted` line adds its attempt to the job's `submitted` list, and a
    `rejected` or `claimed` line moves the job to its next attempt without adding
    it. A newer attempt that status finds with a handle joins the list."""
    one, two, three = _job("a" * 12), _job("b" * 12), _job("c" * 12)
    campaign = _campaign(one, two, three)
    lines = [
        f"submitted {'a' * 12} 1 8812345".encode(),
        f"rejected {'b' * 12} 1 no nodes".encode(),
        f"claimed {'c' * 12} 1".encode(),
    ]
    jobs = list(campaign.jobs)
    local, _, _, _ = campaign_module._after_step(campaign, jobs, lines, jobs)
    assert [(j.attempt, j.submitted) for j in local.jobs] == [
        (1, [1]),
        (1, None),
        (1, None),
    ]
    snapshot = Snapshot(NOW, [], {"a" * 12: {2: Attempt(handle="8812346")}})
    assert reconcile(local, snapshot).jobs[0].submitted == [1, 2]


@pytest.mark.parametrize(
    ("sent", "lines", "want", "left"),
    [
        pytest.param("", [], [(1, [1], None)] * 3, "abc", id="none-sent"),
        pytest.param(
            "a",
            [],
            [(2, [1, 2], None), (1, [1], None), (1, [1], None)],
            "bc",
            id="sent",
        ),
        pytest.param(
            "abc",
            [
                f"submitted {'a' * 12} 2 8812345".encode(),
                f"rejected {'b' * 12} 2 no nodes".encode(),
                f"claimed {'c' * 12} 2".encode(),
            ],
            [(2, [1, 2], "8812345"), (2, [1, 2], None), (2, [1, 2], None)],
            "",
            id="answered",
        ),
        pytest.param(
            "ab",
            [
                f"submitted {'a' * 12} 2 8812345".encode(),
                f"unclaimed {'b' * 12} 2".encode(),
            ],
            [(2, [1, 2], "8812345"), (1, [1], None), (1, [1], None)],
            "bc",
            id="unclaimed",
        ),
    ],
)
def test_each_job_sent_to_a_step_lists_its_attempt_in_claimed(
    sent: str,
    lines: list[bytes],
    want: list[tuple[int, list[int], str | None]],
    left: str,
) -> None:
    """Each job the laptop sent a step moves to its next attempt and lists it in
    `claimed`, whether or not a line of the step names it, as a job whose step
    ended before its answer arrived. A `submitted` line gives its handle, and a
    job whose `unclaimed` line says that the step did not claim the attempt,
    like a job the laptop never sent, keeps its attempt and its list, and stays
    among the jobs left."""
    jobs = [_job(c * 12, attempt=1, claimed=[1]) for c in "abc"]
    local, rest, _, _ = campaign_module._after_step(
        _campaign(*jobs), jobs, lines, [j for j in jobs if j.job_id[0] in sent]
    )
    assert (
        [(j.attempt, j.claimed, j.handle) for j in local.jobs],
        "".join(j.job_id[0] for j in rest),
    ) == (want, left)


def test_an_attempt_listed_before_its_line_arrives_is_listed_once() -> None:
    """A job that a step's record lists at attempt 2 while it stays at attempt 1,
    as a rebuild from the copy does, and that the next step then takes at
    attempt 2, lists attempt 2 in `claimed` once."""
    jobs = [_job(attempt=1, claimed=[1, 2])]
    lines = [f"submitted {JOB} 2 8812345".encode()]
    local, _, _, _ = campaign_module._after_step(_campaign(*jobs), jobs, lines, jobs)
    assert [(j.attempt, j.claimed) for j in local.jobs] == [(2, [1, 2])]


_PLANNED: tuple[str, int, list[int]] = ("planned", 0, [])
_SENT: tuple[str, int, list[int]] = ("submitted", 1, [1])


@pytest.mark.parametrize("via", ["local", "command"])
@pytest.mark.parametrize(
    ("end", "code"),
    [
        pytest.param(StepCut("submit"), 4, id="cut"),
        pytest.param(StepTimeout("submit", 60), 4, id="timeout"),
        pytest.param(KeyboardInterrupt(), 130, id="interrupt"),
        pytest.param(
            ScenarioError(ErrorKind.IO_ERROR, "the remote step submit failed"),
            4,
            id="error",
        ),
        pytest.param(
            Unreachable([{"loc": "access", "msg": "Broken pipe"}], transient=True),
            3,
            id="unreachable",
        ),
    ],
)
def test_a_job_sent_to_a_step_stays_claimed_however_the_step_ends(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    via: str,
    end: BaseException,
    code: int,
) -> None:
    """The submit step of plan jobs a and b ends while a, the job the laptop sent
    it, has no answer, cut off, at its timeout, on Ctrl-C, on a framed error, or
    with the access command's own error. Campaign.json lists both jobs planned
    when the step starts, so nothing is written before its ready line, and lists
    a claimed at attempt 1 when the laptop sends it, under `via: local` and `via:
    command` alike. The step's end keeps that record, and b, which the laptop
    never sent, stays planned."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    if via == "command":
        workdir = str(tmp_path / "w")
        _write_site(
            tmp_path, access={"via": "command", "exec": ["env"], "workdir": workdir}
        )
    path = tmp_path / DIR / "campaign.json"
    seen: list[list[tuple[str, int, list[int]]]] = []

    def recorded() -> None:
        local = Campaign.model_validate_json(path.read_text())
        seen.append([(j.state, j.attempt, j.claimed) for j in local.jobs[1:]])

    def step(access: Access, name: str, *args: Any, **kwargs: Any) -> StepResult:
        if name != "submit":
            return run_step(access, name, *args, **kwargs)
        recorded()
        assert kwargs["release"]()
        recorded()
        raise end

    monkeypatch.setattr(campaign_module, "run_step", step)
    argv = ["remote", "submit", "--site", "site.yaml", "--plan", "plan.yaml"]
    got = cli.main([*argv, "--campaign", DIR, "--max-node-hours", "10", "--json"])
    capsys.readouterr()
    recorded()
    assert (got, seen) == (
        code,
        [[_PLANNED, _PLANNED], [_SENT, _PLANNED], [_SENT, _PLANNED]],
    )


@pytest.mark.parametrize(
    ("said", "end", "jobs"),
    [
        pytest.param(
            [f"submitted {PLAN_IDS[0]} 1 2001", "ready"],
            StepCut("submit"),
            [("submitted", 1, "2001"), ("submitted", 1, None)],
            id="cut-after-a-job",
        ),
        pytest.param(
            [f"unclaimed {PLAN_IDS[0]} 1"],
            ScenarioError(ErrorKind.IO_ERROR, "the remote step submit failed"),
            [("planned", 0, None), ("planned", 0, None)],
            id="unclaimed",
        ),
    ],
)
def test_only_a_jobs_own_lines_narrow_the_record_of_its_claim(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    said: list[str],
    end: BaseException,
    jobs: list[tuple[str, int, str | None]],
) -> None:
    """After the laptop sent plan job a, the step's lines for a arrive, then its
    ready line, after which the laptop sends b, and the step is cut: a keeps the
    handle of its `submitted` line, and b stays claimed at attempt 1 with no
    handle. When a's `unclaimed` line arrives instead, as when the mkdir of its
    claim failed, before the error that ends the step, the record drops a's
    claim."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)

    def step(access: Access, name: str, *args: Any, **kwargs: Any) -> StepResult:
        if name != "submit":
            return run_step(access, name, *args, **kwargs)
        assert kwargs["release"]()
        for line in said:
            if line == "ready":
                assert kwargs["release"]()
            else:
                kwargs["on_line"](line.encode())
        raise end

    monkeypatch.setattr(campaign_module, "run_step", step)
    argv = ["remote", "submit", "--site", "site.yaml", "--plan", "plan.yaml"]
    assert cli.main([*argv, "--campaign", DIR, "--max-node-hours", "10", "--json"])
    capsys.readouterr()
    local = Campaign.model_validate_json((tmp_path / DIR / "campaign.json").read_text())
    assert [(j.state, j.attempt, j.handle) for j in local.jobs[1:]] == jobs


def test_submitted_gains_each_attempt_a_poll_finds_sent() -> None:
    """A poll adds to `submitted` each attempt whose `handle`, `started`, or
    `exit_code` marker it reads, older ones too, such as the attempt that a hung
    submit step sent after a retry, and no attempt dir that holds only the claim
    or a `cancel` marker."""
    job = _job(state="submitted", attempt=5, handle="1005", submitted=[5])
    attempts = {
        1: Attempt(started="1001"),
        2: Attempt(),
        3: Attempt(exit_code=143),
        4: Attempt(cancel=True),
        5: Attempt(handle="1005"),
    }
    snapshot = Snapshot(NOW, [], {JOB: attempts})
    assert reconcile(_campaign(job), snapshot).jobs[0].submitted == [1, 3, 5]


@pytest.mark.parametrize("ledger", [[], None], ids=["new", "earlier-prism"])
def test_an_adopted_attempt_stays_submitted_after_a_purge(
    ledger: list[int] | None,
) -> None:
    """Attempt 1 went to a step that timed out after sbatch queued it, so the job
    is ambiguous with no handle. A poll adopts the one live run tagged with its
    job id and lists attempt 1 in `submitted`, also when an earlier PRISM's
    campaign.json left the list null. A purge then empties the queue and the
    attempt dirs, which leaves the job planned at attempt 1, and the retry's
    answer lists attempt 2 beside attempt 1, so the report reads attempt 1 as
    submitted and gone, not as never sent."""
    job = _job(state="ambiguous", attempt=1, submitted=ledger)
    queue = [QueueEntry("2002", "pending", JOB, NONCE)]
    adopted = reconcile(_campaign(job), Snapshot(NOW, queue, {JOB: {1: Attempt()}}))
    purged = reconcile(adopted, Snapshot(NOW + 600, [], {}))
    retried = campaign_module._resubmitted(purged, purged.jobs, {JOB: "2003"}, {})
    (a,), (p,), (r,) = adopted.jobs, purged.jobs, retried.jobs
    outcome = classify(
        r.model_copy(update={"state": "succeeded"}), 1, AttemptMarkers(), None
    )
    assert (
        (a.state, a.handle, a.submitted),
        (p.state, p.attempt),
        r.submitted,
        outcome,
    ) == (
        ("submitted", "2002", [1]),
        ("planned", 1),
        [1, 2],
        (
            "incomplete",
            (
                "evidence missing: the attempt was submitted but left no marker, so"
                " it may have run"
            ),
        ),
    )


@pytest.mark.parametrize(
    ("older", "submitted", "pending"),
    [
        pytest.param(Attempt(), [], ([], [1]), id="unresolved"),
        pytest.param(Attempt(live=True), [], ([1], []), id="submitting"),
        pytest.param(Attempt(refused=True), [2], ([], []), id="refused"),
        pytest.param(Attempt(fenced=True), [2], ([], []), id="fenced"),
        pytest.param(Attempt(started="2009"), [1, 2], ([], []), id="own-run"),
    ],
)
def test_an_adopted_run_counts_for_the_newest_attempt_only_when_no_older_call_waits(
    older: Attempt, submitted: list[int], pending: tuple[list[int], list[int]]
) -> None:
    """Attempt 2 of a job has no handle marker, and a poll adopts run 2001, the
    one live run tagged with its job id, by row 8. While attempt 1's scheduler
    call has no answer, as when attempt 1 holds no marker and no ledger lists
    it, or its submit step still runs, 2001 may be attempt 1's run, so
    `submitted` does not list attempt 2. Once attempt 1 is refused, fenced, or
    names its own run, it does."""
    job = _job(state="ambiguous", attempt=2, submitted=[])
    queue = [QueueEntry("2001", "pending", JOB, NONCE)]
    attempts = {1: older, 2: Attempt()}
    (got,) = reconcile(_campaign(job), Snapshot(NOW, queue, {JOB: attempts})).jobs
    assert (
        (got.state, got.handle),
        got.submitted,
        (got.submitting, got.unresolved),
    ) == (("submitted", "2001"), submitted, pending)


def test_refused_lists_each_attempt_whose_scheduler_call_failed() -> None:
    """A `rejected` line lists its attempt in `refused`, and so does a `refused`
    marker that a poll reads, as one that submit.sh wrote after the controller
    of its step timed out, and neither lists the attempt in `submitted`."""
    one, two = _job("a" * 12, submitted=[]), _job("b" * 12, submitted=[])
    lines = [
        f"rejected {'a' * 12} 1 no nodes".encode(),
        f"claimed {'b' * 12} 1".encode(),
    ]
    local, _, _, _ = campaign_module._after_step(
        _campaign(one, two), [one, two], lines, [one, two]
    )
    attempts = {
        "a" * 12: {1: Attempt(refused=True)},
        "b" * 12: {1: Attempt(refused=True)},
    }
    polled = reconcile(local, Snapshot(NOW, [], attempts))
    assert [(j.state, j.submitted, j.refused) for j in polled.jobs] == [
        ("ambiguous", [], [1]),
        ("ambiguous", [], [1]),
    ]


@pytest.mark.parametrize(
    ("dirs", "attempt", "submitted", "polled"),
    [
        pytest.param(
            {4: Attempt(handle="1004", exit_code=0)},
            4,
            [3, 4],
            ("1004", TAIL, "stale_tail"),
            id="same-attempt",
        ),
        pytest.param(
            {5: Attempt(handle="1005")},
            5,
            [3, 4, 5],
            ("1005", None, None),
            id="newer-attempt",
        ),
        pytest.param({5: Attempt()}, 5, [3, 4], (None, None, None), id="newer-claim"),
        pytest.param({}, 4, [3, 4], ("1004", TAIL, "stale_tail"), id="no-attempt"),
    ],
)
def test_each_list_of_attempts_outlives_the_dirs_it_came_from(
    dirs: dict[int, Attempt],
    attempt: int,
    submitted: list[int],
    polled: tuple[str | None, str | None, str | None],
) -> None:
    """Polls listed attempt 1 in `refused` and `claimed`, attempt 2 in `fenced`,
    and attempts 3 and 4 in `submitted` and `claimed`, and a purge then removed
    the dirs of attempts 1 to 3. A poll that finds only the dir of attempt 4, the
    newest that campaign.json names, or only that of a newer attempt 5, as one
    that a retry from another machine claimed, with or without its handle, or no
    dir at all, keeps each attempt in its list. Fetch never brings the `refused`
    or `fenced` marker, so those two lists are then the report's only record of
    those attempts. No `refused` marker shows the refusal of attempt 1 any more,
    so `unresolved` lists it. A poll that finds a newer attempt drops the
    handle, the log tail, and the `incomplete` of the older one, and the newer
    attempt's own `handle` marker gives its handle."""
    job = _job(
        state="succeeded",
        attempt=4,
        handle="1004",
        log_tail=TAIL,
        incomplete="stale_tail",
        submitted=[3, 4],
        claimed=[1, 3, 4],
        refused=[1],
        fenced=[2],
    )
    (got,) = reconcile(_campaign(job), Snapshot(NOW, [], {JOB: dirs})).jobs
    assert (
        (got.attempt, got.submitted, got.claimed, got.refused, got.fenced),
        got.unresolved,
        (got.handle, got.log_tail, got.incomplete),
    ) == ((attempt, submitted, [1, 3, 4], [1], [2]), [1], polled)


def test_older_claims_without_an_answer() -> None:
    """Of the attempts before the newest, those with no `handle`, `started`,
    `exit_code`, `refused`, or `fenced` marker and in no ledger have no answer
    from the scheduler: `submitting` lists the ones whose submit step status.sh
    found running, also one that answered after that, and `unresolved` the
    rest, a `cancel` marker included. A `fenced` or `refused` marker lists its
    attempt in that ledger, and such an attempt, one with a handle, and one a
    ledger names are in neither list, and nor is attempt 0, which hand runs
    write."""
    attempts = {
        0: Attempt(),
        1: Attempt(live=True),
        2: Attempt(),
        3: Attempt(fenced=True),
        4: Attempt(refused=True),
        5: Attempt(handle="1005"),
        6: Attempt(cancel=True),
        7: Attempt(live=True, handle="1007"),
        8: Attempt(),
        9: Attempt(handle="1009", started="1009", exit_code=0),
    }
    job = _job(state="succeeded", attempt=9, handle="1009", submitted=[8])
    (got,) = reconcile(_campaign(job), Snapshot(NOW, [], {JOB: attempts})).jobs
    assert (
        got.submitting,
        got.unresolved,
        got.submitted,
        got.refused,
        got.fenced,
    ) == ([1, 7], [2, 6], [5, 7, 8, 9], [4], [3])


@pytest.mark.parametrize(
    ("dirs", "fields", "lists"),
    [
        pytest.param({1: Attempt(fenced=True)}, {}, ([1], []), id="fenced-unclaimed"),
        pytest.param(
            {1: Attempt(fenced=True)},
            {"claimed": [1, 2]},
            ([1], [1]),
            id="fenced-after-a-claim",
        ),
        pytest.param({}, {"claimed": [1, 2]}, ([], [1]), id="claimed-dir-gone"),
        pytest.param(
            {},
            {"claimed": [1, 2], "submitted": [1, 2]},
            ([], []),
            id="claimed-and-sent",
        ),
        pytest.param({}, {}, ([], []), id="unclaimed-dir-gone"),
    ],
)
def test_a_fence_settles_only_an_attempt_that_no_step_claimed(
    dirs: dict[int, Attempt], fields: dict[str, Any], lists: tuple[list[int], ...]
) -> None:
    """Attempt 2 of a job passed. A later claim also fences an attempt whose dir a
    purge removed after a step claimed it, so the `fenced` marker of attempt 1
    settles it only when `claimed` does not list it, and an attempt that
    `claimed` lists whose dir is gone, with no answer in `submitted`, is in
    `unresolved` too, so `next` asks the user."""
    job = _job(state="succeeded", attempt=2, handle="1002", submitted=[2])
    job = job.model_copy(update=fields)
    attempts = {**dirs, 2: Attempt(handle="1002", started="1002", exit_code=0)}
    (got,) = reconcile(_campaign(job), Snapshot(NOW, [], {JOB: attempts})).jobs
    assert (got.fenced, got.unresolved) == lists


@pytest.mark.parametrize(
    ("dirs", "fields", "lists"),
    [
        pytest.param(
            {1: Attempt(refused=True)},
            {"claimed": [1, 2], "refused": [1]},
            ([1], [], []),
            id="marker-shown",
        ),
        pytest.param(
            {1: Attempt(refused=True)}, {}, ([1], [], []), id="marker-shown-unlisted"
        ),
        pytest.param(
            {1: Attempt()},
            {"claimed": [1, 2], "refused": [1]},
            ([1], [], [1]),
            id="marker-gone",
        ),
        pytest.param(
            {}, {"claimed": [1, 2], "refused": [1]}, ([1], [], [1]), id="dir-gone"
        ),
        pytest.param(
            {1: Attempt(fenced=True)},
            {"claimed": [1, 2], "refused": [1]},
            ([1], [1], [1]),
            id="dir-gone-then-fenced",
        ),
        pytest.param({}, {"refused": [1]}, ([1], [], [1]), id="dir-gone-unclaimed"),
        pytest.param(
            {1: Attempt(fenced=True)},
            {"refused": [1]},
            ([1], [1], [1]),
            id="fenced-unclaimed",
        ),
        pytest.param(
            {},
            {"claimed": [1, 2], "refused": [1], "submitted": [1, 2]},
            ([1], [], []),
            id="dir-gone-sent",
        ),
    ],
)
def test_a_refusal_settles_an_attempt_only_while_its_marker_shows(
    dirs: dict[int, Attempt], fields: dict[str, Any], lists: tuple[list[int], ...]
) -> None:
    """Attempt 2 of a job passed. A failed scheduler call may still have queued a
    run, as a killed `sbatch` may, and a purge that removed the `refused` marker
    of attempt 1 may have removed that run's markers too. So a refusal settles
    attempt 1 only while the poll finds its marker, and attempt 1 is in
    `unresolved` when the marker or its dir is gone, also when a later claim
    fenced it, or when `claimed` is empty, as a PRISM before that list wrote
    campaign.json. `refused` keeps the attempt either way, and `submitted`
    still settles it."""
    job = _job(state="succeeded", attempt=2, handle="1002", submitted=[2])
    job = job.model_copy(update=fields)
    attempts = {**dirs, 2: Attempt(handle="1002", started="1002", exit_code=0)}
    (got,) = reconcile(_campaign(job), Snapshot(NOW, [], {JOB: attempts})).jobs
    assert (got.refused, got.fenced, got.unresolved) == lists


@pytest.mark.parametrize(
    ("older", "newest", "expected"),
    [
        pytest.param(Attempt(), None, ("2001", []), id="unnamed"),
        pytest.param(Attempt(started="2001"), None, (None, ["2001"]), id="started"),
        pytest.param(Attempt(handle="2001;c1"), None, (None, ["2001"]), id="handle"),
        pytest.param(Attempt(), "2002", (None, ["2001"]), id="own-started"),
        pytest.param(Attempt(), "2001", ("2001", []), id="own-same"),
    ],
)
def test_the_newest_attempt_keeps_no_handle_an_older_marker_names(
    older: Attempt, newest: str | None, expected: tuple[str | None, list[str]]
) -> None:
    """A poll adopted run 2001 for attempt 2 when no marker named it, and attempt
    2 then passed while 2001 still runs. Once attempt 1's `started` or `handle`
    marker names 2001, or attempt 2's own `started` marker names another run,
    the job keeps no handle of its newest attempt, and row 14 lists 2001 in
    `other_runs`, so the job stays in flight. Without such a marker, or with
    attempt 2's `started` marker naming 2001, the adopted handle stays."""
    job = _job(state="submitted", attempt=2, handle="2001", submitted=[2])
    queue = [QueueEntry("2001", "active", JOB, NONCE)]
    attempts = {1: older, 2: Attempt(started=newest, exit_code=0)}
    (got,) = reconcile(_campaign(job), Snapshot(NOW, queue, {JOB: attempts})).jobs
    assert (got.state, (got.handle, got.other_runs)) == ("succeeded", expected)


def _fake_submit(
    monkeypatch: pytest.MonkeyPatch,
    *steps: list[str | BaseException | Callable[[], None]],
) -> list[str]:
    """Make each `submit` step play the next of `steps` through the step's
    callbacks: `ready` asks `release` whether to send the next job, as a ready
    line does, a line goes to `on_line`, an error is raised, and a function is
    called. Return the list each call appends to. Other steps run for real."""
    calls: list[str] = []

    def step(access: Access, name: str, *args: Any, **kwargs: Any) -> StepResult:
        if name != "submit":
            return run_step(access, name, *args, **kwargs)
        calls.append(name)
        lines = []
        for event in steps[len(calls) - 1]:
            if isinstance(event, BaseException):
                raise event
            if callable(event):
                event()
            elif event == "ready":
                kwargs["release"]()
            else:
                line = event.encode()
                kwargs["on_line"](line)
                lines.append(line)
        return StepResult(lines)

    monkeypatch.setattr(campaign_module, "run_step", step)
    return calls


def test_submit_step_reaches_no_job(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step that takes none of the jobs left ends the submit with an io_error
    that gives the step and the count, instead of running the same step forever.
    The job the step before took is recorded."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    calls = _fake_submit(monkeypatch, ["ready", f"claimed {PLAN_IDS[0]} 1"], [])
    code, doc = _submit(capsys)
    assert (code, len(calls), doc["error"]["kind"], doc["error"]["details"]) == (
        4,
        2,
        "io_error",
        [{"loc": "remote.submit", "msg": "step 2 took none of the 1 job left"}],
    )
    local = Campaign.model_validate_json((tmp_path / DIR / "campaign.json").read_text())
    assert [(j.state, j.attempt, j.handle) for j in local.jobs[1:]] == [
        ("submitted", 1, None),
        ("planned", 0, None),
    ]


def test_submit_step_timeout(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step that times out after the laptop sent it plan job a and a's
    submitted line arrived records that job's handle, and the error gives the
    counts and the rerun advice."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    line = f"submitted {PLAN_IDS[0]} 1 1001"
    _fake_submit(monkeypatch, ["ready", line, StepTimeout("submit", 60)])
    code, doc = _submit(capsys)
    msg = (
        "campaign.json records 1 of the 2 jobs this submit selected, and no step "
        "took the other 1. Rerun the same submit, which adopts each job the "
        "cluster already has and submits the rest"
    )
    assert (code, doc["error"]["kind"], doc["error"]["details"]) == (
        4,
        "io_error",
        [
            {"loc": "remote.submit", "msg": "timed out after 60 s"},
            {"loc": "remote.submit", "msg": msg},
        ],
    )
    local = Campaign.model_validate_json((tmp_path / DIR / "campaign.json").read_text())
    assert [(j.state, j.attempt, j.handle) for j in local.jobs[1:]] == [
        ("submitted", 1, "1001"),
        ("planned", 0, None),
    ]


_SEEN: list[tuple[list[str], list[list[int]]]] = [
    ([], [[1], []]),
    ([], [[1], []]),
    ([], [[1], [1]]),
]


@pytest.mark.parametrize(
    ("first", "second", "code", "seen", "final"),
    [
        pytest.param(
            ["ready", "look"],
            ["look", "ready", "look"],
            0,
            _SEEN,
            [[1], [1]],
            id="both-sent",
        ),
        pytest.param(
            ["ready", "look"],
            ["look", "ready", "look", StepTimeout("submit", 60)],
            4,
            _SEEN,
            [[1], [1]],
            id="second-step-times-out",
        ),
        pytest.param(
            ["ready", "look"], ["look"], 4, _SEEN[:2], [[1], []], id="second-takes-none"
        ),
        pytest.param(
            [StepTimeout("submit", 60)],
            [],
            4,
            [],
            [[], []],
            id="first-times-out-before-a-release",
        ),
    ],
)
def test_a_submit_adds_its_id_only_in_the_write_that_ends_it(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    first: list[str | BaseException],
    second: list[str | BaseException],
    code: int,
    seen: list[tuple[list[str], list[list[int]]]],
    final: list[list[int]],
) -> None:
    """A submit selects plan jobs a and b, and its first step takes only job a.
    The copy of campaign.json that the first step would upload lists both jobs
    in `claimed` at attempt 1 and ends `uploads` with the submit's id. At each
    `look`, campaign.json lacks the id: after the write that releases a job,
    and between the steps, when a copy of the campaign dir would lack job b's
    claim. The write that ends the submit adds the id to the jobs the steps
    took: the last write, once the second step took job b, and the write after
    the jobs a step took are recorded, when the second step times out or takes
    no job, or the first times out before it releases a job."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    path = tmp_path / DIR / "campaign.json"
    looks: list[tuple[list[str], list[list[int]]]] = []

    def look() -> None:
        local = Campaign.model_validate_json(path.read_text())
        looks.append((local.uploads, [j.claimed for j in local.jobs[1:]]))

    copies: list[Any] = []
    real = campaign_module.campaign_step

    def step(access: Access, name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "submit":
            # The step's args: workdir, remote dir, name, digest, bin,
            # version, plan, site, then the copy it uploads.
            copies.append(json.loads(args[3][8]))
        return real(access, name, *args, **kwargs)

    monkeypatch.setattr(campaign_module, "campaign_step", step)
    _fake_submit(
        monkeypatch,
        *([look if e == "look" else e for e in events] for events in (first, second)),
    )
    got = _submit(capsys)[0]
    local = Campaign.model_validate_json(path.read_text())
    upload = copies[0]
    assert (
        got,
        upload["uploads"],
        [j["claimed"] for j in upload["jobs"][1:]],
        looks,
        len(local.uploads),
        [j.claimed for j in local.jobs[1:]],
    ) == (code, local.uploads, [[1], [1]], seen, 1, final)


def _time_out() -> None:
    raise StepTimeout("submit", 60)


def _interrupt() -> None:
    raise KeyboardInterrupt


_RERUN = (
    "campaign.json records 1 of the 2 jobs this submit selected, and no step took"
    " the other 1. Rerun the same submit, which adopts each job the cluster"
    " already has and submits the rest"
)


@pytest.mark.parametrize(
    ("first", "second", "code", "details"),
    [
        pytest.param(
            ["ready", _time_out],
            [],
            4,
            [
                {"loc": "remote.submit", "msg": "timed out after 60 s"},
                {"loc": "remote.submit", "msg": _RERUN},
            ],
            id="step-times-out",
        ),
        pytest.param(["ready", _interrupt], [], 130, None, id="ctrl-c"),
        pytest.param(
            ["ready"],
            [],
            4,
            [{"loc": "remote.submit", "msg": "step 2 took none of the 1 job left"}],
            id="step-takes-none",
        ),
    ],
)
def test_a_failed_write_of_the_submit_id_keeps_the_error_that_ends_the_submit(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    first: list[str | BaseException | Callable[[], None]],
    second: list[str | BaseException | Callable[[], None]],
    code: int,
    details: list[dict[str, str]] | None,
) -> None:
    """A submit selects plan jobs a and b, and its first step takes job a and
    then times out, or Ctrl-C stops it, or its second step takes no job. Only
    the write of campaign.json that adds the submit's id fails, as on a full
    disk. The command reports the error that ended the submit, with its exit
    code, 4 for the step's error and 130 for Ctrl-C, and its message and
    details, and names the failed write after the message. campaign.json
    records job a's claim and lacks the id, so a poll keeps the claims of the
    uploaded copy."""
    _seed_campaign(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    path = tmp_path / DIR / "campaign.json"
    real = campaign_module._published

    def full(campaign: Campaign, target: Path) -> list[str]:
        if campaign.uploads != Campaign.model_validate_json(target.read_text()).uploads:
            raise IoError(f"cannot write {target}: No space left on device")
        return real(campaign, target)

    monkeypatch.setattr(campaign_module, "_published", full)
    _fake_submit(monkeypatch, first, second)
    argv = ["remote", "submit", "--site", "site.yaml", "--plan", "plan.yaml"]
    got = cli.main([*argv, "--campaign", DIR, "--max-node-hours", "10", "--json"])
    out, err = capsys.readouterr()
    said: Any = err
    if out:
        error = json.loads(out)["error"]
        said = (error["message"], error["details"])
    write = f"cannot write {path.resolve()}: No space left on device"
    want: Any = "prism: interrupted\n"
    if details is not None:
        want = (f"the remote step submit failed; {write}", details)
    local = Campaign.model_validate_json(path.read_text())
    assert (got, said, local.uploads, [j.claimed for j in local.jobs[1:]]) == (
        code,
        want,
        [],
        [[1], []],
    )


@_SLOW
@pytest.mark.parametrize("stop", ["completed", "in-sbatch", "before-claim"])
def test_a_rerun_counts_only_the_attempts_a_stopped_submit_sent(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """A complete submit has nothing left to send at the approved limit.
    If the second sbatch queues its job and the step times out, the same limit
    covers the unsent job at attempt 1. A rebuild counts the uploaded attempt
    of that job too. If the step times out before claiming the second job,
    the bound counts its sent attempt and its resend. This runs with the
    integration tests because the submits and polls take over 2 s."""
    a, b, c = _plan_campaign(
        tmp_path,
        capsys,
        monkeypatch,
        3,
        "2.04",
        access={"via": "local", "workdir": str(tmp_path / "w"), "timeout_s": 120},
    )
    directory = tmp_path / DIR
    if stop == "completed":
        code, doc = _submit(capsys, hours="2.04")
        assert (code, doc["submitted"]) == (
            0,
            [
                {"job_id": a, "role": "plan", "attempt": 1, "handle": "1002"},
                {"job_id": b, "role": "plan", "attempt": 1, "handle": "1003"},
                {"job_id": c, "role": "plan", "attempt": 1, "handle": "1004"},
            ],
        )
        code, doc = _submit(capsys, hours="2.04")
        assert (code, doc["submitted"], (fake / "sbatch.count").read_text()) == (
            0,
            [],
            "x\nx\nx\nx\n",
        )
        local = campaign_module.load_campaign(directory)
        assert [(j.attempt, j.claimed) for j in local.jobs[1:]] == [(1, [1])] * 3
        return

    if stop == "in-sbatch":
        calls, blocked, _ = _block_second_sbatch(tmp_path, fake)
    else:
        blocked, _ = _hang_claim(tmp_path, b)
    real_wait = remote_exec._wait

    def wait(
        proc: subprocess.Popen[bytes],
        readers: list[threading.Thread],
        deadline: float,
        killing: threading.Event,
    ) -> tuple[int, bool]:
        while (
            proc.poll() is None and not blocked.exists() and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        return real_wait(
            proc, readers, time.monotonic() if blocked.exists() else deadline, killing
        )

    with monkeypatch.context() as patch:
        if stop == "before-claim":
            patch.setenv("PATH", str(tmp_path / "hang"), prepend=os.pathsep)
        patch.setattr(remote_exec, "_wait", wait)
        code, doc = _submit(capsys, hours="2.04")
    assert (code, doc["error"]["kind"], doc["error"]["details"][0]) == (
        4,
        "io_error",
        {"loc": "remote.submit", "msg": "timed out after 120 s"},
    )
    local = campaign_module.load_campaign(directory)
    assert [(j.state, j.attempt, j.handle, j.claimed) for j in local.jobs] == [
        ("succeeded", 1, "1001", [1]),
        ("submitted", 1, "2001" if stop == "in-sbatch" else "1002", [1]),
        ("submitted", 1, None, [1]),
        ("planned", 0, None, []),
    ]
    second = Path(local.remote_dir) / "jobs" / b / "attempts" / "1"
    assert second.exists() == (stop == "in-sbatch")
    code, polled = _status(capsys)
    assert code == 0
    if stop == "in-sbatch":
        rebuilt = tmp_path / "rebuilt" / directory.name
        rows = [("succeeded", 1), ("submitted", 1), ("submitted", 1), ("planned", 1)]
        assert _rebuilt(capsys, "rebuilt") == (
            rows,
            ["--campaign", str(rebuilt), "--json"],
        )
        shutil.copytree(directory / "canary", rebuilt / "canary")
        assert cli.main(["remote", "fetch", "--campaign", str(rebuilt), "--json"]) == 0
        capsys.readouterr()
        assert _rebuilt(capsys, "rebuilt") == (
            rows,
            ["--max-node-hours", "2.68", "--json"],
        )
        code, doc = _submit(capsys, hours="2.04")
        assert code == 0, doc
        assert doc["submitted"] == [
            {"job_id": c, "role": "plan", "attempt": 1, "handle": "2003"}
        ]
        assert polled["next"]["argv"][-3:] == ["--max-node-hours", "2.04", "--json"]
        adopted = campaign_module.load_campaign(directory).jobs[2]
        assert (adopted.state, adopted.attempt, adopted.handle, adopted.claimed) == (
            "submitted",
            1,
            "2002",
            [1],
        )
        assert calls.read_text().splitlines() == [
            f"prism:{i}:{local.nonce}" for i in (a, b, c)
        ]
    else:
        code, doc = _submit(capsys, hours="2.04")
        assert (code, doc["error"]["kind"], doc["error"]["details"]) == (
            2,
            "validation",
            [
                {
                    "loc": "--max-node-hours",
                    "msg": "bound is 2.55 node-hours, limit given is 2.04",
                }
            ],
        )
        assert (fake / "sbatch.count").read_text() == "x\nx\n"
        code, doc = _submit(capsys, hours="2.55")
        assert (code, doc["submitted"]) == (
            0,
            [
                {"job_id": b, "role": "plan", "attempt": 2, "handle": "1003"},
                {"job_id": c, "role": "plan", "attempt": 1, "handle": "1004"},
            ],
        )


def _block_second_sbatch(tmp_path: Path, fake: Path) -> tuple[Path, Path, Path]:
    """Log each sbatch tag and queue its job. Hold the second call's answer
    after creating `blocked` until `release` exists."""
    calls, blocked, release = (
        tmp_path / f"sbatch.{p}" for p in ("calls", "blocked", "release")
    )
    _stub(
        tmp_path / "bin",
        "sbatch",
        "for a; do case $a in --comment=*) c=${a#--comment=};; "
        "--job-name=*) name=${a#--job-name=};; esac; done\n"
        f'echo "$c" >>"{calls}"; k=$(($(wc -l <"{calls}"))); n=$((2000 + k))\n'
        f'echo "PENDING $c $name" >"{fake}/jobs/$n"\n'
        f'if [ "$k" = 2 ]; then :>"{blocked}"; '
        f'while [ ! -e "{release}" ]; do sleep 0.05; done; fi\necho "$n"\n',
    )
    return calls, blocked, release


@_SLOW
def test_submit_timeout_then_adopt(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step that times out while the controller answers the second of three
    sbatch calls, which queued its job, still records the first job's handle and
    the second job's claim, and names the counts. The rerun sends the second job
    no second sbatch, and status
    adopts it by its `prism:<job_id>` tag. The timed-out step uploaded a copy
    that names the third job at attempt 1. The laptop never sent that job, so
    the rerun sends it at attempt 1. Once every
    job has exited, a purge of the second job's attempt dirs, after its run left
    the queue, leaves it planned at attempt 1, and the next submit sends it at
    attempt 2, so the campaign counts both of its runs. A rebuild reads each job
    at the attempt it went out at, and after a purge bounds each job's runs and
    its resubmission, at 1830 node-seconds per run.

    The 120 s timeout leaves the step a 60 s budget to reach the second sbatch,
    which then blocks past the timeout. The test ends the step's wait when that
    sbatch starts, as a deadline passing then would, so the order of events, not
    the host's load, puts the timeout on the second call."""
    ids = _plan_campaign(
        tmp_path,
        capsys,
        monkeypatch,
        3,
        "10",
        access={"via": "local", "workdir": str(tmp_path / "w"), "timeout_s": 120},
    )
    calls, blocked = tmp_path / "sbatch.calls", tmp_path / "sbatch.blocked"
    _stub(
        tmp_path / "bin",
        "sbatch",
        "for a; do case $a in --comment=*) c=${a#--comment=};; esac; done\n"
        f'echo "$c" >>"{calls}"; k=$(($(wc -l <"{calls}"))); n=$((2000 + k))\n'
        f'echo "PENDING $c prism-q1" >"{fake}/jobs/$n"\n'
        f'if [ "$k" = 2 ]; then :>"{blocked}"; sleep 300; fi\necho "$n"\n',
    )
    real_wait = remote_exec._wait

    def wait(
        proc: subprocess.Popen[bytes],
        readers: list[threading.Thread],
        deadline: float,
        killing: threading.Event,
    ) -> tuple[int, bool]:
        while (
            proc.poll() is None and not blocked.exists() and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        return real_wait(
            proc, readers, time.monotonic() if blocked.exists() else deadline, killing
        )

    with monkeypatch.context() as patch:
        patch.setattr(remote_exec, "_wait", wait)
        code, doc = _submit(capsys)
    msg = (
        "campaign.json records 2 of the 3 jobs this submit selected, and no step "
        "took the other 1. Rerun the same submit, which adopts each job the "
        "cluster already has and submits the rest"
    )
    assert (code, doc["error"]["kind"], doc["error"]["details"]) == (
        4,
        "io_error",
        [
            {"loc": "remote.submit", "msg": "timed out after 120 s"},
            {"loc": "remote.submit", "msg": msg},
        ],
    )
    path = tmp_path / DIR / "campaign.json"
    local = Campaign.model_validate_json(path.read_text())
    assert [(j.state, j.attempt, j.handle, j.claimed) for j in local.jobs[1:]] == [
        ("submitted", 1, "2001", [1]),
        ("submitted", 1, None, [1]),
        ("planned", 0, None, []),
    ]

    code, doc = _submit(capsys)
    assert (code, doc["submitted"]) == (
        0,
        [{"job_id": ids[2], "role": "plan", "attempt": 1, "handle": "2003"}],
    )
    assert calls.read_text() == "".join(f"prism:{i}:{local.nonce}\n" for i in ids)
    code, doc = _status(capsys)
    assert [(j["state"], j["attempt"], j["handle"]) for j in doc["jobs"][1:]] == [
        ("submitted", 1, "2001"),
        ("submitted", 1, "2002"),
        ("submitted", 1, "2003"),
    ]
    remote = tmp_path / "w" / "campaigns" / "q1"
    for job_id, attempt, handle in zip(ids, (1, 1, 1), ("2001", "2002", "2003")):
        _exited(tmp_path, f"jobs/{job_id}", attempt, 0)
        (fake / "jobs" / handle).unlink()
    shutil.rmtree(remote / "jobs" / ids[1] / "attempts")
    code, doc = _submit(capsys)
    assert (code, doc["submitted"]) == (
        0,
        [{"job_id": ids[1], "role": "plan", "attempt": 2, "handle": "2004"}],
    )
    local = Campaign.model_validate_json(path.read_text())
    claimed = [sorted(os.listdir(remote / "jobs" / i / "attempts")) for i in ids]
    assert ([j.attempt for j in local.jobs], claimed) == (
        [1, 1, 2, 1],
        [["1"], ["1", "2"], ["1"]],
    )
    assert _uploaded_attempts(tmp_path) == [1, 1, 2, 1]
    assert _rebuilt(capsys, "kept")[0] == [
        ("succeeded", 1),
        ("succeeded", 1),
        ("submitted", 2),
        ("succeeded", 1),
    ]
    _purge(fake, tmp_path)
    assert _rebuilt(capsys, "purged") == (
        [("planned", 1), ("planned", 1), ("planned", 2), ("planned", 1)],
        ["--max-node-hours", "4.81", "--json"],
    )


@_SLOW
@pytest.mark.parametrize(
    ("role", "state"),
    [("plan", "failed"), ("plan", "ambiguous"), ("canary", "failed")],
)
def test_submit_retry(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    state: str,
) -> None:
    """A plain submit leaves a failed or ambiguous job alone, and `--retry`
    submits it once as attempt 2, a canary as well as a plan job, without the log
    tail of attempt 1."""
    path = _seed_campaign(tmp_path)
    remote = tmp_path / "w" / "campaigns" / "q1"
    job_id, job_dir = CANARY_ID, remote / "canary" / "jobs" / CANARY_ID
    if role == "plan":
        _fetch_canary(tmp_path, monkeypatch)
        job_id, job_dir = PLAN_IDS[0], remote / "jobs" / PLAN_IDS[0]
    (job_dir / "attempts" / "1").mkdir(parents=True, exist_ok=True)
    if state == "failed":
        _exited(tmp_path, str(job_dir.relative_to(remote)), 1, 3)
    _exited(tmp_path, f"jobs/{PLAN_IDS[1]}", 1, 0)
    local = Campaign.model_validate_json(path.read_text())
    states = {job_id: state, PLAN_IDS[1]: "succeeded"}
    jobs = [
        j.model_copy(update={"state": states[j.job_id], "attempt": 1, "log_tail": "t"})
        if j.job_id in states
        else j
        for j in local.jobs
    ]
    write_campaign(local.model_copy(update={"jobs": jobs}), path)

    assert _submit(capsys)[1]["submitted"] == []
    assert not (fake / "sbatch.argv").exists()
    code, doc = _submit(capsys, "--retry", state)
    assert (code, doc["submitted"]) == (
        0,
        [{"job_id": job_id, "role": role, "attempt": 2, "handle": "1001"}],
    )
    assert (fake / "sbatch.argv").read_text() == (
        "--parsable --no-requeue --export=ALL --job-name=prism-q1 "
        f"--dependency=singleton --comment=prism:{job_id}:{NONCE} "
        f"--nodes=1 --time=30 --output={job_dir}/attempts/2/log launch.sh\n"
    )
    retried = Campaign.model_validate_json(path.read_text()).jobs
    assert [j.log_tail for j in retried if j.job_id == job_id] == [None]


VERSION_MSG = (
    "echo prism 0.0.0 --version printed 'prism 0.0.0 --version', and this laptop "
    f"runs prism {prism_bench.__version__}"
)
DEPLOY = "run prism remote deploy --site site.yaml"
DIGEST = "0123456789ab"
PURGED_SUMS = f"{'0' * 64}  src/prism_bench/scenarios/metadata.py\n"
# The SHA256SUMS of a bundle that holds only the wrapper `exit 0`.
WRAPPER_SUMS = hashlib.sha256(b"#!/bin/sh\nexit 0\n").hexdigest() + "  bin/prism\n"


def _write_stub_bundle_sums(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Write a manifest for the stub wrapper that submit's sha256sum can check."""
    if shutil.which("sha256sum") is None:
        shasum = shutil.which("shasum")
        assert shasum is not None
        _on_path(
            tmp_path,
            monkeypatch,
            "sha256sum",
            f'exec {shlex.quote(shasum)} -a 256 "$@"',
        )
    checksum = hashlib.sha256((bundle / "bin" / "prism").read_bytes()).hexdigest()
    (bundle / "SHA256SUMS").write_text(f"{checksum}  bin/prism\n")


def _assert_remote_read_error(result: tuple[int, Any], step: str, path: Path) -> None:
    assert result == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": f"the remote step {step} failed",
                "rank": None,
                "details": [{"loc": f"remote.{step}", "msg": f"cannot read {path}"}],
            }
        },
    )


@_SLOW
@pytest.mark.parametrize("case", ["digest", "manifest", "tar", "no-digest"])
def test_submit_bundle_ready_grep(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Even a refused submit through the fake cluster can take over 2 s, so these
    cases run with the integration tests."""
    if case == "digest" and os.geteuid() == 0:
        pytest.skip("root can read a file at mode 000")
    _write_site(tmp_path, install={"platforms": ["cp312-x86_64-glibc"]})
    monkeypatch.setattr(campaign_module, "deployed_digest", lambda *_: DIGEST)
    bundle = tmp_path / "w" / "prism" / DIGEST
    ready = bundle / "READY"
    bundle.mkdir(parents=True)
    _stub(bundle / "bin", "prism", f'exec "{PRISM}" "$@"\n')
    if case == "manifest":
        ready.write_text(f'{{"digest": "{DIGEST}", "manifest": "SHA256SUMS"}}\n')
        (bundle / "SHA256SUMS").write_text(PURGED_SUMS)
        _on_grep(tmp_path, monkeypatch, ready, '"manifest": "SHA256SUMS"')
    elif case == "tar":
        ready.write_text(
            f'{{"digest": "{DIGEST}", "manifest": "SHA256SUMS", "tar": "bundle.tar"}}\n'
        )
        _write_stub_bundle_sums(bundle, tmp_path, monkeypatch)
        _on_grep(tmp_path, monkeypatch, ready, '"tar": "bundle.tar"')
    else:
        ready.write_text(f'{{"digest": "{DIGEST if case == "digest" else "wrong"}"}}\n')
    if case == "digest":
        ready.chmod(0)
    try:
        code, doc = _submit(capsys)
    finally:
        if case == "digest":
            ready.chmod(0o644)
    if case == "no-digest":
        msg = "bundle 0123456789ab is not deployed; run prism remote deploy --site site.yaml"
        assert (code, doc["error"]["kind"], doc["error"]["details"]) == (
            3,
            "missing_dependency",
            [{"loc": "install.bin", "msg": msg}],
        )
    else:
        _assert_remote_read_error((code, doc), "submit", ready)
    assert not (tmp_path / "w" / "campaigns" / "q1").exists()
    assert not (fake / "sbatch.count").exists()


@pytest.mark.parametrize(
    ("install", "bundle", "env", "code", "loc", "msg"),
    [
        pytest.param(
            {"platforms": ["cp312-x86_64-glibc"]},
            None,
            {},
            3,
            "install.bin",
            f"bundle {DIGEST} is not deployed; {DEPLOY}",
            id="not-deployed",
        ),
        pytest.param(
            {"platforms": ["cp312-x86_64-glibc"]},
            ("exit 1", None, False),
            {},
            3,
            "install.bin",
            f"bundle {DIGEST} is damaged, maybe by a scratch purge; {DEPLOY}",
            id="damaged",
        ),
        pytest.param(
            {"platforms": ["cp312-x86_64-glibc"]},
            ("exit 0", PURGED_SUMS, True),
            {},
            3,
            "install.bin",
            f"bundle {DIGEST} is damaged, maybe by a scratch purge; {DEPLOY}",
            id="purged",
        ),
        pytest.param(
            {"platforms": ["cp312-x86_64-glibc"]},
            ("exit 0", PURGED_SUMS, False),
            {},
            3,
            "install.bin",
            f"bundle {DIGEST} is damaged, maybe by a scratch purge; {DEPLOY}",
            id="sums-purged",
        ),
        pytest.param(
            {"platforms": ["cp312-x86_64-glibc"]},
            ("exit 0", WRAPPER_SUMS, True),
            {},
            3,
            "install.bin",
            f"bundle {DIGEST} is damaged, maybe by a scratch purge; {DEPLOY}",
            id="writable",
        ),
        pytest.param(
            {"bin": "echo prism 0.0.0"},
            None,
            {},
            3,
            "install.bin",
            VERSION_MSG,
            id="other-version",
        ),
        pytest.param(
            {"bin": PRISM},
            None,
            {"FAKE_TESTONLY_ERR": "Invalid account"},
            2,
            "launch",
            "sbatch: error: Invalid account",
            id="preflight",
            marks=_SLOW,
        ),
    ],
)
def test_submit_refusals(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    install: dict[str, Any],
    bundle: tuple[str, str | None, bool] | None,
    env: dict[str, str],
    code: int,
    loc: str,
    msg: str,
) -> None:
    """A missing, damaged, or other-version PRISM on the login node and a canary
    the scheduler rejects stop submit before its first sbatch, after it wrote the
    campaign that status and the next submit read. A bundle `bundle` gives the
    wrapper's body, the `SHA256SUMS` READY names as its manifest, and whether that
    file is still there. A bundle an earlier PRISM deployed names none, so its
    wrapper must import pydantic_core. Otherwise a file `SHA256SUMS` lists that a
    scratch purge deleted, or `SHA256SUMS` itself, makes the bundle damaged however
    its wrapper runs, and so does a dir in it that group or others can write."""
    _write_site(tmp_path, install=install)
    monkeypatch.setattr(campaign_module, "deployed_digest", lambda *_: DIGEST)
    if bundle is not None:
        body, sums, present = bundle
        root = tmp_path / "w" / "prism" / DIGEST
        (root / "bin").mkdir(parents=True)
        (root / "bin" / "prism").write_text(f"#!/bin/sh\n{body}\n")
        (root / "bin" / "prism").chmod(0o755)
        ready = {"digest": DIGEST}
        if sums is not None:
            ready["manifest"] = "SHA256SUMS"
            if present:
                (root / "SHA256SUMS").write_text(sums)
        (root / "READY").write_text(json.dumps(ready) + "\n")
        if sums == WRAPPER_SUMS:
            # sha256sum -c passes, but another user of the group could add a module.
            (root / "bin").chmod(0o775)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    got, doc = _submit(capsys)
    assert (got, doc["error"]["details"]) == (code, [{"loc": loc, "msg": msg}])
    assert not (fake / "sbatch.count").exists()
    assert (tmp_path / DIR / "campaign.json").is_file()


@_SLOW
@pytest.mark.skipif(sys.platform != "linux", reason="deploy probes for glibc")
def test_submit_refuses_bundle_without_tar(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deployed bundle that lost `bundle.tar` reads as damaged at submit."""
    house = _deploy_site(tmp_path, monkeypatch)
    digest = _deploy(capsys, house, "site.yaml")
    (tmp_path / "w" / "prism" / digest / "bundle.tar").unlink(missing_ok=True)

    code, doc = _submit(capsys)
    assert (code, doc.get("error", {}).get("details")) == (
        3,
        [
            {
                "loc": "install.bin",
                "msg": f"bundle {digest} is damaged, maybe by a scratch purge; {DEPLOY}",
            }
        ],
    )
    assert not (fake / "sbatch.count").exists()


@_SLOW
@pytest.mark.parametrize(
    "names_tar",
    [pytest.param(False, id="no-tar-field"), pytest.param(True, id="tar-field")],
)
def test_submit_checks_bundle_tar_only_when_ready_names_it(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    names_tar: bool,
) -> None:
    """Submit accepts a manifest-backed bundle without a tar unless READY names it.

    The submit that stages a canary can take over 2 s.
    """
    _write_site(tmp_path, install={"platforms": ["cp312-x86_64-glibc"]})
    monkeypatch.setattr(campaign_module, "deployed_digest", lambda *_: DIGEST)
    bundle = tmp_path / "w" / "prism" / DIGEST
    bundle.mkdir(parents=True)
    _stub(
        bundle / "bin",
        "prism",
        f'[ "$1 $2" != "schema record" ] || exit 3\nexec "{PRISM}" "$@"\n',
    )
    _write_stub_bundle_sums(bundle, tmp_path, monkeypatch)
    ready = {"digest": DIGEST, "manifest": "SHA256SUMS"}
    if names_tar:
        ready["tar"] = "bundle.tar"
    (bundle / "READY").write_text(json.dumps(ready) + "\n")

    code, doc = _submit(capsys)
    count = fake / "sbatch.count"
    if names_tar:
        assert (code, doc.get("error", {}).get("details")) == (
            3,
            [
                {
                    "loc": "install.bin",
                    "msg": f"bundle {DIGEST} is damaged, maybe by a scratch purge; {DEPLOY}",
                }
            ],
        )
        assert not count.exists()
    else:
        assert code == 0, doc
        assert count.read_text() == "x\n"


class _SteppedClock:
    """Stands in for `time` in `campaign.py`: each `monotonic` call reads
    `step_s` seconds past the one before."""

    def __init__(self, step_s: int) -> None:
        self.step_s, self.now = step_s, 0

    def monotonic(self) -> float:
        self.now += self.step_s
        return self.now


@pytest.mark.integration
@pytest.mark.parametrize("via", ["local", "command"])
def test_the_scheduler_preflight_runs_once_per_canary_before_the_first_submit(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    via: str,
) -> None:
    """A plan on two targets has two canaries, and a clock past the step budget
    and short of the step's timeout at each read makes each step take one job,
    so the canary submit runs two steps, under `via: local` and `via: command`
    alike. sbatch runs
    `--test-only` once for each canary, both in the first step and before its
    first submit, and the second step runs none. Both cases run the remote scripts
    under sh against the fake cluster. Its `command` case took over 2 s in two
    floor-check runs on CI and its `local` case took 1.5 s or more in each of two
    local 2-CPU runs, so it runs with the integration tests."""
    log = tmp_path / "sbatch.log"
    _stub(
        tmp_path / "bin",
        "sbatch",
        f'echo "$*" >>"{log}"\nexec "{FAKESLURM / "sbatch"}" "$@"\n',
    )
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    way = {"via": "local"} if via == "local" else {"via": "command", "exec": ["env"]}
    (tmp_path / "scratch2").mkdir()
    _write_site(
        tmp_path,
        access={**way, "workdir": str(tmp_path / "w")},
        mounts={"scratch": str(tmp_path / "scratch"), "s2": str(tmp_path / "scratch2")},
    )
    plan = {
        **LOOP_PLAN,
        "targets": {"scratch": None, "s2": None},
        "jobs": [
            {**SLEEP, "name": "a", "ranks": 1},
            {**SLEEP, "name": "b", "ranks": 1, "target": "s2"},
        ],
    }
    Path("plan.yaml").write_text(yaml.safe_dump(plan))
    steps: list[str] = []

    def counted(access: Access, step: str, *args: Any, **kwargs: Any) -> StepResult:
        if step == "submit":
            steps.append(step)
        return run_step(access, step, *args, **kwargs)

    monkeypatch.setattr(campaign_module, "run_step", counted)
    # 40 s is past the budget of half the default `access.timeout_s` of 60 s and
    # short of that timeout, so every step takes its first job and no other.
    monkeypatch.setattr(campaign_module, "time", _SteppedClock(40))
    code = _submit(capsys)[0]
    jobs = campaign_module.load_campaign(tmp_path / DIR).jobs
    name = {j.job_id: j.job for j in jobs}
    calls = []
    for line in log.read_text().splitlines():
        if line.startswith("--test-only "):
            calls.append(("test-only", name[Path(line.split()[-1]).parent.name]))
        else:
            comment = next(a for a in line.split() if a.startswith("--comment="))
            calls.append(("submit", name[comment.split(":")[1]]))
    assert (code, len(steps), calls) == (
        0,
        2,
        [
            ("test-only", "canary-1"),
            ("test-only", "canary-2"),
            ("submit", "canary-1"),
            ("submit", "canary-2"),
        ],
    )


@pytest.mark.parametrize(
    "bin_",
    ["'{tmp}/my tools/prism'", "$HOME/bin/prism", f"PRISM_UNUSED=1 {PRISM}"],
    ids=["quoted-path", "home-var", "assignment"],
)
def test_submit_runs_install_bin_as_shell_text(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    bin_: str,
) -> None:
    """A preinstalled `install.bin` that the job's `launch.sh` runs as shell text,
    here a quoted path with a space, a path under `$HOME`, or one after an
    assignment, passes the version check and stages the campaign on the login
    node, so submit queues the canary."""
    for link in (tmp_path / "my tools" / "prism", tmp_path / "home" / "bin" / "prism"):
        link.parent.mkdir(parents=True)
        link.symlink_to(PRISM)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    _write_site(tmp_path, install={"bin": bin_.format(tmp=tmp_path)})
    code, doc = _submit(capsys)
    assert (code, doc.get("submitted")) == (
        0,
        [{"job_id": CANARY_ID, "role": "canary", "attempt": 1, "handle": "1001"}],
    )


def test_submit_conflicts(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plan that changed since the first submit is a context_conflict that
    submits nothing."""
    _seed_campaign(tmp_path)
    Path("plan.yaml").write_text(yaml.safe_dump({**LOOP_PLAN, "intent": "other"}))
    code, doc = _submit(capsys)
    msg = f"plan.yaml differs from {tmp_path / DIR / 'plan.yaml'}; start a new campaign"
    assert (code, doc["error"]["details"]) == (2, [{"loc": "plan", "msg": msg}])
    assert not (fake / "sbatch.count").exists()


def test_submit_quick_profile(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--profile quick` stores the plan as the campaign's plan with `duration_s` 30
    on each `coord.lock` job, whose `duration_s` defaults to 300. So the plan jobs
    get other ids, and the canary keeps its own. A rerun of that copy needs no flag,
    and the original plan without it is another plan."""
    lock = {"scenario": "coord.lock", "target": "scratch", "ranks": 1}
    jobs = [
        {**lock, "name": "a", "params": {"ops_per_rank": 2}},
        {**lock, "name": "b", "params": {"ops_per_rank": 3}},
    ]
    plan = {**LOOP_PLAN, "intent": "two locks", "jobs": jobs}
    Path("plan.yaml").write_text(yaml.safe_dump(plan))
    code, doc = _submit(capsys, "--profile", "quick")
    assert (code, [s["job_id"] for s in doc["submitted"]]) == (0, [CANARY_ID])
    copy = tmp_path / DIR / "plan.yaml"
    assert yaml.safe_load(copy.read_text())["jobs"] == [
        {**lock, "name": "a", "params": {"ops_per_rank": 2, "duration_s": 30}},
        {**lock, "name": "b", "params": {"ops_per_rank": 3, "duration_s": 30}},
    ]
    campaign = json.loads((tmp_path / DIR / "campaign.json").read_text())
    assert [j["job_id"] for j in campaign["jobs"]] == [CANARY_ID, *QUICK_IDS]
    argv = ["remote", "submit", "--site", "site.yaml", "--plan", str(copy)]
    argv += ["--campaign", DIR, "--max-node-hours", "10", "--json"]
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["submitted"] == []
    code, doc = _submit(capsys)
    assert (code, doc["error"]["details"][0]["loc"]) == (2, "plan")


@_SLOW
def test_submit_expands_differently(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A job id the login node did not expand is a context_conflict that submits
    nothing."""
    path = _seed_campaign(tmp_path)
    local = Campaign.model_validate_json(path.read_text())
    other = local.jobs[0].model_copy(
        update={"job_id": "ffffffffffff", "state": "planned", "attempt": 0}
    )
    write_campaign(local.model_copy(update={"jobs": [other, *local.jobs[1:]]}), path)
    code, doc = _submit(capsys)
    msg = (
        "the login node expanded no job ffffffffffff; its PRISM expands this plan "
        "differently"
    )
    assert (code, doc["error"]["details"]) == (2, [{"loc": "plan", "msg": msg}])
    assert not (fake / "sbatch.count").exists()


def test_shared_baseline_runs_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Jobs whose criteria share a `baseline_target` run each baseline cell once, as
    a job of the first job that lists it: one campaign job, one manifest row, one
    `plan expand` row without a site, and one job dir in the submit.sh argv.
    `evaluate` reads its one record on both sides that compare against it. On the
    shipped local site, one node, the campaign refuses the plan's cross_node cells
    before it spends a slot, so the rest runs on nodes of 1 rank."""
    path = ROOT / "tests" / "fixtures" / "plans" / "ab-publish.yaml"
    plan = load_plan(path)
    shipped = load_site(str(ROOT / "sites" / "local.yaml"))
    with pytest.raises(UsageError) as err:
        campaign_module._new_jobs(plan, shipped)
    msg = (
        "placement=cross_node needs at least 2 nodes, the job has 1; "
        "set placement=same_node"
    )
    assert (err.value.kind, err.value.details) == (
        ErrorKind.VALIDATION,
        [{"loc": f"jobs[{i}].ranks", "msg": msg} for i in (0, 1)],
    )
    launch = shipped.launch.model_copy(update={"ranks_per_node": 1})
    assert shipped.limits is not None
    limits = shipped.limits.model_copy(update={"max_nodes": 4})
    site = shipped.model_copy(update={"launch": launch, "limits": limits})
    picked = [j for j in campaign_module._new_jobs(plan, site) if j.role == "plan"]
    # 12 planned cells. Per repeat, publish on btrfs and on the sshfs baseline, then
    # publish2 on btrfs2 and on the same sshfs cell, which runs once.
    want = [
        ("publish", "129b19050dcc"),
        ("publish", "57c5b6e69101"),
        ("publish2", "13e6dbab22b2"),
        ("publish", "e1317782f8c4"),
        ("publish", "a8da99314aa2"),
        ("publish2", "f432bea45d11"),
        ("publish", "60835e09e72a"),
        ("publish", "dc3e15b1700b"),
        ("publish2", "156ccd2310c8"),
    ]
    assert [(j.job, j.job_id) for j in picked] == want
    manifest, _ = write_expansion(site, plan, expand(plan, site), tmp_path)
    assert [(row["job"], row["job_id"]) for row in manifest["jobs"]] == want
    argv_expand = ["plan", "expand", str(path), "--out", str(tmp_path / "bare")]
    assert cli.main([*argv_expand, "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)["jobs"]
    assert [(row["job"], row["job_id"]) for row in listed] == want

    argv: list[str] = []

    def run_step(
        _: Access, _step: str, _sh: str, args: list[str], _s: int, **_kw: Any
    ) -> StepResult:
        argv.extend(args)
        return StepResult([])

    monkeypatch.setattr(campaign_module, "run_step", run_step)
    assert site.access is not None
    campaign = _campaign(*picked)
    campaign_module._submit_step(
        site,
        "site.yaml",
        site.access,
        campaign,
        plan,
        "",
        picked,
        preflight=False,
        stage=True,
        **_taking(campaign, picked, tmp_path / "step.json"),
    )
    assert (argv[14], argv[15::4]) == (
        "60",
        [f"{REMOTE}/jobs/{job_id}" for _, job_id in want],
    )

    phase = make_phase([(0, 10**9, 0, 10)], name="publish")
    specs = {p.spec.job_id: p.spec for p in expand(plan)}
    records = [
        ran_job(make_record(phase, run_id=j.job_id), specs[j.job_id]) for j in picked
    ]
    # Identical records on both sides: a ratio of 1, and no vary key changed.
    assert [(r.job, r.reason) for r in evaluate(plan, records).results] == [
        ("publish", "vary keys did not change: fs_type, user_id"),
        ("publish", None),
        ("publish2", "vary keys did not change: fs_type, tool.platform, user_id"),
    ]


def _deploy_site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write `site.yaml` in deploy mode and a stub wheelhouse, put PyPI out of
    reach, and return the wheelhouse. The stubs hold no modules, so the bundle
    imports the venv's. The wrapper needs a deps/<tag> dir, so one stub is a
    platform wheel."""
    for name in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    # The deploy record this test writes stays out of the session cache that later
    # tests read.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    # A Linux glibc login node whatever this host is. A real deploy needs this
    # machine's wheels.
    arch = platform.machine() if sys.platform == "linux" else "x86_64"
    py = f"cp{sys.version_info[0]}{sys.version_info[1]}"
    house = tmp_path / "wh"
    house.mkdir()
    for dist in RUNTIME_DISTS:
        name = dist.replace("-", "_")
        tags = "py3-none-any"
        if name == "pydantic_core":
            tags = f"{py}-{py}-manylinux_2_17_{arch}"
        whl = house / f"{name}-{metadata.version(dist)}-{tags}.whl"
        with zipfile.ZipFile(whl, "w") as archive:
            archive.writestr(f"{name}.txt", "")
    install = {"python": sys.executable, "platforms": [f"{py}-{arch}-glibc"]}
    _write_site(tmp_path, install=install)
    return house


def _deploy(capsys: pytest.CaptureFixture[str], house: Path, site: str) -> str:
    deploy = ["remote", "deploy", "--site", site, "--wheelhouse", str(house)]
    assert cli.main([*deploy, "--json"]) == 0
    digest: str = json.loads(capsys.readouterr().out)["digest"]
    return digest


def _probe_libc(patched: pytest.MonkeyPatch, version: str) -> None:
    """Make the login-node probe report libc `version`, the only fact deploy reads."""
    facts = SimpleNamespace(libc=SimpleNamespace(version=version))
    patched.setattr(bundle_module, "probe", lambda *_: facts)


def _stub_deploy(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, house: Path
) -> str:
    """Deploy `site.yaml` with a stub install step in place of deploy.sh, which
    test_deploy_then_submit runs, and return the bundle digest."""
    with monkeypatch.context() as patched:
        patched.setattr(
            bundle_module, "run_step", lambda *_: StepResult([b"installed"])
        )
        return _deploy(capsys, house, "site.yaml")


def test_deploy_document(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A promoted deploy names the bundle's wrapper and the current link's wrapper
    under <workdir>/prism. The READY it hands deploy.sh names `SHA256SUMS` as the
    manifest that submit checks."""
    house = _deploy_site(tmp_path, monkeypatch)
    _probe_libc(monkeypatch, "2.28")
    steps: list[list[str]] = []

    def step(_access: Any, _name: str, _script: str, args: list[str], _t: int) -> Any:
        steps.append(args)
        return StepResult([b"installed"])

    monkeypatch.setattr(bundle_module, "run_step", step)
    deploy = ["remote", "deploy", "--site", "site.yaml", "--wheelhouse", str(house)]
    assert cli.main([*deploy, "--promote", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    root = tmp_path / "w" / "prism"
    assert (doc["bin"], doc["current"], doc["reused"], doc["promoted"]) == (
        f"{root}/{doc['digest']}/bin/prism",
        f"{root}/current/bin/prism",
        False,
        True,
    )
    ready = json.loads(steps[0][2])
    assert (ready["digest"], ready["manifest"], ready["tar"]) == (
        doc["digest"],
        "SHA256SUMS",
        "bundle.tar",
    )


def test_deploy_skips_a_wheelhouse_file_with_a_short_name(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A .whl file without a wheel name's fields does not change the bundle."""
    house = _deploy_site(tmp_path, monkeypatch)
    _probe_libc(monkeypatch, "2.28")
    digest = _stub_deploy(capsys, monkeypatch, house)
    (house / "x.whl").touch()
    assert _stub_deploy(capsys, monkeypatch, house) == digest


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        pytest.param(
            b"<html>proxy error</html>",
            "Expecting value: line 1 column 1 (char 0)",
            id="not-json",
        ),
        pytest.param(
            b'{"info": {"version": "caf\xe9"}}',
            "'utf-8' codec can't decode byte 0xe9 in position 25: "
            "invalid continuation byte",
            id="not-utf8",
        ),
        pytest.param(b"{}", None, id="empty-object"),
        pytest.param(b'{"info": {"version": "1.0"}}', None, id="no-urls"),
        pytest.param(b'{"urls": []}', None, id="no-info"),
        pytest.param(b'{"info": {}, "urls": []}', None, id="no-version"),
        pytest.param(
            b'{"info": {"version": "1.0"}, "urls": ['
            b'{"filename": "pydantic-1.0-py3-none-any.whl", '
            b'"url": "https://example.invalid/pydantic-1.0-py3-none-any.whl"}]}',
            None,
            id="no-digests",
        ),
        pytest.param(
            b'{"info": {"version": "1.0"}, "urls": [{"filename": "x.whl", '
            b'"url": "https://example.invalid/x.whl", "digests": {"sha256": "'
            + b"0" * 64
            + b'"}}]}',
            None,
            id="short-wheel-name",
        ),
        pytest.param(
            b'{"info": {"version": "1.0"}, "urls": [{"filename": "a-b-c-d.whl", '
            b'"url": "https://example.invalid/a-b-c-d.whl", "digests": {"sha256": "'
            + b"0" * 64
            + b'"}}]}',
            None,
            id="four-field-wheel-name",
        ),
    ],
)
def test_deploy_refuses_an_invalid_pypi_release(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    body: bytes,
    reason: str | None,
) -> None:
    """Deploy builds a bundle from valid PyPI releases and names the distribution
    and version when a release body is not JSON or lacks the required fields."""
    house = _deploy_site(tmp_path, monkeypatch)
    _probe_libc(monkeypatch, "2.28")
    pypi = tmp_path / "pypi"
    for path in house.glob("*.whl"):
        dist, version, _ = path.name.split("-", 2)
        release = pypi / dist.replace("_", "-") / version / "json"
        release.parent.mkdir(parents=True)
        wheel = {
            "filename": path.name,
            "url": path.as_uri(),
            "digests": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
        }
        release.write_text(json.dumps({"info": {"version": version}, "urls": [wheel]}))
    monkeypatch.setattr(bundle_module, "PYPI", pypi.as_uri())
    monkeypatch.setattr(
        bundle_module, "run_step", lambda *_: StepResult([b"installed"])
    )
    argv = ["remote", "deploy", "--site", "site.yaml", "--json"]
    assert cli.main(argv) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["reused"] is False
    [record] = (tmp_path / "cache" / "prism" / "deployed").iterdir()
    assert record.read_text().strip() == doc["digest"]

    version = metadata.version("pydantic")
    (pypi / "pydantic" / version / "json").write_bytes(body)
    msg = (
        f"the PyPI release for pydantic {version} "
        "does not hold the fields that deploy reads"
        if reason is None
        else f"cannot parse the PyPI release for pydantic {version} as JSON: {reason}"
    ) + "; set HTTPS_PROXY or pass --wheelhouse DIR"
    assert (cli.main(argv), json.loads(capsys.readouterr().out)) == (
        3,
        {
            "error": {
                "kind": "missing_dependency",
                "message": msg,
                "rank": None,
                "details": [{"loc": "--wheelhouse", "msg": msg}],
            }
        },
    )


@_SLOW
def test_submit_deployed(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Submit refuses a site this laptop has not deployed to before it writes a
    campaign dir. A campaign refused because its bundle is missing runs on the one
    a later deploy installs, and keeps it once a job has gone out. The submit
    that the missing bundle refused and the one that sends the canary each add
    an `uploads` id, which the uploaded copy lists too, and the two submits
    that send no job add none. The staging itself is test_submit_canary's. Its
    submits run the bundle's prism three times and take about 2 s, so it runs
    with the integration tests."""
    house = _deploy_site(tmp_path, monkeypatch)
    _probe_libc(monkeypatch, "2.28")
    monkeypatch.setenv("FAKE_CLUSTER", "c9")
    version = prism_bench.__version__
    code, doc = _submit(capsys)
    msg = f"this laptop has not deployed prism {version} to site c1; {DEPLOY}"
    assert (code, doc["error"]["details"]) == (3, [{"loc": "install.bin", "msg": msg}])
    assert not (tmp_path / DIR).exists()
    with monkeypatch.context() as patched:
        patched.setattr(campaign_module, "deployed_digest", lambda *_: DIGEST)
        code, doc = _submit(capsys)
    msg = f"bundle {DIGEST} is not deployed; {DEPLOY}"
    assert (code, doc["error"]["details"]) == (3, [{"loc": "install.bin", "msg": msg}])

    digest = _stub_deploy(capsys, monkeypatch, house)
    bundle = tmp_path / "w" / "prism" / digest
    (bundle / "bin").mkdir(parents=True)
    (bundle / "bin" / "prism").write_text(f'#!/bin/sh\nexec {PRISM} "$@"\n')
    (bundle / "bin" / "prism").chmod(0o755)
    (bundle / "READY").write_text(f'{{"digest": "{digest}"}}\n')
    code, doc = _submit(capsys)
    canary = {"job_id": CANARY_ID, "role": "canary", "attempt": 1, "handle": "1001"}
    assert (code, doc["submitted"]) == (0, [canary])
    remote = tmp_path / "w" / "campaigns" / "q1"
    site = yaml.safe_load((remote / "site.yaml").read_text())
    assert site["install"]["bin"] == f"{bundle}/bin/prism"
    launch = remote / "canary" / "jobs" / CANARY_ID / "launch.sh"
    assert f"{bundle}/bin/prism run selftest.sleep" in launch.read_text()
    # Once a job has gone out, the campaign keeps the bundle it ran on, and no
    # longer needs this laptop's deploy record.
    for record in (DIGEST, None):
        with monkeypatch.context() as patched:
            patched.setattr(campaign_module, "deployed_digest", lambda *_, d=record: d)
            assert _submit(capsys)[1]["submitted"] == []
    local = Campaign.model_validate_json((tmp_path / DIR / "campaign.json").read_text())
    deployed = CampaignDeploy(version=version, digest=digest)
    first = _first_campaign(tmp_path)
    want = {"deploy": deployed, "cluster": "c9", "nonce": local.nonce}
    assert local == first.model_copy(
        update={**want, "max_node_hours": 10.0, "uploads": local.uploads}
    )
    uploaded = json.loads((remote / "campaign.json").read_text())
    assert (len(local.uploads), uploaded["uploads"]) == (2, local.uploads)


def test_submit_treats_a_deploy_record_that_is_not_utf8_as_missing(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Submit names the digest that a good deploy record holds, and treats a record
    with a non-UTF-8 byte as missing before it creates a campaign dir."""
    house = _deploy_site(tmp_path, monkeypatch)
    _probe_libc(monkeypatch, "2.28")
    digest = _stub_deploy(capsys, monkeypatch, house)
    [record] = (tmp_path / "cache" / "prism" / "deployed").iterdir()
    msg = f"bundle {digest} is not deployed; run prism remote deploy --site site.yaml"
    assert _submit(capsys) == (
        3,
        {
            "error": {
                "kind": "missing_dependency",
                "message": msg,
                "rank": None,
                "details": [{"loc": "install.bin", "msg": msg}],
            }
        },
    )
    record.write_bytes(digest.encode()[:-1] + b"\xe9\n")
    msg = (
        f"this laptop has not deployed prism {prism_bench.__version__} to site c1; "
        "run prism remote deploy --site site.yaml"
    )
    other = "laptop2/campaigns/q1"
    assert _submit(capsys, campaign=other) == (
        3,
        {
            "error": {
                "kind": "missing_dependency",
                "message": msg,
                "rank": None,
                "details": [{"loc": "install.bin", "msg": msg}],
            }
        },
    )
    assert not (tmp_path / other).exists()


def test_deploy_record_keys(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deploy record matches only the site and bundle inputs it was made for.
    Another site with the same inputs, login node, install.python, source tree,
    runtime pin, or libc misses it."""
    house = _deploy_site(tmp_path, monkeypatch)
    _probe_libc(monkeypatch, "2.28")
    digest = _stub_deploy(capsys, monkeypatch, house)
    site_b = yaml.safe_load(Path("site.yaml").read_text())
    site_b.update(name="c2", access={"via": "local", "workdir": str(tmp_path / "w2")})
    Path("b.yaml").write_text(yaml.safe_dump(site_b))
    code, doc = _submit(capsys, site="b.yaml", campaign="prism-work/c2/campaigns/q1")
    msg = (
        f"this laptop has not deployed prism {prism_bench.__version__} to site c2; "
        "run prism remote deploy --site b.yaml"
    )
    assert (code, doc["error"]["details"]) == (3, [{"loc": "install.bin", "msg": msg}])
    assert not (tmp_path / "prism-work" / "c2").exists()

    profile = load_site("site.yaml")
    assert profile.access is not None
    ssh = SshAccess(via="ssh", host="login2", workdir=profile.access.workdir)
    assert deployed_digest(profile, ssh) is None
    python = profile.install.model_copy(update={"python": "/usr/bin/python3"})
    other = profile.model_copy(update={"install": python})
    assert deployed_digest(other, profile.access) is None
    dist_version = metadata.version
    patches = [
        ("source_hash", lambda _: hashlib.sha256(b"another tree")),
        ("metadata", SimpleNamespace(version=lambda d: dist_version(d) + ".1")),
    ]
    for name, value in patches:
        with monkeypatch.context() as patched:
            patched.setattr(bundle_module, name, value)
            assert deployed_digest(profile, profile.access) is None
    with monkeypatch.context() as patched:
        _probe_libc(patched, "2.17")
        assert deployed_digest(profile, profile.access) is None
    assert deployed_digest(profile, profile.access) == digest


@_SLOW
@pytest.mark.skipif(sys.platform != "linux", reason="deploy probes for glibc")
def test_deploy_then_submit(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With PyPI unreachable, a `--wheelhouse` deploy, whose wheels are not PyPI's,
    installs the bundle that the staged site and every launch.sh of the next
    submit run."""
    house = _deploy_site(tmp_path, monkeypatch)
    bundle = tmp_path / "w" / "prism" / _deploy(capsys, house, "site.yaml")
    assert _submit(capsys)[0] == 0
    remote = tmp_path / "w" / "campaigns" / "q1"
    site = yaml.safe_load((remote / "site.yaml").read_text())
    assert site["install"]["bin"] == f"{bundle}/bin/prism"
    launch = (remote / "canary" / "jobs" / CANARY_ID / "launch.sh").read_text()
    assert f"{bundle}/bin/prism run selftest.sleep" in launch


@_SLOW
@pytest.mark.skipif(sys.platform != "linux", reason="deploy needs Linux wheels")
@pytest.mark.parametrize("case", ["unreadable", "absent", "no-digest"])
def test_deploy_bundle_ready_grep(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Two deploys can take over 2 s because each builds the bundle."""
    if case == "unreadable" and os.geteuid() == 0:
        pytest.skip("root can read a file at mode 000")
    house = _deploy_site(tmp_path, monkeypatch)
    digest = _deploy(capsys, house, "site.yaml")
    root = tmp_path / "w" / "prism"
    link = root / digest
    target = link.readlink()
    ready = link / "READY"
    if case == "absent":
        ready.unlink()
    elif case == "no-digest":
        ready.write_text("{}\n")
    else:
        ready.chmod(0)
    argv = ["remote", "deploy", "--site", "site.yaml", "--wheelhouse", str(house)]
    try:
        code = cli.main([*argv, "--json"])
        doc = json.loads(capsys.readouterr().out)
    finally:
        if case == "unreadable":
            (root / target / "READY").chmod(0o644)
    copies = sorted(p.name for p in root.glob(f"{digest}-*"))
    if case == "unreadable":
        _assert_remote_read_error((code, doc), "deploy", ready)
        assert (copies, link.readlink()) == ([target.name], target)
    else:
        assert (code, doc["digest"], doc["reused"]) == (0, digest, False)
        assert len(copies) == 2
        assert sorted([target.name, link.readlink().name]) == copies


# The workdir layouts of `_workdir_layout`, which deploy and submit accept or refuse.
WORKDIR_LAYOUTS = [
    "own",
    "missing",
    "link",
    "link-open",
    "open",
    "group",
    "others",
    "other",
    "parent",
    "parent-owner",
    "link-in-open",
    "link-to-open",
    "prism",
    "campaigns",
    "unlisted",
    "shut",
    "parent-shut",
]
# The layouts of `_workdir_layout` that this user cannot list or enter, which root
# can, and which `_reopen` makes readable again.
SHUT_LAYOUTS = {"unlisted", "shut", "parent-shut"}
# The end of the msg for a workdir, or a dir PRISM makes in it, that group or
# others can write.
UNTRUSTED = (
    "is writable by group or others, so another user could have changed what it "
    "holds; remove it or choose another workdir, then deploy again"
)
NO_STICKY = (
    "is writable by group or others without the sticky bit; choose a workdir under "
    "a directory only you or root can write"
)


def _on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, body: str
) -> None:
    """Put an executable `name` with the sh `body` first on PATH."""
    stub = _stub(tmp_path / "stub", name, f"{body}\n")
    monkeypatch.setenv("PATH", f"{stub.parent}:{os.environ['PATH']}")


def _on_grep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: Path,
    pattern: str,
    body: str = "printf 'grep: %s: Input/output error\\n' \"$3\" >&2\nexit 2",
) -> None:
    real = shutil.which("grep")
    assert real is not None
    _on_path(
        tmp_path,
        monkeypatch,
        "grep",
        f'if [ "$#" -eq 3 ] && [ "$2" = {shlex.quote(pattern)} ] '
        f'&& [ "$3" = {shlex.quote(str(path))} ]; then\n{body}\nfi\n'
        f'exec {shlex.quote(real)} "$@"',
    )


@_SLOW
@pytest.mark.parametrize("case", ["local", "slurm", "absent"])
def test_submit_reads_launch_before_preflight(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Submit reads each canary launch.sh before preflight and reports "cannot read"
    without sending a job if the file is unreadable or gone, under local and Slurm
    alike. The submit stages two plans and can take over 2 s."""
    if os.geteuid() == 0:
        pytest.skip("root reads every file")
    if case != "slurm" and sys.platform != "linux":
        pytest.skip("the local scheduler needs Linux")
    remote = tmp_path / "w" / "campaigns" / "q1"
    launch = remote / "canary" / "jobs" / CANARY_ID / "launch.sh"
    spool = tmp_path / "spool"
    path = shlex.quote(str(launch))
    prism = shlex.quote(PRISM)
    body = f'exec {prism} "$@"\n'
    if case == "absent":
        cat = shutil.which("cat")
        assert cat is not None
        _on_path(
            tmp_path,
            monkeypatch,
            "cat",
            f'if [ "$#" -eq 1 ] && [ "$1" = {path} ]; then\n'
            f"  rm -f {path}\n"
            f'fi\nexec {shlex.quote(cat)} "$@"',
        )
    else:
        body = (
            'if [ "$1 $2" = "plan expand" ]; then\n'
            f'  {prism} "$@" || exit\n'
            f"  if [ -f {path} ]; then chmod 000 {path}; fi\n"
            "  exit 0\nfi\n"
        ) + body
    bin_ = _stub(tmp_path / "prism-bin", "prism", body)
    install = {"bin": str(bin_)}
    if case == "slurm":
        _write_site(tmp_path, install=install)
    else:
        monkeypatch.setenv("PRISM_LOCAL_SPOOL", str(spool))
        _write_site(
            tmp_path, scheduler="local", launch={"command": "true"}, install=install
        )
    code, doc = _submit(capsys)
    _assert_remote_read_error((code, doc), "submit", launch)
    assert not (remote / "owner").exists()
    assert not (remote / "campaign.json").exists()
    assert not (launch.parent / "attempts" / "1").exists()
    assert not (spool / ".ticket").exists()
    assert not (fake / "sbatch.count").exists()


@_SLOW
@pytest.mark.parametrize(
    "case",
    [
        *(
            pytest.param(
                case,
                marks=pytest.mark.skipif(
                    sys.platform != "linux", reason="the local scheduler needs Linux"
                ),
            )
            for case in ("unreadable", "no-time", "readable")
        ),
        "slurm-refusal",
    ],
)
def test_submit_local_preflight_grep(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Pin the launch detail when the preflight grep fails after bash -n.

    The stubs make grep fail or remove the time line, or refuse Slurm's
    test-only call. Staging the two plans can take over 2 s.
    """
    remote = tmp_path / "w" / "campaigns" / "q1"
    launch = remote / "canary" / "jobs" / CANARY_ID / "launch.sh"
    spool = tmp_path / "spool"
    if case == "slurm-refusal":
        _on_path(
            tmp_path,
            monkeypatch,
            "sbatch",
            'if [ "$1" = --test-only ]; then\n'
            "  echo 'sbatch: error: Invalid account' >&2\n  exit 4\nfi\n"
            f'exec {shlex.quote(str(FAKESLURM / "sbatch"))} "$@"',
        )
    else:
        _write_site(tmp_path, scheduler="local", launch={"command": "true"})
        monkeypatch.setenv("PRISM_LOCAL_SPOOL", str(spool))
        pattern = "^#PRISM_LOCAL --time=[0-9][0-9]*$"
        if case == "unreadable":
            _on_grep(tmp_path, monkeypatch, launch, pattern)
        elif case == "no-time":
            _on_grep(
                tmp_path,
                monkeypatch,
                launch,
                pattern,
                "sed -i '/^#PRISM_LOCAL --time=/d' \"$3\"",
            )
    code, doc = _submit(capsys)
    attempt = launch.parent / "attempts" / "1"
    if case == "readable":
        assert (code, [j["job_id"] for j in doc["submitted"]]) == (0, ["e4ffe6018c13"])
        deadline = time.monotonic() + HANG_S
        while not (attempt / "exit_code").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (attempt / "exit_code").read_text() == "0\n"
        return
    if case == "unreadable":
        msg = f"grep: {launch}: Input/output error"
    else:
        msg = (
            "sbatch: error: Invalid account"
            if case == "slurm-refusal"
            else "local jobs need limits.max_job_minutes"
        )
    assert (code, doc["error"]) == (
        2,
        {
            "kind": "validation",
            "message": "the scheduler rejects job e4ffe6018c13",
            "rank": None,
            "details": [{"loc": "launch", "msg": msg}],
        },
    )
    assert not (remote / "owner").exists()
    assert not (remote / "campaign.json").exists()
    assert not attempt.exists()
    assert not (spool / ".ticket").exists()
    assert not (fake / "sbatch.count").exists()


def _workdir_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> tuple[Path, str | None]:
    """Make the workdir `layout` names under `tmp_path`, and return it with the msg
    of the workdir check that refuses it, or None when it passes. `own` is a dir
    this user owns at mode 0700, `missing` a path two dirs below `tmp_path` that
    does not exist, and `link` a link this user owns to `own`. `link-open` links
    to that dir at 0777, and `open`, `group`, and `others` are that dir at 0777,
    0770, and 0703. `other` puts an `id` that prints uid 4242 first on PATH, so the
    dir reads as another user's. `parent` sits in a dir others can write without
    the sticky bit, and `parent-owner` in a dir that an `ls` first on PATH reports
    as uid 4242's. `link-in-open` is a link in such an open dir, and
    `link-to-open` a link to a dir inside one. `prism` and `campaigns` hold a
    `prism` or `campaigns` dir that others can write. `unlisted` and `shut` are
    that dir at 0300 and 0600, which this user cannot list or enter, and
    `parent-shut` sits in a dir at 0600, which this user cannot enter."""
    if layout in SHUT_LAYOUTS and os.geteuid() == 0:
        pytest.skip("root reads and enters every path")
    real = tmp_path / "real"
    real.mkdir()
    real.chmod(0o700)
    shared = tmp_path / "shared"
    match layout:
        case "own":
            return real, None
        case "missing":
            return tmp_path / "new" / "w", None
        case "link" | "link-open":
            link = tmp_path / "link"
            link.symlink_to(real)
            if layout == "link":
                return link, None
            real.chmod(0o777)
            return link, f"workdir {link} at {real} {UNTRUSTED}"
        case "open" | "group" | "others":
            real.chmod({"open": 0o777, "group": 0o770, "others": 0o703}[layout])
            return real, f"workdir {real} {UNTRUSTED}"
        case "other":
            _on_path(tmp_path, monkeypatch, "id", "echo 4242")
            msg = f"workdir {real} is owned by uid {os.getuid()}, not by this user"
            return real, f"{msg} (uid 4242)"
        case "parent" | "parent-owner":
            shared.mkdir()
            shared.chmod(0o777 if layout == "parent" else 0o700)
            (shared / "w").mkdir()
            (shared / "w").chmod(0o700)
            if layout == "parent":
                return shared / "w", f"{shared}, above workdir {shared}/w, {NO_STICKY}"
            ls = shutil.which("ls")
            # `ls -ldn DIR` prints the mode, the link count, then the uid.
            _on_path(
                tmp_path,
                monkeypatch,
                "ls",
                f'if [ "$2" = "{shared}" ]; then {ls} "$@" | '
                f"awk '{{ $3 = 4242; print }}'; else exec {ls} \"$@\"; fi",
            )
            msg = f"{shared}, above workdir {shared}/w, is owned by uid 4242"
            return shared / "w", f"{msg}, not by this user (uid {os.getuid()}) or root"
        case "link-in-open" | "link-to-open":
            shared.mkdir()
            shared.chmod(0o777)
            if layout == "link-in-open":
                link = shared / "link"
                link.symlink_to(real)
            else:
                link = tmp_path / "link"
                (shared / "real").mkdir()
                (shared / "real").chmod(0o700)
                link.symlink_to(shared / "real")
            return link, f"{shared}, above workdir {link}, {NO_STICKY}"
        case "unlisted" | "shut":
            real.chmod(0o300 if layout == "unlisted" else 0o600)
            return real, f"cannot read {real}"
        case "parent-shut":
            (shared / "w").mkdir(parents=True)
            shared.chmod(0o600)
            return shared / "w", f"cannot read {shared}"
    name = "prism" if layout == "prism" else "campaigns"
    (real / name).mkdir()
    (real / name).chmod(0o777)
    return real, f"{real}/{name} {UNTRUSTED}"


def _reopen(tmp_path: Path) -> None:
    """Give back the modes that the layouts of `SHUT_LAYOUTS` took, so a test can
    look under the workdir."""
    for name in ("real", "shared"):
        if (tmp_path / name).is_dir():
            (tmp_path / name).chmod(0o700)


def _marking_deploy(marker: Path) -> tuple[str, str]:
    """Return a deploy script and digest for a bundle that marks each wrapper call."""
    files = {
        "bin/prism": (f'#!/bin/sh\n: >>"{marker}"\n'.encode(), 0o755),
        "src/prism_bench/m.py": (b"x = 1\n", 0o644),
    }
    sums = [
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, (data, _) in files.items()
    ]
    files["SHA256SUMS"] = ("".join(sums).encode(), 0o644)
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for name, (data, mode) in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), mode
            tar.addfile(info, io.BytesIO(data))
    archive = out.getvalue()
    return bundle_module.deploy_script(archive), hashlib.sha256(archive).hexdigest()[
        :12
    ]


@pytest.mark.parametrize("layout", WORKDIR_LAYOUTS)
def test_deploy_workdir_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """The deploy step installs into a workdir that only this user owns and can
    write, also through a link this user owns. It refuses any other workdir, and
    one that it cannot list or reach, with one error at `remote.deploy` before it
    marks, unpacks, or runs anything there."""
    workdir, msg = _workdir_layout(tmp_path, monkeypatch, layout)
    marker = tmp_path / "ran"
    script, digest = _marking_deploy(marker)
    ready = json.dumps({"digest": digest})
    args = [str(workdir), digest, ready, "0", sys.executable]
    access = LocalAccess(via="local")
    if msg is None:
        assert run_step(access, "deploy", script, args, 30).lines == ["installed"]
        assert (workdir / "prism" / digest / "READY").read_text() == f"{ready}\n"
        assert marker.exists()
        made = [workdir / "prism", *([workdir] if layout == "missing" else [])]
        assert [p.stat().st_mode & 0o777 for p in made] == [0o700] * len(made)
        return
    with pytest.raises(ScenarioError) as info:
        run_step(access, "deploy", script, args, 30)
    _reopen(tmp_path)
    assert info.value.details == [{"loc": "remote.deploy", "msg": msg}]
    assert not marker.exists()
    assert not (workdir / ".prism-root").exists()
    assert not (workdir / "prism" / digest).exists()


@pytest.mark.parametrize("layout", WORKDIR_LAYOUTS)
def test_submit_workdir_check(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
) -> None:
    """Submit stages and submits the canary under a workdir that only this user
    owns and can write, also through a link this user owns. It refuses any other
    workdir, and one that it cannot list or reach, with exit 4 at `remote.submit`
    before it runs `install.bin` or writes there."""
    workdir, msg = _workdir_layout(tmp_path, monkeypatch, layout)
    marker = tmp_path / "ran"
    bin_ = tmp_path / "bin" / "prism"
    bin_.parent.mkdir()
    bin_.write_text(f'#!/bin/sh\n: >>"{marker}"\nexec {PRISM} "$@"\n')
    bin_.chmod(0o755)
    access = {"via": "local", "workdir": str(workdir)}
    _write_site(tmp_path, install={"bin": str(bin_)}, access=access)
    code, doc = _submit(capsys)
    _reopen(tmp_path)
    if msg is None:
        assert (code, [job["job_id"] for job in doc["submitted"]]) == (0, [CANARY_ID])
        canary = workdir / "campaigns" / "q1" / "canary" / "jobs" / CANARY_ID
        assert (canary / "launch.sh").exists()
        made = [workdir / "campaigns", workdir / "campaigns" / "q1"]
        made += [workdir] if layout == "missing" else []
        assert [p.stat().st_mode & 0o777 for p in made] == [0o700] * len(made)
        return
    assert (code, doc["error"]["kind"]) == (4, "io_error")
    assert doc["error"]["details"] == [{"loc": "remote.submit", "msg": msg}]
    assert not marker.exists()
    assert not (workdir / "campaigns" / "q1").exists()


def test_later_steps_check_the_workdir(fake: Path, tmp_path: Path) -> None:
    """A redeploy into a workdir that holds `.prism-root` and a bundle, and a
    submit step after the first, which stages nothing, check the workdir too, so
    they refuse a workdir that group or others came to write after the first
    deploy."""
    workdir = tmp_path / "w"
    deploy, digest = _marking_deploy(tmp_path / "ran")
    args = [str(workdir), digest, json.dumps({"digest": digest}), "0", sys.executable]
    access = LocalAccess(via="local")
    assert run_step(access, "deploy", deploy, args, 30).lines == ["installed"]
    workdir.chmod(0o777)
    msg = f"workdir {workdir} {UNTRUSTED}"
    with pytest.raises(ScenarioError) as info:
        run_step(access, "deploy", deploy, args, 30)
    assert info.value.details == [{"loc": "remote.deploy", "msg": msg}]
    script = "".join(
        read_script(s) for s in ("workdir.sh", "slurm.sh", "owner.sh", "submit.sh")
    )
    remote = str(workdir / "campaigns" / "q1")
    later = ["- 0 0", str(workdir), remote, "q1", "", PRISM, prism_bench.__version__]
    later += ["", "", "", "", "0", "0", "30", "30"]
    with pytest.raises(ScenarioError) as info:
        run_step(access, "submit", script, later, 30)
    assert info.value.details == [{"loc": "remote.submit", "msg": msg}]


@pytest.mark.skipif(os.geteuid() == 0, reason="root can search a dir of mode 000")
def test_deploy_refuses_a_workdir_child_it_cannot_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deploy reports an unreadable child and leaves the installed bundle alone.

    The ls stub closes the workdir when prism_tree checks its last ancestor,
    after the workdir itself passed the check. This makes the child stat fail
    where deploy would otherwise take the child for a missing directory.
    """
    workdir = tmp_path.resolve() / "w"
    script, digest = _marking_deploy(tmp_path / "ran")
    args = [str(workdir), digest, json.dumps({"digest": digest}), "0", sys.executable]
    access = LocalAccess(via="local")
    assert run_step(access, "deploy", script, args, 30).lines == ["installed"]
    before = sorted(workdir.rglob("*"))
    ls = shutil.which("ls")
    assert ls is not None
    _on_path(
        tmp_path,
        monkeypatch,
        "ls",
        f'if [ "$*" = "-ldn /" ]; then chmod 000 {shlex.quote(str(workdir))}; fi\n'
        f'exec {shlex.quote(ls)} "$@"',
    )
    try:
        with pytest.raises(ScenarioError) as info:
            run_step(access, "deploy", script, args, 30)
    finally:
        workdir.chmod(0o700)
    assert (info.value.kind, info.value.details) == (
        ErrorKind.IO_ERROR,
        [{"loc": "remote.deploy", "msg": f"cannot read {workdir}/prism"}],
    )
    assert sorted(workdir.rglob("*")) == before


def test_remote_commands_expand_a_home_workdir(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `~/` workdir under via: local names this user's home in deploy and in the
    campaign steps, so submit stages the campaign there."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    install = {"bin": PRISM, "platforms": ["cp312-x86_64-glibc"]}
    _write_site(tmp_path, install=install, access={"via": "local", "workdir": "~/w"})
    site = load_site("site.yaml")
    assert bundle_module._deploy_access(site)[1] == f"{tmp_path}/home/w"
    _write_site(tmp_path, access={"via": "local", "workdir": "~/w"})
    code, doc = _submit(capsys)
    assert (code, [job["job_id"] for job in doc["submitted"]]) == (0, [CANARY_ID])
    canary = tmp_path / "home" / "w" / "campaigns" / "q1" / "canary" / "jobs"
    assert (canary / CANARY_ID / "launch.sh").exists()


def test_deploy_seals_the_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a umask of 002, deploy unpacks the bundle with dirs at 0755 and files
    at 0644 or 0755 into a `W/prism` at 0755, as an earlier PRISM left it. It
    reuses the copy only while every entry in it is this user's and no entry is
    writable by group or others, because `sha256sum -c` passes a module that
    `SHA256SUMS` does not list. The `writable` case of `test_submit_refusals`
    covers group write, and this test write by others and the owner."""
    workdir = tmp_path / "w"
    (workdir / "prism").mkdir(parents=True)
    (workdir / ".prism-root").touch()
    workdir.chmod(0o755)
    (workdir / "prism").chmod(0o755)
    script, digest = _marking_deploy(tmp_path / "ran")
    args = [str(workdir), digest, json.dumps({"digest": digest}), "0", sys.executable]
    access = LocalAccess(via="local")
    umask = os.umask(0o002)
    try:
        assert run_step(access, "deploy", script, args, 30).lines == ["installed"]
        root = (workdir / "prism" / digest).resolve()
        modes = {
            str(p.relative_to(root)): p.stat().st_mode & 0o777
            for p in [root, *root.rglob("*")]
        }
        assert run_step(access, "deploy", script, args, 30).lines == ["reused"]
        (root / "src").chmod(0o757)
        assert run_step(access, "deploy", script, args, 30).lines == ["installed"]
    finally:
        os.umask(umask)
    assert modes == {
        ".": 0o755,
        "READY": 0o644,
        "SHA256SUMS": 0o644,
        "bin": 0o755,
        "bin/prism": 0o755,
        "bundle.tar": 0o644,
        "src": 0o755,
        "src/prism_bench": 0o755,
        "src/prism_bench/m.py": 0o644,
    }
    fresh = (workdir / "prism" / digest).resolve()
    assert fresh != root
    sealed = ["sh", "-c", read_script("workdir.sh") + f'prism_sealed "{fresh}"\n']
    assert subprocess.run(sealed, check=False).returncode == 0
    # An `id` that prints another uid makes every entry read as another user's.
    _on_path(tmp_path, monkeypatch, "id", "echo 4242")
    assert subprocess.run(sealed, check=False).returncode == 1


def test_remote_failure_text(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without `--json`, a remote step that fails prints why on stderr, the
    `<loc>: <msg>` line of each detail, before the error line that names only the
    step, for submit and for deploy."""
    workdir, msg = _workdir_layout(tmp_path, monkeypatch, "open")
    _write_site(tmp_path, access={"via": "local", "workdir": str(workdir)})
    argv = ["remote", "submit", "--site", "site.yaml", "--plan", "plan.yaml"]
    assert cli.main([*argv, "--campaign", DIR, "--max-node-hours", "10"]) == 4
    assert capsys.readouterr().err.splitlines()[-2:] == [
        f"remote.submit: {msg}",
        "prism: error: the remote step submit failed",
    ]
    failed = ScenarioError(
        ErrorKind.IO_ERROR,
        "the remote step deploy failed",
        details=[{"loc": "remote.deploy", "msg": msg}],
    )

    def deploy(*_: object) -> None:
        raise failed

    monkeypatch.setattr(bundle_module, "deploy", deploy)
    assert cli.main(["remote", "deploy", "--site", "site.yaml"]) == 4
    assert capsys.readouterr().err.splitlines()[-2:] == [
        f"remote.deploy: {msg}",
        "prism: error: the remote step deploy failed",
    ]


def test_retry_states(capsys: pytest.CaptureFixture[str]) -> None:
    """--retry takes only the states a retry can follow."""
    argv = ["remote", "submit", "--site", "s", "--plan", "p", "--campaign", "c"]
    code = cli.main(
        [*argv, "--max-node-hours", "1", "--retry", "failed,done", "--json"]
    )
    doc = json.loads(capsys.readouterr().out)
    msg = "argument --retry: 'done' is not one of failed, lost, ambiguous"
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (2, "usage", msg)


def _seed_remote(root: Path, queue: str | None = "PENDING") -> Path:
    """Seed `_first_campaign` as if its submit ran: the local campaign dir with its
    site and plan, the owner file, the uploaded campaign.json and plan, the
    canary's claimed attempt with handle 1001, and, unless `queue` is None, the
    fake's entry for 1001 in that state. Return the canary's attempt dir."""
    _seed_campaign(root)
    remote = root / "w" / "campaigns" / "q1"
    remote.mkdir(parents=True)
    (remote / "owner").write_text(f"{NONCE} {PLAN_SHA256} {source_digest()} -\n")
    attempt = remote / "canary" / "jobs" / CANARY_ID / "attempts" / "1"
    attempt.mkdir(parents=True)
    (attempt / "handle").write_text("1001\n")
    (remote / "campaign.json").write_text(_upload_text(_first_campaign(root)))
    (remote / "plan.yaml").write_bytes((root / "plan.yaml").read_bytes())
    if queue is not None:
        jobs = root / "fake" / "state" / "jobs"
        jobs.mkdir(exist_ok=True)
        (jobs / "1001").write_text(f"{queue} prism:{CANARY_ID} prism-q1\n")
    return attempt


def test_status_refuses_a_file_on_the_path_to_the_campaign(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Status names a file in the campaign path and leaves the cache unchanged.

    Replacing the campaigns directory with a file must not make the campaign
    look as though it has no owner file or markers.
    """
    _seed_remote(tmp_path)
    code, doc = _status(capsys)
    assert (code, doc["jobs"][0]["state"]) == (0, "submitted")
    local = tmp_path / DIR / "campaign.json"
    before = local.read_bytes()
    path = tmp_path / "w" / "campaigns"
    path.rename(path.with_name("saved"))
    path.touch()
    assert _status(capsys) == _remote_read_error("status", path)
    assert local.read_bytes() == before


def _remote_read_error(step: str, path: Path) -> tuple[int, dict[str, Any]]:
    return 4, {
        "error": {
            "kind": "io_error",
            "message": f"the remote step {step} failed",
            "rank": None,
            "details": [{"loc": f"remote.{step}", "msg": f"cannot read {path}"}],
        }
    }


@pytest.mark.skipif(
    sys.platform != "linux", reason="the local scheduler reads Linux /proc"
)
@pytest.mark.skipif(os.geteuid() == 0, reason="root can search a dir of mode 000")
def test_status_refuses_a_local_spool_it_cannot_stat(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Status reports a failed spool lookup and keeps the last good queue state.

    Closing the spool's parent hides a pending run from stat. The failed poll
    must not treat that run as absent or change the cached campaign.
    """
    attempt = _seed_remote(tmp_path, queue=None)
    _write_site(tmp_path, str(tmp_path / DIR / "site.yaml"), scheduler="local")
    pid, tick = os.getpid(), _started(os.getpid())
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    handle = f"{pid}-{tick}-{boot}"
    (attempt / "handle").write_text(f"{handle}\n")
    parent = tmp_path / "closed"
    spool = parent / "spool"
    monkeypatch.setenv("PRISM_LOCAL_SPOOL", str(spool))
    assert _status(capsys)[0] == 0
    entry = spool / "q1" / handle
    entry.parent.mkdir(parents=True)
    entry.write_text(f"{pid} {tick} 1 PENDING {CANARY_ID} {boot}\n")
    code, doc = _status(capsys)
    assert (code, doc["jobs"][0]["state"], doc["jobs"][0]["absent_since"]) == (
        0,
        "submitted",
        None,
    )
    local = tmp_path / DIR / "campaign.json"
    before = local.read_bytes()
    parent.chmod(0)
    try:
        assert _status(capsys) == _remote_read_error("status", spool)
    finally:
        parent.chmod(0o700)
    assert local.read_bytes() == before


def test_fetch_refuses_a_stream_with_a_non_base64_byte(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fetch accepts a base64 tar, then rejects a byte outside the alphabet
    before changing any file in the campaign dir."""
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "exit_code").write_text("1\n")
    argv = ["remote", "fetch", "--campaign", DIR, "--json"]
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out) == {
        "fetched": 0,
        "skipped": 0,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    local = tmp_path / DIR
    marker = local / "canary" / "jobs" / CANARY_ID / "attempts" / "1" / "exit_code"
    assert marker.read_bytes() == b"1\n"
    kept = {p: p.read_bytes() for p in local.rglob("*") if p.is_file()}
    _exited(tmp_path, f"canary/jobs/{CANARY_ID}", 2, 1)
    _stub_base64(tmp_path, monkeypatch, r"printf 'QUJD\351\n'" '\n"{base64}" "$@"\n')
    reason = (
        "Only base64 data is allowed"
        if sys.version_info >= (3, 11)
        else "Non-base64 digit found"
    )
    msg = f"the stream is not base64: {reason}; this campaign dir is unchanged"
    assert (cli.main(argv), json.loads(capsys.readouterr().out)) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": "the remote step fetch failed",
                "rank": None,
                "details": [{"loc": "remote.fetch", "msg": msg}],
            }
        },
    )
    assert {p: p.read_bytes() for p in local.rglob("*") if p.is_file()} == kept


@pytest.mark.parametrize(
    ("skipped", "warning", "msg"),
    [
        (b"skipped x", None, "the skipped line holds no number: skipped x"),
        (
            b"skipped " + b"9" * 5000,
            None,
            "the skipped line holds no number: skipped " + "9" * 5000,
        ),
        (None, None, "the step printed no skipped line"),
        (None, b"unread canary/jobs/x", "the step printed no skipped line"),
    ],
    ids=["no-number", "too-many-digits", "missing", "warning-only"],
)
def test_fetch_refuses_a_skipped_line_that_holds_no_number(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    skipped: bytes | None,
    warning: bytes | None,
    msg: str,
) -> None:
    """After a good fetch, the fetch script prints a skipped line that holds no
    number, or none, with or without a warning before it. Fetch refuses the
    lines it streams with `io_error` and leaves the campaign dir unchanged."""
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "exit_code").write_text("1\n")
    argv = ["remote", "fetch", "--campaign", DIR, "--json"]
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out) == {
        "fetched": 0,
        "skipped": 0,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    local = tmp_path / DIR
    marker = local / "canary" / "jobs" / CANARY_ID / "attempts" / "1" / "exit_code"
    assert marker.read_bytes() == b"1\n"
    kept = {p: p.read_bytes() for p in local.rglob("*") if p.is_file()}
    _exited(tmp_path, f"canary/jobs/{CANARY_ID}", 2, 1)

    def change(script: str) -> str:
        if warning is not None:
            unread = 'cat "$T/unread"'
            assert script.count(unread) == 1
            script = script.replace(unread, f"{unread}\n  echo '{warning.decode()}'")
        if skipped is not None:
            old = 'print "skipped " skipped + 0'
            new = f'print "{skipped.decode()}"'
        else:
            old = 'cat "$T/counts" "$T/skipped"'
            new = "cat \"$T/counts\"\n  echo '@@prism@@ end 0'\n  exit 0"
        assert script.count(old) == 1
        return script.replace(old, new)

    _patch_campaign_script(monkeypatch, "fetch.sh", change)
    assert (cli.main(argv), json.loads(capsys.readouterr().out)) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": "the remote step fetch failed",
                "rank": None,
                "details": [{"loc": "remote.fetch", "msg": msg}],
            }
        },
    )
    assert {p: p.read_bytes() for p in local.rglob("*") if p.is_file()} == kept


def test_live_run_of_an_older_attempt_keeps_the_job_in_flight(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The canary's attempt 2 failed while the run of its attempt 1, which a hung
    submit step started after the retry, is still queued. Status keeps the
    canary in flight with that run in `other_runs`, so `next` polls status, a
    submit with `--retry failed` sends no new attempt, and cancel marks attempt 1
    and cancels its run, though the newest attempt ended."""
    first = _seed_remote(tmp_path, queue="PENDING")
    newest = first.parent / "2"
    newest.mkdir()
    (newest / "handle").write_text("1002\n")
    (newest / "exit_code").write_text("1\n")
    _, doc = _status(capsys)
    job = doc["jobs"][0]
    assert (
        job["state"],
        job["attempt"],
        job.get("other_runs"),
        doc["summary"],
        doc["next"]["why"],
    ) == (
        "failed",
        2,
        ["1001"],
        "0 of 3 jobs done, 1 failed, 2 planned, 1 other run queued.",
        (
            f"canary in flight; job {CANARY_ID} ended, but its run 1001 is still"
            f" queued; prism remote cancel --campaign {tmp_path / DIR} --only"
            f" {CANARY_ID} cancels it if the queue lists it with the job's tag, and"
            " skips it otherwise"
        ),
    )
    code, doc = _submit(capsys, "--retry", "failed")
    assert (code, doc["submitted"], (fake / "sbatch.count").exists()) == (0, [], False)
    assert cli.main(["remote", "cancel", "--campaign", DIR, "--json"]) == 0
    cancelled = json.loads(capsys.readouterr().out)["cancelled"]
    scancel = (fake / "scancel.argv").read_text().splitlines()
    assert (cancelled, scancel, (first / "cancel").exists()) == (
        [{"job_id": CANARY_ID, "role": "canary", "attempt": 1, "handle": "1001"}],
        ["1001"],
        True,
    )


@pytest.mark.parametrize("suffix", [b"e", b"\xe9"], ids=["ascii", "non-utf8"])
def test_status_keeps_queue_comment_bytes(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    step_lines: dict[str, list[bytes]],
    suffix: bytes,
) -> None:
    """The status step passes a foreign comment's bytes to the controller unchanged,
    and a comment that is not UTF-8 fails the poll."""
    _seed_remote(tmp_path, queue="RUNNING")
    (fake / "jobs" / "1000").write_bytes(b"PENDING caf" + suffix + b" prism-q1\n")
    _strict_text_tool(tmp_path, monkeypatch, "sed")

    code, doc = _status(capsys)
    if suffix == b"e":
        assert (code, doc.get("error")) == (0, None)
        job = doc["jobs"][0]
        assert (job["state"], job["handle"]) == ("running", "1001")
    else:
        assert code == 4, doc
        assert doc["error"]["details"] == [
            {
                "loc": "remote.status",
                "msg": "the queue listed a line that is not UTF-8: "
                "b'1000 PENDING caf\\xe9'",
            }
        ]
    assert [line for line in step_lines["status"] if line.startswith(b"queue ")] == [
        b"queue 1000 PENDING caf" + suffix,
        f"queue 1001 RUNNING prism:{CANARY_ID}".encode(),
    ]


@pytest.mark.parametrize("suffix", [b"e", b"\xe9"], ids=["ascii", "non-utf8"])
def test_cancel_checks_ownership_past_a_foreign_comment(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    suffix: bytes,
) -> None:
    """If a foreign comment changes after the poll, the cancel step still finds
    and signals only the owned run."""
    attempt = _seed_remote(tmp_path)
    foreign = fake / "jobs" / "1000"
    foreign.write_bytes(b"PENDING coffee prism-q1\n")
    _strict_text_tool(tmp_path, monkeypatch, "awk")
    cancel_step = campaign_module._cancel_step

    def change_comment(*args: Any) -> list[bytes]:
        foreign.write_bytes(b"PENDING caf" + suffix + b" prism-q1\n")
        return cancel_step(*args)

    monkeypatch.setattr(campaign_module, "_cancel_step", change_comment)

    assert cli.main(["remote", "cancel", "--campaign", DIR, "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["cancelled"] == [
        {"job_id": CANARY_ID, "role": "canary", "attempt": 1, "handle": "1001"}
    ]
    log = fake / "scancel.argv"
    assert (log.read_text() if log.exists() else None) == "1001\n"
    assert (attempt / "cancel").read_bytes() == b""
    assert sorted(p.name for p in foreign.parent.iterdir()) == ["1000"]


@pytest.mark.parametrize(
    ("case", "cancelled", "scancel"),
    [
        pytest.param(
            "unnamed",
            [{"job_id": CANARY_ID, "role": "canary", "attempt": None}],
            ["1001"],
            id="no-marker-names-the-run",
        ),
        pytest.param(
            "ended",
            [{"job_id": CANARY_ID, "role": "canary", "attempt": 1}],
            ["1001"],
            id="its-attempt-wrote-its-exit-code",
        ),
        pytest.param("untagged", [], None, id="queued-without-the-tag"),
    ],
)
def test_cancel_stops_only_tagged_other_runs(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case: str,
    cancelled: list[dict[str, Any]],
    scancel: list[str] | None,
) -> None:
    """The canary's attempt 2 failed while run 1001 is queued, which `other_runs`
    lists, and status names the cancel of the canary that cancels the run if the
    queue lists it with the canary's tag and skips it otherwise. That cancel
    cancels the run when the queue lists it with the tag, and lists it in
    `cancelled` with attempt null when no marker names it, or with attempt 1,
    whose `handle` names it, without a `cancel` marker there when attempt 1 wrote
    its exit code. A run that the queue lists without the tag, though attempt 1's
    `handle` names it, stays queued and unlisted."""
    first = _seed_remote(tmp_path, queue="COMPLETING")
    newest = first.parent / "2"
    newest.mkdir()
    (newest / "handle").write_text("1002\n")
    (newest / "exit_code").write_text("1\n")
    if case == "unnamed":
        (first / "handle").unlink()
    elif case == "ended":
        (first / "exit_code").write_text("143\n")
    else:
        (fake / "jobs" / "1001").write_text("COMPLETING - prism-q1\n")
    _, doc = _status(capsys)
    advice = (
        f"canary in flight; job {CANARY_ID} ended, but its run 1001 is still"
        f" queued; prism remote cancel --campaign {tmp_path / DIR} --only"
        f" {CANARY_ID} cancels it if the queue lists it with the job's tag, and"
        " skips it otherwise"
    )
    assert (doc["jobs"][0]["other_runs"], doc["next"]["why"]) == (["1001"], advice)
    only = ["--only", CANARY_ID]
    assert cli.main(["remote", "cancel", "--campaign", DIR, *only, "--json"]) == 0
    got = json.loads(capsys.readouterr().out)["cancelled"]
    argv = fake / "scancel.argv"
    assert (
        [{k: v for k, v in c.items() if k != "handle"} for c in got],
        argv.read_text().splitlines() if argv.exists() else None,
        (first / "cancel").exists(),
    ) == (cancelled, scancel, False)


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="the fake scheduler's job file is named by a handle that is not UTF-8, "
    "which only some filesystems allow",
)
def test_cancel_ignores_a_non_utf8_handle_of_a_newer_attempt(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel marks a newer attempt claimed after its poll. When that attempt's handle
    is not UTF-8, cancel leaves the local job as polled, and the next status reads it
    cancelled."""
    first = _seed_remote(tmp_path)
    second = first.parent / "2"
    path = tmp_path / DIR / "campaign.json"
    before = path.read_bytes()
    real = campaign_module._cancel_step
    handle = b"1002"

    def after_poll(*args: Any) -> list[bytes]:
        second.mkdir()
        (second / "handle").write_bytes(handle + b"\n")
        (fake / "jobs" / os.fsdecode(handle)).write_text(
            f"PENDING prism:{CANARY_ID} prism-q1\n"
        )
        return real(*args)

    monkeypatch.setattr(campaign_module, "_cancel_step", after_poll)
    argv = ["remote", "cancel", "--campaign", DIR, "--json"]
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["cancelled"] == [
        {"job_id": CANARY_ID, "role": "canary", "attempt": 2, "handle": "1002"}
    ]
    job = json.loads(path.read_text())["jobs"][0]
    assert (job["state"], job["attempt"], job["handle"]) == ("cancelled", 2, "1002")
    shutil.rmtree(second)
    path.write_bytes(before)

    handle = b"10\xe902"
    assert cli.main(argv) == 0
    doc = json.loads(capsys.readouterr().out)
    saved = json.loads(path.read_text())
    job = saved["jobs"][0]
    assert (doc["cancelled"], job["state"], job["attempt"], job["handle"]) == (
        [],
        "submitted",
        1,
        "1001",
    )
    assert "\ufffd" not in json.dumps((doc, saved), ensure_ascii=False)
    assert (second / "cancel").read_bytes() == b""
    code, status = _status(capsys)
    job = status["jobs"][0]
    assert (code, job["state"], job["attempt"], job["handle"]) == (
        0,
        "cancelled",
        2,
        None,
    )


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="the attempt dir name is not UTF-8, which only some filesystems allow",
)
def test_cancel_reports_no_attempt_for_a_non_utf8_dir(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cancel still stops the tagged run when its dir has no attempt number."""
    first = _seed_remote(tmp_path)
    (first / "exit_code").write_text("143\n")
    newest = first.parent / "2"
    newest.mkdir()
    (newest / "handle").write_text("1002\n")
    (newest / "exit_code").write_text("1\n")
    argv = ["remote", "cancel", "--campaign", DIR, "--only", CANARY_ID, "--json"]
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["cancelled"] == [
        {"job_id": CANARY_ID, "role": "canary", "attempt": 1, "handle": "1001"}
    ]

    (fake / "jobs" / "1001").write_text(f"PENDING prism:{CANARY_ID} prism-q1\n")
    first.rename(first.with_name(os.fsdecode(b"1\xe9")))
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["cancelled"] == [
        {"job_id": CANARY_ID, "role": "canary", "attempt": None, "handle": "1001"}
    ]
    assert not (fake / "jobs" / "1001").exists()


@_SLOW
def test_rerun_fences_the_attempt_a_hung_step_left_unclaimed(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The uploaded copy names the canary at attempt 1 and its `uploads` list is
    empty, so a poll takes that attempt over the attempt 0 at which this
    campaign.json has the canary planned (`_merged`). No dir holds attempt 1, as
    when the step that was sent it hung before its claim. The rerun claims
    attempt 1 without submitting it and sends attempt 2, so a step that was sent
    attempt 1 and wakes up after the rerun finds it claimed and sends nothing.
    It runs in the integration step, because its submit and the woken step took
    over 2 s on CI."""
    path = _seed_campaign(tmp_path)
    ledger = _first_campaign(tmp_path)
    canary = ledger.jobs[0].model_copy(
        update={"state": "planned", "attempt": 0, "handle": None, "submitted": None}
    )
    write_campaign(ledger.model_copy(update={"jobs": [canary, *ledger.jobs[1:]]}), path)
    remote = tmp_path / "w" / "campaigns" / "q1"
    remote.mkdir(parents=True)
    (remote / "owner").write_text(f"{NONCE} {PLAN_SHA256} {source_digest()} -\n")
    (remote / "campaign.json").write_text(_upload_text(ledger))
    (remote / "plan.yaml").write_bytes((tmp_path / "plan.yaml").read_bytes())
    code, doc = _submit(capsys)
    claimed = remote / "canary" / "jobs" / CANARY_ID / "attempts"
    assert (code, doc["submitted"], sorted(os.listdir(claimed))) == (
        0,
        [{"job_id": CANARY_ID, "role": "canary", "attempt": 2, "handle": "1001"}],
        ["1", "2"],
    )
    assert _woken_step(canary) == [f"claimed {CANARY_ID} 1"]
    assert (fake / "sbatch.count").read_text() == "x\n"


@_SLOW
def test_retry_fences_the_attempt_a_hung_retry_left_unclaimed(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fetch brought the failed canary's attempt 1. The uploaded copy names the
    canary at attempt 2 and its `uploads` list is empty, so a poll takes attempt 2
    over this campaign.json's attempt 1 (`_merged`). No dir holds attempt 2, as
    when the step of a `--retry failed` that was sent it hung before its claim. A
    submit with `--retry failed` reads the canary at attempt 2 with only attempt
    1's dir, `ambiguous`, and sends nothing, and `--retry ambiguous` then claims
    attempt 2 without submitting it and sends attempt 3, so a step that was sent
    attempt 2 and wakes up after that finds it claimed and sends nothing. It runs
    in the integration step, because its two submits and the woken step take over
    1 s, and `test_rerun_fences_the_attempt_a_hung_step_left_unclaimed` pins the
    same fence on a job's first attempt."""
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "exit_code").write_text("1\n")
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    (fake / "last_id").write_text("1001\n")
    ledger = _first_campaign(tmp_path)
    failed = ledger.jobs[0].model_copy(update={"state": "failed"})
    retried = failed.model_copy(update={"attempt": 2})
    remote = tmp_path / "w" / "campaigns" / "q1"
    (remote / "campaign.json").write_text(
        _upload_text(ledger.model_copy(update={"jobs": [retried, *ledger.jobs[1:]]}))
    )
    code, doc = _submit(capsys, "--retry", "failed")
    assert (code, doc["submitted"], doc["next"]["why"]) == (
        0,
        [],
        "1 job ambiguous; retry with --retry ambiguous",
    )
    code, doc = _submit(capsys, "--retry", "ambiguous")
    claimed = attempt.parent
    assert (code, doc["submitted"], sorted(os.listdir(claimed))) == (
        0,
        [{"job_id": CANARY_ID, "role": "canary", "attempt": 3, "handle": "1002"}],
        ["1", "2", "3"],
    )
    assert _woken_step(failed) == [f"claimed {CANARY_ID} 2"]
    assert (fake / "sbatch.count").read_text() == "x\n"


def _next_word(capsys: pytest.CaptureFixture[str]) -> str:
    """Poll status once and return the command word of its `next`, the `remote`
    command when it names one, such as `fetch`, or `ask_user` when it asks the
    user."""
    _, doc = _status(capsys)
    argv: list[str] | None = doc["next"]["argv"]
    if doc["next"]["ask_user"] or argv is None:
        return "ask_user"
    return argv[2] if argv[1] == "remote" else argv[1]


@pytest.mark.parametrize(
    "launched", [False, True], ids=["queued-after-fetch", "starting-at-fetch"]
)
def test_report_waits_for_an_older_run_that_ends_after_its_retry_passed(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], launched: bool
) -> None:
    """Plan job a went out again as attempt 2 after the step that claimed its
    attempt 1 hung in sbatch, and every job passed. The hung sbatch then queues
    attempt 1 as run 1500, after the fetch of the passed jobs, when `next` asks
    the user, not for the report, since attempt 1 has no answer and no submit
    step that status finds running, or with `launched` before that fetch, which
    then brings the run's tail while it has printed only its launch line, with a
    count of 0, and a report right after it, before any status read the run's
    markers, reads cell a as incomplete and exits 5. The run keeps a in flight,
    and its two ranks start and die of SIGTERM with no record before the run
    leaves the queue. Status then names a fetch, not the report: the listing counts
    every job succeeded and no job lists a run in `other_runs`, but status sets a's
    `incomplete`, which the retention rule of docs/remote.md checks too. A
    report before that fetch reads cell a as incomplete and exits 5, and once
    the fetch brings attempt 1's markers and log tail, status clears
    `incomplete` and the report reads cell a as lost and exits 5."""
    _seed_remote(tmp_path, queue=None)
    remote = tmp_path / "w" / "campaigns" / "q1"
    ledger = _first_campaign(tmp_path)
    a, b = PLAN_IDS
    sent = {"attempt": 2, "handle": "1502", "submitted": [2], "state": "submitted"}
    plan = [
        ledger.jobs[1].model_copy(update=sent),
        ledger.jobs[2].model_copy(
            update={"attempt": 1, "handle": "1503", "submitted": [1]}
            | {"state": "submitted"}
        ),
    ]
    ledger = ledger.model_copy(update={"jobs": [ledger.jobs[0], *plan]})
    write_campaign(ledger, tmp_path / DIR / "campaign.json")
    (remote / "campaign.json").write_text(_upload_text(ledger))
    ran = [("canary/", CANARY_ID, 1, "1001"), ("", a, 2, "1502"), ("", b, 1, "1503")]
    for i, (sub, job_id, n, handle) in enumerate(ran):
        record = _run_of(tmp_path, job_id, run_id=f"selftest.sleep-2026T0{i}-0")
        (remote / f"{sub}records").mkdir(exist_ok=True)
        path = remote / f"{sub}records" / f"{record.run_id}.json"
        path.write_text(record.model_dump_json())
        attempt = remote / f"{sub}jobs" / job_id / "attempts" / str(n)
        attempt.mkdir(parents=True, exist_ok=True)
        for name, text in (("handle", handle), ("started", handle), ("exit_code", 0)):
            (attempt / name).write_text(f"{text}\n")
        (attempt / "log").write_text(f"prism: rank 0 setup start\n{path}\n")
    hung = remote / "jobs" / a / "attempts" / "1"
    hung.mkdir()
    (fake / "jobs").mkdir(exist_ok=True)
    queued = fake / "jobs" / "1500"

    def queue(state: str) -> None:
        (hung / "handle").write_text("1500\n")
        queued.write_text(f"{state} prism:{a}:{NONCE} prism-q1\n")

    def report() -> tuple[int, list[tuple[str, str, int, int, int]]]:
        code = cli.main(["report", "--campaign", DIR, "--json"])
        cells = json.loads(capsys.readouterr().out)["survivorship"]
        return code, [
            (c["job"], c["state"], c["ok"], c["lost"], c["incomplete"]) for c in cells
        ]

    def held() -> tuple[dict[str, int], list[tuple[list[str], str | None]], int]:
        """Return the listing's nonzero counts, each job's `other_runs` and
        `incomplete` as the last status wrote them, and the files the last fetch
        left on the cluster."""
        assert cli.main(["remote", "campaigns", "--site", "site.yaml", "--json"]) == 0
        [listed] = json.loads(capsys.readouterr().out)["campaigns"]
        campaign = campaign_module.load_campaign(tmp_path / DIR)
        return (
            {k: v for k, v in listed["counts"].items() if v},
            [(j.other_runs, j.incomplete) for j in campaign.jobs],
            campaign.deferred_markers + campaign.deferred_side_files,
        )

    words = [_next_word(capsys)]
    if launched:
        queue("RUNNING")
        (hung / "started").write_text("1500\n")
        (hung / "log").write_text("prism: launching 2 ranks on node-a\n")
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    reports = [report()] if launched else []
    words.append(_next_word(capsys))
    if not launched:
        queue("PENDING")
        words.append(_next_word(capsys))
    (hung / "started").write_text("1500\n")
    (hung / "log").write_text(
        "prism: launching 2 ranks on node-a\nprism: rank 0 setup start\n"
        "prism: rank 1 setup start\nsrun: error: node-b: tasks 0-1: Terminated\n"
    )
    (hung / "exit_code").write_text("143\n")
    queued.unlink()
    words.append(_next_word(capsys))
    facts = [held()]
    reports.append(report())
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    words.append(_next_word(capsys))
    facts.append(held())
    reports.append(report())
    middle = ["status"] if launched else ["ask_user", "status"]
    assert words == ["fetch", *middle, "fetch", "report"]
    assert facts == [
        ({"succeeded": 3}, [([], None), ([], "older_attempt"), ([], None)], 0),
        ({"succeeded": 3}, [([], None), ([], None), ([], None)], 0),
    ]
    unsettled = (5, [("a", "incomplete", 1, 0, 1), ("b", "complete", 1, 0, 0)])
    lost = (5, [("a", "lost", 1, 1, 0), ("b", "complete", 1, 0, 0)])
    assert reports == [unsettled] * (2 if launched else 1) + [lost]


@pytest.mark.parametrize("newest", ["succeeded", "cancelled", "ambiguous"])
@pytest.mark.parametrize(
    "launched", [False, True], ids=["queued-at-fetch", "starting-at-fetch"]
)
def test_status_fetches_an_older_canary_run_that_ended_after_the_last_fetch(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    launched: bool,
    newest: str,
) -> None:
    """The canary's attempt 2 exited 0, or with `newest` `cancelled` was
    cancelled, or with `ambiguous` has no marker but its dir, as when its
    `sbatch` failed after the claim, while the run of its attempt 1, which a
    hung submit step queued and `campaign.json` does not record, is still
    queued, or with `launched` has started and printed only its launch line. A
    fetch brings attempt 2, and attempt 1's tail with a count of 0 when it
    launched. Attempt 1 then starts two ranks, which fail verify, and its run
    leaves the queue. Status names a fetch, not the plan submit or a question to
    the user, and until that fetch the report reads attempt 1 as incomplete,
    since status found the job fetched `older_attempt`, not as one that never
    started or by its stale tail. After the fetch it reads attempt 1 as lost
    with its exit code and last line, and `next` names the plan submit after a
    canary that exited 0, and asks the user otherwise."""
    first = _seed_remote(tmp_path, queue="PENDING")
    if launched:
        (first / "started").write_text("1001\n")
        (first / "log").write_text("prism: launching 2 ranks on node-a\n")
    path = tmp_path / DIR / "campaign.json"
    ledger = _first_campaign(tmp_path)
    sent = newest != "ambiguous"
    canary = ledger.jobs[0].model_copy(
        update={"attempt": 2, "handle": "1002" if sent else None}
        | {"submitted": [2] if sent else []}
    )
    ledger = ledger.model_copy(update={"jobs": [canary, *ledger.jobs[1:]]})
    write_campaign(ledger, path)
    (first.parents[4] / "campaign.json").write_text(_upload_text(ledger))
    second = first.parent / "2"
    second.mkdir()
    ended = {
        "succeeded": [("exit_code", "0")],
        "cancelled": [("cancel", ""), ("exit_code", "143")],
    }
    if sent:
        markers = [("handle", "1002"), ("started", "1002"), *ended[newest]]
        for name, text in markers:
            (second / name).write_text(f"{text}\n")
        (second / "log").write_text("prism: rank 0 setup start\n")
    words = [_next_word(capsys)]
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    words.append(_next_word(capsys))

    def oldest() -> tuple[str, str | None]:
        rows = _attempts(tmp_path / DIR)
        return next((r.outcome, r.reason) for r in rows if r.attempt == 1)

    rows = [oldest()]
    (first / "started").write_text("1001\n")
    with (first / "log").open("a") as log:
        log.write(
            "prism: rank 0 setup start\nprism: rank 1 setup start\n"
            "prism: error: verify mismatch\n"
        )
    (first / "exit_code").write_text("4\n")
    (fake / "jobs" / "1001").unlink()
    words.append(_next_word(capsys))
    rows.append(oldest())
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    words.append(_next_word(capsys))
    rows.append(oldest())
    last = "submit" if newest == "succeeded" else "ask_user"
    assert (words, rows) == (
        ["status", "status", "fetch", last],
        [
            ("in_flight", None),
            ("incomplete", "fetched incomplete: older_attempt"),
            ("lost", "exit 4, no record: prism: error: verify mismatch"),
        ],
    )


@pytest.mark.parametrize(
    "change",
    [None, "cancel", "grown", "rewritten", "record"],
    ids=["nothing", "cancel-marker", "log-grew", "tail-rewritten", "record-landed"],
)
def test_status_names_a_fetch_for_older_attempt_evidence_the_dir_lacks(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], change: str | None
) -> None:
    """The canary's attempt 2 exited 0, and a fetch brought it and attempt 1. Then
    the cluster gains evidence of attempt 1 that the campaign dir lacks: with
    `cancel-marker` a `cancel` marker beside its `handle`, as cancel writes for a
    run it stops while the run is pending, with `log-grew` lines in its log,
    which has no exit code, as when SIGKILL ended its run, with `tail-rewritten`
    a log line and the log tail and stamp that a fetch from another machine wrote
    for it, and with `record-landed` the record that its log names, which the
    fetch did not find. Status sets the canary's `incomplete` to `older_attempt`
    and names a fetch, not the plan submit, and once that fetch brings the
    evidence status clears `incomplete` and names the submit. With `nothing` no
    evidence lacks."""
    first = _seed_remote(tmp_path, queue=None)
    remote = first.parents[4]
    ledger = _first_campaign(tmp_path)
    canary = ledger.jobs[0].model_copy(
        update={"attempt": 2, "handle": "1002", "submitted": [1, 2]}
    )
    ledger = ledger.model_copy(update={"jobs": [canary, *ledger.jobs[1:]]})
    write_campaign(ledger, tmp_path / DIR / "campaign.json")
    (remote / "campaign.json").write_text(_upload_text(ledger))
    second = first.parent / "2"
    second.mkdir()
    for name, text in (("handle", "1002"), ("started", "1002"), ("exit_code", "0")):
        (second / name).write_text(f"{text}\n")
    (second / "log").write_text("prism: rank 0 setup start\n")
    record = _run_of(tmp_path, CANARY_ID, run_id="selftest.sleep-2026T01-0")
    (remote / "canary" / "records").mkdir()
    held = remote / "canary" / "records" / f"{record.run_id}.json"
    log = first / "log"
    if change != "cancel":
        (first / "started").write_text("1001\n")
        named = f"{held}\n" if change == "record" else ""
        log.write_text(f"prism: rank 0 setup start\n{named}")
    if change in (None, "rewritten", "record"):
        (first / "exit_code").write_text("4\n")

    def fetch(campaign_dir: str = DIR) -> None:
        assert cli.main(["remote", "fetch", "--campaign", campaign_dir, "--json"]) == 0
        capsys.readouterr()

    def poll() -> tuple[str | None, str]:
        _, doc = _status(capsys)
        argv: list[str] = doc["next"]["argv"]
        word = argv[2] if argv[1] == "remote" else argv[1]
        return doc["jobs"][0].get("incomplete"), word

    poll()
    fetch()
    if change == "cancel":
        (first / "cancel").touch()
    elif change in ("grown", "rewritten"):
        with log.open("a") as out:
            out.write("prism: rank 1 setup start\n")
    elif change == "record":
        held.write_text(record.model_dump_json())
    if change == "rewritten":
        shutil.copytree(tmp_path / DIR, tmp_path / "elsewhere")
        fetch(str(tmp_path / "elsewhere"))
    seen = [poll()]
    fetch()
    seen.append(poll())
    lacked = ("older_attempt", "fetch") if change else (None, "submit")
    assert seen == [lacked, (None, "submit")]


@pytest.mark.parametrize("newest", ["lost", "ambiguous"])
def test_cancel_marks_a_job_whose_older_attempt_awaits_a_fetch(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], newest: str
) -> None:
    """The canary's attempt 2 was lost, or with `ambiguous` has no marker but its
    dir, and the run of its attempt 1 exited 4 after the last fetch, so status
    finds the canary fetched `older_attempt`. Cancel still writes a `cancel`
    marker in attempt 2, because attempt 1's evidence cannot change attempt 2's
    state, and lists the lost canary in `cancelled`, or warns that no handle of
    the ambiguous one is known. The next status reads the canary as cancelled
    and still names the fetch that brings attempt 1's end."""
    first = _seed_remote(tmp_path, queue=None)
    lost = newest == "lost"
    ledger = _first_campaign(tmp_path)
    went: dict[str, Any] = {"handle": "1002", "submitted": [1, 2], "state": "running"}
    went["absent_since"] = int(time.time()) - 120
    hung: dict[str, Any] = {"handle": None, "submitted": [1], "state": "ambiguous"}
    canary = ledger.jobs[0].model_copy(update={"attempt": 2} | (went if lost else hung))
    ledger = ledger.model_copy(update={"jobs": [canary, *ledger.jobs[1:]]})
    write_campaign(ledger, tmp_path / DIR / "campaign.json")
    (first.parents[4] / "campaign.json").write_text(_upload_text(ledger))
    second = first.parent / "2"
    second.mkdir()
    if lost:
        for name in ("handle", "started"):
            (second / name).write_text("1002\n")
        (second / "log").write_text("prism: rank 0 setup start\n")
    (first / "started").write_text("1001\n")
    (first / "log").write_text("prism: rank 0 setup start\n")
    _status(capsys)
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    (first / "exit_code").write_text("4\n")

    def read() -> tuple[str, str | None, str]:
        _, doc = _status(capsys)
        job, argv = doc["jobs"][0], doc["next"]["argv"]
        return job["state"], job.get("incomplete"), argv[2] if argv else "ask_user"

    before = read()
    assert cli.main(["remote", "cancel", "--campaign", DIR, "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    unknown = (
        f"no handle of job {CANARY_ID} is known and the queue lists no one live run"
        " tagged with it, so its run may still be queued; run status, and cancel"
        " again once it names a handle"
    )
    marked = {"job_id": CANARY_ID, "role": "canary", "attempt": 2, "handle": "1002"}
    assert (
        before,
        doc["cancelled"],
        doc.get("warnings"),
        (second / "cancel").exists(),
        read(),
    ) == (
        (newest, "older_attempt", "fetch"),
        [marked] if lost else [],
        None if lost else [unknown],
        True,
        ("cancelled", "older_attempt", "fetch"),
    )


def _started(pid: int) -> int:
    """Return the start time of process `pid` in clock ticks, field 22 of
    /proc/<pid>/stat (proc(5))."""
    return int(Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19])


# submit.sh and status.sh read a step's start time from /proc/<pid>/stat, so
# where /proc is missing, as on macOS, status reads no step as running.
_PROC = pytest.mark.skipif(
    not os.path.exists("/proc/self/stat"),
    reason="reads start times in /proc/<pid>/stat",
)


@pytest.mark.parametrize("fault", ["mode-000", "dir"])
def test_status_refuses_an_unreadable_submitting_claim(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], fault: str
) -> None:
    """Status reports an unreadable submitting claim and leaves the cache alone.

    After a clean poll sees the queued job, the test sets the claim's mode to
    000 or replaces it with a directory. A submit that may still be in flight
    must not look unclaimed.
    """
    first = _seed_remote(tmp_path)
    (first / "handle").unlink()
    claim = first / "submitting"
    claim.write_text("another-node 123 456\n")
    code, doc = _status(capsys)
    assert (code, doc["jobs"][0]["state"], doc["jobs"][0]["absent_since"]) == (
        0,
        "submitted",
        None,
    )
    local = tmp_path / DIR / "campaign.json"
    before = local.read_bytes()
    if fault == "dir":
        claim.unlink()
        claim.mkdir()
    else:
        if os.geteuid() == 0:
            pytest.skip("root reads a file of mode 000")
        claim.chmod(0)
    try:
        assert _status(capsys) == _remote_read_error("status", claim)
    finally:
        if fault == "mode-000":
            claim.chmod(0o600)
    assert local.read_bytes() == before


def test_status_ignores_a_submitting_claim_removed_during_the_poll(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Status skips a claim removed during a poll and still reports the queued job.

    The uname stub runs while status checks the first claim and removes the
    second after the shell has listed both.
    """
    first = _seed_remote(tmp_path)
    (first / "handle").unlink()
    second = first.parent / "2"
    second.mkdir()
    for attempt in (first, second):
        (attempt / "submitting").write_text("another-node 123 456\n")
    claim = second / "submitting"
    uname = shutil.which("uname")
    assert uname is not None
    _on_path(
        tmp_path,
        monkeypatch,
        "uname",
        f'if [ "$1" = -n ]; then rm -f {shlex.quote(str(claim))}; fi\n'
        f'exec {shlex.quote(uname)} "$@"',
    )
    code, doc = _status(capsys)
    job = doc["jobs"][0]
    assert (code, job["state"], job["submitting"], job["absent_since"]) == (
        0,
        "submitted",
        [],
        None,
    )
    assert not claim.exists()


@_PROC
@pytest.mark.parametrize(
    ("step", "submitting", "unresolved", "word"),
    [
        pytest.param("running", [1], [], "status", id="running"),
        pytest.param("gone", [], [1], "submit", id="gone"),
        pytest.param("elsewhere", [], [1], "submit", id="other-login-node"),
        pytest.param("reused", [], [1], "submit", id="pid-reused"),
        pytest.param("untimed", [], [1], "submit", id="no-start-time"),
        pytest.param("untimed-gone", [], [1], "submit", id="no-start-time-gone"),
        pytest.param("zombie", [], [1], "submit", id="zombie"),
    ],
)
def test_status_reads_whether_the_step_of_an_older_claim_runs(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    step: str,
    submitting: list[int],
    unresolved: list[int],
    word: str,
) -> None:
    """The canary's attempt 2 passed and was fetched, while its attempt 1 holds
    only the claim and the `submitting` marker that names the login node and
    the pid and start time of the step that claimed it. Status lists attempt 1
    in `submitting` and keeps the canary in flight while a process with that
    pid and start time runs on the node status runs on. It lists attempt 1 in
    `unresolved` when no process has that pid, as no pid above the largest
    Linux allows has, when the marker names another node, when the process
    with that pid started at another time, as one that took the pid of a step
    that is gone, when the marker names no start time, as on a login node
    without /proc, also when no process has that pid, whose start time reads
    as empty, and when that process is a zombie, which a parent that never
    reaps keeps listed. That holds back the report and not the submit of the
    plan jobs that `next` names."""
    first = _seed_remote(tmp_path, queue=None)
    (first / "handle").unlink()
    pid = 4194305 if step in ("gone", "untimed-gone") else os.getpid()
    tick = _started(os.getpid())
    if step == "zombie":
        child = subprocess.Popen(["true"])
        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
        pid, tick = child.pid, _started(child.pid)
    node = "another-node" if step == "elsewhere" else os.uname().nodename
    since = {"reused": f" {tick + 1}", "untimed": "", "untimed-gone": ""}.get(
        step, f" {tick}"
    )
    (first / "submitting").write_text(f"{node} {pid}{since}\n")
    second = first.parent / "2"
    second.mkdir()
    for name, text in (("handle", "1002"), ("started", "1002"), ("exit_code", "0")):
        (second / name).write_text(f"{text}\n")
    ledger = _first_campaign(tmp_path)
    canary = ledger.jobs[0].model_copy(
        update={"state": "succeeded", "attempt": 2, "handle": "1002"}
        | {"submitted": [2], "log_tail": str(tmp_path / "canary.log.tail")}
    )
    ledger = ledger.model_copy(update={"jobs": [canary, *ledger.jobs[1:]]})
    write_campaign(ledger, tmp_path / DIR / "campaign.json")
    (first.parents[4] / "campaign.json").write_text(_upload_text(ledger))
    _, doc = _status(capsys)
    if step == "zombie":
        child.wait()
    job = doc["jobs"][0]
    asked = doc["next"]["ask_user"] or doc["next"]["argv"] is None
    assert (job["submitting"], job["unresolved"], job["submitted"]) == (
        submitting,
        unresolved,
        [2],
    )
    assert ("ask_user" if asked else doc["next"]["argv"][2]) == word


@_PROC
def test_a_call_that_answers_while_status_reads_the_queue_keeps_its_job_in_flight(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The canary's attempt 2 passed and was fetched, and its attempt 1 holds only
    the `submitting` marker of a step that still runs on this node. That step's
    scheduler call answers while status reads the queue, so the queue that status
    read predates the run, and the `handle` marker that status reads after the
    queue names it. Status read the step as running before it read the queue, so
    it lists attempt 1 in `submitting` and `next` polls status again, since the
    run may be queued though the queue that status read does not show it."""
    first = _seed_remote(tmp_path, queue=None)
    (first / "handle").unlink()
    (first / "submitting").write_text(
        f"{os.uname().nodename} {os.getpid()} {_started(os.getpid())}\n"
    )
    second = first.parent / "2"
    second.mkdir()
    for name, value in (("handle", "1002"), ("started", "1002"), ("exit_code", "0")):
        (second / name).write_text(f"{value}\n")
    ledger = _first_campaign(tmp_path)
    canary = ledger.jobs[0].model_copy(
        update={"state": "succeeded", "attempt": 2, "handle": "1002"}
        | {"submitted": [2], "log_tail": str(tmp_path / "canary.log.tail")}
    )
    ledger = ledger.model_copy(update={"jobs": [canary, *ledger.jobs[1:]]})
    write_campaign(ledger, tmp_path / DIR / "campaign.json")
    (first.parents[4] / "campaign.json").write_text(_upload_text(ledger))
    # The call answers once squeue has read the queue and before status prints it.
    bin_dir = _stub(
        tmp_path / "bin",
        "squeue",
        f'out=$("{FAKESLURM}/squeue" "$@")\necho 2001 >"{first}/handle"\n'
        'if [ -n "$out" ]; then printf "%s\\n" "$out"; fi\n',
    ).parent
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    _, doc = _status(capsys)
    job = doc["jobs"][0]
    assert (job["submitting"], job["submitted"], doc["next"]["argv"][2]) == (
        [1],
        [1, 2],
        "status",
    )


@_PROC
@_SLOW
def test_a_pid_that_another_process_took_keeps_no_claim_in_flight(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first sbatch of the canary kills the submit step that made it and
    queues no run, so canary attempt 1 has no answer, and `--retry ambiguous`
    sends attempt 2, which passes. Then another process of this user takes the
    pid of the dead step, which this test process stands in for: its pid goes
    into the `submitting` marker that the step wrote, in place of the step's.
    Status lists attempt 1 in `unresolved`, not `submitting`, and `next` names
    the fetch of the canary. It runs in the integration step, because its two
    submits take over 2 s, and the param `pid-reused` of
    `test_status_reads_whether_the_step_of_an_older_claim_runs` pins the rule."""
    calls = tmp_path / "sbatch.calls"
    # Call 1 kills the shell of the step that made it, whose pid the attempt's
    # `submitting` marker names, and queues nothing.
    bin_dir = _stub(
        tmp_path / "bin",
        "sbatch",
        f'if [ "$1" = --test-only ]; then exec "{FAKESLURM}/sbatch" "$@"; fi\n'
        "for x; do case $x in --comment=*) c=${x#--comment=};; esac; done\n"
        f'echo "$c" >>"{calls}"; k=$(($(wc -l <"{calls}"))); n=$((2000 + k))\n'
        'if [ "$k" = 1 ]; then\n'
        '  read -r h p _ <"attempts/$PRISM_ATTEMPT/submitting"\n'
        '  kill -9 "$p"; exit 0\n'
        "fi\n"
        f'echo "PENDING $c prism-q1" >"{fake}/jobs/$n"\necho "$n"\n',
    ).parent
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    (fake / "jobs").mkdir()
    first = _submit(capsys)[0]
    retried = _submit(capsys, "--retry", "ambiguous")[1]["submitted"]
    remote = tmp_path / "w" / "campaigns" / "q1"
    attempts = remote / "canary" / "jobs" / CANARY_ID / "attempts"
    for name, text in (("started", "2002"), ("exit_code", "0")):
        (attempts / "2" / name).write_text(f"{text}\n")
    (fake / "jobs" / "2002").unlink()
    marker = attempts / "1" / "submitting"
    node, _, *since = marker.read_text().split()
    marker.write_text(" ".join([node, str(os.getpid()), *since]) + "\n")
    doc = _status(capsys)[1]
    job = doc["jobs"][0]
    assert (job["submitting"], job["unresolved"], doc["next"]["argv"][2]) == (
        [],
        [1],
        "fetch",
    )
    assert (first, [r["attempt"] for r in retried], len(since)) == (4, [2], 1)


@pytest.mark.parametrize(
    ("marker", "text", "claimed", "ledgers"),
    [
        pytest.param("fenced", "2\n", [2], ([], [1]), id="fenced"),
        pytest.param("refused", f"{QOS}\n", [1, 2], ([1], []), id="refused"),
    ],
)
def test_a_poll_reads_the_refused_or_fenced_marker_of_an_older_attempt(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    marker: str,
    text: str,
    claimed: list[int],
    ledgers: tuple[list[int], list[int]],
) -> None:
    """The canary's attempt 2 passed and was fetched, and its attempt 1 holds
    only the `fenced` marker that the claim of attempt 2 writes when it creates
    the dir of an attempt that no step claimed, or only the `refused` marker
    that a step writes when its scheduler call fails, as after a submit that
    timed out once the step had claimed attempt 1. Status lists attempt 1 in
    `fenced` or `refused`, and not in `unresolved`."""
    first = _seed_remote(tmp_path, queue=None)
    (first / "handle").unlink()
    (first / marker).write_text(text)
    second = first.parent / "2"
    second.mkdir()
    for name, value in (("handle", "1002"), ("started", "1002"), ("exit_code", "0")):
        (second / name).write_text(f"{value}\n")
    ledger = _first_campaign(tmp_path)
    canary = ledger.jobs[0].model_copy(
        update={"state": "succeeded", "attempt": 2, "handle": "1002"}
        | {"submitted": [2], "claimed": claimed}
        | {"log_tail": str(tmp_path / "canary.log.tail")}
    )
    ledger = ledger.model_copy(update={"jobs": [canary, *ledger.jobs[1:]]})
    write_campaign(ledger, tmp_path / DIR / "campaign.json")
    (first.parents[4] / "campaign.json").write_text(_upload_text(ledger))
    _, doc = _status(capsys)
    job, step = doc["jobs"][0], doc["next"]
    assert (
        (job["refused"], job["fenced"]),
        job["unresolved"],
        (step["ask_user"], step["argv"][2]),
    ) == (ledgers, [], (False, "submit"))


def _passed(root: Path, job_id: str, n: int, handle: str, run_id: str) -> None:
    """End attempt `n` of plan job `job_id` on the cluster as its run does with
    exit code 0 and an ok record `run_id` of the job's work, and drop its run
    `handle` from the fake queue."""
    remote = root / "w" / "campaigns" / "q1"
    record = _run_of(root, job_id, run_id=run_id)
    (remote / "records").mkdir(exist_ok=True)
    path = remote / "records" / f"{run_id}.json"
    path.write_text(record.model_dump_json())
    attempt = remote / "jobs" / job_id / "attempts" / str(n)
    for name, text in (("started", handle), ("exit_code", "0")):
        (attempt / name).write_text(f"{text}\n")
    (attempt / "log").write_text(f"prism: rank 0 setup start\n{path}\n")
    (root / "fake" / "state" / "jobs" / handle).unlink(missing_ok=True)


_REFUSAL_GONE = (
    "evidence missing: the refused marker of the attempt is gone, and a failed"
    " scheduler call may still have queued a run, so it may have run"
)


@_SLOW
@pytest.mark.parametrize(
    ("answer", "first", "outcome", "left"),
    [
        pytest.param(
            "queued",
            ("submitted", "2001", [1], []),
            (
                "incomplete",
                (
                    "evidence missing: the attempt was submitted but left no marker, so"
                    " it may have run"
                ),
            ),
            ([], "report"),
            id="accepted",
        ),
        pytest.param(
            "rejected",
            ("ambiguous", None, [], [1]),
            ("incomplete", _REFUSAL_GONE),
            ([1], "remote"),
            id="refused",
        ),
    ],
)
def test_an_adopted_attempt_purged_before_its_fetch_keeps_its_cell_inconclusive(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
    first: tuple[str, str | None, list[int], list[int]],
    outcome: tuple[str, str],
    left: tuple[list[int], str],
) -> None:
    """The first sbatch of plan job a queues its run and hangs, so the submit
    times out with no answer, and a status adopts the run by its tag and lists
    attempt 1 in `submitted`. The run then leaves the queue, and a purge removes
    the job's attempt dirs before any fetch. The next submit sends attempt 2,
    whose step claims attempt 1 again and marks it `fenced`, which status lists
    in `fenced`, and attempt 2 passes and is fetched. The report reads attempt 1
    as incomplete and the plan as inconclusive, exit 5, because `submitted`
    lists attempt 1, so the scheduler took it, and nothing shows how it ended.
    With `refused` the first sbatch fails instead, which lists attempt 1 in
    `refused`, and the same purge and retry give a report that reads attempt 1
    as incomplete and the plan as inconclusive too, while `next` asks the user
    with the status argv, because the purge removed the `refused` marker, and a
    failed call may still have queued a run. It runs in the integration step,
    because its three submits take over 2 s, and the unit cases
    `test_an_adopted_attempt_stays_submitted_after_a_purge`,
    `test_refused_lists_each_attempt_whose_scheduler_call_failed`, and
    `test_a_refusal_settles_an_attempt_only_while_its_marker_shows` pin the
    same ledger."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    calls, blocked = tmp_path / "sbatch.calls", tmp_path / "sbatch.blocked"
    hang = f'echo "PENDING $c prism-q1" >"{fake}/jobs/2001"; :>"{blocked}"; sleep 300'
    refuse = f"echo '{QOS}' >&2; exit 1"
    _stub(
        tmp_path / "bin",
        "sbatch",
        "for a; do case $a in --comment=*) c=${a#--comment=};; esac; done\n"
        f'echo "$c" >>"{calls}"; k=$(($(wc -l <"{calls}"))); n=$((2000 + k))\n'
        f'if [ "$k" = 1 ]; then {hang if answer == "queued" else refuse}; fi\n'
        f'echo "PENDING $c prism-q1" >"{fake}/jobs/$n"\necho "$n"\n',
    )
    real_wait = remote_exec._wait

    def wait(
        proc: subprocess.Popen[bytes],
        readers: list[threading.Thread],
        deadline: float,
        killing: threading.Event,
    ) -> tuple[int, bool]:
        while (
            proc.poll() is None and not blocked.exists() and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        return real_wait(
            proc, readers, time.monotonic() if blocked.exists() else deadline, killing
        )

    with monkeypatch.context() as patch:
        patch.setattr(remote_exec, "_wait", wait)
        sent = _submit(capsys)[0]
    adopted = _status(capsys)[1]["jobs"][1]
    remote = tmp_path / "w" / "campaigns" / "q1"
    (fake / "jobs" / "2001").unlink(missing_ok=True)
    shutil.rmtree(remote / "jobs" / a / "attempts")
    purged = _status(capsys)[1]["jobs"][1]
    resent = _submit(capsys)[1]["submitted"]
    fence = remote / "jobs" / a / "attempts" / "1" / "fenced"
    fenced = fence.read_text() if fence.exists() else None
    _passed(tmp_path, a, 2, "2002", "selftest.sleep-2026T02-0")
    _status(capsys)
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    final = _status(capsys)[1]
    reported = cli.main(["report", "--campaign", DIR, "--json"])
    verdict = json.loads(capsys.readouterr().out)["verdict"]
    rows = _attempts(tmp_path / DIR)
    assert (
        reported,
        verdict,
        [(r.outcome, r.reason) for r in rows if r.job_id == a],
    ) == (5, "inconclusive", [outcome, ("ok", None)])
    assert (
        sent,
        [adopted.get(k) for k in ("state", "handle", "submitted", "refused")],
    ) == (
        4 if answer == "queued" else 0,
        list(first),
    )
    assert ((purged["state"], purged["attempt"]), resent, fenced) == (
        ("planned", 1),
        [{"job_id": a, "role": "plan", "attempt": 2, "handle": "2002"}],
        "2\n",
    )
    job = final["jobs"][1]
    assert (job["unresolved"], job["fenced"], final["next"]["argv"][1]) == (
        left[0],
        [1],
        left[1],
    )


@_SLOW
def test_an_attempt_fenced_before_its_claim_reads_not_started_and_its_cell_passes(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An uploaded copy whose `uploads` is empty names plan job a at attempt 1
    and lists no claim for it. The next submit claims attempt 1 without
    submitting it and marks it `fenced`. It sends attempt 2, which passes and
    is fetched. Status lists
    attempt 1 in `fenced` and not in `unresolved` and names the report. A purge
    then removes the dir of attempt 1, whose `fenced` marker fetch does not
    bring, and the next status still lists attempt 1 in `fenced` and names the
    report, which reads attempt 1 as not started and passes the plan, exit 0.
    It runs in the integration step, because its submits, fetch, and polls take
    over 2 s, and the classify row `fenced` in `tests/unit/test_survivorship.py`
    and `test_each_list_of_attempts_outlives_the_dirs_it_came_from` pin the
    rules."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    local = campaign_module.load_campaign(tmp_path / DIR)
    uploaded = local.model_copy(
        update={
            "jobs": [local.jobs[0], local.jobs[1].model_copy(update={"attempt": 1})],
            "uploads": [],
        }
    )
    remote = tmp_path / "w" / "campaigns" / "q1"
    (remote / "campaign.json").write_text(_upload_text(uploaded))
    sent = _submit(capsys)[1]["submitted"]
    claimed = remote / "jobs" / a / "attempts" / "1"
    held = sorted(os.listdir(claimed))
    _passed(tmp_path, a, 2, sent[0]["handle"], "selftest.sleep-2026T02-0")
    _status(capsys)
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    final = _status(capsys)[1]
    shutil.rmtree(claimed)
    purged = _status(capsys)[1]
    reported = cli.main(["report", "--campaign", DIR, "--json"])
    verdict = json.loads(capsys.readouterr().out)["verdict"]
    rows = _attempts(tmp_path / DIR)
    assert (
        reported,
        verdict,
        [(r.outcome, r.reason) for r in rows if r.job_id == a],
    ) == (
        0,
        "pass",
        [("not_started", "fenced by a later attempt's claim"), ("ok", None)],
    )
    assert (
        [r["attempt"] for r in sent],
        held,
        [
            (d["jobs"][1]["fenced"], d["jobs"][1]["unresolved"], d["next"]["argv"][1])
            for d in (final, purged)
        ],
    ) == ([2], ["fenced"], [([1], [], "report"), ([1], [], "report")])


def _attempts(directory: Path) -> list[AttemptRow]:
    """The attempt rows of the campaign dir `directory`, as `prism report
    --campaign` reads them with the records of its records dir."""
    records = [read_record(p) for p in sorted((directory / "records").glob("*.json"))]
    return attempt_rows(
        directory, campaign_module.load_campaign(directory), "q1", records
    )


def _reported(
    capsys: pytest.CaptureFixture[str], root: Path, campaign: str, job_id: str
) -> tuple[Any, ...]:
    """Run status, fetch, status, and the report on the campaign dir `campaign`
    and return the report's exit code and verdict, the outcome and reason of
    each attempt of job `job_id`, and the job's `claimed` and `unresolved` and
    the `ask_user` and first words of `next` that the last status gives."""
    status = ["remote", "status", "--campaign", campaign, "--json"]
    assert cli.main(status) == 0
    assert cli.main(["remote", "fetch", "--campaign", campaign, "--json"]) == 0
    capsys.readouterr()
    assert cli.main(status) == 0
    final = json.loads(capsys.readouterr().out)
    code = cli.main(["report", "--campaign", campaign, "--json"])
    verdict = json.loads(capsys.readouterr().out)["verdict"]
    rows = _attempts(root / campaign)
    [job] = [j for j in final["jobs"] if j["job_id"] == job_id]
    return (
        code,
        verdict,
        [(r.outcome, r.reason) for r in rows if r.job_id == job_id],
        (job["claimed"], job["unresolved"]),
        (final["next"]["ask_user"], final["next"]["argv"][1:3]),
    )


@_SLOW
def test_a_copy_of_the_campaign_dir_keeps_the_claims_that_another_copy_uploaded(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Copies B and C of the campaign dir are made once its canary is fetched.
    Copy B alone submits plan job a, whose step uploads the campaign.json that
    lists attempt 1 in `claimed`, and the scheduler takes attempt 1. Its run
    leaves the queue, and a purge removes the job's attempt dirs before any
    poll reads them and keeps the uploaded campaign.json. Then the original
    dir resumes, after B stopped: its submit sends attempt 2, whose step fences
    attempt 1, and attempt 2 passes. The original dir and then copy C each run
    status, fetch, status, and the report. Each reads attempt 1 as incomplete
    and the plan as inconclusive, exit 5, and `next` asks the user, because
    the original's submit and C's status read the uploaded campaign.json and
    keep each attempt it lists in `claimed`, so no fence of attempt 1 settles
    it. It runs in the integration step, because its submits, fetches, and
    polls take over 2 s."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    for other in ("laptopB/campaigns/q1", "laptopC/campaigns/q1"):
        shutil.copytree(DIR, other)
    remote = tmp_path / "w" / "campaigns" / "q1"
    sent = _submit(capsys, campaign="laptopB/campaigns/q1")[1]["submitted"]
    uploaded = json.loads((remote / "campaign.json").read_text())["jobs"][1]
    (fake / "jobs" / "1002").unlink()
    shutil.rmtree(remote / "jobs" / a / "attempts")
    _status(capsys)
    resent = _submit(capsys)[1]["submitted"]
    fence = (remote / "jobs" / a / "attempts" / "1" / "fenced").read_text()
    _passed(tmp_path, a, 2, "1003", "selftest.sleep-2026T02-0")
    assert (sent, uploaded["claimed"], resent, fence) == (
        [{"job_id": a, "role": "plan", "attempt": 1, "handle": "1002"}],
        [1],
        [{"job_id": a, "role": "plan", "attempt": 2, "handle": "1003"}],
        "2\n",
    )
    inconclusive = (
        5,
        "inconclusive",
        [("incomplete", _UNANSWERED), ("ok", None)],
        ([1, 2], [1]),
        (True, ["remote", "status"]),
    )
    assert [
        _reported(capsys, tmp_path, campaign, a)
        for campaign in (DIR, "laptopC/campaigns/q1")
    ] == [inconclusive, inconclusive]


def _fetched(
    capsys: pytest.CaptureFixture[str], root: Path, campaign: str, job_id: str
) -> tuple[Any, ...]:
    """Run fetch and the report on the campaign dir `campaign`, with no status
    first, and return the report's exit code and verdict, the reason of each
    `survivorship` result, and the outcome and reason of each attempt of job
    `job_id`."""
    assert cli.main(["remote", "fetch", "--campaign", campaign, "--json"]) == 0
    capsys.readouterr()
    code = cli.main(["report", "--campaign", campaign, "--json"])
    doc = json.loads(capsys.readouterr().out)
    return (
        code,
        doc["verdict"],
        [c["reason"] for c in doc["criteria"] if c["metric"] == "survivorship"],
        [
            (r.outcome, r.reason)
            for r in _attempts(root / campaign)
            if r.job_id == job_id
        ],
    )


def _older(campaign: str) -> str:
    return (
        "campaign.json is older than its records: it lists no such attempt; run"
        f" prism remote status --campaign {campaign}, which merges the campaign.json"
        " that submit uploaded"
    )


@_SLOW
def test_a_copy_that_reports_before_a_status_never_passes_on_attempts_it_lacks(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Copy C of the campaign dir is made once its canary is fetched, and copy B
    submits plan job a, whose attempt 1 the scheduler takes. A purge removes the
    job's attempt dirs, the original dir's submit sends attempt 2, which fences
    attempt 1, and attempt 2 passes. Copy C then runs only fetch and the report.
    Its campaign.json lists no attempt of job a, yet fetch brought attempt 2's
    markers and record, so the report reads attempts 1 and 2 as incomplete,
    because campaign.json is older than its records, and the plan as
    inconclusive, exit 5. Once C runs status, which merges the uploaded
    campaign.json, its report reads what the original dir's does. It runs in the
    integration step, because its submits, fetches, and polls take over 2 s."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    c = "laptopC/campaigns/q1"
    for other in ("laptopB/campaigns/q1", c):
        shutil.copytree(DIR, other)
    remote = tmp_path / "w" / "campaigns" / "q1"
    _submit(capsys, campaign="laptopB/campaigns/q1")
    (fake / "jobs" / "1002").unlink()
    shutil.rmtree(remote / "jobs" / a / "attempts")
    _status(capsys)
    _submit(capsys)
    _passed(tmp_path, a, 2, "1003", "selftest.sleep-2026T02-0")
    original = _reported(capsys, tmp_path, DIR, a)
    older, here = _older(c), _older(str(tmp_path / c))
    assert _fetched(capsys, tmp_path, c, a) == (
        5,
        "inconclusive",
        [f"lost attempt: job {a} attempt 1 (outcome unknown): {older}; 1 more"],
        [("incomplete", here), ("incomplete", here)],
    )
    assert (_reported(capsys, tmp_path, c, a), original[:3]) == (
        original,
        (5, "inconclusive", [("incomplete", _UNANSWERED), ("ok", None)]),
    )


@_SLOW
def test_a_copy_that_reports_before_a_status_keeps_a_lost_attempt(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Copy C of the campaign dir is made once its canary is fetched. The
    original dir submits plan job a, whose attempt 1 exits 4 without a record,
    and a `--retry failed` submit sends attempt 2, which passes. Copy C then
    runs only fetch and the report. Its campaign.json lists no attempt of job
    a, so the report reads both attempts that fetch brought as incomplete and
    the plan as inconclusive, exit 5. Once C runs status, its report reads
    attempt 1 as lost, as the original dir's does. It runs in the integration
    step, because its submits, fetches, and polls take over 2 s."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    c = "laptopC/campaigns/q1"
    shutil.copytree(DIR, c)
    remote = tmp_path / "w" / "campaigns" / "q1"
    _submit(capsys)
    attempt = remote / "jobs" / a / "attempts" / "1"
    (attempt / "started").write_text("1002\n")
    (attempt / "log").write_text(
        "prism: rank 0 setup start\nprism: error: write of rank0/f0 raised EIO\n"
    )
    (attempt / "exit_code").write_text("4\n")
    (fake / "jobs" / "1002").unlink()
    assert _status(capsys)[1]["jobs"][1]["state"] == "failed"
    assert _submit(capsys, "--retry", "failed")[0] == 0
    _passed(tmp_path, a, 2, "1003", "selftest.sleep-2026T02-0")
    original = _reported(capsys, tmp_path, DIR, a)
    older, here = _older(c), _older(str(tmp_path / c))
    assert _fetched(capsys, tmp_path, c, a) == (
        5,
        "inconclusive",
        [f"lost attempt: job {a} attempt 1 (outcome unknown): {older}; 1 more"],
        [("incomplete", here), ("incomplete", here)],
    )
    lost = "exit 4, no record: prism: error: write of rank0/f0 raised EIO"
    assert (_reported(capsys, tmp_path, c, a), original[:3]) == (
        original,
        (5, "inconclusive", [("lost", lost), ("ok", None)]),
    )


# An access command that, as ssh and sshd do, starts the remote shell in a
# session of its own and pipes its stdio through, so a kill of the access
# command leaves the shell running with a stdout that no one reads.
_RELAY = """\
import os, subprocess, sys, threading
p = subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE, start_new_session=True)
def pump(src, dst, close):
    try:
        while chunk := os.read(src, 65536):
            os.write(dst, chunk)
    except OSError:
        pass
    if close:
        os.close(dst)
threading.Thread(target=pump, args=(0, p.stdin.fileno(), True), daemon=True).start()
err = threading.Thread(target=pump, args=(p.stderr.fileno(), 2, False), daemon=True)
err.start()
pump(p.stdout.fileno(), 1, False)
err.join()
sys.exit(p.wait())
"""

# An access command like `_RELAY` that passes the shell's output up to its first
# `@@prism@@ ready` line, so the laptop sends the first job, and drops the rest,
# and that exits 255 with the line ssh prints after its unanswered keepalives
# once it has dropped the next ready line, after the shell ran that job.
_DEAF = """\
import os, subprocess, sys, threading
p = subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE, start_new_session=True)
def feed():
    try:
        while chunk := os.read(0, 65536):
            os.write(p.stdin.fileno(), chunk)
    except OSError:
        pass
    p.stdin.close()
threading.Thread(target=feed, daemon=True).start()
ready, rest = 0, b""
while chunk := os.read(p.stdout.fileno(), 65536):
    *whole, rest = (rest + chunk).split(b"\\n")
    for line in whole:
        if line == b"@@prism@@ ready":
            ready += 1
        if ready == 2:
            sys.stderr.write("Timeout, server not responding.\\n")
            os._exit(255)
        if ready == 1 and line != b"@@prism@@ ready":
            continue
        os.write(1, line + b"\\n")
sys.exit(p.wait())
"""


def _hung_first_submit(
    tmp_path: Path, fake: Path, monkeypatch: pytest.MonkeyPatch, job_id: str, end: str
) -> int:
    """Run the first submit of plan job `job_id` and end it: at its timeout (`end`
    `timeout`) or on Ctrl-C (`interrupt`) while its first sbatch hangs after it
    queued run 2001, after which sbatch queues runs 2002 and on and answers, at
    its timeout while its step hangs after it uploaded its copy of campaign.json
    and before its ready line (`before-ready`), under `via: command` with the
    access command `_DEAF`, which drops every line of the step after the laptop
    sent it the job, whose first sbatch queues run 2001 and answers (`cut`), or
    with an access command that exits 255 before it starts the shell
    (`refused`). Return the exit code of the submit, after which the site is
    `via: local` again."""
    blocked = tmp_path / "blocked"
    calls = tmp_path / "sbatch.calls"
    hang = f'echo "PENDING $c prism-q1" >"{fake}/jobs/2001"; :>"{blocked}"; sleep 300'
    if end == "cut":
        hang = ":"
    sbatch = (
        "for a; do case $a in --comment=*) c=${a#--comment=};; esac; done\n"
        f'echo "$c" >>"{calls}"; k=$(($(wc -l <"{calls}"))); n=$((2000 + k))\n'
        f'if [ "$k" = 1 ]; then {hang}; fi\n'
        f'echo "PENDING $c prism-q1" >"{fake}/jobs/$n"\necho "$n"\n'
    )
    mv = (
        "for a; do last=$a; done\ncase $last in\n"
        f'*/campaigns/q1/campaign.json) {shutil.which("mv")} "$@"; :>"{blocked}";'
        " sleep 300 ;;\nesac\n"
        f'exec {shutil.which("mv")} "$@"\n'
    )
    if end == "before-ready":
        _stub(tmp_path / "hang", "mv", mv)
    if end in ("timeout", "interrupt", "cut"):
        _stub(tmp_path / "bin", "sbatch", sbatch)
    workdir = str(tmp_path / "w")
    if end == "cut":
        relay = tmp_path / "deaf.py"
        relay.write_text(_DEAF)
        access = {"via": "command", "exec": [sys.executable, str(relay)]}
        _write_site(tmp_path, access={**access, "workdir": workdir})
    if end == "refused":
        refuse = "echo 'ssh: connect to host login1 port 22: Connection refused' >&2"
        access = {"via": "command", "exec": ["sh", "-c", f"{refuse}; exit 255"]}
        _write_site(tmp_path, access={**access, "workdir": workdir})
    real_wait = remote_exec._wait

    def wait(
        proc: subprocess.Popen[bytes],
        readers: list[threading.Thread],
        deadline: float,
        killing: threading.Event,
    ) -> tuple[int, bool]:
        while (
            proc.poll() is None and not blocked.exists() and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        if blocked.exists() and end == "interrupt":
            raise KeyboardInterrupt
        return real_wait(
            proc, readers, time.monotonic() if blocked.exists() else deadline, killing
        )

    with monkeypatch.context() as patch:
        patch.setattr(remote_exec, "_wait", wait)
        patch.setenv("PATH", f"{tmp_path / 'hang'}:{os.environ['PATH']}")
        argv = ["remote", "submit", "--site", "site.yaml", "--plan", "plan.yaml"]
        code = cli.main([*argv, "--campaign", DIR, "--max-node-hours", "10", "--json"])
    blocked.unlink(missing_ok=True)
    _write_site(tmp_path)
    return code


_UNANSWERED = (
    "submit unanswered: no answer from the scheduler is recorded for an attempt"
    " that a submit step may have claimed, so it may have run"
)
_INCONCLUSIVE: tuple[Any, ...] = (
    5,
    "inconclusive",
    [("incomplete", _UNANSWERED), ("ok", None)],
    [1],
    (True, ["remote", "status"]),
)
_FIRST_ATTEMPT_PASS: tuple[Any, ...] = (
    0,
    "pass",
    [("ok", None)],
    [],
    (False, ["report", "--campaign"]),
)


@_SLOW
@pytest.mark.parametrize(
    ("end", "purge", "retry", "first", "outcome"),
    [
        pytest.param(
            "timeout", "dirs", (), (4, [1], 2), _INCONCLUSIVE, id="timeout-purged-dirs"
        ),
        pytest.param(
            "interrupt",
            "dirs",
            (),
            (130, [1], 2),
            _INCONCLUSIVE,
            id="interrupt-purged-dirs",
        ),
        pytest.param(
            "timeout",
            "files",
            ("--retry", "ambiguous"),
            (4, [1], 2),
            _INCONCLUSIVE,
            id="timeout-purged-files",
        ),
        pytest.param(
            "before-ready",
            "dirs",
            (),
            (4, [], 1),
            _FIRST_ATTEMPT_PASS,
            id="hung-before-claim",
        ),
        pytest.param(
            "cut", "dirs", (), (4, [1], 2), _INCONCLUSIVE, id="cut-purged-dirs"
        ),
        pytest.param(
            "cut",
            "dirs-and-copy",
            (),
            (4, [1], 2),
            _INCONCLUSIVE,
            id="cut-purged-dirs-and-copy",
        ),
        pytest.param(
            "refused",
            "dirs",
            (),
            (3, [], 1),
            _FIRST_ATTEMPT_PASS,
            id="refused-before-the-shell",
        ),
    ],
)
def test_a_fence_never_stands_in_for_a_claimed_attempt_that_a_purge_removed(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    end: str,
    purge: str,
    retry: tuple[str, ...],
    first: tuple[int, list[int], int],
    outcome: tuple[Any, ...],
) -> None:
    """The first submit of plan job a ends with no answer for it: at its timeout
    or on Ctrl-C while its first sbatch hangs after it queued run 2001, at its
    timeout while its step hangs after the upload of its copy and before its
    ready line, or under an access command that drops every line after the
    laptop sent the job and exits 255 once the step's shell claimed attempt 1
    and its sbatch queued run 2001, as ssh does when its keepalives go
    unanswered. Run 2001 then starts rank 0 and exits 4 with no record before
    any status, and a purge removes the job's attempt dirs, or only their
    files, or the dirs and the uploaded campaign.json. When the laptop sent the
    job, the next submit sends attempt 2, with `--retry ambiguous` when the empty
    dir of attempt 1 is left, and its step fences attempt 1 when no dir holds it.
    Attempt 2 passes and is fetched. `claimed` lists attempt 1 and the job moved
    to it, and the report reads it as incomplete and the plan as inconclusive,
    exit 5, while `next` asks the user with the status argv. When the step stops
    before its ready line, or the access command exits 255 before it starts the
    shell, the laptop sent no job. The next submit sends attempt 1, which passes
    and gives the report its only attempt row.
    It runs in the integration step, because its submits, fetch, and polls take
    over 2 s, and the unit cases
    `test_a_fence_settles_only_an_attempt_that_no_step_claimed`,
    `test_a_job_sent_to_a_step_stays_claimed_however_the_step_ends`, and the
    classify row `fenced-after-a-claim` in `tests/unit/test_survivorship.py` pin
    the rules."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    code = _hung_first_submit(tmp_path, fake, monkeypatch, a, end)
    capsys.readouterr()
    claimed = campaign_module.load_campaign(tmp_path / DIR).jobs[1].claimed
    remote = tmp_path / "w" / "campaigns" / "q1"
    attempts = remote / "jobs" / a / "attempts"
    if end not in ("before-ready", "refused"):
        (attempts / "1" / "started").write_text("2001\n")
        (attempts / "1" / "log").write_text(
            "prism: rank 0 setup start\nprism: error: write of rank0/f0 raised EIO\n"
        )
        (attempts / "1" / "exit_code").write_text("4\n")
        (fake / "jobs" / "2001").unlink()
    if purge == "files":
        for path in (attempts / "1").iterdir():
            path.unlink()
    else:
        shutil.rmtree(attempts, ignore_errors=True)
    if purge == "dirs-and-copy":
        (remote / "campaign.json").unlink()
    _status(capsys)
    sent = _submit(capsys, *retry)[1]["submitted"]
    n = sent[0]["attempt"]
    _passed(tmp_path, a, n, sent[0]["handle"], f"selftest.sleep-2026T0{n}-0")
    _status(capsys)
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    final = _status(capsys)[1]
    reported = cli.main(["report", "--campaign", DIR, "--json"])
    verdict = json.loads(capsys.readouterr().out)["verdict"]
    rows = _attempts(tmp_path / DIR)
    assert (code, claimed, n) == first
    assert (
        reported,
        verdict,
        [(r.outcome, r.reason) for r in rows if r.job_id == a],
        final["jobs"][1]["unresolved"],
        (final["next"]["ask_user"], final["next"]["argv"][1:3]),
    ) == outcome


_NO_MARKER = (
    "evidence missing: the attempt was submitted but left no marker, so it may have run"
)


@_SLOW
@pytest.mark.parametrize(
    ("when", "outcome"),
    [
        pytest.param(
            "while-it-runs",
            (
                5,
                "inconclusive",
                [("incomplete", _UNANSWERED), ("ok", None)],
                ([1, 2], [1]),
                (True, ["remote", "status"]),
            ),
            id="while-it-runs",
        ),
        pytest.param(
            "after-it-ends",
            (
                5,
                "inconclusive",
                [("incomplete", _NO_MARKER), ("ok", None)],
                ([1, 2], []),
                (False, ["report", "--campaign"]),
            ),
            id="after-it-ends",
        ),
    ],
)
def test_a_copy_made_while_a_submit_runs_keeps_the_claims_of_that_submit(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    when: str,
    outcome: tuple[Any, ...],
) -> None:
    """One submit sends plan jobs a and b in one step, and copy B of the
    campaign dir is made while it runs, just after the write that releases job
    a, or once it ends. Job a passes. Job b's run leaves the queue, and a purge
    removes its attempt dirs and keeps the uploaded campaign.json. Copy B,
    driven alone, runs status and a submit, which sends job b at attempt 2 and
    fences attempt 1, and attempt 2 passes. B then runs status, fetch, status,
    and the report. The copy made while the submit ran lacks job b's claim and
    the submit's id, so its polls take the uploaded `claimed`, and it reads
    attempt 1 as incomplete with no answer, the plan as inconclusive, exit 5,
    and `next` asks the user. The copy made after the submit holds the claim
    and the scheduler's answer, so it reads attempt 1 as incomplete with its
    evidence missing, and `next` names the report. It runs in the integration
    step, because its submits, fetch, and polls take over 2 s."""
    a, b = _plan_campaign(tmp_path, capsys, monkeypatch, 2, "10")
    other = tmp_path / "laptopB" / "campaigns" / "q1"
    real = campaign_module._Release.ready

    def ready(release: Any) -> bool:
        released = real(release)
        if released and not other.exists():
            shutil.copytree(DIR, other)
        return released

    with monkeypatch.context() as patch:
        if when == "while-it-runs":
            patch.setattr(campaign_module._Release, "ready", ready)
        sent = _submit(capsys)[1]["submitted"]
    if when == "after-it-ends":
        shutil.copytree(DIR, other)
    remote = tmp_path / "w" / "campaigns" / "q1"
    _passed(tmp_path, a, 1, "1002", "selftest.sleep-2026T01-0")
    (fake / "jobs" / "1003").unlink()
    shutil.rmtree(remote / "jobs" / b / "attempts")
    assert cli.main(["remote", "status", "--campaign", str(other), "--json"]) == 0
    capsys.readouterr()
    resent = _submit(capsys, campaign=str(other))[1]["submitted"]
    _passed(tmp_path, b, 2, "1004", "selftest.sleep-2026T02-0")
    assert (sent, resent) == (
        [
            {"job_id": a, "role": "plan", "attempt": 1, "handle": "1002"},
            {"job_id": b, "role": "plan", "attempt": 1, "handle": "1003"},
        ],
        [{"job_id": b, "role": "plan", "attempt": 2, "handle": "1004"}],
    )
    assert _reported(capsys, tmp_path, str(other), b) == outcome


@_SLOW
def test_a_submit_whose_writes_of_campaign_json_fail_leaves_its_uploaded_claims_standing(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first submit of plan job a uploads its copy of campaign.json, which
    lists attempt 1 in `claimed`, and then every write of the local
    campaign.json fails, as on a full disk, so the laptop sends the step no
    job, and the submit exits 4 and leaves the local file as it was, without
    the submit's id. The next poll takes the uploaded
    `claimed`, though no step claimed attempt 1, because nothing on the laptop
    records which jobs that submit sent. The next submit sends attempt 2, whose
    step fences attempt 1, and attempt 2 passes. The report reads attempt 1 as
    incomplete and the plan as inconclusive, exit 5, and `next` asks the user,
    where the attempt never ran, which costs a question and never a false pass.
    It runs in the integration step, because its submits, fetch, and polls take
    over 2 s."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    path = tmp_path / DIR / "campaign.json"
    cached = path.read_bytes()

    def failing(campaign: Campaign, target: Path) -> list[str]:
        raise IoError(f"cannot write {target}: No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(campaign_module, "_published", failing)
        code, doc = _submit(capsys)
    remote = tmp_path / "w" / "campaigns" / "q1"
    uploaded = json.loads((remote / "campaign.json").read_text())
    kept = path.read_bytes() == cached
    _status(capsys)
    resent = _submit(capsys)[1]["submitted"]
    fence = (remote / "jobs" / a / "attempts" / "1" / "fenced").read_text()
    _passed(tmp_path, a, 2, "1002", "selftest.sleep-2026T02-0")
    assert (
        code,
        doc["error"]["kind"],
        uploaded["jobs"][1]["claimed"],
        len(uploaded["uploads"]),
        kept,
        resent,
        fence,
    ) == (
        4,
        "io_error",
        [1],
        2,
        True,
        [{"job_id": a, "role": "plan", "attempt": 2, "handle": "1002"}],
        "2\n",
    )
    assert _reported(capsys, tmp_path, DIR, a) == (
        5,
        "inconclusive",
        [("incomplete", _UNANSWERED), ("ok", None)],
        ([1, 2], [1]),
        (True, ["remote", "status"]),
    )


@_SLOW
@pytest.mark.parametrize(
    ("end", "code"),
    [
        pytest.param("timeout", 4, id="timeout"),
        pytest.param("interrupt", 130, id="interrupt"),
    ],
)
def test_a_step_that_outlives_its_submit_makes_the_scheduler_call_it_claimed(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    end: str,
    code: int,
) -> None:
    """Under `via: command`, through an access command that starts the remote
    shell in a session of its own, as ssh does, the first submit of plan job a
    ends at its timeout or on Ctrl-C while the mkdir of its claim of attempt 1
    hangs. The laptop sent the step job a, so campaign.json lists attempt 1 in
    `claimed` and moves job a to it. The kill of the access command leaves the
    step's shell running with a stdout that no one reads, and once the mkdir
    returns, the shell makes its sbatch before its next write, which queues run
    1002, so attempt 1 holds `handle`, `submit.err`, and `submitting`. Status
    reads job a as submitted at attempt 1 with run 1002, which passes, and the
    report passes the plan, exit 0. It runs in the integration step, because
    its submits, fetch, and polls take over 2 s."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    relay = tmp_path / "relay.py"
    relay.write_text(_RELAY)
    access = {"via": "command", "exec": [sys.executable, str(relay)]}
    _write_site(tmp_path, access={**access, "workdir": str(tmp_path / "w")})
    blocked, release = tmp_path / "blocked", tmp_path / "release"
    _stub(
        tmp_path / "hang",
        "mkdir",
        "for a; do last=$a; done\ncase $last in\n"
        f'*/jobs/{a}/attempts/1) :>"{blocked}"\n'
        f'  while [ ! -e "{release}" ]; do sleep 0.05; done ;;\nesac\n'
        f'exec {shutil.which("mkdir")} "$@"\n',
    )
    real_wait = remote_exec._wait

    def wait(
        proc: subprocess.Popen[bytes],
        readers: list[threading.Thread],
        deadline: float,
        killing: threading.Event,
    ) -> tuple[int, bool]:
        while (
            proc.poll() is None and not blocked.exists() and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        if blocked.exists() and end == "interrupt":
            raise KeyboardInterrupt
        return real_wait(
            proc, readers, time.monotonic() if blocked.exists() else deadline, killing
        )

    attempt = tmp_path / "w" / "campaigns" / "q1" / "jobs" / a / "attempts" / "1"
    try:
        with monkeypatch.context() as patch:
            patch.setattr(remote_exec, "_wait", wait)
            patch.setenv("PATH", f"{tmp_path / 'hang'}:{os.environ['PATH']}")
            argv = ["remote", "submit", "--site", "site.yaml", "--plan", "plan.yaml"]
            got = cli.main(
                [*argv, "--campaign", DIR, "--max-node-hours", "10", "--json"]
            )
            capsys.readouterr()
    finally:
        release.touch()
    local = campaign_module.load_campaign(tmp_path / DIR).jobs[1]
    for _ in range(400):
        if (attempt / "handle").exists():
            break
        time.sleep(0.025)
    held = sorted(os.listdir(attempt)) if attempt.exists() else None
    job = _status(capsys)[1]["jobs"][1]
    assert (
        got,
        (local.state, local.attempt, local.claimed),
        held,
        (job["state"], job["attempt"], job["handle"], job["submitted"]),
    ) == (
        code,
        ("submitted", 1, [1]),
        ["handle", "submit.err", "submitting"],
        ("submitted", 1, "1002", [1]),
    )
    _passed(tmp_path, a, 1, "1002", "selftest.sleep-2026T01-0")
    _status(capsys)
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    final = _status(capsys)[1]
    reported = cli.main(["report", "--campaign", DIR, "--json"])
    verdict = json.loads(capsys.readouterr().out)["verdict"]
    rows = _attempts(tmp_path / DIR)
    assert (
        reported,
        verdict,
        [(r.attempt, r.outcome) for r in rows if r.job_id == a],
        final["next"]["argv"][1],
    ) == (0, "pass", [(1, "ok")], "report")


# An access command like `_RELAY` that, in a submit step, passes the shell's
# output up to the first line after its first `@@prism@@ ready` line and drops
# the rest while the shell's writes still succeed, as a network partition does,
# and that never reports the end of such a step: once it drops a ready line, it
# creates the file its first argument names.
_PARTITION = """\
import os, subprocess, sys, threading
parted = sys.argv[1]
p = subprocess.Popen(sys.argv[2:], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE, start_new_session=True)
submit = threading.Event()
def feed():
    tail = b""
    try:
        while chunk := os.read(0, 65536):
            if b"submit_job()" in tail + chunk:
                submit.set()
            tail = chunk[-16:]
            os.write(p.stdin.fileno(), chunk)
    except OSError:
        pass
    p.stdin.close()
def err():
    try:
        while chunk := os.read(p.stderr.fileno(), 65536):
            os.write(2, chunk)
    except OSError:
        pass
threading.Thread(target=feed, daemon=True).start()
errs = threading.Thread(target=err, daemon=True)
errs.start()
rest, ready, after = b"", 0, 0
while chunk := os.read(p.stdout.fileno(), 65536):
    if not submit.is_set():
        os.write(1, chunk)
        continue
    *whole, rest = (rest + chunk).split(b"\\n")
    for line in whole:
        if line == b"@@prism@@ ready":
            ready += 1
            if ready > 1:
                open(parted, "w").close()
                continue
        elif ready:
            after += 1
            if after > 1:
                continue
        os.write(1, line + b"\\n")
errs.join()
sys.exit(p.wait())
"""


@_SLOW
def test_a_step_whose_lines_stop_arriving_claims_no_job_the_laptop_did_not_send(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `via: command`, through an access command that, as a network
    partition does, passes the submit step's output up to the `submitted` line
    of plan job a, drops the rest while the step's writes still succeed, and
    never reports the step's end, the first submit of plan jobs a and b times
    out, because a's ready line never arrives, so the laptop never sends the
    step b. Attempt 1 of a holds `handle`, `submit.err`, and `submitting`, b has
    no attempt dir, and campaign.json moves a to attempt 1 with its handle and
    leaves b planned at attempt 0 with nothing in `claimed`. It runs in the
    integration step, because its submits take over 2 s."""
    a, b = _plan_campaign(tmp_path, capsys, monkeypatch, 2, "10")
    relay, parted = tmp_path / "partition.py", tmp_path / "parted"
    relay.write_text(_PARTITION)
    access = {"via": "command", "exec": [sys.executable, str(relay), str(parted)]}
    _write_site(tmp_path, access={**access, "workdir": str(tmp_path / "w")})
    real_wait = remote_exec._wait

    def wait(
        proc: subprocess.Popen[bytes],
        readers: list[threading.Thread],
        deadline: float,
        killing: threading.Event,
    ) -> tuple[int, bool]:
        while (
            proc.poll() is None and not parted.exists() and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        return real_wait(
            proc, readers, time.monotonic() if parted.exists() else deadline, killing
        )

    with monkeypatch.context() as patch:
        patch.setattr(remote_exec, "_wait", wait)
        code = _submit(capsys)[0]
    jobs = tmp_path / "w" / "campaigns" / "q1" / "jobs"
    local = campaign_module.load_campaign(tmp_path / DIR)
    assert (
        code,
        sorted(os.listdir(jobs / a / "attempts" / "1")),
        (jobs / b / "attempts").exists(),
        [(j.state, j.attempt, j.handle, j.claimed) for j in local.jobs[1:]],
    ) == (
        4,
        ["handle", "submit.err", "submitting"],
        False,
        [("submitted", 1, "1002", [1]), ("planned", 0, None, [])],
    )


@_SLOW
def test_a_submit_that_a_signal_ends_leaves_the_job_its_step_was_on_claimed(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `via: command`, through `_RELAY`, a `prism remote submit` process
    gets SIGTERM once plan job a has its answer and the laptop has sent the step
    plan job b, whose claim of attempt 1 hangs in its mkdir. The signal ends the
    process before the step returns, and campaign.json lists attempt 1 of b in
    `claimed` and has b at attempt 1, as it has since the laptop sent the step
    b. The step's shell goes on to claim attempt 1 and queue its run, which then
    starts rank 0 and exits 4 with no record before any status, and a purge
    removes b's attempt dirs. The next submit sends attempt 2 of b, whose step
    fences attempt 1, and attempt 2 passes and is fetched. The report reads b's
    attempt 1 as incomplete and the plan as inconclusive, exit 5. It runs in the
    integration step, because it starts a submit process and its submits,
    fetch, and polls take over 2 s."""
    a, b = _plan_campaign(tmp_path, capsys, monkeypatch, 2, "10")
    relay = tmp_path / "relay.py"
    relay.write_text(_RELAY)
    access = {"via": "command", "exec": [sys.executable, str(relay)]}
    _write_site(tmp_path, access={**access, "workdir": str(tmp_path / "w")})
    blocked, release = tmp_path / "blocked", tmp_path / "release"
    _stub(
        tmp_path / "hang",
        "mkdir",
        "for a; do last=$a; done\ncase $last in\n"
        f'*/jobs/{b}/attempts/1) :>"{blocked}"\n'
        f'  while [ ! -e "{release}" ]; do sleep 0.05; done ;;\nesac\n'
        f'exec {shutil.which("mkdir")} "$@"\n',
    )
    argv = [sys.executable, "-m", "prism_bench", "remote", "submit"]
    argv += ["--site", "site.yaml", "--plan", "plan.yaml", "--campaign", DIR]
    env = {**os.environ, "PATH": f"{tmp_path / 'hang'}:{os.environ['PATH']}"}
    laptop = subprocess.Popen(
        [*argv, "--max-node-hours", "10", "--json"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=default_stops,  # noqa: PLW1509, the hook takes no lock
    )
    try:
        for _ in range(1200):
            if blocked.exists() or laptop.poll() is not None:
                break
            time.sleep(0.05)
        laptop.send_signal(signal.SIGTERM)
        got = laptop.wait(timeout=30)
    finally:
        release.touch()
        if laptop.poll() is None:
            laptop.kill()
            laptop.wait()
    local = campaign_module.load_campaign(tmp_path / DIR)
    jobs = tmp_path / "w" / "campaigns" / "q1" / "jobs"
    attempt = jobs / b / "attempts" / "1"
    for _ in range(400):
        if (attempt / "handle").exists():
            break
        time.sleep(0.025)
    held = sorted(os.listdir(attempt))
    run = (attempt / "handle").read_text().strip()
    (attempt / "started").write_text(f"{run}\n")
    (attempt / "log").write_text(
        "prism: rank 0 setup start\nprism: error: write of rank0/f0 raised EIO\n"
    )
    (attempt / "exit_code").write_text("4\n")
    (fake / "jobs" / run).unlink()
    first = (jobs / a / "attempts" / "1" / "handle").read_text().strip()
    _passed(tmp_path, a, 1, first, "selftest.sleep-2026T01-0")
    shutil.rmtree(attempt.parent)
    _status(capsys)
    sent = _submit(capsys)[1]["submitted"]
    _passed(tmp_path, b, 2, sent[0]["handle"], "selftest.sleep-2026T02-1")
    _status(capsys)
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    final = _status(capsys)[1]
    reported = cli.main(["report", "--campaign", DIR, "--json"])
    verdict = json.loads(capsys.readouterr().out)["verdict"]
    rows = _attempts(tmp_path / DIR)
    assert (
        got,
        [(j.state, j.attempt, j.claimed) for j in local.jobs[1:]],
        held,
        [(r["job_id"], r["attempt"]) for r in sent],
    ) == (
        -signal.SIGTERM,
        [("submitted", 1, [1]), ("submitted", 1, [1])],
        ["handle", "submit.err", "submitting"],
        [(b, 2)],
    )
    assert (
        reported,
        verdict,
        [(r.attempt, r.outcome, r.reason) for r in rows if r.job_id == b],
        final["jobs"][2]["unresolved"],
    ) == (
        5,
        "inconclusive",
        [(1, "incomplete", _UNANSWERED), (2, "ok", None)],
        [1],
    )


def _hang_claim(tmp_path: Path, job_id: str) -> tuple[Path, Path]:
    """Put first on PATH, within the caller's PATH change to `tmp_path / "hang"`,
    a mkdir that creates the file `blocked` when it is asked to create attempt 1
    of job `job_id` and waits until the file `release` exists before it does,
    and return both paths."""
    blocked, release = tmp_path / "blocked", tmp_path / "release"
    _stub(
        tmp_path / "hang",
        "mkdir",
        "for a; do last=$a; done\ncase $last in\n"
        f'*/jobs/{job_id}/attempts/1) :>"{blocked}"\n'
        f'  while [ ! -e "{release}" ]; do sleep 0.05; done ;;\nesac\n'
        f'exec {shutil.which("mkdir")} "$@"\n',
    )
    return blocked, release


def _stopped_submit(
    tmp_path: Path,
    blocked: Path,
    release: Path,
    sig: signal.Signals,
    *,
    hours: str = "10",
) -> int:
    """Run `prism remote submit` of `plan.yaml` in a process of its own, with
    `tmp_path / "hang"` first on PATH, send it `sig` once the file `blocked`
    exists, then create the file `release`, and return the process's exit
    status."""
    argv = [sys.executable, "-m", "prism_bench", "remote", "submit"]
    argv += ["--site", "site.yaml", "--plan", "plan.yaml", "--campaign", DIR]
    env = {**os.environ, "PATH": f"{tmp_path / 'hang'}:{os.environ['PATH']}"}
    laptop = subprocess.Popen(
        [*argv, "--max-node-hours", hours, "--json"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=default_stops,  # noqa: PLW1509, the hook takes no lock
    )
    try:
        deadline = time.monotonic() + HANG_S
        while not blocked.exists() and laptop.poll() is None:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        laptop.send_signal(sig)
        return laptop.wait(timeout=HANG_S)
    finally:
        release.touch()
        if laptop.poll() is None:
            laptop.kill()
            laptop.wait()


@_SLOW
@pytest.mark.parametrize(
    ("sig", "exit_code"),
    [
        pytest.param(signal.SIGINT, 130, id="interrupt"),
        pytest.param(signal.SIGTERM, -signal.SIGTERM, id="sigterm"),
        pytest.param(signal.SIGHUP, -signal.SIGHUP, id="sighup"),
        pytest.param(signal.SIGKILL, -signal.SIGKILL, id="sigkill"),
    ],
)
def test_a_rerun_after_a_signal_ends_a_submit_mid_step(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    sig: signal.Signals,
    exit_code: int,
) -> None:
    """The second sbatch queues its job before the signal ends the submit. When
    Ctrl-C ends it, its last write adds its id to `uploads`, so the approved
    limit covers the third job at attempt 1. When SIGTERM, SIGHUP, or SIGKILL
    ends it, its id stays out of `uploads`, so the rerun needs a higher limit
    and sends the third job at attempt 2. This runs with the integration tests
    because the submits and polls take over 2 s."""
    a, b, c = _plan_campaign(
        tmp_path,
        capsys,
        monkeypatch,
        3,
        "2.04",
        access={"via": "local", "workdir": str(tmp_path / "w"), "timeout_s": 120},
    )
    directory = tmp_path / DIR
    before = campaign_module.load_campaign(directory)
    calls, blocked, release = _block_second_sbatch(tmp_path, fake)
    assert _stopped_submit(tmp_path, blocked, release, sig, hours="2.04") == exit_code

    remote = Path(before.remote_dir)
    marker = remote / "jobs" / b / "attempts" / "1" / "submitting"
    shell = int(marker.read_text().split()[1])
    deadline = time.monotonic() + HANG_S
    with contextlib.suppress(ProcessLookupError):
        while True:
            os.kill(shell, 0)
            assert time.monotonic() < deadline, f"submit step {shell} did not exit"
            time.sleep(0.025)

    uploaded = json.loads((remote / "campaign.json").read_text())
    assert (len(before.uploads), len(uploaded["uploads"]), uploaded["uploads"][:1]) == (
        1,
        2,
        before.uploads,
    )
    local = campaign_module.load_campaign(directory)
    assert local.uploads == (
        uploaded["uploads"] if sig == signal.SIGINT else before.uploads
    )
    assert [(j.state, j.attempt, j.claimed) for j in local.jobs[1:]] == [
        ("submitted", 1, [1]),
        ("submitted", 1, [1]),
        ("planned", 0, []),
    ]
    code, polled = _status(capsys)
    assert code == 0
    assert (polled["jobs"][2]["attempt"], polled["jobs"][2]["handle"]) == (1, "2002")
    code, doc = _submit(capsys, hours="2.04")
    if sig == signal.SIGINT:
        assert code == 0, doc
        assert doc["submitted"] == [
            {"job_id": c, "role": "plan", "attempt": 1, "handle": "2003"}
        ]
    else:
        assert (code, doc["error"]["kind"], doc["error"]["details"]) == (
            2,
            "validation",
            [
                {
                    "loc": "--max-node-hours",
                    "msg": "bound is 2.55 node-hours, limit given is 2.04",
                }
            ],
        )
        assert calls.read_text().splitlines() == [
            f"prism:{i}:{local.nonce}" for i in (a, b)
        ]
        code, doc = _submit(capsys, hours="2.55")
        assert (code, doc["submitted"]) == (
            0,
            [{"job_id": c, "role": "plan", "attempt": 2, "handle": "2003"}],
        )
    assert calls.read_text().splitlines() == [
        f"prism:{i}:{local.nonce}" for i in (a, b, c)
    ]


def _report_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], sent: list[dict[str, Any]]
) -> tuple[int, str, dict[str, Any], dict[str, list[tuple[int, str, str | None]]]]:
    """Pass the run of each job in `sent`, as a submit document lists it, then
    status, fetch, status, and report, and return the report's exit code and
    verdict, the last status document, and each job's attempt rows."""
    for i, job in enumerate(sent):
        run_id = f"selftest.sleep-2026T0{job['attempt']}-{i}"
        _passed(tmp_path, job["job_id"], job["attempt"], job["handle"], run_id)
    _status(capsys)
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    final = _status(capsys)[1]
    reported = cli.main(["report", "--campaign", DIR, "--json"])
    verdict = json.loads(capsys.readouterr().out)["verdict"]
    rows: dict[str, list[tuple[int, str, str | None]]] = {}
    for r in _attempts(tmp_path / DIR):
        rows.setdefault(r.job_id, []).append((r.attempt, r.outcome, r.reason))
    return reported, verdict, final, rows


@_SLOW
@pytest.mark.parametrize("copy", ["kept", "purged"])
def test_a_shell_whose_laptop_dies_claims_only_the_job_it_was_sent(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    copy: str,
) -> None:
    """Under `via: local`, in a `prism remote submit` process of plan jobs a, b,
    and c, the claim of attempt 1 of b hangs in its mkdir once a has its answer
    and the laptop has sent the step b. Then that process gets SIGKILL. The
    step's shell runs in a session of its own, so it outlives the process: it claims
    b's attempt 1 and queues its run, and it ends without claiming c, which the
    laptop never sent it. Campaign.json has listed b at attempt 1 in `claimed` since
    the laptop sent it. b's run starts rank 0 and exits 4 with no record before any
    status, and a purge removes b's attempt dirs, and with `purged` the uploaded
    campaign.json too. The next submit sends attempt 2 of b, whose step fences
    attempt 1, and c, and both pass and are fetched. The report reads b's
    attempt 1 as incomplete and the plan as inconclusive, exit 5. It runs in the
    integration step, because it starts a submit process and its submits,
    fetch, and polls take over 2 s."""
    a, b, c = _plan_campaign(tmp_path, capsys, monkeypatch, 3, "10")
    blocked, release = _hang_claim(tmp_path, b)
    got = _stopped_submit(tmp_path, blocked, release, signal.SIGKILL)
    local = campaign_module.load_campaign(tmp_path / DIR)
    jobs = tmp_path / "w" / "campaigns" / "q1" / "jobs"
    attempt = jobs / b / "attempts" / "1"
    deadline = time.monotonic() + HANG_S
    while not (attempt / "handle").exists():
        assert time.monotonic() < deadline
        time.sleep(0.025)
    # The shell's pid is the second field of the `submitting` marker.
    shell = int((attempt / "submitting").read_text().split()[1])
    with contextlib.suppress(ProcessLookupError):
        while time.monotonic() < deadline:
            os.kill(shell, 0)
            time.sleep(0.025)
    held = sorted(os.listdir(attempt))
    unsent = (jobs / c / "attempts").exists()
    run = (attempt / "handle").read_text().strip()
    (attempt / "started").write_text(f"{run}\n")
    (attempt / "log").write_text(
        "prism: rank 0 setup start\nprism: error: write of rank0/f0 raised EIO\n"
    )
    (attempt / "exit_code").write_text("4\n")
    (fake / "jobs" / run).unlink()
    first = (jobs / a / "attempts" / "1" / "handle").read_text().strip()
    _passed(tmp_path, a, 1, first, "selftest.sleep-2026T01-a")
    shutil.rmtree(attempt.parent)
    if copy == "purged":
        (tmp_path / "w" / "campaigns" / "q1" / "campaign.json").unlink()
    _status(capsys)
    sent = _submit(capsys)[1]["submitted"]
    reported, verdict, final, rows = _report_rows(tmp_path, capsys, sent)
    assert (
        got,
        [(j.state, j.attempt, j.claimed) for j in local.jobs[1:]],
        held,
        unsent,
        [(r["job_id"], r["attempt"]) for r in sent],
    ) == (
        -signal.SIGKILL,
        [_SENT, _SENT, _PLANNED],
        ["handle", "submit.err", "submitting"],
        False,
        [(b, 2), (c, 2 if copy == "kept" else 1)],
    )
    assert (reported, verdict, rows[b], final["jobs"][2]["unresolved"]) == (
        5,
        "inconclusive",
        [(1, "incomplete", _UNANSWERED), (2, "ok", None)],
        [1],
    )


@_SLOW
def test_a_local_step_cut_before_its_ready_line_takes_no_job(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `via: local`, the shell of the submit step of plan job a dies by
    SIGKILL in its checks, after `@@prism@@ begin` and before its ready line, so
    the step is cut before the laptop sent it a job. Campaign.json leaves a
    planned at attempt 0 with nothing in `claimed`, the next submit sends
    attempt 1, which passes and is fetched, and the report passes the plan,
    exit 0. It runs in the integration step, because its submits, fetch, and
    polls take over 2 s."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    once = tmp_path / "once"
    _stub(
        tmp_path / "cut",
        "mkdir",
        "for x; do last=$x; done\ncase $last in\n"
        f'*/campaigns/q1/canary) if [ ! -e "{once}" ]; then :>"{once}"; '
        "kill -9 $PPID; exit 1; fi ;;\nesac\n"
        f'exec {shutil.which("mkdir")} "$@"\n',
    )
    with monkeypatch.context() as patch:
        patch.setenv("PATH", f"{tmp_path / 'cut'}:{os.environ['PATH']}")
        code, doc = _submit(capsys)
    local = campaign_module.load_campaign(tmp_path / DIR).jobs[1]
    _status(capsys)
    sent = _submit(capsys)[1]["submitted"]
    reported, verdict, _, rows = _report_rows(tmp_path, capsys, sent)
    assert (
        code,
        doc["error"]["details"],
        (local.state, local.attempt, local.claimed),
        [(r["job_id"], r["attempt"]) for r in sent],
        (reported, verdict, rows[a]),
    ) == (
        4,
        [{"loc": "remote.submit", "msg": "script ended early"}],
        _PLANNED,
        [(a, 1)],
        (0, "pass", [(1, "ok", None)]),
    )


# An access command that, as an ssh connect does, holds the stdin of a submit
# step, whose script defines `check_dirs`, until the file its second argument
# names exists, and creates the file its first argument names when it starts to
# hold. It then starts the shell and passes the rest of stdin through as it
# arrives.
_GATE = """\
import os, subprocess, sys, threading, time
blocked, release = sys.argv[1], sys.argv[2]
held = b""
while b"check_dirs()" not in held and (chunk := os.read(0, 65536)):
    held += chunk
if b"check_dirs()" in held:
    open(blocked, "w").close()
    while not os.path.exists(release):
        time.sleep(0.05)
p = subprocess.Popen(sys.argv[3:], stdin=subprocess.PIPE)
os.write(p.stdin.fileno(), held)
def feed():
    try:
        while chunk := os.read(0, 65536):
            os.write(p.stdin.fileno(), chunk)
    except OSError:
        pass
    p.stdin.close()
threading.Thread(target=feed, daemon=True).start()
sys.exit(p.wait())
"""


@_SLOW
@pytest.mark.parametrize(
    ("sig", "code"),
    [
        pytest.param(signal.SIGTERM, -signal.SIGTERM, id="sigterm"),
        pytest.param(signal.SIGINT, 130, id="interrupt"),
    ],
)
def test_a_submit_stopped_before_its_shell_starts_takes_no_job(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    sig: signal.Signals,
    code: int,
) -> None:
    """Under `via: command`, through an access command that holds the submit
    step's stdin before it starts the shell, as an ssh connect does, a `prism
    remote submit` process of plan job a gets SIGTERM or SIGINT, so no shell
    runs and the laptop sent no job. Campaign.json leaves a planned at attempt
    0 with nothing in `claimed`, the next submit sends attempt 1, which passes
    and is fetched, and the report passes the plan, exit 0. It runs in the
    integration step, because it starts a submit process and its submits,
    fetch, and polls take over 2 s."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    gate = tmp_path / "gate.py"
    gate.write_text(_GATE)
    blocked, release = tmp_path / "blocked", tmp_path / "release"
    access = {
        "via": "command",
        "exec": [sys.executable, str(gate), str(blocked), str(release)],
    }
    _write_site(tmp_path, access={**access, "workdir": str(tmp_path / "w")})
    got = _stopped_submit(tmp_path, blocked, release, sig)
    local = campaign_module.load_campaign(tmp_path / DIR).jobs[1]
    attempts = tmp_path / "w" / "campaigns" / "q1" / "jobs" / a / "attempts"
    claimed = attempts.exists()
    _write_site(tmp_path)
    _status(capsys)
    sent = _submit(capsys)[1]["submitted"]
    reported, verdict, _, rows = _report_rows(tmp_path, capsys, sent)
    assert (
        got,
        (local.state, local.attempt, local.claimed),
        claimed,
        [(r["job_id"], r["attempt"]) for r in sent],
        (reported, verdict, rows[a]),
    ) == (code, _PLANNED, False, [(a, 1)], (0, "pass", [(1, "ok", None)]))


# An access command like `_RELAY` that, in a submit step, whose script defines
# `check_dirs`, drops every line of the shell's output, or every line but the
# first when its first argument is `shell`, and that exits 255 with the line ssh
# prints after its unanswered keepalives once the shell prints its first
# `@@prism@@ ready` line or its `@@prism@@ end` line, so the laptop never sees
# the step begin.
_SILENT = """\
import os, subprocess, sys, threading
keep = sys.argv[1] == "shell"
held = b""
while b"check_dirs()" not in held and (chunk := os.read(0, 65536)):
    held += chunk
p = subprocess.Popen(sys.argv[2:], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     start_new_session=True)
os.write(p.stdin.fileno(), held)
def feed():
    try:
        while chunk := os.read(0, 65536):
            os.write(p.stdin.fileno(), chunk)
    except OSError:
        pass
    p.stdin.close()
threading.Thread(target=feed, daemon=True).start()
if b"check_dirs()" not in held:
    while chunk := os.read(p.stdout.fileno(), 65536):
        os.write(1, chunk)
    sys.exit(p.wait())
rest = b""
while chunk := os.read(p.stdout.fileno(), 65536):
    *whole, rest = (rest + chunk).split(b"\\n")
    for line in whole:
        if line == b"@@prism@@ ready" or line.startswith(b"@@prism@@ end"):
            sys.stderr.write("Timeout, server not responding.\\n")
            os._exit(255)
        if keep and line == b"@@prism@@ shell":
            os.write(1, line + b"\\n")
sys.exit(p.wait())
"""


@_SLOW
@pytest.mark.parametrize(
    ("keep", "loc"),
    [
        pytest.param("none", "access", id="no-line"),
        pytest.param("shell", "access.setup", id="shell-line"),
    ],
)
def test_a_step_whose_output_never_arrives_claims_no_job(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    keep: str,
    loc: str,
) -> None:
    """Under `via: command`, through an access command that delivers the submit
    step's script, drops all of its output, or all but `@@prism@@ shell`, and
    exits 255 once the shell has run its checks and staging, the submit of plan
    job a fails at `access`, or at `access.setup` when the shell line arrived,
    exit 3. The laptop never saw the ready line, so it sent the shell no job:
    campaign.json leaves a planned at attempt 0 with nothing in `claimed`, and a
    has no attempt dir. The copy of campaign.json that the shell uploaded
    before its ready line names a at attempt 1. Status keeps a at attempt 0
    because the submit's last write recorded its id. The next submit sends
    attempt 1, which passes and is fetched. The report reads that one attempt
    and passes the plan, exit 0. It runs in the integration step, because its
    submits, fetch, and polls take over 2 s."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    relay = tmp_path / "silent.py"
    relay.write_text(_SILENT)
    access = {"via": "command", "exec": [sys.executable, str(relay), keep]}
    _write_site(tmp_path, access={**access, "workdir": str(tmp_path / "w")})
    code, doc = _submit(capsys)
    local = campaign_module.load_campaign(tmp_path / DIR).jobs[1]
    attempts = tmp_path / "w" / "campaigns" / "q1" / "jobs" / a / "attempts"
    claimed = attempts.exists()
    _write_site(tmp_path)
    _status(capsys)
    sent = _submit(capsys)[1]["submitted"]
    reported, verdict, _, rows = _report_rows(tmp_path, capsys, sent)
    assert (
        code,
        doc["error"]["details"][0]["loc"],
        (local.state, local.attempt, local.claimed),
        claimed,
        [(r["job_id"], r["attempt"]) for r in sent],
        (reported, verdict, rows[a]),
    ) == (
        3,
        loc,
        _PLANNED,
        False,
        [(a, 1)],
        (0, "pass", [(1, "ok", None)]),
    )


# An access command that reads all of stdin before it starts the shell, as a
# relay that waits for the end of its input does, and that creates the file its
# first argument names once that input holds a submit step.
_BUFFERED = """\
import os, subprocess, sys
held, body = sys.argv[1], b""
while chunk := os.read(0, 65536):
    body += chunk
    if b"submit_job()" in body and not os.path.exists(held):
        open(held, "w").close()
sys.exit(subprocess.run(sys.argv[2:], input=body).returncode)
"""


@_SLOW
def test_an_access_that_reads_all_of_stdin_first_runs_no_submit_step(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `via: command`, through an access command that reads all of stdin
    before it starts the shell, the status poll of a submit of plan job a runs,
    because its stdin closes after the script, and the submit step times out
    with no ready line, because its stdin stays open until the laptop sends it
    a job. The error names that cause at `access`, campaign.json leaves a
    planned at attempt 0 with nothing in `claimed`, and a has no attempt dir.
    The test ends the step's wait once the access command holds the submit
    step, as the deadline would. It runs in the integration step, because its
    submits take over 2 s."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    relay, held = tmp_path / "buffered.py", tmp_path / "held"
    relay.write_text(_BUFFERED)
    access = {"via": "command", "exec": [sys.executable, str(relay), str(held)]}
    _write_site(tmp_path, access={**access, "workdir": str(tmp_path / "w")})
    real_wait = remote_exec._wait

    def wait(
        proc: subprocess.Popen[bytes],
        readers: list[threading.Thread],
        deadline: float,
        killing: threading.Event,
    ) -> tuple[int, bool]:
        while proc.poll() is None and not held.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        return real_wait(
            proc, readers, time.monotonic() if held.exists() else deadline, killing
        )

    with monkeypatch.context() as patch:
        patch.setattr(remote_exec, "_wait", wait)
        code, doc = _submit(capsys)
    local = campaign_module.load_campaign(tmp_path / DIR).jobs[1]
    attempts = tmp_path / "w" / "campaigns" / "q1" / "jobs" / a / "attempts"
    msg = (
        "step 1 took no job before its timeout: the access connect hung before sh "
        "started, its checks on the login node ran past access.timeout_s, or the "
        "access command reads all of stdin before it starts sh, which a submit "
        "step cannot run under"
    )
    assert (
        code,
        doc["error"]["details"][-1],
        (local.state, local.attempt, local.claimed),
        attempts.exists(),
    ) == (4, {"loc": "access", "msg": msg}, _PLANNED, False)


# The prefix of the access commands below: read stdin up to the last line of
# the step's script, a call of its main, and run any step but submit as given.
_SUBMIT_ONLY = """\
import os, subprocess, sys, time
argv = sys.argv[2:]
body = b""
while chunk := os.read(0, 65536):
    body += chunk
    if body.endswith(b"\\n") and body.rsplit(b"\\n", 2)[-2].startswith(b'main "$@"'):
        break
if b"submit_job()" not in body:
    sys.exit(subprocess.run(argv, input=body).returncode)
"""

# An access command that, in a submit step, leaves the shell running in a session
# of its own beside a holder in another session, which keeps the shell's stdin
# open and writes the shell's output to the file its first argument names until
# the shell's stdout closes. The holder then creates `<first arg>.closed`. The
# access command sends the laptop none of the shell's lines and waits until the
# laptop kills it, so the shell outlives it with its stdin open, as under ssh
# while the server keeps the session of a laptop that is gone (inferred). It
# writes the pids of the holder and the shell to the file `<first arg>.pid`.
_HELD_STDIN = (
    _SUBMIT_ONLY
    + """\
r_in, w_in = os.pipe()
r_out, w_out = os.pipe()
hold = (
    "import os, sys\\n"
    "with open(sys.argv[1], 'wb', buffering=0) as out:\\n"
    "    while chunk := os.read(0, 65536):\\n"
    "        out.write(chunk)\\n"
    "open(sys.argv[1] + '.closed', 'w').close()\\n"
)
holder = subprocess.Popen(
    [sys.executable, "-c", hold, sys.argv[1]], stdin=r_out, pass_fds=(w_in,),
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
)
shell = subprocess.Popen(argv, stdin=r_in, stdout=w_out, stderr=subprocess.DEVNULL,
                         start_new_session=True)
with open(sys.argv[1] + ".pid", "w") as pids:
    pids.write(f"{holder.pid} {shell.pid}\\n")
for fd in (r_in, r_out, w_out):
    os.close(fd)
while body:
    body = body[os.write(w_in, body):]
os.close(w_in)
time.sleep(3600)
"""
)


@_SLOW
@pytest.mark.skipif(
    shutil.which("timeout") is None, reason="the step bounds its wait by timeout(1)"
)
def test_a_step_that_gets_no_line_ends_at_its_timeout_and_frees_the_claim(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under `via: command`, through an access command that leaves the shell
    running with its stdin open and sends none of its lines, the first submit
    times out with no job taken. The shell, which gets no line within
    `access.timeout_s` of its ready line while its stdin stays open, ends as
    `stop` does: its last line is `@@prism@@ end 0`, and the owner file and
    temp file of its claim are gone. So a rerun stages the campaign again and
    submits the canary at attempt 1, since no step took it. The shell prints
    its end line before its exit trap removes the temp file. So the test
    reads the lines and the claim once the shell's stdout has closed, after
    the shell has ended. It runs in the integration step, because its
    submits and the 2 s wait of the shell take over 2 s."""
    relay, out = tmp_path / "held.py", tmp_path / "shell.out"
    relay.write_text(_HELD_STDIN)
    access = {
        "via": "command",
        "exec": [sys.executable, str(relay), str(out)],
        "workdir": str(tmp_path / "w"),
        "timeout_s": 2,
    }
    _write_site(tmp_path, access=access)
    remote = tmp_path / "w" / "campaigns" / "q1"
    try:
        code, doc = _submit(capsys)
        closed = Path(f"{out}.closed")
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not closed.exists():
            time.sleep(0.1)
        lines = out.read_text().splitlines()
        claim = sorted(p.name for p in remote.glob("owner*"))
        _write_site(tmp_path)
        rerun, again = _submit(capsys)
    finally:
        for pid in Path(f"{out}.pid").read_text().split():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(int(pid), signal.SIGKILL)
    assert (code, doc["error"]["details"][0], closed.exists(), lines, claim) == (
        4,
        {"loc": "remote.submit", "msg": "timed out after 2 s"},
        True,
        ["@@prism@@ shell", "@@prism@@ begin", "@@prism@@ ready", "@@prism@@ end 0"],
        [],
    )
    assert (rerun, [(j["job_id"], j["attempt"]) for j in again["submitted"]]) == (
        0,
        [(CANARY_ID, 1)],
    )


# An access command that, in a submit step, starts the shell in a session of its
# own, passes its output on up to its `@@prism@@ begin` line, then closes the
# shell's stdout, waits for the shell to end, and exits 255.
_CUT_STDOUT = (
    _SUBMIT_ONLY
    + """\
shell = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, start_new_session=True)
shell.stdin.write(body)
shell.stdin.flush()
seen = b""
while b"@@prism@@ begin\\n" not in seen and (
    chunk := os.read(shell.stdout.fileno(), 65536)
):
    seen += chunk
    os.write(1, chunk)
shell.stdout.close()
shell.wait()
sys.exit(255)
"""
)


@_SLOW
@pytest.mark.parametrize("shell", ["sh", "zsh"])
def test_a_first_step_whose_stdout_closes_frees_the_claim(
    shell: str,
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `via: command`, the first submit's shell, whose stdout the access
    command closes after its `@@prism@@ begin` line, ends at a write to that
    stdout after its claim, through its exit trap: no temp file of its claim is
    left, and the owner file has one name. The `zsh` row runs the step's `sh`
    as zsh in sh emulation. It runs in the integration step with the other
    end-to-end cases, because each row stages a campaign, which takes about
    1 s."""
    if shell == "zsh":
        zsh = shutil.which("zsh")
        if zsh is None:
            pytest.skip("needs zsh")
        _stub(tmp_path / "zsh-sh", "sh", f'exec "{zsh}" --emulate sh "$@"\n')
        monkeypatch.setenv("PATH", f"{tmp_path / 'zsh-sh'}:{os.environ['PATH']}")
    relay = tmp_path / "cut.py"
    relay.write_text(_CUT_STDOUT)
    access = {
        "via": "command",
        "exec": [sys.executable, str(relay), "-"],
        "workdir": str(tmp_path / "w"),
    }
    _write_site(tmp_path, access=access)
    code, doc = _submit(capsys)
    remote = tmp_path / "w" / "campaigns" / "q1"
    claim = [(p.name, p.stat().st_nlink) for p in sorted(remote.glob("owner*"))]
    assert (code, doc["error"]["details"], claim) == (
        4,
        [{"loc": "remote.submit", "msg": "script ended early"}],
        [("owner", 1)],
    )


@_SLOW
def test_a_job_in_flight_when_its_step_stopped_keeps_its_cell_inconclusive(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `via: local`, the submit step of plan job a times out while the mkdir
    of its claim of attempt 1 hangs, and the kill of its shell stops the mkdir,
    so no dir and no answer of attempt 1 ever show. The laptop had sent the step
    a, so campaign.json keeps attempt 1 claimed, the next submit sends attempt
    2, whose step fences attempt 1, and attempt 2 passes and is fetched. The
    report reads attempt 1 as incomplete and the plan as inconclusive, exit 5,
    and the status after the fetch lists attempt 1 in `unresolved` and asks the
    user. The test ends the step's wait once the mkdir hangs, as the deadline
    would. It runs in the integration step, because its submits, fetch, and
    polls take over 2 s."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    blocked, _ = _hang_claim(tmp_path, a)
    real_wait = remote_exec._wait

    def wait(
        proc: subprocess.Popen[bytes],
        readers: list[threading.Thread],
        deadline: float,
        killing: threading.Event,
    ) -> tuple[int, bool]:
        while (
            proc.poll() is None and not blocked.exists() and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        return real_wait(
            proc, readers, time.monotonic() if blocked.exists() else deadline, killing
        )

    with monkeypatch.context() as patch:
        patch.setattr(remote_exec, "_wait", wait)
        patch.setenv("PATH", f"{tmp_path / 'hang'}:{os.environ['PATH']}")
        code = _submit(capsys)[0]
    local = campaign_module.load_campaign(tmp_path / DIR).jobs[1]
    attempts = tmp_path / "w" / "campaigns" / "q1" / "jobs" / a / "attempts"
    held = sorted(os.listdir(attempts)) if attempts.exists() else []
    _status(capsys)
    sent = _submit(capsys)[1]["submitted"]
    reported, verdict, final, rows = _report_rows(tmp_path, capsys, sent)
    assert (
        code,
        (local.state, local.attempt, local.claimed),
        held,
        [(r["job_id"], r["attempt"]) for r in sent],
        (reported, verdict, rows[a]),
        (final["jobs"][1]["unresolved"], final["next"]["ask_user"]),
    ) == (
        4,
        _SENT,
        [],
        [(a, 2)],
        (5, "inconclusive", [(1, "incomplete", _UNANSWERED), (2, "ok", None)]),
        ([1], True),
    )


@_SLOW
def test_a_first_attempt_whose_refusal_shows_reads_not_started_and_its_cell_passes(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first sbatch of plan job a fails before it queues anything, so the
    step writes the `refused` marker of attempt 1 and its `rejected` line, and
    status reads the job as ambiguous. `--retry ambiguous` sends attempt 2,
    which passes and is fetched, while the `refused` marker of attempt 1 stays.
    Status names the report, which reads attempt 1 as not started, `submit
    refused`, and passes the plan, exit 0. It runs in the integration step,
    because its submits, fetch, and polls take over 2 s, and the classify row
    `refused` in `tests/unit/test_survivorship.py` and
    `test_a_refusal_settles_an_attempt_only_while_its_marker_shows` pin the
    rules."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    calls = tmp_path / "sbatch.calls"
    _stub(
        tmp_path / "bin",
        "sbatch",
        "for a; do case $a in --comment=*) c=${a#--comment=};; esac; done\n"
        f'echo "$c" >>"{calls}"; k=$(($(wc -l <"{calls}"))); n=$((2000 + k))\n'
        f"if [ \"$k\" = 1 ]; then echo '{QOS}' >&2; exit 1; fi\n"
        f'echo "PENDING $c prism-q1" >"{fake}/jobs/$n"\necho "$n"\n',
    )
    first = _submit(capsys)[0]
    polled = _status(capsys)[1]["jobs"][1]
    sent = _submit(capsys, "--retry", "ambiguous")[1]["submitted"]
    _passed(tmp_path, a, 2, sent[0]["handle"], "selftest.sleep-2026T02-0")
    _status(capsys)
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    final = _status(capsys)[1]
    reported = cli.main(["report", "--campaign", DIR, "--json"])
    verdict = json.loads(capsys.readouterr().out)["verdict"]
    rows = _attempts(tmp_path / DIR)
    attempt = tmp_path / "w" / "campaigns" / "q1" / "jobs" / a / "attempts" / "1"
    assert (
        first,
        (polled["state"], polled["refused"]),
        [r["attempt"] for r in sent],
        sorted(os.listdir(attempt)),
    ) == (
        0,
        ("ambiguous", [1]),
        [2],
        ["handle.tmp", "refused", "submit.err", "submitting"],
    )
    assert (
        reported,
        verdict,
        [(r.outcome, r.reason) for r in rows if r.job_id == a],
        final["jobs"][1]["unresolved"],
        final["next"]["argv"][1],
    ) == (0, "pass", [("not_started", "submit refused"), ("ok", None)], [], "report")


@_SLOW
@pytest.mark.parametrize(
    ("purge", "retry"),
    [
        pytest.param("dirs", (), id="purged-dirs"),
        pytest.param("files", ("--retry", "ambiguous"), id="purged-files"),
    ],
)
def test_a_refusal_whose_marker_a_purge_removed_never_passes_the_plan(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    purge: str,
    retry: tuple[str, ...],
) -> None:
    """The first sbatch of plan job a queues run 2001 and then fails on a lost
    answer, so the step writes the `refused` marker of attempt 1 and its
    `rejected` line. Run 2001 then starts rank 0 and exits 4 with no record
    before any status, and a purge removes the job's attempt dirs, or only their
    files, the `refused` marker included. The next submit sends attempt 2, with
    `--retry ambiguous` when the empty dir of attempt 1 is left, and attempt 2
    passes and is fetched. The report reads attempt 1 as incomplete and the
    plan as inconclusive, exit 5, while `next` asks the user with the status
    argv, because no `refused` marker shows the refusal any more. It runs in the
    integration step, because its submits, fetch, and polls take over 2 s, and
    the unit cases
    `test_a_refusal_settles_an_attempt_only_while_its_marker_shows` and the
    classify row `refusal-gone` in `tests/unit/test_survivorship.py` pin the
    rules."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    calls = tmp_path / "sbatch.calls"
    lost = "sbatch: error: Batch job submission failed: Socket timed out"
    _stub(
        tmp_path / "bin",
        "sbatch",
        "for a; do case $a in --comment=*) c=${a#--comment=};; esac; done\n"
        f'echo "$c" >>"{calls}"; k=$(($(wc -l <"{calls}"))); n=$((2000 + k))\n'
        f'echo "PENDING $c prism-q1" >"{fake}/jobs/$n"\n'
        f'if [ "$k" = 1 ]; then echo \'{lost}\' >&2; exit 1; fi\necho "$n"\n',
    )
    first = _submit(capsys)[0]
    refused = campaign_module.load_campaign(tmp_path / DIR).jobs[1].refused
    attempts = tmp_path / "w" / "campaigns" / "q1" / "jobs" / a / "attempts"
    (attempts / "1" / "started").write_text("2001\n")
    (attempts / "1" / "log").write_text(
        "prism: rank 0 setup start\nprism: error: write of rank0/f0 raised EIO\n"
    )
    (attempts / "1" / "exit_code").write_text("4\n")
    (fake / "jobs" / "2001").unlink()
    if purge == "dirs":
        shutil.rmtree(attempts)
    else:
        for path in (attempts / "1").iterdir():
            path.unlink()
    _status(capsys)
    sent = _submit(capsys, *retry)[1]["submitted"]
    _passed(tmp_path, a, 2, sent[0]["handle"], "selftest.sleep-2026T02-0")
    _status(capsys)
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    final = _status(capsys)[1]
    reported = cli.main(["report", "--campaign", DIR, "--json"])
    verdict = json.loads(capsys.readouterr().out)["verdict"]
    rows = _attempts(tmp_path / DIR)
    assert (first, refused, [r["attempt"] for r in sent]) == (0, [1], [2])
    assert (
        reported,
        verdict,
        [(r.outcome, r.reason) for r in rows if r.job_id == a],
        final["jobs"][1]["unresolved"],
        (final["next"]["ask_user"], final["next"]["argv"][1:3]),
    ) == (
        5,
        "inconclusive",
        [("incomplete", _REFUSAL_GONE), ("ok", None)],
        [1],
        (True, ["remote", "status"]),
    )


@_SLOW
def test_a_count_of_no_rank_read_while_the_attempt_ran_keeps_its_cell_inconclusive(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fetch while attempt 1 of plan job a runs its launch preamble brings a log
    tail whose count line reads 0 ranks started. The run then starts rank 0 and
    exits 4 with no record, and a purge removes the job's attempt dirs before
    the next fetch, so the campaign dir keeps that tail and no exit code. The
    retry, attempt 2, passes and is fetched, and status names the report. The
    report reads attempt 1 as incomplete and the plan as inconclusive, exit 5,
    because no exit code shows that the count covers the whole run. It runs in
    the integration step, because its two submits and two fetches take over 2 s,
    and the classify rows `no-rank-yet-without-an-exit-code` and `no-rank` in
    `tests/unit/test_survivorship.py` pin the rule."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    remote = tmp_path / "w" / "campaigns" / "q1"
    # The canary's log on the cluster names its record, as its fetched tail does,
    # so a fetch keeps the record that the next submit's canary gate reads.
    canary = Path("canary") / "jobs" / CANARY_ID / "attempts" / "1"
    (remote / canary / "log").write_text(
        (tmp_path / DIR / canary / "log.tail").read_text()
    )
    handle = _submit(capsys)[1]["submitted"][0]["handle"]
    attempt = remote / "jobs" / a / "attempts" / "1"
    line = (fake / "jobs" / handle).read_text()
    (fake / "jobs" / handle).write_text(line.replace("PENDING", "RUNNING"))
    (attempt / "started").write_text(f"{handle}\n")
    (attempt / "log").write_text("prism: launch preamble\n")
    running = _status(capsys)[1]["jobs"][1]
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    early = (tmp_path / DIR / "jobs" / a / "attempts" / "1" / "log.tail").read_text()
    (attempt / "log").write_text(
        "prism: launch preamble\nprism: rank 0 setup start\n"
        "prism: error: write of rank0/f0 raised EIO\n"
    )
    (attempt / "exit_code").write_text("4\n")
    (fake / "jobs" / handle).unlink()
    shutil.rmtree(remote / "jobs" / a / "attempts")
    purged = _status(capsys)[1]["jobs"][1]
    resent = _submit(capsys)[1]["submitted"]
    _passed(tmp_path, a, 2, resent[0]["handle"], "selftest.sleep-2026T02-0")
    _status(capsys)
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    final = _status(capsys)[1]
    reported = cli.main(["report", "--campaign", DIR, "--json"])
    verdict = json.loads(capsys.readouterr().out)["verdict"]
    rows = _attempts(tmp_path / DIR)
    assert (
        reported,
        verdict,
        [(r.outcome, r.reason) for r in rows if r.job_id == a],
    ) == (
        5,
        "inconclusive",
        [
            (
                "incomplete",
                "no exit code, so a rank may have started after the count was read",
            ),
            ("ok", None),
        ],
    )
    assert (
        (running["state"], running["submitted"]),
        early,
        (purged["state"], purged["attempt"]),
        [r["attempt"] for r in resent],
        final["next"]["argv"][1],
    ) == (
        ("running", [1]),
        "ranks_started 0\nprism: launch preamble\n",
        ("planned", 1),
        [2],
        "report",
    )


@_SLOW
def test_an_adopted_run_never_hides_an_older_call_that_has_not_answered(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first two sbatch calls of plan job a each kill the submit step that
    made them, so neither step writes a handle marker, and each call queues its
    run later, as an sbatch whose shell died can. Call 1 queues run 2001 while
    attempt 2 is the newest, and status adopts 2001 for attempt 2 but leaves
    attempt 2 out of `submitted`, since attempt 1's call has no answer and 2001
    may be its run, as the `started` marker that 2001 then writes in attempt 1
    shows. That run dies with no record, and the retry, attempt 3, passes and is
    fetched. Status then lists attempt 2 in `unresolved` and asks the user, with
    the status that reads the campaign again, rather than name the report while
    call 2 can still queue a run. Call 2 then queues run 2002, which status
    lists in `other_runs`, and the report reads attempt 2 as incomplete and
    exits 5. It runs in the integration step, because its three submits take
    over 2 s, and
    `test_an_adopted_run_counts_for_the_newest_attempt_only_when_no_older_call_waits`
    pins the rule."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    calls = tmp_path / "sbatch.calls"
    # Calls 1 and 2 kill the shell of the step that made them, whose pid the
    # attempt's `submitting` marker names, and queue nothing yet.
    _stub(
        tmp_path / "bin",
        "sbatch",
        "for x; do case $x in --comment=*) c=${x#--comment=};; esac; done\n"
        f'echo "$c" >>"{calls}"; k=$(($(wc -l <"{calls}"))); n=$((2000 + k))\n'
        'if [ "$k" -le 2 ]; then\n'
        '  read -r h p _ <"attempts/$PRISM_ATTEMPT/submitting"\n'
        '  kill -9 "$p"; exit 0\n'
        "fi\n"
        f'echo "PENDING $c prism-q1" >"{fake}/jobs/$n"\necho "$n"\n',
    )

    def answer(k: int) -> None:
        comment = calls.read_text().splitlines()[k - 1]
        (fake / "jobs" / str(2000 + k)).write_text(f"PENDING {comment} prism-q1\n")

    def polled() -> tuple[Any, ...]:
        doc = _status(capsys)[1]
        job, step = doc["jobs"][1], doc["next"]
        word = step["argv"][1 + (step["argv"][1] == "remote")] if step["argv"] else None
        return (
            (job["attempt"], job["handle"], job["other_runs"]),
            (job["submitted"], job["unresolved"]),
            (step["ask_user"], word),
        )

    remote = tmp_path / "w" / "campaigns" / "q1" / "jobs" / a / "attempts"
    first = _submit(capsys)[0]
    _status(capsys)
    second = _submit(capsys, "--retry", "ambiguous")[0]
    answer(1)
    adopted = polled()
    line = (fake / "jobs" / "2001").read_text()
    (fake / "jobs" / "2001").write_text(line.replace("PENDING", "RUNNING"))
    (remote / "1" / "started").write_text("2001\n")
    started = polled()
    (remote / "1" / "log").write_text(
        "prism: rank 0 setup start\nsrun: error: node-b: task 0: Terminated\n"
    )
    (remote / "1" / "exit_code").write_text("143\n")
    (fake / "jobs" / "2001").unlink()
    ended = polled()
    third = _submit(capsys, "--retry", "ambiguous")[1]["submitted"]
    _passed(tmp_path, a, 3, third[0]["handle"], "selftest.sleep-2026T02-0")
    _status(capsys)
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    fetched = polled()
    answer(2)
    late = polled()
    reported = cli.main(["report", "--campaign", DIR, "--json"])
    capsys.readouterr()
    rows = _attempts(tmp_path / DIR)
    assert ((first, second), [r["attempt"] for r in third]) == ((4, 4), [3])
    assert [adopted, started, ended, fetched, late] == [
        ((2, "2001", []), ([], [1]), (False, "status")),
        ((2, None, ["2001"]), ([1], []), (False, "status")),
        ((2, None, []), ([1], []), (False, "fetch")),
        ((3, "2003", []), ([1, 3], [2]), (True, "status")),
        ((3, "2003", ["2002"]), ([1, 3], [2]), (False, "status")),
    ]
    assert (reported, [(r.attempt, r.outcome) for r in rows if r.job_id == a]) == (
        5,
        [(1, "lost"), (2, "incomplete"), (3, "ok")],
    )


@_PROC
@_SLOW
def test_follow_waits_for_an_older_claim_whose_sbatch_answers_after_its_retry_passed(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Follow drives a plan job a whose first sbatch blocks after its step claimed
    attempt 1. Follow runs that submit, and the controller times out while the
    step lives on, as a remote shell can when its ssh client gives up, so follow
    exits 4. The next follow reads a as ambiguous and stops at the retry, which
    sends attempt 2, and attempt 2 passes. The third follow then polls status
    while the step that claimed attempt 1 still runs, because its sbatch may
    still queue a run. The sbatch then queues run 2001, which keeps a in flight,
    and the run dies of SIGTERM with no record. Follow fetches both attempts and
    returns the report, which reads cell a as lost and exits 5. Each command is
    one that follow ran or that its stop named. It runs in the integration step,
    because its three submits take over 2 s, and the unit cases
    `test_older_claims_without_an_answer` and
    `test_status_reads_whether_the_step_of_an_older_claim_runs` pin the rule."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    calls, blocked = tmp_path / "sbatch.calls", tmp_path / "sbatch.blocked"
    go = tmp_path / "sbatch.go"
    _stub(
        tmp_path / "bin",
        "sbatch",
        "for a; do case $a in --comment=*) c=${a#--comment=};; esac; done\n"
        f'echo "$c" >>"{calls}"; k=$(($(wc -l <"{calls}"))); n=$((2000 + k))\n'
        f'if [ "$k" = 1 ]; then :>"{blocked}"\n'
        f'  while [ ! -e "{go}" ]; do sleep 0.05; done\nfi\n'
        f'echo "PENDING $c prism-q1" >"{fake}/jobs/$n"\necho "$n"\n',
    )
    held: list[subprocess.Popen[bytes]] = []
    real_wait = remote_exec._wait

    def wait(
        proc: subprocess.Popen[bytes],
        readers: list[threading.Thread],
        deadline: float,
        killing: threading.Event,
    ) -> tuple[int, bool]:
        while (
            proc.poll() is None and not blocked.exists() and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        if blocked.exists() and not held:
            # The controller gives up on the step and leaves it running.
            held.append(proc)
            return -9, True
        return real_wait(proc, readers, deadline, killing)

    def release() -> None:
        go.touch()
        for proc in held:
            proc.wait(timeout=60)

    attempt = tmp_path / "w" / "campaigns" / "q1" / "jobs" / a / "attempts" / "1"

    def die() -> None:
        (attempt / "started").write_text("2001\n")
        (attempt / "log").write_text(
            "prism: rank 0 setup start\nsrun: error: node-b: task 0: Terminated\n"
        )
        (attempt / "exit_code").write_text("143\n")
        (fake / "jobs" / "2001").unlink()

    events: list[Any] = []
    real_status = campaign_module.status

    def status(*args: Any, **kwargs: Any) -> dict[str, Any]:
        event = events.pop(0) if events else None
        if event is not None:
            event()
        return real_status(*args, **kwargs)

    def follow() -> tuple[list[str] | None, list[dict[str, Any]]]:
        got = follow_module.follow(
            DIR, None, 0, resume=["resume"], as_json=True, clock=FakeClock()
        )
        return got, [json.loads(x) for x in capsys.readouterr().out.splitlines()]

    monkeypatch.setattr(follow_module, "status", status)
    try:
        with monkeypatch.context() as patch, pytest.raises(StepTimeout) as cut:
            patch.setattr(remote_exec, "_wait", wait)
            follow()
        timed_out = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
        asked = follow()
        assert asked[0] is None
        retry = asked[1][-1]["argv"]
        assert cli.main([*retry[1:]]) == 0
        retried = json.loads(capsys.readouterr().out)["submitted"]
        _passed(tmp_path, a, 2, "2002", "selftest.sleep-2026T02-0")
        events.extend([None, release, die])
        done = follow()
    finally:
        release()
    reported = cli.main(["report", "--campaign", DIR, "--json"])
    cells = json.loads(capsys.readouterr().out)["survivorship"]
    local = str(tmp_path / DIR)

    def trace(lines: list[dict[str, Any]]) -> list[tuple[str, str]]:
        return [
            (d["event"], d["next"]["why"] if d["event"] == "poll" else d["argv"][2])
            for d in lines
        ]

    assert (cut.value.details[0], [d["event"] for d in timed_out]) == (
        {"loc": "remote.submit", "msg": "timed out after 60 s"},
        ["poll"],
    )
    assert (trace(asked[1]), retried) == (
        [
            ("poll", "1 job ambiguous; retry with --retry ambiguous"),
            ("stop", "submit"),
        ],
        [{"job_id": a, "role": "plan", "attempt": 2, "handle": "2002"}],
    )
    assert trace(done[1]) == [
        (
            "poll",
            (
                f"1 job in flight; job {a} attempt 1 waits for the scheduler to answer"
                " the submit step that claimed it"
            ),
        ),
        (
            "poll",
            (
                f"1 job in flight; job {a} ended, but its run 2001 is still queued;"
                f" prism remote cancel --campaign {local} --only {a} cancels it if the"
                " queue lists it with the job's tag, and skips it otherwise"
            ),
        ),
        ("poll", "1 job finished and not fetched"),
        ("ran", "fetch"),
        ("poll", "every job succeeded and is fetched"),
    ]
    assert (
        done[0],
        reported,
        [(c["job"], c["state"], c["ok"], c["lost"]) for c in cells],
    ) == (
        ["prism", "report", "--campaign", local, "--json"],
        5,
        [("a", "lost", 1, 1)],
    )


@_SLOW
def test_an_unanswered_canary_claim_holds_back_the_report_and_not_the_plan(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first sbatch of the canary kills the submit step that made it and
    queues no run, so canary attempt 1 has no answer and the first submit exits
    4. Follow stops at the retry of the ambiguous canary, which sends attempt 2,
    and attempt 2 passes. The next follow fetches the canary and runs the submit
    of plan job a while status lists canary attempt 1 in `unresolved`. It
    fetches a once a passes, and then stops at the status that reads canary
    attempt 1 again rather than return the report. After the first submit, each
    command is one that follow ran or that its stop named. It runs in the
    integration step, because its three submits take over 2 s, and
    `test_next_action_waits_for_an_unanswered_submit` pins the order."""
    _write_site(tmp_path)
    plan = {**LOOP_PLAN, "jobs": [{**SLEEP, "name": "a", "ranks": 1, "repeat": 1}]}
    Path("plan.yaml").write_text(yaml.safe_dump(plan))
    calls = tmp_path / "sbatch.calls"
    # Call 1 kills the shell of the step that made it, whose pid the attempt's
    # `submitting` marker names, and queues nothing.
    bin_dir = _stub(
        tmp_path / "bin",
        "sbatch",
        f'if [ "$1" = --test-only ]; then exec "{FAKESLURM}/sbatch" "$@"; fi\n'
        "for x; do case $x in --comment=*) c=${x#--comment=};; esac; done\n"
        f'echo "$c" >>"{calls}"; k=$(($(wc -l <"{calls}"))); n=$((2000 + k))\n'
        'if [ "$k" = 1 ]; then\n'
        '  read -r h p _ <"attempts/$PRISM_ATTEMPT/submitting"\n'
        '  kill -9 "$p"; exit 0\n'
        "fi\n"
        f'echo "PENDING $c prism-q1" >"{fake}/jobs/$n"\necho "$n"\n',
    ).parent
    _stub(
        bin_dir,
        "findmnt",
        f"case \"$*\" in '-rno FSTYPE,SOURCE --target {tmp_path / 'scratch'}')"
        " echo 'ext4 /dev/sda' ;; *) exit 1 ;; esac\n",
    )
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    (fake / "jobs").mkdir()
    remote = tmp_path / "w" / "campaigns" / "q1"

    def canary_passed() -> None:
        attempt = remote / "canary" / "jobs" / CANARY_ID / "attempts" / "2"
        handle = (attempt / "handle").read_text().strip()
        record = _run_of(
            tmp_path, CANARY_ID, run_id="selftest.sleep-2026T01-0"
        ).model_copy(update={"target": _target("ext4", str(tmp_path / "scratch"))})
        (remote / "canary" / "records").mkdir(exist_ok=True)
        path = remote / "canary" / "records" / f"{record.run_id}.json"
        path.write_text(record.model_dump_json())
        for name, text in (("started", handle), ("exit_code", "0")):
            (attempt / name).write_text(f"{text}\n")
        (attempt / "log").write_text(f"prism: rank 0 setup start\n{path}\n")
        (fake / "jobs" / handle).unlink()

    def plan_passed() -> None:
        handle = (remote / "jobs" / a / "attempts" / "1" / "handle").read_text()
        _passed(tmp_path, a, 1, handle.strip(), "selftest.sleep-2026T02-0")

    events: list[Any] = []
    real_status = campaign_module.status

    def status(*args: Any, **kwargs: Any) -> dict[str, Any]:
        event = events.pop(0) if events else None
        if event is not None:
            event()
        return real_status(*args, **kwargs)

    def follow() -> tuple[list[str] | None, list[dict[str, Any]]]:
        got = follow_module.follow(
            DIR, None, 0, resume=["resume"], as_json=True, clock=FakeClock()
        )
        return got, [json.loads(x) for x in capsys.readouterr().out.splitlines()]

    def trace(lines: list[dict[str, Any]]) -> list[tuple[str, str]]:
        return [
            (d["event"], d["next"]["why"] if d["event"] == "poll" else d["argv"][2])
            for d in lines
        ]

    monkeypatch.setattr(follow_module, "status", status)
    first = _submit(capsys)[0]
    [a] = [j.job_id for j in campaign_module.load_campaign(tmp_path / DIR).jobs[1:]]
    asked = follow()
    assert cli.main([*asked[1][-1]["argv"][1:]]) == 0
    retried = json.loads(capsys.readouterr().out)["submitted"]
    canary_passed()
    events.extend([None, None, plan_passed])
    done = follow()
    local = campaign_module.load_campaign(tmp_path / DIR)
    assert (first, trace(asked[1]), retried) == (
        4,
        [
            ("poll", "1 job ambiguous; retry with --retry ambiguous"),
            ("stop", "submit"),
        ],
        [{"job_id": CANARY_ID, "role": "canary", "attempt": 2, "handle": "2002"}],
    )
    assert (done[0], trace(done[1])) == (
        None,
        [
            ("poll", "canary finished and not fetched"),
            ("ran", "fetch"),
            (
                "poll",
                (
                    "1 job planned; the bound is 1.53 node-hours, so confirm the"
                    " limit of 1.61 with the user before you submit"
                ),
            ),
            ("ran", "submit"),
            ("poll", "1 job finished and not fetched"),
            ("ran", "fetch"),
            (
                "poll",
                (
                    f"job {CANARY_ID} attempt 1 has no answer from the scheduler,"
                    " and status finds no submit step running that claimed it, so"
                    " whether it runs is unknown"
                ),
            ),
            ("stop", "status"),
        ],
    )
    assert [(j.state, j.attempt, j.submitted, j.unresolved) for j in local.jobs] == [
        ("succeeded", 2, [2], [1]),
        ("succeeded", 1, [1], []),
    ]


@_SLOW
def test_a_run_adopted_for_the_newest_attempt_returns_to_the_attempt_that_started_it(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both sbatch calls of plan job a block, and each submit times out while its
    step lives on. Each call later queues its run, and its step dies before it
    writes the handle marker, so no marker names either run. Status, which saw
    run 2001 of attempt 1 as the one live run of a when attempt 2 was the newest,
    adopts it for attempt 2. The scheduler runs 2002 first, which passes, and
    its `started` marker names 2002 as attempt 2's run, so status no longer takes
    2001 for attempt 2's, lists it in `other_runs`, and polls until it ends, also
    after a fetch and after 2001 starts and its `started` marker names it as
    attempt 1's run. The run then dies with no record, and the report reads a as
    lost and exits 5. It runs in the integration step, because its two submits
    take over 2 s."""
    [a] = _plan_campaign(tmp_path, capsys, monkeypatch, 1, "10")
    calls = tmp_path / "sbatch.calls"
    # Each call blocks until its go file exists, then queues its run and kills
    # its step's process group, itself included, before the step writes the
    # handle marker.
    _stub(
        tmp_path / "bin",
        "sbatch",
        "for a; do case $a in --comment=*) c=${a#--comment=};; esac; done\n"
        f'echo "$c" >>"{calls}"; k=$(($(wc -l <"{calls}"))); n=$((2000 + k))\n'
        f':>"{tmp_path}/blocked.$k"\n'
        f'while [ ! -e "{tmp_path}/go.$k" ]; do sleep 0.05; done\n'
        f'echo "PENDING $c prism-q1" >"{fake}/jobs/$n"\nkill -9 0\n',
    )
    held: list[subprocess.Popen[bytes]] = []
    real_wait = remote_exec._wait

    def blocked() -> bool:
        return len(list(tmp_path.glob("blocked.*"))) > len(held)

    def wait(
        proc: subprocess.Popen[bytes],
        readers: list[threading.Thread],
        deadline: float,
        killing: threading.Event,
    ) -> tuple[int, bool]:
        while proc.poll() is None and not blocked() and time.monotonic() < deadline:
            time.sleep(0.01)
        if blocked():
            # The controller gives up on the step and leaves it running.
            held.append(proc)
            return -9, True
        return real_wait(proc, readers, deadline, killing)

    def release(k: int) -> None:
        (tmp_path / f"go.{k}").touch()
        if len(held) >= k:
            held[k - 1].wait(timeout=60)

    remote = tmp_path / "w" / "campaigns" / "q1" / "jobs" / a / "attempts"

    def polled() -> tuple[Any, ...]:
        doc = _status(capsys)[1]
        job, step = doc["jobs"][1], doc["next"]
        word = (
            "ask_user"
            if step["ask_user"]
            else step["argv"][1 + (step["argv"][1] == "remote")]
        )
        return job["attempt"], job["state"], job["handle"], job["other_runs"], word

    try:
        with monkeypatch.context() as patch:
            patch.setattr(remote_exec, "_wait", wait)
            first = _submit(capsys)[0]
            asked = _status(capsys)[1]["next"]["why"]
            second = _submit(capsys, "--retry", "ambiguous")[0]
        release(1)
        adopted = polled()
        release(2)
        both = polled()
        _passed(tmp_path, a, 2, "2002", "selftest.sleep-2026T02-0")
        waiting = polled()
        assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
        capsys.readouterr()
        fetched = polled()
        line = (fake / "jobs" / "2001").read_text()
        (fake / "jobs" / "2001").write_text(line.replace("PENDING", "RUNNING"))
        (remote / "1" / "started").write_text("2001\n")
        started = polled()
        (remote / "1" / "log").write_text(
            "prism: rank 0 setup start\nsrun: error: node-b: task 0: Terminated\n"
        )
        (remote / "1" / "exit_code").write_text("143\n")
        (fake / "jobs" / "2001").unlink()
        ended = polled()
        assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
        capsys.readouterr()
        done = polled()
    finally:
        release(1)
        release(2)
    reported = cli.main(["report", "--campaign", DIR, "--json"])
    cells = json.loads(capsys.readouterr().out)["survivorship"]
    assert (first, asked, second) == (
        4,
        "1 job ambiguous; retry with --retry ambiguous",
        4,
    )
    assert [adopted, both, waiting, fetched, started, ended, done] == [
        (2, "submitted", "2001", [], "status"),
        (2, "submitted", "2001", ["2002"], "status"),
        (2, "succeeded", None, ["2001"], "status"),
        (2, "succeeded", None, ["2001"], "status"),
        (2, "succeeded", None, ["2001"], "status"),
        (2, "succeeded", None, [], "fetch"),
        (2, "succeeded", None, [], "report"),
    ]
    assert (reported, [(c["job"], c["state"], c["ok"], c["lost"]) for c in cells]) == (
        5,
        [("a", "lost", 1, 1)],
    )


def _taking(
    campaign: Campaign, jobs: list[CampaignJob], path: Path, budget_s: int = 60
) -> dict[str, Any]:
    """Return the `on_line` and `release` of a step that the laptop sends each of
    `jobs` in turn, as submit's `_Release` does, which records to `path`."""
    release = campaign_module._Release(campaign, jobs, path, budget_s, 60)
    return {"on_line": release.line, "release": release.ready}


def _woken_step(job: CampaignJob) -> list[str]:
    """Run the submit step of a step that was sent the next attempt of `job`,
    hung before it claimed that attempt, and wakes up now, on the campaign in the
    cwd, and return its lines."""
    site = load_site("site.yaml")
    campaign = campaign_module.load_campaign(Path(DIR))
    return campaign_module._submit_step(
        site,
        "site.yaml",
        campaign_module.site_access(site)[0],
        campaign,
        load_plan("plan.yaml"),
        "",
        [job],
        preflight=False,
        stage=False,
        **_taking(campaign, [job], Path("woken.json")),
    )


def _upload_text(campaign: Campaign) -> str:
    """Return `campaign` as submit uploads it, without the states."""
    return campaign.model_dump_json(
        by_alias=True,
        exclude={
            "cluster": True,
            "records": True,
            "spend_unknown": True,
            "jobs": {"__all__": campaign_module._POLL_FIELDS},
        },
    )


def _uploaded_attempts(root: Path) -> list[int]:
    """Return each job's attempt in the campaign.json that submit uploaded."""
    text = (root / "w" / "campaigns" / "q1" / "campaign.json").read_text()
    return [j.get("attempt", 0) for j in json.loads(text)["jobs"]]


def _purge(fake: Path, root: Path) -> None:
    """Remove every attempt dir of the campaign on the cluster and empty the
    queue, as a scratch purge after the jobs end does."""
    for dir_ in (root / "w" / "campaigns" / "q1").glob("**/attempts"):
        shutil.rmtree(dir_)
    for job in (fake / "jobs").glob("*"):
        job.unlink()


def _rebuilt(
    capsys: pytest.CaptureFixture[str], name: str
) -> tuple[list[tuple[str, int]], list[str]]:
    """Rebuild the campaign into the new dir `name` with status and return each
    job's state and attempt, and the last three words of `next`."""
    argv = ["remote", "status", "--campaign", f"{name}/q1", "--site", "site.yaml"]
    assert cli.main([*argv, "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    return [(j["state"], j["attempt"]) for j in doc["jobs"]], doc["next"]["argv"][-3:]


def _status(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, Any]:
    code = cli.main(["remote", "status", "--campaign", DIR, *args, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _jobs(root: Path, canary: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        job.model_dump(exclude={"judged"}) | (canary if job.role == "canary" else {})
        for job in _first_campaign(root).jobs
    ]


@pytest.mark.parametrize(
    ("queue", "args", "cluster", "canary", "summary"),
    [
        pytest.param("PENDING", (), None, {}, "1 pending, 2 planned", id="pending"),
        pytest.param(
            "RUNNING",
            ("--wait-s", "25"),
            "c9",
            {"state": "running"},
            "1 running, 2 planned",
            id="running",
        ),
    ],
)
def test_status(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    queue: str,
    args: tuple[str, ...],
    cluster: str | None,
    canary: dict[str, Any],
    summary: str,
) -> None:
    """Status prints the docs/remote.md#status document, echoes `--wait-s` into the next
    status argv, 540 without it, writes campaign.json only when it changed, and
    reads the queue of the effective uid, though USER names another user, with `-M`
    only for a multi-cluster site."""
    _seed_remote(tmp_path, queue)
    monkeypatch.setenv("USER", "alice")
    path = tmp_path / DIR / "campaign.json"
    campaign = Campaign.model_validate_json(path.read_text())
    write_campaign(campaign.model_copy(update={"cluster": cluster}), path)
    before = path.read_bytes()
    code, doc = _status(capsys, *args)
    state = canary.get("state", "submitted")
    assert (code, doc) == (
        0,
        {
            "campaign": "q1",
            "counts": {
                **dict.fromkeys(
                    ("planned", "submitted", "running", "succeeded", "failed"), 0
                ),
                **dict.fromkeys(("lost", "cancelled", "ambiguous"), 0),
                "planned": 2,
                state: 1,
            },
            "changed": bool(canary),
            "next": {
                "argv": ["prism", "remote", "status", "--campaign", str(tmp_path / DIR)]
                + ["--wait-s", args[1] if args else "540", "--json"],
                "ask_user": False,
                "why": "canary in flight",
            },
            "summary": f"0 of 3 jobs done, {summary}.",
            "jobs": _jobs(tmp_path, canary),
        },
    )
    assert (path.read_bytes() == before) is (not canary)
    argv = f"-h -t all -u {os.geteuid()} -n prism-q1" + (" -M c9" if cluster else "")
    assert (fake / "squeue.argv").read_text().splitlines() == [f"{argv} -o %i %T %k"]


@pytest.mark.parametrize(
    "status", [pytest.param("ok", marks=pytest.mark.integration), "failed"]
)
def test_status_keeps_a_record_written_before_a_kill(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    status: Literal["ok", "failed"],
) -> None:
    """A canary killed at its time limit after it wrote an ok record, such as in
    teardown, reads `succeeded` once fetch brings the record and the log tail that
    names it, so `submit --retry failed` right after fetch moves on to the plan
    jobs instead of resubmitting it. A failed record leaves the job `failed`. Its
    `ok` case also submits the plan jobs through the remote scripts under sh against
    the fake cluster and took over 2 s on CI, so it runs with the integration tests."""
    attempt = _seed_remote(tmp_path, queue=None)
    record = _run_of(tmp_path, CANARY_ID, status=status)
    records = tmp_path / "w" / "campaigns" / "q1" / "canary" / "records"
    records.mkdir()
    (records / f"{record.run_id}.json").write_text(record.model_dump_json())
    (attempt / "log").write_text(f"{records}/{record.run_id}.json\nsleep  10 ops\n")
    (attempt / "exit_code").write_text("143\n")
    assert _status(capsys)[1]["jobs"][0]["state"] == "failed"
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    if status == "failed":
        code, doc = _status(capsys)
        canary = doc["jobs"][0]
        tail = canary["log_tail"]
        why = f"1 job failed; log tail at {tail}; retry with --retry failed"
        assert (canary["state"], doc["next"]["why"]) == ("failed", why)
        return
    code, doc = _submit(capsys, "--retry", "failed")
    assert (code, [(j["job_id"], j["attempt"]) for j in doc["submitted"]]) == (
        0,
        [(PLAN_IDS[0], 1), (PLAN_IDS[1], 1)],
    )
    code, doc = _status(capsys)
    canary = doc["jobs"][0]
    assert (code, canary["state"], canary["attempt"], canary["exit_code"]) == (
        0,
        "succeeded",
        1,
        143,
    )
    assert doc["summary"] == (
        "1 of 3 jobs done, 1 exited nonzero after writing its record, 2 pending."
    )


def test_submit_rejudges_a_canary_after_its_target_moves(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Submit judges the fetched canary record against the new site. A campaign
    without `mounts` can resume at a different path, so `--retry failed` retries
    the canary even after status counted its record on the old site."""
    attempt = _seed_remote(tmp_path, queue=None)
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    record = _run_of(tmp_path, CANARY_ID, path=str(scratch))
    records = tmp_path / "w" / "campaigns" / "q1" / "canary" / "records"
    records.mkdir()
    (records / f"{record.run_id}.json").write_text(record.model_dump_json())
    (attempt / "log").write_text(f"{records}/{record.run_id}.json\nsleep  10 ops\n")
    (attempt / "exit_code").write_text("143\n")
    assert _status(capsys)[1]["jobs"][0]["state"] == "failed"
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    code, doc = _status(capsys)
    canary = doc["jobs"][0]
    assert (code, canary["state"], canary["exit_code"]) == (0, "succeeded", 143)

    path = tmp_path / DIR / "campaign.json"
    earlier = json.loads(path.read_text())
    del earlier["mounts"], earlier["cache_drop"]
    path.write_text(json.dumps(earlier))
    other = tmp_path / "other-scratch"
    other.mkdir()
    _write_site(tmp_path, "other-site.yaml", mounts={"scratch": str(other)})

    code, doc = _submit(capsys, "--retry", "failed", site="other-site.yaml")
    assert code == 0, doc
    assert [(j["job_id"], j["role"], j["attempt"]) for j in doc["submitted"]] == [
        (CANARY_ID, "canary", 2)
    ]


@pytest.mark.parametrize("teardown_failed", [False, True], ids=["ok", "failed"])
def test_fetch_during_teardown_takes_the_final_record(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    teardown_failed: bool,
) -> None:
    """A fetch while the canary is in teardown copies its record with `teardown`
    `pending`. Once the job exits, the next fetch replaces that copy with the
    final record, so a teardown failure reaches the laptop and the job reads
    `failed` with exit 4 instead of `succeeded` by row 2."""
    attempt = _seed_remote(tmp_path, queue=None)
    phase = make_phase([(0, 10**9, 0, 10)], name="sleep")
    pending = make_record(phase, job_id=CANARY_ID).model_copy(
        update={"teardown": "pending"}
    )
    cluster = tmp_path / "w" / "campaigns" / "q1" / "canary" / "records"
    cluster.mkdir()
    cluster_record = cluster / f"{pending.run_id}.json"
    cluster_record.write_text(pending.model_dump_json(indent=2))
    (attempt / "log").write_text(f"{cluster_record}\n")
    fetch = ["remote", "fetch", "--campaign", DIR, "--json"]
    assert cli.main(fetch) == 0
    local = tmp_path / DIR / "canary" / "records" / cluster_record.name
    assert local.read_bytes() == cluster_record.read_bytes()

    error = ErrorInfo(kind=ErrorKind.IO_ERROR, message="teardown failed", rank=0)
    final = pending.model_copy(
        update={"teardown": "failed" if teardown_failed else "done"}
        | ({"status": "failed", "error": error} if teardown_failed else {})
    )
    cluster_record.write_text(final.model_dump_json(indent=2))
    (attempt / "exit_code").write_text("4\n" if teardown_failed else "0\n")
    assert cli.main(fetch) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["fetched"] == 1
    assert local.read_bytes() == cluster_record.read_bytes()
    canary = _status(capsys)[1]["jobs"][0]
    assert (canary["state"], canary["exit_code"]) == (
        ("failed", 4) if teardown_failed else ("succeeded", 0)
    )


def test_record_from_earlier_build(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record written before PRISM recorded `teardown`, here a canary with only
    the earlier build's fields, reads `teardown` null. Fetch copies it once and never
    again, and a nonzero exit after it still turns the job `succeeded` by row 2, in
    status and in the campaigns list."""
    attempt = _seed_remote(tmp_path, queue=None)
    fields = [
        "cache",
        "client_idle",
        "data_pattern",
        "durability",
        "error",
        "finished_at",
        "io_mode",
        "job_id",
        "neighbor",
        "neighbor_version",
        "params",
        "phases",
        "ranks",
        "run_id",
        "scenario",
        "scenario_version",
        "schema_version",
        "semantics",
        "started_at",
        "status",
        "target",
        "target_list",
        "targets",
        "timing",
        "tool",
    ]
    work = json.loads(_run_of(tmp_path, CANARY_ID).model_dump_json())
    doc = {key: work[key] for key in fields}
    assert "teardown" not in doc
    cluster = tmp_path / "w" / "campaigns" / "q1" / "canary" / "records"
    cluster.mkdir()
    cluster_record = cluster / f"{doc['run_id']}.json"
    cluster_record.write_text(json.dumps(doc, indent=2))
    (attempt / "log").write_text(f"{cluster_record}\nsleep  10 ops\n")
    (attempt / "exit_code").write_text("143\n")
    fetch = ["remote", "fetch", "--campaign", DIR, "--json"]
    assert cli.main(fetch) == 0
    assert cli.main(fetch) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [json.loads(line)["fetched"] for line in lines] == [1, 0]
    local = tmp_path / DIR / "canary" / "records" / cluster_record.name
    assert RunRecord.model_validate_json(local.read_bytes()).teardown is None
    canary = _status(capsys)[1]["jobs"][0]
    assert (canary["state"], canary["exit_code"]) == ("succeeded", 143)
    assert cli.main(["remote", "campaigns", "--site", "site.yaml", "--json"]) == 0
    counts = json.loads(capsys.readouterr().out)["campaigns"][0]["counts"]
    assert (counts["succeeded"], counts["failed"]) == (1, 0)


def test_status_reads_a_judged_record_again_only_once_its_file_changes(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Status reads a record once per attempt to apply row 2 of
    docs/remote.md#states after a nonzero exit. It reads the record again after
    fetch replaces it, a same-size local replacement changes its mtime, or an
    in-place rewrite changes its size with its mtime restored. The rewrite
    leaves the job succeeded. After the record is removed, status opens no
    record and reads the job as failed."""
    attempt = _seed_remote(tmp_path, queue=None)
    pending = _run_of(tmp_path, CANARY_ID).model_copy(update={"teardown": "pending"})
    cluster = tmp_path / "w" / "campaigns" / "q1" / "canary" / "records"
    cluster.mkdir()
    cluster_record = cluster / f"{pending.run_id}.json"
    cluster_record.write_text(pending.model_dump_json(indent=2))
    (attempt / "log").write_text(f"{cluster_record}\nsleep  10 ops\n")
    (attempt / "exit_code").write_text("143\n")
    fetch = ["remote", "fetch", "--campaign", DIR, "--json"]
    assert cli.main(fetch) == 0
    capsys.readouterr()

    local = tmp_path / DIR / "canary" / "records" / cluster_record.name
    local_path = str(local)
    opens = 0
    depth = 0

    def count_open(original: Callable[..., Any], path_arg: str) -> Callable[..., Any]:
        def opening(*args: Any, **kwargs: Any) -> Any:
            nonlocal depth, opens
            path = args[0] if args else kwargs.get(path_arg)
            if (
                depth == 0
                and isinstance(path, (str, bytes, os.PathLike))
                and os.path.abspath(os.fsdecode(path)) == local_path
            ):
                opens += 1
            depth += 1
            try:
                return original(*args, **kwargs)
            finally:
                depth -= 1

        return opening

    monkeypatch.setattr(builtins, "open", count_open(builtins.open, "file"))
    monkeypatch.setattr(io, "open", count_open(io.open, "file"))
    monkeypatch.setattr(os, "open", count_open(os.open, "path"))
    monkeypatch.setattr(Path, "open", count_open(Path.open, "self"))

    def state_and_opens() -> tuple[str, int]:
        before = opens
        code, doc = _status(capsys)
        canary = doc["jobs"][0]
        assert (code, canary["exit_code"]) == (0, 143)
        return canary["state"], opens - before

    polls = [state_and_opens(), state_and_opens()]

    final = pending.model_copy(update={"teardown": "done", "job_id": PLAN_IDS[0]})
    cluster_record.write_text(final.model_dump_json(indent=2))
    assert cli.main(fetch) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["fetched"] == 1
    polls.extend([state_and_opens(), state_and_opens()])

    previous = local.stat()
    replacement = local.with_suffix(".tmp")
    restored = final.model_copy(update={"job_id": CANARY_ID})
    replacement.write_text(restored.model_dump_json(indent=2))
    assert replacement.stat().st_size == previous.st_size
    os.utime(
        replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000_000)
    )
    os.replace(replacement, local)
    polls.append(state_and_opens())

    previous = local.stat()
    local.write_text(restored.model_dump_json())
    os.utime(local, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    changed = local.stat()
    assert changed.st_size != previous.st_size
    assert changed.st_mtime_ns == previous.st_mtime_ns
    polls.append(state_and_opens())

    local.unlink()
    polls.append(state_and_opens())

    assert polls == [
        ("succeeded", 1),
        ("succeeded", 0),
        ("failed", 1),
        ("failed", 0),
        ("succeeded", 1),
        ("succeeded", 1),
        ("failed", 0),
    ]


def _seed_ok_canary_record(tmp_path: Path) -> tuple[Path, RunRecord]:
    """Seed a canary that exited 143 after writing an ok record with teardown
    pending. Return its record path on the cluster and the record."""
    attempt = _seed_remote(tmp_path, queue=None)
    record = _run_of(tmp_path, CANARY_ID).model_copy(update={"teardown": "pending"})
    records = tmp_path / "w" / "campaigns" / "q1" / "canary" / "records"
    records.mkdir()
    path = records / f"{record.run_id}.json"
    path.write_text(record.model_dump_json(indent=2))
    (attempt / "log").write_text(f"{path}\nsleep  10 ops\n")
    (attempt / "exit_code").write_text("143\n")
    return path, record


def _fetch_ok_canary_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> tuple[Path, RunRecord]:
    """Seed and fetch the ok canary record before any status poll."""
    cluster, record = _seed_ok_canary_record(tmp_path)
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    return tmp_path / DIR / "canary" / "records" / cluster.name, record


def _canary_state(capsys: pytest.CaptureFixture[str]) -> str:
    """Run status and return the seeded canary's state."""
    code, doc = _status(capsys)
    assert code == 0, doc
    return str(doc["jobs"][0]["state"])


def _record_reads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Collect reads of records judged for row 2, outside fetch's record listing."""
    reads: list[Path] = []

    def reading(path: Path) -> RunRecord:
        reads.append(path)
        return read_record(path)

    monkeypatch.setattr(campaign_module, "read_record", reading)
    return reads


def test_status_rejudges_a_record_after_the_site_copy_moves_its_target(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Status reads the canary as failed after the site copy moves its target
    and as succeeded after the original target is restored."""
    _fetch_ok_canary_record(tmp_path, capsys)
    first = [_canary_state(capsys), _canary_state(capsys)]
    moved = tmp_path / "moved"
    moved.mkdir()
    copy = tmp_path / DIR / "site.yaml"
    text = copy.read_text()
    old = str(tmp_path / "scratch")
    assert old in text
    copy.write_text(text.replace(old, str(moved)))
    after = [_canary_state(capsys), _canary_state(capsys)]
    copy.write_text(text)
    back = [_canary_state(capsys), _canary_state(capsys)]
    assert (first, after, back) == (
        ["succeeded", "succeeded"],
        ["failed", "failed"],
        ["succeeded", "succeeded"],
    )


@pytest.mark.parametrize("how", ["replace", "in-place"])
def test_status_rejudges_a_record_rewritten_with_the_same_size_and_mtime(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], how: str
) -> None:
    """Status rejects a rewrite with another job's record even when a replace
    or an in-place write keeps the same size and mtime."""
    local, record = _fetch_ok_canary_record(tmp_path, capsys)
    first = [_canary_state(capsys), _canary_state(capsys)]
    previous = local.stat()
    other = record.model_copy(update={"job_id": PLAN_IDS[0]})
    text = other.model_dump_json(indent=2)
    assert len(text.encode()) == previous.st_size
    times = previous.st_atime_ns, previous.st_mtime_ns
    if how == "replace":
        replacement = local.with_suffix(".tmp")
        replacement.write_text(text)
        os.utime(replacement, ns=times)
        os.replace(replacement, local)
    else:
        with local.open("r+") as stream:
            stream.write(text)
        os.utime(local, ns=times)
    now = local.stat()
    assert (now.st_size, now.st_mtime_ns) == (previous.st_size, previous.st_mtime_ns)
    assert (first, _canary_state(capsys)) == (["succeeded", "succeeded"], "failed")


@pytest.mark.parametrize("field", ["inode", "device"])
def test_status_rejudges_a_record_when_its_inode_or_device_changes(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    field: Literal["inode", "device"],
) -> None:
    """Fetch's `_replace` always writes a new inode, so status can tell the
    replaced copy apart even within one clock tick. A change of device alone
    also makes status read a record again."""
    local, record = _fetch_ok_canary_record(tmp_path, capsys)
    previous = os.stat(local)
    anchor = previous.st_ctime_ns
    tick = 1_000_000_000_000
    real_stat = Path.stat
    device_offset = 0

    def round_down(ns: int) -> int:
        return anchor + (ns - anchor) // tick * tick

    def coarse(path: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        info = real_stat(path, *args, **kwargs)
        if path != local:
            return info
        names = (
            "st_atime",
            "st_mtime",
            "st_ctime",
            "st_atime_ns",
            "st_blksize",
            "st_blocks",
            "st_rdev",
        )
        extra = {name: getattr(info, name) for name in names}
        extra["st_mtime_ns"] = round_down(info.st_mtime_ns)
        extra["st_ctime_ns"] = round_down(info.st_ctime_ns)
        return os.stat_result(
            (info.st_mode, info.st_ino, info.st_dev + device_offset, *info[3:]), extra
        )

    monkeypatch.setattr(Path, "stat", coarse)
    judged = local.stat()
    assert _canary_state(capsys) == "succeeded"
    reads = _record_reads(monkeypatch)
    if field == "inode":
        replacement = local.with_suffix(".tmp")
        other = record.model_copy(update={"job_id": PLAN_IDS[0]})
        replacement.write_text(other.model_dump_json(indent=2))
        os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        os.replace(replacement, local)
        assert anchor <= os.stat(local).st_ctime_ns < anchor + tick
    else:
        device_offset = 1
    current = local.stat()
    assert (current.st_size, current.st_mtime_ns, current.st_ctime_ns) == (
        judged.st_size,
        judged.st_mtime_ns,
        judged.st_ctime_ns,
    )
    assert current.st_dev == judged.st_dev + device_offset
    assert (current.st_ino != judged.st_ino) == (field == "inode")
    assert (_canary_state(capsys), reads) == (
        "failed" if field == "inode" else "succeeded",
        [local],
    )


@pytest.mark.parametrize("when", ["between", "after"])
def test_status_rejudges_a_record_replaced_during_judgment(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    when: str,
) -> None:
    """The next status reads the replacement once if it arrived between the
    stat and the read or just after the read during the first status."""
    local, record = _fetch_ok_canary_record(tmp_path, capsys)
    replacement = local.with_suffix(".tmp")
    other = record.model_copy(update={"job_id": PLAN_IDS[0]})
    replacement.write_text(other.model_dump_json(indent=2))
    reads: list[Path] = []

    def reading(path: Path) -> RunRecord:
        reads.append(path)
        if reads == [local] and when == "between":
            os.replace(replacement, local)
        result = read_record(path)
        if reads == [local] and when == "after":
            os.replace(replacement, local)
        return result

    monkeypatch.setattr(campaign_module, "read_record", reading)
    first = _canary_state(capsys)
    assert reads == [local]
    assert (first, _canary_state(capsys)) == (
        "failed" if when == "between" else "succeeded",
        "failed",
    )
    assert reads == [local, local]


def test_fetch_keeps_a_verdict_for_later_status_and_fetch(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fetch judges the canary record once. Status and another fetch reuse its
    verdict without calling the record reader that judges row 2."""
    cluster, _ = _seed_ok_canary_record(tmp_path)
    local = tmp_path / DIR / "canary" / "records" / cluster.name
    reads = _record_reads(monkeypatch)
    assert (_canary_state(capsys), reads) == ("failed", [])
    fetch = ["remote", "fetch", "--campaign", DIR, "--json"]
    assert cli.main(fetch) == 0
    capsys.readouterr()
    assert reads == [local]
    assert (_canary_state(capsys), reads) == ("succeeded", [local])
    assert cli.main(fetch) == 0
    capsys.readouterr()
    assert reads == [local]
    assert (_canary_state(capsys), reads) == ("succeeded", [local])


def test_status_reads_named_records_in_order_until_one_is_ok(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Status reads the records in the order the tail names them through the
    first ok record of the canary. The next status reuses both verdicts."""
    local, record = _fetch_ok_canary_record(tmp_path, capsys)
    first, last = (local.with_suffix(f".{word}.json") for word in ("first", "last"))
    for path, job_id in zip((first, last), PLAN_IDS):
        other = record.model_copy(update={"run_id": path.stem, "job_id": job_id})
        path.write_text(other.model_dump_json(indent=2))
    tail = (
        tmp_path / DIR / "canary" / "jobs" / CANARY_ID / "attempts" / "1" / "log.tail"
    )
    tail.write_text(f"ranks_started 0\n{first}\n{local}\n{last}\n")
    reads = _record_reads(monkeypatch)
    assert (_canary_state(capsys), reads) == ("succeeded", [first, local])
    assert (_canary_state(capsys), reads) == ("succeeded", [first, local])


def test_status_treats_a_record_symlink_loop_as_missing(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A symlink loop named by the fetched log tail counts as no record, as
    with `Path.is_file`. Status returns the canary as failed after exit 143."""
    local, _ = _fetch_ok_canary_record(tmp_path, capsys)
    local.unlink()
    local.symlink_to(local.name)
    with pytest.raises(OSError) as caught:
        local.stat()
    assert caught.value.errno == errno.ELOOP

    code, doc = _status(capsys)
    assert code == 0, doc
    canary = doc["jobs"][0]
    assert (canary["state"], canary["exit_code"]) == ("failed", 143)


@pytest.mark.parametrize("fault", ["eio", "directory"])
def test_status_checks_the_stat_of_a_named_record(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: Literal["eio", "directory"],
) -> None:
    """Status reports an EIO at the named record's path. A directory at that
    path counts as no record, as with `Path.is_file`."""
    local, _ = _fetch_ok_canary_record(tmp_path, capsys)
    if fault == "eio":
        real_stat = Path.stat

        def failing(path: Path, *args: Any, **kwargs: Any) -> os.stat_result:
            if path == local:
                raise OSError(errno.EIO, "Input/output error", str(path))
            return real_stat(path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", failing)
        code, doc = _status(capsys)
        assert code == 4, doc
        error = doc["error"]
        assert (error["kind"], error["details"]) == (
            "io_error",
            [{"errno": "EIO", "path": str(local)}],
        )
    else:
        local.unlink()
        local.mkdir()
        assert _canary_state(capsys) == "failed"


def test_status_started_unset(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `started` marker of `unset`, which the launch preamble writes when no
    scheduler set a handle, names no run, so a job with no other handle reads
    ambiguous by row 10, not running under the handle `unset`."""
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "handle").unlink()
    (attempt / "started").write_text("unset\n")
    path = tmp_path / DIR / "campaign.json"
    campaign = Campaign.model_validate_json(path.read_text())
    canary = campaign.jobs[0].model_copy(update={"state": "ambiguous", "handle": None})
    write_campaign(
        campaign.model_copy(update={"jobs": [canary, *campaign.jobs[1:]]}), path
    )
    code, doc = _status(capsys)
    assert (code, doc["jobs"][0]["state"], doc["jobs"][0]["handle"]) == (
        0,
        "ambiguous",
        None,
    )


@pytest.mark.parametrize(
    ("kind", "state"),
    [("handle", "submitted"), ("started", "running")],
    ids=["handle", "started"],
)
def test_status_treats_a_non_utf8_marker_as_absent(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    state: str,
) -> None:
    """A poll writes the same campaign.json for a handle or started marker that
    is not UTF-8 as for no such marker."""
    bin_dir = tmp_path / "bin"
    _stub(bin_dir, "date", "echo 1700000000\n")
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "handle").unlink()
    marker = attempt / kind
    path = tmp_path / DIR / "campaign.json"
    before = path.read_bytes()

    marker.write_bytes(b"1002\n")
    assert _status(capsys)[0] == 0
    job = json.loads(path.read_text())["jobs"][0]
    assert (job["state"], job["attempt"], job["handle"], job["submitted"]) == (
        state,
        1,
        "1002",
        [1],
    )

    path.write_bytes(before)
    marker.unlink()
    assert _status(capsys)[0] == 0
    absent = json.loads(path.read_text())
    job = absent["jobs"][0]
    assert (
        job["state"],
        job["attempt"],
        job["handle"],
        job["submitted"],
        job["absent_since"],
    ) == ("submitted", 1, "1001", [1], 1700000000)

    marker.write_bytes(b"10\xe901\n")
    path.write_bytes(before)
    assert _status(capsys)[0] == 0
    saved = json.loads(path.read_text())
    assert saved == absent
    assert "\ufffd" not in json.dumps(saved, ensure_ascii=False)


def test_status_counts_a_cancel_marker_that_is_not_utf8(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty `cancel` marker and one whose value is not UTF-8 cancel the job
    when the queue no longer lists its run."""
    attempt = _seed_remote(tmp_path, queue=None)
    marker = attempt / "cancel"
    path = tmp_path / DIR / "campaign.json"
    before = path.read_bytes()

    marker.write_bytes(b"")
    code, doc = _status(capsys)
    assert code == 0, doc
    assert doc["jobs"][0]["state"] == "cancelled"
    cancelled = path.read_bytes()
    assert json.loads(cancelled)["jobs"][0]["state"] == "cancelled"

    path.write_bytes(before)
    marker.write_bytes(b"\xe9\n")
    code, doc = _status(capsys)
    assert code == 0, doc
    assert doc["jobs"][0]["state"] == "cancelled"
    assert path.read_bytes() == cancelled


@pytest.mark.parametrize("command", ["status", "campaigns"])
@pytest.mark.parametrize(
    "name",
    [
        pytest.param(b"2", id="healthy"),
        pytest.param(
            b"2\xe9",
            id="not-utf8",
            marks=pytest.mark.skipif(
                sys.platform != "linux",
                reason="the attempt dir name is not UTF-8, which only some filesystems allow",
            ),
        ),
    ],
)
def test_unsearchable_attempt_dir_is_an_io_error(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    name: bytes,
) -> None:
    """An attempt dir the login node cannot enter gives `io_error` at
    `remote.<command>` and leaves campaign.json unchanged. The error names the
    path, with U+FFFD for bytes that are not UTF-8."""
    if os.geteuid() == 0:
        pytest.skip("root reads and enters every path")
    attempt = _seed_remote(tmp_path, queue=None)
    target = os.path.join(os.fsencode(attempt.parent), name)
    os.mkdir(target)
    local = tmp_path / DIR / "campaign.json"
    before = local.read_bytes()
    argv = {
        "status": ["remote", "status", "--campaign", DIR, "--json"],
        "campaigns": ["remote", "campaigns", "--site", "site.yaml", "--json"],
    }[command]
    os.chmod(target, 0o600)
    try:
        code = cli.main(argv)
    finally:
        os.chmod(target, 0o755)
    path = f"{os.fsdecode(attempt.parent)}/{name.decode(errors='replace')}"
    assert (code, json.loads(capsys.readouterr().out)) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": f"the remote step {command} failed",
                "rank": None,
                "details": [{"loc": f"remote.{command}", "msg": f"cannot read {path}"}],
            }
        },
    )
    assert local.read_bytes() == before


@pytest.mark.parametrize(
    "handle",
    [
        pytest.param(b"1002", id="healthy"),
        pytest.param(
            b"10\xe902",
            id="not-utf8",
            marks=pytest.mark.skipif(
                sys.platform != "linux",
                reason="the queued run's handle is a file name that is not UTF-8, "
                "which only some filesystems allow",
            ),
        ),
    ],
)
def test_status_refuses_a_queue_line_that_is_not_utf8(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], handle: bytes
) -> None:
    """Status adopts the one tagged run when no handle is known. A queue line
    that is not UTF-8 fails the poll and leaves campaign.json unchanged."""
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "handle").unlink()
    path = tmp_path / DIR / "campaign.json"
    campaign = load_campaign(path.parent)
    canary = campaign.jobs[0].model_copy(update={"handle": None})
    write_campaign(
        campaign.model_copy(update={"jobs": [canary, *campaign.jobs[1:]]}), path
    )
    jobs = fake / "jobs"
    jobs.mkdir()
    with open(os.path.join(os.fsencode(jobs), handle), "wb") as entry:
        entry.write(f"PENDING prism:{CANARY_ID} prism-q1\n".encode())
    before = path.read_bytes()

    code, doc = _status(capsys)
    if handle == b"1002":
        assert code == 0, doc
        for job in (doc["jobs"][0], json.loads(path.read_bytes())["jobs"][0]):
            assert (job["state"], job["handle"]) == ("submitted", "1002")
    else:
        assert (code, doc) == (
            4,
            {
                "error": {
                    "kind": "io_error",
                    "message": "the remote step status failed",
                    "rank": None,
                    "details": [
                        {
                            "loc": "remote.status",
                            "msg": "the queue listed a line that is not UTF-8: "
                            f"b'10\\xe902 PENDING prism:{CANARY_ID}'",
                        }
                    ],
                }
            },
        )
        assert path.read_bytes() == before


@pytest.mark.parametrize("step", ["status", "campaigns"])
@pytest.mark.parametrize("output", ["Thu", ""], ids=["word", "empty"])
def test_a_now_line_that_holds_no_time_fails_the_step(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    output: str,
) -> None:
    """A stub date prints a word or nothing for `+%s`. Both steps exit 4 with
    `io_error` naming the bad now line, and status leaves campaign.json unchanged."""
    date = shutil.which("date")
    assert date is not None
    bin_dir = tmp_path / "bin"
    _stub(
        bin_dir,
        "date",
        'if [ "$#" -eq 1 ] && [ "$1" = +%s ]; then\n'
        f"  printf '%s' {shlex.quote(output)}\n"
        "else\n"
        f'  exec {shlex.quote(date)} "$@"\n'
        "fi\n",
    )
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    if step == "status":
        _seed_remote(tmp_path)
        path = tmp_path / DIR / "campaign.json"
        before = path.read_bytes()
        code, doc = _status(capsys)
        assert path.read_bytes() == before
    else:
        _seed_remote(tmp_path, queue=None)
        code = cli.main(["remote", "campaigns", "--site", "site.yaml", "--json"])
        doc = json.loads(capsys.readouterr().out)
    assert (code, doc) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": f"the remote step {step} failed",
                "rank": None,
                "details": [
                    {
                        "loc": f"remote.{step}",
                        "msg": f"the now line holds no number: now {output}",
                    }
                ],
            }
        },
    )


@pytest.mark.parametrize(
    ("lines", "i", "word", "step", "expected"),
    [
        ([b"now 12"], 0, "now", "status", 12),
        ([b"unread x", b"skipped 3"], 1, "skipped", "fetch", 3),
        ([], 0, "now", "status", None),
        ([b"now 1x"], 0, "now", "status", None),
        ([b"now"], 0, "now", "status", None),
        ([b"now \xd9\xa1"], 0, "now", "status", None),
        ([b"then 12"], 0, "now", "campaigns", None),
    ],
)
def test_int_line(
    lines: list[bytes], i: int, word: str, step: str, expected: int | None
) -> None:
    """Plant good, missing, and damaged number lines. Read the ASCII digits or
    report `io_error` at the named step with the reason."""
    if expected is not None:
        assert int_line(lines, i, word, step) == expected
        return
    msg = (
        f"the now line holds no number: {lines[i].decode(errors='replace')}"
        if lines
        else "the step printed no now line"
    )
    with pytest.raises(ScenarioError) as exc:
        int_line(lines, i, word, step)
    assert exc.value.kind == ErrorKind.IO_ERROR
    assert exc.value.message == f"the remote step {step} failed"
    assert exc.value.details == [{"loc": f"remote.{step}", "msg": msg}]


def test_status_prints_a_queue_line_that_is_not_utf8_escaped(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without `--json`, status prints a queue line that is not UTF-8 on stderr as a
    bytes literal, so a terminal control sequence in the line reaches the terminal
    escaped."""
    _seed_remote(tmp_path, queue=None)
    jobs = fake / "jobs"
    jobs.mkdir()
    tag = f"prism:{CANARY_ID}".encode() + b"\x1b]0;x\x07\xe9"
    (jobs / "1001").write_bytes(b"RUNNING " + tag + b" prism-q1\n")

    assert cli.main(["remote", "status", "--campaign", DIR]) == 4
    assert capsys.readouterr().err == (
        "remote.status: the queue listed a line that is not UTF-8: "
        f"b'1001 RUNNING prism:{CANARY_ID}\\x1b]0;x\\x07\\xe9'\n"
        "prism: error: the remote step status failed\n"
    )


@pytest.mark.parametrize(
    "handle",
    [
        pytest.param(b"1002", id="healthy"),
        pytest.param(
            b"10\xe902",
            id="not-utf8",
            marks=pytest.mark.skipif(
                sys.platform != "linux",
                reason="the queued run's handle is a file name that is not UTF-8, "
                "which only some filesystems allow",
            ),
        ),
    ],
)
def test_cancel_refuses_a_queue_line_that_is_not_utf8(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], handle: bytes
) -> None:
    """Cancel cancels both tagged runs when the queue is valid UTF-8. If a queue
    line is not UTF-8, status and cancel report the same error and cancel neither
    run."""
    _seed_remote(tmp_path, queue="RUNNING")
    jobs = fake / "jobs"
    with open(os.path.join(os.fsencode(jobs), handle), "wb") as entry:
        entry.write(f"PENDING prism:{CANARY_ID} prism-q1\n".encode())
    path = tmp_path / DIR / "campaign.json"
    before = path.read_bytes()
    argv = ["remote", "cancel", "--campaign", DIR, "--json"]

    code, doc = _status(capsys)
    if handle == b"1002":
        assert code == 0, doc
        assert doc["jobs"][0]["other_runs"] == ["1002"]
        assert cli.main(argv) == 0
        cancelled = json.loads(capsys.readouterr().out)["cancelled"]
        assert [run["handle"] for run in cancelled] == ["1001", "1002"]
        assert os.listdir(jobs) == []
    else:
        error = {
            "error": {
                "kind": "io_error",
                "message": "the remote step status failed",
                "rank": None,
                "details": [
                    {
                        "loc": "remote.status",
                        "msg": "the queue listed a line that is not UTF-8: "
                        f"b'10\\xe902 PENDING prism:{CANARY_ID}'",
                    }
                ],
            }
        }
        assert (code, doc) == (4, error)
        assert path.read_bytes() == before
        assert (cli.main(argv), json.loads(capsys.readouterr().out)) == (4, error)
        assert path.read_bytes() == before
        assert not (fake / "scancel.argv").exists()
        assert sorted(os.listdir(os.fsencode(jobs))) == [b"1001", b"10\xe902"]


@pytest.mark.parametrize(
    "suffix", [pytest.param(b"", id="healthy"), pytest.param(b"\xe9", id="not-utf8")]
)
def test_a_queue_nonce_that_is_not_utf8_never_reads_lost(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    suffix: bytes,
) -> None:
    """Two polls 61 seconds apart read a run with the campaign's nonce as running.
    A nonce that is not UTF-8 fails both polls and leaves campaign.json, its
    `absent_since` included, unchanged."""
    _seed_remote(tmp_path, queue=None)
    jobs = fake / "jobs"
    jobs.mkdir()
    tag = f"prism:{CANARY_ID}:{NONCE}"
    with open(os.path.join(os.fsencode(jobs), b"1001"), "wb") as entry:
        entry.write(f"RUNNING {tag}".encode() + suffix + b" prism-q1\n")
    path = tmp_path / DIR / "campaign.json"
    before = path.read_bytes()
    bin_dir = tmp_path / "bin"
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)

    for now in (1700000000, 1700000061):
        _stub(bin_dir, "date", f"echo {now}\n")
        code, doc = _status(capsys)
        if suffix == b"":
            assert code == 0, doc
            assert doc["jobs"][0]["state"] == "running"
        else:
            assert (code, doc) == (
                4,
                {
                    "error": {
                        "kind": "io_error",
                        "message": "the remote step status failed",
                        "rank": None,
                        "details": [
                            {
                                "loc": "remote.status",
                                "msg": "the queue listed a line that is not UTF-8: "
                                f"b'1001 RUNNING {tag}\\xe9'",
                            }
                        ],
                    }
                },
            )
            assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        pytest.param(b"RUNNING", "running", id="healthy"),
        pytest.param(b"WEIRD", "ambiguous", id="unknown"),
        pytest.param(b"RUNN\xe9NG", None, id="not-utf8"),
    ],
)
def test_a_queue_state_that_is_not_utf8_fails_the_poll(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    state: bytes,
    expected: str | None,
) -> None:
    """Status reads the job of a run in an unknown scheduler state as ambiguous.
    A state that is not UTF-8 fails the poll and leaves campaign.json unchanged."""
    _seed_remote(tmp_path, queue=None)
    jobs = fake / "jobs"
    jobs.mkdir()
    with open(os.path.join(os.fsencode(jobs), b"1001"), "wb") as entry:
        entry.write(state + f" prism:{CANARY_ID} prism-q1\n".encode())
    path = tmp_path / DIR / "campaign.json"
    before = path.read_bytes()

    code, doc = _status(capsys)
    if expected is not None:
        assert code == 0, doc
        assert doc["jobs"][0]["state"] == expected
    else:
        assert (code, doc) == (
            4,
            {
                "error": {
                    "kind": "io_error",
                    "message": "the remote step status failed",
                    "rank": None,
                    "details": [
                        {
                            "loc": "remote.status",
                            "msg": "the queue listed a line that is not UTF-8: "
                            f"b'1001 RUNN\\xe9NG prism:{CANARY_ID}'",
                        }
                    ],
                }
            },
        )
        assert path.read_bytes() == before


def test_status_treats_a_non_utf8_tail_stamp_as_stale(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A log.tail.stamp that is not UTF-8 leaves a fetched tail stale."""
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "exit_code").write_text("1\n")
    (attempt / "log").write_text("hello\n")
    path = tmp_path / DIR / "campaign.json"
    campaign = load_campaign(path.parent)
    failed = campaign.jobs[0].model_copy(update={"state": "failed", "exit_code": 1})
    write_campaign(
        campaign.model_copy(update={"jobs": [failed, *campaign.jobs[1:]]}), path
    )
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["fetched"] == 0
    tail = (
        tmp_path / DIR / "canary" / "jobs" / CANARY_ID / "attempts" / "1" / "log.tail"
    )
    assert tail.read_text() == "ranks_started 0\nhello\n"

    code, doc = _status(capsys)
    job = doc["jobs"][0]
    assert (code, job["state"], job["log_tail"], job["incomplete"]) == (
        0,
        "failed",
        str(tail),
        None,
    )
    stamp = attempt / "log.tail.stamp"
    stamp.write_bytes(stamp.read_bytes().rstrip(b"\n") + b"\xe9\n")
    code, doc = _status(capsys)
    assert (code, doc["jobs"][0]["incomplete"]) == (0, "stale_tail")


def test_status_reads_a_long_tail_line_within_its_timeout(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Status reads the tail of a failed canary whose line after the count
    line is 512 KiB, as when its log names no record, within a 10 s access
    timeout, and finds the fetched tail current."""
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "exit_code").write_text("1\n")
    (attempt / "log").write_bytes(b"x" * 524288 + b"\n")
    path = tmp_path / DIR / "campaign.json"
    campaign = load_campaign(path.parent)
    failed = campaign.jobs[0].model_copy(update={"state": "failed", "exit_code": 1})
    write_campaign(
        campaign.model_copy(update={"jobs": [failed, *campaign.jobs[1:]]}), path
    )
    site_path = path.with_name("site.yaml")
    site = yaml.safe_load(site_path.read_text())
    site["access"]["timeout_s"] = 10
    site_path.write_text(yaml.safe_dump(site))

    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["fetched"] == 0
    tail = (
        tmp_path / DIR / "canary" / "jobs" / CANARY_ID / "attempts" / "1" / "log.tail"
    )
    assert tail.read_bytes() == b"ranks_started 0\n" + b"x" * 524288 + b"\n"

    code, doc = _status(capsys)
    assert code == 0, doc
    job = doc["jobs"][0]
    assert (job["state"], job["log_tail"], job["incomplete"]) == (
        "failed",
        str(tail),
        None,
    )


@pytest.mark.parametrize(
    ("size", "named"),
    [
        pytest.param(4096, "result.json", id="at-bound"),
        pytest.param(4097, "-", id="over-bound"),
    ],
)
def test_status_takes_a_record_name_only_from_a_tail_line_of_at_most_4096_bytes(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    step_lines: dict[str, list[bytes]],
    size: int,
    named: str,
) -> None:
    """Status takes the record name from a cluster tail line of 4096 bytes and
    none from a line of 4097 bytes."""
    attempt = _seed_remote(tmp_path, queue=None)
    records = attempt.parents[3] / "records"
    records.mkdir()
    (records / "result.json").touch()
    (attempt / "exit_code").write_text("1\n")
    suffix = b"/records/result.json"
    record_line = b"/" + b"p" * (size - 1 - len(suffix)) + suffix
    (attempt / "log.tail").write_bytes(b"ranks_started 0\n" + record_line + b"\n")

    code, doc = _status(capsys)
    assert code == 0, doc
    assert [line for line in step_lines["status"] if line.startswith(b"stale ")] == [
        f"stale {CANARY_ID} 1 {named}".encode()
    ]


class _Clock:
    """Stands in for `time` in `campaign.py`: `sleep` records each delay and moves
    `monotonic` on, and runs `on_sleep` with the number of sleeps so far."""

    def __init__(self, on_sleep: Any) -> None:
        self.now = 0.0
        self.delays: list[float] = []
        self.on_sleep = on_sleep

    def monotonic(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.delays.append(delay)
        self.now += delay
        self.on_sleep(len(self.delays))


@pytest.mark.parametrize(
    ("wait", "poll_s", "finish_at", "delays", "ends", "echo"),
    [
        pytest.param("600", 0, 0, [2, 4, 8, 16, *[30] * 17], 540, "540", id="capped"),
        pytest.param("25", 0, 0, [2, 4, 8, 11], 25, "25", id="deadline"),
        pytest.param("540", 0, 2, [2, 4], 6, "540", id="change"),
        pytest.param("540", 0, -1, [], 0, "540", id="idle"),
        pytest.param("1", 1, 0, [], 1, "1", id="slow poll, short wait"),
        pytest.param("3", 1, 0, [1], 3, "3", id="slow poll"),
        pytest.param("25", 3, 0, [2, 4, 7], 25, "25", id="slow poll, deadline"),
    ],
)
def test_status_wait(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    wait: str,
    poll_s: int,
    finish_at: int,
    delays: list[int],
    ends: int,
    echo: str,
) -> None:
    """`--wait-s` polls after 2, 4, 8, and 16 s, then every 30 s, at most 540 s in
    all, while a job is in flight, and returns on the first changed state. The wait
    counts from the start, and a poll that takes `poll_s` seconds starts only when
    it ends by the wait, so the status returns at the wait, not a poll after it."""
    attempt = _seed_remote(tmp_path)
    if finish_at < 0:
        (attempt / "exit_code").write_text("0\n")
        _status(capsys)

    def finish(sleeps: int) -> None:
        if sleeps == finish_at:
            (attempt / "exit_code").write_text("3\n")

    clock = _Clock(finish)
    real_step = campaign_module.campaign_step

    def step(*args: Any, **kwargs: Any) -> Any:
        clock.now += poll_s
        return real_step(*args, **kwargs)

    monkeypatch.setattr(campaign_module, "time", clock)
    monkeypatch.setattr(campaign_module, "campaign_step", step)
    code, doc = _status(capsys, "--wait-s", wait)
    assert (code, clock.delays, clock.now) == (0, delays, ends)
    assert doc["changed"] is (finish_at > 0)
    if finish_at > 0:
        assert doc["summary"] == "0 of 3 jobs done, 1 failed, 2 planned."
    if finish_at == 0:
        assert doc["next"]["argv"][-3:] == ["--wait-s", echo, "--json"]


@pytest.mark.parametrize(
    ("ends_at", "delays", "ends", "runs"),
    [
        pytest.param(0, [2, 4, 8, 11], 25, ["1001"], id="older-run-queued"),
        pytest.param(2, [2, 4], 6, [], id="older-run-ends"),
    ],
)
def test_status_waits_while_an_older_run_is_live(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    ends_at: int,
    delays: list[int],
    ends: int,
    runs: list[str],
) -> None:
    """The canary's attempt 2 failed while the run of its attempt 1 is queued, so
    `next` names status, and once a status recorded the failure, `--wait-s 25`
    polls after 2, 4, 8, and 11 s while that run stays queued and returns at the
    first poll after it leaves the queue, which finds `other_runs` empty."""
    first = _seed_remote(tmp_path, queue="PENDING")
    newest = first.parent / "2"
    newest.mkdir()
    (newest / "handle").write_text("1002\n")
    (newest / "exit_code").write_text("1\n")
    _status(capsys)
    queued = tmp_path / "fake" / "state" / "jobs" / "1001"

    def end(sleeps: int) -> None:
        if sleeps == ends_at:
            queued.unlink()

    clock = _Clock(end)
    monkeypatch.setattr(campaign_module, "time", clock)
    code, doc = _status(capsys, "--wait-s", "25")
    job = doc["jobs"][0]
    got = (code, clock.delays, clock.now, job["state"], job.get("other_runs"))
    assert got == (0, delays, ends, "failed", runs)


# The seconds `run_child` takes past a step's deadline to stop it, which the fake
# step below adds to a poll it times out.
_STOP_S = 7


@pytest.mark.parametrize(
    ("wait", "polls", "code", "ends", "delays"),
    [
        pytest.param("25", [0, 0, 50], 0, 32, [2, 4], id="late poll cut at the wait"),
        pytest.param("25", [0, 0, 70], 0, 32, [2, 4], id="hung poll cut at the wait"),
        pytest.param("540", [0, 70], 4, 69, [2], id="hung poll past its own timeout"),
        pytest.param("25", [40], 0, 40, [], id="first poll longer than the wait"),
    ],
)
def test_status_wait_bounds_a_late_poll(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    wait: str,
    polls: list[int],
    code: int,
    ends: int,
    delays: list[int],
) -> None:
    """A poll after the first gets the whole seconds left of `--wait-s` as its step
    timeout when they are fewer than `access.timeout_s`, 60 here, so a poll still
    running at the wait is stopped, the poll before it stands, and status returns
    by the wait plus 8 s. A poll that runs past its own `access.timeout_s` still
    fails the status, and the first poll is never cut. Each poll takes the given
    seconds, and one past its step timeout takes that timeout and the 7 s stop."""
    _seed_remote(tmp_path)
    clock = _Clock(lambda sleeps: None)
    real_step = campaign_module.campaign_step
    took = iter(polls)

    def step(access: Access, *args: Any, **kwargs: Any) -> Any:
        seconds = next(took)
        if seconds > access.timeout_s:
            clock.now += access.timeout_s + _STOP_S
            raise StepTimeout("status", access.timeout_s)
        clock.now += seconds
        return real_step(access, *args, **kwargs)

    monkeypatch.setattr(campaign_module, "time", clock)
    monkeypatch.setattr(campaign_module, "campaign_step", step)
    got, doc = _status(capsys, "--wait-s", wait)
    assert (got, clock.now, clock.delays) == (code, ends, delays)
    if code == 0:
        assert (doc["changed"], doc["counts"]["submitted"]) == (False, 1)


@pytest.mark.parametrize("rebuild", [False, True], ids=["poll", "rebuild"])
def test_status_does_not_parse_an_owner_line_that_is_not_utf8(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], rebuild: bool
) -> None:
    """Status takes the bundle from a valid owner line. With a non-UTF-8 owner
    line, a poll keeps its digest and a rebuild cannot adopt the uploaded copy."""
    _seed_remote(tmp_path, queue=None)
    remote = tmp_path / "w" / "campaigns" / "q1"
    owner = remote / "owner"
    prefix = owner.read_bytes().removesuffix(b"-\n")
    owner.write_bytes(prefix + b"abc\n")
    local = "laptop1/campaigns/q1" if rebuild else DIR
    argv = ["remote", "status", "--campaign", local, "--json"]
    if rebuild:
        argv += ["--site", "site.yaml"]
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["submitted"] == 1
    cache = tmp_path / local / "campaign.json"
    assert json.loads(cache.read_bytes())["deploy"]["digest"] == "abc"

    owner.write_bytes(prefix + b"abc\xe9\n")
    if not rebuild:
        assert cli.main(argv) == 0
        assert json.loads(capsys.readouterr().out)["counts"]["submitted"] == 1
        assert json.loads(cache.read_bytes())["deploy"]["digest"] == "abc"
        return

    other = "laptop2/campaigns/q1"
    argv[3] = other
    msg = (
        f"{remote}/campaign.json names nonce {NONCE} and its owner file nonce "
        "(unreadable), so a rebuild cannot adopt the copy; drive the campaign "
        "from the campaign dir that holds the owner's nonce"
    )
    assert (cli.main(argv), json.loads(capsys.readouterr().out)) == (
        2,
        {
            "error": {
                "kind": "context_conflict",
                "message": "campaign q1 exists on the cluster",
                "rank": None,
                "details": [{"loc": "--campaign", "msg": msg}],
            }
        },
    )
    assert not (tmp_path / other).exists()


@pytest.mark.parametrize("strict_tr", [False, True], ids=["host-tr", "strict-tr"])
def test_rebuild_refuses_a_plan_line_with_a_non_base64_byte(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    strict_tr: bool,
) -> None:
    """A rebuild copies the base64 plan byte for byte, then refuses a plan line
    with a byte outside the alphabet before it creates the campaign dir, also
    with a `tr` that refuses a byte that is not UTF-8 outside the C locale."""
    if strict_tr:
        _strict_text_tool(tmp_path, monkeypatch, "tr")
    _seed_remote(tmp_path, queue=None)
    argv = [
        "remote",
        "status",
        "--campaign",
        "laptop1/campaigns/q1",
        "--site",
        "site.yaml",
        "--json",
    ]
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["submitted"] == 1
    assert (tmp_path / argv[3] / "plan.yaml").read_bytes() == Path(
        "plan.yaml"
    ).read_bytes()

    _stub_base64(tmp_path, monkeypatch, '"{base64}" "$@" && ' r"printf '\351'" "\n")
    other = "laptop2/campaigns/q1"
    argv[3] = other
    uploaded = tmp_path / "w" / "campaigns" / "q1" / "plan.yaml"
    assert (cli.main(argv), json.loads(capsys.readouterr().out)) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": "the remote step status failed",
                "rank": None,
                "details": [
                    {
                        "loc": "remote.status",
                        "msg": f"the uploaded {uploaded} is not valid",
                    }
                ],
            }
        },
    )
    assert not (tmp_path / other).exists()


@pytest.mark.parametrize("fault", ["missing", "directory"])
def test_rebuild_refuses_an_uploaded_plan_it_cannot_read(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], fault: str
) -> None:
    """A rebuild copies the uploaded plan byte for byte, then fails before
    creating a campaign dir if the plan cannot be opened or read. A poll still
    reports the original campaign's jobs."""
    _seed_remote(tmp_path)
    uploaded = tmp_path / "w" / "campaigns" / "q1" / "plan.yaml"
    plan = uploaded.read_bytes()
    first = tmp_path / "laptop1" / "q1"
    argv = ["remote", "status", "--site", "site.yaml", "--json", "--campaign"]
    assert cli.main([*argv, str(first)]) == 0
    assert json.loads(capsys.readouterr().out)["summary"] == (
        "0 of 3 jobs done, 1 pending, 2 planned."
    )
    assert (first / "plan.yaml").read_bytes() == plan

    uploaded.unlink()
    if fault == "directory":
        uploaded.mkdir()
    other = tmp_path / "laptop2" / "q1"
    rebuilt = (cli.main([*argv, str(other)]), json.loads(capsys.readouterr().out))
    assert rebuilt == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": "the remote step status failed",
                "rank": None,
                "details": [{"loc": "remote.status", "msg": f"cannot read {uploaded}"}],
            }
        },
    )
    assert not other.exists()
    code, doc = _status(capsys)
    assert (code, doc["summary"]) == (0, "0 of 3 jobs done, 1 pending, 2 planned.")


def test_rebuild_refuses_a_truncated_uploaded_plan(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rebuild copies the full plan and creates no campaign dir for a short read."""
    _seed_remote(tmp_path)
    uploaded = tmp_path / "w" / "campaigns" / "q1" / "plan.yaml"
    plan = uploaded.read_bytes()
    first = tmp_path / "laptop1" / "q1"
    argv = ["remote", "status", "--site", "site.yaml", "--json", "--campaign"]
    assert cli.main([*argv, str(first)]) == 0
    assert (first / "plan.yaml").read_bytes() == plan
    capsys.readouterr()

    _stub_base64(tmp_path, monkeypatch, 'head -c 20 | "{base64}"\nexit 0\n')
    other = tmp_path / "laptop2" / "q1"
    rebuilt = (cli.main([*argv, str(other)]), json.loads(capsys.readouterr().out))
    assert rebuilt == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": "the remote step status failed",
                "rank": None,
                "details": [
                    {
                        "loc": "remote.status",
                        "msg": (
                            f"the uploaded {uploaded} does not match the plan_sha256 "
                            "of the uploaded campaign.json"
                        ),
                    }
                ],
            }
        },
    )
    assert not other.exists()


@pytest.mark.parametrize("fault", ["mkdir", "stat", "fsync"])
def test_a_rebuild_whose_campaign_dir_cannot_be_made_is_an_io_error(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    """A rebuild meets ENOSPC in mkdir or EIO in stat or a parent's fsync.
    It exits 4 with `io_error` naming the failed call before it writes
    campaign.json."""
    _seed_remote(tmp_path)
    directory = (tmp_path / "laptop2" / "q1").resolve()
    mkdir, real_stat = Path.mkdir, os.stat

    def full_mkdir(self: Path, *args: Any, **kwargs: Any) -> None:
        if self == directory:
            raise OSError(errno.ENOSPC, "No space left on device", str(self))
        mkdir(self, *args, **kwargs)

    def failing(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if not isinstance(path, int) and Path(os.fsdecode(path)) == directory:
            raise OSError(errno.EIO, "Input/output error", str(path))
        return real_stat(path, *args, **kwargs)

    if fault == "mkdir":
        monkeypatch.setattr(Path, "mkdir", full_mkdir)
        words = f"cannot create {directory}: No space left on device"
    elif fault == "stat":
        monkeypatch.setattr(os, "stat", failing)
        words = f"cannot stat {directory}: Input/output error"
    else:
        _fail_dir_sync(monkeypatch, tmp_path, "fsync")
        made = tmp_path / "laptop2"
        words = f"cannot fsync {tmp_path}: Input/output error, so {made} may not survive a crash"
    argv = ["remote", "status", "--site", "site.yaml", "--json", "--campaign"]
    code = cli.main([*argv, str(directory)])
    assert (code, json.loads(capsys.readouterr().out)["error"]) == (
        4,
        {"kind": "io_error", "message": words, "rank": None, "details": []},
    )
    assert not (directory / "campaign.json").exists()


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(
            "mode-000",
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root reads a file of mode 000"
            ),
        ),
        "cat-eio",
    ],
)
def test_status_refuses_an_uploaded_campaign_it_cannot_read(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    """Status polls a readable copy, then fails to poll or rebuild when the
    login node cannot read it. Neither failure writes a campaign.json."""
    _seed_remote(tmp_path)
    code, doc = _status(capsys)
    assert (code, doc["summary"]) == (0, "0 of 3 jobs done, 1 pending, 2 planned.")
    local = tmp_path / DIR / "campaign.json"
    before = local.read_bytes()
    uploaded = tmp_path / "w" / "campaigns" / "q1" / "campaign.json"
    if fault == "mode-000":
        uploaded.chmod(0)
    else:
        cat = shutil.which("cat")
        assert cat is not None
        bin_dir = tmp_path / "bin"
        _stub(
            bin_dir,
            "cat",
            f'if [ "$1" = {shlex.quote(str(uploaded))} ]; then\n'
            "  printf 'cat: %s: Input/output error\\n' \"$1\" >&2\n"
            "  exit 1\n"
            "fi\n"
            f'exec {shlex.quote(cat)} "$@"\n',
        )
        monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    want = (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": "the remote step status failed",
                "rank": None,
                "details": [{"loc": "remote.status", "msg": f"cannot read {uploaded}"}],
            }
        },
    )
    polled = _status(capsys)
    assert local.read_bytes() == before
    other = tmp_path / "laptop2" / "q1"
    code = cli.main(
        ["remote", "status", "--site", "site.yaml", "--campaign", str(other), "--json"]
    )
    rebuilt = (code, json.loads(capsys.readouterr().out))
    assert not other.exists()
    assert (polled, rebuilt) == (want, want)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
@pytest.mark.parametrize("operation", ["poll", "rebuild"])
def test_status_refuses_an_owner_file_it_cannot_read(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], operation: str
) -> None:
    _seed_remote(tmp_path)
    code, doc = _status(capsys)
    assert (code, doc["summary"]) == (0, "0 of 3 jobs done, 1 pending, 2 planned.")
    owner = tmp_path / "w" / "campaigns" / "q1" / "owner"
    owner.chmod(0)

    if operation == "poll":
        local = tmp_path / DIR / "campaign.json"
        before = local.read_bytes()
        code, doc = _status(capsys)
        assert local.read_bytes() == before
    else:
        other = tmp_path / "laptop2" / "q1"
        argv = ["remote", "status", "--site", "site.yaml", "--campaign", str(other)]
        code = cli.main([*argv, "--json"])
        doc = json.loads(capsys.readouterr().out)
        assert not other.exists()
    assert (code, doc) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": "the remote step status failed",
                "rank": None,
                "details": [{"loc": "remote.status", "msg": f"cannot read {owner}"}],
            }
        },
    )


@pytest.mark.parametrize("fault", ["malformed", "not-utf8", "key-twice"])
def test_status_rebuild(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], fault: str
) -> None:
    """With `--site`, status rebuilds a campaign dir another machine created from
    the copy submit uploaded and the markers, here a handle no longer queued.
    Without `--site` it refuses, and so it does for a campaign the cluster does
    not have. An uploaded campaign.json that is not valid, such as one that
    names a key twice, is `io_error` for the rebuild, which writes no local
    file, for the status poll of a submit, which submits nothing, and for a
    status of the campaign dir, which leaves its campaign.json as it was."""
    _seed_remote(tmp_path, queue=None)
    other = "laptop2/campaigns/q1"
    argv = ["remote", "status", "--campaign", other, "--json"]
    assert cli.main(argv) == 2
    msg = f"{tmp_path / other}/campaign.json does not exist"
    details = json.loads(capsys.readouterr().out)["error"]["details"]
    assert details == [{"loc": "--campaign", "msg": msg}]
    assert not (tmp_path / "laptop2").exists()
    uploaded = tmp_path / "w" / "campaigns" / "q1" / "campaign.json"
    good = uploaded.read_bytes().replace(b'"site":"', b'"site":"caf\xc3\xa9-', 1)
    bad = {
        "malformed": b'{"schema": "x"}',
        "not-utf8": good.replace(b"\xc3\xa9", b"\xe9", 1),
        "key-twice": good.replace(b'"site":', b'"site":"forged","site":', 1),
    }
    uploaded.write_bytes(bad[fault])
    msg = f"the uploaded {uploaded} is not valid"
    expected = {
        "error": {
            "kind": "io_error",
            "message": "the remote step status failed",
            "rank": None,
            "details": [{"loc": "remote.status", "msg": msg}],
        }
    }
    assert (
        cli.main([*argv, "--site", "site.yaml"]),
        json.loads(capsys.readouterr().out),
    ) == (4, expected)
    assert not (tmp_path / other).exists()
    assert _submit(capsys) == (4, expected)
    assert not (fake / "sbatch.count").exists()
    cached = (tmp_path / DIR / "campaign.json").read_bytes()
    code, doc = _status(capsys)
    assert (code, doc, (tmp_path / DIR / "campaign.json").read_bytes()) == (
        4,
        expected,
        cached,
    )
    uploaded.write_bytes(good)
    assert cli.main([*argv, "--site", "site.yaml"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert (doc["changed"], doc["counts"]["submitted"]) == (False, 1)
    local = tmp_path / other
    want = _first_campaign(tmp_path).model_copy(
        update={"site": str(local / "site.yaml"), "plan": str(local / "plan.yaml")}
    )
    rebuilt = Campaign.model_validate_json((local / "campaign.json").read_text())
    assert rebuilt.model_copy(update={"jobs": want.jobs}) == want
    assert [(j.state, j.handle) for j in rebuilt.jobs] == [
        ("submitted", "1001"),
        ("planned", None),
        ("planned", None),
    ]
    assert (local / "plan.yaml").read_bytes() == Path("plan.yaml").read_bytes()
    assert (local / "site.yaml").read_bytes() == Path("site.yaml").read_bytes()
    argv = ["remote", "status", "--campaign", "laptop2/campaigns/q2"]
    assert cli.main([*argv, "--site", "site.yaml", "--json"]) == 2
    msg = f"{tmp_path}/w/campaigns/q2/campaign.json does not exist"
    details = json.loads(capsys.readouterr().out)["error"]["details"]
    assert details == [{"loc": "--campaign", "msg": msg}]


@_SLOW
def test_rebuild_after_purge_holds_a_queued_job(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A campaign rebuilt after a scratch purge removed the attempt dirs of a
    queued job keeps the attempt the uploaded copy names and adopts the one live
    run tagged with its id, so the next plain submit sends no second run of it."""
    attempt = _seed_remote(tmp_path)
    shutil.rmtree(attempt.parent)
    other = "laptop2/campaigns/q1"
    argv = ["remote", "status", "--campaign", other, "--site", "site.yaml"]
    assert cli.main([*argv, "--json"]) == 0
    jobs = json.loads(capsys.readouterr().out)["jobs"]
    assert [(j["state"], j["attempt"], j["handle"]) for j in jobs] == [
        ("submitted", 1, "1001"),
        ("planned", 0, None),
        ("planned", 0, None),
    ]
    code, doc = _submit(capsys, campaign=other)
    assert (code, doc["submitted"], doc["next"]["why"]) == (0, [], "canary in flight")
    assert not (fake / "sbatch.count").exists()


@_SLOW
@pytest.mark.parametrize(
    ("retried", "rebuilt", "cap", "under", "bound", "sent", "dirs"),
    [
        (False, 1, "2.15", "2.03", "2.04", (2, "1002"), ["1", "2"]),
        (True, 2, "2.68", "2.54", "2.55", (3, "1003"), ["2", "3"]),
    ],
    ids=["first", "retried"],
)
def test_rebuild_after_purge_keeps_spend(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    retried: bool,
    rebuilt: int,
    cap: str,
    under: str,
    bound: str,
    sent: tuple[int, str],
    dirs: list[str],
) -> None:
    """A campaign rebuilt after a scratch purge removed the attempt dirs of a
    finished canary keeps the attempt that the newest submit uploaded, so the
    bound counts that run and the next submit sends the attempt after it. A
    canary that failed at attempt 1 and went out again at attempt 2 goes out at
    attempt 3, though the uploaded copy lists only attempt 1 as submitted."""
    assert _submit(capsys)[0] == 0
    remote = tmp_path / "w" / "campaigns" / "q1"
    attempts = remote / "canary" / "jobs" / CANARY_ID / "attempts"
    (fake / "jobs" / "1001").unlink()
    if retried:
        (attempts / "1" / "exit_code").write_text("1\n")
        assert _submit(capsys, "--retry", "failed")[0] == 0
        (fake / "jobs" / "1002").unlink()
    shutil.rmtree(attempts)
    other = "laptop2/campaigns/q1"
    argv = ["remote", "status", "--campaign", other, "--site", "site.yaml"]
    assert cli.main([*argv, "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [(j["state"], j["attempt"]) for j in doc["jobs"]] == [
        ("planned", rebuilt),
        ("planned", 0),
        ("planned", 0),
    ]
    assert doc["next"]["argv"][-3:] == ["--max-node-hours", cap, "--json"]
    code, doc = _submit(capsys, campaign=other, hours=under)
    msg = f"bound is {bound} node-hours, limit given is {under}"
    assert (code, doc["error"]["details"]) == (
        2,
        [{"loc": "--max-node-hours", "msg": msg}],
    )
    code, doc = _submit(capsys, campaign=other, hours=bound)
    attempt, handle = sent
    canary = {"job_id": CANARY_ID, "role": "canary", "attempt": attempt}
    assert (code, doc["submitted"], sorted(os.listdir(attempts))) == (
        0,
        [canary | {"handle": handle}],
        dirs,
    )


@_SLOW
@pytest.mark.parametrize(
    ("purged", "canary", "why"),
    [
        (False, ("submitted", 1), "canary in flight"),
        (True, ("planned", 0), f"canary planned; {SPEND_UNKNOWN}"),
    ],
    ids=["queued", "purged"],
)
def test_rebuild_from_upload_without_attempts(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    purged: bool,
    canary: tuple[str, int],
    why: str,
) -> None:
    """A campaign rebuilt from a copy an earlier PRISM uploaded, which names no
    job's attempt, still gets its states, but submit refuses it, because its
    bound could not count the attempts whose dirs are gone. Once a purge leaves
    the canary planned, `next` asks the user with that refusal instead of a
    submit."""
    attempt = _seed_remote(tmp_path, queue=None if purged else "PENDING")
    if purged:
        shutil.rmtree(attempt.parent)
    uploaded = tmp_path / "w" / "campaigns" / "q1" / "campaign.json"
    doc = json.loads(uploaded.read_text())
    for job in doc["jobs"]:
        del job["attempt"]
    uploaded.write_text(json.dumps(doc))
    other = "laptop2/campaigns/q1"
    argv = ["remote", "status", "--campaign", other, "--site", "site.yaml"]
    assert cli.main([*argv, "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [(j["state"], j["attempt"]) for j in doc["jobs"]] == [
        canary,
        ("planned", 0),
        ("planned", 0),
    ]
    assert (doc["next"]["ask_user"], doc["next"]["why"]) == (purged, why)
    code, doc = _submit(capsys, campaign=other)
    msg = SPEND_UNKNOWN.removeprefix("submit refuses this campaign: ")
    assert (code, doc["error"]["kind"], doc["error"]["details"]) == (
        2,
        "context_conflict",
        [{"loc": "campaign", "msg": msg}],
    )
    assert not (fake / "sbatch.count").exists()


def test_status_rebuild_pinned(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rebuilt deploy-mode campaign whose canary went out keeps its pinned READY
    bundle on a laptop with no deploy record, so the first status says to poll
    again, not to deploy."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty-cache"))
    _seed_remote(tmp_path)
    uploaded = tmp_path / "w" / "campaigns" / "q1" / "campaign.json"
    doc = json.loads(uploaded.read_text())
    doc["deploy"]["digest"] = DIGEST
    uploaded.write_text(json.dumps(doc))
    (uploaded.parent / "owner").write_text(
        f"{NONCE} {PLAN_SHA256} {source_digest()} {DIGEST}\n"
    )
    bundle = tmp_path / "w" / "prism" / DIGEST
    bundle.mkdir(parents=True)
    (bundle / "READY").write_text(f'{{"digest": "{DIGEST}"}}\n')
    argv = ["remote", "status", "--campaign", "laptop2/campaigns/q1"]
    assert cli.main([*argv, "--site", "site.yaml", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)["next"]
    assert (got["argv"][2], got["why"]) == ("status", "canary in flight")


def test_campaign_dir_moved(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A campaign dir moved elsewhere still works and names its new place: status
    on it prints a status argv for it, and once every job is fetched, the report
    argv names it."""
    _seed_remote(tmp_path)
    moved = tmp_path / "cx"
    shutil.move(tmp_path / DIR, moved)
    code = cli.main(["remote", "status", "--campaign", str(moved), "--json"])
    argv = ["prism", "remote", "status", "--campaign", str(moved), "--wait-s", "540"]
    assert (code, json.loads(capsys.readouterr().out)["next"]["argv"]) == (
        0,
        [*argv, "--json"],
    )
    path = moved / "campaign.json"
    campaign = Campaign.model_validate_json(path.read_text())
    assert (campaign.site, campaign.plan) == (
        str(moved / "site.yaml"),
        str(moved / "plan.yaml"),
    )
    tail = str(moved / "logs" / "x.1.tail")
    done = [
        j.model_copy(update={"state": "succeeded", "log_tail": tail})
        for j in campaign.jobs
    ]
    done_campaign = campaign.model_copy(update={"jobs": done})
    assert next_action(
        done_campaign,
        540,
        bundle_ready=True,
        allowed=site_limit(load_site(campaign.site)),
    )["argv"] == [
        "prism",
        "report",
        "--campaign",
        str(moved),
        "--json",
    ]


@pytest.mark.parametrize(
    ("ready", "left", "want"),
    [
        (f'{{"digest": "{DIGEST}"}}\n', "both", "status"),
        (None, "both", "deploy"),
        ("", "both", "deploy"),
        (f'{{"digest": "{DIGEST}"}}\n', "none", "deploy"),
        (f'{{"digest": "{DIGEST}"}}\n', "upload", "status"),
    ],
    ids=["ready", "purged", "partial", "unsubmitted", "uploaded"],
)
def test_status_bundle_ready(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    ready: str | None,
    left: str,
    want: str,
) -> None:
    """In deploy mode, status asks for a deploy first when the bundle the next
    submit runs on is not READY: the pinned one, or before the first job goes
    out, the one this laptop's deploy record names, here none. A READY that does
    not name the digest, as a crash mid-write leaves it, is not READY. In the
    `unsubmitted` case no attempt dir and no uploaded campaign.json name an
    attempt, as after a first submit whose step stopped at its checks. In the
    `uploaded` case campaign.json names no attempt and the canary's attempt dir
    is gone, but the uploaded campaign.json names the canary's attempt 1, so
    the canary has gone out and status reads the pinned bundle."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty-cache"))
    # The probe reads the login node's libc to find the deploy record. Here the login
    # node is this host, which has no glibc on macOS.
    _probe_libc(monkeypatch, "2.28")
    attempt = _seed_remote(tmp_path)
    path = tmp_path / DIR / "campaign.json"
    pinned = Campaign.model_validate_json(path.read_text()).model_copy(
        update={"deploy": CampaignDeploy(version="0.1.0", digest=DIGEST)}
    )
    if left != "both":
        shutil.rmtree(attempt.parent)
        if left == "none":
            (tmp_path / "w" / "campaigns" / "q1" / "campaign.json").unlink()
        jobs = [
            j.model_copy(update={"state": "planned", "attempt": 0}) for j in pinned.jobs
        ]
        pinned = pinned.model_copy(update={"jobs": jobs})
    write_campaign(pinned, path)
    owner = tmp_path / "w" / "campaigns" / "q1" / "owner"
    owner.write_text(f"{NONCE} {PLAN_SHA256} {source_digest()} {DIGEST}\n")
    if ready is not None:
        bundle = tmp_path / "w" / "prism" / DIGEST
        bundle.mkdir(parents=True)
        (bundle / "READY").write_text(ready)
    code, doc = _status(capsys)
    assert (code, doc["next"]["argv"][2]) == (0, want)


@_SLOW
@pytest.mark.skipif(os.geteuid() == 0, reason="root can read a file at mode 000")
def test_status_bundle_ready_grep_unreadable(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The status step and its fake queue call can take over 2 s."""
    _seed_remote(tmp_path)
    local = tmp_path / DIR / "campaign.json"
    pinned = load_campaign(local.parent).model_copy(
        update={
            "deploy": CampaignDeploy(version=prism_bench.__version__, digest=DIGEST)
        }
    )
    write_campaign(pinned, local)
    remote = tmp_path / "w" / "campaigns" / "q1"
    (remote / "owner").write_text(f"{NONCE} {PLAN_SHA256} {source_digest()} {DIGEST}\n")
    before = local.read_bytes()
    uploaded = remote / "campaign.json"
    copy = uploaded.read_bytes()
    ready = tmp_path / "w" / "prism" / DIGEST / "READY"
    ready.parent.mkdir(parents=True)
    ready.write_text(f'{{"digest": "{DIGEST}"}}\n')
    ready.chmod(0)
    try:
        result = _status(capsys)
    finally:
        ready.chmod(0o644)
    _assert_remote_read_error(result, "status", ready)
    assert (local.read_bytes(), uploaded.read_bytes()) == (before, copy)
    assert not (fake / "sbatch.count").exists()


NO_HANDLE = (
    f"no handle of job {CANARY_ID} is known and the queue lists no one live run "
    "tagged with it, so its run may still be queued; run status, and cancel again "
    "once it names a handle"
)


@dataclass(frozen=True)
class CancelCase:
    """One canary attempt as cancel finds it: the cached `state` and `cluster`,
    the attempt's `markers`, whether the queue lists its tagged run 1001, and
    whether it wrote exit_code 0 before cancel's poll or between that poll and
    the cancel step. `handle` is the handle cancel reports, None for no cancelled
    job, and `scancel` the argv lines the scheduler got."""

    state: State
    markers: dict[str, str]
    queued: bool
    handle: str | None
    scancel: list[str] | None
    saved: State
    why: str
    exited: Literal["poll", "cancel"] | None = None
    cluster: str | None = None


CANCEL_CASES = {
    "queued": CancelCase(
        "submitted",
        {"handle": "1001\n"},
        True,
        "1001",
        ["-M c9 1001"],
        "cancelled",
        "1 job cancelled",
        cluster="c9",
    ),
    "finished": CancelCase(
        "submitted",
        {"handle": "1001\n"},
        True,
        None,
        None,
        "succeeded",
        "canary finished and not fetched",
        exited="poll",
    ),
    "finished-after-poll": CancelCase(
        "submitted",
        {"handle": "1001\n"},
        True,
        None,
        None,
        "submitted",
        "canary in flight",
        exited="cancel",
    ),
    "lost": CancelCase(
        "lost",
        {"handle": "1001\n"},
        False,
        "1001",
        None,
        "cancelled",
        "1 job cancelled",
    ),
    "handle-marker": CancelCase(
        "ambiguous",
        {"handle": "1001;c9\n"},
        True,
        "1001",
        ["-M c9 1001"],
        "cancelled",
        "1 job cancelled",
    ),
    "started-marker": CancelCase(
        "ambiguous",
        {"started": "1001\n"},
        True,
        "1001",
        ["1001"],
        "cancelled",
        "1 job cancelled",
    ),
    "adopted": CancelCase(
        "ambiguous",
        {"started": "unset\n"},
        True,
        "1001",
        ["1001"],
        "cancelled",
        "1 job cancelled",
    ),
    "no-run": CancelCase(
        "ambiguous",
        {},
        False,
        None,
        None,
        "ambiguous",
        "1 job ambiguous; retry with --retry ambiguous",
    ),
}


@pytest.mark.parametrize("case", list(CANCEL_CASES))
def test_cancel(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Cancel reads the cluster before it selects, so it acts on each job's newest
    attempt as status would derive it, whatever the cached state says. It marks
    the campaign's queued, lost, or ambiguous job and cancels the handle of its
    attempt only, with `-M` for a multi-cluster site or a handle line that names
    a cluster. A job that already wrote its exit_code gets no marker and no
    scancel, also when it wrote it after cancel's poll, and a lost job, whose handle
    the queue no longer lists, gets its marker and no scancel, so an unrelated job
    is never signalled. A job without a handle gets the one its `handle` or
    `started` marker recorded, else its one live run tagged with its job id (row 8).
    One with neither, as a submit that died before sbatch answered leaves it, gets
    its marker, no scancel, a warning, and keeps its state until status reads the
    marker. A rerun cancels nothing."""
    spec = CANCEL_CASES[case]
    attempt = _seed_remote(tmp_path, queue="PENDING" if spec.queued else None)
    (attempt / "handle").unlink()
    for name, text in spec.markers.items():
        (attempt / name).write_text(text)
    path = tmp_path / DIR / "campaign.json"
    campaign = Campaign.model_validate_json(path.read_text())
    handle = None if spec.state == "ambiguous" else "1001"
    canary = campaign.jobs[0].model_copy(update={"state": spec.state, "handle": handle})
    campaign = campaign.model_copy(
        update={"cluster": spec.cluster, "jobs": [canary, *campaign.jobs[1:]]}
    )
    write_campaign(campaign, path)
    if spec.exited == "poll":
        (attempt / "exit_code").write_text("0\n")
    real = remote_exec.run_step

    def step(access: Any, name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "cancel" and spec.exited == "cancel":
            (attempt / "exit_code").write_text("0\n")
        return real(access, name, *args, **kwargs)

    monkeypatch.setattr(campaign_module, "run_step", step)
    (fake / "jobs").mkdir(exist_ok=True)
    (fake / "jobs" / "1500").write_text("PENDING - other\n")
    argv = ["remote", "cancel", "--campaign", DIR, "--json"]
    assert cli.main(argv) == 0
    doc = json.loads(capsys.readouterr().out)
    cancelled = [
        {"job_id": CANARY_ID, "role": "canary", "attempt": 1, "handle": spec.handle}
    ]
    assert doc["cancelled"] == (cancelled if spec.handle else [])
    unconfirmed = spec.exited is None and spec.handle is None
    assert doc.get("warnings") == ([NO_HANDLE] if unconfirmed else None)
    assert doc["next"]["why"] == spec.why
    assert (attempt / "cancel").exists() is (spec.exited is None)
    queued = ["1001", "1500"] if spec.queued and not spec.scancel else ["1500"]
    assert sorted(p.name for p in (fake / "jobs").iterdir()) == queued
    argv_log = fake / "scancel.argv"
    scancel = argv_log.read_text().splitlines() if argv_log.exists() else None
    assert scancel == spec.scancel
    assert Campaign.model_validate_json(path.read_text()).jobs[0].state == spec.saved
    if spec.exited is None:
        # A laptop that never ran the cancel reads it from the marker.
        write_campaign(campaign, path)
        (fake / "jobs" / "1001").unlink(missing_ok=True)
        assert _status(capsys)[1]["jobs"][0]["state"] == "cancelled"
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["cancelled"] == []
    assert cli.main([*argv, "--only", "nope"]) == 2
    details = json.loads(capsys.readouterr().out)["error"]["details"]
    assert details == [{"loc": "--only", "msg": "no job nope"}]


def test_cancel_no_attempt_dir(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A running job whose attempt dirs vanished keeps its handle by row 12, so
    cancel recreates the newest attempt dir for its marker and cancels the
    handle, and the next status reads the marker as cancelled."""
    attempt = _seed_remote(tmp_path, queue="RUNNING")
    shutil.rmtree(attempt.parent)
    assert _status(capsys)[1]["jobs"][0]["state"] == "running"
    assert cli.main(["remote", "cancel", "--campaign", DIR, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["cancelled"] == [
        {"job_id": CANARY_ID, "role": "canary", "attempt": 1, "handle": "1001"}
    ]
    assert (fake / "scancel.argv").read_text().splitlines() == ["1001"]
    saved = Campaign.model_validate_json((tmp_path / DIR / "campaign.json").read_text())
    assert saved.jobs[0].state == "cancelled"
    assert _status(capsys)[1]["jobs"][0]["state"] == "cancelled"


def test_cancel_keeps_a_handle_that_holds_a_space(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Plant a canary handle with a space. Cancel reports the whole handle and
    saves the canary as cancelled."""
    attempt = _seed_remote(tmp_path)
    (attempt / "handle").write_text("1001 x\n")
    code = cli.main(["remote", "cancel", "--campaign", DIR, "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 0, doc
    canary = next(job for job in doc["cancelled"] if job["job_id"] == CANARY_ID)
    assert (canary["attempt"], canary["handle"]) == (1, "1001 x")
    saved = Campaign.model_validate_json((tmp_path / DIR / "campaign.json").read_text())
    assert saved.jobs[0].state == "cancelled"


def test_cancel_refuses_a_line_for_a_job_outside_the_campaign(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plant a stopped line for a job outside the campaign. Cancel reports
    `io_error` at `remote.cancel` and leaves campaign.json unchanged."""
    _seed_remote(tmp_path)
    path = tmp_path / DIR / "campaign.json"
    before = path.read_bytes()
    real = campaign_module._cancel_step

    def step(*args: Any) -> list[bytes]:
        return [*real(*args), b"stopped ghost 1 77"]

    monkeypatch.setattr(campaign_module, "_cancel_step", step)
    code = cli.main(["remote", "cancel", "--campaign", DIR, "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert (code, doc) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": "the remote step cancel failed",
                "rank": None,
                "details": [
                    {
                        "loc": "remote.cancel",
                        "msg": "the stopped line names a job outside the campaign: stopped ghost 1 77",
                    }
                ],
            }
        },
    )
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("line", "kind", "expected"),
    [
        ("cancelled q1 2 1001 x", "cancelled", ("q1", "2", "1001 x")),
        ("stopped q1 - 1001 x", "stopped", ("q1", "-", "1001 x")),
        ("stopped q1 3 77", "stopped", ("q1", "3", "77")),
        ("cancelled q1 - 5", "cancelled", None),
        ("cancelled q1 2", "cancelled", None),
        ("cancelled q1 x 5", "cancelled", None),
        ("stopped q1 -", "stopped", None),
        ("stopped  q1 2 5", "stopped", None),
        ("cancelled ghost 2 77", "cancelled", "names a job outside the campaign"),
        ("stopped ghost - 77", "stopped", "names a job outside the campaign"),
    ],
)
def test_cancel_line(
    line: str, kind: str, expected: tuple[str, str, str] | str | None
) -> None:
    """Plant good and damaged cancel lines. Read each whole handle or report
    `io_error` at `remote.cancel` with the bad line."""
    if isinstance(expected, tuple):
        assert _cancel_line(line, kind, jobs=("q1",)) == expected
        return
    with pytest.raises(ScenarioError) as exc:
        _cancel_line(line, kind, jobs=("q1",))
    assert exc.value.kind == ErrorKind.IO_ERROR
    assert exc.value.message == "the remote step cancel failed"
    msg = expected or "holds no job, attempt, and handle"
    assert exc.value.details == [
        {"loc": "remote.cancel", "msg": f"the {kind} line {msg}: {line}"}
    ]


@pytest.mark.parametrize("which", ["newest", "older"])
@pytest.mark.parametrize("marker", ["handle", "started", "exit_code"])
@pytest.mark.parametrize("unread", [False, True], ids=["healthy", "unread"])
def test_cancel_refuses_an_unreadable_attempt_marker(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    which: str,
    marker: str,
    unread: bool,
) -> None:
    """Cancel reports the unreadable marker before marking its attempt or signalling a run.

    The step wrapper plants the fault after the pre-cancel poll, so the cancel
    step itself sees it in the newest or an older attempt. A directory named
    exit_code stands in for a failed stat. Mode 000 makes handle or started
    unreadable. In each case the run stays queued and the cache stays unchanged.
    """
    if unread and marker != "exit_code" and os.geteuid() == 0:
        pytest.skip("root reads a file of mode 000")
    first = _seed_remote(tmp_path)
    second = first.parent / "2"
    if which == "older":
        second.mkdir()
        (second / "handle").write_text("1002\n")
        (second / "exit_code").write_text("1\n")
        if marker == "started":
            (first / "handle").rename(first / "started")
    attempt, handle = (second, "1002") if which == "newest" else (first, "1001")
    path = attempt / marker
    before = (tmp_path / DIR / "campaign.json").read_bytes()
    real = remote_exec.run_step

    def step(access: Access, name: str, *args: Any, **kwargs: Any) -> StepResult:
        if name != "cancel":
            return real(access, name, *args, **kwargs)
        if which == "newest":
            second.mkdir()
            (fake / "jobs" / handle).write_text(f"PENDING prism:{CANARY_ID} prism-q1\n")
            if marker == "exit_code":
                (second / "handle").write_text(f"{handle}\n")
        if unread and marker == "exit_code":
            path.mkdir()
        else:
            path.write_text(f"{0 if marker == 'exit_code' else handle}\n")
        deny_open = unread and marker != "exit_code"
        if deny_open:
            path.chmod(0)
        try:
            return real(access, name, *args, **kwargs)
        finally:
            if deny_open:
                path.chmod(0o600)

    monkeypatch.setattr(campaign_module, "run_step", step)
    code = cli.main(["remote", "cancel", "--campaign", DIR, "--json"])
    doc = json.loads(capsys.readouterr().out)
    log = fake / "scancel.argv"
    assert not (first.parent / ("1" if which == "newest" else "2") / "cancel").exists()
    if unread:
        assert (code, doc) == _remote_read_error("cancel", path)
        assert (tmp_path / DIR / "campaign.json").read_bytes() == before
        assert not (attempt / "cancel").exists()
        assert not log.exists()
        assert (fake / "jobs" / handle).is_file()
    else:
        signalled = which == "older" or marker != "exit_code"
        assert (code, doc["cancelled"]) == (
            0,
            [
                {
                    "job_id": CANARY_ID,
                    "role": "canary",
                    "attempt": int(attempt.name),
                    "handle": handle,
                }
            ]
            if signalled
            else [],
        )
        assert (attempt / "cancel").exists() == (marker != "exit_code")
        assert (log.read_text().splitlines() if log.exists() else []) == (
            [handle] if signalled else []
        )
        assert (fake / "jobs" / handle).exists() is not signalled


@pytest.mark.parametrize("older", [False, True], ids=["newest", "older"])
def test_cancel_sees_exit_code_published_during_the_check(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    older: bool,
) -> None:
    """Cancel skips marking an attempt that finishes during its exit_code check.

    The wrapper moves exit_code into place after the first file test and
    before the real prism_absent. Cancel skips the newest run entirely. For
    an older run, it still signals the handle it saw in the queue.
    """
    attempt = _seed_remote(tmp_path)
    if older:
        second = attempt.parent / "2"
        second.mkdir()
        (second / "handle").write_text("1002\n")
        (second / "exit_code").write_text("1\n")
    path = attempt / "exit_code"
    monkeypatch.setenv("PRISM_TEST_EXIT_CODE", str(path))

    def script_with_exit_code(name: str) -> str:
        script = read_script(name)
        if name != "workdir.sh":
            return script
        return (
            script.replace("prism_absent() {", "real_absent() {", 1)
            + r"""
prism_absent() {
  if [ "$1" = "$PRISM_TEST_EXIT_CODE" ]; then
    printf '0\n' >"$1.tmp" && mv "$1.tmp" "$1" || exit 1
  fi
  real_absent "$1"
}
"""
        )

    monkeypatch.setattr(campaign_module, "read_script", script_with_exit_code)
    code = cli.main(["remote", "cancel", "--campaign", DIR, "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 0, doc
    assert path.read_text() == "0\n"
    assert not (attempt / "cancel").exists()
    log = fake / "scancel.argv"
    if older:
        assert doc["cancelled"] == [
            {"job_id": CANARY_ID, "role": "canary", "attempt": 1, "handle": "1001"}
        ]
        assert log.read_text() == "1001\n"
    else:
        assert doc["cancelled"] == []
        assert not log.exists()
        assert (fake / "jobs" / "1001").is_file()


def test_cancel_scancel_fails(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scancel that fails after the markers are written is `io_error` at
    `remote.cancel`, the local states stay as they were, and status keeps the job
    the queue still lists, so a rerun cancels the same job again."""
    attempt = _seed_remote(tmp_path)
    failing = tmp_path / "failing"
    failing.mkdir()
    (failing / "scancel").write_text(
        "#!/bin/sh\necho 'scancel: error: Access/permission denied' >&2\nexit 1\n"
    )
    (failing / "scancel").chmod(0o755)
    monkeypatch.setenv("PATH", f"{failing}:{os.environ['PATH']}")
    argv = ["remote", "cancel", "--campaign", DIR, "--json"]
    assert cli.main(argv) == 4
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "io_error",
            "message": "the remote step cancel failed",
            "rank": None,
            "details": [{"loc": "remote.cancel", "msg": "script ended early"}],
        }
    }
    assert (attempt / "cancel").exists()
    saved = Campaign.model_validate_json((tmp_path / DIR / "campaign.json").read_text())
    assert [j.state for j in saved.jobs] == ["submitted", "planned", "planned"]
    assert _status(capsys)[1]["jobs"][0]["state"] == "submitted"
    (failing / "scancel").unlink()
    assert cli.main(argv) == 0
    assert [j["job_id"] for j in json.loads(capsys.readouterr().out)["cancelled"]] == [
        CANARY_ID
    ]
    assert (fake / "scancel.argv").read_text().splitlines() == ["1001"]


EARLIER = ROOT / "tests" / "fixtures" / "campaigns" / "pre-nonce.json"
UNRECORDED = (
    "campaign.json has no {} because an earlier PRISM wrote it, so submit skipped "
    "the check that {}"
)


def _seed_earlier(tmp_path: Path) -> tuple[dict[str, Any], Path]:
    """Write the campaign.json an earlier build wrote as the local campaign, with
    its copies of the site and plan, and its upload without the poll fields on the
    cluster, with attempt 1 of its canary submitted as handle 1001. Return the
    campaign.json document and that attempt's dir on the cluster."""
    text = EARLIER.read_text().replace("{root}", str(tmp_path))
    earlier = json.loads(text)
    local = tmp_path / DIR
    local.mkdir(parents=True)
    (local / "campaign.json").write_text(text)
    for name in ("site.yaml", "plan.yaml"):
        (local / name).write_bytes((tmp_path / name).read_bytes())
    remote = tmp_path / "w" / "campaigns" / "q1"
    attempt = remote / "canary" / "jobs" / EARLIER_CANARY_ID / "attempts" / "1"
    attempt.mkdir(parents=True)
    (attempt / "handle").write_text("1001\n")
    poll = set(campaign_module._POLL_FIELDS)
    uploaded = {k: v for k, v in earlier.items() if k not in ("cluster", "records")}
    uploaded["jobs"] = [
        {k: v for k, v in j.items() if k not in poll} for j in earlier["jobs"]
    ]
    (remote / "campaign.json").write_text(json.dumps(uploaded))
    (remote / "plan.yaml").write_bytes((tmp_path / "plan.yaml").read_bytes())
    return earlier, attempt


def test_campaign_from_earlier_build_has_no_judged_records(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A campaign.json without `judged` starts with no verdicts. Its first
    status poll judges the fetched ok record and reads the canary as succeeded."""
    text = EARLIER.read_text().replace("{root}", str(tmp_path))
    campaign = Campaign.model_validate_json(text)
    assert [job.judged for job in campaign.jobs] == [[], [], []]
    _, attempt = _seed_earlier(tmp_path)
    record = _run_of(tmp_path, EARLIER_CANARY_ID, path=str(tmp_path / "scratch"))
    records = attempt.parents[3] / "records"
    records.mkdir()
    cluster = records / f"{record.run_id}.json"
    cluster.write_text(record.model_dump_json())
    (attempt / "log").write_text(f"{cluster}\nsleep  10 ops\n")
    (attempt / "exit_code").write_text("143\n")
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["fetched"] == 1
    local = tmp_path / DIR / "canary" / "records" / cluster.name
    reads = _record_reads(monkeypatch)
    assert (_canary_state(capsys), reads) == ("succeeded", [local])


@_SLOW
def test_campaign_from_earlier_build(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A campaign in flight when PRISM gains nonce, kill_grace_s, mounts, and
    cache_drop keeps working: status, a status rebuild, fetch, submit --retry, and
    cancel accept the campaign.json an earlier build wrote, here one cut from a
    real campaign. Submit names each check it skips for a missing field, the nonce
    check only when it stages, and then claims the dir with `-` for the nonce and
    stages over the uploaded campaign.json.
    The bound counts a 30 s kill grace per run: the canary's two runs and the two
    planned jobs give 4 * 1830 node-seconds. The campaign keeps the canary id
    its build gave, from before the canaries took a `tolerance_ns`. It runs in
    the integration step, because its status, submit, fetch, and cancel steps
    took over 2 s on CI."""
    earlier, attempt = _seed_earlier(tmp_path)
    assert earlier.keys().isdisjoint({"nonce", "kill_grace_s", "mounts", "cache_drop"})
    local = tmp_path / DIR
    remote = tmp_path / "w" / "campaigns" / "q1"
    (fake / "jobs").mkdir()
    (fake / "jobs" / "1001").write_text(f"PENDING prism:{EARLIER_CANARY_ID} prism-q1\n")

    code, doc = _status(capsys)
    assert (code, doc["summary"], doc["next"]["why"]) == (
        0,
        "0 of 3 jobs done, 1 pending, 2 planned.",
        "canary in flight",
    )
    mounts = UNRECORDED.format(
        "mounts", "this site runs each plan target at the path the canary checked"
    )
    cache_drop = UNRECORDED.format(
        "cache_drop", "this site drops caches as the canary did"
    )
    code, doc = _submit(capsys)
    assert (code, doc["submitted"], doc["warnings"]) == (0, [], [mounts, cache_drop])
    rebuild = ["remote", "status", "--campaign", "laptop2/campaigns/q1"]
    assert cli.main([*rebuild, "--site", "site.yaml", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["submitted"] == 1

    (fake / "jobs" / "1001").unlink()
    (attempt / "exit_code").write_text("1\n")
    (attempt / "log").write_text("sleep failed\n")
    assert _status(capsys)[1]["jobs"][0]["state"] == "failed"
    fetch = ["remote", "fetch", "--campaign", DIR, "--json"]
    assert cli.main(fetch) == 0
    assert json.loads(capsys.readouterr().out) == {
        "fetched": 0,
        "skipped": 0,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    tail = local / "canary" / "jobs" / EARLIER_CANARY_ID / "attempts" / "1" / "log.tail"
    assert tail.read_text() == "ranks_started 0\nsleep failed\n"

    code, doc = _submit(capsys, "--retry", "failed", hours="2.03")
    msg = "bound is 2.04 node-hours, limit given is 2.03"
    assert (code, doc["error"]["details"]) == (
        2,
        [{"loc": "--max-node-hours", "msg": msg}],
    )
    code, doc = _submit(capsys, "--retry", "failed", hours="2.04")
    assert (code, doc["submitted"]) == (
        0,
        [
            {
                "job_id": EARLIER_CANARY_ID,
                "role": "canary",
                "attempt": 2,
                "handle": "1001",
            }
        ],
    )
    assert doc["warnings"] == [
        mounts,
        cache_drop,
        UNRECORDED.format(
            "nonce",
            "tells this campaign from another campaign dir of this name and plan "
            "that an earlier PRISM wrote",
        ),
    ]
    owner = f"- {earlier['plan_sha256']} {source_digest()} -\n"
    assert (remote / "owner").read_text() == owner
    staged = json.loads((remote / "campaign.json").read_text())
    assert (staged["nonce"], staged["mounts"], staged["kill_grace_s"]) == (
        None,
        None,
        30,
    )

    assert cli.main(["remote", "cancel", "--campaign", DIR, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["cancelled"] == [
        {"job_id": EARLIER_CANARY_ID, "role": "canary", "attempt": 2, "handle": "1001"}
    ]
    assert (fake / "scancel.argv").read_text().splitlines() == ["1001"]


@_SLOW
@pytest.mark.parametrize(
    "exit_code", ["0", "143"], ids=["exit-0", "killed-after-record"]
)
def test_earlier_build_canary_record_counts(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    exit_code: str,
) -> None:
    """The canary an earlier build counted, without a `tolerance_ns`, counts its
    ok record as any canary does once fetch brings it: one that exited 0 lets
    submit send the plan jobs, and one that the time limit killed after rank 0
    wrote its record turns `succeeded`. It runs in the integration step, because
    its status, fetch, and submit steps run as shell scripts with the fake Slurm
    commands first on `PATH`."""
    _, attempt = _seed_earlier(tmp_path)
    site, plan = load_site("site.yaml"), load_plan("plan.yaml")
    [spec] = [p.spec for p in expand(canary_plan(plan, site, None), site)]
    assert spec.job_id == EARLIER_CANARY_ID
    scratch = str(tmp_path / "scratch")
    phase = make_phase([(0, 10**9, 0, 10)], name="sleep")
    record = ran_job(make_record(phase), spec).model_copy(
        update={"target": _target("ext4", scratch)}
    )
    records = attempt.parents[3] / "records"
    records.mkdir()
    (records / f"{record.run_id}.json").write_text(record.model_dump_json())
    (attempt / "log").write_text(f"{records}/{record.run_id}.json\nsleep  10 ops\n")
    (attempt / "exit_code").write_text(f"{exit_code}\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "findmnt").write_text(
        f'#!/bin/sh\n[ "$*" = "-rno FSTYPE,SOURCE --target {scratch}" ] || exit 1\n'
        "echo ext4 /dev/sda\n"
    )
    (bin_dir / "findmnt").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    states = [_status(capsys)[1]["jobs"][0]["state"]]
    assert cli.main(["remote", "fetch", "--campaign", DIR, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["fetched"] == 1
    states.append(_status(capsys)[1]["jobs"][0]["state"])
    code, doc = _submit(capsys)
    assert (states, code, [s["job_id"] for s in doc["submitted"]]) == (
        ["succeeded" if exit_code == "0" else "failed", "succeeded"],
        0,
        PLAN_IDS,
    )


@pytest.mark.parametrize(
    ("exit_code", "record", "state"),
    [
        ("0", None, "succeeded"),
        ("143", "ok", "succeeded"),
        ("143", "failed", "failed"),
        (None, None, "submitted"),
    ],
    ids=["exit-0", "ok-record", "failed-record", "in-flight"],
)
def test_campaigns(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    exit_code: str | None,
    record: Literal["ok", "failed"] | None,
    state: str,
) -> None:
    """Campaigns lists each uploaded campaign with its plan digest and the counts
    its markers give, with no queue read, so a job with no `exit_code` counts as
    submitted. A nonzero exit after an ok record that
    the attempt's log names counts as succeeded, as status counts it after fetch
    (row 2). An attempt dir not named by a number is skipped."""
    attempt = _seed_remote(tmp_path, queue=None)
    if exit_code is not None:
        (attempt / "exit_code").write_text(f"{exit_code}\n")
    (attempt.parent / "tmp").mkdir()
    if record is not None:
        phase = make_phase([(0, 10**9, 0, 10)], name="sleep")
        kept = make_record(phase, job_id=CANARY_ID, status=record)
        records = tmp_path / "w" / "campaigns" / "q1" / "canary" / "records"
        records.mkdir()
        path = records / f"{kept.run_id}.json"
        good = kept.model_dump_json(indent=2).replace('"Linux"', '"Linéux"', 1)
        path.write_text(good, encoding="utf-8")
        (attempt / "log").write_text(f"{records}/{kept.run_id}.json\nsleep\n")
    argv = ["remote", "campaigns", "--site", "site.yaml", "--json"]
    assert cli.main(argv) == 0
    counts = dict.fromkeys(get_args(State), 0)
    assert json.loads(capsys.readouterr().out) == {
        "campaigns": [
            {
                "name": "q1",
                "plan_sha256": PLAN_SHA256,
                "counts": counts | {"planned": 2, state: 1},
            }
        ]
    }
    if record == "ok":
        path.write_bytes(good.encode("utf-8").replace(b"\xc3\xa9", b"\xe9", 1))
        assert (cli.main(argv), json.loads(capsys.readouterr().out)) == (
            0,
            {
                "campaigns": [
                    {
                        "name": "q1",
                        "plan_sha256": PLAN_SHA256,
                        "counts": counts | {"planned": 2, "failed": 1},
                    }
                ]
            },
        )


def test_campaigns_treats_a_non_utf8_handle_as_absent(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Campaigns counts a canary whose handle is not UTF-8 the same as a canary
    with no `handle` marker."""
    attempt = _seed_remote(tmp_path, queue=None)
    handle = attempt / "handle"
    argv = ["remote", "campaigns", "--site", "site.yaml", "--json"]
    campaign = {"name": "q1", "plan_sha256": PLAN_SHA256}
    counts = {
        "planned": 2,
        "submitted": 0,
        "running": 0,
        "succeeded": 0,
        "failed": 0,
        "lost": 0,
        "cancelled": 0,
        "ambiguous": 0,
    }

    handle.write_bytes(b"1001")
    assert (cli.main(argv), json.loads(capsys.readouterr().out)) == (
        0,
        {"campaigns": [campaign | {"counts": counts | {"submitted": 1}}]},
    )

    handle.write_bytes(b"10\xe901")
    code, bad = cli.main(argv), json.loads(capsys.readouterr().out)
    assert (code, bad) == (
        0,
        {"campaigns": [campaign | {"counts": counts | {"ambiguous": 1}}]},
    )

    handle.unlink()
    assert (cli.main(argv), json.loads(capsys.readouterr().out)) == (0, bad)


@pytest.mark.parametrize(
    ("tool", "log_suffix", "record_suffix", "state"),
    [
        pytest.param("tr", b"", b"", "succeeded", id="tr-ascii"),
        pytest.param("tr", b"", b"\xe9", "failed", id="tr-record-non-utf8"),
        pytest.param("grep", b"", b"", "succeeded", id="grep-ascii"),
        pytest.param("grep", b"\xe9", b"", "succeeded", id="grep-log-non-utf8"),
        pytest.param("grep", b"", b"\xe9", "failed", id="grep-record-non-utf8"),
    ],
)
def test_campaigns_reads_log_and_record_bytes(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    log_suffix: bytes,
    record_suffix: bytes,
    state: str,
) -> None:
    """Campaigns finds a record after arbitrary log bytes and rejects invalid JSON."""
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "exit_code").write_text("143\n")
    phase = make_phase([(0, 10**9, 0, 10)], name="sleep")
    kept = make_record(phase, job_id=CANARY_ID, status="ok")
    records = tmp_path / "w" / "campaigns" / "q1" / "canary" / "records"
    records.mkdir()
    record = records / f"{kept.run_id}.json"
    record.write_bytes(kept.model_dump_json(indent=2).encode() + record_suffix)
    (attempt / "log").write_bytes(
        b"diagnostic" + log_suffix + b"\n" + os.fsencode(record) + b"\n"
    )
    _strict_text_tool(tmp_path, monkeypatch, tool)

    code = cli.main(["remote", "campaigns", "--site", "site.yaml", "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert (code, doc.get("error")) == (0, None)
    [campaign] = doc["campaigns"]
    assert {k: v for k, v in campaign["counts"].items() if v} == {
        "planned": 2,
        state: 1,
    }


@pytest.mark.parametrize(
    ("twice", "state"),
    [
        pytest.param(False, "succeeded", id="healthy"),
        pytest.param(True, "failed", id="key-twice"),
    ],
)
def test_campaigns_skips_a_record_that_names_a_key_twice(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    twice: bool,
    state: str,
) -> None:
    """Campaigns skips a record that names a key twice, as it skips one that is
    not UTF-8, so the canary's nonzero exit counts as failed, where the record
    as written makes it succeed."""
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "exit_code").write_text("143\n")
    phase = make_phase([(0, 10**9, 0, 10)], name="sleep")
    kept = make_record(phase, job_id=CANARY_ID, status="ok")
    records = tmp_path / "w" / "campaigns" / "q1" / "canary" / "records"
    records.mkdir()
    path = records / f"{kept.run_id}.json"
    text = kept.model_dump_json(indent=2)
    if twice:
        text = text.replace('"run_id": ', '"run_id": "forged", "run_id": ', 1)
    path.write_text(text)
    (attempt / "log").write_text(f"{path}\nsleep\n")
    argv = ["remote", "campaigns", "--site", "site.yaml", "--json"]
    counts = dict.fromkeys(get_args(State), 0) | {"planned": 2, state: 1}
    assert (cli.main(argv), json.loads(capsys.readouterr().out)) == (
        0,
        {"campaigns": [{"name": "q1", "plan_sha256": PLAN_SHA256, "counts": counts}]},
    )


@pytest.mark.parametrize(
    ("fault", "listed"),
    [
        ("purged", "ambiguous"),
        ("cancel-unconfirmed", "submitted"),
        ("cancel-started-without-handle", "running"),
        ("cancel-without-handle", "ambiguous"),
    ],
)
def test_campaigns_read_no_end_without_the_queue(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fault: str,
    listed: str,
) -> None:
    """The canary's run is still queued after a purge removed its attempt dirs,
    or after a cancel wrote its marker and its scancel failed, with the attempt's
    `handle` marker, with only a `started` marker, or with neither, as cancel.sh
    leaves a job whose handle only the queue gave. Campaigns, which reads no
    queue, counts the job `ambiguous`, `submitted`, or `running`, never `planned`
    or `cancelled`, the counts under which docs/remote.md lets a campaign dir and
    its bundle go, and status, which reads the queue, finds the queued run."""
    attempt = _seed_remote(tmp_path, queue="PENDING")
    if fault == "purged":
        shutil.rmtree(attempt.parent)
    else:
        (attempt / "cancel").write_text("\n")
    if fault.endswith("without-handle"):
        (attempt / "handle").unlink()
    if fault == "cancel-started-without-handle":
        (attempt / "started").write_text("1001\n")
    assert cli.main(["remote", "campaigns", "--site", "site.yaml", "--json"]) == 0
    [campaign] = json.loads(capsys.readouterr().out)["campaigns"]
    counts = {k: v for k, v in campaign["counts"].items() if v}
    job = _status(capsys)[1]["jobs"][0]
    assert (counts, job["state"], job["handle"]) == (
        {"planned": 2, listed: 1},
        "submitted",
        "1001",
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
def test_campaigns_refuses_a_record_it_cannot_read(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "exit_code").write_text("143\n")
    phase = make_phase([(0, 10**9, 0, 10)], name="sleep")
    kept = make_record(phase, job_id=CANARY_ID, status="ok")
    records = attempt.parents[3] / "records"
    records.mkdir()
    path = records / f"{kept.run_id}.json"
    path.write_text(kept.model_dump_json(indent=2))
    (attempt / "log").write_text(f"{path}\nsleep\n")
    argv = ["remote", "campaigns", "--site", "site.yaml", "--json"]
    assert cli.main(argv) == 0
    [campaign] = json.loads(capsys.readouterr().out)["campaigns"]
    assert (campaign["name"], campaign["counts"]["succeeded"]) == ("q1", 1)

    grep = shutil.which("grep")
    assert grep is not None
    bin_dir = tmp_path / "bin"
    _stub(
        bin_dir,
        "grep",
        "last=\n"
        'for arg in "$@"; do last=$arg; done\n'
        f'[ "$last" = {shlex.quote(str(path))} ] && exit 0\n'
        f'exec {shlex.quote(grep)} "$@"\n',
    )
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    path.chmod(0)
    assert (cli.main(argv), json.loads(capsys.readouterr().out)) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": "the remote step campaigns failed",
                "rank": None,
                "details": [{"loc": "remote.campaigns", "msg": f"cannot read {path}"}],
            }
        },
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
def test_campaigns_refuses_a_claimed_owner_file_it_cannot_read(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    remote = tmp_path / "w" / "campaigns" / "q1"
    remote.mkdir(parents=True)
    owner = remote / "owner"
    owner.write_text(f"{NONCE} {PLAN_SHA256} {source_digest()} -\n")
    argv = ["remote", "campaigns", "--site", "site.yaml", "--json"]
    warning = (
        f"{owner} names nonce {NONCE}, and {remote}/campaign.json "
        "does not exist. A first submit claimed the name and has not staged a "
        "job. Submit again from the campaign dir that holds that nonce, or, once "
        f"no submit of this name runs, remove {owner}"
    )
    assert (cli.main(argv), json.loads(capsys.readouterr().out)) == (
        0,
        {"campaigns": [], "warnings": [warning]},
    )

    owner.chmod(0)
    assert (cli.main(argv), json.loads(capsys.readouterr().out)) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": "the remote step campaigns failed",
                "rank": None,
                "details": [{"loc": "remote.campaigns", "msg": f"cannot read {owner}"}],
            }
        },
    )


@pytest.mark.parametrize("fault", ["malformed", "unreadable", "not-utf8", "key-twice"])
def test_campaigns_invalid(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], fault: str
) -> None:
    """An uploaded campaign.json that is not a `prism.campaign/v1` document, such
    as one that names a key twice, or that the login node cannot read, is
    `io_error` at `remote.campaigns`."""
    _seed_remote(tmp_path, queue=None)
    uploaded = tmp_path / "w" / "campaigns" / "q1" / "campaign.json"
    argv = ["remote", "campaigns", "--site", "site.yaml", "--json"]
    msg = f"an uploaded campaign.json under {tmp_path}/w/campaigns is not valid"
    if fault == "malformed":
        uploaded.write_text('{"schema": "x"}')
    elif fault in ("not-utf8", "key-twice"):
        good = uploaded.read_bytes().replace(b'"site":"', b'"site":"caf\xc3\xa9-', 1)
        uploaded.write_bytes(good)
        assert (cli.main(argv), json.loads(capsys.readouterr().out)) == (
            0,
            {
                "campaigns": [
                    {
                        "name": "q1",
                        "plan_sha256": PLAN_SHA256,
                        "counts": dict.fromkeys(get_args(State), 0)
                        | {"planned": 2, "submitted": 1},
                    }
                ]
            },
        )
        uploaded.write_bytes(
            good.replace(b"\xc3\xa9", b"\xe9", 1)
            if fault == "not-utf8"
            else good.replace(b'"site":', b'"site":"forged","site":', 1)
        )
    elif os.geteuid() == 0:
        pytest.skip("root reads a mode 000 file")
    else:
        uploaded.chmod(0)
        msg = f"cannot read {uploaded}"
    code = cli.main(argv)
    assert (code, json.loads(capsys.readouterr().out)) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": "the remote step campaigns failed",
                "rank": None,
                "details": [{"loc": "remote.campaigns", "msg": msg}],
            }
        },
    )


COLLECTOR = """#!/bin/sh
# A fake CPU policy collector: counts its runs, fails for a node named in
# $0.fail, and prints a document for any other.
echo "$1" >>"$0.runs"
if grep -qx "$1" "$0.fail" 2>/dev/null; then
  echo "no pod $1" >&2
  exit 3
fi
printf '{"schema": "prism.cpu_policy/v1", "node": "%s", "read_from": "%s", ' \\
  "$1" "2026-11-06T00:00:00Z"
printf '"read_to": "2026-11-06T00:00:01Z", '
printf '"identity": {"container": "c1"}, "levels": [{"path": "/", "shared": true, '
printf '"cpu.max": {"exists": false, "text": null}, '
printf '"cpu.max.burst": {"exists": false, "text": null}, '
printf '"cpuset.cpus.effective": {"exists": true, "text": "0-3"}, '
printf '"cpu.weight": {"exists": false, "text": null}}]}\\n'
"""


def _one_poll(monkeypatch: pytest.MonkeyPatch, wait: int) -> HeldClock:
    """Make each status poll take `wait` seconds on a fake clock, so a status call
    with `--wait-s <wait>` polls once, and return a `HeldClock` that the CPU policy
    collector reads, which stands still unless the test moves it."""
    clock = _Clock(lambda sleeps: None)
    real_step = campaign_module.campaign_step

    def step(*args: Any, **kwargs: Any) -> Any:
        clock.now += wait
        return real_step(*args, **kwargs)

    held = HeldClock()
    monkeypatch.setattr(campaign_module, "time", clock)
    monkeypatch.setattr(campaign_module, "campaign_step", step)
    monkeypatch.setattr(policy_module, "time", held)
    return held


def test_status_reads_cpu_policy_around_a_job(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under a site with `cpu_policy`, the first status with `--wait-s` that sees
    a job's `nodes` marker runs the collector once per node and keeps a `first`
    reading of each, a later status runs nothing new, and the first that sees
    the exit code keeps a `last` reading of each. A collector that fails for one
    node leaves that reading `failed` with its exit status and stderr, and status
    still exits 0."""
    _one_poll(monkeypatch, 540)
    script = tmp_path / "collect"
    script.write_text(COLLECTOR)
    script.chmod(0o755)
    _write_site(tmp_path, cpu_policy={"collector": [str(script), "{node}"]})
    attempt = _seed_remote(tmp_path, queue="RUNNING")
    (attempt / "started").write_text("1001\n")
    (attempt / "nodes").write_text("n[1-2]\n")
    policy = tmp_path / DIR / "policy" / CANARY_ID

    def readings() -> list[tuple[str, str, str | None]]:
        found = [json.loads(p.read_text()) for p in sorted(policy.glob("*/*.json"))]
        return [(f"{r['node']}-{r['when']}", r["outcome"], r["detail"]) for r in found]

    def status() -> tuple[int, Any]:
        # The collector's clock is held from now, so each run has its whole
        # timeout_s however slow the host is.
        monkeypatch.setattr(policy_module, "time", HeldClock())
        return _status(capsys, "--wait-s", "540")

    assert status()[0] == 0
    assert readings() == [("n1-first", "ok", None), ("n2-first", "ok", None)]
    assert status()[0] == 0
    (tmp_path / "collect.fail").write_text("n2\n")
    (tmp_path / "fake" / "state" / "jobs" / "1001").unlink()
    (attempt / "exit_code").write_text("0\n")
    code, doc = status()
    assert (code, doc["jobs"][0]["state"]) == (0, "succeeded")
    assert readings() == [
        ("n1-first", "ok", None),
        ("n1-last", "ok", None),
        ("n2-first", "ok", None),
        ("n2-last", "failed", "exit 3: no pod n2"),
    ]
    runs = (tmp_path / "collect.runs").read_text().split()
    assert sorted(runs) == ["n1", "n1", "n2", "n2"]


@pytest.mark.parametrize(
    ("queue", "policy", "delays"),
    [
        pytest.param("PENDING", {}, [2, 2, 2, 2, 2], id="pending"),
        pytest.param("PENDING", {"fast_poll_s": 5}, [5, 5], id="pending, 5 s"),
        pytest.param("PENDING", None, [2, 4, 4], id="pending, no collector"),
        pytest.param("RUNNING", {}, [2, 2, 4, 8, 9], id="first reading due"),
        pytest.param(
            "RUNNING", {"fast_poll_s": 5}, [5, 2, 4, 8, 6], id="first reading, 5 s"
        ),
    ],
)
def test_status_polls_fast_until_a_running_jobs_first_reading(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    queue: str,
    policy: dict[str, Any] | None,
    delays: list[int],
) -> None:
    """Under a site with `cpu_policy`, `--wait-s` polls after `fast_poll_s`, 2 s
    by default, while a job waits in the queue or a node of a running job has no
    first reading, then goes back to 2, 4, 8, and 16 s. Without `cpu_policy` no
    job is polled faster."""
    script = tmp_path / "collect"
    script.write_text(COLLECTOR)
    script.chmod(0o755)
    if policy is not None:
        collector = {"collector": [str(script), "{node}"], **policy}
        _write_site(tmp_path, cpu_policy=collector)
    attempt = _seed_remote(tmp_path, queue=queue)
    if queue == "RUNNING":
        (attempt / "started").write_text("1001\n")
        assert _status(capsys)[1]["jobs"][0]["state"] == "running"
        (attempt / "nodes").write_text("n1\n")
    first = tmp_path / DIR / "policy" / CANARY_ID / "n1" / "1-first.json"

    def taken(sleeps: int) -> None:
        # The collector runs in the background; let its first reading land.
        until = time.monotonic() + HANG_S
        while queue == "RUNNING" and sleeps == 1 and not first.exists():
            assert time.monotonic() < until
            time.sleep(0.01)

    clock = _Clock(taken)
    monkeypatch.setattr(campaign_module, "time", clock)
    wait = "25" if queue == "RUNNING" else "10"
    assert (_status(capsys, "--wait-s", wait)[0], clock.delays) == (0, delays)


@pytest.mark.parametrize(
    ("args", "late_s", "warning"),
    [
        pytest.param(
            ("--wait-s", "1"),
            0,
            "was still running at --wait-s 1 and was stopped",
            id="hung run cut at the wait",
        ),
        pytest.param(
            ("--wait-s", "1"),
            2,
            "did not start within --wait-s 1",
            id="poll longer than the wait",
        ),
        pytest.param(
            (),
            0,
            "did not start, since status without --wait-s starts no collector run",
            id="no wait",
        ),
    ],
)
def test_status_wait_stops_a_hung_collector_at_the_wait(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    args: tuple[str, ...],
    late_s: int,
    warning: str,
) -> None:
    """With `--wait-s 1`, a collector run that status starts and that hangs ends
    at the wait, not at its `cpu_policy.timeout_s` of 5 s, where it would write a
    `timed out` reading. A poll that ends `late_s` seconds after the wait, on the
    clock the collector reads, starts no run at all, and status without
    `--wait-s` starts none either, so it never waits on a collector. Each leaves no
    reading, so the reading stays due for the next poll, and a warning names it
    and the cure."""
    held = _one_poll(monkeypatch, 1)
    real_step = campaign_module.campaign_step

    def step(*args: Any, **kwargs: Any) -> Any:
        held.advance(late_s)
        return real_step(*args, **kwargs)

    monkeypatch.setattr(campaign_module, "campaign_step", step)
    script = tmp_path / "collect"
    script.write_text(
        f'#!/bin/sh\necho "$1" >> "{tmp_path}/collect.runs"\nexec sleep 30\n'
    )
    script.chmod(0o755)
    _write_site(
        tmp_path, cpu_policy={"collector": [str(script), "{node}"], "timeout_s": 5}
    )
    attempt = _seed_remote(tmp_path, queue="RUNNING")
    (attempt / "started").write_text("1001\n")
    (attempt / "nodes").write_text("n1\n")
    code, doc = _status(capsys, *args)
    readings = sorted((tmp_path / DIR).glob("policy/**/*.json"))
    assert (code, doc["jobs"][0]["state"], readings) == (0, "running", [])
    assert doc["warnings"] == [
        (
            f"the first CPU policy reading of node n1 for job {CANARY_ID} attempt 1 "
            f"{warning}, so it stays due; pass a --wait-s above cpu_policy.timeout_s "
            "5, or run prism remote follow"
        )
    ]
    if late_s or not args:
        assert not (tmp_path / "collect.runs").exists()


@pytest.mark.parametrize(
    "marker", ["../x", "-x", "n1,../x", pytest.param(b"n\xe91", id="not-utf8")]
)
def test_status_runs_no_collector_for_a_bad_node_name(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    marker: str | bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `nodes` marker that names a node outside the letters, digits, dot,
    dash, and underscore of a host name, or one that starts with a dash or is
    not UTF-8, gives no node, so the cluster's text never reaches the
    collector's argv or a reading's file name."""
    script = tmp_path / "collect"
    script.write_text(COLLECTOR)
    script.chmod(0o755)
    _write_site(tmp_path, cpu_policy={"collector": [str(script), "{node}"]})
    attempt = _seed_remote(tmp_path, queue="RUNNING")
    (attempt / "started").write_text("1001\n")
    nodes = attempt / "nodes"
    runs = tmp_path / "collect.runs"
    policy = tmp_path / DIR / "policy"
    if isinstance(marker, bytes):
        _one_poll(monkeypatch, 540)
        nodes.write_bytes(b"n1\n")
        assert _status(capsys, "--wait-s", "540")[0] == 0
        assert runs.read_text() == "n1\n"
        reading = policy / CANARY_ID / "n1" / "1-first.json"
        doc = json.loads(reading.read_text())
        assert (doc["node"], doc["outcome"]) == ("n1", "ok")
        runs.unlink()
        shutil.rmtree(policy)
    nodes.write_bytes((marker.encode() if isinstance(marker, str) else marker) + b"\n")
    args = ("--wait-s", "540") if isinstance(marker, bytes) else ()
    assert _status(capsys, *args)[0] == 0
    assert not runs.exists()
    assert not policy.exists()


@pytest.mark.parametrize("command", ["status", "cancel"])
@pytest.mark.parametrize("case", ["campaign-loop", "owner-loop", "conflict", "absent"])
def test_ownership_stat_distinguishes_unread_from_absent(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    case: str,
) -> None:
    """A symlink loop fails stat without hiding the neighboring file.

    For cancel, plant it after the poll so the cancel step runs its own check.
    A readable foreign copy still conflicts, and no owner or copy lets us act.
    """
    attempt = _seed_remote(tmp_path)
    remote = attempt.parents[4]
    owner, copy = remote / "owner", remote / "campaign.json"
    path = owner if case == "owner-loop" else copy
    real = remote_exec.run_step

    def step(access: Access, name: str, *args: Any, **kwargs: Any) -> StepResult:
        if name == command:
            owner.unlink()
            copy.write_text(copy.read_text().replace(NONCE, "fedcba9876543210"))
            if case == "absent":
                copy.unlink()
            if case.endswith("-loop"):
                path.unlink(missing_ok=True)
                path.symlink_to(path.name)
        return real(access, name, *args, **kwargs)

    monkeypatch.setattr(campaign_module, "run_step", step)
    code = cli.main(["remote", command, "--campaign", DIR, "--json"])
    doc = json.loads(capsys.readouterr().out)
    if case == "absent":
        assert code == 0, doc
    elif case == "conflict":
        assert (code, doc["error"]["kind"]) == (2, "context_conflict")
    else:
        _assert_remote_read_error((code, doc), command, path)
    cancelled = case == "absent" and command == "cancel"
    assert (attempt / "cancel").exists() == cancelled
    assert (fake / "scancel.argv").exists() == cancelled


def _patch_campaign_script(
    monkeypatch: pytest.MonkeyPatch, fragment: str, change: Callable[[str], str]
) -> None:
    """Change one fragment in the commands that use campaign.read_script."""
    monkeypatch.setattr(
        campaign_module,
        "read_script",
        lambda name: (
            change(read_script(name)) if name == fragment else read_script(name)
        ),
    )


def _many_attempts(jobs: Path) -> list[str]:
    ids = [f"padding-{i:02d}-{'x' * 220}" for i in range(50)]
    for i, job in enumerate(ids):
        attempt = jobs / job / "attempts" / "1"
        attempt.mkdir(parents=True)
        (attempt / "handle").write_text(f"{10000 + i}\n")
        (attempt / "nodes").write_text("n1\n")
        (attempt / "cancel").touch()
    return ids


def _attempt_fragment(
    shell: list[str], campaign: Path, action: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*shell, "-eu", "-s", "--", str(REMOTE_SCRIPTS), str(campaign), action],
        input="""\
. "$1/workdir.sh"
. "$1/markers.sh"
. "$1/owner.sh"
if [ "$3" = list ]; then prism_attempt_paths "$2/jobs"; exit; fi
trap '' XFSZ; ulimit -f 0
case $3 in
  started)
    if prism_started "$2"; then echo started
    else rm "$2/owner"; echo 'not started'; fi
    ;;
  markers) markers "$2" ;;
  paths) prism_attempt_paths "$2/jobs" ;;
esac
""",
        capture_output=True,
        check=False,
        text=True,
        timeout=HANG_S,
    )


@pytest.mark.parametrize("shell", ["bash", "zsh"])
@pytest.mark.parametrize("action", ["started", "markers", "paths"])
def test_attempt_fragments_with_no_temp_writes(
    tmp_path: Path, shell: str, action: str
) -> None:
    """A listing above 64 KiB remains usable when the shell cannot write files."""
    exe = shutil.which(shell)
    if exe is None and shell == "zsh":
        pytest.skip("needs zsh")
    assert exe is not None
    argv = [exe, "--emulate", "sh"] if shell == "zsh" else [exe]
    jobs = tmp_path / "jobs"
    ids = _many_attempts(jobs)
    owner = tmp_path / "owner"
    owner.touch()
    listing = _attempt_fragment(argv, tmp_path, "list")
    assert listing.returncode == 0, listing.stderr
    assert len(listing.stdout.encode()) > 2**16

    link = jobs / ids[-1]
    if action == "paths":
        shutil.rmtree(link)
        link.symlink_to(ids[0], target_is_directory=True)
    result = _attempt_fragment(argv, tmp_path, action)
    if action == "started":
        assert (result.returncode, result.stdout, owner.is_file()) == (
            0,
            "started\n",
            True,
        )
    elif action == "markers":
        assert result.returncode == 0, result.stderr
        attempts = sorted(
            line for line in result.stdout.splitlines() if line.startswith("attempt ")
        )
        assert attempts == [f"attempt {job} 1" for job in ids]
    else:
        assert (result.returncode, result.stdout) == (1, f"unread {link}\n")


@pytest.mark.skipif(sys.platform != "linux", reason="the local scheduler needs Linux")
@pytest.mark.parametrize("fault", [False, True], ids=["healthy", "no-temp-writes"])
def test_local_lib_capture(tmp_path: Path, fault: bool) -> None:
    """Force a here-doc write failure in zsh, which uses a temp file even for small inputs."""
    zsh = shutil.which("zsh")
    if zsh is None:
        pytest.skip("needs zsh")
    limit = "trap '' XFSZ; ulimit -f 0\n" if fault else ""
    result = subprocess.run(
        [zsh, "--emulate", "sh", "-eu", "-s", "--", str(REMOTE_SCRIPTS)],
        input=(
            '. "$1/workdir.sh"\n'
            + limit
            + '. "$1/local.sh"\ncommand -v prism_local_live\n'
        ),
        env={**os.environ, "PRISM_LOCAL_SPOOL": str(tmp_path / "spool"), "LC_ALL": "C"},
        capture_output=True,
        check=False,
        text=True,
        timeout=HANG_S,
    )
    if fault:
        assert result.returncode == 1, result
        assert "prism: cannot load the local scheduler library" in result.stderr
        assert "file too large" in result.stderr.lower()
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout == "prism_local_live\n"


@pytest.mark.parametrize("shell", ["bash", "zsh"])
def test_here_doc_write_failure_by_shell(shell: str) -> None:
    """bash skips a command whose here-doc it cannot write, and zsh runs it on
    what it wrote, so a command's exit status cannot show that its here-doc
    arrived whole. The text is over 64 KiB, so bash 5.1 and later also write a
    temp file."""
    exe = shutil.which(shell)
    if exe is None:
        pytest.skip(f"needs {shell}")
    argv = [exe, "--emulate", "sh"] if shell == "zsh" else [exe]
    body = "x" * (2**16 + 1)
    script = (
        "trap '' XFSZ; ulimit -f 0\n"
        f"if cat <<'EOF'\n{body}\nEOF\nthen echo ran; else echo skipped; fi\n"
    )
    result = subprocess.run(
        [*argv, "-s"],
        input=script,
        capture_output=True,
        check=False,
        text=True,
        timeout=HANG_S,
    )
    assert result.stdout == ("skipped\n" if shell == "bash" else "ran\n"), result


@_PROC
@_SLOW
def test_status_reads_a_live_claim_with_limited_temp_writes(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live claim survives a jobs listing too big to write to a temp file."""
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "handle").unlink()
    (attempt / "submitting").write_text(
        f"{os.uname().nodename} {os.getpid()} {_started(os.getpid())}\n"
    )
    second = attempt.with_name("2")
    second.mkdir()
    (second / "exit_code").write_text("0\n")
    canary = attempt.parents[3]
    _many_attempts(canary / "jobs")
    listing = _attempt_fragment(["sh"], canary, "list")
    assert listing.returncode == 0, listing.stderr
    assert len(listing.stdout.encode()) > 2**16

    _patch_campaign_script(
        monkeypatch, "status.sh", lambda script: "trap '' XFSZ; ulimit -f 1\n" + script
    )
    code, doc = _status(capsys)
    assert code == 0, doc
    job = doc["jobs"][0]
    assert (job["attempt"], job["submitting"]) == (2, [1])


@_SLOW
def test_cancel_marks_the_newest_attempt_with_limited_temp_writes(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel finds an attempt added after its poll even with limited temp writes."""
    first = _seed_remote(tmp_path)
    newest = first.parent / "107999"
    real = campaign_module._cancel_step

    def after_poll(*args: Any) -> list[bytes]:
        for i in range(100000, 108000):
            (first.parent / str(i)).mkdir()
        (newest / "handle").write_text("1002\n")
        (fake / "jobs" / "1002").write_text(f"PENDING prism:{CANARY_ID} prism-q1\n")
        listing = subprocess.check_output(
            ["find", ".", "!", "-path", ".", "-prune", "-print"], cwd=first.parent
        )
        assert len(listing) > 2**16
        return real(*args)

    monkeypatch.setattr(campaign_module, "_cancel_step", after_poll)
    _patch_campaign_script(
        monkeypatch, "cancel.sh", lambda script: "trap '' XFSZ; ulimit -f 1\n" + script
    )
    code = cli.main(["remote", "cancel", "--campaign", DIR, "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 0, doc
    assert doc["cancelled"] == [
        {"job_id": CANARY_ID, "role": "canary", "attempt": 107999, "handle": "1002"}
    ]
    assert (newest / "cancel").is_file()
    assert not (first / "cancel").exists()
    assert (fake / "scancel.argv").read_text() == "1002\n"


def test_remote_here_docs_fail_the_step() -> None:
    """Only these commands can take input from a here-doc."""
    allowed = {
        (
            "deploy.sh",
            "main",
            (
                "base64 -d >\"$T/bundle.tar\" <<'PRISM_BUNDLE' || "
                'install_failed "cannot unpack the bundle in $T"'
            ),
        ): "an empty or partial tar fails the digest check or unpacking",
        ("local.sh", "prism_local_lib", "cat <<'EOF'"): (
            "the loader checks that prism_local_live is defined"
        ),
        ("local.sh", "prism_local_supervisor", "cat <<'EOF'"): (
            "the supervisor exits without the library, and prism_submit refuses "
            "a script that lacks its last line"
        ),
    }
    sites = []
    for script in REMOTE_SCRIPTS.glob("*.sh"):
        function = ""
        for line in script.read_text().splitlines():
            if line.endswith(("() {", "() (")):
                function = line.split("(", 1)[0]
            if "<<" in line:
                sites.append((script.name, function, line.strip()))
    assert sorted(sites) == sorted(allowed), allowed


@pytest.mark.parametrize("fault", [False, True], ids=["healthy", "loop"])
def test_status_rereads_owner_for_source(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: bool,
) -> None:
    """Replace owner after prism_check so a failed source read ends the poll."""
    attempt = _seed_remote(tmp_path)
    owner = attempt.parents[4] / "owner"
    owner.write_text(f"{NONCE} {PLAN_SHA256} 0123456789ab -\n")
    local = tmp_path / DIR / "campaign.json"
    before = local.read_bytes()
    if fault:
        _patch_campaign_script(
            monkeypatch,
            "owner.sh",
            lambda script: script.replace(
                '  prism_check "$1" "$2"\n',
                '  prism_check "$1" "$2"\n  rm "$1/owner" && ln -s owner "$1/owner"\n',
            ),
        )
        _assert_remote_read_error(_status(capsys), "status", owner)
        assert local.read_bytes() == before
    else:
        code, doc = _status(capsys)
        warning = (
            f"the jobs of {owner.parent} went out from PRISM source 0123456789ab, "
            f"and this PRISM's source is {source_digest()}; the step went on, "
            "because the campaign's nonce and plan own the dir"
        )
        assert (code, doc["warnings"]) == (0, [warning])


def test_fetch_warns_when_the_jobs_went_out_from_another_source(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The campaign's jobs went out from another PRISM source, so the cluster
    prints `source <digest>` before the fetch preamble. Fetch skips that line,
    warns as status does, and fetches as usual."""
    attempt = _seed_remote(tmp_path)
    owner = attempt.parents[4] / "owner"
    owner.write_text(f"{NONCE} {PLAN_SHA256} 0123456789ab -\n")
    code = cli.main(["remote", "fetch", "--campaign", DIR, "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 0, doc
    assert doc == {
        "fetched": 0,
        "skipped": 0,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
        "warnings": [
            (
                f"the jobs of {owner.parent} went out from PRISM source 0123456789ab, "
                f"and this PRISM's source is {source_digest()}; the step went on, "
                "because the campaign's nonce and plan own the dir"
            )
        ],
    }


@pytest.mark.parametrize("case", ["healthy", "absent", "owner-loop", "empty-owner"])
def test_rebuild_checks_the_owner_it_reads(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    """Rebuild has no identity and must read the owner to check the uploaded copy."""
    owner = _seed_remote(tmp_path).parents[4] / "owner"
    if case in {"absent", "owner-loop"}:
        owner.unlink()
    if case == "owner-loop":
        owner.symlink_to(owner.name)
    if case == "empty-owner":
        owner.write_text("\nignored second line\n")
    local = "rebuilt/q1"
    code = cli.main(
        ["remote", "status", "--campaign", local, "--site", "site.yaml", "--json"]
    )
    doc = json.loads(capsys.readouterr().out)
    if case in {"healthy", "absent"}:
        assert (code, doc["jobs"][0]["state"]) == (0, "submitted")
        assert (tmp_path / local / "campaign.json").is_file()
    else:
        _assert_remote_read_error((code, doc), "status", owner)
        assert not (tmp_path / local).exists()


@pytest.mark.parametrize("fault", [False, True], ids=["healthy", "loop"])
def test_status_stats_requested_uploads(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fault: bool,
) -> None:
    """A poll that requests the upload fails if it cannot stat campaign.json."""
    path = _seed_remote(tmp_path).parents[4] / "campaign.json"
    cache = tmp_path / DIR / "campaign.json"
    before = cache.read_bytes()
    if fault:
        path.unlink()
        path.symlink_to(path.name)
        _assert_remote_read_error(_status(capsys), "status", path)
        assert cache.read_bytes() == before
    else:
        code, doc = _status(capsys)
        assert (code, doc["jobs"][0]["state"]) == (0, "submitted")


@pytest.mark.parametrize("uploaded", [True, False], ids=["present", "absent"])
def test_status_upload_plan_requires_campaign(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    step_lines: dict[str, list[bytes]],
    uploaded: bool,
) -> None:
    """A plan left by itself is not part of the poll's uploaded copy."""
    remote = _seed_remote(tmp_path).parents[4]
    if not uploaded:
        (remote / "campaign.json").unlink()
    assert (remote / "plan.yaml").is_file()
    code, doc = _status(capsys)
    assert (code, doc["jobs"][0]["state"]) == (0, "submitted")
    lines = step_lines["status"]
    assert any(line.startswith(b"campaign ") for line in lines) is uploaded
    assert any(line.startswith(b"plan ") for line in lines) is uploaded


def _fail_find_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    real = shutil.which("find")
    assert real is not None
    _on_path(
        tmp_path,
        monkeypatch,
        "find",
        f'if [ "$(pwd -P)" = {shlex.quote(str(root.resolve()))} ]; then\n'
        '  echo "find: .: Input/output error" >&2\n  exit 1\nfi\n'
        f'exec {shlex.quote(real)} "$@"',
    )


def _loop_after(
    monkeypatch: pytest.MonkeyPatch, fragment: str, point: str, path: Path
) -> None:
    quoted = shlex.quote(str(path))

    def plant(script: str) -> str:
        assert script.count(point) == 1
        return script.replace(
            point,
            f"{point}  rm -f {quoted} && ln -s {shlex.quote(path.name)} {quoted}\n",
        )

    _patch_campaign_script(monkeypatch, fragment, plant)


@pytest.mark.parametrize(
    "where", ["listing", "campaign", "owner", "beside-owner", "log", "record"]
)
@pytest.mark.parametrize("fault", [False, True], ids=["healthy", "unread"])
def test_campaigns_does_not_hide_a_lost_read(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    step_lines: dict[str, list[bytes]],
    where: str,
    fault: bool,
) -> None:
    """A failed listing or stat cannot hide a campaign, its claim, or its record."""
    attempt = _seed_remote(tmp_path, queue=None)
    remote = attempt.parents[4]
    copy, owner = remote / "campaign.json", remote / "owner"
    if where == "listing":
        path = remote.parent
        if fault:
            _fail_find_in(tmp_path, monkeypatch, path)
    elif where == "owner":
        copy.unlink()
        path = owner
    elif where in {"campaign", "beside-owner"}:
        if where == "campaign":
            owner.unlink()
        path = copy
    else:
        (attempt / "exit_code").write_text("1\n")
        kept = make_record(
            make_phase([(0, 10**9, 0, 10)], name="sleep"), job_id=CANARY_ID
        )
        records = remote / "canary" / "records"
        records.mkdir()
        record = records / f"{kept.run_id}.json"
        record.write_text(kept.model_dump_json())
        log = attempt / "log"
        log.write_text(f"{record}\n")
        path = log if where == "log" else record
    if fault and where == "log":
        _loop_after(monkeypatch, "campaigns.sh", "record() {\n", path)
    elif fault and where != "listing":
        path.unlink()
        path.symlink_to(path.name)

    code = cli.main(["remote", "campaigns", "--site", "site.yaml", "--json"])
    doc = json.loads(capsys.readouterr().out)
    claimed = [line for line in step_lines["campaigns"] if line.startswith(b"claimed ")]
    if fault:
        _assert_remote_read_error((code, doc), "campaigns", path)
        assert claimed == []
    elif where == "owner":
        assert (code, doc["campaigns"]) == (0, [])
        assert claimed == [b"claimed q1 " + owner.read_bytes().rstrip(b"\n")]
    else:
        assert (code, claimed, doc["campaigns"][0]["name"]) == (0, [], "q1")
        state = "succeeded" if where in {"log", "record"} else "submitted"
        assert doc["campaigns"][0]["counts"][state] == 1


@pytest.mark.parametrize(
    "case", ["healthy", "stray", "failed-list", "handle", "started", "exit_code"]
)
def test_cancel_resolves_older_attempts_before_marking_any_job(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """The canary is only in other_runs; another job would otherwise be marked first."""
    older = _seed_remote(tmp_path)
    ended = older.with_name("2")
    ended.mkdir()
    (ended / "exit_code").write_text("1\n")
    (ended / "handle").write_text("1002\n")
    remote = older.parents[4]
    newest = remote / "jobs" / PLAN_IDS[0] / "attempts" / "1"
    newest.mkdir(parents=True)
    (newest / "handle").write_text("1003\n")
    (fake / "jobs" / "1003").write_text(f"PENDING prism:{PLAN_IDS[0]} prism-q1\n")
    path = older.parent if case == "failed-list" else older / case
    if case == "failed-list":
        _fail_find_in(tmp_path, monkeypatch, older.parent)
    elif case == "stray":
        (older.parent / "note").touch()
    elif case != "healthy":
        _loop_after(monkeypatch, "cancel.sh", '  prism_owned "$R" "$OWNER"\n', path)

    code = cli.main(["remote", "cancel", "--campaign", DIR, "--json"])
    doc = json.loads(capsys.readouterr().out)
    scancel = fake / "scancel.argv"
    cancelled = set(remote.glob("**/cancel"))
    if case not in {"healthy", "stray"}:
        _assert_remote_read_error((code, doc), "cancel", path)
        assert cancelled == set()
        assert not scancel.exists()
    else:
        assert (code, cancelled) == (0, {older / "cancel", newest / "cancel"})
        assert scancel.read_text() == "1003 1001\n"


@_PROC
@pytest.mark.parametrize("marker", ["handle", "refused", "exit_code"])
@pytest.mark.parametrize("case", ["absent", "present", "loop"])
def test_live_claims_skips_a_claim_with_a_listed_answer(
    tmp_path: Path, marker: str, case: str
) -> None:
    """A listed answer skips the claim even if its stat fails.

    The CLI's separate marker pass still reports an unreadable answer.
    """
    script = tmp_path / "status-functions.sh"
    functions, main = read_script("status.sh").strip().rsplit("\n", 1)
    assert main == 'main "$@" </dev/null'
    script.write_text(functions + "\n")
    attempt = tmp_path / "jobs" / JOB / "attempts" / "1"
    attempt.mkdir(parents=True)
    (attempt / "submitting").write_text(
        f"{os.uname().nodename} {os.getpid()} {_started(os.getpid())}\n"
    )
    path = attempt / marker
    if case == "present":
        path.touch()
    if case == "loop":
        path.symlink_to(path.name)
    result = subprocess.run(
        ["sh", "-eu", "-s", "--", str(REMOTE_SCRIPTS), str(script), str(tmp_path)],
        input="""\
. "$1/workdir.sh"
. "$1/markers.sh"
. "$1/owner.sh"
. "$2"
live_claims "$3"
""",
        capture_output=True,
        check=False,
        text=True,
        timeout=HANG_S,
    )
    want = f"live {JOB} 1\n" if case == "absent" else ""
    assert (result.returncode, result.stdout, result.stderr) == (0, want, "")


@pytest.mark.parametrize(
    "ifs", [" \t\n", "\n", ":"], ids=["default", "newline", "colon"]
)
def test_attempt_rows_reads_its_names_under_any_ifs(ifs: str) -> None:
    """attempt_rows joins its names with a space, whatever IFS its caller set."""
    result = subprocess.run(
        ["sh", "-eu", "-s", "--", str(REMOTE_SCRIPTS), ifs],
        input="""\
. "$1/workdir.sh"
. "$1/markers.sh"
IFS="$2"
printf '%s\\n' ./J/attempts/1 ./J/attempts/1/handle ./J/attempts/2 |
  attempt_rows handle refused
""",
        capture_output=True,
        check=False,
        text=True,
        timeout=HANG_S,
    )
    assert (result.returncode, result.stdout, result.stderr) == (
        0,
        "J/attempts/1 1 0\nJ/attempts/2 0 0\n",
        "",
    )


@_PROC
@pytest.mark.parametrize("marker", ["handle", "refused", "exit_code"])
@pytest.mark.parametrize("fault", ["loop", "dir", "mode0", "healthy"])
def test_status_fails_on_an_unreadable_answer_beside_a_live_claim(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    marker: str,
    fault: str,
) -> None:
    """A listed answer makes `live_claims` skip its claim.

    The marker pass must report an unreadable answer, or the live claim would
    go uncounted.
    """
    if fault == "mode0" and os.geteuid() == 0:
        pytest.skip("root reads mode 0 files")
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "handle").unlink()
    (attempt / "submitting").write_text(
        f"{os.uname().nodename} {os.getpid()} {_started(os.getpid())}\n"
    )
    path = attempt / marker
    if fault == "loop":
        path.symlink_to(path.name)
    elif fault == "dir":
        path.mkdir()
    else:
        path.write_text("1001\n" if marker == "handle" else "1\n")
        if fault == "mode0":
            path.chmod(0)
    try:
        result = _status(capsys)
    finally:
        if fault == "mode0":
            path.chmod(0o644)
    if fault == "healthy":
        code, doc = result
        assert code == 0, doc
        assert doc["jobs"][0]["state"] != "planned", doc["jobs"][0]
    else:
        _assert_remote_read_error(result, "status", path)


@pytest.mark.parametrize("fault", [False, True], ids=["healthy", "reader-exits"])
def test_status_rejects_an_interrupted_tail_stamp_scan(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    step_lines: dict[str, list[bytes]],
    fault: bool,
) -> None:
    """If the stamp reader dies on its second attempt, its partial list cannot pass."""
    first = _seed_remote(tmp_path, queue=None)
    for n in range(1, 4):
        attempt = first.with_name(str(n))
        attempt.mkdir(exist_ok=True)
        (attempt / "log").write_text(f"attempt {n}\n")
    if fault:

        def kill_second(script: str) -> str:
            point = "was='' h='' r=-\n"
            assert script.count(point) == 1
            return script.replace(
                point,
                '      seen=$((${seen:-0} + 1)); [ "$seen" -ne 2 ] || exit 143\n'
                + point,
            )

        _patch_campaign_script(monkeypatch, "status.sh", kill_second)
    result = _status(capsys)
    if fault:
        _assert_remote_read_error(result, "status", first.parents[4])
    else:
        assert result[0] == 0
        assert sorted(
            line for line in step_lines["status"] if line.startswith(b"stale ")
        ) == [f"stale {CANARY_ID} {n} -".encode() for n in range(1, 4)]


@pytest.mark.parametrize("name", ["log", "log.tail"])
@pytest.mark.parametrize("fault", [False, True], ids=["healthy", "loop"])
def test_status_a_lost_tail_stat_requests_another_fetch(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    step_lines: dict[str, list[bytes]],
    name: str,
    fault: bool,
) -> None:
    """A lost stat cannot hide an older attempt with a log or a fetched tail."""
    older = _seed_remote(tmp_path, queue=None)
    newest = older.with_name("2")
    newest.mkdir()
    (newest / "exit_code").write_text("0\n")
    here = tmp_path / DIR / "canary" / "jobs" / CANARY_ID / "attempts" / "1"
    here.mkdir(parents=True, exist_ok=True)
    if name == "log.tail":
        (older / "exit_code").write_text("1\n")
        (here / "exit_code").write_text("1\n")
    log = b"hello\n"
    tail = b"ranks_started 0\n" + log
    (older / "log").write_bytes(log)
    (older / "log.tail").write_bytes(tail)
    (here / "log.tail").write_bytes(tail)
    cksum = subprocess.check_output(["cksum"], input=tail).strip()
    stamp = str(len(log)).encode() + b" " + cksum
    (older / "log.tail.stamp").write_bytes(stamp + b"\n")
    if fault:
        _loop_after(monkeypatch, "status.sh", '  markers "$R"\n', older / name)

    code, doc = _status(capsys)
    assert code == 0, doc
    job = doc["jobs"][0]
    tails = [
        line
        for line in step_lines["status"]
        if line.startswith((b"stale ", b"tailed "))
    ]
    suffix = f" {CANARY_ID} 1 -".encode()
    if fault:
        assert tails == [b"stale" + suffix]
        assert (job["incomplete"], doc["next"]["argv"][2]) == ("older_attempt", "fetch")
    else:
        assert tails == [b"tailed" + suffix + b" " + stamp]
        assert job["incomplete"] is None


@pytest.mark.parametrize("case", ["eacces", "dir"])
def test_status_names_the_record_when_its_stat_fails(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    step_lines: dict[str, list[bytes]],
    case: str,
) -> None:
    """A tail still names the record to fetch when its stat gets EACCES.

    A dir of the record's name is named by no tail, since fetch never lists it.
    """
    if case == "eacces" and os.geteuid() == 0:
        pytest.skip("root can enter the records dir")
    attempt = _seed_remote(tmp_path, queue=None)
    records = attempt.parents[3] / "records"
    records.mkdir()
    record = records / "result.json"
    if case == "dir":
        record.mkdir()
    else:
        record.touch()
    (attempt / "exit_code").write_text("1\n")
    (attempt / "log.tail").write_text(f"ranks_started 0\n{record}\n")
    if case == "eacces":
        records.chmod(0)
    try:
        code, doc = _status(capsys)
    finally:
        records.chmod(0o755)
    assert code == 0, doc
    named = record.name if case == "eacces" else "-"
    assert [line for line in step_lines["status"] if line.startswith(b"stale ")] == [
        f"stale {CANARY_ID} 1 {named}".encode()
    ]


@pytest.mark.parametrize("empty", [False, True], ids=["unreadable", "empty-log-gone"])
def test_status_checks_the_first_read_of_a_stamped_tail(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    step_lines: dict[str, list[bytes]],
    empty: bool,
) -> None:
    """A matching stamp cannot vouch for a lost read, but an empty tail can pass."""
    if not empty and os.geteuid() == 0:
        pytest.skip("root can read the tail")
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "exit_code").write_text("1\n")
    tail = attempt / "log.tail"
    content = b"" if empty else b"ranks_started 0\nhello\n"
    tail.write_bytes(content)
    size = b"-"
    if not empty:
        log = b"hello\n"
        (attempt / "log").write_bytes(log)
        size = str(len(log)).encode()
    stamp = size + b" " + subprocess.check_output(["cksum"], input=content).strip()
    (attempt / "log.tail.stamp").write_bytes(stamp + b"\n")
    if not empty:
        tail.chmod(0)
    try:
        code, doc = _status(capsys)
    finally:
        tail.chmod(0o644)
    assert code == 0, doc
    suffix = f" {CANARY_ID} 1 -".encode()
    assert [
        line
        for line in step_lines["status"]
        if line.startswith((b"stale ", b"tailed "))
    ] == [b"tailed" + suffix + b" " + stamp if empty else b"stale" + suffix]


def test_status_stale_tails_does_not_probe_absent_log_paths(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    step_lines: dict[str, list[bytes]],
) -> None:
    """The poll lists one started attempt as stale without probing missing logs."""
    attempt = _seed_remote(tmp_path)
    remote = attempt.parents[4]
    (remote / "jobs").mkdir()
    for i in range(2, 52):
        attempt.with_name(str(i)).mkdir()
    (attempt / "started").write_text("1001\n")
    counter = tmp_path / "absent-calls"
    counter.touch()

    def count_log_probes(script: str) -> str:
        return script.replace("prism_absent() {", "real_absent() {", 1) + (
            f'\nprism_absent() {{\n  if [ "$PWD" = {shlex.quote(str(remote))} ]; then\n'
            f'    printf "%s\\n" "$1" >>{shlex.quote(str(counter))}\n'
            '  fi\n  real_absent "$1"\n}\n'
        )

    _patch_campaign_script(monkeypatch, "workdir.sh", count_log_probes)
    code, doc = _status(capsys)
    assert code == 0, doc
    assert [
        line
        for line in step_lines["status"]
        if line.startswith((b"stale ", b"tailed "))
    ] == [f"stale {CANARY_ID} 1 -".encode()]
    assert counter.read_text() == ""


def _count_forking_attempt_probes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Path:
    """Log attempt paths for which prism_absent has to run ls."""
    counter = tmp_path / "absent-calls"
    counter.touch()

    def count_probes(script: str) -> str:
        return script.replace("prism_absent() {", "real_absent() {", 1) + (
            "\nprism_absent() {\n  case $1 in (*/attempts/*)\n"
            '    if [ ! -e "$1" ] && [ ! -h "$1" ]; then\n'
            f'      printf "%s\\n" "$1" >>{shlex.quote(str(counter))}\n'
            '    fi ;;\n  esac\n  real_absent "$1"\n}\n'
        )

    _patch_campaign_script(monkeypatch, "workdir.sh", count_probes)
    return counter


def test_status_live_claims_do_not_probe_absent_answers(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Answered claims need no ls for the answer markers they lack."""
    first = _seed_remote(tmp_path, queue=None)
    (first / "handle").unlink()
    for start, marker, value in (
        (1, "refused", "scheduler refused"),
        (31, "handle", "1001"),
        (61, "exit_code", "1"),
    ):
        for n in range(start, start + 30):
            attempt = first.with_name(str(n))
            attempt.mkdir(exist_ok=True)
            (attempt / "submitting").write_text("login 1 1\n")
            (attempt / marker).write_text(f"{value}\n")
    counter = _count_forking_attempt_probes(monkeypatch, tmp_path)
    code, doc = _status(capsys)
    assert code == 0, doc
    assert counter.read_text() == ""


@_SLOW
@pytest.mark.parametrize("fault", [False, True], ids=["empty", "loop"])
def test_submit_refusal_keeps_owner_if_attempt_walk_fails(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: bool,
) -> None:
    """Plant an unlistable jobs root with an attempt at scheduler preflight.

    The refusal reaches release after the plant. The same refusal without an
    attempt or a listing fault frees the new owner. Staging can take over 2 s.
    """
    remote = tmp_path / "w" / "campaigns" / "q1"
    jobs = remote / "jobs"
    monkeypatch.setenv("FAKE_TESTONLY_ERR", "invalid partition")
    if fault:
        _patch_campaign_script(
            monkeypatch,
            "submit.sh",
            lambda script: script.replace(
                "    err=$(prism_preflight",
                f'    mkdir -p "{jobs}/{PLAN_IDS[0]}/attempts/1"\n'
                f'    mv "{jobs}" "{jobs}.saved" && ln -s jobs "{jobs}"\n'
                "    err=$(prism_preflight",
            ),
        )
    code, doc = _submit(capsys)
    assert (code, doc["error"]["details"]) == (
        2,
        [{"loc": "launch", "msg": "sbatch: error: invalid partition"}],
    )
    assert (remote / "owner").is_file() == fault
    assert not (fake / "sbatch.count").exists()


@pytest.mark.parametrize("site", ["submit-digest", "submit-manifest", "status"])
@pytest.mark.parametrize("case", ["loop", "absent", "window", "healthy"])
@_SLOW
def test_bundle_ready_stat_and_grep_window(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    site: str,
    case: str,
) -> None:
    """Exercise READY's three grep sites with a link loop or a late publication.

    The manifest grep stub removes READY after the digest check. In the window
    case the absence wrapper publishes a file after the first grep missed it.
    Submits that reach staging can take over 2 s.
    """
    step = "status" if site == "status" else "submit"
    bundle = tmp_path / "w" / "prism" / DIGEST
    ready = bundle / "READY"
    bundle.mkdir(parents=True)
    if step == "status":
        attempt = _seed_remote(tmp_path)
        local = tmp_path / DIR / "campaign.json"
        pinned = load_campaign(local.parent).model_copy(
            update={
                "deploy": CampaignDeploy(version=prism_bench.__version__, digest=DIGEST)
            }
        )
        write_campaign(pinned, local)
        (attempt.parents[4] / "owner").write_text(
            f"{NONCE} {PLAN_SHA256} {source_digest()} {DIGEST}\n"
        )
    else:
        _write_site(tmp_path, install={"platforms": ["cp312-x86_64-glibc"]})
        monkeypatch.setattr(campaign_module, "deployed_digest", lambda *_: DIGEST)
        _stub(bundle / "bin", "prism", f'exec "{PRISM}" "$@"\n')
    digest_line = f'{{"digest": "{DIGEST}"}}\n'
    manifest_line = f'{{"digest": "{DIGEST}", "manifest": "SHA256SUMS"}}\n'
    if site == "submit-manifest":
        if shutil.which("sha256sum") is None:
            shasum = shutil.which("shasum")
            assert shasum is not None
            _on_path(
                tmp_path,
                monkeypatch,
                "sha256sum",
                f'exec {shlex.quote(shasum)} -a 256 "$@"',
            )
        ready.write_text(manifest_line)
        # The manifest path succeeds. The legacy fallback would fail schema record.
        _stub(
            bundle / "bin",
            "prism",
            f'[ "$1 $2" != "schema record" ] || exit 3\nexec "{PRISM}" "$@"\n',
        )
        checksum = hashlib.sha256((bundle / "bin" / "prism").read_bytes()).hexdigest()
        (bundle / "SHA256SUMS").write_text(f"{checksum}  bin/prism\n")
        if case != "healthy":
            path = shlex.quote(str(ready))
            gate = shlex.quote(str(tmp_path / "grep-ran"))
            link = f"ln -s READY {path}\n" if case == "loop" else ""
            grep = shutil.which("grep")
            assert grep is not None
            _on_grep(
                tmp_path,
                monkeypatch,
                ready,
                '"manifest": "SHA256SUMS"',
                f"if [ ! -f {gate} ]; then\n"
                f"  : >{gate}\n  rm -f {path}\n{link}  exit 2\nfi\n"
                f'exec {shlex.quote(grep)} "$@"',
            )
    elif case == "loop":
        ready.symlink_to("READY")
    elif case == "healthy":
        ready.write_text(digest_line)
    if case == "window":
        path = shlex.quote(str(ready))
        line = shlex.quote(manifest_line if site == "submit-manifest" else digest_line)
        _patch_campaign_script(
            monkeypatch,
            "workdir.sh",
            lambda script: (
                script.replace("prism_absent() {", "real_absent() {", 1)
                + f'\nprism_absent() {{\n  if [ "$1" = {path} ]; then\n'
                f'    printf %s {line} >"$1" || exit 1\n'
                '  fi\n  real_absent "$1"\n}\n'
            ),
        )
    result = _status(capsys) if step == "status" else _submit(capsys)
    code, doc = result
    if case == "loop":
        _assert_remote_read_error(result, step, ready)
    elif step == "status":
        assert (code, doc["next"]["argv"][2]) == (
            0,
            "deploy" if case == "absent" else "status",
        )
    elif case == "absent":
        msg = "is damaged" if site == "submit-manifest" else "is not deployed"
        want = f"bundle {DIGEST} {msg}"
        assert (code, doc["error"]["kind"]) == (3, "missing_dependency")
        assert doc["error"]["details"][0]["msg"].startswith(want)
    else:
        assert (code, doc["submitted"]) == (
            0,
            [{"job_id": CANARY_ID, "role": "canary", "attempt": 1, "handle": "1001"}],
        )


@_SLOW
@pytest.mark.parametrize("case", ["unreadable", "absent", "healthy"])
def test_later_submit_reads_launch_before_claim(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """A fetched canary leads to a submit without preflight.

    Remove the staged launch script or deny its read just before check_dirs.
    The fake scheduler would accept the unreadable script. The two steps
    through the fake scheduler can take over 2 s.
    """
    if case == "unreadable" and os.geteuid() == 0:
        pytest.skip("root can read a file at mode 000")
    attempt = _seed_remote(tmp_path)
    _fetch_canary(tmp_path, monkeypatch)
    job = attempt.parents[4] / "jobs" / PLAN_IDS[0]
    launch = job / "launch.sh"
    if case != "healthy":
        path = shlex.quote(str(launch))
        plant = f"rm -f {path}" if case == "absent" else f"chmod 000 {path}"
        _patch_campaign_script(
            monkeypatch,
            "submit.sh",
            lambda script: script.replace(
                '  check_dirs "$@"', f'  {plant} || exit 1\n  check_dirs "$@"'
            ),
        )
    result = _submit(capsys, "--only", PLAN_IDS[0])
    code, doc = result
    if case == "unreadable":
        _assert_remote_read_error(result, "submit", launch)
    elif case == "absent":
        msg = (
            f"the login node expanded no job {PLAN_IDS[0]}; its PRISM expands this plan "
            "differently"
        )
        assert (code, doc["error"]["details"]) == (2, [{"loc": "plan", "msg": msg}])
    else:
        assert (code, doc["submitted"]) == (
            0,
            [{"job_id": PLAN_IDS[0], "role": "plan", "attempt": 1, "handle": "1001"}],
        )
    assert (job / "attempts").exists() == (case == "healthy")
    assert (fake / "sbatch.count").exists() == (case == "healthy")


@pytest.mark.parametrize("where", ["markers", "live", "stale", "campaigns", "cancel"])
@pytest.mark.parametrize("fault", [False, True], ids=["healthy", "unread"])
def test_attempt_walk_reports_unread_root(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    where: str,
    fault: bool,
) -> None:
    """A link loop hides a jobs root from each of the read-only walks.

    Plant just before each status walk to exercise it in isolation.
    For cancel, find reports a read error in an enterable attempts dir after
    the pre-cancel poll. That fault gets past the check on the path to the dir.
    """
    attempt = _seed_remote(tmp_path)
    root = attempt.parent if where == "cancel" else attempt.parents[2]
    saved = root.with_name("saved")
    points = {
        "markers": '  markers "$R"',
        "live": '  live=$(live_claims "$R")',
        "stale": '  stale_tails "$R"',
    }
    command = "status" if where in points else where
    if fault and where in points:
        point = points[where]
        _patch_campaign_script(
            monkeypatch,
            "status.sh",
            lambda script: script.replace(
                point,
                f'mv "{root}" "{saved}" && ln -s "{root.name}" "{root}"\n'
                f'{point}\nrm "{root}" && mv "{saved}" "{root}"',
            ),
        )
    elif fault and where == "cancel":
        _fail_find_in(tmp_path, monkeypatch, root)
    elif fault:
        root.rename(saved)
        root.symlink_to(root.name)

    target = ["--site", "site.yaml"] if where == "campaigns" else ["--campaign", DIR]
    code = cli.main(["remote", command, *target, "--json"])
    doc = json.loads(capsys.readouterr().out)
    if fault:
        _assert_remote_read_error((code, doc), command, root)
    else:
        assert code == 0, doc
        if where == "campaigns":
            assert doc["campaigns"][0]["counts"]["submitted"] == 1
        elif where == "cancel":
            assert (attempt / "cancel").is_file()
            assert (fake / "scancel.argv").read_text() == "1001\n"
        else:
            assert doc["jobs"][0]["state"] == "submitted"
    if fault and where == "cancel":
        assert not (attempt / "cancel").exists()
        assert not (fake / "scancel.argv").exists()


@pytest.mark.parametrize("fault", [False, True], ids=["healthy", "loop"])
def test_listed_marker_must_be_readable(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], fault: bool
) -> None:
    """The walk lists exit_code even when following that marker would loop."""
    path = _seed_remote(tmp_path, queue=None) / "exit_code"
    if fault:
        path.symlink_to(path.name)
        _assert_remote_read_error(_status(capsys), "status", path)
    else:
        path.write_text("3\n")
        code, doc = _status(capsys)
        assert (code, doc["jobs"][0]["state"]) == (0, "failed")


@pytest.mark.parametrize("case", ["one-error", "one-stderr", "persistent", "healthy"])
def test_attempt_walk_retries_a_marker_rename(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """A find stub renames exit_code.tmp and reports the vanished name once.

    Limit the plant to the marker walk after the queue read. The retry sees
    the new marker, even if the first find exited zero with a diagnostic.
    Two failed walks give the root error. An already published marker works
    with an unmodified find.
    """
    attempt = _seed_remote(tmp_path, queue=None)
    root = attempt.parents[2]
    (attempt / ("exit_code" if case == "healthy" else "exit_code.tmp")).write_text(
        "3\n"
    )
    if case != "healthy":
        log = tmp_path / "find-ran"
        mv = (
            f'[ ! -f "{attempt}/exit_code.tmp" ] || '
            f'mv "{attempt}/exit_code.tmp" "{attempt}/exit_code"'
        )
        guard = "true" if case == "persistent" else f'[ ! -f "{log}" ]'
        rc = 0 if case == "one-stderr" else 1
        diagnostic = (
            "printf '\\n' >&2"
            if case == "one-stderr"
            else "echo 'find: exit_code.tmp: No such file or directory' >&2"
        )
        _patch_campaign_script(
            monkeypatch,
            "status.sh",
            lambda script: script.replace(
                '  markers "$R"',
                "  find() {\n"
                f'    if [ "$(pwd -P)" = "{root.resolve()}" ] && {guard}; then\n'
                f'      {mv}\n      : >"{log}"\n'
                f"      {diagnostic}\n"
                f"      return {rc}\n"
                '    fi\n    command find "$@"\n  }\n  markers "$R"',
            ),
        )
    code, doc = _status(capsys)
    if case == "persistent":
        _assert_remote_read_error((code, doc), "status", root)
    else:
        assert (code, doc["jobs"][0]["state"]) == (0, "failed")


@_SLOW
def test_status_polls_during_attempt_publication(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Poll while another process creates attempts and renames temp markers.

    Four status commands can take over 2 s. Stop the publisher when they end,
    or after its deadline, so neither process depends on an unbounded wait.
    """
    attempt = _seed_remote(tmp_path)
    body = """
import sys, time
from pathlib import Path

root = Path(sys.argv[1])
deadline = time.monotonic() + 30
n = 2
while time.monotonic() < deadline:
    attempt = root / str(n)
    attempt.mkdir()
    temp = attempt / 'fenced.tmp'
    temp.write_text('1\\n')
    temp.rename(attempt / 'fenced')
    if n == 2:
        print('publishing', flush=True)
    n += 1
    time.sleep(.01)
"""
    with subprocess.Popen(
        [sys.executable, "-c", body, str(attempt.parent)],
        stdout=subprocess.PIPE,
        text=True,
    ) as writer:
        try:
            assert writer.stdout is not None
            assert writer.stdout.readline() == "publishing\n"
            for _ in range(4):
                code, doc = _status(capsys)
                assert code == 0, doc
            assert (attempt.parent / "3" / "fenced").is_file()
        finally:
            writer.terminate()


@pytest.mark.parametrize("window", [False, True], ids=["healthy", "window"])
def test_status_walk_continues_into_dir_created_during_check(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    window: bool,
) -> None:
    """Restore the campaign in prism_absent after the path check misses it.

    Status goes on to read the restored attempt and report the queued job.
    """
    attempt = _seed_remote(tmp_path)
    campaign = attempt.parents[4]
    if window:
        saved = campaign.with_name("saved")
        campaign.rename(saved)
        path, backup = map(shlex.quote, map(str, (campaign, saved)))
        _patch_campaign_script(
            monkeypatch,
            "workdir.sh",
            lambda script: (
                script.replace("prism_absent() {", "real_absent() {", 1)
                + f'\nprism_absent() {{\n  if [ "$1" = {path} ]; then\n'
                f'    mv {backup} "$1" || exit 1\n'
                '  fi\n  real_absent "$1"\n}\n'
            ),
        )
    code, doc = _status(capsys)
    assert code == 0, doc
    job = doc["jobs"][0]
    assert (job["state"], job["handle"]) == ("submitted", "1001")
