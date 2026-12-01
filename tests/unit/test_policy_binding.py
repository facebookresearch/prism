# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A saved CPU policy reading counts only when it binds to the rank's node, its
cgroup, the configured collector, and its work window on one clock, through
`prism report --plan`. A reading that does not leaves the allocation unknown,
so a `baseline_target` criterion stays inconclusive and the report exits 5."""

import contextlib
import hashlib
import io
import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from support.records import T0, make_phase, make_record
from test_summary import NO_QUOTA, agent_doc

from prism_bench.cli import main
from prism_bench.evidence import with_cpu_policy
from prism_bench.plan import QualificationPlan, expand
from prism_bench.record import SideFile
from prism_bench.remote.campaign import Campaign, CampaignDeploy, write_campaign
from prism_bench.remote.policy import PolicyReading

SECOND = 10**9
SEC = timedelta(seconds=1)
INODE = 4026532451
COLLECTOR = ["/opt/site/bin/read-cpu-policy", "{node}"]
QUOTA_8 = "800000 100000"
HIDDEN = (
    "effective_cpus at most 112 CPUs "
    "(configured allocation hidden above the namespace root)"
)
UNVERIFIED = "collector unverified without --site"
HINT = (
    "; to decide it, run where every cgroup limit is visible, on bare metal or in "
    "a container that shares the host's cgroup namespace, or configure a "
    "cpu_policy collector and give its site profile to prism report as --site "
    "(docs/remote.md#cpu-policy)"
)
PLAN = {
    "schema": "prism.plan/v1",
    "name": "policy",
    "intent": "agents a vs b",
    "targets": {"a": "/mnt/a", "b": "/mnt/b"},
    "jobs": [
        {
            "name": "s",
            "scenario": "agent.session",
            "target": "a",
            "ranks": 1,
            "repeat": 3,
            "params": {"agents_per_rank": 8, "iterations": 30000},
        }
    ],
    "criteria": [
        {
            "job": "s",
            "phase": "steady",
            "metric": "ops_per_s",
            "aggregate": "median",
            "op": ">=",
            "value": 1.5,
            "unit": "ratio",
            "baseline_target": "b",
        }
    ],
}
SITE = """schema: prism.site/v1
name: policy
scheduler: local
mounts: {a: /mnt/a, b: /mnt/b}
launch: {command: "{bin} launch --ranks {ranks} -- {prism}", ranks_per_node: null}
cache_drop: null
access: {via: local, workdir: ~/prism-work}
limits: {max_nodes: 1, max_job_minutes: 60, max_node_hours: 24}
"""

Doc = dict[str, Any]


def level(path: str, quota: str | None, cpuset: str = "0-111") -> Doc:
    """One level of a `prism.cpu_policy/v1` document with no burst, its
    `cpu.max` `quota`, none when None, and its `cpuset.cpus.effective`."""

    def file(text: str | None) -> Doc:
        return {"exists": text is not None, "text": text}

    return {
        "path": path,
        "shared": False,
        "cpu.max": file(quota),
        "cpu.max.burst": file(None if quota is None else "0"),
        "cpuset.cpus.effective": file(cpuset),
        "cpu.weight": file(None if quota is None else "100"),
    }


def reading(
    job: str,
    when: str,
    start: datetime,
    end: datetime,
    attempt: int = 1,
    node: str = "h0",
) -> Doc:
    """The `prism.cpu_policy_reading/v1` of host `node` for `job` and `attempt`,
    whose document saw a pod slice with an 8-CPU quota above the job's
    container scope, read from `start` to `end`."""
    doc = {
        "schema": "prism.cpu_policy/v1",
        "node": node,
        "read_from": start.isoformat(),
        "read_to": end.isoformat(),
        "identity": {"container": "ctr1"},
        "levels": [
            level("/", None),
            level("/pods.slice", "max 100000"),
            level("/pods.slice/pod1.slice", QUOTA_8),
            level("/pods.slice/pod1.slice/ctr1.scope", "max 100000"),
        ],
        "root_inode": INODE,
    }
    digest = hashlib.sha256(json.dumps(COLLECTOR).encode()).hexdigest()
    return {
        "schema": "prism.cpu_policy_reading/v1",
        "job_id": job,
        "attempt": attempt,
        "node": node,
        "when": when,
        "argv_sha256": digest,
        "started_at": start.isoformat(),
        "finished_at": end.isoformat(),
        "outcome": "ok",
        "detail": None,
        "doc": doc,
    }


Edit = Callable[[Doc, Doc], None]


def keep(first: Doc, last: Doc) -> None:
    pass


@dataclass(frozen=True)
class Side:
    """How target b's repeats ran and what their saved readings hold. Each
    steady phase runs 60 s with skew bound `skew_ns`, the record bounds node
    0's wall clock to `clock` from its own, unbounded when None, and the rank
    records `inode` as its namespace root's `cgroup_root_inode`, none when
    None. The first reading ends `first_us` before the phase's `started_at`
    and the last one begins `last_us` after its end, `started_at` plus
    `wall_ns`. `edit` changes the first and last reading of each repeat,
    `moved` stores each under the dir of another job, `retry_us` adds an
    attempt 2 whose first reading begins that long after the phase's end, and
    `site` passes `--site`."""

    skew_ns: int = 1_000_000
    clock: tuple[int, int] | None = (0, 0)
    inode: int | None = INODE
    first_us: int = 1_000
    last_us: int = 1_000
    edit: Edit = keep
    moved: bool = False
    retry_us: int | None = None
    site: bool = True


def write(tmp_path: Path, side: Side) -> list[str]:
    """Write the plan's records and their saved readings under `tmp_path` and
    return the argv of `prism report`. Target a's repeats ran 2700 steps per
    agent and target b's 1350, each inside a cgroup namespace whose host
    readings give 8 CPUs, so each side's allocation is 8 CPUs when b's readings
    count."""
    (tmp_path / "plan.json").write_text(json.dumps(PLAN))
    site = tmp_path / "site.yaml"
    site.write_text(f"{SITE}cpu_policy: {{collector: {json.dumps(COLLECTOR)}}}\n")
    recs, policy = tmp_path / "records", tmp_path / "policy"
    recs.mkdir()
    for i, p in enumerate(expand(QualificationPlan.model_validate(PLAN))):
        b = p.target == "b"
        start = T0 + timedelta(minutes=10 * i)
        run_id = f"agent.session-{start:%Y%m%dT%H%M%SZ}-0000000{i}"
        steps = 1350 if b else 2700
        doc = agent_doc([steps] * 8, NO_QUOTA)
        doc["cpu"] |= {
            "cpu_max_ancestors": [NO_QUOTA, None],
            "cgroup": "0::/job/task",
            "cgroup_ns_root": True,
        }
        inode = side.inode if b else INODE
        if inode is not None:
            doc["cpu"]["cgroup_root_inode"] = inode
        raw = json.dumps(doc).encode()
        path = f"{run_id}-agent/r0-steady.json"
        (recs / f"{run_id}-agent").mkdir()
        (recs / path).write_bytes(raw)
        skew = side.skew_ns if b else 0
        phase = make_phase(
            [(0, 60 * SECOND, 0, steps * 8)],
            name="steady",
            started_at=start,
            skew_bound_ns=skew,
        )
        r = make_record(
            phase,
            scenario="agent.session",
            job_id=p.spec.job_id,
            run_id=run_id,
            params={"agents_per_rank": 8, "iterations": 30000},
            started_at=start,
            path=f"/mnt/{p.target}",
        )
        clock = side.clock if b else (0, 0)
        timing = r.timing.model_copy(
            update={"node_clock_ns": None if clock is None else [clock]}
        )
        digest = hashlib.sha256(raw).hexdigest()
        side_file = SideFile(path=path, kind="raw", sha256=digest)
        r = r.model_copy(update={"side_files": [side_file], "timing": timing})
        (recs / f"{run_id}.json").write_text(r.model_dump_json())
        first_us, last_us = (side.first_us, side.last_us) if b else (1_000, 1_000)
        until = start - timedelta(microseconds=first_us)
        after = start + timedelta(seconds=60, microseconds=last_us)
        first = reading(p.spec.job_id, "first", until - 2 * SEC, until)
        last = reading(p.spec.job_id, "last", after, after + SEC)
        if b:
            side.edit(first, last)
        job = f"{p.spec.job_id}-other" if b and side.moved else p.spec.job_id
        found = [first, last]
        if b and side.retry_us is not None:
            began = start + timedelta(seconds=60, microseconds=side.retry_us)
            ended = began + timedelta(minutes=2)
            found.append(reading(job, "first", began, began + SEC, 2))
            found.append(reading(job, "last", ended, ended + SEC, 2))
        for r_doc in found:
            name = f"{r_doc['attempt']}-{r_doc['when']}.json"
            home = policy / job / "h0" / name
            home.parent.mkdir(parents=True, exist_ok=True)
            home.write_text(json.dumps(r_doc))
    argv = ["report", "--plan", str(tmp_path / "plan.json")]
    argv += ["--out", str(tmp_path / "out"), "--policy", str(policy)]
    if side.site:
        argv += ["--site", str(site)]
    return [*argv, *map(str, sorted(recs.glob("*.json")))]


def doc_node(first: Doc, last: Doc) -> None:
    first["doc"]["node"] = last["doc"]["node"] = "h9"


def kept_invalid(first: Doc, last: Doc) -> None:
    """Both readings as status keeps a collector's output that names node h9:
    `invalid`, with the reason and no document."""
    for r in (first, last):
        r |= {"outcome": "invalid", "detail": "node is not h0", "doc": None}


def first_argv(first: Doc, last: Doc) -> None:
    first["argv_sha256"] = "0" * 64


def other_container(first: Doc, last: Doc) -> None:
    """Both readings are of another pod's container: another chain and inode,
    the same quotas, and as many CPUs in its cpuset as the rank's."""
    for r in (first, last):
        r["doc"]["root_inode"] = INODE + 1
        r["doc"]["identity"] = {"container": "ctr9"}
        r["doc"]["levels"][2]["path"] = "/pods.slice/pod9.slice"
        scope = r["doc"]["levels"][3]
        scope["path"] = "/pods.slice/pod9.slice/ctr9.scope"
        scope["cpuset.cpus.effective"]["text"] = "112-223"


def other_argv(first: Doc, last: Doc) -> None:
    last["argv_sha256"] = "0" * 64


def unknown(reason: str) -> tuple[int, str, list[str]]:
    return 5, "inconclusive", [f"cpu_policy {reason}", HIDDEN]


CASES: dict[str, tuple[Side, tuple[int, str, list[str]]]] = {
    "readings bracket the skew-widened window, site collector": (
        Side(),
        (0, "pass", []),
    ),
    "no --site: the collector is unverified": (
        Side(site=False),
        (5, "inconclusive", [UNVERIFIED, HIDDEN]),
    ),
    "saved document of node h9 under the envelope of h0": (
        Side(edit=doc_node),
        unknown("output invalid"),
    ),
    "collector printed node h9, kept invalid when collected": (
        Side(edit=kept_invalid),
        unknown("output invalid"),
    ),
    "saved readings under another job's dir": (
        Side(moved=True),
        (5, "inconclusive", [HIDDEN]),
    ),
    "last reading 500 us after wall end, inside the 1 ms skew bound": (
        Side(last_us=500),
        unknown("not bracketed"),
    ),
    "first reading ends 500 us before start, inside the 1 ms skew bound": (
        Side(first_us=500),
        unknown("not bracketed"),
    ),
    "node clock up to 2 ms ahead of the record's": (
        Side(clock=(0, 2_000_000)),
        unknown("not bracketed"),
    ),
    "node clock up to 2 ms ahead, readings 3 ms out": (
        Side(clock=(0, 2_000_000), last_us=3_000),
        (0, "pass", []),
    ),
    "attempt 2 began 500 us after wall end, inside the skew bound": (
        Side(retry_us=500),
        unknown("not bracketed"),
    ),
    "attempt 2 began 2 ms after wall end, outside the skew bound": (
        Side(retry_us=2_000),
        (0, "pass", []),
    ),
    "attempt 2 began 2 ms after wall end on a node clock up to 2 ms ahead": (
        Side(clock=(0, 2_000_000), last_us=3_000, retry_us=2_000),
        unknown("not bracketed"),
    ),
    "node clock up to 2 ms behind the record's": (
        Side(clock=(-2_000_000, 0)),
        unknown("not bracketed"),
    ),
    "node clock pair with its least above its greatest": (
        Side(clock=(1_000_000, -1_000_000)),
        unknown("clock unbounded"),
    ),
    "record bounds no node clock": (
        Side(clock=None),
        unknown("clock unbounded"),
    ),
    "another container's chain, equal cpuset count": (
        Side(edit=other_container),
        unknown("cgroup not bound"),
    ),
    "rank recorded no namespace root inode": (
        Side(inode=None),
        unknown("cgroup not bound"),
    ),
    "argv digest of another collector than the site's": (
        Side(edit=other_argv),
        unknown("collector mismatch"),
    ),
    "first reading's argv digest of another collector than the site's": (
        Side(edit=first_argv),
        unknown("collector mismatch"),
    ),
}
"""Each case: how target b ran, and the report's exit code, the criterion's
verdict, and the caveats of each of b's steady cells."""


@pytest.mark.parametrize("case", list(CASES))
def test_policy_reading_binds_to_node_cgroup_collector_and_window(
    tmp_path: Path, case: str
) -> None:
    """Target b's saved readings give its 8-CPU allocation only when every
    binding holds, and then a's twice-as-fast repeats pass the 1.5 ratio. Each
    failed binding leaves b's allocation unknown, its cell names the reason,
    and the criterion stays inconclusive with exit 5. Readings without
    `--site` bind to no collector the site configures, so they leave it
    unknown too, and the cell names the unverified collector."""
    side, (code, verdict, caveats) = CASES[case]
    argv = write(tmp_path, side)
    with contextlib.redirect_stdout(io.StringIO()):
        got = main(argv)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    (criterion,) = summary["criteria"]
    cells = [
        c["caveats"]
        for c in summary["cells"]
        if c["target_label"] == "b" and c["phase"] == "steady"
    ]
    assert (got, criterion["verdict"], cells) == (code, verdict, [caveats])
    if verdict == "pass":
        assert criterion["observed"] == 2.0
    else:
        reason = f"confounded clients: effective_cpus unknown{HINT}"
        assert criterion["reason"] == reason


def test_site_without_a_collector_matches_no_reading(tmp_path: Path) -> None:
    """A `--site` profile without `cpu_policy` configures no collector, so no
    saved reading's digest matches it."""
    argv = write(tmp_path, Side())
    (tmp_path / "site.yaml").write_text(SITE)
    with contextlib.redirect_stdout(io.StringIO()):
        got = main(argv)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    b = [c["caveats"] for c in summary["cells"] if c["target_label"] == "b"]
    assert (got, b) == (5, [["cpu_policy collector mismatch", HIDDEN]])


def test_campaign_report_checks_the_collector_of_its_site(tmp_path: Path) -> None:
    """`prism report --campaign` checks the readings in the campaign dir's
    `policy` dir against the collector of its `site.yaml`, so readings of
    another collector leave b's allocation unknown, not unverified."""
    write(tmp_path, Side(edit=other_argv))
    shutil.copy(tmp_path / "plan.json", tmp_path / "plan.yaml")
    campaign = Campaign(
        schema="prism.campaign/v1",
        name="policy",
        site=str(tmp_path / "site.yaml"),
        plan=str(tmp_path / "plan.yaml"),
        plan_sha256="ab" * 32,
        remote_dir="/w/campaigns/policy",
        deploy=CampaignDeploy(version="0.1.0", digest=None),
        max_job_minutes=60,
        jobs=[],
    )
    write_campaign(campaign, tmp_path / "campaign.json")
    out = tmp_path / "out"
    with contextlib.redirect_stdout(io.StringIO()):
        got = main(["report", "--campaign", str(tmp_path), "--out", str(out)])
    summary = json.loads((out / "summary.json").read_text())
    b = [c["caveats"] for c in summary["cells"] if c["target_label"] == "b"]
    assert (got, b) == (5, [["cpu_policy collector mismatch", HIDDEN]])


def test_campaign_dir_as_record_path_checks_its_own_collector(tmp_path: Path) -> None:
    """The campaign verdict uses its site collector. The report has no site,
    so its cells keep the caveats of an unverified collector."""
    write(tmp_path, Side())
    shutil.copy(tmp_path / "plan.json", tmp_path / "plan.yaml")
    campaign = Campaign(
        schema="prism.campaign/v1",
        name="policy",
        site=str(tmp_path / "site.yaml"),
        plan=str(tmp_path / "plan.yaml"),
        plan_sha256="ab" * 32,
        remote_dir="/w/campaigns/policy",
        deploy=CampaignDeploy(version="0.1.0", digest=None),
        max_job_minutes=60,
        jobs=[],
    )
    write_campaign(campaign, tmp_path / "campaign.json")
    out = tmp_path / "out"
    with contextlib.redirect_stdout(io.StringIO()):
        got = main(["report", str(tmp_path), "--out", str(out)])
    assert got == 0
    summary = json.loads((out / "summary.json").read_text())
    (row,) = summary["campaigns"]
    assert row["verdict"] == "pass"
    b = [
        c["caveats"]
        for c in summary["cells"]
        if c["target_label"] == "ext4:/mnt/b" and c["phase"] == "steady"
    ]
    assert b == [[UNVERIFIED, HIDDEN]]


def test_campaign_dir_joins_its_own_readings_after_a_copy_of_its_records(
    tmp_path: Path,
) -> None:
    """A campaign dir among RECORD paths joins its own saved readings to every record
    of its records dir when an earlier path names a copy of them. The report's cells
    read the copy, the first file of each run, which joins no reading."""
    directory = tmp_path / "c"
    directory.mkdir()
    write(directory, Side())
    shutil.copy(directory / "plan.json", directory / "plan.yaml")
    campaign = Campaign(
        schema="prism.campaign/v1",
        name="policy",
        site=str(directory / "site.yaml"),
        plan=str(directory / "plan.yaml"),
        plan_sha256="ab" * 32,
        remote_dir="/w/campaigns/policy",
        deploy=CampaignDeploy(version="0.1.0", digest=None),
        max_job_minutes=60,
        jobs=[],
    )
    write_campaign(campaign, directory / "campaign.json")
    copy = shutil.copytree(directory / "records", tmp_path / "copy")
    out = tmp_path / "out"
    with contextlib.redirect_stdout(io.StringIO()):
        got = main(["report", str(copy), str(directory), "--out", str(out)])
    assert got == 0
    summary = json.loads((out / "summary.json").read_text())
    (row,) = summary["campaigns"]
    assert (row["records"], row["verdict"]) == (6, "pass")
    b = [
        c["caveats"]
        for c in summary["cells"]
        if c["target_label"] == "ext4:/mnt/b" and c["phase"] == "steady"
    ]
    assert b == [[HIDDEN]]


def campaign_with_readings(directory: Path, nonce: str) -> Path:
    """Write the plan's records, their raw side files, and their saved readings under
    `directory`, as `write` does, with the plan as `plan.yaml` and a `campaign.json` of
    nonce `nonce`, and return `directory`."""
    directory.mkdir()
    write(directory, Side())
    shutil.copy(directory / "plan.json", directory / "plan.yaml")
    campaign = Campaign(
        schema="prism.campaign/v1",
        name=directory.name,
        nonce=nonce,
        site=str(directory / "site.yaml"),
        plan=str(directory / "plan.yaml"),
        plan_sha256="ab" * 32,
        remote_dir=f"/w/campaigns/{directory.name}",
        deploy=CampaignDeploy(version="0.1.0", digest=None),
        max_job_minutes=60,
        jobs=[],
    )
    write_campaign(campaign, directory / "campaign.json")
    return directory


def report_campaigns(
    argv: list[str], out: Path
) -> tuple[int, list[tuple[str, int, str]], list[str]]:
    """Run `prism report` with `argv` and `--out out`, and return its exit code, the
    name, records, and verdict of each `campaigns` row of its `summary.json`, and the
    lines it printed on stderr."""
    stderr = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
        code = main(["report", *argv, "--out", str(out)])
    summary = json.loads((out / "summary.json").read_text())
    rows = [(r["name"], r["records"], r["verdict"]) for r in summary["campaigns"]]
    return code, rows, stderr.getvalue().splitlines()


@pytest.mark.parametrize(
    "case",
    [
        "json-copy-first",
        "json-copy-last",
        "run-json-copy-first",
        "other-campaign-first",
        "campaign-flag",
    ],
)
def test_campaign_dir_reads_its_own_side_files_after_a_copy_without_them(
    tmp_path: Path, case: str
) -> None:
    """A campaign dir among RECORD or --run paths judges each run of its records dir on
    the raw side files beside its own record file, as it does alone, when an earlier
    path names a copy of the record without them."""
    directory = campaign_with_readings(tmp_path / "c", "1" * 16)
    records = sorted((directory / "records").glob("*.json"))
    first = records[0]
    copy = tmp_path / "copy"
    copy.mkdir()
    for record in records:
        shutil.copy(record, copy)

    if case == "other-campaign-first":
        other = campaign_with_readings(tmp_path / "d", "2" * 16)
        shutil.rmtree(other / "records")
        (other / "records").mkdir()
        shutil.copy(first, other / "records")
        argv = [str(other), str(directory)]
        expected = [("d", 1, "inconclusive"), ("c", 6, "pass")]
    else:
        argv = {
            "json-copy-first": [str(copy), str(directory)],
            "json-copy-last": [str(directory), str(copy)],
            "run-json-copy-first": ["--run", f"x={copy}", "--run", f"x={directory}"],
            "campaign-flag": ["--campaign", str(directory)],
        }[case]
        expected = [("c", 6, "pass")]
    code, rows, _ = report_campaigns(argv, tmp_path / "out")
    assert code == 0
    assert rows == expected


@pytest.mark.parametrize("case", ["full-first", "bare-first", "campaign-flag"])
def test_campaign_dir_without_its_side_files_reads_no_other_campaign_dirs(
    tmp_path: Path, case: str
) -> None:
    """A campaign dir whose records dir lost its raw side files reads as it does alone
    beside another campaign dir that holds the same runs with theirs, in either
    order."""
    full = campaign_with_readings(tmp_path / "full", "1" * 16)
    bare = campaign_with_readings(tmp_path / "bare", "2" * 16)
    for path in (bare / "records").iterdir():
        if path.is_dir():
            shutil.rmtree(path)
    argv, expected_code, expected_rows = {
        "full-first": (
            [str(full), str(bare)],
            0,
            [("full", 6, "pass"), ("bare", 6, "inconclusive")],
        ),
        "bare-first": (
            [str(bare), str(full)],
            0,
            [("bare", 6, "inconclusive"), ("full", 6, "pass")],
        ),
        "campaign-flag": (["--campaign", str(bare)], 5, [("bare", 6, "inconclusive")]),
    }[case]
    code, rows, _ = report_campaigns(argv, tmp_path / "out")
    assert code == expected_code
    assert rows == expected_rows


@pytest.mark.parametrize("case", ["alone", "json-copy-first", "campaign-flag"])
def test_campaign_dir_names_each_mismatched_side_file_of_its_records_once(
    tmp_path: Path, case: str
) -> None:
    """A raw side file of a campaign dir's records that does not match its listed sha256
    is named on stderr once, also when an earlier path names a copy of the record.
    Each side file that a job page links beside the copy, which lacks them, is then
    named as unreadable."""
    directory = campaign_with_readings(tmp_path / "c", "1" * 16)
    records = directory / "records"
    copy = tmp_path / "copy"
    copy.mkdir()
    for path in records.glob("*.json"):
        shutil.copy(path, copy)
    run_id = "agent.session-20261001T120000Z-00000000"
    record = records / f"{run_id}.json"
    side = records / f"{run_id}-agent" / "r0-steady.json"
    raw = bytearray(side.read_bytes())
    raw[-2] ^= 1
    side.write_bytes(raw)

    argv, expected_code = {
        "alone": ([str(directory)], 0),
        "json-copy-first": ([str(copy), str(directory)], 0),
        "campaign-flag": (["--campaign", str(directory)], 5),
    }[case]
    code, rows, lines = report_campaigns(argv, tmp_path / "out")
    assert code == expected_code
    assert rows == [("c", 6, "inconclusive")]
    warning = (
        f"prism report: {side} does not match the sha256 {record} lists; "
        "the report leaves it out"
    )
    copied = sorted(copy.glob("*.json")) if case == "json-copy-first" else []
    unread = [
        f"prism report: cannot read {copy / f'{path.stem}-agent' / 'r0-steady.json'}: "
        "No such file or directory; the report leaves it out"
        for path in copied
    ]
    assert lines == [warning, *unread]


MS = 1_000_000


@pytest.mark.parametrize(
    ("clocks", "reasons"),
    [
        ([(0, 0), (5 * MS, 5 * MS)], [None, None]),
        ([(0, 0)], ["clock unbounded"] * 2),
        ([(0, 0), (5 * MS, 5 * MS), (0, 0)], ["clock unbounded"] * 2),
        ([(0, 0), (6 * MS, 4 * MS)], ["clock unbounded"] * 2),
    ],
    ids=["own-node-clock", "one-pair-short", "one-pair-over", "reversed-pair"],
)
def test_each_rank_reads_its_own_node_clock(
    clocks: list[tuple[int, int]], reasons: list[str | None]
) -> None:
    """Two ranks on nodes h0 and h1, each in a cgroup namespace, and each
    node's collector reads 1 ms outside the work on its own wall clock, which
    on h1 runs 5 ms ahead of the record's. Each rank's readings bracket its
    work on its own node's clock, so both verdicts pass, while h1's readings
    on h0's clock would end 4 ms inside the work. A clock list without one
    pair per node, or with a pair whose least is above its greatest, bounds no
    node's clock."""
    phase = make_phase(
        [(0, 60 * SECOND, 0, 800), (1, 60 * SECOND, 0, 800)],
        name="steady",
        started_at=T0,
    )
    record = make_record(
        phase,
        scenario="agent.session",
        job_id="s",
        params={"agents_per_rank": 8, "iterations": 30000},
        started_at=T0,
    )
    timing = record.timing.model_copy(update={"node_clock_ns": clocks})
    record = record.model_copy(update={"timing": timing})
    doc = agent_doc([100] * 8, NO_QUOTA)
    doc["cpu"] |= {
        "cpu_max_ancestors": [NO_QUOTA, None],
        "cgroup": "0::/job/task",
        "cgroup_ns_root": True,
        "cgroup_root_inode": INODE,
    }
    found = []
    for node, ahead_us in (("h0", 0), ("h1", 5_000)):
        until = T0 + timedelta(microseconds=ahead_us - 1_000)
        after = T0 + timedelta(seconds=60, microseconds=ahead_us + 1_000)
        found += [
            reading("s", "first", until - 2 * SEC, until, node=node),
            reading("s", "last", after, after + SEC, node=node),
        ]
    digest = hashlib.sha256(json.dumps(COLLECTOR).encode()).hexdigest()
    raws = with_cpu_policy(
        [record],
        {record.run_id: {"steady": [doc, doc]}},
        {record.run_id: [PolicyReading.model_validate(r) for r in found]},
        digest,
    )
    got = [d["cpu"]["cpu_policy"]["reason"] for d in raws[record.run_id]["steady"]]
    assert got == reasons


@dataclass(frozen=True)
class Nodes:
    """Two nodes of each record of a two-rank plan: their full hostnames
    `hosts`, their scheduler names `names`, none when empty, and the names of
    the dirs that hold every job's saved readings, `stored`. Both ranks record
    the same namespace root inode, as two hosts' cgroups can."""

    hosts: tuple[str, str]
    stored: tuple[str, ...]
    names: tuple[str, ...] = ()


def write_two(tmp_path: Path, nodes: Nodes) -> list[str]:
    """Write a plan whose job runs one rank on each of `nodes`' two nodes, its
    records, their raw side files, and the saved readings of each node that
    `nodes.stored` names, under `tmp_path`, and return the argv of
    `prism report --plan --site --policy`. Target a's repeats ran 2700 steps
    per agent and b's 1350, each rank inside a cgroup namespace whose host
    readings give 8 CPUs, so each side's allocation is known when both of its
    nodes' readings bind."""
    plan = json.loads(json.dumps(PLAN))
    plan["jobs"][0]["ranks"] = 2
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    site = tmp_path / "site.yaml"
    profile = SITE.replace("max_nodes: 1", "max_nodes: 2")
    site.write_text(f"{profile}cpu_policy: {{collector: {json.dumps(COLLECTOR)}}}\n")
    recs, policy = tmp_path / "records", tmp_path / "policy"
    recs.mkdir()
    for i, p in enumerate(expand(QualificationPlan.model_validate(plan))):
        start = T0 + timedelta(minutes=10 * i)
        run_id = f"agent.session-{start:%Y%m%dT%H%M%SZ}-0000000{i}"
        steps = 1350 if p.target == "b" else 2700
        doc = agent_doc([steps] * 8, NO_QUOTA)
        doc["cpu"] |= {
            "cpu_max_ancestors": [NO_QUOTA, None],
            "cgroup": "0::/job/task",
            "cgroup_ns_root": True,
            "cgroup_root_inode": INODE,
        }
        raw = json.dumps(doc).encode()
        (recs / f"{run_id}-agent").mkdir()
        side_files = []
        for rank in (0, 1):
            path = f"{run_id}-agent/r{rank}-steady.json"
            (recs / path).write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            side_files.append(SideFile(path=path, kind="raw", sha256=digest))
        phase = make_phase(
            [(0, 60 * SECOND, 0, steps * 8), (1, 60 * SECOND, 0, steps * 8)],
            name="steady",
            started_at=start,
        )
        r = make_record(
            phase,
            scenario="agent.session",
            job_id=p.spec.job_id,
            run_id=run_id,
            params={"agents_per_rank": 8, "iterations": 30000},
            started_at=start,
            path=f"/mnt/{p.target}",
        )
        ranks = r.ranks.model_copy(
            update={
                "nodes": sorted(nodes.hosts),
                "node_hosts": list(nodes.hosts),
                "node_names": list(nodes.names),
            }
        )
        r = r.model_copy(update={"side_files": side_files, "ranks": ranks})
        (recs / f"{run_id}.json").write_text(r.model_dump_json())
        until = start - timedelta(microseconds=1_000)
        after = start + timedelta(seconds=60, microseconds=1_000)
        for node in nodes.stored:
            first = reading(p.spec.job_id, "first", until - 2 * SEC, until, node=node)
            last = reading(p.spec.job_id, "last", after, after + SEC, node=node)
            for r_doc in (first, last):
                home = policy / p.spec.job_id / node / f"1-{r_doc['when']}.json"
                home.parent.mkdir(parents=True, exist_ok=True)
                home.write_text(json.dumps(r_doc))
    argv = ["report", "--plan", str(tmp_path / "plan.json")]
    argv += ["--out", str(tmp_path / "out"), "--policy", str(policy)]
    argv += ["--site", str(site)]
    return [*argv, *map(str, sorted(recs.glob("*.json")))]


TWO_NODES: dict[str, tuple[Nodes, tuple[int, str, float | None]]] = {
    "unique short aliases, both nodes' readings": (
        Nodes(("h0.a.example", "h1.b.example"), ("h0", "h1")),
        (0, "pass", 2.0),
    ),
    "unique short aliases, second node's readings missing": (
        Nodes(("h0.a.example", "h1.b.example"), ("h0",)),
        (5, "inconclusive", None),
    ),
    "colliding short aliases, second node's readings missing": (
        Nodes(("h0.a.example", "h0.b.example"), ("h0",)),
        (5, "inconclusive", None),
    ),
    "scheduler names h0 and other-node, colliding short aliases": (
        Nodes(("h0.a.example", "h0.b.example"), ("h0",), ("h0", "other-node")),
        (5, "inconclusive", None),
    ),
    "exact full hostnames with colliding short aliases": (
        Nodes(("h0.a.example", "h0.b.example"), ("h0.a.example", "h0.b.example")),
        (0, "pass", 2.0),
    ),
}
"""Each case: the two nodes and their saved readings, and the report's exit
code, the criterion's verdict, and its observed ratio, None when it has none."""


@pytest.mark.parametrize("case", list(TWO_NODES))
def test_each_reading_binds_to_one_node_by_a_unique_name(
    tmp_path: Path, case: str
) -> None:
    """A node's readings are those stored under its scheduler name, else its
    full hostname, else its short hostname when no other node's scheduler
    name, full hostname, or short hostname is that alias. A node whose
    readings are missing, or whose only alias another node shares, binds
    none, even when both ranks record one namespace root inode, so its side's
    allocation stays unknown and the 1.5 ratio criterion is inconclusive with
    exit 5, and its cell names the missing reading. Complete readings under
    unique names keep the 2.0 pass."""
    nodes, (code, verdict, observed) = TWO_NODES[case]
    argv = write_two(tmp_path, nodes)
    with contextlib.redirect_stdout(io.StringIO()):
        got = main(argv)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    (criterion,) = summary["criteria"]
    cells = [
        c["caveats"]
        for c in summary["cells"]
        if c["target_label"] == "b" and c["phase"] == "steady"
    ]
    caveats = [] if code == 0 else ["cpu_policy reading missing", HIDDEN]
    assert (got, criterion["verdict"], criterion["observed"], cells) == (
        code,
        verdict,
        observed,
        [caveats],
    )
    if verdict == "inconclusive":
        reason = f"confounded clients: effective_cpus unknown{HINT}"
        assert criterion["reason"] == reason


@pytest.mark.parametrize(
    ("hosts", "names", "stored", "reasons"),
    [
        (["h0.a.example", "h1.b.example"], [], ["h0", "h1"], [None, None]),
        (["h0.a.example", "h0.b.example"], [], ["h0"], ["reading missing"] * 2),
        (
            ["h0.a.example", "h0.b.example"],
            ["h0", "other-node"],
            ["h0"],
            [None, "reading missing"],
        ),
        (["h0", "h0.b.example"], [], ["h0"], [None, "reading missing"]),
        (
            ["h0.a.example", "h0.b.example"],
            [],
            ["h0.a.example", "h0"],
            [None, "reading missing"],
        ),
        (
            ["h0.a.example", "h0.a.example"],
            [],
            ["h0.a.example"],
            ["reading missing"] * 2,
        ),
    ],
    ids=[
        "unique-aliases",
        "colliding-aliases",
        "scheduler-name-keeps",
        "full-host-keeps",
        "exact-and-ambiguous",
        "shared-full-host",
    ],
)
def test_a_reading_binds_to_the_one_node_its_name_identifies(
    hosts: list[str], names: list[str], stored: list[str], reasons: list[str | None]
) -> None:
    """Two ranks, one on each of two nodes whose full hostnames are `hosts` and
    scheduler names `names`, with saved readings of the nodes `stored`, which
    bracket the work, and one namespace root inode on both. A rank's readings
    are those under its scheduler name, else its full hostname, else its short
    hostname, each only when no other node holds that name first, so the node
    that holds a name exactly keeps its readings and a node whose name another
    node holds as well takes none."""
    phase = make_phase(
        [(0, 60 * SECOND, 0, 800), (1, 60 * SECOND, 0, 800)],
        name="steady",
        started_at=T0,
    )
    record = make_record(
        phase,
        scenario="agent.session",
        job_id="s",
        params={"agents_per_rank": 8, "iterations": 30000},
        started_at=T0,
    )
    ranks = record.ranks.model_copy(
        update={"nodes": sorted(set(hosts)), "node_hosts": hosts, "node_names": names}
    )
    record = record.model_copy(update={"ranks": ranks})
    doc = agent_doc([100] * 8, NO_QUOTA)
    doc["cpu"] |= {
        "cpu_max_ancestors": [NO_QUOTA, None],
        "cgroup": "0::/job/task",
        "cgroup_ns_root": True,
        "cgroup_root_inode": INODE,
    }
    until = T0 - timedelta(microseconds=1_000)
    after = T0 + timedelta(seconds=60, microseconds=1_000)
    found = []
    for node in stored:
        found += [
            reading("s", "first", until - 2 * SEC, until, node=node),
            reading("s", "last", after, after + SEC, node=node),
        ]
    digest = hashlib.sha256(json.dumps(COLLECTOR).encode()).hexdigest()
    raws = with_cpu_policy(
        [record],
        {record.run_id: {"steady": [doc, doc]}},
        {record.run_id: [PolicyReading.model_validate(r) for r in found]},
        digest,
    )
    got = [d["cpu"]["cpu_policy"]["reason"] for d in raws[record.run_id]["steady"]]
    assert got == reasons
