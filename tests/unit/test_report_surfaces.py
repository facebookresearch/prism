# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Every output of `prism report` shows one phase's caveats and one set of
counted records: the text report's `timing` cell and its share tables, the
`--json` document with and without `--out`, and summary.json, which the
dashboard draws. Each test runs the real command on records written to disk, so
a surface that reads its own copy of the rule fails here."""

import hashlib
import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from support.records import T0, make_phase, make_record

from prism_bench.cli import main
from prism_bench.errors import ErrorKind
from prism_bench.record import ErrorInfo, NeighborEffect, RunRecord, SideFile
from prism_bench.report import render_json, render_text
from prism_bench.summary import build_summary

SECOND = 10**9
HIDDEN_160 = (
    "effective_cpus at most 160 CPUs (configured allocation hidden above the "
    "namespace root)"
)
NO_QUOTA = {"quota_us": None, "period_us": 100000}
CPU_160 = {
    "busy_pct": 0.42,
    "cpus": 160,
    "allowed_cpus": 160,
    "cpu_max": NO_QUOTA,
    "cgroup": "0::/job/step_0/user/task_0",
    "cgroup_ns_root": True,
    "cpu_max_ancestors": [NO_QUOTA] * 6 + [None],
    "cgroup_layout": "v2",
    "quota_cgroup": "v2",
    "cgroup_root_inode": 4013377,
    "cgroup_inode": 4390215,
    "limits_held": True,
    "limit_writes": 0,
    "share_writes": 0,
    "procs_writes": 0,
    "procs_listed": True,
    "throttled_us": 0,
    "throttled_local_us": 0,
}
"""The `cpu` doc of the steady raw file of a one-rank agent.session canary on a
160-CPU node whose cgroup namespace root hides the job's allocation: every
level it can see has no quota, and the level above the root reads null."""


def agent_canary() -> tuple[RunRecord, dict[str, Any]]:
    """A one-rank agent.session record with one agent, and its steady raw doc."""
    startup = make_phase([(0, SECOND, 0, 1)], name="startup")
    steady = make_phase([(0, 30 * SECOND, 0, 905)], name="steady")
    record = make_record(
        startup,
        steady,
        scenario="agent.session",
        params={"agents_per_rank": 1, "iterations": 30000},
        job_id="5e2b9c41d7a0",
        run_id="agent.session-canary",
    )
    doc = {
        "agent_ops": [905],
        "agent_cpu": [{"user_us": 1, "system_us": 1, "voluntary_switches": 1}],
    }
    return record, doc | {"cpu": CPU_160}


def coord_without_side_files() -> RunRecord:
    """A two-rank coord.visibility record that lists no raw side file."""
    return make_record(
        make_phase([(0, SECOND, 0, 4), (1, SECOND, 0, 4)], name="visibility"),
        scenario="coord.visibility",
        job_id="3c0fd2d7b1a4",
        run_id="coord.visibility-noraw",
        started_at=T0 + timedelta(minutes=5),
    )


def write(root: Path, record: RunRecord, raws: dict[str, Any]) -> None:
    """Write `record` under `root`, with each phase doc of `raws` as the raw side
    file of rank 0 that its `side_files` lists."""
    sides = []
    for phase, doc in raws.items():
        path = f"{record.run_id}-agent/r0-{phase}.json"
        body = json.dumps(doc)
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(body)
        digest = hashlib.sha256(body.encode()).hexdigest()
        sides.append(SideFile(path=path, kind="raw", sha256=digest))
    record = record.model_copy(update={"side_files": sides or None})
    (root / f"{record.run_id}.json").write_text(record.model_dump_json())


def run_report(
    capsys: pytest.CaptureFixture[str], records: Path, out: Path
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Return the text report, the `--json` document, and summary.json of
    `prism report <records> --out <out>`. The `--json` document without `--out`
    must equal the one with it, apart from `written`, since both forms print
    the same records."""
    main(["report", str(records), "--out", str(out)])
    text = capsys.readouterr().out
    main(["report", str(records), "--out", str(out), "--json"])
    doc = json.loads(capsys.readouterr().out)
    main(["report", str(records), "--json"])
    plain = json.loads(capsys.readouterr().out)
    assert "summary.json" in doc["written"]
    assert plain == doc | {"written": []}
    summary = json.loads((out / "summary.json").read_text())
    return text, doc, summary


def table(text: str, title: str) -> list[list[str]]:
    """Return the rows of the text report's table under the line `title`, each
    split into its cells, or of the phase table for the title `job_id`."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(title))
    if title != "job_id":
        start += 1
    rows = []
    for line in lines[start + 1 :]:
        if not line.strip():
            break
        rows.append(re.split(r" {2,}", line))
    return rows


def headed(text: str, columns: list[str]) -> list[list[str]]:
    """Return the rows of the text report's table whose header holds the cells
    `columns`, each split into its cells."""
    lines = text.splitlines()
    start = next(i for i, x in enumerate(lines) if re.split(r" {2,}", x) == columns)
    rows = []
    for line in lines[start + 1 :]:
        if not line.strip():
            break
        rows.append(re.split(r" {2,}", line))
    return rows


def timing_cells(text: str) -> dict[tuple[str, str], str]:
    """Return the `timing` cell of each phase row of the text report, by job id
    and phase."""
    head = table(text, "job_id")
    lines = text.splitlines()
    header = re.split(r" {2,}", next(x for x in lines if x.startswith("job_id")))
    col = header.index("timing")
    return {(row[0], row[2]): row[col] for row in head if row[0]}


def test_every_surface_shows_the_raw_file_caveats(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The canary's steady phase and a coord.visibility phase without raw files
    carry, in the text `timing` cell and the `--json` caveats, exactly the
    caveats of summary.json `phases`."""
    records = tmp_path / "records"
    records.mkdir()
    agent, doc = agent_canary()
    write(records, agent, {"steady": doc})
    write(records, coord_without_side_files(), {})
    text, report, summary = run_report(capsys, records, tmp_path / "out")
    rows = {
        (p["job_id"], p["phase"]): p["caveats"]
        for p in summary["phases"]
        if p["direction"] == "all"
    }
    assert rows == {
        ("5e2b9c41d7a0", "startup"): [],
        ("5e2b9c41d7a0", "steady"): [HIDDEN_160],
        ("3c0fd2d7b1a4", "visibility"): ["no raw side file"],
    }
    shown = {
        (r["job_id"], p["name"]): p["caveats"]
        for r in report["records"]
        for p in r["phases"]
    }
    assert shown == rows
    assert timing_cells(text) == {
        ("5e2b9c41d7a0", "startup"): "good",
        ("5e2b9c41d7a0", "steady"): f"good; {HIDDEN_160}",
        ("3c0fd2d7b1a4", "visibility"): "good; no raw side file",
    }
    assert HIDDEN_160 in (Path(__file__).parents[2] / "docs" / "summary.md").read_text()


def test_policy_caveat_reaches_every_surface() -> None:
    """A rank whose CPU policy verdict is `not bracketed`, as the canary's first
    reading began after its steady window opened, gives the steady phase
    `cpu_policy not bracketed` in summary.json, the text, and the JSON alike."""
    agent, doc = agent_canary()
    verdict = {"reason": "not bracketed", "stable": False, "warnings": []}
    raws = {
        agent.run_id: {"steady": [doc | {"cpu": CPU_160 | {"cpu_policy": verdict}}]}
    }
    summary = build_summary([agent], raws=raws)
    (row,) = [p for p in summary.phases if p.phase == "steady"]
    expected = [HIDDEN_160, "cpu_policy not bracketed"]
    assert row.caveats == expected
    doc_json = render_json([agent], summary=summary, raws=raws)
    assert doc_json["records"][0]["phases"][1]["caveats"] == expected
    text = render_text([agent], raws=raws)
    assert timing_cells(text)[("5e2b9c41d7a0", "steady")] == "; ".join(
        ["good", *expected]
    )


PATHS = ("/mnt/a", "/mnt/b")


def fio_attempt(
    run_id: str,
    job_id: str,
    minutes: int,
    status: str,
    node_bytes: tuple[int, int],
    node_ns: tuple[int, int],
    sweep_ns: tuple[int, int],
    retained: float,
) -> RunRecord:
    """An attempt of job `job_id`, `minutes` after T0, on the two targets
    `PATHS`: a read-throughput phase whose rank i runs on node i and target i,
    with a neighbor effect that keeps `retained` of the throughput, then a
    `node_sweep` phase in which node i reads 40 GB in `sweep_ns[i]`."""
    effect = NeighborEffect(
        covered=True,
        slowdown_p99=None,
        throughput_retained=retained,
        neighbor_bps=2.5e9,
        baseline_drift=0.0,
        qos_cap_ratio=None,
    )
    phase = make_phase(
        [(0, node_ns[0], node_bytes[0], 1), (1, node_ns[1], node_bytes[1], 1)],
        name="read-throughput",
        neighbor_effect=effect,
    )
    shares = [r.model_copy(update={"target": r.rank}) for r in phase.per_rank]
    sweep = make_phase(
        [(0, sweep_ns[0], 40 * 10**9, 1), (1, sweep_ns[1], 40 * 10**9, 1)],
        name="read-sweep",
        sweep_nodes=[0, 1],
    )
    error = None
    if status == "failed":
        error = ErrorInfo(
            kind=ErrorKind.SCENARIO_ERROR, message="No space left on device", rank=1
        )
    record = make_record(
        phase.model_copy(update={"per_rank": shares}),
        sweep,
        scenario="data.read",
        job_id=job_id,
        run_id=run_id,
        status="failed" if status == "failed" else "ok",
        error=error,
        started_at=T0 + timedelta(minutes=minutes),
    )
    targets = [
        record.target.model_copy(update={"path": p, "path_template": p}) for p in PATHS
    ]
    return record.model_copy(update={"targets": targets})


def test_share_tables_hold_only_counted_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A job with an `ok` attempt that its later `ok` attempt supersedes, a job
    whose first attempt failed with ENOSPC and whose retry passed, and a job
    whose only attempt failed. The per-target, per-node, and node sweep tables,
    the neighbor lines, and `--json` `slow_nodes` hold the two selected `ok`
    attempts alone, the records summary.json `ranks`, `nodes`, and `phases`
    hold, while the phase table still lists every attempt with its status, the
    superseded `ok` attempt as `ok, superseded`. Each
    uncounted attempt has its own bytes, slow sweep node, and neighbor ratio, so
    a row of any of them shows."""
    records = tmp_path / "records"
    records.mkdir()
    attempts = [
        fio_attempt(
            "data.read-early",
            "7c41e09a2d55",
            0,
            "ok",
            (118000000000, 118000000000),
            (20000000000, 20000000000),
            (10 * SECOND, 40 * SECOND),
            0.5,
        ),
        fio_attempt(
            "data.read-late",
            "7c41e09a2d55",
            30,
            "ok",
            (121000000000, 121000000000),
            (20000000000, 20000000000),
            (40 * SECOND, 40 * SECOND),
            0.8,
        ),
        fio_attempt(
            "data.read-first",
            "4b1e8d07c3fa",
            60,
            "failed",
            (118784000000, 118784000000),
            (20750000000, 20750000000),
            (10 * SECOND, 40 * SECOND),
            0.4,
        ),
        fio_attempt(
            "data.read-retry",
            "4b1e8d07c3fa",
            90,
            "ok",
            (124000000000, 124000000000),
            (19800000000, 19800000000),
            (40 * SECOND, 10 * SECOND),
            0.9,
        ),
        fio_attempt(
            "data.read-only",
            "e09c2f7a5d61",
            120,
            "failed",
            (120832000000, 120832000000),
            (19868000000, 19868000000),
            (10 * SECOND, 40 * SECOND),
            0.3,
        ),
    ]
    for r in attempts:
        write(records, r, {})
    text, report, summary = run_report(capsys, records, tmp_path / "out")
    assert {r["run_id"]: r["selected"] for r in summary["runs"]} == {
        "data.read-early": False,
        "data.read-late": True,
        "data.read-first": False,
        "data.read-retry": True,
        "data.read-only": True,
    }
    jobs = {r["run_id"]: r["job_id"] for r in summary["runs"]}

    late, retry = "7c41e09a2d55", "4b1e8d07c3fa"
    targets = headed(text, ["job_id", "run_id", "phase", "target", "bytes", "GB/s"])
    assert targets == [
        [
            late,
            "data.read-late",
            "read-throughput",
            "/mnt/a",
            "121000000000",
            "6.05 GB/s",
        ],
        [
            late,
            "data.read-late",
            "read-throughput",
            "/mnt/b",
            "121000000000",
            "6.05 GB/s",
        ],
        [
            retry,
            "data.read-retry",
            "read-throughput",
            "/mnt/a",
            "124000000000",
            "6.26 GB/s",
        ],
        [
            retry,
            "data.read-retry",
            "read-throughput",
            "/mnt/b",
            "124000000000",
            "6.26 GB/s",
        ],
    ]
    ranks = {
        (
            jobs[n["run_id"]],
            n["run_id"],
            n["phase"],
            PATHS[n["target"]],
            str(n["bytes"]),
        )
        for n in summary["ranks"]
        if n["target"] is not None
    }
    assert {tuple(row[:5]) for row in targets} == ranks

    nodes = table(text, "per node: share under contention, not node health")
    assert [row[:6] for row in nodes] == [
        [late, "data.read-late", "read-throughput", "0", "121000000000", "6.05 GB/s"],
        [late, "data.read-late", "read-throughput", "1", "121000000000", "6.05 GB/s"],
        [retry, "data.read-retry", "read-throughput", "0", "124000000000", "6.26 GB/s"],
        [retry, "data.read-retry", "read-throughput", "1", "124000000000", "6.26 GB/s"],
    ]
    shares = {
        (jobs[n["run_id"]], n["run_id"], n["phase"], n["node"])
        for n in summary["nodes"]
        if not n["sweep"]
    }
    assert {(row[0], row[1], row[2], int(row[3])) for row in nodes} == shares

    sweep = headed(text, ["job_id", "run_id", "phase", "node", "GB/s", "health"])
    assert sweep == [
        [late, "data.read-late", "read-sweep", "0", "1.00 GB/s", "ok"],
        [late, "data.read-late", "read-sweep", "1", "1.00 GB/s", "ok"],
        [retry, "data.read-retry", "read-sweep", "0", "1.00 GB/s", "slow"],
        [retry, "data.read-retry", "read-sweep", "1", "4.00 GB/s", "ok"],
    ]
    swept = [
        [jobs[n["run_id"]], n["phase"], str(n["node"]), n["below_ratio"]]
        for n in summary["nodes"]
        if n["sweep"]
    ]
    assert [[row[0], *row[2:4], row[5] == "slow"] for row in sweep] == swept
    assert report["slow_nodes"] == [{"job_id": retry, "phase": "read-sweep", "node": 0}]
    assert report["slow_nodes"] == [
        {"job_id": job, "phase": phase, "node": int(node)}
        for job, phase, node, slow in swept
        if slow
    ]

    lines = [x for x in text.splitlines() if x.startswith("neighbor ")]
    assert [re.findall(r"throughput_retained=(\S+)", x) for x in lines] == [
        ["0.80"],
        ["0.90"],
    ]
    assert [x.split(":")[0] for x in lines] == [
        f"neighbor {late} data.read-late read-throughput",
        f"neighbor {retry} data.read-retry read-throughput",
    ]
    retained = [
        (jobs[p["run_id"]], p["phase"], p["throughput_retained"])
        for p in summary["phases"]
        if p["throughput_retained"] is not None
    ]
    assert retained == [(late, "read-throughput", 0.8), (retry, "read-throughput", 0.9)]

    statuses = sorted(
        (row[0], row[3], row[5], row[-1]) for row in table(text, "job_id") if row[0]
    )
    assert statuses == [
        ("4b1e8d07c3fa", "read-sweep nodes 0,1", "2.00 GB/s", "failed, diagnostic"),
        ("4b1e8d07c3fa", "read-sweep nodes 0,1", "2.00 GB/s", "ok"),
        ("4b1e8d07c3fa", "read-throughput", "11.45 GB/s", "failed, diagnostic"),
        ("4b1e8d07c3fa", "read-throughput", "12.53 GB/s", "ok"),
        ("7c41e09a2d55", "read-sweep nodes 0,1", "2.00 GB/s", "ok"),
        ("7c41e09a2d55", "read-sweep nodes 0,1", "2.00 GB/s", "ok, superseded"),
        ("7c41e09a2d55", "read-throughput", "11.80 GB/s", "ok, superseded"),
        ("7c41e09a2d55", "read-throughput", "12.10 GB/s", "ok"),
        ("e09c2f7a5d61", "read-sweep nodes 0,1", "2.00 GB/s", "failed, diagnostic"),
        ("e09c2f7a5d61", "read-throughput", "12.16 GB/s", "failed, diagnostic"),
    ]
