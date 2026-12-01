# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The recipes of `examples/plans/`, shrunk to a bed, run on the ext4 bed through
`prism launch` and `prism run --job`, and `prism report --plan` judges their
records."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from prism_bench.plan.expand import expand, load_plan
from prism_bench.summary import LOOP_NOTE

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
PRISM = [sys.executable, "-m", "prism_bench"]
# The bed's file count for each tree size of the recipe, of the same 16 KiB files.
BED_FILES = {1000: 50, 10_000: 200}


def test_fork_cost_scaling_on_ext4(ext4: Path, tmp_path: Path) -> None:
    """Every copy and clone runs, but ext4 cannot reflink, so the reflink cells
    are skipped and leave the verdict inconclusive, as the recipe's comment says."""
    doc = yaml.safe_load((ROOT / "examples/plans/fork-cost-scaling.yaml").read_text())
    doc["targets"] = {"fs": str(ext4), "local": str(tmp_path / "local")}
    doc["defaults"]["repeat"] = 1
    jobs = []
    for job in doc["jobs"]:
        files = BED_FILES.get(job["params"]["num_files"])
        if files:
            params = {"num_files": files, "total_bytes": f"{files * 16}KiB"}
            matrix = {**job["matrix"], "ranks": [2]}
            jobs.append({**job, "params": {**params, "events": 2}, "matrix": matrix})
    doc["jobs"] = jobs
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(doc))
    (tmp_path / "local").mkdir()
    out = tmp_path / "records"
    codes = {}
    for planned in expand(load_plan(plan)):
        job = tmp_path / f"{planned.spec.job_id}.json"
        job.write_text(planned.spec.model_dump_json())
        argv = [*PRISM, "launch", "--ranks", "2", "--", *PRISM, "run"]
        argv += [planned.spec.scenario, "--job", str(job), "--out", str(out)]
        proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
        method = planned.spec.params.get("method", "clone")
        codes[planned.job, method] = proc.returncode

    assert len(codes) == 14
    assert {key: code for key, code in codes.items() if code} == {
        ("offload-1k", "reflink"): 3,
        ("offload-10k", "reflink"): 3,
    }
    records = sorted(out.glob("*.json"))
    argv = [*PRISM, "report", *map(str, records), "--plan", str(plan), "--json"]
    proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
    assert proc.returncode == 5, proc.stderr.decode()
    report = json.loads(proc.stdout)
    assert report["verdict"] == "inconclusive"
    assert [(c["job"], c["cell"], c["reason"]) for c in report["criteria"]] == [
        ("offload-1k", {"method": "reflink", "ranks": 2}, "run skipped"),
        ("offload-10k", {"method": "reflink", "ranks": 2}, "run skipped"),
    ]


# Each job of rl-fleet.yaml but weight-load, which needs torch, with its params
# shrunk to a bed and its cross-node pairs on one node.
BED_AGENTS = {"num_files": 50, "total_bytes": "800KiB", "agents_per_rank": 2}
BED_HERD: dict[str, object] = {
    "pollers_per_rank": 2,
    "poll_interval_ms": 10,
    "duration_s": 2,
}
RL_BED: dict[str, dict[str, object]] = {
    "reset": BED_AGENTS,
    "reset-local": BED_AGENTS,
    "rollout": {**BED_AGENTS, "duration_s": 2},
    "trajectory-dump": {"file_size": ["64KiB"], "files_per_rank": 10},
    "trajectory-segments": {
        "placement": "same_node",
        "seal_interval_s": 1,
        "poll_interval_ms": 200,
        "timeout_s": 10,
        "duration_s": 3,
    },
    "marker": {"pairing": "same_node", "rounds": 20},
    "marker-open": {"pairing": "same_node", "rounds": 20},
    "marker-herd-stat": BED_HERD,
    "marker-herd-scandir": {**BED_HERD, "duration_s": None, "rounds": 20},
    "stage-in": {"file_size": ["64MiB"]},
    "weight-pointer": {
        "placement": "same_node",
        "file_size": "4KiB",
        "replaces": 5,
        "replace_interval_ms": 200,
        "read_interval_ms": 50,
        "timeout_s": 10,
    },
}


def test_rl_fleet_on_ext4(beds: dict[str, Path], tmp_path: Path) -> None:
    """Every stage but the weight load runs on ext4 with the node-local
    directories of the reset and rollout jobs on xfs, and the plan passes."""
    doc = yaml.safe_load((ROOT / "examples/plans/rl-fleet.yaml").read_text())
    doc["targets"] = {"fs": str(beds["ext4"]), "local": str(tmp_path / "local")}
    doc["defaults"]["repeat"] = 1
    bed_jobs = []
    for job in doc["jobs"]:
        if bed := RL_BED.get(job["name"]):
            matrix = {k: v for k, v in job.get("matrix", {}).items() if k not in bed}
            params = {**job["params"], **bed}
            bed_jobs.append({**job, "params": params, "matrix": matrix})
    doc["jobs"] = bed_jobs
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(doc))
    (tmp_path / "local").mkdir()
    local = beds["xfs"] / "local"
    for name in ("ws", "scratch"):
        (local / name).mkdir(parents=True)
    env = {**os.environ, "PRISM_LOCAL": str(local)}
    out = tmp_path / "records"
    codes: list[tuple[str, int]] = []
    errors: list[str] = []
    jobs: dict[str, str] = {}
    for planned in expand(load_plan(plan)):
        jobs[planned.spec.job_id] = planned.job
        job = tmp_path / f"{planned.spec.job_id}.json"
        job.write_text(planned.spec.model_dump_json())
        argv = [*PRISM, "launch", "--ranks", str(planned.spec.ranks), "--", *PRISM]
        argv += ["run", planned.spec.scenario, "--job", str(job), "--out", str(out)]
        proc = subprocess.run(
            argv, env=env, check=False, capture_output=True, timeout=120
        )
        codes.append((planned.job, proc.returncode))
        errors += proc.stderr.decode().splitlines()[-3:] if proc.returncode else []

    assert codes == [
        ("reset", 0),
        ("reset-local", 0),
        ("rollout", 0),
        ("trajectory-dump", 0),
        ("trajectory-dump", 0),
        ("trajectory-segments", 0),
        ("marker", 0),
        ("marker-open", 0),
        ("marker-herd-stat", 0),
        ("marker-herd-scandir", 0),
        ("weight-pointer", 0),
        ("stage-in", 0),
    ], errors
    records = sorted(out.glob("*.json"))
    reset = next(
        r for r in records if jobs[json.loads(r.read_text())["job_id"]] == "reset"
    )
    doc = json.loads((out / f"{reset.stem}-agent" / "r0-startup-0.json").read_text())
    mounts = {role: mount["fs_type"] for role, mount in doc["mounts"].items()}
    assert mounts == {"workspace": "xfs", "memory": "ext4", "scratch": "xfs"}
    argv = [*PRISM, "report", *map(str, records), "--plan", str(plan), "--json"]
    proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
    assert proc.returncode == 0, proc.stderr.decode()
    assert json.loads(proc.stdout)["verdict"] == "pass"


# Each job of research-loop.yaml but record shrunk to a bed, with its cross-node
# pairs on one node and enough flushes for the p99 of its criterion. workspace runs
# 60 steps for each of its 2 agents, the 100 ops a p99 needs and some, with no
# stonewall, which on a loaded host cut it short of them. environment
# imports one environment 50 times per rank, so it builds one in setup and keeps
# the 100 imports of its p99. record keeps its 20,000 appends per rank and fork
# copies 1,000 files.
BED_TREE = {"num_files": 50, "total_bytes": "800KiB"}
LOOP_BED: dict[str, dict[str, object]] = {
    "workspace": {
        **BED_TREE,
        "agents_per_rank": 2,
        "iterations": 60,
        "duration_s": None,
    },
    "environment": {"cache": "as-is"},
    "transcript": {"placement": "same_node", "timeout_s": 10, "duration_s": 2},
    "coordination": {"placement": "same_node", "flushes": 100, "timeout_s": 10},
    "fork": {"num_files": 1000, "total_bytes": "16000KiB", "events": 2},
    "publication": {**BED_TREE, "placement": "same_node", "attempts": 2},
}
# Each op of these jobs is a span on one rank's clock, so the skew between the
# ranks' clocks, which a phase's timing quality bounds, leaves the latency that
# their criteria judge alone. Their criteria take any timing, so the skew of a
# loaded 4-CPU runner, as on CI, does not make them inconclusive. coordination's
# visibility runs from one rank's post to another's read, so it keeps good timing.
OWN_CLOCK = {"environment", "record", "transcript", "fork", "publication"}


def test_research_loop_on_ext4(ext4: Path, tmp_path: Path) -> None:
    """Every job runs on ext4, and with every bar but the lost-append count
    loosened 100 times, so a loaded host meets them, and the `OWN_CLOCK` jobs'
    criteria taking any timing, the plan passes. The text
    report's loop answer lists the results by plane."""
    doc = yaml.safe_load((ROOT / "examples/plans/research-loop.yaml").read_text())
    doc["targets"] = {"fs": str(ext4), "local": str(tmp_path / "local")}
    doc["defaults"]["repeat"] = 1
    for job in doc["jobs"]:
        job["params"] = {**job["params"], **LOOP_BED.get(job["name"], {})}
    doc["criteria"] = [
        c
        if c["unit"] == "count"
        else {**c, "value": c["value"] * 100}
        | ({"timing": "any"} if c["job"] in OWN_CLOCK else {})
        for c in doc["criteria"]
    ]
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(doc))
    (tmp_path / "local").mkdir()
    out = tmp_path / "records"
    codes: list[tuple[str, str, int]] = []
    errors: list[str] = []
    for planned in expand(load_plan(plan)):
        job = tmp_path / f"{planned.spec.job_id}.json"
        job.write_text(planned.spec.model_dump_json())
        argv = [*PRISM, "launch", "--ranks", str(planned.spec.ranks), "--", *PRISM]
        argv += ["run", planned.spec.scenario, "--job", str(job), "--out", str(out)]
        proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
        codes.append((planned.job, str(planned.target), proc.returncode))
        errors += proc.stderr.decode().splitlines()[-3:] if proc.returncode else []

    assert codes == [
        ("workspace", "fs", 0),
        ("workspace", "local", 0),
        ("environment", "fs", 0),
        ("record", "fs", 0),
        ("transcript", "fs", 0),
        ("coordination", "fs", 0),
        ("fork", "fs", 0),
        ("publication", "fs", 0),
    ], errors
    records = sorted(out.glob("*.json"))
    argv = [*PRISM, "report", *map(str, records), "--plan", str(plan), "--json"]
    proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
    report = json.loads(proc.stdout)
    rows = [(c["job"], c["plane"], c["verdict"]) for c in report["criteria"]]
    assert rows == [
        ("workspace", "workspace", "pass"),
        ("environment", "environment", "pass"),
        ("record", "record", "pass"),
        ("record", "record", "pass"),
        ("transcript", "record", "pass"),
        ("coordination", "coordination", "pass"),
        ("fork", "lifecycle", "pass"),
        ("publication", "artifact", "pass"),
    ], [(c["job"], c["reason"]) for c in report["criteria"]]
    assert (proc.returncode, report["verdict"]) == (0, "pass")
    proc = subprocess.run(argv[:-1], check=False, capture_output=True, timeout=120)
    lines = proc.stdout.decode().splitlines()
    at = lines.index(f"loop answer: pass ({LOOP_NOTE})")
    assert [line.split()[0] for line in lines[at + 2 : at + 10]] == [
        "workspace",
        "environment",
        "record",
        "record",
        "record",
        "coordination",
        "artifact",
        "lifecycle",
    ]


# The one-node jobs of known-pathologies.yaml shrunk to a bed. The 8-rank jobs need
# two clients, so they do not run.
GIT_BED = {"num_files": 200, "total_bytes": "800KiB", "events": 2}
PATHOLOGY_BED: dict[str, dict[str, object]] = {
    "append-one-client": {"records_per_rank": 200},
    "append-local": {"records_per_rank": 200},
    "replace-one-client": {"replaces": 50},
    "wal-private": {"txns_per_rank": 200},
    "git-stale": GIT_BED,
    "git-fresh": GIT_BED,
}


def test_known_pathologies_on_ext4(ext4: Path, tmp_path: Path) -> None:
    """The controls run on ext4, with `local` a second directory of ext4, and stay
    clean. The WAL and git status criteria are judged whatever the host's load
    (timing: any): each observes the step p50 of its `fs` record over its `local`
    one and passes only at its bar. How those ratios fall follows the host's
    load, not the code, so they, and the plan verdict that follows from them, are
    read from the records: `fail` when a timed criterion fails, and else
    `inconclusive` for the 8-rank jobs, whose criteria read missing record."""
    doc = yaml.safe_load((ROOT / "examples/plans/known-pathologies.yaml").read_text())
    doc["targets"] = {"fs": str(ext4 / "fs"), "local": str(ext4 / "local")}
    for job in doc["jobs"]:
        job["repeat"] = 1
        job["params"] = {**job["params"], **PATHOLOGY_BED.get(job["name"], {})}
    doc["criteria"] = [{**c, "timing": "any"} for c in doc["criteria"]]
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(doc))
    (ext4 / "fs").mkdir()
    (ext4 / "local").mkdir()
    out = tmp_path / "records"
    codes: list[tuple[str, str, int]] = []
    errors: list[str] = []
    jobs: dict[str, tuple[str, str]] = {}
    for planned in expand(load_plan(plan)):
        if planned.job not in PATHOLOGY_BED:
            continue
        jobs[planned.spec.job_id] = (planned.job, str(planned.target))
        job = tmp_path / f"{planned.spec.job_id}.json"
        job.write_text(planned.spec.model_dump_json())
        argv = [*PRISM, "launch", "--ranks", str(planned.spec.ranks), "--", *PRISM]
        argv += ["run", planned.spec.scenario, "--job", str(job), "--out", str(out)]
        proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
        codes.append((planned.job, str(planned.target), proc.returncode))
        errors += proc.stderr.decode().splitlines()[-3:] if proc.returncode else []

    assert codes == [
        ("append-one-client", "fs", 0),
        ("append-local", "local", 0),
        ("replace-one-client", "fs", 0),
        ("wal-private", "fs", 0),
        ("wal-private", "local", 0),
        ("git-stale", "fs", 0),
        ("git-stale", "local", 0),
        ("git-fresh", "fs", 0),
    ], errors
    records = sorted(out.glob("*.json"))
    argv = [*PRISM, "report", *map(str, records), "--plan", str(plan), "--json"]
    proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
    report = json.loads(proc.stdout)
    timed = {"wal-private": ("txn", 2), "git-stale": ("status", 5)}
    rows = [
        (
            c["job"],
            c["metric"],
            None if c["job"] in timed else c["verdict"],
            c["reason"],
        )
        for c in report["criteria"]
    ]
    missing = ("inconclusive", "missing record")
    assert rows == [
        ("append-cross", "semantics.append_atomic.violations", *missing),
        ("append-cross", "hazards.append.lost", *missing),
        ("append-cross", "records", *missing),
        ("append-one-client", "semantics.append_atomic.violations", "pass", None),
        ("append-local", "semantics.append_atomic.violations", "pass", None),
        ("replace-cross", "semantics.no_estale.violations", *missing),
        ("replace-cross", "records", *missing),
        ("replace-one-client", "semantics.no_estale.violations", "pass", None),
        ("wal-private", "latency.p50_ns", None, None),
        ("git-stale", "latency.p50_ns", None, None),
    ]
    p50 = {}
    for path in records:
        record = json.loads(path.read_text())
        phases = {p["name"]: p["latency"]["p50_ns"] for p in record["phases"]}
        p50[jobs[record["job_id"]]] = phases
    verdicts = []
    for c in report["criteria"]:
        if c["job"] in timed:
            phase, bar = timed[c["job"]]
            ratio = p50[c["job"], "fs"][phase] / p50[c["job"], "local"][phase]
            verdicts.append("pass" if ratio >= bar else "fail")
            assert (c["observed"], c["verdict"]) == (pytest.approx(ratio), verdicts[-1])
    observed = [
        c["observed"]
        for c in report["criteria"]
        if c["verdict"] == "pass" and c["job"] not in timed
    ]
    assert observed == [0, 0, 0]
    plan_verdict = "fail" if "fail" in verdicts else "inconclusive"
    assert (proc.returncode, report["verdict"]) == (5, plan_verdict)


# Each job of mass-cleanup.yaml on one node, with its ranks and params: every delete
# job removes 2,000 files, and reap and worktree-remove make 2 attempts or worktrees
# per rank of a smaller tree.
CLEANUP_TREE = {"num_files": 50, "total_bytes": "800KiB"}
CLEANUP_BED: dict[str, tuple[int, dict[str, Any]]] = {
    "delete-shared-8": (2, {"files_per_rank": 1000}),
    "delete-shared-64": (4, {"files_per_rank": 500}),
    "delete-per-rank-8": (2, {"files_per_rank": 1000}),
    "delete-per-rank-64": (4, {"files_per_rank": 500}),
    "reap": (
        2,
        {**CLEANUP_TREE, "attempts": 2, "evaluators": 1, "placement": "same_node"},
    ),
    "worktree-remove": (2, {**CLEANUP_TREE, "experiments_per_rank": 2}),
}


def test_mass_cleanup_on_ext4(ext4: Path, tmp_path: Path) -> None:
    """Every job runs on ext4, the reap and worktree removals leave nothing, and the
    plan passes."""
    doc = yaml.safe_load((ROOT / "examples/plans/mass-cleanup.yaml").read_text())
    doc["targets"] = {"fs": str(ext4)}
    doc["defaults"]["repeat"] = 1
    for job in doc["jobs"]:
        job["ranks"], bed = CLEANUP_BED[job["name"]]
        job["params"] = {**job["params"], **bed}
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(doc))
    out = tmp_path / "records"
    codes: list[tuple[str, int]] = []
    errors: list[str] = []
    for planned in expand(load_plan(plan)):
        job = tmp_path / f"{planned.spec.job_id}.json"
        job.write_text(planned.spec.model_dump_json())
        argv = [*PRISM, "launch", "--ranks", str(planned.spec.ranks), "--", *PRISM]
        argv += ["run", planned.spec.scenario, "--job", str(job), "--out", str(out)]
        proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
        codes.append((planned.job, proc.returncode))
        errors += proc.stderr.decode().splitlines()[-3:] if proc.returncode else []

    assert codes == [
        ("delete-shared-8", 0),
        ("delete-shared-64", 0),
        ("delete-per-rank-8", 0),
        ("delete-per-rank-64", 0),
        ("reap", 0),
        ("worktree-remove", 0),
    ], errors
    records = sorted(out.glob("*.json"))
    leftovers = [
        (phase["name"], left["enotempty"], left["fallbacks"])
        for record in (json.loads(r.read_text()) for r in records)
        for phase in record["phases"]
        if phase["hazards"] and (left := phase["hazards"]["leftovers"])
    ]
    assert sorted(leftovers) == [("reap", 0, 0), ("remove", 0, 0)]
    argv = [*PRISM, "report", *map(str, records), "--plan", str(plan), "--json"]
    proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
    assert proc.returncode == 0, proc.stderr.decode()
    assert json.loads(proc.stdout)["verdict"] == "pass"


# The ranks of each eval-set job of eval-herd.yaml shrunk to a bed, which reads one
# set of 16 files of 64 KiB at both rank counts. The model loads need torch.
EVAL_BED = {"evalset-8": 2, "evalset-64": 4}


@pytest.mark.parametrize("fs", ["ext4", "xfs"])
def test_eval_herd_on_bed(fs: str, beds: dict[str, Path], tmp_path: Path) -> None:
    """Every rank of both eval-set jobs reads the whole set once from a cold cache,
    16 reads per rank at 2 and at 4 ranks, and the plan passes."""
    doc = yaml.safe_load((ROOT / "examples/plans/eval-herd.yaml").read_text())
    doc["targets"] = {"fs": str(beds[fs])}
    doc["defaults"]["repeat"] = 1
    bed_jobs = []
    for job in doc["jobs"]:
        if ranks := EVAL_BED.get(job["name"]):
            bed = {"file_size": ["64KiB"], "files_per_rank": 16 // ranks}
            bed_jobs.append({**job, "ranks": ranks, "params": {**job["params"], **bed}})
    doc["jobs"] = bed_jobs
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(doc))
    out = tmp_path / "records"
    codes: list[tuple[str, int]] = []
    errors: list[str] = []
    for planned in expand(load_plan(plan)):
        job = tmp_path / f"{planned.spec.job_id}.json"
        job.write_text(planned.spec.model_dump_json())
        argv = [*PRISM, "launch", "--ranks", str(planned.spec.ranks), "--", *PRISM]
        argv += ["run", planned.spec.scenario, "--job", str(job), "--out", str(out)]
        proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
        codes.append((planned.job, proc.returncode))
        errors += proc.stderr.decode().splitlines()[-3:] if proc.returncode else []

    assert codes == [("evalset-8", 0), ("evalset-64", 0)], errors
    records = sorted(out.glob("*.json"))
    reads = {
        (phase["world_size"], phase["name"], phase["ops"])
        for rec in map(json.loads, (r.read_text() for r in records))
        for phase in rec["phases"]
    }
    assert reads == {(2, "read-65536", 32), (4, "read-65536", 64)}
    argv = [*PRISM, "report", *map(str, records), "--plan", str(plan), "--json"]
    proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
    assert proc.returncode == 0, proc.stderr.decode()
    assert json.loads(proc.stdout)["verdict"] == "pass"


# The params of generation-broadcast.yaml shrunk to a bed, every job on 4 ranks of
# one node, whose readers judge the writer under same_node.
POINTER_BED = {
    "file_size": "4KiB",
    "placement": "same_node",
    "replaces": 5,
    "replace_interval_ms": 200,
    "read_interval_ms": 50,
    "timeout_s": 10,
}


@pytest.mark.parametrize("fs", ["ext4", "xfs"])
def test_generation_broadcast_on_bed(
    fs: str, beds: dict[str, Path], tmp_path: Path
) -> None:
    """Both jobs run with `local` on the other bed, every read of a version is
    whole and current, and the plan passes."""
    other = "xfs" if fs == "ext4" else "ext4"
    doc = yaml.safe_load(
        (ROOT / "examples/plans/generation-broadcast.yaml").read_text()
    )
    doc["targets"] = {"fs": str(beds[fs]), "local": str(beds[other])}
    doc["defaults"]["repeat"] = 1
    doc["jobs"] = [
        {**job, "ranks": 4, "params": {**job["params"], **POINTER_BED}, "matrix": {}}
        for job in doc["jobs"]
    ]
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(doc))
    out = tmp_path / "records"
    codes: list[tuple[str, int]] = []
    errors: list[str] = []
    for planned in expand(load_plan(plan)):
        job = tmp_path / f"{planned.spec.job_id}.json"
        job.write_text(planned.spec.model_dump_json())
        argv = [*PRISM, "launch", "--ranks", "4", "--", *PRISM, "run"]
        argv += [planned.spec.scenario, "--job", str(job), "--out", str(out)]
        proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
        codes.append((planned.job, proc.returncode))
        errors += proc.stderr.decode().splitlines()[-3:] if proc.returncode else []

    assert codes == [("pointer", 0), ("pointer-local", 0)], errors
    records = sorted(out.glob("*.json"))
    checks = {
        (s["property"], s["violations"], s["checked"] > 0)
        for rec in map(json.loads, (r.read_text() for r in records))
        for s in rec["semantics"]
    }
    assert checks == {
        ("atomic_replace", 0, True),
        ("no_estale", 0, True),
        ("close_to_open", 0, True),
    }
    argv = [*PRISM, "report", *map(str, records), "--plan", str(plan), "--json"]
    proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
    assert proc.returncode == 0, proc.stderr.decode()
    assert json.loads(proc.stdout)["verdict"] == "pass"


@pytest.mark.parametrize("fs", ["ext4", "xfs"])
def test_image_stage_in_on_bed(fs: str, beds: dict[str, Path], tmp_path: Path) -> None:
    """The stage-in cells at 1 rank, with an image of 64 MiB: the rank reads 5, 9,
    and 64 of its 64 ranges from a cold cache in one op, and the plan passes."""
    doc = yaml.safe_load((ROOT / "examples/plans/image-stage-in.yaml").read_text())
    doc["targets"] = {"fs": str(beds[fs])}
    doc["defaults"]["repeat"] = 1
    job = doc["jobs"][0]
    doc["jobs"] = [
        {
            **job,
            "params": {**job["params"], "file_size": ["64MiB"]},
            "matrix": {**job["matrix"], "ranks": [1]},
        }
    ]
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(doc))
    out = tmp_path / "records"
    codes: list[tuple[str, int]] = []
    errors: list[str] = []
    for planned in expand(load_plan(plan)):
        job_file = tmp_path / f"{planned.spec.job_id}.json"
        job_file.write_text(planned.spec.model_dump_json())
        argv = [*PRISM, "run", planned.spec.scenario, "--job", str(job_file)]
        proc = subprocess.run(
            [*argv, "--out", str(out)], check=False, capture_output=True, timeout=120
        )
        codes.append((planned.job, proc.returncode))
        errors += proc.stderr.decode().splitlines()[-3:] if proc.returncode else []

    assert codes == [("stage-in", 0)] * 3, errors
    records = sorted(out.glob("*.json"))
    reads = sorted(
        (
            rec["params"]["read_fraction"],
            p["cache"]["policy"],
            p["name"],
            p["ops"],
            p["bytes"],
        )
        for rec in map(json.loads, (r.read_text() for r in records))
        for p in rec["phases"]
    )
    mib = 2**20
    assert reads == [
        (0.064, "cold", "read-67108864", 1, 5 * mib),
        (0.13, "cold", "read-67108864", 1, 9 * mib),
        (1.0, "cold", "read-67108864", 1, 64 * mib),
    ]
    argv = [*PRISM, "report", *map(str, records), "--plan", str(plan), "--json"]
    proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
    assert proc.returncode == 0, proc.stderr.decode()
    assert json.loads(proc.stdout)["verdict"] == "pass"
