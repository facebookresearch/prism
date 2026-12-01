# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The run summary and the evidence page of `prism report --out` on the scrubbed
local gate records equal what `support.report_oracle` recomputes from the records,
check by check: without a plan, with the local-smoke plan and a plan with no
criteria, with each local record repeated and its `data.write` phase split into
directions, with local records as plan jobs, and with local records as the sides
of two plan jobs' A/B criteria that share a baseline, which the local set does
not have, also with those targets renamed by `--label`, with local writes swept
over file size in one record and in one record per size, beside neighbors of
1 and 2 ranks and of two lead times, and with writes swept over ranks on two targets
that place ranks on nodes apart, beside reads whose ranks fix their file size,
creates whose ranks move only with two file sizes, writes of two scenario versions
at disjoint rank counts, and the repeats of one job id on three node counts. The
planted set also adds a neighbor effect, backend bytes, and semantics violations
for C12 to C14. The oracle also catches a planted change at each level.
Each report leaves out the CSV tables and the explorer pages, which no check reads."""

import io
import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stdout
from dataclasses import replace
from datetime import timedelta
from itertools import takewhile
from pathlib import Path
from typing import Any

import pytest
import yaml
from support import report_oracle as oracle
from support.records import T0, make_phase, make_record

from prism_bench import export
from prism_bench.cli import main
from prism_bench.plan.expand import expand, load_plan
from prism_bench.plan.model import NeighborSpec
from prism_bench.scenarios import REGISTRY, load_scenario

TESTS = Path(__file__).resolve().parents[1]
GATE_RECORDS = TESTS / "fixtures" / "gate-records"
SMOKE = TESTS.parent / "examples" / "plans" / "local-smoke.yaml"
BARE = TESTS.parent / "examples" / "plans" / "posix-semantics.yaml"
AB = TESTS / "fixtures" / "plans" / "ab-publish.yaml"
RETRIED = "metadata.create-20261023T041259Z-316eb050.json"
BTRFS_SAVE = "checkpoint.torch_save-20261023T041434Z-43c98504.json"
# The local-smoke job_ids of create and of write at 4 ranks, repeats 2, 0, and 1.
SMOKE_JOBS = {
    "metadata.create": ("d9807fd8c976", "88ee3ff5c73a", "9a5eb21041a5"),
    "data.write": ("b13440e341f2", "775ceb003797", "617dd901e3e4"),
}
# The ab-publish job_ids of repeats 0, 1, and 2, by target path. Both jobs share
# the sshfs ones.
AB_JOBS = {
    "/mnt/btrfs": ("129b19050dcc", "e1317782f8c4", "60835e09e72a"),
    "/mnt/sshfs": ("57c5b6e69101", "a8da99314aa2", "dc3e15b1700b"),
    "/mnt/btrfs2": ("13e6dbab22b2", "f432bea45d11", "156ccd2310c8"),
}
NEIGHBOR = {
    "scenario": "data.write",
    "params": {},
    "ranks": 2,
    "target": None,
    "placement": "separate_nodes",
    "lead_s": 1.0,
    "tail_s": 1.0,
    "qos_cap_bps": None,
}
EFFECT = {
    "covered": True,
    "slowdown_p99": 2.5,
    "throughput_retained": 0.5,
    "neighbor_bps": 2.5e8,
    "baseline_drift": 0.9,
    "qos_cap_ratio": None,
}


def job_params(plan: Path) -> dict[str, dict[str, Any]]:
    """Return the params of each job of `plan` by `job_id`, as `prism run --job`
    records them, so a record given a job id also ran that job's params."""
    return {p.spec.job_id: p.spec.params for p in expand(load_plan(plan))}


def repeat(doc: dict[str, Any], hour: int, num: int, den: int) -> dict[str, Any]:
    """Return `doc` as a repeat of its cell started `hour` hours later, with its
    rates and latencies times `num / den`."""
    doc = json.loads(json.dumps(doc))
    doc["run_id"] += f"-h{hour}"
    for k in ("started_at", "finished_at"):
        doc[k] = doc[k].replace("T04", f"T{4 + hour:02}")
    for p in doc["phases"]:
        p["throughput_bps"] *= num / den
        p["ops_per_s"] *= num / den
        lat = p["latency"]
        lat |= {
            k: v * num // den
            for k, v in lat.items()
            if k.endswith("_ns") and v is not None
        }
    return doc


def mixed(doc: dict[str, Any]) -> dict[str, Any]:
    """Return `doc` with a quarter of each phase read and the rest written, as a
    mixed fio phase records its directions."""
    for p in doc["phases"]:
        p["directions"] = {
            d: {
                "bytes": p["bytes"] * share // 4,
                "ops": p["ops"] * share // 4,
                "throughput_bps": p["throughput_bps"] * share / 4,
                "ops_per_s": p["ops_per_s"] * share / 4,
                "latency": p["latency"],
            }
            for d, share in (("read", 1), ("write", 3))
        }
    return doc


def on_ranks(phase: dict[str, Any], ranks: int) -> dict[str, Any]:
    """Return `phase` as run by its first `ranks` ranks, with the `straggler_ratio`
    of the durations of those with ops, the longest over the lower median."""
    per_rank = phase["per_rank"][:ranks]
    durations = sorted(x["duration_ns"] for x in per_rank if x["ops"])
    straggler = durations[-1] / durations[(len(durations) - 1) // 2]
    return phase | {
        "world_size": ranks,
        "per_rank": per_rank,
        "straggler_ratio": straggler,
    }


def neighbored(doc: dict[str, Any]) -> dict[str, Any]:
    """Return `doc` as a noisy-neighbor job started 3 hours later: the victim runs
    its measured phase in passes quiet_pre, contended, and quiet_post at 1, 1/2,
    and 9/10 of its rates, and the neighbor runs it contended at 1/4. The
    contended victim phase holds the job's `neighbor_effect`."""
    doc = repeat(doc, 3, 1, 1) | {"neighbor": NEIGHBOR}
    measured = next(p for p in doc["phases"] if p["kind"] == "measured")
    doc["phases"] = [p for p in doc["phases"] if p is not measured]
    for role, pass_, share in (
        ("victim", "quiet_pre", 1),
        ("victim", "contended", 0.5),
        ("neighbor", "contended", 0.25),
        ("victim", "quiet_post", 0.9),
    ):
        p = json.loads(json.dumps(measured)) | {"role": role, "pass": pass_}
        p["throughput_bps"] *= share
        p["ops_per_s"] *= share
        doc["phases"].append(p)
    doc["phases"][-3]["neighbor_effect"] = EFFECT
    return doc


def declared() -> oracle.Declared:
    """Return each registered scenario's `Params.added_at_defaults`."""
    return {name: load_scenario(name).Params.added_at_defaults for name in REGISTRY}


@contextmanager
def checked_outputs() -> Iterator[None]:
    """Leave the CSV tables and the explorer pages out of what `prism report --out`
    writes, since the checks read only `summary.json`, `evidence.html`, and the
    printed JSON."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(export, "write_csv", lambda summary, out, *, doc=None: [])
        patch.setattr(export, "write_explorer", lambda runs, summary, out, each: [])
        yield


def report(files: list[Path], dest: Path, plan: Path | None = None) -> oracle.Run:
    """Run `prism report FILES --out DEST --json [--plan PLAN]` under
    `checked_outputs` and load what it wrote, with every cell `expand` plans from
    PLAN, shared baseline cells under each job that lists them, and PLAN itself."""
    printed, doc, jobs = io.StringIO(), {}, {}
    args = [] if plan is None else ["--plan", str(plan)]
    with redirect_stdout(printed), checked_outputs():
        main(["report", *map(str, files), "--out", str(dest), "--json", *args])
    if plan is not None:
        planned = [
            (p.job, p.spec.model_dump(mode="json")) for p in expand(load_plan(plan))
        ]
        doc = yaml.safe_load(plan.read_text())
        jobs = oracle.plan_jobs(planned, doc["targets"])
    return oracle.Run(
        records=[json.loads(p.read_text()) for p in files],
        summary=json.loads((dest / "summary.json").read_text()),
        page=(dest / "evidence.html").read_text(),
        report=json.loads(printed.getvalue()),
        declared=declared(),
        jobs=jobs,
        plan=doc,
    )


def report_runs(folders: dict[str, Path], dest: Path) -> oracle.Run:
    """Run `prism report --run NAME=FOLDER... --out DEST --json` under
    `checked_outputs` and load what it wrote, with the run name of each record."""
    printed, records, runs = io.StringIO(), [], {}
    for name, folder in folders.items():
        for path in sorted(folder.glob("*.json")):
            records.append(json.loads(path.read_text()))
            runs[records[-1]["run_id"]] = name
    args = [
        w for name, folder in folders.items() for w in ("--run", f"{name}={folder}")
    ]
    with redirect_stdout(printed), checked_outputs():
        main(["report", *args, "--out", str(dest), "--json"])
    return oracle.Run(
        records=records,
        summary=json.loads((dest / "summary.json").read_text()),
        page=(dest / "evidence.html").read_text(),
        report=json.loads(printed.getvalue()),
        declared=declared(),
        runs=runs,
    )


def backend(docs: list[dict[str, Any]]) -> None:
    """Give each phase of the first repeat the backend bytes just inside the
    over-report limit of 105/100, and of the second one byte fewer, both after a
    cold cache, and the same bytes to the third after a warm cache."""
    cold = {"policy": "cold", "drop_method": "fadvise", "residency_before_pct": 0.0}
    warm = {"policy": "warm", "drop_method": "none", "residency_before_pct": 100.0}
    for doc, short, cache in zip(docs, (0, 1, 1), (cold, cold, warm)):
        for p in doc["phases"]:
            p["server_observed_bytes"] = -(-p["bytes"] * 100 // 105) - short
            p["cache"] = cache


def violated(doc: dict[str, Any]) -> dict[str, Any]:
    """Return `doc` as a failed run started 5 hours later whose checks found 3
    violations: `verify_mismatch` when a check was promised, else `io_error`."""
    doc = repeat(doc, 5, 1, 1)
    for c in doc["semantics"]:
        c |= {"violations": 3, "example": "planted"}
    promised = any(c["promised"] for c in doc["semantics"])
    kind = "verify_mismatch" if promised else "io_error"
    return doc | {
        "status": "failed",
        "error": {"kind": kind, "message": "planted", "rank": 0},
    }


def planted(folder: Path) -> None:
    """Write each local record to `folder` as three repeats at 1, 1/2, and 1/4
    times its rates and latencies, so the lower median, min, and max differ and the
    median repeat is neither the first nor the lowest. At 1/2 the sshfs save's
    median op is under 1 s, so C7 draws that repeat. Each second repeat has
    degraded timing, so a cell's caveats are not its first repeat's. In one cell
    the second and third repeats share a `job_id` and the later one failed, so
    selection keeps the earlier `ok` one, and the lower median of the two kept
    repeats is the second. Each `data.write` record is also written as a
    `neighbored` job, whose row labels carry its roles and passes. The first two
    repeats get `backend` bytes, and each record with checks also runs as a
    `violated` failed run, on btrfs a promised violation. The btrfs save's
    first repeat records one op of 3.2 s, as a phase of one op does, with no
    percentiles, so it has no per-second rate. Every record holds a
    `scenario_version`, which its cell keys on."""
    for path in (GATE_RECORDS / "local").glob("*.json"):
        base = json.loads(path.read_text()) | {"scenario_version": 1}
        docs = [
            repeat(base, h, num, den)
            for h, num, den in ((0, 1, 1), (1, 1, 2), (2, 1, 4))
        ]
        for p in docs[1]["phases"]:
            p["timing_quality"] = "degraded"
        if path.name == BTRFS_SAVE:
            lat = docs[0]["phases"][0]["latency"]
            lat |= dict.fromkeys(("p50_ns", "p90_ns", "p99_ns", "p999_ns"))
            lat |= {"n": 1, "min_ns": lat["max_ns"], "mean_ns": lat["max_ns"]}
        if path.name == RETRIED:
            for d in docs[1:]:
                d["job_id"] = "retried"
            docs[2] |= {
                "status": "failed",
                "error": {"kind": "io_error", "message": "planted", "rank": 0},
            }
        backend(docs)
        if base["scenario"] == "data.write":
            docs.append(neighbored(base))
        if base["semantics"]:
            docs.append(violated(base))
        for i, doc in enumerate(docs):
            if doc["scenario"] == "data.write":
                doc = mixed(doc)
            (folder / f"r{i}-{path.name}").write_text(json.dumps(doc))


def split(folder: Path, old: Path, new: Path) -> None:
    """Write the `planted` records of `folder` as two runs. `old` holds repeats 0
    and 1 and each neighbor job, `new` repeat 2, each neighbor job again at half
    its rates, and the failed runs. A neighbor job has one `job_id` in both runs,
    as one plan run twice gives it, so each run selects its own. So most
    workloads pair, and the retried create, whose repeat 2 failed, and the btrfs
    save, which `new` lacks, pair with nothing."""
    for path in folder.glob("*.json"):
        doc = json.loads(path.read_text())
        if doc["neighbor"] is not None:
            doc["job_id"] = "noisy"
            (new / path.name).write_text(json.dumps(repeat(doc, 1, 1, 2)))
        if doc["neighbor"] is not None or path.name.startswith(("r0-", "r1-")):
            (old / path.name).write_text(json.dumps(doc))
        elif path.name != f"r2-{BTRFS_SAVE}":
            (new / path.name).write_text(path.read_text())


def matched(folder: Path) -> None:
    """Write the local records to `folder`, with the btrfs create and write each
    as three local-smoke jobs at 1, 1/2, and 1/4 times its rates whose
    `repeat_index` by start is 2, 0, 1, so they take the plan's target label and
    repeat. The write repeats take the criterion's phase name and 1/20 of their
    rates, so C2 shows a pass, a fail, and an inconclusive row."""
    params = job_params(SMOKE)
    for path in (GATE_RECORDS / "local").glob("*.json"):
        base = json.loads(path.read_text())
        ids = SMOKE_JOBS.get(base["scenario"], ())
        if base["target"]["fs_type"] != "btrfs" or not ids:
            (folder / path.name).write_text(json.dumps(base))
            continue
        slow = 20 if base["scenario"] == "data.write" else 1
        for hour, (job_id, den) in enumerate(zip(ids, (1, 2, 4))):
            doc = repeat(base, hour, 1, den * slow)
            doc |= {"job_id": job_id, "params": params[job_id]}
            if slow > 1:
                doc["phases"][0]["name"] = "write-33554432"
            (folder / f"r{hour}-{path.name}").write_text(json.dumps(doc))


def paired(folder: Path) -> None:
    """Write the btrfs and sshfs swarm publish records to `folder` as the
    ab-publish jobs of repeats 0, 1, and 2 at 1, 1/2, and 1/4 times their rates,
    each pass an hour after the last, so both sides of each pass run before the
    next and the plan's comparisons are interleaved. The btrfs records also run
    as btrfs2 on another platform."""
    params = job_params(AB)
    for path in (GATE_RECORDS / "local").glob("swarm.publish-*.json"):
        base = json.loads(path.read_text())
        copies = [base]
        if base["target"]["fs_type"] == "btrfs":
            other = json.loads(json.dumps(base))
            other["run_id"] += "-b2"
            other["target"] |= {"path_template": "/mnt/btrfs2", "path": "/mnt/btrfs2"}
            other["tool"]["platform"] = "Linux-other-x86_64"
            copies.append(other)
        for doc in copies:
            ids = AB_JOBS[doc["target"]["path"]]
            for hour, (job_id, den) in enumerate(zip(ids, (1, 2, 4))):
                out = repeat(doc, hour, 1, den)
                out |= {"job_id": job_id, "params": params[job_id]}
                (folder / f"r{hour}-{out['run_id']}.json").write_text(json.dumps(out))


def swept(folder: Path) -> None:
    """Write each local `data.write` record to `folder` as the phase `write-<size>`
    of `file_size` 4 KiB, 64 KiB, and 1 MiB, one record per size at 1, 2, and 3
    times its rates, and one record of all three sizes, whose cells meet the
    one-size records' at each size and so draw a line of their own. Each
    one-size record also runs as a `neighbored` job beside a neighbor of 1 rank
    and of 2 ranks, which sweep apart. The record of three sizes also runs as
    two neighbor jobs that differ only in `lead_s`, at 1 and 2 times its rates,
    which the summary tells apart only by cell."""
    sizes = [4096, 65536, 1048576]
    for path in (GATE_RECORDS / "local").glob("data.write-*.json"):
        base = json.loads(path.read_text())
        measured = next(p for p in base["phases"] if p["kind"] == "measured")
        docs = []
        for i, size in enumerate(sizes):
            doc = repeat(base, i, i + 1, 1) | {"params": {"file_size": [size]}}
            next(p for p in doc["phases"] if p["kind"] == "measured")["name"] = (
                f"write-{size}"
            )
            docs.append(doc)
            for ranks in (1, 2):
                job = neighbored(doc)
                job["run_id"] += f"-n{ranks}"
                job["neighbor"] = NEIGHBOR | {"ranks": ranks}
                job["phases"][-2] = on_ranks(job["phases"][-2], ranks)
                docs.append(job)
        whole = repeat(base, 4, 1, 1) | {"params": {"file_size": sizes}}
        whole["phases"] = [p for p in whole["phases"] if p["kind"] != "measured"]
        whole["phases"] += [measured | {"name": f"write-{s}"} for s in sizes]
        docs.append(whole)
        for i, lead_s in enumerate((1.0, 5.0)):
            job = repeat(whole, 5, i + 1, 1)
            job |= {"run_id": f"{job['run_id']}-l{i}"}
            job["neighbor"] = NEIGHBOR | {"lead_s": lead_s}
            victims = [p for p in job["phases"] if p["kind"] == "measured"]
            for p in victims:
                p |= {"role": "victim", "pass": "contended"}
            job["phases"].append(on_ranks(victims[0], 2) | {"role": "neighbor"})
            docs.append(job)
        for doc in docs:
            (folder / f"{doc['run_id']}.json").write_text(json.dumps(doc))


def ranked(folder: Path) -> None:
    """Write records to `folder` that sweep each placement coordinate. `data.write`
    runs 8 ranks per node on 1, 2, and 4 nodes of `/mnt/a`, and 4 ranks per node
    on 1, 2, 4, and 8 nodes of `/mnt/b` at half the rate, so one sweep over nodes
    draws a line per target and its linear line starts on `/mnt/b`. The first
    cell runs three repeats whose ops take 10.000, 10.002, and 10.004 ms, which
    print as one value. `data.read` reads 4 KiB, 64 KiB, and 1 MiB files at 1
    rank on `/mnt/c` and at 8 ranks on `/mnt/d`, so the sweep over file_size
    names both rank counts. `metadata.create` runs 1, 2, and 4 ranks on one node
    of `/mnt/e`, which sweeps over ranks, and on `/mnt/f` a file size that moves
    with the rank count, whose lines take one point each. `data.read` also runs
    4, 8, and 16 ranks on 3, 6, and 12 nodes of `/mnt/i`, which sweeps over nodes
    at 1.33 ranks per node. `coord.replace` runs `read_interval_ms` 0.0, 1.0, and
    0.25 on `/mnt/g`, a categorical axis. A neighbor job on `/mnt/h` writes 4
    KiB, 64 KiB, and 1 MiB files from 4 victim ranks on 2 nodes beside 1 neighbor
    rank on a third node, so its hovers give the victim's 2 nodes, not the job's
    3. `data.write` on `/mnt/j` runs version 1 at 1 rank and version 2 at 2, 4,
    and 8 ranks, so only version 2 sweeps over ranks, its linear line from 2
    ranks. `data.write` on `/mnt/k` runs three repeats of 4 ranks on 1, 2, and 4
    nodes, repeat k with job id `k<k>` on each node count, as a plan's job ids
    leave nodes out, and then a retry of `k0` on 4 nodes, so each node count
    selects three records and the retry replaces the first 4-node one."""
    layouts = {
        ("data.write", "/mnt/a"): [(8, 1, 0, 4096), (8, 1, 1, 4096)]
        + [(8, 1, 2, 4096), (16, 2, 0, 4096), (32, 4, 0, 4096)],
        ("data.write", "/mnt/b"): [(4, 1, 0, 4096), (8, 2, 0, 4096)]
        + [(16, 4, 0, 4096), (32, 8, 0, 4096)],
        ("data.read", "/mnt/c"): [(1, 1, 0, 4096), (1, 1, 0, 65536)]
        + [(1, 1, 0, 1048576)],
        ("data.read", "/mnt/d"): [(8, 1, 0, 4096), (8, 1, 0, 65536)]
        + [(8, 1, 0, 1048576)],
        ("metadata.create", "/mnt/e"): [(1, 1, 0, 4096), (2, 1, 0, 4096)]
        + [(4, 1, 0, 4096)],
        ("metadata.create", "/mnt/f"): [(1, 1, 0, 4096), (2, 1, 0, 65536)]
        + [(4, 1, 0, 1048576)],
        ("data.read", "/mnt/i"): [(4, 3, 0, 4096), (8, 6, 0, 4096)]
        + [(16, 12, 0, 4096)],
    }
    for t, ((scenario, path), layout) in enumerate(layouts.items()):
        kind = scenario.removeprefix("data.")
        for i, (ranks, nodes, slow, size) in enumerate(layout):
            name = f"{kind}-{size}" if scenario.startswith("data.") else "create"
            wall = 10**9 + 200_000 * slow
            rate = 2 * 10**8 // (t + 1)
            shares = [(k * nodes // ranks, wall, rate, 100) for k in range(ranks)]
            r = make_record(
                make_phase(shares, name=name),
                scenario=scenario,
                params={"file_size": [size]},
                path=path,
                started_at=T0 + timedelta(minutes=10 * t + i),
            )
            (folder / f"{r.run_id}.json").write_text(r.model_dump_json())
    for i, ms in enumerate([0.0, 1.0, 0.25]):
        r = make_record(
            make_phase([(0, 10**9, 10**8 * (i + 1), 100)], name="replace"),
            scenario="coord.replace",
            params={"read_interval_ms": ms},
            path="/mnt/g",
            started_at=T0 + timedelta(minutes=80 + i),
        )
        (folder / f"{r.run_id}.json").write_text(r.model_dump_json())
    neighbor = NeighborSpec(ranks=1, scenario="data.read", params={})
    for i, size in enumerate([4096, 65536, 1048576]):
        victim = [(n, 10**9, size * 100, 100) for n in (0, 0, 1, 1)]
        r = make_record(
            make_phase(victim, name=f"write-{size}", role="victim", pass_="contended"),
            make_phase(
                [(2, 10**9, 10**8, 100)],
                first_rank=4,
                name="read-4096",
                role="neighbor",
                pass_="contended",
            ),
            params={"file_size": [size]},
            path="/mnt/h",
            started_at=T0 + timedelta(minutes=90 + i),
        ).model_copy(update={"neighbor": neighbor})
        (folder / f"{r.run_id}.json").write_text(r.model_dump_json())
    for i, (ranks, version) in enumerate([(1, 1), (2, 2), (4, 2), (8, 2)]):
        r = make_record(
            make_phase([(0, 10**9, 10**8, 100)] * ranks, name="write-4096"),
            params={"file_size": [4096]},
            path="/mnt/j",
            started_at=T0 + timedelta(minutes=100 + i),
        ).model_copy(update={"scenario_version": version})
        (folder / f"{r.run_id}.json").write_text(r.model_dump_json())
    places = {1: [0] * 4, 2: [0, 0, 1, 1], 4: [0, 1, 2, 3]}
    runs = [(n, k) for n in places for k in range(3)] + [(4, 0)]
    for i, (n, k) in enumerate(runs):
        r = make_record(
            make_phase([(node, 10**9, 10**8 * (i + 1), 100) for node in places[n]]),
            job_id=f"k{k}",
            path="/mnt/k",
            started_at=T0 + timedelta(minutes=110 + i),
        )
        (folder / f"{r.run_id}.json").write_text(r.model_dump_json())


class Reports(dict[str, oracle.Run]):
    """Each set's run by name, reported when a test first reads it. Each xdist
    worker builds its own module fixture, so a worker reports only the sets its
    tests read."""

    def __init__(self, make: Callable[[str], oracle.Run]) -> None:
        super().__init__()
        self._make = make

    def __missing__(self, name: str) -> oracle.Run:
        self[name] = run = self._make(name)
        return run


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, oracle.Run]:
    repeats = tmp_path_factory.mktemp("planted-records")
    planted(repeats)
    jobs = tmp_path_factory.mktemp("matched-records")
    matched(jobs)
    ab = tmp_path_factory.mktemp("paired-records")
    paired(ab)
    sizes = tmp_path_factory.mktemp("swept-records")
    swept(sizes)
    ranks = tmp_path_factory.mktemp("ranked-records")
    ranked(ranks)
    sets = {
        "local": (GATE_RECORDS / "local", None),
        "local-plan": (GATE_RECORDS / "local", SMOKE),
        "bare-plan": (GATE_RECORDS / "local", BARE),
        "planted": (repeats, None),
        "planted-plan": (jobs, SMOKE),
        "ab-plan": (ab, AB),
        "swept": (sizes, None),
        "ranked": (ranks, None),
    }
    old, new = tmp_path_factory.mktemp("old"), tmp_path_factory.mktemp("new")
    split(repeats, old, new)

    def make(name: str) -> oracle.Run:
        dest = tmp_path_factory.mktemp(name)
        if name == "split":
            return report_runs({"old": old, "new": new}, dest)
        folder, plan = sets[name]
        return report(sorted(folder.glob("*.json")), dest, plan)

    return Reports(make)


# The values each check compares, in `CHECKS` order, so a check that silently
# compares nothing fails here.
@pytest.mark.parametrize(
    ("name", "counts"),
    [
        ("local", [32, 116, 1, 12, 72, 13, 60, 12, 12, 32, 14, 16, 12]),
        ("local-plan", [32, 116, 25, 12, 72, 13, 60, 12, 12, 32, 14, 0, 12]),
        ("bare-plan", [32, 116, 47, 12, 72, 13, 60, 12, 12, 32, 14, 0, 12]),
        ("planted", [32, 554, 1, 40, 258, 44, 215, 43, 77, 54, 45, 18, 40]),
        ("planted-plan", [32, 162, 21, 12, 96, 17, 80, 16, 16, 44, 18, 0, 16]),
        ("ab-plan", [32, 153, 7, 6, 108, 19, 90, 18, 18, 56, 20, 6, 10]),
        ("swept", [32, 900, 1, 76, 456, 77, 342, 76, 124, 2, 78, 36, 25]),
        ("ranked", [32, 752, 1, 38, 276, 95, 316, 46, 49, 2, 48, 20, 45]),
    ],
)
def test_sections_match_records(
    runs: dict[str, oracle.Run], name: str, counts: list[int]
) -> None:
    """Each check of `oracle.CHECKS` finds no mismatch on the report of the set
    `name` and compares `counts` values."""
    results = [check(runs[name]) for check in oracle.CHECKS]
    assert [(r.checked, r.mismatches) for r in results] == [(n, []) for n in counts]


def test_run_sets_match_records(runs: dict[str, oracle.Run]) -> None:
    """On the planted records split into two runs, the comparisons equal what the
    oracle recomputes, so a workload pairs only with itself in the other run."""
    results = [check(runs["split"]) for check in oracle.RUN_CHECKS]
    assert [(r.checked, r.mismatches) for r in results] == [(34, [])]


def _summary(run: oracle.Run, edit: Callable[[dict[str, Any]], object]) -> oracle.Run:
    summary = json.loads(json.dumps(run.summary))
    edit(summary)
    return replace(run, summary=summary)


def _page(run: oracle.Run, old: str, new: str, after: str = "") -> oracle.Run:
    """Replace the first `old` after the text `after` with `new`."""
    at = run.page.index(after) + len(after)
    assert old in run.page[at:]
    return replace(run, page=run.page[:at] + run.page[at:].replace(old, new, 1))


@pytest.mark.parametrize(
    ("name", "check", "plant", "mismatch"),
    [
        pytest.param(
            "local",
            oracle.check_decision_gates,
            lambda run: _page(
                run,
                "records finished ok<small>10 of 11 records",
                "records finished ok<small>11 of 11 records",
            ),
            "page gate records finished ok: expected "
            "('fail', '10 of 11 records, 1 failed or skipped'), "
            "found ('fail', '11 of 11 records, 1 failed or skipped')",
            id="gate-page-count",
        ),
        pytest.param(
            "local",
            oracle.check_decision_gates,
            lambda run: _page(
                run,
                "records in cells with final findings<small>11 of 11 records",
                "records in cells with final findings<small>10 of 11 records",
            ),
            "page gate records in cells with final findings: "
            "expected ('ok', '11 of 11 records'), found ('ok', '10 of 11 records')",
            id="gate-page-cells-with-final-findings-count",
        ),
        pytest.param(
            "local",
            oracle.check_decision_gates,
            lambda run: _page(
                run,
                "records hold no kept defect<small>11 of 11 records",
                "records hold no kept defect<small>10 of 11 records",
            ),
            "page gate records hold no kept defect: expected "
            "('ok', '11 of 11 records'), found ('ok', '10 of 11 records')",
            id="gate-page-kept-defect-count",
        ),
        pytest.param(
            "planted",
            oracle.check_decision_gates,
            lambda run: _summary(
                run,
                lambda s: next(
                    g for g in s["gates"] if g["gate"] == "timing good"
                ).update(passed=0),
            ),
            "summary gate timing good",
            id="gate-summary-count",
        ),
        pytest.param(
            "planted",
            oracle.check_metrics,
            lambda run: _summary(run, lambda s: s["metrics"][0].update(value=1.0)),
            "summary metric ",
            id="metrics-summary-value",
        ),
        pytest.param(
            "planted",
            oracle.check_workloads,
            lambda run: _summary(run, lambda s: s["cells"][0].update(repeats=9)),
            "summary cell",
            id="workload-summary-repeats",
        ),
        pytest.param(
            "local",
            oracle.check_c07_per_second,
            lambda run: _summary(run, lambda s: s["seconds"].pop()),
            "summary seconds",
            id="c7-summary-second",
        ),
        pytest.param(
            "local",
            oracle.check_c10_rank_load,
            lambda run: _summary(run, lambda s: s["ranks"][0].update(load_ratio=0.5)),
            "summary rank",
            id="c10-summary-load",
        ),
        pytest.param(
            "planted",
            oracle.check_c12_neighbor,
            lambda run: _summary(
                run,
                lambda s: next(p for p in s["phases"] if p["covered"]).update(
                    covered=False
                ),
            ),
            "summary effect",
            id="c12-summary-effect",
        ),
        pytest.param(
            "planted",
            oracle.check_c13_semantics_grid,
            lambda run: _summary(run, lambda s: s["semantics"].pop()),
            "summary check",
            id="c13-summary-failed-run",
        ),
        pytest.param(
            "planted",
            oracle.check_c13_semantics_grid,
            lambda run: _summary(run, lambda s: s["semantics"][0].update(hosts=2)),
            "summary check",
            id="c13-summary-hosts",
        ),
        pytest.param(
            "planted",
            oracle.check_c13_semantics_grid,
            lambda run: _page(
                run, '<span class="err">verify_mismatch', '<span class="err">io_error'
            ),
            "page ledger lists",
            id="c13-page-ledger",
        ),
        pytest.param(
            "planted",
            oracle.check_c14_backend_bytes,
            lambda run: _page(
                run, "<td>1.05</td><td>✓</td>", "<td>1.05</td><td>✗ over-report</td>"
            ),
            "page table rows",
            id="c14-page-check",
        ),
        pytest.param(
            "split",
            oracle.check_c15_comparisons,
            lambda run: _summary(run, lambda s: s["comparisons"].pop()),
            (
                "summary comparison ('old fuse.sshfs:/mnt/sshfs', "
                "'new fuse.sshfs:/mnt/sshfs', 'swarm.publish ranks=4', 'publish'"
            ),
            id="run-comparisons-summary-row",
        ),
        pytest.param(
            "local",
            oracle.check_c15_comparisons,
            lambda run: _summary(
                run, lambda s: s["comparisons"][0].update(target_repeats=0)
            ),
            "summary comparison",
            id="comparisons-summary-repeats",
        ),
        pytest.param(
            "planted",
            oracle.check_ledger,
            lambda run: _page(run, 'data-status="superseded"', 'data-status="ok"'),
            "page ledger row ",
            id="ledger-page-status",
        ),
    ],
)
def test_planted_change_is_caught(
    runs: dict[str, oracle.Run],
    name: str,
    check: Callable[[oracle.Run], oracle.Result],
    plant: Callable[[oracle.Run], oracle.Run],
    mismatch: str,
) -> None:
    found = check(plant(runs[name])).mismatches
    assert [m[: len(mismatch)] for m in found[:1]] == [mismatch]


def test_label_renames_plan_pairs(tmp_path: Path) -> None:
    """`--label` renames plan targets, and each `baseline_target` criterion still
    compares its two sides under their new names, which its `criteria` row, its
    finding, and the text report's criteria table print."""
    records = tmp_path / "records"
    records.mkdir()
    paired(records)
    out = tmp_path / "out"
    labels = ["--label", "sshfs=BASE", "--label", "btrfs=FAST"]
    argv = [str(records), "--plan", str(AB), *labels, "--out", str(out)]
    text = io.StringIO()
    with redirect_stdout(text):
        assert main(["report", *argv]) == 5
    summary = json.loads((out / "summary.json").read_text())
    assert sorted((c["baseline"], c["target"]) for c in summary["comparisons"]) == [
        *[("BASE", "FAST")] * 3,
        *[("BASE", "btrfs2")] * 3,
    ]
    assert [(c["target"], c["baseline_target"]) for c in summary["criteria"]] == [
        ("FAST", "BASE"),
        ("FAST", "BASE"),
        ("btrfs2", "BASE"),
    ]
    (finding,) = (f for f in summary["findings"] if f["kind"].startswith("criterion"))
    assert finding["detail"].startswith(
        "swarm.publish publish ops_per_s on FAST / BASE at ranks=4: median of 3"
    )
    lines = text.getvalue().splitlines()
    head = next(i for i, line in enumerate(lines) if line.startswith("benchmark "))
    rows = takewhile(bool, lines[head + 1 :])
    assert [re.split(r"\s{2,}", row)[2] for row in rows] == [
        "FAST / BASE",
        "FAST / BASE",
        "btrfs2 / BASE",
    ]
