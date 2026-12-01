# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The A/B comparisons: each side's numbers on literal ranges, the reasons,
confounds, and interleaving each row reports, which neighbor jobs pair across
runs, the issues register's note of server addresses, and the golden
`comparisons.csv` and semantics section, and how the text report prints a
ratio."""

import re
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from support.dashboard import section
from support.golden import read_golden
from support.records import T0, make_phase, make_record

from prism_bench.dashboard.page import render_evidence
from prism_bench.export import write_csv
from prism_bench.plan.evaluate import evaluate
from prism_bench.plan.expand import expand
from prism_bench.plan.model import NeighborSpec, QualificationPlan
from prism_bench.record import Pass, Property, RunRecord, SemanticsCheck
from prism_bench.summary import Summary, build_summary
from prism_bench.units import ratio_text

SECOND = 10**9


def run(
    minute: int,
    ops: int,
    *,
    path: str = "/mnt/a",
    fs_type: str = "ext4",
    scenario: str = "metadata.create",
    nbytes: int = 0,
    semantics: Sequence[SemanticsCheck] = (),
    skew_bound_ns: int = 0,
) -> RunRecord:
    """Return a one-rank record whose phase makes `ops` ops of `nbytes` in all in
    one second, so `ops_per_s` is `ops` and every latency `SECOND // ops`."""
    name = "create" if scenario == "metadata.create" else "write-1048576"
    return make_record(
        make_phase([(0, SECOND, nbytes, ops)], name=name, skew_bound_ns=skew_bound_ns),
        scenario=scenario,
        path=path,
        fs_type=fs_type,
        started_at=T0 + timedelta(minutes=minute),
        semantics=semantics,
    )


def arms(
    base: Sequence[int], target: Sequence[int], fs_type: str = "xfs"
) -> list[RunRecord]:
    """`metadata.create` repeats of `base` ops on ext4 `/mnt/a`, then `target` ops
    on `/mnt/b` of `fs_type`."""
    a = [run(i, ops) for i, ops in enumerate(base)]
    b = [
        run(10 + i, ops, path="/mnt/b", fs_type=fs_type) for i, ops in enumerate(target)
    ]
    return a + b


def rows(summary: Summary, metric: str) -> list[dict[str, Any]]:
    return [r.model_dump() for r in summary.comparisons if r.metric == metric]


@pytest.mark.parametrize(
    ("base", "target", "metric", "expected"),
    [
        pytest.param(
            [100, 110, 120],
            [130, 140, 150],
            "ops_per_s",
            (110.0, 140.0, 100.0, 120.0, 130.0, 150.0, 3, 3, [], []),
            id="three-repeats",
        ),
        pytest.param(
            [100, 110],
            [130, 140, 150],
            "ops_per_s",
            (100.0, 140.0, 100.0, 110.0, 130.0, 150.0, 2, 3, [], []),
            id="two-repeats",
        ),
        pytest.param(
            [100, 110, 120],
            [130, 140, 150],
            "latency_p99_ns",
            (9_090_909.0, 7_142_857.0, 8_333_333.0, 10_000_000.0, 6_666_666.0)
            + (7_692_307.0, 3, 3, [], []),
            id="latency",
        ),
        pytest.param(
            [150, 50, 60],
            [400, 50, 60],
            "latency_p99_ns",
            None,
            id="partial-null",
        ),
    ],
)
def test_sides(
    base: list[int], target: list[int], metric: str, expected: tuple[Any, ...] | None
) -> None:
    """Medians are lower medians, the lower of the two middle values for an even
    count. A repeat of under 100 ops has no p99, so a cell with such a repeat has
    no p99 and pairs no p99, as a chart under its floor draws none."""
    found = rows(build_summary(arms(base, target)), metric)
    if expected is None:
        assert found == []
        return
    (row,) = found
    fields = ["baseline_median", "target_median", "baseline_min", "baseline_max"]
    fields += ["target_min", "target_max", "baseline_repeats", "target_repeats"]
    fields += ["baseline_reasons", "target_reasons"]
    assert tuple(row[f] for f in fields) == expected
    assert (row["baseline"], row["target"]) == ("ext4:/mnt/a", "xfs:/mnt/b")
    assert row["ratio"] == expected[1] / expected[0]


@pytest.mark.parametrize(
    ("ratio", "text"),
    [(0.5, "0.50x"), (1234.5, "1,234.50x"), (0.00792, "0.0079x"), (None, "-")],
)
def test_ratio_text(ratio: float | None, text: str) -> None:
    """The text report prints a ratio with two decimals, but one under 0.01, such
    as a metadata rate on NFS over its rate on a local disk, with two significant
    digits, so it never reads 0.00x."""
    assert ratio_text(ratio) == text


CREATE: dict[str, Any] = {"name": "create", "scenario": "metadata.create"}
CREATE |= {"target": "xfs", "params": {"files_per_rank": 100}}
WRITE: dict[str, Any] = {"name": "write", "scenario": "data.write", "target": "xfs"}
WRITE |= {"params": {"files_per_rank": 1, "file_size": "1MiB"}}


@pytest.mark.parametrize(
    ("case", "reasons"),
    [
        ("degraded", ([], ["degraded timing"])),
        ("client-busy", (["client not idle"], [])),
    ],
)
def test_reasons_where_evaluate_rejects(
    case: str, reasons: tuple[list[str], list[str]]
) -> None:
    """A row names, per side, why `evaluate` would reject that side's repeats, here
    for the target's degraded timing (a 20 ms skew bound on a 1 s phase) or for a
    busy client on the baseline, beside numbers that it leaves as they are."""
    skew = 20_000_000 if case == "degraded" else 0
    records = [run(i, ops) for i, ops in enumerate([100, 110, 120])]
    records += [
        run(10 + i, ops, path="/mnt/b", fs_type="xfs", skew_bound_ns=skew)
        for i, ops in enumerate([230, 240, 250])
    ]
    if case == "client-busy":
        records[1] = records[1].model_copy(update={"client_idle": False})
    summary = build_summary(records)
    (row,) = rows(summary, "ops_per_s")
    assert row["ratio"] == 240 / 110
    assert (row["baseline_reasons"], row["target_reasons"]) == reasons


FIO_MIXED = Path(__file__).resolve().parents[1] / "fixtures/records/fio-mixed.json"
CRITERIA = {
    "create": {"phase": "create", "metric": "ops_per_s"},
    "quiet": {"phase": "create", "metric": "throughput_bps_lower"},
    "noisy": {"phase": "create", "metric": "ops_per_s"},
    "noisy-2": {"phase": "create", "metric": "ops_per_s"},
    "write": {"phase": "write-1048576", "metric": "throughput_bps_lower"},
    "write-ops": {"phase": "write-1048576", "metric": "ops_per_s"},
}


def ab_plan(vary: list[str], *jobs: dict[str, Any]) -> QualificationPlan:
    """An ext4 against xfs plan of `jobs`, 3 repeats each, with one
    `baseline_target` criterion per job under `vary`."""
    criterion = {"op": ">=", "value": 1, "unit": "ratio", "aggregate": "median"}
    criterion |= {"baseline_target": "ext4", "vary": vary}
    return QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "ext4-vs-xfs",
            "intent": "Is xfs faster than ext4?",
            "targets": {"ext4": "/mnt/a", "xfs": "/mnt/b"},
            "defaults": {"repeat": 3, "ranks": 1},
            "jobs": jobs,
            "criteria": [
                {**criterion, "job": j["name"], **CRITERIA[j["name"]]} for j in jobs
            ],
        }
    )


def planned_records(
    plan: QualificationPlan, ops: dict[str, list[int]], interleaved: bool = True
) -> list[RunRecord]:
    """One record per distinct JobSpec of `plan` with `ops[target path][repeat]`
    ops, in run order, or every `/mnt/a` record first when not `interleaved`."""
    specs = list({p.spec.job_id: p.spec for p in expand(plan)}.values())
    if not interleaved:
        specs.sort(key=lambda s: s.target != "/mnt/a")
    out = []
    for i, s in enumerate(specs):
        assert isinstance(s.target, str)
        n = ops[s.target][s.repeat_index]
        r = run(
            i,
            n,
            path=s.target,
            fs_type=FS_TYPES[s.target],
            scenario=s.scenario,
            nbytes=0 if s.scenario == "metadata.create" else n * 2**20,
        )
        out.append(r.model_copy(update={"job_id": s.job_id, "params": s.params}))
    return out


FS_TYPES = {"/mnt/a": "ext4", "/mnt/b": "xfs", "/mnt/c": "btrfs"}
OPS = {"/mnt/a": [100, 110, 120], "/mnt/b": [130, 140, 150], "/mnt/c": [70, 80, 90]}


def options(records: list[RunRecord], path: str, **update: Any) -> list[RunRecord]:
    """Return `records` with the records on `path` updated: `mount_options`, or a
    `ranks` field."""
    out = []
    for r in records:
        if r.target.path == path and "mount_options" in update:
            target = r.target.model_copy(update=update)
            r = r.model_copy(update={"target": target})
        elif r.target.path == path:
            r = r.model_copy(update={"ranks": r.ranks.model_copy(update=update)})
        out.append(r)
    return out


NOATIME = {"rw": "", "noatime": ""}
NFS_A = {"rw": "", "addr": "10.0.0.1", "clientaddr": "10.0.0.9"}
NFS_A |= {"mountaddr": "10.0.0.1", "mountport": "20048"}
NFS_B = {"rw": "", "addr": "10.0.0.2", "clientaddr": "10.0.0.8"}
NFS_B |= {"mountaddr": "10.0.0.2", "mountport": "635", "noatime": ""}


@pytest.mark.parametrize(
    ("vary", "fs_type", "mounts", "nodes", "expected"),
    [
        pytest.param(
            None, "xfs", (None, NOATIME), None, ["fs_type", "noatime"], id="mount"
        ),
        pytest.param(None, "ext4", None, ["h7"], ["ranks.nodes"], id="client"),
        pytest.param(
            ["fs_type", "noatime"],
            "xfs",
            (None, NOATIME),
            ["h7"],
            ["ranks.nodes"],
            id="varied",
        ),
        pytest.param(
            ["fs_type", "noatime", "clients"],
            "xfs",
            (None, NOATIME),
            ["h7"],
            [],
            id="varied-clients",
        ),
        pytest.param(
            None, "ext4", (NFS_A, NFS_B), None, ["noatime"], id="server-address"
        ),
        pytest.param(
            ["fs_type", "nconnect"],
            "xfs",
            None,
            None,
            ["vary unchanged: nconnect"],
            id="vary-unchanged",
        ),
    ],
)
def test_confounds(
    vary: list[str] | None,
    fs_type: str,
    mounts: tuple[dict[str, str] | None, dict[str, str] | None] | None,
    nodes: list[str] | None,
    expected: list[str],
) -> None:
    """Without a plan every `fs_type`, mount option, and client difference is a
    confound. A plan's `vary` names what the A/B means to change, and `clients`
    in it covers every client key, and a key it names that does not differ is
    flagged as unchanged. The NFS server and client addresses differ between any
    two servers, so they are never a confound."""
    plan = None if vary is None else ab_plan(vary, CREATE)
    if plan is None:
        records = arms([100, 110, 120], [130, 140, 150], fs_type)
    else:
        records = planned_records(plan, OPS)
    for path, mount in zip(("/mnt/a", "/mnt/b"), mounts or (None, None)):
        if mount is not None:
            records = options(records, path, mount_options=mount)
    if nodes is not None:
        records = options(records, "/mnt/b", nodes=nodes)
    summary = build_summary(records, plan)
    assert {tuple(r.confounds) for r in summary.comparisons} == {tuple(expected)}


@pytest.mark.parametrize("reverse", [False, True], ids=["rate-first", "p99-first"])
def test_confounds_per_criterion(reverse: bool) -> None:
    """Two criteria compare one pair: the rate under `vary: [fs_type]` and the
    p99 under `vary: ["*"]`, with `noatime` only on xfs. Each criterion's metric
    row takes its own `vary`, and the p50 and p90 rows, which neither names, the union,
    whatever the criteria order. A mount option is part of the target, so the
    gate passes the pair and the issues register names no confounded
    comparison."""
    doc = ab_plan(["fs_type"], CREATE).model_dump(by_alias=True, exclude_unset=True)
    p99 = doc["criteria"][0] | {"metric": "latency.p99_ns", "op": "<=", "vary": ["*"]}
    doc["criteria"].append(p99)
    if reverse:
        doc["criteria"].reverse()
    plan = QualificationPlan.model_validate(doc)
    records = options(planned_records(plan, OPS), "/mnt/b", mount_options=NOATIME)
    summary = build_summary(records, plan)
    assert {r.metric: r.confounds for r in summary.comparisons} == {
        "ops_per_s": ["noatime"],
        "latency_p50_ns": ["noatime"],
        "latency_p90_ns": ["noatime"],
        "latency_p99_ns": [],
    }
    (gate,) = [
        g for g in summary.gates if g.gate == "comparisons differ only in target"
    ]
    assert (gate.state, gate.passed, gate.total) == ("ok", 1, 1)
    assert "confounded comparison" not in {f.kind for f in summary.findings}


@pytest.mark.parametrize(
    ("timings", "reasons"),
    [
        (["any"], []),
        (["any", "good"], ["degraded timing"]),
        (["good", "any"], ["degraded timing"]),
    ],
    ids=["any", "any-then-good", "good-then-any"],
)
def test_reasons_follow_criterion_timing(
    timings: list[str], reasons: list[str]
) -> None:
    """The xfs repeats have degraded timing. A row the plan's criteria name is
    judged with their `timing`, `any` only when every one of them says `any`, so
    its reasons match the evaluator's. The latency rows, which no criterion
    names, keep `timing: good`."""
    doc = ab_plan(["*"], CREATE).model_dump(by_alias=True, exclude_unset=True)
    doc["criteria"] = [doc["criteria"][0] | {"timing": t} for t in timings]
    plan = QualificationPlan.model_validate(doc)
    degraded = {"skew_bound_ns": 20_000_000, "timing_quality": "degraded"}
    records = [
        r.model_copy(update={"phases": [r.phases[0].model_copy(update=degraded)]})
        if r.target.path == "/mnt/b"
        else r
        for r in planned_records(plan, OPS)
    ]
    summary = build_summary(records, plan)
    assert {r.metric: r.target_reasons for r in summary.comparisons} == {
        "ops_per_s": reasons,
        "latency_p50_ns": ["degraded timing"],
        "latency_p90_ns": ["degraded timing"],
        "latency_p99_ns": ["degraded timing"],
    }


@pytest.mark.parametrize(
    ("case", "reason"),
    [("missing", "missing record"), ("failed", "run failed")],
)
def test_planned_repeats_give_reasons(case: str, reason: str) -> None:
    """With a plan, a comparison judges every planned repeat, as `evaluate` does.
    The xfs side's last of 4 repeats has no record, or a failed one, which gives
    the xfs side that reason beside its 3 counted repeats. Without the plan, the
    3 records give no reason."""
    doc = ab_plan(["*"], CREATE).model_dump(by_alias=True, exclude_unset=True)
    doc["defaults"]["repeat"] = 4
    plan = QualificationPlan.model_validate(doc)
    ops = {"/mnt/a": [100, 110, 120, 130], "/mnt/b": [200, 210, 220, 230]}
    records = planned_records(plan, ops)
    last = max(i for i, r in enumerate(records) if r.target.path == "/mnt/b")
    dropped = records.pop(last)
    if case == "failed":
        records.append(dropped.model_copy(update={"status": "failed"}))
    summary = build_summary(records, plan)
    assert {
        r.metric: (r.baseline_repeats, r.target_repeats, r.baseline_reasons)
        + (r.target_reasons,)
        for r in summary.comparisons
    } == {
        m: (4, 3, [], [reason])
        for m in ("ops_per_s", "latency_p50_ns", "latency_p90_ns", "latency_p99_ns")
    }
    assert [r.reason for r in evaluate(plan, records).results] == [reason] * 2
    unplanned = build_summary(records).comparisons
    assert {(*r.baseline_reasons, *r.target_reasons) for r in unplanned} == {()}


@pytest.mark.parametrize(
    "failed_last", [True, False], ids=["failed-last", "failed-first"]
)
def test_planned_repeats_take_latest_ok_record_per_job(failed_last: bool) -> None:
    """With a plan, `evaluate` and the comparisons judge one record per `job_id`,
    its latest `ok` one, though another target, such as a second site's mount,
    holds a later failed record of the job, whichever order the records come in."""
    plan = ab_plan(["*"], CREATE)
    records = planned_records(plan, OPS)
    xfs = next(r for r in records if r.target.path == "/mnt/b")
    site2 = {"path_template": "/s2/b", "path": "/s2/b", "fs_type": "lustre"}
    hour = timedelta(hours=1)
    failed = xfs.model_copy(
        update={
            "run_id": "site2",
            "status": "failed",
            "target": xfs.target.model_copy(update=site2),
            "started_at": xfs.started_at + hour,
            "finished_at": xfs.finished_at + hour,
        }
    )
    records = [*records, failed] if failed_last else [failed, *records]
    results = evaluate(plan, records).results
    assert [(r.verdict, r.reason, r.observed) for r in results] == [
        ("pass", None, 140 / 110)
    ]
    assert {
        r.metric: (r.baseline_reasons, r.target_reasons)
        for r in build_summary(records, plan).comparisons
    } == {
        m: ([], [])
        for m in ("ops_per_s", "latency_p50_ns", "latency_p90_ns", "latency_p99_ns")
    }


def test_unplanned_record_in_planned_cell() -> None:
    """With a plan, a record of no JobSpec that lands in a planned cell still
    adds its reasons, here degraded timing, because its values reach the cell's
    aggregates."""
    plan = ab_plan(["*"], CREATE)
    records = planned_records(plan, OPS)
    xfs = next(r for r in records if r.target.path == "/mnt/b")
    degraded = {"skew_bound_ns": 20_000_000, "timing_quality": "degraded"}
    phase = xfs.phases[0].model_copy(update=degraded)
    extra = xfs.model_copy(update={"job_id": None, "run_id": "x", "phases": [phase]})
    summary = build_summary([*records, extra], plan)
    assert {tuple(r.target_reasons) for r in summary.comparisons} == {
        ("degraded timing",)
    }


@pytest.mark.parametrize(
    ("planned", "interleaved", "expected"),
    [(True, True, True), (True, False, False), (False, True, False)],
    ids=["alternating", "separate", "no-plan"],
)
def test_interleaved(planned: bool, interleaved: bool, expected: bool) -> None:
    """A row is interleaved only when a plan ran both sides in each repeat pass
    before either side's next one, as `expand` orders them."""
    plan = ab_plan(["*"], CREATE)
    records = planned_records(plan, OPS, interleaved)
    summary = build_summary(records, plan if planned else None)
    assert [r.interleaved for r in summary.comparisons] == [expected] * 4


def judged_records(case: str) -> list[RunRecord]:
    """Two targets of a mixed fio phase of 8.192 GB/s, 6.5536 GB/s of it reads, or
    of a neighbor job's victim at 10, 20, and 30 ops per second in its passes
    `quiet_pre`, `contended`, and `quiet_post`."""
    out = []
    for i, path in enumerate(["/mnt/a", "/mnt/b"]):
        if case == "fio-direction":
            r = RunRecord.model_validate_json(FIO_MIXED.read_text())
        else:
            rates: list[tuple[Pass, int]] = [
                ("quiet_pre", 10),
                ("contended", 20),
                ("quiet_post", 30),
            ]
            passes = [
                make_phase([(0, SECOND, 0, ops)], name="p", role="victim", pass_=p)
                for p, ops in rates
            ]
            neighbor = make_phase(
                [(1, SECOND, 0, 99)], first_rank=1, name="p", role="neighbor"
            )
            r = make_record(*passes, neighbor, scenario="metadata.create")
        target = r.target.model_copy(update={"path_template": path, "path": path})
        started = T0 + timedelta(minutes=i)
        update = {"target": target, "started_at": started, "job_id": None}
        out.append(r.model_copy(update={**update, "run_id": f"r{i}"}))
    return out


@pytest.mark.parametrize(
    ("case", "metric", "expected"),
    [
        ("fio-direction", "throughput_bps", 8_192_000_000.0),
        ("neighbor-pass", "ops_per_s", 20.0),
    ],
)
def test_judged_phase_only(case: str, metric: str, expected: float) -> None:
    """A comparison reads the phase `evaluate` judges: the `all` direction of a
    mixed phase, and the victim's `contended` pass of a neighbor job."""
    (row,) = rows(build_summary(judged_records(case)), metric)
    assert (row["baseline_median"], row["target_median"]) == (expected, expected)


def test_plan_compares_criterion_phase() -> None:
    """With a plan, a pair compares only its criterion's phase. Without one,
    every phase the two targets share is compared."""
    plan = ab_plan(["*"], CREATE)
    stat = make_phase([(0, SECOND, 0, 50)], name="stat")
    records = [
        r.model_copy(update={"phases": [*r.phases, stat]})
        for r in planned_records(plan, OPS)
    ]
    assert {r.phase for r in build_summary(records, plan).comparisons} == {"create"}
    assert {r.phase for r in build_summary(records).comparisons} == {"create", "stat"}


QUIET: dict[str, Any] = {**CREATE, "name": "quiet", "ranks": 2}
QUIET["params"] = {"files_per_rank": 100, "duration_s": 1}
NOISY: dict[str, Any] = {**QUIET, "name": "noisy"}
NOISY["neighbor"] = {"ranks": 1, "scenario": "data.read", "params": WRITE["params"]}
NOISY_2: dict[str, Any] = {**NOISY, "name": "noisy-2"}
NOISY_2["neighbor"] = {
    **NOISY["neighbor"],
    "params": WRITE["params"] | {"files_per_rank": 2},
}


def neighbor_records(plan: QualificationPlan) -> list[RunRecord]:
    """One record per JobSpec of `plan` on 2 ranks: a quiet job's phase runs `OPS`
    ops, and a neighbor job's victim runs `OPS` in its quiet passes and a tenth
    of it per neighbor file in its `contended` pass."""
    specs = list({p.spec.job_id: p.spec for p in expand(plan)}.values())
    out = []
    for i, s in enumerate(specs):
        assert isinstance(s.target, str)
        n = OPS[s.target][s.repeat_index]
        r = run(i, n, path=s.target, fs_type=FS_TYPES[s.target])
        update: dict[str, Any] = {"job_id": s.job_id, "params": s.params}
        update["ranks"] = r.ranks.model_copy(update={"world_size": 2})
        if s.neighbor is not None:
            rates: list[tuple[Pass, int]] = [
                ("quiet_pre", n),
                ("contended", n // (10 * s.neighbor.params["files_per_rank"])),
                ("quiet_post", n),
            ]
            update["phases"] = [
                make_phase([(0, SECOND, 0, k)], name="create", role="victim", pass_=p)
                for p, k in rates
            ]
            update["phases"].append(
                make_phase(
                    [(1, SECOND, 0, 99)], first_rank=1, name="read", role="neighbor"
                )
            )
            update["neighbor"] = s.neighbor
        out.append(r.model_copy(update=update))
    return out


@pytest.mark.parametrize("planned", [True, False], ids=["plan", "no-plan"])
def test_neighbor_job_is_its_own_benchmark(planned: bool) -> None:
    """A job beside a neighbor is a different benchmark from the same job run
    quiet or beside another neighbor, even when their labels match without the
    target, so each gets its own pair. A neighbor's row names its scenario and the
    neighbor params that tell it apart, its neighbor's phase is not compared, and
    the `quiet` criterion's metric goes only on the quiet pair."""
    plan = ab_plan(["*"], QUIET, NOISY, NOISY_2)
    summary = build_summary(neighbor_records(plan), plan if planned else None)
    found = [
        (r["cell_label"], r["baseline_median"], r["target_median"])
        for r in rows(summary, "ops_per_s")
    ]
    assert sorted(found) == [
        ("metadata.create ranks=2", 110.0, 140.0),
        ("metadata.create ranks=2 beside data.read files_per_rank=1", 11.0, 14.0),
        ("metadata.create ranks=2 beside data.read files_per_rank=2", 5.0, 7.0),
    ]
    lower = [r["cell_label"] for r in rows(summary, "throughput_bps_lower")]
    assert lower == (["metadata.create ranks=2"] if planned else [])


@pytest.mark.parametrize("planned", [True, False], ids=["plan", "no-plan"])
def test_neighbor_cap_keeps_the_pair(planned: bool) -> None:
    """Two neighbor jobs that differ only in target and in the `qos_cap_bps` that
    each target's site mount gives are one benchmark, as their job ids, which
    leave the cap out, say, so they form one pair."""
    plan = ab_plan(["*"], NOISY)
    caps = {"/mnt/a": 5e8, "/mnt/b": 1e9}
    records = []
    for r in neighbor_records(plan):
        assert r.neighbor is not None
        neighbor = r.neighbor.model_copy(update={"qos_cap_bps": caps[r.target.path]})
        records.append(r.model_copy(update={"neighbor": neighbor}))
    summary = build_summary(records, plan if planned else None)
    found = [
        (r["cell_label"], r["baseline_median"], r["target_median"])
        for r in rows(summary, "ops_per_s")
    ]
    assert found == [("metadata.create ranks=2 beside data.read", 11.0, 14.0)]


def three_targets() -> list[RunRecord]:
    """`data.write` on `/mnt/a`, `/mnt/b` with `noatime`, and `/mnt/c` with two
    repeats, all separate runs."""
    records = []
    for k, (path, ops) in enumerate(
        [("/mnt/a", [10, 11, 12]), ("/mnt/b", [13, 14, 15]), ("/mnt/c", [9, 11])]
    ):
        records += [
            run(10 * k + i, n, path=path, scenario="data.write", nbytes=n * 2**20)
            for i, n in enumerate(ops)
        ]
    return options(records, "/mnt/b", mount_options={"rw": "", "noatime": ""})


def semantics_records() -> list[RunRecord]:
    """An A/B whose targets hold `excl_create`, of which only `/mnt/a` holds the
    promised `atomic_replace` and `close_to_open`, which timed out on `/mnt/b`, and
    only `/mnt/a` the unpromised `no_estale`."""

    def checks(replace: int, estale: int, late: int) -> list[SemanticsCheck]:
        found: list[tuple[Property, bool, int, int]] = [
            ("excl_create", True, 0, 0),
            ("atomic_replace", True, replace, 0),
            ("no_estale", False, estale, 0),
            ("close_to_open", True, 0, late),
        ]
        return [
            SemanticsCheck(
                property=p,
                promised=k,
                checked=40,
                violations=v,
                timed_out=t,
                example=None,
            )
            for p, k, v, t in found
        ]

    return [
        run(0, 100, semantics=checks(0, 0, 0)),
        run(1, 90, path="/mnt/b", fs_type="xfs", semantics=checks(3, 2, 1)),
    ]


def three_plan() -> QualificationPlan:
    """ext4 against xfs and against btrfs as one `metadata.create` job per
    target, so both jobs' criteria share the ext4 JobSpecs."""
    jobs = [{**CREATE, "name": f"create-{t}", "target": t} for t in ("xfs", "btrfs")]
    criterion = {"op": ">=", "value": 1, "unit": "ratio", "aggregate": "median"}
    criterion |= {"baseline_target": "ext4", "vary": ["*"], **CRITERIA["create"]}
    return QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "ext4-vs-xfs-vs-btrfs",
            "intent": "Is xfs or btrfs faster than ext4?",
            "targets": {"ext4": "/mnt/a", "xfs": "/mnt/b", "btrfs": "/mnt/c"},
            "defaults": {"repeat": 3, "ranks": 1},
            "jobs": jobs,
            "criteria": [{**criterion, "job": j["name"]} for j in jobs],
        }
    )


def golden_summary(name: str) -> Summary:
    if name == "ab":
        plan = ab_plan(["*"], CREATE, WRITE)
        return build_summary(planned_records(plan, OPS), plan)
    if name == "three-plan":
        plan = three_plan()
        return build_summary(planned_records(plan, OPS), plan)
    if name == "three-targets":
        return build_summary(three_targets())
    return build_summary(semantics_records())


@pytest.mark.parametrize("name", ["ab", "three-targets", "three-plan", "semantics"])
def test_comparisons_csv_golden(name: str, tmp_path: Path) -> None:
    """`comparisons.csv` of each summary matches its golden byte for byte."""
    summary = golden_summary(name)
    write_csv(summary, tmp_path)
    csv = (tmp_path / "csv" / "comparisons.csv").read_text()
    assert csv == read_golden(f"dashboard/comparisons-{name}.csv")


def test_semantics_golden() -> None:
    """The POSIX section of the evidence page matches its golden byte for byte."""
    html = section(
        render_evidence(golden_summary("semantics")), "POSIX semantics by mount"
    )
    expected = [
        "atomic_replace on xfs:/mnt/b: 3 violations in 40 checks",
        "close_to_open on xfs:/mnt/b: 0 violations in 40 checks, 1 timed out",
        "3 of 40 promised checks violated",
    ]
    assert html + "\n" == read_golden("dashboard/semantics.html", expected)


def test_server_addresses_are_a_note() -> None:
    """Two records of nfs4 /mnt/a, from a:/x on host h0 and b:/x on host h9, are
    one target. The issues register holds it as a note that points to the run
    index, while no sentence under the verdict names it."""
    records = []
    for minute, (source, host) in enumerate([("a:/x", "h0"), ("b:/x", "h9")]):
        r = run(minute, 1000, fs_type="nfs4")
        target = r.target.model_copy(update={"mount_source": source})
        ranks = r.ranks.model_copy(update={"nodes": [host], "node_hosts": [host]})
        records.append(r.model_copy(update={"target": target, "ranks": ranks}))
    html = render_evidence(build_summary(records))
    assert "server address" not in "".join(
        re.findall('<p class="lede">(.*?)</p>', html)
    )
    card = r'<span class="badge (\w+)">[^<]*</span><b>([^<]*)</b>.*?<a href="([^"]+)"'
    assert re.findall(card, html) == [
        (
            "gray",
            "1 workload ran fewer than 3 times on nfs4:/mnt/a",
            "explorer/index.html",
        ),
        (
            "gray",
            "1 export reached through several server addresses on nfs4:/mnt/a",
            "explorer/index.html",
        ),
    ]


def test_run_neighbor_jobs_pair() -> None:
    """Run `old` ran one create beside a read neighbor with a lead of 1 s and one
    with a lead of 2 s, run `candidate` the first alone. The first pairs across
    the runs, and the second pairs with nothing."""
    jobs = []
    for minute, lead in enumerate([1.0, 2.0, 1.0]):
        passes = [
            make_phase([(0, SECOND, 0, 10)], name="p", role="victim", pass_=p)
            for p in ("quiet_pre", "contended", "quiet_post")
        ]
        rival = make_phase(
            [(1, SECOND, 0, 99)], first_rank=1, name="p", role="neighbor"
        )
        r = make_record(
            *passes,
            rival,
            scenario="metadata.create",
            started_at=T0 + timedelta(minutes=minute),
        )
        neighbor = NeighborSpec(ranks=1, scenario="data.read", params={}, lead_s=lead)
        jobs.append(r.model_copy(update={"neighbor": neighbor}))
    names = ["old", "old", "candidate"]
    summary = build_summary(jobs, runs={r.run_id: n for r, n in zip(jobs, names)})
    label = "metadata.create ranks=2 beside data.read"
    assert {(r.cell_label, r.target) for r in summary.comparisons} == {
        (label, "candidate")
    }
