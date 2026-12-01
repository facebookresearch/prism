# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`build_summary`: repeat aggregates, cell labels and keys, failed and skipped runs,
record selection, phase caveats, semantics of failed runs, the plan verdict and
missing jobs, warmup and sweep phases, the per-direction rows of a mixed fio phase,
every field a run, phase, and semantics row copies from its record, the node rate
and slow-node rule `prism report` shares, node hosts and labels, rank load ratios,
full seconds, the rate percentiles of phases and cells over full intervals, and
the campaign dirs of one `--run`, which keep one record per job, and runs that
ran one after the other."""

import csv
import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import pytest
from support.explorer_runs import built_runs
from support.records import (
    AS_IS,
    COLD,
    GIT_2_39,
    GIT_2_43,
    T0,
    WARM,
    fio_top_bin_doc,
    interval_phase,
    make_phase,
    make_record,
    ran_job,
    with_capabilities,
    with_tools,
)

from prism_bench.cli import main
from prism_bench.dashboard.explorer import RUN_ID, build_explorer
from prism_bench.dashboard.run_page import run_view
from prism_bench.errors import ErrorKind, UsageError
from prism_bench.measure import SpanKind
from prism_bench.plan.evaluate import CriterionResult, PlanVerdict, phase_caveats
from prism_bench.plan.expand import expand, load_plan
from prism_bench.plan.model import NeighborSpec, QualificationPlan
from prism_bench.record import (
    CacheInfo,
    Capability,
    CapabilityFact,
    ClientCounters,
    ErrorInfo,
    LatencyRecord,
    ModuleIdentity,
    NeighborEffect,
    NodeCounters,
    NodeFacts,
    NodeMount,
    OpClass,
    Pass,
    PhaseRecord,
    Role,
    RunRecord,
    SemanticsCheck,
    SideFile,
    SlowOpRecord,
    ToolIdentity,
)
from prism_bench.report import render_json, render_text
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.scenarios.agent import AgentSession
from prism_bench.scenarios.checkpoint import DcpSaveScenario
from prism_bench.scenarios.coord import (
    AppendScenario,
    LockScenario,
    ReplaceScenario,
    VisibilityScenario,
)
from prism_bench.scenarios.data import DataWrite
from prism_bench.scenarios.metadata import CreateScenario, ListScenario
from prism_bench.scenarios.swarm_sqlite import SqliteScenario
from prism_bench.scenarios.workflow import GitCloneScenario, PythonImportScenario
from prism_bench.summary import (
    EXPECTED_ERRNOS,
    Aggregate,
    GateRow,
    Summary,
    build_summary,
    unranked_reason,
)
from prism_bench.toolchain import tools_digest

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SECOND = 10**9
PHASE = "write-1073741824"
AGGREGATES = ("median", "min", "max")


def write(
    nbytes: int,
    minute: int,
    job_id: str | None = None,
    status: Literal["ok", "failed", "skipped"] = "ok",
    error: ErrorInfo | None = None,
    skew_bound_ns: int = 0,
) -> RunRecord:
    """A 1-rank data.write record that wrote `nbytes` in one second, started
    `minute` minutes after T0."""
    phase = make_phase(
        [(0, SECOND, nbytes, 1000)], name=PHASE, skew_bound_ns=skew_bound_ns
    )
    return make_record(
        phase,
        params={"file_size": [1073741824]},
        job_id=job_id,
        started_at=T0 + timedelta(minutes=minute),
        status=status,
        error=error,
    )


def test_cells_aggregate_repeats() -> None:
    records = [
        write(10_100_000_000, 2),
        write(8_800_000_000, 1),
        write(9_500_000_000, 0),
    ]
    summary = build_summary(records)
    assert [(c.phase, c.repeats, c.throughput_bps) for c in summary.cells] == [
        (PHASE, 3, Aggregate(median=9.5e9, min=8.8e9, max=10.1e9))
    ]
    assert [(p.repeat, p.throughput_bps) for p in summary.phases] == [
        (0, 9.5e9),
        (1, 8.8e9),
        (2, 10.1e9),
    ]
    split = [*summary.nodes, *summary.ranks, *summary.seconds]
    assert [row.repeat for row in split] == [0, 1, 2] * 3


def test_cells_aggregate_wire_per_op() -> None:
    """Each phase row copies its record's `wire_per_op`, and the cell aggregates
    them as it does `ops_per_s`."""
    records = []
    for minute, wire in enumerate([6.0, 4.0, 5.5]):
        r = write(10**9, minute)
        phase = r.phases[0].model_copy(update={"wire_per_op": wire})
        records.append(r.model_copy(update={"phases": [phase]}))
    summary = build_summary(records)
    assert [p.wire_per_op for p in summary.phases] == [6.0, 4.0, 5.5]
    assert [c.wire_per_op for c in summary.cells] == [
        Aggregate(median=5.5, min=4.0, max=6.0)
    ]


def test_cells_skip_null_repeats() -> None:
    def run(duration_ns: int, ops: int, minute: int) -> RunRecord:
        phase = make_phase([(0, duration_ns, duration_ns, ops)], name=PHASE)
        start = T0 + timedelta(minutes=minute)
        return make_record(phase, params={"file_size": [4096]}, started_at=start)

    # A 1 s phase has no steady throughput, which the cell takes from the other
    # repeat, and 10 ops no p99.9 latency, which leaves the cell without one.
    summary = build_summary([run(SECOND, 10, 0), run(5 * SECOND, 1000, 1)])
    rows = [
        (c.repeats, c.throughput_steady_bps, c.latency_p999_ns) for c in summary.cells
    ]
    assert rows == [(2, Aggregate(median=1e9, min=1e9, max=1e9), None)]


def test_cell_labels() -> None:
    def data(size: int, minute: int) -> RunRecord:
        phase = make_phase([(0, SECOND, size * 100, 100)] * 8, name=f"write-{size}")
        start = T0 + timedelta(minutes=minute)
        return make_record(
            phase, params={"file_size": [size]}, started_at=start, path="/mnt/a"
        )

    create = make_record(
        make_phase([(0, SECOND, 0, 100)], name="create"),
        scenario="metadata.create",
        params={"files_per_rank": 100},
        started_at=T0 + timedelta(minutes=2),
        path="/mnt/a",
    )
    summary = build_summary([data(4096, 0), data(1048576, 1), create])
    assert [(p.cell_label, p.rate_kind) for p in summary.phases] == [
        ("data.write file_size=4096 ranks=8 ext4:/mnt/a", "iops"),
        ("data.write file_size=1048576 ranks=8 ext4:/mnt/a", "iops"),
        ("metadata.create ranks=1 ext4:/mnt/a", "md_ops"),
    ]
    # Sorted by label, the reverse of the cells' hash order.
    assert [c.cell_label for c in summary.cells] == [
        "data.write file_size=1048576 ranks=8 ext4:/mnt/a",
        "data.write file_size=4096 ranks=8 ext4:/mnt/a",
        "metadata.create ranks=1 ext4:/mnt/a",
    ]


def test_cell_label_string_and_absent_param() -> None:
    def git(params: dict[str, Any], minute: int) -> RunRecord:
        phase = make_phase([(0, SECOND, 0, 10)], name="clone")
        start = T0 + timedelta(minutes=minute)
        return make_record(
            phase, scenario="workflow.git_clone", params=params, started_at=start
        )

    clone = git({"mode": "clone", "checkout_workers": 1}, 0)
    summary = build_summary([clone, git({"mode": "worktree"}, 1)])
    assert [p.cell_label for p in summary.phases] == [
        "workflow.git_clone checkout_workers=1 mode=clone ranks=1 ext4:/mnt/fixture",
        "workflow.git_clone mode=worktree ranks=1 ext4:/mnt/fixture",
    ]


def test_cell_label_varies_per_scenario() -> None:
    def run(scenario: str, size: int, minute: int) -> RunRecord:
        phase = make_phase([(0, SECOND, size, 1)], name=f"io-{size}")
        start = T0 + timedelta(minutes=minute)
        return make_record(
            phase, scenario=scenario, params={"file_size": [size]}, started_at=start
        )

    records = [run("data.write", 4096, 0), run("data.write", 1048576, 1)]
    summary = build_summary([*records, run("data.read", 4096, 2)])
    # data.read has one file_size, so its label leaves it out.
    assert [p.cell_label for p in summary.phases] == [
        "data.write file_size=4096 ranks=1 ext4:/mnt/fixture",
        "data.write file_size=1048576 ranks=1 ext4:/mnt/fixture",
        "data.read ranks=1 ext4:/mnt/fixture",
    ]


@pytest.mark.parametrize(
    ("scenario", "phase", "rate_kind"),
    [
        ("data.write", "write-4096", "iops"),
        ("data.read", "list", "md_ops"),
        ("metadata.create", "create", "md_ops"),
        ("agent.session", "startup", "ops"),
        ("agent.session", "steady", "steps"),
        ("agent.session", "cleanup-1", "ops"),
        ("agent.session", "op-stat", "md_ops"),
        ("agent.session", "op-read", "ops"),
        ("workflow.git_clone", "clone", "ops"),
    ],
)
def test_rate_kind(scenario: str, phase: str, rate_kind: str) -> None:
    """An agent probe phase takes the rate kind of its op class. An agent's
    startup and cleanup phases, and the `list` phase of data.read, take the rate
    kind of their own op."""
    record = make_record(
        make_phase([(0, SECOND, 0, 10)], name=phase), scenario=scenario
    )
    summary = build_summary([record])
    assert [p.rate_kind for p in summary.phases] == [rate_kind]
    assert [c.rate_kind for c in summary.cells] == [rate_kind]


FS_TYPES = {"/mnt/a": "ext4", "/mnt/b": "xfs", "/mnt/c": "btrfs", "/mnt/d": "ext4"}


def target_list(
    run_id: str, paths: list[str], split: list[int], gb: int = 1
) -> RunRecord:
    """A 2-rank `data.write` record on the target list `paths`, rank i writing
    `gb` and 3 * `gb` GB on node `split[i]` to that node's target `split[i]`.
    `targets` lists each path once, as the runner writes it."""
    phase = make_phase(
        [
            (split[0], SECOND, gb * SECOND, 1000),
            (split[1], SECOND, 3 * gb * SECOND, 3000),
        ]
    )
    shares = [r.model_copy(update={"target": t}) for r, t in zip(phase.per_rank, split)]
    record = make_record(phase.model_copy(update={"per_rank": shares}), run_id=run_id)
    targets = [
        record.target.model_copy(
            update={"path_template": p, "path": p, "fs_type": FS_TYPES[p]}
        )
        for p in dict.fromkeys(paths)
    ]
    return record.model_copy(
        update={"target": targets[0], "targets": targets, "target_list": paths}
    )


def test_target_list_cells() -> None:
    """A target-list job is credited to all its targets, never to the first, and
    jobs with another second target or another node count are other cells. The
    two lists on one node count are compared. Rank rows keep each rank's
    target."""
    summary = build_summary(
        [
            target_list("ab", ["/mnt/a", "/mnt/b"], [0, 1]),
            target_list("ac", ["/mnt/a", "/mnt/c"], [0, 1]),
            target_list("aa", ["/mnt/a", "/mnt/b"], [0, 0]),
        ]
    )
    cells = sorted((c.target_label, c.target, c.fs_type) for c in summary.cells)
    assert cells == [
        ("ext4:/mnt/a,btrfs:/mnt/c", "/mnt/a,/mnt/c", "ext4,btrfs"),
        ("ext4:/mnt/a,xfs:/mnt/b", "/mnt/a,/mnt/b", "ext4,xfs"),
        ("ext4:/mnt/a,xfs:/mnt/b", "/mnt/a,/mnt/b", "ext4,xfs"),
    ]
    assert [c.repeats for c in summary.cells] == [1, 1, 1]
    assert {(c.baseline, c.target) for c in summary.comparisons} == {
        ("ext4:/mnt/a,btrfs:/mnt/c", "ext4:/mnt/a,xfs:/mnt/b")
    }
    assert [(r.run_id, r.rank, r.target) for r in summary.ranks] == [
        ("aa", 0, 0),
        ("aa", 1, 0),
        ("ab", 0, 0),
        ("ab", 1, 1),
        ("ac", 0, 0),
        ("ac", 1, 1),
    ]


def test_target_list_labels() -> None:
    """`labels` renames each entry of a target list's label, in the cell label
    and the comparisons too."""
    summary = build_summary(
        [
            target_list("ab", ["/mnt/a", "/mnt/b"], [0, 1]),
            target_list("ac", ["/mnt/a", "/mnt/c"], [0, 1]),
        ],
        labels={"ext4:/mnt/a": "A"},
    )
    assert sorted((c.target_label, c.cell_label) for c in summary.cells) == [
        ("A,btrfs:/mnt/c", "data.write ranks=2 A,btrfs:/mnt/c"),
        ("A,xfs:/mnt/b", "data.write ranks=2 A,xfs:/mnt/b"),
    ]
    assert {(c.baseline, c.target) for c in summary.comparisons} == {
        ("A,btrfs:/mnt/c", "A,xfs:/mnt/b")
    }


CD, AB = "btrfs:/mnt/c,ext4:/mnt/d", "ext4:/mnt/a,xfs:/mnt/b"


@pytest.mark.parametrize(
    ("third", "row"),
    [
        (["/mnt/c", "/mnt/d", "/mnt/c"], (CD, AB, 1.0)),
        (["/mnt/c", "/mnt/c", "/mnt/d"], (CD, AB, 0.5)),
        # Paths in first-seen order that is not sorted order.
        (["/mnt/d", "/mnt/c", "/mnt/d"], (AB, "ext4:/mnt/d,btrfs:/mnt/c", 1.0)),
    ],
    ids=["aba", "aab", "aba-unsorted"],
)
def test_target_list_compares_like_shaped_lists(
    third: list[str], row: tuple[str, str, float]
) -> None:
    """Lists on the same paths in another order or repeat pattern are separate
    benchmarks, so a third list compares only with the one of its shape. [a, b, a]
    writes twice the bytes of [a, a, b], and the third list as much as [a, b, a]."""
    summary = build_summary(
        [
            target_list("aba", ["/mnt/a", "/mnt/b", "/mnt/a"], [0, 1], gb=2),
            target_list("aab", ["/mnt/a", "/mnt/a", "/mnt/b"], [0, 1]),
            target_list("third", third, [0, 1], gb=2),
        ]
    )
    assert [
        (c.baseline, c.target, c.ratio)
        for c in summary.comparisons
        if c.metric == "throughput_bps"
    ] == [row]


def test_target_list_names_fs_type_once() -> None:
    """A target list on one filesystem type names that type once."""
    summary = build_summary([target_list("ad", ["/mnt/a", "/mnt/d"], [0, 1])])
    assert [c.fs_type for c in summary.cells] == ["ext4"]


def test_neighbor_phase_takes_its_role() -> None:
    """A neighbor job's phases each name the scenario, rate kind, and rank count
    of their own role, in the summary and in the text report."""
    victim = make_phase(
        [(0, SECOND, 0, 500)], name="create", role="victim", pass_="contended"
    )
    neighbor = make_phase(
        [(1, SECOND, SECOND, 500)],
        first_rank=1,
        name="write-1000000",
        role="neighbor",
        pass_="contended",
    )
    record = make_record(victim, neighbor, scenario="metadata.create").model_copy(
        update={"neighbor": NeighborSpec(ranks=1, scenario="data.write")}
    )
    rows = [
        (p.phase, p.scenario, p.rate_kind, p.world_size)
        for p in build_summary([record]).phases
    ]
    assert rows == [
        ("create", "metadata.create", "md_ops", 1),
        ("write-1000000", "data.write", "iops", 1),
    ]
    text = [" ".join(line.split()) for line in render_text([record]).splitlines()]
    assert text[3:5] == [
        "- metadata.create create victim contended 1 - - 500.0 MD ops/s 2.00 ms good ok",
        (
            "- data.write write-1000000 neighbor contended 1 1.00 GB/s 0.93 GiB/s "
            "500.0 IOPS 2.00 ms good ok"
        ),
    ]


def test_neighbor_phase_has_no_over_report() -> None:
    """The record's `io_mode` is the victim's, so a neighbor job's `over_report`
    judges the victim's phase and leaves the neighbor's empty."""
    roles: list[tuple[int, Role]] = [(0, "victim"), (1, "neighbor")]
    victim, neighbor = (
        make_phase(
            [(rank, SECOND, SECOND, 10)],
            first_rank=rank,
            name="read-1000000",
            role=role,
            pass_="contended",
            server_observed_bytes=0,
        )
        for rank, role in roles
    )
    spec = NeighborSpec(ranks=1, scenario="data.read")
    record = make_record(victim, neighbor, scenario="data.read", io_mode="direct")
    summary = build_summary([record.model_copy(update={"neighbor": spec})])
    assert [(p.role, p.over_report) for p in summary.phases] == [
        ("victim", True),
        ("neighbor", None),
    ]


@pytest.mark.parametrize(
    ("scenario", "params", "victim_agents"),
    [("metadata.create", {}, None), ("agent.session", {"agents_per_rank": 4}, 4)],
)
def test_neighbor_agents_from_neighbor_params(
    scenario: str, params: dict[str, Any], victim_agents: int | None
) -> None:
    """An `agent.session` neighbor counts its own agents per rank, not the
    victim's."""
    victim = make_phase(
        [(0, SECOND, 0, 500)], name="create", role="victim", pass_="contended"
    )
    neighbor = make_phase(
        [(1, SECOND, 0, 500), (2, SECOND, 0, 500)],
        first_rank=1,
        name="steady",
        role="neighbor",
        pass_="contended",
    )
    spec = NeighborSpec(
        ranks=2, scenario="agent.session", params={"agents_per_rank": 8}
    )
    record = make_record(victim, neighbor, scenario=scenario, params=params)
    record = record.model_copy(update={"neighbor": spec})
    summary = build_summary([record])
    assert [(p.role, p.agents) for p in summary.phases] == [
        ("victim", victim_agents),
        ("neighbor", 16),
    ]


@pytest.mark.parametrize("job", ["neighbor", "target_list"])
def test_failed_and_skipped_repeats_share_the_cell(job: str) -> None:
    """A failed or skipped repeat of a neighbor or target-list job, which recorded
    no phases, is in its `ok` repeats' cell and counts among its repeats."""
    if job == "neighbor":
        ok = make_record(
            make_phase([(0, SECOND, SECOND, 1000)], role="victim", pass_="contended"),
            make_phase(
                [(1, SECOND, SECOND, 1000)],
                first_rank=1,
                role="neighbor",
                pass_="contended",
            ),
            run_id="ok",
        ).model_copy(update={"neighbor": NeighborSpec(ranks=1, scenario="data.read")})
    else:
        ok = target_list("ok", ["/mnt/a", "/mnt/b"], [0, 1])
    error = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, rank=0, message="digest")
    others = [
        ok.model_copy(
            update={
                "run_id": run_id,
                "status": status,
                "error": error,
                "phases": [],
                "started_at": ok.started_at + timedelta(minutes=minute),
            }
        )
        for run_id, status, minute in [
            ("failed", "failed", 1),
            ("skipped", "skipped", 2),
        ]
    ]
    later = ok.model_copy(
        update={"run_id": "later", "started_at": ok.started_at + timedelta(minutes=3)}
    )
    summary = build_summary([ok, *others, later])
    assert len({r.cell for r in summary.runs}) == 1
    assert sorted({(p.run_id, p.repeat) for p in summary.phases}) == [
        ("later", 3),
        ("ok", 0),
    ]


def role_lists(
    run_id: str,
    victim: list[str],
    neighbor: str | None,
    status: Literal["ok", "failed", "skipped"] = "ok",
) -> RunRecord:
    """A `data.write` record whose victim ran on the target list `victim`, beside a
    `data.read` neighbor on `neighbor` when set. A failed or skipped one has no
    phases."""
    phases = [make_phase([(0, SECOND, SECOND, 1000)])]
    spec = None
    if neighbor is not None:
        phases = [
            make_phase([(0, SECOND, SECOND, 1000)], role="victim", pass_="contended"),
            make_phase(
                [(1, SECOND, SECOND, 1000)],
                first_rank=1,
                role="neighbor",
                pass_="contended",
            ),
        ]
        spec = NeighborSpec(ranks=1, scenario="data.read", target=neighbor)
    record = make_record(*phases, run_id=run_id)
    if status != "ok":
        error = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, rank=0, message="digest")
        update: dict[str, Any] = {"status": status, "error": error, "phases": []}
        record = record.model_copy(update=update)
    targets = [
        record.target.model_copy(update={"path_template": p, "path": p})
        for p in dict.fromkeys(victim + ([] if neighbor is None else [neighbor]))
    ]
    return record.model_copy(
        update={
            "ranks": record.ranks.model_copy(update={"world_size": 4, "num_nodes": 4}),
            "target": targets[0],
            "targets": targets,
            "target_list": victim,
            "neighbor": spec,
        }
    )


A, B = "/mnt/a", "/mnt/b"


@pytest.mark.parametrize("status", ["ok", "failed", "skipped"])
@pytest.mark.parametrize(
    ("first", "second"),
    [
        (([A], B), ([A, B], B)),
        (([A, B, A], None), ([A, B], None)),
        (([A, B, A], None), ([A, A, B], None)),
        (([A, B], A), ([A, B], B)),
    ],
    ids=["neighbor_shared_path", "repeat", "order", "neighbor_list"],
)
def test_role_target_lists_key_the_cell(
    first: tuple[list[str], str | None],
    second: tuple[list[str], str | None],
    status: Literal["ok", "failed", "skipped"],
) -> None:
    """Two jobs whose `targets` match but whose victim or neighbor target lists
    differ, in a path the neighbor also uses, a repeat, the order, or the
    neighbor's own list, are separate cells, whatever their status."""
    records = [
        role_lists(run_id, *lists, status)
        for run_id, lists in [("first", first), ("second", second)]
    ]
    assert records[0].targets == records[1].targets
    assert len({r.cell for r in build_summary(records).runs}) == 2


def test_record_without_target_list_shares_one_cell() -> None:
    """A record written before `target_list` keys on `targets` alone, so the
    victim lists [a] and [a, b] beside a neighbor on b share one cell."""
    records = [
        role_lists(run_id, victim, B).model_copy(update={"target_list": None})
        for run_id, victim in [("first", [A]), ("second", [A, B])]
    ]
    # sha256 of ["data.write",{},[["ext4","/mnt/a"],["ext4","/mnt/b"]],4,<neighbor>,
    # <mount source of each target>,4].
    assert {r.cell for r in build_summary(records).runs} == {"06656fc30a43"}


C, D = "/mnt/c", "/mnt/d"
AC = "ext4:/mnt/a,btrfs:/mnt/c"


@pytest.mark.parametrize(
    ("jobs", "labels", "compared"),
    [
        (
            [
                ("ab2", [A, B], [0, 1]),
                ("ab1", [A, B], [0, 0]),
                ("ac2", [A, C], [0, 1]),
                ("ac1", [A, C], [0, 0]),
            ],
            {
                "ab2": f"data.write ranks=2 nodes=2 {AB}",
                "ab1": f"data.write ranks=2 nodes=1 {AB}",
                "ac2": f"data.write ranks=2 nodes=2 {AC}",
                "ac1": f"data.write ranks=2 nodes=1 {AC}",
            },
            {"data.write ranks=2 nodes=1", "data.write ranks=2 nodes=2"},
        ),
        (
            [
                ("aba", [A, B, A], [0, 1]),
                ("aab", [A, A, B], [0, 1]),
                ("cdc", [C, D, C], [0, 1]),
                ("ccd", [C, C, D], [0, 1]),
            ],
            {
                "aba": f"data.write ranks=2 targets=/mnt/a,/mnt/b,/mnt/a {AB}",
                "aab": f"data.write ranks=2 targets=/mnt/a,/mnt/a,/mnt/b {AB}",
                "cdc": f"data.write ranks=2 targets=/mnt/c,/mnt/d,/mnt/c {CD}",
                "ccd": f"data.write ranks=2 targets=/mnt/c,/mnt/c,/mnt/d {CD}",
            },
            {
                "data.write ranks=2 targets=/mnt/c,/mnt/d,/mnt/c",
                "data.write ranks=2 targets=/mnt/c,/mnt/c,/mnt/d",
            },
        ),
        (
            [("ab2", [A, B], [0, 1]), ("ac2", [A, C], [0, 1])],
            {"ab2": f"data.write ranks=2 {AB}", "ac2": f"data.write ranks=2 {AC}"},
            {"data.write ranks=2"},
        ),
    ],
    ids=["nodes", "targets", "unique"],
)
def test_shared_cell_label_names_what_separates_the_cells(
    jobs: list[tuple[str, list[str], list[int]]],
    labels: dict[str, str],
    compared: set[str],
) -> None:
    """Cells that share a label, and differ only in node count or in the order and
    repeats of their target list, each name the field that differs, which their
    comparisons keep. A cell whose label no other cell shares keeps it."""
    summary = build_summary([target_list(*job) for job in jobs])
    assert {r.run_id: r.cell_label for r in summary.runs} == labels
    assert {c.cell_label for c in summary.comparisons} == compared


def placed(minute: int, nodes: list[int], gb: int, path: str = A) -> RunRecord:
    """A 4-rank data.write record on `path`, rank i on node `nodes[i]` writing `gb`
    GB in one second, started `minute` minutes after T0."""
    phase = make_phase([(n, SECOND, gb * SECOND, 1000) for n in nodes])
    return make_record(phase, started_at=T0 + timedelta(minutes=minute), path=path)


ONE, TWO, FOUR = [0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 2, 3]


def test_cell_keys_on_node_count() -> None:
    """Repeats of one 4-rank job on 1, 2, and 4 nodes are three cells, each label
    naming its node count, so no median or range mixes client placements. Two
    repeats on 4 nodes still pool."""
    records = [
        placed(0, ONE, 1),
        placed(1, TWO, 5),
        placed(2, FOUR, 10),
        placed(3, FOUR, 20),
    ]
    cells = build_summary(records).cells
    assert [
        (c.cell_label, c.num_nodes, c.repeats, c.throughput_bps) for c in cells
    ] == [
        (
            "data.write ranks=4 nodes=1 ext4:/mnt/a",
            1,
            1,
            Aggregate(median=4e9, min=4e9, max=4e9),
        ),
        (
            "data.write ranks=4 nodes=2 ext4:/mnt/a",
            2,
            1,
            Aggregate(median=2e10, min=2e10, max=2e10),
        ),
        (
            "data.write ranks=4 nodes=4 ext4:/mnt/a",
            4,
            2,
            Aggregate(median=4e10, min=4e10, max=8e10),
        ),
    ]


@pytest.mark.parametrize(
    ("planned", "selected", "repeats"),
    [
        (False, [True] * 6 + [False] + [True] * 3, [(1, 3), (2, 3), (4, 3)]),
        (True, [False] * 7 + [True] * 3, [(4, 3)]),
    ],
    ids=["no_plan", "plan"],
)
def test_job_record_counts_per_node_count_outside_a_plan(
    planned: bool, selected: list[bool], repeats: list[tuple[int, int]]
) -> None:
    """Three repeats of one 4-rank plan job on 1, 2, and 4 nodes, each repeat with
    its job id on every node count, as job ids leave nodes out, and then a retry
    of repeat 0 on 4 nodes. Without the plan, each node count counts a job id
    once, so the summary has three cells of 3 repeats, and the retry replaces the
    first 4-node repeat 0. With it, the latest record of each job id counts, as
    `evaluate` judges the job."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "placements",
            "intent": "One data.write job run on several node counts.",
            "targets": {"a": A},
            "jobs": [
                {
                    "name": "w",
                    "scenario": "data.write",
                    "target": "a",
                    "ranks": 4,
                    "repeat": 3,
                }
            ],
        }
    )
    jobs = expand(plan)
    runs = [(nodes, k) for nodes in (ONE, TWO, FOUR) for k in range(3)] + [(FOUR, 0)]
    records = [
        make_record(
            make_phase([(n, SECOND, SECOND, 1000) for n in nodes]),
            params=jobs[k].spec.params,
            job_id=jobs[k].spec.job_id,
            path=A,
            started_at=T0 + timedelta(minutes=i),
        )
        for i, (nodes, k) in enumerate(runs)
    ]
    summary = build_summary(records, plan if planned else None)
    assert [r.selected for r in summary.runs] == selected
    assert [(c.num_nodes, c.repeats) for c in summary.cells] == repeats


@pytest.mark.parametrize(
    ("jobs", "compared"),
    [
        ([(A, ONE, 1), (B, TWO, 2)], [("data.write ranks=4", 4e9, 8e9)]),
        (
            [(A, ONE, 1), (A, TWO, 2), (B, ONE, 3), (B, TWO, 4)],
            [
                ("data.write ranks=4 nodes=1", 4e9, 1.2e10),
                ("data.write ranks=4 nodes=2", 8e9, 1.6e10),
            ],
        ),
        (
            [(A, ONE, 1), (A, TWO, 2), (B, TWO, 4)],
            [("data.write ranks=4 nodes=2", 8e9, 1.6e10)],
        ),
    ],
    ids=["across", "per_node_count", "own_node_count"],
)
def test_targets_pair_on_node_counts(
    jobs: list[tuple[str, list[int], int]], compared: list[tuple[str, float, float]]
) -> None:
    """Two targets of one benchmark pair across node counts, as two systems may
    place one job on different nodes. When one target has cells on several node
    counts, each target pairs only with the other's cell on its own node count."""
    records = [placed(i, nodes, gb, path) for i, (path, nodes, gb) in enumerate(jobs)]
    rates = [
        c for c in build_summary(records).comparisons if c.metric == "throughput_bps"
    ]
    assert [(c.cell_label, c.baseline_median, c.target_median) for c in rates] == (
        compared
    )


@pytest.mark.parametrize(
    ("sources", "planned", "selected", "compared"),
    [
        (["srv:/x", "srv:/x"], False, [False, True], []),
        (["srv:/x", "srv:/x"], True, [False, True], []),
        (["a:/x", "b:/x"], False, [False, True], []),
        (
            ["a:/x", "a:/y"],
            False,
            [True, True],
            [("nfs4:/mnt/nfs (/x)", "nfs4:/mnt/nfs (/y)", 4.0)],
        ),
        (["a:/x", "a:/y"], True, [False, True], []),
    ],
    ids=["remount", "remount-plan", "two-addresses", "two-exports", "two-exports-plan"],
)
def test_job_record_counts_per_export_outside_a_plan(
    sources: list[str],
    planned: bool,
    selected: list[bool],
    compared: list[tuple[str, str, float]],
) -> None:
    """One plan job at nfs4 /mnt/nfs, run at nconnect=1, 1 GB/s, then at
    nconnect=8, 4 GB/s. After a remount of one export, the later record counts,
    with or without the plan, and so it does when the remount reaches the export
    through another server address. Two exports at one path are two targets
    without the plan, each named by its export, so both records count and
    compare. With the plan, the later record counts, as `evaluate` judges the
    job."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "remount",
            "intent": "One data.write job on an NFS mount.",
            "targets": {"nfs": "/mnt/nfs"},
            "jobs": [
                {"name": "w", "scenario": "data.write", "target": "nfs", "ranks": 1}
            ],
        }
    )
    (job,) = expand(plan)
    records = []
    for i, (nconnect, gb) in enumerate([("1", 1), ("8", 4)]):
        r = make_record(
            make_phase([(0, SECOND, gb * SECOND, 1000)]),
            params=job.spec.params,
            job_id=job.spec.job_id,
            path="/mnt/nfs",
            fs_type="nfs4",
            started_at=T0 + timedelta(minutes=i),
        )
        mount = {"mount_source": sources[i], "mount_options": {"nconnect": nconnect}}
        records.append(
            r.model_copy(update={"target": r.target.model_copy(update=mount)})
        )
    summary = build_summary(records, plan if planned else None)
    assert [r.selected for r in summary.runs] == selected
    rates = [c for c in summary.comparisons if c.metric == "throughput_bps"]
    assert [(c.baseline, c.target, c.ratio) for c in rates] == compared


def test_two_exports_name_their_target_list_entry() -> None:
    """Target lists /mnt/a,/mnt/b whose /mnt/a comes from export a:/x at 1 GB/s,
    then from a:/y at 2 GB/s, with one /mnt/b export. Only the /mnt/a entry names
    its export, so the two cells read apart and compare at 2.0x."""
    records = []
    for i, (source, gb) in enumerate([("a:/x", 1), ("a:/y", 2)]):
        r = target_list(f"ab{i}", [A, B], [0, 1], gb=gb)
        a, b = r.targets or []
        a = a.model_copy(update={"mount_source": source})
        start = T0 + timedelta(minutes=i)
        update = {"target": a, "targets": [a, b], "started_at": start}
        records.append(r.model_copy(update=update))
    summary = build_summary(records)
    one, two = "ext4:/mnt/a (/x),xfs:/mnt/b", "ext4:/mnt/a (/y),xfs:/mnt/b"
    assert [(c.target_label, c.repeats) for c in summary.cells] == [(one, 1), (two, 1)]
    rates = [c for c in summary.comparisons if c.metric == "throughput_bps"]
    assert [(c.baseline, c.target, c.ratio) for c in rates] == [(one, two, 2.0)]


@pytest.mark.parametrize(
    ("fs_type", "sources", "cells", "reached"),
    [
        (
            "nfs4",
            ["a:/x", "b:/x", "a:/x"],
            [("nfs4:/mnt/s", 3)],
            ["reached through 2 server addresses: a on 2 hosts, b on 1 host"],
        ),
        (
            "nfs4",
            ["a:/x", "a:/y", "a:/x"],
            [("nfs4:/mnt/s (/x)", 2), ("nfs4:/mnt/s (/y)", 1)],
            [],
        ),
        (
            "lustre",
            ["m1@tcp:/scratch", "m2@tcp:m1@tcp:/scratch", "m1@tcp:/scratch"],
            [("lustre:/mnt/s", 3)],
            [
                (
                    "reached through 2 server addresses: m1@tcp on 2 hosts, "
                    "m2@tcp:m1@tcp on 1 host"
                )
            ],
        ),
        (
            "ext4",
            ["/dev/sda1", "/dev/sdb1", "/dev/sda1"],
            [("ext4:/mnt/s (/dev/sda1)", 2), ("ext4:/mnt/s (/dev/sdb1)", 1)],
            [],
        ),
    ],
    ids=["two-addresses", "two-exports", "lustre-fsname", "local-devices"],
)
def test_target_keys_on_export(
    fs_type: str, sources: list[str], cells: list[tuple[str, int]], reached: list[str]
) -> None:
    """Three records at /mnt/s, on hosts h0, h1, and h2, are one target per
    export, the part of `mount_source` from the first `:/` on. Hosts that reach
    one export through two server addresses, or a Lustre fsname through two MGS
    lists, pool into one target with a `server addresses` note and no warning.
    Two exports of one server, or two devices, are two targets named by export."""
    records = []
    for i, source in enumerate(sources):
        r = make_record(
            make_phase([(0, SECOND, SECOND, 1000)]),
            path="/mnt/s",
            fs_type=fs_type,
            started_at=T0 + timedelta(minutes=i),
        )
        target = r.target.model_copy(update={"mount_source": source})
        ranks = r.ranks.model_copy(update={"nodes": [f"h{i}"], "node_hosts": [f"h{i}"]})
        records.append(r.model_copy(update={"target": target, "ranks": ranks}))
    summary = build_summary(records)
    assert [(c.target_label, c.repeats) for c in summary.cells] == cells
    notes = [f for f in summary.findings if f.kind == "server addresses"]
    assert [(f.severity, f.title, f.scopes) for f in notes] == [
        (
            "info",
            f"1 export reached through several server addresses on {cells[0][0]}",
            reached,
        )
        for _ in reached
    ]
    assert [f.kind for f in summary.findings if f.severity != "info"] == []


def keyed(minute: int, ranks: int = 1, path: str = "/mnt/a") -> RunRecord:
    """A data.write record of `file_size` 4096 on `ranks` ranks against `path`."""
    phase = make_phase([(0, SECOND, 4096, 1)] * ranks, name="write-4096")
    start = T0 + timedelta(minutes=minute)
    return make_record(phase, params={"file_size": [4096]}, started_at=start, path=path)


@pytest.mark.parametrize(
    "other",
    [
        keyed(1, ranks=8),
        keyed(1, path="/mnt/b"),
        keyed(1).model_copy(
            update={"neighbor": NeighborSpec(ranks=1, scenario="data.read")}
        ),
    ],
    ids=["world_size", "path_template", "neighbor"],
)
def test_cell_key(other: RunRecord) -> None:
    base = keyed(0).model_copy(update={"target_list": ["/mnt/a"]})
    summary = build_summary([base, other])
    assert [c.repeats for c in summary.cells] == [1, 1]
    # sha256 of ["data.write",{"file_size":[4096]},[["ext4","/mnt/a"]],1,null,
    # ["/dev/loop0"],1], without the `target_list` of a one-target job.
    cells = {p.run_id: p.cell for p in summary.phases}
    assert cells[base.run_id] == "294b243d9bff"


def test_cell_key_sorts_params() -> None:
    record = keyed(0).model_copy(
        update={"params": {"file_size": [4096], "block_size": 4096}}
    )
    # sha256 of
    # ["data.write",{"block_size":4096,"file_size":[4096]},[["ext4","/mnt/a"]],1,null,
    # ["/dev/loop0"],1].
    assert [p.cell for p in build_summary([record]).phases] == ["d994d3f1d23a"]


def test_cell_key_uses_path_template() -> None:
    def run(job: str, minute: int) -> RunRecord:
        record = keyed(minute, path="/mnt/${PRISM_JOB}")
        target = record.target.model_copy(update={"path": f"/mnt/{job}"})
        return record.model_copy(update={"target": target})

    summary = build_summary([run("101", 0), run("102", 1)])
    rows = [(c.repeats, c.cell, c.target, c.target_label) for c in summary.cells]
    # sha256 of ["data.write",{"file_size":[4096]},[["ext4","/mnt/${PRISM_JOB}"]],1,null,
    # ["/dev/loop0"],1].
    assert rows == [(2, "f1cf544621e9", "/mnt/${PRISM_JOB}", "ext4:/mnt/${PRISM_JOB}")]


def test_scenario_versions_never_pool_or_compare() -> None:
    """Repeats at two `scenario_version`s, and an older record without one, are
    separate cells whose shared label names each recorded version, and a cell
    compares only with a cell of its own version. Cells that differ only in
    `neighbor_version` name it too."""
    versions = [(1, A), (2, A), (None, A), (1, B), (1, A)]
    records = [
        keyed(minute, path=path).model_copy(update={"scenario_version": version})
        for minute, (version, path) in enumerate(versions)
    ]
    summary = build_summary(records)
    assert [(r.cell, r.cell_label) for r in summary.runs] == [
        # sha256 of ["data.write",{"file_size":[4096]},[["ext4","/mnt/a"]],1,null,
        # ["/dev/loop0"],1,{"neighbor":null,"scenario":1}].
        ("523542b971c0", "data.write ranks=1 scenario_version=1 ext4:/mnt/a"),
        ("f187c8a79ab8", "data.write ranks=1 scenario_version=2 ext4:/mnt/a"),
        ("294b243d9bff", "data.write ranks=1 ext4:/mnt/a"),
        ("ead5de8cc855", "data.write ranks=1 ext4:/mnt/b"),
        ("523542b971c0", "data.write ranks=1 scenario_version=1 ext4:/mnt/a"),
    ]
    assert {(c.cell_label, c.baseline, c.target) for c in summary.comparisons} == {
        ("data.write ranks=1 scenario_version=1", "ext4:/mnt/a", "ext4:/mnt/b")
    }
    neighbor = NeighborSpec(ranks=1, scenario="data.read")
    beside = [
        keyed(minute).model_copy(
            update={"neighbor": neighbor, "scenario_version": 1, "neighbor_version": v}
        )
        for minute, v in enumerate([1, 2])
    ]
    assert [r.cell_label for r in build_summary(beside).runs] == [
        "data.write ranks=1 neighbor_version=1 ext4:/mnt/a",
        "data.write ranks=1 neighbor_version=2 ext4:/mnt/a",
    ]


LIST_PARAMS = {
    "files_per_rank": 1000,
    "file_size": 0,
    "layout": "per_rank",
    "duration_s": None,
    "listings": 10,
    "stat_entries": False,
    "tree_depth": 0,
    "fanout": 4,
    "api": "posix",
}
"""The params of a metadata.list version 2 record written before the params of
`LIST_ADDED` existed."""
LIST_ADDED = {
    "scan_rate": None,
    "entries_per_dir": None,
    "dirs": None,
    "fresh": False,
    "dataset_dir": None,
}
"""The params metadata.list gained at version 2, at their defaults."""


def listed(
    minute: int, params: dict[str, Any], path: str, version: int = 2
) -> RunRecord:
    """A 1-rank metadata.list record of `scenario_version` `version` against `path`."""
    return make_record(
        make_phase([(0, SECOND, 0, 10)], name="list"),
        scenario="metadata.list",
        params=params,
        started_at=T0 + timedelta(minutes=minute),
        path=path,
    ).model_copy(update={"scenario_version": version})


@pytest.mark.parametrize("current", [2, 3])
def test_params_added_at_defaults_pool(
    current: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Version 2 records that lack the params metadata.list gained at version 2
    without a bump share the cell and label of version 2 records that hold their
    defaults. So run `old` pairs with run `new`, both while metadata.list is at
    version 2 and after a bump to 3. A `scan_rate` other than its default stays
    apart, and a metric row of `old` holds the added params at their defaults. At
    version 1 nothing is filled, so the two param sets are two cells."""
    monkeypatch.setattr(ListScenario, "version", current)
    old = [listed(m, LIST_PARAMS, A) for m in (0, 1)]
    new = [listed(m, LIST_PARAMS | LIST_ADDED, B) for m in (2, 3)]
    rated = listed(4, LIST_PARAMS | LIST_ADDED | {"scan_rate": 50.0}, B)
    runs = {r.run_id: "old" for r in old} | {r.run_id: "new" for r in [*new, rated]}
    summary = build_summary([*old, *new, rated], runs=runs)
    assert sorted((c.cell_label, c.repeats) for c in summary.cells) == [
        ("metadata.list scan_rate=50.0 ranks=1 new", 1),
        ("metadata.list scan_rate=null ranks=1 new", 2),
        ("metadata.list scan_rate=null ranks=1 old", 2),
    ]
    assert {(c.cell_label, c.baseline, c.target) for c in summary.comparisons} == {
        ("metadata.list scan_rate=null ranks=1", "old", "new")
    }
    kept = {
        json.dumps(m.params, sort_keys=True)
        for m in summary.metrics
        if m.run_id == old[0].run_id
    }
    assert kept == {json.dumps(LIST_PARAMS | LIST_ADDED, sort_keys=True)}
    older = [listed(0, LIST_PARAMS, A, 1), listed(1, LIST_PARAMS | LIST_ADDED, A, 1)]
    assert [c.repeats for c in build_summary(older).cells] == [1, 1]


def test_cell_id_stays_when_a_version_adds_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A version 2 metadata.list record that lacks the params metadata.list gained
    at version 2 without a bump keeps the cell id it had before metadata.list
    listed them, and a record that holds their defaults shares it. A `scan_rate`
    other than its default gets its own id. A version 1 record, whose version
    gained no param, keeps its id."""
    old = listed(0, LIST_PARAMS, A)
    new = listed(1, LIST_PARAMS | LIST_ADDED, A)
    rated = listed(2, LIST_PARAMS | LIST_ADDED | {"scan_rate": 50.0}, A)
    first = listed(3, LIST_PARAMS, A, 1)

    def cells() -> dict[str, str]:
        return {
            p.run_id: p.cell for p in build_summary([old, new, rated, first]).phases
        }

    assert cells() == {
        old.run_id: "9bad0e1d9305",
        new.run_id: "9bad0e1d9305",
        rated.run_id: "80d7dff5e6fc",
        first.run_id: "e85cd2aff951",
    }
    monkeypatch.setattr(ListScenario.Params, "added_at_defaults", {})
    assert cells()[old.run_id] == "9bad0e1d9305"


CREATE_PARAMS = {
    "files_per_rank": 1000,
    "file_size": 0,
    "layout": "per_rank",
    "duration_s": None,
    "fsync_dir": False,
    "durability": "close",
}
WRITE_PARAMS = {"file_size": [8192], "files_per_rank": 4, "duration_s": None}


@pytest.mark.parametrize("bump", [0, 1])
@pytest.mark.parametrize(
    ("scenario", "version", "phase", "params", "added"),
    [
        pytest.param(
            CreateScenario, 1, "create", CREATE_PARAMS, {"api": "posix"}, id="api"
        ),
        pytest.param(
            DataWrite, 3, "write-8192", WRITE_PARAMS, {"truncate": True}, id="truncate"
        ),
        pytest.param(
            AgentSession,
            8,
            "steady",
            {"think_ms": 50.0},
            {
                "think_dist": "exponential",
                "think_sigma": None,
                "think_profile": None,
                "think_scale": 1.0,
                "think_max_ms": None,
                "edit_mode": "rename",
                "walk": "paths",
                "setup_rank": 0,
                "cleanup_errors": "fail",
                "tree_profile": "flat",
                "content": "binary",
                "release": "sequential",
            },
            id="agent",
        ),
        pytest.param(
            VisibilityScenario,
            6,
            "visibility",
            {"pairing": "same_node"},
            {"poll_interval_ms": 0.0, "event": "create", "pollers_per_rank": 1},
            id="visibility",
        ),
        pytest.param(
            LockScenario,
            7,
            "lock",
            {"hold_ms": 1.0},
            {"procs_per_rank": 1},
            id="lock_procs",
        ),
        pytest.param(
            AppendScenario,
            5,
            "append",
            {"records_per_rank": 100},
            {"procs_per_rank": 1},
            id="append_procs",
        ),
        pytest.param(
            SqliteScenario,
            3,
            "txn",
            {"txns_per_rank": 50},
            {"sessions_per_rank": 1, "readers_per_rank": 0, "read_interval_ms": 0.0},
            id="sqlite_sessions",
        ),
        pytest.param(
            SqliteScenario,
            8,
            "txn",
            {"txns_per_rank": 50},
            {"sessions_per_rank": 1, "readers_per_rank": 0, "read_interval_ms": 0.0},
            id="sqlite_readers",
        ),
        pytest.param(
            SqliteScenario,
            9,
            "txn",
            {"txns_per_rank": 50},
            {"sessions_per_rank": 1, "readers_per_rank": 0, "read_interval_ms": 0.0},
            id="sqlite_readers_v9",
        ),
        pytest.param(
            GitCloneScenario,
            6,
            "clone",
            {"num_files": 100},
            {"index": "fresh"},
            id="index",
        ),
        pytest.param(
            ReplaceScenario,
            9,
            "replace",
            {"replaces": 200},
            {"lookup": "read"},
            id="replace_lookup",
        ),
        pytest.param(
            ReplaceScenario,
            10,
            "replace",
            {"replaces": 200},
            {"holder": "none", "writers_at": "first"},
            id="replace_holder",
        ),
        pytest.param(
            PythonImportScenario,
            7,
            "import",
            {"events": 10},
            {"env_profile": "none", "extra_path_entries": 0},
            id="env_profile",
        ),
    ],
)
def test_param_added_at_default_pools(
    bump: int,
    scenario: type[CreateScenario]
    | type[DataWrite]
    | type[AgentSession]
    | type[VisibilityScenario]
    | type[LockScenario]
    | type[AppendScenario]
    | type[SqliteScenario]
    | type[GitCloneScenario]
    | type[ReplaceScenario]
    | type[PythonImportScenario],
    version: int,
    phase: str,
    params: dict[str, Any],
    added: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Records from before a scenario gained a param without a bump share one cell
    with records of that version that hold the param at its default, both while
    the scenario is at that version and after a bump: metadata.create's `api` at
    version 1, data.write's `truncate` at version 3, agent.session's think
    params, `edit_mode`, `walk`, `setup_rank`, `cleanup_errors`, `tree_profile`,
    `content`, and `release` at version 8,
    coord.visibility's `poll_interval_ms`, `event`, and `pollers_per_rank` at
    version 6, coord.lock's `procs_per_rank` at version 7, coord.append's
    `procs_per_rank` at version 5, swarm.sqlite's `sessions_per_rank`,
    `readers_per_rank`, and `read_interval_ms` at versions 3, 8, and 9,
    workflow.git_clone's `index` at version 6, coord.replace's `lookup` at
    version 9 and `holder` and `writers_at` at version 10, and
    workflow.python_import's `env_profile` and `extra_path_entries` at version 7."""
    monkeypatch.setattr(scenario, "version", version + bump)
    records = [
        make_record(
            make_phase([(0, SECOND, 0, 1000)], name=phase),
            scenario=scenario.name,
            params=held,
            started_at=T0 + timedelta(minutes=minute),
        ).model_copy(update={"scenario_version": version})
        for minute, held in enumerate([params, params | added])
    ]
    assert [(c.cell_label, c.repeats) for c in build_summary(records).cells] == [
        (f"{scenario.name} ranks=1 ext4:/mnt/fixture", 2)
    ]


@pytest.mark.parametrize("current", [9, 10])
def test_dcp_save_writer_defaults_pool_and_compare(
    current: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(DcpSaveScenario, "version", current)
    old = DcpSaveScenario.Params(target_bytes=1048576).model_dump(
        mode="json", exclude={"writers", "writer_placement"}
    )
    new = old | {"writers": "all", "writer_placement": "packed"}
    phase = make_phase([(0, SECOND, 5 * 1048576, 5)], name="save")
    records = [
        make_record(
            phase,
            scenario="checkpoint.dcp_save",
            params=params,
            started_at=T0 + timedelta(minutes=minute),
        ).model_copy(update={"scenario_version": 9})
        for minute, params in enumerate([old, new])
    ]
    assert [(c.cell_label, c.repeats) for c in build_summary(records).cells] == [
        ("checkpoint.dcp_save ranks=1 ext4:/mnt/fixture", 2)
    ]
    runs = {records[0].run_id: "base", records[1].run_id: "head"}
    comparisons = build_summary(records, runs=runs).comparisons
    assert {(c.cell_label, c.baseline, c.target) for c in comparisons} == {
        ("checkpoint.dcp_save ranks=1", "base", "head")
    }


def beside(
    minute: int,
    params: dict[str, Any],
    version: int | None,
    scenario: str = "metadata.create",
    path: str = A,
) -> RunRecord:
    """A data.write victim on rank 0 beside a 1-rank `scenario` neighbor with
    `params` at `neighbor_version` `version`, against `path`, started `minute`
    minutes after T0."""
    victim = make_phase([(0, SECOND, SECOND, 10)], name="write-1000000", role="victim")
    neighbor = make_phase(
        [(1, SECOND, 0, 500)], first_rank=1, name="create", role="neighbor"
    )
    spec = NeighborSpec(ranks=1, scenario=scenario, params=params)
    start = T0 + timedelta(minutes=minute)
    return make_record(victim, neighbor, started_at=start, path=path).model_copy(
        update={"neighbor": spec, "scenario_version": 3, "neighbor_version": version}
    )


@pytest.mark.parametrize("version", [1, 2])
def test_neighbor_param_at_its_default_pools(
    version: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A metadata.create neighbor that sets `api` to `posix`, its default at its
    `neighbor_version`, shares a cell with one that leaves `api` out. That holds
    at version 1, whose `Params.added_at_defaults` lists `api`, and at version 2,
    the current one. The neighbor phase's metric `params` and the comparison
    label leave the default out, and a neighbor that sets `api` to `fsspec` stays
    apart."""
    monkeypatch.setattr(CreateScenario, "version", 2)
    apis = [{"api": "posix"}, {}, {"api": "fsspec"}]
    explicit, omitted, fsspec = (
        beside(m, {"files_per_rank": 50} | api, version) for m, api in enumerate(apis)
    )
    summary = build_summary([explicit, omitted, fsspec])
    cells = {p.run_id: p.cell for p in summary.phases}
    assert cells[explicit.run_id] == cells[omitted.run_id] != cells[fsspec.run_id]
    assert sorted(c.repeats for c in summary.cells if c.role == "neighbor") == [1, 2]
    params = {
        json.dumps(m.params, sort_keys=True)
        for m in summary.metrics
        if m.run_id == explicit.run_id and m.role == "neighbor"
    }
    assert params == {'{"files_per_rank": 50}'}
    on_b = [
        beside(3 + m, {"files_per_rank": 50} | api, version, path=B)
        for m, api in enumerate(apis)
    ]
    compared = build_summary([explicit, omitted, fsspec, *on_b]).comparisons
    assert {c.cell_label for c in compared} == {
        "data.write ranks=2 beside metadata.create",
        "data.write ranks=2 beside metadata.create api=fsspec",
    }


@pytest.mark.parametrize(
    ("scenario", "version", "params"),
    [
        ("metadata.create", 1, {"files_per_rank": 1_000_000}),
        ("metadata.create", None, {"api": "posix"}),
        ("legacy.gone", 1, {"n": 1}),
    ],
    ids=["older-version", "no-version", "unregistered"],
)
def test_neighbor_param_without_a_known_default_stays_apart(
    scenario: str,
    version: int | None,
    params: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A neighbor keeps each param that has no known default at its
    `neighbor_version`, so it stays apart from the same neighbor without the param.
    Such a param is `files_per_rank: 1000000` of a version 1 metadata.create
    neighbor, a default that metadata.create gained only at version 2, any param of
    a neighbor without a version, and any param of a scenario that this build does
    not register."""
    monkeypatch.setattr(CreateScenario, "version", 2)
    held, left = (beside(m, p, version, scenario) for m, p in enumerate([params, {}]))
    summary = build_summary([held, left])
    assert sorted(c.repeats for c in summary.cells if c.role == "neighbor") == [1, 1]
    kept = {
        json.dumps(m.params, sort_keys=True)
        for m in summary.metrics
        if m.run_id == held.run_id and m.role == "neighbor"
    }
    assert kept == {json.dumps(params, sort_keys=True)}


def test_unregistered_scenario_keys_on_recorded_params() -> None:
    """A record of a scenario that this build does not register, such as a removed
    benchmark, keys on its params as recorded, also with a `scenario_version`."""
    record = make_record(
        make_phase([(0, SECOND, 0, 10)], name="op"),
        scenario="legacy.gone",
        params={"n": 1},
    ).model_copy(update={"scenario_version": 1})
    # sha256 of ["legacy.gone",{"n":1},[["ext4","/mnt/fixture"]],1,null,
    # ["/dev/loop0"],1,{"neighbor":null,"scenario":1}].
    assert [(c.cell, c.cell_label) for c in build_summary([record]).cells] == [
        ("a0b2a86a5edc", "legacy.gone ranks=1 ext4:/mnt/fixture")
    ]


def test_runs_order() -> None:
    first = keyed(0)
    second = first.model_copy(update={"run_id": "data.write-20261001T120000Z-00000001"})
    lock = make_record(
        make_phase([(0, SECOND, 0, 10)]),
        scenario="coord.lock",
        started_at=T0 + timedelta(minutes=1),
    )
    summary = build_summary([lock, second, first])
    # By start time, then run_id; a run_id sort alone would put coord.lock first.
    assert [r.run_id for r in summary.runs] == [
        "data.write-20261001T120000Z-00000000",
        "data.write-20261001T120000Z-00000001",
        "coord.lock-20261001T120100Z-00000000",
    ]


@pytest.mark.parametrize(
    ("status", "kind", "rank"),
    [
        ("failed", ErrorKind.VERIFY_MISMATCH, 17),
        ("skipped", ErrorKind.CACHE_NOT_COLD, 0),
    ],
)
def test_status_rows(
    status: Literal["failed", "skipped"], kind: ErrorKind, rank: int
) -> None:
    error = ErrorInfo(kind=kind, message="stopped", rank=rank)
    summary = build_summary([write(9_500_000_000, 0, status=status, error=error)])
    assert [(r.status, r.error_kind, r.error_rank) for r in summary.runs] == [
        (status, kind, rank)
    ]
    assert summary.phases == []


@pytest.mark.parametrize(
    ("later", "selected", "throughput"),
    [("failed", [True, False], 9.5e9), ("ok", [False, True], 8.8e9)],
    ids=["ok-then-failed", "ok-then-ok"],
)
def test_selection(
    later: Literal["ok", "failed"], selected: list[bool], throughput: float
) -> None:
    first = write(9_500_000_000, 0, job_id="j1")
    second = write(8_800_000_000, 1, job_id="j1", status=later)
    summary = build_summary([second, first])
    assert [r.selected for r in summary.runs] == selected
    assert [p.throughput_bps for p in summary.phases] == [throughput]


@pytest.mark.parametrize(
    ("path", "fs_type", "selected", "cells", "pairs"),
    [
        ("/mnt/fixture", "ext4", [False, True], [("ext4:/mnt/fixture", 1)], set()),
        (
            "/mnt/fixture",
            "xfs",
            [True, True],
            [("ext4:/mnt/fixture", 1), ("xfs:/mnt/fixture", 1)],
            {("ext4:/mnt/fixture", "xfs:/mnt/fixture")},
        ),
        (
            "/mnt/b",
            "ext4",
            [True, True],
            [("ext4:/mnt/b", 1), ("ext4:/mnt/fixture", 1)],
            {("ext4:/mnt/b", "ext4:/mnt/fixture")},
        ),
    ],
    ids=["retry", "other-fs-type", "other-path"],
)
def test_selection_per_target(
    path: str,
    fs_type: str,
    selected: list[bool],
    cells: list[tuple[str, int]],
    pairs: set[tuple[str, str]],
) -> None:
    """A second record of job j1 on the same target replaces the first. On another
    target, as when one plan runs on two sites, it counts beside it in a cell of
    its own, which the first target's cell compares with."""
    first = write(9_500_000_000, 0, job_id="j1")
    second = write(8_800_000_000, 1, job_id="j1")
    target = second.target.model_copy(
        update={"path_template": path, "path": path, "fs_type": fs_type}
    )
    summary = build_summary([first, second.model_copy(update={"target": target})])
    assert [r.selected for r in summary.runs] == selected
    assert [(c.target_label, c.repeats) for c in summary.cells] == cells
    assert {(c.baseline, c.target) for c in summary.comparisons} == pairs


def test_selection_of_one_file_loaded_twice() -> None:
    record = write(9_500_000_000, 0, job_id="j1")
    summary = build_summary([record, record.model_copy()])
    assert [r.selected for r in summary.runs] == [False, True]
    assert [(c.repeats, c.throughput_bps) for c in summary.cells] == [
        (1, Aggregate(median=9.5e9, min=9.5e9, max=9.5e9))
    ]
    assert [p.repeat for p in summary.phases] == [0]


def test_selection_by_finished_at() -> None:
    def run(duration_ns: int, minute: int) -> RunRecord:
        phase = make_phase([(0, duration_ns, SECOND, 10)], name=PHASE)
        start = T0 + timedelta(minutes=minute)
        return make_record(phase, job_id="j1", started_at=start)

    # The first run starts earlier but finishes at 2:00, after the second at 1:01.
    summary = build_summary([run(120 * SECOND, 0), run(SECOND, 1)])
    assert [r.selected for r in summary.runs] == [True, False]


def test_repeat_without_plan() -> None:
    retried = write(9_000_000_000, 0, job_id="a", status="failed")
    failed = write(9_100_000_000, 1, job_id="c", status="failed")
    retry = write(8_800_000_000, 2, job_id="a")
    ok = write(10_100_000_000, 3, job_id="b")
    summary = build_summary([ok, retry, failed, retried])
    assert [r.selected for r in summary.runs] == [False, True, True, True]
    # The selected failed run of job c takes repeat 0, the replaced one none.
    assert [(p.repeat, p.throughput_bps) for p in summary.phases] == [
        (1, 8.8e9),
        (2, 10.1e9),
    ]


def _exhausted(skew_bound_ns: int = 0) -> PhaseRecord:
    return make_phase(
        [(0, SECOND, SECOND, 1000), (0, SECOND // 2, SECOND, 500)],
        stonewall_ns=SECOND,
        skew_bound_ns=skew_bound_ns,
    )


@pytest.mark.parametrize(
    ("phase", "caveats"),
    [
        pytest.param(
            make_phase([(0, SECOND, SECOND, 1000)], skew_bound_ns=20_000_000),
            ("degraded timing",),
            id="degraded",
        ),
        pytest.param(
            make_phase([(0, 890_000_000, SECOND, 1000), (0, SECOND, SECOND, 1000)]),
            ("imbalanced",),
            id="concurrency-0.89",
        ),
        pytest.param(
            make_phase([(0, 900_000_000, SECOND, 1000), (0, SECOND, SECOND, 1000)]),
            (),
            id="concurrency-0.9",
        ),
        pytest.param(_exhausted(), ("work exhausted",), id="exhausted"),
        pytest.param(
            _exhausted(skew_bound_ns=20_000_000),
            ("degraded timing", "work exhausted"),
            id="degraded-and-exhausted",
        ),
    ],
)
def test_phase_caveats(phase: PhaseRecord, caveats: tuple[str, ...]) -> None:
    assert phase_caveats(phase) == caveats


def test_caveats_reach_phases_and_cells() -> None:
    degraded = write(9_500_000_000, 1, skew_bound_ns=20_000_000)
    summary = build_summary([degraded, write(8_800_000_000, 0)])
    assert [p.caveats for p in summary.phases] == [[], ["degraded timing"]]
    assert [c.caveats for c in summary.cells] == [["degraded timing"]]


CACHED = "client cache can serve this rate"
CACHED_ENTRIES = "client cache can serve the listing's entries"
CACHED_SOURCE_READS = "client cache can serve the source reads"
CACHED_GIT_STATUS = (
    "client cache can serve tracked file attributes, directory entries, and the index"
)
NODE = "bytes credited once per node, not observed client traffic"
START = "interpreter start, module reads may be outside the target"
SMOKE = "packaged tiny job is a smoke test"
SCAN = {"scan_rate": 4, "duration_s": 10, "entries_per_dir": 20, "dirs": 100}


@pytest.mark.parametrize(
    ("scenario", "phase", "params", "cache", "scope"),
    [
        pytest.param("metadata.list", "list", {}, AS_IS, CACHED_ENTRIES, id="list"),
        pytest.param(
            "metadata.list", "list", SCAN, AS_IS, CACHED_ENTRIES, id="paced-list"
        ),
        ("metadata.list", "list", {**SCAN, "fresh": True}, AS_IS, None),
        ("metadata.stat", "stat", {}, AS_IS, CACHED),
        ("metadata.stat", "stat", {"stat_peer": 8}, AS_IS, None),
        ("metadata.stat", "open", {"hot": True, "layout": "shared"}, AS_IS, None),
        ("workflow.copy_tree", "copy", {}, AS_IS, CACHED_SOURCE_READS),
        ("workflow.copy_tree", "copy", {"cache": "cold"}, COLD, None),
        ("workflow.tar", "tar", {}, AS_IS, CACHED_SOURCE_READS),
        ("workflow.tar", "tar", {"cache": "warm"}, WARM, None),
        ("workflow.git_clone", "clone", {}, AS_IS, CACHED_SOURCE_READS),
        ("workflow.git_clone", "clone", {"cache": "cold"}, COLD, None),
        ("workflow.git_clone", "clone", {"repo_url": "https://x.org/r"}, AS_IS, None),
        pytest.param(
            "workflow.git_clone",
            "status",
            {"mode": "status"},
            AS_IS,
            CACHED_GIT_STATUS,
            id="git-status",
        ),
        (
            "workflow.git_clone",
            "status",
            {"mode": "status", "cache": "cold"},
            COLD,
            None,
        ),
        (
            "workflow.git_clone",
            "worktree",
            {"mode": "worktree"},
            AS_IS,
            CACHED_SOURCE_READS,
        ),
        ("workflow.untar", "untar", {}, AS_IS, None),
        ("checkpoint.dcp_load_full", "load", {}, COLD, NODE),
        ("checkpoint.dcp_load", "load", {}, COLD, None),
        ("checkpoint.torch_load", "load", {}, COLD, NODE),
        ("checkpoint.torch_load", "load", {"writer": "all_ranks"}, COLD, None),
        ("workflow.python_import", "import", {}, AS_IS, START),
        ("workflow.python_import", "import", {"search_path": "/mnt/e"}, AS_IS, None),
        ("workflow.python_import", "import", {"python": "/mnt/e/python"}, AS_IS, None),
        pytest.param(
            "fio.job", "write-iops", {"job": "tiny"}, None, SMOKE, id="fio-tiny"
        ),
        pytest.param(
            "fio.job",
            "read-throughput",
            {"job": "tiny"},
            None,
            SMOKE,
            id="fio-tiny-read",
        ),
        pytest.param(
            "fio.job", "write-iops", {"job": "fast"}, None, None, id="fio-fast"
        ),
        pytest.param(
            "fio.job", "write-iops", {"job": "full"}, None, None, id="fio-full"
        ),
        ("data.write", PHASE, {}, None, None),
    ],
)
def test_phase_scope(
    scenario: str,
    phase: str,
    params: dict[str, Any],
    cache: CacheInfo | None,
    scope: str | None,
) -> None:
    """A headline number whose count is narrower than its benchmark's name, a
    rate the client cache can serve, bytes credited once per node, an import
    from PRISM's own interpreter, or the packaged tiny fio job, a smoke test,
    names that scope in summary.json `phases` and `cells` and in the text
    report's last phase table column, and a cold, server-bound, or target-hosted
    run names none."""
    full = load_scenario(scenario).Params(**params).model_dump(mode="json")
    p = make_phase([(0, SECOND, SECOND, 4)], name=phase, cache=cache)
    record = make_record(p, scenario=scenario, params=full)
    doc = build_summary([record]).model_dump(mode="json", by_alias=True)
    assert [row["scope"] for row in doc["phases"]] == [scope]
    assert [cell["scope"] for cell in doc["cells"]] == [scope]
    head, row = render_text([record]).splitlines()[2:4]
    assert (head.split()[-1], row.rstrip()[-len(scope or "ok") :]) == (
        ("scope", scope) if scope else ("status", "ok")
    )


def test_cells_split_by_phase_role_and_pass() -> None:
    def phase(name: str, nbytes: int, role: Role, pass_: Pass) -> PhaseRecord:
        ranks = [(0, SECOND, nbytes, 1000)]
        return make_phase(ranks, name=name, role=role, pass_=pass_)

    record = make_record(
        phase(PHASE, 9_500_000_000, "victim", "quiet_pre"),
        phase(PHASE, 4_000_000_000, "victim", "contended"),
        phase(PHASE, 2_000_000_000, "neighbor", "contended"),
        phase("read-1073741824", 6_000_000_000, "victim", "contended"),
    )
    summary = build_summary([record])
    rows = [(c.phase, c.role, c.pass_, c.throughput_bps) for c in summary.cells]
    assert rows == [
        (
            "read-1073741824",
            "victim",
            "contended",
            Aggregate(median=6e9, min=6e9, max=6e9),
        ),
        (PHASE, "neighbor", "contended", Aggregate(median=2e9, min=2e9, max=2e9)),
        (PHASE, "victim", "contended", Aggregate(median=4e9, min=4e9, max=4e9)),
        (PHASE, "victim", "quiet_pre", Aggregate(median=9.5e9, min=9.5e9, max=9.5e9)),
    ]


def test_semantics_kept_for_failed_runs() -> None:
    check = SemanticsCheck(
        property="fcntl_exclusion",
        promised=True,
        checked=800,
        violations=1,
        example="two holders",
    )
    lock = make_phase([(0, SECOND, 0, 800)], name="lock")
    failed = make_record(
        lock, scenario="coord.lock", job_id="j1", status="failed", semantics=[check]
    )
    retry = make_record(
        lock, scenario="coord.lock", job_id="j1", started_at=T0 + timedelta(minutes=1)
    )
    summary = build_summary([failed, retry])
    assert [r.selected for r in summary.runs] == [False, True]
    rows = [
        (s.run_id, s.property, s.promised, s.checked, s.violations)
        for s in summary.semantics
    ]
    assert rows == [(failed.run_id, "fcntl_exclusion", True, 800, 1)]
    assert [p.run_id for p in summary.phases] == [retry.run_id]


def test_run_and_semantics_rows() -> None:
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "two-targets",
            "intent": "One data.write job across a target list.",
            "targets": {"e": "/mnt/e", "f": "/mnt/f"},
            "jobs": [
                {
                    "name": "w",
                    "scenario": "data.write",
                    "target": ["e", "f"],
                    "ranks": 4,
                    "params": {"file_size": [4096]},
                }
            ],
        }
    )
    (job,) = expand(plan)
    check = SemanticsCheck(
        property="close_to_open",
        promised=True,
        checked=4000,
        violations=2,
        example="node 1 read stale bytes after close",
    )
    error = ErrorInfo(
        kind=ErrorKind.VERIFY_MISMATCH, message="rank 3 read back wrong bytes", rank=3
    )
    phase = make_phase([(n, SECOND, 4_096_000, 1000) for n in (0, 0, 1, 1)])
    record = make_record(
        phase,
        params={"file_size": [4096]},
        job_id=job.spec.job_id,
        path="/mnt/e",
        fs_type="nfs",
        started_at=T0 + timedelta(minutes=5),
        status="failed",
        error=error,
        semantics=[check],
    )
    tool = record.tool.model_copy(
        update={"source_digest": "1a2b3c4d5e6f", "bundle_digest": "f6e5d4c3b2a1"}
    )
    listed = ["/mnt/e", "/mnt/f"]
    summary = build_summary(
        [record.model_copy(update={"tool": tool, "target_list": listed})], plan
    )
    keys = {
        "run_id": "data.write-20261001T120500Z-00000000",
        "job_id": "cdac00989196",
        "job": "w",
        "cell": "32f19852add1",
        "cell_label": "data.write ranks=4 e,f",
        "scenario": "data.write",
        "target": "/mnt/e",
        "target_label": "e,f",
        "fs_type": "nfs",
        "world_size": 4,
        "num_nodes": 2,
    }
    assert [r.model_dump() for r in summary.runs] == [
        keys
        | {
            "status": "failed",
            "error_kind": ErrorKind.VERIFY_MISMATCH,
            "error_rank": 3,
            "error_message": "rank 3 read back wrong bytes",
            "started_at": "2026-10-01T12:05:00.000000Z",
            "finished_at": "2026-10-01T12:05:01.000000Z",
            "selected": True,
            "mount_options": {"rw": ""},
            "client_idle": None,
            "tool_version": "0.1.0",
            "source_digest": "1a2b3c4d5e6f",
            "bundle_digest": "f6e5d4c3b2a1",
            "run_name": None,
            "target_names": ["e", "f"],
            "params": {"file_size": [4096]},
            "scenario_version": None,
            "workload": None,
            "neighbor_version": None,
            "durability": None,
            "io_mode": None,
            "teardown": None,
            "effective_cpus": None,
            "rank_cpus": None,
            "tools_digest": [],
            "wrong_work": None,
            "unsettled": False,
        }
    ]
    assert [s.model_dump() for s in summary.semantics] == [
        keys
        | {
            "hosts": 2,
            "property": "close_to_open",
            "promised": True,
            "checked": 4000,
            "violations": 2,
            "example": "node 1 read stale bytes after close",
            "timed_out": 0,
            "faults": {},
            "faults_recorded": False,
            "calls": {},
            "misses": {},
        }
    ]


LATENCY = LatencyRecord(
    n=1500,
    min_ns=500,
    max_ns=9000,
    mean_ns=1800.0,
    p50_ns=1000,
    p90_ns=2000,
    p99_ns=4000,
    p999_ns=8000,
    method="exact",
    relative_error=0.0,
)
EFFECT = NeighborEffect(
    covered=True,
    slowdown_p99=1.25,
    throughput_retained=0.8,
    neighbor_bps=2e9,
    baseline_drift=0.03,
    qos_cap_ratio=None,
)


def full_phase_row() -> dict[str, Any]:
    """The phase row of a 4-rank, 2-node data.write record whose phase sets every
    optional field, its nodes' NFS counters holding 600 and 300 metadata calls
    beside 4,000 data calls over its 1,500 ops, 0.6 metadata calls per op."""
    phase = make_phase(
        [
            (0, 4 * SECOND, 4_000_000_000, 500),
            (0, 4 * SECOND, 4_000_000_000, 500),
            (1, 3 * SECOND, 2_000_000_000, 250),
            (1, 3 * SECOND, 2_000_000_000, 250),
        ],
        skew_bound_ns=5_000_000,
        bytes_per_s=[1_000_000_000, 4_000_000_000, 5_000_000_000, 2_000_000_000],
        role="victim",
        pass_="contended",
        neighbor_effect=EFFECT,
        server_observed_bytes=12_500_000_000,
        cache=COLD,
    ).model_copy(
        update={
            "stonewall_ns": 3 * SECOND,
            "exhausted_ranks": 1,
            "wire_per_op": 5.0,
            "start_spread_ns": 40_000,
            "latency": LATENCY,
            "onset_latency": LATENCY.model_copy(update={"p50_ns": 700}),
            "herd_ratio": 1.5,
            "errno_counts": {"EIO": 2},
            "logical_bytes": 11_000_000_000,
            "ops_steady_per_s": 250.0,
            "client": [
                ClientCounters(node=0, op_class="data", rpc_ops=4000),
                ClientCounters(node=0, op_class="metadata", rpc_ops=600),
                ClientCounters(node=1, op_class="metadata", rpc_ops=300),
            ],
        }
    )
    record = make_record(
        phase,
        params={"file_size": [1073741824]},
        io_mode="buffered",
        durability="fsync",
    )
    [row] = build_summary([record]).phases
    return row.model_dump()


PHASE_ROW: dict[str, dict[str, Any]] = {
    "keys": {
        "run_id": "data.write-20261001T120000Z-00000000",
        "job_id": None,
        "job": None,
        "cell": "52a04f7f6aa7",
        "cell_label": "data.write ranks=4 ext4:/mnt/fixture",
        "scenario": "data.write",
        "phase": PHASE,
        "role": "victim",
        "pass": "contended",
        "sweep_nodes": None,
        "target": "/mnt/fixture",
        "target_label": "ext4:/mnt/fixture",
        "fs_type": "ext4",
        "world_size": 4,
        "num_nodes": 2,
        "agents": None,
        "repeat": 0,
        "rate_kind": "iops",
        "direction": "all",
    },
    "rates": {
        "wall_ns": 4_000_000_000,
        "bytes": 12_000_000_000,
        "logical_bytes": 11_000_000_000,
        "ops": 1500,
        "throughput_bps": 3e9,
        "throughput_bps_lower": 2996254681.64794,
        "throughput_steady_bps": 4e9,
        "throughput_peak_1s_bps": 5e9,
        "ops_per_s": 375.0,
        "ops_steady_per_s": 250.0,
    },
    "intervals": {
        f"{family}_per_interval_{p}": None
        for family in ("rate", "ops")
        for p in ("p1", "p10", "p50", "p90", "p99")
    },
    "latency": {
        "latency_p50_ns": 1000,
        "latency_p90_ns": 2000,
        "latency_p99_ns": 4000,
        "latency_p999_ns": 8000,
        "latency_max_ns": 9000,
        "latency_method": "exact",
        "latency_relative_error": 0.0,
        "latency_open_from_ns": None,
        "onset_p50_ns": 700,
        "herd_ratio": 1.5,
    },
    "timing": {
        "straggler_ratio": 4 / 3,
        "skew_bound_ns": 5_000_000,
        "start_spread_ns": 40_000,
        "concurrency_ratio": 2995 / 4005,
        "timing_quality": "good",
        "cache_policy": "cold",
        "stonewall_ns": 3_000_000_000,
        "exhausted_ranks": 1,
        "wire_per_op": 5.0,
        "caveats": ["work exhausted"],
        "scope": None,
    },
    "nfs": {"md_calls_per_op": 0.6},
    "neighbor": {
        "server_observed_bytes": 12_500_000_000,
        "over_report": False,
        "slowdown_p99": 1.25,
        "throughput_retained": 0.8,
        "neighbor_bps": 2e9,
        "baseline_drift": 0.03,
        "covered": True,
    },
    "errors": {"errno_counts": {"EIO": 2}},
}


@pytest.mark.parametrize("fields", PHASE_ROW.values(), ids=list(PHASE_ROW))
def test_phase_row_fields(fields: dict[str, Any]) -> None:
    row = full_phase_row()
    assert {key: row[key] for key in fields} == fields


def test_phase_row_fields_cover_the_row() -> None:
    assert sorted(k for fields in PHASE_ROW.values() for k in fields) == sorted(
        full_phase_row()
    )


def plan_records(plan: QualificationPlan) -> list[RunRecord]:
    """One 1-rank record per JobSpec of `plan`, started a minute apart in reverse
    plan order, so a repeat taken from start order would read 0, 1, 2 where the
    plan's repeat_index reads 2, 1, 0."""
    records = []
    for i, (_, _, spec) in enumerate(reversed(expand(plan))):
        (size,) = spec.params["file_size"]
        phase = make_phase([(0, SECOND, size, 1)], name=f"write-{size}")
        start = T0 + timedelta(minutes=i)
        records.append(
            make_record(
                phase,
                params=spec.params,
                job_id=spec.job_id,
                path=str(spec.target),
                started_at=start,
            )
        )
    return records


def test_cells_from_expanded_plan() -> None:
    plan = load_plan(FIXTURES / "plans" / "summary-two-cells.yaml")
    summary = build_summary(plan_records(plan), plan)
    assert [(c.cell_label, c.repeats) for c in summary.cells] == [
        ("data.write file_size=1048576 ranks=1 scratch", 3),
        ("data.write file_size=4096 ranks=1 scratch", 3),
    ]
    assert {p.job for p in summary.phases} == {"w"}
    repeats: dict[str, list[int]] = {}
    for p in summary.phases:
        repeats.setdefault(p.phase, []).append(p.repeat)
    assert repeats == {"write-4096": [2, 1, 0], "write-1048576": [2, 1, 0]}
    # write_csv writes CSV columns in field order, the key order of docs/summary.md.
    assert list(summary.phases[0].model_dump())[:18] == [
        "run_id",
        "job_id",
        "job",
        "cell",
        "cell_label",
        "scenario",
        "phase",
        "role",
        "pass",
        "sweep_nodes",
        "target",
        "target_label",
        "fs_type",
        "world_size",
        "num_nodes",
        "agents",
        "repeat",
        "rate_kind",
    ]


def test_verdict_criteria_and_missing_jobs() -> None:
    plan = load_plan(FIXTURES / "plans" / "summary-two-cells.yaml")
    dropped = expand(plan)[-1].spec
    records = [r for r in plan_records(plan) if r.job_id != dropped.job_id]
    result = CriterionResult(
        job="w",
        cell={"file_size": [4096]},
        target="scratch",
        baseline_target=None,
        repeats=3,
        phase="write-4096",
        metric="throughput_bps",
        aggregate="median",
        observed=4096.0,
        op=">=",
        value=1e9,
        unit="B/s",
        verdict="fail",
        reason=None,
    )
    summary = build_summary(
        records, plan, PlanVerdict(verdict="fail", results=[result])
    )
    assert summary.verdict == "fail"
    assert summary.missing_jobs == [
        {
            "job_id": dropped.job_id,
            "job": "w",
            "repeat_index": 2,
            "scenario": "data.write",
            "target": "scratch",
            "ranks": 1,
            "params": {"file_size": [1048576]},
        }
    ]
    assert [c.model_dump() for c in summary.criteria] == [
        {
            "job": "w",
            "cell": {"file_size": [4096]},
            "target": "scratch",
            "baseline_target": None,
            "repeats": 3,
            "phase": "write-4096",
            "metric": "throughput_bps",
            "aggregate": "median",
            "observed": 4096.0,
            "op": ">=",
            "value": 1e9,
            "unit": "B/s",
            "verdict": "fail",
            "reason": None,
            "compare": None,
            "plane": None,
            "open_from_ns": None,
            "scenario": "data.write",
            "target_label": "scratch",
        }
    ]


def test_labels_rename_criterion_target_lists() -> None:
    """`labels` renames each name of a criterion's target list, as it renames
    each entry of the cells' target label."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "two-targets",
            "intent": "One data.write job across a target list.",
            "targets": {"e": "/mnt/e", "f": "/mnt/f"},
            "jobs": [
                {
                    "name": "w",
                    "scenario": "data.write",
                    "target": ["e", "f"],
                    "ranks": 2,
                }
            ],
        }
    )
    (job,) = expand(plan)
    phase = make_phase([(0, SECOND, SECOND, 1), (1, SECOND, SECOND, 1)], name=PHASE)
    record = ran_job(make_record(phase, path="/mnt/e"), job.spec)
    result = CriterionResult(
        job="w",
        cell={},
        target=["e", "f"],
        baseline_target=None,
        repeats=1,
        phase=PHASE,
        metric="throughput_bps",
        aggregate="median",
        observed=1e9,
        op=">=",
        value=2.0,
        unit="GB/s",
        verdict="fail",
        reason=None,
    )
    verdict = PlanVerdict(verdict="fail", results=[result])
    summary = build_summary([record], plan, verdict, labels={"f": "F"})
    assert [c.target_label for c in summary.cells] == ["e,F"]
    assert [c.target for c in summary.criteria] == [["e", "F"]]


def test_labels_rename_missing_job_targets() -> None:
    """A planned job without a record names its target by its label, the name
    its records' cells carry, so the pages show its `missing record` reason
    under a target they show."""
    plan = load_plan(FIXTURES / "plans" / "summary-two-cells.yaml")
    dropped = expand(plan)[-1].spec
    records = [r for r in plan_records(plan) if r.job_id != dropped.job_id]
    summary = build_summary(records, plan, labels={"scratch": "lustre"})
    assert {c.target_label for c in summary.cells} == {"lustre"}
    assert [(m["job_id"], m["target"]) for m in summary.missing_jobs] == [
        (dropped.job_id, "lustre")
    ]


def test_warmup_excluded() -> None:
    warmup = make_phase([(0, SECOND, SECOND, 10)], name="warmup", kind=SpanKind.WARMUP)
    record = make_record(warmup, make_phase([(0, SECOND, SECOND, 10)], name=PHASE))
    summary = build_summary([record])
    assert [p.phase for p in summary.phases] == [PHASE]
    split = [*summary.nodes, *summary.ranks, *summary.seconds]
    assert [row.phase for row in split] == [PHASE] * 3


def test_sweep_phases_skip_cells() -> None:
    sweep = make_phase([(1, SECOND, SECOND, 10)], name=PHASE, sweep_nodes=[1])
    record = make_record(make_phase([(0, SECOND, SECOND, 10)], name=PHASE), sweep)
    summary = build_summary([record])
    assert [p.sweep_nodes for p in summary.phases] == [None, [1]]
    assert [c.repeats for c in summary.cells] == [1]


def test_summary_fio_top_bin_in_one_repeat() -> None:
    closed = RunRecord.model_validate(fio_top_bin_doc(top_bin=False))
    doc = fio_top_bin_doc()
    doc["run_id"] += "-top"
    summary = build_summary([closed, RunRecord.model_validate(doc)])
    bounds = {"all": 17_045_651_456, "read": 17_045_651_456, "write": None}
    assert {
        p.direction: p.latency_open_from_ns
        for p in summary.phases
        if p.run_id.endswith("-top")
    } == bounds
    assert {c.direction: c.latency_open_from_ns for c in summary.cells} == bounds
    [cell] = [c for c in summary.cells if c.direction == "all"]
    assert cell.latency_p99_ns is not None
    assert (
        cell.latency_p99_ns.min,
        cell.latency_p99_ns.median,
        cell.latency_p99_ns.max,
    ) == (3_072_000, 3_072_000, 17_045_651_456)


def test_fio_top_bin_metric_rows() -> None:
    record = RunRecord.model_validate(fio_top_bin_doc())
    summary = build_summary([record])
    assert {
        m.statistic: m.open_from_ns
        for m in summary.metrics
        if m.family == "latency" and m.direction == "all"
    } == {
        "min": None,
        "p50": 17_045_651_456,
        "p90": 17_045_651_456,
        "p99": 17_045_651_456,
        "p99.9": 17_045_651_456,
        "max": None,
        "mean": None,
    }


def test_failed_fio_top_bin_phase_row() -> None:
    doc = fio_top_bin_doc()
    doc.update(
        status="failed", error=ErrorInfo(kind=ErrorKind.IO_ERROR, message="x", rank=0)
    )
    [row] = build_summary([RunRecord.model_validate(doc)]).failed_phases
    assert (row.latency_p99_ns, row.latency_open_from_ns) == (
        17_045_651_456,
        17_045_651_456,
    )


def test_fio_direction_rows() -> None:
    doc = json.loads((FIXTURES / "records" / "fio-mixed.json").read_text())
    doc["params"]["job"] = "full"
    # The fixture's p99.9 equals its max; split them so a row shows which it copied.
    doc["phases"][0]["directions"]["read"]["latency"]["max_ns"] = 3_500_000
    doc["phases"][0]["timing_quality"] = "degraded"
    # Listing write first shows the direction rows come out sorted, not in record
    # order.
    directions = doc["phases"][0]["directions"]
    doc["phases"][0]["directions"] = {k: directions[k] for k in ("write", "read")}
    doc["phases"][0]["server_observed_bytes"] = 0
    # The phase's cache policy covers its directions, its logical bytes, steady
    # op rate, and wire ops per op do not.
    doc["phases"][0]["cache"] = COLD.model_dump(mode="json")
    doc["phases"][0]["logical_bytes"] = 10**9
    doc["phases"][0]["ops_steady_per_s"] = 1000.0
    doc["phases"][0]["wire_per_op"] = 2.0
    summary = build_summary([RunRecord.model_validate(doc)])
    assert [
        (p.cache_policy, p.logical_bytes, p.ops_steady_per_s, p.wire_per_op)
        for p in summary.phases
    ] == [
        ("cold", 10**9, 1000.0, 2.0),
        ("cold", None, None, None),
        ("cold", None, None, None),
    ]
    assert [p.over_report for p in summary.phases] == [True, None, None]
    rows = [
        (p.direction, p.rate_kind, p.throughput_bps, p.ops_per_s)
        + (p.latency_p99_ns, p.throughput_bps_lower)
        for p in summary.phases
    ]
    assert rows == [
        ("all", "iops", 8.192e9, 125000.0, 3072000, 8183816183.816185),
        ("read", "iops", 6.5536e9, 100000.0, 1536000, None),
        ("write", "iops", 1.6384e9, 25000.0, 4096000, None),
    ]
    # A direction row keeps the phase's timing and caveats and drops what it does
    # not record.
    assert summary.phases[1].model_dump() == {
        "run_id": "fio.job-20260928T120000Z-0000000b",
        "job_id": "b2c3d4e5f6a1",
        "job": None,
        "cell": "a62dfd20de23",
        "cell_label": "fio.job ranks=1 ext4:/mnt/fixture",
        "scenario": "fio.job",
        "phase": "read-and-write-80",
        "role": None,
        "pass": None,
        "sweep_nodes": None,
        "target": "/mnt/fixture",
        "target_label": "ext4:/mnt/fixture",
        "fs_type": "ext4",
        "world_size": 1,
        "num_nodes": 1,
        "agents": None,
        "repeat": 0,
        "rate_kind": "iops",
        "direction": "read",
        "wall_ns": 1_000_000_000,
        "bytes": 6_553_600_000,
        "logical_bytes": None,
        "ops": 100_000,
        "throughput_bps": 6.5536e9,
        "throughput_bps_lower": None,
        "throughput_steady_bps": None,
        "throughput_peak_1s_bps": None,
        "ops_per_s": 100_000.0,
        "ops_steady_per_s": None,
        **{
            f"{family}_per_interval_{p}": None
            for family in ("rate", "ops")
            for p in ("p1", "p10", "p50", "p90", "p99")
        },
        "latency_p50_ns": 384_000,
        "latency_p90_ns": 768_000,
        "latency_p99_ns": 1_536_000,
        "latency_p999_ns": 3_072_000,
        "latency_max_ns": 3_500_000,
        "latency_method": "fio_histogram",
        "latency_relative_error": 0.0,
        "latency_open_from_ns": None,
        "onset_p50_ns": None,
        "herd_ratio": None,
        "straggler_ratio": 1.0,
        "skew_bound_ns": 1_000_000,
        "start_spread_ns": 0,
        "concurrency_ratio": 1.0,
        "timing_quality": "degraded",
        "cache_policy": "cold",
        "stonewall_ns": None,
        "exhausted_ranks": None,
        "wire_per_op": None,
        "server_observed_bytes": None,
        "over_report": None,
        "md_calls_per_op": None,
        "slowdown_p99": None,
        "throughput_retained": None,
        "neighbor_bps": None,
        "baseline_drift": None,
        "covered": None,
        "errno_counts": None,
        "caveats": ["degraded timing"],
        "scope": None,
    }
    assert [p.caveats for p in summary.phases] == [["degraded timing"]] * 3
    cells = [(c.direction, c.throughput_bps) for c in summary.cells]
    assert cells == [
        ("all", Aggregate(median=8.192e9, min=8.192e9, max=8.192e9)),
        ("read", Aggregate(median=6.5536e9, min=6.5536e9, max=6.5536e9)),
        ("write", Aggregate(median=1.6384e9, min=1.6384e9, max=1.6384e9)),
    ]
    assert [c.caveats for c in summary.cells] == [["degraded timing"]] * 3


def test_node_rows() -> None:
    ranks = [(0, SECOND, SECOND, 1000)] * 2 + [(1, SECOND, SECOND, 1000)] * 2
    phase = make_phase([*ranks, *[(2, 2 * SECOND, SECOND, 1000)] * 2], name=PHASE)
    nodes = build_summary([make_record(phase)]).nodes
    rows = [
        (n.host, n.bytes, n.ops, n.rate, n.vs_median, n.below_ratio, n.sweep)
        for n in nodes
    ]
    assert rows == [
        ("h0", 2 * SECOND, 2000, 2e9, 1.0, False, False),
        ("h1", 2 * SECOND, 2000, 2e9, 1.0, False, False),
        ("h2", 2 * SECOND, 2000, 1e9, 0.5, True, False),
    ]


def test_node_rows_sum_ranks_that_interleave_nodes() -> None:
    """Each node row sums exactly the ranks on that node. Rows follow node order even
    though the ranks interleave the nodes. A node's rate is its bytes divided by its
    slowest rank's duration. Node 0 has ranks 1 and 3 and a rate of 1 GB/s. Node 1 has
    ranks 2 and 5 and a rate of 5.5 GB/s. Node 2 has ranks 0 and 4 and a rate of
    3.5 GB/s."""
    phase = make_phase(
        [
            (2, 2 * SECOND, 3 * SECOND, 30),
            (0, SECOND, SECOND, 10),
            (1, SECOND, 5 * SECOND, 50),
            (0, 3 * SECOND, 2 * SECOND, 20),
            (2, SECOND, 4 * SECOND, 40),
            (1, 2 * SECOND, 6 * SECOND, 60),
        ],
        name=PHASE,
    )
    nodes = build_summary([make_record(phase)]).nodes
    assert [
        (n.node, n.host, n.bytes, n.ops, n.rate, n.vs_median, n.below_ratio)
        for n in nodes
    ] == [
        (0, "h0", 3 * SECOND, 30, 1e9, 0.2857142857142857, True),
        (1, "h1", 11 * SECOND, 110, 5.5e9, 1.5714285714285714, False),
        (2, "h2", 7 * SECOND, 70, 3.5e9, 1.0, False),
    ]


def test_node_median_per_phase() -> None:
    # A neighbor job's passes share a phase name, and each pass compares its own nodes.
    def victim(pass_: Pass, slow: int) -> PhaseRecord:
        ranks = [(0, SECOND * slow, 3 * SECOND, 1), (1, SECOND * slow, SECOND, 1)]
        return make_phase(ranks, name=PHASE, role="victim", pass_=pass_)

    record = make_record(victim("quiet_pre", 1), victim("contended", 4))
    nodes = build_summary([record]).nodes
    assert [(n.pass_, n.rate, n.vs_median) for n in nodes] == [
        ("quiet_pre", 3e9, 1.5),
        ("quiet_pre", 1e9, 0.5),
        ("contended", 7.5e8, 1.5),
        ("contended", 2.5e8, 0.5),
    ]


def test_node_rate_without_bytes() -> None:
    ops = [(0, SECOND, 0, 1000), (1, SECOND, 0, 1000), (2, SECOND, 0, 400)]
    record = make_record(make_phase(ops, name="create"), scenario="metadata.create")
    rows = [(n.rate, n.below_ratio) for n in build_summary([record]).nodes]
    assert rows == [(1000.0, False), (1000.0, False), (400.0, True)]


def test_node_rate_waits_for_slowest_rank() -> None:
    phase = make_phase([(0, SECOND, SECOND, 1), (0, 4 * SECOND, SECOND, 1)], name=PHASE)
    assert [n.rate for n in build_summary([make_record(phase)]).nodes] == [5e8]


@pytest.mark.parametrize(
    ("scenario", "work", "vs_median", "slow", "cells"),
    [
        # The median is the mean of the middle two (1.25e9), none of the rates, and
        # node 2 sits exactly at SLOW_NODE_RATIO, which is not below it.
        pytest.param(
            "data.write",
            [(b * 10**8, 1) for b in (5, 8, 10, 15, 20, 20)],
            [0.4, 0.64, 0.8, 1.2, 1.6, 1.6],
            [0, 1],
            ["0.50 GB/s", "0.80 GB/s", "1.00 GB/s"]
            + ["1.50 GB/s", "2.00 GB/s", "2.00 GB/s"],
            id="six",
        ),
        # The lower median would be the slow node's own rate and flag nothing.
        pytest.param(
            "data.write",
            [(10**9, 1), (500_000_000, 1)],
            [4 / 3, 2 / 3],
            [1],
            ["1.00 GB/s", "0.50 GB/s"],
            id="two",
        ),
        # A sweep that moves no bytes is rated, and printed, in ops.
        pytest.param(
            "selftest.sleep",
            [(0, n) for n in (1000, 1000, 1000, 400)],
            [1.0, 1.0, 1.0, 0.4],
            [3],
            ["1000.0 ops/s", "1000.0 ops/s", "1000.0 ops/s", "400.0 ops/s"],
            id="no-bytes",
        ),
    ],
)
def test_sweep_slow_node_rule(
    scenario: str,
    work: list[tuple[int, int]],
    vs_median: list[float],
    slow: list[int],
    cells: list[str],
) -> None:
    sweep = [
        make_phase([(k, SECOND, b, ops)], first_rank=k, name=PHASE, sweep_nodes=[k])
        for k, (b, ops) in enumerate(work)
    ]
    record = make_record(*sweep, scenario=scenario, job_id="0123456789ab")
    assert render_json([record])["slow_nodes"] == [
        {"job_id": "0123456789ab", "phase": PHASE, "node": k} for k in slow
    ]
    nodes = build_summary([record]).nodes
    assert [(n.vs_median, n.below_ratio) for n in nodes] == [
        (v, k in slow) for k, v in enumerate(vs_median)
    ]
    lines = render_text([record]).splitlines()
    header = next(i for i, line in enumerate(lines) if line.endswith("health"))
    rows = [re.split(r"\s{2,}", line) for line in lines[header + 1 :][: len(work)]]
    assert [(row[3], row[4]) for row in rows] == [
        (c, "slow" if k in slow else "ok") for k, c in enumerate(cells)
    ]


def test_node_rows_of_idle_nodes() -> None:
    # One writer rank, as `checkpoint.torch_save` runs, so the median node rate is 0.
    ranks = [(0, SECOND, SECOND, 1), (1, SECOND, 0, 0), (2, SECOND, 0, 0)]
    summary = build_summary([make_record(make_phase(ranks, name=PHASE))])
    rows = [(n.rate, n.vs_median, n.below_ratio) for n in summary.nodes]
    assert rows == [(1e9, None, False)] + [(0.0, None, False)] * 2


@pytest.mark.parametrize(
    ("nodes", "node_hosts", "hosts", "labels"),
    [
        pytest.param(
            # Slurm's node[9-10] makes node9 node 0, though node10 sorts first.
            ["node10", "node9"],
            ["node9", "node10"],
            ["node9", "node10"],
            ["node9", "node10"],
            id="slurm_order",
        ),
        pytest.param(
            ["h"], ["h", "h"], ["h", "h"], ["h node0", "h node1"], id="one_host"
        ),
        pytest.param(
            ["h0", "h1"], None, [None, None], ["node 0", "node 1"], id="no_node_hosts"
        ),
    ],
)
def test_node_hosts(
    nodes: list[str],
    node_hosts: list[str] | None,
    hosts: list[str | None],
    labels: list[str],
) -> None:
    """A record written before `node_hosts` existed lacks the key, so its nodes
    have no host."""
    record = make_record(make_phase([(0, SECOND, SECOND, 1), (1, SECOND, SECOND, 1)]))
    doc = record.model_dump(mode="json", by_alias=True)
    doc["ranks"]["nodes"] = nodes
    del doc["ranks"]["node_hosts"]
    if node_hosts is not None:
        doc["ranks"]["node_hosts"] = node_hosts
    summary = build_summary([RunRecord.model_validate(doc)])
    assert [(n.host, n.label) for n in summary.nodes] == list(zip(hosts, labels))
    assert [r.host for r in summary.ranks] == hosts


@pytest.mark.parametrize(
    ("ranks", "stonewall_ns", "ratios", "straggler"),
    [
        pytest.param(
            [(0, d, SECOND, 100) for d in (SECOND, SECOND, SECOND, 3 * SECOND)],
            None,
            [1.0, 1.0, 1.0, 3.0],
            3.0,
            id="fixed",
        ),
        # One 5 s writer and 7 non-writers that end after 10 to 70 us with no op, as
        # checkpoint.torch_save runs under writer=rank0.
        pytest.param(
            [(0, 5 * SECOND, SECOND, 1)] + [(0, k * 10_000, 0, 0) for k in range(1, 8)],
            None,
            [1.0] * 8,
            1.0,
            id="fixed-one-writer",
        ),
        # Metadata ranks of 1 s and 2 s give 2 / 1. The idle ranks of 10 us and 3 s
        # set neither the median nor the slowest time.
        pytest.param(
            [(0, SECOND, 0, 100), (0, 2 * SECOND, 0, 100)]
            + [(0, 10_000, 0, 0), (0, 3 * SECOND, 0, 0)],
            None,
            [1.0, 2.0, 1.0, 1.0],
            2.0,
            id="fixed-idle-ranks",
        ),
        pytest.param(
            [(0, SECOND, 0, 0), (0, 2 * SECOND, 0, 0)],
            None,
            [1.0, 1.0],
            1.0,
            id="fixed-all-idle",
        ),
        pytest.param(
            [(0, SECOND, SECOND, n) for n in (100, 100, 100, 50)],
            SECOND,
            [1.0, 1.0, 1.0, 2.0],
            2.0,
            id="stonewall",
        ),
        pytest.param(
            [(0, SECOND, 0, 0)] + [(0, SECOND, SECOND, n) for n in (600, 590, 400)],
            SECOND,
            [1.0, 590 / 600, 1.0, 590 / 400],
            590 / 400,
            id="stonewall-idle-rank",
        ),
        pytest.param(
            [(0, SECOND, 0, 0)] * 2, SECOND, [1.0, 1.0], 1.0, id="stonewall-all-idle"
        ),
    ],
)
def test_load_ratio_matches_straggler(
    ranks: list[tuple[int, int, int, int]],
    stonewall_ns: int | None,
    ratios: list[float],
    straggler: float,
) -> None:
    record = make_record(make_phase(ranks, name=PHASE, stonewall_ns=stonewall_ns))
    summary = build_summary([record])
    assert [r.load_ratio for r in summary.ranks] == ratios
    assert record.phases[0].straggler_ratio == straggler


def test_rank_row_fields() -> None:
    phase = make_phase(
        [(0, SECOND, 4096, 1), (1, 2 * SECOND, 8192, 2)],
        name="read-and-write-80",
        start_lag_ns=[1000, 300_000_000],
    )
    record = make_record(phase, scenario="fio.job", job_id="0123456789ab")
    row = build_summary([record]).ranks[1]
    assert list(row.model_dump().items()) == [
        ("run_id", "fio.job-20261001T120000Z-00000000"),
        ("cell", row.cell),
        ("phase", "read-and-write-80"),
        ("role", None),
        ("pass", None),
        ("sweep_nodes", None),
        ("repeat", 0),
        ("rank", 1),
        ("node", 1),
        ("target", None),
        ("host", "h1"),
        ("duration_ns", 2 * SECOND),
        ("bytes", 8192),
        ("ops", 2),
        ("load_ratio", 2.0),
        ("start_lag_ns", 300_000_000),
        ("exit_lag_ns", None),
    ]


def test_seconds_full_buckets() -> None:
    phase = make_phase(
        [(0, 3_500_000_000, 23, 4)], name=PHASE, bytes_per_s=(5, 7, 9, 2)
    )
    seconds = build_summary([make_record(phase)]).seconds
    assert [(s.second, s.bytes) for s in seconds] == [(0, 5), (1, 7), (2, 9)]


def interval_read(minute: int, scale: int, full: int) -> RunRecord:
    """A 1-rank data.read record whose phase has `full` full intervals of 100 ms,
    interval k moving (k + 1) * `scale` MB in 1 op when k is even and 3 when odd,
    then a 50 ms partial interval of 500 MB and 100 ops."""
    nbytes = [(k + 1) * scale * 10**6 for k in range(full)] + [500 * 10**6]
    ops = [1 if k % 2 == 0 else 3 for k in range(full)] + [100]
    wall_ns = full * SECOND // 10 + SECOND // 20
    return make_record(
        interval_phase(ops, nbytes, wall_ns, "read-1048576"),
        scenario="data.read",
        params={"file_size": [1048576]},
        started_at=T0 + timedelta(minutes=minute),
    )


def max_and_wall(minute: int, wall_ns: int, max_ns: int | None) -> RunRecord:
    """A 1-rank data.write record of 10 ops over `wall_ns`, whose slowest op took
    `max_ns`."""
    phase = make_phase([(0, wall_ns, 10**6, 10)], name=PHASE)
    latency = phase.latency.model_copy(update={"max_ns": max_ns})
    return make_record(
        phase.model_copy(update={"latency": latency}),
        params={"file_size": [1073741824]},
        started_at=T0 + timedelta(minutes=minute),
    )


def test_cells_hold_latency_max_and_wall(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Three repeats whose slowest ops took 7, 9, and 8 ms over walls of 2.0, 2.4,
    and 2.2 s, and a fourth of 2.2 s with no max, which the max leaves out. The
    explorer run carries the same columns under `prism.explorer/v2`."""
    ms, s = 10**6, 10**9
    for minute, (wall, top) in enumerate(
        [(2 * s, 7 * ms), (2.4 * s, 9 * ms), (2.2 * s, 8 * ms), (2.2 * s, None)]
    ):
        record = max_and_wall(minute, int(wall), top)
        (tmp_path / f"{record.run_id}.json").write_text(record.model_dump_json())
    out = tmp_path / "out"
    with built_runs() as runs:
        assert main(["report", str(tmp_path), "--out", str(out), "--json"]) == 0
    capsys.readouterr()
    doc = json.loads((out / "summary.json").read_text())
    (cell,) = doc["cells"]
    assert (doc["schema"], cell["latency_max_ns"], cell["wall_ns"]) == (
        "prism.summary/v5",
        {"median": 8e6, "min": 7e6, "max": 9e6},
        {"median": 2.2e9, "min": 2.0e9, "max": 2.4e9},
    )
    with (out / "csv" / "cells.csv").open() as f:
        (row,) = csv.DictReader(f)
    columns = [f"{m}.{a}" for m in ("latency_max_ns", "wall_ns") for a in AGGREGATES]
    assert [float(row[c]) for c in columns] == [8e6, 7e6, 9e6, 2.2e9, 2.0e9, 2.4e9]
    (run,) = runs
    explorer = run.model_dump(mode="json", by_alias=True)
    (entry,) = explorer["cells"]
    assert (explorer["schema"], entry["summary"]["latency_max_ns"]["max"]) == (
        "prism.explorer/v2",
        9e6,
    )


def test_report_into_old_out_removes_earlier_run_documents(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A report of runs a and b gives both ids that `RUN_ID` matches and writes no
    run documents. A report of run a alone into a directory holding both runs'
    earlier documents removes both documents. It keeps a JSON object without a
    schema, a document of another schema, a directory named like a document, a
    run document under a name that `RUN_ID` does not match, and a symlink to a run
    document outside the explorer directory."""
    for minute, name in enumerate(("a", "b")):
        (tmp_path / name).mkdir()
        record = max_and_wall(minute, 2 * 10**9, 10**6)
        (tmp_path / name / f"{record.run_id}.json").write_text(record.model_dump_json())
    out = tmp_path / "out"
    argv = [f"--run={n}={tmp_path / n}" for n in ("a", "b")]
    with built_runs() as runs:
        assert main(["report", *argv, "--out", str(out), "--json"]) == 0
    explorer = out / "explorer"
    assert sorted(p.name for p in explorer.glob("*.json")) == []
    assert sorted(run.id for run in runs) == ["a", "b"]
    assert all(RUN_ID.fullmatch(run.id) for run in runs)
    for run in runs:
        doc = run.model_dump(mode="json", by_alias=True)
        text = json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n"
        (explorer / f"{run.id}.json").write_text(text, encoding="utf-8")
    (explorer / "notes.json").write_text('{"note": "mine"}')
    (explorer / "old-run.json").write_text('{"schema": "mine/v1"}')
    (explorer / "keep.json").mkdir()
    legacy = (explorer / "a.json").read_bytes()
    (explorer / "Run_A.json").write_bytes(legacy)
    target = tmp_path / "linked-target.json"
    target.write_bytes(legacy)
    (explorer / "linked.json").symlink_to(target)
    assert main(["report", argv[0], "--out", str(out), "--json"]) == 0
    capsys.readouterr()
    assert sorted(p.name for p in explorer.glob("*.json")) == [
        "Run_A.json",
        "keep.json",
        "linked.json",
        "notes.json",
        "old-run.json",
    ]
    assert target.exists()


def test_rate_percentiles_over_full_intervals() -> None:
    """Three repeats of one data.read cell, scaled 1, 2, and 3, with 100, 100, and
    50 full intervals. The first repeat's interval rates are 10, 20, ..., 1000 MB/s,
    so its nearest-rank p1, p10, p50, p90, and p99 are the 1st, 10th, 50th, 90th,
    and 99th of them, and its op rates are 50 of 10 ops/s and 50 of 30 ops/s.
    Ranking its partial interval too would raise each of its byte rate
    percentiles. The third repeat's 50 intervals give no p1 or p99, so the cell
    has none."""
    summary = build_summary(
        [interval_read(0, 1, 100), interval_read(1, 2, 100), interval_read(2, 3, 50)]
    )
    columns = [
        f"{family}_per_interval_{p}"
        for family in ("rate", "ops")
        for p in ("p1", "p10", "p50", "p90", "p99")
    ]
    assert summary.model_dump(by_alias=True)["schema"] == "prism.summary/v5"
    assert [[getattr(row, c) for c in columns] for row in summary.phases] == [
        [1e7, 1e8, 5e8, 9e8, 9.9e8, 10.0, 10.0, 10.0, 30.0, 30.0],
        [2e7, 2e8, 1e9, 1.8e9, 1.98e9, 10.0, 10.0, 10.0, 30.0, 30.0],
        [None, 1.5e8, 7.5e8, 1.35e9, None, None, 10.0, 10.0, 30.0, None],
    ]
    [cell] = summary.cells
    assert [getattr(cell, c) for c in columns[:5]] == [
        None,
        Aggregate(median=1.5e8, min=1e8, max=2e8),
        Aggregate(median=7.5e8, min=5e8, max=1e9),
        Aggregate(median=1.35e9, min=9e8, max=1.8e9),
        None,
    ]


def test_report_and_summary_agree() -> None:
    text = (FIXTURES / "records" / "sweep-4-nodes.json").read_text()
    record = RunRecord.model_validate_json(text)
    assert render_json([record])["slow_nodes"] == [
        {"job_id": "0123456789ab", "phase": "write-16777216", "node": 3}
    ]
    nodes = build_summary([record]).nodes
    assert [n.host for n in nodes if n.sweep and n.below_ratio] == ["h3"]
    assert list(nodes[3].model_dump().items()) == [
        ("run_id", "data.write-20261001T120000Z-00000000"),
        ("cell", nodes[3].cell),
        ("phase", "write-16777216"),
        ("role", None),
        ("pass", None),
        ("sweep_nodes", [3]),
        ("repeat", 0),
        ("node", 3),
        ("host", "h3"),
        ("label", "h3"),
        ("bytes", 33_554_432),
        ("ops", 8),
        ("rate", 167_772_160.0),
        ("vs_median", 0.5),
        ("below_ratio", True),
        ("sweep", True),
    ]


@pytest.mark.parametrize(
    ("args", "selected", "cells", "findings", "comparisons", "classification"),
    [
        pytest.param(
            ["--run", "A={c1}", "--run", "A={c2}"],
            [False, False, False, True, True, True],
            [("A", 3)],
            [("superseded record", "info", 3)],
            [],
            "repeatable",
            id="one-run-two-dirs",
        ),
        pytest.param(
            ["{c1}", "{c2}"],
            [False, False, False, True, True, True],
            [("ext4:/mnt/fixture", 3)],
            [("superseded record", "info", 3)],
            [],
            "repeatable",
            id="record-paths",
        ),
        pytest.param(
            ["--run", "A={c1}", "--run", "B={c2}"],
            [True, True, True, True, True, True],
            [("A", 3), ("B", 3)],
            [("runs not interleaved", "info", 1)],
            [("A", "B")],
            "repeatable",
            id="two-runs",
        ),
    ],
)
def test_one_run_keeps_one_record_per_job_across_dirs(
    tmp_path: Path,
    args: list[str],
    selected: list[bool],
    cells: list[tuple[str, int]],
    findings: list[tuple[str, str, int]],
    comparisons: list[tuple[str, str]],
    classification: str,
) -> None:
    """One run name over two campaign dirs keeps the latest ok record of each job, as
    RECORD paths do, so a job's records in both dirs never pool. Two run names keep
    every record and compare their targets."""
    for campaign, day in (("c1", 0), ("c2", 2)):
        (tmp_path / campaign).mkdir()
        for i in range(3):
            r = write(2**30, day * 1440 + i, job_id=f"j{i}")
            (tmp_path / campaign / f"{i}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    args = [arg.format(c1=tmp_path / "c1", c2=tmp_path / "c2") for arg in args]
    assert main(["report", *args, "--out", str(out), "--json"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert [r["selected"] for r in summary["runs"]] == selected
    assert [(c["target_label"], c["repeats"]) for c in summary["cells"]] == cells
    assert [
        (f["kind"], f["severity"], f["count"]) for f in summary["findings"]
    ] == findings
    pairs = {(c["baseline"], c["target"]) for c in summary["comparisons"]}
    assert sorted(pairs) == comparisons
    assert summary["classification"] == classification


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["--run", "A={c1}", "--run", "A={c2}"], id="one-run-two-dirs"),
        pytest.param(["{c1}", "{c2}"], id="record-paths"),
    ],
)
def test_a_retry_in_another_dir_of_the_run_supersedes_the_failed_attempt(
    tmp_path: Path, args: list[str]
) -> None:
    """A passing retry in a second dir of the run supersedes the failed attempt of its
    job, so the attempt fails no gate, as with RECORD paths."""
    failed = write(
        10**9,
        0,
        job_id="j0",
        status="failed",
        error=ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0),
    )
    retry = write(10**9, 60, job_id="j0")
    for campaign, record in (("c1", failed), ("c2", retry)):
        path = tmp_path / campaign / "0.json"
        path.parent.mkdir()
        path.write_text(record.model_dump_json())
    out = tmp_path / "out"
    args = [arg.format(c1=tmp_path / "c1", c2=tmp_path / "c2") for arg in args]
    assert main(["report", *args, "--out", str(out), "--json"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert [r["selected"] for r in summary["runs"]] == [False, True]
    (gate,) = [g for g in summary["gates"] if g["gate"] == "records finished ok"]
    assert (gate["state"], gate["passed"], gate["total"], gate["detail"]) == (
        "ok",
        1,
        1,
        "",
    )
    assert [(f["kind"], f["severity"], f["count"]) for f in summary["findings"]] == [
        ("few repeats", "info", 1),
        ("superseded record", "info", 1),
    ]
    assert summary["classification"] == "first pass"


def test_four_campaign_runs_compare_each_with_the_first(tmp_path: Path) -> None:
    """Four campaigns of one plan, A1, B1, A2, and B2, reported as four runs keep every
    record. The report compares B1, A2, and B2 with A1, and each comparison carries a
    `runs not interleaved` finding."""
    args: list[str] = []
    for day, (name, nconnect) in enumerate(
        (("A1", "1"), ("B1", "8"), ("A2", "1"), ("B2", "8"))
    ):
        records = tmp_path / name / "records"
        records.mkdir(parents=True)
        for i in range(3):
            record = make_record(
                make_phase([(0, SECOND, 2**30, 1)]),
                job_id=f"j{i}",
                started_at=T0 + timedelta(days=day, minutes=i),
                path="/mnt/nfs",
                fs_type="nfs4",
            )
            target = record.target.model_copy(
                update={
                    "mount_source": "srv:/x",
                    "mount_options": {"nconnect": nconnect},
                }
            )
            record = record.model_copy(update={"target": target})
            (records / f"{i}.json").write_text(record.model_dump_json())
        args.extend(("--run", f"{name}={records}"))
    out = tmp_path / "out"
    assert main(["report", *args, "--out", str(out), "--json"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert [r["selected"] for r in summary["runs"]] == [True] * 12
    assert sorted((c["target_label"], c["repeats"]) for c in summary["cells"]) == [
        ("A1", 3),
        ("A2", 3),
        ("B1", 3),
        ("B2", 3),
    ]
    assert sorted({(c["baseline"], c["target"]) for c in summary["comparisons"]}) == [
        ("A1", "A2"),
        ("A1", "B1"),
        ("A1", "B2"),
    ]
    assert sorted(
        f["target"] for f in summary["findings"] if f["kind"] == "runs not interleaved"
    ) == ["A2 against A1", "B1 against A1", "B2 against A1"]


def utc(day: int, hour: int, minute: int) -> datetime:
    """November `day`, 2026, at `hour`:`minute` UTC."""
    return datetime(2026, 11, day, hour, minute, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("first", "second", "failed", "detail"),
    [
        pytest.param(
            [utc(3, 9, 0), utc(3, 11, 40)],
            [utc(4, 10, 2), utc(4, 12, 30)],
            None,
            "first ran 2026-11-03 09:00Z to 11:40Z, second 2026-11-04 10:02Z to 12:30Z",
            id="one-after-the-other",
        ),
        pytest.param(
            [utc(3, 23, 0), utc(4, 1, 0)],
            [utc(4, 1, 0), utc(4, 2, 0)],
            None,
            "first ran 2026-11-03 23:00Z to 2026-11-04 01:00Z, "
            "second 2026-11-04 01:00Z to 02:00Z",
            id="touching",
        ),
        pytest.param(
            [utc(1, 9, 0), utc(3, 9, 0)],
            [utc(2, 9, 0), utc(4, 9, 0)],
            None,
            None,
            id="abab",
        ),
        pytest.param(
            [utc(3, 9, 0), utc(3, 10, 0)],
            [utc(3, 9, 30), utc(3, 10, 30)],
            None,
            None,
            id="concurrent",
        ),
        pytest.param(
            [utc(3, 9, 0), utc(3, 11, 40)],
            [utc(2, 10, 0), utc(2, 12, 0)],
            utc(1, 9, 0),
            "first ran 2026-11-03 09:00Z to 11:40Z, second 2026-11-02 10:00Z to 12:00Z",
            id="superseded",
        ),
    ],
)
def test_runs_not_interleaved(
    first: list[datetime],
    second: list[datetime],
    failed: datetime | None,
    detail: str | None,
) -> None:
    """Runs `first` and `second` compare one target, with jobs `j0` up in each
    run, and `failed` starts a failed attempt of `j0` of `first`, which the later
    record of `j0` supersedes. The selected records' start spans overlap when the
    runs ran A, B, A, B or at once on two systems, and else an info finding names
    the comparison and gives each run's span, also when the spans only touch or
    when a superseded record would make them overlap."""
    records, runs = [], {}
    for name, path, starts in (
        ("first", "/mnt/a", first),
        ("second", "/mnt/b", second),
    ):
        for i, start in enumerate(starts):
            run_id = f"{name}-{i}"
            phase = make_phase([(0, SECOND, 2**30, 1)])
            records.append(
                make_record(
                    phase, job_id=f"j{i}", run_id=run_id, started_at=start, path=path
                )
            )
            runs[run_id] = name
    if failed is not None:
        phase = make_phase([(0, SECOND, 2**30, 1)])
        records.append(
            make_record(
                phase,
                job_id="j0",
                run_id="first-failed",
                started_at=failed,
                path="/mnt/a",
                status="failed",
            )
        )
        runs["first-failed"] = "first"
    summary = build_summary(records, runs=runs)
    assert {(c.baseline, c.target) for c in summary.comparisons} == {
        ("first", "second")
    }
    found = [
        (f.severity, f.target, f.title, f.detail, f.scopes)
        for f in summary.findings
        if f.kind == "runs not interleaved"
    ]
    assert found == (
        []
        if detail is None
        else [
            (
                "info",
                "second against first",
                (
                    "1 comparison of runs that ran one after the other on second "
                    "against first"
                ),
                detail,
                [detail],
            )
        ]
    )


def nconnect_repeats() -> list[RunRecord]:
    """Three repeats each of nfs4 /mnt/nfs from srv:/x at nconnect=1, 1 GB/s, on
    hosts h0, h2, and h4, and at nconnect=8, 4 GB/s, on h1, h3, and h5, each with
    its own server address."""
    records = []
    for i, (nconnect, gbps) in enumerate([("1", 1), ("8", 4)] * 3):
        r = make_record(
            make_phase([(0, SECOND, gbps * SECOND, 1000)]),
            path="/mnt/nfs",
            fs_type="nfs4",
            started_at=T0 + timedelta(minutes=i),
        )
        options = {"rw": "", "nconnect": nconnect, "addr": f"10.0.0.{i}"}
        target = r.target.model_copy(
            update={"mount_source": "srv:/x", "mount_options": options}
        )
        ranks = r.ranks.model_copy(update={"nodes": [f"h{i}"], "node_hosts": [f"h{i}"]})
        records.append(r.model_copy(update={"target": target, "ranks": ranks}))
    return records


@pytest.mark.parametrize("run", [None, "one"], ids=["no-runs", "one-run"])
def test_mount_drift_pools_one_target(run: str | None) -> None:
    """The `nconnect_repeats`, without runs or in one run, are one target of six
    repeats whose range spans both configurations, so nothing compares. A
    `mount drift` warning names the option with its hosts per value, and the
    server address, which differs on every host, is no drift. Pooling the
    configurations changed what `cell` means, and dropping the comparison
    verdicts changed `comparisons`, so the summary is `prism.summary/v5`
    (REVIEW.md I11)."""
    records = nconnect_repeats()
    runs = None if run is None else {r.run_id: run for r in records}
    summary = build_summary(records, runs=runs)
    label = run or "nfs4:/mnt/nfs"
    cells = [(c.target_label, c.repeats, c.throughput_bps) for c in summary.cells]
    assert (summary.model_dump(by_alias=True)["schema"], cells) == (
        "prism.summary/v5",
        [(label, 6, Aggregate(median=1e9, min=1e9, max=4e9))],
    )
    assert summary.comparisons == []
    drift = [f for f in summary.findings if f.kind == "mount drift"]
    assert [(f.severity, f.target, f.title, f.detail, f.scopes) for f in drift] == [
        (
            "warning",
            label,
            f"1 mount option differed between hosts on {label}",
            "nconnect=1 on 3 hosts, nconnect=8 on 3 hosts",
            ["nconnect=1 on 3 hosts, nconnect=8 on 3 hosts"],
        )
    ]


def test_plan_target_reports_no_mount_drift() -> None:
    """The `nconnect_repeats` as the six repeats of one plan job pool into the
    plan target with no `mount drift` finding, as a plan target may pool exports
    and mount configurations by design."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "drift",
            "intent": "One data.write job on an NFS mount.",
            "targets": {"nfs": "/mnt/nfs"},
            "jobs": [
                {
                    "name": "w",
                    "scenario": "data.write",
                    "target": "nfs",
                    "ranks": 1,
                    "repeat": 6,
                }
            ],
        }
    )
    records = [
        r.model_copy(update={"job_id": job.spec.job_id, "params": job.spec.params})
        for r, job in zip(nconnect_repeats(), expand(plan))
    ]
    summary = build_summary(records, plan)
    assert [(c.target_label, c.repeats) for c in summary.cells] == [("nfs", 6)]
    assert [f.kind for f in summary.findings if f.kind == "mount drift"] == []


def client_repeats(versions: list[str | None], module: str = "nfs") -> list[RunRecord]:
    """One repeat of nfs4 /mnt/nfs per entry of `versions` on hosts a, b, c, and so
    on, the node of each showing `module` at that version, or without a version
    file for None."""
    records = []
    for i, version in enumerate(versions):
        r = make_record(
            make_phase([(0, SECOND, SECOND, 1000)]),
            path="/mnt/nfs",
            fs_type="nfs4",
            started_at=T0 + timedelta(minutes=i),
        )
        host = "abcdefgh"[i]
        modules = {module: ModuleIdentity(version=version, srcversion=None)}
        facts = [f.model_copy(update={"modules": modules}) for f in r.node_facts or []]
        ranks = r.ranks.model_copy(update={"nodes": [host], "node_hosts": [host]})
        records.append(r.model_copy(update={"node_facts": facts, "ranks": ranks}))
    return records


def test_client_drift_finding() -> None:
    """Four repeats of one cell whose hosts read two versions of the `nfs` module
    give one `client drift` warning on the target, naming each version with its
    hosts, and stay one cell."""
    summary = build_summary(client_repeats(["1.2.0", "1.2.0", "1.2.0", "1.2.1"]))
    drift = [f for f in summary.findings if f.kind == "client drift"]
    assert [(f.severity, f.target, f.title, f.detail) for f in drift] == [
        (
            "warning",
            "nfs4:/mnt/nfs",
            "1 client fact differed between hosts on nfs4:/mnt/nfs",
            "nfs version 1.2.0 on 3 hosts, 1.2.1 on 1 host",
        )
    ]
    assert [(c.target_label, c.repeats) for c in summary.cells] == [
        ("nfs4:/mnt/nfs", 4)
    ]


def test_client_drift_names_absent_version_files() -> None:
    """A module whose `version` file two hosts lack reads `absent`, last."""
    records = client_repeats(["1.2.0", None, "1.2.0", None])
    [drift] = [f for f in build_summary(records).findings if f.kind == "client drift"]
    assert drift.detail == "nfs version 1.2.0 on 2 hosts, absent on 2 hosts"


def test_client_drift_skips_modules_some_hosts_do_not_show() -> None:
    """Hosts a and b also show `nfsv3`, as an unrelated mount may load it beside
    an nfs4 one, so it gives no reading, while the `nfs` module that every host
    shows still does."""
    records = []
    for i, r in enumerate(client_repeats(["1.2.0", "1.2.0", "1.2.0", "1.2.1"])):
        extra = {"nfsv3": ModuleIdentity(version=None, srcversion="AAA")}
        facts = [
            f.model_copy(update={"modules": {**(f.modules or {}), **extra}})
            if i < 2
            else f
            for f in r.node_facts or []
        ]
        records.append(r.model_copy(update={"node_facts": facts}))
    drift = [f for f in build_summary(records).findings if f.kind == "client drift"]
    assert [f.detail for f in drift] == [
        "nfs version 1.2.0 on 3 hosts, 1.2.1 on 1 host"
    ]


def test_capability_tables() -> None:
    """Each selected record of a target, a skipped one too, gives what its nodes
    probed to `capabilities`, counting each host once, and a node that did not
    resolve the mount gives nothing. A selected record skipped for a capability
    gives a `capability_skips` row with the fact its own nodes probed, and its
    `run skipped` finding names the capability. A superseded record gives
    neither."""
    no_einval = CapabilityFact(supported=False, errno="EINVAL")
    yes = CapabilityFact(supported=True)
    nfs_only = CapabilityFact(supported=None, note="judged only on NFS")

    def record(
        minute: int,
        nodes: int,
        capability: Capability | None = None,
        path: str = "/mnt/fixture",
        job_id: str | None = None,
    ) -> RunRecord:
        error = ErrorInfo(
            kind=ErrorKind.MISSING_DEPENDENCY,
            message="refused",
            rank=0,
            capability=capability,
        )
        return make_record(
            make_phase([(n, SECOND, SECOND, 1) for n in range(nodes)]),
            run_id=f"r{minute}",
            job_id=job_id,
            started_at=T0 + timedelta(minutes=minute),
            path=path,
            fs_type="ext4" if path == "/mnt/fixture" else "xfs",
            status="ok" if capability is None else "skipped",
            error=None if capability is None else error,
        )

    no_xattr = CapabilityFact(supported=False, errno="ENOTSUP")
    records = [
        with_capabilities(record(0, 1, path="/mnt/other"), {"copy_offload": nfs_only}),
        with_capabilities(
            record(1, 3),
            {"user_xattr": yes, "rename_noreplace": no_einval},
            {"user_xattr": yes, "rename_noreplace": no_einval},
            {"user_xattr": no_xattr, "rename_noreplace": no_einval},
        ),
        with_capabilities(
            record(2, 1, "rename_noreplace"), {"rename_noreplace": no_einval}
        ),
        with_capabilities(record(3, 1), None),
        with_capabilities(record(4, 1, "reflink", job_id="j"), {"reflink": yes}),
        record(5, 1, job_id="j"),
        with_capabilities(record(6, 1, "direct_io", path="/mnt/other"), None),
    ]

    summary = build_summary(records)

    assert [(c.target_label, c.capability, c.value) for c in summary.capabilities] == [
        ("ext4:/mnt/fixture", "rename_noreplace", "no (EINVAL) on 3"),
        ("ext4:/mnt/fixture", "user_xattr", "mixed: yes on 2, no (ENOTSUP) on 1"),
        ("xfs:/mnt/other", "copy_offload", "unknown (judged only on NFS) on 1"),
    ]
    skips = [(k.run_id, k.capability, k.fact) for k in summary.capability_skips]
    assert skips == [
        ("r2", "rename_noreplace", "no (EINVAL) on 1"),
        ("r6", "direct_io", None),
    ]
    head = "data.write ranks=1 r{}: missing_dependency on rank 0, refused; capability"
    assert [f.detail for f in summary.findings if f.kind == "run skipped"] == [
        f"{head.format(2)} rename_noreplace",
        f"{head.format(6)} direct_io",
    ]


@pytest.mark.parametrize(
    ("node_hosts", "nodes"),
    [
        pytest.param(None, [0, 1], id="no_node_hosts"),
        pytest.param(["h0"], [0, 1], id="short_node_hosts"),
        pytest.param(["h0", "h1"], [1, -1], id="negative_node"),
    ],
)
def test_capabilities_of_a_node_without_a_host(
    node_hosts: list[str] | None, nodes: list[int]
) -> None:
    """A node that `ranks.node_hosts` names no host for, in a record without the
    list, with a shorter one, or at a negative index, counts as its label `node
    <k>`, so the two nodes of the record count as two hosts."""
    reflink: dict[Capability, CapabilityFact] = {
        "reflink": CapabilityFact(supported=True)
    }
    record = with_capabilities(
        make_record(make_phase([(0, SECOND, SECOND, 1), (1, SECOND, SECOND, 1)])),
        reflink,
        reflink,
    )
    doc = record.model_dump(mode="json", by_alias=True)
    del doc["ranks"]["node_hosts"]
    if node_hosts is not None:
        doc["ranks"]["node_hosts"] = node_hosts
    for f, node in zip(doc["node_facts"], nodes, strict=True):
        f["node"] = node
    summary = build_summary([RunRecord.model_validate(doc)])
    assert [(c.capability, c.value) for c in summary.capabilities] == [
        ("reflink", "yes on 2")
    ]


def test_client_drift_names_kernel_and_srcversion() -> None:
    """Hosts a and b run kernel 6.8 and c and d 6.9, and a and c load a build of
    the `nfs` module that b and d do not, at one version, so the kernel and the
    module's srcversion are two client facts."""
    records = []
    for i, r in enumerate(client_repeats(["1.2.0"] * 4)):
        nfs = ModuleIdentity(version="1.2.0", srcversion="AAA" if i % 2 else "BBB")
        update = {"kernel": "6.8" if i < 2 else "6.9", "modules": {"nfs": nfs}}
        facts = [f.model_copy(update=update) for f in r.node_facts or []]
        records.append(r.model_copy(update={"node_facts": facts}))
    [drift] = [f for f in build_summary(records).findings if f.kind == "client drift"]
    assert drift.scopes == [
        "kernel 6.8 on 2 hosts, 6.9 on 2 hosts",
        "nfs srcversion AAA on 2 hosts, BBB on 2 hosts",
    ]


@pytest.mark.parametrize(
    ("module", "fs_type"), [("lustre", "nfs4"), ("nfs", "ext4"), ("nfs", "nfs")]
)
def test_client_drift_reads_only_the_targets_client(module: str, fs_type: str) -> None:
    """Hosts that show two versions of `module` give `client drift` only when the
    target's client uses it: the Lustre module on an NFS target and the NFS
    module on ext4 give none."""
    records = [
        r.model_copy(
            update={"target": r.target.model_copy(update={"fs_type": fs_type})}
        )
        for r in client_repeats(["1.2.0", "1.2.1"], module)
    ]
    drift = [f for f in build_summary(records).findings if f.kind == "client drift"]
    assert [f.detail for f in drift] == (
        ["nfs version 1.2.0 on 1 host, 1.2.1 on 1 host"] if fs_type == "nfs" else []
    )


def test_client_drift_with_plan() -> None:
    """With a plan the same four repeats, as one job's, still give the
    `client drift` finding, as a client is no part of a plan target."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "drift",
            "intent": "One data.write job on an NFS mount.",
            "targets": {"nfs": "/mnt/nfs"},
            "jobs": [
                {
                    "name": "w",
                    "scenario": "data.write",
                    "target": "nfs",
                    "ranks": 1,
                    "repeat": 4,
                }
            ],
        }
    )
    versions: list[str | None] = ["1.2.0", "1.2.0", "1.2.0", "1.2.1"]
    records = [
        r.model_copy(update={"job_id": job.spec.job_id, "params": job.spec.params})
        for r, job in zip(client_repeats(versions), expand(plan))
    ]
    drift = [
        f for f in build_summary(records, plan).findings if f.kind == "client drift"
    ]
    assert [(f.target, f.detail) for f in drift] == [
        ("nfs", "nfs version 1.2.0 on 3 hosts, 1.2.1 on 1 host")
    ]


def test_client_drift_old_records_silent() -> None:
    """Records without `modules`, written before PRISM recorded them, give no
    `client drift` finding, whatever their kernels."""
    records = [
        r.model_copy(
            update={
                "node_facts": [
                    f.model_copy(update={"modules": None, "kernel": f"6.{i}"})
                    for f in r.node_facts or []
                ]
            }
        )
        for i, r in enumerate(client_repeats(["1.2.0", "1.2.1"]))
    ]
    assert [
        f for f in build_summary(records).findings if f.kind == "client drift"
    ] == []


def test_client_drift_reads_each_node_on_its_own_host() -> None:
    """One record on hosts h0, h1, and h2, whose nodes show the `nfs` module at
    1.2.0, 1.2.1, and 1.2.1, reads each node on its own host."""
    r = make_record(
        make_phase([(n, SECOND, SECOND, 1000) for n in range(3)]),
        path="/mnt/nfs",
        fs_type="nfs4",
    )
    facts = [
        f.model_copy(
            update={"modules": {"nfs": ModuleIdentity(version=v, srcversion=None)}}
        )
        for f, v in zip(r.node_facts or [], ["1.2.0", "1.2.1", "1.2.1"])
    ]
    summary = build_summary([r.model_copy(update={"node_facts": facts})])
    [drift] = [f for f in summary.findings if f.kind == "client drift"]
    assert drift.detail == "nfs version 1.2.0 on 1 host, 1.2.1 on 2 hosts"


def client_sweep(versions: tuple[str, str]) -> Summary:
    """The summary of an `agent.session` sweep at 1 and 4 agents on nfs4, three
    repeats per level, each repeat on its own host, whose node shows the `nfs`
    module at its level's entry of `versions`."""
    records, raws = [], {}
    for i in range(6):
        agents, version = (1, versions[0]) if i < 3 else (4, versions[1])
        r, raw = agent_run([0], [2700] * agents)
        modules = {"nfs": ModuleIdentity(version=version, srcversion=None)}
        host = f"host-{i}"
        r = r.model_copy(
            update={
                "run_id": f"sweep-{i}",
                "started_at": T0 + timedelta(minutes=i),
                "target": r.target.model_copy(update={"fs_type": "nfs4"}),
                "ranks": r.ranks.model_copy(
                    update={"nodes": [host], "node_hosts": [host]}
                ),
                "node_facts": [
                    f.model_copy(update={"modules": modules})
                    for f in r.node_facts or []
                ],
            }
        )
        records.append(r)
        raws[r.run_id] = next(iter(raw.values()))
    return build_summary(records, raws=raws)


def test_client_drift_confounds_the_sweep_level_on_the_other_module() -> None:
    """A sweep whose two levels ran on hosts with other `nfs` versions gives one
    `client drift` finding on its target and the same cells as the sweep on one
    version. Its level 4 compares with level 1 as an `agent.session` A/B with
    `clients` in `vary` does, so the other module version confounds it beside
    the unreadable allocations and incomplete facts that confound both sweeps'
    levels."""
    mixed, uniform = client_sweep(("1.2.0", "1.2.1")), client_sweep(("1.2.0", "1.2.0"))
    drift = [f for f in mixed.findings if f.kind == "client drift"]
    assert [(f.target, f.detail) for f in drift] == [
        ("nfs4:/mnt/fixture", "nfs version 1.2.0 on 3 hosts, 1.2.1 on 3 hosts")
    ]
    assert [f for f in uniform.findings if f.kind == "client drift"] == []
    assert mixed.cells == uniform.cells
    unproved = "allocation unproved: effective_cpus not readable"
    level_1 = f"{unproved}, node_facts incomplete"
    differs = f"{unproved}, agent client differs: node_facts incomplete"
    assert [
        [lvl.confound for lvl in s.agent_scaling[0].levels] for s in (mixed, uniform)
    ] == [
        [level_1, f"{differs}, node_facts.modules.nfs"],
        [level_1, differs],
    ]


SH = ToolIdentity(name="sh", version="sh 5.2", sha256="d" * 64)


def tool_repeats(*gits: ToolIdentity | None) -> list[RunRecord]:
    """One `workflow.git_clone` repeat on xfs /mnt/x per entry of `gits`, on
    hosts a, b, c, and so on, the node of each identifying that git, or no tool
    for None, as a record written before PRISM identified tools."""
    records = []
    for i, git in enumerate(gits):
        r = make_record(
            make_phase([(0, SECOND, SECOND, 1)], name="clone"),
            scenario="workflow.git_clone",
            path="/mnt/x",
            fs_type="xfs",
            started_at=T0 + timedelta(minutes=i),
        )
        host = "abcdefgh"[i]
        ranks = r.ranks.model_copy(update={"nodes": [host], "node_hosts": [host]})
        r = r.model_copy(update={"ranks": ranks})
        records.append(with_tools(r, [git] if git else []))
    return records


def test_mixed_toolchain_finding() -> None:
    """Four repeats of one cell whose hosts ran two git binaries give one `mixed
    toolchain` warning on the target, naming each binary with its hosts, stay
    one cell, and list each record's digest in `runs`."""
    summary = build_summary(tool_repeats(GIT_2_43, GIT_2_43, GIT_2_43, GIT_2_39))
    mixed = [f for f in summary.findings if f.kind == "mixed toolchain"]
    assert [(f.severity, f.target, f.title, f.detail) for f in mixed] == [
        (
            "warning",
            "xfs:/mnt/x",
            "1 toolchain fact differed between nodes or repeats on xfs:/mnt/x",
            (
                "workflow.git_clone ranks=1 git: git version 2.39.3 (cccccccccccc) on 1 host, "
                "git version 2.43.0 (aaaaaaaaaaaa) on 3 hosts"
            ),
        )
    ]
    assert [(c.target_label, c.repeats) for c in summary.cells] == [("xfs:/mnt/x", 4)]
    assert [r.tools_digest for r in summary.runs] == [
        ["5e6d2d8042d22b50"],
        ["5e6d2d8042d22b50"],
        ["5e6d2d8042d22b50"],
        ["8a6d22231f153cfc"],
    ]


def test_mixed_toolchain_with_plan() -> None:
    """With a plan the same repeats, as one job's, still give the finding, on
    the plan target."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "tools",
            "intent": "One workflow.git_clone job on xfs.",
            "targets": {"x": "/mnt/x"},
            "jobs": [
                {
                    "name": "c",
                    "scenario": "workflow.git_clone",
                    "target": "x",
                    "ranks": 1,
                    "repeat": 2,
                }
            ],
        }
    )
    records = [
        r.model_copy(update={"job_id": job.spec.job_id, "params": job.spec.params})
        for r, job in zip(tool_repeats(GIT_2_43, GIT_2_39), expand(plan))
    ]
    mixed = [
        f for f in build_summary(records, plan).findings if f.kind == "mixed toolchain"
    ]
    assert [(f.target, f.detail) for f in mixed] == [
        (
            "x",
            (
                "workflow.git_clone ranks=1 git: git version 2.39.3 (cccccccccccc) on 1 host, "
                "git version 2.43.0 (aaaaaaaaaaaa) on 1 host"
            ),
        )
    ]


def test_mixed_toolchain_ignores_untooled_records() -> None:
    """A cell of two records with one git and one written before PRISM
    identified tools gives no finding, and the old record's digests are
    empty."""
    summary = build_summary(tool_repeats(GIT_2_43, GIT_2_43, None))
    assert [f for f in summary.findings if f.kind == "mixed toolchain"] == []
    assert [r.tools_digest for r in summary.runs][-1] == []


def test_mixed_toolchain_is_per_cell() -> None:
    """Two cells on one target, whose params differ, that ran different git
    binaries give no finding, as their params may name other tools by design."""
    records = [
        r.model_copy(update={"params": {"num_files": 1000 * (i + 1)}})
        for i, r in enumerate(tool_repeats(GIT_2_43, GIT_2_39))
    ]
    summary = build_summary(records)
    assert len({c.cell for c in summary.cells}) == 2
    assert [f for f in summary.findings if f.kind == "mixed toolchain"] == []


def test_mixed_toolchain_reads_each_node() -> None:
    """One clone on hosts h0, h1, and h2 whose nodes ran two builds of one git
    version and a git that node 2 could not read, on a C library that node 2
    could not read either, gives one scope per fact, the unread git and C
    library as `-`."""
    phase = make_phase([(n, SECOND, SECOND, 1) for n in range(3)], name="clone")
    r = make_record(phase, scenario="workflow.git_clone")
    rebuilt = GIT_2_43.model_copy(update={"sha256": "b" * 64})
    unread = ToolIdentity(name="git", error="not found on PATH")
    r = with_tools(r, [GIT_2_43], [rebuilt], [unread])
    no_libc = {"libc": None, "tools_digest": tools_digest([unread], None)}
    facts = [
        f.model_copy(update=no_libc) if f.node == 2 else f for f in r.node_facts or []
    ]
    summary = build_summary([r.model_copy(update={"node_facts": facts})])
    [mixed] = [f for f in summary.findings if f.kind == "mixed toolchain"]
    assert mixed.scopes == [
        (
            "workflow.git_clone ranks=3 git: - (-) on 1 host, "
            "git version 2.43.0 (aaaaaaaaaaaa) on 1 host, "
            "git version 2.43.0 (bbbbbbbbbbbb) on 1 host"
        ),
        "workflow.git_clone ranks=3 libc: - on 1 host, glibc 2.34 on 2 hosts",
    ]


def test_unknown_toolchain_gives_no_reading() -> None:
    """A clone whose node 1 could not identify its git gives that node no digest
    in its run's `tools_digest`, no tool row, and no `mixed toolchain` reading."""
    phase = make_phase([(n, SECOND, SECOND, 1) for n in range(2)], name="clone")
    r = with_tools(
        make_record(phase, scenario="workflow.git_clone"), [GIT_2_43], [GIT_2_43]
    )
    lost = GIT_2_43.model_copy(
        update={"version": None, "error": "version: no exit in 10 s"}
    )
    facts = [
        f.model_copy(update={"tools": [lost], "tools_digest": None})
        if f.node == 1
        else f
        for f in r.node_facts or []
    ]
    summary = build_summary([r.model_copy(update={"node_facts": facts})])
    assert [f for f in summary.findings if f.kind == "mixed toolchain"] == []
    assert [x.tools_digest for x in summary.runs] == [["5e6d2d8042d22b50"]]
    assert [(t.name, t.hosts) for t in summary.tools] == [("git", 1), ("libc", 1)]


@pytest.mark.parametrize(
    "nodes",
    [([GIT_2_43], [GIT_2_43, SH]), ([GIT_2_43, SH], [GIT_2_43])],
    ids=["sh-on-second", "sh-on-first"],
)
def test_mixed_toolchain_reads_every_named_tool(
    nodes: tuple[list[ToolIdentity], list[ToolIdentity]],
) -> None:
    """Two repeats of one clone on hosts a and b that both ran one git, where
    only one named `sh`, as records of two PRISM builds may, give the `sh`
    scope with the other host as `-`, whichever repeat names it."""
    records = [with_tools(r, n) for r, n in zip(tool_repeats(None, None), nodes)]
    summary = build_summary(records)
    [mixed] = [f for f in summary.findings if f.kind == "mixed toolchain"]
    assert mixed.scopes == [
        "workflow.git_clone ranks=1 sh: - on 1 host, sh 5.2 (dddddddddddd) on 1 host"
    ]


def on_host(r: RunRecord, host: str) -> RunRecord:
    """Return the one-node record `r` run on `host`."""
    ranks = r.ranks.model_copy(update={"nodes": [host], "node_hosts": [host]})
    return r.model_copy(update={"ranks": ranks})


def test_tool_rows() -> None:
    """Each tool as a target's nodes identified it gives a row per
    `tools_digest`, tool, and path, the C library as `libc`, with the distinct
    hosts that gave it: on xfs:/mnt/x, git 2.43.0 at /usr/bin on hosts a, b, and
    a again, and at /opt/bin on host d, git 2.39.3 on host e, and nothing from
    a record written before PRISM identified tools; on xfs:/mnt/y, git 2.39.3
    on host a."""
    git = GIT_2_43.model_copy(update={"path": "/usr/bin/git"})
    moved = GIT_2_43.model_copy(update={"path": "/opt/bin/git"})
    old = GIT_2_39.model_copy(update={"path": "/usr/bin/git"})
    records = tool_repeats(git, git, git, moved, old, None)
    records[2] = on_host(records[2], "a")
    (y,) = tool_repeats(old)
    target = y.target.model_copy(update={"path": "/mnt/y", "path_template": "/mnt/y"})
    records.append(y.model_copy(update={"run_id": "y", "target": target}))
    rows = [
        (t.target_label, t.tools_digest, t.name, t.version, t.path, t.sha256, t.hosts)
        for t in build_summary(records).tools
    ]
    new, older = "5e6d2d8042d22b50", "8a6d22231f153cfc"
    assert rows == [
        ("xfs:/mnt/x", new, "git", "git version 2.43.0", "/opt/bin/git", "a" * 64, 1),
        ("xfs:/mnt/x", new, "git", "git version 2.43.0", "/usr/bin/git", "a" * 64, 2),
        ("xfs:/mnt/x", new, "libc", "glibc 2.34", None, None, 3),
        ("xfs:/mnt/x", older, "git", "git version 2.39.3", "/usr/bin/git", "c" * 64, 1),
        ("xfs:/mnt/x", older, "libc", "glibc 2.34", None, None, 1),
        ("xfs:/mnt/y", older, "git", "git version 2.39.3", "/usr/bin/git", "c" * 64, 1),
        ("xfs:/mnt/y", older, "libc", "glibc 2.34", None, None, 1),
    ]


def test_client_rows() -> None:
    """Each client that a target's nodes ran gives a row per kernel and identity
    of the modules its client uses, with the distinct hosts that ran it. On
    nfs4:/mnt/nfs: `nfs` at 1.2.0 on hosts a, b, and a again, its `lustre` module
    left out, at 1.2.0 on kernel 6.9 on host d, at 1.2.1 on host e, without a
    version file on host f, and at 1.2.0 with another srcversion on host h, and
    nothing from host g's record without `modules`. An ext4 target gives its
    kernel alone."""

    def facts(r: RunRecord, **update: Any) -> RunRecord:
        found = [f.model_copy(update=update) for f in r.node_facts or []]
        return r.model_copy(update={"node_facts": found})

    def nfs(version: str | None) -> dict[str, ModuleIdentity]:
        return {"nfs": ModuleIdentity(version=version, srcversion=None)}

    records = client_repeats(
        ["1.2.0", "1.2.0", "1.2.0", "1.2.0", "1.2.1", None, None, "1.2.0"]
    )
    lustre = ModuleIdentity(version=None, srcversion="CCC")
    records[0] = facts(records[0], modules={"lustre": lustre, **nfs("1.2.0")})
    records[2] = on_host(records[2], "a")
    records[3] = facts(records[3], kernel="6.9")
    records[6] = facts(records[6], modules=None)
    rebuilt = {"nfs": ModuleIdentity(version="1.2.0", srcversion="AAA")}
    records[7] = facts(records[7], modules=rebuilt)
    (local,) = client_repeats(["1.2.0"])
    target = local.target.model_copy(
        update={"fs_type": "ext4", "path": "/mnt/x", "path_template": "/mnt/x"}
    )
    records.append(local.model_copy(update={"run_id": "x", "target": target}))
    rows = [
        (c.target_label, c.kernel, c.modules, c.hosts)
        for c in build_summary(records).clients
    ]
    assert rows == [
        ("ext4:/mnt/x", "6.8.0-1", {}, 1),
        ("nfs4:/mnt/nfs", "6.8.0-1", nfs(None), 1),
        ("nfs4:/mnt/nfs", "6.8.0-1", nfs("1.2.0"), 2),
        ("nfs4:/mnt/nfs", "6.8.0-1", rebuilt, 1),
        ("nfs4:/mnt/nfs", "6.8.0-1", nfs("1.2.1"), 1),
        ("nfs4:/mnt/nfs", "6.9", nfs("1.2.0"), 1),
    ]


def test_client_rows_keep_modules_every_node_shows() -> None:
    """A client module that only some hosts show, `nfsv3` loaded on host b beside
    the nfs4 mount, is left out of the rows as it is out of `client drift`, so
    hosts a and b give one row and no finding."""
    records = client_repeats(["1.2.0", "1.2.0"])
    nfsv3 = ModuleIdentity(version=None, srcversion="CCC")
    facts = [
        f.model_copy(update={"modules": {**(f.modules or {}), "nfsv3": nfsv3}})
        for f in records[1].node_facts or []
    ]
    records[1] = records[1].model_copy(update={"node_facts": facts})
    summary = build_summary(records)
    rows = [(c.target_label, c.kernel, c.modules, c.hosts) for c in summary.clients]
    nfs = {"nfs": ModuleIdentity(version="1.2.0", srcversion=None)}
    assert rows == [("nfs4:/mnt/nfs", "6.8.0-1", nfs, 2)]
    assert [f.kind for f in summary.findings if f.kind == "client drift"] == []


def two_mount_records(path: str, fs_type: str, source: str) -> list[RunRecord]:
    """The `plan_records` of plans/summary-two-cells.yaml on ext4:/mnt/scratch,
    then the same six JobSpecs an hour later, with new run ids, on `fs_type` at
    `path` from mount source `source`."""
    first = plan_records(load_plan(FIXTURES / "plans" / "summary-two-cells.yaml"))
    target = {"path": path, "path_template": path, "fs_type": fs_type}
    second = [
        r.model_copy(
            update={
                "run_id": f"{r.run_id}-b",
                "started_at": r.started_at + timedelta(hours=1),
                "target": r.target.model_copy(
                    update={**target, "mount_source": source}
                ),
            }
        )
        for r in first
    ]
    return first + second


@pytest.mark.parametrize(
    ("mount", "labels", "detail"),
    [
        pytest.param(
            ("/dev/shm/x", "tmpfs", "tmpfs"),
            ["scratch (ext4:/mnt/scratch)", "scratch (tmpfs:/dev/shm/x)"],
            "scratch: ext4:/mnt/scratch, tmpfs:/dev/shm/x",
            id="other-fs-type",
        ),
        pytest.param(
            ("/mnt/b", "ext4", "/dev/loop0"),
            ["scratch (ext4:/mnt/b)", "scratch (ext4:/mnt/scratch)"],
            "scratch: ext4:/mnt/b, ext4:/mnt/scratch",
            id="other-path",
        ),
        pytest.param(
            ("/mnt/scratch", "ext4", "/dev/loop1"), ["scratch"], None, id="other-export"
        ),
    ],
)
def test_plan_target_on_two_mounts_keeps_them_apart(
    mount: tuple[str, str, str], labels: list[str], detail: str | None
) -> None:
    """A plan target that two sites map to two filesystems or paths becomes one
    target per mount, which the cells, findings, and answers name, while two
    exports at one path still pool, as a plan target pools them by design."""
    plan = load_plan(FIXTURES / "plans" / "summary-two-cells.yaml")
    records = two_mount_records(*mount)
    summary = build_summary(records, plan)
    assert sorted({r.target_label for r in summary.runs}) == labels
    assert sorted((c.cell_label, c.repeats) for c in summary.cells) == [
        (f"data.write file_size={size} ranks=1 {label}", 3)
        for size in (1048576, 4096)
        for label in labels
    ]
    split = [
        (f.severity, f.target, f.title, f.detail)
        for f in summary.findings
        if f.kind == "split target"
    ]
    title = "1 plan target mapped to more than one filesystem or path"
    assert split == ([] if detail is None else [("warning", None, title, detail)])
    (run,) = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    answers = [a for b in run_view(run).benchmarks for a in b.answers]
    heads = [f"data.write: target {label}: " for label in labels]
    if detail is None:
        heads = ["data.write: "]
    assert len(answers) == len(heads)
    assert all(a.startswith(h) for a, h in zip(answers, heads))


@pytest.mark.parametrize(
    ("labels", "error"),
    [
        (
            {
                "scratch (ext4:/mnt/scratch)": "site-a",
                "scratch (tmpfs:/dev/shm/x)": "site-b",
            },
            None,
        ),
        ({"scratch": "x"}, "--label names no target of the records: scratch"),
    ],
    ids=["by-mount", "plain-name"],
)
def test_split_plan_target_takes_labels_by_mount(
    labels: dict[str, str], error: str | None
) -> None:
    """`--label` names a split plan target by its mount, and the plain plan target
    name then names no target."""
    plan = load_plan(FIXTURES / "plans" / "summary-two-cells.yaml")
    records = two_mount_records("/dev/shm/x", "tmpfs", "tmpfs")
    if error is None:
        summary = build_summary(records, plan, labels=labels)
        assert {r.target_label for r in summary.runs} == {"site-a", "site-b"}
        return
    with pytest.raises(UsageError) as err:
        build_summary(records, plan, labels=labels)
    assert (err.value.kind, str(err.value)) == (ErrorKind.VALIDATION, error)


def test_run_study_compares_mount_configurations() -> None:
    """The `nconnect_repeats` reported as runs `nc1` and `nc8`, one per
    configuration, compare 4 GB/s against 1 GB/s on three repeats a side, with no
    drift within either run."""
    records = nconnect_repeats()
    runs = {r.run_id: f"nc{r.target.mount_options['nconnect']}" for r in records}
    summary = build_summary(records, runs=runs)
    rate = summary.comparisons[0]
    sides = (rate.baseline, rate.target, rate.baseline_repeats, rate.target_repeats)
    assert (rate.metric, *sides, rate.ratio) == (
        "throughput_bps",
        "nc1",
        "nc8",
        3,
        3,
        4.0,
    )
    assert [f for f in summary.findings if f.kind == "mount drift"] == []


@pytest.mark.parametrize(
    ("readings", "detail"),
    [
        (
            [(["h0"], {"noac": ""}), (["h1"], {"noac": ""}), (["h0"], {"noac": ""})]
            + [(["h2"], {})],
            "noac on 2 hosts, absent on 1 host",
        ),
        (
            [(["h0"], {"vers": "4.2"}), ([], {"vers": "4.1"}), ([], {"vers": "4.1"})],
            "vers=4.1 on 2 records with no host recorded, vers=4.2 on 1 host",
        ),
        (
            [(["h0"], {"vers": "4.2"}), (["h1"], {}), ([], {})],
            "vers=4.2 on 1 host, absent on 1 host and 1 record with no host recorded",
        ),
        (
            [(["h0", "h1"], {"noac": ""}), (["h0", "h2"], {"noac": ""})]
            + [(["h3", "h1"], {})],
            "noac on 1 host, absent on 1 host",
        ),
        (
            [
                (["h0"], {"a": "1", "b": "1"}),
                (["h1"], {"a": "1", "b": "1"}),
                (["h2"], {"a": "1", "b": "2"}),
                (["h3"], {"a": "2", "b": "2"}),
            ],
            "b=1 on 2 hosts, b=2 on 2 hosts",
        ),
    ],
    ids=["hosts", "unrecorded", "mixed", "lead-node", "worst"],
)
def test_mount_drift_counts_hosts(
    readings: list[tuple[list[str], dict[str, str]]], detail: str
) -> None:
    """Each record reads its target's mount options on the host of its lowest
    node, given first, so a value counts the distinct hosts that read it, a
    valueless option by its name and a missing one as `absent`, last. A 2-node
    record from before `node_hosts`, with no hosts given, names no host. The
    detail is the option with the most readings off its most common value."""
    records = []
    for i, (hosts, options) in enumerate(readings):
        r = placed(i, list(range(len(hosts))) or [0, 1], 1)
        named = {"nodes": sorted(hosts or ["x", "y"]), "node_hosts": hosts}
        target = r.target.model_copy(update={"mount_options": options})
        ranks = r.ranks.model_copy(update=named)
        records.append(r.model_copy(update={"target": target, "ranks": ranks}))
    findings = build_summary(records).findings
    assert [f.detail for f in findings if f.kind == "mount drift"] == [detail]


def test_host_hits_name_the_target_list_entry() -> None:
    """Three target-list records on /mnt/a,/mnt/b, node 0 on /mnt/a and node 1 on
    /mnt/b, with /mnt/b from u:/b at nconnect=1 on hosts p and q, then from v:/b
    at nconnect=8 on p and r, and on s and r. The records are one cell of 3
    repeats. Node 1 leads /mnt/b and reads its mount, so nconnect=8 and address v
    count host r once, not hosts p and s, and each text names its entry."""
    records = []
    for run_id, hosts, nconnect, source in [
        ("ab1", ["p", "q"], "1", "u:/b"),
        ("ab8", ["p", "r"], "8", "v:/b"),
        ("ab8b", ["s", "r"], "8", "v:/b"),
    ]:
        r = target_list(run_id, [A, B], [0, 1])
        a, b = r.targets or []
        mount = {"mount_options": {"nconnect": nconnect}, "mount_source": source}
        b = b.model_copy(update=mount)
        ranks = r.ranks.model_copy(update={"nodes": sorted(hosts), "node_hosts": hosts})
        records.append(r.model_copy(update={"targets": [a, b], "ranks": ranks}))
    summary = build_summary(records)
    assert [(c.target_label, c.repeats) for c in summary.cells] == [
        ("ext4:/mnt/a,xfs:/mnt/b", 3)
    ]
    assert [(f.kind, f.detail) for f in summary.findings if f.target] == [
        ("mount drift", "xfs:/mnt/b nconnect=1 on 1 host, nconnect=8 on 1 host"),
        (
            "server addresses",
            "xfs:/mnt/b reached through 2 server addresses: u on 1 host, v on 1 host",
        ),
    ]


def test_mount_drift_reads_the_victim_lead() -> None:
    """Three neighbor jobs whose victim, on node 0, and neighbor, on node 1, share
    /mnt/a, on hosts p and q without noatime, then p and r, and s and r, with it.
    The victim's lead reads the mount, so noatime counts hosts p and s."""
    records = []
    for run_id, hosts, options in [
        ("pq", ["p", "q"], {}),
        ("pr", ["p", "r"], {"noatime": ""}),
        ("sr", ["s", "r"], {"noatime": ""}),
    ]:
        r = role_lists(run_id, [A], A)
        target = r.target.model_copy(update={"mount_options": options})
        ranks = r.ranks.model_copy(update={"nodes": sorted(hosts), "node_hosts": hosts})
        update = {"target": target, "targets": [target], "ranks": ranks}
        records.append(r.model_copy(update=update))
    findings = build_summary(records).findings
    assert [f.detail for f in findings if f.kind == "mount drift"] == [
        "noatime on 2 hosts, absent on 1 host"
    ]


LOST = SlowOpRecord(
    rank=0, op_index=7, latency_ns=2_000_000, started_at=T0, path=None, errno="ENOENT"
)
WON = LOST.model_copy(
    update={"rank": 1, "op_index": 3, "latency_ns": 1_500_000, "errno": None}
)


@pytest.mark.parametrize(
    ("scenario", "errno_counts", "slow_ops", "gate", "items"),
    [
        ("coord.claim", {"ENOENT": 40000}, [], ("ok", 1, 1, ""), []),
        (
            "coord.claim",
            {"EIO": 1, "ENOENT": 40000},
            [],
            ("warn", 0, 1, "1 with ops that raised"),
            [("op errors", "coord.claim ranks=2 claim repeat 0: EIO 1")],
        ),
        (
            "data.read",
            {"ENOENT": 1},
            [],
            ("warn", 0, 1, "1 with ops that raised"),
            [("op errors", "data.read ranks=2 claim repeat 0: ENOENT 1")],
        ),
        (
            "coord.claim",
            {"ENOENT": 40000},
            [LOST, WON],
            ("ok", 1, 1, ""),
            [
                (
                    "slow op",
                    (
                        "coord.claim ranks=2 claim repeat 0: 1.50 ms on rank 1, 150x "
                        "the p50 of 10.0 µs"
                    ),
                )
            ],
        ),
    ],
    ids=["claim", "claim-eio", "read", "slow"],
)
def test_expected_errnos_are_not_op_errors(
    scenario: str,
    errno_counts: dict[str, int],
    slow_ops: list[SlowOpRecord],
    gate: tuple[str, int, int, str],
    items: list[tuple[str, str]],
) -> None:
    """A 2-rank phase `claim` of 20,000 ops per rank, each op 10 us, whose ranks
    raised `errno_counts`. The ENOENT of a lost `coord.claim` race is no op error,
    so the gate and the issues leave it out, and the slow op issue picks the
    slowest win, 150 times the p50, over a 2 ms lost race. The same counts under
    `data.read`, in a phase of the same name, still warn."""
    phase = make_phase(
        [(0, 2 * 10**8, 0, 20000), (1, 2 * 10**8, 0, 20000)], name="claim"
    )
    phase = phase.model_copy(
        update={"errno_counts": errno_counts, "slow_ops": slow_ops}
    )
    summary = build_summary([make_record(phase, scenario=scenario)])
    [errors] = [g for g in summary.gates if g.gate == "ops finished without errors"]
    assert (errors.state, errors.passed, errors.total, errors.detail) == gate
    kinds = {"op errors", "slow op"}
    assert [(f.kind, f.detail) for f in summary.findings if f.kind in kinds] == items


def two_reads() -> list[RunRecord]:
    """Return two data.read records of one cell, with op errors in the first."""
    good = make_phase(
        [(0, 2 * 10**9, 2 * 2**20, 1000), (1, 2 * 10**9, 2 * 2**20, 1000)],
        name="read-1048576",
    )
    bad = good.model_copy(update={"errno_counts": {"ENOENT": 40, "ESTALE": 2}})
    return [
        make_record(
            bad, scenario="data.read", params={"file_size": [2**20]}, started_at=T0
        ),
        make_record(
            good,
            scenario="data.read",
            params={"file_size": [2**20]},
            started_at=T0 + timedelta(minutes=1),
        ),
    ]


def test_gates_name_the_items_they_count() -> None:
    """Two ok reads form one cell, and one phase has op errors. Each gate names
    the phases, cells, or records it counts."""
    summary = build_summary(two_reads())
    gates = {"ops finished without errors", "at least 3 repeats", "records finished ok"}
    assert {
        g.gate: (g.passed, g.total, g.unit, g.detail, g.count())
        for g in summary.gates
        if g.gate in gates
    } == {
        "ops finished without errors": (
            1,
            2,
            "phase",
            "1 with ops that raised",
            "1 of 2 phases",
        ),
        "at least 3 repeats": (0, 1, "cell", "1 with fewer repeats", "0 of 1 cell"),
        "records finished ok": (2, 2, "record", "", "2 of 2 records"),
    }


def test_gate_count_separates_thousands() -> None:
    """A gate with four-digit phase counts prints a comma in each count."""
    gate = GateRow(
        tier="execution",
        gate="ops finished without errors",
        state="warn",
        passed=1234,
        total=2345,
        unit="phase",
        detail="1,111 with ops that raised",
    )
    assert gate.count() == "1,234 of 2,345 phases"


def test_expected_errnos_name_default_phases() -> None:
    """Each key of `EXPECTED_ERRNOS` names a registered scenario and a phase that
    the scenario runs with its defaults."""
    for scenario, phase in EXPECTED_ERRNOS:
        assert scenario in REGISTRY
        bench = load_scenario(scenario)()
        assert phase in [p.name for p in bench.phases(bench.Params.model_construct())]


MS = 10**6


@pytest.mark.parametrize(
    ("metric", "ops", "nbytes", "p50_ns", "max_ns", "reason"),
    [
        ("ops_per_s", 0, 0, None, None, "the phase did no ops"),
        ("throughput_bps", 0, 10**6, None, None, "the phase did no ops"),
        ("throughput_bps", 5, 0, 20 * MS, 30 * MS, "the phase moved no bytes"),
        ("ops_per_s", 5, 0, 20 * MS, 30 * MS, None),
        ("ops_per_s", 5, 10**6, None, None, "not recorded"),
        (
            "throughput_bps",
            5,
            10**6,
            101 * MS,
            300 * MS,
            "the median op takes longer than an interval",
        ),
        (
            "ops_per_s",
            1,
            10**6,
            None,
            201 * MS,
            "the median op takes longer than an interval",
        ),
        ("throughput_bps", 5, 10**6, 100 * MS, 300 * MS, None),
    ],
    ids=[
        "no_ops",
        "bytes_without_ops",
        "no_bytes",
        "ops_rate_without_bytes",
        "no_latency",
        "slow_median",
        "one_slow_op",
        "median_of_one_interval",
    ],
)
def test_unranked_reason(
    metric: Literal["throughput_bps", "ops_per_s"],
    ops: int,
    nbytes: int,
    p50_ns: int | None,
    max_ns: int | None,
    reason: str | None,
) -> None:
    """The summary ranks no 100 ms intervals of a phase that did no ops, that moved
    no bytes for a throughput, that has no op latency, or whose median op takes
    longer than an interval. The median of one op is its max, and a median of
    exactly one interval still ranks."""
    assert unranked_reason(metric, ops, nbytes, p50_ns, max_ns, 100 * MS) == reason


def node_facts(cpus: int, nodes: int = 1) -> list[NodeFacts]:
    return [
        NodeFacts(
            node=n,
            kernel=None,
            cpu_model=None,
            cpus=cpus,
            mem_total_bytes=None,
            nic_speeds_mbps={},
            mounts=[],
        )
        for n in range(nodes)
    ]


def counters(node: int, **fields: Any) -> NodeCounters:
    blank = {"cpu_busy_pct": None, "net": None, "mem_used_bytes": None}
    return NodeCounters(node=node, **(blank | fields))


NO_QUOTA_MAX = {"quota_us": None, "period_us": 100_000}


def agent_doc(ops: list[int], cpu_max: dict[str, Any] | None = None) -> dict[str, Any]:
    """A steady raw doc whose agents ran `ops` steps and 30 s of CPU each, with
    2 ms of `lstat_pass` per step, on 112 allowed CPUs, in the cgroup
    `/job/task` whose one ancestor has no quota."""
    cpu = {"busy_pct": 9.4, "cpus": 112, "allowed_cpus": 112, "cpu_max": cpu_max}
    return {
        "agent_ops": ops,
        "agent_cpu": [
            {"user_us": 20_000_000, "system_us": 10_000_000, "voluntary_switches": 0}
        ]
        * len(ops),
        "step_part_ns": {"lstat_pass": {"n": sum(ops), "ns": sum(ops) * 2 * MS}},
        "cpu": cpu | {"cpu_max_ancestors": [NO_QUOTA_MAX], "cgroup": "0::/job/task"},
    }


def agent_run(
    nodes: list[int],
    ops: list[int],
    iterations: int = 30000,
    pressure_us: int | None = 6_000_000,
) -> tuple[RunRecord, dict[str, dict[str, list[Any]]]]:
    """A steady phase of 60 s after a 5 s startup, one rank per entry of `nodes`
    running `len(ops)` agents, each rank with the raw doc `agent_doc(ops)`, and
    node 0 at 9.4 % busy with `pressure_us` of CPU pressure over a 60 s
    interval."""
    startup = make_phase([(n, 5 * SECOND, 0, 1) for n in nodes], name="startup")
    steady = make_phase(
        [(n, 60 * SECOND, 0, sum(ops)) for n in nodes], name="steady"
    ).model_copy(
        update={
            "node_counters": [
                counters(
                    0,
                    cpu_busy_pct=9.4,
                    cpu_some_us=pressure_us,
                    interval_ns=60 * SECOND,
                )
            ]
        }
    )
    record = make_record(
        startup,
        steady,
        scenario="agent.session",
        params={"agents_per_rank": len(ops), "iterations": iterations},
    ).model_copy(update={"node_facts": node_facts(112, len(set(nodes)))})
    return record, {record.run_id: {"steady": [agent_doc(ops) for _ in nodes]}}


def steady_cell(
    record: RunRecord, raws: dict[str, dict[str, list[Any]]] | None
) -> dict[str, Any]:
    (cell,) = [
        c for c in build_summary([record], raws=raws).cells if c.phase == "steady"
    ]
    return cell.model_dump(mode="json")


@pytest.mark.parametrize(
    ("nodes", "ops", "iterations", "pressure_us", "expected"),
    [
        pytest.param(
            [0],
            [2700] * 8,
            30000,
            6_000_000,
            {
                "agents_per_node": 8,
                "agent_cpu_cores": 4.0,
                "agent_cpu_pct": 3.571,
                "agent_cpu_ms_per_step": 11.111,
                "node_cpu_busy_pct": 9.4,
                "cpu_pressure_pct": 10.0,
                "step_part_ms": {"lstat_pass": 2.0},
                "slowest_agent_ratio": 1.0,
                "cap_hit_repeats": 0,
                "effective_cpus": None,
                "caveats": ["effective_cpus not readable"],
            },
            id="A3-A4-A-ms-A-psi",
        ),
        pytest.param(
            [0],
            [16] * 15 + [8],
            30000,
            6_000_000,
            {"agents_per_node": 16, "slowest_agent_ratio": 0.5},
            id="A1",
        ),
        pytest.param(
            [0, 0],
            [100, 200],
            30000,
            6_000_000,
            {"agents_per_node": 4, "caveats": ["effective_cpus not readable"]},
            id="A1-two-ranks-on-one-node",
        ),
        pytest.param(
            [0],
            [2700, 100],
            2700,
            None,
            {"cap_hit_repeats": 1, "cpu_pressure_pct": None},
            id="AV9-cap-no-psi",
        ),
    ],
)
def test_agent_cells_from_side_files(
    nodes: list[int],
    ops: list[int],
    iterations: int,
    pressure_us: int | None,
    expected: dict[str, Any],
) -> None:
    """Eight agents using 30 CPU seconds each over 60 s use 4.0 cores, or
    3.571 percent of the node's 112 CPUs after rounding to three places."""
    record, raws = agent_run(nodes, ops, iterations, pressure_us)
    cell = steady_cell(record, raws)

    def median(value: Any) -> Any:
        if isinstance(value, dict) and "median" in value:
            return round(value["median"], 3)
        if isinstance(value, dict):
            return {k: median(v) for k, v in value.items()}
        return value

    assert {k: median(cell[k]) for k in expected} == expected


def rpcs(
    node: int, op_class: OpClass | None, ops: int | None, interval_ns: int | None
) -> ClientCounters:
    return ClientCounters(
        node=node, op_class=op_class, rpc_ops=ops, interval_ns=interval_ns
    )


NFS_SWITCHES = [[55_700, 55_700], [57_000, 57_000]]


@pytest.mark.parametrize(
    ("steps", "switches", "client", "expected"),
    [
        pytest.param(
            1000,
            NFS_SWITCHES,
            [
                rpcs(0, "data", 20_000, 60 * SECOND),
                rpcs(0, "metadata", 100_000, 60 * SECOND),
                rpcs(1, "data", 30_000, 40 * SECOND),
                rpcs(1, "metadata", 90_000, 40 * SECOND),
            ],
            (56.35, 2500.0),
            id="nfs-two-nodes",
        ),
        pytest.param(
            1000,
            NFS_SWITCHES,
            [rpcs(0, "metadata", 120_000, 60_290_000_000)],
            (56.35, 1990.38),
            id="client-interval-not-wall",
        ),
        pytest.param(
            1000,
            [None, None],
            [rpcs(0, "metadata", 120_000, None), rpcs(1, "metadata", 60_000, None)],
            (None, 2000.0),
            id="older-build-node-interval",
        ),
        pytest.param(
            1000,
            NFS_SWITCHES,
            [rpcs(0, None, None, 60 * SECOND), rpcs(1, None, None, 60 * SECOND)],
            (56.35, None),
            id="lustre",
        ),
        pytest.param(1000, NFS_SWITCHES, [], (56.35, None), id="local"),
        pytest.param(0, NFS_SWITCHES, [], (None, None), id="no-steps"),
    ],
)
def test_agent_counters_per_step(
    steps: int,
    switches: list[list[int] | None],
    client: list[ClientCounters],
    expected: tuple[float | None, float | None],
) -> None:
    """Each rank's two agents ran `steps` steps each, and `switches[rank]` gives
    each agent's voluntary switches, or None for a doc without `agent_cpu`, as
    builds before it wrote. The steady phase lasts 60 s, and only node 0 has
    `node_counters`, which span 60 s."""
    record, raws = agent_run([0, 1], [steps, steps])
    for doc, counts in zip(raws[record.run_id]["steady"], switches, strict=True):
        if counts is None:
            del doc["agent_cpu"]
            continue
        doc["agent_cpu"] = [
            a | {"voluntary_switches": n}
            for a, n in zip(doc["agent_cpu"], counts, strict=True)
        ]
    startup, steady = record.phases
    steady = steady.model_copy(update={"client": client})
    cell = steady_cell(record.model_copy(update={"phases": [startup, steady]}), raws)

    def median(key: str) -> float | None:
        value = cell[key]
        return None if value is None else round(value["median"], 2)

    assert (median("switches_per_step"), median("client_rpcs_per_s")) == expected


CHILD_CPU = {"child_user_us": 2_000_000, "child_system_us": 1_000_000}
NO_CHILD_CPU = "agent CPU leaves out child processes (raw doc before child CPU)"
UNREAD = "effective_cpus not readable"


@pytest.mark.parametrize(
    ("params", "child", "expected"),
    [
        pytest.param({}, CHILD_CPU, (4.4, 3.929, 12.222, [UNREAD]), id="children"),
        pytest.param(
            {"git_status": True}, CHILD_CPU, (4.4, 3.929, 12.222, [UNREAD]), id="git"
        ),
        pytest.param(
            {"git_status": True},
            {},
            (4.0, 3.571, 11.111, [NO_CHILD_CPU, UNREAD]),
            id="git-old-doc",
        ),
        pytest.param(
            {"commit": True},
            {},
            (4.0, 3.571, 11.111, [NO_CHILD_CPU, UNREAD]),
            id="commit",
        ),
        pytest.param({}, {}, (4.0, 3.571, 11.111, [UNREAD]), id="old-doc"),
    ],
)
def test_agent_cpu_counts_children(
    params: dict[str, Any],
    child: dict[str, int],
    expected: tuple[float, float, float, list[str]],
) -> None:
    """Each of 8 agents on one node of 112 CPUs ran 2700 steps with 30 s of its
    own CPU and `child` of its children's over the 60 s steady phase. A doc
    without child keys is one written before agents counted their children.
    The agents use 4.0 cores, or 4.4 with 3 s of child CPU each, so their
    shares of 112 CPUs round to 3.571 and 3.929 percent."""
    record, raws = agent_run([0], [2700] * 8)
    record = record.model_copy(update={"params": record.params | params})
    for doc in raws[record.run_id]["steady"]:
        doc["agent_cpu"] = [a | child for a in doc["agent_cpu"]]
    cell = steady_cell(record, raws)

    found = [
        round(cell[k]["median"], 3)
        for k in ("agent_cpu_cores", "agent_cpu_pct", "agent_cpu_ms_per_step")
    ]
    assert (*found, cell["caveats"]) == expected


QUOTA_64 = {"quota_us": 6_400_000, "period_us": 100_000}
NO_QUOTA = {"quota_us": None, "period_us": 100_000}


@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ([QUOTA_64], (64.0, 64.0, 112.0)),
        ([NO_QUOTA], (112.0, None, 112.0)),
        (
            [QUOTA_64, {"quota_us": 3_200_000, "period_us": 100_000}],
            (32.0, 32.0, 112.0),
        ),
        ([NO_QUOTA, QUOTA_64], (64.0, 64.0, 112.0)),
    ],
    ids=["A2-quota", "A27-max", "least-quota-of-ranks", "one-rank-without-quota"],
)
def test_effective_cpus(
    limits: list[dict[str, Any]], expected: tuple[float, float | None, float]
) -> None:
    """The 112 allowed CPUs give 112 effective CPUs without a quota, or the
    least quota across ranks when it caps the 112 CPUs at 64 or 32."""
    record, raws = agent_run(list(range(len(limits))), [2700] * 8)
    raws[record.run_id]["steady"] = [agent_doc([2700] * 8, q) for q in limits]
    cell = steady_cell(record, raws)
    found = [
        None if cell[k] is None else cell[k]["median"]
        for k in ("effective_cpus", "quota_cpus", "allowed_cpus")
    ]
    assert tuple(found) == expected


def test_effective_cpus_example_is_the_docs_example() -> None:
    """docs/summary.md gives the effective CPUs of a rank with 112 allowed CPUs
    under a 64-CPU quota and with no quota."""
    ops = [2700] * 8
    record, raws = agent_run([0], ops)
    for quota, expected in ((QUOTA_64, 64.0), (NO_QUOTA, 112.0)):
        raws[record.run_id]["steady"] = [agent_doc(ops, quota)]
        cell = steady_cell(record, raws)
        assert cell["allowed_cpus"]["median"] == 112.0
        assert cell["effective_cpus"]["median"] == expected
    doc = (Path(__file__).parents[2] / "docs" / "summary.md").read_text()
    assert (
        "So `allowed_cpus` 112 with a `cpu.max` of `6400000 100000` gives 64, "
        "and `max` gives 112."
    ) in doc


def poll_doc(
    polls: int, timeouts: int, upper: dict[int, int], **extra: Any
) -> dict[str, Any]:
    """A reader's visibility doc with `upper` as its `delay_upper` counts and its
    `try`, and every lower bound 5 ns."""

    def hist(counts: dict[int, int]) -> dict[str, Any]:
        return {
            "scheme": "log2-linear-32",
            "counts": {str(b): n for b, n in counts.items()},
        }

    seen = sum(upper.values())
    return {
        "polls": polls,
        "first_try_stale": 0,
        "stale_tries": 0,
        "timeouts": timeouts,
        "delay_upper": hist(upper),
        "delay_lower": hist({5: seen}),
        "width": hist(upper),
        "try": hist(upper),
        "witness": {},
        **extra,
    }


def board_run(
    scenario: str,
    phase: str,
    nodes: list[int],
    minute: int = 0,
    node_counters: list[NodeCounters] | None = None,
) -> RunRecord:
    """A `scenario` record whose phase `phase` ran one rank per entry of
    `nodes`."""
    measured = make_phase([(n, SECOND, 0, 1) for n in nodes], name=phase)
    return make_record(
        measured.model_copy(update={"node_counters": node_counters}),
        scenario=scenario,
        started_at=T0 + timedelta(minutes=minute),
    )


def poll_cell(
    record: RunRecord, raws: dict[str, dict[str, list[Any]]] | None
) -> dict[str, Any]:
    (cell,) = [
        c for c in build_summary([record], raws=raws).cells if c.direction == "all"
    ]
    return cell.model_dump(mode="json")


@pytest.mark.parametrize(
    ("ranks", "missing", "caveat"),
    [
        pytest.param(8, (2,), "missing raw rank 2", id="single"),
        pytest.param(8, (1, 2), "missing raw ranks 1, 2", id="pair"),
        pytest.param(8, (5, 6, 7), "missing raw ranks 5–7", id="triple"),
        pytest.param(
            16,
            (1, 3, 4, 5, 7, 8, 10, 11, 12, 13),
            "missing raw ranks 1, 3–5, 7, 8, 10–13",
            id="mixed",
        ),
        pytest.param(1024, range(2, 1024), "missing raw ranks 2–1023", id="long-run"),
        pytest.param(
            1024,
            range(1, 1024, 2),
            "missing raw ranks 1, 3, 5, 7, 9, 11, 13, 15, and 504 more",
            id="scattered",
        ),
        pytest.param(
            20,
            (1, 3, 5, 7, 9, 11, 13, 15, 17, 18, 19),
            "missing raw ranks 1, 3, 5, 7, 9, 11, 13, 15, and 3 more",
            id="omitted-run",
        ),
        pytest.param(
            2012,
            (*range(1, 16, 2), *range(17, 2009)),
            "missing raw ranks 1, 3, 5, 7, 9, 11, 13, 15, and 1,992 more",
            id="omitted-thousands",
        ),
    ],
)
def test_missing_raw_rank_caveats_compact_ranges(
    ranks: int, missing: tuple[int, ...] | range, caveat: str
) -> None:
    record = board_run(
        "swarm.board", "visibility", [rank // 4 for rank in range(ranks)]
    )
    doc = poll_doc(100, 0, {10: 100})
    docs = [None] + [None if rank in missing else doc for rank in range(1, ranks)]
    cell = poll_cell(record, {record.run_id: {"visibility": docs}})
    assert cell["caveats"] == [caveat]


@pytest.mark.parametrize(
    ("docs", "expected"),
    [
        pytest.param(
            [
                None,
                poll_doc(100, 0, {10: 99, 11: 1}),
                poll_doc(100, 4, {12: 79, 13: 1, 14: 16}),
            ],
            {
                "polls": 200,
                "timeouts": 4,
                "delay_p50_ns": 11,
                "delay_p90_ns": 13,
                "delay_p99_ns": None,
                "delay_max_ns": None,
                "delay_censored": ["p99", "max"],
                "try_p50_ns": 10,
                "try_p99_ns": 14,
                "try_max_ns": 14,
                "delay_lower_max_ns": 5,
            },
            id="A15-censor",
        ),
        pytest.param(
            [
                None,
                poll_doc(36, 0, {20: 18, 30: 18}),
                poll_doc(36, 0, {20: 18, 30: 18}),
            ],
            {
                "polls": 72,
                "delay_p50_ns": 20,
                "delay_p90_ns": 30,
                "delay_p99_ns": None,
                "delay_max_ns": 30,
                "delay_censored": [],
            },
            id="D5-floor",
        ),
        pytest.param(
            [
                None,
                poll_doc(80, 0, {9: 80}, first_try_stale=80),
                poll_doc(80, 0, {9: 80}, first_try_stale=80),
            ],
            {"polls": 160, "first_try_stale": 160, "reader_nodes": 1, "estale": None},
            id="D4-one-reader-node",
        ),
        pytest.param(
            [None, poll_doc(2, 0, {9: 2}), poll_doc(3, 0, {9: 3})],
            {"polls": 5, "delay_p50_ns": 9},
            id="readers-pool",
        ),
    ],
)
def test_poll_cells_censor_and_floor(
    docs: list[dict[str, Any] | None], expected: dict[str, Any]
) -> None:
    record = board_run("swarm.board", "visibility", [0, 1, 1])
    cell = poll_cell(record, {record.run_id: {"visibility": docs}})
    assert {k: cell[k] for k in expected} == expected


MESSAGING_KEYS = (
    "gate_opens",
    "lost_wakeups",
    "mtime_equal_timeouts",
    "gone_by_estale",
    "unprimed",
    "missed_by_p50_ns",
    "missed_by_p99_ns",
    "missed_by_max_ns",
    "cadence_wait_p50_ns",
    "cadence_wait_p99_ns",
    "cadence_wait_max_ns",
)


def messaging_doc(missed: int, wait: int, count: int) -> dict[str, Any]:
    """A coord.visibility reader's doc of one seen poll, its `missed_by` in
    bucket `missed` and its `cadence_wait` in bucket `wait`, each count key at
    `count`."""
    return poll_doc(
        1,
        0,
        {9: 1},
        missed_by={"scheme": "log2-linear-32", "counts": {str(missed): 1}},
        cadence_wait={"scheme": "log2-linear-32", "counts": {str(wait): 1}},
        gate_opens=count,
        lost_wakeups=count,
        mtime_equal_timeouts=count,
        gone_by_estale=count,
        unprimed=count,
    )


@pytest.mark.parametrize(
    ("second", "expected"),
    [
        pytest.param(
            messaging_doc(0, 700, 2),
            # Bucket 827 tops out at 1_006_632_959 ns and bucket 700 at 63_963_135;
            # two seen polls give a p50 and a max but no p99.
            [3, 3, 3, 3, 3, 0, None, 1_006_632_959, 63_963_135, None, 63_963_135],
            id="pooled",
        ),
        pytest.param(poll_doc(1, 0, {9: 1}), [None] * 11, id="doc-without-keys"),
    ],
)
def test_poll_fields_pool_messaging_keys(
    second: dict[str, Any], expected: list[int | None]
) -> None:
    record = board_run("coord.visibility", "visibility", [0, 1, 1])
    docs = [None, messaging_doc(827, 700, 1), second]
    cell = poll_cell(record, {record.run_id: {"visibility": docs}})
    assert [cell[k] for k in MESSAGING_KEYS] == expected


NFS_OPTIONS = {"acregmin": "3", "acdirmin": "30", "lookupcache": "all", "vers": "4.1"}
TOP_876 = 3_019_898_879
TOP_877 = 3_087_007_743
TOP_878 = 3_154_116_607


def board_cell(
    docs: list[dict[str, Any] | None], options: list[dict[str, str] | None]
) -> dict[str, Any]:
    """The `swarm.board` visibility cell of one record per entry of `docs`, each
    entry its one reader's doc, and each entry of `options` its nodes'
    `effective_options`."""
    records = []
    raws: dict[str, dict[str, list[Any]]] = {}
    for minute, (doc, opts) in enumerate(zip(docs, options, strict=True)):
        r = board_run("swarm.board", "visibility", [0, 1], minute)
        mount = NodeMount(source="server:/export", options={}, effective_options=opts)
        facts = [f.model_copy(update={"mounts": [mount]}) for f in r.node_facts or []]
        records.append(r.model_copy(update={"node_facts": facts}))
        raws[r.run_id] = {"visibility": [None, doc]}
    summary = build_summary(records, raws=raws)
    (cell,) = [c for c in summary.cells if c.direction == "all"]
    return cell.model_dump(mode="json")


THREE_REPEATS: list[dict[str, Any] | None] = [
    poll_doc(120, 0, {876: 120}),
    poll_doc(120, 0, {876: 118, 877: 2}),
    poll_doc(120, 0, {876: 80, 878: 40}),
]


def test_poll_cells_per_repeat() -> None:
    """Each repeat ranks its own polls: the p99, rank 119 of 120, falls in bucket
    876, 877, and 878 of the three repeats, and the pooled CDF steps at those
    tops, 320 of 360 polls being the first count at or above the grid line
    0.886875 of 360."""
    cell = board_cell(THREE_REPEATS, [NFS_OPTIONS] * 3)
    keys = ("delay_repeat_p50_ns", "delay_repeat_p99_ns", "delay_repeat_max_ns")
    assert {k: cell[k] for k in (*keys, "delay_repeat_censored", "delay_cdf")} == {
        "delay_repeat_p50_ns": {"median": TOP_876, "min": TOP_876, "max": TOP_876},
        "delay_repeat_p99_ns": {"median": TOP_877, "min": TOP_876, "max": TOP_878},
        "delay_repeat_max_ns": {"median": TOP_877, "min": TOP_876, "max": TOP_878},
        "delay_repeat_censored": [],
        "delay_cdf": [[TOP_876, 318], [TOP_877, 320], [TOP_878, 360]],
    }
    assert cell["attr_timers"] == {
        "acdirmin": "30",
        "acregmin": "3",
        "lookupcache": "all",
    }


def test_poll_cells_per_repeat_censor() -> None:
    """A fourth repeat of 100 polls with 2 timeouts censors its p99 and max,
    ranks 99 and 100, and adds only its p50 to the aggregates."""
    docs = [*THREE_REPEATS, poll_doc(100, 2, {876: 98})]
    cell = board_cell(docs, [NFS_OPTIONS] * 4)
    assert (
        cell["delay_repeat_censored"],
        cell["delay_repeat_p50_ns"]["median"],
        cell["delay_repeat_p99_ns"],
        cell["delay_repeat_max_ns"],
    ) == (
        ["p99", "max"],
        TOP_876,
        {"median": TOP_877, "min": TOP_876, "max": TOP_878},
        {"median": TOP_877, "min": TOP_876, "max": TOP_878},
    )


@pytest.mark.parametrize(
    "options",
    [
        [NFS_OPTIONS, NFS_OPTIONS | {"acregmin": "0"}, NFS_OPTIONS],
        [NFS_OPTIONS, None, NFS_OPTIONS],
    ],
    ids=["records-differ", "not-recorded"],
)
def test_attr_timers_null_cases(options: list[dict[str, str] | None]) -> None:
    """Timer options that differ between records, or one record without them,
    give no timers and no caveat."""
    cell = board_cell(THREE_REPEATS, options)
    assert (cell["attr_timers"], cell["caveats"]) == (None, [])


def test_poll_cells_per_repeat_missing_reader() -> None:
    """A repeat that misses its reader's doc gives none of the per-repeat fields."""
    cell = board_cell([*THREE_REPEATS[:2], None], [NFS_OPTIONS] * 3)
    keys = ("delay_repeat_p50_ns", "delay_repeat_censored", "delay_cdf", "attr_timers")
    assert [cell[k] for k in keys] == [None] * 4


@pytest.mark.parametrize(
    ("delegreturns", "expected"),
    [
        ((0, 240), {"0": 0.0, "1": 240.0}),
        ((0, 0), {"0": 0.0, "1": 0.0}),
        ((None, None), None),
    ],
    ids=["D12-seen", "A19-none-counted", "D13-not-nfs"],
)
def test_delegreturns_cells(
    delegreturns: tuple[int | None, int | None], expected: dict[str, float] | None
) -> None:
    record = board_run(
        "coord.visibility",
        "visibility",
        [0, 1],
        node_counters=[counters(n, delegreturns=d) for n, d in enumerate(delegreturns)],
    )
    cell = poll_cell(record, {record.run_id: {"visibility": [None, None]}})
    found = cell["delegreturns"]
    assert (found and {n: a["median"] for n, a in found.items()}) == expected


def test_witness_cell() -> None:
    first = {"kind": "missing", "text": "reader r1 board b0 read 7: a missing file"}
    later = {"kind": "torn", "text": "reader r2 board b0 read 5: a torn read"}
    record = board_run("swarm.board", "race", [0, 1, 1])
    docs = [
        None,
        {"polls": 0, "witness": {"atomic_replace": first}},
        {"polls": 0, "witness": {"atomic_replace": later, "older": later}},
    ]
    cell = poll_cell(record, {record.run_id: {"race": docs}})
    assert cell["witnesses"] == {"atomic_replace": first, "older": later}


@pytest.mark.parametrize(
    ("scenario", "phase", "fields", "read", "caveats"),
    [
        (
            "swarm.board",
            "visibility",
            ("polls", "delay_p50_ns", "delay_censored", "reader_nodes"),
            True,
            ["no raw side file"],
        ),
        ("swarm.board", "visibility", ("polls", "delay_censored"), False, []),
        (
            "agent.session",
            "steady",
            ("slowest_agent_ratio", "cap_hit_repeats", "step_part_ms"),
            True,
            ["no raw side file"],
        ),
    ],
    ids=["board-read-without-file", "board-not-read", "agent-read-without-file"],
)
def test_missing_side_file(
    scenario: str, phase: str, fields: tuple[str, ...], read: bool, caveats: list[str]
) -> None:
    """A phase read without a raw file, or not read, gives null fields, never 0."""
    record = board_run(scenario, phase, [0, 1])
    raws = {record.run_id: {phase: [None, None]}} if read else None
    cell = poll_cell(record, raws)
    assert ([cell[k] for k in fields], cell["caveats"]) == (
        [None] * len(fields),
        caveats,
    )


def counted(faults: dict[str, int], files: int, dirs: int) -> dict[str, Any]:
    """A raw cleanup doc of a run with `cleanup_errors=count` whose agents counted
    `faults` and left `files` files and `dirs` directories."""
    first = None if files + dirs == 0 else "/mnt/fixture/w/rank0/a00000"
    return {
        "agent_ops": [1],
        "cleanup_faults": {"estale": 0, "faults": faults},
        "cleanup_left": {"files": files, "dirs": dirs, "first": first},
    }


@pytest.mark.parametrize(
    ("phase", "docs", "expected"),
    [
        pytest.param(
            "cleanup",
            [
                counted({"rmdir ENOTEMPTY": 1, "unlink EBUSY": 1}, 1, 1),
                counted({"rmdir ENOTEMPTY": 1}, 0, 1),
            ],
            [
                "cleanup errors counted: rmdir ENOTEMPTY 2, unlink EBUSY 1",
                "left after cleanup: 1 file, 2 directories",
            ],
            id="errors-and-left",
        ),
        pytest.param(
            "cleanup",
            [counted({}, 2, 3), None],
            ["left after cleanup: 2 files, 3 directories"],
            id="left-only",
        ),
        pytest.param(
            "cleanup-1",
            [counted({"rmdir EACCES": 1}, 0, 1), counted({}, 0, 0)],
            [
                "cleanup errors counted: rmdir EACCES 1",
                "left after cleanup: 0 files, 1 directory",
            ],
            id="episode",
        ),
        pytest.param("cleanup", [counted({}, 0, 0), counted({}, 0, 0)], [], id="clean"),
        pytest.param(
            "cleanup", [{"agent_ops": [1]}, {"agent_ops": [1]}], [], id="fail-mode"
        ),
        pytest.param("cleanup", [None, None], [], id="no-file"),
    ],
)
def test_cleanup_caveats(
    tmp_path: Path,
    phase: str,
    docs: list[dict[str, Any] | None],
    expected: list[str],
) -> None:
    """Two ranks on one node ran an `agent.session` cleanup that wrote `docs`, None
    for a rank without a raw file. `prism report` sums them into the cleanup
    row's caveats, and never gives a cleanup phase the caveats of a raw phase,
    such as `no raw side file`."""
    record = make_record(
        make_phase([(0, SECOND, 0, 1)] * 2, name="startup"),
        make_phase([(0, SECOND, 0, 1)] * 2, name=phase),
        scenario="agent.session",
        params={"cleanup": True, "cleanup_errors": "count"},
    )
    raw = tmp_path / "records" / f"{record.run_id}-agent"
    raw.mkdir(parents=True)
    side = []
    for rank, doc in enumerate(docs):
        if doc is not None:
            body = json.dumps(doc).encode()
            (raw / f"r{rank}-{phase}.json").write_bytes(body)
            path = f"{raw.name}/r{rank}-{phase}.json"
            side.append(
                SideFile(path=path, kind="raw", sha256=hashlib.sha256(body).hexdigest())
            )
    record = record.model_copy(update={"side_files": side})
    (raw.parent / f"{record.run_id}.json").write_text(record.model_dump_json())
    out = tmp_path / "out"
    assert main(["report", str(raw.parent), "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    (row,) = [p for p in summary["phases"] if p["phase"] == phase]
    (cell,) = [c for c in summary["cells"] if c["phase"] == phase]
    assert (row["caveats"], cell["caveats"]) == (expected, expected)


def steady_records(root: Path, *repeats: list[int | None]) -> Path:
    """Write under `root` one `agent.session` record per entry of `repeats`, the
    `i`th starting `i` minutes after `T0`, whose two ranks on one node ran a 10 s
    steady phase of 2 agents each, each rank with a raw steady file whose
    `coordinator.gather_tail_ns` is its entry of the record's tails, or without
    `coordinator` for None, and return the records dir."""
    records = root / "records"
    for i, tails in enumerate(repeats):
        record = make_record(
            make_phase([(0, 10 * SECOND, 0, 2)] * 2, name="steady"),
            scenario="agent.session",
            params={"agents_per_rank": 2, "iterations": 30000},
            started_at=T0 + timedelta(minutes=i),
        )
        raw = records / f"{record.run_id}-agent"
        raw.mkdir(parents=True)
        side = []
        for rank, tail in enumerate(tails):
            doc: dict[str, Any] = {"agent_ops": [1, 1]}
            if tail is not None:
                doc["coordinator"] = {"release_send_ns": 0, "gather_tail_ns": tail}
            body = json.dumps(doc).encode()
            (raw / f"r{rank}-steady.json").write_bytes(body)
            path = f"{raw.name}/r{rank}-steady.json"
            sha = hashlib.sha256(body).hexdigest()
            side.append(SideFile(path=path, kind="raw", sha256=sha))
        record = record.model_copy(update={"side_files": side})
        (records / f"{record.run_id}.json").write_text(record.model_dump_json())
    return records


TAIL_CAVEAT = (
    "harness ceiling: gathering agent reports took 100 ms, over 1% of the 10.0 s "
    "steady window"
)


@pytest.mark.parametrize(
    ("tails", "expected"),
    [
        pytest.param([10 * MS, 100 * MS + 1], [TAIL_CAVEAT], id="slowest-rank"),
        pytest.param([100 * MS, 100 * MS], [], id="exactly-1-percent"),
        pytest.param([None, None], [], id="no-coordinator"),
    ],
)
def test_harness_ceiling_caveat(
    tmp_path: Path, tails: list[int | None], expected: list[str]
) -> None:
    """A steady phase gets the `harness ceiling:` caveat when a rank's gather
    tail is over 1% of the wall, naming the largest tail, and none from raw
    files without `coordinator`, as from a build before the gather tail."""
    out = tmp_path / "out"
    assert (
        main(["report", str(steady_records(tmp_path, tails)), "--out", str(out)]) == 0
    )
    summary = json.loads((out / "summary.json").read_text())
    (row,) = summary["phases"]
    (cell,) = summary["cells"]
    found = [
        [c for c in caveats if c.startswith("harness ceiling")]
        for caveats in (row["caveats"], cell["caveats"])
    ]
    assert found == [expected, expected]


def test_harness_ceiling_finding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`prism report` prints the caveat in the steady row's timing cell, and the
    summary gains one `harness ceiling` finding that counts both caveated
    repeats and whose detail names the repeat with the larger gather tail,
    though it ran second."""
    records = steady_records(tmp_path, [120 * MS, 0], [0, 412 * MS])
    out = tmp_path / "out"
    assert main(["report", str(records), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    for tail in ("120 ms", "412 ms"):
        assert (
            f"; harness ceiling: gathering agent reports took {tail}, over 1% of the "
            "10.0 s steady window  ok\n"
        ) in text
    summary = json.loads((out / "summary.json").read_text())
    (finding,) = [f for f in summary["findings"] if f["kind"] == "harness ceiling"]
    assert (finding["severity"], finding["count"]) == ("warning", 2)
    assert finding["title"] == (
        "2 phases spent over 1% of the window gathering agent reports on "
        "ext4:/mnt/fixture"
    )
    assert finding["detail"] == (
        "agent.session ranks=2 steady repeat 1: gathering agent reports took 412 ms, "
        "over 1% of the 10.0 s steady window"
    )


def test_variant_runs_never_pool(tmp_path: Path) -> None:
    """D16: default and `actimeo=0` records at one path, reported as two runs, give
    two cells and two systems."""
    for minute, run in enumerate(("nfs", "nfs-actimeo0")):
        (tmp_path / run).mkdir()
        record = board_run("coord.visibility", "visibility", [0, 1], minute)
        (tmp_path / run / "r.json").write_text(record.model_dump_json())
    out = tmp_path / "out"
    argv = ["report", "--run", f"nfs={tmp_path / 'nfs'}"]
    argv += ["--run", f"nfs-actimeo0={tmp_path / 'nfs-actimeo0'}", "--out", str(out)]
    assert main(argv) == 0
    cells = json.loads((out / "summary.json").read_text())["cells"]
    assert sorted((c["target_label"], c["caveats"]) for c in cells) == [
        ("nfs", ["no raw side file"]),
        ("nfs-actimeo0", ["no raw side file"]),
    ]
