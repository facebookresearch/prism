# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The size charts on the graphs page of `workflow.copy_tree` and
`workflow.git_clone` cells at two or more tree sizes."""

from datetime import timedelta
from itertools import count
from pathlib import Path
from typing import Any

from support.catalog_fixtures import report
from support.records import T0, make_phase, make_record
from test_catalog import parts
from test_chart_rules import candidates

from prism_bench.record import RunRecord
from prism_bench.scenarios import load_scenario

MS = 10**6
FILE = 16 * 1024
FORK_PHASES = {"workflow.copy_tree": "copy", "workflow.git_clone": "clone"}
_hours = count()


def fork(
    scenario: str,
    files: int,
    ranks: list[tuple[int, int]],
    nodes: int = 1,
    **params: Any,
) -> RunRecord:
    """A `scenario` record of a tree of `files` 16 KiB files, whose rank i makes
    `ranks[i][1]` forks of `ranks[i][0]` ms each, the ranks spread evenly over
    `nodes` nodes, written by the scenario's current version, with every other
    param at its default and `events` rank 0's forks."""
    hour = next(_hours)
    start = T0 + timedelta(hours=hour)
    per = len(ranks) // nodes
    phase = make_phase(
        [(i // per, ms * MS * ops, 0, ops) for i, (ms, ops) in enumerate(ranks)],
        name=FORK_PHASES[scenario],
        started_at=start,
    )
    s = load_scenario(scenario)
    doc = s.Params.model_construct().model_dump(mode="json")
    doc |= {"num_files": files, "total_bytes": files * FILE, "events": ranks[0][1]}
    record = make_record(
        phase,
        scenario=scenario,
        params=doc | params,
        run_id=f"fork{hour}",
        started_at=start,
    )
    return record.model_copy(
        update={"workload": s.workload, "scenario_version": s.version}
    )


def copy(files: int, events: int, ms: int, slow_ms: int, **params: Any) -> RunRecord:
    """A copy of 8 ranks, 7 at `ms` per fork and one at `slow_ms`, so the p50
    is `ms` and the max `slow_ms`."""
    ranks = [(ms, events)] * 7 + [(slow_ms, events)]
    return fork("workflow.copy_tree", files, ranks, **params)


def copies(**params: Any) -> list[RunRecord]:
    """Copies of 1,000, 10,000, and 100,000 files, 80, 40, and 16 forks a
    repeat, too few for a p99."""
    return [
        copy(1000, 10, 400, 500, **params),
        copy(10_000, 5, 3900, 4100, **params),
        copy(100_000, 2, 38_000, 40_200, **params),
    ]


def clone(files: int, events: int, ms: int, slow_ms: int) -> RunRecord:
    """A clone of 64 ranks on 8 nodes, 63 at `events` forks of `ms` and one at
    3 of `slow_ms`, so the p99 is `ms` once the phase has 100 ops, and the max
    `slow_ms`."""
    ranks = [(ms, events)] * 63 + [(slow_ms, 3)]
    return fork("workflow.git_clone", files, ranks, nodes=8)


def charts(out: Path, benchmark: str) -> dict[str, dict[str, Any]]:
    """The lead and support specs of the first part of `benchmark`, by id."""
    (part, *_) = parts(out, benchmark)
    return {d["spec"]["id"]: d["spec"] for d in (part["lead"], *part["support"])}


def test_size_charts_draw_one_line_per_method(tmp_path: Path) -> None:
    """`total_bytes` and `events` move with `num_files`, so each method's three
    sizes make one line, held at nothing, and no chart runs along
    `total_bytes`."""
    out = report(tmp_path, a=[*copies(), *copies(method="hardlink")])
    found = charts(out, "workflow.copy_tree")
    for metric in ("latency_p50_ns", "latency_max_ns"):
        spec = found[f"workflow.copy_tree:copy:{metric}:num_files"]
        assert (spec["type"], spec["held"]) == ("line", [])
        assert spec["x"]["ticks"] == ["1,000", "10,000", "100,000"]
        assert spec["x"]["title"] == "files, log2"
        assert [(s["facet"], len(s["points"])) for s in spec["series"]] == [
            ("copy", 3),
            ("hardlink", 3),
        ]
    assert {c["x"]["param"] for c in candidates(out)} == {"num_files"}


def test_events_that_do_not_move_with_the_files_are_held(tmp_path: Path) -> None:
    """A second copy at 1,000 files runs 3 forks a rank, so `events` takes two
    values there and the chart holds it."""
    records = [*copies(), *copies(method="hardlink"), copy(1000, 3, 300, 350)]
    out = report(tmp_path, a=records)
    spec = charts(out, "workflow.copy_tree")[
        "workflow.copy_tree:copy:latency_max_ns:num_files"
    ]
    assert [h["param"] for h in spec["held"]] == ["events"]


def test_clone_card_draws_the_size_charts(tmp_path: Path) -> None:
    """Two sizes draw a slope between them."""
    records = [clone(1000, 10, 1000, 1500), clone(10_000, 5, 9000, 11_000)]
    found = charts(report(tmp_path, a=records), "workflow.git_clone")
    assert {
        found[f"workflow.git_clone:clone:{m}:num_files"]["type"]
        for m in ("latency_p50_ns", "latency_max_ns")
    } == {"slope"}


def test_two_scales_hold_only_the_file_count(tmp_path: Path) -> None:
    """Along the ranks, `num_files` is held, and `total_bytes` and `events`
    move with it, so the card has one picker."""
    big = [
        fork("workflow.copy_tree", files, [(ms, events)] * 64, nodes=8)
        for files, events, ms in (
            (1000, 10, 400),
            (10_000, 5, 3900),
            (100_000, 2, 38_000),
        )
    ]
    out = report(tmp_path, a=[*copies(), *big])
    (part, *_) = parts(out, "workflow.copy_tree")
    assert [h["param"] for h in part["held"]] == ["num_files"]
