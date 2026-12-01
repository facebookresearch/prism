# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Unknown evidence stays unknown: from one healthy fixture, blank one evidence item
at a time and check that no judge reads the gap as known, equal, passing, or
bounded, that the report exits 0, and that the gap names its reason."""

import contextlib
import csv
import hashlib
import io
import json
import os
import re
import shutil
from datetime import timedelta
from html import escape
from itertools import takewhile
from pathlib import Path
from typing import Any, Literal

import pytest
import yaml
from support.catalog_fixtures import replicate, view_of
from support.explorer_runs import built_runs
from support.policy import UNMOVED, proved, stable_readings
from support.records import T0, make_phase, make_record, rewrite_raw
from test_agent import PARAMS, run_phase, set_up
from test_dashboard_compare import arms
from test_overview import facts_arm, row, shaded
from test_run_page import job_of
from test_summary import (
    NO_QUOTA,
    QUOTA_64,
    agent_doc,
    agent_run,
    interval_read,
    steady_cell,
)
from test_summary_scaling import AGENTS, CPU_64, agent_records, policy

from prism_bench.cli import main
from prism_bench.dashboard import graphs_page
from prism_bench.dashboard.explorer import ExplorerRun, build_explorer
from prism_bench.dashboard.page import render_evidence
from prism_bench.dashboard.run_page import run_view
from prism_bench.errors import ErrorKind
from prism_bench.evidence import (
    Unknown,
    client_facts_gap,
    effective_cpus,
    hidden_bound,
    hidden_bounds,
    known_allocation,
)
from prism_bench.plan import QualificationPlan, expand
from prism_bench.plan.evaluate import confounds, phase_caveats
from prism_bench.record import ErrorInfo, ModuleIdentity, NodeFacts, RunRecord, SideFile
from prism_bench.scenarios import agent, cpu
from prism_bench.storage import clientstats
from prism_bench.summary import (
    Aggregate,
    ScalingRepeat,
    build_summary,
    judge_scaling,
    scaling_answer,
    scaling_confounds,
)

SECOND = 10**9
HINT = (
    "; to decide it, run where every cgroup limit is visible, on bare metal or in "
    "a container that shares the host's cgroup namespace, or configure a "
    "cpu_policy collector and give its site profile to prism report as --site "
    "(docs/remote.md#cpu-policy)"
)
"""What a comparison or finding of an unknown CPU allocation says after it."""
SWEEP_HINT = (
    "; to decide it, configure a cpu_policy collector whose readings reach "
    "each rank's namespace root or own cgroup and state since when their "
    "limits held, and give its site profile to prism report as --site "
    "(docs/remote.md#cpu-policy)"
)
"""What a sweep stopped at an unproved CPU allocation says after it."""
LAYOUT_HINT = (
    "; no cpu_policy collector reads a cgroup v1 quota or a host without "
    "cgroups, so to decide it, run where the CPU limits are cgroup v2 limits "
    "and configure a cpu_policy collector (docs/remote.md#cpu-policy)"
)
"""What it says in place of `SWEEP_HINT` on a layout that no collector
reads."""


def run_report(argv: list[str], out: Path) -> None:
    """Run `prism report <argv> --out <out>`, check that it exits 0, and keep the
    text it prints as `<out>/stdout.txt`, for `_outputs`."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        assert main([*argv, "--out", str(out)]) == 0
    (out / "stdout.txt").write_text(text.getvalue())


def node(n: int, kernel: str | None = "6.8", cpus: int | None = 96) -> NodeFacts:
    return NodeFacts(
        node=n,
        kernel=kernel,
        cpu_model="EPYC",
        cpus=cpus,
        mem_total_bytes=None,
        nic_speeds_mbps={},
        mounts=[],
    )


FULL = [node(0), node(1)]
FACTS = {
    "missing": None,
    "empty": [],
    "null-field": [node(0, kernel=None), node(1)],
    "short": [node(0)],
    "duplicate": [node(0), node(0)],
}


def system(fs: str, rate: int, minute: int) -> list[RunRecord]:
    """Three 2-rank 2-node `metadata.create` repeats at `rate` ops per rank."""
    out = []
    for i in range(3):
        start = T0 + timedelta(minutes=minute + i)
        phase = make_phase([(0, SECOND, 0, rate), (1, SECOND, 0, rate)], name="create")
        out.append(
            make_record(
                phase,
                scenario="metadata.create",
                run_id=f"metadata.create-{start:%Y%m%dT%H%M%SZ}-00000000",
                started_at=start,
                fs_type=fs,
            )
        )
    return out


def report(tmp_path: Path, a: list[RunRecord], b: list[RunRecord]) -> Path:
    argv = ["report"]
    for name, records in (("a", a), ("b", b)):
        (tmp_path / name).mkdir()
        for r in records:
            (tmp_path / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={tmp_path / name}"]
    run_report(argv, tmp_path / "out")
    return replicate(tmp_path / "out")


def with_node_facts(records: list[RunRecord], facts: Any) -> list[RunRecord]:
    return [r.model_copy(update={"node_facts": facts}) for r in records]


@pytest.mark.parametrize("side", ["both", "one"])
@pytest.mark.parametrize("variant", list(FACTS))
def test_incomplete_client_facts_never_compare_clean(
    tmp_path: Path, variant: str, side: str
) -> None:
    """Missing, empty, partly null, short, or duplicated facts on either side add
    `node_facts incomplete`: no fill, no clean gate, a finding, exit 0.
    Complete facts on both sides let the pair rank, and `vary: [clients]`
    waives the rule."""
    a = with_node_facts(system("ext4", 5000, 0), FULL)
    b = with_node_facts(system("xfs", 2500, 10), FACTS[variant])
    if side == "both":
        a = with_node_facts(a, FACTS[variant])
    assert client_facts_gap(b[0]) is not None
    assert "node_facts incomplete" in confounds(a, b, [], "create").clients
    assert confounds(a, b, ["clients"], "create").clients == set()
    out = report(tmp_path, a, b)
    view = shaded(row(out, "metadata.create"), "a|b")
    assert view["shades"] == {}
    assert "node_facts incomplete" in view["confounds"]
    summary = json.loads((out / "summary.json").read_text())
    gate = next(g for g in summary["gates"] if g["gate"].startswith("comparisons"))
    assert (gate["passed"], gate["total"]) == (0, 1)
    assert any(
        "node_facts incomplete" in f["detail"]
        for f in summary["findings"]
        if f["kind"] == "confounded comparison"
    )


def test_complete_client_facts_stay_clean(tmp_path: Path) -> None:
    a = with_node_facts(system("ext4", 5000, 0), FULL)
    b = with_node_facts(system("xfs", 2500, 10), list(reversed(FULL)))
    assert client_facts_gap(b[0]) is None
    out = report(tmp_path, a, b)
    view = shaded(row(out, "metadata.create"), "a|b")
    assert view == {"confounds": [], "shades": {"a": 5, "b": 1}}


ARM64_CPUINFO = "".join(
    f"processor\t: {n}\nBogoMIPS\t: 50.00\nFeatures\t: fp asimd\n"
    "CPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: 0x3\n"
    "CPU part\t: 0xd0c\nCPU revision\t: 1\n\n"
    for n in range(2)
)
"""The `/proc/cpuinfo` of a 2-CPU arm64 node, which has no `model name` line
(arch/arm64/kernel/cpuinfo.c)."""


def arm64_facts(root: Path, node: int) -> NodeFacts:
    """The `NodeFacts` that the producer reads as `node` on a fake arm64 `/`."""
    (root / "proc/sys/kernel").mkdir(parents=True, exist_ok=True)
    (root / "proc/cpuinfo").write_text(ARM64_CPUINFO)
    (root / "proc/stat").write_text("cpu 1 0 1 9\ncpu0 1 0 1 9\ncpu1 0 0 0 0\n")
    (root / "proc/sys/kernel/osrelease").write_text("6.8.0\n")
    saved = clientstats.ROOT
    clientstats.ROOT = root
    try:
        return clientstats.node_facts(node, [])
    finally:
        clientstats.ROOT = saved


def test_arm64_node_records_its_cpu_identity(tmp_path: Path) -> None:
    """An arm64 node names its CPU by implementer, part, variant, and revision, so
    its readable facts are complete."""
    facts = arm64_facts(tmp_path, 0)
    assert (facts.cpu_model, facts.cpus, facts.kernel) == (
        "implementer 0x41 part 0xd0c variant 0x3 revision 1",
        2,
        "6.8.0",
    )
    (r,) = with_node_facts(system("ext4", 1, 0)[:1], [facts, arm64_facts(tmp_path, 1)])
    assert client_facts_gap(r) is None


@pytest.mark.parametrize(
    ("facts", "reason"),
    [
        (None, "node_facts not recorded"),
        ([], "node_facts not recorded"),
        ([node(0)], "node_facts not recorded"),
        ([node(0), node(0)], "node_facts not recorded"),
        ([node(0), node(1, cpus=None)], "node_facts not readable"),
    ],
)
def test_client_facts_gap_names_its_reason(facts: Any, reason: str) -> None:
    (r,) = with_node_facts(system("ext4", 1, 0)[:1], facts)
    assert str(client_facts_gap(r)) == reason


@pytest.mark.parametrize(
    ("facts", "shown", "gap"),
    [
        (None, None, "not recorded"),
        ([], None, "not recorded"),
        (
            [node(0)],
            [
                (0, "6.8", "EPYC, 96 CPUs", []),
                (1, "not recorded", "not recorded", []),
            ],
            "not recorded",
        ),
        (
            [node(0, kernel=None), node(1)],
            [
                (0, "not readable", "EPYC, 96 CPUs", []),
                (1, "6.8", "EPYC, 96 CPUs", []),
            ],
            "not readable",
        ),
        (
            [node(0, kernel="6.9"), node(1, kernel=None), node(2), node(3)],
            [
                (0, "6.9", "EPYC, 96 CPUs", ["kernel"]),
                (1, "not readable", "EPYC, 96 CPUs", []),
                (2, "6.8", "EPYC, 96 CPUs", []),
                (3, "6.8", "EPYC, 96 CPUs", []),
            ],
            "not readable",
        ),
        (
            [node(0), node(1).model_copy(update={"cpu_model": None}), node(2)],
            [
                (0, "6.8", "EPYC, 96 CPUs", []),
                (1, "6.8", "model not readable, 96 CPUs", []),
                (2, "6.8", "EPYC, 96 CPUs", []),
            ],
            "not readable",
        ),
        (
            [node(0), node(1, cpus=None), node(2, cpus=64)],
            [
                (0, "6.8", "EPYC, 96 CPUs", []),
                (1, "6.8", "EPYC, count not readable", []),
                (2, "6.8", "EPYC, 64 CPUs", ["cpu"]),
            ],
            "not readable",
        ),
    ],
    ids=[
        "missing",
        "empty",
        "short",
        "null-field",
        "known-majority",
        "cpu-model-null",
        "cpu-count-null",
    ],
)
def test_run_page_shows_each_missing_fact(
    facts: Any, shown: list[tuple[int, str, str, list[str]]] | None, gap: str
) -> None:
    """An empty list reads as not recorded, as null does, with no crash, and a node
    without an entry or with an unreadable fact says so in its row. An unknown
    fact never votes on what most nodes have, so it never marks the one node
    with the fact as the node that differs, and is never marked itself. The CPU
    model and count vote apart, so an unread part is named and the read part
    still votes: of counts 96, unread, and 64, the lowest node's 96 wins the tie
    and marks the 64. The
    explorer counts the record's node facts as held whenever the field is there,
    and names why they are not complete in `node_facts_gaps`."""
    nodes = max(2, len(facts or []))
    phase = make_phase([(n, SECOND, 0, 1) for n in range(nodes)], name="create")
    r = make_record(phase, scenario="metadata.create")
    r = r.model_copy(update={"node_facts": facts})
    (run,) = build_explorer(build_summary([r]), {"r.json": r})
    held = "none" if facts is None else "all"
    assert (run.recorded["node_facts"], run.node_facts_gaps) == (held, [gap])
    rows = job_of(run, r.run_id).node_facts
    got = None if rows is None else [(f.node, f.kernel, f.cpu, f.differs) for f in rows]
    assert got == shown


def test_report_of_empty_node_facts_exits_0(tmp_path: Path) -> None:
    (r,) = with_node_facts(system("ext4", 1, 0)[:1], [])
    (tmp_path / "r.json").write_text(r.model_dump_json())
    assert main(["report", str(tmp_path / "r.json"), "--out", str(tmp_path / "o")]) == 0


def phase_with(stonewall_ns: int | None, durations: list[int]) -> Any:
    return make_phase(
        [(0, d, SECOND, 1000) for d in durations], stonewall_ns=stonewall_ns
    )


def test_unknown_exhausted_count_is_not_full_load() -> None:
    """A stonewall phase that ran to the stonewall but does not record how many
    ranks ran out is `work exhausted`, never full load, and the register says the
    count is not recorded."""
    phase = phase_with(SECOND, [2 * SECOND, 2 * SECOND])
    assert phase_caveats(phase.model_copy(update={"exhausted_ranks": 0})) == ()
    blank = phase.model_copy(update={"exhausted_ranks": None})
    assert phase_caveats(blank) == ("work exhausted",)
    record = make_record(blank)
    found = [f for f in build_summary([record]).findings if f.kind == "work exhausted"]
    assert [f.detail for f in found] == [
        "data.write ranks=2 write-1073741824 repeat 0: exhausted ranks not recorded"
    ]


def test_different_stops_confound_a_comparison() -> None:
    """A side that ran out of work against one the stonewall ended covers other
    seconds, so the comparison names the stop."""
    out = make_record(phase_with(10 * SECOND, [SECOND, SECOND]))
    full = make_record(phase_with(SECOND, [SECOND + 1, SECOND + 1]), path="/mnt/b")
    phase = out.phases[0].name
    assert confounds([out], [full], [], phase).stop == {
        "stop differs: work cap vs duration"
    }
    assert confounds([out], [out], [], phase).stop == set()


def write_scaling(
    tmp_path: Path, sweep: str, rates: dict[int, int], blank: str | None
) -> dict[str, Any]:
    """Write the healthy sweep, blank one item, run `prism report --out`, and return
    the one `agent_scaling` row and the summary's steady cells by level."""
    agent_records(tmp_path, sweep, rates)
    level2 = sorted(tmp_path.glob("*.json"))[3:6]
    for i, path in enumerate(level2):
        doc = json.loads(path.read_text())
        raw = tmp_path / f"{doc['run_id']}-agent" / "r1-steady.json"
        if blank == "rank-every-repeat" or (blank == "rank-one-repeat" and i == 0):
            raw.unlink()
        if blank == "short-doc":
            ops = json.loads(raw.read_text())["agent_ops"]
            rewrite_raw(raw, {"agent_ops": ops[1:]})
        if blank == "level-failed":
            path.write_text(json.dumps({**doc, "status": "failed", "phases": []}))
    out = tmp_path / "out"
    assert main(["report", str(tmp_path), "--out", str(out), *policy(tmp_path)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    (scaling,) = summary["agent_scaling"]
    cells = {
        c["num_nodes"] if sweep == "nodes" else c["agents_per_node"]: c
        for c in summary["cells"]
        if c["phase"] == "steady"
    }
    levels = [
        (lvl["level"], lvl["verdict"], lvl["ok_repeats"]) for lvl in scaling["levels"]
    ]
    return {"text": scaling["text"], "levels": levels, "cells": cells}


@pytest.mark.parametrize(
    ("blank", "levels", "text", "caveats"),
    [
        (
            None,
            [(1, "pass", 3), (2, "pass", 3), (4, "pass", 3)],
            "at least 4 nodes (highest level tested; 8 not run) at 64 CPUs per rank",
            [],
        ),
        (
            "rank-every-repeat",
            [(1, "pass", 3), (2, "hollow", 0), (4, "pass", 3)],
            "unknown beyond 1 at 64 CPUs per rank",
            ["missing raw rank 1"],
        ),
        (
            "rank-one-repeat",
            [(1, "pass", 3), (2, "hollow", 2), (4, "pass", 3)],
            "unknown beyond 1 at 64 CPUs per rank",
            ["missing raw rank 1"],
        ),
        (
            "short-doc",
            [(1, "pass", 3), (2, "hollow", 0), (4, "pass", 3)],
            "unknown beyond 1 at 64 CPUs per rank",
            ["missing raw rank 1"],
        ),
        (
            "level-failed",
            [(1, "pass", 3), (2, "hollow", 0), (4, "pass", 3)],
            "unknown beyond 1 at 64 CPUs per rank",
            None,
        ),
    ],
)
def test_incomplete_repeats_never_extend_the_frontier(
    tmp_path: Path,
    blank: str | None,
    levels: list[tuple[int, str, int]],
    text: str,
    caveats: list[str] | None,
) -> None:
    """A repeat with a missing or short raw rank file, or a level whose repeats all
    failed, does not count, so the scan stops before it; its fairness and cap
    hits stay unknown and the cell names the missing rank."""
    found = write_scaling(tmp_path, "nodes", {1: 720, 2: 1440, 4: 2304}, blank)
    assert (found["levels"], found["text"]) == (levels, text)
    if caveats is None:
        assert 2 not in found["cells"]
        return
    cell = found["cells"][2]
    assert [c for c in cell["caveats"] if "raw" in c] == caveats
    if blank is not None:
        assert cell["cap_hit_repeats"] is None
    if blank in ("rank-every-repeat", "short-doc"):
        assert cell["slowest_agent_ratio"] is None


Status = Literal["ok", "failed", "skipped"]


def create_sweep(lost: dict[int, Status]) -> list[RunRecord]:
    """Three `metadata.create` repeats at each of 1, 2, 4, and 8 ranks, 1,000 ops
    per rank per second, where every repeat at a level of `lost` has its status."""
    out = []
    for ranks in (1, 2, 4, 8):
        for i in range(3):
            start = T0 + timedelta(minutes=10 * ranks + i)
            phase = make_phase(
                [(0, SECOND, 0, 1000)] * ranks, name="create", started_at=start
            )
            status: Status = lost.get(ranks, "ok")
            out.append(
                make_record(
                    phase,
                    scenario="metadata.create",
                    started_at=start,
                    run_id=f"metadata.create-{start:%Y%m%dT%H%M%SZ}-00000000",
                    status=status,
                    error=None
                    if status == "ok"
                    else ErrorInfo(kind=ErrorKind.IO_ERROR, message="EIO", rank=0),
                )
            )
    return out


@pytest.mark.parametrize(
    ("lost", "answer", "rows", "per_node", "gains", "peak", "knee", "groups"),
    [
        (
            {},
            "keeps scaling to 8 ranks, reaching 8,000 MD ops/s",
            ["1,000", "2,000", "4,000", "8,000"],
            ["1,000 MD ops/s", "2,000 MD ops/s", "4,000 MD ops/s", "8,000 MD ops/s"],
            ["-", "100%", "100%", "100%"],
            "Peak 8,000 MD ops/s at 8 ranks",
            "No supported decrease: no step falls beyond the spread",
            [],
        ),
        (
            {2: "failed"},
            (
                "makes no scaling call: 1 point below 2 ranks, where every record failed "
                "(io_error), leaving out 2 points past it"
            ),
            ["1,000", "none: every record failed (io_error)", "4,000", "8,000"],
            ["1,000 MD ops/s", "-", "4,000 MD ops/s", "8,000 MD ops/s"],
            ["-", "-", "-", "100%"],
            (
                "Peak below 2 ranks, where every record failed (io_error): "
                "1,000 MD ops/s at 1 rank"
            ),
            (
                "No supported decrease: fewer than 2 solid points below 2 ranks, "
                "where every record failed (io_error)"
            ),
            ["3 of 3 repeats failed (io_error) at 2r·1n: EIO"],
        ),
        (
            {8: "skipped"},
            (
                "keeps scaling to 4 ranks, reaching 4,000 MD ops/s, then every record at "
                "8 ranks was skipped (io_error), so the call stops there"
            ),
            ["1,000", "2,000", "4,000", "none: every record was skipped (io_error)"],
            ["1,000 MD ops/s", "2,000 MD ops/s", "4,000 MD ops/s", "-"],
            ["-", "100%", "100%", "-"],
            (
                "Peak below 8 ranks, where every record was skipped (io_error): "
                "4,000 MD ops/s at 4 ranks"
            ),
            "No supported decrease below 8 ranks: no step falls beyond the spread",
            ["3 of 3 repeats skipped (io_error) at 8r·1n: EIO"],
        ),
        (
            {4: "failed", 8: "failed"},
            (
                "keeps scaling to 2 ranks, reaching 2,000 MD ops/s, then every record at "
                "4 ranks failed (io_error), so the call stops there"
            ),
            ["1,000", "2,000", *["none: every record failed (io_error)"] * 2],
            ["1,000 MD ops/s", "2,000 MD ops/s", "-", "-"],
            ["-", "100%", "-", "-"],
            (
                "Peak below 4 ranks, where every record failed (io_error): "
                "2,000 MD ops/s at 2 ranks"
            ),
            "No supported decrease below 4 ranks: no step falls beyond the spread",
            ["6 of 6 repeats failed (io_error) at 4r·1n, 8r·1n: EIO"],
        ),
        (
            {1: "failed"},
            (
                "makes no scaling call: every record at 1 rank failed (io_error), "
                "leaving out 3 points past it, op latency p99 1.00 ms against p50 "
                "1.00 ms (1.00x) at ranks 2, ranks per node 2"
            ),
            ["none: every record failed (io_error)", "2,000", "4,000", "8,000"],
            ["-", "2,000 MD ops/s", "4,000 MD ops/s", "8,000 MD ops/s"],
            ["-", "-", "100%", "100%"],
            (
                "No peak or knee: the line starts at 1 rank, where every record failed "
                "(io_error)"
            ),
            "",
            ["3 of 3 repeats failed (io_error) at 1r·1n: EIO"],
        ),
    ],
    ids=["healthy", "middle-failed", "top-skipped", "top-two-failed", "first-failed"],
)
def test_failed_level_stops_the_scaling_call(
    lost: dict[int, Status],
    answer: str,
    rows: list[str],
    per_node: list[str],
    gains: list[str],
    peak: str,
    knee: str,
    groups: list[str],
) -> None:
    """A level whose records all failed or were skipped has no cell, but it stays
    on the run page's scale line with its reason, and the answer reads only the
    points below it, so no call runs past a level that measured nothing. The
    failed or skipped records of one error and message get one answer line,
    apart from the call, with every placement they ran at. Its gain reads `-`
    on that level's row and on the row after it."""
    records = create_sweep(lost)
    (run,) = build_explorer(
        build_summary(records), {f"{r.run_id}.json": r for r in records}
    )
    (bench,) = run_view(run).benchmarks
    clause, *failed = bench.answers
    assert clause.startswith(f"metadata.create: {answer}")
    assert failed == [f"metadata.create: {g}" for g in groups]
    (line,) = next(s for s in bench.parts[0].sweeps if s.x == "ranks").lines
    assert [r.rate.removesuffix(" MD ops/s") for r in line.rows] == rows
    assert (line.peak, line.knee) == (peak, knee)
    assert line.past == ""
    assert [r.per_node for r in line.rows] == per_node
    assert [r.gain for r in line.rows] == gains


def test_agent_level_of_two_repeats_has_no_gain(tmp_path: Path) -> None:
    """Level 4 of an `agent.session` nodes sweep keeps 2 of its 3 repeats. Its
    hollow reason reads `2 of 2 repeats count`, not `under 3 repeats`, so the
    step to it has no gain on the ranks or the nodes line, while its rate and
    efficiency show."""
    agent_records(tmp_path, "nodes", {1: 720, 2: 1440, 4: 2304})
    level_four = [
        path
        for path in sorted(tmp_path.glob("*.json"))
        if json.loads(path.read_text())["ranks"]["num_nodes"] == 4
    ]
    removed = level_four[-1]
    removed.unlink()
    shutil.rmtree(tmp_path / f"{removed.stem}-agent")
    with built_runs() as runs:
        run_report(["report", str(tmp_path), *policy(tmp_path)], tmp_path / "out")
    (run,) = runs
    (bench,) = run_view(run).benchmarks
    (steady,) = bench.parts
    assert (bench.name, steady.id) == ("agent.session", "steady")
    assert sorted(sweep.x for sweep in steady.sweeps) == ["nodes", "ranks"]
    for sweep in steady.sweeps:
        (line,) = sweep.lines
        assert [(r.x, r.rate, r.efficiency, r.gain, r.counts) for r in line.rows] == [
            ("1", "720 steps/s", "100%", "-", "yes"),
            ("2", "1,440 steps/s", "100%", "100%", "yes"),
            ("4", "2,304 steps/s", "80%", "-", "no: 2 of 2 repeats count"),
        ]


def test_hollow_reference_leaves_every_level_hollow() -> None:
    """Level 1 with two counted repeats, the third without a p99, is no reference,
    so no level above it is judged or has an efficiency from it."""
    good = ScalingRepeat(45.0, 30, 0.9, True, agents=4)
    levels = {
        1: [good, good, ScalingRepeat(45.0, None, 0.9, True, agents=4)],
        2: [ScalingRepeat(90.0, 30, 0.9, True, agents=8)] * 3,
        4: [ScalingRepeat(20.0, 30, 0.9, True, agents=16)] * 3,
    }
    result = judge_scaling(levels, "agents/node")
    assert result.text == "no reference: fewer than 3 ok repeats at level 1"
    assert [
        (lv.level, lv.verdict, lv.ok_repeats, lv.efficiency, lv.p99_ratio)
        for lv in result.levels
    ] == [
        (1, "hollow", 2, None, None),
        (2, "hollow", 3, None, None),
        (4, "hollow", 3, None, None),
    ]


def test_zero_rate_reference_is_no_reference() -> None:
    """A level 1 whose counted repeats are violated with a rate of 0, as agents
    that ended without a step give, has no spread and no R1, so the report does
    not divide by it, and judges no level against it."""
    zero = ScalingRepeat(0.0, None, None, False, violated=True, agents=4)
    good = ScalingRepeat(45.0, 30, 0.9, True, agents=4)
    for ref, text in (
        ([zero, zero, good], "no reference: level 1 rate is 0"),
        ([zero, good, good], "noisy reference"),
    ):
        result = judge_scaling(
            {1: ref, 2: [ScalingRepeat(90.0, 30, 0.9, True, agents=8)] * 3},
            "agents/node",
        )
        assert (result.text, result.reference_spread) == (text, None)
    assert [lv.verdict for lv in judge_scaling({1: [zero] * 3}, "x").levels] == [
        "hollow"
    ]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            ("per_rank", 1, "duration_ns"),
            0,
            "phases.0.per_rank.1.duration_ns: Input should be greater than 0",
        ),
        (("name",), "", "phases.0.name: String should match pattern"),
        (("name",), "  ", "phases.0.name: String should match pattern"),
    ],
    ids=["zero-duration", "empty-phase-name", "blank-phase-name"],
)
def test_degenerate_phase_is_named_not_a_crash(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    field: tuple[Any, ...],
    value: Any,
    message: str,
) -> None:
    """A record whose rank took 0 ns, which would divide a node's rate by 0, or
    whose phase has no name, which no part can be named by, fails validation with
    the field named, and `prism report` exits 2, not 70."""
    phase = make_phase([(0, SECOND, 1 << 20, 16), (1, SECOND, 1 << 20, 16)])
    doc = make_record(phase).model_dump(mode="json", by_alias=True)
    *path, last = field
    at = doc["phases"][0]
    for k in path:
        at = at[k]
    at[last] = value
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "r.json").write_text(json.dumps(doc))
    assert main(["report", str(tmp_path / "r"), "--out", str(tmp_path / "o")]) == 2
    assert message in capsys.readouterr().err


def agent_site(
    cpus: int,
    kernel: str,
    facts: bool = True,
    modules: dict[str, str] | None = None,
    fs_type: str = "ext4",
    nodes: int = 1,
) -> RunRecord:
    """One `agent.session` record on `fs_type` with one rank on each of `nodes`
    nodes of `cpus` CPUs and `kernel`, showing each module of `modules` at its
    version when given, or without node facts."""
    r, _ = agent_run(list(range(nodes)), [2700] * 8)
    r = r.model_copy(
        update={"target": r.target.model_copy(update={"fs_type": fs_type})}
    )
    found = [
        NodeFacts(
            node=n,
            kernel=kernel,
            cpu_model="EPYC",
            cpus=cpus,
            mem_total_bytes=None,
            nic_speeds_mbps={},
            mounts=[],
            modules=None
            if modules is None
            else {
                name: ModuleIdentity(version=v, srcversion=None)
                for name, v in modules.items()
            },
        )
        for n in range(nodes)
    ]
    return r.model_copy(update={"node_facts": found if facts else None})


@pytest.mark.parametrize(
    ("scenario", "a", "b", "nodes", "found"),
    [
        (
            "agent.session",
            (160, "6.12"),
            (112, "7.0"),
            1,
            {"agent client differs: node_facts.cpus, node_facts.kernel"},
        ),
        ("agent.session", (112, "7.0"), (112, "7.0"), 1, set()),
        ("agent.session", (112, "7.0"), (112, "7.0"), 2, set()),
        (
            "agent.session",
            (112, "7.0"),
            None,
            1,
            {
                (
                    "agent client differs: node_facts incomplete, node_facts.cpu_model, "
                    "node_facts.cpus, node_facts.kernel"
                )
            },
        ),
        ("metadata.create", (160, "6.12"), (112, "7.0"), 1, set()),
    ],
    ids=[
        "agent-differs",
        "agent-same",
        "agent-same-on-2-nodes",
        "agent-unknown",
        "other-waived",
    ],
)
def test_clients_in_vary_keeps_an_agent_client_difference(
    scenario: str,
    a: tuple[int, str],
    b: tuple[int, str] | None,
    nodes: int,
    found: set[str],
) -> None:
    """`clients` in `vary` waives a client difference, except for `agent.session`,
    whose rate measures the client's CPUs: CPUs or a kernel that differ, or facts
    that are unknown, stay a named client confound in the criterion and the
    comparison row; the same clients stay clean, also on 2 nodes of the same
    hardware against 1."""
    left = agent_site(*a).model_copy(update={"scenario": scenario})
    right = agent_site(
        *(b or (112, "7.0")), facts=b is not None, nodes=nodes
    ).model_copy(update={"scenario": scenario})
    raws = {
        r.run_id: {"steady": [agent_doc([2700] * 8, QUOTA_64)] * r.ranks.world_size}
        for r in (left, right)
    }
    assert confounds([left], [right], ["clients"], "steady", raws).clients == found
    assert confounds([left], [right], ["clients"], "steady", raws).mount == set()


@pytest.mark.parametrize(
    ("left", "right", "found"),
    [
        pytest.param(
            ("nfs4", {"nfs": "1.2.0"}),
            ("nfs4", {"nfs": "1.2.1"}),
            {"agent client differs: node_facts.modules.nfs"},
            id="nfs-differs",
        ),
        pytest.param(
            ("nfs4", {"nfs": "1.2.0", "sunrpc": "1.0"}),
            ("nfs4", {"nfs": "1.2.0", "sunrpc": "1.0", "lustre": "2.15.5"}),
            set(),
            id="unrelated-lustre",
        ),
        pytest.param(
            ("nfs4", {"nfs": "1.2.0"}),
            ("lustre", {"lustre": "2.15.5"}),
            set(),
            id="nfs-against-lustre",
        ),
        pytest.param(
            ("nfs4", {"nfs": "1.2.0", "nfsv4": "1.0"}),
            ("nfs4", {"nfs": "1.2.0", "nfsv4": "1.0", "rpcrdma": "1.0"}),
            set(),
            id="rpcrdma-on-one-side",
        ),
    ],
)
def test_clients_in_vary_keeps_an_agent_module_difference(
    left: tuple[str, dict[str, str]],
    right: tuple[str, dict[str, str]],
    found: set[str],
) -> None:
    """Under `clients` in `vary`, `agent.session` sides on the same CPUs and
    kernel keep a named client confound when their nodes show other versions of
    a module of the client both targets use, and none for a module that only
    one side's node shows, whether its target uses that client or not, or for
    two filesystems whose clients differ."""
    sides = [agent_site(112, "7.0", modules=m, fs_type=fs) for fs, m in (left, right)]
    raws = {r.run_id: {"steady": [agent_doc([2700] * 8, QUOTA_64)]} for r in sides}
    assert confounds(sides[:1], sides[1:], ["clients"], "steady", raws).clients == found


def test_too_few_agents_cannot_judge_fairness(tmp_path: Path) -> None:
    """Levels 1 and 2 of an agents sweep run one and two agents, where the lower
    median is the slowest agent: their slowest-agent test says `n/a` with no
    ratio, while level 1 stays the reference, and level 4 gives the test's
    resolution, one step over the median agent's."""
    agent_records(tmp_path, "agents", AGENTS)
    out = tmp_path / "out"
    assert main(["report", str(tmp_path), "--out", str(out), *policy(tmp_path)]) == 0
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    (sweep,) = summary["agent_scaling"]
    assert [
        (lv["verdict"], lv["slowest_ratio"], lv["slowest_note"])
        for lv in sweep["levels"][:2]
    ] == [("pass", None, "n/a: 1 agent"), ("pass", None, "n/a: 2 agents")]
    four = sweep["levels"][2]
    assert (four["slowest_note"], four["slowest_resolution"]["median"]) == (
        None,
        1 / 2700,
    )


@pytest.mark.parametrize(
    ("fourth", "level2", "text"),
    [
        (
            ScalingRepeat(10.0, None, 0.9, True),
            (2, "pass", 4, 3),
            "at least 2 agents/node (highest level tested; 4 not run)",
        ),
        (
            ScalingRepeat(90.0, 30, 0.9, True, violated=True),
            (2, "mixed", 4, 4),
            "last good 1; mixed at 2",
        ),
    ],
    ids=["no-p99", "promise-broken"],
)
def test_uncounted_repeat_leaves_the_verdict_to_counted_ones(
    fourth: ScalingRepeat, level2: tuple[int, str, int, int], text: str
) -> None:
    """A fourth repeat without a p99 is unknown, so three passing repeats still
    pass; it never turns the level mixed. A fourth repeat that broke a promised
    check is known failing evidence, so it counts and turns the level mixed."""
    good = ScalingRepeat(90.0, 30, 0.9, True)
    levels = {1: [ScalingRepeat(45.0, 30, 0.9, True)] * 3, 2: [good] * 3 + [fourth]}
    result = judge_scaling(levels, "agents/node")
    assert [
        (lv.level, lv.verdict, lv.repeats, lv.ok_repeats) for lv in result.levels
    ] == [(1, "pass", 3, 3), level2]
    assert result.text == text


@pytest.mark.parametrize(
    ("third", "bound", "throttled"),
    [
        ({"bound": (160.0,), "throttled_local_us": 900}, [112.0, 160.0], 0),
        ({"bound": (112.0,), "throttled_local_us": None}, [112.0], None),
        ({"throttled_local_us": 0}, None, 0),
    ],
    ids=["two-bounds", "one-unread", "one-without-bound"],
)
def test_level_states_a_bound_only_when_every_repeat_has_one(
    third: dict[str, Any], bound: list[float] | None, throttled: int | None
) -> None:
    """A level states visible bounds only when each counted repeat's allocation is
    hidden with one, and a throttled time over repeats only when each has
    one. The level stays confounded by `allocation unproved` whatever either
    shows."""
    client = frozenset({("EPYC", 64, "6.9")})
    ref = ScalingRepeat(45.0, 30, 0.9, True, cpus=(64.0,), client=client)
    hidden = ScalingRepeat(
        90.0, 30, 0.9, True, client=client, bound=(112.0,), throttled_local_us=0
    )
    last = ScalingRepeat(90.0, 30, 0.9, True, client=client, **third)
    levels = {1: [ref] * 3, 2: [hidden, hidden, last]}
    result = judge_scaling(levels, "nodes", scaling_confounds(levels))
    two = result.levels[1]
    median = None if two.throttled_local_us is None else two.throttled_local_us.median
    assert (two.effective_cpus_bound, median) == (bound, throttled)
    unproved = "allocation unproved: effective_cpus unknown"
    assert (two.effective_cpus, two.confound) == (None, unproved)
    assert result.text == f"unknown beyond 1; confounded at 2: {unproved}{SWEEP_HINT}"


def test_hidden_bounds_are_read_rank_by_rank() -> None:
    """Two ranks inside a namespace that see 112 and 160 CPUs give each rank's
    bound, so a level lists both, while the cell's bound is the least, as its
    `effective_cpus` is. A namespace whose root quota allows 40 CPUs bounds
    that rank at 40."""

    def ns(allowed: int, root: dict[str, Any]) -> dict[str, Any]:
        return {
            "allowed_cpus": allowed,
            "cpu_max": NO_QUOTA,
            "cpu_max_ancestors": [root, None],
            "cgroup_ns_root": True,
        }

    quota_40 = {"quota_us": 4_000_000, "period_us": 100_000}
    limits = [ns(112, NO_QUOTA), ns(160, NO_QUOTA), ns(160, quota_40)]
    assert (hidden_bounds(limits), hidden_bound(limits)) == ((112.0, 160.0, 40.0), 40.0)
    assert known_allocation([{"cpu": c} for c in limits]) is None
    client = frozenset({("EPYC", 64, "6.9")})
    hidden = ScalingRepeat(90.0, 30, 0.9, True, client=client, bound=(112.0, 160.0))
    ref = ScalingRepeat(45.0, 30, 0.9, True, cpus=(64.0,), client=client)
    levels = {1: [ref] * 3, 2: [hidden] * 3}
    two = judge_scaling(levels, "nodes", scaling_confounds(levels)).levels[1]
    assert two.effective_cpus_bound == [112.0, 160.0]


@pytest.mark.parametrize(
    ("limits", "effective", "caveat"),
    [
        ([None], None, False),
        ([NO_QUOTA, None], None, False),
        ([QUOTA_64, None], None, False),
        ([NO_QUOTA], 112.0, False),
        ([QUOTA_64], 64.0, False),
    ],
    ids=["unread", "max-and-unread", "quota-and-unread", "max", "finite"],
)
def test_unread_quota_is_unknown_allocation(
    limits: list[Any], effective: float | None, caveat: bool
) -> None:
    record, raws = agent_run([0] * len(limits), [2700] * 8)
    raws[record.run_id]["steady"] = [agent_doc([2700] * 8, c) for c in limits]
    cell = steady_cell(record, raws)
    got = None if cell["effective_cpus"] is None else cell["effective_cpus"]["median"]
    assert got == effective
    assert cell["allowed_cpus"]["median"] == 112.0


def test_ancestor_quota_bounds_and_unread_ancestor_is_named() -> None:
    """An ancestor's quota caps the rank. A doc whose ancestors end unread, as
    above a cgroup namespace root, bounds the allocation from above only, and a
    doc without ancestors by the rank's own cgroup only, which the cell says."""
    capped = {"allowed_cpus": 112, "cpu_max": NO_QUOTA, "cpu_max_ancestors": [QUOTA_64]}
    assert effective_cpus([capped]) == 64.0
    assert effective_cpus([]) == Unknown("effective_cpus", "not recorded")
    record, raws = agent_run([0], [2700] * 8)
    doc = agent_doc([2700] * 8, NO_QUOTA)
    doc["cpu"]["cpu_max_ancestors"] = [None]
    raws[record.run_id]["steady"] = [doc]
    assert HIDDEN_112 in steady_cell(record, raws)["caveats"]
    del doc["cpu"]["cpu_max_ancestors"]
    assert "effective_cpus own cgroup only" in steady_cell(record, raws)["caveats"]


@pytest.mark.parametrize(
    ("local", "median"),
    [([0, 1500], 1500), ([1500, None], None)],
    ids=["most", "one-unread"],
)
def test_cell_throttled_time_is_the_most_of_every_rank(
    local: list[int | None], median: int | None
) -> None:
    """A steady cell's `throttled_local_us` is the most that any rank's
    `cpu.stat.local` gained, and none when a rank did not read it, since that
    rank may hold the throttling. Neither changes the known allocation."""
    record, raws = agent_run([0, 1], [2700] * 8)
    docs = [agent_doc([2700] * 8, QUOTA_64) for _ in local]
    for doc, us in zip(docs, local):
        doc["cpu"]["throttled_local_us"] = us
    raws[record.run_id]["steady"] = docs
    cell = steady_cell(record, raws)
    throttled = cell["throttled_local_us"]
    got = None if throttled is None else throttled["median"]
    assert (got, cell["effective_cpus"]["median"]) == (median, 64.0)


def test_producer_reads_every_ancestor_cpu_max(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "sys/fs/cgroup"
    leaf = root / "a" / "b"
    leaf.mkdir(parents=True)
    (root / "a" / "cpu.max").write_text("400000 100000\n")
    monkeypatch.setattr(clientstats, "ROOT", tmp_path)
    assert cpu.ancestor_cpu_max(leaf) == [{"quota_us": 400000, "period_us": 100000}]
    assert cpu.ancestor_cpu_max(root / "a" / "b" / "c") == [
        None,
        {"quota_us": 400000, "period_us": 100000},
    ]
    assert cpu.ancestor_cpu_max(None) is None


def test_cgroup_namespace_root_is_read_and_hides_its_ancestors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside a cgroup namespace `/sys/fs/cgroup` is a container's own cgroup: its
    quota bounds the rank, and the hidden cgroups above it read as not read."""
    monkeypatch.setattr(clientstats, "ROOT", namespace_root(tmp_path, "0::/leaf"))
    leaf = clientstats.cgroup_dir()
    assert cpu.ancestor_cpu_max(leaf) == [QUOTA_8, None]
    monkeypatch.setattr(clientstats, "ROOT", namespace_root(tmp_path / "top", "0::/"))
    assert cpu.ancestor_cpu_max(clientstats.cgroup_dir()) == [None]


def controller_off_root(root: Path, controllers: str | None) -> Path:
    """A fake host `/` whose rank runs in `a/b/leaf`, without a `cpu.max`, under
    two ancestors that read `max`, with the leaf's `cgroup.controllers` holding
    `controllers`, absent when None."""
    cgroup = root / "sys/fs/cgroup"
    leaf = cgroup / "a" / "b" / "leaf"
    leaf.mkdir(parents=True)
    for d in (cgroup / "a", cgroup / "a" / "b"):
        (d / "cpu.max").write_text("max 100000\n")
    if controllers is not None:
        (leaf / "cgroup.controllers").write_text(f"{controllers}\n")
    (root / "proc/self").mkdir(parents=True)
    (root / "proc/self/cgroup").write_text("0::/a/b/leaf\n")
    return root


@pytest.mark.parametrize(
    ("controllers", "own"),
    [
        ("io memory pids", {"quota_us": None, "period_us": None}),
        ("cpu io memory pids", None),
        (None, None),
    ],
    ids=["cpu-off", "cpu-on-unread", "controllers-unread"],
)
def test_cgroup_without_cpu_controller_has_no_quota_of_its_own(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controllers: str | None,
    own: dict[str, Any] | None,
) -> None:
    """A cgroup whose controllers lack `cpu` has no `cpu.max` and no quota, so its
    ancestors bound it; with the controller on, or unreadable controllers, a
    missing `cpu.max` stays not read."""
    monkeypatch.setattr(clientstats, "ROOT", controller_off_root(tmp_path, controllers))
    leaf = clientstats.cgroup_dir()
    assert cpu.cpu_max(leaf) == own
    assert cpu.ancestor_cpu_max(leaf) == [NO_QUOTA, NO_QUOTA]
    doc = {"allowed_cpus": 112, "cpu_max": own, "cpu_max_ancestors": [NO_QUOTA] * 2}
    expected = Unknown("effective_cpus", "not readable") if own is None else 112.0
    assert effective_cpus([doc]) == expected


def controller_off_cpu_doc(root: Path) -> dict[str, Any]:
    """The `cpu` doc that a rank of `controller_off_root` writes."""
    saved = clientstats.ROOT
    clientstats.ROOT = controller_off_root(root, "io memory pids")
    try:
        leaf = clientstats.cgroup_dir()
        return {
            "busy_pct": 9.4,
            "cpus": 112,
            "allowed_cpus": 112,
            "cpu_max": cpu.cpu_max(leaf),
            "cpu_max_ancestors": cpu.ancestor_cpu_max(leaf),
            "cgroup": clientstats.cgroup_line(),
            **UNMOVED,
        }
    finally:
        clientstats.ROOT = saved


QUOTA_8 = {"quota_us": 800_000, "period_us": 100_000}


def namespace_root(root: Path, line: str) -> Path:
    """A fake `/` of a container with its own cgroup namespace, quota 8 CPUs on the
    namespace root and none on its child `leaf`, and `/proc/self/cgroup` `line`."""
    cgroup = root / "sys/fs/cgroup"
    (cgroup / "leaf").mkdir(parents=True)
    (cgroup / "cgroup.type").write_text("domain\n")
    (cgroup / "cpu.max").write_text("800000 100000\n")
    (cgroup / "leaf" / "cpu.max").write_text("max 100000\n")
    (root / "proc/self").mkdir(parents=True)
    (root / "proc/self/cgroup").write_text(f"{line}\n")
    return root


def namespace_cpu_doc(root: Path) -> dict[str, Any]:
    """The `cpu` doc that a rank in the namespace's `leaf` cgroup writes."""
    saved = clientstats.ROOT
    clientstats.ROOT = namespace_root(root, "0::/leaf")
    try:
        leaf = clientstats.cgroup_dir()
        return {
            "busy_pct": 9.4,
            "cpus": 112,
            "allowed_cpus": 112,
            "cpu_max": cpu.cpu_max(leaf),
            "cpu_max_ancestors": cpu.ancestor_cpu_max(leaf),
        }
    finally:
        clientstats.ROOT = saved


def test_reader_nodes_count_only_docs_with_polls() -> None:
    from test_summary import board_run, poll_cell, poll_doc

    record = board_run("swarm.board", "visibility", [0, 1, 1])
    empty = poll_doc(0, 0, {})
    docs = [empty, poll_doc(80, 0, {9: 80}), poll_doc(80, 0, {9: 80})]
    cell = poll_cell(record, {record.run_id: {"visibility": docs}})
    assert (cell["reader_nodes"], cell["delay_pooling"]) == (1, "pooled and correlated")
    spread = board_run("swarm.board", "visibility", [0, 1])
    docs = [poll_doc(80, 0, {9: 80}), poll_doc(80, 0, {9: 80})]
    cell = poll_cell(spread, {spread.run_id: {"visibility": docs}})
    assert (cell["reader_nodes"], cell["delay_pooling"]) == (2, "one reader per node")


def test_partner_pollers_pool_correlated() -> None:
    # A coord.visibility partner's doc of 3 pollers holds 3 readers of one node.
    from test_summary import board_run, poll_cell, poll_doc

    record = board_run("coord.visibility", "visibility", [0, 1])
    herd = [None, poll_doc(60, 0, {9: 60}, pollers=3)]
    cell = poll_cell(record, {record.run_id: {"visibility": herd}})
    assert (cell["reader_nodes"], cell["delay_pooling"]) == (1, "pooled and correlated")
    alone = [None, poll_doc(60, 0, {9: 60})]
    cell = poll_cell(record, {record.run_id: {"visibility": alone}})
    assert (cell["reader_nodes"], cell["delay_pooling"]) == (1, "one reader per node")


def test_cell_percentile_needs_every_repeat_over_its_floor() -> None:
    """A cell whose repeats ran 150, 50, and 60 ops holds no p99, as the graphs
    page's floor rule reads it, while 150 ops in every repeat gives one."""
    under = build_summary(arms([150, 50, 60], [150, 150, 150])).cells
    by_target = {
        c.target_label: c.latency_p99_ns for c in under if c.direction == "all"
    }
    assert by_target["ext4:/mnt/a"] is None
    assert by_target["xfs:/mnt/b"] is not None


def test_cell_interval_percentile_needs_every_repeat_over_its_floor() -> None:
    """Repeats with 100, 100, and 50 full intervals: the third has no p1 or p99 of
    either rate, so the cell has none, while its p50s come from all three."""
    (cell,) = build_summary(
        [interval_read(0, 1, 100), interval_read(1, 2, 100), interval_read(2, 3, 50)]
    ).cells
    assert (cell.rate_per_interval_p99, cell.ops_per_interval_p1) == (None, None)
    assert cell.rate_per_interval_p50 == Aggregate(median=7.5e8, min=5e8, max=1e9)


def _read_csv(out: Path, table: str) -> list[dict[str, str]]:
    with open(out / "csv" / f"{table}.csv") as f:
        return list(csv.DictReader(f))


def _outputs(out: Path, runs: list[ExplorerRun]) -> dict[str, Any]:
    """Every public output of `prism report --out` that a judgment reaches, and the
    runs that its pages take: the text it prints, the summary, its CSV export, the
    graphs page's JSON, the runs as JSON, each run's run page view, and the compare
    page's view."""
    from test_overview import view

    runs = sorted(runs, key=lambda run: run.id)
    compare = re.search(
        r'id="compare-view">(.*?)</script>',
        (out / "explorer" / "compare.html").read_text(),
    )
    return {
        "text": (out / "stdout.txt").read_text(),
        "run_pages": {run.id: run_view(run) for run in runs},
        "compare": None if compare is None else json.loads(compare.group(1)),
        "summary": json.loads((out / "summary.json").read_text()),
        "comparisons": _read_csv(out, "comparisons"),
        "agent_scaling": _read_csv(out, "agent_scaling"),
        "cells": _read_csv(out, "cells"),
        "graphs": view(out),
        "explorer": json.dumps(
            [run.model_dump(mode="json", by_alias=True) for run in runs],
            sort_keys=True,
        ),
        "index": (out / "explorer" / "index.html").read_text(),
    }


def _ab(tmp_path: Path, a: list[RunRecord], b: list[RunRecord]) -> dict[str, Any]:
    with built_runs() as runs:
        out = report(tmp_path, a, b)
    return _outputs(out, runs)


def _facts(variant: str, side: str) -> Any:
    def build(tmp_path: Path) -> dict[str, Any]:
        a = with_node_facts(system("ext4", 5000, 0), FULL)
        b = with_node_facts(system("xfs", 2500, 10), FACTS.get(variant, FULL))
        if side == "both":
            a = with_node_facts(a, FACTS.get(variant, FULL))
        return _ab(tmp_path, a, b)

    return build


def _arm64(tmp_path: Path) -> dict[str, Any]:
    """Both sides on the same two arm64 nodes, with the facts the producer reads."""
    facts = [arm64_facts(tmp_path / "root", n) for n in range(2)]
    a = with_node_facts(system("ext4", 5000, 0), facts)
    return _ab(tmp_path, a, with_node_facts(system("xfs", 2500, 10), facts))


def _stops(tmp_path: Path) -> dict[str, Any]:
    """Side a ran out of work before its 10 s stonewall; side b ran to its 1 s
    stonewall, as a rounds cap against a duration stop does."""

    def side(fs: str, stonewall: int, wall: int, minute: int) -> list[RunRecord]:
        out = []
        for i in range(3):
            start = T0 + timedelta(minutes=minute + i)
            phase = make_phase(
                [(0, wall, 0, 5000), (1, wall, 0, 5000)],
                name="create",
                stonewall_ns=stonewall,
            )
            out.append(
                make_record(
                    phase.model_copy(update={"exhausted_ranks": 0}),
                    scenario="metadata.create",
                    run_id=f"metadata.create-{start:%Y%m%dT%H%M%SZ}-00000000",
                    started_at=start,
                    fs_type=fs,
                )
            )
        return out

    return _ab(
        tmp_path,
        side("ext4", 10 * SECOND, SECOND, 0),
        side("xfs", SECOND, SECOND + 1, 10),
    )


def _sweep(blank: str | None) -> Any:
    def build(tmp_path: Path) -> dict[str, Any]:
        violated = 2 if blank == "violated" else None
        known = {
            "busy_pct": 9.4,
            "cpus": 112,
            "allowed_cpus": 112,
            "cpu_max": NO_QUOTA,
            "cpu_max_ancestors": [NO_QUOTA],
            "cgroup": "0::/job/task",
            **UNMOVED,
        }
        rates = {1: 720, 2: 1440, 4: 2304}
        agent_records(tmp_path, "nodes", rates, violated=violated, cpu=known)
        ns = namespace_cpu_doc(tmp_path / "ns") if blank == "cgroupns" else None
        if blank == "cpu-controller-off":
            ns = controller_off_cpu_doc(tmp_path / "off")
        for i, path in enumerate(sorted(tmp_path.glob("*.json"))):
            doc = json.loads(path.read_text())
            level = doc["ranks"]["num_nodes"]
            unread = blank == "cpu-unread" or (blank == "cpu-unread-one" and i == 3)
            for raw in sorted((tmp_path / f"{doc['run_id']}-agent").glob("*.json")):
                agents = json.loads(raw.read_text())
                agents["cpu"] = known | {
                    "cpu_max": None if unread and level == 2 else NO_QUOTA
                }
                if ns is not None and level == 2:
                    agents["cpu"] = ns
                rewrite_raw(raw, agents)
            if ns is not None and level == 2:
                shutil.rmtree(tmp_path / "policy" / doc["job_id"])
                if None not in ns.get("cpu_max_ancestors", [None]):
                    stable_readings(
                        tmp_path / "policy", RunRecord.model_validate(doc), ns
                    )
            if level != 2:
                continue
            raw = tmp_path / f"{doc['run_id']}-agent" / "r1-steady.json"
            if blank == "rank-missing" and i == 3:
                raw.unlink()
            if blank == "agent-missing" and i == 3:
                agents = json.loads(raw.read_text())
                rewrite_raw(raw, {**agents, "agent_ops": agents["agent_ops"][1:]})
            if blank == "level-failed":
                doc = json.loads(path.read_text())
                path.write_text(json.dumps({**doc, "status": "failed", "phases": []}))
        out = tmp_path / "out"
        with built_runs() as runs:
            run_report(["report", str(tmp_path), *policy(tmp_path)], out)
        return _outputs(out, runs)

    return build


def _floor(tmp_path: Path) -> dict[str, Any]:
    """Side a's repeats ran 150, 50, and 60 ops, so two have no p99."""
    records = arms([150, 50, 60], [150, 150, 150])
    for r in records:
        (tmp_path / f"{r.run_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    with built_runs() as runs:
        run_report(["report", str(tmp_path)], out)
    return _outputs(out, runs)


def _floor_p999(tmp_path: Path) -> dict[str, Any]:
    """Side a's repeats ran 1500, 500, and 600 ops, so only the first has a p99.9,
    and that one is 200 ms, 300 times its p50 of 0.67 ms."""
    records = arms([1500, 500, 600], [1500, 1500, 1500])
    phase = records[0].phases[0]
    tail = phase.latency.model_copy(update={"p999_ns": 200_000_000})
    records[0] = records[0].model_copy(
        update={"phases": [phase.model_copy(update={"latency": tail})]}
    )
    for r in records:
        (tmp_path / f"{r.run_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    with built_runs() as runs:
        run_report(["report", str(tmp_path)], out)
    return _outputs(out, runs)


def _ab_row(o: dict[str, Any]) -> dict[str, Any]:
    from test_overview import shaded

    (row,) = [
        r
        for rows in o["graphs"]["overview"]["boards"].values()
        for r in rows
        if r["benchmark"] == "metadata.create"
    ]
    return shaded(row, "a|b")


def _clean_kpi(o: dict[str, Any]) -> str:
    return str(
        next(
            k["value"]
            for tiles in o["graphs"]["overview"]["kpis"].values()
            for k in tiles
            if k["id"] == "clean"
        )
    )


def _rate_confounds(o: dict[str, Any]) -> str:
    return str(
        next(r["confounds"] for r in o["comparisons"] if r["metric"] == "ops_per_s")
    )


def _side_confounds(o: dict[str, Any]) -> list[str]:
    """Return the confounds cell of each row of the text report's side-by-side
    tables, whose columns are two or more spaces apart, and check that the
    compare page shows the same cells and colors no confounded ratio."""
    lines = o["text"].splitlines()
    found = []
    for i, line in enumerate(lines):
        if line.startswith("side by side: "):
            head = re.split(r"\s{2,}", lines[i + 1])
            at = head.index("confounds")
            rows = takewhile(bool, lines[i + 2 :])
            found += [re.split(r"\s{2,}", r)[at] for r in rows]
    pages = [
        (r["cells"][7], r["fill"])
        for p in o["compare"]["side_by_side"]
        for r in p["rows"]
    ]
    assert [c for c, _ in pages] == found
    assert all(fill == "" for c, fill in pages if c != "-")
    return found


def _unclean(reason: str) -> Any:
    """An A/B whose gap names `reason`: no fill, no clean count, and the
    reason in the confounds of the summary, its CSV, and the overview's confounds."""

    def check(o: dict[str, Any]) -> None:
        row = _ab_row(o)
        assert row["shades"] == {}
        assert any(reason in b for b in row["confounds"])
        assert _clean_kpi(o) == "0 / 1"
        assert reason in _rate_confounds(o)
        assert any(reason in c for c in _side_confounds(o))
        gate = next(
            g for g in o["summary"]["gates"] if g["gate"].startswith("comparisons")
        )
        assert gate["passed"] == 0

    return check


def _facts_gap(variant: str) -> Any:
    """`_unclean` for `node_facts incomplete`. Side b's explorer run counts its node
    facts as held whenever its record holds the field, names the variant's reason
    in `node_facts_gaps`, and its index line says the facts are not recorded or
    incomplete."""
    reason = FACT_REASONS[variant]
    held = "none" if variant == "missing" else "all"
    older = "Not recorded: 100 ms series, node counters, client causes"
    data = (
        f"{older}, node facts, side files, op meaning"
        if variant == "missing"
        else f"{older}, side files, op meaning<br>Incomplete: node facts ({reason})"
    )

    def check(o: dict[str, Any]) -> None:
        _unclean("node_facts incomplete")(o)
        b = next(r for r in json.loads(o["explorer"]) if r["id"] == "b")
        assert (b["recorded"]["node_facts"], b["node_facts_gaps"]) == (held, [reason])
        cells = re.findall(r"<td>([^<>]*(?:<br>[^<>]*)*)</td></tr>", o["index"])
        assert cells[1] == data

    return check


def _clean(o: dict[str, Any]) -> None:
    assert _ab_row(o)["shades"] == {"a": 5, "b": 1}
    assert _clean_kpi(o) == "1 / 1"
    assert _rate_confounds(o) == "fs_type"
    assert _side_confounds(o) == ["-"]


def _level2(o: dict[str, Any]) -> dict[str, Any]:
    return next(
        c
        for c in o["summary"]["cells"]
        if c["phase"] == "steady" and c["num_nodes"] == 2
    )


def _hollow_level_2(reason: str | None) -> Any:
    """The frontier stops before level 2, both in the summary and its CSV, and
    neither fairness nor cap hits read as known; the cell names the gap."""

    def check(o: dict[str, Any]) -> None:
        (row,) = o["summary"]["agent_scaling"]
        (exported,) = o["agent_scaling"]
        assert (
            row["text"] == exported["text"] == "unknown beyond 1 at 112 CPUs per rank"
        )
        assert [(lv["level"], lv["verdict"]) for lv in row["levels"]][1] == (
            2,
            "hollow",
        )
        if reason is None:
            assert not any(
                c["phase"] == "steady" and c["num_nodes"] == 2
                for c in o["summary"]["cells"]
            )
            (page,) = o["run_pages"].values()
            held, scaling, answer, failed = page.benchmarks[0].answers
            assert held.startswith("agent.session: held on ext4:/mnt/fixture: ")
            assert scaling.startswith(
                "agent.session: slowdown rule: nodes on ext4:/mnt/fixture: unknown"
                " beyond 1 at 112 CPUs per rank;"
            )
            assert "where every record failed (error)" in answer
            assert "keeps scaling" not in answer
            assert failed == "agent.session: 3 of 3 repeats failed (error) at 2r·2n"
            return
        cell = _level2(o)
        assert (cell["cap_hit_repeats"], cell["effective_cpus"]) == (None, None)
        assert reason in cell["caveats"]
        assert reason in o["explorer"]

    return check


def _full_sweep(o: dict[str, Any]) -> None:
    (row,) = o["summary"]["agent_scaling"]
    assert row["text"] == (
        "at least 4 nodes (highest level tested; 8 not run) at 112 CPUs per rank"
    )
    assert _level2(o)["effective_cpus"]["median"] == 112.0
    assert _level2(o)["cap_hit_repeats"] == 0


def _known_allocation(o: dict[str, Any]) -> None:
    """A rank whose cgroup has no cpu controller reads its ancestors' `max`, so
    the cell's allocation is known and names no gap."""
    _full_sweep(o)
    assert not any("effective_cpus" in c for c in _level2(o)["caveats"])


def _failed_level_2(o: dict[str, Any]) -> None:
    """A level 2 repeat that broke a promised check is a kept defect of its cell,
    which fails every counted repeat there in the summary and the CSV, so level 2
    fails, never passing, mixed, or unknown."""
    (row,) = o["summary"]["agent_scaling"]
    (exported,) = o["agent_scaling"]
    assert (
        row["text"]
        == exported["text"]
        == "nonmonotonic: fails at 2, passes at 4; no boundary stated"
    )
    level = row["levels"][1]
    assert (level["level"], level["verdict"], level["ok_repeats"]) == (2, "fail", 3)


def _unknown_allocation(o: dict[str, Any]) -> None:
    """An unread `cpu.max` in any repeat leaves `effective_cpus` empty in the
    summary and the CSV, never the affinity or the other repeats' value, while the
    allowed CPUs stay known, and the cell names the reason."""
    cell = _level2(o)
    assert cell["effective_cpus"] is None
    assert cell["allowed_cpus"]["median"] == 112.0
    assert "effective_cpus not readable" in cell["caveats"]
    assert "effective_cpus not readable" in o["explorer"]
    (exported,) = [
        c for c in o["cells"] if c["phase"] == "steady" and c["num_nodes"] == "2"
    ]
    assert exported["effective_cpus.median"] == ""


def _own_cgroup_only(o: dict[str, Any]) -> None:
    """A rank inside a cgroup namespace is bounded by the namespace root's quota,
    and the cell says the allocation above it is hidden."""
    cell = _level2(o)
    hidden = (
        "effective_cpus at most 8 CPUs "
        "(configured allocation hidden above the namespace root)"
    )
    assert cell["effective_cpus"]["median"] == 8.0
    assert hidden in cell["caveats"]
    assert hidden in o["explorer"]


def _two_agents(tmp_path: Path) -> dict[str, Any]:
    """An agents sweep whose 2-agent level has one agent at a tenth of the other's
    steps in every repeat."""
    agent_records(tmp_path, "agents", AGENTS)
    for path in sorted(tmp_path.glob("*.json"))[3:6]:
        run_id = json.loads(path.read_text())["run_id"]
        raw = tmp_path / f"{run_id}-agent" / "r0-steady.json"
        rewrite_raw(raw, {"agent_ops": [5400, 540]})
    out = tmp_path / "out"
    with built_runs() as runs:
        run_report(["report", str(tmp_path), *policy(tmp_path)], out)
    return _outputs(out, runs)


def _blind_at_two(o: dict[str, Any]) -> None:
    """Two agents cannot fail the slowest-agent test, so it reads `n/a: 2 agents`
    with no ratio in the summary, the CSV, and the cell, never a passing 1.0."""
    (row,) = o["summary"]["agent_scaling"]
    two = row["levels"][1]
    assert (two["level"], two["slowest_ratio"], two["slowest_note"]) == (
        2,
        None,
        "n/a: 2 agents",
    )
    (exported,) = o["agent_scaling"]
    assert "n/a: 2 agents" in exported["levels"]
    cell = next(
        c
        for c in o["summary"]["cells"]
        if c["phase"] == "steady" and c["agents_per_node"] == 2
    )
    assert cell["slowest_agent_ratio"] is None


BOARDS = {"swarm.board": (3, {"boards": 1}), "coord.visibility": (4, {})}
"""Rank count and params of each poll scenario's fixture: in both, the last two
ranks read, the ranks from `boards` on and the partners of the cross-node pairs."""


def _board(scenario: str, blank: bool) -> Any:
    """Three repeats of a `scenario` visibility phase of `BOARDS` ranks, one per
    node, whose two readers each write a raw doc of 100 polls; the last reader's
    has 7 timeouts. With `blank`, the first repeat lacks the last reader's doc."""
    world, params = BOARDS[scenario]

    def build(tmp_path: Path) -> dict[str, Any]:
        from test_summary import poll_doc

        for i in range(3):
            start = T0 + timedelta(minutes=i)
            run_id = f"{scenario}-{start:%Y%m%dT%H%M%SZ}-00000000"
            (tmp_path / f"{run_id}-raw").mkdir()
            files = []
            for rank, doc in (
                (world - 2, poll_doc(100, 0, {10: 100})),
                (world - 1, poll_doc(100, 7, {12: 93})),
            ):
                if blank and (i, rank) == (0, world - 1):
                    continue
                raw = json.dumps(doc).encode()
                path = f"{run_id}-raw/r{rank}-visibility.json"
                (tmp_path / path).write_bytes(raw)
                files.append(
                    SideFile(
                        path=path, kind="raw", sha256=hashlib.sha256(raw).hexdigest()
                    )
                )
            phase = make_phase(
                [(n, SECOND, 0, 1) for n in range(world)], name="visibility"
            )
            r = make_record(
                phase, scenario=scenario, params=params, started_at=start
            ).model_copy(update={"side_files": files})
            (tmp_path / f"{run_id}.json").write_text(r.model_dump_json())
        out = tmp_path / "out"
        with built_runs() as runs:
            run_report(["report", str(tmp_path)], out)
        return _outputs(out, runs)

    return build


POLLS = ("polls", "timeouts", "delay_p50_ns", "reader_nodes")


def _readers(expected: list[Any], caveats: list[str]) -> Any:
    """The poll cell's pooled fields `POLLS` and its caveats, in the summary and
    the CSV."""

    def check(o: dict[str, Any]) -> None:
        (cell,) = o["summary"]["cells"]
        assert ([cell[k] for k in POLLS], cell["caveats"]) == (expected, caveats)
        (exported,) = o["cells"]
        assert exported["polls"] == ("" if expected[0] is None else str(expected[0]))
        for c in caveats:
            assert c in o["explorer"]

    return check


def _cpu_runs(half: str) -> Any:
    """Runs `full` and `half` of one 8-agent `agent.session` cell, `full` on an 8-CPU
    quota and `half` on 4 CPUs: `read`, its own cgroup only, or `unread`, or on
    the same 8-CPU quota with `equal`."""

    def write(root: Path, minute: int, steps: int, cpu: dict[str, Any]) -> None:
        root.mkdir()
        for i in range(3):
            start = T0 + timedelta(minutes=minute + i)
            run_id = f"agent.session-{start:%Y%m%dT%H%M%SZ}-00000000"
            (root / f"{run_id}-agent").mkdir()
            doc = agent_doc([steps // 8] * 8)
            raw = json.dumps({**doc, "cpu": doc["cpu"] | cpu}).encode()
            path = f"{run_id}-agent/r0-steady.json"
            (root / path).write_bytes(raw)
            phase = make_phase(
                [(0, 60 * SECOND, 0, steps)], name="steady", started_at=start
            )
            r = make_record(
                phase,
                scenario="agent.session",
                params={"agents_per_rank": 8, "iterations": 30000},
                started_at=start,
            ).model_copy(
                update={
                    "side_files": [
                        SideFile(
                            path=path,
                            kind="raw",
                            sha256=hashlib.sha256(raw).hexdigest(),
                        )
                    ]
                }
            )
            (root / f"{run_id}.json").write_text(r.model_dump_json())

    def build(tmp_path: Path) -> dict[str, Any]:
        write(tmp_path / "full", 0, 2700 * 8, {"cpu_max": QUOTA_8})
        cpu: dict[str, Any] = {"cpu_max": {"quota_us": 400_000, "period_us": 100_000}}
        if half == "own cgroup":
            cpu["cpu_max_ancestors"] = [None]
        if half == "unread":
            cpu["cpu_max"] = None
        if half == "equal":
            cpu["cpu_max"] = QUOTA_8
        write(tmp_path / "half", 10, 1500 * 8, cpu)
        out = tmp_path / "out"
        argv = ["report", "--run", f"full={tmp_path / 'full'}"]
        argv += ["--run", f"half={tmp_path / 'half'}"]
        with built_runs() as runs:
            run_report(argv, out)
        return _outputs(out, runs)

    return build


def _cpu_check(confound: str) -> Any:
    """The CPU check's rate comparison carries `confound`, in the CSV and in the
    register, and counts as clean in the comparisons gate only without one."""

    def check(o: dict[str, Any]) -> None:
        assert _rate_confounds(o) == confound
        assert _side_confounds(o) == [confound or "-"]
        gate = next(
            g for g in o["summary"]["gates"] if g["gate"].startswith("comparisons")
        )
        assert (gate["passed"], gate["total"]) == (0 if confound else 1, 1)
        found = [
            f["detail"]
            for f in o["summary"]["findings"]
            if f["kind"] == "confounded comparison"
        ]
        hint = HINT if confound == "effective_cpus unknown" else ""
        assert found == (
            [f"agent.session ranks=1 steady: differ in {confound}{hint}"]
            if confound
            else []
        )

    return check


def _no_floor_p99(o: dict[str, Any]) -> None:
    """A cell with a repeat under the p99 floor holds no p99 and pairs none."""
    cells = {
        c["target_label"]: c["latency_p99_ns"]
        for c in o["summary"]["cells"]
        if c["direction"] == "all"
    }
    assert cells["ext4:/mnt/a"] is None
    assert cells["xfs:/mnt/b"] is not None
    assert not any(r["metric"] == "latency_p99_ns" for r in o["comparisons"])


def _no_floor_p999(o: dict[str, Any]) -> None:
    """A cell with a repeat under the p99.9 floor holds no p99.9 in the summary or
    the CSV, so the one repeat's long tail raises no `tail stall`."""
    cells = {
        c["target_label"]: c["latency_p999_ns"]
        for c in o["summary"]["cells"]
        if c["direction"] == "all"
    }
    assert cells["ext4:/mnt/a"] is None
    assert cells["xfs:/mnt/b"] is not None
    exported = {c["target_label"]: c["latency_p999_ns.median"] for c in o["cells"]}
    assert exported["ext4:/mnt/a"] == ""
    assert not any(f["kind"] == "tail stall" for f in o["summary"]["findings"])


FACT_REASONS = {
    "missing": "not recorded",
    "empty": "not recorded",
    "null-field": "not readable",
    "short": "not recorded",
    "duplicate": "not recorded",
}


EVERY_GAP = [
    ("facts complete", _facts("complete", "both"), _clean),
    ("facts complete on arm64", _arm64, _clean),
    *[
        (f"facts {v} on {side}", _facts(v, side), _facts_gap(v))
        for v in FACTS
        for side in ("both", "one")
    ],
    ("stops differ", _stops, _unclean("stop differs: duration vs work cap")),
    ("sweep healthy", _sweep(None), _full_sweep),
    ("raw rank missing", _sweep("rank-missing"), _hollow_level_2("missing raw rank 1")),
    ("agent missing", _sweep("agent-missing"), _hollow_level_2("missing raw rank 1")),
    ("middle level failed", _sweep("level-failed"), _hollow_level_2(None)),
    ("cpu.max unread", _sweep("cpu-unread"), _unknown_allocation),
    ("cpu.max unread in one repeat", _sweep("cpu-unread-one"), _unknown_allocation),
    ("cgroup namespace", _sweep("cgroupns"), _own_cgroup_only),
    ("cpu controller off", _sweep("cpu-controller-off"), _known_allocation),
    ("promise broken at level 2", _sweep("violated"), _failed_level_2),
    ("two agents", _two_agents, _blind_at_two),
    *[
        (f"{s} readers complete", _board(s, False), _readers([600, 21, 10, 2], []))
        for s in BOARDS
    ],
    *[
        (
            f"{s} reader doc missing",
            _board(s, True),
            _readers([None] * 4, [f"missing raw rank {BOARDS[s][0] - 1}"]),
        )
        for s in BOARDS
    ],
    (
        "cpu allocations read",
        _cpu_runs("read"),
        _cpu_check("effective_cpus differs: 4 vs 8"),
    ),
    ("cpu allocations equal", _cpu_runs("equal"), _cpu_check("")),
    *[
        (
            f"cpu allocation {half}",
            _cpu_runs(half),
            _cpu_check("effective_cpus unknown"),
        )
        for half in ("own cgroup", "unread")
    ],
    ("repeat under floor", _floor, _no_floor_p99),
    ("repeat under p99.9 floor", _floor_p999, _no_floor_p999),
]


@pytest.mark.parametrize(
    ("build", "check"),
    [(b, c) for _, b, c in EVERY_GAP],
    ids=[n for n, *_ in EVERY_GAP],
)
def test_every_consumer_keeps_the_gap(tmp_path: Path, build: Any, check: Any) -> None:
    """From one healthy fixture per evidence kind, blank one item, run `prism
    report --out`, which exits 0, and check the rule at each public output: the
    summary, the CSV export, the graphs page's overview, and the explorer."""
    check(build(tmp_path))


QUOTA_1 = {"quota_us": 100_000, "period_us": 100_000}
ALLOCATION_B: dict[str, tuple[dict[str, Any] | None, list[Any], str, list[str]]] = {
    "complete": (QUOTA_64, [NO_QUOTA], "nfs4", []),
    "cpu_max null": (None, [NO_QUOTA], "nfs4", ["effective_cpus unknown"]),
    "ancestor null": (QUOTA_64, [None], "nfs4", ["effective_cpus unknown"]),
    "ancestor null, unthrottled": (
        QUOTA_64,
        [None],
        "nfs4",
        ["effective_cpus unknown"],
    ),
    "quota 1": (QUOTA_1, [NO_QUOTA], "nfs4", ["effective_cpus differs: 64 vs 1"]),
    "quota 1 on xfs": (
        QUOTA_1,
        [NO_QUOTA],
        "xfs",
        ["effective_cpus differs: 64 vs 1", "fs_type"],
    ),
}
"""Side b's `cpu_max`, its ancestors' quotas, its `fs_type`, and the confounds of
the comparison row, by variant. Under `unthrottled` every rank of both sides
gained no `cpu.stat.local` throttled time."""


@pytest.mark.parametrize("variant", list(ALLOCATION_B))
def test_unknown_or_differing_allocation_never_passes_a_plan(
    tmp_path: Path, variant: str
) -> None:
    """An `agent.session` `baseline_target` criterion on identical clients, side a
    on a 64-CPU quota: when side b's ranks did not read their `cpu.max`, or an
    ancestor's, its allocation is unknown, also when no rank was throttled,
    and on a 1-CPU quota it differs, so
    `evaluate` reads the same confound as the comparison row, the plan is
    inconclusive, and the report exits 5. An unknown allocation's reason and
    finding say how to make the comparison decidable. The register names the
    client confound even beside an `fs_type` one. With 64 CPUs on both sides the criterion
    passes."""
    plan_doc = {
        "schema": "prism.plan/v1",
        "name": "alloc",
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
                "value": 1.0,
                "unit": "ratio",
                "baseline_target": "b",
            }
        ],
    }
    (tmp_path / "plan.json").write_text(json.dumps(plan_doc))
    recs = tmp_path / "records"
    recs.mkdir()
    for i, p in enumerate(expand(QualificationPlan.model_validate(plan_doc))):
        start = T0 + timedelta(minutes=i)
        run_id = f"agent.session-{start:%Y%m%dT%H%M%SZ}-0000000{i}"
        steps = (2700 if p.target == "a" else 2600) * 8
        cpu_max, ancestors, fs_type, _ = ALLOCATION_B[
            "complete" if p.target == "a" else variant
        ]
        doc = agent_doc([steps // 8] * 8, cpu_max)
        doc["cpu"]["cpu_max_ancestors"] = ancestors
        if variant.endswith("unthrottled"):
            doc["cpu"]["throttled_local_us"] = 0
        raw = json.dumps(doc).encode()
        path = f"{run_id}-agent/r0-steady.json"
        (recs / f"{run_id}-agent").mkdir()
        (recs / path).write_bytes(raw)
        phase = make_phase([(0, 60 * SECOND, 0, steps)], name="steady")
        r = make_record(
            phase,
            scenario="agent.session",
            job_id=p.spec.job_id,
            run_id=run_id,
            params={"agents_per_rank": 8, "iterations": 30000},
            started_at=start,
            path=f"/mnt/{p.target}",
            fs_type=fs_type,
        )
        side = SideFile(path=path, kind="raw", sha256=hashlib.sha256(raw).hexdigest())
        r = r.model_copy(update={"side_files": [side]})
        (recs / f"{run_id}.json").write_text(r.model_dump_json())
    argv = [
        "report",
        "--plan",
        str(tmp_path / "plan.json"),
        "--out",
        str(tmp_path / "out"),
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        code = main([*argv, *map(str, sorted(recs.glob("*.json")))])
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    (criterion,) = summary["criteria"]
    got = (code, summary["verdict"], criterion["verdict"], criterion["reason"])
    confounds = ALLOCATION_B[variant][3]
    (row,) = [c for c in summary["comparisons"] if c["metric"] == "ops_per_s"]
    assert row["confounds"] == confounds
    found = [
        f["detail"] for f in summary["findings"] if f["kind"] == "confounded comparison"
    ]
    if variant == "complete":
        assert got == (0, "pass", "pass", None)
        assert criterion["observed"] == 1.0384615384615383
        assert found == []
        return
    hint = HINT if confounds[0] == "effective_cpus unknown" else ""
    if "fs_type" in confounds:
        reason = "confounded mount options: fs_type"
    else:
        reason = f"confounded clients: {confounds[0]}{hint}"
    assert got == (5, "inconclusive", "inconclusive", reason)
    assert criterion["observed"] is None
    assert found == [f"agent.session ranks=1 steady: differ in {confounds[0]}{hint}"]


@pytest.mark.parametrize(
    ("c_quota", "c_ancestors", "found"),
    [
        (QUOTA_8, [NO_QUOTA], []),
        (
            {"quota_us": 400_000, "period_us": 100_000},
            [NO_QUOTA],
            ["effective_cpus differs: 4 vs 8"],
        ),
        (QUOTA_8, [QUOTA_8, None], ["effective_cpus unknown"]),
    ],
    ids=["equal", "differ", "hidden"],
)
def test_known_allocations_compare_as_the_summary_does(
    c_quota: dict[str, Any], c_ancestors: list[Any], found: list[str]
) -> None:
    """Three agent.session systems on the same client facts, every quota read, a
    and b on 8 CPUs: c on 8 CPUs compares clean, and c on 4 names
    `effective_cpus differs: 4 vs 8`, in the a|c `comparisons` row's view and in b beside
    c, which no row joins. c inside a cgroup namespace, at most 8 CPUs, names
    `effective_cpus unknown` in both."""
    phases = "startup steady"
    records = [
        r
        for x, ns in (("a", SECOND), ("b", 2 * SECOND), ("c", 4 * SECOND))
        for r in facts_arm(x, "EPYC", 64, "6.9", ns, "agent.session", phases)
    ]
    records = [
        r.model_copy(update={"params": {**r.params, "iterations": 30000}})
        for r in records
    ]
    raws = {
        r.run_id: {
            "steady": [agent_doc([100], c_quota if r.run_id[0] == "c" else QUOTA_8)]
        }
        for r in records
    }
    for r in records:
        if r.run_id[0] == "c":
            raws[r.run_id]["steady"][0]["cpu"]["cpu_max_ancestors"] = c_ancestors
    s = build_summary(records, runs={r.run_id: r.run_id[0] for r in records}, raws=raws)
    runs = build_explorer(s, {r.run_id + ".json": r for r in records})
    view = graphs_page.graphs_view(runs, s, "t")
    sel = view.overview.selections["agent.session:steady"]['["1r·1n",[]]'].row
    ac, bc = view_of(sel, "a", "c"), view_of(sel, "b", "c")
    assert ac is not None and bc is not None
    assert (ac["confounds"], bc["confounds"]) == (found, found)


def test_run_page_reads_scaling_as_the_summary_does(tmp_path: Path) -> None:
    """Level 2 of a nodes sweep misses rank 1's raw file in every repeat: the
    summary stops at 1, and the run page draws level 2 hollow, leads with the
    summary's verdict, and makes no scaling call from the one solid point."""
    records: list[RunRecord] = []
    raws: dict[str, dict[str, list[Any]]] = {}
    for nodes, rate in [(1, 100), (2, 190)]:
        for _ in range(3):
            p = make_phase(
                [(n, 60 * SECOND, 0, rate * 60 // nodes) for n in range(nodes)],
                name="steady",
            )
            r = make_record(
                p,
                scenario="agent.session",
                params={"agents_per_rank": 4, "iterations": 30000, "duration_s": 60},
                started_at=T0 + timedelta(minutes=len(records)),
            )
            records.append(r)
            ops = [rate * 60 // nodes // 4] * 4
            docs: list[Any] = [{"agent_ops": ops, "cpu": proved(CPU_64)}] * nodes
            raws[r.run_id] = {"steady": docs[:1] + [None] * (nodes - 1)}
    s = build_summary(records, raws=raws)
    view = run_view(build_explorer(s, {r.run_id: r for r in records})[0])
    (b,) = view.benchmarks
    assert [pt.solid for part in b.parts for pt in part.points] == [True, False]
    assert b.answers == [
        (
            "agent.session: held on ext4:/mnt/fixture: closed-loop synthetic step · "
            "think 0 · 1,000 files · 64 MiB · private · peer reads 4 · 1 rank/node · "
            "effective CPUs 64"
        ),
        (
            "agent.session: slowdown rule: nodes on ext4:/mnt/fixture: unknown "
            "beyond 1 at 64 CPUs per rank; "
            "levels 1 "
            "pass (efficiency 1, p99 ratio 1, slowest ratio 1, effective_cpus 64); "
            "2 hollow (0 of 3 repeats count)"
        ),
        (
            "agent.session: goes from 100 steps/s at 1 to 190 steps/s at 2 ranks, "
            "with no scaling call because 1 of 2 points is hollow, op latency p99 "
            "10.0 ms against p50 10.0 ms (1.00x) at ranks 1, nodes 1"
        ),
    ]


def test_agents_per_node_reaches_every_view(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The agents-per-node verdict reads the same in the run page's lead answer,
    the text report, `report --json`, the evidence page, and the graphs page."""
    agent_records(tmp_path, "agents", {1: 100, 2: 200, 4: 250, 8: 300, 16: 320})
    records = sorted(str(p) for p in tmp_path.glob("*.json"))
    answer = (
        "agents per node on ext4:/mnt/fixture: between 2 and 4 agents/node at 64 CPUs per rank; "
        "levels "
        "1 pass (efficiency 1, p99 ratio 1, slowest ratio n/a: 1 agent, "
        "effective_cpus 64); "
        "2 pass (efficiency 1, p99 ratio 0.5, slowest ratio n/a: 2 agents, "
        "effective_cpus 64); "
        "4 fail (efficiency 0.625, p99 ratio 0.4, slowest ratio 1, effective_cpus 64); "
        "8 fail (efficiency 0.375, p99 ratio 0.333, slowest ratio 1, "
        "effective_cpus 64); "
        "16 fail (efficiency 0.2, p99 ratio 0.312, slowest ratio 1, effective_cpus 64)"
    )
    records += policy(tmp_path)
    assert main(["report", *records]) == 0
    text = capsys.readouterr().out
    assert main(["report", *records, "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    out = tmp_path / "out"
    with built_runs() as runs:
        assert main(["report", *records, "--out", str(out)]) == 0
    capsys.readouterr()
    (run,) = [run_view(r) for r in runs]
    agent_answers = [a for b in run.benchmarks for a in b.answers if "agent" in a]
    assert agent_answers[:2] == [
        (
            "agent.session: held on ext4:/mnt/fixture: closed-loop synthetic step · "
            "think 0 · 1,000 files · 64 MiB · private · peer reads 4 · 1 rank/node · "
            "effective CPUs 64"
        ),
        f"agent.session: slowdown rule: {answer}",
    ]
    assert f"  agent.session: slowdown rule: {answer}\n" in text
    assert [a["text"] for a in doc["agent_scaling"]] == [
        "between 2 and 4 agents/node at 64 CPUs per rank"
    ]
    assert escape(answer) in (out / "evidence.html").read_text()
    graphs = (out / "explorer" / "graphs.html").read_text()
    assert json.dumps(answer)[1:-1].replace("<", "\\u003c") in graphs


SWEEP_PLAN = """
schema: prism.plan/v1
name: sweep
intent: agents per node
targets: {fs: /mnt/fixture}
defaults: {repeat: 3}
jobs:
  - name: node
    scenario: agent.session
    target: fs
    params: {iterations: 30000}
    matrix: {ranks: [1], agents_per_rank: [1, 2, 4, 8]}
"""


def planned_sweep(
    lost: int,
) -> tuple[QualificationPlan, list[RunRecord], dict[str, Any]]:
    """The records and raw docs of `SWEEP_PLAN` at 45 steps/s per agent, all on
    `CPU_64` with readings that prove it held, where every repeat of level
    `lost` left no record."""
    plan = QualificationPlan.model_validate(yaml.safe_load(SWEEP_PLAN))
    records, raws = [], {}
    for i, pj in enumerate(expand(plan, None, require_paths=False)):
        level = pj.spec.params["agents_per_rank"]
        if level == lost:
            continue
        start = T0 + timedelta(minutes=i)
        steps = 45 * level * 60
        phase = make_phase(
            [(0, 60 * SECOND, 0, steps)], name="steady", started_at=start
        )
        r = make_record(
            phase,
            scenario="agent.session",
            params=pj.spec.params,
            job_id=pj.spec.job_id,
            started_at=start,
        )
        records.append(r)
        raws[r.run_id] = {
            "steady": [{"agent_ops": [steps // level] * level, "cpu": proved(CPU_64)}]
        }
    return plan, records, raws


@pytest.mark.parametrize(
    ("lost", "text", "hollow", "unplanned"),
    [
        (
            4,
            "unknown beyond 2 at 64 CPUs per rank",
            "4 hollow (0 of 3 repeats count, 3 no record)",
            (
                "at least 8 agents/node (highest level tested; 16 not run)"
                " at 64 CPUs per rank"
            ),
        ),
        (
            8,
            "unknown beyond 4 at 64 CPUs per rank",
            "8 hollow (0 of 3 repeats count, 3 no record)",
            (
                "at least 4 agents/node (highest level tested; 8 not run)"
                " at 64 CPUs per rank"
            ),
        ),
    ],
)
def test_planned_level_without_record_stops_the_scan(
    lost: int, text: str, hollow: str, unplanned: str
) -> None:
    """A planned sweep level whose jobs left no record at all, as a time limit,
    an OOM kill, or a rank lost before the run id leaves, is unknown evidence:
    under the plan it stays in the sweep as a hollow level and the scan stops
    there, and without the plan nothing tells the sweep it was planned."""
    plan, records, raws = planned_sweep(lost)
    s = build_summary(records, plan=plan, raws=raws)
    (a,) = s.agent_scaling
    assert len(s.missing_jobs) == 3
    assert a.text == text
    assert [
        (lv.level, lv.verdict, lv.repeats, lv.ok_repeats, lv.unrecorded, lv.cell)
        for lv in a.levels
        if lv.level == lost
    ] == [(lost, "hollow", 3, 0, 3, None)]
    assert hollow in scaling_answer(a)
    (b,) = build_summary(records, raws=raws).agent_scaling
    assert (b.text, [lv.level for lv in b.levels if lv.level == lost]) == (
        unplanned,
        [],
    )


def test_planned_level_1_without_record_leaves_the_sweep_unjudged() -> None:
    """A partial campaign that ran levels 2, 4, and 8 of a planned sweep but not
    level 1 has no reference: the sweep reports that it cannot be judged, with
    level 1 hollow and no held line, and does not crash on the level 1 cell
    that no record names."""
    plan, records, raws = planned_sweep(1)
    (a,) = build_summary(records, plan=plan, raws=raws).agent_scaling
    assert (a.text, a.target_label, a.run_name, a.held) == (
        "no reference: fewer than 3 ok repeats at level 1",
        "fs",
        None,
        None,
    )
    assert [
        (lv.level, lv.verdict, lv.ok_repeats, lv.unrecorded, lv.cell is None)
        for lv in a.levels
    ] == [
        (1, "hollow", 0, 3, True),
        (2, "hollow", 3, 0, False),
        (4, "hollow", 3, 0, False),
        (8, "hollow", 3, 0, False),
    ]


CPU_1 = CPU_64 | {"cpu_max": {"quota_us": 100000, "period_us": 100000}}
CPU_32 = CPU_64 | {"allowed_cpus": 32}


@pytest.mark.parametrize(
    ("change", "text", "detail"),
    [
        (
            None,
            (
                "at least 4 agents/node (highest level tested; 8 not run)"
                " at 64 CPUs per rank"
            ),
            None,
        ),
        (
            "quota-at-4",
            (
                "unknown beyond 2 at 64 CPUs per rank; "
                "confounded at 4: effective_cpus differs (64 vs 1)"
            ),
            "at 4 effective_cpus differs (64 vs 1)",
        ),
        (
            "cpu-model-at-4",
            (
                "unknown beyond 2 at 64 CPUs per rank; "
                "confounded at 4: agent client differs: node_facts.cpu_model, "
                "node_facts.cpus"
            ),
            "at 4 agent client differs: node_facts.cpu_model, node_facts.cpus",
        ),
        (
            "facts-unread-at-2",
            (
                "unknown beyond 1 at 64 CPUs per rank; "
                "confounded at 2: agent client differs: node_facts incomplete, "
                "node_facts.cpu_model, node_facts.cpus, node_facts.kernel"
            ),
            (
                "at 2 agent client differs: node_facts incomplete, "
                "node_facts.cpu_model, node_facts.cpus, node_facts.kernel"
            ),
        ),
        (
            "cpu-unread-at-1",
            (
                "confounded at 1: allocation unproved: effective_cpus not "
                f"recorded{SWEEP_HINT}"
            ),
            (
                "at 1 allocation unproved: effective_cpus not recorded; at 2 "
                "allocation unproved: level 1 effective_cpus not recorded; at 4 "
                f"allocation unproved: level 1 effective_cpus not recorded{SWEEP_HINT}"
            ),
        ),
        (
            "level-1-cpu-models-differ",
            "confounded at 1: client facts differ (cpu_model)",
            (
                "at 1 client facts differ (cpu_model); at 2 agent client differs: "
                "node_facts.cpu_model; at 4 agent client differs: node_facts.cpu_model"
            ),
        ),
        (
            "level-1-repeats-differ",
            "confounded at 1: effective_cpus differs (32 + 64)",
            (
                "at 1 effective_cpus differs (32 + 64); at 2 allocation unproved: "
                "level 1 effective_cpus differs (32 + 64); at 4 allocation "
                f"unproved: level 1 effective_cpus differs (32 + 64){SWEEP_HINT}"
            ),
        ),
    ],
)
def test_sweep_levels_on_other_allocations_state_no_frontier(
    change: str | None, text: str, detail: str | None
) -> None:
    """Levels of one sweep that ran with different CPU allocations or on other
    clients, or whose allocation or client facts are unknown, do not compare:
    the scan stops before such a level, the level names why, its answer gives
    its effective_cpus, and the register and the evidence page get a confounded
    sweep, not a confounded comparison. A level 1 whose allocation is unproved
    or mixed confounds each level above it too. Each rank's readings prove its
    allocation held."""
    records: list[RunRecord] = []
    raws: dict[str, dict[str, list[Any]]] = {}
    for level, rate in AGENTS.items():
        for i in range(3):
            start = T0 + timedelta(minutes=len(records))
            steps = rate * 60
            phase = make_phase(
                [(0, 60 * SECOND, 0, steps)], name="steady", started_at=start
            )
            r = make_record(
                phase,
                scenario="agent.session",
                params={"agents_per_rank": level, "iterations": 30000},
                started_at=start,
            )
            cpu: dict[str, Any] | None = proved(CPU_64)
            if (change, level) == ("quota-at-4", 4):
                cpu = proved(CPU_1)
            if (change, level) == ("cpu-unread-at-1", 1):
                cpu = None
            if (change, level, i) == ("level-1-repeats-differ", 1, 0):
                cpu = proved(CPU_32)
            if (change, level) == ("cpu-model-at-4", 4):
                r = r.model_copy(
                    update={
                        "node_facts": [
                            f.model_copy(update={"cpu_model": "other", "cpus": 8})
                            for f in r.node_facts or []
                        ]
                    }
                )
            if (change, level, i) == ("level-1-cpu-models-differ", 1, 0):
                r = r.model_copy(
                    update={
                        "node_facts": [
                            f.model_copy(update={"cpu_model": "other"})
                            for f in r.node_facts or []
                        ]
                    }
                )
            if (change, level) == ("facts-unread-at-2", 2):
                r = r.model_copy(update={"node_facts": None})
            doc: dict[str, Any] = {"agent_ops": [steps // level] * level}
            if cpu is not None:
                doc["cpu"] = cpu
            records.append(r)
            raws[r.run_id] = {"steady": [doc]}
    s = build_summary(records, raws=raws)
    (a,) = s.agent_scaling
    assert a.text == text
    assert [f for f in s.findings if f.kind == "confounded comparison"] == []
    found = [f for f in s.findings if f.kind == "confounded sweep"]
    if detail is None:
        assert found == []
        assert "effective_cpus 64" in scaling_answer(a)
        return
    (f,) = found
    assert f.title == (
        "1 sweep stopped at a level that does not compare with level 1 on "
        "ext4:/mnt/fixture"
    )
    assert f.consequence == (
        "A level's CPU allocation is not proved, or differs from level 1's or "
        "between level 1's repeats, level 1's client facts differ between its "
        "repeats or are incomplete, or the level's records differ from level 1's "
        "in their mounts, clients, tool binaries, or stops, or pair them "
        "otherwise, so the sweep's frontier says nothing about that level or the "
        "levels above it."
    )
    assert f.detail.endswith(f": {detail}")
    assert f.title in render_evidence(s)
    first = detail.removesuffix(SWEEP_HINT).split("; ")[0]
    assert f"confounded: {first.split(' ', 2)[2]}" in scaling_answer(a)


def produced_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tree: str,
    local: tuple[str, str] | None,
) -> dict[str, Any]:
    """The steady `cpu` doc that the `agent.session` producer writes for a rank on
    112 allowed CPUs in a fake cgroup tree: `host`, the task cgroup `job/step`
    under a 64-CPU quota on `job` below the host's root cgroup, `host unread`,
    the same with neither `cpu.max` nor `cgroup.controllers` readable on `job`,
    or `ns`, the cgroup `task_0` below the root of a cgroup namespace, each
    reading `max`. `local` holds the rank's `cpu.stat.local` before and after
    the steady phase, the file absent when None."""
    root = tmp_path / "root"
    cgroup = root / "sys/fs/cgroup"
    leaf = cgroup / ("task_0" if tree == "ns" else "job/step")
    leaf.mkdir(parents=True)
    (leaf / "cpu.max").write_text("max 100000\n")
    for name in ("cgroup.procs", "cgroup.threads"):
        (leaf / name).write_text(f"{os.getpid()}\n")
    if tree == "host":
        (cgroup / "job/cpu.max").write_text("6400000 100000\n")
    elif tree == "ns":
        (cgroup / "cgroup.type").write_text("domain\n")
        (cgroup / "cpu.max").write_text("max 100000\n")
    (root / "proc/self").mkdir(parents=True)
    (root / "proc/self/cgroup").write_text(f"0::/{leaf.relative_to(cgroup)}\n")
    stat = leaf / "cpu.stat.local"
    if local is not None:
        stat.write_text(local[0])

    def change() -> None:
        if local is not None:
            stat.write_text(local[1])

    monkeypatch.setattr(clientstats, "ROOT", root)
    monkeypatch.setattr(cpu, "allowed_cpus", lambda: set(range(112)))
    params = agent.AgentSessionParams.model_validate(PARAMS)
    scenario, ctx = set_up(tmp_path, params)
    run_phase(scenario, ctx, params, "startup")
    run_phase(scenario, ctx, params, "steady", during=change)
    doc: dict[str, Any] = ctx.raw_docs["steady"]["cpu"]
    return doc


OLD_CPU = {"busy_pct": 9.4, "cpus": 112, "allowed_cpus": 112, "cpu_max": NO_QUOTA}
"""The steady `cpu` doc of a build that read no ancestor and no cgroup line."""
BOUND_112 = "at most 112 CPUs (configured allocation hidden above the namespace root)"
HIDDEN_112 = f"effective_cpus {BOUND_112}"
LEVEL_2 = "2 pass (efficiency 1, p99 ratio 1, slowest ratio 1, effective_cpus "
ANCESTOR = "effective_cpus ancestor not read"
OWN = "effective_cpus own cgroup only"


def withheld(gap: str) -> str:
    """The text of a sweep whose level 2 allocation is unproved for `gap`."""
    return (
        "unknown beyond 1 at 64 CPUs per rank; confounded at 2: "
        f"allocation unproved: {gap}{SWEEP_HINT}"
    )


def hidden_level(us: str) -> str:
    """The level 2 answer of a sweep whose level 2 allocation is hidden."""
    return (
        f"{LEVEL_2}{BOUND_112}, throttled_local_us {us}, "
        f"confounded: allocation unproved: {HIDDEN_112})"
    )


CGROUP_CASES: dict[str, tuple[Any, ...]] = {
    "ancestor quota read": (
        "host",
        ("throttled_usec 500\n", "throttled_usec 500\n"),
        ((64.0,), None),
        ("0::/job/step", False),
        ([], 0, "0.0"),
        "at least 4 nodes (highest level tested; 8 not run) at 64 CPUs per rank",
        f"{LEVEL_2}64)",
    ),
    "namespace, no throttling": (
        "ns",
        ("throttled_usec 500\n", "throttled_usec 500\n"),
        (None, 112.0),
        ("0::/task_0", True),
        ([HIDDEN_112], 0, "0.0"),
        withheld(HIDDEN_112),
        hidden_level("0"),
    ),
    "namespace, throttled": (
        "ns",
        ("throttled_usec 500\n", "throttled_usec 2000\n"),
        (None, 112.0),
        ("0::/task_0", True),
        ([HIDDEN_112], 1500, "1500.0"),
        withheld(HIDDEN_112),
        hidden_level("1500"),
    ),
    "namespace, cpu.stat.local missing": (
        "ns",
        None,
        (None, 112.0),
        ("0::/task_0", True),
        ([HIDDEN_112], None, ""),
        withheld(HIDDEN_112),
        hidden_level("not read"),
    ),
    "host, ancestor unread": (
        "host unread",
        ("throttled_usec 500\n", "throttled_usec 500\n"),
        (None, None),
        ("0::/job/step", False),
        ([ANCESTOR], 0, "0.0"),
        withheld(ANCESTOR),
        f"{LEVEL_2}unknown, confounded: allocation unproved: {ANCESTOR})",
    ),
    "namespace, build without cgroup_ns_root": (
        {**OLD_CPU, "cpu_max_ancestors": [NO_QUOTA, None]},
        None,
        (None, 112.0),
        (None, None),
        ([HIDDEN_112], None, ""),
        withheld(HIDDEN_112),
        hidden_level("not read"),
    ),
    "older build": (
        OLD_CPU,
        None,
        (None, None),
        (None, None),
        ([OWN], None, ""),
        withheld(OWN),
        f"{LEVEL_2}unknown, confounded: allocation unproved: {OWN})",
    ),
}
"""By case: the fake cgroup tree, or the `cpu` doc of an older build, which
recorded no cgroup line and either no ancestor or ancestors ending with null;
the rank's `cpu.stat.local` texts; then what each
consumer must show: `known_allocation` and `hidden_bound`, the doc's
`cgroup` and `cgroup_ns_root`, the level 2 cell's `effective_cpus` caveats,
its `throttled_local_us` median, and that median in the CSV, and the sweep's
text and level 2 answer."""


@pytest.mark.parametrize("case", list(CGROUP_CASES))
def test_throttling_never_lifts_a_hidden_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A nodes sweep whose level 2 ranks write the producer's `cpu` doc of one
    fake cgroup tree, levels 1 and 4 on 64 CPUs. Complete ancestor quotas give a
    known allocation and the frontier at 64 CPUs per rank. Inside a cgroup
    namespace the visible bound reads `at most 112 CPUs` in the cell and the
    answer alike, and without readings the allocation stays unproved, so the frontier stops
    before level 2 with the reason and the hint whether `cpu.stat.local` rose,
    stayed at 0, or was not read, and the diagnostic shows beside it. A doc of
    an older build keeps its output, and one that did not record
    `cgroup_ns_root` keeps the bound. On the host, an ancestor whose `cpu.max`
    was not read is named as such, not as a namespace."""
    tree, local, evidence, line, cell_shows, text, level = CGROUP_CASES[case]
    cpu = tree
    if isinstance(tree, str):
        cpu = produced_cpu(tmp_path / "rank", monkeypatch, tree, local)
    assert (known_allocation([{"cpu": cpu}]), hidden_bound([cpu])) == evidence
    assert (cpu.get("cgroup"), cpu.get("cgroup_ns_root")) == line
    records = tmp_path / "records"
    records.mkdir()
    agent_records(records, "nodes", {1: 720, 2: 1440, 4: 2304})
    for path in sorted(records.glob("*.json")):
        record = json.loads(path.read_text())
        if record["ranks"]["num_nodes"] != 2:
            continue
        for raw in sorted((records / f"{record['run_id']}-agent").glob("*.json")):
            rewrite_raw(raw, {**json.loads(raw.read_text()), "cpu": cpu})
        shutil.rmtree(records / "policy" / record["job_id"])
        if None not in cpu.get("cpu_max_ancestors", [None]):
            stable_readings(records / "policy", RunRecord.model_validate(record), cpu)
    run_report(["report", str(records), *policy(records)], tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    (row,) = summary["agent_scaling"]
    cell = next(
        c for c in summary["cells"] if c["phase"] == "steady" and c["num_nodes"] == 2
    )
    caveats = [c for c in cell["caveats"] if c.startswith("effective_cpus")]
    throttled = cell["throttled_local_us"]
    median = None if throttled is None else throttled["median"]
    (exported,) = [
        c
        for c in _read_csv(tmp_path / "out", "cells")
        if c["phase"] == "steady" and c["num_nodes"] == "2"
    ]
    got = (caveats, median, exported["throttled_local_us.median"])
    assert got == cell_shows
    answer = next(
        ln
        for ln in (tmp_path / "out" / "stdout.txt").read_text().splitlines()
        if "nodes on " in ln
    )
    assert row["text"] == text
    assert f"nodes on ext4:/mnt/fixture: {text}; levels " in answer
    assert answer.split("; levels ", 1)[1].split("; ")[1] == level


def test_level_throttled_time_is_the_most_of_its_repeats(tmp_path: Path) -> None:
    """A level whose allocation is hidden in every repeat gives the most throttled
    time of its counted repeats, as a cell gives the most of its ranks, so two
    repeats at 0 never hide a third throttled for 2 s."""
    records = tmp_path / "records"
    records.mkdir()
    agent_records(records, "nodes", {1: 720, 2: 1440, 4: 2304})
    level2 = [
        record
        for path in sorted(records.glob("*.json"))
        if (record := json.loads(path.read_text()))["ranks"]["num_nodes"] == 2
    ]
    for record, us in zip(level2, [0, 0, 2000000], strict=True):
        cpu = {
            **OLD_CPU,
            "cpu_max_ancestors": [NO_QUOTA, None],
            "cgroup_ns_root": True,
            "throttled_local_us": us,
        }
        for raw in sorted((records / f"{record['run_id']}-agent").glob("*.json")):
            rewrite_raw(raw, {**json.loads(raw.read_text()), "cpu": cpu})
        shutil.rmtree(records / "policy" / record["job_id"])
    run_report(["report", str(records), *policy(records)], tmp_path / "out")
    answer = next(
        ln
        for ln in (tmp_path / "out" / "stdout.txt").read_text().splitlines()
        if "nodes on " in ln
    )
    assert answer.split("; levels ", 1)[1].split("; ")[1] == hidden_level("2000000")


V1_160 = {"busy_pct": 4.0, "cpus": 160, "allowed_cpus": 160, "cpu_max": None}
"""A rank on a cgroup v1 host, recorded by a build that read no cgroup v1
quota."""
V1_HIDDEN = {
    "busy_pct": 4.0,
    "cpus": 8,
    "allowed_cpus": 8,
    "cpu_max": {"quota_us": 400_000, "period_us": 100_000},
    "cpu_max_ancestors": [None],
    "cgroup": "4:cpu,cpuacct:/docker/abc",
    "cgroup_ns_root": True,
    "cgroup_layout": "v1",
    "quota_cgroup": "v1",
}
"""A rank in a container that mounts only its own cgroup v1 cgroup, with a
4-CPU quota, whose parents are hidden."""
KNOWN_160 = V1_160 | {"cpu_max": NO_QUOTA, "cpu_max_ancestors": [NO_QUOTA]}
"""A rank on a host whose every cgroup it read, none with a quota."""
_HIDDEN_4 = (
    "effective_cpus at most 4 CPUs "
    "(configured allocation hidden above the namespace root)"
)


@pytest.mark.parametrize(
    ("cpus", "text", "detail"),
    [
        (
            {1: V1_160, 3: V1_160},
            (
                "confounded at 1: allocation unproved: effective_cpus not "
                f"readable{SWEEP_HINT}"
            ),
            (
                "at 1 allocation unproved: effective_cpus not readable; at 2 "
                "allocation unproved: effective_cpus not readable; at 3 allocation "
                "unproved: effective_cpus not readable; at 4 allocation unproved: "
                f"effective_cpus not readable{SWEEP_HINT}"
            ),
        ),
        (
            {1: V1_HIDDEN, 3: V1_HIDDEN},
            f"confounded at 1: allocation unproved: cgroup v1{LAYOUT_HINT}",
            (
                "at 1 allocation unproved: cgroup v1; at 2 allocation unproved: "
                "cgroup v1; at 3 allocation unproved: cgroup v1; at 4 allocation "
                f"unproved: cgroup v1{LAYOUT_HINT}"
            ),
        ),
        (
            {1: proved(KNOWN_160), 3: V1_160},
            (
                "unknown beyond 2 at 160 CPUs per rank; confounded at 3: "
                f"allocation unproved: effective_cpus not readable{SWEEP_HINT}"
            ),
            f"at 3 allocation unproved: effective_cpus not readable{SWEEP_HINT}",
        ),
        (
            {1: proved(KNOWN_160), 3: proved(KNOWN_160)},
            (
                "at least 4 agents/node (highest level tested; 8 not run) "
                "at 160 CPUs per rank"
            ),
            None,
        ),
        (
            {1: KNOWN_160, 3: KNOWN_160},
            f"confounded at 1: allocation stability unproved{SWEEP_HINT}",
            (
                "at 1 allocation stability unproved; at 2 allocation stability "
                "unproved; at 3 allocation stability unproved; at 4 allocation "
                f"stability unproved{SWEEP_HINT}"
            ),
        ),
    ],
    ids=["cgroup-v1-unread", "cgroup-v1-hidden", "unread-at-3", "known", "unstated"],
)
def test_sweep_of_unproved_allocation_states_no_frontier(
    cpus: dict[int, dict[str, Any]], text: str, detail: str | None
) -> None:
    """A sweep of 1 to 4 agents at 100 steps/s each passes every level. Its
    ranks run with `cpus[1]` at every level but 3, which runs with `cpus[3]`.
    Where a rank could not read its quota or its parents are hidden, every
    level saw the same CPUs, yet no frontier spans a level of unproved
    allocation, so the scan stops before the first one with its reason and
    the hint. A rank whose quota is a cgroup v1 limit names that layout, with
    the hint to run where a collector can read the limits. Each level keeps its pass verdict. A sweep whose every rank read
    each cgroup states its frontier at the known allocation when its readings
    prove that allocation held, and none without them."""
    records: list[RunRecord] = []
    raws: dict[str, dict[str, list[Any]]] = {}
    for level in (1, 2, 3, 4):
        for i in range(3):
            start = T0 + timedelta(minutes=len(records))
            steps = 100 * level * 60
            phase = make_phase(
                [(0, 60 * SECOND, 0, steps)], name="steady", started_at=start
            )
            r = make_record(
                phase,
                scenario="agent.session",
                params={"agents_per_rank": level, "iterations": 30000},
                started_at=start,
            )
            records.append(r)
            cpu = cpus[3 if level == 3 else 1]
            raws[r.run_id] = {
                "steady": [{"agent_ops": [steps // level] * level, "cpu": cpu}]
            }
    s = build_summary(records, raws=raws)
    (a,) = s.agent_scaling
    assert a.text == text
    assert [lvl.verdict for lvl in a.levels] == ["pass"] * 4
    found = [
        f.detail.split(": ", 1)[1] for f in s.findings if f.kind == "confounded sweep"
    ]
    assert found == ([] if detail is None else [detail])
