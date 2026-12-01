# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The graphs page's Board, rail, and Overview at different placements, and
the run and job pages' failure and phase details. The tests use synthetic
records and the local gate records."""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from support import fake_dom
from support.catalog_fixtures import MIB, check, graphs_report, rec, repeats, report
from support.fake_dom import job_data
from support.node import needs_node
from support.records import make_phase, make_record, ran_job
from test_agent_cost import NFS, XFS, Runs

from prism_bench.cli import main
from prism_bench.errors import ErrorKind
from prism_bench.plan.expand import expand
from prism_bench.plan.model import QualificationPlan
from prism_bench.record import CacheInfo, ErrorInfo, NodeCounters, Pass, RunRecord
from prism_bench.scenarios import REGISTRY


@pytest.fixture(scope="module")
def failed_board_out(tmp_path_factory: pytest.TempPathFactory) -> Path:
    shared: list[RunRecord] = []
    local: list[RunRecord] = []
    for ranks, nodes, config, misses, records in (
        (4, 2, "digest", 10, shared),
        (4, 2, "size", 20, shared),
        (2, 1, "size", 40, local),
    ):
        counted = check("atomic_replace", True, 1000 + misses, misses).model_copy(
            update={
                "calls": {"stat": 10_000, "open": 1000, "read": 1000},
                "misses": {
                    "stat ENOENT": misses,
                    "open ENOENT": misses // 2,
                    "read ENOENT": 0,
                },
            }
        )
        placement = "cross_node" if nodes == 2 else "same_node"
        phase = make_phase(
            [(rank * nodes // ranks, 10**9, 0, 1000) for rank in range(ranks)],
            name="race",
        )
        records.append(
            make_record(
                phase,
                scenario="swarm.board",
                path="/mnt/shared",
                fs_type="xfs",
                params={"check": config, "placement": placement},
                run_id=f"swarm.board-20260928T120000Z-{misses:08x}",
                status="failed",
                error=ErrorInfo(
                    kind=ErrorKind.VERIFY_MISMATCH, message="atomic_replace", rank=0
                ),
                semantics=(counted,),
            )
        )
    workspace = rec("agent.session", "steady", 1, 1, 1000)
    workspace = workspace.model_copy(
        update={"target": workspace.target.model_copy(update={"fs_type": "xfs"})}
    )
    return report(
        tmp_path_factory.mktemp("failed-board"),
        shared=[
            *shared,
            make_record(
                make_phase(
                    [(0, 10**9, 0, 100)] * 2 + [(1, 10**9, 0, 100)] * 2, name="sleep"
                ),
                scenario="selftest.sleep",
                path="/mnt/shared",
                fs_type="xfs",
            ),
        ],
        single_node=local,
        workspaces=[workspace],
    )


@pytest.fixture(scope="module")
def local_out(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("local") / "out"
    local = Path(__file__).resolve().parents[1] / "fixtures" / "gate-records" / "local"
    assert main(["report", "--run", f"local={local}", "--out", str(root)]) == 0
    return root


@pytest.fixture(scope="module")
def skipped_control_out(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return graphs_report(
        tmp_path_factory.mktemp("skipped-control"),
        a=[
            rec("metadata.create", "create", 8, 2, 1000),
            rec("selftest.sleep", "sleep", 8, 2, 1000, skipped=True),
        ],
    )


def walk(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict) and "tag" in node:
        yield node
        for kid in node["children"]:
            yield from walk(kid)


def text(node: Any) -> str:
    if "tag" not in node:
        return str(node["text"])
    return str(node["text"]) + "".join(text(k) for k in node["children"])


def graphs(out: Path, search: str, element: str) -> list[dict[str, Any]]:
    page = (out / "explorer" / "graphs.html").read_text()
    return list(walk(fake_dom.dom(page, element, search)))


def score_cells(nodes: list[dict[str, Any]], benchmark: str) -> list[list[str]]:
    """Each cell of the scoreboard row of `benchmark` as its value, its second
    line, and that line's tooltip."""
    (row,) = [
        n
        for n in nodes
        if n["tag"] == "tr"
        and n["children"]
        and text(n["children"][0]).startswith(f"{benchmark} ·")
    ]
    out = []
    for td in walk(row):
        if td["tag"] != "td" or "score" not in td["attrs"].get("class", ""):
            continue
        (v,) = [k for k in td["children"] if "v" in k["attrs"].get("class", "")]
        (line,) = [k for k in td["children"] if "l2" in k["attrs"].get("class", "")]
        out.append([text(v), text(line), line["attrs"].get("title", "")])
    return out


def board_census(
    root: Path, query: str
) -> tuple[list[str], list[tuple[str, ...]], list[dict[str, Any]]]:
    nodes = graphs(root, f"?view=board{query}", "families")
    names = [text(n) for n in nodes if n["tag"] == "h3"]
    left = [
        tuple(text(c) for c in n["children"])
        for n in nodes
        if n["attrs"].get("class") == "leftitem"
    ]
    summary = json.loads((root / "summary.json").read_text())
    recorded = {
        r["scenario"] for r in (*summary["runs"], *summary["missing_jobs"])
    } & REGISTRY.keys()
    assert sorted([*names, *(name for name, _ in left)]) == sorted(recorded), query
    return names, left, nodes


@needs_node
def test_board_accounts_for_every_benchmark_in_the_failed_board_report(
    failed_board_out: Path,
) -> None:
    """Failed and picked but undrawn benchmarks go in the strip.
    A benchmark that draws a tile appears only in its tile."""
    healthy = graphs(
        failed_board_out, "?view=board&place=1r·1n&pick=agent.session", "families"
    )
    assert [text(n) for n in healthy if n["tag"] == "h3"] == ["agent.session"]
    for place, expected in (
        ("2r·1n", "0 of 3 systems at 2r·1n · 1 system: failed: verify_mismatch"),
        ("4r·2n", "0 of 3 systems at 4r·2n · 1 system: failed: verify_mismatch"),
    ):
        for pick in ("", "&pick=@all"):
            query = f"&place={place}{pick}"
            _, left, _ = board_census(failed_board_out, query)
            assert [words for name, words in left if name == "swarm.board"] == [
                expected
            ], query
    names, left, nodes = board_census(
        failed_board_out, "&place=1r·1n&pick=agent.session&hide=workspaces"
    )
    assert names == []
    assert "No charts for this pick." in [text(n) for n in nodes]
    assert [words for name, words in left if name == "agent.session"] == [
        "0 of 2 systems at 1r·1n"
    ]


@needs_node
def test_board_accounts_for_every_benchmark_in_the_local_report(
    local_out: Path,
) -> None:
    """Skipped benchmarks go in the strip.
    A benchmark that draws a tile appears only in its tile."""
    names, left, _ = board_census(local_out, "&place=4r·1n&pick=@all")
    assert names.count("data.write") == 1
    assert all(name != "data.write" for name, _ in left)
    assert [words for name, words in left if name == "data.read"] == [
        (
            "0 of 2 systems at 4r·1n · 1 system: skipped: "
            "residency_before_pct=0.0 after reading e…"
        )
    ]


def create_pass(pass_: Pass) -> RunRecord:
    r = rec("metadata.create", "create", 2, 1, 1000)
    phase = r.phases[0].model_copy(update={"role": "victim", "pass_": pass_})
    return r.model_copy(update={"phases": [phase]})


@needs_node
def test_board_strip_counts_the_part_its_tile_would_draw(tmp_path: Path) -> None:
    """Five benchmarks have two systems each. Each create pass has one, so create
    goes in the default strip and draws a tile when picked."""

    def metadata(pass_: Pass) -> list[RunRecord]:
        return [
            r
            for phase in ("stat", "mkdir", "delete", "rename", "list")
            for r in repeats(3, f"metadata.{phase}", phase, 2, 1, 1000)
        ] + [create_pass(pass_)]

    out = graphs_report(tmp_path, a=metadata("quiet_pre"), b=metadata("contended"))
    names, left, _ = board_census(out, "&place=2r·1n&pick=@all")
    assert names.count("metadata.create") == 1
    assert left == []
    _, left, _ = board_census(out, "&place=2r·1n")
    assert left == [("metadata.create", "1 of 2 systems at 2r·1n")]


def rail_row(out: Path, query: str, benchmark: str) -> list[dict[str, Any]]:
    nodes = graphs(out, query, "rail")
    (row,) = [n for n in nodes if n["attrs"].get("data-name") == benchmark]
    return list(walk(row))


def rail_reasons(nodes: list[dict[str, Any]]) -> list[str]:
    return [text(n) for n in nodes if n["attrs"].get("class") == "rail-reason"]


def controls(out: Path, query: str) -> dict[str, Any]:
    (group,) = [
        n
        for n in graphs(out, query, "rail")
        if n["tag"] == "details" and text(n["children"][0]) == "Controls 1"
    ]
    return group


@needs_node
@pytest.mark.parametrize(
    (
        "fixture",
        "place",
        "healthy_name",
        "healthy_text",
        "name",
        "reason",
        "glyph",
        "detail",
    ),
    [
        (
            "failed_board_out",
            "2r·1n",
            "agent.session",
            "session—",
            "swarm.board",
            "failed: verify_mismatch",
            "×",
            "atomic_replace",
        ),
        (
            "local_out",
            "4r·1n",
            "metadata.create",
            "create—",
            "data.read",
            "skipped: residency_before_pct=0.0 after reading e…",
            "⊘",
            "so no phase can start warm here",
        ),
    ],
)
def test_rail_shows_failure_and_skip_reasons(
    request: pytest.FixtureRequest,
    fixture: str,
    place: str,
    healthy_name: str,
    healthy_text: str,
    name: str,
    reason: str,
    glyph: str,
    detail: str,
) -> None:
    """A failed or skipped dot shows a glyph and its row names the reason.
    Healthy dots and dots for systems without records have no reason line."""
    root: Path = request.getfixturevalue(fixture)
    query = f"?place={place}"
    healthy = rail_row(root, query, healthy_name)
    assert text(healthy[0]) == healthy_text
    assert {text(n) for n in healthy if n["tag"] == "i"} == {""}
    rail = rail_row(root, query, name)
    (dot,) = [n for n in rail if n["tag"] == "i" and reason in n["attrs"]["title"]]
    assert reason in text(rail[0])
    assert text(dot) == glyph
    assert detail in dot["attrs"]["title"]


@needs_node
def test_rail_opens_controls_to_show_a_skip(
    tmp_path: Path, skipped_control_out: Path
) -> None:
    """A skipped canary opens Controls so its reason shows. An ok canary keeps
    Controls closed."""

    query = "?place=8r·2n"
    out = graphs_report(
        tmp_path,
        a=[
            rec("metadata.create", "create", 8, 2, 1000),
            rec("selftest.sleep", "sleep", 8, 2, 100),
        ],
    )
    healthy = controls(out, query)
    assert healthy["attrs"].get("open") is None
    assert [text(n) for n in walk(healthy) if n["tag"] == "i"] == [""]
    group = controls(skipped_control_out, query)
    (row,) = [n for n in walk(group) if n["attrs"].get("data-name") == "selftest.sleep"]
    assert [text(n) for n in walk(row) if n["attrs"].get("class") == "rail-reason"] == [
        "skipped: no"
    ]
    assert group["attrs"].get("open") == ""
    assert [text(n) for n in walk(row) if n["tag"] == "i"] == ["⊘"]


@needs_node
def test_missing_plan_jobs_show_in_the_rail_and_board_strip(tmp_path: Path) -> None:
    """At two ranks, jobs without a record show their reason, and a missing
    canary opens Controls. At one rank the recorded canary keeps it closed.
    A skip takes precedence over a missing repeat on the Board."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "missing-jobs",
            "intent": "Run a canary at each placement.",
            "targets": {"a": "/mnt/fixture"},
            "jobs": [
                {
                    "name": name,
                    "scenario": scenario,
                    "target": "a",
                    "ranks": ranks,
                    "repeat": repeat,
                }
                for name, scenario, ranks, repeat in (
                    ("sleep-one", "selftest.sleep", 1, 1),
                    ("sleep-two", "selftest.sleep", 2, 1),
                    ("stat", "metadata.stat", 2, 1),
                    ("create", "metadata.create", 2, 1),
                    ("lock", "coord.lock", 2, 2),
                )
            ],
        }
    )
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(plan.model_dump_json(by_alias=True))
    paths = []
    for name, _, spec in expand(plan):
        phase = {"sleep-one": "sleep", "create": "create", "lock": "lock"}.get(name)
        if phase is None or spec.repeat_index != 0:
            continue
        r = rec(spec.scenario, phase, spec.ranks, 1, 1000, skipped=name == "lock")
        path = tmp_path / f"{name}.json"
        path.write_text(ran_job(r, spec).model_dump_json())
        paths.append(str(path))
    out = tmp_path / "out"
    assert main(["report", *paths, "--plan", str(plan_path), "--out", str(out)]) == 5

    query = "?place=2r·1n"
    assert rail_reasons(rail_row(out, query, "metadata.stat")) == ["missing record"]
    assert rail_reasons(rail_row(out, query, "metadata.create")) == []
    assert rail_reasons(rail_row(out, query, "coord.lock")) == [
        "skipped: no · missing record"
    ]
    missing = controls(out, query)
    assert rail_reasons(list(walk(missing))) == ["missing record"]
    assert missing["attrs"].get("open") == ""
    healthy = controls(out, "?place=1r·1n")
    assert rail_reasons(list(walk(healthy))) == []
    assert healthy["attrs"].get("open") is None
    names, left, _ = board_census(out, "&place=2r·1n&pick=metadata.create")
    assert names == ["metadata.create"]
    assert (
        "metadata.stat",
        "0 of 1 system at 2r·1n · 1 system: missing record",
    ) in left
    assert ("coord.lock", "0 of 1 system at 2r·1n · 1 system: skipped: no") in left


@needs_node
def test_failed_board_dossier_shows_each_promised_violation_by_call(
    failed_board_out: Path,
) -> None:
    """swarm.board has no cell, since every record failed, yet its Dossier shows
    the check matrix of every system and placement: atomic_replace broken on
    both runs, with each syscall's misses and calls summed over the records of
    the placement, and how many of its runs hold them where it holds two or
    more. Each system without a record at the picked placement names its
    records' placements."""
    nodes = graphs(failed_board_out, "?view=bench&b=swarm.board", "families")
    (table,) = [n for n in nodes if n["tag"] == "table"]
    rows = [
        [text(c).strip() for c in r["children"]]
        for r in walk(table)
        if r["tag"] == "tr"
    ]
    assert rows[0] == ["property", "shared 4r·2n", "single_node 2r·1n"]
    (replace,) = [r for r in rows if r[0] == "atomic_replace"]
    assert replace[1:] == [
        (
            "✕ stat ENOENT 30 in 20,000 calls (1,500 per 1M); open ENOENT 15 in 2,000 "
            "calls (7,500 per 1M); read ENOENT 0 in 2,000 calls · in 2 of 2 runspromised"
        ),
        (
            "✕ stat ENOENT 40 in 10,000 calls (4,000 per 1M); open ENOENT 20 in 1,000 "
            "calls (20,000 per 1M); read ENOENT 0 in 1,000 callspromised"
        ),
    ]
    notes = [text(n) for n in nodes if n["tag"] == "p"]
    assert "failed: verify_mismatch at 2r·1n on single_node" in notes
    assert "failed: verify_mismatch at 4r·2n on shared" in notes


def io_error(r: RunRecord) -> RunRecord:
    return r.model_copy(
        update={
            "status": "failed",
            "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="EIO", rank=0),
        }
    )


@needs_node
def test_board_strip_shows_the_worst_outcome(tmp_path: Path) -> None:
    """The strip names the failure over the skip. The rail names both in order.
    A measured benchmark draws a tile and has no reason line."""
    out = graphs_report(
        tmp_path,
        a=[io_error(rec("coord.lock", "lock", 2, 1, 1000))]
        + repeats(3, "metadata.create", "create", 2, 1, 1000),
        b=[rec("coord.lock", "lock", 2, 1, 1000, skipped=True)]
        + repeats(3, "metadata.create", "create", 2, 1, 1000),
    )
    names, left, _ = board_census(out, "&place=2r·1n")
    assert names == ["metadata.create"]
    assert left == [
        ("coord.lock", "0 of 2 systems at 2r·1n · 1 system: failed: io_error")
    ]
    assert rail_reasons(rail_row(out, "?place=2r·1n", "coord.lock")) == [
        "failed: io_error · skipped: no"
    ]
    assert rail_reasons(rail_row(out, "?place=2r·1n", "metadata.create")) == []


def overview_row(out: Path, place: str, benchmark: str) -> dict[str, Any]:
    page = (out / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page, re.DOTALL)
    assert found
    boards = json.loads(found.group(1))["overview"]["boards"]
    (row,) = [r for r in boards[place] if r["benchmark"] == benchmark]
    return dict(row)


@needs_node
def test_nearest_placement_fills_only_a_cell_without_a_record(
    tmp_path: Path,
) -> None:
    """At 2r·2n, a system whose records there failed reads its failure and one
    whose records there were skipped reads that, though both have values at
    2r·1n. Only the system with no create record at 2r·2n reads the value of its
    nearest placement, in the second line, never as its value."""
    out = report(
        tmp_path,
        failed=repeats(3, "metadata.create", "create", 2, 1, 1000)
        + [io_error(rec("metadata.create", "create", 2, 2, 1000)) for _ in range(3)],
        ok=repeats(3, "metadata.create", "create", 2, 2, 2000),
        skipped=repeats(3, "metadata.create", "create", 2, 1, 3000)
        + [rec("metadata.create", "create", 2, 2, 1000, skipped=True)],
        elsewhere=repeats(3, "metadata.create", "create", 2, 1, 4000)
        + [rec("metadata.stat", "stat", 2, 2, 1000)],
    )
    row = overview_row(out, "2r·2n", "metadata.create")
    assert [(c["system"], c["reason"], c["near"]) for c in row["cells"]] == [
        ("failed", "failed: io_error", None),
        ("ok", None, None),
        ("skipped", "skipped: no", None),
        (
            "elsewhere",
            "no record",
            {"place": "2r·1n", "value": "8k", "hollow": False, "check": None},
        ),
    ]
    cells = score_cells(graphs(out, "?place=2r·2n", "overview"), "metadata.create")
    assert [c[:2] for c in cells] == [
        ["—", "failed: io_error"],
        ["4k", ""],
        ["—", "skipped: no"],
        ["—", "no record here · 2r·1n: 8k"],
    ]


@needs_node
def test_overview_absence_counts_other_variants(tmp_path: Path) -> None:
    """At 2r·1n, b has another lock kind and e ran only that kind elsewhere.
    Only d borrows its value. Only f never ran coord.lock, and g's failure
    takes precedence over its other lock kind. A read size pick also explains
    why b has no read cell despite measuring the list part. x's only record
    there failed under the other lock kind, so its cell names that lock kind.
    b reads `no clone phase` in the clone row and `no cell for this row` where
    its create cells sit in another pass. Its steady answer names both held
    values because its startup cells hold them separately."""

    def locks(ranks: int, kind: str) -> list[RunRecord]:
        return repeats(
            3, "coord.lock", "lock", ranks, 1, 1000, params={"lock_kind": kind}
        )

    def agent(phase: str, think_scale: float, agents_per_rank: int) -> RunRecord:
        return rec(
            "agent.session",
            phase,
            2,
            1,
            1000,
            params={"think_scale": think_scale, "agents_per_rank": agents_per_rank},
        )

    out = graphs_report(
        tmp_path,
        a=locks(2, "fcntl")
        + [
            rec(
                "data.read",
                f"read-{size}",
                2,
                1,
                1000,
                nbytes=100 * size,
                params={"file_size": [size]},
            )
            for size in (64 * MIB, MIB)
        ]
        + [rec("workflow.git_clone", "clone", 2, 1, 1000), create_pass("quiet_pre")]
        + [agent("steady", 0.5, 4), agent("steady", 1, 1)],
        b=locks(2, "excl_file")
        + locks(4, "fcntl")
        + [
            rec("data.read", "list", 2, 1, 1000, params={"file_size": [MIB]}),
            rec("workflow.git_clone", "status", 2, 1, 1000),
            create_pass("contended"),
        ]
        + [agent("startup", 0.5, 1), agent("startup", 1, 4)],
        c=locks(2, "fcntl")
        + [rec("workflow.git_clone", "clone", 2, 1, 1000), create_pass("quiet_pre")],
        d=locks(4, "fcntl") + [rec("metadata.stat", "stat", 2, 1, 1000)],
        e=locks(4, "excl_file") + [rec("metadata.stat", "stat", 2, 1, 1000)],
        f=[rec("metadata.create", "create", 2, 1, 1000)],
        g=locks(2, "excl_file")
        + [
            io_error(
                rec("coord.lock", "lock", 2, 1, 1000, params={"lock_kind": "fcntl"})
            )
        ],
        x=[
            io_error(
                rec("coord.lock", "lock", 2, 1, 1000, params={"lock_kind": "excl_file"})
            )
        ],
    )
    query = "?place=2r·1n&pick=coord.lock"
    cells = score_cells(graphs(out, query, "overview"), "▸coord.lock")
    assert cells[3][:2] == ["—", "no record here · 4r·1n: 1.00 ms"]
    assert cells[5] == ["—", "—", "no record at any placement"]
    assert cells[1] == ["—", "no cell at lock_kind fcntl", "no cell at lock_kind fcntl"]
    assert cells[4] == ["—", "no record", "no record"]
    assert cells[6] == ["—", "failed: io_error", "failed: io_error\nEIO"]
    rail = rail_row(out, query, "coord.lock")
    titles = [n["attrs"]["title"] for n in rail if n["tag"] == "i"]
    assert titles[1] == "b ○ no cell at lock_kind fcntl"
    dots = [(n["attrs"]["title"], text(n)) for n in rail if n["tag"] == "i"]
    assert dots[6:] == [
        ("g ○ failed: io_error\nEIO", "×"),
        ("x ○ lock_kind excl_file: failed: io_error\nEIO", ""),
    ]
    picked = "?place=2r·1n&pick=data.read&pin:data.read:read:file_size=64%20MiB"
    reads = score_cells(graphs(out, picked, "overview"), "▸data.read")
    assert reads[1] == [
        "—",
        "no cell at file_size 64 MiB",
        "no cell at file_size 64 MiB",
    ]
    rail = rail_row(out, picked, "data.read")
    assert [n["attrs"]["title"] for n in rail if n["tag"] == "i"][1] == (
        "b ○ no cell at file_size 64 MiB"
    )
    clones = overview_row(out, "2r·1n", "workflow.git_clone")
    creates = overview_row(out, "2r·1n", "metadata.create")
    assert (cells[7], clones["cells"][1]["reason"], creates["cells"][1]["reason"]) == (
        [
            "—",
            "lock_kind excl_file: failed: io_error",
            "lock_kind excl_file: failed: io_error\nEIO",
        ],
        "no clone phase",
        "no cell for this row",
    )
    picked = (
        "?view=bench&b=agent.session&place=2r·1n"
        "&pin:agent.session:steady:agents_per_rank=4"
    )
    (answer,) = [
        n
        for n in graphs(out, picked, "families")
        if n["attrs"].get("class") == "answer"
        and "data-median" not in n["attrs"]
        and text(n["children"][0]).strip() == "b"
    ]
    assert text(answer["children"][1]) == (
        "2r·1n: no cell at think_scale 0.5 · agents_per_rank 4"
    )


@needs_node
def test_cost_row_names_a_different_duration_without_borrowing(tmp_path: Path) -> None:
    """At two ranks, b ran only a longer duration. Its cell there names the
    row's duration and does not borrow its one-rank cost of +18.0 ms, while a
    and the node-local control give costs at two ranks."""
    runs = Runs()

    def steady(fs: str, p50: int, ranks: int, duration: float) -> list[RunRecord]:
        return [
            runs.steady(
                fs,
                1,
                p50,
                p50 * 2,
                6000,
                7000,
                hosts=(0,) * ranks,
                params={"duration_s": duration},
            )[0]
            for _ in range(3)
        ]

    out = graphs_report(
        tmp_path,
        a=steady(NFS, 22_000_000, 2, 60.0) + steady(XFS, 2_000_000, 2, 60.0),
        b=steady(NFS, 25_000_000, 2, 120.0)
        + steady(NFS, 20_000_000, 1, 60.0)
        + steady(XFS, 2_000_000, 1, 60.0),
    )
    here = score_cells(graphs(out, "?place=2r·1n", "overview"), "▸agent.session")
    assert here[0][0] == "+20.0 ms"
    assert here[1][0] == "control · 2.00 ms"
    assert here[2] == ["—", "no cell at duration_s 60.0", "no cell at duration_s 60.0"]
    near = score_cells(graphs(out, "?place=1r·1n", "overview"), "▸agent.session")
    assert near[0][0] == "+18.0 ms"


@needs_node
def test_scoreboard_keeps_a_benchmark_with_only_a_non_headline_part(
    tmp_path: Path,
) -> None:
    """A startup record at two ranks keeps agent.session on the scoreboard at
    one rank, though its steady row has no cell. A benchmark never run folds."""
    out = graphs_report(
        tmp_path,
        a=[
            rec("agent.session", "startup", 2, 1, 1000),
            rec("metadata.stat", "stat", 1, 1, 1000),
        ],
        b=[rec("metadata.create", "create", 1, 1, 1000)],
    )
    query = "?place=1r·1n&pick=agent.session,workflow.git_clone"
    nodes = graphs(out, query, "overview")
    assert [text(n) for n in nodes if n["attrs"].get("class") == "note unrun"] == [
        (
            "No record on any system at any placement (1): workflow.git_clone. "
            "No plan was given, so the cause is unknown."
        )
    ]
    assert score_cells(nodes, "agent.session")[0] == ["—", "no record", "no record"]


def test_nearest_placement_counts_rank_and_node_doublings_then_takes_the_larger(
    tmp_path: Path,
) -> None:
    """At 2r·1n, 1r·1n and 4r·1n are each one doubling of ranks away, and the
    larger, 4r·1n, fills the cell. At 4r·1n, 8r·1n is one doubling of ranks away
    and 4r·4n two doublings of nodes, so 8r·1n fills it."""
    out = report(
        tmp_path,
        tie=repeats(3, "metadata.create", "create", 1, 1, 1000)
        + repeats(3, "metadata.create", "create", 4, 1, 1000),
        nodes=repeats(3, "metadata.create", "create", 4, 4, 2000)
        + repeats(3, "metadata.create", "create", 8, 1, 2000),
        here=repeats(3, "metadata.create", "create", 2, 1, 3000),
    )
    near = {
        place: {
            c["system"]: c["near"] and c["near"]["place"]
            for c in overview_row(out, place, "metadata.create")["cells"]
        }
        for place in ("2r·1n", "4r·1n")
    }
    assert near["2r·1n"]["tie"] == "4r·1n"
    assert near["4r·1n"]["nodes"] == "8r·1n"


def no_latency(r: RunRecord) -> RunRecord:
    """Record `r` with no latency in its phase, so its cell has no value of a
    latency headline and no floor."""
    p = r.phases[0]
    gone = ("min_ns", "max_ns", "mean_ns", "p50_ns", "p90_ns", "p99_ns", "p999_ns")
    latency = p.latency.model_copy(update={**dict.fromkeys(gone), "histogram": None})
    return r.model_copy(update={"phases": [p.model_copy(update={"latency": latency})]})


@needs_node
def test_a_row_whose_variant_ran_elsewhere_stays_on_the_scoreboard(
    tmp_path: Path,
) -> None:
    """swarm.sqlite's private share has records at 1r·1n without a latency, so
    its row has no value at any placement, while the file share has a value
    at 1r·1n. At 4r·1n the private row leads, and the scoreboard keeps it, with
    the file row's nearest value among its variants, rather than listing
    swarm.sqlite as never run."""
    sqlite = [
        no_latency(r)
        for r in repeats(
            3, "swarm.sqlite", "txn", 1, 1, 200, params={"share": "private"}
        )
    ] + repeats(3, "swarm.sqlite", "txn", 1, 1, 200, params={"share": "file"})
    out = report(
        tmp_path, a=sqlite, b=repeats(3, "metadata.create", "create", 4, 1, 1000)
    )
    row = overview_row(out, "4r·1n", "swarm.sqlite")
    assert [c["near"] for c in row["cells"]] == [None, None]
    (shared,) = row["variants"]
    assert [c["near"] and c["near"]["place"] for c in shared["cells"]] == [
        "1r·1n",
        None,
    ]
    nodes = graphs(out, "?place=4r·1n", "overview")
    labels = [
        text(n["children"][0]).split(" · ")[0].lstrip("▸")
        for n in nodes
        if n["tag"] == "tr" and n["attrs"].get("class") == "row"
    ]
    assert labels == ["metadata.create", "swarm.sqlite"]
    (unrun,) = [text(n) for n in nodes if "unrun" in n["attrs"].get("class", "")]
    assert "swarm.sqlite" not in unrun


def run_page(out: Path, search: str, element: str) -> Any:
    page = (out / "explorer" / "run.html").read_text()
    return fake_dom.dom(page, element, search)


@needs_node
def test_run_page_leads_with_the_failed_benchmark_and_its_checks(
    failed_board_out: Path,
) -> None:
    """The shared run's run page opens on swarm.board, its own benchmark, not the
    selftest.sleep canary, answers with the broken promise and each syscall's
    counts, and lists every POSIX check of the run with its calls and misses."""
    url = run_page(failed_board_out, "?run=shared", ":url")
    assert url == "?run=shared&b=swarm.board"
    answers = [
        text(n) for n in walk(run_page(failed_board_out, "?run=shared", "answer-list"))
    ]
    assert (
        "swarm.board: promise broken: atomic_replace at 4r·2n, stat ENOENT 30 "
        "in 20,000 calls (1,500 per 1M); open ENOENT 15 in 2,000 calls (7,500 per 1M); "
        "read ENOENT 0 in 2,000 calls, in 2 failed runs"
    ) in answers
    checks = run_page(failed_board_out, "?run=shared", "checks-view")
    rows = [[text(c) for c in r["children"]] for r in walk(checks) if r["tag"] == "tr"]
    assert rows[0] == [
        "Property",
        "Placement",
        "Cell",
        "Promised",
        "Outcome",
        "Checked",
        "Violations",
        "Timed out",
        "Misses by call",
        "Records",
    ]
    broken = [r for r in rows if r[0] == "atomic_replace"]
    assert [r[1:] for r in broken] == [
        [
            "4r·2n",
            "check=digest placement=cross_node",
            "yes",
            "✕ broken",
            "1,010",
            "10",
            "0",
            (
                "stat ENOENT 10 in 10,000 calls (1,000 per 1M); open ENOENT 5 in "
                "1,000 calls (5,000 per 1M); read ENOENT 0 in 1,000 calls"
            ),
            "1 failed",
        ],
        [
            "4r·2n",
            "check=size placement=cross_node",
            "yes",
            "✕ broken",
            "1,020",
            "20",
            "0",
            (
                "stat ENOENT 20 in 10,000 calls (2,000 per 1M); open ENOENT 10 in "
                "1,000 calls (10,000 per 1M); read ENOENT 0 in 1,000 calls"
            ),
            "1 failed",
        ],
    ]


def test_run_page_details_hold_cache_cpu_pressure_and_errno(tmp_path: Path) -> None:
    """Each repeat's detail of the job page gives the cache state before its
    phase, its nodes' CPU pressure, the share of the interval in which some
    task waited for a CPU, and its errno counts, from the record's fields."""
    cache = CacheInfo(
        policy="as-is", drop_method="none", residency_before_pct=50.0, sample_files=100
    )
    phase = make_phase([(0, 10**9, 0, 1)], name="startup", cache=cache)
    phase = phase.model_copy(
        update={
            "node_counters": [
                NodeCounters(
                    node=0,
                    interval_ns=10**9,
                    cpu_some_us=50_000,
                    cpu_busy_pct=None,
                    net=None,
                    mem_used_bytes=None,
                )
            ],
            "errno_counts": {"EIO": 10},
        }
    )
    record = make_record(phase, scenario="agent.session")
    out = report(tmp_path, workspaces=[record])
    script = out / "explorer" / "jobs" / f"{record.run_id}.js"
    doc = job_data(script.read_text())
    [startup] = [p for p in doc["phases"] if p["label"] == "startup"]
    d = startup["detail"]
    assert d["cache"] == (
        "as-is, no drop · 50% resident on the first node that measured a file, "
        "over 100 sampled files · min and max over nodes not known"
    )
    assert [round(n["cpu_wait_pct"], 2) for n in d["nodes"]] == [5.0]
    assert d["errno"] == [{"errno": "EIO", "count": 10, "expected": False}]


@needs_node
def test_focus_opens_on_a_system_with_data(tmp_path: Path) -> None:
    """With 4 systems on the Board, the Focus control opens on the first shown
    system with a headline value at the placement, not on a first system whose
    only records sit at another placement."""
    runs = {
        "a-elsewhere": repeats(3, "metadata.create", "create", 2, 1, 1000),
        **{
            name: repeats(3, "metadata.create", "create", 2, 2, 1000 * i)
            for i, name in enumerate(("b", "c", "d"), 2)
        },
    }
    nodes = graphs(report(tmp_path, **runs), "?view=board", "filters")
    (seg,) = [n for n in nodes if n["attrs"].get("aria-label") == "Focus"]
    pressed = [
        text(b).strip()
        for b in seg["children"]
        if b["tag"] == "button" and b["attrs"].get("aria-pressed") == "true"
    ]
    assert pressed == ["b"]
