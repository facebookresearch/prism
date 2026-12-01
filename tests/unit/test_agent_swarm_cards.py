# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The graphs page renders agent and swarm phases across placements."""

from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pytest
from support.catalog_fixtures import check
from support.hazards import with_hazards
from support.node import needs_node
from support.records import make_phase, make_record, make_run_id
from test_graphs_page import built_page, drawn, graphs_view, lines_of, text, walk
from test_scale_stats import figure_by_title, straggler_panel, straggler_tables

from prism_bench.record import Leftovers, PhaseHazards, RunRecord, SlowOpRecord
from prism_bench.scenarios import load_scenario
from prism_bench.stats import latency_histogram

PHASES = {
    "agent.session": ("startup", "steady"),
    "agent.tools": ("startup", "steady"),
    "swarm.board": ("visibility", "race", "race-publish", "append"),
    "swarm.checkout": ("fork", "commit", "read", "remove"),
    "swarm.eventlog": ("append", "seal", "poll", "query", "tail", "compact"),
    "swarm.publish": ("publish", "evaluate", "reap"),
    "swarm.sqlite": ("txn",),
    "swarm.state": ("update",),
}
PARTS = [(b, p) for b, phases in PHASES.items() for p in phases]
LOCKSTEP = [
    ("swarm.board", "visibility"),
    ("swarm.publish", "reap"),
    ("swarm.eventlog", "compact"),
]
STATS = ["p50", "p90", "p99", "max"]
PLACEMENTS = ["10r·1n", "20r·2n", "40r·4n", "80r·8n"]


def sweep(
    benchmark: str,
    phases: tuple[str, ...],
    *,
    nodes_at: tuple[int, ...] = (1, 2, 4, 8),
    ops: int = 10,
) -> list[RunRecord]:
    params: dict[str, Any] = {}
    if benchmark.startswith("agent."):
        params.update(agents_per_rank=1, share="private")
    if benchmark == "swarm.board":
        params.update(poll_interval_ms=0, duration_s=30, timeout_s=90)
    semantics = [check("atomic_replace", True, 9)] if benchmark == "swarm.state" else []
    workload = load_scenario(benchmark).workload
    runs: list[RunRecord] = []
    for nodes in nodes_at:
        ranks = [
            (node, (rank + node) * ops * nodes * 1_000_000, 0, ops)
            for node in range(nodes)
            for rank in range(1, 11)
        ]
        measured = [make_phase(ranks, name=phase) for phase in phases]
        runs.extend(
            make_record(
                *measured,
                scenario=benchmark,
                params=params,
                semantics=semantics,
                run_id=f"{benchmark}-{nodes}-{repeat}",
            ).model_copy(update={"workload": workload})
            for repeat in range(3)
        )
    return runs


@pytest.fixture(scope="module")
def sweep_pages(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return {
        b: built_page(tmp_path_factory.mktemp(b), a=sweep(b, phases))
        for b, phases in PHASES.items()
    }


def page_nodes(out: Path, benchmark: str, **picks: str) -> list[dict[str, Any]]:
    query = urlencode(dict(view="bench", b=benchmark, **picks))
    return drawn(out, f"?{query}", read_url=False)[0]


def latency_title(benchmark: str, phase: str) -> str:
    metric = (
        "poll time"
        if (benchmark, phase) == ("swarm.board", "visibility")
        else "latency"
    )
    return f"{phase.capitalize()} {metric}"


def marks(fig: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [n["attrs"] for n in fig if "data-stat" in n["attrs"]]


def scale_ticks(fig: list[dict[str, Any]]) -> list[str]:
    labels = {
        "1 node · 10 ranks": "10r·1n",
        "10 agents · 10r·1n · 1/rank · 10/node": "10r·1n",
        "2 nodes · 20 ranks": "20r·2n",
        "20 agents · 20r·2n · 1/rank · 10/node": "20r·2n",
        "4 nodes · 40 ranks": "40r·4n",
        "40 agents · 40r·4n · 1/rank · 10/node": "40r·4n",
        "8 nodes · 80 ranks": "80r·8n",
        "80 agents · 80r·8n · 1/rank · 10/node": "80r·8n",
    }
    return list(dict.fromkeys(labels.get(m["data-x"], m["data-x"]) for m in marks(fig)))


@needs_node
@pytest.mark.parametrize(("benchmark", "phase"), PARTS)
def test_latency_lines_on_every_part(
    sweep_pages: dict[str, Path], benchmark: str, phase: str
) -> None:
    fig = figure_by_title(
        page_nodes(sweep_pages[benchmark], benchmark), latency_title(benchmark, phase)
    )
    assert sum(n["tag"] == "polyline" for n in fig) == 4
    assert sorted(
        lines_of(n) for n in fig if n["attrs"].get("class") == "ink2 end"
    ) == ["max", "p50", "p90", "p99"]
    assert [m["data-stat"] for m in marks(fig)] == [
        stat for stat in STATS for _ in PLACEMENTS
    ]
    assert scale_ticks(fig) == PLACEMENTS
    assert "p50 ● · p90 ◆ · p99 ▲ · max ✕, each the median over repeats" in [
        text(n) for n in fig if n["tag"] == "p"
    ]


@needs_node
@pytest.mark.parametrize("benchmark", PHASES)
def test_one_placement_keeps_the_four_statistic_ladder(
    tmp_path: Path, sweep_pages: dict[str, Path], benchmark: str
) -> None:
    phase = PHASES[benchmark][0]
    out = built_page(tmp_path, a=sweep(benchmark, (phase,), nodes_at=(2,)))
    fig = figure_by_title(page_nodes(out, benchmark), latency_title(benchmark, phase))
    assert [m["data-stat"] for m in marks(fig)] == STATS
    assert not any(n["tag"] == "polyline" for n in fig)
    assert "p50 ● · p90 ◆ · p99 ▲ · max ✕, each the median over repeats" in [
        text(n) for n in fig if n["tag"] == "p"
    ]
    scale = figure_by_title(
        page_nodes(sweep_pages[benchmark], benchmark), latency_title(benchmark, phase)
    )
    assert sorted(
        lines_of(n) for n in scale if n["attrs"].get("class") == "ink2 end"
    ) == ["max", "p50", "p90", "p99"]


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase"), [("swarm.publish", "publish"), ("swarm.checkout", "read")]
)
def test_few_ops_leave_p99_out_and_keep_max(
    tmp_path: Path, benchmark: str, phase: str
) -> None:
    out = built_page(tmp_path, a=sweep(benchmark, (phase,), ops=1))
    fig = figure_by_title(page_nodes(out, benchmark), latency_title(benchmark, phase))
    assert [m["data-stat"] for m in marks(fig)] == [
        stat for stat in ("p50", "p90", "max") for _ in PLACEMENTS
    ]
    assert scale_ticks(fig) == PLACEMENTS
    assert (
        "p99 omitted at 10r·1n, 20r·2n, 40r·4n, 80r·8n: "
        "needs 100 ops per repeat; repeats have 10"
    ) in [text(n) for n in fig if n["tag"] == "p"]


@needs_node
@pytest.mark.parametrize("benchmark", PHASES)
def test_no_repeated_chart_on_a_one_axis_sweep(
    sweep_pages: dict[str, Path], benchmark: str
) -> None:
    nodes = page_nodes(sweep_pages[benchmark], benchmark)
    latency = [
        text(n)
        for n in nodes
        if n["tag"] == "h4"
        and text(n).endswith((" latency", " poll time", " p50", " p90", " p99", " max"))
    ]
    assert [text(n) for n in nodes if n["tag"] == "h4" and "per-rank" in text(n)] == []
    assert sorted(latency) == sorted(
        latency_title(benchmark, p) for p in PHASES[benchmark]
    )
    assert [
        sum(n["tag"] == "polyline" for n in figure_by_title(nodes, title))
        for title in latency
    ] == [4] * len(PHASES[benchmark])
    assert [
        text(n)
        for n in nodes
        if n["tag"] == "p" and text(n).startswith("p50 ● · p90 ◆ · p99 ▲ · max ✕")
    ] == ["p50 ● · p90 ◆ · p99 ▲ · max ✕, each the median over repeats"] * len(latency)


@needs_node
def test_board_poll_time_lines_keep_their_limits(tmp_path: Path) -> None:
    records = sweep("swarm.board", ("visibility",))
    for i, record in enumerate(records):
        ns = 2_400_000_000 + record.ranks.num_nodes * 75_000_000
        phase = make_phase(
            [(r // 10, 10 * ns, 0, 10) for r in range(record.ranks.world_size)],
            name="visibility",
        )
        records[i] = record.model_copy(update={"phases": [phase]})
    out = built_page(tmp_path, a=records)
    fig = figure_by_title(page_nodes(out, "swarm.board"), "Visibility poll time")
    assert [text(n) for n in fig if n["attrs"].get("class") == "sub"] == [
        (
            "one reader's polls of every board it judges, until each holds the "
            "generation just published or the reader times out · median of repeat "
            "p50, p90, p99, max · per op · log"
        )
    ]
    labels = [lines_of(n) for n in fig if n["attrs"].get("class") == "ink3 end"]
    assert sorted(labels) == ["duration 30 s", "timeout 90 s"]
    assert "poll interval 0 (continuous polling)" in [
        text(n) for n in fig if n["tag"] == "p"
    ]


@needs_node
def test_checkout_fork_reads_p99_along_its_scale(
    sweep_pages: dict[str, Path],
) -> None:
    """One system's fork cells meet the p99 floor at four placements.
    The Dossier draws those points and its exclusions omit p99 and scale."""
    nodes = page_nodes(sweep_pages["swarm.checkout"], "swarm.checkout")
    (how, *_) = [n for n in nodes if n["attrs"].get("class") == "how"]
    (left_out,) = [text(n) for n in walk(how) if text(n).startswith("Left out: ")]
    assert "p99" not in left_out.lower()
    assert "scale" not in left_out.lower()
    lead = next(n for n in nodes if n["tag"] == "figure")
    assert [text(n) for n in walk(lead) if n["tag"] == "h4"] == ["Fork latency"]
    assert [
        m["data-x"] for m in scale_marks(lead, "latency") if m["data-stat"] == "p99"
    ] == [
        "1 node · 10 ranks",
        "2 nodes · 20 ranks",
        "4 nodes · 40 ranks",
        "8 nodes · 80 ranks",
    ]


@needs_node
def test_state_leads_with_latency_and_shows_its_checks_beside_the_answers(
    sweep_pages: dict[str, Path],
) -> None:
    nodes = page_nodes(sweep_pages["swarm.state"], "swarm.state")
    assert next(text(n) for n in nodes if n["tag"] == "h4") == "Update latency"
    (aside,) = [n for n in nodes if n["tag"] == "aside"]
    (answers,) = [n for n in walk(aside) if n["attrs"].get("class") == "answers"]
    (checks,) = [n for n in walk(aside) if n["attrs"].get("class") == "checks"]
    assert "a" in text(answers)
    assert [text(n).strip() for n in walk(checks) if n["tag"] == "th"] == [
        "property",
        "a",
        "atomic_replace",
    ]


@needs_node
def test_state_promised_violation_shows_in_the_header_and_side_panel(
    tmp_path: Path,
) -> None:
    """One repeat of a two-placement state sweep breaks atomic_replace.
    Its Dossier flags the promise in the header and counts it beside the answers."""
    benchmark = "swarm.state"
    records = sweep(benchmark, ("update",), nodes_at=(1, 2))
    records[-1] = records[-1].model_copy(
        update={"semantics": [check("atomic_replace", True, 9, violations=2)]}
    )
    out = built_page(tmp_path, a=records)
    nodes = page_nodes(out, benchmark, place="20r·2n")
    (head,) = [n for n in nodes if n["attrs"].get("class") == "dhead"]
    assert "checks ✕" in [
        text(n) for n in walk(head) if n["attrs"].get("class") == "chip"
    ]
    (side,) = [n for n in nodes if n["tag"] == "aside"]
    (matrix,) = [n for n in walk(side) if n["attrs"].get("class") == "checks"]
    (row,) = [
        n
        for n in walk(matrix)
        if n["tag"] == "tr"
        and "atomic_replace" in [text(th) for th in n["children"] if th["tag"] == "th"]
    ]
    (cell,) = [n for n in row["children"] if n["tag"] == "td"]
    assert text(cell).startswith("✕ 2 / 27 · in 1 of 3 runs")
    assert [text(n) for n in walk(cell) if n["tag"] == "small"] == ["promised"]


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase"), [p for p in PARTS if p not in LOCKSTEP]
)
def test_rank_spread_and_stragglers_on_every_part(
    sweep_pages: dict[str, Path], benchmark: str, phase: str
) -> None:
    nodes = page_nodes(sweep_pages[benchmark], benchmark, place="40r·4n")
    fig = figure_by_title(nodes, f"{phase.capitalize()} rank spread")
    assert [n["attrs"]["class"] for n in fig if n["tag"] == "polyline"] == [
        "line l1",
    ] * 3
    assert [m["data-stat"] for m in marks(fig)] == [
        stat
        for stat in ("slowest rank", "10th percentile rank", "fastest rank")
        for _ in PLACEMENTS
    ]
    fig = figure_by_title(nodes, f"{phase.capitalize()} stragglers")
    node_rows, rank_rows, _ = straggler_tables(fig)
    assert node_rows[0] == ["node", "rate per working rank", "× median node"]
    assert node_rows[1][0] == "h3"
    count = {
        ("agent.session", "startup"): "starts",
        ("agent.session", "steady"): "steps",
        ("agent.tools", "startup"): "starts",
        ("agent.tools", "steady"): "turns",
        ("swarm.eventlog", "append"): "records",
        ("swarm.eventlog", "seal"): "seals",
        ("swarm.eventlog", "poll"): "polls",
        ("swarm.eventlog", "query"): "reads",
        ("swarm.eventlog", "tail"): "reads",
    }.get((benchmark, phase), "ops")
    assert rank_rows[0] == ["rank", "node", "rate", "× median rank", count, "time"]
    assert rank_rows[1][:2] == ["39", "h3"]


@needs_node
@pytest.mark.parametrize(("benchmark", "phase"), LOCKSTEP)
def test_lockstep_parts_draw_no_rank_spread(
    sweep_pages: dict[str, Path], benchmark: str, phase: str
) -> None:
    nodes = page_nodes(sweep_pages[benchmark], benchmark, place="40r·4n")
    dossiers = [n for n in nodes if n["attrs"].get("class") == "dossier"]
    (part,) = [
        n
        for n in dossiers
        if any(
            h["tag"] == "h1" and text(h) == f"{benchmark} · {phase}" for h in walk(n)
        )
    ]
    assert [text(n) for n in walk(part) if n["tag"] == "h4"] == [
        latency_title(benchmark, phase),
        f"{phase.capitalize()} stragglers",
    ]
    fig = figure_by_title(list(walk(part)), f"{phase.capitalize()} stragglers")
    assert [n for n in fig if n["attrs"].get("role") == "img"] == []
    assert [text(n) for n in fig if n["tag"] == "h6"] == ["Slowest recorded ops"]
    (block,) = [n for n in fig if n["attrs"].get("class") == "stragglers-block"]
    assert [text(n) for n in walk(block) if n["tag"] == "p"] == [
        (
            "Node and rank rates are unavailable, since working ranks share the "
            "lockstep round rate."
        ),
        (
            "4 nodes · 40 ranks · ranks started within 0 ns · "
            "straggler_ratio 1.86 (duration ratio)"
        ),
    ]
    (how,) = [n for n in walk(part) if n["attrs"].get("class") == "how"]
    assert "ⓘ How to read" in text(how)
    reason = (
        f"The {phase} part draws no rank spread, and its stragglers chart gives no "
        "node or rank rates, since its working ranks share the lockstep round rate."
    )
    assert reason in text(how)
    others = [n for n in dossiers if n is not part]
    assert others
    for other in others:
        (how,) = [n for n in walk(other) if n["attrs"].get("class") == "how"]
        assert reason not in text(how)


def lockstep_board_records() -> list[RunRecord]:
    """Make three board repeats with race first and the median p50 in repeat 3."""
    benchmark = "swarm.board"
    workload = load_scenario(benchmark).workload
    race = make_phase([(r // 2, 400_000_000, 0, 125) for r in range(4)], name="race")
    runs = []
    for i, (ms, slow_ops) in enumerate(
        zip((800, 200, 400), ([(1, 2)], [(3, 4)], [(1, 1), (3, 2)]), strict=True)
    ):
        phase = make_phase(
            [(r // 2, ms * 1_000_000, 0, n) for r, n in enumerate((0, 250, 0, 250))],
            name="visibility",
        )
        ops = [
            SlowOpRecord(
                rank=rank,
                op_index=0,
                latency_ns=latency * 1_000_000,
                started_at=phase.started_at,
                path=None,
                errno=None,
            )
            for rank, latency in slow_ops
        ]
        runs.append(
            make_record(
                race,
                phase.model_copy(update={"slow_ops": ops}),
                scenario=benchmark,
                params={"poll_interval_ms": 0},
                run_id=make_run_id(benchmark, "lockstep-ops", i),
            ).model_copy(update={"workload": workload})
        )
    return runs


@needs_node
def test_lockstep_stragglers_list_recorded_slow_ops(tmp_path: Path) -> None:
    runs = lockstep_board_records()
    out = built_page(tmp_path, a=runs)
    fig = figure_by_title(page_nodes(out, "swarm.board"), "Visibility stragglers")
    panel = straggler_panel(fig, "Slowest recorded ops")
    assert straggler_tables(panel) == [
        [
            ["rank", "node", "latency", "errno"],
            ["3", "h1", "2 ms", ""],
            ["1", "h0", "1 ms", ""],
        ]
    ]
    assert (
        "Node and rank rates are unavailable, since working ranks share the "
        "lockstep round rate."
    ) in [text(n) for n in fig if n["tag"] == "p"]
    assert [
        text(n)
        for n in fig
        if n["tag"] == "p" and text(n).startswith("2 nodes · 4 ranks")
    ] == [
        (
            "2 nodes · 4 ranks · 2 ranks did no op "
            "(only readers that judge a board record ops) · "
            "ranks started within 0 ns · straggler_ratio 1 (duration ratio)"
        )
    ]
    assert [text(n) for n in panel if n["tag"] == "p"] == [
        "worst observed across repeats: 4 ms in repeat 2"
    ]
    href = f"job.html?rid={runs[1].run_id}&ph=1"
    assert [
        (text(n), n["attrs"]["href"]) for p in panel for n in walk(p) if n["tag"] == "a"
    ] == [("repeat 2", href)]
    assert [(text(n), n["attrs"]["href"]) for n in fig if n["tag"] == "a"] == [
        ("repeat 2", href)
    ]
    view = graphs_view(out)
    (bench,) = view["benchmarks"]
    (part,) = [p for p in bench["parts"] if p["id"] == "visibility"]
    (chart,) = [d["spec"] for d in part["support"] if d["spec"]["type"] == "stragglers"]
    (row,) = chart["rows"]
    rates = row["view"]
    assert rates["ranks_omitted"] == "lockstep"
    assert rates["node_profile"] == rates["slowest_nodes"] == []
    assert rates["rank_profile"] == rates["slowest_ranks"] == []
    assert rates["slow_nodes"] == 0
    assert row["worst"] == [4_000_000, 2, runs[1].run_id]
    assert view["worst_links"] == {row["pin"]: href}


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase", "ops", "working", "ratios", "counts"),
    [
        (
            "swarm.board",
            "race",
            [0, 25, 75],
            ["h1", "h2"],
            ["0.5×", "1.5×"],
            (
                "3 nodes · 3 ranks · 1 node under 0.8× the median node · "
                "1 rank did no op (only readers that judge a board record ops) · "
                "1 node did no op (only readers that judge a board record ops)"
            ),
        ),
        (
            "swarm.checkout",
            "read",
            [0, 0, 100, 0],
            ["h2"],
            ["1×"],
            (
                "4 nodes · 4 ranks · 0 nodes under 0.8× the median node · "
                "3 ranks did no op (only readers record ops) · "
                "3 nodes did no op (only readers record ops)"
            ),
        ),
        (
            "swarm.board",
            "race-publish",
            [100, 100, 0, 0],
            ["h0", "h1"],
            ["1×", "1×"],
            (
                "4 nodes · 4 ranks · 0 nodes under 0.8× the median node · "
                "2 ranks did no op (only writers record publishes) · "
                "2 nodes did no op (only writers record publishes)"
            ),
        ),
    ],
)
def test_role_split_profiles_count_idle_nodes(
    tmp_path: Path,
    benchmark: str,
    phase: str,
    ops: list[int],
    working: list[str],
    ratios: list[str],
    counts: str,
) -> None:
    measured = make_phase(
        [(node, 10**9, 0, n) for node, n in enumerate(ops)], name=phase
    )
    out = built_page(tmp_path, a=[make_record(measured, scenario=benchmark)])
    fig = figure_by_title(
        page_nodes(out, benchmark), f"{phase.capitalize()} stragglers"
    )
    node_rows, _, _ = straggler_tables(fig)
    assert [r[0] for r in node_rows[1:]] == working
    assert [r[2] for r in node_rows[1:]] == ratios
    notes = [text(n) for n in fig if n["tag"] == "p"]
    assert any(n.startswith(counts + " · ranks started within ") for n in notes)
    if phase == "read":
        assert "Fewer than 2 nodes with working ranks." in notes
    else:
        assert "slow-node test" in [lines_of(n) for n in fig if n["tag"] == "text"]


@needs_node
def test_node_rates_count_working_ranks_in_the_rank_unit(tmp_path: Path) -> None:
    phase = make_phase(
        [
            (0, 10**9, 110 * 8192, 110),
            (0, 500_000_000, 120 * 8192, 120),
            (0, 10**9, 130 * 8192, 130),
        ]
        + [(0, 2 * 10**9, 0, 0)]
        + [(1, 10**9, 120 * 8192, 120)] * 4
        + [(2, 10**9, 180 * 8192, 180)] * 4,
        name="read",
    )
    out = built_page(tmp_path, a=[make_record(phase, scenario="swarm.checkout")])
    fig = figure_by_title(page_nodes(out, "swarm.checkout"), "Read stragglers")
    nodes, _, _ = straggler_tables(fig)
    assert nodes[1:] == [
        ["h0", "120 ops/s", "1×"],
        ["h1", "120 ops/s", "1×"],
        ["h2", "180 ops/s", "1.5×"],
    ]
    assert nodes[0] == ["node", "rate per working rank", "× median node"]
    assert (
        "3 nodes · 12 ranks · 0 nodes under 0.8× the median node · "
        "1 rank did no op (only readers record ops) · "
        "ranks started within 0 ns · straggler_ratio 1 (duration ratio)"
    ) in [text(n) for n in fig if n["tag"] == "p"]


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase"),
    [("swarm.checkout", "read"), ("swarm.board", "race-publish")],
)
def test_a_stat_lines_chart_with_no_point_left_is_left_out(
    tmp_path: Path, benchmark: str, phase: str
) -> None:
    records = [
        make_record(
            make_phase(
                [(0, 10**9, 0, 120)] + [(r // 2, 10**9, 0, 0) for r in range(1, size)],
                name=phase,
            ),
            scenario=benchmark,
            run_id=f"trial-{size}",
        )
        for size in (2, 4, 8)
    ]
    nodes = page_nodes(built_page(tmp_path, a=records), benchmark)
    titles = [text(n) for n in nodes if n["tag"] == "h4"]
    assert titles[:2] == [
        latency_title(benchmark, phase),
        f"{phase.capitalize()} stragglers",
    ]
    assert f"{phase.capitalize()} rank spread" not in titles
    assert [
        text(n)
        for n in nodes
        if n["tag"] == "p" and "needs" in text(n) and "working ranks" in text(n)
    ] == [
        (
            "rank spread omitted at 2r·1n, 4r·2n, 8r·4n: needs 2 working ranks "
            "per repeat; repeats have 1"
        )
    ]


@needs_node
def test_numbers_table_prints_hazards_under_their_row(tmp_path: Path) -> None:
    records = sweep("swarm.checkout", ("remove",), nodes_at=(1, 2))
    first = records[0]
    hazards = PhaseHazards(
        leftovers=Leftovers(
            fallbacks=2, retries=31, silly_renamed=1, enotempty=0, witness=None
        )
    )
    phase = with_hazards(first.phases[0], hazards)
    records[0] = first.model_copy(update={"phases": [phase]})
    nodes = page_nodes(built_page(tmp_path, a=records), "swarm.checkout")
    (table, *_) = [n for n in nodes if n["attrs"].get("class") == "nums"]
    head, first_row, note, second_row = table["children"]
    assert "10r·1n" in [text(c) for c in first_row["children"]]
    assert "20r·2n" in [text(c) for c in second_row["children"]]
    assert [text(c) for c in head["children"]][-1] == "caveats"
    assert note["attrs"]["class"] == "rownote"
    (cell,) = note["children"]
    assert cell["attrs"] == {"class": "wrap", "colspan": str(len(head["children"]))}
    assert text(cell) == (
        "hazards: ⓘ leftovers: fallbacks 2, retries 31, .nfs names 1; "
        "not recorded in 2 of 3 repeats"
    )


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase"), [("swarm.sqlite", "Txn"), ("swarm.state", "Update")]
)
def test_sqlite_and_state_draw_rank_spread_in_place_of_strips(
    sweep_pages: dict[str, Path], benchmark: str, phase: str
) -> None:
    nodes = page_nodes(sweep_pages[benchmark], benchmark)
    assert [text(n) for n in nodes if n["tag"] == "h4" and "per-rank" in text(n)] == []
    fig = figure_by_title(nodes, f"{phase} rank spread")
    assert (
        "slowest rank ▼ · 10th percentile rank ◆ · fastest rank ▲, "
        "each the median over repeats" in [text(n) for n in fig if n["tag"] == "p"]
    )


AGENTS = ("agent.session", "agent.tools")
COST_TITLE = "Steady difference from node-local"


def paired_agents(
    benchmark: str,
    *,
    nodes_at: tuple[int, ...] = (1, 2, 4, 8),
    local_at: tuple[int, ...] = (1, 2, 4, 8),
    uncovered_agents: int = 1,
    negative: bool = False,
    ranks_per_node: int = 4,
) -> list[RunRecord]:
    workload = load_scenario(benchmark).workload
    records = []
    for nodes in nodes_at:
        params = {
            "agents_per_rank": 1 if nodes in local_at else uncovered_agents,
            "share": "private",
            "iterations": 20000,
        }
        for side, fs in (("A", "nfs4"), ("B", "ext4")):
            if side == "B" and nodes not in local_at:
                continue
            center = 10 + 10 * nodes**2 if side == "A" else 12
            if center == 20 and negative:
                center = 6
            for i, delta in enumerate((-2, 0, 2)):
                p50 = (center + delta) * 1_000_000
                p99 = p50 + (10 if side == "A" else 3) * 1_000_000
                phase = make_phase(
                    [
                        (n, 30 * p50, 0, 30)
                        for n in range(nodes)
                        for _ in range(ranks_per_node)
                    ],
                    name="steady",
                )
                latency = phase.latency.model_copy(
                    update={"p99_ns": p99, "max_ns": p99}
                )
                records.append(
                    make_record(
                        phase.model_copy(update={"latency": latency}),
                        scenario=benchmark,
                        params=params,
                        fs_type=fs,
                        path=f"/{side}",
                        run_id=f"{benchmark}-{side}-{nodes}-{i}",
                    ).model_copy(update={"workload": workload})
                )
    return records


def paired_page(
    root: Path,
    records: list[RunRecord],
    raws: dict[str, dict[str, list[Any]]] | None = None,
) -> Path:
    return built_page(
        root,
        {"nfs4:/A": "A", "ext4:/B": "B"}
        if any(r.target.fs_type == "ext4" for r in records)
        else {"nfs4:/A": "A"},
        raws,
        trial=records,
    )


@pytest.fixture(scope="module")
def paired_pages(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return {
        b: paired_page(tmp_path_factory.mktemp(b), paired_agents(b)) for b in AGENTS
    }


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "titles"),
    [
        ("agent.tools", ["Steady rank spread", "Steady stragglers"]),
        ("agent.session", []),
    ],
)
def test_tool_class_mix_caption_on_both_rank_rate_charts(
    paired_pages: dict[str, Path], benchmark: str, titles: list[str]
) -> None:
    """Both steady agent benchmarks sweep four placements with a local partner.
    The tools card explains the effect of the tool mix in both rank-rate charts."""
    caption = "a rank's turn rate also depends on which tool classes its agents drew"
    nodes = page_nodes(paired_pages[benchmark], benchmark)
    assert [
        text(heading)
        for fig in nodes
        if fig["tag"] == "figure"
        and any(text(n) == caption for n in walk(fig) if n["tag"] == "p")
        for heading in walk(fig)
        if heading["tag"] == "h4"
    ] == titles


@needs_node
@pytest.mark.parametrize("benchmark", AGENTS)
def test_steady_answers_read_p50_from_the_latency_lead(
    tmp_path: Path, benchmark: str
) -> None:
    """At the larger of two placements, the shared and node-local steady
    answer tiles read the p50 points of the latency lead."""
    records = paired_agents(benchmark, nodes_at=(1, 2))
    nodes = page_nodes(paired_page(tmp_path, records), benchmark, place="8r·2n")
    tiles = [n for n in nodes if n["attrs"].get("class") == "answer"]
    assert [
        (
            next(text(k) for k in walk(tile) if k["tag"] == "b"),
            tile["attrs"]["data-median"],
        )
        for tile in tiles
    ] == [("p50 50 ms", "50000000"), ("p50 12 ms", "12000000")]
    lead = next(n for n in nodes if n["tag"] == "figure")
    assert [
        m["data-median"]
        for m in scale_marks(lead, "latency")
        if m["data-stat"] == "p50" and "8r·2n" in m["data-x"]
    ] == ["50000000", "12000000"]


@needs_node
@pytest.mark.parametrize("benchmark", AGENTS)
def test_node_local_control_draws_gray_and_dashed_in_each_statistic_panel(
    paired_pages: dict[str, Path], benchmark: str
) -> None:
    fig = figure_by_title(
        page_nodes(paired_pages[benchmark], benchmark), "Steady latency"
    )
    panels = [n for n in fig if n["attrs"].get("class") == "stat-panel"]
    assert [text(n["children"][0]) for n in panels] == STATS
    for panel in panels:
        inner = list(walk(panel))
        assert [n["attrs"]["class"] for n in inner if n["tag"] == "polyline"] == [
            "line l1",
            "line lmuted alt",
        ]
        assert sorted(
            lines_of(n) for n in inner if n["attrs"].get("class") == "ink2 end"
        ) == ["trial A 1/rank", "trial B node-local control"]


@needs_node
@pytest.mark.parametrize(
    ("local_at", "negative", "axis", "bounds", "note"),
    [
        ((1, 2, 4, 8), False, "log", ("8000000", "4000000", "12000000"), ""),
        (
            (1, 2, 4, 8),
            True,
            "linear through 0",
            ("-6000000", "-10000000", "-2000000"),
            "",
        ),
        (
            (1, 2),
            False,
            "log",
            ("8000000", "4000000", "12000000"),
            "no node-local cell at 16r·4n, 32r·8n",
        ),
        (
            (1,),
            False,
            "",
            (),
            (
                "difference from node-local along nodes omitted: "
                "a node-local cell at 4r·1n only"
            ),
        ),
        (
            (),
            False,
            "",
            (),
            (
                "difference from node-local along nodes omitted: "
                "no node-local cell in the records"
            ),
        ),
    ],
    ids=["log", "linear", "partial", "one", "none"],
)
def test_storage_cost_along_nodes(
    tmp_path: Path,
    local_at: tuple[int, ...],
    negative: bool,
    axis: str,
    bounds: tuple[str, ...],
    note: str,
) -> None:
    """The steady cost chart draws paired p50 and p99 bounds and names missing
    placements. In the partial and one cases, shared cells at node
    counts without a node-local cell run at 2 agents per rank, so no node-local
    cell has their density, their costs stay unpaired, and each case's footnote
    shows."""
    benchmark = "agent.tools"
    records = paired_agents(
        benchmark,
        local_at=local_at,
        uncovered_agents=2 if local_at else 1,
        negative=negative,
    )
    out = paired_page(tmp_path, records)
    nodes = page_nodes(out, benchmark)
    if not axis:
        assert [
            text(n) for n in nodes if n["tag"] == "h4" and text(n) == COST_TITLE
        ] == []
        assert note in [text(n) for n in nodes if n["tag"] == "p"]
        return
    fig = figure_by_title(nodes, COST_TITLE)
    assert [text(n) for n in fig if n["attrs"].get("class") == "sub"] == [
        f"shared minus node-local · filled: p50 · open: p99 · {axis}"
    ]
    refs = [lines_of(n) for n in fig if n["attrs"].get("class") == "ink3 end"]
    assert refs == (["same as node-local"] if negative else [])
    plotted = [n["attrs"] for n in fig if n["attrs"].get("data-metric") == "cost"]
    assert len(plotted) == 2 * len(local_at)
    med, lo, hi = bounds
    assert {
        (m["data-median"], m["data-min"], m["data-max"])
        for m in plotted
        if m["data-x"].startswith("4 agents")
    } == {
        (med, lo, hi),
        tuple(str(int(v) + 7_000_000) for v in bounds),
    }
    if note:
        assert note in [text(n) for n in fig if n["tag"] == "p"]
    (table,) = [n for n in fig if n["tag"] == "table"]
    assert [text(n) for n in walk(table) if n["tag"] == "th"][:5] == [
        "system",
        "x",
        "median",
        "min",
        "max",
    ]


def agent_evidence(
    records: list[RunRecord], *, more_classes: bool = False
) -> dict[str, dict[str, list[Any]]]:
    raws: dict[str, dict[str, list[Any]]] = {}
    for r in records:
        n = r.ranks.num_nodes
        repeat = int(r.run_id.rsplit("-", 1)[1])
        docs = []
        for rank in range(r.ranks.world_size):
            ops = 18 if rank == 0 else 30
            doc: dict[str, Any] = {"agent_ops": [ops], "agent_think_ns": [0]}
            if r.scenario == "agent.tools":
                counts = (
                    {"edit": 4, "list": 4, "test": 4, "search": 4, "view": ops - 16}
                    if more_classes
                    else {"test": 1, "view": ops - 10, "search": 9}
                )
                doc.update(
                    class_calls=counts,
                    class_cpu={},
                    class_span_ns={},
                    mix_planned={k: 100 / len(counts) for k in counts}
                    if more_classes
                    else {"test": 10.0, "view": 60.0, "search": 30.0},
                    class_latency={
                        k: asdict(latency_histogram([i * n * 1000000] * calls))
                        for i, (k, calls) in enumerate(counts.items(), 1)
                    },
                )
            else:
                ns = (n + repeat + 1) * 1_000_000 * ops
                doc["step_part_ns"] = {"edit": {"ns": ns}, "walk": {"ns": 2 * ns}}
            docs.append(doc)
        raws[r.run_id] = {"steady": docs}
    return raws


def figure_columns(fig: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [n for n in fig if n["attrs"].get("class") == "facet"]


def scale_marks(node: dict[str, Any], metric: str) -> list[dict[str, Any]]:
    return [n["attrs"] for n in walk(node) if n["attrs"].get("data-metric") == metric]


AGENT_TICKS = [
    "4 agents · 4r·1n · 1/rank · 4/node",
    "8 agents · 8r·2n · 1/rank · 4/node",
    "16 agents · 16r·4n · 1/rank · 4/node",
    "32 agents · 32r·8n · 1/rank · 4/node",
]


@needs_node
def test_tool_class_lines_along_nodes(tmp_path: Path) -> None:
    benchmark = "agent.tools"
    records = paired_agents(benchmark)
    raws = agent_evidence(records)
    all_ = paired_page(tmp_path / "all", records, raws)
    fig = figure_by_title(
        page_nodes(all_, benchmark), "Steady turn latency by tool class"
    )
    panels = [n for n in fig if n["attrs"].get("class") == "stat-panel"]
    assert [text(p["children"][0]) for p in panels] == ["p50", "p99"]
    assert "Each statistic pools the class's turns over repeats." in [
        text(n) for n in fig if n["tag"] == "p"
    ]
    for panel, present in zip(panels, (["view", "search", "test"], ["view", "search"])):
        columns = figure_columns(list(walk(panel)))
        assert [text(c["children"][0]) for c in columns] == present
        for c in columns:
            plotted = scale_marks(c, "class_latency")
            assert [m["data-x"] for m in plotted] == AGENT_TICKS * 2
            assert {m["data-stat"] for m in plotted} == {text(panel["children"][0])}
            assert all(
                m["data-min"] == m["data-median"] == m["data-max"] for m in plotted
            )
            assert [n["attrs"]["class"] for n in walk(c) if n["tag"] == "polyline"] == [
                "line l1",
                "line lmuted alt",
            ]
    assert "test · trial A · 4r·1n: p99 n/a · 12 turns" in [
        text(n) for n in fig if n["tag"] == "p"
    ]
    assert "view · 4 agents · 4r·1n · 1/rank · 4/node" in [
        text(n) for n in fig if n["tag"] == "td"
    ]
    one = paired_page(
        tmp_path / "one", [r for r in records if r.ranks.num_nodes == 1], raws
    )
    ladder = figure_by_title(
        page_nodes(one, benchmark), "Steady turn latency by tool class"
    )
    assert [
        lines_of(n)
        for n in ladder
        if n["tag"] == "text" and n["text"] in {"view", "search", "test"}
    ] == ["view", "search", "test"]
    assert (
        "p50 and p99 of the turns pooled over repeats · per turn of the class · log"
        in [text(n) for n in ladder if n["attrs"].get("class") == "sub"]
    )


@needs_node
def test_class_lines_name_both_missing_percentile_cases(tmp_path: Path) -> None:
    """On a two-placement tools sweep, edit has one and 1,200 calls without
    timings. The footnotes format both counts and name the test class's p99 floor."""
    benchmark = "agent.tools"
    records = paired_agents(benchmark, nodes_at=(1, 2), local_at=())
    raws = agent_evidence(records, more_classes=True)
    for r in records:
        for rank, doc in enumerate(raws[r.run_id]["steady"]):
            del doc["class_latency"]["edit"]
            doc["class_calls"]["edit"] = (
                50 if r.ranks.num_nodes == 2 else int(rank == 0 and r is records[0])
            )
    out = paired_page(tmp_path, records, raws)
    fig = figure_by_title(
        page_nodes(out, benchmark), "Steady turn latency by tool class"
    )
    assert [
        text(n)
        for n in fig
        if n["tag"] == "p" and text(n).startswith(("edit ·", "test ·"))
    ] == [
        "test · trial · 4r·1n: p99 n/a · 48 turns",
        "test · trial · 8r·2n: p99 n/a · 96 turns",
        "edit · trial · 4r·1n: p50 and p99 n/a · 1 turn",
        "edit · trial · 8r·2n: p50 and p99 n/a · 1,200 turns",
    ]


@needs_node
@pytest.mark.parametrize(
    ("with_p90", "stats", "expected"),
    [
        pytest.param(
            True,
            ["p50", "p90", "p99"],
            [["20 ms", "25 ms", "30 ms"], ["50 ms", "55 ms", "60 ms"]],
            id="p90",
        ),
        pytest.param(
            False,
            ["p50", "p99"],
            [["20 ms", "30 ms"], ["50 ms", "60 ms"]],
            id="no-p90",
        ),
    ],
)
def test_class_lead_numbers_give_the_p90_between_p50_and_p99(
    tmp_path: Path, with_p90: bool, stats: list[str], expected: list[list[str]]
) -> None:
    """The class lead draws p50 and p99 for each tool class.

    When the records hold a p90, the numbers table gives each cell's turn p50,
    p90, and p99. Those are 20, 25, and 30 ms at one node and 50, 55, and 60 ms
    at two nodes. When the records hold no p90, the table gives p50 and p99 and
    has no p90 column.
    """
    benchmark = "agent.tools"
    records = paired_agents(benchmark, nodes_at=(1, 2), local_at=())
    for i, record in enumerate(records):
        phases = list(record.phases)
        steady = next(j for j, phase in enumerate(phases) if phase.name == "steady")
        phase = phases[steady]
        latency = phase.latency
        assert latency.p50_ns is not None and latency.p99_ns is not None
        latency = latency.model_copy(
            update={
                "p90_ns": (latency.p50_ns + latency.p99_ns) // 2 if with_p90 else None
            }
        )
        phases[steady] = phase.model_copy(update={"latency": latency})
        records[i] = record.model_copy(update={"phases": phases})

    raws = agent_evidence(records)
    page = paired_page(tmp_path, records, raws)
    nodes = page_nodes(page, benchmark)
    figure_by_title(nodes, "Steady turn latency by tool class")
    (table,) = [
        n
        for n in nodes
        if n["tag"] == "table"
        and n["attrs"].get("class") == "nums"
        and any(text(c) == "scale" for c in n["children"][0]["children"])
    ]
    header, *body = table["children"]
    head = [text(c) for c in header["children"]]
    scale = head.index("scale")
    rows = [
        [text(c) for c in tr["children"]] for tr in body if len(tr["children"]) > scale
    ]
    assert [name for name in head if name in ("p50", "p90", "p99")] == stats
    columns = [head.index(stat) for stat in stats]
    assert [[row[i] for i in columns] for row in rows] == expected


@needs_node
def test_class_chart_keeps_both_statistics_in_each_class_column(tmp_path: Path) -> None:
    benchmark = "agent.tools"
    records = paired_agents(benchmark, ranks_per_node=10)
    out = paired_page(tmp_path, records, agent_evidence(records, more_classes=True))
    fig = figure_by_title(
        page_nodes(out, benchmark), "Steady turn latency by tool class"
    )
    assert [n for n in fig if n["attrs"].get("class") == "stat-panel"] == []
    columns = figure_columns(fig)
    assert [text(c["children"][0]) for c in columns] == [
        "view",
        "search",
        "list",
        "test",
        "edit",
    ]
    assert [len(n["children"]) for n in fig if n["attrs"].get("class") == "facets"] == [
        1,
        1,
        1,
        1,
        1,
    ]
    for column in columns:
        assert [m["data-stat"] for m in scale_marks(column, "class_latency")] == (
            ["p50"] * 4 + ["p99"] * 4
        ) * 2
        assert [
            n["attrs"]["class"] for n in walk(column) if n["tag"] == "polyline"
        ] == [
            "line l1",
            "line l1",
            "line lmuted alt",
            "line lmuted alt",
        ]
    assert [text(n) for n in fig if n["tag"] == "p"].count(
        "p50 ● · p99 ▲, each pooled over repeats"
    ) == 1


@needs_node
def test_step_parts_along_nodes(tmp_path: Path) -> None:
    records = paired_agents("agent.session")
    out = paired_page(tmp_path, records, agent_evidence(records))
    fig = figure_by_title(
        page_nodes(out, "agent.session"), "Step time by part along nodes"
    )
    columns = figure_columns(fig)
    assert [text(c["children"][0]) for c in columns] == ["walk", "edit"]
    for c, bounds in zip(
        columns, [("6000000", "4000000", "8000000"), ("3000000", "2000000", "4000000")]
    ):
        plotted = scale_marks(c, "step_part_ms")
        assert [m["data-x"] for m in plotted] == AGENT_TICKS * 2
        assert [
            (m["data-median"], m["data-min"], m["data-max"])
            for m in plotted
            if m["data-x"] == AGENT_TICKS[0]
        ] == [bounds, bounds]
        assert [n["attrs"]["class"] for n in walk(c) if n["tag"] == "polyline"] == [
            "line l1",
            "line lmuted alt",
        ]


@needs_node
@pytest.mark.parametrize("benchmark", AGENTS)
def test_slowest_agent_along_nodes(tmp_path: Path, benchmark: str) -> None:
    records = paired_agents(benchmark, ranks_per_node=2)
    out = paired_page(tmp_path, records, agent_evidence(records))
    fig = figure_by_title(
        page_nodes(out, benchmark), "Slowest agent ÷ median agent along nodes"
    )
    assert [text(n) for n in fig if n["attrs"].get("class") == "sub"] == [
        {
            "agent.session": "steps · linear from 0",
            "agent.tools": "turns · linear from 0",
        }[benchmark]
    ]
    plotted = [
        n["attrs"] for n in fig if n["attrs"].get("data-metric") == "slowest_ratio"
    ]
    assert [m["data-x"] for m in plotted] == [
        "4 agents · 4r·2n · 1/rank · 2/node",
        "8 agents · 8r·4n · 1/rank · 2/node",
        "16 agents · 16r·8n · 1/rank · 2/node",
    ] * 2
    assert [m["data-median"] for m in plotted] == ["0.6"] * 6
    assert [lines_of(n) for n in fig if n["attrs"].get("class") == "ink3 end"] == [
        "median agent"
    ]
    assert [
        lines_of(n)
        for n in fig
        if n["attrs"].get("class") == "ink3" and n["attrs"].get("text-anchor") == "end"
    ] == ["0", "0.2", "0.4", "0.6", "0.8", "1"]
    assert (
        "A placement with fewer than 3 active agents has no mark, "
        "since the slowest-agent test does not apply there."
    ) in [text(n) for n in fig if n["tag"] == "p"]
