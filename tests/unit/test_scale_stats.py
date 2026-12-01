# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The Dossier's latency, rank spread, and stragglers charts and tables."""

import json
import re
from itertools import pairwise
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
from support.catalog_fixtures import (
    cached_stat_records,
    check,
    checkpoint_load,
    replicate,
)
from support.catalog_fixtures import repeats as catalog_repeats
from support.fake_dom import charts, dom
from support.hazards import LOCK, STALE, append_outcome, with_hazards
from support.node import needs_node
from support.records import (
    AS_IS,
    COLD,
    Rank,
    fio_top_bin_doc,
    make_phase,
    make_record,
    make_run_id,
)
from test_delay_views import doc as delay_doc
from test_delay_views import report as delay_report
from test_drawer import all_lost_claim, claim_and_stat_slow_ops
from test_graphs_page import (
    IN_FORCE,
    built_page,
    drawn,
    first_chart,
    graphs_view,
    ideal_points,
    lines_of,
    on_mount,
    side,
    text,
    walk,
)
from test_rename_race import reader
from test_run_page import degraded, explore, first_detail, job_html

from prism_bench.dashboard.drawer_data import value_repeat
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.graphs_page import render_graphs
from prism_bench.dashboard.run_page import run_view
from prism_bench.dashboard.stragglers import RankOmission, reduce_stragglers
from prism_bench.errors import ErrorKind
from prism_bench.record import (
    AppendNode,
    AppendOutcome,
    CacheInfo,
    ClientCounters,
    DirectionRecord,
    ErrorInfo,
    NodeCounters,
    PhaseHazards,
    RunRecord,
    SlowOpRecord,
)
from prism_bench.report import render_answers
from prism_bench.scenarios import load_scenario
from prism_bench.summary import build_summary

SCALE_CARDS = [
    ("metadata.create", "create", "Create latency"),
    ("metadata.delete", "delete", "Delete latency"),
    ("metadata.list", "list", "List latency"),
    ("metadata.mkdir", "mkdir", "Mkdir latency"),
    ("metadata.mkdir_tree", "mkdir_tree", "Mkdir_tree latency"),
    ("metadata.rename", "rename", "Rename latency"),
    ("metadata.stat", "stat", "Stat latency"),
    ("data.read", "read-67108864", "Read latency"),
    ("data.write", "write-67108864", "Write latency"),
]


@pytest.mark.parametrize(
    ("benchmark", "phase", "params", "lead", "metrics"),
    [
        (
            "workflow.copy_tree",
            "copy",
            {"method": "copy"},
            "latency",
            ("ops_per_s", "throughput_bps"),
        ),
        (
            "workflow.git_clone",
            "clone",
            {"mode": "clone"},
            "latency",
            ("ops_per_s",),
        ),
        (
            "workflow.git_clone",
            "status",
            {"mode": "status"},
            "latency",
            ("ops_per_s",),
        ),
        (
            "workflow.tar",
            "tar",
            {},
            "latency",
            ("ops_per_s", "throughput_bps"),
        ),
        (
            "workflow.untar",
            "untar",
            {},
            "latency",
            ("ops_per_s", "throughput_bps"),
        ),
        ("workflow.python_import", "import", {}, "latency", ()),
        (
            "workflow.conda",
            "install",
            {"spec": "env.yml"},
            "duration_ns",
            (),
        ),
        (
            "workflow.conda",
            "clone",
            {"spec": "env.yml"},
            "duration_ns",
            (),
        ),
        (
            "workflow.conda",
            "import",
            {"spec": "env.yml"},
            "duration_ns",
            (),
        ),
        (
            "checkpoint.dcp_save",
            "save",
            {"device": "cpu"},
            "latency_with_max",
            ("throughput_bps", "throughput_per_node"),
        ),
        (
            "checkpoint.dcp_load",
            "load",
            {"device": "cpu"},
            "latency_with_max",
            ("throughput_bps", "throughput_per_node"),
        ),
        (
            "checkpoint.dcp_load_full",
            "load",
            {"device": "cpu"},
            "throughput_per_node",
            ("throughput_per_node",),
        ),
        (
            "checkpoint.torch_save",
            "save",
            {"writer": "all_ranks"},
            "latency_with_max",
            ("throughput_bps", "throughput_per_node"),
        ),
        (
            "checkpoint.torch_load",
            "load",
            {"writer": "all_ranks"},
            "latency_with_max",
            ("throughput_per_node",),
        ),
    ],
)
def test_workflow_and_checkpoint_cards_draw_each_placement(
    tmp_path: Path,
    benchmark: str,
    phase: str,
    params: dict[str, str],
    lead: str,
    metrics: tuple[str, ...],
) -> None:
    """Four, eight, and sixteen ranks each do 20 ops. At two nodes p99
    lacks samples. At eight nodes each rank takes four times as long."""
    runs = [
        r
        for nodes, seconds in ((2, 1), (4, 1), (8, 4))
        for r in catalog_repeats(
            3,
            benchmark,
            phase,
            2 * nodes,
            nodes,
            20,
            duration_ns=seconds * 10**9,
            nbytes=1_000_000,
            params=params,
        )
    ]
    out = built_page(tmp_path, a=runs)
    (bench,) = graphs_view(out)["benchmarks"]
    (part,) = bench["parts"]
    spec = part["lead"]["spec"]
    assert spec.get("y", spec["x"])["metric"] == lead
    charts = {
        d["spec"]["y"]["metric"]: d["spec"]
        for d in (part["lead"], *part["support"])
        if d["spec"].get("panel") == "spread"
    }
    spread = {"rank_spread"} if not benchmark.startswith("checkpoint.dcp_") else set()
    first = {"first_op"} if benchmark != "workflow.conda" else set()
    with_max = lead == "latency_with_max" or benchmark in (
        "workflow.conda",
        "checkpoint.dcp_load_full",
    )
    latency_metric = "latency_with_max" if with_max else "latency"
    assert charts.keys() == {latency_metric, *spread, *first, *metrics}
    latency = charts[latency_metric]
    assert any(d["spec"]["type"] == "stragglers" for d in part["support"])
    assert (
        "p99 omitted at 4r·2n: needs 100 ops per repeat; repeats have 80"
        in latency["footnotes"]
    )
    assert [
        (s["stat"], [p["median"] for p in s["points"]]) for s in latency["series"]
    ] == [
        ("p50", [50e6, 50e6, 200e6]),
        ("p90", [50e6, 50e6, 200e6]),
        ("p99", [50e6, 200e6]),
        *([("max", [50e6, 50e6, 200e6])] if with_max else []),
    ]
    for metric, ideal, values in (
        ("ops_per_s", 4, [80, 160, 80]),
        ("throughput_bps", 4, [4_000_000, 8_000_000, 4_000_000]),
        ("throughput_per_node", 1, [2_000_000, 2_000_000, 500_000]),
    ):
        if metric in metrics:
            (series,) = charts[metric]["series"]
            assert [p["median"] for p in series["points"]] == values
            assert (series["slope"]["ideal"], charts[metric]["x"]["values"]) == (
                ideal,
                [2, 4, 8],
            )
    if "ops_per_s" in metrics:
        assert charts["ops_per_s"]["y"]["unit"] == "ops/s"


@needs_node
@pytest.mark.parametrize("cache", [COLD, AS_IS], ids=["cold", "as-is"])
def test_workflow_rate_scale_calls_follow_client_cache(
    tmp_path: Path, cache: CacheInfo
) -> None:
    """A 2, 4, and 8 node sweep measures 20, 40, and 20 ops/s."""
    benchmark = "workflow.tar"
    runs = [
        r.model_copy(
            update={"phases": [r.phases[0].model_copy(update={"cache": cache})]}
        )
        for nodes, seconds in ((2, 1), (4, 1), (8, 4))
        for r in catalog_repeats(
            3, benchmark, "tar", nodes, nodes, 10, duration_ns=seconds * 10**9
        )
    ]
    out = built_page(tmp_path, a=runs)
    fig = stat_figure(out, benchmark, "Tar op rate")
    slopes = [text(n).strip() for n in fig if n["attrs"].get("class") == "slopes"]
    readouts = [
        n["attrs"]["aria-label"] for n in fig if n["attrs"].get("class") == "hit"
    ]
    assert [n["attrs"]["data-median"] for n in fig if "data-median" in n["attrs"]] == [
        "20",
        "40",
        "20",
    ]
    assert slopes == ["a ×1 of ideal ×4 · 25% efficiency · 2 to 8 nodes at 1 rank/node"]
    assert len(ideal_points(fig)) == 1
    if cache == AS_IS:
        assert len(readouts) == 3
        assert all("client cache can serve the source reads" in r for r in readouts)
    stragglers = straggler_figure(out, benchmark, place="2r·2n")
    assert straggler_tables(stragglers)[1][1] == [
        "0",
        "h0",
        "10 ops/s",
        "1×",
        "10",
        "1 s",
    ]


@needs_node
@pytest.mark.parametrize(
    ("second_rate", "efficiency", "slope_label"),
    [
        (
            379.98,
            "47%",
            "a ×3.8 of ideal ×8 · 47% efficiency · 2 to 16 nodes at 1 rank/node",
        ),
        (
            100.0,
            "13%",
            "a ×1 of ideal ×8 · 13% efficiency · 2 to 16 nodes at 1 rank/node",
        ),
    ],
    ids=["unrounded", "half"],
)
def test_workflow_rate_efficiency_matches_the_run_page_table(
    tmp_path: Path, second_rate: float, efficiency: str, slope_label: str
) -> None:
    """At an eightfold node step, the graphs page and the run page's scaling
    table show the same efficiency from the unrounded medians. Both round a half
    percent away from zero."""
    benchmark = "workflow.tar"
    runs = [
        r.model_copy(
            update={"phases": [r.phases[0].model_copy(update={"ops_per_s": rate})]}
        )
        for nodes, rate in ((2, 100.0), (16, second_rate))
        for r in catalog_repeats(3, benchmark, "tar", nodes, nodes, 10)
    ]
    (run,) = build_explorer(build_summary(runs), {f"{r.run_id}.json": r for r in runs})
    (part,) = run_view(run).benchmarks[0].parts
    (line,) = next(sweep.lines for sweep in part.sweeps if sweep.x == "nodes")
    assert [(row.x, row.efficiency) for row in line.rows] == [
        ("2", "100%"),
        ("16", efficiency),
    ]

    fig = stat_figure(built_page(tmp_path, a=runs), benchmark, "Tar op rate")
    assert [text(n).strip() for n in fig if n["attrs"].get("class") == "slopes"] == [
        slope_label,
    ]


@pytest.mark.parametrize(
    ("benchmark", "param", "levels"),
    [
        ("checkpoint.dcp_load", "device", ("cpu", "cuda")),
        ("checkpoint.torch_load", "writer", ("rank0", "all_ranks")),
    ],
)
def test_checkpoint_stat_lines_keep_parameter_facets(
    tmp_path: Path, benchmark: str, param: str, levels: tuple[str, str]
) -> None:
    """Each level times a different load. Its p50 stays separate across nodes."""
    devices = ("cpu",) if param == "device" else ("cpu", "cuda")
    runs = [
        r
        for level, seconds in zip(levels, (1, 2), strict=True)
        for device in devices
        for nodes in (2, 4)
        for r in catalog_repeats(
            3,
            benchmark,
            "load",
            nodes,
            nodes,
            10,
            duration_ns=seconds * 10**9,
            nbytes=10**6,
            params={"device": device, param: level},
        )
    ]
    out = built_page(tmp_path, a=runs)
    (benchmark_view,) = graphs_view(out)["benchmarks"]
    (part,) = benchmark_view["parts"]
    specs = [d["spec"] for d in (part["lead"], *part["support"])]
    for metric in ("latency_with_max", "first_op"):
        (chart,) = [s for s in specs if s.get("y", {}).get("metric") == metric]
        assert chart["facets"]["param"] == param
        if param == "writer":
            assert [h["param"] for h in chart["held"]] == ["device"]
        assert {
            s["facet"]: [p["median"] for p in s["points"]]
            for s in chart["series"]
            if s["stat"] == "p50"
        } == {levels[0]: [100e6, 100e6], levels[1]: [200e6, 200e6]}


def records(
    benchmark: str,
    phase: str,
    *cells: tuple[int, int, int],
    system: str = "a",
    factor: int = 1,
) -> list[RunRecord]:
    """Build cells given as (nodes, ops per rank, repeats), with 10 ranks per node.
    The ten ranks on each node take 1 through 10 ms per op, times nodes and factor.
    """
    size = int(phase.split("-")[1]) if benchmark.startswith("data.") else 0
    params = {"file_size": [size], "io_mode": "direct"} if size else {}
    out: list[RunRecord] = []
    for nodes, ops, repeats in cells:
        key = f"{system}-{phase}-{nodes}"
        measured = make_phase(
            [
                (node, i * ops * nodes * factor * 1_000_000, ops * size, ops)
                for node in range(nodes)
                for i in range(1, 11)
            ],
            name=phase,
        )
        out.extend(
            make_record(
                measured,
                scenario=benchmark,
                params=params,
                run_id=make_run_id(benchmark, key, i),
            ).model_copy(update={"workload": load_scenario(benchmark).workload})
            for i in range(repeats)
        )
    return out


def stat_figure(out: Path, benchmark: str, title: str) -> list[dict[str, Any]]:
    nodes, _ = drawn(out, f"?view=bench&b={benchmark}", read_url=False)
    return figure_by_title(nodes, title)


def figure_by_title(nodes: list[dict[str, Any]], title: str) -> list[dict[str, Any]]:
    (fig,) = [
        list(walk(n))
        for n in nodes
        if n["tag"] == "figure"
        and any(k["tag"] == "h4" and text(k) == title for k in walk(n))
    ]
    return fig


def scale_cards(root: Path) -> Path:
    """One system ran the nine benchmarks at 10, 20, 40, and 80 ranks.
    The lock job makes 40r·4n the default placement.
    """
    return built_page(
        root,
        a=catalog_repeats(3, "coord.lock", "lock", 40, 4, 100)
        + [
            r
            for benchmark, phase, _ in SCALE_CARDS
            for r in records(
                benchmark, phase, (1, 10, 3), (2, 10, 3), (4, 10, 3), (8, 10, 3)
            )
        ],
    )


@pytest.fixture(scope="module")
def four_scale_placements(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = scale_cards(tmp_path_factory.mktemp("four-scale-placements"))
    assert graphs_view(out)["overview"]["default"] == "40r·4n"
    return out


@needs_node
@pytest.mark.parametrize("place", ["", "80r·8n"], ids=["default", "largest"])
@pytest.mark.parametrize(
    ("benchmark", "title"),
    [
        (
            b,
            {
                "metadata.list": "List op rate",
                "metadata.stat": "Stat op rate",
                "data.write": "Write throughput",
            }.get(b, t),
        )
        for b, _, t in SCALE_CARDS
    ],
    ids=[b for b, _, _ in SCALE_CARDS],
)
def test_scale_chart_moves_to_the_side_panel(
    four_scale_placements: Path, benchmark: str, title: str, place: str
) -> None:
    search = urlencode({"view": "bench", "b": benchmark, "place": place})
    nodes, _ = drawn(four_scale_placements, f"?{search}", read_url=False)
    parts = [n for n in nodes if n["attrs"].get("class") == "dossier"]
    assert parts
    for part in parts:
        (aside,) = [n for n in walk(part) if n["tag"] == "aside"]
        fig = figure_by_title(list(walk(aside)), title)
        (plot,) = [
            n
            for n in fig
            if n["tag"] == "svg" and n["attrs"].get("role") in ("group", "img")
        ]
        if benchmark != "data.write":
            assert plot["attrs"]["height"] == "236"
        (chart_title,) = [text(n) for n in fig if n["attrs"].get("class") == "ftitle"]
        (support,) = [
            n for n in walk(part) if n["attrs"].get("class") == "grid12 support"
        ]
        assert chart_title not in [
            text(n) for n in walk(support) if n["attrs"].get("class") == "ftitle"
        ]


@pytest.fixture(scope="module")
def two_scale_systems(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return built_page(
        tmp_path_factory.mktemp("two-scale-systems"),
        **{
            system: records(
                "metadata.mkdir",
                "mkdir",
                (1, 10, 3),
                (2, 10, 3),
                (4, 10, 3),
                system=system,
                factor=factor,
            )
            for system, factor in (("a", 1), ("b", 2))
        },
    )


@needs_node
def test_two_systems_draw_one_panel_per_statistic(two_scale_systems: Path) -> None:
    nodes, _ = drawn(two_scale_systems, "?view=bench&b=metadata.mkdir", read_url=False)
    (aside,) = [n for n in nodes if n["tag"] == "aside"]
    assert [
        (n["attrs"]["width"], n["attrs"]["height"])
        for n in walk(aside)
        if n["tag"] == "svg" and n["attrs"].get("role") == "group"
    ] == [("360", "146")] * 3
    (support,) = [n for n in nodes if n["attrs"].get("class") == "grid12 support"]
    spread = figure_by_title(list(walk(support)), "Mkdir rank spread")
    assert [n["attrs"]["width"] for n in spread if n["tag"] == "svg"] == ["101"] * 3
    for title, stats in (
        ("Mkdir latency", ["p50", "p90", "p99"]),
        ("Mkdir rank spread", ["slowest rank", "10th percentile rank", "fastest rank"]),
    ):
        fig = figure_by_title(nodes, title)
        assert [text(n) for n in fig if n["attrs"].get("class") == "stat-head"] == stats
        plots = [
            n for n in fig if n["tag"] == "svg" and n["attrs"].get("role") == "group"
        ]
        assert len(plots) == 3
        ticks = []
        for stat, plot in zip(stats, plots, strict=True):
            items = list(walk(plot))
            assert [n["attrs"]["class"] for n in items if n["tag"] == "polyline"] == [
                "line l1",
                "line l2",
            ]
            assert sorted(
                lines_of(n) for n in items if n["attrs"].get("class") == "ink2 end"
            ) == ["a", "b"]
            assert [
                (
                    n["tag"],
                    n["attrs"]["data-series"],
                    n["attrs"]["data-stat"],
                    n["attrs"]["class"],
                )
                for n in items
                if "data-stat" in n["attrs"]
            ] == [("circle", "a", stat, "mark s1")] * 3 + [
                ("rect", "b", stat, "mark s2")
            ] * 3
            ticks.append(
                [
                    text(n)
                    for n in items
                    if n["attrs"].get("class") == "ink3"
                    and n["attrs"].get("text-anchor") == "end"
                ]
            )
            if title == "Mkdir rank spread":
                (ref,) = [n for n in items if n["attrs"].get("class") == "ref"]
                assert ref["attrs"]["x1"] != ref["attrs"]["x2"]
                assert [
                    lines_of(n) for n in items if n["attrs"].get("class") == "ink3 end"
                ] == ["median rank"]
        assert ticks[0] and ticks[0] == ticks[1] == ticks[2]
        assert [
            text(n) for n in fig if n["tag"] == "p" and "over repeats" in text(n)
        ] == ["Each value is the median over repeats."]
        change_lists = [n for n in fig if n["attrs"].get("class") == "slopes"]
        if title == "Mkdir latency":
            (changes,) = change_lists
            assert [text(n).strip() for n in changes["children"]] == [
                f"{s} p50 ×4 · p90 ×4 · p99 ×4 · 1 to 4 nodes at 10 ranks/node · flat is ideal"
                for s in "ab"
            ]
        else:
            assert change_lists == []


@needs_node
def test_four_systems_keep_all_lines_in_each_statistic_panel(tmp_path: Path) -> None:
    out = built_page(
        tmp_path,
        **{
            system: records(
                "metadata.mkdir",
                "mkdir",
                (1, 10, 3),
                (2, 10, 3),
                system=system,
                factor=factor,
            )
            for factor, system in enumerate("abcd", 1)
        },
    )
    fig = stat_figure(out, "metadata.mkdir", "Mkdir latency")
    assert [text(n) for n in fig if n["attrs"].get("class") == "stat-head"] == [
        "p50",
        "p90",
        "p99",
    ]
    assert [
        [n["attrs"]["class"] for n in walk(svg) if n["tag"] == "polyline"]
        for svg in fig
        if svg["tag"] == "svg" and svg["attrs"].get("role") == "group"
    ] == [["line l1", "line l2", "line l3", "line l4"]] * 3
    assert not any("others gray" in text(n) for n in fig if n["tag"] == "p")


@needs_node
@pytest.mark.parametrize(
    ("column", "height"), [("span8", "229"), ("span4 side", "229")]
)
def test_rank_spread_panels_stack_outside_support(
    two_scale_systems: Path, column: str, height: str
) -> None:
    """Render the same rank spread chart in each of the Dossier's top columns.
    The synthetic lead has no answer rows because they hold latencies.
    """
    view = graphs_view(two_scale_systems)
    (part,) = view["benchmarks"][0]["parts"]
    spread = next(
        d for d in part["support"] if d["spec"]["title"].startswith("Mkdir rank spread")
    )
    part["support"].remove(spread)
    if column == "span8":
        part["support"].insert(0, part["lead"])
        part["lead"] = spread
        part["numbers"] = []
    else:
        part["support"].insert(0, spread)
    page = (two_scale_systems / "explorer" / "graphs.html").read_text()
    page = re.sub(
        r'(?<=id="graphs-view">).*?(?=</script>)', lambda _: json.dumps(view), page
    )
    nodes = walk(dom(page, "families", "?view=bench&b=metadata.mkdir"))
    box = next(n for n in nodes if n["attrs"].get("class") == column)
    fig = figure_by_title(list(walk(box)), "Mkdir rank spread")
    assert [
        (n["attrs"]["width"], n["attrs"]["height"])
        for n in fig
        if n["tag"] == "svg" and n["attrs"].get("role") == "group"
    ] == [("360", height)] * 3


@needs_node
def test_one_drawn_system_keeps_one_plot_and_its_glyph_legend(
    two_scale_systems: Path,
) -> None:
    nodes, _ = drawn(
        two_scale_systems, "?view=bench&b=metadata.mkdir&hide=b", read_url=False
    )
    fig = figure_by_title(nodes, "Mkdir latency")
    (plot,) = [
        n for n in fig if n["tag"] == "svg" and n["attrs"].get("role") == "group"
    ]
    assert [n["attrs"]["class"] for n in walk(plot) if n["tag"] == "polyline"] == [
        "line l1"
    ] * 3
    assert sorted(
        lines_of(n) for n in walk(plot) if n["attrs"].get("class") == "ink2 end"
    ) == ["p50", "p90", "p99"]
    assert "p50 ● · p90 ◆ · p99 ▲, each the median over repeats" in [
        text(n) for n in fig if n["tag"] == "p"
    ]


@needs_node
def test_statistic_panels_follow_drawn_facet_columns(tmp_path: Path) -> None:
    out = built_page(
        tmp_path,
        **{
            system: [
                r.model_copy(
                    update={
                        "params": {"fsync_dir": fsync},
                        "run_id": f"{r.run_id}-{fsync}",
                    }
                )
                for fsync in levels
                for r in records(
                    "metadata.create", "create", (1, 10, 3), (2, 10, 3), system=system
                )
            ]
            for system, levels in (("a", (False, True)), ("b", (True,)))
        },
    )
    fig = stat_figure(out, "metadata.create", "Create latency")
    panels = [n for n in fig if n["attrs"].get("class") == "stat-panel"]
    assert [text(n) for n in fig if n["attrs"].get("class") == "stat-head"] == [
        "p50",
        "p90",
        "p99",
    ]
    for panel in panels:
        columns = [n for n in walk(panel) if n["attrs"].get("class") == "facet"]
        assert [text(n) for n in walk(panel) if n["tag"] == "h5"] == [
            "No dir fsync",
            "Dir fsync",
        ]
        assert [
            [n["attrs"]["class"] for n in walk(col) if n["tag"] == "polyline"]
            for col in columns
        ] == [["line l1"], ["line l1", "line l2"]]
    (changes,) = [n for n in fig if n["attrs"].get("class") == "slopes"]
    assert [text(n).strip() for n in changes["children"]] == [
        f"{system} {facet} · p50 ×2 · p90 ×2 · p99 ×2 · 1 to 2 nodes at 10 ranks/node · flat is ideal"
        for system, facet in (
            ("a", "No dir fsync"),
            ("a", "Dir fsync"),
            ("b", "Dir fsync"),
        )
    ]
    nodes, _ = drawn(
        out,
        "?view=bench&b=metadata.create&facet:metadata.create:create:fsync_dir=true",
        read_url=False,
    )
    fig = figure_by_title(nodes, "Create latency")
    assert [text(n) for n in fig if n["tag"] == "h5"] == ["No dir fsync"]
    assert sorted(
        lines_of(n) for n in fig if n["attrs"].get("class") == "ink2 end"
    ) == ["p50", "p90", "p99"]


@needs_node
def test_faceted_latency_moves_to_the_side_panel(tmp_path: Path) -> None:
    out = built_page(
        tmp_path,
        **{
            system: [
                r.model_copy(update={"params": {"fsync_dir": fsync}})
                for nodes, fsync in enumerate(levels, 1)
                for r in records(
                    "metadata.create", "create", (nodes, 10, 1), system=system
                )
            ]
            for system, levels in (("a", (False, True)), ("b", (True, True)))
        },
    )
    view = graphs_view(out)
    (part,) = view["benchmarks"][0]["parts"]
    (pair,) = [
        d
        for d in part["support"]
        if d["spec"]["id"].endswith(":pair:ops_per_s:fsync_dir")
    ]
    part["support"].remove(pair)
    page = (out / "explorer" / "graphs.html").read_text()
    page = re.sub(
        r'(?<=id="graphs-view">).*?(?=</script>)', lambda _: json.dumps(view), page
    )
    nodes = list(walk(dom(page, "families", "?view=bench&b=metadata.create")))
    (side,) = [n for n in nodes if n["tag"] == "aside"]
    assert [text(n) for n in walk(side) if n["tag"] == "h4"] == ["Create latency"]
    panels = [n for n in walk(side) if n["attrs"].get("class") == "stat-panel"]
    for panel, stat in zip(panels, ("p50", "p90", "p99"), strict=True):
        assert [
            text(n) for n in walk(panel) if n["attrs"].get("class") == "stat-head"
        ] == [stat]
        columns = [n for n in walk(panel) if n["attrs"].get("class") == "facet"]
        assert [text(n["children"][0]) for n in columns] == [
            "No dir fsync",
            "Dir fsync",
        ]
        for column in columns:
            (plot,) = [n for n in walk(column) if n["tag"] == "svg"]
            assert plot["attrs"]["height"] == "146"
    (support,) = [n for n in nodes if n["attrs"].get("class") == "grid12 support"]
    assert "Create latency" not in [text(n) for n in walk(support) if n["tag"] == "h4"]


@needs_node
def test_board_statistic_panel_matches_the_answer_tiles(tmp_path: Path) -> None:
    out = built_page(tmp_path, **cached_stat_records())
    dossier, _ = drawn(out, "?view=bench&b=metadata.stat&place=4r·2n", read_url=False)
    assert [
        text(n)
        for a in dossier
        if a["attrs"].get("class") == "answer"
        for n in a["children"]
        if n["tag"] == "b"
    ] == ["p99 13.1 µs", "p99 10.1 µs"]
    nodes, _ = drawn(out, "?view=board&pick=metadata.stat&place=4r·2n", read_url=False)
    fig = figure_by_title(nodes, "Stat latency")
    assert [text(n) for n in fig if n["attrs"].get("class") == "stat-head"] == ["p99"]
    (plot,) = [
        n for n in fig if n["tag"] == "svg" and n["attrs"].get("role") == "group"
    ]
    assert [
        n["attrs"]["data-stat"] for n in walk(plot) if "data-stat" in n["attrs"]
    ] == ["p99"] * 6
    assert "p50 and p90 in the Dossier" in [text(n) for n in fig if n["tag"] == "p"]
    assert [
        text(n["children"][0])
        for n in nodes
        if n["tag"] == "tr" and n["children"][0]["tag"] == "td"
    ] == ["nfs · p99"] * 3 + ["xfs · p99"] * 3


@needs_node
def test_cache_served_stat_leads_with_latency(tmp_path: Path) -> None:
    out = replicate(built_page(tmp_path, **cached_stat_records()))
    view = graphs_view(out)
    (part,) = view["benchmarks"][0]["parts"]
    assert part["lead"]["spec"]["stats"] == ["p50", "p90", "p99"]
    rate = part["support"][0]["spec"]
    assert rate["y"]["metric"] == "ops_per_s"
    assert rate["refs"] == []
    assert [s["slope"] for s in rate["series"]] == [None, None]
    pick = "&place=4r·2n"
    nodes, _ = drawn(out, "?view=bench&b=metadata.stat" + pick, read_url=False)
    assert [text(n) for n in first_chart(nodes) if n["tag"] == "h4"] == ["Stat latency"]
    stat = first_chart(nodes)
    assert any(
        "nfs p50 ×1.4 · p90 ×1.4 · p99 ×1.4" in text(n) and "flat is ideal" in text(n)
        for n in stat
        if n["attrs"].get("class") == "slopes"
    )
    figures = [list(walk(n)) for n in nodes if n["tag"] == "figure"]
    fig = next(
        f
        for f in figures
        if any(n["tag"] == "h4" and text(n) == "Stat op rate" for n in f)
    )
    assert [text(n) for n in fig if n["tag"] == "h4"] == ["Stat op rate"]
    assert not ideal_points(fig)
    assert not [n for n in fig if n["attrs"].get("class") == "slopes"]
    assert [
        text(n)
        for n in fig
        if n["attrs"].get("class") == "note" and "have this cell" not in text(n)
    ] == [
        "The client cache can serve this rate, so the chart draws no ideal ray or efficiency.",
        "nfs: 0.005 to 0.02 NFS metadata calls per op over its cells",
        "xfs: not NFS",
    ]
    x_title = "Nodes, log2 (2 ranks per node)"
    assert [text(n) for n in fig if n["tag"] == "text" and "per node" in text(n)] == [
        x_title
    ]
    assert all(
        "per node" not in text(n).replace(x_title, "")
        and "per node" not in n["attrs"].get("aria-label", "").replace(x_title, "")
        for n in fig
    )
    assert [
        text(n)
        for a in nodes
        if a["attrs"].get("class") == "answer"
        for n in a["children"]
        if n["tag"] == "b"
    ] == [
        "p99 13.1 µs",
        "p99 10.1 µs",
    ]
    assert [text(n) for n in nodes if n["attrs"].get("class") == "claim"] == [
        "xfs leads p99 at 4r·2n: 10.1 µs vs 13.1 µs"
    ]
    table = next(n for n in nodes if n["attrs"].get("class") == "nums")
    heads = [text(n) for n in walk(table) if n["tag"] == "th"]
    assert "value (p99)" in heads and "p99" not in heads
    board, _ = drawn(out, "?view=board&pick=metadata.stat" + pick, read_url=False)
    assert [text(n) for n in first_chart(board) if n["tag"] == "h4"] == ["Stat latency"]


@needs_node
@pytest.mark.parametrize("job", ["tiny", "full"])
def test_fio_smoke_job_leads_with_latency(tmp_path: Path, job: str) -> None:
    """A part of the packaged tiny job leads with its latency ladder at one placement
    and at two, keeps its section latency lines in support, and draws no ideal ray
    or slope on its rate charts. Job full keeps the rate lead, the ideal rays, and
    the slopes."""
    systems = {
        name: [
            record
            for ranks in (2, 4)
            for record in catalog_repeats(
                3,
                "fio.job",
                "write-iops",
                ranks,
                ranks,
                ops,
                nbytes=ops * 4096,
                params={"job": job},
            )
        ]
        for name, ops in (("a", 1000), ("b", 500))
    }
    out = replicate(built_page(tmp_path, **systems))
    (part,) = graphs_view(out)["benchmarks"][0]["parts"]
    nodes, _ = drawn(out, "?view=bench&b=fio.job&place=4r·4n", read_url=False)
    headings = [text(n) for n in first_chart(nodes) if n["tag"] == "h4"]
    if job == "tiny":
        assert headings == ["Tiny latency"]
        assert part["lead"]["spec"]["type"] == "ladder"
        (latency,) = [
            c["spec"]
            for c in part["support"]
            if c["spec"]["title"] == "Section latency"
        ]
        [[section, [lines]]] = latency["panels"]
        assert section == "write-iops"
        assert lines["spec"]["type"] == "slope"
        assert {s["stat"] for s in lines["spec"]["series"]} == {"p50", "p90", "p99"}
        grouped = part["support"][0]["spec"]
        fig = figure_by_title(nodes, "Tiny op rate")
        assert [
            text(n)
            for n in fig
            if n["attrs"].get("class") == "note" and "have this cell" not in text(n)
        ] == [
            (
                "The packaged tiny job is a smoke test, so the chart draws no ideal "
                "ray or efficiency."
            ),
            "a: not NFS",
            "b: not NFS",
        ]
    else:
        assert headings == ["Full op rate"]
        grouped = part["lead"]["spec"]
    assert (grouped["type"], grouped["x"]["metric"]) == ("group", "ops_per_s")

    (rate,) = [
        chart["spec"]
        for chart in part["support"]
        if chart["spec"]["title"] == "Section op rate"
    ]
    [[section, [chart]]] = rate["panels"]
    assert section == "write-iops"
    spec = chart["spec"]
    fig = figure_by_title(nodes, "Section op rate")
    slopes = [
        [text(c).strip() for c in n["children"]]
        for n in fig
        if n["attrs"].get("class") == "slopes"
    ]
    if job == "tiny":
        assert spec["refs"] == []
        assert [s["slope"] for s in spec["series"]] == [None, None]
        assert ideal_points(fig) == []
        assert slopes == []
    else:
        assert [(r["system"], r["kind"], r["label"]) for r in spec["refs"]] == [
            ("a", "ideal", "ideal ×2"),
            ("b", "ideal", "ideal ×2"),
        ]
        assert [(s["system"], s["slope"]["label"]) for s in spec["series"]] == [
            ("a", "×2 of ideal ×2 · 100% efficiency"),
            ("b", "×2 of ideal ×2 · 100% efficiency"),
        ]
        assert len(ideal_points(fig)) == 2
        assert slopes == [
            [
                "a ×2 of ideal ×2 · 100% efficiency · 2 to 4 nodes at 1 rank/node",
                "b ×2 of ideal ×2 · 100% efficiency · 2 to 4 nodes at 1 rank/node",
            ]
        ]

    one = built_page(
        tmp_path / "one", **{name: rs[-3:] for name, rs in systems.items()}
    )
    (part,) = graphs_view(one)["benchmarks"][0]["parts"]
    lead = part["lead"]["spec"]
    if job == "tiny":
        assert lead["type"] == "ladder"
        assert lead["title"].split(" · ", 1)[0] == "Tiny latency"
    else:
        assert (lead["type"], lead["x"]["metric"]) == ("group", "ops_per_s")


@needs_node
def test_cache_served_stat_lead_keeps_a_below_floor_p99_absent(tmp_path: Path) -> None:
    bare = []
    for r in records("metadata.stat", "stat", (3, 40, 3)):
        (phase,) = r.phases
        latency = phase.latency.model_copy(update={"p99_ns": None})
        bare.append(
            r.model_copy(
                update={"phases": [phase.model_copy(update={"latency": latency})]}
            )
        )
    out = built_page(
        tmp_path,
        a=[
            *catalog_repeats(3, "metadata.stat", "stat", 1, 1, 1),
            *records("metadata.stat", "stat", (1, 5, 3), (2, 10, 3)),
            *bare,
        ],
    )
    floors = (
        ("1r·1n", "p99 n/a · 1 op", ""),
        ("10r·1n", "p99 n/a · 50 ops", "client and node facts"),
        ("30r·3n", "p99 n/a · 1,200 ops", "client and node facts"),
    )
    pages = {
        place: drawn(out, f"?view=bench&b=metadata.stat&place={place}", read_url=False)[
            0
        ]
        for place, _, _ in floors
    }
    for place, floor, facts in floors:
        (tile,) = [n for n in pages[place] if n["attrs"].get("class") == "answer"]
        assert [text(c) for c in tile["children"]] == [" a", floor, place, facts]
        assert "data-median" not in tile["attrs"]
    table = next(n for n in pages["30r·3n"] if n["attrs"].get("class") == "nums")
    rows = [[text(c) for c in n["children"]] for n in walk(table) if n["tag"] == "tr"]
    assert rows[0][2:4] == ["value (p99)", "min–max"]
    assert rows[1][1:4] == ["10r·1n", "p99 n/a · 50 ops", "—"]
    assert rows[3][1:4] == ["30r·3n", "p99 n/a · 1,200 ops", "—"]


@needs_node
@pytest.mark.parametrize(
    ("missing_everywhere", "expected"),
    [
        (True, ["1 of 2 selected systems has this cell at 4r·2n · xfs: no record"]),
        (
            False,
            [
                "2 of 2 selected systems have this cell at 4r·2n",
                "xfs: no cell at 8r·4n",
            ],
        ),
    ],
    ids=["no-record", "missing-placement"],
)
def test_statistic_lead_coverage_counts_the_selection_once(
    tmp_path: Path, missing_everywhere: bool, expected: list[str]
) -> None:
    systems = cached_stat_records()
    systems["xfs"] = (
        records("metadata.mkdir", "mkdir", (1, 10, 1), system="xfs")
        if missing_everywhere
        else [r for r in systems["xfs"] if r.ranks.num_nodes < 4]
    )
    out = built_page(tmp_path, **systems)
    nodes, _ = drawn(out, "?view=bench&b=metadata.stat&place=4r·2n", read_url=False)
    assert [
        text(n)
        for n in first_chart(nodes)
        if n["attrs"].get("class") == "note"
        and ("this cell" in text(n) or text(n).startswith("xfs:"))
    ] == expected


@needs_node
def test_fresh_list_keeps_the_rate_lead(tmp_path: Path) -> None:
    out = built_page(
        tmp_path,
        a=catalog_repeats(3, "metadata.list", "list", 2, 2, 100, params={"fresh": True})
        + catalog_repeats(
            3, "metadata.list", "list", 8, 2, 100, params={"fresh": True}
        ),
    )
    nodes, _ = drawn(out, "?view=bench&b=metadata.list", read_url=False)
    lead = first_chart(nodes)
    assert [text(n) for n in lead if n["tag"] == "h4"] == ["List op rate"]
    assert [text(n).strip() for n in lead if n["attrs"].get("class") == "slopes"] == [
        "a ×4 of ideal ×4 · 1 to 4 ranks/node on 2 nodes"
    ]
    assert len(ideal_points(lead)) == 1


@needs_node
def test_cache_served_list_moves_its_rate_dots_below_the_ladder(
    tmp_path: Path,
) -> None:
    runs = [
        r.model_copy(
            update={
                "scenario": "metadata.list",
                "phases": [r.phases[0].model_copy(update={"name": "list"})],
            }
        )
        for r in cached_stat_records()["nfs"][:3]
    ]
    out = built_page(
        tmp_path,
        nfs=runs,
        missing=[
            r.model_copy(
                update={
                    "run_id": f"missing-{r.run_id}",
                    "phases": [r.phases[0].model_copy(update={"client": None})],
                }
            )
            for r in runs
        ],
    )
    nodes, _ = drawn(out, "?view=bench&b=metadata.list", read_url=False)
    assert [text(n) for n in first_chart(nodes) if n["tag"] == "h4"] == ["List latency"]
    figures = [list(walk(n)) for n in nodes if n["tag"] == "figure"]
    assert [
        text(n)
        for n in figures[1]
        if n["attrs"].get("class") == "note" and "have this cell" not in text(n)
    ] == [
        "The client cache can serve the listing's entries, so the chart draws no ideal ray or efficiency.",
        "nfs: 0.005 NFS metadata calls per op",
        "missing: NFS metadata calls per op not recorded",
    ]


@needs_node
@pytest.mark.parametrize(
    ("phase", "title", "rate_scope", "latency_scope", "reason"),
    [
        (
            "list",
            "List",
            "client cache can serve the listing's entries",
            "client cache can serve the listing's entries",
            "the client cache can serve the listing's entries",
        ),
        (
            "stat",
            "Stat",
            "client cache can serve this rate",
            "client cache can serve this op",
            "the client cache can serve this rate",
        ),
    ],
    ids=["list", "stat"],
)
def test_cache_scope_on_marks_and_scaling_calls(
    tmp_path: Path,
    phase: str,
    title: str,
    rate_scope: str,
    latency_scope: str,
    reason: str,
) -> None:
    benchmark = f"metadata.{phase}"
    runs = records(benchmark, phase, (1, 10, 3), (2, 10, 3))
    out = built_page(tmp_path, a=runs)
    rate_fig = stat_figure(out, benchmark, f"{title} op rate")
    assert ideal_points(rate_fig) == []
    assert not any(n["attrs"].get("class") == "slopes" for n in rate_fig)
    for fig, scope in (
        (rate_fig, rate_scope),
        (stat_figure(out, benchmark, f"{title} latency"), latency_scope),
    ):
        labels = [
            n["attrs"]["aria-label"] for n in fig if n["attrs"].get("class") == "hit"
        ]
        assert len(labels) == 2
        assert all(f"3 repeats, {scope}" in label for label in labels)
    (part,) = run_view(explore(*runs)).benchmarks[0].parts
    assert part.answers[0][1].endswith(f"with no scaling call because {reason}")
    (line,) = next(sweep.lines for sweep in part.sweeps if sweep.x == "nodes")
    assert [(row.efficiency, row.counts) for row in line.rows] == [
        ("-", f"no: {reason}")
    ] * 2


def test_as_is_git_status_makes_no_scaling_call_but_clone_does() -> None:
    benchmark = "workflow.git_clone"
    scope = "client cache can serve tracked file attributes, directory entries, and the index"
    why = f"the {scope}"
    for mode in ("status", "clone"):
        runs = [
            r.model_copy(
                update={"phases": [r.phases[0].model_copy(update={"cache": AS_IS})]}
            )
            for ranks, seconds in ((2, 1), (8, 2))
            for r in catalog_repeats(
                3,
                benchmark,
                mode,
                ranks,
                2,
                5,
                duration_ns=seconds * 10**9,
                nbytes=0 if mode == "status" else 4096,
                params={"mode": mode, "events": 5},
            )
        ]
        summary = build_summary(runs)
        (part,) = run_view(explore(*runs)).benchmarks[0].parts
        (sweep,) = part.sweeps
        assert sweep.x == "ranks"
        (line,) = sweep.lines
        rows = [(row.efficiency, row.counts) for row in line.rows]
        if mode == "status":
            assert [cell.scope for cell in summary.cells] == [scope] * 2
            assert part.answers[0][1].endswith(f"with no scaling call because {why}")
            assert f"with no scaling call because {why}" in render_answers(
                summary, {f"{r.run_id}.json": r for r in runs}
            )
            assert (line.no_call, line.peak, line.knee, line.rate_only) == (
                why,
                f"No peak or knee: {why}",
                "",
                True,
            )
            assert rows == [("-", f"no: {why}")] * 2
        else:
            assert [cell.scope for cell in summary.cells] == [
                "client cache can serve the source reads"
            ] * 2
            assert part.answers[0][1].endswith("peak 20.0 ops/s at 8 ranks")
            assert (line.no_call, line.peak, line.knee, line.rate_only) == (
                "",
                "Peak 20.0 ops/s at 8 ranks",
                "No supported decrease: no step falls beyond the spread",
                False,
            )
            assert rows == [("100%", "yes"), ("50%", "yes")]


@needs_node
def test_cached_list_rate_note_collapses_equal_printed_call_counts(
    tmp_path: Path,
) -> None:
    """The two cells make 24,999 and 25,001 RPCs per 25,000 ops."""
    runs = []
    for nodes, calls in ((1, 24_999), (2, 25_001)):
        phase = make_phase(
            [(node, 250_000_000, 0, 25_000 // nodes) for node in range(nodes)],
            name="list",
        )
        client = [
            ClientCounters(
                node=node, op_class="metadata", rpc_ops=calls if node == 0 else 0
            )
            for node in range(nodes)
        ]
        runs.append(
            make_record(
                phase.model_copy(update={"client": client}),
                scenario="metadata.list",
                run_id=f"list-{nodes}",
                fs_type="nfs4",
            )
        )
    out = built_page(tmp_path, nfs=runs)
    fig = stat_figure(out, "metadata.list", "List op rate")
    assert [
        text(n)
        for n in fig
        if n["attrs"].get("class") == "note" and text(n).startswith("nfs:")
    ] == ["nfs: 1 NFS metadata call per op"]


@needs_node
def test_latency_and_rank_spread_readouts_name_hollow_reasons_and_scope(
    tmp_path: Path,
) -> None:
    out = built_page(
        tmp_path,
        a=[
            *records("metadata.stat", "stat", (1, 10, 3)),
            *[degraded(r) for r in records("metadata.stat", "stat", (2, 10, 1))],
            *records("metadata.mkdir", "mkdir", (1, 10, 3), (2, 10, 3)),
        ],
    )
    for title, scope in (
        ("Stat latency", "client cache can serve this op"),
        ("Stat op rate", "client cache can serve this rate"),
        ("Stat rank spread", "client cache can serve this rate"),
    ):
        fig = stat_figure(out, "metadata.stat", title)
        labels = [
            n["attrs"]["aria-label"] for n in fig if n["attrs"].get("class") == "hit"
        ]
        solid, hollow = labels
        assert f"3 repeats, {scope}" in solid
        assert "hollow:" not in solid
        assert f"1 repeat, hollow: under 3 repeats, degraded timing, {scope}" in hollow
        repeats = 1 if title == "Stat op rate" else 3
        assert hollow.count("degraded timing") == hollow.count("hollow:") == repeats
    fig = stat_figure(out, "metadata.mkdir", "Mkdir latency")
    labels = [n["attrs"]["aria-label"] for n in fig if n["attrs"].get("class") == "hit"]
    assert len(labels) == 2
    assert all(
        "3 repeats, " in lb
        and "hollow:" not in lb
        and "client cache can serve this rate" not in lb
        for lb in labels
    )


@needs_node
def test_as_is_tree_copy_rate_keeps_its_scaling_call(tmp_path: Path) -> None:
    """Two and eight ranks copy at 10 and 20 ops/s, with three repeats each."""
    benchmark = "workflow.copy_tree"
    copies = [
        r.model_copy(
            update={"phases": [r.phases[0].model_copy(update={"cache": AS_IS})]}
        )
        for ranks, seconds in ((2, 1), (8, 2))
        for r in catalog_repeats(
            3,
            benchmark,
            "copy",
            ranks,
            2,
            5,
            duration_ns=seconds * 10**9,
            nbytes=5 * 4096,
            params={"events": 5, "method": "copy"},
        )
    ]
    s = build_summary(copies)
    (run,) = build_explorer(s, {f"{r.run_id}.json": r for r in copies})
    (part,) = run_view(run).benchmarks[0].parts
    assert part.answers == [
        (
            None,
            (
                "op latency p50 rises from 200 ms at 2 to 400 ms at 8 ranks "
                "(weak scaling: events 5 per rank, fixed), peak 20.0 ops/s at 8 ranks"
            ),
        )
    ]
    (sweep,) = part.sweeps
    assert sweep.x == "ranks"
    (line,) = sweep.lines
    assert [(row.x, row.efficiency, row.solid, row.counts) for row in line.rows] == [
        ("2", "100%", True, "yes"),
        ("8", "50%", True, "yes"),
    ]
    assert (line.peak, line.knee, line.past) == (
        "Peak 20.0 ops/s at 8 ranks",
        "No supported decrease: no step falls beyond the spread",
        "",
    )

    fig = stat_figure(built_page(tmp_path, a=copies), benchmark, "Copy op rate")
    assert len(ideal_points(fig)) == 1
    assert [text(n).strip() for n in fig if n["attrs"].get("class") == "slopes"] == [
        "a ×2 of ideal ×4 · 50% efficiency · 1 to 4 ranks/node on 2 nodes"
    ]
    labels = [n["attrs"]["aria-label"] for n in fig if n["attrs"].get("class") == "hit"]
    assert len(labels) == 2
    assert all(
        "3 repeats, client cache can serve the source reads" in lb for lb in labels
    )


@needs_node
def test_axis_readouts_name_workflow_and_checkpoint_scope_at_one_placement(
    tmp_path: Path,
) -> None:
    copies = catalog_repeats(
        3, "workflow.copy_tree", "copy", 2, 2, 5, nbytes=4096, params={"method": "copy"}
    )
    out = built_page(
        tmp_path,
        a=[
            *(
                r.model_copy(
                    update={"phases": [r.phases[0].model_copy(update={"cache": AS_IS})]}
                )
                for r in copies
            ),
            *checkpoint_load(1),
        ],
    )
    for benchmark, title, scope in (
        (
            "workflow.copy_tree",
            "Copy throughput",
            "client cache can serve the source reads",
        ),
        (
            "checkpoint.dcp_load_full",
            "Load throughput per node",
            "bytes credited once per node, not observed client traffic",
        ),
    ):
        nodes, _ = drawn(out, f"?view=bench&b={benchmark}", read_url=False)
        throughput = figure_by_title(nodes, title)
        labels = [
            text(n)
            for mark in throughput
            if mark["attrs"].get("data-stat") == "median"
            for n in mark["children"]
            if n["tag"] == "title"
        ]
        assert labels
        assert all(f"3 repeats, {scope}" in lb for lb in labels)


@needs_node
def test_torch_save_rate_dots_draw_at_one_placement(tmp_path: Path) -> None:
    """Two writers move 6 MB in 1, 2, and 4 seconds at the same placement."""
    benchmark = "checkpoint.torch_save"
    out = built_page(
        tmp_path,
        a=[
            r
            for seconds in (1, 2, 4)
            for r in catalog_repeats(
                1,
                benchmark,
                "save",
                2,
                2,
                5,
                duration_ns=seconds * 10**9,
                nbytes=3_000_000,
                params={"writer": "all_ranks"},
            )
        ],
    )
    nodes, _ = drawn(out, f"?view=bench&b={benchmark}", read_url=False)
    for heading, readout in (
        ("Save throughput", "a median: 3 MB/s, 1.5 MB/s to 6 MB/s, 3 repeats"),
        (
            "Save throughput per node",
            "a median: 1.5 MB/s, 750 kB/s to 3 MB/s, 3 repeats",
        ),
    ):
        fig = figure_by_title(nodes, heading)
        assert [
            text(n)
            for mark in fig
            if mark["attrs"].get("data-stat") == "median"
            for n in mark["children"]
            if n["tag"] == "title"
        ] == [readout]


@needs_node
def test_git_clone_op_rate_dots_keep_client_cache_scope(tmp_path: Path) -> None:
    """Two ranks on each system do six or ten checkouts per rank in 1 s."""
    benchmark = "workflow.git_clone"
    out = built_page(
        tmp_path,
        **{
            system: [
                r.model_copy(
                    update={"phases": [r.phases[0].model_copy(update={"cache": AS_IS})]}
                )
                for r in catalog_repeats(
                    3, benchmark, "clone", 2, 2, ops, params={"mode": "clone"}
                )
            ]
            for system, ops in (("a", 6), ("b", 10))
        },
    )
    fig = stat_figure(out, benchmark, "Clone op rate")
    assert [
        text(n)
        for mark in fig
        if mark["attrs"].get("data-stat") == "median"
        for n in mark["children"]
        if n["tag"] == "title"
    ] == [
        "a median: 12 ops/s, 12 ops/s to 12 ops/s, 3 repeats, client cache can serve the source reads",
        "b median: 20 ops/s, 20 ops/s to 20 ops/s, 3 repeats, client cache can serve the source reads",
    ]


@needs_node
@pytest.mark.parametrize("placements", [(2,), (2, 4)], ids=["dots", "scale"])
def test_dcp_save_throughput_names_its_data_write_reference(
    tmp_path: Path, placements: tuple[int, ...]
) -> None:
    """Each rank saves 3 MB and writes a 64 MiB file in 1 s."""
    benchmark = "checkpoint.dcp_save"
    size = 64 * 2**20
    out = built_page(
        tmp_path,
        a=[
            r
            for nodes in placements
            for r in [
                *catalog_repeats(
                    3,
                    benchmark,
                    "save",
                    nodes,
                    nodes,
                    1,
                    nbytes=3_000_000,
                    params={"device": "cpu"},
                ),
                *catalog_repeats(
                    3,
                    "data.write",
                    f"write-{size}",
                    nodes,
                    nodes,
                    1,
                    nbytes=size,
                    params={"file_size": [size], "io_mode": "direct"},
                ),
            ]
        ],
    )
    fig = stat_figure(out, benchmark, "Save throughput")
    if len(placements) == 1:
        (mark,) = [n["attrs"] for n in fig if n["attrs"].get("data-stat") == "median"]
        assert [
            (mark["data-system"], text(n))
            for n in fig
            if n["attrs"].get("class") == "reftick"
            and float(n["attrs"]["y1"]) + float(n["attrs"]["y2"])
            == 2 * float(mark["cy"])
        ] == [("a", "tick: data.write 64 MiB direct: 134 MB/s")]
    else:
        labels = [
            n["attrs"]["aria-label"] for n in fig if n["attrs"].get("class") == "hit"
        ]
        assert [
            fragment
            for label in labels
            for fragment in label.split(", ")
            if fragment.startswith("Reference ")
        ] == [
            "Reference data.write 64 MiB direct at 134.22 MB/s",
            "Reference data.write 64 MiB direct at 268.44 MB/s",
        ]
        assert [text(n) for n in fig if n["attrs"].get("class") == "rownote"] == [
            "Reference data.write 64 MiB direct at 134.22 MB/s",
            "Reference data.write 64 MiB direct at 268.44 MB/s",
        ]


@needs_node
def test_axis_readouts_name_workflow_and_checkpoint_scope(tmp_path: Path) -> None:
    copies = [
        r.model_copy(
            update={"phases": [r.phases[0].model_copy(update={"cache": AS_IS})]}
        )
        for nodes in (2, 4)
        for r in catalog_repeats(
            3,
            "workflow.copy_tree",
            "copy",
            nodes,
            nodes,
            5,
            nbytes=4096,
            params={"method": "copy"},
        )
    ]
    loads = [
        r
        for nodes in (2, 4)
        for r in catalog_repeats(
            3,
            "checkpoint.dcp_load_full",
            "load",
            nodes,
            nodes,
            5,
            nbytes=2**30,
            params={"target_bytes": 2**30},
        )
    ]
    out = built_page(tmp_path, a=copies + loads)
    for benchmark, title, scope in (
        (
            "workflow.copy_tree",
            "Copy throughput",
            "client cache can serve the source reads, ",
        ),
        (
            "workflow.copy_tree",
            "Copy latency",
            "client cache can serve the source reads, ",
        ),
        (
            "checkpoint.dcp_load_full",
            "Load throughput per node",
            "bytes credited once per node, not observed client traffic, ",
        ),
        ("checkpoint.dcp_load_full", "Load latency", ""),
    ):
        fig = stat_figure(out, benchmark, title)
        labels = [
            n["attrs"]["aria-label"] for n in fig if n["attrs"].get("class") == "hit"
        ]
        places = (
            "2 ranks · 2 nodes · 1 rank/node",
            "4 ranks · 4 nodes · 1 rank/node",
        )
        for label, place in zip(labels, places, strict=True):
            assert f"3 repeats, {scope}{place}" in label


@needs_node
@pytest.mark.parametrize("op", ["read", "write"])
def test_scale_lead_leaves_out_repeated_dots(tmp_path: Path, op: str) -> None:
    """Each rank transfers one 4 KiB file in 1 s on a and 2 s on b.
    At 2r·1n, 4r·2n, and 8r·4n, a gives 8192, 16384, and 32768 B/s.
    At the same placements b gives 4096, 8192, and 16384 B/s. The lead
    is one Spread line chart with those six marks and no dots chart or
    dots footnote on the card.
    """
    benchmark = f"data.{op}"
    out = built_page(
        tmp_path,
        **{
            system: [
                r
                for nodes in (1, 2, 4)
                for r in catalog_repeats(
                    3,
                    benchmark,
                    f"{op}-4096",
                    2 * nodes,
                    nodes,
                    1,
                    nbytes=4096,
                    duration_ns=seconds * 1_000_000_000,
                    params={"file_size": [4096], "io_mode": "direct"},
                )
            ]
            for system, seconds in (("a", 1), ("b", 2))
        },
    )
    (card,) = graphs_view(out)["benchmarks"]
    (part,) = card["parts"]
    lead = part["lead"]["spec"]
    assert (lead["type"], lead["panel"], lead["x"]["kind"], lead["y"]["metric"]) == (
        "line",
        "spread",
        "scale",
        "throughput_bps",
    )
    nodes, _ = drawn(out, f"?view=bench&b={benchmark}", read_url=False)
    figure = next(n for n in nodes if n["tag"] == "figure")
    marks = [n["attrs"] for n in walk(figure) if "data-median" in n["attrs"]]
    assert [
        (m["data-series"], m["data-x"], float(m["data-median"])) for m in marks
    ] == [
        ("a", "1 node · 2 ranks", 8192),
        ("a", "2 nodes · 4 ranks", 16384),
        ("a", "4 nodes · 8 ranks", 32768),
        ("b", "1 node · 2 ranks", 4096),
        ("b", "2 nodes · 4 ranks", 8192),
        ("b", "4 nodes · 8 ranks", 16384),
    ]
    assert all("dots" not in note for note in part["footnotes"])
    assert "dots" not in [d["spec"]["type"] for d in (part["lead"], *part["support"])]


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase", "title"),
    SCALE_CARDS,
    ids=[b.split(".")[-1] for b, _, _ in SCALE_CARDS],
)
def test_latency_over_nodes(
    tmp_path: Path, benchmark: str, phase: str, title: str
) -> None:
    out = built_page(
        tmp_path, a=records(benchmark, phase, (1, 10, 3), (2, 10, 3), (4, 10, 3))
    )
    fig = stat_figure(out, benchmark, title)
    assert [n["attrs"]["class"] for n in fig if n["tag"] == "polyline"] == [
        "line l1"
    ] * 3
    assert sorted(
        lines_of(n)
        for n in fig
        if n["tag"] == "text" and n["attrs"].get("text-anchor") == "start"
    ) == ["p50", "p90", "p99"]
    (plot,) = [
        n["attrs"]
        for n in fig
        if n["tag"] == "svg" and n["attrs"].get("role") == "group"
    ]
    (grid, *_) = [n["attrs"] for n in fig if n["attrs"].get("class") == "grid"]
    assert float(plot["width"]) - float(grid["x2"]) == 88
    marks = [n for n in fig if "data-median" in n["attrs"]]
    assert [n["tag"] for n in marks] == ["circle"] * 3 + ["polygon"] * 6
    assert [len(n["attrs"]["points"].split()) for n in marks[3:]] == [4, 4, 4, 3, 3, 3]
    assert [
        (
            n["attrs"]["data-stat"],
            n["attrs"]["data-x"],
            float(n["attrs"]["data-median"]),
        )
        for n in marks
    ] == [
        ("p50", "1 node · 10 ranks", 5_000_000),
        ("p50", "2 nodes · 20 ranks", 10_000_000),
        ("p50", "4 nodes · 40 ranks", 20_000_000),
        ("p90", "1 node · 10 ranks", 9_000_000),
        ("p90", "2 nodes · 20 ranks", 18_000_000),
        ("p90", "4 nodes · 40 ranks", 36_000_000),
        ("p99", "1 node · 10 ranks", 10_000_000),
        ("p99", "2 nodes · 20 ranks", 20_000_000),
        ("p99", "4 nodes · 40 ranks", 40_000_000),
    ]
    assert [
        text(n).strip() for n in fig if n["attrs"].get("class") in ("note", "slopes")
    ][:2] == [
        "p50 ● · p90 ◆ · p99 ▲, each the median over repeats",
        "a p50 ×4 · p90 ×4 · p99 ×4 · 1 to 4 nodes at 10 ranks/node · flat is ideal",
    ]


@needs_node
def test_latency_floor(tmp_path: Path) -> None:
    out = built_page(
        tmp_path,
        a=records("metadata.mkdir", "mkdir", (1, 4, 3), (2, 10, 3), (4, 10, 3)),
    )
    fig = stat_figure(out, "metadata.mkdir", "Mkdir latency")
    marks = [n["attrs"] for n in fig if "data-median" in n["attrs"]]
    assert [m["data-stat"] for m in marks if m["data-x"] == "1 node · 10 ranks"] == [
        "p50",
        "p90",
    ]
    assert [m["data-x"] for m in marks if m["data-stat"] == "p99"] == [
        "2 nodes · 20 ranks",
        "4 nodes · 40 ranks",
    ]
    assert "p99 omitted at 10r·1n: needs 100 ops per repeat; repeats have 40" in [
        text(n) for n in fig if n["tag"] == "p"
    ]
    assert [text(n).strip() for n in fig if n["attrs"].get("class") == "slopes"] == [
        "a p50 ×4 (1 to 4 nodes at 10 ranks/node) · p90 ×4 (1 to 4 nodes at 10 ranks/node) · p99 ×2 (2 to 4 nodes at 10 ranks/node) · flat is ideal"
    ]


@needs_node
def test_hollow_and_missing_latency(tmp_path: Path) -> None:
    failed = make_record(
        make_phase(
            [(node, 1_000_000, 0, 1) for node in range(8) for _ in range(10)],
            name="stat",
        ),
        scenario="metadata.stat",
        run_id="b-stat-8-failed",
        status="failed",
        error=ErrorInfo(kind=ErrorKind.IO_ERROR, message="stat failed", rank=0),
    )
    out = built_page(
        tmp_path,
        a=records(
            "metadata.stat", "stat", (1, 10, 3), (2, 10, 1), (4, 10, 3), (8, 10, 3)
        ),
        b=[
            *records(
                "metadata.stat", "stat", (1, 10, 3), (4, 10, 3), system="b", factor=2
            ),
            failed,
        ],
    )
    fig = stat_figure(out, "metadata.stat", "Stat latency")
    assert [
        (n["attrs"]["data-stat"], n["attrs"]["data-x"])
        for n in fig
        if n["attrs"].get("class") == "hollow l1" and "data-stat" in n["attrs"]
    ] == [
        ("p50", "2 nodes · 20 ranks"),
        ("p90", "2 nodes · 20 ranks"),
        ("p99", "2 nodes · 20 ranks"),
    ]
    assert (
        sorted(lines_of(n) for n in fig if n["attrs"].get("class") == "ink2 end")
        == ["a"] * 3 + ["b"] * 3
    )
    assert [text(n).strip() for n in fig if n["attrs"].get("class") == "slopes"] == [
        "b p50 ×4 · p90 ×4 · p99 ×4 · 1 to 4 nodes at 10 ranks/node · flat is ideal"
    ]
    assert "b: no cell at 20r·2n, failed: io_error at 80r·8n" in [
        text(n) for n in fig if n["tag"] == "p"
    ]


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase", "title"),
    [
        ("metadata.mkdir", "mkdir", "Mkdir latency"),
        ("data.write", "write-67108864", "Write latency"),
    ],
    ids=["mkdir", "write"],
)
def test_one_placement_latency(
    tmp_path: Path, benchmark: str, phase: str, title: str
) -> None:
    out = built_page(tmp_path, a=records(benchmark, phase, (1, 10, 3)))
    fig = stat_figure(out, benchmark, title)
    assert [text(n) for n in fig if n["attrs"].get("class") == "rowchart"]
    assert "p50 ● · p90 ◆ · p99 ▲, each the median over repeats" in [
        text(n) for n in fig if n["tag"] == "p"
    ]


@needs_node
def test_latency_numbers(tmp_path: Path) -> None:
    out = built_page(
        tmp_path,
        a=[
            *records("metadata.delete", "delete", (1, 10, 1), (2, 10, 3)),
            *records(
                "metadata.delete", "delete", (1, 10, 1), system="a-second", factor=2
            ),
            *records(
                "metadata.delete", "delete", (1, 10, 1), system="a-third", factor=3
            ),
        ],
        b=records(
            "metadata.delete", "delete", (1, 10, 3), (2, 10, 3), system="b", factor=2
        ),
    )
    fig = stat_figure(out, "metadata.delete", "Delete latency")
    (table,) = [n for n in fig if n["attrs"].get("class") == "nums"]
    rows = [[text(td) for td in n["children"]] for n in walk(table) if n["tag"] == "tr"]
    first, second = "1 node · 10 ranks", "2 nodes · 20 ranks"
    assert rows[0] == [
        "system",
        "x",
        "median",
        "min",
        "max",
        "repeats",
        "caveats",
        "ranks",
        "nodes",
        "ranks/node",
    ]
    assert [r[:3] for r in rows[1:]] == [
        ["a · p50", first, "10 ms"],
        ["a · p50", second, "10 ms"],
        ["a · p90", first, "18 ms"],
        ["a · p90", second, "18 ms"],
        ["a · p99", first, "20 ms"],
        ["a · p99", second, "20 ms"],
        ["b · p50", first, "10 ms"],
        ["b · p50", second, "20 ms"],
        ["b · p90", first, "18 ms"],
        ["b · p90", second, "36 ms"],
        ["b · p99", first, "20 ms"],
        ["b · p99", second, "40 ms"],
    ]
    assert rows[1][3:] == ["5 ms", "15 ms", "3", "imbalanced", "10", "1", "10"]
    assert len([n for n in fig if n["attrs"].get("class") == "whisk"]) == 9


@needs_node
def test_latency_over_file_size(tmp_path: Path) -> None:
    out = built_page(
        tmp_path,
        a=[
            *records("data.read", "read-65536", (1, 10, 3)),
            *records("data.read", "read-1048576", (1, 10, 3), factor=2),
            *records("data.read", "read-67108864", (1, 10, 3), factor=8),
        ],
    )
    fig = stat_figure(out, "data.read", "Read latency")
    (subtitle,) = [text(n) for n in fig if n["attrs"].get("class") == "sub"]
    assert subtitle.endswith(" · median of repeat p50, p90, p99 · per op · log")
    assert [text(n).strip() for n in fig if n["attrs"].get("class") == "slopes"] == [
        "a p50 ×8 · p90 ×8 · p99 ×8 · 64 KiB to 64 MiB"
    ]
    assert [
        (n["attrs"]["data-x"], float(n["attrs"]["data-median"]))
        for n in fig
        if n["attrs"].get("data-stat") == "p99"
    ] == [("64 KiB", 10_000_000), ("1 MiB", 20_000_000), ("64 MiB", 80_000_000)]


def spread_record(
    benchmark: str, phase: str, run_id: str, ranks: list[Rank]
) -> RunRecord:
    size = int(phase.split("-")[1]) if benchmark == "data.read" else 0
    params = {"file_size": [size], "io_mode": "direct"} if size else {}
    return make_record(
        make_phase(ranks, name=phase), scenario=benchmark, run_id=run_id, params=params
    )


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase", "title"),
    [
        ("metadata.mkdir", "mkdir", "Mkdir rank spread"),
        ("data.read", "read-67108864", "Read rank spread"),
    ],
    ids=["mkdir", "read"],
)
def test_rank_spread_over_nodes(
    tmp_path: Path, benchmark: str, phase: str, title: str
) -> None:
    """Both systems run one rank per node. Rates use eighths of the lower median.
    At 10 nodes the slowest and p10 repeat at 1/2, 1/4, and 1/8, so both
    medians are 1/4. At 12 nodes the second rate is p10, with median 1/2,
    and the slowest median is 1/4. At 16 nodes the slowest median is 1/2
    and p10 is 1. The fastest ratios are 2, 4, and 2. The 1/8 whisker
    makes the log axis span 0.125× to 8× about 1×.
    In a 283 px support SVG, the y title needs 163 px of plot height.
    The top margin is 12 px and the staggered ticks and x title take 108 px.
    The median line is at y=93.5, halfway between the plot's edges.
    The system names fit on single lines and the reference label wraps.
    The fake DOM gives each label a 14 px text box.
    """
    runs: dict[str, list[RunRecord]] = {"a": [], "b": []}
    for system, system_records in runs.items():
        for i, (slow10, slow12, slow16) in enumerate(
            zip((4, 2, 1), (2, 4, 2), (4, 4, 2), strict=True)
        ):
            for rates in (
                [slow10] + [8] * 8 + [16],
                [slow12, 2 * slow12] + [8] * 4 + [16] * 5 + [32],
                [slow16] + [8] * 14 + [16],
            ):
                ranks = [
                    (node, 1_000_000, rate * 8 * 2**20, 1)
                    if benchmark == "data.read"
                    else (node, 8_000_000 // rate, 0, 1)
                    for node, rate in enumerate(rates)
                ]
                system_records.append(
                    spread_record(benchmark, phase, f"{system}-{len(rates)}-{i}", ranks)
                )
    fig = stat_figure(built_page(tmp_path, **runs), benchmark, title)
    plots = [n for n in fig if n["tag"] == "svg"]
    assert [p["attrs"]["height"] for p in plots] == ["283"] * 3
    for plot in plots:
        items = list(walk(plot))
        assert [n["attrs"]["class"] for n in items if n["tag"] == "polyline"] == [
            "line l1",
            "line l2",
        ]
        ends = [n for n in items if n["attrs"].get("class") == "ink2 end"]
        assert sorted(lines_of(n) for n in ends) == ["a", "b"]
        assert [text(n) for n in items if "transform" in n["attrs"]] == [
            "rank rate ÷ median rank"
        ]
        assert [
            text(n)
            for n in items
            if n["attrs"].get("class") == "ink3"
            and n["attrs"].get("text-anchor") == "end"
        ] == ["0.125×", "0.25×", "0.5×", "1×", "2×", "4×", "8×"]
        (reference,) = [n["attrs"] for n in items if n["attrs"].get("class") == "ref"]
        assert reference["x1"] != reference["x2"]
        assert float(reference["y1"]) == float(reference["y2"]) == 93.5
        refs = [n for n in items if n["attrs"].get("class") == "ink3 end"]
        assert [lines_of(n) for n in refs] == ["median rank"]
        labels = [*ends, *refs]
        assert [len(n["children"]) for n in labels] == [0, 0, 1]
        ys = sorted(float(n["attrs"]["y"]) for n in labels)
        assert all(b - a >= 16 for a, b in pairwise(ys))
    marks = [n for n in fig if "data-stat" in n["attrs"]]
    assert [n["tag"] for n in marks] == (["circle"] * 3 + ["rect"] * 3) * 3
    for system in ("a", "b"):
        assert [
            (m["data-stat"], m["data-x"], float(m["data-median"]))
            for n in marks
            if (m := n["attrs"])["data-series"] == system
        ] == [
            ("slowest rank", "10 nodes · 10 ranks", 0.25),
            ("slowest rank", "12 nodes · 12 ranks", 0.25),
            ("slowest rank", "16 nodes · 16 ranks", 0.5),
            ("10th percentile rank", "10 nodes · 10 ranks", 0.25),
            ("10th percentile rank", "12 nodes · 12 ranks", 0.5),
            ("10th percentile rank", "16 nodes · 16 ranks", 1),
            ("fastest rank", "10 nodes · 10 ranks", 2),
            ("fastest rank", "12 nodes · 12 ranks", 4),
            ("fastest rank", "16 nodes · 16 ranks", 2),
        ]
    assert [text(n) for n in fig if n["attrs"].get("class") == "sub"] == [
        "median of repeats · log"
    ]
    assert [text(n) for n in fig if n["tag"] == "p" and "over repeats" in text(n)] == [
        "Each value is the median over repeats."
    ]
    assert not any(n["attrs"].get("class") == "slopes" for n in fig)
    (table,) = [n for n in fig if n["attrs"].get("class") == "nums"]
    rows = [
        [text(td) for td in n["children"]]
        for n in walk(table)
        if n["tag"] == "tr" and n["attrs"].get("class") != "rownote"
    ]
    ratio = 1 if benchmark == "data.read" else 4
    first_note = next(
        text(n) for n in walk(table) if n["attrs"].get("class") == "rownote"
    )
    assert first_note == (
        f"repeat 2 of 3, rank 0 on h0 at 0.25×, straggler_ratio {ratio} "
        "(duration ratio)"
    )
    assert [row[:5] for row in rows[1:10:3]] == [
        ["a · slowest rank", "10 nodes · 10 ranks", "0.25×", "0.125×", "0.5×"],
        [
            "a · 10th percentile rank",
            "10 nodes · 10 ranks",
            "0.25×",
            "0.125×",
            "0.5×",
        ],
        ["a · fastest rank", "10 nodes · 10 ranks", "2×", "2×", "2×"],
    ]


@needs_node
def test_chart_draws_two_horizontal_reference_lines() -> None:
    """On a 220 px plot, y=1 is at the 12 px top margin. The 40 px bottom
    margin leaves 168 px for the data, so y=0.8 draws 33.6 px lower."""
    fig = list(
        walk(
            charts(
                """charts.chart({
                    x: {min: 1, max: 2, ticks: []},
                    y: {min: 0, max: 1, ticks: [[0, "0"], [1, "1"]]},
                    w: 240, left: 40,
                    referenceLines: [[1, "median rank"], [0.8, "80% of median"]]
                })"""
            )
        )
    )
    refs = [n["attrs"] for n in fig if n["attrs"].get("class") == "ref"]
    assert [(r["x1"], r["x2"], r["y1"] == r["y2"]) for r in refs] == [
        ("40", "152", True),
        ("40", "152", True),
    ]
    assert [float(r["y1"]) for r in refs] == pytest.approx([12, 45.6])
    assert [lines_of(n) for n in fig if n["attrs"].get("class") == "ink3 end"] == [
        "median rank",
        "80% of median",
    ]


@needs_node
def test_rank_spread_floors(tmp_path: Path) -> None:
    """At 4 ranks, durations 2, 1, 1, and 0.5 ms give a slowest ratio of 0.5
    and a fastest ratio of 2. At 12 ranks the same slow and fast ranks
    bracket ten at 1 ms, so p10 is the second rate, 1.
    """
    out = built_page(
        tmp_path,
        a=[
            spread_record(
                "metadata.mkdir",
                "mkdir",
                f"{n}-{i}",
                [(0, d, 0, 1) for d in [2_000_000, *([1_000_000] * (n - 2)), 500_000]],
            )
            for n in (4, 12)
            for i in range(3)
        ],
    )
    fig = stat_figure(out, "metadata.mkdir", "Mkdir rank spread")
    marks = [n["attrs"] for n in fig if "data-stat" in n["attrs"]]
    assert [
        (m["data-stat"], float(m["data-median"]))
        for m in marks
        if m["data-x"] == "4 ranks · 1 node × 4"
    ] == [("slowest rank", 0.5), ("fastest rank", 2)]
    assert [
        (m["data-x"], float(m["data-median"]))
        for m in marks
        if m["data-stat"] == "10th percentile rank"
    ] == [("12 ranks · 1 node × 12", 1)]
    assert (
        "10th percentile rank omitted at 4r·1n: needs 10 working ranks per repeat; repeats have 4"
        in [text(n) for n in fig if n["tag"] == "p"]
    )


@needs_node
def test_rank_spread_omits_the_mark_with_a_zero_rate(tmp_path: Path) -> None:
    """Each rank does an op in 1 ms. The lower middle byte count is 2 MiB.
    At 6 ranks, one repeat's slowest rank moves zero bytes. Its placement's
    slowest mark has a zero whisker, even though the median ratio is 0.5.
    """
    out = built_page(
        tmp_path,
        a=[
            spread_record(
                "data.read",
                "read-67108864",
                f"{n}-{i}",
                [
                    (0, 1_000_000, size * 2**20, 1)
                    for size in [0 if (n, i) == (6, 0) else 1]
                    + [2] * (n // 2 - 1)
                    + [4] * (n // 2 - 1)
                    + [8]
                ],
            )
            for n in (4, 6, 8)
            for i in range(3)
        ],
    )
    nodes, _ = drawn(out, "?view=bench&b=data.read&place=4r·1n", read_url=False)
    fig = figure_by_title(nodes, "Read rank spread")
    assert [text(n) for n in fig if n["tag"] == "p" and "zero rate" in text(n)] == [
        "slowest rank omitted where a repeat has a zero rate"
    ]
    assert [
        (m["data-stat"], m["data-x"], float(m["data-median"]))
        for n in fig
        if "data-stat" in (m := n["attrs"])
    ] == [
        ("slowest rank", "4 ranks · 1 node × 4", 0.5),
        ("slowest rank", "8 ranks · 1 node × 8", 0.5),
        ("fastest rank", "4 ranks · 1 node × 4", 4),
        ("fastest rank", "6 ranks · 1 node × 6", 4),
        ("fastest rank", "8 ranks · 1 node × 8", 4),
    ]
    ranks = straggler_tables(figure_by_title(nodes, "Read stragglers"))[1]
    assert [r[3] for r in ranks[1:]] == ["0.5×", "1×", "2×", "4×"]


@needs_node
@pytest.mark.parametrize(
    ("hosts", "label"),
    [(None, "h1"), (["same", "same"], "same node1"), ([], "node 1")],
    ids=["named", "shared-host", "unnamed"],
)
def test_rank_spread_readout(
    tmp_path: Path, hosts: list[str] | None, label: str
) -> None:
    """At 4r·2n, three ranks finish in 1 ms in every repeat. The longest
    durations of 1, 1.5, 2, and 4 ms give ratios of 1, 2/3, 0.5, and 0.25.
    The lower median is 0.5. In that repeat rank 3 on h1 takes 2 ms and
    the record's straggler_ratio is 2. The node reads h1 with distinct hosts,
    same node1 with a shared host, or node 1 when the record has no hosts.
    """
    runs = [
        *[
            spread_record(
                "metadata.mkdir", "mkdir", f"pack-{i}", [(0, 1_000_000, 0, 1)] * 4
            )
            for i in range(3)
        ],
        *[
            spread_record(
                "metadata.mkdir",
                "mkdir",
                f"spread-{i}",
                [
                    (r // 2, duration if r == slow else 1_000_000, 0, 1)
                    for r in range(4)
                ],
            )
            for i, (slow, duration) in enumerate(
                ((0, 1_000_000), (1, 1_500_000), (3, 2_000_000), (0, 4_000_000))
            )
        ],
    ]
    if hosts is not None:
        median = runs[-2]
        runs[-2] = median.model_copy(
            update={"ranks": median.ranks.model_copy(update={"node_hosts": hosts})}
        )
    out = built_page(tmp_path, a=runs)
    nodes, _ = drawn(out, "?view=bench&b=metadata.mkdir", read_url=False)
    figures = [
        list(walk(n))
        for n in nodes
        if n["tag"] == "figure"
        and any(k["tag"] == "h4" and text(k) == "Mkdir rank spread" for k in walk(n))
    ]
    (fig,) = [
        f
        for f in figures
        if any("4 ranks · 2 nodes × 2" in n["attrs"].get("aria-label", "") for n in f)
    ]
    (mark,) = [n["attrs"] for n in fig if n["attrs"].get("data-stat") == "slowest rank"]
    assert float(mark["data-median"]) == 0.5
    assert runs[-2].phases[0].straggler_ratio == 2
    (readout,) = [
        n["attrs"]["aria-label"] for n in fig if n["attrs"].get("class") == "hit"
    ]
    assert (
        f"0.5× a · slowest rank (0.25× to 1×, 4 repeats, repeat 3 of 4, "
        f"rank 3 on {label} at 0.5×, "
        "straggler_ratio 2 (duration ratio)," in readout
    )
    assert "1× a · fastest rank (1× to 1×, 4 repeats, 4 ranks" in readout
    (table,) = [n for n in fig if n["attrs"].get("class") == "nums"]
    assert [text(n) for n in walk(table) if n["attrs"].get("class") == "rownote"] == [
        f"repeat 3 of 4, rank 3 on {label} at 0.5×, straggler_ratio 2 (duration ratio)"
    ]


@needs_node
def test_rank_spread_readout_matches_link_and_stragglers(tmp_path: Path) -> None:
    """The 4-rank repeats finish in 2, 4, and 8 ms, with slowest ratios of
    0.5, 0.25, and 1. Repeat 1 supplies the plotted ratio. Repeat 2 supplies
    the median rate and has rank 3 on h1 slowest at 0.25×.
    """
    runs = [
        spread_record(
            "metadata.mkdir",
            "mkdir",
            "mkdir-2r",
            [(0, 1_000_000, 0, 1), (1, 1_000_000, 0, 1)],
        ),
        *[
            spread_record(
                "metadata.mkdir",
                "mkdir",
                make_run_id("metadata.mkdir", "mkdir-4r", repeat),
                [
                    (rank // 2, ms * 1_000_000, 0, 1)
                    for rank, ms in enumerate(durations)
                ],
            )
            for repeat, durations in enumerate(
                ((1, 2, 1, 1), (1, 1, 1, 4), (8, 8, 8, 8)), 1
            )
        ],
    ]
    out = built_page(tmp_path, a=runs)
    search = urlencode({"view": "bench", "b": "metadata.mkdir", "place": "4r·2n"})
    nodes, _ = drawn(out, f"?{search}", read_url=False)
    spread = figure_by_title(nodes, "Mkdir rank spread")
    ((href, mark),) = [
        (link["attrs"]["href"], n["attrs"])
        for link in spread
        if link["tag"] == "a"
        for n in link["children"]
        if n["attrs"].get("data-stat") == "slowest rank"
        and n["attrs"]["data-x"] == "4 ranks · 2 nodes × 2"
    ]
    run_id = make_run_id("metadata.mkdir", "mkdir-4r", 2)
    assert href == f"job.html?rid={run_id}&ph=0#ranks-view"
    assert (
        mark["data-median"],
        mark["data-min"],
        mark["data-max"],
        mark["data-repeats"],
    ) == ("0.5", "0.25", "1", "3")
    stragglers = figure_by_title(nodes, "Mkdir stragglers")
    assert straggler_tables(stragglers)[1][1][:2] == ["3", "h1"]
    (readout,) = [
        n["attrs"]["aria-label"]
        for n in spread
        if n["attrs"].get("class") == "hit"
        and "4 ranks · 2 nodes × 2" in n["attrs"]["aria-label"]
    ]
    assert (
        "repeat 2 of 3, rank 3 on h1 at 0.25×, straggler_ratio 4 (duration ratio),"
        in readout
    )


@needs_node
def test_rank_spread_leaves_out_idle_ranks(tmp_path: Path) -> None:
    """The 10-rank repeats have 0, 3, and 1 idle ranks. The 20-rank repeats
    each have one. Among working ranks the slowest rate is 0.5 and the
    fastest is 2 relative to the median. Only 20r·2n has p10, which is 1.
    The note counts 3 and 1 idle ranks, the most in a repeat at each x.
    """
    out = built_page(
        tmp_path,
        a=[
            spread_record(
                "metadata.mkdir",
                "mkdir",
                f"{n}-{i}",
                [
                    (r // 10, d, 0, o)
                    for r, (d, o) in enumerate(
                        [
                            (2_000_000, 1),
                            (500_000, 1),
                            *([(1_000_000, 1)] * (n - idle - 2)),
                            *([(8_000_000, 0)] * idle),
                        ]
                    )
                ],
            )
            for n, idles in ((10, (0, 3, 1)), (20, (1, 1, 1)))
            for i, idle in enumerate(idles)
        ],
    )
    fig = stat_figure(out, "metadata.mkdir", "Mkdir rank spread")
    assert [
        (m["data-stat"], m["data-x"], float(m["data-median"]))
        for n in fig
        if "data-stat" in (m := n["attrs"])
    ] == [
        ("slowest rank", "1 node · 10 ranks", 0.5),
        ("slowest rank", "2 nodes · 20 ranks", 0.5),
        ("10th percentile rank", "2 nodes · 20 ranks", 1),
        ("fastest rank", "1 node · 10 ranks", 2),
        ("fastest rank", "2 nodes · 20 ranks", 2),
    ]
    note = "ranks that did no op are left out: 3 at 10r·1n, 1 at 20r·2n"
    (bench,) = graphs_view(out)["benchmarks"]
    (spec,) = [
        d["spec"]
        for p in bench["parts"]
        for d in p["support"]
        if d["spec"].get("y", {}).get("metric") == "rank_spread"
    ]
    assert spec["footnotes"].count(note) == 1
    assert [text(n) for n in fig if n["tag"] == "p"].count(note) == 1


def idle_rank_records(
    benchmark: str, phase: str, *, last_rank_idle: bool = True
) -> list[RunRecord]:
    """Two placements with 30 s per rank, whose last rank does no op when
    `last_rank_idle` is true."""
    records = []
    for ranks in (4, 8):
        ops = [
            1 + r % 2 if benchmark == "coord.claim" else 10 + r for r in range(ranks)
        ]
        if last_rank_idle:
            ops[-1] = 0
        record = spread_record(
            benchmark,
            phase,
            make_run_id(benchmark, str(ranks)),
            [(r // 2, 30 * 10**9, 0, n) for r, n in enumerate(ops)],
        )
        records.append(
            record.model_copy(update={"workload": load_scenario(benchmark).workload})
        )
    return records


def role_split_records(benchmark: str) -> list[RunRecord]:
    """Two placements with 1 s per rank, some recording no ops in each phase."""
    records = []
    for ranks in (4, 8):
        shares = {
            "swarm.eventlog": [
                ("append", [0, 0] + [100] * (ranks - 2), 0),
                ("poll", [10, 10] + [0] * (ranks - 2), 0),
                ("compact", [0, 0] + [3] * (ranks - 2), 0),
            ],
            "swarm.board": [("race-publish", [50] + [0] * (ranks - 1), 0)],
            "swarm.publish": [("reap", [3, 3] + [0] * (ranks - 2), 0)],
            "coord.pingpong": [
                (
                    "pingpong",
                    [100 - r if r % 2 == 0 else 0 for r in range(ranks)],
                    409_600,
                ),
            ],
        }[benchmark]
        phases = [
            make_phase(
                [(r // 2, 10**9, nbytes if n else 0, n) for r, n in enumerate(ops)],
                name=phase,
            )
            for phase, ops, nbytes in shares
        ]
        record = make_record(
            *phases, scenario=benchmark, run_id=make_run_id(benchmark, str(ranks))
        )
        records.append(
            record.model_copy(update={"workload": load_scenario(benchmark).workload})
        )
    return records


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase", "note"),
    [
        (
            "coord.claim",
            "claim",
            "ranks that won no tasks are left out: 1 at 4r·2n, 1 at 8r·4n",
        ),
        (
            "coord.lock",
            "lock",
            (
                "ranks that completed no locked increment are left out: "
                "1 at 4r·2n, 1 at 8r·4n"
            ),
        ),
        (
            "coord.pingpong",
            "pingpong",
            (
                "ranks that did no op are left out (partners record no ops by design): "
                "2 at 4r·2n, 4 at 8r·4n"
            ),
        ),
        (
            "swarm.eventlog",
            "poll",
            (
                "ranks that did no op are left out (only consumers record ops): "
                "2 at 4r·2n, 6 at 8r·4n"
            ),
        ),
    ],
    ids=["claim", "lock", "pingpong", "poll"],
)
def test_rank_spread_footnote_names_why_ranks_did_no_op(
    tmp_path: Path, benchmark: str, phase: str, note: str
) -> None:
    """Both placements have ranks that win no task, make no locked increment,
    or have a role that records no ops in the phase."""
    records = (
        idle_rank_records(benchmark, phase)
        if phase in ("claim", "lock")
        else role_split_records(benchmark)
    )
    out = built_page(tmp_path, a=records)
    fig = stat_figure(out, benchmark, f"{phase.capitalize()} rank spread")
    (bench,) = graphs_view(out)["benchmarks"]
    (part,) = [p for p in bench["parts"] if p["id"] == phase]
    (spec,) = [
        d["spec"]
        for d in part["support"]
        if d["spec"].get("y", {}).get("metric") == "rank_spread"
    ]
    assert (
        spec["footnotes"].count(note),
        [text(n) for n in fig if n["tag"] == "p"].count(note),
    ) == (1, 1)


@needs_node
@pytest.mark.parametrize(
    "scales",
    [((1, 1, 3),), ((1, 1, 3), (2, 1, 3))],
    ids=["one-placement", "scale-sweep"],
)
def test_read_support_replaces_per_rank_strip(
    tmp_path: Path, scales: tuple[tuple[int, int, int], ...]
) -> None:
    """A 64 MiB read sweep adds one rank spread figure after the latency figures.
    With only 10r·1n, a second file size still gives zero rank spread figures.
    Both cases draw zero per-rank strips.
    """
    out = built_page(
        tmp_path,
        a=[
            *records("data.read", "read-67108864", *scales),
            *records("data.read", "read-1048576", scales[0]),
        ],
    )
    nodes, _ = drawn(out, "?view=bench&b=data.read", read_url=False)
    heads = [text(n) for n in nodes if n["tag"] == "h4"]
    assert not any("per-rank" in h for h in heads)
    if len(scales) == 1:
        assert not any("rank spread" in h for h in heads)
        assert any(
            "rank spread scale chart omitted: one placement in the records" in text(n)
            for n in nodes
            if n["tag"] == "p"
        )
    else:
        assert [h for h in heads if "rank spread" in h] == [
            "Read rank spread at 64 MiB"
        ]
        assert (
            heads.index("Read rank spread at 64 MiB") == heads.index("Read latency") + 1
        )


def straggler_figure(
    out: Path, benchmark: str, *events: str, **picks: str
) -> list[dict[str, Any]]:
    search = urlencode({"view": "bench", "b": benchmark, **picks})
    nodes, _ = drawn(out, f"?{search}", *events, read_url=False)
    figures = [
        n
        for n in nodes
        if n["tag"] == "figure"
        and any(k["tag"] == "h4" and " stragglers" in text(k) for k in walk(n))
    ]
    assert len(figures) == 1
    return list(walk(figures[0]))


def straggler_tables(fig: list[dict[str, Any]]) -> list[list[list[str]]]:
    return [
        [[text(td) for td in row["children"]] for row in walk(t) if row["tag"] == "tr"]
        for t in fig
        if t["tag"] == "table"
    ]


def straggler_panel(fig: list[dict[str, Any]], heading: str) -> list[dict[str, Any]]:
    """The children of the panel headed `heading`."""
    panels = [
        n
        for n in fig
        if n["tag"] == "div"
        and any(k["tag"] == "h6" and text(k) == heading for k in n["children"])
    ]
    assert len(panels) == 1, heading
    return list(panels[0]["children"])


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase", "heading", "slowest"),
    [
        ("coord.lock", "lock", "Lock", (0.5, 0.25)),
        ("fio.job", "read-throughput", "Read-throughput", (0.25, 0.125)),
    ],
)
def test_lock_and_fio_draw_scale_stats_and_stragglers(
    tmp_path: Path,
    benchmark: str,
    phase: str,
    heading: str,
    slowest: tuple[float, float],
) -> None:
    rs = []
    for nodes in (2, 4):
        ranks: list[Rank] = []
        for node in range(nodes):
            times = (
                [4_000_000] + [2_000_000] * 9
                if node == 0
                else [500_000] + [1_000_000] * 9
                if node == nodes - 1
                else [1_000_000] * 10
            )
            for rank, ns in enumerate(times):
                mib = 10 if node == rank == 0 else 20
                nbytes = mib * 2**20 if benchmark == "fio.job" else 0
                ranks.append((node, ns * nodes * 10, nbytes, 10))
        record = spread_record(benchmark, phase, f"scale-{nodes}", ranks)
        rs.append(
            record.model_copy(
                update={
                    "ranks": record.ranks.model_copy(
                        update={"node_hosts": [f"host-{i}" for i in range(nodes)]}
                    ),
                    "workload": load_scenario(benchmark).workload,
                }
            )
        )
    out = built_page(tmp_path, a=rs)
    rendered, _ = drawn(out, f"?view=bench&b={benchmark}&place=40r·4n", read_url=False)
    figures = [list(walk(n)) for n in rendered if n["tag"] == "figure"]

    def marks(title: str) -> list[tuple[str, str, float]]:
        (fig,) = [
            f
            for f in figures
            if any(n["tag"] == "h4" and text(n).startswith(title) for n in f)
        ]
        return [
            (m["data-stat"], m["data-x"], float(m["data-median"]))
            for n in fig
            if "data-stat" in (m := n["attrs"]) and "data-x" in m
        ]

    a, b = "2 nodes · 20 ranks", "4 nodes · 40 ranks"
    latency = [
        ("p50", a, 2_000_000),
        ("p50", b, 4_000_000),
        ("p90", a, 4_000_000),
        ("p90", b, 8_000_000),
        ("p99", a, 8_000_000),
        ("p99", b, 16_000_000),
    ]
    if benchmark == "coord.lock":
        latency += [("max", a, 8_000_000), ("max", b, 16_000_000)]
    latency_title = "Lock latency" if benchmark == "coord.lock" else "Section latency"
    spread_title = (
        "Lock rank spread" if benchmark == "coord.lock" else "Section rank spread"
    )
    assert marks(latency_title) == latency
    assert marks(spread_title) == [
        ("slowest rank", a, slowest[0]),
        ("slowest rank", b, slowest[1]),
        ("10th percentile rank", a, 1),
        ("10th percentile rank", b, 0.5),
        ("fastest rank", a, 4),
        ("fastest rank", b, 2),
    ]
    (fig,) = [
        f
        for f in figures
        if any(
            n["tag"] == "h4" and text(n).startswith(f"{heading} stragglers") for n in f
        )
    ]
    tables = straggler_tables(fig)
    assert tables[0][1][0] == "host-0"
    assert tables[1][1][:2] == ["0", "host-0"]
    assert [len(table) - 1 for table in tables] == [4, 5, 0]


@needs_node
def test_pingpong_spread_counts_only_initiators(tmp_path: Path) -> None:
    out = built_page(
        tmp_path,
        a=[
            spread_record(
                "coord.pingpong",
                "pingpong",
                f"pingpong-{nodes}",
                [
                    (node, ns, 409_600 if ops else 0, ops)
                    for node in range(nodes)
                    for ns, ops in (
                        (2_000_000_000 if node == 0 else 1_000_000_000, 100),
                        (500_000_000 if node == 1 else 1_000_000_000, 100),
                        (4_000_000_000, 0),
                        (4_000_000_000, 0),
                    )
                ],
            )
            for nodes in (2, 4)
        ],
    )
    fig = stat_figure(out, "coord.pingpong", "Pingpong rank spread")
    assert [
        (m["data-stat"], m["data-x"], float(m["data-median"]))
        for n in fig
        if "data-stat" in (m := n["attrs"])
    ] == [
        ("slowest rank", "2 nodes · 8 ranks", 0.5),
        ("slowest rank", "4 nodes · 16 ranks", 0.5),
        ("fastest rank", "2 nodes · 8 ranks", 2),
        ("fastest rank", "4 nodes · 16 ranks", 2),
    ]
    fig = straggler_figure(out, "coord.pingpong", place="8r·2n")
    (note,) = [text(n) for n in fig if n["tag"] == "p" and "did no op" in text(n)]
    assert note == (
        "2 nodes · 8 ranks · 1 node under 0.8× the median node · "
        "4 ranks did no op (partners record no ops by design) · "
        "ranks started within 0 ns · straggler_ratio 2 (duration ratio)"
    )
    assert [row[0] for row in straggler_tables(fig)[1][1:]] == ["0", "1", "4", "5"]


@needs_node
def test_pingpong_stragglers_explain_idle_partner_nodes(tmp_path: Path) -> None:
    record = spread_record(
        "coord.pingpong",
        "pingpong",
        "pingpong-partner-node",
        [(0, 10**9, 409_600, 100)] * 2 + [(1, 10**9, 0, 0)] * 2,
    )
    out = built_page(tmp_path, a=[record])
    fig = straggler_figure(out, "coord.pingpong", place="4r·2n")
    assert (
        "2 nodes · 4 ranks · 0 nodes under 0.8× the median node · "
        "2 ranks did no op (partners record no ops by design) · "
        "1 node did no op (partners record no ops by design) · "
        "ranks started within 0 ns · straggler_ratio 1 (duration ratio)"
    ) in [text(n) for n in fig if n["tag"] == "p"]


@needs_node
def test_fio_mixed_iops_spread_uses_ops_for_ranks_and_nodes(tmp_path: Path) -> None:
    records = []
    for nodes in (2, 3):
        ranks = [
            (i, 10**9, 1_638_400, 100) if i == 0 else (i, 10**9, 409_600, 200)
            for i in range(nodes)
        ]
        phase = make_phase(ranks, name="mixed")
        half = make_phase([(i, ns, b // 2, ops // 2) for i, ns, b, ops in ranks])
        direction = DirectionRecord(
            bytes=half.bytes,
            ops=half.ops,
            throughput_bps=half.throughput_bps,
            ops_per_s=half.ops_per_s,
            latency=half.latency,
        )
        mixed = phase.model_copy(
            update={"directions": {"read": direction, "write": direction}}
        )
        sections = [mixed]
        if nodes == 3:
            sections.append(
                make_phase(
                    [(i, 10**9, 104_857_600, 100) for i in range(nodes)], name="large"
                )
            )
        records.append(
            make_record(
                *sections,
                scenario="fio.job",
                run_id=make_run_id("fio.job", f"fio-{nodes}"),
            )
        )
    out = built_page(tmp_path, a=records)
    rendered, _ = drawn(out, "?view=bench&b=fio.job&place=3r·3n", read_url=False)
    latency = figure_by_title(rendered, "Section latency")
    assert [text(n) for n in latency if n["tag"] == "h5"] == ["mixed"]
    assert [text(n) for n in latency if n["tag"] == "h6"] == [
        "Mixed read latency",
        "Mixed write latency",
    ]
    spread = figure_by_title(rendered, "Section rank spread")
    assert [text(n) for n in spread if n["tag"] == "h5"] == ["mixed"]
    assert [text(n) for n in spread if n["attrs"].get("class") == "caption"] == [
        "Rank and node rates cover both directions."
    ]
    assert [
        (m["data-stat"], m["data-median"])
        for n in spread
        if "data-stat" in (m := n["attrs"]) and "data-x" in m
    ] == [
        ("slowest rank", "1"),
        ("slowest rank", "0.5"),
        ("fastest rank", "2"),
        ("fastest rank", "1"),
    ]
    fig = straggler_figure(out, "fio.job", place="3r·3n")
    node_rows, rank_rows, _ = straggler_tables(fig)
    assert (node_rows[1][0], node_rows[1][2], rank_rows[1][0], rank_rows[1][3]) == (
        "h0",
        "0.5×",
        "0",
        "0.5×",
    )
    rid = make_run_id("fio.job", "fio-3")
    assert [
        n["attrs"]["href"]
        for n in fig
        if n["tag"] == "a" and text(n).startswith("this repeat's ")
    ] == [
        f"job.html?rid={rid}&ph=0#nodes-view",
        f"job.html?rid={rid}&ph=0#ranks-view",
    ]
    earlier = straggler_figure(out, "fio.job", place="2r·2n")
    assert [
        text(n) for n in earlier if n["attrs"].get("class") == "note section-links"
    ] == ["large: no cell at 2r·2n"]


@needs_node
def test_visibility_uses_the_generic_card_layout(tmp_path: Path) -> None:
    runs: list[tuple[RunRecord, dict[str, Any] | None]] = [
        (
            on_mount(
                make_record(
                    make_phase(
                        [(node, 10**9, 0, 120) for node in range(nodes)],
                        name="visibility",
                    ),
                    scenario="coord.visibility",
                    params={
                        "pairing": "cross_node",
                        "pollers_per_rank": pollers,
                        "poll": "open",
                    },
                    semantics=(check("visible_within_timeout", True, nodes * 120),),
                    run_id=f"visibility-{nodes}-{pollers}",
                ),
                "nfs4",
                None,
                [IN_FORCE] * nodes,
            ),
            delay_doc(120, {600: 120}, 120),
        )
        for nodes in (2, 4)
        for pollers in (1, 2)
    ]
    out = delay_report(tmp_path, a=runs)
    nodes, _ = drawn(out, "?view=bench&b=coord.visibility", read_url=False)
    (checks,) = [n for n in side(nodes) if n["attrs"].get("class") == "checks"]
    assert [text(n).strip() for n in walk(checks) if n["tag"] == "th"] == [
        "property",
        "a",
        "visible_within_timeout",
    ]
    assert [text(n) for n in side(nodes) if n["tag"] == "h4"] == [
        "Mount options in force",
        "Visibility observation delay, upper bound r − a (reader clock)",
    ]
    (support,) = [n for n in nodes if n["attrs"].get("class") == "grid12 support"]
    assert [text(n) for n in walk(support) if n["tag"] == "h4"] == [
        "Visibility rank spread",
        "Visibility stragglers",
        "Share of polls that saw the new state by each observation delay upper bound",
        "Visibility delay p99",
    ]
    assert next(text(n) for n in nodes if n["tag"] == "h4") == "Visibility poll time"


@needs_node
def test_visibility_poll_time_ladder_leads_at_one_placement_with_sizes(
    tmp_path: Path,
) -> None:
    runs: list[tuple[RunRecord, dict[str, Any] | None]] = [
        (
            make_record(
                make_phase([(0, 10**9, 0, 0), (1, 10**9, 0, 120)], name="visibility"),
                scenario="coord.visibility",
                params={"pairing": "cross_node", "pollers_per_rank": pollers},
                semantics=(check("visible_within_timeout", True, 120),),
                run_id=f"visibility-{pollers}",
            ),
            delay_doc(120, {600: 120}),
        )
        for pollers in (1, 2)
    ]
    out = delay_report(tmp_path, a=runs)
    nodes, _ = drawn(out, "?view=bench&b=coord.visibility", read_url=False)
    lead = first_chart(nodes)
    assert next(text(n) for n in lead if n["tag"] == "h4") == "Visibility poll time"
    assert [text(n) for n in lead if n["attrs"].get("class") == "caption"] == [
        "poll time: the time to the try that saw the change"
    ]
    assert [n["attrs"]["data-stat"] for n in lead if "data-stat" in n["attrs"]] == [
        "p50",
        "p90",
        "p99",
        "max",
    ]
    size = figure_by_title(nodes, "Visibility delay p99")
    assert [m["data-x"] for m in outcome_marks(size)] == [
        "1 poller/rank · 1/node · 2 ranks\n2 nodes × 1",
        "2 pollers/rank · 2/node · 2 ranks\n2 nodes × 1",
    ]


@needs_node
def test_lock_rate_along_scale_shows_efficiency(tmp_path: Path) -> None:
    rs = [
        r.model_copy(update={"workload": load_scenario("coord.lock").workload})
        for nodes, ops in ((2, 100), (4, 75))
        for r in catalog_repeats(3, "coord.lock", "lock", nodes, nodes, ops)
    ]
    fig = stat_figure(built_page(tmp_path, a=rs), "coord.lock", "Lock op rate")
    assert [text(n) for n in fig if n["attrs"].get("class") == "sub"] == [
        "updates/s · linear from 0",
    ]
    assert [(m["data-x"], m["data-median"]) for m in outcome_marks(fig)] == [
        ("2 nodes · 2 ranks", "200"),
        ("4 nodes · 4 ranks", "300"),
    ]
    assert [text(n).strip() for n in fig if n["attrs"].get("class") == "slopes"] == [
        "a ×1.5 of ideal ×2 · 75% efficiency · 2 to 4 nodes at 1 rank/node"
    ]
    assert len(ideal_points(fig)) == 1


@needs_node
def test_claim_rate_along_scale_shows_efficiency(tmp_path: Path) -> None:
    runs = [
        r
        for nodes, ops in ((2, 100), (4, 60))
        for r in catalog_repeats(3, "coord.claim", "claim", nodes, nodes, ops)
    ]
    fig = stat_figure(built_page(tmp_path, a=runs), "coord.claim", "Claim op rate")
    assert [text(n) for n in fig if n["attrs"].get("class") == "sub"] == [
        "claims/s · linear from 0"
    ]
    assert [(m["data-x"], m["data-median"]) for m in outcome_marks(fig)] == [
        ("2 nodes · 2 ranks", "200"),
        ("4 nodes · 4 ranks", "240"),
    ]
    assert [text(n).strip() for n in fig if n["attrs"].get("class") == "slopes"] == [
        "a ×1.2 of ideal ×2 · 60% efficiency · 2 to 4 nodes at 1 rank/node"
    ]


@needs_node
def test_one_placement_rate_dots_name_the_absent_scaling_read(tmp_path: Path) -> None:
    runs = catalog_repeats(3, "coord.claim", "claim", 2, 2, 100)
    fig = stat_figure(built_page(tmp_path, a=runs), "coord.claim", "Claim op rate")
    assert [text(n) for n in fig if n["attrs"].get("class") == "caption"] == [
        "one placement: no scaling read"
    ]
    assert [
        text(n) for n in fig if n["tag"] == "td" and text(n).endswith("claims/s")
    ] == [
        "200 claims/s",
        "200 claims/s",
        "200 claims/s",
    ]


def outcome_marks(fig: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [n["attrs"] for n in fig if "data-median" in n["attrs"]]


@needs_node
def test_outcome_share_lines_join_only_observed_shares(tmp_path: Path) -> None:
    records = [
        make_record(
            with_hazards(
                make_phase([(i, 10**9, 0, 100) for i in range(nodes)], name="lock"),
                PhaseHazards(
                    lock_wait=LOCK.model_copy(
                        update={"contenders": contenders, "starved": starved}
                    )
                ),
            ),
            scenario="coord.lock",
            run_id=f"lock-{nodes}",
        )
        for nodes, contenders, starved in [(2, 32, 0), (4, 128, 10), (8, 512, 288)]
    ]
    fig = stat_figure(
        built_page(tmp_path, a=records), "coord.lock", "Starved contender share"
    )
    zero, *observed = outcome_marks(fig)
    assert [
        (p["data-k"], p["data-n"], p["data-median"]) for p in [zero, *observed]
    ] == [
        ("0", "32", "0"),
        ("10", "128", "0.078125"),
        ("288", "512", "0.5625"),
    ]
    assert zero["class"].startswith("hollow ")
    assert float(zero["data-y"]) == pytest.approx(0.0893681989862648)
    assert zero["data-y"] == zero["data-max"]
    assert [
        n["attrs"]["points"]
        for n in fig
        if n["tag"] == "polyline" and n["attrs"].get("class", "").startswith("line ")
    ] == [" ".join(f"{p['cx']},{p['cy']}" for p in observed)]


@needs_node
def test_outcome_share_line_breaks_at_an_interior_zero(tmp_path: Path) -> None:
    runs = [
        make_record(
            with_hazards(
                make_phase([(i, 10**9, 0, 100) for i in range(nodes)], name="lock"),
                PhaseHazards(
                    lock_wait=LOCK.model_copy(
                        update={"contenders": contenders, "starved": starved}
                    )
                ),
            ),
            scenario="coord.lock",
            run_id=f"lock-{nodes}",
        )
        for nodes, contenders, starved in [
            (2, 32, 8),
            (3, 64, 12),
            (4, 128, 0),
            (5, 256, 64),
            (6, 512, 192),
        ]
    ]
    fig = stat_figure(
        built_page(tmp_path, a=runs), "coord.lock", "Starved contender share"
    )
    marks = outcome_marks(fig)
    assert [(p["data-k"], p["data-n"]) for p in marks] == [
        ("8", "32"),
        ("12", "64"),
        ("0", "128"),
        ("64", "256"),
        ("192", "512"),
    ]
    assert marks[2]["class"].startswith("hollow ")
    assert [
        n["attrs"]["points"]
        for n in fig
        if n["tag"] == "polyline" and n["attrs"].get("class", "").startswith("line ")
    ] == [
        " ".join(f"{p['cx']},{p['cy']}" for p in pair)
        for pair in (marks[:2], marks[3:])
    ]


@needs_node
def test_append_lost_share_draws_worst_repeat_and_reference(tmp_path: Path) -> None:
    records = [
        make_record(
            with_hazards(
                make_phase(
                    [(i, 10**9, 6400, 100) for i in range(nodes)], name="append"
                ),
                PhaseHazards(append=append_outcome(lost, 200)),
            ),
            scenario="coord.append",
            run_id=f"append-{nodes}-{lost}",
        )
        for nodes, lost in [(2, 0), (2, 20), (4, 50)]
    ]
    fig = stat_figure(
        built_page(tmp_path, a=records), "coord.append", "Lost append share"
    )
    assert [text(n) for n in fig if n["attrs"].get("class") == "sub"] == [
        "appended records · worst repeat · linear"
    ]
    assert [
        (p["data-k"], p["data-n"], p["data-median"]) for p in outcome_marks(fig)
    ] == [
        ("20", "200", "0.1"),
        ("50", "200", "0.25"),
    ]
    (curve,) = [
        n["attrs"]
        for n in fig
        if n["attrs"].get("data-ref") == "one node keeps its records"
    ]
    assert (curve["data-y0"], curve["data-y1"]) == ("0.5", "0.75")
    assert "No torn, duplicated, foreign, or out-of-order records were recorded." in [
        text(n) for n in fig if n["tag"] == "p"
    ]


@needs_node
def test_append_log_outcomes_draw_recorded_chunk_counts(tmp_path: Path) -> None:
    records = [
        make_record(
            with_hazards(
                make_phase(
                    [(i, 10**9, 6400, 100) for i in range(nodes)], name="append"
                ),
                PhaseHazards(
                    append=append_outcome(1, 200).model_copy(
                        update={
                            "torn": 2,
                            "duplicated": nodes,
                            "foreign": 201,
                            "out_of_order": 0,
                        },
                    )
                ),
            ),
            scenario="coord.append",
            run_id=f"append-{nodes}",
        )
        for nodes in (2, 4)
    ]
    fig = stat_figure(
        built_page(tmp_path, a=records), "coord.append", "Append log outcomes"
    )
    assert [(p["data-series"], p["data-median"]) for p in outcome_marks(fig)] == [
        ("a · duplicated", "2"),
        ("a · duplicated", "4"),
        ("a · foreign", "201"),
        ("a · foreign", "201"),
        ("a · out of order", "0"),
        ("a · out of order", "0"),
        ("a · torn", "2"),
        ("a · torn", "2"),
    ]


@needs_node
def test_replace_lookup_shares_draw_pooled_counts_and_exact_bounds(
    tmp_path: Path,
) -> None:
    runs: list[tuple[RunRecord, dict[str, Any] | None]] = []
    for nodes, [missing, estale] in [(2, [0, 1]), (4, [3, 0])]:
        for repeat in range(2):
            rec = spread_record(
                "coord.replace",
                "replace",
                f"replace-{nodes}-{repeat}",
                [(i, 10**9, 0, 100 if i else 0) for i in range(nodes)],
            )
            runs.append(
                (
                    rec,
                    {
                        "role": "reader",
                        "reads": 100 // (nodes - 1),
                        "kinds": {
                            "missing": missing if repeat == 0 else 0,
                            "estale": estale if repeat == 0 else 0,
                            "torn": 0,
                            "older": 0,
                        },
                        "witnesses": {},
                    },
                )
            )
    fig = stat_figure(
        delay_report(tmp_path, a=runs),
        "coord.replace",
        "Missing-name and ESTALE lookup shares",
    )
    assert [text(n) for n in fig if n["attrs"].get("class") == "sub"] == [
        "lookups · pooled over repeats · log"
    ]
    marks = outcome_marks(fig)
    assert {(p["data-series"], p["data-n"], p["data-k"]) for p in marks} == {
        ("a · missing name", "200", "0"),
        ("a · missing name", "198", "9"),
        ("a · ESTALE", "200", "1"),
        ("a · ESTALE", "198", "0"),
    }
    zero, one = [
        next(p for p in marks if p["data-k"] == k and p["data-n"] == "200")
        for k in ("0", "1")
    ]
    assert zero["class"].split()[0] == "hollow"
    assert [
        float(zero[k]) for k in ("data-median", "data-min", "data-max", "data-y")
    ] == pytest.approx([0.0, 0.0, 0.014867039231272083, 0.014867039231272083])
    assert [float(one[k]) for k in ("data-min", "data-max")] == pytest.approx(
        [0.00012658102786701313, 0.02754189845720649]
    )
    assert any(n["tag"] == "td" and text(n) == "< 1.49e-2" for n in fig)
    assert any(
        "< 1.49e-2 a · missing name" in n["attrs"].get("aria-label", "") for n in fig
    )


@pytest.fixture
def replace_lookup_page(tmp_path: Path) -> Path:
    return delay_report(
        tmp_path,
        a=[
            (
                spread_record(
                    "coord.replace",
                    "replace",
                    f"replace-{nodes}",
                    [(i, 10**9, 0, 100 if i else 0) for i in range(nodes)],
                ),
                reader(100, missing=missing, estale=estale),
            )
            for nodes, missing, estale in [(2, 0, 1), (3, 0, 2), (4, 23, 23)]
        ],
    )


@needs_node
def test_outcome_share_without_a_segment_labels_its_last_mark(
    replace_lookup_page: Path,
) -> None:
    fig = stat_figure(
        replace_lookup_page, "coord.replace", "Missing-name and ESTALE lookup shares"
    )
    marks = [p for p in outcome_marks(fig) if p["data-series"] == "a · missing name"]
    assert [(p["data-k"], p["data-n"]) for p in marks] == [
        ("0", "100"),
        ("0", "200"),
        ("69", "300"),
    ]
    labels = [n for n in fig if n["attrs"].get("class") == "ink2 end"]
    assert sorted(lines_of(n) for n in labels) == ["ESTALE", "missing name"]
    (label,) = [n for n in labels if lines_of(n) == "missing name"]
    (leader,) = [
        n["attrs"]
        for n in fig
        if n["attrs"].get("class") == "leader"
        and float(n["attrs"]["y2"]) == float(label["attrs"]["y"]) - 4
    ]
    assert (float(leader["x1"]), float(leader["y1"])) == pytest.approx(
        (float(marks[-1]["cx"]) + 6, float(marks[-1]["cy"]))
    )


@needs_node
def test_outcome_share_help_names_the_independent_trial_assumption(
    replace_lookup_page: Path,
) -> None:
    nodes, _ = drawn(replace_lookup_page, "?view=bench&b=coord.replace", read_url=False)
    (how,) = [
        n for n in nodes if n["tag"] == "details" and n["attrs"].get("class") == "how"
    ]
    (note,) = [
        text(n)
        for n in walk(how)
        if n["tag"] == "p" and text(n).startswith("For n trials")
    ]
    assert note.startswith(
        "For n trials, a zero outcome count uses the one-sided 95% upper bound "
        "1 − 0.05^(1/n), and a nonzero count uses two-sided 95% Clopper-Pearson "
        "bounds. The bounds assume independent trials. Trials that share a node, "
        "reader, or client cache can be dependent."
    )


@needs_node
def test_replace_lookup_chart_names_placements_without_counts(tmp_path: Path) -> None:
    runs = [
        (
            spread_record(
                "coord.replace",
                "replace",
                f"replace-{nodes}",
                [(i, 10**9, 0, 100 if i else 0) for i in range(nodes)],
            ),
            raw,
        )
        for nodes, raw in (
            (
                2,
                {
                    "role": "reader",
                    "reads": 100,
                    "kinds": {"missing": 1, "estale": 0, "torn": 0, "older": 0},
                    "witnesses": {},
                },
            ),
            (3, None),
            (4, {"role": "reader", "reads": 100}),
        )
    ]
    fig = stat_figure(
        delay_report(tmp_path, a=runs),
        "coord.replace",
        "Missing-name and ESTALE lookup shares",
    )
    assert [
        text(n)
        for n in fig
        if n["attrs"].get("class") == "note" and "lookup counts" in text(n)
    ] == [
        "No lookup counts were recorded at 3r·3n (incomplete raw side files) or 4r·4n."
    ]


@needs_node
def test_visibility_first_try_stale_draws_zero_by_poll_method(tmp_path: Path) -> None:
    rs = [
        make_record(
            with_hazards(
                make_phase(
                    [(i, 10**9, 0, 100) for i in range(nodes)], name="visibility"
                ),
                PhaseHazards(
                    stale_read=STALE.model_copy(
                        update={
                            "method": method,
                            "polls": 100,
                            "first_try_stale": 0,
                            "first_try_stale_share": 0.0,
                        }
                    )
                ),
            ),
            scenario="coord.visibility",
            params={"poll": method},
            run_id=f"{method}-{nodes}",
        )
        for method in ("open", "stat")
        for nodes in (2, 4)
    ]
    out = built_page(tmp_path, a=rs)
    fig = stat_figure(out, "coord.visibility", "First-try stale share")
    assert [text(n) for n in fig if n["tag"] == "h5"] == ["poll open", "poll stat"]
    assert [text(n) for n in fig if n["attrs"].get("class") == "sub"] == [
        "polls · worst repeat · log"
    ]
    marks = outcome_marks(fig)
    assert [(p["data-k"], p["data-n"], p["class"].split()[0]) for p in marks] == [
        ("0", "100", "hollow"),
    ] * 4
    assert [float(p["data-y"]) for p in marks] == pytest.approx(
        [0.029513049607039932] * 4
    )
    assert [text(n) for n in fig if n["tag"] == "td"].count("< 2.95e-2") == 4


@pytest.fixture
def lock_outcome_page(tmp_path: Path) -> Path:
    return built_page(
        tmp_path,
        a=[
            make_record(
                with_hazards(
                    make_phase([(i, 10**9, 0, 100) for i in range(nodes)], name="lock"),
                    PhaseHazards(
                        lock_wait=LOCK.model_copy(
                            update={
                                "contenders": nodes,
                                "starved": nodes // 4 if worst else 0,
                                "jain_fairness": fairness if worst else 1.0,
                                "wait_p50_ns": 100 * nodes if worst else 10,
                                "wait_p99_ns": 1000 * nodes if worst else 100,
                                "wait_max_ns": 2000 * nodes if worst else 200,
                                "hold_p50_ns": 200 * nodes if worst else 20,
                                "hold_p99_ns": 2000 * nodes if worst else 200,
                            }
                        )
                    ),
                ),
                scenario="coord.lock",
                run_id=f"lock-{nodes}-{worst}",
            )
            for nodes, fairness in [(2, 1.0), (4, 0.6)]
            for worst in (False, True)
        ],
    )


@needs_node
def test_lock_wait_and_hold_draw_worst_repeat_stat_lines(
    lock_outcome_page: Path,
) -> None:
    fig = stat_figure(lock_outcome_page, "coord.lock", "Lock wait and hold")
    assert [text(n) for n in fig if n["attrs"].get("class") == "sub"] == [
        "repeat with the longest wait · log"
    ]
    assert sorted(
        (p["data-series"], int(p["data-median"])) for p in outcome_marks(fig)
    ) == [
        ("a · hold p50", 400),
        ("a · hold p50", 800),
        ("a · hold p99", 4000),
        ("a · hold p99", 8000),
        ("a · wait p50", 200),
        ("a · wait p50", 400),
        ("a · wait p99", 2000),
        ("a · wait p99", 4000),
    ]


@needs_node
def test_lock_chart_labels_single_system_lines_by_lane(lock_outcome_page: Path) -> None:
    fig = stat_figure(lock_outcome_page, "coord.lock", "Lock wait and hold")
    assert sorted(
        lines_of(n) for n in fig if n["attrs"].get("class") == "ink2 end"
    ) == ["hold p50", "hold p99", "wait p50", "wait p99"]


@needs_node
def test_lock_fairness_draws_starved_share_and_jain_index(
    lock_outcome_page: Path,
) -> None:
    fig = stat_figure(lock_outcome_page, "coord.lock", "Starved contender share")
    assert [text(n) for n in fig if n["attrs"].get("class") == "sub"] == [
        "contenders · repeat with the longest wait · linear"
    ]
    assert [
        (p["data-k"], p["data-n"], p["data-median"]) for p in outcome_marks(fig)
    ] == [
        ("0", "2", "0"),
        ("1", "4", "0.25"),
    ]
    jain = stat_figure(lock_outcome_page, "coord.lock", "Jain fairness index")
    assert [text(n) for n in jain if n["attrs"].get("class") == "sub"] == [
        "repeat with the longest wait · linear"
    ]
    assert [p["data-median"] for p in outcome_marks(jain)] == ["1", "0.6"]
    assert [
        text(n)
        for n in jain
        if n["tag"] == "text" and n["attrs"].get("text-anchor") == "end"
    ][:6] == [
        "0",
        "0.2",
        "0.4",
        "0.6",
        "0.8",
        "1",
    ]


@needs_node
def test_lock_chart_captions_explain_the_measurements(lock_outcome_page: Path) -> None:
    """The lock charts show wait and hold percentiles, starved share, and rank
    rates. Their captions define the bounds, the starvation threshold, and
    what the ranks count."""
    assert {
        title: [
            text(n)
            for n in stat_figure(lock_outcome_page, "coord.lock", title)
            if n["tag"] == "p" and n["attrs"].get("class") == "caption"
        ]
        for title in (
            "Lock wait and hold",
            "Starved contender share",
            "Lock rank spread",
        )
    } == {
        "Lock wait and hold": [
            (
                "A percentile reads as at most the largest wait or hold of its "
                "histogram bucket, which is within 1/32 of the true value."
            )
        ],
        "Starved contender share": [
            (
                "A contender starved when one of its waits lasted at least half its "
                "time in the phase."
            )
        ],
        "Lock rank spread": ["Rank rates count locked increments."],
    }


@needs_node
@pytest.mark.parametrize(
    ("units", "labels", "medians"),
    [
        (("file", "tree"), ["unit file", "unit tree"], [(2e6, 4e6), (6e6, 12e6)]),
        (("file",), [], [(2e6, 4e6)]),
    ],
    ids=["two-units", "one-unit"],
)
def test_replace_latency_panels_follow_unit(
    tmp_path: Path,
    units: tuple[str, ...],
    labels: list[str],
    medians: list[tuple[float, float]],
) -> None:
    rs = [
        make_record(
            make_phase(
                [(0, 10**9, 0, 0)]
                + [(i, nodes * factor * 100_000_000, 0, 100) for i in range(1, nodes)],
                name="replace",
            ),
            scenario="coord.replace",
            params={"unit": unit, "placement": placement},
            semantics=(check("atomic_replace", True, 100),),
            run_id=f"replace-{unit}-{placement}-{nodes}",
        )
        for unit, factor in (("file", 1), ("tree", 3))
        if unit in units
        for placement in ("same_node", "cross_node")
        for nodes in (2, 4)
    ]
    fig = stat_figure(built_page(tmp_path, a=rs), "coord.replace", "Replace latency")
    assert [text(n) for n in fig if n["tag"] == "h5"] == labels
    panels = [n for n in fig if n["attrs"].get("class") == "facet"]
    assert len(panels) == len(medians)
    for panel, (small, large) in zip(panels, medians):
        assert [
            (mark["data-stat"], mark["data-x"], float(mark["data-median"]))
            for node in walk(panel)
            if "data-median" in (mark := node["attrs"])
        ] == [
            (stat, x, value)
            for stat in ("p50", "p90", "p99", "max")
            for x, value in (
                ("2 nodes · 2 ranks", small),
                ("4 nodes · 4 ranks", large),
            )
        ]


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "idle", "median"),
    [
        ("coord.pingpong", "did no op (partners record no ops by design)", "p99"),
        ("coord.replace", "did no op (writers record no ops by design)", "rate"),
        ("coord.visibility", "did no op (only pollers record ops)", "p50"),
        ("coord.claim", "won no tasks", "p99"),
    ],
)
def test_stragglers_names_idle_ranks_and_the_repeat_metric(
    tmp_path: Path,
    benchmark: str,
    idle: str,
    median: str,
) -> None:
    phase = benchmark.split(".")[1]
    rs = [
        spread_record(
            benchmark,
            phase,
            f"{phase}-{nodes}",
            [
                (i, 10**9, 0, ops)
                for i in range(nodes)
                for ops in (
                    (0, 10)
                    if i == 0 and benchmark == "coord.replace"
                    else (0, 100)
                    if i == 0
                    else (100, 100)
                )
            ],
        )
        for nodes in (2, 4)
    ]
    if benchmark == "coord.replace":
        rs = [
            r.model_copy(
                update={
                    "phases": [
                        p.model_copy(
                            update={
                                "latency": p.latency.model_copy(update={"p99_ns": None})
                            }
                        )
                        for p in r.phases
                    ]
                }
            )
            for r in rs
        ]
    fig = straggler_figure(built_page(tmp_path, a=rs), benchmark, place="8r·4n")
    notes = [text(n) for n in fig if n["tag"] == "p"]
    assert any(f" · 1 rank {idle} · " in note for note in notes)
    assert (
        f"8r·4n in color, each other placement gray. Each line is the repeat that supplied its cell's median {median}."
    ) in notes

    if benchmark == "coord.claim":
        assert straggler_tables(straggler_panel(fig, "Ranks that won no tasks")) == [
            [["rank", "node", "time"], ["0", "h0", "1 s"]]
        ]
    else:
        assert not any(
            text(n).startswith("Ranks that") for n in fig if n["tag"] == "h6"
        )


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase", "words"),
    [
        ("coord.claim", "claim", "won no tasks"),
        ("coord.lock", "lock", "completed no locked increment"),
    ],
    ids=["claim", "lock"],
)
def test_stragglers_list_ranks_that_did_no_op(
    tmp_path: Path, benchmark: str, phase: str, words: str
) -> None:
    """At both placements only the last rank has zero ops after 30 s."""
    out = built_page(tmp_path, a=idle_rank_records(benchmark, phase))
    fig = straggler_figure(out, benchmark, place="8r·4n")
    (counts,) = [
        text(n)
        for n in fig
        if n["tag"] == "p" and text(n).startswith("4 nodes · 8 ranks")
    ]
    assert f" · 1 rank {words} · " in counts
    heading = f"Ranks that {words}"
    assert [text(n) for n in fig if n["tag"] == "h6"] == [
        "Nodes",
        "Working ranks",
        "Slowest nodes",
        "Slowest working ranks",
        heading,
        "Slowest recorded ops",
    ]
    assert straggler_tables(straggler_panel(fig, heading)) == [
        [["rank", "node", "time"], ["7", "h3", "30 s"]]
    ]


@needs_node
def test_claim_stragglers_when_every_rank_won_a_task(tmp_path: Path) -> None:
    """Every rank wins one or two tasks in 30 s at both placements."""
    records = idle_rank_records("coord.claim", "claim", last_rank_idle=False)
    fig = straggler_figure(
        built_page(tmp_path, a=records), "coord.claim", place="8r·4n"
    )
    assert [text(n) for n in fig if n["tag"] == "h6"] == [
        "Nodes",
        "Ranks",
        "Slowest nodes",
        "Slowest ranks",
        "Slowest recorded ops",
    ]
    assert not any(
        rows[0] == ["rank", "node", "time"] for rows in straggler_tables(fig)
    )
    assert not any("won no tasks" in text(n) for n in fig if n["tag"] == "p")


@needs_node
def test_claim_stragglers_count_a_node_that_won_no_tasks(tmp_path: Path) -> None:
    benchmark = "coord.claim"
    phase = make_phase([(0, 10**9, 0, 1)] * 2 + [(1, 10**9, 0, 0)] * 2, name="claim")
    record = make_record(phase, scenario=benchmark).model_copy(
        update={"workload": load_scenario(benchmark).workload}
    )
    fig = straggler_figure(built_page(tmp_path, a=[record]), benchmark)
    (counts,) = [
        text(n) for n in fig if n["tag"] == "p" and text(n).startswith("2 nodes ·")
    ]
    assert " · 2 ranks won no tasks · 1 node won no tasks · " in counts


@needs_node
def test_stragglers_list_at_most_five_ranks_that_did_no_op(tmp_path: Path) -> None:
    """Ranks 0 to 8 win tasks and ranks 9 to 15 win none. The record lists its
    ranks in reverse order, and sorting by duration would pick different rows."""
    phase = make_phase(
        [(r // 2, 30 * 10**9, 0, 1 + r % 2) for r in range(9)]
        + [
            (r // 2, seconds * 10**9, 0, 0)
            for r, seconds in enumerate((30, 30, 20, 25, 30, 10, 30), start=9)
        ],
        name="claim",
    )
    phase = phase.model_copy(update={"per_rank": list(reversed(phase.per_rank))})
    record = make_record(phase, scenario="coord.claim").model_copy(
        update={"workload": load_scenario("coord.claim").workload}
    )
    fig = straggler_figure(built_page(tmp_path, a=[record]), "coord.claim")
    panel = straggler_panel(fig, "Ranks that won no tasks")
    assert [n["tag"] for n in panel] == ["h6", "table", "p"]
    assert straggler_tables(panel) == [
        [
            ["rank", "node", "time"],
            ["9", "h4", "30 s"],
            ["10", "h5", "30 s"],
            ["11", "h5", "20 s"],
            ["12", "h6", "25 s"],
            ["13", "h6", "30 s"],
        ]
    ]
    assert text(panel[2]) == "2 more; csv/ranks.csv lists every rank"


@needs_node
def test_torch_save_stragglers_list_the_ranks_that_do_not_save(tmp_path: Path) -> None:
    """Under writer=rank0 only rank 0 saves, twice in 2 s, at 4r·2n and 8r·4n.
    `IDLE_RANKS` keys a part by scenario and phase, so it gives the save part no
    reason, and the card lists ranks 1 to 5 of 8r·4n and counts the other two."""
    records = [
        make_record(
            make_phase(
                [(0, 2 * 10**9, 64 << 20, 2)]
                + [(r // 2, 2 * 10**9, 0, 0) for r in range(1, ranks)],
                name="save",
            ),
            scenario="checkpoint.torch_save",
            params={"writer": "rank0", "device": "cpu"},
            run_id=make_run_id("checkpoint.torch_save", str(ranks)),
        ).model_copy(
            update={"workload": load_scenario("checkpoint.torch_save").workload}
        )
        for ranks in (4, 8)
    ]
    fig = straggler_figure(
        built_page(tmp_path, a=records), "checkpoint.torch_save", place="8r·4n"
    )
    assert [text(n) for n in fig if n["tag"] == "h6"] == [
        "Nodes",
        "Working ranks",
        "Slowest nodes",
        "Slowest working ranks",
        "Ranks that did no op",
        "Slowest recorded ops",
    ]
    panel = straggler_panel(fig, "Ranks that did no op")
    assert straggler_tables(panel) == [
        [
            ["rank", "node", "time"],
            ["1", "h0", "2 s"],
            ["2", "h1", "2 s"],
            ["3", "h1", "2 s"],
            ["4", "h2", "2 s"],
            ["5", "h2", "2 s"],
        ]
    ]
    assert text(panel[2]) == "2 more; csv/ranks.csv lists every rank"
    assert [
        text(n)
        for n in fig
        if n["tag"] == "p" and text(n).startswith("4 nodes · 8 ranks")
    ] == [
        (
            "4 nodes · 8 ranks · 0 nodes under 0.8× the median node · "
            "7 ranks did no op · 3 nodes did no op · "
            "ranks started within 0 ns · straggler_ratio 1 (duration ratio)"
        )
    ]


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase", "counts"),
    [
        (
            "swarm.eventlog",
            "append",
            (
                "4 nodes · 8 ranks · 0 nodes under 0.8× the median node · "
                "2 ranks did no op (only writers record ops) · "
                "1 node did no op (only writers record ops) · "
                "ranks started within 0 ns · straggler_ratio 1 (duration ratio)"
            ),
        ),
        (
            "swarm.eventlog",
            "poll",
            (
                "4 nodes · 8 ranks · 0 nodes under 0.8× the median node · "
                "6 ranks did no op (only consumers record ops) · "
                "3 nodes did no op (only consumers record ops) · "
                "ranks started within 0 ns · straggler_ratio 1 (duration ratio)"
            ),
        ),
        (
            "swarm.board",
            "race-publish",
            (
                "4 nodes · 8 ranks · 0 nodes under 0.8× the median node · "
                "7 ranks did no op (only writers record publishes) · "
                "3 nodes did no op (only writers record publishes) · "
                "ranks started within 0 ns · straggler_ratio 1 (duration ratio)"
            ),
        ),
        (
            "coord.pingpong",
            "pingpong",
            (
                "4 nodes · 8 ranks · 0 nodes under 0.8× the median node · "
                "4 ranks did no op (partners record no ops by design) · "
                "ranks started within 0 ns · straggler_ratio 1 (duration ratio)"
            ),
        ),
        (
            "swarm.eventlog",
            "compact",
            (
                "4 nodes · 8 ranks · 2 ranks did no op (only writers record ops) · "
                "1 node did no op (only writers record ops) · "
                "ranks started within 0 ns · straggler_ratio 1 (duration ratio)"
            ),
        ),
        (
            "swarm.publish",
            "reap",
            (
                "4 nodes · 8 ranks · 6 ranks did no op (only publishers record ops) · "
                "3 nodes did no op (only publishers record ops) · "
                "ranks started within 0 ns · straggler_ratio 1 (duration ratio)"
            ),
        ),
    ],
    ids=["append", "poll", "race-publish", "pingpong", "compact", "reap"],
)
def test_stragglers_name_the_role_that_records_ops(
    tmp_path: Path, benchmark: str, phase: str, counts: str
) -> None:
    """Only writers append, publish, or compact, only consumers poll, only
    publishers reap, and only initiators record pingpong ops."""
    out = built_page(tmp_path, a=role_split_records(benchmark))
    search = urlencode({"view": "bench", "b": benchmark, "place": "8r·4n"})
    nodes, _ = drawn(out, f"?{search}", read_url=False)
    fig = figure_by_title(nodes, f"{phase.capitalize()} stragglers")
    assert not any(text(n).startswith("Ranks that") for n in fig if n["tag"] == "h6")
    assert [
        text(n)
        for n in fig
        if n["tag"] == "p" and text(n).startswith("4 nodes · 8 ranks")
    ] == [counts]


@needs_node
def test_fio_section_rates_keep_the_ideal_and_efficiency(tmp_path: Path) -> None:
    rs = [
        r
        for nodes, bandwidth in [(2, 100_000_000), (4, 75_000_000)]
        for phase, nbytes in [("read-throughput", bandwidth), ("read-iops", 409_600)]
        for r in catalog_repeats(3, "fio.job", phase, nodes, nodes, 100, nbytes=nbytes)
    ]
    nodes, _ = drawn(
        built_page(tmp_path, a=rs), "?view=bench&b=fio.job", read_url=False
    )
    fig = figure_by_title(nodes, "Section throughput")
    assert [text(n) for n in fig if n["tag"] == "h5"] == ["read-throughput"]
    assert [(p["data-x"], p["data-median"]) for p in outcome_marks(fig)] == [
        ("2 nodes · 2 ranks", "200000000"),
        ("4 nodes · 4 ranks", "300000000"),
    ]
    assert [text(n).strip() for n in fig if n["attrs"].get("class") == "slopes"] == [
        "a ×1.5 of ideal ×2 · 75% efficiency · 2 to 4 nodes at 1 rank/node"
    ]
    assert len([n for n in fig if n["attrs"].get("class") == "ideal"]) == 1
    iops = figure_by_title(nodes, "Section op rate")
    assert [text(n) for n in iops if n["tag"] == "h5"] == ["read-iops"]
    assert [p["data-x"] for p in outcome_marks(iops)] == [
        "2 nodes · 2 ranks",
        "4 nodes · 4 ranks",
    ]
    assert [text(n) for n in iops if n["attrs"].get("class") == "sub"] == [
        "IOPS · linear from 0",
    ]


@needs_node
def test_fio_sections_share_charts_and_link_to_other_stragglers(tmp_path: Path) -> None:
    ids = {count: make_run_id("fio.job", f"fio-sections-{count}") for count in (2, 4)}
    rs = []
    for count, rid in ids.items():
        ranks = [(i, 10**9, 100 * 2**20, 100) for i in range(count)]
        half = make_phase([(i, ns, b // 2, ops // 2) for i, ns, b, ops in ranks])
        direction = DirectionRecord(
            bytes=half.bytes,
            ops=half.ops,
            throughput_bps=half.throughput_bps,
            ops_per_s=half.ops_per_s,
            latency=half.latency,
        )
        rs.append(
            make_record(
                make_phase(ranks, name="z-first"),
                make_phase(ranks, name="a-second").model_copy(
                    update={"directions": {"read": direction, "write": direction}}
                ),
                make_phase(ranks, name="m-third"),
                scenario="fio.job",
                run_id=rid,
            ).model_copy(update={"workload": load_scenario("fio.job").workload})
        )
    out = built_page(tmp_path, a=rs)
    board = graphs_view(out)["overview"]["boards"]["4r·4n"]
    assert [r["label"] for r in board if r["benchmark"] == "fio.job"] == [
        "fio.job · z-first throughput ↑"
    ]
    nodes, _ = drawn(
        out,
        "?view=bench&b=fio.job&place=4r·4n",
        read_url=False,
    )
    for title, metric in [
        ("Section latency", "latency"),
        ("Section rank spread", "rank_spread"),
    ]:
        panels = [
            n
            for n in figure_by_title(nodes, title)
            if n["attrs"].get("class") == "section-panel"
        ]
        assert [text(p["children"][0]) for p in panels] == [
            "z-first",
            "a-second",
            "m-third",
        ]
        for panel in panels:
            assert {
                (m["data-metric"], m["data-x"])
                for m in outcome_marks(list(walk(panel)))
            } == {
                (metric, "2 nodes · 2 ranks"),
                (metric, "4 nodes · 4 ranks"),
            }
            if metric == "rank_spread" and text(panel["children"][0]) == "a-second":
                assert {n["attrs"]["href"] for n in walk(panel) if n["tag"] == "a"} == {
                    f"job.html?rid={ids[2]}&ph=1#ranks-view",
                    f"job.html?rid={ids[4]}&ph=1#ranks-view",
                }
    assert [text(n) for n in nodes if n["tag"] == "h4" and "stragglers" in text(n)] == [
        "Z-first stragglers"
    ]
    fig = figure_by_title(nodes, "Z-first stragglers")
    repeat_links = [
        n["attrs"]["href"]
        for n in fig
        if n["tag"] == "a" and text(n).startswith("this repeat's ")
    ]
    rid = ids[4]
    assert repeat_links == [
        f"job.html?rid={rid}&ph=0#nodes-view",
        f"job.html?rid={rid}&ph=0#ranks-view",
    ]
    (links,) = [n for n in fig if n["attrs"].get("class") == "note section-links"]
    assert text(links) == "a-second: Nodes / Ranks · m-third: Nodes / Ranks"
    others = [(text(n), n["attrs"]["href"]) for n in walk(links) if n["tag"] == "a"]
    assert others == [
        ("Nodes", f"job.html?rid={rid}&ph=1#nodes-view"),
        ("Ranks", f"job.html?rid={rid}&ph=1#ranks-view"),
        ("Nodes", f"job.html?rid={rid}&ph=2#nodes-view"),
        ("Ranks", f"job.html?rid={rid}&ph=2#ranks-view"),
    ]
    job = job_html(explore(*rs), rid)
    phases = {
        n["attrs"]["value"]: text(n)
        for n in walk(dom(job, "phases", repeat_links[0].removeprefix("job.html")))
        if n["tag"] == "option"
    }
    opened = [
        urlsplit(dom(job, ":url", href.removeprefix("job.html")))
        for href in [*repeat_links, *(href for _, href in others)]
    ]
    assert [
        (phases[parse_qs(link.query)["ph"][0]], link.fragment) for link in opened
    ] == [
        ("z-first · ranks 4, nodes 4", "nodes-view"),
        ("z-first · ranks 4, nodes 4", "ranks-view"),
        ("a-second · ranks 4, nodes 4", "nodes-view"),
        ("a-second · ranks 4, nodes 4", "ranks-view"),
        ("m-third · ranks 4, nodes 4", "nodes-view"),
        ("m-third · ranks 4, nodes 4", "ranks-view"),
    ]
    assert straggler_tables(fig)[1][0] == [
        "rank",
        "node",
        "rate",
        "× median rank",
        "IO requests",
        "time",
    ]


@needs_node
def test_fio_stragglers_draws_when_only_section_links_are_visible(
    tmp_path: Path,
) -> None:
    first_ranks = [(i, 10**9, 100 * 2**20, 100) for i in range(2)]
    rid = make_run_id("fio.job", "fio-b")
    out = built_page(
        tmp_path,
        a=[
            make_record(
                make_phase(first_ranks, name="a-first"),
                make_phase(first_ranks, name="z-second"),
                scenario="fio.job",
                run_id=make_run_id("fio.job", "fio-a"),
            )
        ],
        b=[
            make_record(
                make_phase(
                    [(i, 10**9, 100 * 2**20, 100) for i in range(4)], name="z-second"
                ),
                scenario="fio.job",
                run_id=rid,
            )
        ],
    )
    fig = straggler_figure(out, "fio.job", place="4r·4n", hide="a")
    assert [text(n) for n in fig if n["tag"] == "h4"] == ["A-first stragglers"]
    assert [n for n in fig if n["attrs"].get("class") == "stragglers-block"] == []
    (links,) = [n for n in fig if n["attrs"].get("class") == "note section-links"]
    assert text(links) == "z-second: Nodes / Ranks"
    assert [(text(n), n["attrs"]["href"]) for n in walk(links) if n["tag"] == "a"] == [
        ("Nodes", f"job.html?rid={rid}&ph=0#nodes-view"),
        ("Ranks", f"job.html?rid={rid}&ph=0#ranks-view"),
    ]


@needs_node
def test_section_without_a_job_page_reads_no_job_page(tmp_path: Path) -> None:
    ranks = [(i, 10**9, 100 * 2**20, 100) for i in range(4)]
    record = make_record(
        make_phase(ranks, name="a-first"),
        make_phase(ranks, name="z-second"),
        scenario="fio.job",
        run_id="fio-legacy",
    )
    fig = straggler_figure(built_page(tmp_path, a=[record]), "fio.job", place="4r·4n")
    (links,) = [n for n in fig if n["attrs"].get("class") == "note section-links"]
    assert text(links) == "z-second: no job page"
    assert [n for n in walk(links) if n["tag"] == "a"] == []


@needs_node
def test_fio_section_latency_shows_shared_notes_once(tmp_path: Path) -> None:
    records = [
        make_record(
            *(
                make_phase(
                    [
                        (
                            i,
                            10**9,
                            100 * 2**20,
                            20 if s == "write" and nodes == 2 else 100,
                        )
                        for i in range(nodes)
                    ],
                    name=s,
                )
                for s in ("read", "write", "randread")
            ),
            scenario="fio.job",
            run_id=make_run_id("fio.job", f"fio-{nodes}"),
        )
        for nodes in (2, 4)
    ]
    fig = stat_figure(built_page(tmp_path, a=records), "fio.job", "Section latency")
    assert [text(n) for n in fig if n["tag"] == "h5"] == ["read", "write", "randread"]
    legend = "p50 ● · p90 ◆ · p99 ▲, each the median over repeats"
    assert [text(n) for n in fig if n["tag"] == "p" and text(n) == legend] == [legend]
    assert [
        text(n) for n in fig[0]["children"] if n["attrs"].get("class") == "note"
    ] == [
        legend,
        "Click a mark to open its repeat's ranks on the job page.",
        "1 of 1 selected system has this cell",
    ]
    (write,) = [
        n
        for n in fig
        if n["attrs"].get("class") == "section-panel"
        and text(n["children"][0]) == "write"
    ]
    assert [text(n) for n in walk(write) if n["attrs"].get("class") == "note"] == [
        "p99 omitted at 2r·2n: needs 100 ops per repeat; repeats have 40"
    ]


def test_append_numbers_compact_the_worst_repeat(tmp_path: Path) -> None:
    nodes = [
        AppendNode(
            node=i,
            writers=1,
            appended=1000,
            lost=lost,
            torn=0,
            duplicated=0,
            out_of_order=0,
            lost_share=lost / 1000,
        )
        for i, lost in enumerate((0, 1000, 500, 1000))
    ]
    append = AppendOutcome(
        writers=4,
        appended=4000,
        lost=2500,
        torn=2,
        duplicated=3,
        out_of_order=4,
        foreign=5,
        lost_share=0.625,
        by_node=nodes,
        witness={},
    )
    record = spread_record(
        "coord.append",
        "append",
        "append-hazards",
        [(i, 1_000_000_000, 64_000, 1000) for i in range(4)],
    )
    phase = record.phases[0].model_copy(update={"hazards": PhaseHazards(append=append)})
    clean = append.model_copy(
        update={
            "lost": 0,
            "torn": 0,
            "duplicated": 0,
            "out_of_order": 0,
            "foreign": 0,
            "lost_share": 0,
            "by_node": [
                n.model_copy(update={"lost": 0, "lost_share": 0}) for n in nodes
            ],
        }
    )
    clean_phase = phase.model_copy(update={"hazards": PhaseHazards(append=clean)})
    out = built_page(
        tmp_path,
        a=[
            record.model_copy(update={"run_id": "clean", "phases": [clean_phase]}),
            record.model_copy(update={"phases": [phase]}),
        ],
    )
    (card,) = graphs_view(out)["benchmarks"][0]["parts"]
    (row,) = card["numbers"]
    assert row["outcomes"]["hazards"] == (
        "ⓘ lost 2,500 of 4,000 appends (node 0 lost 0 of 1,000, node 1 lost 1,000 of 1,000, "
        "node 2 lost 500 of 1,000, node 3 lost 1,000 of 1,000), torn 2, duplicated 3, "
        "foreign 5, out of order 4 (worst of 2 repeats, in 1 of 2)"
    )


@needs_node
def test_append_hazards_keep_repeat_suffix_when_totals_are_charted(
    tmp_path: Path,
) -> None:
    records = [
        make_record(
            with_hazards(
                make_phase([(i, 10**9, 3200, 50) for i in range(nodes)], name="append"),
                PhaseHazards(append=block) if block is not None else None,
            ),
            scenario="coord.append",
            run_id=f"append-{i}",
        )
        for i, (nodes, block) in enumerate(
            [
                (2, append_outcome(0)),
                (2, None),
                (2, append_outcome(25)),
                (4, append_outcome(0, 200)),
            ]
        )
    ]
    nodes, _ = drawn(
        built_page(tmp_path, a=records),
        "?view=bench&b=coord.append&place=2r·2n",
        read_url=False,
    )
    fig = figure_by_title(nodes, "Lost append share")
    assert [(m["data-k"], m["data-n"]) for m in outcome_marks(fig)] == [
        ("25", "100"),
        ("0", "200"),
    ]
    assert [
        text(n) for n in nodes if n["tag"] == "td" and text(n).startswith("hazards: ⓘ ")
    ] == [
        (
            "hazards: ⓘ node 0 lost 25 of 50, node 1 lost 0 of 50 "
            "(worst of 2 repeats, in 1 of 2); not recorded in 1 of 3 repeats"
        )
    ]


@needs_node
def test_clean_append_hazards_keep_the_unplotted_zero_counts(tmp_path: Path) -> None:
    runs = []
    for nodes in (2, 4):
        clean = append_outcome(0, 50 * nodes)
        by_node = [
            clean.by_node[0].model_copy(update={"node": i, "appended": 50})
            for i in range(nodes)
        ]
        phase = make_phase([(i, 10**9, 3200, 50) for i in range(nodes)], name="append")
        runs.append(
            make_record(
                with_hazards(
                    phase,
                    PhaseHazards(
                        append=clean.model_copy(
                            update={"writers": nodes, "by_node": by_node}
                        )
                    ),
                ),
                scenario="coord.append",
                run_id=f"clean-append-{nodes}",
            )
        )
    rendered, _ = drawn(
        built_page(tmp_path, a=runs),
        "?view=bench&b=coord.append&place=2r·2n",
        read_url=False,
    )
    fig = figure_by_title(rendered, "Lost append share")
    assert [(m["data-k"], m["data-n"]) for m in outcome_marks(fig)] == [
        ("0", "100"),
        ("0", "200"),
    ]
    assert [
        text(n) for n in rendered if n["tag"] == "td" and "lost 0 of 50 each" in text(n)
    ] == [
        "hazards: 0 of 100 appends torn or duplicated (nodes 0-1 lost 0 of 50 each)",
        "hazards: 0 of 200 appends torn or duplicated (nodes 0-3 lost 0 of 50 each)",
    ]


@needs_node
def test_append_hazards_keep_gaps_in_node_ranges(tmp_path: Path) -> None:
    block = append_outcome(25)
    block = block.model_copy(
        update={
            "writers": 3,
            "appended": 150,
            "lost": 75,
            "lost_share": 0.5,
            "by_node": [
                block.by_node[0].model_copy(update={"node": i}) for i in (0, 1, 3)
            ],
        }
    )
    phase = make_phase(
        [(i, 10**9, 0 if i == 2 else 3200, 0 if i == 2 else 50) for i in range(4)],
        name="append",
    )
    run = make_record(
        with_hazards(phase, PhaseHazards(append=block)), scenario="coord.append"
    )
    rendered, _ = drawn(
        built_page(tmp_path, a=[run]), "?view=bench&b=coord.append", read_url=False
    )
    assert [
        text(n)
        for n in rendered
        if n["tag"] == "td" and text(n).startswith("hazards: ⓘ ")
    ] == [
        (
            "hazards: ⓘ lost 75 of 150 appends (nodes 0-1 lost 25 of 50 each, "
            "node 3 lost 25 of 50)"
        )
    ]


@needs_node
def test_numbers_keep_the_hazard_facts_the_charts_leave_out(tmp_path: Path) -> None:
    runs = []
    for nodes in (2, 4):
        loss = {
            "by_node": [
                append_outcome(50)
                .by_node[int(i >= nodes // 2)]
                .model_copy(update={"node": i})
                for i in range(nodes)
            ],
            "writers": nodes,
            "appended": 50 * nodes,
            "lost": 25 * nodes,
            "torn": 2,
            "duplicated": 3,
            "out_of_order": 4,
            "foreign": 5,
        }
        for name, phase, hazards in [
            (
                "coord.append",
                "append",
                PhaseHazards(append=append_outcome(50).model_copy(update=loss)),
            ),
            (
                "coord.lock",
                "lock",
                PhaseHazards(
                    lock_wait=LOCK.model_copy(
                        update={
                            "wait_p99_ns": 20_000_000,
                            "wait_p999_ns": 2_000_000_000,
                            "hold_p99_ns": 12_000_000,
                        }
                    )
                ),
            ),
            ("coord.visibility", "visibility", PhaseHazards(stale_read=STALE)),
            ("coord.replace", "replace", None),
        ]:
            ranks: list[Rank] = [
                (i, 10**9, 0, 100 if i or name != "coord.replace" else 0)
                for i in range(nodes)
            ]
            r = make_record(
                with_hazards(make_phase(ranks, name=phase), hazards),
                scenario=name,
                run_id=f"{phase}-{nodes}",
            )
            raw = (
                {
                    "role": "reader",
                    "reads": 100,
                    "kinds": {"missing": 2, "estale": 1, "torn": 0, "older": 0},
                    "witnesses": {},
                }
                if name == "coord.replace"
                else None
            )
            runs.append((r, raw))
    out = delay_report(tmp_path, a=runs)
    for name, expected in [
        (
            "coord.append",
            [
                "hazards: ⓘ node 0 lost 50 of 50, node 1 lost 0 of 50",
                "hazards: ⓘ nodes 0-1 lost 50 of 50 each, nodes 2-3 lost 0 of 50 each",
            ],
        ),
        (
            "coord.lock",
            [
                (
                    "hazards: ⓘ lock wait p99.9 at most 2.00 s, max 11.0 s; "
                    "2 waits over 1 s, 1 over 10 s"
                )
            ]
            * 2,
        ),
        (
            "coord.visibility",
            [
                (
                    "hazards: ⓘ delay p50 at most 3.02 s, max at most 3.02 s; "
                    "poller spread 4.0x"
                )
            ]
            * 2,
        ),
    ]:
        rendered, _ = drawn(out, f"?view=bench&b={name}", read_url=False)
        assert [
            text(n)
            for n in rendered
            if n["tag"] == "td" and text(n).startswith("hazards: ⓘ ")
        ] == expected
    rendered, _ = drawn(out, "?view=bench&b=coord.replace", read_url=False)
    fig = figure_by_title(rendered, "Missing-name and ESTALE lookup shares")
    assert [
        (m["data-series"], m["data-k"], m["data-n"]) for m in outcome_marks(fig)
    ] == [
        ("a · ESTALE", "1", "100"),
        ("a · ESTALE", "3", "300"),
        ("a · missing name", "2", "100"),
        ("a · missing name", "6", "300"),
    ]
    assert not any(
        n["attrs"].get("class") == "rownote" and text(n).startswith("rename race: ")
        for n in rendered
    )


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "params", "title"),
    [
        ("checkpoint.dcp_save", {"device": "cpu"}, "Save stragglers · median repeat"),
        (
            "checkpoint.torch_save",
            {"writer": "all_ranks"},
            "Save stragglers · slowest nodes, ranks and ops of the median repeat",
        ),
    ],
)
def test_stragglers_title_matches_rank_rates(
    tmp_path: Path, benchmark: str, params: dict[str, str], title: str
) -> None:
    out = built_page(
        tmp_path,
        a=catalog_repeats(
            3, benchmark, "save", 2, 2, 2, nbytes=3_000_000, params=params
        ),
    )
    fig = straggler_figure(out, benchmark)
    assert (
        " · ".join(
            text(n) for n in fig if n["tag"] == "h4" or n["attrs"].get("class") == "sub"
        )
        == title
    )


@needs_node
def test_tree_copy_stragglers_show_op_rates_per_working_rank(tmp_path: Path) -> None:
    """Each node has one rank that copies 3 MB in four ops in 1 s."""
    benchmark = "workflow.copy_tree"
    out = built_page(
        tmp_path,
        a=catalog_repeats(
            3, benchmark, "copy", 2, 2, 4, nbytes=3_000_000, params={"method": "copy"}
        ),
    )
    nodes, ranks, _ = straggler_tables(straggler_figure(out, benchmark))
    assert nodes == [
        ["node", "rate per working rank", "× median node"],
        ["h0", "4 ops/s", "1×"],
        ["h1", "4 ops/s", "1×"],
    ]
    assert ranks == [
        ["rank", "node", "rate", "× median rank", "ops", "time"],
        ["0", "h0", "4 ops/s", "1×", "4", "1 s"],
        ["1", "h1", "4 ops/s", "1×", "4", "1 s"],
    ]


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase", "params", "reason"),
    [
        (
            "checkpoint.dcp_save",
            "save",
            {"device": "cpu"},
            "Ranks finish each op together.",
        ),
        (
            "checkpoint.torch_load",
            "load",
            {"writer": "rank0"},
            "File bytes count once per node.",
        ),
    ],
)
def test_checkpoint_suppresses_rank_spread_and_its_note(
    tmp_path: Path, benchmark: str, phase: str, params: dict[str, str], reason: str
) -> None:
    """Both placements time ten ops per rank in 1 s."""
    out = built_page(
        tmp_path,
        a=[
            r
            for nodes in (2, 4)
            for r in catalog_repeats(
                3, benchmark, phase, nodes, nodes, 10, nbytes=3_000_000, params=params
            )
        ],
    )
    nodes, _ = drawn(out, f"?view=bench&b={benchmark}", read_url=False)
    latency = figure_by_title(nodes, f"{phase.capitalize()} latency")
    assert [
        n["attrs"]["data-median"]
        for n in latency
        if n["attrs"].get("data-stat") == "p50"
    ] == ["100000000", "100000000"]
    assert reason in [text(n) for n in nodes if n["tag"] == "p"]
    assert not any("rank spread" in text(n) for n in nodes if n["tag"] in ("h4", "p"))


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase", "params", "reason", "median"),
    [
        (
            "checkpoint.dcp_save",
            "save",
            {"device": "cpu"},
            "Ranks finish each op together.",
            "median p50",
        ),
        (
            "checkpoint.dcp_load_full",
            "load",
            {"device": "cpu"},
            "File bytes count once per node.",
            "median rate",
        ),
        (
            "checkpoint.torch_load",
            "load",
            {"writer": "rank0"},
            "File bytes count once per node.",
            "median max",
        ),
    ],
)
def test_checkpoint_stragglers_show_nodes_without_rank_rates(
    tmp_path: Path,
    benchmark: str,
    phase: str,
    params: dict[str, str],
    reason: str,
    median: str,
) -> None:
    """Two working ranks per node finish two ops each in 1 s and move 1 and 3 MB
    per node. The synchronized save rates each node per working rank. The
    node-credited loads rate each node by its bytes. Torch load has one idle rank.
    """
    credited = phase == "load"
    shares = (0.5, 0.5) if benchmark == "checkpoint.dcp_save" else (1.0, 0.0)
    idle = benchmark == "checkpoint.torch_load"
    ranks: list[Rank] = [
        (node, 10**9, int(nbytes * share), 2)
        for node, nbytes in enumerate((10**6, 3 * 10**6))
        for share in shares
    ]
    if idle:
        ranks.append((1, 10**9, 0, 0))
    runs: list[RunRecord] = []
    for nodes in (2, 4):
        measured = make_phase(
            [
                (node + offset, ns, size, ops)
                for offset in range(0, nodes, 2)
                for node, ns, size, ops in ranks
            ],
            name=phase,
        )
        measured = measured.model_copy(
            update={
                "slow_ops": [
                    SlowOpRecord(
                        rank=3,
                        op_index=1,
                        latency_ns=500_000_000,
                        started_at=measured.started_at,
                        path=None,
                        errno=None,
                    )
                ],
                "start_spread_ns": 3_000_000,
                "exhausted_ranks": 1,
                "straggler_ratio": 1.25,
            }
        )
        runs.extend(
            make_record(
                measured,
                scenario=benchmark,
                params=params,
                run_id=make_run_id(benchmark, f"sample-{nodes}", i),
            ).model_copy(update={"workload": load_scenario(benchmark).workload})
            for i in range(3)
        )
    out = built_page(tmp_path, a=runs)
    fig = straggler_figure(out, benchmark, place=f"{len(ranks)}r·2n")
    assert [text(n) for n in fig if n["tag"] == "h6"] == [
        "Nodes",
        "Slowest nodes",
        "Slowest recorded ops",
    ]
    assert [
        n["attrs"]["aria-label"] for n in fig if n["attrs"].get("role") == "img"
    ] == ["node rate ÷ median node by nodes, slowest to fastest"]
    slow, fast = ("1 MB/s", "3 MB/s") if credited else ("500 kB/s", "1.5 MB/s")
    assert straggler_tables(fig) == [
        [
            [
                "node",
                "node rate" if credited else "rate per working rank",
                "× median node",
            ],
            ["h0", slow, "0.5×"],
            ["h1", fast, "1.5×"],
        ],
        [["rank", "node", "latency", "errno"], ["3", "h1", "500 ms", ""]],
    ]
    counts = (
        f"2 nodes · {len(ranks)} ranks · 1 node under 0.8× the median node"
        + (" · 1 rank did no op" if idle else "")
        + " · ranks started within 3 ms · 1 rank ran out of work before the stonewall"
        " · straggler_ratio 1.25 (duration ratio)"
    )
    paragraphs = [text(n) for n in fig if n["tag"] == "p"]
    node_note = (
        "Each node's rate is its credited file bytes over its longest working rank's "
        "time under this job's load. A node sweep tests node health."
        if credited
        else "Each node's rate is per working rank under this job's load. "
        "A node sweep tests node health."
    )
    assert node_note in paragraphs
    assert reason in paragraphs
    assert counts in paragraphs
    assert (
        f"{len(ranks)}r·2n in color, each other placement gray. "
        f"Each line is the repeat that supplied its cell's {median}."
    ) in paragraphs
    run_id = make_run_id(benchmark, "sample-2")
    assert [n["attrs"]["href"] for n in fig if n["tag"] == "a"] == [
        f"job.html?rid={run_id}&ph=0#nodes-view"
    ]
    (bench,) = graphs_view(out)["benchmarks"]
    support = bench["parts"][0]["support"]
    assert not any(
        d["spec"].get("y", {}).get("metric") == "rank_spread" for d in support
    )
    (chart,) = [d["spec"] for d in support if d["spec"]["type"] == "stragglers"]
    assert [
        (row["view"]["rank_profile"], row["view"]["slowest_ranks"])
        for row in chart["rows"]
    ] == [([], []), ([], [])]


@needs_node
def test_dcp_save_stragglers_count_ranks_and_nodes_that_wrote_no_bytes(
    tmp_path: Path,
) -> None:
    benchmark = "checkpoint.dcp_save"
    phase = make_phase(
        [
            (0, 10**9, 2_000_000, 2),
            (0, 10**9, 0, 2),
            (1, 10**9, 0, 2),
            (1, 10**9, 0, 2),
        ],
        name="save",
    )
    record = make_record(phase, scenario=benchmark, params={"writers": 1}).model_copy(
        update={"workload": load_scenario(benchmark).workload}
    )
    fig = straggler_figure(built_page(tmp_path, a=[record]), benchmark)
    assert (
        "2 nodes · 4 ranks · 0 nodes under 0.8× the median node · "
        "3 ranks wrote no bytes · 1 node wrote no bytes · ranks started within 0 ns · "
        "straggler_ratio 1 (duration ratio)"
    ) in [text(n) for n in fig if n["tag"] == "p"]
    assert straggler_tables(fig) == [
        [["node", "rate per working rank", "× median node"], ["h0", "2 MB/s", "1×"]],
        [["rank", "node", "latency", "errno"]],
    ]


@needs_node
def test_dcp_load_stragglers_count_a_rank_that_loaded_no_bytes_as_working(
    tmp_path: Path,
) -> None:
    benchmark = "checkpoint.dcp_load"
    phase = make_phase([(0, 10**9, 1024, 1), (0, 10**9, 0, 1)], name="load")
    record = make_record(phase, scenario=benchmark).model_copy(
        update={"workload": load_scenario(benchmark).workload}
    )
    fig = straggler_figure(built_page(tmp_path, a=[record]), benchmark)
    assert (
        "1 node · 2 ranks · 0 nodes under 0.8× the median node · "
        "ranks started within 0 ns · straggler_ratio 1 (duration ratio)"
    ) in [text(n) for n in fig if n["tag"] == "p"]
    assert straggler_tables(fig)[0] == [
        ["node", "rate per working rank", "× median node"],
        ["h0", "512 B/s", "1×"],
    ]


@pytest.mark.parametrize(
    ("card", "unit", "omitted", "node_bytes", "counts", "first_idle", "node_rates"),
    [
        pytest.param(
            ("checkpoint.dcp_save", "save", {"writers": 1}),
            "B/s",
            "synchronized",
            (2_000_000, 0),
            (3, 1, 0),
            [(1, "h0", 2 * 10**9), (2, "h1", 10**9), (3, "h1", 10**9)],
            [("h0", 2_000_000, 1)],
            id="writer",
        ),
        pytest.param(
            ("checkpoint.dcp_load", "load", {"device": "cpu"}),
            "B/s",
            "synchronized",
            (2_000_000, 0),
            (0, 0, 1),
            [],
            [("h1", 0, 0), ("h0", 500_000, 2)],
            id="sharded-load",
        ),
        pytest.param(
            ("checkpoint.dcp_load_full", "load", {"device": "cpu"}),
            "B/s",
            "node_credited",
            (2_000_000, 3_000_000),
            (0, 0, 1),
            [],
            [("h0", 1_000_000, 0.5), ("h1", 3_000_000, 1.5)],
            id="node-credited",
        ),
        pytest.param(
            ("metadata.mkdir", "mkdir", {}),
            "MD ops/s",
            None,
            (0, 0),
            (0, 0, 1),
            [],
            [("h0", 1, 2 / 3), ("h1", 2, 4 / 3)],
            id="ops",
        ),
    ],
)
def test_stragglers_count_working_ranks_for_the_card_rate(
    card: tuple[str, str, dict[str, Any]],
    unit: str,
    omitted: RankOmission | None,
    node_bytes: tuple[int, int],
    counts: tuple[int, int, int],
    first_idle: list[tuple[int, str, int]],
    node_rates: list[tuple[str, float, float]],
) -> None:
    scenario, phase_name, params = card
    phase = make_phase(
        [
            (0, 10**9, node_bytes[0], 2),
            (0, 2 * 10**9, 0, 2),
            (1, 10**9, node_bytes[1], 2),
            (1, 10**9, 0, 2),
        ],
        name=phase_name,
    )
    summary = build_summary([make_record(phase, scenario=scenario, params=params)])
    [row] = summary.phases
    view = reduce_stragglers(
        row, summary.ranks, summary.nodes, [], unit, ranks_omitted=omitted
    )
    assert (view.idle_ranks, view.idle_nodes, view.slow_nodes) == counts
    assert view.first_idle_ranks == first_idle
    assert view.slowest_nodes == node_rates
    if omitted is None:
        assert [(r.rank, r.rate, r.ratio) for r in view.slowest_ranks] == [
            (1, 1, 0.5),
            (0, 2, 1),
            (2, 2, 1),
            (3, 2, 1),
        ]
    else:
        assert view.slowest_ranks == []


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "params"),
    [
        ("checkpoint.dcp_load_full", {"device": "cpu"}),
        ("checkpoint.torch_load", {"writer": "rank0"}),
    ],
)
def test_node_credited_nodes_rate_their_bytes_once(
    tmp_path: Path, benchmark: str, params: dict[str, str]
) -> None:
    """Two nodes credit 2 MB each in 1 s, with three of three ranks working on
    node 0 and one of three on node 1.
    """
    phase = make_phase(
        [
            (0, 10**9, 2_000_000, 2),
            (0, 10**9, 0, 2),
            (0, 10**9, 0, 2),
            (1, 10**9, 2_000_000, 2),
            (1, 10**9, 0, 0),
            (1, 10**9, 0, 0),
        ],
        name="load",
    )
    workload = load_scenario(benchmark).workload
    out = built_page(
        tmp_path,
        a=[
            make_record(
                phase, scenario=benchmark, params=params, run_id=f"load-{i}"
            ).model_copy(update={"workload": workload})
            for i in range(3)
        ],
    )
    fig = straggler_figure(out, benchmark, place="6r·2n")
    nodes, _ = straggler_tables(fig)
    assert nodes == [
        ["node", "node rate", "× median node"],
        ["h0", "2 MB/s", "1×"],
        ["h1", "2 MB/s", "1×"],
    ]
    assert any(
        text(n).startswith(
            "2 nodes · 6 ranks · 0 nodes under 0.8× the median node · 2 ranks did no op"
        )
        for n in fig
        if n["tag"] == "p"
    )


@needs_node
def test_independent_checkpoint_readers_show_rank_and_node_rates(
    tmp_path: Path,
) -> None:
    """Three ranks move 2 MB/s each, and rank 2 moves 1 MB/s."""
    benchmark = "checkpoint.torch_load"
    ranks = [
        (0, 10**9, 2 * 10**6, 2),
        (0, 10**9, 2 * 10**6, 2),
        (1, 2 * 10**9, 2 * 10**6, 2),
        (1, 10**9, 2 * 10**6, 2),
    ]
    runs = [
        make_record(
            make_phase(
                [
                    (node + offset, ns, size, ops)
                    for offset in range(0, nodes, 2)
                    for node, ns, size, ops in ranks
                ],
                name="load",
            ),
            scenario=benchmark,
            params={"writer": "all_ranks"},
            run_id=make_run_id(benchmark, f"load-{nodes}", i),
        ).model_copy(update={"workload": load_scenario(benchmark).workload})
        for nodes in (2, 4)
        for i in range(3)
    ]
    out = built_page(tmp_path, a=runs)
    spread = stat_figure(out, benchmark, "Load rank spread")
    assert [
        (a["data-stat"], a["data-median"])
        for n in spread
        if "data-stat" in (a := n["attrs"])
    ] == [("slowest rank", "0.5")] * 2 + [("fastest rank", "1")] * 2
    fig = straggler_figure(out, benchmark, place="4r·2n")
    node_table, rank_table, _ = straggler_tables(fig)
    assert node_table == [
        ["node", "rate per working rank", "× median node"],
        ["h1", "1 MB/s", "0.667×"],
        ["h0", "2 MB/s", "1.33×"],
    ]
    assert rank_table[1] == ["2", "h1", "1 MB/s", "0.5×", "2", "2 s"]
    run_id = make_run_id(benchmark, "load-2")
    assert [n["attrs"]["href"] for n in fig if n["tag"] == "a"] == [
        f"job.html?rid={run_id}&ph=0#nodes-view",
        f"job.html?rid={run_id}&ph=0#ranks-view",
    ]


@needs_node
def test_one_checkpoint_writer_uses_the_working_rank_floor(tmp_path: Path) -> None:
    """The writer takes 1 s for two saves. Only its own rank has a rate."""
    benchmark = "checkpoint.torch_save"
    runs = [
        make_record(
            make_phase(
                [(0, 10**9, 2 * 10**6, 2)]
                + [(n, 10**9, 0, 0) for n in range(1, nodes)],
                name="save",
            ),
            scenario=benchmark,
            params={"writer": "rank0"},
            run_id=make_run_id(benchmark, f"save-{nodes}", i),
        ).model_copy(update={"workload": load_scenario(benchmark).workload})
        for nodes in (2, 4)
        for i in range(3)
    ]
    out = built_page(tmp_path, a=runs)
    rendered, _ = drawn(out, f"?view=bench&b={benchmark}", read_url=False)
    assert "Save rank spread" not in [text(n) for n in rendered if n["tag"] == "h4"]
    assert (
        "rank spread omitted at 2r·2n, 4r·4n: needs 2 working ranks per repeat; "
        "repeats have 1"
    ) in [text(n) for n in rendered if n["tag"] == "p"]
    fig = straggler_figure(out, benchmark, place="2r·2n")
    assert straggler_tables(fig)[1][1:] == [["0", "h0", "2 MB/s", "1×", "2", "1 s"]]
    assert "Fewer than 2 working ranks." in [text(n) for n in fig if n["tag"] == "p"]
    run_id = make_run_id(benchmark, "save-2")
    assert [n["attrs"]["href"] for n in fig if n["tag"] == "a"] == [
        f"job.html?rid={run_id}&ph=0#nodes-view",
        f"job.html?rid={run_id}&ph=0#ranks-view",
    ]


@needs_node
def test_torch_save_latency_fallback_keeps_pack_and_spread(tmp_path: Path) -> None:
    """One writer level times 50 saves per rank at three placements."""
    benchmark = "checkpoint.torch_save"
    out = built_page(
        tmp_path,
        a=[
            r
            for ranks, nodes, seconds in ((2, 2, 1), (4, 2, 2), (4, 4, 4))
            for r in catalog_repeats(
                3,
                benchmark,
                "save",
                ranks,
                nodes,
                50,
                nbytes=3_000_000,
                duration_ns=seconds * 10**9,
                params={"writer": "all_ranks"},
            )
        ],
    )
    nodes, _ = drawn(out, f"?view=bench&b={benchmark}&place=2r·2n", read_url=False)
    assert [
        [
            (a["data-x"], a["data-median"])
            for n in walk(fig)
            if (a := n["attrs"]).get("data-metric") == "latency_with_max"
            and a.get("data-stat") == "p50"
        ]
        for fig in nodes
        if fig["tag"] == "figure"
        and any(n["tag"] == "h4" and text(n) == "Save latency" for n in walk(fig))
    ] == [
        [("2 ranks · 2 nodes × 1", "20000000"), ("4 ranks · 2 nodes × 2", "40000000")],
        [("2 nodes · 2 ranks", "20000000"), ("4 nodes · 4 ranks", "80000000")],
    ]


@needs_node
def test_first_op_lines_show_paired_repeat_ranges(tmp_path: Path) -> None:
    """At two nodes, the all-op medians are 10, 20, 40, and 60 ms.
    The corresponding first-op medians are 50, 100, 200, and 300 ms.
    At four nodes the samples double. One repeat at eight nodes lacks onset."""
    benchmark = "workflow.tar"
    runs = []
    for nodes, factor in ((2, 1), (4, 2), (8, 4)):
        for i, ms in enumerate((10, 20, 40, 60)):
            duration = ms * factor * 10**6
            record = catalog_repeats(
                1, benchmark, "tar", nodes, nodes, 10, duration_ns=duration * 10
            )[0]
            phase = record.phases[0]
            onset = phase.onset_latency.model_copy(
                update={"p50_ns": None if (nodes, i) == (8, 1) else 5 * duration}
            )
            runs.append(
                record.model_copy(
                    update={
                        "phases": [phase.model_copy(update={"onset_latency": onset})]
                    }
                )
            )
    out = built_page(tmp_path, a=runs)
    fig = stat_figure(out, benchmark, "Tar first op vs all ops")
    assert [text(n) for n in fig if n["attrs"].get("class") == "sub"] == [
        "median of repeats · log"
    ]
    assert [
        (
            a["data-stat"],
            a["data-x"],
            *(int(float(a[f"data-{k}"])) for k in ("median", "min", "max")),
        )
        for n in fig
        if "data-stat" in (a := n["attrs"])
    ] == [
        ("first op p50", "2 nodes · 2 ranks", 100_000_000, 50_000_000, 300_000_000),
        (
            "first op p50",
            "4 nodes · 4 ranks",
            200_000_000,
            100_000_000,
            600_000_000,
        ),
        ("p50", "2 nodes · 2 ranks", 20_000_000, 10_000_000, 60_000_000),
        ("p50", "4 nodes · 4 ranks", 40_000_000, 20_000_000, 120_000_000),
    ]
    assert "first op p50 ◆ · p50 ●, each the median over repeats" in [
        text(n) for n in fig if n["tag"] == "p"
    ]
    assert [text(n) for n in fig if n["attrs"].get("class") == "caption"] == [
        (
            "The first op packs the first archive on each rank. "
            "With client cache as-is, the first pack can fetch tree data that later packs read from cache."
        )
    ]


@needs_node
def test_first_op_log_chart_explains_the_dropped_zero(tmp_path: Path) -> None:
    """The first-op medians at two, four, and eight nodes are 0, 150, and 250 ms."""
    benchmark = "workflow.tar"
    runs = []
    for count, onset_ms in ((2, 0), (4, 150), (8, 250)):
        for r in catalog_repeats(3, benchmark, "tar", count, count, 10):
            (phase,) = r.phases
            onset = phase.onset_latency.model_copy(update={"p50_ns": onset_ms * 10**6})
            runs.append(
                r.model_copy(
                    update={
                        "phases": [phase.model_copy(update={"onset_latency": onset})]
                    }
                )
            )
    out = built_page(tmp_path, a=runs)
    fig = stat_figure(out, benchmark, "Tar first op vs all ops")
    assert [
        (n["attrs"]["data-x"], n["attrs"]["data-median"])
        for n in fig
        if n["attrs"].get("data-stat") == "first op p50"
    ] == [
        ("4 nodes · 4 ranks", "150000000"),
        ("8 nodes · 8 ranks", "250000000"),
    ]
    assert [text(n) for n in fig if n["tag"] == "p" and "zero" in text(n)] == [
        "A zero value has no mark on the log axis."
    ]


@needs_node
def test_first_op_sweep_names_missing_pairs(tmp_path: Path) -> None:
    """Both placements have an all-op p50 of 100 ms and no first-op p50."""
    benchmark = "workflow.tar"
    runs = []
    for count in (2, 4):
        for r in catalog_repeats(3, benchmark, "tar", count, count, 10):
            (phase,) = r.phases
            onset = phase.onset_latency.model_copy(update={"p50_ns": None})
            runs.append(
                r.model_copy(
                    update={
                        "phases": [phase.model_copy(update={"onset_latency": onset})]
                    }
                )
            )
    out = built_page(tmp_path, a=runs)
    nodes, _ = drawn(out, f"?view=bench&b={benchmark}", read_url=False)
    latency = figure_by_title(nodes, "Tar latency")
    assert [
        n["attrs"]["data-median"]
        for n in latency
        if n["attrs"].get("data-stat") == "p50"
    ] == ["100000000", "100000000"]
    assert [
        text(n)
        for n in nodes
        if n["tag"] == "p" and text(n).lower().startswith("first op")
    ] == ["First op comparison omitted. No cell has both medians."]
    assert "Tar first op vs all ops" not in [text(n) for n in nodes if n["tag"] == "h4"]


@needs_node
@pytest.mark.parametrize(
    ("stonewall_ns", "stored_ratio", "expected"),
    [
        pytest.param(1_000_000, None, "straggler_ratio 1 (ops ratio)", id="stonewall"),
        pytest.param(
            None, None, "straggler_ratio 2.04 (duration ratio)", id="no-stonewall"
        ),
        pytest.param(
            3_000_000, 1.0, "straggler_ratio 1 (ops ratio)", id="older-record"
        ),
    ],
)
def test_straggler_ratio_basis_on_the_card(
    tmp_path: Path, stonewall_ns: int | None, stored_ratio: float | None, expected: str
) -> None:
    """Every rank does one op. Rank 0 takes 2.04 ms and the others take 1 ms.
    At a 1 ms stonewall `make_phase` stores the runner's ops ratio of 1.
    With no stonewall the duration ratio is 2.04. At a 3 ms stonewall every
    rank runs out, and an older record still stores the ops ratio of 1.
    """
    runs: list[RunRecord] = []
    for n in (4, 8):
        phase = make_phase(
            [(0, 2_040_000, 0, 1), *([(0, 1_000_000, 0, 1)] * (n - 1))],
            name="mkdir",
            stonewall_ns=stonewall_ns,
        )
        if stored_ratio is not None:
            phase = phase.model_copy(update={"straggler_ratio": stored_ratio})
        params = {} if stonewall_ns is None else {"duration_s": stonewall_ns / 1e9}
        runs.extend(
            make_record(
                phase, scenario="metadata.mkdir", run_id=f"mkdir-{n}-{i}", params=params
            )
            for i in range(3)
        )
    out = built_page(tmp_path, a=runs)
    nodes, _ = drawn(out, "?view=bench&b=metadata.mkdir", read_url=False)
    stragglers = figure_by_title(nodes, "Mkdir stragglers")
    spread = figure_by_title(nodes, "Mkdir rank spread")
    counts = [
        text(n).rsplit(" · ", 1)[-1]
        for n in stragglers
        if n["tag"] == "p" and "straggler_ratio " in text(n)
    ]
    notes = [
        match
        for n in spread
        if n["attrs"].get("class") == "hit"
        for match in re.findall(
            r"repeat \d+ of \d+, rank \d+ on [^,]+, straggler_ratio [^,]+",
            n["attrs"]["aria-label"],
        )
    ]
    assert (counts, notes) == (
        [expected],
        [f"repeat 1 of 3, rank 0 on h0 at 0.49×, {expected}"] * 2,
    )


@needs_node
def test_stragglers_of_the_median_repeat(tmp_path: Path) -> None:
    """The repeats do 500 ops in 800, 200, and 400 ms. The median rate is
    1,250 dirs/s in repeat 3. Its node rates are 500, 250, 500, 400, and
    500 dirs/s. h1 is at 0.5× and h3 at 0.8×, on the line, so one node fails.
    Rank 10 on h1 does 10 ops in 400 ms, giving 25 dirs/s or 0.5× of 50.
    For five nodes the first three profile points select h1 and the next five
    select h3. For 50 ranks the first four select h1 and the next four h3.
    The longest rank takes 400 ms over a 200 ms middle duration, a ratio of 2.
    """
    runs = [
        spread_record(
            "metadata.mkdir",
            "mkdir",
            f"mkdir-{i}",
            [
                (node, quarter_ms * factor * 1_000_000, 0, 10)
                for node, factor in enumerate((4, 8, 4, 5, 4))
                for _ in range(10)
            ],
        ).model_copy(update={"workload": load_scenario("metadata.mkdir").workload})
        for i, quarter_ms in enumerate((100, 25, 50))
    ]
    median = runs[2]
    phase = median.phases[0].model_copy(update={"start_spread_ns": 50_400_000})
    runs[2] = median.model_copy(update={"phases": [phase]})
    assert [
        (n.label, n.vs_median, n.below_ratio) for n in build_summary([runs[2]]).nodes
    ] == [
        ("h0", 1.0, False),
        ("h1", 0.5, True),
        ("h2", 1.0, False),
        ("h3", 0.8, False),
        ("h4", 1.0, False),
    ]
    out = built_page(tmp_path, a=runs)
    fig = straggler_figure(out, "metadata.mkdir")
    assert [text(n) for n in fig if n["tag"] == "h4"] == ["Mkdir stragglers"]
    assert [text(n) for n in fig if n["attrs"].get("class") == "sub"] == [
        "slowest nodes, ranks and ops of the median repeat"
    ]
    assert [text(n).strip() for n in fig if n["tag"] == "h5"] == [
        "a · 50r·5n · repeat 3 of 3"
    ]
    assert [text(n) for n in fig if n["tag"] == "small"] == ["mkdir-2"]
    assert [text(n) for n in fig if n["tag"] == "h6"] == [
        "Nodes",
        "Ranks",
        "Slowest nodes",
        "Slowest ranks",
        "Slowest recorded ops",
    ]
    nodes, ranks, ops = straggler_tables(fig)
    assert nodes[:3] == [
        ["node", "rate per working rank", "× median node"],
        ["h1", "25 dirs/s", "0.5×"],
        ["h3", "40 dirs/s", "0.8×"],
    ]
    assert ranks[:2] == [
        ["rank", "node", "rate", "× median rank", "dirs", "time"],
        ["10", "h1", "25 dirs/s", "0.5×", "10", "400 ms"],
    ]
    assert ops == [["rank", "node", "latency", "errno"]]
    assert (
        "5 nodes · 50 ranks · 1 node under 0.8× the median node · "
        "ranks started within 50.4 ms · straggler_ratio 2 (duration ratio)"
    ) in [text(n) for n in fig if n["tag"] == "p"]
    assert [
        n["attrs"]["aria-label"] for n in fig if n["attrs"].get("role") == "img"
    ] == [
        "node rate ÷ median node by nodes, slowest to fastest",
        "rank rate ÷ median rank by ranks, slowest to fastest",
    ]
    assert [lines_of(n) for n in fig if n["attrs"].get("class") == "ink3 end"] == [
        "median node",
        "slow-node test",
        "median rank",
    ]
    assert [text(n) for n in fig if n["tag"] == "text" and text(n).endswith("%")] == [
        "0%",
        "50%",
        "100%",
        "0%",
        "50%",
        "100%",
    ]
    assert [
        (n["attrs"]["class"], len(n["attrs"]["points"].split()))
        for n in fig
        if n["tag"] == "polyline"
    ] == [("line l1", 21), ("line l1", 21)]
    assert not any(n["tag"] == "details" or "data-pin" in n["attrs"] for n in fig)
    (bench,) = graphs_view(out)["benchmarks"]
    (drawn_chart,) = [
        d for d in bench["parts"][0]["support"] if d["spec"]["type"] == "stragglers"
    ]
    (row,) = drawn_chart["spec"]["rows"]
    assert row["run_id"] == "mkdir-2"
    assert row["view"]["node_profile"] == pytest.approx(
        [0.5] * 3 + [0.8] * 5 + [1] * 13
    )
    assert row["view"]["rank_profile"] == pytest.approx(
        [0.5] * 4 + [0.8] * 4 + [1] * 13
    )
    assert drawn_chart["table"] == []


def _worst_op_records(
    benchmark: str,
    phase_name: str,
    slow_ops: list[list[tuple[int, str | None]]],
    *,
    job_pages: bool = True,
) -> list[RunRecord]:
    workload = load_scenario(benchmark).workload
    runs = []
    for i, (ms, slow) in enumerate(zip((800, 200, 400), slow_ops, strict=True)):
        phase = make_phase(
            [(r // 2, ms * 1_000_000, 0, 125) for r in range(4)], name=phase_name
        )
        ops = [
            SlowOpRecord(
                rank=0,
                op_index=k,
                latency_ns=latency * 1_000_000,
                started_at=phase.started_at,
                path=None,
                errno=err,
            )
            for k, (latency, err) in enumerate(slow)
        ]
        run_id = (
            make_run_id(benchmark, "worst-op", i) if job_pages else f"{phase_name}-{i}"
        )
        runs.append(
            make_record(
                phase.model_copy(update={"slow_ops": ops}),
                scenario=benchmark,
                run_id=run_id,
            ).model_copy(update={"workload": workload})
        )
    return runs


def mkdir_worst_op_records(
    slow_ms: tuple[int, int, int | None] = (2, 4, 1), *, job_pages: bool = True
) -> list[RunRecord]:
    """Make three 500-op mkdir repeats whose median rate comes from repeat 3."""
    return _worst_op_records(
        "metadata.mkdir",
        "mkdir",
        [[] if ms is None else [(ms, None)] for ms in slow_ms],
        job_pages=job_pages,
    )


def _only_straggler_row(view: dict[str, Any]) -> dict[str, Any]:
    (bench,) = view["benchmarks"]
    (chart,) = [
        d["spec"]
        for d in bench["parts"][0]["support"]
        if d["spec"]["type"] == "stragglers"
    ]
    (row,) = chart["rows"]
    return dict(row)


@needs_node
@pytest.mark.parametrize(
    ("slow_ms", "worst_repeat", "notes", "job_pages"),
    [
        ((2, 4, 1), 2, ["worst observed across repeats: 4 ms in repeat 2"], True),
        ((4, 4, 1), 1, ["worst observed across repeats: 4 ms in repeat 1"], True),
        ((1, 2, 4), None, [], True),
        ((1, 1, 1), None, [], True),
        ((2, 4, None), 2, ["worst observed across repeats: 4 ms in repeat 2"], True),
        ((2, 4, 1), 2, ["worst observed across repeats: 4 ms in repeat 2"], False),
    ],
    ids=["other", "tie", "median", "equal", "empty-median", "no-job-page"],
)
def test_stragglers_name_the_worst_op_of_another_repeat(
    tmp_path: Path,
    slow_ms: tuple[int, int, int | None],
    worst_repeat: int | None,
    notes: list[str],
    job_pages: bool,
) -> None:
    runs = mkdir_worst_op_records(slow_ms, job_pages=job_pages)
    out = built_page(tmp_path, a=runs)
    fig = straggler_figure(out, "metadata.mkdir")
    assert [text(n).strip() for n in fig if n["tag"] == "h5"] == [
        "a · 4r·2n · repeat 3 of 3"
    ]
    panel = straggler_panel(fig, "Slowest recorded ops")
    assert [text(n) for n in panel if n["tag"] == "p"] == notes
    if slow_ms[2] is None:
        assert [n["tag"] for n in panel] == ["h6", "p"]
    links = [n["attrs"]["href"] for p in panel for n in walk(p) if n["tag"] == "a"]

    view = graphs_view(out)
    row = _only_straggler_row(view)
    if worst_repeat is None:
        assert links == []
        assert row["worst"] is None
        assert view["worst_links"] == {}
    else:
        run_id = runs[worst_repeat - 1].run_id if job_pages else "mkdir-1"
        href = f"job.html?rid={run_id}&ph=0" if job_pages else ""
        assert links == ([href] if href else [])
        assert row["worst"] == [4_000_000, worst_repeat, run_id]
        assert view["worst_links"] == {row["pin"]: href}


@needs_node
@pytest.mark.parametrize(
    ("slower", "notes"),
    [
        (False, []),
        (
            True,
            [
                "1 lost race left out, since a lost rename is not an op.",
                "worst observed across repeats: 4 ms in repeat 2",
            ],
        ),
    ],
    ids=["lost-race", "kept-op"],
)
def test_claim_lost_races_do_not_set_the_worst_op(
    tmp_path: Path, slower: bool, notes: list[str]
) -> None:
    """The 400 ms third repeat supplies the median p99 of the three repeats."""
    benchmark = "coord.claim"
    picked: list[tuple[int, str | None]] = (
        [(2, None), (4, "ENOENT")] if slower else [(2, None)]
    )
    runs = _worst_op_records(
        benchmark,
        "claim",
        [[(1, None)], [(4 if slower else 1, None), (4, "ENOENT")], picked],
    )
    out = built_page(tmp_path, a=runs)
    fig = straggler_figure(out, benchmark)
    assert [text(n).strip() for n in fig if n["tag"] == "h5"] == [
        "a · 4r·2n · repeat 3 of 3"
    ]
    panel = straggler_panel(fig, "Slowest recorded ops")
    assert [text(n) for n in panel if n["tag"] == "p"] == notes
    row = _only_straggler_row(graphs_view(out))
    assert row["worst"] == ([4_000_000, 2, runs[1].run_id] if slower else None)


@pytest.fixture(scope="module")
def straggler_placements(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("straggler-placements")
    runs: dict[str, list[RunRecord]] = {"b": [], "a": []}
    for system, cells in (
        ("b", [(2, False), (2, True), (3, False)]),
        ("a", [(3, False)]),
    ):
        for nodes, sync in cells:
            mode = "sync" if sync else "plain"
            key = f"{system}-{nodes}-{mode}"
            record = make_record(
                make_phase(
                    [(node, 1_000_000, 0, 1) for node in range(nodes)], name="create"
                ),
                scenario="metadata.create",
                run_id=make_run_id("metadata.create", key),
                params={"fsync_dir": sync},
            )
            hosts = [f"{key}-{node}" for node in range(nodes)]
            runs[system].append(
                record.model_copy(
                    update={
                        "ranks": record.ranks.model_copy(update={"node_hosts": hosts})
                    }
                )
            )
    runs["a"].extend(records("metadata.mkdir", "mkdir", (1, 1, 1)))
    return built_page(root, **runs)


@needs_node
@pytest.mark.parametrize(
    ("place", "held", "hosts", "fallback"),
    [
        ("2r·2n", "false", ["b-2-plain-0"], ""),
        ("2r·2n", "true", ["b-2-sync-0"], ""),
        ("3r·3n", "false", ["b-3-plain-0", "a-3-plain-0"], ""),
        (
            "10r·1n",
            "false",
            ["b-3-plain-0", "a-3-plain-0"],
            "At 3r·3n: no row at 10r·1n",
        ),
    ],
    ids=["false", "true", "other-placement", "fallback"],
)
def test_stragglers_follow_placement_and_held_values(
    straggler_placements: Path, place: str, held: str, hosts: list[str], fallback: str
) -> None:
    """At 2r·2n only b has a cell, with fsync_dir false and true. Their first
    nodes are b-2-plain-0 and b-2-sync-0. At 3r·3n b and a have one cell each,
    so 10r·1n falls back there. Their first nodes are b-3-plain-0 and a-3-plain-0
    in page order. Every tied node takes 1 ms for one op, so node 0 goes first.
    """
    picks = {"place": place, "pin:metadata.create:create:fsync_dir": held}
    fig = straggler_figure(straggler_placements, "metadata.create", **picks)
    assert [table[1][0] for table in straggler_tables(fig)[::3]] == hosts
    assert [text(n) for n in fig if n["tag"] == "p" and text(n).startswith("At ")] == (
        [fallback] if fallback else []
    )
    (bench,) = [
        b
        for b in graphs_view(straggler_placements)["benchmarks"]
        if b["name"] == "metadata.create"
    ]
    assert {h["param"]: h["values"] for h in bench["parts"][0]["held"]}[
        "fsync_dir"
    ] == ["false", "true"]


@needs_node
def test_straggler_profiles_show_every_placement(tmp_path: Path) -> None:
    """Two ranks per node, with node 0, 1, or 2 slow at 2, 3, or 4 nodes.
    Their profiles stay on the same axes when the picked placement changes.
    """
    runs = [
        spread_record(
            "metadata.mkdir",
            "mkdir",
            f"mkdir-{nodes}",
            [
                (node, 1_000_000 * (2 ** (nodes - 1) if node == nodes - 2 else 1), 0, 1)
                for node in range(nodes)
                for _ in range(2)
            ],
        )
        for nodes in (2, 3, 4)
    ]
    out = built_page(tmp_path, a=runs)
    profiles = []
    for events, place, slowest in (
        ((), "4r·2n", ["h0", "500 MD ops/s", "0.667×"]),
        (("press=Placement:8r·4n",), "8r·4n", ["h2", "125 MD ops/s", "0.125×"]),
    ):
        fig = straggler_figure(out, "metadata.mkdir", *events, place="4r·2n")
        assert straggler_tables(fig)[0][1] == slowest
        assert [text(n) for n in fig if n["tag"] == "p" and "in color" in text(n)] == [
            (
                f"{place} in color, each other placement gray. "
                "Each line is the repeat that supplied its cell's median rate."
            )
        ]
        plots = [n for n in fig if n["attrs"].get("class") == "stragglers-plot"]
        both = []
        for plot, refs in zip(
            plots, ({"median node", "slow-node test"}, {"median rank"}), strict=True
        ):
            labels = [
                lines_of(n)
                for n in walk(plot)
                if n["tag"] == "text" and n["attrs"]["class"].endswith(" end")
            ]
            assert sorted(labels) == sorted(refs | {"4r·2n", "6r·3n", "8r·4n"})
            lines = [n["attrs"] for n in walk(plot) if n["tag"] == "polyline"]
            assert [line["class"] for line in lines] == [
                "line lmuted",
                "line lmuted",
                "line l1",
            ]
            assert [len(line["points"].split()) for line in lines] == [21, 21, 21]
            both.append([line["points"] for line in lines])
        profiles.append(both)
    for first, last in zip(*profiles, strict=True):
        assert len(set(first)) == 3
        assert set(first) == set(last)
        assert first[-1] != last[-1]


@needs_node
def test_stragglers_with_one_placement_draw_unlabeled_profiles(tmp_path: Path) -> None:
    out = built_page(tmp_path, a=records("metadata.mkdir", "mkdir", (2, 10, 1)))
    fig = straggler_figure(out, "metadata.mkdir")
    assert not any(
        "in color, each other placement gray" in text(n) for n in fig if n["tag"] == "p"
    )
    assert [n["attrs"]["class"] for n in fig if n["tag"] == "polyline"] == [
        "line l1"
    ] * 2
    assert [
        lines_of(n)
        for n in fig
        if n["tag"] == "text" and n["attrs"]["class"].endswith(" end")
    ] == ["median node", "slow-node test", "median rank"]


@needs_node
def test_straggler_plots_link_to_job_views(straggler_placements: Path) -> None:
    """The 2r·2n block links to its own repeat even when two runs hold create."""
    fig = straggler_figure(
        straggler_placements,
        "metadata.create",
        place="2r·2n",
        **{"pin:metadata.create:create:fsync_dir": "false"},
    )
    view = graphs_view(straggler_placements)
    (create,) = [b for b in view["benchmarks"] if b["name"] == "metadata.create"]
    (chart,) = [
        d["spec"]
        for d in create["parts"][0]["support"]
        if d["spec"]["type"] == "stragglers"
    ]
    run_id = make_run_id("metadata.create", "b-2-plain")
    (row,) = [r for r in chart["rows"] if r["run_id"] == run_id]
    nodes_href = f"job.html?rid={run_id}&ph=0#nodes-view"
    ranks_href = f"job.html?rid={run_id}&ph=0#ranks-view"
    assert view["pins"][row["pin"]]["facts"] == nodes_href
    (plots,) = [n for n in fig if n["attrs"].get("class") == "stragglers-plots"]
    assert [
        [(text(n), n["attrs"]["href"]) for n in walk(panel) if n["tag"] == "a"]
        for panel in plots["children"]
    ] == [
        [("this repeat's nodes on the job page", nodes_href)],
        [("this repeat's ranks on the job page", ranks_href)],
    ]
    assert not any(
        n["tag"] == "a" and text(n).startswith("full data on the") for n in fig
    )


@needs_node
def test_straggler_links_at_capped_placement(tmp_path: Path) -> None:
    """A 1,056-rank repeat on 33 nodes exceeds both job page view limits."""
    phase = make_phase(
        [(rank // 32, 1_000_000, 0, 1) for rank in range(1056)], name="create"
    )
    phase = phase.model_copy(
        update={
            "node_counters": [
                NodeCounters(node=node, cpu_busy_pct=10, net=None, mem_used_bytes=None)
                for node in range(33)
            ]
        }
    )
    record = make_record(
        phase,
        scenario="metadata.create",
        run_id=make_run_id("metadata.create", "create-1056r"),
    )
    detail = first_detail(explore(record))
    assert detail.cut is not None
    assert detail.cut.nodes and detail.cut.nodes.startswith("Left out: 1 of 33 nodes.")
    assert detail.cut.ranks and detail.cut.ranks.startswith(
        "1,024 of 1,056 ranks shown, 32 left out:"
    )

    fig = straggler_figure(built_page(tmp_path, a=[record]), "metadata.create")
    labels = [text(n) for n in fig if n["tag"] == "a"]
    assert labels == [
        "this repeat's nodes on the job page",
        "this repeat's ranks on the job page",
    ]
    assert not any(
        re.search(r"\b(?:every|all)\b", label, re.IGNORECASE) for label in labels
    )


@needs_node
def test_stragglers_break_repeat_ties_by_record(tmp_path: Path) -> None:
    """Two equal-rate repeats both have repeat number 0. The larger record ID
    comes first in the summary, so stable sorting by repeat number alone picks it.
    """
    runs = records("metadata.mkdir", "mkdir", (2, 10, 2))
    summary = build_summary(runs)
    summary = summary.model_copy(
        update={
            "phases": [
                p.model_copy(update={"repeat": 0}) for p in reversed(summary.phases)
            ]
        }
    )
    smaller = make_run_id("metadata.mkdir", "a-mkdir-2")
    larger = make_run_id("metadata.mkdir", "a-mkdir-2", 1)
    assert smaller < larger
    assert [(p.run_id, p.repeat, p.ops_per_s) for p in summary.phases] == [
        (larger, 0, 1000),
        (smaller, 0, 1000),
    ]
    explorer = build_explorer(summary, {f"{r.run_id}.json": r for r in runs})
    (cell,) = explorer[0].cells
    assert cell.repeats[value_repeat(cell)].summary.run_id == smaller
    (tmp_path / "explorer").mkdir()
    (tmp_path / "explorer" / "graphs.html").write_text(
        render_graphs(explorer, summary, "Mkdir")
    )
    (bench,) = graphs_view(tmp_path)["benchmarks"]
    (chart,) = [
        d["spec"]
        for d in bench["parts"][0]["support"]
        if d["spec"]["type"] == "stragglers"
    ]
    assert [(r["run_id"], r["repeat"]) for r in chart["rows"]] == [(smaller, 1)]
    fig = straggler_figure(tmp_path, "metadata.mkdir")
    assert [text(n) for n in fig if n["attrs"].get("class") == "stragglers-record"] == [
        smaller
    ]
    nodes_href = f"job.html?rid={smaller}&ph=0#nodes-view"
    assert [n["attrs"]["href"] for n in fig if n["tag"] == "a"] == [
        nodes_href,
        f"job.html?rid={smaller}&ph=0#ranks-view",
    ]
    nodes, _ = drawn(tmp_path, "?view=bench&b=metadata.mkdir", read_url=False)
    assert [
        n["attrs"]["href"]
        for n in nodes
        if n["tag"] == "a" and text(n) == "client and node facts"
    ] == [nodes_href]


@needs_node
def test_stat_marks_link_to_ranks_but_rate_marks_do_not(tmp_path: Path) -> None:
    """At three mkdir placements, each of the six statistic lines has three
    marks. The three marks of the rate chart keep their existing pin controls.
    """
    out = built_page(
        tmp_path,
        a=records("metadata.mkdir", "mkdir", (2, 10, 3), (3, 10, 3), (4, 10, 3)),
    )
    pins = graphs_view(out)["pins"]
    titles = ("Mkdir latency", "Mkdir rank spread")
    for title in titles:
        fig = stat_figure(out, "metadata.mkdir", title)
        marks = [n for n in fig if "data-stat" in n["attrs"]]
        assert len(marks) == 9
        links = [n for n in fig if n["tag"] == "a"]
        assert [m for a in links for m in a["children"]] == marks
        for link, mark in zip(links, marks, strict=True):
            pin = f"{mark['attrs']['data-cell']}:mkdir"
            assert link["attrs"]["data-pin"] == pin
            assert link["attrs"]["href"] == pins[pin]["facts"].replace(
                "#nodes-view", "#ranks-view"
            )
            assert link["attrs"]["tabindex"] == "0"
            assert "tabindex" not in mark["attrs"]
        assert [
            text(n)
            for n in fig
            if n["tag"] == "p" and text(n).startswith("Click a mark")
        ] == ["Click a mark to open its repeat's ranks on the job page."]
    fig = stat_figure(out, "metadata.mkdir", "Mkdir op rate")
    assert len([n for n in fig if "data-median" in n["attrs"]]) == 3
    assert not any(n["tag"] == "a" for n in fig)


@needs_node
def test_stragglers_renderer_accepts_one_unlabeled_repeat(tmp_path: Path) -> None:
    out = built_page(tmp_path, a=records("metadata.mkdir", "mkdir", (2, 10, 1)))
    (bench,) = graphs_view(out)["benchmarks"]
    (chart,) = [
        d["spec"]
        for d in bench["parts"][0]["support"]
        if d["spec"]["type"] == "stragglers"
    ]
    (row,) = chart["rows"]
    fig = list(
        walk(
            charts(
                f"charts.stragglers({json.dumps(row['view'])}, {{slot: 1, width: 800}})"
            )
        )
    )
    assert [n["attrs"]["class"] for n in fig if n["tag"] == "polyline"] == [
        "line l1",
        "line l1",
    ]
    assert [
        lines_of(n)
        for n in fig
        if n["tag"] == "text" and n["attrs"]["class"].endswith(" end")
    ] == [
        "median node",
        "slow-node test",
        "median rank",
    ]


def test_stragglers_reduction_is_bounded() -> None:
    """Four ranks on each of 600 nodes perform one op each. Durations go
    from 1,000 to 1,599 µs, so h599 and rank 2396 are first. The median node
    rate is the mean of 1,000,000 / 1,299 and 1,000,000 / 1,300 dirs/s.
    The lower median rank takes 1,300 µs, so rank 2396 is at 1,300 / 1,599.
    Each profile has 21 points. Each of the three lists has 5 rows and the
    compact JSON takes fewer than 2,000 bytes.
    """
    phase = make_phase(
        [(r // 4, (1000 + r // 4) * 1000, 0, 1) for r in range(2400)], name="mkdir"
    )
    phase = phase.model_copy(
        update={
            "slow_ops": [
                SlowOpRecord(
                    rank=r,
                    op_index=0,
                    latency_ns=(1000 + r // 4) * 1000,
                    started_at=phase.started_at,
                    path=None,
                    errno=None,
                )
                for r in range(2392, 2400)
            ]
        }
    )
    summary = build_summary(
        [make_record(phase, scenario="metadata.mkdir", facts=False)]
    )
    (row,) = summary.phases
    view = reduce_stragglers(
        row, summary.ranks, summary.nodes, summary.slow_ops, "dirs/s"
    )
    assert (view.nodes, view.ranks, view.idle_ranks) == (600, 2400, 0)
    assert len(view.node_profile) == len(view.rank_profile) == 21
    assert view.slowest_ops is not None
    assert (
        len(view.slowest_nodes) == len(view.slowest_ranks) == len(view.slowest_ops) == 5
    )
    assert view.slowest_nodes[0].label == "h599"
    assert view.slowest_ranks[0].rank == view.slowest_ops[0].rank == 2396
    assert view.node_profile[0] == pytest.approx(2 / 1599 / (1 / 1299 + 1 / 1300))
    assert view.rank_profile[0] == pytest.approx(1300 / 1599)
    assert len(view.model_dump_json().encode()) < 2000


@needs_node
@pytest.mark.parametrize("idle_node", [0, 1], ids=["same-node", "idle-node"])
def test_stragglers_at_one_write_placement(tmp_path: Path, idle_node: int) -> None:
    """One rank on one node writes 64 MiB in one second, or 67.1 MB/s.
    Rank 1 does no op. The stonewall is at 1 s and 0 ranks run out of work.
    Both profiles are empty at both placements. Only h0 supplies a node rate.
    """
    phase = make_phase(
        [(0, 1_000_000_000, 64 * 2**20, 1), (idle_node, 1_000_000_000, 0, 0)],
        name="write-67108864",
        stonewall_ns=1_000_000_000,
    )
    record = make_record(phase, params={"file_size": [64 * 2**20]})
    fig = straggler_figure(built_page(tmp_path, a=[record]), "data.write")
    assert [text(n).strip() for n in fig if n["tag"] == "h5"] == [
        f"a · 2r·{idle_node + 1}n · repeat 1 of 1"
    ]
    plots = [n for n in fig if n["tag"] == "svg" and n["attrs"].get("role") == "img"]
    paragraphs = [text(n) for n in fig if n["tag"] == "p"]
    assert "Fewer than 2 working ranks." in paragraphs
    assert any(
        "1 rank did no op" in p and "0 ranks ran out of work before the stonewall" in p
        for p in paragraphs
    )
    nodes, ranks, _, _ = straggler_tables(fig)
    assert plots == []
    assert nodes[1:] == [["h0", "67.1 MB/s", "1×"]]
    if idle_node:
        assert "Fewer than 2 nodes with working ranks." in paragraphs
        assert (
            "2 nodes · 2 ranks · 0 nodes under 0.8× the median node · 1 rank did no op "
            "· 1 node did no op · ranks started within 0 ns · 0 ranks ran out of "
            "work before the stonewall · straggler_ratio 1 (ops ratio)"
        ) in paragraphs
    else:
        assert "One node." in paragraphs
    assert nodes[0] == ["node", "rate per working rank", "× median node"]
    assert ranks[1:] == [["0", "h0", "67.1 MB/s", "1×", "1", "1 s"]]


@needs_node
def test_straggler_node_rates_use_ops_on_a_create_card(tmp_path: Path) -> None:
    phase = make_phase(
        [(0, 10**9, 409600, 100), (0, 500_000_000, 409600, 100)]
        + [(1, 10**9, 819200, 200)] * 2,
        name="create",
    )
    record = make_record(
        phase, scenario="metadata.create", params={"file_size": 4096}
    ).model_copy(update={"workload": load_scenario("metadata.create").workload})
    out = built_page(tmp_path, a=[record])
    fig = straggler_figure(out, "metadata.create")
    assert straggler_tables(fig)[0][1:] == [
        ["h0", "100 creates/s", "0.667×"],
        ["h1", "200 creates/s", "1.33×"],
    ]


@needs_node
def test_a_node_with_fewer_working_ranks_at_the_same_rate_is_not_slow(
    tmp_path: Path,
) -> None:
    record = spread_record(
        "metadata.mkdir",
        "mkdir",
        "mkdir-0",
        [(0, 10**9, 0, 100)] * 2 + [(1, 10**9, 0, 100), (1, 2 * 10**9, 0, 0)],
    )
    out = built_page(tmp_path, a=[record])
    fig = straggler_figure(out, "metadata.mkdir")
    assert straggler_tables(fig)[0][1:] == [
        ["h0", "100 MD ops/s", "1×"],
        ["h1", "100 MD ops/s", "1×"],
    ]
    assert any(
        text(n).startswith("2 nodes · 4 ranks · 0 nodes under 0.8× the median node")
        for n in fig
        if n["tag"] == "p"
    )
    (bench,) = graphs_view(out)["benchmarks"]
    (view,) = [
        d["spec"]["rows"][0]["view"]
        for d in bench["parts"][0]["support"]
        if d["spec"]["type"] == "stragglers"
    ]
    assert view["node_profile"] == [1.0] * 21


@needs_node
def test_stragglers_counts_name_a_node_that_did_no_op(tmp_path: Path) -> None:
    """All six ranks take 1 s. The two on h0 do 100 ops each and the two on
    h1 do 60 ops each, giving 200/2 = 100 and 120/2 = 60 ops/s per working
    rank. The two on h2 do no op, so the median uses only h0 and h1 and is
    (100 + 60)/2 = 80 ops/s. Their ratios are 1.25 and 0.75, so only h1 is
    below 0.8. The working ranks have equal durations, giving a ratio of 1.
    """
    record = spread_record(
        "metadata.mkdir",
        "mkdir",
        "mkdir-0",
        [(0, 10**9, 0, 100)] * 2 + [(1, 10**9, 0, 60)] * 2 + [(2, 10**9, 0, 0)] * 2,
    )
    fig = straggler_figure(built_page(tmp_path, a=[record]), "metadata.mkdir")
    assert [
        text(n) for n in fig if n["tag"] == "p" and text(n).startswith("3 nodes ·")
    ] == [
        (
            "3 nodes · 6 ranks · 1 node under 0.8× the median node · "
            "2 ranks did no op · 1 node did no op · ranks started within 0 ns · "
            "straggler_ratio 1 (duration ratio)"
        )
    ]
    assert straggler_tables(fig)[0][1:] == [
        ["h1", "60 MD ops/s", "0.75×"],
        ["h0", "100 MD ops/s", "1.25×"],
    ]


@needs_node
def test_stragglers_show_the_slowest_recorded_ops(tmp_path: Path) -> None:
    """The four repeats take 20, 40, 40, and 80 ms per rank. Repeats 2 and 3
    tie at the median rate, so repeat 2 supplies the ops. Its 8, 7, 7, 5,
    and 4 ms ops lead in that order. The 7 ms tie puts rank 0 first on h0,
    then rank 3 on h1. The sixth op takes 3 ms and is left out.
    """
    runs = []
    for i, ms in enumerate((20, 40, 40, 80)):
        phase = make_phase(
            [(r // 2, ms * 1_000_000, 0, 10) for r in range(4)], name="mkdir"
        )
        slow = [
            (1, 3, None),
            (3, 7, None),
            (2, 5, None),
            (1, 8, "EIO"),
            (0, 7, None),
            (2, 4, "ESTALE"),
        ]
        phase = phase.model_copy(
            update={
                "slow_ops": [
                    SlowOpRecord(
                        rank=rank,
                        op_index=k,
                        latency_ns=latency * 1_000_000,
                        started_at=phase.started_at,
                        path=None,
                        errno=errno,
                    )
                    for k, (rank, latency, errno) in enumerate(slow if i == 1 else [])
                ]
            }
        )
        runs.append(make_record(phase, scenario="metadata.mkdir", run_id=f"op-{i}"))
    fig = straggler_figure(built_page(tmp_path, a=runs), "metadata.mkdir")
    assert [text(n).strip() for n in fig if n["tag"] == "h5"] == [
        "a · 4r·2n · repeat 2 of 4"
    ]
    assert straggler_tables(fig)[2] == [
        ["rank", "node", "latency", "errno"],
        ["1", "h0", "8 ms", "EIO"],
        ["0", "h0", "7 ms", ""],
        ["3", "h1", "7 ms", ""],
        ["2", "h1", "5 ms", ""],
        ["2", "h1", "4 ms", "ESTALE"],
    ]


@needs_node
def test_fio_stragglers_say_fio_kept_no_slow_ops(tmp_path: Path) -> None:
    """Fio timed the mixed read and write phase, whose slow_ops is null."""
    record = RunRecord.model_validate(fio_top_bin_doc(top_bin=False))
    fig = straggler_figure(built_page(tmp_path, a=[record]), "fio.job")
    panel = straggler_panel(fig, "Slowest recorded ops")
    assert [(n["tag"], text(n)) for n in panel] == [
        ("h6", "Slowest recorded ops"),
        ("p", "fio timed this phase, so its record holds no slow ops."),
    ]
    assert len(straggler_tables(fig)) == 2
    for heading in ("Slowest nodes", "Slowest ranks"):
        assert len(straggler_tables(straggler_panel(fig, heading))) == 1


@needs_node
def test_mkdir_stragglers_show_an_empty_slow_ops_table(tmp_path: Path) -> None:
    """Two mkdir ranks on one node each make 100 ops and keep no slow ops."""
    record = spread_record(
        "metadata.mkdir",
        "mkdir",
        make_run_id("metadata.mkdir", "no-slow-ops"),
        [(0, 10**9, 0, 100)] * 2,
    ).model_copy(update={"workload": load_scenario("metadata.mkdir").workload})
    fig = straggler_figure(built_page(tmp_path, a=[record]), "metadata.mkdir")
    assert straggler_tables(straggler_panel(fig, "Slowest recorded ops")) == [
        [["rank", "node", "latency", "errno"]]
    ]
    assert not any("fio timed" in text(n) for n in fig)


@needs_node
@pytest.mark.parametrize(
    ("case", "tags", "tables", "notes"),
    [
        (
            "claim",
            ["h6", "table", "p"],
            [
                [
                    ["rank", "node", "latency", "errno"],
                    ["0", "h0", "1 s", ""],
                    ["2", "h1", "500 ms", ""],
                    ["1", "h0", "400 ms", ""],
                    ["0", "h0", "300 ms", ""],
                    ["1", "h0", "200 ms", ""],
                ]
            ],
            ["3 lost races left out, since a lost rename is not an op."],
        ),
        (
            "stat",
            ["h6", "table"],
            [
                [
                    ["rank", "node", "latency", "errno"],
                    ["0", "h0", "9 ms", "ENOENT"],
                    ["1", "h0", "5 ms", ""],
                ]
            ],
            [],
        ),
        (
            "claim-all-lost",
            ["h6", "p"],
            [],
            ["2 lost races left out, since a lost rename is not an op."],
        ),
    ],
    ids=["claim", "stat", "claim-all-lost"],
)
def test_claim_stragglers_leave_out_lost_races(
    tmp_path: Path,
    case: str,
    tags: list[str],
    tables: list[list[list[str]]],
    notes: list[str],
) -> None:
    """One claim keeps three losses and six wins, and the other keeps two losses.
    The stat record keeps one ENOENT and one success."""
    records = (
        [all_lost_claim()]
        if case == "claim-all-lost"
        else list(claim_and_stat_slow_ops())
    )
    benchmark = "metadata.stat" if case == "stat" else "coord.claim"
    out = built_page(tmp_path, a=records)
    fig = straggler_figure(out, benchmark)
    panel = straggler_panel(fig, "Slowest recorded ops")
    assert [n["tag"] for n in panel] == tags
    assert straggler_tables(panel) == tables
    assert [text(n) for n in panel if n["tag"] == "p"] == notes
