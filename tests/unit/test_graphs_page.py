# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The graphs page that `prism report --out` writes as `explorer/graphs.html`, under
node: the facet columns, ticks, marks, and readouts its script draws from the chart
specs, the view it keeps in the URL, the x labels a narrow chart thins, and the
entry page and top bars that open it first."""

import json
import math
import re
from collections.abc import Iterable, Iterator, Sequence
from datetime import timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pytest
from support import fake_dom
from support.catalog_fixtures import (
    MIB,
    SECOND,
    board,
    check,
    checkpoint,
    controls,
    coord,
    data,
    fio,
    graphs_report,
    list_cells,
    metadata,
    metadata_more,
    mixed_fio,
    paced_list,
    rec,
    repeats,
    replicate,
    report,
    swarm,
    visibility,
    workflow,
)
from support.node import find_node, needs_node
from support.records import (
    T0,
    fio_open_cdf_repeats,
    fio_top_bin_doc,
    make_phase,
    make_record,
)
from test_agent_cost import Runs
from test_overview import label_marks
from test_run_page import (
    _HALF_S,
    _S,
    CAPACITY_LINES,
    FIO,
    fio_cdf_path,
    stonewalled,
    worked,
)
from test_summary import target_list

from prism_bench.cli import main
from prism_bench.dashboard import graphs_page, overview
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.graphs_page import render_graphs
from prism_bench.dashboard.run_page import run_view
from prism_bench.errors import ErrorKind
from prism_bench.record import ClientCounters, ErrorInfo, NodeMount, RunRecord
from prism_bench.stats import FIO_TOP_BIN_EDGE_NS
from prism_bench.summary import build_summary

CHART_JS = Path(__file__).resolve().parents[2] / "src/prism_bench/dashboard/chart.js"


def create(hour: int, ranks: int, rate: int, fsync_dir: bool) -> RunRecord:
    """A metadata.create record of `ranks` ranks on 2 nodes at `rate` creates/s."""
    start = T0 + timedelta(hours=hour)
    per = ranks // 2
    return make_record(
        make_phase(
            [(i // per, 10**9, 0, rate // ranks) for i in range(ranks)],
            name="create",
            started_at=start,
        ),
        scenario="metadata.create",
        params={"fsync_dir": fsync_dir},
        run_id=f"m{hour}",
        started_at=start,
    )


@pytest.fixture(scope="module")
def two_runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return two_create_runs(tmp_path_factory.mktemp("graphs"), 1)


@pytest.fixture(scope="module")
def two_solid_runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return two_create_runs(tmp_path_factory.mktemp("solid-graphs"), 3)


def two_create_runs(root: Path, repeat_count: int) -> Path:
    """Runs a and b of metadata.create at 2 and 8 ranks on 2 nodes, with and
    without `fsync_dir`, b at half a's rate."""
    argv = ["report"]
    for name, scale in (("a", 2), ("b", 1)):
        (root / name).mkdir()
        hours = iter(range(10 * scale * repeat_count, (10 * scale + 4) * repeat_count))
        for f in (False, True):
            for ranks, rate in ((2, 10_000), (8, 27_000)):
                for _ in range(repeat_count):
                    r = create(next(hours), ranks, rate * scale // 2, f)
                    (root / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={root / name}"]
    assert main([*argv, "--out", str(root / "out"), "--json"]) == 0
    return root / "out"


def dom(page: str, search: str, element: str, *events: str) -> Any:
    return fake_dom.dom(page, element, search, *events)


def walk(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict) and "tag" in node:
        yield node
        for kid in node["children"]:
            yield from walk(kid)


def text(node: Any) -> str:
    if "tag" not in node:
        return str(node["text"])
    return str(node["text"]) + "".join(text(k) for k in node["children"])


def lines_of(node: dict[str, Any]) -> str:
    """A text node's own text and its tspan lines, joined by spaces."""
    return " ".join([node["text"], *(text(k) for k in node["children"])])


def drawn(
    out: Path, search: str, *events: str, read_url: bool = True
) -> tuple[list[dict[str, Any]], str]:
    page = (out / "explorer" / "graphs.html").read_text()
    nodes = list(walk(dom(page, search, "families", *events)))
    return nodes, dom(page, search, ":url") if read_url else ""


@needs_node
def test_held_chip_keeps_the_whole_spec_name(tmp_path: Path) -> None:
    """When a conda spec's path ends in `experiment · duration_s 42`, the
    scoreboard chip shows the full name. The `/normal` spec reads `spec normal`."""
    out = graphs_report(
        tmp_path,
        a=[
            rec(
                "workflow.conda",
                "install",
                1,
                1,
                100,
                params={"source_pkgs": "/cache", "spec": spec, "pkgs_dir": "target"},
            )
            for spec in ("/normal", "/experiment · duration_s 42")
        ],
    )
    page = (out / "explorer" / "graphs.html").read_text()
    for spec, expected in (
        ("/normal", "spec normal"),
        ("/experiment · duration_s 42", "spec experiment · duration_s 42"),
    ):
        search = urlencode(
            {"view": "overview", "pin:workflow.conda:install:spec": spec}
        )
        assert [
            text(n)
            for n in walk(dom(page, "?" + search, "overview"))
            if n["attrs"].get("title") == "the held values picked in the Dossier"
        ] == [expected]


@needs_node
def test_scoreboard_keeps_the_whole_mix_name(tmp_path: Path) -> None:
    """The two mix names swap between the headline chip and the open variant row.
    The experiment name keeps its duration-like suffix in both places."""
    out = graphs_report(
        tmp_path,
        a=[
            rec("agent.tools", "op-view", ranks, 1, 100, params={"mix": mix})
            for ranks, mix in (
                (1, "bash-only@1"),
                (2, "/mixes/experiment · duration_s 42"),
            )
        ],
    )
    page = (out / "explorer" / "graphs.html").read_text()
    for place, chip, variant in (
        ("1r·1n", "mix bash-only@1", "mix experiment · duration_s 42"),
        ("2r·1n", "mix experiment · duration_s 42", "mix bash-only@1"),
    ):
        nodes = list(
            walk(
                dom(page, f"?view=overview&open=agent.tools&place={place}", "overview")
            )
        )
        assert [
            text(n) for n in nodes if n["attrs"].get("class") == "chip standin"
        ] == [chip]
        assert [
            text(n["children"][0])
            for n in nodes
            if n["attrs"].get("class") == "variant"
        ] == [variant]


DOSSIER = "?view=bench&b=metadata.create"


def test_prism_node_that_names_no_executable_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CI job that sets `PRISM_NODE` fails, rather than skips, the tests that
    run the pages' scripts when that node is missing."""
    monkeypatch.setenv("PRISM_NODE", "prism-no-such-node")
    with pytest.raises(FileNotFoundError, match="PRISM_NODE=prism-no-such-node"):
        find_node()


def first_chart(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    (box, *_) = [n for n in nodes if n["attrs"].get("class") == "fig"]
    return list(walk(box))


def ideal_points(nodes: Iterable[dict[str, Any]]) -> list[list[tuple[float, float]]]:
    """The screen points of the chart's ideal polylines, in drawing order."""
    rays = []
    for node in nodes:
        if node["tag"] == "polyline" and node["attrs"].get("class") == "ideal":
            pairs = (p.split(",") for p in node["attrs"]["points"].split())
            rays.append([(float(x), float(y)) for x, y in pairs])
    return rays


def ray_vertices(nodes: Iterable[dict[str, Any]]) -> list[tuple[float, float]]:
    """The vertices of the one ideal ray among the nodes, whether the page draws
    it as a polyline or as a line."""
    rays = [n for n in nodes if "ideal" in n["attrs"].get("class", "").split()]
    assert len(rays) == 1, f"expected one ideal ray, found {len(rays)}"
    ray = rays[0]
    attrs = ray["attrs"]
    if ray["tag"] == "polyline":
        pairs = (p.split(",") for p in attrs["points"].split())
        return [(float(x), float(y)) for x, y in pairs]
    assert ray["tag"] == "line"
    return [
        (float(attrs["x1"]), float(attrs["y1"])),
        (float(attrs["x2"]), float(attrs["y2"])),
    ]


def ray_y_at(vertices: Sequence[tuple[float, float]], x: float) -> float:
    """Interpolate the ray's screen y at screen x between consecutive vertices."""
    for (x1, y1), (x2, y2) in pairwise(vertices):
        if min(x1, x2) <= x <= max(x1, x2):
            if x == x1:
                return y1
            return y1 + (y2 - y1) * (x - x1) / (x2 - x1)
    raise AssertionError(f"no ideal ray segment brackets x={x}")


def create_scale(counts: tuple[int, int, int]) -> list[RunRecord]:
    """Create at 1, 2, and 4 ranks, one rank per node, with `counts` repeats."""
    return [
        record
        for ranks, n in zip((1, 2, 4), counts, strict=True)
        for record in repeats(n, "metadata.create", "create", ranks, ranks, 1000)
    ]


@needs_node
@pytest.mark.parametrize(
    ("records", "slopes", "ideals", "clause"),
    [
        pytest.param(
            create_scale((3, 3, 3)),
            ["ext4:/mnt/fixture ×4 of ideal ×4 · 1 to 4 nodes at 1 rank/node"],
            ["ideal ×4"],
            "keeps scaling to 4 ranks, reaching 4,000 creates/s",
            id="solid",
        ),
        pytest.param(
            create_scale((3, 3, 1)),
            ["ext4:/mnt/fixture ×2 of ideal ×2 · 1 to 2 nodes at 1 rank/node"],
            ["ideal ×2"],
            "keeps scaling to 2 ranks, reaching 2,000 creates/s, then the point at "
            "4 ranks is hollow, so the call stops there",
            id="hollow_last",
        ),
        pytest.param(
            create_scale((1, 3, 3)),
            [],
            [],
            "with no scaling call because 1 of 3 points is hollow",
            id="hollow_first",
        ),
        pytest.param(
            create_scale((1, 1, 1)),
            [],
            [],
            "with no scaling call because 3 of 3 points are hollow",
            id="all_hollow",
        ),
        pytest.param(
            stonewalled([[_S]] * 3 + [[_HALF_S, _HALF_S]] + [[_S, _S]] * 2),
            [],
            [],
            "with no scaling call because some repeats ran to the time limit and "
            "others ran out of work",
            id="mixed",
        ),
        pytest.param(
            [
                worked(i, ops)
                for i, ops in enumerate([[0, 100]] * 3 + [[0, 0, 0, 100]] * 3)
            ],
            [],
            [],
            "with no scaling call because 1 rank did ops at each point",
            id="same_working",
        ),
    ],
)
def test_graphs_ratio_matches_the_run_page_call(
    records: list[RunRecord], slopes: list[str], ideals: list[str], clause: str
) -> None:
    """Create climbs from 1 to 4 ranks with solid or hollow points, lock mixes
    time limits with exhausted work, and write keeps one rank doing ops. The
    graphs and run pages make or withhold the same scaling call for each line."""
    s = build_summary(records)
    runs = build_explorer(s, {f"{r.run_id}.json": r for r in records})
    (bench,) = run_view(runs[0]).benchmarks
    ((_, answer),) = bench.parts[0].answers
    page = render_graphs(runs, s, "t")
    lead = first_chart(list(walk(dom(page, f"?view=bench&b={bench.name}", "families"))))
    drawn_slopes = [
        text(n).strip() for n in lead if n["attrs"].get("class") == "slopes"
    ]
    end_labels = [
        lines_of(n) for n in lead if "end" in n["attrs"].get("class", "").split()
    ]
    drawn_ideals = [label for label in end_labels if label.startswith("ideal")]
    assert clause in answer
    assert (drawn_slopes, drawn_ideals) == (slopes, ideals)
    assert bool(drawn_slopes) == ("no scaling call" not in answer)


@needs_node
def test_ideal_ray_meets_each_mark_of_a_perfectly_scaling_line() -> None:
    """Create runs three repeats at 1, 2, and 4 nodes with one rank per node, so
    its rates of 1,000, 2,000, and 4,000 creates/s scale perfectly, and the line
    lies on its ideal ray at all three marks."""
    records = create_scale((3, 3, 3))
    s = build_summary(records)
    runs = build_explorer(s, {f"{r.run_id}.json": r for r in records})
    page = render_graphs(runs, s, "t")
    lead = first_chart(list(walk(dom(page, DOSSIER, "families"))))
    one, two, four = sorted(
        (float(n["attrs"]["cx"]), float(n["attrs"]["cy"]))
        for n in lead
        if "data-median" in n["attrs"]
    )
    vertices = ray_vertices(lead)
    assert vertices[0] == pytest.approx(one, abs=0.5)
    assert vertices[-1] == pytest.approx(four, abs=0.5)
    assert ray_y_at(vertices, two[0]) == pytest.approx(two[1], abs=0.5)


@needs_node
def test_metadata_card_draws_facet_columns(two_runs: Path) -> None:
    """The Dossier's lead op rate chart has one column per `fsync_dir` value, on
    one y axis, and its x readouts name ranks, nodes, and ranks per node, never
    `false` or `true`. The fake DOM has no layout, so the lead is 360 px and each
    column 176 px, where the tick labels `8 ranks` over `2 nodes × 4` would touch,
    so every tick reads its short form, `8r·2n`, and none is left out. A Board
    tile's one wider column keeps the long form
    (`test_board_tile_draws_one_facet_column_with_every_tick`)."""
    nodes, url = drawn(two_runs, DOSSIER)
    assert url == DOSSIER
    inner = first_chart(nodes)
    assert [text(n) for n in inner if n["tag"] in ("h4", "h5")] == [
        "Create op rate",
        "No dir fsync",
        "Dir fsync",
    ]
    (sub,) = [n for n in inner if n["attrs"].get("class") == "sub"]
    assert text(sub) == "MD ops/s · linear from 0"
    columns = [n for n in inner if n["attrs"].get("class") == "facet"]
    assert [
        len(n["children"]) for n in inner if n["attrs"].get("class") == "facets"
    ] == [
        1,
        1,
    ]
    ticks = [
        [
            lines_of(t)
            for t in walk(c)
            if t["tag"] == "text"
            and t["attrs"].get("text-anchor") == "middle"
            and t["attrs"].get("class") == "ink3"
        ]
        for c in columns
    ]
    assert ticks == [["2 ranks 2 nodes × 1", "8 ranks 2 nodes × 4"]] * 2
    heads = [
        [
            h["attrs"]["aria-label"].split(":")[0]
            for h in walk(c)
            if h["attrs"].get("class") == "hit"
        ]
        for c in columns
    ]
    assert heads == [["2 ranks · 2 nodes × 1", "8 ranks · 2 nodes × 4"]] * 2
    ys = [
        [
            text(t)
            for t in walk(c)
            if t["attrs"].get("text-anchor") == "end"
            and t["attrs"].get("class") == "ink3"
            and t["tag"] == "text"
        ]
        for c in columns
    ]
    assert ys[0] == ys[1]
    assert not [n for n in nodes if n["tag"] == "text" and text(n) in ("false", "true")]


@needs_node
def test_linear_latency_axis_zero_reads_without_a_unit(two_runs: Path) -> None:
    """The create latency axis runs linear from 0 in µs, and its zero tick reads `0`,
    not `0 ns` under the µs ticks."""
    nodes, _ = drawn(two_runs, DOSSIER)
    (fig,) = [
        list(walk(n))
        for n in nodes
        if n["attrs"].get("class") == "fig"
        and any(k["tag"] == "h4" and text(k) == "Create latency" for k in walk(n))
    ]
    ticks = [
        text(n)
        for n in fig
        if n["tag"] == "text"
        and n["attrs"].get("text-anchor") == "end"
        and n["attrs"].get("class") == "ink3"
    ]
    assert ticks[:4] == ["0", "200 µs", "400 µs", "600 µs"]


@needs_node
def test_scale_letters_and_numbers_keep_the_full_system(tmp_path: Path) -> None:
    """With both `a` and `a · west` shown, the Board's numbers table lists
    both names whole. Hiding `a` leaves `a · west` in the table, in the
    Dossier's line end label beside its ideal ray, and in the slope list."""
    out = graphs_report(
        tmp_path,
        **{
            name: [
                record
                for ranks, ops in ((2, 50), (8, 50))
                for record in repeats(3, "metadata.create", "create", ranks, 2, ops)
            ]
            for name in ("a", "a · west")
        },
    )
    nodes, _ = drawn(out, f"{DOSSIER}&hide=a")
    inner = first_chart(nodes)
    assert [
        lines_of(n)
        for n in inner
        if n["tag"] == "text" and n["attrs"].get("text-anchor") == "start"
    ] == ["ideal ×4", "a · west"]
    assert [text(n).strip() for n in inner if n["attrs"].get("class") == "slopes"] == [
        "a · west ×4 of ideal ×4 · 1 to 4 ranks/node on 2 nodes"
    ]

    for hidden, expected in (
        ("", ["a", "a", "a · west", "a · west"]),
        ("&hide=a", ["a · west", "a · west"]),
    ):
        nodes, _ = drawn(out, f"?view=board&pick=metadata.create{hidden}")
        (table,) = [n for n in nodes if n["attrs"].get("class") == "nums"]
        assert [text(n["children"][0]) for n in walk(table) if n["tag"] == "tr"][
            1:
        ] == expected


@needs_node
def test_slope_draws_its_ratio_and_ideal_ray(two_solid_runs: Path) -> None:
    """Run a goes from 10,000 to 27,000 MD ops/s, a slope of 2.7 against an ideal
    of 4, and its readout names the ranks, nodes, and ranks per node. In each of
    the two facet columns the line and its ideal ray each end in a label of
    their own in the lane; with b hidden the ray's is the short `ideal ×4`,
    ending in ↑ as the ray leaves the plot's top."""
    nodes, _ = drawn(two_solid_runs, f"{DOSSIER}&hide=b", "hover=0:1")
    inner = first_chart(nodes)
    ends = [
        lines_of(n)
        for n in inner
        if n["tag"] == "text" and n["attrs"].get("text-anchor") == "start"
    ]
    assert ends == ["ideal ×4 ↑", "a"] * 2
    slopes = [text(n) for n in inner if n["attrs"].get("class") == "slopes"]
    assert "a ×2.7 of ideal ×4 · 1 to 4 ranks/node on 2 nodes" in slopes[0]
    assert len([n for n in inner if n["attrs"].get("class") == "ideal"]) == 2
    hit = [n for n in inner if n["attrs"].get("class") == "hit"][1]
    assert hit["attrs"]["aria-label"] == (
        "8 ranks · 2 nodes × 4: 27,000 MD ops/s a (27,000 MD ops/s to 27,000 "
        "MD ops/s, 3 repeats, 8 ranks · 2 nodes · 4 ranks/node)"
    )


@needs_node
def test_marks_lie_over_the_hover_bands_and_show_their_readout(
    two_runs: Path,
) -> None:
    """In every chart with a hover readout, the hit bands and the crosshair come
    before every pinnable mark, so the mark is the top element under the pointer
    and takes the Shift-click itself. The pointer over a mark shows the readout of
    its slot, as the pointer over the band does."""
    nodes, _ = drawn(two_runs, DOSSIER, "mark=0:1")
    svgs = [
        n
        for n in nodes
        if n["tag"] == "svg"
        and any(k.get("attrs", {}).get("class") == "hit" for k in n["children"])
    ]
    assert svgs
    for svg in svgs:
        kids = [k for k in svg["children"] if "tag" in k]
        under = [
            i for i, k in enumerate(kids) if k["attrs"].get("class") in ("hit", "cross")
        ]
        marks = [i for i, k in enumerate(kids) if "data-pin" in k["attrs"]]
        assert marks
        assert max(under) < min(marks)
    tips = [n for n in nodes if n["attrs"].get("class") == "tip"]
    shown = [text(t) for t in tips if "hidden" not in t["attrs"]]
    assert len(shown) == 1
    assert shown[0].startswith("8 ranks · 2 nodes × 4")
    assert "27,000 MD ops/s a" in shown[0]


@needs_node
def test_a_repeat_range_never_covers_another_mark() -> None:
    """Two points share x 5: a at 3 and b at 5 with a range from 2 to 6, so b's
    whisker crosses a's center. Every whisker comes before the first mark, so
    each mark is the top element at its center and keeps its Shift-click."""
    svg = svg_of(
        dots=[
            {"x": 5, "y": 3, "cls": "s1", "attrs": {"data-pin": "a"}},
            {
                "x": 5,
                "y": 5,
                "lo": 2,
                "hi": 6,
                "cls": "s2",
                "attrs": {"data-pin": "b"},
            },
        ]
    )
    kids = [k for k in svg["children"] if "tag" in k]
    decor = [i for i, k in enumerate(kids) if k["attrs"].get("class") == "whisk"]
    marks = [i for i, k in enumerate(kids) if "data-pin" in k["attrs"]]
    assert len(decor) == 3
    assert [kids[i]["attrs"]["data-pin"] for i in marks] == ["a", "b"]
    assert max(decor) < min(marks)


@needs_node
def test_ideal_rays_stop_at_the_plot_top_with_labels_apart(
    two_solid_runs: Path,
) -> None:
    """The y axis spans the data, a's 27,000 creates/s at most, so its 30,000 tick
    sits at the plot top, 12 px, of the 236 px tile chart. a's ideal ray rises
    by 5,000 creates/s per rank and reaches the top at 6 ranks, at x 194.9 px
    on the log2 axis from 54 to 272 px. b's ends at 4 × 5,000 = 20,000, at 68.7 px.
    Every label sits in the 80 px lane, 8 px past the plot's right edge at 360 -
    88 = 272 px: a line's level with its last mark, a ray's with its end, each
    moved down to the 20 px top baseline and to 16 px, a 14 px text plus 2, under the
    label above, so a's name at 29 + 4 px drops to 48 px under the two lines,
    `a ideal ×4` and `↑`, of its ray's label."""
    nodes, _ = drawn(two_solid_runs, "?view=board")
    column = next(
        list(walk(n)) for n in first_chart(nodes) if n["attrs"].get("class") == "facet"
    )
    grid = {
        text(n): float(n["attrs"]["y"]) - 4
        for n in column
        if n["tag"] == "text" and re.fullmatch(r"[\d,]+", text(n))
    }
    assert grid.get("30,000") == 12
    rays = ideal_points(column)
    assert [(round(r[-1][0], 1), round(r[-1][1], 1)) for r in rays] == [
        (194.9, 12),
        (217.5, 68.7),
    ]
    ends = [
        (
            round(float(n["attrs"]["x"]), 1),
            round(float(n["attrs"]["y"]), 1),
            lines_of(n),
        )
        for n in column
        if n["tag"] == "text" and n["attrs"].get("text-anchor") == "start"
    ]
    assert ends == [
        (280.0, 20.0, "a ideal ×4 ↑"),
        (280.0, 48.0, "a"),
        (280.0, 72.7, "b ideal ×4"),
        (280.0, 109.5, "b"),
    ]


@needs_node
@pytest.mark.parametrize(
    ("search", "url", "series"),
    [
        (f"{DOSSIER}&hide=b", "?view=bench&hide=b&b=metadata.create", {"a"}),
        (f"{DOSSIER}&ry=log&ly=lin", DOSSIER, {"a", "b"}),
        ("?view=bench&b=nosuch", "?view=bench", {"a", "b"}),
        (
            f"{DOSSIER}&facet:metadata.create:create:fsync_dir=true",
            f"{DOSSIER}&facet:metadata.create:create:fsync_dir=true",
            {"a", "b"},
        ),
    ],
)
def test_graphs_page_keeps_filters_in_the_url(
    two_runs: Path, search: str, url: str, series: set[str]
) -> None:
    """Hidden systems, a known benchmark, and hidden facet values stay in the URL.
    The old rate and latency axis keys load and are dropped, because the log rule
    picks the scale."""
    nodes, saved = drawn(two_runs, search)
    found = {n["attrs"]["data-series"] for n in nodes if "data-series" in n["attrs"]}
    assert (saved, found) == (url, series)
    columns = {
        text(head)
        for n in nodes
        if n["attrs"].get("class") == "facet"
        for head in n["children"]
        if head["tag"] == "h5"
    }
    assert columns == (
        {"No dir fsync"} if "facet" in search else {"No dir fsync", "Dir fsync"}
    )


@needs_node
def test_board_tile_draws_one_facet_column_with_every_tick(two_runs: Path) -> None:
    """A tile draws the lead's first column at the tile's width, so both scale
    ticks keep their labels, and names the column it leaves to the Dossier."""
    nodes, _ = drawn(two_runs, "?view=board")
    inner = first_chart(nodes)
    assert [text(n) for n in inner if n["tag"] == "h5"] == ["No dir fsync"]
    ticks = [
        text(t)
        for t in inner
        if t["tag"] == "text"
        and t["attrs"].get("text-anchor") == "middle"
        and t["attrs"].get("class") == "ink3"
    ]
    assert ticks == ["2 ranks2 nodes × 1", "8 ranks2 nodes × 4"]
    notes = [text(n) for n in inner if n["attrs"].get("class") == "note"]
    assert notes[0] == "Also in the Dossier: Dir fsync"


@pytest.mark.integration
@needs_node
def test_row_tile_and_numbers_read_the_held_cell(catalog_runs: Path) -> None:
    """data.read holds 64 MiB direct: the scoreboard row names it in a chip, and
    its Board tile draws the direct column, whose Numbers rows are all direct,
    the 64 MiB one at the row's values, and leaves buffered to the Dossier. Its
    catalog_runs pages take over 2 s on CI to build, a cost that falls on whichever
    of their tests runs first, so it runs with the integration tests."""
    page = (catalog_runs / "explorer" / "graphs.html").read_text()
    (tr,) = [
        n
        for n in walk(dom(page, "?pick=data.read", "overview"))
        if n["attrs"].get("class") == "row"
    ]
    chip = tr["children"][0]["children"][-1]
    assert text(chip) == "file size 64 MiB · I/O mode direct"
    assert chip["attrs"]["title"] == "the values the headline is read at"
    values = [text(n) for n in walk(tr) if n["attrs"].get("class") == "v"]
    assert values == ["2.68 GB/s", "1.34 GB/s"]
    nodes, _ = drawn(catalog_runs, "?view=board&pick=data.read")
    inner = first_chart(nodes)
    assert [text(n) for n in inner if n["tag"] == "h5"] == ["io_mode direct"]
    notes = [text(n) for n in inner if n["attrs"].get("class") == "note"]
    assert notes[0] == "Also in the Dossier: io_mode buffered"
    rows = [
        [text(td) for td in tr["children"]]
        for tr in walk(next(n for n in nodes if n["attrs"].get("class") == "foot"))
        if tr["tag"] == "tr" and tr["children"][0]["tag"] == "td"
    ]
    assert [r[1] for r in rows] == [
        f"direct · 2 ranks · 2 nodes · {size}" for size in ("64 KiB", "1 MiB", "64 MiB")
    ] * 2
    assert [r[2] for r in rows if r[1].endswith("64 MiB")] == values


@needs_node
def test_page_without_runs_says_so() -> None:
    page = render_graphs([], build_summary([]), "out")
    assert text(dom(page, "", "families")) == "No runs in this report."


def thinned(w: int, thin: bool) -> list[str]:
    """Return the x labels that `charts.chart` draws for 12 file sizes, 4 KiB to
    8 MiB, at width `w`."""
    sizes = [f"{4 * 2**i} KiB" if i < 8 else f"{2 ** (i - 8)} MiB" for i in range(12)]
    spec = {
        "x": {"min": -0.5, "max": 11.5, "ticks": [[i, s] for i, s in enumerate(sizes)]},
        "y": {"min": 0, "max": 10, "ticks": [[0, "0"], [10, "10"]]},
        "xlabel": "file_size",
        "ylabel": "files/s",
        "w": w,
        "thin": thin,
    }
    page = (
        '<script type="application/json" id="out">{}</script>'
        f"<script>{CHART_JS.read_text()}"
        f'document.getElementById("out").append(charts.chart({json.dumps(spec)}));'
        "</script>"
    )
    (svg,) = dom(page, "", "out")["children"]
    return [
        text(n) for n in walk(svg) if n["tag"] == "text" and n["attrs"]["y"] == "198"
    ]


def svg_of(**spec: Any) -> dict[str, Any]:
    """Return the svg that `charts.chart` draws at 360 by 236 px on 0 to 10 axes
    with `spec` added, as `fake_dom.js` prints it."""
    spec = {
        "x": {"min": 0, "max": 10, "ticks": [[0, "0"], [10, "10"]]},
        "y": {"min": 0, "max": 10, "ticks": [[0, "0"], [10, "10"]]},
        "xlabel": "x",
        "ylabel": "",
        "w": 360,
        "h": 236,
        **spec,
    }
    page = (
        '<script type="application/json" id="out">{}</script>'
        f"<script>{CHART_JS.read_text()}"
        f'document.getElementById("out").append(charts.chart({json.dumps(spec)}));'
        "</script>"
    )
    (svg,) = dom(page, "", "out")["children"]
    return dict(svg)


@needs_node
@pytest.mark.parametrize(
    ("x_max", "top", "end"), [(8, 1000, 8), (1024, 300, 3)], ids=["whole", "cut"]
)
def test_ideal_ray_follows_the_ideal_at_every_x(x_max: int, top: int, end: int) -> None:
    """An ideal ray from (1, 100) to (x_max, 100 x_max) on a log2 x axis and a
    linear y axis from 0 passes 100 times x at each x tick up to its end, where a
    straight segment on the screen would run above it. Over 1 to 8 it ends at
    800 and passes 400 at 4, where the segment would pass about 567. Over 1 to
    1,024 the plot's top is 300, so the ray leaves the plot at 3, after 1.6 of the
    axis's 10 doublings, and passes 200 at 2."""
    x_ticks = (1, 2, 4, x_max)
    svg = svg_of(
        x={
            "min": 1,
            "max": x_max,
            "log2": True,
            "ticks": [[t, str(t)] for t in x_ticks],
        },
        y={"min": 0, "max": top, "ticks": [[t, str(t)] for t in (0, top // 2, top)]},
        refs=[
            {
                "x0": 1,
                "y0": 100,
                "x1": x_max,
                "y1": 100 * x_max,
                "label": f"ideal ×{x_max}",
            }
        ],
    )
    nodes = list(walk(svg))
    xs = {
        n["text"]: float(n["attrs"]["x"])
        for n in nodes
        if n["tag"] == "text" and n["attrs"].get("text-anchor") == "middle"
    }
    ys = {
        n["text"]: float(n["attrs"]["y"]) - 4
        for n in nodes
        if n["tag"] == "text" and n["attrs"].get("text-anchor") == "end"
    }

    def y_at(value: int) -> float:
        return ys["0"] + (ys[str(top)] - ys["0"]) * value / top

    def sx(value: int) -> float:
        return xs["1"] + (xs[str(x_max)] - xs["1"]) * math.log(value, x_max)

    vertices = ray_vertices(nodes)
    assert vertices[0] == pytest.approx((xs["1"], y_at(100)), abs=0.5)
    assert vertices[-1] == pytest.approx((sx(end), y_at(100 * end)), abs=0.5)
    inner_ticks = [tick for tick in x_ticks if 1 < tick < end]
    assert [ray_y_at(vertices, xs[str(tick)]) for tick in inner_ticks] == pytest.approx(
        [y_at(100 * tick) for tick in inner_ticks], abs=0.5
    )


def lane(lines: list[dict[str, Any]], refs: list[dict[str, Any]]) -> list[Any]:
    """Return the lane labels that `charts.chart` draws at 360 by 236 px, each as
    its x, its first baseline, and its lines."""
    svg = svg_of(lines=lines, refs=refs)
    return [
        (
            float(n["attrs"]["x"]),
            float(n["attrs"]["y"]),
            [n["text"]] + [k["text"] for k in n["children"] if "tag" in k],
        )
        for n in walk(svg)
        if n["tag"] == "text" and "end" in n["attrs"].get("class", "").split()
    ]


def x_ticks(svg: dict[str, Any]) -> list[tuple[str, str]]:
    """Each x tick label of chart `svg` as its first line and its baseline."""
    return [
        (n["text"], n["attrs"]["y"])
        for n in svg["children"]
        if n["tag"] == "text"
        and n["attrs"].get("class") == "ink3"
        and n["attrs"]["text-anchor"] == "middle"
    ]


@needs_node
@pytest.mark.parametrize(
    ("w", "drawn"), [(134, ["2 ranks", "8 ranks"]), (133, ["2r·2n", "8r·2n"])]
)
def test_scale_ticks_take_their_short_form_within_6_px(
    w: int, drawn: list[str]
) -> None:
    """The ticks' widest line, `2 nodes × 4`, is 11 characters, 77 px at the
    fake DOM's 7 px each, and the two ticks sit one plot width apart: the chart
    width less the 10 px left margin and the 41 px right one, which holds half
    the last label and 2 px. At 134 px that leaves 83 px, the label and the 6 px
    it keeps, so each tick reads whole; at 133 px it leaves 82 px, so every tick
    reads its short form and none is left out."""
    ticks = [[0, "2 ranks\n2 nodes × 1"], [1, "8 ranks\n2 nodes × 4"]]
    x = {"min": 0, "max": 1, "ticks": ticks, "short": ["2r·2n", "8r·2n"]}
    assert [t for t, _ in x_ticks(svg_of(x=x, w=w, left=10))] == drawn


SCALE_X = {
    "min": 0,
    "max": 3,
    "ticks": [
        [0, "1 rank\n1 node × 1"],
        [1, "2 ranks\n2 nodes × 1"],
        [2, "4 ranks\n4 nodes × 1"],
        [3, "8 ranks\n8 nodes × 1"],
    ],
    "short": ["1r·1n", "2r·2n", "4r·4n", "8r·8n"],
}
AGENTS_X = {
    "min": 0,
    "max": 3,
    "ticks": [
        [0, "1 agent\n1r·1n · 1/rank"],
        [1, "2 agents\n2r·2n · 1/rank"],
        [2, "4 agents\n4r·4n · 1/rank"],
        [3, "8 agents\n8r·8n · 1/rank"],
    ],
    "short": [
        "1 agent\n1r·1n",
        "2 agents\n2r·2n",
        "4 agents\n4r·4n",
        "8 agents\n8r·8n",
    ],
}


@needs_node
@pytest.mark.parametrize(
    ("x", "w", "ys"),
    [
        (SCALE_X, 174, ["214", "214", "214", "214"]),
        (SCALE_X, 173, ["200", "213", "200", "213"]),
        (SCALE_X, 112, ["187", "200", "213", "187"]),
        (AGENTS_X, 247, ["200", "200", "200", "200"]),
        (AGENTS_X, 246, ["174", "200", "174", "200"]),
    ],
    ids=[
        "scale-1-row",
        "scale-2-rows",
        "scale-3-rows",
        "agents-1-row",
        "agents-2-rows",
    ],
)
def test_short_ticks_that_still_touch_stagger_over_rows(
    x: dict[str, Any], w: int, ys: list[str]
) -> None:
    """The widest line of the short forms, `1r·1n` among the scale ticks and
    `2 agents` among the agents ticks, is 35 or 56 px at the fake DOM's 7 px a
    character, and keeps 6 px from the next label when a step between ticks, a
    third of the plot, is 41 or 62 px. The plot is the chart less the 10 px left
    margin and the right one, half the last long label and 2 px: 41 px beside
    the scale ticks, 51 px beside the agents ones. At 174 and 247 px every label
    fits one row, at 214 or 200 px. One px narrower, the labels take 2 rows,
    label i on row i mod 2, each row as deep as a label, 13 px or 26 px, and the
    bottom margin grows by a row. At 112 px a step is 20.3 px, so the scale
    labels take 3 rows. No label is left out, and each keeps all its lines."""
    svg = svg_of(x=x, w=w, left=10)
    ticks = [
        (
            [n["text"]] + [k["text"] for k in n["children"] if "tag" in k],
            n["attrs"]["y"],
        )
        for n in svg["children"]
        if n["tag"] == "text"
        and n["attrs"].get("class") == "ink3"
        and n["attrs"]["text-anchor"] == "middle"
    ]
    assert ticks == [(s.split("\n"), y) for s, y in zip(x["short"], ys, strict=True)]


@needs_node
def test_x_title_wraps_and_stays_inside_the_chart() -> None:
    """The 68-character title is 476 px at the fake DOM's 7 px a character, wider
    than the 300 px chart, so it breaks after a space into lines of at most 292
    px, the second 6 px above the bottom edge and the first 14 px above it, and
    the tick labels move up by that line, to 200 px from 214. The plot runs from
    26 px to 300 - 88 = 212 px, left of the label lane, so the 280 px first line
    centred on the plot at 119 px would cross the svg's left edge, and it is
    centred at 142 px, 2 px inside it; the 182 px second line stays at 119 px."""
    title = "Agents at 1 rank/node (Nr·Mn: N ranks on M nodes · agents per rank)"
    svg = svg_of(xlabel=title, w=300, lane=True)
    lines = [
        (n["text"], float(n["attrs"]["x"]), float(n["attrs"]["y"]))
        for n in svg["children"]
        if n["tag"] == "text"
        and n["attrs"].get("class") == "ink2"
        and "transform" not in n["attrs"]
    ]
    assert lines == [
        ("Agents at 1 rank/node (Nr·Mn: N ranks on", 142.0, 216.0),
        ("M nodes · agents per rank)", 119.0, 230.0),
    ]
    assert {y for _, y in x_ticks(svg)} == {"200"}


IDEAL_RAY_LINES = [{"cls": "l1", "pts": [[0, 1], [5, 4], [10, 4.5]], "label": "a"}]


@needs_node
@pytest.mark.parametrize(
    ("lines", "refs", "x_axis", "expected_leaders", "expected_labels"),
    [
        pytest.param(
            IDEAL_RAY_LINES,
            [{"x0": 0, "y0": 1, "x1": 5, "y1": 6, "label": "ideal ×6"}],
            {},
            [(278, 113.2, 277, 113.2)],
            [("ideal ×6", "end", 145, 79.6)],
            id="short",
        ),
        pytest.param(
            IDEAL_RAY_LINES,
            [{"x0": 0, "y0": 1, "x1": 5, "y1": 1, "label": "ideal ×1"}],
            {},
            [(278, 113.2, 277, 113.2)],
            [("ideal ×1", "end", 145, 171.6)],
            id="flat",
        ),
        pytest.param(
            IDEAL_RAY_LINES,
            [{"x0": 0, "y0": 1, "x1": 5, "y1": 9.8, "label": "ideal ×9.8"}],
            {},
            [(278, 113.2, 277, 113.2)],
            [("ideal ×9.8", "end", 145, 22)],
            id="top-edge",
        ),
        pytest.param(
            IDEAL_RAY_LINES,
            [
                {
                    "x0": 0,
                    "y0": 1,
                    "x1": 5,
                    "y1": 6,
                    "label": "ideal ×6 before last tick",
                }
            ],
            {},
            [(278, 113.2, 277, 113.2)],
            [("ideal ×6 before last tick", "end", 201, 79.6)],
            id="left-edge",
        ),
        pytest.param(
            IDEAL_RAY_LINES,
            [{"x0": 0, "y0": 1, "x1": 10, "y1": 8, "label": "ideal ×8"}],
            {},
            [(278, 48.8, 277, 48.8), (278, 113.2, 277, 113.2)],
            [("ideal ×8", "start", 280, 52.8)],
            id="last-tick",
        ),
        pytest.param(
            IDEAL_RAY_LINES,
            [{"x0": 0, "y0": 1, "x1": 10, "y1": 8, "label": "ideal ×8"}],
            {"min": -1, "max": 11},
            [(257.5, 48.8, 277, 48.8), (257.5, 113.2, 277, 113.2)],
            [("ideal ×8", "start", 280, 52.8)],
            id="padded-last-tick",
        ),
        pytest.param(
            IDEAL_RAY_LINES,
            [{"x0": 0, "y0": 1, "x1": 5, "y1": 6, "label": "ideal ×6"}],
            {"ticks": []},
            [(155, 85.6, 277, 85.6), (278, 113.2, 277, 113.2)],
            [("ideal ×6", "start", 280, 89.6)],
            id="no-ticks",
        ),
        pytest.param(
            IDEAL_RAY_LINES,
            [{"x0": 0, "y0": 1, "x1": 5, "y1": 40, "label": "ideal ×40"}],
            {},
            [(278, 113.2, 277, 113.2)],
            [("ideal ×40 ↑", "start", 280, 20)],
            id="clipped-short",
        ),
        pytest.param(
            [
                {"cls": "l1", "pts": [[1, 1], [5, 4], [10, 4.5]], "label": "nfs"},
                {
                    "cls": "l2",
                    "pts": [[1, 1.1], [5, 4.2], [10, 4.4]],
                    "label": "lustre",
                },
            ],
            [
                {"x0": 1, "y0": 1, "x1": 5, "y1": 5, "label": "nfs ideal ×5"},
                {"x0": 1, "y0": 1.1, "x1": 5, "y1": 5.5, "label": "lustre ideal ×5"},
            ],
            {},
            [(278, 113.2, 277, 122.8), (278, 115.04, 277, 138.8)],
            [("nfs ideal ×5", "end", 145, 98), ("lustre ideal ×5", "start", 280, 98.8)],
            id="two-systems",
        ),
        pytest.param(
            IDEAL_RAY_LINES,
            [
                {"x0": 0, "y0": 1, "x1": 5, "y1": 6, "label": "a ideal ×6"},
                {"x0": 0, "y0": 1, "x1": 5, "y1": 2, "label": "b ideal ×2"},
            ],
            {},
            [(278, 113.2, 277, 113.2)],
            [("a ideal ×6", "end", 145, 79.6), ("b ideal ×2", "end", 145, 153.2)],
            id="one-x-two-heights",
        ),
        pytest.param(
            IDEAL_RAY_LINES,
            [
                {"x0": 0, "y0": 1, "x1": 2, "y1": 3, "label": "a ideal ×3"},
                {"x0": 0, "y0": 1, "x1": 8, "y1": 3, "label": "b ideal ×3"},
            ],
            {},
            [(278, 113.2, 277, 113.2)],
            [("a ideal ×3", "end", 96, 134.8), ("b ideal ×3", "end", 218.8, 134.8)],
            id="one-height-two-xs",
        ),
        pytest.param(
            IDEAL_RAY_LINES,
            [
                {
                    "x0": 0,
                    "y0": 1,
                    "x1": 5,
                    "y1": 6,
                    "label": "nfs-server.example.com:/export/ckpt ideal ×6",
                }
            ],
            {},
            [(278, 113.2, 277, 137.6)],
            [("…mple.com:/ export/ ckpt ideal ×6", "start", 280, 89.6)],
            id="wider-than-plot",
        ),
        pytest.param(
            IDEAL_RAY_LINES,
            [
                {
                    "x0": 0,
                    "y0": 1,
                    "x1": 5,
                    "y1": 6,
                    "label": (
                        "nfs-server.example.com:/export/benchmarks/project/prism"
                        " ideal ×6"
                    ),
                }
            ],
            {},
            [(278, 113.2, 277, 137.6)],
            [("…enchmarks/ project/ prism ideal ×6", "start", 280, 89.6)],
            id="long-label",
        ),
    ],
)
def test_ideal_ray_labels_stop_with_the_ray(
    lines: list[dict[str, Any]],
    refs: list[dict[str, Any]],
    x_axis: dict[str, Any],
    expected_leaders: list[tuple[float, float, float, float]],
    expected_labels: list[tuple[str, str, float, float]],
) -> None:
    """A sloped or flat ray that ends before the last x tick has its label at its end,
    kept inside the plot's top and left edges, with no leader. A ray to the last tick,
    also on a padded axis, and a ray on an axis without ticks keep the lane label and
    its leader. Two such labels that clear each other, at one x or at one height, both
    stay in the plot. A label wider than the plot, even one that fits in the svg, or
    one that would overlap another ray's label there sits in the lane with no leader,
    and a short ray clipped at the top keeps its lane label with the up arrow."""
    svg = svg_of(
        x={"min": 0, "max": 10, "ticks": [[0, "0"], [10, "10"]], **x_axis},
        lines=lines,
        refs=refs,
    )
    nodes = list(walk(svg))
    leaders = [
        tuple(float(n["attrs"][k]) for k in ("x1", "y1", "x2", "y2"))
        for n in nodes
        if n["attrs"].get("class") == "leader"
    ]
    assert leaders == [pytest.approx(p) for p in expected_leaders]
    end_labels = [n for n in nodes if n["attrs"].get("class") == "ink3 end"]
    for n, (label, anchor, x, y) in zip(end_labels, expected_labels, strict=True):
        assert (n["tag"], lines_of(n)) == ("text", label)
        attrs = n["attrs"]
        assert (attrs["text-anchor"], attrs["font-size"]) == (anchor, "11")
        assert (float(attrs["x"]), float(attrs["y"])) == pytest.approx((x, y))


@needs_node
def test_a_ray_from_the_plot_top_is_clipped_too() -> None:
    """A ray from y 10, the plot's top edge at 12 px, to y 40 leaves the plot
    at once: it ends at the top edge where it starts, its label ends in ↑, and
    only the line's label takes a leader."""
    svg = svg_of(
        lines=[{"cls": "l1", "pts": [[0, 10], [10, 1]], "label": "a"}],
        refs=[{"x0": 0, "y0": 10, "x1": 10, "y1": 40, "label": "ideal ×4"}],
    )
    nodes = list(walk(svg))
    ends = [lines_of(n) for n in nodes if "end" in n["attrs"].get("class", "").split()]
    assert ends == ["ideal ×4 ↑", "a"]
    (ray,) = ideal_points(nodes)
    assert (ray[0][1], ray[-1][1]) == (12.0, 12.0)
    assert len([n for n in nodes if n["attrs"].get("class") == "leader"]) == 1


@needs_node
def test_a_ray_from_over_the_top_tick_stays_inside_the_plot() -> None:
    """A flat ray at 10.004 starts just over the top tick 10, as a value can when
    the y axis ends just under the chart's largest value, as `axis([0, 1000.1])`
    in chart.js ends at 1,000. Its first point is clamped into the plot, so every
    point of the ray is a finite one inside the plot, and its label ends in ↑."""
    svg = svg_of(
        lines=[{"cls": "l1", "pts": [[0, 10], [10, 1]], "label": "a"}],
        refs=[{"x0": 0, "y0": 10.004, "x1": 10, "y1": 10.004, "label": "ideal ×1"}],
    )
    nodes = list(walk(svg))
    grid = [
        n["attrs"]
        for n in nodes
        if n["tag"] == "line" and n["attrs"].get("class") == "grid"
    ]
    x_min, x_max = float(grid[0]["x1"]), float(grid[0]["x2"])
    ys = [float(line["y1"]) for line in grid]
    y_min, y_max = min(ys), max(ys)
    vertices = ray_vertices(nodes)
    assert all(
        math.isfinite(x)
        and math.isfinite(y)
        and x_min <= x <= x_max
        and y_min <= y <= y_max
        for x, y in vertices
    ), f"{vertices=} outside plot x=[{x_min}, {x_max}], y=[{y_min}, {y_max}]"
    ends = [lines_of(n) for n in nodes if "end" in n["attrs"].get("class", "").split()]
    (end,) = [label for label in ends if label.startswith("ideal ×1")]
    assert end.endswith("↑")


@needs_node
def test_end_labels_wrap_in_a_lane_past_the_plot() -> None:
    """The plot ends at 360 - 8 - 80 = 272 px, and every label starts 8 px past
    it, in the 80 px lane. Under the fake DOM's 7 px per character the long name
    breaks after its hyphens and its space, into lines of at most 80 px, 12 px
    apart. The plot spans y 196 to 12 px, 18.4 px per unit, and line b ends level
    with the long line, at y 5, whose label sits at 196 - 5 * 18.4 + 4 = 108 px,
    so b's moves down under the long label's last line, to 108 + 3 * 12 + 16.
    The ideal ray to y 20 leaves the plot, stops at its top edge, 12 px, and its
    label moves to the 20 px top baseline, ends in ↑, keeps its own line, and
    takes no leader."""
    long = "example-workload-cluster 4/rank"
    labels = lane(
        [
            {"cls": "l1", "pts": [[0, 1], [10, 5]], "label": long},
            {"cls": "l2", "pts": [[0, 2], [10, 5]], "label": "b"},
        ],
        [{"x0": 0, "y0": 1, "x1": 10, "y1": 20, "label": "ideal ×4"}],
    )
    assert labels == [
        (280.0, 20.0, ["ideal ×4 ↑"]),
        (280.0, 108.0, ["example-", "workload-", "cluster", "4/rank"]),
        (280.0, 160.0, ["b"]),
    ]
    assert all(7 * len(line) <= 80 for _, _, lines in labels for line in lines)
    svg = svg_of(
        lines=[
            {"cls": "l1", "pts": [[0, 1], [10, 5]], "label": long},
            {"cls": "l2", "pts": [[0, 2], [10, 5]], "label": "b"},
        ],
        refs=[{"x0": 0, "y0": 1, "x1": 10, "y1": 20, "label": "ideal ×4"}],
    )
    leaders = [
        (float(n["attrs"]["x2"]), float(n["attrs"]["y2"]))
        for n in walk(svg)
        if n["attrs"].get("class") == "leader"
    ]
    assert sorted(leaders) == [(277.0, 104.0), (277.0, 156.0)]


@needs_node
def test_lane_labels_that_overflow_its_height_keep_their_last_lines() -> None:
    """Six three-line names ending together at y 9, 196 - 9 * 18.4 + 4 = 34.4 px,
    need 6 * 16 + 6 * 24 = 240 px of a lane whose baselines end at 192 px, so
    each keeps its last two lines, the first led by `…`, 28 px apart, the last
    label's second line at 174.4 + 12 = 186.4 px, inside the svg."""
    lines = [
        {
            "cls": "l1",
            "pts": [[0, 1], [10, 9]],
            "label": f"example-workload-cluster-{c}",
        }
        for c in "abcdef"
    ]
    labels = lane(lines, [])
    assert [(round(y, 1), lines) for _, y, lines in labels] == [
        (round(34.4 + 28 * i, 1), ["…workload-", f"cluster-{c}"])
        for i, c in enumerate("abcdef")
    ]


@needs_node
def test_a_long_path_label_keeps_its_last_lines_in_the_lane() -> None:
    """A mount path breaks after its colon, slashes, and hyphens, and inside a
    word past 80 - 8 = 72 px, ten characters, whose trailing slash stays on its
    line. Its seven lines keep the last four, the first led by `…` and cut at its
    start to fit 80 px, and the whole path is the label's tooltip. A name with no
    break at all splits every ten characters."""
    path = "lustre:/lus/scratch/benchmarks/model-train-v2/shared"
    labels = lane([{"cls": "l1", "pts": [[0, 1], [10, 5]], "label": path}], [])
    assert labels == [(280.0, 108.0, ["…enchmarks/", "model-", "train-v2/", "shared"])]
    svg = svg_of(lines=[{"cls": "l1", "pts": [[0, 1], [10, 5]], "label": path}])
    titles = [text(n) for n in walk(svg) if n["tag"] == "title"]
    assert titles == [path]
    word = "example_workload_cluster"
    labels = lane([{"cls": "l1", "pts": [[0, 1], [10, 5]], "label": word}], [])
    assert labels == [(280.0, 108.0, ["example_wo", "rkload_clu", "ster"])]


@needs_node
def test_chart_thins_crowded_x_labels() -> None:
    """Under the fake DOM's 7 px per character, the left margin is 12 + 14 + 4 +
    14 + 6 = 50 px and the right one 20 px, half the last label and 2 px, so at
    360 px the plot is 360 - 20 - 50 = 290 px wide, 24.2 px per tick. The widest
    label, `128 KiB`, is 49 px, plus 6 px of gap, so every third tick keeps its
    label. Without `thin`, the 720 px chart gives 54.2 px a tick, short of the 55
    px a label needs, and all 12 labels show in one row."""
    assert thinned(360, True) == ["4 KiB", "32 KiB", "256 KiB", "2 MiB"]
    assert len(thinned(720, False)) == 12


def test_entry_and_bars_open_graphs_first(two_runs: Path) -> None:
    assert (
        '<meta http-equiv="refresh" content="0; url=explorer/graphs.html">'
        in (two_runs / "index.html").read_text()
    )
    first = {
        name: re.findall(
            r'<nav><a href="([^"]+)"', (two_runs / "explorer" / name).read_text()
        )
        for name in ("index.html", "run.html", "compare.html", "glossary.html")
    }
    assert first == {name: ["graphs.html"] for name in first}


def test_stragglers_styles_belong_to_the_graphs_page(two_runs: Path) -> None:
    pages = (
        "evidence.html",
        "explorer/glossary.html",
        "explorer/index.html",
        "explorer/graphs.html",
    )
    selectors = {}
    for name in pages:
        (style,) = re.findall(
            r"<style>(.*?)</style>", (two_runs / name).read_text(), re.DOTALL
        )
        rules = re.findall(r"([^{}]+)\{", style)
        selectors[name] = sorted(
            rule.strip() for rule in rules if ".stragglers" in rule
        )
    assert selectors == {
        "evidence.html": [],
        "explorer/glossary.html": [],
        "explorer/index.html": [],
        "explorer/graphs.html": [
            ".stragglers-block",
            ".stragglers-block h5",
            ".stragglers-block+.stragglers-block",
            ".stragglers-heading",
            ".stragglers-plot",
            ".stragglers-plots",
            ".stragglers-record",
            ".stragglers-tables",
            ".stragglers-tables>.scroll",
        ],
    }


def built_page(
    root: Path,
    labels: dict[str, str] | None = None,
    raws: dict[str, dict[str, list[Any]]] | None = None,
    /,
    **runs: list[RunRecord],
) -> Path:
    """Write the graphs page of `runs`, each run's records by name, in that order,
    to `root/out/explorer/graphs.html`, built in this process from their summary
    with each record at `root/<run>/<run_id>.json`, and return `root/out`. Only
    the graphs page is written."""
    run_of = {r.run_id: name for name, records in runs.items() for r in records}
    found = [r for records in runs.values() for r in records]
    s = build_summary(found, labels=labels, runs=run_of, raws=raws or {})
    paths = {f"../../{run_of[r.run_id]}/{r.run_id}.json": r for r in found}
    explorer = root / "out" / "explorer"
    explorer.mkdir(parents=True)
    page = render_graphs(build_explorer(s, paths), s, "out")
    (explorer / "graphs.html").write_text(page)
    return root / "out"


@pytest.fixture(scope="module")
def catalog_runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Eight benchmarks that both systems ran, a at twice b's rates, with every
    cell replicated."""

    def every(scale: int, violations: int) -> list[RunRecord]:
        return [
            *checkpoint(scale),
            *data(scale),
            *metadata(scale),
            *coord(scale, violations),
            *swarm(scale),
            *workflow(scale, True),
        ]

    root = tmp_path_factory.mktemp("board")
    return replicate(built_page(root, a=every(2, 0), b=every(1, 2)))


def tiles(out: Path, search: str) -> tuple[list[str], list[str], list[str]]:
    """The tile titles, the claims, and the pick line of the Board at `search`."""
    nodes, _ = drawn(out, search)

    def by(cls: str) -> list[str]:
        return [
            text(n) for n in nodes if n["tag"] == "p" and n["attrs"].get("class") == cls
        ]

    titles = [text(n) for n in nodes if n["tag"] == "h3"]
    return titles, by("claim"), by("note pickline")


@pytest.mark.integration
@needs_node
@pytest.mark.parametrize(
    ("benchmark", "place", "values"),
    [
        ("swarm.sqlite", "2r·2n", ["ap99 1 ms", "bp99 2 ms", "a 2× faster than b"]),
        (
            "swarm.sqlite",
            "8r·2n",
            ["a8r·2n: no record", "b8r·2n: no record"],
        ),
        (
            "checkpoint.dcp_save",
            "8r·2n",
            ["ap50 800 ms", "bp50 1.6 s", "a 2× faster than b"],
        ),
        (
            "metadata.create",
            "8r·2n",
            ["a16,000 creates/s", "b8,000 creates/s", "a 2× higher than b"],
        ),
        ("coord.lock", "2r·2n", ["ap99 1 ms", "bp99 2 ms"]),
    ],
)
def test_answer_tiles_read_the_lead_metric_and_statistic(
    catalog_runs: Path, benchmark: str, place: str, values: list[str]
) -> None:
    """Each answer tile gives its system's value of the lead's own metric, or of
    the scoreboard row's for a check matrix lead, named by its statistic when it
    has one, and two systems add the pair's ratio unless one broke a promise;
    with no cell at the picked placement a tile says so and borrows none of
    another. Its catalog_runs pages take over 2 s on CI to build, a cost that falls
    on whichever of their tests runs first, so it runs with the integration tests."""
    nodes, _ = drawn(catalog_runs, f"?view=bench&b={benchmark}&place={place}")
    tiles = [n for n in nodes if n["attrs"].get("class") in ("answer", "note ratio")]
    got = [
        text(n).strip()
        if n["attrs"]["class"] != "answer"
        else text(n).strip()[: len(values[i])]
        for i, n in enumerate(tiles)
    ]
    assert got == values


@pytest.mark.integration
@needs_node
def test_board_defaults_to_benchmarks_with_two_systems_here(
    catalog_runs: Path,
) -> None:
    """At 8r·2n, torch_save, coord.append, swarm.sqlite, and copy_tree have no
    cell, so the pick leaves them out rather than draw an empty tile; at 2r·2n,
    the default because the most rows have 2 systems there, all 8 do. Its
    catalog_runs pages take over 2 s on CI to build, a cost that falls on whichever
    of their tests runs first, so it runs with the integration tests."""
    titles, claims, line = tiles(catalog_runs, "?view=board&place=8r·2n")
    assert titles == [
        "metadata.create",
        "data.read",
        "checkpoint.dcp_save",
        "coord.lock",
    ]
    assert line == []
    assert claims[0] == "a leads creates/s at 8r·2n: 16k vs 8k"
    assert claims[3] == "Promise broken: fcntl_exclusion on b"
    picked, _, _ = tiles(catalog_runs, "?view=board&pick=@2sys&place=8r·2n")
    assert picked == titles
    titles, _, _ = tiles(catalog_runs, "?view=board")
    assert titles == [
        "metadata.create",
        "data.read",
        "checkpoint.dcp_save",
        "checkpoint.torch_save",
        "coord.append",
        "coord.lock",
        "swarm.sqlite",
        "workflow.copy_tree",
    ]


@needs_node
def test_check_matrix_names_unchecked_and_inconclusive_cells(tmp_path: Path) -> None:
    """a's promised check timed out twice with no violation, and b's judged no
    event: the Dossier's matrix reads `inconclusive` and `not checked`, never a
    held check."""
    out = graphs_report(
        tmp_path,
        a=[
            rec(
                "coord.lock",
                "lock",
                2,
                2,
                50,
                semantics=(check("fcntl_exclusion", True, 1000, 0, 2),),
            )
        ],
        b=[
            rec(
                "coord.lock",
                "lock",
                2,
                2,
                50,
                semantics=(check("fcntl_exclusion", True, 0),),
            )
        ],
    )
    nodes, _ = drawn(out, "?view=bench&b=coord.lock")
    cells = [
        text(n)
        for n in nodes
        if n["tag"] == "td" and str(n["attrs"].get("class", "")).startswith("check ")
    ]
    assert cells == [
        "! inconclusive · 0 / 1,000 · 2 timed outpromised",
        "? not checkedpromised",
    ]


def check_label_report(root: Path) -> Path:
    """Two systems with a charted lock check and an uncharted claim check.
    One system is named `A|B`, with a pipe in its name."""
    return graphs_report(
        root,
        **{
            name: [
                rec(
                    "coord.lock",
                    "lock",
                    2,
                    2,
                    50,
                    semantics=(check("fcntl_exclusion", True, 1000),),
                ),
                rec(
                    "coord.claim",
                    "claim",
                    2,
                    2,
                    50,
                    semantics=(check("rename_exclusive", True, 1000, broken),),
                ).model_copy(
                    update={
                        "status": "failed",
                        "error": ErrorInfo(
                            kind=ErrorKind.VERIFY_MISMATCH,
                            message="claim failed",
                            rank=0,
                        ),
                    }
                ),
            ]
            for name, broken in (("A|B", 3), ("b", 1))
        },
    )


@needs_node
def test_check_matrices_keep_system_labels(tmp_path: Path) -> None:
    """The check matrices keep the full name `A|B` beside `b` and show zero
    violations for both in the charted lock check on the Board and in the
    Dossier. The uncharted claim check in the Dossier shows 3 for `A|B` and
    1 for `b`."""
    out = check_label_report(tmp_path)
    for search, prop, counts in (
        ("?view=bench&b=coord.lock", "fcntl_exclusion", ("0", "0")),
        ("?view=board&pick=coord.lock", "fcntl_exclusion", ("0", "0")),
        ("?view=bench&b=coord.claim", "rename_exclusive", ("3", "1")),
    ):
        page = (out / "explorer" / "graphs.html").read_text()
        nodes = walk(dom(page, search, "families"))
        matrix = [n for n in nodes if n["attrs"].get("class") == "checks"]
        assert len(matrix) == 1
        assert [
            text(n).strip().split(" ")[0] for n in walk(matrix[0]) if n["tag"] == "th"
        ] == [
            "property",
            "A|B",
            "b",
            prop,
        ]
        assert [
            ratio[0]
            for n in walk(matrix[0])
            if n["tag"] == "td"
            if (ratio := re.search(r"\d+ / 1,000", text(n))) is not None
        ] == [f"{n} / 1,000" for n in counts]


@needs_node
@pytest.mark.parametrize(
    ("query", "headers", "note"),
    [
        pytest.param(
            "place=8r·2n",
            [
                "property",
                "a 8r·2n",
                "b 8r·2n",
                "a 2r·2n",
                "a 4r·2n",
                "b 2r·2n",
                "b 4r·2n",
            ],
            "a fcntl_exclusion at 8r·2n: rank 1 saw 41 after 40",
            id="picked-last",
        ),
        pytest.param(
            "place=2r·2n",
            [
                "property",
                "a 2r·2n",
                "b 2r·2n",
                "a 4r·2n",
                "a 8r·2n",
                "b 4r·2n",
                "b 8r·2n",
            ],
            "a fcntl_exclusion at 2r·2n: rank 1 saw 41 after 40",
            id="picked-first",
        ),
        pytest.param(
            "place=2r·2n&hide=b",
            ["property", "a 2r·2n", "a 4r·2n", "a 8r·2n"],
            "a fcntl_exclusion at 2r·2n: rank 1 saw 41 after 40",
            id="one-system",
        ),
    ],
)
def test_check_matrix_leads_with_the_picked_placement(
    tmp_path: Path, query: str, headers: list[str], note: str
) -> None:
    """Each shown system's column at the picked placement leads, whether the
    pick is 8r·2n or 2r·2n. When a's cells at 2r·2n and 8r·2n tie for the
    worst state, the note opens on a's cell at the picked placement."""
    records: dict[str, list[RunRecord]] = {"a": [], "b": []}
    for system, found in records.items():
        for ranks in (2, 4, 8):
            broken = system == "a" and ranks in (2, 8)
            record = rec(
                "coord.lock",
                "lock",
                ranks,
                2,
                50,
                semantics=(check("fcntl_exclusion", True, 1000, int(broken)),),
            )
            if broken:
                record = record.model_copy(
                    update={
                        "status": "failed",
                        "error": ErrorInfo(
                            kind=ErrorKind.VERIFY_MISMATCH,
                            message="lock failed",
                            rank=1,
                        ),
                    }
                )
            found.append(record)
    out = graphs_report(tmp_path, **records)
    page = (out / "explorer" / "graphs.html").read_text()
    nodes = list(walk(dom(page, f"?view=bench&b=coord.lock&{query}", "families")))
    (matrix,) = [n for n in nodes if n["attrs"].get("class") == "checks"]
    (shown_note,) = [n for n in nodes if n["attrs"].get("class") == "note example"]
    assert [text(n).strip() for n in matrix["children"][0]["children"]] == headers
    assert text(shown_note) == note


@needs_node
def test_board_names_the_whole_profile_that_broke_a_promise(tmp_path: Path) -> None:
    """The Board names the full tree profile in a's broken promise.
    The check strip shows that b held the same promise."""
    a, b = (
        rec(
            "agent.session",
            "steady",
            1,
            1,
            100,
            params={"agents_per_rank": 1, "share": "private", "tree_profile": "flat"},
            semantics=(check("atomic_replace", True, 1000),),
        )
        for _ in range(2)
    )
    failed = rec(
        "agent.session",
        "steady",
        1,
        1,
        100,
        params={
            "agents_per_rank": 1,
            "share": "private",
            "tree_profile": "trial · duration_s 42",
        },
        semantics=(check("atomic_replace", True, 1000, 2),),
    ).model_copy(
        update={
            "status": "failed",
            "error": ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="torn", rank=0),
        }
    )
    out = graphs_report(tmp_path, a=[a, failed], b=[b])
    nodes, _ = drawn(out, "?view=board&pick=agent.session")
    assert [text(n) for n in nodes if n["attrs"].get("class") == "claim"] == [
        "Promise broken: atomic_replace on a in tree profile trial · duration_s 42"
    ]
    assert [
        (text(n), n["attrs"]["title"])
        for n in nodes
        if n["attrs"].get("class") == "check held promised"
    ] == [("✓ atomic_replace · b", "0 / 1,000 · on one host")]


@needs_node
def test_board_falls_back_to_the_featured_benchmarks(two_runs: Path) -> None:
    """Only metadata.create has two systems, fewer than 4, so the Board shows the
    featured benchmarks that have charts and says why."""
    titles, _, line = tiles(two_runs, "?view=board")
    assert titles == ["metadata.create"]
    assert line == [
        (
            "Fewer than 4 benchmarks have 2 or more systems; "
            "showing the featured benchmarks"
        )
    ]


@needs_node
def test_one_shared_system_opens_on_its_node_trends(tmp_path: Path) -> None:
    """One shared system opens on the Board with every recorded benchmark, beside a
    local control, alone, or beside a node-local target list, and a pick in the
    URL still filters that Board. Pressing Overview saves its view and draws the
    scoreboard."""

    def selected_tabs(page: str) -> list[str]:
        return [
            text(n)
            for n in walk(dom(page, "", "tabs"))
            if n["attrs"].get("aria-selected") == "true"
        ]

    shared = [
        r.model_copy(update={"target": r.target.model_copy(update={"fs_type": "nfs"})})
        for bench, phase in (
            ("metadata.create", "create"),
            ("metadata.delete", "delete"),
        )
        for ranks in (2, 8)
        for r in repeats(3, bench, phase, ranks, ranks, 100)
    ]
    local = [rec("metadata.create", "create", 2, 2, 100) for _ in range(3)]
    out = built_page(tmp_path, a=shared, b=local)
    page = (out / "explorer" / "graphs.html").read_text()
    assert selected_tabs(page) == ["Board"]
    assert dom(page, "", "overview")["children"] == []
    titles, _, line = tiles(out, "")
    assert titles == ["metadata.create", "metadata.delete"]
    assert line == []
    assert tiles(out, "?pick=metadata.delete")[0] == ["metadata.delete"]
    assert [
        text(n) for n in walk(dom(page, "", "filters")) if n["tag"] == "summary"
    ] == ["Benchmarks ▾ All"]
    assert dom(page, "", ":url") == "?"
    assert dom(page, "", ":url", "press=:Overview") == "?view=overview"
    assert [
        text(n)
        for n in walk(dom(page, "?view=overview", "overview"))
        if n["attrs"].get("class") == "label"
    ] == ["metadata.create · creates/s ↑", "metadata.delete · deletes/s ↑"]

    alone = built_page(tmp_path / "alone", a=shared)
    alone_page = (alone / "explorer" / "graphs.html").read_text()
    assert selected_tabs(alone_page) == ["Board"]
    titles, _, line = tiles(alone, "")
    assert titles == ["metadata.create", "metadata.delete"]
    assert line == []

    listed = built_page(
        tmp_path / "listed",
        a=shared,
        b=[target_list(f"l{i}", ["/mnt/a", "/mnt/b"], [0, 1]) for i in range(3)],
    )
    listed_page = (listed / "explorer" / "graphs.html").read_text()
    assert selected_tabs(listed_page) == ["Board"]


@needs_node
def test_two_shared_systems_keep_the_overview_first(tmp_path: Path) -> None:
    """Two shared systems beside a local control open on the Overview with the
    verdict band, KPI row and scoreboard in order."""
    out = built_page(
        tmp_path,
        **{
            name: [
                r.model_copy(
                    update={"target": r.target.model_copy(update={"fs_type": fs_type})}
                )
                for r in repeats(3, "metadata.create", "create", 2, 2, 100)
            ]
            for name, fs_type in (("a", "nfs"), ("b", "lustre"), ("c", "ext4"))
        },
    )
    page = (out / "explorer" / "graphs.html").read_text()
    assert [
        text(n)
        for n in walk(dom(page, "", "tabs"))
        if n["attrs"].get("aria-selected") == "true"
    ] == ["Overview"]
    assert dom(page, "", "families")["children"] == []
    assert dom(page, "", ":url") == "?"
    assert [n["attrs"]["class"] for n in dom(page, "", "overview")["children"]] == [
        "verdict-band",
        "kpis",
        "board",
    ]


@needs_node
def test_featured_benchmarks_hold_fio(tmp_path: Path) -> None:
    """The featured pick includes fio.job and metadata.create. The menu names
    that pick and lists its quick options in order."""
    out = built_page(
        tmp_path,
        **{
            name: [
                *repeats(3, "metadata.create", "create", 1, 1, 100 * scale),
                *repeats(3, "metadata.delete", "delete", 1, 1, 100 * scale),
                *fio(scale),
            ]
            for name, scale in (("a", 1), ("b", 2))
        },
    )
    search = "?view=board&pick=@featured"
    titles, _, _ = tiles(out, search)
    assert titles == ["metadata.create", "fio.job"]
    page = (out / "explorer" / "graphs.html").read_text()
    (menu,) = [
        n
        for n in walk(dom(page, search, "filters"))
        if n["attrs"].get("class") == "pickmenu"
    ]
    summary, panel = menu["children"]
    assert text(summary) == "Benchmarks ▾ Featured benchmarks"
    assert [text(n) for n in walk(panel) if n["tag"] == "button"] == [
        "Only with ≥2 systems",
        "Featured benchmarks",
        "All",
        "Clear",
    ]


@pytest.mark.integration
@needs_node
def test_board_pick_in_the_url_wins(catalog_runs: Path) -> None:
    """The picked tile, then one strip under the grid that lists the 7
    benchmarks left out, each with its systems at 8r·2n. Its catalog_runs pages take
    over 2 s on CI to build, a cost that falls on whichever of their tests runs
    first, so it runs with the integration tests."""
    search = "?view=board&pick=coord.lock&place=8r·2n"
    titles, _, line = tiles(catalog_runs, search)
    assert (titles, line) == (["coord.lock"], [])
    nodes, _ = drawn(catalog_runs, search)
    (tile,) = [n for n in nodes if n["attrs"].get("class") == "leftstrip"]
    assert text(next(n for n in walk(tile) if n["tag"] == "b")) == (
        "Not on this Board · 7"
    )
    items = [text(n) for n in walk(tile) if n["attrs"].get("class") == "leftitem"]
    assert items[:2] == [
        "metadata.create2 of 2 systems at 8r·2n",
        "data.read2 of 2 systems at 8r·2n",
    ]
    assert "checkpoint.torch_save0 of 2 systems at 8r·2n" in items


@pytest.mark.integration
@needs_node
@pytest.mark.parametrize(
    ("benchmark", "spans"),
    [
        ("checkpoint.dcp_save", ["span6", "span6", "span12"]),
        ("metadata.create", ["span12", "span12", "span12"]),
    ],
)
def test_support_row_has_no_empty_slot(
    catalog_runs: Path, benchmark: str, spans: list[str]
) -> None:
    """The last support chart widens to the end of its row. Its catalog_runs pages
    take over 2 s on CI to build, a cost that falls on whichever of their tests runs
    first, so it runs with the integration tests."""
    nodes, _ = drawn(catalog_runs, f"?view=bench&b={benchmark}&place=8r·2n")
    rows = [n for n in nodes if n["attrs"].get("class") == "grid12 support"]
    assert [k["attrs"]["class"] for r in rows for k in r["children"]] == spans


@pytest.mark.integration
def test_every_support_span_has_its_grid_columns(catalog_runs: Path) -> None:
    """A support chart takes 3, 4, or 6 of the Dossier's 12 columns, twice that
    when faceted, and the last chart of a row widens to fill it, so a chart can
    span 3, 4, 6, 8, 9, or 12 columns. The page's CSS gives each span its grid
    columns, so no chart falls back to one column and overlaps the next. Its
    catalog_runs pages take over 2 s on CI to build, a cost that falls on whichever
    of their tests runs first, so it runs with the integration tests."""
    page = (catalog_runs / "explorer" / "graphs.html").read_text()
    rules = [f".span{n}{{grid-column:span {n}}}" for n in (3, 4, 6, 8, 9, 12)]
    assert [r for r in rules if r not in page] == []


@needs_node
def test_a_variant_stands_in_where_the_headline_has_no_cells(tmp_path: Path) -> None:
    """At 8r·2n only `fsync_dir` true ran, on both systems: the scoreboard row is
    that variant, named, with the headline variant under it."""
    runs = {
        n: [
            create(10 * k, 2, 10_000 * k, False),
            create(10 * k + 1, 8, 9_000 * k, True),
        ]
        for n, k in (("a", 2), ("b", 1))
    }
    out = graphs_report(tmp_path, **runs)
    page = (out / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page, re.DOTALL)
    assert found
    board = json.loads(found.group(1))["overview"]["boards"]["8r·2n"]
    (create_row,) = [r for r in board if r["benchmark"] == "metadata.create"]
    assert (create_row["stand_in"], create_row["variant_words"]) == (
        True,
        ["fsync_dir true"],
    )
    assert [v["variant_words"] for v in create_row["variants"]] == [["fsync_dir false"]]
    nodes = list(walk(dom(page, "?place=8r·2n&pick=metadata.create", "overview")))
    heads = [
        text(n) for n in nodes if n["tag"] == "th" and n["attrs"].get("scope") == "row"
    ]
    assert heads == ["▸metadata.create · MD ops/s ↑dir fsync true"]


def test_top_bar_stamps_when_the_records_ran(two_runs: Path) -> None:
    """From b's first start, 10 h after T0, to a's last finish, 23 h after T0 and
    on the next day, so both dates print."""
    page = (two_runs / "explorer" / "graphs.html").read_text()
    found = re.search(r'<span class="stamp">(.*?)</span>', page)
    assert found
    assert found.group(1) == "Evidence 2026-10-01 22:00 – 2026-10-02 11:00 UTC"


@pytest.mark.integration
def test_scoreboard_values_have_three_significant_figures(catalog_runs: Path) -> None:
    """Rates and throughputs print 3 significant figures, as latencies do. Its
    catalog_runs pages take over 2 s on CI to build, a cost that falls on whichever
    of their tests runs first, so it runs with the integration tests."""
    page = (catalog_runs / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page, re.DOTALL)
    assert found
    board = json.loads(found.group(1))["overview"]["boards"]["2r·2n"]
    got = {
        r["benchmark"]: [c["value"] for c in r["cells"]]
        for r in board
        if r["benchmark"] in ("data.read", "metadata.create", "checkpoint.dcp_save")
    }
    assert got == {
        "checkpoint.dcp_save": ["200 ms", "400 ms"],
        "data.read": ["2.68 GB/s", "1.34 GB/s"],
        "metadata.create": ["4k", "2k"],
    }


@needs_node
def test_scoped_scoreboard_cells_show_their_scope_mark(tmp_path: Path) -> None:
    """The stat rate's mark gives its client cache scope, and the import latency's
    mark gives its interpreter start scope. The create rate has no scope, and the
    load's latency max has no mark, since its scope names bytes."""
    out = built_page(
        tmp_path,
        **{
            name: [
                *repeats(3, "metadata.stat", "stat", 2, 2, 1_000 * scale),
                *repeats(3, "metadata.create", "create", 2, 2, 1_000 * scale),
                *repeats(
                    3,
                    "checkpoint.torch_load",
                    "load",
                    2,
                    2,
                    1,
                    duration_ns=200_000_000 // scale,
                    nbytes=MIB,
                    params={"writer": "rank0", "device": "cpu"},
                ),
                *repeats(
                    3,
                    "workflow.python_import",
                    "import",
                    2,
                    2,
                    5,
                    duration_ns=SECOND * scale,
                ),
            ]
            for name, scale in (("a", 1), ("b", 2))
        },
    )
    page = (out / "explorer" / "graphs.html").read_text()
    got: dict[str, list[tuple[str, str, str]]] = {}
    for row in walk(dom(page, "", "overview")):
        if row["tag"] != "tr" or row["attrs"].get("class") != "row":
            continue
        label = next(n for n in walk(row) if n["attrs"].get("class") == "label")
        cells = got.setdefault(text(label).split(" · ", 1)[0], [])
        for cell in row["children"]:
            if cell["tag"] != "td" or "score" not in cell["attrs"]["class"].split():
                continue
            value = next(
                n
                for n in walk(cell)
                if n["tag"] == "span" and n["attrs"].get("class") == "v"
            )
            marks = [
                n
                for n in walk(cell)
                if n["tag"] == "sup" and n["attrs"].get("class") == "scope"
            ]
            if marks:
                (mark,) = marks
                assert value["children"][-1:] == [mark]
                symbol = text(mark)
                cells.append(
                    (
                        text(value).removesuffix(symbol),
                        symbol,
                        mark["attrs"].get("title", ""),
                    )
                )
            else:
                cells.append((text(value), "", ""))
    assert got == {
        "metadata.stat": [
            ("2k", "*", "client cache can serve this rate"),
            ("4k", "*", "client cache can serve this rate"),
        ],
        "metadata.create": [("2k", "", ""), ("4k", "", "")],
        "workflow.python_import": [
            (
                "200 ms",
                "*",
                "interpreter start, module reads may be outside the target",
            ),
            (
                "400 ms",
                "*",
                "interpreter start, module reads may be outside the target",
            ),
        ],
        "checkpoint.torch_load": [("200 ms", "", ""), ("100 ms", "", "")],
    }


def test_held_chips_print_byte_counts_in_iec_units(tmp_path: Path) -> None:
    """A 4 MiB checkpoint reads `target_bytes 4 MiB`, not its byte count."""
    records = [
        r.model_copy(update={"params": {**r.params, "target_bytes": 4 * 2**20}})
        for r in checkpoint(1)
        if r.scenario == "checkpoint.dcp_save"
    ]
    page = (graphs_report(tmp_path, a=records) / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page, re.DOTALL)
    assert found
    (bench,) = json.loads(found.group(1))["benchmarks"]
    assert [p["held_chips"] for p in bench["parts"]] == [["target_bytes 4 MiB"]]


@pytest.mark.parametrize(
    ("writers", "chips"),
    [
        (2, ["writer_placement packed", "writers 2"]),
        ("all", ["writers all"]),
        ("per_node", ["writers per_node"]),
    ],
)
def test_dcp_save_held_chips_show_placement_for_a_writer_count(
    tmp_path: Path, writers: int | str, chips: list[str]
) -> None:
    record = rec(
        "checkpoint.dcp_save",
        "save",
        4,
        2,
        1,
        params={"writers": writers, "writer_placement": "packed"},
    )
    (bench,) = graphs_view(graphs_report(tmp_path, a=[record]))["benchmarks"]
    (part,) = bench["parts"]
    assert part["held_chips"] == chips


@pytest.fixture(scope="module")
def uneven_repeats(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return graphs_report(
        tmp_path_factory.mktemp("uneven-repeats"),
        a=[
            *repeats(3, "metadata.create", "create", 2, 2, 100),
            *repeats(1, "metadata.create", "create", 8, 8, 100),
            *repeats(
                3,
                "metadata.create",
                "create",
                8,
                8,
                100,
                params={"files_per_rank": 100},
            ),
        ],
        b=[
            *repeats(3, "metadata.create", "create", 2, 2, 200),
            *repeats(3, "metadata.create", "create", 8, 8, 200),
        ],
        c=[*repeats(3, "metadata.create", "create", 2, 2, 300)],
    )


@needs_node
@pytest.mark.parametrize(
    ("search", "expected"),
    [
        ("?view=bench&b=metadata.create&place=8r·8n", ["repeats 1–3"]),
        ("?view=bench&b=metadata.create&place=8r·8n&hide=b", ["repeats 1"]),
        (
            "?view=bench&b=metadata.create&place=8r·8n&hide=b&pin:metadata.create:create:files_per_rank=100",
            ["repeats 3"],
        ),
        ("?view=bench&b=metadata.create&place=2r·2n", ["repeats 3"]),
        ("?view=bench&b=metadata.create&place=8r·8n&hide=a&hide=b", []),
    ],
)
def test_dossier_repeats_chip_reads_the_selection(
    uneven_repeats: Path, search: str, expected: list[str]
) -> None:
    """Every system ran three repeats at 2 ranks. At 8 ranks a ran once, and three
    times more at `files_per_rank` 100, b three times, and c not at all. The Dossier
    header gives the repeat counts of the cells that the answer tiles read, the
    shown systems' at the selected placement and held values: with b hidden at 8
    ranks a's one repeat, or with `files_per_rank` held at 100 its three, and no repeats
    chip at 8 ranks with only c shown, where no shown system has a cell."""
    nodes, _ = drawn(uneven_repeats, search, read_url=False)
    header = next(
        n for n in nodes if n["tag"] == "header" and n["attrs"].get("class") == "dhead"
    )
    chips = [
        text(n) for n in walk(header) if "chip" in n["attrs"].get("class", "").split()
    ]
    assert [chip for chip in chips if chip.startswith("repeats ")] == expected


@needs_node
def test_visibility_limits_draw_apart(tmp_path: Path) -> None:
    """Polls of 5 ms each under a 100 ms poll interval and a 1 s timeout: the
    poll line, 20 times the slowest mark, stays on the axis, and the timeout, 200
    times it, would crush the marks, so it is named off scale at the plot's
    right end on its own line of labels."""
    records = [
        r.model_copy(update={"params": {**r.params, "timeout_s": 1}})
        for r in visibility(1)
    ]
    out = graphs_report(tmp_path, a=records)
    nodes, _ = drawn(out, "?view=board&pick=coord.visibility")
    labels = {
        text(n): n["attrs"]["y"]
        for n in nodes
        if n["tag"] == "text"
        and text(n) in ("poll interval 100 ms", "timeout 1 s, off scale →")
    }
    assert labels == {"poll interval 100 ms": "14", "timeout 1 s, off scale →": "28"}


@needs_node
def test_agent_scale_ticks_keep_every_placement(tmp_path: Path) -> None:
    """2, 8, and 32 agents from 2 and 8 ranks at 1 and 4 agents per rank: the
    8-agent tick names both placements, one a line, no tick is thinned, and each
    lane is named at its end with its agents per rank, the 4-per-rank one
    dashed. In the fake DOM's 360 px lead the long tick labels, with agents per
    rank and per node, would touch, so each tick reads its short form. The
    readout and the Board's numbers table give each mark's agents per node."""
    records = [
        r
        for ranks, per in ((2, 1), (2, 4), (8, 1), (8, 4))
        for r in repeats(
            3,
            "agent.session",
            "steady",
            ranks,
            2,
            100,
            params={"agents_per_rank": per, "share": "private"},
        )
    ]
    out = graphs_report(tmp_path, a=records)
    nodes, _ = drawn(out, "?view=bench&b=agent.session")
    inner = first_chart(nodes)
    ticks = [
        [text(n)] + [text(k) for k in n["children"] if "tag" in k]
        for n in inner
        if n["tag"] == "text"
        and n["attrs"].get("text-anchor") == "middle"
        and n["attrs"].get("class") == "ink3"
    ]
    assert [t[1:] for t in ticks] == [["2r·2n"], ["2r·2n", "8r·2n"], ["8r·2n"]]
    assert [t[0].split("2r")[0].split("8r")[0] for t in ticks] == [
        "2 agents",
        "8 agents",
        "32 agents",
    ]
    dashed = [n for n in inner if "alt" in n["attrs"].get("class", "").split()]
    assert [n["attrs"]["class"] for n in dashed] == ["line l1 alt"] * 4
    eight = sorted(
        (n["attrs"]["data-series"], n["attrs"]["data-stat"])
        for n in inner
        if n["attrs"].get("data-x", "").startswith("8 agents")
    )
    assert eight == [
        (f"a · {lane}/rank", stat)
        for lane in (1, 4)
        for stat in ("max", "p50", "p90", "p99")
    ]
    ends = [
        lines_of(n)
        for n in inner
        if n["tag"] == "text" and n["attrs"].get("text-anchor") == "start"
    ]
    assert ends == [
        f"{stat} {lane}/rank"
        for stat in ("p50", "p90", "p99", "max")
        for lane in (1, 4)
    ]
    hits = [n["attrs"]["aria-label"] for n in inner if n["attrs"].get("class") == "hit"]
    assert " · 1 agent/node" in hits[0]
    assert (
        "3 repeats, hollow: raw side files incomplete, no sweep judgment, "
        "8 ranks · 2 nodes · 4 ranks/node · 16 agents/node,"
    ) in hits[-1]
    board, _ = drawn(out, "?view=board")
    (table, *_) = [
        n for top in board for n in walk(top) if n["attrs"].get("class") == "nums"
    ]
    rows = [[text(c) for c in r["children"]] for r in walk(table) if r["tag"] == "tr"]
    assert [r[7:] for r in rows] == [
        ["ranks", "nodes", "ranks/node", "agents/node"]
    ] + [
        ["2", "2", "1", "1"],
        ["8", "2", "4", "4"],
        ["2", "2", "1", "4"],
        ["8", "2", "4", "16"],
    ] * 4


@needs_node
def test_laned_numbers_keep_their_system_when_a_name_matches_a_label(
    tmp_path: Path,
) -> None:
    """The Numbers table names both lanes for each system.
    Hiding the system named a · 1/rank still leaves both of a's lanes."""
    out = graphs_report(
        tmp_path,
        **{
            name: [
                rec(
                    "agent.session",
                    "steady",
                    ranks,
                    2,
                    100,
                    params={"agents_per_rank": per, "share": "private"},
                )
                for ranks, per in ((2, 1), (2, 4), (8, 1), (8, 4))
            ]
            for name in ("a", "a · 1/rank")
        },
    )
    page = (out / "explorer" / "graphs.html").read_text()

    def labels(*, hide: str = "") -> list[str]:
        search = urlencode({"view": "board", "pick": "agent.session", "hide": hide})
        nodes = walk(dom(page, f"?{search}", "families"))
        (table,) = [n for n in nodes if n["attrs"].get("class") == "nums"]
        return [text(n["children"][0]) for n in walk(table) if n["tag"] == "tr"][1:]

    assert labels() == [
        f"{system} · {lane}/rank · p50"
        for system in ("a", "a · 1/rank")
        for lane in (1, 4)
        for _ in (2, 8)
    ]
    assert labels(hide="a · 1/rank") == [
        f"a · {lane}/rank · {stat}"
        for stat in ("p50", "p90", "p99", "max")
        for lane in (1, 4)
        for _ in (2, 8)
    ]


@needs_node
def test_board_numbers_list_the_marks_the_tile_draws(two_runs: Path) -> None:
    """A tile draws the No dir fsync column, 2 systems at 2 placements, so its
    Numbers table has those 4 rows and none of the Dir fsync column's."""
    nodes, _ = drawn(two_runs, "?view=board")
    (tile, *_) = [n for n in nodes if n["attrs"].get("class") == "tile"]
    inner = list(walk(tile))
    marks = [n for n in inner if "data-pin" in n["attrs"] and n["tag"] != "tr"]
    (table,) = [n for n in inner if n["attrs"].get("class") == "nums"]
    rows = [text(r) for r in walk(table) if r["tag"] == "tr"][1:]
    assert len(marks) == len(rows) == 4
    assert all("false" in r for r in rows)


@needs_node
def test_paced_list_answers_with_its_response_p99(tmp_path: Path) -> None:
    """The paced part's lead is the response ladder, so its answer tiles give the
    response p99, 1.5 ms and 3 ms, not the listings/s of the unpaced part, and
    its claim compares that p99, whose ranges overlap."""
    out = replicate(graphs_report(tmp_path, a=metadata_more(2), b=metadata_more(1)))
    nodes, _ = drawn(out, "?view=bench&b=metadata.list&place=2r·2n")
    answers = [text(n).strip() for n in nodes if n["attrs"].get("class") == "answer"]
    assert [a[:9] for a in answers[-2:]] == ["ap99 1.5 ", "bp99 3 ms"]
    claims = [text(n) for n in nodes if n["attrs"].get("class") == "claim"]
    assert claims[-1] == (
        "No lead on p99 at 2r·2n: the min-max ranges of a and b overlap"
    )


def graphs_view(out: Path) -> dict[str, Any]:
    found = re.search(
        r'id="graphs-view">(.*?)</script>',
        (out / "explorer" / "graphs.html").read_text(),
    )
    assert found
    return dict(json.loads(found.group(1)))


def test_variant_values_with_part_separators_keep_their_own_cards(
    tmp_path: Path,
) -> None:
    """Four create cells have distinct ids. One reads like appended variant
    words in its `suffix` value and another in its `path` value. The fourth path
    copies the escaped path field `a%20·%20suffix%20b` from the look-alike path's
    id. The Board keeps four cards and the ordinary card's id."""
    view = graphs_view(
        graphs_report(
            tmp_path,
            a=[
                rec(
                    "metadata.create",
                    "create",
                    1,
                    1,
                    100,
                    params={"path": path, "suffix": suffix},
                )
                for path, suffix in (
                    ("a", "b · suffix c"),
                    ("a · suffix b", "c"),
                    ("ordinary", "plain"),
                    ("a%20·%20suffix%20b", "c"),
                )
            ],
        )
    )
    (bench,) = view["benchmarks"]
    assert {p["id"]: (p["words"], len(p["numbers"])) for p in bench["parts"]} == {
        "create · path a · suffix b%20·%20suffix%20c": (
            ["create", "path a", "suffix b · suffix c"],
            1,
        ),
        "create · path a%20·%20suffix%20b · suffix c": (
            ["create", "path a · suffix b", "suffix c"],
            1,
        ),
        "create · path ordinary · suffix plain": (
            ["create", "path ordinary", "suffix plain"],
            1,
        ),
        "create · path a%2520·%2520suffix%2520b · suffix c": (
            ["create", "path a%20·%20suffix%20b", "suffix c"],
            1,
        ),
    }


@needs_node
def test_fio_job_name_reads_whole_in_the_dossier_and_board(tmp_path: Path) -> None:
    """The Dossier keeps both fio job names whole.
    The Board names the second job when both systems ran only that job at 2 ranks."""
    out = graphs_report(
        tmp_path,
        **{
            name: [
                rec("fio.job", "read", ranks, 1, 100, nbytes=MIB, params={"job": job})
                for ranks, job in (
                    (1, "/basic.fio"),
                    (2, "/trial · duration_s 42.fio"),
                )
            ]
            for name in ("a", "b")
        },
    )
    page = (out / "explorer" / "graphs.html").read_text()
    dossier = walk(dom(page, "?view=bench&b=fio.job", "families"))
    assert [text(n) for n in dossier if n["tag"] == "h1"] == [
        "fio.job · basic.fio",
        "fio.job · trial · duration_s 42.fio",
    ]
    board = walk(dom(page, "?view=board&pick=fio.job&place=2r·1n", "families"))
    assert [text(n) for n in board if n["attrs"].get("class") == "chip standin"] == [
        "trial · duration_s 42.fio"
    ]


def _fio_section_record(
    section: str,
    ranks: int,
    p50: int,
    p90: int,
    p99: int,
    *,
    mib: bool = False,
    job: str = "/jobs/deep-queue.fio",
) -> RunRecord:
    """One fio section with one rank per node and the given percentiles."""
    ops = 10_000 if mib else 1_000
    record = rec(
        "fio.job",
        section,
        ranks,
        ranks,
        ops,
        nbytes=ops * (MIB if mib else 4096),
        params={"job": job},
    )
    doc = record.model_dump(mode="json", by_alias=True)
    doc["scenario_version"] = 9
    phase = doc["phases"][0]
    bound = p99 == FIO_TOP_BIN_EDGE_NS
    phase["latency"].update(
        n=phase["ops"],
        min_ns=SECOND // 100,
        mean_ns=float(p50),
        method="fio_histogram",
        relative_error=1 / 64,
        histogram=None,
        p50_ns=p50,
        p90_ns=p90,
        p99_ns=p99,
        p999_ns=p99,
        max_ns=40 * SECOND if bound else p99 + SECOND,
        open_from_ns=FIO_TOP_BIN_EDGE_NS if bound else None,
    )
    return RunRecord.model_validate(doc)


def _fio_section_bound_records(
    case: str, *, job: str = "/jobs/deep-queue.fio"
) -> list[RunRecord]:
    """Three write-iops repeats at 2r·2n and three at 4r·4n, with the p99s of
    `case`."""
    edge = FIO_TOP_BIN_EDGE_NS
    at_two, at_four = {
        "last": ([10 * SECOND] * 3, [edge] * 3),
        "first": ([edge] * 3, [15 * SECOND] * 3),
        "mixed": ([10 * SECOND] * 3, [10 * SECOND, edge, edge]),
        "max": ([10 * SECOND] * 3, [10 * SECOND, 10 * SECOND, edge]),
    }[case]
    return [
        _fio_section_record("write-iops", 2, SECOND, 5 * SECOND, p, job=job)
        for p in at_two
    ] + [
        _fio_section_record("write-iops", 4, 2 * SECOND, 8 * SECOND, p, job=job)
        for p in at_four
    ]


def _chart_section(nodes: list[dict[str, Any]], title: str) -> list[dict[str, Any]]:
    """The nodes under the figure headed `title`."""
    [figure] = [
        n
        for n in nodes
        if n["tag"] == "figure"
        and any(
            k["tag"] == "div"
            and any(h["tag"] == "h4" and text(h) == title for h in k["children"])
            for k in n["children"]
        )
    ]
    return list(walk(figure))


@needs_node
def test_fio_latency_ladder_names_top_bin_bounds(tmp_path: Path) -> None:
    doc = fio_top_bin_doc()
    doc["params"]["job"] = "full"
    record = RunRecord.model_validate(doc)
    out = graphs_report(tmp_path, a=[record])
    nodes, _ = drawn(out, "?view=bench&b=fio.job", read_url=False)
    titles = [text(n) for n in nodes if n["tag"] == "title"]
    bound_note = "p50, p90, and p99 at least 17.0 s, in fio's open top latency bin"
    assert any(
        "p99: at least 17.0 s, at least 17.0 s to at least 17.0 s" in t for t in titles
    )
    assert any(n["tag"] == "text" and lines_of(n) == bound_note for n in nodes)
    assert any(
        n["tag"] == "tr"
        and [text(c) for c in n["children"]].count("at least 17.0 s") == 3
        for n in nodes
    )
    [table] = [
        n
        for n in nodes
        if n["attrs"].get("class") == "nums"
        and any(text(c) == "section" for c in n["children"][0]["children"])
    ]
    header = [text(c) for c in table["children"][0]["children"]]
    section = header.index("section")
    [read] = [
        r["children"]
        for r in walk(table)
        if r["tag"] == "tr"
        and "data-pin" in r["attrs"]
        and text(r["children"][section]) == "read-and-write-80 read"
    ]
    assert [text(read[header.index(p)]) for p in ("p50", "p99")] == [
        "at least 17.0 s",
        "at least 17.0 s",
    ]


@needs_node
@pytest.mark.parametrize(
    ("case", "rows", "readout", "change"),
    [
        (
            "last",
            {"2": ["10 s", "10 s", "10 s"], "4": ["at least 17.0 s"] * 3},
            "at least 17.0 s a · p99 (at least 17.0 s to at least 17.0 s, 3 repeats",
            "a p50 ×2 · p90 ×1.6 · 2 to 4 nodes at 1 rank/node · flat is ideal",
        ),
        (
            "first",
            {"2": ["at least 17.0 s"] * 3, "4": ["15 s", "15 s", "15 s"]},
            "15 s a · p99 (15 s to 15 s, 3 repeats",
            "a p50 ×2 · p90 ×1.6 · 2 to 4 nodes at 1 rank/node · flat is ideal",
        ),
        (
            "mixed",
            {
                "2": ["10 s", "10 s", "10 s"],
                "4": ["at least 17.0 s", "10 s", "at least 17.0 s"],
            },
            "at least 17.0 s a · p99 (10 s to at least 17.0 s, 3 repeats",
            "a p50 ×2 · p90 ×1.6 · 2 to 4 nodes at 1 rank/node · flat is ideal",
        ),
        (
            "max",
            {"2": ["10 s"] * 3, "4": ["10 s", "10 s", "at least 17.0 s"]},
            "10 s a · p99 (10 s to at least 17.0 s, 3 repeats",
            (
                "a p50 ×2 · p90 ×1.6 · p99 ×1 · "
                "2 to 4 nodes at 1 rank/node · flat is ideal"
            ),
        ),
    ],
)
def test_fio_section_latency_reads_top_bin_bounds(
    tmp_path: Path, case: str, rows: dict[str, list[str]], readout: str, change: str
) -> None:
    """A fio p99 in the open top bin reads `at least 17.0 s` in the Section latency
    Numbers rows and readouts and gives no change ratio when it is the median. No
    table cell, svg title, or aria-label on the page prints a bare `17 s` or
    `17.0 s` outside `at least 17.0 s`."""
    out = graphs_report(tmp_path, a=_fio_section_bound_records(case))
    nodes, _ = drawn(out, "?view=bench&b=fio.job&place=4r·4n", read_url=False)
    section = _chart_section(nodes, "Section latency")
    [table] = [n for n in section if n["tag"] == "table"]
    body = {
        text(r["children"][1]).split(" ")[0]: [text(c) for c in r["children"][2:5]]
        for r in table["children"][1:]
        if text(r["children"][0]).endswith("· p99")
    }
    assert body == rows
    labels = [n["attrs"].get("aria-label", "") for n in section if n["tag"] == "rect"]
    assert any(readout in label for label in labels), labels
    assert [
        " ".join(text(n).split())
        for n in section
        if n["attrs"].get("class") == "slopes"
    ] == [change]
    page_words = [text(n) for n in nodes if n["tag"] in ("td", "title")] + [
        n["attrs"]["aria-label"] for n in nodes if "aria-label" in n["attrs"]
    ]
    exact = re.compile(r"(?<![\w.])17(?:\.0)? s\b")
    assert [
        w for w in page_words if exact.search(w.replace("at least 17.0 s", ""))
    ] == []


@needs_node
@pytest.mark.parametrize(
    ("bench", "title", "readout", "change"),
    [
        pytest.param(
            "fio.job",
            "Section throughput",
            "41.9 GB/s a (41.9 GB/s to 41.9 GB/s, 3 repeats",
            "a ×2 of ideal ×2 · 100% efficiency · 2 to 4 nodes at 1 rank/node",
            id="fio-rate-above-edge",
        ),
        pytest.param(
            "workflow.copy_tree",
            "Copy latency",
            "20 s a · p50 (20 s to 20 s, 3 repeats",
            "a p50 ×1 · 2 to 4 nodes at 1 rank/node · flat is ideal",
            id="exact-latency-above-edge",
        ),
    ],
)
def test_values_above_the_edge_without_a_bound_stay_exact(
    tmp_path: Path, bench: str, title: str, readout: str, change: str
) -> None:
    """A fio rate whose cell has a p99 in the open top bin, and an exact 20 s copy
    latency, read as exact values and keep their change ratios."""
    if bench == "fio.job":
        records = [
            _fio_section_record(
                "read-throughput", 2, SECOND, 5 * SECOND, 10 * SECOND, mib=True
            )
            for _ in range(3)
        ] + [
            _fio_section_record(
                "read-throughput",
                4,
                2 * SECOND,
                8 * SECOND,
                FIO_TOP_BIN_EDGE_NS,
                mib=True,
            )
            for _ in range(3)
        ]
    else:
        records = [
            rec(
                "workflow.copy_tree",
                "copy",
                ranks,
                ranks,
                1,
                duration_ns=20 * SECOND,
                params={"method": "copy_file_range"},
            )
            for ranks in (2, 4)
            for _ in range(3)
        ]
    out = graphs_report(tmp_path, a=records)
    nodes, _ = drawn(out, f"?view=bench&b={bench}&place=4r·4n", read_url=False)
    section = _chart_section(nodes, title)
    labels = [n["attrs"].get("aria-label", "") for n in section if n["tag"] == "rect"]
    assert any(readout in label for label in labels), labels
    assert [
        " ".join(text(n).split())
        for n in section
        if n["attrs"].get("class") == "slopes"
    ] == [change]


@needs_node
@pytest.mark.parametrize(
    ("case", "value", "interval"),
    [
        ("last", "at least 17.0 s", "at least 17.0 s–at least 17.0 s"),
        ("mixed", "at least 17.0 s", "10 s–at least 17.0 s"),
        ("max", "10 s", "10 s–at least 17.0 s"),
    ],
)
def test_fio_ladder_lead_reads_a_top_bin_p99_as_a_bound(
    tmp_path: Path,
    case: str,
    value: str,
    interval: str,
) -> None:
    """A fio ladder lead's answer tile and Dossier value column read a median p99 in
    the open top bin as `at least 17.0 s`. The tile's range and the min–max column
    read the min and the max against the edge each on its own, so an exact median
    stays exact beside a max at the edge. fio.job leads with latency when every cell
    of a part has the scope `packaged tiny job is a smoke test`, so the records run
    the packaged tiny job."""
    out = graphs_report(tmp_path, a=_fio_section_bound_records(case, job="tiny"))
    for place, tile, row in (
        (
            "4r·4n",
            [" a", f"p99 {value}", f"{interval} · 3 repeats · 4r·4n", ""],
            ["a", "4r·4n", value, interval, "2 s", "8 s", "3", ""],
        ),
        (
            "2r·2n",
            [" a", "p99 10 s", "10–10 s · 3 repeats · 2r·2n", ""],
            ["a", "2r·2n", "10 s", "10–10 s", "1 s", "5 s", "3", ""],
        ),
    ):
        nodes, _ = drawn(out, f"?view=bench&b=fio.job&place={place}", read_url=False)
        [answer] = [n for n in nodes if n["attrs"].get("class") == "answer"]
        assert [text(c) for c in answer["children"]] == tile
        table = next(n for n in nodes if n["attrs"].get("class") == "nums")
        header, data_row = table["children"][:2]
        assert [text(c) for c in header["children"]] == [
            "system",
            "scale",
            "value (p99)",
            "min–max",
            "p50",
            "p90",
            "repeats",
            "caveats",
        ]
        assert [text(c) for c in data_row["children"]] == row


@needs_node
@pytest.mark.parametrize(
    ("p99s_a", "p99s_b", "claims", "ratios"),
    [
        pytest.param(
            [FIO_TOP_BIN_EDGE_NS] * 3,
            [10 * SECOND] * 3,
            ["b leads p99 at 4r·4n: 10 s vs at least 17.0 s"],
            [],
            id="edge",
        ),
        pytest.param(
            [15 * SECOND] * 3,
            [10 * SECOND] * 3,
            ["b leads p99 at 4r·4n: 10 s vs 15 s"],
            ["b 1.5× faster than a"],
            id="exact",
        ),
        pytest.param(
            [15 * SECOND] * 3,
            [FIO_TOP_BIN_EDGE_NS] * 3,
            ["a leads p99 at 4r·4n: 15 s vs at least 17.0 s"],
            [],
            id="edge-b",
        ),
        pytest.param(
            [10 * SECOND, 10 * SECOND, FIO_TOP_BIN_EDGE_NS],
            [12 * SECOND] * 3,
            ["No lead on p99 at 4r·4n: the min-max ranges of a and b overlap"],
            ["a / b median ratio 0.833 · ranges overlap"],
            id="max",
        ),
    ],
)
def test_fio_ladder_lead_compares_p99_bounds(
    tmp_path: Path,
    p99s_a: list[int],
    p99s_b: list[int],
    claims: list[str],
    ratios: list[str],
) -> None:
    """A top-bin median p99 of either system reads as a bound in the lead claim and
    gives no pair phrase. A median below the edge keeps its pair phrase ratio when
    its max is at the edge."""

    def records(last_p99s: list[int]) -> list[RunRecord]:
        return [
            _fio_section_record("write-iops", ranks, p50, p90, p99, job="tiny")
            for ranks, p50, p90, p99s in (
                (2, SECOND, 5 * SECOND, [10 * SECOND] * 3),
                (4, 2 * SECOND, 8 * SECOND, last_p99s),
            )
            for p99 in p99s
        ]

    out = replicate(graphs_report(tmp_path, a=records(p99s_a), b=records(p99s_b)))
    nodes, _ = drawn(out, "?view=bench&b=fio.job&place=4r·4n", read_url=False)
    assert [
        text(n) for n in nodes if "claim" in n["attrs"].get("class", "").split()
    ] == claims
    assert [text(n) for n in nodes if n["attrs"].get("class") == "note ratio"] == ratios


@needs_node
def test_equal_ratio_range_prints_both_ends(tmp_path: Path) -> None:
    """The answer tile and the Dossier min–max column print both ends of a range of
    two equal ratios, as `×1–×1`, and print the unit of a range of two equal rates
    once, as `105–105 MB/s`, and the scoreboard prints that rate through `_scaled`,
    whose docstring gives it as its example."""
    fio_params = {"job": "match-direct"}
    out = graphs_report(
        tmp_path,
        a=[
            rec(
                "fio.job", "read-1m", 1, 1, 100, nbytes=100 * MIB, params=fio_params
            ).model_copy(update={"io_mode": "direct"}),
            rec(
                "fio.job", "read-4k", 2, 2, 1000, nbytes=1000 * 4096, params=fio_params
            ).model_copy(update={"io_mode": "direct"}),
            rec(
                "data.read",
                "read-4096",
                2,
                2,
                1000,
                nbytes=1000 * 4096,
                params={"file_size": [4096], "io_mode": "direct"},
            ),
        ],
    )
    for place, tile, row in (
        (
            "2r·2n",
            [" a", "×1", "×1–×1 · 1 repeat · 2r·2n · section read-4k", ""],
            ["a", "read-4k", "2r·2n", "×1", "×1–×1", "1 ms", "1 ms", "1 ms", "1", ""],
        ),
        (
            "1r·1n",
            [" a", "105 MB/s", "105–105 MB/s · 1 repeat · 1r·1n · section read-1m", ""],
            [
                "a",
                "read-1m",
                "1r·1n",
                "105 MB/s",
                "105–105 MB/s",
                "105 MB/s",
                "10 ms",
                "10 ms",
                "10 ms",
                "1",
                "",
            ],
        ),
    ):
        nodes, _ = drawn(out, f"?view=bench&b=fio.job&place={place}", read_url=False)
        [answer] = [n for n in nodes if n["attrs"].get("class") == "answer"]
        assert [text(c) for c in answer["children"]] == tile
        table = next(n for n in nodes if n["attrs"].get("class") == "nums")
        assert [text(c) for c in table["children"][1]["children"]] == row
    board = graphs_view(out)["overview"]["boards"]["1r·1n"]
    (fio_row,) = [r for r in board if r["benchmark"] == "fio.job"]
    assert [cell["value"] for cell in fio_row["cells"]] == ["105 MB/s"]
    doc = " ".join((overview._scaled.__doc__ or "").split())
    assert "104,857,600 B/s `105 MB/s`" in doc


@needs_node
@pytest.mark.parametrize(
    ("pool", "cohort", "ops"),
    [("", "median repeat", "1,000"), ("&pool=1", "pooled 3 repeats", "3,000")],
    ids=["repeat", "pooled"],
)
@pytest.mark.parametrize(
    "part", ["numbers", "main", "tail", "mark", "tail-mark", "tail-mark-sparse"]
)
def test_drawer_cdf_shows_fio_open_bucket(
    tmp_path: Path, pool: str, cohort: str, ops: str, part: str
) -> None:
    out = graphs_report(
        tmp_path, a=fio_open_cdf_repeats(sparse_tail=part == "tail-mark-sparse")
    )
    page = (out / "explorer" / "graphs.html").read_text()
    view = json.loads(page.split('id="graphs-view">', 1)[1].split("</script>", 1)[0])
    [pin] = [
        k for k, s in view["series_data"].items() if s["population_key"][3] == "all"
    ]
    drawer = dom(page, f"?drawer=open&pin={pin}{pool}", "drawer")
    figure = next(n for n in walk(drawer) if n["tag"] == "figure")
    if part == "numbers":
        [table] = [n for n in walk(figure) if n["attrs"].get("class") == "nums"]
        row = [text(td) for td in table["children"][-1]["children"]]
        assert row == ["a", cohort, "above 16.9 s", ops, "100%"]
    else:
        main, tail = [n for n in figure["children"] if n["tag"] == "svg"]
        if part == "main":
            assert fio_cdf_path(main) == [
                (1_032_191, 0),
                (1_032_191, 0.9),
                (4_128_767, 0.9),
                (4_128_767, 0.98),
                (16_911_433_728, 0.98),
            ]
        elif part == "tail":
            assert fio_cdf_path(tail, 0.99) == [
                (1_032_191, 0.99),
                (1_032_191, 0.99),
                (4_128_767, 0.99),
                (4_128_767, 0.99),
                (16_911_433_728, 0.99),
            ]
        else:
            chart = main if part == "mark" else tail
            assert [
                (n["attrs"]["class"], text(n["children"][0]))
                for n in chart["children"]
                if n["attrs"].get("class", "").startswith("hollow ")
            ] == {
                "mark": [("hollow l1", "a: 2% above 16.9 s")],
                "tail-mark": [],
                "tail-mark-sparse": [("hollow l1", "a: 0.8% above 16.9 s")],
            }[part]


def test_fio_cards_keep_each_job_path_and_section_coordinate(tmp_path: Path) -> None:
    """Two fio jobs named `tiny` share a section name but get separate cards.
    A third keeps its last path name. The read row of the mixed section `x` and
    the plain sections `x read` and `x · tail` keep their own coordinates.
    The `/direct/tiny` records hold io_mode direct, so its read-1m section gets
    a ratio chart from that field, not from the directory's name."""
    view = graphs_view(
        graphs_report(
            tmp_path,
            a=[
                mixed_fio("x", "x read", "x · tail", "read-1m", job="/direct/tiny"),
                rec(
                    "data.read",
                    "read-1048576",
                    1,
                    1,
                    100,
                    nbytes=100 * MIB,
                    params={"file_size": [MIB], "io_mode": "direct"},
                ),
            ],
            b=[mixed_fio("x", job="/two/tiny", run_id="other")],
            c=[mixed_fio("regular", job="/three/fast", run_id="regular")],
        )
    )
    (bench,) = [b for b in view["benchmarks"] if b["name"] == "fio.job"]
    assert {
        p["id"]: (p["words"], sorted(n["params"]["section"] for n in p["numbers"]))
        for p in bench["parts"]
    } == {
        "/direct/tiny": (
            ["/direct/tiny"],
            ["read-1m", "x read", "x write", "x%20read", "x%20·%20tail"],
        ),
        "/two/tiny": (["/two/tiny"], ["x read", "x write"]),
        "fast": (["fast"], ["regular read", "regular write"]),
    }
    assert "fio.job:/direct/tiny:ratio:data_over_fio" in {
        drawn["spec"]["id"]
        for p in bench["parts"]
        for drawn in [p["lead"], *p["support"]]
    }


def test_fio_card_keeps_sections_and_pin_labels_for_each_victim_pass(
    tmp_path: Path,
) -> None:
    """One mixed fio section keeps both directions of each victim pass."""
    record = RunRecord.model_validate_json(FIO.read_text())
    (mixed,) = record.phases
    record = record.model_copy(
        update={
            "phases": [
                mixed.model_copy(update={"role": "victim", "pass_": pass_})
                for pass_ in ("quiet_pre", "contended", "quiet_post")
            ]
        }
    )
    view = graphs_view(graphs_report(tmp_path, a=[record]))
    (bench,) = view["benchmarks"]
    (card,) = bench["parts"]
    assert sorted(
        (n["params"]["section"], view["pins"][n["pin"]]["label"])
        for n in card["numbers"]
    ) == [
        (
            "read-and-write-80 victim contended read",
            "a · fio.job read-and-write-80 victim contended read · 1r·1n",
        ),
        (
            "read-and-write-80 victim contended write",
            "a · fio.job read-and-write-80 victim contended write · 1r·1n",
        ),
        (
            "read-and-write-80 victim quiet_post read",
            "a · fio.job read-and-write-80 victim quiet_post read · 1r·1n",
        ),
        (
            "read-and-write-80 victim quiet_post write",
            "a · fio.job read-and-write-80 victim quiet_post write · 1r·1n",
        ),
        (
            "read-and-write-80 victim quiet_pre read",
            "a · fio.job read-and-write-80 victim quiet_pre read · 1r·1n",
        ),
        (
            "read-and-write-80 victim quiet_pre write",
            "a · fio.job read-and-write-80 victim quiet_pre write · 1r·1n",
        ),
    ]


def test_board_writer_ladders_read_latency_not_poll_time(tmp_path: Path) -> None:
    """A writer's race-publish part times one publish, and a held writer's append
    part one write with its flush, so each ladder reads latency under its own
    caption, with none of the poll limits that the visibility ladder of the same
    records draws."""
    params = {
        "poll_interval_ms": 100,
        "timeout_s": 90,
        "writer_fd": "held",
        "publish": "append",
        "flush": "fsync",
    }
    records = [
        r
        for phase in ("visibility", "race-publish", "append")
        for r in repeats(3, "swarm.board", phase, 2, 2, 20, params=params)
    ]
    (b,) = graphs_view(graphs_report(tmp_path, a=records))["benchmarks"]
    leads = {p["id"]: p["lead"] for p in b["parts"]}
    visibility, race_publish, append = (
        leads["visibility"],
        leads["race-publish"],
        leads["append"],
    )
    assert [r["label"] for r in visibility["spec"]["refs"]] == [
        "poll interval 100 ms",
        "timeout 90 s",
    ]
    assert race_publish["spec"]["refs"] == []
    assert race_publish["caption"] == "one publish while readers poll"
    assert append["spec"]["title"].startswith("Append latency · one writer's append")
    assert append["spec"]["refs"] == []
    assert append["caption"] == "one append with its flush, readers idle"


def test_board_append_ladder_has_a_panel_per_flush(tmp_path: Path) -> None:
    """A held writer's append cost depends on its flush, so the append ladder of
    one system's runs at flush none and fdatasync draws a panel per flush with
    one row each, not a flush picker that shows one at a time."""
    records = [
        r
        for flush in ("none", "fdatasync")
        for r in repeats(
            3,
            "swarm.board",
            "append",
            2,
            2,
            20,
            params={"writer_fd": "held", "publish": "append", "flush": flush},
        )
    ]
    (b,) = graphs_view(graphs_report(tmp_path, a=records))["benchmarks"]
    (append,) = [p["lead"]["spec"] for p in b["parts"] if p["id"] == "append"]
    assert [(r["panel"], r["label"]) for r in append["rows"]] == [
        ("fdatasync", "a"),
        ("none", "a"),
    ]
    assert append["held"] == []


@needs_node
def test_board_numbers_give_every_rung_the_ladder_draws(tmp_path: Path) -> None:
    """A 44-op swarm.board ladder draws p50, p90, and max of one cell, so its
    numbers table row, the same pin, has a column for each with the ladder's
    values, the p50 its value column, as the card reads the p50, and p99 reads
    n/a at 44 ops. That is the whole of the drawn row's note, so no note row
    repeats it, and the head of each column of numbers is right-aligned."""
    out = graphs_report(tmp_path, a=board(44))
    nodes, _ = drawn(out, "?view=bench&b=swarm.board")
    (table, *_) = [n for n in nodes if n["attrs"].get("class") == "nums"]
    trs = [r for r in walk(table) if r["tag"] == "tr"]
    head, row = [[text(c) for c in r["children"]] for r in trs]
    assert [
        text(c) for c in trs[0]["children"] if c["attrs"].get("class") == "num"
    ] == [
        "scale",
        "value (p50)",
        "min–max",
        "p90",
        "max",
        "repeats",
    ]
    pin = trs[1]["attrs"]["data-pin"]
    rungs = [
        (n["attrs"]["data-stat"], n["attrs"]["data-pin"])
        for n in first_chart(nodes)
        if "data-stat" in n["attrs"]
    ]
    assert rungs == [("p50", pin), ("p90", pin), ("max", pin)]
    got = dict(zip(head, row, strict=True))
    assert [got[k] for k in ("value (p50)", "p90", "p99", "max")] == [
        "1 ms",
        "3 ms",
        "n/a · 44 ops",
        "9 ms",
    ]
    (legend, *_) = [
        text(n)
        for n in nodes
        if n["attrs"].get("class") == "note" and "each the median over" in text(n)
    ]
    assert legend == "p50 ● · p90 ◆ · max ✕, each the median over repeats"
    stats = {h.removeprefix("value (").removesuffix(")") for h in head}
    assert {g.split()[0] for g in legend.split(",")[0].split(" · ")} <= stats


@needs_node
def test_lead_numbers_count_one_op(tmp_path: Path) -> None:
    """Each swarm.checkout repeat forks once on 1 rank, under the 2 ops a p50
    needs, so the lead's numbers table reads `p50 n/a · 1 op` for the value,
    the p50, never `1 ops`."""
    out = graphs_report(tmp_path, a=repeats(3, "swarm.checkout", "fork", 1, 1, 1))
    nodes, _ = drawn(out, "?view=bench&b=swarm.checkout&place=1r·1n")
    (table, *_) = [n for n in nodes if n["attrs"].get("class") == "nums"]
    head, row = [[text(c) for c in tr["children"]] for tr in table["children"]][:2]
    assert (
        dict(zip(head, row, strict=True))["value (p50)"] == "p50, p90, p99 n/a · 1 op"
    )


@needs_node
def test_strip_note_wraps_its_population_inside_the_chart(tmp_path: Path) -> None:
    """A strip row's note breaks at each separator that would overrun its
    column, so `10 rank observations: 2 ranks × 5 repeats` stays whole."""
    records = repeats(
        5,
        "workflow.conda",
        "install",
        2,
        2,
        1,
        duration_ns=10 * SECOND,
        params={"spec": "spec.txt", "events": 1},
    )
    nodes, _ = drawn(graphs_report(tmp_path, a=records), "?view=bench&b=workflow.conda")
    (note,) = [n for n in nodes if n["tag"] == "text" and "repeats" in text(n)]
    lines = [note["text"], *(text(k) for k in note["children"])]
    assert lines == [
        "median 10.0 s",
        "10 rank observations:",
        "2 ranks × 5 repeats",
    ]


def side(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The nodes of the first Dossier side panel."""
    (box, *_) = [n for n in nodes if n["attrs"].get("class") == "span4 side"]
    return list(walk(box))


@needs_node
def test_selected_spread_cell_answers_at_its_placement(tmp_path: Path) -> None:
    """One system's p99 list latency is 62,500 ns at 8r·2n (Pack) and
    44,444 ns at 8r·8n (Spread). At 8r·8n the claim, answer tile, pin, and
    coverage line all read the 8r·8n cell, and the Spread panel leads."""
    out = list_cells(
        tmp_path,
        {
            "fs": [
                (2, 2, 128, 25_000, 10**9),
                (8, 2, 128, 16_000, 10**9),
                (8, 8, 128, 22_500, 10**9),
            ]
        },
    )
    v = graphs_view(out)
    assert v["overview"]["default"] == "8r·8n"
    (part,) = next(b for b in v["benchmarks"] if b["name"] == "metadata.list")["parts"]
    pins = {n["place"]: n["pin"] for n in part["numbers"]}
    nodes, _ = drawn(out, "?view=bench&b=metadata.list&place=8r·8n")
    panel = side(nodes)
    (tile,) = [n for n in panel if n["attrs"].get("class") == "answer"]
    assert float(tile["attrs"]["data-median"]) == 44444
    assert text(tile).strip().startswith("fsp99 44.4 µs")
    assert {n["attrs"]["data-pin"] for n in walk(tile) if "data-pin" in n["attrs"]} == {
        pins["8r·8n"]
    }
    (side_chart,) = [n for n in panel if n["attrs"].get("class") == "fig"]
    assert {
        n["attrs"]["data-pin"] for n in walk(side_chart) if "data-pin" in n["attrs"]
    } == {
        pins["2r·2n"],
        pins["8r·2n"],
    }
    claims = [text(n) for n in panel if n["attrs"].get("class") == "claim"]
    assert claims == ["1 of 1 systems have this cell at 8r·8n"]
    lead = first_chart(nodes)
    assert next(text(n) for n in lead if n["tag"] == "h4") == "List latency"
    notes = [text(n) for n in lead if n["attrs"].get("class") == "note"]
    assert "1 of 1 selected system has this cell at 8r·8n" in notes
    ticks = {n["attrs"]["data-x"] for n in lead if "data-x" in n["attrs"]}
    assert "8 nodes · 8 ranks" in ticks
    pack, _ = drawn(out, "?view=bench&b=metadata.list&place=8r·2n")
    (tile,) = [n for n in side(pack) if n["attrs"].get("class") == "answer"]
    assert float(tile["attrs"]["data-median"]) == 62500


@needs_node
def test_support_coverage_counts_the_systems_it_draws_at_the_placement(
    tmp_path: Path,
) -> None:
    """a lists at 8r·2n and 8r·8n, b at 8r·2n only. The selected latency
    panel leads with coverage of the pick, and the other gives its own.
    At 8r·8n the panel draws a's p99 of 44,444 ns, and at 8r·2n it draws
    a's 62,500 ns and b's 50,000 ns."""
    rows = {
        "a": [(8, 2, 128, 16_000, 10**9), (8, 8, 128, 22_500, 10**9)],
        "b": [(8, 2, 128, 20000, 10**9)],
    }
    out = list_cells(tmp_path, rows)

    nodes, _ = drawn(out, "?view=bench&b=metadata.list&place=8r·8n")
    figures = [
        list(walk(n))
        for n in nodes
        if n["attrs"].get("class") == "fig"
        and any(text(h) == "List latency" for h in walk(n) if h["tag"] == "h4")
    ]
    assert [
        (
            {n["attrs"]["data-x"] for n in fig if "data-stat" in n["attrs"]},
            {n["attrs"]["data-series"] for n in fig if "data-stat" in n["attrs"]},
            [text(n) for n in fig if n["tag"] == "p" and "this cell" in text(n)],
        )
        for fig in figures
    ] == [
        (
            {"8 ranks · 8 nodes × 1"},
            {"a"},
            ["1 of 2 selected systems has this cell at 8r·8n · b: no record"],
        ),
        (
            {"8 ranks · 2 nodes × 4"},
            {"a", "b"},
            ["2 of 2 selected systems have this cell"],
        ),
    ]
    assert [
        {
            n["attrs"]["data-series"]: n["attrs"]["data-median"]
            for n in fig
            if n["attrs"].get("data-stat") == "p99"
        }
        for fig in figures
    ] == [{"a": "44444"}, {"a": "62500", "b": "50000"}]


@pytest.fixture
def reads_with_missing_placement() -> tuple[list[RunRecord], list[RunRecord]]:
    """Return a and b with data.read at 2r·2n and 8r·2n, and a create at 4r·4n."""
    a = data(1) + repeats(
        3,
        "metadata.create",
        "create",
        4,
        4,
        1000,
        params={"fsync_dir": False, "layout": "shared"},
    )
    b = data(2)
    return a, b


def dossier_text(out: Path, query: str) -> tuple[list[str], list[str], list[str]]:
    """Return the header chips, answer tiles, and caveat rows for a Dossier."""
    nodes, _ = drawn(out, query, read_url=False)
    panel = side(nodes)
    chips = [text(n) for n in nodes if n["attrs"].get("class") == "chip"]
    tiles = [text(n) for n in panel if n["attrs"].get("class") == "answer"]
    rows = [text(n) for n in panel if n["attrs"].get("class") == "chiprow"]
    return chips, tiles, rows


@needs_node
def test_caveat_chips_come_from_the_answer_cells_only(tmp_path: Path) -> None:
    """a ran every 1 MiB buffered read and its 2r·2n 64 MiB direct read on a busy
    client. The data.read answer is the 64 MiB direct cell, so the side panel and
    the header carry `busy client` at 2r·2n and no caveat at 8r·2n, where only
    the plotted 1 MiB buffered cell has one."""

    def busy(r: RunRecord) -> bool:
        p = r.params
        return (
            p["file_size"] == [MIB]
            and p["io_mode"] == "buffered"
            or (
                p == {"file_size": [64 * MIB], "io_mode": "direct"}
                and r.phases[0].world_size == 2
            )
        )

    a = [r.model_copy(update={"client_idle": False}) if busy(r) else r for r in data(1)]
    out = graphs_report(tmp_path, a=a, b=data(2))

    def chips(place: str) -> tuple[list[str], list[str], list[str]]:
        nodes, _ = drawn(out, f"?view=bench&b=data.read&place={place}")
        panel = side(nodes)
        tiles = [
            text(n).split(" · ")[3:]
            for n in panel
            if n["attrs"].get("class") == "answer"
        ]
        row = [text(n) for n in panel if n["attrs"].get("class") == "chiprow"]
        head = [
            text(n)
            for n in nodes
            if n["attrs"].get("class") == "chip" and "caveat" in text(n)
        ]
        return [" · ".join(t) for t in tiles], row, head

    direct = "file_size 64 MiB · io_mode direct"
    assert chips("2r·2n") == ([direct] * 2, ["busy client"], ["1 caveat"])
    assert chips("8r·2n") == (
        [direct] * 2,
        ["no caveats on the answer cells"],
        ["0 caveats"],
    )


@needs_node
def test_caveats_need_an_answer_cell(
    tmp_path: Path,
    reads_with_missing_placement: tuple[list[RunRecord], list[RunRecord]],
) -> None:
    """At 4r·4n neither system has a data.read record, so the header reads no record at
    4r·4n and the side panel has no caveat row. At 8r·2n the header counts the caveats
    of both cells, and with both systems hidden it has no chip."""
    a, b = reads_with_missing_placement
    out = graphs_report(tmp_path, a=a, b=b)
    query = "?view=bench&b=data.read&place="
    assert dossier_text(out, query + "4r·4n") == (
        ["no record at 4r·4n"],
        [" a4r·4n: no record", " b4r·4n: no record"],
        [],
    )
    chips, _, rows = dossier_text(out, query + "8r·2n")
    assert chips == ["repeats 3", "0 caveats"]
    assert rows == ["no caveats on the answer cells"]
    chips, _, _ = dossier_text(out, query + "4r·4n&hide=a&hide=b")
    assert chips == []


@needs_node
def test_caveats_count_the_cells_that_exist(
    tmp_path: Path,
    reads_with_missing_placement: tuple[list[RunRecord], list[RunRecord]],
) -> None:
    """Only a has a 64 MiB direct read at 4r·4n, and it ran on a busy client.
    The Dossier counts the caveat from a's cell and gives b a no record tile."""
    a, b = reads_with_missing_placement
    a.append(
        rec(
            "data.read",
            f"read-{64 * MIB}",
            4,
            4,
            10,
            nbytes=10 * 64 * MIB,
            params={"file_size": [64 * MIB], "io_mode": "direct"},
        ).model_copy(update={"client_idle": False})
    )
    out = graphs_report(tmp_path, a=a, b=b)
    assert dossier_text(out, "?view=bench&b=data.read&place=4r·4n") == (
        ["repeats 1", "1 caveat"],
        [
            (
                " a2.68 GB/s2.68–2.68 GB/s · 1 repeat · 4r·4n · file_size 64 MiB · "
                "io_mode direct"
            ),
            " b4r·4n: no record",
        ],
        ["busy client"],
    )


@needs_node
@pytest.mark.parametrize(
    ("skipped_systems", "tiles", "chips_without_a"),
    [
        pytest.param(
            2, [" a4r·4n: skipped: no", " b4r·4n: skipped: no"], [], id="both-skipped"
        ),
        pytest.param(
            1,
            [" a4r·4n: skipped: no", " b4r·4n: no record"],
            ["no record at 4r·4n"],
            id="one-skipped",
        ),
    ],
)
def test_no_record_chip_needs_every_tile_to_say_no_record(
    tmp_path: Path,
    reads_with_missing_placement: tuple[list[RunRecord], list[RunRecord]],
    skipped_systems: int,
    tiles: list[str],
    chips_without_a: list[str],
) -> None:
    """At 4r·4n, a skipped data.read and b either skipped it or has no record.
    With both shown, the header has no chip and the side panel has no caveat row.
    With a hidden, the header shows a no record chip only when b has no record."""
    a, b = reads_with_missing_placement
    for records in (a, b)[:skipped_systems]:
        records.append(
            rec(
                "data.read",
                "read-1048576",
                4,
                4,
                10,
                params={"file_size": [2**20], "io_mode": "buffered"},
                skipped=True,
            )
        )
    out = graphs_report(tmp_path, a=a, b=b)
    assert dossier_text(out, "?view=bench&b=data.read&place=4r·4n") == ([], tiles, [])
    assert (
        dossier_text(out, "?view=bench&b=data.read&place=4r·4n&hide=a")[0]
        == chips_without_a
    )


@needs_node
def test_ideal_rays_name_their_system_and_a_clipped_one_takes_no_leader(
    tmp_path: Path,
) -> None:
    """On fresh directories from 2 to 8 ranks a lists 2x faster, from 40k to
    80k listings/s, and b 4x, from 20k to 80k. The end labels name each
    ray's system; a's ideal ×4
    ray to 160k leaves the plot's top, so its label ends in ↑ and only the two
    lines and b's ray draw a leader. With b hidden, a's ray is the only one and
    its label drops the system name, which a's line label already gives."""
    rows = {
        "a": [(2, 2, 128, 20_000, 10**9), (8, 2, 128, 10_000, 10**9)],
        "b": [(2, 2, 128, 10_000, 10**9), (8, 2, 128, 10_000, 10**9)],
    }
    out = list_cells(tmp_path, rows, fresh=True)

    def ends(lead: list[dict[str, Any]]) -> list[str]:
        return sorted(
            lines_of(n) for n in lead if "end" in n["attrs"].get("class", "").split()
        )

    lead = first_chart(drawn(out, "?view=bench&b=metadata.list")[0])
    assert ends(lead) == ["a", "a ideal ×4 ↑", "b", "b ideal ×4"]
    assert len([n for n in lead if n["attrs"].get("class") == "leader"]) == 3
    alone = first_chart(drawn(out, "?view=bench&b=metadata.list&hide=b")[0])
    assert ends(alone) == ["a", "ideal ×4 ↑"]


@needs_node
def test_a_held_value_without_rows_keeps_the_coverage_line(tmp_path: Path) -> None:
    """At 1r·1n a and b create 1 file a repeat without dir fsync and 200 with it,
    so the latency ladder at the held `fsync_dir` false has no row: its coverage
    line still counts 0 of 2 and names the held value for each system."""
    runs = {
        name: [
            r
            for fsync, ops in ((False, 1), (True, 200))
            for r in repeats(
                3, "metadata.create", "create", 1, 1, ops, params={"fsync_dir": fsync}
            )
        ]
        for name in "ab"
    }
    nodes, _ = drawn(graphs_report(tmp_path, **runs), "?view=bench&b=metadata.create")
    (fig,) = [
        list(walk(n))
        for n in nodes
        if n["attrs"].get("class") == "fig"
        and any(text(h) == "Create latency" for h in walk(n) if h["tag"] == "h4")
    ]
    assert [text(n) for n in fig if n["attrs"].get("class") == "note"] == [
        "no row at dir fsync false",
        (
            "0 of 2 selected systems have this cell at 1r·1n · a: no cell at dir"
            " fsync false · b: no cell at dir fsync false"
        ),
    ]


@needs_node
def test_a_held_pick_moves_every_answer_and_survives_hiding(tmp_path: Path) -> None:
    """At 4r·1n a lists 95.1k and b 127k files a second at 128 files per rank,
    and 168k and 256k at 32. Picking 32 moves the latency claim, tiles, and
    numbers table, along with the scoreboard rates. Hiding b keeps
    a at p99 23.8 µs and 168k listings/s, and the URL without the hide shows
    the same 32-file selection."""
    rows = {
        "a": [(1, 1, 128, 20_000, 10**9), (2, 1, 128, 30_000, 10**9)],
        "b": [(1, 1, 128, 25_000, 10**9), (2, 1, 128, 40_000, 10**9)],
    }
    for name, (r128, r32) in {"a": (95_100, 168_000), "b": (127_000, 256_000)}.items():
        rows[name] += [(4, 1, 128, r128 // 4, 10**9), (4, 1, 32, r32 // 4, 10**9)]
        rows[name] += [(1, 1, 32, r32 // 8, 10**9), (2, 1, 32, r32 // 4, 10**9)]
    out = replicate(list_cells(tmp_path, rows))
    pick = "pin:metadata.list:list:files_per_rank=32"

    def read(search: str) -> tuple[list[str], list[str], list[str]]:
        nodes, _ = drawn(out, f"?view=bench&b=metadata.list&place=4r·1n&{search}")
        panel = side(nodes)
        claims = [text(n) for n in panel if n["attrs"].get("class") == "claim"]
        tiles = [
            text(n["children"][1]) for n in panel if n["attrs"].get("class") == "answer"
        ]
        page = (out / "explorer" / "graphs.html").read_text()
        over = list(
            walk(dom(page, f"?place=4r·1n&pick=metadata.list&{search}", "overview"))
        )
        cells = [
            text(n["children"][0])
            for n in over
            if n["tag"] == "td" and "score" in n["attrs"].get("class", "")
        ]
        return claims, tiles, cells

    nodes, url = drawn(out, f"?view=bench&b=metadata.list&place=4r·1n&{pick}")
    assert pick in url
    panel = side(nodes)
    (answer_box,) = [n for n in panel if n["attrs"].get("class") == "answers"]
    assert {
        n["attrs"]["data-pin"] for n in walk(answer_box) if "data-pin" in n["attrs"]
    } == {
        "63d71cb3f69d:list",
        "e26366b702ac:list",
    }
    (chart,) = [n for n in panel if n["attrs"].get("class") == "fig"]
    assert {
        n["attrs"]["data-pin"] for n in walk(chart) if "data-pin" in n["attrs"]
    } == {
        "63d71cb3f69d:list",
        "e26366b702ac:list",
        "6343d825b255:list",
        "67a4a09ce4d5:list",
        "6f931b2611fd:list",
        "4ec77848b1b1:list",
    }
    table = text(next(n for n in nodes if n["attrs"].get("class") == "nums"))
    assert "23.8 µs" in table
    assert "42.1 µs" not in table
    picked = read(pick)
    assert picked == (
        ["b leads p99 at 4r·1n: 15.6 µs vs 23.8 µs"],
        ["p99 23.8 µs", "p99 15.6 µs"],
        ["168k*", "256k*"],
    )
    hidden = read(f"{pick}&hide=b")
    assert hidden == (
        ["1 of 1 systems have this cell at 4r·1n"],
        ["p99 23.8 µs"],
        ["168k*"],
    )
    assert read(pick) == picked
    default = read("")
    assert default[1] == ["p99 42.1 µs", "p99 31.5 µs"]
    assert default[0] == ["b leads p99 at 4r·1n: 31.5 µs vs 42.1 µs"]


@needs_node
def test_rail_dots_follow_a_held_pick(tmp_path: Path) -> None:
    """b's 32-file cell at 4r·1n has one repeat, so it is hollow, and its 128-file
    cell three: the rail draws b solid by default and hollow once 32 is picked,
    and a solid both ways."""
    out = graphs_report(
        tmp_path,
        **{
            name: [
                r
                for files, n in ((128, 3), (32, 1 if name == "b" else 3))
                for ranks in (1, 4)
                for r in repeats(
                    n,
                    "metadata.list",
                    "list",
                    ranks,
                    1,
                    10_000,
                    params={"files_per_rank": files},
                )
            ]
            for name in ("a", "b")
        },
    )
    page = (out / "explorer" / "graphs.html").read_text()

    def dots(search: str) -> list[str]:
        rail = walk(dom(page, f"?place=4r·1n&{search}", "rail"))
        (row,) = [r for r in rail if r["attrs"].get("data-name") == "metadata.list"]
        return [n["attrs"]["class"] for n in walk(row) if n["tag"] == "i"]

    assert dots("") == ["dot solid c1", "dot solid c2"]
    assert dots("pin:metadata.list:list:files_per_rank=32") == [
        "dot solid c1",
        "dot half c2",
    ]


@needs_node
def test_a_below_floor_response_p99_stays_absent(tmp_path: Path) -> None:
    """With 50 done scans the response p99 is under its floor of 100: the answer
    tile and the lead table's value name it absent, never the 2,000 listings/s
    rate, and no note row repeats it. With 2,000 done scans the response table
    holds the 3.37 s response p99 without the 1.64 ms scan time p99 of the other
    population."""

    def lead(done: int) -> tuple[dict[str, Any], str]:
        root = tmp_path / str(done)
        root.mkdir()
        nodes, _ = drawn(
            graphs_report(root, a=paced_list(2000, done)),
            "?view=bench&b=metadata.list&place=2r·2n",
        )
        (tile,) = [n for n in side(nodes) if n["attrs"].get("class") == "answer"]
        (span,) = [n for n in nodes if n["attrs"].get("class") == "span8"]
        (table, *_) = [n for n in walk(span) if n["attrs"].get("class") == "nums"]
        return tile, " | ".join(
            text(c) for c in walk(table) if c["tag"] in ("th", "td")
        )

    tile, table = lead(50)
    assert text(tile).strip() == "ap99 n/a · 50 ops2r·2n"
    assert "data-median" not in tile["attrs"]
    assert "listings/s" not in table
    assert table == (
        "system | scale | value (p99) | min–max | repeats | caveats"
        " | a | 2r·2n | p99 n/a · 50 ops | — | 3 | "
    )
    tile, table = lead(2000)
    assert text(tile).strip().startswith("ap99 3.37 s")
    assert table == (
        "system | scale | value (p99) | min–max | repeats | caveats"
        " | a | 2r·2n | 3.37 s | 3–4.1 s | 3 | "
    )


def create_fills(page: str, search: str = "") -> list[str]:
    nodes = walk(dom(page, f"?pick=metadata.create&{search}", "overview"))
    return [
        c
        for n in nodes
        if n["tag"] == "td"
        for c in n["attrs"].get("class", "").split()
        if c.startswith("q")
    ]


@needs_node
def test_a_missing_selected_side_leaves_the_row_unshaded(tmp_path: Path) -> None:
    """a and b form a clean solid pair on metadata.create at 2r·2n and c has no
    record of it. Hiding c lets the clean pair rank. Showing a alone or beside
    missing c gives no fill."""
    out = replicate(
        graphs_report(tmp_path, a=metadata(2), b=metadata(1), c=controls(1))
    )
    page = (out / "explorer" / "graphs.html").read_text()

    assert create_fills(page) == []
    assert create_fills(page, "hide=c") == ["q5", "q1"]
    assert create_fills(page, "hide=b") == []
    assert create_fills(page, "hide=b&hide=c") == []


@needs_node
def test_records_alone_shade_no_row(tmp_path: Path) -> None:
    """Records alone hold no replication, so the clean pair of metadata.create
    gets no fill. Both rows name why until each cell replicates."""
    out = graphs_report(tmp_path, a=metadata(2), b=metadata(1))
    page = out / "explorer" / "graphs.html"
    query = "?pick=metadata.create&open=metadata.create"

    def marks() -> list[list[tuple[str, str]]]:
        return [
            label_marks(walk(n["children"][0]))
            for n in walk(dom(page.read_text(), query, "overview"))
            if n["attrs"].get("class") in ("row", "variant")
        ]

    assert create_fills(page.read_text()) == []
    assert marks() == [[("↺", "ranking needs replication: 1 campaign")]] * 2
    assert [
        [c["attrs"]["class"] for c in n["children"]]
        for n in walk(dom(page.read_text(), query, "overview"))
        if n["tag"] == "div" and n["attrs"].get("class") == "row-label"
    ] == [["disclose", "label", "marks"], ["label", "marks"]]
    replicate(out)
    assert create_fills(page.read_text()) == ["q5", "q1"]
    assert marks() == [[], []]


def test_one_system_opens_where_it_has_the_most_rows(tmp_path: Path) -> None:
    """One system has metadata.list at 2r·2n, 8r·2n, and 8r·8n and
    metadata.create at 8r·2n only, so 8r·2n has the most rows and the page opens
    there, though no row has 2 systems anywhere."""
    records = [
        *(
            r
            for ranks, nodes in ((2, 2), (8, 2), (8, 8))
            for r in repeats(3, "metadata.list", "list", ranks, nodes, 100)
        ),
        *repeats(
            3,
            "metadata.create",
            "create",
            8,
            2,
            100,
            params={"fsync_dir": False, "layout": "shared"},
        ),
    ]
    out = graphs_report(tmp_path, fs=records)
    assert graphs_view(out)["overview"]["default"] == "8r·2n"
    page = (out / "explorer" / "graphs.html").read_text()
    heads = [text(n) for n in walk(dom(page, "", "overview")) if n["tag"] == "th"]
    assert heads[0].startswith("Scoreboard · 8r·2n")


@pytest.mark.integration
@needs_node
def test_a_check_led_card_keeps_its_check_matrix_lead(catalog_runs: Path) -> None:
    """coord.lock's catalog lead is its POSIX check matrix, which reads every
    selected cell, so the selection never swaps a latency chart in for it. Its
    catalog_runs pages take over 2 s on CI to build, a cost that falls on whichever
    of their tests runs first, so it runs with the integration tests."""
    nodes, _ = drawn(catalog_runs, "?view=bench&b=coord.lock&place=2r·2n")
    lead = first_chart(nodes)
    assert [n["tag"] for n in lead if n["attrs"].get("class") == "checks"] == ["table"]


@pytest.mark.integration
def test_cards_export_only_the_charts_the_page_draws(catalog_runs: Path) -> None:
    """A card carries its lead and support charts and no list of the candidate
    charts the rules built, which the page never draws. Its catalog_runs pages take
    over 2 s on CI to build, a cost that falls on whichever of their tests runs
    first, so it runs with the integration tests."""
    keys = {
        tuple(sorted(p))
        for b in graphs_view(catalog_runs)["benchmarks"]
        for p in b["parts"]
    }
    assert keys == {
        (
            "capacity",
            "captions",
            "fallback_used",
            "footnotes",
            "held",
            "held_chips",
            "id",
            "lead",
            "left_out",
            "meaning",
            "mounts",
            "numbers",
            "question",
            "support",
            "tools",
            "unit",
            "words",
        )
    }


@pytest.fixture(scope="module")
def four_runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Runs a, b, c, and d of metadata.create at 2 and 8 ranks on 2 nodes, with
    and without `fsync_dir`, at 4, 3, 2, and 1 times a base rate."""
    root = tmp_path_factory.mktemp("four")
    argv = ["report"]
    repeat_count = 3
    for name, scale in (("a", 4), ("b", 3), ("c", 2), ("d", 1)):
        (root / name).mkdir()
        hours = iter(range(10 * scale * repeat_count, (10 * scale + 4) * repeat_count))
        for f in (False, True):
            for ranks, rate in ((2, 10_000), (8, 27_000)):
                for _ in range(repeat_count):
                    r = create(next(hours), ranks, rate * scale // 2, f)
                    (root / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={root / name}"]
    assert main([*argv, "--out", str(root / "out"), "--json"]) == 0
    return root / "out"


def line_colors(nodes: list[dict[str, Any]]) -> list[list[str]]:
    """The stroke class of each line of each facet column, in drawing order."""
    return [
        [
            n["attrs"]["class"].split()[1]
            for n in walk(c)
            if n["tag"] == "polyline" and n["attrs"].get("class") != "ideal"
        ]
        for c in nodes
        if c["attrs"].get("class") == "facet"
    ]


def medians(nodes: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return sorted(
        (n["attrs"]["data-series"], n["attrs"]["data-median"])
        for n in nodes
        if "data-median" in n["attrs"]
    )


@needs_node
def test_four_systems_draw_one_emphasis_panel_each(four_runs: Path) -> None:
    """Past three systems a crossing-line chart colors one system at a time.
    The Dossier's lead draws one panel per system, each with that
    system's line in its slot color over both facet columns and the other three
    gray behind it, its ideal ray labelled `ideal ×4` alone, as the gray lines
    take no name; hiding d restores one overlay of three colored lines."""
    inner = first_chart(drawn(four_runs, DOSSIER)[0])
    panels = [n for n in inner if n["attrs"].get("class") == "emph-panel"]
    assert [p["attrs"]["data-focus"] for p in panels] == ["a", "b", "c", "d"]
    assert [
        [lines_of(n) for n in walk(p) if "end" in n["attrs"].get("class", "").split()]
        for p in panels
    ] == [["ideal ×4", s] * 2 for s in "abcd"]
    assert [text(n) for n in inner if n["attrs"].get("class") == "emph-head"] == [
        f" {s} · others gray" for s in "abcd"
    ]
    assert [line_colors(list(walk(p))) for p in panels] == [
        [["lmuted"] * 3 + [f"l{slot}"]] * 2 for slot in (1, 2, 3, 4)
    ]
    marks = [medians(list(walk(p))) for p in panels]
    assert marks[0] == marks[1] == marks[2] == marks[3]
    assert [m for _, m in marks[0]] == [
        *["20000", "20000", "54000", "54000"],
        *["15000", "15000", "40496", "40496"],
        *["10000", "10000", "27000", "27000"],
        *["13496", "13496", "5000", "5000"],
    ]
    three = first_chart(drawn(four_runs, f"{DOSSIER}&hide=d")[0])
    assert not [n for n in three if n["attrs"].get("class") == "emph-panel"]
    assert line_colors(three) == [["l1", "l2", "l3"]] * 2


@needs_node
def test_board_tile_colors_the_focus_system_only(four_runs: Path) -> None:
    """A Board tile keeps one panel and colors the system the Focus picker
    names, a by default; pressing c moves the color, keeps every value, and
    keeps the pick in the URL."""
    nodes, _ = drawn(four_runs, "?view=board")
    picked, _ = drawn(four_runs, "?view=board", "press=Focus:c")
    page = (four_runs / "explorer" / "graphs.html").read_text()
    assert dom(page, "?view=board", ":url", "press=Focus:c") == "?view=board&focus=c"
    assert [line_colors(first_chart(n)) for n in (nodes, picked)] == [
        [["lmuted"] * 3 + ["l1"]],
        [["lmuted"] * 3 + ["l3"]],
    ]
    assert medians(first_chart(nodes)) == medians(first_chart(picked))
    # Emphasis needs more than three systems, so at least three others are gray.
    assert [
        text(n)
        for n in first_chart(nodes)
        if n["attrs"].get("class") == "note" and "Focus picks the system" in text(n)
    ] == ["a in color, 3 others gray · Focus picks the system"]
    seg = [
        n
        for n in walk(dom(page, "?view=board&focus=c", "filters"))
        if n["attrs"].get("aria-label") == "Focus"
    ]
    (focus,) = seg
    buttons = [n for n in walk(focus) if n["tag"] == "button"]
    assert [(text(b), b["attrs"]["aria-pressed"]) for b in buttons] == [
        (" a", "false"),
        (" b", "false"),
        (" c", "true"),
        (" d", "false"),
    ]
    assert not [
        n
        for n in walk(dom(page, "?view=board&hide=d", "filters"))
        if n["attrs"].get("aria-label") == "Focus"
    ]


@pytest.fixture(scope="module")
def sparse_runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Runs a, b, and c of metadata.create at 2 and 8 ranks with and without
    `fsync_dir`, and d with `fsync_dir` at 2 ranks only."""
    root = tmp_path_factory.mktemp("sparse")
    argv = ["report"]
    for name, scale in (("a", 4), ("b", 3), ("c", 2), ("d", 1)):
        (root / name).mkdir()
        hours = iter(range(10 * scale, 10 * scale + 4))
        for f in (False, True):
            for ranks, rate in ((2, 10_000), (8, 27_000)):
                if name == "d" and (not f or ranks == 8):
                    continue
                r = create(next(hours), ranks, rate * scale // 2, f)
                (root / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={root / name}"]
    assert main([*argv, "--out", str(root / "out"), "--json"]) == 0
    return root / "out"


def plot_right(column: dict[str, Any]) -> set[str]:
    return {n["attrs"]["x2"] for n in walk(column) if n["attrs"].get("class") == "grid"}


@needs_node
def test_emphasis_counts_only_drawn_columns_and_keeps_one_x_range(
    sparse_runs: Path,
) -> None:
    """d has one point, in the Dir fsync column only. Its emphasis panel keeps
    the label lane the other panels take, so every panel's column spans one x
    range; hiding Dir fsync leaves three systems drawn, one colored overlay; and
    a Board tile, which draws No dir fsync, never puts d in focus."""
    inner = first_chart(drawn(sparse_runs, DOSSIER)[0])
    panels = [n for n in inner if n["attrs"].get("class") == "emph-panel"]
    assert [p["attrs"]["data-focus"] for p in panels] == ["a", "b", "c", "d"]
    columns = [
        [plot_right(c) for c in walk(p) if c["attrs"].get("class") == "facet"]
        for p in panels
    ]
    assert columns[0] == columns[1] == columns[2] == columns[3]
    assert [len(xs) for xs in columns[0]] == [1, 1]
    hidden = first_chart(
        drawn(sparse_runs, f"{DOSSIER}&facet:metadata.create:create:fsync_dir=true")[0]
    )
    assert not [n for n in hidden if n["attrs"].get("class") == "emph-panel"]
    assert line_colors(hidden) == [["l1", "l2", "l3"]]
    board = first_chart(drawn(sparse_runs, "?view=board&focus=d")[0])
    assert line_colors(board) == [["l1", "l2", "l3"]]
    assert not [n for n in board if "in color" in text(n) and n["tag"] == "p"]


@pytest.fixture(scope="module")
def three_reads(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """data.read on systems a, b, and c at 1x, 2x, and 4x the files a second."""
    root = tmp_path_factory.mktemp("three_reads")
    return built_page(root, a=data(1), b=data(2), c=data(4))


@needs_node
def test_a_held_size_titles_its_scaling_chart(three_reads: Path) -> None:
    """Charts that hold one file size name it in the title, including stragglers.
    The default is the answer tiles' 64 MiB. Picking 1 MiB updates the titles.
    The size charts keep their plain titles."""
    nodes, _ = drawn(three_reads, "?view=bench&b=data.read")
    heads = [text(n) for n in nodes if n["tag"] == "h4"]
    assert heads == [
        "Read throughput",
        "Read throughput at 64 MiB",
        "Read latency at 64 MiB",
        "Read latency",
        "Read rank spread at 64 MiB",
        "Read stragglers at 64 MiB",
        "Read throughput at 64 MiB",
    ]
    pick = "?view=bench&b=data.read&pin:data.read:read:file_size=1 MiB"
    nodes, _ = drawn(three_reads, pick)
    heads = [text(n) for n in nodes if n["tag"] == "h4"]
    assert heads.count("Read throughput at 1 MiB") == 2
    assert "Read rank spread at 1 MiB" in heads
    assert "Read stragglers at 1 MiB" in heads


@needs_node
def test_scale_held_value_selects_a_four_digit_placement(tmp_path: Path) -> None:
    out = built_page(
        tmp_path,
        a=[
            rec(
                "data.read",
                f"read-{size}",
                ranks,
                1,
                100,
                nbytes=100 * size,
                params={"file_size": [size], "io_mode": "direct"},
            )
            for size, ranks in ((4096, 1), (65536, 1), (65536, 1200))
        ],
    )
    nodes, _ = drawn(
        out,
        "?view=bench&b=data.read&place=1200r·1n&pin:data.read:read:file_size=4 KiB",
        read_url=False,
    )
    (picker,) = [
        n["children"][-1] for n in nodes if n["tag"] == "label" and n["text"] == "scale"
    ]
    assert [text(o) for o in picker["children"] if "selected" in o["attrs"]] == [
        "1200 ranks · 1 node"
    ]
    (readout,) = [
        n["attrs"]["aria-label"]
        for n in first_chart(nodes)
        if n["attrs"].get("class") == "hit"
    ]
    assert readout == (
        "64 KiB: 7.86 GB/s a (7.86 GB/s to 7.86 GB/s, 1 repeat, "
        "hollow: under 3 repeats, 1,200 ranks · 1 node · 1,200 ranks/node)"
    )


@needs_node
def test_three_systems_label_each_ray_on_one_lane_line(three_reads: Path) -> None:
    """With 3 colored series each ideal ray keeps its own label, the short
    `ideal ×4` on one lane line rather than `<system> ideal ×4` on two, so the
    lane holds the 3 names and 3 ray labels 14 px or more apart, and the list
    under the plot names each system's ideal."""
    nodes, _ = drawn(three_reads, "?view=bench&b=data.read")
    (fig,) = [
        n
        for n in nodes
        if n["attrs"].get("class") == "fig"
        and any(
            k["tag"] == "h4" and text(k) == "Read throughput at 64 MiB" for k in walk(n)
        )
        and any(k["attrs"].get("class") == "facet" for k in walk(n))
    ]
    column = next(
        list(walk(n)) for n in walk(fig) if n["attrs"].get("class") == "facet"
    )
    lane = [
        (float(n["attrs"]["y"]), lines_of(n))
        for n in column
        if "end" in n["attrs"].get("class", "").split()
    ]
    assert sorted(t.removesuffix(" ↑") for _, t in lane) == [
        "a",
        "b",
        "c",
        "ideal ×4",
        "ideal ×4",
        "ideal ×4",
    ]
    ys = sorted(y for y, _ in lane)
    assert all(b - a >= 14 for a, b in pairwise(ys))
    assert len([n for n in column if n["attrs"].get("class") == "ideal"]) == 3
    slopes = [text(n) for n in column if n["tag"] == "span" and "ideal ×4" in text(n)]
    assert len(slopes) == 3


@needs_node
def test_marks_close_at_one_x_step_apart() -> None:
    """Three marks at x 5 within 9 px of each other, values 5.0, 5.2, and 5.3 on
    a 236 px 0 to 10 axis, step 11 px apart in drawing order; a fourth at 9 and
    one at another x stay put."""
    svg = svg_of(
        dots=[
            {"x": 5, "y": 5.0, "cls": "s0"},
            {"x": 5, "y": 5.3, "cls": "s1"},
            {"x": 5, "y": 5.2, "cls": "s2"},
            {"x": 5, "y": 9, "cls": "s0"},
            {"x": 2, "y": 5.1, "cls": "s0"},
        ]
    )
    centers = [float(n["attrs"]["cx"]) for n in walk(svg) if n["tag"] == "circle"]
    mid = centers[3]
    assert [round(c - mid, 1) for c in centers[:3]] == [-11.0, 0.0, 11.0]
    assert centers[4] < mid - 50


@needs_node
def test_startup_lines_draw_the_placement_of_the_answer_tile(tmp_path: Path) -> None:
    """A canary ran 1 and 16 agents a rank at 1r·1n and only 16 at 2r·2n, where
    the startup max is 7.35 s. At 2r·2n the chart draws the max. The answer tile
    gives the p99 floor since the placement recorded only 32 ops."""
    records = []
    for ranks, per, ns in (
        (1, 1, 1_460_000_000),
        (1, 16, 3_100_000_000),
        (2, 16, 7_350_000_000),
    ):
        for r in repeats(
            3,
            "agent.session",
            "startup",
            ranks,
            ranks,
            per,
            params={"agents_per_rank": per},
        ):
            phase = r.phases[0]
            latency = phase.latency.model_copy(update={"max_ns": ns})
            records.append(
                r.model_copy(
                    update={"phases": [phase.model_copy(update={"latency": latency})]}
                )
            )
    out = graphs_report(tmp_path, fs=records)
    nodes, _ = drawn(out, "?view=bench&b=agent.session&place=2r·2n")
    (fig,) = [
        list(walk(n))
        for n in nodes
        if n["attrs"].get("class") == "fig"
        and any(text(h) == "Startup latency" for h in walk(n) if h["tag"] == "h4")
    ]
    assert [text(n) for n in fig if n["attrs"].get("class") == "note"][:3] == [
        "p50 ● · p90 ◆ · p99 ▲ · max ✕, each the median over repeats",
        "Click a mark to open its repeat's ranks on the job page.",
        "1 of 1 selected system has this cell at 2r·2n",
    ]
    assert [
        (n["attrs"]["data-x"], n["attrs"]["data-median"])
        for n in fig
        if n["attrs"].get("data-stat") == "max" and "2r·2n" in n["attrs"]["data-x"]
    ] == [("32 agents · 2r·2n · 16/rank · 16/node", "7350000000")]
    assert answer_tiles(nodes) == ["fs p99 n/a · 32 ops"]


def startup_runs(spec: list[tuple[int, int, int, int]]) -> list[RunRecord]:
    """Return 3 repeats of agent.session startup per `(ranks, agents_per_rank,
    iterations, op_ns)` of `spec`, each on that many ranks and nodes."""
    return [
        r
        for ranks, per, iterations, ns in spec
        for r in repeats(
            3,
            "agent.session",
            "startup",
            ranks,
            ranks,
            120,
            duration_ns=120 * ns,
            params={"agents_per_rank": per, "iterations": iterations},
        )
    ]


@needs_node
@pytest.mark.parametrize(
    ("place", "values"),
    [("1r·1n", ["1.35 s", "41.6 ms"]), ("2r·2n", ["3 s", "90 ms"])],
)
def test_each_system_draws_its_own_held_value(
    tmp_path: Path, place: str, values: list[str]
) -> None:
    """fs ran 7000 iterations at 1r·1n and 3500 at 2r·2n, and local 60000 at
    both, so iterations neither moves with the system nor with the placement.
    The startup p99 panel and the answer tiles draw both systems' cells at
    the selected placement. The tiles omit the ratio across different work."""
    out = graphs_report(
        tmp_path,
        fs=startup_runs([(1, 1, 7000, 1_350_000_000), (2, 1, 3500, 3 * 10**9)]),
        local=startup_runs([(1, 1, 60000, 41_600_000), (2, 1, 60000, 90_000_000)]),
    )
    nodes, _ = drawn(out, f"?view=bench&b=agent.session&place={place}")
    (box,) = [
        n
        for n in nodes
        if n["attrs"].get("class") == "fig"
        and any(text(h) == "Startup latency" for h in walk(n) if h["tag"] == "h4")
    ]
    fig = list(walk(box))
    hits = [n["attrs"]["aria-label"] for n in fig if n["attrs"].get("class") == "hit"]
    assert [
        v
        for v in values
        if any(place in h and (f": {v} " in h or f"; {v} " in h) for h in hits)
    ] == values
    assert f"2 of 2 selected systems have this cell at {place}" in [
        text(n) for n in fig if n["attrs"].get("class") == "note"
    ]
    assert answer_tiles(nodes) == [f"fs p99 {values[0]}", f"local p99 {values[1]}"]
    (tiles,) = [n for n in nodes if n["attrs"].get("class") == "answers"]
    ratio = [text(n) for n in walk(tiles) if "ratio" in n["attrs"].get("class", "")]
    assert ratio == ["no ratio: fs and local ran different work, iterations differs"]


def iterations_report(tmp_path: Path, b_iterations: int) -> Path:
    """Return the report of agent.session startup on 1 rank where a runs 7000
    iterations at 1 and 2 agents per rank and 3500 at 4, and b runs
    `b_iterations` at each."""
    return graphs_report(
        tmp_path,
        a=startup_runs(
            [(1, 1, 7000, 6 * 10**9), (1, 2, 7000, 7 * 10**9), (1, 4, 3500, 8 * 10**9)]
        ),
        b=startup_runs(
            [
                (1, 1, b_iterations, 2 * 10**7),
                (1, 2, b_iterations, 3 * 10**7),
                (1, 4, b_iterations, 4 * 10**7),
            ]
        ),
    )


def answer_tiles(nodes: list[dict[str, Any]]) -> list[str]:
    """Return the first answer tiles of `nodes`, as `a p99 6 s`."""
    (answers, *_) = [n for n in nodes if n["attrs"].get("class") == "answers"]
    return [
        f"{text(t['children'][0]).strip()} {text(t['children'][1])}"
        for t in answers["children"]
        if t["attrs"].get("class") == "answer"
    ]


@needs_node
@pytest.mark.parametrize("b_iterations", [60000, 7000])
@pytest.mark.parametrize(
    ("pick", "tiles"),
    [
        ("", ["a p99 6 s", "b p99 20 ms"]),
        ("1", ["a p99 6 s", "b p99 20 ms"]),
        ("2", ["a p99 7 s", "b p99 30 ms"]),
        ("4", ["a p99 8 s", "b p99 40 ms"]),
    ],
)
def test_a_pick_keeps_each_systems_own_value_of_an_unpicked_param(
    tmp_path: Path, b_iterations: int, pick: str, tiles: list[str]
) -> None:
    """a runs 7000 iterations at 1 and 2 agents per rank and 3500 at 4, and b
    60000 or 7000 at each. A pick of agents_per_rank leaves iterations at each
    system's own value, so both systems keep a tile at every level, never one
    system's iterations holding the other out. With b at 7000 the card opens on
    iterations 7000, which both systems ran at 1 agent, and a pick of 4 still
    reads a's 3500 cell, not only b's 7000 one."""
    out = iterations_report(tmp_path, b_iterations)
    search = f"&pin:agent.session:startup:agents_per_rank={pick}" if pick else ""
    nodes, _ = drawn(out, f"?view=bench&b=agent.session{search}")
    assert answer_tiles(nodes) == tiles


@needs_node
@pytest.mark.parametrize(
    ("pick", "tiles"),
    [
        ("", ["a p99 6 s", "b p99 20 ms"]),
        ("4", ["a p99 8 s", "b 1r·1n: no cell at iterations 7000 · agents_per_rank 4"]),
    ],
)
def test_a_pick_keeps_the_opened_value_of_an_unpicked_param_on_a_tie(
    tmp_path: Path, pick: str, tiles: list[str]
) -> None:
    """a runs 7000 iterations at 1 agent per rank and both 3500 and 7000 at 4,
    and b 7000 at 1 only, so the card opens on iterations 7000. At 4 agents
    each iterations value reaches a alone, and the pick keeps the 7000 the card
    opened on, 8 s, never the 3500 cell."""
    out = graphs_report(
        tmp_path,
        a=startup_runs(
            [(1, 1, 7000, 6 * 10**9), (1, 4, 3500, 9 * 10**9), (1, 4, 7000, 8 * 10**9)]
        ),
        b=startup_runs([(1, 1, 7000, 2 * 10**7)]),
    )
    search = f"&pin:agent.session:startup:agents_per_rank={pick}" if pick else ""
    nodes, _ = drawn(out, f"?view=bench&b=agent.session{search}")
    assert answer_tiles(nodes) == tiles


@needs_node
@pytest.mark.parametrize(
    ("b_iterations", "pick", "shown"),
    [
        (60000, "", "each system's own"),
        (60000, "4", "each system's own"),
        (7000, "", "7000"),
        (7000, "2", "7000"),
        (7000, "4", "each system's own"),
    ],
)
def test_a_split_held_value_picker_shows_each_systems_own(
    tmp_path: Path, b_iterations: int, pick: str, shown: str
) -> None:
    """The startup card's iterations picker names a value only when every shown
    system draws it, as its title and chips do. Where a and b draw different
    iterations it shows "each system's own", never the chart's default."""
    out = iterations_report(tmp_path, b_iterations)
    search = f"&pin:agent.session:startup:agents_per_rank={pick}" if pick else ""
    page = (out / "explorer" / "graphs.html").read_text()
    root = dom(page, f"?view=bench&b=agent.session{search}", "families")
    (picker, *_) = [
        n["children"][-1]
        for n in walk(root)
        if n["tag"] == "label"
        and n["children"][-1].get("tag") == "select"
        and text(n).startswith("iterations")
    ]
    options = [text(o) for o in picker["children"]]
    chosen = [text(o) for o in picker["children"] if "selected" in o["attrs"]]
    assert chosen == [shown]
    assert ("each system's own" in options) == (shown == "each system's own")


@pytest.fixture(scope="module")
def agent_levels(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """agent.session startup and steady on systems a and b at 1, 2, and 4 agents
    per rank on 1 rank and 1 node, the shape of an agents-per-node sweep. a runs
    200 ops a second at each count and b 100, 200, and 400, so a leads at 1 agent
    and b at 4."""
    return graphs_report(
        tmp_path_factory.mktemp("levels"),
        **{
            name: [
                r
                for n, rate in zip((1, 2, 4), rates, strict=True)
                for phase in ("startup", "steady")
                for r in repeats(
                    3,
                    "agent.session",
                    phase,
                    1,
                    1,
                    rate,
                    params={"agents_per_rank": n},
                )
            ]
            for name, rates in (("a", (200, 200, 200)), ("b", (100, 200, 400)))
        },
    )


@needs_node
def test_startup_lines_keep_all_rows_after_an_agents_pick(agent_levels: Path) -> None:
    """Both cards offer an agents-per-rank picker. The startup pick stays in the
    URL and the latency lines' numbers table shows all three levels."""
    page = (agent_levels / "explorer" / "graphs.html").read_text()
    search = "?view=bench&b=agent.session"
    selects = [
        (text(n).split("1")[0], [text(o) for o in n["children"][-1]["children"]])
        for n in walk(dom(page, search, "families"))
        if n["tag"] == "label" and n["children"][-1].get("tag") == "select"
    ]
    assert selects == [("agents per rank", ["1", "2", "4"])] * 2
    picked = f"{search}&pin:agent.session:startup:agents_per_rank=4"
    assert dom(page, picked, ":url") == picked
    nodes, _ = drawn(agent_levels, picked)
    (startup,) = [
        n
        for n in nodes
        if n["attrs"].get("class") == "dossier" and "Startup latency" in text(n)
    ]
    (table, *_) = [n for n in walk(startup) if n["tag"] == "table"]
    rows = [
        [text(c) for c in r["children"]][:3] for r in walk(table) if r["tag"] == "tr"
    ]
    assert rows[1:] == [
        ["a", "1", "1"],
        ["a", "2", "2"],
        ["a", "4", "4"],
        ["b", "1", "1"],
        ["b", "2", "2"],
        ["b", "4", "4"],
    ]


@needs_node
@pytest.mark.parametrize(
    ("pick", "tiles", "pair"),
    [
        ("", ["a p99 5 ms", "b p99 10 ms"], "a 2× faster than b"),
        ("4", ["a p99 5 ms", "b p99 2.5 ms"], "b 2× faster than a"),
    ],
)
def test_a_startup_pick_moves_the_answer_tiles_and_keeps_the_scoreboard(
    agent_levels: Path, pick: str, tiles: list[str], pair: str
) -> None:
    """A pick of agents_per_rank on the startup card moves the answer tiles with
    it: at 1 agent a leads, and at 4 agents the tiles read the 4-agent medians,
    where b leads. The scoreboard row reads steady, so the pick leaves it as it
    is."""
    page = (agent_levels / "explorer" / "graphs.html").read_text()
    search = f"&pin:agent.session:startup:agents_per_rank={pick}" if pick else ""
    nodes, _ = drawn(agent_levels, f"?view=bench&b=agent.session{search}")
    (_, answers) = [n for n in nodes if n["attrs"].get("class") == "answers"]
    got = [
        f"{text(t['children'][0]).strip()} {text(t['children'][1])}"
        for t in answers["children"]
        if t["attrs"].get("class") == "answer"
    ]
    assert got == tiles
    assert pair in text(answers)
    rows = [
        [
            text(r)
            for r in walk(dom(page, search, "overview"))
            if r["tag"] == "tr" and text(r).startswith("agent.session")
        ]
        for search in ("", f"?{search[1:]}")
    ]
    assert rows[0] == rows[1]


@needs_node
@pytest.mark.parametrize(
    ("pick", "rates", "tiles", "pair"),
    [
        (
            "",
            ["200 steps/s", "100 steps/s"],
            ["a 200 steps/s · agents per rank 1", "b 100 steps/s · agents per rank 1"],
            "a 2× higher than b",
        ),
        (
            "4",
            ["200 steps/s", "400 steps/s"],
            ["a 200 steps/s · agents per rank 4", "b 400 steps/s · agents per rank 4"],
            "b 2× higher than a",
        ),
    ],
)
def test_a_support_chart_held_param_gets_the_card_picker(
    agent_levels: Path, pick: str, rates: list[str], tiles: list[str], pair: str
) -> None:
    """The steady lead runs along agents per node and holds no param, but its op
    rate dots hold agents_per_rank, so the card's picker reaches every level of
    the sweep: a pick of 4 moves the dots to the 4-agent cells, where b runs 400
    steps/s, and the answer tiles read the lead's 4-agent steps/s per node and
    name the level, which they name at the 1 agent the card opens on too."""
    search = f"&pin:agent.session:steady:agents_per_rank={pick}" if pick else ""
    nodes, _ = drawn(agent_levels, f"?view=bench&b=agent.session{search}")
    (steady,) = [
        list(walk(n))
        for n in nodes
        if n["attrs"].get("class") == "dossier" and "Steady op rate" in text(n)
    ]
    (dots,) = [
        n
        for n in steady
        if n["attrs"].get("class") == "fig"
        and any(h["tag"] == "h4" and text(h) == "Steady op rate" for h in walk(n))
    ]
    marks = [text(n) for n in walk(dots) if n["tag"] == "title"]
    assert [
        m.split(", ")[0].split("median: ")[1] for m in marks if "median: " in m
    ] == rates
    (answers,) = [n for n in steady if n["attrs"].get("class") == "answers"]
    got = [
        f"{text(t['children'][0]).strip()} {text(t['children'][1])}"
        f" · {text(t['children'][2]).split(' · ')[-1]}"
        for t in answers["children"]
        if t["attrs"].get("class") == "answer"
    ]
    assert got == tiles
    assert pair in text(answers)


@pytest.fixture(scope="module")
def five_runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Runs a to e of metadata.create at 2 and 8 ranks on 2 nodes, with and
    without `fsync_dir`, at 5 to 1 times a base rate."""
    base = tmp_path_factory.mktemp("five")
    argv = ["report"]
    for name, scale in (("a", 5), ("b", 4), ("c", 3), ("d", 2), ("e", 1)):
        (base / name).mkdir()
        hours = iter(range(10 * scale, 10 * scale + 4))
        for f in (False, True):
            for ranks, rate in ((2, 10_000), (8, 27_000)):
                r = create(next(hours), ranks, rate * scale // 2, f)
                (base / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={base / name}"]
    assert main([*argv, "--out", str(base / "out"), "--json"]) == 0
    return base / "out"


@needs_node
def test_five_systems_fold_the_systems_chips_and_the_focus_control(
    five_runs: Path,
) -> None:
    """Past 4 systems the filter row keeps one line: the Systems chips sit in a
    menu whose summary counts the shown systems, and Focus is a select of the
    shown systems while more than 4 show, else its buttons."""
    page = (five_runs / "explorer" / "graphs.html").read_text()
    row = list(walk(dom(page, "?view=board&hide=e", "filters")))
    (menu,) = [n for n in row if n["attrs"].get("class") == "pickmenu systems"]
    (summary, panel) = menu["children"]
    assert text(summary) == "Systems ▾ 4 of 5 "
    chips = [n for n in walk(panel) if n["tag"] == "button"]
    assert [(text(b), b["attrs"]["aria-pressed"]) for b in chips] == [
        (" a", "true"),
        (" b", "true"),
        (" c", "true"),
        (" d", "true"),
        (" e", "false"),
    ]
    (focus,) = [n for n in row if n["attrs"].get("aria-label") == "Focus"]
    assert [text(b) for b in walk(focus) if b["tag"] == "button"] == [
        " a",
        " b",
        " c",
        " d",
    ]
    full = list(walk(dom(page, "?view=board", "filters")))
    (focus,) = [n for n in full if n["attrs"].get("aria-label") == "Focus"]
    assert (focus["tag"], [text(o) for o in focus["children"]]) == (
        "select",
        ["a", "b", "c", "d", "e"],
    )


def two_sizes(hour: int, seconds: int, sizes: tuple[int, int]) -> RunRecord:
    """A data.read record started `hour` hours after T0. Its 2 ranks run on 1 node,
    with one phase per file size of `sizes`, in that order, each rank reading one
    file in `seconds`."""
    start = T0 + timedelta(hours=hour)
    phases = [
        make_phase(
            [(0, seconds * 10**9, size, 1)] * 2, name=f"read-{size}", started_at=start
        )
        for size in sizes
    ]
    return make_record(
        *phases,
        scenario="data.read",
        params={"file_size": sorted(sizes)},
        started_at=start,
    )


@needs_node
def test_facts_link_opens_its_own_phase(tmp_path: Path) -> None:
    """Each record reads 1 MiB and 64 MiB files, one phase each. The record of
    hour 1, the median-p50 repeat of both cells, reads 64 MiB first. Each answer's
    facts link names that job and the index of its cell's phase there. The run
    page focuses the cell's own point from the same run id and phase index.
    Without `ph` the page reads that job's phase 0, 64 MiB. With an index that
    no phase of the job has, it opens as with no facts link, on the point of the
    headline's 64 MiB."""
    out = report(
        tmp_path,
        a=[
            two_sizes(0, 1, (MIB, 64 * MIB)),
            two_sizes(1, 2, (64 * MIB, MIB)),
            two_sizes(2, 3, (MIB, 64 * MIB)),
        ],
    )
    links = {k.split(":")[1]: p["facts"] for k, p in graphs_view(out)["pins"].items()}
    rid = "data.read-20261001T130000Z-00000000"
    assert links == {
        "read-1048576": f"job.html?rid={rid}&ph=1#nodes-view",
        "read-67108864": f"job.html?rid={rid}&ph=0#nodes-view",
    }
    page = (out / "explorer" / "run.html").read_text()
    focus = dom(page, f"?run=a&b=data.read&rid={rid}&ph=0", "focus")
    assert text(focus).startswith("Focused point: file_size 64 MiB.")
    opened = "?run=a&b=data.read&p=read&m=throughput&x=file_size&pt={}"
    first = "?run=a&b=data.read&p=read&m=throughput&x=file_size&pt=1"
    assert [
        dom(page, f"?run=a&b=data.read&rid={rid}{ph}", ":url")
        for ph in ("&ph=1", "&ph=0", "", "&ph=7")
    ] == [opened.format(0), opened.format(1), opened.format(1), first]


def test_agent_captions_lead_with_the_cost() -> None:
    """The Dossier captions of an agent sweep's card give the difference from
    node-local at the same density before each sweep's slowdown rule line, and a card of
    another benchmark in the same report gives neither."""
    runs = Runs()
    found = runs.shared(1, 128) + runs.local(1, 128)
    write = make_record(make_phase([(0, 10**9, 4096, 1)], name="write"))
    s = build_summary(
        [write, *(r for r, _ in found)], raws={r.run_id: d for r, d in found}
    )
    records = {r.run_id: r for r in [write, *(r for r, _ in found)]}
    view = graphs_page.graphs_view(build_explorer(s, records), s, "t")
    captions = {b.name: [p.captions for p in b.parts] for b in view.benchmarks}
    assert captions["agent.session"] == [
        [
            *CAPACITY_LINES[:2],
            *(line.removeprefix("slowdown rule: ") for line in CAPACITY_LINES[4:]),
            (
                "The scoreboard ranks the p50 difference from node-local at one "
                "agents-per-node level, the shared step p50 minus the node-local "
                "control's, which names no cause; answers read each phase's "
                "step rate."
            ),
        ]
    ]
    assert not any("from node-local" in c for cs in captions["data.write"] for c in cs)


IN_FORCE = {
    "acregmin": "3",
    "acregmax": "60",
    "acdirmin": "30",
    "acdirmax": "60",
    "lookupcache": "all",
    "hard": "",
}


def on_mount(
    r: RunRecord,
    fs_type: str,
    calls: int | None,
    options: list[dict[str, str] | None],
) -> RunRecord:
    """Return `r`, a record of 2 nodes, on a `fs_type` mount whose node `i`
    holds `options[i]` as its options in force, and whose node 0 counted
    `calls` NFS metadata calls over the phase, node 1 none, or with no client
    counters when `calls` is None."""
    client = None
    if calls is not None:
        client = [
            ClientCounters(node=n, op_class="metadata", rpc_ops=k)
            for n, k in enumerate((calls, 0))
        ]
    mounts = [
        NodeMount(source="srv:/home", options={"rw": ""}, effective_options=o)
        for o in options
    ]
    assert r.node_facts is not None
    return r.model_copy(
        update={
            "target": r.target.model_copy(update={"fs_type": fs_type}),
            "node_facts": [
                f.model_copy(update={"mounts": [m]})
                for f, m in zip(r.node_facts, mounts, strict=True)
            ],
            "phases": [r.phases[0].model_copy(update={"client": client})],
        }
    )


def nfs_stat(
    fs_type: str,
    calls: int | None,
    options: list[dict[str, str] | None],
    ranks: int = 2,
) -> RunRecord:
    """A metadata.stat record of `ranks` ranks on 2 nodes, 100 stats a rank,
    `on_mount` with the other arguments."""
    r = rec("metadata.stat", "stat", ranks, 2, 100)
    return on_mount(r, fs_type, calls, options)


@pytest.fixture(scope="module")
def nfs_runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Repeats of metadata.stat on four systems: `nfs`, three repeats that made
    0, 0, and 30 NFS metadata calls over their 200 stats, whose node 1 mounts
    with `acdirmin=10` and `nocto`; `nfs2`, one repeat of 0 calls, whose nodes
    both mount with `nocto`; `old`, an NFS system whose records hold no options
    in force and no client counters; and `lustre`."""
    drift = IN_FORCE | {"acdirmin": "10", "nocto": ""}
    return graphs_report(
        tmp_path_factory.mktemp("nfs"),
        nfs=[nfs_stat("nfs4", k, [IN_FORCE, drift]) for k in (0, 0, 30)],
        nfs2=[nfs_stat("nfs4", 0, [IN_FORCE | {"nocto": ""}] * 2)],
        old=[nfs_stat("nfs4", None, [None, None]) for _ in range(3)],
        lustre=[nfs_stat("lustre", None, [None, None]) for _ in range(3)],
    )


STAT = "?view=bench&b=metadata.stat"


@needs_node
def test_mount_table_prints_options_in_force(nfs_runs: Path) -> None:
    """The mount table gives a column to each shown NFS system whose records
    hold the options in force, with their values on its nodes, values that
    differ between nodes joined, a valueless option as `set` and an absent one
    as `not set`. An NFS system whose records hold none and the other shown
    systems are named once under it, and with no shown NFS system the table is
    left out."""
    figs = [n for n in side(drawn(nfs_runs, STAT)[0]) if n["tag"] == "figure"]
    (fig,) = [f for f in figs if text(f["children"][0]) == "Mount options in force"]
    rows = [[text(c) for c in tr["children"]] for tr in walk(fig) if tr["tag"] == "tr"]
    assert rows == [
        ["mount option", "nfs", "nfs2"],
        ["acregmin", "3", "3"],
        ["acregmax", "60", "60"],
        ["acdirmin", "10 / 30", "30"],
        ["acdirmax", "60", "60"],
        ["lookupcache", "all", "all"],
        ["nocto", "not set / set", "set"],
    ]
    assert [text(n) for n in walk(fig) if n["tag"] == "p"] == [
        "old: not recorded",
        "lustre: not NFS",
    ]
    hidden = side(drawn(nfs_runs, f"{STAT}&hide=nfs&hide=nfs2&hide=old")[0])
    assert "Mount options in force" not in [text(n) for n in hidden if n["tag"] == "h4"]


@needs_node
def test_mount_table_follows_the_part_catalog(tmp_path: Path) -> None:
    """swarm.board's visibility part draws the mount table that its catalog
    support names, with the acregmin, acregmax, and lookupcache in force, and
    its race part, whose catalog row names no support chart, draws none."""
    out = graphs_report(
        tmp_path,
        nfs=[
            on_mount(rec("swarm.board", phase, 2, 2, 20), "nfs4", None, [IN_FORCE] * 2)
            for phase in ("visibility", "race")
        ],
    )
    nodes, _ = drawn(out, "?view=bench&b=swarm.board")
    panels = [n for n in nodes if n["attrs"].get("class") == "span4 side"]
    tables = [
        [
            [text(c) for c in tr["children"]]
            for fig in walk(panel)
            if fig["tag"] == "figure"
            and text(fig["children"][0]) == "Mount options in force"
            for tr in walk(fig)
            if tr["tag"] == "tr"
        ]
        for panel in panels
    ]
    assert tables == [
        [
            ["mount option", "nfs"],
            ["acregmin", "3"],
            ["acregmax", "60"],
            ["lookupcache", "all"],
        ],
        [],
    ]


@needs_node
def test_stat_card_counts_nfs_calls_per_op(nfs_runs: Path, tmp_path: Path) -> None:
    """The numbers table gives each cell's NFS metadata calls per op, the lower
    median of 0, 0, and 0.15 with its min to max, `not recorded` for an NFS
    cell without counters, and `not NFS` for lustre, and only an NFS cell's
    mark adds the same text to its readout, in the one-point rate dots and in
    the rate axis chart, where the 4-rank repeats made 400 and 401 calls over 400
    stats, a range that reads as 1 at 3 digits. The 8-rank repeats made 0, 2,
    and 4 calls over 40,000 stats, and the 16-rank repeat 2, which read
    0.00005 (0–0.0001) and 0.00005 in the table and the readout, since a value
    keeps 3 significant digits however small. The column's head can wrap,
    also when its values are all numbers and it aligns right. With no shown
    NFS system the column is left out. docs/dashboards.md quotes the nfs readout
    as its example."""

    def rate_chart(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        (fig,) = [
            list(walk(n))
            for n in nodes
            if n["tag"] == "figure"
            and any(h["tag"] == "h4" and text(h) == "Stat op rate" for h in walk(n))
        ]
        return fig

    nodes, _ = drawn(nfs_runs, STAT)
    (table, *_) = [n for n in nodes if n["attrs"].get("class") == "nums"]
    head, *rows = [
        [text(c) for c in r["children"]] for r in walk(table) if r["tag"] == "tr"
    ]
    calls = head.index("NFS metadata calls per op")
    assert {r[0]: r[calls] for r in rows} == {
        "nfs": "0 (0–0.15)",
        "nfs2": "0",
        "old": "not recorded",
        "lustre": "not NFS",
    }
    titles = [text(n) for n in rate_chart(nodes) if n["tag"] == "title"]
    assert [t for t in titles if "NFS" in t] == [
        (
            "nfs median: 200 lookups/s, 200 lookups/s to 200 lookups/s, 3 repeats, "
            "0 (0–0.15) NFS metadata calls per op"
        ),
        (
            "nfs2 median: 200 lookups/s, 200 lookups/s to 200 lookups/s, 1 repeat, "
            "0 NFS metadata calls per op"
        ),
    ]
    doc = (Path(__file__).parents[2] / "docs" / "dashboards.md").read_text()
    assert "`0 (0–0.15) NFS metadata calls per op`" in doc
    hidden, _ = drawn(nfs_runs, f"{STAT}&hide=nfs&hide=nfs2&hide=old")
    (table, *_) = [n for n in hidden if n["attrs"].get("class") == "nums"]
    assert "NFS metadata calls per op" not in text(table)
    two = nfs_stat("nfs4", 0, [IN_FORCE] * 2)
    four = [nfs_stat("nfs4", k, [IN_FORCE] * 2, 4) for k in (400, 401)]
    eight = [
        on_mount(rec("metadata.stat", "stat", 8, 2, 5_000), "nfs4", k, [IN_FORCE] * 2)
        for k in (0, 2, 4)
    ]
    sixteen = on_mount(
        rec("metadata.stat", "stat", 16, 2, 2_500), "nfs4", 2, [IN_FORCE] * 2
    )
    out = graphs_report(tmp_path, nfs=[two, *four, *eight, sixteen])
    nodes, _ = drawn(out, STAT)
    labels = [
        n["attrs"]["aria-label"]
        for n in rate_chart(nodes)
        if n["attrs"].get("class") == "hit"
    ]
    assert [lb.split(", ")[-2:] for lb in labels] == [
        ["2 ranks · 2 nodes · 1 rank/node", "0 NFS metadata calls per op)"],
        ["4 ranks · 2 nodes · 2 ranks/node", "1 NFS metadata call per op)"],
        [
            "8 ranks · 2 nodes · 4 ranks/node",
            "0.00005 (0–0.0001) NFS metadata calls per op)",
        ],
        ["16 ranks · 2 nodes · 8 ranks/node", "0.00005 NFS metadata calls per op)"],
    ]
    (table, *_) = [n for n in nodes if n["attrs"].get("class") == "nums"]
    head, *rows = [r["children"] for r in walk(table) if r["tag"] == "tr"]
    calls = [text(c) for c in head].index("NFS metadata calls per op")
    assert head[calls]["attrs"].get("class") == "wrap num"
    assert [(text(r[1]), text(r[calls])) for r in rows] == [
        ("2r·2n", "0"),
        ("4r·2n", "1"),
        ("8r·2n", "0.00005 (0–0.0001)"),
        ("16r·2n", "0.00005"),
    ]


@needs_node
def test_reversed_p50_and_max_winners_name_both_statistics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """a saves in 200 ms but once stalls 5 s, and b always takes 400 ms, so a
    wins the p50 that the side-by-side row reads and b the max that the
    scoreboard ranks. The torch_save card and its scoreboard label state both
    statistics and why each is read, and workflow.copy_tree, whose answers read
    the p50 that its scoreboard ranks, adds no such line."""

    def saves(ns: int, max_ns: int) -> list[RunRecord]:
        out = []
        for r in repeats(
            3,
            "checkpoint.torch_save",
            "save",
            2,
            2,
            5,
            duration_ns=ns,
            nbytes=2**30,
            params={"writer": "all_ranks", "device": "cpu"},
        ):
            (phase,) = r.phases
            latency = phase.latency.model_copy(update={"max_ns": max_ns})
            phase = phase.model_copy(update={"latency": latency})
            out.append(r.model_copy(update={"phases": [phase]}))
        return out

    second = 10**9
    out = graphs_report(
        tmp_path,
        a=[*saves(second, 5 * second), *workflow(2, True)],
        b=[*saves(2 * second, 2 * second // 5), *workflow(1, True)],
    )
    capsys.readouterr()
    runs = [f"--run={n}={tmp_path / n}" for n in "ab"]
    assert main(["report", *runs, "--out", str(tmp_path / "text")]) == 0
    (side,) = [
        ln.split()
        for ln in capsys.readouterr().out.splitlines()
        if ln.startswith("checkpoint.torch_save ranks=2 save latency p50")
    ]
    assert (side[5:7], side[12:14], side[19]) == (
        ["200", "ms"],
        ["400", "ms"],
        "2.00x",
    )
    why = (
        "Answers and side-by-side rows read the p50, the typical save; the "
        "scoreboard ranks the max, the slowest whole save, commit included, since "
        "a checkpoint lasts until its last save ends."
    )

    def said(b: str, cls: str) -> list[str]:
        nodes, _ = drawn(out, f"?view=bench&b={b}")
        return [text(n) for n in nodes if n["attrs"].get("class") == cls]

    assert said("checkpoint.torch_save", "claim") == [
        "2 of 2 systems have this cell at 2r·2n"
    ]
    assert why in said("checkpoint.torch_save", "caption")
    assert not [c for c in said("workflow.copy_tree", "caption") if "ranks" in c]
    page = (out / "explorer" / "graphs.html").read_text()
    labels = {
        text(n): n["attrs"].get("title")
        for n in walk(dom(page, "", "overview"))
        if n["tag"] == "span" and text(n).startswith(("checkpoint.", "workflow."))
    }
    assert labels == {
        "checkpoint.torch_save · latency max ↓": why,
        "workflow.copy_tree · latency p50 ↓": None,
    }
