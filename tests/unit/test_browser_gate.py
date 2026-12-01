# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The graphs page in a real headless Chromium at 1900 by 1000 px, for what the
fake DOM cannot show: the selected placement's answer, the hover readout and
Shift-click of the pointer at a mark's measured center, the agent scale ticks and
lane labels as laid out, the drawer's separate axes for latency populations
that differ, the lead's tables inside their column at 1440 and 1920 px, a
check cell's phrases kept whole, the shell at 390 px, where the rail folds
behind its button, and at 1280 px, an open menu below 720 px, a sticky
scoreboard header at 700 px, a window that crosses 720 px or changes width below
it, and the job page's ranks side file served over HTTP, drawn only when its
bytes match its record's sha256. Each test skips without a Chromium, as
`support.browser` finds it. The module runs with the integration tests: on CI
the setup that starts Chromium takes 12 to 14 s, and the wrapped facet columns
test, which builds 192 records, 4 to 9 s."""

import functools
import gzip
import hashlib
import http.server
import itertools
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from support.browser import SHIFT, Browser, file_url, find_chrome
from support.catalog_fixtures import (
    MIB,
    SECOND,
    check,
    checkpoint_load,
    data,
    list_cells,
    metadata,
    paced_list,
    rec,
    repeats,
    replicate,
    report,
)
from support.fakes import run_on_fake_clock
from support.records import make_phase, make_record
from test_agent_cost import density_control
from test_agent_scoreboard import page as agent_cost_page
from test_agent_swarm_cards import (
    AGENTS,
    LOCKSTEP,
    PHASES,
    agent_evidence,
    lockstep_board_records,
    paired_agents,
    paired_page,
    sweep,
)
from test_caption_outcomes import board as polled_board
from test_caption_outcomes import polled
from test_catalog import fio_match
from test_cli_report_out import BOARD_ID, _write_board_race_record
from test_graphs_page import built_page, check_label_report
from test_overview import AMD, facts_report, system
from test_run_page import ten_intervals
from test_scale_stats import SCALE_CARDS, mkdir_worst_op_records, scale_cards
from test_scale_stats import records as scale_records

from prism_bench.cli import main
from prism_bench.errors import ErrorKind
from prism_bench.record import (
    ErrorInfo,
    HistogramRecord,
    RankDetailRecord,
    RanksFile,
    RanksPhaseRecord,
    RunRecord,
    SideFile,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    chrome = find_chrome()
    if chrome is None:
        pytest.skip("no Chromium: set PRISM_CHROME or put chromium on PATH")
    b = Browser(chrome, 1900, 1000)
    yield b
    b.close()


def show(browser: Browser, out: Path, search: str) -> None:
    browser.open(file_url(out / "explorer" / "graphs.html", search))
    assert browser.errors == []


# Each laid-out element as [text, left, top, right, bottom] in CSS px and whether
# it shows: drawn with nonzero opacity and size, and inside the viewport.
BOX = (
    "const box = (e) => { const r = e.getBoundingClientRect();"
    " const seen = e.checkVisibility({opacityProperty: true, visibilityProperty: true})"
    " && r.width > 0 && r.height > 0 && r.left >= 0 && r.top >= 0"
    " && r.right <= innerWidth && r.bottom <= innerHeight;"
    " return [e.textContent, r.left, r.top, r.right, r.bottom, seen]; };"
)


def apart(boxes: list[list[Any]]) -> bool:
    """Whether every box shows and no two overlap."""
    return all(b[5] for b in boxes) and all(
        a[3] <= b[1] or b[3] <= a[1] or a[4] <= b[2] or b[4] <= a[2]
        for i, a in enumerate(boxes)
        for b in boxes[i + 1 :]
    )


@pytest.fixture(scope="module")
def reads(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return report(tmp_path_factory.mktemp("reads"), a=data(1), b=data(2))


def test_shift_click_at_a_marks_center_pins_it_and_hover_reads_it(
    browser: Browser, reads: Path
) -> None:
    """a's 1 MiB mark of the data.read throughput lead: the pointer at its center
    shows the 1 MiB readout, and a Shift-click there pins that mark's cell, with
    no synthetic click on the element."""
    show(browser, reads, "?view=bench&b=data.read")
    center = (
        "(() => { const m = document.querySelector("
        '\'.fig svg [data-pin][data-series="a"][data-x="1 MiB"]\');'
        " const r = m.getBoundingClientRect();"
        " return [m.dataset.pin, (r.left + r.right) / 2, (r.top + r.bottom) / 2]; })()"
    )
    tip = (
        f"(() => {{ {BOX} return [...document.querySelectorAll('.tip')]"
        ".map(box).filter((b) => b[5]).map((b) => b[0]); })()"
    )
    place = "3 repeats, 8 ranks · 2 nodes · 4 ranks/node"
    a = f"1.68 GB/s a (1.68 GB/s to 1.68 GB/s, {place})"
    b = f"3.36 GB/s b (3.36 GB/s to 3.36 GB/s, {place})"
    pin, x, y = browser.eval(center)
    browser.move(x, y)
    assert browser.eval(tip) == [f"1 MiB{a}{b}"]
    browser.click(x, y, SHIFT)
    assert browser.eval("new URLSearchParams(location.search).getAll('pin')") == [pin]
    assert browser.eval(
        "[...document.querySelectorAll('#drawer .dpin')].map((n) => n.textContent)"
    ) == [PINNED]
    again, x, y = browser.eval(center)
    browser.move(1, 1)
    browser.move(x, y)
    assert (again, browser.eval(tip)) == (pin, [f"1 MiB{a}{b}"])


def svg_texts_of(browser: Browser, title: str) -> list[dict[str, list[list[Any]]]]:
    """Scroll each SVG of the first chart titled `title` into view. Return its
    text boxes with whether each fits inside the SVG, and the end labels with
    their `tspan` counts."""
    return list(
        browser.eval(
            f"(() => {{ {BOX} const f = [...document.querySelectorAll('.fig')]"
            f".find((n) => n.querySelector('h4').textContent === {json.dumps(title)});"
            " return [...f.querySelectorAll('svg')].map((svg) => {"
            " svg.scrollIntoView({block: 'center'}); const s = svg.getBoundingClientRect();"
            " const texts = [...svg.querySelectorAll('text')].map((t) => { const b = box(t);"
            " return [...b, b[1] >= s.left && b[2] >= s.top"
            " && b[3] <= s.right && b[4] <= s.bottom]; });"
            " const ends = [...svg.querySelectorAll('text.end')]"
            " .map((t) => [t.textContent, t.querySelectorAll('tspan').length]);"
            " return {texts, ends}; }); })()"
        )
    )


def texts_of(browser: Browser, title: str) -> list[list[Any]]:
    """The text boxes of the first SVG in the chart titled `title`."""
    return svg_texts_of(browser, title)[0]["texts"]


WIDTH_WITH_NARROW_STRIP_NOTE_MARGIN = 1100


def test_strip_notes_neither_overlap_nor_leave_the_chart(
    browser: Browser, tmp_path: Path
) -> None:
    """Each system's Conda strip row counts 24 rank observations from 8
    ranks across 3 repeats. The note wraps inside the SVG and the texts stay
    apart."""
    out = report(
        tmp_path,
        **{
            name: repeats(
                3,
                "workflow.conda",
                "install",
                8,
                2,
                1,
                duration_ns=10 * SECOND,
                params={"spec": "spec.txt", "events": 1},
            )
            for name in ("a", "b")
        },
    )
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"height": 1000, "deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": WIDTH_WITH_NARROW_STRIP_NOTE_MARGIN, **size})
    try:
        show(browser, out, "?view=bench&b=workflow.conda")
        got = texts_of(browser, "Install per-rank time")
    finally:
        browser.call(resize, {"width": 1900, **size})
    assert apart(got)
    assert all(t[6] for t in got)
    notes = [t for t in got if t[0].startswith("median")]
    assert [t[0] for t in notes] == [
        "median 10.0 s24 rank observations:8 ranks × 3 repeats"
    ] * 2


@pytest.fixture(scope="module")
def scale_charts(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two systems at four mkdir placements and three 64 MiB write placements."""
    return report(
        tmp_path_factory.mktemp("scale-charts"),
        **{
            system: [
                *scale_records(
                    "metadata.mkdir",
                    "mkdir",
                    (1, 10, 3),
                    (2, 10, 3),
                    (6, 10, 3),
                    (7, 10, 3),
                    system=system,
                    factor=factor,
                ),
                *scale_records(
                    "data.write",
                    "write-67108864",
                    (2, 10, 3),
                    (3, 10, 3),
                    (4, 10, 3),
                    system=system,
                    factor=factor,
                ),
            ]
            for system, factor in (("a", 1), ("b", 2))
        },
    )


@pytest.mark.parametrize(
    ("benchmark", "title", "labels"),
    [
        (
            "metadata.mkdir",
            "Mkdir latency",
            (("a", "b"),) * 3,
        ),
        (
            "metadata.mkdir",
            "Mkdir rank spread",
            (("a", "b", "median rank"),) * 3,
        ),
        (
            "data.write",
            "Write stragglers",
            (
                ("20r·2n", "30r·3n", "40r·4n", "median node", "slow-node test"),
                ("20r·2n", "30r·3n", "40r·4n", "median rank"),
            )
            * 2,
        ),
    ],
    ids=["latency", "rank-spread", "stragglers"],
)
def test_scale_charts_keep_texts_apart_and_inside(
    browser: Browser,
    scale_charts: Path,
    benchmark: str,
    title: str,
    labels: tuple[tuple[str, ...], ...],
) -> None:
    """Every plot's texts show apart within its SVG. End and reference labels
    each fit on one line. The support rank spread panels share a row, and the
    stragglers tables fit inside the chart's column.
    """
    show(browser, scale_charts, f"?view=bench&b={benchmark}")
    if title == "Mkdir rank spread":
        tops = browser.eval(
            "[...document.querySelectorAll('.support .stat-panel')]"
            ".map((p) => p.getBoundingClientRect().top)"
        )
        assert len(tops) == 3 and len(set(tops)) == 1, tops
    plots = [plot for plot in svg_texts_of(browser, title) if plot["texts"]]
    assert len(plots) == len(labels)
    for plot, expected in zip(plots, labels, strict=True):
        texts = plot["texts"]
        assert apart(texts), texts
        assert all(t[6] for t in texts), texts
        assert sorted(plot["ends"]) == [[label, 0] for label in sorted(expected)]
    if benchmark == "data.write":
        tables = browser.eval(
            "[...document.querySelectorAll('.stragglers-block table')].map((t) => {"
            " const column = t.closest('.fig').parentElement.getBoundingClientRect();"
            " const r = t.getBoundingClientRect();"
            " return r.width > 0 && r.height > 0"
            " && column.left <= r.left && r.right <= column.right"
            " && column.top <= r.top && r.bottom <= column.bottom; })"
        )
        assert tables == [True] * 6


def test_stragglers_worst_line_and_lockstep_ops_in_chrome(
    browser: Browser, tmp_path: Path
) -> None:
    mkdir = mkdir_worst_op_records()
    out = built_page(tmp_path, a=[*mkdir, *lockstep_board_records()])
    show(browser, out, "?view=bench&b=metadata.mkdir")
    assert browser.eval(
        "[...document.querySelectorAll('.stragglers-tables p.note')]"
        ".map((p) => p.textContent)"
    ) == ["worst observed across repeats: 4 ms in repeat 2"]
    assert browser.eval(
        "[...document.querySelectorAll('.stragglers-tables a')]"
        ".map((a) => a.getAttribute('href'))"
    ) == [f"job.html?rid={mkdir[1].run_id}&ph=0"]

    show(browser, out, "?view=bench&b=swarm.board")
    visibility = (
        "const fig = [...document.querySelectorAll('figure')].find((f) => "
        "f.querySelector('h4')?.textContent === 'Visibility stragglers');"
    )
    assert browser.eval(
        f"(() => {{ {visibility} "
        "return [...fig.querySelector('.stragglers-tables table').rows]"
        ".map((r) => [...r.cells].map((c) => c.textContent)); })()"
    ) == [
        ["rank", "node", "latency", "errno"],
        ["3", "h1", "2 ms", ""],
        ["1", "h0", "1 ms", ""],
    ]
    assert browser.eval(
        f"(() => {{ {visibility} return fig.querySelector('.stragglers-plots p.note')"
        ".textContent; })()"
    ) == (
        "Node and rank rates are unavailable, since working ranks share the "
        "lockstep round rate."
    )


def test_side_statistic_panels_stack_with_staggered_ticks(
    browser: Browser, scale_charts: Path
) -> None:
    show(browser, scale_charts, "?view=bench&b=metadata.mkdir")
    side_plots, support_heads = browser.eval(
        "(() => { const side = document.querySelector('.dossier aside');"
        " const s = side.getBoundingClientRect();"
        " const plots = [...side.querySelectorAll('.stat-panel')].map((panel) => {"
        " const svg = panel.querySelector('svg'); const r = svg.getBoundingClientRect();"
        " const ticks = [...svg.querySelectorAll('text.ink3[text-anchor=middle]')];"
        " return {head: panel.querySelector('.stat-head').textContent,"
        " left: r.left, top: r.top, bottom: r.bottom, width: r.width,"
        " fits: r.left >= s.left && r.right <= s.right, height: svg.viewBox.baseVal.height,"
        " ticks: ticks.map((t) => t.textContent), rows: new Set(ticks.map((t) => t.getAttribute('y'))).size}; });"
        " const heads = [...document.querySelectorAll('.support .stat-head')];"
        " return [plots, heads.map((h) => h.textContent)]; })()"
    )
    assert [p["head"] for p in side_plots] == ["p50", "p90", "p99"]
    assert support_heads == ["slowest rank", "10th percentile rank", "fastest rank"]
    assert [(p["fits"], p["height"]) for p in side_plots] == [(True, 146)] * 3
    assert all(
        p["ticks"] == ["10r·1n", "20r·2n", "60r·6n", "70r·7n"] for p in side_plots
    )
    assert all(p["rows"] >= 2 for p in side_plots)
    assert len({(p["left"], p["width"]) for p in side_plots}) == 1
    assert all(a["bottom"] <= b["top"] for a, b in itertools.pairwise(side_plots))


@pytest.fixture(scope="module")
def one_scale_system(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return scale_cards(tmp_path_factory.mktemp("one-scale-system"))


@pytest.mark.parametrize("benchmark", [b for b, _, _ in SCALE_CARDS])
def test_side_chart_ends_within_200_px_of_lead_column(
    browser: Browser, one_scale_system: Path, benchmark: str
) -> None:
    show(browser, one_scale_system, f"?view=bench&b={benchmark}")
    found = browser.eval(
        "[...document.querySelectorAll('.dossier')].map((part) => {"
        " const lead = part.querySelector('.span8');"
        " const fig = part.querySelector('aside figure:has(svg[role])');"
        " return fig && lead && fig.getBoundingClientRect().bottom"
        " - lead.getBoundingClientRect().bottom; })"
    )
    assert found and all(px is not None and px <= 200 for px in found), found


@pytest.fixture(scope="module")
def agent_swarm_charts(tmp_path_factory: pytest.TempPathFactory) -> Path:
    agents = [r for b in AGENTS for r in paired_agents(b, ranks_per_node=10)]
    swarm = [
        r for b, phases in PHASES.items() if b not in AGENTS for r in sweep(b, phases)
    ]
    shared = {"path": "/A", "path_template": "/A", "fs_type": "nfs4"}
    other = {"path": "/B", "path_template": "/B", "fs_type": "ext4"}
    first = [
        r.model_copy(update={"target": r.target.model_copy(update=shared)})
        for r in swarm
    ]
    second = [
        r.model_copy(
            update={
                "run_id": f"{r.run_id}-B",
                "target": r.target.model_copy(update=other),
            }
        )
        for r in swarm
        if r.ranks.num_nodes < 8
    ]
    return paired_page(
        tmp_path_factory.mktemp("agent-swarm"),
        agents + first + second,
        agent_evidence(agents, more_classes=True),
    )


@pytest.fixture(scope="module")
def agent_stat_panels(tmp_path_factory: pytest.TempPathFactory) -> Path:
    records = [r for b in AGENTS for r in paired_agents(b, ranks_per_node=10)]
    records = [
        r.model_copy(
            update={
                "phases": [
                    r.phases[0].model_copy(update={"name": "startup"}),
                    *r.phases,
                ]
            }
        )
        for r in records
    ]
    return paired_page(
        tmp_path_factory.mktemp("agent-stat-panels"), records, agent_evidence(records)
    )


_FIGURE_PLOTS = """
(() => [...document.querySelectorAll('.dossier .fig')].map((f) => ({
  title: f.querySelector('h4').textContent,
  plots: [...f.querySelectorAll('svg .hit')].map((h) =>
    h.getBoundingClientRect().height),
  texts: [...f.querySelectorAll('svg text, h4, h5, .stat-head')].map((t) => {
    const r = t.getBoundingClientRect();
    return [t.textContent, r.left, r.top, r.right, r.bottom,
      t.checkVisibility({opacityProperty: true, visibilityProperty: true})
        && r.width > 0 && r.height > 0];
  }).filter((t) => t[5]),
  stats: f.querySelectorAll('.stat-panel').length,
  stacked: !!f.closest('.side') && f.querySelectorAll('.stat-panel').length > 1,
})))()
"""


@pytest.mark.parametrize("width", [1400, 1600])
def test_agent_plots_keep_80_px_and_texts_apart(
    browser: Browser, agent_stat_panels: Path, width: int
) -> None:
    """Two systems draw startup and steady statistics for both agent benchmarks.
    Their plots keep 80 px and their text stays apart at two widths, including
    in the stacked startup rank-spread panels."""
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"height": 1000, "deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": width, **size})
    try:
        for benchmark in AGENTS:
            show(browser, agent_stat_panels, f"?view=bench&b={benchmark}")
            figures = browser.eval(_FIGURE_PLOTS)
            assert any(f["stats"] for f in figures), benchmark
            if benchmark == "agent.session":
                assert any(
                    f["title"] == "Startup rank spread" and f["stacked"]
                    for f in figures
                )
            short = [(f["title"], h) for f in figures for h in f["plots"] if h < 80]
            assert not short, (benchmark, width, short)
            for f in figures:
                boxes = f["texts"]
                assert apart(boxes), (
                    benchmark,
                    width,
                    f["title"],
                    [
                        (a[0], b[0])
                        for i, a in enumerate(boxes)
                        for b in boxes[i + 1 :]
                        if not apart([a, b])
                    ],
                )
    finally:
        browser.call(resize, {"width": 1900, **size})


_STAT_BOXES = """
(() => [...document.querySelectorAll('.stat-panel svg')].map((svg) => {
  const s = svg.getBoundingClientRect();
  const texts = [...svg.querySelectorAll('text')].map((t) => {
    const r = t.getBoundingClientRect();
    return [t.textContent, r.left, r.top, r.right, r.bottom,
      t.checkVisibility() && r.width > 0 && r.height > 0,
      r.left >= s.left && r.right <= s.right && r.top >= s.top && r.bottom <= s.bottom];
  });
  return [svg.closest('.fig').querySelector('h4').textContent, texts];
}))()
"""


@pytest.mark.parametrize(
    ("benchmark", "working_parts"),
    [
        ("agent.session", 1),
        ("agent.tools", 1),
        ("swarm.board", 3),
        ("swarm.checkout", 4),
        ("swarm.eventlog", 5),
        ("swarm.publish", 2),
        ("swarm.sqlite", 1),
        ("swarm.state", 1),
    ],
)
def test_agent_swarm_stat_panels_and_side_charts(
    browser: Browser, agent_swarm_charts: Path, benchmark: str, working_parts: int
) -> None:
    for place in ("", "&place=80r%C2%B78n"):
        show(browser, agent_swarm_charts, f"?view=bench&b={benchmark}{place}")
        assert browser.eval(
            """document.querySelector('[aria-label=Placement] [aria-pressed=true]')
            .textContent"""
        ) == ("80r·8n" if place else "40r·4n")
        plots = browser.eval(_STAT_BOXES)
        assert plots
        for title, boxes in plots:
            assert apart(boxes) and all(t[6] for t in boxes), (title, boxes)
        ratios = browser.eval(
            "[...document.querySelectorAll('.dossier .side')].map((side) => {"
            " const lead = side.parentElement.querySelector('.span8');"
            " return side.lastElementChild.getBoundingClientRect().bottom"
            " - lead.getBoundingClientRect().bottom; })"
        )
        assert ratios and max(ratios) <= 200, ratios
        tables = browser.eval(
            "[...document.querySelectorAll('.stragglers-tables table')].map((t) => {"
            " const r = t.getBoundingClientRect();"
            " const figure = t.closest('figure');"
            " const f = figure.getBoundingClientRect();"
            " return [figure.querySelector('h4').textContent,"
            " t.previousElementSibling.textContent, t.checkVisibility()"
            " && r.width > 0 && r.height > 0"
            " && r.left >= f.left && r.right <= f.right]; })"
        )
        systems = 2 if not place or benchmark in AGENTS else 1
        lockstep = [
            f"{phase.capitalize()} stragglers"
            for b, phase in LOCKSTEP
            if b == benchmark
        ]
        assert [row for title, *row in tables if title not in lockstep] == [
            ["Slowest nodes", True],
            ["Slowest ranks", True],
            ["Slowest recorded ops", True],
        ] * (working_parts * systems)
        assert [row for title, *row in tables if title in lockstep] == [
            ["Slowest recorded ops", True],
        ] * (len(lockstep) * systems)
        if benchmark == "agent.tools":
            assert browser.eval(
                "[...document.querySelectorAll('.fig')].filter((f) =>"
                " f.querySelector('h4').textContent"
                " === 'Steady turn latency by tool class')"
                ".map((f) => [f.clientWidth === f.scrollWidth,"
                " f.querySelectorAll('.stat-panel').length,"
                " ...[...f.querySelectorAll('.facets')].map((r) =>"
                " r.querySelectorAll('.facet').length)]);"
            ) == [[True, 0, 1, 1, 1, 1, 1]]


@pytest.fixture(scope="module")
def agent_facets(tmp_path_factory: pytest.TempPathFactory) -> Path:
    agents = [
        r
        for b in AGENTS
        for r in paired_agents(
            b, nodes_at=(1, 2, 4, 8, 16), local_at=(), ranks_per_node=10
        )
    ]
    raws = agent_evidence(agents, more_classes=True)
    for r in agents:
        if r.scenario == "agent.session":
            for doc in raws[r.run_id]["steady"]:
                total = doc["step_part_ns"]["walk"]["ns"]
                doc["step_part_ns"] = {
                    "walk": {"ns": total // 10_000},
                    "search": {"ns": total // 100},
                    "edit": {"ns": total},
                    "commit": {"ns": total * 10},
                }
    return paired_page(tmp_path_factory.mktemp("agent-facets"), agents, raws)


_FACET_TICKS = """
(title => {
  const f = [...document.querySelectorAll('figure.fig')].find(
    (e) => e.querySelector('h4').textContent === title);
  if (!f) return null;
  const ticks = (svg, anchor) => [...svg.querySelectorAll(
    `text[class=ink3][text-anchor=${anchor}]`)];
  const boxes = (ticks) => ticks.map((t) => {
    const r = t.getBoundingClientRect();
    return [t.textContent, r.left, r.top, r.right, r.bottom,
      t.checkVisibility() && r.width > 0 && r.height > 0];
  });
  return {
    columns: [...f.querySelectorAll('.facet')].map((col) => {
      const svg = col.querySelector('svg');
      const xTicks = ticks(svg, 'middle');
      return [col.querySelector('h5').textContent,
        svg.querySelector('.hit').getBoundingClientRect().height,
        boxes(xTicks), boxes(ticks(svg, 'end')),
        new Set(xTicks.map((t) => t.getAttribute('y'))).size];
    }),
    legends: [...f.querySelectorAll('p.note')].map((p) => p.textContent)
      .filter((s) => s.startsWith('p50 ●')),
    support: !!f.closest('.support'),
  };
})
"""


@pytest.mark.parametrize("width", [1440, 1920])
def test_facet_columns_keep_their_ticks_apart(
    browser: Browser, agent_facets: Path, width: int
) -> None:
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"height": 1000, "deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": width, **size})
    try:
        for benchmark, title, labels in (
            (
                "agent.tools",
                "Steady turn latency by tool class",
                ["view", "search", "list", "test", "edit"],
            ),
            (
                "agent.session",
                "Step time by part along nodes",
                ["walk", "search", "edit", "commit"],
            ),
        ):
            show(browser, agent_facets, f"?view=bench&b={benchmark}")
            chart = browser.eval(f"{_FACET_TICKS}({json.dumps(title)})")
            assert chart is not None, title
            assert chart["support"] == (benchmark == "agent.session")
            assert [c[0] for c in chart["columns"]] == labels
            for label, height, x_ticks, y_ticks, x_baselines in chart["columns"]:
                assert height >= 80, (title, label, height)
                assert len(x_ticks) == 5 and apart(x_ticks), (label, x_ticks)
                if benchmark == "agent.tools":
                    assert x_baselines == 1, (width, label, x_baselines)
                assert len(y_ticks) >= 2 and apart(y_ticks), (label, y_ticks)
            assert chart["legends"] == (
                ["p50 ● · p99 ▲, each pooled over repeats"]
                if benchmark == "agent.tools"
                else []
            )
    finally:
        browser.call(resize, {"width": 1900, **size})


def test_control_end_labels_stay_inside_a_narrow_panel(
    browser: Browser, tmp_path: Path
) -> None:
    placements = (1, 2, 3, 4, 5, 6, 7, 8)
    records = paired_agents(
        "agent.tools",
        nodes_at=placements,
        local_at=placements,
    )
    shared = "shared fixture with an extended system name for the tool latency chart"
    control = "control fixture with an extended system name for the tool latency chart"
    out = built_page(
        tmp_path,
        {"nfs4:/A": shared, "ext4:/B": control},
        agent_evidence(records),
        trial=records,
    )
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"height": 1000, "deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": 1160, **size})
    try:
        show(browser, out, "?view=bench&b=agent.tools")
        panels = browser.eval(
            "(() => { const f = [...document.querySelectorAll('.fig')].find((f) =>"
            " f.querySelector('h4').textContent"
            " === 'Steady turn latency by tool class');"
            " return [...f.querySelectorAll('.stat-panel svg:has(.lmuted.alt)')]"
            ".map((s) => { const r = s.getBoundingClientRect();"
            " const labels = [...s.querySelectorAll('text.end')];"
            " return [r.width, labels.some((l) => l.querySelector('tspan')),"
            " labels.map((l) => [...l.childNodes].map((n) => n.textContent).join(' ')),"
            " labels.every((l) => { const b = l.getBoundingClientRect();"
            " return l.checkVisibility() && b.width > 0 && b.height > 0"
            " && b.left >= r.left && b.right <= r.right"
            " && b.top >= r.top && b.bottom <= r.bottom; })]; }); })()"
        )
        assert panels and all(w < 650 for w, *_ in panels), panels
        for _, wrapped, labels, inside in panels:
            assert wrapped and inside, panels
            assert f"trial {control} node-local control" in [
                label.replace("- ", "-") for label in labels
            ], panels
    finally:
        browser.call(resize, {"width": 1900, **size})


def test_latency_mark_is_a_focusable_svg_link(
    browser: Browser, scale_charts: Path
) -> None:
    """Enter leaves the focused link in place for its native action. Shift-click
    cancels navigation and pins the cell. The focused link also accepts p.
    """
    show(browser, scale_charts, "?view=bench&b=metadata.mkdir")
    target = (
        "[...document.querySelectorAll('.fig')]"
        ".find((n) => n.querySelector('h4').textContent === 'Mkdir latency')"
        ".querySelector('svg a')"
    )
    assert browser.eval(
        f"(() => {{ const a = {target}; const mark = a.firstElementChild; a.focus();"
        " a.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true}));"
        " return [a.namespaceURI, a.getAttribute('href'), a.tabIndex,"
        " mark.hasAttribute('tabindex'), document.activeElement === a]; })()"
    ) == [
        "http://www.w3.org/2000/svg",
        "job.html?rid=metadata.mkdir-20260928T120000Z-9c4a6300&ph=0#ranks-view",
        0,
        False,
        True,
    ]
    pin, canceled = browser.eval(
        f"(() => {{ const a = {target}; const mark = a.firstElementChild;"
        " const click = new MouseEvent('click', {shiftKey: true, bubbles: true, cancelable: true});"
        " return [a.dataset.pin, !mark.dispatchEvent(click)]; })()"
    )
    assert canceled
    assert browser.eval("new URLSearchParams(location.search).getAll('pin')") == [pin]
    browser.eval(
        f"(() => {{ const a = {target}; a.focus();"
        " a.dispatchEvent(new KeyboardEvent('keydown', {key: 'p', bubbles: true})); })()"
    )
    assert browser.eval("new URLSearchParams(location.search).getAll('pin')") == []


def creates(
    out: Path, scales: dict[str, int], per_rank: dict[int, int] | None = None
) -> Path:
    """metadata.create on each named system at each rank count of `per_rank` on
    2 nodes, 2r·2n and 8r·2n by default, with and without `fsync_dir`, at its
    scale times that count's ops per rank."""
    runs = {
        name: [
            r
            for fsync in (False, True)
            for ranks, ops in (per_rank or {2: 5_000, 8: 3_375}).items()
            for r in repeats(
                3,
                "metadata.create",
                "create",
                ranks,
                2,
                ops * scale,
                params={"fsync_dir": fsync},
            )
        ]
        for name, scale in scales.items()
    }
    return report(out, **runs)


@pytest.fixture(scope="module")
def four(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """a, b, c, and d at 4, 3, 2, and 1 times the base rate."""
    return creates(tmp_path_factory.mktemp("four"), {"a": 4, "b": 3, "c": 2, "d": 1})


def test_four_system_emphasis_panels_keep_their_ticks_apart(
    browser: Browser, four: Path
) -> None:
    """The metadata.create Dossier lead draws one emphasis panel per system,
    each with two facet columns, and in every column the 2r·2n and 8r·2n tick
    labels show whole and apart."""
    show(browser, four, "?view=bench&b=metadata.create")
    cols = browser.eval(
        f"(() => {{ {BOX} const f = document.querySelector('.fig');"
        " return [...f.querySelectorAll('.emph-panel svg')].map((s) => {"
        " s.scrollIntoView({block: 'center'});"
        " return [...s.querySelectorAll('text.ink3[text-anchor=middle]')].map(box);"
        " }).filter((c) => c.length); })()"
    )
    assert [[t[0] for t in c] for c in cols] == [
        ["2 ranks2 nodes × 1", "8 ranks2 nodes × 4"]
    ] * 8
    assert all(apart(c) for c in cols)


def test_four_system_emphasis_grid_fits_one_window(
    browser: Browser, four: Path
) -> None:
    """Four rows of emphasis panels fit between the bars of a 1000 px window."""

    def grid(search: str) -> list[Any]:
        show(browser, four, f"?view=bench&b=metadata.create{search}")
        browser.eval("document.fonts.ready")
        return list(
            browser.eval(
                "(() => { const g = document.querySelector('.fig .emph');"
                " return [[...g.querySelectorAll('.facet > svg')]"
                ".map((s) => [s.getAttribute('width'), s.getAttribute('height')]),"
                " g.getBoundingClientRect().height]; })()"
            )
        )

    sizes, height = grid("")
    assert height <= 860
    assert sizes == [["528", "146"]] * 8
    sizes, height = grid("&facet:metadata.create:create:fsync_dir=true")
    assert height <= 860
    assert sizes == [["344", "360"]] * 4


def test_five_system_emphasis_plots_keep_80_px(
    browser: Browser, tmp_path: Path
) -> None:
    """Five rows of facets leave 80 px for each plot inside a 146 px SVG."""
    out = creates(tmp_path, {"a": 5, "b": 4, "c": 3, "d": 2, "e": 1})
    show(browser, out, "?view=bench&b=metadata.create")
    heights = browser.eval(
        "[...document.querySelector('.fig .emph').querySelectorAll('.facet > svg')]"
        ".map((s) => s.querySelector('.hit').getAttribute('height'))"
    )
    assert heights == ["80"] * 10


def test_wrapped_facet_columns_count_as_plot_rows(
    browser: Browser, tmp_path: Path
) -> None:
    """From 2 to 256 ranks each panel wraps to two rows of 146 px SVGs."""
    # The widths come from the rank counts alone. Few ops a rank keep the 192
    # records cheap to build, since each record pools every op's latency.
    ranks = {2**k: 10 for k in range(1, 9)}
    out = creates(tmp_path, {"a": 4, "b": 3, "c": 2, "d": 1}, ranks)
    show(browser, out, "?view=bench&b=metadata.create")
    rows = browser.eval(
        "[...document.querySelector('.fig').querySelectorAll('.emph-panel')]"
        ".map((p) => [...p.querySelectorAll('.facets')]"
        ".map((r) => [...r.querySelectorAll('.facet > svg')]"
        ".map((s) => s.getAttribute('height'))))"
    )
    assert rows == [[["146"], ["146"]]] * 4


# The drawer's row for that pin, a cell outside the headline that the card's
# file_size and io_mode pickers reach, so the drawer draws it.
PINNED = (
    "a · data.read read · file_size=1 MiB · io_mode=buffered · 8r·2n · 1 MiB per op×"
)


def side(browser: Browser) -> dict[str, Any]:
    """The first Dossier side panel's claim, answer tiles, and pins."""
    return dict(
        browser.eval(
            "(() => { const s = document.querySelector('.span4.side');"
            " const all = (q) => [...s.querySelectorAll(q)];"
            " return {claim: all('.claim').map((n) => n.textContent),"
            " median: all('.answer').map((n) => Number(n.dataset.median)),"
            " tiles: all('.answer').map((n) => n.children[1].textContent),"
            " pins: [...new Set(all('.answers [data-pin]').map((n) => n.dataset.pin))]}; })()"
        )
    )


def test_selected_spread_cell_is_the_answer_on_screen(
    browser: Browser, tmp_path: Path
) -> None:
    """At 8r·8n the side panel shows the Spread cell's p99 list latency of
    44,444 ns and shares its pin with the lead chart. At 8r·2n the side panel
    shows the Pack cell's 62,500 ns and its pin."""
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
    place_pins = (
        "Object.fromEntries(JSON.parse(document.getElementById('graphs-view')"
        ".textContent).benchmarks.find((b) => b.name === 'metadata.list')"
        ".parts[0].numbers.map((n) => [n.place, n.pin]))"
    )
    lead_pins = (
        "[...document.querySelector('.fig').querySelectorAll('[data-pin]')]"
        ".map((n) => n.dataset.pin)"
    )
    show(browser, out, "?view=bench&b=metadata.list&place=8r·8n")
    pins = browser.eval(place_pins)
    spread = side(browser)
    assert spread["median"] == [44444]
    assert spread["claim"] == ["1 of 1 systems have this cell at 8r·8n"]
    assert spread["pins"] == [pins["8r·8n"]]
    assert pins["8r·8n"] in browser.eval(lead_pins)
    show(browser, out, "?view=bench&b=metadata.list&place=8r·2n")
    pack = side(browser)
    assert pack["median"] == [62500]
    assert pack["pins"] == [pins["8r·2n"]]


def test_a_held_pick_survives_hiding_a_system_by_its_chip(
    browser: Browser, tmp_path: Path
) -> None:
    """At 4r·1n, the held pick of 32 files per rank shows p99 list latencies of
    23.8 µs for a and 15.6 µs for b. Hiding b by its chip keeps a's answer, and
    reopening the URL restores that view. Removing the hide from the URL
    restores both answers. The scoreboard shows 168k and 256k listings/s."""
    rows: dict[str, list[tuple[int, int, int, int, int]]] = {}
    for name, (r128, r32) in {"a": (95_100, 168_000), "b": (127_000, 256_000)}.items():
        rows[name] = [(4, 1, 128, r128 // 4, 10**9), (4, 1, 32, r32 // 4, 10**9)]
        rows[name] += [(1, 1, 32, r32 // 8, 10**9), (2, 1, 32, r32 // 4, 10**9)]
    out = replicate(list_cells(tmp_path, rows))
    pick = "pin:metadata.list:list:files_per_rank=32"
    show(browser, out, f"?view=bench&b=metadata.list&place=4r·1n&{pick}")
    both = side(browser)
    assert both["tiles"] == ["p99 23.8 µs", "p99 15.6 µs"]
    assert both["claim"] == ["b leads p99 at 4r·1n: 15.6 µs vs 23.8 µs"]
    chip = (
        "(() => { const b = [...document.querySelectorAll('button')]"
        ".find((e) => e.textContent.trim() === 'b'); const r = b.getBoundingClientRect();"
        " return [(r.left + r.right) / 2, (r.top + r.bottom) / 2]; })()"
    )
    browser.click(*browser.eval(chip))
    assert side(browser)["tiles"] == ["p99 23.8 µs"]
    hidden = browser.eval("decodeURIComponent(location.search)")
    assert "hide=b" in hidden
    assert pick in hidden
    show(browser, out, hidden)
    assert side(browser)["tiles"] == ["p99 23.8 µs"]
    show(browser, out, hidden.replace("&hide=b", "").replace("hide=b&", ""))
    assert side(browser) == both
    show(browser, out, f"?place=4r·1n&pick=metadata.list&{pick}")
    assert browser.eval(
        "[...document.querySelectorAll('#overview td.score')]"
        ".map((n) => n.children[0].textContent)"
    ) == ["168k*", "256k*"]


@pytest.fixture(scope="module")
def agents(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """agent.session steady at 2, 8, and 32 agents from 2 and 8 ranks on 2 nodes
    at 1 and 4 agents per rank, each placement at its own rate."""
    records = [
        r
        for ranks, per, ops in ((2, 1, 100), (2, 4, 120), (8, 1, 60), (8, 4, 80))
        for r in repeats(
            3,
            "agent.session",
            "steady",
            ranks,
            2,
            ops,
            params={"agents_per_rank": per, "share": "private"},
        )
    ]
    return report(tmp_path_factory.mktemp("agents"), a=records)


@pytest.mark.parametrize(
    ("search", "ticks"),
    [
        (
            "?view=bench&b=agent.session",
            [
                "2 agents2r·2n · 1/rank · 1/node",
                "8 agents2r·2n · 4/rank · 4/node8r·2n · 1/rank · 4/node",
                "32 agents8r·2n · 4/rank · 16/node",
            ],
        ),
        (
            "?view=board&pick=agent.session",
            ["2 agents2r·2n", "8 agents2r·2n8r·2n", "32 agents8r·2n"],
        ),
    ],
    ids=["dossier", "board"],
)
def test_agent_ticks_and_lane_labels_read_apart(
    browser: Browser, agents: Path, search: str, ticks: list[str]
) -> None:
    """In the Dossier lead and the Board tile, every agents tick is laid out with
    its placements, each with its agents per rank and per node, and none
    overlaps another. Each end label names its statistic and agents per rank.
    At 8 agents each statistic has a mark for each lane. The Board tile is too narrow
    to keep its long labels 6 px apart, so each tick there reads its short form,
    its placements without agents per rank or per node."""
    show(browser, agents, search)
    got = browser.eval(
        f"(() => {{ {BOX} const f = document.querySelector('.fig');"
        " const all = (q) => [...f.querySelectorAll(q)];"
        " return {ticks: all('text.ink3[text-anchor=middle]').map(box),"
        " ends: all('text.end').map(box),"
        " eight: all('[data-x^=\"8 agents\"]').map((m) =>"
        " [m.dataset.stat, m.dataset.series, ...box(m).slice(1)])}; })()"
    )
    assert [t[0] for t in got["ticks"]] == ticks
    assert all(t[3] > t[1] for t in got["ticks"])
    assert apart(got["ticks"])
    assert sorted(e[0] for e in got["ends"]) == [
        "max 1/rank",
        "max 4/rank",
        "p50 1/rank",
        "p50 4/rank",
        "p90 1/rank",
        "p90 4/rank",
        "p99 1/rank",
        "p99 4/rank",
    ]
    assert apart(got["ends"])
    assert len(got["eight"]) == 8
    for stat in ("p50", "p90", "p99", "max"):
        marks = [m[1:] for m in got["eight"] if m[0] == stat]
        assert sorted(m[0] for m in marks) == ["a · 1/rank", "a · 4/rank"]
        assert apart(marks)


def fio_1m(scale: int) -> list[Any]:
    """3 repeats of fio's 1 MiB request section at 1r·1n, 1,000 requests over
    `scale`."""
    ops = 1000 // scale
    return repeats(
        3, "fio.job", "seqread-1m", 1, 1, ops, nbytes=ops * MIB, params={"job": "seq"}
    )


@pytest.fixture(scope="module")
def fio_reads(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    """The report of fio 1 MiB requests and data.read on a and b, and the pin of
    each system's fio cell and 64 MiB direct read at 2r·2n."""
    out = report(
        tmp_path_factory.mktemp("fio"), a=fio_1m(1) + data(1), b=fio_1m(2) + data(2)
    )
    return out, {
        f"{s} {what}": f"{s} · {label}"
        for s in "ab"
        for what, label in (
            ("fio", "fio.job seqread-1m · 1r·1n"),
            ("read", "data.read read · file_size=64 MiB · io_mode=direct · 2r·2n"),
        )
    }


def drawer(
    browser: Browser, fio_reads: tuple[Path, dict[str, str]], *names: str
) -> Any:
    """Each drawer panel's label, its CDF's box, and the class of each CDF line,
    with the pins of `names` open."""
    out, labels = fio_reads
    show(browser, out, "?view=bench&b=fio.job")
    keys = browser.eval(
        "(() => { const v = JSON.parse(document.getElementById('graphs-view')"
        ".textContent); return Object.fromEntries(Object.keys(v.series_data)"
        ".map((k) => [v.pins[k].label, k])); })()"
    )
    pins = "&".join(f"pin={keys[labels[n]]}" for n in names)
    show(browser, out, f"?drawer=open&{pins}")
    return browser.eval(
        f"(() => {{ {BOX} return [...document.querySelectorAll('.dpanel')].map((p) =>"
        " { const cdf = p.querySelector('figure');"
        " return [p.querySelector('.dpop').textContent, box(cdf).slice(1),"
        " [...cdf.querySelectorAll('polyline')].map((l) => l.getAttribute('class'))];"
        " }); })()"
    )


def test_fio_requests_and_whole_file_reads_draw_on_separate_axes(
    browser: Browser, fio_reads: tuple[Path, dict[str, str]]
) -> None:
    """a's fio 1 MiB request latency and 64 MiB whole-file read latency draw two
    labelled panels whose CDFs show apart on screen, each with its own pin's
    lines, the second pin's hollow; a's and b's fio requests share one CDF."""
    filled, hollow = "line l1", "line l1 hollow"
    split = drawer(browser, fio_reads, "a fio", "a read")
    assert [(label, lines) for label, _, lines in split] == [
        ("fio.job seqread-1m · per 1 MiB request · a #1", [filled, filled]),
        ("data.read read-67108864 · per op · a #2", [hollow, hollow]),
    ]
    assert apart([["", *b] for _, b, _ in split])
    shared = drawer(browser, fio_reads, "a fio", "b fio")
    assert [(label, lines) for label, _, lines in shared] == [
        (
            "fio.job seqread-1m · per 1 MiB request · a, b",
            ["line l1", "line l2", "line l1", "line l2"],
        )
    ]


def test_agent_drawer_names_the_control_placement(
    browser: Browser, tmp_path: Path
) -> None:
    """The compare drawer's CDF legend names the 4r·1n control placement
    when the shared cell is at 8r·2n and keeps the bare label for an exact pair."""
    explorer = tmp_path / "explorer"
    explorer.mkdir()
    (explorer / "graphs.html").write_text(agent_cost_page(density_control()))
    show(browser, tmp_path, "?view=bench&b=agent.session")
    pins = browser.eval(
        "(() => { const v = JSON.parse(document.getElementById('graphs-view')"
        ".textContent); return Object.fromEntries(Object.keys(v.series_data)"
        ".filter((k) => v.pins[k].system === 'nfs4:/mnt/shared')"
        ".map((k) => [v.pins[k].label.split(' · ').at(-1), k])); })()"
    )
    labels = []
    for placement in ("4r·1n", "8r·2n"):
        show(browser, tmp_path, f"?drawer=open&pin={pins[placement]}")
        labels.append(
            browser.eval(
                "(() => { const cdf = document.querySelector('.dpanel figure svg');"
                " return [...cdf.querySelectorAll('text.ink2.end')]"
                ".map((t) => [...t.childNodes].map((n) => n.textContent).join(' '))"
                ".filter((s) => s.startsWith('xfs:/tmp')); })()"
            )
        )
    assert labels == [
        ["xfs:/tmp (node-local)"],
        ["xfs:/tmp (node-local 4r·1n)"],
    ]


def test_a_missed_paced_rate_reads_its_note_beside_its_mark(tmp_path: Path) -> None:
    """System b scans at 184/s of an asked 1,000, a at 1,000: b's note, `184
    scans/s · rate missed in 3 of 3`, starts within 16 px right of b's mark and
    ends before the 950 line, while a's note stays in the note column."""
    chrome = find_chrome()
    if chrome is None:
        pytest.skip("no Chromium: set PRISM_CHROME or put chromium on PATH")
    slow = []
    for r in paced_list(2000, 100):
        (phase,) = r.phases
        assert phase.scans is not None
        scans = phase.scans.model_copy(update={"scans_per_s": 184, "due": 543})
        slow.append(
            r.model_copy(update={"phases": [phase.model_copy(update={"scans": scans})]})
        )
    out = report(tmp_path, a=paced_list(2000, 100), b=slow)
    browser = Browser(chrome, 1900, 1000)
    try:
        show(browser, out, "?view=bench&b=metadata.list")
        got = browser.eval(
            f"(() => {{ {BOX} const f = [...document.querySelectorAll('.fig')]"
            ".find((n) => n.querySelector('h4').textContent === 'Paced scan rate');"
            " f.scrollIntoView(); const t = [...f.querySelectorAll('svg text')];"
            " const mark = (s) => box(f.querySelector(`[data-system='${s}']`));"
            " const note = (w) => box(t.find((e) => e.textContent.startsWith(w)));"
            " const line = [...f.querySelectorAll('line.ideal')].map((l) =>"
            " l.getBoundingClientRect().left);"
            " return [mark('b'), note('184 scans/s'), note('1,000 scans/s'),"
            " Math.min(...line), f.querySelector('svg').getBoundingClientRect().right]; })()"
        )
    finally:
        browser.close()
    b_mark, b_note, a_note, first_line, right = got
    assert 0 <= b_note[1] - b_mark[3] <= 16
    assert b_note[3] < first_line
    assert a_note[1] > first_line and a_note[3] <= right


def test_each_system_names_its_fio_agreement_ratio(
    browser: Browser, tmp_path: Path
) -> None:
    """The PRISM / fio ratio chart's read 1 MiB row holds a mark of a, 0.9, and
    of b, 1.1, so its note column names each system's ratio, never one
    unlabeled value."""
    out = report(
        tmp_path,
        a=fio_match([100, 110, 120], [88, 99, 110]),
        b=fio_match([100, 110, 120], [110, 121, 130]),
    )
    show(browser, out, "?view=bench&b=fio.job&place=1r·1n")
    got = texts_of(browser, "PRISM / fio throughput, direct")
    assert apart(got)
    assert [t[0] for t in got if "×" in t[0] and t[0] != "×1"] == ["a ×0.9 · b ×1.1"]


# The first Dossier's side panel left edge, each chip in it as [text, left, top,
# right, bottom], each table of its lead as the box that shows it: the box that
# scrolls it, else the table itself, and each note row of the lead's table with
# whether its ink is the ink of its data row and the style of its top rule.
LEAD_TABLES = (
    "(() => { const r = (e) => { const b = e.getBoundingClientRect();"
    " return [b.left, b.top, b.right, b.bottom]; };"
    " const lead = document.querySelector('.dossier .span8');"
    " const side = document.querySelector('.dossier .span4.side');"
    " return {side: r(side)[0],"
    " chips: [...side.querySelectorAll('.chip')].map((c) => [c.textContent, ...r(c)]),"
    " tables: [...lead.querySelectorAll('table')]"
    ".map((t) => r(t.closest('.scroll') || t)),"
    " inner: [...lead.querySelectorAll('table')].map(r),"
    " caveats: [...lead.querySelectorAll('tr[data-pin] td:last-child')].map((c) => {"
    " const range = document.createRange(); range.selectNodeContents(c);"
    " const scroll = c.closest('.scroll').getBoundingClientRect();"
    " return [c.textContent, range.getBoundingClientRect().right <= scroll.right,"
    " range.getClientRects().length];"
    " }),"
    " notes: [...lead.querySelectorAll('tr.rownote')].map((n) => n.textContent),"
    " inks: [...lead.querySelectorAll('tr.rownote')].map((n) => {"
    " let data = n.previousElementSibling;"
    " while (data.matches('.rownote')) data = data.previousElementSibling;"
    " const above = getComputedStyle(data.lastElementChild);"
    " const note = getComputedStyle(n.firstElementChild);"
    " return [above.color === note.color, note.borderTopStyle]; })}; })()"
)


@pytest.mark.parametrize("width", [1440, 1920])
def test_lead_tables_stay_inside_the_lead_column(
    browser: Browser, tmp_path: Path, width: int
) -> None:
    """At each supported width, the swarm.board lead's Numbers table, with its
    notes and its busy client caveat, and the metadata.create lead's ends
    left of the side panel and overlaps none of its chips, such as the busy
    client caveat. A table wider than the 8-column lead scrolls inside it, but
    the swarm.board one fits, since its note wraps in a row of its own, so the
    note reads whole. The note row opens on the polls, not on the p99 floor
    that its row's p99 cell reads, in another ink than the row above, with no
    rule between them."""
    for name in ("board", "create"):
        (tmp_path / name).mkdir()
    board_out = polled(
        tmp_path / "board",
        [r.model_copy(update={"client_idle": False}) for r in polled_board()],
        0,
    )
    pages = [
        (board_out, "?view=bench&b=swarm.board"),
        (
            creates(tmp_path / "create", {"a": 2, "b": 1}),
            "?view=bench&b=metadata.create",
        ),
        (
            report(
                tmp_path / "state",
                **{
                    "trial with a long system label": [
                        r.model_copy(update={"client_idle": False})
                        for r in sweep("swarm.state", ("update",), nodes_at=(1, 2, 4))
                    ]
                },
            ),
            "?view=bench&b=swarm.state",
        ),
    ]
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"height": 1000, "deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": width, **size})
    try:
        laid = []
        for out, search in pages:
            show(browser, out, search)
            laid.append(dict(browser.eval(LEAD_TABLES)))
    finally:
        browser.call(resize, {"width": 1900, **size})
    assert "busy client" in [c[0] for c in laid[0]["chips"]]
    assert [n.split(" · ")[0] for n in laid[0]["notes"]] == [
        "1 of 120 polls did not see the new state within the 10 s timeout",
        "witness: visible_within_timeout: rank 1 saw 41 after 40",
    ]
    assert laid[0]["inks"] == [[False, "hidden"], [False, "hidden"]]
    assert laid[0]["inner"][0][2] <= laid[0]["tables"][0][2]
    assert laid[2]["inner"][0][2] <= laid[2]["tables"][0][2], laid[2]
    assert (
        laid[2]["caveats"]
        == [
            ["imbalanced, busy client", True, 2 if width == 1440 else 1],
        ]
        * 3
    ), laid[2]
    for got in laid:
        assert len(got["tables"]) == 1
        (left, top, right, bottom) = got["tables"][0]
        assert right <= got["side"]
        assert [
            c[0]
            for c in got["chips"]
            if not (right <= c[1] or c[3] <= left or bottom <= c[2] or c[4] <= top)
        ] == []


@pytest.fixture(scope="module")
def ten(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """metadata.create on 10 systems with long names, as 3 runs of a few mounts
    each give."""
    return report(
        tmp_path_factory.mktemp("ten"),
        **{f"campaign-{i:02}-shared-mount": metadata(i) for i in range(1, 11)},
    )


@pytest.fixture(scope="module")
def long_four(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """metadata.create on 4 systems with names long enough that their Systems
    chips and Focus buttons do not fit one line beside the other controls."""
    return report(
        tmp_path_factory.mktemp("four"),
        **{f"campaign-{i:02}-shared-mount-long-name": metadata(i) for i in range(1, 5)},
    )


@pytest.fixture(scope="module")
def gated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Ten synthetic systems over eight placements, so the Board's filter row
    holds a wide Placement control."""
    return report(
        tmp_path_factory.mktemp("gated"),
        **{
            f"system-{i:02}": [
                rec("metadata.create", "create", ranks, nodes, 1000)
                for ranks, nodes in (
                    (1, 1),
                    (2, 2),
                    (4, 1),
                    (8, 2),
                    (16, 4),
                    (32, 8),
                    (64, 16),
                    (128, 32),
                )
            ]
            for i in range(1, 11)
        },
    )


SHELL = (
    f"(() => {{ {BOX} const one = (q) => {{ const e = document.querySelector(q);"
    " return e ? box(e) : null; };"
    " const cells = [...document.querySelectorAll('td.score')].slice(0, 40);"
    " const f = document.getElementById('filters'), d = document.documentElement;"
    " return {filters: one('#filters'), band: one('.verdict-band'),"
    " scroll: d.scrollWidth - d.clientWidth, row: f.scrollWidth - f.clientWidth,"
    " cells: cells.map((c) => [box(c.querySelector('.v')), box(c.querySelector('.l2')),"
    " box(c.querySelector('.strip'))])}; })()"
)
SIX_HIDDEN = "".join(f"&hide=campaign-{i:02}-shared-mount" for i in range(5, 11))


@pytest.mark.parametrize(
    ("which", "search"),
    [
        ("ten", ""),
        ("ten", "?view=board"),
        ("ten", f"?view=board{SIX_HIDDEN}"),
        ("four", ""),
        ("four", "?view=board"),
        ("gated", "?view=board"),
    ],
)
def test_many_systems_keep_the_shell_on_one_line_at_1600_px(
    browser: Browser,
    ten: Path,
    long_four: Path,
    gated: Path,
    which: str,
    search: str,
) -> None:
    """At 1600 px, with 10 systems, 4 of them shown, 4 systems with long names,
    or 10 systems over many placements, the filter row stays 44 px high, fits its controls without scrolling,
    and stays clear of the verdict band, the page never scrolls sideways, and no
    scoreboard cell's value or second line runs into its strip of placement
    marks."""
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"height": 1000, "deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": 1600, **size})
    try:
        show(browser, {"ten": ten, "four": long_four, "gated": gated}[which], search)
        got = browser.eval(SHELL)
    finally:
        browser.call(resize, {"width": 1900, **size})
    assert got["filters"][4] - got["filters"][2] == 44
    assert (got["scroll"], got["row"]) == (0, 0)
    if not search:
        assert got["band"][2] >= got["filters"][4]
        assert got["cells"]
        for value, line, strip in got["cells"]:
            assert value[3] <= strip[1] or not value[5]
            assert line[3] <= strip[1] or not line[5]


def test_kpi_captions_wrap_whole_at_1280_px(browser: Browser, reads: Path) -> None:
    """At 1280 px every line of each KPI tile reads whole inside its tile, such
    as the Coverage caption `jobs and attempts that left no record are not shown`,
    which wraps."""
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"height": 1000, "deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": 1280, **size})
    try:
        show(browser, reads, "")
        tiles = browser.eval(
            "[...document.querySelectorAll('.kpi')].map((k) => {"
            " const t = k.getBoundingClientRect();"
            " return [...k.children].map((c) => { const r = c.getBoundingClientRect();"
            " return [c.textContent, c.scrollWidth <= c.clientWidth"
            " && t.left <= r.left && r.right <= t.right]; }); })"
        )
    finally:
        browser.call(resize, {"width": 1900, **size})
    assert len(tiles) == 4
    assert tiles[3] == [
        ["Coverage", True],
        ["records only", True],
        ["jobs and attempts that left no record are not shown", True],
    ]
    assert all(whole for t in tiles for _, whole in t)


@pytest.fixture(scope="module")
def left_out(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """data.read on a and b and checkpoint.dcp_load_full on a alone, so the
    Board's strip of the benchmarks it leaves out holds a long name and note."""
    return report(
        tmp_path_factory.mktemp("left_out"), a=data(1) + checkpoint_load(1), b=data(2)
    )


@pytest.fixture(scope="module")
def twenty(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """metadata.create runs on 20 systems, so the folded Systems summary holds
    20 marks."""
    return report(
        tmp_path_factory.mktemp("twenty"),
        **{f"s{i:02}": metadata(i) for i in range(1, 21)},
    )


@pytest.fixture(scope="module")
def long_name(tmp_path_factory: pytest.TempPathFactory, reads: Path) -> Path:
    """The records of `reads`, reported to an `--out` directory whose 48-character
    name, the top bar's title, holds no break opportunity."""
    out = (
        tmp_path_factory.mktemp("long_name")
        / "nightly_scratch_mount_report_with_a_long_name_01"
    )
    runs = [arg for s in "ab" for arg in ("--run", f"{s}={reads.parent / s}")]
    assert main(["report", *runs, "--out", str(out), "--json"]) == 0
    return out


@pytest.fixture(scope="module")
def single(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One system runs benchmarks of three families. Its scoreboard is narrower
    than a 700 px view and holds family rows."""
    return report(
        tmp_path_factory.mktemp("single"), a=data(1) + metadata(1) + checkpoint_load(1)
    )


# The document's scroll and client widths, the shown view's width, the rail's
# width and height (0 when hidden) and whether it ends above the view, the Rail
# button's visibility and aria-expanded, the top bar and filter row's positions
# and heights, whether the Systems chips folded into their menu, how far the
# filter row scrolls, the bottom of the row and of its lowest control, the top
# of the view, each sideways-scrolling box's tag, class and whether it holds a
# table, the Dossier side chart's and question's widths, and how many shown
# elements of the view end past its right edge outside a `.scroll` box or the
# wide scoreboard.
LAYOUT = (
    "(() => { const d = document.documentElement, byId = (id) => document.getElementById(id);\n"
    " const box = (e) => e.getBoundingClientRect(), css = (e) => getComputedStyle(e);\n"
    " const view = byId('overview').hidden ? byId('families') : byId('overview');\n"
    " const rail = byId('rail'), button = byId('railbtn'), filters = byId('filters');\n"
    " const top = document.querySelector('header.top'),"
    " side = document.querySelector('aside.side .rowchart svg'),"
    " q = document.querySelector('.dhead .question');\n"
    " const sideways = [...document.querySelectorAll('body *')].filter((e) =>"
    " ['auto', 'scroll'].includes(css(e).overflowX) && e.scrollWidth > e.clientWidth);\n"
    " return {page: [d.scrollWidth, d.clientWidth], view: Math.round(box(view).width),\n"
    "  viewTop: Math.round(box(view).top),\n"
    "  rail: rail.checkVisibility() ? Math.round(box(rail).width) : 0,\n"
    "  railHeight: rail.checkVisibility() ? Math.round(box(rail).height) : 0,\n"
    "  railAbove: rail.checkVisibility() && box(rail).bottom <= box(view).top,\n"
    "  button: !!button && button.checkVisibility(),"
    " expanded: button && button.getAttribute('aria-expanded'),\n"
    "  bars: [css(top).position, css(filters).position,"
    " Math.round(box(top).height), Math.round(box(filters).height)],\n"
    "  folded: !!filters.querySelector('details.pickmenu.systems'),"
    " rowScroll: filters.scrollWidth - filters.clientWidth,\n"
    "  rowBottom: Math.round(box(filters).bottom),\n"
    "  lastControl: Math.max(...[...filters.children].map((e) => Math.round(box(e).bottom))),\n"
    "  sideways: sideways.map((e) => [e.tagName.toLowerCase(), e.className, !!e.querySelector('table')]),\n"
    "  side: side && Number(side.getAttribute('width')),\n"
    "  question: q ? Math.round(box(q).width) : null,\n"
    "  spill: [...view.querySelectorAll('*')].filter((e) => e.checkVisibility()"
    " && !e.closest('.scroll, section.board.wide')"
    " && box(e).right > box(view).right + 0.5).length}; })()"
)
VIEWS = ["", "?view=board", "?view=bench&b=data.read"]
TWO_FRAMES = "new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))"


@pytest.mark.parametrize(
    ("which", "search"),
    [("reads", search) for search in VIEWS]
    + [
        ("left_out", "?view=board"),
        ("left_out", "?view=bench&b=checkpoint.dcp_load_full"),
        ("twenty", ""),
        ("twenty", "?view=board"),
        ("long_name", ""),
    ],
)
def test_a_390_px_page_folds_the_rail_and_gives_the_view_its_width(
    browser: Browser,
    reads: Path,
    left_out: Path,
    twenty: Path,
    long_name: Path,
    which: str,
    search: str,
) -> None:
    """At 390 px the rail hides behind the Rail button. The top bar and the
    filter row scroll away with the page. The filter row wraps once its Systems
    chips fold. Its box holds its controls above the view. The view keeps 327 of
    the window's 375 px. The page never scrolls sideways. Only tables scroll
    sideways inside their boxes, including the view's table. The Dossier draws
    its side chart and its question at the view's width. Outside the table
    boxes, every element ends at or before the view's right edge. The folded
    Systems summary wraps its marks when 20 systems are shown. A long benchmark
    name fits in the Dossier title, a long report name fits in the top bar, and
    a long left-out name and note fit on the Board."""
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": 390, "height": 844, **size})
    try:
        reports = {
            "reads": reads,
            "left_out": left_out,
            "twenty": twenty,
            "long_name": long_name,
        }
        show(browser, reports[which], search)
        got = browser.eval(LAYOUT)
    finally:
        browser.call(resize, {"width": 1900, "height": 1000, **size})
    assert got["page"] == [375, 375]
    assert got["view"] == 327
    assert got["rail"] == 0
    assert got["button"] is True
    assert got["expanded"] == "false"
    assert got["bars"][:2] == ["static", "static"]
    assert got["folded"] is True
    assert got["rowScroll"] == 0
    assert got["viewTop"] >= got["rowBottom"] >= got["lastControl"]
    assert got["spill"] == 0
    for tag, classes, has_table in got["sideways"]:
        assert has_table is True
        assert (tag, classes) in {("div", "scroll"), ("section", "board wide")}
    table = ["section", "board wide", True] if search == "" else ["div", "scroll", True]
    assert table in got["sideways"]
    if search == "?view=bench&b=data.read":
        assert got["side"] == 326
    if search.startswith("?view=bench"):
        assert got["question"] == 327


def test_the_rail_button_opens_the_rail_above_the_view_at_390_px(
    browser: Browser, reads: Path
) -> None:
    """The Rail button opens the rail at the window's full width above the
    view, which keeps its width. The open rail is at most half the window high.
    The Rail button closes the rail again."""
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": 390, "height": 844, **size})
    try:
        show(browser, reads, "")
        got = browser.eval(LAYOUT)
        assert got["button"] is True
        center = (
            "(() => { const r = document.getElementById('railbtn').getBoundingClientRect();"
            " return [(r.left + r.right) / 2, (r.top + r.bottom) / 2]; })()"
        )
        x, y = browser.eval(center)
        browser.click(x, y)
        got = browser.eval(LAYOUT)
        assert got["rail"] == 375
        assert got["railHeight"] == 422
        assert got["railAbove"] is True
        assert got["expanded"] == "true"
        assert got["page"] == [375, 375]
        assert got["view"] == 327
        x, y = browser.eval(center)
        browser.click(x, y)
        got = browser.eval(LAYOUT)
        assert got["rail"] == 0
        assert got["expanded"] == "false"
    finally:
        browser.call(resize, {"width": 1900, "height": 1000, **size})


@pytest.mark.parametrize(("width", "client"), [(320, 305), (360, 345)])
def test_a_long_benchmark_name_breaks_inside_a_narrow_dossier(
    browser: Browser, left_out: Path, width: int, client: int
) -> None:
    """At 320 and 360 px, the Dossier title checkpoint.dcp_load_full breaks
    inside the word. The title stays inside the view and the page does not
    scroll sideways."""
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": width, "height": 844, **size})
    try:
        show(browser, left_out, "?view=bench&b=checkpoint.dcp_load_full")
        got = browser.eval(LAYOUT)
    finally:
        browser.call(resize, {"width": 1900, "height": 1000, **size})
    assert got["page"] == [client, client]
    assert got["view"] == client - 48
    assert got["spill"] == 0


@pytest.mark.parametrize(
    ("which", "search", "width", "menu", "one_line"),
    [
        ("ten", "", 390, "Benchmarks", False),
        ("ten", "", 390, "Systems", False),
        ("twenty", "", 390, "Systems", False),
        ("long_four", "", 320, "Systems", False),
        ("single", "?view=bench&b=data.read", 560, "Benchmarks", True),
        ("reads", "?view=bench&b=data.read", 719, "Benchmarks", True),
    ],
)
def test_an_open_menu_spans_the_row_under_its_summary_below_720_px(
    browser: Browser,
    ten: Path,
    twenty: Path,
    long_four: Path,
    single: Path,
    reads: Path,
    which: str,
    search: str,
    width: int,
    menu: str,
    one_line: bool,
) -> None:
    """Below 720 px an open Benchmarks or Systems menu spans the filter row inside
    its 16 px padding, in a row that wraps at 320 and 390 px and in a row that
    stays one line at 560 and 719 px. It opens 4 px under its summary, even when
    the summary wraps 20 marks onto two lines. Neither the page nor the menu
    scrolls sideways, also with 4 long system names at 320 px. The menu scrolls
    with the page so all of it can be reached."""
    selector = (
        "details.pickmenu.systems"
        if menu == "Systems"
        else "details.pickmenu:not(.systems)"
    )
    summary_query = f"document.querySelector('{selector} > summary')"
    center = (
        f"(() => {{ const r = {summary_query}.getBoundingClientRect();"
        " return [(r.left + r.right) / 2, (r.top + r.bottom) / 2]; })()"
    )
    rects = (
        f"(() => {{ const summary = {summary_query};"
        " const box = (e) => { const r = e.getBoundingClientRect();"
        " return [r.left, r.top, r.right, r.bottom].map(Math.round); };"
        " const panel = summary.parentElement.querySelector('.panel');"
        " const d = document.documentElement;"
        " return [box(document.getElementById('filters')), box(summary), box(panel),"
        " [d.scrollWidth, d.clientWidth], [panel.scrollWidth, panel.clientWidth]]; })()"
    )
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": width, "height": 844, **size})
    try:
        reports = {
            "ten": ten,
            "twenty": twenty,
            "long_four": long_four,
            "single": single,
            "reads": reads,
        }
        show(browser, reports[which], search)
        x, y = browser.eval(center)
        browser.click(x, y)
        browser.eval(TWO_FRAMES)
        row, summary, panel, page, inner = browser.eval(rects)
        assert (row[3] - row[1] == 44) is one_line
        assert [panel[0], panel[2]] == [row[0] + 16, row[2] - 16]
        assert panel[1] == summary[3] + 4
        assert page == [width - 15, width - 15]
        assert inner[0] == inner[1]
        browser.eval("window.scrollTo(0, 300)")
        browser.eval(TWO_FRAMES)
        _, summary, panel, _, _ = browser.eval(rects)
        assert browser.eval("scrollY") == 300
        assert panel[1] == summary[3] + 4
    finally:
        browser.call(resize, {"width": 1900, "height": 1000, **size})


def test_a_scoreboard_header_sticks_to_the_window_top_below_720_px(
    browser: Browser, single: Path
) -> None:
    """Below 720 px the top bar and the filter row scroll away. The header of
    a scoreboard narrower than the view sticks to the window's top, and its
    family row sticks under it."""
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": 700, "height": 300, **size})
    try:
        show(browser, single, "")
        assert (
            browser.eval("document.querySelector('#overview section.board').className")
            == "board"
        )
        browser.eval(
            "window.scrollTo(0, Math.round(document.querySelector('.scoreboard')"
            ".getBoundingClientRect().top + scrollY) + 60)"
        )
        browser.eval(TWO_FRAMES)
        tops = browser.eval(
            "['.scoreboard thead th', '.scoreboard .famrow th'].map((selector) =>"
            " Math.round(document.querySelector(selector).getBoundingClientRect().top))"
        )
        assert tops == [0, 32]
    finally:
        browser.call(resize, {"width": 1900, "height": 1000, **size})


@pytest.mark.parametrize(
    ("search", "start", "end"),
    [
        ("?view=bench&b=data.read", 844, 390),
        ("", 1280, 390),
        ("?view=bench&b=data.read", 390, 1280),
    ],
)
def test_a_window_that_crosses_720_px_draws_the_page_again(
    browser: Browser, reads: Path, search: str, start: int, end: int
) -> None:
    """A window that crosses 720 px without a reload, either way, draws the page
    again at its new width, as when a phone turns between landscape and
    portrait. Narrowed, the Dossier's charts and the scoreboard fit the view.
    Widened, the Dossier's side chart takes four of the twelve columns again."""
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": start, "height": 844, **size})
    try:
        show(browser, reads, search)
        browser.call(resize, {"width": end, "height": 844, **size})
        browser.eval(TWO_FRAMES)
        got = browser.eval(LAYOUT)
    finally:
        browser.call(resize, {"width": 1900, "height": 1000, **size})
    if end == 390:
        assert got["page"] == [375, 375]
        assert got["view"] == 327
        assert got["rail"] == 0
    else:
        assert got["page"] == [1265, 1265]
        assert got["view"] == 985
        assert got["rail"] == 232
        assert got["side"] == 312
    assert got["spill"] == 0


@pytest.mark.parametrize(
    ("search", "start", "end", "client"),
    [
        ("?view=bench&b=data.read", (667, 375), (375, 667), 360),
        ("?view=board", (667, 375), (375, 667), 360),
        ("?view=bench&b=data.read", (700, 844), (390, 844), 375),
    ],
)
def test_a_window_that_changes_width_below_720_px_draws_the_page_again(
    browser: Browser,
    reads: Path,
    search: str,
    start: tuple[int, int],
    end: tuple[int, int],
    client: int,
) -> None:
    """A window that changes width below 720 px without a reload draws the page
    again at its new width, as when a phone 667 px wide turns from landscape to
    portrait. The Dossier's charts and the Board's tiles then fit the view, and
    the page does not scroll sideways."""
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": start[0], "height": start[1], **size})
    try:
        show(browser, reads, search)
        browser.call(resize, {"width": end[0], "height": end[1], **size})
        browser.eval(TWO_FRAMES)
        got = browser.eval(LAYOUT)
    finally:
        browser.call(resize, {"width": 1900, "height": 1000, **size})
    assert got["page"] == [client, client]
    assert got["view"] == client - 48
    assert got["spill"] == 0


def test_a_change_of_height_alone_keeps_a_narrow_page(
    browser: Browser, reads: Path
) -> None:
    """Below 720 px, also after a phone turns from landscape to portrait, a
    change of the window's height alone, as when its keyboard opens, does not
    draw the page again, so the open rail's filter box keeps its focus and the
    text typed in it."""
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": 667, "height": 375, **size})
    try:
        show(browser, reads, "?view=bench&b=data.read")
        browser.call(resize, {"width": 375, "height": 667, **size})
        browser.eval(TWO_FRAMES)
        x, y = browser.eval(
            "(() => { const r = document.getElementById('railbtn').getBoundingClientRect();"
            " return [(r.left + r.right) / 2, (r.top + r.bottom) / 2]; })()"
        )
        browser.click(x, y)
        browser.eval("window.box = document.querySelector('#rail input'); box.focus()")
        browser.call("Input.insertText", {"text": "data"})
        browser.call(resize, {"width": 375, "height": 400, **size})
        browser.eval(TWO_FRAMES)
        got = browser.eval(
            "[document.activeElement === box, box.isConnected, box.value]"
        )
    finally:
        browser.call(resize, {"width": 1900, "height": 1000, **size})
    assert got == [True, True, "data"]


@pytest.mark.parametrize("search", VIEWS)
def test_1280_px_keeps_the_rail_and_the_view_width(
    browser: Browser, reads: Path, search: str
) -> None:
    """At 1280 px the 48 px top bar and 44 px filter row stay sticky, with the
    232 px rail beside the view and no Rail button. The Dossier side chart
    spans four columns."""
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"height": 1000, "deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": 1280, **size})
    try:
        show(browser, reads, search)
        got = browser.eval(LAYOUT)
    finally:
        browser.call(resize, {"width": 1900, **size})
    assert got["rail"] == 232
    assert got["button"] is False
    assert got["bars"] == ["sticky", "sticky", 48, 44]
    assert got["folded"] is False
    assert got["rowScroll"] == 0
    assert got["spill"] == 0
    if search == "?view=bench&b=data.read":
        assert got["page"] == [1265, 1265]
        assert got["view"] == 985
        assert got["side"] == 317
    else:
        assert got["page"] == [1280, 1280]
        assert got["view"] == 1000


@pytest.mark.parametrize("width", [719, 720])
def test_the_narrow_layout_starts_below_720_px(
    browser: Browser, reads: Path, width: int
) -> None:
    """The narrow layout starts below 720 px, where the stylesheet's media
    query and NARROW in graphs.js both turn. At 719 px the rail hides behind
    its button and the Dossier draws its side chart at the view's width.
    At 720 px the rail is back beside the view and the side chart takes four
    of the twelve columns."""
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": width, "height": 844, **size})
    try:
        show(browser, reads, "?view=bench&b=data.read")
        got = browser.eval(LAYOUT)
    finally:
        browser.call(resize, {"width": 1900, "height": 1000, **size})
    if width == 719:
        assert got["rail"] == 0
        assert got["button"] is True
        assert got["bars"][:2] == ["static", "static"]
        assert got["page"] == [704, 704]
        assert got["view"] == 656
        assert got["side"] == 655
    else:
        assert got["rail"] == 232
        assert got["button"] is False
        assert got["bars"] == ["sticky", "sticky", 48, 44]
        assert got["view"] == 425
        assert got["side"] == 125
    assert got["spill"] == 0


def test_three_systems_scroll_at_their_least_width_at_1036_px(
    browser: Browser, tmp_path: Path
) -> None:
    """At 1036 px three systems at three placements need more than the
    overview's width, so the board scrolls at its least width: the 420 px
    label column and three columns of the 27 px strip plus 96 px, 789 px in all."""
    out = report(tmp_path, a=system("a"), b=system("b"), c=system("c"))
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"height": 1000, "deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": 1036, **size})
    try:
        show(browser, out, "?place=8r·2n")
        got = browser.eval(
            "(() => { const overview = document.getElementById('overview');"
            " const table = overview.querySelector('.scoreboard');"
            " return {wide: table.closest('section').classList.contains('wide'),"
            " width: overview.clientWidth, tableWidth: table.getBoundingClientRect().width,"
            " cols: [...table.tHead.rows[0].cells]"
            ".map((c) => c.getBoundingClientRect().width)}; })()"
        )
    finally:
        browser.call(resize, {"width": 1900, **size})
    assert got["wide"]
    assert got["width"] < 789
    assert got["tableWidth"] == pytest.approx(789, abs=0.5)
    assert got["cols"] == pytest.approx([420, 123, 123, 123], abs=0.5)


@pytest.fixture(scope="module")
def confounded(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """metadata.create on a and b, whose nodes differ in CPU model, CPU count,
    and kernel, so the Dossier's chip row holds a long `≠ ... differ` chip."""
    changed = {i: {**AMD, "kernel": "7.0.0"} for i in range(2)}
    return facts_report(tmp_path_factory.mktemp("confounded"), {"b": changed})


@pytest.mark.parametrize(
    ("width", "edge"), [(1600, "summary"), (1280, "row"), (390, "summary")]
)
def test_how_to_read_opens_whole_under_its_summary(
    browser: Browser, confounded: Path, width: int, edge: str
) -> None:
    """The long `≠ CPU model, CPU count, kernel differ` chip puts the
    metadata.create Dossier's How to read summary past the middle of its chip
    row. Opened, the popover is one box under the summary, the reading rules
    above the `Left out:` line and neither over the other, inside the chip row.
    At 1600 px the box starts at the summary's left edge. At 1280 px a box
    starting there would cross the row's right edge, so it moves left. At 390 px
    the chips wrap so the summary starts a line, and the box, narrowed to fit
    the window, starts at its left edge."""
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"height": 1000, "deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": width, **size})
    try:
        show(browser, confounded, "?view=bench&b=metadata.create")
        got = browser.eval(
            "(async () => { const d = document.querySelector('details.how');"
            " const s = d.querySelector('summary');"
            " await new Promise((r) => { d.addEventListener('toggle', r, {once: true});"
            " s.click(); });"
            " const box = (e) => { const r = e.getBoundingClientRect();"
            " return [r.left, r.top, r.right, r.bottom]; };"
            " return {summary: box(s), row: box(d.parentElement),"
            " box: box(d.querySelector('.pop')),"
            " ps: [...d.querySelectorAll('p')].map((p) =>"
            " [p.textContent.split(' ').slice(0, 2).join(' '), ...box(p)])}; })()"
        )
    finally:
        browser.call(resize, {"width": 1900, **size})
    (rules, left_out) = got["ps"]
    assert [rules[0], left_out[0]] == ["Each mark", "Left out:"]
    assert got["summary"][3] <= rules[2] and rules[4] <= left_out[2]
    row, box = got["row"], got["box"]
    assert row[0] <= box[0] and box[2] <= row[2]
    assert (box[0] == got["summary"][0]) is (edge == "summary")


JOB_RID = "data.read-20261001T120000Z-00000000"


def job_report(tmp_path: Path) -> Path:
    record = ten_intervals("data.read", "read-1048576", [50] * 10, MIB)
    return report(tmp_path, a=[record])


@pytest.mark.parametrize("page", ["run.html", "job.html"])
def test_last_x_tick_stays_inside_the_run_and_job_page_charts(
    browser: Browser, reads: Path, tmp_path: Path, page: str
) -> None:
    """Every chart text of data.read's run and job pages, the last x tick of
    each latency CDF among them, stays inside its svg, which clips what crosses
    its edge."""
    if page == "job.html":
        out = job_report(tmp_path)
        search = f"?rid={JOB_RID}&ph=0"
    else:
        out = reads
        search = "?run=a&b=data.read"
    browser.open(file_url(out / "explorer" / page, search))
    assert browser.errors == []
    out = browser.eval(
        "(() => [...document.querySelectorAll('svg')].filter((s) =>"
        " s.getBoundingClientRect().width > 40).flatMap((s) => {"
        " const r = s.getBoundingClientRect();"
        " return [...s.querySelectorAll('text')].filter((t) => {"
        " const b = t.getBoundingClientRect();"
        " return b.width && (b.left < r.left - 0.5 || b.right > r.right + 0.5); })"
        ".map((t) => t.textContent); }))()"
    )
    texts = browser.eval("document.querySelectorAll('svg text').length")
    assert texts > 0
    assert out == []


def test_job_page_loads_from_a_file_and_names_a_missing_script(
    browser: Browser, tmp_path: Path
) -> None:
    explorer = job_report(tmp_path) / "explorer"
    browser.open(file_url(explorer / "job.html", f"?rid={JOB_RID}&ph=0"))
    assert (
        browser.eval("document.title")
        == "PRISM job data.read-20261001T120000Z-00000000"
    )
    name_bottom, sub_top = browser.eval(
        "[document.querySelector('#name').getBoundingClientRect().bottom,"
        " document.querySelector('#sub').getBoundingClientRect().top]"
    )
    assert sub_top >= name_bottom
    assert browser.eval(
        "[document.querySelectorAll('#timeline-charts svg').length,"
        " document.querySelectorAll('#ranks-view .rankbox tr').length]"
    ) == [3, 2]
    assert browser.errors == []
    (explorer / "jobs" / f"{JOB_RID}.js").unlink()
    browser.open(file_url(explorer / "job.html", f"?rid={JOB_RID}&ph=0&ly=log"))
    assert browser.eval("document.querySelector('#state').textContent") == (
        "jobs/data.read-20261001T120000Z-00000000.js did not load; "
        "the report directory may be incomplete"
    )
    assert browser.eval("document.querySelector('#detail').hidden") is True


# Each pair of a y tick label and an x tick label of one chart whose boxes meet.
CORNER = (
    "(() => [...document.querySelectorAll('svg')].flatMap((s) => {"
    " const at = (a) => [...s.querySelectorAll(`:scope > text.ink3[text-anchor=${a}]`)]"
    ".map((t) => [t.textContent, t.getBoundingClientRect()]);"
    " const xs = at('middle');"
    " return at('end').flatMap(([y, b]) => xs.filter(([, c]) => c.left < b.right"
    " && b.left < c.right && c.top < b.bottom && b.top < c.bottom)"
    ".map(([x]) => [y, x])); }))()"
)


@pytest.mark.parametrize("page", ["run.html?run=a", "compare.html?runs=a,b"])
def test_tick_labels_keep_apart_in_the_chart_corner(
    browser: Browser, reads: Path, page: str
) -> None:
    """On data.read's run page and compare page, no y tick label of a chart,
    such as a latency CDF's `0%` at the plot's bottom edge, meets an x tick
    label, such as the CDF's first latency tick under that edge's left end."""
    name, search = page.split("?")
    browser.open(file_url(reads / "explorer" / name, f"?{search}&b=data.read"))
    assert browser.errors == []
    assert "0%" in browser.eval(
        "[...document.querySelectorAll('svg > text.ink3')].map((t) => t.textContent)"
    )
    assert browser.eval(CORNER) == []


def test_long_system_names_wrap_whole_in_a_board_row_chart(
    browser: Browser, tmp_path: Path
) -> None:
    """A Board tile's row chart names each system whole, a run and its target on
    two lines, with no name cut by `…`, and every label stays inside its svg."""
    names = ("orchid-one lustre-a scratch", "maple-two lustre-a ckpt-dir")
    runs = {
        name: repeats(
            3,
            "checkpoint.dcp_save",
            "save",
            2,
            2,
            5,
            duration_ns=10**9 * (i + 1),
            nbytes=2**29,
            params={"device": "cpu", "target_bytes": 2**30},
        )
        for i, name in enumerate(names)
    }
    out = report(tmp_path, **runs)
    show(browser, out, "?view=board&pick=checkpoint.dcp_save")
    got = browser.eval(
        "(() => { const svg = document.querySelector('.rowchart svg');"
        " const r = svg.getBoundingClientRect();"
        " return [...svg.querySelectorAll('text')].filter((t) => t.querySelector('title'))"
        ".map((t) => { const b = t.getBoundingClientRect();"
        " return [[t.firstChild.textContent, ...[...t.querySelectorAll('tspan')]"
        ".map((s) => s.textContent)], b.left >= r.left && b.right <= r.right]; }); })()"
    )
    assert [" ".join(lines) for lines, _ in got] == list(names)
    assert all(len(lines) == 2 and inside for lines, inside in got)


def test_check_matrices_keep_system_labels(browser: Browser, tmp_path: Path) -> None:
    """A pipe in `A|B` stays in the column heading beside `b` in the browser.
    The charted lock check shows both names on the Board and in the Dossier,
    as does the uncharted claim check in the Dossier."""
    out = check_label_report(tmp_path)
    for search, prop in (
        ("?view=bench&b=coord.lock", "fcntl_exclusion"),
        ("?view=board&pick=coord.lock", "fcntl_exclusion"),
        ("?view=bench&b=coord.claim", "rename_exclusive"),
    ):
        show(browser, out, search)
        assert browser.eval(
            "[...document.querySelectorAll('table.checks th')]"
            ".map((th) => th.textContent.trim().split(' ')[0])"
        ) == ["property", "A|B", "b", prop]


def test_a_check_cell_keeps_each_phrase_on_one_line(
    browser: Browser, tmp_path: Path
) -> None:
    """b's unpromised excl_create broke in 1 of its 5 coord.lock repeats, so its
    Board tile's narrow matrix cell reads `· in 1 of 5 runs` on one line, never
    split as `in 1 of` and `5 runs`."""
    params = {"lock_kind": "excl_file"}

    def lock(violations: int) -> RunRecord:
        found = (check("excl_create", False, 3_917, violations),)
        return rec("coord.lock", "lock", 2, 2, 50, params=params, semantics=found)

    out = report(
        tmp_path,
        a=[lock(0) for _ in range(5)],
        b=[lock(1_873)] + [lock(0) for _ in range(4)],
    )
    show(browser, out, "?view=board")
    got = browser.eval(
        "[...document.querySelectorAll('td.check span')]"
        ".map((s) => [s.textContent, s.getClientRects().length])"
    )
    assert got == [["· in 1 of 5 runs", 1]]


def test_a_scoreboard_chip_reads_whole_under_its_label(
    browser: Browser, tmp_path: Path
) -> None:
    """swarm.sqlite's row reads journal wal, placement cross_node, and share
    private, too long to sit beside its label. The chip reads whole on the line
    under the label, inside the label column, and its row is as tall as the
    coord.claim row, which has no variants and no chip."""
    cells = (
        ("private", "wal", "cross_node"),
        ("file", "delete", "cross_node"),
        ("file", "delete", "same_node"),
    )
    runs = {
        name: [
            *(
                r
                for share, journal, placement in cells
                for r in repeats(
                    3,
                    "swarm.sqlite",
                    "txn",
                    2,
                    2,
                    100 * k,
                    params={"share": share, "journal": journal, "placement": placement},
                )
            ),
            *repeats(3, "coord.claim", "claim", 2, 2, 100 * k),
        ]
        for name, k in (("a", 2), ("b", 1))
    }
    show(browser, report(tmp_path, **runs), "?pick=coord.claim,swarm.sqlite")
    got = browser.eval(
        "(() => { const c = document.querySelector('tr.row th .chip');"
        " const th = c.closest('th'), r = c.getBoundingClientRect(),"
        " t = th.getBoundingClientRect();"
        " return [c.textContent, c.scrollWidth <= c.clientWidth,"
        " r.left >= t.left && r.right <= t.right && r.bottom <= t.bottom,"
        " [...document.querySelectorAll('tr.row')].map((tr) =>"
        " tr.getBoundingClientRect().height)]; })()"
    )
    text, whole, inside, heights = got
    assert (text, whole, inside) == (
        "journal wal · placement cross_node · share private",
        True,
        True,
    )
    assert len(heights) == 2 and heights[0] == heights[1]


# Each scoreboard system column's width, each second line of a cell that holds a
# pair phrase or a floor text, as its phrase spans [text, lines, left, right] and
# the line's own left and right in CSS px, and each pair clause as its text and
# whether it is cut.
SECOND_LINES = (
    "(() => { const r = (e) => e.getBoundingClientRect();"
    " const lines = (e) => Math.round(r(e).height / 12);"
    " const cols = [...document.querySelectorAll('.scoreboard col.sy')].map((c) => r(c).width);"
    " const kept = [...document.querySelectorAll('td.score .l2')]"
    ".filter((l) => l.querySelector('.pair, .phrases')).map((l) => ["
    "[...l.querySelectorAll('.pair > span:first-child, .phrases > span')]"
    ".map((s) => [s.textContent, s.getClientRects().length > 1 ? 2 : lines(s), r(s).left, r(s).right]),"
    " r(l).left, r(l).right]);"
    " const also = [...document.querySelectorAll('td.score .l2 .also')]"
    ".map((s) => [s.textContent, s.scrollWidth > s.clientWidth]);"
    " return {cols, kept, also}; })()"
)


@pytest.mark.parametrize(("width", "lines"), [(1900, 1), (1036, 2)])
def test_scoreboard_keeps_each_ratio_and_floor_value_whole(
    browser: Browser, tmp_path: Path, width: int, lines: int
) -> None:
    """alpha-system broke a promise on coord.lock, so its column, the first,
    must stay wide enough for its failure. At 1900 px an equal share is wider,
    so both system columns take it, and at 1036 px alpha-system's column takes
    the failure's width. The two ran metadata.create on different kernels, so
    the pair phrase in alpha-system's cell ends with a clause that names it.
    The phrase before the clause reads whole either way, on one line at 1900 px
    beside the whole clause, and at 1036 px over the whole width of two lines,
    which cuts the clause. Each phrase of both coord.claim cells' floor text,
    such as `max 50.0 ms`, stays on one line inside its cell, with the
    separator before it, so a wrapped line opens on it."""
    fcntl = {"lock_kind": "fcntl"}
    error = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="lock broke", rank=0)
    out = report(
        tmp_path,
        **{
            name: [
                *(
                    r.model_copy(
                        update={
                            "node_facts": [
                                f.model_copy(update={"kernel": kernel})
                                for f in r.node_facts or []
                            ]
                        }
                    )
                    for r in repeats(3, "metadata.create", "create", 2, 2, rate)
                ),
                *repeats(3, "coord.claim", "claim", 2, 2, 20),
                *(
                    r.model_copy(update={"status": "failed", "error": error})
                    if failed
                    else r
                    for r in repeats(
                        3,
                        "coord.lock",
                        "lock",
                        2,
                        2,
                        50,
                        params=fcntl,
                        semantics=(check("fcntl_exclusion", True, 1_000, 3 * failed),),
                    )
                ),
            ]
            for name, rate, failed, kernel in (
                ("alpha-system", 1_000, True, "6.8.0"),
                ("beta-system", 2_000, False, "6.9.0"),
            )
        },
    )
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"height": 1000, "deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": width, **size})
    try:
        show(browser, out, "")
        got = browser.eval(SECOND_LINES)
    finally:
        browser.call(resize, {"width": 1900, **size})
    (alpha, beta) = got["cols"]
    assert (alpha == beta) is (width == 1900)
    texts = [[s[0] for s in spans] for spans, _, _ in got["kept"]]
    assert texts[0] == ["beta-system 2× higher than alpha-system"]
    assert texts[1:] == [["p99 n/a", "· 40 ops", "· max 50.0 ms"]] * 2
    (head, *_), left, right = got["kept"][0]
    assert head[1] == lines and left <= head[2] and head[3] <= right
    assert (head[3] - head[2] >= right - left - 1) is (lines == 2)
    assert got["also"] == [[" · kernel differs too", lines == 2]]
    assert all(
        s[1] == 1 and left <= s[2] and s[3] <= right
        for spans, left, right in got["kept"][1:]
        for s in spans
    )


def test_a_scope_mark_keeps_its_cell_one_value_line(
    browser: Browser, tmp_path: Path
) -> None:
    """At 1900 by 1000 px every cell of both rows keeps the 29 px height of a cell
    without a mark, and each stat mark stays inside its cell on the value line."""
    out = report(
        tmp_path,
        **{
            name: [
                *repeats(3, "metadata.stat", "stat", 2, 2, ops),
                *repeats(3, "metadata.create", "create", 2, 2, ops),
            ]
            for name, ops in (("a", 100), ("b", 200))
        },
    )
    show(browser, out, "")
    got = browser.eval(
        """(() => {
          const rows = document.querySelectorAll('.scoreboard tr.row');
          return Object.fromEntries([...rows].map((row) => {
            const benchmark = row.querySelector('.label').textContent.split(' · ')[0];
            const cells = [...row.querySelectorAll('td.score')].map((td) => {
              const cell = td.getBoundingClientRect();
              const value = td.querySelector('span.v').getBoundingClientRect();
              const marks = [...td.querySelectorAll('sup.scope')].map((sup) => {
                const mark = sup.getBoundingClientRect();
                const center = (mark.top + mark.bottom) / 2;
                const inside = cell.left <= mark.left && mark.right <= cell.right
                  && cell.top <= mark.top && mark.bottom <= cell.bottom;
                return [inside, value.top <= center && center <= value.bottom];
              });
              return [cell.height, marks];
            });
            return [benchmark, cells];
          }));
        })()"""
    )
    assert got == {
        "metadata.stat": [[29, [[True, True]]], [29, [[True, True]]]],
        "metadata.create": [[29, []], [29, []]],
    }


# Each chart of the page as its x tick labels and x title lines, each a box
# [text, left, top, right, bottom], and its svg's left and right edges.
X_TEXTS = (
    "(() => { const r = (e) => { const b = e.getBoundingClientRect();"
    " return [e.textContent, b.left, b.top, b.right, b.bottom]; };"
    " return [...document.querySelectorAll('.dossier svg')].map((s) => {"
    " const texts = [...s.querySelectorAll(':scope > text')];"
    " const b = s.getBoundingClientRect();"
    " return {ticks: texts.filter((t) => t.getAttribute('class') === 'ink3'"
    " && t.getAttribute('text-anchor') === 'middle').map(r),"
    " titles: texts.filter((t) => t.getAttribute('class') === 'ink2'"
    " && !t.getAttribute('transform')).map(r), left: b.left, right: b.right}; })"
    ".filter((c) => c.ticks.length); })()"
)


@pytest.mark.parametrize("width", [1900, 1280])
def test_agent_charts_keep_ticks_apart_and_titles_inside(
    browser: Browser, tmp_path: Path, width: int
) -> None:
    """agent.session steady at 1 and 4 ranks a node on 2, 4, and 8 nodes, 1
    agent a rank, with share private and tree: in every chart of the Dossier, at
    1900 and 1280 px, two agents tick labels on one row keep 6 px apart, in their
    short form where the long one would not, and over two or more rows where
    the short one would not either, and each line of the x title, such as
    `Agents at 1 rank/node, log2 (Nr·Mn: N ranks on M nodes · agents per rank ·
    agents per node)`, wider than a third-width chart, stays inside its chart."""
    records = [
        r
        for per_node in (1, 4)
        for nodes in (2, 4, 8)
        for share in ("private", "tree")
        for r in repeats(
            3,
            "agent.session",
            "steady",
            per_node * nodes,
            nodes,
            100,
            params={"agents_per_rank": 1, "share": share},
        )
    ]
    resize = "Emulation.setDeviceMetricsOverride"
    size = {"height": 1000, "deviceScaleFactor": 1, "mobile": False}
    browser.call(resize, {"width": width, **size})
    try:
        show(browser, report(tmp_path, a=records), "?view=bench&b=agent.session")
        charts = browser.eval(X_TEXTS)
    finally:
        browser.call(resize, {"width": 1900, **size})
    assert charts
    for c in charts:
        for a, b in itertools.combinations(c["ticks"], 2):
            one_row = a[2] < b[4] and b[2] < a[4]
            assert not one_row or a[3] + 6 <= b[1] or b[3] + 6 <= a[1]
        assert all(c["left"] <= t[1] and t[3] <= c["right"] for t in c["titles"])
    titles = {" ".join(t[0] for t in c["titles"]) for c in charts}
    assert (
        "Agents at 1 rank/node, log2"
        " (Nr·Mn: N ranks on M nodes · agents per rank · agents per node)" in titles
    )


# Click the job page's Load per-rank latency and return, once it has loaded, the
# status line and the rank table's headers.
LOAD_RANKS = (
    "(async () => { const s = document.getElementById('ranks-status');"
    " s.querySelector('button').click();"
    " while (s.textContent.startsWith('Loading')) await new Promise((r) => setTimeout(r, 20));"
    " return [s.textContent, [...document.querySelectorAll('#ranks-view .rankbox th')]"
    ".map((t) => t.textContent)]; })()"
)


@pytest.mark.parametrize("hashed", [True, False])
@pytest.mark.parametrize("changed", ["no", "copy", "record"])
def test_run_page_draws_a_ranks_file_only_when_it_matches_its_sha256(
    browser: Browser,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed: str,
    hashed: bool,
) -> None:
    """A selftest.sleep record's job page, served from the out dir alone through
    a symlink at another depth, loads the report's copy of its ranks side file
    and adds each rank's p50, p90, and p99. A copy changed after the report, one
    histogram count raised, shows the mismatch and adds no column, and the same
    change to the record's own file does not reach the page. Without
    `crypto.subtle`, as on a page served over plain HTTP from another host, the
    page draws the copy and says it did not check it."""
    run_on_fake_clock(monkeypatch)
    recs = tmp_path / "recs"
    argv = ["run", "selftest.sleep", "--target", str(tmp_path), "--out", str(recs)]
    assert main([*argv, "--set", "ops=2", "--set", "sleep_ns=1000"]) == 0
    (record,) = recs.glob("*.json")
    out = tmp_path / "out"
    assert main(["report", str(record), "--out", str(out)]) == 0
    name = f"{record.stem}.ranks.json.gz"
    url = f"jobs/{record.stem}/{name}"
    if changed != "no":
        ranks = out / "explorer" / url if changed == "copy" else recs / name
        doc = json.loads(gzip.decompress(ranks.read_bytes()))
        counts = doc["phases"][0]["ranks"][0]["histogram"]["counts"]
        counts[next(iter(counts))] += 1
        ranks.write_bytes(gzip.compress(json.dumps(doc).encode()))
    www = tmp_path / "www"
    (www / "prism").mkdir(parents=True)
    (www / "prism" / "r1").symlink_to(out, target_is_directory=True)
    handler = functools.partial(Quiet, directory=str(www))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        browser.open(
            f"http://127.0.0.1:{port}/prism/r1/explorer/job.html?rid={record.stem}&ph=0"
        )
        if not hashed:
            browser.eval(
                "Object.defineProperty(Crypto.prototype, 'subtle', {get: () => undefined})"
            )
        got = browser.eval(LOAD_RANKS)
        server.shutdown()
    assert browser.errors == []
    base = ["Rank", "Node", "Load ratio", "Ops"]
    detail = [*base, "Op latency p50", "p90", "p99"]
    if not hashed:
        status = (
            f"Loaded {url}. Not checked against the sha256 its record lists: "
            "a browser hashes only on a page served over https or from localhost."
        )
    elif changed == "copy":
        status = (
            f"{url} does not match the sha256 its record lists, "
            "so the page leaves out its per-rank latency."
        )
    else:
        status = f"Loaded {url}, whose bytes match the sha256 its record lists."
    assert got == [status, base if hashed and changed == "copy" else detail]


def test_job_page_loads_raw_copies_when_the_ranks_file_was_left_out(
    browser: Browser, tmp_path: Path
) -> None:
    records = tmp_path / "records"
    record = _write_board_race_record(records)
    ranks = records / "a-board.ranks.json.gz"
    ranks.write_bytes(ranks.read_bytes() + b"\0")
    out = tmp_path / "out"
    assert main(["report", str(record), "--out", str(out)]) == 0

    www = tmp_path / "www"
    (www / "prism").mkdir(parents=True)
    (www / "prism" / "r1").symlink_to(out, target_is_directory=True)
    handler = functools.partial(Quiet, directory=str(www))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        browser.open(
            f"http://127.0.0.1:{port}/prism/r1/explorer/job.html?rid={BOARD_ID}&ph=0"
        )
        status, no_button, hrefs = browser.eval(
            "[document.querySelector('#ranks-status').textContent,"
            " document.querySelector('#ranks-status button') === null,"
            " [...document.querySelectorAll('#nodes-view a')]"
            ".map((a) => a.getAttribute('href'))]"
        )
        statuses = browser.eval(
            "(async () => await Promise.all([...document.querySelectorAll('#nodes-view a')]"
            ".map((a) => fetch(a.href).then((r) => r.status))))()"
        )
        server.shutdown()
    assert status == "This page links no ranks side file of this record."
    assert no_button is True
    assert statuses == [200, 200, 200, 200]
    assert hrefs == [f"jobs/{BOARD_ID}/a-board-swarm/r{r}-race.json" for r in range(4)]
    assert browser.errors == []


def test_job_page_notes_no_raw_copy_when_every_raw_file_was_left_out(
    browser: Browser, tmp_path: Path
) -> None:
    records = tmp_path / "records"
    record = _write_board_race_record(records)
    raw = records / "a-board-swarm"
    for rank in (0, 1):
        (raw / f"r{rank}-race.json").unlink()
    for rank in (2, 3):
        path = raw / f"r{rank}-race.json"
        path.write_bytes(path.read_bytes() + b"\0")
    out = tmp_path / "out"
    assert main(["report", str(record), "--out", str(out)]) == 0

    www = tmp_path / "www"
    (www / "prism").mkdir(parents=True)
    (www / "prism" / "r1").symlink_to(out, target_is_directory=True)
    handler = functools.partial(Quiet, directory=str(www))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        browser.open(
            f"http://127.0.0.1:{port}/prism/r1/explorer/job.html?rid={BOARD_ID}&ph=0"
        )
        texts, hrefs, has_button = browser.eval(
            "[[...document.querySelectorAll('#nodes-view p')]"
            ".map((p) => p.textContent).filter((text) => /aw output|raw side file/.test(text)),"
            " [...document.querySelectorAll('#nodes-view a')]"
            ".map((a) => a.getAttribute('href')),"
            " document.querySelector('#ranks-status button') !== null]"
        )
        server.shutdown()
    assert texts == ["This page links no raw side file of this phase."]
    assert hrefs == []
    assert has_button is True
    assert browser.errors == []


def side_file_notes(browser: Browser, tmp_path: Path, out: Path) -> Any:
    """Serve `out` alone through a symlink at another depth, open the board
    record's job page at phase 0, and return its ranks status, whether the Load
    per-rank latency button is absent, its Nodes view notes on raw output or a
    raw side file, and the href of each raw link."""
    www = tmp_path / "www"
    (www / "prism").mkdir(parents=True)
    (www / "prism" / "r1").symlink_to(out, target_is_directory=True)
    handler = functools.partial(Quiet, directory=str(www))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        try:
            browser.open(
                f"http://127.0.0.1:{port}/prism/r1/explorer/job.html?rid={BOARD_ID}&ph=0"
            )
            return browser.eval(
                "[document.querySelector('#ranks-status').textContent,"
                " document.querySelector('#ranks-status button') === null,"
                " [...document.querySelectorAll('#nodes-view p')]"
                ".map((p) => p.textContent).filter((text) => /aw output|raw side file/.test(text)),"
                " [...document.querySelectorAll('#nodes-view a')]"
                ".map((a) => a.getAttribute('href'))]"
            )
        finally:
            server.shutdown()


@pytest.mark.parametrize(
    ("side_files", "ranks_note", "raw_note"),
    [
        pytest.param(
            None,
            "Per-rank latency not recorded: this record comes from an older PRISM that listed no side files.",
            "Raw output not recorded: this record comes from an older PRISM that listed no side files.",
            id="older",
        ),
        pytest.param(
            [],
            "This page links no ranks side file of this record.",
            "This page links no raw side file of this phase.",
            id="empty",
        ),
    ],
)
def test_job_page_notes_a_record_that_lists_no_side_file(
    browser: Browser,
    tmp_path: Path,
    side_files: list[dict[str, str]] | None,
    ranks_note: str,
    raw_note: str,
) -> None:
    records = tmp_path / "records"
    record = _write_board_race_record(records)
    doc = json.loads(record.read_bytes())
    doc["side_files"] = side_files
    record.write_text(json.dumps(doc))
    out = tmp_path / "out"
    assert main(["report", str(record), "--out", str(out)]) == 0

    got = side_file_notes(browser, tmp_path, out)
    assert got == [ranks_note, True, [raw_note], []]
    assert browser.errors == []


def test_job_page_links_no_copy_that_an_earlier_report_wrote(
    browser: Browser, tmp_path: Path
) -> None:
    records = tmp_path / "records"
    record = _write_board_race_record(records)
    names = [
        "a-board.ranks.json.gz",
        *(f"a-board-swarm/r{rank}-race.json" for rank in range(4)),
    ]
    original = {name: (records / name).read_bytes() for name in names}
    out = tmp_path / "out"
    assert main(["report", str(record), "--out", str(out)]) == 0
    for name in names:
        (records / name).unlink()
    assert main(["report", str(record), "--out", str(out)]) == 0
    copies = out / "explorer" / "jobs" / BOARD_ID
    assert {name: (copies / name).read_bytes() for name in names} == original

    got = side_file_notes(browser, tmp_path, out)
    assert got == [
        "This page links no ranks side file of this record.",
        True,
        ["This page links no raw side file of this phase."],
        [],
    ]
    assert browser.errors == []


def test_job_page_joins_each_ranks_latency_by_rank(
    browser: Browser, tmp_path: Path
) -> None:
    """A job page served from localhost shows 1024 of the record's 1025 ranks
    after the ranks side file loads. Each row reads its own rank's latency.
    Rank 992 follows the omitted rank 991 and reads the p50 for even ranks."""
    recs = tmp_path / "recs"
    recs.mkdir()
    rid = "data.write-20261001T120000Z-00000000"
    side = RanksFile(
        schema_version="prism.ranks/v1",
        run_id=rid,
        phases=[
            RanksPhaseRecord(
                name="write-4096",
                ranks=[
                    RankDetailRecord(
                        rank=r,
                        histogram=HistogramRecord(
                            scheme="log2-linear-32", counts={509 if r % 2 else 541: 4}
                        ),
                        intervals=None,
                    )
                    for r in range(1025)
                ],
            )
        ],
    )
    compressed = gzip.compress(side.model_dump_json().encode())
    ranks_path = recs / "big.ranks.json.gz"
    ranks_path.write_bytes(compressed)
    record = make_record(
        make_phase(
            [(r // 129, 10**9 + r * 10**6, 10**6, 4) for r in range(1025)],
            name="write-4096",
        ),
        params={"file_size": [4096], "block_size": 4096},
        run_id=rid,
    ).model_copy(
        update={
            "side_files": [
                SideFile(
                    path=ranks_path.name,
                    kind="ranks",
                    sha256=hashlib.sha256(compressed).hexdigest(),
                )
            ]
        }
    )
    record_path = recs / "big.json"
    record_path.write_text(record.model_dump_json(), encoding="utf-8")
    assert main(["report", str(record_path), "--out", str(tmp_path / "out")]) == 0
    handler = functools.partial(Quiet, directory=str(tmp_path))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        browser.open(f"http://127.0.0.1:{port}/out/explorer/job.html?rid={rid}&ph=0")
        browser.eval(LOAD_RANKS)
        rows: list[list[str]] = browser.eval(
            "[...document.querySelectorAll('#ranks-view .rankbox table tr')].slice(1)"
            ".map((row) => [...row.cells].map((cell) => cell.textContent))"
        )
        server.shutdown()
    assert browser.errors == []
    assert len(rows) == 1024
    assert {row[0]: row[4] for row in rows if row[0] in {"992", "993"}} == {
        "992": "2.03 ms",
        "993": "1.02 ms",
    }


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass
