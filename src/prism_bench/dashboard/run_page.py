# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The run page that `prism report --out` writes as `explorer/run.html`: one run's
health strip, a benchmark selector, filters, and pickers, the chosen benchmark's
POSIX checks, then for the chosen slice a sweep with scaling tables, the agents
and delays panels, latency CDFs, links to the focused point's jobs, and a cell
table, with the whole view in the URL. `render_run` precomputes every table
number, and the page's script filters and draws."""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from fractions import Fraction
from functools import partial
from itertools import pairwise
from typing import Any, Literal, NamedTuple, TypeGuard, get_args

from pydantic import Field, SerializerFunctionWrapHandler, model_serializer

from prism_bench.dashboard.catalog import (
    CATALOG,
    DELAY_STATS,
    HEADLINE,
    METRIC_DEFS,
    metric_unit,
)
from prism_bench.dashboard.chart_rules import (
    CAPACITY_METRICS,
    ROLES,
    X_PARAMS,
    LostLevel,
    PhasePart,
    _variant_param,
    catalog_order,
    first_gap,
    mixed_windows,
    pair_words,
    scale_call,
    working_ranks,
)
from prism_bench.dashboard.common import (
    CHECK_GLYPHS,
    READ_PATTERNS,
    CheckState,
    OpMeaning,
    Ring,
    _num,
    _View,
    attempt_keys,
    attempt_words,
    capacity_ring,
    capacity_sweeps,
    capacity_tick,
    capacity_value,
    check_verdict,
    control_cell,
    delay_gap,
    dur,
    failed_repeats,
    headline,
    job_link,
    masked,
    messaging_lines,
    metric_text,
    mode_text,
    one_host,
    op_meaning,
    op_unit,
    pattern_lines,
    race_text,
    record_plane_text,
    tick_label,
    unknown_meaning,
)
from prism_bench.dashboard.explorer import (
    ExplorerCell,
    ExplorerRepeat,
    ExplorerRun,
    _health,
    broken_promises,
    names_targets,
    older_versions,
)
from prism_bench.dashboard.glossary import GLOSSARY, slug, term_links
from prism_bench.dashboard.page import STYLE, chart_script, embedded_json
from prism_bench.evidence import AGENT_SCENARIOS, fs_client
from prism_bench.plan.evaluate import fixed_work
from prism_bench.record import (
    ParamScale,
    Role,
    WorkloadInfo,
)
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.stats import (
    SteadyBytesGap,
    SteadyGap,
    above,
    below,
    bucket_bounds,
    open_floor,
    pool_histograms,
    steady_gap,
)
from prism_bench.summary import (
    FEW_REPEATS,
    FLOORED_METRICS,
    NOT_SET,
    PERCENTILE_FLOORS,
    SOLID_REPEATS,
    AgentCostRow,
    AgentScalingRow,
    Aggregate,
    CapacitySurfaceRow,
    CellRow,
    FailedPhaseRow,
    FindingKind,
    PhaseRow,
    RunRow,
    ScalingLevel,
    SemanticsRow,
    Statistic,
    StripState,
    SurfaceLevel,
    UnrankedReason,
    _aggregate,
    _cells,
    agent_answers,
    cell_costs,
    class_answer,
    counts_as_result,
    defect_cells,
    defect_text,
    gated_scope,
    group_key,
    harness_answer,
    hazard_line,
    hollow_reasons,
    level_why,
    param_text,
    run_params,
    scaling_gap,
    shared_scope,
    solid_level,
    unranked_reason,
    unsettled_cells,
    unsettled_text,
)
from prism_bench.units import (
    efficiency_text,
    latency_text,
    op_rate,
    percent_text,
    signed_duration,
)

FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Checkpoint", ("checkpoint.",)),
    ("Data loading", ("data.",)),
    ("Metadata", ("metadata.",)),
    ("Coordination", ("coord.",)),
    ("Agent and swarm", ("agent.", "swarm.")),
    ("Workflow", ("workflow.",)),
    ("fio", ("fio.",)),
)
"""The benchmark selector's families, in selector order, with the scenario name
prefixes each holds. A scenario of no family, such as `selftest.sleep`, goes under
"Other"."""


_LABELS = {
    "ranks_per_node": "ranks per node",
    "scenario_version": "scenario version",
    "sweep_nodes": "swept nodes",
}


def render_run(
    runs: Sequence[ExplorerRun],
    each: Callable[[ExplorerRun, RunView], None] | None = None,
) -> str:
    """Return the run page as one HTML document that loads nothing. Its script
    reads the run id from `?run=`, falling back to the only run when `runs` holds
    one, and keeps the benchmark, part, metric, x axis, filters, and focused
    point in the URL. The `RunView` of each run is embedded as one JSON object
    `{"runs": [...], "terms": [...]}`, with the `slug` of every glossary term, in
    the `<script type="application/json" id="run-views">` element, and the page's
    text comes only from it or from constants. The top bar lists the run's targets
    under its name and links to the run index, the glossary page, and the evidence
    page, the Answers section lists each benchmark's answer lines, then the run's
    `hazard_lines`, and each section links its terms to the glossary page.
    When given, `each` gets each run and its view before the view is dumped.
    Raises `IoError` kind `io_error` as `chart_script` does, and what `each` raises."""
    views = []
    for run in runs:
        view = run_view(run)
        if each is not None:
            each(run, view)
        views.append(view.model_dump(mode="json"))
        del view
    data = embedded_json({"runs": views, "terms": sorted(map(slug, GLOSSARY))})
    script = chart_script("run.js")
    caveat_terms = (
        "Caveat",
        "Attempt",
        "Campaign",
        "Busy client",
        "Degraded timing",
        "Work exhausted",
        "Imbalanced",
        "Rate missed",
        "Copy not offloaded",
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>PRISM run</title><style>{STYLE}{_STYLE}</style></head><body>"
        '<header class="bar"><div><b id="name">PRISM run</b>'
        '<small id="targets"></small></div>'
        '<nav><a href="graphs.html">Graphs</a><a href="index.html">All runs</a>'
        '<a href="glossary.html">Glossary</a>'
        '<a href="../evidence.html">Verdict and evidence</a></nav>'
        '<button id="copy" type="button">Copy link</button></header><main>'
        '<section id="health"><h2>Health</h2><ul class="strip" id="strip"></ul>'
        f"{term_links(('Degraded timing', 'Idle client', 'Host drift', 'p50, p90, p99, p99.9'))}"
        "</section>"
        '<section id="view"><h2>Benchmark</h2><p class="q">Pick a benchmark, then '
        "slice it by any setting that varies.</p>"
        '<div class="pick" id="pickers"></div><div id="chips"></div>'
        '<p class="lede" id="answer"></p><p class="note" id="meaning"></p>'
        f"{term_links(('Throughput', 'Steady throughput', 'Op rate', 'Steady op rate', 'Rate percentiles', 'Rank', 'Node', 'Repeat', 'Per-rank completion time', 'Paced scan', 'Node sweep', 'Victim and neighbor', 'Cell'))}"
        '</section><section id="checks"><h2>POSIX checks</h2><p class="q">Which '
        "POSIX properties held for this benchmark, which broke, and on which "
        "calls?</p>"
        '<div id="checks-view"></div><p class="note" id="checks-note" hidden>'
        "Each row sums the checks of "
        "every record of one property, target, placement, and cell, failed and "
        "superseded records included. The POSIX promises held gate counts the "
        "promised checks of an ok record that judged an event, and of any other "
        "record only those that broke or timed out. "
        "Only a promised property that broke or timed out fails a run. Misses by "
        "call give each syscall's misses over its calls, for the checks that count "
        "their calls.</p></section>"
        '<div id="charts">'
        '<section id="sweep"><h2>Sweep</h2><p class="q">How does the metric change '
        "along the x axis, and where does it stop scaling?</p>"
        '<p class="lede" id="sweep-title"></p><div id="sweep-chart"></div>'
        '<p class="note">Each mark is the median over repeats, and its whiskers run '
        "from the min to the max. A hollow mark has fewer than 3 repeats that hold "
        "its metric, degraded timing, work exhausted, raw side files incomplete, "
        "an agent at iteration cap, agent think not recorded, a kept defect, such "
        "as a verify mismatch of a replaced attempt, or an unsettled record. A busy "
        "client is listed "
        "as a caveat but leaves the mark solid. Click a "
        'mark to list that point\'s jobs below.</p><div id="scaling"></div>'
        '<p class="note" id="scaling-note">Each scaling table covers every point of '
        "one line, whatever the chips of the x axis select. Efficiency is the rate's "
        "gain over the first point divided by the gain in ranks or nodes, so 100% "
        "is a rate that grows as fast as the scale. Per node is the median rate over "
        "the point's node count, or over the nodes a node sweep's sub-phase swept. "
        "Only solid points before the "
        "line's first hollow point count toward the peak and the knee. "
        "Imbalance alone does not make a point hollow. The knee is the first "
        "supported decrease, the first step from such a point to the next that "
        "falls by more than the spread of both. It finds where the rate first "
        "falls, not where it flattens. Gain per added rank or node is the rate "
        "gained from the previous point per added rank or node, as a share of the "
        "previous point's rate per rank or node. Along ranks, it counts only the "
        "ranks that did ops, as efficiency does. At 100% each added rank or node "
        "adds as much as the earlier ones did, and at 0% it adds nothing. A step "
        "to or from a point hollow only for under 3 repeats gives the fewer "
        "count, as 1 repeat. A step to or from a point that is hollow for any "
        "other reason, such as a level of an agent sweep where under 3 repeats "
        "count, has no gain. A line where a step changes both the node count and "
        "the ranks per node along the ranks, or both the ranks and the ranks per "
        "node along the nodes, has neither and no efficiency or gain. The Sweep "
        "leaves its marks unjoined.</p>"
        f"{term_links(('Median', 'Spread', 'Hollow mark', 'Efficiency', 'Peak', 'Knee', 'Strong and weak scaling', 'Agents per node'))}"
        "</section>"
        '<section id="agents" hidden><h2>Agents</h2><p class="q">How do steps per '
        "node, efficiency, and step latency move as agents share a node, and where "
        'does the slowdown rule fail?</p><div id="agents-view"></div>'
        '<p class="note">One line per agents sweep, a node-local control gray and '
        "dashed, each named in the legend. Each mark is the median over the repeats, "
        "its whiskers the min to the max, hollow where the level is hollow, is "
        "confounded, or has a kept defect, ringed at a shared sweep's first slow "
        "level, or at its first failing level when that level failed only on a defect, "
        "and dashed-ringed at each mixed level. Each "
        "sweep's table gives every tested level's numbers, its slowdown rule "
        "verdict, and its p50 difference from its node-local control.</p>"
        f"{term_links(('Agents per node', 'Held line', 'Slowdown rule', 'Efficiency', 'Difference from node-local at the same density', 'Node-local control', 'Hollow mark'))}"
        "</section>"
        '<section id="delays" hidden><h2>Delays</h2><p class="q">How long did each '
        "read pattern take to see the new state?</p>"
        '<div id="patterns"></div><div id="delays-view"></div>'
        '<p class="note">Each delay is an upper bound, from the publish to the '
        "read that saw the new state on the reader's clock. Each mark is the median "
        "over repeats of each repeat's p50, p99, or max, its whiskers the min to "
        "the max. A timed-out poll joins no step of the cumulative chart, so a "
        "line ends at the share of polls that saw the new state by the timeout. "
        "The chips hide read patterns.</p>"
        f"{term_links(('First-try stale', 'CDF', 'p50, p90, p99, p99.9'))}</section>"
        '<section id="cdf"><h2>Latency distribution</h2><p class="q">What share of '
        "ops finished within each latency?</p>"
        '<div id="cdf-chart"></div><div id="cdf-table"></div>'
        '<p class="note">Each line pools the latency histograms of every repeat and '
        "rank of one point. A percentile reads as at most the largest latency of "
        "its histogram bucket, which is within 1/32 of the true value. In the "
        "histogram bucket with fio's open top bin, it reads at least 16.9 s.</p>"
        '<p class="note" id="cdf-note"></p>'
        f"{term_links(('CDF', 'p50, p90, p99, p99.9'))}</section>"
        '<section id="jobs"><h2>Jobs of this point</h2>'
        '<p class="q">Which jobs measured the focused point? Open one for its '
        'timeline, ranks, and nodes.</p><div class="pick" id="focus"></div>'
        '<ul id="job-list"></ul></section>'
        '<section id="cells"><h2>Cells</h2><p class="q">Every number of every point '
        "that the filters keep.</p>"
        '<table id="points"></table>'
        '<p class="note" id="empty" hidden>No point matches the filters.</p>'
        f"{term_links(caveat_terms)}"
        "</section></div>"
        '<section id="answers"><h2>Answers</h2><p class="q">How does each benchmark '
        "of this system scale, in one line?</p>"
        '<ul class="answers" id="answer-list"></ul>'
        '<p class="note">Each answer reads the scaling table of the benchmark\'s '
        "headline metric along the ranks or the nodes, whichever has more points on "
        "lines of two or more, the ranks on a tie. It makes its call from solid "
        "points only. A line makes no call when a step changes both the node count "
        "and the ranks per node along the ranks, or both the ranks and the ranks per "
        "node along the nodes. The headline metric is the rate, or the op latency p50 "
        "for the phases whose pages lead with it, when every point has a p50. "
        "Without two solid points it gives the medians and says why "
        "it makes no call. Each part's clause then gives the p99 against the p50 "
        "at the solid point where that ratio is largest, from points whose p50 and "
        "p99 each come from 3 or more repeats, else the max against the p50 by the "
        "same rule. A part whose ranks end each op together gives the max against "
        "the p50 by the same rule, never the p99, since its percentiles sort its "
        "events. A benchmark that ran on two or more "
        "targets gets one answer per target, read from that target's points alone. "
        "Click an answer to open its benchmark.</p>"
        f"{term_links(('Answer', 'Benchmark', 'Phase', 'Peak', 'Spread', 'Solid point', 'Hollow mark', 'Strong and weak scaling', 'p50, p90, p99, p99.9', 'Per-rank completion time', 'Difference from node-local at the same density', 'Node-local control', 'Held line', 'Slowdown rule', 'Seal', 'Seal-to-consume delay', 'Censored seal', 'Tail read'))}"
        "</section>"
        "</main>"
        f'<script type="application/json" id="run-views">{data}</script>'
        f"<script>{script}</script></body></html>\n"
    )


_LOAD_FILLS = ("u2", "u1", "mid", "d1", "d2", "d3")
_LOAD_EDGES = (0.9, 0.97, 1.03, 1.1, 1.5)
"""The diverging bins of a rank's `load_ratio`, blue for a rank faster than the
median rank and red for a slower one. An edge opens the bin above it."""


_STYLE = (
    "ul.answers{padding-left:20px}ul.answers li{margin:4px 0}"
    "ul.answers a{color:inherit}#answer{white-space:pre-line}"
    "#targets span{display:block;font-size:12px;color:var(--ink3)}"
    "ul.strip{list-style:none;padding:0;margin:0;display:flex;flex-wrap:wrap;gap:8px}"
    "ul.strip li{border-left:4px solid var(--axis);padding:4px 12px;"
    "background:var(--page);border-radius:4px}"
    "ul.strip li.ok{border-color:var(--good)}ul.strip li.warn{border-color:var(--warn)}"
    "ul.strip li.fail{border-color:var(--crit)}"
    ".pick{display:flex;flex-wrap:wrap;gap:12px 24px;margin:8px 0}"
    ".pick label{display:flex;flex-direction:column;font-size:12px;color:var(--ink3)}"
    ".pick select,.chips button{font:inherit;color:var(--ink1);"
    "background:var(--surface);border:1px solid var(--grid);border-radius:4px;"
    "padding:4px 8px}"
    ".chips{display:flex;flex-wrap:wrap;align-items:center;gap:4px;margin:4px 0}"
    ".chips b{min-width:120px;font-size:12px;color:var(--ink3)}"
    ".chips button{cursor:pointer;padding:2px 10px;border-radius:12px}"
    ".chips button[aria-pressed=true]{background:var(--s1);color:#fff;"
    "border-color:var(--s1)}"
    "#points td.num{text-align:right;white-space:nowrap}"
    "#points tbody tr{cursor:pointer}#points tr.focused td{background:var(--page)}"
    "td small{display:block;color:var(--ink3)}th.chosen,td.chosen{font-weight:600}"
    "table.scaling caption{text-align:left;color:var(--ink2);padding:12px 0 4px}"
    "tr.hollow-row td{color:var(--ink3)}td.num{text-align:right}"
    "span.key{margin-right:16px;white-space:nowrap}"
    "span.level{margin-right:8px;cursor:help}.grid4{display:flex;flex-wrap:wrap;gap:8px}"
    ".rankgrid{display:flex;flex-wrap:wrap;gap:2px;margin:8px 0}"
    ".rankgrid span{width:14px;height:14px;border-radius:2px}"
    ".rankbox{max-height:360px;overflow:auto}"
    "#sweep-chart{overflow-x:auto}"
    ".cpubar{display:inline-block;height:8px;margin-left:8px;background:var(--s1)}"
    "td.differs{border-left:3px solid var(--warn);font-weight:600}"
    + "".join(f".fill-{f}{{background:var(--{f})}}" for f in _LOAD_FILLS)
    + ".fill-idle{background:var(--axis)}"
)


class Dim(_View):
    """A coordinate of the points of a part: its key in the URL, its label, and its
    values as text, numbers sorted by value and a categorical param's values in
    catalog order. `numeric` maps each value to its number when the key is one of
    `X_PARAMS` and every value is a positive number, and is None otherwise. The
    Sweep and the compare Overlay place a numeric x by value on a log2 axis and
    draw any other x as marks with no line. `ticks` maps each value to the sweep
    tick `_ticks` gives it, its header and then the line of each placement at it;
    a coordinate without ticks, such as any in a neighbor job's role, whose ranks
    per node the document does not hold, has each value as its tick."""

    key: str
    label: str
    values: list[str]
    numeric: dict[str, float] | None = None
    ticks: dict[str, list[str]] = Field(default_factory=dict)


class Metric(_View):
    """A metric the picker offers: its id in the URL, its label with its unit, and
    the rate it counts, `throughput` in bytes/s or `ops` in ops/s, `per_op` for a
    count per op, None for an op latency in ns. A page formats its numbers by
    `rate`."""

    id: str
    label: str
    rate: Literal["throughput", "ops", "per_op"] | None


class JobLink(_View):
    """One repeat's run id, phase index, and link to its job page, or None
    when its record has no job page."""

    run_id: str
    phase_index: int
    href: str | None


class Point(_View):
    """One cell of a part. `at` maps each `Dim` key to the cell's value. `values`
    maps each `Metric` id to the median over repeats and a note: the min to max
    when the repeats differ, then `from <n> of <repeats> repeats` when only n
    repeats hold the metric, else empty, or, for a missing median `-`, why it is
    missing. `numbers` maps each `Metric` id with a median to its `Aggregate`, in
    bytes/s, ops/s, or ns, and `metric_repeats` maps it to the count of repeats
    that hold it, because the summary leaves a repeat's null value out of the
    median. `repeats` is the cell's, and `caveats` its caveats
    plus `busy client` when the client of some repeat's record was not idle,
    which never makes the point hollow. `hollow` says why the point gives no
    peak or knee, its `summary.hollow_reasons`, which the graphs page reads too,
    empty when it gives them. `solid` is true when `hollow`
    is empty, the only points that give a peak or a knee. `cdf` holds, for each bucket of the latency
    histograms of every repeat pooled, its largest latency in ns and the count
    of latencies up to it, None when some repeat has no histogram.
    `open_floor_ns` is the last bucket's floor in ns when it is open, else None.
    `jobs` has one link entry per repeat in repeat order. `cell` is the cell the
    point shows, which only Python reads, so the run page's JSON leaves it out.
    `placement` maps the key of each `Dim` with ticks
    to the line of the point's placement under its tick, so a page names only
    the placements of the points it draws. `version` gives, for a cell whose
    records an older scenario version wrote than this PRISM's, the scenario,
    that version, and the installed one, as `agent.session v8, current v12`,
    else "". `builds` holds the distinct builds of the point's repeats in repeat
    order, by `source_digest` or else `tool_version`, when the part's points
    come from two or more builds."""

    at: dict[str, str]
    placement: dict[str, str]
    values: dict[str, tuple[str, str]]
    numbers: dict[str, Aggregate]
    metric_repeats: dict[str, int]
    repeats: int
    caveats: str
    hollow: str
    solid: bool
    cdf: list[tuple[int, int]] | None
    open_floor_ns: int | None = None
    cell: ExplorerCell = Field(exclude=True)
    jobs: list[JobLink]
    version: str = ""
    builds: list[str] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _without_empty_builds(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        """Leave out `builds` when the part's points share one build."""
        doc: dict[str, Any] = handler(self)
        if not self.builds:
            doc.pop("builds", None)
        return doc


class ScaleRow(_View):
    """One point of a `ScaleLine`: its x value, its rate, its rate per node,
    `per_node`, which reads `-` where the rate has no number and for a role of a
    neighbor job, and which divides by the swept nodes for a node sweep's
    sub-phase, its efficiency against the line's first point, its p99 with a
    ratio when both p99s have no bound and, when only some repeats hold a p99,
    `from <n> of <repeats> repeats`, whether it is `solid`, and `counts`, whether
    the line's peak and knee read it.
    When the line has a `no_call` reason, every row reads `no: <reason>`.
    Otherwise `counts` reads `yes`, `no: <why>` with `Point.hollow` for a hollow
    point, `no: no point` for a lost level, or `no: past <gap>` for a solid
    point past the line's `first_gap`. `gain` is the rate gained over the
    previous row per added rank or node, as `_scale_line` words it."""

    x: str
    rate: str
    per_node: str
    efficiency: str
    gain: str
    p99: str
    solid: bool
    counts: str


Scaling = Literal["strong", "weak", "fixed time", "mixed", "none"]
"""The scaling that the work a scale line holds makes, as `_held` finds it:
strong or weak, a fixed time limit, a mix of time-limited and out-of-work
repeats, or none claimed."""


class ScaleLine(_View):
    """The points of a part that differ only along a scale axis, by index into
    `Part.points` in x order, with the scaling table: the `Metric` id of its
    rate, the `rate_metric` of its first point's cell, one `ScaleRow` per point
    and per `lost` level, in x order, the work params the line holds and the
    scaling they make, or its time limit, the peak, and the knee, which is empty
    when the peak says why the line has neither. `past` describes the hollow
    points at or past the line's first gap, and is empty when there are none
    or the line has a `no_call`. `lost` lists the line's levels
    whose every record failed or was skipped. `no_call` is why the line can make
    no scaling call, from `_shift` or a gated scope, else empty. The peak
    then reads `No peak or knee: <no_call>`. The Sweep and the compare Overlay
    leave the line's marks unjoined, only for rates when `rate_only` is true.
    `scaling` is the kind of scaling that `held` states,
    and `peak_at` the peak's value and place that `peak` gives after `Peak`, or
    None when it gives none. Only `_answer` and `_scaling` read them, so the run
    page's JSON leaves them out."""

    points: list[int]
    rate: str
    rows: list[ScaleRow]
    lost: list[LostLevel]
    held: str
    peak: str
    knee: str
    past: str
    no_call: str
    rate_only: bool
    scaling: Scaling = Field(exclude=True)
    peak_at: str | None = Field(exclude=True)


class Sweep(_View):
    """The scaling tables of a part over scale axis `x`, `ranks` or `nodes`, each
    line in its own rate, which may differ from the part's `default`. `drop`
    lists the other scale coordinates that move with `x` along a line, so they
    do not split it: both, or when that would put two points of one x on a
    line, `ranks_per_node` along `ranks` and `ranks` along `nodes`, else none."""

    x: str
    drop: list[str]
    lines: list[ScaleLine]


STRIP_GLYPHS: dict[StripState, str] = {
    "pass": "●",
    "fail": "✕",
    "mixed": "◑",
    "hollow": "◐",
    "not run": "○",
}
"""The glyph of each state of an agents sweep's level strip, which carries the
state without color."""


class CapacityLine(_View):
    """The header of one agents sweep, on a capacity card and the run page's
    Agents panel: its system, whether it is a node-local control, its held
    line's `short` and `text`, or `held line not recorded`, each level of its
    strip as its label, such as `64✕`, its state, and its words, such as `64
    agents/node: fail (efficiency 3)`, its frontier, the tests that failed at
    its first slow level, and the hazard line of its levels' cells."""

    system: str
    control: bool
    held: str
    held_text: str
    strip: list[tuple[str, StripState, str]]
    frontier: str
    binding: str | None
    hazards: str | None


def capacity_line(
    row: CapacitySurfaceRow,
    a: AgentScalingRow,
    semantics: Sequence[SemanticsRow],
    selected: Collection[str],
) -> CapacityLine:
    """Return the header of the sweep `row`, judged in `a`, whose hazard line
    counts the `semantics` rows of its level cells' records whose run ids are
    in `selected`, since `agent.session` records no hazard block. Raises
    nothing."""
    judged = {lvl.level: lvl for lvl in a.levels}
    cells = {s.cell for s in row.levels}
    checks = [c for c in semantics if c.cell in cells and c.run_id in selected]
    return CapacityLine(
        system=row.target_label,
        control=row.role == "node-local control",
        held="held line not recorded" if row.held is None else row.held.short,
        held_text="" if row.held is None else row.held.text,
        strip=[
            (
                f"{x.level}{STRIP_GLYPHS[x.state]}",
                x.state,
                _strip_words(x.level, x.state, judged.get(x.level)),
            )
            for x in row.strip
        ],
        frontier=row.frontier,
        binding=row.binding,
        hazards=hazard_line(row.target_label, [], checks),
    )


def _strip_words(level: int, state: StripState, judged: ScalingLevel | None) -> str:
    """Return the words of one level of a strip, its state, then, for a tested
    level `judged`, each test that its counted repeats failed with their count,
    and its `level_why`."""
    words = f"{_count(level, 'agents')}/node: {state}"
    if judged is None:
        return words
    why = [f"{test} {k}" for test, k in judged.failed_tests.items()]
    why += [w] if (w := level_why(judged)) is not None else []
    return f"{words} ({'; '.join(why)})" if why else words


class AgentLevel(_View):
    """One row of an agents scaling table, a tested level of an agents sweep:
    its agents per node, its `capacity_tick`, and its columns, the agents per
    node, ranks, nodes, ranks per node, steps/s, efficiency, step p50 and p99,
    p99 over the 1-agent p99, slowest agent over the median agent, verdict,
    failed tests with their counts, p50 difference from node-local at the same density
    with its `pair_words`, and the `defects` of its cell followed by its `level_why`,
    each `-` where the level has none, then its `capacity_value` of each of
    `CAPACITY_METRICS` that it has, whether its marks are hollow, and its
    `capacity_ring`."""

    level: int
    tick: str
    cells: list[str]
    numbers: dict[str, Aggregate]
    hollow: bool
    ring: Ring | None


class AgentSweep(_View):
    """One agents sweep of a part for the Agents panel: its `capacity_line`
    and one `AgentLevel` per tested level, in level order."""

    head: CapacityLine
    levels: list[AgentLevel]


class DelayRow(_View):
    """One cell of a poll benchmark's `visibility` part for the Delays panel:
    its read pattern, as `READ_PATTERNS` words it, `where` it ran, its target
    and rank layout, then each other param whose value differs between the
    part's rows, the median over repeats of each repeat's delay `p50`, `p99`,
    and `max` with its min to max, or `-` and its `delay_gap`, and `numbers`,
    each of those medians with its min and max, the polls whose first try saw
    stale state over all polls, the polls that timed out, and `seen`, the share
    of polls that saw the new state by each delay upper bound of its
    `delay_cdf`."""

    pattern: str
    where: str
    values: dict[str, tuple[str, str]]
    numbers: dict[str, Aggregate]
    stale: str
    timed_out: int
    seen: list[tuple[int, float]]


class Part(_View):
    """The cells of one benchmark that share a phase, role, pass, and direction.

    - `id` identifies them in the URL. `label` names them in the page, as
      `read` or `load neighbor contended`, without direction `all` or the file
      size that ends a data phase's name.
    - `meaning` says what one op is and whether every rank's op ends at once,
      from the `workload` of the records of the benchmark's own scenario, or why
      the page cannot say: the records predate `workload`, the part is a
      neighbor role of another scenario, whose record holds only the victim's
      `workload`, or the records disagree.
    - `why` is the `Headline.why_for` of the part's phase, which names the metric
      that the graphs page's scoreboard row ranks and the one that the part's
      answers lead with, else empty, and the run page's JSON leaves it out when empty.
    - `synchronized` is true when `meaning` says that every rank ends each op
      together, so every rank's load ratio and op time are equal by construction.
    - `metrics` lists the rates some point has, a throughput or steady
      throughput only where the throughput median is above 0, then every
      percentile of a rate over intervals, or of the op latency, when some
      point has one of that rate or of the latency, so a point that lacks one
      says why. A part whose repeats all ran paced scans
      adds `_SCAN_METRICS`. `default` is `p50` when the `headline` of the
      part's scenario and phase is `latency_p50_ns` and every cell has a p50,
      else the first cell's `rate_metric`, else the first.
    - `dims` lists the coordinates whose values differ between the points, in
      sweep order: the params, a file size that names the phase, `ranks`,
      `nodes`, the job's node count, `ranks_per_node`, the node indexes of a
      node sweep's sub-phase as `sweep_nodes`, the scenario version, the
      target, and, for a neighbor job's role, the other role's scenario, ranks,
      params, and scenario version as `neighbor.<key>` or `victim.<key>`. Such a role has no `ranks_per_node`, since its ranks may
      fill only some of the job's nodes and the document does not say which.
      When two points still share every coordinate, as two neighbor jobs that
      differ only in `placement` do, each point adds its summary `cell` id. A
      list value sorts by its first item.
    - `shared` lists the other coordinates, which have one value at every point,
      in the same order, each with that value. Only the compare page reads them,
      so the run page's JSON leaves them out.
    - `points` holds one entry per cell, in cell order.
    - `focus` is the index of the point the page opens on when the URL names
      none, as `_focus` picks it.
    - `latency` names op latency: "Time from scan start" when every repeat ran
      paced scans, else "Per-rank completion time" for synchronized ops, else
      "Completion latency (fio clat)" when fio timed every repeat, its latency
      `method` being `fio_histogram`, else "Op latency".
    - `sweeps` holds one `Sweep` per scale axis, `ranks` or `nodes`, that is a
      dim, and none when the part's `headline` is None.
    - `x` is the axis of the sweep with more scaling-table rows in its
      `_scaled` lines, `ranks` on a tie, or empty without a sweep. A part of one
      target's cells answers along it, and the page's x axis starts there.
    - `whole` is, for the read or write part of a fio phase, the id of the
      phase's `all` part, which the job page uses for its whole-phase numbers,
      else None.
    - `answers` says how the part's `default` moves along the scale, in clauses
      that `_answer` words, and is empty when the part's `headline` is None. It
      holds one `(label, clause)` pair per target of the cells, sorted
      by label, each clause read from that target's cells as a part of only
      those cells reads. The label is None when every cell of the part's
      benchmark shares one target.
    - `no_call` holds, for each pair of `answers`, the reason that no line of
      its clause makes a scaling call, which the clause gives once, else "",
      and the clause without that reason, as `_answer` returns them. Only
      `run_benchmarks` reads it, to give once a reason that every part of an
      answer line shares, so the run page's JSON leaves it out.
    - `agents` holds the run's `capacity_sweeps` among the part's cells, in the
      summary's order, and `delays` the `_delays` of its cells."""

    id: str
    label: str
    whole: str | None
    answers: list[tuple[str | None, str]]
    no_call: list[tuple[str, str]] = Field(exclude=True)
    meaning: str
    why: str = ""
    synchronized: bool
    latency: str
    metrics: list[Metric]
    default: str
    dims: list[Dim]
    shared: list[Dim] = Field(exclude=True)
    points: list[Point]
    focus: int
    sweeps: list[Sweep]
    x: str
    agents: list[AgentSweep]
    delays: list[DelayRow]

    @model_serializer(mode="wrap")
    def _without_empty_why(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        doc: dict[str, Any] = handler(self)
        if not self.why:
            doc.pop("why", None)
        return doc


class Benchmark(_View):
    """One scenario of the run's cells, its `FAMILIES` family, its parts, and its
    answer lines. The lines of `swarm.eventlog` start with one per row of the
    run's `record_plane`, `<cell label without its target> on <target>:
    <record_plane_text>`. When every cell shares one target, the next line gives
    the scenario's name, then each part's clause. Else each target of the cells gets
    one line, sorted by label, that gives `target <label>:` after the name, then
    the clause of each part that ran on that target. A part's clause is its
    `answers` clause for the line's target, then the `_latency_clause` of its
    points on that target. A clause follows its part's id when the scenario has
    two or more parts, and semicolons join the clauses. When a line holds the
    clauses of two or more parts and the `no_call` of each holds the same
    reason, the clauses leave it out and the line ends with `; no phase makes a
    scaling call because <reason>`. The text report prints the same lines. A
    scenario with no cell, whose selected records all failed or skipped, has no
    parts. A scenario whose checks broke a promise, timed out on one, or
    violated an unpromised property adds one line per property, target, and
    placement as `_check_answers` writes it. Then each of the run's hazard rows
    of the scenario adds `<cell label without its target> <phase> hazards on
    <target>: <text>`. A poll benchmark then adds its `pattern_lines`,
    `coord.visibility` its `messaging_lines`, each `coord.replace` cell with
    rename race counts `<cell label without its target> on <target>:
    <race_text>`, each cell of a mode that `mode_text` words `<cell label
    without its target> on <target>: <mode_text>`, each such line once, so the
    read cells of every size of one sparse `data.read` give one line, and then
    come the lines that `_failure_lines` writes for its failed and skipped
    records. `checks` holds the `CheckLine`s of the scenario's records."""

    name: str
    family: str
    parts: list[Part]
    answers: list[str]
    checks: list[CheckLine] = Field(default_factory=list)


class CheckLine(_View):
    """The `semantics` rows of one property, target, placement, and cell of a
    run, every record of it, failed and superseded ones included, judged by
    `check_verdict`: the property, the target's label when `names_targets`,
    else None, the placement, such as `8r·2n`, the cell's params as
    `cell_label` gives them, without the scenario, the ranks, and the target,
    `-` without any, whether the rows that decide the state promised the
    property, the state, its `CHECK_GLYPHS` glyph, and its `_STATE_WORDS` words,
    `held on one host` when `one_host` finds its checks on one host, the
    checked, violations, and timeouts of those rows, the violations by call as
    `CheckVerdict.counts` gives them, `-` for rows that do not count their calls,
    the records by status, such as `1 failed`, and the first example."""

    property: str
    target: str | None
    place: str
    cell: str
    promised: bool
    state: CheckState
    glyph: str
    outcome: str
    checked: int
    violations: int
    timed_out: int
    misses: str
    records: str
    example: str | None


HealthState = Literal["fail", "ok", "warn", "info"]


class RunView(_View):
    """What the run page shows of one run. `targets` gives each of the run's
    `targets` as `<fs_type> <export> at <path>`, then the server addresses its
    hosts reached it through, as `nfs4 /home at /mnt/home through 10.0.0.1`. `strip`
    lists the health strip's items: one per `broken_promises` line, then one per
    `criterion failed` and `criterion inconclusive` finding, its title and its
    first item's words, then the records that finished, the phases' timing, the
    idle client, then the older scenario versions, then one item per scope of a
    `mount drift`, `client drift`, `mixed toolchain`, or `server addresses`
    finding, else "No host drift found", then one item per `tail stall` or
    `slow op` finding, its title and the numbers of its worst item.
    `benchmarks` are by `FAMILIES` order, then by name, and `hazard_lines` are
    the run's, which the Answers section gives after them.
    `lead` is the benchmark the page opens on, `_lead` of the benchmarks."""

    id: str
    name: str
    targets: list[str]
    strip: list[tuple[HealthState, str]]
    benchmarks: list[Benchmark]
    hazard_lines: list[str]
    lead: str | None = None


_DRIFT: dict[FindingKind, str] = {
    "mount drift": "Mount options differ between hosts: ",
    "client drift": "Client facts differ between hosts: ",
    "mixed toolchain": "Tool binaries differ between nodes or repeats: ",
    "server addresses": "Hosts ",
}
"""The findings about the hosts of one export that the strip shows, with the words
before each of their scopes, such as `noac on 2 hosts, absent on 6 hosts` or
`reached through 2 server addresses: 10.0.0.1 on 3 hosts, 10.0.0.2 on 5 hosts`."""

_CRITERIA: tuple[FindingKind, ...] = ("criterion failed", "criterion inconclusive")
"""The findings of plan criteria that the strip shows after the broken promises,
one item per finding with its title and the words of its first item, such as `2
plan criteria failed. First: metadata.create create ops_per_s at ranks=4: median
of 3 repeats, 40,500 ops/s against >= 100,000 ops/s`."""

_TAILS: tuple[FindingKind, ...] = ("tail stall", "slow op")
"""The findings of ops far slower than the p50 that the strip shows, one item per
finding with its title and the numbers of its worst item, such as `1 workload had
p99.9 at least 100x p50 on ext4:/mnt/fixture. Largest ratio: metadata.create
ranks=2 create: p99.9 150 ms against p50 1.00 ms, 150x`."""


class _Metric(NamedTuple):
    id: str
    field: str
    stat: Statistic | None = None
    label: str = ""

    @property
    def rate(self) -> Literal["throughput", "ops", "per_op"] | None:
        tags: dict[str, Literal["throughput", "ops", "per_op"] | None] = {
            "B/s": "throughput",
            "op_rate": "ops",
            "RPCs/op": "per_op",
            "ns": None,
        }
        return tags[METRIC_DEFS[self.field].dimension]


_METRICS = (
    _Metric("throughput", "throughput_bps"),
    _Metric(
        "steady_throughput",
        "throughput_steady_bps",
        label="Steady throughput, {unit}",
    ),
    _Metric("throughput-p1", "rate_per_interval_p1", "p1"),
    _Metric("throughput-p10", "rate_per_interval_p10", "p10"),
    _Metric("throughput-p50", "rate_per_interval_p50", "p50"),
    _Metric("throughput-p90", "rate_per_interval_p90", "p90"),
    _Metric("throughput-p99", "rate_per_interval_p99", "p99"),
    _Metric("ops", "ops_per_s"),
    _Metric("steady_ops", "ops_steady_per_s", label="Steady op rate, {unit}"),
    _Metric("ops-p1", "ops_per_interval_p1", "p1"),
    _Metric("ops-p10", "ops_per_interval_p10", "p10"),
    _Metric("ops-p50", "ops_per_interval_p50", "p50"),
    _Metric("ops-p90", "ops_per_interval_p90", "p90"),
    _Metric("ops-p99", "ops_per_interval_p99", "p99"),
    _Metric("p50", "latency_p50_ns", "p50"),
    _Metric("p90", "latency_p90_ns", "p90"),
    _Metric("p99", "latency_p99_ns", "p99"),
    _Metric("p99.9", "latency_p999_ns", "p99.9"),
    _Metric("max", "latency_max_ns", "max"),
    _Metric("wire_per_op", "wire_per_op", label="Wire ops per op, {unit}"),
)
"""Each metric of the picker with its `cells` column and statistic. A statistic
comes from op latencies or rates over the phase's full intervals. `max` reads
the `phases` column of the repeats, as no `cells` column holds it. `label`
overrides the label that `_label` builds. `{unit}` holds the metric's unit."""

_SCAN_METRICS = (
    _Metric("response-p50", "response", "p50"),
    _Metric("response-p90", "response", "p90"),
    _Metric("response-p99", "response", "p99"),
    _Metric("entry-p50", "per_entry", "p50"),
)
"""The metrics of a paced scan part, each the percentile `stat` of the `scans`
field `field` of the repeats, which no `cells` column holds."""
_SCAN_WORDS = {"response": "Response from due time", "per_entry": "Time per entry"}
"""The label of each `_SCAN_METRICS` field, before the percentile."""


def run_view(run: ExplorerRun) -> RunView:
    """Return the `RunView` of `run`, with the benchmarks of `run_benchmarks`.
    Raises nothing."""
    benchmarks = run_benchmarks(run)
    return RunView(
        id=run.id,
        name=run.name,
        targets=[
            f"{t.fs_type} {t.export} at {t.path}"
            + (f" through {', '.join(t.servers)}" if t.servers else "")
            for t in run.targets
        ],
        strip=_strip(run),
        benchmarks=benchmarks,
        hazard_lines=run.hazard_lines,
        lead=_lead(run, benchmarks),
    )


def run_part_key(cell: ExplorerCell) -> PhasePart:
    """Return the run page's part identity for `cell`. Raises nothing."""
    row = cell.summary
    return PhasePart(_kind(row, cell.params)[0], row.role, row.pass_, row.direction)


def run_benchmarks(run: ExplorerRun) -> list[Benchmark]:
    """Return the benchmarks of `run` by `FAMILIES` order, then by name, with one
    `Part` per phase, role, pass, and direction of each scenario of its cells and
    of its node sweeps' sub-phases. A read or write part exists only when its
    phase, role, and pass also have a part of the other direction, as a fio rw
    section has. A benchmark's parts
    follow the lowest `phase_index` of their repeats, so they keep the run's
    order, and parts of one phase keep the summary's order, `all` first. A
    scenario of the run's selected records that has no cell gets a `Benchmark`
    without parts, and every scenario ends its answers with its
    `_failure_lines`, then a line per cell with `defects`, as `defect_text`
    words it, and one per cell of `unsettled_cells`, as `unsettled_text` words
    it. Each point's `jobs` holds one `JobLink` per repeat.
    Raises nothing."""
    parts: dict[str, dict[PhasePart, list[ExplorerCell]]] = {}
    for c in [*run.cells, *_swept(run)]:
        parts.setdefault(c.summary.scenario, {}).setdefault(run_part_key(c), []).append(
            c
        )
    order = [f for f, _ in FAMILIES] + ["Other"]
    benchmarks = []
    for name, found in parts.items():
        moved = Counter(key[:3] for key in found if key.direction != "all")
        groups = sorted(
            (
                (key, cells)
                for key, cells in found.items()
                if key.direction == "all" or moved[key[:3]] > 1
            ),
            key=lambda group: min(r.phase_index for c in group[1] for r in c.repeats),
        )
        named = len({c.summary.target_label for cs in found.values() for c in cs}) > 1
        made = [_part(run, key, cells, named=named) for key, cells in groups]
        by_target: dict[str | None, list[tuple[str, str, str]]] = {}
        for p, (_, cells) in zip(made, groups):
            start = f"{p.label} " if len(made) > 1 else ""
            for (target, clause), (why, bare) in zip(p.answers, p.no_call):
                points = [
                    (pt, c.summary.latency_open_from_ns)
                    for pt, c in zip(p.points, cells)
                    if target in (None, c.summary.target_label)
                ]
                end = _latency_clause(p, points)
                by_target.setdefault(target, []).append(
                    (why, f"{start}{clause}{end}", f"{start}{bare}{end}")
                )
        answers = []
        for target, said in sorted(by_target.items()):
            head = name if target is None else f"{name}: target {target}"
            whys = {why for why, _, _ in said}
            once = whys.pop() if len(said) > 1 and len(whys) == 1 else ""
            text = "; ".join(bare if once else clause for _, clause, bare in said)
            if once:
                text += f"; no phase makes a scaling call because {once}"
            answers.append(f"{head}: {text}")
        benchmarks.append(
            Benchmark(name=name, family=_family(name), parts=made, answers=answers)
        )
    hazards: dict[str, list[str]] = {}
    for h in run.hazards:
        workload = h.cell_label.removesuffix(f" {h.target_label}")
        line = f"{workload} {h.phase} hazards on {h.target_label}: {h.text}"
        hazards.setdefault(h.scenario, []).append(line)
    failed = _failure_lines(run, set(parts))
    kept: dict[str, list[str]] = {}
    for row in defect_cells(x.summary for x in run.cells):
        kept.setdefault(row.scenario, []).append(defect_text(row))
    for row in unsettled_cells(x.summary for x in run.cells):
        kept.setdefault(row.scenario, []).append(unsettled_text(row))
    checks = _check_lines(run)
    posix = _check_answers(run)
    lead = {
        name: agent_answers(
            name,
            run.agent_cost,
            run.agent_scaling,
            run.capacity_surface,
            [c.summary for c in run.cells],
        )
        for name in AGENT_SCENARIOS
    }
    lead["agent.tools"] += [
        text
        for c in run.cells
        for text in (
            class_answer(c.summary),
            harness_answer(c.summary, c.params.get("harness", "none")),
        )
        if text
    ]
    lead["swarm.eventlog"] = [
        f"{row.cell_label.removesuffix(f' {row.target_label}')} on "
        f"{row.target_label}: {record_plane_text(row)}"
        for row in run.record_plane
    ]
    polled = {
        name: [(c.summary, c.params) for cells in found.values() for c in cells]
        for name, found in parts.items()
    }
    cell_lines: dict[str, list[str]] = {}
    for name, pairs in polled.items():
        for cell_row, params in pairs:
            for extra in (race_text(cell_row), mode_text(cell_row, params)):
                if extra is not None:
                    target = cell_row.target_label
                    workload = cell_row.cell_label.removesuffix(f" {target}")
                    line = f"{workload} on {target}: {extra}"
                    lines = cell_lines.setdefault(name, [])
                    if line not in lines:
                        lines.append(line)
    benchmarks = [
        b.model_copy(
            update={
                "answers": [
                    *lead.get(b.name, []),
                    *b.answers,
                    *posix.get(b.name, []),
                    *hazards.get(b.name, []),
                    *pattern_lines(b.name, polled.get(b.name, [])),
                    *messaging_lines(polled.get(b.name, [])),
                    *cell_lines.get(b.name, []),
                    *failed.pop(b.name, []),
                    *kept.get(b.name, []),
                ],
                "checks": checks.get(b.name, []),
            }
        )
        for b in benchmarks
    ]
    benchmarks += [
        Benchmark(
            name=name,
            family=_family(name),
            parts=[],
            answers=[*posix.get(name, []), *lines],
            checks=checks.get(name, []),
        )
        for name, lines in failed.items()
    ]
    return sorted(benchmarks, key=lambda b: (order.index(b.family), b.name))


def _failure_lines(run: ExplorerRun, numbered: set[str]) -> dict[str, list[str]]:
    """Return, by scenario, one answer line per group of the run's selected failed
    or skipped records that share a target, status, error kind, and `masked`
    message, failed groups first, then in the order their first records
    started: `<scenario>: <k> of <n> repeats <status> (<error kind>) at
    <cells>: <message>`, with `target <label>: ` after the scenario when its
    records name two or more targets and `no number, ` before the count when
    the scenario is not among `numbered`, the scenarios with cells. `n`
    counts the selected records of the group's cells, and the message is the
    first record's. Each phase of the group's `failed_phases` with polls,
    tries, timeouts, or faults adds `; <phase>: <n> polls, <n> tries, <n> timed
    out, faults <syscall> <errno> <n>, ...`, each count summed over the group
    and left out at 0, then its rename race counts, as `_phase_clauses` gives
    them."""
    rows = [r.summary for r in run.records if r.summary.selected]
    by_cell: dict[str, int] = Counter(r.cell for r in rows)
    targets = _scenario_targets(run)
    groups: dict[tuple[str, str, str, str, str], list[RunRow]] = {}
    for r in rows:
        if r.status != "ok":
            kind = r.error_kind.value if r.error_kind else "error"
            key = (
                r.scenario,
                r.target_label,
                r.status,
                kind,
                masked(r.error_message or ""),
            )
            groups.setdefault(key, []).append(r)
    phases: dict[str, list[FailedPhaseRow]] = {}
    for f in run.failed_phases:
        phases.setdefault(f.run_id, []).append(f)
    out: dict[str, list[str]] = {}
    for (name, target, status, kind, _), group in sorted(
        groups.items(), key=lambda kv: (kv[0][2] != "failed", kv[1][0].started_at)
    ):
        head = name if len(targets[name]) == 1 else f"{name}: target {target}"
        lead = "" if name in numbered else "no number, "
        n = sum(by_cell[c] for c in dict.fromkeys(r.cell for r in group))
        line = f"{head}: {lead}{len(group)} of {n} repeats {status} ({kind})"
        line += f" at {_cells_text(group)}"
        if message := group[0].error_message:
            line += f": {message}"
        clauses = _phase_clauses([f for r in group for f in phases.get(r.run_id, [])])
        out.setdefault(name, []).append("; ".join([line, *clauses]))
    return out


def _scenario_targets(run: ExplorerRun) -> dict[str, set[str]]:
    """Return the target labels of the run's selected records by scenario."""
    targets: dict[str, set[str]] = {}
    for r in run.records:
        if r.summary.selected:
            targets.setdefault(r.summary.scenario, set()).add(r.summary.target_label)
    return targets


def _cells_text(rows: Sequence[RunRow]) -> str:
    """Return the cells of `rows`, in placement order, each its placement and the
    params of its `cell_label` that not every cell shares, as `2r·2n
    agents_per_rank=4, 8r·2n agents_per_rank=1`, then `with <params>` for the
    params they all share, as `with method=reflink`."""
    cells = sorted({(r.world_size, r.num_nodes, _cell_params(r)) for r in rows})
    words = [[w for w in p.split() if w != "-"] for *_, p in cells]
    shared = [w for w in words[0] if all(w in ws for ws in words)]
    text = ", ".join(
        " ".join([f"{ranks}r·{nodes}n", *(w for w in ws if w not in shared)])
        for (ranks, nodes, _), ws in zip(cells, words)
    )
    return f"{text} with {' '.join(shared)}" if shared else text


def _phase_clauses(rows: Sequence[FailedPhaseRow]) -> list[str]:
    """Return one clause per phase of `rows`, in their order, that holds polls,
    tries, timeouts, faults, or rename race counts: `<phase>: <n> polls, <n>
    tries, <n> timed out, faults <syscall> <errno> <n>, ...`, then the
    `race_text` of a `coord.replace` phase, each summed over the rows of the
    phase and left out at 0."""
    by_phase: dict[str, list[FailedPhaseRow]] = {}
    for f in rows:
        by_phase.setdefault(f.phase, []).append(f)
    out = []
    for phase, found in by_phase.items():
        words = [
            f"{total} {noun}"
            for noun, field in (
                ("polls", "polls"),
                ("tries", "tries"),
                ("timed out", "timeouts"),
            )
            if (total := sum(getattr(f, field) or 0 for f in found))
        ]
        faults: Counter[str] = Counter()
        for f in found:
            faults.update(f.faults or {})
        if faults:
            words.append("faults " + ", ".join(f"{k} {n}" for k, n in faults.items()))
        races = ("replace_lookups", "replace_missing", "replace_estale")
        summed = {k: sum(getattr(f, k) or 0 for f in found) for k in races}
        if (text := race_text(found[0].model_copy(update=summed))) is not None:
            words.append(text)
        if words:
            out.append(f"{phase}: {', '.join(words)}")
    return out


def _swept(run: ExplorerRun) -> list[ExplorerCell]:
    """Return one cell per sub-phase of the run's node sweeps, which the summary's
    `cells` leave out, aggregating its repeats as `cells` aggregates a cell's.
    A node sweep never runs in a neighbor job, so its params are the record's
    `run_params`, which add the defaults that `Params.added_at_defaults` lists for
    its version."""
    groups: dict[tuple[object, ...], list[ExplorerRepeat]] = {}
    for rep in run.sweeps:
        key = (group_key(rep.summary), tuple(rep.summary.sweep_nodes or ()))
        groups.setdefault(key, []).append(rep)
    params = {r.summary.run_id: run_params(r.summary) for r in run.records}
    return [
        ExplorerCell(
            summary=_cells(
                [r.summary.model_copy(update={"sweep_nodes": None}) for r in reps]
            )[0],
            params=params[reps[0].summary.run_id],
            repeats=reps,
        )
        for reps in groups.values()
    ]


def _family(scenario: str) -> str:
    return next((f for f, pre in FAMILIES if scenario.startswith(pre)), "Other")


def _lead(run: ExplorerRun, benchmarks: Sequence[Benchmark]) -> str | None:
    """Return the benchmark the run page opens on: of the benchmarks whose
    `HEADLINE` row ranks them, so not a control such as a `selftest.sleep`
    canary, the one with the most selected records, the first in selector order
    on a tie, else the first benchmark with a part, else the first. None
    without benchmarks."""
    counts = Counter(r.summary.scenario for r in run.records if r.summary.selected)
    ranked = [b for b in benchmarks if b.name in HEADLINE and HEADLINE[b.name].ranked]
    if ranked:
        return max(ranked, key=lambda b: (counts[b.name], -benchmarks.index(b))).name
    first = next(
        (b for b in benchmarks if b.parts), benchmarks[0] if benchmarks else None
    )
    return None if first is None else first.name


_STATE_WORDS: dict[CheckState, str] = {
    "broken": "broken",
    "inconclusive": "inconclusive",
    "info": "not promised",
    "held": "held",
    "unchecked": "not checked",
}
"""How the run page's POSIX checks table words each `check_verdict` state."""


def _cell_params(row: SemanticsRow | RunRow) -> str:
    """Return the params of `row`'s `cell_label`, without its scenario, its
    `ranks=` and `nodes=` words, which its placement names, and its target
    label, `-` without any."""
    label = row.cell_label.removeprefix(f"{row.scenario} ")
    label = label.removesuffix(f" {row.target_label}")
    words = [w for w in label.split() if not w.startswith(("ranks=", "nodes="))]
    return " ".join(words) or "-"


def _check_lines(run: ExplorerRun) -> dict[str, list[CheckLine]]:
    """Return, by scenario, the `CheckLine` of each property, target, placement,
    and cell of the run's `semantics` rows, in catalog property order, then by
    target, placement, and cell."""
    status = {r.summary.run_id: r.summary for r in run.records}
    named = names_targets(run)
    groups: dict[tuple[str, str, str, str, str], list[SemanticsRow]] = {}
    for row in run.semantics:
        place = f"{row.world_size}r·{row.num_nodes}n"
        key = (row.scenario, row.property, row.target_label, place, row.cell)
        groups.setdefault(key, []).append(row)
    out: dict[str, list[CheckLine]] = {}
    for (name, prop, target, place, _), rows in groups.items():
        v = check_verdict(rows)
        outcome = _STATE_WORDS[v.state]
        if v.state == "held" and one_host((r.hosts, r.checked) for r in rows):
            outcome = "held on one host"
        words = Counter(
            "superseded" if not status[r.run_id].selected else status[r.run_id].status
            for r in {r.run_id: r for r in rows}.values()
        )
        out.setdefault(name, []).append(
            CheckLine(
                property=prop,
                target=target if named else None,
                place=place,
                cell=_cell_params(rows[0]),
                promised=v.promised,
                state=v.state,
                glyph=CHECK_GLYPHS[v.state],
                outcome=outcome,
                checked=v.checked,
                violations=v.violations,
                timed_out=v.timed_out,
                misses=v.counts() if v.calls else "-",
                records=", ".join(f"{n} {w}" for w, n in sorted(words.items())),
                example=next((r.example for r in rows if r.example), None),
            )
        )
    for name, lines in out.items():
        props = CATALOG[name].checks if name in CATALOG else ()
        lines.sort(
            key=lambda c: (
                props.index(c.property) if c.property in props else len(props),
                c.property,
                c.target or "",
                _place_order(c.place),
                c.cell,
            )
        )
    return out


def _place_order(place: str) -> tuple[int, int]:
    ranks, _, nodes = place.partition("r·")
    return int(ranks), int(nodes.removesuffix("n"))


_ANSWER_WORDS: dict[CheckState, str] = {
    "broken": "promise broken",
    "inconclusive": "promise inconclusive",
    "info": "violated, not promised",
}
"""The words that open a POSIX answer line of a check state that a reader must
see, as the graphs page's verdict band words them."""


def _check_answers(run: ExplorerRun) -> dict[str, list[str]]:
    """Return, by scenario, one answer line per property, target, and placement
    whose `semantics` rows of every record of the run `check_verdict` judges
    broken, inconclusive, or violated but not promised: `<scenario>: <words>:
    <property> at <placement>, <counts>`, with `target <label>: ` after the
    scenario when its selected records name two or more targets, as
    `_failure_lines` words it, the counts as `CheckVerdict.counts` gives them,
    then `, <n> timed out` when some timed out, and `, in <n> failed runs` when
    failed records hold some of the violations or timeouts."""
    failed = {r.summary.run_id for r in run.records if r.summary.status == "failed"}
    targets = _scenario_targets(run)
    groups: dict[tuple[str, str, str, str], list[SemanticsRow]] = {}
    for row in run.semantics:
        place = f"{row.world_size}r·{row.num_nodes}n"
        key = (row.scenario, row.property, row.target_label, place)
        groups.setdefault(key, []).append(row)
    out: dict[str, list[str]] = {}
    for (name, prop, target, place), rows in sorted(
        groups.items(), key=lambda kv: (*kv[0][:3], _place_order(kv[0][3]))
    ):
        v = check_verdict(rows)
        if v.state not in _ANSWER_WORDS:
            continue
        head = name if len(targets.get(name, ())) < 2 else f"{name}: target {target}"
        words = [f"{head}: {_ANSWER_WORDS[v.state]}: {prop} at {place}, {v.counts()}"]
        if v.timed_out:
            words.append(f"{v.timed_out:,} timed out")
        events = {r.run_id for r in rows if r.violations or r.timed_out} & failed
        if events:
            words.append(
                f"in {len(events)} failed run{'' if len(events) == 1 else 's'}"
            )
        out.setdefault(name, []).append(", ".join(words))
    return out


def _strip(run: ExplorerRun) -> list[tuple[HealthState, str]]:
    h = run.health
    lines = _health(h)
    items: list[tuple[HealthState, str]] = [
        ("fail", line) for line in broken_promises(run)
    ]
    items += [
        (
            "fail" if f.severity == "critical" else "warn",
            f"{f.title}{'. First' if f.count > 1 else ''}: {f.detail}",
        )
        for f in run.findings
        if f.kind in _CRITERIA
    ]
    items.append(
        (
            "warn"
            if h.failed
            or h.skipped
            or h.without_final_findings
            or h.with_kept_defect
            or h.wrong_work
            else "ok",
            lines[0],
        )
    )
    if h.phases:
        items.append(("warn" if h.degraded else "ok", lines[1]))
    unknown = h.records - h.client_busy - h.client_idle
    items.append(
        (
            "warn" if h.client_busy else "info" if unknown or not h.records else "ok",
            lines[-1],
        )
    )
    drift: list[tuple[HealthState, str]] = [
        ("warn" if f.severity == "warning" else "info", f"{_DRIFT[f.kind]}{scope}")
        for f in run.findings
        if f.kind in _DRIFT
        for scope in f.scopes
    ]
    tails: list[tuple[HealthState, str]] = [
        (
            "warn" if f.severity == "warning" else "info",
            f"{f.title}. Largest ratio: {f.detail}",
        )
        for f in run.findings
        if f.kind in _TAILS
    ]
    older = [
        f"{name} v{v} (current v{now}) in {n} record{'' if n == 1 else 's'}"
        for name, v, now, n in older_versions(run)
    ]
    versions: list[tuple[HealthState, str]] = (
        [
            (
                "warn",
                "Recorded by older scenario versions than this PRISM: "
                + ", ".join(older),
            )
        ]
        if older
        else []
    )
    return items + versions + (drift or [("ok", "No host drift found")]) + tails


def _latency_clause(part: Part, points: list[tuple[Point, int | None]]) -> str:
    """Return the end of `part`'s clause in an answer line, from `points`, its
    points on the line's target with their cells' `latency_open_from_ns`. A point
    qualifies when it is solid, 3 or more repeats hold each of its p50 and p99,
    as `metric_repeats` counts them, and its p50 median is above 0 and below its
    edge when it has one. Of those, the one whose p99 median is the largest
    multiple of its p50 median, the first on a tie, gives `, <latency> p99 <p99>
    against p50 <p50> (<ratio>x) at <where>`. When no point qualifies, the median
    of repeat max stands in for the p99 by the same rule, as `, <latency> max
    <max> against p50 <p50> (<ratio>x)`, so a part of a few ops per repeat still
    gives its slowest op. A part whose `synchronized` is true skips the p99 and
    gives the max by the same rule, since its percentiles sort its events.
    `<latency>` is `part.latency` with a lowercase first letter. `<where>` gives
    the label and value of each dim of `part` whose value differs between
    `points`, and ` at <where>` is left out when none differs.
    A p99 median at or above its edge and its ratio each read as `at least`.
    Return "" when no point qualifies for either."""
    for tail in ("max",) if part.synchronized else ("p99", "max"):
        qualified = [
            (pt, edge)
            for pt, edge in points
            if pt.solid
            and all(pt.metric_repeats.get(m, 0) >= SOLID_REPEATS for m in ("p50", tail))
            and pt.numbers["p50"].median > 0
            and (edge is None or pt.numbers["p50"].median < edge)
        ]
        if qualified:
            break
    else:
        return ""
    top, edge = max(
        qualified, key=lambda p: p[0].numbers[tail].median / p[0].numbers["p50"].median
    )
    p50, high = top.numbers["p50"].median, top.numbers[tail].median
    latency = part.latency[0].lower() + part.latency[1:]
    edge = edge if tail == "p99" else None
    bound = "at least " if edge is not None and high >= edge else ""
    text = (
        f", {latency} {tail} {latency_text(high, edge)} against p50 {dur(p50)} "
        f"({bound}{high / p50:.2f}x)"
    )
    where = ", ".join(
        f"{d.label} {top.at[d.key]}"
        for d in part.dims
        if len({pt.at[d.key] for pt, _ in points}) > 1
    )
    return f"{text} at {where}" if where else text


class _Entry(NamedTuple):
    """One point of a part: its cell, its coordinates, its `Point`, the
    `workload` of its records, and whether a `failed` record of the run has
    its cell, for the builders of the part's sweeps and answers."""

    cell: ExplorerCell
    at: dict[str, Any]
    point: Point
    works: list[WorkloadInfo]
    failed: bool


class _PartData(NamedTuple):
    """What `_part` derives from a list of cells: the `OpMeaning` of their
    records and its op rate unit, each cell's coordinates, the `Dim`s whose
    values differ between them and those shared by all, the metrics, the latency
    title, the metric of each cell `rate_metric`, the `headline`, whether the
    p50 leads, the points, their entries, the sweeps, and the sweep an answer
    reads, the one with more `_scaled` rows, `ranks` on a tie."""

    meaning: OpMeaning
    unit: str
    coords: list[dict[str, Any]]
    dims: list[Dim]
    shared: list[Dim]
    metrics: list[_Metric]
    latency: str
    rates: dict[str, _Metric]
    lead: str | None
    p50: bool
    points: list[Point]
    sweeps: list[Sweep]
    read: Sweep | None
    entries: list[_Entry]


def _part(
    run: ExplorerRun,
    key: PhasePart,
    cells: list[ExplorerCell],
    *,
    named: bool,
) -> Part:
    """Return the `Part` of `cells`, whose `answers` label each clause with its
    target when `named` or when the cells span two or more targets. A part of
    two or more targets answers for each from the `_part_data` of that target's
    cells alone, so each has its own dims, unit, and sweep."""
    first = cells[0].summary
    data = _part_data(run, cells)
    labels = sorted({c.summary.target_label for c in cells})
    answers: list[tuple[str | None, str]] = []
    no_call: list[tuple[str, str]] = []
    if data.lead is not None:
        alone = (
            [(labels[0] if named else None, data)]
            if len(labels) == 1
            else [
                (t, _part_data(run, [c for c in cells if c.summary.target_label == t]))
                for t in labels
            ]
        )
        for label, one in alone:
            clause, why = _target_answer(one)
            answers.append((label, clause))
            no_call.append(why)
    head = HEADLINE.get(first.scenario)
    return Part(
        id=key.id,
        label=key.label,
        whole=None if key.direction == "all" else key._replace(direction="all").id,
        meaning=_meaning(data.meaning, first.role),
        why=head.why_for(first.phase) if head is not None else "",
        synchronized=data.meaning.synchronized is True,
        latency=data.latency,
        metrics=[
            Metric(id=m.id, label=_label(m, data.latency, data.unit), rate=m.rate)
            for m in data.metrics
        ],
        default="p50" if data.p50 else data.rates[first.rate_metric].id,
        dims=data.dims,
        shared=data.shared,
        points=data.points,
        focus=_focus(first.scenario, data.coords, data.dims),
        sweeps=data.sweeps,
        x="" if data.read is None else data.read.x,
        answers=answers,
        no_call=no_call,
        agents=_agent_sweeps(run, cells, data.unit),
        delays=_delays(cells),
    )


def _target_answer(data: _PartData) -> tuple[str, tuple[str, str]]:
    """Return the `_answer` clause of the cells of one target and its `no_call`
    pair, the reason said once and the clause without it. The p50 leads when
    `data.p50`, named after the part's latency title."""
    p50 = next(m for m in _METRICS if m.id == "p50")
    led = {k: p50 for k in data.rates} if data.p50 else data.rates
    name = f"{data.latency[0].lower()}{data.latency[1:]} p50" if data.p50 else ""
    clause, bare, why = _answer(
        data.read, data.entries, data.dims, led, data.unit, name
    )
    return clause, (why, bare)


def _part_data(run: ExplorerRun, cells: list[ExplorerCell]) -> _PartData:
    """Return the `_PartData` of `cells`, cells of one part of `run`."""
    first = cells[0].summary
    by_run = {r.summary.run_id: r for r in run.records}
    records = [[by_run[rep.summary.run_id].summary for rep in c.repeats] for c in cells]
    recorded = [
        [row.workload if row.scenario == first.scenario else None for row in rows]
        for rows in records
    ]
    works = [[w for w in ws if w is not None] for ws in recorded]
    meaning = op_meaning(
        (c.summary.phase, w) for c, ws in zip(cells, recorded) for w in ws
    )
    synchronized = meaning.synchronized is True
    unit = op_unit(first.scenario, first.phase, meaning)
    jobs: dict[str, list[ExplorerCell]] = {}
    for c in run.cells:
        jobs.setdefault(c.summary.cell, []).append(c)
    coords = []
    for c in cells:
        at = _coords(c.summary, c.params, c.summary.num_nodes)
        at |= _kind(c.summary, c.params)[1]
        record = by_run[c.repeats[0].summary.run_id].summary
        if c.summary.role is None:
            at["scenario_version"] = record.scenario_version
        else:
            del at["ranks_per_node"]
            at |= _beside(c.summary.role, jobs[c.summary.cell], record)
        if swept := c.repeats[0].summary.sweep_nodes:
            at["sweep_nodes"] = swept
        at["target"] = c.summary.target_label
        coords.append(at)
    if len({json.dumps(at, sort_keys=True) for at in coords}) < len(coords):
        for c, at in zip(cells, coords):
            at["cell"] = c.summary.cell
    dims = []
    shared = []
    for k in sorted({k for at in coords for k in at}, key=_order):
        raw = {json.dumps(at.get(k), sort_keys=True): at.get(k) for at in coords}
        values = sorted(raw.values(), key=_sort_key)
        side, _, name = k.rpartition(".")
        label = " ".join(w for w in (side, _LABELS.get(name, name)) if w)
        texts = [_text(k, v) for v in values]
        if ROLES.get(k) == "categorical":
            texts = catalog_order(texts, _panels(first.scenario, k))
        dim = Dim(
            key=k,
            label=label,
            values=texts,
            numeric=_numeric(k, values),
            ticks=_ticks(k, coords) if first.role is None else {},
        )
        if len(raw) > 1:
            dims.append(dim)
        else:
            shared.append(dim)
    metrics = [m for m in _METRICS if any(_offered(m, c) for c in cells)]
    paced = all(rep.scans is not None for c in cells for rep in c.repeats)
    if paced:
        metrics += _SCAN_METRICS
        latency = "Time from scan start"
    elif synchronized:
        latency = "Per-rank completion time"
    elif all(rep.latency.method == "fio_histogram" for c in cells for rep in c.repeats):
        latency = "Completion latency (fio clat)"
    else:
        latency = "Op latency"
    offered = {m.id: m for m in metrics}
    rates: dict[str, _Metric] = {
        c.summary.rate_metric: offered.get(
            "throughput" if c.summary.rate_metric == "throughput_bps" else "ops",
            metrics[0],
        )
        for c in cells
    }
    lead = headline(first.scenario, first.phase, first.rate_metric)
    p50 = lead == "latency_p50_ns" and all(c.summary.latency_p50_ns for c in cells)
    points = [_point(run, c, at, dims, metrics, unit) for c, at in zip(cells, coords)]
    builds = [
        list(dict.fromkeys(row.source_digest or row.tool_version for row in rows))
        for rows in records
    ]
    if len({build for each in builds for build in each}) > 1:
        points = [
            pt.model_copy(update={"builds": each}) for pt, each in zip(points, builds)
        ]
    failed = {r.summary.cell for r in run.records if r.summary.status == "failed"}
    entries = [
        _Entry(c, at, pt, ws, c.summary.cell in failed)
        for c, at, pt, ws in zip(cells, coords, points, works)
    ]
    lost = [] if first.role is not None else _lost(run, first.scenario)
    sweeps = [
        _sweep(x, entries, rates, unit, lost)
        for x in ("ranks", "nodes")
        if lead is not None and x in {d.key for d in dims}
    ]
    read = max(
        sweeps, key=lambda s: sum(len(ln.rows) for ln in _scaled(s)), default=None
    )
    return _PartData(
        meaning=meaning,
        unit=unit,
        coords=coords,
        dims=dims,
        shared=shared,
        metrics=metrics,
        latency=latency,
        rates=rates,
        lead=lead,
        p50=p50,
        points=points,
        sweeps=sweeps,
        read=read,
        entries=entries,
    )


def _agent_sweeps(
    run: ExplorerRun, cells: list[ExplorerCell], unit: str
) -> list[AgentSweep]:
    """Return the `capacity_sweeps` of `run` among `cells` that judge their
    phase, since a cell id names the cells of every phase of its records, each
    level's steps/s in `unit`, each header over the checks of the run's
    selected records. Only an `agent.session` part has them, since the panel
    reads a level in steps."""
    if cells[0].summary.scenario != "agent.session":
        return []
    phase = cells[0].summary.phase
    selected = {r.summary.run_id for r in run.records if r.summary.selected}
    by_cell: dict[str | None, CellRow] = {c.summary.cell: c.summary for c in run.cells}
    here = {c.summary.cell for c in cells}
    costs = cell_costs(run.agent_cost)
    return [
        AgentSweep(
            head=capacity_line(row, a, run.semantics, selected),
            levels=[
                _agent_level(
                    row,
                    a,
                    s,
                    lvl,
                    by_cell.get(s.cell),
                    None if s.cell is None else costs.get((s.cell, row.phase)),
                    unit,
                )
                for s, lvl in zip(row.levels, a.levels, strict=True)
            ],
        )
        for row, a in capacity_sweeps(run.capacity_surface, run.agent_scaling, here)
        if row.phase == phase
    ]


def _agent_level(
    row: CapacitySurfaceRow,
    a: AgentScalingRow,
    s: SurfaceLevel,
    lvl: ScalingLevel,
    cell: CellRow | None,
    cost: AgentCostRow | None,
    unit: str,
) -> AgentLevel:
    """Return the agents scaling table row of level `s` of the sweep `row`,
    judged in `a` as `lvl`, whose ranks and nodes are those of its `cell`,
    None for a level with no `ok` record, whose cost is that of `cost`, the
    `agent_cost` row of its cell that `cell_costs` gives, or None, and whose
    steps/s are in `unit`."""

    def ratio(v: Aggregate | None) -> str:
        return "-" if v is None else f"{v.median:.3g}"

    rate = s.ops_per_s_per_node
    why = [] if cell is None else [*cell.defects]
    why += [w] if (w := level_why(lvl)) is not None else []
    place = (
        ["-", "-", "-"]
        if cell is None
        else [
            str(cell.world_size),
            str(cell.num_nodes),
            _num(cell.world_size / cell.num_nodes),
        ]
    )
    return AgentLevel(
        level=s.level,
        tick=capacity_tick(s.level),
        cells=[
            str(s.level),
            *place,
            "-" if rate is None else op_rate(rate.median, unit),
            ratio(lvl.efficiency),
            dur(None if s.p50_ns is None else s.p50_ns.median),
            dur(None if s.p99_ns is None else s.p99_ns.median),
            ratio(lvl.p99_ratio),
            lvl.slowest_note or ratio(lvl.slowest_ratio),
            s.verdict,
            ", ".join(f"{t} {k}" for t, k in s.failed_tests.items()) or "-",
            "-"
            if cost is None or cost.cost_p50_ns is None
            else signed_duration(cost.cost_p50_ns) + pair_words(cost),
            ", ".join(why) or "-",
        ],
        numbers={
            m: v
            for m in CAPACITY_METRICS
            if (v := capacity_value(m, s, lvl)) is not None
        },
        hollow=not solid_level(lvl),
        ring=capacity_ring(row, a, s.level),
    )


def _delays(cells: list[ExplorerCell]) -> list[DelayRow]:
    """Return a `DelayRow` per cell of `cells` whose readers polled, as only
    they do in phase `visibility`, and whose poll docs give each poll's delay,
    as only those of the `READ_PATTERNS` benchmarks do, leaving out a control
    cell, whose timeouts are no storage result, as the delay ladder does. Rows
    go by target, rank layout, and the other params, each in the summary's
    cell order, which sorts them by the value of the read pattern's param."""
    polled = [
        c
        for c in cells
        if c.summary.polls
        and c.summary.delay_cdf is not None
        and not control_cell(c.params)
    ]
    if not polled:
        return []
    scenario = polled[0].summary.scenario
    param, words = READ_PATTERNS[scenario]
    # A record that predates the read pattern's param read as its default.
    default = load_scenario(scenario).Params.model_fields[param].default
    differ = [
        k
        for k in sorted({k for c in polled for k in c.params} - {param})
        if len({param_text(c.params.get(k)) for c in polled}) > 1
    ]

    def key(c: ExplorerCell) -> tuple[Any, ...]:
        r = c.summary
        rest = [param_text(c.params.get(k)) for k in differ]
        return (r.target_label, r.world_size, r.num_nodes, rest)

    rows = []
    for c in sorted(polled, key=key):
        r = c.summary
        # Docs that give each poll's delay give the polls and timeouts too.
        assert r.polls is not None and r.timeouts is not None
        assert r.delay_cdf is not None
        values: dict[str, tuple[str, str]] = {}
        numbers: dict[str, Aggregate] = {}
        for stat in DELAY_STATS:
            agg = getattr(r, f"delay_repeat_{stat}_ns")
            if agg is None or stat in (r.delay_repeat_censored or []):
                values[stat] = ("-", delay_gap(r.scenario, r, c.params, stat))
                continue
            spread = "" if agg.min == agg.max else f"{dur(agg.min)} to {dur(agg.max)}"
            values[stat] = (dur(agg.median), spread)
            numbers[stat] = agg
        where = [r.target_label, f"{r.world_size}r·{r.num_nodes}n"]
        where += [f"{k} {param_text(c.params.get(k))}" for k in differ]
        rows.append(
            DelayRow(
                pattern=words[c.params.get(param, default)],
                where=" · ".join(where),
                values=values,
                numbers=numbers,
                stale=f"{r.first_try_stale:,} of {r.polls:,}",
                timed_out=r.timeouts,
                seen=[(top, n / r.polls) for top, n in r.delay_cdf],
            )
        )
    return rows


def _focus(scenario: str, coords: Sequence[dict[str, Any]], dims: Sequence[Dim]) -> int:
    """Return the index of the point of `coords` that the page opens on: of the
    points whose coordinates in `dims` hold the values that the scenario's
    `HEADLINE` row holds, or of every point when none does, the first with the
    most ranks, then the most nodes. `HEADLINE` writes None as `NOT_SET`, as
    every page does."""
    held = HEADLINE[scenario].held if scenario in HEADLINE else {}
    keys = [d.key for d in dims if d.key in held]

    def holds(at: dict[str, Any]) -> bool:
        return all(_text(k, at.get(k)) == held[k] for k in keys)

    found = [i for i, at in enumerate(coords) if holds(at)] or range(len(coords))
    return max(found, key=lambda i: (coords[i]["ranks"], coords[i]["nodes"]))


def _point(
    run: ExplorerRun,
    c: ExplorerCell,
    at: dict[str, Any],
    dims: list[Dim],
    metrics: list[_Metric],
    unit: str,
) -> Point:
    by_run = {r.summary.run_id: r for r in run.records}
    caveats = list(c.summary.caveats)
    if any(
        by_run[rep.summary.run_id].summary.client_idle is False for rep in c.repeats
    ):
        caveats.append("busy client")
    if (gap := scaling_gap(c.summary)) is not None:
        caveats.append(gap)
    cell = [r.summary for r in run.records if r.summary.cell == c.summary.cell]
    if (lost := failed_repeats(cell, c.summary.repeats)) is not None:
        caveats.append(lost)
    if attempts := attempt_words(run.attempts, attempt_keys(run.attempts, cell)):
        caveats.append(attempts)
    summaries = [x.summary for x in run.cells]
    hollow = ", ".join(hollow_reasons(run.agent_scaling, c.summary, summaries))
    numbers = {m.id: _aggregated(m, c) for m in metrics}
    have = {m.id: sum(v is not None for v in _values(m, c)) for m in metrics}
    hists = [rep.latency.histogram for rep in c.repeats]
    cdf = None
    if all(h is not None for h in hists):
        pooled = pool_histograms(h.counts for h in hists if h is not None)
        seen = 0
        cdf = []
        for bucket, n in pooled.items():
            seen += n
            cdf.append((bucket_bounds(bucket)[1], seen))
    jobs = []
    for rep in c.repeats:
        row = by_run[rep.summary.run_id].summary
        jobs.append(
            JobLink(
                run_id=row.run_id,
                phase_index=rep.phase_index,
                href=job_link(row.run_id, row.scenario, rep.phase_index),
            )
        )
    return Point(
        at={d.key: _text(d.key, at.get(d.key)) for d in dims},
        placement={d.key: _placement(d.key, at)[1] for d in dims if d.ticks},
        values={m.id: _value(m, numbers[m.id], have[m.id], c, unit) for m in metrics},
        numbers={k: v for k, v in numbers.items() if v is not None},
        metric_repeats={k: n for k, n in have.items() if numbers[k] is not None},
        repeats=c.summary.repeats,
        caveats=", ".join(caveats),
        hollow=hollow,
        solid=not hollow,
        cdf=cdf,
        open_floor_ns=open_floor(c.summary.latency_open_from_ns),
        cell=c,
        jobs=jobs,
        version=_version_text(
            c.summary.scenario,
            (by_run[rep.summary.run_id].summary.scenario_version for rep in c.repeats),
        ),
    )


def _version_text(scenario: str, versions: Iterable[int | None]) -> str:
    """Return `<scenario> v<recorded>, current v<installed>` for a cell whose
    records' `scenario_version`, the oldest of `versions`, is below the
    installed scenario's, else ""."""
    known = [v for v in versions if v is not None]
    if not known or scenario not in REGISTRY:
        return ""
    v, now = min(known), load_scenario(scenario).version
    return f"{scenario} v{v}, current v{now}" if v < now else ""


def _sweep(
    x: str,
    entries: list[_Entry],
    rates: dict[str, _Metric],
    unit: str,
    lost: Sequence[tuple[dict[str, Any], str]] = (),
) -> Sweep:
    """Return the scaling tables of a part over scale axis `x`: one line per set of
    points that share every coordinate but `x` and the other scale coordinates,
    which move with `x`. When that puts two points of one x on a line, a line
    along `ranks` holds `nodes` and a line along `nodes` holds `ranks_per_node`,
    as the graphs page's Pack and Spread panels do. When a line still has two
    points at one x, as for a neighbor role, which has no `ranks_per_node`, a
    line holds every coordinate but `x`. A line's rate is the `rates` entry of
    its first point's cell `rate_metric`. Each level of `lost`, the coordinates
    and reason of a level with no measured record, joins every line whose first
    point it matches on each coordinate but `x` and the dropped ones, at an x
    value the line has no point at, as a `LostLevel`."""

    def group(drop: set[str]) -> dict[str, list[int]]:
        lines: dict[str, list[int]] = {}
        for i, e in enumerate(entries):
            key = {k: v for k, v in e.at.items() if k != x and k not in drop}
            lines.setdefault(json.dumps(key, sort_keys=True), []).append(i)
        return lines

    scale = set(_SCALE) - {x}
    held = {"ranks": "nodes", "nodes": "ranks_per_node"}[x]
    for drop in (scale, scale - {held}, set()):
        lines = group(drop)
        if all(len({entries[i].at[x] for i in ln}) == len(ln) for ln in lines.values()):
            break
    ordered = [sorted(line, key=lambda i: entries[i].at[x]) for line in lines.values()]
    return Sweep(
        x=x,
        drop=sorted(drop),
        lines=[
            _scale_line(
                x,
                ln,
                entries,
                rates[entries[ln[0]].cell.summary.rate_metric],
                unit,
                _line_lost(x, drop, [entries[i].at for i in ln], lost),
            )
            for ln in ordered
        ],
    )


def _lost(run: ExplorerRun, scenario: str) -> list[tuple[dict[str, Any], str]]:
    """Return the coordinates, as `record_coords` gives them with the target, and
    the reason of each level of `scenario` in `run` whose selected records all
    failed or were skipped, so that no cell has its `cell` id: `failed (<kinds>)`,
    `was skipped (<kinds>)`, or `failed or was skipped (<kinds>)`, followed by
    the level's `attempt_words` when it has any."""
    levels: dict[str, list[RunRow]] = {}
    for row in lost_rows(run):
        if row.scenario == scenario:
            levels.setdefault(row.cell, []).append(row)
    out = []
    for rows in levels.values():
        first = rows[0]
        at = record_coords(first)
        at["target"] = first.target_label
        verbs = {"failed" if r.status == "failed" else "was skipped" for r in rows}
        kinds = sorted({r.error_kind.value if r.error_kind else "error" for r in rows})
        why = f"{' or '.join(sorted(verbs))} ({', '.join(kinds)})"
        if attempts := attempt_words(run.attempts, attempt_keys(run.attempts, rows)):
            why += f", {attempts}"
        out.append((at, why))
    return out


def _line_lost(
    x: str,
    drop: set[str],
    line: list[dict[str, Any]],
    lost: Sequence[tuple[dict[str, Any], str]],
) -> list[LostLevel]:
    """Return, in x order, the levels of `lost` that join the line whose points
    have the coordinates `line`: those that match its first point on every
    coordinate but `x` and `drop`, a list of values matching any of them, at an x
    value none of its points has."""
    held = {k: v for k, v in line[0].items() if k != x and k not in drop}
    have = {at[x] for at in line}
    found = {
        at[x]: reason
        for at, reason in lost
        if at[x] not in have
        and all(
            at.get(k) == v or (isinstance(at.get(k), list) and v in at[k])
            for k, v in held.items()
        )
    }
    return [LostLevel(x=v, reason=found[v]) for v in sorted(found)]


def _scale_line(
    x: str,
    line: list[int],
    entries: list[_Entry],
    rate: _Metric,
    unit: str,
    lost: list[LostLevel],
) -> ScaleLine:
    """Return the scaling table of one line, the points of `entries` that `line`
    indexes, in x order. Efficiency is the rate's gain over the first point
    divided by the gain in `x`, so 100% is a rate that grows as fast as the ranks
    or nodes. On a `ranks` line whose every point has a `_working` count, it
    divides by the gain in working ranks instead, a point with no working rank
    reads `-`, and a point with fewer working ranks than ranks gives the count in
    its x, as `4 (3 with ops)`. Each `lost` level gets a row with no number and
    its reason in the rate column. The peak and the knee use only the `solid`
    points below the line's `first_gap`, its first hollow point or `lost`
    level, since a step across a level that measured nothing solid is no step.
    The knee is the first such point whose next one's whole min to max lies
    below its own min, so a fall within the spread of either point is no knee.
    The peak, and a knee that finds no such fall, each name the gap, the peak
    before its rate. A line that starts at its gap has neither. `past` describes
    the hollow points at or past the gap. A line keeps `_shift`'s reason, or the
    gated scope that its cells share, as `no_call`. Its peak gives
    the reason, its knee and `past` are empty, and every row reads
    `no: <reason>` with `-` for efficiency and gain. An efficiency with a value
    is worded by `percent_text`. A row's gain is the rate gained from the
    previous row per added rank or node, as a share of the previous row's rate
    per rank or node, also worded by `percent_text`. At 100% each added rank or
    node adds as much as the earlier ones did. Where efficiency divides by
    working ranks, the gain counts working ranks too. A step to or from a point
    whose only hollow reason is `FEW_REPEATS` names the fewer count of repeats
    after the gain, as `50%, 1 repeat`. The first row, a `lost` level's row and
    the row after it, a step from a rate of 0 or from 0 working ranks, a step
    whose working ranks do not grow, and a step to or from a point that is
    hollow for any other reason read `-`."""
    fmt = partial(metric_text, rate.rate, unit=unit)
    line_entries = [entries[i] for i in line]
    working = [_working(e) for e in line_entries]
    counted = x == "ranks" and None not in working
    aggs: list[Aggregate | None] = [
        getattr(e.cell.summary, rate.field) for e in line_entries
    ]
    p99s = [e.point.numbers.get("p99") for e in line_entries]
    first, first_p99 = aggs[0], p99s[0]
    first_edge = line_entries[0].cell.summary.latency_open_from_ns
    if (
        first_p99 is not None
        and first_edge is not None
        and first_p99.median >= first_edge
    ):
        first_p99 = None
    x0, w0 = line_entries[0].at[x], working[0]
    gap = first_gap(
        ((e.at[x], e.point.solid) for e, agg in zip(line_entries, aggs) if agg),
        lost,
    )
    no_call = _shift(x, (e.at for e in line_entries))
    scope = shared_scope(e.cell.summary for e in line_entries)
    rate_only = not no_call and gated_scope(scope)
    if rate_only:
        no_call = f"the {scope}"
    excluded = f"no: {no_call}" if no_call else ""
    rows = []
    previous: tuple[_Entry, Aggregate | None, int | None] | None = None
    for e, w, agg, p99 in zip(line_entries, working, aggs, p99s):
        current = (e, agg, w if counted else e.at[x])
        eff = "-"
        x_text = _text(x, e.at[x])
        if agg is not None and first is not None and first.median > 0 and not no_call:
            if not counted:
                eff = efficiency_text(first.median, agg.median, x0, e.at[x])
            elif w and w0:
                eff = efficiency_text(first.median, agg.median, w0, w)
        if counted and w is not None and w < e.at[x]:
            x_text += f" ({w} with ops)"
        p99_text = "-"
        if p99 is not None:
            edge = e.cell.summary.latency_open_from_ns
            p99_text = latency_text(p99.median, edge)
            if (
                first_p99 is not None
                and first_p99.median > 0
                and (edge is None or p99.median < edge)
            ):
                p99_text += f" ({p99.median / first_p99.median:.2f}x)"
            pt = e.point
            if thin := _from_repeats(pt.metric_repeats["p99"], pt.repeats):
                p99_text += f", {thin}"
        counts = "yes"
        if excluded:
            counts = excluded
        elif not e.point.solid:
            counts = f"no: {e.point.hollow}"
        elif gap is not None and e.at[x] > gap.x:
            counts = f"no: past {gap.past(x)}"
        swept = e.at.get("sweep_nodes")
        nodes = len(swept) if swept else e.cell.summary.num_nodes
        rows.append(
            ScaleRow(
                x=x_text,
                rate="-" if agg is None else fmt(agg.median),
                per_node=(
                    "-"
                    if agg is None or e.cell.summary.role is not None
                    else fmt(agg.median / nodes)
                ),
                efficiency=eff,
                gain="-" if no_call else _step_gain(x, previous, current, lost),
                p99=p99_text,
                solid=e.point.solid,
                counts=counts,
            )
        )
        previous = current
    xs = [e.at[x] for e in line_entries]
    for level in lost:
        at = bisect_right(xs, level.x)
        xs.insert(at, level.x)
        rows.insert(
            at,
            ScaleRow(
                x=_text(x, level.x),
                rate=f"none: every record {level.reason}",
                per_node="-",
                efficiency="-",
                gain="-",
                p99="-",
                solid=False,
                counts=excluded or "no: no point",
            ),
        )
    solid = [
        (e.at[x], agg)
        for e, agg in zip(line_entries, aggs)
        if e.point.solid and agg is not None
    ]
    stepped = [p for p in solid if gap is None or p[0] < gap.x]
    below = stop = ""
    if gap is not None:
        below = f" below {_count(gap.x, x)}"
        stop = f"{below}, where {gap.where()}"
    peak_at = None
    if stepped:
        top_x, top = max(stepped, key=lambda p: p[1].median)
        top_at = f"{fmt(top.median)} at {_count(top_x, x)}"
        peak_at = f"{top_at}{stop and ','}{stop}"
        peak = f"Peak{stop}: {top_at}" if stop else f"Peak {top_at}"
    elif gap is not None:
        peak = f"No peak: no solid point{stop}"
    else:
        peak = (
            f"No peak: every point has under {SOLID_REPEATS} repeats, degraded "
            "timing, or work exhausted"
        )
    if len(stepped) < 2:
        knee = f"No supported decrease: fewer than 2 solid points{stop}"
    elif (pair := _knee(stepped)) is None:
        knee = f"No supported decrease{below}: no step falls beyond the spread"
    else:
        (xa, a), (xb, b) = pair
        knee = (
            f"First supported decrease from {xa} to {_count(xb, x)}: "
            f"the rate falls {_fall(a, b)}, beyond the spread"
        )
    past = ""
    if no_call:
        peak, knee, peak_at = f"No peak or knee: {no_call}", "", None
    elif gap is not None:
        if gap.x <= x0:
            peak = (
                f"No peak or knee: the line starts at {_count(gap.x, x)}, "
                f"where {gap.where()}"
            )
            knee = ""
        hollow = [
            (agg.median, e.point.metric_repeats[rate.id])
            for e, agg in zip(line_entries, aggs)
            if agg is not None and not e.point.solid
        ]
        if hollow:
            medians, repeats = zip(*hollow)
            low, high = fmt(min(medians)), fmt(max(medians))
            values = low if low == high else f"{low} to {high}"
            least, most = min(repeats), max(repeats)
            n = len(hollow)
            repeat_text = _count(least, "repeats")
            if least != most:
                repeat_text = f"{least} to {most} repeats"
            elif n > 1:
                repeat_text += " each"
            past = (
                f"From {_count(gap.x, x)} on, {_count(n, 'hollow points')} "
                f"{'reads' if n == 1 else 'read'} {values}, {repeat_text}"
            )
    scaling, held = _held(
        [w for e in line_entries for w in e.works],
        [rep.summary for e in line_entries for rep in e.cell.repeats],
        line_entries[0].at,
        line_entries[0].cell.summary.role,
    )
    return ScaleLine(
        points=line,
        rate=rate.id,
        rows=rows,
        lost=lost,
        held=held,
        peak=peak,
        knee=knee,
        past=past,
        no_call=no_call,
        rate_only=rate_only,
        scaling=scaling,
        peak_at=peak_at,
    )


def _step_gain(
    x: str,
    previous: tuple[_Entry, Aggregate | None, int | None] | None,
    current: tuple[_Entry, Aggregate | None, int | None],
    lost: list[LostLevel],
) -> str:
    """Return the gain of the step from `previous` to `current`, each an entry,
    its rate, and its count of ranks or nodes, as `_scale_line` words it, `-`
    included."""
    later, rate, nb = current
    if previous is None or rate is None:
        return "-"
    earlier, before, na = previous
    if before is None or before.median <= 0:
        return "-"
    if not na or nb is None or nb <= na:
        return "-"
    xa: int = earlier.at[x]
    xb: int = later.at[x]
    if any(xa < level.x < xb for level in lost):
        return "-"
    allowed = ("", FEW_REPEATS)
    if earlier.point.hollow not in allowed or later.point.hollow not in allowed:
        return "-"
    ra, rb = Fraction(before.median), Fraction(rate.median)
    gain = percent_text(((rb - ra) / (nb - na)) / (ra / na))
    repeats = min(earlier.point.repeats, later.point.repeats)
    return f"{gain}, {_count(repeats, 'repeats')}" if repeats < SOLID_REPEATS else gain


def _working(e: _Entry) -> int | None:
    """Return the most ranks that did one op or more in one repeat of `e`, over
    its repeats that hold `per_rank`. Return None for a cell with a `role` in a
    neighbor job, whose efficiency and answer count every rank, and when no
    repeat holds `per_rank`, as for the `read` and `write` parts of a fio
    phase."""
    if e.cell.summary.role is not None:
        return None
    return working_ranks(
        [r.ops for r in rep.per_rank]
        for rep in e.cell.repeats
        if rep.per_rank is not None
    )


def _knee(
    solid: list[tuple[Any, Aggregate]],
) -> tuple[tuple[Any, Aggregate], tuple[Any, Aggregate]] | None:
    """Return the first pair of neighbor `(x, aggregate)` solid points in x
    order whose second point's whole min to max lies below the first's min,
    the scaling table's knee, else None."""
    return next(((a, b) for a, b in pairwise(solid) if b[1].max < a[1].min), None)


def _shift(x: str, points: Iterable[dict[str, Any]]) -> str:
    """Return why a line along `x` whose points have the coordinates `points`
    can make no scaling call, else empty. A step from one point to the next
    that changes both other scale coordinates, as 2 ranks on 2 nodes to 4 ranks
    on 1 node does along `ranks`, may move the rate with either, so the reason
    reads `a step changes both the node count and the ranks per node` along
    `ranks` and `a step changes both the ranks and the ranks per node` along
    `nodes`. A step that holds one of them, as 8 ranks on 1 node to 16 on 2
    nodes, moves only the one that follows from `x`."""
    other, name = (
        ("nodes", "the node count") if x == "ranks" else ("ranks", "the ranks")
    )
    if any(
        a.get(other) != b.get(other)
        and a.get("ranks_per_node") != b.get("ranks_per_node")
        for a, b in pairwise(points)
    ):
        return f"a step changes both {name} and the ranks per node"
    return ""


def _scaled(sweep: Sweep) -> list[ScaleLine]:
    """Return the lines of `sweep` of two or more points or lost levels, the
    ones an answer words."""
    return [ln for ln in sweep.lines if len(ln.points) + len(ln.lost) > 1]


def _count(v: Any, x: str) -> str:
    """Return the count `v` of the plural noun `x`, with the noun singular at 1,
    as `1 rank` or `4 nodes`."""
    return f"{v} {x[:-1] if v == 1 else x}"


def _fall(a: Aggregate, b: Aggregate) -> str:
    """Return how far the median falls from `a` to `b`, as the `percent_text` of
    the exact share of the two floats, so a fall of exactly 6.5% in counts reads
    `7%`, and `<1%` under 1% by `stats.below`, so a fall of exactly 1% in counts
    reads `1%` though its floats land it an ulp under."""
    fall = 1 - Fraction(b.median) / Fraction(a.median)
    return "<1%" if below(fall, Fraction(1, 100)) else percent_text(fall)


_MIXED = (
    "No scaling claim: some repeats ran to the time limit and others ran out of work"
)
"""The `_held` text of a line whose repeats mix time-limited and out-of-work
windows. `_scaling` makes no scaling call for such a line."""


_NEAR = Fraction(5, 4)
"""The most that the highest solid median of a flat scale line may be, as a
multiple of the lowest, by `stats.above`. The value is a guess, not derived
from repeat data. Beyond it, `_scaling` names the gap even when every median
lies within every solid point's min to max."""


_SCOPE_WORDS: dict[tuple[str, str], str] = {
    ("coord.pingpong", "rounds"): " per pair",
    ("coord.visibility", "rounds"): " per polling rank",
    ("coord.replace", "replaces"): " per writer",
    ("metadata.list", "fanout"): " per directory",
    ("metadata.mkdir_tree", "fanout"): " per directory",
}
"""The words after a work param, keyed by scenario and param, whose count is per
pair, per polling rank, per writer, or per directory, which a `ParamScale`
cannot say."""


def _scope(scenario: str, param: str, scale: ParamScale | None) -> str:
    """Return the words after `param` of `scenario` in the held text: its
    `_SCOPE_WORDS` entry, else ` in total` for a `total` scale, else ` each` for a
    size, else none for a name that already says `_per_`, else ` per rank` for a
    `per_rank` scale, else none."""
    if (scenario, param) in _SCOPE_WORDS:
        return _SCOPE_WORDS[scenario, param]
    if scale == "total":
        return " in total"
    if param.endswith("_size"):
        return " each"
    if "_per_" in param:
        return ""
    return " per rank" if scale == "per_rank" else ""


def _held(
    works: list[WorkloadInfo],
    rows: list[PhaseRow],
    at: dict[str, Any],
    role: Role | None,
) -> tuple[Scaling, str]:
    """Return the `Scaling` of a line and its held text: the work params of the
    line, each with its value in `at`, the line's coordinates, and its words from
    `_scope`, and the scaling their `ParamScale` makes: strong when one is fixed
    in total, so the ranks split it, weak when each is fixed per rank, and no
    claim when `param_scale` claims none for some param.
    A param the line leaves unset sets no work, such as `scan_rate` of an unpaced
    `metadata.list`, so it is left out. `works` holds the `workload` of the line's
    records, which must agree on one `param_scale`, else the result says why there
    is none, as `_meaning` does for a line of `role`.

    `rows` holds the line's repeats. A repeat ran to its time limit when it did
    no `fixed_work`, so some rank still had work at the stonewall. When every
    repeat did, the count params are caps that no rank had to reach, so the
    result names the time limit, which needs no `workload`, and only the params
    that `_sized` accepts. When only some did, it makes no claim."""
    fixed = [fixed_work(r) for r in rows]
    if mixed_windows(fixed):
        return "mixed", _MIXED
    timed = sum(not f for f in fixed)
    scales = {json.dumps(w.param_scale, sort_keys=True) for w in works}
    scale: dict[str, ParamScale | None] = (
        json.loads(next(iter(scales))) if len(scales) == 1 else {}
    )
    words, kinds = [], []
    for k, sc in sorted(scale.items()):
        v = at.get(k)
        if v is None or (timed and not _sized(k)):
            continue
        words.append(f"{k} {_text(k, v)}{_scope(rows[0].scenario, k, sc)}")
        kinds.append(sc)
    if timed:
        limit = f"Fixed time: a {dur(rows[0].stonewall_ns)} time limit"
        return "fixed time", ", ".join([limit, *words])
    if len(scales) != 1:
        if scales:
            return "none", "Scaling differs between the records"
        if role == "neighbor":
            return "none", (
                "Scaling not recorded: a neighbor job's record gives param scaling "
                "for the victim's scenario only"
            )
        return "none", "Scaling not recorded: the records come from an older PRISM"
    if not words:
        return "none", "No work param, so no scaling claim"
    held = ", ".join(words)
    if None in kinds:
        return "none", f"No scaling claim: {held}, fixed"
    if "total" in kinds:
        return "strong", f"Strong scaling: {held}, fixed"
    return "weak", f"Weak scaling: {held}, fixed"


_APART = {"checkpoint.torch_save": "writer", "checkpoint.torch_load": "writer"}
"""The param whose values a part with no scale line answers apart, by scenario,
since its values declare different work: `writer=rank0` leaves `target_bytes`
and `events` unscaled, so no clause ranks its points against `all_ranks`."""


def _answer(
    sweep: Sweep | None,
    entries: list[_Entry],
    dims: list[Dim],
    metrics: dict[str, _Metric],
    unit: str,
    name: str,
) -> tuple[str, str, str]:
    """Return how a part's metric moves along the scale, in one clause per line
    of two or more points or lost levels of `sweep`, the sweep that `_part`
    picks, each named by the coordinates that tell the lines apart and by the
    scale coordinate the line holds, such as `nodes 2`, as `_scaling` words it.
    A line is also named by the scenario version and each categorical or
    variant param that differs among all lines of the sweep.
    `metrics` maps each cell `rate_metric` to the metric of the points that have
    it, their rate or the op latency p50, and a line takes its first point's. A
    part with no such line compares its points of each metric, as `_compare`
    words it, one clause per metric in cell order, joined by `; `. When its points
    hold two or more scenario versions, each version gets its own clauses, oldest
    first and `not set` last, after `scenario version <v>`, so no clause ranks,
    ties, or counts points of two versions together. Within a version, each value
    of its scenario's `_APART` param gets its own clauses, after that param and
    value. Those clauses name each point by its other dims. A latency's `name`, such as
    `op latency p50`, follows those coordinates or the line's. A strong or weak
    scaling claim of a line's `held` work, or its fixed time, follows its clause
    in parentheses, and once after the last clause instead when two or more
    lines share one. A latency's line clause then ends with the line's
    scaling-table peak, as `, peak 1,000 reads/s at 1 rank`, when the line has
    one. A line's `no_call` reason follows its clause, before its claim, as
    `, with no scaling call because <reason>`.
    When every line has the same reason, the clause ends with it once instead,
    after the claims, as `, each with ...` for two or more lines. It returns
    the clause, the clause without that reason said once, and that reason, or
    the clause twice and "" when no reason is said once. `name` is empty for a
    rate. `_part` calls it only for the cells of one target, so no clause ranks
    two targets."""

    lines = [] if sweep is None else _scaled(sweep)
    labels = {d.key: d.label for d in dims}
    if sweep is None or not lines:
        key = _APART.get(entries[0].cell.summary.scenario, "")
        keys = [k for k in ("scenario_version", key) if k in labels]
        apart: dict[str, list[_Entry]] = {}
        for e in sorted(entries, key=lambda e: _sort_key(e.at["scenario_version"])):
            where = ", ".join(f"{labels[k]} {_text(k, e.at.get(k))}" for k in keys)
            apart.setdefault(where, []).append(e)
        others = [d for d in dims if d.key not in keys]
        clauses = []
        for where, some in apart.items():
            groups: dict[_Metric, list[_Entry]] = {}
            for e in some:
                groups.setdefault(metrics[e.cell.summary.rate_metric], []).append(e)
            text = "; ".join(_compare(g, others, m, unit) for m, g in groups.items())
            clauses.append(" ".join(w for w in (where, name, text) if w))
        text = "; ".join(clauses)
        return text, text, ""
    first_points = [entries[ln.points[0]] for ln in sweep.lines]
    identity = {"scenario_version"} | {
        k for e in first_points for k in e.cell.params if _variant_param(k)
    }
    keys = [
        k
        for k in labels
        if k != sweep.x
        and k not in sweep.drop
        and (
            k in _SCALE
            or len({json.dumps(entries[ln.points[0]].at.get(k)) for ln in lines}) > 1
            or (
                k in identity
                and len({json.dumps(e.at.get(k)) for e in first_points}) > 1
            )
        )
    ]
    claims = [
        f"{ln.held[0].lower()}{ln.held[1:]}"
        if ln.scaling in ("strong", "weak", "fixed time")
        else ""
        for ln in lines
    ]
    shared = claims[0] if len(lines) > 1 and len(set(claims)) == 1 else ""
    why = lines[0].no_call if len({ln.no_call for ln in lines}) == 1 else ""
    clauses = []
    for ln, claim in zip(lines, claims):
        at = entries[ln.points[0]].at
        where = ", ".join(f"{labels[k]} {_text(k, at.get(k))}" for k in keys)
        metric = metrics[entries[ln.points[0]].cell.summary.rate_metric]
        text = _scaling(sweep.x, ln, entries, metric, unit)
        if ln.no_call and not why:
            text += f", with no scaling call because {ln.no_call}"
        if claim and not shared:
            text += f" ({claim})"
        if metric.rate is None and ln.peak_at is not None:
            text += f", peak {ln.peak_at}"
        clauses.append(" ".join(w for w in (where, name, text) if w))
    bare = "; ".join(clauses) + (f" ({shared})" if shared else "")
    if not why:
        return bare, bare, ""
    each = "each " if len(lines) > 1 else ""
    return f"{bare}, {each}with no scaling call because {why}", bare, why


def _scaling(
    x: str, line: ScaleLine, entries: list[_Entry], rate: _Metric, unit: str
) -> str:
    """Return how the rate of one scale line moves along `x`, from its solid
    points only, the ones that give the scaling table's peak and knee. It stays
    near the lower median of their medians when each of their medians lies
    within every one's min to max and the highest median is at most `_NEAR`
    times the lowest, by `stats.above`. Else it names the knee, the peak, and their
    order. With no knee, it keeps scaling when each point's min lies above the
    previous point's max. Else, when some points after the peak have their max
    below the peak's min, it peaks and falls by the one with the lowest median in
    steps within the spread, then rises to the last point when the last median is
    higher. Else it rises, falls, or goes from the first median to the last, as
    the last median is above, below, or equal to the first, within the spread
    when the first and last points' min to max overlap, and names the peak when
    it is neither. With under two solid points, it gives the first and last
    medians, hollow or not, and makes no call. With two or more, a line whose `scaling` is `mixed`
    goes from the first of their medians to the last and makes no call either.
    So does a `ranks` line whose solid points all have one `_working` count, as
    `because 1 rank did ops at each point`. When those counts differ and some
    is below its point's ranks, the call ends with each solid point's count, as
    `, with ops on 1 of 2 and 3 of 4 ranks`. A latency, a `rate` of None, gets
    no knee, peak, or keeps-scaling words, so it stays near, or rises, falls, or
    goes from its first median to its last. The call reads only the solid
    points below the line's `first_gap`, its first hollow point or `lost`
    level, as the table's peak and knee do. The clause says what holds there,
    that the point is hollow or that every record failed or was skipped, so the
    call stops there, and how many points past it it leaves out. With under two
    solid points below it, it makes no call: with under two solid points below
    the first `lost` level, it counts the points below that level, else it gives
    the first and last medians below that level, as above. A line with a
    `no_call` reason gives its first and last medians, hollow or not, and makes
    no call, and `_answer` gives the reason."""
    latency = rate.rate is None
    fmt = partial(metric_text, rate.rate, unit=unit)
    measured = [
        (e.at[x], agg, e.point.solid, _working(e))
        for e in (entries[i] for i in line.points)
        if (agg := getattr(e.cell.summary, rate.field)) is not None
    ]
    if line.no_call:
        (x0, first, *_), (xn, last, *_) = measured[0], measured[-1]
        return (
            f"goes from {fmt(first.median)} at {x0} to {fmt(last.median)} at "
            f"{_count(xn, x)}"
        )
    stop = line.lost[0] if line.lost else None
    found = [m for m in measured if stop is None or m[0] < stop.x]
    call = scale_call(
        x,
        [(at, ok, w) for at, _, ok, w in measured],
        line.lost,
        line.scaling == "mixed",
    )
    gap = call.gap
    before_gap = [m for m in measured if gap is None or m[0] < gap.x]
    past = len([m for m in measured if gap is not None and m[0] > gap.x])
    solid = [(at, agg) for at, agg, _, _ in before_gap]
    working = [(at, w) for at, _, _, w in before_gap]
    counts = {w for _, w in working}
    counted = x == "ranks" and None not in counts
    hollow = sum(not ok for _, _, ok, _ in found)
    if len(solid) < 2:
        past = len(measured) - len(found)
    if call.why == "lost":
        assert stop is not None
        where = f"every record at {_count(stop.x, x)} {stop.reason}"
        n = len(found)
        if n:
            where = (
                f"{n} {'point' if n == 1 else 'points'} below {_count(stop.x, x)}, "
                f"where every record {stop.reason}"
            )
        text = f"makes no scaling call: {where}"
    elif call.why == "hollow":
        (x0, first, *_), (xn, last, *_) = found[0], found[-1]
        text = (
            f"goes from {fmt(first.median)} at {x0} to {fmt(last.median)} at "
            f"{_count(xn, x)}, with no scaling call because {hollow} of "
            f"{len(found)} points {'is' if hollow == 1 else 'are'} hollow"
        )
    else:
        top_x, top = max(solid, key=lambda p: p[1].median)
        (x0, first), (xn, last) = solid[0], solid[-1]
        peak = f"{fmt(top.median)} at {_count(top_x, x)}"
        knee = _knee(solid)
        medians = sorted(a.median for _, a in solid)
        low = min(
            (p for p in solid if p[0] > top_x and p[1].max < top.min),
            key=lambda p: p[1].median,
            default=None,
        )
        if call.why == "mixed":
            text = (
                f"goes from {fmt(first.median)} at {x0} to {fmt(last.median)} at "
                f"{_count(xn, x)}, with no scaling call because some repeats ran to "
                "the time limit and others ran out of work"
            )
        elif call.why == "working":
            text = (
                f"goes from {fmt(first.median)} at {x0} to {fmt(last.median)} at "
                f"{_count(xn, x)}, with no scaling call because "
                f"{_count(working[0][1], 'ranks')} did ops at each point"
            )
        elif all(
            b.min <= a.median <= b.max for _, a in solid for _, b in solid
        ) and not above(medians[-1], _NEAR * Fraction(medians[0])):
            mid = medians[(len(solid) - 1) // 2]
            text = f"stays near {fmt(mid)} at every scale from {x0} to {_count(xn, x)}"
        elif knee is not None and not latency:
            (xa, a), (xb, b) = knee
            fall, to = _fall(a, b), _count(xb, x)
            if xa == top_x:
                text = f"peaks at {peak}, then falls {fall} at {to}"
            elif xa > top_x:
                text = f"peaks at {peak}, then falls {fall} from {xa} to {to}"
            else:
                text = f"falls {fall} from {xa} to {to}, then peaks at {peak}"
        elif not latency and all(b.min > a.max for (_, a), (_, b) in pairwise(solid)):
            text = f"keeps scaling to {_count(xn, x)}, reaching {fmt(top.median)}"
        elif low is not None and not latency:
            xl, lo = low
            text = (
                f"peaks at {peak}, then falls {_fall(top, lo)} "
                f"by {_count(xl, x)} in steps within the spread"
            )
            if last.median > lo.median:
                text += f", then rises to {fmt(last.median)} at {_count(xn, x)}"
        else:
            if last.median > first.median:
                way = "rises"
            elif last.median < first.median:
                way = "falls"
            else:
                way = "goes"
            text = (
                f"{way} from {fmt(first.median)} at {x0} to {fmt(last.median)} at "
                f"{_count(xn, x)}"
            )
            if last.min <= first.max and first.min <= last.max:
                text += " within the spread"
            if not latency and top.median not in (first.median, last.median):
                text += f", peaking at {peak}"
        if (
            counted
            and len(counts) > 1
            and line.scaling != "mixed"
            and any(w is not None and w < at for at, w in working)
        ):
            *head, tail = [f"{w} of {at}" for at, w in working]
            comma = "," if len(head) > 1 else ""
            text += f", with ops on {', '.join(head)}{comma} and {tail} ranks"
        if gap is not None:
            text += f", then {gap.at(x)}, so the call stops there"
    if past:
        text += f", leaving out {past} {'point' if past == 1 else 'points'} past it"
    return text


def _compare(entries: list[_Entry], dims: list[Dim], rate: _Metric, unit: str) -> str:
    """Return the `rate` of `entries`, the points of a part with no scale line
    that share it: of its one point, with its ranks, nodes, and repeats, and why
    it is hollow when it is, else the fastest and slowest of its solid points by
    their coordinates, naming at each end every point with that median, or the
    one solid point. When all of them have one median, it says they tie and names
    each. The fastest has the highest rate, or the lowest latency for a `rate` of
    None. With no solid point, it says every point is hollow and reads only the
    points with `SOLID_REPEATS` or more repeats and no failed record, and names
    how many of them it read when that leaves a point out, or says that no point
    has them."""
    fmt = partial(metric_text, rate.rate, unit=unit)
    found = [
        (e, agg)
        for e in entries
        if (agg := getattr(e.cell.summary, rate.field)) is not None
    ]
    if not found:
        return "no rate recorded"
    if len(found) == 1:
        e, agg = found[0]
        s, n = e.cell.summary, e.point.repeats
        text = (
            f"{fmt(agg.median)} at {_count(s.world_size, 'ranks')} on "
            f"{_count(s.num_nodes, 'nodes')}, "
            f"{n} {'repeat' if n == 1 else 'repeats'}"
        )
        return text if e.point.solid else f"{text}, hollow: {e.point.hollow}"

    def where(e: _Entry) -> str:
        return ", ".join(f"{d.label} {e.point.at[d.key]}" for d in dims)

    solid = [(e, agg) for e, agg in found if e.point.solid]
    full = f"{SOLID_REPEATS} or more repeats and no failed record"
    counted = solid or [
        (e, agg)
        for e, agg in found
        if e.point.repeats >= SOLID_REPEATS and not e.failed
    ]
    if not counted:
        return f"every point hollow, and none of {len(found)} has {full}"
    if len(counted) == 1:
        e, agg = counted[0]
        text = f"{fmt(agg.median)} at {where(e)}"
        if solid:
            return f"{text}, the one solid point of {len(found)}"
        return f"{text}, every point hollow, the one of {len(found)} points with {full}"
    low = min(agg.median for _, agg in counted)
    high = max(agg.median for _, agg in counted)
    fast, slow = (
        (low, high) if METRIC_DEFS[rate.field].direction == "lower" else (high, low)
    )

    def at(median: float) -> str:
        return " and ".join(
            f"at {where(e)}" for e, agg in counted if agg.median == median
        )

    if low == high:
        text = f"{len(counted)} points tie at {fmt(fast)}, {at(fast)}"
    else:
        text = f"fastest {fmt(fast)} {at(fast)}, slowest {fmt(slow)} {at(slow)}"
    if solid:
        return text
    if len(counted) == len(found):
        return f"{text}, every point hollow"
    return (
        f"{text}, every point hollow, of the {len(counted)} of {len(found)} points "
        f"with {full}"
    )


def _meaning(m: OpMeaning, role: Role | None) -> str:
    """Return the note on what one op of a part is, given the `OpMeaning` of
    its records, or why the page cannot say."""
    if m.op is not None:
        if m.synchronized:
            return (
                f"One op is {m.op}. Every rank ends each op together, so op latency "
                "is a per-rank completion time."
            )
        return f"One op is {m.op}."
    return (
        f"{unknown_meaning(m, role)}, so the page cannot tell whether op latency "
        "is a per-rank completion time."
    )


def _beside(role: Role, job: list[ExplorerCell], r: RunRow) -> dict[str, Any]:
    """Return the coordinates of a cell of `role` in record `r` that tell it apart
    beyond its own settings, as `_cell` keys on the whole neighbor job: the
    scenario version of its own scenario, then the scenario, ranks, params, and
    scenario version of the other role's cell among `job`, the cells of its job,
    if any, as `neighbor.<key>` for a victim or `victim.<key>` for a neighbor.
    Both roles share the record's target. A list of one value counts as that
    value."""
    versions = {"victim": r.scenario_version, "neighbor": r.neighbor_version}
    side: Role = "neighbor" if role == "victim" else "victim"
    o = next((o for o in job if o.summary.role == side), None)
    if o is None:
        return {"scenario_version": versions[role]}
    other = {"scenario": o.summary.scenario, "ranks": o.summary.world_size, **o.params}
    other["scenario_version"] = versions[side]
    return {"scenario_version": versions[role]} | {
        f"{side}.{k}": v[0] if isinstance(v, list) and len(v) == 1 else v
        for k, v in other.items()
    }


def _sort_key(v: Any) -> tuple[bool, tuple[int, float, str], tuple[int, float, str]]:
    first = v[0] if isinstance(v, list) and v else v
    return (v is None, _value_key(first), _value_key(v))


def _text(k: str, v: Any) -> str:
    return NOT_SET if v is None else _word(k, v)


def coord_texts(c: ExplorerCell, keys: Iterable[str]) -> dict[str, str]:
    """Return the text of each of coordinates `keys` of cell `c`, as the run
    page's filters and the compare page's pins name its values. Raises
    nothing."""
    at = _coords(c.summary, c.params, c.summary.num_nodes)
    at |= _kind(c.summary, c.params)[1]
    return {k: _text(k, at.get(k)) for k in keys}


def lost_rows(run: ExplorerRun) -> list[RunRow]:
    """Return the selected records of `run` that failed or were skipped and whose
    cell no repeat of the run measured, as a cell or a node sweep, in record
    order. Raises nothing."""
    measured = {c.summary.cell for c in run.cells}
    measured |= {s.summary.cell for s in run.sweeps}
    return [
        r.summary
        for r in run.records
        if r.summary.selected
        and not counts_as_result(r.summary.selected, r.summary.status)
        and r.summary.cell not in measured
    ]


def record_coords(row: RunRow) -> dict[str, Any]:
    """Return the coordinates that `_coords` gives the `run_params` of record
    `row`, with its scenario version, so a record of a version that
    `Params.added_at_defaults` names holds that version's default of each param
    it lacks. Raises nothing."""
    return _coords(row, run_params(row), row.num_nodes) | {
        "scenario_version": row.scenario_version
    }


def _offered(m: _Metric, c: ExplorerCell) -> bool:
    if m.stat is not None:
        return any(_aggregated(n, c) for n in _METRICS if n.stat and n.rate == m.rate)
    agg: Aggregate | None = getattr(c.summary, m.field)
    moved = c.summary.throughput_bps
    return agg is not None and (
        m.rate != "throughput" or (moved is not None and moved.median > 0)
    )


def _values(m: _Metric, c: ExplorerCell) -> list[float | None]:
    """Return metric `m` of each repeat of cell `c`, its `phases` column, or for
    one of `_SCAN_METRICS` its `scans` percentile."""
    if m not in _SCAN_METRICS:
        return [getattr(rep.summary, m.field) for rep in c.repeats]
    return [getattr(getattr(rep.scans, m.field), f"{m.stat}_ns") for rep in c.repeats]


def _aggregated(m: _Metric, c: ExplorerCell) -> Aggregate | None:
    """Return metric `m` of cell `c`, its `cells` column, or for a metric that no
    `cells` column holds, or that `FLOORED_METRICS` leaves null in a cell with a
    repeat under its floor, its repeats' `_values` reduced by `_aggregate`, so
    `_value` says how many repeats hold it."""
    if m.field in CellRow.model_fields and m.field not in FLOORED_METRICS:
        agg: Aggregate | None = getattr(c.summary, m.field)
        return agg
    return _aggregate(_values(m, c))


def _label(m: _Metric, latency: str, unit: str) -> str:
    if m in _SCAN_METRICS:
        return f"{_SCAN_WORDS[m.field]} {m.stat}"
    per = metric_unit(m.field, unit).replace("B/s", "bytes/s")
    if m.label:
        return m.label.format(unit=per)
    if m.rate is None:
        return f"{latency} {m.stat}"
    name = "Throughput" if m.rate == "throughput" else "Op rate"
    if m.stat is None:
        return f"{name}, {per}"
    return f"{name} {m.stat} over intervals, {per}"


def _value(
    m: _Metric, agg: Aggregate | None, have: int, c: ExplorerCell, unit: str
) -> tuple[str, str]:
    """Return the median of `m` over the `have` repeats of `c` that hold it, and a
    note: its min to max when they differ, then `_from_repeats` of `have`, empty
    when neither applies. A missing median reads `-` with why. A latency
    percentile under its sample floor names the floor in ops. A missing steady op
    rate gives the `steady_gap` of each repeat, `not recorded` for a repeat that
    has none, each cause once in `SteadyGap` order, joined by `; `. A missing
    steady throughput gives each repeat's `throughput_steady_gap` the same way,
    in `SteadyBytesGap` order, then `not recorded`. For a missing
    rate over intervals, `unranked_reason` judges each repeat with intervals. When
    some repeat ranks intervals, a percentile under its sample floor names the
    floor in the full intervals of the largest such repeat. When none does, the
    note is the reason of the repeat that did the most work, the latest in
    `UnrankedReason` order. A missing count per op on targets without an NFS
    client, whose counters alone give it, reads `not recorded on` and each
    filesystem of the targets, joined by `, `, as `not recorded on xfs, lustre`. Any
    other missing median reads `not recorded`."""
    if agg is None:
        need = PERCENTILE_FLOORS[m.stat][1] if m.stat in PERCENTILE_FLOORS else 0
        ops = max(rep.summary.ops for rep in c.repeats)
        if m.rate is None and ops < need:
            return "-", f"{m.stat} needs {need} ops; the largest repeat had {ops}"
        if m.field == "ops_steady_per_s":
            gaps = {
                steady_gap(
                    rep.summary.skew_bound_ns,
                    rep.intervals is not None,
                    rep.summary.latency_p50_ns,
                    rep.summary.latency_max_ns,
                    rep.summary.wall_ns,
                )
                or "not recorded"
                for rep in c.repeats
            }
            return "-", "; ".join(g for g in get_args(SteadyGap) if g in gaps)
        if m.field == "throughput_steady_bps":
            causes = {rep.throughput_steady_gap or "not recorded" for rep in c.repeats}
            order = (*get_args(SteadyBytesGap), "not recorded")
            return "-", "; ".join(g for g in order if g in causes)
        if m.rate is not None and m.stat is not None:
            metric: Literal["throughput_bps", "ops_per_s"] = (
                "throughput_bps" if m.rate == "throughput" else "ops_per_s"
            )
            full, reasons = [], []
            for rep in c.repeats:
                if (s := rep.intervals) is None:
                    continue
                r = rep.summary
                why = unranked_reason(
                    metric,
                    r.ops,
                    r.bytes,
                    r.latency_p50_ns,
                    r.latency_max_ns,
                    s.width_ns,
                )
                if why is None:
                    full.append(r.wall_ns // s.width_ns)
                else:
                    reasons.append(why)
            if full and (most := max(full)) < need:
                return (
                    "-",
                    f"{m.stat} needs {need} intervals; the largest repeat had {most}",
                )
            if reasons and not full:
                return "-", max(reasons, key=get_args(UnrankedReason).index)
        fs_types = c.summary.fs_type.split(",")
        if m.rate == "per_op" and "nfs" not in map(fs_client, fs_types):
            return "-", f"not recorded on {', '.join(fs_types)}"
        return "-", "not recorded"
    fmt: Callable[[float], str]
    if m.field.startswith("latency_p"):
        fmt = partial(latency_text, open_from_ns=c.summary.latency_open_from_ns)
    else:
        fmt = partial(metric_text, m.rate, unit=unit)
    spread = "" if agg.min == agg.max else f"{fmt(agg.min)} to {fmt(agg.max)}"
    note = (spread, _from_repeats(have, c.summary.repeats))
    return fmt(agg.median), ", ".join(w for w in note if w)


def _from_repeats(have: int, repeats: int) -> str:
    """Return `from <have> of <repeats> repeats` when only `have` of a point's
    `repeats` hold a metric, else empty."""
    return f"from {have} of {repeats} repeats" if have < repeats else ""


_COORD_FIRST = ("file_size", "block_size", "ranks", "nodes", "ranks_per_node")
"""The coordinates shown first, then the scenario params by name."""
_SCALE = ("ranks", "nodes", "ranks_per_node")
"""The scale coordinates, which a sweep's lines along `ranks` or `nodes` move
with the axis or hold."""
_PHASE_PARAM = {"data.read": "file_size", "data.write": "file_size"}
"""The param whose value names each phase of a scenario, as data.write runs one
phase `write-<size>` per `file_size`. Such a phase counts as its kind, `write`,
at the value its name carries."""


def _coords(c: CellRow | RunRow, params: dict[str, Any], nodes: int) -> dict[str, Any]:
    """Return the coordinates of cell or record `c`: its params, a list of one value as that
    value, its rank count, `nodes`, the count of nodes its ranks ran on, and its
    ranks per node, a whole number when the ranks fill the nodes evenly, else
    rounded to two decimals. A neighbor job's role counts only its own ranks and
    nodes, where `c.num_nodes` counts the job's."""
    coords = {
        k: v[0] if isinstance(v, list) and len(v) == 1 else v for k, v in params.items()
    }
    per_node = c.world_size / nodes
    coords["ranks"] = c.world_size
    coords["nodes"] = nodes
    coords["ranks_per_node"] = (
        int(per_node) if per_node.is_integer() else round(per_node, 2)
    )
    return coords


def _ticks(k: str, coords: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Return the sweep tick of each value of coordinate `k` among `coords`: the
    `_placement` header, then the line of each placement at that value, by
    ranks, then nodes. Only `ranks`, `nodes`, and `agents_per_rank` have
    ticks."""
    if k not in ("ranks", "nodes", "agents_per_rank"):
        return {}
    ticks: dict[str, list[str]] = {}
    for at in sorted(coords, key=lambda at: (at["ranks"], at["nodes"])):
        head, line = _placement(k, at)
        tick = ticks.setdefault(_text(k, at[k]), [head])
        if line not in tick:
            tick.append(line)
    return ticks


def _placement(k: str, at: dict[str, Any]) -> tuple[str, str]:
    """Return the tick header of the value of coordinate `k` in coordinates `at`,
    and the line that names their placement under it: along `ranks` the rank
    count over the nodes with the ranks per node, as `8 ranks` over `2 nodes ×
    4`, along `nodes` the node count over the rank count, as `2 nodes` over `8
    ranks`, and along `agents_per_rank` the agents per rank over the ranks and
    nodes with the agents per node, as `32/rank` over `1r·1n · 32/node`."""
    r, n = at["ranks"], at["nodes"]
    if k == "ranks":
        head, line = tick_label(r, n).split("\n")
        return head, line
    if k == "nodes":
        return _count(n, "nodes"), _count(r, "ranks")
    a = at[k]
    return f"{a}/rank", f"{r}r·{n}n · {_num(a * r / n)}/node"


def _kind(c: CellRow, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return the phase of cell `c` without the value of its `_PHASE_PARAM` that
    its name ends in, among the values `params` give, and that value by param:
    `write` and `{"file_size": 4096}` for data.write's `write-4096`, else the
    phase and no value."""
    k = _PHASE_PARAM.get(c.scenario)
    if k is None:
        return c.phase, {}
    kind, _, tail = c.phase.rpartition("-")
    values = params.get(k)
    for v in values if isinstance(values, list) else [values]:
        if param_text(v) == tail:
            return kind, {k: v}
    return c.phase, {}


def _order(k: str) -> tuple[bool, int, str]:
    """The sort key of coordinate `k`: `_COORD_FIRST` in its order, then by name."""
    return (k not in _COORD_FIRST, _COORD_FIRST.index(k) if k in _COORD_FIRST else 0, k)


def _panels(scenario: str, k: str) -> tuple[str, ...]:
    """Return the levels of param `k` that the scenario's catalog chart comparing
    them names, in its order, such as `copy`, `copy_file_range`, `reflink`, and
    `hardlink` for `method` of `workflow.copy_tree`, else none."""
    entry = CATALOG.get(scenario)
    if entry is None:
        return ()
    reqs = [entry.lead, *entry.support, entry.fallback]
    reqs += [r for lead, support in entry.parts.values() for r in (lead, *support)]
    return next((r.panels for r in reqs if r.x == k and r.panels), ())


def _numeric(k: str, values: Sequence[Any]) -> dict[str, float] | None:
    """Return the number of each value of coordinate `k` by its text when `k` is one
    of `X_PARAMS` and every value is a positive number, which a log2 axis can
    place, else None."""
    if k not in X_PARAMS or not all(_number(v) and v > 0 for v in values):
        return None
    return {_text(k, v): float(v) for v in values}


def _word(k: str, v: Any) -> str:
    """Return the text of value `v` of coordinate `k`, which points pair and filter
    by. A size prints in IEC units when they give back its exact value, such as
    `1.5 MiB`, else in bytes with thousands separators, such as `1,048,577 B`."""
    if not (_sized(k) and _number(v)):
        return param_text(v)
    number, unit = _iec(v).split()
    scale = 2 ** (10 * ("B", "KiB", "MiB", "GiB", "TiB").index(unit))
    return f"{number} {unit}" if float(number) * scale == v else f"{v:,} B"


def _value_key(v: Any) -> tuple[int, float, str]:
    """The sort key of a coordinate value: numbers by value, so 4 KiB sorts
    before 1 MiB, then others shortest first."""
    if _number(v):
        return (0, v, "")
    return (1, len(param_text(v)), param_text(v))


def _number(v: Any) -> TypeGuard[int | float]:
    """Whether a coordinate value is a number, not a bool, a string, or a list."""
    return isinstance(v, int | float) and not isinstance(v, bool)


def _sized(k: str) -> bool:
    """Whether coordinate `k` counts bytes, by its name, as each `ByteCount` param
    is named: ending in `size` or holding `bytes`."""
    return k.endswith("size") or "bytes" in k


def _iec(v: float) -> str:
    """Return a byte count in the largest IEC unit in which it is at least 1, such
    as `4 KiB` or `1.5 MiB`."""
    for power, unit in ((40, "TiB"), (30, "GiB"), (20, "MiB"), (10, "KiB")):
        if v >= 2**power:
            return f"{v / 2**power:g} {unit}"
    return f"{v:g} B"
