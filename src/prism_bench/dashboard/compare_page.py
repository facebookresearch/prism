# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The compare page that `prism report --out` writes as `explorer/compare.html`: the
summary's side-by-side rows for the runs a reader picks, then those runs overlaid on
one chart of one benchmark and part, with a latency CDF per line, each run's numbers
at each x value, and each target's details. `render_compare` embeds the rows and the
points as the text report and the run page build them, so the page's script picks,
pins, and draws."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Literal
from urllib.parse import urlencode

from prism_bench.dashboard.chart_rules import _place_text, failure_reason
from prism_bench.dashboard.common import (
    _View,
    by_pair,
    judged_rate,
    side_table,
    side_workload,
)
from prism_bench.dashboard.explorer import ExplorerRecord, ExplorerRun, _dates
from prism_bench.dashboard.glossary import term_links
from prism_bench.dashboard.page import STYLE, chart_script, embedded_json
from prism_bench.dashboard.run_page import (
    _METRICS,
    _STYLE,
    Benchmark,
    Dim,
    Metric,
    Part,
    _text,
    lost_rows,
    record_coords,
    run_benchmarks,
)
from prism_bench.plan.evaluate import SERVER_ADDRESS_KEYS
from prism_bench.summary import (
    Aggregate,
    ComparisonRow,
    RunRow,
    Summary,
    judged_cells,
    side_confounds,
)


class ComparePoint(_View):
    """One point of one run.
    `compare.js` identifies a line by `run` and `series_key`. `run` is the run's
    id. `series_key` pairs the target label with the `cell` id when another
    point of that target in the same part has the same `at`. Otherwise, the key
    pairs the target label with `None`. `series` is the line's label in the chart,
    the Numbers table, and the CDF table. `cdf` is the run page's pooled latency
    histogram of the point, with `open_floor_ns` when the last bucket is open.
    `no_call` maps `ranks` or `nodes` to the `no_call`
    reason and `rate_only` flag of the run page's scale line that holds the point,
    if it has a reason. The Overlay leaves the point's line unjoined along that
    axis, only for rates when the flag is true."""

    run: str
    series: str
    series_key: tuple[str, str | None]
    at: dict[str, str]
    placement: dict[str, str]
    values: dict[str, tuple[str, str]]
    numbers: dict[str, Aggregate]
    metric_repeats: dict[str, int]
    repeats: int
    caveats: str
    solid: bool
    cdf: list[tuple[int, int]] | None
    open_floor_ns: int | None = None
    no_call: dict[str, tuple[str, bool]]


class CompareLost(_View):
    """One selected record of a run that failed or was skipped and whose cell no
    repeat of the run measured, as the run page's `_lost` reads them: the run's
    id, the text of the record's value of each coordinate of its part, a list's
    whole text and each item's, its placement as `2r·2n`, its `failure_reason`,
    and its message, "" when that reason gives it whole."""

    run: str
    at: dict[str, list[str]]
    place: str
    why: str
    message: str


class ComparePart(_View):
    """One part of a benchmark over every run, the run page's `Part` of the cells of
    all runs. `shared` lists the coordinates that have one value at every point of
    every run, each with that value. `dims` and `shared` leave out `target` and
    `cell`, which `ComparePoint.series_key` carries. `latency` is the run page's
    title of its latencies, and `x` its x axis, which the Overlay starts at when
    the chosen runs' points differ along it. `lost` holds a `CompareLost` per
    selected failed or skipped record of the benchmark whose cell no repeat of
    its run measured, which the Overlay legend matches against the chart's
    settings, and none for a neighbor job's role."""

    id: str
    label: str
    meaning: str
    latency: str
    metrics: list[Metric]
    default: str
    x: str
    dims: list[Dim]
    shared: list[Dim]
    points: list[ComparePoint]
    lost: list[CompareLost]


class CompareBenchmark(_View):
    """One scenario of any run's cells, its family, and its parts."""

    name: str
    family: str
    parts: list[ComparePart]


class CompareTarget(_View):
    """One target of a run: its label and one `(fact, value)` pair per row of Run
    details, each over its records, in the order of docs/dashboards.md."""

    label: str
    details: list[tuple[str, str]]


class CompareRun(_View):
    """One run and its targets, in label order."""

    id: str
    name: str
    targets: list[CompareTarget]


Fill = Literal["", "mid", "u1", "u2", "d1", "d2"]
"""The `fill-<name>` class of a side-by-side ratio, a `_LOAD_FILLS` name of
run_page.py."""


class SideRow(_View):
    """One workload of a `SidePair`: its `side_workload` label, the benchmark it
    belongs to, the `side_cells` of its comparison row, the `Fill` of its ratio,
    and `link`, the query that opens the Overlay on its baseline point, "" when no
    part holds that point.

    `fill` is "" without a ratio or with a `side_confounds` entry, `mid` when the two min-to-max ranges overlap,
    else `u` below 1 or `d` above it, then `2` at a ratio of at most 0.5 or at
    least 2, else `1`."""

    workload: str
    benchmark: str
    cells: list[str]
    fill: Fill
    link: str


class SidePair(_View):
    """The text report's side-by-side table of one baseline and target pair: the
    two target labels, the caption and column names of its `side_table`, the ids
    of the runs whose records carry the two targets, and the rows, in the text
    report's order."""

    baseline: str
    target: str
    caption: str
    columns: list[str]
    baseline_run: str
    target_run: str
    rows: list[SideRow]


class SideWorkload(_View):
    """One workload that the summary's `judged_rate` comparisons pair: its
    side-by-side label, its benchmark, and the ids of the runs that hold it, the
    run of its baseline first, then the run of each target it is compared with,
    in `--run` order. The page reads from these which workloads two chosen runs
    hold that the summary compares only with an unchosen baseline."""

    workload: str
    benchmark: str
    runs: list[str]


class CompareView(_View):
    """What the compare page shows: every run of the report, the side-by-side pairs
    of the summary's `judged_rate` comparisons in `by_pair` order, the workloads
    those comparisons pair, in their order, and every benchmark of the runs' cells
    and node sweeps, in the run page's order. `missing` names, by benchmark, the
    ids of the runs with no record of it, in order."""

    runs: list[CompareRun]
    side_by_side: list[SidePair]
    side_workloads: list[SideWorkload]
    benchmarks: list[CompareBenchmark]
    missing: dict[str, list[str]]


def compare_view(runs: Sequence[ExplorerRun], summary: Summary) -> CompareView:
    """Return the `CompareView` of one or more `runs`, in order, built from
    `summary`. Its parts come from the run page's `run_benchmarks` of one run that
    holds every run's records, cells, sweeps, `agent_scaling` rows, and the
    `capacity_surface` row of each of them, so the points of all runs share one
    set of dims and each point is solid as its own run page judges it. It also
    holds the runs' attempts in run order. A benchmark without parts, which has
    no number to compare, is left out. Raises nothing."""
    merged = runs[0].model_copy(
        update={
            "records": [r for run in runs for r in run.records],
            "cells": [c for run in runs for c in run.cells],
            "sweeps": [s for run in runs for s in run.sweeps],
            "agent_scaling": [a for run in runs for a in run.agent_scaling],
            "capacity_surface": [s for run in runs for s in run.capacity_surface],
            "attempts": [a for run in runs for a in run.attempts],
        }
    )
    owner = {
        r.summary.run_id: (run.id, r.summary.target_label)
        for run in runs
        for r in run.records
    }
    lost = _lost_rows(runs)
    benchmarks = run_benchmarks(merged)
    run_of = {label: run for run, label in owner.values()}
    places = _places(merged, benchmarks)
    judged = [r for r in summary.comparisons if judged_rate(r)]
    pairs = by_pair(judged, summary)
    workloads: dict[tuple[str, str, str], list[str]] = {}
    for r in judged:
        key = (r.baseline_cell, side_workload(r), r.cell_label.split(" ")[0])
        held = workloads.setdefault(key, [run_of[r.baseline]])
        held += [] if run_of[r.target] in held else [run_of[r.target]]
    side_by_side = []
    for (baseline, target), rows in pairs.items():
        table = side_table(baseline, target, rows, summary)
        side_by_side.append(
            SidePair(
                baseline=baseline,
                target=target,
                caption=table.caption,
                columns=table.columns,
                baseline_run=run_of[baseline],
                target_run=run_of[target],
                rows=[
                    SideRow(
                        workload=workload,
                        benchmark=r.cell_label.split(" ")[0],
                        cells=cells,
                        fill=_fill(r, summary),
                        link=_link(r, places),
                    )
                    for r, (workload, *cells) in zip(rows, table.rows)
                ],
            )
        )
    return CompareView(
        runs=[
            CompareRun(id=run.id, name=run.name, targets=_targets(run)) for run in runs
        ],
        side_by_side=side_by_side,
        side_workloads=[
            SideWorkload(
                workload=label,
                benchmark=benchmark,
                runs=[base, *sorted(rest, key=[r.id for r in runs].index)],
            )
            for (_, label, benchmark), (base, *rest) in workloads.items()
        ],
        benchmarks=[
            CompareBenchmark(
                name=b.name,
                family=b.family,
                parts=[_compare_part(p, owner, lost.get(b.name, [])) for p in b.parts],
            )
            for b in benchmarks
            if b.parts
        ],
        missing={b.name: _missing(runs, b.name) for b in benchmarks if b.parts},
    )


def _missing(runs: Sequence[ExplorerRun], benchmark: str) -> list[str]:
    """Return the ids of the runs of `runs` with no record of `benchmark`, in order."""
    return [
        run.id
        for run in runs
        if not any(r.summary.scenario == benchmark for r in run.records)
    ]


def _lost_rows(runs: Sequence[ExplorerRun]) -> dict[str, list[tuple[str, RunRow]]]:
    lost: dict[str, list[tuple[str, RunRow]]] = {}
    for run in runs:
        for row in lost_rows(run):
            lost.setdefault(row.scenario, []).append((run.id, row))
    return lost


def _fill(r: ComparisonRow, summary: Summary) -> Fill:
    if r.ratio is None or side_confounds(r, summary):
        return ""
    if r.baseline_min <= r.target_max and r.target_min <= r.baseline_max:
        return "mid"
    far = r.ratio <= 0.5 or r.ratio >= 2
    if r.ratio < 1:
        return "u2" if far else "u1"
    return "d2" if far else "d1"


def _places(
    merged: ExplorerRun, benchmarks: list[Benchmark]
) -> dict[tuple[str, str], tuple[str, str, dict[str, str]]]:
    """Return where the Overlay shows each judged cell and phase of `merged` that a
    whole part of `benchmarks` holds: the benchmark, the part id, and the point's
    `at` without `target` and `cell`. A point belongs to the cell whose first repeat
    has the run id and phase index of the first repeat of the point's `cell`."""
    judged = {
        (c.repeats[0].summary.run_id, c.repeats[0].phase_index): c.summary
        for c in merged.cells
        if judged_cells([c.summary])
    }
    places = {}
    for b in benchmarks:
        for part in b.parts:
            for pt in part.points if part.whole is None else []:
                cell = judged.get(
                    (pt.cell.repeats[0].summary.run_id, pt.cell.repeats[0].phase_index)
                )
                if cell is not None:
                    at = {k: v for k, v in pt.at.items() if k not in ("target", "cell")}
                    places[cell.cell, cell.phase] = (b.name, part.id, at)
    return places


def _link(
    r: ComparisonRow, places: dict[tuple[str, str], tuple[str, str, dict[str, str]]]
) -> str:
    """Return the query that opens the Overlay on the baseline point of `r` with
    its metric, `b`, `p`, `m`, and `pin.<key>` per coordinate of `places`, or ""
    when `places` lacks the point."""
    if (r.baseline_cell, r.phase) not in places:
        return ""
    benchmark, part, at = places[r.baseline_cell, r.phase]
    metric = next(m.id for m in _METRICS if m.field == r.metric)
    pins = {f"pin.{k}": v for k, v in at.items()}
    return urlencode({"b": benchmark, "p": part, "m": metric, **pins})


def _compare_part(
    part: Part, owner: dict[str, tuple[str, str]], lost: list[tuple[str, RunRow]]
) -> ComparePart:
    """Return `part` of the merged run with each point's run, series, and the
    `no_call` reasons of its scale lines, and a `CompareLost` per run id and row
    of `lost` unless the part is a neighbor job's role. `owner` maps the run id
    of each record to its run's id and its target label."""
    dims = [d for d in part.dims if d.key not in ("target", "cell")]
    shared = [d for d in part.shared if d.key not in ("target", "cell")]
    found = [
        (owner[p.cell.repeats[0].summary.run_id], {d.key: p.at[d.key] for d in dims})
        for p in part.points
    ]
    alike = Counter((label, tuple(at.values())) for (_, label), at in found)
    no_call = [
        {
            s.x: (ln.no_call, ln.rate_only)
            for s in part.sweeps
            for ln in s.lines
            if ln.no_call and i in ln.points
        }
        for i in range(len(part.points))
    ]
    points = []
    for p, ((run, label), at), why in zip(part.points, found, no_call):
        cell = p.at["cell"] if alike[label, tuple(at.values())] > 1 else None
        points.append(
            ComparePoint(
                run=run,
                series=f"{label}, cell {cell}" if cell is not None else label,
                series_key=(label, cell),
                at=at,
                placement=p.placement,
                values=p.values,
                numbers=p.numbers,
                metric_repeats=p.metric_repeats,
                repeats=p.repeats,
                caveats=p.caveats,
                solid=p.solid,
                cdf=p.cdf,
                open_floor_ns=p.open_floor_ns,
                no_call=why,
            )
        )
    keys = [d.key for d in (*dims, *shared)]
    ordered = sorted(
        lost,
        key=lambda pair: (
            pair[1].world_size,
            pair[1].num_nodes,
            failure_reason(pair[1]),
        ),
    )
    return ComparePart(
        id=part.id,
        label=part.label,
        meaning=part.meaning,
        latency=part.latency,
        metrics=part.metrics,
        default=part.default,
        x=part.x,
        dims=dims,
        shared=shared,
        points=points,
        lost=[_compare_lost(run, row, keys) for run, row in ordered]
        if part.points[0].cell.summary.role is None
        else [],
    )


def _compare_lost(run: str, row: RunRow, keys: list[str]) -> CompareLost:
    coords = record_coords(row)
    texts = {}
    for key in keys:
        value = coords.get(key)
        values = [_text(key, value)]
        if isinstance(value, list):
            values.extend(_text(key, item) for item in value)
        texts[key] = values
    reason = failure_reason(row)
    message = row.error_message or ""
    return CompareLost(
        run=run,
        at=texts,
        place=_place_text((row.world_size, row.num_nodes)),
        why=reason,
        message="" if reason == f"skipped: {message}" else message,
    )


def _targets(run: ExplorerRun) -> list[CompareTarget]:
    by_label: dict[str, list[ExplorerRecord]] = {}
    for r in run.records:
        by_label.setdefault(r.summary.target_label, []).append(r)
    return [
        CompareTarget(label=label, details=_details(records))
        for label, records in sorted(by_label.items())
    ]


def _details(records: list[ExplorerRecord]) -> list[tuple[str, str]]:
    """Return the facts of a target over its `records`, as docs/dashboards.md lists
    them. The export and the mount options are per mount, and the mount options
    leave out `SERVER_ADDRESS_KEYS`, which can differ per host."""
    exports: dict[str, set[str]] = {}
    options: dict[str, set[str]] = {}
    for r in records:
        for t in r.targets:
            mount = f"{t.fs_type}:{t.path_template}"
            exports.setdefault(mount, set()).add(t.mount_source)
            options.setdefault(mount, set()).update(
                f"{k}={v}" if v else k
                for k, v in t.mount_options.items()
                if k not in SERVER_ADDRESS_KEYS
            )
    start = min(r.summary.started_at for r in records)
    end = max(r.summary.finished_at for r in records)
    builds = {r.summary.source_digest or r.summary.tool_version for r in records}
    torch_versions = {r.torch_version or "not installed" for r in records}
    return [
        ("filesystem", _listed({r.summary.fs_type for r in records})),
        ("export", _per_mount(exports)),
        ("mount options", _per_mount(options)),
        ("kernel", _listed({r.platform for r in records})),
        ("PRISM build", _listed(builds)),
        ("torch version", _listed(torch_versions)),
        ("time window", f"{_dates(start, end)} UTC"),
    ]


def _per_mount(values: dict[str, set[str]]) -> str:
    """Return the values of each mount in `values`, which maps a mount's
    `<fs_type>:<path template>` to its values. With more than one mount, each
    mount's values follow its key, in the order of `values`."""
    if len(values) > 1:
        return "; ".join(f"{mount} {_listed(v)}" for mount, v in values.items())
    return _listed({v for vs in values.values() for v in vs})


def _listed(values: set[str]) -> str:
    return ", ".join(sorted(values)) or "none"


_TERMS = (
    "Run",
    "Benchmark",
    "Phase",
    "Repeat",
    "Median",
    "Spread",
    "Hollow mark",
    "Caveat",
    "Attempt",
    "Campaign",
    "Busy client",
)
"""The glossary terms the compare page uses."""


def render_compare(runs: Sequence[ExplorerRun], summary: Summary) -> str:
    """Return the compare page as one HTML document that loads nothing. Its script
    reads the runs to compare from `?runs=<id>,<id>` and keeps the benchmark, part,
    metric, x axis, pinned values, and CDF x value in the URL, and `side=all` when
    Side by side shows every benchmark's rows, not only the Overlay's. The
    `CompareView` of `runs` and `summary` is embedded as JSON in the
    `<script type="application/json" id="compare-view">` element, and the page's
    text comes only from it or from constants. Raises `IoError` kind `io_error`
    as `chart_script` does."""
    data = embedded_json(
        compare_view(runs, summary).model_dump(mode="json") if runs else {}
    )
    script = chart_script("compare.js")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>PRISM compare</title><style>{STYLE}{_STYLE}{_CSS}</style></head>"
        '<body><header class="bar"><b id="name">PRISM compare</b>'
        '<nav><a href="graphs.html">Graphs</a><a href="index.html">All runs</a>'
        '<a href="glossary.html">Glossary</a>'
        '<a href="../evidence.html">Verdict and evidence</a></nav>'
        '<button id="copy" type="button">Copy link</button></header><main>'
        '<section id="side"><h2>Side by side</h2><p class="q">How does each '
        "workload's median compare between the runs?</p>"
        '<p class="note" id="side-note"></p><table id="side-rows"></table>'
        '<p class="note" id="side-ratio">Ratio is the second target\'s median over '
        "the first's, as <code>prism report</code> prints it. A colored ratio means "
        "the two min-to-max ranges do not overlap: blue below 1 and red above, "
        "darker at 2x or more. Gray means they overlap. A ratio with a confound, in "
        "the caption or its row, has no color.</p></section>"
        '<section id="overlay"><h2>Overlay</h2><p class="q">How does each run do '
        "along the x axis, with every other setting pinned?</p>"
        '<div class="pick" id="pickers"></div><div id="pins"></div>'
        '<p class="note" id="meaning"></p><p class="lede" id="title"></p>'
        '<div id="chart"></div>'
        '<p class="note">Color is the run, and the lines of one color differ in '
        "marker shape. "
        "Each mark is the median over repeats, and its whiskers run from the min to "
        "the max. A hollow mark has fewer than 3 repeats that hold its metric, "
        "degraded timing, work exhausted, raw side files incomplete, an agent "
        "at iteration cap, agent think not recorded, a kept defect, such as a "
        "verify mismatch of a replaced attempt, or an unsettled record. A busy "
        "client is listed as a caveat "
        "but leaves the mark solid.</p>"
        '<h3>Latency distribution</h3><div class="pick" id="cdf-pick"></div>'
        '<div id="cdf-chart"></div><p class="note" id="cdf-note"></p>'
        '<div id="cdf-table"></div><p class="note">Each line pools the latency '
        "histograms of every repeat and rank of its point at the chosen x value. A "
        "percentile reads as at most the largest latency of its histogram bucket, "
        "which is within 1/32 of the true value. In the histogram bucket with "
        "fio's open top bin, it reads at least 16.9 s.</p></section>"
        '<section id="numbers"><h2>Numbers</h2><p class="q">What did each run '
        'measure at each x value?</p><table id="rows"></table>'
        f"{term_links(_TERMS)}</section>"
        '<section id="details"><h2>Run details</h2><p class="q">What did each '
        'run measure, and with which build?</p><table id="facts"></table>'
        "</section></main>"
        f'<script type="application/json" id="compare-view">{data}</script>'
        f"<script>{script}</script></body></html>\n"
    )


_CSS = (
    "#chart svg,#cdf-chart svg{max-width:100%;height:auto}"
    "#chart text{font-size:11px;fill:var(--ink3)}"
    ".legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:12px;"
    "color:var(--ink2);margin:4px 0}"
)
