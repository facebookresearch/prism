# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The data of the graphs page's compare drawer: for each scoreboard headline cell,
its latency CDF reduced to at most 64 buckets, at most 600 interval points of one
repeat, and its recorded slow ops, as `chart_rules` drawer specs, so the offline
page stays small. A pin of any other cell links to its run page, or to the
compare page when two or more runs hold its benchmark."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, NamedTuple
from urllib.parse import urlencode

from pydantic import SerializerFunctionWrapHandler, model_serializer

from prism_bench.dashboard.catalog import left_out_text, metric_unit
from prism_bench.dashboard.chart_rules import (
    DrawerSpec,
    cdf_spec,
    latency_time_spec,
    pin_key,
    population,
    rate_time_spec,
    slow_ops_spec,
    time_allowed,
)
from prism_bench.dashboard.common import (
    FIO_LOG,
    OpMeaning,
    _View,
    drawn_repeat,
    fio_log,
    op_meaning,
    op_unit,
)
from prism_bench.dashboard.explorer import ExplorerCell, ExplorerRepeat, ExplorerRun
from prism_bench.record import IntervalRecord, Role
from prism_bench.scenarios.agent_profiles import MIX_CLASSES
from prism_bench.stats import budget_cdf, open_floor, pool_histograms
from prism_bench.summary import (
    EXPECTED_ERRNOS,
    Direction,
    RunRow,
    size_label,
)

INTERVAL_POINTS = 600
"""The most interval points the page embeds per repeat."""

SINGLE = "median repeat"
"""The cohort of a CDF drawn from the repeat that `value_repeat` picks."""


class PopulationKey(NamedTuple):
    """The drawer groups pins by this key."""

    scenario: str
    phase: str
    role: Role | None
    direction: Direction
    noun: str


class IntervalSlice(_View):
    """One repeat's intervals as the drawer draws them: the drawn width, a whole
    multiple of the record's `width_ns`, how many recorded intervals each point
    merges, each point's end in seconds since the phase start, its rate per
    second of the judged metric, and its latency p50 and p99, the largest of the
    merged intervals' values, None where every one is null."""

    width_ns: int
    merged: int
    elapsed_s: list[float]
    rate: list[float]
    latency_p50_ns: list[int | None]
    latency_p99_ns: list[int | None]


class SeriesData(_View):
    """The drawer charts of one headline cell and the cell's `system`.
    The drawer groups pins by `population_key` and labels each group's panels
    with `population`. `op_size` holds a size such as `64 MiB per op`, or `""`
    for an op without bytes. `cdf` uses the repeat that `value_repeat` picks.
    `pooled` uses all repeats. Each is None without a histogram.
    Rate and latency over time use the same repeat as `cdf`. They are None if
    `time_allowed` rejects the benchmark or the repeat has no intervals. `slow`
    holds the recorded slow ops but those whose errno `EXPECTED_ERRNOS` names for
    the phase, None when fio timed it. `slow_note` names the slow ops that `slow`
    leaves out, as the cell's system, a colon, and `left_out_text`, and the page's
    JSON leaves it out when it is `""`. `cdf_note` and `time_note` say why their
    charts have no line and are `""` when their charts have a line. `classes` holds a
    pooled CDF over the repeats for each of the cell's `tool_classes` with a
    histogram. It is a list in `MIX_CLASSES` order because the page's JSON sorts
    object keys. A fio cell uses `FIO_LOG` for its rate over time. The log covers
    both directions of the phase. A fio cell has no latency over time."""

    system: str
    population: str
    population_key: PopulationKey
    op_size: str
    cdf: DrawerSpec | None
    pooled: DrawerSpec | None
    rate: DrawerSpec | None
    latency_p50: DrawerSpec | None
    latency_p99: DrawerSpec | None
    slow: DrawerSpec | None
    cdf_note: str
    time_note: str
    slow_note: str = ""
    classes: list[tuple[str, DrawerSpec]]

    @model_serializer(mode="wrap")
    def _without_empty_slow_note(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        """Leave out `slow_note` when `slow` leaves out no slow op, so every other
        series entry keeps its keys."""
        doc: dict[str, Any] = handler(self)
        if not self.slow_note:
            doc.pop("slow_note", None)
        return doc


def value_repeat(cell: ExplorerCell) -> int:
    """Return the index of the repeat of `cell` that `drawn_repeat` picks, in
    repeat number and record ID order. Raises ValueError when no repeat has the
    cell's value, which only a bug in the summary can cause."""
    return drawn_repeat(cell.summary, [r.summary for r in cell.repeats])


def pooled_cdf(
    repeats: Sequence[ExplorerRepeat],
) -> tuple[list[tuple[int, int]], int | None]:
    """Return the `budget_cdf` of the summed repeat histograms, empty when none
    were recorded, and the first open floor among the repeats with histograms,
    or None. Raises nothing."""
    hists = [
        (h.counts, r.latency.open_from_ns)
        for r in repeats
        if (h := r.latency.histogram) is not None
    ]
    edge = next((edge for _, edge in hists if edge is not None), None)
    floor = open_floor(edge)
    pooled = pool_histograms(counts for counts, _ in hists)
    return budget_cdf(pooled, open_floor=floor), floor


def budget_intervals(
    record: IntervalRecord,
    wall_ns: int,
    metric: str,
    points: int = INTERVAL_POINTS,
) -> IntervalSlice:
    """Return the full intervals of `record`, a phase of `wall_ns`, at most
    `points` of them: every interval but a last one shorter than `width_ns`, each
    point the rate of `metric` (`throughput_bps` or `ops_per_s`). When more
    remain, each run of k adjacent intervals merges into one k times as wide, for
    the smallest whole k that fits, and a last run shorter than k is left out.
    Raises nothing."""
    width = record.width_ns
    full = (
        len(record.ops) if wall_ns >= len(record.ops) * width else len(record.ops) - 1
    )
    k = max(1, -(-full // points))
    values = record.bytes if metric == "throughput_bps" else record.ops
    runs = range(0, full - full % k, k)

    def most(xs: list[int | None]) -> int | None:
        kept = [x for x in xs if x is not None]
        return max(kept) if kept else None

    return IntervalSlice(
        width_ns=width * k,
        merged=k,
        elapsed_s=[(i + k) * width / 10**9 for i in runs],
        rate=[sum(values[i : i + k]) * 10**9 / (width * k) for i in runs],
        latency_p50_ns=[most(record.latency_p50_ns[i : i + k]) for i in runs],
        latency_p99_ns=[most(record.latency_p99_ns[i : i + k]) for i in runs],
    )


def series_data(
    runs: Sequence[ExplorerRun], keys: Collection[str]
) -> dict[str, SeriesData]:
    """Return the `SeriesData` of each cell of `runs` whose `pin_key` is in `keys`,
    the headline cells, keyed by it. Raises nothing."""
    out: dict[str, SeriesData] = {}
    for run in runs:
        records = {r.summary.run_id: r.summary for r in run.records}
        for c in run.cells:
            key = pin_key(c.summary)
            if key in keys and key not in out:
                out[key] = _series(c, records)
    return out


def full_data_link(
    runs: Sequence[str], benchmark: str, part: str, params: Mapping[str, str]
) -> str:
    """Return the query of the page that holds `benchmark`'s `part` over `runs`
    with each of `params` picked. One run gives its run page, with each param as
    a filter, `f.<param>`, where each target of the run is its own series. Two or
    more runs give the compare page, with each param pinned, `pin.<param>`.
    Raises nothing."""
    if len(runs) == 1:
        picks = {f"f.{k}": v for k, v in params.items()}
        query = urlencode({"run": runs[0], "b": benchmark, "p": part, **picks})
        return f"run.html?{query}"
    pins = {f"pin.{k}": v for k, v in params.items()}
    query = urlencode(
        {"runs": ",".join(runs), "b": benchmark, "p": part, **pins}, safe=","
    )
    return f"compare.html?{query}"


def _population(
    cell: ExplorerCell, rep: ExplorerRepeat, meaning: OpMeaning
) -> tuple[PopulationKey, str]:
    """Return the cell's `PopulationKey` and the size of its op in drawn repeat
    `rep`. The size is `""` for an op without bytes. The key's noun is the noun
    `population` gives for the recorded op `meaning`, or `per <size> request`
    for a fio request. A fio request and a whole-file read, or a paced scan and
    a checkpoint save, never share an axis (rule 17). Two fio sections with the
    same name and different request sizes also use separate axes. The key omits
    the pass of a neighbor job because its passes time the same op.
    Raises nothing."""
    row = cell.summary
    noun = population(
        row.scenario, cell.params.get("scan_rate") is not None, meaning.synchronized
    )
    done = rep.summary
    size = size_label(done.bytes / done.ops) if done.bytes and done.ops else ""
    fio = row.scenario == "fio.job"
    if fio and size:
        noun = f"per {size} request"
    key = PopulationKey(row.scenario, row.phase, row.role, row.direction, noun)
    return key, f"{size} per {'request' if fio else 'op'}" if size else ""


def _series(cell: ExplorerCell, records: Mapping[str, RunRow]) -> SeriesData:
    """Return the drawer charts of `cell`, whose records' rows `records` holds by
    run id."""
    row = cell.summary
    meaning = op_meaning(
        (row.phase, r.workload if r.scenario == row.scenario else None)
        for r in (records[rep.summary.run_id] for rep in cell.repeats)
    )
    reps = cell.repeats
    rep = reps[value_repeat(cell)]
    hist = rep.latency.histogram
    floor = open_floor(rep.latency.open_from_ns)
    pooled, pooled_floor = pooled_cdf(reps)
    cdf_note = (
        f"{row.target_label}: no latency histogram in these records"
        if hist is None
        else ""
    )
    time_note = ""
    rate = p50 = p99 = None
    if row.scenario == "fio.job":
        seconds, why = fio_log(
            rep.bytes_per_s, rep.throughput_steady_gap, rep.summary.wall_ns
        )
        time_note = (
            f"{row.target_label}: fio timed this phase, so it has no 100 ms series"
        )
        if why:
            time_note += f". {why}"
        if seconds:
            both = "The log holds both directions of the section."
            rate = rate_time_spec(
                [float(k) for k in range(1, len(seconds) + 1)],
                seconds,
                10**9,
                metric_unit("throughput_bps"),
                title=FIO_LOG,
                caption="" if row.direction == "all" else both,
            )
    elif not time_allowed(row.scenario):
        time_note = (
            f"Rate and latency over time are not drawn: TIME is disabled for "
            f"{row.scenario}, as for every checkpoint and workflow benchmark"
        )
    elif rep.intervals is None:
        time_note = f"{row.target_label}: no intervals in these records"
    else:
        sl = budget_intervals(rep.intervals, rep.summary.wall_ns, row.rate_metric)
        unit = metric_unit(row.rate_metric, op_unit(row.scenario, row.phase, meaning))
        rate = rate_time_spec(sl.elapsed_s, sl.rate, sl.width_ns, unit)
        p50 = latency_time_spec(
            sl.elapsed_s, sl.latency_p50_ns, sl.width_ns, "p50", sl.merged
        )
        p99 = latency_time_spec(
            sl.elapsed_s, sl.latency_p99_ns, sl.width_ns, "p99", sl.merged
        )
    slow = None
    slow_note = ""
    if rep.summary.latency_method != "fio_histogram":
        t0 = rep.started_at
        expected = EXPECTED_ERRNOS.get((row.scenario, row.phase), frozenset())
        slow_ops = rep.slow_ops or []
        kept = [s for s in slow_ops if s.errno not in expected]
        slow = slow_ops_spec(
            [((s.started_at - t0).total_seconds(), s.latency_ns) for s in kept]
        )
        if note := left_out_text(row.scenario, row.phase, len(slow_ops) - len(kept)):
            slow_note = f"{row.target_label}: {note}"
    n = sum(r.latency.histogram is not None for r in reps)
    population_key, op_size = _population(cell, rep, meaning)
    words = (
        population_key.scenario,
        population_key.phase,
        population_key.role,
        population_key.direction,
    )
    caption = " ".join(w for w in words if w and w != "all")
    return SeriesData(
        system=row.target_label,
        population=f"{caption} · {population_key.noun}",
        population_key=population_key,
        op_size=op_size,
        cdf=None
        if hist is None
        else cdf_spec(
            budget_cdf(hist.counts, open_floor=floor), SINGLE, open_floor_ns=floor
        ),
        pooled=cdf_spec(pooled, f"pooled {n} repeats", open_floor_ns=pooled_floor)
        if pooled
        else None,
        rate=rate,
        latency_p50=p50,
        latency_p99=p99,
        slow=slow,
        cdf_note=cdf_note,
        time_note=time_note,
        slow_note=slow_note,
        classes=[
            (cls, cdf_spec(t.cdf, f"pooled {row.repeats} repeats"))
            for cls in MIX_CLASSES
            if (t := (row.tool_classes or {}).get(cls)) and t.cdf
        ],
    )
