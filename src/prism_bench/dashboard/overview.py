# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The Overview of the graphs page: the placements, the verdict band, the KPI
tiles, the scoreboard rows with the cells that the comparison rule,
`charts.rowView`, lets the page shade, and the rail. The page's script ranks
those cells and words a pair's lead with the one overlap rule of chart.js,
`charts.leadGroups`."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from functools import partial
from itertools import combinations
from math import log2
from typing import Any, Literal, NamedTuple

from pydantic import Field

from prism_bench.dashboard.catalog import (
    FEATURED,
    HEADLINE,
    METRIC_DEFS,
    RAIL_FAMILIES,
    ChartMetric,
    Headline,
    metric_unit,
)
from prism_bench.dashboard.chart_rules import (
    _VERSION,
    Cell,
    LeadGrid,
    Part,
    System,
    _cost_value,
    _held_text,
    _point,
    _run_values,
    _value,
    _variant_param,
    _varying,
    _version,
    cellless_runs,
    failure_reason,
    floor_text,
    headline_metric,
    holds,
    lead_grids,
    meaning_of,
    missing_reasons,
    moved,
    parts_of_cells,
    phase_run_order,
    pick_cells,
    pin_key,
    reason_sets,
    recordless_jobs,
    texts,
    without_cell,
)
from prism_bench.dashboard.common import (
    CHECK_GLYPHS,
    READ_PATTERNS,
    CheckGlyph,
    CheckVerdict,
    _count,
    _num,
    _View,
    attempt_keys,
    attempt_words,
    capacity_sweeps,
    check_verdict,
    dur,
    has_plan,
    headline_reads,
    op_unit,
)
from prism_bench.dashboard.page import TIERS
from prism_bench.summary import (
    LOCAL_FS,
    AgentCostRow,
    AgentScalingRow,
    Aggregate,
    CapacitySurfaceRow,
    CellRow,
    ComparisonRow,
    FrontierKind,
    GateState,
    RunRow,
    SemanticsRow,
    Summary,
    cell_costs,
    control_placement,
    cost_flags,
    criteria_outcome,
    defect_tests,
    group_key,
    hazard_line,
    job_scenarios,
    more_placements,
    mount_option_keys,
    node_local_label,
    param_label,
    promise_rows,
    rate_confounds,
    shared_scope,
    side_confounds,
    target_identity,
)
from prism_bench.units import signed_duration

Strip = Literal["solid", "hollow", "floor", "none", "failed", "skipped", "sweep"]
Outcome = Literal["failed", "skipped", "missing"]

Pairs = Mapping[tuple[frozenset[str], str], list[str]]
"""The `confounds` of each `cell_pairs` row of a summary, by its two cells and
its phase."""

_CAPPED = frozenset({"workflow.python_import"})
"""The benchmarks whose rows rank no system, because their op also times the
Python interpreter's start, which the record does not separate from the
filesystem's share."""


class Placement(_View):
    """One ranks and nodes pair of the cells, labelled such as `8r·2n`."""

    ranks: int
    nodes: int
    label: str


class CheckSummary(_View):
    """What the `semantics` rows of a benchmark say: the `CHECK_GLYPHS` glyph of
    their `check_verdict` state, and the cell's line of the outcome over the
    checked events of the property that `_deciding` finds decides it:
    violations, with the timeouts beside them when both occur, else the
    timeouts, read `timed out`, such as `0 / 167k ✓`, `2 / 54k ✕`, `2 / 60 !
    timed out`, `2 / 1k ✕ · 1 timed out`, or `not checked`. The
    violations split as `check_counts` splits them, joined by ` · `: for rows
    that count their calls, the misses of the call with the most over that
    call's count, such as `150 / 1.5M stat ✕`, then the other violations over
    the whole reads; for rows that do not, violations over checked. `detail`
    gives, one line per property whose rows decide the glyph, the property and
    its counts as `CheckVerdict.counts` words them, every syscall's misses and
    calls for rows that count their calls, such as `atomic_replace: stat ENOENT
    180 in 1,500,000 calls (120 per 1M); open ENOENT 0 in 400,000 calls`, empty
    when every check held or checked nothing. `property` names the property whose
    violations the line counts, "" when it counts none. When the cell's variant
    is given and none of the records behind a broken or inconclusive line holds
    it, `where` is a tuple of the distinct `<param> <value>` words, such as
    `share tree`, for the values that differ in each of those variants. The line
    and `detail` then count only records of those variants. Otherwise `where`
    is empty."""

    glyph: CheckGlyph
    text: str
    detail: str = ""
    property: str = ""
    where: tuple[str, ...] = ()


class Near(_View):
    """The cell of one system and row at the nearest other placement that holds
    its value or a broken promise, for a system without a record at the shown
    placement: the placement, the value, whether it is hollow, and its checks
    when it broke a promise. The nearest placement is the one fewest doublings
    of ranks and of nodes away, the larger on a tie."""

    place: str
    value: str | None
    hollow: bool
    check: CheckSummary | None


class ScoreCell(_View):
    """One system's cell of a scoreboard row at one placement: its `pin_key`,
    None without a cell, the median in the row's unit, None without a value, the
    readout of its min to max and repeats, whether it is hollow, whether the cell
    exists with its headline percentile under the floor, why it has no value
    (such as `p99 n/a · 8 ops · max 3.1 ms` or `no record`), its checks, or those
    of every part and variant of the system at the placement when one of them
    broke a promise, whether it broke a promise, its coverage strip, one state
    per placement, and the headline's median, min, and max, None without a value.
    `near` is its `Near` cell when no part or variant has a record or missing
    plan job here. `unreplicated` says why a cell with a value does not
    replicate, as `_unreplicated` words it, None when it does or has no value.
    In a row read by `agent_cost`, `control` marks a node-local cell, which reads
    `control ·` and its own step p50 and is never ranked or shaded,
    `line` is the short frontier and peak rate of the
    cell's agents sweep, None outside one, and `line_tip` the same with the
    frontier's full text, its tooltip. `defect` joins the `defects` of its cell
    when no broken or inconclusive check already makes it critical, as
    `_marks` decides. `scope` is the `scope` of the cell's summary row for its
    value, as `shared_scope` words it for the row's metric, empty without a value
    or a scope."""

    system: str
    pin: str | None
    value: str | None
    tip: str
    hollow: bool
    floor: bool
    reason: str | None
    check: CheckSummary | None
    critical: bool
    strip: list[Strip]
    agg: Aggregate | None
    near: Near | None = None
    unreplicated: str | None = None
    control: bool = False
    line: str | None = None
    line_tip: str | None = None
    defect: str | None = None
    scope: str = ""


class PairView(_View):
    """What divides the cells of two systems of one row, solid or hollow: the
    confounds outside target identity of the `comparisons` row that joins them,
    else `_pair_confounds`, and the params in which the two cells differ, which
    are also among the confounds."""

    confounds: list[str]
    moved: list[str]


class ScoreRow(_View):
    """One scoreboard row at one placement: the benchmark, its family, the label
    of its metric, unit, and direction, one cell per system, the clean set of
    its cells, a `PairView` per pair of systems with a cell, keyed first by the
    earlier system's name in cell order, then by the later one's, whether the
    row may rank systems, as its `HEADLINE` row says (`Headline.ranks_systems`),
    whether `_CAPPED` keeps it from ranking any, whether lower is better, the
    variant rows, the key of the card whose opening `Selection` this row is,
    "" for a variant row, and its `Headline.why`, which the label's tooltip gives.
    The page reads `variant_words` for the variant's label and chips.
    `_card_selections` and `_with_near` match variant rows by `variant_key`, the
    part and held values, with the scenario version when the headline cells
    hold two or more versions. The page's JSON leaves out `variant_key`.
    The page's script ranks any set of shown systems from these by
    `charts.rowView` in `chart.js`, the comparison rule, so the page holds a
    number of pairs that grows with the square of the systems, not a view per
    set of them. A row read by `agent_cost` is the row of its `level` of
    agents per node, None for the row of none, as `_at_level` picks it for
    every system, and holds in `levels` the row of none and then the row of
    each level, lowest first, from which `charts.atLevel` picks the shown
    systems' row."""

    benchmark: str
    family: str
    label: str
    variant_words: tuple[str, ...] = ()
    variant_key: tuple[str, tuple[tuple[str, str], ...]] | None = Field(
        default=None, exclude=True
    )
    cells: list[ScoreCell]
    clean: list[str]
    pairs: dict[str, dict[str, PairView]]
    ranks_systems: bool
    capped: bool = False
    lower: bool
    variants: list[ScoreRow]
    stand_in: bool = False
    card: str = ""
    why: str = ""
    level: float | None = None
    levels: list[ScoreRow]


class Selection(_View):
    """What one card shows at one placement and one set of held values, the one
    choice that its claim, answer tiles, coverage, and pins all read, and
    the scoreboard and rail too where the card holds the scoreboard row: the
    placement label `place`, the held values, without a param whose value differs
    between the selected cells, the row of the selected cells, which ranks systems
    only when they are a scoreboard variant, and the chart of the card that draws
    them, 0 for the lead, else 1 plus its index among the support charts."""

    place: str
    held: dict[str, str]
    row: ScoreRow
    panel: int


class CardRef(NamedTuple):
    """What `overview` needs of one card of the graphs page to resolve its
    selections: its benchmark, its key, `<benchmark>:<part>`, the `pin_key` of
    each of its cells, the params any of its charts holds other than `scale`,
    `GraphPart.held`, and the pins that each of its charts draws, the lead's
    first."""

    benchmark: str
    key: str
    pins: frozenset[str]
    held: tuple[str, ...]
    drawn: tuple[frozenset[str], ...]


class Kpi(_View):
    """One KPI tile: its id, title, `numerator / denominator` text, None for a
    tile of lines, caption, status, None for a count with no status, the
    benchmarks that clicking it keeps on the scoreboard, a second caption line,
    "" for none, its lines, one per system, which a tile of lines shows in place
    of its text, and its notes, which only its tooltip shows."""

    id: Literal[
        "posix",
        "clean",
        "findings",
        "coverage",
        "frontier",
        "cost",
        "hazards",
    ]
    title: str
    value: str | None
    caption: str
    state: GateState | None
    rows: list[str]
    note: str = ""
    lines: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class VerdictBand(_View):
    """The verdict word, its sentences joined by `. `, None without one, and each
    gate tier's state. `scope` is the suffix of the word and tier states with
    two or more placements, empty otherwise."""

    word: str
    sentence: str | None
    tiers: list[tuple[str, GateState]]
    scope: str


class RailRow(_View):
    """One benchmark of the rail: its family, the systems with a headline cell at
    any placement, one dot per system at each placement (`●` solid, `◐` hollow,
    `◌` a cell whose headline percentile is under its floor, `×` failed or `⊘`
    skipped in the headline variant, `○` otherwise without a cell), by
    placement each system without a headline value and why, its floor text, a
    failed or skipped record's `missing_reasons`, or `no record`, and its check
    glyph, `—` without `semantics` rows. `recorded` names the systems with a
    record or missing job of any part or variant anywhere. `outcomes` gives
    each placement's pairs of kind and reason, by system: `failed` and
    `skipped` from the selected records' statuses, `missing` from jobs that
    left no record, across all parts and variants. The reason names any
    values that differ from the headline variant, then the reason and the
    `attempt_words` of the attempts that `attempt_keys` finds for the records
    and jobs that give the reason on that target."""

    name: str
    family: str
    systems: list[str]
    dots: dict[str, list[str]]
    reasons: dict[str, dict[str, str]]
    check: str
    recorded: list[str]
    outcomes: dict[str, dict[str, list[tuple[Outcome, str]]]]


class Overview(_View):
    """The Overview of a report: its placements and the default one, the featured
    benchmarks, the rail, the harness controls line, per placement label the scoreboard
    rows, the systems that take a scoreboard column (`_present`), the KPI tiles,
    and the verdict band, the suffix of the scoreboard's line naming benchmarks
    with no record, the verdict band's hazard line, the agent KPI tiles, the lead
    map grids, and by card key the card's `Selection`s, keyed by `selection_key`,
    and by placement label the key of the one the card opens on. `landing` is the
    view the page opens on, as `_landing` picks it."""

    placements: list[Placement]
    default: str
    landing: Literal["overview", "board"]
    featured: list[str]
    rail: list[RailRow]
    controls: str
    boards: dict[str, list[ScoreRow]]
    present: dict[str, list[str]]
    unrun_suffix: str
    kpis: dict[str, list[Kpi]]
    verdicts: dict[str, VerdictBand]
    band_hazards: str | None
    agent_kpis: list[Kpi]
    lead_maps: list[LeadGrid]
    selections: dict[str, dict[str, Selection]]
    opens: dict[str, dict[str, str]]


def selection_key(place: str, held: Mapping[str, str]) -> str:
    """Return a JSON array of the placement label and the held name-value pairs
    in name order. For example, `["4r·1n",[]]` or
    `["4r·1n",[["files_per_rank","32"]]]`. Raises nothing."""
    return json.dumps(
        (place, sorted(held.items())), ensure_ascii=False, separators=(",", ":")
    )


def placements(cells: Sequence[Cell], runs: Sequence[RunRow] = ()) -> list[Placement]:
    """Return the distinct ranks and nodes pairs of `cells`, and of the selected
    records of `runs` that give no cell, by ranks, then nodes. A failed or
    skipped record, or a node sweep, has no cell, so its placement is where a
    page states why, as `missing_reasons` words it, instead of reading it as no
    record. Raises nothing."""
    pairs = sorted(
        {(c.row.world_size, c.row.num_nodes) for c in cells}
        | {
            (r.world_size, r.num_nodes)
            for r in runs
            if without_cell(r) and r.scenario in HEADLINE
        }
    )
    return [Placement(ranks=r, nodes=n, label=f"{r}r·{n}n") for r, n in pairs]


def default_placement(
    found: Sequence[Placement],
    shared: Mapping[str, int],
    held: Collection[str],
) -> Placement:
    """Return the placement of `found` with the most headline cells, as `shared`
    counts them by label, on a tie one whose label `held` lists, a placement
    that holds a cell, over one that only records without a cell give, then
    the larger. The caller counts, over the ranked benchmarks, the
    systems with a headline cell at each placement. `found` is not empty, in
    `placements` order. Raises nothing."""
    best = max(
        range(len(found)),
        key=lambda i: (shared.get(found[i].label, 0), found[i].label in held, i),
    )
    return found[best]


def _present(
    summary: Summary,
    cells: Sequence[Cell],
    names: Sequence[str],
    rows: Sequence[ScoreRow],
    p: Placement,
) -> list[str]:
    """Return, in `names` order, the systems with a record or missing plan job of
    some benchmark at `p`, as `placements` places them: a cell of `cells` there,
    a selected failed, skipped, or node sweep record there, or a plan job of its
    ranks that left no record. A system whose cell of `rows` holds a broken or
    inconclusive check counts too, since an attempt that a retry superseded
    leaves that check there without a record. Raises nothing."""
    at = (p.ranks, p.nodes)
    found = {
        c.row.target_label for c in cells if (c.row.world_size, c.row.num_nodes) == at
    }
    found |= {
        r.target_label
        for r in summary.runs
        if without_cell(r)
        and r.scenario in HEADLINE
        and (r.world_size, r.num_nodes) == at
    }
    found |= {
        m["target"]
        for name in HEADLINE
        for m in recordless_jobs(summary, name, p.label)
    }
    found |= {
        c.system
        for row in rows
        for c in row.cells
        if c.check is not None and c.check.glyph in _FAILS_GATE
    }
    return [n for n in names if n in found]


def check_summary(
    summary: Summary,
    benchmark: str,
    system: str | None = None,
    placement: Placement | None = None,
    cell: str | None = None,
    variant: Mapping[str, str] | None = None,
) -> CheckSummary | None:
    """Return the `CheckSummary` of the `semantics` rows of every record of
    `benchmark`, superseded and failed attempts included, as the findings count
    them, on `system`, at `placement`, and of `cell` when given, or None
    without rows, judged by `check_verdict` as the check matrix judges a cell.
    Its line never counts a timeout as a violation. With `variant`, the
    `param_label` of each variant param of a cell and its version word under
    `_VERSION` when held, if no record of a promised row behind a broken or
    inconclusive line holds `variant`, its `where` names the values that those
    records hold in place of `variant`'s, with the bare word for a version,
    and its line and `detail` count only the records that differ from `variant`
    as one of them does. Raises nothing."""
    rows = [
        s
        for s in summary.semantics
        if s.scenario == benchmark
        and system in (None, s.target_label)
        and cell in (None, s.cell)
        and (
            placement is None
            or (s.world_size, s.num_nodes) == (placement.ranks, placement.nodes)
        )
    ]
    if not rows:
        return None
    whole = check_verdict(rows)
    glyph = CHECK_GLYPHS[whole.state]
    if whole.state == "unchecked":
        return CheckSummary(glyph=glyph, text="not checked")
    prop, v = _deciding([r for r in rows if r.promised == whole.promised], whole.state)
    where: tuple[str, ...] = ()
    if variant is not None and whole.state in ("broken", "inconclusive"):
        ids = {r.run_id for r in rows}
        differs = {
            r.run_id: _differs(
                {**r.params, _VERSION: _version(r.scenario_version)}, variant
            )
            for r in summary.runs
            if r.run_id in ids
        }
        named = {
            differs[r.run_id]
            for r in rows
            if r.property == prop
            and r.promised
            and (r.violations if whole.state == "broken" else r.timed_out)
        }
        if () not in named:
            rows = [r for r in rows if differs[r.run_id] in named]
            v = check_verdict([r for r in rows if r.property == prop and r.promised])
            where = tuple(dict.fromkeys(w for d in sorted(named) for w in d))
    detail = _check_detail(rows, whole.state)
    if not v.violations:
        timed = " timed out" if v.timed_out else ""
        of = f"/ {_si(v.checked)} {glyph}"
        return CheckSummary(
            glyph=glyph,
            text=f"{_si(v.timed_out)} {of}{timed}",
            detail=detail,
            where=where,
        )
    s = v.split
    parts = []
    if missed := sum(s.misses.values()):
        top = max(s.calls, key=lambda c: (s.misses.get(f"{c} ENOENT", 0), c))
        top_missed = s.misses.get(f"{top} ENOENT", 0)
        parts.append(f"{_si(top_missed)} / {_si(s.calls[top])} {top}")
    if s.violated > missed:
        parts.append(f"{_si(s.violated - missed)} / {_si(s.judged - missed)}")
    if s.violations:
        parts.append(f"{_si(s.violations)} / {_si(s.checked)}")
    more = f" · {_si(v.timed_out)} timed out" if v.timed_out else ""
    return CheckSummary(
        glyph=glyph,
        text=f"{' · '.join(parts)} {glyph}{more}",
        detail=detail,
        property=prop,
        where=where,
    )


def _differs(params: Mapping[str, Any], variant: Mapping[str, str]) -> tuple[str, ...]:
    """Return each value of a param of `variant` that `params`, a record's, hold
    in place of `variant`'s, as `<param> <value>` or the bare version word for
    `_VERSION`, in the order of `variant`, empty when they hold `variant`."""
    words = []
    for k, want in variant.items():
        if not holds(params, {k: want}):
            value = param_label(k, params.get(k))
            words.append(value if k == _VERSION else f"{k} {value}")
    return tuple(words)


def _deciding(rows: Sequence[SemanticsRow], state: str) -> tuple[str, CheckVerdict]:
    """Return the property that decides `state` among `rows`, the rows that
    decide a cell's verdict, with its `check_verdict`: of the properties whose
    own verdict is `state`, the one with the most violations, then timeouts,
    then checks, so a line counts one property's checks once. Raises
    nothing."""
    verdicts = [
        (prop, v)
        for prop in sorted({r.property for r in rows})
        if (v := check_verdict([r for r in rows if r.property == prop])).state == state
    ]
    return max(verdicts, key=lambda p: (p[1].violations, p[1].timed_out, p[1].checked))


def _check_detail(rows: Sequence[SemanticsRow], state: str) -> str:
    """Return one line per property of `rows` whose own `check_verdict` is
    `state`, other than `held`, as `<property>: <counts>`, with `, <n> timed
    out` when its checks timed out, in property order."""
    if state == "held":
        return ""
    lines = []
    for prop in sorted({r.property for r in rows}):
        v = check_verdict([r for r in rows if r.property == prop])
        if v.state == state:
            more = f", {v.timed_out:,} timed out" if v.timed_out else ""
            lines.append(f"{prop}: {v.counts()}{more}")
    return "\n".join(lines)


_GLYPH_ORDER = tuple(CHECK_GLYPHS.values())
"""The check glyphs from worst to best, the order a row's or a rail's glyph
takes the worst of its cells' by."""

_FAILS_GATE = frozenset({CHECK_GLYPHS["broken"], CHECK_GLYPHS["inconclusive"]})
"""The check glyphs that fail the `POSIX promises held` gate, so their cell is
critical and never ranked."""


class _Cell:
    """A system's headline value of one row at one placement, with its cell,
    solid when its cell is and `cost` holds no `cost_flags`, `cost` being the
    `agent_cost` row whose difference from node-local the value is, or None."""

    def __init__(
        self, cell: Cell, value: Aggregate, cost: AgentCostRow | None = None
    ) -> None:
        self.cell = cell
        self.value = value
        point = _point(cell, None, (value.median, value.min, value.max))
        self.solid = not point.hollow and (cost is None or not cost_flags(cost))


def _landing(
    runs: Sequence[RunRow], names: Collection[str]
) -> Literal["overview", "board"]:
    """Return `board` when exactly one of `names` is shared, a system with a run
    whose filesystem types are not all in `LOCAL_FS`, so a report of one shared
    system beside any node-local ones opens on its node trends, else `overview`.
    Raises nothing."""
    shared = {
        r.target_label
        for r in runs
        if r.target_label in names and not LOCAL_FS.issuperset(r.fs_type.split(","))
    }
    return "board" if len(shared) == 1 else "overview"


def overview(
    summary: Summary,
    systems: Sequence[System],
    found: Mapping[str, dict[str, Part]],
    cards: Sequence[CardRef],
) -> Overview:
    """Return the `Overview` of `summary` and its benchmark parts in `found`,
    for `systems` in slot order, with the selections of `cards`. Each benchmark's headline
    cell is the `HEADLINE` part and held values, among the cells' categorical
    and variant params; a held param that does not vary picks nothing. Every
    other value of those params is a variant row. When the headline cells hold
    two or more scenario versions, each version has its own rows, in the
    order of `_variants`. At each placement, a system's
    cell of a row has the values of the other varying params that the most
    systems share. Raises nothing."""
    names = [s.name for s in systems]
    every = [c for parts in found.values() for p in parts.values() for c in p.cells]
    places = placements(every, summary.runs)
    scope = " · all placements" if len(places) > 1 else ""
    planned = any(
        g.gate == "plan jobs have an ok record" and g.total for g in summary.gates
    )
    order = phase_run_order(summary)
    variants = {name: _variants(name, found.get(name, {}), order) for name in HEADLINE}
    benchmark_cells = {name: parts_of_cells(found, name) for name in HEADLINE}
    rail = {
        name: _rail(summary, name, variants[name], benchmark_cells[name], names, places)
        for name in HEADLINE
    }
    shared: dict[str, int] = {}
    for p in places:
        shared[p.label] = sum(
            len({n for x in v for n in _at(x.cells, p)})
            for name, v in variants.items()
            if HEADLINE[name].ranked
        )
    held = {f"{c.row.world_size}r·{c.row.num_nodes}n" for c in every}
    default = default_placement(places, shared, held) if places else None
    boards: dict[str, list[ScoreRow]] = {}
    kpis: dict[str, list[Kpi]] = {}
    verdicts: dict[str, VerdictBand] = {}
    judged = rate_confounds(summary)
    cell_pairs: Pairs = {
        (frozenset((r.baseline_cell, r.target_cell)), r.phase): r.confounds
        for r in summary.cell_pairs
    }
    for p in places:
        rows = []
        for name in HEADLINE:
            if not HEADLINE[name].ranked:
                continue
            if not variants[name]:
                rows.append(_empty_row(summary, name, names, p, places))
                continue
            build = _cost_row if _by_cost(name, variants[name][0]) else _row
            here = _cells_at(benchmark_cells[name], p)
            outcomes = reason_sets(summary, name, p.label)
            built = [
                build(
                    summary,
                    cell_pairs,
                    name,
                    v,
                    names,
                    p,
                    places,
                    _elsewhere(summary, name, v, p, here, outcomes),
                )
                for v in variants[name]
            ]
            rows.append(_lead_row(built))
        boards[p.label] = rows
    boards = _with_near(boards, places)
    selections: dict[str, dict[str, Selection]] = {}
    opens: dict[str, dict[str, str]] = {}
    for card in cards:
        selections[card.key], opens[card.key] = _card_selections(
            summary,
            cell_pairs,
            card,
            found,
            variants[card.benchmark],
            names,
            places,
            boards,
        )
    for p in places:
        boards[p.label] = [
            _with_card(r, selections, opens, p.label) for r in boards[p.label]
        ]
        kpis[p.label] = _kpis(summary, boards[p.label], judged, scope, planned)
        verdicts[p.label] = _verdict(summary, p, scope)
    ordered = sorted(
        rail.values(), key=lambda r: [f for f, _ in RAIL_FAMILIES].index(r.family)
    )
    return Overview(
        placements=places,
        default=default.label if default else "",
        landing=_landing(summary.runs, names),
        featured=list(FEATURED),
        rail=ordered,
        controls=_controls(summary, ordered, names) + scope,
        boards=boards,
        present={
            p.label: _present(summary, every, names, boards[p.label], p) for p in places
        },
        unrun_suffix=(
            ""
            if has_plan(summary) or summary.campaigns
            else ". No plan was given, so the cause is unknown."
        ),
        kpis=kpis,
        verdicts=verdicts,
        band_hazards=_band_hazards(summary),
        agent_kpis=_agent_kpis(summary, names, scope),
        lead_maps=lead_grids(summary.lead_map, summary.runs),
        selections=selections,
        opens=opens,
    )


def _pins(row: ScoreRow) -> frozenset[str]:
    return frozenset(c.pin for c in row.cells if c.pin is not None)


def _card_selections(
    summary: Summary,
    cell_pairs: Pairs,
    card: CardRef,
    found: Mapping[str, Mapping[str, Part]],
    variants: Sequence[Variant],
    names: Sequence[str],
    places: Sequence[Placement],
    boards: Mapping[str, Sequence[ScoreRow]],
) -> tuple[dict[str, Selection], dict[str, str]]:
    """Return the selections of `card`, keyed by `selection_key`, and by
    placement label the key of the one it opens on. At each placement the card
    opens on its cells that the scoreboard row would pick, and every other held
    value of its cells there has a selection too, as does each value of one held
    param with the others free. The variant is the scoreboard
    row's where the card holds it, else the headline variant of the card unless
    fewer than 2 systems have its value and another has more. A card that holds
    no scoreboard variant, such as a phase other than the headline's, selects
    its own cells, ranking no system and keeping the confounds of each view and
    the reasons of its part's variant, and so does a benchmark whose scoreboard
    row reads differences from node-local."""
    members = [c for p in found.get(card.benchmark, {}).values() for c in p.cells]
    cells = [c for c in members if pin_key(c.row) in card.pins]
    mine = [
        v._replace(cells=kept)
        for v in variants
        if (kept := [c for c in v.cells if pin_key(c.row) in card.pins])
    ]
    # A card's cells of a benchmark whose scoreboard reads differences from
    # node-local rank nothing.
    ranks_systems = bool(mine) and not _by_cost(card.benchmark, mine[0])
    if not mine:
        part = next(
            (
                p
                for p in found.get(card.benchmark, {}).values()
                if any(pin_key(c.row) in card.pins for c in p.cells)
            ),
            None,
        )
        mine = [Variant(cells, {} if part is None else texts(part.variant))]
    by_pin = {pin_key(c.row): c for c in cells}
    out: dict[str, Selection] = {}
    opens: dict[str, str] = {}
    for p in places:
        scored = next(
            (
                r.variant_key
                for r in boards.get(p.label, [])
                if r.benchmark == card.benchmark
            ),
            None,
        )
        here = [
            c
            for c in cells
            if (c.row.world_size, c.row.num_nodes) == (p.ranks, p.nodes)
        ]
        all_here = _cells_at(members, p)
        # The values the card opens on, then each combination of held values a
        # cell has here, then each one held value alone, the others free, so a
        # pick of one param reaches every system's cell at it even where the
        # systems ran different values of another, as different `iterations`.
        combos = dict.fromkeys(tuple(_held_text(c, k) for k in card.held) for c in here)
        wants: list[dict[str, str] | None] = [
            None,
            *(dict(zip(card.held, held, strict=True)) for held in combos),
            *(
                {k: x}
                for i, k in enumerate(card.held)
                for x in dict.fromkeys(held[i] for held in combos)
            ),
        ]
        for held in wants:
            want = held or {}
            # A system with cells here but none at the reader's held values
            # says so, never `no record`.
            at_want = " · ".join(f"{k} {x}" for k, x in want.items())
            elsewhere = {
                c.row.target_label: f"no cell at {at_want}" for c in here if want
            }
            for c in here:
                if all(_held_text(c, k) == x for k, x in want.items()):
                    elsewhere.pop(c.row.target_label, None)
            built = []
            for one in mine:
                kept = [
                    c
                    for c in one.cells
                    if all(_held_text(c, k) == x for k, x in want.items())
                ]
                if not kept:
                    continue
                v = one._replace(cells=kept)
                gaps = _elsewhere(
                    summary,
                    card.benchmark,
                    v._replace(params={**v.params, **want}),
                    p,
                    all_here,
                    {},
                )
                built.append(
                    _row(
                        summary,
                        cell_pairs,
                        card.benchmark,
                        v,
                        names,
                        p,
                        places,
                        {n: elsewhere.get(n, why) for n, why in gaps.items()},
                    )
                )
            if not built:
                continue
            # The scoreboard's variant only where it has a cell at these values.
            matched = (
                next((r for r in built if _pins(r) and r.variant_key == scored), None)
                if scored is not None
                else None
            )
            row = (
                matched
                if matched is not None
                else _lead_row(built).model_copy(update={"variants": []})
            )
            pins = _pins(row)
            if not pins:
                continue
            # A held param whose value differs between the row's cells, as when
            # systems ran different work, is left out of its values, so the
            # selection of one value keeps its own key.
            drawn = [by_pin[pin] for pin in sorted(pins)]
            values = {
                k: _held_text(drawn[0], k)
                for k in card.held
                if len({_held_text(c, k) for c in drawn}) == 1
            }
            key = selection_key(p.label, values)
            if held is None:
                opens[p.label] = key
            if key in out:
                continue
            if not ranks_systems:
                # The confounds stay, so an answer of a card that ranks no system
                # still names the client facts that differ.
                row = row.model_copy(update={"ranks_systems": False})
            # A check matrix lead stays the lead: it reads every selected cell.
            panel = (
                next((i for i, d in enumerate(card.drawn) if d & pins), 0)
                if card.drawn and card.drawn[0]
                else 0
            )
            out[key] = Selection(place=p.label, held=values, row=row, panel=panel)
    return out, opens


def _with_near(
    boards: Mapping[str, Sequence[ScoreRow]], places: Sequence[Placement]
) -> dict[str, list[ScoreRow]]:
    """Return `boards` with the `Near` cell of each cell, of a row, of one of
    its variants, or of one of their `levels`, whose reason is `no record`, so
    no part or variant has a record or missing plan job there, and whose system
    has the same row's value or a broken promise at another placement."""
    index = {p.label: i for i, p in enumerate(places)}

    def steps(a: Placement, b: Placement) -> float:
        return abs(log2(a.ranks / b.ranks)) + abs(log2(a.nodes / b.nodes))

    def found(
        label: str, benchmark: str, key: tuple[str, tuple[tuple[str, str], ...]] | None
    ) -> ScoreRow | None:
        for r in boards.get(label, []):
            if r.benchmark == benchmark:
                return next((x for x in [r, *r.variants] if x.variant_key == key), None)
        return None

    def near(row: ScoreRow, p: Placement) -> ScoreRow:
        cells = []
        for c in row.cells:
            if c.reason == "no record" and c.check is None and c.pin is None:
                options = []
                for q in places:
                    other = (
                        None
                        if q == p
                        else found(q.label, row.benchmark, row.variant_key)
                    )
                    hit = (
                        next((x for x in other.cells if x.system == c.system), None)
                        if other
                        else None
                    )
                    if hit is not None and (hit.value is not None or hit.critical):
                        options.append((steps(p, q), -index[q.label], q, hit))
                if options:
                    _, _, q, hit = min(options, key=lambda o: (o[0], o[1]))
                    best = Near(
                        place=q.label,
                        value=hit.value,
                        hollow=hit.hollow,
                        check=hit.check if hit.critical else None,
                    )
                    c = c.model_copy(update={"near": best})
            cells.append(c)
        variants = [near(v, p) for v in row.variants]
        levels = [near(x, p) for x in row.levels]
        return row.model_copy(
            update={"cells": cells, "variants": variants, "levels": levels}
        )

    return {p.label: [near(r, p) for r in boards.get(p.label, [])] for p in places}


def _with_card(
    row: ScoreRow,
    selections: Mapping[str, Mapping[str, Selection]],
    opens: Mapping[str, Mapping[str, str]],
    place: str,
) -> ScoreRow:
    """Return scoreboard `row` with the key of the card that opens on its cells at
    `place`, so the page shows that card's selection in the row. A row read by
    `agent_cost` takes none, since a card's selections read its cells."""
    if row.levels:
        return row
    pins = _pins(row)
    for key, at in opens.items():
        mine = key.split(":", 1)[0] == row.benchmark and place in at
        if mine and pins and _pins(selections[key][at[place]].row) == pins:
            return row.model_copy(update={"card": key})
    return row


def _lead_row(built: Sequence[ScoreRow]) -> ScoreRow:
    """Return the row the scoreboard shows of one benchmark's variant rows, the
    headline first, with the others as its variants: the headline, unless fewer
    than 2 systems have its value here and another variant has more, which then
    stands in for it. A poll benchmark's row always reads its headline read
    pattern, so the systems compare one way of looking for the new state."""
    have = [sum(c.value is not None for c in r.cells) for r in built]
    best = max(range(len(built)), key=lambda i: (have[i], -i))
    yields = have[0] < 2 and built[0].benchmark not in READ_PATTERNS
    pick = best if yields and have[best] > have[0] else 0
    rest = [r for i, r in enumerate(built) if i != pick]
    return built[pick].model_copy(update={"variants": rest, "stand_in": pick > 0})


def _family(benchmark: str) -> str:
    """Return the `RAIL_FAMILIES` family of `benchmark`. Raises ValueError, a bug in
    the catalog, when no family holds it."""
    for family, prefixes in RAIL_FAMILIES:
        if benchmark.startswith(prefixes):
            return family
    raise ValueError(
        f"{benchmark} has a HEADLINE row but no family in RAIL_FAMILIES of "
        "src/prism_bench/dashboard/catalog.py"
    )


class Variant(NamedTuple):
    """One variant row of a benchmark: its display words, its cells,
    its key (part and held values, with the scenario version when the headline
    cells hold two or more), and the `param_label` of each param value
    its cells hold, the part's variant and the row's own. `held` adds the
    version word from the key when present. A record must match `held` to give
    the row its reason. A planned job ignores keys it leaves out."""

    cells: list[Cell]
    params: dict[str, str]
    words: tuple[str, ...] = ()
    key: tuple[str, tuple[tuple[str, str], ...]] | None = None

    @property
    def held(self) -> dict[str, str]:
        """Return `params` with the scenario version word from `key` when held."""
        version = dict(self.key[1]).get(_VERSION) if self.key is not None else None
        return self.params | {_VERSION: version} if version is not None else self.params


def _variants(
    benchmark: str, parts: Mapping[str, Part], order: Mapping[tuple[str, str], int]
) -> list[Variant]:
    """Return the variant rows of `benchmark`, the headline first. A variant is
    one part and one value of each categorical or variant param, or held param,
    that varies over the headline phase's cells, or, when none is of that phase,
    over the cells of the `otherwise` phases of its `HEADLINE` row. Where the
    `HEADLINE` metric is a bytes rate, rows of a part that moved bytes come first,
    so `data.read` with `list=true` leads with its read phase (`headline_reads`).
    Rows at the `HEADLINE` held values come next, then rows by the run order of
    their part, the least place in `order` of its cells' phases, so a `fio.job`
    row reads the job's first section, or by the `otherwise` order of its phase,
    then newest version first, unversioned last, even across parts tied on
    run order, then summary order. When the headline cells hold two or more scenario
    versions, the key and words name the row's version too."""
    head = HEADLINE[benchmark]
    phase = head.held.get("phase")
    rank: dict[str, int] = {}
    if head.otherwise and not any(part.split()[0] == phase for part in parts):
        rank = {w: i for i, w in enumerate(head.otherwise)}
        parts = {k: p for k, p in parts.items() if k.split()[0] in rank}
        phase = None
    reads = {
        part: headline_reads(head, [c.row for c in p.cells])
        for part, p in parts.items()
    }
    # A mixed fio section is read by its read and write rows, as its card draws
    # them, never by the blended total that no chart shows.
    split = {
        (c.row.cell, c.row.phase)
        for p in parts.values()
        for c in p.cells
        if c.row.direction != "all"
    }
    cells: list[tuple[str, Cell]] = [
        (part, c)
        for part, p in parts.items()
        for c in p.cells
        if (phase is None or part.split()[0] == phase)
        and not (c.row.direction == "all" and (c.row.cell, c.row.phase) in split)
    ]
    varying = _varying([c for _, c in cells])
    keys = [k for k in varying if _variant_param(k) or k in head.held]
    many = len({part for part, _ in cells}) > 1
    versioned = len({c.version for _, c in cells}) > 1
    ran = {
        part: rank[part.split()[0]]
        if rank
        else min(order[(c.row.cell, c.row.phase)] for c in p.cells)
        for part, p in parts.items()
    }
    groups: dict[tuple[str, tuple[tuple[str, str], ...]], Variant] = {}
    match: dict[tuple[str, tuple[tuple[str, str], ...]], bool] = {}
    for part, c in cells:
        words = list(parts[part].words) if many else []
        # A param the part's name already gives, such as the `job` that splits
        # a fio part, is not named twice.
        words += [
            f"{k} {_held_text(c, k).rsplit('/', 1)[-1]}"
            for k in keys
            if not any(w.startswith(f"{k} ") for w in words)
        ]
        held = {
            **texts(parts[part].variant),
            **{k: _held_text(c, k) for k in keys},
        }
        values = held
        if versioned:
            word = _version(c.version)
            words.append(word)
            values = held | {_VERSION: word}
        key = (part, tuple(sorted(values.items())))
        groups.setdefault(key, Variant([], held, tuple(words), key)).cells.append(c)
        match[key] = all(
            _held_text(c, k) == v for k, v in head.held.items() if k in keys
        )
    return [
        groups[k]
        for k in sorted(
            groups,
            key=lambda k: (
                not reads[k[0]],
                not match[k],
                ran[k[0]],
                -(groups[k].cells[0].version or 0),
            ),
        )
    ]


def _phase(benchmark: str, variant: Variant) -> str | None:
    """Return the phase that `variant` of `benchmark` reads: its cells' phase
    when they are of the `otherwise` phases of its `HEADLINE` row, else the
    row's held phase, None when it holds none."""
    head = HEADLINE[benchmark]
    phase = variant.cells[0].row.phase if variant.cells else ""
    if phase in head.otherwise:
        return phase
    return head.held.get("phase")


def _by_cost(benchmark: str, variant: Variant) -> bool:
    """Whether the scoreboard reads `variant` of `benchmark` by difference from
    node-local: its `HEADLINE` row reads one and the variant is of the row's held
    phase."""
    head = HEADLINE[benchmark]
    held = head.held.get("phase")
    return head.metric == "cost_p50_ns" and _phase(benchmark, variant) == held


def _at(cells: Sequence[Cell], p: Placement) -> dict[str, Cell]:
    """Return each system's cell of `cells` at `p`, as `pick_cells` picks it, so
    every system with a cell there keeps one."""
    return pick_cells(
        [c for c in cells if (c.row.world_size, c.row.num_nodes) == (p.ranks, p.nodes)]
    )


def _cells_at(cells: Sequence[Cell], p: Placement) -> dict[str, list[Cell]]:
    """Return all cells at `p` by system."""
    out: dict[str, list[Cell]] = {}
    for c in cells:
        if (c.row.world_size, c.row.num_nodes) == (p.ranks, p.nodes):
            out.setdefault(c.row.target_label, []).append(c)
    return out


def _here(
    benchmark: str, cells: Sequence[Cell], p: Placement
) -> tuple[dict[str, Cell], dict[str, _Cell], dict[str, str]]:
    """Return, by system, its cell of `cells` at `p` as `_at` picks it, the
    headline value of each such cell that has one, and the `floor_text` of each
    such cell without a value."""
    head = HEADLINE[benchmark]
    at = _at(cells, p)
    have = {}
    for name, c in at.items():
        v = _value(benchmark, headline_metric(head, c), c)
        if v is not None:
            have[name] = _Cell(c, Aggregate(median=v[0], min=v[1], max=v[2]))
    floors = {}
    for name, c in at.items():
        text = None if name in have else floor_text(benchmark, c)
        if text is not None:
            floors[name] = text
    return at, have, floors


def _word_reason(
    held: Mapping[str, str], params: Mapping[str, Any], why: str, planned: bool
) -> str:
    """Prefix a reason with differing held values. A planned job names only
    differences in the params it holds."""
    known = {k: v for k, v in held.items() if k in params} if planned else held
    where = " · ".join(_differs(params, known))
    return f"{where}: {why}" if where else why


def _elsewhere(
    summary: Summary,
    benchmark: str,
    variant: Variant,
    p: Placement,
    here: Mapping[str, Sequence[Cell]],
    outcomes: Collection[str],
) -> dict[str, str]:
    """Return why each system with cells in `here` or named in `outcomes` has
    no cell of the row at `p`, unless `missing_reasons` names it for the row's
    held values. `outcomes` names the systems with a reason at `p`. For a system
    with cells there, the row's scenario version, when held, counts as a held
    value and reads as its bare version word. For a system without cells there,
    the reason names a record's differing values, including its bare version
    word when the row's held values include a version, as `v4: failed: io_error`."""
    at = {
        c.row.target_label
        for c in variant.cells
        if (c.row.world_size, c.row.num_nodes) == (p.ranks, p.nodes)
    }
    other = (here.keys() | set(outcomes)) - at
    if not other:
        return {}
    held = variant.held
    reasons = missing_reasons(summary, benchmark, p.label, held)
    other -= reasons.keys()
    out = {}
    phase = _phase(benchmark, variant) or variant.cells[0].row.phase
    if without_cells := other - here.keys():
        states = reason_sets(
            summary, benchmark, p.label, word_reason=partial(_word_reason, held)
        )
        for n in sorted(without_cells):
            out[n] = ", ".join(sorted(states[n]))
    for n in sorted(other & here.keys()):
        cells = here[n]
        seen = [
            {
                k: _version(c.version) if k == _VERSION else _held_text(c, k)
                for k in held
            }
            for c in cells
        ]
        absent = [
            (k, v) for k, v in held.items() if all(values[k] != v for values in seen)
        ]
        if not absent and held not in seen:
            absent = list(held.items())
        if absent:
            out[n] = "no cell at " + " · ".join(
                v if k == _VERSION else f"{k} {v}" for k, v in absent
            )
        elif all(c.row.phase != phase for c in cells):
            out[n] = f"no {phase} phase"
        else:
            out[n] = "no cell for this row"
    return out


def _row(
    summary: Summary,
    cell_pairs: Pairs,
    benchmark: str,
    variant: Variant,
    names: Sequence[str],
    p: Placement,
    places: Sequence[Placement],
    elsewhere: Mapping[str, str] | None = None,
) -> ScoreRow:
    """Return the row of one variant of `benchmark` at `p`. `elsewhere` holds,
    by system, why a system with data at `p` has no cell in this row, such as
    `no cell at iterations 7000`, or what happened in another variant."""
    head = HEADLINE[benchmark]
    cells = variant.cells
    at, have, floors = _here(benchmark, cells, p)
    reasons = {
        **missing_reasons(
            summary, benchmark, p.label, variant.held, _phase(benchmark, variant)
        ),
        **(elsewhere or {}),
        **floors,
    }
    strips = _strips(summary, benchmark, variant, names, places)
    out = []
    for n in names:
        h = have.get(n)
        own = h.cell if h is not None else at.get(n)
        check = _check(summary, benchmark, n, p, own, variant.held)
        out.append(
            ScoreCell(
                system=n,
                pin=None if own is None else pin_key(own.row),
                value=None
                if h is None
                else _text(headline_metric(head, h.cell), h.value.median),
                tip="" if h is None else _tip(headline_metric(head, h.cell), h),
                hollow=h is not None and not h.solid,
                floor=n in floors,
                reason=None if h is not None else reasons.get(n, "no record"),
                check=check,
                **_marks(check, own),
                strip=strips[n],
                agg=None if h is None else h.value,
                scope=""
                if h is None
                else shared_scope(
                    [h.cell.row],
                    latency=METRIC_DEFS[headline_metric(head, h.cell)].dimension
                    == "ns",
                ),
                unreplicated=None
                if h is None
                else _unreplicated(summary, headline_metric(head, h.cell), h.cell),
            )
        )
    links = _links(summary, benchmark, have)
    clean = _component(
        have, {pr: c for pr, c in links.items() if all(have[n].solid for n in pr)}
    )
    # A pair that no `comparisons` row joins ranks nothing, but the confounds
    # of its `cell_pairs` row still show beside its answer.
    work = {
        frozenset((a, b)): moved(ha.cell, hb.cell)
        for (a, ha), (b, hb) in combinations(have.items(), 2)
    }
    found = {
        frozenset((a, b)): _pair_confounds(
            summary, cell_pairs, ha.cell.row, hb.cell.row
        )
        | set(work[frozenset((a, b))])
        for (a, ha), (b, hb) in combinations(have.items(), 2)
        if frozenset((a, b)) not in links
    }
    pairs = {**found, **links}
    order = [n for n in names if n in have]
    shared = {
        a: {
            b: PairView(
                confounds=sorted(pairs.get(frozenset((a, b)), set())),
                moved=sorted(work.get(frozenset((a, b)), [])),
            )
            for b in order[i + 1 :]
        }
        for i, a in enumerate(order[:-1])
    }
    first = next(iter(have.values()), None)
    sample = first.cell if first else cells[0]
    metric = headline_metric(head, sample)
    return ScoreRow(
        benchmark=benchmark,
        family=_family(benchmark),
        label=_label(
            benchmark,
            head,
            sample,
            [h.cell for h in have.values()] or cells[:1],
        ),
        variant_words=variant.words,
        variant_key=variant.key,
        cells=out,
        clean=[n for n in names if n in clean],
        pairs=shared,
        ranks_systems=head.ranks_systems,
        capped=benchmark in _CAPPED,
        lower=head.ranks_systems and METRIC_DEFS[metric].direction == "lower",
        variants=[],
        why=head.why,
        levels=[],
    )


def _marks(check: CheckSummary | None, own: Cell | None) -> dict[str, Any]:
    """Return the `critical` and `defect` of a scoreboard cell with `check` and
    the cell `own`: critical when the check broke or is inconclusive, or when
    the cell's records hold `defects`, which `defect` joins when no such check
    speaks for the cell, so the page reads `kept <defects>` there and never
    ranks it."""
    broken = check is not None and check.glyph in _FAILS_GATE
    kept = [] if broken or own is None else own.row.defects
    return {"critical": broken or bool(kept), "defect": ", ".join(kept) or None}


def _check(
    summary: Summary,
    benchmark: str,
    system: str,
    p: Placement,
    own: Cell | None,
    variant: Mapping[str, str],
) -> CheckSummary | None:
    """Return the checks of `system`'s cell `own` of `benchmark` at `p`, or
    those of every part and variant of the system there when one of them broke
    a promise or only timed out, so a promise broken in agent.session's startup
    phase still marks its steady row. The wide line names the variant param
    values and scenario version that its records hold in place of those of
    `own` and the row's `variant`. For agent.session, the line names `share tree`
    when those records broke a promise under a `share private` row. It names
    `v8` when version 8's records broke a promise under a version 9 cell.
    Without `own`, the version comes only from `variant`, which holds one only
    where the rows split by version."""
    check = (
        None
        if own is None
        else check_summary(summary, benchmark, system, p, own.row.cell)
    )
    mine = {} if own is None else own.params
    version = {} if own is None else {_VERSION: _version(own.version)}
    held = {
        **texts({k: v for k, v in mine.items() if _variant_param(k)}),
        **version,
        **variant,
    }
    wide = check_summary(summary, benchmark, system, p, variant=held)
    if (
        wide is not None
        and wide.glyph in _FAILS_GATE
        and (
            check is None
            or _GLYPH_ORDER.index(wide.glyph) < _GLYPH_ORDER.index(check.glyph)
        )
    ):
        return wide
    return check


class _Level(NamedTuple):
    """One agents-per-node level of a benchmark read by `agent_cost` at one
    placement: each system's cell there as `pick_cells` picks it, the
    `agent_cost` row of each cell on a shared target that has one, by system,
    and the value of each cell that has one, a p50 difference from node-local
    or a node-local control's own step p50."""

    level: float
    at: dict[str, Cell]
    costs: dict[str, AgentCostRow]
    have: dict[str, _Cell]


def _per_node(c: Cell) -> float:
    assert c.row.agents is not None  # set for every agent cell
    return c.row.agents / c.row.num_nodes


def _levels(
    summary: Summary, benchmark: str, cells: Sequence[Cell], p: Placement
) -> list[_Level]:
    """Return the `_Level` of each agents per node of `cells` at `p`, lowest
    first, a shared cell read by its row of `cell_costs`."""
    costs = cell_costs(summary.agent_cost)
    here = [
        c for c in cells if (c.row.world_size, c.row.num_nodes) == (p.ranks, p.nodes)
    ]
    out = []
    for level in sorted({_per_node(c) for c in here}):
        at = pick_cells([c for c in here if _per_node(c) == level])
        rows = {
            n: costs[(c.row.cell, c.row.phase)]
            for n, c in at.items()
            if (c.row.cell, c.row.phase) in costs
        }
        have: dict[str, _Cell] = {}
        for n, c in at.items():
            if c.row.fs_type in LOCAL_FS:
                v = _value(benchmark, "latency_p50_ns", c)
            else:
                v = None if n not in rows else _cost_value("cost_p50_ns", rows[n])
            if v is not None:
                agg = Aggregate(median=v[0], min=v[1], max=v[2])
                have[n] = _Cell(c, agg, rows.get(n))
        out.append(_Level(level, at, rows, have))
    return out


def _at_level(levels: Sequence[_Level]) -> _Level | None:
    """Return the level of `levels` that a benchmark read by `agent_cost`
    reads: the highest at which every system with a shared cell at some level
    has a solid cost, else the highest at which one has a shared cell, else
    None. The page's script picks the shown systems' level by the same rule,
    `charts.atLevel`."""
    shared = {
        n for lv in levels for n, c in lv.at.items() if c.row.fs_type not in LOCAL_FS
    }
    if not shared:
        return None
    every = [
        lv for lv in levels if all(n in lv.have and lv.have[n].solid for n in shared)
    ]
    return (every or [lv for lv in levels if shared & set(lv.at)])[-1]


def _cost_row(
    summary: Summary,
    cell_pairs: Pairs,
    benchmark: str,
    variant: Variant,
    names: Sequence[str],
    p: Placement,
    places: Sequence[Placement],
    elsewhere: Mapping[str, str],
) -> ScoreRow:
    """Return the scoreboard row of one variant of `benchmark`, read by
    `agent_cost`, at `p`: the row of the level that `_at_level` picks, holding
    as `levels` the row of none, where each system with a cell here reads `no
    shared agent cell` and keeps its cell as `_at` picks it, and the row of
    each level. In a level's row a shared cell reads its p50 difference from
    node-local, signed, with a tip that opens with the shared and node-local
    p50s and then gives the shared min minus the node-local max to the shared
    max minus the node-local min, hollow when `cost_flags` flags its
    `agent_cost` row, and a node-local cell is a control. Its clean set is of
    shared cells, and a pair's confounds are its `_pair_confounds`, the params its
    two cells differ in, and each side's `agent_cost` confounds. A strip reads, at each
    placement, the level that `_at_level` picks there: solid where the
    system's value at that level is solid, hollow where the system has a cell
    at that placement but no solid value, else as `_strip_of` gives it.
    `elsewhere` gives the reasons from other parts and variants as in `_row`."""
    head = HEADLINE[benchmark]
    levels = _levels(summary, benchmark, variant.cells, p)
    reasons = {
        **missing_reasons(
            summary, benchmark, p.label, variant.held, head.held.get("phase")
        ),
        **elsewhere,
    }
    strips: dict[str, list[Strip]] = {n: [] for n in names}
    for q in places:
        found = _levels(summary, benchmark, variant.cells, q)
        top = _at_level(found)
        for n in names:
            h = None if top is None else top.have.get(n)
            if h is not None and h.solid:
                strips[n].append("solid")
            elif any(n in lv.at for lv in found):
                strips[n].append("hollow")
            else:
                strips[n].append(_strip_of(summary, benchmark, n, q, variant.held))
    unit = op_unit(benchmark, head.held["phase"], meaning_of(variant.cells))
    lines = _sweep_lines(summary, {c.row.cell for c in variant.cells}, unit)
    here = {n for lv in levels for n in lv.at}
    local = {n for lv in levels for n, c in lv.at.items() if c.row.fs_type in LOCAL_FS}
    opened = _at(variant.cells, p)
    cells = {(c.cell, c.phase): c for c in summary.cells if c.direction == "all"}

    def cell(n: str, lv: _Level | None) -> ScoreCell:
        c = opened.get(n) if lv is None else lv.at.get(n)
        h = None if lv is None else lv.have.get(n)
        cost = None if lv is None else lv.costs.get(n)
        placement = None if cost is None else control_placement(cost, cells)
        if h is not None:
            reason = None
        elif lv is None:
            reason = (
                "no shared agent cell" if n in here else reasons.get(n, "no record")
            )
        elif cost is not None:
            label = node_local_label(placement)
            reason = "; ".join(
                why.replace("node-local:", f"{label}:", 1)
                if why.startswith("node-local:")
                else why
                for why in cost.reasons
            )
        elif c is not None:
            reason = "no p50" if n in local else "no difference from node-local"
        elif n in here:
            reason = f"no cell at {_count(_num(lv.level), 'agent')}/node"
        else:
            reason = reasons.get(n, "no record")
        value: str | None = None
        tip = ""
        if h is not None and cost is None:
            value = f"control · {dur(h.value.median)}"
            tip = _tip("latency_p50_ns", h)
        elif h is not None and cost is not None:
            value = _text(head.metric, h.value.median)
            shared_p50 = cells[cost.shared_cell, cost.phase].latency_p50_ns
            local_p50 = (
                None
                if cost.local_cell is None
                else cells[cost.local_cell, cost.phase].latency_p50_ns
            )
            control = [f"control {placement}"] if placement else []
            words = [*cost.reasons, *cost.confounds, *cost.caveats]
            sides = (
                f"shared {dur(None if shared_p50 is None else shared_p50.median)}, "
                f"node-local {dur(None if local_p50 is None else local_p50.median)}"
            )
            tip = ", ".join([sides, _tip(head.metric, h), *control, *words])
        check = _check(summary, benchmark, n, p, c, variant.held)
        line, line_tip = (
            (None, None) if c is None else lines.get(c.row.cell, (None, None))
        )
        return ScoreCell(
            system=n,
            pin=None if c is None else pin_key(c.row),
            value=value,
            tip=tip,
            hollow=h is not None and not h.solid,
            floor=False,
            reason=reason,
            check=check,
            **_marks(check, c),
            strip=strips[n],
            agg=None if h is None else h.value,
            unreplicated=None
            if h is None
            else _unreplicated(summary, "latency_p50_ns", h.cell),
            control=n in local,
            line=line,
            line_tip=line_tip,
        )

    def row(lv: _Level | None) -> ScoreRow:
        costs = {} if lv is None else lv.costs
        have = {} if lv is None else lv.have
        shared = {n: h for n, h in have.items() if n in costs}
        work = {
            frozenset((a, b)): moved(ha.cell, hb.cell)
            for (a, ha), (b, hb) in combinations(shared.items(), 2)
        }
        found = {
            pair: _pair_confounds(
                summary, cell_pairs, *(shared[n].cell.row for n in pair)
            )
            | set(work[pair])
            | {k for n in pair for k in costs[n].confounds}
            for pair in work
        }
        solid = {pr: c for pr, c in found.items() if all(shared[n].solid for n in pr)}
        clean = _component(shared, solid)
        order = [n for n in names if n in shared]
        words = _STAT[head.metric]
        direction = METRIC_DEFS[head.metric].direction
        arrow = _ARROW[direction] if head.ranks_systems else ""
        if lv is not None:
            words += f" at {_count(_num(lv.level), 'agent')}/node"
        return ScoreRow(
            benchmark=benchmark,
            family=_family(benchmark),
            label=f"{benchmark} · {words} {arrow}".rstrip(),
            variant_words=variant.words,
            variant_key=variant.key,
            cells=[cell(n, lv) for n in names],
            clean=[n for n in names if n in clean],
            pairs={
                a: {
                    b: PairView(
                        confounds=sorted(found[frozenset((a, b))]),
                        moved=sorted(work[frozenset((a, b))]),
                    )
                    for b in order[i + 1 :]
                }
                for i, a in enumerate(order[:-1])
            },
            ranks_systems=head.ranks_systems,
            lower=head.ranks_systems and direction == "lower",
            variants=[],
            why=head.why,
            level=None if lv is None else lv.level,
            levels=[],
        )

    rows = [row(None), *(row(lv) for lv in levels)]
    top = _at_level(levels)
    picked = rows[0] if top is None else rows[1 + levels.index(top)]
    return picked.model_copy(update={"levels": rows})


def _sweep_lines(
    summary: Summary, cells: Collection[str], unit: str
) -> dict[str, tuple[str, str]]:
    """Return the second line of each cell of the agents sweeps of
    `capacity_sweeps` among cell ids `cells`, by cell, and its tooltip: its
    `frontier_short`, or its full frontier, then the steps per second per node
    of its peak level in `unit`, such as `32 to 64 · 2.02k steps/s`, or the
    frontier alone when no level is solid."""
    out = {}
    for row, a in capacity_sweeps(
        summary.capacity_surface, summary.agent_scaling, cells
    ):
        rate = ""
        if row.peak is not None:
            peak = next(s for s in row.levels if s.level == row.peak)
            assert peak.ops_per_s_per_node is not None  # the peak is a rate's level
            rate = f" · {_si(peak.ops_per_s_per_node.median)} {unit}"
        line = (frontier_short(row, a.mixed) + rate, row.frontier + rate)
        out.update({s.cell: line for s in row.levels if s.cell is not None})
    return out


_FRONTIER_WORDS: dict[FrontierKind, str] = {
    "nonmonotonic": "nonmonotonic",
    "noisy reference": "noisy ref",
    "confounded at 1": "confounded",
    "no reference": "no reference",
}
"""The short frontier of each `FrontierKind` that states no level."""


def frontier_short(row: CapacitySurfaceRow, mixed: Sequence[int]) -> str:
    """Return the frontier of `row` as a scoreboard cell prints it, by its
    `frontier_kind`, with the levels from its fields and from `mixed`, the
    mixed levels of its `agent_scaling` row: `32 to 64` for `between`, `32,
    fails 64` for `fails at`, `≥128` for `at least`, `?>2` for `unknown
    beyond`, `32, mixed 64, slow 128` and `32, mixed 64` for `last good`, with
    `fails 128` in place of `slow 128` when that level failed only on a defect,
    as `summary.defect_tests` decides, or a `_FRONTIER_WORDS` text, so the scope
    and notes that follow a frontier stay in its full text. Raises nothing."""
    kind, good, slow = row.frontier_kind, row.last_good, row.first_slow
    if kind == "between":
        return f"{good} to {slow}"
    if kind == "fails at":
        return f"{good}, fails {slow}"
    if kind == "at least":
        return f"≥{good}"
    if kind == "unknown beyond":
        return f"?>{good}"
    if kind == "last good":
        found = f"{good}, mixed {', '.join(map(str, mixed))}"
        if slow is None:
            return found
        return f"{found}, {'fails' if defect_tests(row) else 'slow'} {slow}"
    return _FRONTIER_WORDS[kind]


def _unreplicated(summary: Summary, metric: ChartMetric, c: Cell) -> str | None:
    """Return why cell `c`, read by `metric`, does not replicate, None when its
    `replication` row of that metric, or of its `rate_metric` for a metric that
    replication does not compare, reads `replicated`: `1 campaign` when the
    summary has no `replication` rows and at most one `campaigns` row, `not compared`
    without such a row, `no A/A band` for a `no band` row, else the row's state."""
    if not summary.replication and len(summary.campaigns) < 2:
        return "1 campaign"
    if metric not in ("latency_p50_ns", "latency_p99_ns"):
        metric = c.row.rate_metric
    row = next(
        (
            r
            for r in summary.replication
            if (r.cell, r.phase, r.role, r.pass_, "all") == group_key(c.row)
            and r.metric == metric
        ),
        None,
    )
    if row is None:
        return "not compared"
    if row.state == "replicated":
        return None
    return "no A/A band" if row.state == "no band" else row.state


def _links(
    summary: Summary, benchmark: str, have: Mapping[str, _Cell]
) -> dict[frozenset[str], set[str]]:
    """Return, for each pair of cells of `have`, solid or hollow, that a
    `comparisons` row joins, the confounds of that row that are not target
    identity, empty for a clean pair. The row of the headline metric counts, else
    the row of the cell's judged rate. `comparisons` pair each system only with
    the first run that has the cell."""
    head = HEADLINE[benchmark]
    out = {}
    for (a, ha), (b, hb) in combinations(have.items(), 2):
        rows = [
            r
            for r in summary.comparisons
            if r.phase == ha.cell.row.phase
            and {r.baseline_cell, r.target_cell} == {ha.cell.row.cell, hb.cell.row.cell}
        ]
        metric = headline_metric(head, ha.cell)
        row = next(
            (r for r in rows if r.metric == metric),
            next((r for r in rows if r.metric == r.rate_metric), None),
        )
        if row is not None:
            out[frozenset((a, b))] = set(side_confounds(row, summary))
    return out


def _pair_confounds(
    summary: Summary, cell_pairs: Pairs, a: CellRow, b: CellRow
) -> set[str]:
    """Return the confounds of cells `a` and `b` that are not target identity:
    those of their summary row in `cell_pairs`, which `evaluate.confounds` of
    their records gives with no `vary`, or none when no row pairs them, as for
    two cells of phases of other names. Raises nothing."""
    found = cell_pairs.get((frozenset((a.cell, b.cell)), a.phase), [])
    same = a.num_nodes == b.num_nodes
    keys = mount_option_keys(summary)
    return {k for k in found if not target_identity(k, same, keys)}


def _component(
    have: Mapping[str, _Cell], links: Mapping[frozenset[str], set[str]]
) -> set[str]:
    """Return the largest set of systems that clean links join, when it has 2 or
    more, else an empty set. `comparisons` pair every system with the first
    run's, so two systems clean against it are clean against each other."""
    groups = [{n} for n in have]
    for pair, confounded in links.items():
        if confounded:
            continue
        a, b = (next(g for g in groups if n in g) for n in pair)
        if a is not b:
            a |= b
            groups.remove(b)
    best = max(groups, key=len, default=set())
    return best if len(best) >= 2 else set()


def _strips(
    summary: Summary,
    benchmark: str,
    variant: Variant,
    names: Sequence[str],
    places: Sequence[Placement],
) -> dict[str, list[Strip]]:
    """Return the coverage strip of each system of `names` in `variant`: per
    placement, its cell's state, else its failed or skipped record's, else
    `sweep` for its node sweep, else `none`."""
    out: dict[str, list[Strip]] = {n: [] for n in names}
    for p in places:
        _, have, floors = _here(benchmark, variant.cells, p)
        for n in names:
            h = have.get(n)
            if h is None and n in floors:
                out[n].append("floor")
            elif h is None:
                out[n].append(_strip_of(summary, benchmark, n, p, variant.held))
            else:
                out[n].append("solid" if h.solid else "hollow")
    return out


def _empty_row(
    summary: Summary,
    benchmark: str,
    names: Sequence[str],
    p: Placement,
    places: Sequence[Placement],
) -> ScoreRow:
    """Return the row of a benchmark without cells: every cell missing, each with
    the checks of the system's records at `p`, such as those of a run that
    failed on a broken promise."""
    head = HEADLINE[benchmark]
    phase = head.held.get("phase")
    reasons = missing_reasons(summary, benchmark, p.label, None, phase)
    checks = {n: check_summary(summary, benchmark, n, p) for n in names}
    return ScoreRow(
        benchmark=benchmark,
        family=_family(benchmark),
        label=_label(benchmark, head, None, []),
        cells=[
            ScoreCell(
                system=n,
                pin=None,
                value=None,
                tip="",
                hollow=False,
                floor=False,
                reason=reasons.get(n, "no record"),
                check=checks[n],
                critical=(c := checks[n]) is not None and c.glyph in _FAILS_GATE,
                strip=[_strip_of(summary, benchmark, n, q, {}) for q in places],
                agg=None,
            )
            for n in names
        ],
        clean=[],
        pairs={},
        ranks_systems=head.ranks_systems,
        lower=head.ranks_systems
        and head.metric != "rate_metric"
        and METRIC_DEFS[head.metric].direction == "lower",
        variants=[],
        why=head.why,
        levels=[],
    )


_STRIPS: tuple[tuple[str, Strip], ...] = (
    ("failed", "failed"),
    ("skipped", "skipped"),
    ("ok", "sweep"),
)
"""The strip mark of a placement by the status of its records without a cell,
worst first: an ok one ran a node sweep."""


def _strip_of(
    summary: Summary,
    benchmark: str,
    system: str,
    p: Placement,
    variant: Mapping[str, str],
) -> Strip:
    runs = cellless_runs(summary, benchmark, p.label, variant)
    found = {r.status for r in runs if r.target_label == system}
    return next((strip for status, strip in _STRIPS if status in found), "none")


_ARROW = {"higher": "↑", "lower": "↓", "none": ""}
_STAT = {
    "latency_p50_ns": "latency p50",
    "latency_p90_ns": "latency p90",
    "latency_p99_ns": "latency p99",
    "latency_max_ns": "latency max",
    "throughput_bps": "throughput",
    "throughput_per_node": "throughput per node",
    "cost_p50_ns": "p50 difference from node-local",
}


def _label(
    benchmark: str, head: Headline, c: Cell | None, shown: Sequence[Cell]
) -> str:
    """Return a row's label: the benchmark, its metric's unit or name, the op
    rate unit as the records of `shown`, the row's cells of every system, name
    their op, after the fio section that `c` reads or the phase that `head`
    holds, and which way is better, the metric of the Dossier's answer tiles,
    such as `metadata.create · creates/s ↑`, `fio.job · read-1m throughput ↑`,
    or `swarm.publish · publish latency p99 ↓`. A cell of the `otherwise`
    phases names its phase in place of the held one, as `agent.tools · op-view
    latency p50 ↓`. A poll benchmark's metric names its cell's read pattern,
    such as `swarm.board · visibility latency p50 · stat poll ↓`."""
    metric = head.metric if c is None else headline_metric(head, c)
    definition = METRIC_DEFS["ops_per_s" if metric == "rate_metric" else metric]
    what = (
        metric_unit(metric, op_unit(benchmark, c.row.phase, meaning_of(shown)))
        if c is not None and definition.dimension == "op_rate"
        else _STAT.get(metric, "rate")
    )
    if benchmark in READ_PATTERNS:
        param, words = READ_PATTERNS[benchmark]
        value = head.held[param] if c is None else _held_text(c, param)
        what += f" · {words.get(value, value)}"
    if benchmark == "fio.job" and c is not None:
        way = "" if c.row.direction == "all" else f" {c.row.direction}"
        what = f"{c.row.phase}{way} {what}"
    phase = head.held.get("phase")
    if c is not None and c.row.phase in head.otherwise:
        phase = c.row.phase
    if phase is not None:
        what = f"{phase} {what}"
    arrow = _ARROW[definition.direction] if head.ranks_systems else ""
    return f"{benchmark} · {what} {arrow}".rstrip()


def _text(metric: str, v: float) -> str:
    """Return value `v` of `metric` as a cell prints it: a latency as a duration,
    bytes per second in GB/s and the like, and an op rate with an SI suffix. A
    difference from node-local is signed."""
    dimension = METRIC_DEFS[metric].dimension
    if metric == "cost_p50_ns":
        return signed_duration(v)
    if dimension == "ns":
        return dur(v)
    if dimension == "B/s":
        return _scaled(v, ("B/s", "kB/s", "MB/s", "GB/s", "TB/s"), " ")
    return _si(v)


def _tip(metric: str, h: _Cell) -> str:
    lo, hi = _text(metric, h.value.min), _text(metric, h.value.max)
    caveats = _point(h.cell, None, (h.value.median, h.value.min, h.value.max)).caveats
    n = h.cell.row.repeats
    return ", ".join([f"{lo}–{hi}", f"{n} repeat{'' if n == 1 else 's'}", *caveats])


def _si(v: float) -> str:
    """Return `v` with 3 significant digits and a k, M, or G suffix, such as
    `41.2k`, `167k`, or `1k`."""
    return _scaled(v, ("", "k", "M", "G"), "")


def _scaled(v: float, units: Sequence[str], gap: str) -> str:
    """Return `v` with 3 significant digits in the largest of `units`, steps of
    1000, that keeps it at 1 or more, so 999,700 B/s reads `1 MB/s` and
    104,857,600 B/s `105 MB/s`."""
    power = 0
    while power + 1 < len(units) and abs(v) >= 1000 ** (power + 1) * 0.9995:
        power += 1
    return f"{v / 1000**power:.3g}{gap}{units[power]}"


def _kpis(
    summary: Summary,
    rows: Sequence[ScoreRow],
    judged: Sequence[tuple[ComparisonRow, list[str]]],
    scope: str,
    planned: bool,
) -> list[Kpi]:
    """Return the four KPI tiles of one placement's `rows`, over every system,
    with the `rate_confounds` of `summary`, `judged`. Append `scope` to the
    captions of tiles that display report-wide counts. Coverage displays a
    count from the plan jobs gate when `planned` is true and keeps rows for
    benchmarks with a `missing_jobs` entry. The Clean comparisons tile notes
    how many clean rows have `ranks.nodes` among their confounds, the host
    names that the gate counts as part of the target at equal node counts."""
    gates = {g.gate: g for g in summary.gates}
    posix = gates["POSIX promises held"]
    plan = gates["plan jobs have an ok record"]
    scenario = {c.cell: c.scenario for c in summary.cells}
    clean = [r for r, found in judged if not found]
    differing_hosts = sum("ranks.nodes" in r.confounds for r in clean)
    crit = sum(f.severity == "critical" for f in summary.findings)
    warn = sum(f.severity == "warning" for f in summary.findings)
    named = {scope.split()[0] for f in summary.findings for scope in f.scopes}
    loose = len(
        {s.property for s in summary.semantics if s.violations and not s.promised}
    )
    noun = "property" if loose == 1 else "properties"
    if planned:
        coverage_rows = sorted({m["scenario"] for m in summary.missing_jobs})
        value, caption, state = (
            f"{plan.passed} / {plan.total}",
            "planned jobs with an ok record" + scope,
            plan.state,
        )
    else:
        coverage_rows = [
            r.benchmark for r in rows if any(c.value is None for c in r.cells)
        ]
        value, caption, state = (
            "records only",
            "jobs and attempts that left no record are not shown",
            None,
        )
    return [
        Kpi(
            id="posix",
            title="POSIX promises held",
            value=f"{posix.passed} / {posix.total}",
            caption="held, of promised checks" + scope,
            state=posix.state,
            rows=[r.benchmark for r in rows if any(c.check for c in r.cells)],
            note=f"ⓘ {loose} unpromised {noun} broke" if loose else "",
        ),
        Kpi(
            id="clean",
            title="Clean comparisons",
            value=f"{len(clean)} / {len(judged)}",
            caption="differ only in target" + scope,
            state=None,
            rows=sorted({scenario.get(r.baseline_cell, "") for r in clean}),
            notes=[
                (
                    f"{differing_hosts} of {len(clean)} clean comparisons differ "
                    "in host names, which the gate counts as part of the target "
                    "at equal node counts"
                )
            ]
            if differing_hosts
            else [],
        ),
        Kpi(
            id="findings",
            title="Findings",
            value=f"{crit} / {len(summary.findings)}",
            caption=f"critical, of findings · {warn} warning{scope}",
            state="fail" if crit else "warn" if warn else "ok",
            rows=[r.benchmark for r in rows if r.benchmark in named],
        ),
        Kpi(
            id="coverage",
            title="Coverage",
            value=value,
            caption=caption,
            state=state,
            rows=coverage_rows,
        ),
    ]


_WORST: dict[GateState, int] = {"n/a": 0, "ok": 1, "warn": 2, "fail": 3}


def _verdict(summary: Summary, place: Placement, scope: str) -> VerdictBand:
    """Return the verdict band at `place`: the verdict or classification; the
    `_promises` sentence, then, with a plan verdict, `Plan verdict: <VERDICT>,`
    and its `criteria_outcome`, joined by `. `, or None when neither gives a sentence;
    each gate tier's worst state and the `scope` suffix."""
    sentences = [_promises(summary, place)]
    if summary.verdict is not None:
        outcome = criteria_outcome(summary.criteria, job_scenarios(summary))
        sentences.append(f"Plan verdict: {summary.verdict.upper()}, {outcome}")
    tiers: list[tuple[str, GateState]] = []
    for tier, word, _ in TIERS:
        states = [g.state for g in summary.gates if g.tier == tier]
        tiers.append((word, max(states, key=_WORST.__getitem__, default="n/a")))
    return VerdictBand(
        word=summary.verdict or summary.classification,
        sentence=". ".join(s for s in sentences if s) or None,
        tiers=tiers,
        scope=scope,
    )


def _band_hazards(summary: Summary) -> str | None:
    """Return the verdict band's hazard line: the unpromised clauses of the
    `hazard_line` of the target with the most hazard kinds that count an
    outcome, the first by label of equals, after `ⓘ Unpromised on <target>: `,
    since the band's sentence already leads with a broken promise. None when
    no hazard row counts an outcome."""
    kinds: dict[str, set[str]] = {}
    for h in summary.hazards:
        if h.affected_repeats:
            kinds.setdefault(h.target_label, set()).add(h.kind)
    if not kinds:
        return None
    target = min(kinds, key=lambda t: (-len(kinds[t]), t))
    selected = {r.run_id for r in summary.runs if r.selected}
    line = hazard_line(
        target,
        [h for h in summary.hazards if h.target_label == target],
        [
            c
            for c in summary.semantics
            if c.run_id in selected and c.target_label == target
        ],
    )
    assert line is not None  # the target has hazard rows
    clauses = line.split("; unpromised: ", 1)[1]
    return f"{CHECK_GLYPHS['info']} Unpromised on {target}: {clauses}"


def _agent_kpis(summary: Summary, names: Sequence[str], scope: str) -> list[Kpi]:
    """Return the agent KPI tiles over the systems `names`, in that order, each
    left out without its input rows: the frontier of the agents sweep of
    `capacity_surface` with the most levels of each system, the first of
    equals, under the held line those sweeps share but their effective CPUs,
    or `held lines differ`, with each sweep's whole held line as a note; the
    p50 difference from node-local of that sweep at its first and last paired
    level that names no confound, under its cost rows counted by `_tile_state`;
    and the hazard kinds that count an outcome, with `scope` appended to its caption.
    A tile's `rows` are the scenarios of the rows it reads: the frontier tile's
    sweeps, the cost tile's cost rows, and the hazards tile's hazards that count
    an outcome. A tile copies text from the summary and ranks no system."""
    sweeps: dict[str, tuple[CapacitySurfaceRow, AgentScalingRow]] = {}
    for row, a in zip(summary.capacity_surface, summary.agent_scaling, strict=True):
        widest = sweeps.get(row.target_label)
        if row.sweep == "agents" and (
            widest is None or len(row.levels) > len(widest[0].levels)
        ):
            sweeps[row.target_label] = (row, a)
    found = [sweeps[n] for n in names if n in sweeps]
    tiles = []
    if found:
        # The caption leaves out effective CPUs, as `lead_map` does, so systems
        # that differ only in CPUs share a held line, and each note gives a
        # system's own.
        held = {
            None
            if row.held is None
            else row.held.short.removesuffix(
                f" · effective CPUs {row.held.effective_cpus}"
            )
            for row, _ in found
        }
        line = "held lines differ" if len(held) > 1 else held.pop()
        tiles.append(
            Kpi(
                id="frontier",
                title="Agents per node (slowdown rule)",
                value=None,
                caption=f"tested levels only; {line or 'held line not recorded'}",
                state=None,
                rows=sorted({row.scenario for row, _ in found}),
                lines=_first_four(
                    [
                        f"{row.target_label}"
                        f"{' (control)' if row.role == 'node-local control' else ''}"
                        f": {frontier_short(row, a.mixed)}"
                        for row, a in found
                    ]
                ),
                notes=[
                    f"held on {row.target_label}: "
                    + (
                        "not recorded"
                        if row.held is None
                        else row.held.short.removeprefix("held: ")
                    )
                    for row, _ in found
                ],
            )
        )
    by_cell = cell_costs(summary.agent_cost)
    costs = {
        row.target_label: [
            (s.level, cost)
            for s in row.levels
            if s.cell is not None
            and (cost := by_cell.get((s.cell, row.phase))) is not None
        ]
        for row, _ in found
    }
    every = [c for levels in costs.values() for _, c in levels]
    if every:
        lines = []
        for name, levels in costs.items():
            paired = [
                (n, c.cost_p50_ns) for n, c in levels if _tile_state(c) == "paired"
            ]
            if not paired:
                continue
            (n1, v1), (n2, v2) = paired[0], paired[-1]
            assert v1 is not None and v2 is not None  # a paired cost has its p50
            lines.append(
                f"{name}: {signed_duration(v1)} at {n1} → {signed_duration(v2)} at "
                f"{n2} agents/node"
            )
        states = Counter(_tile_state(c) for c in every)
        tiles.append(
            Kpi(
                id="cost",
                title="Difference from node-local at the same density (p50)",
                value=None,
                caption=f"{states['paired']} of {len(every)} levels paired, "
                f"{states['confounded']} confounded, "
                f"{states['hollow']} hollow, {states['unpaired']} unpaired",
                state=None,
                rows=sorted({c.scenario for c in every}),
                lines=_first_four(lines),
            )
        )
    if summary.hazards:
        selected = {r.run_id for r in summary.runs if r.selected}
        hit = [h for h in summary.hazards if h.affected_repeats]
        kinds = len({h.kind for h in hit})
        targets = len({h.target_label for h in hit})
        promised = sum(
            s.violations
            for s in summary.semantics
            if s.promised and s.run_id in selected
        )
        tiles.append(
            Kpi(
                id="hazards",
                title="Unpromised hazards",
                value=f"{_count(kinds, 'kind')} on {targets} of "
                f"{_count(len(names), 'target')}",
                caption=f"promised violations: {promised:,}{scope}",
                state=None,
                rows=sorted({h.scenario for h in hit}),
            )
        )
    return tiles


def _tile_state(cost: AgentCostRow) -> str:
    """Return the state in which the cost tile counts the `agent_cost` row
    `cost`: the first of its `cost_flags`, so a hollow row that names
    confounds counts as hollow, else its `state`, `paired` or `unpaired`."""
    return next(iter(cost_flags(cost)), cost.state)


def _first_four(lines: list[str]) -> list[str]:
    """Return the first 4 of `lines`, then `+<k> more` for the others."""
    return lines if len(lines) <= 4 else [*lines[:4], f"+{len(lines) - 4} more"]


_NAMED = 3
"""How many broken promises the verdict band names before `+<k> more promises`."""


def _promises(summary: Summary, place: Placement) -> str:
    """Return the verdict band's sentence on the promises of `summary`, or "".
    A promise is one promised property in one benchmark on one system, judged
    by `check_verdict` at one placement over every repeat, superseded attempt,
    and `agents_per_rank` level, as the scoreboard line sums them: the one that
    `promise_rows` gives with `place` first. Every broken promise reads
    `<property> in <benchmark> on <system> at <placement>, <counts>`, with `,
    <n> timed out` when some checks timed out, then `more_placements`, by
    violated share, the largest first, the first `_NAMED` by name after
    `Promise broken:` or `<k> promises broken:`, joined by ` · `, then `+<m>
    more promises`, or `+1 more promise`. With none broken, the promise with the
    largest share of timed-out checks reads `Promise inconclusive: <property> in
    <benchmark> on <system> at <placement>, <timed out> of <checked> checks timed
    out; the property was not observed to break`."""
    groups: dict[tuple[str, str, str], list[SemanticsRow]] = {}
    for s in summary.semantics:
        if s.promised:
            groups.setdefault((s.target_label, s.scenario, s.property), []).append(s)
    found: list[tuple[bool, float, str]] = []
    for (target, scenario, prop), rows in groups.items():
        if not (at := promise_rows(rows, (place.ranks, place.nodes))):
            continue
        v = check_verdict(at)
        bad = v.state == "broken"
        share = (v.violations if bad else v.timed_out) / max(v.checked, 1)
        words = f"{prop} in {scenario} on {target} at "
        words += f"{at[0].world_size}r·{at[0].num_nodes}n"
        if bad:
            words += f", {v.counts()}"
            words += f", {v.timed_out:,} timed out" if v.timed_out else ""
            words += more_placements(rows, at)
        else:
            words += f", {v.timed_out:,} of {v.checked:,} checks timed out"
        found.append((bad, share, words))
    worst = sorted(found, key=lambda p: (p[0], p[1]), reverse=True)
    broken = [words for bad, _, words in worst if bad]
    if not broken:
        return (
            f"Promise inconclusive: {worst[0][2]}; the property was not observed to "
            "break"
            if worst
            else ""
        )
    head = "Promise broken" if len(broken) == 1 else f"{len(broken)} promises broken"
    m = len(broken) - _NAMED
    more = [f"+{m} more promise{'s' * (m != 1)}"] if m > 0 else []
    return f"{head}: " + " · ".join([*broken[:_NAMED], *more])


def _rail_outcomes(
    summary: Summary, benchmark: str, p: Placement, held: Mapping[str, str]
) -> dict[str, list[tuple[Outcome, str]]]:
    record_groups: dict[tuple[str, Outcome, str], list[RunRow]] = {}
    for r in cellless_runs(summary, benchmark, p.label):
        if r.status != "ok":
            why = _word_reason(held, _run_values(r), failure_reason(r), False)
            record_groups.setdefault((r.target_label, r.status, why), []).append(r)
    groups = {k: attempt_keys(summary.attempts, rs) for k, rs in record_groups.items()}
    for m in recordless_jobs(summary, benchmark, p.label):
        why = _word_reason(held, m["params"], "missing record", True)
        keys = groups.setdefault((m["target"], "missing", why), set())
        keys |= attempt_keys(summary.attempts, (), [m])
    found: dict[str, set[tuple[Outcome, str]]] = {}
    for (target, status, why), keys in groups.items():
        if keys and (attempts := attempt_words(summary.attempts, keys)):
            why += f", {attempts}"
        found.setdefault(target, set()).add((status, why))
    return {n: sorted(pairs) for n, pairs in found.items()}


def _rail(
    summary: Summary,
    benchmark: str,
    variants: Sequence[Variant],
    benchmark_cells: Sequence[Cell],
    names: Sequence[str],
    places: Sequence[Placement],
) -> RailRow:
    """Return the rail row of `benchmark` from its headline variant. A system
    without a headline cell at a placement but with a cell of another part or
    variant there, among `benchmark_cells`, the benchmark's cells of every part,
    reads the reason `_elsewhere` gives it, as the scoreboard does."""
    head = variants[0] if variants else Variant([], {})
    phase = _phase(benchmark, head)
    cells = head.cells
    glyphs = {"failed": "×", "skipped": "⊘"}
    dots = {}
    reasons = {}
    having: set[str] = set()
    for p in places:
        _, have, floors = _here(benchmark, cells, p)
        having |= set(have) | set(floors)
        why = missing_reasons(summary, benchmark, p.label, head.held, phase)
        if cells:
            here = _cells_at(benchmark_cells, p)
            outcomes = reason_sets(summary, benchmark, p.label)
            why.update(_elsewhere(summary, benchmark, head, p, here, outcomes))
        why.update(floors)
        reasons[p.label] = {n: why.get(n, "no record") for n in names if n not in have}
        dots[p.label] = [
            "●"
            if n in have and have[n].solid
            else "◐"
            if n in have
            else "◌"
            if n in floors
            else glyphs.get(_strip_of(summary, benchmark, n, p, head.held), "○")
            if n in why
            else "○"
            for n in names
        ]
    check = check_summary(summary, benchmark)
    recorded = {r.target_label for r in summary.runs if r.scenario == benchmark}
    recorded.update(
        m["target"] for m in summary.missing_jobs if m["scenario"] == benchmark
    )
    return RailRow(
        name=benchmark,
        family=_family(benchmark),
        systems=[n for n in names if n in having],
        dots=dots,
        reasons=reasons,
        check="—" if check is None else check.glyph,
        recorded=sorted(recorded),
        outcomes={
            p.label: _rail_outcomes(summary, benchmark, p, head.held) for p in places
        },
    )


def _controls(summary: Summary, rail: Sequence[RailRow], names: Sequence[str]) -> str:
    """Return the harness controls line: how many systems ran `selftest.sleep`,
    and the timing and straggler gates that have a phase to count."""
    sleep = next(r for r in rail if r.name == "selftest.sleep")
    gates = {g.gate: g for g in summary.gates}
    clauses = [
        (
            f"Harness controls: selftest.sleep on {len(sleep.systems)} of "
            f"{len(names)} systems"
        )
    ]
    for name in ("timing good", "ranks kept pace"):
        gate = gates[name]
        if gate.state != "n/a":
            clauses.append(f"{name} {gate.count()}")
    return " · ".join(clauses)
