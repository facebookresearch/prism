# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The graphs page that `prism report --out` writes as `explorer/graphs.html`: a
shell of a top bar, a filter row, and a rail of benchmarks around three views, the
`overview.Overview`, the Board of benchmark tiles, and the Dossier of one benchmark,
whose charts `chart_rules.entry_charts` picks from the graph catalog, and a compare
drawer of pinned cells. `render_graphs` embeds them as JSON, and the page's script
filters and draws."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from typing import Any

from pydantic import SerializerFunctionWrapHandler, model_serializer

from prism_bench.dashboard.catalog import (
    CATALOG,
    CLAIMS,
    CONDITIONAL_WORK_PARAMS,
    HEADLINE,
)
from prism_bench.dashboard.chart_rules import (
    PARAM_WORDS,
    Cell,
    ChartSpec,
    ChecksSpec,
    ControlsSpec,
    CountersSpec,
    CumulativeSpec,
    Drawn,
    Held,
    LeadMapSpec,
    NumberRow,
    Part,
    SectionChartsSpec,
    StragglersSpec,
    System,
    _version,
    card_held,
    card_parts,
    catalog_key,
    check_matrix,
    entry_charts,
    headline_unit,
    meaning_of,
    numbers_table,
    part_charts,
    parts_of,
    pin_key,
    reason_messages,
    reasons_of,
    sectioned_job_parts,
    systems_of,
)
from prism_bench.dashboard.common import (
    CHECK_GLYPHS,
    CONFOUND_WORDS,
    CheckGlyph,
    CheckState,
    _View,
    capacity_sweeps,
    control_cell,
    headline_reads,
    job_link,
    targets,
    unknown_meaning,
)
from prism_bench.dashboard.drawer_data import (
    SeriesData,
    full_data_link,
    series_data,
    value_repeat,
)
from prism_bench.dashboard.explorer import ExplorerRun
from prism_bench.dashboard.glossary import term_links
from prism_bench.dashboard.overview import CardRef, Overview, overview
from prism_bench.dashboard.page import BADGES, STYLE, chart_script, embedded_json
from prism_bench.dashboard.run_page import (
    _STYLE,
    FAMILIES,
    CapacityLine,
    _family,
    _text,
    capacity_line,
    coord_texts,
    run_part_key,
)
from prism_bench.plan.evaluate import Verdict, own_criteria
from prism_bench.record import Role
from prism_bench.scenarios import load_scenario
from prism_bench.scenarios.agent import AGENT_STEP_MODEL
from prism_bench.scenarios.coord import mount_class
from prism_bench.summary import (
    SIZES,
    Summary,
    cell_costs,
    cost_answer,
    criterion_line,
    defect_cells,
    defect_text,
    job_scenarios,
    param_text,
    scaling_answer,
    several_targets,
    size_label,
    toolchain_scope,
    unsettled_cells,
    unsettled_text,
)


class SweepHead(CapacityLine):
    """The header line of one agents sweep on a capacity card, with `pins`, the
    `pin_key` of each of its level cells on the card, so the page shows only
    the lines of the sweeps its capacity charts draw at the card's picks."""

    pins: list[str]


class GraphPart(_View):
    """One card: the part's id, its heading and variant chips in `words`,
    what one op of it is, and its catalog charts: the lead, the support
    charts with data, whether the lead is the one-point fallback, why each
    other support chart is left out, the params any of its charts holds,
    each with one picker on the card (`card_held`), the catalog question,
    the work params and other non-default params that every cell holds at one
    value as `name value` chips, what the card leaves out, the captions it must
    print, its numbers table, and, when the part's catalog support names the
    mount table, each NFS system's value of each `MOUNT_KEYS` option, as
    `_mounts` gives it. A card with capacity charts holds the header line of
    each sweep they can draw in `capacity`, and an `agent.tools` card the
    `_tool_lines` of its cells in `tools`. `role` is the role of a neighbor job
    that the part's cells hold, which the page's JSON leaves out when None."""

    id: str
    words: tuple[str, ...]
    meaning: str
    lead: Drawn
    support: list[Drawn]
    fallback_used: bool
    footnotes: list[str]
    held: list[Held]
    question: str
    held_chips: list[str]
    left_out: str
    captions: list[str]
    numbers: list[NumberRow]
    unit: str
    mounts: list[tuple[str, str, str]]
    capacity: list[SweepHead]
    tools: list[str]
    role: Role | None = None

    @model_serializer(mode="wrap")
    def _without_empty_role(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        doc: dict[str, Any] = handler(self)
        if self.role is None:
            doc.pop("role", None)
        return doc


class GraphBenchmark(_View):
    """One scenario, its family, its cards, by placement and system the promised
    property behind a critical check there, as `_broken` picks it, and whether
    its headline ranks systems, `Headline.ranks_systems`."""

    name: str
    family: str
    parts: list[GraphPart]
    broken: dict[str, dict[str, str]]
    ranks_systems: bool


class PinTarget(_View):
    """What the compare drawer and the answer tiles give for one pinnable cell:
    its system, its label, such as `metadata.create create · fsync_dir=true ·
    8r·2n`, with the fio job as `job=<card>` when the benchmark has two or more
    job cards and the scenario version as `v<n>` when its pins hold two or more
    versions, both before the placement, the `full_data_link` query that opens
    it with those values picked, which the drawer shows for
    a cell without series data, and the `job` URL of the repeat the drawer draws,
    named by its record, `rid`, and the index of its phase there, `ph`. `facts`
    opens the job page at Nodes. Both URLs are empty without a job page.
    `partner` is the pin of a shared agent cell's node-local cell, as
    `cell_costs` pairs them, which the drawer draws beside it. The drawer reads
    each pin's placement from its label's last ` · ` part."""

    system: str
    label: str
    link: str
    job: str
    facts: str
    partner: str | None = None


class GraphsView(_View):
    """What the graphs page shows: its title, each run's id and name, for the
    links to its numbers, every system, in the order of the run of its first
    cell, then by name, every benchmark in the run page's family order, and the
    Overview, with the claim templates and the `CHECK_GLYPHS` pairs, worst
    first, a list because the page's JSON sorts object keys. For the compare
    drawer, `pins` holds every charted cell by its `pin_key`, and `series_data`
    holds the drawer charts for every cell pinned by a scoreboard row or
    ranking selection, including their node-local partners.
    `straggler_links` gives the system and job page Nodes href by cell key for
    each stragglers row and linked section with a drawn repeat. The href is
    empty when the repeat has no job page.
    `worst_links` gives, by cell key, the job page href of the repeat that holds
    a stragglers row's `worst` op, at that row's phase, and is empty for that
    key when the repeat has no job page.
    `questions` holds every benchmark's catalog question, for the header
    of one without charts, `param_words` how a chip or select names a param,
    `confound_words` how a confounds chip names a client key, and
    `size_params` the byte-count params, whose held value an axis chart's title
    names, such as `Read throughput at 64 MiB`. `uncharted` holds, for each
    benchmark without a card whose records hold `semantics` rows, as when every
    record failed on a broken promise, the check matrix of those rows at every
    placement, which its Dossier draws. `messages` holds the `reason_messages`
    of the summary, the whole message behind each failed or skipped reason,
    which the tooltip of that reason gives. `criteria` holds, by benchmark, the
    result of each of the plan's own criteria on each cell of a job of it, in
    plan order, as its verdict, its badge words, and its `criterion_line`, then
    a `fail` line per cell with `defects`, as `defect_text` words it, and an
    `inconclusive` line per cell of `unsettled_cells`, as `unsettled_text`
    words it, with or without a plan, which the Dossier lists under the
    question."""

    title: str
    runs: list[tuple[str, str]]
    systems: list[System]
    benchmarks: list[GraphBenchmark]
    overview: Overview
    claims: dict[str, str]
    check_glyphs: list[tuple[CheckState, CheckGlyph]]
    pins: dict[str, PinTarget]
    series_data: dict[str, SeriesData]
    straggler_links: dict[str, tuple[str, str]]
    worst_links: dict[str, str]
    questions: dict[str, str]
    param_words: dict[str, str]
    confound_words: dict[str, str]
    size_params: list[str]
    uncharted: dict[str, ChecksSpec]
    messages: dict[str, dict[str, dict[str, str]]]
    criteria: dict[str, list[tuple[Verdict, str, str]]]


def _scaling_captions(summary: Summary, found: Part) -> list[str]:
    """Return the `cost_answer` of the `agent_cost` rows whose shared cell and
    phase are among the cell and phase pairs of the card `found`, then the
    `scaling_answer` of each `agent_scaling` row with a level whose cell and
    the row's phase are among them, so the Dossier states the difference from
    node-local at the same density before the sweep's verdict."""
    cells = {(c.row.cell, c.row.phase) for c in found.cells}
    return [
        *cost_answer(
            [c for c in summary.agent_cost if (c.shared_cell, c.phase) in cells],
            summary.cells,
        ),
        *(
            scaling_answer(a)
            for a in summary.agent_scaling
            if any((lvl.cell, a.phase) in cells for lvl in a.levels)
        ),
    ]


def _capacity_lines(summary: Summary, found: Part) -> list[SweepHead]:
    """Return the `capacity_line` of each sweep of `capacity_sweeps` among the
    cells of the card `found`, over the checks of the selected records, with
    the pins of its levels' cells."""
    selected = {r.run_id for r in summary.runs if r.selected}
    pins = {c.row.cell: pin_key(c.row) for c in found.cells}
    return [
        SweepHead(
            **capacity_line(row, a, summary.semantics, selected).model_dump(),
            pins=[pins[x.cell] for x in row.levels if x.cell in pins],
        )
        for row, a in capacity_sweeps(
            summary.capacity_surface,
            summary.agent_scaling,
            {c.row.cell for c in found.cells},
        )
    ]


def _tool_lines(
    summary: Summary,
    runs: Sequence[ExplorerRun],
    systems: Sequence[System],
    cells: Sequence[Cell],
) -> list[str]:
    """Return a line per system of `cells`, in the order of `systems`:
    `<system>: tools differ: ` and the scope of each `mixed toolchain` finding
    on one of its cells, else the tool versions that the nodes of its records
    identified, each tool a node could not read as its name and error, or
    `version not printed` when it printed none, else `tool identity not
    recorded`. A scope is on a cell when it opens with the cell's
    `toolchain_scope` of a tool its nodes named or `libc`. The page reads the
    finding and never compares the tools itself."""
    facts = {r.summary.run_id: r.node_facts or [] for run in runs for r in run.records}
    repeats = {
        pin_key(c.summary): [rep.summary.run_id for rep in c.repeats]
        for run in runs
        for c in run.cells
    }
    lines = []
    labels = {c.row.target_label for c in cells}
    for system in (s.name for s in systems if s.name in labels):
        mine = [c for c in cells if c.row.target_label == system]
        tools = [
            t
            for c in mine
            for run_id in repeats[pin_key(c.row)]
            for node in facts[run_id]
            for t in node.tools
        ]
        names = dict.fromkeys(["libc", *(t.name for t in tools)])
        heads = tuple(
            toolchain_scope(c.row.cell_label, system, name)
            for c in mine
            for name in names
        )
        differ = [
            scope
            for f in summary.findings
            if f.kind == "mixed toolchain" and f.target == system
            for scope in f.scopes
            if scope.startswith(heads)
        ]
        versions = dict.fromkeys(
            t.version or f"{t.name}: {t.error or 'version not printed'}" for t in tools
        )
        if differ:
            lines.append(f"{system}: tools differ: {'; '.join(differ)}")
        else:
            words = " · ".join(versions) or "tool identity not recorded"
            lines.append(f"{system}: {words}")
    return lines


def _why_captions(benchmark: str, part: str) -> list[str]:
    """Return the `Headline.why_for` of `benchmark` at `part`'s phase when it
    says anything, so the card says why the scoreboard and the answers can rank
    systems apart."""
    head = HEADLINE.get(benchmark)
    if head is not None and (why := head.why_for(part.split()[0])):
        return [why]
    return []


def graphs_view(
    runs: Sequence[ExplorerRun], summary: Summary, title: str
) -> GraphsView:
    """Return the `GraphsView` of `runs` and `summary`, titled `title`: the charts
    read the summary's cells and their evidence, and `runs` give the
    systems' order, a target whose every record failed included, so its checks
    and reasons show. A part with no chart is left out. Raises nothing."""
    first: dict[str, int] = {}
    for i, run in enumerate(runs):
        for c in run.cells:
            first.setdefault(c.summary.target_label, i)
        for r in run.records:
            first.setdefault(r.summary.target_label, i)
    entries = targets(summary)
    systems = systems_of(
        {s: entries[s] for s in sorted(first, key=lambda s: (first[s], s))}
    )
    families = [f for f, _ in FAMILIES]
    scans = {
        c.summary.cell: [r.scans for r in c.repeats if r.scans is not None]
        for run in runs
        for c in run.cells
    }
    benchmarks = []
    all_parts = parts_of(summary)
    for name, parts in all_parts.items():
        if name not in CATALOG:
            continue
        cards = []
        reads: dict[str, bool] = {}
        head = HEADLINE.get(name)
        entry = CATALOG[name]
        sections = entry.section_param
        for part, found in (
            sectioned_job_parts(parts, sections) if sections else card_parts(parts)
        ).items():
            charts = (
                [] if sections else part_charts(name, part, found, systems, summary)
            )
            if (
                not charts
                and not sections
                and any(not control_cell(c.params) for c in found.cells)
            ):
                continue
            got = entry_charts(
                name, part, found, charts, systems, summary, scans, all_parts
            )
            if got is None:
                continue
            part_left_out = entry.part_left_out.get(catalog_key(part), "")
            capacity = any(
                isinstance(d.spec, ChartSpec) and d.spec.x.param == "agents_per_node"
                for d in (got.lead, *got.support)
            )
            cards.append(
                GraphPart(
                    id=part,
                    words=found.words,
                    meaning=_meaning(found.cells),
                    lead=got.lead,
                    support=got.support,
                    fallback_used=got.fallback_used,
                    footnotes=got.footnotes,
                    held=card_held([got.lead, *got.support], found.cells),
                    question=entry.question,
                    held_chips=_held_chips(name, found.cells),
                    left_out=f"{entry.left_out} {part_left_out}".strip(),
                    captions=[
                        *entry.captions,
                        *_scaling_captions(summary, found),
                        *_why_captions(name, part),
                    ],
                    numbers=numbers_table(
                        name,
                        found.cells,
                        summary.semantics,
                        summary.hazards,
                        [got.lead, *got.support],
                    ),
                    unit=headline_unit(name, found.cells),
                    mounts=_mounts(runs, name, found.cells) if got.mounts else [],
                    capacity=_capacity_lines(summary, found) if capacity else [],
                    tools=_tool_lines(summary, runs, systems, found.cells)
                    if name == "agent.tools"
                    else [],
                    role=found.cells[0].row.role,
                )
            )
            reads[part] = headline_reads(head, [c.row for c in found.cells])
        # A part that the headline reads leads (`headline_reads`), then the held
        # phase's card, else the first `otherwise` phase's, as the scoreboard row
        # reads them.
        lead = [head.held.get("phase")] if head else []
        if head and not any(g.id.split()[0] in lead for g in cards):
            lead = list(head.otherwise)
        cards.sort(
            key=lambda g: (
                not reads[g.id],
                lead.index(w) if (w := g.id.split()[0]) in lead else len(lead),
            )
        )
        if cards:
            benchmarks.append(
                GraphBenchmark(
                    name=name,
                    family=_family(name),
                    parts=cards,
                    broken=_broken(summary, name),
                    ranks_systems=name not in HEADLINE or HEADLINE[name].ranks_systems,
                )
            )
    order = [*families, "Other"]
    benchmarks.sort(key=lambda b: (order.index(b.family), b.name))
    carded = {b.name for b in benchmarks}
    uncharted: dict[str, ChecksSpec] = {}
    for name in CATALOG:
        sem = [s for s in summary.semantics if s.scenario == name]
        if name not in carded and sem:
            uncharted[name] = check_matrix(
                summary, systems, name, "checks", sem, True, reasons_of(summary, name)
            )
    jobs = {}
    repeat_links: dict[tuple[str, str], str | None] = {}
    for run in runs:
        records = {r.summary.run_id: r.summary for r in run.records}
        for c in run.cells:
            if c.repeats:
                pin = pin_key(c.summary)
                for rep in c.repeats:
                    record = records[rep.summary.run_id]
                    repeat_links[pin, record.run_id] = job_link(
                        record.run_id, record.scenario, rep.phase_index
                    )
                picked = c.repeats[value_repeat(c)]
                jobs[pin] = repeat_links[pin, picked.summary.run_id]
    cells = {pin_key(c.summary): c for run in runs for c in run.cells}
    versions = {
        pin_key(c.row): c.version
        for parts in all_parts.values()
        for part in parts.values()
        for c in part.cells
    }
    pin_of = {(c.cell, c.phase): pin_key(c) for c in summary.cells}
    partners = {
        pin_of[key]: pin_of[(row.local_cell, row.phase)]
        for key, row in cell_costs(summary.agent_cost).items()
        if row.local_cell is not None
    }
    pins = {}
    straggler_links: dict[str, tuple[str, str]] = {}
    worst_links: dict[str, str] = {}
    for b in benchmarks:
        holding = [r.id for r in runs if b.name in r.benchmarks]
        section = CATALOG[b.name].section_param
        name_job = section is not None and len(b.parts) > 1
        card_coords = []
        for card in b.parts:
            coords = {n.pin: n.params for n in card.numbers}
            for d in (card.lead, *card.support):
                if isinstance(d.spec, SectionChartsSpec):
                    for _, plots in d.spec.panels:
                        for plot in plots:
                            for mark in plot.table:
                                coords.setdefault(mark.pin, {})
                elif isinstance(d.spec, StragglersSpec):
                    worst_links.update(
                        (r.pin, repeat_links.get((r.pin, r.worst.run_id)) or "")
                        for r in d.spec.rows
                        if r.worst is not None
                    )
                    linked = {r.pin for r in d.spec.rows}
                    linked.update(
                        pin
                        for _, places in d.spec.section_links
                        for place_pins in places.values()
                        for pin in place_pins
                    )
                    straggler_links.update(
                        (
                            pin,
                            (
                                cells[pin].summary.target_label,
                                f"{jobs[pin]}#nodes-view" if jobs[pin] else "",
                            ),
                        )
                        for pin in linked
                        if pin in jobs
                    )
            card_coords.append((card, coords))
        name_version = (
            len({versions[pin] for _, coords in card_coords for pin in coords}) > 1
        )
        for card, coords in card_coords:
            for pin, values in coords.items():
                cell = cells[pin]
                params = dict(values)
                run_part = run_part_key(cell)
                label = " · ".join(card.words)
                if section:
                    params.pop(section, None)
                    label = run_part.label
                words = [
                    f"{b.name} {label}",
                    *(f"{k}={v}" for k, v in params.items()),
                ]
                picks = coord_texts(cell, [*params, "job"] if name_job else params)
                if name_job:
                    words.append(f"job={card.words[0]}")
                if name_version:
                    version = versions[pin]
                    words.append(_version(version))
                    picks["scenario_version"] = _text("scenario_version", version)
                row = cell.summary
                place = f"{row.world_size}r·{row.num_nodes}n"
                job = jobs.get(pin) or ""
                pins[pin] = PinTarget(
                    system=row.target_label,
                    label=" · ".join([row.target_label, *words, place]),
                    link=full_data_link(
                        holding,
                        b.name,
                        run_part.id,
                        picks,
                    ),
                    job=job,
                    facts=f"{job}#nodes-view" if job else "",
                    partner=partners.get(pin),
                )
    refs = [
        CardRef(
            benchmark=b.name,
            key=f"{b.name}:{card.id}",
            pins=frozenset(n.pin for n in card.numbers),
            held=tuple(h.param for h in card.held if h.param != "scale"),
            drawn=tuple(_drawn_pins(d, card.lead) for d in (card.lead, *card.support)),
        )
        for b in benchmarks
        for card in b.parts
    ]
    ov = overview(summary, systems, all_parts, refs)
    # The drawer draws the cells pinned by the scoreboard, including every
    # level of a row read by difference from node-local, and by ranking selections
    # of scoreboard variants. It also draws their node-local partners. Any other pin
    # links to its full data.
    rows = [
        *(r for rows in ov.boards.values() for r in rows),
        *(
            s.row
            for at in ov.selections.values()
            for s in at.values()
            if s.row.ranks_systems and any(c.value is not None for c in s.row.cells)
        ),
    ]
    keys = {
        c.pin
        for r in rows
        for x in (r, *r.levels)
        for c in x.cells
        if c.pin is not None
    }
    keys |= {
        partner
        for key in keys
        if (partner := partners.get(key)) is not None and partner in pins
    }
    scenarios = job_scenarios(summary)
    many_targets = several_targets(summary.criteria)
    criteria: dict[str, list[tuple[Verdict, str, str]]] = {}
    for result in own_criteria(summary.criteria):
        if (scenario := scenarios.get(result.job)) is not None:
            line = criterion_line(result, many_targets)
            badge = BADGES[result.verdict]
            criteria.setdefault(scenario, []).append((result.verdict, badge, line))
    for row in defect_cells(summary.cells):
        criteria.setdefault(row.scenario, []).append(
            ("fail", BADGES["fail"], defect_text(row))
        )
    for row in unsettled_cells(summary.cells):
        criteria.setdefault(row.scenario, []).append(
            ("inconclusive", BADGES["inconclusive"], unsettled_text(row))
        )
    return GraphsView(
        title=title,
        runs=[(r.id, r.name) for r in runs],
        systems=systems,
        benchmarks=benchmarks,
        overview=ov,
        claims=CLAIMS,
        check_glyphs=list(CHECK_GLYPHS.items()),
        pins=pins,
        series_data=series_data(runs, keys),
        straggler_links=straggler_links,
        worst_links=worst_links,
        questions={name: entry.question for name, entry in CATALOG.items()},
        param_words=PARAM_WORDS,
        confound_words=CONFOUND_WORDS,
        size_params=sorted(SIZES),
        uncharted=uncharted,
        messages=reason_messages(summary),
        criteria=criteria,
    )


def _drawn_pins(d: Drawn, lead: Drawn) -> frozenset[str]:
    """Return the `pin_key` of every cell that drawn chart `d` can draw, none
    for a check matrix, a cumulative chart, a counters table, a lead map,
    a stragglers chart, or a stat-lines support chart. When stat lines lead,
    the selection opens on a panel of those statistics. A delay ladder also
    includes the cell of a row whose every stat is censored."""
    spec = d.spec
    stats = lead.spec.stats if isinstance(lead.spec, ChartSpec) else ()
    if isinstance(spec, ChartSpec):
        return (
            frozenset(pt.pin for s in spec.series for pt in s.points)
            if spec.stats == stats
            else frozenset()
        )
    if stats:
        return frozenset()
    if isinstance(
        spec,
        ChecksSpec
        | CumulativeSpec
        | CountersSpec
        | LeadMapSpec
        | StragglersSpec
        | SectionChartsSpec,
    ):
        return frozenset()
    if isinstance(spec, ControlsSpec):
        return frozenset(r.pin for r in spec.rows)
    return frozenset(m.pin for r in spec.rows for m in r.marks) | {
        r.pin for r in spec.rows if r.pin
    }


MOUNT_KEYS: dict[str, tuple[str, ...]] = {
    "metadata.stat": (
        "acregmin",
        "acregmax",
        "acdirmin",
        "acdirmax",
        "lookupcache",
        "nocto",
    ),
    "coord.visibility": ("acdirmin", "acdirmax", "lookupcache"),
    "swarm.board": ("acregmin", "acregmax", "lookupcache"),
}
"""The NFS mount options a benchmark's mount table shows, from the catalog."""


def _mounts(
    runs: Sequence[ExplorerRun], benchmark: str, cells: Sequence[Cell]
) -> list[tuple[str, str, str]]:
    """Return the system, option, and value of each `MOUNT_KEYS` option of
    `benchmark` on each NFS system with a cell, from the options in force on
    each node of its selected records, the `effective_options` of their first
    target's mount: a valueless option reads `set`, one the mount does not print
    `not set`, every option of a record without them `not recorded`, and values
    that differ between nodes or records join with ` / `. A system off NFS has
    no entry."""
    keys = MOUNT_KEYS.get(benchmark, ())
    nfs = [c.row.target_label for c in cells if mount_class(c.row.fs_type) == "nfs"]
    out = []
    for system in dict.fromkeys(nfs):
        node_facts = [
            r.node_facts or []
            for run in runs
            for r in run.records
            if r.summary.selected
            and r.summary.scenario == benchmark
            and r.summary.target_label == system
        ]
        opts: list[dict[str, str] | None] = []
        for nodes in node_facts:
            held = [
                m.effective_options
                for f in nodes
                for m in f.mounts[:1]
                if m is not None and m.effective_options is not None
            ]
            opts += held or [None]
        for k in keys:
            seen = {
                "not recorded" if o is None else o.get(k, "not set") or "set"
                for o in opts
            }
            out.append((system, k, " / ".join(sorted(seen))))
    return out


def _held_chips(benchmark: str, cells: Sequence[Cell]) -> list[str]:
    """Return `name value` for each param that every cell of a part holds at one
    value other than null, skipping its default unless the entry's `work_params`
    names it, by name. A conditional param shows only if at least one cell
    holds a value of the other param that enables its chip."""
    fields = load_scenario(benchmark).Params.model_fields
    work_params = CATALOG[benchmark].work_params
    chips = []
    for k in sorted({k for c in cells for k in c.params}):
        condition = CONDITIONAL_WORK_PARAMS.get((benchmark, k))
        if condition is not None:
            enabling_param, enables = condition
            if not any(
                enables(param_text(setting))
                for c in cells
                if (setting := c.params.get(enabling_param)) is not None
            ):
                continue
        values = {param_text(c.params.get(k)) for c in cells}
        field = fields.get(k)
        default = None if field is None or field.is_required() else field.default
        default = getattr(default, "value", default)
        if len(values) == 1 and all(c.params.get(k) is not None for c in cells):
            text = values.pop()
            if not text:
                continue
            plain = isinstance(default, str | int | float | list)
            if k in work_params or not plain or text != param_text(default):
                v = cells[0].params[k]
                sized = k in SIZES and isinstance(v, int) and not isinstance(v, bool)
                chips.append(f"{k} {size_label(v) if sized else text}")
    return chips


def _broken(summary: Summary, benchmark: str) -> dict[str, dict[str, str]]:
    """Return, by placement and target label, the property of `benchmark`'s
    `semantics` rows, superseded attempts included, behind a critical check
    there: the first promised one with a violation, else the first promised one
    that timed out."""
    rows = [s for s in summary.semantics if s.scenario == benchmark and s.promised]
    out: dict[str, dict[str, str]] = {}
    for s in [*(s for s in rows if s.violations), *(s for s in rows if s.timed_out)]:
        place = f"{s.world_size}r·{s.num_nodes}n"
        out.setdefault(place, {}).setdefault(s.target_label, s.property)
    return out


def _meaning(cells: Sequence[Cell]) -> str:
    """Return what one op of the card of `cells` is, as every one of its records'
    `workload` names it, else why the card cannot say, so a record of an older
    PRISM or scenario version never takes the op of this build."""
    m = meaning_of(cells)
    return f"One op is {m.op}." if m.op else f"{unknown_meaning(m, cells[0].row.role)}."


_TERMS = (
    "Median",
    "Spread",
    "Hollow mark",
    "Throughput",
    "Op rate",
    "p50, p90, p99, p99.9",
    "Per-rank completion time",
    "Rank",
    "Repeat",
    "Caveat",
    "Attempt",
    "Campaign",
    AGENT_STEP_MODEL.capitalize(),
    "Agents per node",
    "Promise",
    "Violation",
    "Witness",
    "Hazard",
    "Lost append",
    "Lock wait",
    "Starved contender",
    "Fairness",
    "First-try stale",
    "Poller spread",
    "Held writer",
    "Copy over the live file",
    "Key directories",
    "Silly rename",
    "write_visible",
)
"""The glossary terms the graphs page uses."""


def evidence_span(summary: Summary) -> str:
    """Return when the records ran, from the first start to the last finish, in
    UTC minutes, the page's freshness stamp. Raises nothing."""
    if not summary.runs:
        return "no records"
    first = min(r.started_at for r in summary.runs)
    last = max(r.finished_at for r in summary.runs)
    a, b = f"{first:%Y-%m-%d %H:%M}", f"{last:%Y-%m-%d %H:%M}"
    if a[:10] == b[:10]:
        b = b[11:]
    return f"Evidence {a} – {b} UTC"


def render_graphs(runs: Sequence[ExplorerRun], summary: Summary, title: str) -> str:
    """Return the graphs page as one HTML document that loads nothing, dark unless
    the reader picks the light theme. The `GraphsView` of `runs` and `summary`,
    titled `title`, is embedded as JSON in the
    `<script type="application/json" id="graphs-view">` element, and the page's
    text comes only from it or from constants. Its script keeps the view, the
    hidden systems, the placement, the picked benchmarks, the KPI filter, the
    fill mode, the expanded rows, the rail's benchmark, the theme, each lead
    chart's held values and hidden facet values, and the compare drawer's pins,
    state, and toggles in the URL. Raises `IoError` kind `io_error` as
    `chart_script` does."""
    data = embedded_json(graphs_view(runs, summary, title).model_dump(mode="json"))
    script = chart_script("graphs.js")
    return (
        '<!doctype html><html lang="en" data-theme="dark"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>PRISM graphs</title><style>{STYLE}{_STYLE}{_CSS}</style></head>"
        '<body><header class="top">'
        '<button id="railbtn" type="button" aria-controls="rail" aria-expanded="false">Rail</button>'
        f"<b>PRISM ▸ {escape(title)}</b>"
        f'<span class="stamp">{escape(evidence_span(summary))}</span>'
        '<nav id="tabs" role="tablist"></nav>'
        '<nav><a href="index.html">All runs</a><a href="glossary.html">Glossary</a>'
        '<a href="../evidence.html">evidence↗</a></nav>'
        '<button id="theme" type="button"></button>'
        '<button id="copy" type="button">Copy link</button></header>'
        '<div id="filters"></div><div class="shell"><aside id="rail"></aside>'
        '<main><div id="overview"></div><div id="families"></div>'
        f'<footer class="terms">{term_links(_TERMS)}</footer></main></div>'
        '<section id="drawer" aria-label="Compare drawer"></section>'
        f'<script type="application/json" id="graphs-view">{data}</script>'
        f"<script>{script}</script></body></html>\n"
    )


_CSS = (
    "body{font-size:13px;line-height:18px}"
    ".top{position:sticky;top:0;z-index:4;height:48px;box-sizing:border-box;"
    "display:flex;align-items:center;gap:16px;padding:0 16px;background:var(--surface);"
    "border-bottom:1px solid var(--grid);white-space:nowrap}"
    ".top nav{display:flex;gap:16px}.top a{color:var(--ink2);text-decoration:none}"
    ".top a:hover{color:var(--ink1)}#theme{margin-left:auto}"
    "button{font:inherit;color:var(--ink2);background:none;border:1px solid var(--grid);"
    "border-radius:4px;padding:2px 8px;cursor:pointer}"
    "button[aria-pressed=true]{color:var(--ink1);background:var(--surface2);"
    "border-color:var(--axis)}button:focus-visible,input:focus-visible,"
    "summary:focus-visible{outline:2px solid var(--ink2);outline-offset:1px}"
    "#tabs button{border:none;border-bottom:2px solid transparent;border-radius:0;"
    "padding:12px 8px 10px}#tabs button[aria-selected=true]{color:var(--ink1);"
    "border-bottom-color:var(--ink1);background:none}"
    "#filters{position:sticky;top:48px;z-index:3;height:44px;box-sizing:border-box;"
    "display:flex;align-items:center;gap:16px;padding:0 16px;background:var(--page);"
    "border-bottom:1px solid var(--grid);white-space:nowrap}#filters>*{flex-shrink:0}"
    "#filters.scroll{overflow-x:auto;overflow-y:hidden}"
    "#filters.scroll .pickmenu .panel{position:fixed}"
    "#filters select{font:inherit;color:var(--ink1);background:var(--surface);"
    "border:1px solid var(--grid);border-radius:4px;max-width:220px}"
    ".pickmenu.systems summary svg{width:12px;height:12px;vertical-align:-2px}"
    ".pickmenu.systems .panel{width:320px}"
    ".chips,.seg{display:flex;align-items:center;gap:4px}.chips button[aria-pressed=true]{"
    "color:var(--ink1);background:var(--surface2);border-color:var(--axis)}"
    ".chips button{display:inline-flex;align-items:center;gap:4px}.chips b,.seg b{"
    "margin-right:4px;color:var(--ink3);font-size:11px;letter-spacing:.08em;"
    "text-transform:uppercase;font-weight:600}"
    ".seg button{border-radius:0;margin-left:-1px}"
    ".pickmenu{position:relative}.pickmenu summary{cursor:pointer;color:var(--ink2);"
    "border:1px solid var(--grid);border-radius:4px;padding:2px 8px;list-style:none}"
    ".pickmenu .panel{position:absolute;top:28px;left:0;z-index:5;width:280px;"
    "max-height:480px;overflow:auto;padding:8px;background:var(--surface);"
    "border:1px solid var(--axis);border-radius:4px;display:flex;flex-direction:column;"
    "gap:4px}.pickmenu .chips{flex-wrap:wrap}.pickmenu label{display:block}"
    "input[type=search]{font:inherit;color:var(--ink1);background:var(--surface);"
    "border:1px solid var(--grid);border-radius:4px;padding:2px 8px}"
    ".shell{display:grid;grid-template-columns:232px minmax(0,1fr)}"
    "#rail{position:sticky;top:92px;height:calc(100vh - 92px);overflow:auto;"
    "box-sizing:border-box;padding:8px;border-right:1px solid var(--grid);"
    "background:var(--surface)}#rail input{width:100%;box-sizing:border-box}"
    "#rail .fam summary{margin-top:8px;color:var(--ink3);font-size:11px;"
    "letter-spacing:.08em;text-transform:uppercase;font-weight:600}"
    ".rail-row{display:grid;grid-template-columns:1fr auto 14px;gap:6px;"
    "align-items:center;width:100%;border:none;border-radius:4px;padding:2px 4px;"
    "text-align:left;color:var(--ink2)}.rail-row[aria-current=true]{"
    "background:var(--surface2);color:var(--ink1)}"
    ".rail-row .name{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;"
    "min-width:0;font-size:12px;line-height:14px}"
    ".rail-reason{grid-column:1/-1;min-width:0;white-space:nowrap;overflow:hidden;"
    "text-overflow:ellipsis;font-size:11px;line-height:13px}"
    "#rail.many .rail-row{grid-template-columns:1fr 14px}"
    "#rail.many .rail-row .dots{grid-row:2;grid-column:1/-1}"
    ".dots{display:flex;gap:2px}.dot{width:6px;height:6px;border-radius:50%;"
    "border:1px solid var(--c)}.dot.solid{background:var(--c)}.dot.half{"
    "background:linear-gradient(90deg,var(--c) 50%,transparent 50%)}"
    ".dot.empty{border-color:var(--ink3)}.dot.floor{border-style:dotted}"
    ".dot.failed,.dot.skipped{width:auto;height:auto;border:0;border-radius:0;"
    "font-size:11px;font-style:normal;line-height:1;color:var(--ink3)}"
    ".dot.failed{color:var(--crit)}"
    ".dot.control{background:var(--ink3);border-color:var(--ink3);transform:scale(.5)}"
    ".dot.muted{--c:var(--ink3);opacity:.5}"
    ".dot.failed.muted,.dot.skipped.muted{color:var(--ink3)}"
    ".c1{--c:var(--s1)}.c2{--c:var(--s2)}.c3{--c:var(--s3)}.c4{--c:var(--s4)}"
    "main{max-width:none;margin:0;padding:0 24px 48px;min-width:0}"
    ".verdict-band{min-height:64px;box-sizing:border-box;display:flex;"
    "align-items:center;flex-wrap:wrap;padding:8px 0;gap:0 16px;"
    "border-bottom:1px solid var(--grid)}"
    ".verdict-band .hazards{flex-basis:100%;padding-bottom:8px;color:var(--ink2)}"
    ".verdict-band .word{font-size:15px;"
    "text-transform:uppercase;letter-spacing:.04em}.verdict-band .sentence{flex:1;"
    "color:var(--ink2)}.tiers{display:flex;gap:16px;color:var(--ink2)}"
    ".verdict-band .word .scope{font-size:11px;font-weight:400;"
    "text-transform:none;letter-spacing:normal;color:var(--ink2)}"
    ".tier.fail,.st.fail{color:var(--crit)}.tier.warn,.st.warn{color:var(--warn)}"
    ".tier.ok,.st.ok{color:var(--good)}"
    ".kpis{min-height:88px;box-sizing:border-box;display:grid;"
    "grid-template-columns:repeat(4,1fr);gap:16px;padding:8px 0}"
    ".kpi{display:flex;flex-direction:column;align-items:flex-start;gap:2px;"
    "text-align:left;padding:8px 12px;background:var(--surface)}"
    ".kpi small{color:var(--ink3);font-size:11px;letter-spacing:.08em;"
    "text-transform:uppercase}.kpi b{font-size:20px;line-height:24px;color:var(--ink1);"
    "font-variant-numeric:tabular-nums}.kpi .cap{color:var(--ink3);font-size:11px;"
    "line-height:14px}.kpi{min-width:0}"
    ".kpis.agent{height:auto;grid-template-columns:repeat(4,1fr);padding-top:0}"
    ".kpi .line{max-width:100%;font-size:13px;line-height:16px;color:var(--ink1);"
    "white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
    ".leadmaps{margin-top:16px}table.lead th{white-space:pre-line}"
    "table.lead td.fill{background:color-mix(in srgb,var(--c) 25%,transparent)}"
    "section.board{margin:16px 0 0;padding:0;border:none;background:none;"
    "overflow:visible}.scoreboard th,.scoreboard td{vertical-align:middle}"
    "td.score .ratio{position:absolute;left:8px;right:28px;bottom:0;font-size:9px;"
    "line-height:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
    ".scoreboard{width:100%;margin:0;font-size:13px;line-height:14px;"
    "border-collapse:separate;border-spacing:0;table-layout:fixed}"
    ".scoreboard col.lab{width:420px}"
    ".scoreboard col.sy{width:auto}"
    ".scoreboard thead th{position:sticky;top:92px;z-index:2;background:var(--page);"
    "color:var(--ink2);font-weight:600;height:32px;padding:0 8px;text-align:left;"
    "overflow-wrap:anywhere}"
    ".scoreboard .famrow th{position:sticky;top:124px;z-index:1;background:var(--page);"
    "color:var(--ink3);font-size:11px;letter-spacing:.08em;text-transform:uppercase;"
    "height:20px;padding:0 8px}"
    ".scoreboard tbody th{font-weight:400;white-space:nowrap;padding:0 8px;height:28px;"
    "max-width:420px;overflow:hidden;text-overflow:ellipsis}"
    ".scoreboard thead th:first-child{max-width:420px;white-space:normal}"
    "section.board.wide{overflow:auto;max-height:calc(100vh - 92px)}"
    ".board.wide .scoreboard thead th{top:0}.board.wide .scoreboard .famrow th{top:32px}"
    ".board.wide .scoreboard tbody th,.board.wide .scoreboard thead th:first-child{"
    "position:sticky;left:0;background:var(--page)}"
    ".board.wide .scoreboard thead th:first-child{z-index:3}"
    ".scoreboard .row-label{display:flex;align-items:baseline}"
    ".scoreboard .row-label .label{overflow:hidden;text-overflow:ellipsis}"
    ".scoreboard .marks{flex:none;margin-left:auto;padding-left:4px}"
    ".scoreboard .marks sup{line-height:0}"
    ".scoreboard .marks sup+span{margin-left:4px}"
    ".scoreboard tr.variant th .label{padding-left:24px;color:var(--ink2);"
    "font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}"
    ".disclose{border:none;padding:0 4px}"
    ".scoreboard tr.row th .chip{display:block;width:max-content;"
    "max-width:calc(100% - 22px);box-sizing:border-box;margin-left:22px;"
    "font-size:11px;line-height:12px;overflow:hidden;text-overflow:ellipsis}"
    "td.score{position:relative;min-width:120px;height:28px;max-height:28px;box-sizing:border-box;"
    "padding:1px 8px;cursor:pointer;font-variant-numeric:tabular-nums;"
    "vertical-align:middle;text-align:right}td.score .v{display:block;"
    "white-space:nowrap}td.score .l2{display:block;white-space:nowrap;overflow:hidden;"
    "text-overflow:ellipsis;font-size:11px;line-height:12px;color:var(--ink3)}"
    "td.score sup.scope{line-height:0;vertical-align:baseline;margin-left:2px}"
    "td.score .l2.crit{color:var(--crit)}td.score.empty .v{display:none}"
    "td.score .l2 .pair{display:flex;justify-content:flex-end;white-space:normal}"
    "td.score .l2 .pair>span:first-child{flex-shrink:0;max-width:100%}"
    "td.score .l2 .also{min-width:0;overflow:hidden;text-overflow:ellipsis;"
    "white-space:pre}td.score .l2 .phrases{white-space:normal}"
    "td.score .l2 .phrases>span{white-space:nowrap}"
    "td.score.empty .l2{font-size:12px;line-height:14px}td.score.ctl .v{color:var(--ink3)}"
    "td.score.crit,td.score.near{height:auto;max-height:none}"
    "td.score.crit .v{color:var(--crit);overflow:hidden;text-overflow:ellipsis}"
    "td.score.crit .l2>span{display:block;overflow:hidden;text-overflow:ellipsis}"
    "td.score.near .l2{font-style:italic;font-size:10px;line-height:12px;"
    "white-space:normal}td.score.near .l2>span{display:block}"
    "td.score.crit .l2>.sep,td.score.near .l2>.sep{display:none}"
    ".fillkey{display:inline-flex;align-items:center;gap:2px;margin-left:16px;"
    "font-weight:400;color:var(--ink3);font-size:11px}.fillkey i{display:inline-block;"
    "width:14px;height:10px;background:var(--qbg)}"
    ".fillkey i.q1{--qbg:var(--q1)}.fillkey i.q2{--qbg:var(--q2)}"
    ".fillkey i.q3{--qbg:var(--q3)}.fillkey i.q4{--qbg:var(--q4)}"
    ".fillkey i.q5{--qbg:var(--q5)}"
    ".top .stamp{color:var(--ink3);font-size:11px;font-variant-numeric:tabular-nums}"
    "td.q1,td.q2,td.q3{background:var(--qbg);color:#0b0b0b}"
    "td.q4,td.q5{background:var(--qbg);color:#f0efec}"
    "td.q1 .l2,td.q2 .l2,td.q3 .l2{color:#0b0b0b}td.q4 .l2,td.q5 .l2{color:#f0efec}"
    "td.q1{--qbg:var(--q1)}td.q2{--qbg:var(--q2)}td.q3{--qbg:var(--q3)}"
    "td.q4{--qbg:var(--q4)}td.q5{--qbg:var(--q5)}"
    "td.hatch{background-image:repeating-linear-gradient(45deg,transparent 0 4px,"
    "var(--grid) 4px 5px)}"
    ".strip{position:absolute;right:6px;top:50%;transform:translateY(-50%);"
    "display:flex;align-items:center;gap:3px;font-size:9px;line-height:10px;"
    "color:var(--ink3)}.strip i{font-style:normal;display:inline-block;width:6px;"
    "height:6px;box-sizing:border-box;border-radius:50%;text-align:center}"
    ".strip .floor{border:1.5px dotted var(--ink2)}"
    ".strip .solid{background:currentColor;color:var(--ink2)}.strip .hollow{"
    "border:1.5px solid var(--ink2)}.strip .none,.strip .sweep{width:2px;height:2px;"
    "background:var(--ink3);margin:0 2px}.strip .failed,.strip .skipped{width:auto;"
    "height:auto;border-radius:0}.strip .failed{color:var(--crit)}"
    "td.q4 .strip,td.q5 .strip,td.q4 .strip i,td.q5 .strip i{color:#f0efec}"
    "td.q1 .strip i,td.q2 .strip i,td.q3 .strip i{color:#0b0b0b;border-color:#0b0b0b}"
    ".sys{display:inline-flex;align-items:center;gap:4px}.sys svg{width:12px;height:12px}"
    ".terms{margin:24px 0}"
    ".tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(380px,1fr));"
    "gap:16px;margin-top:16px;align-items:start}"
    ".tile{border:1px solid var(--grid);border-radius:6px;padding:8px 12px;"
    "min-width:0;background:var(--surface);display:flex;flex-direction:column}"
    ".tile h3{margin:0;font-size:15px;line-height:20px}"
    ".leftstrip{display:flex;flex-wrap:wrap;align-items:baseline;gap:2px 16px;"
    "margin-top:12px;padding:6px 12px;border:1px solid var(--grid);border-radius:6px;"
    "background:var(--surface);font-size:12px}.leftstrip b{color:var(--ink2)}"
    ".leftitem{display:inline-flex;gap:6px;border:none;background:none;padding:0;"
    "text-align:left;color:var(--ink1);font-size:12px;cursor:pointer}"
    ".leftitem .note{margin:0;white-space:nowrap}"
    ".eyebrow{margin:0;color:var(--ink3);font-size:11px;line-height:14px;"
    "letter-spacing:.06em;text-transform:uppercase;white-space:nowrap;"
    "overflow:hidden;text-overflow:ellipsis}"
    ".claim{margin:0 0 4px;color:var(--ink1);font-size:12px;line-height:16px}"
    ".caption{margin:2px 0;color:var(--ink2);font-style:italic;font-size:12px}"
    ".fig{margin:0;min-width:0}.fig h4{margin:0;font-size:13px;line-height:18px;"
    "font-weight:600;color:var(--ink1)}.fig .sub{margin:0 0 4px;font-size:11px;"
    "line-height:14px;color:var(--ink3)}.fig .note{margin:2px 0}"
    ".oneline{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
    ".mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}"
    ".foot{margin-top:auto;font-size:12px}.footrow{display:flex;flex-wrap:wrap;"
    "gap:0 8px;align-items:baseline}"
    ".footrow b{font-variant-numeric:tabular-nums}"
    ".checkstrip{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:12px;margin:4px 0}"
    ".check.broken,.check.broken b{color:var(--crit)}.check.inconclusive b{"
    "color:var(--warn)}.check.info b,.check.held b{color:var(--ink2)}"
    ".check.held.promised b{color:var(--good)}"
    "table.checks,table.nums{border-collapse:collapse;font-size:12px;margin:4px 0;"
    "font-variant-numeric:tabular-nums}table.checks th,table.checks td,"
    "table.nums th,table.nums td{padding:2px 8px;text-align:left;"
    "border-bottom:1px solid var(--grid);white-space:nowrap}table.nums td.num{"
    "text-align:right}table.nums th.num{text-align:right}"
    "table.nums td.wrap{white-space:normal;min-width:8em;overflow-wrap:anywhere}"
    "table.nums th.wrap{white-space:normal}"
    # In a collapsed table a hidden border wins over the rule a note row shares
    # with the row above (CSS 2.1, section 17.6.2.1), so the two read as one.
    "table.nums tr.rownote td{color:var(--ink3);border-top:hidden}"
    ".span8>.fig table.checks{width:100%;font-size:13px}table.checks td{white-space:normal;min-width:120px}"
    ".span8>.fig table.checks td,.span8>.fig table.checks th{padding:8px 12px}"
    "td.check{cursor:default}td.check span{white-space:nowrap}"
    "td.check small,table.checks th small"
    "{display:block;font-weight:400;color:var(--ink3)}"
    "section.dossier{margin:0 0 24px;padding:0;border:none;background:none;"
    "overflow:visible}.dhead .dtitle{display:flex;align-items:baseline;gap:16px}"
    ".dhead h1{margin:0;font-size:24px;line-height:30px;font-weight:600}"
    ".question{color:var(--ink2)}.criteria{margin:4px 0 0;padding:0;list-style:none}"
    ".criteria li{display:flex;gap:8px;align-items:baseline;margin:2px 0}"
    ".coverage-panel{margin:16px 0;padding:12px 16px;"
    "background:var(--surface);border:1px solid var(--grid);border-radius:6px}"
    ".chiprow{display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px;margin:2px 0}"
    ".chip{border:1px solid var(--grid);border-radius:4px;padding:0 6px;"
    "font-size:12px;color:var(--ink2)}code.chip{font-family:ui-monospace,"
    "SFMono-Regular,Menlo,monospace}.chip.warn{color:var(--warn)}"
    ".how{position:relative}.how summary{cursor:pointer;color:var(--ink2)}"
    ".how .pop{position:absolute;z-index:5;width:480px;"
    "background:var(--surface);border:1px solid var(--axis);border-radius:4px;"
    "padding:8px}.how .pop p{margin:0}.how .pop p+p{margin-top:8px}"
    ".grid12{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:16px;"
    "margin-top:8px}.span3{grid-column:span 3}.span4{grid-column:span 4}"
    ".span6{grid-column:span 6}.span8{grid-column:span 8}.span9{grid-column:span 9}"
    ".span12{grid-column:span 12}"
    ".support>div{border-top:1px solid var(--grid);padding-top:4px}"
    ".stragglers-block{margin:12px 0}.stragglers-block+.stragglers-block{"
    "border-top:1px solid var(--grid);padding-top:12px}"
    ".stragglers-block h5{margin:0;font-size:13px}"
    ".stragglers-record{display:block;margin:0 0 8px;color:var(--ink3);overflow-wrap:anywhere}"
    ".stragglers-plots{display:grid;grid-template-columns:repeat(2,minmax(0,400px));gap:12px}"
    ".stragglers-heading{margin:0;font-size:12px}"
    ".stragglers-plot{display:block;max-width:100%;height:auto}"
    ".stragglers-tables{display:flex;flex-wrap:wrap;gap:12px 24px;margin-top:8px}"
    ".stragglers-tables>.scroll{max-width:100%}"
    ".side{display:flex;flex-direction:column;gap:8px}.answers{display:flex;"
    "flex-direction:column;gap:4px}.answer{display:flex;gap:8px;align-items:baseline;"
    "flex-wrap:wrap;padding:4px 8px;background:var(--surface)}"
    ".answer b{font-size:16px;font-variant-numeric:tabular-nums}"
    ".pick{display:flex;flex-wrap:wrap;align-items:center;gap:4px 16px}"
    ".dhead .pick label{display:inline-flex;flex-direction:row;align-items:center;gap:4px;"
    "color:var(--ink2)}.dtitle .eyebrow{flex:0 1 auto;max-width:360px}"
    ".rung{stroke:var(--axis);stroke-width:1px}.pairseg{stroke:var(--ink3);"
    "stroke-width:2px}.twin summary{cursor:pointer;color:var(--ink2);font-size:12px}"
    ".facets{display:flex;flex-wrap:nowrap;gap:8px}.facet{position:relative}"
    ".slopes{display:flex;flex-wrap:wrap;gap:2px 16px;margin:2px 0;font-size:11px;"
    "line-height:14px;color:var(--ink2)}"
    ".facet h5{margin:0;font-size:12px;font-weight:600;color:var(--ink2)}"
    ".ideal{stroke:var(--ink3);stroke-width:1px;fill:none}"
    ".reftick{stroke:var(--ink2);stroke-width:2px}"
    ".end{paint-order:stroke;stroke:var(--surface);stroke-width:3px}"
    ".legend{display:flex;flex-wrap:wrap;gap:2px 16px;font-size:12px;"
    "color:var(--ink2);margin:4px 0}"
    ".hit{outline:none}.hit:focus-visible{stroke:var(--axis);stroke-width:1px}"
    ".cross{stroke:var(--axis);stroke-width:1px;pointer-events:none}"
    ".tip{position:absolute;z-index:1;pointer-events:none;width:max-content;"
    "max-width:320px;background:var(--surface);border:1px solid var(--axis);border-radius:4px;"
    "padding:4px 8px;font-size:12px;color:var(--ink2)}"
    ".tip>span{display:block;color:var(--ink1);margin-bottom:2px}"
    ".tip svg{width:24px;height:12px;vertical-align:middle;margin-right:4px}"
    ".tip .v{color:var(--ink1);font-weight:600;font-variant-numeric:tabular-nums}"
    ".tip .c{display:block;padding-left:28px;color:var(--ink3);"
    "font-variant-numeric:tabular-nums}"
    "#families{padding-bottom:32px}"
    "#drawer{position:fixed;left:0;right:0;bottom:0;z-index:6;height:32px;"
    "box-sizing:border-box;margin:0;padding:0;overflow:hidden;border:none;"
    "border-radius:0;border-top:1px solid var(--axis);background:var(--surface)}"
    "#drawer.open{height:360px}#drawer.open.slim{height:auto;max-height:120px}"
    "#drawer.open.tall{height:auto;max-height:85vh;overflow-y:auto}"
    ".dpop{margin:0;padding:0 16px;font-size:12px;line-height:18px;font-weight:600}"
    ".dpanel+.dpanel{border-top:1px solid var(--axis);padding-top:4px}"
    ".dbar{height:32px;box-sizing:border-box;display:flex;align-items:center;gap:16px;"
    "padding:0 16px;white-space:nowrap}.dbar>button:first-child{border:none;"
    "color:var(--ink1);padding:0}.dbar .note{margin:0}"
    ".dpins{display:flex;gap:16px;align-items:center;overflow:hidden}"
    ".dpin{display:inline-flex;gap:4px;align-items:center}.dpin a{color:var(--ink2)}"
    ".dpin button{border:none;padding:0 4px}"
    ".dcharts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 16px;"
    "height:300px;overflow:auto;padding:0 16px;box-sizing:border-box}"
    "@media (min-width:1600px){.dcharts{grid-template-columns:repeat(4,minmax(0,1fr));"
    "overflow-x:hidden;overflow-y:auto}}.dcharts .fig .note{margin:0}.dcharts svg{overflow:visible}"
    ".dcharts .fig{position:relative}.dcharts .fig h4{padding-right:64px}"
    ".dcharts .twin:not([open]){position:absolute;top:0;right:0}"
    ".line.hollow{fill:none;stroke-dasharray:4 3}[data-pin]{cursor:pointer}"
    "[data-pin][data-pinned]{outline:2px solid var(--ink2);outline-offset:-2px}"
    ".smuted{fill:var(--ink3);"
    "fill-opacity:.55}.hollow.lmuted{fill:var(--surface)}"
    ".emph,.stat-panels,.section-panels{display:grid;gap:8px 16px}"
    ".emph-head,.stat-head{margin:4px 0 0;font-size:12px;color:var(--ink2)}"
    ".emph{row-gap:4px}.emph-head{margin-top:0}"
    ".capacity{margin:8px 0 0;font-size:12px}.capacity .note{margin:0}"
    ".held summary{cursor:pointer;color:var(--ink2)}.levels{display:inline-flex;gap:6px}"
    ".lvl.fail{color:var(--crit)}.lvl.mixed,.lvl.hollow{color:var(--warn)}"
    ".lvl.not-run{color:var(--ink3)}.lvl:focus-visible{outline:2px solid var(--ink2)}"
    ".ring{fill:none;stroke:var(--ink1);stroke-width:1.5px}.ring.mixed{"
    "stroke-dasharray:3 2}.mark.dash{stroke:var(--ink1)}.dash{stroke-dasharray:2 2}"
    # NARROW in graphs.js holds the same breakpoint as the media query below.
    "#railbtn{display:none}"
    "@media (max-width:719px){"
    "#railbtn{display:inline-block}"
    ".top{position:static;height:auto;flex-wrap:wrap;row-gap:4px;"
    "padding:8px 16px;white-space:normal}"
    ".top b{overflow-wrap:anywhere}"
    "#filters{position:static}"
    "#filters.scroll{height:auto;flex-wrap:wrap;row-gap:8px;"
    "padding:8px 16px;overflow:visible}"
    "#filters.scroll>*{max-width:100%}"
    "#filters.scroll .pickmenu.systems summary{white-space:normal}"
    "#filters .pickmenu[open]{position:static}"
    "#filters .pickmenu[open] .panel{position:absolute;top:auto;"
    "left:16px;right:16px;width:auto;margin-top:4px;white-space:normal}"
    ".shell{grid-template-columns:minmax(0,1fr)}"
    "#rail{position:static;height:auto;max-height:50vh;border-right:none;"
    "border-bottom:1px solid var(--grid)}"
    "#rail:not(.open){display:none}"
    ".scoreboard thead th{top:0}.scoreboard .famrow th{top:32px}"
    ".tiers{flex-wrap:wrap}"
    ".kpis,.kpis.agent{grid-template-columns:repeat(2,minmax(0,1fr))}"
    ".grid12>*{grid-column:1/-1}"
    ".how .pop{max-width:calc(100vw - 96px)}"
    ".leftitem .note{white-space:normal}"
    ".dhead .dtitle{flex-wrap:wrap}"
    ".dhead h1{overflow-wrap:anywhere}"
    "}"
)
