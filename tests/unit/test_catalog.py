# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The graph catalog on the specs that `prism report --out` embeds in
`explorer/graphs.html`: one entry per benchmark, the lead first per family, the
pair, group, ladder, and check matrix forms, percentile floors, statistic and
population in titles, omitted support charts, and table twins."""

import csv
import json
import re
from collections.abc import Callable, Iterable, Iterator
from datetime import timedelta
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, get_args, get_origin

import pytest
from support.catalog_fixtures import (
    MIB,
    SECOND,
    agent,
    board,
    check,
    checkpoint,
    checkpoint_load,
    controls,
    coord,
    data,
    fio,
    graphs_report,
    list_cells,
    metadata,
    metadata_more,
    paced_list,
    rec,
    repeats,
    replicate,
    report,
    row_chart_gaps,
    swarm,
    swarm_checkout,
    visibility,
    workflow,
)
from support.node import needs_node
from support.records import T0, make_phase, make_record
from test_graphs_page import dom, lines_of, text, walk

from prism_bench.dashboard.catalog import (
    ALLOWED,
    CATALOG,
    CONDITIONAL_WORK_PARAMS,
    HEADLINE,
    IDLE_RANKS,
    LADDER_METRICS,
    LEFT_OUT_OPS,
    METRIC_DEFS,
    RAIL_FAMILIES,
    RANK_SPREAD_METRICS,
    RECORDED_SCALES,
    ChartMetric,
    Entry,
    left_out_text,
    metric_unit,
)
from prism_bench.dashboard.chart_rules import (
    _DELAY_STAT,
    _LINEAR,
    _NO_MARK,
    _ORDER,
    _PAIRED,
    _RULES,
    _STAT,
    _TOPS,
    _TOTALS,
    _WORD,
    CAPACITY_METRICS,
    FORMS,
    catalog_key,
)
from prism_bench.dashboard.common import headline
from prism_bench.dashboard.run_page import _METRICS, _SCAN_METRICS
from prism_bench.errors import ErrorKind
from prism_bench.record import (
    ErrorInfo,
    RunRecord,
    ScanLatency,
    ScanRecord,
    SemanticsCheck,
)
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.scenarios.agent_tools import HerdClass
from prism_bench.summary import EXPECTED_ERRNOS, ReplicationMetric, rate_metric
from prism_bench.units import parse_bytes

FIO_MIXED = Path(__file__).resolve().parents[1] / "fixtures/records/fio-mixed.json"


FAMILIES: dict[str, Callable[[int, int, bool], list[RunRecord]]] = {
    "checkpoint": lambda scale, violations, reflink: checkpoint(scale),
    "data": lambda scale, violations, reflink: data(scale),
    "metadata": lambda scale, violations, reflink: metadata(scale),
    "coord": lambda scale, violations, reflink: coord(scale, violations),
    "swarm": lambda scale, violations, reflink: swarm(scale),
    "workflow": lambda scale, violations, reflink: workflow(scale, reflink),
    "checkpoint_load": lambda scale, violations, reflink: checkpoint_load(scale),
    "fio": lambda scale, violations, reflink: fio(scale),
    "metadata_more": lambda scale, violations, reflink: metadata_more(scale),
    "visibility": lambda scale, violations, reflink: visibility(scale),
    "agent": lambda scale, violations, reflink: agent(scale),
    "swarm_checkout": lambda scale, violations, reflink: swarm_checkout(scale),
    "controls": lambda scale, violations, reflink: controls(scale),
}
"""The corpus's record builders of `support.catalog_fixtures`, by family, each
called with a system's scale, `fcntl_exclusion` violations, and reflink."""

Corpus = Callable[[str], Path]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Corpus:
    """Return the `graphs_report` output of the records of one family of
    `FAMILIES`, named by the family or by one of its benchmarks, built on first
    use: system a at twice b's rates; b breaks `fcntl_exclusion` twice a record
    and has no reflink, which its record skips as `missing_dependency`."""
    root = tmp_path_factory.mktemp("catalog")
    family_of = {
        r.scenario: name for name, build in FAMILIES.items() for r in build(1, 0, True)
    }
    built: dict[str, Path] = {}

    def out(name: str) -> Path:
        family = family_of.get(name, name)
        if family not in built:
            build = FAMILIES[family]
            (root / family).mkdir()
            built[family] = graphs_report(
                root / family, a=build(2, 0, True), b=build(1, 2, False)
            )
        return built[family]

    return out


def part(out: Path, benchmark: str, name: str) -> dict[str, Any]:
    (found,) = [p for p in parts(out, benchmark) if p["id"] == name]
    return found


def view(out: Path) -> dict[str, Any]:
    page = (out / "explorer" / "graphs.html").read_text()
    data = re.search(r'id="graphs-view">(.*?)</script>', page)
    assert data is not None
    return dict(json.loads(data.group(1)))


def parts(out: Path, benchmark: str) -> list[dict[str, Any]]:
    (b,) = [b for b in view(out)["benchmarks"] if b["name"] == benchmark]
    return list(b["parts"])


def old(records: list[RunRecord], version: int) -> list[RunRecord]:
    """`records` as version `version` of their scenario wrote them."""
    return [r.model_copy(update={"scenario_version": version}) for r in records]


def lead(out: Path, benchmark: str) -> dict[str, Any]:
    return dict(parts(out, benchmark)[0]["lead"]["spec"])


def support(out: Path, benchmark: str, kind: str) -> dict[str, Any]:
    (found,) = [
        d["spec"]
        for d in parts(out, benchmark)[0]["support"]
        if d["spec"]["type"] == kind
    ]
    return dict(found)


def card_numbers(out: Path, benchmark: str) -> tuple[list[str], list[dict[str, Any]]]:
    page = (out / "explorer" / "graphs.html").read_text()
    nodes = walk(dom(page, f"?view=bench&b={benchmark}", "families"))
    table = next(n for n in nodes if n["attrs"].get("class") == "nums")
    head, *rows = table["children"]
    return [text(th) for th in head["children"]], rows


def numbers_row_labels(out: Path, benchmark: str) -> list[str]:
    heads, rows = card_numbers(out, benchmark)
    system = heads.index("system")
    return [
        text(row)
        if row["attrs"].get("class") == "rownote"
        else text(row["children"][system])
        for row in rows
    ]


def test_agent_tools_herds_lead_in_the_scenarios_class_order() -> None:
    """The herd phases a herd-only agent.tools row reads are the scenario's
    `op-<class>` phases, in the order the scenario runs them."""
    assert HEADLINE["agent.tools"].otherwise == tuple(
        f"op-{c}" for c in get_args(HerdClass)
    )


def test_catalog_has_one_entry_per_benchmark() -> None:
    assert set(CATALOG) == set(REGISTRY)
    assert all(e.lead.form and e.fallback.form for e in CATALOG.values())
    assert FORMS == {
        "scale",
        "size",
        "dots",
        "pair",
        "group",
        "ladder",
        "strip",
        "checks",
        "stragglers",
        "bullet",
        "controls",
        "cumulative",
        "outcome_share",
        "agents",
        "parts",
        "counters",
        "leadmap",
        "classes",
        "mix",
    }


DECLARED_UNDER: dict[str, dict[str, object]] = {"swarm.publish": {"reap": True}}
"""The params under which a scenario declares a phase that neither its defaults
nor its workload's `phase_op_unit` name, such as phase `reap` of `swarm.publish`."""


def test_idle_ranks_name_registered_phases() -> None:
    """Each idle-rank entry names a scenario and a default or declared phase."""
    for scenario, phase in IDLE_RANKS:
        assert scenario in REGISTRY
        bench = load_scenario(scenario)()
        declared = {
            p.name
            for params in ({}, DECLARED_UNDER.get(scenario, {}))
            for p in bench.phases(bench.Params.model_construct(**params))
        }
        assert phase in declared or phase in bench.workload.phase_op_unit, (
            scenario,
            phase,
        )


def test_left_out_ops_covers_exactly_the_phases_with_expected_errnos() -> None:
    """Every phase with an expected errno has a reason to leave out its ops."""
    assert LEFT_OUT_OPS.keys() == EXPECTED_ERRNOS.keys()


def test_left_out_text_formats_the_lost_race_count() -> None:
    """The note omits zero losses and spells out singular and plural counts."""
    assert left_out_text("coord.claim", "claim", 0) == ""
    assert left_out_text("coord.claim", "claim", 1) == (
        "1 lost race left out, since a lost rename is not an op"
    )
    assert left_out_text("coord.claim", "claim", 1234) == (
        "1,234 lost races left out, since a lost rename is not an op"
    )


def test_only_selftest_sleep_has_no_work_params() -> None:
    assert [name for name, entry in CATALOG.items() if not entry.work_params] == [
        "selftest.sleep"
    ]


def test_every_work_param_is_a_param_of_its_benchmark() -> None:
    invalid = [
        (benchmark, param)
        for benchmark, entry in CATALOG.items()
        for index, param in enumerate(entry.work_params)
        if param not in load_scenario(benchmark).Params.model_fields
        or param in entry.work_params[:index]
    ]
    assert invalid == []


def test_conditional_work_params_belong_to_their_benchmark() -> None:
    invalid = [
        (benchmark, param, enabling_param)
        for (benchmark, param), (enabling_param, _) in CONDITIONAL_WORK_PARAMS.items()
        if benchmark not in CATALOG
        or param not in CATALOG[benchmark].work_params
        or enabling_param not in load_scenario(benchmark).Params.model_fields
    ]
    assert invalid == []


_WORK_PARAM_EXCEPTIONS = (
    (
        "cache",
        ("checkpoint.dcp_save", "checkpoint.torch_save"),
        (
            "a save reads no file, and cache sets the page-cache state "
            "of the files a phase reads"
        ),
    ),
    (
        "durability",
        (
            "checkpoint.dcp_load",
            "checkpoint.dcp_load_full",
            "checkpoint.torch_load",
            "data.read",
        ),
        (
            "the measured phase only reads, and durability sets "
            "what ends a file a phase writes"
        ),
    ),
    (
        "durability",
        ("workflow.git_clone",),
        (
            "git does its own I/O, so durability does not apply, "
            "and the record's durability is null"
        ),
    ),
)


def test_work_params_are_consistent_across_benchmarks() -> None:
    """A name that marks work on one benchmark marks work wherever it applies."""
    listed = {
        (benchmark, param)
        for benchmark, entry in CATALOG.items()
        for param in entry.work_params
    }
    work_names = {param for _, param in listed}
    unlisted = {
        (benchmark, param)
        for benchmark in CATALOG
        for param in work_names.intersection(
            load_scenario(benchmark).Params.model_fields
        )
    } - listed
    exceptions = {
        (benchmark, param)
        for param, benchmarks, _ in _WORK_PARAM_EXCEPTIONS
        for benchmark in benchmarks
    }
    missing = sorted(unlisted - exceptions)
    stale = sorted(exceptions - unlisted)
    assert (missing, stale) == ([], []), (
        f"Missing work params: {missing}\n"
        f"Stale exceptions: {stale}\n"
        "Add the param to the entry's work_params, or add a row to "
        "_WORK_PARAM_EXCEPTIONS where the name means other work."
    )


def test_every_plotted_metric_has_a_definition() -> None:
    """Every metric that a headline, a catalog chart, or a chart rule table can
    plot, and every metric a replication row compares, has one unit and
    direction in `METRIC_DEFS`, and an unknown metric raises instead of reading
    as a byte rate."""
    no_metric_value = {
        "checks",
        "controls",
        "counters",
        "mix",
        "leadmap",
        "mounts",
        "stragglers",
    }
    metrics: set[str] = set(get_args(ChartMetric))
    metrics.update(
        m
        for head in HEADLINE.values()
        for m in (head.metric, head.cell_metric, *head.answers.values())
        if m is not None
    )
    for entry in CATALOG.values():
        reqs = [entry.lead, *entry.support, entry.fallback]
        for lead_req, support_reqs in entry.parts.values():
            reqs.extend((lead_req, *support_reqs))
        metrics.update(req.metric for req in reqs if req.form not in no_metric_value)
    metrics.update(
        *ALLOWED.values(),
        _ORDER,
        _TOTALS,
        _STAT,
        _DELAY_STAT,
        LADDER_METRICS.values(),
        CAPACITY_METRICS,
        _PAIRED,
        (m for pair in _PAIRED.values() for m, _ in pair),
        _LINEAR,
        _TOPS,
        _RULES,
        _NO_MARK,
        _WORD,
        (m.field for m in (*_METRICS, *_SCAN_METRICS)),
        get_args(ReplicationMetric),
    )
    if "rate_metric" in metrics:
        metrics.remove("rate_metric")
        metrics.update(("throughput_bps", "ops_per_s"))
    assert not (metrics - METRIC_DEFS.keys())
    assert [
        (metric_unit(m, "creates/s"), METRIC_DEFS[m].direction)
        for m in ("delay_repeat_p99_ns", "ops_per_s", "throughput_bps")
    ] == [("ns", "lower"), ("creates/s", "higher"), ("B/s", "higher")]
    with pytest.raises(KeyError, match="unknown_metric"):
        metric_unit("unknown_metric")


def test_board_checks_name_write_visible() -> None:
    """The board card lists every property a swarm.board run can record, the
    held writer's write_visible last."""
    assert CATALOG["swarm.board"].checks == (
        "close_to_open",
        "visible_within_timeout",
        "atomic_replace",
        "append_atomic",
        "inplace_atomic",
        "write_visible",
    )


@pytest.mark.parametrize(
    ("benchmark", "kind", "what"),
    [
        ("checkpoint.dcp_save", "slope", ("latency_with_max", "device")),
        ("checkpoint.torch_save", "pair", ["rank0", "all_ranks"]),
        ("data.read", "line", ("throughput_bps", "io_mode")),
        ("metadata.create", "slope", ("ops_per_s", "fsync_dir")),
        ("coord.lock", "checks", ["fcntl_exclusion"]),
        (
            "workflow.copy_tree",
            "group",
            ["copy", "copy_file_range", "reflink", "hardlink"],
        ),
    ],
)
def test_rule_11_the_first_chart_is_the_lead(
    corpus: Corpus, benchmark: str, kind: str, what: Any
) -> None:
    spec = lead(corpus(benchmark), benchmark)
    assert spec["type"] == kind
    if kind in ("slope", "line"):
        assert (spec["y"]["metric"], spec["facets"]["param"]) == what
    elif kind == "checks":
        assert [r["property"] for r in spec["rows"]] == what
    else:
        assert spec["levels"] == what


def test_sqlite_support_draws_every_share_level(corpus: Corpus) -> None:
    """The swarm.sqlite share chart draws a row per share level in panel order, each
    under its compound label, with each system's p99, so a share=host run sits
    between the private and the cross-host database."""
    spec = support(corpus("swarm.sqlite"), "swarm.sqlite", "group")
    assert spec["type"] == "group"
    assert [
        (r["label"], [(m["system"], m["value"]) for m in r["marks"]])
        for r in spec["rows"]
    ] == [
        ("private", [("a", 1e6), ("b", 2e6)]),
        ("host", [("a", 2e6), ("b", 4e6)]),
        ("file", [("a", 3e6), ("b", 6e6)]),
    ]


@pytest.mark.parametrize(
    ("benchmark", "name", "kind", "metric", "stats", "fallback"),
    [
        ("checkpoint.dcp_load_full", "load", "dots", "throughput_per_node", [], False),
        (
            "metadata.list",
            "list · paced",
            "ladder",
            "scans.response",
            ["p50", "p90", "p99"],
            False,
        ),
        (
            "coord.visibility",
            "visibility",
            "ladder",
            "latency",
            ["p50", "p90", "p99", "max"],
            False,
        ),
        (
            "swarm.checkout",
            "fork",
            "slope",
            "latency",
            ["p50", "p90", "p99", "max"],
            False,
        ),
        ("fio.job", "seq", "group", "throughput_bps", [], False),
        (
            "agent.session",
            "steady",
            "ladder",
            "latency",
            ["p50", "p90", "p99", "max"],
            False,
        ),
    ],
)
def test_rule_11_row_and_dots_leads(
    corpus: Corpus,
    benchmark: str,
    name: str,
    kind: str,
    metric: str,
    stats: list[str],
    fallback: bool,
) -> None:
    p = part(corpus(benchmark), benchmark, name)
    spec = p["lead"]["spec"]
    axis = spec["y"] if "series" in spec else spec["x"]
    assert (spec["type"], axis["metric"], p["fallback_used"]) == (
        kind,
        metric,
        fallback,
    )
    if kind == "ladder":
        assert [m["stat"] for m in spec["rows"][0]["marks"]] == stats
    elif stats:
        assert spec["stats"] == stats


def test_rule_14_per_node_dots_name_their_formula(corpus: Corpus) -> None:
    """The dcp_load_full lead row chart plots the derived per-node rate."""
    axis = lead(corpus("checkpoint.dcp_load_full"), "checkpoint.dcp_load_full")["x"]
    assert (axis["metric"], axis["derived"], axis["formula"]) == (
        "throughput_per_node",
        True,
        "throughput_bps / num_nodes, same cell",
    )
    plain = lead(corpus("checkpoint.torch_save"), "checkpoint.torch_save")["x"]
    assert (plain["derived"], plain["formula"]) == (False, None)


@pytest.mark.parametrize("family", FAMILIES)
def test_rule_14_every_derived_axis_names_its_formula(
    corpus: Corpus, family: str
) -> None:
    """Every axis of every lead and support chart that plots the per-node
    rate is derived with its formula, and no other axis claims a formula.
    `test_rule_14_per_node_dots_name_their_formula` pins such an axis."""
    page = (corpus(family) / "explorer" / "graphs.html").read_text()
    data = re.search(r'id="graphs-view">(.*?)</script>', page)
    assert data is not None
    axes = [
        d["spec"].get("y") or d["spec"].get("x")
        for b in json.loads(data.group(1))["benchmarks"]
        for p in b["parts"]
        for d in [p["lead"], *p["support"]]
        if "y" in d["spec"] or "x" in d["spec"]
    ]
    per_node = [a for a in axes if a.get("metric") == "throughput_per_node"]
    assert {(a["derived"], a["formula"]) for a in per_node} <= {
        (True, "throughput_bps / num_nodes, same cell")
    }
    assert all(bool(a.get("formula")) == bool(a.get("derived")) for a in axes)


def fio_runs(
    fio_mib: list[int], job: str = "match-direct", io_mode: str | None = "direct"
) -> list[RunRecord]:
    """Records of fio job `job`'s read-1m section at 1r·1n, one repeat per MiB/s
    value, each holding the `io_mode` that fio.job records when every section
    opens its files one way, None when they mix."""
    return [
        rec(
            "fio.job", "read-1m", 1, 1, 100, nbytes=n * MIB, params={"job": job}
        ).model_copy(update={"io_mode": io_mode})
        for n in fio_mib
    ]


def read_runs(read_mib: list[int], io_mode: str = "direct") -> list[RunRecord]:
    """Records of data.read of 1 MiB files at `io_mode` at 1r·1n, one repeat per
    MiB/s value."""
    return [
        rec(
            "data.read",
            f"read-{MIB}",
            1,
            1,
            100,
            nbytes=n * MIB,
            params={"file_size": [MIB], "io_mode": io_mode},
        )
        for n in read_mib
    ]


def fio_match(fio_mib: list[int], read_mib: list[int]) -> list[RunRecord]:
    """A `match-direct` fio job's read-1m section, recorded direct, and data.read
    of 1 MiB files with `io_mode=direct`, both at 1r·1n, one repeat per MiB/s
    value."""
    return fio_runs(fio_mib) + read_runs(read_mib)


@pytest.mark.parametrize(
    ("fio_mib", "read_mib", "mark"),
    [
        ([100, 110, 120], [88, 99, 110], (0.9, 88 / 120, 1.1, False, 3)),
        ([110], [88, 99, 110], (0.9, 0.8, 1.0, True, 1)),
        ([100, 110, 120], [99], (0.9, 0.825, 0.99, True, 1)),
        ([100, 110, 150], [60, 99, 150], (0.9, 0.4, 1.5, False, 3)),
    ],
    ids=["both-solid", "fio-one-repeat", "data-one-repeat", "skewed-repeats"],
)
def test_fio_agreement_ratio_is_as_solid_as_both_operands(
    tmp_path: Path,
    fio_mib: list[int],
    read_mib: list[int],
    mark: tuple[float, float, float, bool, int],
) -> None:
    """data.read over fio at 1 MiB direct: the median over the median, the range
    from the least read over the most fio to the most read over the least fio,
    and hollow when either operand has one repeat. Skewed repeats tell the
    median from the mean, 103 / 120."""
    (p,) = parts(graphs_report(tmp_path, a=fio_match(fio_mib, read_mib)), "fio.job")
    assert (
        p["lead"]["spec"]["id"] == "fio.job:match-direct:group:throughput_bps:section"
    )
    spec = p["support"][0]["spec"]
    assert spec["id"] == "fio.job:match-direct:ratio:data_over_fio"
    (row,) = spec["rows"]
    (m,) = row["marks"]
    assert (row["label"], row["place"]) == ("read 1 MiB", "1r·1n")
    assert (m["value"], m["min"], m["max"], m["hollow"], m["repeats"]) == (
        pytest.approx(mark[0]),
        pytest.approx(mark[1]),
        pytest.approx(mark[2]),
        *mark[3:],
    )


@pytest.mark.parametrize(
    ("fio_mib", "metric"), [([0, 0, 0], "ops_per_s"), ([0, 110, 120], "throughput_bps")]
)
def test_fio_agreement_skips_a_zero_fio_rate(
    tmp_path: Path, fio_mib: list[int], metric: str
) -> None:
    """A fio section with a repeat that moved no bytes has no least rate to divide
    by, even at a positive median, so the card draws its group chart, of op rate
    when no repeat moved bytes, and no ratio."""
    (p,) = parts(
        graphs_report(tmp_path, a=fio_match(fio_mib, [88, 99, 110])), "fio.job"
    )
    assert p["lead"]["spec"]["id"] == f"fio.job:match-direct:group:{metric}:section"


def test_fio_agreement_pairs_the_recorded_io_mode_not_the_job_name(
    tmp_path: Path,
) -> None:
    """An external `indirect.fio` with `direct=0` records io_mode buffered, though
    its name holds `direct`, so its read-1m section pairs with the buffered
    data.read cell of 1 MiB files, never with the direct one beside it."""
    runs = (
        fio_runs([100, 110, 120], "/jobs/indirect.fio", "buffered")
        + read_runs([88, 99, 110], "direct")
        + read_runs([200, 220, 240], "buffered")
    )
    (p,) = parts(graphs_report(tmp_path, a=runs), "fio.job")
    (spec,) = [
        d["spec"]
        for d in p["support"]
        if d["spec"]["id"] == "fio.job:indirect.fio:ratio:data_over_fio"
    ]
    assert spec["title"].startswith("PRISM / fio throughput, buffered ·")
    (row,) = spec["rows"]
    (m,) = row["marks"]
    assert (row["label"], m["value"]) == ("read 1 MiB", pytest.approx(2.0))


@pytest.mark.parametrize(
    ("modes", "why"),
    [
        (
            [None, None, None],
            (
                "PRISM / fio ratio omitted: a fio record has no io_mode, as when "
                "its sections mix buffered and direct or an older build wrote it"
            ),
        ),
        (
            ["direct", "direct", "buffered"],
            "PRISM / fio ratio omitted: the fio records differ in io_mode",
        ),
    ],
    ids=["mixed", "unequal"],
)
def test_fio_agreement_draws_no_ratio_without_one_recorded_io_mode(
    tmp_path: Path, modes: list[str | None], why: str
) -> None:
    """A `match-direct` job whose records hold no io_mode, as fio.job records a
    job whose sections mix buffered and direct, or hold both modes, draws no
    ratio chart beside a direct data.read twin, and its card says why."""
    fio = [
        r.model_copy(update={"io_mode": mode})
        for r, mode in zip(fio_runs([100, 110, 120]), modes)
    ]
    (p,) = parts(graphs_report(tmp_path, a=fio + read_runs([88, 99, 110])), "fio.job")
    assert [
        d["spec"]["id"]
        for d in (p["lead"], *p["support"])
        if d["spec"]["id"].endswith(":ratio:data_over_fio")
    ] == []
    assert why in p["footnotes"]


@pytest.mark.parametrize(
    "modes",
    [[None, None, None], ["direct", "direct", "buffered"]],
    ids=["mixed", "unequal"],
)
def test_fio_agreement_says_nothing_without_a_data_twin(
    tmp_path: Path, modes: list[str | None]
) -> None:
    """A `match-direct` job whose records hold no one io_mode, beside a data.read
    cell of 2 MiB files but none of the 1 MiB its section reads, gets no ratio
    chart and no note, since no io_mode would give it a twin."""
    fio = [
        r.model_copy(update={"io_mode": mode})
        for r, mode in zip(fio_runs([100, 110, 120]), modes)
    ]
    other = rec(
        "data.read",
        f"read-{2 * MIB}",
        1,
        1,
        100,
        nbytes=200 * MIB,
        params={"file_size": [2 * MIB], "io_mode": "direct"},
    )
    (p,) = parts(graphs_report(tmp_path, a=[*fio, other]), "fio.job")
    assert [
        n for n in p["footnotes"] if n.startswith("PRISM / fio ratio omitted")
    ] == []


@pytest.mark.parametrize(
    ("fio_mib", "scenario"),
    [([0, 110, 120], "data.read"), ([100, 110, 120], "data.write")],
    ids=["no-fio-rate", "other-direction"],
)
def test_fio_agreement_note_needs_a_fio_rate_and_a_twin_of_its_direction(
    tmp_path: Path, fio_mib: list[int], scenario: str
) -> None:
    """A `match-direct` job whose records hold no io_mode gets no note when a
    repeat of its read-1m section moved no bytes, so it has no least rate,
    beside a data.read cell of 1 MiB files, or when its only cell of 1 MiB files
    is a data.write one, which a read section never pairs with."""
    fio = [r.model_copy(update={"io_mode": None}) for r in fio_runs(fio_mib)]
    cell = rec(
        scenario,
        f"{scenario.split('.')[1]}-{MIB}",
        1,
        1,
        100,
        nbytes=100 * MIB,
        params={"file_size": [MIB], "io_mode": "direct"},
    )
    (p,) = parts(graphs_report(tmp_path, a=[*fio, cell]), "fio.job")
    assert [
        n for n in p["footnotes"] if n.startswith("PRISM / fio ratio omitted")
    ] == []


def test_fio_agreement_reads_the_io_mode_of_counted_records_only(
    tmp_path: Path,
) -> None:
    """A failed fio record that holds no io_mode does not count, so the job's
    counted records, which hold direct, still pair it with its direct twin."""
    failed = rec(
        "fio.job",
        "read-1m",
        1,
        1,
        100,
        nbytes=100 * MIB,
        params={"job": "match-direct"},
    ).model_copy(
        update={
            "status": "failed",
            "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="m", rank=0),
            "io_mode": None,
        }
    )
    runs = [*fio_match([100, 110, 120], [88, 99, 110]), failed]
    (p,) = parts(graphs_report(tmp_path, a=runs), "fio.job")
    assert "fio.job:match-direct:ratio:data_over_fio" in [
        d["spec"]["id"] for d in p["support"]
    ]


@needs_node
def test_fio_match_row_claim_and_tiles_read_one_throughput(tmp_path: Path) -> None:
    """The catalog's fio.job lead is the section throughput, so the scoreboard
    row, its label naming the section, the Dossier's claim, and its answer tiles
    all read the read-1m median GB/s, a 110 MiB/s and b 220 MiB/s, never the
    PRISM / fio ratio, which is 0.9 on both."""
    out = replicate(
        graphs_report(
            tmp_path,
            a=fio_match([100, 110, 120], [88, 99, 110]),
            b=fio_match([200, 220, 240], [176, 198, 220]),
        )
    )
    page = (out / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page)
    assert found is not None
    (row,) = [
        r
        for r in json.loads(found.group(1))["overview"]["boards"]["1r·1n"]
        if r["benchmark"] == "fio.job"
    ]
    assert row["label"] == "fio.job · read-1m throughput ↑"
    assert [(c["system"], c["value"]) for c in row["cells"]] == [
        ("a", "115 MB/s"),
        ("b", "231 MB/s"),
    ]
    nodes = list(walk(dom(page, "?view=bench&b=fio.job&place=1r·1n", "families")))
    claims = [text(n) for n in nodes if n["attrs"].get("class") == "claim"]
    assert claims == ["b leads read-1m throughput at 1r·1n: 231 MB/s vs 115 MB/s"]
    tiles = [n for n in nodes if n["attrs"].get("class") == "answer"]
    assert [n["attrs"]["data-median"] for n in tiles] == [
        str(110 * MIB),
        str(220 * MIB),
    ]


def test_fio_mixed_section_drops_its_blended_row(tmp_path: Path) -> None:
    """A mixed fio section draws its read and write rows, never the blended one."""
    doc = json.loads(FIO_MIXED.read_text())
    doc["params"]["job"] = "full"
    record = RunRecord.model_validate(doc)
    (found,) = parts(graphs_report(tmp_path, a=[record]), "fio.job")
    assert sorted({r["label"] for r in found["lead"]["spec"]["rows"]}) == [
        "read-and-write-80 read",
        "read-and-write-80 write",
    ]


def test_paced_list_ladder_is_the_median_of_repeat_scan_percentiles(
    corpus: Corpus,
) -> None:
    """b's three paced repeats have scan p50s of 500, 1,000, and 3,000 µs, so its
    row's p50 is 1,000 µs; a runs at twice the rate. The ladder times a scan from
    its due time. The support row draws the scan rate bullet against the asked
    1,000 scans/s, the due, done, and not started counts, and the scan time."""
    p = part(corpus("metadata.list"), "metadata.list", "list · paced")
    spec = p["lead"]["spec"]
    rows = [(r["label"], [m["value"] for m in r["marks"]]) for r in spec["rows"]]
    assert rows == [("a", [5e5, 1e6, 1.5e6]), ("b", [1e6, 2e6, 3e6])]
    assert "response from due time" in spec["title"]
    assert "time from scan start" not in spec["title"]
    assert p["footnotes"] == []
    bullet, counts, scan = [d["spec"] for d in p["support"]]
    assert [(r["label"], [m["value"] for m in r["marks"]]) for r in bullet["rows"]] == [
        ("a", [1000.0]),
        ("b", [1000.0]),
    ]
    assert [(f["label"], f["value"]) for f in bullet["refs"]] == [
        ("asked 1,000", 1000.0),
        ("rate missed below", 950.0),
    ]
    assert [
        (r["label"], [(m["system"], m["value"]) for m in r["marks"]])
        for r in counts["rows"]
    ] == [
        ("due", [("a", 2000.0), ("b", 2000.0)]),
        ("done", [("a", 2000.0), ("b", 2000.0)]),
        ("not started", [("a", 0.0), ("b", 0.0)]),
    ]
    assert scan["type"] == "ladder"
    assert "time from scan start" in scan["title"]
    # Each paced rank ran 1,000 scans in 1 s, so its scan time is 1 ms flat, not
    # the response from due time that the lead plots.
    assert [(r["label"], [m["value"] for m in r["marks"]]) for r in scan["rows"]] == [
        ("a", [1e6, 1e6, 1e6]),
        ("b", [1e6, 1e6, 1e6]),
    ]


RESPONSE = [
    ("p50", 1e6, 1e6, 1e6),
    ("p90", 2e6, 2e6, 2e6),
    ("p99", 3_370_000_000.0, 3e9, 4.1e9),
]
SCAN = [
    ("p50", 5e5, 5e5, 5e5),
    ("p90", 1e6, 1e6, 1e6),
    ("p99", 1_640_000.0, 1.2e6, 2e6),
]


@pytest.mark.parametrize(
    ("ops", "done", "response", "scan"),
    [
        (2000, 2000, (RESPONSE, ""), (SCAN, "")),
        (40, 2000, (RESPONSE, ""), (SCAN[:2], "p99 n/a · 40 ops")),
        (2000, 50, (RESPONSE[:2], "p99 n/a · 50 ops"), (SCAN, "")),
    ],
)
def test_paced_list_response_and_scan_time_ladders_keep_their_own_population(
    tmp_path: Path,
    ops: int,
    done: int,
    response: tuple[list[tuple[str, float, float, float]], str],
    scan: tuple[list[tuple[str, float, float, float]], str],
) -> None:
    """The response ladder reads the scans' response from due time and the scan
    time ladder the cell's own latency from scan start, each the median and
    range of its repeats, in separately named charts and table twins, each
    percentile under the floor of its own count (done scans, or the cell's ops)
    left out and named."""
    p = part(
        graphs_report(tmp_path, a=paced_list(ops, done)),
        "metadata.list",
        "list · paced",
    )
    ladders = [p["lead"], *(d for d in p["support"] if d["spec"]["type"] == "ladder")]
    for d, (want, note) in zip(ladders, (response, scan), strict=True):
        (row,) = d["spec"]["rows"]
        assert (
            [(m["stat"], m["value"], m["min"], m["max"]) for m in row["marks"]],
            row["note"],
        ) == (want, note)
        assert [(t["x"], t["median"], t["min"], t["max"]) for t in d["table"]] == [
            (f"2r·2n · {stat}", *v) for stat, *v in want
        ]
    titles = [d["spec"]["title"] for d in ladders]
    assert "scan response" in titles[0]
    assert "response from due time" in titles[0]
    assert "List latency" in titles[1]
    assert "time from scan start" in titles[1]


def test_rule_15_ladders_keep_a_percentile_at_its_floor(corpus: Corpus) -> None:
    """mkdir_tree's b runs 680 ops a repeat, over the p99 floor of 100, so its
    row has a p99; swarm.checkout's 2 and 8 forks draw only the p50 and max lines."""
    spec = support(corpus("metadata.mkdir_tree"), "metadata.mkdir_tree", "ladder")
    (b,) = [r for r in spec["rows"] if r["label"] == "b"]
    assert [m["stat"] for m in b["marks"]] == ["p50", "p90", "p99"]
    checkout = lead(corpus("swarm.checkout"), "swarm.checkout")
    assert [
        (line["system"], line["stat"], [(p["x"], p["median"]) for p in line["points"]])
        for line in checkout["series"]
    ] == [
        ("a", "p50", [(2, 5e8), (8, 5e8)]),
        ("a", "max", [(2, 5e8), (8, 5e8)]),
        ("b", "p50", [(2, 1e9), (8, 1e9)]),
        ("b", "max", [(2, 1e9), (8, 1e9)]),
    ]


def test_pair_draws_open_then_filled_with_its_change(corpus: Corpus) -> None:
    """a saves 5 times in 0.5 s under rank0 and in 1 s under all_ranks, so its
    slowest save takes 0.1 s and 0.2 s, a change of +100%."""
    spec = lead(corpus("checkpoint.torch_save"), "checkpoint.torch_save")
    (row,) = [r for r in spec["rows"] if r["label"] == "a"]
    assert [(m["stat"], m["open"], m["value"]) for m in row["marks"]] == [
        ("rank0", True, 1e8),
        ("all_ranks", False, 2e8),
    ]
    assert (row["note"], spec["x"]["scale"]) == ("+100%", "log")


def test_stat_reads_existing_names_and_pairs_missing(tmp_path: Path) -> None:
    """a stats existing and missing names and b only missing ones. The lead
    starts at the headline's `names=existing` though more systems ran
    `missing`, and the pair draws a's missing-name p50 at four times its
    existing one."""

    def stat(names: str, ops: int) -> list[RunRecord]:
        return repeats(3, "metadata.stat", "stat", 2, 2, ops, params={"names": names})

    out = graphs_report(
        tmp_path,
        a=[*stat("existing", 400), *stat("missing", 100)],
        b=stat("missing", 50),
    )
    assert lead(out, "metadata.stat")["rows"][0]["held"] == {"names": "existing"}
    rows = support(out, "metadata.stat", "pair")["rows"]
    assert [
        (
            r["label"],
            [(m["stat"], m["open"], m["value"]) for m in r["marks"]],
            r["note"],
        )
        for r in rows
    ] == [
        ("a", [("existing", True, 2.5e6), ("missing", False, 1e7)], "+300%"),
        ("b", [("missing", False, 2e7)], ""),
    ]


def test_import_lead_holds_module_imports(tmp_path: Path) -> None:
    """a imports one module and a generated environment, and b only the
    environment. The lead starts at the headline's `env_profile=none` though more
    systems imported an environment."""

    def imports(env_profile: str) -> list[RunRecord]:
        params = {"env_profile": env_profile}
        return repeats(3, "workflow.python_import", "import", 2, 2, 10, params=params)

    out = graphs_report(
        tmp_path, a=[*imports("none"), *imports("venv")], b=imports("venv")
    )
    held = lead(out, "workflow.python_import")["rows"][0]["held"]
    assert held == {"env_profile": "none"}


def test_import_lead_keeps_both_profiles(tmp_path: Path) -> None:
    """a imports one module and a generated environment, and b only the
    environment. The lead facets both profiles. The scoreboard's opening row
    reads the shared environment profile and keeps the module row as a variant."""

    def imports(env_profile: str) -> list[RunRecord]:
        params = {"env_profile": env_profile}
        return [
            r
            for nodes in (2, 4)
            for r in repeats(
                3, "workflow.python_import", "import", nodes, nodes, 10, params=params
            )
        ]

    out = graphs_report(
        tmp_path, a=[*imports("none"), *imports("venv")], b=imports("venv")
    )
    spec = lead(out, "workflow.python_import")
    assert spec["facets"]["values"] == ["none", "venv"]
    (board,) = [
        r
        for r in view(out)["overview"]["boards"]["2r·2n"]
        if r["benchmark"] == "workflow.python_import"
    ]
    (module,) = {s["points"][0]["pin"] for s in spec["series"] if s["facet"] == "none"}
    env = {
        s["system"]: s["points"][0]["pin"]
        for s in spec["series"]
        if s["facet"] == "venv"
    }
    assert {c["system"]: c["pin"] for c in board["cells"]} == env
    (variant,) = board["variants"]
    assert variant["variant_words"] == ["env_profile none"]
    assert [c["pin"] for c in variant["cells"]] == [module, None]


def test_read_lead_holds_whole_file_reads(tmp_path: Path) -> None:
    """a reads whole files, in records written before data.read gained
    read_fraction and access, and a quarter of each file's ranges. b reads only
    the quarter, and its whole-file record was skipped. The lead starts at the
    headline's whole sequential reads though more systems ran sparse ones, and
    the rail gives b's skip as its reason there."""

    def read(ops: int, **sparse: Any) -> list[RunRecord]:
        params = {"file_size": [MIB], **sparse}
        return old(repeats(3, "data.read", f"read-{MIB}", 2, 2, ops, params=params), 5)

    quarter = {"read_fraction": 0.25, "access": "random"}
    skip = rec(
        "data.read", f"read-{MIB}", 2, 2, 10, params={"file_size": [MIB]}, skipped=True
    )
    out = graphs_report(
        tmp_path,
        a=[*read(100), *read(400, **quarter)],
        b=[*old([skip], 5), *read(200, **quarter)],
    )
    assert lead(out, "data.read")["rows"][0]["held"] == {
        "access": "sequential",
        "read_fraction": "1.0",
    }
    (rail,) = [r for r in view(out)["overview"]["rail"] if r["name"] == "data.read"]
    assert rail["reasons"] == {"2r·2n": {"b": "skipped: no"}}


def test_old_reads_keep_the_checkpoint_tick(tmp_path: Path) -> None:
    """64 MiB direct reads written before data.read gained read_fraction and
    access hold the headline's whole sequential reads, so the dcp_load_full lead
    keeps each system's data.read tick."""

    def read(scale: int) -> list[RunRecord]:
        params = {"file_size": [64 * MIB], "io_mode": "direct"}
        ops = 10 * scale
        records = repeats(
            3,
            "data.read",
            f"read-{64 * MIB}",
            2,
            2,
            ops,
            nbytes=ops * 64 * MIB,
            params=params,
        )
        return old(records, 5)

    out = graphs_report(
        tmp_path,
        a=[*read(2), *checkpoint_load(2)],
        b=[*read(1), *checkpoint_load(1)],
    )
    refs = lead(out, "checkpoint.dcp_load_full")["refs"]
    tick = "tick: data.read 64 MiB direct, cold, per node"
    assert [(r["system"], r["value"], r["label"]) for r in refs] == [
        ("a", 1342177280.0, tick),
        ("b", 671088640.0, tick),
    ]


def test_old_reads_keep_the_checkpoint_reference(tmp_path: Path) -> None:
    """64 MiB direct reads written before data.read gained read_fraction and
    access hold the headline's whole sequential reads, so the dcp_load_full lead
    keeps each system's data.read reference at its matching placement."""

    def read(scale: int, count: int) -> list[RunRecord]:
        params = {"file_size": [64 * MIB], "io_mode": "direct"}
        ops = 10 * scale
        records = repeats(
            3,
            "data.read",
            f"read-{64 * MIB}",
            count,
            count,
            ops,
            nbytes=ops * 64 * MIB,
            params=params,
        )
        return old(records, 5)

    benchmark = "checkpoint.dcp_load_full"
    out = graphs_report(
        tmp_path,
        **{
            system: [
                r
                for count in (2, 4)
                for r in [
                    *read(scale, count),
                    *repeats(
                        3,
                        benchmark,
                        "load",
                        count,
                        count,
                        5,
                        nbytes=2**30 * scale,
                        params={"target_bytes": 2**30},
                    ),
                ]
            ]
            for system, scale in (("a", 2), ("b", 1))
        },
    )
    chart = parts(out, benchmark)[0]["lead"]
    spec = chart["spec"]
    ref = "data.read 64 MiB direct, cold, per node"
    assert spec["x"]["kind"] == "scale"
    assert [
        (s["system"], [p["note"] for p in s["points"]]) for s in spec["series"]
    ] == [
        ("a", [f"Reference {ref} at 1.34 GB/s"] * 2),
        ("b", [f"Reference {ref} at 671.09 MB/s"] * 2),
    ]
    assert [r["note"] for r in chart["table"]] == [
        f"Reference {ref} at 1.34 GB/s",
        f"Reference {ref} at 1.34 GB/s",
        f"Reference {ref} at 671.09 MB/s",
        f"Reference {ref} at 671.09 MB/s",
    ]


def test_stat_pair_counts_an_old_skipped_level(tmp_path: Path) -> None:
    """a's records stat missing names, and its record written before
    metadata.stat gained `names`, so of existing names, was skipped. The pair
    still has two levels to draw."""

    def stat(ops: int) -> list[RunRecord]:
        params = {"names": "missing"}
        return old(repeats(3, "metadata.stat", "stat", 2, 2, ops, params=params), 2)

    skip = rec("metadata.stat", "stat", 2, 2, 10, skipped=True)
    out = graphs_report(tmp_path, a=[*old([skip], 2), *stat(100)], b=stat(50))
    (p,) = parts(out, "metadata.stat")
    assert p["lead"]["spec"]["type"] == "ladder"
    assert [d["spec"]["type"] for d in p["support"]] == ["dots", "stragglers", "pair"]


def test_board_checks_count_an_old_failed_record(tmp_path: Path) -> None:
    """a's failed 4r·2n record, written before swarm.board gained `quiet_ms`, has
    no cell, and quiet_ms 0 and 50 share the visibility part, so its checks join
    that part."""

    def boards(**quiet: int) -> list[RunRecord]:
        params = {"poll_interval_ms": 100, **quiet}
        records = repeats(3, "swarm.board", "visibility", 2, 2, 50, params=params)
        return old(records, 4)

    broke = rec(
        "swarm.board",
        "visibility",
        4,
        2,
        50,
        params={"poll_interval_ms": 100},
        semantics=(check("close_to_open", True, 100, 2),),
    )
    error = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="no", rank=0)
    failed = broke.model_copy(update={"status": "failed", "error": error})
    out = graphs_report(
        tmp_path,
        a=[*boards(), *boards(quiet_ms=50), *old([failed], 4)],
        b=[*boards(), *boards(quiet_ms=50)],
    )
    found = {
        p["id"]: [
            (c["system"], c["place"], c["violations"], c["checked"])
            for r in d["spec"]["rows"]
            for c in r["cells"]
        ]
        for p in parts(out, "swarm.board")
        for d in p["support"]
        if d["spec"]["type"] == "checks"
    }
    assert found == {"visibility": [("a", "4r·2n", 2, 100)]}


def test_read_fraction_sweep_draws_along_the_fraction(tmp_path: Path) -> None:
    """a and b each read a quarter and a half of each file's ranges, so a support
    chart runs along read_fraction."""

    def read(fraction: float, ops: int) -> list[RunRecord]:
        params = {
            "file_size": [MIB],
            "read_fraction": fraction,
            "access": "random",
            "range_bytes": 4096,
        }
        return repeats(
            3,
            "data.read",
            f"read-{MIB}",
            2,
            2,
            ops,
            nbytes=ops * int(fraction * MIB),
            params=params,
        )

    out = graphs_report(
        tmp_path,
        a=[*read(0.25, 100), *read(0.5, 200)],
        b=[*read(0.25, 50), *read(0.5, 100)],
    )
    (spec,) = [
        d["spec"]
        for d in parts(out, "data.read")[0]["support"]
        if d["spec"]["id"] == "data.read:read:throughput_bps:read_fraction"
    ]
    assert (spec["x"]["param"], spec["x"]["ticks"]) == (
        "read_fraction",
        ["0.25", "0.5"],
    )


def test_fsync_pair_note_says_when_the_levels_ranges_overlap(tmp_path: Path) -> None:
    """a creates at 1000 to 2000 ops/s without dir fsync and 800 to 1600 with
    it, so its -22% reads `ranges overlap`. b's 2000 and 1000 stay apart, so its
    -50% stands alone. c's ranges meet at 2000, which counts as an overlap, as in
    `charts.leadGroups`. d's 2000 and 1994 ops/s differ by 0.3%, which reads
    `0%`, never `-0%`. The caption says when the sync runs and where it
    counts."""

    def create(fsync: bool, *seconds: float) -> list[RunRecord]:
        params = {"fsync_dir": fsync, "layout": "shared"}
        return [
            rec(
                "metadata.create",
                "create",
                2,
                2,
                1000,
                duration_ns=round(s * SECOND),
                params=params,
            )
            for s in seconds
        ]

    out = graphs_report(
        tmp_path,
        a=create(False, 1, 1.25, 2) + create(True, 1.25, 1.6, 2.5),
        b=create(False, 1, 1, 1) + create(True, 2, 2, 2),
        c=create(False, 1, 1, 1) + create(True, 1, 2, 2),
        d=create(False, 1, 1, 1) + create(True, 1.003, 1.003, 1.003),
    )
    (pair,) = [
        d
        for d in parts(out, "metadata.create")[0]["support"]
        if d["spec"]["type"] == "pair"
    ]
    assert [(r["label"], r["note"]) for r in pair["spec"]["rows"]] == [
        ("a", "-22% · ranges overlap"),
        ("b", "-50%"),
        ("c", "-50% · ranges overlap"),
        ("d", "0%"),
    ]
    assert pair["caption"] == (
        "Dir fsync syncs each directory a rank's ops changed once, after its last op. "
        "The sync counts in the rate, not in per-op latency."
    )


def test_pair_note_rounds_a_half_percent_away_from_zero(tmp_path: Path) -> None:
    """Each system creates 200 files without dir fsync and the second count with
    it, in 3 s, so its rates are floats such as 66.66666666666667 and 67.0. 201
    is a change of exactly +0.5%, which the exact ratio of the two floats puts
    7e-15 under the half, 203 is +1.5% at 1e-16 under it, 205 is +2.5% at 1.4e-14
    under it, and 197 is -1.5% at 1e-16 short of it, so each reads one whole
    percent further from zero only with the slack. 199 is -0.5% and lands past
    the half. 1004 and 996 of 1000 are +0.4% and -0.4% and read `0%`."""

    def create(before: int, after: int) -> list[RunRecord]:
        return [
            rec(
                "metadata.create",
                "create",
                1,
                1,
                ops,
                duration_ns=3 * SECOND,
                params={"fsync_dir": fsync, "layout": "shared"},
            )
            for fsync, ops in ((False, before), (True, after))
            for _ in range(3)
        ]

    out = graphs_report(
        tmp_path,
        a=create(200, 201),
        b=create(200, 203),
        c=create(200, 205),
        d=create(200, 197),
        e=create(200, 199),
        f=create(1000, 1004),
        g=create(1000, 996),
    )
    (pair,) = [
        d
        for d in parts(out, "metadata.create")[0]["support"]
        if d["spec"]["type"] == "pair"
    ]
    assert [(r["label"], r["note"]) for r in pair["spec"]["rows"]] == [
        ("a", "+1%"),
        ("b", "+2%"),
        ("c", "+3%"),
        ("d", "-2%"),
        ("e", "-1%"),
        ("f", "0%"),
        ("g", "0%"),
    ]


def test_group_shows_a_skipped_level_by_its_message(corpus: Corpus) -> None:
    """b's reflink record is skipped with the message `no`, so its row names b
    `skipped: no` and draws a's mark only, never a zero."""
    rows = {
        r["label"]: r
        for r in lead(corpus("workflow.copy_tree"), "workflow.copy_tree")["rows"]
    }
    assert [m["system"] for m in rows["reflink"]["marks"]] == ["a"]
    assert rows["reflink"]["missing"] == {"b": "skipped: no"}
    assert [m["value"] for m in rows["copy"]["marks"]] == [4e8, 8e8]


def test_group_keeps_a_level_that_every_system_skipped(tmp_path: Path) -> None:
    out = graphs_report(tmp_path, b=workflow(1, False))
    rows = {r["label"]: r for r in lead(out, "workflow.copy_tree")["rows"]}
    assert (rows["reflink"]["marks"], rows["reflink"]["missing"]) == (
        [],
        {"b": "skipped: no"},
    )


@pytest.mark.parametrize(
    ("benchmark", "phase", "param", "levels"),
    [
        ("swarm.board", "visibility", "change", ["grow", "same_size", "shrink"]),
        ("swarm.publish", "publish", "layout", ["nested", "wide"]),
    ],
)
def test_forum_and_layout_sweeps_draw_a_group(
    tmp_path: Path, benchmark: str, phase: str, param: str, levels: list[str]
) -> None:
    """Cells that differ only in how a board changes or how attempts are laid
    out draw a support group of p99 by level."""
    records = [
        r
        for level in levels
        for r in repeats(3, benchmark, phase, 2, 2, 50, params={param: level})
    ]
    spec = support(graphs_report(tmp_path, a=records), benchmark, "group")
    assert (spec["levels"], spec["x"]["metric"]) == (levels, "latency_p99_ns")


@pytest.mark.parametrize(
    ("benchmark", "phase", "param", "metric", "caption"),
    [
        (
            "swarm.state",
            "update",
            "key_dirs",
            "latency_p99_ns",
            "keys spread over directories",
        ),
        (
            "swarm.publish",
            "browse",
            "history_attempts",
            "latency_p50_ns",
            "past attempts per publisher",
        ),
    ],
)
def test_directory_size_sweeps_draw_a_size_chart_that_names_the_scale(
    tmp_path: Path, benchmark: str, phase: str, param: str, metric: str, caption: str
) -> None:
    """Three values of a param that sizes the store's directories, each at
    16 ranks on 2 nodes, draw a support chart along it whose ticks are the values
    and whose every point names its ranks, nodes, and ranks per node."""
    records = [
        r
        for k in (1, 4, 16)
        for r in repeats(
            3,
            benchmark,
            phase,
            16,
            2,
            200,
            params={param: k},
            semantics=(check("close_to_open", True, 100),),
        )
    ]
    (p,) = parts(graphs_report(tmp_path, a=records), benchmark)
    (d,) = [
        d
        for d in p["support"]
        if d["spec"].get("x", {}).get("param") == param
        and d["spec"]["y"]["metric"] == metric
    ]
    places = {
        (q["ranks"], q["nodes"], q["rpn"]) for q in d["spec"]["series"][0]["points"]
    }
    assert (d["spec"]["x"]["ticks"], d["caption"], places) == (
        ["1", "4", "16"],
        caption,
        {(16, 2, 8)},
    )


def test_graphs_page_defines_the_swarm_layout_and_forum_terms(corpus: Corpus) -> None:
    """The graphs page links the glossary entries of `key_dirs`, `publish=copyfile`,
    and the `.nfs` names that swarm.publish leftovers count."""
    out = corpus("swarm")
    page = (out / "explorer" / "graphs.html").read_text()
    glossary = (out / "explorer" / "glossary.html").read_text()
    for term, slug in (
        ("Copy over the live file", "copy-over-the-live-file"),
        ("Key directories", "key-directories"),
        ("Silly rename", "silly-rename"),
    ):
        assert f'href="glossary.html#{slug}"' in page
        assert f'<dt id="{slug}">{term}</dt>' in glossary


def test_check_matrix_counts_per_system_and_placement(corpus: Corpus) -> None:
    """Three records of 1,000 checks each; b breaks 2 a record, a promised
    violation, and coord.append's unpromised violations read as info."""
    (row,) = lead(corpus("coord.lock"), "coord.lock")["rows"]
    found = [
        (c["system"], c["place"], c["violations"], c["checked"], c["state"])
        for c in row["cells"]
    ]
    assert found == [
        ("a", "2r·2n", 0, 3000, "held"),
        ("a", "8r·2n", 0, 3000, "held"),
        ("b", "2r·2n", 6, 3000, "broken"),
        ("b", "8r·2n", 6, 3000, "broken"),
    ]
    (append,) = lead(corpus("coord.append"), "coord.append")["rows"]
    assert {c["state"] for c in append["cells"]} == {"info"}


@pytest.mark.parametrize(
    ("promised", "checked", "timed_out", "state"),
    [
        (True, 1000, 2, "inconclusive"),
        (True, 0, 0, "unchecked"),
        (False, 1000, 2, "info"),
        (True, 1000, 0, "held"),
    ],
)
def test_check_matrix_reads_timeouts_and_unchecked_events(
    tmp_path: Path, promised: bool, checked: int, timed_out: int, state: str
) -> None:
    """A promised timeout without violations is inconclusive, never held, and a
    check that judged no event reads unchecked, never held."""
    found = check("fcntl_exclusion", promised, checked, 0, timed_out)
    out = graphs_report(
        tmp_path, a=[rec("coord.lock", "lock", 2, 2, 50, semantics=(found,))]
    )
    ((cell,),) = [r["cells"] for r in lead(out, "coord.lock")["rows"]]
    assert (cell["state"], cell["checked"], cell["timed_out"]) == (
        state,
        checked,
        timed_out,
    )


def lock_checks(
    tmp_path: Path, *variants: tuple[float, tuple[SemanticsCheck, ...]]
) -> Path:
    """A report of system a's coord.lock at 2r·2n, one record per check of each
    `(duration_s, checks)` variant."""
    records = [
        rec(
            "coord.lock",
            "lock",
            2,
            2,
            500,
            params={"duration_s": duration},
            semantics=(found,),
        )
        for duration, checks in variants
        for found in checks
    ]
    return graphs_report(tmp_path, a=records)


SAW = "rank 1 saw 41 after 40"
"""The example of every violating `check` row."""


def check_cells(out: Path) -> dict[str, tuple[Any, ...]]:
    """The fcntl_exclusion cell of each coord.lock part."""
    found = {}
    for p in parts(out, "coord.lock"):
        ((cell,),) = [r["cells"] for r in p["lead"]["spec"]["rows"]]
        found[p["id"]] = tuple(
            cell[k]
            for k in (
                "state",
                "promised",
                "violations",
                "timed_out",
                "checked",
                "example",
            )
        )
    return found


@pytest.mark.parametrize(
    ("checks", "cell", "board"),
    [
        (
            (
                check("fcntl_exclusion", True, 1000),
                check("fcntl_exclusion", False, 1000, 2),
                check("fcntl_exclusion", False, 1000, 2),
            ),
            ("info", False, 4, 0, 2000, SAW),
            {
                "glyph": "ⓘ",
                "text": "4 / 2k ⓘ",
                "detail": "fcntl_exclusion: 4 of 2,000",
                "property": "fcntl_exclusion",
                "where": [],
            },
        ),
        (
            (
                check("fcntl_exclusion", True, 1000, 1),
                check("fcntl_exclusion", True, 1000),
                check("fcntl_exclusion", False, 1000),
            ),
            ("broken", True, 1, 0, 2000, SAW),
            {
                "glyph": "✕",
                "text": "1 / 2k ✕",
                "detail": "fcntl_exclusion: 1 of 2,000",
                "property": "fcntl_exclusion",
                "where": [],
            },
        ),
        (
            (
                check("fcntl_exclusion", True, 1000),
                check("fcntl_exclusion", False, 1000, timed_out=5),
                check("fcntl_exclusion", False, 1000, timed_out=5),
            ),
            ("info", False, 0, 10, 2000, None),
            {
                "glyph": "ⓘ",
                "text": "10 / 2k ⓘ timed out",
                "detail": "fcntl_exclusion: 0 of 2,000, 10 timed out",
                "property": "",
                "where": [],
            },
        ),
        (
            (
                check("fcntl_exclusion", True, 1000, timed_out=3),
                check("fcntl_exclusion", False, 1000, 2),
                check("fcntl_exclusion", False, 1000, 2),
            ),
            ("inconclusive", True, 0, 3, 1000, None),
            {
                "glyph": "!",
                "text": "3 / 1k ! timed out",
                "detail": "fcntl_exclusion: 0 of 1,000, 3 timed out",
                "property": "",
                "where": [],
            },
        ),
    ],
    ids=[
        "promised_held_unpromised_broke",
        "promised_broke",
        "promised_held_unpromised_timed_out",
        "promised_timed_out_unpromised_broke",
    ],
)
def test_check_matrix_and_overview_share_one_promise_aware_verdict(
    tmp_path: Path,
    checks: tuple[SemanticsCheck, ...],
    cell: tuple[Any, ...],
    board: dict[str, str],
) -> None:
    """Only a promised violation breaks a property and only a promised timeout
    leaves it inconclusive; an unpromised event reads info over the unpromised
    rows that saw it, with their example. The check matrix and the Overview
    give the same verdict and counts."""
    out = lock_checks(tmp_path, (10.0, checks))
    assert check_cells(out) == {"lock": cell}
    page = (out / "explorer" / "graphs.html").read_text()
    data = re.search(r'id="graphs-view">(.*?)</script>', page)
    assert data is not None
    (lock,) = [
        r
        for r in json.loads(data.group(1))["overview"]["boards"]["2r·2n"]
        if r["benchmark"] == "coord.lock"
    ]
    assert {c["system"]: c["check"] for c in lock["cells"]} == {"a": board}


def test_check_matrix_keeps_each_duration_variant_apart(tmp_path: Path) -> None:
    """At 10 s a promised record holds while two unpromised ones break; at 30 s a
    promised record breaks. Each duration part reads only its own records."""
    out = lock_checks(
        tmp_path,
        (
            10.0,
            (
                check("fcntl_exclusion", True, 1000),
                check("fcntl_exclusion", False, 1000, 2),
                check("fcntl_exclusion", False, 1000, 2),
            ),
        ),
        (
            30.0,
            (
                check("fcntl_exclusion", True, 1000, 1),
                check("fcntl_exclusion", True, 1000),
                check("fcntl_exclusion", True, 1000),
            ),
        ),
    )
    assert check_cells(out) == {
        "lock · duration_s 10.0": ("info", False, 4, 0, 2000, SAW),
        "lock · duration_s 30.0": ("broken", True, 1, 0, 3000, SAW),
    }


def test_every_benchmark_has_a_headline_row() -> None:
    """Every registered benchmark has one `HEADLINE` row, which names both the
    metric the graphs page ranks and, by phase, the metric the answers lead with
    where it is not the judged rate, which `headline` returns."""
    assert set(HEADLINE) == set(REGISTRY)
    assert [
        headline("checkpoint.torch_save", "save", "throughput_bps"),
        headline("coord.append", "append", "ops_per_s"),
        headline("swarm.board", "race", "ops_per_s"),
        headline("swarm.board", "race-publish", "ops_per_s"),
        headline("data.read", "read", "throughput_bps"),
    ] == ["latency_p50_ns", None, None, "latency_p50_ns", "throughput_bps"]
    assert HEADLINE["checkpoint.torch_save"].metric == "latency_max_ns"


def test_why_is_set_exactly_where_the_scoreboard_and_answers_read_apart() -> None:
    """A row whose answers lead, at a phase its scoreboard reads, with another
    metric than the row ranks carries a why that names both metrics. A row whose
    answers lead with the metric it ranks carries none. A `data.read` or
    `data.write` cell averaging under 64 KiB per op (`IOPS_OP_BYTES`) is judged by
    op rate, so its answers can lead with files per second while the row ranks
    throughput. This test takes each row's judged rate from `rate_metric`, with
    the held 64 MiB `file_size` of those rows as the bytes of one op.
    """
    differ: dict[str, set[str]] = {}
    for name, head in HEADLINE.items():
        size = head.held.get("file_size")
        op_bytes = None if size is None else parse_bytes(size.replace(" ", ""))
        judged_rate = (
            "rate_metric"
            if head.metric == "rate_metric"
            else rate_metric(name, op_bytes)
        )
        if (phase := head.held.get("phase")) is not None:
            key = head.answer_key(phase)
            metrics = {head.answers[key] if key is not None else judged_rate}
        else:
            metrics = {
                metric for key, metric in head.answers.items() if not key.endswith("-")
            } or {judged_rate}
        apart = {
            metric for metric in metrics if metric is not None and metric != head.metric
        }
        if apart:
            differ[name] = apart
    assert set(differ) == {
        "checkpoint.dcp_save",
        "checkpoint.dcp_load",
        "checkpoint.dcp_load_full",
        "checkpoint.torch_save",
        "checkpoint.torch_load",
        "coord.claim",
        "coord.lock",
        "coord.pingpong",
        "coord.replace",
        "swarm.state",
        "swarm.sqlite",
        "swarm.checkout",
        "swarm.publish",
        "workflow.conda",
        "agent.session",
        "agent.tools",
    }
    assert {name for name, head in HEADLINE.items() if head.why} == set(differ)
    stats = {
        "latency_max_ns": "max",
        "latency_p99_ns": "p99",
        "latency_p50_ns": "p50",
        "cost_p50_ns": "p50 difference from node-local",
        "throughput_per_node": "throughput per node",
    }
    for name, answer_metrics in differ.items():
        head = HEADLINE[name]
        ranked = f"ranks the {stats[head.metric]}"
        assert ranked in head.why, name
        rate = "throughput" if name.startswith("checkpoint.") else "rate"
        answers = next(
            (
                clause
                for clause in head.why.split(";")
                if clause.lstrip().startswith(("Answers", "answers"))
            ),
            "",
        )
        for metric in answer_metrics:
            answer = "p50" if metric == "latency_p50_ns" else rate
            assert answer in answers, name


def test_why_for_names_the_phases_whose_views_give_the_why() -> None:
    """A row gives its why at its held phase, or at every phase if it holds none."""
    publish = HEADLINE["swarm.publish"]
    conda = HEADLINE["workflow.conda"]
    claim = HEADLINE["coord.claim"]
    create = HEADLINE["metadata.create"]
    assert [
        publish.why_for("publish") == publish.why and publish.why != "",
        publish.why_for("reap") == "",
        publish.why_for("evaluate") == "",
        conda.why_for("install") == conda.why and conda.why != "",
        conda.why_for("clone") == "",
        conda.why_for("import") == "",
        claim.why_for("claim") == claim.why and claim.why != "",
        create.why_for("create") == "",
    ] == [True, True, True, True, True, True, True, True]


def stalled(records: list[RunRecord], max_ns: int) -> list[RunRecord]:
    """Return `records` with each phase's slowest op at `max_ns`."""
    out = []
    for r in records:
        (phase,) = r.phases
        latency = phase.latency.model_copy(update={"max_ns": max_ns})
        out.append(
            r.model_copy(
                update={"phases": [phase.model_copy(update={"latency": latency})]}
            )
        )
    return out


@pytest.mark.parametrize(
    ("benchmark", "phase"),
    [("coord.lock", "lock"), ("coord.replace", "replace"), ("swarm.state", "update")],
)
def test_lock_replace_and_state_ladders_draw_the_max(
    tmp_path: Path, benchmark: str, phase: str
) -> None:
    """A starved lock client, a reader stalled by a swap, or a blocked state update
    waits once in a repeat, too rare to move a p99. Each repeat here holds 1,000
    ops of 2 ms and one of 5 s, so the ladder draws the median of repeat max at
    5 s beside p50, p90, and p99 at 2 ms."""
    records = stalled(repeats(3, benchmark, phase, 2, 2, 500), 5 * SECOND)
    out = graphs_report(tmp_path, a=records)
    spec = lead(out, benchmark)
    assert spec["type"] == "ladder"
    (row,) = spec["rows"]
    assert [(m["stat"], m["value"]) for m in row["marks"]] == [
        ("p50", 2e6),
        ("p90", 2e6),
        ("p99", 2e6),
        ("max", 5e9),
    ]


_SLOW_LEADS = {
    "checkpoint.dcp_save": ("save", 5, {"device": "cpu"}),
    "agent.session": ("steady", 500, {"agents_per_rank": 1, "share": "private"}),
}


def slow_lead(root: Path, benchmark: str) -> Path:
    """Report three repeats at 2r·2n and 4r·2n, each with a 5 s stall."""
    phase, ops, params = _SLOW_LEADS[benchmark]
    records = [
        r
        for ranks in (2, 4)
        for r in repeats(3, benchmark, phase, ranks, 2, ops, params=params)
    ]
    return graphs_report(root, a=stalled(records, 5 * SECOND))


def test_a_lead_draws_the_max_where_one_slow_op_hides(tmp_path: Path) -> None:
    """Agent steady's scale lead puts the 5 s stall on its max line, beside
    three 2 ms percentile lines."""
    benchmark = "agent.session"
    spec = lead(slow_lead(tmp_path, benchmark), benchmark)
    assert spec["y"]["metric"] == "latency"
    assert {
        (s["stat"], pt["median"]) for s in spec["series"] for pt in s["points"]
    } == {
        ("p50", 2e6),
        ("p90", 2e6),
        ("p99", 2e6),
        ("max", 5e9),
    }


@needs_node
@pytest.mark.parametrize("benchmark", ["agent.session", "checkpoint.dcp_save"])
def test_a_lead_that_draws_the_max_lists_it_in_its_numbers(
    tmp_path: Path, benchmark: str
) -> None:
    """The agent.session steady and checkpoint.dcp_save leads give the max
    line's 5 s in the numbers table at each cell."""
    out = slow_lead(tmp_path, benchmark)
    page = (out / "explorer" / "graphs.html").read_text()
    found = list(walk(dom(page, f"?view=bench&b={benchmark}", "families")))
    table = next(n for n in found if n["attrs"].get("class") == "nums")
    head, *rows = table["children"]
    heads = [text(th) for th in head["children"]]
    assert "max" in heads
    col = heads.index("max")
    assert [
        text(r["children"][col]) for r in rows if r["attrs"].get("class") != "rownote"
    ] == ["5 s", "5 s"]


@needs_node
def test_a_synchronized_card_names_its_ops_per_repeat_as_ranks_times_events(
    tmp_path: Path,
) -> None:
    """The dcp_save cell has 7,200 ops a repeat over 2,400 ranks, or 3 events.
    The glossary's `Per-rank completion time` names that population, ranks × events.
    At one placement the lead draws as a ladder, whose table gives the max too.
    The torch_save ranks save apart, so their cell has no row note."""
    dcp_save = "checkpoint.dcp_save"
    torch_save = "checkpoint.torch_save"
    out = graphs_report(
        tmp_path,
        a=[
            *repeats(
                3,
                dcp_save,
                "save",
                2_400,
                600,
                3,
                params={"device": "cpu", "events": 3},
            ),
            *repeats(3, torch_save, "save", 2, 2, 5, params={"writer": "all_ranks"}),
        ],
    )
    page = (out / "explorer" / "graphs.html").read_text()

    def numbers(benchmark: str) -> tuple[list[str], list[str]]:
        nodes = walk(dom(page, f"?view=bench&b={benchmark}", "families"))
        table = next(n for n in nodes if n["attrs"].get("class") == "nums")
        head, *rows = table["children"]
        heads = [text(th) for th in head["children"]]
        notes = [text(r) for r in rows if r["attrs"].get("class") == "rownote"]
        return heads, notes

    _, torch_notes = numbers(torch_save)
    assert torch_notes == []
    heads, save_notes = numbers(dcp_save)
    expected_heads = ["scale", "value (p50)", "min–max", "p90", "p99", "max"]
    assert "scale" in heads
    start = heads.index("scale")
    assert heads[start : start + len(expected_heads)] == expected_heads
    assert save_notes == ["ops per repeat: 7,200 = 2,400 ranks × 3 events"]

    glossary = (out / "explorer" / "glossary.html").read_text()
    entry = re.search(
        r'<dt id="per-rank-completion-time">Per-rank completion time</dt>'
        r"\s*<dd>([^<]*)</dd>",
        glossary,
    )
    assert entry
    assert entry[1] == (
        "The time one rank took for its part of an op that every rank ends together, "
        "so the job waits for the slowest rank. Its percentiles run over ranks × "
        "events, one time per rank per event. The ranks' times in one event are about "
        "equal, so the percentiles sort the events, not a tail of many ops. The p50 "
        "is the median event, the faster of 2, and the max is the slowest event. "
        "With fewer than 10 events, p90 and p99 are the slowest event too."
    )


@needs_node
def test_a_dcp_save_fallback_draws_the_max_beside_the_p50(tmp_path: Path) -> None:
    """Each system saves at one placement, so the lead has one point per system
    and the card draws its fallback. Each rank does two equal saves in 1 s,
    so the max is 500 ms at both placements."""
    benchmark = "checkpoint.dcp_save"
    params = {"device": "cpu", "events": 2}
    out = graphs_report(
        tmp_path,
        a=repeats(3, benchmark, "save", 2, 2, 2, params=params),
        b=repeats(3, benchmark, "save", 4, 2, 2, params=params),
    )
    (p,) = parts(out, benchmark)
    spec = p["lead"]["spec"]
    assert (p["fallback_used"], spec["id"], spec["stats"]) == (
        True,
        "checkpoint.dcp_save:save:latency_with_max:ranks:pack2",
        ["p50", "p90", "p99", "max"],
    )

    heads, rows = card_numbers(out, benchmark)
    start = heads.index("value (p50)")
    assert heads[start : start + 5] == ["value (p50)", "min–max", "p90", "p99", "max"]
    col = heads.index("max")
    assert [
        text(r["children"][col]) for r in rows if r["attrs"].get("class") != "rownote"
    ] == ["500 ms", "500 ms"]


@needs_node
def test_an_ops_per_repeat_note_needs_ops_that_split_evenly_over_the_ranks(
    tmp_path: Path,
) -> None:
    """Two of a's six ranks do no op, so a repeat holds 8 loads, which 6 ranks do not
    split into whole events. All six of b's ranks load twice, so a repeat holds 12
    loads, 6 ranks × 2 events."""
    benchmark = "checkpoint.dcp_load_full"
    workload = load_scenario(benchmark).workload
    runs = {}
    for system, ops in (("a", 0), ("b", 2)):
        phase = make_phase(
            [
                (0, SECOND, 2_000_000, 2),
                (0, SECOND, 0, 2),
                (0, SECOND, 0, 2),
                (1, SECOND, 2_000_000, 2),
                (1, SECOND, 0, ops),
                (1, SECOND, 0, ops),
            ],
            name="load",
        )
        runs[system] = [
            make_record(
                phase,
                scenario=benchmark,
                params={"device": "cpu"},
                run_id=f"{system}-load-{i}",
            ).model_copy(update={"workload": workload})
            for i in range(3)
        ]
    out = graphs_report(tmp_path, **runs)
    assert numbers_row_labels(out, benchmark) == [
        "a",
        "b",
        "ops per repeat: 12 = 6 ranks × 2 events",
    ]


@needs_node
@pytest.mark.parametrize(
    ("world_size", "rows"),
    [(0, ["a"]), (2, ["a", "ops per repeat: 4 = 2 ranks × 2 events"])],
)
def test_a_record_of_no_ranks_reports_without_an_ops_per_repeat_note(
    tmp_path: Path, world_size: int, rows: list[str]
) -> None:
    """Two ranks each save twice, so a repeat holds 4 saves, 2 ranks × 2 events.
    A record whose world size is 0 names no ranks to split them over, so its row gets
    no note, and the report still exits 0."""
    benchmark = "checkpoint.dcp_save"
    records = repeats(
        3, benchmark, "save", 2, 2, 2, params={"device": "cpu", "events": 2}
    )
    out = graphs_report(
        tmp_path,
        a=[
            r.model_copy(
                update={"ranks": r.ranks.model_copy(update={"world_size": world_size})}
            )
            for r in records
        ],
    )
    assert numbers_row_labels(out, benchmark) == rows


@needs_node
def test_dcp_load_tiles_read_the_max_latency_line(tmp_path: Path) -> None:
    """The Dossier plots typical loads at 20 and 40 ms beside maxes of 5 and
    8 s. The Board and answer tiles read the max statistic."""
    benchmark = "checkpoint.dcp_load"
    out = graphs_report(
        tmp_path,
        **{
            system: stalled(
                [
                    r
                    for nodes in (2, 4)
                    for r in repeats(
                        3,
                        benchmark,
                        "load",
                        nodes,
                        nodes,
                        50,
                        params={"device": "cpu"},
                        duration_ns=seconds * SECOND,
                    )
                ],
                maximum * SECOND,
            )
            for system, seconds, maximum in (("a", 1, 5), ("b", 2, 8))
        },
    )
    page = (out / "explorer" / "graphs.html").read_text()
    dossier = list(walk(dom(page, f"?view=bench&b={benchmark}", "families")))
    board = walk(dom(page, f"?view=board&pick={benchmark}", "families"))
    assert [
        text(n)
        for n in dossier
        if n["attrs"].get("class") == "sub"
        and text(n).startswith("one rank's load of its shards of one checkpoint")
    ] == [
        (
            "one rank's load of its shards of one checkpoint · median of repeat p50, p90, p99, max · "
            "per-rank completion time · log"
        )
    ]

    def marks(nodes: Iterable[dict[str, Any]]) -> list[tuple[str, float]]:
        return [
            (a["data-stat"], float(a["data-median"]))
            for n in nodes
            if (a := n["attrs"]).get("data-metric") == "latency_with_max"
            and "data-stat" in a
        ]

    assert marks(dossier) == [
        (stat, ns) for stat in ("p50", "p90", "p99") for ns in (20e6, 20e6, 40e6, 40e6)
    ] + [("max", ns) for ns in (5e9, 5e9, 8e9, 8e9)]
    assert marks(board) == [("max", ns) for ns in (5e9, 5e9, 8e9, 8e9)]
    assert [
        text(child)
        for n in dossier
        if n["attrs"].get("class") == "answer"
        for child in n["children"]
        if child["tag"] == "b"
    ] == ["max 5 s", "max 8 s"]


def held_claims(root: Path, benchmark: str) -> Path:
    """Report 3 repeats of coord.claim at 2r·2n whose promised `rename_exclusive`
    check holds, so the card's lead is its check matrix."""
    held = (check("rename_exclusive", True, 200),)
    return graphs_report(
        root, a=repeats(3, benchmark, "claim", 2, 2, 100, semantics=held)
    )


def sleep_controls(root: Path, benchmark: str) -> Path:
    """Report the `sleep_control` records, so the card's lead is its controls
    table."""
    return graphs_report(root, a=sleep_control())


@needs_node
@pytest.mark.parametrize(
    ("build", "benchmark", "heads"),
    [
        (
            slow_lead,
            "checkpoint.dcp_save",
            ["value (p50)", "min–max", "p90", "p99", "max"],
        ),
        (
            slow_lead,
            "agent.session",
            ["value (p50)", "min–max", "p90", "p99", "max"],
        ),
        (
            held_claims,
            "coord.claim",
            ["value (p99)", "min–max", "p50", "p90", "repeats"],
        ),
        (
            sleep_controls,
            "selftest.sleep",
            ["value (p50)", "min–max", "p90", "p99", "repeats"],
        ),
    ],
)
def test_a_numbers_table_gives_the_value_statistic_once(
    tmp_path: Path, build: Callable[[Path, str], Path], benchmark: str, heads: list[str]
) -> None:
    """The value column of the dcp_save lead is its p50, that of the
    agent.session steady lead its p50, that of the coord.claim check matrix the
    p99 that its scoreboard row reads, and that of the selftest.sleep controls
    table the p50 it measures, so no latency column repeats it. All four tables
    include p90."""
    page = (build(tmp_path, benchmark) / "explorer" / "graphs.html").read_text()
    found = list(walk(dom(page, f"?view=bench&b={benchmark}", "families")))
    table = next(n for n in found if n["attrs"].get("class") == "nums")
    got = [text(th) for th in table["children"][0]["children"]]
    start = got.index("scale") + 1
    assert got[start : start + len(heads)] == heads


@needs_node
@pytest.mark.parametrize(
    ("placements", "p90_ns", "expected"),
    [
        pytest.param(
            ((4, 2, 500), (8, 4, 500)),
            3_000_000,
            [
                [
                    "system",
                    "scale",
                    "value",
                    "min–max",
                    "per node",
                    "p50",
                    "p90",
                    "p99",
                    "repeats",
                    "caveats",
                ],
                [
                    "a",
                    "4r·2n",
                    "2,000 creates/s",
                    "2,000–2,000 creates/s",
                    "1,000 creates/s",
                    "1 ms",
                    "3 ms",
                    "5 ms",
                    "3",
                    "",
                ],
                [
                    "a",
                    "8r·4n",
                    "4,000 creates/s",
                    "4,000–4,000 creates/s",
                    "1,000 creates/s",
                    "1 ms",
                    "3 ms",
                    "5 ms",
                    "3",
                    "",
                ],
            ],
            id="p90",
        ),
        pytest.param(
            ((4, 2, 500), (8, 4, 500)),
            None,
            [
                [
                    "system",
                    "scale",
                    "value",
                    "min–max",
                    "per node",
                    "p50",
                    "p99",
                    "repeats",
                    "caveats",
                ],
                [
                    "a",
                    "4r·2n",
                    "2,000 creates/s",
                    "2,000–2,000 creates/s",
                    "1,000 creates/s",
                    "1 ms",
                    "5 ms",
                    "3",
                    "",
                ],
                [
                    "a",
                    "8r·4n",
                    "4,000 creates/s",
                    "4,000–4,000 creates/s",
                    "1,000 creates/s",
                    "1 ms",
                    "5 ms",
                    "3",
                    "",
                ],
            ],
            id="no-p90",
        ),
        pytest.param(
            ((4, 2, 2), (8, 4, 500)),
            3_000_000,
            [
                [
                    "system",
                    "scale",
                    "value",
                    "min–max",
                    "per node",
                    "p50",
                    "p90",
                    "p99",
                    "repeats",
                    "caveats",
                ],
                [
                    "a",
                    "4r·2n",
                    "8 creates/s",
                    "8–8 creates/s",
                    "4 creates/s",
                    "1 ms",
                    "n/a · 8 ops",
                    "n/a · 8 ops",
                    "3",
                    "",
                ],
                [
                    "a",
                    "8r·4n",
                    "4,000 creates/s",
                    "4,000–4,000 creates/s",
                    "1,000 creates/s",
                    "1 ms",
                    "3 ms",
                    "5 ms",
                    "3",
                    "",
                ],
            ],
            id="floor-mixed",
        ),
    ],
)
def test_a_numbers_table_gives_the_p90_between_p50_and_p99(
    tmp_path: Path,
    placements: tuple[tuple[int, int, int], ...],
    p90_ns: int | None,
    expected: list[list[str]],
) -> None:
    """At 4 and 8 ranks, each rank creates 500 files in 1 s.
    The table shows 2,000 and 4,000 creates/s, with 1,000 creates/s per node at
    both scales. The records hold p50 1 ms, p90 3 ms, and p99 5 ms. The table
    shows p90 between p50 and p99 and omits the column when the records omit p90.
    In floor-mixed, each rank at 4 ranks creates 2 files instead, so that row
    shows 8 creates/s from 8 ops a repeat. Its p90 and p99 read n/a under their
    floors of 10 and 100 ops, and the 8 rank row keeps the p90 column with 3 ms.
    """
    records = []
    for ranks, nodes, ops in placements:
        for record in repeats(3, "metadata.create", "create", ranks, nodes, ops):
            (phase,) = record.phases
            latency = phase.latency.model_copy(
                update={
                    "p50_ns": 1_000_000,
                    "p90_ns": p90_ns,
                    "p99_ns": 5_000_000,
                    "max_ns": 9_000_000,
                }
            )
            phase = phase.model_copy(update={"latency": latency})
            records.append(record.model_copy(update={"phases": [phase]}))
    out = graphs_report(tmp_path, a=records)
    page = (out / "explorer" / "graphs.html").read_text()
    found = walk(dom(page, "?view=bench&b=metadata.create", "families"))
    table = next(n for n in found if n["attrs"].get("class") == "nums")
    rows = [[text(cell) for cell in row["children"]] for row in table["children"]]
    assert rows == expected


def test_rule_15_ladder_names_a_percentile_under_its_floor(tmp_path: Path) -> None:
    """At 2r·2n, a reads 20 files of 64 MiB a rank, 40 ops, and b 20 ops: each
    has a p90 but no p99, which no other value fills."""
    out = graphs_report(
        tmp_path,
        **{
            name: repeats(
                3,
                "data.read",
                "read-67108864",
                2,
                2,
                ops,
                nbytes=ops * 64 * MIB,
                params={"file_size": [64 * MIB], "io_mode": "direct"},
            )
            for name, ops in (("a", 20), ("b", 10))
        },
    )
    spec = support(out, "data.read", "ladder")
    rows = [
        (r["label"], r["note"], [m["stat"] for m in r["marks"]]) for r in spec["rows"]
    ]
    assert rows == [
        ("a", "p99 n/a · 40 ops", ["p50", "p90"]),
        ("b", "p99 n/a · 20 ops", ["p50", "p90"]),
    ]


@pytest.mark.parametrize(
    ("benchmark", "axis", "metric", "words"),
    [
        (
            "coord.lock",
            "y",
            "latency_with_max",
            ("locked increment", "per op", "median of repeat p50, p90, p99, max"),
        ),
        (
            "checkpoint.dcp_load_full",
            "x",
            "latency",
            (
                "one rank's load of a whole checkpoint",
                "per-rank completion time",
                "median of repeat p50, p90, p99, max",
            ),
        ),
    ],
)
def test_rule_16_latency_title_names_op_statistics_and_population(
    corpus: Corpus, benchmark: str, axis: str, metric: str, words: tuple[str, ...]
) -> None:
    titles = [
        d["spec"]["title"]
        for d in parts(corpus(benchmark), benchmark)[0]["support"]
        if d["spec"].get(axis, {}).get("metric") == metric
    ]
    assert len(titles) == 1
    assert all(w in titles[0] for w in words), titles[0]


def test_dcp_save_latency_title_names_the_collective_population(corpus: Corpus) -> None:
    title = lead(corpus("checkpoint.dcp_save"), "checkpoint.dcp_save")["title"]
    assert "median of repeat p50, p90, p99, max · per-rank completion time" in title


def test_dcp_save_first_op_caption_names_each_ranks_part(corpus: Corpus) -> None:
    benchmark = "checkpoint.dcp_save"
    charts = part(corpus(benchmark), benchmark, "save")["support"]
    assert [
        chart["caption"]
        for chart in charts
        if chart["spec"].get("y", {}).get("metric") == "first_op"
    ] == ["The first op is each rank's part in the first save."]


def test_unpaced_list_ladder_names_latency_per_op(tmp_path: Path) -> None:
    """A metadata.list scan without `scan_rate`, as the s1 metadata runs at
    8r·2n give, plots each listing's latency, so its List latency ladder names
    `per op` and never the paced population, time from scan start. Its title
    names no time unit, since the axis ticks carry it."""
    out = list_cells(tmp_path, {"a": [(8, 2, 100, 100, SECOND)]})
    spec = lead(out, "metadata.list")
    assert spec["type"] == "ladder"
    assert spec["x"]["population"] == "per op"
    assert spec["title"] == (
        "List latency · one directory scan, a full listing of one directory,"
        " which the client directory cache can serve"
        " · median of repeat p50, p90, p99 · per op · log"
    )


@pytest.mark.parametrize(
    "name", ["metadata.create", "coord.lock", "swarm.sqlite", "data.read"]
)
def test_rule_12_catalog_charts_plot_allowed_metrics(corpus: Corpus, name: str) -> None:
    for p in parts(corpus(name), name):
        for d in [p["lead"], *p["support"]]:
            spec = d["spec"]
            if spec["type"] in ("checks", "ladder", "stragglers"):
                continue
            axis = spec["y"] if "series" in spec else spec["x"]
            if spec["type"] == "strip":
                assert axis["metric"] in ("duration_ns", "ops")
                assert axis["unit"] != "B/s"
                continue
            metrics = (
                [
                    RANK_SPREAD_METRICS.get(s["stat"], f"latency_{s['stat']}_ns")
                    for s in spec["series"]
                ]
                if spec.get("stats")
                else [axis["metric"]]
            )
            assert all(m in ALLOWED[name] for m in metrics)
            if not name.startswith("data."):
                assert axis["unit"] != "B/s"


def test_torch_save_support_keeps_the_single_placement(corpus: Corpus) -> None:
    (p,) = parts(corpus("checkpoint.torch_save"), "checkpoint.torch_save")
    assert p["lead"]["spec"]["type"] == "pair"
    ladder, throughput, per_node, stragglers = (d["spec"] for d in p["support"])
    assert (ladder["type"], stragglers["type"]) == ("ladder", "stragglers")
    assert [(c["type"], c["x"]["metric"]) for c in (throughput, per_node)] == [
        ("dots", "throughput_bps"),
        ("dots", "throughput_per_node"),
    ]
    assert [(m["stat"], m["value"]) for m in ladder["rows"][0]["marks"]] == [
        ("p50", 2e8),
        ("p90", 2e8),
        ("max", 2e8),
    ]
    assert p["footnotes"] == [
        (
            "first op vs all ops scale chart and rank spread scale chart omitted: "
            "one placement in the records"
        ),
    ]


def test_rule_30_every_chart_has_a_table_twin(corpus: Corpus) -> None:
    """The create lead has a point per system, fsync_dir, and placement, 8 rows,
    each with ranks, nodes, and ranks per node on its scale axis."""
    d = parts(corpus("metadata.create"), "metadata.create")[0]["lead"]
    assert len(d["table"]) == sum(len(s["points"]) for s in d["spec"]["series"]) == 8
    assert d["table"][0] == {
        "system": "a",
        "lane": "",
        "x": "false · 2 ranks · 2 nodes × 1",
        "median": 4000.0,
        "min": 4000.0,
        "max": 4000.0,
        "repeats": 3,
        "caveats": [],
        "ranks": 2,
        "nodes": 2,
        "rpn": 1.0,
        "agents_per_node": None,
        "pin": d["spec"]["series"][0]["points"][0]["pin"],
        "note": "",
        "open_from_ns": None,
    }
    pair = parts(corpus("checkpoint.torch_save"), "checkpoint.torch_save")[0]["lead"]
    assert [(r["system"], r["x"], r["ranks"]) for r in pair["table"]] == [
        ("a", "2r·2n · rank0", None),
        ("a", "2r·2n · all_ranks", None),
        ("b", "2r·2n · rank0", None),
        ("b", "2r·2n · all_ranks", None),
    ]


def _conda_strip_record(ranks: int) -> RunRecord:
    """Return a Conda install whose rank i takes i + 1 ns."""
    phase = make_phase([(0, i + 1, 0, 1) for i in range(ranks)], name="install")
    return make_record(
        phase, scenario="workflow.conda", params={"spec": "spec.txt", "events": 1}
    ).model_copy(update={"workload": load_scenario("workflow.conda").workload})


def test_strip_draws_every_observation_at_the_cap(tmp_path: Path) -> None:
    """A strip at the cap shows all 1024 observations and has no footnote."""
    out = graphs_report(tmp_path, a=[_conda_strip_record(1024)])
    spec = lead(out, "workflow.conda")
    (row,) = spec["rows"]
    values = [m["value"] for m in row["marks"]]
    assert len(values) == 1024
    assert values == list(range(1, 1025))
    assert row["note"] == (
        "median 512 ns · 1024 rank observations: 1024 ranks × 1 repeat"
    )
    assert spec["footnotes"] == []


def test_strip_caps_rank_observations(tmp_path: Path) -> None:
    """Of 1100 observations the strip shows 1024 and reports 76 left out."""
    out = graphs_report(tmp_path, a=[_conda_strip_record(1100)])
    spec = lead(out, "workflow.conda")
    (row,) = spec["rows"]
    values = [m["value"] for m in row["marks"]]
    assert len(values) == 1024
    assert values[:40] == list(range(1, 41))
    assert values[-40:] == [*range(1060, 1067), *range(1068, 1101)]
    assert (values[255], values[512], values[767]) == (273, 551, 826)
    assert row["note"] == (
        "median 550 ns · 1100 rank observations: 1100 ranks × 1 repeat"
        " · 1024 shown, 76 left out"
    )
    assert spec["footnotes"] == [
        (
            "A row of more than 1024 rank observations shows its 32 lowest, its 32 "
            "highest, and 960 evenly spaced between; csv/ranks.csv holds every rank "
            "of every repeat."
        )
    ]


@pytest.mark.parametrize(("ranks", "left_out"), [(1024, 0), (1100, 76)])
def test_strip_csv_keeps_all_rank_observations(
    tmp_path: Path, ranks: int, left_out: int
) -> None:
    """The CSV holds every duration in ns from 1 through 1100, including the 76 the
    strip leaves out, and every duration from 1 through 1024 at the cap."""
    record = _conda_strip_record(ranks)
    out = report(tmp_path, a=[record])
    with (out / "csv/ranks.csv").open(newline="") as stream:
        values = sorted(
            int(row["duration_ns"])
            for row in csv.DictReader(stream)
            if row["run_id"] == record.run_id and row["phase"] == "install"
        )
    assert values == list(range(1, ranks + 1))
    (row,) = lead(out, "workflow.conda")["rows"]
    shown = {m["value"] for m in row["marks"]}
    assert shown <= set(values)
    assert len(set(values) - shown) == left_out


def test_rule_28_sqlite_headline_reads_the_recorded_txn_phase(corpus: Corpus) -> None:
    """swarm.sqlite records its commits as phase `txn`, so the scoreboard row's
    cells, which the rail and Board read, and the share chart's private row name
    the same measured cell."""
    page = (corpus("swarm.sqlite") / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page)
    assert found is not None
    v = json.loads(found.group(1))
    (row,) = [
        r for r in v["overview"]["boards"]["2r·2n"] if r["benchmark"] == "swarm.sqlite"
    ]
    assert [(c["system"], c["value"]) for c in row["cells"]] == [
        ("a", "1.00 ms"),
        ("b", "2.00 ms"),
    ]
    heads = {c["system"]: c["pin"] for c in row["cells"]}
    assert [p.split(":")[1] for p in heads.values()] == ["txn", "txn"]
    wal = {
        m["system"]: m["pin"]
        for r in support(corpus("swarm.sqlite"), "swarm.sqlite", "group")["rows"]
        if r["label"] == "private"
        for m in r["marks"]
    }
    assert wal == heads


def test_rule_29_the_unpaced_list_part_draws_its_ladder(corpus: Corpus) -> None:
    """The unpaced list part draws the catalog's latency ladder, per op."""
    (unpaced,) = [
        p for p in parts(corpus("metadata.list"), "metadata.list") if p["id"] == "list"
    ]
    scan = unpaced["lead"]["spec"]
    assert scan["type"] == "ladder"
    assert "List latency" in scan["title"]
    assert " · per op · " in scan["title"]


@pytest.mark.parametrize("family", FAMILIES)
def test_rule_29_every_catalog_support_chart_is_drawn_or_footnoted(
    corpus: Corpus, family: str
) -> None:
    """Every part's support row and footnotes together name every chart its
    entry asks for. One footnote can name several omitted charts. A
    recorded-scale title such as `Lock wait and hold` counts as one chart."""
    page = (corpus(family) / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page)
    assert found is not None
    titles = {d.title.split(" · ")[0] for d in RECORDED_SCALES.values()}
    for b in json.loads(found.group(1))["benchmarks"]:
        entry = CATALOG[b["name"]]
        for p in b["parts"]:
            first, want = entry.parts.get(
                catalog_key(p["id"]), (entry.lead, entry.support)
            )
            if first.form == "agents" and not p["capacity"]:
                # Without a capacity sweep the part takes the entry's own charts.
                first, want = entry.lead, entry.support
            drawn = entry.fallback if p["fallback_used"] else first
            node_only = any(
                d["spec"]["type"] == "stragglers"
                and all(
                    r["view"]["ranks_omitted"] is not None for r in d["spec"]["rows"]
                )
                for d in p["support"]
            )
            asked = [
                r
                for r in want
                if r.form != "mounts"
                and r != drawn
                and (r.metric != "rank_spread" or not node_only)
            ]
            footnoted = 0
            for note in p["footnotes"]:
                names, omitted, _ = note.partition(" omitted")
                for title in titles:
                    names = names.replace(title, "chart")
                footnoted += (
                    len(re.split(r", (?:and )?| and ", names)) if omitted else 1
                )
            shown = len(p["support"]) + footnoted
            assert shown >= len(asked), (b["name"], p["id"], p["footnotes"])


@pytest.mark.parametrize(
    ("benchmark", "params"),
    [
        ("swarm.board", {"poll_interval_ms": 0, "timeout_s": 10}),
        ("coord.visibility", {"timeout_s": 10}),
    ],
)
def test_rule_18_a_zero_poll_interval_is_a_note_not_a_log_axis_line(
    tmp_path: Path, benchmark: str, params: dict[str, Any]
) -> None:
    """A board polled with no pause, and coord.visibility, whose tries run back
    to back, draw only the timeout on the log axis and say why there is no poll
    line."""
    records = repeats(3, benchmark, "visibility", 2, 2, 200, params=params)
    spec = parts(graphs_report(tmp_path, a=records), benchmark)[0]["lead"]["spec"]
    assert [r["label"] for r in spec["refs"]] == ["timeout 10 s"]
    assert spec["footnotes"][0] == "poll interval 0 (continuous polling)"


def test_fio_mixed_section_headline_is_its_read_row(tmp_path: Path) -> None:
    """The scoreboard reads a mixed section by its read row, 6.55 GB/s, the
    value its card draws, never the blended read plus write total of 8.19 GB/s;
    the write row is a variant."""
    record = RunRecord.model_validate_json(FIO_MIXED.read_text())
    out = graphs_report(tmp_path, a=[record])
    page = (out / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page)
    assert found is not None
    (row,) = [
        r
        for r in json.loads(found.group(1))["overview"]["boards"]["1r·1n"]
        if r["benchmark"] == "fio.job"
    ]
    assert (row["variant_words"], row["cells"][0]["value"]) == (
        ["read-and-write-80 read"],
        "6.55 GB/s",
    )
    assert [v["variant_words"] for v in row["variants"]] == [
        ["read-and-write-80 write"]
    ]


def test_git_status_part_pairs_its_index_states(tmp_path: Path) -> None:
    """A status part leads with latency and draws its p50 by index, fresh then stale."""
    git = "workflow.git_clone"
    records = []
    for index in ("fresh", "stale"):
        params = {"mode": "status", "index": index}
        records += repeats(3, git, "status", 1, 1, 5, params=params)
    (status,) = parts(graphs_report(tmp_path, a=records), git)
    spec = status["lead"]["spec"]
    assert (spec["type"], spec["x"]["metric"]) == ("ladder", "latency")
    pairs = [d["spec"] for d in status["support"] if d["spec"]["type"] == "pair"]
    assert [[r["stat"] for r in p["rows"][0]["marks"]] for p in pairs] == [
        ["fresh", "stale"]
    ]


def test_git_clone_headline_reads_a_clone_before_a_status(tmp_path: Path) -> None:
    """The scoreboard reads `workflow.git_clone` by its clone cell, 200 ms, even
    where a status cell sorts first, so the status p50 of 2 ms is a variant."""
    git = "workflow.git_clone"
    clone = {"mode": "clone", "cache": "cold"}
    status = {"mode": "status", "cache": "as-is"}
    records = repeats(3, git, "clone", 1, 1, 5, params=clone)
    records += repeats(
        3, git, "status", 1, 1, 5, params=status, duration_ns=SECOND // 100
    )
    out = graphs_report(tmp_path, a=records)
    page = (out / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page)
    assert found is not None
    (row,) = [
        r
        for r in json.loads(found.group(1))["overview"]["boards"]["1r·1n"]
        if r["benchmark"] == git
    ]
    assert (row["variant_words"], row["cells"][0]["value"]) == (
        ["clone", "cache cold", "mode clone"],
        "200 ms",
    )
    assert [v["variant_words"] for v in row["variants"]] == [
        ["status", "cache as-is", "mode status"]
    ]


@pytest.mark.parametrize(
    ("n", "population"),
    [
        (5, "10 rank observations: 2 ranks × 5 repeats"),
        (1, "2 rank observations: 2 ranks × 1 repeat"),
    ],
)
def test_strip_note_counts_rank_observations(
    tmp_path: Path, n: int, population: str
) -> None:
    """A strip row draws one mark per rank of every repeat and counts them as
    rank observations, never as ranks: 2 ranks over 5 repeats are 10 marks."""
    records = repeats(
        n,
        "workflow.conda",
        "install",
        2,
        2,
        1,
        duration_ns=10 * SECOND,
        params={"spec": "spec.txt", "events": 1},
    )
    (row,) = lead(graphs_report(tmp_path, a=records), "workflow.conda")["rows"]
    assert len(row["marks"]) == 2 * n
    assert row["note"] == f"median 10.0 s · {population}"


def test_strip_rows_follow_the_page_system_order(tmp_path: Path) -> None:
    """Systems `tmpfs` then `btrfs`, in `--run` order, keep that order in the
    strip's rows, as in the legend, not by name."""
    records = {
        name: repeats(
            3,
            "workflow.conda",
            "install",
            2,
            2,
            1,
            duration_ns=10 * SECOND,
            params={"spec": "spec.txt", "events": 1},
        )
        for name in ("tmpfs", "btrfs")
    }
    rows = lead(graphs_report(tmp_path, **records), "workflow.conda")["rows"]
    assert [(r["label"], r["place"]) for r in rows] == [
        ("tmpfs", "2r·2n"),
        ("btrfs", "2r·2n"),
    ]


def shares(
    scenario: str, phase: str, ops: list[int], hour: int, **params: str
) -> RunRecord:
    """A `scenario` record of one rank per node, rank i making `ops[i]` ops in
    30 s, with the `workload` this build declares."""
    measured = make_phase(
        [(i, 30 * SECOND, 0, n) for i, n in enumerate(ops)],
        name=phase,
        started_at=T0 + timedelta(hours=hour),
    )
    record = make_record(
        measured,
        scenario=scenario,
        params=params,
        run_id=f"s{hour}",
        started_at=T0 + timedelta(hours=hour),
    )
    return record.model_copy(update={"workload": load_scenario(scenario).workload})


@pytest.mark.parametrize(
    ("scenario", "phase"), [("coord.lock", "lock"), ("swarm.state", "update")]
)
def test_shared_lock_cards_show_uneven_rank_work(
    tmp_path: Path, scenario: str, phase: str
) -> None:
    """The lock and state stragglers tables name the rank that made one op
    and the rank that made 5,290."""
    out = graphs_report(tmp_path, a=[shares(scenario, phase, [5290, 1], 0)])
    (row,) = support(out, scenario, "stragglers")["rows"]
    assert [(r[0], r[1], r[4]) for r in row["view"]["slowest_ranks"]] == [
        (1, "h1", 1),
        (0, "h0", 5290),
    ]


@needs_node
def test_a_path_chip_reads_its_last_name_and_keeps_it_whole_in_its_tooltip(
    tmp_path: Path,
) -> None:
    """A workflow.conda `spec` of `/storage/u/prism/conda-spec.txt` reads
    `spec conda-spec.txt` in the Dossier's chip row, and the chip's tooltip holds
    the whole path; a value that is not a path reads as it is."""
    records = repeats(
        3,
        "workflow.conda",
        "install",
        2,
        2,
        1,
        params={"spec": "/storage/u/prism/conda-spec.txt", "events": 1},
    )
    out = graphs_report(tmp_path, a=records)
    page = (out / "explorer" / "graphs.html").read_text()
    found = walk(dom(page, "?view=bench&b=workflow.conda", "families"))
    chips = [
        (text(n), n["attrs"].get("title"))
        for n in found
        if n["attrs"].get("class") == "chip"
    ]
    assert ("spec conda-spec.txt", "spec /storage/u/prism/conda-spec.txt") in chips
    assert ("events 1", None) in chips


@needs_node
def test_a_root_level_path_chip_reads_its_name(tmp_path: Path) -> None:
    """`spec /environment.yml`, one component under the root, reads `spec
    environment.yml` with the whole path as the chip's tooltip."""
    records = repeats(
        3, "workflow.conda", "install", 2, 2, 1, params={"spec": "/environment.yml"}
    )
    page = (graphs_report(tmp_path, a=records) / "explorer" / "graphs.html").read_text()
    found = walk(dom(page, "?view=bench&b=workflow.conda", "families"))
    chips = [
        (text(n), n["attrs"].get("title"))
        for n in found
        if n["attrs"].get("class") == "chip"
    ]
    assert ("spec environment.yml", "spec /environment.yml") in chips


@needs_node
def test_a_path_chip_that_repeats_its_param_word_keeps_its_parent(
    tmp_path: Path,
) -> None:
    """`source_pkgs /scratch/u/.conda/pkgs` reads `source pkgs .conda/pkgs`, not
    `source pkgs pkgs`, with the whole path as the chip's tooltip."""
    records = repeats(
        3,
        "workflow.conda",
        "install",
        2,
        2,
        1,
        params={"spec": "/s.txt", "source_pkgs": "/scratch/u/.conda/pkgs"},
    )
    page = (graphs_report(tmp_path, a=records) / "explorer" / "graphs.html").read_text()
    found = walk(dom(page, "?view=bench&b=workflow.conda", "families"))
    chips = [
        (text(n), n["attrs"].get("title"))
        for n in found
        if n["attrs"].get("class") == "chip"
    ]
    assert ("source pkgs .conda/pkgs", "source_pkgs /scratch/u/.conda/pkgs") in chips


@needs_node
def test_a_strip_and_its_table_name_their_populations(tmp_path: Path) -> None:
    """workflow.conda's strip draws each rank of every repeat, and the numbers
    table under it says its values are medians over repeats, so seconds-long
    rank marks beside a millisecond table value read as two populations. The
    answer tile and the value column name the headline's statistic, the max,
    which the strip's median note is not, so no max column repeats the
    value."""
    records = repeats(
        3,
        "workflow.conda",
        "install",
        2,
        2,
        1,
        params={"spec": "/storage/u/prism/conda-spec.txt", "events": 1},
    )
    page = (graphs_report(tmp_path, a=records) / "explorer" / "graphs.html").read_text()
    found = list(walk(dom(page, "?view=bench&b=workflow.conda", "families")))
    heads = [text(n) for n in found if n["tag"] == "h4"]
    assert heads[0] == "Install per-rank time"
    table = next(n for n in found if n["attrs"].get("class") == "nums")
    assert [text(th) for th in table["children"][0]["children"]] == [
        "system",
        "scale",
        "value (max)",
        "min–max",
        "p50",
        "p99",
        "repeats",
        "wall",
        "caveats",
    ]
    notes = [text(n) for n in found if n["attrs"].get("class") == "note"]
    assert (
        "Each row is one cell: its value, p50, and p99 are medians over "
        "repeats; the strip above draws each rank of every repeat."
    ) in notes
    (tile,) = [n for n in found if n["attrs"].get("class") == "answer"]
    assert text(tile).strip().startswith("amax 1 s1–1 s · 3 repeats")


@needs_node
def test_data_numbers_give_the_phase_wall(tmp_path: Path) -> None:
    """A data.write numbers row gives the median phase wall, as a checkpoint or
    workflow row does, so a rate from a 500 ms phase reads beside its length."""
    records = repeats(
        3,
        "data.write",
        "write-1048576",
        2,
        2,
        10,
        duration_ns=SECOND // 2,
        nbytes=10 * MIB,
        params={"file_size": [MIB]},
    )
    page = (graphs_report(tmp_path, a=records) / "explorer" / "graphs.html").read_text()
    found = list(walk(dom(page, "?view=bench&b=data.write", "families")))
    table = next(n for n in found if n["attrs"].get("class") == "nums")
    head, row = ([text(c) for c in tr["children"]] for tr in table["children"][:2])
    assert head[-3:] == ["repeats", "wall", "caveats"]
    assert row[head.index("wall")] == "500 ms"


def test_board_numbers_hold_the_rungs_the_ladder_draws(tmp_path: Path) -> None:
    """A 44-op swarm.board ladder draws p50 1 ms, p90 3 ms, and max 9 ms and
    leaves p99 under its 100-op floor. Its numbers row, the same cell by pin,
    holds those three values and no p99."""
    (p,) = parts(graphs_report(tmp_path, a=board(44)), "swarm.board")
    (row,) = p["lead"]["spec"]["rows"]
    (pin,) = {m["pin"] for m in row["marks"]}
    assert [(m["stat"], m["value"]) for m in row["marks"]] == [
        ("p50", 1e6),
        ("p90", 3e6),
        ("max", 9e6),
    ]
    assert row["note"] == "p99 n/a · 44 ops"
    (n,) = p["numbers"]
    assert (n["pin"], n["p50"], n["p90"], n["p99"], n["peak"], n["ops"]) == (
        pin,
        1e6,
        3e6,
        None,
        9e6,
        44,
    )


def test_write_steady_dumbbell_reads_mean_then_steady(tmp_path: Path) -> None:
    """A 64 MiB direct write whose cache filled: 2 ranks at 640 MiB/s, a mean of
    1,280 MiB/s, open, and a steady 640 MiB/s, filled, a -50% change."""
    records = []
    for _ in range(3):
        r = rec(
            "data.write",
            "write-67108864",
            2,
            2,
            10,
            nbytes=10 * 64 * MIB,
            params={"file_size": [64 * MIB], "io_mode": "direct"},
        )
        phase = r.phases[0].model_copy(update={"throughput_steady_bps": 640 * MIB})
        records.append(r.model_copy(update={"phases": [phase]}))
    spec = support(graphs_report(tmp_path, a=records), "data.write", "pair")
    (row,) = spec["rows"]
    assert [(m["stat"], m["open"], m["value"]) for m in row["marks"]] == [
        ("mean", True, 1280 * MIB),
        ("steady", False, 640 * MIB),
    ]
    assert row["note"] == "-50%"


def namespace_ops(scale: int) -> list[RunRecord]:
    """create, delete, mkdir, mkdir_tree, and rename at 2r·2n and 4r·2n, and
    workflow.untar, with the headline's held params."""
    held = {"fsync_dir": False, "layout": "shared"}
    return [
        r
        for op in ("create", "delete", "mkdir", "mkdir_tree", "rename")
        for ranks in (2, 4)
        for r in repeats(3, f"metadata.{op}", op, ranks, 2, 500 * scale, params=held)
    ] + [
        r
        for ranks in (2, 4)
        for r in repeats(3, "workflow.untar", "untar", ranks, 2, 5)
    ]


@pytest.mark.parametrize(
    "benchmark",
    [
        "metadata.delete",
        "metadata.mkdir",
        "metadata.mkdir_tree",
        "metadata.rename",
        "workflow.untar",
    ],
)
def test_cross_op_ratios_and_untar_files_per_s_are_not_requested(
    tmp_path: Path, benchmark: str
) -> None:
    """Delete/create, mkdir/create, mkdir_tree/mkdir, rename/create, and untar's
    derived files/s are neither drawn nor named in a footnote, even when every
    operand is in the records."""
    (p,) = parts(
        graphs_report(tmp_path, a=namespace_ops(2), b=namespace_ops(1)), benchmark
    )
    metrics = [d["spec"].get("x", {}).get("metric") for d in p["support"]]
    assert "ratio" not in metrics
    assert [f for f in p["footnotes"] if "ratio" in f or "files/s" in f] == []
    assert all(r.caption != "derived" for r in CATALOG[benchmark].support)


def paced_schedule() -> list[RunRecord]:
    """Three 10 s paced list repeats at 2r·2n asked for 100 scans/s: 1,000 scans
    due, 900 done, so achieved `done * 1e9 / wall_ns` is 90 scans/s."""
    scans = ScanRecord(
        scan_rate=100,
        due=1000,
        done=900,
        entries=9000,
        scans_per_s=900 * 1e9 / (10 * SECOND),
        response=ScanLatency(p50_ns=1_000_000, p90_ns=2_000_000, p99_ns=None),
        per_entry=ScanLatency(p50_ns=1000, p90_ns=2000, p99_ns=None),
        md_ops_per_s=None,
    )
    return repeats(
        3,
        "metadata.list",
        "list",
        2,
        2,
        450,
        duration_ns=10 * SECOND,
        params={"scan_rate": 100},
        scans=scans,
    )


def test_paced_support_reads_achieved_rate_and_scan_counts(tmp_path: Path) -> None:
    """The bullet plots the recorded 90 scans/s beside the asked 100, with the
    rate-missed line at 95 and the row saying every repeat missed; the counts
    chart reads 1,000 due, 900 done, and 100 not started, apart from the
    response and scan time ladders."""
    p = part(
        graphs_report(tmp_path, a=paced_schedule()), "metadata.list", "list · paced"
    )
    bullet, counts, scan = [d["spec"] for d in p["support"]]
    assert [
        (r["label"], [m["value"] for m in r["marks"]], r["note"])
        for r in bullet["rows"]
    ] == [("a", [90.0], "rate missed in 3 of 3")]
    assert [(f["label"], f["value"]) for f in bullet["refs"]] == [
        ("asked 100", 100.0),
        ("rate missed below", 95.0),
    ]
    assert (bullet["x"]["unit"], counts["x"]["unit"]) == ("scans/s", "scans")
    assert [
        (r["label"], [(m["system"], m["value"]) for m in r["marks"]])
        for r in counts["rows"]
    ] == [
        ("due", [("a", 1000.0)]),
        ("done", [("a", 900.0)]),
        ("not started", [("a", 100.0)]),
    ]
    assert (p["lead"]["spec"]["x"]["metric"], scan["x"]["metric"]) == (
        "scans.response",
        "latency",
    )


def write_cells(steady: float | None, seconds: int) -> list[RunRecord]:
    """Three 64 MiB direct write repeats at 2r·2n of 2 ranks each writing 1 GB
    in `seconds`, whose steady rate is `steady`."""
    out = []
    for _ in range(3):
        r = rec(
            "data.write",
            "write-67108864",
            2,
            2,
            10,
            duration_ns=seconds * SECOND,
            nbytes=seconds * 10**9,
            params={"file_size": [64 * MIB], "io_mode": "direct"},
        )
        phase = r.phases[0].model_copy(update={"throughput_steady_bps": steady})
        out.append(r.model_copy(update={"phases": [phase]}))
    return out


def test_write_support_pairs_mean_and_steady_or_says_n_a(tmp_path: Path) -> None:
    """a's mean is 2 GB/s and its steady rate 1 GB/s, both on a's one pin. b and
    c have no steady rate: b's 1 s phases prove why, c's 3 s phases do not. d's
    steady 1.995 GB/s is 0.25% under its mean, which reads `0%`, never `-0%`.
    The title names no byte-rate unit, since the axis ticks carry it."""
    out = graphs_report(
        tmp_path,
        a=write_cells(1e9, 1),
        b=write_cells(None, 1),
        c=write_cells(None, 3),
        d=write_cells(1.995e9, 1),
    )
    spec = support(out, "data.write", "pair")
    assert spec["x"]["unit"] == "B/s"
    assert (
        spec["title"] == "Write throughput · by steady: mean vs steady · linear from 0"
    )
    got = [
        (
            r["label"],
            [(m["stat"], m["open"], m["value"]) for m in r["marks"]],
            r["note"],
        )
        for r in spec["rows"]
    ]
    assert got == [
        ("a", [("mean", True, 2e9), ("steady", False, 1e9)], "-50%"),
        ("b", [("mean", True, 2e9)], "steady n/a · the phase is under 2 s"),
        ("c", [("mean", True, 2e9)], "steady n/a"),
        ("d", [("mean", True, 2e9), ("steady", False, 1.995e9)], "0%"),
    ]
    (a_pins,) = [{m["pin"] for m in r["marks"]} for r in spec["rows"][:1]]
    assert len(a_pins) == 1


def test_a_steady_rate_from_one_repeat_marks_one_repeat(tmp_path: Path) -> None:
    """Of five 64 KiB buffered write repeats, only the one whose phase ran past
    2 s has a steady rate, 30,400,000 B/s. Its steady mark counts that one
    repeat, so it is hollow, and the note says so beside the -5% change from
    the 32 MB/s mean."""
    out = []
    for i in range(5):
        r = rec(
            "data.write",
            "write-65536",
            2,
            2,
            10,
            duration_ns=2 * SECOND,
            nbytes=32_000_000,
            params={"file_size": [65536], "io_mode": "buffered"},
        )
        steady = 30_400_000.0 if i == 2 else None
        phase = r.phases[0].model_copy(update={"throughput_steady_bps": steady})
        out.append(r.model_copy(update={"phases": [phase]}))
    spec = support(graphs_report(tmp_path, a=out), "data.write", "pair")
    got = [
        (
            [(m["stat"], m["value"], m["repeats"], m["hollow"]) for m in r["marks"]],
            r["note"],
        )
        for r in spec["rows"]
    ]
    assert got == [
        (
            [("mean", 32_000_000.0, 5, False), ("steady", 30_400_000.0, 1, True)],
            "-5% · from 1 of 5 repeats",
        )
    ]


def sleep_control() -> list[RunRecord]:
    """selftest.sleep at 1r·1n asking 1 ms sleeps that measure 1.2 ms at p50; the
    third repeat has degraded timing and a 50 µs skew bound."""
    out = []
    for i, r in enumerate(
        repeats(3, "selftest.sleep", "sleep", 1, 1, 100, params={"sleep_ns": 10**6})
    ):
        phase = r.phases[0]
        latency = phase.latency.model_copy(update={"p50_ns": 1_200_000})
        update: dict[str, Any] = {"latency": latency}
        if i == 2:
            update |= {"timing_quality": "degraded", "skew_bound_ns": 50_000}
        out.append(r.model_copy(update={"phases": [phase.model_copy(update=update)]}))
    return out


def test_controls_table_shows_asked_sleep_beside_measured_p50(tmp_path: Path) -> None:
    """The selftest.sleep lead is its controls table: 1 ms asked beside 1.2 ms
    measured, 2 of 3 repeats with good timing, a 50 µs skew bound, and no rank,
    fill, or expected fault outcome."""
    (p,) = parts(graphs_report(tmp_path, a=sleep_control()), "selftest.sleep")
    spec = p["lead"]["spec"]
    assert (spec["type"], p["fallback_used"], p["lead"]["table"]) == (
        "controls",
        False,
        [],
    )
    ((row,),) = [spec["rows"]]
    assert row.pop("pin") == p["numbers"][0]["pin"]
    assert row == {
        "system": "a",
        "slot": 1,
        "shape": row["shape"],
        "place": "1r·1n",
        "params": {},
        "sleep_ns": 1_000_000,
        "p50_ns": 1_200_000.0,
        "p50_min_ns": 1_200_000.0,
        "p50_max_ns": 1_200_000.0,
        "repeats": 3,
        "good_timing": 2,
        "skew_bound_ns": 50_000,
    }
    assert p["footnotes"] == []


def test_controls_rows_name_the_params_that_split_them(tmp_path: Path) -> None:
    """Two control cells at one placement, one with a straggler sleeping 1 ms
    more on rank 0, are two rows that each name their straggler params."""
    straggler = {"straggler_rank": 0, "straggler_sleep_ns": 10**6}
    records = [
        *repeats(3, "selftest.sleep", "sleep", 1, 1, 100),
        *repeats(3, "selftest.sleep", "sleep", 1, 1, 100, params=straggler),
    ]
    (p,) = parts(graphs_report(tmp_path, a=records), "selftest.sleep")
    assert [(r["place"], r["params"]) for r in p["lead"]["spec"]["rows"]] == [
        ("1r·1n", {"straggler_rank": "not set", "straggler_sleep_ns": "not set"}),
        ("1r·1n", {"straggler_rank": "0", "straggler_sleep_ns": "1000000"}),
    ]


@needs_node
def test_dossiers_draw_controls_paced_and_steady_support(tmp_path: Path) -> None:
    """The drawn Dossiers show the controls table's literal cells, the paced
    row's asked rate and missed repeats, and the write row's steady n/a."""
    out = graphs_report(
        tmp_path,
        a=[*sleep_control(), *write_cells(1e9, 1), *paced_schedule()],
        b=write_cells(None, 1),
    )
    page = (out / "explorer" / "graphs.html").read_text()

    def nodes(b: str) -> list[dict[str, Any]]:
        return list(walk(dom(page, f"?view=bench&b={b}", "families")))

    (table,) = [
        n
        for n in nodes("selftest.sleep")
        if n["tag"] == "table" and "controls" in n["attrs"].get("class", "")
    ]
    assert [
        [text(td).strip() for td in tr["children"]] for tr in table["children"]
    ] == [
        [
            "system",
            "placement",
            "asked sleep",
            "measured p50",
            "min to max",
            "good timing",
            "skew bound",
        ],
        ["a", "1r·1n", "1 ms", "1.2 ms", "1.2–1.2 ms", "2 of 3 repeats", "≤ 50 µs"],
    ]
    assert "90 scans/srate missed in 3 of 3" in [
        text(n) for n in nodes("metadata.list") if n["tag"] == "text"
    ]
    assert "steady n/a the phase is under 2 s" in [
        lines_of(n) for n in nodes("data.write") if n["tag"] == "text"
    ]


@needs_node
@pytest.mark.parametrize("view", ["bench", "board"])
def test_controls_claim_no_lead_and_no_ratio(tmp_path: Path, view: str) -> None:
    """Two systems' clean sleep controls, 1.2 ms and 2.4 ms at p50, get a
    coverage claim, never a lead or a `faster` ratio, on the Dossier and the
    Board."""

    def clean(p50: int) -> list[RunRecord]:
        out = []
        for r in repeats(3, "selftest.sleep", "sleep", 1, 1, 100):
            phase = r.phases[0]
            latency = phase.latency.model_copy(update={"p50_ns": p50})
            done = phase.model_copy(update={"latency": latency})
            out.append(r.model_copy(update={"phases": [done]}))
        return out

    out = graphs_report(tmp_path, a=clean(1_200_000), b=clean(2_400_000))
    page = (out / "explorer" / "graphs.html").read_text()
    search = f"?view={view}&b=selftest.sleep&pick=selftest.sleep&place=1r·1n"
    nodes = list(walk(dom(page, search, "families")))
    claims = [text(n) for n in nodes if n["attrs"].get("class") == "claim"]
    assert claims == ["2 of 2 systems have this cell at 1r·1n"]
    assert [n for n in nodes if "ratio" in n["attrs"].get("class", "")] == []


@needs_node
def test_controls_table_shows_the_picked_placement(tmp_path: Path) -> None:
    """Controls at 1r·1n and 2r·1n draw only the picked placement's row."""
    asked = {"sleep_ns": 10**6}
    records = [
        *sleep_control(),
        *repeats(3, "selftest.sleep", "sleep", 2, 1, 100, params=asked),
    ]
    page = (graphs_report(tmp_path, a=records) / "explorer" / "graphs.html").read_text()

    def table(place: str) -> list[list[str]]:
        nodes = list(
            walk(dom(page, f"?view=bench&b=selftest.sleep&place={place}", "families"))
        )
        (t,) = [n for n in nodes if "controls" in n["attrs"].get("class", "").split()]
        return [[text(td).strip() for td in tr["children"]][:3] for tr in t["children"]]

    assert table("1r·1n") == [
        ["system", "placement", "asked sleep"],
        ["a", "1r·1n", "1 ms"],
    ]
    assert table("2r·1n") == [
        ["system", "placement", "asked sleep"],
        ["a", "2r·1n", "1 ms"],
    ]


@needs_node
def test_paced_rate_sweep_keeps_each_rates_asked_lines(tmp_path: Path) -> None:
    """A sweep of 100 and 200 scans/s draws each rate's asked and rate-missed
    lines, tagged with the scan_rate whose rows they belong to, and the Dossier
    at the default 100 scans/s draws only that rate's lines."""
    fast = [
        r.model_copy(
            update={
                "params": {**r.params, "scan_rate": 200},
                "phases": [
                    r.phases[0].model_copy(
                        update={
                            "scans": r.phases[0].scans.model_copy(
                                update={"scan_rate": 200}
                            )
                            if r.phases[0].scans
                            else None
                        }
                    )
                ],
            }
        )
        for r in paced_schedule()
    ]
    out = graphs_report(tmp_path, a=[*paced_schedule(), *fast])
    bullet = part(out, "metadata.list", "list · paced")["support"][0]["spec"]
    assert [(f["label"], f["value"], f["held"]) for f in bullet["refs"]] == [
        ("asked 100", 100.0, {"scan_rate": "100"}),
        ("rate missed below", 95.0, {"scan_rate": "100"}),
        ("asked 200", 200.0, {"scan_rate": "200"}),
        ("rate missed below", 190.0, {"scan_rate": "200"}),
    ]
    page = (out / "explorer" / "graphs.html").read_text()
    nodes = walk(dom(page, "?view=bench&b=metadata.list", "families"))
    lines = [
        text(n) for n in nodes if n["tag"] == "text" and text(n).startswith("asked")
    ]
    assert lines == ["asked 100"]


def test_controls_read_each_pass_apart(tmp_path: Path) -> None:
    """A sleep victim's quiet and contended passes are two control rows, each
    with its own timing and skew: the contended pass's 20 ms skew bound and
    degraded timing never reach the quiet row."""
    records = []
    for r in repeats(3, "selftest.sleep", "sleep", 1, 1, 100):
        base = r.phases[0].model_copy(update={"role": "victim"})
        quiet = base.model_copy(update={"pass_": "quiet_pre"})
        loud = base.model_copy(
            update={
                "pass_": "contended",
                "skew_bound_ns": 20_000_000,
                "timing_quality": "degraded",
            }
        )
        records.append(r.model_copy(update={"phases": [quiet, loud]}))
    found = parts(graphs_report(tmp_path, a=records), "selftest.sleep")
    rows = [r for p in found for r in p["lead"]["spec"]["rows"]]
    assert sorted(
        (r["pin"].split(":")[-1], r["good_timing"], r["repeats"], r["skew_bound_ns"])
        for r in rows
    ) == [("contended", 0, 3, 20_000_000), ("quiet_pre", 3, 3, 0)]


def test_every_headline_benchmark_has_a_rail_family() -> None:
    unplaced = [
        name
        for name in HEADLINE
        if not any(name.startswith(prefixes) for _, prefixes in RAIL_FAMILIES)
    ]
    assert unplaced == []


def test_coord_lock_card_names_its_op_a_locked_increment() -> None:
    """The coord.lock card asks about its op as its `op_unit` names it, a locked
    increment, since an attempt that a storage error ended is no op. The card's
    op line comes from its records, so no caption restates it."""
    entry = CATALOG["coord.lock"]
    assert entry.question == (
        "Do locks exclude, and what does one locked increment cost under contention?"
    )
    assert entry.captions == (
        "excl_file times hold its retry sleeps, so compare them with excl_file.",
    )


def test_catalog_prose_states_no_count_that_records_hold() -> None:
    """A card's question, captions, and left-out text show on every report, so
    they hold no op, sample, rank, or file count that one set of records gave,
    such as `2 or 8 ops`, which swarm.checkout records of 2 and 8 ranks contradict
    with 1 and 7 fork ops. Past the percentile names, `rank0`, `1/rate`,
    `1/latency`, `exit 0`, and a linear-from-0 axis, the only numbers left are
    policy: a p99 needs 100 ops."""
    found = []
    for name, e in CATALOG.items():
        reqs = (e.lead, *e.support, e.fallback)
        texts = [e.question, e.left_out, *e.captions]
        texts += [r.caption for r in reqs if r is not None and r.caption]
        for t in texts:
            bare = re.sub(r"\bp\d+(\.\d+)?|rank0|1/\w+|exit 0|from-0", "", t)
            found += [(name, n) for n in re.findall(r"\d+", bare)]
    assert found == []


def test_no_question_names_a_cache_state() -> None:
    """The work chips give the cache state that the records hold."""
    found = [
        (name, state.lower())
        for name, entry in CATALOG.items()
        for state in re.findall(r"\b(cold|warm)\b", entry.question, re.IGNORECASE)
    ]
    assert found == []


_ValueHit = tuple[str, str, str, str]
_VALUE_SEPARATORS = str.maketrans("_-", "  ")
_CLAUSE_END = re.compile(r"[,;:.?!()]")


def _param_values(annotation: Any) -> Iterator[str]:
    """Yield the declared choices from a param's type, including nested choices."""
    origin = get_origin(annotation)
    args = get_args(annotation)
    if annotation is bool:
        yield from ("true", "false")
    elif origin is Literal:
        yield from (
            str(value).lower() if isinstance(value, bool) else str(value)
            for value in args
        )
    elif isinstance(annotation, type) and issubclass(annotation, Enum):
        yield from (str(member.value) for member in annotation)
    else:
        for arg in args[:1] if origin is Annotated else args:
            yield from _param_values(arg)


def _entry_texts(entry: Entry) -> Iterator[tuple[str, str]]:
    """Yield each catalog text under its place in the entry."""
    yield "question", entry.question
    yield "left_out", entry.left_out
    for part, words in entry.part_left_out.items():
        yield f"part_left_out[{part}]", words
    for index, caption in enumerate(entry.captions):
        yield f"captions[{index}]", caption
    yield "lead", entry.lead.caption
    for index, request in enumerate(entry.support):
        yield f"support[{index}]", request.caption
    yield "fallback", entry.fallback.caption
    for part, (lead, support) in entry.parts.items():
        yield f"parts[{part}].lead", lead.caption
        for index, request in enumerate(support):
            yield f"parts[{part}].support[{index}]", request.caption


def _catalog_value_hits() -> set[_ValueHit]:
    """Find mentions of param values, each with its original clause."""
    hits: set[_ValueHit] = set()
    for benchmark, entry in CATALOG.items():
        texts = [
            (place, prose, prose.translate(_VALUE_SEPARATORS))
            for place, prose in _entry_texts(entry)
            if prose
        ]
        for param, field in load_scenario(benchmark).Params.model_fields.items():
            for value in _param_values(field.annotation):
                if not any(char.isalpha() for char in value):
                    continue
                word = re.escape(value.translate(_VALUE_SEPARATORS))
                end = r"(?!\w)" if len(value) >= 3 else ""
                pattern = re.compile(rf"(?<!\w){word}{end}", re.IGNORECASE)
                for place, prose, normalized in texts:
                    for match in pattern.finditer(normalized):
                        before = _CLAUSE_END.split(prose[: match.start()])[-1]
                        after = _CLAUSE_END.split(prose[match.end() :], maxsplit=1)[0]
                        clause = (
                            before + prose[match.start() : match.end()] + after
                        ).strip()
                        hits.add((benchmark, place, f"{param}={value}", clause))
    return hits


def test_catalog_param_value_census() -> None:
    """Accept only reviewed uses of param values in catalog text."""
    fixture = Path(__file__).resolve().parents[1] / "fixtures/catalog_value_census.json"
    entries = json.loads(fixture.read_text())
    accepted = [
        (row["benchmark"], row["place"], row["value"], row["clause"]) for row in entries
    ]
    invalid = [
        hit
        for hit, row in zip(accepted, entries, strict=True)
        if not row["reason"].strip() or row["reason"].splitlines() != [row["reason"]]
    ]
    assert invalid == [], f"Give each census entry a one-line reason: {invalid}"
    hits = _catalog_value_hits()
    assert accepted == sorted(hits), (
        "Reword any text that states a param value as a fact, or add the hit "
        "to the sorted census fixture with its reason.\n"
        f"New hits: {sorted(hits - set(accepted))}\n"
        f"Stale entries: {sorted(set(accepted) - hits)}"
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_every_row_chart_has_a_row_where_the_overview_shows_a_cell(
    corpus: Corpus, family: str
) -> None:
    """Over every benchmark of the corpus, each row chart that has rows at a
    placement where its part's Overview selection shows a cell has a row there
    at its default held values and the selection's, so its defaults alone never
    leave it reading `no row at ...` beside that tile."""
    assert row_chart_gaps(corpus(family)) == []


def test_stat_headline_reads_an_unpaced_stat_before_a_revisit(
    tmp_path: Path,
) -> None:
    """The scoreboard reads `metadata.stat` by its unpaced `stat` cell even where
    a revisit cell sorts first, as `revisit_s=1.0` sorts before `stat_peer=1`, so
    the revisit phase, whose rate is its schedule, is a variant."""
    stat = "metadata.stat"
    records = repeats(3, stat, "stat", 2, 2, 5, params={"stat_peer": 1})
    records += repeats(3, stat, "stat-1", 2, 2, 5, params={"revisit_s": [1.0]})
    out = graphs_report(tmp_path, a=records)
    page = (out / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page)
    assert found is not None
    (row,) = [
        r
        for r in json.loads(found.group(1))["overview"]["boards"]["2r·2n"]
        if r["benchmark"] == stat
    ]
    assert row["variant_words"] == ["stat", "revisit_s not set"]
    assert [v["variant_words"] for v in row["variants"]] == [
        ["stat-1", "revisit_s 1.0"]
    ]
