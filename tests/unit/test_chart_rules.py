# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The encoding rules of the graphs page, each read from the chart specs that
`prism report --out` embeds in `explorer/graphs.html`: the registry, param roles,
the x allowlist, placement by value, ticks, panels, point-count forms, the
rate_metric boundary, derived metrics, percentile floors, statistic and
population, the log rule, units, and hollow marks."""

import csv
import json
import os
import re
import subprocess
import sys
from datetime import timedelta
from itertools import count
from pathlib import Path
from typing import Any

import pytest
from support import fake_dom
from support.node import needs_node
from support.records import T0, make_phase, make_record

from prism_bench.cli import main
from prism_bench.dashboard.catalog import (
    ALLOWED,
    HEADLINE,
)
from prism_bench.dashboard.chart_rules import (
    ROLES,
    X_PARAMS,
    _footnote_param_word,
    card_parts,
    level_key,
    part_charts,
    parts_of,
    systems_of,
    y_scale,
)
from prism_bench.dashboard.common import targets, tick_label
from prism_bench.record import RunRecord
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.summary import (
    Summary,
    size_label,
)

SECOND = 10**9
MIB = 2**20
_hours = count()


def rec(
    scenario: str,
    phase: str,
    ranks: int,
    nodes: int,
    ops: int,
    *,
    nbytes: int = 0,
    params: dict[str, Any] | None = None,
    skew: int = 0,
    version: int | None = None,
) -> RunRecord:
    """A `scenario` record of `ranks` ranks spread evenly over `nodes` nodes, each
    rank doing `ops` ops and `nbytes` bytes in 1 s, with the `workload` that this
    build's scenario declares, as a run records it."""
    hour = next(_hours)
    per = ranks // nodes
    start = T0 + timedelta(hours=hour)
    phase_record = make_phase(
        [(i // per, SECOND, nbytes, ops) for i in range(ranks)],
        name=phase,
        started_at=start,
        skew_bound_ns=skew,
    )
    record = make_record(
        phase_record,
        scenario=scenario,
        params=params or {},
        run_id=f"r{hour}",
        started_at=start,
    )
    return record.model_copy(
        update={
            "scenario_version": version,
            "workload": load_scenario(scenario).workload,
        }
    )


def create(ranks: int, nodes: int, rate: int, fsync_dir: bool) -> RunRecord:
    """A metadata.create record at `rate` creates/s over the whole job."""
    params = {"fsync_dir": fsync_dir}
    return rec("metadata.create", "create", ranks, nodes, rate // ranks, params=params)


def read(size: int, files: int) -> RunRecord:
    """A 1-rank data.read record of `files` files of `size` bytes in 1 s."""
    return rec(
        "data.read",
        f"read-{size}",
        1,
        1,
        files,
        nbytes=files * size,
        params={"file_size": [size]},
    )


def system_a() -> list[RunRecord]:
    """metadata.create with and without `fsync_dir` at 2r·2n, 8r·2n, and 8r·8n,
    data.read at 64 KiB, 1 MiB, and 64 MiB, and one record of each other rule."""
    return [
        *(
            create(r, n, rate, f)
            for f in (False, True)
            for r, n, rate in ((2, 2, 10_000), (8, 2, 27_000), (8, 8, 40_000))
        ),
        read(64 * 1024, 1000),
        read(MIB, 200),
        read(64 * MIB, 10),
        rec("checkpoint.dcp_save", "save", 2, 2, 5, nbytes=10**9),
        rec("checkpoint.dcp_load_full", "load", 2, 2, 5, nbytes=10**9),
        rec("coord.lock", "lock", 2, 2, 500),
        *(rec("metadata.delete", "delete", 1, 1, 40) for _ in range(2)),
        rec("agent.session", "step", 1, 1, 200, params={"agents_per_rank": 4}),
        rec("agent.session", "step", 2, 2, 200, params={"agents_per_rank": 4}),
        rec("fio.job", "seqread", 1, 1, 100, nbytes=10**8, params={"job": "fast"}),
        rec("fio.job", "seqread", 1, 1, 100, nbytes=10**8, params={"job": "tiny"}),
        *(
            rec("data.write", "write-4096", r, 1, 100, nbytes=100 * 4096, version=1)
            for r in (1, 2)
        ),
        *(
            rec("data.write", "write-4096", r, 1, 100, nbytes=100 * 4096, version=2)
            for r in (1, 2)
        ),
        *(rec("metadata.mkdir", "mkdir", 1, 1, ops) for ops in (1000, 900, 1100)),
        *(
            rec("metadata.mkdir", "mkdir", 2, 1, 1000, skew=2 * SECOND)
            for _ in range(3)
        ),
    ]


def system_b() -> list[RunRecord]:
    """metadata.create without `fsync_dir` at 2r·2n and 8r·2n, data.read at
    4 KiB, and agent.session at 8 ranks of 1 agent on 8 nodes."""
    return [
        create(2, 2, 5_000, False),
        create(8, 2, 12_000, False),
        read(4096, 5000),
        rec("agent.session", "step", 8, 8, 200, params={"agents_per_rank": 1}),
    ]


def report(root: Path, **runs: list[RunRecord]) -> Path:
    argv = ["report"]
    for name, records in runs.items():
        (root / name).mkdir()
        for r in records:
            (root / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={root / name}"]
    assert main([*argv, "--out", str(root / "out"), "--json"]) == 0
    return root / "out"


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return report(tmp_path_factory.mktemp("rules"), a=system_a(), b=system_b())


@pytest.fixture(scope="module")
def solid_creates(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Three create repeats per placement for a, and one Spread point for b."""
    return report(
        tmp_path_factory.mktemp("solid-creates"),
        a=[
            create(r, n, rate, fsync_dir)
            for fsync_dir in (False, True)
            for r, n, rate in ((2, 2, 10_000), (8, 2, 27_000), (8, 8, 40_000))
            for _ in range(3)
        ],
        b=[create(2, 2, 5_000, False)],
    )


def embedded(out: Path) -> Any:
    page = (out / "explorer" / "graphs.html").read_text()
    data = re.search(r'id="graphs-view">(.*?)</script>', page)
    assert data is not None
    return json.loads(data.group(1))


def specs(out: Path, benchmark: str | None = None) -> list[dict[str, Any]]:
    """The spec of every axis chart the graphs page draws as a lead or support
    chart, outside fio.job, whose cards draw the fio match chart."""
    return [
        d["spec"]
        for b in embedded(out)["benchmarks"]
        if benchmark in (None, b["name"]) and b["name"] != "fio.job"
        for p in b["parts"]
        for d in (p["lead"], *p["support"])
        if "facets" in d["spec"]
    ]


def candidates(out: Path, benchmark: str | None = None) -> list[dict[str, Any]]:
    """Every candidate chart `part_charts` builds from the report's summary, the
    rule engine's output that the page picks its lead and support charts from,
    for a rule over every chart or one whose chart the corpus's catalog entries
    do not draw."""
    summary = Summary.model_validate_json((out / "summary.json").read_text())
    names = targets(summary)
    systems = systems_of(
        {s["name"]: names[s["name"]] for s in embedded(out)["systems"]}
    )
    return [
        c.model_dump(mode="json")
        for name, parts in parts_of(summary).items()
        if benchmark in (None, name) and name != "fio.job"
        for part, found in card_parts(parts).items()
        for c in part_charts(name, part, found, systems, summary)
    ]


def chart(out: Path, benchmark: str, metric: str, panel: str | None) -> Any:
    """The drawn axis chart of `benchmark` that plots `metric` in `panel`."""
    (found,) = [
        c
        for c in specs(out, benchmark)
        if (c["y"]["metric"], c["panel"]) == (metric, panel)
    ]
    return found


def candidate(out: Path, benchmark: str, metric: str, panel: str | None) -> Any:
    """The candidate chart of `benchmark` that plots `metric` in `panel`."""
    (found,) = [
        c
        for c in candidates(out, benchmark)
        if (c["y"]["metric"], c["panel"]) == (metric, panel)
    ]
    return found


def series(spec: dict[str, Any], system: str, facet: str | None = None) -> Any:
    (found,) = [
        s
        for s in spec["series"]
        if (s["system"], s["lane"], s["facet"]) == (system, "", facet)
    ]
    return found


def test_rule_1_registry_rows() -> None:
    assert set(HEADLINE) == set(ALLOWED) == set(REGISTRY)
    assert HEADLINE["checkpoint.dcp_load_full"].metric == "throughput_per_node"


def test_rule_2_every_param_has_a_role() -> None:
    """A param that a scenario adds without a `ROLES` row fails here, and so does a
    numeric-x param that no chart may run along."""
    live = {f for name in REGISTRY for f in load_scenario(name).Params.model_fields}
    assert {"file_size", "files_per_rank"} <= live
    assert live <= set(ROLES)
    assert {k for k, role in ROLES.items() if role == "numeric-x"} <= set(X_PARAMS)


def test_rule_3_lines_run_along_allowed_params(corpus: Path) -> None:
    lines = [c for c in candidates(corpus) if c["type"] in ("line", "slope")]
    assert lines
    assert {c["x"]["param"] for c in lines} <= set(X_PARAMS)


def test_rule_5_categorical_params_make_facets(corpus: Path) -> None:
    """`fsync_dir` false and true become two facet columns, never an x axis or a
    series of its own color."""
    found = candidates(corpus, "metadata.create")
    assert {json.dumps(c["facets"], sort_keys=True) for c in found} == {
        json.dumps(
            {
                "param": "fsync_dir",
                "values": ["false", "true"],
                "labels": ["No dir fsync", "Dir fsync"],
            },
            sort_keys=True,
        )
    }
    assert {c["x"]["param"] for c in found} == {"ranks", "nodes"}
    assert {
        (s["system"], s["lane"], s["slot"]) for c in found for s in c["series"]
    } == {
        ("a", "", 1),
        ("b", "", 2),
    }


def test_rule_6_ticks_name_ranks_and_nodes(corpus: Path) -> None:
    """A Pack tick names the ranks over the nodes times ranks per node, a Spread
    tick names the nodes over the ranks, and the short form of each, which a
    chart draws where the ticks would touch, names the placement. Each title
    says log2. An agents tick's short form leaves out the agents per rank, and a
    size axis has no short form."""
    pack = candidate(corpus, "metadata.create", "ops_per_s", "pack")
    spread = candidate(corpus, "metadata.create", "ops_per_s", "spread")
    assert pack["x"]["ticks"] == ["2 ranks\n2 nodes × 1", "8 ranks\n2 nodes × 4"]
    assert spread["x"]["ticks"] == ["2 nodes\n2 ranks", "8 nodes\n8 ranks"]
    assert (pack["x"]["short"], spread["x"]["short"]) == (
        ["2r·2n", "8r·2n"],
        ["2r·2n", "8r·8n"],
    )
    assert (pack["x"]["title"], spread["x"]["title"]) == (
        "Ranks, log2 (nodes × ranks per node)",
        "Nodes, log2 (1 rank per node)",
    )
    agents = candidate(corpus, "agent.session", "latency_p99_ns", "spread")
    assert agents["x"]["title"] == (
        "Agents at 1 rank/node, log2"
        " (Nr·Mn: N ranks on M nodes · agents per rank · agents per node)"
    )
    assert agents["x"]["ticks"] == [
        "4 agents\n1r·1n · 4/rank · 4/node",
        "8 agents\n2r·2n · 4/rank · 4/node\n8r·8n · 1/rank · 1/node",
    ]
    assert agents["x"]["short"] == ["4 agents\n1r·1n", "8 agents\n2r·2n\n8r·8n"]
    assert candidate(corpus, "data.read", "throughput_bps", None)["x"]["short"] == []
    assert tick_label(1, 1) == "1 rank\n1 node × 1"
    scale = [c for c in candidates(corpus) if c["x"]["kind"] == "scale"]
    assert all(
        re.search(
            r"\d+ ranks?.*\d+ nodes?|\d+ nodes?.*\d+ ranks?|\d+r·\d+n", t, re.DOTALL
        )
        for c in scale
        for t in c["x"]["ticks"]
    )


@pytest.mark.parametrize(
    ("pairing", "ranks", "nodes", "ticks"),
    [
        (
            "cross_node",
            8,
            2,
            [
                "1 poller/rank · 4/node\n8 ranks\n2 nodes × 4",
                "8 pollers/rank · 32/node\n8 ranks\n2 nodes × 4",
            ],
        ),
        (
            "fan_out",
            4,
            1,
            [
                "1 poller/rank · 3/node\n4 ranks\n1 node × 4",
                "8 pollers/rank · 24/node\n4 ranks\n1 node × 4",
            ],
        ),
        (
            "fan_in",
            4,
            2,
            [
                "1 poller/rank · 1/node\n4 ranks\n2 nodes × 2",
                "8 pollers/rank · 8/node\n4 ranks\n2 nodes × 2",
            ],
        ),
    ],
)
def test_herd_ticks_name_pollers_per_node(
    tmp_path: Path, pairing: str, ranks: int, nodes: int, ticks: list[str]
) -> None:
    """A pollers per rank tick names the pollers on each node that polls: the
    upper node's four ranks of a cross-node job, every rank but rank 0 of a
    one-node fan_out, and rank 0 alone under fan_in. Then come the ranks and
    nodes."""
    out = report(
        tmp_path,
        a=[
            rec(
                "coord.visibility",
                "visibility",
                ranks,
                nodes,
                100,
                params={"pairing": pairing, "pollers_per_rank": n},
            )
            for n in (1, 8)
        ],
    )
    herd = candidate(out, "coord.visibility", "ops_per_s", None)
    assert (herd["x"]["param"], herd["x"]["ticks"]) == ("pollers_per_rank", ticks)
    assert herd["x"]["title"] == (
        "Pollers per rank (log2; pollers per node, ranks, and nodes under each)"
    )


def test_readout_names_agents_per_node(corpus: Path) -> None:
    """Each agents point gives its agents per node, which the readout and the
    numbers table print, and a point without agents gives none."""
    agents = candidate(corpus, "agent.session", "latency_p99_ns", "spread")
    assert [
        (p["x"], p["ranks"], p["nodes"], p["agents_per_node"])
        for s in agents["series"]
        for p in s["points"]
    ] == [(4.0, 1, 1, 4.0), (8.0, 2, 2, 4.0), (8.0, 8, 8, 1.0)]
    create = candidate(corpus, "metadata.create", "ops_per_s", "pack")
    assert {p["agents_per_node"] for s in create["series"] for p in s["points"]} == {
        None
    }


def test_rule_7_one_lever_per_series(corpus: Path) -> None:
    for c in candidates(corpus):
        for s in c["series"]:
            if c["panel"] == "pack":
                assert len({p["nodes"] for p in s["points"]}) == 1
            if c["panel"] == "spread":
                assert {p["rpn"] for p in s["points"]} == {1}


def test_rule_8_no_series_holds_two_points_at_one_x(corpus: Path) -> None:
    """8r·2n sits only in Pack and 8r·8n only in Spread, and 8 agents of 4 per
    rank and of 1 per rank sit in different series."""
    for c in candidates(corpus):
        for s in c["series"]:
            xs = [p["x"] for p in s["points"]]
            assert len(xs) == len(set(xs))
    pack = candidate(corpus, "metadata.create", "ops_per_s", "pack")
    spread = candidate(corpus, "metadata.create", "ops_per_s", "spread")
    cells = {(p["ranks"], p["nodes"]) for s in pack["series"] for p in s["points"]}
    assert cells == {(2, 2), (8, 2)}
    cells = {(p["ranks"], p["nodes"]) for s in spread["series"] for p in s["points"]}
    assert cells == {(2, 2), (8, 8)}
    agents = candidate(corpus, "agent.session", "latency_p99_ns", "spread")
    at8 = {
        (s["system"], s["lane"], p["agents_per_rank"])
        for s in agents["series"]
        for p in s["points"]
        if p["x"] == 8
    }
    assert at8 == {("a", "4/rank", 4), ("b", "1/rank", 1)}
    (a,) = [s for s in agents["series"] if (s["system"], s["lane"]) == ("a", "4/rank")]
    assert [(p["x"], p["ranks"], p["nodes"]) for p in a["points"]] == [
        (4.0, 1, 1),
        (8.0, 2, 2),
    ]


def test_rule_8_agents_at_one_x_on_other_nodes_sit_in_two_pack_panels(
    tmp_path: Path,
) -> None:
    """8 agents at 4 per rank on 2 ranks over 1 node and over 2 nodes would sit at
    one x, and neither shares a ranks per node with another node count, so each
    node count gets its own Pack panel."""
    out = report(
        tmp_path,
        a=[
            rec("agent.session", "step", r, n, 200, params={"agents_per_rank": 4})
            for r, n in ((2, 1), (2, 2))
        ],
    )
    found = [
        (
            c["x"]["title"],
            [
                (s["system"], s["lane"], [p["x"] for p in s["points"]])
                for s in c["series"]
            ],
        )
        for c in candidates(out, "agent.session")
        if c["y"]["metric"] == "latency_p99_ns"
    ]
    words = "(Nr·Mn: N ranks on M nodes · agents per rank · agents per node)"
    assert found == [
        (f"Agents on 1 node, log2 {words}", [("a", "4/rank", [8.0])]),
        (f"Agents on 2 nodes, log2 {words}", [("a", "4/rank", [8.0])]),
    ]


def test_rule_8_agents_per_rank_at_one_placement_draw_one_line_per_system(
    tmp_path: Path,
) -> None:
    """1, 2, and 4 agents per rank at 1r·1n have no step in ranks, so each system
    draws one line along the agents rather than one point per agents per rank,
    and the steady lead is that line, not the one-point fallback."""
    out = report(
        tmp_path,
        a=[
            rec("agent.session", "steady", 1, 1, 200, params={"agents_per_rank": n})
            for n in (1, 2, 4)
        ],
    )
    found = [
        [(s["system"], s["lane"], [p["x"] for p in s["points"]]) for s in c["series"]]
        for c in candidates(out, "agent.session")
        if c["y"]["metric"] == "latency_p99_ns"
    ]
    assert found == [[("a", "", [1.0, 2.0, 4.0])]]
    (steady,) = [
        p
        for b in embedded(out)["benchmarks"]
        if b["name"] == "agent.session"
        for p in b["parts"]
        if p["id"] == "steady"
    ]
    assert (steady["lead"]["spec"]["type"], steady["fallback_used"]) == ("line", False)


def test_rule_7_agent_lines_change_one_lever(tmp_path: Path) -> None:
    """agent.session at 1r·1n, 2r·1n, and 4r·2n with 1 agent per rank: the step
    from 1r·1n to 2r·1n packs a node and the step from 2r·1n to 4r·2n spreads at 2
    ranks per node, so a Pack panel at 1 node and a Spread panel at 2 ranks per
    node each draw a slope, and no series changes both nodes and ranks per node."""
    out = report(
        tmp_path,
        a=[
            rec("agent.session", "step", r, n, 200, params={"agents_per_rank": 1})
            for r, n in ((1, 1), (2, 1), (4, 2))
        ],
    )
    found = [
        (
            c["panel"],
            [[(p["ranks"], p["nodes"]) for p in s["points"]] for s in c["series"]],
        )
        for c in candidates(out, "agent.session")
        if c["y"]["metric"] == "latency_p99_ns"
    ]
    assert found == [
        ("pack", [[(1, 1), (2, 1)]]),
        ("spread", [[(2, 1), (4, 2)]]),
    ]


def test_rule_9_point_counts_set_the_form(solid_creates: Path) -> None:
    """Run a's creates go from 10,000/s at 2 ranks to 27,000/s at 8 on 2 nodes: a
    slope of 2.7 against an ideal of 4. Run b has one Spread point, a dot."""
    pack = candidate(solid_creates, "metadata.create", "ops_per_s", "pack")
    a = series(pack, "a", "false")
    assert (pack["type"], a["form"], a["slope"]) == (
        "slope",
        "slope",
        {
            "ratio": 2.7,
            "ideal": 4.0,
            "label": "×2.7 of ideal ×4",
            "lever": "1 to 4 ranks/node on 2 nodes",
        },
    )
    ideal = [
        r
        for r in pack["refs"]
        if (r["system"], r["lane"], r["facet"]) == ("a", "", "false")
    ]
    assert ideal == [
        {
            "kind": "ideal",
            "system": "a",
            "lane": "",
            "facet": "false",
            "held": {},
            "x0": 2.0,
            "y0": 10_000.0,
            "x1": 8.0,
            "y1": 40_000.0,
            "label": "ideal ×4",
        }
    ]
    spread = candidate(solid_creates, "metadata.create", "ops_per_s", "spread")
    b = series(spread, "b", "false")
    assert (b["form"], b["slope"], len(b["points"])) == ("dots", None, 1)
    latency = candidate(solid_creates, "metadata.create", "latency_p50_ns", "pack")
    assert series(latency, "a", "false")["slope"]["label"].endswith("(ideal ×1)")


@pytest.fixture(scope="module")
def slopes(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Reads of 64 KiB and 1 MiB files, and creates under a param without a role."""
    return report(
        tmp_path_factory.mktemp("slopes"),
        a=[
            read(64 * 1024, 1000),
            read(MIB, 200),
            *(
                rec("metadata.create", "create", 1, 1, 100, params={"zeta_knob": v})
                for v in ("lo", "hi")
            ),
        ],
    )


def test_rule_9_latency_slope_has_a_flat_ideal(solid_creates: Path) -> None:
    """Run a's ranks each do 5,000 creates in 1 s at 2 ranks and 3,375 at 8 ranks
    on 2 nodes, a p50 of 200 us and then 296 us."""
    latency = candidate(solid_creates, "metadata.create", "latency_p50_ns", "pack")
    assert series(latency, "a", "false")["slope"] == {
        "ratio": 1.481,
        "ideal": 1.0,
        "label": "×1.5 (ideal ×1)",
        "lever": "1 to 4 ranks/node on 2 nodes",
    }
    ray = [
        r
        for r in latency["refs"]
        if (r["system"], r["lane"], r["facet"]) == ("a", "", "false")
    ]
    assert [(r["y0"], r["y1"], r["label"]) for r in ray] == [
        (200_000.0, 200_000.0, "ideal ×1")
    ]


def test_rule_9_spread_per_node_slope_has_a_flat_ideal(tmp_path: Path) -> None:
    """The per-node load rate drops from 1 GB/s on 2 nodes to 0.9 GB/s on 4."""
    out = report(
        tmp_path,
        a=[
            rec("checkpoint.dcp_load_full", "load", n, n, 5, nbytes=rate)
            for n, rate in ((2, 10**9), (4, 9 * 10**8))
            for _ in range(3)
        ],
    )
    spec = candidate(out, "checkpoint.dcp_load_full", "throughput_per_node", "spread")
    (a,) = spec["series"]
    assert a["slope"] == {
        "ratio": 0.9,
        "ideal": 1.0,
        "label": "×0.9 (ideal ×1)",
        "lever": "2 to 4 nodes at 1 rank/node",
    }
    assert [(r["x0"], r["y0"], r["x1"], r["y1"], r["label"]) for r in spec["refs"]] == [
        (2.0, 1e9, 4.0, 1e9, "ideal ×1")
    ]
    assert (spec["y"]["lo"], spec["y"]["hi"]) == (0.0, 1e9)


@pytest.fixture(scope="module")
def fixed_rpn(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return fixed_rpn_report(tmp_path_factory.mktemp("fixed_rpn"), 1)


@pytest.fixture(scope="module")
def solid_fixed_rpn(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return fixed_rpn_report(tmp_path_factory.mktemp("solid_fixed_rpn"), 3)


def fixed_rpn_report(root: Path, nfs_repeats: int) -> Path:
    """Nodes grow at a fixed ranks per node, as in the published campaigns: system
    `nfs` saves at 4r·1n to 32r·8n (4 per node) and reads 1 MiB files at 8r·1n to
    64r·8n (8 per node); system `local` saves and reads at one node only."""
    save = [(4, 1), (8, 2), (16, 4), (32, 8)]
    return report(
        root,
        nfs=[
            *(
                rec("checkpoint.dcp_save", "save", r, n, 5, nbytes=10**9)
                for r, n in save
                for _ in range(nfs_repeats)
            ),
            *(
                rec(
                    "data.read",
                    f"read-{MIB}",
                    r,
                    n,
                    10,
                    nbytes=10 * MIB,
                    params={"file_size": [MIB]},
                )
                for r, n in [(8, 1), (16, 2), (32, 4), (64, 8)]
                for _ in range(nfs_repeats)
            ),
        ],
        local=[
            rec("checkpoint.dcp_save", "save", 4, 1, 5, nbytes=10**9),
            rec(
                "data.read",
                f"read-{MIB}",
                8,
                1,
                10,
                nbytes=10 * MIB,
                params={"file_size": [MIB]},
            ),
        ],
    )


def test_rule_7_nodes_at_a_fixed_ranks_per_node_draw_a_line(fixed_rpn: Path) -> None:
    """One Spread lane per ranks per node, and no Pack panel for a node count
    whose every cell the lane shows."""
    (save,) = [
        c
        for c in specs(fixed_rpn, "checkpoint.dcp_save")
        if c["y"]["metric"] == "latency_with_max"
    ]
    assert (save["id"], save["type"], save["x"]["title"]) == (
        "checkpoint.dcp_save:save:latency_with_max:nodes:spread4",
        "line",
        "Nodes, log2 (4 ranks per node)",
    )
    assert save["x"]["ticks"] == [
        "1 node\n4 ranks",
        "2 nodes\n8 ranks",
        "4 nodes\n16 ranks",
        "8 nodes\n32 ranks",
    ]
    assert [
        (s["system"], s["lane"], s["form"], len(s["points"]))
        for s in save["series"]
        if s["stat"] == "p50"
    ] == [
        ("nfs", "", "line", 4),
        ("local", "", "dots", 1),
    ]
    (b,) = [
        b
        for b in embedded(fixed_rpn)["benchmarks"]
        if b["name"] == "checkpoint.dcp_save"
    ]
    assert b["parts"][0]["lead"]["spec"]["id"] == save["id"]


def test_rule_7_a_size_lead_without_a_second_size_leads_with_the_scaling(
    fixed_rpn: Path,
) -> None:
    """data.read has one file size, so its scale line over 1 to 8 nodes at
    8 ranks per node replaces the fallback dots. Latency is the first
    support chart."""
    (b,) = [b for b in embedded(fixed_rpn)["benchmarks"] if b["name"] == "data.read"]
    (found,) = b["parts"]
    lead = found["lead"]["spec"]
    assert (lead["id"], lead["type"]) == (
        "data.read:read:throughput_bps:nodes:spread8",
        "line",
    )
    support = [d["spec"] for d in found["support"]]
    assert support[0]["y"]["metric"] == "latency"
    assert all(c["type"] != "dots" for c in support)


def test_rule_9_size_slope_has_no_ideal(slopes: Path) -> None:
    """64,000 KiB/s of 64 KiB reads and 200 MiB/s of 1 MiB reads: the slope prints
    the measured ×3.2 and draws no ideal ray."""
    spec = chart(slopes, "data.read", "throughput_bps", None)
    (a,) = spec["series"]
    assert (spec["x"]["param"], a["form"], a["slope"], spec["refs"]) == (
        "file_size",
        "slope",
        {"ratio": 3.2, "ideal": None, "label": "×3.2", "lever": "64 KiB to 1 MiB"},
        [],
    )


def test_param_without_a_role_splits_with_a_footnote(slopes: Path) -> None:
    (b,) = [b for b in embedded(slopes)["benchmarks"] if b["name"] == "metadata.create"]
    assert [p["id"] for p in b["parts"]] == [
        "create · zeta_knob hi",
        "create · zeta_knob lo",
    ]
    note = (
        "zeta_knob varies and has no role in this build, so each value is its own part"
    )
    assert {note in c["footnotes"] for c in candidates(slopes, "metadata.create")} == {
        True
    }


@pytest.mark.parametrize(
    ("scenario", "phase", "param", "title"),
    [
        ("swarm.state", "update", "key_dirs", "key dirs, log2"),
        ("swarm.publish", "browse", "history_attempts", "history attempts, log2"),
    ],
)
def test_layout_param_runs_along_x(
    tmp_path: Path, scenario: str, phase: str, param: str, title: str
) -> None:
    """Runs at one rank count that differ only in a param that sizes the store's
    directories sit along that param's axis."""
    records = [
        rec(scenario, phase, 2, 1, 200, params={param: k}, version=5) for k in (1, 2, 4)
    ]
    spec = candidate(report(tmp_path, a=records), scenario, "latency_p99_ns", None)
    assert (spec["x"]["param"], spec["x"]["ticks"], spec["x"]["title"]) == (
        param,
        ["1", "2", "4"],
        title,
    )


def test_rule_10_versions_and_variants_split(corpus: Path) -> None:
    write = chart(corpus, "data.write", "throughput_bps", "pack")
    assert sorted((s["system"], s["lane"]) for s in write["series"]) == [
        ("a", "v1"),
        ("a", "v2"),
    ]
    (fio,) = [b for b in embedded(corpus)["benchmarks"] if b["name"] == "fio.job"]
    assert [p["id"] for p in fio["parts"]] == ["fast", "tiny"]


@pytest.mark.parametrize(
    ("benchmark", "metric"),
    [
        ("data.read", "throughput_bps"),
        ("metadata.create", "ops_per_s"),
        ("checkpoint.dcp_save", "latency"),
        ("checkpoint.dcp_load_full", "throughput_per_node"),
        ("coord.lock", "latency"),
    ],
)
def test_rule_11_headline_leads(corpus: Path, benchmark: str, metric: str) -> None:
    (b,) = [b for b in embedded(corpus)["benchmarks"] if b["name"] == benchmark]
    leads = [p["lead"]["spec"] for p in b["parts"]]
    assert {(c.get("y") or c["x"])["metric"] for c in leads} == {metric}
    if benchmark == "coord.lock":
        assert [(c["type"], c["x"]["stat_label"]) for c in leads] == [
            ("ladder", "median of repeat p50, p90, p99, max")
        ]


def test_rule_12_no_bytes_rate_for_namespace_ops(corpus: Path) -> None:
    for c in candidates(corpus):
        if c["benchmark"].startswith(("metadata.", "coord.")):
            assert c["y"]["unit"] != "B/s"


def test_rule_13_op_rate_only_where_it_judges(corpus: Path) -> None:
    """64 KiB, 1 MiB, and 64 MiB reads are judged by bytes, so only b's 4 KiB
    read has an op rate point."""
    ops = candidate(corpus, "data.read", "ops_per_s", None)
    assert [
        (s["system"], s["lane"], [p["x"] for p in s["points"]]) for s in ops["series"]
    ] == [("b", "", [4096.0])]
    rate = candidate(corpus, "data.read", "throughput_bps", None)
    assert rate["x"]["ticks"] == ["4 KiB", "64 KiB", "1 MiB", "64 MiB"]
    assert rate["x"]["title"] == "File size (log2)"


def test_rule_14_per_node_rate_is_derived(corpus: Path) -> None:
    spec = candidate(corpus, "checkpoint.dcp_load_full", "throughput_per_node", None)
    assert (spec["y"]["derived"], spec["y"]["formula"]) == (
        True,
        "throughput_bps / num_nodes, same cell",
    )
    (point,) = spec["series"][0]["points"]
    with (corpus / "csv" / "cells.csv").open() as f:
        (row,) = [r for r in csv.DictReader(f) if r["scenario"] == spec["benchmark"]]
    assert point["median"] == float(row["throughput_bps.median"]) / 2 == 1e9


def test_rule_15_percentiles_need_their_floor(corpus: Path) -> None:
    """Repeats of 40 ops hold a p90 but no p99, which no other value fills, and
    the p99 chart says why."""
    p90 = candidate(corpus, "metadata.delete", "latency_p90_ns", None)
    p99 = candidate(corpus, "metadata.delete", "latency_p99_ns", None)
    assert (len(p90["series"]), p90["footnotes"]) == (1, [])
    assert (p99["series"], p99["footnotes"]) == (
        [],
        ["p99 omitted: needs 100 ops per repeat; repeats have 40"],
    )


def test_rule_8_one_held_default_per_x_option(tmp_path: Path) -> None:
    """The 1-rank 64 MiB read has 20 ops, so the p99 floor drops it, and on their
    own the other charts would hold 1 rank, the first of two values with 3 points
    each. Every chart of the option holds 2 ranks, which has the most points over
    all of them, so the card's one select shows what each chart draws."""

    def one(size: int, ranks: int, ops: int) -> RunRecord:
        p = {"file_size": [size]}
        return rec(
            "data.read", f"read-{size}", ranks, 1, ops, nbytes=ops * size, params=p
        )

    sizes = ((64 * 1024, 1000), (MIB, 200), (64 * MIB, 20))
    records = [one(s, 1, ops) for s, ops in sizes]
    records += [one(s, 2, max(ops, 200)) for s, ops in sizes]
    by_size = [
        c
        for c in candidates(report(tmp_path, a=records))
        if c["x"]["param"] == "file_size"
    ]
    assert {c["y"]["metric"]: [h["default"] for h in c["held"]] for c in by_size} == {
        m: ["2 ranks · 1 node"]
        for m in (
            "throughput_bps",
            "latency_p50_ns",
            "latency_p90_ns",
            "latency_p99_ns",
            "latency_max_ns",
        )
    }


@pytest.mark.integration
def test_facet_and_held_do_not_depend_on_the_hash_seed(tmp_path: Path) -> None:
    """`fsync_dir` and `layout` each have 2 values, so either could be the facet.
    Under hash seeds 1 and 2 the page is the same bytes: `fsync_dir`, first by
    name, is the facet and `layout` is held. Integration, because an interpreter
    fixes its hash seed when it starts, so the test starts two `prism report`
    processes, which took 2.13 s on CI's runners (measured with `--durations`)."""
    runs = tmp_path / "runs"
    runs.mkdir()
    for f in (False, True):
        for layout in ("per_rank", "shared"):
            for r in (2, 8):
                p = {"fsync_dir": f, "layout": layout}
                one = rec("metadata.create", "create", r, 2, 1000, params=p)
                (runs / f"{one.run_id}.json").write_text(one.model_dump_json())
    reports = [
        subprocess.Popen(
            [sys.executable, "-m", "prism_bench", "report", str(runs)]
            + ["--out", str(tmp_path / seed / "out")],
            env={**os.environ, "PYTHONHASHSEED": seed},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        for seed in ("1", "2")
    ]
    for proc in reports:
        _, err = proc.communicate()
        assert proc.returncode == 0, err
    pages = [
        (tmp_path / s / "out" / "explorer" / "graphs.html").read_bytes() for s in "12"
    ]
    assert pages[0] == pages[1]
    first = specs(tmp_path / "1" / "out")[0]
    assert (first["facets"]["param"], [h["param"] for h in first["held"]]) == (
        "fsync_dir",
        ["layout"],
    )


def test_rule_16_titles_name_statistic_and_population(corpus: Path) -> None:
    save = candidate(corpus, "checkpoint.dcp_save", "latency_max_ns", None)["y"]
    assert (save["stat"], save["stat_label"], save["population"]) == (
        "max",
        "median of repeat max",
        "per-rank completion time",
    )
    title = candidate(corpus, "checkpoint.dcp_save", "latency_max_ns", None)["title"]
    assert (
        title
        == "Save max · median of repeat max · per-rank completion time · linear from 0"
    )
    (fio,) = [b for b in embedded(corpus)["benchmarks"] if b["name"] == "fio.job"]
    ladders = [
        d["spec"]
        for p in fio["parts"]
        for d in (p["lead"], *p["support"])
        if d["spec"]["type"] == "ladder"
    ]
    assert len(ladders) == 2
    assert {c["x"]["population"] for c in ladders} == {"per request"}
    assert all("per request" in c["title"] for c in ladders)


@pytest.mark.parametrize(
    ("levels", "ordered"),
    [
        (
            ["read-64m", "read-1m", "read-64k"],
            ["read-64k", "read-1m", "read-64m"],
        ),
        (
            ["read 1 MiB", "write 64 KiB", "read 64 KiB", "read 64 MiB"],
            ["read 64 KiB", "read 1 MiB", "read 64 MiB", "write 64 KiB"],
        ),
        (["tiny", "seqread"], ["seqread", "tiny"]),
    ],
)
def test_size_levels_sort_by_bytes(levels: list[str], ordered: list[str]) -> None:
    assert sorted(levels, key=level_key) == ordered


def test_rule_17_fio_never_shares_a_chart_with_data(corpus: Path) -> None:
    for b in embedded(corpus)["benchmarks"]:
        for p in b["parts"]:
            drawn = [d["spec"] for d in (p["lead"], *p["support"])]
            assert {c["benchmark"] for c in drawn} == {b["name"]}


def test_rule_18_log_rule() -> None:
    """Values exactly 10 times apart, such as 1 and 10 ops in 3 s, keep a linear
    axis, though 10 times the float 1/3 lands under the float 10/3."""
    assert (
        y_scale([1000, 50_000]),
        y_scale([1000, 9000]),
        y_scale([0, 5]),
        y_scale([1 / 3, 10 / 3]),
    ) == ("log", "linear", "linear", "linear")


def test_rule_18_titles_say_the_scale(corpus: Path) -> None:
    """Run a's creates span 10,000 to 40,000 per s and b's 5,000 to 12,000, so the
    Spread rate axis is linear, and data.read spans 4 KiB to 64 MiB of bytes."""
    spread = candidate(corpus, "metadata.create", "ops_per_s", "spread")
    assert (spread["y"]["scale"], spread["title"]) == (
        "linear",
        "Create op rate · creates/s · linear from 0",
    )
    rate = candidate(corpus, "data.read", "throughput_bps", None)
    assert (rate["y"]["scale"], rate["title"][-5:]) == ("log", "· log")


def test_rule_19_units(corpus: Path) -> None:
    for c in candidates(corpus):
        assert c["y"]["unit"] in ("B/s", "ns", "ratio") or c["y"]["unit"].endswith("/s")
    assert size_label(67_108_864) == "64 MiB"


def test_footnote_param_words_keep_explicit_units() -> None:
    assert _footnote_param_word("revisit_s") == "revisit interval in s"
    assert _footnote_param_word("quiet_ms") == "quiet (ms)"


def test_rule_27_marks_carry_spread_and_hollowness(corpus: Path) -> None:
    """Two 40-op repeats of metadata.delete give a hollow mark with no caveat. Three
    1-rank mkdir repeats of 1,000, 900, and 1,100 ops in 1 s give a solid mark of
    1,000 from 900 to 1,100, and three 2-rank repeats at a 2 s skew bound a hollow
    mark of degraded timing."""
    for c in candidates(corpus):
        for s in c["series"]:
            assert all(p["min"] <= p["median"] <= p["max"] for p in s["points"])
    delete = candidate(corpus, "metadata.delete", "ops_per_s", None)
    (point,) = delete["series"][0]["points"]
    assert (point["repeats"], point["hollow"], point["caveats"]) == (2, True, [])
    mkdir = candidate(corpus, "metadata.mkdir", "ops_per_s", "pack")
    found = [
        (p["ranks"], p["median"], p["min"], p["max"], p["hollow"], p["caveats"])
        for p in mkdir["series"][0]["points"]
    ]
    assert found == [
        (1, 1000.0, 900.0, 1100.0, False, []),
        (2, 2000.0, 2000.0, 2000.0, True, ["degraded timing"]),
    ]


def test_busy_client_is_a_caveat_that_leaves_a_mark_solid(tmp_path: Path) -> None:
    """The three 1-rank mkdir repeats of system a ran on a busy client, which only
    an NFS client reports, so their mark is solid and names `busy client`, as
    the run page's point does, while the 2-rank mark stays hollow for degraded
    timing."""
    a = [
        r.model_copy(update={"client_idle": False})
        if r.scenario == "metadata.mkdir" and r.ranks.world_size == 1
        else r
        for r in system_a()
    ]
    out = report(tmp_path, a=a, b=system_b())
    mkdir = candidate(out, "metadata.mkdir", "ops_per_s", "pack")
    found = [
        (p["ranks"], p["hollow"], p["caveats"]) for p in mkdir["series"][0]["points"]
    ]
    assert found == [(1, False, ["busy client"]), (2, True, ["degraded timing"])]


def drawn(page: str, search: str) -> list[dict[str, Any]]:
    out = []
    stack = [fake_dom.dom(page, "families", search)]
    while stack:
        n = stack.pop()
        if "tag" in n:
            out.append(n)
            stack.extend(reversed(n["children"]))
    return out


@needs_node
def test_rule_4_x_is_placed_by_value(tmp_path: Path) -> None:
    """1, 2, 4, and 16 ranks on one node sit at log2 0, 1, 2, and 4 on a domain
    padded by half a step, -0.5 to 4.5. The rates span 16 times, so the y axis is
    log with ticks up to `100,000`, 49 px under the fake DOM's 7 px per
    character, and the left margin is 6 + 49 + 6 = 61 px. At `w: 360` the plot
    runs from 61 to 360 less the 8 + 80 px label lane of the end label `a`,
    211 px for 5 units, 42.2 px each, so the marks sit at
    61 + 42.2 * (0.5, 1.5, 2.5, 4.5)."""
    out = report(tmp_path, a=[create(r, 1, 1000 * r, False) for r in (1, 2, 4, 16)])
    page = (out / "explorer" / "graphs.html").read_text()
    cx = [
        float(n["attrs"]["cx"])
        for n in drawn(page, "?view=bench&b=metadata.create")
        if n["attrs"].get("data-metric") == "ops_per_s"
    ]
    assert cx == pytest.approx([82.1, 124.3, 166.5, 250.9])


@pytest.mark.parametrize(
    ("benchmark", "metric", "slope", "ray"),
    [
        (
            "data.read",
            "throughput_bps",
            "×8 of ideal ×8",
            (1.0, 8 * 10 * MIB, 8.0, 8 * 8 * 10 * MIB, "ideal ×8"),
        ),
        (
            "checkpoint.dcp_save",
            "throughput_per_node",
            "×1 (ideal ×1)",
            (1.0, 4e9, 8.0, 4e9, "ideal ×1"),
        ),
    ],
)
def test_rule_9_a_scale_line_keeps_its_ideal_ray(
    solid_fixed_rpn: Path,
    benchmark: str,
    metric: str,
    slope: str,
    ray: tuple[float, float, float, float, str],
) -> None:
    """A 4-point Spread line from 1 to 8 nodes reads its first to last ratio
    against the ideal, ×8 for a whole-job rate and ×1 for a per-node rate, and draws the
    ray from its first point to the last x, as a 2-point slope does."""
    (spec,) = [
        c
        for c in specs(solid_fixed_rpn, benchmark)
        if c["y"]["metric"] == metric and c["type"] == "line"
    ]
    nfs = series(spec, "nfs")
    assert (nfs["form"], nfs["slope"]["label"]) == ("line", slope)
    assert [
        (r["x0"], r["y0"], r["x1"], r["y1"], r["label"])
        for r in spec["refs"]
        if (r["system"], r["lane"]) == ("nfs", "")
    ] == [ray]
