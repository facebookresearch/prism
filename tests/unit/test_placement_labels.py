# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Hazard outcomes name their benchmark and placement, and the Overview marks report-wide results."""

import re
from datetime import timedelta
from typing import Any

import pytest
from support.dashboard import section
from support.fake_dom import dom
from support.hazards import LABELS, LOCK, append_outcome, check, with_hazards
from support.node import needs_node
from support.records import T0, make_phase, make_record, ran_job
from test_graphs_page import text, walk
from test_hazard_rows import NOTHING_LEFT

from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.graphs_page import render_graphs
from prism_bench.dashboard.page import render_evidence
from prism_bench.dashboard.run_page import render_run
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import PhaseHazards, PhaseRecord, RunRecord
from prism_bench.report import render_answers, render_text
from prism_bench.summary import build_summary

CLAUSES = (
    "lost 40 of 200 appends in coord.append at 32r·8n, "
    "lock wait max 11.0 s in swarm.checkout at 16r·4n, "
    "no leftovers, "
    "no_estale 11 of 500 broken in coord.replace at 8r·2n and 16r·2n and 16r·4n "
    "and 32r·8n and in swarm.publish at 32r·8n"
)
HAZARD_LINE = "hazards on nfs_a: 0 promised violations; unpromised: " + CLAUSES


def _phase(name: str, place: tuple[int, int]) -> PhaseRecord:
    ranks, nodes = place
    return make_phase(
        [(rank % nodes, 10**9, 0, 10) for rank in range(ranks)], name=name
    )


def _records(*, multiple: bool = True) -> list[RunRecord]:
    low = (4, 1)
    mid = (16, 4) if multiple else low
    high = (32, 8) if multiple else low
    found = [
        make_record(
            _phase("create", low), scenario="metadata.create", path="/mnt/local_a"
        ),
        make_record(
            _phase("create", low),
            scenario="metadata.create",
            started_at=T0 + timedelta(minutes=1),
            path="/mnt/nfs_a",
            fs_type="nfs4",
        ),
        make_record(
            _phase("sleep", mid), scenario="selftest.sleep", path="/mnt/local_a"
        ),
    ]
    for i, (place, lost, appended, lock) in enumerate(
        [
            (mid, 5, 100, LOCK),
            (
                high,
                40,
                200,
                LOCK.model_copy(update={"wait_max_ns": 2 * 10**9, "waits_over_10s": 0}),
            ),
        ]
    ):
        found.extend(
            [
                make_record(
                    with_hazards(
                        _phase("append", place),
                        PhaseHazards(append=append_outcome(lost, appended)),
                    ),
                    scenario="coord.append",
                    started_at=T0 + timedelta(minutes=i),
                    path="/mnt/nfs_a",
                    fs_type="nfs4",
                ),
                make_record(
                    with_hazards(_phase("fork", place), PhaseHazards(lock_wait=lock)),
                    with_hazards(
                        _phase("remove", place), PhaseHazards(leftovers=NOTHING_LEFT)
                    ),
                    scenario="swarm.checkout",
                    started_at=T0 + timedelta(minutes=i),
                    path="/mnt/nfs_a",
                    fs_type="nfs4",
                    semantics=[check("atomic_replace", True, 10, 0)],
                ),
            ]
        )
    for i, (place, violations) in enumerate(
        [
            (high, 4),
            (mid, 2),
            ((16, 2) if multiple else low, 1),
            ((12, 3) if multiple else low, 0),
            ((8, 2) if multiple else low, 1),
        ]
    ):
        found.append(
            make_record(
                _phase("replace", place),
                scenario="coord.replace",
                started_at=T0 + timedelta(minutes=i),
                path="/mnt/nfs_a",
                fs_type="nfs4",
                semantics=[check("no_estale", False, 100, violations)],
            )
        )
    found.append(
        make_record(
            _phase("evaluate", high),
            scenario="swarm.publish",
            path="/mnt/nfs_a",
            fs_type="nfs4",
            semantics=[check("no_estale", False, 100, 3)],
        )
    )
    return found


@pytest.fixture
def sweep() -> list[RunRecord]:
    """Only the create records ran at 4r·1n, where the sweep opens."""
    return _records()


@needs_node
def test_overview_band_names_hazard_placements(sweep: list[RunRecord]) -> None:
    """The band labels only kinds with counted outcomes, even on a placement
    without hazards, and totals each property over the placements it names."""
    summary = build_summary(sweep, labels=LABELS)
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in sweep})
    overview = dom(
        render_graphs(runs, summary, "Sweep"),
        "overview",
        "?view=overview&place=4r·1n&fill=none",
    )
    heading = next(text(n) for n in walk(overview) if n["tag"] == "th")
    assert heading == "Scoreboard · 4r·1n"
    assert [
        text(n) for n in walk(overview) if n["attrs"].get("class") == "hazards"
    ] == ["ⓘ Unpromised on nfs_a: " + CLAUSES]


def test_evidence_leads_with_labelled_hazards(sweep: list[RunRecord]) -> None:
    """The hazard lead labels kinds with counted outcomes and limits property
    totals to the named benchmarks and placements."""
    body = section(
        render_evidence(build_summary(sweep, labels=LABELS)), "Unpromised hazards"
    )
    assert re.findall(r"<li>(.*?)</li>", body) == [HAZARD_LINE]


def test_evidence_hazards_table_shows_placement(sweep: list[RunRecord]) -> None:
    """Every hazards row gives its placement immediately after its benchmark."""
    body = section(
        render_evidence(build_summary(sweep, labels=LABELS)), "Unpromised hazards"
    )
    assert re.findall(r"<th>([^<]+)</th>", body) == [
        "target",
        "benchmark",
        "placement",
        "phase",
        "hazard",
        "repeats",
        "worst",
        "witness",
    ]
    rows = re.findall(r"<tbody>(.*?)</tbody>", body)[0]
    assert [
        re.findall(r"<td>([^<]*)</td>", row)[:4]
        for row in re.findall(r"<tr>(.*?)</tr>", rows)
    ] == [
        ["nfs_a", "coord.append", "16r·4n", "append"],
        ["nfs_a", "coord.append", "32r·8n", "append"],
        ["nfs_a", "swarm.checkout", "16r·4n", "fork"],
        ["nfs_a", "swarm.checkout", "16r·4n", "remove"],
        ["nfs_a", "swarm.checkout", "16r·4n", "remove"],
        ["nfs_a", "swarm.checkout", "32r·8n", "fork"],
        ["nfs_a", "swarm.checkout", "32r·8n", "remove"],
        ["nfs_a", "swarm.checkout", "32r·8n", "remove"],
    ]


@needs_node
def test_run_answer_names_hazard_placements(sweep: list[RunRecord]) -> None:
    """The run's last answer labels the worst row for kinds with outcomes and
    counts each property's checks at the placements the clause names."""
    runs = build_explorer(
        build_summary(sweep, labels=LABELS), {f"{r.run_id}.json": r for r in sweep}
    )
    items = dom(render_run(runs), "answer-list")["children"]
    assert items[-1]["text"] == HAZARD_LINE


def test_text_report_names_hazard_placements(sweep: list[RunRecord]) -> None:
    """The per-target line labels kinds with an outcome and reports property
    totals for the named benchmarks and placements."""
    summary = build_summary(sweep, labels=LABELS)
    report = render_answers(
        summary, {f"{r.run_id}.json": r for r in sweep}
    ) + render_text(sweep)
    assert [
        line.strip()
        for line in report.splitlines()
        if line.strip().startswith("hazards on ")
    ] == [HAZARD_LINE]


def test_property_clause_counts_only_its_own_benchmark_checks() -> None:
    """A property clause counts checks from the named benchmark and placement
    pairs, even when another benchmark checks that property at the same placement."""
    place = (8, 2)
    records = [
        make_record(
            _phase("replace", place),
            scenario="coord.replace",
            path="/mnt/nfs_a",
            fs_type="nfs4",
            semantics=[check("no_estale", False, 100, 2)],
        ),
        make_record(
            _phase("evaluate", place),
            scenario="swarm.publish",
            path="/mnt/nfs_a",
            fs_type="nfs4",
            semantics=[check("no_estale", False, 100, 0)],
        ),
    ]
    summary = build_summary(records, labels={"nfs4:/mnt/nfs_a": "nfs_a"})
    report = render_answers(
        summary, {f"{r.run_id}.json": r for r in records}
    ) + render_text(records)
    assert [
        line.strip()
        for line in report.splitlines()
        if line.strip().startswith("hazards on ")
    ] == [
        (
            "hazards on nfs_a: 0 promised violations; unpromised: "
            "no_estale 2 of 100 broken in coord.replace at 8r·2n"
        )
    ]


def _plan(control_ranks: int) -> QualificationPlan:
    return QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "Create",
            "intent": "Measure file creation on a local mount",
            "targets": {"local_a": "/mnt/local_a"},
            "jobs": [
                {
                    "name": "create",
                    "scenario": "metadata.create",
                    "target": "local_a",
                    "ranks": 4,
                },
                {
                    "name": "control",
                    "scenario": "selftest.sleep",
                    "target": "local_a",
                    "ranks": control_ranks,
                },
            ],
        }
    )


def _overview_nodes(multiple: bool) -> list[dict[str, Any]]:
    records = _records(multiple=multiple)
    plan = _plan(16 if multiple else 4)
    create, control = expand(plan)
    records[0] = ran_job(records[0], create.spec)
    records[2] = ran_job(records[2], control.spec)
    summary = build_summary(
        records, plan, evaluate(plan, records), labels={"nfs4:/mnt/nfs_a": "nfs_a"}
    )
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    return list(
        walk(
            dom(
                render_graphs(runs, summary, "Sweep"),
                "overview",
                "?view=overview&place=4r·1n",
            )
        )
    )


@needs_node
@pytest.mark.parametrize(
    ("multiple", "captions", "controls"),
    [
        pytest.param(
            True,
            {
                "POSIX promises held": "ok · held, of promised checks · all placements",
                "Clean comparisons": "differ only in target · all placements",
                "Findings": "ok · critical, of findings · 0 warning · all placements",
                "Coverage": "ok · planned jobs with an ok record · all placements",
                "Unpromised hazards": "promised violations: 0 · all placements",
            },
            "Harness controls: selftest.sleep on 1 of 2 systems · timing good 15 of "
            "15 phases · ranks kept pace 15 of 15 phases · all placements",
            id="multiple-placements",
        ),
        pytest.param(
            False,
            {
                "POSIX promises held": "ok · held, of promised checks",
                "Clean comparisons": "differ only in target",
                "Findings": "ok · critical, of findings · 0 warning",
                "Coverage": "ok · planned jobs with an ok record",
                "Unpromised hazards": "promised violations: 0",
            },
            "Harness controls: selftest.sleep on 1 of 2 systems · timing good 15 of "
            "15 phases · ranks kept pace 15 of 15 phases",
            id="one-placement",
        ),
    ],
)
def test_overview_captions_show_count_scope(
    multiple: bool,
    captions: dict[str, str],
    controls: str,
) -> None:
    """Only report-wide counts gain a placement suffix when the report spans placements."""
    nodes = _overview_nodes(multiple)
    found = {
        text(tile["children"][0]): next(
            text(n) for n in tile["children"] if n["attrs"].get("class") == "cap"
        )
        for tile in nodes
        if tile["attrs"].get("class") == "kpi"
    }
    harness = [
        text(n)
        for n in nodes
        if n["tag"] == "p" and text(n).startswith("Harness controls:")
    ]
    assert (found, harness) == (captions, [controls])


@needs_node
@pytest.mark.parametrize(
    ("multiple", "word_text", "tier_texts"),
    [
        pytest.param(
            True,
            "pass · all placements",
            [
                "Execution ✓ ok",
                "Measurement ✓ ok",
                "Qualification ! warn",
                " · all placements",
            ],
            id="multiple-placements",
        ),
        pytest.param(
            False,
            "pass",
            ["Execution ✓ ok", "Measurement ✓ ok", "Qualification ! warn"],
            id="one-placement",
        ),
    ],
)
def test_overview_verdict_band_shows_scope(
    multiple: bool, word_text: str, tier_texts: list[str]
) -> None:
    """The verdict word and tiers each show their report-wide scope when the
    Overview spans more than one placement."""
    [band] = [
        n
        for n in _overview_nodes(multiple)
        if n["attrs"].get("class") == "verdict-band"
    ]
    [word] = [n for n in band["children"] if n["attrs"].get("class") == "word"]
    [tiers] = [n for n in band["children"] if n["attrs"].get("class") == "tiers"]
    assert (text(word), [text(n) for n in tiers["children"]]) == (word_text, tier_texts)
    assert (word["tag"], word["text"], tiers["tag"]) == ("b", "pass", "span")
    assert [(n["tag"], n["attrs"].get("class"), text(n)) for n in word["children"]] == (
        [("small", "scope", " · all placements")] if multiple else []
    )
    assert [(n["tag"], n["attrs"].get("class")) for n in tiers["children"]] == [
        ("span", "tier ok"),
        ("span", "tier ok"),
        ("span", "tier warn"),
    ] + ([("span", "scope")] if multiple else [])
