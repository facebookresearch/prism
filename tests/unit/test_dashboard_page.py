# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The evidence page: golden sections, the page contract, the section order,
escaped record strings, the sections a summary draws, the lead map and inputs
sections, target names, the ledger, missing jobs, and the backend over-report
limit. In Chromium, a copied link keeps the ledger filter, and clearing the
filter keeps the path."""

import functools
import http.server
import math
import re
import threading
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import pytest
import test_browser_gate
from support.browser import Browser, file_url
from support.dashboard import page, section
from support.golden import read_golden
from support.records import (
    GIT_2_39,
    GIT_2_43,
    T0,
    fio_top_bin_doc,
    make_phase,
    make_record,
    with_tools,
)
from test_agent_cost import NFS as COST_NFS
from test_agent_cost import XFS as COST_XFS
from test_agent_cost import Runs
from test_agent_cost import summary as agent_summary
from test_cli_report_campaign import J1, SRUN, campaign_dir, unmarked_canary
from test_lead_map import LUSTRE, LUSTRE_P50, NFS, NFS_P50, systems
from test_lead_map import level as lead_level
from test_overview import view
from test_replication import ROW, band_doc, campaign
from test_report import loop_report
from test_run_page import CAPACITY_LINES, LOCAL, SHARED
from test_summary import two_reads

from prism_bench.cli import main
from prism_bench.dashboard.common import short_names
from prism_bench.dashboard.page import SECTION_ORDER, render_evidence
from prism_bench.disclosure import build_disclosure
from prism_bench.errors import ErrorKind
from prism_bench.plan.evaluate import CriterionResult, PlanVerdict
from prism_bench.plan.expand import expand
from prism_bench.plan.model import QualificationPlan
from prism_bench.record import (
    ErrorInfo,
    ModuleIdentity,
    RunRecord,
    SemanticsCheck,
    SlowOpRecord,
    ToolIdentity,
)
from prism_bench.replication import replication_rows
from prism_bench.summary import (
    AttemptRow,
    CampaignRow,
    build_summary,
)

browser = test_browser_gate.browser

TESTS = Path(__file__).resolve().parents[1]
FIO_MIXED = TESTS / "fixtures" / "records" / "fio-mixed.json"
GATE_RECORDS = TESTS / "fixtures" / "gate-records"
SECOND = 10**9
SECTIONS = [
    ("criteria", "Plan criteria"),
    ("posix", "POSIX semantics by mount"),
    ("issues", "Issues and missing evidence"),
    ("evidence", "Evidence ledger"),
    ("backend", "prism bytes vs backend bytes"),
    ("provenance", "Reproduction and provenance"),
]
VERDICT = PlanVerdict(
    verdict="fail",
    results=[
        CriterionResult(
            job="write",
            cell={"ranks": 1},
            target="a",
            baseline_target=None,
            repeats=3,
            phase="write-1048576",
            metric="throughput_bps",
            aggregate="median",
            observed=9.5e9,
            op=">=",
            value=12,
            unit="GB/s",
            verdict="fail",
            reason=None,
        ),
        CriterionResult(
            job="write",
            cell={"ranks": 1},
            target="a",
            baseline_target=None,
            repeats=3,
            phase="write-1048576",
            metric="throughput_bps",
            aggregate="min",
            observed=None,
            op=">=",
            value=4,
            unit="GB/s",
            verdict="inconclusive",
            reason="degraded timing",
        ),
        CriterionResult(
            job="write",
            cell={"ranks": 4},
            target="a",
            baseline_target=None,
            repeats=3,
            phase="write-1048576",
            metric="throughput_bps",
            aggregate="median",
            observed=1.3e10,
            op=">=",
            value=12,
            unit="GB/s",
            verdict="pass",
            reason=None,
        ),
        CriterionResult(
            job="write",
            cell={},
            target="a",
            baseline_target=None,
            repeats=3,
            phase=None,
            metric="semantics",
            aggregate=None,
            observed=None,
            op=None,
            value=None,
            unit=None,
            verdict="fail",
            reason="promised property violated",
        ),
    ],
)


def run(
    minute: int,
    *,
    path: str = "/mnt/a",
    fs_type: str = "ext4",
    scenario: str = "data.write",
    nbytes: int = 0,
    ops: int = 10,
    name: str = "write-1048576",
    skew_bound_ns: int = 0,
    server_observed_bytes: int | None = None,
    durability: Literal["fsync", "close", "none"] | None = None,
    error: str | None = None,
) -> RunRecord:
    """Return a one-rank record whose phase moves `nbytes` and `ops` in one second,
    buffered under `durability` when given, or a failed record with message
    `error`."""
    phase = make_phase(
        [(0, SECOND, nbytes, ops)],
        name=name,
        skew_bound_ns=skew_bound_ns,
        server_observed_bytes=server_observed_bytes,
    )
    return make_record(
        phase,
        scenario=scenario,
        path=path,
        fs_type=fs_type,
        started_at=T0 + timedelta(minutes=minute),
        io_mode=None if durability is None else "buffered",
        durability=durability,
        status="ok" if error is None else "failed",
        error=None
        if error is None
        else ErrorInfo(kind=ErrorKind.IO_ERROR, message=error, rank=3),
    )


def ab_records() -> list[RunRecord]:
    """Three `data.write` repeats on `/mnt/a` (ext4) and on `/mnt/b` (xfs), the last
    on `/mnt/b` with degraded timing."""
    a = [run(i, nbytes=int(r)) for i, r in enumerate((9.5e9, 8.8e9, 10.1e9))]
    b = [
        run(3 + i, path="/mnt/b", fs_type="xfs", nbytes=int(r), skew_bound_ns=skew)
        for i, (r, skew) in enumerate([(4.75e9, 0), (4.4e9, 0), (5.05e9, 20_000_000)])
    ]
    return a + b


def md_records() -> list[RunRecord]:
    """`metadata.create` at 31,100 creates per second on `/mnt/a` and 24,000 on
    `/mnt/b`."""
    return [
        run(10, scenario="metadata.create", ops=31_100, name="create"),
        run(
            11,
            path="/mnt/b",
            fs_type="xfs",
            scenario="metadata.create",
            ops=24_000,
            name="create",
        ),
    ]


def slow_ops_record() -> RunRecord:
    """The `/mnt/b` create of `md_records` with three slow ops: a 5.12 s stall, a
    create that raised ESTALE after 2 ms, and one with no path."""
    record = md_records()[1]
    ops = [
        SlowOpRecord(
            rank=rank,
            op_index=index,
            latency_ns=ns,
            started_at=T0 + timedelta(seconds=1, microseconds=index),
            path=path,
            errno=errno,
        )
        for rank, index, ns, path, errno in [
            (0, 7, 5_120_000_000, "prism-run/rank-00000/f0000007", None),
            (1, 3, 2_000_000, "prism-run/rank-00001/f0000003", "ESTALE"),
            (1, 9, 400_000, None, None),
        ]
    ]
    phase = record.phases[0].model_copy(
        update={"slow_ops": ops, "errno_counts": {"ESTALE": 1}}
    )
    return record.model_copy(update={"phases": [phase]})


def fio_record() -> RunRecord:
    """A mixed fio section of 100,000 read and 25,000 write IOPS."""
    return RunRecord.model_validate_json(FIO_MIXED.read_text())


def backend_records() -> list[RunRecord]:
    """One fsynced write phase over 1.05 times its backend bytes and one at 1.05."""
    seen = 10 * SECOND
    return [
        run(m, nbytes=n, server_observed_bytes=seen, durability="fsync", name="peak")
        for m, n in [(20, 14 * SECOND), (21, 10_500_000_000)]
    ]


def not_ok_records() -> list[RunRecord]:
    """A run that failed on rank 3, and a skipped run that no single rank skipped."""
    error = ErrorInfo(
        kind=ErrorKind.MISSING_DEPENDENCY, message="no direct IO", rank=None
    )
    skipped = run(31).model_copy(update={"status": "skipped", "error": error})
    return [run(30, error="disk full"), skipped]


def missing_job() -> tuple[QualificationPlan, RunRecord]:
    """A plan of one `data.write` job run twice, and an ok record of the first
    repeat only."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "two-repeats",
            "intent": "One data.write job run twice.",
            "targets": {"a": "/mnt/a"},
            "defaults": {"repeat": 2},
            "jobs": [
                {"name": "w", "scenario": "data.write", "target": "a", "ranks": 1}
            ],
        }
    )
    first = expand(plan)[0].spec.job_id
    return plan, run(0, nbytes=SECOND).model_copy(update={"job_id": first})


def full() -> list[RunRecord]:
    """Records for every section, one of them failed, one skipped, and the mixed fio
    phase with degraded timing, so two phases carry caveats."""
    check = SemanticsCheck(
        property="excl_create", promised=True, checked=10, violations=0, example=None
    )
    md = [md_records()[0].model_copy(update={"semantics": [check]}), slow_ops_record()]
    fio = fio_record()
    degraded = fio.phases[0].model_copy(update={"timing_quality": "degraded"})
    fio = fio.model_copy(update={"phases": [degraded]})
    return [
        *ab_records(),
        *md,
        fio,
        *backend_records(),
        *not_ok_records(),
    ]


def decision(html: str) -> str:
    match = re.search(r'<section id="decision">.*?</section>', html)
    assert match
    return match[0]


def verdict(html: str) -> list[str]:
    """Return the verdict sentence of a page and the sentences under it."""
    match = re.search(r'<h1>([^<]*)</h1>((?:<p class="lede">[^<]*</p>)*)', html)
    assert match
    return [match[1], *re.findall(r'<p class="lede">([^<]*)</p>', match[2])]


GOLDENS: dict[str, tuple[Callable[[], str], list[str]]] = {
    "decision.html": (
        lambda: decision(page(full(), VERDICT)),
        [
            "qualification fail",
            (
                "The plan fails: 1 failed, 1 inconclusive, 1 passed of 3 criterion "
                "cells, built-in checks failed in 1 cell"
            ),
            "Critical: 1 record failed on ext4:/mnt/a; 1 plan criterion failed",
            'The <a href="explorer/index.html">run index</a>',
            "records finished ok<small>11 of 13 records, 2 failed or skipped",
            "records in cells with final findings<small>13 of 13 records",
            "records hold no kept defect<small>13 of 13 records",
            (
                '<p class="note">Nothing to judge: plan jobs have an ok record.</p>'
                '<p class="note">No campaign was given, so attempts that left no record, '
                "such as ones a later retry replaced, are not shown.</p>"
            ),
        ],
    ),
    "c2-criteria.html": (
        lambda: section(page(full(), VERDICT), "Plan criteria"),
        [
            "<td>9.50 GB/s</td><td>&gt;=</td><td>12.00 GB/s</td>",
            "<td>-</td><td>&gt;=</td><td>4.00 GB/s</td>",
            "✓ pass",
            "<td>promised property violated</td>",
        ],
    ),
    "issues.html": (
        lambda: section(page(full(), VERDICT), "Issues and missing evidence"),
        [
            "1 record failed on ext4:/mnt/a",
            "io_error on rank 3, disk full",
            'href="explorer/index.html"',
            'href="#evidence"',
            "1 phase had an op at least 100x p50 on xfs:/mnt/b",
            "Their min to max may not show how far a result moves between runs.",
        ],
    ),
    "c14-backend.html": (
        lambda: section(page(backend_records()), "prism bytes vs backend bytes"),
        ["14,000,000,000", "10,500,000,000"],
    ),
}


@pytest.mark.parametrize("name", list(GOLDENS))
def test_golden(name: str) -> None:
    render, expected = GOLDENS[name]
    assert render() + "\n" == read_golden(f"dashboard/{name}", expected)


def test_gate_count_example_is_the_timing_count_of_the_golden() -> None:
    """docs/dashboards.md gives the timing gate count of the decision golden's
    records as its example of a gate's count."""
    html = decision(page(full(), VERDICT))
    assert "timing good<small>9 of 11 phases, 2 degraded</small>" in html
    doc = (TESTS.parent / "docs" / "dashboards.md").read_text()
    assert "such as `9 of 11 phases, 2 degraded`." in doc


def test_verdict_example_is_the_sentence_of_the_decision_golden() -> None:
    """docs/dashboards.md gives the verdict sentence of the decision golden as
    its example of a plan verdict."""
    sentence = (
        "The plan fails: 1 failed, 1 inconclusive, 1 passed of 3 criterion cells, "
        "built-in checks failed in 1 cell"
    )
    assert verdict(decision(page(full(), VERDICT)))[0] == sentence
    doc = (TESTS.parent / "docs" / "dashboards.md").read_text()
    assert f"`{sentence}`" in doc


def test_gate_counts_name_their_items(tmp_path: Path) -> None:
    """Two reads of one cell, one with op errors, reported with --out. The evidence page
    and the graphs page's controls line name what each gate counts, and csv/gates.csv
    has a unit column."""
    records = tmp_path / "records"
    records.mkdir()
    paths = []
    for r in two_reads():
        path = records / f"{r.run_id}.json"
        path.write_text(r.model_dump_json(by_alias=True))
        paths.append(str(path))
    out = tmp_path / "out"
    assert main(["report", *paths, "--out", str(out)]) == 0

    gate_section = decision((out / "evidence.html").read_text())
    assert (
        '<p class="note">Nothing to judge: plan jobs have an ok record, POSIX checks '
        "finished in time.</p>" in gate_section
    )
    assert (
        "ops finished without errors<small>1 of 2 phases, "
        "1 with ops that raised</small>" in gate_section
    )
    assert (
        "at least 3 repeats<small>0 of 1 cell, 1 with fewer repeats</small>"
        in gate_section
    )
    assert "records finished ok<small>2 of 2 records</small>" in gate_section
    assert view(out)["overview"]["controls"] == (
        "Harness controls: selftest.sleep on 0 of 1 systems · timing good 2 of 2 "
        "phases · ranks kept pace 2 of 2 phases"
    )
    assert (out / "csv" / "gates.csv").read_text().splitlines()[0] == (
        "tier,gate,state,passed,total,unit,detail"
    )


def test_page_contract() -> None:
    """One document with one style, main, and script, no external reference,
    every link to an id on the page, the run index, or a job page, and the sections in
    order."""
    html = page(full(), VERDICT)
    assert html.startswith('<!doctype html><html lang="en"><head>')
    assert html.endswith("</script></body></html>\n")
    counts = [html.count(t) for t in ("<style>", "<main>", "<script>", "</script>")]
    assert counts == [1, 1, 1, 1]
    assert [s for s in ("src=", "http", "xmlns", "url(") if s in html] == []
    ids = set(re.findall(r' id="([^"]+)"', html))
    links = re.findall(r'href="([^"]*)"', html)
    assert "explorer/index.html" in links
    outside = [
        h
        for h in links
        if h != "explorer/index.html" and not h.startswith("explorer/job.html?rid=")
    ]
    assert [h for h in outside if not h.startswith("#") or h[1:] not in ids] == []
    found = re.findall(r'<section id="([^"]+)"><h2>(.*?)</h2>', html)
    assert found == SECTIONS
    nav = re.findall(r'<a href="([^"]+)">([^<]*)</a>', html.split("</nav>")[0])
    assert nav == [
        ("explorer/index.html", "Run index"),
        ("#decision", "Decision"),
        ("#criteria", "Criteria"),
        ("#posix", "POSIX"),
        ("#issues", "Issues"),
        ("#evidence", "Evidence"),
        ("#backend", "Backend"),
        ("#provenance", "Provenance"),
    ]


def profiled(minute: int, scenario: str, **params: object) -> RunRecord:
    """Return the record `run(minute)` of `scenario` with `params`."""
    return run(minute, scenario=scenario).model_copy(update={"params": params})


def cloned(minute: int) -> RunRecord:
    """Return a `workflow.git_clone` record on hosts h0 and h1, whose nodes found
    git at two paths, and `sh` not at all on h0 and unreadable at /bin/sh on h1."""
    phase = make_phase([(n, SECOND, SECOND, 1) for n in range(2)], name="clone")
    r = make_record(
        phase, scenario="workflow.git_clone", started_at=T0 + timedelta(minutes=minute)
    )
    lost = ToolIdentity(name="sh", error="not found on PATH")
    locked = ToolIdentity(name="sh", path="/bin/sh", error="permission denied")
    at = [GIT_2_43.model_copy(update={"path": p}) for p in ("/usr/bin/git", "/opt/git")]
    return with_tools(r, [at[0], lost], [at[1], locked])


def test_evidence_section_order() -> None:
    """The sections follow `SECTION_ORDER`: the agent answers and the lead map
    before the ledger, the disclosure after the provenance, and the inputs
    last. The top bar links the drawn sections it has a word for, and the
    Sections menu every drawn section by its title."""
    assert [anchor for anchor, *_ in SECTION_ORDER] == [
        "criteria",
        "loop",
        "posix",
        "hazards",
        "xchecks",
        "survivorship",
        "replication",
        "issues",
        "scaling",
        "leadmap",
        "evidence",
        "tools",
        "clients",
        "backend",
        "provenance",
        "disclosure",
        "inputs",
    ]
    sweeps = [x for _, sweep in systems(1, 4) for x in sweep]
    records = [
        *full(),
        *(r for r, _ in sweeps),
        profiled(40, "agent.tools", mix="bash-only@1"),
        cloned(41),
    ]
    summary = build_summary(
        records, verdict=VERDICT, raws={r.run_id: docs for r, docs in sweeps}
    )
    html = render_evidence(summary, build_disclosure(records))
    assert re.findall(r'<section id="([^"]+)">', html) == [
        "decision",
        "criteria",
        "posix",
        "issues",
        "scaling",
        "leadmap",
        "evidence",
        "tools",
        "backend",
        "provenance",
        "disclosure",
        "inputs",
    ]
    bar, menu = html.split("</nav>")[0], html.split("</nav>")[1].split("</header>")[0]
    assert re.findall(r'<a href="([^"]+)">([^<]*)</a>', bar) == [
        ("explorer/index.html", "Run index"),
        ("#decision", "Decision"),
        ("#criteria", "Criteria"),
        ("#posix", "POSIX"),
        ("#issues", "Issues"),
        ("#scaling", "Capacity"),
        ("#evidence", "Evidence"),
        ("#backend", "Backend"),
        ("#provenance", "Provenance"),
        ("#disclosure", "Disclosure"),
    ]
    assert re.findall(r'<a href="#[^"]+">([^<]*)</a>', menu) == [
        "Decision",
        "Plan criteria",
        "POSIX semantics by mount",
        "Issues and missing evidence",
        "Agent capacity",
        "Lead map",
        "Evidence ledger",
        "Tool identity",
        "prism bytes vs backend bytes",
        "Reproduction and provenance",
        "Disclosure",
        "Inputs",
    ]


def test_storage_cost_uses_the_step_median_of_each_episode() -> None:
    """When two steady episodes have different step medians, the evidence
    page's Agent capacity table shows the shared p50, node-local p50, and cost
    for each episode. Plain `steady` keeps its own row and values."""
    runs = Runs()
    found = runs.shared(1) + runs.local(1)
    for _ in range(3):
        found += [
            runs.episodes(
                COST_NFS,
                1,
                [(20_000_000, 40_000_000, 6000), (30_000_000, 60_000_000, 6000)],
                7000,
            ),
            runs.episodes(
                COST_XFS,
                1,
                [(2_000_000, 4_000_000, 1000), (5_000_000, 9_000_000, 1000)],
                60000,
            ),
        ]
    html = section(render_evidence(agent_summary(found)), "Agent capacity")
    rows = [
        row.split("</td><td>") for row in re.findall(r"<tr><td>(.*?)</td></tr>", html)
    ]
    assert {r[3]: r[6:9] for r in rows} == {
        "steady": ["19.8 ms", "1.52 ms", "+18.3 ms [+17.3 ms, +20.2 ms]"],
        "steady-0": ["20.0 ms", "2.00 ms", "+18.0 ms [+18.0 ms, +18.0 ms]"],
        "steady-1": ["30.0 ms", "5.00 ms", "+25.0 ms [+25.0 ms, +25.0 ms]"],
    }


def test_storage_cost_keeps_episodes_with_a_phase_role() -> None:
    """Shared phases marked victim still have a p50 in each episode's cost row.
    The plain steady phases have no role and keep their own cost row."""
    runs = Runs()
    found = runs.shared(1) + runs.local(1)
    for _ in range(3):
        record, raw = runs.episodes(
            COST_NFS,
            1,
            [(20_000_000, 40_000_000, 6000), (30_000_000, 60_000_000, 6000)],
            7000,
        )
        phases = [
            phase.model_copy(update={"role": "victim"}) for phase in record.phases
        ]
        found += [
            (record.model_copy(update={"phases": phases}), raw),
            runs.episodes(
                COST_XFS,
                1,
                [(2_000_000, 4_000_000, 1000), (5_000_000, 9_000_000, 1000)],
                60000,
            ),
        ]
    html = section(render_evidence(agent_summary(found)), "Agent capacity")
    rows = [
        row.split("</td><td>") for row in re.findall(r"<tr><td>(.*?)</td></tr>", html)
    ]
    assert {r[3]: r[6:9] for r in rows} == {
        "steady": ["19.8 ms", "1.52 ms", "+18.3 ms [+17.3 ms, +20.2 ms]"],
        "steady-0": ["20.0 ms", "2.00 ms", "+18.0 ms [+18.0 ms, +18.0 ms]"],
        "steady-1": ["30.0 ms", "5.00 ms", "+25.0 ms [+25.0 ms, +25.0 ms]"],
    }


def test_agent_capacity_section() -> None:
    """The Agent capacity section lists each run's capacity lines in the run
    page's order, one run after another, then one row per `agent_cost` row."""
    runs = Runs()
    a = runs.shared(1, 128) + runs.local(1, 128)
    b = runs.shared(1)
    names = {r.run_id: "A" for r, _ in a} | {r.run_id: "B" for r, _ in b}
    html = section(render_evidence(agent_summary(a + b, names)), "Agent capacity")
    unpaired = (
        f"agent.session: difference of B {SHARED} from node-local at 1 agents/node: "
        "no node-local cell in this run; run the same job on node-local disk on "
        "1 node at 1 rank per node and 1 agents_per_rank, as "
        "examples/plans/agents-per-node.yaml does"
    )
    in_a = [
        "agent.session: "
        + line.replace(SHARED, f"A {SHARED}").replace(LOCAL, f"A {LOCAL}")
        for line in CAPACITY_LINES
    ]
    assert re.findall(r"<li>([^<]*)</li>", html) == [*in_a, unpaired]
    assert re.findall(r"<th>([^<]*)</th>", html) == [
        "scenario",
        "shared",
        "node-local",
        "phase",
        "placement",
        "agents/rank",
        "shared p50",
        "node-local p50",
        "difference p50 [low, high]",
        "difference p99",
        "share",
        "local verdict",
        "state",
        "confounds",
    ]
    rows = re.findall(r"<tr><td>(.*?)</td></tr>", html)
    assert [row.split("</td><td>") for row in rows] == [
        [
            "agent.session",
            f"A {SHARED}",
            f"A {LOCAL}",
            "steady",
            "1r·1n",
            "1",
            "19.8 ms",
            "1.52 ms",
            "+18.3 ms [+17.3 ms, +20.2 ms]",
            "+78.6 ms",
            "92.3%",
            "pass",
            "paired",
            "-",
        ],
        [
            "agent.session",
            f"A {SHARED}",
            f"A {LOCAL}",
            "steady",
            "1r·1n",
            "128",
            "37.4 ms",
            "5.60 ms",
            "+31.8 ms [+30.4 ms, +32.7 ms]",
            "-122 ms",
            "85%",
            "fail",
            "paired",
            "-",
        ],
        ["agent.session", f"B {SHARED}", "-", "steady", "1r·1n", "1", "19.8 ms"]
        + ["-"] * 5
        + ["unpaired", "-"],
    ]


def test_agent_capacity_table_names_a_pairs_confounds() -> None:
    """The shared repeats ran git 2.43 and the node-local ones git 2.39, so the
    pair's state stays `paired` and its row names the tool binaries as its
    confound, as the cost line above it does."""
    runs = Runs()
    found = [(with_tools(r, [GIT_2_43]), d) for r, d in runs.shared(1)]
    found += [(with_tools(r, [GIT_2_39]), d) for r, d in runs.local(1)]
    html = section(render_evidence(agent_summary(found)), "Agent capacity")
    [row] = re.findall(r"<tr><td>(.*?)</td></tr>", html)
    assert row.split("</td><td>")[-2:] == [
        "paired",
        "tools_digest differs: 5e6d2d8042d22b50 vs 8a6d22231f153cfc",
    ]


def test_agent_capacity_without_a_sweep_or_a_cost() -> None:
    """A shared cell that no sweep holds, here 2 ranks on 1 node with no step
    p50, still draws the section with its cost row, every empty value `-`, and
    a node-local sweep alone draws its lines without a table."""
    runs = Runs()
    found = [
        runs.steady(SHARED, 1, None, 30_000_000, 6000, 7000, hosts=(0, 0))
        for _ in range(3)
    ]
    html = section(render_evidence(agent_summary(found)), "Agent capacity")
    assert re.findall(r"<li>([^<]*)</li>", html) == [
        (
            f"agent.session: difference of {SHARED} from node-local at "
            "1 agents_per_rank on 2 ranks and 1 node: no node-local cell in this run; "
            "run the same job on node-local disk on 1 node at 2 ranks per node and "
            "1 agents_per_rank, "
            "as examples/plans/agents-per-node.yaml does"
        )
    ]
    assert re.findall(r"<td>([^<]*)</td>", html) == [
        "agent.session",
        SHARED,
        "-",
        "steady",
        "2r·1n",
        "1",
        *["-"] * 6,
        "unpaired",
        "-",
    ]
    html = section(
        render_evidence(agent_summary(Runs().local(1, 128))), "Agent capacity"
    )
    assert [x.split(": ")[1] for x in re.findall(r"<li>([^<]*)</li>", html)] == [
        "held on xfs:/tmp",
        "slowdown rule",
    ]
    assert "<table>" not in html


def test_loop_section() -> None:
    """A plan whose criteria name planes draws the loop answer after the
    criteria, linked from the top bar: the answer line, then the rows of the
    text report's loop answer with the verdict as a badge beside its reason.
    Without planes there is no loop section."""
    html = render_evidence(loop_report()[0])
    assert re.findall(r'<section id="([^"]+)">', html)[:3] == [
        "decision",
        "criteria",
        "loop",
    ]
    assert '<a href="#loop">Loop</a>' in html.split("</nav>")[0]
    body = section(html, "Loop answer")
    assert re.findall(r'<p class="note">([^<]*)</p>', body) == [
        (
            "Loop answer: fail (every requirement must hold; no time is summed across "
            "planes; each requirement was measured by its own job, so contention "
            "between planes was not measured)."
        )
    ]
    rows = re.findall(r"<tr><td>(.*?)</td></tr>", body)
    unknown = '<span class="badge inconclusive">? inconclusive</span>'
    passed = '<span class="badge pass">✓ pass</span>'
    cells = [row.split("</td><td>") for row in rows]
    assert [cells[0], cells[3]] == [
        [
            "workspace",
            "agent.session steady latency.p99_ns &lt;= 1.50x to local",
            "-",
            "-",
            unknown,
            "missing record",
        ],
        [
            "record",
            "coord.append append latency.p99_ns &lt;= 10.0 ms",
            "-",
            "1.00 ms",
            passed,
            "-",
        ],
    ]
    assert len(rows) == 9
    assert 'id="loop"' not in render_evidence(loop_report(planes=False)[0])


def test_lead_map_section() -> None:
    """Each `lead_map` row gives its head line and held line, a table with a
    row per level, each system's median and min to max, `-` for a system
    without a cell there, and the margin as the text report words it, then its
    text."""
    sweeps = [x for _, sweep in systems(1, 4) for x in sweep]
    summary = build_summary(
        [r for r, _ in sweeps], raws={r.run_id: docs for r, docs in sweeps}
    )
    html = section(render_evidence(summary), "Lead map")
    p50 = (
        "lead map: agent.session steady, step p50 at the same agents per node "
        "(lower leads)"
    )
    held = (
        "held: closed-loop synthetic step · think 0 · 1,000 files · 16 MiB · "
        "private · peer reads 0 · 1 rank/node"
    )
    first = html.split("</table>")[0]
    assert re.findall(r"<p>([^<]*)</p>", first) == [p50, held]
    assert re.findall(r"<th>([^<]*)</th>", first) == [
        "agents/node",
        "lustre:/mnt/lustre",
        "nfs4:/mnt/shared",
        "lead",
    ]
    assert [
        re.findall(r"<td>([^<]*)</td>", tr)
        for tr in re.findall(r"<tbody>(.*)</tbody>", first)[0].split("</tr>")[:-1]
    ] == [
        [
            "1",
            "12.4 ms (11.5 ms to 13.4 ms)",
            "19.8 ms (18.9 ms to 21.7 ms)",
            "lustre:/mnt/lustre leads (stands: 1.6x, margin 1.25x)",
        ],
        [
            "4",
            "16.1 ms (15.1 ms to 20.1 ms)",
            "19.1 ms (18.0 ms to 19.2 ms)",
            "no lead: the min-max ranges overlap",
        ],
    ]
    rate_head = (
        "lead map: agent.session steady, steps/s per node at the same agents per "
        "node (higher leads)"
    )
    found = re.findall(r"<p>([^<]*)</p>", html)
    assert found[2:4] == [
        "lower step p50: lustre:/mnt/lustre at 1, tie at 4 agents/node",
        rate_head,
    ]
    assert found[-1] == "higher steps/s per node: tie at 1 to 4 agents/node"
    rate = html.split("</table>")[1]
    assert re.findall(r"<td>([^<]*)</td>", rate)[:3] == [
        "1",
        "1000.0 steps/s (1000.0 steps/s to 1000.0 steps/s)",
        "1000.0 steps/s (1000.0 steps/s to 1000.0 steps/s)",
    ]
    (_, lustre), (_, nfs) = systems(1, 4)
    one = lustre + nfs[:3]
    summary = build_summary([r for r, _ in one], raws={r.run_id: d for r, d in one})
    html = section(render_evidence(summary), "Lead map").split("</table>")[0]
    assert re.findall(r"<td>([^<]*)</td>", html)[4:] == [
        "4",
        "16.1 ms (15.1 ms to 20.1 ms)",
        "-",
        "no lead: one system",
    ]


def test_lead_map_section_of_a_nodes_sweep() -> None:
    """A nodes sweep's table heads its levels `nodes`."""
    runs = Runs()
    found = []
    for fs_type, p50s in ((LUSTRE, LUSTRE_P50), (NFS, NFS_P50)):
        found += lead_level(runs, fs_type, 4, p50s[1])
        found += lead_level(runs, fs_type, 4, p50s[8], hosts=(0, 1))
    summary = build_summary([r for r, _ in found], raws={r.run_id: d for r, d in found})
    tables = section(render_evidence(summary), "Lead map").split("</table>")
    assert [re.findall(r"<th>([^<]*)</th>", t)[:1] for t in tables] == [
        ["agents/node"],
        ["agents/node"],
        ["nodes"],
        ["nodes"],
        [],
    ]


def test_inputs_section() -> None:
    """One row per profile that the records' params name, sorted by name and
    named once: its kind, each source at its revision with its license, or
    `not installed in this build`. A built-in value or an unset param names no
    profile, so records that name none draw no Inputs section."""
    records = [
        profiled(0, "agent.session", tree_profile="env-venv@1", think_profile=None),
        profiled(1, "agent.tools", mix="nope@1", tree_profile="repo-medium@1"),
        profiled(2, "agent.tools", mix="nope@1", think_profile="public-openhands@1"),
        profiled(3, "swarm.eventlog", record_sizes="swe-agent-steps@1"),
    ]
    html = section(page(records), "Inputs")
    rows = re.findall(r"<tr><td>(.*?)</td></tr>", html)
    assert [row.split("</td><td>") for row in rows] == [
        [
            "env-venv@1",
            "tree",
            (
                "pip at 24.3.1, mpmath at 1.3.0, pytest at 8.3.4, iniconfig at "
                "2.0.0, packaging at 24.2, pluggy at 1.5.0"
            ),
            "MIT, BSD-3-Clause, MIT, MIT, Apache-2.0 OR BSD-2-Clause, MIT",
        ],
        ["nope@1", "mix", "not installed in this build", "-"],
        [
            "public-openhands@1",
            "think",
            "OpenHands Feedback Dataset at facf4560",
            "MIT",
        ],
        ["repo-medium@1", "tree", "SymPy at a1e6fd39", "BSD-3-Clause"],
        [
            "swe-agent-steps@1",
            "record",
            "SWE-agent-trajectories at 68195a14",
            "CC-BY-4.0",
        ],
    ]
    builtin = [
        profiled(0, "agent.session", tree_profile="flat", think_profile=None),
        profiled(1, "swarm.eventlog", record_sizes="lognormal"),
    ]
    assert 'id="inputs"' not in page(builtin)


def test_tools_section() -> None:
    """A row per `tools` row: its target, tool, version, path, sha256 in 12 hex
    digits, hosts, and `tools_digest` in 8, `-` for a fact the node could not
    read. Records that identified no tool draw no Tool identity section."""
    html = section(page([cloned(0)]), "Tool identity")
    rows = re.findall(r"<tr><td>(.*?)</td></tr>", html)
    git = ["git", "git version 2.43.0"]
    assert [row.split("</td><td>") for row in rows] == [
        ["ext4:/mnt/fixture", *git, "/opt/git", "aaaaaaaaaaaa", "1", "db445935"],
        ["ext4:/mnt/fixture", *git, "/usr/bin/git", "aaaaaaaaaaaa", "1", "db445935"],
        ["ext4:/mnt/fixture", "libc", "glibc 2.34", "-", "-", "2", "db445935"],
        ["ext4:/mnt/fixture", "sh", "-", "-", "-", "1", "db445935"],
        ["ext4:/mnt/fixture", "sh", "-", "/bin/sh", "-", "1", "db445935"],
    ]
    assert 'id="tools"' not in page([run(0)])


def test_clients_section() -> None:
    """A row per `clients` row: its target, kernel, each module with its version
    and srcversion, and its hosts, `-` for a file the node could not read and for
    a target whose client uses no module, the modules by name. Nodes h1 and h2 ran
    one client, so its row counts 2 hosts. Records without `modules` draw no
    Client identity section."""
    phase = make_phase([(n, SECOND, SECOND, 1) for n in range(3)])
    nfs = make_record(phase, fs_type="nfs4", started_at=T0)
    old = {"nfs": ModuleIdentity(version="1.2.0", srcversion=None)}
    sunrpc = ModuleIdentity(version=None, srcversion="BBB")
    builtin = {"sunrpc": ModuleIdentity(version=None, srcversion=None), **old}
    shown: list[dict[str, Any]] = [
        {"kernel": "6.8.0-1", "modules": {"sunrpc": sunrpc, **old}},
        {"kernel": None, "modules": builtin},
        {"kernel": None, "modules": builtin},
    ]
    facts = [
        f.model_copy(update=u) for f, u in zip(nfs.node_facts or [], shown, strict=True)
    ]
    local = run(1, path="/mnt/b")
    local_facts = [f.model_copy(update={"modules": {}}) for f in local.node_facts or []]
    html = section(
        page(
            [
                nfs.model_copy(update={"node_facts": facts}),
                local.model_copy(update={"node_facts": local_facts}),
            ]
        ),
        "Client identity",
    )
    rows = re.findall(r"<tr><td>(.*?)</td></tr>", html)
    assert [row.split("</td><td>") for row in rows] == [
        ["ext4:/mnt/b", "6.8.0-1", "-", "1"],
        ["nfs4:/mnt/fixture", "-", "nfs 1.2.0, -; sunrpc -, -", "2"],
        ["nfs4:/mnt/fixture", "6.8.0-1", "nfs 1.2.0, -; sunrpc -, BBB", "1"],
    ]
    assert 'id="clients"' not in page([run(0)])


@pytest.mark.parametrize(
    ("repeats", "failed", "stamp"),
    [
        (
            1,
            0,
            (
                "first pass",
                (
                    "Some workloads ran fewer than 3 times, so their min to max may "
                    "not show how far a result moves between runs."
                ),
            ),
        ),
        (
            3,
            0,
            (
                "repeatable",
                (
                    "Every workload ran at least 3 times, so each min to max shows how "
                    "far a result moves between runs."
                ),
            ),
        ),
        (
            1,
            1,
            (
                "incomplete",
                (
                    "A record failed, was skipped, ended without final findings, or "
                    "holds a kept defect. The Execution gates say which."
                ),
            ),
        ),
    ],
    ids=["first-pass", "repeatable", "incomplete"],
)
def test_evidence_class_holds_for_one_target(
    repeats: int, failed: int, stamp: tuple[str, str]
) -> None:
    """The evidence class of a report of one target says what its repeats show, or
    that a record failed, and names no second target."""
    records = [run(i, nbytes=SECOND) for i in range(repeats)]
    records += [run(repeats + i, error="disk full") for i in range(failed)]
    html = page(records)
    found = re.search(
        r"<small>Evidence class</small><b>([^<]*)</b><p>([^<]*)</p>", html
    )
    assert found is not None
    assert found.groups() == stamp


def test_untrusted_strings_escaped() -> None:
    """Record strings reach the page with `<`, `>`, `&`, and both quotes escaped,
    in table cells and the ledger."""
    path = "/mnt/<script>'x'\"y\"</script>"
    html = page(
        [
            run(0, path=path, nbytes=SECOND),
            run(1, path=path, error='a "b" & c'),
            run(2, scenario="w<1>"),
        ]
    )
    escaped = "/mnt/&lt;script&gt;&#x27;x&#x27;&quot;y&quot;&lt;/script&gt;"
    assert escaped in section(html, "Evidence ledger")
    assert "w&lt;1&gt;" in section(html, "Evidence ledger")
    assert "a &quot;b&quot; &amp; c" in section(html, "Evidence ledger")
    assert "'x'" not in html and "<1>" not in html
    assert html.count("<script") == 1


def test_sections_drawn() -> None:
    """A section with no data is left out: no plan, no check, and no backend bytes
    here, so the verdict says that no criteria were judged."""
    html = page([*md_records(), fio_record(), run(30, error="disk full")])
    titles = re.findall(r'<section id="[^"]+"><h2>(.*?)</h2>', html)
    assert titles == [
        "Issues and missing evidence",
        "Evidence ledger",
        "Reproduction and provenance",
    ]
    assert verdict(html)[0] == "No plan, so no criteria were judged"


def test_no_records() -> None:
    """A report of a directory with no record draws the decision section, which
    says so, an empty issues register, and the provenance with its rebuild
    command, and nothing that needs a run."""
    html = page([])
    sections = re.findall(r'<section id="([^"]+)">', html)
    assert sections == ["decision", "issues", "provenance"]
    assert "<b>incomplete</b>" in html
    assert (
        "<pre>prism report RECORDS... [--plan PLAN] [--label TARGET=NAME]... "
        "--out DIR\n"
    ) in html


def test_one_trailing_part_suffices() -> None:
    """Two long labels that differ in their last path part print with that part
    alone."""
    labels = [f"nfs4:/export/scratch/shared/{p}" for p in ("a", "b")]
    assert short_names({label: [label] for label in labels}) == {
        labels[0]: "nfs4:…/a",
        labels[1]: "nfs4:…/b",
    }


def test_ledger() -> None:
    """One ledger row per record, with its status, a failed run's error, an ok
    run's first phase and its ranks behind toggles, and the filter controls
    hidden until the script shows them."""
    first = run(0, nbytes=SECOND).model_copy(update={"job_id": "j1", "run_id": "old"})
    retry = run(1, nbytes=2 * SECOND).model_copy(
        update={"job_id": "j1", "run_id": "data.write-20261001T130000Z-00000000"}
    )
    html = section(page([first, retry, run(2, error="disk full")]), "Evidence ledger")
    assert re.findall(r'<tr class="run" data-status="(\w+)"', html) == [
        "superseded",
        "ok",
        "failed",
    ]
    assert (
        '<a href="explorer/job.html?rid=data.write-20261001T130000Z-00000000">'
        "data.write-20261001T130000Z-00000000</a>"
    ) in html
    assert "<br><small>no job page: run id not in the new_run_id form</small>" in html
    assert '<span class="err">io_error: disk full</span>' in html
    assert "<summary>write-1048576 2.00 GB/s, p50 100 ms</summary>" in html
    assert "<summary>1 ranks</summary>" in html
    assert '<div class="filters" id="ledger-f" hidden>' in html


@pytest.mark.integration
def test_a_copied_link_keeps_the_ledger_filter(
    browser: Browser, tmp_path: Path
) -> None:
    """Typing EXT4 and picking ok update the URL in turn, and reopening it shows
    the same filter and rows. A query with a space, plus, and ampersand reopens
    on the failed row. Clearing the text keeps the status alone in the URL, and
    reopening that URL shows the failed row. Clearing the status too keeps the
    anchor. An unknown status selects the first option and shows every row."""
    evidence = tmp_path / "evidence.html"
    evidence.write_text(
        page([*ab_records(), run(9, path="/mnt/c d+e&f", error="disk full")])
    )
    rows = (
        "(() => { return [...document.querySelectorAll('#ledger tr.run:not([hidden])')]"
        ".map(tr => [tr.cells[0].textContent, tr.cells[2].textContent]); })()"
    )
    ok_ext4 = [["ok", "ext4:/mnt/a"], ["ok", "ext4:/mnt/a"], ["ok", "ext4:/mnt/a"]]

    browser.open(file_url(evidence, "#evidence"))
    assert browser.errors == []
    browser.eval(
        "(() => {"
        "const q = document.getElementById('ledger-q');"
        "q.value = 'EXT4'; q.dispatchEvent(new Event('input'));"
        "})()"
    )
    assert browser.eval("(() => { return location.search + location.hash; })()") == (
        "?q=EXT4#evidence"
    )
    browser.eval(
        "(() => {"
        "const st = document.getElementById('ledger-s');"
        "st.value = 'ok'; st.dispatchEvent(new Event('change'));"
        "})()"
    )
    assert browser.eval("(() => { return location.search + location.hash; })()") == (
        "?q=EXT4&status=ok#evidence"
    )
    assert browser.eval(rows) == ok_ext4

    copied = browser.eval("(() => { return location.href; })()")
    browser.open("about:blank")
    assert browser.errors == []
    browser.open(copied)
    assert browser.errors == []
    assert browser.eval(
        "(() => { return [document.getElementById('ledger-q').value,"
        "document.getElementById('ledger-s').value]; })()"
    ) == ["EXT4", "ok"]
    assert browser.eval(rows) == ok_ext4

    browser.eval(
        "(() => {"
        "const q = document.getElementById('ledger-q');"
        "const st = document.getElementById('ledger-s');"
        "q.value = 'c d+e&f'; q.dispatchEvent(new Event('input'));"
        "st.value = 'failed'; st.dispatchEvent(new Event('change'));"
        "})()"
    )
    assert browser.eval("(() => { return location.search + location.hash; })()") == (
        "?q=c+d%2Be%26f&status=failed#evidence"
    )
    copied = browser.eval("(() => { return location.href; })()")
    browser.open("about:blank")
    assert browser.errors == []
    browser.open(copied)
    assert browser.errors == []
    assert browser.eval(
        "(() => { return [document.getElementById('ledger-q').value,"
        "document.getElementById('ledger-s').value]; })()"
    ) == ["c d+e&f", "failed"]
    assert browser.eval(rows) == [["failed", "ext4:/mnt/c d+e&f"]]

    browser.eval(
        "(() => {"
        "const q = document.getElementById('ledger-q');"
        "q.value = ''; q.dispatchEvent(new Event('input'));"
        "})()"
    )
    assert browser.eval("(() => { return location.search + location.hash; })()") == (
        "?status=failed#evidence"
    )
    copied = browser.eval("(() => { return location.href; })()")
    browser.open("about:blank")
    assert browser.errors == []
    browser.open(copied)
    assert browser.errors == []
    assert browser.eval(
        "(() => { return [document.getElementById('ledger-q').value,"
        "document.getElementById('ledger-s').value]; })()"
    ) == ["", "failed"]
    assert browser.eval(rows) == [["failed", "ext4:/mnt/c d+e&f"]]

    browser.eval(
        "(() => {"
        "const st = document.getElementById('ledger-s');"
        "st.value = ''; st.dispatchEvent(new Event('change'));"
        "})()"
    )
    assert browser.eval("(() => { return location.href; })()") == file_url(
        evidence, "#evidence"
    )
    assert len(browser.eval(rows)) == 7

    browser.open("about:blank")
    assert browser.errors == []
    browser.open(file_url(evidence, "?status=bogus"))
    assert browser.errors == []
    assert (
        browser.eval("(() => { return document.getElementById('ledger-s').value; })()")
        == ""
    )
    assert browser.eval("document.getElementById('ledger-s').selectedIndex") == 0
    assert len(browser.eval(rows)) == 7


@pytest.mark.integration
def test_clearing_the_ledger_filter_keeps_a_path_that_starts_with_two_slashes(
    browser: Browser, tmp_path: Path
) -> None:
    """Clearing the text filter keeps both leading slashes and the anchor."""
    (tmp_path / "evidence.html").write_text(
        page([*ab_records(), run(9, path="/mnt/c d+e&f", error="disk full")])
    )
    handler = functools.partial(test_browser_gate.Quiet, directory=str(tmp_path))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        try:
            browser.open("about:blank")
            browser.open(f"http://127.0.0.1:{port}//evidence.html?q=EXT4#evidence")
            assert browser.errors == []
            assert browser.eval("document.getElementById('ledger-q').value") == "EXT4"
            browser.eval(
                "(() => {"
                "const q = document.getElementById('ledger-q');"
                "q.value = ''; q.dispatchEvent(new Event('input'));"
                "})()"
            )
            assert browser.eval("location.href") == (
                f"http://127.0.0.1:{port}//evidence.html#evidence"
            )
            assert browser.errors == []
        finally:
            server.shutdown()


def test_ledger_labels_fio_top_bin() -> None:
    record = RunRecord.model_validate(fio_top_bin_doc())
    ledger = section(page([record]), "Evidence ledger")
    assert "<td>at least 17.0 s</td><td>at least 17.0 s</td>" in ledger


def test_ledger_marks_an_unfinished_teardown() -> None:
    """The ledger outcome of a record whose `teardown` is `pending` or `failed`
    ends in that state, and a record with `teardown` `done` or null has none."""
    records = [
        run(minute, nbytes=SECOND).model_copy(
            update={"job_id": f"j{minute}", "teardown": teardown}
        )
        for minute, teardown in enumerate(["done", "pending", None])
    ]
    failed = run(3, error="disk full").model_copy(update={"teardown": "failed"})
    html = section(page([*records, failed]), "Evidence ledger")
    assert re.findall(r"<small>teardown \w+</small></td></tr>", html) == [
        "<small>teardown pending</small></td></tr>",
        "<small>teardown failed</small></td></tr>",
    ]
    assert (
        '<span class="err">io_error: disk full</span><br><small>teardown failed</small>'
        in html
    )


@pytest.mark.parametrize(
    ("nodes", "world_size", "cell"),
    [
        pytest.param(2, 8, "2 nodes × 4 ranks/node (8 total)", id="two-nodes-of-four"),
        pytest.param(1, 1, "1 node × 1 rank/node (1 total)", id="one-rank"),
        pytest.param(
            1200, 2400, "1,200 nodes × 2 ranks/node (2,400 total)", id="thousands"
        ),
        pytest.param(2, 3, "2 nodes, 3 ranks", id="uneven"),
        pytest.param(0, 1, "0 nodes, 1 rank", id="no-nodes"),
    ],
)
def test_ledger_names_nodes_ranks_per_node_and_total(
    nodes: int, world_size: int, cell: str
) -> None:
    """The ledger's placement column gives a record's nodes, ranks per node, and total
    ranks, with singular words for a count of 1. With an uneven split or no nodes, it
    gives the nodes and total ranks with no product sign."""
    record = run(0)
    record = record.model_copy(
        update={
            "ranks": record.ranks.model_copy(
                update={"num_nodes": nodes, "world_size": world_size}
            )
        }
    )
    html = section(page([record]), "Evidence ledger")
    assert re.findall(
        r'<tr class="run"[^>]*>(?:<td>(?:(?!</td>).)*</td>){3}<td>([^<]*)</td>', html
    ) == [cell]
    head = html.split('<table id="ledger"><thead>', 1)[1].split("</thead>", 1)[0]
    assert re.findall(r"<th>([^<]*)</th>", head) == [
        "status",
        "workload and run id",
        "target",
        "placement",
        "repeat",
        "started (UTC)",
        "wall",
        "outcome",
    ]


def test_each_records_checks_name_benchmark_cell_and_record() -> None:
    """Each row of "Each record's checks" names its benchmark, its cell, the run
    id of its record, and its node count, so the promised `fcntl_exclusion` checks
    of a coord.lock and a swarm.sqlite record tell apart."""
    local = GATE_RECORDS / "local" / "coord.lock-20261023T041405Z-6b699fc5.json"
    sqlite = make_record(
        make_phase([(rank // 4, 10**9, 0, 1000) for rank in range(8)], name="txn"),
        scenario="swarm.sqlite",
        path="/mnt/shared",
        fs_type="nfs",
        run_id="swarm.sqlite-20260928T120000Z-00000001",
        semantics=[
            SemanticsCheck(
                property="fcntl_exclusion",
                promised=True,
                checked=1000,
                violations=0,
                example=None,
            )
        ],
    )
    records = [RunRecord.model_validate_json(local.read_text()), sqlite]
    checks = section(page(records), "POSIX semantics by mount").split(
        "<summary>Each record's checks</summary>"
    )[1]
    head, body = checks.split("</thead>")
    rows = [re.findall(r"<td>([^<]*)</td>", r) for r in body.split("</tr>")[:-1]]
    assert re.findall(r"<th>([^<]*)</th>", head) == [
        "property",
        "benchmark",
        "cell",
        "record",
        "target",
        "nodes",
        "promised",
        "checked",
        "violations",
        "timed out",
        "storage errors",
        "misses by call",
        "example",
    ]
    assert [r[:9] for r in rows] == [
        [
            "fcntl_exclusion",
            "swarm.sqlite",
            "swarm.sqlite ranks=8 nfs:/mnt/shared",
            "swarm.sqlite-20260928T120000Z-00000001",
            "nfs:/mnt/shared",
            "2",
            "yes",
            "1,000",
            "0",
        ],
        [
            "fcntl_exclusion",
            "coord.lock",
            "coord.lock ranks=4 btrfs:/mnt/btrfs",
            "coord.lock-20261023T041405Z-6b699fc5",
            "btrfs:/mnt/btrfs",
            "1",
            "yes",
            "800",
            "0",
        ],
    ]


def test_semantics_badge_gives_misses_by_call() -> None:
    """A target's badge title sums the checks that count no calls as violations
    of checks, and those that count calls as each syscall's misses over its own
    calls, and the checks table gives the misses by call of each record."""
    plain = SemanticsCheck(
        property="atomic_replace",
        promised=True,
        checked=40,
        violations=0,
        example=None,
    )
    counted = plain.model_copy(
        update={
            "checked": 7_004_750,
            "violations": 4_750,
            "calls": {"stat": 47_500_000, "open": 7_000_000, "read": 7_000_000},
            "misses": {"stat ENOENT": 4_750, "open ENOENT": 0, "read ENOENT": 0},
        }
    )
    records = [
        make_record(
            make_phase([(0, 10**9, 10**9, 1000)], started_at=T0 + timedelta(hours=i)),
            path="/mnt/a",
            started_at=T0 + timedelta(hours=i),
            semantics=[c],
        )
        for i, c in enumerate((plain, counted))
    ]
    html = render_evidence(build_summary(records))
    misses = (
        "stat ENOENT 4,750 in 47,500,000 calls (100 per 1M); open ENOENT 0 in "
        "7,000,000 calls; read ENOENT 0 in 7,000,000 calls"
    )
    assert re.findall(r'title="(atomic_replace on [^"]*)"', html) == [
        f"atomic_replace on ext4:/mnt/a: 0 of 40 checks; {misses}"
    ]
    assert re.findall(r"<td>([^<]*per 1M[^<]*)</td>", html) == [misses]


def test_unjudged_lock_observations_are_no_storage_errors() -> None:
    """A coord.lock check's `pread RESIDUE` count reads as unjudged lock
    observations after `checked`, in the badge title and the checks table, and
    stays out of the storage errors."""
    check = SemanticsCheck(
        property="fcntl_exclusion",
        promised=True,
        checked=4,
        violations=0,
        example=None,
        faults={"pread RESIDUE": 2, "pwrite EIO": 2},
    )
    record = make_record(
        make_phase([(0, 10**9, 10**9, 1000)]), path="/mnt/a", semantics=[check]
    )
    html = render_evidence(build_summary([record]))
    title = (
        "fcntl_exclusion on ext4:/mnt/a: 0 violations in 4 checks, 2 unjudged lock "
        "observations, storage errors pwrite EIO 2"
    )
    assert re.findall(r'title="(fcntl_exclusion on [^"]*)"', html) == [title]
    cells = re.findall(r"<td>([^<]*)</td>", html)
    assert ("4, 2 unjudged lock observations", "pwrite EIO 2") == (
        cells[cells.index("4, 2 unjudged lock observations")],
        cells[cells.index("4, 2 unjudged lock observations") + 3],
    )


def test_storage_errors_read_none_or_not_recorded() -> None:
    """A check whose record holds `faults` with no storage error gives
    `faults_recorded` true and reads `none` in the checks table. A check whose
    record lacks the field, as one written before PRISM recorded storage errors
    does, keeps `faults` an empty map, gives `faults_recorded` false, and reads
    `not recorded`."""
    recorded = SemanticsCheck(
        property="atomic_replace",
        promised=True,
        checked=40,
        violations=0,
        example=None,
        faults={},
    )
    older = SemanticsCheck.model_validate(recorded.model_dump(exclude={"faults"}))
    records = [
        make_record(
            make_phase([(0, 10**9, 10**9, 1000)], started_at=T0 + timedelta(hours=i)),
            path="/mnt/a",
            started_at=T0 + timedelta(hours=i),
            semantics=[c],
        )
        for i, c in enumerate((recorded, older))
    ]
    summary = build_summary(records)
    assert [(s.faults, s.faults_recorded) for s in summary.semantics] == [
        ({}, True),
        ({}, False),
    ]
    checks = section(render_evidence(summary), "POSIX semantics by mount").split(
        "<summary>Each record's checks</summary>"
    )[1]
    body = checks.split("</thead>")[1]
    rows = [re.findall(r"<td>([^<]*)</td>", r) for r in body.split("</tr>")[:-1]]
    assert [r[10] for r in rows] == ["none", "not recorded"]


def test_missing_jobs() -> None:
    """A plan job with no record fails a gate and opens a finding even when every
    run is ok."""
    plan, record = missing_job()
    second = expand(plan)[1].spec.job_id
    html = render_evidence(build_summary([record], plan))
    assert (
        "plan jobs have an ok record<small>1 of 2 plan jobs, 1 with no ok record"
        in html
    )
    issues = section(html, "Issues and missing evidence")
    assert "1 plan job with no ok record</b>" in issues
    assert f"job w repeat 1, job_id {second}" in issues


@pytest.mark.parametrize(
    ("nbytes", "seen", "durability", "row"),
    [
        (14_000_000_000, 10 * SECOND, "fsync", "<td>1.40</td><td>✗ over-report</td>"),
        (10_500_000_000, 10 * SECOND, "fsync", "<td>1.05</td><td>✓</td>"),
        (10_500_000_000, 0, "fsync", "<td>0</td><td>inf</td><td>✗ over-report</td>"),
        (10_500_000_000, 0, "close", "<td>0</td><td>inf</td><td>-</td>"),
    ],
    ids=["over", "at-limit", "backend-saw-none", "unsynced-unchecked"],
)
def test_backend_check(
    nbytes: int, seen: int, durability: Literal["fsync", "close"], row: str
) -> None:
    record = run(0, nbytes=nbytes, server_observed_bytes=seen, durability=durability)
    assert row in section(page([record]), "prism bytes vs backend bytes")


def _contrast(fg: str, bg: str) -> float:
    """The WCAG 2.1 contrast ratio of two `#rrggbb` colors."""

    def lum(h: str) -> float:
        c = [int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = [
            x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c
        ]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    hi, lo = sorted((lum(fg), lum(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_light_secondary_text_reads_at_4_5_to_1() -> None:
    """The light theme's 11 px secondary ink, --ink3, holds WCAG AA's 4.5:1 on
    the page and both surfaces: 5.28, 4.84, and 5.14."""
    html = page([make_record(make_phase([(0, SECOND, 0, 1)]))])
    light = dict(re.findall(r"--([\w-]+):(#[0-9a-f]{6})", html.split("}")[0]))
    got = [
        round(_contrast(light["ink3"], light[k]), 2)
        for k in ("surface", "surface2", "page")
    ]
    assert got == [5.28, 4.84, 5.14]


def test_ledger_names_one_more_phase_and_an_unset_param() -> None:
    """A record of two phases reads `1 more phase` after its first phase, and a
    param that one record leaves unset reads `duration_s=not set` in the
    ledger, the run page's word, while the summary's cell label keeps `null`."""
    records = [
        make_record(
            make_phase([(0, 10**9, 10**6, 10)], name="write-1048576"),
            make_phase([(0, 10**9, 10**6, 10)], name="read-1048576", started_at=at),
            params={"duration_s": duration},
            run_id=run_id,
            started_at=at,
        )
        for run_id, duration, at in (
            ("r-unset", None, T0),
            ("r-ten", 10, T0 + timedelta(minutes=1)),
        )
    ]
    ledger = section(page(records), "Evidence ledger")
    assert ledger.count(", 1 more phase</summary>") == 2
    assert "data.write duration_s=not set ranks=1<br>" in ledger
    assert "data.write duration_s=10 ranks=1<br>" in ledger
    assert "=null" not in ledger
    labels = {r.cell_label for r in build_summary(records).runs}
    assert "data.write duration_s=null ranks=1 ext4:/mnt/fixture" in labels


def report_page(tmp_path: Path, *argv: str) -> str:
    """Return the evidence page that `prism report <argv> --out` writes."""
    out = tmp_path / "out"
    main(["report", *argv, "--out", str(out)])
    return (out / "evidence.html").read_text()


def tables(html: str) -> list[list[list[str]]]:
    """Return the body rows of each table of `html`, each row its cells' HTML."""
    return [
        [
            re.findall(r"<td>(.*?)</td>", row)
            for row in re.findall(r'<tr(?: id="[^"]+")?>(.*?)</tr>', t)
        ]
        for t in re.findall(r"<tbody>(.*?)</tbody>", html)
    ]


def evidence_links(html: str) -> dict[str, str]:
    """Return the evidence link of each issue card of `html`, by its title."""
    cards = re.findall(r"<b>([^<]*)</b></header>.*?<a href=\"([^\"]+)\">Read", html)
    return dict(cards)


@pytest.mark.parametrize(
    ("state", "last_outcome"), [("lost", "incomplete"), ("running", "in_flight")]
)
def test_survivorship_shows_canary_attempts_without_markers(
    tmp_path: Path, state: str, last_outcome: str
) -> None:
    """The page lists all three unmarked canary attempts, with a plain dash
    for the one still in flight."""
    q1 = campaign_dir(tmp_path, lost=False)
    unmarked_canary(q1, state)
    found = section(report_page(tmp_path, "--campaign", str(q1)), "Survivorship")
    assert (
        "<h3>Attempts not ok</h3><table><thead><tr>"
        "<th>campaign</th><th>job</th><th>job_id</th><th>attempt</th>"
        "<th>outcome</th><th>reason</th></tr></thead>"
    ) in found
    _, _, attempts = tables(found)
    reason = (
        "<code>evidence missing: the attempt was submitted but left no marker, "
        "so it may have run</code>"
    )
    last_reason = "-" if state == "running" else reason
    assert attempts == [
        ["q1", "canary-1", "cccccccccccc", "1", "incomplete", reason],
        ["q1", "canary-1", "cccccccccccc", "2", "incomplete", reason],
        ["q1", "canary-1", "cccccccccccc", "3", last_outcome, last_reason],
    ]


@pytest.mark.parametrize(
    ("outcome", "earlier", "reason", "attempt_block"),
    [
        pytest.param(
            "failed",
            {
                "error": ErrorInfo(
                    kind=ErrorKind.IO_ERROR, rank=0, message="read failed"
                )
            },
            "io_error: read failed",
            (
                "attempts not ok\n"
                "campaign  job  job_id        attempt  outcome  reason\n"
                f"q1        s    {J1}  1        failed   io_error: read failed"
            ),
            id="failed",
        ),
        pytest.param(
            "skipped",
            {
                "status": "skipped",
                "error": ErrorInfo(
                    kind=ErrorKind.MISSING_DEPENDENCY,
                    rank=0,
                    message="requirement gpu is not met",
                ),
            },
            "missing_dependency: requirement gpu is not met",
            (
                "attempts not ok\n"
                "campaign  job  job_id        attempt  outcome  reason\n"
                f"q1        s    {J1}  1        skipped  "
                "missing_dependency: requirement gpu is not met"
            ),
            id="skipped",
        ),
        pytest.param(
            "cancelled",
            None,
            "cancelled",
            (
                "attempts not ok\n"
                "campaign  job  job_id        attempt  outcome    reason\n"
                f"q1        s    {J1}  1        cancelled  cancelled"
            ),
            id="cancelled",
        ),
    ],
)
def test_report_lists_failed_skipped_and_cancelled_attempts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    outcome: str,
    earlier: dict[str, Any] | None,
    reason: str,
    attempt_block: str,
) -> None:
    """The text and evidence page give the outcome and reason of each attempt."""
    if earlier is None:
        directory = campaign_dir(tmp_path, lost=False, canary_first_ok=True)
        (directory / f"jobs/{J1}/attempts/1/cancel").write_text("1\n")
        (directory / "records/selftest.sleep-20261001T120100Z-00000000.json").unlink()
    else:
        directory = campaign_dir(tmp_path, earlier=earlier, canary_first_ok=True)
    html = report_page(tmp_path, "--campaign", str(directory))
    assert attempt_block in capsys.readouterr().out.split("\n\n")
    found = section(html, "Survivorship")
    assert "<h3>Attempts not ok</h3>" in found
    _, _, attempts = tables(found)
    assert attempts == [["q1", "s", J1, "1", outcome, f"<code>{reason}</code>"]]


def test_survivorship_section_classes(tmp_path: Path) -> None:
    """A report of a campaign with a lost attempt and a drifted anchor gives the
    campaign row, its cells with the lost state as a critical badge, the
    attempt reasons as code, and both anchor runs, and the lost attempt and
    anchor drift issues link to it."""
    q1 = campaign_dir(tmp_path, anchor=(10, 7))
    html = report_page(tmp_path, "--campaign", str(q1))
    assert html.count('id="survivorship"') == 1
    found = section(html, "Survivorship")
    campaigns, cells, attempts, anchors = tables(found)
    verdict = '<span class="badge inconclusive">? inconclusive</span>'
    assert campaigns == [
        ["q1", "4", "6", "1", "1", "30 min", "-", "1.43x drifted", "0", verdict]
    ]
    assert "<h3>Survivorship of q1</h3>" in found
    assert cells == [
        ["anchor-start fs", "selftest.sleep", "1", *"1110000000", "complete"],
        [
            "s ranks=1 fs",
            "selftest.sleep",
            "1",
            *"2320010000",
            '<span class="badge crit">✗ lost</span>',
        ],
        ["anchor-end fs", "selftest.sleep", "1", *"1110000000", "complete"],
    ]
    reason = f"<code>exit 143 (SIGTERM), no record: {SRUN}</code>"
    assert attempts == [
        [
            "q1",
            "canary-1",
            "cccccccccccc",
            "1",
            "not_started",
            "<code>no rank started</code>",
        ],
        ["q1", "s", J1, "1", "lost", reason],
    ]
    assert anchors == [
        ["q1", "start", "selftest.sleep-20261001T120000Z-0000000a", "ok"]
        + ["10.0 ops/s", "100 ms"],
        ["q1", "end", "selftest.sleep-20261001T120300Z-00000000", "ok"]
        + ["7.0 ops/s", "143 ms"],
    ]
    nav = re.findall(r'<a href="([^"]+)">([^<]*)</a>', html.split("</nav>")[0])
    assert ("#survivorship", "Attempts") == nav[3]
    links = evidence_links(html)
    assert links["1 attempt left no record on fs"] == "#survivorship"
    assert links["1 campaign drifted between its anchors"] == "#survivorship"


def test_sections_absent_without_rows(tmp_path: Path) -> None:
    """Two campaigns with every attempt ok and no anchor give a survivorship
    table each and no attempts not ok or anchors table, and their replication rows
    read hollow, under 3 repeats, as gray badges. A report of the records
    without `--campaign` draws none of these sections."""
    a = campaign_dir(tmp_path, "a", "1" * 16, lost=False, canary_first_ok=True)
    b = campaign_dir(tmp_path, "b", "2" * 16, lost=False, canary_first_ok=True)
    html = report_page(tmp_path, "--campaign", str(a), "--campaign", str(b))
    found = section(html, "Survivorship")
    assert re.findall(r"<h3>(.*?)</h3>", found) == ["Survivorship of a"] + [
        "Survivorship of b"
    ]
    campaigns, *cells = tables(found)
    verdict = '<span class="badge pass">✓ pass</span>'
    assert campaigns == [
        ["a", "2", "3", "0", "0", "30 min", "-", "none", "0", verdict],
        ["b", "2", "3", "0", "0", "30 min", "-", "none", "0", verdict],
    ]
    assert [[row[0] for row in t] for t in cells] == [["s ranks=1 fs"]] * 2
    states = re.findall(
        r'<span class="badge \w+">[^<]*</span>', section(html, "Replication")
    )
    assert set(states) == {'<span class="badge gray">hollow</span>'}
    plan, site = str(a / "plan.yaml"), str(a / "site.yaml")
    html = report_page(tmp_path, str(a / "records"), "--plan", plan, "--site", site)
    assert not re.findall(r'<section id="(survivorship|replication)">', html)


def test_campaign_strings_escaped() -> None:
    """A campaign name and a lost attempt's reason, which come from files a
    cluster wrote, reach the page escaped."""
    row = CampaignRow(**{**ROW, "lost": 1}, name="<q>")
    attempt = AttemptRow(
        campaign="<q>",
        job_id=J1,
        job="s",
        role="plan",
        attempt=1,
        outcome="lost",
        exit_code=1,
        run_id=None,
        reason="exit 1, no record: <b>&",
    )
    update = {"campaigns": [row], "attempts": [attempt]}
    summary = build_summary(md_records()).model_copy(update=update)
    found = section(render_evidence(summary), "Survivorship")
    assert "<h3>Survivorship of &lt;q&gt;</h3>" in found
    assert "<code>exit 1, no record: &lt;b&gt;&amp;</code>" in found
    assert "<q>" not in found and "<b>" not in found


def test_anchor_without_record(tmp_path: Path) -> None:
    """An anchor run whose record is gone reads `-` for its run id, status,
    rate, and p50."""
    q1 = campaign_dir(tmp_path, lost=False, anchor=(10, 7))
    (q1 / "records" / "selftest.sleep-20261001T120300Z-00000000.json").unlink()
    found = section(report_page(tmp_path, "--campaign", str(q1)), "Survivorship")
    *_, anchors = tables(found)
    assert anchors[1] == ["q1", "end", "-", "-", "-", "-"]


def test_replication_section() -> None:
    """Each replication row gives its medians, ratio, band, and pooled median in
    its unit and its state as a badge, and the not replicated issue links to
    the section."""
    q1 = campaign("q1", {1: [200] * 3, 2: [200] * 3})
    q2 = campaign("q2", {1: [230] * 3, 2: [270] * 3})
    rows = replication_rows([q1, q2], ("aa.json", band_doc(math.log(13 / 10))))
    campaigns = [CampaignRow(**ROW, name=c.name) for c in (q1, q2)]
    summary = build_summary(q1.records, campaigns=campaigns, replication=rows)
    html = render_evidence(summary)
    found = section(html, "Replication")
    head = re.findall(r"<th>(.*?)</th>", found)
    assert head == ["cell", "phase", "metric", "q1", "q2", "ratio", "band"] + [
        "pooled",
        "state",
        "reason",
    ]
    rate, p50, _, differs = tables(found)[0][:4]
    cell = "selftest.sleep ops=1 ranks=1 ext4:/mnt/fixture"
    assert rate == [cell, "sleep", "ops_per_s", "200.0 ops/s", "230.0 ops/s"] + [
        "1.15x",
        "1.30x",
        "200.0 ops/s",
        '<span class="badge good">replicated</span>',
        "-",
    ]
    no_band = '<span class="badge gray">no band</span>'
    assert p50[3:] == ["5.00 ms", "4.35 ms", "1.15x", "-", "4.35 ms", no_band] + [
        "no A/A band for ext4 /dev/loop0 latency_p50_ns"
    ]
    assert differs[-2:] == ['<span class="badge warn">differs</span>', "-"]
    title = (
        "1 cell metric differed between campaigns beyond the A/A band on "
        "ext4:/mnt/fixture"
    )
    assert evidence_links(html)[title] == "#replication"
    assert '<a href="#replication">Replication</a>' in html.split("</nav>")[0]
