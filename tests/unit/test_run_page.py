# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The run page that `prism report --out` writes as `explorer/run.html`: its health
strip, benchmarks by family, the coordinates a reader filters and sweeps by, sorted
by value, the metrics with their labels and units, the points' numbers, the scaling
tables, pooled CDFs, and repeat details, the embedded views of a page whose markup
loads nothing, the timeline, focused point, and Ranks view that its script draws
under node, and every caveat that makes a point hollow in each statement of that
rule."""

import json
import posixpath
import re
from array import array
from collections.abc import Callable
from datetime import timedelta
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlencode

import pytest
from support import fake_dom, hazards
from support.catalog_fixtures import (
    cached_stat_records,
    check,
    data,
    identity_records,
    mixed_fio,
    rec,
)
from support.node import needs_node
from support.records import (
    GIT_2_39,
    GIT_2_43,
    T0,
    fio_open_cdf_repeats,
    fio_top_bin_doc,
    interval_phase,
    make_phase,
    make_record,
    with_tools,
)
from test_agent_cost import NFS as AGENT_NFS
from test_agent_cost import Runs, summary

from prism_bench.cli import main
from prism_bench.dashboard import job_page
from prism_bench.dashboard.catalog import ALLOWED
from prism_bench.dashboard.chart_rules import STAT_PEER_CAVEAT
from prism_bench.dashboard.common import metric_text
from prism_bench.dashboard.compare_page import compare_view, render_compare
from prism_bench.dashboard.explorer import (
    ExplorerRecord,
    ExplorerRepeat,
    ExplorerRun,
    build_explorer,
)
from prism_bench.dashboard.glossary import GLOSSARY
from prism_bench.dashboard.job_page import (
    Detail,
    JobView,
    job_parts,
    job_view,
    render_job,
)
from prism_bench.dashboard.run_page import (
    _SCOPE_WORDS,
    Dim,
    render_run,
    run_benchmarks,
    run_view,
)
from prism_bench.disclosure import build_disclosure
from prism_bench.errors import ErrorKind
from prism_bench.export import export
from prism_bench.measure import RankPhase, SpanKind
from prism_bench.plan.model import NeighborSpec
from prism_bench.record import (
    CacheInfo,
    CgroupMemory,
    ClientCounters,
    DentryState,
    ErrorInfo,
    IntervalRecord,
    LdlmNamespace,
    LliteCount,
    ModuleIdentity,
    MountState,
    NfsCalls,
    NfsPerCall,
    NicBytes,
    NodeCounters,
    NodeFacts,
    NodeMount,
    OscState,
    PerRankRecord,
    PhaseRecord,
    RunRecord,
    ScanLatency,
    ScanRecord,
    SemanticsCheck,
    SideFile,
    SlowOpRecord,
    Statfs,
    TargetInfo,
    TransportDelta,
    WorkloadInfo,
)
from prism_bench.report import render_answers
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.scenarios.base import workload_for
from prism_bench.scenarios.metadata import StatParams, StatScenario
from prism_bench.stats import FIO_TOP_BIN_EDGE_NS as EDGE
from prism_bench.stats import reduce_phase
from prism_bench.summary import HOLLOW_CAVEATS, UNJUDGED, build_summary

FIO = Path(__file__).resolve().parents[1] / "fixtures/records/fio-mixed.json"
TICK_UNITS = {
    "": 1,
    "ns": 1,
    "µs": 10**3,
    "ms": 10**6,
    "s": 10**9,
    "B/s": 1,
    "kB/s": 10**3,
    "MB/s": 10**6,
    "GB/s": 10**9,
    "TB/s": 10**12,
}
"""The size of each unit that run.js writes after a tick label's number: ns for a
time, B/s for a throughput, and none for a count."""


def write(
    hour: int, ranks: int, nodes: int, block: int, op_s: int = 1, ops: int = 4
) -> RunRecord:
    """Return a `data.write` record of `ranks` ranks spread over `nodes` nodes, each
    rank writing 1 MB in `ops` ops over `op_s` seconds."""
    shares = [(i * nodes // ranks, op_s * 10**9, 10**6, ops) for i in range(ranks)]
    start = T0 + timedelta(hours=hour)
    return make_record(
        make_phase(shares, name="write-4096", started_at=start),
        params={"file_size": [4096], "block_size": block},
        run_id=f"w{hour}",
        started_at=start,
    )


DISK_FULL = ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0)


def degraded(r: RunRecord) -> RunRecord:
    """Return `r` with each phase's timing degraded."""
    phases = [p.model_copy(update={"timing_quality": "degraded"}) for p in r.phases]
    return r.model_copy(update={"phases": phases})


def explore(*records: RunRecord) -> ExplorerRun:
    (run,) = build_explorer(
        build_summary(records), {f"{r.run_id}.json": r for r in records}
    )
    return run


def job_of(run: ExplorerRun, rid: str | None = None) -> JobView:
    """Return the job of the named record, or the first record of the run."""
    record = next(r for r in run.records if rid is None or r.summary.run_id == rid)
    return job_view(
        run,
        record,
        job_parts(run_view(run)).get(record.summary.run_id, []),
        uncopied=set(),
        copies=lambda side: True,
    )


def first_detail(run: ExplorerRun, rid: str | None = None) -> Detail:
    """Return the first job phase's detail."""
    return job_of(run, rid).phases[0].detail


def job_html(run: ExplorerRun, rid: str | None = None) -> str:
    """Return the job page of the named record, or the first record of the run."""
    return fake_dom.job_page(job_of(run, rid))


def job_search(html: str, search: str) -> str:
    """Name the carried job in a single-job page when the URL lacks a run id."""
    embedded = re.search(r'id="job-ids">(.*?)</script>', html)
    if embedded is None or re.search(r"[?&]rid=", search):
        return search
    [rid] = json.loads(embedded[1])["ids"]
    query, anchor, fragment = search.partition("#")
    more = f"&{query[1:]}" if query else ""
    return f"?{urlencode({'rid': rid})}{more}{anchor}{fragment}"


@needs_node
def test_cache_served_rate_makes_no_scaling_call() -> None:
    systems = cached_stat_records()
    run_of = {r.run_id: name for name, records in systems.items() for r in records}
    records = [r for runs in systems.values() for r in runs]
    s = build_summary(records, runs=run_of)
    runs = build_explorer(s, {f"{r.run_id}.json": r for r in records})
    run = runs[0]
    (bench,) = run_view(run).benchmarks
    (part,) = bench.parts
    why = "the client cache can serve this rate"
    assert part.answers[0][1].endswith(f"with no scaling call because {why}")
    for sweep in part.sweeps:
        (line,) = sweep.lines
        assert (line.no_call, line.peak, line.knee, line.peak_at) == (
            why,
            "No peak or knee: the client cache can serve this rate",
            "",
            None,
        )
        assert [(row.efficiency, row.solid, row.counts) for row in line.rows] == [
            ("-", True, "no: the client cache can serve this rate")
        ] * 3
        assert [row.p99 for row in line.rows] == [
            "11.6 µs (1.00x)",
            "13.1 µs (1.13x)",
            "16.1 µs (1.39x)",
        ]
    html = render_run([run])
    overlay = render_compare(runs, s)
    for metric, lines in (("ops", 0), ("p99", 1)):
        svg = drawn(html, "sweep-chart", f"?x=nodes&m={metric}")["children"][0]
        assert svg["tag"] == "svg"
        assert sum(k["tag"] == "polyline" for k in svg["children"]) == lines
        svg, _ = fake_dom.dom(overlay, "chart", f"?runs=nfs,xfs&x=nodes&m={metric}")[
            "children"
        ]
        assert (
            sum(
                k["tag"] == "polyline"
                for g in svg["children"]
                if g["tag"] == "g"
                for k in g["children"]
            )
            == 2 * lines
        )


@pytest.mark.parametrize("job", ["tiny", "full"])
def test_fio_rate_scaling_call_depends_on_job(job: str) -> None:
    """The run page and text report withhold scaling calls for the tiny fio job."""
    records = [
        rec(
            "fio.job",
            "write-iops",
            ranks,
            ranks,
            1000,
            nbytes=4_096_000,
            params={"job": job},
        )
        for ranks in (2, 4)
        for _ in range(3)
    ]
    summary = build_summary(records)
    files = {f"{r.run_id}.json": r for r in records}
    (run,) = build_explorer(summary, files)
    (bench,) = run_view(run).benchmarks
    (part,) = bench.parts
    (sweep,) = [s for s in part.sweeps if s.x == "ranks"]
    (line,) = sweep.lines
    call: tuple[str, str, str, str | None]
    if job == "tiny":
        answer = (
            "goes from 2,000 IOPS at 2 to 4,000 IOPS at 4 ranks, with no scaling "
            "call because the packaged tiny job is a smoke test"
        )
        call = (
            "the packaged tiny job is a smoke test",
            "No peak or knee: the packaged tiny job is a smoke test",
            "",
            None,
        )
        rows = [("-", "no: the packaged tiny job is a smoke test")] * 2
    else:
        answer = "keeps scaling to 4 ranks, reaching 4,000 IOPS"
        call = (
            "",
            "Peak 4,000 IOPS at 4 ranks",
            "No supported decrease: no step falls beyond the spread",
            "4,000 IOPS at 4 ranks",
        )
        rows = [("100%", "yes")] * 2

    assert part.answers == [(None, answer)]
    assert (line.no_call, line.peak, line.knee, line.peak_at) == call
    assert [(row.efficiency, row.counts) for row in line.rows] == rows
    assert [row.solid for row in line.rows] == [True, True]
    text_answer = (
        f"  fio.job: {answer}, op latency p99 1.00 ms against p50 1.00 ms "
        "(1.00x) at ranks 2, nodes 2"
    )
    assert [
        line
        for line in render_answers(summary, files).splitlines()
        if line.startswith("  fio.job: ")
    ] == [text_answer]


@needs_node
def test_fio_run_parts_keep_distinct_ids_and_display_words() -> None:
    """The plain fio section `x y read` looks like the read part of `x y`.
    The plain section `x%20y%20read` copies the escaped id of `x y read`.
    `x-null` keeps its whole name. The ids stay distinct, and the answer and
    timeline refer to the sections by name."""
    run = explore(mixed_fio("x y", "x y read", "x%20y%20read", "x-null", "regular"))
    (bench,) = run_view(run).benchmarks
    assert [(p.id, p.whole) for p in bench.parts] == [
        ("x%20y", None),
        ("x%20y read", "x%20y"),
        ("x%20y write", "x%20y"),
        ("x%20y%20read", None),
        ("x%2520y%2520read", None),
        ("x-null", None),
        ("regular", None),
    ]
    assert [p.label for p in bench.parts] == [
        "x y",
        "x y read",
        "x y write",
        "x y read",
        "x%20y%20read",
        "x-null",
        "regular",
    ]
    (answer,) = bench.answers
    assert answer.count("; x y read ") == 2
    assert "; x%2520y%2520read " not in answer
    assert answer.count("; x%20y%20read ") == 1
    assert (
        drawn(job_html(run), "phases")["children"][0]["children"][0]["children"][1][
            "text"
        ]
        == "x y read"
    )


def test_part_sorts_coordinates_and_copies_numbers() -> None:
    degraded = write(0, 2, 1, 32768)
    phase = degraded.phases[0].model_copy(update={"timing_quality": "degraded"})
    view = run_view(
        explore(
            degraded.model_copy(update={"phases": [phase]}),
            write(1, 2, 1, 32768, op_s=2),
            write(4, 2, 1, 32768, op_s=4, ops=2),
            write(2, 16, 2, 8192),
            write(3, 2, 1, 8192),
        )
    ).model_dump(mode="json")
    (bench,) = view["benchmarks"]
    assert (bench["name"], bench["family"], len(bench["parts"])) == (
        "data.write",
        "Data loading",
        1,
    )
    part = bench["parts"][0]
    assert part["dims"] == [
        {
            "key": "block_size",
            "label": "block_size",
            "values": ["8 KiB", "32 KiB"],
            "numeric": {"8 KiB": 8192.0, "32 KiB": 32768.0},
            "ticks": {},
        },
        {
            "key": "ranks",
            "label": "ranks",
            "values": ["2", "16"],
            "numeric": {"2": 2.0, "16": 16.0},
            "ticks": {
                "2": ["2 ranks", "1 node × 2"],
                "16": ["16 ranks", "2 nodes × 8"],
            },
        },
        {
            "key": "nodes",
            "label": "nodes",
            "values": ["1", "2"],
            "numeric": {"1": 1.0, "2": 2.0},
            "ticks": {"1": ["1 node", "2 ranks"], "2": ["2 nodes", "16 ranks"]},
        },
        {
            "key": "ranks_per_node",
            "label": "ranks per node",
            "values": ["2", "8"],
            "numeric": None,
            "ticks": {},
        },
    ]
    assert (part["id"], part["meaning"], part["default"]) == (
        "write",
        (
            "Op meaning not recorded: the records come from an older PRISM, so the page "
            "cannot tell whether op latency is a per-rank completion time."
        ),
        "throughput",
    )
    assert part["metrics"] == [
        {"id": "throughput", "label": "Throughput, bytes/s", "rate": "throughput"},
        {
            "id": "steady_throughput",
            "label": "Steady throughput, bytes/s",
            "rate": "throughput",
        },
        {"id": "ops", "label": "Op rate, IOPS", "rate": "ops"},
        {"id": "p50", "label": "Op latency p50", "rate": None},
        {"id": "p90", "label": "Op latency p90", "rate": None},
        {"id": "p99", "label": "Op latency p99", "rate": None},
        {"id": "p99.9", "label": "Op latency p99.9", "rate": None},
        {"id": "max", "label": "Op latency max", "rate": None},
    ]
    points = {
        (p["at"]["block_size"], p["at"]["ranks"]): {
            k: p[k] for k in ("at", "placement", "values", "repeats", "caveats")
        }
        for p in part["points"]
    }
    assert points["32 KiB", "2"] == {
        "at": {
            "block_size": "32 KiB",
            "ranks": "2",
            "nodes": "1",
            "ranks_per_node": "2",
        },
        "placement": {"ranks": "1 node × 2", "nodes": "2 ranks"},
        "values": {
            "throughput": ["1.00 MB/s", "500.00 kB/s to 2.00 MB/s"],
            "steady_throughput": [
                "500.00 kB/s",
                "500.00 kB/s to 1.00 MB/s, from 2 of 3 repeats",
            ],
            "ops": ["4.0 IOPS", "1.0 IOPS to 8.0 IOPS"],
            "p50": ["500 ms", "250 ms to 2.00 s"],
            "p90": ["-", "p90 needs 10 ops; the largest repeat had 8"],
            "p99": ["-", "p99 needs 100 ops; the largest repeat had 8"],
            "p99.9": ["-", "p99.9 needs 1000 ops; the largest repeat had 8"],
            "max": ["500 ms", "250 ms to 2.00 s"],
        },
        "repeats": 3,
        "caveats": "degraded timing",
    }
    assert points["8 KiB", "16"]["values"] == {
        "throughput": ["16.00 MB/s", ""],
        "steady_throughput": ["-", "the phase is under 2 s"],
        "ops": ["64.0 IOPS", ""],
        "p50": ["250 ms", ""],
        "p90": ["250 ms", ""],
        "p99": ["-", "p99 needs 100 ops; the largest repeat had 64"],
        "p99.9": ["-", "p99.9 needs 1000 ops; the largest repeat had 64"],
        "max": ["250 ms", ""],
    }


def read(size: int, full: int, ops: list[int]) -> RunRecord:
    """Return a 1-rank `data.read` record of files of `size` bytes whose phase has
    `full` full intervals of 100 ms, interval k moving (k + 1) MB, then a 50 ms
    partial one moving 500 MB, with `ops[k]` ops in interval k."""
    nbytes = [(k + 1) * 10**6 for k in range(full)] + [500 * 10**6]
    wall_ns = full * 10**8 + 5 * 10**7
    return make_record(
        interval_phase(ops, nbytes, wall_ns, f"read-{size}"),
        scenario="data.read",
        params={"file_size": [size]},
        run_id=f"r{size}",
    )


def test_rate_percentiles_over_intervals_say_why_they_are_missing() -> None:
    """A rate's p1, p10, p50, p90, and p99 over 100 ms intervals are metrics in
    bytes/s and in the op rate's unit. The 1 MiB point's 100 intervals move 1 to
    100 MB, with 1 op in each even one and 3 in each odd one, so its p10 is 100
    MB/s. The 2 MiB point's 50 intervals give no p1 or p99, the 4 MiB point's
    ops take 201 ms each, longer than an interval, so it gives none, and the 8 MiB
    point's record holds no intervals, as one an older PRISM wrote."""
    alternate = [1 if k % 2 == 0 else 3 for k in range(100)]
    older = make_record(
        make_phase([(0, 10**10, 10**9, 300)], name="read-8388608"),
        scenario="data.read",
        params={"file_size": [8 << 20]},
        run_id="r8388608",
    )
    (bench,) = run_view(
        explore(
            read(1 << 20, 100, [*alternate, 100]),
            read(2 << 20, 50, [*alternate[:50], 100]),
            read(4 << 20, 100, [k % 2 for k in range(100)] + [0]),
            older,
        )
    ).model_dump(mode="json")["benchmarks"]
    (part,) = bench["parts"]
    assert [(m["id"], m["label"], m["rate"]) for m in part["metrics"]] == [
        ("throughput", "Throughput, bytes/s", "throughput"),
        ("steady_throughput", "Steady throughput, bytes/s", "throughput"),
        *(
            (f"throughput-{p}", f"Throughput {p} over intervals, bytes/s", "throughput")
            for p in ("p1", "p10", "p50", "p90", "p99")
        ),
        ("ops", "Op rate, IOPS", "ops"),
        *(
            (f"ops-{p}", f"Op rate {p} over intervals, IOPS", "ops")
            for p in ("p1", "p10", "p50", "p90", "p99")
        ),
        ("p50", "Op latency p50", None),
        ("p90", "Op latency p90", None),
        ("p99", "Op latency p99", None),
        ("p99.9", "Op latency p99.9", None),
        ("max", "Op latency max", None),
    ]
    values = {p["at"]["file_size"]: p["values"] for p in part["points"]}
    picked = ("throughput-p1", "throughput-p10", "throughput-p99", "ops-p90")
    assert {size: [v[k] for k in picked] for size, v in values.items()} == {
        "1 MiB": [
            ["10.00 MB/s", ""],
            ["100.00 MB/s", ""],
            ["990.00 MB/s", ""],
            ["30.0 IOPS", ""],
        ],
        "2 MiB": [
            ["-", "p1 needs 100 intervals; the largest repeat had 50"],
            ["50.00 MB/s", ""],
            ["-", "p99 needs 100 intervals; the largest repeat had 50"],
            ["30.0 IOPS", ""],
        ],
        "4 MiB": [["-", "the median op takes longer than an interval"]] * 4,
        "8 MiB": [["-", "not recorded"]] * 4,
    }


def test_rate_percentiles_over_intervals_name_a_phase_without_work() -> None:
    """A missing rate over intervals names why the summary ranks no intervals. Each
    phase has one full 100 ms interval per entry of its ops, 100 unless said, then
    a 50 ms partial one with no ops. The 1 MiB phase does 2 ops of 50.25 ms and
    moves 1 MB in each full interval. The 2 MiB phase does no ops, and the 4 MiB
    phase does 10 ops of 10.05 ms in each but moves no bytes, so neither median op
    takes longer than an interval. The 8 MiB phase moves 1 MB in each, but its 50
    ops take 201 ms each. The 16 MiB phase's 201 ms ops move no bytes, so its
    throughput names the bytes and its op rate the median op. The 32 MiB point has
    a repeat without ops and one like the 8 MiB phase, so it names the median op of
    the second. The 64 MiB point has a repeat without ops and one of a single full
    interval with 10 ops of 15 ms. The floor note counts only the working repeat,
    whose 1 interval is too few for a p50. The 128 MiB phase moves 1 MB in each
    full interval in a single op of 10.05 s, and the median op of one op is its
    max, so it names the median op."""
    slow = [k % 2 for k in range(100)]
    phases = [
        (1 << 20, [2] * 100, 10**6),
        (2 << 20, [0] * 100, 0),
        (4 << 20, [10] * 100, 0),
        (8 << 20, slow, 10**6),
        (16 << 20, slow, 0),
        (32 << 20, [0] * 100, 0),
        (32 << 20, slow, 10**6),
        (64 << 20, [0] * 100, 0),
        (64 << 20, [10], 10**6),
        (128 << 20, [0] * 99 + [1], 10**6),
    ]
    records = [
        make_record(
            interval_phase(
                [*ops, 0],
                [nbytes] * len(ops) + [0],
                len(ops) * 10**8 + 5 * 10**7,
                f"read-{size}",
            ),
            scenario="data.read",
            params={"file_size": [size]},
            run_id=f"r{i}",
        )
        for i, (size, ops, nbytes) in enumerate(phases)
    ]
    (bench,) = run_view(explore(*records)).model_dump(mode="json")["benchmarks"]
    (part,) = bench["parts"]
    values = {p["at"]["file_size"]: p["values"] for p in part["points"]}
    picked = ("throughput-p50", "ops-p50")
    assert {size: [v[k] for k in picked] for size, v in values.items()} == {
        "1 MiB": [["10.00 MB/s", ""], ["20.0 IOPS", ""]],
        "2 MiB": [["-", "the phase did no ops"]] * 2,
        "4 MiB": [["-", "the phase moved no bytes"], ["100 IOPS", ""]],
        "8 MiB": [["-", "the median op takes longer than an interval"]] * 2,
        "16 MiB": [
            ["-", "the phase moved no bytes"],
            ["-", "the median op takes longer than an interval"],
        ],
        "32 MiB": [["-", "the median op takes longer than an interval"]] * 2,
        "64 MiB": [["-", "p50 needs 2 intervals; the largest repeat had 1"]] * 2,
        "128 MiB": [["-", "the median op takes longer than an interval"]] * 2,
    }


def steady_read(
    size: int, wall_ns: int, ops: int, run_id: str, **phase: Any
) -> RunRecord:
    """Return a 1-rank `data.read` record of files of `size` bytes whose phase of
    `wall_ns` ends `ops` ops of 1 MB in its first 100 ms interval, with the phase
    fields of `phase`."""
    n = -(-wall_ns // 10**8)
    read = interval_phase(
        [ops] + [0] * (n - 1), [ops * 10**6] + [0] * (n - 1), wall_ns, f"read-{size}"
    )
    return make_record(
        read.model_copy(update=phase),
        scenario="data.read",
        params={"file_size": [size]},
        run_id=run_id,
    )


def test_missing_steady_op_rate_names_its_cause() -> None:
    """A missing steady op rate names each cause that its repeats give, once, in
    the order `steady_gap` tests them: a skew bound over 10 ms, no 100 ms series,
    a median op over 1 s, and a phase under 2 s. The 2 MiB phase takes 8 ms, the
    4 MiB phase has a 12 ms skew bound, the 8 MiB phase's 3 ops split 5 s, so its
    median op takes 1.67 s, and the 16 MiB phase has no intervals. The 32 MiB point
    has an 8 ms repeat and a 3 s repeat with a 12 ms skew bound. The 64 MiB phase
    gives no cause, as a record written before PRISM recorded `ops_steady_per_s`
    does."""
    ms = 10**6
    view = run_view(
        explore(
            steady_read(1 << 20, 3 * 10**9, 750, "a", ops_steady_per_s=250.0),
            steady_read(2 << 20, 8 * ms, 2, "b"),
            steady_read(4 << 20, 3 * 10**9, 30, "c", skew_bound_ns=12 * ms),
            steady_read(8 << 20, 5 * 10**9, 3, "d"),
            steady_read(16 << 20, 3 * 10**9, 30, "e", intervals=None),
            steady_read(32 << 20, 8 * ms, 2, "f"),
            steady_read(32 << 20, 3 * 10**9, 30, "g", skew_bound_ns=12 * ms),
            steady_read(64 << 20, 3 * 10**9, 30, "h"),
        )
    )
    (part,) = view.benchmarks[0].parts
    assert {p.at["file_size"]: p.values["steady_ops"] for p in part.points} == {
        "1 MiB": ("250 IOPS", ""),
        "2 MiB": ("-", "the phase is under 2 s"),
        "4 MiB": ("-", "the skew bound is over 10 ms"),
        "8 MiB": ("-", "the median op takes over 1 s"),
        "16 MiB": ("-", "not recorded"),
        "32 MiB": ("-", "the skew bound is over 10 ms; the phase is under 2 s"),
        "64 MiB": ("-", "not recorded"),
    }


def unmeasured_fio() -> list[RunRecord]:
    """Return an ok `selftest.sleep` record and a `fio.job` record that skipped
    with `missing_dependency`."""
    sleep = make_record(
        make_phase([(0, 10**9, 0, 4)], name="sleep"),
        scenario="selftest.sleep",
        run_id="s",
    )
    fio = make_record(
        make_phase([(0, 10**9, 0, 4)], name="job"), scenario="fio.job", run_id="f"
    ).model_copy(
        update={
            "status": "skipped",
            "phases": [],
            "error": ErrorInfo(
                kind=ErrorKind.MISSING_DEPENDENCY, message="no fio", rank=0
            ),
        }
    )
    return [sleep, fio]


NO_FIO_NUMBER = (
    "fio.job: no number, 1 of 1 repeats skipped (missing_dependency) at 1r·1n: no fio"
)


def test_benchmark_without_a_number_says_why() -> None:
    """A scenario whose records all skipped has no cell, so it gets a benchmark
    without parts whose one answer line says so and gives its records' count,
    status, error kind, placement, and message. The text report prints that
    line, and the compare page, which compares numbers, leaves the benchmark
    out."""
    records = unmeasured_fio()
    run = explore(*records)
    fio = run_view(run).benchmarks[0]
    assert (fio.name, fio.family, fio.parts, fio.answers) == (
        "fio.job",
        "fio",
        [],
        [NO_FIO_NUMBER],
    )
    assert [b.name for b in compare_view([run], build_summary(records)).benchmarks] == [
        "selftest.sleep"
    ]
    text = render_answers(
        build_summary(records), {f"{r.run_id}.json": r for r in records}
    )
    assert f"  {NO_FIO_NUMBER}\n" in text


def test_answer_without_a_number_gives_each_failure_group() -> None:
    """A benchmark without a number gets one line per status, error kind, and
    message, failed before skipped, with `error` for a record without a kind and
    no message for a record without one. A scenario whose ok record has no cell
    gets no benchmark."""
    ok = make_record(make_phase([(0, 10**9, 0, 4)], name="create"), run_id="ok")
    create = ok.model_copy(update={"scenario": "metadata.create", "phases": []})
    error = ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0)
    warm = error.model_copy(update={"kind": ErrorKind.CACHE_NOT_WARM})
    view = run_view(
        explore(
            create.model_copy(update={"run_id": "a", "status": "skipped"}),
            create.model_copy(
                update={"run_id": "b", "status": "failed", "error": error}
            ),
            create.model_copy(
                update={"run_id": "c", "status": "skipped", "error": warm}
            ),
            create.model_copy(update={"run_id": "d", "scenario": "metadata.mkdir"}),
        )
    )
    head = "metadata.create: no number, 1 of 3 repeats"
    assert [(b.name, b.answers) for b in view.benchmarks] == [
        (
            "metadata.create",
            [
                f"{head} failed (io_error) at 1r·1n: disk full",
                f"{head} skipped (error) at 1r·1n",
                f"{head} skipped (cache_not_warm) at 1r·1n: disk full",
            ],
        )
    ]


def test_failure_lines_group_records_by_error_and_masked_message() -> None:
    """Two failed records whose messages differ only in a rank and in the letters
    and digits of a path share one line, with both cells they ran at, each named
    by its placement and the params the other lacks, and the repeats of those
    cells, and a skipped record without phases gets a line of its own, though the
    benchmark has a number."""

    def create(hour: int, ranks: int, **update: Any) -> RunRecord:
        start = T0 + timedelta(hours=hour)
        phase = make_phase([(0, 10**9, 0, 4)] * ranks, name="create", started_at=start)
        r = make_record(phase, scenario="metadata.create", started_at=start)
        return r.model_copy(update=update)

    def error(kind: ErrorKind, message: str) -> ErrorInfo:
        return ErrorInfo(kind=kind, message=message, rank=0)

    lost = error(ErrorKind.IO_ERROR, "rank 0 lost /mnt/fixture/run-ab12cd/f1")
    view = run_view(
        explore(
            *(create(i, 1) for i in range(3)),
            create(3, 1, status="failed", error=lost),
            create(
                4,
                2,
                status="failed",
                error=error(
                    ErrorKind.IO_ERROR, "rank 1 lost /mnt/fixture/run-ef34gh/f2"
                ),
                params={"files_per_rank": 10},
            ),
            create(
                5,
                4,
                status="skipped",
                phases=[],
                error=error(ErrorKind.MISSING_DEPENDENCY, "needs 4 nodes"),
            ),
        )
    )
    (bench,) = view.benchmarks
    assert bench.answers[1:] == [
        (
            "metadata.create: 2 of 5 repeats failed (io_error) at 1r·1n, 2r·1n "
            "files_per_rank=10: rank 0 lost /mnt/fixture/run-ab12cd/f1"
        ),
        (
            "metadata.create: 1 of 1 repeats skipped (missing_dependency) at 4r·1n: "
            "needs 4 nodes"
        ),
    ]


def test_failure_line_names_each_placement_once() -> None:
    """Two failed metadata.create records of 4 ranks, one on 1 node and one on 4,
    share a cell label but for its `nodes=` word, so their line names each
    placement once, `4r·1n, 4r·4n`, with no `nodes=` beside it."""

    def failed(hour: int, nodes: int) -> RunRecord:
        start = T0 + timedelta(hours=hour)
        ranks = [(i * nodes // 4, 10**9, 0, 4) for i in range(4)]
        phase = make_phase(ranks, name="create", started_at=start)
        error = ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0)
        return make_record(
            phase,
            scenario="metadata.create",
            started_at=start,
            status="failed",
            error=error,
        )

    (bench,) = run_view(explore(failed(0, 1), failed(1, 4))).benchmarks
    assert bench.answers == [
        (
            "metadata.create: no number, 2 of 2 repeats failed (io_error) at 4r·1n, "
            "4r·4n: disk full"
        )
    ]


def test_swarm_board_failure_line_is_the_docs_example() -> None:
    """Three swarm.board records at 6 ranks on 2 nodes with boards=4 failed
    because writer 3 had no reader on another node. docs/dashboards.md gives
    their answer line as its example."""
    phase = make_phase([(i // 3, 10**9, 0, 0) for i in range(6)], name="visibility")
    error = ErrorInfo(
        kind=ErrorKind.CONTEXT_CONFLICT,
        message="writer 3 has no reader on another node",
        rank=0,
    )
    records = [
        make_record(
            phase,
            scenario="swarm.board",
            params={"boards": 4},
            run_id=f"board-{i}",
            status="failed",
            error=error,
        ).model_copy(update={"phases": []})
        for i in range(3)
    ]
    (bench,) = run_view(explore(*records)).benchmarks
    line = (
        "swarm.board: no number, 3 of 3 repeats failed (context_conflict) at 6r·2n: "
        "writer 3 has no reader on another node"
    )
    assert bench.answers == [line]
    doc = (Path(__file__).parents[2] / "docs" / "dashboards.md").read_text()
    assert f"`{line}`" in doc


def test_failure_line_sums_the_polls_of_its_group() -> None:
    """Two failed `coord.visibility` records share one line, and its `visibility`
    clause sums the polls, tries, and timeouts that their failed phases hold."""

    def failed(hour: int) -> RunRecord:
        start = T0 + timedelta(hours=hour)
        phase = make_phase(
            [(0, 10**9, 0, 4), (1, 10**9, 0, 4)], name="visibility", started_at=start
        )
        error = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="stale", rank=1)
        return make_record(
            phase,
            scenario="coord.visibility",
            started_at=start,
            status="failed",
            error=error,
        )

    run = explore(failed(0), failed(1))
    phases = [
        f.model_copy(update={"polls": polls, "tries": polls + 1, "timeouts": 1})
        for f, polls in zip(run.failed_phases, (3, 4), strict=True)
    ]
    (bench,) = run_view(run.model_copy(update={"failed_phases": phases})).benchmarks
    assert bench.answers == [
        (
            "coord.visibility: no number, 2 of 2 repeats failed (verify_mismatch) at "
            "2r·2n: stale; visibility: 7 polls, 9 tries, 2 timed out"
        )
    ]


@needs_node
@pytest.mark.parametrize(
    ("search", "answer", "pickers"),
    [
        ("?b=fio.job", NO_FIO_NUMBER, ["Benchmark"]),
        ("", NO_FIO_NUMBER, ["Benchmark"]),
    ],
    ids=["named", "default"],
)
def test_page_opens_a_benchmark_without_a_number(
    search: str, answer: str, pickers: list[str]
) -> None:
    """`?b=` opens a benchmark without parts on its answer line, with only the
    Benchmark picker. With no `b`, the page opens the run's own benchmark,
    `fio.job`, whose one record was skipped, not the `selftest.sleep` control
    that has a number."""
    html = render_run([explore(*unmeasured_fio())])
    assert (
        drawn(html, "answer", search)["text"],
        [p["text"] for p in drawn(html, "pickers", search)["children"]],
    ) == (answer, pickers)


SYNCED = WorkloadInfo(
    op_unit="one rank's load of its shards of one checkpoint",
    synchronized=True,
    param_scale={"target_bytes": "total"},
)


def test_benchmarks_follow_families_and_op_meaning() -> None:
    no_bytes = [(0, 10**9, 0, 4), (0, 10**9, 0, 4)]
    create = make_record(
        make_phase(no_bytes, name="create"), scenario="metadata.create", run_id="m"
    )
    load = make_record(
        make_phase(no_bytes, name="load"), scenario="checkpoint.dcp_load", run_id="c"
    )
    sleep = make_record(
        make_phase(no_bytes, name="sleep"), scenario="selftest.sleep", run_id="s"
    )
    view = run_view(
        explore(create, load.model_copy(update={"workload": SYNCED}), sleep)
    )
    assert [(b.family, b.name) for b in view.benchmarks] == [
        ("Checkpoint", "checkpoint.dcp_load"),
        ("Metadata", "metadata.create"),
        ("Other", "selftest.sleep"),
    ]
    ckpt, meta = view.benchmarks[0].parts[0], view.benchmarks[1].parts[0]
    assert (ckpt.meaning, ckpt.dims) == (
        (
            "One op is one rank's load of its shards of one checkpoint. Every rank ends "
            "each op together, so op latency is a per-rank completion time."
        ),
        [],
    )
    assert [m.label for m in ckpt.metrics] == [
        "Op rate, ops/s",
        "Per-rank completion time p50",
        "Per-rank completion time p90",
        "Per-rank completion time p99",
        "Per-rank completion time p99.9",
        "Per-rank completion time max",
    ]
    assert (ckpt.latency, meta.latency) == ("Per-rank completion time", "Op latency")
    assert ([m.id for m in meta.metrics][:2], meta.default) == (["ops", "p50"], "ops")
    assert meta.metrics[0].label == "Op rate, MD ops/s"


def test_list_phase_counts_entries() -> None:
    """One op of data.read's `list` phase stats one entry, and one of its read
    phase reads one file, so each phase labels its op rate in its own unit."""
    listing = make_phase([(0, 10**9, 0, 400)], name="list")
    reads = make_phase([(0, 10**9, 4096 * 400, 400)], name="read-4096")
    record = make_record(
        listing, reads, scenario="data.read", params={"file_size": [4096]}
    )
    (bench,) = run_view(explore(record)).benchmarks
    labels = [{m.id: m.label for m in p.metrics}["ops"] for p in bench.parts]
    assert [
        (p.id, label, p.points[0].values["ops"])
        for p, label in zip(bench.parts, labels)
    ] == [
        ("list", "Op rate, MD ops/s", ("400 MD ops/s", "")),
        ("read", "Op rate, IOPS", ("400 IOPS", "")),
    ]


def test_hot_stat_counts_opens() -> None:
    """One op of metadata.stat under `hot` opens and closes the shared file, so
    its phase, named by the scenario, reads its op rate in MD ops/s."""
    params = {"files_per_rank": 400, "layout": "shared", "hot": True}
    (spec,) = StatScenario().phases(StatParams.model_validate(params))
    phase = make_phase([(0, 10**9, 0, 400)], name=spec.name)
    record = make_record(phase, scenario="metadata.stat", params=params)
    (part,) = run_view(explore(record)).benchmarks[0].parts
    assert (part.id, part.metrics[0].label, part.points[0].values["ops"]) == (
        "open",
        "Op rate, MD ops/s",
        ("400 MD ops/s", ""),
    )


@pytest.mark.parametrize(
    ("cache", "words"),
    [
        (
            CacheInfo(
                policy="as-is",
                drop_method="none",
                residency_before_pct=41.2345,
                sample_files=12,
                residency_min_pct=0.00157291,
                residency_max_pct=87.6543,
            ),
            (
                "as-is, no drop · 41.2% resident on the first node that measured a "
                "file, over 12 sampled files · min 0.00157% and max 87.7% over nodes"
            ),
        ),
        (
            CacheInfo(
                policy="cold",
                drop_method="fadvise",
                residency_before_pct=0.0,
                sample_files=0,
                residency_min_pct=0.0,
                residency_max_pct=0.0,
            ),
            "cold, dropped by fadvise · no file measured",
        ),
        (
            CacheInfo(
                policy="as-is",
                drop_method="hook",
                residency_before_pct=None,
                residency_unknown="stat of /mnt/x/b0 raised ESTALE",
            ),
            (
                "as-is, dropped by the drop hook · residency unknown: stat of "
                "/mnt/x/b0 raised ESTALE · min and max over nodes not known"
            ),
        ),
    ],
)
def test_repeat_detail_words_the_cache_and_marks_expected_errnos(
    cache: CacheInfo, words: str
) -> None:
    """A repeat's detail gives its phase's cache state, with the lowest and the
    highest residency over its nodes, each residency to 3 significant digits,
    `no file measured` for 0 sampled files, whose 0% measured nothing, and each
    errno of the phase with its count and whether the phase raises it by
    design, as coord.claim's lost rename raises ENOENT."""
    phase = make_phase([(0, 10**9, 0, 400)], name="claim", cache=cache)
    phase = phase.model_copy(update={"errno_counts": {"ENOENT": 5, "EIO": 2}})
    record = make_record(phase, scenario="coord.claim")
    detail = first_detail(explore(record))
    assert detail.cache == words
    assert [e.model_dump() for e in detail.errno or []] == [
        {"errno": "EIO", "count": 2, "expected": False},
        {"errno": "ENOENT", "count": 5, "expected": True},
    ]


def test_cache_words_example_is_what_a_repeat_detail_prints() -> None:
    """The docstring of the job page's cache words gives as its example the
    detail of an `as-is` phase whose first node held all of its 1,000 sampled
    files and whose emptiest node held 0.00157% of them."""
    cache = CacheInfo(
        policy="as-is",
        drop_method="none",
        residency_before_pct=100.0,
        sample_files=1000,
        residency_min_pct=0.00157291,
        residency_max_pct=100.0,
    )
    phase = make_phase([(0, 10**9, 0, 400)], name="claim", cache=cache)
    detail = first_detail(explore(make_record(phase, scenario="coord.claim")))
    words = (
        "as-is, no drop · 100% resident on the first node that measured a file, "
        "over 1,000 sampled files · min 0.00157% and max 100% over nodes"
    )
    assert detail.cache == words
    assert words in " ".join((job_page._cache_text.__doc__ or "").split())


def test_steady_op_rate_is_offered_when_recorded() -> None:
    """A phase with `ops_steady_per_s` adds the steady op rate after the op rate,
    in the phase's op unit. Its 3 s moved no bytes, so neither the throughput
    nor its steady rate of 0 B/s is offered."""
    phase = make_phase([(0, 3 * 10**9, 0, 400)], name="create")
    record = make_record(
        phase.model_copy(update={"ops_steady_per_s": 250.0}),
        scenario="metadata.create",
    )
    (part,) = run_view(explore(record)).benchmarks[0].parts
    assert [(m.id, m.label) for m in part.metrics][:2] == [
        ("ops", "Op rate, MD ops/s"),
        ("steady_ops", "Steady op rate, MD ops/s"),
    ]
    assert part.points[0].values["steady_ops"] == ("250 MD ops/s", "")


def test_steady_throughput_says_why_a_cell_has_none() -> None:
    """Steady throughput follows the throughput, in bytes/s: 250 kB/s for 1 MB
    written evenly over 4 s. A cell whose repeats hold none names each cause
    once, the `throughput_steady_gap` of a 1 s phase, then `not recorded` for a
    record written before PRISM recorded the field."""
    short = write(0, 1, 1, 8192)
    phase = short.phases[0].model_copy(update={"throughput_steady_gap": None})
    older = write(1, 1, 1, 8192).model_copy(update={"phases": [phase]})
    steady = write(2, 1, 1, 32768, op_s=4)
    (part,) = run_view(explore(short, older, steady)).benchmarks[0].parts
    assert [(m.id, m.label) for m in part.metrics][:2] == [
        ("throughput", "Throughput, bytes/s"),
        ("steady_throughput", "Steady throughput, bytes/s"),
    ]
    assert {p.at["block_size"]: p.values["steady_throughput"] for p in part.points} == {
        "8 KiB": ("-", "the phase is under 2 s; not recorded"),
        "32 KiB": ("250.00 kB/s", ""),
    }


@pytest.mark.parametrize(
    ("metric", "v", "unit", "text"),
    [
        (None, 5_410_000, "creates/s", "5.41 ms"),
        ("latency_p99_ns", 5_410_000, "creates/s", "5.41 ms"),
        ("throughput", 1.45e9, "files/s", "1.45 GB/s"),
        ("rate_per_interval_p50", 1.45e9, "files/s", "1.45 GB/s"),
        ("ops", 12_250, "deletes/s", "12,250 deletes/s"),
        ("ops_steady_per_s", 5.4, "listings/s", "5.4 listings/s"),
        ("per_op", 56.14, "creates/s", "56.1"),
        ("per_op", 1234.56, "creates/s", "1,234.6"),
        ("per_op", 0.0023, "creates/s", "0.0023"),
    ],
)
def test_metric_text_formats_each_kind_of_metric(
    metric: str | None, v: float, unit: str, text: str
) -> None:
    """A latency in ns reads as a duration, a rate in bytes per second in the
    largest decimal unit, an op rate in `unit`, and a count per op with one
    decimal and thousands separators from 1, else two significant digits, from a
    run page metric's
    `rate` or from a `cells` field."""
    assert metric_text(metric, v, unit) == text


def on_host(
    record: RunRecord, host: str, server: str, options: dict[str, str]
) -> RunRecord:
    """Return `record` run on `host`, mounting the NFS export `/home` of `server` at
    `/mnt/a` with `options`."""
    target = TargetInfo(
        path_template="/mnt/a",
        path="/mnt/a",
        fs_type="nfs4",
        block_size=4096,
        direct_io_supported=None,
        mount_source=f"{server}:/home",
        mount_options=options,
    )
    ranks = record.ranks.model_copy(update={"nodes": [host], "node_hosts": [host]})
    return record.model_copy(update={"target": target, "ranks": ranks})


@pytest.mark.parametrize(
    ("idle", "broken", "pending", "servers", "options", "strip"),
    [
        (
            (True, True),
            False,
            False,
            ("10.0.0.1", "10.0.0.1"),
            ({}, {}),
            [
                ("ok", "2 of 2 records finished"),
                ("ok", "Timing good in all 2 phases"),
                ("ok", "Idle client: idle on 2 of 2 records"),
                ("ok", "No host drift found"),
            ],
        ),
        (
            (True, None),
            True,
            False,
            ("10.0.0.1", "10.0.0.1"),
            ({}, {}),
            [
                ("warn", "1 of 2 records finished, 1 failed"),
                ("warn", "Timing degraded in its one phase"),
                ("info", "Idle client: idle on 1, unknown on 1 of 2 records"),
                ("ok", "No host drift found"),
            ],
        ),
        (
            (True, True),
            False,
            True,
            ("10.0.0.1", "10.0.0.1"),
            ({}, {}),
            [
                ("warn", "2 of 2 records finished, 1 without final findings"),
                ("ok", "Timing good in all 2 phases"),
                ("ok", "Idle client: idle on 2 of 2 records"),
                ("ok", "No host drift found"),
            ],
        ),
        (
            (False, None),
            False,
            False,
            ("10.0.0.1", "10.0.0.2"),
            ({"nconnect": "8"}, {}),
            [
                ("ok", "2 of 2 records finished"),
                ("ok", "Timing good in all 2 phases"),
                ("warn", "Idle client: busy on 1, unknown on 1 of 2 records"),
                (
                    "warn",
                    (
                        "Mount options differ between hosts: nconnect=8 on 1 host, "
                        "absent on 1 host"
                    ),
                ),
                (
                    "info",
                    (
                        "Hosts reached through 2 server addresses: 10.0.0.1 on 1 host, "
                        "10.0.0.2 on 1 host"
                    ),
                ),
            ],
        ),
    ],
)
def test_strip_names_health_and_host_drift(
    idle: tuple[bool | None, bool | None],
    broken: bool,
    pending: bool,
    servers: tuple[str, str],
    options: tuple[dict[str, str], dict[str, str]],
    strip: list[tuple[str, str]],
) -> None:
    """Two writes on hosts h0 and h1 with client idle `idle`. When `broken`, the
    first write's phase has degraded timing and the second write failed. When
    `pending`, the first write ended without final findings and is the only
    record in that count."""
    records = [
        on_host(write(i, 1, 1, 4096), f"h{i}", servers[i], options[i]).model_copy(
            update={"client_idle": idle[i]}
        )
        for i in range(2)
    ]
    if broken:
        phase = records[0].phases[0].model_copy(update={"timing_quality": "degraded"})
        error = ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0)
        records = [
            records[0].model_copy(update={"phases": [phase]}),
            records[1].model_copy(update={"status": "failed", "error": error}),
        ]
    if pending:
        records[0] = records[0].model_copy(
            update={"teardown": "pending", "findings_complete": False}
        )
    assert run_view(explore(*records)).strip == strip


def test_mount_drift_example_is_the_health_strip_item() -> None:
    """Two writes on hosts h0 and h1, the first mounted with nconnect=8, give the
    mount drift item that docs/dashboards.md quotes as its example."""
    first = on_host(write(0, 1, 1, 4096), "h0", "10.0.0.1", {"nconnect": "8"})
    second = on_host(write(1, 1, 1, 4096), "h1", "10.0.0.2", {})
    first = first.model_copy(update={"client_idle": False})
    item = "Mount options differ between hosts: nconnect=8 on 1 host, absent on 1 host"
    assert ("warn", item) in run_view(explore(first, second)).strip
    doc = (Path(__file__).parents[2] / "docs" / "dashboards.md").read_text()
    assert f"`{item}`" in doc


def test_strip_names_client_drift() -> None:
    """Two writes whose hosts show other versions of the `nfs` module give a
    client drift item in place of "No host drift found"."""
    records = []
    for i, version in enumerate(("1.2.0", "1.2.1")):
        r = on_host(write(i, 1, 1, 4096), f"h{i}", "10.0.0.1", {})
        nfs = {"nfs": ModuleIdentity(version=version, srcversion=None)}
        facts = [f.model_copy(update={"modules": nfs}) for f in r.node_facts or []]
        records.append(r.model_copy(update={"node_facts": facts}))
    assert run_view(explore(*records)).strip[-1] == (
        "warn",
        "Client facts differ between hosts: nfs version 1.2.0 on 1 host, 1.2.1 on 1 host",
    )


def test_strip_names_mixed_toolchain() -> None:
    """Two writes whose hosts ran two git binaries give a mixed toolchain item in
    place of "No host drift found"."""
    records = [
        with_tools(on_host(write(i, 1, 1, 4096), f"h{i}", "10.0.0.1", {}), [git])
        for i, git in enumerate((GIT_2_43, GIT_2_39))
    ]
    assert run_view(explore(*records)).strip[-1] == (
        "warn",
        (
            "Tool binaries differ between nodes or repeats: data.write ranks=1 git: "
            "git version 2.39.3 (cccccccccccc) on 1 host, "
            "git version 2.43.0 (aaaaaaaaaaaa) on 1 host"
        ),
    )


def test_report_writes_a_page_that_loads_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    records = tmp_path / "records"
    records.mkdir()
    unset = write(1, 4, 1, 4096).model_copy(update={"params": {"file_size": [4096]}})
    for r in (write(0, 2, 1, 4096), unset):
        (records / f"{r.run_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    name = "x</script><b>"
    assert main(["report", "--run", f"{name}={records}", "--out", str(out)]) == 0
    capsys.readouterr()
    html = (out / "explorer" / "run.html").read_text()
    links = re.findall(r'(?:src|href)="([^"]*)"', html)
    assert {link.partition("#")[0] for link in links} == {
        "graphs.html",
        "index.html",
        "glossary.html",
        "../evidence.html",
    }
    assert html.count("<script") == 2
    assert "</script><b>" not in html
    embedded = re.search(r'id="run-views">(.*?)</script>', html)
    assert embedded is not None
    (view,) = json.loads(embedded[1])["runs"]
    assert (view["id"], view["name"]) == ("x-script-b", name)
    assert view["benchmarks"][0]["parts"][0]["dims"][:2] == [
        {
            "key": "block_size",
            "label": "block_size",
            "values": ["4 KiB", "not set"],
            "numeric": None,
            "ticks": {},
        },
        {
            "key": "ranks",
            "label": "ranks",
            "values": ["2", "4"],
            "numeric": {"2": 2.0, "4": 4.0},
            "ticks": {"2": ["2 ranks", "1 node × 2"], "4": ["4 ranks", "1 node × 4"]},
        },
    ]


def scale(ticks: list[tuple[str, str]]) -> Callable[[float], float]:
    """Return the map from a pixel to a value of the linear axis whose ticks are
    `(pixel, label)` pairs, through its first and last tick."""

    def value(label: str) -> float:
        number, _, unit = label.partition(" ")
        return float(number.replace(",", "")) * TICK_UNITS[unit]

    (p0, first), (p1, last) = ticks[0], ticks[-1]
    x0, y0, x1, y1 = float(p0), value(first), float(p1), value(last)
    return lambda p: y0 + (p - x0) * (y1 - y0) / (x1 - x0)


def read_chart(svg: dict[str, Any]) -> dict[str, Any]:
    """Return the time `x_end` where the x axis of chart `svg` ends, the value
    `y_end` where its y axis ends, and the `lines`, `dots`, and `bars` that it
    holds, read off its tick labels. Times are in ns, to the ns, and values in the
    chart's unit, to 6 significant digits."""
    kids = svg["children"]
    grid = [k for k in kids if k["attrs"].get("class") == "grid"]
    ticks = [k for k in kids if k["attrs"].get("class") == "ink3"]
    ys = [k["text"] for k in ticks if k["attrs"]["text-anchor"] == "end"]
    fy = scale([(g["attrs"]["y1"], label) for g, label in zip(grid, ys)])
    fx = scale(
        [
            (k["attrs"]["x"], k["text"])
            for k in ticks
            if k["attrs"]["text-anchor"] == "middle"
        ]
    )

    def t(px: str | float) -> int:
        return round(fx(float(px)))

    def v(py: str) -> float:
        return float(f"{fy(float(py)):.6g}")

    chart: dict[str, Any] = {
        "x_end": t(grid[0]["attrs"]["x2"]),
        "y_end": v(grid[-1]["attrs"]["y1"]),
    }
    for k in kids:
        a = k["attrs"]
        if k["tag"] == "polyline":
            pts = [p.split(",") for p in a["points"].split()]
            chart.setdefault("lines", []).append([(t(x), v(y)) for x, y in pts])
        elif k["tag"] == "circle":
            chart.setdefault("dots", []).append((t(a["cx"]), v(a["cy"])))
        elif k["tag"] == "rect":
            x0 = float(a["x"])
            chart.setdefault("bars", []).append(
                (t(x0), t(x0 + float(a["width"])), v(a["y"]))
            )
    return chart


def drawn(html: str, element: str, search: str = "") -> dict[str, Any]:
    """Run the script of page `html` under node at URL query `search`, with the
    job's run id added for a single-job page when `search` names none, as
    `job_search` does. Return the element whose id is `element`, as `fake_dom.js`
    prints it."""
    found: dict[str, Any] = fake_dom.dom(html, element, job_search(html, search))
    return found


@needs_node
def test_answers_close_the_run_page() -> None:
    """The run page ends with Answers and still lists the run's answer lines."""
    html = render_run([explore(*TAILED)])
    assert re.findall(
        r'<(?:section|div) id="(health|view|checks|charts|answers)"', html
    ) == ["health", "view", "checks", "charts", "answers"]
    assert [
        li["children"][0]["text"] for li in drawn(html, "answer-list")["children"]
    ] == [
        (
            "metadata.create: keeps scaling to 2 ranks, reaching 2,000 MD ops/s, "
            "op latency p99 40.0 ms against p50 1.00 ms (40.00x) at ranks 2, "
            "ranks per node 2"
        )
    ]


def timeline(html: str, search: str = "") -> dict[str, Any]:
    """Run the script of page `html` under node, at URL query `search`, and
    return what Over time drew: its `note`, and the `read_chart` of each chart by
    the chart's y label. Its Numbers tables are left to `test_caption_outcomes`."""
    out: dict[str, Any] = {}
    for el in drawn(html, "timeline-charts", search)["children"]:
        if el["tag"] == "p":
            out["note"] = el["text"]
        elif el["tag"] != "details":
            out[el["attrs"]["aria-label"].split(" by ")[0]] = read_chart(el)
    return out


@needs_node
@pytest.mark.parametrize(
    ("wall_ns", "intervals", "note", "drawn"),
    [
        pytest.param(
            127_910_761,
            IntervalRecord(
                width_ns=10**8,
                ops=[2295, 705],
                bytes=[2_295_000, 705_000],
                errors={"EIO": [0, 3]},
                latency_p50_ns=[40_000, 41_000],
                latency_p99_ns=[90_000, 95_000],
            ),
            "the last one ends with the phase at 128 ms, so it is 27.9 ms wide.",
            {
                "Throughput": {
                    "x_end": 127_910_761,
                    "y_end": 25_000_000.0,
                    "dots": [(10**8, 22_950_000.0)],
                },
                "Ops per second": {
                    "x_end": 127_910_761,
                    "y_end": 25_000.0,
                    "dots": [(10**8, 22_950.0)],
                },
                "Op latency": {
                    "x_end": 127_910_761,
                    "y_end": 100_000.0,
                    "lines": [
                        [(10**8, 40_000.0), (127_910_761, 41_000.0)],
                        [(10**8, 90_000.0), (127_910_761, 95_000.0)],
                    ],
                },
                "Errors": {
                    "x_end": 127_910_761,
                    "y_end": 3.0,
                    "bars": [(10**8, 127_910_761, 3.0)],
                },
            },
            id="partial-last-interval",
        ),
        pytest.param(
            301_000_000,
            IntervalRecord(
                width_ns=10**8,
                ops=[4, 5, 6, 1],
                bytes=[40_000, 50_000, 60_000, 500],
                errors={},
                latency_p50_ns=[25_000_000, 20_000_000, 16_000_000, None],
                latency_p99_ns=[None] * 4,
            ),
            "the last one ends with the phase at 301 ms, so it is 1 ms wide.",
            {
                "Throughput": {
                    "x_end": 301_000_000,
                    "y_end": 600_000.0,
                    "lines": [
                        [
                            (10**8, 400_000.0),
                            (2 * 10**8, 500_000.0),
                            (3 * 10**8, 600_000.0),
                        ]
                    ],
                },
                "Ops per second": {
                    "x_end": 301_000_000,
                    "y_end": 60.0,
                    "lines": [[(10**8, 40.0), (2 * 10**8, 50.0), (3 * 10**8, 60.0)]],
                },
                "Op latency": {
                    "x_end": 301_000_000,
                    "y_end": 25_000_000.0,
                    "lines": [
                        [
                            (10**8, 25_000_000.0),
                            (2 * 10**8, 20_000_000.0),
                            (3 * 10**8, 16_000_000.0),
                        ]
                    ],
                },
                "Errors": {"x_end": 301_000_000, "y_end": 1.0},
            },
            id="stonewall-tail",
        ),
        pytest.param(
            1_600_000,
            IntervalRecord(
                width_ns=10**8,
                ops=[16],
                bytes=[2**19],
                errors={},
                latency_p50_ns=[95_000],
                latency_p99_ns=[None],
            ),
            "the last one ends with the phase at 1.6 ms, so it is 1.6 ms wide.",
            {
                "Throughput": {
                    "x_end": 1_600_000,
                    "y_end": 400_000_000.0,
                    "dots": [(1_600_000, 327_680_000.0)],
                },
                "Ops per second": {
                    "x_end": 1_600_000,
                    "y_end": 10_000.0,
                    "dots": [(1_600_000, 10_000.0)],
                },
                "Op latency": {
                    "x_end": 1_600_000,
                    "y_end": 100_000.0,
                    "dots": [(1_600_000, 95_000.0)],
                },
                "Errors": {"x_end": 1_600_000, "y_end": 1.0},
            },
            id="one-interval",
        ),
    ],
)
def test_timeline_draws_each_interval_at_its_true_width(
    wall_ns: int, intervals: IntervalRecord, note: str, drawn: dict[str, Any]
) -> None:
    """The last interval ends at the phase's `wall_ns`, so Over time puts its p50
    and p99 there, draws its error bar from its start to there, ends the x axis
    with the phase, and says how wide the interval is. Throughput and ops per second
    leave a partial last interval out of their points and their y axis, as the
    summary does. So a tail of one op in 1 ms, 1,000 ops/s over its own width,
    leaves the ops axis at 60 ops/s, the fastest full interval. A phase with no
    full interval draws each rate as a dot over its own 1.6 ms, and the ticks of
    its axis read 500 µs apart rather than as rounded seconds."""
    phase = make_phase([(0, wall_ns, sum(intervals.bytes), sum(intervals.ops))])
    record = make_record(phase.model_copy(update={"intervals": intervals}))
    found = timeline(job_html(explore(record)))
    text = found.pop("note")
    assert found == drawn
    assert note in text


@needs_node
def test_timeline_error_bar_titles_word_error_counts() -> None:
    phase = interval_phase([1, 1200], [1000, 1_200_000], 200_000_000, "write-4096")
    assert phase.intervals is not None
    intervals = phase.intervals.model_copy(update={"errors": {"EIO": [1, 1200]}})
    record = make_record(phase.model_copy(update={"intervals": intervals}))
    box = drawn(job_html(explore(record)), "timeline-charts")
    (errors,) = [
        node
        for node in box["children"]
        if node["attrs"].get("aria-label", "").startswith("Errors by ")
    ]
    assert [
        node["children"][0]["text"]
        for node in errors["children"]
        if node["tag"] == "rect" and node["attrs"].get("class") == "crit"
    ] == ["1 error from 0 ns to 100 ms", "1,200 errors from 100 ms to 200 ms"]


@needs_node
def test_timeline_names_why_a_series_is_missing() -> None:
    """Over time says that an older PRISM wrote a record without `intervals`."""
    record = make_record(make_phase([(0, 10**9, 10**6, 4)]))
    assert timeline(job_html(explore(record))) == {
        "note": (
            "Not recorded: this record comes from an older PRISM that kept no "
            "100 ms series."
        )
    }


FIO_NOTE = "Latency over time and slow ops are not recorded: fio timed this phase."


@needs_node
@pytest.mark.parametrize(
    ("update", "search", "drawn"),
    [
        (
            {},
            "?ph=0",
            {
                "fio's 1 s bandwidth log": {
                    "x_end": 10**9,
                    "y_end": 10**10,
                    "dots": [(10**9, 8_192_000_000.0)],
                },
                "note": (
                    "Each point is one full second of the phase, drawn at its end: "
                    f"the bytes fio logged in that second, summed over ranks. "
                    f"{FIO_NOTE}"
                ),
            },
        ),
        (
            {
                "bytes_per_s": (),
                "throughput_steady_gap": "a rank's start is known only to over 10 ms",
            },
            "?ph=0",
            {
                "note": (
                    "fio's 1 s bandwidth log is not drawn: a rank's start is known "
                    f"only to over 10 ms. {FIO_NOTE}"
                )
            },
        ),
        (
            {"bytes_per_s": ()},
            "?ph=0",
            {
                "note": (
                    "fio's 1 s bandwidth log is not drawn: not recorded by this "
                    f"record's build. {FIO_NOTE}"
                )
            },
        ),
        (
            {"wall_ns": 600_000_000},
            "?ph=0",
            {
                "note": (
                    "fio's 1 s bandwidth log is not drawn: the phase is under 1 s. "
                    f"{FIO_NOTE}"
                )
            },
        ),
        (
            {},
            "?ph=1",
            {
                "fio's 1 s bandwidth log": {
                    "x_end": 10**9,
                    "y_end": 10**10,
                    "dots": [(10**9, 8_192_000_000.0)],
                },
                "note": (
                    "Each point is one full second of the phase, drawn at its end: "
                    f"the bytes fio logged in that second, summed over ranks. "
                    f"{FIO_NOTE}"
                ),
            },
        ),
    ],
    ids=["log", "gap", "older-build", "short", "unknown-phase"],
)
def test_fio_timeline_draws_its_bandwidth_log(
    update: dict[str, Any], search: str, drawn: dict[str, Any]
) -> None:
    """fio keeps no 100 ms series, so Over time draws the full seconds of the
    phase's `bytes_per_s`, one second of 8.192 GB here, titled as fio's 1 s
    bandwidth log. Without a full second it says that a phase of 600 ms has
    none, else gives the phase's `throughput_steady_gap`, or says that the
    record's build did not record one. An unknown phase index opens the first phase."""
    record = RunRecord.model_validate_json(FIO.read_text())
    phase = record.phases[0].model_copy(update=update)
    record = record.model_copy(update={"phases": [phase]})
    assert timeline(job_html(explore(record)), search) == drawn


@needs_node
def test_checkpoint_timeline_draws_only_its_slow_ops() -> None:
    """A checkpoint's Over time keeps its slow ops, a dot per 500 ms save at the
    save's start, on a latency chart with no interval line, and offers no Clip
    at p99, as it draws no interval p99."""
    record = ten_intervals("checkpoint.torch_save", "save", HALVES, 10**8)
    html = job_html(explore(record))
    assert timeline(html)["Op latency"] == {
        "x_end": 10**9,
        "y_end": 500_000_000.0,
        "dots": [(0, 500_000_000.0), (500_000_000, 500_000_000.0)],
    }
    zoom = drawn(html, "timeline-zoom")["children"]
    assert [b["text"] for b in zoom] == ["Latency axis", "Log scale"]


def ten_intervals(scenario: str, phase: str, ends: list[int], nbytes: int) -> RunRecord:
    """Return a 1-rank `scenario` record whose phase `phase` does `sum(ends)` ops
    of `nbytes` bytes each in 1 s, `ends[k]` of them ending in 100 ms interval k
    and their bytes spread evenly over the ten intervals, with two slow ops, at 0
    and at 0.5 s."""
    ops = sum(ends)
    measured = interval_phase(ends, [ops * nbytes // 10] * 10, 10**9, phase)
    slow = [
        SlowOpRecord(
            rank=0,
            op_index=i,
            latency_ns=10**9 // ops,
            started_at=T0 + timedelta(seconds=at),
            path=None,
            errno=None,
        )
        for i, at in enumerate((0, 0.5))
    ]
    params = {"file_size": [nbytes]} if scenario.startswith("data.") else {}
    return make_record(
        measured.model_copy(update={"slow_ops": slow}),
        scenario=scenario,
        params=params,
    )


HALVES = [0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
"""Two ops of 500 ms, which end at 0.5 s and at 1 s."""


@needs_node
@pytest.mark.parametrize(
    ("search", "focus", "ranks"),
    [("", "ranks 128, nodes 16", 128), ("?pt=1", "ranks 8, nodes 1", 8)],
    ids=["most-ranks", "url-point"],
)
def test_focus_starts_on_the_point_of_most_ranks(
    search: str, focus: str, ranks: int
) -> None:
    """The summary orders cells by their labels as text, so the point of 128 ranks
    comes before the point of 8, while the Cells view sorts them by value. With no
    `pt` in the URL and no `HEADLINE` held value among the coordinates, the focus
    starts on the point of most ranks, and `?pt=1` focuses the summary's second
    point. Its job's Ranks view holds the rank table, a header and one
    row per rank, in a box whose height the page's CSS bounds."""
    run = explore(write(0, 128, 16, 4096), write(1, 8, 1, 4096))
    points = run_view(run).benchmarks[0].parts[0].points
    assert [p.at["ranks"] for p in points] == ["128", "8"]
    html = render_run([run])
    run_id = points[0 if not search else 1].jobs[0].run_id
    job = job_html(run, run_id)
    box = drawn(job, "ranks-view")["children"][1]
    assert (
        drawn(html, "focus", search)["children"][0]["text"],
        box["attrs"],
        [len(t["children"]) for t in box["children"]],
    ) == (
        (
            f"Focused point: {focus}. Click a mark or a row of the cell table to "
            "focus another."
        ),
        {"class": "rankbox"},
        [ranks + 1],
    )
    assert ".rankbox{max-height:360px;overflow:auto}" in job


@pytest.fixture(scope="module")
def point_build_pages() -> dict[str, tuple[ExplorerRun, str]]:
    """Three repeats per placement at the installed metadata.create version.

    One repeat in the 8-rank cell has no source digest.
    """
    version = load_scenario("metadata.create").version
    records = []
    for ranks, builds in (
        (2, ("aaaaaaaaaaaa",) * 3),
        (4, ("bbbbbbbbbbbb",) * 3),
        (8, ("bbbbbbbbbbbb", None, "bbbbbbbbbbbb")),
    ):
        for digest in builds:
            record = rec("metadata.create", "create", ranks, ranks, 1000)
            records.append(
                record.model_copy(
                    update={
                        "scenario_version": version,
                        "tool": record.tool.model_copy(
                            update={"source_digest": digest}
                        ),
                        "client_idle": True,
                    }
                )
            )
    one_build = [
        r.model_copy(
            update={"tool": r.tool.model_copy(update={"source_digest": "bbbbbbbbbbbb"})}
        )
        for r in records
    ]
    runs = {"mixed-builds": explore(*records), "one-build": explore(*one_build)}
    return {kind: (run, render_run([run])) for kind, run in runs.items()}


def test_points_keep_distinct_builds_in_repeat_order(
    point_build_pages: dict[str, tuple[ExplorerRun, str]],
) -> None:
    """In a mixed part, a repeat without a digest contributes its tool version."""
    run, _ = point_build_pages["mixed-builds"]
    (benchmark,) = run_view(run).benchmarks
    (part,) = benchmark.parts
    assert {p.at["ranks"]: getattr(p, "builds", "missing") for p in part.points} == {
        "2": ["aaaaaaaaaaaa"],
        "4": ["bbbbbbbbbbbb"],
        "8": ["bbbbbbbbbbbb", "0.1.0"],
    }


def test_one_build_payload_omits_builds(
    point_build_pages: dict[str, tuple[ExplorerRun, str]],
) -> None:
    """One build leaves the point's build list empty and the payload unchanged."""
    run, html = point_build_pages["one-build"]
    (benchmark,) = run_view(run).benchmarks
    (part,) = benchmark.parts
    assert {p.at["ranks"]: getattr(p, "builds", []) for p in part.points} == {
        "2": [],
        "4": [],
        "8": [],
    }
    embedded = re.search(r'id="run-views">(.*?)</script>', html)
    assert embedded is not None
    (page,) = json.loads(embedded[1])["runs"]
    (encoded_benchmark,) = page["benchmarks"]
    (encoded_part,) = encoded_benchmark["parts"]
    assert {p["at"]["ranks"]: "builds" in p for p in encoded_part["points"]} == {
        "2": False,
        "4": False,
        "8": False,
    }


@needs_node
@pytest.mark.parametrize(
    ("kind", "last_header", "last_value", "focus"),
    [
        (
            "mixed-builds",
            "Build",
            "bbbbbbbbbbbb, 0.1.0",
            (
                "Focused point: ranks 8, nodes 8, built by bbbbbbbbbbbb, 0.1.0. "
                "Click a mark or a row of the cell table to focus another."
            ),
        ),
        (
            "one-build",
            "Caveats",
            "-",
            (
                "Focused point: ranks 8, nodes 8. Click a mark or a row of the cell "
                "table to focus another."
            ),
        ),
    ],
    ids=["mixed-builds", "one-build"],
)
def test_points_table_and_focus_name_builds_when_they_differ(
    point_build_pages: dict[str, tuple[ExplorerRun, str]],
    kind: str,
    last_header: str,
    last_value: str,
    focus: str,
) -> None:
    """The Build column and focus suffix appear only when the kept points
    come from two or more builds.
    """
    _, html = point_build_pages[kind]
    head, body = drawn(html, "points")["children"]
    headers = [cell["text"] for cell in head["children"][0]["children"]]
    rank_col = headers.index("ranks")
    (largest,) = [
        row["children"]
        for row in body["children"]
        if row["children"][rank_col]["text"] == "8"
    ]
    assert (
        headers[-1],
        "Build" in headers,
        largest[-1]["text"],
        drawn(html, "focus")["children"][0]["text"],
    ) == (last_header, last_header == "Build", last_value, focus)


@needs_node
@pytest.mark.parametrize(
    ("search", "ranks", "build", "focus"),
    [
        pytest.param(
            "?f.ranks=4",
            ["4"],
            False,
            (
                "Focused point: ranks 4, nodes 4. Click a mark or a row of the cell "
                "table to focus another."
            ),
            id="one-build",
        ),
        pytest.param(
            "?f.ranks=2&f.ranks=4",
            ["2", "4"],
            True,
            (
                "Focused point: ranks 2, nodes 2, built by aaaaaaaaaaaa. "
                "Click a mark or a row of the cell table to focus another."
            ),
            id="mixed-builds",
        ),
    ],
)
def test_build_column_reads_only_the_kept_points(
    point_build_pages: dict[str, tuple[ExplorerRun, str]],
    search: str,
    ranks: list[str],
    build: bool,
    focus: str,
) -> None:
    """The Build column and focus suffix use only the points the filters keep."""
    _, html = point_build_pages["mixed-builds"]
    head, body = drawn(html, "points", search)["children"]
    headers = [cell["text"] for cell in head["children"][0]["children"]]
    rank_col = headers.index("ranks")
    assert (
        [r["children"][rank_col]["text"] for r in body["children"]],
        "Build" in headers,
        drawn(html, "focus", search)["children"][0]["text"],
    ) == (ranks, build, focus)


@pytest.mark.parametrize(
    ("records", "at"),
    [
        (
            data(1),
            {
                "ranks": "8",
                "ranks_per_node": "4",
                "file_size": "64 MiB",
                "io_mode": "direct",
            },
        ),
        (
            [
                rec("metadata.list", "list", 2, 2, 100, params={"scan_rate": None}),
                rec("metadata.list", "list", 8, 2, 100, params={"scan_rate": 1000}),
            ],
            {"ranks": "2", "ranks_per_node": "1", "scan_rate": "not set"},
        ),
        (
            [
                rec("swarm.sqlite", "txn", ranks, 2, 500, params=params)
                for ranks, params in (
                    (2, {"share": "private", "journal": "wal"}),
                    (8, {"share": "file", "journal": "delete"}),
                )
            ],
            {"ranks": "2", "ranks_per_node": "1", "journal": "wal", "share": "private"},
        ),
        (
            [write(0, 16, 2, 4096), write(1, 16, 4, 4096), write(2, 8, 8, 4096)],
            {"ranks": "16", "nodes": "4", "ranks_per_node": "4"},
        ),
        (
            [
                rec(
                    "data.write",
                    f"write-{size}",
                    ranks,
                    2,
                    4,
                    nbytes=4 * size,
                    params={"file_size": [size]},
                )
                for size, ranks in ((4096, 2), (65536, 8))
            ],
            {"file_size": "64 KiB", "ranks": "8", "ranks_per_node": "4"},
        ),
    ],
    ids=[
        "held-values",
        "held-unset",
        "held-phase",
        "most-ranks-then-nodes",
        "none-hold",
    ],
)
def test_page_opens_on_the_headline_point(
    records: list[RunRecord], at: dict[str, str]
) -> None:
    """With no point in the URL the page opens on a point that holds the values
    `HEADLINE` holds for its coordinates, or on any point when none does, the one
    of most ranks, then most nodes. data.read holds 64 MiB direct, so of 12 points
    it opens on 64 MiB direct at 8r·2n. metadata.list holds an unset `scan_rate`,
    so it opens on the unpaced point of 2 ranks, not the paced one of 8.
    swarm.sqlite also holds phase `txn`, which is not a coordinate, so it opens on
    share private, journal wal at 2 ranks, not on share file, journal delete at 8.
    At one file size, data.write's held values are no coordinates, so of 16r·2n,
    16r·4n, and 8r·8n it opens on 16r·4n. Over 4 KiB at 2 ranks and 64 KiB at 8,
    no point holds its 64 MiB, so it opens on 64 KiB at 8 ranks, not on the first
    point."""
    (part,) = run_view(explore(*records)).benchmarks[0].parts
    assert part.points[part.focus].at == at


@needs_node
@pytest.mark.parametrize(
    ("scenario", "workload", "synchronized", "first"),
    [
        (
            "checkpoint.dcp_load",
            SYNCED,
            True,
            (
                "note",
                (
                    "Every rank ends each op together, so the load ratios and per-rank "
                    "op times are equal by construction and cannot point to a slow "
                    "rank. A slow rank raises every rank's op time instead."
                ),
            ),
        ),
        (
            "checkpoint.torch_load",
            WorkloadInfo(
                op_unit="one rank's load of a whole checkpoint file",
                synchronized=False,
                param_scale={},
            ),
            False,
            ("rankgrid", ""),
        ),
    ],
    ids=["dcp_load", "torch_load"],
)
def test_synchronized_part_says_its_ranks_cannot_show_a_slow_rank(
    scenario: str,
    workload: WorkloadInfo,
    synchronized: bool,
    first: tuple[str, str],
) -> None:
    """Every rank of a `checkpoint.dcp_load` op ends it at a collective, so its part
    is synchronized and its Ranks view opens with a note that the ranks' numbers
    cannot point to a slow rank. A `checkpoint.torch_load` part is not, and its
    Ranks view opens with the colored strip of its ranks."""
    shares = [(0, 10**9, 10**6, 4), (1, 2 * 10**9, 10**6, 4)]
    record = make_record(make_phase(shares, name="load"), scenario=scenario)
    run = explore(record.model_copy(update={"workload": workload}))
    (part,) = run_view(run).benchmarks[0].parts
    head = drawn(job_html(run), "ranks-view")["children"][0]
    assert (part.synchronized, head["attrs"]["class"], head["text"]) == (
        synchronized,
        *first,
    )


def test_neighbor_role_takes_no_op_meaning_from_the_victim() -> None:
    """The record holds the victim's `workload` only, so the neighbor's part says
    that, not that the record is old."""
    shares = [(0, 10**9, 4096, 4), (0, 10**9, 4096, 4)]
    victim = [
        make_phase(shares, name="write-4096", role="victim", pass_=p)
        for p in ("quiet_pre", "contended")
    ]
    rival = make_phase(shares, first_rank=2, name="read-4096", role="neighbor")
    record = make_record(*victim, rival, params={"files_per_rank": 4})
    neighbor = NeighborSpec(ranks=2, scenario="data.read", params={})
    meaning = WorkloadInfo(
        op_unit="one whole-file write", synchronized=False, param_scale={}
    )
    view = run_view(
        explore(record.model_copy(update={"neighbor": neighbor, "workload": meaning}))
    )
    assert [(b.name, p.id, p.meaning) for b in view.benchmarks for p in b.parts] == [
        (
            "data.read",
            "read-4096 neighbor",
            (
                "Op meaning not recorded: a neighbor job's record says what one op is "
                "for the victim's scenario only, so the page cannot tell whether op "
                "latency is a per-rank completion time."
            ),
        ),
        (
            "data.write",
            "write-4096 victim quiet_pre",
            "One op is one whole-file write.",
        ),
        (
            "data.write",
            "write-4096 victim contended",
            "One op is one whole-file write.",
        ),
    ]


def test_parts_follow_run_order() -> None:
    """A `workflow.conda` record runs `install`, `clone`, and `import` in that
    order, which its parts and its answer line keep, though the summary sorts the
    phases by name."""
    record = make_record(
        *(
            make_phase([(0, 10**9, 0, 4)], name=name)
            for name in ("install", "clone", "import")
        ),
        scenario="workflow.conda",
    )
    (bench,) = run_view(explore(record)).benchmarks
    assert [p.id for p in bench.parts] == ["install", "clone", "import"]
    assert bench.answers[0].startswith("workflow.conda: install ")


@pytest.mark.parametrize(
    ("ops", "fills"),
    [([2, 0], ["mid", "idle"]), ([0, 0], ["mid", "mid"])],
    ids=["one-idle", "all-idle"],
)
def test_idle_fill_marks_a_rank_with_no_op_beside_one_with_ops(
    ops: list[int], fills: list[str]
) -> None:
    """A rank with no op keeps load 1.0. It fills `idle` when another rank of the
    repeat did ops, and the `mid` bin when no rank did."""
    phase = make_phase([(0, 7_500_000, 8192 * n, n) for n in ops])
    ranks = first_detail(explore(make_record(phase))).ranks or []
    assert [(r.fill, r.load) for r in ranks] == [(f, 1.0) for f in fills]


@needs_node
def test_rank_that_did_no_op_reads_no_ops() -> None:
    """Rank 1 of a 2-rank repeat did no op over 1.49 s while rank 0 did 2 in
    7.5 ms. The Ranks view reads `no ops` and that window in its load cell and
    its strip title, so it does not pass for a rank that kept pace, and gives
    each rank's ops without the ranks side file."""
    phase = make_phase([(0, 7_500_000, 8192, 2), (0, 1_490_000_000, 0, 0)])
    run = explore(make_record(phase))
    html = job_html(run)
    strip, box, *_ = drawn(html, "ranks-view")["children"]
    rows = box["children"][0]["children"]
    assert [[c["text"] for c in row["children"]] for row in rows] == [
        ["Rank", "Node", "Load ratio", "Ops"],
        ["0", "0", "1.00", "2"],
        ["1", "0", "no ops, 1.49 s", "0"],
    ]
    assert [c["attrs"]["title"] for c in strip["children"]] == [
        "rank 0 on node 0: load ratio 1.00",
        "rank 1 on node 0: no ops, 1.49 s",
    ]
    assert ".fill-idle{background:var(--axis)}" in html


@needs_node
@pytest.mark.parametrize(
    ("stonewall_ns", "rows", "legend"),
    [
        (
            None,
            [["0", "0", "1.00", "5,290"], ["1", "1", "1.09", "1"]],
            (
                "Blue ranks finished faster than the median rank, and red ranks "
                "slower: under 0.9, 0.9 to 0.97, 0.97 to 1.03, 1.03 to 1.1, 1.1 to "
                "1.5, and 1.5 or more. After"
            ),
        ),
        (
            30 * 10**9,
            [["0", "0", "0.00", "5,290"], ["1", "1", "1.00", "1"]],
            (
                "In this time-limited phase, blue ranks made more ops than the "
                "median rank, and red ranks fewer: under 0.9, 0.9 to 0.97, 0.97 to "
                "1.03, 1.03 to 1.1, 1.1 to 1.5, and 1.5 or more. The median rank "
                "reads 1.00 even when it made few ops. With 2 ranks that made ops, "
                "it is the one with fewer. After"
            ),
        ),
        (
            40 * 10**9,
            [["0", "0", "1.00", "5,290"], ["1", "1", "1.09", "1"]],
            "Blue ranks finished faster than the median rank, and red ranks slower",
        ),
    ],
    ids=["fixed-work", "time-limited", "stonewall-not-reached"],
)
def test_time_limited_ranks_read_in_op_counts(
    stonewall_ns: int | None, rows: list[list[str]], legend: str
) -> None:
    """Rank 0 made 5,290 ops in 30 s and rank 1 one op in 32.7 s. With no
    stonewall, or under a 40 s stonewall that no rank reached, each rank did all
    its work, so the load ratio compares durations, and rank 1 reads 1.09 under a
    legend of finish times. Under a 30 s stonewall both ranks ran to it, so the
    load ratio is the median rank's ops over the rank's: rank 1 is the median of
    2 and reads 1.00 though it made one op, and the legend reads the colors in
    op counts and says why."""
    phase = make_phase(
        [(0, 30 * 10**9, 5290 * 4096, 5290), (1, 32_700_000_000, 4096, 1)],
        stonewall_ns=stonewall_ns,
    )
    view = drawn(job_html(explore(make_record(phase))), "ranks-view")
    table = view["children"][1]["children"][0]
    assert [[c["text"] for c in r["children"]] for r in table["children"][1:]] == rows
    assert view["children"][-1]["text"].startswith(legend)


def test_records_that_disagree_give_no_op_meaning() -> None:
    meanings = [
        WorkloadInfo(op_unit=op, synchronized=False, param_scale={})
        for op in ("one whole-file write", "one block write")
    ]
    records = [
        write(i, 2, 1, 4096).model_copy(update={"workload": w})
        for i, w in enumerate(meanings)
    ]
    (part,) = run_view(explore(*records)).benchmarks[0].parts
    assert part.meaning == (
        "Op meaning differs between the records, so the page cannot tell whether "
        "op latency is a per-rank completion time."
    )


def sweep_by_twos(hour: int, op_s: int) -> RunRecord:
    """Return a `data.write` record of a `node_sweep` of 2 on 5 nodes, one rank per
    node writing 1 MB in `op_s` seconds, so its sub-phases run nodes 0-1, 2-3,
    and 4."""
    start = T0 + timedelta(hours=hour)
    phases = [
        make_phase(
            [(n, op_s * 10**9, 10**6, 4) for n in nodes],
            first_rank=nodes[0],
            name="write-4096",
            started_at=start,
            sweep_nodes=nodes,
        )
        for nodes in ([0, 1], [2, 3], [4])
    ]
    return make_record(
        *phases,
        params={"file_size": [4096], "node_sweep": 2},
        run_id=f"s{hour}",
        started_at=start,
    )


SWEEP_FIXTURE = (
    Path(__file__).parents[1] / "fixtures" / "records" / "sweep-4-nodes.json"
)
PAIR = ("1.00 MB/s", "1.00 MB/s to 2.00 MB/s")


@pytest.mark.parametrize(
    ("records", "nodes", "throughput", "repeats"),
    [
        (
            [RunRecord.model_validate_json(SWEEP_FIXTURE.read_text())],
            ["0", "1", "2", "3"],
            [("335.54 MB/s", "")] * 3 + [("167.77 MB/s", "")],
            1,
        ),
        (
            [sweep_by_twos(0, 1), sweep_by_twos(1, 2)],
            ["0,1", "2,3", "4"],
            [PAIR, PAIR, ("500.00 kB/s", "500.00 kB/s to 1.00 MB/s")],
            2,
        ),
    ],
)
def test_node_sweep_sub_phases_are_points(
    records: list[RunRecord],
    nodes: list[str],
    throughput: list[tuple[str, str]],
    repeats: int,
) -> None:
    (bench,) = run_view(explore(*records)).benchmarks
    (part,) = bench.parts
    assert (bench.name, part.id, part.dims) == (
        "data.write",
        "write",
        [Dim(key="sweep_nodes", label="swept nodes", values=nodes, ticks={})],
    )
    assert [(p.at, p.values["throughput"], p.repeats) for p in part.points] == [
        ({"sweep_nodes": n}, t, repeats) for n, t in zip(nodes, throughput)
    ]


def test_per_node_divides_a_node_sweep_by_its_swept_nodes() -> None:
    """On both scale axes, the per-node rate divides by the nodes in each swept
    sub-phase or by the job's node count for a full-width point."""
    records = [sweep_by_twos(0, 1), sweep_by_twos(1, 2)]
    records.extend(
        write(h, nodes, nodes, 4096, op_s=1, ops=4)
        for nodes, hours in ((2, range(2, 5)), (4, range(5, 8)))
        for h in hours
    )
    (part,) = run_view(explore(*records)).benchmarks[0].parts
    assert {
        sweep.x: [
            [(row.x, row.rate, row.per_node) for row in line.rows]
            for line in sweep.lines
        ]
        for sweep in part.sweeps
    } == {
        "ranks": [
            [("2", "2.00 MB/s", "1.00 MB/s"), ("4", "4.00 MB/s", "1.00 MB/s")],
            [("5 (2 with ops)", "1.00 MB/s", "500.00 kB/s")],
            [("5 (2 with ops)", "1.00 MB/s", "500.00 kB/s")],
            [("5 (1 with ops)", "500.00 kB/s", "500.00 kB/s")],
        ],
        "nodes": [
            [("2", "2.00 MB/s", "1.00 MB/s"), ("4", "4.00 MB/s", "1.00 MB/s")],
            [("5", "1.00 MB/s", "500.00 kB/s")],
            [("5", "1.00 MB/s", "500.00 kB/s")],
            [("5", "500.00 kB/s", "500.00 kB/s")],
        ],
    }


def test_neighbor_role_has_no_ranks_per_node() -> None:
    """The victim runs on nodes 0 and 1 and the neighbor on nodes 2 and 3 of a
    4-node job, so neither role's ranks per node is its ranks over 4."""
    records = []
    for ranks in (4, 8):
        victim = [(r * 2 // ranks, 10**9, 4096, 4) for r in range(ranks)]
        rival = [(2 + r * 2 // ranks, 10**9, 4096, 4) for r in range(ranks)]
        record = make_record(
            make_phase(victim, name="write-4096", role="victim", pass_="contended"),
            make_phase(rival, first_rank=ranks, name="read-4096", role="neighbor"),
            params={"files_per_rank": 4},
            run_id=f"n{ranks}",
        )
        neighbor = NeighborSpec(ranks=ranks, scenario="data.read", params={})
        records.append(record.model_copy(update={"neighbor": neighbor}))
    view = run_view(explore(*records))
    assert [
        (p.id, p.dims, [pt.at for pt in p.points])
        for b in view.benchmarks
        for p in b.parts
    ] == [
        (
            part,
            [
                Dim(
                    key="ranks",
                    label="ranks",
                    values=["4", "8"],
                    numeric={"4": 4.0, "8": 8.0},
                ),
                Dim(key=f"{side}.ranks", label=f"{side} ranks", values=["4", "8"]),
            ],
            [{"ranks": n, f"{side}.ranks": n} for n in ("8", "4")],
        )
        for part, side in (
            ("read-4096 neighbor", "victim"),
            ("write-4096 victim contended", "neighbor"),
        )
    ]


def test_neighbor_role_takes_no_scaling_from_the_victim() -> None:
    """The victim's `param_scale` says nothing of the neighbor's `data.read`, so the
    neighbor's scaling line says that, not that the records are old."""
    records = []
    work = WEAK.model_copy(update={"param_scale": {"files_per_rank": "per_rank"}})
    for ranks in (4, 8):
        victim = [(0, 10**9, 4096, 4)] * 2
        rival = [(1, 10**9, 4096, 4)] * ranks
        record = make_record(
            make_phase(victim, name="write-4096", role="victim", pass_="contended"),
            make_phase(rival, first_rank=2, name="read-4096", role="neighbor"),
            params={"files_per_rank": 4},
            run_id=f"n{ranks}",
        )
        neighbor = NeighborSpec(ranks=ranks, scenario="data.read", params={})
        records.append(
            record.model_copy(update={"neighbor": neighbor, "workload": work})
        )
    part = run_view(explore(*records)).benchmarks[0].parts[0]
    (sweep,) = part.sweeps
    held = (
        "Scaling not recorded: a neighbor job's record gives param scaling for the "
        "victim's scenario only"
    )
    assert (part.id, sweep.x, [ln.held for ln in sweep.lines]) == (
        "read-4096 neighbor",
        "ranks",
        [held],
    )


def test_run_checks_keep_cells_whose_params_share_a_display_label() -> None:
    """Two workspace paths with different `ranks=` words both display as
    `workspace_target=/path`, on separate check lines with their own counts.
    `/control` keeps its own label and count."""
    records = [
        make_record(
            make_phase([(0, 10**9, 0, 100)], name="steady"),
            scenario="agent.session",
            run_id=f"check-{i}",
            params={"share": "file", "workspace_target": value},
            semantics=(check("atomic_replace", True, i),),
        )
        for i, value in enumerate(("/path ranks=a", "/path ranks=b", "/control"), 1)
    ]
    view = run_view(explore(*records))
    assert sorted((r.cell, r.checked) for r in view.benchmarks[0].checks) == [
        ("workspace_target=/control", 3),
        ("workspace_target=/path", 1),
        ("workspace_target=/path", 2),
    ]


def test_fio_direction_parts_point_to_the_whole_phase() -> None:
    """The read and write parts of a fio phase hold that direction's latency only,
    so they name the `all` part, whose job phase holds the per-rank shares."""
    run = explore(RunRecord.model_validate_json(FIO.read_text()))
    fio = run_view(run)
    rows = [(p.id, p.whole) for b in fio.benchmarks for p in b.parts]
    assert rows == [
        ("read-and-write-80", None),
        ("read-and-write-80 read", "read-and-write-80"),
        ("read-and-write-80 write", "read-and-write-80"),
    ]
    [phase] = job_of(run).phases
    assert (phase.label, phase.detail.ranks is None) == ("read-and-write-80", False)


def test_run_page_adds_its_lead_and_targets_to_the_run_benchmarks() -> None:
    """The run page holds the benchmarks that the text report and the compare
    page read, and opens on data.write: both benchmarks rank and have one record,
    and data.write comes first in selector order.
    The benchmarks list the jobs of each point."""
    records = [
        RunRecord.model_validate_json((FIO.parent / name).read_text())
        for name in ("fio-mixed.json", "sweep-4-nodes.json")
    ]
    run = explore(*records)
    view = run_view(run)
    assert (view.lead, view.targets, [b.name for b in view.benchmarks]) == (
        "data.write",
        ["ext4 /dev/loop0 at /mnt/fixture"],
        ["data.write", "fio.job"],
    )
    assert view.benchmarks == run_benchmarks(run)
    assert [
        (
            b.name,
            [
                (
                    p.id,
                    [[(d.run_id, d.phase_index) for d in pt.jobs] for pt in p.points],
                )
                for p in b.parts
            ],
        )
        for b in view.benchmarks
    ] == [
        (
            "data.write",
            [
                (
                    "write",
                    [
                        [("data.write-20261001T120000Z-00000000", 0)],
                        [("data.write-20261001T120000Z-00000000", 1)],
                        [("data.write-20261001T120000Z-00000000", 2)],
                        [("data.write-20261001T120000Z-00000000", 3)],
                    ],
                )
            ],
        ),
        (
            "fio.job",
            [
                ("read-and-write-80", [[("fio.job-20260928T120000Z-0000000b", 0)]]),
                (
                    "read-and-write-80 read",
                    [[("fio.job-20260928T120000Z-0000000b", 0)]],
                ),
                (
                    "read-and-write-80 write",
                    [[("fio.job-20260928T120000Z-0000000b", 0)]],
                ),
            ],
        ),
    ]


def test_only_the_job_files_build_the_detail_of_each_repeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job page builds the detail of each repeat once.
    The compare page and the text report's answers show no detail and build none."""
    records = [write(0, 1, 1, 4096), write(1, 1, 1, 4096)]
    records = [
        r.model_copy(update={"run_id": f"data.write-20260928T120000Z-{i:08x}"})
        for i, r in enumerate(records)
    ]
    run = explore(*records)
    detail = job_page._detail
    calls = 0

    def count_detail(
        rep: ExplorerRepeat,
        record: ExplorerRecord,
        judged: Literal["throughput_bps", "ops_per_s"],
    ) -> Detail:
        nonlocal calls
        calls += 1
        return detail(rep, record, judged)

    monkeypatch.setattr(job_page, "_detail", count_detail)
    render_answers(build_summary(records), {f"{r.run_id}.json": r for r in records})
    answer_calls = calls
    calls = 0
    compare_view([run], build_summary(records))
    compare_calls = calls
    calls = 0
    render_run([run])
    assert calls == 0
    export(
        build_summary(records),
        {tmp_path / f"{r.run_id}.json": r for r in records},
        tmp_path / "out",
        build_disclosure(records),
    )
    assert (answer_calls, compare_calls, calls) == (0, 0, 2)


def test_fio_section_of_one_direction_has_one_part() -> None:
    """A fio section that only reads gets one part, since a read part would repeat
    its numbers. The rw section keeps its read and write parts."""
    record = RunRecord.model_validate_json(FIO.read_text())
    (mixed,) = record.phases
    read = (mixed.directions or {})["read"]
    reads = mixed.model_copy(
        update={
            "name": "read-iops",
            "directions": {"read": read},
            "bytes": read.bytes,
            "ops": read.ops,
            "throughput_bps": read.throughput_bps,
            "ops_per_s": read.ops_per_s,
            "latency": read.latency,
            "per_rank": [
                r.model_copy(update={"bytes": read.bytes, "ops": read.ops})
                for r in mixed.per_rank
            ],
        }
    )
    view = run_view(explore(record.model_copy(update={"phases": [mixed, reads]})))
    (bench,) = view.benchmarks
    assert [p.id for p in bench.parts] == [
        "read-and-write-80",
        "read-and-write-80 read",
        "read-and-write-80 write",
        "read-iops",
    ]
    assert "read-iops read" not in bench.answers[0]


def beside(
    run_id: str,
    victim: str = "metadata.create",
    ranks: int = 2,
    size: int = 4096,
    **update: Any,
) -> RunRecord:
    """Return a record of a 2-rank `victim` job, its `files_per_rank` 10, beside a
    `data.write` neighbor of `ranks` ranks writing `size`-byte files, with
    `update`."""
    idle = [(0, 10**9, 0, 4)] * 2
    record = make_record(
        make_phase(idle, name=victim.split(".")[1], role="victim", pass_="contended"),
        make_phase(
            [(1, 10**9, size, 4)] * ranks,
            first_rank=2,
            name=f"write-{size}",
            role="neighbor",
        ),
        scenario=victim,
        params={"files_per_rank": 10},
        run_id=run_id,
    )
    neighbor = NeighborSpec(
        ranks=ranks, scenario="data.write", params={"file_size": [size]}
    )
    return record.model_copy(update={"neighbor": neighbor, **update})


def other_dim(
    key: str, label: str, values: list[str], numeric: dict[str, float] | None = None
) -> list[Dim]:
    return [Dim(key=key, label=label, values=values, numeric=numeric)]


@pytest.mark.parametrize(
    ("records", "dims"),
    [
        pytest.param(
            [beside("a", ranks=2), beside("b", ranks=4)],
            {
                ("data.write", "write neighbor"): other_dim(
                    "ranks", "ranks", ["2", "4"], {"2": 2.0, "4": 4.0}
                ),
                ("metadata.create", "create victim contended"): other_dim(
                    "neighbor.ranks", "neighbor ranks", ["2", "4"]
                ),
            },
            id="neighbor-ranks",
        ),
        pytest.param(
            [beside("a"), beside("b", size=8192)],
            {
                ("data.write", "write neighbor"): other_dim(
                    "file_size",
                    "file_size",
                    ["4 KiB", "8 KiB"],
                    {"4 KiB": 4096.0, "8 KiB": 8192.0},
                ),
                ("metadata.create", "create victim contended"): other_dim(
                    "neighbor.file_size", "neighbor file_size", ["4 KiB", "8 KiB"]
                ),
            },
            id="neighbor-params",
        ),
        pytest.param(
            [beside("a"), beside("b", "metadata.list")],
            {
                ("data.write", "write neighbor"): other_dim(
                    "victim.scenario",
                    "victim scenario",
                    ["metadata.list", "metadata.create"],
                ),
                ("metadata.create", "create victim contended"): [],
                ("metadata.list", "list victim contended"): [],
            },
            id="shared-neighbor",
        ),
        pytest.param(
            [
                beside("a", scenario_version=1, neighbor_version=3),
                beside("b", scenario_version=1, neighbor_version=2),
            ],
            {
                ("data.write", "write neighbor"): other_dim(
                    "scenario_version", "scenario version", ["2", "3"]
                ),
                ("metadata.create", "create victim contended"): other_dim(
                    "neighbor.scenario_version", "neighbor scenario version", ["2", "3"]
                ),
            },
            id="neighbor-version",
        ),
    ],
)
def test_role_points_name_the_other_role(
    records: list[RunRecord], dims: dict[tuple[str, str], list[Dim]]
) -> None:
    """Cells of one role that differ only in the job on the other side get that
    job's settings as coordinates, so no two points of a part look alike."""
    view = run_view(explore(*records))
    parts = [(b.name, p) for b in view.benchmarks for p in b.parts]
    assert {(name, p.id): p.dims for name, p in parts} == dims
    assert [len({json.dumps(pt.at) for pt in p.points}) for _, p in parts] == [
        len(p.points) for _, p in parts
    ]


def test_points_alike_in_every_coordinate_add_the_cell() -> None:
    """Two jobs that differ only in where the neighbor runs, which the run's
    document does not carry, tell their points apart by the summary's cell."""
    spec = NeighborSpec(ranks=2, scenario="data.write")
    run = explore(
        beside("a", neighbor=spec),
        beside("b", neighbor=spec.model_copy(update={"placement": "same_nodes"})),
    )
    for bench in run_view(run).benchmarks:
        (part,) = bench.parts
        assert [d.key for d in part.dims] == ["cell"]
        assert sorted(p.at["cell"] for p in part.points) == sorted(
            {c.summary.cell for c in run.cells}
        )


NFS = TargetInfo(
    path_template="/mnt/nfs",
    path="/mnt/nfs",
    fs_type="nfs4",
    block_size=4096,
    direct_io_supported=None,
    mount_source="10.0.0.1:/home",
    mount_options={},
)


@pytest.mark.parametrize(
    ("update", "dim"),
    [
        (
            [{}, {"target": NFS}],
            Dim(
                key="target",
                label="target",
                values=["nfs4:/mnt/nfs", "ext4:/mnt/fixture"],
                ticks={},
            ),
        ),
        (
            [{"scenario_version": 10}, {"scenario_version": 2}],
            Dim(
                key="scenario_version",
                label="scenario version",
                values=["2", "10"],
                ticks={},
            ),
        ),
    ],
)
def test_target_and_scenario_version_keep_points_apart(
    update: list[dict[str, Any]], dim: Dim
) -> None:
    records = [write(i, 2, 1, 4096).model_copy(update=u) for i, u in enumerate(update)]
    (bench,) = run_view(explore(*records)).benchmarks
    (part,) = bench.parts
    assert part.dims == [dim]
    assert sorted(p.at[dim.key] for p in part.points) == sorted(dim.values)


WEAK = WorkloadInfo(
    op_unit="one whole-file write",
    synchronized=False,
    param_scale={"file_size": "per_rank"},
)


_CAVEAT_PHASE: dict[str, dict[str, Any]] = {
    "degraded timing": {"timing_quality": "degraded"},
    "work exhausted": {"stonewall_ns": 10**9, "exhausted_ranks": 1},
    "imbalanced": {"concurrency_ratio": 0.5},
}


def scaled(
    hour: int,
    ranks: int,
    op_s: int,
    busy: bool = False,
    ops: int = 100,
    caveat: str | None = None,
) -> RunRecord:
    """Return a `write` record whose ranks each write 1 MB in `ops` ops over `op_s`
    seconds, so its op rate is `ops * ranks / op_s` files/s and its p99 `op_s` * 10
    ms when `ops` is 100. `caveat` names a phase caveat the record gets, `busy
    client` included."""
    r = write(hour, ranks, 1, 4096, op_s=op_s, ops=ops)
    phases = [r.phases[0].model_copy(update=_CAVEAT_PHASE.get(caveat or "", {}))]
    busy = busy or caveat == "busy client"
    return r.model_copy(
        update={"workload": WEAK, "client_idle": not busy, "phases": phases}
    )


@pytest.mark.parametrize(
    ("four", "row", "knee"),
    [
        (
            [4, 4, 4],
            ("4", "100 files/s", "100 files/s", "25%", "40.0 ms (4.00x)", True),
            (
                "First supported decrease from 2 to 4 ranks: the rate falls 50%, "
                "beyond the spread"
            ),
        ),
        (
            [1, 4, 4],
            ("4", "100 files/s", "100 files/s", "25%", "40.0 ms (4.00x)", True),
            "No supported decrease below 8 ranks: no step falls beyond the spread",
        ),
    ],
    ids=["fall", "within_spread"],
)
def test_scaling_table_skips_hollow_points(
    four: list[int], row: tuple[str, str, str, str, str, bool], knee: str
) -> None:
    records = [scaled(i, 1, 1) for i in range(3)]
    records += [scaled(3 + i, 2, 1) for i in range(3)]
    records += [scaled(6 + i, 4, op_s) for i, op_s in enumerate(four)]
    records += [scaled(9, 8, 1, caveat="degraded timing")]
    records += [scaled(10, 8, 1), scaled(11, 8, 1)]
    records += [scaled(12, 16, 1), scaled(13, 16, 1)]
    part = run_view(explore(*records)).benchmarks[0].parts[0]
    (sweep,) = part.sweeps
    (line,) = sweep.lines
    assert (sweep.x, sweep.drop) == ("ranks", ["nodes", "ranks_per_node"])
    assert [
        (r.x, r.rate, r.per_node, r.efficiency, r.p99, r.solid) for r in line.rows
    ] == [
        ("1", "100 files/s", "100 files/s", "100%", "10.0 ms (1.00x)", True),
        ("2", "200 files/s", "200 files/s", "100%", "10.0 ms (1.00x)", True),
        row,
        ("8", "800 files/s", "800 files/s", "100%", "10.0 ms (1.00x)", False),
        ("16", "1,600 files/s", "1,600 files/s", "100%", "10.0 ms (1.00x)", False),
    ]
    assert (line.held, line.peak, line.knee, line.past) == (
        "Weak scaling: file_size 4 KiB each, fixed",
        "Peak below 8 ranks, where the point is hollow: 200 files/s at 2 ranks",
        knee,
        (
            "From 8 ranks on, 2 hollow points read 800 files/s to 1,600 files/s, "
            "2 to 3 repeats"
        ),
    )
    points = {p.at["ranks"]: (p.caveats, p.solid) for p in part.points}
    assert (points["8"], points["16"]) == (("degraded timing", False), ("", False))


@pytest.fixture
def node_scaling_run() -> ExplorerRun:
    """4 ranks per node, 3 repeats at 2 and 4 nodes and 1 repeat at 8 and 16 nodes, at
    800, 1,600, 1,600, and 1,600 files/s."""
    records: list[RunRecord] = []
    for nodes, op_s, repeats in ((2, 1, 3), (4, 1, 3), (8, 2, 1), (16, 4, 1)):
        for _ in range(repeats):
            r = write(len(records), 4 * nodes, nodes, 4096, op_s=op_s, ops=100)
            records.append(
                r.model_copy(
                    update={
                        "workload": WEAK,
                        "client_idle": True,
                        "phases": r.phases[:1],
                    }
                )
            )
    return explore(*records)


def test_scaling_names_the_gap_and_rates_per_node(
    node_scaling_run: ExplorerRun,
) -> None:
    """Along each axis the peak and the knee name the line's first hollow point before
    the value or the reason, the line describes the hollow points from there on, and
    each row gives its rate over its node count."""
    part = run_view(node_scaling_run).benchmarks[0].parts[0]
    assert {
        sweep.x: [
            (
                line.peak,
                line.knee,
                line.past,
                line.peak_at,
                [r.per_node for r in line.rows],
            )
            for line in sweep.lines
        ]
        for sweep in part.sweeps
    } == {
        "nodes": [
            (
                (
                    "Peak below 8 nodes, where the point is hollow: "
                    "1,600 files/s at 4 nodes"
                ),
                "No supported decrease below 8 nodes: no step falls beyond the spread",
                "From 8 nodes on, 2 hollow points read 1,600 files/s, 1 repeat each",
                "1,600 files/s at 4 nodes, below 8 nodes, where the point is hollow",
                ["400 files/s", "400 files/s", "200 files/s", "100 files/s"],
            )
        ],
        "ranks": [
            (
                (
                    "Peak below 32 ranks, where the point is hollow: "
                    "1,600 files/s at 16 ranks"
                ),
                "No supported decrease below 32 ranks: no step falls beyond the spread",
                "From 32 ranks on, 2 hollow points read 1,600 files/s, 1 repeat each",
                "1,600 files/s at 16 ranks, below 32 ranks, where the point is hollow",
                ["400 files/s", "400 files/s", "200 files/s", "100 files/s"],
            )
        ],
    }


@needs_node
def test_scaling_table_shows_per_node_and_past_the_gap(
    node_scaling_run: ExplorerRun,
) -> None:
    """The table puts the per-node column right after the rate and the gain column
    right after the efficiency, a step to a point of 1 repeat naming that count,
    and its caption ends with the hollow points past the gap."""
    (table,) = drawn(render_run([node_scaling_run]), "scaling", "?x=nodes")["children"]
    caption, head, *rows = table["children"]
    assert [th["text"] for th in head["children"]] == [
        "Nodes",
        "Op rate, files/s, median",
        "Per node, median",
        "Efficiency vs the first point",
        "Gain per added node",
        "Op latency p99, median (vs the first point)",
        "Counts toward peak and knee",
    ]
    assert [
        (r["children"][2]["text"], r["children"][2]["attrs"]["class"]) for r in rows
    ] == [
        ("400 files/s", "num"),
        ("400 files/s", "num"),
        ("200 files/s", "num"),
        ("100 files/s", "num"),
    ]
    assert [r["children"][4]["text"] for r in rows] == [
        "-",
        "100%",
        "0%, 1 repeat",
        "0%, 1 repeat",
    ]
    assert caption["text"].endswith(
        "From 8 nodes on, 2 hollow points read 1,600 files/s, 1 repeat each."
    )


def test_scaling_line_that_starts_hollow() -> None:
    """A line whose first point is hollow says that it starts there and has no peak
    or knee."""
    records = [scaled(0, 1, 1)]
    records += [scaled(i, 2, 1) for i in range(1, 4)]
    records += [scaled(i, 4, 1) for i in range(4, 7)]
    (sweep,) = run_view(explore(*records)).benchmarks[0].parts[0].sweeps
    (line,) = sweep.lines
    assert (line.peak, line.knee, line.past, line.peak_at) == (
        "No peak or knee: the line starts at 1 rank, where the point is hollow",
        "",
        "From 1 rank on, 1 hollow point reads 100 files/s, 1 repeat",
        None,
    )


@pytest.mark.parametrize("version", [1, 2])
def test_lost_level_of_an_old_scenario_version_joins_its_line(version: int) -> None:
    """`metadata.create` gained `api` after version 1, so its version 1 records
    key as `api` `posix`. The 4-rank level, whose one record failed, joins the
    ranks line of the levels at 1 and 2 ranks at either version."""
    records = []
    for hour, ranks in enumerate((1, 2, 4)):
        start = T0 + timedelta(hours=hour)
        phase = make_phase([(0, 10**9, 0, 4)] * ranks, name="create", started_at=start)
        records.append(
            make_record(
                phase, scenario="metadata.create", params={}, started_at=start
            ).model_copy(update={"scenario_version": version})
        )
    records[-1] = records[-1].model_copy(
        update={
            "status": "failed",
            "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="EIO", rank=0),
            "phases": [],
        }
    )
    run = explore(*records)
    part = run_view(run).benchmarks[0].parts[0]
    sweep = next(sweep for sweep in part.sweeps if sweep.x == "ranks")
    (line,) = sweep.lines
    assert [(row.x, row.rate) for row in line.rows] == [
        ("1", "4.0 MD ops/s"),
        ("2", "8.0 MD ops/s"),
        ("4", "none: every record failed (io_error)"),
    ]


def test_node_sweep_points_hold_the_defaults_of_their_scenario_version() -> None:
    """`Params.added_at_defaults` gives `data.read` version 8 the defaults of
    `read_fraction`, `access`, and `range_bytes`, so a version 8 record that
    lacks them holds those defaults. The points of such a node sweep and of a
    plain record that holds the defaults then differ only in the node sweep and
    its placement, not in `read_fraction` or `access`."""
    start = T0 + timedelta(hours=1)
    sweep = make_record(
        *(
            make_phase(
                [(n, 10**9, 10**6, 4)],
                first_rank=n,
                name="list",
                started_at=T0,
                sweep_nodes=[n],
            )
            for n in (0, 1)
        ),
        scenario="data.read",
        params={"file_size": [4096], "list": True, "node_sweep": 1},
        run_id="s0",
    ).model_copy(update={"scenario_version": 8})
    plain = make_record(
        make_phase([(0, 10**9, 10**6, 4)] * 2, name="list", started_at=start),
        scenario="data.read",
        params={
            "file_size": [4096],
            "list": True,
            "read_fraction": 1.0,
            "access": "sequential",
            "range_bytes": None,
        },
        run_id="p0",
        started_at=start,
    ).model_copy(update={"scenario_version": 8})
    (bench,) = run_view(explore(sweep, plain)).benchmarks
    (part,) = bench.parts
    assert [(d.key, d.values) for d in part.dims] == [
        ("nodes", ["1", "2"]),
        ("ranks_per_node", ["1", "2"]),
        ("node_sweep", ["1", "not set"]),
        ("sweep_nodes", ["0", "1", "not set"]),
    ]


_CREEP_LEVELS = ((1, 100, 1, 3), (2, 100, 1, 3), (8, 55, 2, 3))


def _node_gain_run(levels: tuple[tuple[int, int, int, int], ...]) -> ExplorerRun:
    """Return a run of `write` records at one rank per node: for each level
    `(nodes, ops, op_s, repeats)`, `repeats` records on `nodes` nodes whose ranks
    each write 1 MB in `ops` ops over `op_s` seconds."""
    records: list[RunRecord] = []
    for nodes, ops, op_s, repeats in levels:
        for _ in range(repeats):
            r = write(len(records), nodes, nodes, 4096, op_s=op_s, ops=ops)
            records.append(
                r.model_copy(
                    update={
                        "workload": WEAK,
                        "client_idle": True,
                        "phases": r.phases[:1],
                    }
                )
            )
    return explore(*records)


@pytest.mark.parametrize(
    ("levels", "knee", "rows"),
    [
        (
            _CREEP_LEVELS,
            "No supported decrease: no step falls beyond the spread",
            [
                ("1", "100 files/s", "100 files/s", "-"),
                ("2", "200 files/s", "100 files/s", "100%"),
                ("8", "220 files/s", "27.5 files/s", "3%"),
            ],
        ),
        (
            ((1, 100, 1, 3), (2, 100, 1, 3), (4, 100, 1, 3)),
            "No supported decrease: no step falls beyond the spread",
            [
                ("1", "100 files/s", "100 files/s", "-"),
                ("2", "200 files/s", "100 files/s", "100%"),
                ("4", "400 files/s", "100 files/s", "100%"),
            ],
        ),
        (
            ((1, 100, 1, 3), (2, 100, 1, 3), (4, 75, 1, 1)),
            "No supported decrease below 4 nodes: no step falls beyond the spread",
            [
                ("1", "100 files/s", "100 files/s", "-"),
                ("2", "200 files/s", "100 files/s", "100%"),
                ("4", "300 files/s", "75.0 files/s", "50%, 1 repeat"),
            ],
        ),
    ],
    ids=["creep", "doubles", "single"],
)
def test_scaling_gain_per_added_node(
    levels: tuple[tuple[int, int, int, int], ...],
    knee: str,
    rows: list[tuple[str, str, str, str]],
) -> None:
    """A rate that rises from 200 to 220 files/s between 2 and 8 nodes, while its
    rate per node falls from 100 to 27.5 files/s, names no supported decrease, and
    its gain says each added node added 3% of the rate per node at 2 nodes. A line
    that doubles reads 100% at each step, and a step to a point of 1 repeat names
    that count."""
    part = run_view(_node_gain_run(levels)).benchmarks[0].parts[0]
    (line,) = next(s for s in part.sweeps if s.x == "nodes").lines
    assert line.knee == knee
    assert [(r.x, r.rate, r.per_node, r.gain) for r in line.rows] == rows


@needs_node
def test_scaling_table_gain_column() -> None:
    """Along ranks the table heads its gain column per added rank, right after
    the efficiency, and its caption names no supported decrease."""
    run = _node_gain_run(_CREEP_LEVELS)
    (table,) = drawn(render_run([run]), "scaling", "?x=ranks")["children"]
    caption, head, *rows = table["children"]
    assert [th["text"] for th in head["children"]] == [
        "Ranks",
        "Op rate, files/s, median",
        "Per node, median",
        "Efficiency vs the first point",
        "Gain per added rank",
        "Op latency p99, median (vs the first point)",
        "Counts toward peak and knee",
    ]
    assert [r["children"][4]["text"] for r in rows] == ["-", "100%", "3%"]
    assert caption["text"].endswith(
        "No supported decrease: no step falls beyond the spread."
    )


def test_knee_words_name_the_first_supported_decrease() -> None:
    """The scaling table's knee text names the first supported decrease or says
    there is none, and docs/dashboards.md quotes both texts. The table's note, the
    glossary's Knee entry, and docs/dashboards.md say that the knee finds where the
    rate first falls, not where it flattens, and none of them reads `No knee` or
    `Knee at`. The page's keeps-scaling clause bullet reads `With no supported
    decrease`."""
    records = [
        scaled(3 * i + repeat, ranks, op_s)
        for i, (ranks, op_s) in enumerate(((1, 1), (2, 1), (4, 4)))
        for repeat in range(3)
    ]
    run = explore(*records)
    (fall,) = run_view(run).benchmarks[0].parts[0].sweeps[0].lines
    part = run_view(_node_gain_run(_CREEP_LEVELS)).benchmarks[0].parts[0]
    (creep,) = next(s for s in part.sweeps if s.x == "nodes").lines
    assert (fall.knee, creep.knee) == (
        "First supported decrease from 2 to 4 ranks: the rate falls 50%, beyond the spread",
        "No supported decrease: no step falls beyond the spread",
    )

    root = Path(__file__).resolve().parents[2]
    docs = (root / "docs" / "dashboards.md").read_text()
    lines = docs.splitlines()
    [scaling] = [line for line in lines if line.startswith("- **Scaling table.**")]
    assert f"`{fall.knee}`" in scaling
    assert f"`{creep.knee}`" in scaling
    html = render_run([run])
    [note] = re.findall(r'<p class="note" id="scaling-note">(.*?)</p>', html)
    texts = {
        "docs/dashboards.md": scaling,
        "scaling note": note,
        "glossary Knee": GLOSSARY["Knee"],
    }
    assert {
        where: (
            "first supported decrease" in text.lower(),
            "not where it flattens" in text,
        )
        for where, text in texts.items()
    } == dict.fromkeys(texts, (True, True))
    assert {
        where: [old for old in ("No knee", "Knee at") if old in text]
        for where, text in (texts | {"docs/dashboards.md": docs}).items()
    } == {where: [] for where in texts}
    [clause] = [
        line
        for line in lines
        if line.startswith("- With no ") and "keeps scaling" in line
    ]
    assert clause.startswith("- With no supported decrease, ")


_HOLLOW = (
    "Peak below 2 ranks, where the point is hollow: 100 files/s at 1 rank",
    (
        "No supported decrease: fewer than 2 solid points below 2 ranks, "
        "where the point is hollow"
    ),
)
_PAST_THREE = "From 2 ranks on, 1 hollow point reads 300 files/s, 3 repeats"
_PAST_TWO = "From 2 ranks on, 1 hollow point reads 300 files/s, 2 repeats"
_COUNTED = (
    "Peak 300 files/s at 2 ranks",
    "First supported decrease from 2 to 4 ranks: the rate falls 60%, beyond the spread",
)


@pytest.mark.parametrize(
    ("ops", "caveat", "peak_knee", "past", "gains"),
    [
        ([150] * 3, "busy client", _COUNTED, "", ["-", "200%", "-60%"]),
        ([150] * 3, "degraded timing", _HOLLOW, _PAST_THREE, ["-", "-", "-"]),
        ([150] * 3, "work exhausted", _HOLLOW, _PAST_THREE, ["-", "-", "-"]),
        (
            [150] * 2,
            None,
            _HOLLOW,
            _PAST_TWO,
            ["-", "200%, 2 repeats", "-60%, 2 repeats"],
        ),
        (
            [150] * 2,
            "imbalanced",
            _HOLLOW,
            _PAST_TWO,
            ["-", "200%, 2 repeats", "-60%, 2 repeats"],
        ),
        ([150] * 3, "imbalanced", _COUNTED, "", ["-", "200%", "-60%"]),
        ([150] * 3, None, _COUNTED, "", ["-", "200%", "-60%"]),
    ],
)
def test_peak_and_knee_stop_at_a_hollow_point(
    ops: list[int],
    caveat: str | None,
    peak_knee: tuple[str, str],
    past: str,
    gains: list[str],
) -> None:
    """Between 100 files/s at 1 rank and 120 files/s at 4 ranks, a 300 files/s
    point at 2 ranks gives the peak and the knee only when solid: 3 repeats and no
    caveat that rejects a rate, which `imbalanced` never does, nor `busy client`,
    which only an NFS client can report. A hollow one
    leaves a single solid point below it, so 4 ranks never gives the peak.
    The gain from each point to the next reads `-` beside a point hollow for a
    caveat, names the fewer count beside a point of 2 repeats, and reads 200% and
    -60% otherwise."""
    runs = [(1, o, None) for o in [100] * 3] + [(2, o, caveat) for o in ops]
    runs += [(4, o, None) for o in [30] * 3]
    records = [scaled(i, r, 1, ops=o, caveat=c) for i, (r, o, c) in enumerate(runs)]
    run = explore(*records)
    (line,) = run_view(run).benchmarks[0].parts[0].sweeps[0].lines
    assert (line.peak, line.knee) == peak_knee
    assert line.past == past
    assert [r.gain for r in line.rows] == gains
    if caveat == "imbalanced":
        rows = {r.x: (r.solid, r.counts) for r in line.rows}
        assert rows == (
            {
                "1": (True, "yes"),
                "2": (False, "no: under 3 repeats"),
                "4": (True, "no: past the hollow point at 2 ranks"),
            }
            if len(ops) == 2
            else dict.fromkeys(("1", "2", "4"), (True, "yes"))
        )
        html = render_run([run])
        [note] = re.findall(r'<p class="note" id="scaling-note">(.*?)</p>', html)
        assert (
            "Only solid points before the line's first hollow point count toward the peak and the knee."
            in note
        )
        assert "Imbalance alone does not make a point hollow." in note
        assert "An imbalanced point counts." not in note


def test_agents_caption_names_levels_with_kept_defects() -> None:
    runs = Runs()
    found = [
        runs.steady(AGENT_NFS, n, 1_000_000, 1_000_000, 2700 * n, 7000)
        for n in (1, 2, 4)
        for _ in range(3)
    ]
    record, raw = found[3]
    defect = SemanticsCheck(
        property="close_to_open",
        promised=True,
        checked=1,
        violations=1,
        example="stale read",
    )
    found[3] = (record.model_copy(update={"semantics": [defect]}), raw)
    summarized = summary(found)
    [scaling] = summarized.agent_scaling
    assert [(lvl.level, lvl.verdict, lvl.confound) for lvl in scaling.levels] == [
        (1, "pass", None),
        (2, "fail", None),
        (4, "pass", None),
    ]
    [run] = build_explorer(summarized, {f"{r.run_id}.json": r for r, _ in found})
    [sweep] = [s for b in run_view(run).benchmarks for p in b.parts for s in p.agents]
    assert [(lv.level, lv.hollow) for lv in sweep.levels] == [
        (1, False),
        (2, True),
        (4, False),
    ]
    assert sweep.levels[1].cells[13] == "close_to_open broken"
    html = render_run([run])
    [note] = re.findall(r'<p class="note">(One line per agents.*?)</p>', html)
    assert (
        "hollow where the level is hollow, is confounded, or has a kept defect" in note
    )
    assert "hollow where the level is hollow or confounded," not in note
    assert note.endswith(
        "its slowdown rule verdict, and its p50 difference from its node-local control."
    )


@pytest.mark.parametrize(
    ("points", "knee"),
    [
        (
            [(2, [50, 100, 125]), (4, [30] * 3)],
            "No supported decrease: no step falls beyond the spread",
        ),
        (
            [(2, [75, 100, 125]), (4, [30] * 3)],
            (
                "First supported decrease from 2 to 4 ranks: the rate falls 40%, "
                "beyond the spread"
            ),
        ),
        (
            [(1, [100] * 3), (2, [30] * 3), (4, [10] * 3)],
            (
                "First supported decrease from 1 to 2 ranks: the rate falls 40%, "
                "beyond the spread"
            ),
        ),
    ],
    ids=["within_earlier_spread", "beyond_earlier_spread", "first_of_two_falls"],
)
def test_knee_needs_a_fall_below_the_earlier_min(
    points: list[tuple[int, list[int]]], knee: str
) -> None:
    """Each point is `(ranks, ops per rank of each repeat)` at 1 s per op, so 120
    files/s after repeats of 100, 200, and 250 is no knee. Of two falls, the first
    is the knee."""
    runs = [(ranks, o) for ranks, ops in points for o in ops]
    records = [scaled(i, r, 1, ops=o) for i, (r, o) in enumerate(runs)]
    (line,) = run_view(explore(*records)).benchmarks[0].parts[0].sweeps[0].lines
    assert line.knee == knee


@pytest.mark.parametrize(
    ("scales", "held"),
    [
        ([{"file_size": "total"}], "Strong scaling: file_size 4 KiB in total, fixed"),
        (
            [{"file_size": "per_rank", "block_size": "total"}],
            "Strong scaling: block_size 4 KiB in total, file_size 4 KiB each, fixed",
        ),
        ([{"file_size": None}], "No scaling claim: file_size 4 KiB each, fixed"),
        ([{}], "No work param, so no scaling claim"),
        (
            [{"file_size": "per_rank", "scan_rate": "total", "listings": None}],
            "Weak scaling: file_size 4 KiB each, fixed",
        ),
        ([{"scan_rate": "total"}], "No work param, so no scaling claim"),
        ([None], "Scaling not recorded: the records come from an older PRISM"),
        (
            [{"file_size": "total"}, {"file_size": "per_rank"}],
            "Scaling differs between the records",
        ),
    ],
)
def test_held_params_name_the_scaling(
    scales: list[dict[str, Any] | None], held: str
) -> None:
    records = []
    for i, ranks in enumerate([1, 2]):
        scale = scales[i % len(scales)]
        w = None if scale is None else WEAK.model_copy(update={"param_scale": scale})
        r = write(i, ranks, 1, 4096).model_copy(update={"workload": w})
        records.append(r)
    (line,) = run_view(explore(*records)).benchmarks[0].parts[0].sweeps[0].lines
    assert line.held == held


@pytest.mark.parametrize(
    ("scenario", "params", "held"),
    [
        (
            "data.write",
            {"file_size": [1048576], "files_per_rank": 500},
            "Weak scaling: file_size 1 MiB each, files_per_rank 500, fixed",
        ),
        (
            "coord.pingpong",
            {"payload_size": 65536, "rounds": 2000},
            "Weak scaling: payload_size 64 KiB each, rounds 2000 per pair, fixed",
        ),
        (
            "coord.visibility",
            {"pairing": "fan_in", "rounds": 2000},
            "Weak scaling: rounds 2000 per polling rank, fixed",
        ),
        (
            "metadata.mkdir_tree",
            {"fanout": 4, "tree_depth": 7},
            "Weak scaling: fanout 4 per directory, tree_depth 7 per rank, fixed",
        ),
        (
            "coord.replace",
            {"file_size": 65536, "files": 1, "replaces": 5000, "tree_files": 16},
            (
                "No scaling claim: file_size 64 KiB each, files 1 in total, "
                "replaces 5000 per writer, tree_files 16, fixed"
            ),
        ),
        (
            "metadata.list",
            {"layout": "shared", "files_per_rank": 500, "listings": 300},
            "No scaling claim: files_per_rank 500, listings 300 per rank, fixed",
        ),
    ],
    ids=[
        "files_per_rank",
        "per_pair",
        "per_polling_rank",
        "per_directory",
        "replace",
        "shared_list",
    ],
)
def test_held_params_read_their_scope(
    scenario: str, params: dict[str, Any], held: str
) -> None:
    """Each record holds the `workload` that `workload_for` gives its params, as a
    run writes it, and only a weak claim reaches the answer as one."""
    cls = load_scenario(scenario)
    typed = cls.Params.model_validate(params)
    phases = cls().phases(typed)
    workload = workload_for(cls(), typed, phases)
    name = phases[0].name
    records = [
        make_record(
            make_phase([(0, 10**9, 10**6, 4)] * ranks, name=name, started_at=start),
            scenario=scenario,
            params=params,
            run_id=f"s{ranks}",
            started_at=start,
        ).model_copy(update={"workload": workload})
        for ranks in (1, 2)
        for start in [T0 + timedelta(hours=ranks)]
    ]
    bench = run_view(explore(*records)).benchmarks[0]
    (line,) = bench.parts[0].sweeps[0].lines
    assert line.held == held
    assert ("(weak scaling" in bench.answers[0]) == held.startswith("Weak")


def test_scope_words_name_declared_params() -> None:
    declared = {
        (name, param)
        for name, param in _SCOPE_WORDS
        if name in REGISTRY and param in load_scenario(name).workload.param_scale
    }
    assert declared == set(_SCOPE_WORDS)


def two_sizes(hour: int, ranks: int, block: int) -> RunRecord:
    """Return a `data.write` record of `ranks` ranks with phases `write-4096` and
    `write-1048576`, so each phase is a point of its own file_size."""
    start = T0 + timedelta(hours=hour)
    shares = [(0, 10**9, 10**6, 4)] * ranks
    phases = [
        make_phase(shares, name=f"write-{size}", started_at=start)
        for size in (4096, 1048576)
    ]
    return make_record(
        *phases,
        params={"file_size": [4096, 1048576], "block_size": block},
        run_id=f"w{hour}",
        started_at=start,
    )


@pytest.mark.parametrize(
    ("records", "key", "held"),
    [
        (
            [
                write(i, ranks, 1, block).model_copy(
                    update={"workload": WEAK.model_copy(update={"param_scale": sc})}
                )
                for i, (ranks, block, sc) in enumerate(
                    [
                        (1, 4096, {"file_size": "per_rank"}),
                        (2, 4096, {"file_size": "per_rank"}),
                        (1, 8192, {"file_size": None}),
                        (2, 8192, {"file_size": None}),
                    ]
                )
            ],
            "block_size",
            {
                "4 KiB": "Weak scaling: file_size 4 KiB each, fixed",
                "8 KiB": "No scaling claim: file_size 4 KiB each, fixed",
            },
        ),
        (
            [
                two_sizes(i, ranks, 4096).model_copy(update={"workload": WEAK})
                for i, ranks in enumerate([1, 2])
            ],
            "file_size",
            {
                "4 KiB": "Weak scaling: file_size 4 KiB each, fixed",
                "1 MiB": "Weak scaling: file_size 1 MiB each, fixed",
            },
        ),
    ],
    ids=["scale_per_line", "size_per_phase"],
)
def test_each_line_names_its_own_held_params(
    records: list[RunRecord], key: str, held: dict[str, str]
) -> None:
    """A line's held text comes from its own records' `param_scale` and its own
    coordinates, not from the whole part's records or a record's list of sizes."""
    part = run_view(explore(*records)).benchmarks[0].parts[0]
    (sweep,) = part.sweeps
    assert {part.points[ln.points[0]].at[key]: ln.held for ln in sweep.lines} == held


def mixed_sizes(ranks: list[int]) -> list[RunRecord]:
    """Return 3 repeats per count of `ranks` of a `data.write` record whose every
    rank writes 1,000 files of 4 KiB in phase `write-4096`, judged in files/s, and
    100 files of 1 MiB in phase `write-1048576`, judged in bytes/s, each in 1 s."""
    records: list[RunRecord] = []
    for n in ranks:
        for _ in range(3):
            start = T0 + timedelta(hours=len(records))
            phases = [
                make_phase(
                    [(0, 10**9, files * size, files)] * n, name=name, started_at=start
                )
                for name, size, files in (
                    ("write-4096", 4096, 1000),
                    ("write-1048576", 1048576, 100),
                )
            ]
            records.append(
                make_record(
                    *phases,
                    params={"file_size": [4096, 1048576], "block_size": 4096},
                    run_id=f"w{len(records)}",
                    started_at=start,
                )
            )
    return records


@pytest.mark.parametrize(
    ("ranks", "lines", "answer"),
    [
        (
            [1, 2],
            {
                "1 MiB": ("throughput", ["104.86 MB/s", "209.72 MB/s"]),
                "4 KiB": ("ops", ["1,000 IOPS", "2,000 IOPS"]),
            },
            (
                "file_size 1 MiB keeps scaling to 2 ranks, reaching 209.72 MB/s; "
                "file_size 4 KiB keeps scaling to 2 ranks, reaching 2,000 IOPS"
            ),
        ),
        (
            [1],
            {},
            (
                "104.86 MB/s at 1 rank on 1 node, 3 repeats; "
                "1,000 IOPS at 1 rank on 1 node, 3 repeats"
            ),
        ),
    ],
    ids=["ranks_sweep", "one_rank"],
)
def test_each_line_of_a_merged_part_uses_its_own_rate(
    ranks: list[int], lines: dict[str, tuple[str, list[str]]], answer: str
) -> None:
    """A part that merges file sizes of two `rate_metric`s words, tables, and
    heads each line in its own cells' rate, and compares its points per rate, while
    its default stays the first cell's rate."""
    part = run_view(explore(*mixed_sizes(ranks))).benchmarks[0].parts[0]
    assert {
        part.points[ln.points[0]].at["file_size"]: (ln.rate, [r.rate for r in ln.rows])
        for s in part.sweeps
        for ln in s.lines
    } == lines
    assert (part.default, part.answers) == ("throughput", [(None, answer)])


LOCK = WorkloadInfo(
    op_unit="one locked increment",
    synchronized=False,
    param_scale={"ops_per_rank": "per_rank"},
)
FILES = WorkloadInfo(
    op_unit="one whole-file write",
    synchronized=False,
    param_scale={"file_size": "per_rank", "files_per_rank": "per_rank"},
)
_S, _HALF_S, _LATE_S = 10**9, 5 * 10**8, 125 * 10**7
_PHASE = {
    "coord.lock": "lock",
    "metadata.create": "create",
    "checkpoint.dcp_load": "load",
    "data.write": "write-4096",
}
"""The phase name of each scenario that `stonewalled` and `rated` write."""


def stonewalled(
    repeats: list[list[int]],
    workload: WorkloadInfo | None = LOCK,
    scenario: str = "coord.lock",
    params: dict[str, Any] | None = None,
) -> list[RunRecord]:
    """Return one record of `scenario` per entry of `repeats`, whose rank i makes
    3,000 ops of 4 KiB in `repeats[k][i]` ns under the stonewall of the params'
    `duration_s`, so a rank that stops before it ran out of work. The params are
    `params`, else `ops_per_rank` 5,000,000 and `duration_s` 1."""
    params = params or {"ops_per_rank": 5_000_000, "duration_s": 1}
    records = []
    for hour, durations in enumerate(repeats):
        start = T0 + timedelta(hours=hour)
        phase = make_phase(
            [(0, d, 3000 * 4096, 3000) for d in durations],
            name=_PHASE[scenario],
            started_at=start,
            stonewall_ns=params["duration_s"] * _S,
        )
        record = make_record(
            phase, scenario=scenario, params=params, run_id=f"l{hour}", started_at=start
        )
        records.append(record.model_copy(update={"workload": workload}))
    return records


@pytest.mark.parametrize(
    ("records", "held", "answer"),
    [
        pytest.param(
            stonewalled([[_S]] * 3 + [[_S, _S]] * 3),
            "Fixed time: a 1.00 s time limit",
            "coord.lock: keeps scaling to 2 ranks, reaching 6,000 ops/s (fixed "
            "time: a 1.00 s time limit), op latency p99 333 µs "
            "against p50 333 µs (1.00x) at ranks 1, ranks per node 1",
            id="time_limit",
        ),
        pytest.param(
            stonewalled([[_HALF_S]] * 3 + [[_HALF_S, _HALF_S]] * 3),
            "Weak scaling: ops_per_rank 5000000, fixed",
            "coord.lock: keeps scaling to 2 ranks, reaching 12,000 ops/s (weak "
            "scaling: ops_per_rank 5000000, fixed), op latency p99 167 µs "
            "against p50 167 µs (1.00x) at ranks 1, ranks per node 1",
            id="every_rank_out_of_work",
        ),
        pytest.param(
            stonewalled([[_LATE_S]] * 3 + [[_LATE_S, _HALF_S]] * 3),
            "Fixed time: a 1.00 s time limit",
            "coord.lock: goes from 2,400 ops/s at 1 to 4,800 ops/s at 2 "
            "ranks, with no scaling call because 1 of 2 points is hollow (fixed "
            "time: a 1.00 s time limit), op latency p99 417 µs "
            "against p50 417 µs (1.00x) at ranks 1, ranks per node 1",
            id="one_rank_of_two_out_of_work",
        ),
        pytest.param(
            stonewalled([[_S]] * 3 + [[_HALF_S, _HALF_S]] + [[_S, _S]] * 2),
            "No scaling claim: some repeats ran to the time limit and others ran out "
            "of work",
            "coord.lock: goes from 3,000 ops/s at 1 to 6,000 ops/s at 2 "
            "ranks, with no scaling call because some repeats ran to the time limit "
            "and others ran out of work, op latency p99 333 µs against p50 333 µs "
            "(1.00x) at ranks 1, ranks per node 1",
            id="mixed",
        ),
        pytest.param(
            stonewalled(
                [[2 * _S]] * 3 + [[4 * _S, 4 * _S]] * 2 + [[19 * _S // 10] * 2],
                params={"ops_per_rank": 5_000_000, "duration_s": 2},
            ),
            "No scaling claim: some repeats ran to the time limit and others ran out "
            "of work",
            "coord.lock: goes from 1,500 ops/s at 1 to 1,500 ops/s at 2 "
            "ranks, with no scaling call because some repeats ran to the time limit "
            "and others ran out of work, op latency p99 667 µs against p50 667 µs "
            "(1.00x) at ranks 1, ranks per node 1",
            id="flat_mixed",
        ),
        pytest.param(
            stonewalled(
                [[_S]] * 3
                + [[_HALF_S, _HALF_S]]
                + [[_S, _S]] * 2
                + [[3 * _S] * 4] * 3
                + [[_S] * 8]
            ),
            "No scaling claim: some repeats ran to the time limit and others ran out "
            "of work",
            "coord.lock: goes from 3,000 ops/s at 1 to 4,000 ops/s at 4 "
            "ranks, with no scaling call because some repeats ran to the time limit "
            "and others ran out of work, then the point at 8 ranks is hollow, so the "
            "call stops there, op latency p99 "
            "333 µs against p50 333 µs (1.00x) at ranks 1, ranks per node 1",
            id="mixed_past_its_peak",
        ),
        pytest.param(
            stonewalled(
                [[_HALF_S]] * 3 + [[_HALF_S, _HALF_S]] * 3,
                LOCK.model_copy(update={"param_scale": {"ops_per_rank": None}}),
            ),
            "No scaling claim: ops_per_rank 5000000, fixed",
            "coord.lock: keeps scaling to 2 ranks, reaching 12,000 ops/s, op "
            "latency p99 167 µs against p50 167 µs (1.00x) at ranks 1, ranks per node "
            "1",
            id="no_param_scale",
        ),
        pytest.param(
            stonewalled([[_S]] * 3 + [[_S, _S]] * 3, workload=None),
            "Fixed time: a 1.00 s time limit",
            "coord.lock: keeps scaling to 2 ranks, reaching 6,000 ops/s (fixed "
            "time: a 1.00 s time limit), op latency p99 333 µs "
            "against p50 333 µs (1.00x) at ranks 1, ranks per node 1",
            id="no_workload",
        ),
        pytest.param(
            stonewalled(
                [[300 * _S], [300 * _S, 300 * _S]],
                FILES,
                "data.write",
                {"file_size": [4096], "files_per_rank": 1_000_000, "duration_s": 300},
            ),
            "Fixed time: a 300 s time limit, file_size 4 KiB each",
            "data.write: goes from 10.0 files/s at 1 to 20.0 files/s at 2 ranks, "
            "with no scaling call because 2 of 2 points are hollow (fixed time: a "
            "300 s time limit, file_size 4 KiB each)",
            id="sizes",
        ),
    ],
)
def test_time_limited_line_names_its_time_limit(
    records: list[RunRecord], held: str, answer: str
) -> None:
    """A repeat that ran to the stonewall with some rank still working ran for a
    fixed time, so its count params are caps no rank had to reach. A line of such
    repeats names the stonewall as its time limit, also when a rank ran past it,
    and its size params, even without `workload`, and its answer closes with it.
    A repeat whose every rank ran out of work did fixed work and keeps the weak
    scaling claim, a rank of two that ran out leaves its repeat time-based, and a
    line that mixes the two makes no claim. Its answer makes no scaling call,
    whether its rate rises beyond the spread or stays within it, and gives its
    first and last solid medians, not its peak or a hollow point. A line whose
    `param_scale` claims nothing makes no claim either, but its answer still makes
    its call. A rank's 3,000 ops split its time evenly, so every p99 equals its
    p50, and an answer ends with the latency clause of its first solid point,
    which `sizes` lacks. The hazard lines of `coord.lock` follow the answer."""
    (bench,) = run_view(explore(*records)).benchmarks
    (line,) = bench.parts[0].sweeps[0].lines
    assert (line.held, bench.answers[0]) == (held, answer)


def latencies(hour: int, ranks: int, ops: int, op_ns: int) -> RunRecord:
    """Return a `data.write` record of `ranks` ranks that each write `ops` files of
    4 KiB in `op_ns` each."""
    start = T0 + timedelta(hours=hour)
    phase = make_phase(
        [(0, ops * op_ns, ops * 4096, ops)] * ranks, name="write-4096", started_at=start
    )
    return make_record(
        phase, params={"file_size": [4096]}, run_id=f"p{hour}", started_at=start
    )


@needs_node
def test_metric_of_few_repeats_says_so_and_draws_hollow() -> None:
    """A repeat under 100 ops holds no p99, and the summary leaves its null out of
    the median. At 2 ranks only the repeat of 220 ops holds a p90 and a p99, so
    the point's p90 and p99 and its scaling-table p99 say they come from 1 of 3
    repeats, and its p99 mark is hollow though the point is solid. At 4 ranks
    every repeat holds a p99, so it keeps its min to max and draws solid. At 8
    ranks every repeat holds a p99 too, and one ran on a busy client, a caveat
    that leaves the point and its mark solid. Each mark's title gives its median's note."""
    ms = 10**6
    busy = latencies(9, 8, 50, 8 * ms).model_copy(update={"client_idle": False})
    run = explore(
        *[latencies(h, 1, ops, 100 * ms) for h, ops in enumerate((6, 9, 8))],
        *[latencies(3 + h, 2, ops, 5_410_000) for h, ops in enumerate((3, 110, 4))],
        *[latencies(6 + h, 4, 50, n * ms) for h, n in enumerate((4, 5, 6))],
        busy,
        *[latencies(h, 8, 50, 8 * ms) for h in (10, 11)],
        latencies(12, 16, 10, 10 * ms),
    )
    part = run_view(run).benchmarks[0].parts[0]
    points = {p.at["ranks"]: p for p in part.points}
    two, four = points["2"], points["4"]
    assert (two.solid, two.metric_repeats, two.values["p90"], two.values["p99"]) == (
        True,
        {"throughput": 3, "ops": 3, "p50": 3, "p90": 1, "p99": 1, "max": 3},
        ("5.41 ms", "from 1 of 3 repeats"),
        ("5.41 ms", "from 1 of 3 repeats"),
    )
    assert (four.metric_repeats["p99"], four.values["p99"]) == (
        3,
        ("5.00 ms", "4.00 ms to 6.00 ms"),
    )
    (line,) = part.sweeps[0].lines
    assert [r.p99 for r in line.rows] == [
        "-",
        "5.41 ms, from 1 of 3 repeats",
        "5.00 ms",
        "8.00 ms",
        "10.0 ms",
    ]
    svg = drawn(render_run([run]), "sweep-chart", "?m=p99")["children"][0]
    marks = {
        k["children"][0]["text"]: k["attrs"]["class"]
        for k in svg["children"]
        if k["tag"] == "circle"
    }
    assert marks == {
        "ranks 2: 5.41 ms (from 1 of 3 repeats), 3 repeats": "hollow l1",
        "ranks 4: 5.00 ms (4.00 ms to 6.00 ms), 3 repeats": "mark s1",
        "ranks 8: 8.00 ms, 3 repeats, busy client": "mark s1",
        "ranks 16: 10.0 ms, 1 repeat": "hollow l1",
    }


@needs_node
@pytest.mark.parametrize(
    ("element", "search", "left"),
    [("sweep-chart", "?m=ops", 99), ("cdf-chart", "", 64)],
    ids=["sweep", "cdf"],
)
def test_chart_margin_fits_the_widest_y_label_beside_the_title(
    element: str, search: str, left: int
) -> None:
    """The fake DOM draws a text 7 px wide per character and 14 px high, so the
    rotated y title at x 12 spans 14 px. Op rates of 500,000 and 1,000,000
    files/s tick up to 1,000,000, 63 px wide, so the sweep's plot starts at
    12 + 14 + 4 + 63 + 6 = 99, and the CDF's widest label, 100%, starts its plot
    at 64. The widest label of each starts 4 px right of the title."""
    run = explore(latencies(0, 1, 10, 2000), latencies(1, 2, 10, 2000))
    svg = drawn(render_run([run]), element, search)["children"][0]
    kids = [k["attrs"] | {"text": k["text"]} for k in svg["children"]]
    (title,) = [k for k in kids if k.get("class") == "ink2" and "transform" in k]
    starts = [
        float(k["x"]) - 7 * len(k["text"])
        for k in kids
        if k.get("class") == "ink3" and k["text-anchor"] == "end"
    ]
    grid = {k["x1"] for k in kids if k.get("class") == "grid"}
    assert (grid, min(starts) - float(title["x"]) - 14) == ({str(left)}, 4.0)


@needs_node
def test_timeline_charts_share_the_widest_left_margin() -> None:
    """The Over time charts share one time axis, so all of them start their plots
    at the left margin of the chart with the widest y tick labels. Two 100 ms
    intervals of 100,000 and 80,000 ops of 4,000 bytes tick ops per second up to
    1,000,000, which the fake DOM draws 63 px wide. Throughput ticks up to 4 GB/s,
    42 px wide. So every plot starts at 12 + 14 + 4 + 63 + 6 = 99, not at
    throughput's 78."""
    intervals = IntervalRecord(
        width_ns=10**8,
        ops=[100_000, 80_000],
        bytes=[400_000_000, 320_000_000],
        errors={},
        latency_p50_ns=[1_000, 1_200],
        latency_p99_ns=[5_000, 6_000],
    )
    phase = make_phase([(0, 2 * 10**8, 720_000_000, 180_000)])
    record = make_record(phase.model_copy(update={"intervals": intervals}))
    charts = drawn(job_html(explore(record)), "timeline-charts")["children"]
    lefts = {
        svg["attrs"]["aria-label"].split(" by ")[0]: {
            k["attrs"]["x1"]
            for k in svg["children"]
            if k["attrs"].get("class") == "grid"
        }
        for svg in charts
        if svg["tag"] == "svg"
    }
    assert lefts == {
        "Throughput": {"99"},
        "Ops per second": {"99"},
        "Op latency": {"99"},
        "Errors": {"99"},
    }


def agents(per_rank: int, ranks: int, nodes: int) -> RunRecord:
    """Return an `agent.session` steady record of `per_rank` agents on each of
    `ranks` ranks spread over `nodes` nodes."""
    shares = [(i * nodes // ranks, 10**9, 0, 4) for i in range(ranks)]
    return make_record(
        make_phase(shares, name="steady"),
        scenario="agent.session",
        params={"agents_per_rank": per_rank},
        run_id=f"a{per_rank}-{ranks}-{nodes}",
    )


@pytest.mark.parametrize(
    ("think_ms", "pauses", "hollow"),
    [
        pytest.param(5, {}, "agent think not recorded", id="think-unrecorded"),
        pytest.param(5, {"agent_think_ns": [0] * 4}, "", id="think-recorded"),
        pytest.param(0, {}, "", id="no-think"),
    ],
)
def test_point_with_think_and_no_pauses_is_hollow(
    think_ms: int, pauses: dict[str, list[int]], hollow: str
) -> None:
    """A point of an `agent.session` steady cell with think time, which no
    sweep judges, is hollow when its raw files lack the agents' pauses, since
    `judge_scaling` would count none of its repeats."""
    records = [
        make_record(
            make_phase([(0, 10**9, 0, 4)], name="steady"),
            scenario="agent.session",
            params={"agents_per_rank": 4, "iterations": 100, "think_ms": think_ms},
            run_id=f"a{i}",
        )
        for i in range(3)
    ]
    raws = {r.run_id: {"steady": [{"agent_ops": [1] * 4, **pauses}]} for r in records}
    (run,) = build_explorer(
        build_summary(records, raws=raws), {f"{r.run_id}.json": r for r in records}
    )
    (point,) = run_view(run).benchmarks[0].parts[0].points
    assert point.hollow == hollow


def sweep_ticks(html: str, search: str) -> list[str]:
    """Return each x tick of the Sweep of run page `html` at `search`, its lines
    joined by newlines."""
    svg = drawn(html, "sweep-chart", search)["children"][0]
    return [
        "\n".join([k["text"], *(t["text"] for t in k["children"])])
        for k in svg["children"]
        if k["attrs"].get("class") == "ink3" and k["attrs"]["text-anchor"] == "middle"
    ]


@needs_node
def test_sweep_ticks_name_ranks_nodes_and_agents_per_node() -> None:
    """An agents sweep names each agents per rank over its placement and agents
    per node, a ranks sweep each rank count over its nodes and ranks per node,
    a nodes sweep each node count over its rank counts, each placement at a
    value a line of its own, and the Sweep draws them as its x ticks. The
    placements at a value go by ranks, then nodes, even when their targets put
    them in another order."""
    run = explore(agents(1, 1, 1), agents(1, 4, 1), agents(1, 3, 2), agents(32, 1, 1))
    (bench,) = run_view(run).benchmarks
    (dim,) = [d for d in bench.parts[0].dims if d.key == "agents_per_rank"]
    assert dim.ticks == {
        "1": ["1/rank", "1r·1n · 1/node", "3r·2n · 1.5/node", "4r·1n · 4/node"],
        "32": ["32/rank", "1r·1n · 32/node"],
    }
    assert sweep_ticks(render_run([run]), "?x=agents_per_rank") == [
        "1/rank\n1r·1n · 1/node\n3r·2n · 1.5/node\n4r·1n · 4/node",
        "32/rank\n1r·1n · 32/node",
    ]
    run = explore(write(0, 2, 2, 4096), write(1, 8, 2, 4096), write(2, 8, 1, 4096))
    (bench,) = run_view(run).benchmarks
    dims = {d.key: d.ticks for d in bench.parts[0].dims}
    assert (dims["ranks"], dims["nodes"]) == (
        {
            "2": ["2 ranks", "2 nodes × 1"],
            "8": ["8 ranks", "1 node × 8", "2 nodes × 4"],
        },
        {"1": ["1 node", "8 ranks"], "2": ["2 nodes", "2 ranks", "8 ranks"]},
    )
    assert sweep_ticks(render_run([run]), "?x=ranks") == [
        "2 ranks\n2 nodes × 1",
        "8 ranks\n1 node × 8\n2 nodes × 4",
    ]
    run = explore(
        on_target(write(3, 2, 2, 4096), "/mnt/a"),
        on_target(write(4, 8, 2, 4096), "/mnt/a"),
        on_target(write(5, 8, 1, 4096), "/mnt/b"),
    )
    (bench,) = run_view(run).benchmarks
    (dim,) = [d for d in bench.parts[0].dims if d.key == "ranks"]
    assert dim.ticks["8"] == ["8 ranks", "1 node × 8", "2 nodes × 4"]


@needs_node
def test_sweep_ticks_name_only_the_drawn_placements() -> None:
    """With the nodes filter at 1, the Sweep draws only the 8 ranks on 1 node, so
    the 8 ranks tick leaves out the 8 ranks on 2 nodes."""
    run = explore(write(0, 2, 2, 4096), write(1, 8, 2, 4096), write(2, 8, 1, 4096))
    assert sweep_ticks(render_run([run]), "?x=ranks&f.nodes=1") == [
        "8 ranks\n1 node × 8"
    ]


@needs_node
def test_sweep_deepens_with_its_ticks() -> None:
    """Seven rank counts on 1 node and 8 ranks on 2 nodes give the 1 node tick 8
    lines. The Sweep deepens by 13 px for each of the 7 under the first, from
    220 px to 311 px, so its plot keeps the 167 px of any two-line tick, its
    grid from y 12 to y 179."""
    records = [write(i, 2**i, 1, 4096) for i in range(7)]
    run = explore(*records, write(7, 8, 2, 4096))
    html = render_run([run])
    assert sweep_ticks(html, "?x=nodes") == [
        "1 node\n1 rank\n2 ranks\n4 ranks\n8 ranks\n16 ranks\n32 ranks\n64 ranks",
        "2 nodes\n8 ranks",
    ]
    svg = drawn(html, "sweep-chart", "?x=nodes")["children"][0]
    grid = [
        float(k["attrs"]["y1"])
        for k in svg["children"]
        if k["attrs"].get("class") == "grid"
    ]
    assert (svg["attrs"]["height"], min(grid), max(grid)) == ("311", 12.0, 179.0)


def on_target(record: RunRecord, path: str) -> RunRecord:
    """Return `record` run on target `path`."""
    target = record.target.model_copy(update={"path": path, "path_template": path})
    return record.model_copy(update={"target": target})


def wired(
    hour: int, ranks: int, nodes: int, wire: float | None, fs_type: str, path: str
) -> RunRecord:
    """Return a `write` record of `ranks` ranks on `nodes` nodes on `fs_type` at
    `path`, whose phase made `wire` wire ops per op."""
    r = on_target(write(hour, ranks, nodes, 4096), path)
    phase = r.phases[0].model_copy(update={"wire_per_op": wire})
    target = r.target.model_copy(update={"fs_type": fs_type})
    return r.model_copy(update={"phases": [phase], "target": target})


@needs_node
def test_wire_metric_ticks() -> None:
    """The picker offers wire ops per op when some point has it, and a point
    without it says it was not recorded on its filesystem. Its Sweep names the
    same ranks and nodes on each tick as the op rate's, reads plain counts on its
    y axis, and says why it leaves out the points without it, and nothing when
    every point has it."""
    run_records = [
        wired(0, 1, 1, 50.0, "nfs4", "/mnt/nfs"),
        wired(1, 8, 2, 60.0, "nfs4", "/mnt/nfs"),
        wired(2, 8, 2, None, "xfs", "/mnt/xfs"),
    ]
    run = explore(*run_records)
    (part,) = run_view(run).benchmarks[0].parts
    assert part.metrics[-1].model_dump() == {
        "id": "wire_per_op",
        "label": "Wire ops per op, RPCs/op",
        "rate": "per_op",
    }
    assert [p.values["wire_per_op"] for p in part.points] == [
        ("50.0", ""),
        ("60.0", ""),
        ("-", "not recorded on xfs"),
    ]
    html = render_run([run])
    ticks = ["1 rank\n1 node × 1", "8 ranks\n2 nodes × 4"]
    assert sweep_ticks(html, "?x=ranks&m=ops") == ticks
    assert sweep_ticks(html, "?x=ranks&m=wire_per_op") == ticks
    box = drawn(html, "sweep-chart", "?x=ranks&m=wire_per_op")["children"]
    assert [
        k["text"]
        for k in box[0]["children"]
        if k["attrs"].get("class") == "ink3" and k["attrs"]["text-anchor"] == "end"
    ] == ["0", "20", "40", "60"]
    assert box[-1]["text"] == (
        "Wire ops per op, RPCs/op: not recorded on xfs, so those points are left out."
    )
    nfs = render_run([explore(*(r for r in run_records if r.target.fs_type == "nfs4"))])
    assert [
        k["text"]
        for k in drawn(nfs, "sweep-chart", "?x=ranks&m=wire_per_op")["children"]
        if "left out" in k["text"]
    ] == []


@needs_node
def test_wire_metric_names_each_filesystem_without_it() -> None:
    """The Sweep's note names each filesystem whose points lack wire ops per op
    once, after one `not recorded on`, a target list's filesystems each on its
    own. An NFS point without it, whose counters were not read, reads `not
    recorded` and is not named. When the filters keep only such points, the note
    takes the chart's place. Another metric that some point lacks gives no such
    note."""
    listed = wired(6, 4, 2, None, "xfs", "/mnt/xfs")
    targets = [
        listed.target,
        listed.target.model_copy(
            update={
                "fs_type": "lustre",
                "path": "/mnt/lfs",
                "path_template": "/mnt/lfs",
            }
        ),
    ]
    run = explore(
        wired(0, 1, 1, 50.0, "nfs4", "/mnt/nfs"),
        wired(1, 8, 2, 60.0, "nfs4", "/mnt/nfs"),
        wired(2, 8, 2, None, "xfs", "/mnt/xfs"),
        wired(3, 1, 1, None, "xfs", "/mnt/xfs"),
        wired(4, 8, 2, None, "lustre", "/mnt/lfs"),
        wired(5, 2, 1, None, "nfs4", "/mnt/nfs"),
        listed.model_copy(update={"targets": targets}),
    )
    html = render_run([run])
    box = drawn(html, "sweep-chart", "?x=ranks&m=wire_per_op")["children"]
    assert box[-1]["text"] == (
        "Wire ops per op, RPCs/op: not recorded on xfs, lustre, so those points are "
        "left out."
    )
    (part,) = run_view(run).benchmarks[0].parts
    assert [
        p.values["wire_per_op"][1] for p in part.points if p.at["ranks"] == "2"
    ] == ["not recorded"]
    assert [
        p.values["wire_per_op"][1] for p in part.points if p.at["ranks"] == "4"
    ] == ["not recorded on xfs, lustre"]
    (target,) = [d for d in part.dims if d.key == "target"]
    xfs = [v for v in target.values if "xfs" in v and "lustre" not in v]
    query = "".join(f"&f.target={v}" for v in xfs)
    (only,) = drawn(html, "sweep-chart", f"?x=ranks&m=wire_per_op{query}")["children"]
    assert only["text"] == "Wire ops per op, RPCs/op: not recorded on xfs."
    assert [p.values["p99"][0] for p in part.points] == ["-"] * 7
    (empty,) = drawn(html, "sweep-chart", "?x=ranks&m=p99")["children"]
    assert empty["text"] == "No point of this metric matches the filters."


@needs_node
def test_crowded_sweep_ticks_fall_back_to_their_headers() -> None:
    """An agents sweep of 1 to 128 agents per rank has 8 ticks, the widest line
    `1r·1n · 128/node`, 112 px at the test DOM's 7 px a character, wider than
    the 77 px between two slots of the 720 px chart. So each tick draws its
    header alone, such as `128/rank`, in one row, under a chart 13 px deeper
    for the second line of the full ticks."""
    run = explore(*(agents(2**i, 1, 1) for i in range(8)))
    svg = drawn(render_run([run]), "sweep-chart", "?x=agents_per_rank")["children"][0]
    ticks = [
        (k["text"], k["children"], k["attrs"]["y"])
        for k in svg["children"]
        if k["attrs"].get("class") == "ink3" and k["attrs"]["text-anchor"] == "middle"
    ]
    assert (svg["attrs"]["width"], svg["attrs"]["height"]) == ("720", "233")
    assert ticks == [(f"{2**i}/rank", [], "211") for i in range(8)]


def five_sizes() -> ExplorerRun:
    """Return a run of `data.write` at block sizes 4, 8, and 16 KiB at 1 and 2 ranks,
    each rank writing 0.5 MB/s, and at 32 and 64 KiB at 1, 2, and 4 ranks, each
    rank writing 1 MB/s, so its sweep along ranks has one line per block size."""
    slow = [(block, ranks, 2) for block in (4096, 8192, 16384) for ranks in (1, 2)]
    fast = [(block, ranks, 1) for block in (32768, 65536) for ranks in (1, 2, 4)]
    return explore(
        *[write(h, r, 1, b, op_s) for h, (b, r, op_s) in enumerate(slow + fast)]
    )


@needs_node
@pytest.mark.parametrize(
    ("search", "expected"),
    [
        (
            "",
            {
                "lines": ["line l1", "line l2", "line l3", "line l1", "line l2"],
                "keys": [
                    ("circle", "mark s1", " block_size 4 KiB"),
                    ("circle", "mark s2", " block_size 8 KiB"),
                    ("circle", "mark s3", " block_size 16 KiB"),
                    ("rect", "mark s1", " block_size 32 KiB"),
                    ("rect", "mark s2", " block_size 64 KiB"),
                ],
                "x": [
                    "1 rank\n1 node × 1",
                    "2 ranks\n1 node × 2",
                    "4 ranks\n1 node × 4",
                ],
                "y_top": "4 MB/s",
                "notes": [],
            },
        ),
        (
            "?f.block_size=32+KiB&f.block_size=64+KiB",
            {
                "lines": ["line l1", "line l2"],
                "keys": [
                    ("circle", "mark s1", " block_size 32 KiB"),
                    ("circle", "mark s2", " block_size 64 KiB"),
                ],
                "x": [
                    "1 rank\n1 node × 1",
                    "2 ranks\n1 node × 2",
                    "4 ranks\n1 node × 4",
                ],
                "y_top": "4 MB/s",
                "notes": [],
            },
        ),
    ],
    ids=["five", "two_picked"],
)
def test_sweep_draws_five_lines_with_swatch_keys(
    search: str, expected: dict[str, Any]
) -> None:
    """The sweep draws every one of five lines, in three colors and then the next
    shape, and keys each with its mark in a swatch. Its axes span the lines it
    draws. With eight lines or fewer it adds no note."""
    svg, legend, *rest = drawn(render_run([five_sizes()]), "sweep-chart", search)[
        "children"
    ]
    kids = svg["children"]
    ticks = [k for k in kids if k["attrs"].get("class") == "ink3"]
    keys = [
        (k["children"][0]["children"][0], k["children"][1]) for k in legend["children"]
    ]
    assert {
        "lines": [k["attrs"]["class"] for k in kids if k["tag"] == "polyline"],
        "keys": [(m["tag"], m["attrs"]["class"], t["text"]) for m, t in keys],
        "x": [
            "\n".join([k["text"], *(t["text"] for t in k["children"])])
            for k in ticks
            if k["attrs"]["text-anchor"] == "middle"
        ],
        "y_top": [k["text"] for k in ticks if k["attrs"]["text-anchor"] == "end"][-1],
        "notes": [p["text"] for p in rest],
    } == expected


@needs_node
def test_cdf_draws_all_five_points() -> None:
    """At 1 rank the five block sizes give five points with latency histograms.
    The CDF draws all five, in three colors and then the next shape, and adds no
    note."""
    html = render_run([five_sizes()])
    svg = drawn(html, "cdf-chart", "?f.ranks=1")["children"][0]
    lines = [k["attrs"]["class"] for k in svg["children"] if k["tag"] == "polyline"]
    note = drawn(html, "cdf-note", "?f.ranks=1")["text"]
    assert (lines, note) == (
        ["line l1", "line l2", "line l3", "line l1", "line l2"],
        "",
    )


@needs_node
def test_cdf_names_one_point_without_a_histogram() -> None:
    record = latencies(0, 1, 100, 10**7)
    (phase,) = record.phases
    bare = phase.model_copy(
        update={"latency": phase.latency.model_copy(update={"histogram": None})}
    )
    html = render_run([explore(record.model_copy(update={"phases": [bare]}))])
    assert drawn(html, "cdf-note")["text"] == (
        "Not recorded for 1 of 1 point: its records come from an older PRISM "
        "that kept no latency histogram."
    )


def one_rank(
    scenario: str, phase: str, runs: list[dict[str, Any]], op_s: int = 1
) -> ExplorerRun:
    """Return a run of one-rank records of `scenario`, one per params of `runs`, each
    making 4 ops in `op_s` seconds in phase `phase`, or in `write-<file_size>` when
    `phase` is empty."""
    records = []
    for h, params in enumerate(runs):
        start = T0 + timedelta(hours=h)
        name = phase or f"write-{params['file_size'][0]}"
        records.append(
            make_record(
                make_phase([(0, op_s * 10**9, 10**6, 4)], name=name, started_at=start),
                scenario=scenario,
                params=params,
                run_id=f"p{h}",
                started_at=start,
            )
        )
    return explore(*records)


def x_ticks(svg: dict[str, Any]) -> dict[str, float]:
    """Return each x tick label of chart `svg` by its text, at its share of the plot
    width from the plot's left edge."""
    kids = svg["children"]
    grid = next(k for k in kids if k["attrs"].get("class") == "grid")
    left, right = float(grid["attrs"]["x1"]), float(grid["attrs"]["x2"])
    return {
        k["text"]: (float(k["attrs"]["x"]) - left) / (right - left)
        for k in kids
        if k["attrs"].get("class") == "ink3" and k["attrs"]["text-anchor"] == "middle"
    }


@pytest.mark.parametrize(
    ("scenario", "phase", "param", "values", "expected"),
    [
        pytest.param(
            "workflow.copy_tree",
            "copy",
            "method",
            ["hardlink", "copy_file_range", "copy", "reflink"],
            ["copy", "copy_file_range", "reflink", "hardlink"],
            id="catalog-panels",
        ),
        pytest.param(
            "checkpoint.torch_save",
            "save",
            "writer",
            ["all_ranks", "rank0"],
            ["rank0", "all_ranks"],
            id="catalog-pair",
        ),
        pytest.param(
            "coord.lock",
            "lock",
            "lock_kind",
            ["fcntl", "flock", "excl_file"],
            ["excl_file", "fcntl", "flock"],
            id="alphabetical",
        ),
    ],
)
def test_categorical_values_come_in_catalog_order(
    scenario: str, phase: str, param: str, values: list[Any], expected: list[str]
) -> None:
    """A categorical param's values take the order of the card chart that compares
    them, the copy_tree method group and the torch_save writer pair, and a param
    that no card chart orders, lock_kind, sorts by name. The run page sorted them
    shortest first, as copy, reflink, hardlink, and copy_file_range."""
    run = one_rank(scenario, phase, [{param: v} for v in values])
    (part,) = run_view(run).benchmarks[0].parts
    assert [(d.key, d.values, d.numeric) for d in part.dims] == [
        (param, expected, None)
    ]


@needs_node
@pytest.mark.parametrize(
    ("run", "drawn_"),
    [
        pytest.param(
            one_rank(
                "metadata.create", "create", [{"fsync_dir": v} for v in (True, False)]
            ),
            {
                "numeric": None,
                "ticks": {"false": 0.25, "true": 0.75},
                "marks": [0.25, 0.75],
                "lines": 0,
                "xlabel": "fsync_dir",
            },
            id="categorical",
        ),
        pytest.param(
            one_rank(
                "data.write",
                "",
                [{"file_size": [s]} for s in (64 << 20, 1 << 20, 64 << 10)],
            ),
            {
                "numeric": {
                    "64 KiB": 65536.0,
                    "1 MiB": 1048576.0,
                    "64 MiB": 67108864.0,
                },
                "ticks": {"64 KiB": 2 / 14, "1 MiB": 6 / 14, "64 MiB": 12 / 14},
                "marks": [2 / 14, 6 / 14, 12 / 14],
                "lines": 1,
                "xlabel": "file_size, log2 scale",
            },
            id="numeric",
        ),
        pytest.param(
            one_rank(
                "metadata.create", "create", [{"file_size": v} for v in (4096, 0)]
            ),
            {
                "numeric": None,
                "ticks": {"0 B": 0.25, "4 KiB": 0.75},
                "marks": [0.25, 0.75],
                "lines": 0,
                "xlabel": "file_size",
            },
            id="zero-size",
        ),
    ],
)
def test_sweep_draws_numbers_by_value_and_categories_as_marks(
    run: ExplorerRun, drawn_: dict[str, Any]
) -> None:
    """A size sits at its value on a log2 axis padded by half its smallest step,
    so 64 KiB, 1 MiB, and 64 MiB, at 16, 20, and 26 doublings, sit 2, 6, and 12
    doublings into a 14-doubling axis, and a line joins them. fsync_dir is
    categorical, so each value gets a slot of its own, false before true, with a
    mark and no line. A log2 axis has no place for a file_size of 0 B, so 0 B and
    4 KiB take slots and marks as a categorical x does. The run page placed each
    by index and drew a line."""
    (dim,) = run_view(run).benchmarks[0].parts[0].dims
    svg = drawn(render_run([run]), "sweep-chart")["children"][0]
    kids = svg["children"]
    grid = next(k for k in kids if k["attrs"].get("class") == "grid")
    left, right = float(grid["attrs"]["x1"]), float(grid["attrs"]["x2"])
    marks = [float(k["attrs"]["cx"]) for k in kids if k["tag"] == "circle"]
    assert {
        "numeric": dim.numeric,
        "ticks": pytest.approx(x_ticks(svg)),
        "marks": pytest.approx(sorted((x - left) / (right - left) for x in marks)),
        "lines": len([k for k in kids if k["tag"] == "polyline"]),
        "xlabel": next(k["text"] for k in kids if k["attrs"].get("class") == "ink2"),
    } == drawn_


@needs_node
def test_sweep_thins_log2_tick_labels_that_would_touch() -> None:
    """ops of 1000, 500000, 2000000, 4000000, and 8000000 end 1 doubling apart on
    a log2 axis of about 14 doublings, so a 7-digit label's 49 px plus 6 is wider
    than the closest step, and only every second value has a label, as on the
    graphs page. Each value keeps its mark. With every label drawn, those of
    2000000, 4000000, and 8000000 would overlap."""
    run = one_rank(
        "selftest.sleep",
        "sleep",
        [{"ops": n} for n in (1000, 500_000, 2_000_000, 4_000_000, 8_000_000)],
    )
    svg = drawn(render_run([run]), "sweep-chart")["children"][0]
    assert {
        "labels": list(x_ticks(svg)),
        "marks": len([k for k in svg["children"] if k["tag"] == "circle"]),
    } == {"labels": ["1000", "2000000", "8000000"], "marks": 5}


@needs_node
@pytest.mark.parametrize(
    ("runs", "title"),
    [
        pytest.param(
            [{"dirs": d, "entries_per_dir": e} for d in (1, 4) for e in (100, 1000)],
            "Op rate, MD ops/s by entries_per_dir.",
            id="numeric-first",
        ),
        pytest.param(
            [{"dirs": d, "layout": v} for d in (1, 4) for v in ("per_rank", "shared")],
            "Op rate, MD ops/s by dirs.",
            id="no-numeric",
        ),
    ],
)
def test_sweep_opens_on_a_numeric_x(runs: list[dict[str, Any]], title: str) -> None:
    """With no rank step, the x axis starts at the first numeric coordinate,
    entries_per_dir, not at dirs, which sorts first. With none, it starts at the
    first coordinate, dirs, drawn as marks."""
    run = one_rank("metadata.list", "list", runs)
    assert drawn(render_run([run]), "sweep-title")["text"] == title


def two_blocks(seconds: dict[int, int]) -> ExplorerRun:
    """Return a run of `data.write` at block sizes 4 and 8 KiB on 1 and 2 ranks,
    where each rank of a 1 or 2 rank point makes its 4 ops in `seconds[ranks]`."""
    blocks = [(b, r) for b in (4096, 8192) for r in (1, 2)]
    return explore(
        *[write(h, r, 1, b, op_s=seconds[r]) for h, (b, r) in enumerate(blocks)]
    )


@needs_node
def test_sweep_keeps_series_with_the_same_display_name_apart() -> None:
    """When `, search_path` inside a path makes two series names read alike,
    the Sweep draws those two pairs and the ordinary pair on separate lines.
    The CDF uses each series' color for both of its ranks."""
    runs = [
        make_record(
            make_phase([(0, 10**9, 0, 100)] * ranks, name="import"),
            scenario="workflow.python_import",
            params={"python": python, "search_path": search},
            run_id=f"imports-{i}-{ranks}",
        )
        for i, (python, search) in enumerate(
            (
                ("/bin/python", "/lib"),
                ("/bin/python, search_path /x", "/y"),
                ("/bin/python", "/x, search_path /y"),
            )
        )
        for ranks in (1, 2)
    ]
    html = render_run([explore(*runs)])
    svg = drawn(html, "sweep-chart", "?x=ranks")["children"][0]
    assert [n["attrs"]["class"] for n in svg["children"] if n["tag"] == "polyline"] == [
        "line l1",
        "line l2",
        "line l3",
    ]
    cdf = drawn(html, "cdf-chart", "?x=ranks")["children"][0]
    assert [n["attrs"]["class"] for n in cdf["children"] if n["tag"] == "polyline"] == [
        "line l1",
        "line l1",
        "line l2",
        "line l2",
        "line l3",
        "line l3",
    ]


@needs_node
def test_cdf_lines_take_their_sweep_series_color() -> None:
    """Block sizes 4 and 8 KiB are the Sweep's two series along ranks, blue and
    orange circles. Each CDF line takes its series' color, and the points of one
    series differ by shape, so ranks 1 keeps the series' circle and ranks 2 takes
    the first spare shape, a downward triangle, which no Sweep series has, not the
    square of a fourth series. The CDF gave its four lines three colors by point."""
    html = render_run([two_blocks({1: 1, 2: 4})])
    svg = drawn(html, "cdf-chart")["children"][0]
    kids = svg["children"]
    rows = drawn(html, "cdf-table")["children"][0]["children"][1:]
    keys = [r["children"][0]["children"][0]["children"][0] for r in rows]
    legend = [
        k["children"][0]["children"][0]
        for k in drawn(html, "sweep-chart")["children"][1]["children"]
    ]
    assert {
        "lines": [k["attrs"]["class"] for k in kids if k["tag"] == "polyline"],
        "marks": [
            (k["tag"], k["attrs"]["class"])
            for k in kids
            if k["tag"] in ("circle", "rect", "polygon")
        ],
        "keys": [
            (k["tag"], k["attrs"].get("points"), r["children"][1]["text"])
            for k, r in zip(keys, rows)
        ],
        "sweep": [(k["tag"], k["attrs"]["class"]) for k in legend],
    } == {
        "lines": ["line l1", "line l1", "line l2", "line l2"],
        "marks": [
            ("circle", "mark s1"),
            ("polygon", "mark s1"),
            ("circle", "mark s2"),
            ("polygon", "mark s2"),
        ],
        "keys": [
            ("circle", None, "ranks 1, block_size 4 KiB"),
            ("polygon", "7,13 13,2 1,2", "ranks 2, block_size 4 KiB"),
            ("circle", None, "ranks 1, block_size 8 KiB"),
            ("polygon", "7,13 13,2 1,2", "ranks 2, block_size 8 KiB"),
        ],
        "sweep": [("circle", "mark s1"), ("circle", "mark s2")],
    }


def fio_cdf_path(svg: dict[str, Any], low: float = 0) -> list[tuple[int, float]]:
    """Read the fio fixture's SVG path on its 1 ms to 100 s log axis."""
    first, *_, last = [
        node["attrs"]
        for node in svg["children"]
        if node["attrs"].get("class") == "grid"
    ]
    left, right = float(first["x1"]), float(first["x2"])
    bottom, top = float(first["y1"]), float(last["y1"])
    [line] = [n for n in svg["children"] if n["tag"] == "polyline"]
    points = [xy.split(",") for xy in line["attrs"]["points"].split()]
    return [
        (
            round(10 ** (6 + 5 * (float(x) - left) / (right - left))),
            round(low + (1 - low) * (bottom - float(y)) / (bottom - top), 6),
        )
        for x, y in points
    ]


def fio_cdf_readout(page: str, search: str, part: str) -> list[Any]:
    """Read one part of the run or compare page's rendered fio CDF."""
    if part == "note":
        return re.findall(r'<div id="cdf-table"></div><p class="note">(.*?)</p>', page)
    if part == "quantiles":
        [table] = fake_dom.dom(page, "cdf-table", search)["children"]
        return [[cell["text"] for cell in row["children"]] for row in table["children"]]
    svg, twin = fake_dom.dom(page, "cdf-chart", search)["children"]
    if part == "numbers":
        head, *rows = twin["children"][1]["children"]
        return [[cell["text"] for cell in row["children"]] for row in (head, rows[-1])]
    if part == "line":
        return fio_cdf_path(svg)
    if part == "polylines":
        return [n["attrs"]["class"] for n in svg["children"] if n["tag"] == "polyline"]
    return [
        (
            n["attrs"]["class"],
            next((c["text"] for c in n["children"] if c["tag"] == "title"), None),
        )
        for n in svg["children"]
        if n["attrs"].get("class", "").startswith(("mark ", "hollow "))
    ]


@needs_node
@pytest.mark.parametrize(
    ("part", "expected"),
    [
        (
            "quantiles",
            [
                ["", "Point", "Ops", "p50", "p90", "p99", "p99.9"],
                [
                    "",
                    "all",
                    "3,000",
                    "1.03 ms",
                    "1.03 ms",
                    "at least 16.9 s",
                    "at least 16.9 s",
                ],
            ],
        ),
        (
            "numbers",
            [
                ["point", "latency", "ops", "cumulative share"],
                ["all", "above 16.9 s", "3,000", "100%"],
            ],
        ),
        ("mark", [("hollow l1", "all: 2% above 16.9 s"), ("mark s1", None)]),
        (
            "line",
            [
                (1_032_191, 0),
                (1_032_191, 0.9),
                (4_128_767, 0.9),
                (4_128_767, 0.98),
                (16_911_433_728, 0.98),
            ],
        ),
        ("open-p50", [("hollow l1", "all: 62% above 16.9 s, p50 at least 16.9 s")]),
    ],
    ids=["quantiles", "numbers", "mark", "line", "open-p50"],
)
def test_run_cdf_shows_fio_open_bucket(part: str, expected: list[Any]) -> None:
    html = render_run([explore(*fio_open_cdf_repeats(open_p50=part == "open-p50"))])
    assert fio_cdf_readout(html, "?b=fio.job&p=read-and-write-80", part) == expected


@needs_node
@pytest.mark.parametrize(
    ("part", "expected"),
    [
        (
            "quantiles",
            [
                ["", "Point", "Ops", "p50", "p90", "p99", "p99.9"],
                [
                    "",
                    "all",
                    "3,000",
                    "1.03 ms",
                    "1.03 ms",
                    "at least 16.9 s",
                    "at least 16.9 s",
                ],
            ],
        ),
        ("mark", [("hollow l1", "all: 1.33% above 16.9 s"), ("mark s1", None)]),
        (
            "note",
            [
                (
                    "Each line pools the latency histograms of every repeat and rank of one "
                    "point. A percentile reads as at most the largest latency of its "
                    "histogram bucket, which is within 1/32 of the true value. In the "
                    "histogram bucket with fio's open top bin, it reads at least 16.9 s."
                ),
            ],
        ),
    ],
    ids=["quantiles", "mark", "note"],
)
def test_run_cdf_pools_closed_and_open_repeats(part: str, expected: list[Any]) -> None:
    html = render_run([explore(*fio_open_cdf_repeats(closed_repeats=1))])
    assert fio_cdf_readout(html, "?b=fio.job&p=read-and-write-80", part) == expected


@needs_node
@pytest.mark.parametrize(
    ("part", "expected"),
    [
        ("quantiles", ["", "Point", "Ops", "p50", "p90", "p99", "p99.9"]),
        ("numbers", ["point", "latency", "ops", "cumulative share"]),
    ],
    ids=["quantiles", "numbers"],
)
def test_run_cdf_heads_with_open_and_closed_points(
    part: str, expected: list[str]
) -> None:
    closed = [
        r.model_copy(
            update={
                "params": {**r.params, "job": "tiny-closed.fio"},
                "run_id": r.run_id.replace("T120000Z", "T130000Z"),
            }
        )
        for r in fio_open_cdf_repeats(closed_repeats=3)
    ]
    html = render_run([explore(*fio_open_cdf_repeats(), *closed)])
    search = "?b=fio.job&p=read-and-write-80&x=job"
    assert fio_cdf_readout(html, search, part)[0] == expected


@needs_node
@pytest.mark.parametrize(
    ("part", "expected"),
    [
        ("polylines", []),
        ("mark", [("hollow l1", "all: 100% above 16.9 s, p50 at least 16.9 s")]),
        (
            "quantiles",
            [
                ["", "Point", "Ops", "p50", "p90", "p99", "p99.9"],
                [
                    "",
                    "all",
                    "3,000",
                    "at least 16.9 s",
                    "at least 16.9 s",
                    "at least 16.9 s",
                    "at least 16.9 s",
                ],
            ],
        ),
        (
            "numbers",
            [
                ["point", "latency", "ops", "cumulative share"],
                ["all", "above 16.9 s", "3,000", "100%"],
            ],
        ),
    ],
    ids=["polylines", "mark", "quantiles", "numbers"],
)
def test_run_cdf_all_ops_in_open_bucket(part: str, expected: list[Any]) -> None:
    docs = [r.model_dump() for r in fio_open_cdf_repeats(open_p50=True)]
    for doc in docs:
        doc["phases"][0]["latency"].update(
            min_ns=EDGE,
            p50_ns=EDGE,
            p90_ns=EDGE,
            histogram={"scheme": "log2-linear-32", "counts": {959: 1000}},
        )
    html = render_run([explore(*(RunRecord.model_validate(doc) for doc in docs))])
    assert fio_cdf_readout(html, "?b=fio.job&p=read-and-write-80", part) == expected


@needs_node
def test_sweep_keeps_a_series_color_when_another_lacks_the_metric() -> None:
    """At 4 ops a repeat, block size 4 KiB holds no p99, which needs 100 ops, so
    the p99 Sweep draws only 8 KiB, at 100 ops a repeat. It keeps the orange of
    the second series, the color of its CDF lines."""
    blocks = [(b, r) for b in (4096, 8192) for r in (1, 2)]
    run = explore(
        *[
            write(h, r, 1, b, ops=4 if b == 4096 else 100)
            for h, (b, r) in enumerate(blocks)
        ]
    )
    html = render_run([run])
    chart, legend = drawn(html, "sweep-chart", "?m=p99")["children"]
    svg = drawn(html, "cdf-chart", "?m=p99")["children"][0]
    assert {
        "marks": [
            k["attrs"]["class"] for k in chart["children"] if k["tag"] == "circle"
        ],
        "sweep": [
            (
                k["children"][0]["children"][0]["attrs"]["class"],
                k["children"][1]["text"],
            )
            for k in legend["children"]
        ],
        "cdf": [k["attrs"]["class"] for k in svg["children"] if k["tag"] == "polyline"],
    } == {
        "marks": ["hollow l2", "hollow l2"],
        "sweep": [("mark s2", " block_size 8 KiB")],
        "cdf": ["line l1", "line l1", "line l2", "line l2"],
    }


@needs_node
@pytest.mark.parametrize(
    ("seconds", "labels", "top"),
    [
        pytest.param(
            {1: 1, 2: 4}, [("ranks 1", "19"), ("ranks 2", "19")], "26", id="apart"
        ),
        pytest.param({1: 1, 2: 1}, [], "12", id="together"),
    ],
)
def test_cdf_labels_lines_whose_ends_stand_apart(
    seconds: dict[int, int], labels: list[tuple[str, str]], top: str
) -> None:
    """A label above the plot names each CDF line's point by its rank count. When
    the ops of 1 rank take 250 ms and those of 2 ranks 1 s, the two rank counts'
    lines end apart, each pair that ends together shares one label, and the plot
    starts one label line lower, at y 26. When every line ends at 250 ms, the
    labels of 1 and 2 ranks would overlap, so neither is drawn, and the plot keeps
    its top at y 12. The labels take no lane, so the plot ends 16 px from the
    chart's 720 px edge, as it does with no label."""
    svg = drawn(render_run([two_blocks(seconds)]), "cdf-chart")["children"][0]
    kids = svg["children"]
    grid = [k for k in kids if k["attrs"].get("class") == "grid"]
    assert {
        "labels": [
            (k["text"], k["attrs"]["y"])
            for k in kids
            if k["attrs"].get("class") == "ink2"
            and k["attrs"].get("text-anchor") == "middle"
            and k["text"] != "Op latency, log scale"
        ],
        "top": grid[-1]["attrs"]["y1"],
        "right": grid[-1]["attrs"]["x2"],
    } == {"labels": labels, "top": top, "right": "704"}


def test_point_pools_histograms_and_copies_details() -> None:
    phase = make_phase(
        [(0, 10**9, 10**6, 100), (1, 2 * 10**9, 10**6, 100)],
        started_at=T0 + timedelta(seconds=1),
    )
    slow = SlowOpRecord(
        rank=1,
        op_index=3,
        latency_ns=2 * 10**9,
        started_at=T0 + timedelta(milliseconds=1500),
        path=None,
        errno="EIO",
    )
    lo, eth = (
        NicBytes(rx_bytes=10**9, tx_bytes=10**9),
        NicBytes(rx_bytes=3 * 10**6, tx_bytes=10**6),
    )
    calls = [
        ClientCounters(
            node=n,
            op_class="data",
            calls={
                "WRITE": NfsCalls(
                    ops=4,
                    bytes_sent=4 * 4096,
                    bytes_recv=0,
                    rtt_sum_ns=8 * 10**6 * (1 - n),
                    execute_sum_ns=2 * 10**6,
                    errors=1 - n,
                ),
                "COMMIT": NfsCalls(
                    ops=0,
                    bytes_sent=0,
                    bytes_recv=0,
                    rtt_sum_ns=0,
                    execute_sum_ns=0,
                    errors=0,
                ),
            },
        )
        for n in (0, 1)
    ]
    phase = phase.model_copy(
        update={
            "slow_ops": [slow],
            "client": calls,
            "node_counters": [
                NodeCounters(
                    node=0,
                    cpu_busy_pct=50.0,
                    net={"lo": lo, "eth0": eth},
                    mem_used_bytes=2**30,
                )
            ],
        }
    )
    side = SideFile(path="w0.ranks.json.gz", kind="ranks", sha256="0" * 64)
    records = [
        make_record(phase, run_id=f"w{i}", started_at=T0).model_copy(
            update={"side_files": [side], "client_idle": i == 0}
        )
        for i in range(2)
    ]
    (run,) = build_explorer(
        build_summary(records), {f"../recs/{r.run_id}.json": r for r in records}
    )
    (point,) = run_view(run).benchmarks[0].parts[0].points
    assert (point.caveats, point.solid) == ("imbalanced, busy client", False)
    assert all(
        "alone does not make a point hollow" in GLOSSARY[term]
        and "every page keeps the point solid" not in GLOSSARY[term].lower()
        and caveat not in HOLLOW_CAVEATS
        for term, caveat in (
            ("Imbalanced", "imbalanced"),
            ("Rate missed", "rate missed"),
            ("Copy not offloaded", "copy not offloaded"),
        )
    )
    assert point.cdf == [(10223615, 200), (20447231, 400)]
    assert first_detail(run).model_dump(mode="json") == {
        "run_id": "w0",
        "wall_ns": 2 * 10**9,
        "intervals": None,
        "rates": [],
        "left_out": "",
        "log": None,
        "slow_ops": [
            {"at_ns": 500_000_000, "latency_ns": 2 * 10**9, "rank": 1, "errno": "EIO"}
        ],
        "ranks": [
            {
                "rank": 0,
                "node": 0,
                "ops": 100,
                "duration_ns": 10**9,
                "load": 1.0,
                "fill": "mid",
            },
            {
                "rank": 1,
                "node": 1,
                "ops": 100,
                "duration_ns": 2 * 10**9,
                "load": 2.0,
                "fill": "d3",
            },
        ],
        "time_limited": False,
        "ranks_file": "jobs/w0/w0.ranks.json.gz",
        "ranks_sha256": "0" * 64,
        "raw_files": [],
        "phase_index": 0,
        "open_floor_ns": None,
        "nodes": [
            {
                "node": 0,
                "cpu_pct": 50.0,
                "net_bps": 2e6,
                "mem_bytes": 2**30,
                "net_host": None,
                "cpu_wait_pct": None,
            }
        ],
        "nfs": [
            {
                "op": "WRITE",
                "calls": 8,
                "rtt": "1.00 ms",
                "execute": "500 µs",
                "bytes_per_call": "4 KiB",
                "errors": 1,
            }
        ],
        "nfs_nodes": 2,
        "nfs_unread": [],
        "llite": None,
        "lustre": False,
        "llite_unreadable": None,
        "locks": None,
        "scans": None,
        "scan_calls": None,
        "cache": None,
        "errno": None,
        "causes": None,
    }


def test_details_leave_out_lost_claim_races() -> None:
    """A 2-rank `coord.claim` phase whose ranks lost 100 races, 10 in each 100 ms
    interval, with a slow lost race and a slow win. The repeat's details keep the
    win and no lost race, so the timeline draws no error for a lost rename."""
    phase = make_phase([(0, 10**9, 0, 100), (1, 10**9, 0, 100)], name="claim")
    series = IntervalRecord(
        width_ns=10**8,
        ops=[20] * 10,
        bytes=[0] * 10,
        errors={"ENOENT": [10] * 10},
        latency_p50_ns=[None] * 10,
        latency_p99_ns=[None] * 10,
    )
    lost = SlowOpRecord(
        rank=0,
        op_index=7,
        latency_ns=3 * 10**7,
        started_at=T0 + timedelta(milliseconds=200),
        path=None,
        errno="ENOENT",
    )
    won = lost.model_copy(update={"rank": 1, "latency_ns": 2 * 10**7, "errno": None})
    phase = PhaseRecord.model_validate(
        {
            **phase.model_dump(),
            "intervals": series,
            "errno_counts": {"ENOENT": 100},
            "slow_ops": [lost, won],
        }
    )
    record = make_record(phase, scenario="coord.claim", run_id="c0")
    (run,) = build_explorer(build_summary([record]), {"../recs/c0.json": record})
    detail = first_detail(run).model_dump(mode="json")
    assert (detail["intervals"]["errors"], detail["slow_ops"]) == (
        {},
        [{"at_ns": 200_000_000, "latency_ns": 2 * 10**7, "rank": 1, "errno": None}],
    )


def test_slow_op_start_counts_whole_microseconds() -> None:
    """A slow op that started 65 us into its repeat marks its start at 65,000 ns,
    though 65 us as float seconds times 10**9 is 64999.99999999999."""
    phase = make_phase([(0, 10**9, 0, 100)], name="create")
    slow = SlowOpRecord(
        rank=0,
        op_index=7,
        latency_ns=3 * 10**7,
        started_at=T0 + timedelta(microseconds=65),
        path=None,
        errno=None,
    )
    phase = phase.model_copy(update={"slow_ops": [slow]})
    record = make_record(phase, scenario="metadata.create", run_id="c0")
    (run,) = build_explorer(build_summary([record]), {"../recs/c0.json": record})
    assert first_detail(run).model_dump(mode="json")["slow_ops"] == [
        {"at_ns": 65_000, "latency_ns": 3 * 10**7, "rank": 0, "errno": None}
    ]


def listing(
    per_s: float, entries: float, reply: float, rtt_us: int, exe_us: int
) -> NfsPerCall:
    """Return one listing op's `NfsPerCall`: `per_s` calls per second, `entries`
    per call, `reply` bytes per call, and round trip and execute times in us."""
    return NfsPerCall(
        calls_per_s=per_s,
        entries_per_call=entries,
        bytes_recv_per_call=reply,
        rtt_per_call_ns=rtt_us * 1000,
        execute_per_call_ns=exe_us * 1000,
    )


LISTING_CALLS = [
    ClientCounters(node=0, op_class="data", per_call={}),
    ClientCounters(
        node=0,
        op_class="metadata",
        per_call={"READDIRPLUS": listing(20, 50, 4096, 7000, 7250)},
    ),
    ClientCounters(
        node=1,
        op_class="metadata",
        per_call={
            "READDIR": listing(4, 250, 2278, 31000, 31500),
            "READDIRPLUS": listing(25, 40, 3072, 1500, 2000),
        },
    ),
]


def paced(
    hour: int,
    wall_ns: int,
    due: int,
    response_ms: tuple[int, int],
    entry_us: int,
    done: int = 10,
) -> RunRecord:
    """Return a `metadata.list` record whose 2 ranks, on nodes 0 and 1, started
    `done` of the `due` scans of a 10 scans per second schedule, half each, over
    `wall_ns`, each of 200 ops. Its `scans` holds the p50 and p90 of
    `response_ms` and the p50 `entry_us` of `per_entry`, and its client counters
    hold `LISTING_CALLS`."""
    start = T0 + timedelta(hours=hour)
    scans = ScanRecord(
        scan_rate=10.0,
        due=due,
        done=done,
        entries=200 * done,
        scans_per_s=done * 10**9 / wall_ns,
        response=ScanLatency(
            p50_ns=response_ms[0] * 10**6, p90_ns=response_ms[1] * 10**6, p99_ns=None
        ),
        per_entry=ScanLatency(p50_ns=entry_us * 1000, p90_ns=40_000, p99_ns=None),
        md_ops_per_s=60.0,
    )
    half = done // 2
    phase = make_phase([(0, wall_ns, 0, half), (1, wall_ns, 0, half)], name="list")
    return make_record(
        phase.model_copy(update={"scans": scans, "client": LISTING_CALLS}),
        scenario="metadata.list",
        params={"scan_rate": 10.0, "entries_per_dir": 200},
        run_id=f"p{hour}",
        started_at=start,
    )


def test_paced_scans_add_response_metrics_and_scan_details() -> None:
    """The first of three repeats started 10 of its 12 due scans, and the last one
    ended 1.3 s into the phase. Its 7.7 scans per second fall below 19/20 of the
    asked 10, so the point keeps `rate missed`. The paced part offers the median
    and the min to max over repeats of each response percentile and of the
    per-entry p50, after its latency choices, which time each scan from its
    start, and keeps its default metric. The compare page, which builds its parts
    from the run page's, offers the same metrics."""
    records = [
        paced(0, 1_300_000_000, 12, (5, 460), 17),
        paced(1, 10**9, 10, (3, 12), 15),
        paced(2, 10**9, 10, (4, 20), 16),
    ]
    run = explore(*records)
    (part,) = run_view(run).benchmarks[0].parts
    assert [(m.id, m.label) for m in part.metrics] == [
        ("ops", "Op rate, MD ops/s"),
        ("p50", "Time from scan start p50"),
        ("p90", "Time from scan start p90"),
        ("p99", "Time from scan start p99"),
        ("p99.9", "Time from scan start p99.9"),
        ("max", "Time from scan start max"),
        ("response-p50", "Response from due time p50"),
        ("response-p90", "Response from due time p90"),
        ("response-p99", "Response from due time p99"),
        ("entry-p50", "Time per entry p50"),
    ]
    assert (part.default, part.latency) == ("ops", "Time from scan start")
    (point,) = part.points
    assert point.caveats == "rate missed"
    assert {k: v for k, v in point.values.items() if "-" in k} == {
        "response-p50": ("4.00 ms", "3.00 ms to 5.00 ms"),
        "response-p90": ("20.0 ms", "12.0 ms to 460 ms"),
        "response-p99": ("-", "p99 needs 100 ops; the largest repeat had 10"),
        "entry-p50": ("16.0 µs", "15.0 µs to 17.0 µs"),
    }
    assert point.numbers["response-p90"].model_dump() == {
        "median": 20e6,
        "min": 12e6,
        "max": 460e6,
    }
    detail = first_detail(run).model_dump(mode="json")
    assert (detail["scans"], detail["scan_calls"]) == (
        {
            "scan_rate": "10.0 scans/s",
            "scans_per_s": "7.7 scans/s",
            "due": 12,
            "done": 10,
            "not_started": 2,
            "entries": 2000,
            "response": ["5.00 ms", "460 ms", "-"],
            "per_entry": ["17.0 µs", "40.0 µs", "-"],
            "md_ops_per_s": "60.0 calls/s",
        },
        [
            {
                "node": 0,
                "op": "READDIRPLUS",
                "calls_per_s": "20.0 calls/s",
                "entries_per_call": "50.0",
                "bytes_per_call": "4 KiB",
                "rtt": "7.00 ms",
                "execute": "7.25 ms",
            },
            {
                "node": 1,
                "op": "READDIR",
                "calls_per_s": "4.0 calls/s",
                "entries_per_call": "250.0",
                "bytes_per_call": "2.22461 KiB",
                "rtt": "31.0 ms",
                "execute": "31.5 ms",
            },
            {
                "node": 1,
                "op": "READDIRPLUS",
                "calls_per_s": "25.0 calls/s",
                "entries_per_call": "40.0",
                "bytes_per_call": "3 KiB",
                "rtt": "1.50 ms",
                "execute": "2.00 ms",
            },
        ],
    )
    (compared,) = compare_view([run], build_summary(records)).benchmarks[0].parts
    assert [m.label for m in compared.metrics] == [
        "Op rate, MD ops/s",
        "Time from scan start p50",
        "Time from scan start p90",
        "Time from scan start p99",
        "Time from scan start p99.9",
        "Time from scan start max",
        "Response from due time p50",
        "Response from due time p90",
        "Response from due time p99",
        "Time per entry p50",
    ]


def scans_view(html: str) -> list[list[list[str]]]:
    """Run the script of page `html` under node and return each table that the
    Scans view drew, as rows of cell texts."""
    return [
        [[cell["text"] for cell in row["children"]] for row in table["children"]]
        for table in drawn(html, "scans-view")["children"]
        if table["tag"] == "table"
    ]


@needs_node
@pytest.mark.parametrize(
    ("done", "not_started", "counts", "response"),
    [
        pytest.param(
            612,
            3388,
            ["4,000", "612", "3,388"],
            "Response from due time, done scans only",
            id="short",
        ),
        pytest.param(
            4000, 0, ["4,000", "4,000", "0"], "Response from due time", id="full"
        ),
    ],
)
def test_scans_not_started_label_the_response_done_scans_only(
    done: int, not_started: int, counts: list[str], response: str
) -> None:
    """Not started is `due - done`, the due scans that no rank started. A repeat
    that started 612 of its 4,000 due scans left out 3,388, so its Scans view
    shows them beside Due and Done and labels the response done scans only. A
    repeat that started every due scan shows 0 and the plain label."""
    run = explore(paced(0, 400 * 10**9, 4000, (3, 12), 15, done=done))
    scans = first_detail(run).scans
    assert scans is not None
    assert scans.not_started == not_started
    numbers, percentiles = scans_view(job_html(run))[:2]
    shown = dict(zip(*numbers))
    assert [shown[k] for k in ("Due", "Done", "Not started")] == counts
    assert [row[0] for row in percentiles[1:]] == [response, "Time per entry"]


def test_a_part_with_unpaced_repeats_offers_no_scan_metrics() -> None:
    """An unpaced listing and a paced one share the `list` part, so its latency
    choices read op latency and no scan metric is offered, while the paced
    point's repeat still shows its scans. Off NFS no node holds `per_call`."""
    unpaced = make_record(
        make_phase([(0, 10**9, 0, 5)], name="list"),
        scenario="metadata.list",
        run_id="u",
    )
    local = paced(1, 10**9, 10, (3, 12), 15)
    phase = local.phases[0].model_copy(update={"client": None})
    run = explore(unpaced, local.model_copy(update={"phases": [phase]}))
    (part,) = run_view(run).benchmarks[0].parts
    assert (part.latency, [m.id for m in part.metrics]) == (
        "Op latency",
        ["ops", "p50", "p90", "p99", "p99.9", "max"],
    )
    details = {
        p.at["scan_rate"]: first_detail(run, p.jobs[0].run_id).model_dump()
        for p in part.points
    }
    assert (details["not set"]["scans"], details["10.0"]["scan_calls"]) == (None, None)
    assert details["10.0"]["scans"]["response"] == ("3.00 ms", "12.0 ms", "-")


def facts(
    node: int,
    kernel: str | None,
    cpu: tuple[str | None, int | None],
    mem_gb: float | None,
    nics: dict[str, int | None],
    vers: str | None,
) -> NodeFacts:
    """Return the facts of node `node` with CPU model and count `cpu` and `mem_gb`
    GB of memory, on a job of two targets: `make_record`'s local disk and `NFS`,
    mounted at version `vers` with options that name the server and the node's
    own address. When `vers` is None, the node resolved neither mount."""
    mounts: list[NodeMount | None] = [None, None]
    if vers is not None:
        options = {"vers": vers, "hard": "", "clientaddr": f"10.0.1.{node}"}
        mounts = [
            NodeMount(source="/dev/loop0", options={"rw": ""}),
            NodeMount(source="10.0.0.1:/home", options=options | {"addr": "10.0.0.1"}),
        ]
    return NodeFacts(
        node=node,
        kernel=kernel,
        cpu_model=cpu[0],
        cpus=cpu[1],
        mem_total_bytes=None if mem_gb is None else int(mem_gb * 10**9),
        nic_speeds_mbps=nics,
        mounts=mounts,
    )


_V42 = "/dev/loop0 rw; 10.0.0.1:/home hard, vers=4.2"


@pytest.mark.parametrize(
    ("nodes", "expected"),
    [
        (
            [
                facts(
                    0, "6.2.0", ("CPU A", 8), 16.0, {"eth0": 25_000, "lo": None}, "4.2"
                ),
                facts(1, "6.1.0", ("CPU A", 8), 16.2, {"eth0": 25_000}, "4.2"),
                facts(2, "6.1.0", (None, 8), 32.0, {"eth0": 1000, "eth1": 400}, "3"),
            ],
            [
                (
                    0,
                    "6.2.0",
                    "CPU A, 8 CPUs",
                    "16 GB",
                    "eth0 25 Gbit/s",
                    _V42,
                    ["kernel"],
                ),
                (1, "6.1.0", "CPU A, 8 CPUs", "16 GB", "eth0 25 Gbit/s", _V42, []),
                (
                    2,
                    "6.1.0",
                    "model not readable, 8 CPUs",
                    "32 GB",
                    "eth0 1 Gbit/s, eth1 400 Mbit/s",
                    "/dev/loop0 rw; 10.0.0.1:/home hard, vers=3",
                    ["memory", "nics", "mounts"],
                ),
            ],
        ),
        (
            [
                facts(0, None, (None, None), None, {"lo": None}, None),
                facts(1, "6.1.0", ("CPU A", 8), 16.0, {"eth0": 25_000}, "4.2"),
            ],
            [
                (
                    0,
                    "not readable",
                    "not readable",
                    "not readable",
                    "-",
                    "not resolved; not resolved",
                    [],
                ),
                (
                    1,
                    "6.1.0",
                    "CPU A, 8 CPUs",
                    "16 GB",
                    "eth0 25 Gbit/s",
                    _V42,
                    ["mounts"],
                ),
            ],
        ),
    ],
    ids=["most_nodes", "tie_to_the_lowest_node"],
)
def test_node_facts_mark_what_differs_from_most_nodes(
    nodes: list[NodeFacts], expected: list[tuple[object, ...]]
) -> None:
    """A fact is marked on each node whose text differs from the one most nodes
    have. 16.0 and 16.2 GB of memory both read 16 GB, and the addresses that every
    node's mount names differ by node, so neither marks a node. On a tie the
    lowest node's text counts, and an unknown fact never counts. A CPU whose
    model is unread names it and votes with its count alone, which matches."""
    shares = [(n.node, 10**9, 0, 4) for n in nodes]
    record = make_record(
        make_phase(shares, name="create"), scenario="metadata.create", run_id="m"
    )
    record = record.model_copy(
        update={"targets": [record.target, NFS], "node_facts": nodes}
    )
    assert [
        (f.node, f.kernel, f.cpu, f.memory, f.nics, f.mounts, f.differs)
        for f in (job_of(explore(record)).node_facts or [])
    ] == expected


def test_lustre_mount_names_the_client_version() -> None:
    """A Lustre mount's text ends in the Lustre client version the node read,
    and a node that read none, such as one of a record written before PRISM
    recorded it, shows no version and is marked as differing."""
    nodes = [
        facts(n, "6.1.0", ("CPU A", 8), 16.0, {"eth0": 25_000}, None).model_copy(
            update={
                "mounts": [
                    NodeMount(
                        source="mgs@tcp:/lfs",
                        options={"flock": "", "lazystatfs": ""},
                        lustre_version=version,
                    )
                ]
            }
        )
        for n, version in ((0, "2.15.5"), (1, None))
    ]
    shares = [(n.node, 10**9, 0, 4) for n in nodes]
    record = make_record(
        make_phase(shares, name="create"),
        scenario="metadata.create",
        run_id="m",
        fs_type="lustre",
    )
    record = record.model_copy(update={"node_facts": nodes})
    assert [
        (f.node, f.mounts, f.differs)
        for f in (job_of(explore(record)).node_facts or [])
    ] == [
        (0, "mgs@tcp:/lfs flock, lazystatfs, Lustre client 2.15.5", []),
        (1, "mgs@tcp:/lfs flock, lazystatfs", ["mounts"]),
    ]


def test_nfs_mount_adds_the_options_in_force() -> None:
    """An NFS mount's text adds the options in force to its mountinfo options,
    so the attribute cache times and `lookupcache`, which mountinfo leaves out
    at their defaults, show, and `clientaddr`, an address, stays out."""
    in_force = {"rw": "", "hard": "", "vers": "4.2", "clientaddr": "10.0.1.0"}
    in_force |= {"acregmin": "3", "acdirmin": "30", "lookupcache": "all"}
    mount = NodeMount(
        source="srv:/home",
        options={"rw": "", "hard": "", "vers": "4.2"},
        effective_options=in_force,
    )
    node = facts(0, "6.1.0", ("CPU A", 8), 16.0, {"eth0": 25_000}, None)
    record = make_record(
        make_phase([(0, 10**9, 0, 4)], name="stat"),
        scenario="metadata.stat",
        run_id="m",
        fs_type="nfs4",
    )
    record = record.model_copy(
        update={"node_facts": [node.model_copy(update={"mounts": [mount]})]}
    )
    assert [f.mounts for f in (job_of(explore(record)).node_facts or [])] == [
        "srv:/home acdirmin=30, acregmin=3, hard, lookupcache=all, rw, vers=4.2"
    ]


@needs_node
@pytest.mark.parametrize(
    ("calls", "note"),
    [
        ({}, "No NFS call in this phase: 0 RPCs on 2 nodes."),
        (
            None,
            (
                "NFS per-call counters not recorded: the target is not NFS, or "
                "the record comes from an older PRISM."
            ),
        ),
    ],
    ids=["recorded-zero", "not-recorded"],
)
def test_recorded_zero_nfs_calls_read_as_zero(
    calls: dict[str, NfsCalls] | None, note: str
) -> None:
    """A phase whose two nodes' NFS counters recorded no call, as when the
    client cache answered every stat, reads as 0 RPCs on 2 nodes, and only a
    phase whose nodes hold no per-op NFS counters reads as not recorded."""
    phase = make_phase([(0, 10**9, 0, 4), (1, 10**9, 0, 4)], name="stat")
    client = [
        ClientCounters(
            node=n, op_class=k, rpc_ops=None if calls is None else 0, calls=calls
        )
        for n in (0, 1)
        for k in ("data", "metadata")
    ]
    record = make_record(
        phase.model_copy(update={"client": client}),
        scenario="metadata.stat",
        fs_type="nfs4",
    )
    children = drawn(job_html(explore(record)), "nodes-view")["children"]
    assert [el["text"] for el in children if "NFS" in el["text"]] == [note]


@needs_node
@pytest.mark.parametrize(
    ("nodes", "notes"),
    [
        (
            2,
            [
                "No NFS call on the nodes that read them: 0 RPCs on 1 node.",
                (
                    "NFS per-call counters not read on node 1, as when a per-op "
                    "count fell between the readings, so its calls are unknown and left "
                    "out."
                ),
            ],
        ),
        (
            1,
            [
                (
                    "NFS per-call counters not read on node 0, as when a per-op "
                    "count fell between the readings, so its calls are unknown and left "
                    "out."
                ),
            ],
        ),
    ],
    ids=["one-of-two-fell", "only-node-fell"],
)
def test_nfs_node_whose_counters_fell_is_named(nodes: int, notes: list[str]) -> None:
    """On an nfs4 phase whose last node's per-op counters fell between the
    readings, the Nodes view names that node and leaves its calls out. The
    other node's recorded zero reads as no call on the nodes that read them, and
    a phase whose only node fell never reads as not NFS."""
    fell = nodes - 1
    phase = make_phase([(n, 10**9, 0, 4) for n in range(nodes)], name="stat")
    client = [
        ClientCounters(node=n, op_class=k, rpc_ops=0, calls={})
        for n in range(fell)
        for k in ("data", "metadata")
    ] + [ClientCounters(node=fell)]
    mounts = [MountState(node=n, state_calls={}) for n in range(fell)] + [
        MountState(node=fell, unread={"state_calls": "counter fell between readings"})
    ]
    record = make_record(
        phase.model_copy(update={"client": client, "mount_state": mounts}),
        scenario="metadata.stat",
        fs_type="nfs4",
    )
    children = drawn(job_html(explore(record)), "nodes-view")["children"]
    assert [el["text"] for el in children if "NFS" in el["text"]] == notes


def test_lustre_phase_without_root_names_why_and_shows_locks() -> None:
    """Without root a Lustre node reads no llite stats, and the detail gives its
    reason and each lock namespace, with the metadata client's RPC limit on its
    namespace. A node whose counting rank sits in a namespace other than the
    host's marks its network rate."""
    phase = make_phase([(0, 10**9, 0, 4)], name="steady")
    why = "listdir of /sys/kernel/debug/lustre/llite raised EACCES (needs root)"
    client = ClientCounters(
        node=0,
        llite_unreadable=why,
        ldlm={
            "lfs-MDT0000-mdc-ff01": LdlmNamespace(
                lock_count=12345,
                lru_size=0,
                lock_unused_count=0,
                lru_max_age_ns=3_900_000_000_000,
            ),
            "lfs-OST0000-osc-ff01": LdlmNamespace(lock_count=7, lru_size=None),
        },
        mdc_max_rpcs_in_flight={"lfs-MDT0000-mdc-ff01": 8},
    )
    nodes = NodeCounters(
        node=0,
        cpu_busy_pct=None,
        net={"eth0": NicBytes(rx_bytes=1, tx_bytes=1)},
        mem_used_bytes=None,
        netns="net:[4026532301]",
        netns_host=False,
    )
    phase = phase.model_copy(update={"client": [client], "node_counters": [nodes]})
    record = make_record(phase, run_id="l", fs_type="lustre")
    (run,) = build_explorer(build_summary([record]), {"../recs/l.json": record})
    detail = first_detail(run)
    assert detail.model_dump(include={"llite", "lustre", "llite_unreadable"}) == {
        "llite": None,
        "lustre": True,
        "llite_unreadable": [f"node 0: {why}"],
    }
    assert [lock.model_dump() for lock in detail.locks or []] == [
        {
            "node": 0,
            "namespace": "lfs-MDT0000-mdc-ff01",
            "locks": "12,345",
            "lru_size": "0",
            "unused": "0",
            "max_age": "3,900 s",
            "max_rpcs_in_flight": "8",
        },
        {
            "node": 0,
            "namespace": "lfs-OST0000-osc-ff01",
            "locks": "7",
            "lru_size": "-",
            "unused": "-",
            "max_age": "-",
            "max_rpcs_in_flight": "-",
        },
    ]
    assert [n.net_host for n in detail.nodes or []] == [False]


def nfs_calls(ops: int, rtt_ms: int) -> NfsCalls:
    return NfsCalls(
        ops=ops,
        bytes_sent=0,
        bytes_recv=0,
        rtt_sum_ns=ops * rtt_ms * 10**6,
        execute_sum_ns=0,
        errors=0,
    )


def tcp(sends: int, slots: float, backlog: float) -> TransportDelta:
    return TransportDelta(
        proto="tcp",
        connects=0,
        sends=sends,
        recvs=sends,
        bad_xids=0,
        slots_mean=slots,
        backlog_mean=backlog,
        sending_mean=0.0,
        pending_mean=0.0,
        max_slots=16,
    )


def statfs(inodes_free: int, avail_bytes: int) -> Statfs:
    return Statfs(
        inodes_total=10**6,
        inodes_free=inodes_free,
        avail_bytes=avail_bytes,
        total_bytes=2**41,
    )


def causes(fs_type: str, mounts: list[MountState], **update: Any) -> RunRecord:
    """Return a `metadata.create` record on `fs_type` whose one phase, 1,000 files
    created on each of nodes 0 and 1, read `mounts` and `update`."""
    phase = make_phase([(0, 10**9, 0, 1000), (1, 10**9, 0, 1000)], name="create")
    return make_record(
        phase.model_copy(update={"mount_state": mounts, **update}),
        scenario="metadata.create",
        params={"files_per_rank": 1000},
        path="/mnt/fs",
        fs_type=fs_type,
    )


def nfs_causes() -> RunRecord:
    """An nfs4 phase of 56.14 wire ops per op. Node 0's metadata RPCs were 3.07 in
    flight and node 1's 3.01, beside 3.5 data RPCs, with 1 and 2 retransmits.
    Each node created 1,000 files and used 16 MiB, node 0 sent 12 SEQUENCE calls
    of 2 ms and node 1 8 of 1 ms and 2 RENEW calls of 3 ms. Node 0 read three
    transports and its dentry cache and memory cgroup; node 1 could read neither
    its transports nor its cgroup, and read its dentry cache only before the
    phase."""
    gib = 2**30
    client = [
        ClientCounters(node=0, op_class="data", rpc_retrans=0, rpc_depth_mean=0.12),
        ClientCounters(node=0, op_class="metadata", rpc_retrans=1, rpc_depth_mean=3.07),
        ClientCounters(node=1, op_class="data", rpc_retrans=0, rpc_depth_mean=3.5),
        ClientCounters(node=1, op_class="metadata", rpc_retrans=2, rpc_depth_mean=3.01),
    ]
    mounts = [
        MountState(
            node=0,
            statfs_before=statfs(500_000, 2**40 + 2**24),
            statfs_after=statfs(499_000, 2**40),
            state_calls={"SEQUENCE": nfs_calls(12, 2)},
            events={
                "inode_revalidate": 300,
                "dentry_revalidate": 200,
                "silly_rename": 0,
            },
            transports=[tcp(100, 1.7, 0.0), tcp(200, 2.9, 0.02), tcp(300, 3.5, 0.0)],
        ),
        MountState(
            node=1,
            statfs_before=statfs(499_000, 2**40),
            statfs_after=statfs(498_000, 2**40 - 2**24),
            state_calls={"SEQUENCE": nfs_calls(8, 1), "RENEW": nfs_calls(2, 3)},
            events={"inode_revalidate": 100, "dentry_revalidate": 0, "silly_rename": 0},
            unread={"transports": "transport count changed from 2 to 1"},
        ),
    ]
    nodes = [
        NodeCounters(
            node=0,
            cpu_busy_pct=None,
            net=None,
            mem_used_bytes=None,
            dentries_before=DentryState(
                dentries=152_034, dentries_unused=120_001, dentries_negative=3_012
            ),
            dentries_after=DentryState(
                dentries=171_220, dentries_unused=133_540, dentries_negative=3_890
            ),
            memory_cgroup=CgroupMemory(
                cgroup="0::/job",
                cgroup_ns_root=False,
                memory_max_bytes=64 * gib,
                memory_current_before_bytes=3 * gib,
                memory_current_after_bytes=3 * gib + gib // 2,
                memory_peak_bytes=4 * gib,
                memory_events={"max": 0, "oom_kill": 0},
            ),
        ),
        NodeCounters(
            node=1,
            cpu_busy_pct=None,
            net=None,
            mem_used_bytes=None,
            dentries_before=DentryState(
                dentries=9, dentries_unused=8, dentries_negative=7
            ),
            unread={"memory_cgroup": "no cgroup v2 line in /proc/self/cgroup"},
        ),
    ]
    return causes("nfs4", mounts, client=client, node_counters=nodes, wire_per_op=56.14)


def causes_of(record: RunRecord) -> dict[str, Any]:
    detail = first_detail(explore(record))
    assert detail.causes is not None
    return detail.causes.model_dump()


def test_causes_view_nfs() -> None:
    """On NFS the client causes give the wire ops per op, the busiest node's
    metadata RPCs in flight, and the retransmits of both nodes. State ops and the
    events that rose sum the nodes, and a node's transports go by backlog per send,
    then requests outstanding per send. Each node gets its space and inodes, and
    a node that read its dentries or cgroup gets a line. Each unread source gives
    its reason."""
    shown = causes_of(nfs_causes())
    assert {k: v for k, v in shown.items() if k != "state_ops"} == {
        "wire_per_op": "56.1",
        "md_depth": "3.07 on node 0",
        "retrans": "3",
        "events": {"inode_revalidate": 400, "dentry_revalidate": 200},
        "transports": [
            {
                "node": 0,
                "target": "/mnt/fs",
                "transport": f"tcp #{i}",
                "sends": sends,
                "slots_per_send": slots,
                "backlog_per_send": backlog,
                "bad_xids": "0",
                "connects": "0",
            }
            for i, sends, slots, backlog in (
                (1, "200", "2.9", "0.02"),
                (2, "300", "3.5", "0.00"),
                (0, "100", "1.7", "0.00"),
            )
        ],
        "osc": None,
        "space": [
            {
                "node": 0,
                "target": "/mnt/fs",
                "inodes_free_change": "-1,000",
                "avail_change": "-16 MiB",
                "inodes_free": "499,000",
                "avail": "1 TiB",
            },
            {
                "node": 1,
                "target": "/mnt/fs",
                "inodes_free_change": "-1,000",
                "avail_change": "-16 MiB",
                "inodes_free": "498,000",
                "avail": "1023.98 GiB",
            },
        ],
        "nodes": [
            (
                "node 0: dentries 152,034 -> 171,220 (unused 120,001 -> 133,540, "
                "negative 3,012 -> 3,890); memory.max 64 GiB, current 3 GiB -> 3.5 GiB, "
                "peak 4 GiB; memory.events max +0, oom_kill +0"
            )
        ],
        "unread": [
            "node 1 transports: transport count changed from 2 to 1",
            "node 1 memory_cgroup: no cgroup v2 line in /proc/self/cgroup",
        ],
        "caption": "",
    }
    assert [(n["op"], n["calls"], n["rtt"]) for n in shown["state_ops"]] == [
        ("RENEW", 2, "3.00 ms"),
        ("SEQUENCE", 20, "1.60 ms"),
    ]


def test_causes_view_nfs_unread_node() -> None:
    """A node of the NFS mount whose counters were not read makes the metadata
    RPCs in flight and the retransmits `?`, never the largest depth or the sum
    of the node that was read."""
    record = nfs_causes()
    phase = record.phases[0]
    client = [c for c in phase.client or [] if c.node == 0] + [ClientCounters(node=1)]
    record = record.model_copy(
        update={"phases": [phase.model_copy(update={"client": client})]}
    )
    shown = causes_of(record)
    assert (shown["md_depth"], shown["retrans"]) == ("?", "?")


def test_causes_view_nfs_fallen_node() -> None:
    """A node whose per-op counters fell between the readings, as after a remount,
    has one client entry with every counter None and its mount state no
    `state_calls`, with the reason. It still counts as a node of the NFS mount, so
    the metadata RPCs in flight and the retransmits read `?`, not the largest
    depth and the sum of node 0 alone, and the reason is listed."""
    record = nfs_causes()
    phase = record.phases[0]
    client = [c for c in phase.client or [] if c.node == 0] + [ClientCounters(node=1)]
    fell = {"state_calls": "counter fell between readings"}
    mounts = [
        m
        if m.node == 0
        else m.model_copy(update={"state_calls": None, "unread": {**m.unread, **fell}})
        for m in phase.mount_state or []
    ]
    update = {"client": client, "mount_state": mounts}
    record = record.model_copy(update={"phases": [phase.model_copy(update=update)]})
    shown = causes_of(record)
    assert (shown["md_depth"], shown["retrans"]) == ("?", "?")
    assert "node 1 state_calls: counter fell between readings" in shown["unread"]


def test_causes_view_nfs_without_a_rise_has_no_events() -> None:
    """An NFS phase whose event counters all stayed put gives no events table."""
    mounts = [MountState(node=0, events={"inode_revalidate": 0, "silly_rename": 0})]
    assert causes_of(causes("nfs4", mounts))["events"] is None


def test_causes_view_lustre_lists_clients_by_least_space() -> None:
    """On Lustre each object storage client gives its grant and its target's space
    before and after the phase, the least space after first and an unreadable one
    last. No NFS counter applies, a node whose statfs failed reads `?`, and one
    that read statfs only after the phase reads `?` for each change."""

    def osc(grant: int | None, avail: int | None) -> OscState:
        return OscState(
            grant_bytes_before=grant,
            grant_bytes_after=0 if grant is not None else None,
            avail_bytes_before=avail,
            avail_bytes_after=avail,
        )

    mounts = [
        MountState(
            node=0,
            osc={
                "lfs-OST0000-osc-ff01": osc(2**22, 2**39),
                "lfs-OST0001-osc-ff01": osc(None, None),
                "lfs-OST000c-osc-ff01": osc(0, 21 * 2**30),
            },
            unread={"statfs": "statvfs of /mnt/fs raised ESTALE"},
        ),
        MountState(node=1, statfs_after=statfs(9, 2**20)),
    ]
    shown = causes_of(causes("lustre", mounts))
    assert shown["osc"] == [
        {"node": 0, "target": "/mnt/fs", "osc": name, "grant": grant, "avail": avail}
        for name, grant, avail in (
            ("lfs-OST000c-osc-ff01", "0 B -> 0 B", "21 GiB -> 21 GiB"),
            ("lfs-OST0000-osc-ff01", "4 MiB -> 0 B", "512 GiB -> 512 GiB"),
            ("lfs-OST0001-osc-ff01", "? -> ?", "? -> ?"),
        )
    ]
    assert {k: shown[k] for k in ("md_depth", "state_ops", "events", "transports")} == {
        "md_depth": "-",
        "state_ops": None,
        "events": None,
        "transports": None,
    }
    assert [
        [s[k] for k in ("inodes_free_change", "avail_change", "inodes_free", "avail")]
        for s in shown["space"]
    ] == [["?", "?", "?", "?"], ["?", "?", "9", "1 MiB"]]
    assert shown["unread"] == ["node 0 statfs: statvfs of /mnt/fs raised ESTALE"]


def test_causes_view_local_caption() -> None:
    """A target that is neither NFS nor Lustre says so, and gives only its space
    and inodes, a row per target of a target list, and the node's cgroup, here
    with no limit and no peak."""
    mounts = [
        MountState(
            node=0,
            target=t,
            statfs_before=statfs(9, 2**20),
            statfs_after=statfs(10, 2**21),
        )
        for t in (0, 1)
    ]
    cgroup = CgroupMemory(
        cgroup="0::/job",
        cgroup_ns_root=False,
        memory_max_bytes=None,
        memory_current_before_bytes=2**30,
        memory_current_after_bytes=2**30,
        memory_peak_bytes=None,
        memory_events={"max": 1},
    )
    node = NodeCounters(
        node=0, cpu_busy_pct=None, net=None, mem_used_bytes=None, memory_cgroup=cgroup
    )
    record = causes("xfs", mounts, node_counters=[node])
    targets = [record.target.model_copy(update={"path": p}) for p in ("/a", "/b")]
    shown = causes_of(record.model_copy(update={"targets": targets}))
    row = {
        "node": 0,
        "inodes_free_change": "+1",
        "avail_change": "+1 MiB",
        "inodes_free": "10",
        "avail": "2 MiB",
    }
    assert {
        k: shown[k]
        for k in (
            "wire_per_op",
            "md_depth",
            "retrans",
            "osc",
            "space",
            "nodes",
            "caption",
        )
    } == {
        "wire_per_op": "-",
        "md_depth": "-",
        "retrans": "-",
        "osc": None,
        "space": [{**row, "target": "/a"}, {**row, "target": "/b"}],
        "nodes": [
            "node 0: memory.max max, current 1 GiB -> 1 GiB; memory.events max +1"
        ],
        "caption": "No NFS or Lustre client counters on xfs.",
    }


def test_causes_name_each_target() -> None:
    """A node whose ranks used two targets gives each target's transports and
    object storage clients with the target's path. A transport whose line prints
    no counters, as an rdma one, reads `-` in each column. The caption names the
    target that is neither NFS nor Lustre."""
    osc = OscState(
        grant_bytes_before=0,
        grant_bytes_after=0,
        avail_bytes_before=0,
        avail_bytes_after=0,
    )
    rdma = TransportDelta(
        proto="rdma",
        connects=None,
        sends=None,
        recvs=None,
        bad_xids=None,
        slots_mean=None,
        backlog_mean=None,
        sending_mean=None,
        pending_mean=None,
        max_slots=None,
    )
    mounts = [
        MountState(node=0, target=t, transports=[x], osc={"lfs-osc": osc})
        for t, x in ((0, tcp(1, 1.0, 0.0)), (1, rdma))
    ]
    record = causes("nfs4", mounts)
    targets = [
        record.target.model_copy(update={"path": p, "fs_type": t})
        for p, t in (("/a", "nfs4"), ("/b", "xfs"))
    ]
    shown = causes_of(record.model_copy(update={"targets": targets}))
    assert shown["caption"] == "No NFS or Lustre client counters on xfs."
    assert [list(t.values()) for t in shown["transports"]] == [
        [0, "/a", "tcp #0", "1", "1.0", "0.00", "0", "0"],
        [0, "/b", "rdma #0", "-", "-", "-", "-", "-"],
    ]
    assert [(o["node"], o["target"]) for o in shown["osc"]] == [(0, "/a"), (0, "/b")]


def nodes_view(record: RunRecord) -> list[tuple[str, str]]:
    """Run the job page script of `record` under node and return each element of
    its Nodes view up to the node facts table, a table as its header cells joined
    by ` | `."""
    out: list[tuple[str, str]] = []
    for k in drawn(job_html(explore(record)), "nodes-view")["children"]:
        text = k["text"]
        if k["tag"] == "table":
            text = " | ".join(c["text"] for c in k["children"][0]["children"])
        if text.startswith("Node | Kernel"):
            return out
        out.append((k["tag"], text))
    return out


def lustre_causes() -> RunRecord:
    """A lustre phase whose node read one lock namespace and one object storage
    client, and no statfs."""
    ns = LdlmNamespace(
        lock_count=31_904,
        lru_size=32_000,
        lock_unused_count=0,
        lru_max_age_ns=3_900 * 10**9,
    )
    osc = OscState(
        grant_bytes_before=2**22,
        grant_bytes_after=0,
        avail_bytes_before=2**39,
        avail_bytes_after=2**39,
    )
    mount = MountState(node=0, osc={"lfs-OST0000-osc-ff01": osc})
    client = [ClientCounters(node=0, ldlm={"lfs-MDT0000-mdc-ff01": ns})]
    return causes("lustre", [mount], client=client)


@needs_node
def test_client_causes_panel_renders() -> None:
    """The Nodes view of an NFS repeat ends with its client causes: the title, a
    line of the wire ops per op, metadata RPCs in flight, and retransmits, then a
    table each of state ops, events, transports, and space, the node line, and the
    unread reasons. The line is left out when it would read only `-`, and kept
    when one of its values is known. A Lustre repeat's lock table gives the
    unused locks and the LRU max age, and its panel a table of object storage
    clients. A local target's panel gives its caption, and no space table when no
    rank read its mount."""
    title = ("h4", "Client causes, read before and after the phase, not inside it")
    space = (
        "table",
        (
            "Node | Target | Free inodes, change | Available, change | Free inodes after "
            "| Available after"
        ),
    )
    nfs = nodes_view(nfs_causes())
    kids = drawn(job_html(explore(nfs_causes())), "nodes-view")["children"]
    (transports,) = [
        k
        for k in kids
        if k["tag"] == "table"
        and "NFS transport" in [c["text"] for c in k["children"][0]["children"]]
    ]
    assert [c["text"] for c in transports["children"][1]["children"]] == [
        "0",
        "/mnt/fs",
        "tcp #1",
        "200",
        "2.9",
        "0.02",
        "0",
        "0",
    ]
    assert nfs[nfs.index(title) :] == [
        title,
        (
            "p",
            (
                "Wire ops per op 56.1 · Metadata RPCs in flight 3.07 on node 0 · "
                "Retransmits 3"
            ),
        ),
        ("table", "NFS state op, all nodes | Calls | Round trip per call"),
        ("table", "NFS event that rose, all nodes | Rise"),
        (
            "table",
            (
                "Node | Target | NFS transport | Sends | Requests outstanding per send | "
                "Backlog per send | Unmatched replies | Connects"
            ),
        ),
        space,
        (
            "p",
            (
                "node 0: dentries 152,034 -> 171,220 (unused 120,001 -> 133,540, "
                "negative 3,012 -> 3,890); memory.max 64 GiB, current 3 GiB -> 3.5 GiB, "
                "peak 4 GiB; memory.events max +0, oom_kill +0"
            ),
        ),
        (
            "p",
            (
                "Unread: node 1 transports: transport count changed from 2 to 1; node 1 "
                "memory_cgroup: no cgroup v2 line in /proc/self/cgroup."
            ),
        ),
    ]
    lustre = nodes_view(lustre_causes())
    locks = (
        "table",
        (
            "Node | Lustre lock namespace | Locks held after the phase | LRU size | "
            "Unused in the LRU | LRU max age | Max RPCs in flight"
        ),
    )
    assert locks in lustre
    kids = drawn(job_html(explore(lustre_causes())), "nodes-view")["children"]
    (row,) = [
        [c["text"] for c in k["children"][1]["children"]]
        for k in kids
        if k["tag"] == "table"
        and k["children"][0]["children"][1]["text"] == "Lustre lock namespace"
    ]
    assert row == ["0", "lfs-MDT0000-mdc-ff01", "31,904", "32,000", "0", "3,900 s", "-"]
    (clients,) = [
        [c["text"] for c in k["children"][1]["children"]]
        for k in kids
        if k["tag"] == "table"
        and "Lustre object storage client"
        in [c["text"] for c in k["children"][0]["children"]]
    ]
    assert clients == [
        "0",
        "/mnt/fs",
        "lfs-OST0000-osc-ff01",
        "4 MiB -> 0 B",
        "512 GiB -> 512 GiB",
    ]
    assert lustre[lustre.index(title) :] == [
        title,
        (
            "table",
            (
                "Node | Target | Lustre object storage client | Grant, before -> after | "
                "Available, before -> after"
            ),
        ),
        space,
    ]
    mount = MountState(
        node=0, statfs_before=statfs(9, 2**20), statfs_after=statfs(10, 2**21)
    )
    local = nodes_view(causes("xfs", [mount]))
    assert local[local.index(title) :] == [
        title,
        ("p", "No NFS or Lustre client counters on xfs."),
        space,
    ]
    unwatched = nodes_view(causes("xfs", []))
    assert unwatched[unwatched.index(title) :] == [
        title,
        ("p", "No NFS or Lustre client counters on xfs."),
    ]
    shared = nodes_view(
        nfs_causes().model_copy(
            update={
                "phases": [
                    nfs_causes().phases[0].model_copy(update={"wire_per_op": None})
                ]
            }
        )
    )
    assert shared[shared.index(title) + 1] == (
        "p",
        "Wire ops per op - · Metadata RPCs in flight 3.07 on node 0 · Retransmits 3",
    )


WIDE_SCANS = ScanRecord(
    scan_rate=10.0,
    due=10,
    done=10,
    entries=2000,
    scans_per_s=10.0,
    response=ScanLatency(p50_ns=3 * 10**6, p90_ns=12 * 10**6, p99_ns=None),
    per_entry=ScanLatency(p50_ns=15_000, p90_ns=40_000, p99_ns=None),
    md_ops_per_s=60.0,
)


def wide(
    nodes: int, fs_type: str, ranks: int | None = None, **update: Any
) -> RunRecord:
    """Return a paced `metadata.list` record with one rank on each of the first
    `ranks` nodes, on every node when `ranks` is None. Each rank runs for 1 s, and
    the op rate falls as node numbers rise, so the last node with a rank is the
    slowest."""
    rank_count = nodes if ranks is None else ranks
    phase = make_phase(
        [(n, 10**9, 0, 10 * (rank_count - n)) for n in range(rank_count)], name="list"
    )
    return make_record(
        phase.model_copy(update={"scans": WIDE_SCANS, **update}),
        scenario="metadata.list",
        params={"scan_rate": 10.0, "entries_per_dir": 200},
        path="/mnt/fs",
        fs_type=fs_type,
        facts=False,
    )


def wide_nfs(nodes: int, ranks: int | None = None) -> RunRecord:
    """Return a `wide` record on nfs4 whose every node, with or without a rank,
    holds dentry counts, an unread memory cgroup, mount space, two transports,
    and listing calls. Node 0 has the most metadata RPCs in flight."""
    node_counters = [
        NodeCounters(
            node=n,
            cpu_busy_pct=None,
            net=None,
            mem_used_bytes=None,
            dentries_before=DentryState(
                dentries=100, dentries_unused=0, dentries_negative=0
            ),
            dentries_after=DentryState(
                dentries=100 + n, dentries_unused=0, dentries_negative=0
            ),
            unread={"memory_cgroup": "no cgroup v2 line in /proc/self/cgroup"},
        )
        for n in range(nodes)
    ]
    mount_state = [
        MountState(
            node=n,
            statfs_before=statfs(500_000, 2**40),
            statfs_after=statfs(499_000, 2**40),
            state_calls={},
            transports=[tcp(100, 1.0, 0.5), tcp(100, 1.0, 2.0)],
        )
        for n in range(nodes)
    ]
    client = [
        counters
        for n in range(nodes)
        for counters in (
            ClientCounters(node=n, op_class="data", rpc_ops=0, rpc_retrans=0, calls={}),
            ClientCounters(
                node=n,
                op_class="metadata",
                rpc_ops=10,
                rpc_retrans=1,
                calls={"READDIRPLUS": nfs_calls(10, 1)},
                per_call={"READDIRPLUS": listing(10, 50, 4096, 1000, 1200)},
                rpc_depth_mean=5.0 if n == 0 else 1.0,
            ),
        )
    ]
    return wide(
        nodes,
        "nfs4",
        ranks=ranks,
        node_counters=node_counters,
        mount_state=mount_state,
        client=client,
    )


def wide_lustre(nodes: int) -> RunRecord:
    """Return a Lustre scan record with two object storage clients and two lock
    namespaces on each node."""
    ost0 = OscState(
        grant_bytes_before=2**22,
        grant_bytes_after=0,
        avail_bytes_before=2**39,
        avail_bytes_after=2**39,
    )
    ost1 = OscState(
        grant_bytes_before=2**22,
        grant_bytes_after=0,
        avail_bytes_before=2**30,
        avail_bytes_after=2**30,
    )
    return wide(
        nodes,
        "lustre",
        mount_state=[
            MountState(
                node=n, osc={"lfs-OST0000-osc-ff01": ost0, "lfs-OST0001-osc-ff01": ost1}
            )
            for n in range(nodes)
        ],
        client=[
            ClientCounters(
                node=n,
                ldlm={
                    "lfs-MDT0000-mdc-ff01": LdlmNamespace(lock_count=0, lru_size=0),
                    "lfs-OST0000-osc-ff01": LdlmNamespace(lock_count=14, lru_size=0),
                },
            )
            for n in range(nodes)
        ],
    )


def fell_nfs(nodes: int) -> RunRecord:
    """Return an NFS scan record whose per-op counters fell on every node."""
    return wide(
        nodes,
        "nfs4",
        client=[ClientCounters(node=n) for n in range(nodes)],
        mount_state=[
            MountState(node=n, unread={"state_calls": "counter fell between readings"})
            for n in range(nodes)
        ],
    )


LLITE_WHY = "listdir of /sys/kernel/debug/lustre/llite raised EACCES (needs root)"


def no_llite(nodes: int) -> RunRecord:
    """Return a Lustre scan record whose llite stats need root on every node."""
    return wide(
        nodes,
        "lustre",
        client=[
            ClientCounters(node=n, llite_unreadable=LLITE_WHY) for n in range(nodes)
        ],
    )


NODES_NOTE = (
    "Left out: 1 of 33 nodes. The node, lock namespace, transport, object storage "
    "client, and mount tables, the dentry and memory lines, and the Unread line keep "
    "the 32 slowest, slowest first by the node rate in csv/nodes.csv. For each of its "
    "mounts, a kept node shows only its busiest transport, its object storage client "
    "with the least space after the phase, and its lock namespace with the most locks. "
    "Sums and maxima still cover every node. csv/nodes.csv holds every node's bytes and "
    "rate, and phases[0] of the record holds every node's node_counters, client, and "
    "mount_state."
)
SCANS_NOTE = (
    "The calls table keeps the same 32 of the 33 nodes as Nodes, in the same order. "
    "phases[0].client of the record holds every node's calls."
)


@needs_node
def test_repeat_past_32_nodes_keeps_the_32_slowest_on_every_node_list() -> None:
    """A repeat of 33 nodes keeps the 32 slowest in every per-node list, slowest
    first. Each kept node and mount shows only its busiest transport. Sums and
    maxima use every node. Nodes and Scans say what they leave out and where to
    find every node's rows."""
    record = wide_nfs(33)
    run = explore(record)
    detail = first_detail(run)
    kept = list(range(32, 0, -1))
    assert detail.causes is not None
    assert record.run_id in {row.run_id for row in build_summary([record]).nodes}
    assert [n.node for n in detail.nodes or []] == kept
    assert [(t.node, t.transport) for t in detail.causes.transports or []] == [
        (n, "tcp #1") for n in kept
    ]
    assert [s.node for s in detail.causes.space] == kept
    assert detail.causes.nodes == [
        f"node {n}: dentries 100 -> {100 + n} (unused 0 -> 0, negative 0 -> 0)"
        for n in kept
    ]
    assert detail.causes.unread == [
        f"node {n} memory_cgroup: no cgroup v2 line in /proc/self/cgroup" for n in kept
    ]
    assert [c.node for c in detail.scan_calls or []] == kept
    assert [(u.op, u.calls) for u in detail.nfs or []] == [("READDIRPLUS", 330)]
    assert (detail.nfs_nodes, detail.causes.md_depth, detail.causes.retrans) == (
        33,
        "5.00 on node 0",
        "33",
    )
    html = job_html(run)
    assert drawn(html, "nodes-view")["children"][0]["text"] == NODES_NOTE
    assert [
        k["text"] for k in drawn(html, "scans-view")["children"] if k["tag"] == "p"
    ] == [SCANS_NOTE]


@needs_node
def test_repeat_of_32_nodes_keeps_every_node_in_node_order() -> None:
    """A repeat of 32 nodes keeps every node's rows in node order and every
    transport. Nodes and Scans show no notes about omitted rows."""
    record = wide_nfs(32)
    run = explore(record)
    detail = first_detail(run)
    every = list(range(32))
    assert detail.causes is not None
    assert [n.node for n in detail.nodes or []] == every
    assert [(t.node, t.transport) for t in detail.causes.transports or []] == [
        (n, t) for n in every for t in ("tcp #1", "tcp #0")
    ]
    assert [s.node for s in detail.causes.space] == every
    assert [line.split(":")[0] for line in detail.causes.nodes] == [
        f"node {n}" for n in every
    ]
    assert [line.split(" memory_cgroup")[0] for line in detail.causes.unread] == [
        f"node {n}" for n in every
    ]
    assert [c.node for c in detail.scan_calls or []] == every
    assert [(u.op, u.calls) for u in detail.nfs or []] == [("READDIRPLUS", 320)]
    assert (detail.nfs_nodes, detail.causes.md_depth, detail.causes.retrans) == (
        32,
        "5.00 on node 0",
        "32",
    )
    assert "cut" not in detail.model_dump(mode="json")
    html = job_html(run)
    assert not any(
        k["text"].startswith("Left out") for k in drawn(html, "nodes-view")["children"]
    )
    assert [
        k["text"] for k in drawn(html, "scans-view")["children"] if k["tag"] == "p"
    ] == []


def test_node_without_a_rank_share_comes_after_the_nodes_with_a_rate() -> None:
    """A node with counters but no rank share has no node rate, so it comes after
    the nodes with one, ties by node number. Of nodes 31 and 32, which ran no
    rank, the page shows 31 last and leaves out 32."""
    record = wide_nfs(33, ranks=31)
    run = explore(record)
    detail = first_detail(run)
    shown = [*range(30, -1, -1), 31]
    assert detail.causes is not None
    assert [n.node for n in detail.nodes or []] == shown
    assert [s.node for s in detail.causes.space] == shown
    assert [(t.node, t.transport) for t in detail.causes.transports or []] == [
        (n, "tcp #1") for n in shown
    ]


@needs_node
def test_nodes_note_counts_the_nodes_without_a_rate_it_keeps() -> None:
    """When a node without a rate fills one of the 32 places, the Nodes note
    counts it beside the 31 slowest. The Scans note says it keeps the same nodes
    as Nodes."""
    record = wide_nfs(33, ranks=31)
    html = job_html(explore(record))
    assert drawn(html, "nodes-view")["children"][0]["text"] == NODES_NOTE.replace(
        "keep the 32 slowest,", "keep the 31 slowest and 1 node without a rate,"
    )
    assert [
        k["text"] for k in drawn(html, "scans-view")["children"] if k["tag"] == "p"
    ] == [SCANS_NOTE]


def test_nodes_note_claims_no_rate_order_when_no_kept_node_has_a_rate() -> None:
    """When no kept node has a rate, the Nodes note counts the 32 nodes without
    a rate. It claims no order by rate. The nodes come in node number order."""
    record = wide_nfs(33)
    phase = record.phases[0]
    per_rank = [rank.model_copy(update={"node": 33}) for rank in phase.per_rank]
    phase = phase.model_copy(update={"per_rank": per_rank})
    record = record.model_copy(update={"phases": [phase]})
    run = explore(record)
    detail = first_detail(run)
    assert detail.cut is not None
    assert detail.cut.nodes == NODES_NOTE.replace(
        "the 32 slowest, slowest first by the node rate in csv/nodes.csv.",
        "32 nodes without a rate.",
    )
    assert [n.node for n in detail.nodes or []] == list(range(32))


@pytest.mark.parametrize("nodes", [33, 32], ids=["33-nodes", "32-nodes"])
def test_lustre_repeat_past_32_nodes_keeps_one_client_and_namespace_per_mount(
    nodes: int,
) -> None:
    """Past 32 nodes, the slowest nodes come first. Each kept node and mount
    keeps the object storage client with the least space after the phase and the
    lock namespace with the most locks. At 32 nodes every client and namespace
    stays in today's order."""
    record = wide_lustre(nodes)
    run = explore(record)
    detail = first_detail(run)
    assert detail.causes is not None
    if nodes == 33:
        kept = list(range(32, 0, -1))
        osc = [(n, "lfs-OST0001-osc-ff01") for n in kept]
        locks = [(n, "lfs-OST0000-osc-ff01") for n in kept]
    else:
        every = list(range(32))
        osc = [
            (n, name)
            for n in every
            for name in ("lfs-OST0001-osc-ff01", "lfs-OST0000-osc-ff01")
        ]
        locks = [
            (n, name)
            for n in every
            for name in ("lfs-MDT0000-mdc-ff01", "lfs-OST0000-osc-ff01")
        ]
    assert [(o.node, o.osc) for o in detail.causes.osc or []] == osc
    assert [(lock.node, lock.namespace) for lock in detail.locks or []] == locks


@needs_node
@pytest.mark.parametrize("nodes", [33, 32], ids=["33-nodes", "32-nodes"])
def test_nfs_unread_sentence_past_32_nodes_names_the_shown_nodes_and_counts_the_rest(
    nodes: int,
) -> None:
    """Past 32 nodes, the sentence about unread NFS per-call counters names the
    nodes that the per-node tables show, slowest first, and counts the rest.
    Node 32, the slowest, is last in record order and comes first. At 32 nodes
    the sentence reads as today."""
    record = fell_nfs(nodes)
    run = explore(record)
    detail = first_detail(run)
    shown = list(range(32, 0, -1)) if nodes == 33 else list(range(32))
    assert detail.nfs_unread == shown
    listed = ", ".join(str(n) for n in shown)
    more = ", and 1 more" if nodes == 33 else ""
    sentence = (
        f"NFS per-call counters not read on nodes {listed}{more}, as when a per-op "
        "count fell between the readings, so their calls are unknown and left out."
    )
    html = job_html(run)
    assert [
        k["text"]
        for k in drawn(html, "nodes-view")["children"]
        if k["text"].startswith("NFS per-call")
    ] == [sentence]


@needs_node
@pytest.mark.parametrize("nodes", [33, 32], ids=["33-nodes", "32-nodes"])
def test_llite_sentence_past_32_nodes_names_the_shown_nodes_and_counts_the_rest(
    nodes: int,
) -> None:
    """Past 32 nodes, the sentence about unreadable llite stats gives the reasons
    of the nodes that the per-node tables show, slowest first, and counts the rest.
    Node 32, the slowest, is last in record order and its reason comes first.
    At 32 nodes the sentence reads as today."""
    record = no_llite(nodes)
    run = explore(record)
    detail = first_detail(run)
    shown = list(range(32, 0, -1)) if nodes == 33 else list(range(32))
    reasons = [f"node {n}: {LLITE_WHY}" for n in shown]
    assert detail.llite_unreadable == reasons
    end = "; and 1 more." if nodes == 33 else "."
    html = job_html(run)
    assert [
        k["text"]
        for k in drawn(html, "nodes-view")["children"]
        if k["text"].startswith("Lustre llite")
    ] == ["Lustre llite stats not readable: " + "; ".join(reasons) + end]


@needs_node
@pytest.mark.parametrize("fs_type", ["nfs4", "lustre"], ids=["nfs", "llite"])
def test_unread_sentences_count_the_nodes_left_out_when_none_is_shown(
    fs_type: str,
) -> None:
    """When the page leaves out every node of an unread list, as node 0, the
    fastest of 33, its sentence still counts them, so a reader learns that
    the sums leave some node out."""
    if fs_type == "nfs4":
        record = wide(
            33,
            "nfs4",
            client=[
                ClientCounters(node=0),
                *(
                    ClientCounters(node=n, op_class=k, rpc_ops=0, calls={})
                    for n in range(1, 33)
                    for k in ("data", "metadata")
                ),
            ],
            mount_state=[
                MountState(
                    node=0, unread={"state_calls": "counter fell between readings"}
                ),
                *(MountState(node=n, state_calls={}) for n in range(1, 33)),
            ],
        )
    else:
        record = wide(
            33,
            "lustre",
            client=[
                ClientCounters(node=0, llite_unreadable=LLITE_WHY),
                *(ClientCounters(node=n) for n in range(1, 33)),
            ],
        )
    run = explore(record)
    detail = first_detail(run)
    html = job_html(run)
    texts = [k["text"] for k in drawn(html, "nodes-view")["children"]]
    if fs_type == "nfs4":
        assert detail.nfs_unread == []
        assert [s for s in texts if s.startswith("No NFS call")] == [
            "No NFS call on the nodes that read them: 0 RPCs on 32 nodes."
        ]
        assert [s for s in texts if s.startswith("NFS per-call")] == [
            (
                "NFS per-call counters not read on 1 omitted node, as when a per-op "
                "count fell between the readings, so its calls are unknown and left out."
            )
        ]
    else:
        assert detail.llite_unreadable is None
        assert [s for s in texts if s.startswith("Lustre llite")] == [
            "Lustre llite stats not readable: 1 reason left out."
        ]


def many_ranks(ranks: int) -> RunRecord:
    """A `data.write` record places rank `r` on node `r // 129`.
    Duration and load ratio rise with rank."""
    return make_record(
        make_phase(
            [(r // 129, 10**9 + r * 10**6, 10**6, 4) for r in range(ranks)],
            name="write-4096",
        ),
        params={"file_size": [4096], "block_size": 4096},
        run_id="big",
    )


RANKS_NOTE = (
    "1,024 of 1,025 ranks shown, 1 left out: the 32 lowest load ratios, the 32 "
    "highest, and 960 evenly spaced between, in rank order. csv/ranks.csv holds "
    "every rank of every repeat."
)
RAW_NOTE = (
    "Left out: 1 of 65 raw files. The links above are those of the 32 slowest and "
    "the 32 fastest ranks by load ratio, slowest first. The record's side_files "
    "list every file."
)
FACTS_NOTE = (
    "Left out: 1 of the record's 33 nodes. The facts table shows the nodes with a "
    "marked fact first, then the lowest-numbered of the rest, 32 in all. The "
    "record's node_facts holds every node."
)


@needs_node
@pytest.mark.parametrize("ranks", [1025, 1024], ids=["1025-ranks", "1024-ranks"])
def test_repeat_past_1024_ranks_keeps_1024_by_the_strip_rule(ranks: int) -> None:
    """Past 1024 ranks, Ranks uses the graphs page's strip rule and says so under
    the colors. It keeps the 32 lowest load ratios, the 32 highest, and 960
    evenly spaced between, in rank order. At 1024 ranks it shows every rank
    without a note."""
    record = many_ranks(ranks)
    run = explore(record)
    detail = first_detail(run)
    html = job_html(run)
    if ranks == 1025:
        assert [r.rank for r in detail.ranks or []] == [
            r for r in range(1025) if r != 991
        ]
        assert drawn(html, "ranks-view")["children"][1]["text"] == RANKS_NOTE
    else:
        assert [r.rank for r in detail.ranks or []] == list(range(1024))
        assert "cut" not in detail.model_dump(mode="json")
        assert not any(
            k["text"].startswith("1,024 of")
            for k in drawn(html, "ranks-view")["children"]
        )


@needs_node
@pytest.mark.parametrize("ranks", [65, 64], ids=["65-files", "64-files"])
def test_repeat_past_64_raw_files_links_the_32_slowest_and_32_fastest(
    ranks: int,
) -> None:
    """Past 64 raw files, the page links those of the 32 slowest and 32 fastest
    ranks by load ratio, slowest first. A note says what was left out. At 64
    files the page links every file in record order."""
    record = many_ranks(ranks).model_copy(
        update={
            "side_files": [
                SideFile(path=f"r{r}-write-4096.json", kind="raw", sha256="0" * 64)
                for r in range(ranks)
            ]
        }
    )
    run = explore(record)
    detail = first_detail(run)
    html = job_html(run)
    names = [posixpath.basename(u) for u in detail.raw_files or []]
    if ranks == 65:
        assert names == [
            f"r{r}-write-4096.json" for r in [*range(64, 32, -1), *range(31, -1, -1)]
        ]
        assert [
            k["text"]
            for k in drawn(html, "nodes-view")["children"]
            if k["text"].startswith("Left out: 1 of 65")
        ] == [RAW_NOTE]
    else:
        assert names == [f"r{r}-write-4096.json" for r in range(64)]
        assert not any(
            k["text"].startswith("Left out")
            for k in drawn(html, "nodes-view")["children"]
        )


@needs_node
@pytest.mark.parametrize("nodes", [33, 32], ids=["33-nodes", "32-nodes"])
def test_record_past_32_nodes_keeps_its_marked_facts_first(nodes: int) -> None:
    """Past 32 nodes, the facts table keeps the nodes with a marked fact first,
    then the lowest-numbered of the rest. Every node votes on `differs`.
    A note says what was left out. At 32 nodes every row stays in node order."""
    record = make_record(
        make_phase([(n, 10**9, 0, 4) for n in range(nodes)], name="create"),
        scenario="metadata.create",
        run_id="m",
    )
    record = record.model_copy(
        update={
            "node_facts": [
                f.model_copy(update={"kernel": "6.9.0"}) if f.node == 20 else f
                for f in record.node_facts or []
            ]
        }
    )
    run = explore(record)
    view = job_of(run)
    rows = view.node_facts or []
    html = job_html(run)
    assert [f.differs for f in rows if f.node == 20] == [["kernel"]]
    if nodes == 33:
        assert [f.node for f in rows] == [20, *range(20), *range(21, 32)]
        assert [
            k["text"]
            for k in drawn(html, "nodes-view")["children"]
            if k["text"].startswith("Left out: 1 of the record's")
        ] == [FACTS_NOTE]
    else:
        assert [f.node for f in rows] == list(range(32))
        assert view.facts_cut is None
        assert not any(
            k["text"].startswith("Left out")
            for k in drawn(html, "nodes-view")["children"]
        )


def test_raw_files_without_load_ratios_link_the_64_lowest_numbered_ranks() -> None:
    """A repeat without load ratios for some raw files links the
    raw files of its 64 lowest-numbered ranks and says so."""
    record = RunRecord.model_validate_json(FIO.read_text()).model_copy(
        update={
            "side_files": [
                SideFile(
                    path=f"r{r}-read-and-write-80.json", kind="raw", sha256="0" * 64
                )
                for r in range(65)
            ]
        }
    )
    detail = first_detail(explore(record))
    assert [posixpath.basename(u) for u in detail.raw_files or []] == [
        f"r{r}-read-and-write-80.json" for r in range(64)
    ]
    assert detail.model_dump(mode="json")["cut"]["raw_files"] == (
        "Left out: 1 of 65 raw files. The links above are those of the 64 "
        "lowest-numbered ranks. The record's side_files list every file."
    )


def test_repeat_past_1024_ranks_strips_its_load_order() -> None:
    """The strip rule selects ranks in load order and lists them in rank order.
    The load ratios rise and fall as rank increases. Rank 288 has the 992nd
    lowest load ratio, the only position the strip skips."""
    record = make_record(
        make_phase(
            [(r // 129, 10**9 + (7 * r % 1025) * 10**6, 10**6, 4) for r in range(1025)],
            name="write-4096",
        ),
        params={"file_size": [4096], "block_size": 4096},
        run_id="big",
    )
    run = explore(record)
    detail = first_detail(run)
    assert [r.rank for r in detail.ranks or []] == [r for r in range(1025) if r != 288]


@pytest.mark.parametrize("fs_type", ["nfs4", "lustre"], ids=["nfs", "lustre"])
def test_sums_read_every_node_past_32_nodes(fs_type: Literal["nfs4", "lustre"]) -> None:
    """Past 32 nodes, the event, state op, and llite tables sum every node.
    The total is 561 over all 33 nodes. The 32 shown nodes alone sum to 560."""
    if fs_type == "nfs4":
        record = wide(
            33,
            "nfs4",
            mount_state=[
                MountState(
                    node=n,
                    state_calls={"SEQUENCE": nfs_calls(n + 1, 1)},
                    events={
                        "inode_revalidate": n + 1,
                        "dentry_revalidate": 0,
                        "silly_rename": 0,
                    },
                )
                for n in range(33)
            ],
        )
    else:
        record = wide(
            33,
            "lustre",
            client=[
                ClientCounters(
                    node=n,
                    llite={
                        "read_bytes": LliteCount(samples=n + 1, bytes=4096 * (n + 1))
                    },
                )
                for n in range(33)
            ],
        )
    run = explore(record)
    detail = first_detail(run)
    if fs_type == "nfs4":
        assert detail.causes is not None
        assert detail.causes.events == {"inode_revalidate": 561}
        assert [(u.op, u.calls) for u in detail.causes.state_ops or []] == [
            ("SEQUENCE", 561)
        ]
    else:
        assert [(c.counter, c.samples) for c in detail.llite or []] == [
            ("read_bytes", 561)
        ]


def test_facts_vote_counts_a_left_out_node() -> None:
    """Node 32 is outside the table and gives 6.8.0-1 a 17-to-16 majority.
    The table marks nodes 0 to 15. A vote over the 32 shown rows would tie,
    and node 0's 6.9.0 would win."""
    record = make_record(
        make_phase([(n, 10**9, 0, 4) for n in range(33)], name="create"),
        scenario="metadata.create",
        run_id="m",
    )
    record = record.model_copy(
        update={
            "node_facts": [
                f.model_copy(update={"kernel": "6.9.0"}) if f.node < 16 else f
                for f in record.node_facts or []
            ]
        }
    )
    run = explore(record)
    rows = job_of(run).node_facts or []
    assert [(f.node, f.differs) for f in rows] == [
        (n, ["kernel"]) for n in range(16)
    ] + [(n, []) for n in range(16, 32)]


@needs_node
def test_nodes_note_names_the_index_of_the_phase_it_cut() -> None:
    """The notes name the index of the phase whose rows they leave out.
    A warmup puts the measured phase at phases[1]."""
    record = wide_nfs(33)
    record = record.model_copy(
        update={
            "phases": [
                make_phase(
                    [(n, 10**9, 0, 1) for n in range(33)],
                    name="warmup",
                    kind=SpanKind.WARMUP,
                ),
                *record.phases,
            ]
        }
    )
    run = explore(record)
    detail = first_detail(run)
    assert detail.phase_index == 1
    html = job_html(run)
    assert drawn(html, "nodes-view")["children"][0]["text"] == NODES_NOTE.replace(
        "phases[0]", "phases[1]"
    )
    assert [
        k["text"] for k in drawn(html, "scans-view")["children"] if k["tag"] == "p"
    ] == [SCANS_NOTE.replace("phases[0]", "phases[1]")]


def test_repeat_past_both_bounds_picks_raw_files_by_every_ranks_load() -> None:
    """Past 1024 ranks and 64 raw files, the raw links use every rank's load
    ratio to pick the slowest and fastest. That includes rank 991, which the
    rank colors leave out."""
    record = many_ranks(1025).model_copy(
        update={
            "side_files": [
                SideFile(path=f"r{r}-write-4096.json", kind="raw", sha256="0" * 64)
                for r in range(1025)
            ]
        }
    )
    run = explore(record)
    detail = first_detail(run)
    assert [posixpath.basename(u) for u in detail.raw_files or []] == [
        f"r{r}-write-4096.json" for r in [*range(1024, 992, -1), *range(31, -1, -1)]
    ]
    cut = detail.cut
    assert cut is not None
    assert cut.ranks == RANKS_NOTE
    assert cut.raw_files == (
        "Left out: 961 of 1,025 raw files. The links above are those of the 32 slowest "
        "and the 32 fastest ranks by load ratio, slowest first. The record's side_files "
        "list every file."
    )


def test_cut_repeat_without_calls_has_no_scans_note() -> None:
    """A repeat past 32 nodes with no scan calls table gets no Scans note.
    The note describes the calls table."""
    record = wide_lustre(33)
    run = explore(record)
    detail = first_detail(run)
    assert detail.scan_calls is None
    assert detail.cut is not None
    assert detail.cut.scans is None


@pytest.mark.parametrize(
    ("interval_ns", "rate"),
    [(300_000_000, 533.33), (None, 666.67)],
    ids=["over-interval", "older-record-over-wall"],
)
def test_node_network_rate_covers_the_window_of_its_bytes(
    interval_ns: int | None, rate: float
) -> None:
    """An agent.session startup phase of 240,000,000 ns whose node readings,
    300,000,000 ns apart, counted 160 bytes on eth0 gives 533.33 B/s, over the
    readings' window as `cpu_busy_pct` is, not 666.67 B/s over the phase's wall.
    A record without `interval_ns` keeps the wall."""
    phase = make_phase([(0, 240_000_000, 0, 4)], name="startup")
    node = NodeCounters(
        node=0,
        cpu_busy_pct=None,
        net={
            "eth0": NicBytes(rx_bytes=80, tx_bytes=80),
            "lo": NicBytes(rx_bytes=10**6, tx_bytes=10**6),
        },
        mem_used_bytes=None,
        interval_ns=interval_ns,
    )
    record = make_record(phase.model_copy(update={"node_counters": [node]}))
    (run,) = build_explorer(build_summary([record]), {"../recs/r.json": record})
    detail = first_detail(run)
    assert [round(n.net_bps or 0, 2) for n in detail.nodes or []] == [rate]


HOST_NOTES = {
    False: "* The rank that read this node counts the interfaces of a network "
    "namespace other than the host's, such as a container's, which may carry none "
    "of the storage traffic.",
    None: "? Not readable whether the rank that read this node counts the host's "
    "network namespace: it runs in a PID namespace of its own, as in a container, "
    "may not read PID 1's namespace, or the record comes from an older PRISM. Its "
    "interfaces may carry none of the storage traffic.",
}


@needs_node
@pytest.mark.parametrize(
    ("netns_host", "rate"),
    [(True, "2 B/s"), (False, "2 B/s *"), (None, "2 B/s ?")],
    ids=["host", "other-namespace", "not-readable"],
)
def test_node_network_rate_marks_a_namespace_not_known_as_the_hosts(
    netns_host: bool | None, rate: str
) -> None:
    """A node's network rate carries a mark, with its note under the table, unless
    the counting rank read that it counts the host's network namespace, since a
    container's interfaces may carry none of the storage traffic."""
    phase = make_phase([(0, 10**9, 0, 4)], name="steady")
    node = NodeCounters(
        node=0,
        cpu_busy_pct=None,
        net={"eth0": NicBytes(rx_bytes=1, tx_bytes=1)},
        mem_used_bytes=None,
        netns="net:[4026536251]",
        netns_host=netns_host,
    )
    record = make_record(phase.model_copy(update={"node_counters": [node]}))

    children = drawn(job_html(explore(record)), "nodes-view")["children"]
    at = next(i for i, el in enumerate(children) if el["tag"] == "table")
    table, rest = children[at], children[at + 1 :]

    assert table["children"][1]["children"][3]["text"] == rate
    notes = [el["text"] for el in rest if el["text"] in HOST_NOTES.values()]
    assert notes == ([] if netns_host else [HOST_NOTES[netns_host]])


def test_lustre_phase_sums_llite_and_links_its_raw_output() -> None:
    """In the steady phase, nodes 0 and 1 counted 3 and 5 opens of 1 ms and 3 ms in
    all, so an open took 500 us, and node 0 counted 4 reads of 16 KiB in all. Each
    phase links the raw files of its own name beside the record."""
    startup, steady = (
        make_phase([(0, 10**9, 0, 4), (1, 10**9, 0, 4)], name=name)
        for name in ("startup", "steady")
    )
    llite = [
        {
            "open": LliteCount(samples=3, time_ns=10**6),
            "read_bytes": LliteCount(samples=4, bytes=16384),
        },
        {"open": LliteCount(samples=5, time_ns=3 * 10**6)},
    ]
    steady = steady.model_copy(
        update={
            "client": [ClientCounters(node=n, llite=c) for n, c in enumerate(llite)]
        }
    )
    raw = [
        SideFile(path=f"a-agent/r{rank}-{phase}.json", kind="raw", sha256="0" * 64)
        for phase, rank in (("startup", 0), ("steady", 0), ("steady", 1))
    ]
    ranks = SideFile(path="a.ranks.json.gz", kind="ranks", sha256="0" * 64)
    record = make_record(
        startup, steady, scenario="agent.session", run_id="a", fs_type="lustre"
    ).model_copy(update={"side_files": [ranks, *raw]})
    (run,) = build_explorer(build_summary([record]), {"../recs/a.json": record})
    shown = {"llite", "lustre", "raw_files"}
    assert {
        p.label: p.detail.model_dump(include=shown) for p in job_of(run).phases
    } == {
        "startup": {
            "llite": None,
            "lustre": False,
            "raw_files": ["jobs/a/a-agent/r0-startup.json"],
        },
        "steady": {
            "llite": [
                {
                    "counter": "open",
                    "samples": 8,
                    "bytes_per_sample": "-",
                    "time_per_sample": "500 µs",
                },
                {
                    "counter": "read_bytes",
                    "samples": 4,
                    "bytes_per_sample": "4 KiB",
                    "time_per_sample": "-",
                },
            ],
            "lustre": True,
            "raw_files": [
                "jobs/a/a-agent/r0-steady.json",
                "jobs/a/a-agent/r1-steady.json",
            ],
        },
    }


_RANKS_ONLY = [SideFile(path="m.ranks.json.gz", kind="ranks", sha256="0" * 64)]


@pytest.mark.parametrize(
    ("fs_type", "client", "side_files", "lustre", "raw_files"),
    [
        ("ext4", None, None, False, None),
        ("lustre", [ClientCounters(node=0)], _RANKS_ONLY, True, []),
        ("lustre", None, _RANKS_ONLY, False, []),
    ],
    ids=["older_record", "lustre_without_llite", "lustre_without_client_counters"],
)
def test_detail_says_what_the_record_lacks(
    fs_type: str,
    client: list[ClientCounters] | None,
    side_files: list[SideFile] | None,
    lustre: bool,
    raw_files: list[str] | None,
) -> None:
    """A record without node facts gets no facts table. A Lustre phase whose
    client entries hold no llite stats is told apart from a phase with no client
    entries, as a neighbor's phase is, and a record whose side files hold no raw
    file of the phase from a record that predates side files."""
    phase = make_phase([(0, 10**9, 0, 4)], name="create")
    record = make_record(
        phase.model_copy(update={"client": client}),
        scenario="metadata.create",
        fs_type=fs_type,
        facts=False,
    )
    view = job_of(explore(record.model_copy(update={"side_files": side_files})))
    detail = view.phases[0].detail
    assert (view.node_facts, detail.llite, detail.lustre, detail.raw_files) == (
        None,
        None,
        lustre,
        raw_files,
    )


@pytest.mark.parametrize(
    ("bare", "cdf"), [(False, [(10223615, 200)]), (True, None)], ids=["all", "one_bare"]
)
def test_cdf_needs_every_repeat_histogram(
    bare: bool, cdf: list[tuple[int, int]] | None
) -> None:
    phase = make_phase([(0, 10**9, 10**6, 100)])
    second = phase
    if bare:
        latency = phase.latency.model_copy(update={"histogram": None})
        second = phase.model_copy(update={"latency": latency})
    records = [make_record(p, run_id=f"w{i}") for i, p in enumerate([phase, second])]
    (point,) = run_view(explore(*records)).benchmarks[0].parts[0].points
    assert point.cdf == cdf


def test_scale_lines_hold_the_coordinate_that_keeps_x_apart() -> None:
    """2 ranks on 1 node, 2 on 2, and 4 on 1 share x = 2 ranks and x = 1 node when
    every scale coordinate moves along x. A line along ranks then holds nodes, so
    2 and 4 ranks on 1 node make one line, and a line along nodes holds ranks per
    node, which no two points share. Each point was a line of its own along ranks."""
    part = (
        run_view(
            explore(write(0, 2, 1, 4096), write(1, 2, 2, 4096), write(2, 4, 1, 4096))
        )
        .benchmarks[0]
        .parts[0]
    )
    assert [(s.x, s.drop, [ln.points for ln in s.lines]) for s in part.sweeps] == [
        ("ranks", ["ranks_per_node"], [[0, 2], [1]]),
        ("nodes", ["ranks"], [[0], [1], [2]]),
    ]


@needs_node
def test_a_step_that_changes_nodes_and_ranks_per_node_makes_no_scaling_call() -> None:
    """`data.write` runs at 2 MB/s on 2 ranks of 2 nodes and at 1 MB/s on 4 ranks
    of 1 node, with 3 and 2 repeats. The step changes the ranks, the node
    count, and the ranks per node, so neither the line along ranks nor the one
    along nodes has a peak, a knee, or an efficiency, and the answer gives the
    medians and makes no call. All table rows give the same reason, including
    a hollow point at 4 ranks and a failed level at 8 ranks. The Sweep draws
    the two marks unjoined."""
    run = explore(
        *[
            write(i, ranks, nodes, 4096, op_s=op_s)
            for i, (ranks, nodes, op_s) in enumerate(
                [(2, 2, 1), (4, 1, 4)] * 2 + [(2, 2, 1)]
            )
        ],
        write(5, 8, 1, 4096).model_copy(
            update={"status": "failed", "error": DISK_FULL}
        ),
    )
    (bench,) = run_view(run).benchmarks
    html = render_run([run])
    (table,) = drawn(html, "scaling")["children"]
    caption, _, *rows = table["children"]
    svg = drawn(html, "sweep-chart")["children"][0]
    why = "a step changes both the node count and the ranks per node"
    assert {
        "answers": bench.answers,
        "lines": [
            (s.x, ln.no_call, ln.peak, ln.knee, ln.past)
            for s in bench.parts[0].sweeps
            for ln in s.lines
        ],
        "caption": caption["text"],
        "rows": [[td["text"] for td in tr["children"]] for tr in rows],
        "sweep": [
            (k["tag"], k["attrs"]["class"])
            for k in svg["children"]
            if k["tag"] in ("circle", "polyline")
        ],
    } == {
        "answers": [
            (
                "data.write: goes from 2.00 MB/s at 2 to 1.00 MB/s at 4 ranks, with "
                f"no scaling call because {why}, op latency max 250 ms against p50 "
                "250 ms (1.00x) at ranks 2, nodes 2, ranks per node 1"
            ),
            "data.write: 1 of 1 repeats failed (io_error) at 8r·1n: disk full",
        ],
        "lines": [
            ("ranks", why, f"No peak or knee: {why}", "", ""),
            (
                "nodes",
                "a step changes both the ranks and the ranks per node",
                "No peak or knee: a step changes both the ranks and the ranks per node",
                "",
                "",
            ),
        ],
        "caption": (
            "Scaling not recorded: the records come from an older PRISM. "
            f"No peak or knee: {why}."
        ),
        "rows": [
            [
                "2",
                "2.00 MB/s",
                "1.00 MB/s",
                "-",
                "-",
                "-",
                "no: a step changes both the node count and the ranks per node",
            ],
            [
                "4",
                "1.00 MB/s",
                "1.00 MB/s",
                "-",
                "-",
                "-",
                "no: a step changes both the node count and the ranks per node",
            ],
            [
                "8",
                "none: every record failed (io_error)",
                "-",
                "-",
                "-",
                "-",
                "no: a step changes both the node count and the ranks per node",
            ],
        ],
        "sweep": [("circle", "mark s1"), ("circle", "hollow l1")],
    }


def write_read(
    hour: int, ranks: int, nodes: int, op_s: int, path: str, read: bool
) -> RunRecord:
    """Return a `data.write` record on `path` of a write phase and, with `read`, a
    read phase, each of `ranks` ranks spread over `nodes` nodes, each rank moving
    1 MB in 4 ops over `op_s` seconds, with `WEAK` work."""
    shares = [(i * nodes // ranks, op_s * 10**9, 10**6, 4) for i in range(ranks)]
    start = T0 + timedelta(hours=hour)
    record = make_record(
        *[
            make_phase(shares, name=name, started_at=start)
            for name in ("write-4096", "read-4096")[: 2 if read else 1]
        ],
        params={"file_size": [4096]},
        run_id=f"w{hour}",
        started_at=start,
        path=path,
    )
    return record.model_copy(update={"workload": WEAK})


_NO_CALL = "a step changes both the node count and the ranks per node"


@pytest.mark.parametrize(
    ("placements", "answers"),
    [
        (
            [
                ("/mnt/a", 2, 2, 1, True),
                ("/mnt/a", 4, 1, 4, True),
                ("/mnt/b", 4, 1, 4, True),
            ],
            [
                (
                    "data.write: target ext4:/mnt/a: write goes from 2.00 MB/s at 2 "
                    "to 1.00 MB/s at 4 ranks (weak scaling: file_size 4 KiB each, "
                    "fixed), op latency max 250 ms against p50 250 ms (1.00x) at "
                    "ranks 2, nodes 2, ranks per node 1; read goes from 2.00 MB/s at "
                    "2 to 1.00 MB/s at 4 ranks (weak scaling: file_size 4 KiB each, "
                    "fixed), op latency max 250 ms against p50 250 ms (1.00x) at "
                    "ranks 2, nodes 2, ranks per node 1; no phase makes a scaling "
                    f"call because {_NO_CALL}"
                ),
                (
                    "data.write: target ext4:/mnt/b: write 1.00 MB/s at 4 ranks on 1 "
                    "node, 3 repeats, op latency max 1.00 s against p50 1.00 s "
                    "(1.00x); read 1.00 MB/s at 4 ranks on 1 node, 3 repeats, op "
                    "latency max 1.00 s against p50 1.00 s (1.00x)"
                ),
            ],
        ),
        (
            [("/mnt/a", 2, 2, 1, True), ("/mnt/a", 4, 1, 4, False)],
            [
                (
                    "data.write: write goes from 2.00 MB/s at 2 to 1.00 MB/s at 4 "
                    "ranks (weak scaling: file_size 4 KiB each, fixed), with no "
                    f"scaling call because {_NO_CALL}, op latency max 250 ms against "
                    "p50 250 ms (1.00x) at ranks 2, nodes 2, ranks per node 1; read "
                    "2.00 MB/s at 2 ranks on 2 nodes, 3 repeats, op latency max 250 "
                    "ms against p50 250 ms (1.00x)"
                )
            ],
        ),
    ],
    ids=["every_phase", "one_phase"],
)
def test_answer_gives_the_no_call_reason_of_every_phase_once(
    placements: list[tuple[str, int, int, int, bool]], answers: list[str]
) -> None:
    """`data.write` writes and reads 2 MB/s on 2 ranks of 2 nodes and 1 MB/s on 4
    ranks of 1 node, 3 repeats each. Both phases' lines make no scaling call for
    one reason, so that target's answer line gives the reason once, at its end.
    Each phase's clause gave it, before its held work. A target whose phases
    have no line keeps its clauses. When only the write phase ran on 4 ranks, the
    read phase has one point and no reason, so the write clause keeps its own,
    after its held work."""
    run = explore(
        *[
            write_read(3 * k + i, ranks, nodes, op_s, path, read)
            for k, (path, ranks, nodes, op_s, read) in enumerate(placements)
            for i in range(3)
        ]
    )
    (bench,) = run_view(run).benchmarks
    assert bench.answers == answers


@needs_node
def test_a_ranks_sweep_that_fills_a_node_then_adds_nodes_keeps_its_call() -> None:
    """`prism plan expand examples/plans/metadata-limits-1-64.yaml --site
    sites/slurm.yaml`, at 8 ranks per node, places 1, 2, 4, and 8 ranks on 1 node
    and 16, 32, and 64 ranks on 2, 4, and 8 nodes. Here each rank writes 1 MB/s,
    3 repeats each. Each step changes the ranks per node or the node count, never
    both, so the line along ranks makes its call. The answer reads it, and with
    no x in the URL the Sweep draws its one scaling table."""
    placements = [(1, 1), (2, 1), (4, 1), (8, 1), (16, 2), (32, 4), (64, 8)]
    run = explore(
        *[
            write(7 * k + i, ranks, nodes, 4096)
            for k in range(3)
            for i, (ranks, nodes) in enumerate(placements)
        ]
    )
    tables = drawn(render_run([run]), "scaling")["children"]
    assert {
        "answers": run_view(run).benchmarks[0].answers,
        "captions": [t["children"][0]["text"] for t in tables],
    } == {
        "answers": [
            (
                "data.write: keeps scaling to 64 ranks, reaching 64.00 MB/s, op latency "
                "p99 250 ms against p50 250 ms (1.00x) at ranks 32, nodes 4, ranks per "
                "node 8"
            )
        ],
        "captions": [
            (
                "Scaling not recorded: the records come from an older PRISM. Peak "
                "64.00 MB/s at 64 ranks. No supported decrease: "
                "no step falls beyond the spread."
            )
        ],
    }


@needs_node
def test_a_node_sweep_at_one_rank_per_node_is_one_line() -> None:
    """`data.write` runs on 1 rank per node at 1, 2, 4, and 8 nodes and on 4 ranks
    of 1 node, 3 repeats each, where each rank makes 100 ops in 1 s, or in 4 s at
    8 nodes: 100, 200, 400, and 200 IOPS, and 400 IOPS on 1 node. The 4 ranks put
    a second point at 1 node, so a line along nodes holds ranks per node. At 1
    rank per node the Sweep then draws one series and one scaling table with the
    efficiency of each step, and the answer reads that line and names the ranks
    per node it holds. With no x in the URL, the Sweep opens along the nodes,
    which the answer reads."""
    placements = [(1, 1, 1), (2, 2, 1), (4, 4, 1), (8, 8, 4), (4, 1, 1)]
    run = explore(
        *[
            write(3 * i + k, ranks, nodes, 4096, op_s=op_s, ops=100)
            for i, (ranks, nodes, op_s) in enumerate(placements)
            for k in range(3)
        ]
    )
    html = render_run([run])
    search = "?f.ranks_per_node=1"
    svg = drawn(html, "sweep-chart", search)["children"][0]
    tables = drawn(html, "scaling", search)["children"]
    rows = [k for k in tables[0]["children"] if k["tag"] == "tr"][1:]
    assert {
        "marks": [k["attrs"]["class"] for k in svg["children"] if k["tag"] == "circle"],
        "tables": len(tables),
        "rows": [[td["text"] for td in tr["children"][:4]] for tr in rows],
        "answers": run_view(run).benchmarks[0].answers,
    } == {
        "marks": ["mark s1"] * 4,
        "tables": 1,
        "rows": [
            ["1", "100 IOPS", "100 IOPS", "100%"],
            ["2", "200 IOPS", "100 IOPS", "100%"],
            ["4", "400 IOPS", "100 IOPS", "100%"],
            ["8", "200 IOPS", "25.0 IOPS", "25%"],
        ],
        "answers": [
            (
                "data.write: ranks per node 1 peaks at 400 IOPS at 4 nodes, then falls "
                "50% at 8 nodes, op latency p99 10.0 ms against p50 10.0 ms (1.00x) "
                "at ranks 1, nodes 1, ranks per node 1"
            )
        ],
    }


_WEAK_HELD = " (weak scaling: file_size 4 KiB each, fixed)"
_AT_ONE_RANK = (
    ", op latency p99 10.0 ms against p50 10.0 ms (1.00x) at ranks 1, ranks per node 1"
)


@pytest.mark.parametrize(
    ("points", "answer", "latency"),
    [
        (
            [(1, [100] * 3), (2, [100] * 3), (4, [30] * 3)],
            "peaks at 200 files/s at 2 ranks, then falls 40% at 4 ranks",
            _AT_ONE_RANK,
        ),
        (
            [(1, [100] * 3), (2, [100] * 3), (4, [10] * 3), (8, [24] * 3)],
            "peaks at 200 files/s at 2 ranks, then falls 80% at 4 ranks",
            _AT_ONE_RANK,
        ),
        (
            [(1, [100] * 3), (2, [100] * 3), (4, [10] * 3), (8, [30] * 3)],
            "falls 80% from 2 to 4 ranks, then peaks at 240 files/s at 8 ranks",
            _AT_ONE_RANK,
        ),
        (
            [(1, [100] * 3), (2, [100] * 3), (4, [45, 50, 55]), (8, [20] * 3)],
            "peaks at 200 files/s at 2 ranks, then falls 20% from 4 to 8 ranks",
            _AT_ONE_RANK,
        ),
        (
            [(2, [100] * 3), (4, [40, 45, 50]), (8, [18, 20, 22])],
            (
                "peaks at 200 files/s at 2 ranks, then falls 20% by 8 ranks in steps "
                "within the spread"
            ),
            (
                ", op latency p99 10.0 ms against p50 10.0 ms (1.00x) at ranks 2, "
                "ranks per node 2"
            ),
        ),
        (
            [(1, [100] * 3), (2, [75, 100, 125]), (4, [45] * 3)],
            (
                "rises from 100 files/s at 1 to 180 files/s at 4 ranks, peaking at "
                "200 files/s at 2 ranks"
            ),
            _AT_ONE_RANK,
        ),
        (
            [(1, [100] * 3), (2, [100] * 3), (4, [50] * 3), (8, [26] * 3)],
            "rises from 100 files/s at 1 to 208 files/s at 8 ranks",
            _AT_ONE_RANK,
        ),
        (
            [(1, [100, 100, 105]), (2, [52, 100, 102])],
            "rises from 100 files/s at 1 to 200 files/s at 2 ranks within the spread",
            _AT_ONE_RANK,
        ),
        (
            [(1, [100] * 3), (2, [45, 50, 60])],
            "stays near 100 files/s at every scale from 1 to 2 ranks",
            _AT_ONE_RANK,
        ),
        (
            [(1, [90, 100, 110]), (2, [50, 52, 55])],
            "stays near 100 files/s at every scale from 1 to 2 ranks",
            (
                ", op latency p99 19.2 ms against p50 19.2 ms (1.00x) at ranks 2, "
                "ranks per node 2"
            ),
        ),
        (
            [(1, [100] * 3), (2, [100] * 3), (4, [60] * 3)],
            "keeps scaling to 4 ranks, reaching 240 files/s",
            _AT_ONE_RANK,
        ),
        (
            [(1, [100] * 3), (2, [100] * 3), (4, [150])],
            (
                "keeps scaling to 2 ranks, reaching 200 files/s, then the point at 4 ranks "
                "is hollow, so the call stops there"
            ),
            _AT_ONE_RANK,
        ),
        (
            [(1, [100]), (2, [100]), (4, [30])],
            (
                "goes from 100 files/s at 1 to 120 files/s at 4 ranks, with no scaling "
                "call because 3 of 3 points are hollow"
            ),
            "",
        ),
        (
            [(1, [100] * 3), (2, [100])],
            (
                "goes from 100 files/s at 1 to 200 files/s at 2 ranks, with no scaling "
                "call because 1 of 2 points is hollow"
            ),
            _AT_ONE_RANK,
        ),
        (
            [(1, [1000] * 3), (2, [499] * 3)],
            "peaks at 1,000 files/s at 1 rank, then falls <1% at 2 ranks",
            (
                ", op latency p99 1.00 ms against p50 1.00 ms (1.00x) at ranks 1, "
                "ranks per node 1"
            ),
        ),
    ],
    ids=[
        "knee_at_peak",
        "dip_then_recover",
        "dip_then_new_peak",
        "knee_after_peak",
        "fall_in_steps",
        "within_spread",
        "plateau",
        "outlier_repeat",
        "flat",
        "flat_quotes_lower_median",
        "rising",
        "hollow_left_out",
        "single_runs",
        "one_solid",
        "fall_under_1_percent",
    ],
)
def test_answer_reads_the_scale_line(
    points: list[tuple[int, list[int]]], answer: str, latency: str
) -> None:
    """Each point is `(ranks, ops per rank of each repeat)` at 1 s per op, so a
    rank count's rate is its ops times its ranks, in files/s. A rank's ops split
    its 1 s evenly, so every p99 equals its p50, and the answer line ends with the
    latency clause of the first solid point whose 3 repeats each hold a p99, which
    needs 100 ops."""
    runs = [(ranks, o) for ranks, ops in points for o in ops]
    records = [scaled(i, r, 1, ops=o) for i, (r, o) in enumerate(runs)]
    (bench,) = run_view(explore(*records)).benchmarks
    assert bench.parts[0].answers == [(None, answer + _WEAK_HELD)]
    assert bench.answers == [f"data.write: {answer}{_WEAK_HELD}{latency}"]


def test_answer_states_the_held_work_its_lines_share_once() -> None:
    """The two lines of one part, one per block size, hold the same weak scaling
    work, so the answer states it once, after the last line's clause. Each
    point's rate is its ranks times 100 files/s."""
    runs = [(b, r) for b in (4096, 8192) for r in (1, 2, 4) for _ in range(3)]
    records = [
        write(i, ranks, 1, block, ops=100).model_copy(update={"workload": WEAK})
        for i, (block, ranks) in enumerate(runs)
    ]
    (bench,) = run_view(explore(*records)).benchmarks
    assert bench.parts[0].answers == [
        (
            None,
            "block_size 4 KiB keeps scaling to 4 ranks, reaching 400 files/s; "
            "block_size 8 KiB keeps scaling to 4 ranks, reaching 400 files/s"
            + _WEAK_HELD,
        )
    ]


def rated(
    scenario: str,
    points: list[tuple[int, list[int]]],
    per_s: Literal["ops", "bytes"] = "ops",
) -> list[RunRecord]:
    """Return one record of `scenario` per repeat of `points`, each `(ranks, rate
    of each repeat)`, whose ranks split the repeat's rate in `per_s`, ops or
    bytes, over a 1 s phase as evenly as whole numbers allow, a rank moving its
    bytes in 4 ops."""
    records: list[RunRecord] = []
    for ranks, rates in points:
        for rate in rates:
            q, r = divmod(rate, ranks)
            shares = [
                (0, 10**9, n, 4) if per_s == "bytes" else (0, 10**9, 0, n)
                for n in [q + 1] * r + [q] * (ranks - r)
            ]
            start = T0 + timedelta(hours=len(records))
            phase = make_phase(shares, name=_PHASE[scenario], started_at=start)
            records.append(
                make_record(
                    phase,
                    scenario=scenario,
                    run_id=f"r{len(records)}",
                    started_at=start,
                )
            )
    return records


_MB, _GB = 10**6, 10**9


@pytest.mark.parametrize(
    ("records", "answer"),
    [
        pytest.param(
            rated(
                "metadata.create", [(1, [8000, 8903, 9500]), (2, [3500, 4027, 8500])]
            ),
            "metadata.create: falls from 8,903 MD ops/s at 1 to 4,027 MD ops/s at 2 "
            "ranks within the spread, op latency p99 497 µs against p50 497 µs (1.00x) "
            "at ranks 2, ranks per node 2",
            id="falls",
        ),
        pytest.param(
            rated(
                "data.write",
                [
                    (1, [510_000, 30_820_000, 50 * _MB]),
                    (2, [40 * _MB, 115_650_000, 120 * _MB]),
                ],
                "bytes",
            ),
            "data.write: rises from 30.82 MB/s at 1 to 115.65 MB/s at 2 ranks within "
            "the spread, op latency max 250 ms against p50 250 ms (1.00x) at ranks 1, ranks per node 1",
            id="rises",
        ),
        pytest.param(
            rated(
                "data.write",
                [(1, [90, 100, 110]), (2, [100, 120, 130]), (4, [95, 100, 105])],
            ),
            "data.write: goes from 100 IOPS at 1 to 100 IOPS at 4 ranks within "
            "the spread, peaking at 120 IOPS at 2 ranks, op latency p99 16.7 ms "
            "against p50 16.7 ms (1.00x) at ranks 2, ranks per node 2",
            id="goes",
        ),
        pytest.param(
            rated(
                "data.write",
                [
                    (1, [98, 100, 102]),
                    (2, [188, 190, 192]),
                    (4, [255, 260, 265]),
                    (8, [250, 255, 262]),
                ],
            ),
            "data.write: rises from 100 IOPS at 1 to 255 IOPS at 8 ranks, "
            "peaking at 260 IOPS at 4 ranks, op latency p99 32.3 ms against p50 "
            "31.2 ms (1.03x) at ranks 8, ranks per node 8",
            id="rises_beyond_the_spread",
        ),
        pytest.param(
            rated(
                "data.write",
                [(1, [99, 100, 101]), (2, [50, 200, 300]), (4, [60, 90, 95])],
            ),
            "data.write: falls from 100 IOPS at 1 to 90.0 IOPS at 4 ranks, "
            "peaking at 200 IOPS at 2 ranks, op latency max 45.5 ms against p50 "
            "43.5 ms (1.05x) at ranks 4, ranks per node 4",
            id="falls_beyond_the_spread",
        ),
        pytest.param(
            rated("data.write", [(1, [90, 100, 110]), (2, [50, 70, 90])]),
            "data.write: falls from 100 IOPS at 1 to 70.0 IOPS at 2 ranks within "
            "the spread, op latency max 10.0 ms against p50 10.0 ms (1.00x) at ranks "
            "1, ranks per node 1",
            id="falls_to_a_touching_spread",
        ),
        pytest.param(
            rated("data.write", [(1, [90, 100, 110]), (2, [110, 130, 150])]),
            "data.write: rises from 100 IOPS at 1 to 130 IOPS at 2 ranks within "
            "the spread, op latency p99 15.4 ms against p50 15.4 ms (1.00x) at ranks "
            "2, ranks per node 2",
            id="rises_to_a_touching_spread",
        ),
        pytest.param(
            rated(
                "checkpoint.dcp_load",
                [
                    (64, [4_300_000_000, 5_700_000_000, 6_100_000_000]),
                    (128, [3_600_000_000, 4_400_000_000, 4_900_000_000]),
                    (256, [3 * _GB, 3_300_000_000, 3_700_000_000]),
                ],
                "bytes",
            ),
            "checkpoint.dcp_load: peaks at 5.70 GB/s at 64 ranks, then falls 42% by "
            "256 ranks in steps within the spread, op latency p99 250 ms against p50 "
            "250 ms (1.00x) at ranks 128, ranks per node 128",
            id="falls_in_steps",
        ),
        pytest.param(
            rated(
                "data.write",
                [
                    (1, [95, 100, 105]),
                    (2, [70, 80, 96]),
                    (4, [50, 60, 75]),
                    (8, [92, 100, 108]),
                ],
            ),
            "data.write: peaks at 100 IOPS at 1 rank, then falls 40% by 4 ranks in "
            "steps within the spread, then rises to 100 IOPS at 8 ranks, op latency "
            "max 83.3 ms against p50 76.9 ms (1.08x) at ranks 8, ranks per node 8",
            id="dip_in_steps_then_recover",
        ),
        pytest.param(
            rated(
                "data.write",
                [
                    (1, [95, 100, 105]),
                    (2, [70, 80, 96]),
                    (4, [50, 60, 75]),
                    (8, [65, 70, 80]),
                    (16, [55, 60, 72]),
                ],
            ),
            "data.write: peaks at 100 IOPS at 1 rank, then falls 40% by 4 ranks in "
            "steps within the spread, op latency max 333 ms against p50 250 ms "
            "(1.33x) at ranks 16, ranks per node 16",
            id="ends_at_the_low",
        ),
        pytest.param(
            rated(
                "data.write",
                [(1, [90, 100, 110]), (2, [10, 50, 95]), (4, [52, 55, 60])],
            ),
            "data.write: peaks at 100 IOPS at 1 rank, then falls 45% by 4 ranks in "
            "steps within the spread, op latency max 76.9 ms against p50 71.4 ms "
            "(1.08x) at ranks 4, ranks per node 4",
            id="steps_past_a_wide_low",
        ),
        pytest.param(
            rated(
                "data.write",
                [
                    (1, [90, 100, 110]),
                    (2, [10, 50, 95]),
                    (4, [52, 55, 60]),
                    (8, [85, 100, 115]),
                ],
            ),
            "data.write: peaks at 100 IOPS at 1 rank, then falls 45% by 4 ranks in "
            "steps within the spread, then rises to 100 IOPS at 8 ranks, op latency "
            "max 83.3 ms against p50 76.9 ms (1.08x) at ranks 8, ranks per node 8",
            id="steps_past_a_wide_low_then_recover",
        ),
        pytest.param(
            rated(
                "data.write",
                [
                    (1, [90, 100, 110]),
                    (2, [40, 70, 95]),
                    (4, [45, 50, 80]),
                    (8, [35, 60, 85]),
                ],
            ),
            "data.write: peaks at 100 IOPS at 1 rank, then falls 50% by 4 ranks in "
            "steps within the spread, then rises to 60.0 IOPS at 8 ranks, op latency "
            "max 143 ms against p50 125 ms (1.14x) at ranks 8, ranks per node 8",
            id="lowest_median_not_lowest_min",
        ),
    ],
)
def test_answer_names_the_direction_and_the_lowest_point_after_the_peak(
    records: list[RunRecord], answer: str
) -> None:
    """With no knee, a line falls in steps to the lowest median of the points after
    the peak whose max lies below the peak's min. A lower median whose spread
    reaches the peak's min does not stop it. The clause rises to the last point
    only when the last median is higher. A line that neither keeps scaling nor
    falls in steps rises, falls, or goes from its first median to its last, as the
    last is above, below, or equal to the first. It adds "within the spread" only
    when their min to max overlap, as two ranges that touch do. Every caption says
    no step falls beyond the spread. The steps fall to the lowest median even when
    another point after the peak has a lower min. A line ends with the latency
    clause of the solid point whose p99 is the largest multiple of its p50, among
    those whose 3 repeats each hold a p99, the first in cell order on a tie, where
    128 ranks sorts before 64."""
    (bench,) = run_view(explore(*records)).benchmarks
    (line,) = bench.parts[0].sweeps[0].lines
    assert (bench.answers, line.knee) == (
        [answer],
        "No supported decrease: no step falls beyond the spread",
    )


@pytest.mark.parametrize(
    ("records", "answer"),
    [
        (
            [scaled(i, 1, 1) for i in range(3)],
            (
                "data.write: 100 files/s at 1 rank on 1 node, 3 repeats, op latency "
                "p99 10.0 ms against p50 10.0 ms (1.00x)"
            ),
        ),
        (
            [scaled(i, 2, 1, busy=True) for i in range(3)],
            (
                "data.write: 200 files/s at 2 ranks on 1 node, 3 repeats, op latency "
                "p99 10.0 ms against p50 10.0 ms (1.00x)"
            ),
        ),
        (
            [write(i, 2, 1, 4096, op_s=1) for i in range(3)]
            + [write(3 + i, 2, 1, 8192, op_s=2) for i in range(3)],
            (
                "data.write: fastest 2.00 MB/s at block_size 4 KiB, slowest 1.00 MB/s at "
                "block_size 8 KiB, op latency max 250 ms against p50 250 ms (1.00x) at block_size 4 KiB"
            ),
        ),
        (
            [write(i, 2, 1, 4096, op_s=1) for i in range(3)]
            + [write(3, 2, 1, 8192, op_s=2)],
            (
                "data.write: 2.00 MB/s at block_size 4 KiB, the one solid point of 2, "
                "op latency max 250 ms against p50 250 ms (1.00x) at block_size 4 KiB"
            ),
        ),
        (
            [write(0, 2, 1, 4096, op_s=1), write(1, 2, 1, 8192, op_s=2)],
            (
                "data.write: every point hollow, and none of 2 has 3 or more repeats "
                "and no failed record"
            ),
        ),
        (
            [degraded(write(i, 2, 1, 4096, op_s=2)) for i in range(3)]
            + [degraded(write(3 + i, 2, 1, 8192, op_s=4)) for i in range(3)]
            + [degraded(write(6 + i, 2, 1, 16384)) for i in range(3)]
            + [
                write(9, 2, 1, 16384).model_copy(
                    update={"status": "failed", "error": DISK_FULL}
                ),
                write(10, 2, 1, 32768),
            ],
            [
                (
                    "data.write: fastest 1.00 MB/s at block_size 4 KiB, slowest 500.00 "
                    "kB/s at block_size 8 KiB, every point hollow, of the 2 of 4 points "
                    "with 3 or more repeats and no failed record"
                ),
                (
                    "data.write: 1 of 4 repeats failed (io_error) at 2r·1n with "
                    "block_size=16384: disk full"
                ),
            ],
        ),
        (
            [degraded(write(i, 2, 1, 4096, op_s=2)) for i in range(3)]
            + [write(3, 2, 1, 8192)],
            (
                "data.write: 1.00 MB/s at block_size 4 KiB, every point hollow, the one "
                "of 2 points with 3 or more repeats and no failed record"
            ),
        ),
        (
            [
                write(i, ranks, 1, block)
                for i, (ranks, block) in enumerate(
                    [(1, 4096), (2, 4096), (1, 8192), (2, 8192)]
                )
            ],
            (
                "data.write: block_size 4 KiB goes from 1.00 MB/s at 1 to 2.00 MB/s at 2 "
                "ranks, with no scaling call because 2 of 2 points are hollow; block_size "
                "8 KiB goes from 1.00 MB/s at 1 to 2.00 MB/s at 2 ranks, with no scaling "
                "call because 2 of 2 points are hollow"
            ),
        ),
        (
            [
                write(i, ranks, 1, block)
                for i, (ranks, block) in enumerate(
                    [(1, 4096), (2, 4096), (1, 8192), (2, 8192)]
                )
            ]
            + [
                write(4, 4, 1, 4096).model_copy(
                    update={
                        "params": {"file_size": [4096], "block_size": 4096, "seed": 7}
                    }
                )
            ],
            (
                "data.write: block_size 4 KiB goes from 1.00 MB/s at 1 to 2.00 MB/s at 2 "
                "ranks, with no scaling call because 2 of 2 points are hollow; block_size "
                "8 KiB goes from 1.00 MB/s at 1 to 2.00 MB/s at 2 ranks, with no scaling "
                "call because 2 of 2 points are hollow"
            ),
        ),
        (
            [write(i, 1 + i // 3, 1 + i // 3, 4096) for i in range(6)],
            (
                "data.write: keeps scaling to 2 ranks, reaching 2.00 MB/s, op latency max 250 ms against p50 250 ms (1.00x) at "
                "ranks 1, nodes 1"
            ),
        ),
        (
            [
                write(i, ranks, nodes, block, op_s=op_s)
                for i, (block, (ranks, nodes, op_s)) in enumerate(
                    [(b, p) for b in (4096, 8192) for p in [(2, 2, 1), (4, 1, 4)]] * 3
                )
            ],
            (
                "data.write: block_size 4 KiB goes from 2.00 MB/s at 2 to 1.00 MB/s at "
                "4 ranks; block_size 8 KiB goes from 2.00 MB/s at 2 to 1.00 MB/s at 4 "
                "ranks, each with no scaling call because a step changes both the node "
                "count and the ranks per node, op latency max 250 ms against p50 250 ms "
                "(1.00x) at block_size 4 KiB, ranks 2, nodes 2, ranks per node 1"
            ),
        ),
        (
            [write(i, 2, 1 + i // 3, 4096, op_s=1 + i // 3) for i in range(6)],
            (
                "data.write: peaks at 2.00 MB/s at 1 node, then falls 50% at 2 nodes, "
                "op latency max 250 ms against p50 250 ms (1.00x) at nodes 1, ranks per node 2"
            ),
        ),
        (
            [
                make_record(
                    make_phase([(0, 10**9, 10**6, 4)], name="write-4096"),
                    make_phase([(0, 2 * 10**9, 10**6, 4)], name="read-4096"),
                    params={"file_size": [4096]},
                )
            ],
            (
                "data.write: write 1.00 MB/s at 1 rank on 1 node, 1 repeat, hollow: "
                "under 3 repeats; read 500.00 kB/s at 1 rank on 1 node, 1 repeat, hollow: "
                "under 3 repeats"
            ),
        ),
    ],
    ids=[
        "one_point",
        "busy_client_solid",
        "by_param",
        "one_solid",
        "all_hollow",
        "all_hollow_ranks_full_clean_points",
        "all_hollow_one_full_clean_point",
        "lines",
        "lone_point_left_out",
        "ranks_before_nodes",
        "no_call_said_once",
        "nodes",
        "parts",
    ],
)
def test_answer_names_points_lines_and_parts(
    records: list[RunRecord], answer: str | list[str]
) -> None:
    """A part with no scale line compares its points, and when every point
    is hollow it ranks only those with 3 or more repeats and no failed
    record, here leaving out a failed record's point and a 1-repeat point,
    each faster, and says how many it ranked or that none has them. A point
    on a busy client stays solid and gives its tail, a scale line is named by
    the coordinates that tell it from the other lines, a ranks sweep answers
    before a nodes sweep, two lines that make no call for one reason give it
    once, and each part of a benchmark of several gets its own clause."""
    (bench,) = run_view(explore(*records)).benchmarks
    assert bench.answers == (answer if isinstance(answer, list) else [answer])


_CREATE_VERSION_ANSWER = (
    "metadata.create: scenario version 5 keeps scaling to 8 ranks, reaching 8,000 "
    "creates/s, op latency p99 1.00 ms against p50 1.00 ms (1.00x) at ranks 2, "
    "nodes 2, scenario version 4"
)
_FIO_VERSION_ANSWER = (
    "fio.job: job full, scenario version 8 keeps scaling to 4 ranks, reaching "
    "8,000 IOPS, op latency p99 500 µs against p50 500 µs (1.00x) at ranks 8, "
    "nodes 8, job /jobs/x-rand-a.fio, scenario version 9"
)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (
            "mixed",
            {
                "metadata.create": [_CREATE_VERSION_ANSWER],
                "fio.job": [_FIO_VERSION_ANSWER],
            },
        ),
        (
            "jobs",
            {
                "fio.job": [
                    (
                        "fio.job: job full keeps scaling to 4 ranks, reaching "
                        "8,000 IOPS, op latency p99 500 µs against p50 500 µs "
                        "(1.00x) at ranks 8, nodes 8, job /jobs/x-rand-a.fio"
                    )
                ]
            },
        ),
    ],
    ids=["mixed", "jobs"],
)
def test_scale_answers_name_workload_identity(
    kind: Literal["mixed", "jobs"], expected: dict[str, list[str]]
) -> None:
    """A scale line names each identity coordinate that differs among all lines
    of its sweep, including one-point lines left out of the answer.
    """
    run = run_view(explore(*identity_records(kind, packaged_job="full")))
    assert {b.name: b.answers for b in run.benchmarks} == expected


def test_text_scale_answers_name_workload_identity() -> None:
    """The text report prints the run page's answer lines."""
    records = identity_records("mixed", packaged_job="full")
    text = render_answers(
        build_summary(records), {f"{r.run_id}.json": r for r in records}
    )
    assert [
        line
        for line in text.splitlines()
        if line.startswith(("  metadata.create:", "  fio.job:"))
    ] == [f"  {_CREATE_VERSION_ANSWER}", f"  {_FIO_VERSION_ANSWER}"]


def tied_write(hour: int, block: int, wall_ms: int) -> RunRecord:
    """Return a degraded 1-rank `data.write` record at `block` that writes
    13,107,200 bytes in 200 ops over `wall_ms` ms, as one fio repeat of a 64 KiB
    read section moved its bytes in a whole number of ms."""
    start = T0 + timedelta(hours=hour)
    return degraded(
        make_record(
            make_phase(
                [(0, wall_ms * 10**6, 13_107_200, 200)],
                name="write-4096",
                started_at=start,
            ),
            params={"file_size": [4096], "block_size": block},
            run_id=f"w{hour}",
            started_at=start,
        )
    )


# The ms walls of two jobs' five repeats. Each lower median is 62 ms, so both read
# 13,107,200 B / 62 ms = 211,406,452 B/s.
_FIRST_MS = (64, 64, 62, 61, 60)
_SECOND_MS = (62, 62, 62, 60, 59)


@pytest.mark.parametrize(
    ("walls", "answer"),
    [
        (
            {4096: _FIRST_MS, 8192: _SECOND_MS},
            (
                "data.write: 2 points tie at 211.41 MB/s, at block_size 4 KiB and at "
                "block_size 8 KiB, every point hollow"
            ),
        ),
        (
            {4096: _FIRST_MS, 8192: _SECOND_MS, 16384: (100, 100, 100)},
            (
                "data.write: fastest 211.41 MB/s at block_size 4 KiB and at block_size "
                "8 KiB, slowest 131.07 MB/s at block_size 16 KiB, every point hollow"
            ),
        ),
    ],
    ids=["all_tie", "fastest_tie"],
)
def test_answer_names_every_point_of_a_tied_median(
    walls: dict[int, tuple[int, ...]], answer: str
) -> None:
    """Two points whose lower medians are equal, 211,406,452 B/s each, are both
    named: as a tie when no other point is counted, and both as the fastest when a
    slower point is. Neither point reads as both the fastest and the slowest."""
    records = [
        tied_write(10 * i + j, block, ms)
        for i, (block, ms_list) in enumerate(walls.items())
        for j, ms in enumerate(ms_list)
    ]
    (bench,) = run_view(explore(*records)).benchmarks
    assert bench.answers == [answer]


@pytest.mark.parametrize(
    ("points", "answer"),
    [
        pytest.param(
            [(1, [30_662, 28_241, 6_370]), (2, [9_072, 35_777, 11_024])],
            "falls from 28,241 IOPS at 1 to 11,024 IOPS at 2 ranks within the spread",
            id="medians_2.6x_apart",
        ),
        pytest.param(
            [(1, [80, 100, 130]), (2, [90, 125, 140])],
            "stays near 100 IOPS at every scale from 1 to 2 ranks",
            id="medians_1.25x_apart",
        ),
        pytest.param(
            [(1, [80, 100, 130]), (2, [90, 126, 140])],
            "rises from 100 IOPS at 1 to 126 IOPS at 2 ranks within the spread",
            id="medians_1.26x_apart",
        ),
    ],
)
def test_flat_call_bounds_how_far_the_medians_differ(
    points: list[tuple[int, list[int]]], answer: str
) -> None:
    """Each median lies within every point's min to max, yet a line stays near one
    rate only while its highest median is at most 1.25 times its lowest."""
    (bench,) = run_view(explore(*rated("data.write", points))).benchmarks
    assert bench.parts[0].answers == [(None, answer)]


def worked(
    hour: int, ops: list[int], stonewall_s: int | None = None, *, nodes: int = 1
) -> RunRecord:
    """Return a `write` record whose rank i does `ops[i]` ops over 1 s, moving 1 MB
    when it does any, on node `i * nodes // len(ops)` of `nodes`, under a stonewall
    of `stonewall_s` when given, so every rank runs out of work under 2 s and none
    under 1 s."""
    start = T0 + timedelta(hours=hour)
    phase = make_phase(
        [
            (i * nodes // len(ops), 10**9, 10**6 if n else 0, n)
            for i, n in enumerate(ops)
        ],
        name="write-4096",
        started_at=start,
        stonewall_ns=None if stonewall_s is None else stonewall_s * _S,
    )
    record = make_record(
        phase,
        params={"file_size": [4096], "block_size": 4096},
        run_id=f"w{hour}",
        started_at=start,
    )
    return record.model_copy(update={"workload": WEAK})


_WORKED_THREE = (
    "keeps scaling to 4 ranks, reaching 300 files/s, with ops on 1 of 2 and 3 of 4 "
    "ranks"
)


@pytest.mark.parametrize(
    ("four", "rows", "answer"),
    [
        (
            [[0, 100, 100, 100]] * 3,
            [("4 (3 with ops)", "300 files/s", "100%")],
            _WORKED_THREE,
        ),
        (
            [[0, 0, 100, 100], [0, 100, 100, 100], [0, 0, 100, 100]],
            [("4 (3 with ops)", "200 files/s", "67%")],
            (
                "keeps scaling to 4 ranks, reaching 200 files/s, with ops on 1 of 2 "
                "and 3 of 4 ranks"
            ),
        ),
        (
            [[0, 0, 0, 100]] * 3,
            [("4 (1 with ops)", "100 files/s", "100%")],
            (
                "goes from 100 files/s at 2 to 100 files/s at 4 ranks, with no scaling "
                "call because 1 rank did ops at each point"
            ),
        ),
        (
            [[0, 100, 100, 100]] * 3 + [[0] * 8] * 3,
            [
                ("4 (3 with ops)", "300 files/s", "100%"),
                ("8 (0 with ops)", "0.0 files/s", "-"),
            ],
            (
                "peaks at 300 files/s at 4 ranks, then falls 100% at 8 ranks, with ops "
                "on 1 of 2, 3 of 4, and 0 of 8 ranks"
            ),
        ),
        (
            [[0, 0, 0, 100]] * 3 + [[100] * 8],
            [
                ("4 (1 with ops)", "100 files/s", "100%"),
                ("8", "800 files/s", "100%"),
            ],
            (
                "goes from 100 files/s at 2 to 100 files/s at 4 ranks, with no scaling "
                "call because 1 rank did ops at each point, then the point at 8 ranks "
                "is hollow, so the call stops there"
            ),
        ),
    ],
    ids=["more_worked", "most_in_one_repeat", "same_worked", "none_worked", "hollow"],
)
def test_efficiency_counts_ranks_that_did_ops(
    four: list[list[int]], rows: list[tuple[str, str, str]], answer: str
) -> None:
    """Three repeats in which 1 of 2 ranks does 100 ops over 1 s come first, then
    `four`, the ops of each rank in each later repeat. Efficiency divides the
    rate's gain by the gain in ranks that did ops, the most in one repeat, so 1
    working rank of 2 at 100 files/s and 3 of 4 at 300 files/s both read 100%.
    The call counts working ranks at solid points only, so a hollow point of one
    repeat in which every rank did ops leaves the same-count answer alone."""
    repeats = [[0, 100]] * 3 + four
    records = [worked(i, ops) for i, ops in enumerate(repeats)]
    (bench,) = run_view(explore(*records)).benchmarks
    (part,) = bench.parts
    (line,) = part.sweeps[0].lines
    assert [(r.x, r.rate, r.efficiency) for r in line.rows] == [
        ("2 (1 with ops)", "100 files/s", "100%"),
        *rows,
    ]
    assert part.answers == [(None, answer + _WEAK_HELD)]


def test_scaling_gain_needs_a_rate_before_the_step() -> None:
    """A step from a point where no rank did an op has no rate per rank to compare
    with, so its gain reads `-`, while the next step reads 100%."""
    repeats = [[0, 0]] * 3 + [[100] * 4] * 3 + [[100] * 8] * 3
    records = [worked(i, ops) for i, ops in enumerate(repeats)]
    (line,) = run_view(explore(*records)).benchmarks[0].parts[0].sweeps[0].lines
    assert [(r.x, r.rate, r.solid, r.gain) for r in line.rows] == [
        ("2 (0 with ops)", "0.00 B/s", True, "-"),
        ("4", "4.00 MB/s", True, "-"),
        ("8", "8.00 MB/s", True, "100%"),
    ]


def test_scaling_gain_along_nodes_needs_a_rate_before_the_step() -> None:
    """Along nodes, where the gain divides by nodes, a step from a point whose one
    rank did no op still reads `-`, since its rate is 0, while the next step reads
    100%."""
    repeats = [[0]] * 3 + [[100] * 2] * 3 + [[100] * 4] * 3
    records = [worked(i, ops, nodes=len(ops)) for i, ops in enumerate(repeats)]
    part = run_view(explore(*records)).benchmarks[0].parts[0]
    (line,) = next(s for s in part.sweeps if s.x == "nodes").lines
    assert [(r.x, r.rate, r.solid, r.gain) for r in line.rows] == [
        ("1", "0.00 B/s", True, "-"),
        ("2", "2.00 MB/s", True, "-"),
        ("4", "4.00 MB/s", True, "100%"),
    ]


@pytest.mark.parametrize(
    ("repeats", "rows"),
    [
        (
            [[100, 0]] * 3 + [[100, 100, 100, 0]] * 3,
            [
                ("2 (1 with ops)", "100 files/s", "100%", "-"),
                ("4 (3 with ops)", "300 files/s", "100%", "100%"),
            ],
        ),
        (
            [[100, 0, 0, 0]] * 3 + [[100] + [0] * 7] * 3,
            [
                ("4 (1 with ops)", "100 files/s", "100%", "-"),
                ("8 (1 with ops)", "100 files/s", "100%", "-"),
            ],
        ),
        (
            [[100, 100, 100, 0]] * 3 + [[100, 100] + [0] * 6] * 3,
            [
                ("4 (3 with ops)", "300 files/s", "100%", "-"),
                ("8 (2 with ops)", "200 files/s", "100%", "-"),
            ],
        ),
    ],
    ids=["more_with_ops", "same_with_ops", "fewer_with_ops"],
)
def test_scaling_gain_counts_ranks_that_did_ops(
    repeats: list[list[int]], rows: list[tuple[str, str, str, str]]
) -> None:
    """On a ranks line, the gain counts ranks that did ops, as efficiency does.
    1 of 2 ranks at 100 files/s and then 3 of 4 at 300 files/s read 100%, since
    each added rank that did ops added what the first one did. A step whose
    count of ranks that did ops stays at 1 or falls from 3 to 2 adds no such
    rank, so its gain reads `-`."""
    records = [worked(i, ops) for i, ops in enumerate(repeats)]
    (line,) = run_view(explore(*records)).benchmarks[0].parts[0].sweeps[0].lines
    assert [(r.x, r.rate, r.efficiency, r.gain) for r in line.rows] == rows


def test_scaling_gain_along_nodes_counts_every_node() -> None:
    """Along nodes the gain divides by nodes, as efficiency does, even where some
    ranks did no op. 1 of 2 ranks on 1 node and then 3 of 4 on 2 nodes read 200%
    along nodes, beside 150% efficiency, and 100% along ranks, where both count
    the ranks that did ops."""
    repeats = [([100, 0], 1)] * 3 + [([100, 100, 100, 0], 2)] * 3
    records = [worked(i, ops, nodes=n) for i, (ops, n) in enumerate(repeats)]
    part = run_view(explore(*records)).benchmarks[0].parts[0]
    found = {}
    for sweep in part.sweeps:
        (line,) = sweep.lines
        found[sweep.x] = [(r.x, r.rate, r.efficiency, r.gain) for r in line.rows]
    assert found == {
        "ranks": [
            ("2 (1 with ops)", "100 files/s", "100%", "-"),
            ("4 (3 with ops)", "300 files/s", "100%", "100%"),
        ],
        "nodes": [
            ("1", "100 files/s", "100%", "-"),
            ("2", "300 files/s", "150%", "200%"),
        ],
    }


def test_efficiency_counts_every_node_along_nodes() -> None:
    """Along nodes, efficiency divides by the gain in nodes even when every rank
    did ops, so 4 ranks at one rate on 1 and then 2 nodes read 50% at 2."""
    records = [write(i, 4, 1 + i // 3, 4096) for i in range(6)]
    (sweep,) = run_view(explore(*records)).benchmarks[0].parts[0].sweeps
    (line,) = sweep.lines
    assert (sweep.x, [(r.x, r.efficiency) for r in line.rows]) == (
        "nodes",
        [("1", "100%"), ("2", "50%")],
    )


def test_efficiency_rounds_a_half_percent_away_from_zero() -> None:
    """In 3 s, 1 rank writes 200 files and 2 ranks write 173 each, exactly 86.5%
    of linear in working ranks, and 4 ranks write 200 files each on 1 node and
    346 each on 2 nodes, exactly 86.5% of linear in nodes. The exact ratio of the
    float rates puts each 1e-14 under the half percent, and each reads `87%`."""
    ranks = [scaled(i, 1, 3, ops=200) for i in range(3)]
    ranks += [scaled(3 + i, 2, 3, ops=173) for i in range(3)]
    nodes = [write(i, 4, 1 + i // 3, 4096, 3, 346 if i > 2 else 200) for i in range(6)]
    found = []
    for records in (ranks, nodes):
        (sweep,) = run_view(explore(*records)).benchmarks[0].parts[0].sweeps
        (line,) = sweep.lines
        found.append((sweep.x, [(r.x, r.efficiency) for r in line.rows]))
    assert found == [
        ("ranks", [("1", "100%"), ("2", "87%")]),
        ("nodes", [("1", "100%"), ("2", "87%")]),
    ]


def test_neighbor_role_counts_every_rank() -> None:
    """A neighbor role's efficiency divides by all of its ranks, so 3 working
    ranks of 4 at 4 ops/s each and then 7 of 8 read 117%, not 100%."""
    records = []
    for ranks in (4, 8):
        rival = [(1, 10**9, 0, 0)] + [(1, 10**9, 4096, 4)] * (ranks - 1)
        record = make_record(
            make_phase([(0, 10**9, 4096, 4)] * 2, name="write-4096", role="victim"),
            make_phase(rival, first_rank=2, name="read-4096", role="neighbor"),
            params={"files_per_rank": 4},
            run_id=f"n{ranks}",
        )
        neighbor = NeighborSpec(ranks=ranks, scenario="data.read", params={})
        records.append(record.model_copy(update={"neighbor": neighbor}))
    part = run_view(explore(*records)).benchmarks[0].parts[0]
    (line,) = part.sweeps[0].lines
    assert [r.per_node for r in line.rows] == ["-", "-"]
    assert (part.id, [(r.x, r.efficiency) for r in line.rows]) == (
        "read-4096 neighbor",
        [("4", "100%"), ("8", "117%")],
    )


def test_mixed_line_names_no_working_ranks() -> None:
    """A line whose repeats mix time-limited and out-of-work windows makes no
    scaling call, so its clause names no working ranks, while its scaling table
    still counts them."""
    records = [worked(i, [0, 100], stonewall_s=1) for i in range(3)]
    records += [
        worked(3 + i, [0, 100, 100, 100], stonewall_s=s)
        for i, s in enumerate([2, 1, 1])
    ]
    (bench,) = run_view(explore(*records)).benchmarks
    (part,) = bench.parts
    (line,) = part.sweeps[0].lines
    assert [(r.x, r.efficiency) for r in line.rows] == [
        ("2 (1 with ops)", "100%"),
        ("4 (3 with ops)", "100%"),
    ]
    (answer,) = part.answers
    assert answer[1] == (
        "goes from 100 files/s at 2 to 300 files/s at 4 ranks, with no scaling call "
        "because some repeats ran to the time limit and others ran out of work"
    )


def on_nfs(record: RunRecord) -> RunRecord:
    """Return `record` measured on the NFS export of `NFS`."""
    return record.model_copy(update={"target": NFS})


def two_phases(run_id: str, op_s: int) -> RunRecord:
    """Return a one-rank `data.write` record that writes 1 MB in `op_s` seconds and
    reads it back in twice that."""
    return make_record(
        make_phase([(0, op_s * 10**9, 10**6, 4)], name="write-4096"),
        make_phase([(0, 2 * op_s * 10**9, 10**6, 4)], name="read-4096"),
        params={"file_size": [4096]},
        run_id=run_id,
    )


def victim_on_nfs(hour: int) -> RunRecord:
    """Return a neighbor job on the NFS export of `NFS`, in which a one-rank
    `data.write` victim with the params of `write` runs quiet and then contended
    beside a one-rank `data.read` neighbor, each rank moving 1 MB in 1 s."""
    start = T0 + timedelta(hours=hour)
    shares = [(0, 10**9, 10**6, 4)]
    victim = [
        make_phase(shares, name="write-4096", role="victim", pass_=p, started_at=start)
        for p in ("quiet_pre", "contended")
    ]
    rival = make_phase(
        shares, first_rank=1, name="read-4096", role="neighbor", started_at=start
    )
    record = make_record(
        *victim,
        rival,
        params={"file_size": [4096], "block_size": 4096},
        run_id=f"n{hour}",
        started_at=start,
    )
    neighbor = NeighborSpec(ranks=1, scenario="data.read", params={})
    return record.model_copy(update={"target": NFS, "neighbor": neighbor})


@pytest.mark.parametrize(
    ("records", "answers"),
    [
        (
            [write(i, 1 + i // 3, 1, 4096) for i in range(6)]
            + [on_nfs(write(6 + i, 1 + i // 3, 1, 4096, op_s=2)) for i in range(6)],
            [
                (
                    "data.write: target ext4:/mnt/fixture: keeps scaling to 2 ranks, "
                    "reaching 2.00 MB/s, op latency max 250 ms against p50 250 ms (1.00x) at ranks 1, ranks per node 1"
                ),
                (
                    "data.write: target nfs4:/mnt/nfs: keeps scaling to 2 ranks, "
                    "reaching 1.00 MB/s, op latency max 500 ms against p50 500 ms (1.00x) at ranks 1, ranks per node 1"
                ),
            ],
        ),
        (
            [write(i, 1 + i // 3, 1, 4096) for i in range(6)]
            + [
                on_nfs(write(6 + i, 2, 1 + i // 3, 4096, op_s=1 + i // 3))
                for i in range(6)
            ],
            [
                (
                    "data.write: target ext4:/mnt/fixture: keeps scaling to 2 ranks, "
                    "reaching 2.00 MB/s, op latency max 250 ms against p50 250 ms (1.00x) at ranks 1, ranks per node 1"
                ),
                (
                    "data.write: target nfs4:/mnt/nfs: peaks at 2.00 MB/s at 1 node, "
                    "then falls 50% at 2 nodes, op latency max 250 ms against p50 250 ms (1.00x) at nodes 1, ranks per node 2"
                ),
            ],
        ),
        (
            [two_phases("a", 1), on_nfs(two_phases("b", 2))],
            [
                (
                    "data.write: target ext4:/mnt/fixture: write 1.00 MB/s at 1 rank "
                    "on 1 node, 1 repeat, hollow: under 3 repeats; read 500.00 kB/s at "
                    "1 rank on 1 node, 1 repeat, hollow: under 3 repeats"
                ),
                (
                    "data.write: target nfs4:/mnt/nfs: write 500.00 kB/s at 1 rank on "
                    "1 node, 1 repeat, hollow: under 3 repeats; read 250.00 kB/s at 1 "
                    "rank on 1 node, 1 repeat, hollow: under 3 repeats"
                ),
            ],
        ),
        (
            [write(i, 4, 1, 4096) for i in range(3)]
            + [on_nfs(write(3 + i, 4, 1, 4096, op_s=2)) for i in range(3)]
            + [victim_on_nfs(6)],
            [
                (
                    "data.read: 1.00 MB/s at 1 rank on 1 node, 1 repeat, hollow: under "
                    "3 repeats"
                ),
                (
                    "data.write: target ext4:/mnt/fixture: write 4.00 MB/s at 4 ranks "
                    "on 1 node, 3 repeats, op latency max 250 ms against p50 250 ms (1.00x)"
                ),
                (
                    "data.write: target nfs4:/mnt/nfs: write victim quiet_pre 1.00 MB/s "
                    "at 1 rank on 1 node, 1 repeat, hollow: under 3 repeats; write "
                    "2.00 MB/s at 4 ranks on 1 node, 3 repeats, op latency max 500 ms against p50 500 ms (1.00x); write victim "
                    "contended 1.00 MB/s at 1 rank on 1 node, 1 repeat, hollow: under 3 "
                    "repeats"
                ),
            ],
        ),
    ],
    ids=["lines", "alone", "parts", "neighbor"],
)
def test_mixed_run_answers_each_target_alone(
    records: list[RunRecord], answers: list[str]
) -> None:
    """A run of records on two targets gives one answer line per target, each read
    from that target's cells alone, as for a run of only its records, so no line
    ranks one target against the other. In `alone`, the NFS points share 2 ranks,
    which splits each ranks line of the whole part into single points, while the
    disk's points alone form one line. In `parts`, each line holds every part's
    clause on its target. In `neighbor`, the victim's parts ran on the NFS export
    only, so their clauses join the NFS line. The parts follow run order, the
    lowest index of their phase in a record: the `quiet_pre` pass and the plain
    jobs' write are each their record's phase 0, so they come before the
    `contended` pass, and on that tie the victim's job of 2 ranks sorts before the
    plain jobs of 4, as in the summary. The lines still follow the target labels. The `data.read` neighbor ran
    on one target, so its benchmark keeps one line with no target."""
    view = run_view(explore(*records))
    assert [a for b in view.benchmarks for a in b.answers] == answers


def create_run(
    minute: int, ranks: int, slow_ms: int | None = None, **latency_ms: int | None
) -> RunRecord:
    """Return the `metadata.create` record of a run at `minute` whose `ranks` ranks
    each make 1,000 creates of 1 ms, so each latency percentile is 1 ms but those
    that `latency_ms` sets by name, such as `p99=40`, in ms or None for none. With
    `slow_ms`, rank 1's slowest op took that many ms on `d/f7`."""
    start = T0 + timedelta(minutes=minute)
    phase = make_phase([(0, 10**9, 0, 1000)] * ranks, name="create", started_at=start)
    ms = {f"{k}_ns": v if v is None else v * 10**6 for k, v in latency_ms.items()}
    update: dict[str, Any] = {"latency": phase.latency.model_copy(update=ms)}
    if slow_ms is not None:
        slow = SlowOpRecord(
            rank=1,
            op_index=7,
            latency_ns=slow_ms * 10**6,
            started_at=start,
            path="d/f7",
            errno=None,
        )
        update["slow_ops"] = [slow]
    return make_record(
        phase.model_copy(update=update),
        scenario="metadata.create",
        params={"files_per_rank": 1000},
        run_id=f"c{minute}",
        started_at=start,
    )


TAILED = [create_run(m, 1) for m in range(3)] + [
    create_run(3 + m, 2, slow_ms=300, p99=40, p999=150) for m in range(3)
]
"""A `metadata.create` line at 1 and 2 ranks of 3 repeats each, whose 2-rank repeats
each have p99 40 ms and p99.9 150 ms against p50 1 ms, and an op of 300 ms."""
CREATE_SYNCED = WorkloadInfo(
    op_unit="one file create", synchronized=True, param_scale={}
)
_SCALES = "keeps scaling to 2 ranks, reaching 2,000 MD ops/s"
# Records that name this build's op of metadata.create read in its own unit.
_SCALES_NAMED = "keeps scaling to 2 ranks, reaching 2,000 creates/s"


def _tailed_with_workload(workload: WorkloadInfo) -> list[RunRecord]:
    records = []
    for record in TAILED:
        (phase,) = record.phases
        if record.ranks.world_size == 2:
            latency = phase.latency.model_copy(update={"max_ns": 300_000_000})
            phase = phase.model_copy(update={"latency": latency})
        records.append(
            record.model_copy(update={"phases": [phase], "workload": workload})
        )
    return records


def _two_save_records() -> list[RunRecord]:
    scenario = "checkpoint.dcp_save"
    workload = load_scenario(scenario).workload
    target_bytes = 256 * 2**20
    params = {"events": 2, "device": "cpu", "target_bytes": target_bytes}
    records: list[RunRecord] = []
    for ranks, nodes in ((64, 16), (128, 32)):
        shares = []
        per_rank = []
        for rank in range(ranks):
            first_save_ns = 3_200_000_000 if rank == 0 else 3_000_000_000
            latencies = array("q", [first_save_ns, 1_000_000_000])
            duration_ns = sum(latencies)
            shares.append(
                RankPhase(
                    rank=rank,
                    name="save",
                    kind=SpanKind.MEASURED,
                    t0_ns=0,
                    t1_ns=duration_ns,
                    bytes=2 * target_bytes,
                    ops=2,
                    latencies_ns=latencies,
                    first_op_offset_ns=0,
                    first_op_ns=first_save_ns,
                    bytes_per_s=[target_bytes // 2] * 4,
                )
            )
            per_rank.append(
                PerRankRecord(
                    rank=rank,
                    duration_ns=duration_ns,
                    bytes=2 * target_bytes,
                    ops=2,
                    node=rank // (ranks // nodes),
                    start_lag_ns=None,
                )
            )
        for _ in range(3):
            start = T0 + timedelta(minutes=len(records))
            phase = PhaseRecord.from_result(
                reduce_phase(shares, 0), per_rank, started_at=start, start_spread_ns=0
            )
            record = make_record(
                phase, scenario=scenario, params=params, started_at=start
            )
            records.append(record.model_copy(update={"workload": workload}))
    return records


@pytest.mark.parametrize(
    ("records", "answers", "clauses"),
    [
        pytest.param(
            TAILED,
            [
                (
                    "metadata.create: keeps scaling to 2 ranks, reaching 2,000 MD ops/s, "
                    "op latency p99 40.0 ms against p50 1.00 ms (40.00x) at ranks 2, "
                    "ranks per node 2"
                )
            ],
            [(None, _SCALES)],
            id="largest_ratio",
        ),
        pytest.param(
            TAILED + [degraded(create_run(6 + m, 4, p99=100)) for m in range(3)],
            [
                (
                    "metadata.create: keeps scaling to 2 ranks, reaching 2,000 MD ops/s, "
                    "then the point at 4 ranks is hollow, so the call stops there, op "
                    "latency p99 40.0 ms against p50 1.00 ms (40.00x) at ranks 2, ranks "
                    "per node 2"
                )
            ],
            [
                (
                    None,
                    (
                        f"{_SCALES}, then the point at 4 ranks is hollow, so the call stops "
                        "there"
                    ),
                )
            ],
            id="degraded_point_left_out",
        ),
        pytest.param(
            [*TAILED[:4], create_run(4, 2, p99=None), TAILED[5]],
            [
                (
                    "metadata.create: keeps scaling to 2 ranks, reaching 2,000 MD ops/s, "
                    "op latency p99 1.00 ms against p50 1.00 ms (1.00x) at ranks 1, ranks "
                    "per node 1"
                )
            ],
            [(None, _SCALES)],
            id="p99_of_2_repeats_left_out",
        ),
        pytest.param(
            [*TAILED[:4], create_run(4, 2, p50=None, p99=40), TAILED[5]],
            [
                (
                    "metadata.create: keeps scaling to 2 ranks, reaching 2,000 MD ops/s, "
                    "op latency p99 1.00 ms against p50 1.00 ms (1.00x) at ranks 1, ranks "
                    "per node 1"
                )
            ],
            [(None, _SCALES)],
            id="p50_of_2_repeats_left_out",
        ),
        pytest.param(
            TAILED[:3] + [create_run(3 + m, 2, p50=0, p99=40) for m in range(3)],
            [
                (
                    "metadata.create: keeps scaling to 2 ranks, reaching 2,000 MD ops/s, "
                    "op latency p99 1.00 ms against p50 1.00 ms (1.00x) at ranks 1, ranks "
                    "per node 1"
                )
            ],
            [(None, _SCALES)],
            id="zero_p50_left_out",
        ),
        pytest.param(
            _tailed_with_workload(CREATE_SYNCED),
            [
                (
                    "metadata.create: keeps scaling to 2 ranks, reaching 2,000 creates/s, "
                    "per-rank completion time max 300 ms against p50 1.00 ms (300.00x) "
                    "at ranks 2, ranks per node 2"
                )
            ],
            [(None, _SCALES_NAMED)],
            id="synchronized",
        ),
        pytest.param(
            _tailed_with_workload(load_scenario("metadata.create").workload),
            [
                (
                    "metadata.create: keeps scaling to 2 ranks, reaching "
                    "2,000 creates/s (weak scaling: files_per_rank 1000, fixed), "
                    "op latency p99 40.0 ms against p50 1.00 ms (40.00x) at ranks 2, "
                    "ranks per node 2"
                )
            ],
            [
                (
                    None,
                    (
                        "keeps scaling to 2 ranks, reaching 2,000 creates/s "
                        "(weak scaling: files_per_rank 1000, fixed)"
                    ),
                )
            ],
            id="unsynchronized",
        ),
        pytest.param(
            _two_save_records(),
            [
                (
                    "checkpoint.dcp_save: keeps scaling to 128 ranks, reaching "
                    "16.36 GB/s (weak scaling: events 2 per rank, target_bytes 256 MiB "
                    "per rank, fixed), per-rank completion time max 3.20 s against "
                    "p50 1.00 s (3.20x) at ranks 128, nodes 32"
                )
            ],
            [
                (
                    None,
                    (
                        "keeps scaling to 128 ranks, reaching 16.36 GB/s "
                        "(weak scaling: events 2 per rank, target_bytes 256 MiB per "
                        "rank, fixed)"
                    ),
                )
            ],
            id="dcp_save_two_events",
        ),
        pytest.param(
            TAILED
            + [on_nfs(create_run(6 + m, 1)) for m in range(3)]
            + [on_nfs(create_run(9 + m, 2, p99=80)) for m in range(3)],
            [
                (
                    "metadata.create: target ext4:/mnt/fixture: keeps scaling to 2 ranks, "
                    "reaching 2,000 MD ops/s, op latency p99 40.0 ms against p50 1.00 ms "
                    "(40.00x) at ranks 2, ranks per node 2"
                ),
                (
                    "metadata.create: target nfs4:/mnt/nfs: keeps scaling to 2 ranks, "
                    "reaching 2,000 MD ops/s, op latency p99 80.0 ms against p50 1.00 ms "
                    "(80.00x) at ranks 2, ranks per node 2"
                ),
            ],
            [("ext4:/mnt/fixture", _SCALES), ("nfs4:/mnt/nfs", _SCALES)],
            id="each_target",
        ),
    ],
)
def test_answer_ends_with_the_largest_tail_of_a_solid_point(
    records: list[RunRecord],
    answers: list[str],
    clauses: list[tuple[str | None, str]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An answer line ends each part's clause with the p99 against the p50 of the
    solid point where that ratio is largest, among the points whose p50 and p99
    each come from 3 or more repeats and whose p50 is above 0, at the coordinates
    that differ between the part's points on the line's target. A synchronized
    part gives the max of its per-rank completion time against the p50 by the
    same rule, never the p99, since its percentiles sort its events, while a
    part whose records name an op that is not synchronized keeps the p99.
    The part's own answers keep the scaling clause alone, and `prism report`
    prints the same lines."""
    (bench,) = run_view(explore(*records)).benchmarks
    assert (bench.answers, bench.parts[0].answers) == (answers, clauses)
    folder = tmp_path / "records"
    folder.mkdir()
    for r in records:
        (folder / f"{r.run_id}.json").write_text(r.model_dump_json())
    assert main(["report", str(folder)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[1 : 1 + len(answers)] == [f"  {a}" for a in answers]


def _strip_records() -> list[RunRecord]:
    tail = make_phase([(node, 10**10, 0, 1000) for node in range(2)], name="txn")
    latency = tail.latency.model_copy(
        update={"p999_ns": 2 * 10**9, "max_ns": 2 * 10**9}
    )
    return [
        make_record(
            tail.model_copy(update={"latency": latency}),
            scenario="swarm.sqlite",
            path="/mnt/shared",
            fs_type="nfs",
        ).model_copy(update={"client_idle": True}),
        make_record(
            make_phase([(0, 10**9, 0, 1000), (1, 4 * 10**9, 0, 1000)], name="create"),
            scenario="metadata.create",
            path="/mnt/shared",
            fs_type="nfs",
        ).model_copy(update={"client_idle": False}),
        make_record(
            make_phase([(0, 10**9, 0, 100)], name="sleep"),
            scenario="selftest.sleep",
            path="/mnt/shared",
            fs_type="nfs",
            status="failed",
            error=DISK_FULL,
        ).model_copy(update={"client_idle": False}),
    ]


@pytest.mark.parametrize(
    ("records", "strip"),
    [
        pytest.param(
            TAILED,
            [
                ("ok", "6 of 6 records finished"),
                ("ok", "Timing good in all 6 phases"),
                ("info", "Idle client: unknown on 6 of 6 records"),
                ("ok", "No host drift found"),
                (
                    "warn",
                    (
                        "1 workload had p99.9 at least 100x p50 on ext4:/mnt/fixture. "
                        "Largest ratio: metadata.create ranks=2 create: p99.9 150 ms "
                        "against p50 1.00 ms, 150x"
                    ),
                ),
                (
                    "warn",
                    (
                        "3 phases had an op at least 100x p50 on ext4:/mnt/fixture. "
                        "Largest ratio: metadata.create ranks=2 create repeat 0: 300 ms "
                        "on rank 1 on d/f7, 300x the p50 of 1.00 ms"
                    ),
                ),
            ],
            id="created",
        ),
        pytest.param(
            _strip_records(),
            [
                ("warn", "2 of 3 records finished, 1 failed"),
                ("ok", "Timing good in all 2 phases"),
                ("warn", "Idle client: busy on 2, idle on 1 of 3 records"),
                ("ok", "No host drift found"),
                (
                    "warn",
                    (
                        "1 workload had p99.9 at least 100x p50 on nfs:/mnt/shared. "
                        "Largest ratio: swarm.sqlite ranks=2 txn: p99.9 2.00 s "
                        "against p50 10.0 ms, 200x"
                    ),
                ),
            ],
            id="mixed-health",
        ),
    ],
)
def test_strip_lists_tail_stalls_and_slow_ops(
    records: list[RunRecord], strip: list[tuple[str, str]]
) -> None:
    """After the host drift items, the strip gives one item per `tail stall` and
    `slow op` finding of the run, its title and the numbers of its worst item, so
    the 3 phases of one slow op finding make one item. The `imbalanced` findings
    stay out, because Cells gives that caveat per point."""
    assert run_view(explore(*records)).strip == strip


def test_every_hollow_caveat_is_named_where_the_rule_is_stated() -> None:
    """docs/terms.md, the run page and graphs page sections of
    docs/dashboards.md, the glossary's Hollow mark entry, the run page's sweep
    note, and the graphs page's How to read each name every caveat that makes a
    point hollow, the one set both pages read. The graphs page section, the
    glossary, and the How to read also name the graphs page's two other
    reasons, a metadata.stat point where only some ranks stat files another
    node created, and an agent.session point with no sweep judgment."""
    assert sorted(HOLLOW_CAVEATS) == [
        "agent at iteration cap",
        "agent think not recorded",
        "degraded timing",
        "raw side files incomplete",
        "work exhausted",
    ]
    root = Path(__file__).resolve().parents[2]
    docs = root / "docs"
    terms = next(
        line
        for line in (docs / "terms.md").read_text().splitlines()
        if "A point is solid when" in line
    )
    lines = (docs / "dashboards.md").read_text().splitlines()
    dashboards = next(x for x in lines if x.startswith("Under the note come five"))
    graphs = next(x for x in lines if x.startswith("- Each mark is the median over"))
    script = (root / "src/prism_bench/dashboard/graphs.js").read_text()
    how = re.search(r'const HOW = "([^"]*)"', script)
    assert how is not None
    html = render_run([explore(*unmeasured_fio())])
    note = re.search(r'id="sweep-chart"></div><p class="note">(.*?)</p>', html)
    assert note is not None
    texts = {
        "terms": terms.replace("`", ""),
        "dashboards": dashboards.replace("`", ""),
        "dashboards graphs page": graphs.replace("`", ""),
        "glossary": GLOSSARY["Hollow mark"],
        "run page": note[1],
        "graphs page": how[1],
    }
    names = {where: set(HOLLOW_CAVEATS) for where in texts}
    for where in ("dashboards graphs page", "glossary", "graphs page"):
        names[where] |= {STAT_PEER_CAVEAT, UNJUDGED}
    missing = {
        where: sorted(c for c in names[where] if c not in text)
        for where, text in texts.items()
    }
    assert missing == {where: [] for where in texts}


def test_one_point_in_detail_doc_follows_the_parts_of_the_page() -> None:
    """docs/dashboards.md gives the job page a section whose parts are the
    page's Over time, Ranks, Nodes, and Scans headings, in order, and states
    apart when Over time draws throughput, which no benchmark it names charts."""
    root = Path(__file__).resolve().parents[2]
    doc = (root / "docs" / "dashboards.md").read_text()
    sub = doc.split("\n### The job page\n", 1)[1].split("\n### ", 1)[0]
    parts = re.findall(r"(?m)^#### (.+)$", sub)
    html = render_job([])
    detail = html.split('<section id="detail" hidden>', 1)[1].split("</section>", 1)[0]
    assert parts == re.findall(r"<h3>([^<]+)</h3>", detail)
    assert parts == ["Over time", "Ranks", "Nodes", "Scans"]
    item = next(
        x for x in doc.splitlines() if x.startswith("- **Jobs of this point.**")
    )
    assert "Over time, Ranks, Nodes, and Scans" in item
    assert "(#the-job-page)" in item
    first = sub.split("#### Nodes\n\n", 1)[1].split("\n", 1)[0]
    assert first.startswith("Nodes gives the page cache before the phase, ")
    when = next(s for s in sub.split(". ") if s.startswith("It draws throughput only"))
    named = re.findall(r"`((?:metadata|coord|swarm)\.[a-z*_]+)`", when)
    assert named == ["metadata.*", "coord.*", "swarm.board", "swarm.state"]
    covered = [n for n in REGISTRY if any(fnmatch(n, p) for p in named)]
    assert len(covered) > len(named)
    assert [n for n in covered if "throughput_bps" in ALLOWED[n]] == []


def test_changelog_says_rate_caveats_alone_make_no_mark_hollow() -> None:
    """The changelog says the caveats that never reject a rate do not alone make
    a graphs page mark hollow, which holds since none is in `HOLLOW_CAVEATS`, and
    no longer says that page draws such a mark solid, which fewer than 3 repeats
    make hollow."""
    root = Path(__file__).resolve().parents[2]
    changelog = (root / "CHANGELOG.md").read_text()
    line = next(
        line
        for line in changelog.splitlines()
        if "such as `imbalanced`, `rate missed`, or `no raw side file`" in line
    )
    assert {
        "hollow rate caveats": HOLLOW_CAVEATS
        & {"imbalanced", "rate missed", "no raw side file"},
        "qualified wording": "does not alone make a mark hollow on the graphs page"
        in line,
        "solid mark claim": "draws a mark solid" in changelog,
    } == {
        "hollow rate caveats": set(),
        "qualified wording": True,
        "solid mark claim": False,
    }


def test_glossary_defines_every_linked_term_and_each_term_is_linked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every `glossary.html#<id>` link of the run index, the run page, the job page,
    the compare page, and the graphs page, and every caveat the run page can link,
    names an entry of the glossary page, and every entry is linked from one of the pages.
    An answer may quote a hollow point, and only solid points make its call. "Not
    recorded" names the other causes that a job's detail gives besides an older
    PRISM. Imbalance alone does not make a point hollow, and
    "Hollow mark" gives the one rule. "Degraded timing" names its three causes and the start lags its skew
    bound holds besides the clocks. The NFS tables call the
    execute time RPC completion time, as the glossary does, never server time. The
    job page links Stonewall, which the Load ratio entry uses. A run is the records
    of one system and configuration, and a repeat is one more job, as
    docs/terms.md defines them. The Answer entry and the run page's answer note name
    the headline metric, the rate or the op latency p50."""
    records = tmp_path / "records"
    records.mkdir()
    for r in (write(0, 2, 1, 4096), write(1, 4, 1, 4096)):
        (records / f"{r.run_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    assert main(["report", str(records), "--out", str(out)]) == 0
    capsys.readouterr()
    pages = {
        n: (out / "explorer" / n).read_text()
        for n in ("index.html", "run.html", "job.html", "compare.html", "graphs.html")
    }
    glossary = (out / "explorer" / "glossary.html").read_text()
    ids = re.findall(r'<dt id="([^"]+)">', glossary)
    linked = {
        n: re.findall(r'href="glossary\.html#([^"]+)"', html)
        for n, html in pages.items()
    }
    assert len(ids) == 72
    assert set().union(*linked.values()) == set(ids)
    assert (
        "Server time" in pages["job.html"],
        "RPC completion time per call" in pages["job.html"],
    ) == (False, True)
    assert linked["index.html"] == [
        "run",
        "export",
        "record",
        "benchmark",
        "phase",
        "degraded-timing",
        "idle-client",
        "not-recorded",
        "partly-recorded",
    ]
    assert "stonewall" in linked["job.html"]
    embedded = re.search(r'id="run-views">(.*?)</script>', pages["run.html"])
    assert embedded is not None
    terms = json.loads(embedded[1])["terms"]
    assert sorted(terms) == sorted(ids)
    assert 'href="index.html"' in glossary
    entries = dict(re.findall(r'<dt id="([^"]+)">[^<]*</dt><dd>([^<]*)</dd>', glossary))
    pinned = (
        "run",
        "repeat",
        "answer",
        "solid-point",
        "hollow-mark",
        "imbalanced",
        "rate-missed",
        "copy-not-offloaded",
        "degraded-timing",
        "not-recorded",
        "stonewall",
    )
    assert {k: entries[k] for k in pinned} == {
        "run": "The records of one system and configuration, read together.",
        "repeat": "One more job of the same benchmark with the same settings.",
        "answer": (
            "One sentence per benchmark that says how its headline metric changes with "
            "the ranks or nodes. The headline metric is the rate, or the op latency p50 "
            "for the phases whose pages lead with it, when every point has a p50. "
            "Only solid points make its scaling call. Without two solid "
            "points, it quotes hollow points too, marked hollow, and makes no call. "
            "A line where some repeats ran to the time limit and others ran out of "
            "work makes no call either, and so does a line where the same number of "
            "ranks did ops at every point. So does a line where a step changes both the "
            "node count and the ranks per node along the ranks, or both the ranks and the "
            "ranks per node along the nodes. A line where some ranks did no op says how "
            "many did at each point. Each part's clause then gives the p99 against "
            "the p50 at the solid point where that ratio is largest, from points whose "
            "p50 and p99 each come from 3 or more repeats, else the max against the p50 "
            "by the same rule. A part whose ranks end each op together gives the max "
            "against the p50 by the same rule, never the p99, since its percentiles "
            "sort its events. The failed or skipped "
            "records of one error and message get one line that counts them and "
            "names their placements and message, and a benchmark whose records all "
            "failed or skipped says in it that it has no number."
        ),
        "solid-point": (
            "A point with 3 or more repeats, none of the caveats that make a mark "
            "hollow, and no kept defect, or a level of an agent.session or "
            "agent.tools sweep that the summary judges, neither hollow nor "
            "confounded, whose records hold no kept defect. Another point of an "
            "agent.session or "
            "agent.tools record "
            "is solid only when its record's level is, or, when no sweep judges the "
            "record, when no point of its phase and target ran at another rank or node count. "
            "Only the solid points below a line's first hollow point give a scaling "
            "call, a peak, or a knee."
        ),
        "hollow-mark": (
            "On every page, a point with fewer than 3 repeats, "
            "degraded timing, work exhausted, raw side files incomplete, an agent "
            "at iteration cap, agent think not recorded, a kept defect, such as "
            "a verify mismatch of a replaced attempt, an unsettled record, or "
            "a level of an agent.session or agent.tools sweep that the summary judges "
            "hollow or "
            "confounded, or another point of that level's records, such as a startup "
            "point, with the level's reason. A point of an agent.session or agent.tools "
            "record that "
            "no sweep judges is hollow with no sweep judgment when another point "
            "of its phase and target ran at another rank or node count. On the graphs "
            "page, a metadata.stat point is also hollow when only some of its ranks "
            "stat files another node created. A busy client is a caveat on any point, "
            "sweep level or not, and never makes it hollow, because only an NFS client "
            "reports one. "
            "It is drawn, and an answer may quote it, marked hollow, but it never "
            "gives a scaling call, a peak, or a knee, and no call steps across it. On "
            "the run page and the compare page, a solid point's mark is also hollow "
            "when fewer than 3 of its repeats hold "
            "the mark's metric. Other caveats, such as imbalanced or rate missed, "
            "leave the mark solid. On the graphs page, a hollow mark leaves the "
            "scoreboard's clean set."
        ),
        "imbalanced": (
            "A rank fell behind the others: the ranks finished more than about a tenth "
            "of the phase apart, or a fio rank moved bytes at under 0.9 of the typical "
            "rank's rate while every rank ran for the whole runtime. The timing still "
            "holds, so imbalance alone does not make a point hollow."
        ),
        "rate-missed": (
            "A paced directory scan ran below the rate it asked for. The cause was "
            "not measured, and a missed rate alone does not make a point hollow."
        ),
        "copy-not-offloaded": (
            "A copy_file_range copy phase on NFS whose client counters show that some "
            "node copied bytes through the client, with no COPY call that succeeded or "
            "WRITE bytes above a tenth of its payload. The rate is that of the copy "
            "that ran, and this caveat alone does not make a point hollow."
        ),
        "degraded-timing": (
            "The phase's skew bound is over 1% of its time, the run failed before its "
            "end clock calibration, or a neighbor did not cover the victim's whole "
            "phase, so its rates are less certain. The skew bound adds how far the "
            "ranks' clocks may disagree and, for fio phases and agent.session phases "
            "with agent processes, how far apart the ranks' first fio IO or last "
            "agent wakeup may fall."
        ),
        "not-recorded": (
            "The records hold none of this data. On the run index, an older PRISM "
            "wrote them. In a job's detail, the note beside it gives the reason: an "
            "older PRISM, a neighbor's phase, a phase an external tool timed, a "
            "target that is not NFS, or the phase that failed."
        ),
        "stonewall": (
            "The time limit of a time-based phase, duration_s seconds after the phase "
            "starts. Each rank stops starting ops there."
        ),
    }
    note = re.search(r'<p class="note">(Each answer reads[^<]*)</p>', pages["run.html"])
    assert note is not None
    assert note[1].startswith(
        "Each answer reads the scaling table of the benchmark's headline metric along "
        "the ranks or the nodes, whichever has more points on lines of two or more, "
        "the ranks on a tie. It makes its call from solid points only. A line makes "
        "no call when a step changes both the node count and the ranks per node along "
        "the ranks, or both the ranks and the ranks per node along the nodes. The "
        "headline metric is the rate, or the op latency p50 for the phases whose "
        "pages lead with it, when every point has a p50. Without two solid points"
    )


def test_text_report_gives_the_run_page_answers_and_each_side(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run b takes twice as long per op as run a. On 1 rank, run a has a fourth
    repeat at half its rate with degraded timing, and run b a fourth and a fifth at
    half its rate on a client that was not idle, which leaves b's point solid but
    gives its side the reason `client not idle`. The text report opens with each
    run's answers, by run name, as the run page embeds them, then a table of a
    and b side by side: each run's median, min to max, and repeats, the ratio,
    its confounds, none here, and the reasons of each side. No line names a verdict."""
    argv = ["report"]
    for name, op_s, first in (("a", 1, 0), ("b", 2, 6)):
        found = tmp_path / name
        found.mkdir()
        made = [write(first + i, 1 + i // 3, 1, 4096, op_s=op_s) for i in range(6)]
        if name == "a":
            slow = write(12, 1, 1, 4096, op_s=2)
            phase = slow.phases[0].model_copy(update={"timing_quality": "degraded"})
            made.append(slow.model_copy(update={"phases": [phase]}))
        else:
            made += [
                write(hour, 1, 1, 4096, op_s=4).model_copy(
                    update={"client_idle": False}
                )
                for hour in (18, 19)
            ]
        for r in made:
            (found / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={found}"]
    out = tmp_path / "out"
    assert main([*argv, "--out", str(out)]) == 0
    text = capsys.readouterr().out
    head = [" ".join(line.split()) for line in text.splitlines()[:11]]
    assert head == [
        "answers for run a",
        (
            "data.write: goes from 1.00 MB/s at 1 to 2.00 MB/s at 2 ranks, with no "
            "scaling call because 1 of 2 points is hollow, op latency max 250 ms against p50 250 ms (1.00x) at ranks 2, ranks "
            "per node 2"
        ),
        "",
        "answers for run b",
        (
            "data.write: keeps scaling to 2 ranks, reaching 1.00 MB/s, op latency max 500 ms against p50 500 ms (1.00x) at "
            "ranks 1, ranks per node 1"
        ),
        "",
        "side by side: a and b",
        (
            "workload a median a min to max a repeats b median b min to max "
            "b repeats ratio confounds reasons"
        ),
        (
            "data.write ranks=1 write-4096 1.00 MB/s 500.00 kB/s to 1.00 MB/s 4 "
            "500.00 kB/s 250.00 to 500.00 kB/s 5 0.50x - a: degraded timing; "
            "b: client not idle"
        ),
        (
            "data.write ranks=2 write-4096 2.00 MB/s 2.00 to 2.00 MB/s 3 "
            "1.00 MB/s 1.00 to 1.00 MB/s 3 0.50x - -"
        ),
        "",
    ]
    verdicts = r"\b(better|worse|faster|slower|clear|inconclusive)\b"
    assert re.findall(verdicts, text) == []
    html = (out / "explorer" / "run.html").read_text()
    embedded = re.search(r'id="run-views">(.*?)</script>', html)
    assert embedded is not None
    answers = [
        f"  {line}"
        for view in json.loads(embedded[1])["runs"]
        for b in view["benchmarks"]
        for line in b["answers"]
    ]
    assert answers == [line for line in text.splitlines() if line.startswith("  data")]


def test_mixed_run_names_its_targets_and_answers_each_in_text_and_page(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Records of a local disk and of an NFS export, reported without `--run`, form
    one run. The text report and the run page give the same two answer lines, one
    per target, and only the side-by-side table compares the two. The page lists each target
    with its export and server under the run's name, and its Benchmark section
    gives the part's clause on each target, in label order."""
    records = tmp_path / "records"
    records.mkdir()
    for r in [write(i, 2, 1, 4096) for i in range(3)] + [
        on_nfs(write(3 + i, 2, 1, 4096, op_s=2)) for i in range(3)
    ]:
        (records / f"{r.run_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    assert main(["report", str(records), "--out", str(out)]) == 0
    answers = [
        (
            "data.write: target ext4:/mnt/fixture: 2.00 MB/s at 2 ranks on 1 node, 3 "
            "repeats, op latency max 250 ms against p50 250 ms (1.00x)"
        ),
        (
            "data.write: target nfs4:/mnt/nfs: 1.00 MB/s at 2 ranks on 1 node, 3 "
            "repeats, op latency max 500 ms against p50 500 ms (1.00x)"
        ),
    ]
    assert capsys.readouterr().out.splitlines()[:5] == [
        "answers for run ext4:/mnt/fixture, nfs4:/mnt/nfs",
        *[f"  {a}" for a in answers],
        "",
        "side by side: ext4:/mnt/fixture and nfs4:/mnt/nfs",
    ]
    html = (out / "explorer" / "run.html").read_text()
    embedded = re.search(r'id="run-views">(.*?)</script>', html)
    assert embedded is not None
    (view,) = json.loads(embedded[1])["runs"]
    assert view["targets"] == [
        "ext4 /dev/loop0 at /mnt/fixture",
        "nfs4 /home at /mnt/nfs through 10.0.0.1",
    ]
    assert view["benchmarks"][0]["answers"] == answers
    assert view["benchmarks"][0]["parts"][0]["answers"] == [
        ["ext4:/mnt/fixture", "2.00 MB/s at 2 ranks on 1 node, 3 repeats"],
        ["nfs4:/mnt/nfs", "1.00 MB/s at 2 ranks on 1 node, 3 repeats"],
    ]


def timed(
    scenario: str, hour: int, *phases: tuple[str, int, int, int], run: str = "a"
) -> RunRecord:
    """Return a record of `scenario` started `hour` hours after T0 with one phase per
    `(name, ranks, ops, op_us)`: `ranks` ranks on one node, each doing `ops` ops of
    `op_us` microseconds."""
    start = T0 + timedelta(hours=hour)
    return make_record(
        *(
            make_phase([(0, ops * op_us * 1000, 0, ops)] * ranks, name=name)
            for name, ranks, ops, op_us in phases
        ),
        scenario=scenario,
        run_id=f"{run}{hour}",
        started_at=start,
    )


def report_runs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    runs: dict[str, list[RunRecord]],
) -> list[str]:
    """Return the lines of `prism report --run <name>=<dir>...` over `runs`, each
    line's runs of spaces collapsed to one."""
    argv = ["report"]
    for name, records in runs.items():
        found = tmp_path / name
        found.mkdir()
        for r in records:
            (found / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={found}"]
    assert main([*argv, "--out", str(tmp_path / "out")]) == 0
    return [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]


def test_latency_led_row_compares_p50_side_by_side(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each of 2 ranks does 1000 reads in 1 s in run a and in 2 s in run b, 3
    repeats each. coord.replace's page reads the latency as the measure of the
    storage, so its side-by-side row compares the p50, 1 ms against 2 ms, where
    the read rate would give 0.50x."""
    lines = report_runs(
        tmp_path,
        capsys,
        {
            name: [
                timed("coord.replace", h, ("replace", 2, 1000, op_us), run=name)
                for h in hours
            ]
            for name, op_us, hours in (("a", 1000, (0, 1, 2)), ("b", 2000, (3, 4, 5)))
        },
    )
    side = lines.index("side by side: a and b")
    assert lines[side + 2 : side + 4] == [
        (
            "coord.replace ranks=2 replace latency p50 1.00 ms 1.00 to 1.00 ms 3 "
            "2.00 ms 2.00 to 2.00 ms 3 2.00x - -"
        ),
        "",
    ]


@pytest.mark.parametrize(
    ("scenario", "phase", "ops", "unit"),
    [
        ("coord.replace", "replace", 1000, "reads/s"),
        ("coord.visibility", "visibility", 1000, "polls/s"),
        ("workflow.tar", "tar", 2, "ops/s"),
        ("swarm.eventlog", "append", 1000, "records/s"),
        ("swarm.eventlog", "sync", 1000, "flushes/s"),
        ("swarm.eventlog", "seal", 1000, "seals/s"),
        ("swarm.eventlog", "poll", 1000, "polls/s"),
        ("swarm.eventlog", "query", 1000, "reads/s"),
        ("checkpoint.torch_save", "save", 2, "ops/s"),
        ("checkpoint.torch_load", "load", 2, "ops/s"),
        ("swarm.publish", "publish", 2, "ops/s"),
        ("workflow.copy_tree", "copy", 2, "ops/s"),
        ("workflow.git_clone", "clone", 2, "ops/s"),
        ("workflow.git_clone", "worktree", 2, "ops/s"),
    ],
)
def test_latency_led_part_leads_with_p50(
    scenario: str, phase: str, ops: int, unit: str
) -> None:
    """Each repeat does `ops` ops in total, of 1 ms at 1 rank and of 2 ms at 2
    ranks, so the rate is 1,000 per second at both. The page of each of these
    benchmarks names the latency as its main measure, or says that the rate
    follows the params, as every phase of swarm.eventlog does, so the part's default
    metric is the p50, the picker offers the max, and the answer reads how the p50
    moves and ends the sweep clause with the scaling table's peak rate, in the
    op rate unit of the op that the records' `workload` names."""
    work = load_scenario(scenario).workload
    run = explore(
        *[
            timed(
                scenario, 2 * h + i, (phase, ranks, ops // ranks, 1000 * ranks)
            ).model_copy(update={"workload": work})
            for h in range(3)
            for i, ranks in enumerate((1, 2))
        ]
    )
    (bench,) = run_view(run).benchmarks
    (part,) = bench.parts
    assert (part.default, part.metrics[-1].id, part.metrics[-1].label) == (
        "p50",
        "max",
        "Op latency max",
    )
    assert bench.answers[0].startswith(
        f"{scenario}: op latency p50 rises from 1.00 ms at 1 to 2.00 ms at 2 ranks, "
        f"peak 1,000 {unit} at 1 rank"
    )


@pytest.mark.parametrize(
    ("points", "clause"),
    [
        pytest.param(
            [(1, 1, [2000] * 3), (2, 1, [1000] * 3)],
            "op latency p50 falls from 2.00 ms at 1 to 1.00 ms at 2 ranks",
            id="falls-beyond-the-spread",
        ),
        pytest.param(
            [
                (1, 1, [3000] * 3),
                (2, 1, [1500, 2500, 3200]),
                (4, 1, [1900, 2000, 2100]),
            ],
            "op latency p50 falls from 3.00 ms at 1 to 2.00 ms at 4 ranks",
            id="falls-in-steps",
        ),
        pytest.param(
            [
                (1, 1, [1000] * 3),
                (2, 1, [2900, 3000, 3100]),
                (4, 1, [1000, 2000, 3000]),
            ],
            (
                "op latency p50 rises from 1.00 ms at 1 to 2.00 ms at 4 ranks within "
                "the spread"
            ),
            id="highest-in-the-middle",
        ),
        pytest.param(
            [(2, 1, [2000] * 3), (2, 2, [1000] * 3)],
            (
                "op latency p50 fastest 1.00 ms at files 2, slowest 2.00 ms at files "
                "1, op latency max 2.00 ms against p50 2.00 ms (1.00x) at files 1"
            ),
            id="no-scale-line",
        ),
    ],
)
def test_latency_clause_has_no_knee_or_peak_words(
    points: list[tuple[int, int, list[int]]], clause: str
) -> None:
    """A latency p50 that falls, by a knee or in steps, or that is highest
    between its first and last points, reads only as rising or falling, since a
    peak or a knee of a latency would name its slowest point. Without a scale
    line, the fastest point has the lowest p50. Each point is `(ranks, files,
    op_us of each repeat)`, each rank doing 10 ops."""
    records = [
        timed("coord.replace", 10 * i + k, ("replace", ranks, 10, op_us)).model_copy(
            update={"params": {"files": files}}
        )
        for i, (ranks, files, repeats) in enumerate(points)
        for k, op_us in enumerate(repeats)
    ]
    (answer,) = run_view(explore(*records)).benchmarks[0].answers
    assert answer.split(", peak ")[0] == f"coord.replace: {clause}"


def test_latency_led_part_without_a_p50_at_every_point_leads_with_the_rate() -> None:
    """A workflow.tar repeat of one op at 1 rank has no p50, which needs 2 ops, so
    the part keeps the rate as its default and its answer."""
    run = explore(
        *[
            timed("workflow.tar", 2 * h + i, ("tar", ranks, 1, 1000 * ranks))
            for h in range(3)
            for i, ranks in enumerate((1, 2))
        ]
    )
    (bench,) = run_view(run).benchmarks
    assert (bench.parts[0].default, bench.answers) == (
        "ops",
        [
            (
                "workflow.tar: stays near 1,000 ops/s at every scale from 1 to 2 "
                "ranks, op latency max 2.00 ms against p50 2.00 ms (1.00x) at ranks 2, "
                "ranks per node 2"
            )
        ],
    )


@needs_node
def test_latency_led_scaling_table_gives_the_rate() -> None:
    """A part that leads with its p50 keeps its scaling table on the rate, so the
    table's rate column names the op rate, not the default metric."""
    run = explore(
        *[
            timed("coord.replace", 2 * h + i, ("replace", ranks, 100, 1000 * ranks))
            for h in range(3)
            for i, ranks in enumerate((1, 2))
        ]
    )
    table = drawn(render_run([run]), "scaling")["children"][0]
    head = next(k for k in table["children"] if k["tag"] == "tr")
    assert [th["text"] for th in head["children"]][:2] == [
        "Ranks",
        "Op rate, ops/s, median",
    ]


@needs_node
def test_each_scaling_table_heads_its_own_rate() -> None:
    """The scaling table of each line names the rate of that line's cells, so a
    part that merges a 1 MiB and a 4 KiB file size heads one table in bytes/s and
    the other in IOPS."""
    tables = drawn(render_run([explore(*mixed_sizes([1, 2]))]), "scaling")["children"]
    heads = [next(k for k in t["children"] if k["tag"] == "tr") for t in tables]
    assert [h["children"][1]["text"] for h in heads] == [
        "Throughput, bytes/s, median",
        "Op rate, IOPS, median",
    ]


def test_race_has_no_answer_scaling_or_side_by_side_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """swarm.board runs `visibility` and `race` at 2 and 4 ranks, 3 repeats, in runs
    a and b. The race rate at 4 ranks is 40 times the one at 2, as a faster writer
    or a shorter poll interval gives. The race try count says nothing about the
    storage, so race has no answer clause, no scaling table, and no side-by-side
    row, while its points stay."""

    def board(hour: int, ranks: int, run: str) -> RunRecord:
        race_us = 1000 if ranks == 2 else 50
        return timed(
            "swarm.board",
            hour,
            ("visibility", ranks, 10, 1000),
            ("race", ranks, 100, race_us),
            run=run,
        )

    runs = {
        name: [
            board(first + 2 * h + i, r, name)
            for h in range(3)
            for i, r in enumerate((2, 4))
        ]
        for name, first in (("a", 0), ("b", 6))
    }
    lines = report_runs(tmp_path, capsys, runs)
    assert lines[:2] == [
        "answers for run a",
        (
            "swarm.board: visibility op latency p50 stays near 1.00 ms at every scale "
            "from 2 to 4 ranks, peak 4,000 ops/s at 4 ranks, op latency max 1.00 ms "
            "against p50 1.00 ms (1.00x) at ranks 2, ranks per node 2"
        ),
    ]
    answered = lines[: lines.index("", lines.index("side by side: a and b"))]
    race_lines = [line for line in answered if "race" in line]
    assert [line for line in race_lines if " hazards on " not in line] == []
    assert "swarm.board ranks=2 visibility latency p50 1.00 ms" in " ".join(answered)
    (race,) = [
        p for p in run_view(explore(*runs["a"])).benchmarks[0].parts if p.id == "race"
    ]
    assert (race.answers, race.sweeps, len(race.points)) == ([], [], 2)


def test_board_append_answer_leads_with_latency(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A held swarm.board writer appends 10 generations at 1 ms each at 2 ranks and
    at 2 ms each at 4 ranks, 3 repeats each. The `append` op latency is the
    writer's cost of one generation, so its answer leads with the p50, and the
    phase, which has no readers, gets no hazard line."""
    records = [
        timed(
            "swarm.board",
            2 * h + i,
            ("visibility", ranks, 10, 1000),
            ("append", 1, 10, 1000 * i + 1000),
        )
        for h in range(3)
        for i, ranks in enumerate((2, 4))
    ]
    lines = report_runs(tmp_path, capsys, {"a": records})
    assert lines[:2] == [
        "answers for run a",
        (
            "swarm.board: visibility op latency p50 stays near 1.00 ms at every scale "
            "from 2 to 4 ranks, peak 4,000 ops/s at 4 ranks, op latency max 1.00 ms "
            "against p50 1.00 ms (1.00x) at ranks 2, ranks per node 2; append op "
            "latency p50 goes from 1.00 ms at 2 to 2.00 ms at 4 ranks, with no "
            "scaling call because 1 rank did ops at each point, peak 1,000 ops/s at 2 "
            "ranks, op latency max 1.00 ms against p50 1.00 ms (1.00x) at ranks 2, "
            "ranks per node 2"
        ),
    ]
    assert [line for line in lines if " append hazards " in line] == []


@pytest.mark.parametrize(
    ("scenario", "phase"),
    [("checkpoint.torch_save", "save"), ("checkpoint.torch_load", "load")],
)
def test_torch_answer_gives_each_writer_its_own_clause(
    scenario: str, phase: str
) -> None:
    """Two ranks on one node each run 5 ops, 3 repeats per point: under writer
    rank0 ops of 1 s on cpu and 2 s on cuda, under all_ranks ops of 4 s on cpu
    and 3 s on cuda. writer=rank0 makes no scale claim for target_bytes and
    events, so the answer ranks each writer's points by device in a clause of its
    own, naming the writer once, then gives the max against the p50 of the
    part."""
    combos = [
        ("rank0", "cpu", 1),
        ("rank0", "cuda", 2),
        ("all_ranks", "cpu", 4),
        ("all_ranks", "cuda", 3),
    ]
    records = [
        timed(scenario, 3 * c + k, (phase, 2, 5, s * 1_000_000)).model_copy(
            update={"params": {"writer": writer, "device": device}}
        )
        for c, (writer, device, s) in enumerate(combos)
        for k in range(3)
    ]
    (bench,) = run_view(explore(*records)).benchmarks
    assert bench.answers == [
        (
            f"{scenario}: writer all_ranks op latency p50 fastest 3.00 s at device "
            "cuda, slowest 4.00 s at device cpu; writer rank0 op latency p50 fastest "
            "1.00 s at device cpu, slowest 2.00 s at device cuda, op latency max "
            "4.00 s against p50 4.00 s (1.00x) at device cpu, writer all_ranks"
        )
    ]


def versioned_writes(*cells: tuple[int, int, int | None]) -> list[RunRecord]:
    """Return three `data.write` repeats of each `(block, op_s, version)` cell."""
    return [
        write(10 * i + k, 2, 1, block, op_s=op_s, ops=100).model_copy(
            update={"workload": WEAK, "scenario_version": version}
        )
        for i, (block, op_s, version) in enumerate(cells)
        for k in range(3)
    ]


@pytest.mark.parametrize(
    ("records", "expected"),
    [
        pytest.param(
            [
                scaled(h, 1, 1).model_copy(update={"scenario_version": 4})
                for h in range(3)
            ]
            + [
                scaled(3 + h, 2, 1).model_copy(update={"scenario_version": 5})
                for h in range(3)
            ],
            [
                (
                    "data.write: scenario version 4 100 files/s at 1 rank on 1 node, "
                    "3 repeats; scenario version 5 200 files/s at 2 ranks on 1 node, "
                    "3 repeats, op latency p99 10.0 ms against p50 10.0 ms (1.00x) at "
                    "ranks 1, ranks per node 1, scenario version 4"
                ),
            ],
            id="one_point_each",
        ),
        pytest.param(
            [
                scaled(h, 1, 1, caveat="degraded timing").model_copy(
                    update={"scenario_version": 4}
                )
                for h in range(3)
            ]
            + [
                scaled(3 + h, 2, 1).model_copy(update={"scenario_version": 5})
                for h in range(3)
            ],
            [
                (
                    "data.write: scenario version 4 100 files/s at 1 rank on 1 node, "
                    "3 repeats, hollow: degraded timing; scenario version 5 200 files/s "
                    "at 2 ranks on 1 node, 3 repeats, op latency p99 10.0 ms against "
                    "p50 10.0 ms (1.00x) at ranks 2, ranks per node 2, scenario version 5"
                ),
            ],
            id="older_hollow",
        ),
        pytest.param(
            versioned_writes((4096, 1, 4), (8192, 2, 4), (4096, 4, 5), (8192, 1, 5)),
            [
                (
                    "data.write: scenario version 4 fastest 200 files/s at block_size "
                    "4 KiB, slowest 100 files/s at block_size 8 KiB; scenario version 5 "
                    "fastest 200 files/s at block_size 8 KiB, slowest 50.0 files/s at "
                    "block_size 4 KiB, op latency p99 10.0 ms against p50 10.0 ms "
                    "(1.00x) at block_size 4 KiB, scenario version 4"
                ),
            ],
            id="ranked_within_version",
        ),
        pytest.param(
            [
                scaled(h, 1, 1).model_copy(update={"scenario_version": 5})
                for h in range(3)
            ]
            + [
                scaled(3 + h, 2, 1).model_copy(update={"scenario_version": 4})
                for h in range(3)
            ],
            [
                (
                    "data.write: scenario version 4 200 files/s at 2 ranks on 1 node, "
                    "3 repeats; scenario version 5 100 files/s at 1 rank on 1 node, "
                    "3 repeats, op latency p99 10.0 ms against p50 10.0 ms (1.00x) at "
                    "ranks 1, ranks per node 1, scenario version 5"
                ),
            ],
            id="newer_at_fewer_ranks",
        ),
        pytest.param(
            versioned_writes((4096, 1, 5), (8192, 2, 5)),
            [
                (
                    "data.write: fastest 200 files/s at block_size 4 KiB, slowest 100 "
                    "files/s at block_size 8 KiB, op latency p99 10.0 ms against p50 "
                    "10.0 ms (1.00x) at block_size 4 KiB"
                ),
            ],
            id="one_version",
        ),
        pytest.param(
            [
                timed(
                    "checkpoint.torch_save", 3 * c + k, ("save", 2, 5, s * 1_000_000)
                ).model_copy(
                    update={
                        "params": {"writer": writer, "device": "cpu"},
                        "scenario_version": version,
                    }
                )
                for c, (version, writer, s) in enumerate(
                    (
                        (1, "rank0", 1),
                        (1, "all_ranks", 4),
                        (2, "rank0", 2),
                        (2, "all_ranks", 3),
                    )
                )
                for k in range(3)
            ],
            [
                (
                    "checkpoint.torch_save: scenario version 1, writer all_ranks op "
                    "latency p50 4.00 s at 2 ranks on 1 node, 3 repeats; scenario "
                    "version 1, writer rank0 op latency p50 1.00 s at 2 ranks on 1 "
                    "node, 3 repeats; scenario version 2, writer all_ranks op latency "
                    "p50 3.00 s at 2 ranks on 1 node, 3 repeats; scenario version 2, "
                    "writer rank0 op latency p50 2.00 s at 2 ranks on 1 node, "
                    "3 repeats, op latency max 4.00 s against p50 4.00 s (1.00x) at "
                    "scenario version 1, writer all_ranks"
                ),
            ],
            id="torch_writers",
        ),
        pytest.param(
            versioned_writes((4096, 1, None), (8192, 2, 4)),
            [
                (
                    "data.write: scenario version 4 100 files/s at 2 ranks on 1 node, "
                    "3 repeats; scenario version not set 200 files/s at 2 ranks on 1 "
                    "node, 3 repeats, op latency p99 10.0 ms against p50 10.0 ms "
                    "(1.00x) at block_size 4 KiB, scenario version not set"
                ),
            ],
            id="unversioned_last",
        ),
        pytest.param(
            [
                beside(f"{prefix}{k}", scenario_version=1, neighbor_version=version)
                for prefix, version in (("a", 3), ("b", 2))
                for k in range(3)
            ],
            [
                (
                    "data.write: scenario version 2 8.0 IOPS at 2 ranks on 2 nodes, "
                    "3 repeats; scenario version 3 8.0 IOPS at 2 ranks on 2 nodes, "
                    "3 repeats, op latency max 250 ms against p50 250 ms (1.00x) at "
                    "scenario version 2"
                ),
                (
                    "metadata.create: 2 points tie at 8.0 MD ops/s, at neighbor "
                    "scenario version 2 and at neighbor scenario version 3, op "
                    "latency max 250 ms against p50 250 ms (1.00x) at neighbor "
                    "scenario version 2"
                ),
            ],
            id="own_version_only",
        ),
    ],
)
def test_answer_keeps_scenario_versions_apart(
    records: list[RunRecord], expected: list[str]
) -> None:
    """A part with no scale line gives each scenario version of its points its own
    clauses, oldest first and `not set` last, after `scenario version <v>`, and then
    each torch `writer` within a version, so no such clause ranks, ties, or counts
    points of two versions together. Only the part's own version splits it, so a
    victim's points that differ in the neighbor's version still tie in one clause. A
    part of one version reads as before, and the text report prints the same lines."""
    assert [
        a for b in run_view(explore(*records)).benchmarks for a in b.answers
    ] == expected
    rendered = render_answers(
        build_summary(records), {f"{r.run_id}.json": r for r in records}
    )
    prefixes = tuple(f"  {a.split(':', 1)[0]}:" for a in expected)
    assert [line for line in rendered.splitlines() if line.startswith(prefixes)] == [
        "  " + a for a in expected
    ]


@pytest.mark.parametrize(
    ("scenario", "phase"), [("coord.append", "append"), ("selftest.sleep", "sleep")]
)
def test_unled_phase_has_no_answer_scaling_or_side_by_side_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], scenario: str, phase: str
) -> None:
    """The scenario runs at 2 and 4 ranks, 3 repeats, in runs a and b, b's ops
    taking twice as long. Each coord.append op is a buffered write that need not
    reach the server, so its rate and latency time the client's write path, and
    selftest.sleep is a control that times the harness, not the storage. So
    neither has an answer clause, a scaling table, or a side-by-side row, while
    its points stay."""
    runs = {
        name: [
            timed(
                scenario, first + 2 * h + i, (phase, r, 1000, op_us), run=name
            ).model_copy(update={"workload": load_scenario(scenario).workload})
            for h in range(3)
            for i, r in enumerate((2, 4))
        ]
        for name, first, op_us in (("a", 0, 10), ("b", 6, 20))
    }
    lines = report_runs(tmp_path, capsys, runs)
    assert [line for line in lines if line.startswith(f"{scenario}:")] == []
    (part,) = run_view(explore(*runs["a"])).benchmarks[0].parts
    assert (part.answers, part.sweeps, len(part.points)) == ([], [], 2)


def test_side_by_side_row_gives_the_op_unit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One rank creates 1000 files in 1 s in run a and in 2 s in run b, 3 repeats
    each. The side-by-side row gives the rates in creates, the op unit that
    metadata.create's page names."""
    lines = report_runs(
        tmp_path,
        capsys,
        {
            name: [
                timed("metadata.create", h, ("create", 1, 1000, op_us), run=name)
                for h in hours
            ]
            for name, op_us, hours in (("a", 1000, (0, 1, 2)), ("b", 2000, (3, 4, 5)))
        },
    )
    side = lines.index("side by side: a and b")
    assert lines[side + 2] == (
        "metadata.create ranks=1 create 1,000 MD ops/s 1,000 to 1,000 MD ops/s 3 "
        "500 MD ops/s 500 to 500 MD ops/s 3 0.50x - -"
    )


@needs_node
@pytest.mark.parametrize(
    ("bounded_ranks", "expected_p99"),
    [
        pytest.param(1, ["at least 17.0 s", "3.07 ms"], id="bound-first"),
        pytest.param(2, ["3.07 ms (1.00x)", "at least 17.0 s"], id="bound-later"),
    ],
)
def test_fio_run_cells_and_scaling_label_top_bin(
    bounded_ranks: int, expected_p99: list[str]
) -> None:
    one_rank = RunRecord.model_validate(fio_top_bin_doc(top_bin=bounded_ranks == 1))
    doc = fio_top_bin_doc(top_bin=bounded_ranks == 2)
    doc["run_id"] += "-two"
    doc["ranks"]["world_size"] = 2
    doc["ranks"]["ranks_per_node"] = 2
    doc["phases"][0]["world_size"] = 2
    doc["phases"][0]["per_rank"].append({**doc["phases"][0]["per_rank"][0], "rank": 1})
    run = explore(one_rank, RunRecord.model_validate(doc))
    html = render_run([run])
    query = "?b=fio.job&p=read-and-write-80&m=p99"
    _, body = drawn(html, "points", query)["children"]
    [row] = [
        r["children"]
        for r in body["children"]
        if r["children"][0]["text"] == str(bounded_ranks)
    ]
    [p99] = [cell for cell in row if cell["attrs"].get("class") == "num chosen"]
    assert (p99["text"], p99["children"]) == ("at least 17.0 s", [])
    [table] = drawn(html, "scaling", query)["children"]
    assert [row["children"][5]["text"] for row in table["children"][2:]] == expected_p99


@pytest.mark.parametrize(
    ("bounded_p50", "answer"),
    [
        pytest.param(
            False,
            "fio.job: read-and-write-80 8.19 GB/s at 1 rank on 1 node, 3 repeats, "
            "completion latency (fio clat) p99 at least 17.0 s against p50 1.02 ms "
            "(at least 16646.14x); "
            "read-and-write-80 read 6.55 GB/s at 1 rank on 1 node, 3 repeats, "
            "completion latency (fio clat) p99 at least 17.0 s against p50 1.02 ms "
            "(at least 16646.14x); "
            "read-and-write-80 write 1.64 GB/s at 1 rank on 1 node, 3 repeats, "
            "completion latency (fio clat) p99 4.10 ms against p50 1.02 ms (4.00x)",
            id="bound-p99",
        ),
        pytest.param(
            True,
            "fio.job: read-and-write-80 8.19 GB/s at 1 rank on 1 node, 3 repeats; "
            "read-and-write-80 read 6.55 GB/s at 1 rank on 1 node, 3 repeats; "
            "read-and-write-80 write 1.64 GB/s at 1 rank on 1 node, 3 repeats",
            id="bound-p50",
        ),
    ],
)
def test_fio_run_answer_labels_top_bin(bounded_p50: bool, answer: str) -> None:
    records = []
    for i in range(3):
        doc = fio_top_bin_doc(version=9)
        doc["run_id"] += f"-{i}"
        phase = doc["phases"][0]
        latencies = [phase["latency"], phase["directions"]["read"]["latency"]]
        if bounded_p50:
            latencies.append(phase["directions"]["write"]["latency"])
        for latency in latencies:
            latency.update(
                p50_ns=EDGE if bounded_p50 else 1_024_000,
                p90_ns=EDGE if bounded_p50 else 2_048_000,
                p99_ns=EDGE,
                p999_ns=EDGE,
                open_from_ns=EDGE,
                mean_ns=41_000_000_000.0,
                max_ns=75_000_000_000,
            )
        records.append(RunRecord.model_validate(doc))
    [bench] = run_benchmarks(explore(*records))
    assert bench.answers == [answer]


def test_fio_latency_is_completion_latency() -> None:
    """fio times its own phases and reports the completion latency, clat, which
    leaves out the submission latency, so every part of a fio phase names its
    latency so."""
    record = RunRecord.model_validate_json(FIO.read_text())
    parts = run_view(explore(record)).benchmarks[0].parts
    assert [
        (p.latency, "Completion latency (fio clat) p99" in [m.label for m in p.metrics])
        for p in parts
    ] == [("Completion latency (fio clat)", True)] * 3


def saved_url(html: str, search: str) -> str:
    """Run the script of page `html` under node, at URL query `search`, and
    return the URL it last saved with history.replaceState."""
    url: str = fake_dom.dom(html, ":url", job_search(html, search))
    return url


def stalled(
    p99: list[int | None] | None = None, errno: str | None = None
) -> ExplorerRun:
    """Return a run of one phase with two 100 ms intervals of p50 1.0 and 1.2 µs and
    p99 `p99`, 5 and 6 µs by default, and one slow op of 702 µs on rank 0 that
    raised `errno`, none by default."""
    intervals = IntervalRecord(
        width_ns=10**8,
        ops=[100_000, 80_000],
        bytes=[400_000_000, 320_000_000],
        errors={},
        latency_p50_ns=[1_000, 1_200],
        latency_p99_ns=[5_000, 6_000] if p99 is None else p99,
    )
    slow = SlowOpRecord(
        rank=0,
        op_index=7,
        latency_ns=702_000,
        started_at=T0 + timedelta(milliseconds=50),
        path=None,
        errno=errno,
    )
    phase = make_phase([(0, 2 * 10**8, 720_000_000, 180_000)])
    update = {"intervals": intervals, "slow_ops": [slow]}
    return explore(make_record(phase.model_copy(update=update)))


@needs_node
@pytest.mark.parametrize(
    ("search", "url", "pressed"),
    [
        (
            "",
            "?rid=data.write-20261001T120000Z-00000000&ph=0",
            ["false", "false"],
        ),
        (
            "?ly=log",
            "?rid=data.write-20261001T120000Z-00000000&ph=0&ly=log",
            ["true", "false"],
        ),
        (
            "?clip=p99",
            "?rid=data.write-20261001T120000Z-00000000&ph=0&clip=p99",
            ["false", "true"],
        ),
        (
            "?ly=log&clip=p99",
            "?rid=data.write-20261001T120000Z-00000000&ph=0&ly=log&clip=p99",
            ["true", "true"],
        ),
        (
            "?ly=lin&clip=x",
            "?rid=data.write-20261001T120000Z-00000000&ph=0",
            ["false", "false"],
        ),
    ],
    ids=["none", "log", "clip", "both", "other_values"],
)
def test_latency_zoom_round_trips_in_the_url(
    search: str, url: str, pressed: list[str]
) -> None:
    """The page saves `ly=log` and `clip=p99` after `ph`, and only when on, so a
    URL without them, or with any other value, saves the URL it saved before the
    toggles existed. The Log scale and Clip at p99 buttons show the state."""
    html = job_html(stalled())
    zoom = drawn(html, "timeline-zoom", search)["children"]
    assert [(b["text"], b["attrs"].get("aria-pressed")) for b in zoom] == [
        ("Latency axis", None),
        ("Log scale", pressed[0]),
        ("Clip at p99", pressed[1]),
    ]
    assert saved_url(html, search) == url


@needs_node
def test_saved_url_keeps_the_anchor() -> None:
    """An answer tile's `client and node facts` link ends `#nodes-view`, so the
    page keeps the URL's anchor when it saves the view, and the browser opens
    the page at Nodes."""
    html = job_html(stalled())
    assert saved_url(html, "?#nodes-view") == (
        "?rid=data.write-20261001T120000Z-00000000&ph=0#nodes-view"
    )


@needs_node
@pytest.mark.parametrize(
    ("search", "ticks"),
    [
        ("", ["0", "200 µs", "400 µs", "600 µs", "800 µs"]),
        ("?clip=p99", ["0", "2 µs", "4 µs", "6 µs"]),
        ("?ly=log", ["1 µs", "10 µs", "100 µs", "1 ms"]),
        ("?ly=log&clip=p99", ["1 µs", "10 µs"]),
    ],
    ids=["linear", "clip", "log", "log_clip"],
)
def test_latency_zoom_sets_the_latency_ticks(search: str, ticks: list[str]) -> None:
    """Unclipped, the linear axis runs to the first tick of 200 µs steps at or
    above the 702 µs slow op. Clipped, it runs to the first tick of 2 µs steps at
    or above the highest interval p99 of 6 µs. A log axis runs between the powers
    of ten around its values. The other charts keep their ticks. A zero tick
    reads `0`, never `0 ns` or `0 B/s` beside ticks in another unit, and the
    Errors axis counts in whole numbers."""
    charts = drawn(job_html(stalled()), "timeline-charts", search)["children"]

    def ticks_of(svg: dict[str, Any], anchor: str) -> list[str]:
        return [
            k["text"]
            for k in svg["children"]
            if k["attrs"].get("class") == "ink3" and k["attrs"]["text-anchor"] == anchor
        ]

    svgs = [svg for svg in charts if svg["tag"] == "svg"]
    labels = {
        svg["attrs"]["aria-label"].split(" by ")[0]: ticks_of(svg, "end")
        for svg in svgs
    }
    assert {ticks_of(svg, "middle")[0] for svg in svgs} == {"0"}
    assert labels == {
        "Throughput": ["0", "1 GB/s", "2 GB/s", "3 GB/s", "4 GB/s"],
        "Ops per second": [
            "0",
            "200,000",
            "400,000",
            "600,000",
            "800,000",
            "1,000,000",
        ],
        "Op latency": ticks,
        "Errors": ["0", "1"],
    }


@needs_node
@pytest.mark.parametrize(
    ("p99", "search", "dot", "said"),
    [
        (
            None,
            "",
            ("mark sk", "slow op on rank 0: 702 µs", 27.68),
            "No op raised an error.",
        ),
        (
            None,
            "?clip=p99",
            (
                "hollow lk",
                "slow op on rank 0: 702 µs, above the top of the chart",
                12.0,
            ),
            (
                "No op raised an error. The latency axis ends at the first tick at or "
                "above the highest interval p99, and a slow op above it sits hollow on "
                "the top edge."
            ),
        ),
        (
            None,
            "?ly=log&clip=p99",
            (
                "hollow lk",
                "slow op on rank 0: 702 µs, above the top of the chart",
                12.0,
            ),
            (
                "No op raised an error. The latency axis is on a log scale. The latency "
                "axis ends at the first tick at or above the highest interval p99, and a "
                "slow op above it sits hollow on the top edge."
            ),
        ),
        (
            [None, None],
            "?clip=p99",
            ("mark sk", "slow op on rank 0: 702 µs", 27.68),
            (
                "No op raised an error. No interval holds a p99, so the latency chart is "
                "not clipped."
            ),
        ),
    ],
    ids=["unclipped", "clip", "log_clip", "no_p99"],
)
def test_clip_pins_slow_ops_to_the_top_edge(
    p99: list[int | None] | None, search: str, dot: tuple[str, str, float], said: str
) -> None:
    """Unclipped, the 702 µs slow op sits at y 140 - 128 * 702 / 800 = 27.68 on its
    axis to 800 µs. Clip at p99 leaves it out of the latency axis, so its dot sits
    hollow on the plot's top edge at y 12, and its title says it is above the
    chart. Without an interval p99, Clip at p99 changes nothing and says so. The
    key under the charts gets one sentence per toggle that is on."""
    charts = drawn(job_html(stalled(p99)), "timeline-charts", search)["children"]
    latency = next(
        c for c in charts if c["attrs"].get("aria-label", "").startswith("Op latency")
    )
    (circle,) = [k for k in latency["children"] if k["tag"] == "circle"]
    attrs = circle["attrs"]
    title = circle["children"][0]["text"]
    assert (attrs["class"], title, round(float(attrs["cy"]), 2)) == dot
    assert charts[-1]["text"].endswith(said)


def resolved(html: str, classes: list[str]) -> dict[str, str]:
    """Return the fill and stroke that the class rules of page `html` give an element
    of `classes`: of the rules whose selector is a run of classes the element has,
    the one with more classes wins, then the later one, as the CSS cascade orders
    them."""
    css = "".join(re.findall(r"<style>(.*?)</style>", html, re.DOTALL))
    found: list[tuple[int, int, str, str]] = []
    for at, (selectors, body) in enumerate(re.findall(r"([^{}]+)\{([^{}]*)\}", css)):
        for selector in selectors.split(","):
            names = selector.strip().split(".")
            if names[0] or not set(names[1:]) <= set(classes):
                continue
            for decl in body.split(";"):
                prop, _, value = decl.partition(":")
                if prop.strip() in ("fill", "stroke"):
                    found.append((len(names) - 1, at, prop.strip(), value.strip()))
    return {prop: value for _, _, prop, value in sorted(found)}


@needs_node
def test_clip_draws_a_clipped_error_as_a_red_ring() -> None:
    """With Clip at p99, a slow op that raised EIO sits hollow on the top edge, as
    the others do. The page's rules give that dot the surface fill and the error
    color as its stroke, so it shows as a red ring. Without the rule for the pair,
    `.crit` alone would fill it solid and give it no stroke."""
    html = job_html(stalled(errno="EIO"))
    charts = drawn(html, "timeline-charts", "?clip=p99")["children"]
    latency = next(
        c for c in charts if c["attrs"].get("aria-label", "").startswith("Op latency")
    )
    (circle,) = [k for k in latency["children"] if k["tag"] == "circle"]
    classes = circle["attrs"]["class"].split()
    assert (
        classes,
        circle["children"][0]["text"],
        float(circle["attrs"]["cy"]),
        resolved(html, classes),
    ) == (
        ["hollow", "crit"],
        "slow op on rank 0: 702 µs, EIO, above the top of the chart",
        12.0,
        {"fill": "var(--surface)", "stroke": "var(--crit)"},
    )


def ten_sizes() -> ExplorerRun:
    """Return a run of `data.write` at ten block sizes, 4 KiB to 2 MiB, each at 1 and
    2 ranks, so its sweep along ranks has ten lines."""
    sizes = [(4096 << k, ranks) for k in range(10) for ranks in (1, 2)]
    return explore(*[write(h, r, 1, b) for h, (b, r) in enumerate(sizes)])


EIGHT_LINES = ["line l1", "line l2", "line l3"] * 2 + ["line l1", "line l2"]
"""The classes of the first eight lines: three colors, cycled once per shape."""
EIGHT_SHAPES = ["circle"] * 3 + ["rect"] * 3 + ["polygon"] * 2
"""The tags of the first eight lines' marks: circle, square, then triangle."""


@needs_node
def test_sweep_draws_eight_lines_and_counts_the_others() -> None:
    """Of ten lines, the sweep draws the first eight, each in its own color and
    shape pair, with two marks a line, keys each with a swatch of its mark, and
    counts the other two in a note. Every point has one repeat, so its marks are
    hollow."""
    svg, legend, note = drawn(render_run([ten_sizes()]), "sweep-chart")["children"]
    kids = svg["children"]
    marks = [
        (k["tag"], k["attrs"]["class"])
        for k in kids
        if k["children"] and k["tag"] != "text"
    ]
    swatches = [k["children"][0]["children"][0] for k in legend["children"]]
    assert {
        "lines": [k["attrs"]["class"] for k in kids if k["tag"] == "polyline"],
        "marks": marks,
        "swatches": [(m["tag"], m["attrs"]["class"]) for m in swatches],
        "note": note["text"],
    } == {
        "lines": EIGHT_LINES,
        "marks": [
            (tag, f"hollow {cls[5:]}")
            for tag, cls in zip(EIGHT_SHAPES, EIGHT_LINES, strict=True)
            for _ in range(2)
        ],
        "swatches": [
            (tag, f"mark s{cls[-1]}")
            for tag, cls in zip(EIGHT_SHAPES, EIGHT_LINES, strict=True)
        ],
        "note": "Showing 8 of 10 series. Pick values with the chips to see the others.",
    }


@needs_node
def test_cdf_draws_the_first_eight_points_and_counts_the_others() -> None:
    """At 1 rank the ten block sizes give ten points. The CDF draws the first
    eight step lines, each with its mark at its p50 step, at a share of 0.5, which
    the chart draws at y 180 - 168 * 0.5 = 96. The table keys each row with a
    swatch, and the note counts the other two."""
    html = render_run([ten_sizes()])
    svg = drawn(html, "cdf-chart", "?f.ranks=1")["children"][0]
    kids = svg["children"]
    table = drawn(html, "cdf-table", "?f.ranks=1")["children"][0]
    keys = [
        row["children"][0]["children"][0]["children"][0]
        for row in table["children"][1:]
    ]
    marks = [k for k in kids if k["tag"] in ("circle", "rect", "polygon")]
    assert {
        "lines": [k["attrs"]["class"] for k in kids if k["tag"] == "polyline"],
        "marks": [(k["tag"], k["attrs"]["class"]) for k in marks],
        "keys": [(k["tag"], k["attrs"]["class"]) for k in keys],
        "note": drawn(html, "cdf-note", "?f.ranks=1")["text"],
    } == {
        "lines": EIGHT_LINES,
        "marks": [
            (tag, f"mark s{cls[-1]}")
            for tag, cls in zip(EIGHT_SHAPES, EIGHT_LINES, strict=True)
        ],
        "keys": [
            (tag, f"mark s{cls[-1]}")
            for tag, cls in zip(EIGHT_SHAPES, EIGHT_LINES, strict=True)
        ],
        "note": "Showing the first 8 of 10 points; filter to see the others.",
    }
    assert {k["attrs"].get("cy") for k in marks if k["tag"] == "circle"} == {"96"}


@pytest.mark.parametrize(
    ("client_span", "node_span", "rate"),
    [
        (3 * 10**9, None, "10.0 calls/s"),
        (None, 3 * 10**9, "10.0 calls/s"),
        (None, None, "15.0 calls/s"),
    ],
    ids=["over-readings", "older-record-over-node-readings", "older-record-as-kept"],
)
def test_listing_call_rates_cover_the_window_of_their_calls(
    client_span: int | None, node_span: int | None, rate: str
) -> None:
    """A paced `metadata.list` phase of 2 s whose client readings, 3 s apart,
    counted 30 READDIRPLUS calls on node 0 gives 10 calls/s for the op and for
    `md_ops_per_s`, over the readings' window, not 15 over the phase's wall. A
    record without the client entry's `interval_ns` takes its node readings'
    window, and one without either keeps the rate it holds."""
    calls = NfsCalls(
        ops=30,
        bytes_sent=0,
        bytes_recv=30 * 4096,
        rtt_sum_ns=0,
        execute_sum_ns=0,
        errors=0,
    )
    client = ClientCounters(
        node=0,
        op_class="metadata",
        rpc_ops=30,
        calls={"READDIRPLUS": calls},
        per_call={"READDIRPLUS": listing(15, 20, 4096, 0, 0)},
        interval_ns=client_span,
    )
    node = NodeCounters(
        node=0, cpu_busy_pct=None, net=None, mem_used_bytes=None, interval_ns=node_span
    )
    record = paced(0, 2 * 10**9, 10, (5, 9), 30)
    [phase] = record.phases
    scans = (
        phase.scans.model_copy(update={"md_ops_per_s": 15.0}) if phase.scans else None
    )
    record = record.model_copy(
        update={
            "phases": [
                phase.model_copy(
                    update={"client": [client], "node_counters": [node], "scans": scans}
                )
            ]
        }
    )
    (run,) = build_explorer(build_summary([record]), {"../recs/p0.json": record})
    detail = first_detail(run)
    assert detail.scans is not None and detail.scan_calls is not None
    assert (detail.scans.md_ops_per_s, [c.calls_per_s for c in detail.scan_calls]) == (
        rate,
        [rate],
    )


def test_listing_metadata_rate_needs_every_node() -> None:
    """A paced `metadata.list` phase on nodes 0 and 1 whose node 1 counters fell
    between the readings keeps the record's `md_ops_per_s`, None, and shows `-`,
    not the 10 calls/s of node 0 alone. Node 0's listing calls keep their rate."""
    calls = NfsCalls(
        ops=30,
        bytes_sent=0,
        bytes_recv=30 * 4096,
        rtt_sum_ns=0,
        execute_sum_ns=0,
        errors=0,
    )
    counted = ClientCounters(
        node=0,
        op_class="metadata",
        rpc_ops=30,
        calls={"READDIRPLUS": calls},
        per_call={"READDIRPLUS": listing(10, 20, 4096, 0, 0)},
        interval_ns=3 * 10**9,
    )
    record = paced(0, 2 * 10**9, 10, (5, 9), 30)
    [phase] = record.phases
    assert phase.scans is not None
    scans = phase.scans.model_copy(update={"md_ops_per_s": None})
    client = [counted, ClientCounters(node=1, interval_ns=3 * 10**9)]
    update = {"client": client, "scans": scans}
    record = record.model_copy(update={"phases": [phase.model_copy(update=update)]})
    (run,) = build_explorer(build_summary([record]), {"../recs/p0.json": record})
    detail = first_detail(run)
    assert detail.scans is not None and detail.scan_calls is not None
    assert (detail.scans.md_ops_per_s, [c.calls_per_s for c in detail.scan_calls]) == (
        "-",
        ["10.0 calls/s"],
    )


@needs_node
def test_hazard_lines_follow_benchmark_answers() -> None:
    """A benchmark's hazard lines come after its answer line and its POSIX check
    lines, which coord.append's unpromised append_atomic violations give in place
    of an answer line, and before the lines of its failed runs, and the page
    lists the run's target hazard lines after every benchmark's lines."""
    failed = make_record(
        make_phase([(0, 10**8, 0, 10)], name="append"),
        scenario="coord.append",
        started_at=T0 + timedelta(minutes=9),
        path="/mnt/nfs_a",
        fs_type="nfs4",
        status="failed",
        error=ErrorInfo(kind=ErrorKind.IO_ERROR, message="EIO", rank=0),
    )
    records = [*hazards.nfs_a(), failed]
    labels = {"nfs4:/mnt/nfs_a": "nfs_a"}
    (run,) = build_explorer(
        build_summary(records, labels=labels),
        {f"r{i}.json": r for i, r in enumerate(records)},
    )
    view = run_view(run)
    append = next(b for b in view.benchmarks if b.name == "coord.append")
    assert [a.split(":")[0] for a in append.answers] == [
        "coord.append",
        "coord.append ranks=2 append hazards on nfs_a",
        "coord.append",
    ]
    assert append.answers[0].startswith("coord.append: violated, not promised: ")
    assert (
        append.answers[2]
        == "coord.append: 1 of 1 repeats failed (io_error) at 1r·1n: EIO"
    )
    target = (
        "hazards on nfs_a: 0 promised violations; unpromised: lost 50 of 100 "
        "appends in coord.append at 2r·2n, lock wait max 11.0 s in coord.lock at "
        "3r·1n, 6 of 8 first stat polls stale (delay p50 at most 3.02 s) in "
        "swarm.board at 2r·1n"
    )
    assert view.hazard_lines == [target]
    items = drawn(render_run([run]), "answer-list")["children"]
    texts = [li["text"] or li["children"][0]["text"] for li in items]
    assert texts == [a for b in view.benchmarks for a in b.answers] + [target]


SHARED, LOCAL = "nfs4:/mnt/shared", "xfs:/tmp"
HELD_64 = (
    "closed-loop synthetic step · think 0 · 1,000 files · 16 MiB · private · "
    "peer reads 0 · 1 rank/node · effective CPUs 64"
)
CAPACITY_LINES = [
    (
        f"difference of {SHARED} from node-local control {LOCAL} (xfs) at the same "
        "agents per node, step p50: +18.3 ms at 1, +31.8 ms at 128 agents/node; "
        "92.3% of the step at 1, 85% at 128 (closed loop, think 0); node-local "
        f"control {LOCAL} fails the slowdown rule from 128 agents/node, so the "
        "difference may be smaller than against a control that kept pace there"
    ),
    (
        f"difference of {SHARED} from node-local control {LOCAL} (xfs) at the same "
        "agents per node, step p99: +78.6 ms at 1, -122 ms at 128 agents/node; "
        f"node-local control {LOCAL} p99 grew past 2x its level 1 p99 from 128 "
        "agents/node (62.4x at 128)"
    ),
    f"held on {SHARED}: {HELD_64}",
    f"held on {LOCAL}: {HELD_64}",
    (
        f"slowdown rule: agents per node on {SHARED}: at least 128 agents/node (highest "
        "level tested; 256 not run) at 64 CPUs per rank; levels 1 pass (efficiency "
        "1, p99 ratio 1, slowest ratio n/a: 1 agent, effective_cpus 64); 128 pass "
        "(efficiency 1, p99 ratio 0.643, slowest ratio 1, effective_cpus 64)"
    ),
    (
        f"slowdown rule: agents per node on {LOCAL}: between 1 and 128 agents/node (2 "
        "to 64 not run) at 64 CPUs per rank; levels 1 pass (efficiency 1, p99 ratio "
        "1, slowest ratio n/a: 1 agent, effective_cpus 64); 128 fail (efficiency "
        "0.156, p99 ratio 62.4, slowest ratio 1, effective_cpus 64)"
    ),
]
"""The capacity lines of an NFS sweep at 1 and 128 agents per node beside its
xfs control, `Runs.shared(1, 128)` and `Runs.local(1, 128)`."""


def test_agent_answer_order() -> None:
    """An `agent.session` benchmark's answers start with the difference from
    node-local at the same density, then the held line of each target, then the slowdown
    rule of each sweep, before its per-target clauses."""
    runs = Runs()
    found = runs.shared(1, 128) + runs.local(1, 128)
    (run,) = build_explorer(summary(found), {f"{r.run_id}.json": r for r, _ in found})
    (bench,) = run_view(run).benchmarks
    assert bench.answers[:6] == [f"agent.session: {line}" for line in CAPACITY_LINES]
    assert [a.split(":")[1] for a in bench.answers[6:]] == [
        " target nfs4",
        " target xfs",
    ]


def test_held_line_once_per_target() -> None:
    """Two episodes on one target are two sweeps with one held line, which the
    answers state once."""
    runs = Runs()
    found = [
        runs.episodes(SHARED, n, [(20_000_000, 30_000_000, 6000 * n)] * 2, 7000)
        for n in (1, 2)
        for _ in range(3)
    ]
    s = summary(found)
    assert [a.phase for a in s.agent_scaling] == ["steady-0", "steady-1"]
    (run,) = build_explorer(s, {f"{r.run_id}.json": r for r, _ in found})
    (bench,) = run_view(run).benchmarks
    held = [a for a in bench.answers if a.startswith("agent.session: held on ")]
    assert held == [f"agent.session: held on {SHARED}: {HELD_64}"]
