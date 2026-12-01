# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The graphs page's compare drawer: the budgeted CDFs and intervals that
`drawer_data` embeds for headline cells only, the cohort, bucket width, and slow
op labels of its specs, the TIME exclusion of `checkpoint.*` and `workflow.*`,
and, under node, pinning by shift-click and `p`, the 3-pin cap, and the overlays
the drawer draws."""

import json
from datetime import timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
from support.catalog_fixtures import (
    MIB,
    SECOND,
    data,
    graphs_report,
    identity_records,
    mixed_fio,
    rec,
    repeats,
    report,
)
from support.node import needs_node
from support.records import (
    fio_open_cdf_repeats,
    fio_top_bin_doc,
    make_phase,
    make_record,
    make_run_id,
)
from test_graphs_page import dom, text, walk

from prism_bench.dashboard.chart_rules import rate_time_spec
from prism_bench.dashboard.drawer_data import budget_intervals, value_repeat
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.record import IntervalRecord, PhaseRecord, RunRecord, SlowOpRecord
from prism_bench.scenarios import load_scenario
from prism_bench.stats import SCHEME_BITS, bucket_of, budget_cdf, histogram_quantile
from prism_bench.summary import build_summary

MS = 10**6
TENTH = SECOND // 10
FIO = Path(__file__).resolve().parents[1] / "fixtures/records/fio-mixed.json"
SERIES_KEYS = {
    "system",
    "population",
    "population_key",
    "op_size",
    "cdf",
    "pooled",
    "rate",
    "latency_p50",
    "latency_p99",
    "slow",
    "cdf_note",
    "time_note",
    "classes",
}


def timed(r: RunRecord, p99_gap: int | None = None) -> RunRecord:
    """`r` with 100 ms intervals over its phase's wall that split its ops and bytes
    evenly by time, the p99 of interval `p99_gap` null, and two slow ops at 0.3 s
    and 0.8 s."""
    phase = r.phases[0]
    n = -(-phase.wall_ns // TENTH)
    each = phase.ops * TENTH // phase.wall_ns
    each_b = phase.bytes * TENTH // phase.wall_ns
    p99: list[int | None] = [2 * MS] * n
    if p99_gap is not None:
        p99[p99_gap] = None
    intervals = IntervalRecord(
        width_ns=TENTH,
        ops=[each] * (n - 1) + [phase.ops - each * (n - 1)],
        bytes=[each_b] * (n - 1) + [phase.bytes - each_b * (n - 1)],
        errors={},
        latency_p50_ns=[MS] * n,
        latency_p99_ns=p99,
    )
    slow = [
        SlowOpRecord(
            rank=0,
            op_index=i,
            latency_ns=ns,
            started_at=phase.started_at + timedelta(seconds=at),
            path=None,
            errno=None,
        )
        for i, (at, ns) in enumerate(((0.3, 9 * MS), (0.8, 12 * MS)))
    ]
    done = phase.model_copy(update={"intervals": intervals, "slow_ops": slow})
    return r.model_copy(update={"phases": [done]})


def system(scale: int) -> list[RunRecord]:
    """metadata.create with `fsync_dir` false at repeat p50s of 4, 6, and 5 ms over
    `scale`, the 5 ms repeat's phase 1.25 s long, and true at 5 ms; one
    checkpoint.dcp_save, one workflow.tar, and one short workflow.python_import, all
    at 2r·2n."""
    out = []
    for fsync in (False, True):
        shapes = (
            ((1200, 300), (1200, 200), (1250, 250)) if not fsync else ((1250, 250),) * 3
        )
        for ms, ops in shapes:
            r = rec(
                "metadata.create",
                "create",
                2,
                2,
                ops * scale,
                duration_ns=ms * MS,
                params={"fsync_dir": fsync},
            )
            out.append(timed(r, p99_gap=5))
    out += [
        timed(rec("checkpoint.dcp_save", "save", 2, 2, 5, params={"device": "cpu"})),
        timed(rec("workflow.tar", "tar", 2, 2, 5)),
        short_import(),
    ]
    return out


def short_import() -> RunRecord:
    """workflow.python_import whose slowest op takes 68,859,890 ns, under one
    100 ms bucket."""
    r = timed(rec("workflow.python_import", "import", 2, 2, 5))
    phase = r.phases[0]
    latency = phase.latency.model_copy(update={"max_ns": 68_859_890})
    return r.model_copy(
        update={"phases": [phase.model_copy(update={"latency": latency})]}
    )


def graphs(out: Path) -> tuple[str, dict[str, Any]]:
    html = (out / "explorer" / "graphs.html").read_text()
    data = html.split('id="graphs-view">', 1)[1].split("</script>", 1)[0]
    return html, json.loads(data)


@pytest.fixture(scope="module")
def page(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, dict[str, Any]]:
    return graphs(
        graphs_report(tmp_path_factory.mktemp("drawer"), a=system(1), b=system(2))
    )


@pytest.fixture(scope="module")
def fio_page(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, dict[str, Any]]:
    """fio-mixed.json's `read-and-write-80` phase, with read and write directions."""
    record = RunRecord.model_validate_json(FIO.read_text())
    return graphs(graphs_report(tmp_path_factory.mktemp("fio"), a=[record]))


def head(
    view: dict[str, Any], benchmark: str, sys: str, *, place: str = "2r·2n"
) -> str:
    """The pin of `sys`'s cell in `benchmark`'s scoreboard row
    at `place`, 2r·2n by default."""
    (row,) = [
        r for r in view["overview"]["boards"][place] if r["benchmark"] == benchmark
    ]
    (key,) = [c["pin"] for c in row["cells"] if c["system"] == sys]
    return str(key)


def other(view: dict[str, Any], sys: str) -> str:
    """The key of the metadata.create cell of `sys` with `fsync_dir` true."""
    (key,) = [
        k
        for k, t in view["pins"].items()
        if t["system"] == sys and "fsync_dir=true" in t["label"]
    ]
    return str(key)


def test_rule_31_rate_over_time_uses_recorded_full_intervals(
    page: tuple[str, dict[str, Any]],
) -> None:
    """The median repeat's 1.25 s phase of 500 ops has 13 intervals of 100 ms;
    the last, 50 ms long, is left out, so 12 points at 0.1 s steps of 40 ops per
    100 ms."""
    _, view = page
    rate = view["series_data"][head(view, "metadata.create", "a")]["rate"]
    assert rate["type"] == "time"
    assert rate["x"] == {
        "param": "elapsed_s",
        "title": "seconds since phase start (100 ms buckets)",
    }
    assert [x for x, _ in rate["points"]] == pytest.approx(
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
    )
    assert {y for _, y in rate["points"]} == {400.0}
    assert rate["unit"] == "creates/s"


@pytest.mark.parametrize(
    "benchmark", ["checkpoint.dcp_save", "workflow.tar", "workflow.python_import"]
)
def test_rule_31_time_note_states_the_disabled_policy(
    page: tuple[str, dict[str, Any]], benchmark: str
) -> None:
    """The drawer says the benchmark disables TIME, never that an op outlasts a
    bucket: the short import's slowest op, 68.9 ms, fits one 100 ms bucket."""
    _, view = page
    got = view["series_data"][head(view, benchmark, "a")]
    assert (got["rate"], got["latency_p50"], got["latency_p99"]) == (None, None, None)
    assert got["time_note"] == (
        f"Rate and latency over time are not drawn: TIME is disabled for "
        f"{benchmark}, as for every checkpoint and workflow benchmark"
    )
    assert "bucket" not in got["time_note"]


def test_rule_31_time_note_comes_before_missing_intervals(tmp_path: Path) -> None:
    """A workflow record without intervals still says TIME is disabled."""
    _, view = graphs(
        graphs_report(tmp_path, a=repeats(3, "workflow.tar", "tar", 2, 2, 5))
    )
    (got,) = view["series_data"].values()
    assert got["time_note"] == (
        "Rate and latency over time are not drawn: TIME is disabled for "
        "workflow.tar, as for every checkpoint and workflow benchmark"
    )


def test_slow_ops_are_the_recorded_ones(page: tuple[str, dict[str, Any]]) -> None:
    _, view = page
    slow = view["series_data"][head(view, "metadata.create", "b")]["slow"]
    assert slow["title"] == "Recorded slow operations"
    assert slow["caption"] == "The slowest ops the record kept, not every request."
    assert slow["points"] == [[0.3, 9 * MS], [0.8, 12 * MS]]


def slow_figure(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The contents of the drawer's Recorded slow operations figure."""
    (fig,) = [
        n
        for n in nodes
        if n["tag"] == "figure"
        and any(
            k["tag"] == "h4" and text(k) == "Recorded slow operations" for k in walk(n)
        )
    ]
    return list(walk(fig))


def _recorded_slow_ops(
    benchmark: str,
    phase: PhaseRecord,
    samples: list[tuple[int, int, int, str | None]],
) -> RunRecord:
    slow_ops = [
        SlowOpRecord(
            rank=rank,
            op_index=index,
            latency_ns=ns,
            started_at=phase.started_at,
            path=None,
            errno=errno,
        )
        for rank, index, ns, errno in samples
    ]
    return make_record(
        phase.model_copy(update={"slow_ops": slow_ops}), scenario=benchmark
    ).model_copy(update={"workload": load_scenario(benchmark).workload})


def claim_and_stat_slow_ops() -> tuple[RunRecord, RunRecord]:
    """Build a claim with three losses and six wins and a stat with one ENOENT
    and one success."""
    claim = _recorded_slow_ops(
        "coord.claim",
        make_phase(
            [(r // 2, 30 * 10**9, 0, ops) for r, ops in enumerate((3, 2, 1, 0))],
            name="claim",
        ),
        [
            (2, 5, 2_250_000_000, "ENOENT"),
            (0, 1, 1_000_000_000, None),
            (1, 7, 900_000_000, "ENOENT"),
            (2, 0, 500_000_000, None),
            (1, 2, 400_000_000, None),
            (0, 3, 300_000_000, None),
            (1, 4, 200_000_000, None),
            (0, 6, 100_000_000, None),
            (0, 8, 50_000_000, "ENOENT"),
        ],
    )
    stat = _recorded_slow_ops(
        "metadata.stat",
        make_phase([(0, 10**9, 0, 100)] * 2, name="stat"),
        [(0, 0, 9_000_000, "ENOENT"), (1, 0, 5_000_000, None)],
    )
    return claim, stat


def all_lost_claim() -> RunRecord:
    """Build a claim record whose only slow ops are two lost races."""
    return _recorded_slow_ops(
        "coord.claim",
        make_phase(
            [(r // 2, 30 * 10**9, 0, ops) for r, ops in enumerate((2, 1, 1, 0))],
            name="claim",
        ),
        [(2, 5, 2_250_000_000, "ENOENT"), (1, 7, 900_000_000, "ENOENT")],
    )


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "place"),
    [("fio.job", "1r·1n"), ("metadata.mkdir", "2r·1n")],
    ids=["fio", "mkdir"],
)
def test_fio_pin_says_its_record_keeps_no_slow_ops(
    tmp_path: Path, benchmark: str, place: str
) -> None:
    """The fio read and write phase and the two-rank mkdir phase keep no slow ops."""
    record = RunRecord.model_validate(fio_top_bin_doc(top_bin=False))
    html, view = graphs(
        graphs_report(tmp_path, a=[record, rec("metadata.mkdir", "mkdir", 2, 1, 100)])
    )
    fio = view["series_data"][head(view, "fio.job", "a", place="1r·1n")]
    mkdir = view["series_data"][head(view, "metadata.mkdir", "a", place="2r·1n")]
    assert set(fio) == set(mkdir) == SERIES_KEYS
    pin = head(view, benchmark, "a", place=place)
    nodes, _ = drawer(html, f"?drawer=open&pin={pin}")
    fig = slow_figure(nodes)
    notes = [text(n) for n in fig if n["tag"] == "p"]
    if benchmark == "fio.job":
        assert (fio["slow"], notes) == (
            None,
            ["a: fio timed this phase, so its record holds no slow ops"],
        )
    else:
        assert mkdir["slow"]["title"] == "Recorded slow operations"
        assert mkdir["slow"]["points"] == []
        assert notes == [
            "The slowest ops the record kept, not every request.",
            "No slow ops in these records.",
        ]


@needs_node
@pytest.mark.parametrize(
    ("case", "place", "points", "latencies", "notes", "extra_keys"),
    [
        (
            "claim",
            "4r·2n",
            [
                [0.0, 1_000_000_000],
                [0.0, 500_000_000],
                [0.0, 400_000_000],
                [0.0, 300_000_000],
                [0.0, 200_000_000],
                [0.0, 100_000_000],
            ],
            [
                "1 s at 0 s",
                "500 ms at 0 s",
                "400 ms at 0 s",
                "300 ms at 0 s",
                "200 ms at 0 s",
                "100 ms at 0 s",
            ],
            [
                "The slowest ops the record kept, not every request.",
                "a: 3 lost races left out, since a lost rename is not an op",
            ],
            {"slow_note"},
        ),
        (
            "stat",
            "2r·1n",
            [[0.0, 9_000_000], [0.0, 5_000_000]],
            ["9 ms at 0 s", "5 ms at 0 s"],
            ["The slowest ops the record kept, not every request."],
            set(),
        ),
        (
            "claim-all-lost",
            "4r·2n",
            [],
            [],
            [
                "The slowest ops the record kept, not every request.",
                "a: 2 lost races left out, since a lost rename is not an op",
            ],
            {"slow_note"},
        ),
    ],
    ids=["claim", "stat", "claim-all-lost"],
)
def test_drawer_leaves_out_lost_races(
    tmp_path: Path,
    case: str,
    place: str,
    points: list[list[float]],
    latencies: list[str],
    notes: list[str],
    extra_keys: set[str],
) -> None:
    """The drawer explains lost races in both claim records and keeps stat ENOENT."""
    records = (
        [all_lost_claim()]
        if case == "claim-all-lost"
        else list(claim_and_stat_slow_ops())
    )
    benchmark = "metadata.stat" if case == "stat" else "coord.claim"
    html, view = graphs(graphs_report(tmp_path, a=records))
    pin = head(view, benchmark, "a", place=place)
    series = view["series_data"][pin]
    nodes, _ = drawer(html, f"?drawer=open&pin={pin}")
    fig = slow_figure(nodes)
    marks = [text(n).rsplit(": ", 1)[-1] for n in fig if n["tag"] == "title"]
    assert (series["slow"]["points"], marks) == (points, latencies)
    assert [text(n) for n in fig if n["tag"] == "p"] == notes
    assert set(series) - SERIES_KEYS == extra_keys
    assert series.get("slow_note") == (notes[1] if extra_keys else None)


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "place", "notes"),
    [
        (
            "fio.job",
            "1r·1n",
            [
                "b: fio timed this phase, so its record holds no slow ops",
                "a: fio timed this phase, so its record holds no slow ops",
            ],
        ),
        (
            "coord.claim",
            "4r·2n",
            [
                "The slowest ops the record kept, not every request.",
                "b: 3 lost races left out, since a lost rename is not an op",
                "a: 2 lost races left out, since a lost rename is not an op",
            ],
        ),
    ],
    ids=["fio", "claim"],
)
def test_drawer_lists_slow_op_notes_in_pin_order(
    tmp_path: Path, benchmark: str, place: str, notes: list[str]
) -> None:
    """The slow operations figure lists a note for each pin in pin order, here b's
    pin before a's, which is not the order of the system names."""
    if benchmark == "fio.job":
        first = second = RunRecord.model_validate(fio_top_bin_doc(top_bin=False))
    else:
        first = all_lost_claim()
        second, _ = claim_and_stat_slow_ops()
    second = second.model_copy(update={"run_id": make_run_id(benchmark, "slow-pin-b")})
    html, view = graphs(graphs_report(tmp_path, a=[first], b=[second]))
    pin_a = head(view, benchmark, "a", place=place)
    pin_b = head(view, benchmark, "b", place=place)
    nodes, _ = drawer(html, f"?drawer=open&pin={pin_b}&pin={pin_a}")
    assert [text(n) for n in slow_figure(nodes) if n["tag"] == "p"] == notes


@needs_node
def test_drawer_and_facts_link_open_the_repeat_behind_the_value(
    tmp_path: Path,
) -> None:
    """The cell's value is the lower median of its two repeats' rates, 333
    creates/s of the repeat whose 2 ranks make 200 ops each in 1.2 s, not 500 of
    the repeat of 300 ops a rank, though that one's p50 of 4 ms is the lower
    median p50. The drawer's CDF counts the 400 ops of the 333 creates/s repeat,
    the pool sums both repeats, and the facts link names its record and phase."""
    slow, fast = (
        rec(
            "metadata.create",
            "create",
            2,
            2,
            ops,
            duration_ns=1200 * MS,
            params={"fsync_dir": False},
        )
        for ops in (200, 300)
    )
    slow = slow.model_copy(
        update={"run_id": "metadata.create-20261001T120000Z-00000000"}
    )
    html, view = graphs(graphs_report(tmp_path, a=[fast, slow]))
    key = head(view, "metadata.create", "a")
    got = view["series_data"][key]
    assert (got["cdf"]["title"], got["cdf"]["points"][-1][1]) == (
        "Latency CDF · median repeat",
        400,
    )
    assert (got["pooled"]["title"], got["pooled"]["points"][-1][1]) == (
        "Latency CDF · pooled 2 repeats",
        1000,
    )
    query = parse_qs(urlsplit(view["pins"][key]["facts"]).query)
    assert (query["rid"], query["ph"]) == ([slow.run_id], ["0"])
    nodes, _ = drawer(html, f"?drawer=open&pin={key}")
    [link] = [n for n in nodes if n["tag"] == "a" and text(n) == "job page"]
    assert link["attrs"]["href"] == (
        "job.html?rid=metadata.create-20261001T120000Z-00000000&ph=0"
    )


def test_cell_without_a_value_opens_its_median_rate_repeat(tmp_path: Path) -> None:
    """coord.claim reads its p99, which needs 100 ops a repeat, so a cell of two
    repeats of 40 claims has no value. Its drawer and facts link take the repeat
    whose rate is the cell's lower median, 20 claims/s of the repeat that took
    2 s, not the first repeat, which took 1 s."""
    fast, slow = (
        rec("coord.claim", "claim", 2, 2, 20, duration_ns=s * SECOND) for s in (1, 2)
    )
    slow = slow.model_copy(update={"run_id": "coord.claim-20261001T120000Z-00000000"})
    _, view = graphs(graphs_report(tmp_path, a=[fast, slow]))
    key = head(view, "coord.claim", "a")
    assert view["series_data"][key]["cdf"]["title"] == "Latency CDF · median repeat"
    query = parse_qs(urlsplit(view["pins"][key]["facts"]).query)
    assert query["rid"] == [slow.run_id]


@pytest.mark.parametrize(
    ("benchmark", "metric", "median_ms", "repeat_number"),
    [
        ("agent.session", "latency_max_ns", 80, 3),
        ("agent.tools", "latency_p50_ns", 5, 2),
    ],
)
def test_agent_cell_picks_its_cell_metric_repeat(
    benchmark: str, metric: str, median_ms: int, repeat_number: int
) -> None:
    """The three repeats have (rate in ops/s, p50 in ms, max in ms) of
    (100, 10, 100), (50, 5, 60), and (150, 2, 80). Repeat 1 holds the median
    rate, repeat 2 the median p50, and repeat 3 the median max.
    """
    records = [
        make_record(
            make_phase(
                [(0, ops * p50_ms * MS, 0, ops), (0, max_ms * MS, 0, 1)],
                name="steady",
            ),
            scenario=benchmark,
            run_id=f"{benchmark}-20261001T120000Z-{i:08x}",
        )
        for i, (ops, p50_ms, max_ms) in enumerate(
            ((9, 10, 100), (2, 5, 60), (11, 2, 80)), start=1
        )
    ]
    (run,) = build_explorer(
        build_summary(records), {f"{r.run_id}.json": r for r in records}
    )
    (cell,) = run.cells
    picked = cell.repeats[value_repeat(cell)].summary
    assert (picked.run_id, getattr(picked, metric)) == (
        f"{benchmark}-20261001T120000Z-{repeat_number:08x}",
        median_ms * MS,
    )
    rate = cell.summary.ops_per_s
    assert rate is not None
    assert rate.median == cell.repeats[0].summary.ops_per_s == 100


def test_each_direction_of_a_mixed_fio_section_picks_its_own_repeat() -> None:
    """The one-second repeats read at 10, 30, and 20 MiB/s and write at 30,
    20, and 10 MiB/s, with 64 KiB requests. Repeat 3 holds the read median
    of 20 MiB/s and repeat 2 holds the write median of 20 MiB/s.
    """
    record = RunRecord.model_validate_json(FIO.read_text())
    (phase,) = record.phases
    (rank,) = phase.per_rank
    assert phase.wall_ns == SECOND
    assert phase.directions is not None
    wall_upper_ns = phase.wall_ns + phase.skew_bound_ns
    records = []
    for i, (read, write) in enumerate(((10, 30), (30, 20), (20, 10)), start=1):
        speeds = {"read": read, "write": write}
        directions = {}
        for direction, original in phase.directions.items():
            nbytes = speeds[direction] * MIB
            ops = nbytes // (64 * 1024)
            directions[direction] = original.model_copy(
                update={
                    "bytes": nbytes,
                    "ops": ops,
                    "throughput_bps": float(nbytes),
                    "ops_per_s": float(ops),
                    "latency": original.latency.model_copy(update={"n": ops}),
                }
            )
        nbytes = sum(d.bytes for d in directions.values())
        ops = sum(d.ops for d in directions.values())
        totals = {"bytes": nbytes, "ops": ops}
        measured = phase.model_copy(
            update={
                **totals,
                "directions": directions,
                "throughput_bps": float(nbytes),
                "throughput_bps_lower": nbytes * SECOND / wall_upper_ns,
                "ops_per_s": float(ops),
                "latency": phase.latency.model_copy(update={"n": ops}),
                "bytes_per_s": (nbytes,),
                "per_rank": [rank.model_copy(update=totals)],
            }
        )
        records.append(
            record.model_copy(
                update={
                    "run_id": f"fio.job-20260928T120000Z-{i:08x}",
                    "job_id": None,
                    "phases": [measured],
                }
            )
        )
    (run,) = build_explorer(
        build_summary(records), {f"{r.run_id}.json": r for r in records}
    )
    assert {
        cell.summary.direction: cell.repeats[value_repeat(cell)].summary.run_id
        for cell in run.cells
        if cell.summary.direction in {"read", "write"}
    } == {
        "read": "fio.job-20260928T120000Z-00000003",
        "write": "fio.job-20260928T120000Z-00000002",
    }


def test_latency_over_time_keeps_null_intervals(
    page: tuple[str, dict[str, Any]],
) -> None:
    _, view = page
    got = view["series_data"][head(view, "metadata.create", "a")]["latency_p99"]
    assert got["title"] == "Latency p99 over time · linear from 0"
    assert got["points"][4:7] == [[0.5, 2 * MS], [0.6, None], [0.7, 2 * MS]]


def test_budget_cdf_keeps_64_buckets_the_top_and_the_count() -> None:
    """500 buckets of 3 ops each, from bucket 600 up, give one step per 1/64 of
    the 1,500 ops. Bucket 1099 has s = 1099 // 32 - 1 = 33 and m = 1099 - 32 * 33
    = 43, so its top is (44 << 33) - 1 = 377,957,122,047 ns."""
    got = budget_cdf({b: 3 for b in range(600, 1100)})
    assert len(got) <= 64
    assert got[-1] == (377_957_122_047, 1500)
    assert [n for _, n in got] == sorted(n for _, n in got)


def test_budget_cdf_keeps_the_tail_quantiles() -> None:
    """10,000 ops: 9,800 in buckets 600 to 639, then 10 in each of buckets 700
    to 719. The nearest ranks of p99 (9,900) and p99.9 (9,990) fall in buckets
    709 and 718, whose tops are (38 << 21) - 1 and (47 << 21) - 1 ns; the
    budgeted CDF reads the same tops, with 8 steps in the 2% tail."""
    counts = {b: 245 for b in range(600, 640)} | {b: 10 for b in range(700, 720)}
    got = budget_cdf(counts)

    def read(q: Fraction) -> int:
        return next(top for top, n in got if n >= q * 10_000)

    assert (read(Fraction(99, 100)), read(Fraction(999, 1000))) == (
        79_691_775,
        98_566_143,
    )
    for q in (Fraction(99, 100), Fraction(999, 1000)):
        bounds = histogram_quantile(counts, q)
        assert bounds is not None
        assert read(q) == bounds[1]
    assert len(got) <= 64
    tail = [n for _, n in got if n > 9_800]
    assert tail == [9_900, 9_930, 9_950, 9_960, 9_970, 9_980, 9_990, 10_000]


def test_budget_intervals_merge_by_whole_multiples() -> None:
    """2,000 intervals of 100 ms give 500 points of 400 ms."""
    n = 2000
    record = IntervalRecord(
        width_ns=TENTH,
        ops=list(range(n)),
        bytes=[0] * n,
        errors={},
        latency_p50_ns=[None] * n,
        latency_p99_ns=[MS] * n,
    )
    got = budget_intervals(record, n * TENTH, "ops_per_s")
    assert (got.width_ns, got.merged, len(got.elapsed_s)) == (4 * TENTH, 4, 500)
    assert got.elapsed_s[:2] == pytest.approx([0.4, 0.8])
    assert got.rate[0] == pytest.approx((0 + 1 + 2 + 3) / 0.4)
    assert got.latency_p50_ns[0] is None
    spec = rate_time_spec(got.elapsed_s, got.rate, got.width_ns, "ops/s")
    assert spec.x.title == "seconds since phase start (400 ms buckets)"


@pytest.fixture(scope="module")
def startup(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, dict[str, Any]]:
    """agent.session startup and steady on a and b at 2r·2n. Startup has its
    own card, whose selections rank no system."""
    return graphs(
        graphs_report(
            tmp_path_factory.mktemp("startup"),
            **{
                name: [
                    r
                    for phase in ("startup", "steady")
                    for r in repeats(3, "agent.session", phase, 2, 2, 100 * scale)
                ]
                for name, scale in (("a", 1), ("b", 2))
            },
        )
    )


def startup_pin(view: dict[str, Any]) -> str:
    """The key of a's agent.session startup cell."""
    (key,) = [
        k
        for k, t in view["pins"].items()
        if t["system"] == "a" and "agent.session startup" in t["label"]
    ]
    return str(key)


def test_a_held_value_of_a_row_lead_reaches_the_drawer(
    page: tuple[str, dict[str, Any]],
) -> None:
    """metadata.create's lead holds fsync_dir, so the reader can pick its true
    cells, which the card then compares, and the drawer draws them."""
    _, view = page
    assert other(view, "a") in view["series_data"]


def test_non_headline_pin_links_to_the_compare_page(
    startup: tuple[str, dict[str, Any]],
) -> None:
    _, view = startup
    key = startup_pin(view)
    assert key not in view["series_data"]
    assert view["pins"][key]["link"] == (
        "compare.html?runs=a,b&b=agent.session&p=startup"
    )


def drawer(html: str, search: str, *events: str) -> tuple[list[dict[str, Any]], str]:
    return list(walk(dom(html, search, "drawer", *events))), dom(
        html, search, ":url", *events
    )


def pins_of(url: str) -> list[str]:
    return [kv[4:] for kv in url[1:].split("&") if kv.startswith("pin=")]


@needs_node
def test_shift_click_pins_cells_and_marks_in_the_url(
    page: tuple[str, dict[str, Any]],
) -> None:
    """Two scoreboard cells, then a mark of the Dossier, give three pins that the
    URL keeps in order."""
    html, view = page
    a, b = head(view, "metadata.create", "a"), head(view, "metadata.create", "b")
    nodes, url = drawer(html, "", "shift=0", "shift=1")
    assert pins_of(url) == [a, b]
    assert "drawer=open" in url
    assert "Compare drawer (2 pinned)" in text(nodes[0])
    marks = [
        n["attrs"]["data-pin"]
        for n in walk(dom(html, f"{url}&view=bench&b=metadata.create", "families"))
        if "data-pin" in n["attrs"]
    ]
    i = marks.index(other(view, "a"))
    _, url3 = drawer(html, f"{url}&view=bench&b=metadata.create", f"shift={i}")
    assert pins_of(url3) == [a, b, other(view, "a")]
    _, again = drawer(html, url3, "pkey=0")
    assert pins_of(again) == [b, other(view, "a")]


@needs_node
def test_fourth_pin_replaces_the_oldest(page: tuple[str, dict[str, Any]]) -> None:
    html, view = page
    keys = [head(view, "metadata.create", s) for s in "ab"] + [other(view, "a")]
    search = "?view=bench&b=metadata.create&" + "&".join(f"pin={k}" for k in keys)
    marks = [
        n["attrs"]["data-pin"]
        for n in walk(dom(html, search, "families"))
        if "data-pin" in n["attrs"]
    ]
    i = marks.index(other(view, "b"))
    nodes, url = drawer(html, search, f"shift={i}")
    assert pins_of(url) == [*keys[1:], other(view, "b")]
    assert "Replaced the oldest pin; 3 at most" in [text(n) for n in nodes]


def fio_1m(scale: int, section: str = "seqread-1m", size: int = MIB) -> list[RunRecord]:
    """3 repeats of fio section `section` at 1r·1n, 1,000 `size` requests over
    `scale`."""
    ops = 1000 // scale
    return repeats(
        3, "fio.job", section, 1, 1, ops, nbytes=ops * size, params={"job": "seq"}
    )


@pytest.fixture(scope="module")
def fio_data_page(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[str, dict[str, Any]]:
    """fio's 1 MiB request section at 1r·1n and data.read at 64 KiB, 1 MiB, and
    64 MiB at 2r·2n and 8r·2n, on systems a and b."""
    a = [timed(r) for r in fio_1m(1) + data(1)]
    b = [timed(r) for r in fio_1m(2) + data(2)]
    return graphs(graphs_report(tmp_path_factory.mktemp("fiodata"), a=a, b=b))


def pin_of(view: dict[str, Any], sys: str, label: str) -> str:
    """The key of `sys`'s drawn pin whose label, after the system, is `label`."""
    (key,) = [
        k for k in view["series_data"] if view["pins"][k]["label"] == f"{sys} · {label}"
    ]
    return str(key)


@pytest.mark.parametrize(
    ("benchmark", "cohort", "expected"),
    [
        ("fio.job", "cdf", 16_911_433_728),
        ("fio.job", "pooled", 16_911_433_728),
        ("metadata.create", "cdf", None),
    ],
    ids=["fio-repeat", "fio-pooled", "closed"],
)
def test_drawer_specs_carry_open_floor(
    tmp_path: Path, benchmark: str, cohort: str, expected: int | None
) -> None:
    _, view = graphs(graphs_report(tmp_path, a=fio_open_cdf_repeats(), b=system(1)[:1]))
    [spec] = [
        s[cohort]
        for s in view["series_data"].values()
        if s["population_key"][0] == benchmark and s["population_key"][3] == "all"
    ]
    assert spec["open_floor_ns"] == expected


@pytest.mark.parametrize(
    ("cohort", "expected"),
    [
        ("cdf", [[3_080_191, 992], [17_179_869_183, 1000]]),
        ("pooled", [[3_080_191, 2976], [17_179_869_183, 3000]]),
    ],
)
def test_drawer_cdf_keeps_last_closed_step(
    tmp_path: Path, cohort: str, expected: list[list[int]]
) -> None:
    _, view = graphs(graphs_report(tmp_path, a=fio_open_cdf_repeats(sparse_tail=True)))
    [spec] = [
        s[cohort]
        for s in view["series_data"].values()
        if s["population_key"][3] == "all"
    ]
    assert spec["points"][-2:] == expected


@pytest.mark.parametrize(
    ("cohort", "floor", "points"),
    [
        ("cdf", None, [[1_032_191, 920], [4_128_767, 1000]]),
        ("pooled", 16_911_433_728, [[4_128_767, 2960], [17_179_869_183, 3000]]),
    ],
    ids=["repeat", "pooled"],
)
def test_drawer_cdf_with_closed_and_open_repeats(
    tmp_path: Path, cohort: str, floor: int | None, points: list[list[int]]
) -> None:
    _, view = graphs(graphs_report(tmp_path, a=fio_open_cdf_repeats(closed_repeats=1)))
    [series] = [
        s for s in view["series_data"].values() if s["population_key"][3] == "all"
    ]
    spec = series[cohort]
    assert (spec["open_floor_ns"], spec["points"][-2:]) == (floor, points)


def test_drawer_pooled_cdf_ignores_open_floor_without_histogram(tmp_path: Path) -> None:
    first, *rest = [r.model_dump() for r in fio_open_cdf_repeats()]
    first["phases"][0]["latency"]["histogram"] = None
    for doc in rest:
        doc["phases"][0]["latency"].update(
            min_ns=1_024_000,
            max_ns=1_024_000,
            mean_ns=1_024_000.0,
            p50_ns=1_024_000,
            p90_ns=1_024_000,
            p99_ns=1_024_000,
            p999_ns=1_024_000,
            open_from_ns=None,
            histogram={
                "scheme": "log2-linear-32",
                "counts": {bucket_of(1_024_000, SCHEME_BITS): 1000},
            },
        )
    records = [RunRecord.model_validate(doc) for doc in (first, *rest)]
    _, view = graphs(graphs_report(tmp_path, a=records))
    [spec] = [
        s for s in view["series_data"].values() if s["population_key"][3] == "all"
    ]
    assert spec["pooled"]["open_floor_ns"] is None
    assert spec["pooled"]["points"] == [[1_032_191, 2000]]


FIO_1M = "fio.job seqread-1m · 1r·1n"
READ_64M = "data.read read · file_size=64 MiB · io_mode=direct · {}"


def panels(nodes: list[dict[str, Any]]) -> list[tuple[str, list[list[str]]]]:
    """Each drawer panel's label and, per chart, the class of each line and dot."""

    def marks(fig: dict[str, Any]) -> list[str]:
        return [
            str(k["attrs"]["class"])
            for k in walk(fig)
            if k["tag"] == "polyline"
            or k["attrs"].get("class", "").startswith(("mark s", "hollow l"))
        ]

    return [
        (
            text(next(k for k in walk(n) if k["attrs"].get("class") == "dpop")),
            [marks(f) for f in walk(n) if f["tag"] == "figure"],
        )
        for n in nodes
        if n["attrs"].get("class") == "dpanel"
    ]


def test_fio_pin_names_the_exact_section(tmp_path: Path) -> None:
    """A fio section named `all` appears in its pin label and link just like
    `ordinary`. The card named `read · baseline.fio` also links to its own
    section, `regular`. The placement stays last even when the job name
    contains ` · `."""
    _, view = graphs(
        graphs_report(
            tmp_path,
            a=[
                rec("fio.job", phase, 1, 1, 100, nbytes=6_553_600, params={"job": job})
                for phase, job in (
                    ("all", "pair.fio"),
                    ("ordinary", "pair.fio"),
                    ("regular", "read · baseline.fio"),
                )
            ],
        )
    )
    (bench,) = view["benchmarks"]
    assert {p["id"] for p in bench["parts"]} == {"pair.fio", "read · baseline.fio"}
    links = [
        (pin["label"], parse_qs(urlsplit(pin["link"]).query))
        for pin in view["pins"].values()
    ]
    assert sorted(
        (label, query["p"][0], query.get("f.job")) for label, query in links
    ) == [
        ("a · fio.job all · job=pair.fio · 1r·1n", "all", ["pair.fio"]),
        ("a · fio.job ordinary · job=pair.fio · 1r·1n", "ordinary", ["pair.fio"]),
        (
            "a · fio.job regular · job=read · baseline.fio · 1r·1n",
            "regular",
            ["read · baseline.fio"],
        ),
    ]


@pytest.mark.parametrize(
    ("section", "plain", "plain_stem"),
    [("all", "read", "read"), ("a", "a:read", "a%3Aread")],
)
def test_fio_pins_keep_the_phase_and_open_their_own_part(
    tmp_path: Path, section: str, plain: str, plain_stem: str
) -> None:
    """A mixed fio phase's read pin can read like a plain phase's key.
    Both pins open their own run parts. The ordinary phase keeps its key.
    The key and link for phase `p%h` escape `%` as `%25`."""
    _, view = graphs(
        graphs_report(tmp_path, a=[mixed_fio(section, plain, "ordinary", "p%h")])
    )
    assert {
        key: (row["label"], parse_qs(urlsplit(row["link"]).query)["p"][0])
        for key, row in view["pins"].items()
    } == {
        f"a4b971080402:{section}:read": (
            f"a · fio.job {section} read · 1r·1n",
            f"{section} read",
        ),
        f"a4b971080402:{section}:write": (
            f"a · fio.job {section} write · 1r·1n",
            f"{section} write",
        ),
        f"a4b971080402:{plain_stem}": (f"a · fio.job {plain} · 1r·1n", plain),
        "a4b971080402:ordinary": ("a · fio.job ordinary · 1r·1n", "ordinary"),
        "a4b971080402:p%25h": ("a · fio.job p%h · 1r·1n", "p%25h"),
    }


@needs_node
def test_drawer_keeps_distinct_fio_populations_with_the_same_caption(
    tmp_path: Path,
) -> None:
    """The read direction of one fio section and a plain section have the same
    population caption. Each gets its own panel, as does an ordinary section."""
    html, view = graphs(
        graphs_report(
            tmp_path,
            a=[mixed_fio("x")],
            b=[mixed_fio(None, "x read", job="plain", run_id="plain")],
            c=[mixed_fio(None, "regular", job="fast", run_id="regular")],
        )
    )
    labels = [
        ("a", "fio.job x read · job=tiny · 1r·1n"),
        ("b", "fio.job x read · job=plain · 1r·1n"),
        ("c", "fio.job regular · job=fast · 1r·1n"),
    ]
    drawn_pins = [view["pins"][key] for key in view["series_data"]]
    assert (
        sorted((pin["system"], pin["label"].split(" · ", 1)[1]) for pin in drawn_pins)
        == labels
    )
    keys = [pin_of(view, system, label) for system, label in labels]
    assert [view["series_data"][k]["population"] for k in keys] == [
        "fio.job x read · per 64 KiB request",
        "fio.job x read · per 64 KiB request",
        "fio.job regular · per 64 KiB request",
    ]
    nodes, _ = drawer(
        html, "?" + urlencode([("drawer", "open"), *(("pin", k) for k in keys)])
    )
    assert [label for label, _ in panels(nodes)] == [
        "fio.job x read · per 64 KiB request · a",
        "fio.job x read · per 64 KiB request · b",
        "fio.job regular · per 64 KiB request · c",
    ]


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (
            "mixed",
            [
                (
                    "a · fio.job write-iops · job=tiny · v8 · 2r·2n",
                    "run.html?run=a&b=fio.job&p=write-iops&f.job=tiny&f.scenario_version=8",
                ),
                (
                    "a · fio.job write-iops · job=tiny · v8 · 4r·4n",
                    "run.html?run=a&b=fio.job&p=write-iops&f.job=tiny&f.scenario_version=8",
                ),
                (
                    "a · fio.job write-iops · job=x-rand-a.fio · v9 · 8r·8n",
                    (
                        "run.html?run=a&b=fio.job&p=write-iops"
                        "&f.job=%2Fjobs%2Fx-rand-a.fio&f.scenario_version=9"
                    ),
                ),
                (
                    "a · fio.job write-iops · job=x-rand-b.fio · v9 · 8r·8n",
                    (
                        "run.html?run=a&b=fio.job&p=write-iops"
                        "&f.job=%2Fjobs%2Fx-rand-b.fio&f.scenario_version=9"
                    ),
                ),
                (
                    "a · metadata.create create · v4 · 2r·2n",
                    "run.html?run=a&b=metadata.create&p=create&f.scenario_version=4",
                ),
                (
                    "a · metadata.create create · v5 · 4r·4n",
                    "run.html?run=a&b=metadata.create&p=create&f.scenario_version=5",
                ),
                (
                    "a · metadata.create create · v5 · 8r·8n",
                    "run.html?run=a&b=metadata.create&p=create&f.scenario_version=5",
                ),
            ],
        ),
        (
            "jobs",
            [
                (
                    "a · fio.job write-iops · job=tiny · 2r·2n",
                    "run.html?run=a&b=fio.job&p=write-iops&f.job=tiny",
                ),
                (
                    "a · fio.job write-iops · job=tiny · 4r·4n",
                    "run.html?run=a&b=fio.job&p=write-iops&f.job=tiny",
                ),
                (
                    "a · fio.job write-iops · job=x-rand-a.fio · 8r·8n",
                    "run.html?run=a&b=fio.job&p=write-iops&f.job=%2Fjobs%2Fx-rand-a.fio",
                ),
                (
                    "a · fio.job write-iops · job=x-rand-b.fio · 8r·8n",
                    "run.html?run=a&b=fio.job&p=write-iops&f.job=%2Fjobs%2Fx-rand-b.fio",
                ),
            ],
        ),
        (
            "checkout",
            [
                (
                    "a · swarm.checkout fork · v12 · 1r·1n",
                    "run.html?run=a&b=swarm.checkout&p=fork&f.scenario_version=12",
                ),
                (
                    "a · swarm.checkout fork · v13 · 2r·2n",
                    "run.html?run=a&b=swarm.checkout&p=fork&f.scenario_version=13",
                ),
            ],
        ),
    ],
    ids=["mixed", "jobs", "checkout"],
)
def test_pins_name_and_filter_their_workload(
    tmp_path: Path,
    kind: Literal["mixed", "jobs", "checkout"],
    expected: list[tuple[str, str]],
) -> None:
    """Each pin names the fio job and scenario version when they vary."""
    _, view = graphs(graphs_report(tmp_path, a=identity_records(kind)))
    places = {
        row["pin"]: row["place"]
        for benchmark in view["benchmarks"]
        for part in benchmark["parts"]
        for row in part["numbers"]
    }
    pins = view["pins"]
    assert [
        (pin["label"], places.get(key))
        for key, pin in pins.items()
        if not pin["label"].endswith(f" · {places.get(key)}")
    ] == []
    assert sorted((pin["label"], pin["link"]) for pin in pins.values()) == expected


def test_population_names_the_op_a_latency_sample_times(
    page: tuple[str, dict[str, Any]], fio_data_page: tuple[str, dict[str, Any]]
) -> None:
    _, view = page
    _, fd = fio_data_page
    cells = [
        view["series_data"][head(view, "metadata.create", "a")],
        view["series_data"][head(view, "checkpoint.dcp_save", "a")],
        fd["series_data"][pin_of(fd, "a", FIO_1M)],
        fd["series_data"][pin_of(fd, "a", READ_64M.format("2r·2n"))],
    ]
    assert [(c["population"], c["op_size"]) for c in cells] == [
        ("metadata.create create · per op", ""),
        ("checkpoint.dcp_save save · per-rank completion time", ""),
        ("fio.job seqread-1m · per 1 MiB request", "1 MiB per request"),
        ("data.read read-67108864 · per op", "64 MiB per op"),
    ]


def test_fio_sections_of_one_name_split_by_request_size(
    tmp_path: Path,
) -> None:
    """Two job files' `read` sections, 4 KiB requests on a and 1 MiB on b, are two
    populations."""
    a = fio_1m(1, "read", 4096)
    b = fio_1m(1, "read", MIB)
    _, view = graphs(graphs_report(tmp_path, a=a, b=b))
    got = {d["system"]: d["population"] for d in view["series_data"].values()}
    assert got == {
        "a": "fio.job read · per 4 KiB request",
        "b": "fio.job read · per 1 MiB request",
    }


@needs_node
def test_rule_17_fio_requests_and_whole_file_reads_get_separate_panels(
    fio_data_page: tuple[str, dict[str, Any]],
) -> None:
    """a's fio 1 MiB request latency and data.read 64 MiB whole-file latency draw
    in two labelled panels: the CDF (main and tail), rate, latency, and slow ops
    of each hold that pin's marks alone. fio's rate is its 1 s bandwidth log, one
    second here, so one dot, and it has no latency over time. Each pin's label
    names its scenario, phase, and size."""
    html, view = fio_data_page
    keys = [pin_of(view, "a", FIO_1M), pin_of(view, "a", READ_64M.format("2r·2n"))]
    nodes, _ = drawer(html, "?drawer=open&" + "&".join(f"pin={k}" for k in keys))
    filled, hollow = "line l1", "line l1 hollow"
    assert panels(nodes) == [
        (
            "fio.job seqread-1m · per 1 MiB request · a #1",
            [[filled, filled], ["mark s1"], [], ["mark s1", "mark s1"]],
        ),
        (
            "data.read read-67108864 · per op · a #2",
            [[hollow, hollow], [hollow], [hollow], ["hollow l1", "hollow l1"]],
        ),
    ]
    pins = [text(n) for n in nodes if n["attrs"].get("class") == "dpin"]
    assert [p.removesuffix("×") for p in pins] == [
        f"a · {FIO_1M} · 1 MiB per request #1",
        f"a · {READ_64M.format('2r·2n')} · 64 MiB per op #2",
    ]
    assert nodes[0]["attrs"]["class"] == "open tall"


@needs_node
def test_same_population_pins_overlay_in_one_panel(
    fio_data_page: tuple[str, dict[str, Any]],
) -> None:
    """a's and b's fio 1 MiB requests share one panel and one CDF axis, and their
    1 s bandwidth logs, one second each, share the rate chart."""
    html, view = fio_data_page
    keys = [pin_of(view, s, FIO_1M) for s in "ab"]
    nodes, _ = drawer(html, "?drawer=open&" + "&".join(f"pin={k}" for k in keys))
    assert panels(nodes) == [
        (
            "fio.job seqread-1m · per 1 MiB request · a, b",
            [
                ["line l1", "line l2", "line l1", "line l2"],
                ["mark s1", "mark s2"],
                [],
                ["mark s1", "mark s1", "mark s2", "mark s2"],
            ],
        )
    ]
    assert nodes[0]["attrs"]["class"] == "open"


@needs_node
def test_two_pins_of_one_system_share_a_color(
    fio_data_page: tuple[str, dict[str, Any]],
) -> None:
    """a's data.read 64 MiB headlines at 2r·2n and 8r·2n draw one filled and one
    dashed CDF line of a's color, labelled #1 and #2."""
    html, view = fio_data_page
    keys = [pin_of(view, "a", READ_64M.format(p)) for p in ("2r·2n", "8r·2n")]
    nodes, _ = drawer(html, "?drawer=open&" + "&".join(f"pin={k}" for k in keys))
    ((label, charts),) = panels(nodes)
    assert label == "data.read read-67108864 · per op · a #1, a #2"
    assert charts[0][:2] == ["line l1", "line l1 hollow"]
    cdf = next(n for n in nodes if n["tag"] == "figure")
    assert {"#1", "#2"} <= {text(n) for n in walk(cdf) if n["tag"] == "text"}


@needs_node
def test_checkpoint_completion_keeps_its_own_panel(
    page: tuple[str, dict[str, Any]],
) -> None:
    """a's create and dcp_save headlines draw in two panels, and dcp_save's says
    why it has no time charts."""
    html, view = page
    keys = [head(view, "metadata.create", "a"), head(view, "checkpoint.dcp_save", "a")]
    nodes, _ = drawer(html, "?drawer=open&" + "&".join(f"pin={k}" for k in keys))
    filled, hollow = "line l1", "line l1 hollow"
    assert panels(nodes) == [
        (
            "metadata.create create · per op · a #1",
            [[filled, filled], [filled], [filled], ["mark s1", "mark s1"]],
        ),
        (
            "checkpoint.dcp_save save · per-rank completion time · a #2",
            [[hollow, hollow], [], [], ["hollow l1", "hollow l1"]],
        ),
    ]
    dcp = [n for n in nodes if n["attrs"].get("class") == "dpanel"][1]
    notes = [text(n) for n in walk(dcp) if n["attrs"].get("class") == "note"]
    assert (
        "Rate and latency over time are not drawn: TIME is disabled for "
        "checkpoint.dcp_save, as for every checkpoint and workflow benchmark"
    ) in notes


@needs_node
@pytest.mark.parametrize(
    ("search", "title"),
    [
        ("", "Latency CDF · median repeat · cumulative % of ops"),
        ("&pool=1", "Latency CDF · pooled 3 repeats · cumulative % of ops"),
    ],
)
def test_drawer_cdf_cohort(
    page: tuple[str, dict[str, Any]], search: str, title: str
) -> None:
    html, view = page
    nodes, _ = drawer(
        html, f"?drawer=open&pin={head(view, 'metadata.create', 'a')}{search}"
    )
    titles = [text(n) for n in nodes if n["tag"] == "h4"]
    assert titles == [
        title,
        "Rate over time · creates/s",
        "Latency p50 over time · linear from 0",
        "Recorded slow operations",
    ]


@needs_node
def test_drawer_leaves_a_gap_for_a_null_interval(
    page: tuple[str, dict[str, Any]],
) -> None:
    html, view = page
    nodes, _ = drawer(
        html, f"?drawer=open&tl=p99&pin={head(view, 'metadata.create', 'a')}"
    )
    latency = [n for n in nodes if n["tag"] == "figure"][2]
    assert text(latency).startswith("Latency p99 over time")
    assert len([n for n in walk(latency) if n["tag"] == "polyline"]) == 2


@needs_node
def test_drawer_links_a_pin_without_series_data(
    startup: tuple[str, dict[str, Any]],
) -> None:
    html, view = startup
    nodes, _ = drawer(html, f"?drawer=open&pin={startup_pin(view)}")
    (link,) = [n for n in nodes if n["tag"] == "a"]
    assert text(link) == "full data on the compare page"
    assert link["attrs"]["href"] == ("compare.html?runs=a,b&b=agent.session&p=startup")


@pytest.fixture(scope="module")
def one_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One run, `one`, of agent.session startup and steady at 2r·2n with `share`
    private and tree, on two targets, ext4 and xfs."""
    records = [
        r.model_copy(update={"target": r.target.model_copy(update={"fs_type": fs})})
        for fs, scale in (("ext4", 1), ("xfs", 2))
        for share in ("private", "tree")
        for phase in ("startup", "steady")
        for r in repeats(
            3, "agent.session", phase, 2, 2, 100 * scale, params={"share": share}
        )
    ]
    return report(tmp_path_factory.mktemp("one-run"), one=records)


@needs_node
def test_one_run_pin_links_to_its_run_page(one_run: Path) -> None:
    """The compare page needs two runs, so in a report of one run on two targets
    a pin without series data links to the run page at its benchmark, part, and
    share. That page keeps share=tree and draws one point per target."""
    html, view = graphs(one_run)
    label = "one ext4:/mnt/fixture · agent.session steady · share=tree · 2r·2n"
    (key,) = [k for k, t in view["pins"].items() if t["label"] == label]
    nodes, _ = drawer(html, f"?drawer=open&pin={key}")
    (link,) = [n for n in nodes if n["tag"] == "a"]
    search = f"?{urlsplit(link['attrs']['href']).query}"
    run = (one_run / "explorer" / "run.html").read_text()
    svg, legend = dom(run, search, "sweep-chart")["children"]
    assert {
        "link": (text(link), link["attrs"]["href"]),
        "notes": [text(n) for n in nodes if n["tag"] == "p"],
        "kept": parse_qs(urlsplit(dom(run, search, ":url")).query).get("f.share"),
        "series": [text(k) for k in legend["children"]],
        "marks": len([k for k in svg["children"] if k["tag"] == "circle"]),
    } == {
        "link": (
            "full data on the run page",
            "run.html?run=one&b=agent.session&p=steady&f.share=tree",
        ),
        "notes": [
            (
                "This page holds drawer data for headline cells only. Follow a "
                "pin's link above for its full data."
            )
        ],
        "kept": ["tree"],
        "series": [" target one xfs:/mnt/fixture", " target one ext4:/mnt/fixture"],
        "marks": 2,
    }


@pytest.fixture(scope="module")
def odd_size(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """data.write at file_size 1,000,000 bytes, which is no whole IEC size, and
    at 64 MiB, at 2r·2n and 8r·2n on ext4 and xfs: a report of one run, `one`,
    and a report of two runs, `a` and `b`."""

    def records() -> list[RunRecord]:
        return [
            r.model_copy(update={"target": r.target.model_copy(update={"fs_type": fs})})
            for fs, scale in (("ext4", 1), ("xfs", 2))
            for size in (1_000_000, 64 * MIB)
            for ranks in (2, 8)
            for r in repeats(
                3,
                "data.write",
                f"write-{size}",
                ranks,
                2,
                10 * scale,
                nbytes=10 * scale * size,
                params={"file_size": [size]},
            )
        ]

    root = tmp_path_factory.mktemp("odd-size")
    (root / "one").mkdir()
    (root / "two").mkdir()
    return report(root / "one", one=records()), graphs_report(
        root / "two", a=records(), b=records()
    )


@needs_node
def test_a_pin_links_a_size_as_the_run_and_compare_pages_name_it(
    odd_size: tuple[Path, Path],
) -> None:
    """The graphs page words 1,000,000 bytes as `976.562 KiB`, while the run and
    compare pages name that value `1,000,000 B`, so a pin's link carries their
    text. The run page keeps the filter and draws that size alone, one series
    per target, where the graphs page's words would match no value and open
    every size."""
    one, two = odd_size
    link = {}
    for out, run in ((one, "one"), (two, "a")):
        _, view = graphs(out)
        label = (
            f"{run} ext4:/mnt/fixture · data.write write · file_size=976.562 KiB · "
            "2r·2n"
        )
        (link[run],) = [t["link"] for t in view["pins"].values() if t["label"] == label]
    page = (one / "explorer" / "run.html").read_text()

    def drawn(search: str) -> tuple[list[str] | None, list[str]]:
        legend = dom(page, search, "sweep-chart")["children"][1]
        kept = parse_qs(urlsplit(dom(page, search, ":url")).query).get("f.file_size")
        return kept, [text(k) for k in legend["children"]]

    search = f"?{urlsplit(link['one']).query}"
    assert {
        "links": link,
        "kept": drawn(search),
        "words": drawn(search.replace("1%2C000%2C000+B", "976.562+KiB")),
    } == {
        "links": {
            "one": "run.html?run=one&b=data.write&p=write&f.file_size=1%2C000%2C000+B",
            "a": (
                "compare.html?runs=a,b&b=data.write&p=write&pin.file_size=1,000,000+B"
            ),
        },
        "kept": (
            ["1,000,000 B"],
            [" target one xfs:/mnt/fixture", " target one ext4:/mnt/fixture"],
        ),
        "words": (
            None,
            [
                " file_size 1,000,000 B, target one xfs:/mnt/fixture",
                " file_size 1,000,000 B, target one ext4:/mnt/fixture",
                " file_size 64 MiB, target one xfs:/mnt/fixture",
                " file_size 64 MiB, target one ext4:/mnt/fixture",
            ],
        ),
    }


@needs_node
def test_unset_param_pin_links_to_its_run_page_filter(tmp_path: Path) -> None:
    """A cell that leaves `share` unset reads `not set` in the card's share
    select, after the values that are set, and its pin's link carries
    `f.share=not set`, which the run page keeps."""
    records = [
        r
        for params in ({}, {"share": "tree"})
        for phase in ("startup", "steady")
        for r in repeats(3, "agent.session", phase, 2, 2, 100, params=params)
    ]
    out = report(tmp_path, one=records)
    _, view = graphs(out)
    (steady,) = [
        p for b in view["benchmarks"] for p in b["parts"] if p["id"] == "steady"
    ]
    label = "one · agent.session steady · share=not set · 2r·2n"
    (link,) = [t["link"] for t in view["pins"].values() if t["label"] == label]
    run = (out / "explorer" / "run.html").read_text()
    kept = dom(run, f"?{urlsplit(link).query}", ":url")
    assert {
        "held": [(h["param"], h["values"]) for h in steady["held"]],
        "link": link,
        "kept": parse_qs(urlsplit(kept).query).get("f.share"),
    } == {
        "held": [("share", ["tree", "not set"])],
        "link": "run.html?run=one&b=agent.session&p=steady&f.share=not+set",
        "kept": ["not set"],
    }


def fio_pins(view: dict[str, Any]) -> dict[str, dict[str, str]]:
    return {k: t for k, t in view["pins"].items() if "read-and-write-80" in t["label"]}


def test_each_direction_of_a_fio_phase_has_its_own_pin(
    fio_page: tuple[str, dict[str, Any]],
) -> None:
    """The phase's read and write rows get a key each, with its own label, after
    its system's name, and run page part; the blended row is not drawn, so it has
    no key."""
    _, view = fio_page
    got = sorted(
        (k.split(":", 1)[1], t["label"].split(" · ")[1], t["link"].split("&p=")[1])
        for k, t in fio_pins(view).items()
    )
    assert {t["label"].split(" · ")[0] for t in fio_pins(view).values()} == {"a"}
    assert got == [
        (
            "read-and-write-80:read",
            "fio.job read-and-write-80 read",
            "read-and-write-80+read",
        ),
        (
            "read-and-write-80:write",
            "fio.job read-and-write-80 write",
            "read-and-write-80+write",
        ),
    ]


@needs_node
def test_read_and_write_rows_pin_as_two(tmp_path: Path) -> None:
    """Shift-click on the read row, then on the write row, of the fio phase's
    Numbers table gives two pins, each listed by its own label."""
    record = RunRecord.model_validate_json(FIO.read_text())
    record = record.model_copy(update={"params": {**record.params, "job": "full"}})
    html, view = graphs(graphs_report(tmp_path, a=[record]))
    keys = {k.rsplit(":", 1)[1]: k for k in fio_pins(view)}
    search = "?view=bench&b=fio.job"
    marks = [
        n["attrs"]["data-pin"]
        for n in walk(dom(html, search, "families"))
        if "data-pin" in n["attrs"] and n["tag"] == "tr"
    ]
    events = [f"shift={marks.index(keys[d])}" for d in ("read", "write")]
    nodes, url = drawer(html, search, *events)
    assert pins_of(url) == [keys["read"], keys["write"]]
    shown = " ".join(text(n) for n in nodes)
    assert "fio.job read-and-write-80 read" in shown
    assert "fio.job read-and-write-80 write" in shown


NO_SERIES = "a: fio timed this phase, so it has no 100 ms series"
GAP = (
    f"{NO_SERIES}. fio's 1 s bandwidth log is not drawn: a rank's start is known "
    "only to over 10 ms"
)


@needs_node
@pytest.mark.parametrize(
    ("update", "points", "words"),
    [
        (
            {},
            [[1.0, 8_192_000_000.0]],
            [
                [
                    "fio's 1 s bandwidth log · B/s",
                    "The log holds both directions of the section.",
                ],
                ["Latency p50 over time", NO_SERIES],
            ],
        ),
        (
            {
                "bytes_per_s": (),
                "throughput_steady_gap": "a rank's start is known only to over 10 ms",
            },
            None,
            [["Rate over time", GAP], ["Latency p50 over time", GAP]],
        ),
    ],
    ids=["log", "gap"],
)
def test_a_fio_pin_draws_fio_s_bandwidth_log(
    tmp_path: Path,
    update: dict[str, Any],
    points: list[list[float]] | None,
    words: list[list[str]],
) -> None:
    """fio keeps no 100 ms series, so a fio pin's rate over time is the full
    seconds of its phase's `bytes_per_s` in B/s, one second of 8.192 GB here,
    and it has no latency over time, whose chart alone says so. The read row of
    a mixed section draws the log of both directions and says so. Without a full
    second, both charts also give the phase's `throughput_steady_gap`."""
    record = RunRecord.model_validate_json(FIO.read_text())
    phase = record.phases[0].model_copy(update=update)
    html, view = graphs(
        graphs_report(tmp_path, a=[record.model_copy(update={"phases": [phase]})])
    )
    ((key, data),) = view["series_data"].items()
    assert key.endswith(":read-and-write-80:read")
    assert (data["rate"] and data["rate"]["points"], data["latency_p50"]) == (
        points,
        None,
    )
    nodes, _ = drawer(html, f"?drawer=open&pin={key}")
    rate, latency = [n for n in nodes if n["tag"] == "figure"][1:3]
    assert [
        [text(k) for k in f["children"] if k["tag"] in ("h4", "p")]
        for f in (rate, latency)
    ] == words


@pytest.fixture(scope="module")
def mixed_page(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, dict[str, Any]]:
    """One system's metadata.create (creates/s) and data.read (B/s) headlines."""
    runs = [
        timed(rec("metadata.create", "create", 2, 2, 250, duration_ns=1250 * MS)),
        timed(
            rec(
                "data.read",
                "read-1048576",
                2,
                2,
                200,
                nbytes=200 * MIB,
                params={"file_size": [MIB], "io_mode": "buffered"},
            )
        ),
    ]
    return graphs(graphs_report(tmp_path_factory.mktemp("mixed"), a=runs))


@needs_node
def test_rate_over_time_draws_each_unit_in_its_own_panel(
    mixed_page: tuple[str, dict[str, Any]],
) -> None:
    """Pinned creates/s then B/s, each pin's panel draws its rate alone on an
    axis of its own unit."""
    html, view = mixed_page
    keys = [head(view, "metadata.create", "a"), head(view, "data.read", "a")]
    nodes, _ = drawer(html, "?drawer=open&" + "&".join(f"pin={k}" for k in keys))
    rates = [
        [n for n in walk(p) if n["tag"] == "figure"][1]
        for p in nodes
        if p["attrs"].get("class") == "dpanel"
    ]
    assert [text(r["children"][0]) for r in rates] == [
        "Rate over time · creates/s",
        "Rate over time · B/s",
    ]
    assert [len([n for n in walk(r) if n["tag"] == "polyline"]) for r in rates] == [
        1,
        1,
    ]
