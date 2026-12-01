# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The record plane of swarm.eventlog: the summary's `record_plane` rows, the
words of `common.record_plane_text`, the `segments` hazard rows, and the text
report's answer lines, `record plane` table, and co-phase rows, on hand-built
records."""

from __future__ import annotations

import csv
import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from support.dashboard import section
from support.hazards import with_hazards
from support.records import T0, make_phase, make_record

from prism_bench.cli import main
from prism_bench.dashboard.common import record_plane_text
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.graphs_page import graphs_view
from prism_bench.dashboard.page import render_evidence
from prism_bench.record import (
    ClientCounters,
    NfsCalls,
    PhaseHazards,
    PhaseRecord,
    RunRecord,
    SegmentOutcome,
    write_record,
)
from prism_bench.summary import RecordPlaneRow, build_summary, hazard_clause

PARAMS = {
    "consumers": 1,
    "poll": "stat",
    "poll_interval_ms": 100,
    "writers_per_rank": 1,
}
CLEAN = SegmentOutcome(
    seals=200,
    rename_replays=0,
    writer_defects=0,
    seen_in_window=190,
    censored=10,
    unseen=0,
    delay_p50_ns=50_000_000,
    delay_p99_ns=None,
    delay_max_ns=None,
    delay_censored=["p99", "max"],
    clock_err_max_ns=300,
    torn_tails=0,
    bad_lines=0,
    duplicated_lines=0,
    dangling_lines=0,
    dangling_unresolved=0,
    short_reads=0,
    zero_filled_reads=0,
    mismatched_reads=0,
    estale=0,
    tail_zero_filled_reads=None,
    tail_mismatched_reads=None,
)
SEEN = CLEAN.model_copy(
    update={
        "seen_in_window": 200,
        "censored": 0,
        "delay_p99_ns": 80_000_000,
        "delay_max_ns": 90_000_000,
        "delay_censored": [],
    }
)


def calls(**ops: int) -> dict[str, NfsCalls]:
    """The NFS calls of each op of `ops`, that many of each."""
    return {
        op: NfsCalls(
            ops=n, bytes_sent=0, bytes_recv=0, rtt_sum_ns=0, execute_sum_ns=0, errors=0
        )
        for op, n in ops.items()
    }


def nfs(node: int, writes: int, commits: int) -> ClientCounters:
    """The data class entry of `node` with `writes` WRITE and `commits` COMMIT
    calls."""
    return ClientCounters(
        node=node,
        op_class="data",
        rpc_ops=writes + commits,
        calls=calls(WRITE=writes, COMMIT=commits),
    )


def co_phase(name: str, ops: int) -> PhaseRecord:
    """Phase `name` of the window of `append`: `ops` ops in 1 s on each of the
    writer ranks 0 and 1, on nodes 0 and 1, and none on the consumer, rank 2 on
    node 2."""
    ranks = [(0, 10**9, 0, ops), (1, 10**9, 0, ops), (2, 10**9, 0, 0)]
    return make_phase(ranks, name=name).model_copy(update={"window": "append"})


def eventlog(
    minute: int,
    segments: SegmentOutcome | None = SEEN,
    client: list[ClientCounters] | None = None,
    tail: bool = False,
    params: dict[str, Any] | None = None,
) -> RunRecord:
    """A swarm.eventlog record of 3 ranks on an nfs4 target, started `minute`
    minutes after T0: writer ranks 0 and 1 on nodes 0 and 1 append 1,000 records
    each in 1 s, 1 ms apiece, the consumer rank 2 on node 2 appends none, each
    writer rank seals 100 times, 10 ms apiece, and with `tail` it also reads 50
    times, 20 ms apiece."""
    ranks = [(0, 10**9, 1000, 1000), (1, 10**9, 1000, 1000), (2, 10**9, 0, 0)]
    append = make_phase(ranks, name="append").model_copy(update={"client": client})
    phases = [
        with_hazards(append, PhaseHazards(segments=segments)),
        co_phase("seal", 100),
    ]
    if tail:
        phases.append(co_phase("tail", 50))
    return make_record(
        *phases,
        scenario="swarm.eventlog",
        params={**PARAMS, **(params or {})},
        started_at=T0 + timedelta(minutes=minute),
        path="/mnt/s",
        fs_type="nfs4",
    )


def rows(*records: RunRecord) -> list[RecordPlaneRow]:
    return build_summary(records).record_plane


def test_record_plane_known_answer() -> None:
    """Two repeats: the writers and their nodes from the ranks that appended, the
    rate per writer node, the cell latencies, and the delays, a quantile that one
    repeat censored left out and named."""
    (row,) = rows(eventlog(0, CLEAN), eventlog(1))
    assert (row.repeats, row.writers, row.writer_nodes) == (2, 2, 2)
    assert row.records_per_s_per_node.median == 1000
    assert row.append_p99_ns is not None and row.append_p99_ns.median == 10**6
    assert row.seals.median == 200
    assert row.seal_p50_ns is not None and row.seal_p50_ns.median == 10**7
    assert (row.tail_p50_ns, row.tail_p99_ns) == (None, None)
    assert row.delay_p50_ns is not None and row.delay_p50_ns.median == 50_000_000
    assert (row.delay_p99_ns, row.delay_max_ns) == (None, None)
    assert row.delay_censored == ["p99", "max"]
    assert (row.seen_in_window.min, row.seen_in_window.max) == (190, 200)
    assert (row.censored.median, row.unseen.median) == (0, 0)
    assert (row.writes_per_record, row.commits_per_record) == (None, None)


def test_seals_are_those_the_delays_rank() -> None:
    """The seals are the block's, which count each stream's last seal after the
    window, not the 200 timed ops of phase `seal`, so the text and the
    seen/censored/unseen counts give one seal count."""
    late = SEEN.model_copy(update={"seals": 202, "unseen": 2})
    (row,) = rows(eventlog(0, late))
    assert row.seals.median == 202
    assert "; 202 seals, p50 10.0 ms" in record_plane_text(row)


def test_clock_error_is_the_largest_of_any_repeat() -> None:
    """Of three repeats with clock errors of 300 ns, 900 ns, and 500 ns, the
    line gives 900 ns, which bounds every repeat, not the median 500 ns."""
    errs = [SEEN.model_copy(update={"clock_err_max_ns": n}) for n in (300, 900, 500)]
    (row,) = rows(*(eventlog(i, b) for i, b in enumerate(errs)))
    assert "(upper bounds, clock error up to 900 ns)" in record_plane_text(row)


def test_writers_count_each_writer_of_a_rank() -> None:
    (row,) = rows(eventlog(0, params={"writers_per_rank": 2}))
    assert (row.writers, row.writer_nodes) == (4, 2)


@pytest.mark.parametrize(
    ("consumers", "per_node", "count"),
    [(None, 1, 1), (None, 2, 2), (1, 2, 1), (0, 2, 0)],
)
def test_consumers_are_the_count_the_param_takes(
    consumers: int | None, per_node: int, count: int
) -> None:
    """`consumers` is the param, or for null the count it takes on the first
    repeat's nodes: 2 under `cross_node` on nodes of 2 or more ranks, else 1."""
    record = eventlog(0, params={"consumers": consumers})
    ranks = record.ranks.model_copy(update={"ranks_per_node": per_node})
    (row,) = rows(record.model_copy(update={"ranks": ranks}))
    assert row.consumers == count


def test_record_plane_needs_a_segments_block(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cell whose records hold no `segments` block, as from a build before
    PRISM recorded it, gets no row, and the text report no `record plane`
    section."""
    assert rows(eventlog(0, None)) == []
    write_record(eventlog(0, None), tmp_path)
    assert main(["report", str(tmp_path)]) == 0
    assert "record plane" not in capsys.readouterr().out.splitlines()


def test_record_plane_writes_per_record() -> None:
    """The WRITE and COMMIT calls of the client entries of `append`, summed over
    both nodes, over its 2,000 appends, an entry without either op adding none.
    None when an entry holds no per-op counts, as off NFS or for node 1 when its
    counters fell between the readings, since node 1's appends count in the 2,000
    but its calls would not."""
    metadata = ClientCounters(
        node=0, op_class="metadata", rpc_ops=7, calls=calls(GETATTR=7)
    )
    (row,) = rows(eventlog(0, client=[nfs(0, 180, 34), nfs(1, 162, 30), metadata]))
    assert row.writes_per_record is not None and row.commits_per_record is not None
    assert (row.writes_per_record.median, row.commits_per_record.median) == (
        342 / 2000,
        64 / 2000,
    )
    (row,) = rows(eventlog(0, client=[nfs(0, 180, 34), ClientCounters(node=1)]))
    assert (row.writes_per_record, row.commits_per_record) == (None, None)
    (row,) = rows(eventlog(0, client=[ClientCounters(node=0), ClientCounters(node=1)]))
    assert (row.writes_per_record, row.commits_per_record) == (None, None)


FULL = (
    "1,000 records/s per node from 2 writers on 2 nodes; append p50 1.00 ms, p99 "
    "1.00 ms; 200 seals, p50 10.0 ms, p99 10.0 ms"
)
CONSUMERS = "consumers stat every 100 ms"


@pytest.mark.parametrize(
    ("record", "text"),
    [
        pytest.param(
            eventlog(0, client=[nfs(0, 180, 34), nfs(1, 162, 30)], tail=True),
            f"{FULL}; tail reads p50 20.0 ms, p99 20.0 ms; {CONSUMERS}: "
            "seal-to-consume delay p50 50.0 ms, p99 80.0 ms (upper bounds, clock error "
            "up to 300 ns); 0.17 WRITE and 0.032 COMMIT calls per record",
            id="tail-and-calls",
        ),
        pytest.param(
            eventlog(0, CLEAN),
            f"{FULL}; {CONSUMERS}: seal-to-consume delay p50 50.0 ms, p99 censored "
            "(upper bounds, clock error up to 300 ns)",
            id="censored",
        ),
        pytest.param(
            eventlog(
                0, CLEAN.model_copy(update={"delay_p50_ns": None, "delay_censored": []})
            ),
            f"{FULL}; {CONSUMERS}, too few seals for a delay quantile",
            id="no-delay",
        ),
        pytest.param(
            eventlog(0, params={"poll_interval_ms": 2.5}),
            f"{FULL}; consumers stat every 2.50 ms: seal-to-consume delay p50 50.0 "
            "ms, p99 80.0 ms (upper bounds, clock error up to 300 ns)",
            id="fractional-interval",
        ),
        pytest.param(
            eventlog(0, params={"consumers": 0}),
            f"{FULL}; no consumers",
            id="no-consumers",
        ),
    ],
)
def test_record_plane_text(record: RunRecord, text: str) -> None:
    (row,) = rows(record)
    assert record_plane_text(row) == text


def test_record_plane_text_leaves_out_missing_latencies() -> None:
    """One writer on one node with one seal and too few ops for any latency
    quantile: no append clause, the seal alone, and the singular nouns."""
    (row,) = rows(eventlog(0))
    one = row.seals.model_copy(update={"median": 1, "min": 1, "max": 1})
    row = row.model_copy(
        update={
            "writers": 1,
            "writer_nodes": 1,
            "seals": one,
            **dict.fromkeys(
                ("append_p50_ns", "append_p99_ns", "seal_p50_ns", "seal_p99_ns")
            ),
        }
    )
    assert record_plane_text(row) == (
        f"1,000 records/s per node from 1 writer on 1 node; 1 seal; {CONSUMERS}: "
        "seal-to-consume delay p50 50.0 ms, p99 80.0 ms (upper bounds, clock error "
        "up to 300 ns)"
    )


EVERY = SEEN.model_copy(
    update={
        "torn_tails": 1,
        "bad_lines": 2,
        "duplicated_lines": 3,
        "dangling_lines": 4,
        "short_reads": 5,
        "zero_filled_reads": 6,
        "mismatched_reads": 7,
        "estale": 8,
        "rename_replays": 9,
        "tail_zero_filled_reads": 10,
        "tail_mismatched_reads": 11,
    }
)
EVERY_TEXT = (
    "200 seals: torn tails 1, bad lines 2, duplicated lines 3, dangling "
    "lines 4, short reads 5, zero-filled reads 6, mismatched reads 7, "
    "ESTALE 8, replayed renames 9, zero-filled tail reads 10, mismatched "
    "tail reads 11"
)


@pytest.mark.parametrize(
    ("block", "clause"),
    [
        (SEEN, "200 seals, no segment hazards"),
        (EVERY, EVERY_TEXT),
    ],
)
def test_segments_clause(block: SegmentOutcome, clause: str) -> None:
    assert hazard_clause(block) == clause


def test_segments_hazard_row_reads_the_worst_repeat() -> None:
    """Of a clean repeat and one with every count, the row words the second, the
    one repeat that counts an outcome."""
    summary = build_summary([eventlog(0), eventlog(1, EVERY)])
    (row,) = summary.hazards
    assert (row.kind, row.affected_repeats, row.worst) == ("segments", 1, EVERY)
    assert row.text.endswith("mismatched tail reads 11 (worst of 2 repeats, in 1 of 2)")


@pytest.mark.parametrize(
    ("block", "line"),
    [
        (
            SEEN,
            "  hazards on nfs4:/mnt/s: 0 promised violations; unpromised: no segment hazards",
        ),
        (
            EVERY,
            (
                "  hazards on nfs4:/mnt/s: 0 promised violations; unpromised: segment "
                "hazards 66 in swarm.eventlog at 3r·3n"
            ),
        ),
    ],
)
def test_segments_target_line(
    block: SegmentOutcome,
    line: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The target's hazard line sums the block's counts and labels a row that
    counts an outcome."""
    write_record(eventlog(0, block), tmp_path)
    assert main(["report", str(tmp_path)]) == 0
    assert line in capsys.readouterr().out.splitlines()


def test_text_report_shows_the_record_plane(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The answers lead swarm.eventlog with the record plane line and follow it
    with the `record plane` table, the phase table marks each co-phase with its
    lead, and the hazards table holds the `segments` row without a witness."""
    client = [nfs(0, 180, 34), nfs(1, 162, 30)]
    write_record(eventlog(0, CLEAN, client=client), tmp_path / "in")
    assert main(["report", str(tmp_path / "in"), "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[1] == (
        f"  swarm.eventlog ranks=3 on nfs4:/mnt/s: {FULL}; {CONSUMERS}: seal-to-consume "
        "delay p50 50.0 ms, p99 censored (upper bounds, clock error up to 300 ns); 0.17 "
        "WRITE and 0.032 COMMIT calls per record"
    )
    start = out.index("record plane")
    assert [re.split(r"  +", line) for line in out[start + 1 : start + 3]] == [
        ["target", "cell", "repeats", "rate per node", "append p99", "seal p99"]
        + ["delay p50", "delay p99", "seen/censored/unseen", "WRITE/record"]
        + ["COMMIT/record"],
        ["nfs4:/mnt/s", "ranks=3", "1", "1,000 records/s", "1.00 ms", "10.0 ms"]
        + ["50.0 ms", "censored", "190 / 10 / 0", "0.17", "0.032"],
    ]
    phases = next(i for i, line in enumerate(out) if line.startswith("job_id  scen"))
    assert [re.split(r"  +", line)[2] for line in out[phases + 1 : phases + 3]] == [
        "append",
        "seal (window of append)",
    ]
    hazards = out.index("hazards")
    assert re.split(r"  +", out[hazards + 2]) == [
        "-",
        "swarm.eventlog",
        "append",
        "segments",
        "200 seals, no segment hazards",
        "-",
    ]
    with (tmp_path / "out" / "csv" / "record_plane.csv").open() as f:
        (row,) = csv.DictReader(f)
    assert (row["writers"], row["delay_censored"], row["writes_per_record.median"]) == (
        "2",
        "p99;max",
        "0.171",
    )


def test_record_plane_table_marks_a_missing_number(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A delay quantile that no repeat gives and that none censored, and the
    calls per record off NFS, read `-`."""
    block = CLEAN.model_copy(update={"delay_p50_ns": None, "delay_censored": []})
    write_record(eventlog(0, block), tmp_path)
    assert main(["report", str(tmp_path)]) == 0
    out = capsys.readouterr().out.splitlines()
    start = out.index("record plane")
    assert re.split(r"  +", out[start + 2]) == (
        ["nfs4:/mnt/s", "ranks=3", "1", "1,000 records/s", "1.00 ms", "10.0 ms"]
        + ["-", "-", "190 / 10 / 0", "-", "-"]
    )


NO_DELAY = {"delay_p50_ns": None, "delay_p99_ns": None, "delay_max_ns": None}


@pytest.mark.parametrize(
    ("block", "words", "cells", "p50", "unbounded"),
    [
        pytest.param(
            SEEN.model_copy(update={"unbounded": 0}),
            ": seal-to-consume delay p50 50.0 ms, p99 80.0 ms (upper bounds, clock "
            "error up to 300 ns)",
            ["50.0 ms", "80.0 ms"],
            50_000_000,
            0,
            id="healthy",
        ),
        pytest.param(
            CLEAN.model_copy(update={**NO_DELAY, "delay_censored": [], "unbounded": 0}),
            ", too few seals for a delay quantile",
            ["-", "-"],
            None,
            0,
            id="too-few-seals",
        ),
        pytest.param(
            CLEAN.model_copy(update={"unbounded": 0}),
            ": seal-to-consume delay p50 50.0 ms, p99 censored (upper bounds, clock "
            "error up to 300 ns)",
            ["50.0 ms", "censored"],
            50_000_000,
            0,
            id="censored",
        ),
        pytest.param(
            SEEN.model_copy(update={**NO_DELAY, "unbounded": 3}),
            ": seal-to-consume delay unknown, clock offsets out of bounds (3 seals "
            "bounded below 0)",
            ["unbounded", "unbounded"],
            None,
            3,
            id="negative-bound",
        ),
    ],
)
def test_every_output_gives_the_delay_reason(
    block: SegmentOutcome,
    words: str,
    cells: list[str],
    p50: int | None,
    unbounded: int,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The answer line, the `record plane` table, the CSV, the summary JSON, and
    the run page give one reason for the delay: quantiles, too few seals,
    censored ones, or, with 200 seals of which 3 were bounded below 0, clock
    offsets out of bounds, its quantiles null rather than too few."""
    write_record(eventlog(0, block), tmp_path / "in")
    assert main(["report", str(tmp_path / "in"), "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out.splitlines()
    line = f"  swarm.eventlog ranks=3 on nfs4:/mnt/s: {FULL}; {CONSUMERS}{words}"
    assert out[1] == line
    start = out.index("record plane")
    assert re.split(r"  +", out[start + 2])[6:8] == cells
    with (tmp_path / "out" / "csv" / "record_plane.csv").open() as f:
        (row,) = csv.DictReader(f)
    assert (row["delay_p50_ns.median"], row["unbounded.max"]) == (
        "" if p50 is None else f"{p50:.1f}",
        f"{unbounded:.1f}",
    )
    doc = json.loads((tmp_path / "out" / "summary.json").read_text())
    (plane,) = doc["record_plane"]
    assert (plane["delay_p50_ns"] and plane["delay_p50_ns"]["median"]) == p50
    assert plane["unbounded"]["max"] == unbounded
    run = (tmp_path / "out" / "explorer" / "run.html").read_text()
    assert json.dumps(line.strip(), ensure_ascii=False)[1:-1] in run


def test_pages_show_the_segments_row() -> None:
    """The graphs page's numbers table of part `append` gives the `segments` text
    after ⓘ, and the evidence page's Unpromised hazards section its row."""
    records = [eventlog(0, EVERY)]
    summary = build_summary(records)
    assert [h.text for h in summary.hazards] == [EVERY_TEXT]
    runs = build_explorer(summary, {"r0.json": records[0]})
    (bench,) = graphs_view(runs, summary, "hazards").benchmarks
    numbers = {p.id: [n.outcomes for n in p.numbers] for p in bench.parts}
    assert numbers["append"] == [{"hazards": f"ⓘ {EVERY_TEXT}"}]
    body = section(render_evidence(summary), "Unpromised hazards")
    assert re.findall(r"<tr><td>.*?</tr>", body) == [
        (
            "<tr><td>nfs4:/mnt/s</td><td>swarm.eventlog</td><td>3r·3n</td><td>append</td>"
            f"<td>segments</td><td>1</td><td>{EVERY_TEXT}</td><td>-</td></tr>"
        ),
    ]


def test_each_run_shows_its_own_record_plane(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With two runs, each run's answers give the record plane line of its own
    cell only."""
    write_record(eventlog(0), tmp_path / "a")
    write_record(eventlog(1, params={"consumers": 0}), tmp_path / "b")
    runs = ["--run", f"A={tmp_path / 'a'}", "--run", f"B={tmp_path / 'b'}"]
    assert main(["report", *runs, "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out.splitlines()
    planes = [line for line in out if " records/s per node from " in line]
    assert [line.split(": ", 1)[0] for line in planes] == [
        "  swarm.eventlog consumers=1 ranks=3 on A",
        "  swarm.eventlog consumers=0 ranks=3 on B",
    ]
    assert planes[1].endswith("; no consumers")
