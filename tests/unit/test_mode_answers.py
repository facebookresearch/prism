# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""What the report says of the modes of five benchmarks: the `stat-<s>` phases
of `metadata.stat` with `revisit_s`, which lead with their p50 and give the
summary's revisit fields, an answer line per interval, and the `revisit
schedules` table, the index fields and line of `workflow.git_clone` status, the
herd makespan of `workflow.python_import`, both from the raw docs that `prism
report` reads, the line of sparse `data.read` reads, and the `reap` phase of
`swarm.publish`, which leads with its p50."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from support.records import T0, make_phase, make_record

from prism_bench.cli import main
from prism_bench.dashboard.common import headline, mode_text
from prism_bench.measure import SpanKind
from prism_bench.record import RevisitRecord, RunRecord, ScanLatency, SideFile
from prism_bench.report import render_answers, render_text
from prism_bench.summary import build_summary

MS = 10**6
FIXTURE = "ext4:/mnt/fixture"


def test_headline_prefix_leads_revisit_phases_with_p50() -> None:
    """A `stat-<s>` phase leads with its p50, since its rate is its schedule's,
    and the unpaced `stat` phase, or a phase of that name in another scenario,
    still leads with its rate."""
    assert headline("metadata.stat", "stat-64", "ops_per_s") == "latency_p50_ns"
    assert headline("metadata.stat", "stat", "ops_per_s") == "ops_per_s"
    assert headline("fio.job", "stat-64", "ops_per_s") == "ops_per_s"


def revisit(s: float, rounds: int, late: int, bridge_ns: int | None) -> RevisitRecord:
    """The revisit block of one phase of interval `s` over 2 ranks of 1000 files."""
    due = rounds * 2000
    return RevisitRecord(
        interval_s=s,
        rounds=rounds,
        due=due,
        done=due,
        late=late,
        response=ScanLatency(p50_ns=3100, p90_ns=5000, p99_ns=9000),
        bridge_ns=bridge_ns,
    )


def revisit_run(
    minute: int,
    wire: list[float | None],
    late: int = 0,
    bridge_ns: int | None = 41 * MS,
) -> RunRecord:
    """A metadata.stat record of 2 ranks with `revisit_s=[1, 4]`: per interval a
    warmup and a measured phase with their revisit blocks, the measured one of
    1 ms stats at 1 s and 4 ms stats at 4 s, with `late` late stats, `bridge_ns`,
    and the `wire_per_op` of `wire`."""
    phases = []
    for s, ops, w in zip((1.0, 4.0), (4000, 1000), wire, strict=True):
        warm = make_phase([(0, 3 * 10**9, 0, 3000)] * 2, name=f"warm-{s:g}")
        warm = warm.model_copy(
            update={"kind": SpanKind.WARMUP, "revisit": revisit(s, 3, 0, None)}
        )
        stat = make_phase([(0, 4 * 10**9, 0, ops)] * 2, name=f"stat-{s:g}")
        block = revisit(s, 4, late, bridge_ns)
        phases += [warm, stat.model_copy(update={"revisit": block, "wire_per_op": w})]
    return make_record(
        *phases,
        scenario="metadata.stat",
        params={"files_per_rank": 1000, "revisit_s": [1.0, 4.0]},
        started_at=T0 + timedelta(minutes=minute),
    )


def answers(records: list[RunRecord]) -> list[str]:
    """The answer lines of `records`, summarized without raw docs, unindented."""
    text = render_answers(build_summary(records), {r.run_id: r for r in records})
    return [line.strip() for line in text.splitlines()[1:-1]]


@pytest.mark.parametrize(
    ("wire", "words"),
    [([0.0, 0.25], ["0", "0.25"]), ([None, None], ["unknown", "unknown"])],
)
def test_revisit_answer_lines(wire: list[float | None], words: list[str]) -> None:
    """Each `stat-<s>` part leads with its op latency p50, and each interval adds
    a line with its wire ops per lookup, `unknown` without client counters, its
    late stats, and its bridge."""
    assert answers([revisit_run(0, wire)]) == [
        (
            "metadata.stat: stat-1 op latency p50 1.00 ms at 2 ranks on 1 node, 1 "
            "repeat, hollow: under 3 repeats; stat-4 op latency p50 4.00 ms at 2 ranks "
            "on 1 node, 1 repeat, hollow: under 3 repeats"
        ),
        (
            f"metadata.stat ranks=2 on {FIXTURE}: revisit every 1 s: wire ops per "
            f"lookup {words[0]}; late 0; bridge 41.0 ms"
        ),
        (
            f"metadata.stat ranks=2 on {FIXTURE}: revisit every 4 s: wire ops per "
            f"lookup {words[1]}; late 0; bridge 41.0 ms"
        ),
    ]


def test_revisit_fields_over_repeats() -> None:
    """A revisit cell sums its repeats' late stats and takes their largest
    bridge, a record without a bridge gives none, and a cell of no revisit has
    neither."""
    records = [
        revisit_run(0, [None, None], late=1, bridge_ns=40 * MS),
        revisit_run(1, [None, None], late=2, bridge_ns=43 * MS),
    ]
    cells = {c.phase: c for c in build_summary(records).cells}
    assert [
        (c.revisit_interval_s, c.revisit_late, c.revisit_bridge_ns)
        for c in cells.values()
    ] == [(1.0, 3, 43 * MS), (4.0, 3, 43 * MS)]
    bare = build_summary([revisit_run(0, [None, None], bridge_ns=None)]).cells
    assert [c.revisit_bridge_ns for c in bare] == [None, None]
    plain = make_record(make_phase([(0, 10**9, 0, 100)], name="stat"))
    (cell,) = build_summary([plain]).cells
    assert (cell.revisit_interval_s, cell.revisit_late) == (None, None)


def test_revisit_table() -> None:
    """The text report gives every phase with a revisit block a row of it."""
    lines = render_text([revisit_run(0, [None, None], late=2)]).splitlines()
    start = lines.index("revisit schedules")
    assert [re.split(r"  +", line) for line in lines[start + 1 : start + 6]] == [
        ["job_id", "phase", "rounds", "due", "done", "late", "response p50"]
        + ["response p99", "bridge"],
        ["-", "warm-1", "3", "6,000", "6,000", "0", "3.10 µs", "9.00 µs", "-"],
        ["-", "stat-1", "4", "8,000", "8,000", "2", "3.10 µs", "9.00 µs", "41.0 ms"],
        ["-", "warm-4", "3", "6,000", "6,000", "0", "3.10 µs", "9.00 µs", "-"],
        ["-", "stat-4", "4", "8,000", "8,000", "2", "3.10 µs", "9.00 µs", "41.0 ms"],
    ]


def write(root: Path, r: RunRecord, phase: str, docs: list[dict[str, Any]]) -> None:
    """Write `r` under `root` with each doc of `docs` as its rank's raw file of
    `phase`."""
    sides = []
    for rank, doc in enumerate(docs):
        path = f"{r.run_id}-workflow/r{rank}-{phase}.json"
        body = json.dumps(doc)
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(body)
        sha = hashlib.sha256(body.encode()).hexdigest()
        sides.append(SideFile(path=path, kind="raw", sha256=sha))
    r = r.model_copy(update={"side_files": sides})
    (root / f"{r.run_id}.json").write_text(r.model_dump_json())


def status_run(minute: int, index: str, op_ns: int) -> RunRecord:
    """A one-rank workflow.git_clone record of 3 statuses of `op_ns` each."""
    return make_record(
        make_phase([(0, 3 * op_ns, 0, 3)], name="status"),
        scenario="workflow.git_clone",
        params={"mode": "status", "index": index},
        started_at=T0 + timedelta(minutes=minute),
    )


def herd_run(minute: int) -> RunRecord:
    """A two-rank workflow.python_import record of 3 imports per rank with
    `herd=true`."""
    return make_record(
        make_phase([(0, 3 * 400 * MS, 0, 3)] * 2, name="import"),
        scenario="workflow.python_import",
        params={"herd": True},
        started_at=T0 + timedelta(minutes=minute),
    )


def test_status_and_herd_lines_from_raw_docs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`prism report` reads the status and herd docs, so each status cell names
    its index and its matched entries, and the herd cell its makespan p50, the
    p50 over ops of each op's slowest rank, 300 ms of 150, 300, and 400 ms."""
    write(
        tmp_path,
        status_run(0, "stale", 9840 * MS),
        "status",
        [{"entries": 20000, "matched": 0}],
    )
    write(
        tmp_path,
        status_run(1, "fresh", 1210 * MS),
        "status",
        [{"entries": 20000, "matched": 20000}],
    )
    herd = [
        {"op_ns": [100 * MS, 300 * MS, 200 * MS]},
        {"op_ns": [150 * MS, 250 * MS, 400 * MS]},
    ]
    write(tmp_path, herd_run(2), "import", herd)
    assert main(["report", str(tmp_path)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [line for line in out if line.startswith("  workflow.")] == [
        (
            "  workflow.git_clone: op latency p50 every point hollow, and none of 2 "
            "has 3 or more repeats and no failed record"
        ),
        (
            f"  workflow.git_clone index=fresh ranks=1 on {FIXTURE}: index fresh, "
            "20,000 of 20,000 entries matched"
        ),
        (
            f"  workflow.git_clone index=stale ranks=1 on {FIXTURE}: index stale, 0 of "
            "20,000 entries matched"
        ),
        (
            "  workflow.python_import: op latency p50 400 ms at 2 ranks on 1 node, 1 "
            "repeat, hollow: under 3 repeats"
        ),
        f"  workflow.python_import ranks=2 on {FIXTURE}: herd makespan p50 300 ms",
    ]


@pytest.mark.parametrize(
    "docs",
    [
        [{"entries": 10, "matched": 0}, None],
        [{"entries": 10, "matched": 0}, {"matched": 0}],
    ],
)
def test_index_fields_need_every_rank_doc(docs: list[dict[str, Any] | None]) -> None:
    """A status cell whose rank lacks a doc, or a doc of `entries`, or that a
    summary without raw docs holds, has no index fields, so a missing count never
    reads as 0, and the cell sums every rank's doc when each has one."""
    r = make_record(
        make_phase([(0, 10**9, 0, 3)] * 2, name="status"),
        scenario="workflow.git_clone",
        params={"mode": "status", "index": "stale"},
    )
    (cell,) = build_summary([r], raws={r.run_id: {"status": docs}}).cells
    assert (cell.index_entries, cell.index_matched) == (None, None)
    (cell,) = build_summary([r]).cells
    assert (cell.index_entries, cell.index_matched) == (None, None)
    whole = [{"entries": 10, "matched": 0}, {"entries": 12, "matched": 0}]
    (cell,) = build_summary([r], raws={r.run_id: {"status": whole}}).cells
    assert (cell.index_entries, cell.index_matched) == (22, 0)


@pytest.mark.parametrize(
    ("params", "line"),
    [
        (
            {"read_fraction": 0.064, "access": "random", "range_bytes": 2**20},
            "reads 0.064 of each file in 1 MiB ranges, random order",
        ),
        (
            {"read_fraction": 0.5, "access": "sequential", "range_bytes": None},
            "reads 0.5 of each file in 4 KiB ranges, sequential order",
        ),
        ({"read_fraction": 1.0, "access": "sequential", "range_bytes": None}, None),
    ],
)
def test_sparse_read_line(params: dict[str, Any], line: str | None) -> None:
    """A sparse data.read cell names its fraction, its range, `block_size`
    without `range_bytes`, and its order, and a whole-file cell adds no line."""
    r = make_record(
        make_phase([(0, 10**9, 4 * 2**20, 4)], name="read-1073741824"),
        scenario="data.read",
        params={"file_size": [2**30], "block_size": 4096, **params},
    )
    found = answers([r])[1:]
    assert found == (
        [] if line is None else [f"data.read ranks=1 on {FIXTURE}: {line}"]
    )


def test_sparse_read_line_once_for_every_size() -> None:
    """The `list` phase reads no ranges, so its cell has no sparse line, nor has
    a phase of a read's name in another scenario, and the read cells of two
    sizes, whose label names no phase, give the line once."""
    r = make_record(
        make_phase([(0, 10**9, 0, 40)], name="list"),
        make_phase([(0, 10**9, 4 * 2**20, 4)], name="read-1073741824"),
        make_phase([(0, 10**9, 4 * 2**20, 4)], name="read-2147483648"),
        scenario="data.read",
        params={"file_size": [2**30, 2**31], "list": True, "read_fraction": 0.5},
    )
    line = "reads 0.5 of each file in 1 MiB ranges, sequential order"
    cells = {c.phase: c for c in build_summary([r]).cells}
    assert {phase: mode_text(c, r.params) for phase, c in cells.items()} == {
        "list": None,
        "read-1073741824": line,
        "read-2147483648": line,
    }
    fio = cells["read-1073741824"].model_copy(update={"scenario": "fio.job"})
    assert mode_text(fio, r.params) is None
    assert answers([r])[1:] == [f"data.read ranks=1 on {FIXTURE}: {line}"]


def test_reap_leads_with_its_p50() -> None:
    """The `reap` phase of `swarm.publish`, whose rate holds the barriers and the
    evaluators' work of its lockstep rounds, leads its answer with its op latency
    p50, as `publish` does, while `evaluate` leads with its rate."""
    r = make_record(
        make_phase([(0, 400 * MS, 4096, 4), (0, 400 * MS, 0, 0)], name="publish"),
        make_phase([(0, 400 * MS, 0, 0), (0, 400 * MS, 4096, 4)], name="evaluate"),
        make_phase([(0, 800 * MS, 0, 4), (0, 800 * MS, 0, 0)], name="reap"),
        scenario="swarm.publish",
        params={"reap": True},
    )
    assert answers([r])[0] == (
        "swarm.publish: publish op latency p50 100 ms at 2 ranks on 1 node, 1 "
        "repeat, hollow: under 3 repeats; evaluate 10.0 ops/s at 2 ranks on 1 node, "
        "1 repeat, hollow: under 3 repeats; reap op latency p50 200 ms at 2 ranks "
        "on 1 node, 1 repeat, hollow: under 3 repeats"
    )
