# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Records for the graph catalog tests, one builder per family on
`support.records`: each returns the records of one system at a rate `scale`, so two
systems with different scales give a clean, ranked pair. `report` runs them
through `prism report --out` and returns the output directory, and
`graphs_report` does so with only the outputs that a test of the graphs page
reads."""

from __future__ import annotations

import json
import re
from datetime import timedelta
from itertools import count
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import BaseModel

from prism_bench import export
from prism_bench.cli import main
from prism_bench.dashboard.glossary import render_glossary
from prism_bench.dashboard.graphs_page import render_graphs
from prism_bench.errors import ErrorKind
from prism_bench.record import (
    ClientCounters,
    ErrorInfo,
    RunRecord,
    ScanLatency,
    ScanRecord,
    SemanticsCheck,
)
from prism_bench.scenarios import load_scenario
from support.fake_dom import charts
from support.node import find_node
from support.records import T0, make_phase, make_record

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
    duration_ns: int = SECOND,
    nbytes: int = 0,
    params: dict[str, Any] | None = None,
    semantics: tuple[SemanticsCheck, ...] = (),
    skipped: bool = False,
    scans: ScanRecord | None = None,
) -> RunRecord:
    """A `scenario` record of `ranks` ranks spread evenly over `nodes` nodes, each
    rank doing `ops` ops and `nbytes` bytes in `duration_ns`, its phase holding
    `scans`, with the `workload` that this build's scenario declares, as a run
    records it."""
    hour = next(_hours)
    start = T0 + timedelta(hours=hour)
    per = ranks // nodes
    measured = make_phase(
        [(i // per, duration_ns, nbytes, ops) for i in range(ranks)],
        name=phase,
        started_at=start,
    )
    record = make_record(
        measured.model_copy(update={"scans": scans}),
        scenario=scenario,
        params=params or {},
        run_id=f"c{hour}",
        started_at=start,
        semantics=semantics,
        status="skipped" if skipped else "ok",
        error=ErrorInfo(kind=ErrorKind.MISSING_DEPENDENCY, message="no", rank=0)
        if skipped
        else None,
    )
    return record.model_copy(update={"workload": load_scenario(scenario).workload})


def repeats(n: int, *args: Any, **kwargs: Any) -> list[RunRecord]:
    """`n` records of one cell, so its mark is solid from 3."""
    return [rec(*args, **kwargs) for _ in range(n)]


def check(
    prop: str, promised: bool, checked: int, violations: int = 0, timed_out: int = 0
) -> SemanticsCheck:
    return SemanticsCheck.model_validate(
        {
            "property": prop,
            "promised": promised,
            "checked": checked,
            "violations": violations,
            "timed_out": timed_out,
            "example": "rank 1 saw 41 after 40" if violations else None,
        }
    )


def checkpoint(scale: int) -> list[RunRecord]:
    """dcp_save on cpu and cuda at 2r·2n and 8r·2n, 5 events a rank, so 10 and 40
    ops a repeat; torch_save with writer rank0 and all_ranks."""
    out = []
    for device in ("cpu", "cuda"):
        for ranks in (2, 8):
            out += repeats(
                3,
                "checkpoint.dcp_save",
                "save",
                ranks,
                2,
                5,
                duration_ns=SECOND * ranks // scale,
                nbytes=2**30 // ranks,
                params={"device": device, "target_bytes": 2**30},
            )
    for writer, ns in (("rank0", SECOND), ("all_ranks", 2 * SECOND)):
        out += repeats(
            3,
            "checkpoint.torch_save",
            "save",
            2,
            2,
            5,
            duration_ns=ns // scale,
            nbytes=2**30,
            params={"writer": writer},
        )
    return out


def data(scale: int) -> list[RunRecord]:
    """data.read at 64 KiB, 1 MiB, and 64 MiB, buffered and direct, at 2r·2n and
    8r·2n."""
    out = []
    for size, files in ((64 * 1024, 1000), (MIB, 200), (64 * MIB, 10)):
        for mode in ("buffered", "direct"):
            for ranks in (2, 8):
                out += repeats(
                    3,
                    "data.read",
                    f"read-{size}",
                    ranks,
                    2,
                    files * scale,
                    nbytes=files * scale * size,
                    params={"file_size": [size], "io_mode": mode},
                )
    return out


def metadata(scale: int) -> list[RunRecord]:
    """create with `fsync_dir` false and true at 2r·2n and 8r·2n, 1,000 ops a rank
    a second at rate `scale`."""
    out = []
    for fsync in (False, True):
        for ranks in (2, 8):
            out += repeats(
                3,
                "metadata.create",
                "create",
                ranks,
                2,
                1000 * scale // (2 if fsync else 1),
                params={"fsync_dir": fsync, "layout": "shared"},
            )
    return out


def coord(scale: int, violations: int = 0) -> list[RunRecord]:
    """coord.lock at 2r·2n and 8r·2n with a promised `fcntl_exclusion` of 1,000
    checks a record and `violations` broken; coord.append with an unpromised
    violation."""
    out = []
    for ranks in (2, 8):
        out += repeats(
            3,
            "coord.lock",
            "lock",
            ranks,
            2,
            500 * scale,
            semantics=(check("fcntl_exclusion", True, 1000, violations),),
        )
    out += repeats(
        3,
        "coord.append",
        "append",
        2,
        2,
        500,
        semantics=(check("append_atomic", False, 400, 3),),
    )
    return out


def swarm(scale: int) -> list[RunRecord]:
    """swarm.sqlite private + WAL, host + WAL, and shared + DELETE at 2r·2n, 500
    commits a rank."""
    out = []
    for share, journal, ns in (
        ("private", "wal", SECOND),
        ("host", "wal", 2 * SECOND),
        ("file", "delete", 3 * SECOND),
    ):
        out += repeats(
            3,
            "swarm.sqlite",
            "txn",
            2,
            2,
            500,
            duration_ns=ns // scale,
            params={"share": share, "journal": journal},
        )
    return out


def workflow(scale: int, reflink: bool) -> list[RunRecord]:
    """copy_tree by copy, copy_file_range, and hardlink at 2r·2n, 5 copies a
    rank, and reflink skipped as `missing_dependency` unless `reflink`."""
    out = []
    for method, ns in (("copy", 4), ("copy_file_range", 2), ("hardlink", 1)):
        out += repeats(
            3,
            "workflow.copy_tree",
            "copy",
            2,
            2,
            5,
            duration_ns=ns * SECOND // scale,
            nbytes=5 * MIB if method != "hardlink" else 0,
            params={"method": method},
        )
    out.append(
        rec(
            "workflow.copy_tree",
            "copy",
            2,
            2,
            5,
            params={"method": "reflink"},
            skipped=not reflink,
        )
    )
    return out


def checkpoint_load(scale: int) -> list[RunRecord]:
    """dcp_load_full at 2r·2n, every rank reading the 1 GiB checkpoint in 1 s at
    rate `scale`."""
    return repeats(
        3,
        "checkpoint.dcp_load_full",
        "load",
        2,
        2,
        5,
        nbytes=2**30 * scale,
        params={"target_bytes": 2**30},
    )


def fio(scale: int) -> list[RunRecord]:
    """A seq job's 64k and 1m sections and a 4k tiny section at 1r·1n,
    each one op of `scale` GiB in 1 s."""
    out = []
    for section in ("seqread-64k", "seqread-1m", "tiny-4k"):
        out += repeats(
            3, "fio.job", section, 1, 1, 1, nbytes=2**30 * scale, params={"job": "seq"}
        )
    return out


def mixed_fio(
    section: str | None, *plain: str, job: str = "tiny", run_id: str | None = None
) -> RunRecord:
    """Rename the fixture's mixed section and copy it without directions for
    each plain section. `section=None` leaves the mixed section out. All the
    sections use 64 KiB requests."""
    path = Path(__file__).resolve().parents[1] / "fixtures/records/fio-mixed.json"
    record = RunRecord.model_validate_json(path.read_text())
    (phase,) = record.phases
    return record.model_copy(
        update={
            "params": {"job": job},
            "run_id": run_id if run_id is not None else record.run_id,
            "phases": [
                *(
                    [phase.model_copy(update={"name": section})]
                    if section is not None
                    else []
                ),
                *(
                    phase.model_copy(update={"name": name, "directions": None})
                    for name in plain
                ),
            ],
        }
    )


def metadata_more(scale: int) -> list[RunRecord]:
    """mkdir_tree at 2r·2n with 340 dirs a rank, so 680 ops a repeat, and list
    unpaced and paced at `scan_rate` 1000 at 2r·2n, whose 3 repeats' scan p50s are
    500, 1,000, and 3,000 µs over `scale`."""
    out = repeats(3, "metadata.mkdir_tree", "mkdir_tree", 2, 2, 340 * scale)
    out += repeats(3, "metadata.list", "list", 2, 2, 100 * scale)
    for p50 in (500_000, 1_000_000, 3_000_000):
        scans = ScanRecord(
            scan_rate=1000,
            due=2000,
            done=2000,
            entries=20_000,
            scans_per_s=1000,
            response=ScanLatency(
                p50_ns=p50 // scale, p90_ns=2 * p50 // scale, p99_ns=3 * p50 // scale
            ),
            per_entry=ScanLatency(p50_ns=1000, p90_ns=2000, p99_ns=3000),
            md_ops_per_s=None,
        )
        out.append(
            rec(
                "metadata.list",
                "list",
                2,
                2,
                1000,
                params={"scan_rate": 1000},
                scans=scans,
            )
        )
    return out


def visibility(scale: int) -> list[RunRecord]:
    """coord.visibility at 2r·2n with `timeout_s` 10 and `poll_interval_ms` 100,
    200 rounds a rank, its promise checked 400 times a record."""
    return repeats(
        3,
        "coord.visibility",
        "visibility",
        2,
        2,
        200 * scale,
        params={"timeout_s": 10, "poll_interval_ms": 100},
        semantics=(check("visible_within_timeout", True, 400),),
    )


def agent(scale: int) -> list[RunRecord]:
    """agent.session with `agents_per_rank` 1 and 4 at 8 agents, 8r·2n and
    2r·2n, its steady phase 1,000 steps an agent at rate `scale`."""
    out = []
    for ranks, per in ((8, 1), (2, 4)):
        out += repeats(
            3,
            "agent.session",
            "steady",
            ranks,
            2,
            1000 * per * scale,
            params={"agents_per_rank": per, "share": "private"},
        )
    return out


def swarm_checkout(scale: int) -> list[RunRecord]:
    """swarm.checkout at 2r·2n and 8r·2n, one fork an experimenter, so 2 and 8
    ops a repeat."""
    out = []
    for ranks in (2, 8):
        out += repeats(
            3,
            "swarm.checkout",
            "fork",
            ranks,
            2,
            1,
            duration_ns=SECOND // scale,
            params={"experiments_per_rank": 1},
        )
    return out


def controls(scale: int) -> list[RunRecord]:
    """selftest.sleep at 1r·1n, 100 sleeps of 1 ms."""
    del scale
    return repeats(3, "selftest.sleep", "sleep", 1, 1, 100, duration_ns=SECOND // 10)


def paced_list(ops: int, done: int) -> list[RunRecord]:
    """Three paced list repeats at 2r·2n whose `ops` scans take p50 0.5 ms, p90
    1 ms, and p99 1,200,000, 1,640,000, and 2,000,000 ns from scan start, and
    whose `done` scans answer in p50 1 ms, p90 2 ms, and p99 4,100,000,000,
    3,000,000,000, and 3,370,000,000 ns from their due time. Every p99 is written
    even under its floor, so the page must drop it itself."""
    out = []
    records = repeats(
        3, "metadata.list", "list", 2, 2, ops // 2, params={"scan_rate": 1000}
    )
    p99s = zip(
        (1_200_000, 1_640_000, 2_000_000),
        (4_100_000_000, 3_000_000_000, 3_370_000_000),
        strict=True,
    )
    for r, (scan_p99, response_p99) in zip(records, p99s, strict=True):
        scans = ScanRecord(
            scan_rate=1000,
            due=done,
            done=done,
            entries=10 * done,
            scans_per_s=1000,
            response=ScanLatency(
                p50_ns=1_000_000, p90_ns=2_000_000, p99_ns=response_p99
            ),
            per_entry=ScanLatency(p50_ns=1000, p90_ns=2000, p99_ns=3000),
            md_ops_per_s=None,
        )
        (phase,) = r.phases
        latency = phase.latency.model_copy(
            update={"p50_ns": 500_000, "p90_ns": 1_000_000, "p99_ns": scan_p99}
        )
        phase = phase.model_copy(update={"latency": latency, "scans": scans})
        out.append(r.model_copy(update={"phases": [phase]}))
    return out


def board(ops: int) -> list[RunRecord]:
    """Three swarm.board repeats at 2r·2n whose `ops` poll times take p50
    1 ms, p90 3 ms, p99 5 ms, and max 9 ms. The p99 is written even under its
    floor, so the page must drop it itself."""
    out = []
    params = {"poll_interval_ms": 100, "timeout_s": 10}
    for r in repeats(3, "swarm.board", "visibility", 2, 2, ops // 2, params=params):
        (phase,) = r.phases
        ms = {"p50_ns": 1, "p90_ns": 3, "p99_ns": 5, "max_ns": 9}
        latency = phase.latency.model_copy(update={k: v * 10**6 for k, v in ms.items()})
        phase = phase.model_copy(update={"latency": latency})
        out.append(r.model_copy(update={"phases": [phase]}))
    return out


def cached_stat_records() -> dict[str, list[RunRecord]]:
    """Three repeats at 1, 2, and 4 nodes with two ranks and 200 lookups per node.
    On NFS the median RPC counts are 1, 4, and 16. At two nodes an NFS lookup
    takes 13.1 µs and a local lookup takes 10.1 µs.
    """
    systems: dict[str, list[RunRecord]] = {"nfs": [], "xfs": []}
    for system, records in systems.items():
        for nodes in (1, 2, 4):
            ns = (10_100 if system == "nfs" else 7_100) + 1500 * nodes
            phase = make_phase(
                [(node, ns * 100, 0, 100) for node in range(nodes) for _ in range(2)],
                name="stat",
            )
            for i in range(3):
                client = (
                    [
                        ClientCounters(
                            node=node,
                            op_class="metadata",
                            rpc_ops=i * nodes**2 if node == 0 else 0,
                        )
                        for node in range(nodes)
                    ]
                    if system == "nfs"
                    else None
                )
                records.append(
                    make_record(
                        phase.model_copy(update={"client": client}),
                        scenario="metadata.stat",
                        run_id=f"{system}-{nodes}-{i}",
                        fs_type="nfs4" if system == "nfs" else "xfs",
                    )
                )
    return systems


def list_cells(
    root: Path,
    cells: dict[str, list[tuple[int, int, int, int, int]]],
    *,
    fresh: bool = False,
) -> Path:
    """A report of unpaced metadata.list per system: each cell's ranks, nodes,
    files per rank, ops a rank, and phase duration in ns, 3 repeats each."""
    return report(
        root,
        **{
            name: [
                r
                for ranks, nodes, files, ops, ns in rows
                for r in repeats(
                    3,
                    "metadata.list",
                    "list",
                    ranks,
                    nodes,
                    ops,
                    duration_ns=ns,
                    params={
                        "files_per_rank": files,
                        **({"fresh": True} if fresh else {}),
                    },
                )
            ]
            for name, rows in cells.items()
        },
    )


def report(root: Path, **runs: list[RunRecord]) -> Path:
    """Write each system's records under `root/<name>`, run `prism report` on them
    with `--out root/out`, and return `root/out`."""
    argv = ["report"]
    for name, records in runs.items():
        (root / name).mkdir(parents=True)
        for r in records:
            (root / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={root / name}"]
    assert main([*argv, "--out", str(root / "out"), "--json"]) == 0
    return root / "out"


def graphs_report(root: Path, **runs: list[RunRecord]) -> Path:
    """`report`, with only `summary.json`, `disclosure.json`, and the explorer's
    graphs page and glossary in `root/out`, for a test that reads only those. The
    CSV tables, the evidence and entry pages, and the explorer's index, run, job,
    and compare pages are not written, so a test that reads one fails on the missing
    file."""

    def graphs_only(runs: Any, summary: Any, out: Path, each: Any) -> list[Path]:
        (out / "explorer").mkdir(exist_ok=True)
        pages = {
            "graphs.html": render_graphs(runs, summary, out.name),
            "glossary.html": render_glossary(),
        }
        for name, text in pages.items():
            (out / "explorer" / name).write_text(text)
        return []

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(export, "write_csv", lambda summary, out, *, doc=None: [])
        patch.setattr(export, "write_html", lambda summary, out, disclosure: [])
        patch.setattr(export, "write_explorer", graphs_only)
        return report(root, **runs)


def replicate(out: Path) -> Path:
    """Rewrite the graphs page that `prism report --out out` wrote from records
    alone so that every cell replicates, as a page of campaigns that agree
    within their A/A band would read, and return `out`. Tests of the comparison
    rule's other conditions use it, so that a clean pair ranks."""
    page = out / "explorer" / "graphs.html"
    text = page.read_text()
    page.write_text(text.replace('"unreplicated":"1 campaign"', '"unreplicated":null'))
    return out


def row_chart_gaps(out: Path) -> list[str]:
    """Return each row chart of the graphs page at `out`, with a system, that
    has rows of that system at a placement where the Overview selection of its
    part shows a cell of that system, but no row there that draws that cell's
    pin. The page opens each system of a row chart on the row that draws its own
    cell of the selection, so without such a row the chart would show another
    held value's cell, or none, beside that system's tile."""
    page = (out / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page, re.DOTALL)
    assert found
    view = json.loads(found.group(1))
    gaps = []
    for b in view["benchmarks"]:
        for p in b["parts"]:
            sels = view["overview"]["selections"].get(f"{b['name']}:{p['id']}", {})
            for d in [p["lead"], *p["support"]]:
                spec = d["spec"]
                if "rows" not in spec:
                    continue
                for sel in sels.values():
                    place = sel["place"]
                    here = [r for r in spec["rows"] if r.get("place") == place]
                    for c in (sel["row"] or {"cells": []})["cells"]:
                        if not c["value"] or not c["pin"]:
                            continue
                        marks = [m for r in here for m in r.get("marks", [])]
                        mine = [m for m in marks if m["system"] == c["system"]]
                        if mine and not any(m["pin"] == c["pin"] for m in mine):
                            gaps.append(
                                f"{b['name']}:{p['id']} {spec['title']} {place} "
                                f"{c['system']}"
                            )
    return gaps


def view_of(row: dict[str, Any] | BaseModel, *shown: str) -> dict[str, Any] | None:
    """Return the view of scoreboard row `row`, a `ScoreRow` or its JSON as the
    graphs page holds it, for the systems `shown`, as the page's comparison rule,
    `charts.rowView` in chart.js, gives it under node: the ranked members, the
    reason when only replication blocks ranking, the confounds, and the moved
    params, None when no shown system has a cell. Skips the test without node,
    and fails when `PRISM_NODE` names no executable."""
    if find_node() is None:
        pytest.skip("needs node: set PRISM_NODE or put node on PATH")
    doc = row.model_dump(mode="json") if isinstance(row, BaseModel) else row
    found: dict[str, Any] | None = charts(
        f"charts.rowView({json.dumps(doc)}, {json.dumps(list(shown))})"
    )
    return found


def identity_records(
    kind: Literal["mixed", "jobs", "checkout"], *, packaged_job: str = "tiny"
) -> list[RunRecord]:
    """Return three one-second repeats per cell on an idle client, one rank per node.

    Mixed records change version across placements for create and across fio jobs.
    Jobs records hold the fio version and build fixed. Checkout records put the
    older version's one-op latency below its p50 floor.
    """
    records: list[RunRecord] = []

    def add(
        scenario: str,
        phase: str,
        ranks: int,
        ops: int,
        version: int,
        digest: str,
        *,
        job: str | None = None,
    ) -> None:
        for _ in range(3):
            record = rec(
                scenario,
                phase,
                ranks,
                ranks,
                ops,
                nbytes=ops * 4096 if job is not None else 0,
                params={"job": job} if job is not None else None,
            )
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

    if kind == "checkout":
        add("swarm.checkout", "fork", 1, 1, 12, "aaaaaaaaaaaa")
        add("swarm.checkout", "fork", 2, 10, 13, "bbbbbbbbbbbb")
        return records

    if kind == "mixed":
        add("metadata.create", "create", 2, 1000, 4, "aaaaaaaaaaaa")
        for ranks in (4, 8):
            add("metadata.create", "create", ranks, 1000, 5, "bbbbbbbbbbbb")

    for ranks, job, ops, version, digest in (
        (2, packaged_job, 500 * 2, 8, "aaaaaaaaaaaa"),
        (4, packaged_job, 500 * 4, 8, "aaaaaaaaaaaa"),
        (8, "/jobs/x-rand-b.fio", 1000, 9, "cccccccccccc"),
        (8, "/jobs/x-rand-a.fio", 2000, 9, "cccccccccccc"),
    ):
        if kind == "jobs":
            version, digest = 9, "aaaaaaaaaaaa"
        add("fio.job", "write-iops", ranks, ops, version, digest, job=job)
    return records
