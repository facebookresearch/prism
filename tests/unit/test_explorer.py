# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The run explorer that `prism report --out` builds: one `ExplorerRun` per run with
every slice its records hold, "not recorded" for an older record's missing slices, the
run index with its facts, and unique run ids."""

import json
import re
import subprocess
from datetime import timedelta
from html import unescape
from pathlib import Path
from typing import Any

import pytest
from support.explorer_runs import built_runs
from support.fake_dom import dom
from support.node import find_node, needs_node
from support.records import T0, make_phase, make_record
from test_agent_cost import Runs
from test_agent_cost import summary as agent_summary

from prism_bench.cli import main
from prism_bench.dashboard.compare_page import render_compare
from prism_bench.dashboard.explorer import ExplorerRun, build_explorer, render_index
from prism_bench.errors import ErrorKind
from prism_bench.measure import SpanKind
from prism_bench.plan.model import NeighborSpec
from prism_bench.record import (
    ClientCounters,
    ErrorInfo,
    HistogramRecord,
    IntervalRecord,
    MountState,
    NodeCounters,
    NodeFacts,
    NodeMount,
    RunRecord,
    ScanLatency,
    ScanRecord,
    SideFile,
    TargetInfo,
    WorkloadInfo,
)
from prism_bench.summary import build_summary

RECORDS = Path(__file__).resolve().parents[1] / "fixtures" / "records"
FIO = RECORDS / "fio-mixed.json"
SHARES = [(0, 10**9, 4096, 4), (0, 10**9, 4096, 4)]
INTERVALS = IntervalRecord(
    width_ns=5 * 10**8,
    ops=[4, 4],
    bytes=[4096, 4096],
    errors={},
    latency_p50_ns=[250_000_000, 250_000_000],
    latency_p99_ns=[250_000_000, 250_000_000],
)
COUNTERS = NodeCounters(node=0, cpu_busy_pct=12.5, net=None, mem_used_bytes=2**30)
CLIENT = ClientCounters(node=0, op_class="data", rpc_ops=8, rpc_retrans=0)
MOUNT = MountState(node=0, unread={"statfs": "statvfs of /mnt/a raised ESTALE"})
FACTS = NodeFacts(
    node=0,
    kernel="6.1.0",
    cpu_model="EPYC",
    cpus=8,
    mem_total_bytes=2**34,
    nic_speeds_mbps={"eth0": 25000},
    mounts=[NodeMount(source="10.0.0.1:/home", options={})],
)
WORKLOAD = WorkloadInfo(
    op_unit="one whole-file write",
    synchronized=False,
    param_scale={"files_per_rank": "per_rank"},
)


def fresh(record: RunRecord) -> RunRecord:
    """Return `record` with the node facts, side files, and workload that PRISM
    puts in its records."""
    side = SideFile(
        path=f"{record.run_id}.ranks.json.gz", kind="ranks", sha256="0" * 64
    )
    return record.model_copy(
        update={"node_facts": [FACTS], "side_files": [side], "workload": WORKLOAD}
    )


def nfs_write(run_id: str, hours: int, server: str, full: bool) -> RunRecord:
    """Return an NFS `data.write` record with a warmup before its measured phase,
    and with every slice an older record lacks when `full`."""
    start = T0 + timedelta(hours=hours)
    phase = make_phase(SHARES, name="write-4096", started_at=start)
    warmup = make_phase(SHARES, name="warmup", kind=SpanKind.WARMUP, started_at=start)
    if full:
        phase = phase.model_copy(
            update={
                "intervals": INTERVALS,
                "node_counters": [COUNTERS],
                "client": [CLIENT],
                "mount_state": [MOUNT],
            }
        )
    record = make_record(
        warmup,
        phase,
        params={"files_per_rank": 4},
        run_id=run_id,
        started_at=start,
        path="/mnt/a",
        fs_type="nfs4",
        facts=False,
    )
    target = TargetInfo(
        path_template="/mnt/a",
        path="/mnt/a",
        fs_type="nfs4",
        block_size=4096,
        direct_io_supported=None,
        mount_source=f"{server}:/home",
        mount_options={},
    )
    record = record.model_copy(update={"target": target, "client_idle": full})
    return fresh(record) if full else record


def explore(record: RunRecord) -> ExplorerRun:
    """Return the one run of `record`'s explorer, its file named after its run id."""
    (run,) = build_explorer(build_summary([record]), {f"{record.run_id}.json": record})
    return run


def write(directory: Path, *records: RunRecord) -> str:
    directory.mkdir()
    for r in records:
        (directory / f"{r.run_id}.json").write_text(r.model_dump_json())
    return str(directory)


@pytest.fixture
def two_run_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> tuple[Path, list[ExplorerRun]]:
    """Write the explorer of run `a`, two NFS writes from hosts h0 and h1 through two
    server addresses, one with every slice and one with degraded timing, a failed
    write on a busy client, and a skipped read, and run `b`, an older fio record."""
    failed = nfs_write("a-failed", 3, "10.0.0.1", full=False).model_copy(
        update={
            "status": "failed",
            "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=1),
        }
    )
    skipped = nfs_write("a-skipped", 2, "10.0.0.1", full=False).model_copy(
        update={
            "scenario": "data.read",
            "status": "skipped",
            "client_idle": None,
            "error": ErrorInfo(
                kind=ErrorKind.MISSING_DEPENDENCY, message="no direct IO", rank=None
            ),
        }
    )
    a2 = nfs_write("a2", 1, "10.0.0.2", full=False)
    on_h1 = a2.ranks.model_copy(update={"nodes": ["h1"], "node_hosts": ["h1"]})
    degraded = a2.phases[1].model_copy(update={"timing_quality": "degraded"})
    a = write(
        tmp_path / "a",
        nfs_write("a1", 0, "10.0.0.1", full=True),
        a2.model_copy(update={"ranks": on_h1, "phases": [a2.phases[0], degraded]}),
        failed,
        skipped,
    )
    out = tmp_path / "out"
    argv = ["report", "--run", f"a={a}", "--run", f"b={FIO}", "--out", str(out)]
    with built_runs() as runs:
        assert main([*argv, "--json"]) == 0
    written = json.loads(capsys.readouterr().out)["written"]
    assert [w for w in written if w.startswith("explorer/")] == [
        "explorer/compare.html",
        "explorer/glossary.html",
        "explorer/graphs.html",
        "explorer/index.html",
        "explorer/job.html",
        "explorer/jobs/fio.job-20260928T120000Z-0000000b.js",
        "explorer/run.html",
    ]
    return out / "explorer", runs


@pytest.fixture
def two_runs(two_run_report: tuple[Path, list[ExplorerRun]]) -> Path:
    explorer, _ = two_run_report
    return explorer


def doc(runs: list[ExplorerRun], run_id: str) -> dict[str, Any]:
    run = next(r for r in runs if r.id == run_id)
    return run.model_dump(mode="json", by_alias=True)


def test_run_document_holds_every_slice(
    two_run_report: tuple[Path, list[ExplorerRun]],
) -> None:
    _, runs = two_run_report
    a = doc(runs, "a")
    assert (a["schema"], a["id"], a["name"]) == ("prism.explorer/v2", "a", "a")
    assert a["targets"] == [
        {
            "fs_type": "nfs4",
            "export": "/home",
            "path": "/mnt/a",
            "servers": ["10.0.0.1", "10.0.0.2"],
        },
    ]
    assert (a["hosts"], a["benchmarks"]) == (["h0", "h1"], ["data.read", "data.write"])
    assert (a["started_at"], a["finished_at"]) == (
        "2026-10-01T12:00:00.000000Z",
        "2026-10-01T15:00:02.000000Z",
    )
    assert a["health"] == {
        "records": 4,
        "finished": 2,
        "failed": 1,
        "skipped": 1,
        "without_final_findings": 0,
        "with_kept_defect": 0,
        "superseded": 0,
        "wrong_work": 0,
        "client_busy": 2,
        "client_idle": 1,
        "phases": 2,
        "degraded": 1,
    }
    assert a["recorded"] == {
        "histogram": "all",
        "intervals": "some",
        "node_counters": "some",
        "mount_state": "some",
        "node_facts": "some",
        "side_files": "some",
        "workload": "some",
    }
    assert sorted(f["kind"] for f in a["findings"]) == [
        "client not idle",
        "degraded timing",
        "few repeats",
        "run failed",
        "run skipped",
        "server addresses",
    ]
    assert [r["summary"]["run_id"] for r in a["records"]] == [
        "a1",
        "a2",
        "a-skipped",
        "a-failed",
    ]
    assert a["records"][0]["node_facts"][0]["kernel"] == "6.1.0"
    assert a["records"][0]["side_files"][0]["path"] == "a1.ranks.json.gz"
    assert a["records"][0]["summary"]["workload"]["op_unit"] == "one whole-file write"
    a2 = a["records"][1]
    assert (a2["node_facts"], a2["side_files"], a2["summary"]["workload"]) == (
        None,
        None,
        None,
    )
    (cell,) = a["cells"]
    assert (cell["summary"]["phase"], cell["params"]) == (
        "write-4096",
        {"files_per_rank": 4},
    )
    first, second = cell["repeats"]
    assert (first["summary"]["run_id"], second["summary"]["run_id"]) == ("a1", "a2")
    # Each op took 1 s / 4 = 250,000,000 ns, which falls in bucket
    # 32 * 22 + (250,000,000 >> 22) = 763 under log2-linear-32 (docs/record.md).
    assert first["latency"]["histogram"] == {
        "scheme": "log2-linear-32",
        "counts": {"763": 8},
    }
    assert first["phase_index"] == 1
    assert first["intervals"]["ops"] == [4, 4]
    assert first["node_counters"][0]["cpu_busy_pct"] == 12.5
    assert first["client"] == [
        {
            "node": 0,
            "target": None,
            "op_class": "data",
            "rpc_ops": 8,
            "rpc_retrans": 0,
            "queue_mean_ns": None,
            "rtt_mean_ns": None,
            "exe_mean_ns": None,
            "calls": None,
            "llite": None,
            "llite_unreadable": None,
            "ldlm": None,
            "mdc_max_rpcs_in_flight": None,
            "per_call": None,
            "interval_ns": None,
            "rpc_depth_mean": None,
        }
    ]
    assert first["mount_state"] == [
        {
            "node": 0,
            "target": None,
            "statfs_before": None,
            "statfs_after": None,
            "state_calls": None,
            "events": None,
            "transports": None,
            "osc": None,
            "unread": {"statfs": "statvfs of /mnt/a raised ESTALE"},
        }
    ]
    assert (second["intervals"], second["node_counters"], second["mount_state"]) == (
        None,
        None,
        None,
    )


def test_old_record_reads_not_recorded(
    two_run_report: tuple[Path, list[ExplorerRun]],
) -> None:
    """The older fio record lacks every slice but the 100 ms series, which a phase
    that fio timed never holds, and its read and write rows are not phases."""
    two_runs, runs = two_run_report
    b = doc(runs, "b")
    assert b["recorded"] == {
        "histogram": "none",
        "intervals": "n/a",
        "node_counters": "none",
        "mount_state": "none",
        "node_facts": "none",
        "side_files": "none",
        "workload": "none",
    }
    assert b["health"] == {
        "records": 1,
        "finished": 1,
        "failed": 0,
        "skipped": 0,
        "without_final_findings": 0,
        "with_kept_defect": 0,
        "superseded": 0,
        "wrong_work": 0,
        "client_busy": 0,
        "client_idle": 0,
        "phases": 1,
        "degraded": 0,
    }
    assert [r["node_facts"] for r in b["records"]] == [None]
    assert [f["kind"] for f in b["findings"]] == ["few repeats"]
    html = (two_runs / "index.html").read_text()
    assert (
        "<td>Not recorded: latency histograms, node counters, client causes, node "
        "facts, side files, op meaning</td>"
    ) in html


def test_fio_directions_keep_their_latency() -> None:
    """A read or write cell of a fio phase holds its direction's latency, and only the
    phase's `all` cell holds the phase's intervals and mount state."""
    fio = RunRecord.model_validate_json(FIO.read_text())
    whole = IntervalRecord(
        width_ns=10**9,
        ops=[125000],
        bytes=[8192000000],
        errors={},
        latency_p50_ns=[768000],
        latency_p99_ns=[None],
    )
    phase = fio.phases[0].model_copy(
        update={"intervals": whole, "mount_state": [MOUNT]}
    )
    fio = fio.model_copy(update={"phases": [phase]})
    run = explore(fio)
    repeats = {c.summary.direction: c.repeats[0] for c in run.cells}
    # fio-mixed.json's phase and its two directions have these p50s.
    assert {
        d: (r.latency.p50_ns, r.intervals, r.mount_state) for d, r in repeats.items()
    } == {
        "all": (768000, whole, [MOUNT]),
        "read": (384000, None, None),
        "write": (1024000, None, None),
    }


def test_scan_phase_keeps_its_scans() -> None:
    """A paced `metadata.list` phase's repeat holds the phase's `scans`."""
    scans = ScanRecord(
        scan_rate=10.0,
        due=10,
        done=9,
        entries=180,
        scans_per_s=9.0,
        response=ScanLatency(p50_ns=5_000_000, p90_ns=9_000_000, p99_ns=None),
        per_entry=ScanLatency(p50_ns=250_000, p90_ns=450_000, p99_ns=None),
        md_ops_per_s=None,
    )
    phase = make_phase(SHARES, name="list").model_copy(update={"scans": scans})
    record = make_record(phase, scenario="metadata.list")
    run = explore(record)
    (repeat,) = run.model_dump(mode="json")["cells"][0]["repeats"]
    assert repeat["scans"] == {
        "scan_rate": 10.0,
        "due": 10,
        "done": 9,
        "entries": 180,
        "scans_per_s": 9.0,
        "response": {"p50_ns": 5_000_000, "p90_ns": 9_000_000, "p99_ns": None},
        "per_entry": {"p50_ns": 250_000, "p90_ns": 450_000, "p99_ns": None},
        "md_ops_per_s": None,
    }


def fresh_neighbor() -> RunRecord:
    """A fresh write beside a write neighbor, whose phase has no node counters and
    no mount state."""
    victim = [
        make_phase(SHARES, name="write-4096", role="victim", pass_=p).model_copy(
            update={
                "intervals": INTERVALS,
                "node_counters": [COUNTERS],
                "mount_state": [MOUNT],
            }
        )
        for p in ("quiet_pre", "contended", "quiet_post")
    ]
    rival = make_phase(SHARES, first_rank=2, name="write-4096", role="neighbor")
    record = make_record(
        *victim,
        rival.model_copy(update={"intervals": INTERVALS}),
        params={"files_per_rank": 4},
    )
    neighbor = NeighborSpec(
        ranks=2, scenario="data.write", params={"files_per_rank": 2}
    )
    return fresh(record.model_copy(update={"neighbor": neighbor}))


def test_neighbor_cell_holds_neighbor_params() -> None:
    record = fresh_neighbor()
    run = explore(record)
    assert {(c.summary.role, c.summary.pass_): c.params for c in run.cells} == {
        ("victim", "quiet_pre"): {"files_per_rank": 4},
        ("victim", "contended"): {"files_per_rank": 4},
        ("victim", "quiet_post"): {"files_per_rank": 4},
        ("neighbor", None): {"files_per_rank": 2},
    }


@pytest.mark.parametrize(
    ("version", "params"),
    [
        (
            2,
            {
                "files_per_rank": 500,
                "scan_rate": None,
                "entries_per_dir": None,
                "dirs": None,
                "fresh": False,
                "dataset_dir": None,
            },
        ),
        (1, {"files_per_rank": 500}),
    ],
)
def test_cell_params_fill_params_added_at_defaults(
    version: int, params: dict[str, Any]
) -> None:
    """A metadata.list record of `scenario_version` 2 shows, at its default, each
    param that metadata.list gained at version 2 without a bump, and keeps the one
    it holds. A version 1 record shows its params as recorded."""
    record = make_record(
        make_phase(SHARES, name="list"),
        scenario="metadata.list",
        params={"files_per_rank": 500},
    )
    (cell,) = explore(record.model_copy(update={"scenario_version": version})).cells
    assert cell.params == params


def test_node_sweep_sub_phases_are_sweeps() -> None:
    """The four sub-phases of an older `node_sweep=1` record on 4 nodes, which the
    summary's cells leave out, are the run's sweeps and its phases."""
    record = RunRecord.model_validate_json((RECORDS / "sweep-4-nodes.json").read_text())
    run = explore(record)
    assert run.cells == []
    # sweep-4-nodes.json's sub-phases have these rates and p50s.
    assert [
        (
            s.summary.sweep_nodes,
            s.phase_index,
            s.summary.throughput_bps,
            s.latency.p50_ns,
        )
        for s in run.sweeps
    ] == [
        ([0], 0, 335544320.0, 25000000),
        ([1], 1, 335544320.0, 25000000),
        ([2], 2, 335544320.0, 25000000),
        ([3], 3, 167772160.0, 50000000),
    ]
    assert (run.health.phases, run.health.degraded) == (4, 0)
    assert run.recorded == {
        "histogram": "none",
        "intervals": "none",
        "node_counters": "none",
        "mount_state": "none",
        "node_facts": "none",
        "side_files": "none",
        "workload": "none",
    }
    assert (
        "<td>1 of 1 records finished<br>Timing good in all 4 phases<br>"
        "Idle client: unknown on 1 of 1 records</td><td>Not recorded: latency "
        "histograms, 100 ms series, node counters, client causes, node facts, side "
        "files, op meaning</td></tr>"
    ) in render_index([run], ())


def test_target_list_record_lists_every_target() -> None:
    def target(path: str, fs_type: str, source: str) -> TargetInfo:
        return TargetInfo(
            path_template=path,
            path=path,
            fs_type=fs_type,
            block_size=4096,
            direct_io_supported=None,
            mount_source=source,
            mount_options={},
        )

    home = target("/mnt/a", "nfs4", "10.0.0.1:/home")
    disk = target("/mnt/b", "xfs", "/dev/sdb")
    record = make_record(make_phase(SHARES), path="/mnt/a", fs_type="nfs4")
    run = explore(record.model_copy(update={"target": home, "targets": [home, disk]}))
    assert [t.model_dump() for t in run.targets] == [
        {
            "fs_type": "nfs4",
            "export": "/home",
            "path": "/mnt/a",
            "servers": ["10.0.0.1"],
        },
        {"fs_type": "xfs", "export": "/dev/sdb", "path": "/mnt/b", "servers": []},
    ]
    assert (
        "<td>nfs4 /home<small> at /mnt/a</small><br>"
        "xfs /dev/sdb<small> at /mnt/b</small></td>"
    ) in render_index([run], ())


def fresh_fio() -> RunRecord:
    """A fresh fio record, whose phase fio timed, so it has no 100 ms series."""
    fio = RunRecord.model_validate_json(FIO.read_text())
    phase = fio.phases[0]
    histogram = HistogramRecord(scheme="log2-linear-32", counts={0: phase.latency.n})
    latency = phase.latency.model_copy(update={"histogram": histogram})
    phase = phase.model_copy(
        update={"latency": latency, "node_counters": [COUNTERS], "mount_state": [MOUNT]}
    )
    return fresh(fio.model_copy(update={"phases": [phase]}))


def all_failed(full: bool) -> RunRecord:
    """A failed NFS write, fresh when `full`, which leaves no phase in the summary."""
    error = ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=1)
    record = nfs_write("f1", 0, "10.0.0.1", full=full)
    return record.model_copy(update={"status": "failed", "error": error})


def unreadable_cpu() -> RunRecord:
    """A failed fresh NFS write whose one node could not read its CPU model."""
    record = all_failed(full=True)
    facts = [FACTS.model_copy(update={"cpu_model": None})]
    return record.model_copy(update={"node_facts": facts})


NO_PHASE = {
    "histogram": "n/a",
    "intervals": "n/a",
    "node_counters": "n/a",
    "mount_state": "n/a",
}
FRESH = {"node_facts": "all", "side_files": "all", "workload": "all"}


@pytest.mark.parametrize(
    ("record", "recorded", "data"),
    [
        pytest.param(
            fresh_neighbor(),
            {
                "histogram": "all",
                "intervals": "all",
                "node_counters": "all",
                "mount_state": "all",
                **FRESH,
            },
            "All recorded",
            id="fresh-neighbor",
        ),
        pytest.param(
            fresh_fio(),
            {
                "histogram": "all",
                "intervals": "n/a",
                "node_counters": "all",
                "mount_state": "all",
                **FRESH,
            },
            "All recorded",
            id="fresh-fio",
        ),
        pytest.param(
            all_failed(full=True), {**NO_PHASE, **FRESH}, "All recorded", id="failed"
        ),
        pytest.param(
            all_failed(full=False),
            {
                **NO_PHASE,
                "node_facts": "none",
                "side_files": "none",
                "workload": "none",
            },
            "Not recorded: node facts, side files, op meaning",
            id="old-failed",
        ),
        pytest.param(
            unreadable_cpu(),
            {**NO_PHASE, **FRESH},
            "Incomplete: node facts (not readable)",
            id="unreadable-cpu",
        ),
    ],
)
def test_recorded_counts_entries_that_can_hold_a_slice(
    record: RunRecord, recorded: dict[str, str], data: str
) -> None:
    """A slice that PRISM never records on an entry leaves that entry out of its
    coverage, and record slices count failed records too. Every record counts as
    finished, failed, or skipped."""
    run = explore(record)
    assert run.recorded == recorded
    h = run.health
    assert h.finished + h.failed + h.skipped == h.records == 1
    assert re.findall(r"<td>([^<>]*)</td></tr>", render_index([run], ())) == [data]


def test_document_without_node_facts_gaps_reads_them_as_empty() -> None:
    """A `prism.explorer/v2` document written before the explorer carried
    `node_facts_gaps` still validates against the model, which reads the field as
    empty."""
    written = explore(unreadable_cpu()).model_dump(mode="json")
    assert (written["recorded"]["node_facts"], written["node_facts_gaps"]) == (
        "all",
        ["not readable"],
    )
    del written["node_facts_gaps"]
    assert ExplorerRun.model_validate(written).node_facts_gaps == []


def test_document_without_the_newer_health_counts_reads_them_as_zero() -> None:
    """A `prism.explorer/v2` document written before the run health carried
    `superseded`, `wrong_work`, and `with_kept_defect` still validates against the
    model, which reads each as 0."""
    written = explore(unreadable_cpu()).model_dump(mode="json")
    written["health"] = {
        name: count
        for name, count in written["health"].items()
        if name not in {"superseded", "wrong_work", "with_kept_defect"}
    }
    health = ExplorerRun.model_validate(written).health
    assert (health.superseded, health.wrong_work, health.with_kept_defect) == (0, 0, 0)


def test_index_lists_runs(two_runs: Path) -> None:
    html = (two_runs / "index.html").read_text()
    nav = re.findall(r'<a href="([^"]+)">', html.split("<main>")[0])
    assert nav == ["graphs.html", "glossary.html", "../evidence.html"]
    assert [(two_runs / link).is_file() for link in nav] == [True, True, True]
    assert (
        '<p class="q">Which runs are here, what did each one measure, and how far '
        'can its numbers be trusted?</p><p class="note">No plan was given, so jobs '
        "that never ran, such as a whole placement, are not shown, and a missing cell "
        "has no known cause. No campaign was given, so attempts that left no record, "
        "such as ones a later retry replaced, are not shown.</p><table>"
    ) in html
    rows = re.findall(r"<tr><td>.*?</tr>", html)
    assert len(rows) == 2
    assert rows[0].startswith(
        '<tr><td><input type="checkbox" name="run" value="a" aria-label="compare a">'
        '</td><td><a href="run.html?run=a">a</a></td>'
        "<td>nfs4 /home<small> at /mnt/a</small></td>"
        "<td>2 hosts<br><small>jobs on 1 node</small></td>"
        "<td>2026-10-01 12:00 to 15:00</td>"
        "<td>2<br><small>data.read, data.write</small></td>"
        "<td>2 of 4 records finished, 1 failed, 1 skipped<br>"
        "Timing degraded in 1 of 2 phases<br>"
        "Idle client: busy on 2, idle on 1, unknown on 1 of 4 records</td>"
        "<td>Partly recorded: 100 ms series, node counters, client causes, node facts "
        "(not recorded), side files, op meaning</td>"
    )
    assert (
        "<td>1 of 1 records finished<br>Timing good in its one phase<br>"
        "Idle client: unknown on 1 of 1 records</td>"
    ) in rows[1]
    assert '<button id="compare" type="button" disabled>' in html
    assert 'type="application/json"' not in html


@needs_node
def test_compare_button_opens_every_benchmarks_side_by_side(two_runs: Path) -> None:
    """With runs a and b ticked, the Compare button opens their compare page with
    side=all, so its Side by side holds every benchmark's rows."""
    html = (two_runs / "index.html").read_text()
    script = re.findall(r"<script>(.*?)</script>", html, re.DOTALL)
    page = (
        "const ticked=['a','b'].map((value)=>({value,checked:true})),button={};"
        "const location={},document={querySelectorAll:()=>ticked,"
        "getElementById:()=>button};"
        f"{''.join(script)}button.onclick();console.log(location.href);"
    )
    node = find_node()
    assert node is not None
    done = subprocess.run(
        [node, "-e", page], check=False, capture_output=True, text=True
    )
    assert (done.returncode, done.stdout) == (0, "compare.html?runs=a,b&side=all\n")


@needs_node
@pytest.mark.parametrize(
    ("names", "link", "title"),
    [
        (
            ("NFS A", "xfs b"),
            "compare.html?runs=nfs-a,xfs-b&amp;side=all",
            "PRISM compare: NFS A, xfs b",
        ),
        (
            ("NFS A", "xfs b", "Third"),
            "compare.html?runs=nfs-a,xfs-b,third&amp;side=all",
            "PRISM compare: NFS A, xfs b, Third",
        ),
    ],
)
def test_compare_every_run_opens_a_comparison_of_every_run(
    names: tuple[str, ...], link: str, title: str
) -> None:
    """With two or three runs, Compare every run links to their ids in index order
    with side=all, and the compare page at that link names every run."""
    records = [
        make_record(
            make_phase(SHARES), run_id=f"r{i}", started_at=T0 + timedelta(hours=i)
        )
        for i in range(len(names))
    ]
    summary = build_summary(records, runs=dict(zip((r.run_id for r in records), names)))
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    assert f'<a href="{link}">Compare every run</a>' in render_index(runs, ())
    comparison = render_compare(runs, summary)
    search = unescape(link.removeprefix("compare.html"))
    assert dom(comparison, "name", search)["text"] == title


def test_one_degraded_phase_reads_naturally() -> None:
    phase = make_phase(SHARES).model_copy(update={"timing_quality": "degraded"})
    record = make_record(phase)
    run = explore(record)
    assert "<br>Timing degraded in its one phase<br>" in render_index([run], ())


def test_one_run_has_no_compare_and_escapes_its_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    name = "x</script><b>y"
    out = tmp_path / "out"
    assert main(["report", "--run", f"{name}={FIO}", "--out", str(out)]) == 0
    capsys.readouterr()
    html = (out / "explorer" / "index.html").read_text()
    assert ('type="checkbox"' in html, "compare" in html) == (False, False)
    assert '<a href="run.html?run=x-script-b-y">x&lt;/script&gt;&lt;b&gt;y</a>' in html


@pytest.mark.parametrize(
    ("names", "ids"),
    [
        (["A B", "a-b", "a b"], ["a-b", "a-b-2", "a-b-3"]),
        (["!!!"], ["run"]),
        (["x" * 100], ["x" * 64]),
    ],
)
def test_run_ids(names: list[str], ids: list[str]) -> None:
    records = [
        make_record(make_phase(SHARES), run_id=f"r{i}") for i in range(len(names))
    ]
    runs = dict(zip([r.run_id for r in records], names))
    summary = build_summary(records, runs=runs)
    keyed = {f"{r.run_id}.json": r for r in records}
    assert [run.id for run in build_explorer(summary, keyed)] == ids


def test_agent_cost_per_run() -> None:
    """Each `ExplorerRun` holds only the `agent_cost` rows of that run."""
    runs = Runs()
    a = runs.shared(1) + runs.local(1)
    b = runs.shared(1)
    names = {r.run_id: "a" for r, _ in a} | {r.run_id: "b" for r, _ in b}
    s = agent_summary(a + b, names)
    docs = build_explorer(s, {f"{r.run_id}.json": r for r, _ in a + b})
    assert [(d.name, [(c.run_name, c.state) for c in d.agent_cost]) for d in docs] == [
        ("a", [("a", "paired")]),
        ("b", [("b", "unpaired")]),
    ]
