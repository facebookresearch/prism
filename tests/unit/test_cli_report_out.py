# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism report --out`: the files written and their values, the dashboard and the
explorer among them, the error documents of a bad `--out`, a failing verdict that
still writes, the pinned CSV headers and cell format, files swapped in whole,
byte-identical reruns, a plan with null targets that matches the same records,
records loaded twice that count once, a phase whose `per_rank` misses ranks, the
target names `--label` gives, with its errors, labelled runs with `--run`, and a
ranks side file that the job page links only while its sha256 matches, and the
board reader nodes counted only from raw files that show reads."""

import csv
import errno
import gzip
import hashlib
import json
import os
import posixpath
import shutil
import sys
from collections import Counter
from collections.abc import Callable
from datetime import timedelta
from importlib import resources
from pathlib import Path
from types import FrameType, FunctionType
from typing import IO, Any, final

import pytest
from support.explorer_runs import built_runs
from support.fake_dom import job_data
from support.fakes import run_on_fake_clock
from support.opens import run_recording_opens
from support.records import COLD, T0, make_phase, make_record, make_run_id, ran_job
from test_record import SIDE_FILE_PATH_PATTERN

from prism_bench import cli
from prism_bench.cli import main
from prism_bench.disclosure import build_disclosure
from prism_bench.export import export, write_csv, write_json
from prism_bench.plan.expand import apply_profile, expand, load_plan
from prism_bench.record import RunRecord, SideFile, write_record, write_side_file
from prism_bench.sites.profile import MountSpec, load_site
from prism_bench.summary import Summary, build_summary

TESTS = Path(__file__).resolve().parents[1]
RECORDS = TESTS / "fixtures" / "records"
GOLDEN = TESTS / "golden" / "record_v1_ok.json"
DASHBOARD = TESTS.parent / "src" / "prism_bench" / "dashboard"
RATE = str(RECORDS / "rate-10gbps.json")
LOCAL = str(TESTS / "fixtures" / "gate-records" / "local")
SMOKE = TESTS.parent / "examples" / "plans" / "local-smoke.yaml"
SCHEMA = TESTS.parent / "schemas" / "summary.v5.json"
SECOND = 10**9
WRITTEN = [
    "csv/agent_cost.csv",
    "csv/agent_scaling.csv",
    "csv/anchors.csv",
    "csv/attempts.csv",
    "csv/campaigns.csv",
    "csv/capabilities.csv",
    "csv/capability_skips.csv",
    "csv/capacity_surface.csv",
    "csv/cell_pairs.csv",
    "csv/cells.csv",
    "csv/clients.csv",
    "csv/comparisons.csv",
    "csv/criteria.csv",
    "csv/failed_phases.csv",
    "csv/findings.csv",
    "csv/gates.csv",
    "csv/hazards.csv",
    "csv/intervals.csv",
    "csv/lead_map.csv",
    "csv/metrics.csv",
    "csv/nodes.csv",
    "csv/phases.csv",
    "csv/ranks.csv",
    "csv/record_plane.csv",
    "csv/replication.csv",
    "csv/runs.csv",
    "csv/seconds.csv",
    "csv/semantics.csv",
    "csv/slow_ops.csv",
    "csv/survivorship.csv",
    "csv/tools.csv",
    "csv/writeback.csv",
    "csv/xchecks.csv",
    "disclosure.json",
    "evidence.html",
    "explorer/compare.html",
    "explorer/glossary.html",
    "explorer/graphs.html",
    "explorer/index.html",
    "explorer/job.html",
    "explorer/run.html",
    "index.html",
    "summary.json",
]


RATE_WRITTEN = sorted(
    [*WRITTEN, "explorer/jobs/data.write-20260928T120000Z-0000000a.js"]
)
BOARD_ID = "swarm.board-20261001T120000Z-00000000"
FIO_A = "fio.job-20260928T120000Z-0000000a"
FIO_B = "fio.job-20260928T120000Z-0000000b"


def report(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, Any]:
    """Run `prism report <argv> --json` and return its exit code and document."""
    code = main(["report", *argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


def files(out: Path) -> dict[str, bytes]:
    return {
        p.relative_to(out).as_posix(): p.read_bytes()
        for p in sorted(out.rglob("*"))
        if p.is_file()
    }


@pytest.fixture
def chart_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    files = resources.files
    package = shutil.copytree(DASHBOARD, tmp_path / "dashboard")
    monkeypatch.setattr(
        resources,
        "files",
        lambda anchor: package if anchor == "prism_bench.dashboard" else files(anchor),
    )
    return package / "chart.js"


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        pytest.param("missing", "No such file or directory", id="missing"),
        pytest.param(errno.EACCES, "Permission denied", id="eacces"),
        pytest.param(errno.EIO, "Input/output error", id="eio"),
        pytest.param(
            "utf8",
            "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte",
            id="utf8",
        ),
    ],
)
def test_report_chart_script_read_fault(
    chart_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fault: str | int,
    reason: str,
) -> None:
    if fault == "missing":
        chart_file.unlink()
    elif fault == "utf8":
        chart_file.write_bytes(b"\xff\n")
    elif isinstance(fault, int):
        opening = Path.open

        def open_chart(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if path == chart_file and "r" in mode:
                raise OSError(fault, os.strerror(fault), str(path))
            return opening(path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_chart)

    assert report(capsys, "--out", str(tmp_path / "out"), str(GOLDEN)) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": f"cannot read {chart_file}: {reason}",
                "rank": None,
                "details": [],
            }
        },
    )


@pytest.mark.usefixtures("chart_file")
def test_report_healthy_chart_script(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert report(capsys, "--out", str(out), str(GOLDEN))[0] == 0
    chart = (DASHBOARD / "chart.js").read_bytes().decode("utf-8")
    assert chart in (out / "explorer" / "run.html").read_bytes().decode("utf-8")


def test_written_and_values(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, doc = report(capsys, RATE, "--out", str(tmp_path))
    assert code == 0
    assert doc["written"] == RATE_WRITTEN
    assert report(capsys, RATE) == (0, {**doc, "written": []})
    text = (tmp_path / "summary.json").read_text()
    summary = json.loads(text)
    # A family that changes unit or meaning bumps the schema id (REVIEW.md I11).
    families = sorted({(m["family"], m["unit"]) for m in summary["metrics"]})
    assert (summary["schema"], families) == (
        "prism.summary/v5",
        [
            ("latency", "ns"),
            ("ops_per_rank", "ops/s"),
            ("rate_per_rank", "B/s"),
            ("rate_per_second", "B/s"),
        ],
    )
    assert summary["phases"][0]["throughput_bps"] == 10000000000.0
    assert summary["cells"][0]["throughput_bps"]["median"] == 10000000000.0
    assert text.startswith(
        '{"agent_cost":[],"agent_scaling":[],"anchors":[],"attempts":[],"campaigns":[],'
    )
    assert '"pass":null' in text
    assert text.endswith("}\n") and text.count("\n") == 1
    assert (tmp_path / "index.html").read_text() == (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta http-equiv="refresh" content="0; url=explorer/graphs.html">'
        "<title>prism report</title></head><body>"
        '<p><a href="explorer/graphs.html">Open the graphs</a>.</p></body></html>\n'
    )
    evidence = (tmp_path / "evidence.html").read_text()
    assert "<summary>write-10000000 10.00 GB/s, p50 3.12 ms</summary>" in evidence


@pytest.mark.parametrize("case", ["file", "unwritable", "unsearchable"])
def test_out_errors(
    case: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    if case == "file":
        out = tmp_path / "f"
        out.touch()
        # A record path that does not exist shows `--out` is checked first.
        argv = [str(tmp_path / "missing.json"), "--out", str(out)]
        expected = (2, "usage", "--out must be a directory")
    else:
        if os.geteuid() == 0:
            pytest.skip("root ignores directory modes")
        parent = tmp_path / "locked"
        parent.mkdir()
        if case == "unwritable":
            parent.chmod(0o500)
            out = parent / "dash"
        else:
            parent.chmod(0o000)
            out = parent / "inner" / "dash"
        argv = [RATE, "--out", str(out)]
        expected = (4, "io_error", f"cannot write {out}: Permission denied")
    try:
        code = main(["report", *argv, "--json"])
    finally:
        if case != "file":
            # pytest cannot remove a directory it cannot search, and would leave it
            # under garbage-* in its base temp directory.
            parent.chmod(0o700)
    captured = capsys.readouterr()
    doc, end = json.JSONDecoder().raw_decode(captured.out)
    assert captured.out[end:] == "\n" and captured.err == ""
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == expected


def write_smoke_records(records: Path) -> None:
    """Write one `ok` record per job of the local-smoke plan into `records`, each
    rank creating 10,000 files or moving two 32 MiB files in one second."""
    records.mkdir()
    shapes = {
        "metadata.create": ("create", 0, 10_000),
        "data.write": ("write-33554432", 2 * 2**25, 2),
        "data.read": ("read-33554432", 2 * 2**25, 2),
    }
    for i, (_, _, spec) in enumerate(expand(load_plan(SMOKE))):
        name, nbytes, ops = shapes[spec.scenario]
        phase = make_phase([(0, SECOND, nbytes, ops)] * spec.ranks, name=name)
        record = make_record(
            phase,
            scenario=spec.scenario,
            params=spec.params,
            job_id=spec.job_id,
            started_at=T0 + timedelta(minutes=i),
        )
        (records / f"{spec.job_id}.json").write_text(record.model_dump_json())


def test_fail_verdict_still_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_smoke_records(tmp_path / "records")
    text = SMOKE.read_text()
    assert text.count("value: 1000\n") == 1
    tight = tmp_path / "tight.yaml"
    tight.write_text(text.replace("value: 1000\n", "value: 100000000\n"))
    out = tmp_path / "dash"
    argv = [str(tmp_path / "records"), "--plan", str(tight), "--out", str(out)]
    with built_runs() as runs:
        code, doc = report(capsys, *argv)
    assert (code, doc["verdict"]) == (5, "fail")
    assert [p for p in doc["written"] if not p.startswith("explorer/jobs/")] == WRITTEN
    assert sum(p.startswith("explorer/jobs/") for p in doc["written"]) == 18
    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdict"] == "fail"
    assert sorted({run["job"] for run in summary["runs"]}) == [
        "create",
        "read",
        "write",
    ]
    failed = [c["cell"] for c in summary["criteria"] if c["verdict"] == "fail"]
    assert failed == [{"ranks": 1}, {"ranks": 4}]
    with open(out / "csv" / "criteria.csv", newline="") as f:
        rows = [(c["cell"], c["verdict"]) for c in csv.DictReader(f)]
    assert rows[:2] == [('{"ranks":1}', "fail"), ('{"ranks":4}', "fail")]
    (run,) = runs
    assert run.id == "scratch"
    assert [(f.kind, f.target) for f in run.findings] == [("criterion failed", None)]


def test_null_target_plan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A plan whose target is null, for a site's mount to give, has the job ids of
    the plan with the path, so `report --plan` matches the same records and `plan
    validate` accepts it with no site. `plan expand` with no site, which writes
    paths, still refuses it."""
    write_smoke_records(tmp_path / "records")
    text = SMOKE.read_text()
    assert text.count("scratch: /tmp/prism-smoke\n") == 1
    null = tmp_path / "null.yaml"
    null.write_text(text.replace("scratch: /tmp/prism-smoke\n", "scratch: null\n"))
    out = tmp_path / "dash"
    argv = [str(tmp_path / "records"), "--plan", str(null), "--out", str(out)]
    code, doc = report(capsys, *argv)
    assert (code, doc["verdict"], doc["missing_jobs"]) == (0, "pass", [])
    summary = json.loads((out / "summary.json").read_text())
    assert sorted({run["job"] for run in summary["runs"]}) == [
        "create",
        "read",
        "write",
    ]
    assert main(["plan", "validate", str(null), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "valid": True,
        "plan": "local-smoke",
        "jobs": 18,
        "criteria": 3,
    }
    expand_argv = ["plan", "expand", str(null), "--out", str(tmp_path / "jobs")]
    assert main([*expand_argv, "--json"]) == 2
    details = json.loads(capsys.readouterr().out)["error"]["details"]
    assert details == [
        {"loc": "targets.scratch", "msg": "no path in plan and no --site given"}
    ]


def test_csv_headers(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert report(capsys, RATE, "--out", str(tmp_path))[0] == 0

    def first_line(table: str) -> str:
        return (tmp_path / "csv" / f"{table}.csv").read_bytes().split(b"\n")[0].decode()

    assert first_line("runs") == (
        "run_id,job_id,job,cell,cell_label,scenario,target,target_label,fs_type,"
        "world_size,num_nodes,status,error_kind,error_rank,error_message,started_at,"
        "finished_at,selected,mount_options,client_idle,tool_version,source_digest,"
        "bundle_digest,run_name,target_names,params,scenario_version,workload,"
        "neighbor_version,"
        "durability,"
        "io_mode,teardown,effective_cpus,rank_cpus,tools_digest,wrong_work,"
        "unsettled"
    )
    metrics = ["throughput_bps", "throughput_bps_lower", "throughput_steady_bps"]
    metrics += ["ops_per_s", "ops_steady_per_s"]
    metrics += [
        f"{family}_per_interval_{p}"
        for family in ("rate", "ops")
        for p in ("p1", "p10", "p50", "p90", "p99")
    ]
    metrics += ["latency_p50_ns", "latency_p90_ns", "latency_p99_ns"]
    metrics += ["latency_p999_ns", "latency_max_ns", "wall_ns", "wire_per_op"]
    metrics += ["md_calls_per_op"]
    aggregates = [f"{m}.{part}" for m in metrics for part in ("median", "min", "max")]
    aggregates.insert(aggregates.index("wall_ns.median"), "latency_open_from_ns")
    assert first_line("cells") == ",".join(
        [
            "cell,cell_label,scenario,phase,role,pass,target,target_label,fs_type",
            "world_size,num_nodes,agents,rate_kind,direction",
            *aggregates,
            "rate_metric,repeats,caveats,scope,defects,unsettled,agents_per_node",
            "slowest_agent_ratio.median,slowest_agent_ratio.min,slowest_agent_ratio.max",
            "step_part_ms,turn_part_ms",
            "harness_share.median,harness_share.min,harness_share.max",
            "cap_hit_repeats",
            *(
                f"{m}.{part}"
                for m in (
                    "node_cpu_busy_pct",
                    "agent_cpu_cores",
                    "agent_cpu_pct",
                    "agent_cpu_ms_per_step",
                    "allowed_cpus",
                    "quota_cpus",
                    "effective_cpus",
                    "throttled_local_us",
                    "cpu_pressure_pct",
                    "switches_per_step",
                    "client_rpcs_per_s",
                )
                for part in ("median", "min", "max")
            ),
            "tool_classes",
            "polls,first_try_stale,stale_tries,timeouts,estale,tries",
            "gate_opens,lost_wakeups,mtime_equal_timeouts,gone_by_estale,unprimed",
            "faults,reader_nodes",
            "delay_p50_ns,delay_p90_ns,delay_p99_ns,delay_max_ns,delay_censored,delay_pooling",
            "delay_lower_p50_ns,delay_lower_p99_ns,delay_lower_max_ns",
            "width_p50_ns,width_p99_ns,width_max_ns,try_p50_ns,try_p99_ns,try_max_ns",
            "missed_by_p50_ns,missed_by_p99_ns,missed_by_max_ns",
            "cadence_wait_p50_ns,cadence_wait_p99_ns,cadence_wait_max_ns",
            "delegreturns,witnesses",
            *(
                f"delay_repeat_{p}_ns.{part}"
                for p in ("p50", "p99", "max")
                for part in ("median", "min", "max")
            ),
            "delay_repeat_censored,delay_cdf,attr_timers",
            "replace_lookups,replace_missing,replace_estale,replace_torn",
            "replace_older,replace_first_missing",
            "revisit_interval_s,revisit_late,revisit_bridge_ns",
            "index_entries,index_matched,herd_makespan_p50_ns",
        ]
    )
    assert first_line("agent_scaling") == (
        "levels,last_good,first_slow,mixed,nonmonotonic,reference_spread,"
        "frontier_kind,text,scope,stop_confound,basis,scenario,target_label,run_name,sweep,phase,held"
    )
    assert first_line("agent_cost") == (
        "scenario,phase,run_name,profile,shared_cell,shared_label,shared_fs_type,"
        "world_size,num_nodes,agents_per_rank,local_cell,local_label,local_fs_type,"
        "cost_p50_ns,cost_p50_low_ns,cost_p50_high_ns,cost_p99_ns,cost_p99_low_ns,"
        "cost_p99_high_ns,cost_share,share_reason,think,think_p50_ns,part_cost_ms,"
        "local_p99_ratio,local_verdict,local_failed_tests,state,reasons,confounds,"
        "caveats"
    )
    assert first_line("capacity_surface") == (
        "scenario,phase,target_label,run_name,sweep,fs_type,role,held,frontier,"
        "frontier_kind,last_good,first_slow,peak,strip,levels,binding,signals,agents_text"
    )
    assert first_line("lead_map") == (
        "phase,sweep,agents_per_node,profile,held,metric,systems,levels,text"
    )
    assert first_line("gates") == "tier,gate,state,passed,total,unit,detail"
    assert first_line("metrics") == (
        "run_id,cell,phase,role,pass,sweep_nodes,repeat,cell_label,scenario,"
        "target_label,world_size,num_nodes,params,direction,family,statistic,value,"
        "unit,n,open_from_ns"
    )
    assert first_line("findings") == (
        "severity,kind,target,count,title,detail,consequence,scopes"
    )
    assert first_line("failed_phases") == (
        "run_id,job_id,job,cell,cell_label,scenario,target,target_label,fs_type,"
        "world_size,num_nodes,phase,role,pass,sweep_nodes,error_kind,ops,bytes,"
        "wall_ns,latency_p50_ns,latency_p99_ns,latency_open_from_ns,polls,tries,"
        "timeouts,estale,faults,witnesses,replace_lookups,replace_missing,"
        "replace_estale,replace_torn,"
        "replace_older,replace_first_missing"
    )
    assert first_line("seconds") == (
        "run_id,cell,phase,role,pass,sweep_nodes,repeat,second,bytes"
    )
    assert first_line("intervals") == (
        "run_id,cell,phase,role,pass,sweep_nodes,repeat,interval,width_ns,ops,bytes,"
        "errors,latency_p50_ns,latency_p99_ns"
    )
    assert (tmp_path / "csv" / "semantics.csv").read_bytes() == (
        b"run_id,job_id,job,cell,cell_label,scenario,target,target_label,fs_type,"
        b"world_size,num_nodes,hosts,property,promised,checked,violations,example,"
        b"timed_out,faults,faults_recorded,calls,misses\n"
    )


def test_cell_format(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Two repeats of one cell, the first with one of its two ranks out of work and
    the second with degraded timing at twice the rate, as `cells` and `runs` write
    them."""
    exhausted = make_phase(
        [(0, SECOND, SECOND // 2, 500), (0, SECOND // 2, SECOND // 2, 500)],
        stonewall_ns=SECOND,
    )
    degraded = make_phase([(0, SECOND, SECOND, 1000)] * 2, skew_bound_ns=20_000_000)
    records = tmp_path / "records"
    records.mkdir()
    for minute, phase in enumerate([exhausted, degraded]):
        record = make_record(phase, started_at=T0 + timedelta(minutes=minute))
        (records / f"{minute}.json").write_text(record.model_dump_json())
    out = tmp_path / "dash"
    assert report(capsys, str(records), "--out", str(out))[0] == 0

    summary = json.loads((out / "summary.json").read_text())
    assert summary["cells"][0]["caveats"] == ["degraded timing", "work exhausted"]
    with open(out / "csv" / "cells.csv", newline="") as f:
        (cell,) = csv.DictReader(f)
    assert {k: cell[k] for k in ("caveats", "pass", "repeats")} == {
        "caveats": "degraded timing;work exhausted",
        "pass": "",
        "repeats": "2",
    }
    assert [cell[f"throughput_bps.{part}"] for part in ("median", "min", "max")] == [
        "1000000000.0",
        "1000000000.0",
        "2000000000.0",
    ]
    assert cell["throughput_steady_bps.median"] == ""
    with open(out / "csv" / "runs.csv", newline="") as f:
        assert [run["selected"] for run in csv.DictReader(f)] == ["true", "true"]


def test_failed_replace_keeps_old_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert report(capsys, RATE, "--out", str(tmp_path))[0] == 0
    before = files(tmp_path)

    def no_space(src: str, dst: str) -> None:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), src, None, dst)

    monkeypatch.setattr(os, "replace", no_space)
    more = str(RECORDS / "semantics-nfs.json")
    code, doc = report(capsys, RATE, more, "--out", str(tmp_path))
    assert (code, doc["error"]["kind"]) == (4, "io_error")
    assert doc["error"]["message"].startswith(f"cannot write {tmp_path}/.summary.json.")
    assert doc["error"]["message"].endswith(".tmp: No space left on device")
    assert files(tmp_path) == before


def test_failed_job_script_replace_keeps_the_old_script(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert report(capsys, RATE, "--out", str(tmp_path))[0] == 0
    jobs = tmp_path / "explorer" / "jobs"
    script = jobs / "data.write-20260928T120000Z-0000000a.js"
    old = b"// prism.job/v1 data.write-20260928T120000Z-0000000a\nprismJob({});\n"
    assert script.read_bytes() != old
    script.write_bytes(old)
    replace = os.replace

    def no_space(src: str | Path, dst: str | Path) -> None:
        target = Path(dst)
        if target.parent.name == "jobs" and target.name.endswith(".js"):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), src, None, dst)
        replace(src, dst)

    monkeypatch.setattr(os, "replace", no_space)
    code, doc = report(capsys, RATE, "--out", str(tmp_path))
    assert code == 4
    assert doc["error"]["kind"] == "io_error"
    message = doc["error"]["message"]
    assert message.startswith(
        f"cannot write {jobs}/.data.write-20260928T120000Z-0000000a.js."
    )
    assert message.endswith(".tmp: No space left on device")
    assert script.read_bytes() == old
    assert [path.name for path in jobs.iterdir()] == [
        "data.write-20260928T120000Z-0000000a.js"
    ]


def test_rerun_is_byte_identical(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "new" / "dash"
    assert report(capsys, RATE, "--out", str(out))[0] == 0
    first = files(out)
    assert report(capsys, RATE, "--out", str(out))[0] == 0
    assert files(out) == first
    assert sorted(first) == RATE_WRITTEN


def test_export_dumps_summary_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Export dumps the summary once and writes the same JSON and CSV bytes as
    the standalone writers."""
    record_file = Path(RATE)
    record = RunRecord.model_validate_json(record_file.read_bytes())
    summary = build_summary([record])
    disclosure = build_disclosure([record])
    model_dump = Summary.model_dump
    calls = 0

    def counted_dump(self: Summary, **kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return model_dump(self, **kwargs)

    out = tmp_path / "export"
    with monkeypatch.context() as patch:
        patch.setattr(Summary, "model_dump", counted_dump)
        export(summary, {record_file: record}, out, disclosure)

    standalone = tmp_path / "standalone"
    standalone.mkdir()
    write_json(summary, standalone)
    write_csv(summary, standalone)
    assert {
        name: data
        for name, data in files(out).items()
        if name == "summary.json" or name.startswith("csv/")
    } == files(standalone)
    assert calls == 1


def test_duplicate_run_ids(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Two runs loaded three times each, through a directory and its files, count
    once each; a different document with a run_id already loaded is an error that
    names the first file of that run, also after an identical copy of its directory."""
    records = tmp_path / "records"
    records.mkdir()
    paths = []
    for minute, path in enumerate(["/mnt/a", "/mnt/b"]):
        phase = make_phase([(0, SECOND, 2**30, 1)])
        record = make_record(
            phase, path=path, started_at=T0 + timedelta(minutes=minute)
        )
        paths.append(records / f"{minute}.json")
        paths[-1].write_text(record.model_dump_json())
    argv = [str(records), *map(str, paths), str(records), "--out", str(tmp_path / "d")]
    code, doc = report(capsys, *argv)
    assert (code, len(doc["records"])) == (0, 2)
    summary = json.loads((tmp_path / "d" / "summary.json").read_text())
    assert [cell["repeats"] for cell in summary["cells"]] == [1, 1]
    other = make_record(make_phase([(0, SECOND, 2**29, 1)]), path="/mnt/a")
    copy = tmp_path / "copy.json"
    copy.write_text(other.model_dump_json())
    code, doc = report(capsys, str(records), str(copy))
    assert (code, doc["error"]["kind"]) == (2, "validation")
    assert doc["error"]["message"] == (
        f"records {paths[0]} and {copy} have run_id {other.run_id} but differ"
    )
    alias = shutil.copytree(records, tmp_path / "alias")
    code, doc = report(capsys, str(records), str(alias), str(copy))
    assert (code, doc["error"]["kind"]) == (2, "validation")
    assert doc["error"]["message"] == (
        f"records {paths[0]} and {copy} have run_id {other.run_id} but differ"
    )


@pytest.mark.parametrize(
    ("world_size", "shares", "problem"),
    [
        (1, 0, "phases.0: Value error, per_rank has 0 entries, not world_size 1"),
        (1, 2, "phases.0: Value error, per_rank has 2 entries, not world_size 1"),
        (2, 2, "phases.0: Value error, per_rank repeats rank 0"),
        (0, 0, "phases.0.world_size: Input should be greater than or equal to 1"),
    ],
)
def test_per_rank_must_match_world_size(
    world_size: int,
    shares: int,
    problem: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A phase with other than `world_size` entries in `per_rank`, with one rank
    twice, or with no ranks, is a validation error before any file is written, not
    a crash in a median."""
    record = json.loads(Path(RATE).read_text())
    phase = record["phases"][0]
    phase["world_size"] = world_size
    phase["per_rank"] = phase["per_rank"] * shares
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(record))
    code, doc = report(capsys, str(bad), "--out", str(tmp_path / "d"))
    assert (code, doc["error"]["kind"]) == (2, "validation")
    assert doc["error"]["message"] == f"invalid record {bad}: {problem}"
    assert not (tmp_path / "d").exists()


@pytest.mark.parametrize(
    "path_template",
    [
        pytest.param("{stem}-agent/r0-steady.json\0x", id="nul"),
        pytest.param("../escape.json", id="dotdot"),
        pytest.param("{root}/outside.json", id="absolute"),
        pytest.param("a" * 300 + ".json", id="long"),
        pytest.param("{stem}-agent/r0-seq read.json", id="space"),
        pytest.param("{stem}-agent/r" + "7" * 5000 + "-steady.json", id="huge-rank"),
    ],
)
def test_report_refuses_a_record_whose_side_file_path_rank_0_never_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], path_template: str
) -> None:
    """`prism report` refuses a record that lists a side file at a path that
    rank 0 never writes as an invalid record, naming the file, and writes nothing
    to `--out`."""
    record = _write_agent_session_record(tmp_path / "records")
    doc = json.loads(record.read_bytes())
    doc["side_files"][2]["path"] = path_template.format(stem=record.stem, root=tmp_path)
    record.write_text(json.dumps(doc))
    out = tmp_path / "out"
    code = main(["report", str(record), "--out", str(out), "--json"])
    assert code == 2
    msg = f"String should match pattern '{SIDE_FILE_PATH_PATTERN}'"
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "validation",
            "message": f"invalid record {record}: side_files.2.path: {msg}",
            "rank": None,
            "details": [{"loc": "side_files.2.path", "msg": msg}],
        }
    }
    assert not out.exists()


@pytest.mark.parametrize(
    ("path", "world_size", "slot"),
    [
        pytest.param(
            "d/r9999999999-steady.json", 10**10, ("steady", 9999999999), id="10-digits"
        ),
        pytest.param("d/r99999999999-steady.json", 10**11, None, id="11-digits"),
        pytest.param("d/r" + "7" * 5000 + "-steady.json", 4, None, id="5000-digits"),
    ],
)
def test_raw_slot_reads_a_rank_of_at_most_10_digits(
    path: str, world_size: int, slot: tuple[str, int] | None
) -> None:
    """A raw side file's name gives the slot of a rank of at most 10 digits. A
    longer rank gives none and is never read as an integer."""
    assert cli._raw_slot(path, {"steady"}, world_size) == slot


def test_label_names_a_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--label` renames a target in every summary table and on the evidence
    page, the cell label included, and leaves the JSON report alone."""
    argv = [RATE, "--label", "ext4:/mnt/fixture=SCRATCH", "--out", str(tmp_path)]
    code, labelled = report(capsys, *argv)
    plain = report(capsys, RATE, "--out", str(tmp_path / "plain"))[1]
    assert code == 0
    assert {k: v for k, v in labelled.items() if k != "written"} == {
        k: v for k, v in plain.items() if k != "written"
    }
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert [(r["target_label"], r["cell_label"]) for r in summary["runs"]] == [
        ("SCRATCH", "data.write ranks=1 SCRATCH")
    ]
    assert {c["target_label"] for c in summary["cells"]} == {"SCRATCH"}
    html = (tmp_path / "evidence.html").read_text()
    assert "ext4:/mnt/fixture" not in html and "<td>SCRATCH</td>" in html


@pytest.mark.parametrize(
    ("args", "out", "expected"),
    [
        (
            [RATE, "--label", "SCRATCH"],
            True,
            (2, "usage", "--label 'SCRATCH': give TARGET=NAME once per target"),
        ),
        (
            [RATE, "--label", "=SCRATCH"],
            True,
            (2, "usage", "--label '=SCRATCH': give TARGET=NAME once per target"),
        ),
        (
            [RATE, "--label", "ext4:/mnt/fixture=A", "--label", "ext4:/mnt/fixture=B"],
            True,
            (
                2,
                "usage",
                "--label 'ext4:/mnt/fixture=B': give TARGET=NAME once per target",
            ),
        ),
        (
            [RATE, "--label", "ext4:/mnt/fixture=A,B"],
            True,
            (2, "usage", "--label 'ext4:/mnt/fixture=A,B': a NAME has no comma"),
        ),
        # A malformed --label fails before any record loads.
        (
            [str(RECORDS / "missing.json"), "--label", "SCRATCH"],
            True,
            (2, "usage", "--label 'SCRATCH': give TARGET=NAME once per target"),
        ),
        (
            [RATE, "--label", "ext4:/mnt/fixture=SCRATCH"],
            False,
            (2, "usage", "--label needs --out"),
        ),
        (
            [RATE, "--label", "ext4:/mnt/other=SCRATCH"],
            True,
            (
                2,
                "validation",
                "--label names no target of the records: ext4:/mnt/other",
            ),
        ),
        # Split at the last `=`, so a TARGET may hold one.
        (
            [RATE, "--label", "ext4:/mnt/a=b=SCRATCH"],
            True,
            (2, "validation", "--label names no target of the records: ext4:/mnt/a=b"),
        ),
        (
            [LOCAL, "--label", "btrfs:/mnt/btrfs=fuse.sshfs:/mnt/sshfs"],
            True,
            (
                2,
                "validation",
                "--label gives more than one target the name fuse.sshfs:/mnt/sshfs",
            ),
        ),
        (
            [
                LOCAL,
                "--label",
                "btrfs:/mnt/btrfs=X",
                "--label",
                "fuse.sshfs:/mnt/sshfs=X",
            ],
            True,
            (2, "validation", "--label gives more than one target the name X"),
        ),
    ],
    ids=[
        "no-equals",
        "no-target",
        "twice",
        "comma",
        "before-load",
        "no-out",
        "unknown-target",
        "last-equals",
        "taken-name",
        "one-name",
    ],
)
def test_label_errors(
    args: list[str],
    out: bool,
    expected: tuple[int, str, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, doc = report(capsys, *args, *(["--out", str(tmp_path)] if out else []))
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == expected


def test_run_overlay(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Two `--run`s of one target, the second given first in time: each run names
    its target, the first given is the baseline, and the compared pair names the
    mount option that differs among its confounds. The summary, its schema, and
    the CSV files hold no `differences` or `unpaired` table. A record that both
    runs hold is an error, and so is a run of an empty directory, which would
    otherwise make the next run the baseline."""
    paths = []
    for minute, (name, nbytes) in enumerate([("new", 2**31), ("base", 2**30)]):
        record = make_record(
            make_phase([(0, SECOND, nbytes, 1)]),
            started_at=T0 + timedelta(minutes=minute),
        )
        mount = record.target.model_copy(update={"mount_options": {"nconnect": name}})
        paths.append(tmp_path / f"{name}.json")
        paths[-1].write_text(
            record.model_copy(update={"target": mount}).model_dump_json()
        )
    base, new = f"base={paths[1]}", f"new={paths[0]}"
    out = tmp_path / "d"
    assert report(capsys, "--run", base, "--run", new, "--out", str(out))[0] == 0
    summary = json.loads((out / "summary.json").read_text())
    keys = [
        "agent_cost",
        "agent_scaling",
        "anchors",
        "attempts",
        "campaigns",
        "capabilities",
        "capability_skips",
        "capacity_surface",
        "cell_pairs",
        "cells",
        "classification",
        "clients",
    ]
    keys += ["comparisons", "criteria", "failed_phases"]
    keys += ["findings", "gates", "hazards", "intervals", "lead_map"]
    keys += ["metrics", "missing_jobs", "nodes", "phases", "ranks", "record_plane"]
    keys += ["replication", "run_names", "runs"]
    keys += ["schema", "seconds"]
    keys += ["semantics", "slow_ops", "survivorship", "tools", "verdict", "writeback"]
    keys += ["xchecks"]
    assert sorted(summary) == keys
    assert sorted(json.loads(SCHEMA.read_text())["properties"]) == keys
    assert sorted(p.name for p in (out / "csv").iterdir()) == [
        w.removeprefix("csv/") for w in WRITTEN if w.startswith("csv/")
    ]
    assert summary["run_names"] == ["base", "new"]
    assert [(r["run_name"], r["cell_label"]) for r in summary["runs"]] == [
        ("new", "data.write ranks=1 new"),
        ("base", "data.write ranks=1 base"),
    ]
    first = summary["comparisons"][0]
    shown = ("metric", "baseline", "target", "ratio", "confounds")
    assert [first[k] for k in shown] == [
        "throughput_bps",
        "base",
        "new",
        2.0,
        ["nconnect"],
    ]
    code, doc = report(
        capsys, "--run", base, "--run", f"new={paths[1]}", "--out", str(tmp_path / "e")
    )
    run_id = summary["runs"][1]["run_id"]
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        2,
        "validation",
        f"run_id {run_id} is in --run base and new",
    )
    empty = tmp_path / "empty"
    empty.mkdir()
    code, doc = report(
        capsys, "--run", f"base={empty}", "--run", new, "--out", str(tmp_path / "f")
    )
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        2,
        "validation",
        f"--run base: no records in {empty}",
    )


def test_run_target_labels_stay_apart(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run `A` holds /mnt/b at 50 ops/s and /mnt/c at 100, and run `A B`, given
    second, holds /mnt/x at 50 and /mnt/c at 10. Labels `B X` and `X` would make
    run `A` target `B X` and run `A B` target `X` both `A B X`, which is an error.
    With `B Y` instead, the shared target C keeps run `A` as its baseline."""
    for minute, (run, path, ops) in enumerate(
        [("A", "b", 50), ("A", "c", 100), ("AB", "x", 50), ("AB", "c", 10)]
    ):
        record = make_record(
            make_phase([(0, SECOND, 10 * ops, ops)]),
            path=f"/mnt/{path}",
            started_at=T0 + timedelta(minutes=minute),
        )
        (tmp_path / run).mkdir(exist_ok=True)
        (tmp_path / run / f"{minute}.json").write_text(record.model_dump_json())
    runs = ["--run", f"A={tmp_path / 'A'}", "--run", f"A B={tmp_path / 'AB'}"]
    labels = ["--label", "ext4:/mnt/x=X", "--label", "ext4:/mnt/c=C"]
    code, doc = report(
        capsys,
        *runs,
        *labels,
        "--label",
        "ext4:/mnt/b=B X",
        "--out",
        str(tmp_path / "d"),
    )
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        2,
        "validation",
        "run 'A' target 'B X' and run 'A B' target 'X' share the target label 'A B X'",
    )
    out = tmp_path / "e"
    code, _ = report(
        capsys, *runs, *labels, "--label", "ext4:/mnt/b=B Y", "--out", str(out)
    )
    summary = json.loads((out / "summary.json").read_text())
    assert code == 0
    assert [
        (c["baseline"], c["target"], c["ratio"])
        for c in summary["comparisons"]
        if c["metric"] == "ops_per_s"
    ] == [("A C", "A B C", 0.1)]


@pytest.mark.parametrize(
    ("runs", "head", "rows"),
    [
        (
            ["a", "b"],
            (
                "job_id target_label run_id scenario phase ranks GB/s GiB/s "
                "ops/s p99 timing status"
            ),
            [
                ["0123456789ab", "a", "data.write-20261001T120000Z-00000000"],
                ["0123456789ab", "b", "data.write-20261001T120100Z-00000000"],
            ],
        ),
        (
            [None],
            "job_id scenario phase ranks GB/s GiB/s ops/s p99 timing status",
            [["0123456789ab", "data.write"]],
        ),
    ],
    ids=["two-runs", "one-record"],
)
def test_text_phase_table_names_targets(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    runs: list[str | None],
    head: str,
    rows: list[list[str]],
) -> None:
    """The text phase table gains `target_label` and `run_id` for two runs of one
    job on two targets, and keeps its columns for one record."""
    argv = []
    for minute, run in enumerate(runs):
        record = make_record(
            make_phase([(0, SECOND, SECOND, 1)]),
            job_id="0123456789ab",
            started_at=T0 + timedelta(minutes=minute),
        )
        path = tmp_path / f"{minute}.json"
        path.write_text(record.model_dump_json())
        argv += [str(path)] if run is None else ["--run", f"{run}={path}"]
    assert main(["report", *argv, "--out", str(tmp_path / "out")]) == 0
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    at = lines.index(head)
    assert [
        line.split()[: len(expected)]
        for line, expected in zip(lines[at + 1 : at + 1 + len(rows)], rows, strict=True)
    ] == rows


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--run", "base"], "--run 'base': give NAME=PATH"),
        (
            ["--run", f"base={RATE}", RATE],
            "give RECORD paths, --run NAME=PATH, or --campaign DIR",
        ),
        ([], "give RECORD paths, --run NAME=PATH, or --campaign DIR"),
        (["--run", f"base={RATE}", "--plan", str(SMOKE)], "--run does not take --plan"),
        (["--run", f"base={RATE}"], "--run needs --out"),
    ],
    ids=["no-equals", "both", "neither", "plan", "no-out"],
)
def test_run_usage_errors(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code, doc = report(capsys, *argv)
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        2,
        "usage",
        message,
    )


def test_run_context_columns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """runs.csv and phases.csv carry what ran and how the latency was measured, so
    a CSV reader needs no record file: params, scenario version, durability, IO
    mode, teardown, cache policy, logical bytes, and the latency's method and
    error."""
    phase = make_phase([(0, SECOND, SECOND, 1000)], cache=COLD)
    latency = phase.latency.model_copy(
        update={"method": "log_histogram", "relative_error": 0.01}
    )
    phase = phase.model_copy(update={"latency": latency, "logical_bytes": 2 * SECOND})
    record = make_record(
        phase, params={"file_size": "1GiB"}, durability="fsync", io_mode="direct"
    ).model_copy(update={"scenario_version": 2, "teardown": "done"})
    (tmp_path / "r.json").write_text(record.model_dump_json())
    out = tmp_path / "d"
    assert report(capsys, str(tmp_path / "r.json"), "--out", str(out))[0] == 0
    with open(out / "csv" / "runs.csv", newline="") as f:
        (run,) = csv.DictReader(f)
    with open(out / "csv" / "phases.csv", newline="") as f:
        (row,) = csv.DictReader(f)
    keys = ("params", "scenario_version", "durability", "io_mode", "teardown")
    assert [run[k] for k in keys] == [
        '{"file_size":"1GiB"}',
        "2",
        "fsync",
        "direct",
        "done",
    ]
    columns = ["logical_bytes", "cache_policy", "latency_method"]
    columns.append("latency_relative_error")
    assert [row[k] for k in columns] == ["2000000000", "cold", "log_histogram", "0.01"]


def test_edited_job_file_never_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A job file whose `ranks` was edited from 256 to 1 after `plan expand` keeps
    its `job_id`, and `prism run --job` writes a valid one-rank record of it.
    `prism report --plan` counts that record for no job: exit 5 and verdict
    `inconclusive`, the cell's `records` result and the `wrong work` finding name
    the job and both rank counts, the record is not selected and adds no phase
    row to summary.json, the text report marks its phase row `ok, wrong work`,
    and the job stays in `missing_jobs`. The same steps on a plan of 1 rank, with
    its job file unedited, pass. Only the first report writes `--out`, which
    takes most of the time."""
    run_on_fake_clock(monkeypatch)
    (tmp_path / "target").mkdir()

    def qualify(ranks: int, edited: int | None) -> tuple[int, dict[str, Any], Path]:
        out = tmp_path / f"plan-{ranks}"
        plan = tmp_path / f"plan-{ranks}.json"
        params = {"ops": 10, "sleep_ns": 1_000_000, "tolerance_ns": 10_000_000}
        job = {"name": "s", "scenario": "selftest.sleep", "target": "a"}
        criterion = {"job": "s", "phase": "sleep", "metric": "ops_per_s", "op": ">="}
        doc = {
            "schema": "prism.plan/v1",
            "name": "rank-binding",
            "intent": f"require {ranks} ranks",
            "targets": {"a": str(tmp_path / "target")},
            "jobs": [job | {"ranks": ranks, "repeat": 1, "params": params}],
            "criteria": [
                criterion | {"value": 1, "unit": "ops/s", "aggregate": "median"}
            ],
        }
        plan.write_text(json.dumps(doc))
        expand_argv = ["plan", "expand", str(plan), "--out", str(out / "jobs")]
        assert main([*expand_argv, "--json"]) == 0
        [planned] = json.loads(capsys.readouterr().out)["jobs"]
        job_file = Path(planned["path"])
        if edited is not None:
            spec = json.loads(job_file.read_text())
            job_file.write_text(json.dumps(spec | {"ranks": edited}))
        records = out / "records"
        run_argv = ["run", "selftest.sleep", "--job", str(job_file), "--out"]
        assert main([*run_argv, str(records), "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["ranks"]["world_size"] == 1
        report_argv = ["report", str(records), "--plan", str(plan), "--json"]
        if edited is not None:
            report_argv += ["--out", str(out / "report")]
        code = main(report_argv)
        return code, json.loads(capsys.readouterr().out), out / "report"

    code, doc, out = qualify(256, edited=1)
    why = "job 3bc61390ddb6: record ran 1 rank, plan expands 256"
    assert (code, doc["verdict"]) == (5, "inconclusive")
    assert [(c["metric"], c["verdict"], c["reason"]) for c in doc["criteria"]] == [
        ("ops_per_s", "inconclusive", "missing record"),
        ("records", "inconclusive", why),
    ]
    assert [m["job_id"] for m in doc["missing_jobs"]] == ["3bc61390ddb6"]
    summary = json.loads((out / "summary.json").read_text())
    [run] = summary["runs"]
    assert (run["selected"], run["job"], run["wrong_work"]) == (False, None, why)
    assert summary["phases"] == []
    first = summary["findings"][0]
    assert (first["kind"], first["severity"], first["detail"]) == (
        "wrong work",
        "critical",
        f"{run['run_id']}: {why}",
    )
    text_argv = ["report", str(tmp_path / "plan-256" / "records"), "--plan"]
    assert main([*text_argv, str(tmp_path / "plan-256.json")]) == 5
    rows = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    [row] = [r for r in rows if r.startswith("3bc61390ddb6 selftest.sleep sleep 1 ")]
    assert row.endswith(" good ok, wrong work")

    code, doc, out = qualify(1, edited=None)
    assert (code, doc["verdict"], doc["missing_jobs"]) == (0, "pass", [])
    assert [(c["metric"], c["verdict"]) for c in doc["criteria"]] == [
        ("ops_per_s", "pass")
    ]


def _off(field: str, value: Any) -> Callable[[dict[str, Any]], None]:
    """Set one field of a record document, `a.b` stepping into a block."""

    def edit(doc: dict[str, Any]) -> None:
        *path, last = field.split(".")
        for key in path:
            doc = doc[key]
        doc[last] = value

    return edit


@pytest.mark.parametrize(
    ("edits", "argv", "reason"),
    [
        pytest.param([], [], None, id="unchanged"),
        pytest.param(
            [[_off("status", "failed")], []], [], None, id="retry-after-failure"
        ),
        pytest.param(
            [[_off("target.path_template", "/mnt/site-a")]],
            ["--site"],
            None,
            id="site-path-override",
        ),
        pytest.param(
            [[_off("params.duration_s", 30)]],
            ["--profile", "quick"],
            None,
            id="run-profile",
        ),
        pytest.param(
            [[_off("params.file_size", "10MB"), _off("params.block_size", "1MiB")]],
            [],
            None,
            id="params-equal-after-normalization",
        ),
        pytest.param(
            [[_off("ranks.world_size", 2)]],
            [],
            "record ran 2 ranks, plan expands 1",
            id="ranks",
        ),
        pytest.param(
            [[_off("params.files_per_rank", 500)]],
            [],
            "record ran params files_per_rank=500, plan expands files_per_rank=1000",
            id="param",
        ),
        pytest.param(
            [[_off("scenario", "data.read")]],
            [],
            "record ran scenario data.read, plan expands data.write",
            id="scenario",
        ),
    ],
)
def test_one_identity_field_off_never_counts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    edits: list[list[Callable[[dict[str, Any]], None]]],
    argv: list[str],
    reason: str | None,
) -> None:
    """A record of the plan's one job that differs from the job in exactly one
    field of its work identity counts for no job on every surface:
    the text report's criteria rows and phase row, the JSON criteria and
    `missing_jobs`, and summary.json's `runs` and findings all name the job and
    the field. Records that differ only where the work does not, a retry after a
    failed attempt, a site's mount path, a run profile's params under the same
    `--profile`, and byte sizes and defaults written another way, pass. Each
    entry of `edits` is one record, a minute after the last."""
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        json.dumps(
            {
                "schema": "prism.plan/v1",
                "name": "identity",
                "intent": "one data.write job",
                "targets": {"a": "/mnt/fixture"},
                "jobs": [
                    {
                        "name": "w",
                        "scenario": "data.write",
                        "target": "a",
                        "ranks": 1,
                        "params": {"file_size": 10_000_000, "files_per_rank": 1000},
                    }
                ],
                "criteria": [
                    {
                        "job": "w",
                        "phase": "write-10000000",
                        "metric": "throughput_bps",
                        "op": ">=",
                        "value": 9,
                        "unit": "GB/s",
                        "aggregate": "median",
                    }
                ],
            }
        )
    )
    if argv == ["--site"]:
        site = load_site(TESTS.parent / "sites" / "local.yaml")
        site = site.model_copy(update={"mounts": {"a": MountSpec(path="/mnt/site-a")}})
        dumped = site.model_dump(mode="json", by_alias=True)
        (tmp_path / "site.yaml").write_text(json.dumps(dumped))
        argv = ["--site", str(tmp_path / "site.yaml")]
    loaded = load_plan(plan)
    if "--profile" in argv:
        loaded = apply_profile(loaded, "quick")
    [planned] = expand(loaded)
    spec = planned.spec
    base = ran_job(RunRecord.model_validate_json(Path(RATE).read_text()), spec)
    records = tmp_path / "records"
    records.mkdir()
    for i, edit in enumerate(edits or [[]]):
        doc = json.loads(base.model_dump_json())
        doc["run_id"] = f"r{i}"
        doc["finished_at"] = (base.finished_at + timedelta(minutes=i)).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
        for change in edit:
            change(doc)
        (records / f"r{i}.json").write_text(json.dumps(doc))
    report_argv = ["report", str(records), "--plan", str(plan), *argv]
    code = main([*report_argv, "--out", str(tmp_path / "out"), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert main(report_argv) == code
    text = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    last = f"r{len(edits or [[]]) - 1}"
    if reason is None:
        assert (code, doc["verdict"], doc["missing_jobs"]) == (0, "pass", [])
        assert [(c["metric"], c["verdict"]) for c in doc["criteria"]] == [
            ("throughput_bps", "pass")
        ]
        assert (
            text[-1]
            == "verdict: pass, 0 failed, 0 inconclusive, 1 passed of 1 criterion cell"
        )
        assert [(r["run_id"], r["selected"], r["wrong_work"]) for r in summary["runs"]][
            -1
        ] == (last, True, None)
        return
    why = f"job {spec.job_id}: {reason}"
    assert (code, doc["verdict"]) == (5, "inconclusive")
    assert [(c["metric"], c["reason"]) for c in doc["criteria"]] == [
        ("throughput_bps", "missing record"),
        ("records", why),
    ]
    assert [m["job_id"] for m in doc["missing_jobs"]] == [spec.job_id]
    assert f"data.write w records - - - - - inconclusive ({why})" in text
    assert text[-1] == (
        "verdict: inconclusive, 0 failed, 1 inconclusive, 0 passed of 1 criterion cell,"
        " 1 cell has a repeat without an ok record; first: data.write write-10000000"
        " throughput_bps: median of 1 repeat, unknown against >= 9.00 GB/s, missing"
        " record"
    )
    [row] = [r for r in text if r.startswith(f"{spec.job_id} ")]
    assert row.endswith(" ok, wrong work")
    [run] = summary["runs"]
    assert (run["selected"], run["wrong_work"]) == (False, why)
    first = summary["findings"][0]
    assert (first["kind"], first["detail"]) == ("wrong work", f"{last}: {why}")


@pytest.mark.parametrize("stale", [False, True])
def test_report_copies_the_ranks_file_its_record_lists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stale: bool,
) -> None:
    """The job page loads the per-rank latency table from the report's copy of
    the ranks side file that its `ranks_file` names. A ranks file whose bytes
    match the sha256 its record lists is copied, and the copy is linked. One whose
    bytes changed after the record was written gets no copy and no link, so the
    page never loads it, and stderr names the file."""
    run_on_fake_clock(monkeypatch)
    recs = tmp_path / "recs"
    argv = ["run", "selftest.sleep", "--target", str(tmp_path), "--out", str(recs)]
    assert main([*argv, "--set", "ops=2", "--set", "sleep_ns=1000"]) == 0
    (record,) = recs.glob("*.json")
    ranks = recs / f"{record.stem}.ranks.json.gz"
    if stale:
        ranks.write_bytes(ranks.read_bytes() + b"\0")
    capsys.readouterr()
    out = tmp_path / "out"
    assert main(["report", str(record), "--out", str(out), "--json"]) == 0
    captured = capsys.readouterr()
    written = [
        path
        for path in json.loads(captured.out)["written"]
        if path.startswith(f"explorer/jobs/{record.stem}/")
    ]
    jobs = out / "explorer" / "jobs"
    doc = job_data((jobs / f"{record.stem}.js").read_text())
    linked = {phase["detail"]["ranks_file"] for phase in doc["phases"]}
    url = f"jobs/{record.stem}/{record.stem}.ranks.json.gz"
    if stale:
        assert linked == {None}
        assert captured.err == _mismatch_line(record, ranks.name)
        assert not (jobs / record.stem).exists()
        assert written == []
        assert sorted(path.name for path in jobs.iterdir()) == [f"{record.stem}.js"]
    else:
        assert linked == {url}
        assert (out / "explorer" / url).read_bytes() == ranks.read_bytes()
        assert written == [f"explorer/{url}"]
        assert captured.err == ""
        assert sorted(path.name for path in jobs.iterdir()) == [
            record.stem,
            f"{record.stem}.js",
        ]


def test_report_keeps_a_copy_an_earlier_report_wrote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_on_fake_clock(monkeypatch)
    recs = tmp_path / "recs"
    argv = ["run", "selftest.sleep", "--target", str(tmp_path), "--out", str(recs)]
    assert main([*argv, "--set", "ops=2", "--set", "sleep_ns=1000"]) == 0
    (record,) = recs.glob("*.json")
    ranks = recs / f"{record.stem}.ranks.json.gz"
    data = ranks.read_bytes()
    out = tmp_path / "out"
    assert main(["report", str(record), "--out", str(out)]) == 0
    capsys.readouterr()

    ranks.write_bytes(data + b"\0")
    assert main(["report", str(record), "--out", str(out)]) == 0
    assert capsys.readouterr().err == _mismatch_line(record, ranks.name)
    jobs = out / "explorer" / "jobs"
    doc = job_data((jobs / f"{record.stem}.js").read_text())
    assert {phase["detail"]["ranks_file"] for phase in doc["phases"]} == {None}
    assert (jobs / record.stem / f"{record.stem}.ranks.json.gz").read_bytes() == data


def race_doc(tries: int | None) -> dict[str, Any]:
    """A `swarm.board` reader's raw `race` file with `tries` tries, or one of a
    build before PRISM recorded `tries` when None."""
    doc: dict[str, Any] = {"polls": 0, "faults": {}, "witness": {}, "calls": {}}
    return doc | {"misses": {}} | ({} if tries is None else {"tries": tries})


IDLE, READ = race_doc(0), race_doc(100)


def _write_ranks_side_file(directory: Path, run_id: str) -> SideFile:
    return write_side_file(
        directory,
        f"{run_id}.ranks.json.gz",
        "ranks",
        gzip.compress(
            f'{{"schema_version":"prism.ranks/v1","run_id":"{run_id}","phases":[]}}'.encode()
        ),
    )


def _write_board_race_record(directory: Path) -> Path:
    record = make_record(
        make_phase([(0, SECOND, 0, n) for n in (0, 20, 30)], name="race"),
        scenario="swarm.board",
        params={"boards": 1, "placement": "same_node"},
        run_id=BOARD_ID,
    )
    sides = [
        write_side_file(
            directory,
            f"a-board-swarm/r{rank}-race.json",
            "raw",
            json.dumps(race_doc(tries)).encode(),
        )
        for rank, tries in ((0, 0), (1, 20), (2, 30), (3, 40))
    ]
    sides += [
        _write_ranks_side_file(directory, "a-board"),
        write_side_file(directory, "a-board-swarm/r0-other.json", "raw", b"{}"),
    ]
    return write_record(record.model_copy(update={"side_files": sides}), directory)


def _write_agent_session_record(directory: Path) -> Path:
    run_id = make_run_id("agent.session", "raw-phase-links")
    record = make_record(
        make_phase([(0, SECOND, 0, 1)], name="startup"),
        make_phase([(0, SECOND, 0, 1000)], name="steady"),
        scenario="agent.session",
        run_id=run_id,
    )
    sides = [
        write_side_file(directory, f"{run_id}-agent/r0-{phase}.json", "raw", b"{}")
        for phase in ("startup", "steady")
    ]
    sides.append(_write_ranks_side_file(directory, run_id))
    return write_record(record.model_copy(update={"side_files": sides}), directory)


def _write_fio_raw_record(directory: Path) -> Path:
    record = RunRecord.model_validate_json((RECORDS / "fio-mixed.json").read_bytes())
    sides = [_write_ranks_side_file(directory, "b-fio")]
    sides += [
        write_side_file(
            directory, f"b-fio-raw/r{rank}-read-and-write-80.json", "raw", b"{}"
        )
        for rank in range(66)
    ]
    return write_record(
        record.model_copy(update={"run_id": FIO_B, "side_files": sides}), directory
    )


def _mismatch_line(record: Path, side_path: str) -> str:
    return (
        f"prism report: {record.parent / side_path} does not match the sha256 "
        f"{record} lists; the report leaves it out\n"
    )


def test_every_job_page_link_is_a_checked_copy_inside_the_out_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    records = tmp_path / "records"
    board = _write_board_race_record(records)
    fio = _write_fio_raw_record(records)
    plain = make_record(make_phase([(0, SECOND, 0, 1)]), run_id="plain")
    write_record(
        plain.model_copy(
            update={"side_files": [_write_ranks_side_file(records, "plain")]}
        ),
        records,
    )
    out = tmp_path / "out"
    assert main(["report", str(records), "--out", str(out), "--json"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""

    jobs = out / "explorer" / "jobs"
    record_files = {file.stem: file for file in (board, fio)}
    linked = set()
    for script in jobs.glob("*.js"):
        run_id = script.stem
        record = RunRecord.model_validate_json(record_files[run_id].read_bytes())
        digests = {side.path: side.sha256 for side in record.side_files or ()}
        for phase in job_data(script.read_text())["phases"]:
            detail = phase["detail"]
            for url in (detail["ranks_file"], *(detail["raw_files"] or ())):
                if url is None:
                    continue
                path = posixpath.normpath(posixpath.join("explorer", url))
                assert not path.startswith("..")
                prefix = f"explorer/jobs/{run_id}/"
                assert path.startswith(prefix)
                assert (out / path).is_file()
                assert (
                    hashlib.sha256((out / path).read_bytes()).hexdigest()
                    == digests[path.removeprefix(prefix)]
                )
                linked.add(path)

    expected = {
        f"explorer/jobs/{BOARD_ID}/a-board.ranks.json.gz",
        *(f"explorer/jobs/{BOARD_ID}/a-board-swarm/r{r}-race.json" for r in range(4)),
        f"explorer/jobs/{FIO_B}/b-fio.ranks.json.gz",
        *(
            f"explorer/jobs/{FIO_B}/b-fio-raw/r{r}-read-and-write-80.json"
            for r in range(64)
        ),
    }
    assert linked == expected
    assert {
        path.relative_to(out).as_posix()
        for path in jobs.rglob("*")
        if path.is_file() and path.parent != jobs
    } == expected
    written = json.loads(captured.out)["written"]
    assert {
        path
        for path in written
        if path.startswith("explorer/jobs/")
        and posixpath.dirname(path) != "explorer/jobs"
    } == expected
    assert not (jobs / "plain").exists()


def test_report_opens_only_the_side_files_it_parses_or_links(tmp_path: Path) -> None:
    records = tmp_path / "records"
    board = _write_board_race_record(records)
    fio = _write_fio_raw_record(records)
    (records / "a-board-swarm/r0-race.json").write_bytes(b"{}")
    (records / "b-fio.ranks.json.gz").write_bytes(b"changed")
    raw_line = _mismatch_line(board, "a-board-swarm/r0-race.json")
    ranks_line = _mismatch_line(fio, "b-fio.ranks.json.gz")

    parsed = {
        "a-board-swarm/r0-race.json",
        "a-board-swarm/r1-race.json",
        "a-board-swarm/r2-race.json",
    }
    linked = {
        "a-board.ranks.json.gz",
        "a-board-swarm/r1-race.json",
        "a-board-swarm/r2-race.json",
        "a-board-swarm/r3-race.json",
        "b-fio.ranks.json.gz",
        *(f"b-fio-raw/r{rank}-read-and-write-80.json" for rank in range(64)),
    }
    out = tmp_path / "out"
    seen = []
    warnings = []
    for args in ([], ["--out", str(out)]):
        code, err, opened = run_recording_opens(
            records, ["report", str(records), *args]
        )
        assert code == 0
        seen.append(
            Counter(
                p.relative_to(records).as_posix()
                for p in opened
                if p not in {board, fio}
            )
        )
        warnings.append(err)
    summary = json.loads((out / "summary.json").read_bytes())
    assert [c["tries"] for c in summary["cells"] if c["scenario"] == "swarm.board"] == [
        50
    ]
    assert warnings[1] == raw_line + ranks_line
    assert seen == [Counter(parsed), Counter(parsed) + Counter(linked)]
    assert warnings[0] == raw_line


def test_report_ignores_changed_side_file_it_neither_parses_nor_links(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = _write_board_race_record(tmp_path)
    (tmp_path / "a-board-swarm/r0-other.json").write_bytes(b"changed")
    assert main(["report", str(record), "--out", str(tmp_path / "out")]) == 0
    assert capsys.readouterr().err == ""


def test_report_parses_the_raw_docs_of_every_phase_a_record_ran(tmp_path: Path) -> None:
    ranks = [(0, SECOND, 0, n) for n in (0, 20, 30)]
    board = make_record(
        make_phase(ranks, name="race"),
        make_phase(ranks, name="append"),
        scenario="swarm.board",
        params={"boards": 1, "placement": "same_node"},
        run_id="a-board",
    )
    sides = [
        write_side_file(
            tmp_path,
            "a-board-swarm/r0-race.json",
            "raw",
            json.dumps(race_doc(0)).encode(),
        ),
        write_side_file(tmp_path, "a-board-swarm/r0-append.json", "raw", b"{}"),
    ]
    record = write_record(board.model_copy(update={"side_files": sides}), tmp_path)

    code, _, opened = run_recording_opens(record.parent, ["report", str(record)])
    assert code == 0
    assert Counter(
        path.relative_to(record.parent).as_posix() for path in opened if path != record
    ) == Counter({"a-board-swarm/r0-race.json": 1, "a-board-swarm/r0-append.json": 1})


def test_report_leaves_out_a_linked_side_file_it_cannot_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = _write_board_race_record(tmp_path)
    ranks = tmp_path / "a-board.ranks.json.gz"
    raw = tmp_path / "a-board-swarm/r3-race.json"
    ranks.unlink()
    raw.unlink()
    out = tmp_path / "out"
    assert main(["report", str(record), "--out", str(out)]) == 0
    strerror = os.strerror(errno.ENOENT)
    assert capsys.readouterr().err == (
        f"prism report: cannot read {raw}: {strerror}; the report leaves it out\n"
        f"prism report: cannot read {ranks}: {strerror}; the report leaves it out\n"
    )
    detail = _repeat_detail(out, "race")
    assert detail["ranks_file"] is None
    urls = [f"jobs/{BOARD_ID}/a-board-swarm/r{r}-race.json" for r in range(3)]
    assert detail["raw_files"] == urls
    for url in urls:
        assert (out / "explorer" / url).is_file()
    copies = out / "explorer" / "jobs" / BOARD_ID
    assert not (copies / "a-board-swarm/r3-race.json").exists()
    assert not (copies / "a-board.ranks.json.gz").exists()


@pytest.mark.parametrize(
    ("read_errno", "close_errno", "reported"),
    [
        pytest.param(errno.EIO, None, errno.EIO, id="read"),
        pytest.param(None, errno.EIO, errno.EIO, id="close"),
        pytest.param(errno.EIO, errno.ESTALE, errno.EIO, id="read-and-close"),
    ],
)
def test_report_leaves_out_a_side_file_whose_read_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    read_errno: int | None,
    close_errno: int | None,
    reported: int,
) -> None:
    """A read error, a close error, or both leave the ranks file closed.
    The report leaves no copy, link, or temporary file. If both operations fail,
    the report names the read error.
    """
    record = _write_board_race_record(tmp_path)
    ranks = tmp_path / "a-board.ranks.json.gz"
    opening = Path.open

    @final
    class FailingRead:
        def __init__(self, file: IO[bytes]) -> None:
            self.file = file

        def read(self, size: int = -1) -> bytes:
            if read_errno is not None:
                raise OSError(read_errno, os.strerror(read_errno))
            return self.file.read(size)

        def close(self) -> None:
            was_open = not self.file.closed
            self.file.close()
            if was_open and close_errno is not None:
                raise OSError(close_errno, os.strerror(close_errno))

        def __enter__(self) -> "FailingRead":
            return self

        def __exit__(self, *exc: object) -> None:
            self.close()

    wrappers: list[FailingRead] = []

    def open_ranks(
        path: Path, mode: str = "r", *args: Any, **kwargs: Any
    ) -> IO[Any] | FailingRead:
        file = opening(path, mode, *args, **kwargs)
        if path == ranks and "r" in mode:
            wrapper = FailingRead(file)
            wrappers.append(wrapper)
            return wrapper
        return file

    monkeypatch.setattr(Path, "open", open_ranks)
    out = tmp_path / "out"
    assert main(["report", str(record), "--out", str(out)]) == 0
    assert [wrapper.file.closed for wrapper in wrappers] == [True]
    assert capsys.readouterr().err == (
        f"prism report: cannot read {ranks}: {os.strerror(reported)}; "
        "the report leaves it out\n"
    )
    detail = _repeat_detail(out, "race")
    assert detail["ranks_file"] is None
    assert detail["raw_files"] == [
        f"jobs/{BOARD_ID}/a-board-swarm/r{r}-race.json" for r in range(4)
    ]
    jobs = out / "explorer" / "jobs"
    assert sorted(path.name for path in jobs.iterdir()) == [BOARD_ID, f"{BOARD_ID}.js"]
    copies = jobs / BOARD_ID
    assert sorted(
        path.relative_to(copies).as_posix()
        for path in copies.rglob("*")
        if path.is_file()
    ) == [f"a-board-swarm/r{r}-race.json" for r in range(4)]


@pytest.mark.parametrize("order", ["good-first", "good-second"])
def test_export_checks_one_path_that_two_records_list_with_different_hashes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], order: str
) -> None:
    records = tmp_path / "records"
    out = tmp_path / "out"
    record = RunRecord.model_validate_json((RECORDS / "fio-mixed.json").read_bytes())
    path = "a-fio-raw/r0-read-and-write-80.json"
    good = write_side_file(records, path, "raw", b'{"rank": 0}')
    other = SideFile(
        path=path, kind="raw", sha256=hashlib.sha256(b"other bytes").hexdigest()
    )
    good_id, other_id = (FIO_A, FIO_B) if order == "good-first" else (FIO_B, FIO_A)
    write_record(
        record.model_copy(
            update={
                "run_id": good_id,
                "repeat_index": 0,
                "job_id": "aaaaaaaaaaaa",
                "side_files": [good],
            }
        ),
        records,
    )
    other_file = write_record(
        record.model_copy(
            update={
                "run_id": other_id,
                "repeat_index": 1,
                "job_id": "bbbbbbbbbbbb",
                "side_files": [other],
            }
        ),
        records,
    )
    assert main(["report", str(records), "--out", str(out), "--json"]) == 0
    assert capsys.readouterr().err == _mismatch_line(other_file, path)
    details = [_repeat_detail(out, "read-and-write-80", rid) for rid in (FIO_A, FIO_B)]
    assert {detail["run_id"] for detail in details} == {FIO_A, FIO_B}
    for detail in details:
        assert detail["raw_files"] == (
            [f"jobs/{good_id}/a-fio-raw/r0-read-and-write-80.json"]
            if detail["run_id"] == good_id
            else []
        )
    jobs = out / "explorer" / "jobs"
    assert (jobs / good_id / path).read_bytes() == b'{"rank": 0}'
    assert not (jobs / other_id).exists()


def test_report_copies_one_side_path_of_two_records_to_each_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    records = tmp_path / "records"
    out = tmp_path / "out"
    record = RunRecord.model_validate_json((RECORDS / "fio-mixed.json").read_bytes())
    path = "shared/r0-read-and-write-80.json"
    dirs = [records / "a", records / "b"]
    cases = [(FIO_A, b'{"rank": 0}'), (FIO_B, b'{"rank": 1}')]
    for i, (directory, (run_id, data)) in enumerate(zip(dirs, cases)):
        side = write_side_file(directory, path, "raw", data)
        write_record(
            record.model_copy(
                update={
                    "run_id": run_id,
                    "repeat_index": i,
                    "job_id": "ab"[i] * 12,
                    "side_files": [side],
                }
            ),
            directory,
        )

    assert main(["report", *map(str, dirs), "--out", str(out)]) == 0
    assert capsys.readouterr().err == ""
    for run_id, data in cases:
        url = f"jobs/{run_id}/shared/r0-read-and-write-80.json"
        detail = _repeat_detail(out, "read-and-write-80", run_id)
        assert detail["raw_files"] == [url]
        assert (out / "explorer" / url).read_bytes() == data


@pytest.mark.parametrize(
    "run_ids",
    [(FIO_A, FIO_B), (FIO_B, FIO_A)],
    ids=["a-fio-first", "b-fio-first"],
)
def test_export_drops_a_changed_file_from_each_record_that_lists_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], run_ids: tuple[str, str]
) -> None:
    records = tmp_path / "records"
    out = tmp_path / "out"
    record = RunRecord.model_validate_json((RECORDS / "fio-mixed.json").read_bytes())
    path = "a-fio-raw/r0-read-and-write-80.json"
    side = write_side_file(records, path, "raw", b'{"rank": 0}')
    files = [
        write_record(
            record.model_copy(
                update={
                    "run_id": run_id,
                    "repeat_index": i,
                    "job_id": "ab"[i] * 12,
                    "side_files": [side],
                }
            ),
            records,
        )
        for i, run_id in enumerate(run_ids)
    ]
    (records / path).write_bytes(b'{"rank": 1}')
    assert main(["report", str(records), "--out", str(out), "--json"]) == 0
    assert capsys.readouterr().err == "".join(
        _mismatch_line(file, path) for file in sorted(files)
    )
    links = {
        rid: _repeat_detail(out, "read-and-write-80", rid)["raw_files"]
        for rid in (FIO_A, FIO_B)
    }
    assert links == {FIO_A: [], FIO_B: []}
    for rid in run_ids:
        assert not (out / "explorer" / "jobs" / rid).exists()


def test_export_copies_a_side_file_that_two_records_list_for_each_record(
    tmp_path: Path,
) -> None:
    records = tmp_path / "records"
    out = tmp_path / "out"
    record = RunRecord.model_validate_json((RECORDS / "fio-mixed.json").read_bytes())
    path = "a-fio-raw/r0-read-and-write-80.json"
    side = write_side_file(records, path, "raw", b'{"rank": 0}')
    for i, run_id in enumerate((FIO_A, FIO_B)):
        write_record(
            record.model_copy(
                update={
                    "run_id": run_id,
                    "repeat_index": i,
                    "job_id": "ab"[i] * 12,
                    "side_files": [side],
                }
            ),
            records,
        )

    code, err, opened = run_recording_opens(
        records, ["report", str(records), "--out", str(out), "--json"]
    )
    assert code == 0
    assert err == ""
    assert opened.count((records / path).resolve()) == 2
    links = {
        rid: _repeat_detail(out, "read-and-write-80", rid)["raw_files"]
        for rid in (FIO_A, FIO_B)
    }
    assert links == {
        FIO_A: [f"jobs/{FIO_A}/a-fio-raw/r0-read-and-write-80.json"],
        FIO_B: [f"jobs/{FIO_B}/a-fio-raw/r0-read-and-write-80.json"],
    }
    for rid in (FIO_A, FIO_B):
        assert (out / "explorer" / "jobs" / rid / path).read_bytes() == b'{"rank": 0}'


def test_recording_opens_leaves_no_python_audit_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After recording a report's opens, an audit event here runs no Python code.

    A Python audit hook stays for the life of the process and can make
    `sys.settrace` in another thread fail on Python 3.10. See
    `test_threads_that_set_a_trace_function_beside_the_fork_guard_never_fail`
    in `tests/unit/test_rank_forks.py`.
    """
    record = _write_board_race_record(tmp_path)
    addaudithook = sys.addaudithook

    # CPython's audit dispatch in Python/sysmodule.c suppresses profiling
    # inside hooks unless they set __cantrace__.
    def enable_hook_profiling(hook: object) -> None:
        if isinstance(hook, FunctionType):
            monkeypatch.setattr(hook, "__cantrace__", True, raising=False)

    def add_hook(hook: Callable[[str, tuple[object, ...]], object]) -> None:
        enable_hook_profiling(hook)
        addaudithook(hook)

    monkeypatch.setattr(sys, "addaudithook", add_hook)
    code, _, opened = run_recording_opens(tmp_path, ["report", str(record)])
    assert code == 0
    assert record.resolve() in opened

    calls: list[str] = []

    def profile(frame: FrameType, event: str, _arg: object) -> None:
        if event == "call":
            calls.append(frame.f_code.co_name)

    sys.setprofile(profile)
    try:
        sys.audit("prism.test.probe")
    finally:
        sys.setprofile(None)
    assert calls == []


def test_run_page_rechecks_each_newly_linked_raw_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = _write_fio_raw_record(tmp_path)
    rank5 = "b-fio-raw/r5-read-and-write-80.json"
    rank64 = "b-fio-raw/r64-read-and-write-80.json"
    (tmp_path / rank5).write_bytes(b"changed")
    (tmp_path / rank64).write_bytes(b"changed")
    out = tmp_path / "out"
    assert main(["report", str(record), "--out", str(out)]) == 0
    assert capsys.readouterr().err == _mismatch_line(record, rank5) + _mismatch_line(
        record, rank64
    )
    detail = _repeat_detail(out, "read-and-write-80")
    assert detail["raw_files"] == [
        f"jobs/{FIO_B}/b-fio-raw/r{rank}-read-and-write-80.json"
        for rank in (*range(5), *range(6, 64), 65)
    ]
    assert detail.get("cut", {}).get("raw_files") is None


def test_run_page_counts_a_changed_raw_file_it_does_not_link(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = _write_fio_raw_record(tmp_path)
    (tmp_path / "b-fio-raw/r65-read-and-write-80.json").write_bytes(b"changed")
    assert main(["report", str(record)]) == 0
    assert capsys.readouterr().err == ""
    out = tmp_path / "out"
    assert main(["report", str(record), "--out", str(out)]) == 0
    assert capsys.readouterr().err == ""
    detail = _repeat_detail(out, "read-and-write-80")
    assert detail["raw_files"] == [
        f"jobs/{FIO_B}/b-fio-raw/r{rank}-read-and-write-80.json" for rank in range(64)
    ]
    assert detail["cut"]["raw_files"] == (
        "Left out: 2 of 66 raw files. The links above are those of the 64 "
        "lowest-numbered ranks. The record's side_files list every file."
    )


def test_run_page_neither_links_nor_counts_a_verify_doc(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    records = tmp_path / "records"
    record = _write_agent_session_record(records)
    raw_dir = f"{record.stem}-agent"
    doc = RunRecord.model_validate_json(record.read_bytes())
    (records / f"{record.stem}.ranks.json.gz").unlink()
    verify = write_side_file(
        records, f"{raw_dir}/r0-verify.json", "raw", b'{"window": 1}'
    )
    record = write_record(
        doc.model_copy(update={"side_files": [*(doc.side_files or ()), verify]}),
        records,
    )
    (records / verify.path).write_bytes(b"changed")

    assert main(["report", str(record)]) == 0
    assert capsys.readouterr().err == ""
    out = tmp_path / "out"
    assert main(["report", str(record), "--out", str(out)]) == 0
    missing_ranks = records / f"{record.stem}.ranks.json.gz"
    strerror = os.strerror(errno.ENOENT)
    assert capsys.readouterr().err == (
        f"prism report: cannot read {missing_ranks}: {strerror}; the report leaves it out\n"
    )
    for phase in ("startup", "steady"):
        detail = _repeat_detail(out, phase)
        assert detail["raw_files"] == [f"jobs/{record.stem}/{raw_dir}/r0-{phase}.json"]
        assert "cut" not in detail


def _repeat_detail(
    out: Path, phase_label: str, rid: str | None = None
) -> dict[str, Any]:
    jobs = out / "explorer" / "jobs"
    paths = jobs.glob("*.js") if rid is None else [jobs / f"{rid}.js"]
    [path] = paths
    doc = job_data(path.read_text())
    [phase] = [p for p in doc["phases"] if p["label"] == phase_label]
    detail: dict[str, Any] = phase["detail"]
    return detail


def test_run_page_links_next_raw_file_when_a_linked_file_changed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = _write_fio_raw_record(tmp_path)
    changed = "b-fio-raw/r5-read-and-write-80.json"
    (tmp_path / changed).write_bytes(b"changed")
    out = tmp_path / "out"
    assert main(["report", str(record), "--out", str(out)]) == 0
    assert capsys.readouterr().err == _mismatch_line(record, changed)
    detail = _repeat_detail(out, "read-and-write-80")
    assert [r["rank"] for r in detail["ranks"]] == [0]
    assert detail["raw_files"] == [
        f"jobs/{FIO_B}/b-fio-raw/r{rank}-read-and-write-80.json"
        for rank in (*range(5), *range(6, 65))
    ]
    assert (
        out / "explorer" / "jobs" / FIO_B / "b-fio-raw/r64-read-and-write-80.json"
    ).read_bytes() == b"{}"
    assert detail["cut"]["raw_files"] == (
        "Left out: 1 of 65 raw files. The links above are those of the 64 "
        "lowest-numbered ranks. The record's side_files list every file."
    )


def test_report_drops_changed_parsed_raw_doc_and_its_link(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = _write_board_race_record(tmp_path)
    (tmp_path / "a-board-swarm/r1-race.json").write_bytes(
        json.dumps(race_doc(200)).encode()
    )
    out = tmp_path / "out"
    assert main(["report", str(record), "--out", str(out)]) == 0
    assert capsys.readouterr().err == _mismatch_line(
        record, "a-board-swarm/r1-race.json"
    )
    summary = json.loads((out / "summary.json").read_bytes())
    [cell] = summary["cells"]
    assert (cell["tries"], cell["caveats"]) == (None, ["missing raw rank 1"])
    assert _repeat_detail(out, "race")["raw_files"] == [
        f"jobs/{BOARD_ID}/a-board-swarm/r0-race.json",
        f"jobs/{BOARD_ID}/a-board-swarm/r2-race.json",
        f"jobs/{BOARD_ID}/a-board-swarm/r3-race.json",
    ]


def test_export_checks_linked_raw_doc_without_parse_pass(tmp_path: Path) -> None:
    record_file = _write_board_race_record(tmp_path)
    record = RunRecord.model_validate_json(record_file.read_bytes())
    (tmp_path / "a-board-swarm/r1-race.json").write_bytes(b"{}")
    summary = build_summary([record])
    disclosure = build_disclosure([record])
    out = tmp_path / "out"

    _, left_out = export(summary, {record_file: record}, out, disclosure)

    assert [
        (file.relative_to(tmp_path).as_posix(), side.path, error)
        for file, side, error in left_out
    ] == [(f"{BOARD_ID}.json", "a-board-swarm/r1-race.json", None)]
    assert _repeat_detail(out, "race")["raw_files"] == [
        f"jobs/{BOARD_ID}/a-board-swarm/r0-race.json",
        f"jobs/{BOARD_ID}/a-board-swarm/r2-race.json",
        f"jobs/{BOARD_ID}/a-board-swarm/r3-race.json",
    ]


@pytest.mark.parametrize(
    ("placement", "nodes", "docs", "expected"),
    [
        pytest.param(
            "cross_node",
            [0, 0, 1, 1],
            [None, IDLE, READ, READ],
            (1, "pooled and correlated", 200),
            id="idle-reader-adds-no-node",
        ),
        pytest.param(
            "same_node",
            [0, 0, 1, 1],
            [None, READ, READ, READ],
            (2, "pooled and correlated", 300),
            id="healthy-same-node",
        ),
        pytest.param(
            "cross_node",
            [0, 0, 1, 1],
            [None, READ, READ, IDLE],
            (2, "one reader per node", 200),
            id="one-active-reader-per-node",
        ),
        pytest.param(
            "cross_node",
            [0, 0, 1, 1],
            [IDLE, IDLE, READ, READ],
            (1, "pooled and correlated", 200),
            id="zero-read-writer-file",
        ),
        pytest.param(
            "cross_node",
            [0, 0, 1, 1],
            [None, READ, READ, None],
            (None, None, None),
            id="missing-reader-file",
        ),
        pytest.param(
            "cross_node",
            [0, 0, 1, 1],
            [None, race_doc(None), race_doc(None), race_doc(None)],
            (0, None, None),
            id="older-file-without-tries",
        ),
        pytest.param(
            "cross_node",
            [rank // 8 for rank in range(256)],
            [None, *[IDLE] * 7, *[READ] * 248],
            (31, "pooled and correlated", 24800),
            id="default-32-by-8",
        ),
    ],
)
def test_board_reader_nodes_count_only_files_that_show_reads(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    placement: str,
    nodes: list[int],
    docs: list[dict[str, Any] | None],
    expected: tuple[int | None, str | None, int | None],
) -> None:
    """`prism report` counts a node in a `swarm.board` race cell's `reader_nodes`
    only when a rank on it kept a raw file with tries, so a reader that had no
    board to read, as on the writer's node under `cross_node`, adds none, and
    `delay_pooling` judges the same readers. A missing reader file leaves both
    empty, and a file of a build before `tries` shows no read."""
    shares = [(n, SECOND, 0, 100 if d is READ else 0) for n, d in zip(nodes, docs)]
    params = {"boards": 1, "placement": placement}
    record = make_record(
        make_phase(shares, name="race"),
        scenario="swarm.board",
        fs_type="nfs",
        params=params,
    ).model_dump(mode="json")
    record["target"]["mount_source"] = "server:/export"
    record["side_files"] = []
    for rank, doc in enumerate(docs):
        if doc is not None:
            data = json.dumps(doc).encode()
            (tmp_path / f"r{rank}-race.json").write_bytes(data)
            sha = hashlib.sha256(data).hexdigest()
            side = {"path": f"r{rank}-race.json", "kind": "raw", "sha256": sha}
            record["side_files"].append(side)
    path = tmp_path / "record.json"
    path.write_text(json.dumps(record))
    out = tmp_path / "out"
    assert report(capsys, str(path), "--out", str(out))[0] == 0
    summary = json.loads((out / "summary.json").read_text())
    (cell,) = [c for c in summary["cells"] if c["direction"] == "all"]
    found = (cell["reader_nodes"], cell["delay_pooling"], cell["tries"])
    assert found == expected
