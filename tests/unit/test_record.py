# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""RunRecord v1 against its golden fixture, the run id format, and the atomic
writer."""

import errno
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import typing
from array import array
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from support.records import INVALID_SIDE_FILE_PATHS, fio_top_bin_doc

from prism_bench import record as record_module
from prism_bench.clock import FakeClock
from prism_bench.errors import error_notes
from prism_bench.measure import RankPhase, SpanKind
from prism_bench.record import (
    CacheInfo,
    ClientCounters,
    HistogramRecord,
    LatencyRecord,
    NodeCounters,
    NodeMount,
    PerRankRecord,
    PhaseRecord,
    RunRecord,
    SideFile,
    new_run_id,
    read_side_file,
    tool_info,
    write_record,
    write_side_file,
)
from prism_bench.remote.bundle import build_bundle
from prism_bench.report import render_text
from prism_bench.runner import run_job
from prism_bench.source import source_hash
from prism_bench.stats import LatencyHistogram, LatencySummary, reduce_phase

GOLDEN = Path(__file__).parents[1] / "golden" / "record_v1_ok.json"
RUN_ID = "selftest.sleep-20260928T120000Z-0123abcd"
SIDE_FILE_PATH_PATTERN = (
    r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,119}(/[A-Za-z0-9_][A-Za-z0-9._-]{0,119})?$"
)


@pytest.mark.parametrize(
    ("scenario", "version", "top_bin", "migrates"),
    [
        ("fio.job", 7, True, True),
        ("fio.job", None, True, True),
        ("fio.job", 7, False, False),
        ("fio.job", 9, True, False),
        ("data.write", 7, True, False),
    ],
    ids=["v7-top-bin", "unversioned", "v7-closed", "v9", "other-scenario"],
)
def test_load_fio_top_bin(
    scenario: str, version: int | None, top_bin: bool, migrates: bool
) -> None:
    doc = fio_top_bin_doc(scenario=scenario, version=version, top_bin=top_bin)
    [phase] = RunRecord.model_validate(doc).phases
    assert phase.directions is not None
    sources = (doc["phases"][0], doc["phases"][0]["directions"]["read"])
    for latency, source in zip(
        (phase.latency, phase.directions["read"].latency), sources, strict=True
    ):
        original = source["latency"]
        expected = dict(original)
        if migrates:
            expected.update(open_from_ns=17_045_651_456)
            for key in ("p50_ns", "p90_ns", "p99_ns", "p999_ns"):
                expected[key] = 17_045_651_456
        assert latency.model_dump(exclude_unset=True) == expected
    assert (
        phase.directions["write"].latency.model_dump(exclude_unset=True)
        == (doc["phases"][0]["directions"]["write"]["latency"])
    )


@pytest.mark.parametrize(
    ("scenario", "version", "completed", "wall_ns", "wire_per_op", "expected", "rate"),
    [
        (
            "fio.job",
            7,
            (125_000, 100_000, 25_000),
            1_000_000_000,
            1.25,
            (125_000, 125_000.0, 100_000, 100_000.0, 25_000, 25_000.0, 1.0, 100_000),
            "125000.0 IOPS",
        ),
        (
            "fio.job",
            None,
            (125_000, 100_000, 25_000),
            1_000_000_000,
            1.25,
            (125_000, 125_000.0, 100_000, 100_000.0, 25_000, 25_000.0, 1.0, 100_000),
            "125000.0 IOPS",
        ),
        (
            "fio.job",
            7,
            (0, 0, 0),
            1_000_000_000,
            1.25,
            (0, 0.0, 0, 0.0, 0, 0.0, None, 100_000),
            "0.0 IOPS",
        ),
        (
            "fio.job",
            8,
            (125_000, 100_000, 25_000),
            1_000_000_000,
            1.25,
            (100_000, 100_000.0, 80_000, 80_000.0, 20_000, 20_000.0, 1.25, 100_000),
            "100000.0 IOPS",
        ),
        (
            "fio.job",
            9,
            (125_000, 100_000, 25_000),
            1_000_000_000,
            1.25,
            (100_000, 100_000.0, 80_000, 80_000.0, 20_000, 20_000.0, 1.25, 100_000),
            "100000.0 IOPS",
        ),
        (
            "data.write",
            7,
            (125_000, 100_000, 25_000),
            1_000_000_000,
            1.25,
            (100_000, 100_000.0, 80_000, 80_000.0, 20_000, 20_000.0, 1.25, 100_000),
            "100000.0 IOPS",
        ),
        (
            "fio.job",
            7,
            (125_000, 98_000, 27_000),
            2_000_000_000,
            None,
            (125_000, 62_500.0, 98_000, 49_000.0, 27_000, 13_500.0, None, 100_000),
            "62500.0 IOPS",
        ),
        (
            "fio.job",
            8,
            (125_000, 98_000, 27_000),
            2_000_000_000,
            None,
            (100_000, 100_000.0, 80_000, 80_000.0, 20_000, 20_000.0, None, 100_000),
            "100000.0 IOPS",
        ),
    ],
    ids=[
        "v7",
        "unversioned",
        "v7-none-completed",
        "v8",
        "v9",
        "other-scenario",
        "v7-two-second-wall",
        "v8-two-second-wall",
    ],
)
def test_old_fio_ops_count_completions(
    scenario: str,
    version: int | None,
    completed: tuple[int, int, int],
    wall_ns: int,
    wire_per_op: float | None,
    expected: tuple[int, float, int, float, int, float, float | None, int],
    rate: str,
) -> None:
    doc = fio_top_bin_doc(scenario=scenario, version=version, top_bin=False)
    doc["params"]["job"] = "full"
    [phase_doc] = doc["phases"]
    read_doc = phase_doc["directions"]["read"]
    write_doc = phase_doc["directions"]["write"]
    phase_doc.update(
        ops=100_000, ops_per_s=100_000.0, wall_ns=wall_ns, wire_per_op=wire_per_op
    )
    read_doc.update(ops=80_000, ops_per_s=80_000.0)
    write_doc.update(ops=20_000, ops_per_s=20_000.0)
    phase_doc["per_rank"][0]["ops"] = 100_000
    phase_doc["latency"]["n"] = completed[0]
    read_doc["latency"]["n"] = completed[1]
    write_doc["latency"]["n"] = completed[2]

    record = RunRecord.model_validate(doc)
    [phase] = record.phases
    assert phase.directions is not None
    read = phase.directions["read"]
    write = phase.directions["write"]
    assert (
        phase.ops,
        phase.ops_per_s,
        read.ops,
        read.ops_per_s,
        write.ops,
        write.ops_per_s,
        phase.wire_per_op,
        phase.per_rank[0].ops,
    ) == expected
    row = render_text([record]).splitlines()[3]
    assert " ".join(row.split()) == (
        f"- {scenario} read-and-write-80 1 8.19 GB/s 7.63 GiB/s {rate} 3.07 ms good ok"
    )


@pytest.mark.parametrize(
    ("version", "wire_per_op", "expected", "rate"),
    [
        (
            6,
            3.125,
            (
                6_800_000,
                81_194.02985074627,
                6_800_000,
                81_194.02985074627,
                1.1029411764705883,
                2_400_000,
            ),
            "81194.0 IOPS",
        ),
        (
            7,
            3.125,
            (
                6_800_000,
                81_194.02985074627,
                6_800_000,
                81_194.02985074627,
                1.1029411764705883,
                2_400_000,
            ),
            "81194.0 IOPS",
        ),
        (
            7,
            0.0,
            (
                6_800_000,
                81_194.02985074627,
                6_800_000,
                81_194.02985074627,
                0.0,
                2_400_000,
            ),
            "81194.0 IOPS",
        ),
        (
            8,
            3.125,
            (
                2_400_000,
                28_656.716417910447,
                2_400_000,
                28_656.716417910447,
                3.125,
                2_400_000,
            ),
            "28656.7 IOPS",
        ),
        (
            9,
            3.125,
            (
                2_400_000,
                28_656.716417910447,
                2_400_000,
                28_656.716417910447,
                3.125,
                2_400_000,
            ),
            "28656.7 IOPS",
        ),
    ],
    ids=["v6", "v7", "v7-zero-wire", "v8", "v9"],
)
def test_old_fio_write_only_phase_counts_completions(
    version: int,
    wire_per_op: float,
    expected: tuple[int, float, int, float, float, int],
    rate: str,
) -> None:
    doc = fio_top_bin_doc(version=version, top_bin=False)
    doc["params"]["job"] = "full"
    [phase_doc] = doc["phases"]
    del phase_doc["directions"]["read"]
    write_doc = phase_doc["directions"]["write"]
    phase_doc.update(
        name="write-iops",
        ops=2_400_000,
        ops_per_s=28_656.716417910447,
        wall_ns=83_750_000_000,
        wire_per_op=wire_per_op,
    )
    write_doc.update(ops=2_400_000, ops_per_s=28_656.716417910447)
    phase_doc["per_rank"][0]["ops"] = 2_400_000
    phase_doc["latency"]["n"] = 6_800_000
    write_doc["latency"]["n"] = 6_800_000

    record = RunRecord.model_validate(doc)
    [phase] = record.phases
    assert phase.directions is not None
    assert list(phase.directions) == ["write"]
    write = phase.directions["write"]
    assert (
        phase.ops,
        phase.ops_per_s,
        write.ops,
        write.ops_per_s,
        phase.wire_per_op,
        phase.per_rank[0].ops,
    ) == pytest.approx(expected, rel=1e-12)
    rows = render_text([record]).splitlines()[3:]
    assert [" ".join(row.split()) for row in rows] == [
        f"- fio.job write-iops 1 8.19 GB/s 7.63 GiB/s {rate} 3.07 ms good ok",
        f"write 1.64 GB/s 1.53 GiB/s {rate} 4.10 ms",
    ]


@pytest.mark.parametrize("wall_ns", [0, -1], ids=["zero", "negative"])
def test_old_fio_phase_without_a_wall_is_refused(wall_ns: int) -> None:
    doc = fio_top_bin_doc(version=7, top_bin=False)
    doc["phases"][0].update(ops=100_000, wall_ns=wall_ns)
    message = f"phase read-and-write-80 has wall_ns {wall_ns}, so its completed IOs give no ops_per_s"
    with pytest.raises(ValidationError, match=message):
        RunRecord.model_validate(doc)

    doc["phases"][0]["ops"] = 125_000
    [phase] = RunRecord.model_validate(doc).phases
    assert (phase.ops, phase.wall_ns) == (125_000, wall_ns)

    doc["phases"][0]["ops"] = 100_000
    doc["scenario_version"] = 8
    [phase] = RunRecord.model_validate(doc).phases
    assert (phase.ops, phase.wall_ns) == (100_000, wall_ns)


def test_record_without_missing_cache_counts_loads() -> None:
    """Cache blocks written before missing paths were counted still load."""
    doc = json.loads(GOLDEN.read_text())
    del doc["phases"][0]["cache"]["missing"]
    del doc["phases"][0]["cache"]["missing_first"]
    info = RunRecord.model_validate(doc).phases[0].cache
    assert info is not None
    assert (info.missing, info.missing_first) == (None, None)


def test_round_trip_fixture() -> None:
    text = GOLDEN.read_text()
    record = RunRecord.model_validate_json(text)
    serialized = json.loads(record.model_dump_json())
    for phase in serialized["phases"]:
        for name in ("latency", "onset_latency"):
            assert phase[name].pop("open_from_ns") is None
    assert serialized == json.loads(text)
    assert record.started_at == datetime(2026, 9, 28, 12, tzinfo=timezone.utc)

    # The fixture's first phase is the four-rank known answer with one op per
    # rank: wall 400 ms, 4e9 bytes, skew bound 4 ms, so concurrency_ratio 96 / 404. It
    # is the victim's quiet_pre pass of a neighbor job, whose victim ranks run two
    # to a node, each node on its own target. Each op's 10**9 bytes split evenly
    # over its 100 ms intervals, and 10**9 / 3 rounds down twice.
    split = {
        100: [10**9],
        200: [5 * 10**8] * 2,
        300: [333_333_333, 333_333_333, 333_333_334],
        400: [25 * 10**7] * 4,
    }
    ranks = [
        RankPhase(
            rank=r,
            name="sleep",
            kind=SpanKind.MEASURED,
            t0_ns=1_000,
            t1_ns=1_000 + ms * 10**6,
            bytes=10**9,
            ops=1,
            latencies_ns=array("q", [ms * 10**6]),
            first_op_offset_ns=0,
            first_op_ns=ms * 10**6,
            bytes_per_s=[10**9],
            op_ends_ns=(ms * 10**6,),
            bytes_per_interval=split[ms],
        )
        for r, ms in enumerate([100, 200, 300, 400])
    ]
    per_rank = [
        PerRankRecord(
            rank=r,
            duration_ns=ms * 10**6,
            bytes=10**9,
            ops=1,
            node=r // 2,
            target=r // 2,
        )
        for r, ms in enumerate([100, 200, 300, 400])
    ]
    phase = PhaseRecord.from_result(
        reduce_phase(ranks, 4_000_000),
        per_rank,
        started_at=datetime(2026, 9, 28, 12, 0, 0, 500_000, tzinfo=timezone.utc),
        start_spread_ns=3_500_000,
        cache=CacheInfo(policy="as-is", drop_method="none", residency_before_pct=0.0),
        stonewall_ns=10**9,
        exhausted_ranks=4,
        client=[ClientCounters(node=n, target=n) for n in (0, 1)],
        role="victim",
        pass_="quiet_pre",
    )
    assert phase == record.phases[0]
    assert (phase.wall_ns, phase.concurrency_ratio, phase.herd_ratio) == (
        400_000_000,
        96 / 404,
        1.0,
    )


@pytest.mark.parametrize(
    ("path", "value", "error_type"),
    [
        pytest.param(["extra"], 1, "extra_forbidden", id="extra_top"),
        pytest.param(
            ["phases", 0, "latency", "extra"], 1, "extra_forbidden", id="extra_latency"
        ),
        pytest.param(
            ["started_at"], "2026-09-28T12:00:00", "timezone_aware", id="naive_time"
        ),
        pytest.param(
            ["started_at"], "2026-09-28T14:00:00+02:00", "value_error", id="offset_time"
        ),
        pytest.param(
            ["schema_version"], "prism.record/v3", "literal_error", id="schema_v3"
        ),
        pytest.param(
            ["target_list", 1], "/mnt/elsewhere", "value_error", id="undescribed_target"
        ),
        pytest.param(
            ["workload", "param_scale", "ops"], "per_node", "literal_error", id="scale"
        ),
        pytest.param(
            ["phases", 0, "latency", "histogram", "counts", "719"],
            2,
            "value_error",
            id="histogram_not_n",
        ),
        pytest.param(
            ["phases", 0, "intervals", "ops", 0], 2, "value_error", id="ops_not_phase"
        ),
        pytest.param(
            ["phases", 0, "intervals", "bytes", 3],
            250_000_001,
            "value_error",
            id="bytes_not_phase",
        ),
        pytest.param(
            ["phases", 0, "intervals", "bytes"], [4 * 10**9], "value_error", id="short"
        ),
        pytest.param(
            ["phases", 0, "intervals", "width_ns"],
            5 * 10**7,
            "value_error",
            id="grid_short_of_wall",
        ),
        pytest.param(
            ["phases", 0, "intervals", "width_ns"],
            2 * 10**8,
            "value_error",
            id="grid_past_wall",
        ),
        pytest.param(
            ["phases", 0, "errno_counts"],
            {"EIO": 1},
            "value_error",
            id="errors_not_phase",
        ),
        pytest.param(
            ["side_files"],
            [{"path": "r.ranks.json.gz", "kind": "ranks", "sha256": "AB" * 32}],
            "string_pattern_mismatch",
            id="sha256_not_hex",
        ),
        pytest.param(
            ["phases", 0, "hazards"],
            {
                "leftovers": {
                    "fallbacks": -1,
                    "retries": 0,
                    "silly_renamed": 0,
                    "enotempty": 0,
                    "witness": None,
                }
            },
            "greater_than_equal",
            id="negative_hazard_count",
        ),
    ],
)
def test_record_rejects(path: list[str | int], value: object, error_type: str) -> None:
    doc: Any = json.loads(GOLDEN.read_text())
    *parents, leaf = path
    node = doc
    for key in parents:
        node = node[key]
    node[leaf] = value
    with pytest.raises(ValidationError) as info:
        RunRecord.model_validate(doc)
    assert [e["type"] for e in info.value.errors()] == [error_type]


def test_record_without_hazards_loads() -> None:
    doc = json.loads(GOLDEN.read_text())
    for phase in doc["phases"]:
        del phase["hazards"]
    record = RunRecord.model_validate(doc)
    assert [phase.hazards for phase in record.phases] == [None] * 4


def test_revisit_record_schema() -> None:
    doc = json.loads(GOLDEN.read_text())
    doc["phases"][0]["revisit"] = {
        "interval_s": 0.5,
        "rounds": 4,
        "due": 16,
        "done": 15,
        "late": 1,
        "response": {"p50_ns": 2000, "p90_ns": 9000, "p99_ns": None},
        "bridge_ns": 41_000_000,
    }
    record = RunRecord.model_validate(doc)
    for phase in doc["phases"]:
        for name in ("latency", "onset_latency"):
            phase[name]["open_from_ns"] = None
    assert json.loads(record.model_dump_json()) == doc
    schema = RunRecord.model_json_schema(mode="serialization")
    assert list(schema["$defs"]["RevisitRecord"]["properties"]) == [
        "interval_s",
        "rounds",
        "due",
        "done",
        "late",
        "response",
        "bridge_ns",
    ]


def test_record_without_workload_loads() -> None:
    doc = json.loads(GOLDEN.read_text())
    del doc["workload"]
    assert RunRecord.model_validate(doc).workload is None


def test_record_without_pressure_delegation_and_effective_options_loads() -> None:
    doc = json.loads(GOLDEN.read_text())
    for phase in doc["phases"]:
        for counters in phase["node_counters"] or []:
            for key in ("cpu_some_us", "delegreturns", "interval_ns", "netns"):
                del counters[key]
    for facts in doc["node_facts"]:
        for mount in filter(None, facts["mounts"]):
            del mount["effective_options"]

    record = RunRecord.model_validate(doc)

    assert [
        (c.cpu_some_us, c.delegreturns, c.interval_ns)
        for p in record.phases
        for c in p.node_counters or []
    ] == [(None, None, None)] * 2
    assert [
        m.effective_options
        for f in record.node_facts or []
        for m in f.mounts
        if m is not None
    ] == [None] * 7


def test_pressure_delegation_and_effective_options_round_trip() -> None:
    counters = NodeCounters(
        node=1,
        cpu_busy_pct=None,
        net=None,
        mem_used_bytes=None,
        cpu_some_us=6_000_000,
        delegreturns=240,
        interval_ns=60_000_000_000,
        netns="net:[4026532001]",
        netns_host=False,
    )
    mount = NodeMount(
        source="srv:/x", options={}, effective_options={"lookupcache": "all"}
    )

    assert json.loads(counters.model_dump_json()) == {
        "node": 1,
        "cpu_busy_pct": None,
        "net": None,
        "mem_used_bytes": None,
        "cpu_some_us": 6000000,
        "delegreturns": 240,
        "interval_ns": 60000000000,
        "netns": "net:[4026532001]",
        "netns_host": False,
        "dentries_before": None,
        "dentries_after": None,
        "memory_cgroup": None,
        "unread": {},
    }
    assert NodeCounters.model_validate_json(counters.model_dump_json()) == counters
    assert NodeMount.model_validate_json(mount.model_dump_json()) == mount


def test_workload_without_phase_units_loads() -> None:
    doc = json.loads(GOLDEN.read_text())
    del doc["workload"]["phase_op_unit"]
    doc["workload"]["param_scale"]["ops"] = None
    workload = RunRecord.model_validate(doc).workload
    assert workload is not None
    assert (workload.phase_op_unit, workload.param_scale["ops"]) == ({}, None)


@pytest.mark.parametrize(
    "now",
    [
        pytest.param(datetime(2026, 9, 28, 12, 0, 0, tzinfo=timezone.utc), id="utc"),
        pytest.param(
            datetime(2026, 9, 28, 14, 0, 0, tzinfo=timezone(timedelta(hours=2))),
            id="offset",
        ),
    ],
)
def test_run_id_format(now: datetime) -> None:
    run_id = new_run_id("metadata.create", now=now)
    assert re.fullmatch(r"metadata\.create-20260928T120000Z-[0-9a-f]{8}", run_id)


def test_run_id_rejects_naive() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        new_run_id("metadata.create", now=datetime(2026, 9, 28, 12))


def test_write_record_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    record = RunRecord.model_validate_json(GOLDEN.read_text())
    out = tmp_path / "out"
    path = write_record(record, out)
    assert path == out / f"{RUN_ID}.json"
    assert os.listdir(out) == [f"{RUN_ID}.json"]
    assert RunRecord.model_validate_json(path.read_text()) == record

    def fail(src: object, dst: object) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        write_record(record, tmp_path / "failed")
    assert os.listdir(tmp_path / "failed") == []


def _fsynced(mp: pytest.MonkeyPatch, root: Path) -> list[str]:
    """Log the path of each fd that `os.fsync` syncs, relative to `root`, with a temp
    file's random hex as `<hex>`, and return the log."""
    synced: list[str] = []
    real_fsync = os.fsync

    def fsync(fd: int) -> None:
        path = Path(os.readlink(f"/proc/self/fd/{fd}")).relative_to(root)
        synced.append(re.sub(r"\.[0-9a-f]{8}\.tmp$", ".<hex>.tmp", str(path)))
        real_fsync(fd)

    mp.setattr(os, "fsync", fsync)
    return synced


def test_record_in_a_new_dir_fsyncs_each_created_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record written into `out/a/b`, none of which exists, fsyncs the parent of
    each directory it creates, from the top down, then its temp file and `out/a/b`.
    A side file in the new directory `out/a/b/r-selftest` fsyncs `out/a/b` and no
    directory above it."""
    record = RunRecord.model_validate_json(GOLDEN.read_text())
    synced = _fsynced(monkeypatch, tmp_path)
    out_dir = tmp_path / "out" / "a" / "b"
    write_record(record, out_dir)
    write_side_file(out_dir, "r-selftest/r0-sleep.json", "raw", b"{}")
    assert synced == [
        ".",
        "out",
        "out/a",
        f"out/a/b/.{RUN_ID}.json.<hex>.tmp",
        "out/a/b",
        "out/a/b",
        "out/a/b/r-selftest/.r0-sleep.json.<hex>.tmp",
        "out/a/b/r-selftest",
    ]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
def test_record_under_an_unreadable_parent_warns_in_place_of_its_fsync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A record written into `wx/a/b`, where `wx` has mode 0300, which this user
    may write but not read, prints one warning naming `wx` and `wx/a` in place of
    the fsync of `wx`, and still fsyncs `wx/a`, its temp file, and `wx/a/b`. A side
    file in the new directory `wx/a/b/r-selftest`, whose parent this user may read,
    prints nothing."""
    record = RunRecord.model_validate_json(GOLDEN.read_text())
    wx = tmp_path / "wx"
    wx.mkdir()
    synced = _fsynced(monkeypatch, tmp_path)
    out_dir = wx / "a" / "b"
    wx.chmod(0o300)
    try:
        path = write_record(record, out_dir)
        write_side_file(out_dir, "r-selftest/r0-sleep.json", "raw", b"{}")
    finally:
        wx.chmod(0o700)
    assert synced == [
        "wx/a",
        f"wx/a/b/.{RUN_ID}.json.<hex>.tmp",
        "wx/a/b",
        "wx/a/b",
        "wx/a/b/r-selftest/.r0-sleep.json.<hex>.tmp",
        "wx/a/b/r-selftest",
    ]
    assert capsys.readouterr().err == (
        f"prism: warning: cannot fsync {wx}: Permission denied, so {wx / 'a'} may "
        "not survive a crash\n"
    )
    assert RunRecord.model_validate_json(path.read_text()) == record


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
def test_record_in_an_unreadable_out_dir_warns_in_place_of_its_fsync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A record written into the existing `wx`, of mode 0300, fsyncs its temp file,
    renames it into place, and prints one warning naming `wx` and the record in
    place of the fsync of `wx`."""
    record = RunRecord.model_validate_json(GOLDEN.read_text())
    wx = tmp_path / "wx"
    wx.mkdir()
    synced = _fsynced(monkeypatch, tmp_path)
    wx.chmod(0o300)
    try:
        path = write_record(record, wx)
    finally:
        wx.chmod(0o700)
    assert (path, synced) == (wx / f"{RUN_ID}.json", [f"wx/.{RUN_ID}.json.<hex>.tmp"])
    assert capsys.readouterr().err == (
        f"prism: warning: cannot fsync {wx}: Permission denied, so "
        f"{wx / RUN_ID}.json may not survive a crash\n"
    )
    assert RunRecord.model_validate_json(path.read_text()) == record


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
@pytest.mark.parametrize(
    ("params", "code", "status", "files"),
    [
        ({}, 0, "ok", ["{run_id}.ranks.json.gz", "{run_id}.json"] * 2),
        ({"fail_rank": 0}, 4, "failed", ["{run_id}.json"] * 2),
    ],
    ids=["ok", "failed"],
)
def test_run_into_an_unreadable_out_dir_keeps_its_record(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    params: dict[str, int],
    code: int,
    status: str,
    files: list[str],
) -> None:
    """A run whose out_dir `wx` has mode 0300 writes its record and returns its own
    exit code, with one warning for each file it writes in `wx`, before teardown
    and again after it. A run that passes writes the ranks file and the record,
    and one whose only phase failed writes no ranks file."""
    target = tmp_path / "target"
    target.mkdir()
    wx = tmp_path / "wx"
    wx.mkdir()
    clock = FakeClock()
    wx.chmod(0o300)
    try:
        got = run_job(
            "selftest.sleep",
            str(target),
            {"ops": 2, **params},
            wx,
            environ={},
            clock=clock,
            sleep=clock.advance,
        )
    finally:
        wx.chmod(0o700)
    [path] = wx.glob("*.json")
    record = json.loads(path.read_text())
    warned = [
        line
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("prism: warning:")
    ]
    assert (got, record["status"], record["teardown"], warned) == (
        code,
        status,
        "done",
        [
            f"prism: warning: cannot fsync {wx}: Permission denied, so "
            f"{wx / f.format(run_id=record['run_id'])} may not survive a crash"
            for f in files
        ],
    )


@pytest.mark.parametrize(
    ("syscall", "code"),
    [("open", errno.EIO), ("fsync", errno.EIO), ("fsync", errno.EACCES)],
    ids=["open-EIO", "fsync-EIO", "fsync-EACCES"],
)
@pytest.mark.parametrize(
    ("failed_dir", "kept"),
    [(".", []), ("out", [f"{RUN_ID}.json"])],
    ids=["parent", "out_dir"],
)
def test_record_dir_sync_error_fails_the_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    syscall: str,
    code: int,
    failed_dir: str,
    kept: list[str],
) -> None:
    """A record write into `out` raises the EIO of the open of a directory for its
    fsync, and the EIO or EACCES of that fsync: for the parent of `out`, which it
    creates, before it creates a file, and for `out`, which it finds in place,
    after the rename put the record there."""
    record = RunRecord.model_validate_json(GOLDEN.read_text())
    out = tmp_path / "out"
    if failed_dir == "out":
        out.mkdir()
    failing = str(tmp_path / failed_dir)
    real = getattr(os, syscall)

    def call(target: Any, *args: Any) -> Any:
        fd_path = f"/proc/self/fd/{target}"
        path = os.readlink(fd_path) if syscall == "fsync" else os.fspath(target)
        if path == failing:
            raise OSError(code, "injected", path)
        return real(target, *args)

    monkeypatch.setattr(os, syscall, call)
    with pytest.raises(OSError) as caught:
        write_record(record, out)
    assert str(caught.value) == f"[Errno {code}] injected: '{failing}'"
    assert os.listdir(out) == kept


def test_write_record_removal_failure_keeps_the_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed removal of the temp file after the rename failed keeps the rename's
    error and names the removal after it."""
    record = RunRecord.model_validate_json(GOLDEN.read_text())
    real_unlink = Path.unlink

    def fail(src: object, dst: object) -> None:
        raise OSError(errno.EXDEV, "replace failed")

    def unlink(self: Path, missing_ok: bool = False) -> None:
        real_unlink(self, missing_ok)
        raise OSError(errno.EIO, "unlink failed")

    monkeypatch.setattr(os, "replace", fail)
    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(OSError) as caught:
        write_record(record, tmp_path)
    err = caught.value
    want = (errno.EXDEV, "; [Errno 5] unlink failed")
    assert (err.errno, error_notes(err)) == want
    assert os.listdir(tmp_path) == []


def test_write_record_utf8_under_ascii_locale(tmp_path: Path) -> None:
    # Cluster nodes do not control the locale. With LC_ALL=C and UTF-8 mode off,
    # Python's default text encoding is ASCII (PEP 540).
    doc = json.loads(GOLDEN.read_text())
    doc["target"]["path"] = "/mnt/données/prism"
    code = (
        "import sys, pathlib; from prism_bench.record import RunRecord, write_record; "
        "write_record(RunRecord.model_validate_json(sys.argv[1]), pathlib.Path(sys.argv[2]))"
    )
    env = {**os.environ, "LC_ALL": "C"}
    subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", code, json.dumps(doc), str(tmp_path)],
        env=env,
        check=True,
    )
    text = (tmp_path / f"{RUN_ID}.json").read_bytes().decode("utf-8")
    assert RunRecord.model_validate_json(text).target.path == "/mnt/données/prism"


def test_latency_record_matches_summary() -> None:
    """`LatencyRecord` repeats the record fields of `stats.LatencySummary`, because
    sharing one class would make `import prism_bench.cli` load pydantic; each field
    must keep the summary's name and type. `histogram` is `HistogramRecord`, with
    the fields of `stats.LatencyHistogram`, or None in an older record."""
    summary = typing.get_type_hints(LatencySummary)
    record = typing.get_type_hints(LatencyRecord)
    assert record.pop("histogram") == HistogramRecord | None
    assert record == {name: summary[name] for name in record}
    assert list(record) == [n for n in summary if n in record]
    assert list(typing.get_type_hints(HistogramRecord)) == [
        f.name for f in fields(LatencyHistogram)
    ]


def test_source_hash_known_answer(tmp_path: Path) -> None:
    """Bytecode is skipped, and each file is fed as `<name> NUL <size> NUL <bytes>`
    in name order. The digest is `printf 'a.py\\0001\\000xsub/b.txt\\0002\\000yz' |
    sha256sum`."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "__pycache__").mkdir()
    for name, data in [
        ("sub/b.txt", "yz"),
        ("a.py", "x"),
        ("__pycache__/a.cpython-312.pyc", "pyc"),
        ("c.pyc", "pyc"),
    ]:
        (tmp_path / name).write_text(data)
    assert source_hash(tmp_path).hexdigest()[:12] == "a059e0d5cffc"


@pytest.mark.parametrize(
    "junk",
    [
        ".DS_Store",
        "sub/.#a.py",
        "sub/._b.txt",
        "a.py~",
        "#a.py#",
        "sub/.hidden/c.py",
        "dangling",
    ],
)
def test_source_hash_skips_junk(tmp_path: Path, junk: str) -> None:
    """A file no install ships beside the package files, such as a `.DS_Store`, an
    editor's lock (a dangling link `.#name`), a backup, or a dangling link, leaves
    the source hash, which names the controller in every remote step, and the
    bundle a deploy packs unchanged, so the campaign's own PRISM still drives it."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.py").write_text("x")
    (tmp_path / "sub" / "b.txt").write_text("yz")
    path = tmp_path / junk
    path.parent.mkdir(parents=True, exist_ok=True)
    if junk.endswith((".#a.py", "dangling")):
        os.symlink("user@host.1234:1700000000", path)
    else:
        path.write_bytes(b"\x00\x00\x00\x01Bud1")
    assert source_hash(tmp_path).hexdigest()[:12] == "a059e0d5cffc"
    tar, _ = build_bundle(tmp_path, {}, sys.executable)
    with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
        packed = [n for n in archive.getnames() if n.startswith("src/")]
    assert packed == ["src/prism_bench/a.py", "src/prism_bench/sub/b.txt"]


def test_tool_names_source_and_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`tool.source_digest` of this install equals the source hash of the tree that
    a deploy unpacks, and `tool.bundle_digest` is what the wrapper exports."""
    tar, _ = build_bundle(resources.files("prism_bench"), {}, sys.executable)
    with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
        archive.extractall(tmp_path, filter="data")
    deployed = source_hash(tmp_path / "src" / "prism_bench").hexdigest()[:12]
    monkeypatch.setenv("PRISM_BUNDLE_DIGEST", "8b1e5d02c9fa")
    bundled = tool_info()
    monkeypatch.delenv("PRISM_BUNDLE_DIGEST")
    assert re.fullmatch("[0-9a-f]{12}", deployed)
    assert (bundled.source_digest, bundled.bundle_digest) == (deployed, "8b1e5d02c9fa")
    assert tool_info().bundle_digest is None


def test_read_side_file_returns_only_the_listed_bytes(tmp_path: Path) -> None:
    """A side file reads back as the bytes `write_side_file` listed, and as None
    once one byte is changed, added, or cut, and a missing file raises
    `OSError`."""
    side = write_side_file(tmp_path, "r-agent/r0-steady.json", "raw", b'{"a": 1}')
    path = tmp_path / side.path
    got = [read_side_file(tmp_path, side)]
    for data in (b'{"a": 2}', b'{"a": 1}\n', b'{"a": 1'):
        path.write_bytes(data)
        got.append(read_side_file(tmp_path, side))
    assert got == [b'{"a": 1}', None, None, None]
    path.unlink()
    with pytest.raises(FileNotFoundError):
        read_side_file(tmp_path, side)


@pytest.mark.parametrize("path", INVALID_SIDE_FILE_PATHS)
def test_side_file_refuses_a_path_that_rank_0_never_writes(path: str) -> None:
    """A side file's path is one or two names joined by `/`, each 1 to 120 ASCII
    letters, digits, dots, underscores, and hyphens and starting with a letter,
    digit, or underscore, as every path that rank 0 writes is. Any other path
    fails validation."""
    with pytest.raises(ValidationError) as raised:
        SideFile(path=path, kind="raw", sha256="0" * 64)
    assert [(error["loc"], error["msg"]) for error in raised.value.errors()] == [
        (("path",), f"String should match pattern '{SIDE_FILE_PATH_PATTERN}'")
    ]


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("w.ranks.json.gz", id="ranks"),
        pytest.param(
            "agent.session-20260928T120000Z-0123abcd-agent/r0-steady.json", id="raw"
        ),
        pytest.param("a" * 120, id="120-characters"),
        pytest.param("a" * 120 + "/" + "_" * 120, id="two-120-character-names"),
        pytest.param("0/9", id="one-character-names"),
        pytest.param("r9999999999-" + "b" * 103 + ".json", id="long-rank-and-phase"),
    ],
)
def test_side_file_takes_every_path_that_rank_0_writes(path: str) -> None:
    """The ranks file, a raw doc, and names at the bounds of the rule pass
    validation."""
    assert SideFile(path=path, kind="raw", sha256="0" * 64).path == path


def guard_side_file_writes(out: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test on any publication outside `out`."""
    publish_file = record_module.publish_file
    root = out.resolve()

    def publish(final: Path, data: bytes) -> list[str]:
        assert final.resolve().is_relative_to(root), "publication must stay in out"
        return publish_file(final, data)

    monkeypatch.setattr(record_module, "publish_file", publish)


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("bad name.json", id="space"),
        pytest.param("../escape.json", id="parent"),
    ],
)
def test_write_side_file_refuses_a_bad_path_before_it_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """`write_side_file` checks the path before it writes, so a path outside the
    rule raises and writes no file."""
    out = tmp_path / "out"
    guard_side_file_writes(out, monkeypatch)
    with pytest.raises(ValidationError) as raised:
        write_side_file(out, path, "raw", b"{}")
    assert [(error["loc"], error["msg"]) for error in raised.value.errors()] == [
        (("path",), f"String should match pattern '{SIDE_FILE_PATH_PATTERN}'")
    ]
    assert list(tmp_path.iterdir()) == []
