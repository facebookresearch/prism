# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Each table and line of the text report that names a record gives its job id,
its target label when the report names two or more target labels, and its run id
when two records share a job id."""

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from support import hazards
from support.records import T0, make_phase, make_record
from test_cli_report_campaign import PLAN, campaign_dir
from test_mode_answers import revisit_run
from test_report import load, nfs_mount, sweep_passes_window

from prism_bench.cli import main
from prism_bench.errors import ErrorKind
from prism_bench.record import ClientCounters, ErrorInfo, PhaseHazards

SECOND = 10**9


@pytest.fixture
def record_dirs(tmp_path: Path) -> tuple[Path, Path]:
    a, b = tmp_path / "a", tmp_path / "b"
    for minute, directory in enumerate((a, b)):
        directory.mkdir()
        started = T0 + timedelta(minutes=minute)
        lost = (50, 10)[minute]
        append = hazards.nfs_a()[0]
        append = make_record(
            hazards.with_hazards(
                append.phases[0], PhaseHazards(append=hazards.append_outcome(lost))
            ),
            scenario="coord.append",
            job_id="0123456789ab",
            started_at=started,
            path="/mnt/nfs_a",
            fs_type="nfs4",
            semantics=[hazards.check("append_atomic", False, 100, lost)],
        )
        gb = (2, 1)[minute] * SECOND
        write = make_phase([(0, SECOND, gb, 1), (1, SECOND, gb, 1)], name="write")
        write = write.model_copy(
            update={
                "per_rank": [
                    r.model_copy(update={"target": r.node}) for r in write.per_rank
                ],
                "client": [
                    ClientCounters(
                        node=0,
                        target=0,
                        op_class="metadata",
                        rpc_retrans=lost,
                        rpc_depth_mean=2.0,
                        rtt_mean_ns=1_000_000,
                    ),
                ],
                "mount_state": [
                    nfs_mount(0, None).model_copy(
                        update={"target": 0, "unread": {"transports": "count changed"}}
                    ),
                ],
                "wire_per_op": 1.1,
            }
        )
        per_target = make_record(
            write, job_id="abcdefabcdef", started_at=started
        ).model_copy(
            update={
                "targets": [
                    append.target,
                    append.target.model_copy(
                        update={"path": "/mnt/nfs_b", "path_template": "/mnt/nfs_b"}
                    ),
                ],
            }
        )
        sweep = load("sweep-4-nodes").model_copy(update={"job_id": "aaaaaaaaaaaa"})
        neighbor = sweep_passes_window()[1].model_copy(
            update={"job_id": "bbbbbbbbbbbb"}
        )
        stat = revisit_run(minute, [None, None], late=minute).model_copy(
            update={"job_id": "cccccccccccc"}
        )
        failed = make_record(
            make_phase([(0, SECOND, 4096, 1)], name="write"),
            job_id="dddddddddddd",
            started_at=started,
            status="failed",
            error=ErrorInfo(kind=ErrorKind.IO_ERROR, rank=0, message="read failed"),
        )
        fio = load("fio-mixed").model_copy(update={"params": {"job": "full"}})
        for suffix, record in enumerate(
            (append, per_target, sweep, neighbor, stat, fio, failed)
        ):
            record = record.model_copy(
                update={
                    "run_id": (
                        f"{record.scenario}-{started:%Y%m%dT%H%M%SZ}-{suffix:08x}"
                    ),
                    "target": append.target,
                }
            )
            (directory / f"{record.run_id}.json").write_text(record.model_dump_json())
    return a, b


def test_two_runs_name_records_in_every_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], record_dirs: tuple[Path, Path]
) -> None:
    """The tables and lines name each run's records by job id, target label,
    and run id. Direction and counter rows leave the identity cells empty."""
    a, b = record_dirs
    assert (
        main(
            [
                "report",
                "--run",
                f"a={a}",
                "--run",
                f"b={b}",
                "--out",
                str(tmp_path / "out"),
            ]
        )
        == 0
    )
    raw = capsys.readouterr().out.splitlines()
    lines = [" ".join(line.split()) for line in raw]
    append_a = "0123456789ab a nfs4:/mnt/nfs_a coord.append-20261001T120000Z-00000000"
    write_a = (
        "abcdefabcdef a nfs4:/mnt/nfs_a,nfs4:/mnt/nfs_b "
        "data.write-20261001T120000Z-00000001"
    )
    append_b = "0123456789ab b nfs4:/mnt/nfs_a coord.append-20261001T120100Z-00000000"
    write_b = (
        "abcdefabcdef b nfs4:/mnt/nfs_a,nfs4:/mnt/nfs_b "
        "data.write-20261001T120100Z-00000001"
    )
    expected = [
        (
            "job_id target_label run_id scenario phase ranks GB/s GiB/s "
            "ops/s p99 timing status"
        ),
        (f"{write_a} data.write write 2 4.00 GB/s 3.73 GiB/s 2.0 IOPS - good ok"),
        (f"{write_b} data.write write 2 2.00 GB/s 1.86 GiB/s 2.0 IOPS - good ok"),
        "records that did not finish ok",
        "job_id target_label run_id status error rank message",
        (
            "dddddddddddd a nfs4:/mnt/nfs_a data.write-20261001T120000Z-00000006 "
            "failed io_error 0 read failed"
        ),
        (
            "dddddddddddd b nfs4:/mnt/nfs_a data.write-20261001T120100Z-00000006 "
            "failed io_error 0 read failed"
        ),
        "job_id target_label run_id phase target bytes GB/s",
        (f"{write_a} write /mnt/nfs_a 2000000000 2.00 GB/s"),
        (f"{write_b} write /mnt/nfs_a 1000000000 1.00 GB/s"),
        (
            "job_id target_label run_id phase node bytes GB/s class target "
            "rpc_retrans queue_mean rtt_mean"
        ),
        f"{write_a} write 0 2000000000 2.00 GB/s",
        f"{write_b} write 0 1000000000 1.00 GB/s",
        (
            "job_id target_label run_id phase node target wire/op md depth data depth "
            "slots/send backlog/send retrans state ops revalidations silly renames "
            "inodes free avail memory.max"
        ),
        (f"{write_a} write 0 /mnt/nfs_a 1.1 2.00 ? ? ? ? 12 500 1 -1,000 -16 MiB -"),
        (f"{write_b} write 0 /mnt/nfs_a 1.1 2.00 ? ? ? ? 12 500 1 -1,000 -16 MiB -"),
        (f"unread: {write_a} write node 0 transports: count changed"),
        (f"unread: {write_b} write node 0 transports: count changed"),
        "job_id target_label run_id phase node GB/s health",
        (
            "aaaaaaaaaaaa a nfs4:/mnt/nfs_a "
            "data.write-20261001T120000Z-00000002 write-16777216 0 0.34 GB/s ok"
        ),
        (
            "aaaaaaaaaaaa b nfs4:/mnt/nfs_a "
            "data.write-20261001T120100Z-00000002 write-16777216 0 0.34 GB/s ok"
        ),
        (
            "neighbor bbbbbbbbbbbb a nfs4:/mnt/nfs_a "
            "data.write-20261001T120000Z-00000003 write-10000000: "
            "covered=no slowdown_p99=- throughput_retained=0.80 baseline_drift=0.04 "
            "qos_cap_ratio=0.95 neighbor_bps=2.50 GB/s"
        ),
        (
            "neighbor bbbbbbbbbbbb b nfs4:/mnt/nfs_a "
            "data.write-20261001T120100Z-00000003 write-10000000: "
            "covered=no slowdown_p99=- throughput_retained=0.80 baseline_drift=0.04 "
            "qos_cap_ratio=0.95 neighbor_bps=2.50 GB/s"
        ),
        (
            "job_id target_label run_id scenario fs_type property promised checked "
            "violations storage errors result misses by call"
        ),
        (f"{append_a} coord.append nfs4 append_atomic no 100 50 none violated -"),
        (f"{append_b} coord.append nfs4 append_atomic no 100 10 none violated -"),
        (
            f"{append_a} coord.append "
            "append_atomic: 50 of 100 violated, not promised on nfs4, so they do not "
            "fail the run"
        ),
        (
            f"{append_b} coord.append "
            "append_atomic: 10 of 100 violated, not promised on nfs4, so they do not "
            "fail the run"
        ),
        "job_id target_label run_id scenario phase hazard outcome witness",
        (
            f"{append_a} coord.append append "
            "append lost 50 of 100 appends (node 0 lost 50 of 50, node 1 lost 0 of 50) "
            + hazards.LOST_WITNESS
        ),
        (
            f"{append_b} coord.append append "
            "append lost 10 of 100 appends (node 0 lost 10 of 50, node 1 lost 0 of 50) "
            + hazards.LOST_WITNESS
        ),
        (
            "job_id target_label run_id phase rounds due done late response p50 "
            "response p99 bridge"
        ),
        (
            "cccccccccccc a nfs4:/mnt/nfs_a "
            "metadata.stat-20261001T120000Z-00000004 stat-1 4 8,000 8,000 0 "
            "3.10 µs 9.00 µs 41.0 ms"
        ),
        (
            "cccccccccccc b nfs4:/mnt/nfs_a "
            "metadata.stat-20261001T120100Z-00000004 stat-1 4 8,000 8,000 1 "
            "3.10 µs 9.00 µs 41.0 ms"
        ),
    ]
    assert [line for line in expected if line not in lines] == []
    phase = raw[lines.index(expected[0])]
    read = "read 6.55 GB/s 6.10 GiB/s 100000.0 IOPS 1.54 ms"
    write = "write 1.64 GB/s 1.53 GiB/s 25000.0 IOPS 4.10 ms"
    for line in (read, write):
        assert [
            row[: phase.index("phase")] for row, text in zip(raw, lines) if text == line
        ] == [
            " " * phase.index("phase"),
            " " * phase.index("phase"),
        ]
    node = raw[
        lines.index(
            "job_id target_label run_id phase node bytes GB/s class target "
            "rpc_retrans queue_mean rtt_mean"
        )
    ]
    for counter in (
        "metadata /mnt/nfs_a 50 - 1.00 ms",
        "metadata /mnt/nfs_a 10 - 1.00 ms",
    ):
        row = raw[lines.index(counter)]
        assert row.index("metadata") == node.index("class")
        assert not row[: node.index("class")].strip()


def test_single_run_keeps_record_columns(
    capsys: pytest.CaptureFixture[str], record_dirs: tuple[Path, Path]
) -> None:
    """With one target label and distinct job ids, the tables and lines keep
    the job id as their only identity."""
    a, _ = record_dirs
    target_list = a / "data.write-20261001T120000Z-00000001.json"
    others = sorted(p for p in a.glob("*.json") if p != target_list)
    assert main(["report", str(target_list)]) == 0
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert [line for line in lines if line.startswith("job_id ")] == [
        "job_id scenario phase ranks GB/s GiB/s ops/s p99 timing status",
        "job_id phase target bytes GB/s",
        "job_id phase node bytes GB/s class target rpc_retrans queue_mean rtt_mean",
        (
            "job_id phase node target wire/op md depth data depth slots/send "
            "backlog/send retrans state ops revalidations silly renames inodes free "
            "avail memory.max"
        ),
    ]
    assert "unread: abcdefabcdef write node 0 transports: count changed" in lines

    assert main(["report", *map(str, others)]) == 0
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert [line for line in lines if line.startswith("job_id ")] == [
        "job_id scenario phase ranks GB/s GiB/s ops/s p99 timing status",
        "job_id run_id status error rank message",
        "job_id phase node bytes GB/s class target rpc_retrans queue_mean rtt_mean",
        "job_id phase node GB/s health",
        (
            "job_id scenario fs_type property promised checked violations "
            "storage errors result misses by call"
        ),
        "job_id scenario phase hazard outcome witness",
        "job_id phase rounds due done late response p50 response p99 bridge",
    ]
    assert (
        "dddddddddddd data.write-20261001T120000Z-00000006 failed io_error 0 read failed"
        in lines
    )
    assert (
        "neighbor bbbbbbbbbbbb write-10000000: covered=no slowdown_p99=- "
        "throughput_retained=0.80 baseline_drift=0.04 qos_cap_ratio=0.95 "
        "neighbor_bps=2.50 GB/s"
    ) in lines
    assert (
        "0123456789ab coord.append append_atomic: 50 of 100 violated, not promised on "
        "nfs4, so they do not fail the run"
    ) in lines


def test_two_campaign_record_dirs_under_one_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two campaign directories under one run name show run ids without target
    labels in the phase, per-node, and hazards tables. The later campaign's record
    supersedes the earlier one."""
    plan = {
        **PLAN,
        "targets": {"fs": "/mnt/nfs_a"},
        "jobs": [
            {"name": "append", "scenario": "coord.append", "target": "fs", "ranks": 2}
        ],
        "criteria": [],
    }
    paths = []
    for minute, name, lost in ((0, "c1", 50), (1, "c2", 10)):
        phase = make_phase(
            [(0, 10**8 * (minute + 1), 0, 50), (1, 10**8 * (minute + 1), 0, 50)],
            name="append",
        )
        append = make_record(
            hazards.with_hazards(
                phase, PhaseHazards(append=hazards.append_outcome(lost))
            ),
            scenario="coord.append",
            started_at=T0 + timedelta(minutes=minute),
            path="/mnt/nfs_a",
            fs_type="nfs4",
        )
        fields = {
            key: value for key, value in append if key not in ("job_id", "params")
        }
        paths.append(
            campaign_dir(
                tmp_path,
                name,
                lost=False,
                mount="/mnt/nfs_a",
                repeat=1,
                plan=plan,
                selected={0: fields},
            )
            / "records"
        )
    assert main(["report", str(paths[0])]) == 0
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert [line for line in lines if line.startswith("job_id ")] == [
        "job_id scenario phase ranks GB/s GiB/s ops/s p99 timing status",
        "job_id phase node bytes GB/s class target rpc_retrans queue_mean rtt_mean",
        "job_id scenario phase hazard outcome witness",
    ]
    assert (
        "f4086948bc6e coord.append append 2 - - 1000.0 ops/s 2.00 ms good ok" in lines
    )

    assert (
        main(
            [
                "report",
                "--run",
                f"x={paths[0]}",
                "--run",
                f"x={paths[1]}",
                "--out",
                str(tmp_path / "out"),
            ]
        )
        == 0
    )
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    end = lines.index("disclosure")
    start = lines.index(
        "job_id run_id scenario phase ranks GB/s GiB/s ops/s p99 timing status"
    )
    assert lines[start:end] == [
        "job_id run_id scenario phase ranks GB/s GiB/s ops/s p99 timing status",
        (
            "f4086948bc6e coord.append-20261001T120000Z-00000000 coord.append append "
            "2 - - 1000.0 ops/s 2.00 ms good ok, superseded"
        ),
        (
            "f4086948bc6e coord.append-20261001T120100Z-00000000 coord.append append "
            "2 - - 500.0 ops/s 4.00 ms good ok"
        ),
        "",
        "per node: share under contention, not node health",
        (
            "job_id run_id phase node bytes GB/s class target rpc_retrans "
            "queue_mean rtt_mean"
        ),
        "f4086948bc6e coord.append-20261001T120100Z-00000000 append 0 0 0.00 GB/s",
        "f4086948bc6e coord.append-20261001T120100Z-00000000 append 1 0 0.00 GB/s",
        "",
        "hazards",
        "job_id run_id scenario phase hazard outcome witness",
        (
            "f4086948bc6e coord.append-20261001T120000Z-00000000 coord.append append "
            "append lost 50 of 100 appends (node 0 lost 50 of 50, node 1 lost 0 of 50) "
            + hazards.LOST_WITNESS
        ),
        (
            "f4086948bc6e coord.append-20261001T120100Z-00000000 coord.append append "
            "append lost 10 of 100 appends (node 0 lost 10 of 50, node 1 lost 0 of 50) "
            + hazards.LOST_WITNESS
        ),
        "",
    ]


def test_campaign_retry_names_both_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first campaign's failed attempt and retry have separate run ids in
    the semantics table. The error table shows one run id column."""
    earlier: dict[str, Any] = {
        "error": ErrorInfo(kind=ErrorKind.IO_ERROR, rank=0, message="read failed"),
        "semantics": [hazards.check("append_atomic", False, 5, 1)],
    }
    a = campaign_dir(
        tmp_path,
        "c1",
        earlier=earlier,
        selected={0: {"semantics": [hazards.check("append_atomic", False, 10, 0)]}},
    )
    b = campaign_dir(
        tmp_path,
        "c2",
        "2" * 16,
        lost=False,
        selected={0: {"semantics": [hazards.check("append_atomic", False, 12, 0)]}},
    )
    assert main(["report", "--campaign", str(b), "--campaign", str(a)]) == 0
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert "records that did not finish ok" not in lines
    start = lines.index(
        "job_id scenario fs_type property promised checked violations storage errors "
        "result misses by call"
    )
    assert lines[start + 1 : start + 3] == [
        (
            "e4f0adf9fca0 selftest.sleep ext4 append_atomic no 12 0 none "
            "held on one host -"
        ),
        "",
    ]

    assert main(["report", "--campaign", str(a), "--campaign", str(b)]) == 0
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    start = lines.index("records that did not finish ok")
    assert lines[start + 1 : start + 3] == [
        "job_id run_id status error rank message",
        (
            "e4f0adf9fca0 selftest.sleep-20261001T120000Z-0000000f failed, superseded "
            "io_error 0 read failed"
        ),
    ]
    start = lines.index(
        "job_id run_id scenario fs_type property promised checked violations storage "
        "errors result misses by call"
    )
    assert lines[start + 1 : start + 4] == [
        (
            "e4f0adf9fca0 selftest.sleep-20261001T120000Z-0000000f selftest.sleep ext4 "
            "append_atomic no 5 1 none violated -"
        ),
        (
            "e4f0adf9fca0 selftest.sleep-20261001T120100Z-00000000 selftest.sleep ext4 "
            "append_atomic no 10 0 none held on one host -"
        ),
        (
            "e4f0adf9fca0 selftest.sleep-20261001T120000Z-0000000f selftest.sleep "
            "append_atomic: 1 of 5 violated, not promised on ext4, so they do not fail "
            "the run"
        ),
    ]
    assert lines[start + 4] == ""
