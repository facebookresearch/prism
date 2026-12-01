# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`parse_fio_json` against real fio 3.27 json+ captures, `parse_bw_log`, the fio
histogram merge through `Recorder.external` and `reduce_phase`, the `fio.job` record,
raw output, refusals through `prism run` with a stand-in fio and through `prism plan
validate`, a stop signal that kills the stand-in and what it started, the start lag
across thread ranks, the size of the default job, and the run length of the packaged
`fast` and `full`."""

import codecs
import errno
import json
import locale
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from datetime import timedelta
from fractions import Fraction
from itertools import repeat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from support.fio_processes import kill_live_fio_processes, live_fio_processes
from support.mounts import other_mount
from support.planted import run_ranks
from support.ranks import HANG_S, free_port
from support.records import utc_time
from support.signals import default_stops
from test_record import guard_side_file_writes

import prism_bench.runner
import prism_bench.scenarios.fio
import prism_bench.storage.posix
from prism_bench.cli import main
from prism_bench.clock import FakeClock
from prism_bench.dist.calibrate import Calibration
from prism_bench.dist.comm import LocalComm
from prism_bench.dist.context import RankContext
from prism_bench.errors import ErrorKind, IoError, ScenarioError, UsageError
from prism_bench.measure import RankPhase, Recorder, SpanKind
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import RunRecord
from prism_bench.runner import phase_skew, run_job
from prism_bench.scenarios.base import RunContext
from prism_bench.scenarios.child import _kill_environ
from prism_bench.scenarios.fio import (
    FioDump,
    FioJob,
    FioLog,
    FioParams,
    FioSection,
    FioWindow,
    Unplaced,
    _section_files,
    creates_on_open,
    fio_bytes,
    fio_count,
    fio_flag,
    io_window,
    log_start_bound,
    parse_bw_log,
    parse_fio_json,
    rank_population,
    read_job,
    start_spans,
)
from prism_bench.stats import nearest_rank, reduce_phase
from prism_bench.storage.posix import (
    MOUNTINFO,
    TMPFS_MAGIC,
    DirectIOUnsupported,
    mount_entry,
)

GOLDEN = Path(__file__).parents[1] / "golden" / "fio"
FAKE_FIO = Path(__file__).parents[1] / "support" / "fake_fio.py"
# The wall times the fake reports as each rank's t0 and fio exit.
T0_MS = 1_800_000_000_000
EXIT_MS = T0_MS + 5_000


@pytest.fixture
def fio_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    jobs = shutil.copytree(prism_bench.scenarios.fio._JOBS_DIR, tmp_path / "fio_jobs")
    monkeypatch.setattr(prism_bench.scenarios.fio, "_JOBS_DIR", jobs)
    return jobs


FIO_READ_FAULTS = [
    pytest.param("missing", "No such file or directory", id="missing"),
    pytest.param(errno.EACCES, "Permission denied", id="eacces"),
    pytest.param(errno.EIO, "Input/output error", id="eio"),
    pytest.param(
        "utf8",
        "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte",
        id="utf8",
    ),
]


def fault_job(job: Path, fault: str | int, monkeypatch: pytest.MonkeyPatch) -> None:
    if fault == "missing":
        job.unlink()
    elif fault == "utf8":
        job.write_bytes(b"\xff\n")
    elif isinstance(fault, int):
        opening = Path.open

        def open_job(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if path == job and "r" in mode:
                raise OSError(fault, os.strerror(fault), str(path))
            return opening(path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_job)


@pytest.mark.parametrize(("fault", "reason"), FIO_READ_FAULTS)
def test_describe_packaged_fio_job_read_fault(
    fio_jobs: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fault: str | int,
    reason: str,
) -> None:
    job = fio_jobs / "fast.fio"
    fault_job(job, fault, monkeypatch)
    assert main(["describe", "fio.job", "--json"]) == 4
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "io_error",
            "message": f"cannot read {job}: {reason}",
            "rank": None,
            "details": [],
        }
    }


@pytest.mark.usefixtures("fio_jobs")
def test_describe_healthy_packaged_fio_job(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["describe", "fio.job", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["defaults"]["job"] == "fast"
    assert [phase["name"] for phase in doc["phases"]] == [
        "read-throughput",
        "write-throughput",
    ]


@pytest.mark.parametrize(("fault", "reason"), FIO_READ_FAULTS)
def test_read_packaged_fio_job_by_path_fault(
    fio_jobs: Path, monkeypatch: pytest.MonkeyPatch, fault: str | int, reason: str
) -> None:
    job = fio_jobs / "selfcheck-write.fio"
    fault_job(job, fault, monkeypatch)
    with pytest.raises(IoError) as raised:
        read_job(str(job))
    assert raised.value.kind == "io_error"
    assert str(raised.value) == f"cannot read {job}: {reason}"


@pytest.mark.parametrize("fault", ["missing", "utf8"])
def test_read_user_fio_job_fault_is_validation(
    fio_jobs: Path, tmp_path: Path, fault: str
) -> None:
    job = tmp_path / "own.fio"
    assert not job.is_relative_to(fio_jobs)
    if fault == "utf8":
        job.write_bytes(b"\xff\n")
    with pytest.raises(UsageError) as raised:
        read_job(str(job))
    assert raised.value.kind == "validation"
    assert str(raised.value) == (
        f"job {str(job)!r} is neither a packaged job (full, fast, tiny) nor a readable file"
    )


def golden(name: str) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads((GOLDEN / f"{name}.json").read_text())
    return doc


def summary_fields_zeroed() -> dict[str, Any]:
    doc = golden("write_2jobs")
    for job in doc["jobs"]:
        for d in ("read", "write", "trim"):
            job[d]["bw"] = job[d]["iops"] = job[d]["lat_ns"]["mean"] = 0
    return doc


def second_clone_slower() -> dict[str, Any]:
    doc = golden("write_2jobs")
    doc["jobs"][1]["job_runtime"] = 50
    return doc


def read_only() -> dict[str, Any]:
    doc = golden("randrw_4k")
    write = doc["jobs"][0]["write"]
    write["io_bytes"] = write["total_ios"] = write["clat_ns"]["N"] = 0
    write["clat_ns"]["bins"] = {}
    return doc


@pytest.mark.parametrize(
    ("doc", "section", "nbytes", "ops", "duration_ns", "directions"),
    [
        # The runtimes are the slower clone's job_runtime, pinned at capture.
        pytest.param(
            golden("write_2jobs"),
            "w",
            134_217_728,
            128,
            49_000_000,
            {"write": (134_217_728, 128)},
            id="write_2jobs",
        ),
        pytest.param(
            golden("randrw_4k"),
            "rw",
            16_777_216,
            4096,
            92_000_000,
            {"read": (8_159_232, 1992), "write": (8_617_984, 2104)},
            id="randrw_4k",
        ),
        pytest.param(
            summary_fields_zeroed(),
            "w",
            134_217_728,
            128,
            49_000_000,
            {"write": (134_217_728, 128)},
            id="summary-fields-zeroed",
        ),
        pytest.param(
            second_clone_slower(),
            "w",
            134_217_728,
            128,
            50_000_000,
            {"write": (134_217_728, 128)},
            id="second-clone-slower",
        ),
    ],
)
def test_parse_golden_totals(
    doc: dict[str, Any],
    section: str,
    nbytes: int,
    ops: int,
    duration_ns: int,
    directions: dict[str, tuple[int, int]],
) -> None:
    got = parse_fio_json(doc, section)
    assert (got.nbytes, got.ops) == (nbytes, ops)
    assert max(got.runtimes_ms) * 10**6 == duration_ns
    shares = {d: (s.bytes, s.ops) for d, s in got.directions.items()}
    assert shares == directions
    assert sum(b for b, _ in shares.values()) == got.nbytes
    assert sum(o for _, o in shares.values()) == got.ops


def test_bins_percentile_matches_fio() -> None:
    doc = golden("write_2jobs_grouped")
    hist = parse_fio_json(doc, "w").hist
    fio = doc["jobs"][0]["write"]["clat_ns"]["percentile"]
    for p, key in [
        (Fraction(1, 2), "50"),
        (Fraction(9, 10), "90"),
        (Fraction(99, 100), "99"),
    ]:
        mine = hist.percentile(p)
        assert mine is not None
        assert abs(mine - fio[f"{key}.000000"]) <= fio[f"{key}.000000"] / 64


def fio_rank(rank: int, doc: dict[str, Any], section: str) -> RankPhase:
    totals = parse_fio_json(doc, section)
    rec = Recorder(
        FakeClock(), rank=rank, name=section, kind=SpanKind.MEASURED, t0_ns=rank
    )
    rec.external(
        max(totals.runtimes_ms) * 10**6,
        totals.nbytes,
        totals.ops,
        totals.hist,
        directions=totals.directions,
        start_lag_ns=(0, 0),
        active_min_ns=max(totals.runtimes_ms) * 10**6,
        exit_lag_ns=None,
        bytes_per_s=(),
    )
    return rec.finish(10**12)


def test_reduce_phase_merges_fio_bins() -> None:
    doc = golden("write_2jobs")
    halves = [{**doc, "jobs": [job]} for job in doc["jobs"]]
    result = reduce_phase([fio_rank(r, half, "w") for r, half in enumerate(halves)], 0)
    samples = sorted(
        int(v)
        for job in doc["jobs"]
        for v, c in job["write"]["clat_ns"]["bins"].items()
        for _ in range(c)
    )
    assert (result.bytes, result.wall_ns) == (134_217_728, 49_000_000)
    assert result.latency.n == 128
    # The clones' lowest clat_ns.min, highest clat_ns.max, and sum of mean * N / 128.
    assert (result.latency.min_ns, result.latency.max_ns, result.latency.mean_ns) == (
        417541,
        1204378,
        690556.25,
    )
    assert result.latency.p99_ns == nearest_rank(samples, Fraction(99, 100))
    assert result.latency.method == "fio_histogram"
    assert result.latency.relative_error == 0.015625


@pytest.mark.parametrize(
    ("doc", "ops_per_s", "latency_n"),
    [
        # 2 ranks of 1992 reads and 2104 writes over the 92 ms job_runtime.
        pytest.param(
            golden("randrw_4k"),
            {"read": 43304.34782608696, "write": 45739.13043478261},
            {"read": 3984, "write": 4208},
            id="mixed",
        ),
        pytest.param(
            read_only(), {"read": 43304.34782608696}, {"read": 3984}, id="read_only"
        ),
    ],
)
def test_reduce_phase_directions(
    doc: dict[str, Any], ops_per_s: dict[str, float], latency_n: dict[str, int]
) -> None:
    result = reduce_phase([fio_rank(0, doc, "rw"), fio_rank(1, doc, "rw")], 0)
    assert result.directions is not None
    assert {d: r.ops_per_s for d, r in result.directions.items()} == ops_per_s
    assert {d: r.latency.n for d, r in result.directions.items()} == latency_n


# The background process execs setsid, which execs sleep in the same pid because
# that process leads no process group (setsid(1)).
# In each exec, from the switch to the new mm until create_elf_tables in
# fs/binfmt_elf.c sets env_end, environ_read in fs/proc/base.c returns no bytes.
# A `_kill_environ` scan in that window misses the process.
# fio forks each job process without an exec (fio(1), thread), so the fio
# stand-ins wait until the second exec has set env_end.
WAIT_FOR_FIO_SLEEP = r"""sleep_proc=/proc/$!
polls=0
while [ "$polls" -lt 500 ]; do
    if IFS= read -r comm 2>/dev/null < "$sleep_proc/comm" && [ "$comm" = sleep ] &&
        tr '\000' '\n' 2>/dev/null < "$sleep_proc/environ" | grep -qxF "FAKE_FIO_MARK=$FAKE_FIO_MARK"
    then
        break
    fi
    polls=$((polls + 1))
    sleep 0.01
done
[ "$polls" -lt 500 ] || { echo "fio stand-in: pid $! never became sleep with FAKE_FIO_MARK=$FAKE_FIO_MARK" >&2; exit 1; }
"""


@pytest.fixture
def fake_fio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put first on PATH a `fio` that copies `$FAKE_FIO_DOC` to its `--output` and
    exits 0, or `$FAKE_FIO_RC` when set, or exits 1 when `--output` is given
    without `$FAKE_FIO_DOC`, each nonzero exit after it writes `fio: job failed`
    to stderr. With `--create_only=1` it lays out the empty file `w.0.0`.

    With `--output`, it creates an empty file named by its pid in
    `$FAKE_FIO_PGID` when set. It starts a background `sleep` of
    `$FAKE_FIO_LINGER` seconds in its own session with both streams open, then
    execs `sleep` for `$FAKE_FIO_HANG` seconds, each when set, and with `$FAKE_FIO_DOC`
    set too it first copies that file to its `--output`. After starting the
    background `sleep`, it polls up to 500 times, pausing 10 ms between polls,
    until that sleep's comm is `sleep` and its environ holds
    `FAKE_FIO_MARK=$FAKE_FIO_MARK`, and exits 1 with a message on stderr when the
    polls run out. After copying its output, it writes `$FAKE_FIO_STDERR` to
    stderr when set."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fio = bin_dir / "fio"
    fio.write_text(
        "#!/bin/sh\n"
        "for a; do case $a in --output=*) out=${a#--output=};;\n"
        "  --directory=*) dir=${a#--directory=};; --create_only=1) make=1;; esac\n"
        "done\n"
        '[ -z "${make:-}" ] || touch "$dir/w.0.0"\n'
        '[ -n "${out:-}" ] || exit 0\n'
        '[ -z "${FAKE_FIO_PGID:-}" ] || : > "$FAKE_FIO_PGID/$$"\n'
        'if [ -n "${FAKE_FIO_LINGER:-}" ]; then\n'
        '  setsid sleep "$FAKE_FIO_LINGER" &\n'
        f"{WAIT_FOR_FIO_SLEEP}"
        "fi\n"
        '[ -z "${FAKE_FIO_HANG:-}" ] || [ -z "${FAKE_FIO_DOC:-}" ] || '
        'cp "$FAKE_FIO_DOC" "$out"\n'
        '[ -z "${FAKE_FIO_HANG:-}" ] || exec sleep "$FAKE_FIO_HANG"\n'
        '[ -n "${FAKE_FIO_DOC:-}" ] || { echo "fio: job failed" >&2; exit 1; }\n'
        'cp "$FAKE_FIO_DOC" "$out"\n'
        '[ -z "${FAKE_FIO_STDERR:-}" ] || printf "%s\\n" "$FAKE_FIO_STDERR" >&2\n'
        '[ "${FAKE_FIO_RC:-0}" = 0 ] || { echo "fio: job failed" >&2; exit "$FAKE_FIO_RC"; }\n'
    )
    fio.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    (tmp_path / "target").mkdir()
    return tmp_path


def run_fio(root: Path, job: str) -> list[str]:
    target, out = root / "target", root / "out"
    return [
        "run",
        "fio.job",
        "--target",
        str(target),
        "--set",
        f"job={job}",
        "--out",
        str(out),
        "--json",
    ]


@pytest.mark.parametrize("keep", [False, True])
def test_fio_job_record_and_raw_output(
    fake_fio: Path,
    keep: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("FAKE_FIO_DOC", str(GOLDEN / "write_2jobs.json"))
    job = fake_fio / "w.fio"
    job.write_text("[global]\nbs=1M\n\n[w]\nrw=write\n")
    assert main([*run_fio(fake_fio, str(job)), "--set", f"keep={keep}"]) == 0
    record = json.loads(capsys.readouterr().out)
    [phase] = record["phases"]
    assert (phase["name"], phase["bytes"], phase["ops"]) == ("w", 134_217_728, 128)
    assert phase["wall_ns"] == 49_000_000
    assert (phase["latency"]["n"], phase["latency"]["method"]) == (128, "fio_histogram")
    assert phase["directions"]["write"]["bytes"] == 134_217_728
    assert list(phase["directions"]) == ["write"]
    assert record["io_mode"] == "buffered"
    raw = fake_fio / "out" / f"{record['run_id']}-fio" / "r0-w.json"
    unplaced = [{"clone": n, "reason": "no_log", "bw_log": None} for n in (0, 1)]
    assert json.loads(raw.read_text()) == {
        **golden("write_2jobs"),
        "prism_text": [],
        "prism_docs": [],
        "prism_unplaced": unplaced,
        "prism_status_report": None,
    }
    target = fake_fio / "target"
    kept = sorted(str(p.relative_to(target)) for p in target.rglob("*"))
    fio_dir = f"prism-fio-{record['run_id']}"
    assert kept == ([fio_dir, f"{fio_dir}/r0", f"{fio_dir}/r0/w.0.0"] if keep else [])


@pytest.mark.parametrize("case", ["released", "vanished", "held"])
def test_rank_dir_removal_retries_while_an_entry_is_held(
    fake_fio: Path,
    case: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rank directory removal succeeds when the held entry clears in time, also when
    the entry is gone before the unlink that follows its listing. A held entry past
    the deadline fails teardown and stays in the rank directory."""
    monkeypatch.setenv("FAKE_FIO_DOC", str(GOLDEN / "write_2jobs.json"))
    job = fake_fio / "w.fio"
    job.write_text("[global]\nbs=1M\n\n[w]\nrw=write\n")
    target = fake_fio / "target"
    if case == "held":
        monkeypatch.setattr(prism_bench.runner, "REMOVE_WAIT_S", 0.2)
    real_rmdir, real_unlink = os.rmdir, os.unlink
    rank_dir: Path | None = None
    planted_at: float | None = None

    def resolved_path(path: Any, dir_fd: int | None) -> Path:
        entry = Path(os.fsdecode(path))
        if dir_fd is not None:
            return Path(os.readlink(f"/proc/self/fd/{dir_fd}")) / entry
        return entry

    def rmdir(path: Any, *, dir_fd: int | None = None) -> None:
        nonlocal rank_dir, planted_at
        directory = resolved_path(path, dir_fd)
        if (
            rank_dir is None
            and directory.name == "r0"
            and directory.parent.parent == target
            and directory.parent.name.startswith("prism-fio-")
        ):
            rank_dir = directory
            with (directory / ".nfs000001").open("wb"):
                pass
            planted_at = time.monotonic()
        real_rmdir(path, dir_fd=dir_fd)

    def unlink(path: Any, *, dir_fd: int | None = None) -> None:
        if (
            rank_dir is not None
            and planted_at is not None
            and resolved_path(path, dir_fd) == rank_dir / ".nfs000001"
        ):
            elapsed = time.monotonic() - planted_at
            if elapsed > 5:
                raise AssertionError("still retrying")
            if case == "held" or elapsed < 0.1:
                raise OSError(errno.EBUSY, os.strerror(errno.EBUSY), os.fspath(path))
            if case == "vanished":
                # The client's own REMOVE after the last close lands between the
                # listing and this unlink (fs/nfs/unlink.c, nfs_complete_unlink).
                real_unlink(path, dir_fd=dir_fd)
                raise OSError(errno.ENOENT, os.strerror(errno.ENOENT), os.fspath(path))
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "rmdir", rmdir)
    monkeypatch.setattr(os, "unlink", unlink)
    code = main(run_fio(fake_fio, str(job)))
    record = json.loads(capsys.readouterr().out)
    left = sorted(str(p.relative_to(target)) for p in target.rglob("*"))
    result = code, record["status"], record["teardown"], left
    if case != "held":
        assert result == (0, "ok", "done", [])
        assert record["error"] is None
    else:
        fio_dir = f"prism-fio-{record['run_id']}"
        r0 = target / fio_dir / "r0"
        assert result == (
            4,
            "failed",
            "failed",
            [fio_dir, f"{fio_dir}/r0", f"{fio_dir}/r0/.nfs000001"],
        )
        note = f"retried for 0.2 s, and {r0}/.nfs000001 was still present"
        assert record["error"] in [
            {
                "kind": "scenario_error",
                "message": f"[Errno 16] Device or resource busy: {filename}; {note}",
                "rank": 0,
                "capability": None,
            }
            # Since CPython 3.12.4 (gh-89727), shutil.rmtree sets the directory as the
            # filename of an unlink error that it raises again, where it kept the
            # entry's name before.
            for filename in ("'.nfs000001'", repr(r0))
        ]


def test_fio_exit_lag_leaves_out_the_scan_for_job_processes(
    fake_fio: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """PRISM reads fio's exit, the doc's `timestamp_ms` plus the record's
    `exit_lag_ns`, before it begins its scan for job processes that outlived fio."""
    monkeypatch.setenv("FAKE_FIO_DOC", str(GOLDEN / "write_2jobs.json"))
    job = fake_fio / "w.fio"
    job.write_text("[global]\nbs=1M\n\n[w]\nrw=write\n")
    scans: list[int] = []

    def scan(entry: bytes, reap_s: float) -> bool:
        scans.append(time.time_ns())
        return _kill_environ(entry, reap_s)

    monkeypatch.setattr(prism_bench.scenarios.fio, "_kill_environ", scan)
    assert main(run_fio(fake_fio, str(job))) == 0
    record = json.loads(capsys.readouterr().out)
    [phase] = record["phases"]
    [rank] = phase["per_rank"]
    assert len(scans) == 3
    assert (
        golden("write_2jobs")["timestamp_ms"] * 10**6 + rank["exit_lag_ns"] <= scans[-1]
    )


@pytest.mark.parametrize(
    "in_flight",
    [
        pytest.param(0, id="counts-agree"),
        pytest.param(32, id="ios-in-flight-at-the-ramp"),
    ],
)
def test_fio_counts_an_op_per_io_that_completed(
    fake_fio: Path,
    in_flight: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    doc = golden("randrw_4k")
    doc["jobs"][0]["jobname"] = "w"
    for direction in ("read", "write"):
        doc["jobs"][0][direction]["total_ios"] -= in_flight
    doc_path = fake_fio / "doc.json"
    doc_path.write_text(json.dumps(doc))
    monkeypatch.setenv("FAKE_FIO_DOC", str(doc_path))
    job = fake_fio / "w.fio"
    job.write_text("[global]\nbs=4k\n\n[w]\nrw=randrw\n")
    assert main(run_fio(fake_fio, str(job))) == 0
    record = json.loads(capsys.readouterr().out)
    [phase] = record["phases"]
    assert (
        phase["ops"],
        phase["ops_per_s"],
        phase["bytes"] / phase["ops"],
        phase["latency"]["n"],
    ) == (4096, 44521.739130434784, 4096.0, 4096)
    assert {d: (s["ops"], s["ops_per_s"]) for d, s in phase["directions"].items()} == {
        "read": (1992, 21652.17391304348),
        "write": (2104, 22869.565217391304),
    }


@pytest.mark.parametrize(
    ("sections", "io_mode"),
    [
        pytest.param("[global]\ndirect=1\n[w]\n[v]\n", "direct", id="global-direct"),
        pytest.param("[w]\nbuffered=0\n", "direct", id="buffered-0"),
        pytest.param("[w]\ndirect=0\n", "buffered", id="direct-0"),
        pytest.param("[w]\n", "buffered", id="default"),
        pytest.param("[w]\ndirect=1\n[v]\n", None, id="mixed"),
        pytest.param("[w]\ndirect=1\nbuffered=1\n", None, id="disagree"),
        pytest.param("[w]\ndirect=0x1\n", "direct", id="direct-hex"),
        pytest.param("[w]\nbuffered=0x0\n", "direct", id="buffered-hex"),
        pytest.param("[w]\ndirect=0x0\n", "buffered", id="direct-hex-0"),
        # fio keeps the number that leads the value of a flag without a callback.
        pytest.param("[w]\ndirect=0_1\n", "buffered", id="underscore"),
        pytest.param("[w]\nbuffered=0_1\n", "direct", id="buffered-underscore"),
        pytest.param("[w]\ndirect=1abc\n", "direct", id="trailing"),
    ],
)
def test_fio_records_its_io_mode(
    fake_fio: Path,
    sections: str,
    io_mode: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The record's `io_mode` is `direct` when every section sets fio's O_DIRECT,
    by `direct=1` or `buffered=0`, `buffered` when none does, and null when the
    sections differ or `direct` and `buffered` disagree."""
    monkeypatch.setattr(prism_bench.scenarios.fio, "probe_direct", lambda _: None)
    job = fake_fio / "j.fio"
    job.write_text("[global]\nfilename_format=w.$jobnum.$filenum\n" + sections)
    ctx = RunContext(
        RankContext.resolve({}),
        LocalComm(),
        FakeClock(),
        lambda ns: None,
        fake_fio / "target",
        "r",
    )
    FioJob().setup(ctx, FioParams(job=str(job)))
    assert ctx.data_fields.get("io_mode") == io_mode


@pytest.mark.parametrize(
    ("sections", "refused"),
    [
        pytest.param("[w]\ndirect=1\n", True, id="direct-1"),
        pytest.param("[w]\nbuffered=0\n", True, id="buffered-0"),
        pytest.param("[w]\ndirect=1\n[v]\n", True, id="mixed"),
        pytest.param("[w]\n", False, id="buffered"),
        pytest.param("[w]\ndirect=0x1\n", True, id="direct-hex"),
        pytest.param("[w]\nbuffered=0x0\n", True, id="buffered-hex"),
        pytest.param("[w]\ndirect=1abc\n", True, id="trailing"),
        pytest.param("[w]\ndirect=0_1\n", False, id="underscore"),
        pytest.param("[w]\nbuffered=1\ndirect=1\n", True, id="disagree"),
    ],
)
def test_direct_section_refuses_tmpfs(
    fake_fio: Path, sections: str, refused: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """tmpfs serves O_DIRECT from the page cache, so a job with any direct section
    fails setup on it with `direct_io_unsupported` before fio lays out a file, and a
    job with none sets up."""
    monkeypatch.setattr(prism_bench.storage.posix, "_fs_magic", lambda _: TMPFS_MAGIC)
    job = fake_fio / "j.fio"
    job.write_text("[global]\nfilename_format=w.$jobnum.$filenum\n" + sections)
    ctx = RunContext(
        RankContext.resolve({}),
        LocalComm(),
        FakeClock(),
        lambda ns: None,
        fake_fio / "target",
        "r",
    )
    if refused:
        with pytest.raises(DirectIOUnsupported, match="is tmpfs"):
            FioJob().setup(ctx, FioParams(job=str(job)))
        assert list((fake_fio / "target").rglob("w.0.0")) == []
    else:
        FioJob().setup(ctx, FioParams(job=str(job)))
        assert ctx.data_fields["io_mode"] == "buffered"


def test_fio_failure_is_scenario_error(
    fake_fio: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """fio.job leaves content checks to fio's `verify=` options, so a job that sets
    them runs, and when fio exits nonzero on a mismatch and writes no output file,
    the run fails."""
    job = fake_fio / "w.fio"
    job.write_text("[w]\nrw=write\nverify=crc32c\nverify_fatal=1\n")
    assert main(run_fio(fake_fio, str(job))) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "scenario_error"
    assert "fio: job failed" in error["message"]
    assert list((fake_fio / "target").iterdir()) == []


KEPT_WORDS = (
    "rank 0 keeps fio's output file beside the record, as prism_output in this "
    "rank's raw output of phase w"
)

VERIFY_JOB = "[global]\nbs=1M\nverify=crc32c\n\n[w]\nrw=write\n"
PLAIN_JOB = "[global]\nbs=1M\n\n[w]\nrw=write\n"


@pytest.mark.parametrize(
    (
        "job_text",
        "fio_rc",
        "clone_fields",
        "exit_code",
        "status",
        "kind",
        "message",
        "phases",
        "status_doc",
    ),
    [
        pytest.param(
            VERIFY_JOB,
            0,
            [
                {"error": 0, "first_error": 0, "total_err": 0},
                {"error": 84, "first_error": 84, "total_err": 1},
            ],
            4,
            "failed",
            "verify_mismatch",
            "fio --section=w job 1 failed its verify: "
            "error EILSEQ, first_error EILSEQ, total_err 1",
            ["w"],
            False,
            id="c1",
        ),
        pytest.param(
            VERIFY_JOB,
            1,
            [{"error": 84}, {}],
            4,
            "failed",
            "verify_mismatch",
            "fio --section=w job 0 failed its verify: error EILSEQ; "
            "rank 0 also failed, scenario_error: fio --section=w exited 1: "
            "fio: job failed; " + KEPT_WORDS,
            [],
            False,
            id="c2",
        ),
        pytest.param(
            VERIFY_JOB,
            0,
            [
                {"error": 5, "first_error": 5, "total_err": 3},
                {"error": 0, "first_error": 0, "total_err": 0},
            ],
            4,
            "failed",
            "io_error",
            "fio --section=w job 0 failed: error EIO, first_error EIO, total_err 3",
            [],
            False,
            id="c3",
        ),
        pytest.param(
            VERIFY_JOB,
            1,
            [{}, {"error": 5}],
            4,
            "failed",
            "io_error",
            "fio --section=w job 1 failed: error EIO; "
            "fio --section=w exited 1: fio: job failed; " + KEPT_WORDS,
            [],
            False,
            id="c4",
        ),
        pytest.param(
            VERIFY_JOB,
            0,
            [
                {"error": 24, "first_error": 24, "total_err": 1},
                {"error": 0, "first_error": 0, "total_err": 0},
            ],
            4,
            "failed",
            "scenario_error",
            "fio --section=w job 0 failed: "
            "error EMFILE, first_error EMFILE, total_err 1",
            [],
            False,
            id="c5",
        ),
        pytest.param(
            VERIFY_JOB,
            1,
            [
                {"error": 5, "first_error": 84, "total_err": 1},
                {"error": 0, "first_error": 0, "total_err": 0},
            ],
            4,
            "failed",
            "verify_mismatch",
            "fio --section=w job 0 failed its verify: "
            "error EIO, first_error EILSEQ, total_err 1; "
            "rank 0 also failed, io_error: fio --section=w job 0 failed: "
            "error EIO, first_error EILSEQ, total_err 1; "
            "fio --section=w exited 1: fio: job failed; " + KEPT_WORDS,
            [],
            False,
            id="c6",
        ),
        pytest.param(
            VERIFY_JOB,
            0,
            [
                {"error": 0, "first_error": 0, "total_err": 0},
                {"error": 0, "first_error": 0, "total_err": 0},
            ],
            0,
            "ok",
            None,
            None,
            ["w"],
            False,
            id="c7",
        ),
        pytest.param(
            VERIFY_JOB,
            0,
            [
                {"error": 0, "first_error": 0, "total_err": 2},
                {"error": 0, "first_error": 0, "total_err": 0},
            ],
            4,
            "failed",
            "io_error",
            "fio --section=w job 0 failed: total_err 2",
            [],
            False,
            id="c8",
        ),
        pytest.param(
            VERIFY_JOB,
            0,
            [
                {"error": 5, "first_error": 5, "total_err": 1},
                {"error": 84, "first_error": 84, "total_err": 1},
            ],
            4,
            "failed",
            "verify_mismatch",
            "fio --section=w job 1 failed its verify: "
            "error EILSEQ, first_error EILSEQ, total_err 1; "
            "rank 0 also failed, io_error: fio --section=w job 0 failed: "
            "error EIO, first_error EIO, total_err 1",
            [],
            False,
            id="c9",
        ),
        pytest.param(
            VERIFY_JOB,
            1,
            [{"error": 5}, {"error": 84}],
            4,
            "failed",
            "verify_mismatch",
            "fio --section=w job 1 failed its verify: error EILSEQ; "
            "rank 0 also failed, io_error: fio --section=w job 0 failed: error EIO; "
            "fio --section=w exited 1: fio: job failed; " + KEPT_WORDS,
            [],
            False,
            id="c10",
        ),
        pytest.param(
            VERIFY_JOB,
            0,
            [
                {"error": 84, "first_error": 84, "total_err": 1},
                {"error": 84, "first_error": 84, "total_err": 1},
            ],
            4,
            "failed",
            "verify_mismatch",
            "fio --section=w job 0 failed its verify: "
            "error EILSEQ, first_error EILSEQ, total_err 1",
            ["w"],
            False,
            id="c11",
        ),
        pytest.param(
            VERIFY_JOB,
            0,
            [
                {"error": 0, "first_error": 0, "total_err": 0},
                {"error": 23, "first_error": 23, "total_err": 1},
            ],
            4,
            "failed",
            "scenario_error",
            "fio --section=w job 1 failed: error ENFILE, first_error ENFILE, total_err 1",
            [],
            False,
            id="c12",
        ),
        pytest.param(
            VERIFY_JOB,
            1,
            [{}, {"error": 5}],
            4,
            "failed",
            "io_error",
            "fio --section=w job 1 failed: error EIO; "
            "fio --section=w exited 1: fio: job failed; " + KEPT_WORDS,
            [],
            True,
            id="c13",
        ),
        pytest.param(
            PLAIN_JOB,
            0,
            [
                {"error": 0, "first_error": 0, "total_err": 0},
                {"error": 84, "first_error": 84, "total_err": 1},
            ],
            4,
            "failed",
            "io_error",
            "fio --section=w job 1 failed: error EILSEQ, first_error EILSEQ, total_err 1",
            [],
            False,
            id="v1",
        ),
        pytest.param(
            PLAIN_JOB,
            1,
            [{"error": 84}, {}],
            4,
            "failed",
            "io_error",
            "fio --section=w job 0 failed: error EILSEQ; "
            "fio --section=w exited 1: fio: job failed; " + KEPT_WORDS,
            [],
            False,
            id="v2",
        ),
        pytest.param(
            "[global]\nbs=1M\n\n[w]\nrw=write\nverify=null\n",
            0,
            [
                {"error": 0, "first_error": 0, "total_err": 0},
                {"error": 84, "first_error": 84, "total_err": 1},
            ],
            4,
            "failed",
            "io_error",
            "fio --section=w job 1 failed: error EILSEQ, first_error EILSEQ, total_err 1",
            [],
            False,
            id="v3",
        ),
        pytest.param(
            "[global]\nbs=1M\nverify=crc32c\n\n[w]\nrw=write\nverify=0\n",
            0,
            [
                {"error": 0, "first_error": 0, "total_err": 0},
                {"error": 84, "first_error": 84, "total_err": 1},
            ],
            4,
            "failed",
            "io_error",
            "fio --section=w job 1 failed: error EILSEQ, first_error EILSEQ, total_err 1",
            [],
            False,
            id="v4",
        ),
        pytest.param(
            "[global]\nbs=1M\nverify=0\n\n[w]\nrw=write\nverify_pattern=0xff\n",
            0,
            [
                {"error": 0, "first_error": 0, "total_err": 0},
                {"error": 84, "first_error": 84, "total_err": 1},
            ],
            4,
            "failed",
            "io_error",
            "fio --section=w job 1 failed: error EILSEQ, first_error EILSEQ, total_err 1",
            [],
            False,
            id="v5",
        ),
        pytest.param(
            "[global]\nbs=1M\n\n[w]\nrw=write\nverify_pattern=0xff\n",
            0,
            [
                {"error": 0, "first_error": 0, "total_err": 0},
                {"error": 84, "first_error": 84, "total_err": 1},
            ],
            4,
            "failed",
            "verify_mismatch",
            "fio --section=w job 1 failed its verify: "
            "error EILSEQ, first_error EILSEQ, total_err 1",
            ["w"],
            False,
            id="v6",
        ),
        pytest.param(
            "[global]\nbs=1M\n\n[w]\nrw=write\nverify=md5\n",
            0,
            [
                {"error": 0, "first_error": 0, "total_err": 0},
                {"error": 84, "first_error": 84, "total_err": 1},
            ],
            4,
            "failed",
            "verify_mismatch",
            "fio --section=w job 1 failed its verify: "
            "error EILSEQ, first_error EILSEQ, total_err 1",
            ["w"],
            False,
            id="v7",
        ),
        pytest.param(
            "[global]\nbs=1M\n\n[w]\nrw=write\nverify=0,crc32c\n",
            0,
            [
                {"error": 0, "first_error": 0, "total_err": 0},
                {"error": 84, "first_error": 84, "total_err": 1},
            ],
            4,
            "failed",
            "io_error",
            "fio --section=w job 1 failed: "
            "error EILSEQ, first_error EILSEQ, total_err 1",
            [],
            False,
            id="v8",
        ),
    ],
)
def test_fio_clone_error_fails_the_section(
    fake_fio: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    job_text: str,
    fio_rc: int,
    clone_fields: list[dict[str, int]],
    exit_code: int,
    status: str,
    kind: str | None,
    message: str | None,
    phases: list[str],
    status_doc: bool,
) -> None:
    """A clone whose `error` or `first_error` is EILSEQ in fio's final json+ document is
    wrong data in a section that verifies (`fio_verifies`), and an errno like any other
    in a section that does not. Any other clone error fails the section with a kind that
    its errno picks, whether fio exits 0 under `continue_on_error` or nonzero.
    On fio's exit 0, rank 0 keeps that document beside the record whatever the
    outcome."""
    doc = golden("write_2jobs")
    prefix = f"{json.dumps(doc)}\n" if status_doc else ""
    for job_entry, fields in zip(doc["jobs"], clone_fields, strict=True):
        job_entry.update(fields)
    output = fake_fio / "doc.json"
    output.write_text(prefix + json.dumps(doc))
    monkeypatch.setenv("FAKE_FIO_DOC", str(output))
    monkeypatch.setenv("FAKE_FIO_RC", str(fio_rc))
    job = fake_fio / "w.fio"
    job.write_text(job_text)

    code = main(run_fio(fake_fio, str(job)))
    record = json.loads(capsys.readouterr().out)
    error = (
        None
        if kind is None
        else {"kind": kind, "message": message, "rank": 0, "capability": None}
    )
    assert (
        code,
        record["status"],
        record["error"],
        [phase["name"] for phase in record["phases"]],
    ) == (exit_code, status, error, phases)
    if fio_rc == 0:
        jobs = raw_doc(fake_fio, record, "w")["jobs"]
        assert [job["error"] for job in jobs] == [
            fields["error"] for fields in clone_fields
        ]


def raw_doc(root: Path, record: dict[str, Any], phase: str) -> Any:
    """Return rank 0's raw output of `phase` that `record`, written under `root`,
    lists in its side files."""
    path = f"{record['run_id']}-fio/r0-{phase}.json"
    assert path in [side["path"] for side in record["side_files"]]
    return json.loads((root / "out" / path).read_text())


@pytest.fixture
def marked_fio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[bytes]:
    monkeypatch.setenv("FAKE_FIO_MARK", str(tmp_path))
    marker = os.fsencode(f"FAKE_FIO_MARK={tmp_path}")
    try:
        yield marker
    finally:
        kill_live_fio_processes(marker)


def run_fio_with_timeout(
    root: Path, job: Path, monkeypatch: pytest.MonkeyPatch, marker: bytes
) -> int:
    """Run the CLI in a thread for at most 20 s, and check that it left no marked
    process and no new thread and that the stand-in ran once."""
    pgid_dir = root / "pgids"
    pgid_dir.mkdir()
    monkeypatch.setenv("FAKE_FIO_PGID", str(pgid_dir))
    codes: list[int] = []

    def run() -> None:
        codes.append(main(run_fio(root, str(job))))

    threads = set(threading.enumerate())
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(20)
    if thread.is_alive():
        kill_live_fio_processes(marker)
        thread.join(5)
        pytest.fail("the run did not end within 20 s")
    assert live_fio_processes(marker) == []
    assert set(threading.enumerate()) <= threads
    assert len(list(pgid_dir.iterdir())) == 1
    [code] = codes
    return code


FORCED_EXIT_LINE = (
    "fio: job 'w' (state=5) hasn't exited in 300 seconds, it appears to be stuck. "
    "Doing forceful exit of this job."
)
FORCED_EXIT_MESSAGE = (
    "fio --section=w did not wait for its jobs to exit, "
    "and reported a forced exit of a stuck job"
)


@pytest.mark.parametrize(
    ("linger", "forced_exit", "message"),
    [
        pytest.param(False, None, None, id="healthy"),
        pytest.param(
            True,
            None,
            "fio --section=w did not wait for its jobs to exit",
            id="jobs-left",
        ),
        pytest.param(
            False,
            "stderr",
            FORCED_EXIT_MESSAGE,
            id="forced-exit-line",
        ),
        pytest.param(
            False, "output", FORCED_EXIT_MESSAGE, id="forced-exit-line-in-output"
        ),
        pytest.param(
            True,
            "stderr",
            FORCED_EXIT_MESSAGE,
            id="both",
        ),
    ],
)
def test_fio_jobs_that_outlive_fio_fail_the_section(
    fake_fio: Path,
    marked_fio: bytes,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    linger: bool,
    forced_exit: str | None,
    message: str | None,
) -> None:
    doc = golden("randrw_4k")
    doc["jobs"][0]["jobname"] = "w"
    doc_path = fake_fio / "doc.json"
    text = json.dumps(doc)
    if forced_exit == "output":
        text += f"\n{FORCED_EXIT_LINE}\n"
    doc_path.write_text(text)
    monkeypatch.setenv("FAKE_FIO_DOC", str(doc_path))
    if linger:
        monkeypatch.setenv("FAKE_FIO_LINGER", "60")
    if forced_exit == "stderr":
        monkeypatch.setenv("FAKE_FIO_STDERR", FORCED_EXIT_LINE)
    job = fake_fio / "w.fio"
    job.write_text("[global]\nbs=4k\n\n[w]\nrw=randrw\n")

    code = run_fio_with_timeout(fake_fio, job, monkeypatch, marked_fio)
    record = json.loads(capsys.readouterr().out)
    if message is None:
        assert code == 0
        assert record["error"] is None
        [phase] = record["phases"]
        assert phase["name"] == "w"
        assert (
            phase["ops"],
            phase["ops_per_s"],
            phase["bytes"] / phase["ops"],
            phase["latency"]["n"],
        ) == (4096, 44521.739130434784, 4096.0, 4096)
        assert {
            d: (s["ops"], s["ops_per_s"]) for d, s in phase["directions"].items()
        } == {
            "read": (1992, 21652.17391304348),
            "write": (2104, 22869.565217391304),
        }
    else:
        assert code == 4
        assert record["error"]["kind"] == "scenario_error"
        assert record["error"]["message"] == f"{message}; {KEPT_WORDS}"
        assert record["phases"] == []
        assert raw_doc(fake_fio, record, "w") == {"prism_output": doc_path.read_text()}


@pytest.mark.parametrize(
    ("job_text", "clone_fields", "kind", "message"),
    [
        pytest.param(
            VERIFY_JOB,
            {"error": 84, "first_error": 84, "total_err": 1},
            "verify_mismatch",
            "fio --section=w job 1 failed its verify: "
            "error EILSEQ, first_error EILSEQ, total_err 1; "
            "rank 0 also failed, scenario_error: "
            + FORCED_EXIT_MESSAGE
            + "; "
            + KEPT_WORDS,
            id="f1",
        ),
        pytest.param(
            PLAIN_JOB,
            {"error": 5, "first_error": 5, "total_err": 1},
            "io_error",
            "fio --section=w job 1 failed: error EIO, first_error EIO, total_err 1; "
            + FORCED_EXIT_MESSAGE
            + "; "
            + KEPT_WORDS,
            id="f2",
        ),
    ],
)
def test_forced_exit_in_the_output_takes_a_clone_error(
    fake_fio: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    job_text: str,
    clone_fields: dict[str, int],
    kind: str,
    message: str,
) -> None:
    """A forced-exit line in fio's output file on fio's exit 0 fails the section with
    the kind of a clone's error, and wrong data still leads."""
    doc = golden("write_2jobs")
    doc["jobs"][1].update(clone_fields)
    output = fake_fio / "doc.json"
    output.write_text(f"{json.dumps(doc)}\n{FORCED_EXIT_LINE}\n")
    monkeypatch.setenv("FAKE_FIO_DOC", str(output))
    job = fake_fio / "w.fio"
    job.write_text(job_text)

    code = main(run_fio(fake_fio, str(job)))
    record = json.loads(capsys.readouterr().out)
    error = {"kind": kind, "message": message, "rank": 0, "capability": None}
    assert (
        code,
        record["status"],
        record["error"],
        [phase["name"] for phase in record["phases"]],
    ) == (4, "failed", error, [])
    assert raw_doc(fake_fio, record, "w") == {"prism_output": output.read_text()}


def test_fio_jobs_that_outlive_fio_fail_every_rank(
    fake_fio: Path, marked_fio: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = golden("randrw_4k")
    doc["jobs"][0]["jobname"] = "w"
    doc_path = fake_fio / "doc.json"
    doc_path.write_text(json.dumps(doc))
    pgid_dir = fake_fio / "pgids"
    pgid_dir.mkdir()
    monkeypatch.setenv("FAKE_FIO_PGID", str(pgid_dir))
    monkeypatch.setenv("FAKE_FIO_DOC", str(doc_path))
    monkeypatch.setenv("FAKE_FIO_LINGER", "60")
    monkeypatch.setenv("FAKE_FIO_STDERR", FORCED_EXIT_LINE)
    job = fake_fio / "w.fio"
    job.write_text("[global]\nbs=4k\n\n[w]\nrw=randrw\n")
    target = fake_fio / "target"

    threads = set(threading.enumerate())
    codes, record = run_ranks("fio.job", target, {"job": str(job)}, 2, monkeypatch)
    assert set(threading.enumerate()) <= threads
    assert len(list(pgid_dir.iterdir())) == 2
    assert codes == [4, 4]
    assert live_fio_processes(marked_fio) == []
    assert record["error"] == {
        "kind": "scenario_error",
        "message": f"{FORCED_EXIT_MESSAGE}; {KEPT_WORDS}",
        "rank": 0,
        "capability": None,
    }
    assert record["phases"] == []
    side_files = {side["path"] for side in record["side_files"]}
    for rank in (0, 1):
        path = f"{record['run_id']}-fio/r{rank}-w.json"
        assert path in side_files
        assert json.loads((target / "out" / path).read_text()) == {
            "prism_output": doc_path.read_text()
        }


@pytest.mark.parametrize(
    ("startdelay", "bound", "linger"),
    [
        pytest.param("", "0.3", False, id="runtime"),
        pytest.param("startdelay=100ms-200ms\n", "0.5", False, id="startdelay-range"),
        pytest.param("", "0.3", True, id="linger"),
    ],
)
def test_fio_section_bound(
    fake_fio: Path,
    marked_fio: bytes,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    startdelay: str,
    bound: str,
    linger: bool,
) -> None:
    monkeypatch.setenv("FAKE_FIO_HANG", "60")
    if linger:
        monkeypatch.setenv("FAKE_FIO_LINGER", "60")
    monkeypatch.setattr(
        prism_bench.scenarios.fio, "FIO_REAP_TIMEOUT_S", 0, raising=False
    )
    monkeypatch.setattr(prism_bench.scenarios.fio, "REAP_S", 0.2)
    job = fake_fio / "w.fio"
    job.write_text(f"[w]\nrw=randrw\nruntime=100ms\n{startdelay}")

    assert run_fio_with_timeout(fake_fio, job, monkeypatch, marked_fio) == 4
    record = json.loads(capsys.readouterr().out)
    assert record["error"]["kind"] == "scenario_error"
    assert record["error"]["message"] == (
        f"fio --section=w did not exit within {bound} s, the section's startdelay, "
        "ramp_time, and runtime plus 0.2 s"
    )
    assert record["phases"] == []


def test_fio_section_bound_takes_a_clone_error_in_the_output(
    fake_fio: Path,
    marked_fio: bytes,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fio before 3.36 can leave a status report in its output file before a section's
    bound. A fio job's EIO in that report sets the kind of the bound's failure."""
    monkeypatch.setenv("FAKE_FIO_HANG", "60")
    monkeypatch.setattr(
        prism_bench.scenarios.fio, "FIO_REAP_TIMEOUT_S", 0, raising=False
    )
    monkeypatch.setattr(prism_bench.scenarios.fio, "REAP_S", 0.2)
    doc = golden("write_2jobs")
    doc["jobs"][1].update(error=5, first_error=5, total_err=1)
    output = fake_fio / "doc.json"
    output.write_text(json.dumps(doc))
    monkeypatch.setenv("FAKE_FIO_DOC", str(output))
    job = fake_fio / "w.fio"
    job.write_text("[w]\nrw=randrw\nruntime=100ms\n")

    code = run_fio_with_timeout(fake_fio, job, monkeypatch, marked_fio)
    record = json.loads(capsys.readouterr().out)
    error = {
        "kind": "io_error",
        "message": "fio --section=w job 1 failed: error EIO, first_error EIO, "
        "total_err 1; fio --section=w did not exit within 0.3 s, the section's "
        "startdelay, ramp_time, and runtime plus 0.2 s; " + KEPT_WORDS,
        "rank": 0,
        "capability": None,
    }
    assert (code, record["status"], record["error"], record["phases"]) == (
        4,
        "failed",
        error,
        [],
    )
    assert raw_doc(fake_fio, record, "w") == {"prism_output": output.read_text()}


def test_fio_waiter_ends_before_run_returns_after_a_kill(
    fake_fio: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SlowWaiter sleeps 1 s after its target returns, so without the join after
    the kill the waiter is still alive at the assert."""

    class SlowWaiter(threading.Thread):
        def run(self) -> None:
            super().run()
            time.sleep(1)

    monkeypatch.setenv("FAKE_FIO_HANG", "60")
    monkeypatch.setattr(
        prism_bench.scenarios.fio,
        "threading",
        SimpleNamespace(
            Event=threading.Event, Thread=SlowWaiter, TIMEOUT_MAX=threading.TIMEOUT_MAX
        ),
    )
    job = FioJob()
    job._fio = str(fake_fio / "bin" / "fio")

    threads = set(threading.enumerate())
    with pytest.raises(ScenarioError):
        job._run("--section=w", f"--output={fake_fio / 'fio.json'}", bound_ns=10**8)
    assert set(threading.enumerate()) <= threads


def test_stop_while_fio_starts_kills_fio_that_no_scan_finds(
    fake_fio: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SIGINT that lands while fio starts, held until `_run` releases it, kills
    fio before the scan, so fio dies even when no scan of /proc finds it, as when
    fio's environ reads empty in the middle of its exec. Here no scan finds any
    process, and fio is a script that execs `sleep 60`."""
    started: list[subprocess.Popen[bytes]] = []
    calls: list[tuple[object, ...]] = []
    real_kill = os.kill

    def popen_then_stop(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        proc: subprocess.Popen[bytes] = subprocess.Popen(*args, **kwargs)
        started.append(proc)
        signal.raise_signal(signal.SIGINT)
        return proc

    def kill(pid: int, sig: int) -> None:
        if started and pid == started[0].pid:
            calls.append(("kill", pid, sig))
        real_kill(pid, sig)

    def scan(entry: bytes, reap_s: float) -> bool:
        calls.append(("scan",))
        return False

    monkeypatch.setenv("FAKE_FIO_HANG", "60")
    monkeypatch.setattr(prism_bench.scenarios.fio, "_kill_environ", scan)
    monkeypatch.setattr(
        prism_bench.scenarios.fio,
        "subprocess",
        SimpleNamespace(
            Popen=popen_then_stop, TimeoutExpired=subprocess.TimeoutExpired
        ),
    )
    monkeypatch.setattr(os, "kill", kill)
    job = FioJob()
    job._fio = str(fake_fio / "bin" / "fio")
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            job._run("--section=w", f"--output={fake_fio / 'fio.json'}")
        assert (calls, [proc.returncode for proc in started]) == (
            [("kill", started[0].pid, signal.SIGKILL), ("scan",)],
            [-signal.SIGKILL],
        )
    finally:
        signal.signal(signal.SIGINT, before)
        for proc in started:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)


def test_refused_kill_of_fio_still_scans_waits_and_stops(
    fake_fio: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SIGINT that lands while fio starts still propagates when PRISM may not
    signal fio, as when fio runs as another user, and the scan for fio's processes
    and the wait for fio's reap still run. Here fio is a script that execs
    `sleep 60`, and os.kill refuses its pid with EPERM."""
    started: list[subprocess.Popen[bytes]] = []
    envs: list[dict[str, str]] = []
    scans: list[tuple[bytes, float]] = []
    joins: list[float | None] = []
    real_kill = os.kill

    def popen_then_stop(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        proc: subprocess.Popen[bytes] = subprocess.Popen(*args, **kwargs)
        started.append(proc)
        envs.append(kwargs["env"])
        signal.raise_signal(signal.SIGINT)
        return proc

    def refuse_fio(pid: int, sig: int) -> None:
        if started and pid == started[0].pid:
            raise PermissionError(errno.EPERM, os.strerror(errno.EPERM))
        real_kill(pid, sig)

    def scan(entry: bytes, reap_s: float) -> bool:
        scans.append((entry, reap_s))
        return False

    class JoinedWaiter(threading.Thread):
        def join(self, timeout: float | None = None) -> None:
            joins.append(timeout)
            super().join(timeout)

    monkeypatch.setenv("FAKE_FIO_HANG", "60")
    monkeypatch.setattr(prism_bench.scenarios.fio, "REAP_S", 0.2)
    monkeypatch.setattr(prism_bench.scenarios.fio, "_kill_environ", scan)
    monkeypatch.setattr(
        prism_bench.scenarios.fio,
        "subprocess",
        SimpleNamespace(
            Popen=popen_then_stop, TimeoutExpired=subprocess.TimeoutExpired
        ),
    )
    monkeypatch.setattr(
        prism_bench.scenarios.fio,
        "threading",
        SimpleNamespace(
            Event=threading.Event,
            Thread=JoinedWaiter,
            TIMEOUT_MAX=threading.TIMEOUT_MAX,
        ),
    )
    monkeypatch.setattr(os, "kill", refuse_fio)
    job = FioJob()
    job._fio = str(fake_fio / "bin" / "fio")
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            job._run("--section=w", f"--output={fake_fio / 'fio.json'}")
        entry = f"PRISM_FIO_RUN={envs[0]['PRISM_FIO_RUN']}".encode()
        assert (scans, joins) == ([(entry, 0.2)], [0.2])
    finally:
        signal.signal(signal.SIGINT, before)
        for proc in started:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)


def test_stop_after_fio_exits_sends_fio_no_signal(
    fake_fio: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop that lands in the scan after Popen has recorded fio's exit sends fio
    no signal, because fio's pid may belong to another process by then. Here fio
    is a script that exits 0, and the first scan raises KeyboardInterrupt, as a
    stop that lands in it does."""
    started: list[subprocess.Popen[bytes]] = []
    returncodes: list[int | None] = []
    signals: list[tuple[str, int, int]] = []
    real_kill, real_killpg = os.kill, os.killpg

    def popen(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        proc: subprocess.Popen[bytes] = subprocess.Popen(*args, **kwargs)
        started.append(proc)
        return proc

    def kill(pid: int, sig: int) -> None:
        if started and pid == started[0].pid:
            signals.append(("kill", pid, sig))
        else:
            real_kill(pid, sig)

    def killpg(pgid: int, sig: int) -> None:
        if started and pgid == started[0].pid:
            signals.append(("killpg", pgid, sig))
        else:
            real_killpg(pgid, sig)

    def scan(entry: bytes, reap_s: float) -> bool:
        returncodes.append(started[0].returncode)
        if len(returncodes) == 1:
            raise KeyboardInterrupt
        return False

    monkeypatch.setattr(prism_bench.scenarios.fio, "_kill_environ", scan)
    monkeypatch.setattr(
        prism_bench.scenarios.fio,
        "subprocess",
        SimpleNamespace(Popen=popen, TimeoutExpired=subprocess.TimeoutExpired),
    )
    monkeypatch.setattr(os, "kill", kill)
    monkeypatch.setattr(os, "killpg", killpg)
    job = FioJob()
    job._fio = str(fake_fio / "bin" / "fio")
    with pytest.raises(KeyboardInterrupt):
        job._run("--version")
    assert (returncodes, signals) == ([0, 0], [])


def test_fio_text_outside_its_json_kept(
    fake_fio: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fio 3.41 writes a parse warning, such as the one for `end_fsync=0,2`, to
    its `--output` file ahead of its JSON. The run reads the JSON, and the raw
    output keeps each line outside its JSON documents, before them or after them,
    one that starts with `[` included, as `prism_text`, in file order, and each
    document before the last as `prism_docs`."""
    doc = fake_fio / "out.json"
    warning = "max value out of range: 2 (1 max)"
    text = json.dumps(golden("write_2jobs"), indent=1)
    doc.write_text(
        f'{warning}\nwarn 1\n{{"a": 1}}\n{{"b": 2}}{text}\nwarn 2\n\n[3] warn\n'
    )
    monkeypatch.setenv("FAKE_FIO_DOC", str(doc))
    job = fake_fio / "w.fio"
    job.write_text("[w]\nrw=write\nend_fsync=0,2\n")
    assert main(run_fio(fake_fio, str(job))) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["phases"][0]["bytes"] == 134_217_728
    raw = raw_doc(fake_fio, record, "w")
    lines = [warning, "warn 1", "warn 2", "[3] warn"]
    assert (raw["prism_text"], raw["prism_docs"]) == (lines, [{"a": 1}, {"b": 2}])


def test_fio_output_bytes_outside_utf8_kept(
    fake_fio: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A byte of fio's output file that is not UTF-8, which a target path in
    another encoding would give (inferred), reaches the raw output as a surrogate
    escape, and the run reads the JSON after it."""
    doc = fake_fio / "out.json"
    doc.write_bytes(b"warning \xff\n" + json.dumps(golden("write_2jobs")).encode())
    monkeypatch.setenv("FAKE_FIO_DOC", str(doc))
    job = fake_fio / "w.fio"
    job.write_text("[w]\nrw=write\n")
    assert main(run_fio(fake_fio, str(job))) == 0
    record = json.loads(capsys.readouterr().out)
    assert raw_doc(fake_fio, record, "w")["prism_text"] == ["warning \udcff"]


def test_fio_json_with_a_raw_tab_read(
    fake_fio: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fio 3.41 writes the tab of `description=a<TAB>b` unescaped into the `job
    options` of its json+, which a strict JSON reader refuses. The run reads it,
    and the raw output keeps the tab."""
    want = golden("write_2jobs")
    want["jobs"][0]["job options"] = {"description": "a\tb"}
    doc = fake_fio / "out.json"
    doc.write_text(json.dumps(want, indent=1).replace("\\t", "\t"))
    assert "\t" in doc.read_text()
    monkeypatch.setenv("FAKE_FIO_DOC", str(doc))
    job = fake_fio / "w.fio"
    job.write_text("[w]\nrw=write\ndescription=a\tb\n")
    assert main(run_fio(fake_fio, str(job))) == 0
    record = json.loads(capsys.readouterr().out)
    raw = raw_doc(fake_fio, record, "w")
    assert raw["jobs"][0]["job options"] == {"description": "a\tb"}


@pytest.mark.parametrize(
    ("text", "why"),
    [
        pytest.param(
            "fio: one line\nand another\n",
            "fio --section=w wrote output PRISM cannot read: it holds no JSON document",
            id="no-json",
        ),
        pytest.param(
            '{\n "jobs": [\n',
            "fio --section=w wrote output PRISM cannot read: Expecting value: line 3 "
            "column 1 (char 13)",
            id="cut-json",
        ),
    ],
)
def test_fio_output_prism_cannot_read_kept(
    fake_fio: Path,
    text: str,
    why: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An output file that PRISM cannot read fails the run with exit 4 and
    `scenario_error`, and the raw output of the phase keeps the file's text as
    `prism_output`, where the error's words say."""
    doc = fake_fio / "out.json"
    doc.write_text(text)
    monkeypatch.setenv("FAKE_FIO_DOC", str(doc))
    job = fake_fio / "w.fio"
    job.write_text("[w]\nrw=write\n")
    assert main(run_fio(fake_fio, str(job))) == 4
    record = json.loads(capsys.readouterr().out)
    error = record["error"]
    assert (error["kind"], error["message"]) == (
        "scenario_error",
        f"{why}; {KEPT_WORDS}",
    )
    assert raw_doc(fake_fio, record, "w") == {"prism_output": text}


def test_fio_failure_keeps_its_output(
    fake_fio: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A fio that exits nonzero after it wrote its output file fails the run with
    exit 4 and `scenario_error`, and the raw output of the phase keeps the file's
    text as `prism_output`."""
    doc = fake_fio / "out.json"
    doc.write_text('{"jobs": []}\n')
    monkeypatch.setenv("FAKE_FIO_DOC", str(doc))
    monkeypatch.setenv("FAKE_FIO_RC", "1")
    job = fake_fio / "w.fio"
    job.write_text("[w]\nrw=write\n")
    assert main(run_fio(fake_fio, str(job))) == 4
    record = json.loads(capsys.readouterr().out)
    want = f"fio --section=w exited 1: fio: job failed; {KEPT_WORDS}"
    assert (record["error"]["kind"], record["error"]["message"]) == (
        "scenario_error",
        want,
    )
    assert raw_doc(fake_fio, record, "w") == {"prism_output": '{"jobs": []}\n'}


@pytest.mark.skipif(sys.platform != "linux", reason="needs Linux mountinfo")
@pytest.mark.skipif(
    codecs.lookup(locale.getpreferredencoding(False)).name != "utf-8",
    reason="needs a UTF-8 locale",
)
def test_a_fio_message_that_is_not_utf8_reads_escaped(
    fake_fio: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fio = fake_fio / "bin/fio"
    fio.write_text(
        fio.read_text().replace('echo "fio: job failed"', r"printf 'caf\351 failed\n'")
    )
    job = fake_fio / "w.fio"
    job.write_text("[w]\nrw=write\n")
    exit_code = main(run_fio(fake_fio, str(job)))
    error = json.loads(capsys.readouterr().out)["error"]
    assert (exit_code, error["kind"], error["message"]) == (
        4,
        "scenario_error",
        "fio --section=w exited 1: caf\\xe9 failed",
    )


def test_fio_json_kept_when_a_later_step_fails(
    fake_fio: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fio's json+ reaches the raw output when a step after reading it fails, as
    when it reports no job of the section's name."""
    monkeypatch.setenv("FAKE_FIO_DOC", str(GOLDEN / "write_2jobs.json"))
    job = fake_fio / "v.fio"
    job.write_text("[v]\nrw=write\nfilename_format=w.0.0\n")
    assert main(run_fio(fake_fio, str(job))) == 4
    record = json.loads(capsys.readouterr().out)
    assert record["error"]["message"] == "fio reported no job v"
    want = {**golden("write_2jobs"), "prism_text": [], "prism_docs": []}
    assert raw_doc(fake_fio, record, "v") == want


@pytest.mark.integration
@pytest.mark.parametrize(
    ("sig", "code"),
    [(signal.SIGINT, 130), (signal.SIGTERM, 143), (signal.SIGHUP, -signal.SIGHUP)],
    ids=["INT", "TERM", "HUP"],
)
def test_stop_kills_fio(
    fake_fio: Path, marked_fio: bytes, sig: signal.Signals, code: int
) -> None:
    """A stop signal sent to PRISM alone while fio runs ends PRISM as that signal
    does, and leaves no fio process and no process fio started. It runs `prism
    run` as a rank process, so it is an integration test."""
    pids = fake_fio / "pids"
    (fake_fio / "bin" / "fio").write_text(
        "#!/bin/sh\n"
        "for a; do case $a in --output=*) run=1;;\n"
        "  --directory=*) dir=${a#--directory=};; --create_only=1) make=1;; esac\n"
        "done\n"
        '[ -z "${make:-}" ] || touch "$dir/w.0.0"\n'
        '[ -n "${run:-}" ] || exit 0\n'
        "setsid sleep 600 &\n"
        f"{WAIT_FOR_FIO_SLEEP}"
        f"echo $! $$ > {pids}.tmp && mv {pids}.tmp {pids}\n"
        "wait\n"
    )
    job = fake_fio / "w.fio"
    job.write_text("[w]\nrw=write\n")
    cli = "import sys; from prism_bench.cli import main; sys.exit(main(sys.argv[1:]))"
    prism_err = fake_fio / "prism.err"
    with prism_err.open("w") as err:
        prism = subprocess.Popen(
            [sys.executable, "-c", cli, *run_fio(fake_fio, str(job))],
            stdout=subprocess.DEVNULL,
            stderr=err,
            preexec_fn=default_stops,  # noqa: PLW1509, the hook takes no lock
        )
    left: list[int] = []
    try:
        deadline = time.monotonic() + HANG_S
        while (
            not pids.exists() and prism.poll() is None and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert pids.exists(), prism_err.read_text()
        left = [int(pid) for pid in pids.read_text().split()]
        prism.send_signal(sig)
        assert prism.wait(timeout=HANG_S) == code
        # A killed process stays visible to kill(2) until its parent or init reaps
        # it, so poll.
        deadline = time.monotonic() + HANG_S
        while left and time.monotonic() < deadline:
            left = [pid for pid in left if _alive(pid)]
            time.sleep(0.02)
        assert left == []
        assert live_fio_processes(marked_fio) == []
    finally:
        prism.kill()
        for pid in left:
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


CLAT_WORDS = "PRISM reads each clone's completion latency histogram from fio's json+"
STATS_WORDS = "PRISM reads each clone's statistics"
APART_WORDS = "PRISM reads the reads and the writes of each clone apart"


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        pytest.param("directory=/elsewhere", None, id="directory"),
        pytest.param("filename=/elsewhere/f", None, id="filename"),
        pytest.param("opendir=/elsewhere", None, id="opendir"),
        pytest.param("read_iolog=/elsewhere/trace", None, id="read_iolog"),
        pytest.param("replay_redirect=/dev/elsewhere", None, id="replay_redirect"),
        pytest.param("name=elsewhere", None, id="name"),
        pytest.param("include /elsewhere/body.fio", None, id="include"),
        pytest.param("include=/elsewhere/body.fio", None, id="include-equals"),
        pytest.param("include\t/elsewhere/body.fio", None, id="include-tab"),
        pytest.param("include:/elsewhere/body.fio", None, id="include-colon"),
        pytest.param("group_reporting=1", None, id="group_reporting"),
        pytest.param("unlink=1", None, id="unlink"),
        pytest.param("ramp_time=soon", None, id="ramp_time"),
        pytest.param("ramp_time=5y", None, id="ramp_time_unit"),
        pytest.param("ramp_time= " + "1" * 5000, None, id="ramp_time-blank-digits"),
        pytest.param("ramp_time=" + "1" * 5000, None, id="ramp_time-digits"),
        pytest.param("write_bw_log=/elsewhere/bw", None, id="write_bw_log"),
        pytest.param("log_avg_msec=250", None, id="log_avg_msec"),
        pytest.param("log_unix_epoch=0", None, id="log_unix_epoch"),
        pytest.param("log_alternate_epoch=0", None, id="log_alternate_epoch"),
        pytest.param(
            "log_alternate_epoch_clock_id=1", None, id="log_alternate_epoch_clock_id"
        ),
        pytest.param("per_job_logs=0", None, id="per_job_logs"),
        pytest.param("log_store_compressed=1", None, id="log_store_compressed"),
        pytest.param("log_compression=1024", None, id="log_compression"),
        pytest.param("log_window_value=max", None, id="log_window_value"),
        pytest.param("log_max_value=1", None, id="log_max_value"),
        pytest.param("bwavgtime=100", None, id="bwavgtime"),
        pytest.param("job_start_clock_id=1", None, id="job_start_clock_id"),
        pytest.param("clat_percentiles=0", CLAT_WORDS, id="clat_percentiles"),
        pytest.param("disable_clat=1", CLAT_WORDS, id="disable_clat"),
        pytest.param("gtod_reduce=1", CLAT_WORDS, id="gtod_reduce"),
        pytest.param("stats=0", STATS_WORDS, id="stats"),
        pytest.param(
            "unified_rw_reporting=mixed", APART_WORDS, id="unified_rw_reporting"
        ),
        # fio keeps the number that leads the value of a flag without a callback.
        pytest.param("stats=0_0", STATS_WORDS, id="stats-underscore"),
        pytest.param("disable_clat=1_0", CLAT_WORDS, id="disable_clat-underscore"),
        pytest.param(
            "clat_percentiles=0_0", CLAT_WORDS, id="clat_percentiles-underscore"
        ),
        pytest.param(
            "clat_percentiles=0abc", CLAT_WORDS, id="clat_percentiles-trailing"
        ),
        # gtod_reduce runs its callback on each part of its value, after a `,`,
        # else a `:`, else a `-`, and a nonzero part turns the histogram off.
        pytest.param("gtod_reduce=0,1", CLAT_WORDS, id="gtod_reduce-comma"),
        pytest.param("gtod_reduce=0:1", CLAT_WORDS, id="gtod_reduce-colon"),
        pytest.param("gtod_reduce=0-1", CLAT_WORDS, id="gtod_reduce-dash"),
        pytest.param("gtod_reduce=0:1-0", CLAT_WORDS, id="gtod_reduce-middle"),
        # check_int skips the blanks that lead a part.
        pytest.param("gtod_reduce=0, 1", CLAT_WORDS, id="gtod_reduce-comma-blank"),
        pytest.param("gtod_reduce=0: 1", CLAT_WORDS, id="gtod_reduce-colon-blank"),
        pytest.param("gtod_reduce=0,\t1", CLAT_WORDS, id="gtod_reduce-comma-tab"),
        # fio matches a choice against the value up to its first `,` or `:`.
        pytest.param(
            "unified_rw_reporting=1,0", APART_WORDS, id="unified_rw_reporting-comma"
        ),
        pytest.param(
            "unified_rw_reporting=mixed:x",
            APART_WORDS,
            id="unified_rw_reporting-colon",
        ),
        pytest.param(
            "unified_rw_reporting=1:0,x",
            APART_WORDS,
            id="unified_rw_reporting-colon-first",
        ),
        # fio 3.41 refuses a choice in another case (`failed parsing`).
        pytest.param(
            "unified_rw_reporting=MIXED", None, id="unified_rw_reporting-case"
        ),
        # fio's --section=w runs both sections and names every clone w.
        pytest.param("[w]\nrw=randread", None, id="duplicate_section"),
        pytest.param("[w] ; again\nrw=randread", None, id="duplicate_section-comment"),
        pytest.param(None, None, id="missing"),
    ],
)
def test_job_file_rejected(
    fake_fio: Path,
    line: str | None,
    reason: str | None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A job file that PRISM cannot run exits 2 with `validation` before setup
    lays out a file, and a section value that fio reads as dropping what PRISM
    reads from fio's json+ names the value and the reason."""
    job = fake_fio / "bad.fio"
    if line is not None:
        job.write_text(f"[w]\nrw=write\nsize=1M\n{line}\n")
    assert main(run_fio(fake_fio, str(job))) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "validation"
    if reason is not None:
        want = f"{job.resolve()} section w sets {line}, but {reason}"
        assert error["message"] == want
    assert list((fake_fio / "target").iterdir()) == []


@pytest.mark.parametrize(
    ("line", "named"),
    [
        pytest.param(
            "unified_rw_reporting=1;0", "unified_rw_reporting=1", id="semicolon"
        ),
        pytest.param(
            "unified_rw_reporting=mixed # all", "unified_rw_reporting=mixed", id="hash"
        ),
        pytest.param(
            "unified_rw_reporting=mixed\x7f", "unified_rw_reporting=mixed", id="del"
        ),
        pytest.param(
            "unified_rw_reporting=mixed\x01 \x1b",
            "unified_rw_reporting=mixed",
            id="controls",
        ),
        pytest.param(
            "unified_rw_reporting=mixed\x00junk", "unified_rw_reporting=mixed", id="nul"
        ),
        pytest.param(
            "unified_rw_reporting\x01=mixed",
            "unified_rw_reporting=mixed",
            id="control-after-name",
        ),
    ],
)
def test_job_file_rejected_after_its_line_is_cut(
    fake_fio: Path, line: str, named: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """fio 3.41 reads a job-file line up to a NUL and then its first `;` or `#`,
    strips the blanks and control characters left at its end and after an option's
    name, and read `unified_rw_reporting` as `mixed` in each of these
    (`fio --parse-only --debug=parse` printed `ptr=mixed`; the first two ran with
    their reads and writes merged under `mixed` in fio's json+), so the job exits 2
    with `validation`, naming the value fio reads, before setup lays out a file."""
    job = fake_fio / "bad.fio"
    job.write_text(f"[w]\nrw=write\nsize=1M\n{line}\n")
    assert main(run_fio(fake_fio, str(job))) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    want = f"{job.resolve()} section w sets {named}, but {APART_WORDS}"
    assert (error["kind"], error["message"]) == ("validation", want)
    assert list((fake_fio / "target").iterdir()) == []


@pytest.mark.parametrize(
    ("header", "name"),
    [
        pytest.param("[b] ; the direct pass", "b", id="semicolon"),
        pytest.param("[b]#x", "b", id="hash"),
        pytest.param("[bx", "b", id="no-closing-bracket"),
        pytest.param("[b]\r", "b", id="crlf"),
        pytest.param("[b]\x7f", "b", id="trailing-control"),
        pytest.param("[GLOBAL]", "GLOBAL", id="global-upper"),
        pytest.param("[globx]", "globx", id="global-short-prefix"),
        pytest.param("[myglobal]", "myglobal", id="global-inside"),
    ],
)
def test_section_headers_read_as_fio_reads_them(
    tmp_path: Path, header: str, name: str
) -> None:
    """Each name is the one `fio --showcmd` (fio 3.41) printed for the header: fio
    cuts the line at its first `;` or `#`, strips the blanks and control characters
    at its end, reads a line that then starts with `[` as a header, and names the
    section by the bytes after the `[`, at most 255 of them, less the last. The
    options after the header are that section's, so the first section keeps no
    `direct`."""
    job = tmp_path / "h.fio"
    job.write_text(f"[a]\nrw=write\n{header}\nrw=write\ndirect=1\n")
    assert read_job(str(job))[1] == {
        "a": FioSection(0, {"rw": "write"}),
        name: FioSection(0, {"rw": "write", "direct": "1"}),
    }


@pytest.mark.parametrize(
    ("header", "words"),
    [
        pytest.param(
            "[", "names no section, but each section is a phase that needs a name"
        ),
        pytest.param(
            "[]", "names no section, but each section is a phase that needs a name"
        ),
        pytest.param(
            "[w\x00x]",
            "names no section, but each section is a phase that needs a name",
            id="nul",
        ),
        pytest.param(
            "[b\u00e9", "names a section that fio cuts inside a character", id="cut"
        ),
    ],
)
def test_section_header_fio_names_otherwise_refused(
    tmp_path: Path, header: str, words: str
) -> None:
    """fio 3.41 refused the job with a header of `[` alone, named the section of
    `[]` and of `[w<NUL>x]` with an empty name, and named the section of a header
    `[b` followed by the two bytes of `\u00e9` `b` and the first of those bytes
    (`fio --showcmd`). PRISM names no phase so, and `read_job` refuses each."""
    job = tmp_path / "h.fio"
    job.write_text(f"[a]\nrw=write\n{header}\nrw=read\n")
    with pytest.raises(UsageError) as raised:
        read_job(str(job))
    want = f"{job.resolve()}:3 {words}"
    assert (raised.value.kind, raised.value.message) == (ErrorKind.VALIDATION, want)


def _section_rule_message(job: Path, line: int, section: str) -> str:
    return (
        f"{job.resolve()}:{line} names section [{section}], but PRISM writes each "
        "section's raw doc beside the record as r<rank>-<section>.json, so a "
        "section's name must be at most 103 ASCII letters, digits, dots, "
        "underscores, or hyphens"
    )


@pytest.mark.parametrize(
    ("header", "name"),
    [
        pytest.param("[a/../../../../x]", "a/../../../../x", id="traversal"),
        pytest.param("[x/y]", "x/y", id="slash"),
        pytest.param("[seq read]", "seq read", id="space"),
        pytest.param("[b]]", "b]", id="bracket"),
        pytest.param("[bé]", "bé", id="non-ascii"),
        pytest.param("[" + "a" * 104 + "]", "a" * 104, id="104-characters"),
        pytest.param("[b]x", "b]", id="no-closing-bracket-last"),
        pytest.param("[" + "b" * 300 + "]", "b" * 254, id="long"),
    ],
)
def test_section_name_whose_raw_doc_name_is_no_side_file_name_refused(
    tmp_path: Path, header: str, name: str
) -> None:
    """A section names its raw doc `r<rank>-<section>.json` beside the record,
    which must be a side file name for a rank of 10 digits, so `read_job` refuses
    a section whose name has more than 103 characters or a character other than
    an ASCII letter, digit, dot, underscore, or hyphen."""
    job = tmp_path / "h.fio"
    job.write_text(f"[a]\nrw=write\n{header}\nrw=read\n", encoding="utf-8")
    with pytest.raises(UsageError) as raised:
        read_job(str(job))
    assert (raised.value.kind, raised.value.message) == (
        ErrorKind.VALIDATION,
        _section_rule_message(job, 3, name),
    )


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("a" * 103, id="103-characters"),
        pytest.param("_x", id="leading-underscore"),
        pytest.param("0", id="one-digit"),
        pytest.param("seq_read.1-a", id="punctuation"),
        pytest.param("read-and-write-80", id="mixed-workload"),
        pytest.param(".x", id="leading-dot"),
        pytest.param("..", id="dotdot"),
        pytest.param("-x", id="leading-hyphen"),
    ],
)
def test_section_name_whose_raw_doc_name_is_a_side_file_name_reads(
    tmp_path: Path, name: str
) -> None:
    """`read_job` keeps a section whose raw doc's name is a side file name, up to
    103 characters and whatever character the section's name starts with."""
    job = tmp_path / "h.fio"
    job.write_text(f"[{name}]\nrw=write\n")
    _, sections = read_job(str(job))
    assert list(sections) == [name]


def test_job_file_with_crlf_lines_reads_as_with_newlines(tmp_path: Path) -> None:
    """fio 3.41 read a job file whose lines end in CR LF as it reads one whose lines
    end in LF: `fio --showcmd` printed `--name=w --rw=write --size=1m
    --create_on_open=1`."""
    job = tmp_path / "crlf.fio"
    job.write_bytes(b"[w]\r\nrw=write\r\nsize=1m\r\ncreate_on_open=1\r\n")
    options = {"rw": "write", "size": "1m", "create_on_open": "1"}
    assert read_job(str(job))[1] == {"w": FioSection(0, options)}


def test_job_file_line_ends_lose_their_control_characters(tmp_path: Path) -> None:
    """fio 3.41 read `rw` as `write` from `rw <SOH>=write<DEL>` and `size` as `1m`
    from `size=1m<NUL>junk` (`fio --parse-only --debug=parse`), since it strips the
    blanks and control characters at the end of a line and of an option's name and
    reads a line as a C string. It strips only blanks at the start of a line, as
    the VT, FF, and CR before `bs=4k`, and refused `<SOH>direct=1` as a bad option,
    so PRISM reads no `direct` there."""
    job = tmp_path / "c.fio"
    job.write_text(
        "[w]\nrw \x01=write\x7f\nsize=1m\x00junk\n\x0b\x0c\rbs=4k\n\x01direct=1\n"
    )
    options = {"rw": "write", "size": "1m", "bs": "4k", "\x01direct": "1"}
    assert read_job(str(job))[1] == {"w": FioSection(0, options)}


@pytest.mark.parametrize(
    "line",
    [
        pytest.param("description=" + "x" * 8179 + "rw=randread", id="ascii"),
        pytest.param(
            "description=" + "\u00e9" * 4089 + "xdirect=1", id="two-byte-characters"
        ),
        pytest.param("rw=write ;" + "x" * 8181 + "direct=1", id="comment"),
    ],
)
def test_line_longer_than_fio_reads_refused(tmp_path: Path, line: str) -> None:
    """fio 3.41 reads a job file into a buffer of 8192 bytes a line at a time: it
    read a `description` of 8,191 bytes whole, and read the bytes after the first
    8,191 of a longer line as a line of their own, so `rw=randread` there set `rw`,
    `direct=1` after 4,089 two-byte characters set `direct`, and so did `direct=1`
    after `rw=write ;` and 8,181 bytes of comment (`fio --parse-only
    --debug=parse`). `read_job` refuses such a line, a comment's bytes counted."""
    job = tmp_path / "long.fio"
    whole = "description=" + "x" * 8179
    job.write_text(f"[w]\n{whole}\nrw=write\n")
    assert read_job(str(job))[1] == {
        "w": FioSection(0, {"description": "x" * 8179, "rw": "write"})
    }
    job.write_text(f"[w]\n{line}\nrw=write\n")
    with pytest.raises(UsageError) as raised:
        read_job(str(job))
    want = f"{job.resolve()}:2 holds more than the 8191 bytes that fio reads as one "
    want += "line"
    assert (raised.value.kind, raised.value.message) == (ErrorKind.VALIDATION, want)


def test_option_before_any_section_refused(tmp_path: Path) -> None:
    """fio 3.41 refused a job file whose first option comes before any section
    (`fio: option <direct=1> outside of [] job section`), so `read_job` does too."""
    job = tmp_path / "o.fio"
    job.write_text("direct=1\n[w]\nrw=write\n")
    with pytest.raises(UsageError) as raised:
        read_job(str(job))
    want = f"{job.resolve()}:1 sets an option before any section, which fio refuses"
    assert (raised.value.kind, raised.value.message) == (ErrorKind.VALIDATION, want)


def test_job_file_comments_cut_as_fio_cuts_them(tmp_path: Path) -> None:
    """fio 3.41 ran this job with the options its json+ listed: `kb_base` 1000, `rw`
    write, `numjobs` 2, `size` 1m, and `ramp_time` 2. It reads a line up to its
    first `;` or `#`, without the blanks around that, and skips a line that a
    comment starts after blanks. With `bs=4k` added, each clone wrote 1,000,000
    bytes, the size PRISM reads."""
    job = tmp_path / "c.fio"
    job.write_text(
        "[w] # writes\nrw=write ; seq\n\tnumjobs=2 # two\nkb_base=1000;x\n"
        "size=1m # c\nramp_time=2 # warm\n  ; indented comment\n"
    )
    _, sections = read_job(str(job))
    options = {
        "rw": "write",
        "numjobs": "2",
        "kb_base": "1000",
        "size": "1m",
        "ramp_time": "2",
    }
    assert sections == {"w": FioSection(2 * 10**9, options)}
    assert fio_bytes(options["size"], options["kb_base"]) == 1_000_000


def test_job_file_lines_end_only_at_a_newline(tmp_path: Path) -> None:
    """fio 3.41 read `direct=1<CR>rw=write` as one option, `direct`, whose value
    holds the rest (`fio --parse-only --debug=parse`), and left `rw` at its default,
    `read`. So the section is no write-only one that creates its files on open,
    and setup lays them out."""
    job = tmp_path / "cr.fio"
    job.write_text("[w]\nsize=1m\ndirect=1\rrw=write\ncreate_on_open=1\n")
    _, sections = read_job(str(job))
    options = {"size": "1m", "direct": "1\rrw=write", "create_on_open": "1"}
    assert sections == {"w": FioSection(0, options)}
    assert creates_on_open(sections["w"]) is False


def test_job_file_values_keep_the_blanks_after_the_equals(tmp_path: Path) -> None:
    """fio 3.41 hands an option's reader its value with the blanks after the `=`:
    `fio --parse-only --debug=parse` printed `ptr= 1` for `stats = 1`, and
    `filename_format = $jobname.f` named the file that `--create_only=1` laid out
    ` w.f`, so PRISM names that file too."""
    job = tmp_path / "s.fio"
    job.write_text("[w]\nrw=write\nstats = 1\nfilename_format = $jobname.f\n")
    _, sections = read_job(str(job))
    options = {"rw": "write", "stats": " 1", "filename_format": " $jobname.f"}
    assert sections == {"w": FioSection(0, options)}
    assert _section_files(tmp_path, "w", sections["w"]) == [tmp_path.resolve() / " w.f"]


@pytest.mark.parametrize(
    "value",
    [
        "soon",
        " +2",
        " 0x10",
        " 0X10",
        " 5${Z}",
        "$ncpus",
        " 5$ncpus",
        "9223372036854775808",
        "18446744073710",
        pytest.param(" " + "1" * 5000, id="blank-5000-digits"),
        pytest.param("1" * 5000, id="5000-digits"),
        pytest.param("\u0663", id="arabic-indic-digit"),
        pytest.param("\uff13", id="fullwidth-digit"),
    ],
)
def test_ramp_time_prism_cannot_read_refused(tmp_path: Path, value: str) -> None:
    """fio 3.41 refused `ramp_time=soon`, read `ramp_time= +2` as 2 s, `= 0x10` and
    `= 0X10` as 16 s, `= 5${Z}` with Z=0 as 50 s, `=$ncpus` as the host's CPU
    count, and `= 5$ncpus` as 5 followed by that count, in s, refused a number above
    LLONG_MAX, as `9223372036854775808` or 5,000 digits, read `18446744073710` s as
    448,384 us, modulo 2**64, and refused the digit three in Arabic-Indic or
    fullwidth form ("failed parsing") (`fio --parse-only --debug=parse`). PRISM
    reads none of them, so `read_job` refuses each before setup, naming the
    value."""
    job = tmp_path / "r.fio"
    job.write_text(f"[w]\nrw=write\nramp_time={value}\n")
    with pytest.raises(UsageError) as raised:
        read_job(str(job))
    want = f"{job.resolve()}:3 sets ramp_time={value}, which PRISM does not read as "
    want += "a fio time"
    assert (raised.value.kind, raised.value.message) == (ErrorKind.VALIDATION, want)


@pytest.mark.parametrize(
    "job_text",
    [
        pytest.param(
            "[global]\nclat_percentiles=0\nunified_rw_reporting=both\n"
            "[w]\nrw=write\nsize=1M\nclat_percentiles=1\n",
            id="global-overridden",
        ),
        pytest.param("[w]\nstats=0\nstats=1\n", id="stats-overridden"),
        # A flag without a callback keeps the number of its value's first part.
        pytest.param("[w]\nstats=1,0\n", id="stats-comma"),
        pytest.param("[w]\nclat_percentiles=1:0\n", id="clat_percentiles-colon"),
        pytest.param("[w]\ndisable_clat=0-1\n", id="disable_clat-dash"),
        # fio cuts gtod_reduce at a `,` before a `:` or `-`, and a `:` before a
        # `-`, and reads no part after a `,` that ends the value.
        pytest.param("[w]\ngtod_reduce=0:1,0\n", id="gtod_reduce-comma-first"),
        pytest.param("[w]\ngtod_reduce=0-1:0\n", id="gtod_reduce-colon-first"),
        pytest.param("[w]\ngtod_reduce=0-1,\n", id="gtod_reduce-comma-last"),
        pytest.param("[w]\nunified_rw_reporting=0,1\n", id="unified-comma"),
        # fio reads no option text after a `;` or `#`.
        pytest.param("[w]\ngtod_reduce=0 ; 1,1\n", id="gtod_reduce-comment"),
    ],
)
def test_job_file_keeps_what_prism_reads(tmp_path: Path, job_text: str) -> None:
    """A section whose options keep what PRISM reads from fio's json+, as fio
    3.41 ran each with the completion latency histogram and the reads and the
    writes apart, passes `read_job`."""
    job = tmp_path / "ok.fio"
    job.write_text(job_text)
    assert list(read_job(str(job))[1]) == ["w"]


FLAG_WORDS = "and PRISM reads each part of a flag only as 0 or 1"
DOLLAR_WORDS = "which holds a $ that fio may replace before it reads the value"
NAME_WORDS = "whose $ fio may replace before it reads the name"


@pytest.mark.parametrize(
    ("line", "words"),
    [
        pytest.param(
            "direct=2,1",
            f"sets direct=2,1, but fio reads 2 from its part 2,1, {FLAG_WORDS}",
            id="direct-first-part",
        ),
        pytest.param(
            "direct=1,2",
            f"sets direct=1,2, but fio reads 2 from its part 2, {FLAG_WORDS}",
            id="direct-later-part",
        ),
        pytest.param(
            "create_on_open=2,1",
            f"sets create_on_open=2,1, but fio reads 2 from its part 2,1, {FLAG_WORDS}",
            id="create_on_open",
        ),
        pytest.param(
            "stats=2,0",
            f"sets stats=2,0, but fio reads 2 from its part 2,0, {FLAG_WORDS}",
            id="stats",
        ),
        pytest.param(
            "disable_clat=2,0",
            f"sets disable_clat=2,0, but fio reads 2 from its part 2,0, {FLAG_WORDS}",
            id="disable_clat",
        ),
        pytest.param(
            "gtod_reduce=0,2",
            f"sets gtod_reduce=0,2, but fio reads 2 from its part 2, {FLAG_WORDS}",
            id="gtod_reduce",
        ),
        pytest.param(
            "buffered=2,0",
            f"sets buffered=2,0, but fio reads 2 from its part 2,0, {FLAG_WORDS}",
            id="buffered",
        ),
        pytest.param(
            "clat_percentiles=2,1",
            "sets clat_percentiles=2,1, but fio reads 2 from its part 2,1, "
            f"{FLAG_WORDS}",
            id="clat_percentiles",
        ),
        pytest.param(
            "overwrite=2,0",
            f"sets overwrite=2,0, but fio reads 2 from its part 2,0, {FLAG_WORDS}",
            id="overwrite",
        ),
        pytest.param(
            "fsync_on_close=2,0",
            f"sets fsync_on_close=2,0, but fio reads 2 from its part 2,0, {FLAG_WORDS}",
            id="fsync_on_close",
        ),
        pytest.param(
            "direct=-1",
            f"sets direct=-1, but fio reads -1 from its part -1, {FLAG_WORDS}",
            id="negative",
        ),
        pytest.param(
            "direct=x,1",
            f"sets direct=x,1, but fio reads no number from its part x,1, {FLAG_WORDS}",
            id="no-number",
        ),
        pytest.param(
            "time_based=2",
            f"sets time_based=2, but fio reads 2 from its part 2, {FLAG_WORDS}",
            id="set-above-1",
        ),
        pytest.param(
            "direct", "sets direct with no value, but fio needs one", id="bool-alone"
        ),
        pytest.param(
            "clat_percentiles",
            "sets clat_percentiles with no value, but fio needs one",
            id="clat_percentiles-alone",
        ),
        pytest.param(
            "direct=", "sets direct with no value, but fio needs one", id="bool-empty"
        ),
        pytest.param(
            "time_based=",
            "sets time_based with no value, but fio needs one",
            id="set-empty",
        ),
        pytest.param(
            "direct=1${Z}", f"sets direct=1${{Z}}, {DOLLAR_WORDS}", id="flag-variable"
        ),
        pytest.param(
            "direct=$pagesize",
            f"sets direct=$pagesize, {DOLLAR_WORDS}",
            id="flag-keyword",
        ),
        pytest.param(
            "unified_rw_reporting=${U}",
            f"sets unified_rw_reporting=${{U}}, {DOLLAR_WORDS}",
            id="choice-variable",
        ),
        pytest.param(
            "rw=write${}",
            f"sets rw=write${{}}, {DOLLAR_WORDS}",
            id="choice-empty-variable",
        ),
        pytest.param(
            "kb_base=${K}",
            f"sets kb_base=${{K}}, {DOLLAR_WORDS}",
            id="kb_base-variable",
        ),
        pytest.param(
            "fallocate=${F}",
            f"sets fallocate=${{F}}, {DOLLAR_WORDS}",
            id="fallocate-variable",
        ),
        pytest.param(
            "verify=${V}",
            f"sets verify=${{V}}, {DOLLAR_WORDS}",
            id="verify-variable",
        ),
        pytest.param(
            "readwrite=${M}",
            f"sets readwrite=${{M}}, {DOLLAR_WORDS}",
            id="alias-variable",
        ),
        pytest.param(
            "${K}=1", f"names an option ${{K}}, {NAME_WORDS}", id="name-variable"
        ),
        pytest.param(
            "$ncpus=1", f"names an option $ncpus, {NAME_WORDS}", id="name-keyword"
        ),
        pytest.param(
            "di${=}rect=1",
            f"names an option di${{, {NAME_WORDS}",
            id="name-split-variable",
        ),
    ],
)
def test_value_fio_reads_otherwise_refused(
    fake_fio: Path, line: str, words: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """fio 3.41 (`fio --parse-only --debug=parse`) stored nothing from a part above 1
    of a bool option, after `max value out of range`, as for `direct=2,1`,
    `buffered=2,0`, `overwrite=2,0`, and `fsync_on_close=2,0`, which leave each
    option at its default, and the second part of `direct=1,2`, stored -1 from
    `direct=-1` and 2 from `time_based=2`, stored nothing from `direct=x,1`, refused
    `direct` and `clat_percentiles` given alone, `direct=`, and `time_based=`, read
    `direct=1${Z}` with Z=0 as 10 and `direct=$pagesize` as 4096, read
    `unified_rw_reporting=${U}` with U=mixed as `mixed`, `rw=write${}` as `write`,
    `kb_base=${K}` with K=1000 as `1000`, `fallocate=${F}` with F=none as `none`,
    and `readwrite=${M}` with M=write as `rw` `write`, read `${K}=1` with K=direct
    and `di${=}rect=1` as `direct=1`, and refused `$ncpus=1` as a bad option. PRISM
    reads a flag only when each part of its value reads as 0 or 1 and it holds no
    `$`, a choice only when it holds no `$`, and no option whose name holds a `$`,
    so each job exits 2 with `validation`, naming its line as the file spells it,
    before setup lays out a file."""
    job = fake_fio / "bad.fio"
    job.write_text(f"[w]\nrw=write\nsize=1M\n{line}\n")
    assert main(run_fio(fake_fio, str(job))) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    want = f"{job.resolve()}:4 {words}"
    assert (error["kind"], error["message"]) == ("validation", want)
    assert list((fake_fio / "target").iterdir()) == []


def test_flag_given_alone_reads_as_fio_reads_it(tmp_path: Path) -> None:
    """fio 3.41 read `time_based` and `refill_buffers` given alone as 1
    (`fio --parse-only --debug=parse` printed `out=1`)."""
    job = tmp_path / "f.fio"
    job.write_text("[w]\nrw=write\ntime_based\nrefill_buffers\n")
    options = {"rw": "write", "time_based": "1", "refill_buffers": "1"}
    assert read_job(str(job))[1] == {"w": FioSection(0, options)}


@pytest.mark.parametrize(
    ("job_text", "options"),
    [
        pytest.param(
            "[w]\nrw=write\nreadwrite=randread\n", {"rw": "randread"}, id="readwrite"
        ),
        pytest.param("[w]\nreadwrite=randread\nrw=write\n", {"rw": "write"}, id="rw"),
        pytest.param("[w]\nruntime=5\ntimeout=7\n", {"runtime": "7"}, id="timeout"),
        pytest.param("[w]\ntimeout=7\nruntime=5\n", {"runtime": "5"}, id="runtime"),
        pytest.param("[w]\nnrfiles=2\nnr_files=3\n", {"nrfiles": "3"}, id="nr_files"),
        pytest.param("[w]\nbs=4k\nblocksize=8k\n", {"bs": "8k"}, id="blocksize"),
        pytest.param(
            "[global]\nreadwrite=write\n[w]\nrw=read\n",
            {"rw": "read"},
            id="section-over-global",
        ),
    ],
)
def test_option_spelled_last_wins(
    tmp_path: Path, job_text: str, options: dict[str, str]
) -> None:
    """Each value is the one fio 3.41 applied last (`fio --parse-only
    --debug=parse`): fio reads each alias that `fio --cmdhelp` lists as the option
    it names, and applies whichever spelling comes last, a section's after its
    global ones."""
    job = tmp_path / "a.fio"
    job.write_text(job_text)
    assert read_job(str(job))[1] == {"w": FioSection(0, options)}


@pytest.mark.parametrize(
    ("line", "name"),
    [
        pytest.param("log_unix_epoch=0", "log_unix_epoch", id="log_unix_epoch"),
        pytest.param("log_max_value=1", "log_max_value", id="log_max_value"),
    ],
)
def test_refused_alias_named_as_written(tmp_path: Path, line: str, name: str) -> None:
    """`fio --cmdhelp` (fio 3.41) lists `log_unix_epoch` as an alias of
    `log_alternate_epoch` and `log_max_value` as an alias of `log_window_value`,
    both of which PRISM refuses, naming the spelling of the file."""
    job = tmp_path / "e.fio"
    job.write_text(f"[w]\nrw=write\n{line}\n")
    with pytest.raises(UsageError) as raised:
        read_job(str(job))
    want = f"{job.resolve()}:3 sets {name}, but PRISM sets fio's bandwidth "
    want += "log for the per-second buckets and start lag"
    assert (raised.value.kind, raised.value.message) == (ErrorKind.VALIDATION, want)


def test_log_column_after_the_values_prism_reads_is_kept(tmp_path: Path) -> None:
    """Under `log_offset=1`, fio 3.41 wrote each bandwidth log line with one more
    column, the offset, after the block size (measured). PRISM reads only the time,
    value, and direction, the first three columns, so `read_job` keeps the option."""
    job = tmp_path / "a.fio"
    job.write_text("[w]\nrw=write\nlog_offset=1\n")
    assert read_job(str(job))[1] == {
        "w": FioSection(0, {"rw": "write", "log_offset": "1"})
    }


def test_alias_spelled_last_sets_the_layout(
    fake_fio: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fio 3.41 read this section's `rw` as `randread` (`fio --showcmd`), so it is
    no write-only section that creates its files on open, and setup asks fio to lay
    them out. fio 3.41 laid out no file for it under `create_on_open=1` (measured
    with `--create_only=1`), and the stand-in lays out none either, so setup then
    refuses the section, before its timed phase."""
    job = fake_fio / "a.fio"
    job.write_text(
        "[w]\nrw=write\nreadwrite=randread\nsize=64m\nnrfiles=2\ncreate_on_open=1\n"
    )
    [section] = read_job(str(job))[1].values()
    options = {"rw": "randread", "size": "64m", "nrfiles": "2", "create_on_open": "1"}
    assert (section.options, creates_on_open(section)) == (options, False)
    asked: list[tuple[str, ...]] = []
    run = FioJob._run

    def spy(fio: FioJob, *args: str, report_after_ns: int | None = None) -> Any:
        asked.append(args)
        return run(fio, *args, report_after_ns=report_after_ns)

    monkeypatch.setattr(FioJob, "_run", spy)
    ctx = RunContext(
        RankContext.resolve({}),
        LocalComm(),
        FakeClock(),
        lambda ns: None,
        fake_fio / "target",
        "r",
    )
    with pytest.raises(UsageError, match="PRISM cannot name the files it reads"):
        FioJob().setup(ctx, FioParams(job=str(job)))
    rank_dir = fake_fio / "target" / "prism-fio-r" / "r0"
    layout = ("--section=w", f"--directory={rank_dir}", "--create_only=1", str(job))
    assert asked[1:] == [layout]


@pytest.mark.parametrize(
    "job_text",
    [
        pytest.param("[w]\ngtod_reduce=1\ngtod_reduce=0\n", id="section"),
        pytest.param("[global]\ngtod_reduce=1\n[w]\ngtod_reduce=0\n", id="global"),
        pytest.param(
            "[global]\ngtod_reduce=1\n[global-more]\ngtod_reduce=0\n[w]\n",
            id="later-global",
        ),
    ],
)
def test_gtod_reduce_holds_over_a_later_zero(
    fake_fio: Path, job_text: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """fio turns the completion latency histogram off for a nonzero gtod_reduce
    and keeps it off through a later gtod_reduce=0 of the section or of a global
    section, so the job exits 2 with `validation`, naming the value that turned
    it off, before setup lays out a file."""
    job = fake_fio / "bad.fio"
    job.write_text(job_text.replace("[w]\n", "[w]\nrw=write\nsize=1M\n"))
    assert main(run_fio(fake_fio, str(job))) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    want = f"{job.resolve()} section w sets gtod_reduce=1, but {CLAT_WORDS}"
    assert (error["kind"], error["message"]) == ("validation", want)
    assert list((fake_fio / "target").iterdir()) == []


@pytest.mark.parametrize(
    ("value", "number"),
    [
        ("0", 0),
        ("1", 1),
        ("00", 0),
        ("0x0", 0),
        ("0X1", 1),
        ("0XaB", 171),
        ("0_0", 0),
        ("1_0", 1),
        ("0abc", 0),
        ("1abc", 1),
        ("+1", 1),
        ("-1", -1),
        ("10x", 16),
        ("a0x1", 160),
        ("0xg", 0),
        ("00x1", 0),
        ("4294967297", 1),
        ("4294967296", 0),
        ("2147483648", -2147483648),
        ("18446744073709551616", -1),
        ("-4294967297", -1),
        pytest.param("0" * 30 + "1", 1, id="leading-zeros"),
        pytest.param("1" + "0" * 20, -1, id="21-digits"),
        pytest.param("1" + "0" * 4999, -1, id="5000-digits"),
        ("abc", None),
        ("x0", None),
        (".5", None),
        ("${X}", None),
        pytest.param(" 1", 1, id="blank"),
        pytest.param("\t1", 1, id="tab"),
        pytest.param(" 0x1", 1, id="blank-hex"),
        pytest.param(" -1", -1, id="blank-sign"),
        pytest.param("+ 1", None, id="sign-blank"),
        pytest.param(" ", None, id="blank-alone"),
        pytest.param("", None, id="empty"),
    ],
)
def test_fio_flag_reads_the_number_fio_reads(value: str, number: int | None) -> None:
    """Each number is what fio 3.41 parsed from `time_based=<value>`, as
    `fio --parse-only --debug=parse` printed it for the value's first part, or None
    where fio refused it."""
    assert fio_flag(value) == number


@pytest.mark.parametrize(
    ("value", "kb_base", "nbytes"),
    [
        ("8k", "1024", 8192),
        ("8kb", "1000", 8000),
        ("8ki", "1024", 8192),
        ("8KI", "1024", 8192),
        ("8ki", "1000", 8000),
        ("8mi", "1024", 8 * 2**20),
        ("8kib", "1024", 8000),
        ("8KIB", "1024", 8000),
        ("8KiB", "1000", 8192),
        ("8k", "1000,x", 8000),
        ("8k", "1000:1", 8000),
        ("8k", "1024,1000", 8192),
    ],
)
def test_fio_bytes_reads_sizes_as_fio_does(
    value: str, kb_base: str, nbytes: int
) -> None:
    """Each count is the io_bytes of fio 3.41's json+ for a write job with
    `size=<value>`, `kb_base=<kb_base>`, and `bs=8`: a unit swaps its base only
    when `ib` follows the prefix, and fio reads `kb_base` up to its first `,` or
    `:`."""
    assert fio_bytes(value, kb_base) == nbytes


@pytest.mark.parametrize(
    ("job_text", "nbytes"),
    [
        pytest.param("[global]\nsize=1m\n[w]\nkb_base=1000\n", 2**20, id="later"),
        pytest.param(
            "[global]\nkb_base=1000\nsize=1m\n[w]\nkb_base=1024\n",
            10**6,
            id="later-back",
        ),
        pytest.param(
            "[global]\nsize=1m\n[global2]\nkb_base=1000\n[w]\n",
            2**20,
            id="later-global",
        ),
        pytest.param(
            "[global]\nsize=1m\nkb_base=1000\n[global2]\nkb_base=1024\n[w]\n",
            10**6,
            id="later-global-back",
        ),
        pytest.param(
            "[global]\nfilesize=1m\n[w]\nkb_base=1000\n", 2**20, id="later-filesize"
        ),
        pytest.param("[w]\nsize=1m\nkb_base=1000\n", 10**6, id="same-section"),
        pytest.param("[global]\nkb_base=1000\n[w]\nsize=1m\n", 10**6, id="global"),
        pytest.param(
            "[global]\nkb_base=1000\n[w]\nkb_base=1024\nsize=1m\n",
            2**20,
            id="own-over-global",
        ),
        pytest.param(
            "[global]\nsize=1m\n[w]\nsize=2m\nkb_base=1000\n",
            2 * 10**6,
            id="own-size",
        ),
        pytest.param(
            "[global]\nsize=16384p\n[w]\nkb_base=1000\n", None, id="later-overflow"
        ),
        pytest.param(
            "[global]\nkb_base=1000\nsize=16384PiB\n[w]\nkb_base=1024\n",
            None,
            id="later-back-overflow",
        ),
        pytest.param(
            "[global]\nsize=16384p\n[global2]\nkb_base=1000\n[w]\n",
            None,
            id="later-global-overflow",
        ),
        pytest.param(
            "[global]\nsize=1m\nfilesize=1m-2m\n[w]\nkb_base=1000\n",
            None,
            id="later-filesize-range",
        ),
        pytest.param(
            "[global]\nsize=18014398509481983k\n[w]\n",
            18446744073709550592,
            id="later-same-kb_base",
        ),
    ],
)
def test_population_reads_each_size_with_the_kb_base_fio_does(
    tmp_path: Path, job_text: str, nbytes: int | None
) -> None:
    """Each count is the size of the file that `fio --create_only=1` (fio 3.41)
    laid out for section `w`: fio reads a size with the kb_base of the section
    whose line sets it, that section's own wherever it stands in the section, else
    the one of the global sections before it, and a later section keeps the bytes
    it read. fio kept the global `size=16384p` under kb_base 1024, and
    `16384PiB` under 1000, 2**64 bytes, modulo 2**64 as 0
    (`fio --parse-only --debug=parse`), and laid out no file for `w`, so PRISM reads
    no size from them. fio laid out 1,196,032 bytes for the global
    `filesize=1m-2m`, a size it drew from the range, and PRISM reads no size from a
    range. For the global `size=18014398509481983k` the count is the size that
    `--debug=parse` printed."""
    job = tmp_path / "k.fio"
    job.write_text(job_text.replace("[w]\n", "[w]\nrw=read\n"))
    assert rank_population(str(job)) == nbytes


@pytest.mark.parametrize(
    ("value", "nbytes"),
    [
        ("9223372036854775807", 9223372036854775807),
        ("18014398509481983k", 18446744073709550592),
        ("9223372036854775808", None),
        ("18014398509481984k", None),
        ("8388607p", None),
        pytest.param("1" * 5000, None, id="5000-digits"),
    ],
)
def test_fio_bytes_reads_no_size_fio_cannot_hold(
    value: str, nbytes: int | None
) -> None:
    """`fio --parse-only --debug=parse` (fio 3.41) printed each count here as the
    size it read from `size=<value>`, refused a count above LLONG_MAX, and kept a
    size of 2**64 bytes or more modulo 2**64, as 0 for `18014398509481984k` and
    18445618173802708992 for `8388607p`, so PRISM reads no size from those."""
    assert fio_bytes(value) == nbytes


def test_fio_bytes_leaves_a_size_after_a_blank_unread() -> None:
    """fio 3.41 read `size = 1m` in a job file as 1 byte, which it then refused as
    smaller than `bs`, so PRISM reads no size from a value that a blank leads."""
    assert (fio_bytes(" 1m"), fio_bytes("1m")) == (None, 2**20)


@pytest.mark.parametrize(
    ("value", "ascii", "nbytes"),
    [
        pytest.param("\u0663m", "3m", 3 * 2**20, id="arabic-indic-digit"),
        pytest.param("\uff13m", "3m", 3 * 2**20, id="fullwidth-digit"),
        pytest.param("1\u212a", "1K", 2**10, id="kelvin-sign"),
    ],
)
def test_fio_bytes_reads_ascii_digits_and_units_alone(
    value: str, ascii: str, nbytes: int
) -> None:
    """fio 3.41 refused `size=<value>` with the digit three in Arabic-Indic or
    fullwidth form ("failed parsing"), and read `size=1<KELVIN SIGN>` as 1 byte
    (`fio --parse-only --debug=parse`), since it reads ASCII digits and unit letters
    alone. PRISM reads no size from them and reads their ASCII forms."""
    assert (fio_bytes(value), fio_bytes(ascii)) == (None, nbytes)


@pytest.mark.parametrize(
    ("value", "count"),
    [
        ("2", 2),
        ("0x2", 2),
        ("0X2", 2),
        ("0xff", 255),
        ("+2", 2),
        ("+0x2", 2),
        ("0xFFFFFFFF", 4294967295),
        ("4294967295", 4294967295),
        pytest.param("0" * 30 + "2", 2, id="leading-zeros"),
        pytest.param("0x" + "0" * 30 + "2", 2, id="hex-leading-zeros"),
        pytest.param(" 2", 2, id="blank"),
        pytest.param(" 0x2", 2, id="blank-hex"),
        pytest.param("\t0x2", 2, id="tab-hex"),
        ("0_2", None),
        ("-1", None),
        ("2k", None),
        ("0x", None),
        ("4294967297", None),
        ("0x100000000", None),
        ("99999999999999999999", None),
        pytest.param("1" * 5000, None, id="5000-digits"),
        pytest.param("\u0663", None, id="arabic-indic-digit"),
        pytest.param("\uff13", None, id="fullwidth-digit"),
    ],
)
def test_fio_count_reads_the_count_fio_reads(value: str, count: int | None) -> None:
    """Each count is the `numjobs` that `fio --parse-only --debug=parse` (fio 3.41)
    printed for the value, which a job file's `numjobs = 0x2` hands fio with its
    blank. PRISM reads no count from a value that fio reads otherwise or refuses:
    fio read `0_2` and `0x` as 0, `-1` as 18446744073709551615, and `2k` as 2048,
    kept a count in 32 bits, as it laid out one file for `numjobs=4294967297`
    (`--create_only=1`), and refused `99999999999999999999`, above LLONG_MAX, and
    the digit three in Arabic-Indic and in fullwidth form ("failed parsing")."""
    assert fio_count(value) == count


COUNT_WORDS = "which PRISM does not read as a fio count"


@pytest.mark.parametrize(
    ("line", "words"),
    [
        pytest.param(
            "numjobs=99999999999999999999",
            f"sets numjobs=99999999999999999999, {COUNT_WORDS}",
            id="above-llong-max",
        ),
        pytest.param(
            "nrfiles=4294967297", f"sets nrfiles=4294967297, {COUNT_WORDS}", id="wraps"
        ),
        pytest.param("numjobs=-1", f"sets numjobs=-1, {COUNT_WORDS}", id="negative"),
        pytest.param("nr_files=2k", f"sets nr_files=2k, {COUNT_WORDS}", id="unit"),
        pytest.param(
            "numjobs=\u0663", f"sets numjobs=\u0663, {COUNT_WORDS}", id="other-digit"
        ),
        pytest.param(
            "numjobs=${N}", f"sets numjobs=${{N}}, {DOLLAR_WORDS}", id="variable"
        ),
        pytest.param(
            "numjobs", "sets numjobs with no value, but fio needs one", id="alone"
        ),
    ],
)
def test_count_fio_reads_otherwise_refused(
    tmp_path: Path, line: str, words: str
) -> None:
    """fio 3.41 reads each of these counts otherwise than as the whole number
    `fio_count` reads, or refuses it, as `test_fio_count_reads_the_count_fio_reads`
    gives, replaced `${N}` before it read the value, and refused `numjobs` given
    alone ("requires an argument"). So `read_job` refuses each, naming the line,
    before setup or `rank_population` names a file."""
    job = tmp_path / "n.fio"
    job.write_text(f"[w]\nrw=read\nsize=1m\n{line}\n")
    want = f"{job.resolve()}:4 {words}"
    for read in (read_job, rank_population):
        with pytest.raises(UsageError) as raised:
            read(str(job))
        assert (raised.value.kind, raised.value.message) == (
            ErrorKind.VALIDATION,
            want,
        )


@pytest.mark.parametrize(
    ("job_text", "words"),
    [
        pytest.param(
            "[w]\nnumjobs=0\n",
            "sets numjobs=0, but fio runs 1 to 4088 clones of a section",
            id="no-clone",
        ),
        pytest.param(
            "[w]\nnumjobs=4089\n",
            "sets numjobs=4089, but fio runs 1 to 4088 clones of a section",
            id="clones",
        ),
        pytest.param(
            "[global]\nnumjobs=0x1000\n[w]\n",
            "sets numjobs=0x1000, but fio runs 1 to 4088 clones of a section",
            id="global-clones",
        ),
        pytest.param(
            "[w]\nnrfiles=300000\n",
            "names 300,000 files, numjobs 1 times nrfiles 300000, but fio cannot "
            "hold 300,000 files in one run",
            id="files",
        ),
        pytest.param(
            "[global]\nnrfiles=74\n[w]\nnumjobs=4088\n",
            "names 302,512 files, numjobs 4088 times nrfiles 74, but fio cannot hold "
            "300,000 files in one run",
            id="clones-of-files",
        ),
    ],
)
def test_section_fio_cannot_run_refused(
    tmp_path: Path, job_text: str, words: str
) -> None:
    """fio 3.41 refused numjobs=0 and numjobs=4089 (`maximum number of jobs
    reached`), and aborted on 300,000 files of one clone and on 4,088 clones of 74
    files (`alloc_new_file: Assertion`) in `--create_only=1` runs. So `read_job`
    refuses each section, its own options over the global ones, before setup or
    `rank_population` names its files."""
    job = tmp_path / "n.fio"
    job.write_text(job_text.replace("[w]\n", "[w]\nrw=read\nsize=1m\n"))
    want = f"{job.resolve()} section w {words}"
    for read in (read_job, rank_population):
        with pytest.raises(UsageError) as raised:
            read(str(job))
        assert (raised.value.kind, raised.value.message) == (
            ErrorKind.VALIDATION,
            want,
        )


def test_section_fio_runs_passes(tmp_path: Path) -> None:
    """fio 3.41 laid out the files of 4,088 clones and held 4,088 clones of 70
    files each (`--create_only=1`), so `read_job` passes both sections."""
    job = tmp_path / "n.fio"
    job.write_text(
        "[a]\nrw=read\nnumjobs=4088\n[b]\nrw=read\nnumjobs=4088\nnrfiles=70\n"
    )
    assert read_job(str(job))[1] == {
        "a": FioSection(0, {"rw": "read", "numjobs": "4088"}),
        "b": FioSection(0, {"rw": "read", "numjobs": "4088", "nrfiles": "70"}),
    }


def test_verify_section_refused(
    fake_fio: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each phase keeps its raw doc under its section's name, and the verify stage
    keeps its own under `verify`, so `prism run` and `prism plan validate` both
    refuse a section of that name."""
    job = fake_fio / "v.fio"
    job.write_text("[global]\nsize=1M\nrw=write\n[verify]\n")
    plan = fake_fio / "plan.yaml"
    plan.write_text(
        json.dumps(
            {
                "schema": "prism.plan/v1",
                "name": "v",
                "intent": "v",
                "targets": {"a": str(fake_fio / "target")},
                "jobs": [
                    {
                        "name": "v",
                        "scenario": "fio.job",
                        "target": "a",
                        "ranks": 1,
                        "params": {"job": str(job)},
                    }
                ],
            }
        )
    )
    error: dict[str, Any] = {
        "kind": "validation",
        "message": f"{job.resolve()}:4 names a section verify, but PRISM keeps the "
        "verify stage's raw doc under that name",
        "rank": None,
        "details": [],
    }
    assert main(run_fio(fake_fio, str(job))) == 2
    assert json.loads(capsys.readouterr().out) == {"error": error}
    assert main(["plan", "validate", str(plan), "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {"error": error}
    assert list((fake_fio / "target").iterdir()) == []


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("seq read", id="space"),
        pytest.param("a/../../../../x", id="traversal"),
    ],
)
def test_section_name_outside_the_rule_is_refused_before_any_file(
    fake_fio: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    """A section name that would give its raw doc a path that rank 0 must not
    write, such as `r0-a/../../../../x.json` outside `--out`, makes `prism run`
    and `prism plan validate` refuse the job before any file is written."""
    monkeypatch.setenv("FAKE_FIO_DOC", str(GOLDEN / "write_2jobs.json"))
    job = fake_fio / "x.fio"
    job.write_text(f"[global]\nsize=1M\nrw=write\nfilename_format=w.0.0\n[{name}]\n")
    target = fake_fio / "target"
    out = fake_fio / "a" / "b" / "out"
    guard_side_file_writes(out, monkeypatch)
    code = main(
        [
            "run",
            "fio.job",
            "--target",
            str(target),
            "--set",
            f"job={job}",
            "--out",
            str(out),
            "--json",
        ]
    )
    assert sorted(
        str(p.relative_to(fake_fio)) for p in fake_fio.rglob("*") if p.is_file()
    ) == ["bin/fio", "x.fio"]
    expected: dict[str, Any] = {
        "error": {
            "kind": "validation",
            "message": _section_rule_message(job, 5, name),
            "rank": None,
            "details": [],
        }
    }
    assert code == 2
    assert json.loads(capsys.readouterr().out) == expected

    plan = fake_fio / "plan.yaml"
    plan.write_text(
        json.dumps(
            {
                "schema": "prism.plan/v1",
                "name": "x",
                "intent": "x",
                "targets": {"a": str(target)},
                "jobs": [
                    {
                        "name": "x",
                        "scenario": "fio.job",
                        "target": "a",
                        "ranks": 1,
                        "params": {"job": str(job)},
                    }
                ],
            }
        )
    )
    assert main(["plan", "validate", str(plan), "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == expected


@pytest.mark.parametrize(
    ("value", "ramp_ns"),
    [
        ("3", 3 * 10**9),
        ("250ms", 250 * 10**6),
        ("40USEC", 40_000),
        ("2m", 120 * 10**9),
        ("1h", 3600 * 10**9),
        ("1d", 86400 * 10**9),
        ("5s", 5 * 10**9),
        ("7us", 7000),
        ("2usec", 2000),
        ("3msec", 3 * 10**6),
        pytest.param(" 500ms", 500 * 10**9, id="blank-ms"),
        pytest.param(" 1m", 10**9, id="blank-m"),
        pytest.param(" 30s", 30 * 10**9, id="blank-s"),
        pytest.param("\t2", 2 * 10**9, id="tab"),
        pytest.param(" 2-3", 2 * 10**9, id="blank-dash"),
        pytest.param("18446744073709", 18446744073709 * 10**9, id="largest-seconds"),
        pytest.param("0" * 28 + "5", 5 * 10**9, id="leading-zeros"),
    ],
)
def test_ramp_time_units(tmp_path: Path, value: str, ramp_ns: int) -> None:
    """Each ramp is the one `fio --parse-only --debug=parse` (fio 3.41) printed for
    the value. fio reads a value that a blank leads by the digits after the blank,
    in seconds, without its unit."""
    job = tmp_path / "ramp.fio"
    job.write_text(f"[w]\nrw=write\nramp_time={value}\n")
    _, sections = read_job(str(job))
    assert sections["w"].ramp_ns == ramp_ns


def test_job_file_of_global_sections_alone_refused(tmp_path: Path) -> None:
    """A job file whose sections are all global has no section to run as a phase,
    so `read_job` refuses it."""
    job = tmp_path / "g.fio"
    job.write_text("[global]\nrw=write\n[global-more]\nsize=1m\n")
    with pytest.raises(UsageError) as raised:
        read_job(str(job))
    want = f"{job.resolve()} has no job section to run"
    assert (raised.value.kind, raised.value.message) == (ErrorKind.VALIDATION, want)


def test_sections_named_global_prefix_are_global(tmp_path: Path) -> None:
    """fio reads every section whose name starts with `global` as global options
    for the sections after it (fio 3.27 init.c `__parse_jobs_ini`)."""
    job = tmp_path / "globals.fio"
    job.write_text(
        "[global]\nbs=1M\n[global-io]\ndirect=1\nramp_time=2\n[w]\nrw=write\n"
    )
    _, sections = read_job(str(job))
    assert sections == {
        "w": FioSection(
            2 * 10**9, {"bs": "1M", "direct": "1", "ramp_time": "2", "rw": "write"}
        )
    }


def test_default_job_outsizes_storage_caches() -> None:
    """The default job is `fast`, 32 files of 8 GiB per rank, not `tiny`, whose
    8 MiB files fit a storage server's DRAM cache."""
    _, sections = read_job(FioParams().job)
    sizes = {
        name: (int(s.options["numjobs"]), fio_bytes(s.options["size"]))
        for name, s in sections.items()
    }
    assert sizes == {
        "read-throughput": (32, 8 * 2**30),
        "write-throughput": (32, 8 * 2**30),
    }


@pytest.mark.parametrize(("job", "sections"), [("fast", 2), ("full", 5)])
def test_packaged_jobs_run_300_s_after_a_30_s_ramp(job: str, sections: int) -> None:
    _, parsed = read_job(job)
    timing = {
        (s.options["time_based"], s.options["runtime"], s.ramp_ns)
        for s in parsed.values()
    }
    assert (len(parsed), timing) == (sections, {("1", "300", 30 * 10**9)})


@pytest.mark.parametrize(
    ("job", "expected"),
    [
        (
            "full",
            [
                "read-throughput",
                "write-throughput",
                "read-iops",
                "write-iops",
                "read-and-write-80",
            ],
        ),
        ("fast", ["read-throughput", "write-throughput"]),
        (
            "tiny",
            [
                "read-throughput",
                "write-throughput",
                "read-iops",
                "write-iops",
                "read-and-write-80",
            ],
        ),
        ("selfcheck-write.fio", ["seq-write"]),
        ("selfcheck-read.fio", ["seq-read"]),
    ],
)
def test_packaged_jobs_name_their_sections_as_side_file_names(
    fio_jobs: Path, job: str, expected: list[str]
) -> None:
    """Every packaged job file names its sections as side file names, in file
    order."""
    job_arg = str(fio_jobs / job) if job.endswith(".fio") else job
    _, sections = read_job(job_arg)
    assert list(sections) == expected


THREE_LINES = "1000, 1, 1, 0, 0\n2000, 1, 1, 0, 0\n3000, 1, 1, 0, 0\n"


@pytest.mark.parametrize(
    ("log", "runtime_ms", "expected"),
    [
        # The fit lines agree within their jitter, the least late fixes the grid,
        # and a last line a few ms early on it still closes its second.
        pytest.param(
            "1001, 1, 1, 4096, 0\n2003, 1, 1, 4096, 0\n3000, 1, 1, 4096, 0\n",
            3500,
            FioLog(1, [1024, 1024, 1024]),
            id="jitter",
        ),
        # A fit line 5 ms late agrees with the first, and a last line 150 ms late
        # keeps its second.
        pytest.param(
            "1000, 1, 1, 0, 0\n2005, 2, 1, 0, 0\n3150, 4, 1, 0, 0\n",
            3500,
            FioLog(0, [1024, 2048, 4096]),
            id="late-later-lines",
        ),
        # Lines 600 and 615 ms late agree neither with the on-time lines nor with
        # each other, so the on-time lines fix the grid, and each keeps its second.
        pytest.param(
            "".join(f"{s}, 1, 1, 0, 0\n" for s in (1000, 2000, 3600, 4615, 5000, 6000)),
            6500,
            FioLog(0, [1024] * 6),
            id="lines-600-and-615-late",
        ),
        # fio logs no line for a second without IO, as with thinktime=2000ms.
        pytest.param(
            "1000, 4, 1, 0, 0\n3000, 4, 1, 0, 0\n4000, 4, 1, 0, 0\n",
            6000,
            FioLog(0, [4096, 0, 4096, 4096, 0]),
            id="seconds-without-io",
        ),
        # A last line in the second of the line before it closed a partial window,
        # and it does not move the grid.
        pytest.param(
            "999, 1, 1, 4096, 0\n1999, 2, 1, 4096, 0\n2600, 9, 1, 4096, 0\n",
            2600,
            FioLog(-1, [1024, 2048]),
            id="partial-window-dropped",
        ),
        # The window that closes as the clone ends counts only when fio logged it.
        pytest.param(THREE_LINES, 3000, FioLog(0, [1024] * 3), id="final-logged"),
        pytest.param(THREE_LINES, 4000, FioLog(0, [1024] * 3), id="final-missed"),
        # A window without a line that closed 150 ms before the clone ended moved
        # nothing; one that closed 50 ms before is the final window, left out.
        pytest.param(
            THREE_LINES, 4150, FioLog(0, [1024] * 3 + [0]), id="closed-before-end"
        ),
        pytest.param(THREE_LINES, 4050, FioLog(0, [1024] * 3), id="closed-at-end"),
        # A mixed job interleaves its read (0) and write (1) lines in one file.
        pytest.param(
            "1000, 1, 0, 4096, 0\n1000, 2, 1, 4096, 0\n"
            "2000, 3, 0, 4096, 0\n2000, 4, 1, 4096, 0\n"
            "3000, 5, 0, 4096, 0\n3000, 6, 1, 4096, 0\n",
            3500,
            FioLog(0, [3072, 7168, 11264]),
            id="two-directions",
        ),
        # Two of four fit lines agree, 1400 and 2400, which is half and not more, so
        # a late pair cannot set the grid.
        pytest.param(
            "".join(f"{s}, 1, 1, 0, 0\n" for s in (1400, 2400, 3700, 4900, 6000)),
            6000,
            Unplaced.NO_GRID,
            id="no-majority",
        ),
        # Stamps 1000 and 2008 agree on one grid, and 2008 and 3016 on another, so
        # the lines cannot tell which grid is true.
        pytest.param(
            "".join(f"{s}, 1, 1, 0, 0\n" for s in (1000, 2008, 3016, 4016)),
            4000,
            Unplaced.NO_GRID,
            id="tied-grids",
        ),
        # Two fit lines 15 ms apart do not agree, and either one could be late.
        pytest.param(
            "1000, 1, 1, 0, 0\n2015, 1, 1, 0, 0\n3015, 1, 1, 0, 0\n",
            3500,
            Unplaced.FEW_STAMPS,
            id="lines-15-apart",
        ),
        # The lines agree on a grid where the line at 3500 shares a second with the
        # line before it, stamped early, which fio never does.
        pytest.param(
            "".join(f"{s}, 1, 1, 0, 0\n" for s in (1000, 2000, 3000, 3500, 5000, 6000)),
            6000,
            Unplaced.OUT_OF_ORDER,
            id="fit-line-early",
        ),
        # A line 950 ms late agrees with no other line, so the on-time lines fix
        # the grid, and it keeps its second: as the first line, as a middle line,
        # and as the fit line before a last line stamped 1 ms late.
        pytest.param(
            "".join(f"{s}, 1, 1, 0, 0\n" for s in (1950, 2000, 3000, 4000)),
            4000,
            FioLog(0, [1024] * 4),
            id="first-line-950-late",
        ),
        pytest.param(
            "".join(f"{s}, 1, 1, 0, 0\n" for s in (1000, 2000, 3950, 4000, 5000, 6000)),
            6000,
            FioLog(0, [1024] * 6),
            id="middle-line-950-late",
        ),
        pytest.param(
            "".join(
                f"{s}, 1, 1, 0, 0\n" for s in (*range(1000, 9000, 1000), 9950, 10001)
            ),
            10000,
            FioLog(0, [1024] * 10),
            id="late-line-before-last",
        ),
        # A line 750 ms late against three on time: the on-time grid has three
        # agreeing lines against one, so it wins.
        pytest.param(
            "".join(f"{s}, 1, 1, 0, 0\n" for s in (1000, 2000, 3000, 4750, 5000)),
            5000,
            FioLog(0, [1024] * 5),
            id="late-line-outvoted",
        ),
        # A line stamped 995 ms late is on time for a grid 5 ms earlier, along with
        # every on-time line, which moves the grid by that much.
        pytest.param(
            "".join(
                f"{s}, 1, 1, 0, 0\n" for s in (*range(1000, 9000, 1000), 9995, 10001)
            ),
            10000,
            FioLog(-5, [1024] * 8 + [0, 1024]),
            id="line-995-late-before-last",
        ),
        # Three lines 11 ms late after one on time agree on a grid with its origin
        # 989 ms early, where the on-time line falls a second early and leaves second
        # 1 without a line. Either grid could be true, so the log cannot place the
        # clone.
        pytest.param(
            "".join(f"{s}, 1, 1, 0, 0\n" for s in (1000, 2011, 3011, 4011, 5000)),
            5000,
            Unplaced.SKIPPED_SECOND,
            id="late-majority-after-on-time",
        ),
        # The same with the on-time line a read and the late lines writes. The first
        # write skips a second after the on-time fit read, of the other direction,
        # and the last read between them does not count.
        pytest.param(
            "1000, 1, 0, 0, 0\n1900, 1, 0, 0, 0\n"
            + "".join(f"{s}, 1, 1, 0, 0\n" for s in (2011, 3011, 4011, 5000)),
            5000,
            Unplaced.SKIPPED_SECOND,
            id="late-majority-other-direction",
        ),
        # Three lines 30 ms late, a second without IO, then two on-time lines and a
        # last line that closes a partial window. The late grid has the majority and
        # skips no second, but the on-time lines agree on a grid of their own, so the
        # log cannot place the clone: in one direction, and as late writes followed
        # by on-time reads.
        pytest.param(
            "".join(f"{s}, 1, 1, 0, 0\n" for s in (1030, 2030, 3030, 5000, 6000, 6900)),
            6900,
            Unplaced.SECOND_GRID,
            id="late-majority-then-on-time-pair",
        ),
        pytest.param(
            "".join(f"{s}, 1, 1, 0, 0\n" for s in range(1011, 6000, 1000))
            + "6000, 1, 0, 0, 0\n7000, 1, 0, 0, 0\n7900, 1, 0, 0, 0\n",
            7900,
            Unplaced.SECOND_GRID,
            id="late-writes-then-on-time-reads",
        ),
        # Two lines 250 ms late, a second without IO, then one on-time fit line.
        # The late grid has the majority and skips no second, and the lone on-time
        # line pairs with no other, so the clone is placed 250 ms late. The on-time
        # line and the last line each land a second early, which hides the second
        # without IO.
        pytest.param(
            "".join(f"{s}, 1, 1, 0, 0\n" for s in (1250, 2250, 4000, 5001)),
            5000,
            FioLog(250, [1024] * 4),
            id="late-majority-then-on-time-line",
        ),
        # Fewer than two agreeing fit stamps cannot fix a grid, so the log cannot
        # place the clone: one line, the last of its direction; one line per
        # direction, where the write may close a window 100 ms early; a first line
        # that may be 600 ms late before a last line that may close a partial
        # window; a first line 110 ms late and the one on-time fit line after it;
        # and the read and write lines of one sample, which share a stamp.
        pytest.param("1000, 1, 1, 0, 0\n", 2000, Unplaced.FEW_STAMPS, id="one-line"),
        pytest.param(
            "1000, 1, 0, 4096, 0\n1900, 1, 1, 4096, 0\n",
            2000,
            Unplaced.FEW_STAMPS,
            id="no-fit-line",
        ),
        pytest.param(
            "1600, 1, 1, 0, 0\n2000, 1, 1, 0, 0\n",
            2500,
            Unplaced.FEW_STAMPS,
            id="one-fit-line",
        ),
        pytest.param(
            "1110, 1, 1, 0, 0\n2000, 2, 1, 0, 0\n3000, 4, 1, 0, 0\n",
            3500,
            Unplaced.FEW_STAMPS,
            id="late-first-line",
        ),
        pytest.param(
            "1600, 1, 0, 4096, 0\n1600, 2, 1, 4096, 0\n"
            "2600, 3, 0, 4096, 0\n2600, 4, 1, 4096, 0\n",
            3000,
            Unplaced.FEW_STAMPS,
            id="one-fit-stamp",
        ),
        pytest.param("", 2000, Unplaced.FEW_STAMPS, id="empty"),
        pytest.param(None, 2000, Unplaced.NO_LOG, id="missing"),
    ],
)
def test_parse_bw_log(
    tmp_path: Path, log: str | None, runtime_ms: int, expected: FioLog | Unplaced
) -> None:
    path = tmp_path / "bw_bw.1.log"
    if log is not None:
        path.write_text(log)
    assert parse_bw_log(path, runtime_ms, None) == expected


LINES_2_TO_4 = (2000, 3000, 4000)


@pytest.mark.parametrize(
    ("stamps", "start_ms", "expected"),
    [
        # Lines close at 2,000 to 4,000 ms. With a start at 1,000 ms they are on time
        # from it. With one at 0 ms the clone had no IO in its first second, which
        # stays in its seconds. With one at 750 ms its lines fall 250 ms past its
        # whole seconds, and with one at 1,001 ms its first line comes 999 ms after
        # it, as early as fio logs one.
        pytest.param(LINES_2_TO_4, 1000, FioLog(1000, [1024] * 3), id="with-clone"),
        pytest.param(LINES_2_TO_4, 0, FioLog(0, [0] + [1024] * 3), id="idle-first"),
        pytest.param(LINES_2_TO_4, 750, FioLog(1000, [1024] * 3), id="250-past"),
        pytest.param(LINES_2_TO_4, 1001, FioLog(1001, [1024] * 3), id="1-early"),
        # A fit line 998 ms or 0 ms after the start comes before fio logs one.
        pytest.param(LINES_2_TO_4, 1002, Unplaced.BEFORE_JOB_START, id="2-early"),
        pytest.param(LINES_2_TO_4, 2000, Unplaced.BEFORE_JOB_START, id="1-s-early"),
        # Fit lines that drift 12 ms agree on no grid, and a start places them, each
        # in its own second.
        pytest.param((2000, 3012, 4020), None, Unplaced.FEW_STAMPS, id="drift"),
        pytest.param(
            (2000, 3012, 4020), 1000, FioLog(1000, [1024] * 3), id="drift-start"
        ),
        # A line 1 ms early lets the next come 2 ms early, and each keeps its second.
        pytest.param(
            (1999, 2999, 3998, 4998), 1000, FioLog(1000, [1024] * 4), id="early-chain"
        ),
        # The least late fit line sets the origin, so a line 1 ms early on it and
        # one 400 ms late each keep their second.
        pytest.param(
            (1999, 3400, 4000), 1000, FioLog(1000, [1024] * 3), id="spread-start"
        ),
    ],
)
def test_job_start_fixes_the_log_origin(
    tmp_path: Path,
    stamps: tuple[int, ...],
    start_ms: int | None,
    expected: FioLog | Unplaced,
) -> None:
    path = tmp_path / "bw_bw.1.log"
    path.write_text("".join(f"{s}, 1, 1, 0, 0\n" for s in stamps))
    assert parse_bw_log(path, 3000, start_ms) == expected


@pytest.mark.parametrize(
    ("log", "bound_ms"),
    [
        # The last line of each direction can close a partial window early, so the
        # earliest of the other lines bounds the start.
        ("1000, 1, 1, 0, 0\n2005, 1, 1, 0, 0\n3000, 1, 1, 0, 0\n", 2),
        ("1500, 1, 0, 0, 0\n1500, 1, 1, 0, 0\n2400, 1, 0, 0, 0\n", 502),
        ("1500, 1, 0, 0, 0\n1600, 1, 1, 0, 0\n", None),
        (None, None),
    ],
)
def test_log_start_bound(tmp_path: Path, log: str | None, bound_ms: int | None) -> None:
    path = tmp_path / "bw_bw.1.log"
    if log is not None:
        path.write_text(log)
    assert log_start_bound(path) == bound_ms


@pytest.mark.parametrize("position", [0, 4, 8])
@pytest.mark.parametrize("late", [0, 100, 250, 500, 750, 950])
def test_one_late_line_keeps_the_grid(tmp_path: Path, position: int, late: int) -> None:
    # Ten on-time lines, one second apart, with the first, a middle, or the last fit
    # line stamped `late` ms late.
    stamps = [1000 * (k + 1) + (late if k == position else 0) for k in range(10)]
    path = tmp_path / "bw_bw.1.log"
    path.write_text("".join(f"{s}, 1, 1, 0, 0\n" for s in stamps))
    assert parse_bw_log(path, 10000, None) == FioLog(0, [1024] * 10)


def test_short_clones_cannot_be_placed() -> None:
    # fio 3.27 with log_avg_msec=1000 and clones of 300 ms, 700 ms, and 2 s at
    # 1 MiB/s: only the 2 s clone logged a line, one, at its first second, which is
    # too few to place it.
    logs = [GOLDEN / "metrics_012" / f"bw_bw.{n}.log" for n in (1, 2, 3)]
    lines = [len(log.read_text().splitlines()) for log in logs]
    got = [parse_bw_log(log, ms, None) for log, ms in zip(logs, (300, 700, 2000))]
    assert (lines, got) == ([0, 0, 1], [Unplaced.FEW_STAMPS] * 3)


def test_unplaced_clones_bound_the_rate() -> None:
    # Two ranks whose 500 ms clones logged nothing. Rank 0 did its IO from 0 to
    # 0.5 s and rank 1 from 2 to 2.5 s, and both exited at 2.5 s, so 2 MB moved over
    # a true 2.5 s and the lower rate must not exceed 0.8 MB/s.
    doc = golden("write_2jobs")
    for job in doc["jobs"]:
        job["job_runtime"] = 500
        job["write"]["io_bytes"] = 500_000
    totals = parse_fio_json(doc, "w")
    window = io_window(
        [Unplaced.FEW_STAMPS] * 2,
        totals.runtimes_ms,
        totals.clone_bytes,
        [None, None],
        0,
        0,
        2_500_000_000,
    )
    unplaced = {0: Unplaced.FEW_STAMPS, 1: Unplaced.FEW_STAMPS}
    assert window == FioWindow(
        (0, 2_000_000_000), 500_000_000, 500_000_000, [], unplaced
    )
    ranks = []
    for r in range(2):
        rec = Recorder(FakeClock(), rank=r, name="w", kind=SpanKind.MEASURED, t0_ns=0)
        rec.external(
            window.duration_ns,
            totals.nbytes,
            totals.ops,
            totals.hist,
            directions=totals.directions,
            start_lag_ns=window.start_lag_ns,
            active_min_ns=window.active_min_ns,
            exit_lag_ns=None,
            bytes_per_s=window.bytes_per_s,
        )
        ranks.append(rec.finish(0))
    calibration = Calibration(0, 0, 0, (0, 0), (0, 0))
    _, bound = phase_skew([0, 0], calibration, calibration, [window.start_lag_ns] * 2)
    result = reduce_phase(ranks, bound)
    assert (bound, result.throughput_bps_lower) == (2_000_000_000, 800_000.0)


@pytest.mark.parametrize(
    ("logs", "spans", "nbytes", "expected"),
    [
        # t0 at 0 ms, a 1,000 ms ramp, and fio's exit at 4,000 ms. Each 2 s clone
        # moved 17 bytes and logged 7 in its first second, so 10 went in its second.
        # A log's origin bounds no start from below, so the lag runs from the ramp to
        # the exit less the 2 s runtime. A clone began before its log's origin plus
        # 3 ms, 1 ms since fio stamps the log from its start rounded down to whole
        # ms and 2 ms since its lines can be early, so the window ends by
        # 1,503 + 2,000 ms.
        pytest.param(
            [FioLog(1000, [7]), FioLog(1500, [7])],
            [None, None],
            17,
            FioWindow((10**9, 2 * 10**9), 2_503_000_000, 2 * 10**9, [10, 19, 5], {}),
            id="placed",
        ),
        # Lines that add up to more than the clone moved leave nothing to place.
        pytest.param(
            [FioLog(1000, [7]), FioLog(1500, [7])],
            [None, None],
            6,
            FioWindow((10**9, 2 * 10**9), 2_503_000_000, 2 * 10**9, [10, 4, 0], {}),
            id="lines-over-io-bytes",
        ),
        # Spans place clones their logs cannot and bound the lag, and a span that
        # begins in the ramp counts from its end. The window runs from the earliest
        # span's lower end to the latest span's upper end plus the runtime. Neither
        # log places its clone's seconds, so the window has no buckets.
        pytest.param(
            [Unplaced.FEW_STAMPS, Unplaced.NO_GRID],
            [(998, 1003), (1498, 1503)],
            17,
            FioWindow(
                (10**9, 1_003_000_000),
                2_505_000_000,
                2_495_000_000,
                [],
                {0: Unplaced.FEW_STAMPS, 1: Unplaced.NO_GRID},
            ),
            id="span-across-ramp-end",
        ),
        # A span that runs past the latest start that ends by the exit counts up to
        # that start, so both clones ran within 1,500 to 4,000 ms. Neither log places
        # its clone's seconds, so the window has no buckets.
        pytest.param(
            [Unplaced.FEW_STAMPS, Unplaced.FEW_STAMPS],
            [(1500, 2500), (1500, 2500)],
            17,
            FioWindow(
                (1_500_000_000, 2 * 10**9),
                2_500_000_000,
                2 * 10**9,
                [],
                {0: Unplaced.FEW_STAMPS, 1: Unplaced.FEW_STAMPS},
            ),
            id="span-past-latest-start",
        ),
        # A clone without a start leaves the lag between the ramp and the latest
        # start that ends by the exit.
        pytest.param(
            [FioLog(1000, [7]), FioLog(2001, [7])],
            [None, None],
            17,
            FioWindow(
                (10**9, 2 * 10**9),
                2_003_000_000,
                2 * 10**9,
                [],
                {1: Unplaced.AFTER_EXIT},
            ),
            id="ends-after-exit",
        ),
        # A log origin 3 ms before the ramp's end leaves no start after it.
        pytest.param(
            [FioLog(997, [7]), FioLog(1500, [7])],
            [None, None],
            17,
            FioWindow(
                (10**9, 2 * 10**9),
                2_003_000_000,
                2 * 10**9,
                [],
                {0: Unplaced.BEFORE_RAMP},
            ),
            id="starts-in-ramp",
        ),
        pytest.param(
            [FioLog(1000, [7]), Unplaced.FEW_STAMPS],
            [None, None],
            17,
            FioWindow(
                (10**9, 2 * 10**9),
                2_003_000_000,
                2 * 10**9,
                [],
                {1: Unplaced.FEW_STAMPS},
            ),
            id="one-unplaced",
        ),
        # fio's job_start places a clone whose log cannot. Its seconds stay
        # unknown, so the window has no buckets, though clone 0's log placed its own.
        pytest.param(
            [FioLog(1000, [7]), Unplaced.FEW_STAMPS],
            [(1000, 1001), (1500, 1501)],
            17,
            FioWindow(
                (10**9, 10**9 + 10**6),
                2_501_000_000,
                2_499_000_000,
                [],
                {1: Unplaced.FEW_STAMPS},
            ),
            id="job-start-places-clone",
        ),
        # A span that ends by the ramp's end is wrong, so clone 0 has no start and
        # can end as late as the exit. The other clone's span then bounds nothing
        # about that end, and the lag runs up to the exit less the runtime.
        pytest.param(
            [FioLog(1000, [7]), FioLog(1500, [7])],
            [(999, 1000), (1500, 1501)],
            17,
            FioWindow(
                (10**9, 2 * 10**9),
                2_001_000_000,
                2 * 10**9,
                [],
                {0: Unplaced.BEFORE_RAMP},
            ),
            id="job-start-in-ramp",
        ),
    ],
)
def test_io_window_places_clones_inside_the_run(
    logs: list[FioLog | Unplaced],
    spans: list[tuple[int, int] | None],
    nbytes: int,
    expected: FioWindow,
) -> None:
    window = io_window(logs, [2000, 2000], [nbytes] * 2, spans, 10**9, 0, 4 * 10**9)
    assert window == expected


def test_missing_log_leaves_the_rank_without_seconds() -> None:
    # t0 at 0 ms, no ramp, and fio's exit at 7,000 ms. A 5 s clone began within 1 ms
    # of 1,000 ms and moved 12,288 bytes, and fio wrote no bandwidth log for it. Its
    # seconds are unknown, so the rank has none, and its window keeps its start and
    # length.
    assert io_window(
        [Unplaced.NO_LOG], [5000], [12288], [(1000, 1001)], 0, 0, 7 * 10**9
    ) == FioWindow(
        (10**9, 10**9 + 10**6), 5_001_000_000, 5_000_000_000, [], {0: Unplaced.NO_LOG}
    )


def test_unplaced_clone_leaves_the_span_bounds() -> None:
    # t0 at 0 ms, no ramp, and fio's exit at 1,190 ms. A 1 s clone with span 100 to
    # 200 ms truly began at 190 ms, a 1 s clone with span 150 to 160 ms at 150 ms,
    # and a 500 ms clone that nothing placed ran from 300 to 800 ms, so the rank's
    # IO began at 150 ms. The window from the spans' lower ends, 1,050 ms, would
    # put the latest start at 140 ms, before the true one. The unplaced clone could
    # have ended at the exit, so the lag runs up to the exit less the longest
    # runtime.
    window = io_window(
        [Unplaced.FEW_STAMPS, Unplaced.FEW_STAMPS, Unplaced.NO_GRID],
        [1000, 1000, 500],
        [1, 1, 1],
        [(100, 200), (150, 160), None],
        0,
        0,
        1_190_000_000,
    )
    lo_ns, hi_ns = window.start_lag_ns
    assert (lo_ns, hi_ns) == (0, 190_000_000)
    assert lo_ns <= 150_000_000 <= hi_ns


@pytest.mark.parametrize(
    ("spans", "runtimes_ms"),
    [
        pytest.param([(850, 1001)], [2000], id="every-clone-placed"),
        pytest.param([(850, 1001), None], [2000, 100], id="one-clone-unplaced"),
    ],
)
def test_active_span_stays_inside_the_window(
    spans: list[tuple[int, int] | None], runtimes_ms: list[int]
) -> None:
    # t0 at 0 ms, a 1,000 ms ramp, and fio's exit at 2,900 ms. A 2 s clone with span
    # 850 to 1,001 ms began after the ramp and by 900 ms to end by the exit, which
    # no start does when the wall clock read is off. Its IO would then last at least
    # 3,000 - 900 ms, more than the 2,050 ms window, so it gets the window.
    n = len(spans)
    window = io_window(
        [Unplaced.NO_GRID] * n, runtimes_ms, [1] * n, spans, 10**9, 0, 2_900_000_000
    )
    assert (window.duration_ns, window.active_min_ns) == (2_050_000_000,) * 2


@pytest.mark.parametrize(
    ("spans", "runtimes_ms", "exit_ms", "true_ms", "expected"),
    [
        # fio's status report fixed two 5 s clones that truly began at 1,000 and
        # 1,600 ms within spans that end at 1,001 and 1,601 ms. The window must
        # reach the second clone's latest end, 1,601 + 5,000 ms, so it is
        # 5,602 ms from the earliest lower end at 999 ms. Neither log places its
        # clone's seconds, so the window has no buckets.
        pytest.param(
            [(999, 1001), (1499, 1601)],
            [5000, 5000],
            8000,
            [(1000, 6000), (1600, 6600)],
            FioWindow(
                (999_000_000, 1_001_000_000),
                5_602_000_000,
                5_498_000_000,
                [],
                {0: Unplaced.NO_GRID, 1: Unplaced.NO_GRID},
            ),
            id="latest-end-of-a-span",
        ),
        # A 60 s clone that a report fixed ran from 100 ms, and a 30 s clone that
        # nothing placed ran from 31 to 61 s, ending at fio's exit. The span says
        # nothing about the second clone's end, so the lag runs up to the exit
        # less the longest runtime.
        pytest.param(
            [(99, 101), None],
            [60_000, 30_000],
            61_000,
            [(100, 60_100), (31_000, 61_000)],
            FioWindow(
                (0, 10**9),
                60_002_000_000,
                60_000_000_000,
                [],
                {0: Unplaced.NO_GRID, 1: Unplaced.NO_GRID},
            ),
            id="unplaced-clone-ends-last",
        ),
    ],
)
def test_window_holds_every_clone(
    spans: list[tuple[int, int] | None],
    runtimes_ms: list[int],
    exit_ms: int,
    true_ms: list[tuple[int, int]],
    expected: FioWindow,
) -> None:
    window = io_window(
        [Unplaced.NO_GRID] * 2, runtimes_ms, [1, 1], spans, 0, 0, exit_ms * 10**6
    )
    assert window == expected
    calibration = Calibration(0, 0, 0, (0, 0), (0, 0))
    _, bound = phase_skew([0], calibration, calibration, [window.start_lag_ns])
    started_ns = window.start_lag_ns[0]
    true_ns = [(start * 10**6, end * 10**6) for start, end in true_ms]
    assert started_ns <= min(start for start, _ in true_ns)
    assert max(end for _, end in true_ns) <= started_ns + window.duration_ns + bound


def test_job_start_floor_widens_the_bound() -> None:
    # fio rounds job_start down to whole ms. Rank 0's clone began at 1,000.999 ms
    # and rank 1's at 1,000.000 ms, both reported as 1,000, so the skew bound must
    # hold their 0.999 ms spread.
    windows = [
        io_window([FioLog(1000, [1])], [2000], [1024], [(1000, 1001)], 0, 0, 4 * 10**9)
    ] * 2
    calibration = Calibration(0, 0, 0, (0, 0), (0, 0))
    lags = [w.start_lag_ns for w in windows]
    _, bound = phase_skew([0, 0], calibration, calibration, lags)
    assert (lags[0], bound) == ((10**9, 10**9 + 10**6), 10**6)


@pytest.mark.parametrize(
    ("true_start_ns", "signaled_ns", "read_ns", "timestamp_ms", "dumped_ms", "span"),
    [
        # A clone began at true_start_ns, PRISM signaled fio at signaled_ns, and fio's
        # report read the clock at read_ns, dumped the whole ms since the start, and
        # stamped timestamp_ms. The report read the clock at the signal, 0.999 ms
        # after a start, or 4.999 ms after the signal, and stamped it later.
        (10_000_000_000, 13_000_000_000, 13_000_000_000, 13_000, 3000, (9999, 10001)),
        (10_000_999_000, 13_000_000_000, 13_000_000_000, 13_002, 2999, (10000, 10004)),
        (10_000_000_000, 13_000_000_000, 13_004_999_000, 13_004, 3004, (9995, 10001)),
    ],
)
def test_status_report_bounds_the_start(
    true_start_ns: int,
    signaled_ns: int,
    read_ns: int,
    timestamp_ms: int,
    dumped_ms: int,
    span: tuple[int, int],
) -> None:
    assert dumped_ms == (read_ns - true_start_ns) // 10**6
    dump = FioDump(signaled_ns, timestamp_ms, (dumped_ms,))
    got = start_spans([None], [5000], dump, 15 * 10**9, [None])
    assert got == [span]
    assert span[0] * 10**6 <= true_start_ns < span[1] * 10**6


REPORT = FioDump(13 * 10**9, 13_004, (3004,))


@pytest.mark.parametrize(
    ("starts_ms", "dump", "exit_ms", "bound_ms", "expected"),
    [
        # fio's job_start, in whole ms rounded down, wins over a report.
        ([1000], REPORT, 15_000, [None], [(1000, 1001)]),
        ([1000], None, 15_000, [2000], [(1000, 1001)]),
        # The clone's 5 s up to the exit at 18.001 s put its start after the
        # signal at 13 s, where it could still be in its ramp, so the report does
        # not fix it.
        ([None], REPORT, 18_001, [None], [None]),
        ([None], None, 15_000, [9997], [None]),
        # A clone that began at 9,996.5 ms, whose report read the clock at
        # 13,000.5 ms, logged its first fit line at 10,995 ms, 999 ms after 9,996 ms,
        # so the report's span from 9,995 to 10,001 ms ends at the log bound, 998 ms
        # before that line. A log bound at the span's start contradicts it.
        ([None], REPORT, 15_000, [9997], [(9995, 9997)]),
        ([None], REPORT, 15_000, [9995], [None]),
    ],
)
def test_start_spans(
    starts_ms: list[int | None],
    dump: FioDump | None,
    exit_ms: int,
    bound_ms: list[int | None],
    expected: list[tuple[int, int] | None],
) -> None:
    assert start_spans(starts_ms, [5000], dump, exit_ms * 10**6, bound_ms) == expected


def test_report_after_a_clone_ended_is_scenario_error() -> None:
    # A report after a clone ends rewrites its final job_runtime with the dumped one.
    dump = FioDump(13 * 10**9, 13_001, (5000, 3000))
    with pytest.raises(ScenarioError, match="came after a job clone ended"):
        start_spans([None, None], [5000, 4000], dump, 15 * 10**9, [None, None])


@pytest.mark.parametrize(
    ("dumped_ms", "final_ms", "exit_ms"),
    [
        # Two clones under startdelay=2, runtime=2, that fio had not launched at
        # the signal at 1 s, dumped a job_runtime from a zeroed epoch (fio 3.27).
        ((4_815_532_919, 4_815_532_919), (2000, 2000), 4100),
        # A clone launched at 2 s with ramp_time=4 was in its ramp at the signal at
        # 5 s, so its 3,000 ms counted from its launch and exceeds its final 2 s.
        ((3000, 3000), (2000, 2000), 8100),
    ],
)
def test_report_before_a_clone_started_gives_no_span(
    dumped_ms: tuple[int, int], final_ms: tuple[int, int], exit_ms: int
) -> None:
    dump = FioDump(exit_ms * 10**6 - 3_100_000_000, exit_ms - 3098, dumped_ms)
    spans = start_spans([None, None], final_ms, dump, exit_ms * 10**6, [None, None])
    assert spans == [None, None]


@pytest.mark.parametrize("unplaced_ms", [(0, 1000), (4000, 5000)])
def test_partly_placed_rank_bounds_the_rate(unplaced_ms: tuple[int, int]) -> None:
    # Rank 0 has clones placed at 2.0 to 3.0 s and 2.5 to 3.5 s and one whose log
    # cannot place it, which ran 1 s either first, from 0 s, or last, up to fio's
    # exit at 5 s. Rank 1 ran three clones from 2 to 3 s. Each clone moved 1 MB.
    # True walls are 3.5 s and 3 s, so 6 MB at 1.714 or 2 MB/s, and the bounds
    # must hold for either. A clone began before its log's origin plus 3 ms, so
    # the placed window runs 1.503 s, and 6 MB over it is 3.992 MB/s, and over
    # 1.503 s plus a 4 s skew bound 1.090 MB/s. No rank's logs bound a start, so
    # each lag runs from 0 to the exit less its 1 s clones, 4 s.
    runtimes, nbytes = [1000] * 3, [1_000_000] * 3
    windows = [
        io_window(
            [FioLog(2000, []), FioLog(2500, []), Unplaced.NO_GRID],
            runtimes,
            nbytes,
            [None] * 3,
            0,
            0,
            5 * 10**9,
        ),
        io_window(
            [FioLog(2000, [])] * 3, runtimes, nbytes, [None] * 3, 0, 0, 5 * 10**9
        ),
    ]
    assert windows[0] == FioWindow(
        (0, 4 * 10**9), 1_503_000_000, 10**9, [], {2: Unplaced.NO_GRID}
    )
    hist = parse_fio_json(golden("write_2jobs"), "w").hist
    ranks = []
    for r, window in enumerate(windows):
        rec = Recorder(FakeClock(), rank=r, name="w", kind=SpanKind.MEASURED, t0_ns=0)
        rec.external(
            window.duration_ns,
            3_000_000,
            3,
            hist,
            directions={},
            start_lag_ns=window.start_lag_ns,
            active_min_ns=window.active_min_ns,
            exit_lag_ns=None,
            bytes_per_s=window.bytes_per_s,
        )
        ranks.append(rec.finish(0))
    calibration = Calibration(0, 0, 0, (0, 0), (0, 0))
    lags = [w.start_lag_ns for w in windows]
    _, bound = phase_skew([0, 0], calibration, calibration, lags)
    result = reduce_phase(ranks, bound)
    true_wall_ns = max(3_500_000_000, unplaced_ms[1] * 10**6) - min(
        2_000_000_000, unplaced_ms[0] * 10**6
    )
    assert bound == 4 * 10**9
    assert result.throughput_bps == pytest.approx(3_992_015.97)
    assert result.throughput_bps_lower == pytest.approx(1_090_314.37)
    assert (
        result.throughput_bps_lower
        <= 6_000_000 * 10**9 / true_wall_ns
        <= result.throughput_bps
    )


def put_fake_fio_on_path(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "fio").write_text(
        f'#!/bin/sh\nexec {sys.executable} -I -S {FAKE_FIO} "$@"\n'
    )
    (bin_dir / "fio").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")


def fake_fio_record(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    job_text: str = "[w]\nrw=write\n",
    ranks: int = 4,
    wall_ns: tuple[int, ...] = (T0_MS * 10**6, EXIT_MS * 10**6),
    late_rank: int | None = None,
    read_gap_ns: int = 0,
) -> dict[str, Any]:
    """Run the one-section job `job_text` through `run_job` on `ranks` thread ranks
    over `TcpHubComm`, with `tests/support/fake_fio.py` as `fio`, and return the
    record. In the phase, every rank's wall clock reads `wall_ns[0]` before fio starts
    and `wall_ns[-1]` after fio exits, on the timeline the fake stamps from. Setup's
    fio runs read `wall_ns[0]`. Every rank's monotonic clock stands still, so no
    process start-up time enters a lag. With three values, the middle one is the wall
    time at which PRISM signals fio. Rank `late_rank` reads its clock 1 s later at
    fio's start than at its t0, and the other ranks catch up after fio, so the clocks
    agree again at the end. The phase's first wall read lies between two monotonic
    reads `read_gap_ns` apart."""
    put_fake_fio_on_path(root, monkeypatch)
    monkeypatch.setenv("FAKE_FIO_T0_MS", str(T0_MS))
    monkeypatch.setenv("FAKE_FIO_EXIT_MS", str(EXIT_MS))
    wall = threading.local()

    def thread_with_wall(
        *, target: Callable[[], None], daemon: bool
    ) -> threading.Thread:
        readings: Iterator[int] = wall.ns

        def run() -> None:
            wall.ns = readings
            target()

        return threading.Thread(target=run, daemon=daemon)

    monkeypatch.setattr(
        "prism_bench.scenarios.fio.threading",
        SimpleNamespace(
            Event=threading.Event,
            Thread=thread_with_wall,
            TIMEOUT_MAX=threading.TIMEOUT_MAX,
        ),
    )
    monkeypatch.setattr(
        "prism_bench.scenarios.fio.time", SimpleNamespace(time_ns=lambda: next(wall.ns))
    )

    def offset(clock: FakeClock) -> tuple[int, int]:
        most_ns = next(wall.ns) - clock.now_ns()
        return most_ns - read_gap_ns, most_ns

    monkeypatch.setattr("prism_bench.scenarios.fio.wall_offset", offset)
    run_phase = FioJob.run_phase

    def late_run_phase(job: FioJob, phase: Any, ctx: Any, p: Any, rec: Any) -> None:
        wall.ns = iter(wall_ns)
        late = ctx.rank.rank == late_rank
        if late:
            ctx.clock.advance(10**9)
        run_phase(job, phase, ctx, p, rec)
        if late_rank is not None and not late:
            ctx.clock.advance(10**9)

    monkeypatch.setattr(FioJob, "run_phase", late_run_phase)
    job = root / "w.fio"
    job.write_text(job_text)
    (root / "target").mkdir()
    port = free_port()

    def rank_main(rank: int) -> None:
        wall.ns = repeat(wall_ns[0])
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": str(ranks),
            "PRISM_RDZV": f"127.0.0.1:{port}",
        }
        run_job(
            "fio.job",
            str(root / "target"),
            {"job": str(job)},
            root / "out",
            environ=environ if ranks > 1 else {},
            clock=FakeClock(),
        )

    threads = [
        threading.Thread(target=rank_main, args=(r,), daemon=True) for r in range(ranks)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=HANG_S)
    assert not any(t.is_alive() for t in threads), "a rank hung"
    [path] = (root / "out").glob("*.json")
    record: dict[str, Any] = json.loads(path.read_text())
    return record


def test_fio_job_second_rates_use_section_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_FIO_IO_MS", "3000")
    monkeypatch.setenv("FAKE_FIO_JOB_START", "1")
    record = fake_fio_record(
        tmp_path, monkeypatch, job_text="[w]\nrw=write\nruntime=1500ms\n", ranks=1
    )
    [phase] = record["phases"]
    assert len(phase["bytes_per_s"]) == 3
    assert phase["throughput_steady_bps"] is None
    assert phase["throughput_steady_gap"] == "the section's runtime is under 2 s"
    assert record["scenario_version"] == 10


@pytest.mark.parametrize(
    ("log", "expected_phase", "expected_verdict", "expected_results"),
    [
        pytest.param(
            "0",
            (4194304, [], None, None, "a fio job clone has no placed start"),
            "inconclusive",
            [("throughput_steady_bps", None, "inconclusive", "null metric")],
            id="log-missing",
        ),
        pytest.param(
            None,
            (4194304, [1048576] * 4, 1048576.0, 1048576.0, None),
            "pass",
            [("throughput_steady_bps", 1048576.0, "pass", None)],
            id="log-placed",
        ),
    ],
)
def test_unplaced_clone_leaves_a_steady_criterion_inconclusive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    log: str | None,
    expected_phase: tuple[int, list[int], float | None, float | None, str | None],
    expected_verdict: str,
    expected_results: list[tuple[str, float | None, str, str | None]],
) -> None:
    """A fio job clone with a start but no log that places it leaves the rank
    without seconds, so a criterion on `throughput_steady_bps` reads inconclusive,
    while the same run with its log keeps every second and passes."""
    if log is None:
        monkeypatch.delenv("FAKE_FIO_LOG", raising=False)
    else:
        monkeypatch.setenv("FAKE_FIO_LOG", log)
    monkeypatch.setenv("FAKE_FIO_JOB_START", "1")
    monkeypatch.setenv("FAKE_FIO_IO_MS", "4000")
    record = fake_fio_record(tmp_path, monkeypatch, ranks=1)
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "steady",
            "intent": "check steady fio writes",
            "targets": {"scratch": str(tmp_path / "target")},
            "defaults": {"repeat": 1},
            "jobs": [
                {
                    "name": "w",
                    "scenario": "fio.job",
                    "target": "scratch",
                    "ranks": 1,
                    "params": {"job": str(tmp_path / "w.fio")},
                }
            ],
            "criteria": [
                {
                    "job": "w",
                    "phase": "w",
                    "metric": "throughput_steady_bps",
                    "op": ">=",
                    "value": 1000,
                    "unit": "B/s",
                    "aggregate": "median",
                }
            ],
        }
    )
    [planned] = expand(plan, require_paths=False)
    record["job_id"] = planned.spec.job_id
    verdict = evaluate(plan, [RunRecord.model_validate(record)])
    [phase] = record["phases"]
    assert (
        phase["bytes"],
        phase["bytes_per_s"],
        phase["throughput_steady_bps"],
        phase["throughput_peak_1s_bps"],
        phase["throughput_steady_gap"],
    ) == expected_phase
    assert verdict.verdict == expected_verdict
    assert [
        (r.metric, r.observed, r.verdict, r.reason) for r in verdict.results
    ] == expected_results


def lag_after_start_ns(record: dict[str, Any], phase: dict[str, Any]) -> int:
    """Return the phase's `started_at` minus the record's, which is the run's anchor
    and, with a clock that stands still, every rank's t0."""
    started = [utc_time(r["started_at"]) for r in (record, phase)]
    return (started[1] - started[0]) // timedelta(microseconds=1) * 1000


IO_3S = {"FAKE_FIO_IO_MS": "3000"}


@pytest.mark.parametrize(
    ("env", "job", "late", "lags_ms", "wall_ms", "skew_ms", "started_ms", "ratio"),
    [
        # IO starts 100 ms later per rank, and each clone runs 3 s, so it logs the
        # two fit lines a log needs to place it. A log bounds no start, so the lag
        # runs from 0 to the exit at 5,000 ms less the 3 s, and the record keeps the
        # later end. The clone began before its log's origin plus 3 ms, so the
        # window runs 3,003 ms. Each rank's IO lasted at least the clone's 3 s, so
        # the ranks overlap at least 3,000 - 2,000 ms of a wall up to 5,003 ms.
        pytest.param(
            IO_3S, "", None, [2000] * 4, 3003, 2000, 0, 1000 / 5003, id="from-log"
        ),
        # The lag starts at the end of the 1 s ramp the job declares.
        pytest.param(
            {**IO_3S, "FAKE_FIO_RAMP_MS": "1000"},
            "ramp_time=1s\n",
            None,
            [2000] * 4,
            3003,
            1000,
            1000,
            2000 / 4003,
            id="after-ramp",
        ),
        # Rank 0 spends 1 s between its t0 and fio's start, which its lag counts.
        pytest.param(
            IO_3S, "", 0, [3000, 2000, 2000, 2000], 3003, 3000, 0, 0.0, id="late-start"
        ),
        # A time_based job gets fio's status report, read 2,500 ms after t0, 1 ms
        # after PRISM's signal, and stamped 2 ms later. Each rank's start then lies
        # from 2 ms before to 3 ms after its true one, 100 ms apart per rank, and
        # the first fit line, 1,000 ms after it, ends that span 2 ms after it, so
        # the window runs from 2 ms before the start to 3 s after the span's end.
        # The IO lasted the clone's 3 s, not the 3,004 ms window.
        pytest.param(
            {**IO_3S, "FAKE_FIO_REPORT_MS": str(T0_MS + 2500)},
            "time_based=1\nruntime=2\n",
            None,
            [2, 102, 202, 302],
            3004,
            302,
            0,
            2698 / 3306,
            id="status-report",
            marks=pytest.mark.integration,
        ),
        # A second clone of 1,000 ms logs one line, too few to place it, so the lag
        # runs from 0 to the exit at 5,000 ms less the slowest clone's 3 s.
        pytest.param(
            {**IO_3S, "FAKE_FIO_CLONES": "2"},
            "",
            None,
            [2000] * 4,
            3003,
            2000,
            0,
            1000 / 5003,
            id="one-line-clone",
        ),
        # fio 3.36 and later report each clone's job_start, which places the
        # 1,000 ms clone without its log.
        pytest.param(
            {**IO_3S, "FAKE_FIO_CLONES": "2", "FAKE_FIO_JOB_START": "1"},
            "",
            None,
            [1, 101, 201, 301],
            3001,
            301,
            0,
            2699 / 3302,
            id="one-line-clone-job-start",
        ),
        # Without a log line, IO ran between the ramp and the exit at 5,000 ms, so
        # it started from 1,000 ms to 5,000 - 300 ms after t0. The record keeps the
        # latest lag.
        pytest.param(
            {"FAKE_FIO_LOG": "0", "FAKE_FIO_IO_MS": "300"},
            "ramp_time=1s\n",
            None,
            [4700] * 4,
            300,
            3700,
            1000,
            0.0,
            id="no-log",
        ),
        # The fake skips the declared ramp, so the logs place IO before t0 + ramp
        # and cannot be trusted.
        pytest.param(
            IO_3S,
            "ramp_time=1s\n",
            None,
            [2000] * 4,
            3000,
            1000,
            1000,
            2000 / 4000,
            id="early",
        ),
    ],
)
def test_start_lags_and_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    job: str,
    late: int | None,
    lags_ms: list[int],
    wall_ms: int,
    skew_ms: int,
    started_ms: int,
    ratio: float,
) -> None:
    """Its `status-report` case starts child processes and took 1.5 s or more in each
    of two local 2-CPU runs, so it runs with the integration tests."""
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    signal_ns = [T0_MS * 10**6 + 2_499_000_000] * ("FAKE_FIO_REPORT_MS" in env)
    record = fake_fio_record(
        tmp_path,
        monkeypatch,
        f"[global]\n{job}\n[w]\nrw=write\n",
        late_rank=late,
        wall_ns=(T0_MS * 10**6, *signal_ns, EXIT_MS * 10**6),
    )
    [phase] = record["phases"]
    lags = [r["start_lag_ns"] for r in phase["per_rank"]]
    assert lags == [ms * 10**6 for ms in lags_ms]
    assert (phase["wall_ns"], phase["skew_bound_ns"], phase["concurrency_ratio"]) == (
        wall_ms * 10**6,
        skew_ms * 10**6,
        ratio,
    )
    # started_at is the earliest any rank's IO can have started, so every rank's IO
    # lies within wall_ns + skew_bound_ns of it.
    assert lag_after_start_ns(record, phase) == started_ms * 10**6
    assert [r["exit_lag_ns"] for r in phase["per_rank"]] == [500_000_000] * 4


def test_wall_read_gap_widens_the_lag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As in from-log, but the wall read that maps t0 lies between monotonic reads
    # 1 ms apart, so t0's wall time is known within 1 ms and the lag's upper end
    # grows by it.
    for key, value in IO_3S.items():
        monkeypatch.setenv(key, value)
    record = fake_fio_record(tmp_path, monkeypatch, ranks=1, read_gap_ns=10**6)
    [phase] = record["phases"]
    assert [r["start_lag_ns"] for r in phase["per_rank"]] == [2_001_000_000]
    assert phase["skew_bound_ns"] == 2_001_000_000


def test_idle_first_second_keeps_its_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A 5 s clone moves 1 MiB in each second but its first, and fio logs no line for
    # the first or the last, so its log's origin is 1 s after its job_start. The
    # seconds stay after the idle one, and the last gets the bytes the lines miss.
    for key in ("FAKE_FIO_JOB_START", "FAKE_FIO_IDLE_FIRST"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("FAKE_FIO_IO_MS", "5000")
    [phase] = fake_fio_record(tmp_path, monkeypatch, ranks=1)["phases"]
    assert phase["bytes_per_s"] == [0] + [2**20] * 4


def test_unplaced_clone_reaches_the_raw_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first clone does 3 s of IO and the second 1,000 ms from 400 ms, which
    # logs one line.
    for key, value in {**IO_3S, "FAKE_FIO_CLONES": "2"}.items():
        monkeypatch.setenv(key, value)
    record = fake_fio_record(tmp_path, monkeypatch, ranks=1)
    raw = tmp_path / "out" / f"{record['run_id']}-fio" / "r0-w.json"
    assert json.loads(raw.read_text())["prism_unplaced"] == [
        {
            "clone": 1,
            "reason": "few_stamps",
            "bw_log": "1800000001400, 1024, 1, 4096, 0\n",
        }
    ]


def test_status_report_reaches_the_raw_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # fio's report reads the clock 2,500 ms after t0, when the clone has run that
    # long, and PRISM signaled it 1 ms earlier.
    for key, value in {**IO_3S, "FAKE_FIO_REPORT_MS": str(T0_MS + 2500)}.items():
        monkeypatch.setenv(key, value)
    signal_ns = T0_MS * 10**6 + 2_499_000_000
    record = fake_fio_record(
        tmp_path,
        monkeypatch,
        "[w]\nrw=write\ntime_based=1\nruntime=2\n",
        ranks=1,
        wall_ns=(T0_MS * 10**6, signal_ns, EXIT_MS * 10**6),
    )
    raw = json.loads(
        (tmp_path / "out" / f"{record['run_id']}-fio" / "r0-w.json").read_text()
    )
    assert raw["prism_status_report"] == {
        "signaled_ns": signal_ns,
        "timestamp_ms": T0_MS + 2502,
        "runtimes_ms": [2500],
    }
    # The raw output keeps the report itself too, whole.
    [report] = raw["prism_docs"]
    assert (report["timestamp_ms"], report["jobs"][0]["job_runtime"]) == (
        T0_MS + 2502,
        2500,
    )


@pytest.mark.parametrize(
    ("version", "options", "report_after_ns"),
    [
        # fio before 3.36 gets SIGUSR1 at ramp_time plus half the runtime.
        ("fio-3.27", "time_based=1\nruntime=2\n", {None, 10**9}),
        ("fio-3.27", "time_based=1\nramp_time=1\nruntime=1\n", {None, 1_500_000_000}),
        ("fio-3.35", "time_based=1\nruntime=2\n", {None, 10**9}),
        # fio 3.36 and later report job_start, which needs no report.
        ("fio-3.36", "time_based=1\nruntime=2\n", {None}),
        # Without time_based, a clone can end before the report, which rewrites its
        # job_runtime.
        ("fio-3.27", "runtime=2\n", {None}),
        # A report under 1 s after fio starts could reach fio before it sets its
        # SIGUSR1 handler.
        ("fio-3.27", "time_based=1\nruntime=500ms\n", {None}),
        # fio reads the number that leads a value, and a key alone as 1.
        ("fio-3.27", "time_based=00\nruntime=2\n", {None}),
        ("fio-3.27", "time_based=0x0\nruntime=2\n", {None}),
        ("fio-3.27", "time_based\nruntime=2\n", {None, 10**9}),
        # fio reads timeout as runtime.
        ("fio-3.27", "time_based=1\ntimeout=2\n", {None, 10**9}),
        # fio replaces ${T} before it reads the runtime, so PRISM reads none, and a
        # report timed by the 2 s before it could come after a clone ended.
        ("fio-3.27", "time_based=1\nruntime= 2${T}\n", {None}),
    ],
)
def test_only_fio_before_3_36_gets_a_status_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    options: str,
    report_after_ns: set[int | None],
) -> None:
    # Setup runs fio with no signal, so every case also asks for None.
    monkeypatch.setenv("FAKE_FIO_VERSION", version)
    monkeypatch.setenv("FAKE_FIO_JOB_START", str(int(version == "fio-3.36")))
    asked: set[int | None] = set()
    run = FioJob._run

    def spy(
        job: FioJob,
        *args: str,
        report_after_ns: int | None = None,
        bound_ns: int | None = None,
    ) -> Any:
        asked.add(report_after_ns)
        return run(job, *args, report_after_ns=report_after_ns, bound_ns=bound_ns)

    monkeypatch.setattr(FioJob, "_run", spy)
    fake_fio_record(tmp_path, monkeypatch, f"[w]\nrw=write\n{options}", ranks=1)
    assert asked == report_after_ns


@pytest.mark.parametrize(
    ("capture", "late_ms", "lag_ns", "skew_ns", "wall_ns", "bytes_per_s", "steady_bps"),
    [
        # 4 clones with startdelay=0-3 began 201 ms apart and ran 2 s each at
        # 1 MiB/s. Three clones logged only their first second and one logged two,
        # so none has the two fit lines a log needs to fix a grid, and the logs
        # cannot place the rank. The lag runs from 0 to fio's exit less the slowest
        # clone's 2,001 ms.
        pytest.param(
            "startdelay",
            {},
            2_834_394_578,
            2_834_394_578,
            2_001_000_000,
            [],
            None,
            id="startdelay",
        ),
        # The same job where every clone logged only its first second.
        pytest.param(
            "startdelay_one_line",
            {},
            2_826_495_184,
            2_826_495_184,
            2_000_000_000,
            [],
            None,
            id="startdelay-one-line",
        ),
        # One 4 KiB write every 2 s. The logs place the clone, but a log bounds no
        # start, so the lag runs from 0 to fio's exit less the 6 s runtime, and with
        # a skew bound over 10 ms the phase has no buckets. The clone began before
        # its log's origin plus 3 ms, so the window runs 3 ms past the 6 s.
        pytest.param(
            "thinktime",
            {},
            533_726_684,
            533_726_684,
            6_003_000_000,
            [],
            None,
            id="thinktime",
        ),
        # Two clones after a 1 s ramp_time, as captured, with both first lines 10 ms
        # late, with clone 1's or both first lines 110 ms late, and with clone 1's
        # middle line 600 ms late. Whether or not the logs place the clones, the lag
        # runs from the ramp's end to fio's exit less the 3 s runtime. Where they
        # place a clone, it began before its log's origin plus 3 ms, so the window
        # runs 3 ms past the 3 s.
        *(
            pytest.param(
                "ramp",
                late_ms,
                1_528_090_863,
                528_090_863,
                wall_ns,
                [],
                None,
                id=f"ramp-{name}",
            )
            for name, late_ms, wall_ns in (
                ("as-captured", {}, 3_003_000_000),
                ("first-lines-late-10-10", {(1, 0): 10, (2, 0): 10}, 3_003_000_000),
                ("first-lines-late-110-0", {(1, 0): 110}, 3_003_000_000),
                (
                    "first-lines-late-110-110",
                    {(1, 0): 110, (2, 0): 110},
                    3_000_000_000,
                ),
                ("middle-line-late-600", {(1, 1): 600}, 3_003_000_000),
            )
        ),
    ],
)
def test_window_of_real_fio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture: str,
    late_ms: dict[tuple[int, int], int],
    lag_ns: int,
    skew_ns: int,
    wall_ns: int,
    bytes_per_s: list[int],
    steady_bps: float | None,
) -> None:
    """Replay output captured from fio 3.27, with t0, fio's exit, and every write the
    job made, stamped by an LD_PRELOAD logger, in `truth.json`. Line k of clone n's
    bandwidth log is stamped `late_ms[n, k]` ms later. fio 3.27 reports no
    `job_start`, and the captures hold no status report."""
    fixture = shutil.copytree(GOLDEN / capture, tmp_path / "capture")
    for (n, k), late in late_ms.items():
        log = fixture / f"bw_bw.{n}.log"
        lines = log.read_text().splitlines(keepends=True)
        stamp, rest = lines[k].split(",", 1)
        lines[k] = f"{int(stamp) + late},{rest}"
        log.write_text("".join(lines))
    truth = json.loads((fixture / "truth.json").read_text())
    monkeypatch.setenv("FAKE_FIO_REPLAY", str(fixture))
    job = (fixture / "job.fio").read_text()
    record = fake_fio_record(
        tmp_path,
        monkeypatch,
        job,
        ranks=1,
        wall_ns=(truth["t0_wall_ns"], truth["exit_wall_ns"]),
    )
    [phase] = record["phases"]
    assert [r["start_lag_ns"] for r in phase["per_rank"]] == [lag_ns]
    assert (phase["wall_ns"], phase["skew_bound_ns"]) == (wall_ns, skew_ns)
    assert phase["bytes_per_s"] == bytes_per_s
    assert phase["throughput_steady_bps"] == steady_bps
    # started_at holds whole microseconds.
    started_ns = lag_ns - skew_ns
    assert abs(lag_after_start_ns(record, phase) - started_ns) < 1000
    # Every measured write lies within wall_ns + skew_bound_ns of started_at, to
    # fio's 1 ms stamp resolution.
    start = truth["t0_wall_ns"] + started_ns
    writes = [w for w in truth["last_write_ns"].values()]
    if capture != "ramp":
        writes += truth["first_write_ns"].values()
    assert start - 10**6 <= min(writes) and max(writes) <= start + skew_ns + wall_ns


def test_fio_cache_residency_covers_its_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fake lays out w.0.0 with 1 MiB, just written, so it sits in the page cache.
    record = fake_fio_record(tmp_path, monkeypatch, ranks=1)
    [phase] = record["phases"]
    assert phase["cache"] == {
        "policy": "as-is",
        "drop_method": "none",
        "residency_before_pct": 100.0,
        "residency_unknown": None,
        "cold_after_ns": None,
        "sample_files": 1,
        "first_pass_ns": None,
        "residency_min_pct": 100.0,
        "residency_max_pct": 100.0,
        "missing": 0,
        "missing_first": None,
    }


@pytest.mark.parametrize(
    ("key", "two"), [("nrfiles", "2"), ("nr_files", "2"), ("nrfiles", "0x2")]
)
def test_fio_names_every_clones_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, two: str
) -> None:
    put_fake_fio_on_path(tmp_path, monkeypatch)
    job = tmp_path / "w.fio"
    job.write_text(f"[w]\nrw=read\nnumjobs={two}\n{key}={two}\n")
    rank = RankContext.resolve({})
    ctx = RunContext(rank, LocalComm(), FakeClock(), lambda ns: None, tmp_path, "r")
    FioJob().setup(ctx, FioParams(job=str(job)))
    files = tmp_path / "prism-fio-r" / "r0"
    assert ctx.phase_files == {
        "w": [str(files / f"w.{n}") for n in ("0.0", "0.1", "1.0", "1.1")]
    }


def fio_setup(
    target: Path, job_text: str, monkeypatch: pytest.MonkeyPatch
) -> RunContext:
    """Run `fio.job` setup for the job `job_text` on `target`, with the stand-in fio,
    and return its context."""
    put_fake_fio_on_path(target.parent, monkeypatch)
    job = target.parent / "w.fio"
    job.write_text(job_text)
    rank = RankContext.resolve({})
    ctx = RunContext(rank, LocalComm(), FakeClock(), lambda ns: None, target, "r")
    FioJob().setup(ctx, FioParams(job=str(job)))
    return ctx


@pytest.mark.parametrize(
    "job_text",
    [
        pytest.param("[w]\nrw=write\nnrfiles=2\ncreate_on_open=1\n", id="write"),
        pytest.param(
            "[w]\nrw=randwrite:8k\nnrfiles=2\ncreate_on_open=1\n",
            id="randwrite-suffix",
        ),
        pytest.param(
            "[w]\nreadwrite=randwrite\nnrfiles=2\ncreate_on_open=1\n", id="alias"
        ),
        pytest.param(
            "[global]\ncreate_on_open=1\n[w]\nrw=write\nnrfiles=2\n", id="global"
        ),
        pytest.param("[w]\nrw=write\nnrfiles=2\ncreate_on_open=0x1\n", id="hex"),
        pytest.param("[w]\nrw=write\nnrfiles=2\ncreate_on_open=1abc\n", id="trailing"),
        pytest.param(
            "[w]\nrw=write,read\nnrfiles=2\ncreate_on_open=1\n", id="rw-comma"
        ),
        pytest.param(
            "[w]\nrw=write ; seq\nnrfiles=2\ncreate_on_open=1 # on\n", id="comments"
        ),
    ],
)
def test_create_on_open_write_skips_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job_text: str
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    ctx = fio_setup(target, job_text, monkeypatch)
    assert ctx.phase_files == {"w": []}
    assert list((target / "prism-fio-r" / "r0").iterdir()) == []


def test_create_on_open_off_is_laid_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    job_text = "[w]\nrw=write\nnrfiles=2\ncreate_on_open=0\n"
    ctx = fio_setup(target, job_text, monkeypatch)
    r0 = target / "prism-fio-r" / "r0"
    assert ctx.phase_files == {"w": [str(r0 / "w.0.0"), str(r0 / "w.0.1")]}


@pytest.mark.parametrize(
    ("options", "size"),
    [
        pytest.param("fallocate=none\n", 0, id="created-empty"),
        pytest.param("", 2**20, id="preallocated"),
        pytest.param("fallocate=none\noverwrite=1\n", 2**20, id="overwrite"),
    ],
)
def test_write_layout_holds_data_only_with_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: str, size: int
) -> None:
    """As fio 3.27 does, the stand-in's layout of a write section leaves each file
    empty under `fallocate=none` unless `overwrite=1`, so a timed write over it
    extends an empty file."""
    target = tmp_path / "target"
    target.mkdir()
    ctx = fio_setup(target, f"[w]\nrw=write\nnrfiles=2\n{options}", monkeypatch)
    assert [Path(f).stat().st_size for f in ctx.phase_files["w"]] == [size, size]


def test_create_on_open_write_measures_no_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_text = "[w]\nrw=write\ncreate_on_open=1\n"
    record = fake_fio_record(tmp_path, monkeypatch, job_text=job_text, ranks=1)
    [phase] = record["phases"]
    assert phase["cache"] == {
        "policy": "as-is",
        "drop_method": "none",
        "residency_before_pct": 0.0,
        "residency_unknown": None,
        "cold_after_ns": None,
        "sample_files": 0,
        "first_pass_ns": None,
        "residency_min_pct": 0.0,
        "residency_max_pct": 0.0,
        "missing": 0,
        "missing_first": None,
    }


def test_read_after_create_on_open_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    job_text = (
        "[global]\nnrfiles=2\nfilename_format=s.$filenum\ncreate_on_open=1\n"
        "[w]\nrw=write\n[r]\nrw=read\n"
    )
    ctx = fio_setup(target, job_text, monkeypatch)
    r0 = target / "prism-fio-r" / "r0"
    assert ctx.phase_files == {"w": [], "r": [str(r0 / "s.0"), str(r0 / "s.1")]}
    assert list(r0.iterdir()) == []


@pytest.mark.parametrize(
    ("job_text", "section"),
    [
        pytest.param("[r]\nrw=read\ncreate_on_open=1\n", "r", id="read"),
        pytest.param("[m]\nrw=randrw\ncreate_on_open=1\n", "m", id="mixed"),
        pytest.param("[t]\nrw=trimwrite\ncreate_on_open=1\n", "t", id="trimwrite"),
        pytest.param(
            "[global]\nfilename_format=s.$filenum\ncreate_on_open=1\n"
            "[r]\nrw=read\n[w]\nrw=write\n",
            "r",
            id="read-first",
        ),
    ],
)
def test_create_on_open_reader_without_writer_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job_text: str, section: str
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    match = (
        f"section {section}: PRISM cannot name the files it reads.*"
        "or create them first in a write-only section with create_on_open=1"
    )
    with pytest.raises(UsageError, match=match):
        fio_setup(target, job_text, monkeypatch)


@pytest.mark.parametrize("rw", ["read", "write"])
def test_filename_format_on_a_mount_below_the_target_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rw: str
) -> None:
    """A `filename_format` that keeps a file under the target but on another mount
    mounted below it fails setup with `context_conflict` before fio lays out a
    file there."""
    target = tmp_path / "target"
    (target / "mnt").mkdir(parents=True)
    mount = other_mount(monkeypatch, target / "mnt")
    job_text = f"[w]\nrw={rw}\nfilename_format=../../mnt/$jobname.$jobnum\n"

    with pytest.raises(UsageError) as raised:
        fio_setup(target, job_text, monkeypatch)

    own = mount_entry(Path(MOUNTINFO).read_text(), str(target))
    assert raised.value.kind is ErrorKind.CONTEXT_CONFLICT
    assert raised.value.message == (
        f"{tmp_path / 'w.fio'} section w: filename_format directory {mount} is on "
        f"mount {mount} (tmpfs), not on the --target mount {own.mount_point} "
        f"({own.fs_type})"
    )
    assert list((target / "mnt").iterdir()) == []


@pytest.mark.parametrize(
    ("job_text", "existing", "section", "path"),
    [
        pytest.param(
            "[w]\nrw=write\ncreate_on_open=1\nfilename_format=../../shared.$jobnum\n",
            "shared.0",
            "w",
            "shared.0",
            id="earlier-run",
        ),
        pytest.param(
            "[global]\nfilename_format=s.$filenum\ncreate_on_open=1\nrw=write\n"
            "[w1]\n[w2]\n",
            None,
            "w2",
            "prism-fio-r/r0/s.0",
            id="two-writers",
        ),
        pytest.param(
            "[global]\nfilename_format=s.$filenum\n[w]\nrw=write\ncreate_on_open=1\n"
            "[r]\nrw=read\n",
            None,
            "w",
            "prism-fio-r/r0/s.0",
            id="laid-out-by-a-later-section",
        ),
    ],
)
def test_create_on_open_write_over_existing_files_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    job_text: str,
    existing: str | None,
    section: str,
    path: str,
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    if existing is not None:
        (target / existing).touch()
    message = (
        f"section {section}: create_on_open=1, but {target / path} exists before its "
        "timed write"
    )
    with pytest.raises(UsageError, match=re.escape(message)):
        fio_setup(target, job_text, monkeypatch)


def fio_setup_in(target: Path, fmt: str, monkeypatch: pytest.MonkeyPatch) -> RunContext:
    """Run `fio.job` setup for a one-section job with `filename_format` `fmt` on
    `target`, with the stand-in fio, and return its context."""
    put_fake_fio_on_path(target.parent, monkeypatch)
    job = target.parent / "w.fio"
    job.write_text(f"[w]\nrw=read\nfilename_format={fmt}\n")
    rank = RankContext.resolve({})
    ctx = RunContext(rank, LocalComm(), FakeClock(), lambda ns: None, target, "r")
    FioJob().setup(ctx, FioParams(job=str(job)))
    return ctx


@pytest.mark.parametrize(
    ("fmt", "match"),
    [
        # fio runs in <target>/prism-fio-<run_id>/r0, three levels below the
        # target's parent.
        pytest.param("../../../outside.$jobnum", "puts .* outside", id="parent"),
        pytest.param("/elsewhere/$jobnum", "puts .* outside", id="absolute"),
        # fio expands ${VAR} from its environment, so the file could go anywhere.
        pytest.param("${ELSEWHERE}.$jobnum", "cannot name", id="environment"),
    ],
)
def test_fio_files_stay_in_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str, match: str
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    with pytest.raises(UsageError, match=f"section w: .*{match}"):
        fio_setup_in(target, fmt, monkeypatch)
    assert list(target.iterdir()) == []


def test_fio_files_stay_in_a_symlinked_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The target link points at deep/target, so the kernel resolves r0/../../..
    # to deep and the file to deep/link/escaped.0, though it reads as
    # link/escaped.0, inside the target.
    real = tmp_path / "deep" / "target"
    real.mkdir(parents=True)
    target = tmp_path / "link"
    target.symlink_to(real)
    with pytest.raises(UsageError, match="section w: filename_format puts .* outside"):
        fio_setup_in(target, "../../../link/escaped.$jobnum", monkeypatch)
    assert list((tmp_path / "deep").iterdir()) == [real]


def test_fio_files_may_sit_above_the_rank_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # prism selfcheck reads, in a later run, the file its write job put in the
    # target two levels above that run's rank directory.
    target = tmp_path / "target"
    target.mkdir()
    (target / "shared.0").touch()
    ctx = fio_setup_in(target, "../../shared.$jobnum", monkeypatch)
    assert ctx.phase_files == {"w": [str(target / "shared.0")]}


@pytest.mark.parametrize(
    "line",
    [
        pytest.param("filename_format=$clientuid.$jobnum", id="unexpanded"),
        # The fake lays out only w.0.0, so w.0.1 is missing.
        pytest.param("nrfiles=2", id="file-missing"),
    ],
)
def test_unnamed_fio_files_refused(
    fake_fio: Path, line: str, capsys: pytest.CaptureFixture[str]
) -> None:
    job = fake_fio / "w.fio"
    job.write_text(f"[w]\nrw=write\n{line}\n")
    assert main(run_fio(fake_fio, str(job))) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "validation"
    assert "section w: PRISM cannot name the files it reads" in error["message"]


@pytest.mark.parametrize(
    "span",
    [
        # fio 3.36 and later stamps each clone's job_start, so clone 1 began within
        # 1 ms of 10,000 ms. Its log still cannot place its seconds, so the rank has
        # none.
        pytest.param((10_000, 10_001), id="job-start"),
        # A span from a status report, as before fio 3.36, can be wide. Clone 1
        # began somewhere in 400 ms, and its log cannot place its seconds either.
        pytest.param((10_000, 10_400), id="wide-span"),
    ],
)
def test_clone_with_a_start_has_no_seconds_when_its_log_cannot_place_it(
    span: tuple[int, int],
) -> None:
    # Clone 0 began within 1 ms of 10,000 ms and logged 300 bytes a second for its
    # 3 s. Clone 1's log has too few stamps to place.
    window = io_window(
        [FioLog(10_000, [300, 300, 300]), Unplaced.FEW_STAMPS],
        [3000, 3000],
        [900, 600],
        [(10_000, 10_001), span],
        0,
        9 * 10**9,
        14 * 10**9,
    )
    assert window.bytes_per_s == []
    assert window.start_lag_ns == (10**9, 10**9 + 10**6)
    assert window.unplaced == {1: Unplaced.FEW_STAMPS}
