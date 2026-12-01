# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The work scripts of tools/xcheck, run as a cross-check case runs them: herds
released through a FIFO, O_APPEND writers and their overwrite control, flock(1)
counters and their unlocked control, sqlite3 transaction streams, a tail -F
follower of a held log, and a scheduled change with its stat and directory mtime
pollers. Also the reference side of the agent.tools cases, which clones the seeded
repository and runs every planned command line in it."""

import contextlib
import json
import os
import re
import select
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from support.ranks import HANG_S
from support.signals import default_stops
from xcheck.cases import CASES, Ctx, RatioCase, RunFailed

pytestmark = pytest.mark.integration

XCHECK = Path(__file__).resolve().parents[2] / "tools/xcheck"
RUN_TIMEOUT_S = 120


def run(
    script: str, *args: object, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run one work script with bash, as `kit.py run` starts it, in a session of its
    own, and fail when it outlasts the herd's 60 s start timeout by a minute. A
    script killed then runs no EXIT trap, so the kill goes to its whole process
    group, such as the `yes`-fed sqlite3 readers of sqlite_txn.sh."""
    argv = ["bash", str(XCHECK / script), *map(str, args)]
    with subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=None if env is None else {**os.environ, **env},
        start_new_session=True,
        preexec_fn=default_stops,  # noqa: PLW1509, the hook takes no lock
    ) as proc:
        try:
            out, err = proc.communicate(timeout=RUN_TIMEOUT_S)
        except BaseException:
            os.killpg(proc.pid, signal.SIGKILL)
            raise
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def run_all(
    script: str, *argvs: list[object], env: dict[str, str] | None = None
) -> list[subprocess.CompletedProcess[str]]:
    """Run a work script with each argv at once, as `--tool-prefix local:<n>` does."""
    with ThreadPoolExecutor(len(argvs)) as pool:
        return list(pool.map(lambda a: run(script, *a, env=env), argvs))


def fake(bin_dir: Path, name: str, body: str) -> dict[str, str]:
    """Put a Python program called `name` first on PATH and return that env."""
    bin_dir.mkdir(exist_ok=True)
    path = bin_dir / name
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o755)
    return {"PATH": f"{bin_dir}:{os.environ['PATH']}"}


# A stand-in for `xargs -P N -I{}` that starts the copies of the first LIMIT input
# lines at once, waits for them, and exits CODE.
FAKE_XARGS = """import subprocess, sys
LIMIT, CODE = {limit}, {code}
argv = sys.argv[4:]
lines = sys.stdin.read().split()[:LIMIT]
copies = [
    subprocess.Popen([a.replace("{{}}", i) for a in argv], close_fds=False)
    for i in lines
]
sys.exit(max(c.wait() for c in copies) or CODE)
"""


@pytest.mark.parametrize("launcher", ["parallel", "xargs"])
def test_herd_releases_together(tmp_path: Path, launcher: str) -> None:
    if shutil.which(launcher) is None:
        pytest.skip(f"{launcher} is not on PATH")
    done = run("herd.sh", launcher, "8", tmp_path, "--", "sleep", "0.05")
    doc = json.loads(done.stdout)
    assert (done.returncode, done.stderr) == (0, "")
    assert (doc["tool"], doc["format"], doc["launcher"]) == ("herd.sh", 1, launcher)
    assert (doc["n"], doc["failed"]) == (8, 0)
    assert sorted(j["i"] for j in doc["jobs"]) == list(range(8))
    assert all(j["start_s"] >= doc["release_s"] for j in doc["jobs"])
    assert doc["start_spread_ns"] < 50_000_000
    assert 50_000_000 <= doc["makespan_ns"] <= 500_000_000
    starts = [j["start_s"] for j in doc["jobs"]]
    ends = [j["end_s"] for j in doc["jobs"]]
    # The times are whole µs, so float seconds give each span within 1 µs.
    assert abs(doc["makespan_ns"] - (max(ends) - doc["release_s"]) * 1e9) < 1000
    assert abs(doc["start_spread_ns"] - (max(starts) - min(starts)) * 1e9) < 1000


def test_herd_passes_arguments_whole(tmp_path: Path) -> None:
    check = 'test "$1" = "a b"'
    done = run("herd.sh", "xargs", "2", tmp_path, "--", "sh", "-c", check, "_", "a b")
    assert (done.returncode, json.loads(done.stdout)["failed"]) == (0, 0)


def test_herd_counts_failed_jobs(tmp_path: Path) -> None:
    done = run("herd.sh", "xargs", "3", tmp_path, "--", "false")
    doc = json.loads(done.stdout)
    assert (done.returncode, done.stderr) == (
        1,
        "herd.sh: 3 of 3 jobs exited nonzero\n",
    )
    assert (doc["failed"], [j["rc"] for j in doc["jobs"]]) == (3, [1, 1, 1])


def test_herd_start_timeout_runs_nothing(tmp_path: Path) -> None:
    env = fake(tmp_path / "bin", "xargs", FAKE_XARGS.format(limit=1, code=0))
    env["HERD_START_S"] = "1"
    rundir = tmp_path / "run"
    rundir.mkdir()
    # Copy 0's ready mark exists before the herd starts, so the count does not
    # depend on whether that copy starts within 1 s on a loaded host. Copy 0
    # still starts, before or after the deadline, and must find the stop mark.
    (rundir / "ready.0").touch()
    marker = tmp_path / "ran"
    done = run("herd.sh", "xargs", "2", rundir, "--", "touch", marker, env=env)
    assert (done.returncode, done.stdout, done.stderr) == (
        1,
        "",
        "herd.sh: only 1 of 2 jobs started within 1 s\n",
    )
    assert not marker.exists()


def test_herd_launcher_failure(tmp_path: Path) -> None:
    env = fake(tmp_path / "bin", "xargs", FAKE_XARGS.format(limit=2, code=3))
    rundir = tmp_path / "run"
    rundir.mkdir()
    done = run("herd.sh", "xargs", "2", rundir, "--", "true", env=env)
    assert (done.returncode, done.stdout, done.stderr) == (
        1,
        "",
        "herd.sh: xargs exited 3\n",
    )


def test_herd_cwd_root_and_pipe(tmp_path: Path) -> None:
    """Copy i runs in HERD_CWD_ROOT/i, its stdout and stderr read through a pipe
    and discarded, and a relative RUNDIR still works after the copy changes
    directory."""
    for i in range(2):
        (tmp_path / "ws" / str(i)).mkdir(parents=True)
    (tmp_path / "run").mkdir()
    check = "[ -p /dev/stdout ] && [ -p /dev/stderr ] && pwd > here && echo x >&2"
    done = subprocess.run(
        ["bash", str(XCHECK / "herd.sh"), "xargs", "2", "run", "--", "sh", "-c", check],
        capture_output=True,
        text=True,
        env={**os.environ, "HERD_CWD_ROOT": str(tmp_path / "ws")},
        cwd=tmp_path,
        check=False,
        timeout=120,
    )
    assert (done.returncode, done.stderr, json.loads(done.stdout)["failed"]) == (
        0,
        "",
        0,
    )
    for i in range(2):
        here = tmp_path / "ws" / str(i)
        assert (here / "here").read_text() == f"{here}\n"


def test_herd_cwd_root_missing_copy(tmp_path: Path) -> None:
    """A HERD_CWD_ROOT without a directory for every copy is a usage error, found
    before any copy starts."""
    (tmp_path / "ws" / "0").mkdir(parents=True)
    (tmp_path / "run").mkdir()
    marker = tmp_path / "ran"
    env = {"HERD_CWD_ROOT": str(tmp_path / "ws")}
    done = run(
        "herd.sh", "xargs", "2", tmp_path / "run", "--", "touch", marker, env=env
    )
    assert (done.returncode, done.stdout, done.stderr) == (
        2,
        "",
        "herd.sh: HERD_CWD_ROOT/1 is not a directory\n",
    )
    assert not marker.exists()


HERD_USAGE = "usage: herd.sh parallel|xargs N RUNDIR -- CMD [ARG...]"


@pytest.mark.parametrize(
    ("argv", "stderr"),
    [
        (["xargs", "2", "D", "true"], HERD_USAGE),
        (["xargs", "2", "D", "x", "true"], HERD_USAGE),
        (
            ["srun", "2", "D", "--", "true"],
            "herd.sh: LAUNCHER must be parallel or xargs",
        ),
        (["xargs", "0", "D", "--", "true"], "herd.sh: N must be 1 to 99999"),
    ],
)
def test_herd_usage(argv: list[str], stderr: str) -> None:
    done = run("herd.sh", *argv)
    assert (done.returncode, done.stderr) == (2, f"{stderr}\n")


def records(writer: int, count: int, size: int) -> list[bytes]:
    return [
        f"W{writer:05d}:{s:08d}:".ljust(size - 1, "x").encode() for s in range(count)
    ]


@pytest.mark.parametrize("open_", ["held", "per_record"])
def test_append_race_local_clean(tmp_path: Path, open_: str) -> None:
    log = tmp_path / "log"
    done = run_all(
        "append_race.sh",
        *(["write", log, f"{i}", "500", "64", "--open", open_] for i in range(4)),
    )
    docs = [json.loads(d.stdout) for d in done]
    assert [d.returncode for d in done] == [0, 0, 0, 0]
    assert [{k: v for k, v in d.items() if k != "elapsed_ns"} for d in docs] == [
        {
            "tool": "append_race.sh",
            "format": 1,
            "id": i,
            "records": 500,
            "size": 64,
            "mode": "append",
            "open": open_,
        }
        for i in range(4)
    ]
    want = sorted(r for i in range(4) for r in records(i, 500, 64))
    assert sorted(log.read_bytes().split(b"\n")[:-1]) == want


@pytest.mark.parametrize(("open_", "size"), [("held", 500 * 64), ("per_record", 64)])
def test_append_race_overwrite_control(tmp_path: Path, open_: str, size: int) -> None:
    log = tmp_path / "log"
    done = run_all(
        "append_race.sh",
        *(
            [
                "write",
                log,
                f"{i}",
                "500",
                "64",
                "--mode",
                "overwrite",
                "--open",
                open_,
            ]
            for i in range(4)
        ),
    )
    assert [d.returncode for d in done] == [0, 0, 0, 0]
    assert log.stat().st_size == size


@pytest.mark.parametrize(
    ("env", "writer"),
    [
        (
            {
                "XCHECK_ID": "3",
                "PMI_RANK": "1",
                "OMPI_COMM_WORLD_RANK": "2",
                "SLURM_PROCID": "4",
            },
            3,
        ),
        ({"PMI_RANK": "1", "OMPI_COMM_WORLD_RANK": "2", "SLURM_PROCID": "4"}, 1),
        ({"OMPI_COMM_WORLD_RANK": "2", "SLURM_PROCID": "4"}, 2),
        ({"SLURM_PROCID": "4"}, 4),
    ],
)
def test_append_race_env_id(tmp_path: Path, env: dict[str, str], writer: int) -> None:
    log = tmp_path / "log"
    clean = {
        k: "" for k in ("XCHECK_ID", "PMI_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID")
    }
    done = run("append_race.sh", "write", log, "env", "2", "32", env={**clean, **env})
    assert (done.returncode, json.loads(done.stdout)["id"]) == (0, writer)
    assert log.read_bytes().split(b"\n")[:-1] == records(writer, 2, 32)


APPEND_USAGE = (
    "usage: append_race.sh write LOG ID RECORDS SIZE [--mode append|overwrite]"
    " [--open held|per_record]"
)


@pytest.mark.parametrize(
    ("argv", "stderr"),
    [
        (["write", "L", "0", "1"], APPEND_USAGE),
        (["read", "L", "0", "1", "64"], APPEND_USAGE),
        (["write", "L", "0", "1", "64", "--mode", "copy"], APPEND_USAGE),
        (["write", "L", "0", "1", "64", "--open"], APPEND_USAGE),
        (
            ["write", "L", "env", "1", "64"],
            (
                "append_race.sh: ID env needs XCHECK_ID, PMI_RANK, OMPI_COMM_WORLD_RANK,"
                " or SLURM_PROCID"
            ),
        ),
        (["write", "L", "100000", "1", "64"], "append_race.sh: ID must be 0 to 99999"),
        (
            ["write", "L", "0", "0", "64"],
            "append_race.sh: RECORDS must be 1 to 99999999",
        ),
        (["write", "L", "0", "1", "4097"], "append_race.sh: SIZE must be 32 to 4096"),
        (["write", "L", "0", "1", "31"], "append_race.sh: SIZE must be 32 to 4096"),
        (
            ["write", "L", "0", "010", "64"],
            "append_race.sh: RECORDS must be 1 to 99999999",
        ),
    ],
)
def test_append_race_usage(argv: list[str], stderr: str) -> None:
    clean = {
        k: "" for k in ("XCHECK_ID", "PMI_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID")
    }
    done = run("append_race.sh", *argv, env=clean)
    assert (done.returncode, done.stderr) == (2, f"{stderr}\n")


def test_flock_count_clean_and_control(tmp_path: Path) -> None:
    (tmp_path / "counter").write_text("0\n")
    (tmp_path / "owner").write_text("")
    done = run_all("flock_count.sh", *(["inc", tmp_path, "200"] for _ in range(4)))
    assert [d.returncode for d in done] == [0, 0, 0, 0]
    assert [
        {k: v for k, v in json.loads(d.stdout).items() if k != "elapsed_ns"}
        for d in done
    ] == [
        {
            "tool": "flock_count.sh",
            "format": 1,
            "ops": 200,
            "mode": "lock",
            "overlaps": 0,
        }
    ] * 4
    assert (tmp_path / "counter").read_text() == "800\n"
    assert (tmp_path / "owner").read_text() == ""
    # A race can miss, so the control gets three tries to lose an update. Its
    # writers release before they write, so none finds the slot marked.
    for _ in range(3):
        (tmp_path / "counter").write_text("0\n")
        argv: list[object] = ["inc", tmp_path, "200", "--mode", "early"]
        done = run_all("flock_count.sh", *([argv] * 4))
        assert [d.returncode for d in done] == [0, 0, 0, 0]
        assert [json.loads(d.stdout)["overlaps"] for d in done] == [0] * 4
        if int((tmp_path / "counter").read_text()) < 800:
            break
    else:
        pytest.fail("4 writers that write after the release lost no update in 3 tries")


def test_flock_count_sees_a_broken_lock(tmp_path: Path) -> None:
    """With a flock that takes no lock first on PATH, the writers find the owner
    slot marked by one another."""
    stub = tmp_path / "bin/flock"
    stub.parent.mkdir()
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(0o755)
    env = {"PATH": f"{stub.parent}:{os.environ['PATH']}"}
    # A race can miss, so the broken lock gets three tries to overlap.
    for _ in range(3):
        (tmp_path / "counter").write_text("0\n")
        (tmp_path / "owner").write_text("")
        argv: list[object] = ["inc", tmp_path, "200"]
        done = run_all("flock_count.sh", *([argv] * 4), env=env)
        assert [d.returncode for d in done] == [0, 0, 0, 0]
        if sum(json.loads(d.stdout)["overlaps"] for d in done) > 0:
            break
    else:
        pytest.fail("4 writers under a broken lock found no overlap in 3 tries")


def test_flock_count_counts_a_marked_slot(tmp_path: Path) -> None:
    """An increment that finds the slot holding a value counts one overlap, and
    leaves the slot empty when it releases."""
    (tmp_path / "counter").write_text("0\n")
    (tmp_path / "owner").write_text("4242\n")
    done = run("flock_count.sh", "inc", tmp_path, "1")
    assert done.returncode == 0
    assert json.loads(done.stdout)["overlaps"] == 1
    assert (tmp_path / "owner").read_text() == ""
    assert (tmp_path / "counter").read_text() == "1\n"


def test_flock_count_needs_the_owner_slot(tmp_path: Path) -> None:
    (tmp_path / "counter").write_text("0\n")
    done = run("flock_count.sh", "inc", tmp_path, "1")
    assert done.returncode == 1
    assert "owner: No such file or directory" in done.stderr


@pytest.mark.parametrize(
    ("argv", "stderr"),
    [
        (["inc", "D"], "usage: flock_count.sh inc DIR OPS [--mode lock|early]"),
        (["dec", "D", "1"], "usage: flock_count.sh inc DIR OPS [--mode lock|early]"),
        (
            ["inc", "D", "1", "--mode", "fcntl"],
            "usage: flock_count.sh inc DIR OPS [--mode lock|early]",
        ),
        (["inc", "D", "0"], "flock_count.sh: OPS must be 1 to 999999999"),
    ],
)
def test_flock_count_usage(argv: list[str], stderr: str) -> None:
    done = run("flock_count.sh", *argv)
    assert (done.returncode, done.stderr) == (2, f"{stderr}\n")


def census(db: Path) -> tuple[str, int, list[tuple[int, int, int]], str]:
    with sqlite3.connect(db) as conn:
        [(integrity,)] = conn.execute("PRAGMA integrity_check")
        [(counter,)] = conn.execute("SELECT n FROM counter WHERE id = 0")
        rows = list(
            conn.execute("SELECT rank, i, length(body) FROM rows ORDER BY rank, i")
        )
        [(journal,)] = conn.execute("PRAGMA journal_mode")
    return integrity, counter, rows, journal


@pytest.mark.parametrize("journal", ["wal", "delete"])
@pytest.mark.parametrize(
    "slow_baseline", [False, True], ids=["normal", "slow-baseline"]
)
def test_sqlite_txn_stream(tmp_path: Path, journal: str, slow_baseline: bool) -> None:
    sqlite = shutil.which("sqlite3")
    if sqlite is None:
        pytest.skip("sqlite3 is not on PATH")
    env = None
    if slow_baseline:
        # The pragma-only runs, the baseline among them, sleep 1 s, so the
        # baseline can outlast the transactions.
        env = fake(
            tmp_path / "bin",
            "sqlite3",
            f"""import subprocess, sys, time
sql = sys.stdin.buffer.read()
if sql.startswith(b"PRAGMA") and b"COMMIT" not in sql:
    time.sleep(1)
argv = [{str(Path(sqlite).absolute())!r}, *sys.argv[1:]]
sys.exit(subprocess.run(argv, input=sql).returncode)
""",
        )
    db = tmp_path / "db"
    done = run("sqlite_txn.sh", "txns", db, "20", "64", journal, "full", env=env)
    doc = json.loads(done.stdout)
    assert (done.returncode, done.stderr) == (0, "")
    assert (doc["tool"], doc["format"], doc["writer"], doc["txns"]) == (
        "sqlite_txn.sh",
        1,
        0,
        20,
    )
    assert doc["per_txn_ns"] == (doc["wall_ns"] - doc["baseline_ns"]) // 20
    if slow_baseline:
        assert doc["baseline_ns"] >= 10**9
    assert census(db) == ("ok", 20, [(0, i, 64) for i in range(20)], journal)
    done = run("sqlite_txn.sh", "txns", db, "3", "16", journal, "full", "--writer", "7")
    assert (done.returncode, json.loads(done.stdout)["writer"]) == (0, 7)
    assert census(db)[1:3] == (
        23,
        [(0, i, 64) for i in range(20)] + [(7, i, 16) for i in range(3)],
    )


# A stand-in for sqlite3 that appends its arguments and its stdin to `log`.
FAKE_SQLITE3 = """import sys
with open({log!r}, "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n" + sys.stdin.read() + "--\\n")
"""


@pytest.mark.parametrize(("flags", "writer"), [([], 0), (["--writer", "5"], 5)])
def test_sqlite_txn_statements(tmp_path: Path, flags: list[str], writer: int) -> None:
    log = tmp_path / "log"
    env = fake(tmp_path / "bin", "sqlite3", FAKE_SQLITE3.format(log=str(log)))
    db = tmp_path / "db"
    db.touch()
    done = run("sqlite_txn.sh", "txns", db, "2", "64", "wal", "full", *flags, env=env)
    pragmas = (
        "PRAGMA busy_timeout = 30000;\n"
        "PRAGMA journal_mode = wal;\n"
        "PRAGMA synchronous = full;\n"
    )
    txns = "".join(
        "BEGIN IMMEDIATE;\nUPDATE counter SET n = n + 1 WHERE id = 0;\n"
        f"INSERT INTO rows VALUES ({writer}, {i}, randomblob(64));\nCOMMIT;\n"
        for i in range(2)
    )
    assert (done.returncode, json.loads(done.stdout)["writer"]) == (0, writer)
    assert (
        log.read_text()
        == f"-bail {db}\n{pragmas}--\n" * 2 + f"-bail {db}\n{pragmas}{txns}--\n"
    )


@pytest.mark.parametrize(
    ("ids", "writer"),
    [
        (
            {
                "XCHECK_ID": "3",
                "PMI_RANK": "1",
                "OMPI_COMM_WORLD_RANK": "2",
                "SLURM_PROCID": "4",
            },
            3,
        ),
        ({"PMI_RANK": "1", "OMPI_COMM_WORLD_RANK": "2", "SLURM_PROCID": "4"}, 1),
        ({"OMPI_COMM_WORLD_RANK": "2", "SLURM_PROCID": "4"}, 2),
        ({"SLURM_PROCID": "4"}, 4),
    ],
)
def test_sqlite_txn_env_writer(
    tmp_path: Path, ids: dict[str, str], writer: int
) -> None:
    log = tmp_path / "log"
    env = fake(tmp_path / "bin", "sqlite3", FAKE_SQLITE3.format(log=str(log)))
    db = tmp_path / "db"
    db.touch()
    clean = dict.fromkeys(
        ("XCHECK_ID", "PMI_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID"), ""
    )
    argv = ["txns", db, "1", "64", "wal", "full", "--writer", "env"]
    done = run("sqlite_txn.sh", *argv, env={**env, **clean, **ids})
    assert (done.returncode, json.loads(done.stdout)["writer"]) == (0, writer)
    assert f"INSERT INTO rows VALUES ({writer}, 0, randomblob(64));" in log.read_text()


# A stand-in for sqlite3. The stream's process, given -bail, logs the last line
# it reads on stdin. Given the transactions, the stream waits up to `hang_s`
# seconds for `readers` readers to log their start. The stream then fails the
# transactions when the log's directory holds `fail`. A reader logs its pid and
# the first transaction on its stdin, keeps reading, and logs its pid again 0.3 s
# after a SIGTERM, as it ends.
FAKE_SQLITE3_READERS = """import os, pathlib, signal, sys, time
log = pathlib.Path({log!r})
def note(line):
    with open(log, "a") as f:
        f.write(line + "\\n")
if sys.argv[1] == "-bail":
    sql = sys.stdin.read()
    note("stream " + sql.splitlines()[-1])
    if "COMMIT" in sql:
        deadline = time.monotonic() + {hang_s}
        while time.monotonic() < deadline:
            starts = sum(line.startswith("start ") for line in log.read_text().splitlines())
            if starts >= {readers}:
                break
            time.sleep(0.01)
        if (log.parent / "fail").exists():
            sys.exit(1)
else:
    def stop(signum, frame):
        time.sleep(0.3)
        note(f"end {{os.getpid()}}")
        sys.exit(0)
    signal.signal(signal.SIGTERM, stop)
    note(f"start {{os.getpid()}} {{sys.stdin.readline().strip()}}")
    while sys.stdin.readline():
        time.sleep(0.01)
"""
READ_SQL = (
    "BEGIN; SELECT CAST(n AS INTEGER) FROM counter WHERE id = 0; "
    "SELECT rank, i, body FROM rows ORDER BY rowid DESC LIMIT 1; COMMIT;"
)


def reader_lines(log: Path) -> tuple[list[str], set[str], list[str]]:
    """The stream's lines of FAKE_SQLITE3_READERS's log, the readers' pids and
    transactions as they started, and the pids of the readers that ended."""
    lines = log.read_text().splitlines()
    streams = [line for line in lines if line.startswith("stream ")]
    starts = {line.split(" ", 1)[1] for line in lines if line.startswith("start ")}
    ends = [line.split()[1] for line in lines if line.startswith("end ")]
    return streams, starts, ends


def test_sqlite_txn_readers(tmp_path: Path) -> None:
    log = tmp_path / "log"
    env = fake(
        tmp_path / "bin",
        "sqlite3",
        FAKE_SQLITE3_READERS.format(log=str(log), readers=3, hang_s=RUN_TIMEOUT_S / 2),
    )
    db = tmp_path / "db"
    db.touch()
    argv = ["txns", db, "2", "64", "wal", "full", "--readers", "3"]
    done = run("sqlite_txn.sh", *argv, env=env)
    assert (done.returncode, done.stderr) == (0, "")
    streams, starts, ends = reader_lines(log)
    assert streams == ["stream PRAGMA synchronous = full;"] * 2 + ["stream COMMIT;"]
    # The EXIT trap stops the readers after the script prints its document.
    # Each reader's yes holds stderr open until that reader exits, so run()
    # waits for all three to log their end.
    assert {start.split(" ", 1)[1] for start in starts} == {READ_SQL}
    assert sorted(start.split()[0] for start in starts) == sorted(ends)
    assert len(ends) == 3
    lines = log.read_text().splitlines()
    first = min(i for i, line in enumerate(lines) if line.startswith("start "))
    assert lines.index(streams[0]) < first


def test_sqlite_txn_failure_stops_the_readers(tmp_path: Path) -> None:
    log = tmp_path / "log"
    env = fake(
        tmp_path / "bin",
        "sqlite3",
        FAKE_SQLITE3_READERS.format(log=str(log), readers=2, hang_s=RUN_TIMEOUT_S / 2),
    )
    (tmp_path / "fail").touch()
    db = tmp_path / "db"
    db.touch()
    argv = ["txns", db, "2", "64", "wal", "full", "--readers", "2"]
    done = run("sqlite_txn.sh", *argv, env=env)
    assert (done.returncode, done.stdout) == (1, "")
    starts = reader_lines(log)[1]
    assert len(starts) == 2
    deadline = time.monotonic() + HANG_S
    while len(reader_lines(log)[2]) < 2 and time.monotonic() < deadline:
        time.sleep(0.1)
    assert sorted(start.split()[0] for start in starts) == sorted(reader_lines(log)[2])


@pytest.mark.skipif(shutil.which("sqlite3") is None, reason="sqlite3 is not on PATH")
@pytest.mark.parametrize("journal", ["wal", "delete"])
def test_sqlite_txn_stream_with_readers(tmp_path: Path, journal: str) -> None:
    db = tmp_path / "db"
    argv = ["txns", db, "20", "64", journal, "full", "--readers", "4"]
    done = run("sqlite_txn.sh", *argv)
    assert (done.returncode, done.stderr) == (0, "")
    assert json.loads(done.stdout)["txns"] == 20
    assert census(db) == ("ok", 20, [(0, i, 64) for i in range(20)], journal)


@pytest.mark.skipif(shutil.which("sqlite3") is None, reason="sqlite3 is not on PATH")
def test_sqlite_txn_failure(tmp_path: Path) -> None:
    db = tmp_path / "db"
    db.write_bytes(b"not a database " * 10)
    done = run("sqlite_txn.sh", "txns", db, "2", "64", "wal", "full")
    assert (done.returncode, done.stdout) == (1, "")
    # Newer sqlite3 shells add the result code, as in "file is not a database (26)".
    assert re.fullmatch(
        rf"sqlite_txn.sh: sqlite3 on {re.escape(str(db))} failed: "
        r"(.*: )?file is not a database( \(26\))?\n",
        done.stderr,
    ), done.stderr


@pytest.mark.skipif(shutil.which("sqlite3") is None, reason="sqlite3 is not on PATH")
def test_sqlite_txn_create_failure(tmp_path: Path) -> None:
    db = tmp_path / "missing" / "db"
    done = run("sqlite_txn.sh", "txns", db, "2", "64", "wal", "full")
    assert (done.returncode, done.stdout) == (1, "")
    assert re.fullmatch(
        rf"sqlite_txn.sh: sqlite3 on {re.escape(str(db))} failed: "
        r"(.*: )?unable to open database file( \(14\))?\n",
        done.stderr,
    ), done.stderr


SQLITE_USAGE = (
    "usage: sqlite_txn.sh txns DB COUNT ROW_SIZE wal|delete full|normal"
    " [--writer ID|env] [--readers N]"
)


@pytest.mark.parametrize(
    ("argv", "stderr"),
    [
        (["txns", "D", "1", "64", "wal"], SQLITE_USAGE),
        (["txn", "D", "1", "64", "wal", "full"], SQLITE_USAGE),
        (["txns", "D", "1", "64", "wal", "full", "--writer"], SQLITE_USAGE),
        (["txns", "D", "1", "64", "wal", "full", "--fast"], SQLITE_USAGE),
        (["txns", "D", "1", "64", "wal", "full", "--readers"], SQLITE_USAGE),
        (
            ["txns", "D", "1", "64", "wal", "full", "--readers", "100"],
            "sqlite_txn.sh: N must be 0 to 99",
        ),
        (
            ["txns", "D", "1", "64", "wal", "full", "--readers", "04"],
            "sqlite_txn.sh: N must be 0 to 99",
        ),
        (
            ["txns", "D", "0", "64", "wal", "full"],
            "sqlite_txn.sh: COUNT must be 1 to 999999999",
        ),
        (
            ["txns", "D", "1", "0", "wal", "full"],
            "sqlite_txn.sh: ROW_SIZE must be 1 to 999999999",
        ),
        (
            ["txns", "D", "1", "64", "memory", "full"],
            "sqlite_txn.sh: JOURNAL must be wal or delete",
        ),
        (
            ["txns", "D", "1", "64", "wal", "off"],
            "sqlite_txn.sh: SYNC must be full or normal",
        ),
        (
            ["txns", "D", "1", "64", "wal", "full", "--writer", "-1"],
            "sqlite_txn.sh: ID must be 0 to 999999999",
        ),
        (
            ["txns", "D", "1", "64", "wal", "full", "--writer", "08"],
            "sqlite_txn.sh: ID must be 0 to 999999999",
        ),
        (
            ["txns", "D", "1", "64", "wal", "full", "--writer", "env"],
            (
                "sqlite_txn.sh: ID env needs XCHECK_ID, PMI_RANK, OMPI_COMM_WORLD_RANK,"
                " or SLURM_PROCID"
            ),
        ),
    ],
)
def test_sqlite_txn_usage(argv: list[str], stderr: str) -> None:
    clean = dict.fromkeys(
        ("XCHECK_ID", "PMI_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID"), ""
    )
    done = run("sqlite_txn.sh", *argv, env=clean)
    assert (done.returncode, done.stderr) == (2, f"{stderr}\n")


def test_tail_follow_local(tmp_path: Path) -> None:
    f = tmp_path / "log"
    with ThreadPoolExecutor(1) as pool:
        reader = pool.submit(run, "tail_follow.sh", "reader", f, "5", "2", "64", "600")
        writer = run("tail_follow.sh", "writer", f, "5", "2", "64", "0.1")
        read = reader.result()
    w: dict[str, Any] = json.loads(writer.stdout)
    r: dict[str, Any] = json.loads(read.stdout)
    assert (writer.returncode, read.returncode) == (0, 0)
    assert [g for g, _ in w["published"]] == [0, 1, 2, 3, 4]
    assert [g for g, _ in r["seen"]] == [0, 1, 2, 3, 4]
    assert (r["tool"], r["role"], r["missed"], r["torn"], r["generations"]) == (
        "tail_follow.sh",
        "reader",
        0,
        0,
        5,
    )
    # The writer stamps a generation after its last write returns, so a reader may
    # see it first, but never before the writer stamped the generation before it.
    seen = [t for _, t in r["seen"]]
    published = [t for _, t in w["published"]]
    assert all(s >= p for s, p in zip(seen[1:], published)), (seen, published)
    want = [f"G{g:06d}:P{p:03d}:".ljust(63, "x") for g in range(5) for p in range(2)]
    assert f.read_text().splitlines() == want


def test_tail_follow_env_roles(tmp_path: Path) -> None:
    """Rank 0 writes and every other rank reads, as one launch of `env` starts
    them."""
    f = tmp_path / "log"
    argv = ["env", f, "3", "2", "64", "0.1", "600"]
    with ThreadPoolExecutor(2) as pool:
        ranks = [
            pool.submit(run, "tail_follow.sh", *argv, env={"XCHECK_ID": str(i)})
            for i in (1, 0)
        ]
        reader, writer = (r.result() for r in ranks)
    r = json.loads(reader.stdout)
    assert (writer.returncode, reader.returncode) == (0, 0)
    assert [g for g, _ in json.loads(writer.stdout)["published"]] == [0, 1, 2]
    assert (r["role"], r["missed"], r["generations"]) == ("reader", 0, 3)


@pytest.mark.parametrize(
    "env",
    [
        {"XCHECK_ID": "0", "PMI_RANK": "1", "OMPI_COMM_WORLD_RANK": "1"},
        {"PMI_RANK": "0", "OMPI_COMM_WORLD_RANK": "1", "SLURM_PROCID": "1"},
        {"OMPI_COMM_WORLD_RANK": "0", "SLURM_PROCID": "1"},
        {"SLURM_PROCID": "0"},
    ],
)
def test_tail_follow_env_rank(tmp_path: Path, env: dict[str, str]) -> None:
    """The first rank variable set decides the role, so each of these writes."""
    clean = dict.fromkeys(
        ("XCHECK_ID", "PMI_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID"), ""
    )
    argv = ["env", tmp_path / "log", "1", "1", "64", "0", "1"]
    done = run("tail_follow.sh", *argv, env={**clean, **env})
    assert (done.returncode, json.loads(done.stdout)["role"]) == (0, "writer")


# A stand-in for coreutils sync that appends its arguments to `log`.
FAKE_SYNC = """import sys
with open({log!r}, "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n")
"""


@pytest.mark.parametrize(
    ("flush", "calls"),
    [
        ([], ""),
        (["none"], ""),
        (["fdatasync"], "--data F\n" * 2),
        (["fsync"], "F\n" * 2),
    ],
)
def test_tail_follow_flush(tmp_path: Path, flush: list[str], calls: str) -> None:
    log = tmp_path / "sync.log"
    log.touch()
    env = fake(tmp_path / "bin", "sync", FAKE_SYNC.format(log=str(log)))
    f = tmp_path / "F"
    done = run("tail_follow.sh", "writer", f, "2", "1", "14", "0", *flush, env=env)
    assert done.returncode == 0
    assert log.read_text() == calls.replace("F", str(f))


def test_tail_follow_reader_counts_torn_and_missed(tmp_path: Path) -> None:
    """Generation 1 gets post 0 twice, and generation 2 gets post 1 one byte short
    and post 2 of 2, so neither is seen."""
    f = tmp_path / "log"
    lines = [
        "G000000:P000:xx",
        "G000000:P001:xx",
        "G000001:P000:xx",
        "G000001:P0",
        "G000001:P000:xx",
        "G000002:P000:yy",
        "G000002:P000:xx",
        "G000002:P001:x",
        "G000002:P002:xx",
    ]
    f.write_text("".join(f"{line}\n" for line in lines))
    log = tmp_path / "argv"
    env = fake(
        tmp_path / "bin",
        "tail",
        f"""import json, sys
from pathlib import Path
Path({str(log)!r}).write_text(json.dumps(sys.argv[1:]))
sys.stdout.buffer.write(Path(sys.argv[-1]).read_bytes())
""",
    )
    done = run("tail_follow.sh", "reader", f, "3", "2", "16", "600", env=env)
    doc = json.loads(done.stdout)
    assert done.returncode == 0
    assert json.loads(log.read_text()) == ["-F", "-s", "0.1", "-n", "+1", str(f)]
    assert ([g for g, _ in doc["seen"]], doc["missed"], doc["torn"]) == ([0], 2, 3)


TAIL_USAGE = (
    "usage: tail_follow.sh writer FILE GENERATIONS POSTS POST_SIZE INTERVAL_S"
    " [none|fdatasync|fsync]\n"
    "       tail_follow.sh reader FILE GENERATIONS POSTS POST_SIZE TIMEOUT_S [SLEEP_S]\n"
    "       tail_follow.sh env FILE GENERATIONS POSTS POST_SIZE INTERVAL_S TIMEOUT_S"
)


@pytest.mark.parametrize(
    ("argv", "stderr"),
    [
        (["writer", "F", "1", "1", "64"], TAIL_USAGE),
        (["follow", "F", "1", "1", "64", "1"], TAIL_USAGE),
        (["writer", "F", "1", "1", "64", "1", "sync"], TAIL_USAGE),
        (["env", "F", "1", "1", "64", "1"], TAIL_USAGE),
        (
            ["env", "F", "1", "1", "64", "1", "1"],
            (
                "tail_follow.sh: ROLE env needs XCHECK_ID, PMI_RANK, "
                "OMPI_COMM_WORLD_RANK, or SLURM_PROCID"
            ),
        ),
        (
            ["writer", "F", "0", "1", "64", "1"],
            "tail_follow.sh: GENERATIONS must be 1 to 999999",
        ),
        (
            ["writer", "F", "1", "1000", "64", "1"],
            "tail_follow.sh: POSTS must be 1 to 999",
        ),
        (
            ["writer", "F", "1", "08", "64", "1"],
            "tail_follow.sh: POSTS must be 1 to 999",
        ),
        (
            ["reader", "F", "1", "1", "13", "1"],
            "tail_follow.sh: POST_SIZE must be 14 to 4096",
        ),
        (
            ["writer", "F", "1", "1", "64", "1s"],
            "tail_follow.sh: INTERVAL_S must be a number of seconds",
        ),
        (
            ["reader", "F", "1", "1", "64", "-1"],
            "tail_follow.sh: TIMEOUT_S must be a number of seconds",
        ),
        (
            ["reader", "F", "1", "1", "64", "0"],
            "tail_follow.sh: TIMEOUT_S must be above 0",
        ),
        (
            ["reader", "F", "1", "1", "64", "0.00"],
            "tail_follow.sh: TIMEOUT_S must be above 0",
        ),
        (
            ["reader", "F", "1", "1", "64", "1", "x"],
            "tail_follow.sh: SLEEP_S must be a number of seconds",
        ),
    ],
)
def test_tail_follow_usage(argv: list[str], stderr: str) -> None:
    clean = dict.fromkeys(
        ("XCHECK_ID", "PMI_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID"), ""
    )
    done = run("tail_follow.sh", *argv, env=clean)
    assert (done.returncode, done.stderr) == (2, f"{stderr}\n")


RANK_VARIABLES = ("XCHECK_ID", "PMI_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID")
POLL_USAGE = (
    "usage: visibility_poll.sh DIR ROUNDS EVENT PATTERN START GAP_S TIMEOUT_S\n"
)


START = "START"
"""The `START` of a `visibility_poll.sh` argv that `poll_at` gives once every
process has started."""
_AT_START = (
    'printf . >&"$READY"; IFS= read -r start <&"$GO"; a=(); '
    'for x in "$@"; do [[ $x == START ]] && x=$start; a+=("$x"); done; '
    'HELD_START=$start BASH_ENV=${CLOCK-} exec bash "${a[@]}"'
)
HELD_CLOCK = r"""
unset EPOCHREALTIME
_now=$(((HELD_START - 2) * 1000000))
_rank=${XCHECK_ID:-${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-${SLURM_PROCID:-}}}}
_waits=0
exec {_c2p}<>"$C2P" {_p2c}<>"$P2C"
_show() {
    printf -v EPOCHREALTIME '%d.%06d' $((_now / 1000000)) $((_now % 1000000))
}
_tick() {
    _now=$((_now + 1000))
    if [[ -n ${CHANGE-} && ! -e $CHANGE ]] &&
        ((_now >= HELD_START * 1000000 + CHANGE_US)); then
        : >"$CHANGE"
    fi
    _show
}
read() {
    if [[ $_rank == 0 ]]; then
        printf . >&"$_c2p"
        builtin read -r -N 1 -u "$_p2c" _
    elif ((_waits == 0)); then
        builtin read -r -N 1 -u "$_c2p" _
    elif ((_waits % 2)); then
        printf . >&"$_p2c"
        builtin read -r -N 1 -u "$_c2p" _
    fi
    _waits=$((_waits + 1))
    _now=$((_now + 10#${2/./}))
    _show
    return 1
}
_show
trap _tick DEBUG
if [[ $_rank == 0 ]]; then
    trap 'printf . >&"$_c2p"' EXIT
fi
"""
"""Bash that `poll_at` puts before `visibility_poll.sh`, through `BASH_ENV`, to hold
it on a clock of its own. `EPOCHREALTIME` becomes a plain variable that starts 2 s
before `HELD_START`, and each command moves it 1 ms. The script's one `read`, its
timed wait, becomes a function that moves the clock by the wait and returns as a
timed-out read would. At those waits the changer and the poller take turns
through two FIFOs, `C2P` and `P2C`. The changer tells the poller when it has set
up and after each change, and waits until the poller has primed before it makes
each change. The poller waits for the setup at its first wait, and at each wait
before a first try tells the changer it primed and waits to hear of the change.
With `CHANGE` set, the clock creates that file once it reads `CHANGE_US` us past
`HELD_START`. The turns hold only while no wait is skipped, and the script skips
a wait whose time the clock has passed. The poller's wait before a round's first
try ends `GAP_S` - 1 s before the next round's priming wait is due. A round that
the poller misses tries until `TIMEOUT_S` has passed since that wait ended, and
its last commands and the next round's first ones move the clock less than 11 ms
more, so every wait stays above 0 when `GAP_S` exceeds `TIMEOUT_S` + 1 s by at
least `HELD_MARGIN_US`, which `poll_at` checks. A skipped wait would shift the
turns and hang the run."""
HELD_MARGIN_US = 11_000


def poll_at(
    argv: list[object],
    ids: list[int],
    lead_s: int,
    held: Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int, list[subprocess.Popen[str]]]:
    """Start `visibility_poll.sh` with `argv` once per `XCHECK_ID` of `ids`, each
    in a session of its own and held in a bash that has started until every one
    has, and return the START that each then runs with in place of `START`,
    `lead_s` s after the last start in whole seconds, and the processes. A START
    taken before the starts let a start that a loaded host delayed make a round
    late. With `held`, a directory outside the script's DIR, each runs on
    `HELD_CLOCK`, whose file and FIFOs go there, with `env` added, so no host
    stall moves a reading. A held run whose `GAP_S` exceeds `TIMEOUT_S` + 1 s by
    less than `HELD_MARGIN_US` raises AssertionError before anything starts."""
    clock: dict[str, str] = {}
    if held is not None:
        gap_us, timeout_us = (round(float(str(a)) * 10**6) for a in argv[5:7])
        assert gap_us - timeout_us - 10**6 >= HELD_MARGIN_US, (
            f"GAP_S {argv[5]} and TIMEOUT_S {argv[6]} leave HELD_CLOCK less than "
            f"{HELD_MARGIN_US} us before a round's priming wait"
        )
        (held / "clock.sh").write_text(HELD_CLOCK)
        for fifo in ("c2p", "p2c"):
            os.mkfifo(held / fifo)
        clock = {
            "CLOCK": str(held / "clock.sh"),
            "C2P": str(held / "c2p"),
            "P2C": str(held / "p2c"),
            **(env or {}),
        }
    procs, readies, gos = [], [], []
    for i in ids:
        ready, tell = os.pipe()
        go, give = os.pipe()
        procs.append(
            subprocess.Popen(
                ["bash", "-c", _AT_START, "bash", str(XCHECK / "visibility_poll.sh")]
                + [str(a) for a in argv],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={
                    **os.environ,
                    **clock,
                    "XCHECK_ID": str(i),
                    "READY": str(tell),
                    "GO": str(go),
                },
                pass_fds=(tell, go),
                start_new_session=True,
            )
        )
        os.close(tell)
        os.close(go)
        readies.append(ready)
        gos.append(give)
    for ready in readies:
        os.read(ready, 1)
        os.close(ready)
    start = int(time.time()) + lead_s
    for give in gos:
        os.write(give, f"{start}\n".encode())
        os.close(give)
    return start, procs


def poll_done(procs: list[subprocess.Popen[str]]) -> list[dict[str, Any]]:
    """Wait for each of `procs` as `run` does, check that it exited 0 and wrote no
    error, and return its document."""
    done = []
    for proc in procs:
        try:
            out, err = proc.communicate(timeout=120)
        except BaseException:
            os.killpg(proc.pid, signal.SIGKILL)
            raise
        done.append((proc.returncode, err, out))
    assert [(code, err) for code, err, _ in done] == [(0, "")] * len(procs)
    return [json.loads(out) for _, _, out in done]


def poll_ranks(
    d: Path, *argv: object, held: Path | None = None
) -> list[dict[str, Any]]:
    """Run `visibility_poll.sh` on `d` as rank 0 and rank 1 at once, with a `START`
    2 s after both started, on `HELD_CLOCK` with `held`, and return each rank's
    document."""
    return poll_done(poll_at([d, *argv], [0, 1], 2, held)[1])


@contextlib.contextmanager
def changer_side(held: Path) -> Iterator[None]:
    """Take the changer's side of the FIFOs of `HELD_CLOCK` in `held` for a poller
    of one round: tell it at once of the setup and of the change, and hold `C2P`
    open for the block, so the bytes stay there until the poller has opened it.
    The poller's byte stays in `P2C`."""
    fd = os.open(held / "c2p", os.O_RDWR)
    try:
        os.write(fd, b"..")
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def poller_side(held: Path) -> Iterator[None]:
    """Take the poller's side of the FIFOs of `HELD_CLOCK` in `held` for a changer
    of one round: wait for its setup, within `HANG_S`, run the block, and then
    tell it the poller primed, so it makes its change."""
    fd = os.open(held / "c2p", os.O_RDWR)
    try:
        ready, _, _ = select.select([fd], [], [], HANG_S)
        assert ready, f"the changer told of no setup in {HANG_S} s"
        os.read(fd, 1)
    finally:
        os.close(fd)
    yield
    fd = os.open(held / "p2c", os.O_RDWR)
    try:
        os.write(fd, b".")
    finally:
        os.close(fd)


@pytest.mark.parametrize(
    ("gap", "refused"), [("1.011", True), ("1.011001", False)], ids=["under", "at"]
)
def test_held_clock_makes_every_wait_at_its_margin(
    tmp_path: Path, gap: str, refused: bool
) -> None:
    """A gated poll misses each round of a nested create, and with a `TIMEOUT_S` of
    1 us a missed round moves the clock 10.999 ms past `TIMEOUT_S` before the next
    round's priming wait, the most it can. At `GAP_S` = `TIMEOUT_S` + 1 s +
    `HELD_MARGIN_US` the poller still makes that wait, with 1 us left, so both ranks
    finish their three rounds. At 1 us less the poller would skip it and the changer
    would wait for a turn that never comes, so `poll_at` refuses that run."""
    d = tmp_path / "d"
    d.mkdir()
    argv = [d, 3, "nested_create", "dirmtime", START, gap, "0.000001"]
    if refused:
        with pytest.raises(AssertionError, match="leave HELD_CLOCK less than"):
            poll_at(argv, [], 2, tmp_path)
    else:
        changer, poller = poll_done(poll_at(argv, [0, 1], 2, tmp_path)[1])
        assert (changer["rounds"], changer["late"]) == (3, 0)
        got = (poller["first_try_stale"], poller["missed"], poller["late"])
        assert got == (3, 3, 0)


@pytest.mark.parametrize(
    ("event", "pattern", "missed"),
    [
        ("create", "stat", 0),
        ("nested_create", "stat", 0),
        ("delete", "stat", 0),
        ("touch", "stat", 0),
        ("nested_create", "dirmtime", 2),
    ],
)
def test_visibility_poll_local(
    tmp_path: Path, event: str, pattern: str, missed: int
) -> None:
    """On one host the poller sees each change at its first try, but a create in
    `sub/` never moves the directory's mtime, so the gated poll misses each one.
    Both ranks run on `HELD_CLOCK`, so a host stall makes no round late."""
    d = tmp_path / "d"
    d.mkdir()
    changer, poller = poll_ranks(d, 2, event, pattern, START, 1.6, 0.5, held=tmp_path)
    assert changer == {
        "tool": "visibility_poll.sh",
        "format": 1,
        "role": "changer",
        "rounds": 2,
        "late": 0,
    }
    assert poller == {
        "tool": "visibility_poll.sh",
        "format": 1,
        "role": "poller",
        "event": event,
        "pattern": pattern,
        "rounds": 2,
        "first_try_stale": missed,
        "missed": missed,
        "late": 0,
    }
    left = {
        "create": ["n0", "n1"],
        "nested_create": ["sub"],
        "delete": [],
        "touch": ["m"],
    }
    assert sorted(p.name for p in d.iterdir()) == left[event]
    if event == "touch":
        assert (d / "m").stat().st_mtime == 1000000002


def test_visibility_poll_dirmtime_gate(tmp_path: Path) -> None:
    """A poller alone, gating on the directory's mtime, never looks while the mtime
    stays as it was at its priming, even at a mtime in the future and with the file
    there."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "n0").touch()
    os.utime(tmp_path, (4000000000, 4000000000))
    argv = [tmp_path, "1", "nested_create", "dirmtime", "0", "1.6", "0.5"]
    done = run("visibility_poll.sh", *argv, env={"XCHECK_ID": "1"})
    doc = json.loads(done.stdout)
    assert (doc["first_try_stale"], doc["missed"]) == (1, 1)


def test_visibility_poll_change_after_first_try(tmp_path: Path) -> None:
    """A change that lands after the poller's first try and before its timeout is
    stale at the first try and seen, not missed. The poller runs on
    `HELD_CLOCK`, which creates `n0` 1.2 s past START, after the first try at
    0.5 s and within the 2 s timeout, and the test takes the changer's side."""
    d = tmp_path / "d"
    d.mkdir()
    argv = [d, "1", "create", "stat", START, "4", "2"]
    change = {"CHANGE": str(d / "n0"), "CHANGE_US": "1200000"}
    _, procs = poll_at(argv, [1], 1, tmp_path, change)
    with changer_side(tmp_path):
        (doc,) = poll_done(procs)
    assert (doc["first_try_stale"], doc["missed"], doc["late"]) == (1, 0, 0)


def test_visibility_poll_touch_setup(tmp_path: Path) -> None:
    """Before the first round the changer gives `m` the mtime 1000000000 s, which
    the poller's reference holds at the priming of round 0. The changer runs on
    `HELD_CLOCK`, and the test takes the poller's side, reading the mtime once
    the changer told of its setup and before it lets the changer go on."""
    d = tmp_path / "d"
    d.mkdir()
    _, procs = poll_at([d, "1", "touch", "stat", START, "1.6", "0.5"], [0], 3, tmp_path)
    with poller_side(tmp_path):
        before = (d / "m").stat().st_mtime
    poll_done(procs)
    assert (before, (d / "m").stat().st_mtime) == (1000000000, 1000000001)


def test_visibility_poll_late(tmp_path: Path) -> None:
    """A START already past makes every round of both ranks late."""
    start = int(time.time()) - 60
    changer, poller = poll_ranks(tmp_path, 2, "create", "stat", start, 1.6, 0.5)
    assert (changer["late"], poller["late"]) == (2, 2)


@pytest.mark.parametrize(
    "env",
    [
        {"XCHECK_ID": "0", "PMI_RANK": "1", "OMPI_COMM_WORLD_RANK": "1"},
        {"PMI_RANK": "0", "OMPI_COMM_WORLD_RANK": "1", "SLURM_PROCID": "1"},
        {"OMPI_COMM_WORLD_RANK": "0", "SLURM_PROCID": "1"},
        {"SLURM_PROCID": "0"},
    ],
)
def test_visibility_poll_rank(tmp_path: Path, env: dict[str, str]) -> None:
    """The first rank variable set decides the role, so each of these changes."""
    done = run(
        "visibility_poll.sh",
        *[tmp_path, "1", "create", "stat", "0", "1.6", "0.5"],
        env={**dict.fromkeys(RANK_VARIABLES, ""), **env},
    )
    assert (done.returncode, json.loads(done.stdout)["role"]) == (0, "changer")


def test_visibility_poll_changer_fails(tmp_path: Path) -> None:
    """The changer exits 1 when it cannot make its file."""
    done = run(
        "visibility_poll.sh",
        *[tmp_path / "gone", "1", "create", "stat", "0", "1.6", "0.5"],
        env={"XCHECK_ID": "0"},
    )
    assert (done.returncode, done.stdout) == (1, "")


@pytest.mark.parametrize(
    ("argv", "stderr"),
    [
        (["d", "1", "create", "stat", "0", "1.6"], POLL_USAGE),
        (["d", "0", "create", "stat", "0", "1.6", "0.5"], "ROUNDS must be 1 to 999999"),
        (
            ["d", "01", "create", "stat", "0", "1.6", "0.5"],
            "ROUNDS must be 1 to 999999",
        ),
        (["d", "1", "rename", "stat", "0", "1.6", "0.5"], POLL_USAGE),
        (["d", "1", "create", "open", "0", "1.6", "0.5"], POLL_USAGE),
        (
            ["d", "1", "create", "dirmtime", "0", "1.6", "0.5"],
            "PATTERN dirmtime needs EVENT nested_create",
        ),
        (
            ["d", "1", "create", "stat", "-1", "1.6", "0.5"],
            "START must be a number of seconds",
        ),
        (
            ["d", "1", "create", "stat", "0", "01.6", "0.5"],
            "GAP_S must be a number of seconds",
        ),
        (
            ["d", "1", "create", "stat", "0", "1.6", "0.1234567"],
            "TIMEOUT_S must be a number of seconds",
        ),
        (["d", "1", "create", "stat", "0", "1.6", "0.0"], "TIMEOUT_S must be above 0"),
        (
            ["d", "1", "create", "stat", "0", "1.5", "0.5"],
            "GAP_S must exceed TIMEOUT_S by more than 1 s",
        ),
    ],
)
def test_visibility_poll_usage(argv: list[str], stderr: str) -> None:
    done = run("visibility_poll.sh", *argv, env={"XCHECK_ID": "0"})
    if not stderr.startswith("usage:"):
        stderr = f"visibility_poll.sh: {stderr}\n"
    assert (done.returncode, done.stdout, done.stderr) == (2, "", stderr)


def test_visibility_poll_needs_a_rank() -> None:
    argv = ["d", "1", "create", "stat", "0", "1.6", "0.5"]
    done = run("visibility_poll.sh", *argv, env=dict.fromkeys(RANK_VARIABLES, ""))
    stderr = (
        "visibility_poll.sh: needs XCHECK_ID, PMI_RANK, OMPI_COMM_WORLD_RANK, or "
        "SLURM_PROCID\n"
    )
    assert (done.returncode, done.stderr) == (2, stderr)


# Stands in for hyperfine: runs each command once as hyperfine -N splits it, fails
# when one exits nonzero, and exports 2 ms for each command and 1 ms for true.
FAKE_HYPERFINE = """#!/bin/bash
while [[ $1 != --export-json ]]; do shift; done
out=$2
shift 2
results=()
for cmd in "$@"; do
    eval "$cmd" > /dev/null 2>&1 || { echo "$cmd exited $?" >&2; exit 1; }
    t=0.002
    [[ $cmd == true ]] && t=0.001
    results+=("{\\"measurements\\": [{\\"time_wall_clock\\": {\\"value\\": $t}}]}")
done
(IFS=,; echo "{\\"schema_version\\": 2, \\"results\\": [${results[*]}]}") > "$out"
"""


def tools_ctx(tmp_path: Path, tool: str) -> Ctx:
    run_dir, out = tmp_path / "run", tmp_path / "out"
    run_dir.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    return Ctx(tmp_path, out, run_dir, tool, (), 0)


def test_agent_tools_reference_runs_the_planned_calls(tmp_path: Path) -> None:
    """Every planned line of every warm agent.tools case exits 0 in the
    reference's clone and environment, and a clone of its repository holds one
    pack and no loose object, as a clone of the one agent.tools builds."""
    hyperfine = tmp_path / "bin" / "hyperfine"
    hyperfine.parent.mkdir()
    hyperfine.write_text(FAKE_HYPERFINE)
    hyperfine.chmod(0o755)
    ctx = tools_ctx(tmp_path, str(hyperfine))
    CASES["agent.tools/view-warm"].prepare(ctx)
    for cls in ("view", "search", "find", "list", "run", "test", "git", "edit"):
        case = CASES[f"agent.tools/{cls}-warm"]
        assert isinstance(case, RatioCase)
        assert case.tool_stat(ctx, False) == 1_000_000, cls
    assert sorted(p.name for p in ctx.run_dir.iterdir()) == [
        "home",
        "hub.git",
        "src",
        "src.manifest.json",
    ]
    git = ["git", "-c", "core.hooksPath=/dev/null"]
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path)}
    ws = tmp_path / "ws"
    subprocess.run(
        [*git, "clone", "--quiet", "--no-hardlinks", ctx.run_dir / "hub.git", ws],
        env=env,
        check=True,
    )
    counts = subprocess.run(
        [*git, "-C", ws, "count-objects", "-v"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    objects = dict(line.split(": ") for line in counts.splitlines())
    assert (objects["count"], objects["packs"]) == ("0", "1")


def test_agent_tools_hub_failure(tmp_path: Path) -> None:
    """A git failure while building the reference's repo fails the run."""
    ctx = tools_ctx(tmp_path, "hyperfine")
    (ctx.run_dir / "hub.git").write_text("")
    with pytest.raises(RunFailed, match=r"^git init .* exited 128"):
        CASES["agent.tools/view-warm"].prepare(ctx)


def board(path: Path, gen: int, posts: int, size: int = 32) -> None:
    """Make `path` hold generation `gen` of `copy_board.sh` whole, by a rename."""
    tmp = path.with_suffix(".new")
    tmp.write_text("".join(board_record(gen, p, size) for p in range(posts)))
    tmp.rename(path)


def board_record(gen: int, post: int, size: int = 32) -> str:
    return f"G{gen:06d}:P{post:06d}:".ljust(size - 1, "x") + "\n"


@pytest.mark.parametrize("change", ["same_size", "shrink"])
def test_copy_board_local(tmp_path: Path, change: str) -> None:
    """Rank 0 copies 5 generations over the board and rank 1 reads until it holds
    the last one."""
    f = tmp_path / "board"
    argv = [f, "5", "2", "32", change, "0.02", "20"]
    with ThreadPoolExecutor(2) as pool:
        ranks = [
            pool.submit(run, "copy_board.sh", *argv, env={"XCHECK_ID": str(i)})
            for i in (1, 0)
        ]
        reader, writer = (r.result() for r in ranks)
    assert (writer.returncode, reader.returncode) == (0, 0)
    assert json.loads(writer.stdout) == {
        "tool": "copy_board.sh",
        "format": 1,
        "role": "writer",
        "generations": 5,
    }
    r = json.loads(reader.stdout)
    assert (r["role"], r["older"], r["timed_out"]) == ("reader", 0, 0)
    assert r["reads"] >= 1
    assert f.read_text() == board_record(5, 0) + board_record(5, 1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["board"]


def test_copy_board_writer_generations(tmp_path: Path) -> None:
    """Under shrink generation g of 3 holds (4 - g) * POSTS records, so the writer
    leaves the last one at POSTS, and generation 0 at 4 * POSTS."""
    f = tmp_path / "board"
    env = {"XCHECK_ID": "0"}
    with ThreadPoolExecutor(1) as pool:
        writer = pool.submit(
            run, "copy_board.sh", f, "3", "2", "32", "shrink", "3", "5", env=env
        )
        while not f.exists():
            time.sleep(0.01)
        first = f.read_text()
        done = writer.result()
    assert done.returncode == 0
    assert first == "".join(board_record(0, p) for p in range(8))
    assert f.read_text() == board_record(3, 0) + board_record(3, 1)


@pytest.mark.parametrize(("change", "torn"), [("shrink", False), ("same_size", True)])
def test_copy_board_reader_counts_by_change(
    tmp_path: Path, change: str, torn: bool
) -> None:
    """Generation 1 of 3 holds 6 records of 2 posts under shrink and 2 under
    same_size, so 6 records are whole under shrink only, and no read holds the
    last generation."""
    f = tmp_path / "board"
    board(f, 1, 6)
    argv = [f, "3", "2", "32", change, "0", "600", "3"]
    done = run("copy_board.sh", *argv, env={"XCHECK_ID": "1"})
    assert done.returncode == 0, done.stderr
    r = json.loads(done.stdout)
    assert (r["reads"], r["torn"], r["older"], r["timed_out"]) == (
        3,
        3 if torn else 0,
        0,
        1,
    )


def test_copy_board_reader_counts_torn_and_older(tmp_path: Path) -> None:
    """A read of a cut record or of records of another generation is torn, one of
    a whole generation below an earlier one is older, and the reader stops at the
    first read of the last generation."""
    f, log = tmp_path / "board", tmp_path / "copy.log"
    board(f, 3, 2)
    log.touch()
    env = fake(tmp_path / "bin", "dd", FAKE_DD) | {
        "COPY_LOG": str(log),
        "XCHECK_ID": "1",
    }

    def wait_for_read(after: int) -> None:
        # The second dd starts only after the first has finished reading.
        deadline = time.monotonic() + HANG_S
        while not reader.done() and log.read_text().count("\n") < after + 2:
            assert time.monotonic() < deadline, "reader did not finish a board read"
            time.sleep(0.01)
        assert not reader.done(), "reader ended before the last board generation"

    with ThreadPoolExecutor(1) as pool:
        reader = pool.submit(
            run, "copy_board.sh", f, "4", "2", "32", "same_size", "0", "60", env=env
        )
        wait_for_read(0)
        board(f, 1, 2)
        wait_for_read(log.read_text().count("\n"))
        tmp = tmp_path / "cut"
        tmp.write_text(board_record(2, 0) + board_record(2, 1)[:-5])
        tmp.rename(f)
        wait_for_read(log.read_text().count("\n"))
        tmp.write_text(board_record(2, 0) + board_record(1, 1))
        tmp.rename(f)
        wait_for_read(log.read_text().count("\n"))
        board(f, 4, 2)
        r = json.loads(reader.result().stdout)
    assert r["torn"] >= 2
    assert r["older"] >= 1
    assert r["timed_out"] == 0


def test_copy_board_reader_stops_at_the_last_generation(tmp_path: Path) -> None:
    f = tmp_path / "board"
    board(f, 2, 3)
    done = run(
        "copy_board.sh",
        f,
        "2",
        "3",
        "32",
        "same_size",
        "0",
        "20",
        "3",
        env={"XCHECK_ID": "1"},
    )
    assert json.loads(done.stdout) == {
        "tool": "copy_board.sh",
        "format": 1,
        "role": "reader",
        "reads": 1,
        "torn": 0,
        "older": 0,
        "timed_out": 0,
    }


@pytest.mark.parametrize(
    "text", ["", (board_record(2, 0) + board_record(2, 1))[:-1]], ids=["empty", "cut"]
)
def test_copy_board_reader_counts_a_partial_board(tmp_path: Path, text: str) -> None:
    """A board just truncated, or one that lacks only its last newline, holds no
    whole generation."""
    f = tmp_path / "board"
    f.write_text(text)
    argv = [f, "2", "2", "32", "same_size", "0", "600", "3"]
    done = run("copy_board.sh", *argv, env={"XCHECK_ID": "1"})
    assert done.returncode == 0, done.stderr
    r = json.loads(done.stdout)
    assert (r["reads"], r["torn"], r["older"], r["timed_out"]) == (3, 3, 0, 1)


# A stand-in for dd that logs its arguments to `COPY_LOG` and copies its input file
# to stdout.
FAKE_DD = """import os, sys
open(os.environ["COPY_LOG"], "a").write(f"dd {sys.argv[1:]}\\n")
sys.stdout.buffer.write(open(sys.argv[1].removeprefix("if="), "rb").read())
"""


def test_copy_board_reader_calls(tmp_path: Path) -> None:
    """Each read is one dd of the whole board 1 MiB at a time, as PRISM reads."""
    f, log = tmp_path / "board", tmp_path / "copy.log"
    board(f, 2, 3)
    env = fake(tmp_path / "bin", "dd", FAKE_DD) | {"COPY_LOG": str(log)}
    argv = [f, "2", "3", "32", "same_size", "0", "20"]
    done = run("copy_board.sh", *argv, env=env | {"XCHECK_ID": "1"})
    assert (done.returncode, json.loads(done.stdout)["reads"]) == (0, 1)
    assert log.read_text().splitlines() == [f"dd ['if={f}', 'bs=1M', 'status=none']"]


# Stand-ins for mv and cp that log their arguments to `COPY_LOG` and do the rename
# or copy.
FAKE_MV = """import os, sys
open(os.environ["COPY_LOG"], "a").write(f"mv {sys.argv[1:]}\\n")
os.rename(sys.argv[1], sys.argv[2])
"""
FAKE_CP = """import os, shutil, sys
open(os.environ["COPY_LOG"], "a").write(f"cp {sys.argv[1:]}\\n")
shutil.copyfile(sys.argv[-2], sys.argv[-1])
"""


def test_copy_board_writer_calls(tmp_path: Path) -> None:
    """Generation 0 is renamed into place, so no reader sees it partial, and each
    later one is copied over the board by cp, which keeps the board's mode."""
    f, log = tmp_path / "board", tmp_path / "copy.log"
    env = fake(tmp_path / "bin", "mv", FAKE_MV) | {"COPY_LOG": str(log)}
    fake(tmp_path / "bin", "cp", FAKE_CP)
    argv = [f, "2", "1", "32", "same_size", "0", "1"]
    done = run("copy_board.sh", *argv, env=env | {"XCHECK_ID": "0"})
    assert done.returncode == 0
    tmp = f"{f}.tmp"
    assert log.read_text().splitlines() == [
        f"mv ['{tmp}', '{f}']",
        f"cp ['--no-preserve=all', '{tmp}', '{f}']",
        f"cp ['--no-preserve=all', '{tmp}', '{f}']",
    ]


def test_copy_board_reader_waits_for_the_board(tmp_path: Path) -> None:
    """A reader whose board never appears reads nothing and times out."""
    done = run(
        "copy_board.sh",
        tmp_path / "board",
        *["1", "1", "32", "same_size", "0", "1"],
        env={"XCHECK_ID": "2"},
    )
    assert (done.returncode, json.loads(done.stdout)) == (
        0,
        {
            "tool": "copy_board.sh",
            "format": 1,
            "role": "reader",
            "reads": 0,
            "torn": 0,
            "older": 0,
            "timed_out": 1,
        },
    )


def test_copy_board_writer_fails(tmp_path: Path) -> None:
    done = run(
        "copy_board.sh",
        tmp_path / "missing" / "board",
        *["1", "1", "32", "same_size", "0", "1"],
        env={"XCHECK_ID": "0"},
    )
    assert done.returncode == 1
    assert done.stdout == ""


COPY_USAGE = (
    "usage: copy_board.sh BOARD GENERATIONS POSTS POST_SIZE CHANGE INTERVAL_S TIMEOUT_S"
    " [READS]"
)


@pytest.mark.parametrize(
    ("argv", "stderr"),
    [
        (["F", "1", "1", "32", "same_size", "0"], COPY_USAGE),
        (
            ["F", "0", "1", "32", "same_size", "0", "1"],
            "copy_board.sh: GENERATIONS must be 1 to 9999",
        ),
        (
            ["F", "07", "1", "32", "same_size", "0", "1"],
            "copy_board.sh: GENERATIONS must be 1 to 9999",
        ),
        (
            ["F", str(2**64 + 1), "1", "32", "same_size", "0", "1"],
            "copy_board.sh: GENERATIONS must be 1 to 9999",
        ),
        (
            ["F", "1", "100", "32", "same_size", "0", "1"],
            "copy_board.sh: POSTS must be 1 to 99",
        ),
        (
            ["F", "1", "1", "16", "same_size", "0", "1"],
            "copy_board.sh: POST_SIZE must be 17 to 1048576",
        ),
        (
            ["F", "1", "1", "32", "grow", "0", "1"],
            "copy_board.sh: CHANGE must be same_size or shrink",
        ),
        (
            ["F", "1", "1", "32", "shrink", "1s", "1"],
            "copy_board.sh: INTERVAL_S must be a number of seconds",
        ),
        (
            ["F", "1", "1", "32", "shrink", "0", "0"],
            "copy_board.sh: TIMEOUT_S must be 1 to 86400",
        ),
        *(
            (
                ["F", "1", "1", "32", "shrink", "0", "1", reads],
                "copy_board.sh: READS must be 1 to 999999999",
            )
            for reads in ("0", "03", "x", "", "1000000000")
        ),
        (
            ["F", "1", "1", "32", "shrink", "0", "1"],
            (
                "copy_board.sh: needs XCHECK_ID, PMI_RANK, OMPI_COMM_WORLD_RANK, or "
                "SLURM_PROCID"
            ),
        ),
    ],
)
def test_copy_board_usage(argv: list[str], stderr: str) -> None:
    done = run("copy_board.sh", *argv, env=dict.fromkeys(RANK_VARIABLES, ""))
    assert (done.returncode, done.stderr) == (2, f"{stderr}\n")


def attempt_tree(src: Path) -> Path:
    (src / "d0000").mkdir(parents=True)
    (src / "d0000/f00000000").write_text("x" * 100)
    (src / "MANIFEST").write_text("d0000/f00000000 100 0\n")
    return src


@pytest.mark.parametrize("mode", ["hold", "release"])
def test_reap_holder_local(tmp_path: Path, mode: str) -> None:
    """On a local filesystem every removal succeeds, held or not."""
    src, out = attempt_tree(tmp_path / "src"), tmp_path / "out"
    out.mkdir()
    done = run("reap_holder.sh", src, out, "3", "--mode", mode)
    assert (done.returncode, json.loads(done.stdout)) == (
        0,
        {
            "tool": "reap_holder.sh",
            "format": 1,
            "mode": mode,
            "removes": 3,
            "failed": 0,
        },
    )
    assert list(out.iterdir()) == []


# A stand-in for rm that lists whether fd 3 is open, then fails like rm under an
# NFS silly rename.
FAKE_RM = """import os, sys
held = os.path.exists("/proc/self/fd/3")
with open(os.environ["RM_LOG"], "a") as log:
    log.write(f"{sys.argv[1:]} {held}\\n")
sys.exit(1)
"""


@pytest.mark.parametrize(
    ("flags", "held"), [([], True), (["--mode", "release"], False)]
)
def test_reap_holder_counts_failed_removals(
    tmp_path: Path, flags: list[str], held: bool
) -> None:
    """Each rm that exits nonzero counts, with the copy's MANIFEST on fd 3 held
    across it, or closed before it under `release`."""
    src, out = attempt_tree(tmp_path / "src"), tmp_path / "out"
    out.mkdir()
    log = tmp_path / "rm.log"
    env = fake(tmp_path / "bin", "rm", FAKE_RM) | {"RM_LOG": str(log)}
    done = run("reap_holder.sh", src, out, "2", *flags, env=env)
    assert json.loads(done.stdout)["failed"] == 2
    assert log.read_text().splitlines() == [
        f"['-rf', '{out}/a{i}'] {held}" for i in range(2)
    ]


def test_reap_holder_needs_a_manifest(tmp_path: Path) -> None:
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    done = run("reap_holder.sh", src, out, "1")
    assert (done.returncode, done.stdout) == (1, "")


REAP_USAGE = "usage: reap_holder.sh SRC DIR COPIES [--mode hold|release]"


@pytest.mark.parametrize(
    ("argv", "stderr"),
    [
        (["S", "D"], REAP_USAGE),
        (["S", "D", "1", "--mode"], REAP_USAGE),
        (["S", "D", "1", "--mode", "keep"], REAP_USAGE),
        (["S", "D", "1", "--hold", "hold"], REAP_USAGE),
        (["S", "D", "0"], "reap_holder.sh: COPIES must be 1 to 999999"),
        (["S", "D", "08"], "reap_holder.sh: COPIES must be 1 to 999999"),
    ],
)
def test_reap_holder_usage(argv: list[str], stderr: str) -> None:
    done = run("reap_holder.sh", *argv)
    assert (done.returncode, done.stderr) == (2, f"{stderr}\n")


@pytest.mark.parametrize(
    "case_id",
    ["swarm.publish/history", "swarm.publish/key_dirs", "swarm.publish/blob-refresh"],
)
def test_publish_reference_commands_run(tmp_path: Path, case_id: str) -> None:
    """Every command the reference times exits 0 on the store its prepare made,
    with and without the control."""
    hyperfine = tmp_path / "bin" / "hyperfine"
    hyperfine.parent.mkdir()
    hyperfine.write_text(FAKE_HYPERFINE)
    hyperfine.chmod(0o755)
    ctx = tools_ctx(tmp_path, str(hyperfine))
    case = CASES[case_id]
    assert isinstance(case, RatioCase)
    case.prepare(ctx)
    assert case.tool_stat(ctx, False) == 0
    assert case.tool_stat(ctx, True) == 0


def test_blob_prepare(tmp_path: Path) -> None:
    """CURRENT names p0/a0, which holds the one seeded 256 MiB file and its
    receipt."""
    ctx = tools_ctx(tmp_path, "hyperfine")
    CASES["swarm.publish/blob-refresh"].prepare(ctx)
    p0 = ctx.run_dir / "p0"
    assert (p0 / "CURRENT").read_text() == "p0/a0\n"
    assert sorted(p.relative_to(p0).as_posix() for p in p0.rglob("*")) == [
        "CURRENT",
        "a0",
        "a0.manifest.json",
        "a0/MANIFEST",
        "a0/d0000",
        "a0/d0000/f00000000",
    ]
    assert (p0 / "a0/d0000/f00000000").stat().st_size == 268435456
    [line] = (p0 / "a0/MANIFEST").read_text().splitlines()
    assert line.startswith("d0000/f00000000 268435456 ")
