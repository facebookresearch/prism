# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`tools/scale_probe.py` runs agent.session at many agents per node, reads each
job's record and raw files into rows, judges its targets, prints a table or one JSON
document, and times a bare release of forked processes that run no PRISM code."""

import json
import os
import resource
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import scale_probe

ROOT = Path(__file__).resolve().parents[2]


def write_job(tmp_path: Path) -> dict[str, Any]:
    """A record of a 1,024-agent job and its three raw files under `tmp_path`."""
    raws = {
        "startup": {
            "release_ns": {"p99": 9_000_000},
            "release_go_miss_ns": {"p99": 41_000_000},
            "harness": {"agent_plan_bytes": [8_010_000, 8_010_000, 8_388_608]},
        },
        "steady": {
            "release_ns": {"p99": 8_000_000},
            "release_go_miss_ns": {"p99": 55_700_000},
            "coordinator": {"gather_tail_ns": 171_000_000},
            "agent_cpu": [{"user_us": 300_000, "system_us": 212_000}] * 2,
        },
        "verify": {
            "coordinator": {"pss_kib": 210_344},
            "agent_pss_kib": [18_122] * 1024,
        },
    }
    for name, doc in raws.items():
        path = tmp_path / "run-agent" / f"r0-{name}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(doc))
    return {
        "setup_ns": 4_100_000_000,
        "verify_ns": 6_200_000_000,
        "phases": [
            {"name": "startup", "wall_ns": 1_000_000_000},
            {"name": "steady", "wall_ns": 10_240_000_000},
        ],
        "side_files": [{"path": "run.ranks.json.gz", "kind": "ranks"}]
        + [{"path": f"run-agent/r0-{name}.json", "kind": "raw"} for name in raws],
    }


@pytest.mark.parametrize(
    ("release", "release_p99_ms"), [("deadline", 55.7), ("sequential", 9.0)]
)
def test_metrics_from_raw(tmp_path: Path, release: str, release_p99_ms: float) -> None:
    """Each field comes from its record or raw file key, and the release p99 is the
    larger of startup's and steady's, of the go miss under `deadline` and of the
    wake under `sequential`."""
    record = write_job(tmp_path)
    found = scale_probe.metrics(record, tmp_path, release, 1024)
    assert found == {
        "setup_s": 4.1,
        "plan_mib": 8_010_000 / 2**20,
        "job_pss_gib": (210_344 + 1024 * 18_122) / 2**20,
        "release_p99_ms": release_p99_ms,
        "verify_s": 6.2,
        "verify_ratio": 6.2 / 10.24,
        "gather_tail_ms": 171.0,
        "cpu_per_100": 1_024_000 * 1000 / 10_240_000_000 * 100 / 1024,
    }
    assert round(found["job_pss_gib"] or 0, 1) == 17.9


def test_metrics_null_without_inputs(tmp_path: Path) -> None:
    """A field whose record key or raw file is missing or null is null, as in a
    failed verify's record, and a document without a record has every field null."""
    record = write_job(tmp_path)
    record["verify_ns"] = None
    record["side_files"] = record["side_files"][:3]
    found = scale_probe.metrics(record, tmp_path, "deadline", 1024)
    assert {k for k, v in found.items() if v is None} == {
        "job_pss_gib",
        "verify_s",
        "verify_ratio",
    }
    error = {"error": {"kind": "context_conflict", "message": "no room"}}
    assert set(scale_probe.metrics(error, tmp_path, "deadline", 2).values()) == {None}


def row(where: str, cell: str, release: str, level: int, **fields: Any) -> Any:
    """A row whose fields not given hold one null repeat."""
    nulls = {field: [None] for _, field, _ in scale_probe.COLUMNS}
    base = {"where": where, "cell": cell, "release": release, "level": level}
    return base | nulls | fields


def test_verdicts() -> None:
    """Each target is judged by the median of the non-null repeats at each level of
    the target's `deadline` rows of its cell, a miss shows the median in the target's form,
    and a level with no value is unknown."""
    rows = [
        row("target", "stress", "deadline", 128, setup_s=[4.0, 4.1, 99.0]),
        row("target", "stress", "deadline", 256, setup_s=[1234.5, None]),
        row("target", "stress", "deadline", 512, setup_s=[300.0]),
        row("target", "stress", "deadline", 1024, release_p99_ms=[10.0]),
        row("target", "stress", "deadline", 2048, release_p99_ms=[10.1]),
        row("target", "stress", "deadline", 4096, verify_ratio=[2.0, 2.01, 2.02]),
        row("target", "idle", "deadline", 1024, cpu_per_100=[0.004]),
        row("target", "idle", "deadline", 2048, cpu_per_100=[0.0101]),
        row("target", "stress", "sequential", 128, setup_s=[999.0]),
        row("control", "stress", "deadline", 128, setup_s=[999.0]),
    ]
    found = [
        (v["target"], v["level"], v["verdict"]) for v in scale_probe.verdicts(rows)
    ]
    assert found == [
        ("setup <= 5 min", 128, "met"),
        ("setup <= 5 min", 256, "missed (1234.5 s)"),
        ("setup <= 5 min", 512, "met"),
        ("setup <= 5 min", 1024, "unknown (no setup_s recorded)"),
        ("setup <= 5 min", 2048, "unknown (no setup_s recorded)"),
        ("setup <= 5 min", 4096, "unknown (no setup_s recorded)"),
        ("release p99 <= 10 ms", 128, "unknown (no release_p99_ms recorded)"),
        ("release p99 <= 10 ms", 256, "unknown (no release_p99_ms recorded)"),
        ("release p99 <= 10 ms", 512, "unknown (no release_p99_ms recorded)"),
        ("release p99 <= 10 ms", 1024, "met"),
        ("release p99 <= 10 ms", 2048, "missed (10.10 ms)"),
        ("release p99 <= 10 ms", 4096, "unknown (no release_p99_ms recorded)"),
        ("verify <= 2x steady", 128, "unknown (no verify_ratio recorded)"),
        ("verify <= 2x steady", 256, "unknown (no verify_ratio recorded)"),
        ("verify <= 2x steady", 512, "unknown (no verify_ratio recorded)"),
        ("verify <= 2x steady", 1024, "unknown (no verify_ratio recorded)"),
        ("verify <= 2x steady", 2048, "unknown (no verify_ratio recorded)"),
        ("verify <= 2x steady", 4096, "missed (2.01x)"),
        ("idle CPU <= 0.01 per 100 agents", 1024, "met"),
        ("idle CPU <= 0.01 per 100 agents", 2048, "missed (0.0101)"),
    ]


def test_text_table() -> None:
    """The table prints one block per cell and release mode with each field's median
    over the repeats, `-` where none was recorded, the statuses counted, the bare
    probe's medians, and each target's verdicts by level."""
    doc = {
        "host": {
            "cpus": 184,
            "allowed_cpus": 180,
            "kernel": "6.16.1",
            "mem_total_bytes": 1 << 40,
        },
        "source_digest": "abcd1234ef56",
        "places": {
            "target": {"path": "/dev/shm/p", "fs_type": "tmpfs"},
            "control": {"path": "/data/x", "fs_type": "xfs"},
        },
        "rows": [
            row(
                "target",
                "stress",
                "deadline",
                1024,
                setup_s=[3.9, 4.1, 4.4],
                plan_mib=[7.64, 7.64, 7.64],
                job_pss_gib=[18.9, 19.0, 19.1],
                release_p99_ms=[61.2, 48.0, 55.7],
                verify_s=[6.2, 6.0, 6.4],
                verify_ratio=[0.62, 0.60, 0.64],
                gather_tail_ms=[180.0, 171.0, 166.0],
                cpu_per_100=[90.0, 91.0, 92.0],
                status=["ok", "ok", "ok"],
            ),
            row("control", "stress", "deadline", 1024, status=["failed"]),
            row(
                "target",
                "idle",
                "deadline",
                1024,
                cpu_per_100=[0.004, None],
                status=["ok", "failed"],
            ),
        ],
        "bare": [
            {"level": 128, "mode": "sequential", "p99_ms": [0.9, 1.0, 1.4]},
            {"level": 1024, "mode": "sequential", "p99_ms": [52.0]},
            {"level": 128, "mode": "deadline", "p99_ms": [0.05]},
        ],
        "verdicts": [
            {"target": "setup <= 5 min", "level": 1024, "verdict": "met"},
            {"target": "setup <= 5 min", "level": 2048, "verdict": "met"},
            {"target": "idle CPU", "level": 1024, "verdict": "missed (0.04)"},
        ],
    }
    assert scale_probe.text(doc).splitlines() == [
        "scale_probe: target tmpfs /dev/shm/p, control xfs /data/x",
        (
            "host: 184 CPUs (180 allowed), kernel 6.16.1, 1024.0 GiB; "
            "source_digest abcd1234ef56"
        ),
        "cell stress, release deadline, medians of the repeats",
        (
            "where   agents      setup  plan/agent    job PSS  release p99     verify"
            "  verify/steady  gather tail  CPU/100 agents  status"
        ),
        (
            "target    1024      4.1 s    7.64 MiB   19.0 GiB     55.70 ms      6.2 s"
            "          0.62x       171 ms          91.000  3 ok"
        ),
        (
            "control   1024          -           -          -            -          -"
            "              -            -               -  1 failed"
        ),
        "cell idle, release deadline, medians of the repeats",
        (
            "where   agents      setup  plan/agent    job PSS  release p99     verify"
            "  verify/steady  gather tail  CPU/100 agents  status"
        ),
        (
            "target    1024          -           -          -            -          -"
            "              -            -           0.004  1 ok, 1 failed"
        ),
        (
            "bare sequential, no PRISM code (p99, median of trials): "
            "128 1.00 ms, 1024 52.00 ms"
        ),
        "bare deadline, no PRISM code (p99, median of trials): 128 0.05 ms",
        "targets (measured, not promised):",
        "  setup <= 5 min: 1024 met, 2048 met",
        "  idle CPU: 1024 missed (0.04)",
    ]


class FakeClock:
    """A monotonic clock that advances 50 us per read and by each sleep."""

    def __init__(self, now: int) -> None:
        self.now = now
        self.slept: list[float] = []

    def read(self) -> int:
        self.now += 50_000
        return self.now - 50_000

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += round(seconds * 1e9)


@pytest.mark.parametrize(
    ("start", "spin", "slept", "late"),
    [
        (0, True, [0.0008], 0),
        (0, False, [0.001], 50_000),
        (800_000, True, [], 0),
        (1_300_000, True, [], 350_000),
    ],
)
def test_wait_until(
    monkeypatch: pytest.MonkeyPatch,
    start: int,
    spin: bool,
    slept: list[float],
    late: int,
) -> None:
    """The wait sleeps until 200 us before the due time and then reads the clock
    until it is due, or with `spin` false sleeps until the due time, and does not
    sleep when already 200 us before it or due; it returns how late the last read
    was."""
    clock = FakeClock(start)
    monkeypatch.setattr(scale_probe, "monotonic_ns", clock.read)
    monkeypatch.setattr(scale_probe, "sleep", clock.sleep)
    assert scale_probe.wait_until(1_000_000, spin) == late
    assert clock.slept == slept


class Waited(NamedTuple):
    due: int
    spin: bool


@pytest.mark.parametrize(
    ("deadline", "cpus", "late"),
    [
        (False, {0, 1}, [0, 0, 0]),
        (True, {0, 1, 2}, [2_060_006, 2_060_006, 2_060_006]),
        (True, {0, 1}, [2_060_005, 2_060_005, 2_060_005]),
    ],
)
def test_bare_trial(
    monkeypatch: pytest.MonkeyPatch, deadline: bool, cpus: set[int], late: list[int]
) -> None:
    """Every forked process reports how long after the start time it woke, or under
    `deadline` what its wait for 2 ms plus 20 us per process after it returned,
    spinning only when the processes number at most the allowed CPUs. Here the
    clock stands still at 5 and the wait returns its due time plus 1 for a spin."""
    monkeypatch.setattr(scale_probe, "monotonic_ns", lambda: 5)
    monkeypatch.setattr(scale_probe, "wait_until", lambda due, spin: due + spin)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: cpus)
    assert scale_probe.bare_trial(3, deadline) == late


def test_bare_probe_runs_no_prism_code() -> None:
    """The bare probe runs in an interpreter that never imports `prism_bench`, so it
    measures the node and not PRISM."""
    code = (
        "import sys, scale_probe\n"
        "assert scale_probe.bare_trial(2, True)[1] >= 0\n"
        "print(sorted(m for m in sys.modules if m.startswith('prism_bench')))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "tools")}
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert done.stdout == "[]\n"


def test_p99() -> None:
    """p99 is the nearest-rank percentile, the largest value below 100 values."""
    assert scale_probe.p99(list(range(1, 101))) == 99
    assert scale_probe.p99([3, 1]) == 3


FAKE_PRISM = """
import json, sys
argv = sys.argv[1:]
if "agents_per_rank=4" in argv:
    error = {"kind": "context_conflict", "message": "too many", "rank": 0}
    print(json.dumps({"error": error}))
elif "agents_per_rank=8" in argv:
    print("prism: rank 0 setup start", file=sys.stderr)
    sys.exit("prism: error: boom")
else:
    print(json.dumps({
        "status": "ok", "error": None, "setup_ns": 1_500_000_000,
        "verify_ns": 500_000_000, "phases": [{"name": "steady", "wall_ns": 2 * 10**9}],
        "side_files": [], "tool": {"source_digest": "abcd1234ef56"},
        "target": {"fs_type": "tmpfs"},
    }))
"""


@pytest.fixture
def fake_prism(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A stand-in for `prism` that writes an ok record without raw files at 2
    agents, prints a JSON error at 4, and prints no JSON at 8."""
    script = tmp_path / "fake_prism.py"
    script.write_text(FAKE_PRISM)
    monkeypatch.setattr(scale_probe, "PRISM", [sys.executable, str(script)])
    yield tmp_path


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (
            ["--levels", "1", "128"],
            "argument --levels: takes integers of at least 2, not 1",
        ),
        (
            ["--levels", "x"],
            "argument --levels: takes integers of at least 2, not x",
        ),
        (
            ["--repeats", "0"],
            "argument --repeats: takes integers of at least 1, not 0",
        ),
        (
            ["--control", "/no/such/dir"],
            "argument --control: /no/such/dir is not a directory",
        ),
    ],
)
def test_usage_errors(
    fake_prism: Path, capsys: pytest.CaptureFixture[str], argv: list[str], message: str
) -> None:
    """A level below 2 or not an integer, a repeat count below 1, or a target that is
    not a directory, exits 2 before any job runs."""
    with pytest.raises(SystemExit) as exited:
        scale_probe.main(["--target", str(fake_prism), "--out", str(fake_prism), *argv])
    assert exited.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == f"scale_probe: error: {message}"


class Usage(NamedTuple):
    total: int
    used: int
    free: int


def test_room_check(
    fake_prism: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A directory without room for the workspaces and notes of the largest level
    exits 2 before any job runs."""
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(0, 0, 1 << 30))
    code = scale_probe.main(["--target", str(fake_prism), "--out", str(fake_prism)])
    assert code == 2
    assert capsys.readouterr().err == (
        f"scale_probe: {fake_prism} has 1.0 GiB free, but 1024 agents need about "
        "7.6 GiB (workspaces and notes)\n"
    )


def test_bare_hard_fd_limit(
    fake_prism: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--bare` with a hard `RLIMIT_NOFILE` below one descriptor per process of the
    largest level plus 16 exits 2 before any trial or job runs, and without `--bare`
    the limit does not matter."""
    monkeypatch.setattr(resource, "getrlimit", lambda kind: (64, 143))
    argv = ["--target", str(fake_prism), "--out", str(fake_prism), "--levels", "128"]
    argv += ["--repeats", "1", "--cells", "stress", "--release", "deadline"]
    assert scale_probe.main(argv) == 0
    capsys.readouterr()
    assert scale_probe.main([*argv, "--bare"]) == 2
    assert capsys.readouterr().err == (
        "scale_probe: --bare at 128 processes needs 144 file descriptors, but the "
        "hard RLIMIT_NOFILE is 143: raise it with ulimit -Hn\n"
    )


def test_bare_raises_soft_fd_limit(fake_prism: Path) -> None:
    """`--bare` raises a soft `RLIMIT_NOFILE` that is below its need, here up to a
    hard limit that equals it, so a trial of more processes than the soft limit
    holds sockets for completes."""
    code = (
        "import resource, sys, scale_probe\n"
        "resource.setrlimit(resource.RLIMIT_NOFILE, (32, 56))\n"
        "scale_probe.PRISM = [sys.executable, sys.argv[1] + '/fake_prism.py']\n"
        "sys.exit(scale_probe.main(['--target', sys.argv[1], '--out', sys.argv[1],"
        " '--levels', '40', '--repeats', '1', '--cells', 'stress', '--release',"
        " 'deadline', '--bare', '--json']))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "tools")}
    done = subprocess.run(
        [sys.executable, "-c", code, str(fake_prism)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    bare = json.loads(done.stdout)["bare"]
    assert [(b["mode"], b["level"], len(b["p99_ms"])) for b in bare] == [
        ("sequential", 40, 1),
        ("deadline", 40, 1),
    ]


def test_bare_runs_before_jobs(
    fake_prism: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The bare trials run before any job, so a trial that fails costs no job."""

    def fail(n: int, deadline: bool) -> list[int]:
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(scale_probe, "bare_trial", fail)
    argv = ["--target", str(fake_prism), "--out", str(fake_prism), "--levels", "2"]
    with pytest.raises(OSError, match="Too many open files"):
        scale_probe.main([*argv, "--bare"])
    assert capsys.readouterr().err == ""


def test_jobs_into_rows(fake_prism: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Each job adds its fields and status to its row, a record without raw files
    counts as ok with those fields null, and the document names the build and each
    place's filesystem from the records."""
    argv = ["--target", str(fake_prism), "--control", str(fake_prism)]
    argv += ["--out", str(fake_prism), "--levels", "2", "--repeats", "1"]
    argv += ["--cells", "stress", "--release", "deadline", "--json"]
    assert scale_probe.main(argv) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["source_digest"] == "abcd1234ef56"
    assert doc["places"] == {
        "target": {"path": str(fake_prism), "fs_type": "tmpfs"},
        "control": {"path": str(fake_prism), "fs_type": "tmpfs"},
    }
    assert [(r["where"], r["status"]) for r in doc["rows"]] == [
        ("target", ["ok"]),
        ("control", ["ok"]),
    ]
    assert doc["rows"][0]["setup_s"] == [1.5]
    assert doc["rows"][0]["verify_ratio"] == [0.25]
    assert doc["rows"][0]["job_pss_gib"] == [None]
    assert doc["bare"] == []
    assert doc["verdicts"] == [
        {"target": "setup <= 5 min", "level": 2, "verdict": "met"},
        {
            "target": "release p99 <= 10 ms",
            "level": 2,
            "verdict": "unknown (no release_p99_ms recorded)",
        },
        {"target": "verify <= 2x steady", "level": 2, "verdict": "met"},
    ]


@pytest.mark.parametrize(
    ("levels", "message"),
    [
        (
            ["2", "4", "8"],
            (
                "scale_probe: 2 of 3 jobs failed; first: 4 agents, stress, deadline: "
                "context_conflict: too many"
            ),
        ),
        (
            ["8"],
            (
                "scale_probe: 1 of 1 jobs failed; first: 8 agents, stress, deadline: "
                "exit 1: prism: error: boom"
            ),
        ),
    ],
)
def test_failed_jobs(
    fake_prism: Path,
    capsys: pytest.CaptureFixture[str],
    levels: list[str],
    message: str,
) -> None:
    """Every job runs, a failed one counts as `failed` in its row, and the probe then
    exits 1 naming the first failure: prism's JSON error, or the exit code and last
    stderr line of a run that printed no JSON."""
    argv = ["--target", str(fake_prism), "--out", str(fake_prism), "--levels"]
    argv += [*levels, "--repeats", "1", "--cells", "stress", "--release", "deadline"]
    assert scale_probe.main([*argv, "--json"]) == 1
    out, err = capsys.readouterr()
    assert [r["status"] for r in json.loads(out)["rows"]][-1] == ["failed"]
    assert err.splitlines()[-1] == message


@pytest.mark.integration
def test_probe_reads_a_real_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A real 2-agent job under `deadline` fills every field of its row, so the
    record and raw-file keys the probe reads are the ones agent.session writes."""
    monkeypatch.setitem(scale_probe.CELLS["stress"], "duration_s", 1)
    argv = ["--target", str(tmp_path), "--out", str(tmp_path / "out"), "--levels"]
    argv += ["2", "--repeats", "1", "--cells", "stress", "--release", "deadline"]
    assert scale_probe.main([*argv, "--bare", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    (found,) = doc["rows"]
    assert found["status"] == ["ok"]
    assert [f for _, f, _ in scale_probe.COLUMNS if found[f][0] is None] == []
    assert [(b["mode"], b["level"]) for b in doc["bare"]] == [
        ("sequential", 2),
        ("deadline", 2),
    ]
