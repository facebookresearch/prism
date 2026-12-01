# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`tools/knee_control.py` runs agent.session sweeps with and without the shim's
knee mode, prints each level's verdict and knee counters, and exits with what
tools/control_judge.py decides. These tests cover what it decides before any
sweep runs, how it runs and names each job, and what it prints and returns once
both sweeps have run."""

import io
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, NoReturn

import knee_control
import pytest
from control_judge import KneeCounts
from knee_control import conclude, main, run_job

from prism_bench.clock import FakeClock
from prism_bench.evidence import epoch_ns
from prism_bench.plan.model import JobSpec
from prism_bench.remote import policy
from prism_bench.remote.exec import Child
from prism_bench.remote.policy import (
    PolicyDoc,
    argv_digest,
    load_readings,
    reading_path,
)
from prism_bench.sites.profile import load_site
from prism_bench.storage import clientstats


class ScopeRerun(Exception):
    """Carry the arguments to execvpe when it replaces the process."""


@pytest.fixture(autouse=True)
def fake_execvpe(monkeypatch: pytest.MonkeyPatch) -> None:
    def execvpe(file: str, argv: list[str], env: dict[str, str]) -> NoReturn:
        raise ScopeRerun(file, argv, env)

    monkeypatch.setattr(os, "execvpe", execvpe)


def level(n: int, verdict: str, efficiency: float | None) -> dict[str, Any]:
    """One level of an agents row, with 3 counted repeats and no confound."""
    ratio = None if efficiency is None else {"median": efficiency, "min": 0, "max": 9}
    return {
        "level": n,
        "verdict": verdict,
        "repeats": 3,
        "ok_repeats": 3,
        "confound": None,
        "efficiency": ratio,
        "p99_ratio": ratio,
    }


KNEE = {
    "text": "between 2 and 4 agents/node",
    "first_slow": 4,
    "last_good": 2,
    "nonmonotonic": False,
    "levels": [
        level(1, "pass", 1.0),
        level(2, "pass", 0.97),
        level(4, "fail", 0.00231),
        level(8, "fail", 0.00229),
    ],
}
PLAIN = {
    "text": "unknown beyond 4",
    "first_slow": None,
    "last_good": 4,
    "nonmonotonic": False,
    "levels": [
        level(1, "pass", 1.0),
        level(2, "pass", 0.98),
        level(4, "pass", 0.96),
        level(8, "hollow", None),
    ],
}
COUNTS = {
    1: [KneeCounts(0, 10, 0, 1)] * 3,
    2: [KneeCounts(0, 20, 0, 2)] * 3,
    4: [KneeCounts(0, 20, 19, 4), KneeCounts(0, 20, 18, 3), KneeCounts(0, 9, 9, 4)],
    8: [KneeCounts(0, 30, 29, 8)] * 3,
}
KNEE_ROWS = """\
| arm | level | verdict | efficiency | p99 ratio | delayed calls | peak in flight |
| --- | --- | --- | --- | --- | --- | --- |
| knee | 1 | pass | 1 | 1 | 0 of 30 | 1 |
| knee | 2 | pass | 0.97 | 0.97 | 0 of 60 | 2 |
| knee | 4 | fail | 0.00231 | 0.00231 | 46 of 49 | 4 |
| knee | 8 | fail | 0.00229 | 0.00229 | 87 of 90 | 8 |
"""


def test_conclude_when_the_knee_shows(capsys: pytest.CaptureFixture[str]) -> None:
    assert conclude(KNEE, PLAIN, COUNTS) == 0
    assert capsys.readouterr().out == (
        KNEE_ROWS
        + """\
| plain | 1 | pass | 1 | 1 | - | - |
| plain | 2 | pass | 0.98 | 0.98 | - | - |
| plain | 4 | pass | 0.96 | 0.96 | - | - |
| plain | 8 | hollow | - | - | - | - |

knee: between 2 and 4 agents/node
plain: unknown beyond 4
knee_control.py: the knee shows: first_slow 4 with the shim, last_good 4 \
without it
"""
    )


def test_conclude_when_it_does_not(capsys: pytest.CaptureFixture[str]) -> None:
    counts = {**COUNTS, 8: [KneeCounts(0, 30, 0, 2)] * 3}
    assert conclude(KNEE, PLAIN, counts) == 1
    assert capsys.readouterr().out.endswith(
        "knee_control.py: does not work: a job at 8 agents/node, above K 2, "
        "delayed no call\n"
    )


def test_conclude_without_a_sweep(capsys: pytest.CaptureFixture[str]) -> None:
    assert conclude(KNEE, None, COUNTS) == 3
    assert capsys.readouterr().out == (
        KNEE_ROWS
        + """\

knee: between 2 and 4 agents/node
knee_control.py: inconclusive: the plain arm gave no agents sweep
"""
    )


@pytest.mark.integration
def test_run_job_names_a_failed_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A job that exits nonzero is named with its log. `run_job` starts a real
    `prism run` rank process, so the test carries the `integration` marker."""
    run_job(tmp_path / "plain", "plain-0-0", ["agents_per_rank=0"], {}, 0)
    assert capsys.readouterr().err == (
        "knee_control.py: the plain job agents_per_rank=0 exited 2, "
        f"see {tmp_path / 'plain' / 'jobs.log'}\n"
    )
    assert "agents_per_rank" in (tmp_path / "plain" / "jobs.log").read_text()


def test_target_must_be_a_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as end:
        main(["--target", str(tmp_path / "missing")])
    assert end.value.code == 2
    assert capsys.readouterr().err.endswith(
        f"knee_control.py: error: --target {tmp_path / 'missing'} is not a directory\n"
    )


def test_skips_without_cc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    assert main(["--target", str(tmp_path)]) == 77
    assert capsys.readouterr().err == "knee_control.py: skipped, no cc on PATH\n"
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def cgroup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    host = tmp_path / "host"
    proc = host / "proc/self"
    proc.mkdir(parents=True)
    (proc / "mountinfo").write_text("30 20 0:29 / /cgroups rw - cgroup2 cgroup rw\n")
    (proc / "cgroup").write_text("0::/user/sweep.scope\n")
    monkeypatch.setattr(clientstats, "ROOT", host)
    boot_id, online = host / "boot_id", host / "online"
    boot_id.write_text("fake-boot\n")
    online.write_text("0,2-5\n")
    monkeypatch.setattr(knee_control, "BOOT_ID", boot_id)
    monkeypatch.setattr(knee_control, "ONLINE_CPUS", online)
    leaf = host / "cgroups/user/sweep.scope"
    leaf.mkdir(parents=True)
    for d in (leaf, leaf.parent):
        (d / "cpu.max").write_text("max 100000\n")
        (d / "cpu.max.burst").write_text("0\n")
        (d / "cpu.weight").write_text("100\n")
        (d / "cpuset.cpus.effective").write_text("0,2-5\n")
    for name in ("cgroup.procs", "cgroup.threads"):
        (leaf / name).touch()
    (leaf / "cpuset.cpus").write_text("0,2-5\n")
    return leaf


def test_scope_rejects_a_different_cpuset(cgroup: Path, tmp_path: Path) -> None:
    (cgroup / "cpuset.cpus").write_text("0-5\n")
    assert knee_control._arm_proof(tmp_path, "0,2-5") == (
        None,
        "the scope's cpuset.cpus reads '0-5', not 0,2-5",
    )


def test_scope_rejects_a_namespace_root(cgroup: Path, tmp_path: Path) -> None:
    (cgroup.parent.parent / "cgroup.type").write_text("domain\n")
    assert knee_control._arm_proof(tmp_path, "0,2-5") == (
        None,
        "the cgroup v2 mount does not show the host root",
    )


@pytest.mark.parametrize("stable", [True, False])
def test_collect_cpu_policy(
    cgroup: Path,
    stable: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    start = 1_700_000_000_000_000_000
    since, source = (start - 1000, "test watch") if stable else (None, None)
    state = tmp_path / "policy-state.json"
    state.write_text(
        json.dumps(
            {
                "cgroup": str(cgroup),
                "unchanged_since_ns": since,
                "stability_source": source,
            }
        )
    )
    reads = iter([start + 123, start + 456])
    monkeypatch.setattr(time, "time_ns", lambda: next(reads))
    assert main(["collect", "node1", str(state)]) == 0
    raw = json.loads(capsys.readouterr().out)
    doc = PolicyDoc.model_validate(raw)
    assert doc.node == "node1"
    assert epoch_ns(doc.read_from) == start
    assert epoch_ns(doc.read_to) == start + 1000
    assert [lvl.path for lvl in doc.levels] == ["/", "/user", "/user/sweep.scope"]
    assert doc.root_inode == cgroup.stat().st_ino
    assert doc.identity == {
        "cgroup_inode": cgroup.stat().st_ino,
        "boot_id": "fake-boot",
        "online_cpus": "0,2-5",
    }
    assert raw["levels"][0]["cpu.max"] == {"exists": False, "text": None}
    assert raw["levels"][-1] == {
        "path": "/user/sweep.scope",
        "shared": None,
        "cpu.max": {"exists": True, "text": "max 100000"},
        "cpu.max.burst": {"exists": True, "text": "0"},
        "cpuset.cpus.effective": {"exists": True, "text": "0,2-5"},
        "cpu.weight": {"exists": True, "text": "100"},
    }
    if stable:
        assert (doc.unchanged_since_ns, doc.stability_source) == (since, source)
    else:
        assert "unchanged_since_ns" not in raw and "stability_source" not in raw


def test_collect_rejects_a_gone_cgroup(
    cgroup: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gone = cgroup.with_name("gone.scope")
    state = tmp_path / "policy-state.json"
    state.write_text(json.dumps({"cgroup": str(gone)}))
    assert main(["collect", "node1", str(state)]) == 3
    out, err = capsys.readouterr()
    assert out == "" and str(gone) in err


def test_watch_moves_the_start_of_stability(
    cgroup: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if sys.platform != "linux":
        pytest.skip("needs inotify")
    clock = FakeClock(1_700_000_000_000_000_000)
    monkeypatch.setattr(time, "time_ns", clock.now_ns)
    proof, reason = knee_control._arm_proof(tmp_path, "0,2-5")
    assert proof is not None, reason
    path = tmp_path / "policy-state.json"
    try:
        proof.update()
        before = json.loads(path.read_text())
        assert before["unchanged_since_ns"] == clock.now_ns()
        for directory in (cgroup, cgroup.parent):
            clock.advance(1000)
            wrote = clock.now_ns()
            (directory / "cpu.max").write_text("400000 100000\n")
            clock.advance(1000)
            proof.update()
            after = json.loads(path.read_text())
            assert after["unchanged_since_ns"] == clock.now_ns() >= wrote
            assert (
                "no inotify event when CPU hotplug or a sibling cgroup's "
                "partition change shrinks cpuset.cpus.effective"
            ) in after["stability_source"]
            assert (
                "identity.online_cpus catches a hotplug that lasts until the job's "
                "last reading but misses one undone inside the job"
            ) in after["stability_source"]
    finally:
        proof.watch.close()
    proof.update()
    lost = json.loads(path.read_text())
    assert lost["unchanged_since_ns"] is lost["stability_source"] is None


def write_calibration(arm: Path) -> None:
    """Leave a fake calibration record with a known steady rate."""
    (arm / "out").mkdir(parents=True)
    (arm / "out/record.json").write_text(
        json.dumps(
            {
                "phases": [{"name": "steady", "ops_per_s": 300}],
                "target": {"fs_type": "test"},
                "tool": {"source_digest": "test"},
            }
        )
    )


@pytest.mark.parametrize(
    ("stage", "reason"),
    [
        (
            "scope",
            "the scope has no cpuset.cpus, so the cpuset controller is not delegated",
        ),
        ("probe", "systemd-run is not on PATH"),
        ("exec", "cannot start systemd-run: vanished after the probe"),
    ],
    ids=["no-delegation", "probe-failed", "exec-failed"],
)
def test_no_allocation_proof_keeps_the_sweep_confounded(
    cgroup: Path,
    stage: str,
    reason: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if stage == "scope":
        monkeypatch.setenv("PRISM_KNEE_SCOPE", "0,2-5")
        (cgroup / "cpuset.cpus").unlink()
        assert knee_control._arm_proof(tmp_path, "0,2-5") == (None, reason)
    else:
        monkeypatch.delenv("PRISM_KNEE_SCOPE", raising=False)
        monkeypatch.setattr(
            os, "sched_getaffinity", lambda _: {0, 2, 3, 4, 5}, raising=False
        )

    def probe_scope(cpus: str) -> str | None:
        assert stage != "scope"
        assert cpus == "0,2-5"
        return reason if stage == "probe" else None

    def execvpe(*_: object) -> NoReturn:
        assert stage == "exec"
        raise FileNotFoundError("vanished after the probe")

    def run(argv: list[str | Path], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert argv[0] == "/fake/cc" or argv[:2] == [sys.executable, "-c"]
        return subprocess.CompletedProcess(argv, 0)

    def job(
        arm: Path, job_id: str, sets: list[str], env: dict[str, str], repeat: int
    ) -> None:
        if arm.name == "calibrate":
            write_calibration(arm)

    text = "confounded at 1: allocation stability unproved"
    row = {"text": text, "levels": [{**level(1, "pass", 1.0), "confound": text}]}
    monkeypatch.setattr(knee_control, "_probe_scope", probe_scope)
    monkeypatch.setattr(os, "execvpe", execvpe)
    monkeypatch.setattr(knee_control, "LEVELS", (1, 4))
    monkeypatch.setattr(knee_control, "REPEATS", 1)
    monkeypatch.setattr(shutil, "which", lambda _: "/fake/cc")
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(knee_control, "run_job", job)
    monkeypatch.setattr(knee_control, "read_knee", lambda _: COUNTS[1][0])
    monkeypatch.setattr(knee_control, "agents_row", lambda _: row)
    assert main(["--target", str(tmp_path)]) == 3
    out = capsys.readouterr().out
    assert f"knee_control.py: no allocation proof, {reason}\n" in out
    assert out.endswith(f"knee_control.py: inconclusive: the knee arm reads {text}\n")
    [work] = tmp_path.glob("prism-knee-*")
    assert not (work / "site.yaml").exists()


def test_outer_run_probes_and_relaunches_in_the_same_cpuset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PRISM_KNEE_SCOPE", raising=False)
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda _: set(range(32, 40)), raising=False
    )
    monkeypatch.setattr(shutil, "which", lambda name: f"/fake/{name}")
    calls: list[list[str]] = []
    args = ["--target", str(tmp_path)]

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        assert argv[-1] == "true"
        assert kwargs["timeout"] > 0
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ScopeRerun) as rerun:
        main(args)
    prefix = [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--expand-environment=no",
        "-p",
        "AllowedCPUs=32-39",
        "--",
    ]
    assert calls == [[*prefix, "true"]]
    assert rerun.value.args == (
        "systemd-run",
        [*prefix, sys.executable, str(Path(knee_control.__file__).resolve()), *args],
        {**os.environ, "PRISM_KNEE_SCOPE": "32-39"},
    )
    assert list(tmp_path.iterdir()) == []


def test_scope_rerun_keeps_the_argv_verbatim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert argv[-1] == "true"
        return subprocess.CompletedProcess(argv, 0)

    target = tmp_path / "target-$$-${HOME}"
    target.mkdir()
    monkeypatch.delenv("PRISM_KNEE_SCOPE", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0}, raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: f"/fake/{name}")
    monkeypatch.setattr(subprocess, "run", run)
    args = ["--target", str(target)]
    with pytest.raises(ScopeRerun) as rerun:
        main(args)
    _, argv, _ = rerun.value.args
    end = argv.index("--")
    assert "--expand-environment=no" in argv[:end]
    assert argv[end + 1 :] == [
        sys.executable,
        str(Path(knee_control.__file__).resolve()),
        *args,
    ]


def test_scoped_sweep_brackets_each_job_for_the_report(
    cgroup: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if sys.platform != "linux":
        pytest.skip("needs inotify")
    events: list[tuple[str, str]] = []
    node = socket.gethostname()
    monkeypatch.setenv("PRISM_KNEE_SCOPE", "0,2-5")
    monkeypatch.setattr(knee_control, "LEVELS", (1, 4))
    monkeypatch.setattr(knee_control, "REPEATS", 2)
    monkeypatch.setattr(shutil, "which", lambda _: "/fake/cc")
    monkeypatch.setattr(knee_control, "read_knee", lambda _: COUNTS[4][0])

    def read(argv: list[str], body: bytes, due: float, limit: int) -> Child:
        assert argv[0] == sys.executable and argv[2:4] == ["collect", node]
        out = io.StringIO()
        with redirect_stdout(out):
            assert main(argv[2:]) == 0
        return Child(0, out.getvalue().encode(), b"", None)

    def run(argv: list[str | Path], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if argv[0] == "/fake/cc" or argv[:2] == [sys.executable, "-c"]:
            return subprocess.CompletedProcess(argv, 0)
        assert argv[:3] == [sys.executable, "-m", "prism_bench"]
        if argv[3] == "run":
            assert argv[4:6] == ["agent.session", "--job"]
            path = Path(argv[6])
            spec = JobSpec.model_validate_json(path.read_text())
            arm = path.parents[1]
            assert path == arm / "jobs" / f"{spec.job_id}.json"
            assert spec.target == str(arm / "target") and spec.ranks == 1
            assert argv[7:] == ["--out", str(arm / "out")]
            assert (
                spec.params["total_bytes"] == "4MiB" and spec.params["num_files"] == 20
            )
            first = reading_path(arm, spec.job_id, 1, node, "first")
            last = reading_path(arm, spec.job_id, 1, node, "last")
            assert first.is_file() and not last.exists()
            events.append(("run", spec.job_id))
            if arm.name == "calibrate":
                assert spec.repeat_index == 0 and spec.params["duration_s"] == 1
                write_calibration(arm)
            else:
                _, n, r = spec.job_id.split("-")
                assert spec.repeat_index == int(r) and spec.params[
                    "agents_per_rank"
                ] == int(n)
                assert spec.params["iterations"] == 1350
            return subprocess.CompletedProcess(argv, 0)
        assert argv[3] == "report"
        arm = Path(argv[4]).parent
        site_path = arm.parent / "site.yaml"
        assert argv[5:] == [
            "--site",
            str(site_path),
            "--policy",
            str(arm / "policy"),
            "--json",
        ]
        assert len(load_readings([arm / "policy"])) == 8
        events.append(("report", arm.name))
        return subprocess.CompletedProcess(argv, 0, '{"agent_scaling":[]}')

    monkeypatch.setattr(policy, "run_child", read)
    monkeypatch.setattr(subprocess, "run", run)
    assert main(["--target", str(tmp_path)]) == 3
    assert events == [
        ("run", "calibrate"),
        *[
            ("run", f"{arm}-{n}-{r}")
            for r in range(2)
            for n in (1, 4)
            for arm in ("knee", "plain")
        ],
        ("report", "knee"),
        ("report", "plain"),
    ]
    [work] = tmp_path.glob("prism-knee-*")
    site = load_site(work / "site.yaml")
    assert site.scheduler == "local" and site.mounts == {"scratch": str(work)}
    assert site.cpu_policy is not None
    assert site.cpu_policy.collector == [
        sys.executable,
        str(Path(knee_control.__file__).resolve()),
        "collect",
        "{node}",
        str(work / "policy-state.json"),
    ]
    assert site.cpu_policy.timeout_s == 30
    for arm, count in (("calibrate", 2), ("knee", 8), ("plain", 8)):
        readings = load_readings([work / arm / "policy"])
        assert len(readings) == count
        for reading in readings:
            assert reading.argv_sha256 == argv_digest(site.cpu_policy.collector)
            assert (
                reading.doc is not None
                and reading.doc.root_inode == cgroup.stat().st_ino
            )
            assert reading.doc.unchanged_since_ns is not None


@pytest.mark.integration
def test_skips_when_the_knee_mode_does_not_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A wait the shim refuses stops the probe the way a shim that does not load
    would, so the tool skips before it runs any job."""
    if sys.platform != "linux" or shutil.which("cc") is None:
        pytest.skip("needs Linux and cc for an LD_PRELOAD shim")
    monkeypatch.setattr(knee_control, "WAIT_US", 0)
    monkeypatch.delenv("PRISM_KNEE_SCOPE", raising=False)
    monkeypatch.setattr(knee_control, "_probe_scope", lambda _: "test runs in process")
    assert main(["--target", str(tmp_path)]) == 77
    err = capfd.readouterr().err
    assert err.endswith(
        "knee_control.py: skipped, LD_PRELOAD does not load the shim's knee mode "
        f"into {sys.executable}\n"
    )
    [work] = tmp_path.iterdir()
    assert sorted(p.name for p in work.iterdir()) == ["shim.so"]


@pytest.mark.integration
@pytest.mark.parametrize("duration_s", [1, 0.001])
def test_runs_each_job_of_both_sweeps(
    duration_s: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """One repeat of levels 1 and 2 at K 1 gives each arm a sweep without a
    reference, so the verdict is fixed while every job still runs. Jobs of 1 ms
    need fewer steps than the floor of 1000 iterations."""
    if sys.platform != "linux" or shutil.which("cc") is None:
        pytest.skip("needs Linux and cc for an LD_PRELOAD shim")
    monkeypatch.setattr(knee_control, "K", 1)
    monkeypatch.setattr(knee_control, "LEVELS", (1, 2))
    monkeypatch.setattr(knee_control, "REPEATS", 1)
    monkeypatch.setattr(knee_control, "DURATION_S", duration_s)
    monkeypatch.delenv("PRISM_KNEE_SCOPE", raising=False)
    monkeypatch.setattr(knee_control, "_probe_scope", lambda _: "test runs in process")
    code = main(["--target", str(tmp_path)])
    out, err = capfd.readouterr()
    if code == 77:
        pytest.skip(err.strip())
    assert code == 3
    assert out.endswith(
        "knee_control.py: inconclusive: the knee arm reads no reference: fewer "
        "than 3 ok repeats at level 1\n"
    )
    [work] = tmp_path.iterdir()
    [calibration] = [
        json.loads(p.read_text()) for p in (work / "calibrate/out").glob("*.json")
    ]
    rate = next(p["ops_per_s"] for p in calibration["phases"] if p["name"] == "steady")
    iterations = max(1000, math.ceil(1.5 * rate * duration_s))
    for arm in ("knee", "plain"):
        records = [
            json.loads(p.read_text()) for p in (work / arm / "out").glob("*.json")
        ]
        assert sorted(
            (r["params"]["agents_per_rank"], r["params"]["iterations"]) for r in records
        ) == [(1, iterations), (2, iterations)]
        assert {r["target"]["path_template"] for r in records} == {
            str(work / arm / "target")
        }
    assert sorted(p.name for p in (work / "knee").glob("counters-*")) == [
        "counters-1-0",
        "counters-2-0",
    ]
