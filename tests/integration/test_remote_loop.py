# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The remote campaign loop end to end through `access: {via: local}`, on a slurm
site with the fakeslurm scripts on PATH and on the shipped local site with no fake,
both running real ranks: an agent that follows `next` reaches the verdict, a rerun of
every command changes nothing, and each crash window converges without a second
submit."""

import contextlib
import hashlib
import json
import os
import signal
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from prism_bench import cli
from prism_bench.remote.campaign import Campaign, write_campaign

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "tests" / "fixtures" / "plans" / "remote-loop.yaml"
PRISM = str(Path(sys.executable).with_name("prism"))
DIR = "prism-work/c1/campaigns/q1"
Doc = dict[str, Any]


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run in `tmp_path` with fakeslurm and fakeclock first on PATH and a slurm
    `site.yaml` reached through `via: local`, and return the fake's state dir. The
    conftest's `pytest_runtest_teardown` ends the jobs a test leaves."""
    state = tmp_path / "fake" / "state"
    state.mkdir(parents=True)
    support = ROOT / "tests" / "support"
    path = f"{support / 'fakeslurm'}:{support / 'fakeclock'}:{os.environ['PATH']}"
    monkeypatch.setenv("PATH", path)
    monkeypatch.setenv("FAKE", str(tmp_path / "fake"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "scratch").mkdir()
    _site(tmp_path)
    return state


@pytest.fixture
def local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run in `tmp_path` with `sites/local.yaml` as `site.yaml`, its scratch, workdir,
    and spool under `tmp_path`, and kill the group of every supervisor still live at
    teardown."""
    spool = tmp_path / "spool"
    monkeypatch.setenv("PRISM_LOCAL_SPOOL", str(spool))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "scratch").mkdir()
    site = yaml.safe_load((ROOT / "sites" / "local.yaml").read_text())
    site["mounts"]["scratch"] = str(tmp_path / "scratch")
    site["access"]["workdir"] = str(tmp_path / "w")
    site["install"] = {"bin": PRISM}
    Path("site.yaml").write_text(yaml.safe_dump(site))
    yield

    for lock in spool.glob("locks/*-*"):
        pid, start = lock.name.split("-", 2)[:2]
        with contextlib.suppress(FileNotFoundError, ProcessLookupError):
            stat = Path(f"/proc/{pid}/stat").read_text()
            if stat.rsplit(") ", 1)[1].split()[19] == start:
                os.killpg(int(pid), signal.SIGKILL)


def _site(root: Path, command: str = "{bin} launch --ranks {ranks} -- {prism}") -> None:
    site = {
        "schema": "prism.site/v1",
        "name": "c1",
        "scheduler": "slurm",
        "mounts": {"scratch": str(root / "scratch")},
        "launch": {"command": command},
        "install": {"bin": PRISM},
        "access": {"via": "local", "workdir": str(root / "w")},
        "limits": {"max_nodes": 4, "max_job_minutes": 30, "max_node_hours": 16},
    }
    Path("site.yaml").write_text(yaml.safe_dump(site))


def _cli(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, Doc]:
    assert argv[0] == "prism"
    code = cli.main(argv[1:])
    return code, json.loads(capsys.readouterr().out)


def _submit(capsys: pytest.CaptureFixture[str], plan: Path = PLAN) -> Doc:
    argv = ["prism", "remote", "submit", "--site", "site.yaml", "--plan", str(plan)]
    code, doc = _cli(
        capsys, [*argv, "--campaign", DIR, "--max-node-hours", "10", "--json"]
    )
    assert code == 0, doc
    return doc


def _status(capsys: pytest.CaptureFixture[str], *args: str) -> Doc:
    argv = ["prism", "remote", "status", "--campaign", DIR, *args, "--json"]
    code, doc = _cli(capsys, argv)
    assert code == 0, doc
    return doc


def _follow(
    capsys: pytest.CaptureFixture[str], doc: Doc, stop: Callable[[list[str]], bool]
) -> list[str]:
    """Run each `next.argv`, taking `next` from a plain status after a command
    whose document has none, until `stop(argv)` holds, and return that argv."""
    for _ in range(30):
        nxt = doc["next"] if "next" in doc else _status(capsys)["next"]
        assert not nxt["ask_user"], nxt
        if stop(nxt["argv"]):
            return list(nxt["argv"])
        code, doc = _cli(capsys, nxt["argv"])
        assert code == 0, doc
    raise AssertionError("no stop within 30 steps")


def _campaign() -> Campaign:
    return Campaign.model_validate_json(Path(DIR, "campaign.json").read_text())


def _tree(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(f"{path.relative_to(root)}\0".encode() + path.read_bytes())
    return digest.hexdigest()


def _sbatch(state: Path) -> list[str]:
    path = state / "sbatch.argv"
    return path.read_text().splitlines() if path.exists() else []


def _started(remote: Path) -> int:
    """Count the `started` markers under the remote campaign dir, one per run."""
    return len(list(remote.glob("**/attempts/*/started")))


@pytest.mark.parametrize("kind", ["slurm", "local"])
def test_agent_loop_reaches_verdict(
    kind: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    request: pytest.FixtureRequest,
) -> None:
    """An agent that runs submit once and then only `next` reaches a passing report
    whose two plan records never overlap, and a rerun of every command leaves the
    campaign dir untouched and starts no run. On slurm, one sbatch per job in
    manifest order. On the local site, every job runs at attempt 1 on 4 ranks that
    `prism launch` starts."""
    plan = PLAN
    if kind == "local":
        request.getfixturevalue("local")
        doc = yaml.safe_load(PLAN.read_text())
        for job in doc["jobs"]:
            # Ops of 50 ms give each job a timed window of 1 s or more, longer than
            # the start skew of two runs, so runs that overlap give records that do.
            job["ranks"], job["params"]["sleep_ns"] = 4, 50_000_000
        plan = Path("plan.yaml")
        plan.write_text(yaml.safe_dump(doc))
    else:
        fake = request.getfixturevalue("fake")
    report = _follow(capsys, _submit(capsys, plan), lambda argv: argv[1] == "report")
    assert report == ["prism", "report", "--campaign", str(tmp_path / DIR), "--json"]
    code, doc = _cli(capsys, report)
    assert (code, doc["verdict"]) == (0, "pass")
    [row] = doc["campaigns"]
    assert (row["records"], row["attempts"], row["lost"], row["verdict"]) == (
        2,
        3,
        0,
        "pass",
    )
    assert [c["state"] for c in doc["survivorship"]] == ["complete", "complete"]
    remote = tmp_path / "w" / "campaigns" / "q1"
    records = sorted(
        (json.loads(p.read_text()) for p in Path(DIR, "records").glob("*.json")),
        key=lambda r: r["started_at"],
    )
    assert len(records) == 2
    assert records[1]["started_at"] >= records[0]["finished_at"]
    if kind == "local":
        ranks = [(r["ranks"]["world_size"], r["ranks"]["launcher"]) for r in records]
        assert ranks == [(4, "env"), (4, "env")]
        assert len(list(Path(DIR, "canary", "records").glob("*.json"))) == 1
        jobs = _campaign().jobs
        assert [(j.state, j.attempt) for j in jobs] == [("succeeded", 1)] * 3
    else:
        manifest = json.loads((remote / "manifest.json").read_text())
        ids = [(_campaign().jobs[0].job_id, remote / "canary" / "jobs")] + [
            (job["job_id"], remote / "jobs") for job in manifest["jobs"]
        ]
        assert _sbatch(fake) == [
            "--parsable --no-requeue --export=ALL --job-name=prism-q1 "
            f"--dependency=singleton --comment=prism:{job_id}:{_campaign().nonce} "
            f"--nodes=1 --time=30 --output={parent / job_id}/attempts/1/log launch.sh"
            for job_id, parent in ids
        ]
        assert len((fake / "sbatch.count").read_text().splitlines()) == 3

    before = (_tree(Path(DIR)), _started(remote))
    _submit(capsys, plan)
    _status(capsys)
    assert (
        _cli(capsys, ["prism", "remote", "fetch", "--campaign", DIR, "--json"])[0] == 0
    )
    assert _cli(capsys, report)[0] == 0
    assert (_tree(Path(DIR)), _started(remote)) == before
    if kind == "slurm":
        assert len(_sbatch(fake)) == 3


def test_follow_reaches_verdict(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """After the first submit, `prism remote follow` alone runs the canary, fetches
    it, submits both plan jobs within the 10 node-hours the submit approved, fetches
    them, and exits with the passing report, whose summary `--report-out` writes."""
    _submit(capsys)
    argv = ["remote", "follow", "--campaign", DIR, "--wait-s", "5"]
    code = cli.main([*argv, "--report-out", "out", "--json"])
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    ran = [line["argv"][2] for line in lines if line.get("event") == "ran"]
    assert (code, lines[-1]["verdict"]) == (0, "pass")
    assert ran == ["fetch", "submit", "fetch"]
    assert {line.get("event") for line in lines[:-1]} == {"poll", "ran"}
    assert lines[-2]["next"]["argv"][1] == "report"
    assert len(_sbatch(fake)) == 3
    assert "summary.json" in lines[-1]["written"]
    assert Path("out", "summary.json").is_file()


def test_report_counts_lost_attempt(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SIGKILL ends plan job b after its rank started, and its retry passes. The
    campaign report reads b's cell lost, with the attempt's reason, and the plan
    inconclusive."""
    doc = yaml.safe_load(PLAN.read_text())
    # 30 ops of 100 ms keep b's rank running for 3 s, long enough to kill it.
    doc["jobs"][1]["params"]["sleep_ns"] = 100_000_000
    plan = Path("plan.yaml")
    plan.write_text(yaml.safe_dump(doc))
    assert _cli(capsys, _canary_fetched(capsys, plan))[0] == 0
    b = _campaign().jobs[2]
    log = tmp_path / "w" / "campaigns" / "q1" / "jobs" / b.job_id / "attempts/1/log"
    for _ in range(300):
        if log.exists() and "setup start" in log.read_text():
            break
        time.sleep(0.1)
    handle = str(_campaign().jobs[2].handle)
    os.killpg(int((fake / f"{handle}.pgid").read_text()), signal.SIGKILL)
    (fake / "jobs" / handle).write_text(f"FAILED prism:{b.job_id} prism-q1\n")
    # Status first finds the job gone from the queue, then 61 s later reads it lost.
    _status(capsys)
    monkeypatch.setenv("FAKE_CLOCK_SKEW", "61")
    doc = _status(capsys)
    assert _job(doc, b.job_id)["state"] == "lost"
    assert _cli(capsys, doc["next"]["argv"])[0] == 0
    assert "--retry lost" in _status(capsys)["next"]["why"]
    argv = ["prism", "remote", "submit", "--site", "site.yaml", "--plan", str(plan)]
    argv += ["--campaign", DIR, "--max-node-hours", "10", "--retry", "lost", "--json"]
    doc = _cli(capsys, argv)[1]
    report = _follow(capsys, doc, lambda argv: argv[1] == "report")
    code, doc = _cli(capsys, report)
    assert (code, doc["verdict"]) == (5, "inconclusive")
    cells = [
        (c["job"], c["attempts"], c["lost"], c["state"]) for c in doc["survivorship"]
    ]
    assert cells == [("a", 1, 0, "complete"), ("b", 2, 1, "lost")]
    [lost] = doc["survivorship"][1]["lost_detail"]
    assert lost.startswith(f"job {b.job_id} attempt 1: no exit code, no record")


def test_report_replicates_two_campaigns(
    fake: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two campaigns of one plan, run back to back, give a replication row per
    metric of its one cell, three repeats of 100 ops in each, and `--out` writes
    their noise document: a band per metric, invalid because both campaigns
    started on one UTC day."""
    doc = yaml.safe_load(PLAN.read_text())
    job = doc["jobs"][0]
    doc["jobs"] = [{**job, "repeat": 3, "params": {**job["params"], "ops": 100}}]
    plan = Path("plan.yaml")
    plan.write_text(yaml.safe_dump(doc))
    dirs = [f"prism-work/c1/campaigns/{name}" for name in ("q1", "q2")]
    for campaign in dirs:
        argv = ["remote", "submit", "--site", "site.yaml", "--plan", str(plan)]
        argv += ["--campaign", campaign, "--max-node-hours", "10", "--json"]
        assert cli.main(argv) == 0
        argv = ["remote", "follow", "--campaign", campaign, "--wait-s", "5", "--json"]
        assert cli.main(argv) == 0
        capsys.readouterr()
    argv = ["prism", "report", "--campaign", dirs[0], "--campaign", dirs[1]]
    code, doc = _cli(capsys, [*argv, "--out", "out", "--json"])
    assert code == 0
    metrics = ["ops_per_s", "latency_p50_ns", "latency_p99_ns"]
    assert [(r["metric"], r["state"]) for r in doc["replication"]] == [
        (m, "no band") for m in metrics
    ]
    noise = json.loads(Path("out", "noise.json").read_text())
    assert noise == doc["noise"]
    assert (noise["valid"], noise["why"], noise["days_apart"]) == (
        False,
        "the campaigns started on one UTC day",
        0,
    )
    assert [(b["metric"], b["cells"]) for b in noise["bands"]] == [
        (m, 1) for m in metrics
    ]


def _canary_fetched(capsys: pytest.CaptureFixture[str], plan: Path = PLAN) -> list[str]:
    """Submit, follow the canary to its fetch, and return the plan submit argv."""
    doc = _submit(capsys, plan)
    return _follow(capsys, doc, lambda argv: "--max-node-hours" in argv)


def _forget_canary() -> None:
    """Reset the local canary to planned, as a laptop that died before it saved
    the submit leaves it."""
    campaign = _campaign()
    canary = campaign.jobs[0].model_copy(
        update={"state": "planned", "attempt": 0, "handle": None}
    )
    jobs = [canary, *campaign.jobs[1:]]
    write_campaign(
        campaign.model_copy(update={"jobs": jobs}), Path(DIR, "campaign.json")
    )


def _job(doc: Doc, job_id: str) -> Doc:
    return next(j for j in doc["jobs"] if j["job_id"] == job_id)


CASES = [
    "handle-tmp",
    "handle-written-not-recorded",
    "record-unfetched",
    "killed-before-trap",
    "pre-claimed",
    "queue-down",
]


@pytest.mark.parametrize("case", CASES)
def test_rerun_converges(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Each crash window converges on a rerun of the command that crashed, with
    no second submit of an attempt."""
    remote = tmp_path / "w" / "campaigns" / "q1"
    if case in ("handle-tmp", "handle-written-not-recorded"):
        (fake / "hold").touch()
        _submit(capsys)
        canary = _campaign().jobs[0].job_id
        attempt = remote / "canary" / "jobs" / canary / "attempts" / "1"
        _forget_canary()
        if case == "handle-tmp":
            (attempt / "handle").unlink()
            (attempt / "handle.tmp").write_text("")
            (fake / "jobs" / "1001").unlink()
        doc = _status(capsys)
        want = ("ambiguous", None) if case == "handle-tmp" else ("submitted", "1001")
        assert (_job(doc, canary)["state"], _job(doc, canary)["handle"]) == want
        assert doc["next"]["ask_user"] is (case == "handle-tmp")
        _submit(capsys)
        assert len(_sbatch(fake)) == 1
    elif case == "record-unfetched":
        fetch = _follow(
            capsys,
            _submit(capsys),
            lambda argv: all(j.state == "succeeded" for j in _campaign().jobs),
        )
        real_link, links = os.link, [0]

        def link(src: Any, dst: Any) -> None:
            links[0] += 1
            if links[0] > 1:
                raise RuntimeError("killed after one record")
            real_link(src, dst)

        monkeypatch.setattr(os, "link", link)
        assert _cli(capsys, fetch)[0] == 70
        monkeypatch.setattr(os, "link", real_link)
        code, doc = _cli(capsys, fetch)
        assert (code, doc["fetched"], doc["skipped"], doc["missing"]) == (0, 1, 2, [])
        assert len(list(Path(DIR, "records").glob("*.json"))) == 2
    elif case == "killed-before-trap":
        _site(tmp_path, "sleep 300 && {bin} launch --ranks {ranks} -- {prism}")
        _submit(capsys)
        canary = _campaign().jobs[0].job_id
        started = remote / "canary" / "jobs" / canary / "attempts" / "1" / "started"
        for _ in range(100):
            if started.exists():
                break
            time.sleep(0.1)
        assert _job(_status(capsys), canary)["state"] == "running"
        # SIGKILL skips the EXIT trap, and squeue -t all then lists the job FAILED.
        os.killpg(int((fake / "1001.pgid").read_text()), signal.SIGKILL)
        (fake / "jobs" / "1001").write_text(f"FAILED prism:{canary} prism-q1\n")
        monkeypatch.setenv("FAKE_CLOCK_SKEW", "0")
        job = _job(_status(capsys), canary)
        assert (job["state"], job["absent_since"] is not None) == ("running", True)
        monkeypatch.setenv("FAKE_CLOCK_SKEW", "61")
        doc = _status(capsys)
        assert _job(doc, canary)["state"] == "lost"
        # The attempt started, so its log tail comes back before any retry.
        assert doc["next"]["argv"][:3] == ["prism", "remote", "fetch"]
        code, _ = _cli(capsys, doc["next"]["argv"])
        doc = _status(capsys)
        assert (code, _job(doc, canary)["state"]) == (0, "lost")
        assert doc["next"]["ask_user"] and "--retry lost" in doc["next"]["why"]
    elif case == "pre-claimed":
        plan = yaml.safe_load(PLAN.read_text())
        plan["jobs"].append({**plan["jobs"][1], "name": "c", "params": {"ops": 40}})
        Path("three.yaml").write_text(yaml.safe_dump(plan))
        submit = _canary_fetched(capsys, Path("three.yaml"))
        ids = [j.job_id for j in _campaign().jobs if j.role == "plan"]
        (remote / "jobs" / ids[1] / "attempts" / "1").mkdir(parents=True)
        (fake / "hold").touch()
        code, doc = _cli(capsys, submit)
        assert (code, [s["job_id"] for s in doc["submitted"]]) == (0, [ids[0], ids[2]])
        assert len(_sbatch(fake)) == 3
        assert _job(_status(capsys), ids[1])["state"] == "ambiguous"
    else:
        (fake / "hold").touch()
        _submit(capsys)
        before = Path(DIR, "campaign.json").read_bytes()
        (fake / "squeue.fail").touch()
        code, doc = _cli(
            capsys, ["prism", "remote", "status", "--campaign", DIR, "--json"]
        )
        assert (code, doc["error"]["kind"], doc["error"]["details"]) == (
            4,
            "io_error",
            [{"loc": "remote.status", "msg": "script ended early"}],
        )
        assert Path(DIR, "campaign.json").read_bytes() == before
        (fake / "squeue.fail").unlink()
        assert _status(capsys)["counts"]["lost"] == 0


def test_cancel_one_of_two(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--only` cancels one of two queued plan jobs, and the other stays queued."""
    submit = _canary_fetched(capsys)
    (fake / "hold").touch()
    assert _cli(capsys, submit)[0] == 0
    first, second = [j.job_id for j in _campaign().jobs if j.role == "plan"]
    argv = ["prism", "remote", "cancel", "--campaign", DIR, "--only", first, "--json"]
    code, doc = _cli(capsys, argv)
    assert (code, [c["job_id"] for c in doc["cancelled"]]) == (0, [first])
    jobs = tmp_path / "w" / "campaigns" / "q1" / "jobs"
    assert (jobs / first / "attempts" / "1" / "cancel").exists()
    assert not (jobs / second / "attempts" / "1" / "cancel").exists()
    assert sorted(p.name for p in (fake / "jobs").iterdir()) == ["1003"]
    doc = _status(capsys)
    states = (_job(doc, first)["state"], _job(doc, second)["state"])
    assert states == ("cancelled", "submitted")


def test_fetch_output_cap(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record past the stream cap stays on the cluster with a quarantine note
    in the campaign dir. Fetch output past 358 MiB from a sender that ignores
    the caps kills the step before the laptop decodes any of it."""
    (fake / "hold").touch()
    _submit(capsys)
    huge = tmp_path / "w" / "campaigns" / "q1" / "records" / "huge.json"
    huge.parent.mkdir()
    with huge.open("wb") as file:
        file.truncate(300 * 2**20)  # sparse, so it takes no disk
    fetch = ["prism", "remote", "fetch", "--campaign", DIR, "--json"]
    code, doc = _cli(capsys, fetch)
    assert code == 0, doc
    assert doc["quarantined"] == ["huge.json"]
    assert doc["warnings"] == [
        (
            f"{huge} holds 314572800 bytes, more than the 268433408 bytes that"
            " one fetch carries, so no fetch brings it; quarantine/huge.json in"
            " this campaign dir notes it"
        )
    ]
    assert not Path(DIR, "records", "huge.json").exists()

    site_path = Path(_campaign().site)
    site = yaml.safe_load(site_path.read_text())
    site["access"] = {
        "via": "command",
        "exec": ["sh", "-c", "head -c 400000000 /dev/zero"],
        "workdir": site["access"]["workdir"],
    }
    site_path.write_text(yaml.safe_dump(site))
    code, doc = _cli(capsys, fetch)
    assert (code, doc["error"]["details"]) == (
        4,
        [{"loc": "remote.fetch", "msg": "output exceeds 375390208 bytes"}],
    )
    assert not Path(DIR, "records").exists()
