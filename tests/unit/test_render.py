# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Launch rendering: the node math, the golden `launch.sh`, `job.json`, and
`manifest.json` that `plan expand --site` writes for each shipped profile, its
errors, the order of the Slurm header, site limits, the attempt markers a slurm
or local `launch.sh` writes, the CPU policy lead it waits before PRISM starts, and what a site gives a job: mount paths, a neighbor's QoS
cap, and the server cache warnings."""

import json
import os
import shlex
import signal
import subprocess
import time
import typing
from pathlib import Path

import pytest
import yaml
from support.golden import read_tree
from support.ranks import HANG_S
from support.signals import default_stops

from prism_bench.cli import main
from prism_bench.errors import ErrorKind, UsageError
from prism_bench.plan.expand import PlannedJob, expand, load_plan
from prism_bench.plan.model import JobSpec, QualificationPlan
from prism_bench.sites.profile import (
    CpuPolicy,
    Scheduler,
    SiteProfile,
    load_site,
    policy_lead_s,
)
from prism_bench.sites.render import (
    nodes_for,
    render_job,
    render_manifest,
    write_expansion,
)

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "golden" / "render"
PLAN = ROOT / "tests" / "fixtures" / "plans" / "render.yaml"
JOB = "jobs/475554858914"


@pytest.mark.parametrize(
    ("ranks", "per_node", "expected"),
    [(16, 8, (2, 8)), (4, 8, (1, 4)), (8, None, (1, 8))],
)
def test_nodes_for(ranks: int, per_node: int | None, expected: tuple[int, int]) -> None:
    assert nodes_for(ranks, per_node) == expected


def test_nodes_for_partial_node() -> None:
    with pytest.raises(UsageError, match="^12 ranks do not fill nodes of 8$") as info:
        nodes_for(12, 8)
    assert info.value.kind is ErrorKind.VALIDATION


def expand_site(
    out: str | Path,
    site: str | Path,
    plan: Path = PLAN,
    *,
    as_json: bool = True,
) -> int:
    """Run `prism plan expand <plan> --site <site> --out <out>`, where a bare
    scheduler name as `site` means the shipped `sites/<site>.yaml`."""
    if isinstance(site, str):
        site = ROOT / "sites" / f"{site}.yaml"
    argv = ["plan", "expand", str(plan), "--site", str(site), "--out", str(out)]
    return main([*argv, "--json"] if as_json else argv)


# A scheduler value with no RENDER_ARMS row or no golden directory fails here.
@pytest.mark.parametrize("scheduler", typing.get_args(Scheduler))
def test_golden(
    scheduler: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`plan expand --site` on the render plan writes the golden tree, with every
    path absolute from the resolved `--out`, and prints one row per job."""
    monkeypatch.chdir(tmp_path)
    assert expand_site("out", scheduler) == 0
    out = str((tmp_path / "out").resolve())
    tree = {k: v.replace(out, "/out") for k, v in read_tree(Path(out)).items()}
    golden = read_tree(GOLDEN / scheduler)
    # Both sides use read_tree, so pin the golden's paths: an empty or flat read fails.
    assert sorted(golden) == [
        f"{JOB}/job.json",
        f"{JOB}/launch.sh",
        "manifest.json",
    ]
    assert tree == golden
    assert (Path(out) / JOB / "launch.sh").stat().st_mode & 0o777 == 0o755
    submit = {"local": "bash", "slurm": "sbatch --wait"}[scheduler]
    assert json.loads(capsys.readouterr().out) == {
        "plan": "render",
        "site": scheduler,
        "manifest": f"{out}/manifest.json",
        "jobs": [
            {
                "job_id": "475554858914",
                "job": "sleep",
                "path": f"{out}/{JOB}/job.json",
                "launch": f"{out}/{JOB}/launch.sh",
                "submit": f"{submit} {out}/{JOB}/launch.sh",
            }
        ],
        "warnings": [],
    }


def test_expand_site_named_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`site` is the profile's name, not its scheduler, and the text mode prints
    one `<job_id>  <job>  <submit>` row per job."""
    doc = yaml.safe_load((ROOT / "sites" / "slurm.yaml").read_text())
    doc["name"] = "lab"
    site = tmp_path / "lab.yaml"
    site.write_text(yaml.safe_dump(doc))
    assert expand_site(tmp_path / "out", site) == 0
    assert json.loads(capsys.readouterr().out)["site"] == "lab"
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert (manifest["site"], manifest["scheduler"]) == ("lab", "slurm")
    assert expand_site(tmp_path / "out", site, as_json=False) == 0
    assert capsys.readouterr().out == (
        f"475554858914  sleep  sbatch --wait {tmp_path}/out/{JOB}/launch.sh\n"
    )


# Two plan jobs that do not fill nodes of 8, the first in two repeats.
UNFIT_JOBS = """
  - name: wide
    scenario: selftest.sleep
    target: scratch
    ranks: 12
    repeat: 2
  - name: odd
    scenario: selftest.sleep
    target: scratch
    ranks: 10
"""


@pytest.mark.parametrize(
    ("extra", "out", "error"),
    [
        pytest.param(
            UNFIT_JOBS,
            "out",
            {
                "kind": "validation",
                "message": "plan has 2 errors on site slurm",
                "rank": None,
                "details": [
                    {"loc": "jobs[1].ranks", "msg": "12 ranks do not fill nodes of 8"},
                    {"loc": "jobs[2].ranks", "msg": "10 ranks do not fill nodes of 8"},
                ],
            },
            id="partial-node",
        ),
        pytest.param(
            "",
            "file",
            {
                "kind": "usage",
                "message": "cannot write {tmp}/file/jobs/475554858914/job.json: "
                "Not a directory",
                "rank": None,
                "details": [],
            },
            id="out-is-a-file",
        ),
    ],
)
def test_expand_site_error(
    extra: str,
    out: str,
    error: dict[str, typing.Any],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Jobs that do not fill whole nodes fail before any file is written, one entry
    per plan job, and an unwritable `--out` fails as `usage`, both exit 2 with no
    manifest."""
    plan = tmp_path / "plan.yaml"
    plan.write_text(PLAN.read_text() + extra)
    (tmp_path / "file").touch()
    assert expand_site(tmp_path / out, "slurm", plan) == 2
    error["message"] = error["message"].format(tmp=tmp_path)
    assert json.loads(capsys.readouterr().out) == {"error": error}
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["file", "plan.yaml"]


COUNTS = "would change the runs PRISM counts for each job"


@pytest.mark.parametrize(
    ("entry", "bin_", "out", "limits", "msg"),
    [
        pytest.param(
            "--comment={bin}",
            "prism\n#SBATCH --array=0-3",
            "out",
            None,
            "must be one line, with text from install.bin",
            id="bin-newline",
        ),
        pytest.param(
            "--comment={bin}",
            "prism -a 0-3",
            "out",
            None,
            f"--array {COUNTS}, with text from install.bin",
            id="bin-short-array",
        ),
        pytest.param(
            "--comment={prism}",
            "prism hetjob",
            "out",
            None,
            f"hetjob {COUNTS}, with text from install.bin or the out dir",
            id="prism-hetjob",
        ),
        pytest.param(
            "--comment={job_file}",
            "prism",
            "o hetjob",
            None,
            f"hetjob {COUNTS}, with text from the out dir",
            id="out-dir-hetjob",
        ),
        pytest.param(
            "--comment={bin}",
            "prism -t 9",
            "out",
            {"max_nodes": 2, "max_job_minutes": 5, "max_node_hours": 1},
            f"--time {COUNTS}, with text from install.bin",
            id="bin-time-beside-limits",
        ),
        pytest.param("--comment={bin}", "prism -t 9", "out", None, None, id="bin-time"),
    ],
)
def test_filled_sbatch_checked(
    entry: str,
    bin_: str,
    out: str,
    limits: dict[str, int] | None,
    msg: str | None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A `launch.sbatch` template that `parse_site` accepts, filled with text
    from `install.bin` or the out dir that adds a directive line or an option
    that changes the runs or nodes of a job, fails expansion as a site error at
    the entry, naming that input, before any file is written. Without `limits`,
    a filled `-t` passes."""
    doc = yaml.safe_load((ROOT / "sites" / "slurm.yaml").read_text())
    doc["launch"]["sbatch"] = [entry]
    doc["install"] = {"bin": bin_}
    doc["limits"] = limits
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump(doc))
    if msg is None:
        assert expand_site(tmp_path / out, site) == 0
        launch = (tmp_path / out / JOB / "launch.sh").read_text().splitlines()
        assert launch[3] == "#SBATCH --comment=prism -t 9"
        return
    assert expand_site(tmp_path / out, site) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "validation",
            "message": "site profile has 1 error",
            "rank": None,
            "details": [{"loc": "launch.sbatch[0]", "msg": msg}],
        }
    }
    assert [p.name for p in tmp_path.iterdir()] == ["site.yaml"]


def test_write_failure_leaves_no_temp_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """When the rename onto `launch.sh` fails, here because a directory holds the
    path (EISDIR, rename(2)), expansion exits 2 as `usage` and leaves no temp
    file in the job dir."""
    job_dir = tmp_path / "out" / JOB
    (job_dir / "launch.sh").mkdir(parents=True)
    assert expand_site(tmp_path / "out", "slurm") == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "usage",
            "message": f"cannot write {job_dir}/launch.sh: Is a directory",
            "rank": None,
            "details": [],
        }
    }
    assert sorted(p.name for p in job_dir.iterdir()) == ["job.json", "launch.sh"]


# The attempt-marker lines after `M=<job dir>` in a slurm `launch.sh`.
PREAMBLE_TAIL = [
    'A="$M/attempts/${PRISM_ATTEMPT:-0}"',
    'mkdir -p "$A"',
    (
        'echo "${SLURM_JOB_ID:-unset}" > "$A/started.tmp" && '
        'mv "$A/started.tmp" "$A/started"'
    ),
    (
        'trap \'echo $? > "$A/exit_code.tmp" && '
        'mv "$A/exit_code.tmp" "$A/exit_code"\' EXIT'
    ),
    "trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP",
]
STAGE_EXPORT = 'export PRISM_STAGE_DIR="${PRISM_STAGE_DIR-/tmp}"'


def test_golden_reviewed_lines() -> None:
    """The lines a reviewer checked by hand, so a regenerated golden cannot drift
    from them."""
    slurm = (GOLDEN / "slurm" / JOB / "launch.sh").read_text().splitlines()
    assert slurm[1:3] == ["#SBATCH --nodes=2", "#SBATCH --ntasks-per-node=8"]
    assert "set -euo pipefail" in slurm
    assert slurm[-1] == (
        "srun --ntasks=16 --ntasks-per-node=8 prism run selftest.sleep "
        f"--job /out/{JOB}/job.json --out /out/records"
    )
    start = slurm.index("set -euo pipefail") + 1
    assert slurm[start : start + 6] == [f"M=/out/{JOB}", *PREAMBLE_TAIL]
    local = (GOLDEN / "local" / JOB / "launch.sh").read_text().splitlines()
    assert local[1] == "#PRISM_LOCAL --time=60"
    assert local[6] == (
        'echo "${PRISM_HANDLE:-unset}" > "$A/started.tmp" && '
        'mv "$A/started.tmp" "$A/started"'
    )
    assert local[-1] == (
        "prism launch --ranks 16 -- prism run selftest.sleep "
        f"--job /out/{JOB}/job.json --out /out/records"
    )
    assert json.loads((GOLDEN / "slurm" / "manifest.json").read_text()) == {
        "scheduler": "slurm",
        "plan": "render",
        "site": "slurm",
        "jobs": [
            {
                "job": "sleep",
                "job_file": f"/out/{JOB}/job.json",
                "job_id": "475554858914",
                "launch": f"/out/{JOB}/launch.sh",
                "nodes": 2,
                "ranks": 16,
                "submit": f"sbatch --wait /out/{JOB}/launch.sh",
            }
        ],
    }


@pytest.mark.parametrize(
    ("max_nodes", "error"),
    [
        pytest.param(2, None, id="time-line"),
        pytest.param(
            1,
            {
                "kind": "validation",
                "message": "plan has 1 error on site slurm",
                "rank": None,
                "details": [
                    {"loc": "jobs[0].ranks", "msg": "needs 2 nodes, site limit is 1"}
                ],
            },
            id="over-max-nodes",
        ),
    ],
)
def test_limits(
    max_nodes: int,
    error: dict[str, typing.Any] | None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`limits.max_job_minutes` renders `#SBATCH --time` right after the task
    layout, and a job of more nodes than `limits.max_nodes` fails, exit 2, before
    any file is written."""
    doc = yaml.safe_load((ROOT / "sites" / "slurm.yaml").read_text())
    doc["launch"]["sbatch"].remove("--time=01:00:00")
    doc["limits"] = {"max_nodes": max_nodes, "max_job_minutes": 30, "max_node_hours": 4}
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump(doc))
    out = tmp_path / "out"
    if error is not None:
        assert expand_site(out, site) == 2
        assert json.loads(capsys.readouterr().out) == {"error": error}
        assert not out.exists()
        return
    assert expand_site(out, site) == 0
    lines = (out / JOB / "launch.sh").read_text().splitlines()
    assert lines[1:5] == [
        "#SBATCH --nodes=2",
        "#SBATCH --ntasks-per-node=8",
        "#SBATCH --time=30",
        "#SBATCH --exclusive",
    ]
    assert lines.count("#SBATCH --time=30") == 1


@pytest.mark.parametrize(
    ("rank", "sig", "code"),
    [
        pytest.param("exit 3", None, 3, id="exit-3"),
        pytest.param("sleep 30", signal.SIGTERM, 143, id="sigterm"),
    ],
)
@pytest.mark.parametrize(
    ("scheduler", "var", "handle"),
    [("local", "PRISM_HANDLE", "4242-99"), ("slurm", "SLURM_JOB_ID", "4242")],
    ids=["local", "slurm"],
)
def test_preamble_markers(
    scheduler: str,
    var: str,
    handle: str,
    rank: str,
    sig: signal.Signals | None,
    code: int,
    tmp_path: Path,
) -> None:
    """A slurm or local `launch.sh` run under bash records the scheduler's handle
    in `started` and its exit status in `exit_code`, and SIGTERM to its process
    group, as Slurm and the local watchdog send at the time limit, still leaves
    `exit_code` 143."""
    ready = tmp_path / "ready"
    script = tmp_path / "rank.sh"
    script.write_text(f": > {shlex.quote(str(ready))}\n{rank}\n")
    doc = yaml.safe_load((ROOT / "sites" / f"{scheduler}.yaml").read_text())
    doc["launch"]["command"] = f"sh {shlex.quote(str(script))}"
    job = JobSpec(
        job_id="abc", scenario="s", params={}, target="/t", ranks=1, repeat_index=0
    )
    launch = tmp_path / "launch.sh"
    launch.write_text(render_job(SiteProfile.model_validate(doc), job, tmp_path))
    env = {**os.environ, "PRISM_ATTEMPT": "2", var: handle}
    proc = subprocess.Popen(
        ["bash", str(launch)],
        env=env,
        start_new_session=True,
        preexec_fn=default_stops,  # noqa: PLW1509, the hook takes no lock
    )
    if sig is not None:
        # The rank script starts after every trap is set, so the signal cannot land
        # between `started` and the TERM trap.
        deadline = time.monotonic() + HANG_S
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        os.killpg(proc.pid, sig)
    assert proc.wait(timeout=HANG_S) == code
    attempt = tmp_path / "jobs" / "abc" / "attempts" / "2"
    assert sorted(p.name for p in attempt.iterdir()) == ["exit_code", "started"]
    assert (attempt / "started").read_text() == f"{handle}\n"
    assert (attempt / "exit_code").read_text() == f"{code}\n"


def test_slurm_launch_order() -> None:
    """Every optional Slurm field, in the order sbatch must read them: directives
    before the first command, `--time` from `limits` and then `--cpus-per-task`
    right after `--ntasks-per-node`, templated `sbatch` entries with `${VAR}` left
    to the shell, the attempt markers under the quoted job dir, and env values
    exported literally, sorted by key."""
    profile = SiteProfile.model_validate(
        {
            "schema": "prism.site/v1",
            "name": "cluster",
            "scheduler": "slurm",
            "mounts": {"scratch": "/mnt/s"},
            "launch": {
                "command": "srun {prism}",
                "ranks_per_node": 4,
                "cpus_per_rank": 24,
                "partition": "batch",
                "account": "proj",
                "sbatch": ["--qos={nodes}x", "--comment=${nodes}", "--comment={bin}"],
            },
            "env": {"PATH": "/x:$PATH", "A": "1 2"},
            "install": {"setup": ["export PATH=/opt/p:$PATH"], "bin": "/opt/p/prism"},
            "limits": {"max_nodes": 2, "max_job_minutes": 90, "max_node_hours": 8},
        }
    )
    job = JobSpec(
        job_id="abc",
        scenario="selftest.sleep",
        params={},
        target="/mnt/s",
        ranks=8,
        repeat_index=0,
    )
    assert render_job(profile, job, "/o d").splitlines() == [
        "#!/usr/bin/env bash",
        "#SBATCH --nodes=2",
        "#SBATCH --ntasks-per-node=4",
        "#SBATCH --time=90",
        "#SBATCH --cpus-per-task=24",
        "#SBATCH --partition=batch",
        "#SBATCH --account=proj",
        "#SBATCH --qos=2x",
        "#SBATCH --comment=${nodes}",
        "#SBATCH --comment=/opt/p/prism",
        "set -euo pipefail",
        "M='/o d/jobs/abc'",
        *PREAMBLE_TAIL,
        "export A='1 2'",
        "export PATH='/x:$PATH'",
        STAGE_EXPORT,
        "export PATH=/opt/p:$PATH",
        (
            "srun /opt/p/prism run selftest.sleep --job '/o d/jobs/abc/job.json' "
            "--out '/o d/records'"
        ),
    ]


@pytest.mark.parametrize("scheduler", ["local", "slurm"])
@pytest.mark.parametrize(
    ("env", "exports"),
    [
        pytest.param({}, [], id="no-env"),
        pytest.param({"PRISM_STAGE_DIR": ""}, ["export PRISM_STAGE_DIR=''"], id="env"),
    ],
)
def test_stage_dir_export_order(
    scheduler: str, env: dict[str, str], exports: list[str]
) -> None:
    """Both schedulers export the staging default after `env` and before `install.setup`."""
    profile = load_site(ROOT / "sites" / f"{scheduler}.yaml")
    profile = profile.model_copy(
        update={
            "env": env,
            "install": profile.install.model_copy(update={"setup": ["echo setup"]}),
        }
    )
    job = JobSpec(
        job_id="abc",
        scenario="selftest.sleep",
        params={},
        target="/t",
        ranks=2,
        repeat_index=0,
    )
    lines = render_job(profile, job, "/out").splitlines()
    first = lines.index(PREAMBLE_TAIL[-1]) + 1
    assert lines[first:-1] == [*exports, STAGE_EXPORT, "echo setup"]


@pytest.mark.parametrize(
    ("ranks", "per_node", "expected"),
    [
        (4, 8, "srun -N1 --ntasks=4 --ntasks-per-node=4 p '/o d/jobs/abc/job.json'"),
        (8, None, "srun -N1 --ntasks=8 --ntasks-per-node=8 p '/o d/jobs/abc/job.json'"),
        (16, 8, "srun -N2 --ntasks=16 --ntasks-per-node=8 p '/o d/jobs/abc/job.json'"),
    ],
)
def test_command_keys(
    tmp_path: Path, ranks: int, per_node: int | None, expected: str
) -> None:
    """`load_site` accepts these keys, `{nodes}` and `{ranks_per_node}` take the
    values `nodes_for` returns rather than the profile's `ranks_per_node`, and
    `{job_file}` is the quoted path of the job's `job.json`."""
    doc = yaml.safe_load((ROOT / "sites" / "slurm.yaml").read_text())
    doc["launch"]["command"] = (
        "srun -N{nodes} --ntasks={ranks} --ntasks-per-node={ranks_per_node} p {job_file}"
    )
    doc["launch"]["ranks_per_node"] = per_node
    (tmp_path / "site.yaml").write_text(yaml.safe_dump(doc))
    job = JobSpec(
        job_id="abc", scenario="s", params={}, target="/t", ranks=ranks, repeat_index=0
    )
    rendered = render_job(load_site(tmp_path / "site.yaml"), job, "/o d")
    assert rendered.splitlines()[-1] == expected


def test_expand_again_keeps_readers(tmp_path: Path) -> None:
    """A second expansion into one dir, as each submit stages the campaign again,
    replaces each `launch.sh` by rename: a scheduler that opened it before reads
    the old script whole, the path holds the new one at mode 0755, and no temp
    file is left."""
    site = load_site(ROOT / "sites" / "slurm.yaml")
    plan = load_plan(PLAN)
    write_expansion(site, plan, expand(plan, site), tmp_path)
    launch = tmp_path / JOB / "launch.sh"
    old = launch.read_bytes()
    moved = site.model_copy(
        update={"install": site.install.model_copy(update={"bin": "/opt/new/prism"})}
    )
    with launch.open("rb") as reader:
        write_expansion(moved, plan, expand(plan, moved), tmp_path)
        assert reader.read() == old
    assert b"/opt/new/prism run" in launch.read_bytes()
    assert launch.stat().st_mode & 0o777 == 0o755
    assert [p.name for p in (tmp_path / JOB).iterdir() if p.name.startswith(".")] == []


def test_manifest_order_and_submit_quoting() -> None:
    """Rows follow the order of `jobs`, and `submit` quotes the launch path."""
    profile = load_site(ROOT / "sites" / "local.yaml")
    jobs = [
        PlannedJob(
            name,
            "/t",
            JobSpec(
                job_id=name,
                scenario="s",
                params={},
                target="/t",
                ranks=1,
                repeat_index=0,
            ),
        )
        for name in ("b", "a")
    ]
    rows = json.loads(render_manifest(profile, "p", jobs, "/o d"))["jobs"]
    assert [(r["job"], r["submit"]) for r in rows] == [
        ("b", "bash '/o d/jobs/b/launch.sh'"),
        ("a", "bash '/o d/jobs/a/launch.sh'"),
    ]


def test_local_without_limits() -> None:
    """A local site ignores `cpus_per_rank`, and without `limits` it writes no
    `#PRISM_LOCAL` line, which local.sh preflight then refuses."""
    profile = load_site(ROOT / "sites" / "local.yaml")
    bare = profile.model_copy(
        update={
            "launch": profile.launch.model_copy(update={"cpus_per_rank": 4}),
            "limits": None,
        }
    )
    job = JobSpec(
        job_id="abc", scenario="s", params={}, target="/t", ranks=2, repeat_index=0
    )
    assert render_job(bare, job, "/o").splitlines() == [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "M=/o/jobs/abc",
        *[line.replace("SLURM_JOB_ID", "PRISM_HANDLE") for line in PREAMBLE_TAIL],
        STAGE_EXPORT,
        (
            "prism launch --ranks 2 -- prism run s --job /o/jobs/abc/job.json "
            "--out /o/records"
        ),
    ]


def local_site(**mounts: str | dict[str, typing.Any]) -> SiteProfile:
    """Return the shipped local profile with `mounts` in place of its own."""
    doc = yaml.safe_load((ROOT / "sites" / "local.yaml").read_text())
    return SiteProfile.model_validate({**doc, "mounts": mounts})


@pytest.mark.parametrize(
    ("victim_target", "neighbor", "expected"),
    [
        pytest.param("scratch", {"target": "a"}, 160e9, id="mount-cap"),
        pytest.param("a", {}, 160e9, id="victim-target"),
        pytest.param("scratch", {"target": "a", "qos_cap_bps": 1e9}, 1e9, id="plan"),
        pytest.param("scratch", {"target": ["a", "scratch"]}, None, id="two"),
        pytest.param("scratch", {}, None, id="no-cap"),
    ],
)
def test_qos_cap_copied(
    victim_target: str, neighbor: dict[str, typing.Any], expected: float | None
) -> None:
    """A neighbor whose one target maps to a mount with `qos_cap_bps` takes the cap
    when the plan leaves it null, and the job id stays the id without `--site`."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "qos",
            "intent": "qos",
            "targets": {"scratch": "/plan/scratch", "a": "/plan/a"},
            "jobs": [
                {
                    "name": "v",
                    "scenario": "metadata.create",
                    "target": victim_target,
                    "ranks": 2,
                    "params": {"duration_s": 1},
                    "neighbor": {"ranks": 1, "scenario": "data.write", **neighbor},
                }
            ],
        }
    )
    site = local_site(a={"path": "/mnt/a", "qos_cap_bps": 160000000000})
    [(_, _, with_site)] = expand(plan, site)
    [(_, _, without)] = expand(plan)
    assert with_site.neighbor is not None
    assert with_site.neighbor.qos_cap_bps == expected
    assert with_site.job_id == without.job_id


def test_null_target() -> None:
    """A null plan target takes its path from the site's mount, ids do not depend on
    the site, and with no mount to give the path it is a validation error."""
    doc = yaml.safe_load(PLAN.read_text())
    doc["targets"]["scratch"] = None
    null = QualificationPlan.model_validate(doc)
    [(_, _, spec)] = expand(null, local_site(scratch="/mnt/x"))
    assert (spec.target, spec.job_id) == ("/mnt/x", "475554858914")
    [(_, _, unsited)] = expand(load_plan(PLAN))
    assert unsited.job_id == "475554858914"
    for site, msg in [
        (None, "no path in plan and no --site given"),
        (local_site(other="/mnt/o"), "no path in plan and no mount in local"),
    ]:
        with pytest.raises(UsageError) as info:
            expand(null, site)
        assert info.value.kind is ErrorKind.VALIDATION
        pairs = [(d["loc"], d["msg"]) for d in info.value.details]
        assert pairs == [("targets.scratch", msg)]


def cache_plan(tmp_path: Path, scenario: str, params: dict[str, typing.Any]) -> Path:
    """Write a plan of one 4-rank job named `read` or `fio`, run twice, on target
    `scratch`, and return its path."""
    name = {"data.read": "read", "fio.job": "fio"}[scenario]
    doc = {
        "schema": "prism.plan/v1",
        "name": "cache",
        "intent": "cache",
        "targets": {"scratch": None},
        "jobs": [
            {
                "name": name,
                "scenario": scenario,
                "target": "scratch",
                "ranks": 4,
                "repeat": 2,
                "params": params,
            }
        ],
    }
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


# tests/conftest.py shrinks the default pool to 1 MiB, so the reads name the
# shipped 64 MiB.
READ_1GIB = {
    "files_per_rank": 4,
    "file_size": "1GiB",
    "cache": "cold",
    "pool_bytes": "64MiB",
}
SERVER_CACHE = (
    "under twice the server cache of mount scratch; cold reads may come from server "
    "cache"
)
READ_UNDER = f"job read phase read-1073741824 counts 17179869184 bytes, {SERVER_CACHE}"
POOL = (
    "under twice the server cache of mount scratch; a server that deduplicates or "
    "caches by content can serve cold reads from far fewer bytes"
)
READ_POOL = (
    "job read phase read-1073741824 counts 17179869184 bytes, but its files repeat "
    f"one 67108864-byte pool, {POOL}"
)


@pytest.mark.parametrize(
    ("scenario", "params", "server_cache", "expected"),
    [
        pytest.param(
            "data.read",
            READ_1GIB,
            "16GiB",
            [READ_UNDER],
            id="read-under",
        ),
        # At or over twice the cache the count gives no warning, but the 64 MiB
        # pool does.
        pytest.param("data.read", READ_1GIB, "8GiB", [READ_POOL], id="read-equal"),
        pytest.param("data.read", READ_1GIB, "4GiB", [READ_POOL], id="read-over"),
        pytest.param(
            "data.read", {**READ_1GIB, "cache": "as-is"}, "16GiB", [], id="read-as-is"
        ),
        # The count does not shrink for reads of one file and a quarter of its
        # ranges.
        pytest.param(
            "data.read",
            {**READ_1GIB, "read_fraction": 0.25, "hot": True, "layout": "shared"},
            "16GiB",
            [READ_UNDER],
            id="read-part",
        ),
        # A pool of twice the cache gives no warning, and one a grain smaller does.
        pytest.param(
            "data.read",
            {**READ_1GIB, "pool_bytes": "8GiB"},
            "4GiB",
            [],
            id="read-pool-equal",
        ),
        pytest.param(
            "data.read",
            {**READ_1GIB, "pool_bytes": 8589930496},
            "4GiB",
            [
                (
                    "job read phase read-1073741824 counts 17179869184 bytes, but its "
                    f"files repeat one 8589930496-byte pool, {POOL}"
                )
            ],
            id="read-pool-under",
        ),
        pytest.param(
            "data.read", {**READ_1GIB, "cache": "warm"}, "4GiB", [], id="read-warm"
        ),
        pytest.param(
            "fio.job",
            {"job": "tiny"},
            "16GiB",
            [
                *(
                    f"job fio section {s} counts 1073741824 bytes, {SERVER_CACHE}"
                    for s in ("read-throughput", "read-iops", "read-and-write-80")
                ),
                "job fio at 4 ranks lays out 1 GiB of files per node, 1 GiB in total",
            ],
            id="fio-tiny",
        ),
        pytest.param(
            "fio.job",
            {"job": "[r]\nrw=randread\n[w]\nrw=write\n"},
            "16GiB",
            [
                (
                    "job fio section r size unknown; cannot compare with the server "
                    "cache of mount scratch"
                ),
                "job fio at 4 ranks lays out files of unknown size",
            ],
            id="fio-sizeless",
        ),
        # fio reads by default, and under its default kb_base=1024 an IEC prefix
        # is a power of 10.
        pytest.param(
            "fio.job",
            {"job": "[r]\nsize=1GiB\n"},
            "16GiB",
            [
                f"job fio section r counts 4000000000 bytes, {SERVER_CACHE}",
                (
                    "job fio at 4 ranks lays out 3.72529 GiB of files per node, "
                    "3.72529 GiB in total"
                ),
            ],
            id="fio-iec",
        ),
        pytest.param(
            "fio.job",
            {"job": "[global]\nkb_base=1000\n[r]\nsize=1GiB\n"},
            "16GiB",
            [
                f"job fio section r counts 4294967296 bytes, {SERVER_CACHE}",
                "job fio at 4 ranks lays out 4 GiB of files per node, 4 GiB in total",
            ],
            id="fio-kb-base",
        ),
        # fio reads a size with the kb_base of the section that sets it, so a later
        # kb_base=1000 leaves the global 1GiB at 10**9 bytes.
        pytest.param(
            "fio.job",
            {"job": "[global]\nsize=1GiB\n[r]\nkb_base=1000\n"},
            "16GiB",
            [
                f"job fio section r counts 4000000000 bytes, {SERVER_CACHE}",
                (
                    "job fio at 4 ranks lays out 3.72529 GiB of files per node, "
                    "3.72529 GiB in total"
                ),
            ],
            id="fio-kb-base-after-size",
        ),
        # fio reads kb_base up to its first `,` or `:`.
        pytest.param(
            "fio.job",
            {"job": "[global]\nkb_base=1000,x\n[r]\nsize=1GiB\n"},
            "16GiB",
            [
                f"job fio section r counts 4294967296 bytes, {SERVER_CACHE}",
                "job fio at 4 ranks lays out 4 GiB of files per node, 4 GiB in total",
            ],
            id="fio-kb-base-comma",
        ),
        # A prefix with `i` but no `b` keeps kb_base's base, as `G` does.
        pytest.param(
            "fio.job",
            {"job": "[r]\nsize=1Gi\n"},
            "16GiB",
            [
                f"job fio section r counts 4294967296 bytes, {SERVER_CACHE}",
                "job fio at 4 ranks lays out 4 GiB of files per node, 4 GiB in total",
            ],
            id="fio-gi",
        ),
        # fio reads rw up to its first `,` or `:`, and readwrite as rw.
        pytest.param(
            "fio.job",
            {"job": "[r]\nrw=randread:8\nsize=1G\n"},
            "16GiB",
            [
                f"job fio section r counts 4294967296 bytes, {SERVER_CACHE}",
                "job fio at 4 ranks lays out 4 GiB of files per node, 4 GiB in total",
            ],
            id="fio-rw-suffix",
        ),
        pytest.param(
            "fio.job",
            {"job": "[w]\nreadwrite=write\nsize=1G\n"},
            "16GiB",
            ["job fio at 4 ranks lays out 4 GiB of files per node, 4 GiB in total"],
            id="fio-readwrite-alias",
        ),
        # fio reads a count in 0x hex too, so each rank runs 2 clones of 1 GiB.
        pytest.param(
            "fio.job",
            {"job": "[r]\nsize=1G\nnumjobs=0x2\n"},
            "16GiB",
            [
                f"job fio section r counts 8589934592 bytes, {SERVER_CACHE}",
                "job fio at 4 ranks lays out 8 GiB of files per node, 8 GiB in total",
            ],
            id="fio-hex-numjobs",
        ),
    ],
)
def test_server_cache_warning(
    scenario: str,
    params: dict[str, typing.Any],
    server_cache: str,
    expected: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`plan expand --json` lists, once per plan job and read, each read whose
    count of bytes is under twice the server cache of its mount, or whose pool is
    when its count is not, then each fio job's file population, and text mode
    prints the same lines on stderr."""
    if "\n" in params.get("job", ""):
        (tmp_path / "job.fio").write_text(params["job"])
        params = {"job": str(tmp_path / "job.fio")}
    bytes_ = {"4GiB": 4 * 2**30, "8GiB": 8 * 2**30, "16GiB": 16 * 2**30}
    mount = {"path": str(tmp_path), "server_cache_bytes": bytes_[server_cache]}
    doc = yaml.safe_load((ROOT / "sites" / "local.yaml").read_text())
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump({**doc, "mounts": {"scratch": mount}}))
    plan = cache_plan(tmp_path, scenario, params)
    assert expand_site(tmp_path / "out", site, plan) == 0
    assert json.loads(capsys.readouterr().out)["warnings"] == expected
    assert expand_site(tmp_path / "out", site, plan, as_json=False) == 0
    assert capsys.readouterr().err.splitlines() == expected


@pytest.mark.parametrize(
    ("server_cache", "expected"),
    [
        pytest.param(
            64 * 2**30,
            "job read phase read-1073741824 counts 274877906944 bytes, but its files "
            "repeat one 67108864-byte pool, under twice the server cache of mount "
            "datasets; a server that deduplicates or caches by content can serve cold "
            "reads from far fewer bytes",
            id="pool",
        ),
        pytest.param(
            200 * 2**30,
            "job read phase read-1073741824 counts 274877906944 bytes, under twice the "
            "server cache of mount datasets; cold reads may come from server cache",
            id="count",
        ),
    ],
)
def test_dataset_read_cold_cache_warning(
    server_cache: int,
    expected: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`examples/plans/dataset-read-cold.yaml` counts 274877906944 bytes in its cold
    phase, cut from the default 64 MiB pool. A server cache of 64 GiB gives the pool
    warning alone, and one of 200 GiB the count's warning alone. tests/conftest.py
    shrinks the default pool to 1 MiB, so the test sets the shipped 64 MiB."""
    monkeypatch.setattr("prism_bench.scenarios.data.POOL_TARGET", 64 * 2**20)
    doc = yaml.safe_load((ROOT / "sites" / "local.yaml").read_text())
    site = tmp_path / "site.yaml"
    mount = {"path": str(tmp_path), "server_cache_bytes": server_cache}
    site.write_text(yaml.safe_dump({**doc, "mounts": {"datasets": mount}}))
    plan = ROOT / "examples" / "plans" / "dataset-read-cold.yaml"
    assert expand_site(tmp_path / "out", site, plan) == 0
    assert json.loads(capsys.readouterr().out)["warnings"] == [expected]


@pytest.mark.parametrize(
    ("job", "ranks", "expected"),
    [
        # 32 clones of one 8 GiB file per rank, which both sections share, at the
        # reference world of 32 nodes of 8 ranks.
        pytest.param(
            "fast",
            256,
            "lays out 2 TiB of files per node, 64 TiB in total",
            id="fast-reference",
        ),
        pytest.param(
            "fast",
            8,
            "lays out 2 TiB of files per node, 2 TiB in total",
            id="fast-one-node",
        ),
        # By default each section names its own files, so both count.
        pytest.param(
            "[global]\nsize=1G\n[r]\n[w]\nrw=write\n",
            16,
            "lays out 16 GiB of files per node, 32 GiB in total",
            id="own-files",
        ),
        # A clone splits its size over its nrfiles files, and a file a later
        # section names again counts once, at its larger size: 8 files of 256 MiB
        # and 8 more of 128 MiB per rank.
        pytest.param(
            "[global]\nsize=1G\nnrfiles=4\nnumjobs=2\nfilename_format=f.$jobnum.$filenum"
            "\n[r]\n[w]\nrw=write\nnrfiles=8\n",
            8,
            "lays out 24 GiB of files per node, 24 GiB in total",
            id="shared-nrfiles",
        ),
        # filesize sets each file, not the clone's total.
        pytest.param(
            "[r]\nsize=1G\nfilesize=3M\nnrfiles=2\n",
            8,
            "lays out 48 MiB of files per node, 48 MiB in total",
            id="filesize",
        ),
        # fio reads a count in 0x hex too: 2 files of 512 MiB per rank.
        pytest.param(
            "[r]\nsize=1G\nnrfiles=0x2\n",
            8,
            "lays out 8 GiB of files per node, 8 GiB in total",
            id="hex-nrfiles",
        ),
        pytest.param(
            "[r]\nsize=50%\n", 8, "lays out files of unknown size", id="percent"
        ),
        # fio replaces ${VAR} before it reads a value, and PRISM reads no size from
        # a value with a $.
        pytest.param(
            "[r]\nsize=${SIZE}\n", 8, "lays out files of unknown size", id="variable"
        ),
    ],
)
def test_fio_population(
    job: str,
    ranks: int,
    expected: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`plan expand --site` gives each fio job's file population per node and in
    total before launch, each file once over the sections that name it."""
    if "\n" in job:
        (tmp_path / "job.fio").write_text(job)
        job = str(tmp_path / "job.fio")
    doc = yaml.safe_load((ROOT / "sites" / "slurm.yaml").read_text())
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump({**doc, "mounts": {"scratch": str(tmp_path)}}))
    plan = cache_plan(tmp_path, "fio.job", {"job": job})
    doc = yaml.safe_load(plan.read_text())
    doc["jobs"][0]["ranks"] = ranks
    plan.write_text(yaml.safe_dump(doc))
    assert expand_site(tmp_path / "out", site, plan) == 0
    warnings = json.loads(capsys.readouterr().out)["warnings"]
    assert warnings == [f"job fio at {ranks} ranks {expected}"]


@pytest.mark.skipif(os.geteuid() == 0, reason="mode 0o500 need not stop root's mv")
@pytest.mark.parametrize("blocked", [False, True], ids=["written", "write-fails"])
def test_launch_writes_nodes_marker(blocked: bool, tmp_path: Path) -> None:
    """Under a site with `cpu_policy`, a slurm `launch.sh` writes the job's node
    list to the attempt's `nodes` marker. When that write fails, the job still
    runs to its own exit status and leaves no marker."""
    doc = yaml.safe_load((ROOT / "sites" / "slurm.yaml").read_text())
    doc["launch"]["command"] = "exit 0"
    # No lead, so the job runs at once.
    doc["cpu_policy"] = {"collector": ["/opt/read-policy", "{node}"], "lead_s": 0}
    job = JobSpec(
        job_id="abc", scenario="s", params={}, target="/t", ranks=1, repeat_index=0
    )
    launch = tmp_path / "launch.sh"
    launch.write_text(render_job(SiteProfile.model_validate(doc), job, tmp_path))
    attempt = tmp_path / "jobs" / "abc" / "attempts" / "0"
    if blocked:
        # The rename then fails: it would move the temp file into a dir that
        # this user cannot write.
        (attempt / "nodes").mkdir(parents=True)
        (attempt / "nodes").chmod(0o500)
    env = {**os.environ, "SLURM_JOB_ID": "7", "SLURM_JOB_NODELIST": "n[1-2]"}
    env.pop("PRISM_ATTEMPT", None)
    code = subprocess.run(["bash", str(launch)], env=env, check=False).returncode
    names = sorted(p.name for p in attempt.iterdir())
    if blocked:
        (attempt / "nodes").chmod(0o700)
        assert (code, names) == (0, ["exit_code", "nodes", "nodes.tmp", "started"])
        assert list((attempt / "nodes").iterdir()) == []
    else:
        assert code == 0
        assert names == ["exit_code", "nodes", "started"]
        assert (attempt / "nodes").read_text() == "n[1-2]\n"


@pytest.mark.parametrize(
    ("policy", "lead"),
    [
        (None, 0),
        ({}, 42),
        ({"fast_poll_s": 2.5, "timeout_s": 0.1}, 13),
        ({"fast_poll_s": 1.12, "timeout_s": 0.88}, 12),
        ({"lead_s": 7.2}, 8),
        ({"lead_s": 0}, 0),
    ],
    ids=["no-policy", "defaults", "rounded-up", "whole-sum", "set", "set-to-0"],
)
def test_policy_lead_s(policy: dict[str, float] | None, lead: int) -> None:
    """The lead is `fast_poll_s` until a status poll comes, 10 s for that poll to
    start the collector, and `timeout_s` for the collector run, rounded up to whole
    seconds, or `lead_s` when the site sets it. 1.12 s and 0.88 s sum to exactly
    12 s with the 10 s, though their float sum is 12.000000000000002, so the lead
    is 12. A site without `cpu_policy` takes no reading and waits no lead."""
    collector = {"collector": ["/opt/read-policy", "{node}"]}
    parsed = None if policy is None else CpuPolicy.model_validate(collector | policy)
    assert policy_lead_s(parsed) == lead


@pytest.mark.parametrize("scheduler", ["local", "slurm"])
@pytest.mark.parametrize("policy", [True, False], ids=["cpu-policy", "none"])
def test_launch_waits_the_lead_before_prism(
    scheduler: Scheduler, policy: bool, tmp_path: Path
) -> None:
    """Under a site with `cpu_policy`, `launch.sh` writes its `nodes` marker,
    sleeps the lead, 42 s with the default `fast_poll_s` and `timeout_s`, and only
    then runs the command, with the lead in ns in `PRISM_CPU_POLICY_LEAD_NS`. So
    the first reading can end before PRISM starts, and no timed span of the run
    holds the wait. Without `cpu_policy` it runs the command at once and sets no
    lead. A `sleep` on `PATH` logs the wait and returns at once."""
    doc = yaml.safe_load((ROOT / "sites" / f"{scheduler}.yaml").read_text())
    log = tmp_path / "log"
    doc["launch"]["command"] = (
        f'echo "run ${{PRISM_CPU_POLICY_LEAD_NS:-unset}}" >> {log}'
    )
    if policy:
        doc["cpu_policy"] = {"collector": ["/opt/read-policy", "{node}"]}
    shims = tmp_path / "bin"
    shims.mkdir()
    attempt = tmp_path / "jobs" / "abc" / "attempts" / "0"
    (shims / "sleep").write_text(
        f'#!/bin/sh\necho "sleep $* nodes=$(cat {attempt}/nodes)" >> {log}\n'
    )
    (shims / "sleep").chmod(0o755)
    job = JobSpec(
        job_id="abc", scenario="s", params={}, target="/t", ranks=1, repeat_index=0
    )
    launch = tmp_path / "launch.sh"
    launch.write_text(render_job(SiteProfile.model_validate(doc), job, tmp_path))
    env = {
        **os.environ,
        "PATH": f"{shims}:{os.environ['PATH']}",
        "SLURM_JOB_NODELIST": "n[1-2]",
    }
    for name in ("PRISM_ATTEMPT", "PRISM_CPU_POLICY_LEAD_NS"):
        env.pop(name, None)
    code = subprocess.run(["bash", str(launch)], env=env, check=False).returncode
    lines = log.read_text().splitlines()
    nodes = "n[1-2]" if scheduler == "slurm" else os.uname().nodename
    expected = (
        [f"sleep 42 nodes={nodes}", "run 42000000000"] if policy else ["run unset"]
    )
    assert (code, lines) == (0, expected)
