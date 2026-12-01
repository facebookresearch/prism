# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Where PRISM runs. `prism launch --ranks cpu` sizes a job from the CPUs and
quotas that an `agent.session` rank records, on cgroup v2, v1, hybrid, nested,
and namespaced layouts, in the cgroup that holds the process when the host
mounts the hierarchy more than once. `prism run`, `prism selfcheck`, and `prism
env --target` exit 3 with kind `missing_dependency` off Linux, before any rank
connects, and so does every campaign command of a site that runs its jobs on
this host, before its first step, while the commands that only read and write
files keep working. A local-scheduler step on a host without Linux, setsid, or
flock, and a probe on a host without the tools it reads facts with, exit 3 and
name what the host lacks. A probe on a Linux host without findmnt reports its
mounts as unknown. On native Windows every command exits 3 before the CLI
loads."""

import json
import os
import re
import shutil
import subprocess
import sys

# urllib.request picks its proxy reader by sys.platform when first imported, so
# it is imported here, before a test fakes macOS.
import urllib.request  # noqa: F401
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_host_allocation import (
    CPU_V1,
    HOSTS,
    NO_CGROUP,
    V1_CPU,
    V2,
    cfs,
    fake_host,
    steady_cpu,
)

from prism_bench import cli
from prism_bench.dist.launch import usable_cpus
from prism_bench.evidence import Unknown, effective_cpus
from prism_bench.hostfiles import host_value
from prism_bench.remote import campaign as campaign_module
from prism_bench.remote.campaign import (
    Campaign,
    CampaignDeploy,
    CampaignJob,
    site_access,
    write_campaign,
)
from prism_bench.scenarios import cpu
from prism_bench.sites.profile import LocalAccess, load_site
from prism_bench.storage import clientstats, posix

ROOT = Path(__file__).resolve().parents[2]


def v2(path: str, quotas: dict[str, str]) -> dict[str, Any]:
    """A cgroup v2 host whose process sits in `path`, with each `cpu.max` of
    `quotas` by cgroup directory."""
    files = {
        f"sys/fs/cgroup/{d}/cpu.max".replace("//", "/"): q + "\n"
        for d, q in quotas.items()
    }
    return {
        "files": {
            "proc/self/mountinfo": V2,
            "proc/self/cgroup": f"0::{path}\n",
            **files,
        }
    }


POD_MOUNT = "29 25 0:26 /kubepods/pod1 /run/podcg rw shared:3 - cgroup2 cgroup2 rw\n"
BIND_MOUNT = "30 25 0:26 /job/step /sys/fs/cgroup rw shared:4 - cgroup2 cgroup2 rw\n"
V1_POD_FIRST = (
    NO_CGROUP
    + "35 30 0:31 /kubepods/pod1 /run/podcg rw shared:8 - cgroup cgroup rw,cpu,cpuacct\n"
    + V1_CPU.format(root="/")
)

LAYOUTS: dict[str, tuple[dict[str, Any], int, float | None]] = {
    "v2-own-quota": (v2("/a/b", {"a/b": "200000 100000"}), 2, 2.0),
    "v2-ancestor-quota": (
        v2("/a/b", {"a": "150000 100000", "a/b": "800000 100000"}),
        1,
        1.5,
    ),
    "v2-quota-below-one-cpu": (v2("/a/b", {"a/b": "50000 100000"}), 1, 0.5),
    "v2-no-quota": (v2("/a/b", {"a": "max 100000", "a/b": "max 100000"}), 8, 8.0),
    "v2-namespace-root-quota": (
        v2("/a/b", {"": "400000 100000", "a": "max 100000", "a/b": "max 100000"}),
        4,
        4.0,
    ),
    "v2-nested-slurm-step": (
        v2(
            "/slurm/uid_1/job_9/step_0/task_0",
            {
                "slurm": "max 100000",
                "slurm/uid_1": "max 100000",
                "slurm/uid_1/job_9": "300000 100000",
                "slurm/uid_1/job_9/step_0": "max 100000",
                "slurm/uid_1/job_9/step_0/task_0": "max 100000",
            },
        ),
        3,
        3.0,
    ),
    "v2-pod-subtree-mounted-first": (
        {
            "files": {
                "proc/self/mountinfo": POD_MOUNT + V2,
                "proc/self/cgroup": "0::/kubepods/pod1/ctr\n",
                "sys/fs/cgroup/kubepods/cpu.max": "max 100000\n",
                "sys/fs/cgroup/kubepods/pod1/cpu.max": "200000 100000\n",
                "sys/fs/cgroup/kubepods/pod1/ctr/cpu.max": "max 100000\n",
                "run/podcg/cgroup.type": "domain\n",
                "run/podcg/cpu.max": "200000 100000\n",
                "run/podcg/ctr/cpu.max": "max 100000\n",
            }
        },
        2,
        2.0,
    ),
    "v2-subtree-bind-mounted": (
        {
            "files": {
                "proc/self/mountinfo": BIND_MOUNT,
                "proc/self/cgroup": "0::/job/step\n",
                "sys/fs/cgroup/cgroup.type": "domain\n",
                "sys/fs/cgroup/cpu.max": "300000 100000\n",
            }
        },
        3,
        3.0,
    ),
    "v1-pod-subtree-mounted-first": (
        {
            "files": {
                "proc/self/mountinfo": V1_POD_FIRST,
                "proc/self/cgroup": "4:cpu,cpuacct:/kubepods/pod1/ctr\n0::/\n",
                f"{CPU_V1}/release_agent": "\n",
                **{f"{CPU_V1}/kubepods/{k}": v for k, v in cfs(150000).items()},
                **{f"{CPU_V1}/kubepods/pod1/{k}": v for k, v in cfs(200000).items()},
                **{f"{CPU_V1}/kubepods/pod1/ctr/{k}": v for k, v in cfs(-1).items()},
                **{f"run/podcg/{k}": v for k, v in cfs(200000).items()},
                **{f"run/podcg/ctr/{k}": v for k, v in cfs(-1).items()},
            }
        },
        1,
        1.5,
    ),
    "v1-parent-quota": (HOSTS["v1-parent-quota"], 2, 2.0),
    "v1-container": (HOSTS["v1-container"], 4, 4.0),
    "v1-quota-unreadable": (HOSTS["v1-quota-unreadable"], 8, None),
    "hybrid-cpu-on-v1": (HOSTS["hybrid-cpu-on-v1"], 3, 3.0),
    "hybrid-cpu-on-v2": (HOSTS["hybrid-cpu-on-v2"], 1, 1.0),
    "hybrid-cpu-on-v2-in-namespace": (HOSTS["hybrid-cpu-on-v2-in-namespace"], 2, 2.0),
    "v2-root-mounted-from-outside-namespace": (
        HOSTS["v2-root-mounted-from-outside-namespace"],
        8,
        None,
    ),
    "linux-without-mountinfo": (HOSTS["linux-without-mountinfo"], 2, 2.0),
    "macos": (HOSTS["macos"], 6, 6.0),
}
"""Fake hosts by name, each with the CPUs `prism launch --ranks cpu` counts on
it and the `effective_cpus` of the `cpu` doc a rank records there, None when
the record calls it unknown. Every host allows 8 CPUs by affinity, and `macos`
has 6, `os.cpu_count()`."""


@pytest.mark.parametrize("name", list(LAYOUTS))
def test_launch_sizing_is_the_records_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Launch counts the whole CPUs, at least 1, of the allocation the record
    gives, and where the record cannot read a quota, the CPUs it allows."""
    host, launch_cpus, record_cpus = LAYOUTS[name]
    fake_host(tmp_path / "root", monkeypatch, host)
    effective = effective_cpus([steady_cpu(tmp_path)])
    recorded = None if isinstance(effective, Unknown) else effective
    assert (usable_cpus(), recorded) == (launch_cpus, record_cpus)
    assert launch_cpus == (8 if recorded is None else max(1, int(recorded)))


@pytest.mark.parametrize(
    ("name", "cgroup"),
    [
        ("v2-pod-subtree-mounted-first", "sys/fs/cgroup/kubepods/pod1/ctr"),
        ("v2-subtree-bind-mounted", "sys/fs/cgroup"),
        ("v2-nested-slurm-step", "sys/fs/cgroup/slurm/uid_1/job_9/step_0/task_0"),
        ("hybrid-cpu-on-v2", "sys/fs/cgroup/unified/x"),
        ("v2-root-mounted-from-outside-namespace", None),
        ("v1-pod-subtree-mounted-first", f"{CPU_V1}/kubepods/pod1/ctr"),
        ("v1-container", CPU_V1),
    ],
)
def test_cgroup_is_the_one_that_holds_the_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, cgroup: str | None
) -> None:
    """The record reads the cgroup mount of the cpu controller whose root holds
    the process's cgroup and shows the most ancestors, not the first one
    mountinfo lists, and none when no mount holds it."""
    fake_host(tmp_path, monkeypatch, LAYOUTS[name][0])
    found = cpu.cpu_cgroup(clientstats.cgroup_kind()).path
    assert found == (None if cgroup is None else tmp_path / cgroup)


def gate(command: str, platform: str, mountinfo: str) -> str:
    return (
        f"prism {command} needs Linux mount information from {mountinfo}, which "
        f"this {platform} host cannot read; run it on a Linux host, such as a "
        "cluster node through prism remote"
    )


@pytest.mark.parametrize(
    ("platform", "mountinfo"),
    [
        ("darwin", "/proc/self/mountinfo"),
        ("freebsd14", "/proc/self/mountinfo"),
        ("linux", "{tmp}/absent/mountinfo"),
    ],
    ids=["macos", "freebsd", "linux-without-proc"],
)
@pytest.mark.parametrize(
    ("command", "argv"),
    [
        ("run", "run selftest.sleep --set ops=2 --target {target} --out {out}"),
        ("selfcheck", "selfcheck --target {target}"),
        ("env --target", "env --target {target}"),
    ],
    ids=["run", "selfcheck", "env"],
)
def test_benchmark_commands_stop_off_linux(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    platform: str,
    mountinfo: str,
    command: str,
    argv: str,
) -> None:
    """Each exits 3 with one error that names the platform and the file it
    needs, before any rank connects, and writes no record and no file."""
    mountinfo = mountinfo.format(tmp=tmp_path)
    monkeypatch.setattr(posix, "MOUNTINFO", mountinfo)
    monkeypatch.setattr(sys, "platform", platform)
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    code = cli.main([*argv.format(target=target, out=out).split(), "--json"])
    error: dict[str, Any] = {"kind": "missing_dependency", "rank": None, "details": []}
    assert (code, json.loads(capsys.readouterr().out)) == (
        3,
        {"error": {**error, "message": gate(command, platform, mountinfo)}},
    )
    assert (out.exists(), list(target.iterdir())) == (False, [])


def test_kernel_without_mount_ids_stops_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Linux kernel whose fdinfo has no `mnt_id` line, as before 3.15, makes
    `prism env --target` exit 3 with one error that names the line, not a
    crash."""

    def no_mnt_id(path: str | os.PathLike[str]) -> str:
        if str(path).startswith("/proc/self/fdinfo/"):
            return "pos:\t0\nflags:\t012000000\n"
        return host_value(path)

    monkeypatch.setattr(posix, "host_value", no_mnt_id)
    target = tmp_path / "target"
    target.mkdir()
    code = cli.main(["env", "--target", str(target), "--json"])
    message = (
        f"finding the mount of {os.path.realpath(target)} needs the mnt_id line of "
        "/proc/self/fdinfo, which Linux 3.15 and later print; run on a newer kernel"
    )
    error = {"kind": "missing_dependency", "message": message, "rank": None}
    assert (code, json.loads(capsys.readouterr().out)) == (
        3,
        {"error": {**error, "details": []}},
    )


PLAN = str(ROOT / "examples/plans/local-smoke.yaml")
RECORD = str(ROOT / "tests/fixtures/records/rate-10gbps.json")


@pytest.mark.parametrize(
    ("argv", "keys", "want"),
    [
        (["list", "--json"], ("scenarios", 0, "name"), "agent.session"),
        (
            ["describe", "data.write", "--json"],
            ("workload", "op_unit"),
            "one whole-file write",
        ),
        (["schema", "record"], ("title",), "RunRecord"),
        (["plan", "validate", PLAN, "--json"], ("plan",), "local-smoke"),
        (
            ["report", RECORD, "--json"],
            ("records", 0, "run_id"),
            "data.write-20260928T120000Z-0000000a",
        ),
    ],
    ids=["list", "describe", "schema", "plan", "report"],
)
def test_file_commands_run_off_linux(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    keys: tuple[str | int, ...],
    want: str,
) -> None:
    """The commands that read and write files only exit 0 on macOS and print
    the JSON document they print on Linux, `want` at `keys`."""
    monkeypatch.setattr(sys, "platform", "darwin")
    code = cli.main(argv)
    doc = json.loads(capsys.readouterr().out)
    for key in keys:
        doc = doc[key]
    assert (code, doc) == (0, want)


def local_campaign(
    tmp_path: Path, scheduler: str = "local", exec_: list[str] | None = None
) -> tuple[Path, Path]:
    """Write a site of `scheduler`, with `access: {via: local}`, or `via: command`
    with `exec_` when given, and a campaign of one planned job under it, and
    return the site and the campaign dir."""
    site = yaml.safe_load((ROOT / "sites/local.yaml").read_text())
    site["access"]["workdir"] = str(tmp_path / "work")
    if exec_ is not None:
        site["access"].update(via="command", exec=exec_)
    site["scheduler"] = scheduler
    site_path = tmp_path / "site.yaml"
    site_path.write_text(yaml.safe_dump(site))
    directory = tmp_path / "camp"
    directory.mkdir()
    (directory / "site.yaml").write_text(yaml.safe_dump(site))
    (directory / "plan.yaml").write_text("")
    job = CampaignJob(job_id="475554858914", job="read", role="plan", nodes=1)
    campaign = Campaign(
        schema="prism.campaign/v1",
        name="camp",
        site=str(directory / "site.yaml"),
        plan=str(directory / "plan.yaml"),
        plan_sha256="ab" * 32,
        remote_dir=str(tmp_path / "work/campaigns/camp"),
        deploy=CampaignDeploy(version="0.1.0", digest=None),
        max_job_minutes=60,
        jobs=[job],
    )
    write_campaign(campaign, directory / "campaign.json")
    return site_path, directory


LOCAL_NEEDS = "scheduler local needs Linux, a readable /proc, and setsid and flock"


@pytest.mark.parametrize(
    ("platform", "gap", "lacks"),
    [
        ("darwin", None, "is not Linux"),
        ("linux", "path", "lacks setsid, flock"),
        ("linux", "proc", "lacks /proc"),
    ],
    ids=["macos", "linux-without-util-linux", "linux-without-proc"],
)
@pytest.mark.parametrize(
    "argv",
    [
        "submit --site {site} --plan {plan} --campaign {new} --max-node-hours 20",
        "status --campaign {camp}",
        "status --campaign {new} --site {site}",
        "follow --campaign {camp}",
        "fetch --campaign {camp}",
        "cancel --campaign {camp}",
        "campaigns --site {site}",
    ],
    ids=["submit", "status", "status-rebuild", "follow", "fetch", "cancel", "list"],
)
def test_local_campaign_stops_without_its_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    platform: str,
    gap: str | None,
    lacks: str,
    argv: str,
) -> None:
    """Each campaign command of a site with scheduler local and access via local
    exits 3 with one error that names the platform and what it lacks, before its
    first step, and leaves the campaign dirs as they were."""
    site, directory = local_campaign(tmp_path)
    before = (directory / "campaign.json").read_bytes()
    monkeypatch.setattr(sys, "platform", platform)
    if gap == "path":
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    if gap == "proc":
        monkeypatch.setattr(campaign_module, "_PROC_STAT", str(tmp_path / "stat"))
    plan = ROOT / "examples/plans/local-smoke.yaml"
    new = tmp_path / "new"
    words = argv.format(site=site, plan=plan, new=new, camp=directory).split()
    code = cli.main(["remote", *words, "--json"])
    details = [{"loc": "scheduler", "msg": LOCAL_NEEDS}]
    message = (
        f"scheduler local runs jobs on this {platform} host, which {lacks}; run the "
        "campaign on a Linux host, or use a Slurm site"
    )
    error = {"kind": "missing_dependency", "message": message, "rank": None}
    assert (code, json.loads(capsys.readouterr().out)) == (
        3,
        {"error": {**error, "details": details}},
    )
    assert (new.exists(), (directory / "campaign.json").read_bytes()) == (
        False,
        before,
    )
    assert sorted(p.name for p in directory.iterdir()) == [
        "campaign.json",
        "plan.yaml",
        "site.yaml",
    ]


@pytest.mark.parametrize(
    ("scheduler", "platform"),
    [("local", "linux"), ("slurm", "darwin")],
    ids=["local-on-linux", "slurm-from-macos"],
)
def test_campaign_access_where_the_tools_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scheduler: str, platform: str
) -> None:
    """A local site on a Linux host with /proc, setsid, and flock passes the
    check, and a Slurm site reached through this host never meets it, since its
    jobs run on the cluster."""
    site, _ = local_campaign(tmp_path, scheduler)
    monkeypatch.setattr(sys, "platform", platform)
    assert site_access(load_site(str(site))) == (
        LocalAccess(via="local", workdir=str(tmp_path / "work")),
        str(tmp_path / "work"),
    )


def host_bin(tmp_path: Path, system: str, tools: tuple[str, ...]) -> Path:
    """Return a dir for a step's PATH that holds a uname printing `system` for
    `-s` and `node1` for the host name, and a stub of each of `tools`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "uname": f"case $1 in -s) echo {system} ;; *) echo node1 ;; esac\n",
        **{tool: "exit 0\n" for tool in tools},
    }
    for name, body in stubs.items():
        (bin_dir / name).write_text(f"#!/bin/sh\n{body}")
        (bin_dir / name).chmod(0o755)
    return bin_dir


@pytest.mark.parametrize(
    ("system", "tools", "gaps"),
    [
        ("Darwin", ("setsid", "flock"), "is not Linux"),
        ("Linux", (), "lacks setsid, flock"),
        ("Linux", ("setsid",), "lacks flock"),
    ],
    ids=["macos", "linux-without-util-linux", "linux-without-flock"],
)
@pytest.mark.parametrize(
    "argv",
    [
        "submit --site {site} --plan {plan} --campaign {new} --max-node-hours 20",
        "status --campaign {camp}",
        "status --campaign {new} --site {site}",
        "cancel --campaign {camp}",
    ],
    ids=["submit", "status", "status-rebuild", "cancel"],
)
def test_local_scheduler_host_stops_each_step(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    system: str,
    tools: tuple[str, ...],
    gaps: str,
    argv: str,
) -> None:
    """A local-scheduler site reached through `via: command`, here `env PATH=<dir>`
    on a host that the dir's uname and stubs describe, exits 3 at `scheduler` from
    each step that runs the scheduler, with the host's name and what it lacks. No
    job leaves `planned`, and no attempt dir is made."""
    bin_dir = host_bin(tmp_path, system, tools)
    for tool in ("sh", "cat"):
        (bin_dir / tool).symlink_to(str(shutil.which(tool)))
    exec_ = ["env", f"PATH={bin_dir}"]
    site, directory = local_campaign(tmp_path, exec_=exec_)
    before = (directory / "campaign.json").read_bytes()
    plan = ROOT / "examples/plans/local-smoke.yaml"
    new = tmp_path / "new"
    words = argv.format(site=site, plan=plan, new=new, camp=directory).split()
    code = cli.main(["remote", *words, "--json"])
    msg = (
        "scheduler local needs Linux, a readable /proc, and setsid and flock on "
        f"PATH, and host node1 {gaps}"
    )
    error = {"kind": "missing_dependency", "message": msg, "rank": None}
    assert (code, json.loads(capsys.readouterr().out)) == (
        3,
        {"error": {**error, "details": [{"loc": "scheduler", "msg": msg}]}},
    )
    assert (directory / "campaign.json").read_bytes() == before
    if argv.startswith("submit"):
        written = Campaign.model_validate_json((new / "campaign.json").read_text())
        assert {job.state for job in written.jobs} == {"planned"}
    assert not (tmp_path / "work" / "campaigns").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="the check reads /proc")
def test_local_scheduler_host_with_its_tools(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The same site on a Linux host with /proc, setsid, and flock passes the
    check, and status reports the planned job."""
    bin_dir = host_bin(tmp_path, "Linux", ("setsid", "flock"))
    exec_ = ["env", f"PATH={bin_dir}{os.pathsep}{os.environ['PATH']}"]
    _, directory = local_campaign(tmp_path, exec_=exec_)
    (tmp_path / "work").mkdir()
    code = cli.main(["remote", "status", "--campaign", str(directory), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert (code, doc.get("error"), doc["counts"]["planned"]) == (0, None, 1)


def test_probe_stops_without_its_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`prism remote probe` and `prism site init` on a host without the tools the
    probe reads its facts with, here macOS, exit 3 at `access` and name what the
    host lacks. Neither writes a site."""
    bin_dir = host_bin(tmp_path, "Darwin", ("sha256sum",))
    (bin_dir / "sh").symlink_to(str(shutil.which("sh")))
    monkeypatch.setenv("PATH", str(bin_dir))
    msg = (
        "the probe needs timeout, getent, and sha256sum, and host node1 (Darwin) "
        "lacks timeout, getent"
    )
    code = cli.main(["remote", "probe", "--exec", "", "--json"])
    error = {"kind": "missing_dependency", "message": msg, "rank": None}
    assert (code, json.loads(capsys.readouterr().out)) == (
        3,
        {"error": {**error, "details": [{"loc": "access", "msg": msg}]}},
    )
    out = tmp_path / "site.yaml"
    code = cli.main(["site", "init", "--out", str(out), "--yes"])
    assert (code, capsys.readouterr().err, out.exists()) == (
        3,
        f"access: {msg}\nprism: error: {msg}\n",
        False,
    )


NO_FINDMNT = (
    "the login node lacks findmnt, so its mounts are unknown; check that each "
    "target and the workdir are on a shared filesystem"
)


@pytest.mark.skipif(sys.platform != "linux", reason="links this host's tools")
def test_probe_without_findmnt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A Linux login node with every tool the probe needs but findmnt, as a musl
    host without util-linux has, gets its facts with no mounts and a warning that
    they are unknown, and `prism site init` writes the site and prints that
    warning. Deploy and submit read only the libc of these facts, so they go on."""
    bin_dir = host_bin(tmp_path, "Linux", ())
    tools = ("sh", "bash", "timeout", "getent", "sha256sum", "base64", "cut")
    for tool in (*tools, "head", "tail", "awk", "sed", "sort", "ldd", "cat"):
        (bin_dir / tool).symlink_to(str(shutil.which(tool)))
    # A user with no home dir, so no conda python of this host is run.
    (bin_dir / "id").write_text("#!/bin/sh\necho nobody\n")
    (bin_dir / "id").chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    code = cli.main(["remote", "probe", "--exec", "", "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert (code, doc["os"], doc["mounts"], doc["warnings"]) == (
        0,
        "Linux",
        [],
        [NO_FINDMNT],
    )
    assert doc["libc"]["family"] in ("glibc", "musl")
    # With no home dir or mount to suggest, these questions have no default.
    answers = tmp_path / "answers.yaml"
    answers.write_text(
        f"schema: prism.answers/v1\nanswers:\n  workdir: {tmp_path}/w\n"
        f"  targets: [{tmp_path}]\n  target_names: [scratch]\n"
    )
    out = tmp_path / "site.yaml"
    code = cli.main(["site", "init", "--out", str(out), "--answers", str(answers)])
    cap = capsys.readouterr()
    warnings = [line for line in cap.out.splitlines() if line.startswith("warning:")]
    assert (code, cap.err, warnings) == (0, "", [f"warning: {NO_FINDMNT}"])
    assert load_site(out).mounts == {"scratch": str(tmp_path)}


NATIVE_WINDOWS = (
    "prism needs a POSIX system, such as Linux, macOS, or WSL2, and native Windows "
    "lacks the process groups and file locks it uses; run it from WSL2"
)
WINDOWS = (
    "import sys\n"
    "for name in ('fcntl', 'resource', 'termios', 'pwd', 'grp'):\n"
    "    sys.modules[name] = None\n"
    "sys.platform = 'win32'\n"
    "from prism_bench.__main__ import main\n"
    "sys.exit(main(sys.argv[1:]))\n"
)


@pytest.mark.parametrize(
    ("argv", "out", "err"),
    [
        (
            ["list", "--json"],
            json.dumps(
                {
                    "error": {
                        "kind": "missing_dependency",
                        "message": NATIVE_WINDOWS,
                        "rank": None,
                        "details": [],
                    }
                }
            )
            + "\n",
            "",
        ),
        (
            ["remote", "status", "--campaign", "c"],
            "",
            f"prism: error: {NATIVE_WINDOWS}\n",
        ),
        (["--version"], "", f"prism: error: {NATIVE_WINDOWS}\n"),
    ],
    ids=["json", "remote", "version"],
)
def test_native_windows_stops_before_the_cli_loads(
    argv: list[str], out: str, err: str
) -> None:
    """A Python without `resource` and `fcntl`, as on native Windows, gets exit 3
    and one error that asks for WSL2 from every command, not an import error."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, "-c", WINDOWS, *argv],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode, result.stdout, result.stderr) == (3, out, err)


def test_prism_script_is_the_gated_entry() -> None:
    """The installed `prism` script runs the same entry as `python -m
    prism_bench`, which holds the native Windows check."""
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert pyproject.count('prism = "prism_bench.__main__:main"') == 1


def test_changelog_claims_no_run_off_linux() -> None:
    """Each changelog sentence that names a system other than Linux says that the
    command exits 3 there or that the value comes from a record another tool
    writes, since `prism run` needs Linux."""
    text = (ROOT / "CHANGELOG.md").read_text()
    sentences = re.split(r"(?<=\.)\s+", text)
    other = re.compile(r"macOS|FreeBSD|Windows|off Linux|other than Linux")
    stated = re.compile(r"exits 3|another tool|other tools")
    assert [s for s in sentences if other.search(s) and not stated.search(s)] == []
