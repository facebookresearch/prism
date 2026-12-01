# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`questions` and `draft_site` on facts built in code: the open ids and their
defaults, the warnings, the drafted site, and the answers a draft rejects. Then the
`prism remote site` rounds, with the probe faked and `sbatch --test-only` run by
the fakeslurm `sbatch` on this machine."""

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import JsonValue

from prism_bench import cli
from prism_bench.errors import UsageError
from prism_bench.remote import interview
from prism_bench.remote.exec import Access
from prism_bench.remote.facts import Facts
from prism_bench.remote.interview import draft_site, questions
from prism_bench.sites.profile import load_site

ROOT = Path(__file__).resolve().parents[2]

PYTHON311 = {
    "path": "/usr/bin/python3.11",
    "version": "3.11.7",
    "tag": "cp311-x86_64-glibc",
    "torch": False,
    "source": "path",
}
CPU = {
    "name": "cpu",
    "available": True,
    "default": True,
    "time_limit_min": 1440,
    "nodes": 4,
    "gres": "",
    "arch": ["x86_64"],
}
GPU = {**CPU, "name": "gpu", "default": False, "time_limit_min": 240, "gres": "gpu:8"}
A1 = {
    "account": "a1",
    "partition": None,
    "qos": ["normal"],
    "default_qos": "normal",
    "default": True,
}
SLURM = {
    "kind": "slurm",
    "sinfo_stderr": None,
    "version": "23.02.7",
    "cluster": "fake",
    "partitions": [CPU, GPU],
    "associations": [
        {**A1, "account": "a2", "default": False},
        A1,
        {**A1, "account": "a3", "partition": "gpu", "default": False},
    ],
    "min_job_age_s": 300,
}
NO_SLURM: dict[str, Any] = {
    "kind": "none",
    "sinfo_stderr": "sh: 1: sinfo: not found",
    "version": None,
    "cluster": None,
    "partitions": [],
    "associations": [],
    "min_job_age_s": None,
}


def mount(target: str, fstype: str, size: int, shared: bool) -> dict[str, Any]:
    return {
        "target": target,
        "fstype": fstype,
        "source": "srv:/x" if shared else "/dev/sda1",
        "size_bytes": size,
        "avail_bytes": size // 2,
        "writable": size > 0,
        "shared_fs": shared,
    }


LOGIN: dict[str, Any] = {
    "schema": "prism.facts/v1",
    "access_argv": [],
    "workdir": None,
    "host": "login1",
    "user": "alice",
    "home": "/users/alice",
    "os": "Linux",
    "arch": "x86_64",
    "libc": {"family": "glibc", "version": "2.28"},
    "pythons": [PYTHON311],
    "modules": [],
    "scheduler": SLURM,
    "mounts": [
        mount("/", "xfs", 0, False),
        mount("/home", "nfs4", 2**40, True),
        mount("/lustre", "lustre", 2**50, True),
        mount("/tmp", "ext4", 2**37, False),
    ],
    "env_dirs": {"SCRATCH": "/lustre/alice"},
    "tools": {
        "base64": True,
        "tar": True,
        "fio": False,
        "git": False,
        "nvidia_smi": False,
        "qsub": False,
        "flux": False,
        "bsub": False,
    },
    "gpus": None,
    "transport": {"roundtrip_ok": True, "bytes": 65536},
    "warnings": [],
}


def login(**fields: Any) -> Facts:
    return Facts.model_validate({**LOGIN, **fields})


SSH = ["ssh_user", "ssh_port", "ssh_jump", "ssh_config"]
TAIL = ["ranks_per_node", "sbatch_extra", "targets", "platforms", "rdzv_port"]
TAIL += ["limits", "cache_drop"]
LIMITS = {"max_nodes": 4, "max_job_minutes": 60, "max_node_hours": 16}
# What the limits question says each limit does: max_job_minutes is the time
# limit, which kill_grace_s extends, and max_node_hours caps the node-hour bound.
LIMITS_WHY = (
    "plan expand refuses a job over max_nodes, max_job_minutes becomes --time, and "
    "remote submit refuses a campaign whose node-hour bound passes max_node_hours; "
    "the bound counts kill_grace_s per run, the seconds a run may go on past "
    "max_job_minutes before SIGKILL; set kill_grace_s to KillWait plus 60 times "
    "OverTimeLimit from scontrol show config on Slurm, while local fixes it at 30, "
    "the default"
)

WORKDIR = "/lustre/alice/prism"
ACCESS = {"via": "local", "setup": [], "workdir": WORKDIR, "timeout_s": 60}
LAUNCH = {
    "command": "srun --ntasks={ranks} --ntasks-per-node={ranks_per_node} {prism}",
    "ranks_per_node": 8,
    "cpus_per_rank": None,
    "sbatch": ["--exclusive", "--qos=normal"],
    "partition": "cpu",
    "account": "a1",
}
INSTALL = {"setup": [], "bin": "prism", "python": PYTHON311["path"]}
INSTALL["platforms"] = [PYTHON311["tag"]]
LOGIN_SETUP_WHY = (
    'sinfo failed on login1 with "sh: 1: sinfo: not found". Setup runs under the '
    "login node's /bin/sh, which may be dash, where bash functions such as module "
    "do not exist. If sbatch is installed, add export PATH=<dir holding "
    "sbatch>:$PATH; this host has qsub, so it may run PBS, Flux, or LSF; prism "
    "remote supports Slurm only"
)
COMPLETE: dict[str, JsonValue] = {
    "access_via": "ssh",
    "ssh_host": "login1",
    "ssh_user": None,
    "ssh_port": 2222,
    "ssh_jump": None,
    "ssh_config": None,
    "ssh_2fa": False,
    "workdir": WORKDIR,
    "partition": "gpu",
    "account": "a2",
    "ranks_per_node": 4,
    "sbatch_extra": ["--constraint=h100"],
    "targets": ["/lustre", "/home"],
    "platforms": ["cp311-x86_64-glibc"],
    "rdzv_port": 29600,
    "limits": {"max_nodes": 2, "max_job_minutes": 30, "max_node_hours": 4},
    "cache_drop": True,
}
COMPLETE_SITE = {
    "schema": "prism.site/v1",
    "name": "fake",
    "scheduler": "slurm",
    "mounts": {"scratch": "/lustre", "scratch2": "/home"},
    "launch": {
        **LAUNCH,
        "ranks_per_node": 4,
        "sbatch": ["--exclusive", "--qos=normal", "--constraint=h100"],
        "partition": "gpu",
        "account": "a2",
    },
    "env": {"PRISM_PORT": "29600"},
    "cache_drop": [
        "sh",
        "-c",
        "sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches > /dev/null",
    ],
    "install": INSTALL,
    "access": {
        "via": "ssh",
        "setup": [],
        "workdir": WORKDIR,
        "timeout_s": 60,
        "host": "login1",
        "user": None,
        "port": 2222,
        "jump": None,
        "config": None,
        "options": [],
    },
    "limits": {
        "max_nodes": 2,
        "max_job_minutes": 30,
        "max_node_hours": 4.0,
        "kill_grace_s": 30,
    },
}
CONTROL_PATH_WARNING = "ControlPath expands to 90 bytes; keep it at or below 86"
CONDA = {
    "path": "/users/alice/.conda/envs/train/bin/python",
    "version": "3.11.9",
    "tag": "cp311-x86_64-glibc",
    "torch": True,
    "source": "conda",
}
PYTHON312 = {**PYTHON311, "path": "/usr/bin/python3.12", "version": "3.12.4"}
PYTHON312["tag"] = "cp312-x86_64-glibc"


def accept_defaults(facts: Facts | None, answers: dict[str, JsonValue]) -> Any:
    """Store every open question's default, as `--set ID=` does, until none is
    open, and return the drafted site as a document."""
    answers = dict(answers)
    while open_ := questions(facts, answers):
        for question in open_:
            assert not question.required, question.id
            answers[question.id] = question.default
    draft = draft_site(facts, answers)
    assert draft.site is not None
    return draft.site.model_dump(by_alias=True)


CASES = [
    pytest.param(
        None,
        {},
        ["access_via", "ssh_host", *SSH, "ssh_2fa"],
        {
            "access_via": {"default": "ssh", "required": False},
            "ssh_host": {"default": None, "required": True},
        },
        [],
        None,
        id="empty",
    ),
    pytest.param(
        None,
        {"access_via": "ssh", "ssh_host": "login1"},
        [*SSH, "ssh_2fa"],
        {"ssh_2fa": {"default": False}},
        [],
        None,
        id="ssh-partial",
    ),
    pytest.param(
        None,
        {"access_via": "command"},
        ["access_command"],
        {"access_command": {"default": None, "required": True}},
        [],
        None,
        id="command",
    ),
    pytest.param(
        login(scheduler=NO_SLURM, tools={**LOGIN["tools"], "qsub": True}, env_dirs={}),
        {"access_via": "local"},
        ["login_setup", "workdir", *TAIL],
        {
            "login_setup": {"default": [], "why": LOGIN_SETUP_WHY},
            "workdir": {
                "default": WORKDIR,
                "why": "/lustre is the largest writable shared mount, on lustre",
            },
            "targets": {"default": ["/lustre", "/home"]},
            "ranks_per_node": {"why": "the probe found no partition"},
            "limits": {"default": LIMITS, "why": LIMITS_WHY},
        },
        [],
        None,
        id="local-no-sinfo",
    ),
    pytest.param(
        login(
            mounts=[mount("/", "xfs", 0, False), mount("/tmp", "ext4", 2**37, False)]
        ),
        {"access_via": "local"},
        ["workdir", "partition", "account", *TAIL],
        {
            "workdir": {
                "default": None,
                "required": True,
                "why": "the probe found no writable shared mount, and compute nodes "
                "must see the workdir",
            },
            "targets": {
                "default": None,
                "required": True,
                "why": "the probe found no writable shared mount",
            },
        },
        [],
        None,
        id="no-shared-mount",
    ),
    pytest.param(
        login(
            scheduler={
                **SLURM,
                "partitions": [{**CPU, "default": False, "time_limit_min": 30}],
                "associations": [A1],
            }
        ),
        {"access_via": "local"},
        ["workdir", *TAIL],
        {
            "workdir": {
                "default": WORKDIR,
                "why": "SCRATCH is /lustre/alice, on lustre",
            },
            "ranks_per_node": {"why": "partition cpu lists gres none"},
            "limits": {
                "default": {**LIMITS, "max_job_minutes": 30},
                "why": LIMITS_WHY + "; partition cpu allows 30 minutes",
            },
        },
        [],
        {"launch": LAUNCH, "cache_drop": None},
        id="one-partition",
    ),
    pytest.param(
        login(
            scheduler={
                **SLURM,
                "partitions": [GPU, CPU],
                "associations": [
                    {**A1, "qos": ["normal", "high"], "default_qos": "high"}
                ],
            }
        ),
        {"access_via": "local"},
        ["workdir", "partition", "qos", *TAIL],
        {
            "partition": {"default": "cpu"},
            "ranks_per_node": {"why": "partition cpu lists gres none"},
            "qos": {
                "default": "high",
                "choices": [
                    {"value": "normal", "label": "normal"},
                    {"value": "high", "label": "high"},
                ],
            },
        },
        [],
        {"launch": {**LAUNCH, "sbatch": ["--exclusive", "--qos=high"]}},
        id="multi-qos",
    ),
    pytest.param(
        login(
            scheduler={
                **SLURM,
                "associations": [
                    A1,
                    {
                        **A1,
                        "partition": "cpu",
                        "qos": ["low", "mid", "high"],
                        "default_qos": "mid",
                    },
                ],
            }
        ),
        {"access_via": "local"},
        ["workdir", "partition", "qos", *TAIL],
        {"qos": {"default": "mid"}},
        [],
        {"launch": {**LAUNCH, "sbatch": ["--exclusive", "--qos=mid"]}},
        id="partition-qos",
    ),
    pytest.param(
        login(pythons=[], libc={"family": "glibc", "version": "2.12"}),
        {"access_via": "local"},
        ["workdir", "partition", "account", *TAIL[:3], "python", *TAIL[3:]],
        {
            "python": {
                "default": None,
                "required": True,
                "why": "no Python 3.10 or newer on login1; glibc 2.12 is older than "
                "2.17, which prism does not support",
            },
            "platforms": {"default": None, "required": True},
        },
        [],
        None,
        id="no-python-glibc-2.12",
    ),
    pytest.param(
        login(warnings=[CONTROL_PATH_WARNING]),
        {"access_via": "local", "targets": ["/tmp"], "workdir": "/tmp/alice/prism"},
        ["partition", "account", *TAIL[:2], "target_confirm_shared", *TAIL[3:]],
        {
            "target_confirm_shared": {
                "default": None,
                "required": True,
                "why": "/tmp is on ext4, not a shared filesystem, and a multi-node "
                "job needs a target every node sees",
            }
        },
        [
            CONTROL_PATH_WARNING,
            (
                "workdir /tmp/alice/prism is on ext4, not a shared filesystem; "
                "compute nodes may not see it"
            ),
        ],
        None,
        id="non-shared-target",
    ),
    pytest.param(
        login(pythons=[PYTHON311, PYTHON312]),
        {
            "access_via": "command",
            "access_command": "kubectl exec -i -n slurm login-0 --",
            "ssh_host": "login1",
        },
        ["workdir", "partition", "account", *TAIL[:3], "python", *TAIL[3:]],
        {
            "workdir": {"default": WORKDIR},
            "platforms": {"default": ["cp312-x86_64-glibc"]},
            "account": {
                "default": "a1",
                "choices": [
                    {"value": "a2", "label": "a2"},
                    {"value": "a1", "label": "a1"},
                ],
            },
        },
        [],
        {
            "access": {
                **ACCESS,
                "via": "command",
                "exec": ["kubectl", "exec", "-i", "-n", "slurm", "login-0", "--"],
            }
        },
        id="stale-answer-ignored",
    ),
    pytest.param(
        login(),
        {
            "access_via": "ssh",
            "ssh_host": "login1",
            "ssh_2fa": True,
            "launch_command": "srun --mpi=pmix {prism}",
            "install_setup": ["module load cuda"],
            "rank_python": "/opt/py/bin/python3",
            "ssh_options": ["StrictHostKeyChecking=accept-new"],
        },
        [*SSH, "workdir", "partition", "account", *TAIL],
        {},
        [],
        {
            "launch": {**LAUNCH, "command": "srun --mpi=pmix {prism}"},
            "install": {**INSTALL, "setup": ["module load cuda"]},
            "env": {"PRISM_PORT": "29555", "PRISM_PYTHON": "/opt/py/bin/python3"},
            "access": {
                **ACCESS,
                "via": "ssh",
                "host": "login1",
                "user": None,
                "port": None,
                "jump": None,
                "config": None,
                "options": [
                    "StrictHostKeyChecking=accept-new",
                    "ControlPath=~/.ssh/cm-%C",
                ],
            },
        },
        id="set-only-applied",
    ),
    pytest.param(
        login(
            pythons=[PYTHON312, CONDA],
            scheduler={**SLURM, "partitions": [{**CPU, "arch": ["aarch64"]}, GPU]},
        ),
        {"access_via": "local"},
        ["workdir", "partition", "account", *TAIL[:3], "python", *TAIL[3:]],
        {
            "platforms": {
                "default": ["cp312-x86_64-glibc", "cp312-aarch64-glibc"],
                "why": "/usr/bin/python3.12 has tag cp312-x86_64-glibc, and partition "
                "cpu has aarch64 nodes",
            },
            "limits": {"default": LIMITS},
        },
        [
            (
                "compute nodes in cpu are aarch64 and the login node is x86_64; set "
                "rank_python to a aarch64 Python 3.12 unless install.python runs "
                "on both"
            )
        ],
        {
            "install": {
                **INSTALL,
                "python": PYTHON312["path"],
                "platforms": ["cp312-x86_64-glibc", "cp312-aarch64-glibc"],
            }
        },
        id="arch-twin",
    ),
    pytest.param(
        login(
            pythons=[PYTHON312],
            scheduler={
                **SLURM,
                "partitions": [{**CPU, "arch": ["aarch64"]}],
                "associations": [A1],
            },
        ),
        {"access_via": "local", "targets": ["/tmp"], "workdir": "/tmp/alice/prism"},
        [*TAIL[:2], "target_confirm_shared", *TAIL[3:]],
        {},
        [
            (
                "workdir /tmp/alice/prism is on ext4, not a shared filesystem; "
                "compute nodes may not see it"
            ),
            (
                "compute nodes in cpu are aarch64 and the login node is x86_64; set "
                "rank_python to a aarch64 Python 3.12 unless install.python runs "
                "on both"
            ),
        ],
        None,
        id="workdir-then-arch",
    ),
    pytest.param(login(), COMPLETE, [], {}, [], COMPLETE_SITE, id="complete"),
]


@pytest.mark.parametrize(
    ("facts", "answers", "ids", "fields", "warnings", "site"), CASES
)
def test_questions(
    facts: Facts | None,
    answers: dict[str, JsonValue],
    ids: list[str],
    fields: dict[str, dict[str, Any]],
    warnings: list[str],
    site: dict[str, Any] | None,
) -> None:
    """Each case opens exactly `ids`, with the given question fields, drafts the
    given warnings, and, after every default is accepted, drafts `site`."""
    open_ = {q.id: q.model_dump() for q in questions(facts, answers)}
    assert list(open_) == ids
    for id_, expected in fields.items():
        assert {key: open_[id_][key] for key in expected} == expected
    draft = draft_site(facts, answers)
    assert (draft.complete, draft.warnings) == (ids == [], warnings)
    if site is not None:
        doc = accept_defaults(facts, answers)
        assert {key: doc[key] for key in site} == site


CONDA312 = {**CONDA, "version": "3.12.11", "tag": "cp312-x86_64-glibc"}
TORCH311 = {**PYTHON311, "torch": True}


@pytest.mark.parametrize(
    ("pythons", "default", "labels"),
    [
        pytest.param(
            [CONDA312, PYTHON311],
            PYTHON311["path"],
            ["3.12.11, conda env, torch", "3.11.7, on PATH, no torch"],
            id="path-over-conda",
        ),
        pytest.param(
            [PYTHON312, TORCH311],
            TORCH311["path"],
            ["3.12.4, on PATH, no torch", "3.11.7, on PATH, torch"],
            id="torch-over-newer",
        ),
        pytest.param(
            [PYTHON311, PYTHON312],
            PYTHON312["path"],
            ["3.11.7, on PATH, no torch", "3.12.4, on PATH, no torch"],
            id="newest",
        ),
    ],
)
def test_python_question(
    pythons: list[dict[str, Any]], default: str, labels: list[str]
) -> None:
    """Several Pythons open `python` with one choice each and a default that
    prefers PATH over a conda env, then torch, then the newest version."""
    facts = login(pythons=pythons)
    open_ = {q.id: q for q in questions(facts, {"access_via": "local"})}
    question = open_["python"]
    assert (question.default, question.required) == (default, False)
    assert question.why == (
        "the probe found 2 Pythons 3.10 or newer on login1, and every job runs the "
        "one you pick"
    )
    choices = [(c.value, c.label) for c in question.choices]
    assert choices == [(p["path"], label) for p, label in zip(pythons, labels)]


@pytest.mark.parametrize(
    ("gres", "ranks"),
    [
        pytest.param("gpu:4", 4, id="gpu-4"),
        pytest.param("gpu:a100:4(S:0-1)", 4, id="typed-sockets"),
        pytest.param("gpu:a100:4,gpu:h100:8(S:0-1)", 8, id="disagree"),
        pytest.param("", 8, id="none"),
    ],
)
def test_ranks_per_node_from_gres(gres: str, ranks: int) -> None:
    """`ranks_per_node` defaults to the GPUs per node the chosen partition's gres
    names when its node types agree, else to 8."""
    partition = {**CPU, "gres": gres}
    facts = login(scheduler={**SLURM, "partitions": [partition], "associations": [A1]})
    open_ = {q.id: q for q in questions(facts, {"access_via": "local"})}
    assert open_["ranks_per_node"].default == ranks


def test_ranks_per_node_reads_chosen_partition() -> None:
    """The gres default comes from the partition the user picked, not the first."""
    partitions = [CPU, {**GPU, "gres": "gpu:4"}]
    facts = login(scheduler={**SLURM, "partitions": partitions, "associations": [A1]})
    answers = {"access_via": "local", "partition": "gpu"}
    open_ = {q.id: q for q in questions(facts, answers)}
    assert open_["ranks_per_node"].default == 4


def test_complete_site_loads(tmp_path: Path) -> None:
    """A complete draft keeps the shipped slurm launch command, sbatch entries,
    and drop argv, minus `--time`, loads as a site, and does not depend on the
    order answers were stored in."""
    shipped = yaml.safe_load((ROOT / "sites" / "slurm.yaml").read_text())
    texts = []
    for order in (COMPLETE, dict(reversed(COMPLETE.items()))):
        site = draft_site(login(), order).site
        assert site is not None
        texts.append(yaml.safe_dump(site.model_dump(mode="json", by_alias=True)))
    assert texts[0] == texts[1]
    path = tmp_path / "site.yaml"
    path.write_text(texts[0])
    loaded = load_site(path)
    assert loaded.scheduler == "slurm"
    assert loaded.launch.command == shipped["launch"]["command"]
    assert loaded.cache_drop == shipped["cache_drop"]
    shipped_sbatch = [e for e in shipped["launch"]["sbatch"] if e != "--time=01:00:00"]
    assert loaded.launch.sbatch[: len(shipped_sbatch)] == shipped_sbatch


@pytest.mark.parametrize(
    ("answers", "loc", "msg"),
    [
        pytest.param(
            {"sbatch_extra": ["-M", "other"]},
            "answers.sbatch_extra",
            "'-M' names another cluster; prism remote submits to the login node's own",
            id="dash-m",
        ),
        pytest.param(
            {"sbatch_extra": ["--clusters=other"]},
            "answers.sbatch_extra",
            "'--clusters=other' names another cluster; prism remote submits to the "
            "login node's own",
            id="clusters",
        ),
        pytest.param(
            {"access_via": "command", "access_command": "kubectl exec 'x"},
            "answers.access_command",
            "cannot split: No closing quotation",
            id="unsplittable",
        ),
        pytest.param(
            {"platforms": ["cp313t-x86_64-glibc"]},
            "install.platforms[0]",
            "String should match pattern '^cp3\\d{1,2}-(x86_64|aarch64)-(glibc|musl)$'",
            id="free-threaded-tag",
        ),
        pytest.param(
            {"python": "bin/python3"},
            "install.python",
            "String should match pattern '^/'",
            id="relative-python",
        ),
    ],
)
def test_draft_rejects(answers: dict[str, JsonValue], loc: str, msg: str) -> None:
    """An answer the site cannot hold is a validation error at its loc."""
    with pytest.raises(UsageError) as err:
        draft_site(login(), {**COMPLETE, **answers})
    assert err.value.details == [{"loc": loc, "msg": msg}]


FAKESLURM = ROOT / "tests" / "support" / "fakeslurm"
SETUP = f"export PATH={FAKESLURM}:$PATH"


def fake_probe(monkeypatch: pytest.MonkeyPatch) -> list[Access]:
    """Replace the probe with one that finds Slurm only when `access.setup` puts
    fakeslurm on PATH, and return the list of the access models it is called
    with."""
    calls: list[Access] = []

    def probe(access: Access, workdir: str | None) -> Facts:
        calls.append(access)
        return login() if SETUP in access.setup else login(scheduler=NO_SLURM)

    monkeypatch.setattr(interview, "probe", probe)
    return calls


def remote_site(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, Any]:
    """Run `prism remote site --json` with paths relative to the test's cwd."""
    argv = ["remote", "site", "--answers", "prism-work/answers.json", "--out"]
    code = cli.main([*argv, "c1.yaml", "--json", *args])
    return code, json.loads(capsys.readouterr().out)


def stored(tmp_path: Path) -> Any:
    return json.loads((tmp_path / "prism-work" / "answers.json").read_text())


def test_site_rounds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The interview rounds under `via: local`: access questions first, a probe
    without Slurm, a setup line that still finds none, one that finds it, every
    default stored with `ID=`, then a site written only after the fakeslurm
    `sbatch --test-only` accepts it, the same bytes on a rerun, and no probe
    once the access answers stop changing."""
    monkeypatch.chdir(tmp_path)
    calls = fake_probe(monkeypatch)
    out = tmp_path / "c1.yaml"

    code, doc = remote_site(capsys)
    assert code == 0
    assert [q["id"] for q in doc.pop("questions")] == [
        "access_via",
        "ssh_host",
        *SSH,
        "ssh_2fa",
    ]
    assert doc == {"complete": False, "site": None, "written": None, "warnings": []}
    assert not (tmp_path / "prism-work").exists()

    code, doc = remote_site(capsys, "--set", "access_via=local")
    assert [q["id"] for q in doc["questions"]] == ["login_setup", "workdir", *TAIL]
    cache = json.loads((tmp_path / "prism-work" / "facts.json").read_text())
    assert cache["access_sha256"] == (
        "a9c05e9643e78acd53ef73f836a89baf5a817097fb1bbfd373f3e60091708a04"
    )
    assert cache["scheduler"]["kind"] == "none"

    code, doc = remote_site(capsys, "--set", 'login_setup=["true"]')
    msg = "sinfo still fails after access.setup; prism remote needs Slurm"
    assert (code, doc["error"]["kind"]) == (3, "missing_dependency")
    assert doc["error"]["details"] == [{"loc": "access.setup", "msg": msg}]
    assert stored(tmp_path)["answers"] == {
        "access_via": "local",
        "login_setup": ["true"],
    }

    code, doc = remote_site(capsys, "--set", f"login_setup={json.dumps([SETUP])}")
    ids = [q["id"] for q in doc["questions"]]
    assert ids == ["workdir", "partition", "account", *TAIL]

    sets = [f"--set={id_}=" for id_ in ids] + ["--set=ssh_port=null"]
    code, doc = remote_site(capsys, *sets)
    assert (code, doc["complete"], doc["written"]) == (0, True, str(out))
    assert stored(tmp_path) == {
        "schema": "prism.answers/v1",
        "answers": {
            "access_via": "local",
            "login_setup": [SETUP],
            "workdir": WORKDIR,
            "partition": "cpu",
            "account": "a1",
            "ranks_per_node": 8,
            "sbatch_extra": [],
            "targets": ["/lustre", "/home"],
            "platforms": ["cp311-x86_64-glibc"],
            "rdzv_port": 29555,
            "limits": LIMITS,
            "cache_drop": False,
            "ssh_port": None,
        },
    }
    access = {"via": "local", "setup": [SETUP], "workdir": WORKDIR, "timeout_s": 60}
    site = load_site(out)
    assert (site.scheduler, site.access and site.access.model_dump()) == (
        "slurm",
        access,
    )
    assert (site.launch.partition, site.launch.account) == ("cpu", "a1")
    assert yaml.safe_load(out.read_text()) == doc["site"]

    written = out.read_bytes()
    code, doc = remote_site(capsys)
    assert (code, doc["written"], out.read_bytes()) == (0, str(out), written)
    assert [a.setup for a in calls] == [[], ["true"], [SETUP]]


def write_complete(tmp_path: Path) -> None:
    answers = {**COMPLETE, "access_via": "local", "login_setup": [SETUP]}
    path = tmp_path / "prism-work" / "answers.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"schema": "prism.answers/v1", "answers": answers}))


def test_site_testonly_reject(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A complete draft that `sbatch --test-only` rejects exits 2 at
    `answers.sbatch_extra` with the scheduler's error line and writes no site."""
    monkeypatch.chdir(tmp_path)
    fake_probe(monkeypatch)
    monkeypatch.setenv("PATH", f"{FAKESLURM}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_TESTONLY_ERR", "Invalid feature specification")
    write_complete(tmp_path)
    code, doc = remote_site(capsys)
    assert (code, doc["error"]["kind"]) == (2, "validation")
    assert doc["error"]["details"] == [
        {
            "loc": "answers.sbatch_extra",
            "msg": "sbatch --test-only rejected the drafted site: sbatch: error: "
            "Invalid feature specification",
        }
    ]
    assert not (tmp_path / "c1.yaml").exists()


def test_site_set_python(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With several Pythons, a stored answers file leaves only `python` open, and
    `--set python=` with the non-default one writes the site with it."""
    monkeypatch.chdir(tmp_path)
    facts = login(pythons=[PYTHON311, CONDA])
    monkeypatch.setattr(interview, "probe", lambda access, workdir: facts)
    write_complete(tmp_path)
    code, doc = remote_site(capsys)
    assert (code, [q["id"] for q in doc["questions"]]) == (0, ["python"])
    assert remote_site(capsys, "--set", f"python={CONDA['path']}")[0] == 0
    assert load_site(tmp_path / "c1.yaml").install.python == CONDA["path"]


def test_site_reprobe(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cached facts stay until the access answers change, the cache is not a
    facts document, or `--reprobe` is given. Answering `workdir` keeps them."""
    monkeypatch.chdir(tmp_path)
    calls = fake_probe(monkeypatch)
    remote_site(capsys, "--set", "access_via=ssh", "--set", "ssh_host=h")
    cache = tmp_path / "prism-work" / "facts.json"
    assert json.loads(cache.read_text())["access_sha256"] == (
        "7cb93b3779b39752d892bb801aded75f44b81c5064cc9dc642dca2e6ad7b1103"
    )
    rounds = [
        ["--set", "workdir=/lustre/x"],
        ["--set", "ssh_port=2222"],
        ["--set", 'ssh_options=["ServerAliveInterval=5"]'],
        ["--set", f"login_setup={json.dumps([SETUP])}"],
        ["--reprobe"],
        [],
    ]
    for args in rounds:
        assert remote_site(capsys, *args)[0] == 0
    digest = json.loads(cache.read_text())["access_sha256"]
    cache.write_text(json.dumps({"access_sha256": digest}))
    assert remote_site(capsys)[0] == 0
    dumps = [a.model_dump() for a in calls]
    assert [(d["port"], d["options"], d["setup"]) for d in dumps] == [
        (None, [], []),
        (2222, [], []),
        (2222, ["ServerAliveInterval=5"], []),
        (2222, ["ServerAliveInterval=5"], [SETUP]),
        (2222, ["ServerAliveInterval=5"], [SETUP]),
        (2222, ["ServerAliveInterval=5"], [SETUP]),
    ]


@pytest.mark.parametrize(
    ("fault", "probes"),
    [
        pytest.param(None, 1, id="healthy"),
        pytest.param("nested-too-deep", 2, id="nested-too-deep"),
        pytest.param("key-twice", 2, id="key-twice"),
    ],
)
def test_site_reprobes_a_cache_that_does_not_parse(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: str | None,
    probes: int,
) -> None:
    """A cached facts file nested too deep or naming a key twice is not a facts
    document, so the next round probes again and caches the facts anew, where the
    cache as written spares the probe."""
    monkeypatch.chdir(tmp_path)
    calls = fake_probe(monkeypatch)
    assert remote_site(capsys, "--set", "access_via=ssh", "--set", "ssh_host=h")[0] == 0
    cache = tmp_path / "prism-work" / "facts.json"
    good = cache.read_bytes()
    if fault == "nested-too-deep":
        cache.write_bytes(b"[" * 100_000 + b"]" * 100_000)
    elif fault == "key-twice":
        cache.write_bytes(
            good.replace(b'"access_sha256":', b'"access_sha256": "x", "access_sha256":')
        )
    assert remote_site(capsys)[0] == 0
    assert (len(calls), cache.read_bytes()) == (probes, good)


DEEP = "[" * 60_000 + "]" * 60_000
TWICE = '{"max_nodes": 1, "max_nodes": 2, "max_job_minutes": 60, "max_node_hours": 16}'


@pytest.mark.parametrize(
    ("before", "sets", "details"),
    [
        pytest.param({}, ["host=h"], [("host", "is not a question id")], id="unknown"),
        pytest.param(
            {}, ["ssh_port=22x"], [("ssh_port", "'22x' is not JSON")], id="json"
        ),
        pytest.param(
            {},
            [f"ssh_port={DEEP}"],
            [("ssh_port", f"{DEEP!r} is not JSON")],
            id="nested-too-deep",
        ),
        pytest.param(
            {},
            [f"limits={TWICE}"],
            [("limits", f"{TWICE!r} is not JSON")],
            id="key-twice",
        ),
        pytest.param(
            {},
            ["ranks_per_node=true", "rdzv_port=null"],
            [
                ("ranks_per_node", "Input should be a valid integer"),
                ("rdzv_port", "Input should be a valid integer"),
            ],
            id="int",
        ),
        pytest.param(
            {},
            ["cache_drop=1"],
            [("cache_drop", "Input should be a valid boolean")],
            id="bool",
        ),
        pytest.param(
            {},
            ['targets=["/a", 1]'],
            [("targets", "1: Input should be a valid string")],
            id="multi",
        ),
        pytest.param(
            {},
            ['targets=[1, "/a", 2]'],
            [("targets", "0: Input should be a valid string")],
            id="first-of-several",
        ),
        pytest.param(
            {},
            ['sbatch_extra=["-C\\nx"]'],
            [("sbatch_extra", "0: each entry is one line")],
            id="lines",
        ),
        pytest.param(
            {},
            ['limits={"max_nodes": 0, "max_job_minutes": 60, "max_node_hours": 16}'],
            [("limits", "max_nodes: Input should be greater than 0")],
            id="limits",
        ),
        pytest.param(
            {},
            ["access_via=telnet"],
            [("access_via", "must be one of ssh, local, command")],
            id="via",
        ),
        pytest.param(
            {},
            ["ssh_host="],
            [("ssh_host", "has no default, so it needs a value")],
            id="required",
        ),
        pytest.param(
            {},
            ["targets="],
            [("targets", "has no default until the probe, so it needs a value")],
            id="no-facts",
        ),
        pytest.param(
            {},
            ["ssh_config=/h\udcffme/c"],
            [("ssh_config", "must be UTF-8 text")],
            id="non-utf8",
        ),
        pytest.param(
            {"ssh_2fa": "yes"},
            [],
            [("ssh_2fa", "Input should be a valid boolean")],
            id="stored",
        ),
        pytest.param(
            {"access_via": []},
            [],
            [("access_via", "must be one of ssh, local, command")],
            id="stored-via-list",
        ),
        pytest.param(
            {"access_via": {}},
            [],
            [("access_via", "must be one of ssh, local, command")],
            id="stored-via-object",
        ),
    ],
)
def test_set_rejects(
    before: dict[str, JsonValue],
    sets: list[str],
    details: list[tuple[str, str]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unknown id, a value its kind rejects, or an empty value for a question
    with no default exits 2 at `answers.<id>`, after the valid answers of the same
    call are stored, with a message that counts them. A stored answer is checked the
    same way."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "prism-work" / "answers.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"answers": {"access_via": "ssh", **before}}))
    args = [arg for text in ["ssh_user=bob", *sets] for arg in ("--set", text)]
    code, doc = remote_site(capsys, *args)
    assert (code, doc["error"]["kind"]) == (2, "validation")
    expected = [{"loc": f"answers.{id_}", "msg": msg} for id_, msg in details]
    assert doc["error"]["details"] == expected
    message = {
        0: f"answer {details[0][0]} is invalid",
        1: "--set has 1 invalid answer",
        2: "--set has 2 invalid answers",
    }[len(sets)]
    assert doc["error"]["message"] == message
    ssh_user = {} if before else {"ssh_user": "bob"}
    assert json.loads(path.read_text())["answers"] == {
        "access_via": "ssh",
        **before,
        **ssh_user,
    }


def test_set_access_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An access answer the access model rejects exits 2 at `access.<field>`."""
    monkeypatch.chdir(tmp_path)
    sets = ["--set", "access_via=command", "--set", "access_command=ssh -t h"]
    code, doc = remote_site(capsys, *sets)
    assert (code, doc["error"]["kind"]) == (2, "validation")
    assert doc["error"]["details"] == [
        {"loc": "access.exec", "msg": "-t gives the remote side a tty; remove it"}
    ]


@pytest.mark.parametrize(
    ("data", "details"),
    [
        pytest.param(
            b'{"schema":"prism.answers/v2","answers":5}',
            [
                {"loc": "schema", "msg": "Input should be 'prism.answers/v1'"},
                {"loc": "answers", "msg": "Input should be an object"},
            ],
            id="wrong-fields",
        ),
        pytest.param(
            b'{"answers":{"ssh_user":"caf\xe9"}}',
            [
                {
                    "loc": "",
                    "msg": "Invalid JSON: invalid unicode code point at line 1 column 28",
                }
            ],
            id="not-utf8",
        ),
    ],
)
def test_stored_answers_not_v1(
    data: bytes,
    details: list[dict[str, str]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored answers file that is not `prism.answers/v1` exits 2 and names
    the file, with details of the invalid JSON or fields."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "prism-work" / "answers.json"
    path.parent.mkdir()
    path.write_bytes(b'{"answers":{"ssh_user":"caf\xc3\xa9"}}')
    assert remote_site(capsys, "--set", "ssh_port=22")[0] == 0
    assert stored(tmp_path)["answers"] == {"ssh_user": "café", "ssh_port": 22}
    path.write_bytes(data)
    assert remote_site(capsys) == (
        2,
        {
            "error": {
                "kind": "validation",
                "message": "prism-work/answers.json is not prism.answers/v1",
                "rank": None,
                "details": details,
            }
        },
    )


def _strict_text_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Model a text tool that refuses invalid UTF-8 outside the C locale."""
    real = shutil.which(tool)
    assert real is not None
    bin_dir = tmp_path / "strict-bin"
    bin_dir.mkdir()
    stub = bin_dir / tool
    stub.write_text(
        f"""#!{sys.executable}
import os, subprocess, sys

real = {os.path.abspath(real)!r}
argv = [real, *sys.argv[1:]]
locale = next((os.environ[k] for k in ('LC_ALL', 'LC_CTYPE', 'LANG')
               if os.environ.get(k)), 'C')
if locale in ('C', 'POSIX'):
    os.execv(real, argv)
data = sys.stdin.buffer.read()
try:
    data.decode('utf-8')
except UnicodeDecodeError as exc:
    subprocess.run(argv, input=data[:exc.start], check=False)
    sys.exit('{tool}: Illegal byte sequence')
sys.exit(subprocess.run(argv, input=data, check=False).returncode)
"""
    )
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")


@pytest.mark.parametrize("octal", [r"\145", r"\351"], ids=["ascii", "non-utf8"])
def test_site_testonly_finds_error_after_scheduler_warning(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    octal: str,
) -> None:
    """The interview reports the scheduler error after a warning and writes no site."""
    monkeypatch.chdir(tmp_path)
    fake_probe(monkeypatch)
    write_complete(tmp_path)
    stub = tmp_path / "bin" / "sbatch"
    stub.parent.mkdir()
    stub.write_text(
        f"#!/bin/sh\nprintf 'sbatch: warning: caf{octal}\\nsbatch: error: Invalid account\\n' >&2\nexit 1\n"
    )
    stub.chmod(0o755)
    _strict_text_tool(tmp_path, monkeypatch, "awk")

    setup = json.dumps([SETUP, f"export PATH={stub.parent}:$PATH"])
    code, doc = remote_site(capsys, "--set", f"login_setup={setup}")
    assert (code, doc.get("error", {}).get("kind")) == (2, "validation")
    assert doc["error"]["details"] == [
        {
            "loc": "answers.sbatch_extra",
            "msg": "sbatch --test-only rejected the drafted site: sbatch: error: Invalid account",
        }
    ]
    assert not (tmp_path / "c1.yaml").exists()


@pytest.mark.parametrize(
    ("stderr", "line"),
    [
        pytest.param(
            'echo "sbatch: error: $*"',
            "sbatch: error: --test-only --nodes=1 --ntasks-per-node=4 --time=30 "
            "--partition=gpu --account=a2 --exclusive --qos=normal "
            "--constraint=h100 --wrap=true",
            id="argv",
        ),
        pytest.param(
            "printf 'sbatch: warning: w\\nsbatch: error: e1\\nsbatch: error: e2\\n'",
            "sbatch: error: e1",
            id="first-error",
        ),
        pytest.param("printf 'denied\\nagain\\n'", "denied", id="first-line"),
    ],
)
def test_testonly_line(
    stderr: str,
    line: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`sbatch --test-only` gets the `#SBATCH` options of a 1-node job on the
    drafted site, and a rejection quotes its first stderr line holding `error`,
    else its first line."""
    monkeypatch.chdir(tmp_path)
    fake_probe(monkeypatch)
    write_complete(tmp_path)
    stub = tmp_path / "bin" / "sbatch"
    stub.parent.mkdir()
    stub.write_text(f"#!/bin/sh\n{stderr} >&2\nexit 1\n")
    stub.chmod(0o755)
    setup = json.dumps([SETUP, f"export PATH={stub.parent}:$PATH"])
    code, doc = remote_site(capsys, "--set", f"login_setup={setup}")
    msg = f"sbatch --test-only rejected the drafted site: {line}"
    assert (code, doc["error"]["details"]) == (
        2,
        [{"loc": "answers.sbatch_extra", "msg": msg}],
    )


def test_testonly_reads_each_directive_as_sbatch_does(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`sbatch --test-only` gets each `#SBATCH` line of the drafted job split into
    the words sbatch reads from it, so an `sbatch_extra` entry with two options
    reaches it as two words, with its quotes dropped."""
    monkeypatch.chdir(tmp_path)
    fake_probe(monkeypatch)
    write_complete(tmp_path)
    stub = tmp_path / "bin" / "sbatch"
    stub.parent.mkdir()
    stub.write_text(
        "#!/bin/sh\n"
        "{ printf 'sbatch: error:'; for w; do printf ' [%s]' \"$w\"; done; echo; } >&2\n"
        "exit 1\n"
    )
    stub.chmod(0o755)
    setup = json.dumps([SETUP, f"export PATH={stub.parent}:$PATH"])
    extra = json.dumps(['--comment="a b" --hint=nomultithread'])
    code, doc = remote_site(
        capsys, "--set", f"login_setup={setup}", "--set", f"sbatch_extra={extra}"
    )
    msg = (
        "sbatch --test-only rejected the drafted site: sbatch: error: [--test-only] "
        "[--nodes=1] [--ntasks-per-node=4] [--time=30] [--partition=gpu] "
        "[--account=a2] [--exclusive] [--qos=normal] [--comment=a b] "
        "[--hint=nomultithread] [--wrap=true]"
    )
    assert (code, doc["error"]["details"]) == (
        2,
        [{"loc": "answers.sbatch_extra", "msg": msg}],
    )
