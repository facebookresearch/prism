# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`load_site`: the errors an invalid profile reports, through `plan expand --site`
and directly, the template keys, mount forms, and access blocks a valid one
accepts, and the exact argv each access model gives a remote step."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from prism_bench.cli import main
from prism_bench.errors import ErrorKind, UsageError
from prism_bench.sites.profile import MountSpec, SiteProfile, load_site, parse_site

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "tests" / "fixtures" / "plans" / "render.yaml"


def write_site(tmp_path: Path, name: str, **launch: Any) -> Path:
    """Write the shipped `sites/<name>.yaml` with `launch` keys replaced."""
    doc = yaml.safe_load((ROOT / "sites" / f"{name}.yaml").read_text())
    doc["launch"].update(launch)
    path = tmp_path / "site.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


@pytest.mark.parametrize(
    ("fixture", "details"),
    [
        pytest.param(
            "unknown-key",
            [{"loc": "launch.command", "msg": "unknown template key 'rank'"}],
            id="unknown-key",
        ),
        pytest.param(
            "unknown-key-sbatch",
            [{"loc": "launch.sbatch[1]", "msg": "unknown template key 'qos'"}],
            id="unknown-key-sbatch",
        ),
        pytest.param(
            "sbatch-on-local",
            [
                {
                    "loc": "launch.sbatch",
                    "msg": "sbatch is only valid for scheduler slurm",
                }
            ],
            id="sbatch-on-local",
        ),
        pytest.param(
            "partition-account-on-local",
            [
                {
                    "loc": "launch.partition",
                    "msg": "partition is only valid for scheduler slurm",
                },
                {
                    "loc": "launch.account",
                    "msg": "account is only valid for scheduler slurm",
                },
            ],
            id="partition-account-on-local",
        ),
        pytest.param(
            "schema",
            [
                {
                    "loc": "launch.ranks_per_node",
                    "msg": "Input should be greater than 0",
                },
                {
                    "loc": "launch.cpus_per_rank",
                    "msg": "Input should be greater than 0",
                },
                {"loc": "launch.sbatch[0]", "msg": "Input should be a valid string"},
                {"loc": "launch.bogus", "msg": "Extra inputs are not permitted"},
            ],
            id="schema",
        ),
        pytest.param(
            "workdir-relative",
            [{"loc": "access.local.workdir", "msg": "must be an absolute path"}],
            id="workdir-relative",
        ),
        pytest.param(
            "command-sshpass",
            [
                {
                    "loc": "access.command.exec",
                    "msg": "credentials do not belong in the access block",
                }
            ],
            id="command-sshpass",
        ),
        pytest.param(
            "command-tty",
            [
                {
                    "loc": "access.command.exec",
                    "msg": "-t gives the remote side a tty; remove it",
                }
            ],
            id="command-tty",
        ),
        pytest.param(
            "ssh-batchmode-option",
            [
                {
                    "loc": "access.ssh.options",
                    "msg": "prism sets BatchMode and never requests a tty",
                }
            ],
            id="ssh-batchmode-option",
        ),
        pytest.param(
            "limits-time-conflict",
            [
                {
                    "loc": "launch.sbatch[0]",
                    "msg": "--time would change the runs PRISM counts for each job",
                }
            ],
            id="limits-time-conflict",
        ),
        pytest.param(
            "numbers",
            [
                {"loc": "mounts.scratch.str", "msg": "Input should be a valid string"},
                {
                    "loc": "mounts.scratch.MountSpec.server_cache_bytes",
                    "msg": "Input should be greater than or equal to 0",
                },
                {
                    "loc": "limits.max_node_hours",
                    "msg": "Input should be a finite number",
                },
            ],
            id="numbers",
        ),
    ],
)
def test_invalid_profile(
    tmp_path: Path,
    fixture: str,
    details: list[dict[str, str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`plan expand --site` with an invalid profile prints the validation error,
    exits 2, and writes nothing."""
    site = ROOT / "tests" / "fixtures" / "sites" / f"{fixture}.yaml"
    out = tmp_path / "out"
    argv = ["plan", "expand", str(PLAN), "--site", str(site), "--out", str(out)]
    assert main([*argv, "--json"]) == 2
    n = len(details)
    message = f"site profile has {n} error{'s' if n > 1 else ''}"
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "validation",
            "message": message,
            "rank": None,
            "details": details,
        }
    }
    assert not out.exists()


LIMITS = {"max_nodes": 1, "max_job_minutes": 1, "max_node_hours": 1}


@pytest.mark.parametrize(
    ("entry", "limits", "options"),
    [
        ("--nodes=8", None, ["--nodes"]),
        ("--nodes 8", None, ["--nodes"]),
        ("-N 8", None, ["--nodes"]),
        ("-N8", None, ["--nodes"]),
        ("--node=8", None, ["--nodes"]),
        ("--ntasks=64", None, ["--ntasks"]),
        ("-n 64", None, ["--ntasks"]),
        ("--ntasks-per-node=16", None, ["--ntasks-per-node"]),
        ("--array=0-99", None, ["--array"]),
        ("-a 0-99", None, ["--array"]),
        ("--comment={bin} -a 0-99", None, ["--array"]),
        ("--arr=0-99", None, ["--array"]),
        ("hetjob", None, ["hetjob"]),
        ("packjob", None, ["packjob"]),
        ("HETJOB", None, ["HETJOB"]),
        ("PackJob --exclusive", None, ["PackJob"]),
        ("--het-group=1", None, ["--het-group"]),
        # sbatch drops quotes and backslashes before getopt_long(3) reads a word
        # (get_argument in src/sbatch/opt.c), and Slurm 20.11 splits a job at
        # `hetjob` anywhere in the line.
        ('"--array=0-99"', None, ["--array"]),
        ("'--array=0-99'", None, ["--array"]),
        (r"--ar\ray=0-99", None, ["--array"]),
        ('--a"rr"ay=0-99', None, ["--array"]),
        ('"-a" 0-99', None, ["--array"]),
        ('"--nodes=4"', None, ["--nodes"]),
        ('"-N" 4', None, ["--nodes"]),
        ("--comment='a #' -N 4", None, ["--nodes"]),
        (r"--comment=a\ -N4", None, ["--nodes"]),
        (r'--a"r\ray"=0-99', None, ["--array"]),
        (r"--comment=a\# -N 4", None, ["--nodes"]),
        ('--comment="\'" --array=0-9 "\'"', None, ["--array"]),
        ('--part=x "hetjob"', None, ["hetjob"]),
        (r"het\job", None, ["hetjob"]),
        ("--job-name=myhetjobs", None, ["hetjob"]),
        ("--qos=q # PACKJOB", None, ["PACKJOB"]),
        ('--comment="a -N 4"', None, []),
        ("--comment=a # -N 4", None, []),
        ("-t 0", LIMITS, ["--time"]),
        ("--time-min=5", LIMITS, ["--time-min"]),
        ("--exclusive --nodes=8 -t 0", LIMITS, ["--nodes", "--time"]),
        # getopt(3) reads a short cluster up to its first option that takes an
        # argument: -v, -H, -Q, -s, and -W take none, -J and -x take the rest.
        ("-va 0-99", None, ["--array"]),
        ("-HN2", None, ["--nodes"]),
        ("-vQn 4", None, ["--ntasks"]),
        ("-sWt0", LIMITS, ["--time"]),
        ("-Ja", None, []),
        ("-xa 1", None, []),
        ("-t 0", None, []),
        ("--nodelist=c1", LIMITS, []),
        ("--ntasks-per-core=1", LIMITS, []),
        ("--account=a1", LIMITS, []),
        ("--exclusive", LIMITS, []),
    ],
)
def test_sbatch_overrides(
    entry: str, limits: dict[str, int] | None, options: list[str]
) -> None:
    """A `launch.sbatch` entry that would change the nodes, tasks, or number of
    runs of a job, or start a heterogeneous job, or beside `limits` its time
    limit, is refused in every form sbatch's getopt_long(3) parses, and other
    options, like `-t` without `limits`, pass."""
    doc = yaml.safe_load((ROOT / "sites" / "slurm.yaml").read_text())
    doc["launch"]["sbatch"] = [entry]
    doc["limits"] = limits
    msg = "would change the runs PRISM counts for each job"
    want = [{"loc": "launch.sbatch[0]", "msg": f"{o} {msg}"} for o in options]
    if not want:
        assert parse_site(doc).launch.sbatch == [entry]
        return
    with pytest.raises(UsageError) as err:
        parse_site(doc)
    assert err.value.details == want


COUNTS = "would change the runs PRISM counts for each job"
ENV_MSG = "must match ^[A-Za-z_][A-Za-z0-9_]*$, a shell variable name"


@pytest.mark.parametrize(
    ("launch", "env", "details"),
    [
        pytest.param(
            {"partition": "p\n#SBATCH --array=0-3"},
            {},
            [{"loc": "launch.partition", "msg": "must be one line"}],
            id="partition-newline",
        ),
        pytest.param(
            {"account": "a\r"},
            {},
            [{"loc": "launch.account", "msg": "must be one line"}],
            id="account-cr",
        ),
        pytest.param(
            {"sbatch": ["--exclusive", "--qos=q\n#SBATCH -N 9"]},
            {},
            [{"loc": "launch.sbatch[1]", "msg": "must be one line"}],
            id="sbatch-newline",
        ),
        pytest.param(
            {"partition": "p --array=0-3", "account": "a hetjob"},
            {},
            [
                {"loc": "launch.partition", "msg": f"--array {COUNTS}"},
                {"loc": "launch.account", "msg": f"hetjob {COUNTS}"},
            ],
            id="directive-words",
        ),
        pytest.param(
            {"sbatch": ['--comment="a -N 4']},
            {},
            [{"loc": "launch.sbatch[0]", "msg": "has an unmatched quote"}],
            id="sbatch-open-quote",
        ),
        pytest.param(
            {},
            {"X; echo INJECTED #": "v", "1X": "v", "_OK1": "v"},
            [
                {"loc": f"env.{key}", "msg": ENV_MSG}
                for key in ("X; echo INJECTED #", "1X")
            ],
            id="env-names",
        ),
    ],
)
def test_launch_script_lines(
    launch: dict[str, Any], env: dict[str, str], details: list[dict[str, str]]
) -> None:
    """A partition, account, or sbatch entry with a line break, which would put
    an unchecked `#SBATCH` line into `launch.sh`, an allocation option or a
    `hetjob` word in the partition or account, and an `env` key that `export`
    would run as a command, each fail at their loc."""
    doc = yaml.safe_load((ROOT / "sites" / "slurm.yaml").read_text())
    doc["launch"].update(launch)
    doc["env"] = env
    with pytest.raises(UsageError) as err:
        parse_site(doc)
    assert err.value.details == details


def test_local_kill_grace() -> None:
    """The local watchdog's kill grace is fixed, so a local site that claims
    another one is refused, as the node-hour bound counts it."""
    doc = yaml.safe_load((ROOT / "sites" / "local.yaml").read_text())
    doc["limits"]["kill_grace_s"] = 0
    with pytest.raises(UsageError) as err:
        parse_site(doc)
    msg = "the local watchdog sends SIGKILL 30 s after SIGTERM"
    assert err.value.details == [{"loc": "limits.kill_grace_s", "msg": msg}]


def test_invalid_profile_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without `--json`, each error prints as `<loc>: <msg>` before the count."""
    site = ROOT / "tests" / "fixtures" / "sites" / "unknown-key.yaml"
    argv = ["plan", "expand", str(PLAN), "--site", str(site), "--out", str(tmp_path)]
    assert main(argv) == 2
    assert capsys.readouterr().err == (
        "launch.command: unknown template key 'rank'\n"
        "prism: error: site profile has 1 error\n"
    )


def test_invalid_document(tmp_path: Path) -> None:
    """The schema id is pinned, the profile, a mount object, and `install`
    reject unknown fields, and a `cache_drop` argv names a program."""
    doc = yaml.safe_load((ROOT / "sites" / "local.yaml").read_text())
    doc["schema"] = "prism.site/v2"
    doc["mounts"]["scratch"] = {"path": "/m", "cache": 1}
    doc["cache_drop"] = []
    doc["install"] = {"bogus": 1}
    doc["bogus"] = 1
    path = tmp_path / "site.yaml"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(UsageError) as info:
        load_site(path)
    assert info.value.kind is ErrorKind.VALIDATION
    assert list(info.value.details) == [
        {"loc": "schema", "msg": "Input should be 'prism.site/v1'"},
        {"loc": "mounts.scratch.str", "msg": "Input should be a valid string"},
        {
            "loc": "mounts.scratch.MountSpec.cache",
            "msg": "Extra inputs are not permitted",
        },
        {
            "loc": "cache_drop",
            "msg": "List should have at least 1 item after validation, not 0",
        },
        {"loc": "install.bogus", "msg": "Extra inputs are not permitted"},
        {"loc": "bogus", "msg": "Extra inputs are not permitted"},
    ]


@pytest.mark.parametrize(
    ("text", "kind", "message"),
    [
        pytest.param(
            None,
            ErrorKind.USAGE,
            "cannot read {path}: No such file or directory",
            id="missing",
        ),
        pytest.param(
            b"a: [",
            ErrorKind.VALIDATION,
            "{path} is not YAML: while parsing",
            id="not-yaml",
        ),
        pytest.param(
            b"a: h\xff",
            ErrorKind.VALIDATION,
            "{path} is not YAML: unacceptable character #x00ff: invalid start byte",
            id="not-utf8",
        ),
        pytest.param(
            b"scheduler: local\nscheduler: slurm\n",
            ErrorKind.VALIDATION,
            "{path} is not YAML: found key 'scheduler' twice\n"
            '  in "<byte string>", line 2, column 1:\n'
            "    scheduler: slurm\n"
            "    ^",
            id="key-twice",
        ),
    ],
)
def test_unloadable_file(
    tmp_path: Path, text: bytes | None, kind: ErrorKind, message: str
) -> None:
    """A missing file is a usage error, and a file that is not YAML, not UTF-8, or
    that names one key of a mapping twice, a validation error, both exit 2."""
    path = tmp_path / "site.yaml"
    if text is not None:
        path.write_bytes(text)
    with pytest.raises(UsageError) as info:
        load_site(path)
    assert info.value.kind is kind
    assert info.value.message.startswith(message.format(path=path))


def test_valid_profile(tmp_path: Path) -> None:
    """Shell `${VAR}` is not a template key, a mount may carry its facts, a host
    may contain `sshpass` inside a longer word, and a setup line may end in a
    comment with an unbalanced quote."""
    path = write_site(tmp_path, "slurm", sbatch=["--comment=${user}", "--qos={nodes}x"])
    doc = yaml.safe_load(path.read_text())
    doc["mounts"]["scratch"] = {
        "path": "/mnt/s",
        "server_cache_bytes": 2**40,
        "qos_cap_bps": 1.5e9,
    }
    doc["access"] = {
        "via": "ssh",
        "host": "sshpassive",
        "setup": ["export PATH=/opt/slurm/bin:$PATH  # don't quote"],
    }
    path.write_text(yaml.safe_dump(doc))
    profile = load_site(path)
    assert profile.launch.sbatch == ["--comment=${user}", "--qos={nodes}x"]
    assert profile.access is not None
    assert profile.access.argv()[-1] == "sshpassive"
    assert profile.mounts == {
        "scratch": MountSpec(path="/mnt/s", server_cache_bytes=2**40, qos_cap_bps=1.5e9)
    }


CREDENTIALS = "credentials do not belong in the access block"
RESERVED = "prism sets BatchMode and never requests a tty"
HOME_ELSEWHERE = (
    "must be an absolute path; ~/ expands only under via: local, where it names "
    "your home on this host"
)


@pytest.mark.parametrize(
    ("access", "loc", "msg"),
    [
        pytest.param(
            {"via": "local", "workdir": "/a b"},
            "access.local.workdir",
            "must match ^/[A-Za-z0-9._/+-]{1,200}$",
            id="workdir-pattern",
        ),
        pytest.param(
            {"via": "ssh", "host": "h", "setup": ["export PassWord=x"]},
            "access.ssh.setup",
            CREDENTIALS,
            id="password-any-case",
        ),
        pytest.param(
            {"via": "ssh", "host": "h", "options": ["ProxyCommand=/bin/sshpass"]},
            "access.ssh.options",
            CREDENTIALS,
            id="sshpass-in-string",
        ),
        pytest.param(
            {"via": "ssh", "host": "h", "options": ["requesttty=yes"]},
            "access.ssh.options",
            RESERVED,
            id="requesttty-lowercase",
        ),
        pytest.param(
            {"via": "ssh", "host": "h", "options": ["ControlMaster=auto"]},
            "access.ssh.options",
            RESERVED,
            id="controlmaster",
        ),
        pytest.param(
            {"via": "ssh", "host": "h", "options": ["IdentityFile ~/.ssh/id"]},
            "access.ssh.options",
            "'IdentityFile ~/.ssh/id' is not Key=Value",
            id="option-not-key-value",
        ),
        pytest.param(
            {"via": "ssh", "host": "h", "setup": ["true\nfalse"]},
            "access.ssh.setup",
            "each setup entry is one line",
            id="setup-two-lines",
        ),
        pytest.param(
            {"via": "ssh", "host": "h", "setup": ["echo 'x"]},
            "access.ssh.setup",
            'cannot split "echo \'x": No closing quotation',
            id="setup-unbalanced-quote",
        ),
        pytest.param(
            {"via": "command", "exec": ["tsh", "ssh", "-t", "h"]},
            "access.command.exec",
            "-t gives the remote side a tty; remove it",
            id="exec-t",
        ),
        pytest.param(
            {"via": "command", "exec": []},
            "access.command.exec",
            "List should have at least 1 item after validation, not 0",
            id="exec-empty",
        ),
        pytest.param(
            {"via": "ssh", "host": "h", "workdir": "~/prism-work"},
            "access.ssh.workdir",
            HOME_ELSEWHERE,
            id="ssh-workdir-home",
        ),
        pytest.param(
            {"via": "command", "exec": ["tsh", "ssh", "h"], "workdir": "~/w"},
            "access.command.workdir",
            HOME_ELSEWHERE,
            id="command-workdir-home",
        ),
    ],
)
def test_invalid_access(
    tmp_path: Path, access: dict[str, Any], loc: str, msg: str
) -> None:
    """Each access rule reports one error at the field, under the `via` tag."""
    doc = yaml.safe_load((ROOT / "sites" / "local.yaml").read_text())
    path = tmp_path / "site.yaml"
    path.write_text(yaml.safe_dump({**doc, "access": access}))
    with pytest.raises(UsageError) as info:
        load_site(path)
    assert info.value.kind is ErrorKind.VALIDATION
    assert list(info.value.details) == [{"loc": loc, "msg": msg}]


WORKDIR_PATTERN = "^/[A-Za-z0-9._/+-]{1,200}$"


def test_local_workdir_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under via: local, a workdir that starts with `~/`, as in the shipped
    `sites/local.yaml`, loads as written, and `workdir_path` expands it to this
    user's home, where a `prism remote` command uses it. A home that the workdir
    pattern refuses fails only there, so `plan validate --site` works under any
    home, and the part after `~` must match the pattern when the site loads."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    access = load_site(ROOT / "sites" / "local.yaml").access
    assert access is not None
    assert (access.workdir, access.workdir_path()) == (
        "~/prism-work",
        f"{tmp_path}/home/prism-work",
    )
    monkeypatch.setenv("HOME", "/home/jdoe@corp.example")
    access = load_site(ROOT / "sites" / "local.yaml").access
    assert access is not None
    with pytest.raises(UsageError) as info:
        access.workdir_path()
    msg = "~/prism-work expands to /home/jdoe@corp.example/prism-work, which must"
    assert list(info.value.details) == [
        {"loc": "access.workdir", "msg": f"{msg} match {WORKDIR_PATTERN}"}
    ]
    plan = str(ROOT / "examples" / "plans" / "local-smoke.yaml")
    site = str(ROOT / "sites" / "local.yaml")
    assert main(["plan", "validate", plan, "--site", site, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True
    doc = yaml.safe_load((ROOT / "sites" / "local.yaml").read_text())
    path = tmp_path / "site.yaml"
    path.write_text(
        yaml.safe_dump({**doc, "access": {"via": "local", "workdir": "~/a b"}})
    )
    with pytest.raises(UsageError) as info:
        load_site(path)
    assert list(info.value.details) == [
        {
            "loc": "access.local.workdir",
            "msg": f"the part after ~ must match {WORKDIR_PATTERN}",
        }
    ]


SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]


@pytest.mark.parametrize(
    ("access", "method", "expected"),
    [
        pytest.param(
            {"via": "ssh", "host": "login1"}, "argv", [*SSH, "login1"], id="ssh-min"
        ),
        pytest.param(
            {
                "via": "ssh",
                "host": "login1",
                "user": "alice",
                "port": 2222,
                "jump": "bastion",
                "config": "~/.ssh/config-c1",
                "options": ["IdentityFile=~/.ssh/id_c1"],
            },
            "argv",
            [
                *SSH,
                *["-F", "{home}/.ssh/config-c1", "-p", "2222", "-l", "alice"],
                *["-J", "bastion", "-o", "IdentityFile=~/.ssh/id_c1", "login1"],
            ],
            id="ssh-full",
        ),
        pytest.param({"via": "local", "workdir": "/w"}, "argv", [], id="local"),
        pytest.param(
            {"via": "command", "exec": ["kubectl", "exec", "-i", "-n", "s", "p", "--"]},
            "argv",
            ["kubectl", "exec", "-i", "-n", "s", "p", "--"],
            id="command",
        ),
        pytest.param(
            {"via": "ssh", "host": "login1", "options": ["ControlPath=~/.ssh/cm-%C"]},
            "master_command",
            "ssh -o 'ControlPath=~/.ssh/cm-%C' -o ControlMaster=auto "
            "-o ControlPersist=8h -fN login1",
            id="master",
        ),
    ],
)
def test_access_argv(
    access: dict[str, Any],
    method: str,
    expected: list[str] | str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prefix a remote step runs `sh -s` under, with `~` expanded in `-F` only
    and no flag for an unset field, and the ControlMaster command the user runs for
    2FA, which keeps the options, quoted, and drops `BatchMode`."""
    monkeypatch.setenv("HOME", str(tmp_path))
    doc = yaml.safe_load((ROOT / "sites" / "local.yaml").read_text())
    profile = SiteProfile.model_validate({**doc, "access": access})
    if isinstance(expected, list):
        expected = [arg.format(home=tmp_path) for arg in expected]
    assert getattr(profile.access, method)() == expected


@pytest.mark.parametrize(
    ("collector", "details"),
    [
        pytest.param(
            ["/opt/read-policy", "--host"],
            [{"loc": "cpu_policy.collector", "msg": "no entry names {node}"}],
            id="no-node",
        ),
        pytest.param(
            ["/opt/read-policy", "{node}", "{handle}"],
            [{"loc": "cpu_policy.collector", "msg": "unknown template key 'handle'"}],
            id="unknown-key",
        ),
        pytest.param(
            ["sshpass", "-p", "x", "/opt/read-policy", "{node}"],
            [
                {
                    "loc": "cpu_policy.collector",
                    "msg": "credentials do not belong in the collector argv",
                }
            ],
            id="credentials",
        ),
        pytest.param(
            [],
            [
                {
                    "loc": "cpu_policy.collector",
                    "msg": "List should have at least 1 item after validation, not 0",
                }
            ],
            id="empty",
        ),
    ],
)
def test_invalid_cpu_policy(
    collector: list[str], details: list[dict[str, str]]
) -> None:
    """A `cpu_policy.collector` must name `{node}`, no other template key, and no
    credential, so PRISM can fill it for each node and never handles a
    password."""
    doc = yaml.safe_load((ROOT / "sites" / "slurm.yaml").read_text())
    doc["cpu_policy"] = {"collector": collector}
    with pytest.raises(UsageError) as caught:
        parse_site(doc)
    assert caught.value.details == details


def test_cpu_policy_timeout_is_at_most_60_s() -> None:
    """A `cpu_policy.timeout_s` above 60 fails, since a status poll waits for each
    collector run it started."""
    doc = yaml.safe_load((ROOT / "sites" / "slurm.yaml").read_text())
    doc["cpu_policy"] = {"collector": ["/opt/read-policy", "{node}"], "timeout_s": 61}
    with pytest.raises(UsageError) as caught:
        parse_site(doc)
    assert caught.value.details == [
        {
            "loc": "cpu_policy.timeout_s",
            "msg": "Input should be less than or equal to 60",
        }
    ]


@pytest.mark.parametrize(
    ("fast_poll_s", "msg"),
    [
        (0.5, "Input should be greater than or equal to 1"),
        (31, "Input should be less than or equal to 30"),
    ],
)
def test_cpu_policy_fast_poll_is_1_to_30_s(fast_poll_s: float, msg: str) -> None:
    """A `cpu_policy.fast_poll_s` under 1 s fails, since each poll is one status
    step on the login node, and so does one above the 30 s of the slow
    schedule."""
    doc = yaml.safe_load((ROOT / "sites" / "slurm.yaml").read_text())
    policy = {"collector": ["/opt/read-policy", "{node}"], "fast_poll_s": fast_poll_s}
    doc["cpu_policy"] = policy
    with pytest.raises(UsageError) as caught:
        parse_site(doc)
    assert caught.value.details == [{"loc": "cpu_policy.fast_poll_s", "msg": msg}]


@pytest.mark.parametrize(
    ("lead_s", "msg"),
    [
        (-1, "Input should be greater than or equal to 0"),
        (601, "Input should be less than or equal to 600"),
    ],
)
def test_cpu_policy_lead_is_0_to_600_s(lead_s: float, msg: str) -> None:
    """A `cpu_policy.lead_s` below 0 fails, and so does one above 600 s, which
    would hold each job for more than ten minutes before PRISM starts."""
    doc = yaml.safe_load((ROOT / "sites" / "slurm.yaml").read_text())
    doc["cpu_policy"] = {"collector": ["/opt/read-policy", "{node}"], "lead_s": lead_s}
    with pytest.raises(UsageError) as caught:
        parse_site(doc)
    assert caught.value.details == [{"loc": "cpu_policy.lead_s", "msg": msg}]
