# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism site init` on this machine with the real probe.sh, and with sinfo,
sacctmgr, scontrol, findmnt, and python stubbed on PATH. Every stub logs its argv, so
the tests read every scheduler and mount command the probe ran."""

import getpass
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from support.uutils import find_uutils

from prism_bench import cli
from prism_bench.remote.facts import parse_probe
from prism_bench.remote.interview import Choice, Kind, Question
from prism_bench.sites.init import init_site, parse_reply, terminal
from prism_bench.sites.profile import LocalAccess, load_site

ROOT = Path(__file__).resolve().parents[2]
# With PRISM_UUTILS set, the fake host runs uutils coreutils, as Ubuntu 26.04 does.
UUTILS = find_uutils()
FAKESLURM = ROOT / "tests" / "support" / "fakeslurm"
# Every Python name probe.sh looks up on PATH. The fake host stubs each one, so no
# Python of this host, such as the /usr/bin/python3.14 of Ubuntu 26.04, joins the
# fake one.
PROBE_SH = ROOT / "src" / "prism_bench" / "remote" / "scripts" / "probe.sh"
PROBE_LOOP = re.compile(r"for name in (python3[\w. ]*); do")
PROBED_PYTHONS = PROBE_LOOP.findall(PROBE_SH.read_text())[0].split()
# Prints the version, tag, realpath, and torch line that probe.sh asks for.
FAKE_PYTHON = """#!/bin/sh
printf '%s\\n' "python $1" >>"$PRISM_TEST_LOG"
printf '3.11.7\\tcp311-x86_64-glibc\\t/opt/py/bin/python3.11\\tFalse\\n'
"""
# Lists an nfs4 mount and an ext4 one, and sizes the nfs4 one larger.
FAKE_FINDMNT = """#!/bin/sh
printf '%s\\n' "findmnt $*" >>"$PRISM_TEST_LOG"
for path; do :; done
case " $* " in
  *" -M "*"/nfs ") echo "2147483648 1073741824" ;;
  *" -M "*) echo "1073741824 536870912" ;;
  *) echo "$PRISM_TEST_ROOT/nfs nfs4 srv:/export"
     echo "$PRISM_TEST_ROOT/local ext4 /dev/sda1" ;;
esac
"""
# Runs the step on this machine, and prints no ControlPath for `ssh -G`.
FAKE_SSH = """#!/bin/sh
printf '%s\\n' "ssh $*" >>"$PRISM_TEST_LOG"
[ "$1" = -G ] || exec sh -s
"""
NO_SINFO = """#!/bin/sh
printf '%s\\n' "sinfo $*" >>"$PRISM_TEST_LOG"
echo "sinfo: error: Unable to contact slurm controller" >&2
exit 1
"""


def _logged(name: str) -> str:
    return (
        f'#!/bin/sh\nprintf \'%s\\n\' "{name} $*" >>"$PRISM_TEST_LOG"\n'
        f'exec {FAKESLURM / name} "$@"\n'
    )


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A login node with Slurm: the fakeslurm partitions and associations, the two
    mounts of `FAKE_FINDMNT` under `tmp_path`, one Python, and `SCRATCH` on the nfs4
    mount. Returns `tmp_path`, where `log` collects every stub's argv."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    scripts = {name: _logged(name) for name in os.listdir(FAKESLURM)}
    scripts |= {"findmnt": FAKE_FINDMNT}
    scripts |= dict.fromkeys(PROBED_PYTHONS, FAKE_PYTHON)
    for name, text in scripts.items():
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    for mount in ("nfs", "local"):
        (tmp_path / mount).mkdir()
    uutils = [str(UUTILS)] if UUTILS else []
    monkeypatch.setenv(
        "PATH", os.pathsep.join([str(bin_dir), *uutils, "/usr/bin", "/bin"])
    )
    monkeypatch.setenv("PRISM_TEST_LOG", str(tmp_path / "log"))
    monkeypatch.setenv("PRISM_TEST_ROOT", str(tmp_path))
    monkeypatch.setenv("SCRATCH", str(tmp_path / "nfs" / "me"))
    for name in [k for k in os.environ if k.startswith("BASH_FUNC_")]:
        monkeypatch.delenv(name)
    return tmp_path


def _site(path: Path) -> dict[str, Any]:
    return load_site(path).model_dump(mode="json", by_alias=True, exclude_defaults=True)


def _slurm_site(root: Path, **launch: Any) -> dict[str, Any]:
    return {
        "schema": "prism.site/v1",
        "name": "fake",
        "scheduler": "slurm",
        "mounts": {"scratch": f"{root}/nfs"},
        "launch": {
            "command": "srun --ntasks={ranks} --ntasks-per-node={ranks_per_node} "
            "{prism}",
            "ranks_per_node": 8,
            "sbatch": ["--exclusive", "--qos=normal"],
            "partition": "cpu",
            "account": "a1",
            **launch,
        },
        "env": {"PRISM_PORT": "29555"},
        "install": {
            "python": f"{root}/bin/python3",
            "platforms": ["cp311-x86_64-glibc"],
        },
        "access": {"workdir": f"{root}/nfs/me/prism", "via": "local"},
        "limits": {"max_nodes": 4, "max_job_minutes": 60, "max_node_hours": 16.0},
    }


LIMITS = {
    "max_nodes": 4,
    "max_job_minutes": 60,
    "max_node_hours": 16,
    "kill_grace_s": 9,
}


@pytest.mark.parametrize(
    ("kind", "default", "reply", "answer"),
    [
        pytest.param("choice", "b", "", "b", id="empty-is-default"),
        pytest.param("choice", None, "2", "b", id="choice-number"),
        pytest.param("choice", None, "3", "3", id="choice-past-the-end"),
        pytest.param("choice", None, "zz", "zz", id="choice-value"),
        pytest.param("multi", None, "2, zz,,1", ["b", "zz", "a"], id="multi"),
        pytest.param("int", 8, "12", 12, id="int"),
        pytest.param("bool", None, "Y", True, id="bool-y"),
        pytest.param("bool", None, "n", False, id="bool-n"),
        pytest.param("text", None, "3", "3", id="text-keeps-numbers"),
        pytest.param(
            "limits",
            LIMITS,
            "2 30 4.5",
            {**LIMITS, "max_nodes": 2, "max_job_minutes": 30, "max_node_hours": 4.5},
            id="limits-keep-grace",
        ),
    ],
)
def test_parse_reply(kind: Kind, default: Any, reply: str, answer: Any) -> None:
    """A typed reply becomes the answer of its question's kind, where a number picks
    a choice counting from 1 and anything else stays as typed."""
    choices = [Choice(value=v, label="") for v in ("a", "b")]
    q = Question(
        id="q",
        prompt="",
        why="",
        kind=kind,
        required=False,
        choices=choices if kind in ("choice", "multi") else [],
        default=default,
    )
    assert parse_reply(q, reply) == answer


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="probe.sh needs getent")


def test_slurm_host_with_defaults(
    host: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--yes` on a Slurm host writes the defaults the probe found: the starred
    partition, the DefaultAccount and its default QOS, the shared nfs4 mount, and
    the 1440-minute partition limit capped at 60. The comment above `limits` says
    that max_job_minutes is each job's time limit, which kill_grace_s extends, and
    that max_node_hours caps the node-hour bound. The probe runs only read
    commands, never sbatch or scancel, and creates nothing on the mounts."""
    out = host / "site.yaml"
    assert cli.main(["site", "init", "--out", str(out), "--yes"]) == 0
    assert _site(out) == _slurm_site(host)
    assert capsys.readouterr().out.splitlines() == [
        f"{out}: valid prism.site/v1, scheduler slurm, mounts scratch",
        "next:",
        f"  prism plan expand PLAN --site {out} --out DIR",
        f"  prism remote deploy --site {out}",
        (
            f"  prism remote submit --site {out} --plan PLAN --campaign DIR "
            "--max-node-hours 16"
        ),
    ]
    assert f"#   {host}/nfs: nfs4 from srv:/export, shared\n" in out.read_text()
    lines = out.read_text().splitlines()
    at = lines.index("limits:")
    assert [line.removeprefix("# ") for line in lines[at - 4 : at]] == [
        "plan expand refuses a job over max_nodes. max_job_minutes is each job's time",
        "limit, and kill_grace_s, 30 by default, is how long the scheduler lets a run",
        "go on past it before SIGKILL. remote submit accepts a --max-node-hours of at",
        "most max_node_hours, and refuses a campaign whose node-hour bound passes it.",
    ]
    user = getpass.getuser()
    log = (host / "log").read_text().splitlines()
    assert [line for line in log if not line.startswith(("findmnt", "python"))] == [
        "sinfo -h -o %P\t%a\t%l\t%D\t%G",
        "scontrol show config",
        (
            f"sacctmgr -nP show assoc user={user} cluster=fake "
            "format=Account,Partition,QOS,DefaultQOS"
        ),
        f"sacctmgr -nP show user {user} format=DefaultAccount",
        "scontrol -o show node",
    ]
    assert sorted(line for line in log if line.startswith("findmnt")) == [
        "findmnt -rn -o TARGET,FSTYPE,SOURCE",
        f"findmnt -rnb -o SIZE,AVAIL -M {host}/local",
        f"findmnt -rnb -o SIZE,AVAIL -M {host}/nfs",
    ]
    assert sorted(os.listdir(host / "nfs")) == sorted(os.listdir(host / "local")) == []


def test_host_without_slurm(host: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A host whose sinfo fails gets a local-scheduler profile with the shipped
    local launch command, one node per job, and no deploy step."""
    (host / "bin" / "sinfo").write_text(NO_SINFO)
    out = host / "site.yaml"
    assert cli.main(["site", "init", "--out", str(out), "--yes"]) == 0
    assert _site(out) == {
        "schema": "prism.site/v1",
        "name": os.uname().nodename,
        "scheduler": "local",
        "mounts": {"scratch": f"{host}/nfs"},
        "launch": {"command": "{bin} launch --ranks {ranks} -- {prism}"},
        "access": {"workdir": f"{host}/nfs/me/prism", "via": "local"},
        "limits": {"max_nodes": 1, "max_job_minutes": 60, "max_node_hours": 16.0},
    }
    assert capsys.readouterr().out.splitlines()[2:] == [
        f"  prism plan expand PLAN --site {out} --out DIR",
        (
            f"  prism remote submit --site {out} --plan PLAN --campaign DIR "
            "--max-node-hours 16"
        ),
    ]
    assert "sinfo -h -o %P\t%a\t%l\t%D\t%G" in (host / "log").read_text()


def test_answers_file(host: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`--answers` replaces the defaults it names, names the targets, and asks
    nothing, and the questions it leaves out take their defaults. A workdir off a
    shared filesystem prints the interview's warning."""
    answers = host / "answers.yaml"
    answers.write_text(
        f"""schema: prism.answers/v1
answers:
  workdir: {host}/local/w
  targets: [{host}/nfs, {host}/local]
  target_confirm_shared: true
  target_names: [shared, node-local]
  account: a2
  ranks_per_node: 4
  limits: {{max_nodes: 2, max_job_minutes: 30, max_node_hours: 4}}
"""
    )
    out = host / "site.yaml"
    assert cli.main(["site", "init", "--out", str(out), "--answers", str(answers)]) == 0
    expected = _slurm_site(host, ranks_per_node=4, account="a2")
    expected |= {
        "mounts": {"shared": f"{host}/nfs", "node-local": f"{host}/local"},
        "access": {"workdir": f"{host}/local/w", "via": "local"},
        "limits": {"max_nodes": 2, "max_job_minutes": 30, "max_node_hours": 4.0},
    }
    assert _site(out) == expected
    assert capsys.readouterr().out.splitlines()[1] == (
        f"warning: workdir {host}/local/w is on ext4, not a shared filesystem; "
        "compute nodes may not see it"
    )


@pytest.mark.parametrize(
    ("char", "shown"),
    [
        pytest.param("\n", "\n# ", id="newline"),
        pytest.param("\u2028", "\n# ", id="line-separator"),
        pytest.param("\x1b", "\\x1b", id="escape"),
        pytest.param("\x7f", "\\x7f", id="delete"),
        pytest.param("\x9b", "\\x9b", id="csi"),
        pytest.param("\udc80", "\\udc80", id="lone-surrogate"),
    ],
)
def test_line_break_or_unprintable_in_comment(
    host: Path, char: str, shown: str
) -> None:
    """A target path with a line break or an unprintable character, such as the ESC
    that starts an arrow key, stays inside its mounts comment. The profile reads back
    with that path, and the text after the character adds no field. In the comment,
    a line break starts a new comment line, an unprintable character shows as its
    unicode_escape form, and other text, such as é, stays as typed."""
    path = f"{host}/café{char}cache_drop: [injected]{char}#"
    answers = host / "answers.yaml"
    answers.write_text(
        "schema: prism.answers/v1\n"
        f"answers: {json.dumps({'targets': [path], 'target_confirm_shared': True})}\n"
    )
    out = host / "site.yaml"
    assert cli.main(["site", "init", "--out", str(out), "--answers", str(answers)]) == 0
    assert _site(out) == _slurm_site(host) | {"mounts": {"scratch": path}}
    comment = f"#   {host}/café{shown}cache_drop: [injected]{shown}#: no mount\n"
    assert comment in out.read_text(encoding="utf-8")


def test_ssh_route(host: Path) -> None:
    """`--via ssh` probes through the ssh argv of the flags, and the profile's
    access block is that route with the workdir."""
    (host / "bin" / "ssh").write_text(FAKE_SSH)
    (host / "bin" / "ssh").chmod(0o755)
    out = host / "site.yaml"
    flags = ["--via", "ssh", "--host", "login1", "--user", "me", "--port", "2222"]
    assert cli.main(["site", "init", "--out", str(out), "--yes", *flags]) == 0
    access = {"workdir": f"{host}/nfs/me/prism", "via": "ssh", "host": "login1"}
    expected = _slurm_site(host)
    expected["access"] = {**access, "user": "me", "port": 2222}
    assert _site(out) == expected
    log = (host / "log").read_text().splitlines()
    ssh = [line for line in log if line.startswith("ssh ")]
    args = "-T -o BatchMode=yes -o ConnectTimeout=15 -p 2222 -l me login1"
    assert ssh == [f"ssh {args} sh -s", f"ssh -G {args}"]


def test_terminal_answers(
    host: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without `--answers` or `--yes` it asks on the terminal: a choice by number,
    several targets by number, the shared confirm, the three limits on one line,
    and a name, where an empty reply takes the default. An invalid reply, such as
    a relative workdir, 0 ranks, or a repeated name, asks the same question again
    at once and keeps every earlier answer."""
    replies = ["prism", "", "", "a2", "x", "0", "4", "1,2", "", "maybe", "y"]
    replies += ["2 30", "0 30 4", "2 30 4", "shared", "shared", ""]
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(replies) + "\n"))
    out = host / "site.yaml"
    assert cli.main(["site", "init", "--out", str(out)]) == 0
    expected = _slurm_site(host, ranks_per_node=4, account="a2")
    expected |= {
        "mounts": {"shared": f"{host}/nfs", "scratch2": f"{host}/local"},
        "limits": {"max_nodes": 2, "max_job_minutes": 30, "max_node_hours": 4.0},
    }
    assert _site(out) == expected
    err = capsys.readouterr().err
    assert f"[{host}/nfs/me/prism] >   must be an absolute path\n[{host}" in err
    assert "  1) a1  a1\n  2) a2  a2\n[a1] > " in err
    assert (
        "[8] >   type a whole number\n[8] >   Input should be greater than 0\n" in err
    )
    assert "[none] >   this question has no default; type a value\n" in err
    assert "[none] >   type y or n\n" in err
    assert "[4 60 16] >   type max_nodes max_job_minutes max_node_hours\n" in err
    assert "[4 60 16] >   max_nodes: Input should be greater than 0\n" in err
    assert "[scratch2] >   shared names another target\n[scratch2] > " in err


def test_terminal_asks_again_for_profile_rules() -> None:
    """A reply that only the profile rejects, such as a partition with an unmatched
    quote, an account or QOS that sets --nodes or --time, a relative python, or a
    malformed platform tag, asks the same question again at once and keeps every
    earlier answer."""
    lines = (ROOT / "tests" / "data" / "probe" / "slurm-glibc.txt").read_text()
    facts = parse_probe(
        lines.splitlines(), access_argv=[], workdir=None, sent_sha256=""
    )
    facts = facts.model_copy(update={"pythons": []})
    replies = ["/shared/prism", "gpu'", "", "a1 --nodes=2", ""]
    replies += ["x --time=5", "", "", ""]
    replies += ["python3", "/opt/py/bin/python3", "cp311-x86_64", "cp311-x86_64-glibc"]
    replies += ["", "", ""]
    out = io.StringIO()
    ask = terminal(io.StringIO("\n".join(replies) + "\n"), out)
    site, _ = init_site(facts, LocalAccess(via="local"), {}, ask)
    assert site.model_dump(mode="json", exclude_defaults=True)["launch"] == {
        "command": "srun --ntasks={ranks} --ntasks-per-node={ranks_per_node} {prism}",
        "ranks_per_node": 8,
        "sbatch": ["--exclusive", "--qos=normal"],
        "partition": "cpu",
        "account": "a1",
    }
    assert site.install.python == "/opt/py/bin/python3"
    assert site.install.platforms == ["cp311-x86_64-glibc"]
    assert site.access is not None and site.access.workdir == "/shared/prism"
    text = out.getvalue()
    assert "[cpu] >   has an unmatched quote\n[cpu] > " in text
    assert "[a1] >   --nodes would change the runs PRISM counts for each job\n" in text
    assert (
        "[normal] >   --time would change the runs PRISM counts for each job\n"
        "[normal] > "
    ) in text
    assert "[none] >   String should match pattern '^/'\n[none] > " in text
    pattern = r"^cp3\d{1,2}-(x86_64|aarch64)-(glibc|musl)$"
    assert f"[none] >   String should match pattern '{pattern}'\n[none] > " in text


def test_terminal_asks_again_for_qos_brace() -> None:
    """A QOS with a template brace asks again at once, because the profile would
    read it as an unknown template key only after the last question."""
    lines = (ROOT / "tests" / "data" / "probe" / "slurm-glibc.txt").read_text()
    facts = parse_probe(
        lines.splitlines(), access_argv=[], workdir=None, sent_sha256=""
    )
    replies = ["/shared/prism", "", "", "{gpu}", ""] + [""] * 10
    out = io.StringIO()
    ask = terminal(io.StringIO("\n".join(replies) + "\n"), out)
    site, _ = init_site(facts, LocalAccess(via="local"), {}, ask)
    assert site.launch.sbatch == ["--exclusive", "--qos=normal"]
    assert (
        "[normal] >   must not hold { or }, which launch.sbatch reads as a template\n"
        "[normal] > "
    ) in out.getvalue()


def test_terminal_shows_default_as_typed() -> None:
    """The prompt shows a list default split by commas, the reply that gives the
    same answer, and an empty reply takes it."""
    q = Question(
        id="targets",
        prompt="Which mounts?",
        why="",
        kind="multi",
        required=False,
        choices=[],
        default=["/a", "/b"],
    )
    out = io.StringIO()
    assert terminal(io.StringIO("\n"), out)(q, lambda value: None) == ["/a", "/b"]
    assert out.getvalue() == "\nWhich mounts?\n[/a, /b] > "
    assert parse_reply(q, "/a, /b") == ["/a", "/b"]


@pytest.mark.parametrize(
    ("argv", "answers", "error"),
    [
        pytest.param(
            [],
            "answers: {targets: [/a, /b], target_confirm_shared: true, "
            "target_names: [a, a]}",
            "answers.target_names: each name is non-empty and distinct\n"
            "prism: error: answer target_names is invalid",
            id="repeated-name",
        ),
        pytest.param(
            [],
            "answers: {ranks_per_node: four}",
            "prism: error: answer ranks_per_node is invalid",
            id="bad-kind",
        ),
        pytest.param(
            [],
            "answers: {access_via: []}",
            "answers.access_via: must be one of ssh, local, command\n"
            "prism: error: answer access_via is invalid",
            id="stored-via-list",
        ),
        pytest.param(
            [],
            "answers: {access_via: {}}",
            "answers.access_via: must be one of ssh, local, command\n"
            "prism: error: answer access_via is invalid",
            id="stored-via-object",
        ),
        pytest.param(
            [],
            "answers: {target_names: [a, b]}",
            "answers.target_names: has 2 names for 1 targets\n"
            "prism: error: answer target_names is invalid",
            id="names-count",
        ),
        pytest.param(
            [],
            "answers: [workdir]",
            "prism: error: {root}/a.yaml is not prism.answers/v1",
            id="not-answers",
        ),
        pytest.param(
            [],
            "answers: {target_names: a}",
            "prism: error: answer target_names is invalid",
            id="names-not-list",
        ),
        pytest.param(
            [],
            "answers: {workdir: /a, workdir: /b}",
            "prism: error: {root}/a.yaml is not YAML: found key 'workdir' twice\n"
            '  in "<byte string>", line 1, column 24:\n'
            "    answers: {{workdir: /a, workdir: /b}}\n"
            "                           ^",
            id="key-twice",
        ),
        pytest.param(
            [],
            "a: !!int abc",
            "prism: error: {root}/a.yaml is not YAML: cannot build a "
            "tag:yaml.org,2002:int value: "
            "invalid literal for int() with base 10: 'abc'\n"
            '  in "<byte string>", line 1, column 4:\n'
            "    a: !!int abc\n"
            "       ^",
            id="bad-int-value",
        ),
        pytest.param(
            [],
            "answers: {targets: [/]}",
            "prism: error: question target_confirm_shared has no default",
            id="no-default",
        ),
        pytest.param(
            ["--via", "ssh"], None, "prism: error: --via ssh needs --host", id="no-host"
        ),
        pytest.param(
            ["--via", "ssh", "--host", "h", "--port", "0"],
            None,
            "prism: error: the ssh flags are invalid",
            id="bad-port",
        ),
        pytest.param(
            ["--user", "u"], None, "prism: error: --user needs --via ssh", id="no-via"
        ),
        pytest.param(
            ["--yes", "--out", "{root}/missing/site.yaml"],
            None,
            "prism: error: cannot write {root}/missing/site.yaml: No such file or "
            "directory",
            id="unwritable",
        ),
        pytest.param(
            [],
            None,
            "prism: error: stdin ended before question workdir; pass --answers or "
            "--yes",
            id="stdin-ended",
        ),
    ],
)
def test_refusals(
    host: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    answers: str | None,
    error: str,
) -> None:
    """Each refusal exits 2 with its message, after its details, and writes no
    profile."""
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    out = host / "site.yaml"
    if answers is not None:
        (host / "a.yaml").write_text(answers)
        argv = [*argv, "--answers", str(host / "a.yaml")]
    argv = [a.format(root=host) for a in argv]
    assert cli.main(["site", "init", "--out", str(out), *argv]) == 2
    assert capsys.readouterr().err.endswith(error.format(root=host) + "\n")
    assert not out.exists()


def test_existing_file(host: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """An existing `--out` is refused before the probe runs, and `--force`
    replaces it."""
    out = host / "site.yaml"
    out.write_text("keep\n")
    assert cli.main(["site", "init", "--out", str(out), "--yes"]) == 2
    assert capsys.readouterr().err == (
        f"prism: error: {out} exists; pass --force to replace it\n"
    )
    assert (out.read_text(), (host / "log").exists()) == ("keep\n", False)
    assert cli.main(["site", "init", "--out", str(out), "--yes", "--force"]) == 0
    assert _site(out) == _slurm_site(host)
