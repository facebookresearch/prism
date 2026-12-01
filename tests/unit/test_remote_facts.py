# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`parse_probe` on probe output captured on the lane host or written by hand, the
shared filesystem, workdir, time limit, and round trip rules, the ControlPath
warning, and `prism remote probe` running the real probe.sh on this machine."""

import base64
import errno
import getpass
import hashlib
import json
import os
import pwd
import shutil
import sys
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from support.uutils import find_uutils

from prism_bench import cli
from prism_bench.remote import facts as remote_facts
from prism_bench.remote.exec import StepResult
from prism_bench.remote.facts import parse_probe
from prism_bench.sites.profile import LocalAccess, SshAccess

DATA = Path(__file__).resolve().parents[1] / "data" / "probe"
# The fixtures echo the 48 bytes 0 to 47.
PAYLOAD = bytes(range(48))
SENT = hashlib.sha256(PAYLOAD).hexdigest()
ROUNDTRIP = [
    f"roundtrip_sha256\t{SENT}",
    f"roundtrip\t{base64.b64encode(PAYLOAD).decode()}",
]
ROUNDTRIP_FAILED = "stdout round trip failed; check login-shell output"
NO_SCHEDULER: dict[str, Any] = {
    "kind": "none",
    "sinfo_stderr": None,
    "version": None,
    "cluster": None,
    "partitions": [],
    "associations": [],
    "min_job_age_s": None,
}
SLURM: dict[str, Any] = {
    "kind": "slurm",
    "sinfo_stderr": None,
    "version": "23.02.7",
    "cluster": "fake",
    "partitions": [
        {
            "name": "cpu",
            "available": True,
            "default": True,
            "time_limit_min": 1440,
            "nodes": 4,
            "gres": "",
            "arch": ["x86_64"],
        },
        {
            "name": "gpu",
            "available": True,
            "default": False,
            "time_limit_min": 240,
            "nodes": 3,
            "gres": "gpu:a100:8,gpu:a100:4",
            "arch": ["aarch64"],
        },
    ],
    "associations": [
        {
            "account": "a1",
            "partition": "cpu",
            "qos": ["normal", "high"],
            "default_qos": "normal",
            "default": True,
        },
        {
            "account": "a2",
            "partition": "cpu",
            "qos": ["normal"],
            "default_qos": "normal",
            "default": False,
        },
    ],
    "min_job_age_s": 300,
}
SLURM_GLIBC: dict[str, Any] = {
    "schema": "prism.facts/v1",
    "access_argv": ["ssh", "login1"],
    "workdir": None,
    "host": "login1",
    "user": "alice",
    "home": "/users/alice",
    "os": "Linux",
    "arch": "x86_64",
    "libc": {"family": "glibc", "version": "2.28"},
    "pythons": [
        {
            "path": "/usr/bin/python3.11",
            "version": "3.11.7",
            "tag": "cp311-x86_64-glibc",
            "torch": False,
            "source": "path",
        },
        {
            "path": "/users/alice/.conda/envs/train/bin/python",
            "version": "3.12.4",
            "tag": "cp312-x86_64-glibc",
            "torch": True,
            "source": "conda",
        },
    ],
    "modules": ["python/3.11.7"],
    "scheduler": SLURM,
    "mounts": [
        {
            "target": "/",
            "fstype": "xfs",
            "source": "/dev/sda2",
            "size_bytes": 0,
            "avail_bytes": 0,
            "writable": False,
            "shared_fs": False,
        },
        {
            "target": "/home",
            "fstype": "nfs4",
            "source": "nas1:/export/home",
            "size_bytes": 2**40,
            "avail_bytes": 2**39,
            "writable": True,
            "shared_fs": True,
        },
        {
            "target": "/lustre",
            "fstype": "lustre",
            "source": "10.0.0.1@o2ib:/scratch",
            "size_bytes": 2**50,
            "avail_bytes": 2**49,
            "writable": True,
            "shared_fs": True,
        },
        {
            "target": "/tmp",
            "fstype": "xfs",
            "source": "/dev/sda3",
            "size_bytes": 100 * 2**30,
            "avail_bytes": 50 * 2**30,
            "writable": True,
            "shared_fs": False,
        },
    ],
    "env_dirs": {"SCRATCH": "/lustre/alice"},
    "tools": {
        "base64": True,
        "tar": True,
        "fio": False,
        "git": True,
        "nvidia_smi": False,
        "qsub": False,
        "flux": False,
        "bsub": False,
    },
    "gpus": None,
    "transport": {"roundtrip_ok": True, "bytes": 48},
    "warnings": [],
}
CASES: dict[str, dict[str, Any]] = {
    "slurm-glibc": SLURM_GLIBC,
    "slurm-no-dbd": {
        "scheduler": {**SLURM, "associations": []},
        "warnings": [
            (
                "sacctmgr failed (exit 124); if the site needs --account, add it in "
                "sbatch_extra"
            )
        ],
    },
    "musl-none": {
        "libc": {"family": "musl", "version": "1.2.4"},
        "scheduler": {**NO_SCHEDULER, "sinfo_stderr": "sh: 1: sinfo: not found"},
        "tools": {
            "base64": True,
            "tar": True,
            "fio": False,
            "git": False,
            "nvidia_smi": False,
            "qsub": True,
            "flux": True,
            "bsub": True,
        },
        "pythons": [
            {
                "path": "/usr/bin/python3",
                "version": "3.12.8",
                "tag": "cp312-x86_64-musl",
                "torch": False,
                "source": "path",
            }
        ],
        "transport": {"roundtrip_ok": True, "bytes": 48},
        "warnings": [],
    },
    "pod-no-scheduler": {
        "libc": {"family": "glibc", "version": "2.34"},
        "scheduler": NO_SCHEDULER,
        "pythons": [
            {
                "path": "/users/alice/.conda/envs/bench/bin/python",
                "version": "3.11.15",
                "tag": "cp311-x86_64-glibc",
                "torch": True,
                "source": "conda",
            }
        ],
        "gpus": 4,
        "transport": {"roundtrip_ok": False, "bytes": 48},
        "warnings": [ROUNDTRIP_FAILED],
    },
}


def parse(lines: list[str], workdir: str | None = None) -> dict[str, Any]:
    facts = parse_probe(
        lines, access_argv=["ssh", "login1"], workdir=workdir, sent_sha256=SENT
    )
    return facts.model_dump(by_alias=True)


@pytest.mark.parametrize("case", list(CASES))
def test_parse_probe(case: str) -> None:
    """Each fixture parses to its facts: Slurm partitions, associations, and the
    default account, 3.10+ Pythons one per realpath, libc, mounts, and the
    sacctmgr and round trip warnings."""
    doc = parse((DATA / f"{case}.txt").read_text().splitlines())
    expected = CASES[case]
    assert {key: doc[key] for key in expected} == expected


@pytest.mark.parametrize(
    ("fstype", "source", "shared"),
    [
        *[
            pytest.param(fstype, "srv:/x", True, id=fstype)
            for fstype in ("nfs", "nfs4", "lustre", "gpfs", "beegfs", "cephfs")
        ],
        pytest.param("wekafs", "wekafs", True, id="wekafs"),
        pytest.param("fuse.sshfs", "alice@login1:/data", True, id="fuse-host"),
        pytest.param("fuse.s3fs", "s3fs", False, id="fuse-no-host"),
        pytest.param("fuse.sshfs", "/dev/x:y", False, id="fuse-path"),
        pytest.param("fuse", "srv:/x", False, id="fuse-bare"),
        pytest.param("ext4", "/dev/sda1", False, id="ext4"),
    ],
)
def test_shared_fs(fstype: str, source: str, shared: bool) -> None:
    doc = parse([f"mount\t/m {fstype} {source}", *ROUNDTRIP])
    assert [m["shared_fs"] for m in doc["mounts"]] == [shared]


MOUNTS = [
    "mount\t/ ext4 /dev/sda1",
    "mount\t/lustre lustre 10.0.0.1@o2ib:/fs",
    "mount\t/lustre/local xfs /dev/sdb1",
    *ROUNDTRIP,
]


@pytest.mark.parametrize(
    ("workdir", "warnings"),
    [
        pytest.param("/lustre/alice/w", [], id="shared"),
        pytest.param("/lustre", [], id="exact"),
        pytest.param(
            "/lustre2/w",
            [
                (
                    "workdir /lustre2/w is on ext4, not a shared filesystem; compute "
                    "nodes may not see it"
                )
            ],
            id="not-a-path-prefix",
        ),
        pytest.param(
            "/lustre/local/w",
            [
                (
                    "workdir /lustre/local/w is on xfs, not a shared filesystem; compute "
                    "nodes may not see it"
                )
            ],
            id="longest-prefix",
        ),
        pytest.param(None, [], id="no-workdir"),
    ],
)
def test_workdir_warning(workdir: str | None, warnings: list[str]) -> None:
    """The mount holding the workdir is the one whose target is its longest path
    prefix, and only a mount that is not a shared filesystem warns."""
    doc = parse(MOUNTS, workdir)
    assert (doc["workdir"], doc["warnings"]) == (workdir, warnings)


def test_utf8_mount_target() -> None:
    """findmnt escapes each byte of a UTF-8 name, so the target decodes as UTF-8 and
    the workdir under it finds its own mount, not the parent."""
    doc = parse(["mount\t/caf\\xc3\\xa9 lustre srv:/x", *MOUNTS], "/café/w")
    assert (doc["mounts"][0]["target"], doc["warnings"]) == ("/café", [])


def test_non_utf8_mount_target() -> None:
    """A mount target with a byte that is not UTF-8 shows U+FFFD in its place."""
    doc = parse(["mount\t/bad\\xff tmpfs tmpfs", *MOUNTS])
    assert ascii(doc["mounts"][0]["target"]) == ascii("/bad\ufffd")


@pytest.mark.parametrize(
    "workdir",
    [
        pytest.param("/lustre/café/w", id="healthy"),
        pytest.param("/lustre/caf\udce9/w", id="not-utf8"),
    ],
)
def test_probe_refuses_a_workdir_that_is_not_utf8(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], workdir: str
) -> None:
    """The probe runs once and reports a UTF-8 workdir as given. A workdir that
    is not UTF-8 fails validation, and the probe never runs."""
    calls: list[tuple[object, ...]] = []

    def run_step(*args: object) -> StepResult:
        calls.append(args)
        return StepResult([line.encode() for line in MOUNTS])

    monkeypatch.setattr(remote_facts, "run_step", run_step)
    argv = ["remote", "probe", "--exec", "", "--workdir", workdir, "--json"]
    code = cli.main(argv)
    doc = json.loads(capsys.readouterr().out)
    if workdir == "/lustre/café/w":
        assert (code, doc["workdir"], len(calls)) == (0, "/lustre/café/w", 1)
    else:
        assert (code, doc, calls) == (
            2,
            {
                "error": {
                    "kind": "validation",
                    "message": "--workdir /lustre/caf\ufffd/w is not UTF-8",
                    "rank": None,
                    "details": [],
                }
            },
            [],
        )


def test_modules() -> None:
    """Only `module -t avail` names count: no path header, blank line, or error."""
    lines = [
        "/apps/modulefiles:",
        "python/3.11.7",
        "",
        "sh: 1: module: not found",
        "Lmod has detected the following error:",
        "python/3.12(default)",
    ]
    doc = parse([f"module\t{line}" for line in lines])
    assert doc["modules"] == ["python/3.11.7", "python/3.12(default)"]


@pytest.mark.parametrize(
    ("state", "limit", "available", "minutes"),
    [
        ("up", "1-00:00:00", True, 1440),
        ("up", "2-12", True, 3600),
        ("up", "1-02:30", True, 1590),
        ("up", "4:00:00", True, 240),
        ("up", "30:00", True, 30),
        ("up", "45", True, 45),
        ("up", "infinite", True, None),
        ("drain", "UNLIMITED", False, None),
    ],
)
def test_partition_row(
    state: str, limit: str, available: bool, minutes: int | None
) -> None:
    """A partition is available only when sinfo says `up`, and its `%l` time limit
    reads in whole minutes in each Slurm time format."""
    doc = parse(["sinfo_rc\t0", f"partition\tp\t{state}\t{limit}\t1\t(null)"])
    partition = doc["scheduler"]["partitions"][0]
    assert (partition["available"], partition["time_limit_min"]) == (available, minutes)


ASSOC = ["assoc_rc\t0", "assoc\ta1|||", "assoc\ta2|cpu|normal|"]
SACCTMGR_FAILED = (
    "sacctmgr failed (exit 1); if the site needs --account, add it in sbatch_extra"
)


@pytest.mark.parametrize(
    ("lines", "kind", "associations", "warnings"),
    [
        pytest.param(["sinfo_rc\t124", *ASSOC], "none", [], [], id="sinfo-timeout"),
        pytest.param(
            ["sinfo_rc\t0", *ASSOC, "user_rc\t0"],
            "slurm",
            [
                {
                    "account": "a1",
                    "partition": None,
                    "qos": [],
                    "default_qos": None,
                    "default": False,
                },
                {
                    "account": "a2",
                    "partition": "cpu",
                    "qos": ["normal"],
                    "default_qos": None,
                    "default": False,
                },
            ],
            [],
            id="no-default-account",
        ),
        pytest.param(
            ["sinfo_rc\t0", "assoc_rc\t0", "assoc\t|cpu||", "user_rc\t0"],
            "slurm",
            [
                {
                    "account": "",
                    "partition": "cpu",
                    "qos": [],
                    "default_qos": None,
                    "default": False,
                },
            ],
            [],
            id="empty-account-not-default",
        ),
        pytest.param(
            ["sinfo_rc\t0", *ASSOC, "user_rc\t1", "default_account\ta1"],
            "slurm",
            [],
            [SACCTMGR_FAILED],
            id="user-call-failed",
        ),
    ],
)
def test_scheduler_rows(
    lines: list[str], kind: str, associations: list[Any], warnings: list[str]
) -> None:
    """Slurm counts only when sinfo exits 0, an association is the default only
    for the user's DefaultAccount, and either sacctmgr call failing drops every
    association."""
    doc = parse([*lines, *ROUNDTRIP])
    scheduler = doc["scheduler"]
    assert (scheduler["kind"], scheduler["associations"]) == (kind, associations)
    assert doc["warnings"] == warnings


@pytest.mark.parametrize(
    ("lines", "ok"),
    [
        pytest.param(ROUNDTRIP, True, id="intact"),
        pytest.param(
            [f"roundtrip_sha256\t{'0' * 64}", "roundtrip\tAAEC"], False, id="stdin"
        ),
        pytest.param([ROUNDTRIP[0], "roundtrip\tAAEC"], False, id="stdout"),
        pytest.param([ROUNDTRIP[0], "roundtrip\t!!"], False, id="not-base64"),
        pytest.param([], False, id="missing"),
    ],
)
def test_roundtrip(lines: list[str], ok: bool) -> None:
    """The round trip holds only when the probe's digest of what it decoded and the
    bytes it echoed both match what was sent."""
    doc = parse(lines)
    assert doc["transport"]["roundtrip_ok"] is ok
    assert doc["warnings"] == ([] if ok else [ROUNDTRIP_FAILED])


@pytest.mark.parametrize(
    ("ldd", "libc"),
    [
        pytest.param(
            ["ldd (Ubuntu GLIBC 2.35-0ubuntu3.8) 2.35"],
            {"family": "glibc", "version": "2.35"},
            id="ubuntu",
        ),
        pytest.param(
            ["musl libc (aarch64)", "Version 1.2.5"],
            {"family": "musl", "version": "1.2.5"},
            id="musl",
        ),
        pytest.param(
            [
                "ldd (GNU libc) 2.34",
                "Copyright (C) 2021 Free Software Foundation, Inc.",
                "musl libc (x86_64)",
                "Version 1.2.4",
            ],
            {"family": "glibc", "version": "2.34"},
            id="glibc-beside-musl",
        ),
        pytest.param(
            ["sh: 1: ldd: not found"], {"family": "unknown", "version": None}, id="none"
        ),
    ],
)
def test_libc(ldd: list[str], libc: dict[str, Any]) -> None:
    doc = parse([f"ldd\t{line}" for line in ldd])
    assert doc["libc"] == libc


FAKE_SSH = """#!/bin/sh
echo "controlpath /$PRISM_FAKE_CONTROLPATH"
"""


@pytest.mark.parametrize(
    ("name", "warnings"),
    [
        pytest.param("c" * 85, [], id="86"),
        pytest.param(
            "c" * 86,
            ["ControlPath expands to 87 bytes; keep it at or below 86"],
            id="87",
        ),
        pytest.param(
            "c" * 85 + "\udcff",
            ["ControlPath expands to 87 bytes; keep it at or below 86"],
            id="87-non-utf8",
        ),
    ],
)
def test_controlpath_warning(
    name: str,
    warnings: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `via: ssh` probe warns when `ssh -G` expands the ControlPath past 86
    bytes, the most a macOS socket path leaves for ssh's 17-byte suffix. A
    non-UTF-8 byte from an ssh config counts as one byte."""
    fake = tmp_path / "ssh"
    fake.write_text(FAKE_SSH)
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PRISM_FAKE_CONTROLPATH", name)
    monkeypatch.setattr(
        remote_facts, "run_step", lambda *args: StepResult([b"sinfo_rc\t127"])
    )
    facts = remote_facts.probe(SshAccess(via="ssh", host="h"), None)
    assert facts.access_argv[-1] == "h"
    assert [w for w in facts.warnings if w.startswith("ControlPath")] == warnings


UUTILS = find_uutils()


@pytest.mark.skipif(sys.platform != "linux", reason="probe.sh needs getent and findmnt")
@pytest.mark.parametrize(
    "coreutils",
    [
        pytest.param(None, id="host"),
        pytest.param(
            UUTILS,
            id="uutils",
            marks=pytest.mark.skipif(
                UUTILS is None,
                reason="needs uutils coreutils: set PRISM_UUTILS to a dir of them",
            ),
        ),
    ],
)
def test_remote_probe_here(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    coreutils: Path | None,
) -> None:
    """`prism remote probe --exec ''` runs the real probe.sh on this machine, with
    this host's coreutils or with uutils' first on PATH, and prints one facts
    document whose 64 KiB round trip came back intact, with the tools this host
    has and, without Slurm, the line that says sinfo is missing."""
    if coreutils is not None:
        monkeypatch.setenv("PATH", f"{coreutils}{os.pathsep}{os.environ['PATH']}")
    workdir = str(tmp_path / "w")
    assert (
        cli.main(["remote", "probe", "--exec", "", "--workdir", workdir, "--json"]) == 0
    )
    doc = json.loads(capsys.readouterr().out)
    user = getpass.getuser()
    assert (doc["schema"], doc["access_argv"], doc["workdir"]) == (
        "prism.facts/v1",
        [],
        workdir,
    )
    assert (doc["user"], doc["home"], doc["os"]) == (
        user,
        pwd.getpwnam(user).pw_dir,
        "Linux",
    )
    assert doc["transport"] == {"roundtrip_ok": True, "bytes": 65536}
    tools = {tool: bool(shutil.which(tool)) for tool in ("base64", "qsub", "flux")}
    assert {tool: doc["tools"][tool] for tool in tools} == tools
    sinfo = shutil.which("sinfo")
    assert doc["scheduler"]["kind"] == ("slurm" if sinfo else "none")
    assert sinfo or doc["scheduler"]["sinfo_stderr"] == "sinfo: not found on PATH"
    assert any(m["writable"] and m["size_bytes"] > 0 for m in doc["mounts"])


@pytest.fixture
def probe_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    files = resources.files
    source = Path(__file__).resolve().parents[2] / "src/prism_bench/remote/scripts"
    shutil.copytree(source, tmp_path / "scripts")
    monkeypatch.setattr(
        resources,
        "files",
        lambda anchor: tmp_path if anchor == "prism_bench.remote" else files(anchor),
    )
    return tmp_path / "scripts" / "probe.sh"


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        pytest.param("missing", "No such file or directory", id="missing"),
        pytest.param(errno.EACCES, "Permission denied", id="eacces"),
        pytest.param(errno.EIO, "Input/output error", id="eio"),
        pytest.param(
            "utf8",
            "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte",
            id="utf8",
        ),
    ],
)
def test_remote_probe_script_read_fault(
    probe_script: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fault: str | int,
    reason: str,
) -> None:
    if fault == "missing":
        probe_script.unlink()
    elif fault == "utf8":
        probe_script.write_bytes(b"\xff\n")
    elif isinstance(fault, int):
        opening = Path.open

        def open_script(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if path == probe_script and "r" in mode:
                raise OSError(fault, os.strerror(fault), str(path))
            return opening(path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_script)

    assert cli.main(["remote", "probe", "--exec", "", "--json"]) == 4
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "io_error",
            "message": f"cannot read {probe_script}: {reason}",
            "rank": None,
            "details": [],
        }
    }


@pytest.mark.skipif(sys.platform != "linux", reason="probe.sh needs getent")
def test_remote_probe_healthy_script(
    probe_script: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["remote", "probe", "--exec", "", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert (doc["schema"], doc["access_argv"], doc["transport"]) == (
        "prism.facts/v1",
        [],
        {"roundtrip_ok": True, "bytes": 65536},
    )


# Lists one tmpfs whose target holds a space, escaped as findmnt -r writes it, and
# gives sizes only to a -M of the decoded path.
FAKE_FINDMNT = r"""#!/bin/sh
for path; do :; done
case " $* " in
  *" -M "*) [ -d "$path" ] && echo "8388608 4194304" ;;
  *) printf '%s tmpfs tmpfs\n' "$PRISM_FAKE_MOUNT" ;;
esac
"""


@pytest.mark.skipif(sys.platform != "linux", reason="probe.sh needs getent")
def test_probe_setup_module_and_escaped_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real probe.sh runs a `module` function that `setup` defines, and tests
    and sizes a mount whose findmnt target escapes a space as `\\x20`."""
    bin_dir, mount = tmp_path / "bin", tmp_path / "sp ace"
    bin_dir.mkdir()
    mount.mkdir()
    fake = bin_dir / "findmnt"
    fake.write_text(FAKE_FINDMNT)
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    # A bash `export -f module` from this host would reach a child sh as well.
    for name in [k for k in os.environ if k.startswith("BASH_FUNC_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("PRISM_FAKE_MOUNT", f"{tmp_path}/sp\\x20ace")
    setup = ["module() { echo /apps/modulefiles: >&2; echo python/3.11 >&2; }"]
    facts = remote_facts.probe(LocalAccess(via="local", setup=setup), None)
    assert facts.modules == ["python/3.11"]
    assert [m.model_dump() for m in facts.mounts] == [
        {
            "target": str(mount),
            "fstype": "tmpfs",
            "source": "tmpfs",
            "size_bytes": 8388608,
            "avail_bytes": 4194304,
            "writable": True,
            "shared_fs": False,
        }
    ]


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


@pytest.mark.skipif(sys.platform != "linux", reason="probe.sh needs Linux coreutils")
@pytest.mark.parametrize(
    ("tool", "source"),
    [
        pytest.param("cut", None, id="cut-ascii"),
        pytest.param("cut", "passwd", id="passwd-non-utf8"),
        pytest.param("awk", None, id="awk-ascii"),
        pytest.param("awk", "config", id="config-non-utf8"),
        pytest.param("awk", "nodes", id="nodes-non-utf8"),
    ],
)
def test_probe_reads_facts_past_free_text_bytes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    source: str | None,
) -> None:
    """Probe reads home and Slurm facts past bytes in fields it ignores."""
    home = tmp_path / "home"
    passwd = r"\351" if source == "passwd" else "e"
    config = r"\351" if source == "config" else "e"
    nodes = r"\351" if source == "nodes" else "e"
    tools = {
        "getent": f"printf 'tester:x:1000:1000:caf{passwd}:%s:/bin/sh\\n' '{home}'",
        "findmnt": "exit 0",
        "sinfo": r"printf 'gpu*\tup\t4:00:00\t1\tgpu:a100:8\n'",
        "scontrol": (
            'case "$*" in\n'
            f'"show config") printf "SiteFactorPlugin = caf{config}\\n'
            'ClusterName = fake\\nMinJobAge = 300 sec\\n" ;;\n'
            f'"-o show node") printf "NodeName=n0 Reason=caf{nodes}\\n'
            'NodeName=n1 Arch=aarch64 Partitions=gpu\\n" ;;\n'
            "esac"
        ),
        "sacctmgr": (
            'case " $* " in\n'
            '*" show assoc "*) case " $* " in\n'
            '*" cluster=fake "*) echo "ml||normal|normal" ;;\n'
            "esac ;;\n"
            '*" show user "*) echo ml ;;\n'
            "esac"
        ),
    }
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in tools.items():
        stub = bin_dir / name
        stub.write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    _strict_text_tool(tmp_path, monkeypatch, tool)

    code = cli.main(["remote", "probe", "--exec", "", "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert (code, doc.get("error")) == (0, None)
    scheduler = doc["scheduler"]
    assert (doc["home"], scheduler["cluster"], scheduler["min_job_age_s"]) == (
        str(home),
        "fake",
        300,
    )
    assert [row["account"] for row in scheduler["associations"]] == ["ml"]
    assert [row["arch"] for row in scheduler["partitions"]] == [["aarch64"]]


_TWO_GPUS = "echo 'GPU 0: X (UUID: GPU-0)'; echo 'GPU 1: X (UUID: GPU-1)'"
_NODE = "NodeName=n1 Arch=aarch64 Partitions=gpu"
_MOUNT_CHECK = "check that each target and the workdir are on a shared filesystem"
_NODE_WARNING = (
    "scontrol show node failed (exit 1), so the architectures of the compute nodes"
    " are unknown; check that install.python, or rank_python when set, runs on them"
)


@pytest.mark.skipif(sys.platform != "linux", reason="probe.sh needs getent")
@pytest.mark.parametrize(
    ("gpu", "findmnt", "node", "want"),
    [
        pytest.param(
            f"{_TWO_GPUS}; exit 0",
            FAKE_FINDMNT,
            f"echo '{_NODE}'",
            (2, [["aarch64"]], 1, []),
            id="listings-ok",
        ),
        pytest.param(
            "echo 'NVIDIA-SMI has failed'; exit 9",
            FAKE_FINDMNT,
            f"echo '{_NODE}'",
            (None, [["aarch64"]], 1, []),
            id="gpu-listing-fails",
        ),
        pytest.param(
            "echo 'GPU 0: X (UUID: GPU-0)'; exit 124",
            FAKE_FINDMNT,
            f"echo '{_NODE}'",
            (None, [["aarch64"]], 1, []),
            id="gpu-listing-cut-off",
        ),
        pytest.param(
            f"{_TWO_GPUS}; exit 0",
            "#!/bin/sh\nexit 1\n",
            f"echo '{_NODE}'",
            (
                2,
                [["aarch64"]],
                0,
                [f"findmnt failed (exit 1), so the mounts are unknown; {_MOUNT_CHECK}"],
            ),
            id="mount-listing-fails",
        ),
        pytest.param(
            f"{_TWO_GPUS}; exit 0",
            FAKE_FINDMNT,
            "echo NodeName=n1; exit 1",
            (2, [[]], 1, [_NODE_WARNING]),
            id="node-listing-fails",
        ),
    ],
)
def test_probe_failed_listing_is_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gpu: str,
    findmnt: str,
    node: str,
    want: tuple[int | None, list[list[str]], int, list[str]],
) -> None:
    """The real probe.sh with `nvidia-smi -L`, the `findmnt` mount listing, or
    `scontrol -o show node` failing or cut off gives no count or rows from it:
    `gpus` null, no mounts with a warning, or no partition `arch` with a warning,
    where a listing that exits 0 gives two GPUs, one mount, and `aarch64`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (tmp_path / "m").mkdir()
    scontrol = f'#!/bin/sh\ncase "$*" in "-o show node") {node} ;; esac\n'
    tools = {
        "nvidia-smi": f"#!/bin/sh\n{gpu}\n",
        "findmnt": findmnt,
        "sinfo": "#!/bin/sh\nprintf 'gpu\\tup\\t4:00:00\\t2\\tgpu:a100:8\\n'\n",
        "scontrol": scontrol,
        "sacctmgr": "#!/bin/sh\nexit 0\n",
    }
    for name, text in tools.items():
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    for name in [k for k in os.environ if k.startswith("BASH_FUNC_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("PRISM_FAKE_MOUNT", str(tmp_path / "m"))
    facts = remote_facts.probe(LocalAccess(via="local"), None)
    got = (
        facts.gpus,
        [p.arch for p in facts.scheduler.partitions],
        len(facts.mounts),
        facts.warnings,
    )
    assert got == want


SH_UNREACHABLE = (
    "sh -c 'echo \"ssh: Could not resolve hostname nosuchhost: Name or service not "
    "known\" >&2; exit 255'"
)


@pytest.mark.parametrize(
    ("argv", "code", "error"),
    [
        pytest.param(
            ["--exec", SH_UNREACHABLE],
            3,
            {
                "kind": "missing_dependency",
                "message": "cannot reach the cluster through the access argv",
                "rank": None,
                "details": [
                    {
                        "loc": "access",
                        "msg": "ssh: Could not resolve hostname nosuchhost: Name or "
                        "service not known",
                    }
                ],
            },
            id="unreachable",
        ),
        pytest.param(
            ["--site", "sites/slurm.yaml"],
            2,
            {
                "kind": "validation",
                "message": "site slurm has no access block",
                "rank": None,
                "details": [
                    {"loc": "access", "msg": "remote probe needs an access block"}
                ],
            },
            id="no-access",
        ),
        pytest.param(
            ["--exec", "ssh -t h"],
            2,
            {
                "kind": "validation",
                "message": "--exec is not a valid access argv",
                "rank": None,
                "details": [
                    {
                        "loc": "--exec",
                        "msg": "-t gives the remote side a tty; remove it",
                    }
                ],
            },
            id="exec-tty",
        ),
        pytest.param(
            ["--exec", "env X=\udcff"],
            2,
            {
                "kind": "validation",
                "message": "--exec is not a valid access argv",
                "rank": None,
                "details": [{"loc": "--exec", "msg": "must be UTF-8 text"}],
            },
            id="exec-non-utf8",
        ),
        pytest.param(
            ["--exec", "", "--workdir", "w"],
            2,
            {
                "kind": "usage",
                "message": "--workdir must be an absolute path",
                "rank": None,
                "details": [],
            },
            id="relative-workdir",
        ),
    ],
)
def test_remote_probe_errors(
    argv: list[str],
    code: int,
    error: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    assert cli.main(["remote", "probe", *argv, "--json"]) == code
    assert json.loads(capsys.readouterr().out) == {"error": error}


def test_exec_error_text(capsys: pytest.CaptureFixture[str]) -> None:
    """Without `--json`, a rejected `--exec` prints why before the error line."""
    assert cli.main(["remote", "probe", "--exec", "env X=\udcff"]) == 2
    assert capsys.readouterr().err == (
        "--exec: must be UTF-8 text\nprism: error: --exec is not a valid access argv\n"
    )


@pytest.mark.parametrize(
    ("access", "loc"),
    [
        pytest.param('{via: ssh, host: "h\\udcff"}', "access.ssh.host", id="host"),
        pytest.param(
            '{via: ssh, host: h, options: ["User=u\\udcff"]}',
            "access.ssh.options",
            id="options",
        ),
        pytest.param(
            '{via: local, setup: ["echo \\udcff"]}', "access.local.setup", id="setup"
        ),
        pytest.param(
            '{via: command, exec: [env, "X=\\udcff"]}', "access.command.exec", id="exec"
        ),
    ],
)
def test_non_utf8_site_access(
    access: str, loc: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A YAML `\\udcff` escape in an access field is a lone surrogate, which no remote
    step or facts document can encode, so the site is rejected at that field."""
    site = tmp_path / "site.yaml"
    local = Path(__file__).resolve().parents[2] / "sites" / "local.yaml"
    # A mapping names each key once, so the shipped access line gives way.
    lines = local.read_text().splitlines(keepends=True)
    kept = [line for line in lines if not line.startswith("access:")]
    assert len(kept) == len(lines) - 1
    site.write_text(f"{''.join(kept)}access: {access}\n")
    assert cli.main(["remote", "probe", "--site", str(site), "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "validation",
            "message": "site profile has 1 error",
            "rank": None,
            "details": [{"loc": loc, "msg": "must be UTF-8 text"}],
        }
    }
