# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism_bench.toolchain`: which binary a tool name resolves to, its version, hash,
and mount, the digest of a node's tools, and the hermetic child environment."""

import os
import platform
import re
import shlex
from pathlib import Path

import pytest

import prism_bench.toolchain
from prism_bench.record import ToolIdentity
from prism_bench.scenarios import load_scenario
from prism_bench.storage.posix import _mount_id
from prism_bench.toolchain import child_env, node_tools, tools_digest

ONE = "f6d21d7397af2805a25d73965775f29803f4a7659797c8529a4c05351dc51810"
TWO = "2e7c7bc34f52c914fb01ae37d7dbb779ab6f07441c1942cc946c520f7d60c464"


def tool(directory: Path, body: str, interpreter: str = "/bin/sh") -> Path:
    """Write an executable script `tool` with `body`, run by `interpreter`, into
    `directory`."""
    directory.mkdir(exist_ok=True)
    script = directory / "tool"
    script.write_text(f"#!{interpreter}\n{body}\n")
    script.chmod(0o755)
    return script


@pytest.mark.parametrize(
    ("first", "version", "sha256"), [("a", "1.0", ONE), ("b", "2.0", TWO)]
)
def test_first_tool_on_path_identified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: str,
    version: str,
    sha256: str,
) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    tool(a, "echo tool 1.0")
    tool(b, "echo tool 2.0")
    order = f"{a}:{b}" if first == "a" else f"{b}:{a}"
    monkeypatch.setenv("PATH", order)
    monkeypatch.setattr(platform, "libc_ver", lambda: ("glibc", "2.34"))

    found = node_tools({"tool": "tool"})

    assert found.tools[0].model_dump(exclude={"fs_type"}) == {
        "name": "tool",
        "path": f"{tmp_path / first}/tool",
        "real": f"{tmp_path / first}/tool",
        "version": f"tool {version}",
        "sha256": sha256,
        "error": None,
    }
    assert (found.tool_path, found.libc) == (order, "glibc 2.34")


def test_unnamed_libc_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """A C library Python cannot name, as on musl or macOS, is recorded as None."""
    monkeypatch.setattr(platform, "libc_ver", lambda: ("", ""))
    assert node_tools({"nope": "prism-no-such-tool"}).libc is None


@pytest.mark.parametrize(
    ("name", "params", "tools"),
    [
        ("workflow.git_clone", {}, {"git": "git"}),
        ("swarm.checkout", {}, {"git": "git"}),
        ("agent.session", {"start_method": "git_worktree"}, {"git": "git"}),
        ("agent.session", {"start_method": "copy"}, {}),
        (
            "workflow.python_import",
            {"python": "/opt/py/bin/python3"},
            {"python": "/opt/py/bin/python3"},
        ),
        ("workflow.conda", {"spec": "/specs/env.txt"}, {"conda": "conda"}),
        ("fio.job", {}, {"fio": "fio"}),
        (
            "agent.tools",
            {},
            {
                "sh": "/bin/sh",
                "git": "git",
                "python3": "python3",
                "grep": "grep",
                "sed": "sed",
                "find": "find",
                "cat": "cat",
                "head": "head",
                "ls": "ls",
                "true": "true",
                "rm": "rm",
            },
        ),
        ("metadata.create", {}, {}),
    ],
)
def test_params_name_the_tools_they_run(
    name: str, params: dict[str, str], tools: dict[str, str]
) -> None:
    assert load_scenario(name).Params(**params).tools() == tools


def test_missing_tool_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/nonexistent")
    assert node_tools({"nope": "prism-no-such-tool"}).tools == [
        ToolIdentity(name="nope", error="not found on PATH")
    ]


def test_no_tools_no_facts() -> None:
    assert node_tools({}) == ([], None, None, None)


def test_version_probe_is_hermetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The probe gets the clean environment, not the caller's startup files."""
    script = tool(
        tmp_path,
        'echo "$HOME $LC_ALL $TZ ${BASH_ENV-unset} ${ENV-unset} $PYTHONNOUSERSITE"',
    )
    monkeypatch.setenv("BASH_ENV", str(tmp_path / "rc"))
    monkeypatch.setenv("ENV", str(tmp_path / "rc"))

    [found] = node_tools({"tool": str(script)}).tools

    assert found.version == "/dev/null C UTC unset unset 1"


@pytest.mark.parametrize(
    ("body", "version"),
    [
        ("echo tool 3.1 >&2", "tool 3.1"),
        ("echo warning >&2; echo tool 3.2", "tool 3.2"),
        ("exit 0", None),
    ],
)
def test_version_line(tmp_path: Path, body: str, version: str | None) -> None:
    """A tool that prints its version only on stderr, as some do, still has one, a
    line on stdout wins over a warning on stderr, and a tool that prints nothing has
    none."""
    script = tool(tmp_path, body)

    [found] = node_tools({"tool": str(script)}).tools

    assert (found.version, found.error) == (version, None)


@pytest.mark.parametrize(
    ("interpreter", "body", "error"),
    [
        ("/bin/sh", "echo bad >&2; exit 129", "version: exit 129: bad"),
        ("/bin/sh", "exit 3", "version: exit 3"),
        ("/bin/sh", "exec sleep 5", "version: no exit in 0.2 s"),
        (
            "/nonexistent/interp",
            "",
            "version: [Errno 2] No such file or directory: '{script}'",
        ),
    ],
)
def test_version_failure_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interpreter: str,
    body: str,
    error: str,
) -> None:
    """A probe that fails, hangs, or cannot start, such as a script whose interpreter
    is missing, records why and keeps the path and hash."""
    monkeypatch.setattr(prism_bench.toolchain, "_VERSION_TIMEOUT_S", 0.2)
    script = tool(tmp_path, body, interpreter)

    [found] = node_tools({"tool": str(script)}).tools

    assert (found.path, found.sha256 is not None) == (str(script), True)
    assert (found.version, found.error) == (None, error.format(script=script))


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_unreadable_tool_recorded(tmp_path: Path) -> None:
    """An execute-only binary is found on PATH but cannot be hashed."""
    script = tool(tmp_path, "echo tool 1.0")
    script.chmod(0o311)

    [found] = node_tools({"tool": str(script)}).tools

    assert (found.path, found.sha256) == (str(script), None)
    assert found.error is not None
    assert found.error.startswith(f"sha256: [Errno 13] Permission denied: '{script}'")


def test_digest_unknown_only_while_probe_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A version probe that gives no exit in time leaves the digest unknown, and
    the same tools give one digest again once it answers. A tool that rejects
    --version and a tool missing from PATH keep the digest."""
    monkeypatch.setattr(prism_bench.toolchain, "_VERSION_TIMEOUT_S", 0.2)
    monkeypatch.setenv("PATH", str(tmp_path))
    flag = tmp_path / "wait"
    script = tool(
        tmp_path,
        f"if [ -f {shlex.quote(str(flag))} ]; then exec /bin/sleep 5; fi\n"
        "echo tool 1.0",
    )
    rejects = tool(tmp_path / "rejects", "exit 2")
    tools = {"tool": str(script), "rejects": str(rejects), "missing": "missing"}

    first = node_tools(tools)
    flag.touch()
    second = node_tools(tools)
    flag.unlink()
    third = node_tools(tools)

    assert first.tools_digest is not None
    assert re.fullmatch("[0-9a-f]{16}", first.tools_digest)
    assert third.tools_digest == first.tools_digest
    assert [(t.name, t.error) for t in second.tools] == [
        ("missing", "not found on PATH"),
        ("rejects", "version: exit 2"),
        ("tool", "version: no exit in 0.2 s"),
    ]
    assert second.tools_digest is None


@pytest.mark.parametrize(
    ("interpreter", "body", "mode", "control"),
    [
        pytest.param("/bin/sh", 'kill -9 "$$"', 0o755, "exit 3", id="signal"),
        pytest.param("/nonexistent/interp", "", 0o755, "exit 0", id="cannot-start"),
        pytest.param("/bin/sh", "exit 127", 0o755, "exit 2", id="exit-127"),
        pytest.param("/bin/sh", "exit 126", 0o755, "exit 2", id="exit-126"),
        pytest.param(
            "/bin/sh",
            "echo tool 1.0",
            0o311,
            None,
            marks=pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file"),
            id="unreadable",
        ),
    ],
)
def test_digest_requires_identification_of_found_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interpreter: str,
    body: str,
    mode: int,
    control: str | None,
) -> None:
    """A found tool that dies by a signal, cannot start, exits with 126 or 127,
    or cannot be read leaves the digest unknown, where a tool that exits with
    another nonzero code, prints nothing, or is missing keeps one."""
    monkeypatch.setenv("PATH", str(tmp_path))
    script = tool(tmp_path, body, interpreter)
    script.chmod(mode)
    known = "missing" if control is None else str(tool(tmp_path / "known", control))

    digest = node_tools({"tool": known}).tools_digest
    assert digest is not None
    assert re.fullmatch("[0-9a-f]{16}", digest)
    assert node_tools({"tool": str(script)}).tools_digest is None


@pytest.mark.parametrize(("written", "fs_type"), [(True, "nfs4"), (False, None)])
def test_fs_type_of_the_mount_holding_the_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, written: bool, fs_type: str | None
) -> None:
    """The mount comes from mountinfo, and a node without one leaves it None."""
    script = tool(tmp_path, "echo tool 1.0")
    mountinfo = tmp_path / "mountinfo"
    if written:
        mountinfo.write_text(
            f"{_mount_id(str(script))} 1 0:52 / / rw,noatime - nfs4 10.1.0.7:/export rw\n"
        )
    monkeypatch.setattr(prism_bench.toolchain, "MOUNTINFO", str(mountinfo))

    [found] = node_tools({"tool": str(script)}).tools

    assert (found.fs_type, found.version) == (fs_type, "tool 1.0")


GIT_A = ToolIdentity(name="git", sha256="a" * 64, version="git version 2.43.0")
SH = ToolIdentity(name="sh", sha256="b" * 64)


@pytest.mark.parametrize(
    ("tools", "digest"),
    [
        ([GIT_A, SH], "01ed0d7e8dd04a61"),
        (
            [SH, GIT_A.model_copy(update={"path": "/opt/git/bin/git"})],
            "01ed0d7e8dd04a61",
        ),
        (
            [
                ToolIdentity(name="git", sha256="c" * 64, version="git version 2.39.3"),
                SH,
            ],
            "96d8cc26d8ce1593",
        ),
    ],
)
def test_tools_digest_known_answers(tools: list[ToolIdentity], digest: str) -> None:
    """The digest hashes names, hashes, and versions, in any order, not paths."""
    assert tools_digest(tools, "glibc 2.34") == digest


def test_child_env_literal(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        monkeypatch.delenv(name)
    for name, value in {
        "PATH": "/x",
        "HOME": "/scratch/alice",
        "BASH_ENV": "/scratch/alice/.bashrc",
        "BASH_FUNC_which%%": "() { echo f; }",
        "LD_LIBRARY_PATH": "/m/lib",
        "LD_PRELOAD": "/s.so",
        "PRISM_NC_MODE": "stale",
        "PYTHONPATH": "/p",
    }.items():
        monkeypatch.setenv(name, value)

    assert child_env(path="/usr/bin:/bin", home="/t/home", seed=42) == {
        "LD_LIBRARY_PATH": "/m/lib",
        "LD_PRELOAD": "/s.so",
        "PRISM_NC_MODE": "stale",
        "PATH": "/usr/bin:/bin",
        "HOME": "/t/home",
        "LC_ALL": "C",
        "TZ": "UTC",
        "PYTHONHASHSEED": "42",
        "PYTHONNOUSERSITE": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "maintenance.auto",
        "GIT_CONFIG_VALUE_0": "false",
        "GIT_CONFIG_KEY_1": "gc.auto",
        "GIT_CONFIG_VALUE_1": "0",
    }
    assert child_env(path="/x", home="/h", seed=2**32 + 5)["PYTHONHASHSEED"] == "5"
