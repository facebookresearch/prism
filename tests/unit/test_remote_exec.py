# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`run_step` through a real `sh`: the framed lines it returns, and the exit code,
kind, and details of each way a step fails, from an unreachable host to a setup
line, a timeout, and a byte cap, and the access command stopped on Ctrl-C,
SIGTERM, or a pipe thread that fails to start."""

import contextlib
import os
import queue
import shlex
import signal
import subprocess
import sys
import threading
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any, NamedTuple
from unittest.mock import ANY

import pytest
from support.fds import held
from support.ranks import HANG_S
from support.signals import default_stops

from prism_bench.errors import PrismError, ScenarioError
from prism_bench.remote import exec as remote_exec
from prism_bench.remote.exec import Access, StepCut, StepTimeout, run_step
from prism_bench.sites.profile import CommandAccess, LocalAccess, SshAccess

MODELS: dict[str, type[Access]] = {
    "local": LocalAccess,
    "command": CommandAccess,
    "ssh": SshAccess,
}
BANNER = ["sh", "-c", 'echo BANNER; exec "$@"', "wrap"]
HOST_KEY = ["sh", "-c", "echo 'Host key verification failed.' >&2; exit 255", "hk"]


def flaky(line: str, rc: int) -> list[str]:
    """Return an exec that appends one line to the counter file $0 per call. The
    first call prints `line` on stderr and exits `rc`, and later calls run `sh -s`."""
    return [
        "sh",
        "-c",
        (
            'echo call >> "$0"; if [ ! -e "$0.seen" ]; then : > "$0.seen"; '
            f'echo {shlex.quote(line)} >&2; exit {rc}; fi; exec "$@"'
        ),
        "{tmp}/counter",
    ]


# A slow ssh banner exchange.
FLAKY = flaky("Connection timed out during banner exchange", 255)


def framed(*body: str) -> str:
    """Return a script that prints the sentinels around `body`."""
    return "\n".join(["echo '@@prism@@ begin'", *body, "echo '@@prism@@ end 0'", ""])


def stderr_exit(line: str) -> list[str]:
    """Return an exec that prints `line` on stderr and exits 255, as ssh does when it
    cannot connect."""
    return ["sh", "-c", f"echo {shlex.quote(line)} >&2; exit 255", "ssh"]


def make_access(doc: dict[str, Any], tmp_path: Path) -> Access:
    """Build the access model of `doc`, with `{tmp}` in its exec replaced."""
    if "exec" in doc:
        doc = {**doc, "exec": [arg.format(tmp=tmp_path) for arg in doc["exec"]]}
    return MODELS[doc["via"]].model_validate(doc)


def check_no_pwned(access: Access, tmp_path: Path) -> None:
    assert not (tmp_path / "pwned").exists()


def check_group_killed(access: Access, tmp_path: Path) -> None:
    pid = int((tmp_path / "pid").read_text())
    deadline = time.monotonic() + HANG_S
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    pytest.fail(f"pid {pid} outlived the killed step")


def check_counter(tmp_path: Path, calls: int) -> None:
    assert len((tmp_path / "counter").read_text().splitlines()) == calls


def check_retry_once(access: Access, tmp_path: Path) -> None:
    check_counter(tmp_path, 2)
    for name in ("counter", "counter.seen"):
        (tmp_path / name).unlink()
    with pytest.raises(PrismError) as info:
        run_step(access, "submit", framed("echo x"), [], 30)
    assert info.value.kind.exit_code == 3
    check_counter(tmp_path, 1)


class Case(NamedTuple):
    access: dict[str, Any]
    script: str
    expected: list[str] | tuple[int, str, list[dict[str, Any]]]
    args: tuple[str, ...] = ()
    timeout_s: float = 30
    check: Callable[[Access, Path], None] | None = None


LOCAL = {"via": "local"}
FRAMING = {
    "banner": Case(
        {"via": "command", "exec": BANNER}, "echo noise\n" + framed("echo x"), ["x"]
    ),
    "hostile-args": Case(
        LOCAL,
        framed("printf '%s\\n' \"$@\""),
        ["a b", "$(touch pwned)", "'"],
        args=("a b", "$(touch pwned)", "'"),
        check=check_no_pwned,
    ),
    "error-sentinel": Case(
        LOCAL,
        framed("echo '@@prism@@ error workdir not empty'"),
        (4, "io_error", [{"loc": "remote.t", "msg": "workdir not empty"}]),
    ),
    "wrapper-no-deps": Case(
        LOCAL,
        framed(
            "echo '@@prism@@ error prism: no deps for cp311-aarch64-glibc; "
            "add it to install.platforms'"
        ),
        (
            3,
            "missing_dependency",
            [
                {
                    "loc": "install.platforms",
                    "msg": "prism: no deps for cp311-aarch64-glibc; "
                    "add it to install.platforms",
                }
            ],
        ),
    ),
    "unreachable": Case(
        {
            "via": "command",
            "exec": stderr_exit("ssh: connect to host x port 22: Connection refused"),
        },
        framed("echo x"),
        (
            3,
            "missing_dependency",
            [
                {
                    "loc": "access",
                    "msg": "ssh: connect to host x port 22: Connection refused",
                }
            ],
        ),
    ),
    "sandbox-eperm": Case(
        {"via": "command", "exec": stderr_exit("socket: Operation not permitted")},
        framed("echo x"),
        (
            3,
            "missing_dependency",
            [{"loc": "access", "msg": remote_exec.SANDBOX_MSG}],
        ),
    ),
    "no-end": Case(
        LOCAL,
        "echo '@@prism@@ begin'\necho x\n",
        (4, "io_error", [{"loc": "remote.t", "msg": "script ended early"}]),
    ),
    "timeout": Case(
        LOCAL,
        "sleep 30 & echo $! > pid; wait\n",
        (4, "io_error", [{"loc": "remote.t", "msg": "timed out after 1.0 s"}]),
        timeout_s=1.0,
        check=check_group_killed,
    ),
    "stdout-held": Case(
        LOCAL,
        framed("echo x") + "sleep 30 & echo $! > pid\n",
        (4, "io_error", [{"loc": "remote.t", "msg": "timed out after 1.0 s"}]),
        timeout_s=1.0,
        check=check_group_killed,
    ),
    "setup-fail": Case(
        {"via": "local", "setup": ["true # c", "false"]},
        framed("echo x"),
        (3, "missing_dependency", [{"loc": "access.setup", "msg": "(no stderr)"}]),
    ),
    "setup-stdin": Case(
        {"via": "local", "setup": ["cat >/dev/null"]}, framed("echo x"), ["x"]
    ),
    "setup-parse": Case(
        {"via": "local", "setup": ["if true"]},
        framed("echo x"),
        (3, "missing_dependency", [{"loc": "access.setup", "msg": ANY}]),
    ),
    "host-key": Case(
        {"via": "command", "exec": HOST_KEY},
        framed("echo x"),
        (
            3,
            "missing_dependency",
            [
                {
                    "loc": "access",
                    "msg": "ssh cannot verify the host key; check and accept it by "
                    "running this once in your own terminal, then rerun: "
                    + shlex.join([*HOST_KEY, "true"]),
                },
                {"loc": "access", "msg": "Host key verification failed."},
            ],
        ),
    ),
    "key-refused": Case(
        {
            "via": "command",
            "exec": stderr_exit("alice@h: Permission denied (publickey)."),
        },
        framed("echo x"),
        (
            3,
            "missing_dependency",
            [
                {"loc": "access", "msg": remote_exec.KEY_REFUSED_MSG},
                {"loc": "access", "msg": "alice@h: Permission denied (publickey)."},
            ],
        ),
    ),
    "retry-timeout": Case(
        {"via": "command", "exec": FLAKY},
        framed("echo x"),
        ["x"],
        check=check_retry_once,
    ),
}

EDGES = {
    # One setup line prints, one clobbers the args, and one exports: the output stays
    # off the framed stdout, the args survive, and the export reaches the script.
    "setup-scope": Case(
        {
            "via": "local",
            "setup": ["echo noise", "set -- clobbered", "export PRISM_X=1"],
        },
        framed('printf \'%s\\n\' "$PRISM_X" "$@"'),
        ["1", "a"],
        args=("a",),
    ),
    "setup-stderr": Case(
        {"via": "local", "setup": ["echo nope; false"]},
        framed("echo x"),
        (3, "missing_dependency", [{"loc": "access.setup", "msg": "nope"}]),
    ),
    "needs-python": Case(
        LOCAL,
        framed("echo '@@prism@@ error prism: needs Python 3.10 or newer'"),
        (
            3,
            "missing_dependency",
            [{"loc": "install.python", "msg": "prism: needs Python 3.10 or newer"}],
        ),
    ),
    "end-rc": Case(
        LOCAL,
        "echo '@@prism@@ begin'\necho '@@prism@@ end 2'\n",
        (4, "io_error", [{"loc": "remote.t", "msg": "script ended with rc 2"}]),
    ),
    "no-begin": Case(
        LOCAL,
        "echo x\n",
        (4, "io_error", [{"loc": "remote.t", "msg": "script ended early"}]),
    ),
    "max-bytes": Case(
        LOCAL,
        framed("while :; do echo yyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy; done"),
        (4, "io_error", [{"loc": "remote.t", "msg": "output exceeds 4096 bytes"}]),
    ),
    "no-exec": Case(
        {"via": "command", "exec": ["{tmp}/no-such-exec"]},
        framed("echo x"),
        (3, "missing_dependency", [{"loc": "access", "msg": ANY}]),
    ),
    "no-retry-refused": Case(
        {"via": "command", "exec": flaky("Connection refused", 255)},
        framed("echo x"),
        (3, "missing_dependency", [{"loc": "access", "msg": "Connection refused"}]),
        check=lambda access, tmp_path: check_counter(tmp_path, 1),
    ),
    "no-retry-rc": Case(
        {"via": "command", "exec": flaky("Connection timed out", 1)},
        framed("echo x"),
        (3, "missing_dependency", [{"loc": "access", "msg": "Connection timed out"}]),
        check=lambda access, tmp_path: check_counter(tmp_path, 1),
    ),
    "setup-tail": Case(
        {
            "via": "local",
            "setup": [
                'i=0; while [ "$i" -lt 25 ]; do i=$((i + 1)); echo "l$i"; done; false'
            ],
        },
        framed("echo x"),
        (
            3,
            "missing_dependency",
            [{"loc": "access.setup", "msg": "\n".join(f"l{i}" for i in range(6, 26))}],
        ),
    ),
    "retry-window": Case(
        {"via": "command", "exec": FLAKY},
        framed("echo x"),
        (3, "missing_dependency", [{"loc": "access", "msg": ANY}]),
        timeout_s=10,
        check=lambda access, tmp_path: check_counter(tmp_path, 1),
    ),
    "retry-once": Case(
        {
            "via": "command",
            "exec": [
                "sh",
                "-c",
                'echo call >> "$0"; echo "Connection timed out" >&2; exit 255',
                "{tmp}/counter",
            ],
        },
        framed("echo x"),
        (3, "missing_dependency", [{"loc": "access", "msg": "Connection timed out"}]),
        check=lambda access, tmp_path: check_counter(tmp_path, 2),
    ),
}


def run_case(case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(remote_exec, "RETRY_DELAY_S", 0)
    access = make_access(case.access, tmp_path)
    start = time.monotonic()
    if isinstance(case.expected, list):
        result = run_step(
            access, "t", case.script, list(case.args), case.timeout_s, 4096
        )
        assert result.lines == case.expected
    else:
        with pytest.raises(PrismError) as info:
            run_step(access, "t", case.script, list(case.args), case.timeout_s, 4096)
        err = info.value
        assert (err.kind.exit_code, err.kind.value, err.details) == case.expected
    # A step that missed its kill would wait out its script's 30 s sleep or the
    # 30 s default timeout, as a max-bytes step blocked on a full pipe would.
    assert time.monotonic() - start < 10
    if case.check is not None:
        case.check(access, tmp_path)


@pytest.mark.parametrize("case", FRAMING.values(), ids=FRAMING.keys())
def test_framing(case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each framing rule and stderr hint through a real `sh`."""
    run_case(case, tmp_path, monkeypatch)


@pytest.mark.parametrize("case", EDGES.values(), ids=EDGES.keys())
def test_step_edges(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setup block's scope and stderr tail, the other framed failures, the byte
    cap, a missing access command, the three failures that must not retry, and the
    retry's single rerun."""
    run_case(case, tmp_path, monkeypatch)


def test_retry_keeps_first_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retried step runs against the deadline of its first call, not a fresh
    `timeout_s`."""
    deadlines: list[float] = []
    real_run = remote_exec.run_child

    def recording_run(
        argv: list[str],
        body: bytes,
        deadline: float,
        max_bytes: int,
        on_out: Callable[[bytes], None] | None = None,
        more: queue.SimpleQueue[bytes | None] | None = None,
        killing: threading.Event | None = None,
    ) -> remote_exec.Child:
        deadlines.append(deadline)
        return real_run(argv, body, deadline, max_bytes, on_out, more, killing)

    monkeypatch.setattr(remote_exec, "run_child", recording_run)
    monkeypatch.setattr(remote_exec, "RETRY_DELAY_S", 0)
    access = make_access({"via": "command", "exec": FLAKY}, tmp_path)
    assert run_step(access, "t", framed("echo x"), [], 30).lines == ["x"]
    assert len(deadlines) == 2
    assert deadlines[1] == deadlines[0]


@pytest.mark.parametrize(("rc", "cut"), [(255, True), (0, False)])
def test_cut_after_begin(rc: int, cut: bool) -> None:
    """A shell that ends after `begin` with no `end` raises `StepCut` when its rc
    is nonzero, as a dropped connection or `set -e` leaves it, and plain
    `io_error` when it exits 0. Both name `script ended early`."""
    with pytest.raises(PrismError) as info:
        run_step(
            LocalAccess(via="local"),
            "t",
            f"echo '@@prism@@ begin'\nexit {rc}\n",
            [],
            10,
        )
    assert isinstance(info.value, StepCut) is cut
    assert info.value.details == [{"loc": "remote.t", "msg": "script ended early"}]


def test_timeout_keeps_whole_lines() -> None:
    """A step killed at its timeout raises `StepTimeout`, and `on_line` got only
    the payload lines it ended with a newline, so a line the kill cut short never
    reads as a handle."""
    script = framed(
        "echo 'submitted a 1 1001'", "printf 'submitted b 1 10'", "sleep 30"
    )
    got: list[bytes] = []
    with pytest.raises(StepTimeout) as info:
        run_step(
            LocalAccess(via="local"), "submit", script, [], 1.0, on_line=got.append
        )
    assert (info.value.details, got) == (
        [{"loc": "remote.submit", "msg": "timed out after 1.0 s"}],
        [b"submitted a 1 1001"],
    )


def test_on_line_gets_each_payload_line_while_the_step_runs(tmp_path: Path) -> None:
    """With `on_line`, run_step passes each payload line while the step still
    runs: the step waits after its first line until `on_line` has seen it, then
    prints a second. The line before `begin` and the framing lines never reach
    `on_line`."""
    seen, got = tmp_path / "seen", []

    def on_line(line: bytes) -> None:
        got.append(line)
        seen.touch()

    script = "echo banner\n" + framed(
        "echo 'claim a 1'",
        f'until [ -e "{seen}" ]; do sleep 0.01; done',
        "echo 'claim b 1'",
    )
    lines = run_step(LocalAccess(via="local"), "t", script, [], 10, on_line=on_line)
    assert (got, lines.lines) == (
        [b"claim a 1", b"claim b 1"],
        ["claim a 1", "claim b 1"],
    )


@pytest.mark.parametrize(
    ("script", "lines"),
    [
        pytest.param(
            framed(
                r"printf 'claim a\nclaim b\r'",
                "sleep 0.3",
                r"printf '\nclaim c\rclaim d\n'",
            ),
            ["claim a", "claim b", "claim c", "claim d"],
            id="crlf-across-reads",
        ),
        pytest.param(
            framed(r"printf 'claim a\r'", "sleep 0.3", r"printf 'claim b\n'"),
            ["claim a", "claim b"],
            id="lone-cr-ends-a-read",
        ),
    ],
)
def test_on_line_splits_lines_as_splitlines_does_across_reads(
    script: str, lines: list[str]
) -> None:
    """The live payload and framed result split lines alike when CRLF spans
    two reads or a lone CR ends a line, also a lone CR that ends one read
    before the next read's line."""
    got: list[bytes] = []
    result = run_step(LocalAccess(via="local"), "t", script, [], 10, on_line=got.append)
    assert (got, result.lines) == ([line.encode() for line in lines], lines)


def test_a_step_reads_each_released_line_only_after_release_returns(
    tmp_path: Path,
) -> None:
    """With `release`, the step reads the line `next` after each `@@prism@@
    ready` line for which `release` returns True, and `stop` after the first
    False, each only once `release` has returned: the step finds the file that
    `release` created before it returned, and `on_line` has seen every line
    before each ready line by then. The ready lines reach neither `on_line` nor
    the result."""
    got: list[bytes] = []
    seen: list[list[bytes]] = []

    def release() -> bool:
        seen.append(list(got))
        (tmp_path / f"released{len(seen)}").touch()
        return len(seen) < 3

    script = "\n".join(
        [
            "main() {",
            "  echo '@@prism@@ begin'",
            "  K=0",
            "  echo '@@prism@@ ready'",
            '  while read -r line && [ "$line" = next ]; do',
            "    K=$((K + 1))",
            (
                f'    if [ -e "{tmp_path}/released$K" ]; then echo "job $K"; '
                'else echo "early $K"; fi'
            ),
            "    echo '@@prism@@ ready'",
            "  done",
            '  echo "last $line"',
            "  echo '@@prism@@ end 0'",
            "}",
            "main",
            "",
        ]
    )
    result = run_step(
        LocalAccess(via="local"),
        "t",
        script,
        [],
        10,
        on_line=got.append,
        release=release,
    )
    assert (result.lines, got, seen) == (
        ["job 1", "job 2", "last stop"],
        [b"job 1", b"job 2", b"last stop"],
        [[], [b"job 1"], [b"job 1", b"job 2"]],
    )


def test_a_full_stdin_never_stops_the_reading_of_stdout() -> None:
    """An access command that never reads its stdin, which the 1 MiB script
    fills, prints a ready line and then 256 KiB, past the pipe buffer. The part
    that `release` picks waits for the thread that writes stdin, which is still
    blocked in the script, so the thread that reads stdout reads on, and the
    step returns its lines. The command exits without reading the part, which
    is dropped."""
    relay = (
        "printf '@@prism@@ begin\\n@@prism@@ ready\\n'; "
        "head -c 262144 /dev/zero | tr '\\000' x; echo; echo '@@prism@@ end 0'"
    )
    access = CommandAccess(via="command", exec=["sh", "-c", relay, "relay"])
    start = time.monotonic()
    result = run_step(access, "t", "#" * 2**20 + "\n", [], 5, release=lambda: True)
    assert (result.lines, time.monotonic() - start < 5) == (["x" * 262144], True)


def test_stdin_closes_when_the_step_ends_before_its_finish_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An access command that reads its stdin up to the first `next` line and then
    ends the step, with no `stop` line from `release`: the thread that writes
    stdin, which waits for the next part, closes the step's stdin within 1 s of
    the step's return."""
    relay = (
        "printf '@@prism@@ begin\\n@@prism@@ ready\\n'; "
        "while read -r x; do case $x in next) break ;; esac; done; "
        "echo '@@prism@@ end 0'"
    )
    real_feed = remote_exec._feed
    fed: list[IO[bytes]] = []
    done = threading.Event()

    def feed(
        pipe: IO[bytes], body: bytes, more: queue.SimpleQueue[bytes | None] | None
    ) -> None:
        real_feed(pipe, body, more)
        fed.append(pipe)
        done.set()

    monkeypatch.setattr(remote_exec, "_feed", feed)
    access = CommandAccess(via="command", exec=["sh", "-c", relay, "relay"])
    assert run_step(access, "t", "true\n", [], 10, release=lambda: True).lines == []
    assert (done.wait(1), [pipe.closed for pipe in fed]) == (True, [True])


@pytest.mark.skipif(
    not os.path.isdir("/proc/self/fd"), reason="reads descriptors in /proc/self/fd"
)
@pytest.mark.parametrize(
    "nth", [pytest.param(1, id="feeder"), pytest.param(2, id="stdout-reader")]
)
def test_failed_thread_start_kills_access(
    nth: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `Thread.start` that fails, the stdin feeder's or the stdout reader's,
    reaches the caller after the access command's group is killed and reaped.
    No descriptor that the call opened stays open, and one that something else
    closes during the call does not count."""
    real_start, real_spawn = threading.Thread.start, remote_exec._spawn
    error = RuntimeError("can't start new thread")
    calls: list[threading.Thread] = []
    spawned: list[subprocess.Popen[bytes]] = []

    def fail_nth(thread: threading.Thread) -> None:
        calls.append(thread)
        if len(calls) == nth:
            raise error
        real_start(thread)

    def spawn(argv: list[str]) -> subprocess.Popen[bytes]:
        spawned.append(real_spawn(argv))
        return spawned[-1]

    monkeypatch.setattr(threading.Thread, "start", fail_nth)
    monkeypatch.setattr(remote_exec, "_spawn", spawn)
    before = held()
    try:
        with pytest.raises(RuntimeError) as raised:
            run_step(LocalAccess(via="local"), "t", "sleep 7\n", [], 30)
        deadline = time.monotonic() + HANG_S
        while (left := held() - before) and time.monotonic() < deadline:
            time.sleep(0.01)
        observed = (raised.value is error, len(calls), spawned[0].poll(), left)
        assert observed == (True, nth, -signal.SIGKILL, set())
    finally:
        for proc in spawned:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)


FAKE_SSH = """#!/bin/sh
if [ "$1" = -G ]; then
  case "$*" in *ControlPath=*) echo 'controlpath /tmp/cm-1';; esac
  echo 'hostname h'
  exit 0
fi
echo "$PRISM_FAKE_SSH_ERR" >&2
exit 255
"""


@pytest.mark.parametrize(
    ("options", "stderr", "expected"),
    [
        pytest.param(
            ["ControlPath=/tmp/cm-%C"],
            "alice@h: Permission denied (publickey).",
            [
                (
                    "open the ssh master in your own terminal, then rerun: ssh -F "
                    "/dev/null -o ControlPath=/tmp/cm-%C -o ControlMaster=auto "
                    "-o ControlPersist=8h -fN h"
                ),
                "alice@h: Permission denied (publickey).",
            ],
            id="master",
        ),
        pytest.param(
            [],
            "alice@h: Permission denied (publickey).",
            [remote_exec.KEY_REFUSED_MSG, "alice@h: Permission denied (publickey)."],
            id="no-controlpath",
        ),
        pytest.param(
            [],
            "Host key verification failed.",
            [
                (
                    "ssh cannot verify the host key; check and accept it by running "
                    "this once in your own terminal, then rerun: ssh -F /dev/null h true"
                ),
                "Host key verification failed.",
            ],
            id="host-key",
        ),
    ],
)
def test_ssh_hints(
    options: list[str],
    stderr: str,
    expected: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `via: ssh` step that cannot connect, through a fake `ssh` on PATH: the master
    command leads when `ssh -G` prints a ControlPath and replaces the refused-key
    hint, and the host key hint is ssh without `BatchMode`."""
    fake = tmp_path / "ssh"
    fake.write_text(FAKE_SSH)
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PRISM_FAKE_SSH_ERR", stderr)
    access = SshAccess(via="ssh", host="h", config="/dev/null", options=options)
    with pytest.raises(PrismError) as info:
        run_step(access, "t", framed("echo x"), [], 30)
    assert info.value.kind.value == "missing_dependency"
    assert info.value.details == [{"loc": "access", "msg": msg} for msg in expected]


@pytest.mark.parametrize(
    ("sig", "code"),
    [
        pytest.param(signal.SIGINT, 130, id="INT"),
        pytest.param(signal.SIGTERM, -15, id="TERM"),
    ],
)
def test_interrupt_stops_access(sig: signal.Signals, code: int, tmp_path: Path) -> None:
    """Ctrl-C or SIGTERM to `prism remote probe` kills the access command's own
    process group before the CLI exits, 130 or by the signal."""
    wrapper = tmp_path / "access"
    wrapper.write_text(f"#!/bin/sh\necho $$ > {tmp_path}/pid\nexec sleep 600\n")
    wrapper.chmod(0o755)
    cli = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "prism_bench",
            "remote",
            "probe",
            "--exec",
            str(wrapper),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=default_stops,  # noqa: PLW1509, the hook takes no lock
    )
    pidfile = tmp_path / "pid"
    try:
        deadline = time.monotonic() + HANG_S
        while not pidfile.exists() or not pidfile.read_text():
            assert time.monotonic() < deadline
            time.sleep(0.02)
        access = int(pidfile.read_text())
        cli.send_signal(sig)
        assert cli.wait(timeout=HANG_S) == code
        # The killed group is reaped asynchronously, so poll rather than check once.
        deadline = time.monotonic() + HANG_S
        with pytest.raises(ProcessLookupError):
            while time.monotonic() < deadline:
                os.kill(access, 0)
                time.sleep(0.02)
    finally:
        cli.kill()
        cli.wait()
        if pidfile.exists():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(int(pidfile.read_text()), signal.SIGKILL)


def test_run_step_keeps_no_copy_of_the_lines_on_line_takes() -> None:
    """The step keeps no line the callback takes, base64 or not, and uses less
    than 4 MiB of traced memory while it reads the stream."""
    # macOS base64 does not wrap its output, so fold gives every platform the
    # 76-column lines of GNU base64.
    script = framed(
        "echo 'keep 1'",
        "echo 'taken: not base64'",
        "head -c 9000000 /dev/zero | base64 | fold -w 76",
        "echo 'keep 2'",
    )

    def take(line: bytes) -> bool:
        return not line.startswith(b"keep")

    tracemalloc.start()
    try:
        result = run_step(
            LocalAccess(via="local"),
            "t",
            script,
            [],
            30,
            on_line=take,
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 4 * 2**20
    assert result.raw_lines == [b"keep 1", b"keep 2"]


def test_run_step_with_on_line_still_stops_output_past_max_bytes() -> None:
    """The stdout byte cap includes bytes from lines the callback takes."""
    with pytest.raises(ScenarioError) as error:
        run_step(
            LocalAccess(via="local"),
            "t",
            framed("head -c 2000000 /dev/zero | base64"),
            [],
            30,
            max_bytes=2**20,
            on_line=lambda line: True,
        )
    assert error.value.details == [
        {"loc": "remote.t", "msg": "output exceeds 1048576 bytes"}
    ]


def test_on_line_step_reads_a_last_line_that_a_lone_cr_ends() -> None:
    """A lone CR at the end of stdout terminates the frame's closing line."""
    access = CommandAccess(
        via="command", exec=["sh", "-c", '"$@" | tr "\\n" "\\r"', "filter"]
    )
    got: list[bytes] = []
    script = framed("echo 'claim a'", "echo 'claim b'")
    result = run_step(access, "t", script, [], 10, on_line=got.append)
    assert (got, result.lines) == ([b"claim a", b"claim b"], ["claim a", "claim b"])
