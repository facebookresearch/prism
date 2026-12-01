# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`run_step`, the only place PRISM starts a process through a site's access argv. It
sends a POSIX sh step, such as one `read_script` returns, on stdin and turns the
framed stdout into payload lines, or the way the step failed into a `PrismError`.
`run_child` runs one argv under a deadline, for steps and for a site's CPU
policy collector."""

from __future__ import annotations

import contextlib
import os
import queue
import shlex
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import resources
from typing import IO, Literal, NamedTuple

from prism_bench.command import run_bounded
from prism_bench.errors import EnvUnsupportedError, ErrorKind, ScenarioError
from prism_bench.sites.profile import CommandAccess, LocalAccess, SshAccess
from prism_bench.source import read_shipped
from prism_bench.stops import held_stops

Access = SshAccess | LocalAccess | CommandAccess

SHELL = "@@prism@@ shell"
BEGIN = "@@prism@@ begin"
END = "@@prism@@ end "
ERROR = "@@prism@@ error "
READY = "@@prism@@ ready"
# The two lines `run_step` sends a step after its `READY` line, fixed text that
# the step reads as data, as submit.sh does.
NEXT = b"next\n"
FINISH = b"stop\n"

SANDBOX_MSG = (
    "the agent sandbox blocked the access command; run prism remote outside the sandbox"
)
KEY_REFUSED_MSG = (
    "the server refused the key; if the site issues short-lived keys, renew yours, "
    "then rerun"
)

# Each row maps a substring of the access command's stderr to the
# msg shown ahead of that stderr, or in place of it for the sandbox row.
STDERR_HINTS: dict[str, Callable[[Access], str]] = {
    "Operation not permitted": lambda _: SANDBOX_MSG,
    "Host key verification failed": lambda access: (
        "ssh cannot verify the host key; check and accept it by running this once in "
        "your own terminal, then rerun: "
        + (
            access.host_key_command()
            if isinstance(access, SshAccess)
            else shlex.join([*access.argv(), "true"])
        )
    ),
    "Permission denied (": lambda _: KEY_REFUSED_MSG,
}

# A framed error msg with one of these prefixes is the cluster lacking something the
# site names, so it is exit 3 at that site key instead of exit 4 at the step.
_SITE_ERRORS = {
    "access.setup failed": "access.setup",
    "prism: needs Python": "install.python",
    "prism: no deps": "install.platforms",
    "scheduler ": "scheduler",
    "the probe needs": "access",
}

# A login pod timed out twice in the ssh banner exchange before a
# retry got through.
RETRY_DELAY_S = 5
_RETRY_MIN_LEFT_S = 10
_STDERR_KEEP = 1 << 16
# A SIGKILLed child exits at once unless it is stuck in the kernel. `run_child`
# waits this long for it, then each pipe reader 1 s, so it returns at most 7 s past
# its deadline.
_REAP_S = 5.0
_JOIN_S = 1.0
SSH_G_S = 10.0
"""How long `ssh_controlpath` waits for `ssh -G`, which reads the ssh config."""


@dataclass(frozen=True)
class StepResult:
    """The payload lines a step printed between `@@prism@@ begin` and
    `@@prism@@ end 0`, less the lines that `on_line` took."""

    raw_lines: list[bytes]

    @property
    def lines(self) -> list[str]:
        """The payload as text with invalid bytes replaced, for free text only."""
        return [line.decode(errors="replace") for line in self.raw_lines]


class StepTimeout(ScenarioError):
    """A step that ran past its `timeout_s`, kind `io_error` at `remote.<step>`."""

    def __init__(self, step: str, timeout_s: float) -> None:
        super().__init__(
            ErrorKind.IO_ERROR,
            f"the remote step {step} failed",
            details=[
                {"loc": f"remote.{step}", "msg": f"timed out after {timeout_s} s"}
            ],
        )


class StepCut(ScenarioError):
    """A step whose shell printed `@@prism@@ begin`, then ended with a nonzero rc
    and no `@@prism@@ end` line, kind `io_error` at `remote.<step>` with msg
    `script ended early`. A connection that drops mid-step ends it so, as does a
    scheduler call that fails under `set -e` while the scheduler restarts, so the
    same step may get through later."""

    def __init__(self, step: str) -> None:
        super().__init__(
            ErrorKind.IO_ERROR,
            f"the remote step {step} failed",
            details=[{"loc": f"remote.{step}", "msg": "script ended early"}],
        )


class Unreachable(EnvUnsupportedError):
    """A step that never reached the remote shell, kind `missing_dependency` at
    `access`. `transient` is true when the access command's stderr matched none of
    `STDERR_HINTS`, as after a dropped connection, so the same step may get through
    later. A host key, a refused key, or a sandbox needs the user."""

    def __init__(self, details: list[dict[str, str]], *, transient: bool) -> None:
        super().__init__(
            ErrorKind.MISSING_DEPENDENCY,
            "cannot reach the cluster through the access argv",
            details=details,
        )
        self.transient = transient


def read_script(name: str) -> str:
    """Return the text of `remote/scripts/<name>`, a POSIX sh step shipped in the
    package. Raises `IoError` kind `io_error` if the read fails or the script is not
    UTF-8."""
    path = resources.files("prism_bench.remote") / "scripts" / name
    return read_shipped(path)


def run_step(
    access: Access,
    step: str,
    script: str,
    args: list[str],
    timeout_s: float,
    max_bytes: int = 16 * 2**20,
    on_line: Callable[[bytes], bool | None] | None = None,
    release: Callable[[], bool] | None = None,
) -> StepResult:
    """Run `script` through `access.argv() + ["sh", "-s"]` with `args` as its
    positional parameters, and return its framed payload lines.

    Stdin carries the `access.setup` blocks, a `set --` line of the quoted args, then
    the script, so no arg reaches a remote command line. Output before
    `@@prism@@ begin` is dropped. Raises `Unreachable`, kind `missing_dependency`
    at `access`, when the cluster is unreachable, and `EnvUnsupportedError` of
    that kind at `access.setup` when a setup line fails or ends the shell, and at
    `install.python` or `install.platforms` for a framed `prism: needs Python` or
    `prism: no deps` error. Raises `ScenarioError` kind `io_error` at
    `remote.<step>` for any other framed error, a script that ends early or with a
    nonzero rc, or stdout past `max_bytes`, its subclass `StepCut` for a shell
    that ends after `begin` with a nonzero rc and no `end`, and its subclass
    `StepTimeout` for a step past `timeout_s`. The step past `max_bytes` and
    `StepTimeout` kill the child's process group first. A child that exits 255
    before the shell starts with `timed out` on stderr runs once more after
    `RETRY_DELAY_S` when 10 s of `timeout_s` would remain, unless `step` is
    `submit`, whose rerun could submit twice. With `on_line`, a thread that reads
    the child's stdout calls it with each whole payload line as the line
    arrives, before the step ends, so a caller can record a line that a later
    failure or the end of this process would lose. A line for which `on_line`
    returns True is taken: the step keeps no copy of it, and it is not among
    the lines the step returns. Any other line stays in them.

    Without `release`, stdin closes after the script. With it, stdin stays open,
    and at each `@@prism@@ ready` line after `begin` the thread that reads stdout
    calls `release`, then hands the thread that writes stdin `NEXT` when it
    returned True, or `FINISH` when it returned False, after which stdin closes.
    So the step reads its next line only after `release` returned, and a full
    stdin never stops the reading of stdout. Once the kill of the child at the
    deadline or on a stop has begun, a ready line gets `FINISH` without a call
    of `release`. Stdin also closes when the child ends. `on_line` and
    `release` must not raise."""
    body = f"echo '{SHELL}'\n"
    body += "".join(_setup_block(line) for line in access.setup)
    body += f"set -- {shlex.join(args)}\n"
    body += script
    argv = [*access.argv(), "sh", "-s"]
    deadline = time.monotonic() + timeout_s
    retried = False
    while True:
        more = None if release is None else queue.SimpleQueue[bytes | None]()
        killing = threading.Event()
        kept: list[bytes] = []
        feed = end = None
        if on_line is not None or release is not None:
            feed, end = _payload_feed(on_line, release, more, killing, kept)
        child = run_child(argv, body.encode(), deadline, max_bytes, feed, more, killing)
        if child.killed == "timeout":
            raise StepTimeout(step, timeout_s)
        if child.killed == "max_bytes":
            raise _step_error(step, f"output exceeds {max_bytes} bytes")
        if end is None:
            lines = child.out.splitlines()
        else:
            end()
            lines = kept
        stderr = child.err.decode(errors="replace")
        begin = BEGIN.encode()
        if begin in lines:
            return _framed(step, lines[lines.index(begin) + 1 :], stderr, child.rc)
        if child.rc == 0:
            raise _step_error(step, "script ended early")
        if SHELL.encode() in lines:
            raise _setup_error(stderr)
        if not retried and _retryable(step, child.rc, stderr, deadline):
            retried = True
            time.sleep(RETRY_DELAY_S)
            continue
        raise _unreachable(access, stderr)


def _payload_feed(
    on_line: Callable[[bytes], bool | None] | None,
    release: Callable[[], bool] | None,
    more: queue.SimpleQueue[bytes | None] | None,
    killing: threading.Event,
    kept: list[bytes],
) -> tuple[Callable[[bytes], None], Callable[[], None]]:
    """Return a feed of stdout chunks and its `end`. The feed splits whole lines
    at LF, CRLF, or a lone CR, as `bytes.splitlines` splits them. It calls
    `on_line` with each line after the line `@@prism@@ begin` other than a
    framing line such as `@@prism@@ end 0`, and at each `@@prism@@ ready` line
    after it puts on `more` the part that `release` picks, or `FINISH` without a
    call of `release` once `killing` is set, as `run_step` describes. It appends
    to `kept` each line that it does not pass to `on_line` and each line for
    which `on_line` returns a falsy value. A CR that ends a read waits for the
    next read, so the line that a CR as the last byte of the output ends, like
    a last line with no line end, reaches no `on_line` call: `end` appends it
    to `kept`. So `kept` holds the lines of `bytes.splitlines` of the output
    less the lines that `on_line` took."""
    tail = bytearray()
    begun = False
    cr = False

    def feed(chunk: bytes) -> None:
        nonlocal begun, cr
        if cr:
            chunk = b"\r" + chunk
        # A CR that ends a read may be the first byte of a CRLF, so it waits for
        # the next read. Then each CRLF and each lone CR ends a line as LF does,
        # the line ends of bytes.splitlines.
        cr = chunk.endswith(b"\r")
        if cr:
            chunk = chunk[:-1]
        chunk = chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        *whole, rest = chunk.split(b"\n")
        if whole:
            whole[0] = bytes(tail) + whole[0]
            tail[:] = rest
        else:
            tail.extend(rest)
        for raw in whole:
            line = raw.decode(errors="replace")
            if line == READY and begun and release is not None and more is not None:
                if not killing.is_set() and release():
                    more.put(NEXT)
                else:
                    more.put(FINISH)
                    more.put(None)
            elif line.startswith("@@prism@@ "):
                begun = begun or line == BEGIN
            elif begun and on_line is not None and on_line(raw):
                continue
            kept.append(raw)

    def end() -> None:
        if tail or cr:
            kept.append(bytes(tail))

    return feed, end


def _setup_block(line: str) -> str:
    """Wrap one `access.setup` line so its failure prints the three sentinels. The
    braces keep its exports in this shell, the line on its own line lets a trailing
    comment parse, `</dev/null` stops it eating the script, and `>&2` keeps its
    output out of the framed stdout."""
    return (
        "if ! {\n" + line + "\n} </dev/null >&2; then "
        f"echo '{BEGIN}'; echo '{ERROR}access.setup failed'; echo '{END}3'; exit 3; fi\n"
    )


def _retryable(step: str, rc: int, stderr: str, deadline: float) -> bool:
    """Whether a child that failed before its shell started may run once more, as
    `run_step` describes."""
    return (
        step != "submit"
        and rc == 255
        and "timed out" in stderr
        and deadline - time.monotonic() >= RETRY_DELAY_S + _RETRY_MIN_LEFT_S
    )


class Child(NamedTuple):
    """How a child that `run_child` ran ended: its exit status, its stdout, empty
    when `on_out` was given, the tail of its stderr, and why it was killed, or
    None."""

    rc: int
    out: bytes
    err: bytes
    killed: Literal["timeout", "max_bytes"] | None


def run_child(
    argv: list[str],
    body: bytes,
    deadline: float,
    max_bytes: int,
    on_out: Callable[[bytes], None] | None = None,
    more: queue.SimpleQueue[bytes | None] | None = None,
    killing: threading.Event | None = None,
) -> Child:
    """Run `argv` in a new session with `body` on stdin, with no tty, and collect its
    stdout and the tail of its stderr. The thread that reads stdout passes each
    chunk to `on_out`, when given, as it arrives, and then keeps no stdout, so
    `out` is empty, though each chunk still counts toward `max_bytes`. With
    `more`, stdin stays open after `body`, and the thread that writes stdin
    then writes each part it takes from `more`, in order, until a None, which
    this call also puts once the child has ended or failed. A part the child no
    longer reads, as once it has exited, is dropped. Kill its process group at
    `deadline`, once stdout passes `max_bytes`, or on Ctrl-C, SIGTERM, or SIGHUP,
    even one that lands while the child starts, which then goes on as
    `held_stops` describes. Any other error after the child starts, such as a
    pipe thread that fails to start, kills the group and closes the pipes no live
    thread reads before it propagates. Each kill but the one past `max_bytes`
    first sets `killing`, when given. After a kill it waits at most 5 s for the
    child, whose rc is then -9 if it still lives, and 1 s for each pipe, so it
    returns by 7 s past `deadline`. Raises `EnvUnsupportedError` kind
    `missing_dependency` at `access` when `argv` cannot start."""
    out, err = bytearray(), bytearray()
    over = threading.Event()
    killing = threading.Event() if killing is None else killing
    with held_stops() as release:
        proc = _spawn(argv)
        assert proc.stdin and proc.stdout and proc.stderr

        def drain_out(fd: int) -> None:
            stdout_bytes = 0
            while chunk := os.read(fd, 1 << 16):
                stdout_bytes += len(chunk)
                if on_out is None:
                    out.extend(chunk)
                else:
                    on_out(chunk)
                if stdout_bytes > max_bytes:
                    over.set()
                    _kill_group(proc)
                    return

        def drain_err(fd: int) -> None:
            while chunk := os.read(fd, 1 << 16):
                err.extend(chunk)
                del err[:-_STDERR_KEEP]

        feeder = threading.Thread(
            target=_feed, args=(proc.stdin, body, more), daemon=True
        )
        readers = [
            threading.Thread(
                target=drain_out, args=(proc.stdout.fileno(),), daemon=True
            ),
            threading.Thread(
                target=drain_err, args=(proc.stderr.fileno(),), daemon=True
            ),
        ]
        started: list[threading.Thread] = []
        try:
            for thread in (feeder, *readers):
                thread.start()
                started.append(thread)
            release()
            rc, timed_out = _wait(proc, readers, deadline, killing)
        except BaseException:
            # The new session keeps a terminal's signals from the access command,
            # so nothing else stops it.
            killing.set()
            _kill_group(proc)
            _reap(proc)
            if more is not None:
                more.put(None)
            for thread in started:
                thread.join(_JOIN_S)
            if feeder not in started:
                proc.stdin.close()
            raise
        finally:
            if more is not None:
                more.put(None)
            for thread, pipe in zip(readers, (proc.stdout, proc.stderr)):
                # A process that left the group can still hold the pipe; its
                # reader keeps it.
                if not thread.is_alive():
                    pipe.close()
    killed: Literal["timeout", "max_bytes"] | None = "timeout" if timed_out else None
    if over.is_set():
        killed = "max_bytes"
    return Child(rc, bytes(out), bytes(err), killed)


def _spawn(argv: list[str]) -> subprocess.Popen[bytes]:
    try:
        return subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as exc:
        raise EnvUnsupportedError(
            ErrorKind.MISSING_DEPENDENCY,
            "cannot reach the cluster through the access argv",
            details=[{"loc": "access", "msg": str(exc)}],
        ) from None


def _feed(
    pipe: IO[bytes], body: bytes, more: queue.SimpleQueue[bytes | None] | None
) -> None:
    """Write `body`, then each part of `more` up to a None, to `pipe`, and close
    it."""
    try:
        pipe.write(body)
        pipe.flush()
        while more is not None and (part := more.get()) is not None:
            pipe.write(part)
            pipe.flush()
    except OSError:
        pass  # the child exited, or was killed, before it read all of stdin
    with contextlib.suppress(OSError):
        pipe.close()


def _wait(
    proc: subprocess.Popen[bytes],
    readers: list[threading.Thread],
    deadline: float,
    killing: threading.Event,
) -> tuple[int, bool]:
    """Wait for the child and its pipe readers until `deadline`, past which set
    `killing` and kill its process group. Return its rc and whether the deadline
    passed."""
    try:
        rc = proc.wait(timeout=max(deadline - time.monotonic(), 0))
        # A background process of a local step can hold stdout open after sh exits.
        for thread in readers:
            thread.join(max(deadline - time.monotonic(), 0))
            if thread.is_alive():
                raise subprocess.TimeoutExpired(proc.args, 0)
    except subprocess.TimeoutExpired:
        killing.set()
        _kill_group(proc)
        rc = _reap(proc)
        for thread in readers:
            thread.join(_JOIN_S)
        return rc, True
    return rc, False


def _reap(proc: subprocess.Popen[bytes]) -> int:
    """Return the killed child's rc, or -9 when it is still live `_REAP_S` later."""
    try:
        return proc.wait(timeout=_REAP_S)
    except subprocess.TimeoutExpired:
        return -signal.SIGKILL


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    """SIGKILL the child's process group, which `start_new_session` made."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # the whole group has already exited


def _framed(step: str, lines: list[bytes], stderr: str, rc: int) -> StepResult:
    """Return the payload lines after `begin` up to `end 0`, other than the
    `@@prism@@ ready` lines, or raise the error a framed error line, a nonzero rc
    in `end`, or a missing `end` names. A missing `end` raises `StepCut` when the
    shell's `rc` is nonzero."""
    ready, error, end = READY.encode(), ERROR.encode(), END.encode()
    framed = [line for line in lines if line != ready]
    for i, line in enumerate(framed):
        if line.startswith(error):
            msg = line[len(error) :].decode(errors="replace")
            for prefix, loc in _SITE_ERRORS.items():
                if msg.startswith(prefix):
                    if loc == "access.setup":
                        raise _setup_error(stderr)
                    raise EnvUnsupportedError(
                        ErrorKind.MISSING_DEPENDENCY,
                        msg,
                        details=[{"loc": loc, "msg": msg}],
                    )
            raise _step_error(step, msg)
        if line.startswith(end):
            if line != end + b"0":
                code = line[len(end) :].decode(errors="replace")
                raise _step_error(step, f"script ended with rc {code}")
            return StepResult(framed[:i])
    if rc != 0:
        raise StepCut(step)
    raise _step_error(step, "script ended early")


def _step_error(step: str, msg: str) -> ScenarioError:
    return ScenarioError(
        ErrorKind.IO_ERROR,
        f"the remote step {step} failed",
        details=[{"loc": f"remote.{step}", "msg": msg}],
    )


def int_line(lines: list[bytes], i: int, word: str, step: str) -> int:
    """Return the integer after `word` and a space on line `i`. Raise `ScenarioError`
    kind `io_error` at `remote.<step>` for a missing or damaged line.
    Damaged output fails the step, never the command."""
    try:
        line = lines[i]
    except IndexError:
        raise _step_error(step, f"the step printed no {word} line") from None
    name, _, digits = line.partition(b" ")
    if name == word.encode() and digits.isdigit():
        try:
            return int(digits)
        except ValueError:
            pass
    raise _step_error(
        step, f"the {word} line holds no number: {line.decode(errors='replace')}"
    )


def _setup_error(stderr: str) -> EnvUnsupportedError:
    return EnvUnsupportedError(
        ErrorKind.MISSING_DEPENDENCY,
        "access.setup failed on the login node",
        details=[{"loc": "access.setup", "msg": _tail(stderr)}],
    )


def _unreachable(access: Access, stderr: str) -> Unreachable:
    """Return the error for a step that never reached the remote shell: the
    `STDERR_HINTS` msgs, or the ControlMaster command when ssh has a ControlPath,
    ahead of the last stderr lines."""
    hints = [hint(access) for needle, hint in STDERR_HINTS.items() if needle in stderr]
    transient = not hints
    if SANDBOX_MSG in hints:
        # The stderr is the sandbox's, not the cluster's, so the hint replaces it.
        msgs = [SANDBOX_MSG]
    else:
        if isinstance(access, SshAccess) and ssh_controlpath(access) is not None:
            # With a ControlPath, a refused key means the master is down.
            hints = [
                "open the ssh master in your own terminal, then rerun: "
                + access.master_command(),
                *(hint for hint in hints if hint != KEY_REFUSED_MSG),
            ]
        msgs = [*hints, _tail(stderr)]
    return Unreachable(
        [{"loc": "access", "msg": msg} for msg in msgs], transient=transient
    )


def ssh_controlpath(access: SshAccess) -> str | None:
    """Return the expanded ControlPath that `ssh -G` prints for the args of
    `access.argv()`, or None when there is none, which `ssh -G` omits, or when
    `ssh -G` does not answer within `SSH_G_S`, as `run_bounded` runs it, so the
    call returns within 15 s. The path is decoded as `os.fsdecode` does, so a
    non-UTF-8 byte from an ssh config survives `os.fsencode`."""
    shown = run_bounded(["ssh", "-G", *access.argv()[1:]], SSH_G_S)
    if shown is None:
        return None
    for line in os.fsdecode(shown.stdout).splitlines():
        key, _, value = line.partition(" ")
        if key == "controlpath":
            return value
    return None


def _tail(stderr: str) -> str:
    """Return the last 20 lines of `stderr`, or a note that it was empty."""
    return "\n".join(stderr.splitlines()[-20:]) or "(no stderr)"
