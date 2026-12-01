# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Child processes of scenario ops: `run_child`, which runs one child in its own
process group inside an op's span and reaps the group, its `ChildRun`,
`ChildFailed`, the error of a child that failed after it started, `only_lines`,
which matches the whole stderr of a failed child, and
`ChildTally`, which counts a phase's children for the record."""

from __future__ import annotations

import os
import re
import resource
import shlex
import signal
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, TypedDict

from prism_bench.errors import ErrorKind, ScenarioError
from prism_bench.record import ChildIo, ChildRecord
from prism_bench.stops import held_stops

# The read size of the child's output pipes.
_READ_CHUNK = 2**20

# A process the child started can keep its stdout or stderr after the child exits.
# The drain waits this long for them to close, since one that lives on would hang
# the phase.
_DRAIN_S = 1.0

# A SIGKILLed process exits soon unless it is stuck in the kernel. `run_child`
# waits this long for its child's group to empty.
_REAP_S = 2.0


class ProcCpu(TypedDict):
    """User and system CPU time in whole microseconds, and voluntary and involuntary
    context switches, as getrusage(2) and wait4(2) report them."""

    user_us: int
    system_us: int
    voluntary_switches: int
    involuntary_switches: int


def rusage_us(usage: resource.struct_rusage) -> ProcCpu:
    """Return the CPU time and context switches of `usage`, each time rounded to
    whole microseconds."""
    return {
        "user_us": round(usage.ru_utime * 10**6),
        "system_us": round(usage.ru_stime * 10**6),
        "voluntary_switches": usage.ru_nvcsw,
        "involuntary_switches": usage.ru_nivcsw,
    }


class ChildRun(NamedTuple):
    """One child that `run_child` ran and reaped.

    `code` is its exit code, or -signal for one a signal ended. `usage` is the
    resource use that wait4(2) returned for it and the processes it waited for.
    The other counts are the IO the rank did for the call, which the rank's
    /proc/self/io counters hold beside the child's. `pipe_bytes` is the bytes read
    from the child's stdout and stderr and written to its stdin. `own_rchar` is the
    other bytes the rank read, `own_reads` its read(2) calls, pipes included, and
    `own_writes` its write(2) calls to the child's stdin, a failed one included.
    `run_delay_ns` is the ns the child's main thread spent runnable and waiting on
    a run queue, as `_run_delay` reads it when `run_child` is asked to, else None.
    `group_live` is whether its process group still held a live process when the
    wait for the group ended, and None when the call made no such wait.
    `stderr_tail` and `cpu` are derived only when read, because `workflow.run_git`
    runs the whole call inside its caller's span.
    """

    code: int
    stdout: bytes
    stderr: bytes
    usage: resource.struct_rusage
    pipe_bytes: int
    own_rchar: int
    own_reads: int
    own_writes: int
    run_delay_ns: int | None
    group_live: bool | None

    @property
    def stderr_tail(self) -> str:
        """The last 20 lines of stderr, and at most their last 4,096 characters."""
        lines = self.stderr.decode(errors="replace").splitlines()[-20:]
        return "\n".join(lines)[-4096:]

    @property
    def cpu(self) -> ProcCpu:
        """The child's CPU time and context switches, from `usage`."""
        return rusage_us(self.usage)


class ChildFailed(ScenarioError):
    """The `ScenarioError` (kind `scenario_error`, exit 4) of a child that
    `run_child` started and that failed: its exit code was not one its caller
    expects, or, with `held`, a process it started still held its output past
    the drain bound. `run` is the child's `ChildRun`, whose `stdout` and `stderr`
    hold everything written to its output pipes, or with `held` what the call
    had read of them when it raised."""

    def __init__(self, run: ChildRun, message: str, *, held: bool) -> None:
        super().__init__(ErrorKind.SCENARIO_ERROR, message)
        self.run = run
        self.held = held


def only_lines(failed: ChildFailed, allowed: re.Pattern[str]) -> bool:
    """Return whether the child of `failed` exited by itself with a code above 0,
    no process it started still held its output, and its whole stderr, not only
    `stderr_tail`, holds at least one line, each of which `allowed` matches
    whole. Only a newline separates lines."""
    if failed.held or failed.run.code <= 0:
        return False
    lines = failed.run.stderr.decode(errors="replace").split("\n")
    if lines[-1] == "":
        lines.pop()
    return bool(lines) and all(allowed.fullmatch(line) for line in lines)


@dataclass
class ChildTally:
    """The children of one rank's ops in one phase: their exit `codes` and `cpus` in
    the order they ran, the sums of the IO counts of their `ChildRun`s, to which
    `_group_live` adds the stat reads of its scans, and the sum of their
    `run_delay_ns`, None once one of them is None. `groups_live` counts the
    children whose `group_live` is True, and is None once one of them is None."""

    codes: list[int] = field(default_factory=list)
    cpus: list[ProcCpu] = field(default_factory=list)
    pipe_bytes: int = 0
    own_rchar: int = 0
    own_reads: int = 0
    own_writes: int = 0
    run_delay_ns: int | None = 0
    groups_live: int | None = 0

    def add(self, run: ChildRun) -> None:
        """Count the child of `run`."""
        self.codes.append(run.code)
        self.cpus.append(run.cpu)
        self.pipe_bytes += run.pipe_bytes
        self.own_rchar += run.own_rchar
        self.own_reads += run.own_reads
        self.own_writes += run.own_writes
        if self.run_delay_ns is None or run.run_delay_ns is None:
            self.run_delay_ns = None
        else:
            self.run_delay_ns += run.run_delay_ns
        if self.groups_live is None or run.group_live is None:
            self.groups_live = None
        else:
            self.groups_live += run.group_live

    def finish(self, around: tuple[bytes | None, bytes | None]) -> ChildRecord:
        """Return the children counted, with the IO they did between `around`, the
        texts of the rank's /proc/self/io before and after their phase. That IO is
        the rise of each counter less the rank's own: the first reading's bytes and
        its one read call, the bytes and calls of the rank's reads of pipes and stat
        files, and its writes to the children's stdin. `rchar` and `wchar` also
        leave out the children's pipe bytes, which the rank's reads and writes
        moved. `io` is None when a reading is missing, or when what the rank
        counted as its own exceeds a counter's rise, which means it miscounted."""
        return self.record(*self._io(*around))

    def record(self, io: ChildIo | None, io_unknown: str | None) -> ChildRecord:
        """Return the children counted, with `io` their IO, or None and the reason
        in `io_unknown`."""
        exits = Counter(str(c) if c >= 0 else f"signal {-c}" for c in self.codes)
        return ChildRecord(
            children=len(self.codes),
            exit_codes=dict(exits),
            user_us=sum(c["user_us"] for c in self.cpus),
            system_us=sum(c["system_us"] for c in self.cpus),
            voluntary_switches=sum(c["voluntary_switches"] for c in self.cpus),
            involuntary_switches=sum(c["involuntary_switches"] for c in self.cpus),
            io=io,
            io_unknown=io_unknown,
            groups_live=self.groups_live,
        )

    def _io(
        self, before: bytes | None, after: bytes | None
    ) -> tuple[ChildIo | None, str | None]:
        if before is None or after is None:
            return None, "/proc/self/io could not be read"
        b, a = _proc_io_counters(before), _proc_io_counters(after)
        rise = {k: a[k] - b[k] for k in ChildIo.model_fields}
        rise["rchar"] -= len(before) + self.own_rchar + self.pipe_bytes
        rise["wchar"] -= self.pipe_bytes
        rise["syscr"] -= 1 + self.own_reads
        rise["syscw"] -= self.own_writes
        if min(rise.values()) < 0:
            return (
                None,
                "the rank's own reads and writes exceed the rise of /proc/self/io",
            )
        return ChildIo(**rise), None


def _proc_io_counters(text: bytes) -> dict[str, int]:
    """Return the counters of `text`, of /proc/self/io, by name (proc(5))."""
    pairs = (line.split(b": ") for line in text.splitlines())
    return {name.decode(): int(value) for name, value in pairs}


def _drain(fd: int, into: bytearray, reads: list[int]) -> None:
    """Read `fd` into `into` until EOF, then append to `reads` the read(2) calls
    that took, the one that met EOF included."""
    calls = 1
    with open(fd, "rb", buffering=0) as pipe:
        while chunk := pipe.read(_READ_CHUNK):
            into.extend(chunk)
            calls += 1
    reads.append(calls)


def _kill_group(pgid: int) -> None:
    # killpg(2) reaches the group while any member lives, after its leader exits.
    with suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)


def _read_proc(path: str, size: int = 4096) -> bytes:
    """Return up to `size` bytes of the /proc file at `path` from one read(2), or,
    when `size` is -1, the whole file, which can take more than one read. The
    default 4096 bytes hold a whole stat or schedstat line, which procfs returns
    to the first read."""
    with open(path, "rb", buffering=0) as f:
        return f.read(size)


def _stat_fields(stat: bytes) -> list[bytes]:
    """Return fields 3 onward of a /proc/<pid>/stat line, split after the last
    `) ` because the command name may hold spaces (proc(5))."""
    return stat.rsplit(b") ", 1)[1].split()


def _stat_live(fields: list[bytes]) -> bool:
    """Whether the stat fields describe a process with a live thread."""
    return fields[0] not in b"ZX" or int(fields[17]) > 1


def _group_live(pgid: int, tally: ChildTally | None = None) -> bool:
    """Whether process group `pgid` holds a live process, read from fields 3, 5, and
    20 of /proc/<pid>/stat (proc(5)). A process in state Z or X with one thread holds
    no files and does no I/O, so it is not live, and the `prism launch` subreaper
    reaps the ones it adopts only once every rank exits. A leader in state Z with
    more threads is live, because its other threads still run, as one stuck in the
    kernel after SIGKILL does. An empty group costs one killpg(2), and any other
    a read of every process's stat, one read(2) each, which `tally` counts as the
    rank's own. A process whose stat this user may not read, as another user's
    under the hidepid=1 mount option, is skipped. Where /proc does not exist, as
    off Linux, a group killpg(2) reaches counts as live."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    try:
        names = os.listdir("/proc")
    except FileNotFoundError:
        return True
    for name in names:
        if not name.isdigit():
            continue
        try:
            stat = _read_proc(f"/proc/{name}/stat")
        except OSError:
            continue  # exited since the listing, or hidden by hidepid (proc(5))
        if tally is not None:
            tally.own_rchar += len(stat)
            tally.own_reads += 1
        fields = _stat_fields(stat)
        if int(fields[2]) == pgid and _stat_live(fields):
            return True
    return False


def _kill_environ(entry: bytes, reap_s: float) -> bool:
    """Send SIGKILL to this user's live processes whose environ holds the
    `NAME=value` entry, sleeping up to 10 ms between scans, until no process it
    has found is live or `reap_s` seconds pass. Return whether any was found. Each
    process is tracked by the start time in its stat and judged live or gone by
    that stat, never by its environ, which reads EACCES while the process exits
    until its reap (measured on Linux 6.16). A pid whose start time changed
    belongs to another process and is neither signaled nor waited on. The environ
    of a process in the middle of an exec reads empty from the switch to its new
    mm until `create_elf_tables` in fs/binfmt_elf.c sets `env_end` (fs/proc/base.c
    `environ_read`), so a scan in that window does not find it. Nor does a scan
    find a process whose environ this user cannot read, such as one that is not
    dumpable (ptrace(2))."""
    uid = os.getuid()
    deadline = time.monotonic() + reap_s
    tracked: dict[int, bytes] = {}
    found = False
    while True:
        for name in os.listdir("/proc"):
            if not name.isdecimal():
                continue
            pid = int(name)
            if pid in tracked:
                continue
            proc = f"/proc/{name}"
            try:
                if os.stat(proc).st_uid != uid:
                    continue
                start = _stat_fields(_read_proc(f"{proc}/stat"))[19]
                if entry in _read_proc(f"{proc}/environ", -1).split(b"\0"):
                    tracked[pid] = start
            except OSError:
                continue
        if not tracked:
            return found
        found = True
        for pid, start in list(tracked.items()):
            try:
                fields = _stat_fields(_read_proc(f"/proc/{pid}/stat"))
            except OSError:
                del tracked[pid]
                continue
            if fields[19] != start or not _stat_live(fields):
                del tracked[pid]
                continue
            with suppress(OSError):
                os.kill(pid, signal.SIGKILL)
        left = deadline - time.monotonic()
        if left <= 0:
            return found
        time.sleep(min(0.01, left))


def _run_delay(pid: int, tally: ChildTally | None) -> int | None:
    """Return the ns that the main thread of the exited child `pid`, not yet
    reaped, spent runnable and waiting on a run queue, the second field of
    /proc/<pid>/schedstat (Documentation/scheduler/sched-stats.rst), which the
    zombie keeps until its reap, or None when the file cannot be read, as off
    Linux or on a kernel without CONFIG_SCHED_INFO. Threads and processes that the
    child started are not in it. `tally` counts the read as the rank's own."""
    try:
        sched = _read_proc(f"/proc/{pid}/schedstat")
    except OSError:
        return None
    if tally is not None:
        tally.own_rchar += len(sched)
        tally.own_reads += 1
    return int(sched.split()[1])


def _reap_child(
    child: subprocess.Popen[bytes], flags: int = 0
) -> tuple[int, resource.struct_rusage] | None:
    """Reap `child` with wait4(2) and return its exit code, or -signal, and its
    resource use, or None when `flags` holds WNOHANG and it has not exited. Sets
    `child.returncode`, so `Popen` never waits for it again."""
    pid, status, usage = os.wait4(child.pid, flags)
    if not pid:
        return None
    child.returncode = os.waitstatus_to_exitcode(status)
    return child.returncode, usage


def run_child(
    argv: Sequence[str],
    env: Mapping[str, str],
    timed: AbstractContextManager[object] | None = None,
    stdin: bytes = b"",
    *,
    cwd: str | None = None,
    expect: Collection[int] = (0,),
    tally: ChildTally | None = None,
    run_delay: bool = False,
) -> ChildRun:
    """Run `argv` with the environment `env` in the directory `cwd`, this process's
    when None, inside `timed` from the creation of its output pipes until they
    close, and return its `ChildRun`. A nonempty `stdin` is written to the child's
    standard input, which is otherwise this process's. The op is recorded, and the
    child counted in `tally` when given, before a failure is raised.

    The child leads a new session, and so its own process group, which the
    processes it starts join unless they leave it. The new session also keeps a
    terminal's signals from the group. Its output is read as it runs, and after its
    exit for up to `_DRAIN_S`, a bound that ends the wait on a process it started
    that keeps its stdout or stderr. Then, outside `timed`, the group is SIGKILLed
    whatever the child's exit. The call reaps the child with wait4(2), which returns
    its resource use, and given `timed`, waits up to `_REAP_S` until `_group_live`
    finds none left. `ChildRun.group_live` says whether the group was still live
    when that wait ended. Without `timed` the call skips that wait, because a caller
    such as `workflow.run_git` may run it inside its own span, which the wait would
    stretch. With `run_delay` it reads the child's `run_delay_ns` with `_run_delay`
    before the reap, outside `timed`, so a caller asks for it only with `timed`.
    After an error, which the call re-raises, it waits up to the same `_REAP_S` to
    reap the SIGKILLed child, and a child still live by then stays unreaped and its
    group record stays. Where `os` has `waitid`, the child stays unreaped until the
    kill, so its group id cannot pass to an unrelated group first. Elsewhere the
    child is reaped before it. SIGINT, SIGTERM, or SIGHUP before then, even one that
    lands while the child starts, SIGKILLs the group at once and goes on as
    `held_stops` describes. Raises `ChildFailed` (kind `scenario_error`, exit 4),
    which holds the child's `ChildRun`, when the bound ends the wait, or holding the
    return code and the child's `stderr_tail` when the code is not in `expect`,
    which then names the codes expected unless only 0 is. An error before the child
    starts, such as `OSError` EMFILE from pipe(2), propagates after the call closes
    each pipe end it opened, except the read end of a started reader, which that
    reader closes at EOF.

    When `PRISM_CHILD_GROUPS` names a directory, as the local scheduler's supervisor
    sets it, the child's group is recorded there as an empty file
    `<child pid>-<child start time>`. The record lasts from just after Popen returns
    until that wait ends with the group empty, and stays when it does not. Without
    the wait, it goes after the kill. A SIGKILL to the rank's process group skips
    that cleanup, and the record lets the supervisor wait for the child's group.
    The child gets the same `PRISM_CHILD_GROUPS` in its environment, so each process
    of its group that keeps its environment shows which run recorded the group after
    the child exits. A SIGKILL of both the rank and the `prism launch` subreaper
    before the record exists leaves the child unrecorded.
    """
    out, err = bytearray(), bytearray()
    pipe_reads: list[int] = []
    own_rchar = own_reads = own_writes = stdin_sent = 0
    delay = None
    record: Path | None = None
    child: subprocess.Popen[bytes] | None = None
    reaped: tuple[int, resource.struct_rusage] | None = None
    groups = os.environ.get("PRISM_CHILD_GROUPS")
    if groups:
        env = {**env, "PRISM_CHILD_GROUPS": groups}
    try:
        with held_stops() as release, timed or nullcontext():
            readers, ends = [], []
            try:
                # The readers start before the child, so a full pipe never stalls
                # it. A reader that started closes its read end at EOF, which the
                # close of the write ends below brings.
                for buf in (out, err):
                    read_end, write_end = os.pipe()
                    ends.append(write_end)
                    try:
                        reader = threading.Thread(
                            target=_drain,
                            args=(read_end, buf, pipe_reads),
                            daemon=True,
                        )
                        reader.start()
                    except BaseException:
                        os.close(read_end)
                        raise
                    readers.append(reader)
                child = subprocess.Popen(
                    argv,
                    env=env,
                    cwd=cwd,
                    stdin=subprocess.PIPE if stdin else None,
                    stdout=ends[0],
                    stderr=ends[1],
                    start_new_session=True,
                )
            finally:
                for end in ends:
                    os.close(end)
            try:
                # Popen returns once the child has called exec ("Exceptions" in the
                # subprocess docs), so this write overlaps the child's run.
                if groups:
                    stat = _read_proc(f"/proc/{child.pid}/stat")
                    own_rchar, own_reads = len(stat), 1
                    # Field 22 of /proc/<pid>/stat, the start time (proc(5)).
                    start = _stat_fields(stat)[19].decode()
                    record = Path(groups, f"{child.pid}-{start}")
                    record.touch(exist_ok=False)
                release()
                if child.stdin is not None:
                    # A child may stop reading early, as on an error, which its
                    # exit code and stderr below report. The counts keep the
                    # writes made before then, the failed one included.
                    with suppress(BrokenPipeError), child.stdin as pipe:
                        view = memoryview(stdin)
                        while view:
                            own_writes += 1
                            sent = os.write(pipe.fileno(), view)
                            stdin_sent += sent
                            view = view[sent:]
                # Wait without reaping, so the zombie keeps its pid, which is the
                # group id, from reuse until the group is killed (waitid(2),
                # WNOWAIT; POSIX.1-2017 XBD 4.14, Process ID Reuse). CPython has
                # os.waitid on macOS only from 3.13.
                if hasattr(os, "waitid"):
                    os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
                else:
                    reaped = _reap_child(child)
                deadline = time.monotonic() + _DRAIN_S
                for reader in readers:
                    reader.join(max(deadline - time.monotonic(), 0))
                held = any(reader.is_alive() for reader in readers)
            except BaseException:
                _kill_group(child.pid)
                raise
    finally:
        if child is not None:
            _kill_group(child.pid)
            if run_delay:
                delay = _run_delay(child.pid, tally)
            gone_by = time.monotonic() + _REAP_S
            while reaped is None and time.monotonic() < gone_by:
                if (reaped := _reap_child(child, os.WNOHANG)) is None:
                    time.sleep(0.01)
            live = reaped is None
            if timed is not None and not live:
                while (live := _group_live(child.pid, tally)) and (
                    time.monotonic() < gone_by
                ):
                    time.sleep(0.01)
            if record is not None and not live:
                record.unlink()
    assert reaped is not None  # the child had exited when the try ended
    code, usage = reaped
    run = ChildRun(
        code=code,
        stdout=bytes(out),
        stderr=bytes(err),
        usage=usage,
        pipe_bytes=len(out) + len(err) + stdin_sent,
        own_rchar=own_rchar,
        # Popen also reads the pipe on which a failed exec reports, once, meeting
        # EOF, when the exec succeeds (`_execute_child` in Lib/subprocess.py).
        own_reads=own_reads + sum(pipe_reads) + 1,
        own_writes=own_writes,
        run_delay_ns=delay,
        group_live=live if timed is not None else None,
    )
    if tally is not None:
        tally.add(run)
    if held:
        raise ChildFailed(
            run,
            f"{shlex.join(argv)} exited {code}, and a process it started still "
            f"holds its output {_DRAIN_S:g} s later",
            held=True,
        )
    if code not in expect:
        message = f"{shlex.join(argv)} exited {code}"
        if set(expect) != {0}:
            message += ", expected " + " or ".join(map(str, sorted(expect)))
        if tail := run.stderr_tail:
            message += "\n" + tail
        raise ChildFailed(run, message, held=False)
    return run
