# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism launch`: start N rank processes of one command on this host under the
launcher environment, supervise them as one group, and exit with one code for the
group."""

from __future__ import annotations

import contextlib
import ctypes
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from types import FrameType
from typing import Literal, NamedTuple

from prism_bench.errors import ErrorKind, RequirementMissing, UsageError
from prism_bench.hostfiles import host_listing

Basis = Literal["count", "gpu", "cpu"]

# A guess above every per-node rank count of the reference plans, whose larger counts
# are typed as numbers, which are never capped. It keeps `auto` on a large host from
# starting one interpreter per CPU.
CPU_RANK_CAP = 64

KILL_AFTER_S = 10.0
# How long a process gets to die after SIGKILL. One stuck in the kernel can stay
# live past it, so the launcher names it and goes on rather than wait without end.
DIE_S = 10.0
# Polling keeps supervision single-threaded, so signal handling stays simple. The
# interval bounds how late an exit line's `t=` can be.
_POLL_S = 0.05
_FORWARDED = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
# prctl(2) options, from <linux/prctl.h>.
_PR_SET_PDEATHSIG = 1
_PR_SET_CHILD_SUBREAPER = 36
_PR_GET_CHILD_SUBREAPER = 37
_PROC = "/proc"
"""Process table read by `_children`, which tests replace with crafted entries."""


class RankCount(NamedTuple):
    """How many ranks `prism launch` starts and why: `gpus` and `cpus` are what
    this host showed when the count was resolved."""

    ranks: int
    basis: Basis
    gpus: int
    cpus: int


def visible_gpus(
    environ: Mapping[str, str], proc_dir: str = "/proc/driver/nvidia/gpus"
) -> int:
    """Return how many NVIDIA GPUs this process may use, without importing torch.

    With `CUDA_VISIBLE_DEVICES` set, count its comma entries before the first empty
    entry or the first that starts with `-`, where CUDA stops enumerating. Else
    count the entries of `proc_dir`, one per GPU, and return 0 when it is absent.
    """
    devices = environ.get("CUDA_VISIBLE_DEVICES")
    if devices is not None:
        count = 0
        for entry in devices.split(","):
            if not entry or entry.startswith("-"):
                break
            count += 1
        return count
    try:
        return len(os.listdir(proc_dir))
    except FileNotFoundError:
        return 0


def usable_cpus() -> int:
    """Return how many CPUs this process may run on: the `allowed_cpus` that an
    `agent.session` rank records, its affinity mask on Linux and every CPU
    elsewhere, lowered to `cpu_quota()`."""
    # Imported here so `--version` never loads the scenarios.
    from prism_bench.scenarios.cpu import allowed_cpus

    cpus = len(allowed_cpus())
    quota = cpu_quota()
    return cpus if quota is None else min(cpus, quota)


def cpu_quota() -> int | None:
    """Return the whole CPUs that the strictest CPU quota of this process's cgroup
    and its ancestors allows, at least 1, or None when no level sets a quota or
    none was read.

    It reads the quotas that an `agent.session` rank records, through
    `cpu_cgroup`: cgroup v2 `cpu.max`, cgroup v1 `cpu.cfs_quota_us`, or the
    hierarchy that holds the cpu controller on a hybrid host, in the cgroup that
    holds this process. So `--ranks cpu` starts the whole CPUs of the per-rank
    allocation that the record gives (`evidence.effective_cpus`) on every layout
    it reads.
    """
    scope = quota_scope()
    return None if scope is None else scope[1]


def quota_scope() -> tuple[str, int] | None:
    """Return the cgroup that sets this process's `cpu_quota` and that quota, as
    `(key, cpus)`, or None when `cpu_quota` is None. Processes of one host whose
    keys match share the one quota. The key is the cgroup directory's inode number,
    which names one cgroup in every cgroup namespace of the host, and its path when
    `stat` fails."""
    # Imported here so `--version` never loads the scenarios.
    from prism_bench.evidence import quota_cpus
    from prism_bench.scenarios.cpu import cpu_cgroup
    from prism_bench.storage.clientstats import cgroup_kind

    found = cpu_cgroup(cgroup_kind())
    quotas = [found.cpu_max, *(found.ancestors or [])]
    # Level 0 is the process's own cgroup and level i its i-th ancestor, parent
    # first, as `ancestor_cpu_max` and `cfs_ancestors` list them.
    limits = [(c, i) for i, c in enumerate(map(quota_cpus, quotas)) if c is not None]
    if not limits:
        return None
    cpus, level = min(limits)
    path = found.path
    if path is not None and level:
        path = path.parents[level - 1]
    try:
        key = f"{found.version}:{os.stat(path).st_ino}" if path else str(found.line)
    except OSError:
        key = f"{found.version}:{path}"
    return key, max(1, int(cpus))


def resolve_ranks(text: str, gpus: int, cpus: int) -> RankCount:
    """Return the rank count `--ranks text` asks for on a host with `gpus` visible
    GPUs and `cpus` usable CPUs.

    A positive decimal integer is used as given, never capped. `gpu` is one rank
    per visible GPU, `cpu` is one per CPU up to `CPU_RANK_CAP`, and `auto` is `gpu`
    when a GPU is visible, else `cpu`. Raises `RequirementMissing` (kind
    `missing_dependency`, exit 3) for `gpu` with no visible GPU, and `UsageError`
    (kind `usage`, exit 2) for any other text, `0` included.
    """
    word = ("gpu" if gpus else "cpu") if text == "auto" else text
    if word == "gpu":
        if gpus == 0:
            raise RequirementMissing(
                "--ranks gpu needs a visible GPU; CUDA_VISIBLE_DEVICES and "
                "/proc/driver/nvidia/gpus show none"
            )
        return RankCount(gpus, "gpu", gpus, cpus)
    if word == "cpu":
        return RankCount(min(cpus, CPU_RANK_CAP), "cpu", gpus, cpus)
    if re.fullmatch(r"[0-9]+", text) and int(text) > 0:
        return RankCount(int(text), "count", gpus, cpus)
    raise UsageError(
        ErrorKind.USAGE,
        f"--ranks takes a positive integer, auto, gpu, or cpu, got '{text}'",
    )


def rank_env(
    base: Mapping[str, str], rank: int, world: int, nodes: int, port: int, token: str
) -> dict[str, str]:
    """Return `base` plus the environment of rank `rank` of `world`, on `nodes`
    simulated nodes of `world // nodes` ranks each, whose rank 0 listens on
    `127.0.0.1:port`, in the job whose `PRISM_JOB_TOKEN` is `token`.

    The `PRISM_*` set makes `RankContext.resolve` pick launcher `env` over any
    Slurm, MPI, or torchrun variables inherited from `base`. The plain set, `RANK`
    to `MASTER_PORT`, is the env contract that torch reads.
    """
    local_world = world // nodes
    ranks = {
        "RANK": str(rank),
        "WORLD_SIZE": str(world),
        "LOCAL_RANK": str(rank % local_world),
        "LOCAL_WORLD_SIZE": str(local_world),
    }
    return {
        **base,
        **{f"PRISM_{name}": value for name, value in ranks.items()},
        "PRISM_RDZV": f"127.0.0.1:{port}",
        "PRISM_JOB_TOKEN": token,
        **ranks,
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
    }


def group_exit(codes: Sequence[int]) -> int:
    """Return the group's exit code from `codes[i]`, rank i's `Popen.returncode`:
    rank 0's code when nonzero, since rank 0's record explains the run, else the
    largest code. A rank killed by signal `s`, code `-s`, counts as `128 + s`."""
    statuses = [_exit_status(code) for code in codes]
    return statuses[0] or max(statuses)


def launch(argv: Sequence[str], count: RankCount, nodes: int, grace_s: float) -> int:
    """Run `count.ranks` copies of `argv` on this host as one group and return its
    exit code.

    Every rank starts before any is waited on, in the launcher's process group,
    with stdin from /dev/null and stdout and stderr inherited. Each start prints
    `rank=<i> pid=<pid>` on stderr and each exit `rank=<i> exit=<code> t=<epoch>`.
    After a rank exits nonzero, the rest get `grace_s` seconds to exit, then
    SIGTERM, then SIGKILL `KILL_AFTER_S` later. SIGINT, SIGTERM, or SIGHUP to the
    launcher, unless ignored when it started, sends SIGTERM to the live ranks at
    once, with the same escalation, and the result is `128 + signal`. Otherwise it
    is `group_exit` of the rank codes, where a rank the launcher stopped counts as
    0, so the rank that failed first sets the code. Raises `RequirementMissing` (kind
    `missing_dependency`, exit 3) when `argv[0]` is not found, before any rank starts.

    On Linux the launcher is a child subreaper while it runs, so a process a rank
    leaves behind becomes its child. Once every rank has exited, each such process
    gets SIGTERM, then SIGKILL `KILL_AFTER_S` later, and is reaped before `launch`
    returns. Ranks stay in the launcher's process group, which a scheduler may
    signal as a whole. A rank or a left process still live `DIE_S` after its SIGKILL, as
    one stuck in the kernel stays, is named once on stderr as `prism launch: rank=<i>
    pid=<pid> still live <s> s after SIGKILL`, or `pid=<pid>` alone, and left unreaped,
    so `launch` returns by `DIE_S` after the last SIGKILL it sends.

    On Linux each rank gets SIGTERM when the launcher dies, as by a SIGKILL sent to
    it alone, or SIGKILL when the launcher started with SIGTERM ignored, which the
    ranks inherit. No SIGKILL follows that SIGTERM, so a rank that handles it
    without exiting outlives the launcher, and the scheduler or a local watchdog
    must bound the whole job.
    """
    if shutil.which(argv[0]) is None:
        raise RequirementMissing(f"command not found: {argv[0]}")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # Another launch may draw the same port, and its ranks then reach this
    # launch's rank 0, which refuses them by this token.
    token = secrets.token_hex(8)
    _log(
        f"prism launch: {count.ranks} ranks, {_reason(count)} "
        f"({count.gpus} GPUs, {count.cpus} CPUs)"
    )
    if count.basis == "cpu" and cpu_quota() == count.ranks:
        _log(f"prism launch: cgroup CPU quota allows {count.ranks} CPUs")
    received: list[int] = []

    def on_signal(signum: int, frame: FrameType | None) -> None:
        received.append(signum)

    # A signal ignored at start stays ignored, as `nohup` and a shell's background
    # jobs intend. The ranks then inherit the ignore, since exec resets a caught
    # signal to its default but keeps an ignored one (POSIX execve).
    previous = {
        sig: signal.signal(sig, on_signal)
        for sig in _FORWARDED
        if signal.getsignal(sig) is not signal.SIG_IGN
    }
    on_death = _parent_death(
        signal.SIGTERM if signal.SIGTERM in previous else signal.SIGKILL
    )
    adopting = _set_subreaper(1)
    keep = _children() if adopting is not None else set()
    procs: list[subprocess.Popen[bytes]] = []
    codes: list[int] | None = None
    try:
        for rank in range(count.ranks):
            env = rank_env(os.environ, rank, count.ranks, nodes, port, token)
            proc = subprocess.Popen(
                argv,
                env=env,
                stdin=subprocess.DEVNULL,
                preexec_fn=on_death,  # noqa: PLW1509, the hook takes no lock
            )
            procs.append(proc)
            _log(f"rank={rank} pid={proc.pid}")
        codes = _supervise(procs, received, grace_s)
    finally:
        if codes is None:
            _kill_ranks(procs)
        if adopting is not None:
            # A rank still live has been named, so it is no orphan to wait for.
            _stop_orphans(keep | {proc.pid for proc in procs if proc.poll() is None})
            _set_subreaper(adopting)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 128 + received[0] if received else group_exit(codes)


def _supervise(
    procs: Sequence[subprocess.Popen[bytes]], received: list[int], grace_s: float
) -> list[int]:
    """Reap every rank, sending the stop signals as `launch` describes, and return
    the rank codes in rank order, 0 for a rank still live at the first stop signal.
    A rank still live `DIE_S` after its SIGKILL is named and left.
    `received` fills with the launcher's signals."""
    codes: dict[int, int] = {}
    stopped: set[int] = set()
    stops = [signal.SIGTERM, signal.SIGKILL]
    due = float("inf")
    while True:
        now = time.monotonic()
        for rank, proc in enumerate(procs):
            code = proc.poll()
            if rank in codes or code is None:
                continue
            codes[rank] = code
            ns = time.time_ns()
            _log(
                f"rank={rank} exit={_exit_status(code)} t={ns // 10**9}.{ns % 10**9:09d}"
            )
            # Until SIGTERM goes out, a failure or a signal can only bring it sooner.
            if code != 0 and signal.SIGTERM in stops:
                due = min(due, now + grace_s)
        if received and signal.SIGTERM in stops:
            due = now
        live = [rank for rank in range(len(procs)) if rank not in codes]
        if not live or (now >= due and not stops):
            for rank in live:
                _log(_still_live(f"rank={rank} pid={procs[rank].pid}"))
            return [0 if rank in stopped else codes[rank] for rank in range(len(procs))]
        if now >= due:
            sig = stops.pop(0)
            for rank, proc in enumerate(procs):
                if proc.poll() is None:
                    stopped.add(rank)
                    proc.send_signal(sig)
            due = now + (KILL_AFTER_S if stops else DIE_S)
        time.sleep(_POLL_S)


def _kill_ranks(procs: Sequence[subprocess.Popen[bytes]]) -> None:
    """SIGKILL every live rank, as when the launcher fails before `_supervise`
    returns, and name each one still live `DIE_S` later."""
    due = time.monotonic() + DIE_S
    for proc in procs:
        if proc.poll() is None:
            proc.kill()
    for rank, proc in enumerate(procs):
        try:
            proc.wait(max(due - time.monotonic(), 0))
        except subprocess.TimeoutExpired:
            _log(_still_live(f"rank={rank} pid={proc.pid}"))


def _prctl() -> Callable[..., int] | None:
    """Return libc's prctl(2), or None where it is missing, as off Linux."""
    try:
        prctl: Callable[..., int] = ctypes.CDLL(None, use_errno=True).prctl
    except (OSError, AttributeError):
        return None
    return prctl


def _parent_death(sig: signal.Signals) -> Callable[[], None] | None:
    """Return a `preexec_fn` under which the child gets `sig` once the thread of
    this process that started it exits (prctl(2), PR_SET_PDEATHSIG), or None where
    prctl is missing. A child whose parent died before the prctl call, and so
    never sends `sig`, SIGKILLs itself. The hook calls only prctl, getppid, and
    kill, which take no lock that another thread could hold across the fork."""
    prctl = _prctl()
    if prctl is None:
        return None
    parent = os.getpid()

    def set_death_signal() -> None:
        prctl(_PR_SET_PDEATHSIG, sig, 0, 0, 0)
        if os.getppid() != parent:
            os.kill(os.getpid(), signal.SIGKILL)

    return set_death_signal


def _set_subreaper(flag: int) -> int | None:
    """Set the child subreaper flag of this process, under which the orphaned
    descendants of its children become its children (prctl(2),
    PR_SET_CHILD_SUBREAPER), and return the previous flag, or None where prctl is
    missing or refuses."""
    prctl = _prctl()
    if prctl is None:
        return None
    previous = ctypes.c_int()
    if prctl(_PR_GET_CHILD_SUBREAPER, ctypes.byref(previous), 0, 0, 0) != 0:
        return None
    if prctl(_PR_SET_CHILD_SUBREAPER, flag, 0, 0, 0) != 0:
        return None
    return previous.value


def _children() -> set[int]:
    """Return the pids whose parent is this process, from field 4 of
    /proc/<pid>/stat (proc(5)), counted after the last ") " because the command name
    may hold spaces."""
    me, found = os.getpid(), set()
    for name in os.listdir(_PROC):
        if name.isdigit():
            try:
                fields = host_listing(f"{_PROC}/{name}/stat").rsplit(") ", 1)[1].split()
            except (OSError, IndexError):
                continue  # exited after the listdir
            if int(fields[1]) == me:
                found.add(int(name))
    return found


def _stop_orphans(keep: set[int]) -> None:
    """Stop and reap every child of this process outside `keep`, with SIGTERM and
    then SIGKILL `KILL_AFTER_S` later, naming and leaving each one still live
    `DIE_S` after that. Only pids outside `keep` are waited on, so a
    caller's own children keep their exit status."""
    due = time.monotonic() + KILL_AFTER_S
    sent: dict[int, signal.Signals] = {}
    while orphans := _children() - keep:
        now = time.monotonic()
        if now >= due + DIE_S:
            for pid in sorted(orphans):
                _log(_still_live(f"pid={pid}"))
            return
        sig = signal.SIGKILL if now >= due else signal.SIGTERM
        for pid in orphans:
            if sent.get(pid) != sig:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, sig)
                sent[pid] = sig
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)
        time.sleep(_POLL_S)


def _still_live(who: str) -> str:
    return f"prism launch: {who} still live {DIE_S:g} s after SIGKILL"


def _log(line: str) -> None:
    # One write per line keeps lines whole on the stderr the ranks share; print()
    # writes the newline separately, and stderr is not buffered.
    sys.stderr.write(line + "\n")


def _exit_status(code: int) -> int:
    return 128 - code if code < 0 else code


def _reason(count: RankCount) -> str:
    if count.basis == "count":
        return "as given"
    if count.basis == "gpu":
        return "one per visible GPU"
    if count.ranks < count.cpus:
        return f"one per CPU capped at {CPU_RANK_CAP}"
    return "one per CPU"
