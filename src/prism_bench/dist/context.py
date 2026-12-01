# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Resolve this process's place in a multi-rank job, and where rank 0 listens, from
the environment of whichever launcher started it."""

from __future__ import annotations

import os
import re
import socket
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, NamedTuple

from prism_bench.dist.nodelist import expand
from prism_bench.errors import ErrorKind, UsageError
from prism_bench.hostfiles import host_value

Launcher = Literal["local", "env", "torchrun", "slurm", "openmpi", "mpich", "pmix"]

BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
TIME_NS = Path("/proc/self/ns/time")
# The MPI launchers, which name no node and may deal ranks to hosts round robin,
# as mpirun does under --map-by node, so the runner holds each rank's node index
# to its host. Launcher `env` is left out, since `prism launch --nodes` simulates
# nodes on one host through it.
HOST_CHECKED: frozenset[Launcher] = frozenset({"openmpi", "mpich", "pmix"})
_DEFAULT_PORT = "29555"
# Slurm's batch, extern, and interactive steps take ids from here up (slurm.h).
_SLURM_MAX_NORMAL_STEP_ID = 0xFFFFFFF0
_UINT = re.compile(r"[0-9]+")
_RDZV_HOST = re.compile(r"\[([^\[\]]+)\]|([^\[\]:]+)")
_TASK_COUNT = re.compile(r"([0-9]+)(?:\(x([0-9]+)\))?")


class ContextConflict(UsageError):
    """The launcher environment is incomplete, unparsable, or inconsistent. Kind
    `context_conflict`, exit 2."""

    def __init__(self, message: str) -> None:
        super().__init__(ErrorKind.CONTEXT_CONFLICT, message)


@dataclass(frozen=True)
class RankContext:
    """This rank's place in the job, and the `(host, port)` where rank 0 listens.

    `rdzv` is None only when `world_size` is 1. `job_id` is the launcher's job id,
    or None when the launcher has none. `job_token` names this run of the job, the
    same on every rank of it, and rank 0 refuses a rank whose token differs.
    """

    rank: int
    world_size: int
    local_rank: int
    local_world_size: int
    node_rank: int
    num_nodes: int
    launcher: Launcher
    rdzv: tuple[str, int] | None
    job_id: str | None
    job_token: str | None = None

    @classmethod
    def resolve(cls, environ: Mapping[str, str]) -> RankContext:
        """Read the first launcher whose key variable is set in `environ`.

        The order is `PRISM_RANK` (launcher `env`), `TORCHELASTIC_RUN_ID`
        (torchrun), `SLURM_PROCID` in an srun step (slurm), `OMPI_COMM_WORLD_RANK`
        (openmpi), `PMI_RANK` (mpich), `PMIX_RANK` (pmix), and `RANK` (the `env`
        contract). With none set, the context is one local rank. An srun step has
        a `SLURM_STEP_ID` below 0xfffffff0, so the batch script, which has
        `SLURM_PROCID` 0 and no step id, is not a rank of its job. `rdzv` is
        `PRISM_RDZV`, as `host:port` or `[ipv6]:port`, for every launcher. Else
        torchrun uses `MASTER_ADDR` and `PRISM_PORT`, default 29555. Else
        `MASTER_ADDR:MASTER_PORT` when both are set. Else SLURM uses the first host
        of `SLURM_STEP_NODELIST` and `PRISM_PORT`, with each node's task count from
        `SLURM_STEP_TASKS_PER_NODE`. A launcher that names each rank's node, SLURM
        or torchrun, gets `rank = node_rank * local_world_size + local_rank`, so
        ranks sit on nodes in blocks under any placement. Any other launcher's rank
        sits on node `rank // local_world_size`, and under OpenMPI, MPICH, and
        PMIx, the launchers of `HOST_CHECKED`, `placement_error` holds that to the
        hosts the ranks run on once they join. `job_token` is
        `PRISM_JOB_TOKEN`. Else SLURM gives `SLURM_JOB_ID.SLURM_STEP_ID`, torchrun
        gives `TORCHELASTIC_RUN_ID@MASTER_ADDR:MASTER_PORT`, OpenMPI and PMIx give
        `PMIX_NAMESPACE` when it is set, and other launchers give None. Raises
        `ContextConflict` (kind `context_conflict`) when the chosen launcher lacks
        a variable or has an unparsable one, when the ranks break `0 <= rank <
        world_size`, `0 <= local_rank < local_world_size`, `world_size %
        local_world_size == 0`, or `node_rank < num_nodes`, or when `world_size` is
        above 1 with no rendezvous.
        """
        source = next(
            (
                s
                for s in _SOURCES
                if s.key in environ and (s.launcher != "slurm" or _srun_step(environ))
            ),
            None,
        )
        if source is None:
            return cls(0, 1, 0, 1, 0, 1, "local", None, None)
        rank, world_size, local_rank, local_world_size, node_rank, num_nodes, job_id = (
            source.read(_Fields(environ, source))
        )
        where = f"launcher {source.launcher}:"
        if not 0 <= rank < world_size:
            raise ContextConflict(
                f"{where} {source.rank_var}={rank} is not below "
                f"{source.size_var}={world_size}"
            )
        if not 0 <= local_rank < local_world_size:
            raise ContextConflict(
                f"{where} local rank {local_rank} is not below local world size "
                f"{local_world_size}"
            )
        if world_size % local_world_size:
            raise ContextConflict(
                f"{where} world size {world_size} is not a multiple of local world "
                f"size {local_world_size}"
            )
        if num_nodes is None:
            num_nodes = world_size // local_world_size
        if node_rank is None:
            node_rank = rank // local_world_size
        elif node_rank < num_nodes:
            # `srun -m cyclic` deals SLURM_PROCID round robin over the nodes, while
            # a job's groups and coord's pairing count ranks by node, then local rank.
            rank = node_rank * local_world_size + local_rank
        else:
            raise ContextConflict(
                f"{where} node rank {node_rank} is not below node count {num_nodes}"
            )
        rdzv = _rendezvous(environ, source.launcher)
        if rdzv is None and world_size > 1:
            raise ContextConflict(
                f"{where} world size {world_size} needs a rendezvous; set "
                "PRISM_RDZV=host:port to where rank 0 listens"
            )
        return cls(
            rank,
            world_size,
            local_rank,
            local_world_size,
            node_rank,
            num_nodes,
            source.launcher,
            rdzv,
            job_id,
            _job_token(environ, source.launcher),
        )


class _Fields:
    """The variables of the launcher whose key is set. A missing one is named next
    to that key in the error."""

    def __init__(self, environ: Mapping[str, str], source: _Source) -> None:
        self.environ = environ
        self.source = source

    def text(self, name: str) -> str:
        value = self.environ.get(name)
        if value is None:
            raise ContextConflict(f"{self.source.key} is set but {name} is missing")
        return value

    def rank(self) -> int:
        return self.integer(self.source.rank_var)

    def world_size(self) -> int:
        return self.integer(self.source.size_var)

    def integer(self, name: str, default: int | None = None) -> int:
        if default is not None and name not in self.environ:
            return default
        value = self.text(name)
        if _UINT.fullmatch(value) is None:
            raise ContextConflict(f"{name}={value!r} is not a non-negative integer")
        return int(value)


class _Ranks(NamedTuple):
    """One launcher's reading. A None node field is derived from
    `local_world_size` once `resolve` has checked that it is positive."""

    rank: int
    world_size: int
    local_rank: int
    local_world_size: int
    node_rank: int | None = None
    num_nodes: int | None = None
    job_id: str | None = None


def _four_vars(f: _Fields, local_rank: str, local_size: str) -> _Ranks:
    return _Ranks(
        f.rank(), f.world_size(), f.integer(local_rank), f.integer(local_size)
    )


def _prism_sized(f: _Fields) -> _Ranks:
    rank, world_size = f.rank(), f.world_size()
    return _Ranks(
        rank,
        world_size,
        f.integer("PRISM_LOCAL_RANK", rank),
        f.integer("PRISM_LOCAL_WORLD_SIZE", world_size),
    )


def _torchrun(f: _Fields) -> _Ranks:
    # A complete torchrun environment has both, though _rendezvous reads only
    # MASTER_ADDR.
    f.text("MASTER_ADDR")
    f.integer("MASTER_PORT")
    return _Ranks(
        f.rank(),
        f.world_size(),
        f.integer("LOCAL_RANK"),
        f.integer("LOCAL_WORLD_SIZE"),
        node_rank=f.integer("GROUP_RANK"),
        job_id=f.text(f.source.key),
    )


def _srun_step(environ: Mapping[str, str]) -> bool:
    # sbatch(1) sets SLURM_PROCID for the batch script too, and SLURM_NTASKS only
    # with --ntasks. srun(1) sets SLURM_STEP_ID, SLURM_STEP_NODELIST, and
    # SLURM_STEP_TASKS_PER_NODE for each task of a step.
    step = environ.get("SLURM_STEP_ID", "")
    return _UINT.fullmatch(step) is not None and int(step) < _SLURM_MAX_NORMAL_STEP_ID


def _task_counts(text: str) -> list[int]:
    """Expand a SLURM tasks-per-node list such as `2(x3),1` into one count per node."""
    counts = []
    for item in text.split(","):
        match = _TASK_COUNT.fullmatch(item)
        if match is None:
            raise ContextConflict(
                f"SLURM_STEP_TASKS_PER_NODE={text!r} is not a list of task counts "
                "such as 2(x3),1"
            )
        counts += [int(match[1])] * int(match[2] or 1)
    return counts


def _slurm(f: _Fields) -> _Ranks:
    # SLURM_JOB_NODELIST names the whole allocation, while SLURM_NODEID and
    # SLURM_LOCALID count within the step (Slurm source,
    # src/slurmd/slurmstepd/slurmstepd_job.c, nodelist_find on the step's list).
    try:
        num_nodes = len(expand(f.text("SLURM_STEP_NODELIST")))
    except ValueError as e:
        raise ContextConflict(f"SLURM_STEP_NODELIST: {e}") from None
    ntasks = f.world_size()
    text = f.text("SLURM_STEP_TASKS_PER_NODE")
    if ntasks % num_nodes or _task_counts(text) != [ntasks // num_nodes] * num_nodes:
        raise ContextConflict(
            f"SLURM_STEP_TASKS_PER_NODE={text!r} does not place "
            f"SLURM_NTASKS={ntasks} evenly over the {num_nodes} nodes of "
            "SLURM_STEP_NODELIST"
        )
    return _Ranks(
        f.rank(),
        ntasks,
        f.integer("SLURM_LOCALID"),
        ntasks // num_nodes,
        node_rank=f.integer("SLURM_NODEID"),
        num_nodes=num_nodes,
        job_id=f.text("SLURM_JOB_ID"),
    )


class _Source(NamedTuple):
    """A launcher, the variable whose presence selects it, and the variables that
    hold its rank and world size, which the range check names."""

    key: str
    launcher: Launcher
    rank_var: str
    size_var: str
    read: Callable[[_Fields], _Ranks]


_SOURCES = (
    _Source("PRISM_RANK", "env", "PRISM_RANK", "PRISM_WORLD_SIZE", _prism_sized),
    _Source("TORCHELASTIC_RUN_ID", "torchrun", "RANK", "WORLD_SIZE", _torchrun),
    _Source("SLURM_PROCID", "slurm", "SLURM_PROCID", "SLURM_NTASKS", _slurm),
    _Source(
        "OMPI_COMM_WORLD_RANK",
        "openmpi",
        "OMPI_COMM_WORLD_RANK",
        "OMPI_COMM_WORLD_SIZE",
        partial(
            _four_vars,
            local_rank="OMPI_COMM_WORLD_LOCAL_RANK",
            local_size="OMPI_COMM_WORLD_LOCAL_SIZE",
        ),
    ),
    _Source(
        "PMI_RANK",
        "mpich",
        "PMI_RANK",
        "PMI_SIZE",
        partial(
            _four_vars,
            local_rank="MPI_LOCALRANKID",
            local_size="MPI_LOCALNRANKS",
        ),
    ),
    _Source("PMIX_RANK", "pmix", "PMIX_RANK", "PRISM_WORLD_SIZE", _prism_sized),
    _Source(
        "RANK",
        "env",
        "RANK",
        "WORLD_SIZE",
        partial(
            _four_vars,
            local_rank="LOCAL_RANK",
            local_size="LOCAL_WORLD_SIZE",
        ),
    ),
)


def _rendezvous(
    environ: Mapping[str, str], launcher: Launcher
) -> tuple[str, int] | None:
    if "PRISM_RDZV" in environ:
        value = environ["PRISM_RDZV"]
        host, _, port = value.rpartition(":")
        match = _RDZV_HOST.fullmatch(host)
        if match is None:
            raise ContextConflict(
                f"PRISM_RDZV={value!r} is not host:port, or [addr]:port for an "
                "IPv6 address"
            )
        return match[1] or match[2], _port("PRISM_RDZV port", port)
    prism_port = environ.get("PRISM_PORT", _DEFAULT_PORT)
    if launcher == "torchrun":
        # The torchrun agent serves its own TCPStore on MASTER_PORT, so a bind there
        # inside a worker fails with EADDRINUSE (torch 2.7.1,
        # torch/distributed/elastic/agent/server/local_elastic_agent.py:322).
        return environ["MASTER_ADDR"], _port("PRISM_PORT", prism_port)
    if "MASTER_ADDR" in environ and "MASTER_PORT" in environ:
        return environ["MASTER_ADDR"], _port("MASTER_PORT", environ["MASTER_PORT"])
    if launcher == "slurm":
        # Rank 0 is the first rank of the first node.
        head = expand(environ["SLURM_STEP_NODELIST"])[0]
        return head, _port("PRISM_PORT", prism_port)
    return None


def _job_token(environ: Mapping[str, str], launcher: Launcher) -> str | None:
    if "PRISM_JOB_TOKEN" in environ:
        return environ["PRISM_JOB_TOKEN"]
    if launcher == "slurm":
        # Every srun step of one allocation shares SLURM_JOB_ID.
        return f"{environ['SLURM_JOB_ID']}.{environ['SLURM_STEP_ID']}"
    if launcher == "torchrun":
        # The run id is "none" unless --rdzv-id or --standalone sets it, while the
        # agent's store holds MASTER_PORT on MASTER_ADDR for the job's life.
        run = environ["TORCHELASTIC_RUN_ID"]
        return f"{run}@{environ['MASTER_ADDR']}:{environ['MASTER_PORT']}"
    if launcher in ("openmpi", "pmix"):
        return environ.get("PMIX_NAMESPACE")
    return None


def _port(what: str, text: str) -> int:
    if _UINT.fullmatch(text) is None or not 0 < int(text) < 65536:
        raise ContextConflict(f"{what} {text!r} is not a TCP port from 1 to 65535")
    return int(text)


class Host(NamedTuple):
    """The host a rank runs on: `name`, its hostname, and `boot`, the boot id of its
    kernel, which every container of one machine shares and no two machines do, or
    the hostname where the kernel gives none, an empty one, or one that is not
    UTF-8. Two ranks share a host when their `boot` is equal."""

    name: str
    boot: str


def host_of() -> Host:
    """Return the host of this process."""
    name = socket.gethostname()
    try:
        # A boot id file masked with /dev/null reads empty.
        boot = host_value(BOOT_ID).strip() or name
    except OSError:
        boot = name
    return Host(name, boot)


def clock_domain() -> str | None:
    """Return the key of this process's clock domain. Processes with the same key
    read one CLOCK_MONOTONIC. The key is the hostname, the boot id, and the link
    of `TIME_NS`, joined by spaces, or the hostname and the boot id where the kernel has
    no time namespaces. Return None when the boot id cannot be read, is not UTF-8, or
    reads empty, or when the link cannot be read for another reason.

    One kernel boot keeps one CLOCK_MONOTONIC, and a time namespace adds fixed offsets
    to it (time_namespaces(7)). The hostname only splits domains further, which costs
    pings and never merges two clocks.
    """
    try:
        boot = host_value(BOOT_ID).strip()
    except OSError:
        return None
    if not boot:
        return None
    name = socket.gethostname()
    try:
        namespace = os.readlink(TIME_NS)
    except FileNotFoundError:
        return f"{name} {boot}"
    except OSError:
        return None
    return f"{name} {boot} {namespace}"


def placement_error(
    placed: Sequence[tuple[Host, int, int]], local_world_size: int
) -> str | None:
    """Return why ranks placed as `placed`, rank r's host, node index, and local
    rank at index r, break the placement PRISM counts nodes by, or None when they
    keep it. PRISM places rank r on node r // `local_world_size` as local rank r %
    `local_world_size`, each node on a host of its own, so the ranks of one node
    share one host and two nodes share none. The words name the first two ranks
    of one host under two node indices, else of one node on two hosts, else the
    first rank whose node index or local rank differs, then the placement PRISM
    supports."""
    n = local_world_size
    needs = (
        f"PRISM places rank r on node r // {n} as local rank r % {n}, each node on "
        "a host of its own, as mpirun's default mapping fills each host before the "
        "next, and not round robin as under --map-by node"
    )
    keys = [host.boot for host, _, _ in placed]
    nodes = [node for _, node, _ in placed]
    by_host: dict[str, int] = {}
    by_node: dict[int, int] = {}
    for b, (key, node) in enumerate(zip(keys, nodes)):
        a = by_host.setdefault(key, b)
        if nodes[a] != node:
            where = _where([placed[a][0], placed[b][0]])
            return (
                f"ranks {a} and {b} run on one host, {where}, under node indices "
                f"{nodes[a]} and {node}; {needs}"
            )
    for b, (key, node) in enumerate(zip(keys, nodes)):
        a = by_node.setdefault(node, b)
        if keys[a] != key:
            ha, hb = placed[a][0], placed[b][0]
            wa, wb = _where([ha]), _where([hb])
            if wa == wb:
                wa, wb = f"{wa} with boot id {ha.boot}", f"{wb} with boot id {hb.boot}"
            return f"node {node} holds rank {a} on {wa} and rank {b} on {wb}; {needs}"
    for r, (_, node, local) in enumerate(placed):
        if (node, local) != (r // n, r % n):
            return (
                f"rank {r} is local rank {local} of node {node}, not local rank "
                f"{r % n} of node {r // n}; {needs}"
            )
    return None


def _where(hosts: Sequence[Host]) -> str:
    """Name the one host of `hosts` by each distinct hostname they hold."""
    return " and ".join(dict.fromkeys(host.name for host in hosts))
