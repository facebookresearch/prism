# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The hosts the ranks of an OpenMPI, MPICH, or PMIx job run on, held to the
placement PRISM counts nodes by: rank r on node r // LOCAL_WORLD_SIZE as local
rank r % LOCAL_WORLD_SIZE, each node on a host of its own. A placement that breaks
it, such as OpenMPI's round robin under `--map-by node`, exits 2 on every rank
before setup, and a block placement still runs, with each cross_node pair on two
hosts. Thread ranks share one machine, so a test that needs two hosts states rank
r's host through `host_of`. Slurm, torchrun, and `prism launch` run no host
check."""

import socket
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from support.mounts import runner_mounts, thread_rank
from support.ranks import run_thread_ranks

from prism_bench import runner
from prism_bench.dist import context
from prism_bench.dist.comm import Comm
from prism_bench.dist.context import ContextConflict, Host, RankContext
from prism_bench.dist.launch import rank_env
from prism_bench.plan.model import JobSpec
from prism_bench.record import TargetInfo
from prism_bench.runner import run_job
from prism_bench.scenarios import coord
from prism_bench.storage import posix

Env = Callable[[int, str], dict[str, str]]
MpiEnv = Callable[[int, list[str], str], dict[str, str]]


def _openmpi(rank: int, hosts: list[str], rdzv: str) -> dict[str, str]:
    """OpenMPI's environment for rank `rank` when `hosts[r]` names the host rank r
    runs on, with local ranks counted on each host in rank order, as mpirun counts
    them."""
    host = hosts[rank]
    return {
        "OMPI_COMM_WORLD_RANK": str(rank),
        "OMPI_COMM_WORLD_SIZE": str(len(hosts)),
        "OMPI_COMM_WORLD_LOCAL_RANK": str(hosts[:rank].count(host)),
        "OMPI_COMM_WORLD_LOCAL_SIZE": str(hosts.count(host)),
        "PRISM_RDZV": rdzv,
    }


def _mpich(rank: int, hosts: list[str], rdzv: str) -> dict[str, str]:
    """MPICH's environment for rank `rank`, with local ranks counted as
    `_openmpi` counts them."""
    host = hosts[rank]
    return {
        "PMI_RANK": str(rank),
        "PMI_SIZE": str(len(hosts)),
        "MPI_LOCALRANKID": str(hosts[:rank].count(host)),
        "MPI_LOCALNRANKS": str(hosts.count(host)),
        "PRISM_RDZV": rdzv,
    }


def _pmix(rank: int, hosts: list[str], rdzv: str) -> dict[str, str]:
    """PMIx's environment for rank `rank` with no `PRISM_LOCAL_WORLD_SIZE`, which
    puts every rank on node 0 whatever hosts they run on."""
    return {
        "PMIX_RANK": str(rank),
        "PRISM_WORLD_SIZE": str(len(hosts)),
        "PRISM_RDZV": rdzv,
    }


def _launch(rank: int, rdzv: str) -> dict[str, str]:
    """The environment that `prism launch --ranks 4 --nodes 2` gives rank `rank`."""
    return rank_env({}, rank, 4, 2, int(rdzv.rpartition(":")[2]), "token")


def _slurm_cyclic(rank: int, rdzv: str) -> dict[str, str]:
    """The environment of task `rank` of an `srun -m cyclic` step of 4 tasks on 2
    nodes, which deals the tasks to the nodes round robin."""
    return {
        "SLURM_PROCID": str(rank),
        "SLURM_NTASKS": "4",
        "SLURM_NODEID": str(rank % 2),
        "SLURM_LOCALID": str(rank // 2),
        "SLURM_STEP_ID": "0",
        "SLURM_JOB_ID": "7",
        "SLURM_STEP_NODELIST": "n[1-2]",
        "SLURM_STEP_TASKS_PER_NODE": "2(x2)",
        "PRISM_RDZV": rdzv,
    }


def _torchrun(rank: int, rdzv: str) -> dict[str, str]:
    """The environment torchrun gives worker `rank` of 2 nodes of 2 workers."""
    return {
        "TORCHELASTIC_RUN_ID": "run",
        "RANK": str(rank),
        "WORLD_SIZE": "4",
        "LOCAL_RANK": str(rank % 2),
        "LOCAL_WORLD_SIZE": "2",
        "GROUP_RANK": str(rank // 2),
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29500",
        "PRISM_RDZV": rdzv,
    }


def _ranks(
    tmp_path: Path,
    scenario: str,
    params: Mapping[str, Any],
    env: Env,
    job: JobSpec | None = None,
) -> tuple[dict[int, int], dict[int, str]]:
    """Run `scenario` on 4 thread ranks with rank r's environment `env(r, rdzv)`,
    and return each rank's exit code and the words of each `ContextConflict` that a
    rank raised."""
    errors: dict[int, str] = {}

    def rank_main(rank: int, rdzv: str) -> int:
        try:
            return run_job(
                scenario,
                str(tmp_path / "target"),
                params,
                tmp_path / "out",
                environ=env(rank, rdzv),
                job=job,
            )
        except ContextConflict as err:
            errors[rank] = str(err)
            return err.kind.exit_code

    (tmp_path / "target").mkdir()
    return run_thread_ranks(4, rank_main), errors


def _place(monkeypatch: pytest.MonkeyPatch, hosts: list[Host]) -> None:
    """Run rank r of `support.ranks.run_thread_ranks` on `hosts[r]`."""
    monkeypatch.setattr(runner, "host_of", lambda: hosts[thread_rank()])


def _machines(names: list[str]) -> list[Host]:
    """One host per name, each name a machine of its own."""
    return [Host(name, f"boot-{name}") for name in names]


def _needs(local_world_size: int) -> str:
    n = local_world_size
    return (
        f"PRISM places rank r on node r // {n} as local rank r % {n}, each node on "
        "a host of its own, as mpirun's default mapping fills each host before the "
        "next, and not round robin as under --map-by node"
    )


# Under any load, so a run that the placement does not stop passes.
SLEEP = {"ops": 1, "tolerance_ns": 10**9}
CYCLIC = ["A", "B", "A", "B"]
BLOCKS = ["A", "A", "B", "B"]
PODS = ["pod-0", "pod-0", "pod-1", "pod-1"]
SHARED_A = f"ranks 0 and 2 run on one host, A, under node indices 0 and 1; {_needs(2)}"


@pytest.mark.parametrize(
    ("env", "names", "hosts", "job", "found"),
    [
        pytest.param(
            _openmpi, CYCLIC, _machines(CYCLIC), False, SHARED_A, id="openmpi-cyclic"
        ),
        # With a job file, the layout of node r // 2 and OpenMPI's local rank
        # gives ranks 0 to 3 the group ranks 0, 0, 3, and 3 (`rank_layout`).
        pytest.param(
            _openmpi, CYCLIC, _machines(CYCLIC), True, SHARED_A, id="openmpi-cyclic-job"
        ),
        pytest.param(
            _mpich, CYCLIC, _machines(CYCLIC), False, SHARED_A, id="mpich-cyclic"
        ),
        pytest.param(
            _openmpi,
            PODS,
            [Host(name, "boot-0") for name in PODS],
            False,
            "ranks 0 and 2 run on one host, pod-0 and pod-1, under node indices 0 "
            f"and 1; {_needs(2)}",
            id="openmpi-pods-of-one-machine",
        ),
        pytest.param(
            # The real host of every thread rank, this one machine.
            _openmpi,
            BLOCKS,
            None,
            False,
            f"ranks 0 and 2 run on one host, {socket.gethostname()}, under node "
            f"indices 0 and 1; {_needs(2)}",
            id="openmpi-two-nodes-on-this-machine",
        ),
        pytest.param(
            _pmix,
            BLOCKS,
            _machines(BLOCKS),
            False,
            f"node 0 holds rank 0 on A and rank 2 on B; {_needs(4)}; under PMIx, "
            "set PRISM_LOCAL_WORLD_SIZE to the number of ranks on each host and "
            "PRISM_LOCAL_RANK to each rank's place on its host",
            id="pmix-one-node-on-two-hosts",
        ),
    ],
)
def test_an_mpi_placement_off_the_node_blocks_exits_2_before_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    env: MpiEnv,
    names: list[str],
    hosts: list[Host] | None,
    job: bool,
    found: str,
) -> None:
    """Hosts dealt round robin over 4 ranks, two node indices on one machine, or
    one node index on two hosts break the placement that every rank's node index
    and local rank assume, so every rank exits 2 with kind `context_conflict`
    naming the ranks that break it and the placement PRISM supports, before any
    rank starts setup, with no workdir on the target and no record. Two containers
    of one machine are one host whatever their hostnames."""
    if hosts is not None:
        _place(monkeypatch, hosts)
    spec = JobSpec(
        job_id="0123456789ab",
        scenario="selftest.sleep",
        params=SLEEP,
        target=str(tmp_path / "target"),
        ranks=4,
        repeat_index=0,
    )
    codes, errors = _ranks(
        tmp_path,
        "selftest.sleep",
        SLEEP,
        lambda rank, rdzv: env(rank, names, rdzv),
        spec if job else None,
    )
    assert (codes, errors) == ({r: 2 for r in range(4)}, dict.fromkeys(range(4), found))
    assert list((tmp_path / "target").iterdir()) == []
    assert not (tmp_path / "out").exists()
    assert "setup start" not in capsys.readouterr().err


def test_an_mpi_block_placement_pairs_each_cross_node_rank_with_another_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenMPI's default placement by slot puts ranks 0 and 1 on host A and ranks 2
    and 3 on host B, so the job runs, and coord.pingpong under `cross_node` pairs
    each rank with a rank of the other host."""

    def nfs(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(update={"fs_type": "nfs"})

    monkeypatch.setattr(coord, "target_info", nfs)
    runner_mounts(monkeypatch, lambda path: ("nfs", nfs(path).mount_options))
    _place(monkeypatch, _machines(BLOCKS))
    pairs: dict[int, int] = {}
    real = coord.partner

    def spy(rank: RankContext, pairing: coord.Pairing) -> int:
        pairs[rank.rank] = real(rank, pairing)
        return pairs[rank.rank]

    monkeypatch.setattr(coord, "partner", spy)
    codes, errors = _ranks(
        tmp_path,
        "coord.pingpong",
        {"pairing": "cross_node", "rounds": 2, "timeout_s": 10},
        lambda rank, rdzv: _openmpi(rank, BLOCKS, rdzv),
    )
    assert (codes, errors) == ({r: 0 for r in range(4)}, {})
    assert {r: (BLOCKS[r], BLOCKS[p]) for r, p in pairs.items()} == {
        0: ("A", "B"),
        1: ("A", "B"),
        2: ("B", "A"),
        3: ("B", "A"),
    }


def test_machines_whose_boot_id_reads_empty_are_told_apart_by_hostname(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where the boot id file of hosts A and B reads empty, as one masked with
    /dev/null does, the real `host_of` tells them apart by hostname, so OpenMPI's
    block placement over them runs."""
    monkeypatch.setattr(context, "BOOT_ID", Path("/dev/null"))
    # Only host_of reads the stand-in, so the rest of the run keeps this machine's
    # hostname.
    monkeypatch.setattr(
        context, "socket", SimpleNamespace(gethostname=lambda: BLOCKS[thread_rank()])
    )
    codes, errors = _ranks(
        tmp_path,
        "selftest.sleep",
        SLEEP,
        lambda rank, rdzv: _openmpi(rank, BLOCKS, rdzv),
    )
    assert (codes, errors) == ({r: 0 for r in range(4)}, {})


def test_an_mpi_job_on_one_host_runs_as_one_node(tmp_path: Path) -> None:
    """mpirun on one host gives every rank the local world of all 4, so the job is
    one node on this machine's real host, and it runs."""
    codes, errors = _ranks(
        tmp_path,
        "selftest.sleep",
        SLEEP,
        lambda rank, rdzv: _openmpi(rank, ["h"] * 4, rdzv),
    )
    assert (codes, errors) == ({r: 0 for r in range(4)}, {})


@pytest.mark.parametrize(
    "env",
    [
        pytest.param(_launch, id="prism-launch-nodes"),
        pytest.param(_slurm_cyclic, id="slurm-cyclic"),
        pytest.param(_torchrun, id="torchrun"),
    ],
)
def test_a_launch_outside_mpi_runs_no_host_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env: Env
) -> None:
    """`prism launch --nodes 2`, an `srun -m cyclic` step, and torchrun each put
    two nodes on this one machine, and each job runs with no host check and so no
    collective of one, since Slurm and torchrun name each rank's node and
    `prism launch` places its ranks in blocks."""
    checked: list[str] = []
    real = runner._check_hosts

    def spy(comm: Comm, rank: RankContext) -> None:
        checked.append(rank.launcher)
        real(comm, rank)

    monkeypatch.setattr(runner, "_check_hosts", spy)
    codes, errors = _ranks(tmp_path, "selftest.sleep", SLEEP, env)
    assert (codes, errors, checked) == ({r: 0 for r in range(4)}, {}, [])
