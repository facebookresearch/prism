# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`RankContext.resolve` over every launcher environment, their precedence, Slurm
steps inside larger allocations and under cyclic placement, the Slurm batch script
as one local rank, and the environments it rejects as `context_conflict`, then
`host_of` and the placements of ranks on hosts that `placement_error` rejects."""

import socket
from pathlib import Path

import pytest

from prism_bench.dist import context
from prism_bench.dist.context import (
    ContextConflict,
    Host,
    RankContext,
    host_of,
    placement_error,
)
from prism_bench.scenarios.coord import partner

# `srun -N4 -n16`, the first step of its job.
SLURM = {
    "SLURM_PROCID": "5",
    "SLURM_NTASKS": "16",
    "SLURM_LOCALID": "1",
    "SLURM_NODEID": "1",
    "SLURM_JOB_NODELIST": "gpu[001-004]",
    "SLURM_JOB_ID": "4242",
    "SLURM_STEP_ID": "0",
    "SLURM_STEP_NODELIST": "gpu[001-004]",
    "SLURM_STEP_TASKS_PER_NODE": "4(x4)",
}
# `srun -N1 -n2` on node1 of the allocation node[0-1], as slurmstepd sets it:
# SLURM_JOB_NODELIST still names the allocation, while SLURM_NODEID counts within
# the step.
STEP = {
    "SLURM_PROCID": "1",
    "SLURM_NTASKS": "2",
    "SLURM_LOCALID": "1",
    "SLURM_NODEID": "0",
    "SLURM_JOB_NODELIST": "node[0-1]",
    "SLURM_JOB_ID": "10",
    "SLURM_STEP_ID": "1",
    "SLURM_STEP_NODELIST": "node1",
    "SLURM_STEP_NUM_NODES": "1",
    "SLURM_STEP_NUM_TASKS": "2",
    "SLURM_STEP_TASKS_PER_NODE": "2",
    "SLURM_TASKS_PER_NODE": "2",
}
TORCHRUN = {
    "TORCHELASTIC_RUN_ID": "job7",
    "RANK": "5",
    "WORLD_SIZE": "8",
    "LOCAL_RANK": "1",
    "LOCAL_WORLD_SIZE": "4",
    "GROUP_RANK": "1",
    "MASTER_ADDR": "10.1.2.3",
    "MASTER_PORT": "29500",
}
OVERRIDE = {"PRISM_RANK": "1", "PRISM_WORLD_SIZE": "2"}
RDZV = {"PRISM_RDZV": "127.0.0.1:29600"}


def env(text: str) -> dict[str, str]:
    return dict(pair.split("=", 1) for pair in text.split())


OPENMPI = env(
    "OMPI_COMM_WORLD_RANK=3 OMPI_COMM_WORLD_SIZE=8 "
    "OMPI_COMM_WORLD_LOCAL_RANK=3 OMPI_COMM_WORLD_LOCAL_SIZE=4"
)
MPICH = env("PMI_RANK=6 PMI_SIZE=8 MPI_LOCALRANKID=2 MPI_LOCALNRANKS=4")
PMIX = env("PMIX_RANK=2 PRISM_WORLD_SIZE=4")
ENV = env(
    "RANK=2 WORLD_SIZE=4 LOCAL_RANK=2 LOCAL_WORLD_SIZE=4 "
    "MASTER_ADDR=127.0.0.1 MASTER_PORT=29511"
)


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        pytest.param(
            SLURM,
            RankContext(
                5, 16, 1, 4, 1, 4, "slurm", ("gpu001", 29555), "4242", "4242.0"
            ),
            id="slurm",
        ),
        pytest.param(
            SLURM | {"PRISM_PORT": "30001"},
            RankContext(
                5, 16, 1, 4, 1, 4, "slurm", ("gpu001", 30001), "4242", "4242.0"
            ),
            id="slurm_prism_port",
        ),
        pytest.param(
            SLURM | {"MASTER_ADDR": "10.0.0.5", "MASTER_PORT": "29511"},
            RankContext(
                5, 16, 1, 4, 1, 4, "slurm", ("10.0.0.5", 29511), "4242", "4242.0"
            ),
            id="slurm_master_addr",
        ),
        pytest.param(
            SLURM | {"MASTER_ADDR": "10.0.0.5"},
            RankContext(
                5, 16, 1, 4, 1, 4, "slurm", ("gpu001", 29555), "4242", "4242.0"
            ),
            id="slurm_master_addr_alone",
        ),
        pytest.param(
            # `srun -m cyclic` deals ranks round-robin, so SLURM_PROCID 1 is the
            # first rank of node 1, rank 4 once ranks are numbered by node.
            SLURM | {"SLURM_PROCID": "1", "SLURM_LOCALID": "0", "SLURM_NODEID": "1"},
            RankContext(
                4, 16, 0, 4, 1, 4, "slurm", ("gpu001", 29555), "4242", "4242.0"
            ),
            id="slurm_cyclic",
        ),
        pytest.param(
            STEP,
            RankContext(1, 2, 1, 2, 0, 1, "slurm", ("node1", 29555), "10", "10.1"),
            id="slurm_step_in_larger_allocation",
        ),
        pytest.param(
            TORCHRUN,
            RankContext(
                5,
                8,
                1,
                4,
                1,
                2,
                "torchrun",
                ("10.1.2.3", 29555),
                "job7",
                "job7@10.1.2.3:29500",
            ),
            id="torchrun",
        ),
        pytest.param(
            TORCHRUN | {"PRISM_PORT": "30001"},
            RankContext(
                5,
                8,
                1,
                4,
                1,
                2,
                "torchrun",
                ("10.1.2.3", 30001),
                "job7",
                "job7@10.1.2.3:29500",
            ),
            id="torchrun_prism_port",
        ),
        pytest.param(
            OPENMPI | RDZV,
            RankContext(3, 8, 3, 4, 0, 2, "openmpi", ("127.0.0.1", 29600), None),
            id="openmpi",
        ),
        pytest.param(
            env(
                "OMPI_COMM_WORLD_RANK=0 OMPI_COMM_WORLD_SIZE=1 "
                "OMPI_COMM_WORLD_LOCAL_RANK=0 OMPI_COMM_WORLD_LOCAL_SIZE=1"
            ),
            RankContext(0, 1, 0, 1, 0, 1, "openmpi", None, None),
            id="openmpi_world1_no_rdzv",
        ),
        pytest.param(
            MPICH | RDZV,
            RankContext(6, 8, 2, 4, 1, 2, "mpich", ("127.0.0.1", 29600), None),
            id="mpich",
        ),
        pytest.param(
            PMIX | RDZV,
            RankContext(2, 4, 2, 4, 0, 1, "pmix", ("127.0.0.1", 29600), None),
            id="pmix",
        ),
        pytest.param(
            ENV,
            RankContext(2, 4, 2, 4, 0, 1, "env", ("127.0.0.1", 29511), None),
            id="env",
        ),
        pytest.param(
            env(
                "RANK=5 WORLD_SIZE=8 LOCAL_RANK=1 LOCAL_WORLD_SIZE=4 "
                "PRISM_RDZV=10.1.2.3:29600"
            ),
            RankContext(5, 8, 1, 4, 1, 2, "env", ("10.1.2.3", 29600), None),
            id="env_multinode",
        ),
        pytest.param(
            {}, RankContext(0, 1, 0, 1, 0, 1, "local", None, None), id="local"
        ),
        pytest.param(
            SLURM | TORCHRUN,
            RankContext(
                5,
                8,
                1,
                4,
                1,
                2,
                "torchrun",
                ("10.1.2.3", 29555),
                "job7",
                "job7@10.1.2.3:29500",
            ),
            id="torchrun_over_slurm",
        ),
        pytest.param(
            SLURM | OVERRIDE | {"PRISM_RDZV": "127.0.0.1:29700"},
            RankContext(1, 2, 1, 2, 0, 1, "env", ("127.0.0.1", 29700), None),
            id="override_over_slurm",
        ),
        pytest.param(
            SLURM | {"PMIX_RANK": "5", "RANK": "0"},
            RankContext(
                5, 16, 1, 4, 1, 4, "slurm", ("gpu001", 29555), "4242", "4242.0"
            ),
            id="slurm_over_pmix_and_rank",
        ),
        pytest.param(
            TORCHRUN | {"PRISM_RDZV": "10.0.0.9:30000"},
            RankContext(
                5,
                8,
                1,
                4,
                1,
                2,
                "torchrun",
                ("10.0.0.9", 30000),
                "job7",
                "job7@10.1.2.3:29500",
            ),
            id="torchrun_rdzv",
        ),
        pytest.param(
            SLURM
            | {
                "PRISM_RDZV": "10.0.0.9:30000",
                "MASTER_ADDR": "10.0.0.5",
                "MASTER_PORT": "29511",
            },
            RankContext(
                5, 16, 1, 4, 1, 4, "slurm", ("10.0.0.9", 30000), "4242", "4242.0"
            ),
            id="slurm_rdzv",
        ),
        pytest.param(
            env(
                "PRISM_RANK=5 PRISM_WORLD_SIZE=8 PRISM_LOCAL_RANK=1 "
                "PRISM_LOCAL_WORLD_SIZE=4"
            )
            | RDZV,
            RankContext(5, 8, 1, 4, 1, 2, "env", ("127.0.0.1", 29600), None),
            id="override_local",
        ),
        pytest.param(
            OVERRIDE | {"PRISM_RDZV": "[::1]:29700"},
            RankContext(1, 2, 1, 2, 0, 1, "env", ("::1", 29700), None),
            id="rdzv_ipv6",
        ),
    ],
)
def test_resolve_table(environ: dict[str, str], expected: RankContext) -> None:
    assert RankContext.resolve(environ) == expected


@pytest.mark.parametrize(
    ("environ", "token"),
    [
        pytest.param(SLURM | {"SLURM_STEP_ID": "3"}, "4242.3", id="slurm_step"),
        pytest.param(TORCHRUN, "job7@10.1.2.3:29500", id="torchrun"),
        pytest.param(
            OPENMPI | RDZV | {"PMIX_NAMESPACE": "prterun-h1-77@1"},
            "prterun-h1-77@1",
            id="openmpi",
        ),
        pytest.param(PMIX | RDZV | {"PMIX_NAMESPACE": "ns9"}, "ns9", id="pmix"),
        pytest.param(OPENMPI | RDZV, None, id="openmpi_without_namespace"),
        pytest.param(MPICH | RDZV | {"PMIX_NAMESPACE": "ns9"}, None, id="mpich"),
        pytest.param(ENV, None, id="env"),
        pytest.param(
            SLURM | {"SLURM_STEP_ID": "3", "PRISM_JOB_TOKEN": "mine"},
            "mine",
            id="prism_job_token_over_slurm",
        ),
        pytest.param(ENV | {"PRISM_JOB_TOKEN": "mine"}, "mine", id="env_token"),
    ],
)
def test_job_token_names_the_launchers_job(
    environ: dict[str, str], token: str | None
) -> None:
    """The step id tells two srun steps of one allocation apart, and the master's
    port two torchrun jobs on one host whose run id is the default `none`.
    `PRISM_JOB_TOKEN` wins over every launcher."""
    assert RankContext.resolve(environ).job_token == token


# An sbatch script with no srun, as sbatch(1) sets it: SLURM_PROCID 0, no
# SLURM_STEP_ID, and SLURM_NTASKS only under --ntasks.
BATCH = {
    "SLURM_PROCID": "0",
    "SLURM_LOCALID": "0",
    "SLURM_NODEID": "0",
    "SLURM_JOB_NODELIST": "gpu[001-002]",
    "SLURM_JOB_ID": "4242",
}
# `srun -N2 -n8`, the first step of its job.
SRUN_STEP = BATCH | {
    "SLURM_PROCID": "3",
    "SLURM_LOCALID": "3",
    "SLURM_NTASKS": "8",
    "SLURM_STEP_ID": "0",
    "SLURM_STEP_NODELIST": "gpu[001-002]",
    "SLURM_STEP_TASKS_PER_NODE": "4(x2)",
}
LOCAL = RankContext(0, 1, 0, 1, 0, 1, "local", None, None)


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        pytest.param(BATCH, LOCAL, id="batch"),
        pytest.param(BATCH | {"SLURM_NTASKS": "8"}, LOCAL, id="batch_ntasks"),
        # Slurm's batch, extern, and interactive steps take ids from 0xfffffff0 up.
        pytest.param(
            BATCH | {"SLURM_NTASKS": "8", "SLURM_STEP_ID": "4294967280"},
            LOCAL,
            id="reserved_step_id",
        ),
        pytest.param(
            BATCH | ENV,
            RankContext(2, 4, 2, 4, 0, 1, "env", ("127.0.0.1", 29511), None),
            id="batch_then_env",
        ),
        pytest.param(
            SRUN_STEP,
            RankContext(3, 8, 3, 4, 0, 2, "slurm", ("gpu001", 29555), "4242", "4242.0"),
            id="srun_step",
        ),
        pytest.param(
            SRUN_STEP | {"SLURM_STEP_ID": "4294967279"},
            RankContext(
                3, 8, 3, 4, 0, 2, "slurm", ("gpu001", 29555), "4242", "4242.4294967279"
            ),
            id="last_normal_step_id",
        ),
    ],
)
def test_slurm_rank_needs_an_srun_step(
    environ: dict[str, str], expected: RankContext
) -> None:
    """The batch script is one process, not rank 0 of `SLURM_NTASKS`, so it falls
    through to the next source or to one local rank."""
    assert RankContext.resolve(environ) == expected


def test_malformed_srun_step_raises() -> None:
    environ = {k: v for k, v in SRUN_STEP.items() if k != "SLURM_NTASKS"}
    with pytest.raises(ContextConflict) as info:
        RankContext.resolve(environ)
    assert str(info.value) == "SLURM_PROCID is set but SLURM_NTASKS is missing"


def test_slurm_cyclic_step_pairs_cross_node_ranks_on_two_nodes() -> None:
    # `srun -m cyclic -N2 -n4` deals SLURM_PROCID round robin over node[0-1].
    step = STEP | {
        "SLURM_NTASKS": "4",
        "SLURM_STEP_NODELIST": "node[0-1]",
        "SLURM_STEP_TASKS_PER_NODE": "2(x2)",
    }
    ranks = [
        RankContext.resolve(
            step
            | {
                "SLURM_PROCID": str(p),
                "SLURM_NODEID": str(p % 2),
                "SLURM_LOCALID": str(p // 2),
            }
        )
        for p in range(4)
    ]
    node = {r.rank: r.node_rank for r in ranks}
    partner_nodes = [node[partner(r, "cross_node")] for r in ranks]
    assert ([(r.rank, r.node_rank) for r in ranks], partner_nodes) == (
        [(0, 0), (2, 1), (1, 0), (3, 1)],
        [1, 0, 1, 0],
    )


RDZV_ADDR = ("127.0.0.1", 29600)
# Every source in precedence order, highest first, with its context once PRISM_RDZV
# is set.
PRECEDENCE = [
    (OVERRIDE, RankContext(1, 2, 1, 2, 0, 1, "env", RDZV_ADDR, None)),
    (
        TORCHRUN,
        RankContext(
            5, 8, 1, 4, 1, 2, "torchrun", RDZV_ADDR, "job7", "job7@10.1.2.3:29500"
        ),
    ),
    (SLURM, RankContext(5, 16, 1, 4, 1, 4, "slurm", RDZV_ADDR, "4242", "4242.0")),
    (OPENMPI, RankContext(3, 8, 3, 4, 0, 2, "openmpi", RDZV_ADDR, None)),
    (MPICH, RankContext(6, 8, 2, 4, 1, 2, "mpich", RDZV_ADDR, None)),
    (PMIX, RankContext(2, 4, 2, 4, 0, 1, "pmix", RDZV_ADDR, None)),
    (ENV, RankContext(2, 4, 2, 4, 0, 1, "env", RDZV_ADDR, None)),
]


@pytest.mark.parametrize(
    "first",
    range(len(PRECEDENCE)),
    ids=["override", "torchrun", "slurm", "openmpi", "mpich", "pmix", "env"],
)
def test_resolve_precedence(first: int) -> None:
    """Source `first` wins over every source below it set at the same time."""
    environ = dict(RDZV)
    # Merge lowest first, so a variable two sources share, such as RANK under
    # torchrun and the env contract, keeps the winner's value.
    for source, _ in reversed(PRECEDENCE[first:]):
        environ |= source
    assert RankContext.resolve(environ) == PRECEDENCE[first][1]


@pytest.mark.parametrize(
    ("environ", "message"),
    [
        pytest.param(
            env(
                "RANK=4 WORLD_SIZE=4 LOCAL_RANK=0 LOCAL_WORLD_SIZE=4 "
                "MASTER_ADDR=127.0.0.1 MASTER_PORT=29500"
            ),
            "launcher env: RANK=4 is not below WORLD_SIZE=4",
            id="rank_out_of_range",
        ),
        pytest.param(
            SLURM | {"SLURM_PROCID": "16"},
            "launcher slurm: SLURM_PROCID=16 is not below SLURM_NTASKS=16",
            id="slurm_rank_out_of_range",
        ),
        pytest.param(
            {"RANK": "0"}, "RANK is set but WORLD_SIZE is missing", id="rank_alone"
        ),
        pytest.param(
            SLURM | {"SLURM_NTASKS": "6"},
            "SLURM_STEP_TASKS_PER_NODE='4(x4)' does not place SLURM_NTASKS=6 evenly "
            "over the 4 nodes of SLURM_STEP_NODELIST",
            id="slurm_uneven",
        ),
        pytest.param(
            STEP
            | {
                "SLURM_NTASKS": "4",
                "SLURM_STEP_NODELIST": "node[0-1]",
                "SLURM_STEP_TASKS_PER_NODE": "3,1",
            },
            "SLURM_STEP_TASKS_PER_NODE='3,1' does not place SLURM_NTASKS=4 evenly "
            "over the 2 nodes of SLURM_STEP_NODELIST",
            id="slurm_step_uneven",
        ),
        pytest.param(
            STEP | {"SLURM_STEP_TASKS_PER_NODE": "2(x"},
            "SLURM_STEP_TASKS_PER_NODE='2(x' is not a list of task counts such as "
            "2(x3),1",
            id="slurm_step_tasks_malformed",
        ),
        pytest.param(
            SLURM | {"SLURM_NODEID": "4"},
            "launcher slurm: node rank 4 is not below node count 4",
            id="slurm_node_out_of_range",
        ),
        pytest.param(
            SLURM | {"SLURM_STEP_NODELIST": "gpu[001-003"},
            "SLURM_STEP_NODELIST: malformed hostlist 'gpu[001-003'",
            id="slurm_nodelist",
        ),
        pytest.param(
            {k: v for k, v in TORCHRUN.items() if k != "GROUP_RANK"},
            "TORCHELASTIC_RUN_ID is set but GROUP_RANK is missing",
            id="torchrun_partial",
        ),
        pytest.param(
            {k: v for k, v in TORCHRUN.items() if k != "MASTER_ADDR"},
            "TORCHELASTIC_RUN_ID is set but MASTER_ADDR is missing",
            id="torchrun_no_master_addr",
        ),
        pytest.param(
            {k: v for k, v in TORCHRUN.items() if k != "MASTER_PORT"},
            "TORCHELASTIC_RUN_ID is set but MASTER_PORT is missing",
            id="torchrun_no_master_port",
        ),
        pytest.param(
            {"PRISM_RANK": "1"},
            "PRISM_RANK is set but PRISM_WORLD_SIZE is missing",
            id="override_alone",
        ),
        pytest.param(
            {"PMIX_RANK": "2"},
            "PMIX_RANK is set but PRISM_WORLD_SIZE is missing",
            id="pmix_alone",
        ),
        pytest.param(
            OVERRIDE | {"PRISM_RDZV": "fd00::1:29700"},
            "PRISM_RDZV='fd00::1:29700' is not host:port, or [addr]:port for an "
            "IPv6 address",
            id="rdzv_bare_ipv6",
        ),
        pytest.param(
            OVERRIDE | {"PRISM_RDZV": "h:65536"},
            "PRISM_RDZV port '65536' is not a TCP port from 1 to 65535",
            id="rdzv_bad_port",
        ),
        pytest.param(
            OVERRIDE,
            "launcher env: world size 2 needs a rendezvous; set PRISM_RDZV=host:port "
            "to where rank 0 listens",
            id="rdzv_missing",
        ),
        pytest.param(
            env("RANK=1 WORLD_SIZE=6 LOCAL_RANK=1 LOCAL_WORLD_SIZE=4 PRISM_RDZV=h:1"),
            "launcher env: world size 6 is not a multiple of local world size 4",
            id="world_not_multiple",
        ),
        pytest.param(
            OVERRIDE | {"PRISM_LOCAL_RANK": "2"},
            "launcher env: local rank 2 is not below local world size 2",
            id="local_rank_out_of_range",
        ),
        pytest.param(
            env("RANK=-1 WORLD_SIZE=4"),
            "RANK='-1' is not a non-negative integer",
            id="not_integer",
        ),
    ],
)
def test_resolve_conflict(environ: dict[str, str], message: str) -> None:
    with pytest.raises(ContextConflict) as info:
        RankContext.resolve(environ)
    assert (info.value.kind.value, info.value.kind.exit_code, info.value.message) == (
        "context_conflict",
        2,
        message,
    )


def test_host_of_reads_the_boot_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The host is this machine's hostname and its kernel's boot id, or the
    hostname again where the kernel gives no boot id or the file reads empty, as
    one masked with /dev/null does."""
    boot = tmp_path / "boot_id"
    boot.write_text("4f1c2a9e-0b7d-4c55-9a43-5c2f1e6d7b80\n")
    name = socket.gethostname()
    found: list[Host] = []
    for path in [boot, tmp_path / "missing", Path("/dev/null")]:
        monkeypatch.setattr(context, "BOOT_ID", path)
        found.append(host_of())
    assert found == [
        Host(name, "4f1c2a9e-0b7d-4c55-9a43-5c2f1e6d7b80"),
        Host(name, name),
        Host(name, name),
    ]


def test_clock_domain_reads_the_boot_id_and_time_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boot = tmp_path / "boot_id"
    boot.write_text("4f1c2a9e-0b7d-4c55-9a43-5c2f1e6d7b80\n")
    time_ns = tmp_path / "time"
    time_ns.symlink_to("time:[4026531834]")
    missing = tmp_path / "missing"
    empty = tmp_path / "empty"
    empty.touch()
    monkeypatch.setattr(socket, "gethostname", lambda: "node1")
    monkeypatch.setattr(context, "BOOT_ID", boot)
    monkeypatch.setattr(context, "TIME_NS", time_ns, raising=False)
    assert context.clock_domain() == (
        "node1 4f1c2a9e-0b7d-4c55-9a43-5c2f1e6d7b80 time:[4026531834]"
    )

    monkeypatch.setattr(context, "TIME_NS", missing)
    assert context.clock_domain() == "node1 4f1c2a9e-0b7d-4c55-9a43-5c2f1e6d7b80"
    monkeypatch.setattr(context, "TIME_NS", empty)
    assert context.clock_domain() is None

    monkeypatch.setattr(context, "TIME_NS", time_ns)
    monkeypatch.setattr(context, "BOOT_ID", empty)
    assert context.clock_domain() is None
    monkeypatch.setattr(context, "BOOT_ID", missing)
    assert context.clock_domain() is None

    invalid_boot_id = tmp_path / "invalid_boot_id"
    invalid_boot_id.write_bytes(b"\xff\xfe\n")
    monkeypatch.setattr(context, "BOOT_ID", invalid_boot_id)
    assert context.clock_domain() is None


def _placed(*ranks: tuple[str, str, int, int]) -> list[tuple[Host, int, int]]:
    return [(Host(name, boot), node, local) for name, boot, node, local in ranks]


NEEDS = (
    "PRISM places rank r on node r // 2 as local rank r % 2, each node on a host of "
    "its own, as mpirun's default mapping fills each host before the next, and not "
    "round robin as under --map-by node"
)


@pytest.mark.parametrize(
    ("placed", "found"),
    [
        pytest.param(
            _placed(
                ("h1", "b1", 0, 0),
                ("h1", "b1", 0, 1),
                ("h2", "b2", 1, 0),
                ("h2", "b2", 1, 1),
            ),
            None,
            id="blocks",
        ),
        pytest.param(
            # mpirun --map-by node: node r // 2, with OpenMPI's local rank.
            _placed(
                ("h1", "b1", 0, 0),
                ("h2", "b2", 0, 0),
                ("h1", "b1", 1, 1),
                ("h2", "b2", 1, 1),
            ),
            f"ranks 0 and 2 run on one host, h1, under node indices 0 and 1; {NEEDS}",
            id="round-robin",
        ),
        pytest.param(
            # Two containers of one machine, each with its own hostname.
            _placed(
                ("pod-0", "b", 0, 0),
                ("pod-0", "b", 0, 1),
                ("pod-1", "b", 1, 0),
                ("pod-1", "b", 1, 1),
            ),
            "ranks 0 and 2 run on one host, pod-0 and pod-1, under node indices 0 "
            f"and 1; {NEEDS}",
            id="containers-of-one-machine",
        ),
        pytest.param(
            _placed(
                ("h1", "b1", 0, 0),
                ("h2", "b2", 0, 1),
                ("h3", "b3", 1, 0),
                ("h4", "b4", 1, 1),
            ),
            f"node 0 holds rank 0 on h1 and rank 1 on h2; {NEEDS}",
            id="node-on-two-hosts",
        ),
        pytest.param(
            _placed(
                ("h", "b1", 0, 0),
                ("h", "b2", 0, 1),
                ("g", "b3", 1, 0),
                ("g", "b3", 1, 1),
            ),
            f"node 0 holds rank 0 on h with boot id b1 and rank 1 on h with boot id "
            f"b2; {NEEDS}",
            id="two-machines-of-one-hostname",
        ),
        pytest.param(
            # Under PMIx, a wrapper that sets PRISM_LOCAL_RANK 0 on every rank.
            _placed(
                ("h1", "b1", 0, 0),
                ("h1", "b1", 0, 0),
                ("h2", "b2", 1, 0),
                ("h2", "b2", 1, 0),
            ),
            f"rank 1 is local rank 0 of node 0, not local rank 1 of node 0; {NEEDS}",
            id="local-ranks-off-the-blocks",
        ),
    ],
)
def test_placement_error(
    placed: list[tuple[Host, int, int]], found: str | None
) -> None:
    """Ranks placed in blocks of 2 per host pass, a host under two node indices
    leads the words, then a node on two hosts, then a local rank off the blocks."""
    assert placement_error(placed, 2) == found
