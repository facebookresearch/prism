# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Each `agent_scaling` row states in words what its level 1 cell held fixed:
the step, think, workload, placement, effective CPUs, mount, client, and
build, copied from the records."""

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from support.policy import UNMOVED
from support.records import T0, make_phase, make_record

from prism_bench.record import NodeFacts, NodeMount, RunRecord
from prism_bench.summary import AgentScalingRow, _cpu_span, _held_line, build_summary

SECOND = 10**9
OWN_CGROUP = {
    "busy_pct": 1.0,
    "cpus": 112,
    "allowed_cpus": 112,
    "cpu_max": {"quota_us": None, "period_us": 100000},
    "cgroup": "0::/job",
    **UNMOVED,
}
"""The raw `cpu` doc of a rank with 112 CPUs that read its own cgroup's limits
only, so its allocation is unknown."""
SEEN_ALL = {**OWN_CGROUP, "cpus": 56, "allowed_cpus": 56, "cpu_max_ancestors": []}
"""The raw `cpu` doc of a rank with 56 CPUs that read every cgroup above it."""
HELD = {
    "num_files": 1000,
    "total_bytes": 16 * 2**20,
    "files_per_dir": 1000,
    "start_method": "copy",
    "share": "private",
    "search": "pick",
    "search_files": 20,
    "edit_files": 2,
    "note_size": 256,
    "peer_reads": 0,
    "duration_s": 60.0,
    "think_ms": 0.0,
    "iterations": 7000,
}
NFS_OPTIONS = {
    "rw": "",
    "relatime": "",
    "vers": "4.2",
    "rsize": "262144",
    "wsize": "262144",
    "namlen": "255",
    "hard": "",
    "proto": "tcp",
    "nconnect": "2",
    "timeo": "600",
    "retrans": "2",
    "sec": "sys",
    "clientaddr": "10.0.0.2",
    "local_lock": "none",
    "addr": "10.0.0.1",
}
CLIENT = "CPU X, 112 CPUs, kernel 6.0.0-test"
BUILD = "agent.session v7, prism 0.1.0.dev0 e83ae4b47625"
TIMERS = {
    "acregmin": "3",
    "acregmax": "60",
    "acdirmin": "30",
    "acdirmax": "60",
    "lookupcache": "all",
    "hard": "",
}


def sweep(
    params: dict[str, Any],
    cpus: tuple[dict[str, Any] | None, ...] = (OWN_CGROUP,),
    fs_type: str = "ext4",
    options: tuple[dict[str, str], ...] = ({"rw": ""},),
    effective: dict[str, str] | None = None,
    kernels: tuple[str | None, ...] = ("6.0.0-test",),
    facts: tuple[bool, ...] = (True,),
    digests: tuple[str | None, ...] = ("e83ae4b47625",),
    bundles: tuple[str | None, ...] = (None,),
) -> AgentScalingRow:
    """Return the one row of a 1 and 2 agent sweep of 3 repeats each, with
    `params`, on a mount of `fs_type` with node 0's `effective_options`
    `effective`. Repeat i of a level has the mount options
    `options[i % len(options)]`, runs on a client with kernel
    `kernels[i % len(kernels)]`, or records no client facts when
    `facts[i % len(facts)]` is false, and its rank's raw doc gives
    `cpus[i % len(cpus)]`, or it has no raw file when that is None. Its record
    names its scenario version, the source digest `digests[i % len(digests)]`,
    and the bundle digest `bundles[i % len(bundles)]`, or none of them when
    the source digest is None."""
    records: list[RunRecord] = []
    raws: dict[str, dict[str, list[Any]]] = {}
    for i, agents in enumerate((1, 2)):
        for repeat in range(3):
            start = T0 + timedelta(minutes=3 * i + repeat)
            phase = make_phase(
                [(0, 60 * SECOND, 0, 1500 * agents)], name="steady", started_at=start
            )
            r = make_record(
                phase,
                scenario="agent.session",
                params={**params, "agents_per_rank": agents},
                started_at=start,
                fs_type=fs_type,
                path="/mnt/shared",
            )
            client = NodeFacts(
                node=0,
                kernel=kernels[repeat % len(kernels)],
                cpu_model="CPU X",
                cpus=112,
                mem_total_bytes=None,
                nic_speeds_mbps={},
                mounts=[
                    NodeMount(source="srv:/x", options={}, effective_options=effective)
                ],
            )
            r = r.model_copy(
                update={
                    "node_facts": [client] if facts[repeat % len(facts)] else None,
                    "target": r.target.model_copy(
                        update={"mount_options": options[repeat % len(options)]}
                    ),
                }
            )
            if (digest := digests[repeat % len(digests)]) is not None:
                tool = {
                    "version": "0.1.0.dev0",
                    "source_digest": digest,
                    "bundle_digest": bundles[repeat % len(bundles)],
                }
                r = r.model_copy(
                    update={
                        "scenario_version": 7,
                        "tool": r.tool.model_copy(update=tool),
                    }
                )
            if (cpu := cpus[repeat % len(cpus)]) is not None:
                raws[r.run_id] = {
                    "steady": [{"agent_ops": [1500] * agents, "cpu": cpu}]
                }
            records.append(r)
    (row,) = build_summary(records, raws=raws).agent_scaling
    return row


def test_held_line_nfs() -> None:
    """The short line keeps the step, think, file count, size, share, peer
    reads, placement, and effective CPUs, and the full line adds every
    workload word, the mount options but the server addresses with the
    attribute cache timers of `effective_options`, the client, and the
    build."""
    held = sweep(HELD, fs_type="nfs4", options=(NFS_OPTIONS,), effective=TIMERS).held
    assert held is not None
    assert held.short == (
        "held: closed-loop synthetic step · think 0 · 1,000 files · 16 MiB · private"
        " · peer reads 0 · 1 rank/node · effective CPUs unknown: own cgroup only"
        " (allowed 112)"
    )
    assert held.text == (
        "held: closed-loop synthetic step · think 0 · 1,000 files · 16 MiB"
        " · 1 directory · private · copy start · search pick 20 · edit 2"
        " · note 256 B · peer reads 0 · 60 s · 1 rank/node"
        " · effective CPUs unknown: own cgroup only (allowed 112)"
        " · mount nfs4 hard,local_lock=none,namlen=255,nconnect=2,proto=tcp,"
        "relatime,retrans=2,rsize=262144,rw,sec=sys,timeo=600,"
        "vers=4.2,wsize=262144; acdirmax=60,acdirmin=30,acregmax=60,acregmin=3,"
        "lookupcache=all · client CPU X, 112 CPUs, kernel 6.0.0-test"
        " · agent.session v7, prism 0.1.0.dev0 e83ae4b47625"
    )


def test_held_words_of_other_params() -> None:
    """A tree of many directories, a size that no IEC unit divides, think
    time, no time limit, and a search scan, which reads no `search_files`, get
    their own words, and a param away from its default other than `iterations`
    and `seed` reads `<param>=<value>`.
    A record of a build that did not record its scenario version or source
    digest names neither."""
    params = {
        **HELD,
        "files_per_dir": 300,
        "total_bytes": 1536,
        "think_ms": 50.0,
        "duration_s": None,
        "search": "scan",
        "search_files": 10,
        "seed": 5,
        "git_status": True,
        "probes": ["stat", "open"],
    }
    held = sweep(params, digests=(None,)).held
    assert held is not None
    assert (held.think, held.workload, held.build) == (
        "think 50 ms mean, exponential",
        [
            "1,000 files",
            "1,536 B",
            "4 directories of 300",
            "private",
            "copy start",
            "search scan",
            "edit 2",
            "note 256 B",
            "peer reads 0",
            "no time limit",
            "probes=stat,open",
            "git_status=true",
        ],
        "agent.session, prism 0.1.0",
    )


def test_held_words_of_a_tree_profile() -> None:
    """A tree profile and its content take the place of the file count, size,
    and directories, which describe the flat tree the profile replaced."""
    params = {
        k: v for k, v in HELD.items() if k not in ("num_files", "total_bytes")
    } | {"tree_profile": "repo-small@1", "content": "text"}
    held = sweep(params).held
    assert held is not None
    assert held.workload == [
        "tree repo-small@1 text",
        "private",
        "copy start",
        "search pick 20",
        "edit 2",
        "note 256 B",
        "peer reads 0",
        "60 s",
    ]
    assert held.short == (
        "held: closed-loop synthetic step · think 0 · tree repo-small@1 text"
        " · private · peer reads 0 · 1 rank/node · effective CPUs unknown: own"
        " cgroup only (allowed 112)"
    )


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"options": ({"rw": ""}, {"ro": ""})}, ("options differ", CLIENT, BUILD)),
        ({"kernels": ("6.0.0-a", "6.0.0-b")}, ("ext4 rw", "facts differ", BUILD)),
        (
            {"kernels": (None,), "facts": (True, False)},
            ("ext4 rw", "not recorded", BUILD),
        ),
        (
            {"digests": ("e83ae4b47625", "0123456789ab")},
            ("ext4 rw", CLIENT, "builds differ"),
        ),
        ({"bundles": ("5a4b3c2d1e0f",)}, ("ext4 rw", CLIENT, f"{BUILD} 5a4b3c2d1e0f")),
        (
            {"bundles": ("5a4b3c2d1e0f", "0f1e2d3c4b5a")},
            ("ext4 rw", CLIENT, "builds differ"),
        ),
    ],
    ids=[
        "options-differ",
        "facts-differ",
        "facts-not-recorded",
        "builds-differ",
        "bundle",
        "bundles-differ",
    ],
)
def test_held_records_that_differ(
    change: dict[str, Any], expected: tuple[str, str, str]
) -> None:
    """The mount, client, and build of repeats that differ are not worded as
    one, a client without a kernel fact or without facts is not recorded, and
    a run from a deployed bundle names its bundle digest."""
    held = sweep(HELD, **change).held
    assert held is not None
    assert (held.mount, held.client, held.build) == expected


@pytest.mark.parametrize(
    ("cpus", "expected"),
    [
        ((OWN_CGROUP,), "unknown: own cgroup only (allowed 112)"),
        (
            (OWN_CGROUP, {**OWN_CGROUP, "cpus": 56, "allowed_cpus": 56}),
            "unknown: own cgroup only (allowed 56 to 112)",
        ),
        (({**OWN_CGROUP, "cpu_max": None},), "unknown: not readable"),
        ((SEEN_ALL,), "56"),
        ((SEEN_ALL, {**SEEN_ALL, "cpus": 112, "allowed_cpus": 112}), "56 to 112"),
        ((SEEN_ALL, None), "unknown: not recorded"),
    ],
    ids=[
        "own-cgroup",
        "own-cgroup-range",
        "not-readable",
        "known",
        "known-range",
        "not-recorded",
    ],
)
def test_held_effective_cpus(cpus: tuple[dict[str, Any], ...], expected: str) -> None:
    """A cell's `effective_cpus` caveat comes before its value, only a rank
    that read every cgroup above it gives the value, repeats of other allowed
    or effective CPUs give their range, and a repeat without a raw file leaves the value not
    recorded."""
    held = sweep(HELD, cpus=cpus).held
    assert held is not None
    assert held.effective_cpus == expected


def test_effective_cpus_examples_are_the_docs_examples() -> None:
    """docs/summary.md quotes the effective CPUs that these cases print as its
    examples of the held effective CPUs. The docstrings of `_held_line` and
    `_cpu_span` quote the same two values."""
    doc = (Path(__file__).parents[2] / "docs" / "summary.md").read_text()
    for cpus, expected in (
        ((OWN_CGROUP,), "unknown: own cgroup only (allowed 112)"),
        ((SEEN_ALL,), "56"),
        ((SEEN_ALL, {**SEEN_ALL, "cpus": 112, "allowed_cpus": 112}), "56 to 112"),
    ):
        held = sweep(HELD, cpus=cpus).held
        assert held is not None
        assert held.effective_cpus == expected
        assert f"`{held.effective_cpus}`" in doc
    assert "`(allowed 56 to 112)`" in doc
    for func in (_held_line, _cpu_span):
        assert "`56`, or `56 to 112`" in " ".join((func.__doc__ or "").split())


def test_held_line_needs_an_ok_level_1() -> None:
    """A sweep whose level 1 records all failed has no held line."""
    records = []
    for i, agents in enumerate((1, 2)):
        start = T0 + timedelta(minutes=i)
        phase = make_phase([(0, 60 * SECOND, 0, 1500)], name="steady", started_at=start)
        records.append(
            make_record(
                phase,
                scenario="agent.session",
                params={"agents_per_rank": agents},
                started_at=start,
                status="failed" if agents == 1 else "ok",
            )
        )
    raws = {
        r.run_id: {"steady": [{"agent_ops": [1500], "cpu": SEEN_ALL}]} for r in records
    }
    (row,) = build_summary(records, raws=raws).agent_scaling
    assert row.held is None


def test_held_line_fills_defaults() -> None:
    """A record that leaves params out, as one of an older build may, is
    worded with their defaults."""
    held = sweep({"iterations": 7000}, cpus=(SEEN_ALL,)).held
    assert held is not None
    assert held.text == (
        "held: closed-loop synthetic step · think 0 · 1,000 files · 64 MiB"
        " · 1 directory · private · copy start · search pick 20 · edit 2"
        " · note 256 B · peer reads 4 · 300 s · 1 rank/node · effective CPUs 56"
        " · mount ext4 rw · client CPU X, 112 CPUs, kernel 6.0.0-test"
        " · agent.session v7, prism 0.1.0.dev0 e83ae4b47625"
    )


def test_held_line_per_episode() -> None:
    """Each episode of records with `episodes` 2 is its own sweep, held by that
    episode's level 1 cell."""
    records = []
    raws: dict[str, dict[str, list[Any]]] = {}
    for i, agents in enumerate((1, 2)):
        for repeat in range(3):
            start = T0 + timedelta(minutes=2 * (3 * i + repeat))
            phases = [
                make_phase(
                    [(0, 60 * SECOND, 0, 1500 * agents)],
                    name=f"steady-{k}",
                    started_at=start + timedelta(minutes=k),
                )
                for k in (0, 1)
            ]
            r = make_record(
                *phases,
                scenario="agent.session",
                params={**HELD, "episodes": 2, "agents_per_rank": agents},
                started_at=start,
            )
            raws[r.run_id] = {
                f"steady-{k}": [
                    {
                        "agent_ops": [1500] * agents,
                        "cpu": {**SEEN_ALL, "cpus": n, "allowed_cpus": n},
                    }
                ]
                for k, n in ((0, 56), (1, 112))
            }
            records.append(r)
    rows = build_summary(records, raws=raws).agent_scaling
    assert {r.phase: r.held.effective_cpus for r in rows if r.held} == {
        "steady-0": "56",
        "steady-1": "112",
    }
