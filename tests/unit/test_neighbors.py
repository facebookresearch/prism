# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Rank groups within one job: `rank_layout` for a neighbor and a target list, a
target that does not come from the job, a target-list run that gives each target's
ranks their own group, a node sweep under a fake clock, the neighbor effect math, and
neighbor jobs under a fake clock, with a clock error, no end calibration, a late or
straggling neighbor rank, a neighbor target list, a victim verify that sees only its
own pass, the latency samples each role folds before the gather, and raw side file
collisions across passes and file names without a neighbor.
A renaming victim verifies each pass's own files.
A kept `data.read` victim on its own roots reads its first pass's files in each pass."""

import errno
import json
import os
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, Literal
from unittest.mock import patch

import pytest
from support.fakes import NumberedNames
from support.neighbor_runs import run_sleep_with_raw
from support.ranks import run_thread_ranks
from support.records import utc_time

from prism_bench import runner, stats
from prism_bench.clock import FakeClock
from prism_bench.dist.calibrate import calibrate
from prism_bench.dist.comm import connect
from prism_bench.dist.context import RankContext
from prism_bench.errors import ErrorKind, UsageError
from prism_bench.measure import Recorder, SpanKind
from prism_bench.plan.model import JobSpec, NeighborSpec
from prism_bench.record import RunRecord
from prism_bench.runner import neighbor_effect, rank_layout, run_job
from prism_bench.scenarios import REGISTRY, api, load_scenario
from prism_bench.scenarios.base import PhaseSpec, Requirement, RunContext, VerifyContext
from prism_bench.scenarios.data import DataRead, DataReadParams
from prism_bench.scenarios.metadata import ListScenario
from prism_bench.scenarios.selftest import SleepParams, SleepScenario
from prism_bench.stats import LatencyHistogram, LatencySummary, PhaseResult
from prism_bench.storage.cache import CachePolicy


def _job(target: str | list[str], neighbor: NeighborSpec | None = None) -> JobSpec:
    return JobSpec(
        job_id="0123456789ab",
        scenario="selftest.sleep",
        params={},
        target=target,
        ranks=8,
        repeat_index=0,
        neighbor=neighbor,
    )


@pytest.mark.parametrize(
    ("job", "expected"),
    [
        pytest.param(
            _job(
                "/a",
                NeighborSpec(ranks=4, scenario="selftest.sleep", target=["/b", "/c"]),
            ),
            {
                "role": ["victim"] * 4 + ["neighbor"] * 4,
                "group_rank": [0, 1, 2, 3, 0, 1, 2, 3],
                "group_size": [4] * 8,
                "target_index": [0] * 4 + [1] * 4,
            },
            id="separate",
        ),
        pytest.param(
            _job(
                "/a",
                NeighborSpec(
                    ranks=4, scenario="selftest.sleep", placement="same_nodes"
                ),
            ),
            {
                "role": ["victim", "victim", "neighbor", "neighbor"] * 2,
                "group_rank": [0, 1, 0, 1, 2, 3, 2, 3],
                "group_size": [4] * 8,
            },
            id="same",
        ),
        pytest.param(
            _job(["/a", "/b"]),
            {
                "role": ["victim"] * 8,
                "group_rank": [0, 1, 2, 3, 0, 1, 2, 3],
                "group_size": [4] * 8,
                "target_index": [0, 0, 0, 0, 1, 1, 1, 1],
            },
            id="targets",
        ),
    ],
)
def test_rank_layout(job: JobSpec, expected: dict[str, list[Any]]) -> None:
    slots = [
        rank_layout(RankContext(r, 8, r % 4, 4, r // 4, 2, "env", None, None), job)
        for r in range(8)
    ]
    assert {k: [getattr(s, k) for s in slots] for k in expected} == expected


@pytest.mark.parametrize(
    ("target", "job_target", "message"),
    [
        pytest.param(["a", "b"], None, "a target list needs a job", id="list_no_job"),
        pytest.param(
            "a", ["a", "b"], "target is not job 0123456789ab's target", id="not_job"
        ),
    ],
)
def test_target_comes_from_the_job(
    target: str | list[str],
    job_target: list[str] | None,
    message: str,
    tmp_path: Path,
) -> None:
    # `rank_layout` reads the list from the job, so a list from elsewhere would put
    # every rank on its first path.
    job = None
    if job_target is not None:
        job = JobSpec(
            job_id="0123456789ab",
            scenario="data.write",
            params={},
            target=job_target,
            ranks=2,
            repeat_index=0,
        )
    with pytest.raises(UsageError) as raised:
        run_job("data.write", target, {}, tmp_path / "out", environ={}, job=job)
    assert (raised.value.kind.value, raised.value.message) == ("validation", message)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("placement", "message"),
    [
        pytest.param(
            "separate_nodes",
            "separate_nodes needs both rank counts to be multiples of "
            "LOCAL_WORLD_SIZE 2",
            id="separate",
        ),
        pytest.param(
            "same_nodes",
            "same_nodes needs both rank counts to be multiples of the node count 2",
            id="same",
        ),
    ],
)
def test_placement_must_split_the_nodes(
    placement: Literal["separate_nodes", "same_nodes"], message: str, tmp_path: Path
) -> None:
    # 3 victims and 1 neighbor on 2 nodes of 2 ranks fill neither placement.
    neighbor = NeighborSpec(ranks=1, scenario="selftest.sleep", placement=placement)
    job = JobSpec(
        job_id="0123456789ab",
        scenario="selftest.sleep",
        params={"duration_s": 1},
        target=str(tmp_path),
        ranks=4,
        repeat_index=0,
        neighbor=neighbor,
    )
    environ = {
        "PRISM_RANK": "0",
        "PRISM_WORLD_SIZE": "4",
        "PRISM_LOCAL_RANK": "0",
        "PRISM_LOCAL_WORLD_SIZE": "2",
        "PRISM_RDZV": "127.0.0.1:1",
    }
    with pytest.raises(UsageError) as raised:
        run_job(
            "selftest.sleep",
            str(tmp_path),
            {"duration_s": 1},
            tmp_path / "out",
            environ=environ,
            job=job,
        )
    assert (raised.value.kind.value, raised.value.message) == (
        "context_conflict",
        message,
    )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("copies", [0, 1, 2], ids=["empty", "one", "repeated"])
@pytest.mark.parametrize(
    ("placement", "local"),
    [
        pytest.param("separate_nodes", "1", id="separate"),
        pytest.param("same_nodes", "2", id="same"),
    ],
)
def test_neighbor_target_list_needs_two_distinct_paths(
    placement: Literal["separate_nodes", "same_nodes"],
    local: str,
    copies: int,
    tmp_path: Path,
) -> None:
    """A neighbor target list takes the victim's rule of two distinct paths, so
    an empty list, which leaves the neighbor's nodes no path, and a list of one
    path, given once or twice, are refused with kind `validation` before any
    rank connects, under either placement."""
    neighbor = NeighborSpec(
        ranks=1,
        scenario="data.write",
        placement=placement,
        target=[str(tmp_path)] * copies,
    )
    job = JobSpec(
        job_id="0123456789ab",
        scenario="metadata.stat",
        params={"duration_s": 1},
        target=str(tmp_path),
        ranks=2,
        repeat_index=0,
        neighbor=neighbor,
    )
    environ = {
        "PRISM_RANK": "0",
        "PRISM_WORLD_SIZE": "2",
        "PRISM_LOCAL_RANK": "0",
        "PRISM_LOCAL_WORLD_SIZE": local,
        "PRISM_RDZV": "127.0.0.1:1",
    }
    with pytest.raises(UsageError) as raised:
        run_job(
            "metadata.stat",
            str(tmp_path),
            {"duration_s": 1},
            tmp_path / "out",
            environ=environ,
            job=job,
        )
    assert (raised.value.kind.value, raised.value.message) == (
        "validation",
        "a neighbor target list needs two distinct paths",
    )
    assert list(tmp_path.iterdir()) == []


class _Lockstep:
    """A rank's comm whose barrier moves its fake clock, which reads true time plus
    `offset_ns`, up to the latest rank's true time."""

    def __init__(self, comm: Any, clock: FakeClock, offset_ns: int) -> None:
        self.comm = comm
        self.clock = clock
        self.offset_ns = offset_ns

    def barrier(self, timeout_s: float | None = None) -> None:
        now = self.clock.now_ns() - self.offset_ns
        got = self.comm.gather(now)
        self.clock.advance(self.comm.broadcast(None if got is None else max(got)) - now)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.comm, name)


def _run_ranks(
    world_size: int,
    local_world_size: int,
    target: str | list[str],
    scenario: str,
    params: dict[str, Any],
    out: Path,
    fake_clock: bool = False,
    neighbor: NeighborSpec | None = None,
    sleep: Callable[[int, FakeClock, int], None] | None = None,
    code: int = 0,
) -> dict[str, Any]:
    """Run one job on `world_size` thread ranks over loopback sockets, with
    `fake_clock` each on its own `FakeClock` that only its sleeps advance and that
    starts `rank**2` ms ahead of rank 0's, and return the record after every rank
    exits `code`. With `sleep`, rank `r`'s sleep of `ns` calls `sleep(r, clock, ns)`
    instead of advancing its clock by `ns`. A real barrier releases every rank at
    once, so with `fake_clock` each barrier also moves every clock up to the latest
    rank's true time."""
    job = JobSpec(
        job_id="0123456789ab",
        scenario=scenario,
        params=params,
        target=target,
        ranks=world_size,
        repeat_index=0,
        neighbor=neighbor,
    )
    clocks = [FakeClock(rank**2 * 10**6) for rank in range(world_size)]

    def rank_main(rank: int, rdzv: str) -> int:
        timing: dict[str, Any] = {}
        if fake_clock:
            clock = clocks[rank]
            timing = {"clock": clock, "sleep": clock.advance}
            if sleep is not None:
                timing["sleep"] = partial(sleep, rank, clock)
        return run_job(
            scenario,
            target,
            params,
            out,
            environ={
                "PRISM_RANK": str(rank),
                "PRISM_WORLD_SIZE": str(world_size),
                "PRISM_LOCAL_RANK": str(rank % local_world_size),
                "PRISM_LOCAL_WORLD_SIZE": str(local_world_size),
                "PRISM_RDZV": rdzv,
            },
            job=job,
            **timing,
        )

    def lockstep(ctx: RankContext) -> Any:
        return _Lockstep(connect(ctx), clocks[ctx.rank], ctx.rank**2 * 10**6)

    with patch.object(runner, "connect", lockstep if fake_clock else connect):
        codes = run_thread_ranks(world_size, rank_main)
    assert codes == dict.fromkeys(range(world_size), code)
    [path] = out.glob("*.json")
    record: dict[str, Any] = json.loads(path.read_text())
    return record


def test_target_list_gives_each_target_its_own_group(tmp_path: Path) -> None:
    # Four ranks as four nodes on [a, a, b, b]: the kept datasets show that each
    # target's two ranks write as group ranks 0 and 1.
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    params = {"file_size": "4KiB", "files_per_rank": 1, "keep": True}
    params["duration_s"] = None
    record = _run_ranks(
        4, 1, [str(a), str(a), str(b), str(b)], "data.write", params, tmp_path / "out"
    )

    run_id = record["run_id"]
    assert {
        "targets": [t["path"] for t in record["targets"]],
        "target": record["target"]["path"],
        "per_rank": [[r["node"], r["target"]] for r in record["phases"][0]["per_rank"]],
        "client": [[c["node"], c["target"]] for c in record["phases"][0]["client"]],
        "a": sorted(p.name for p in a.iterdir()),
        "b": sorted(p.name for p in b.iterdir()),
        "a_ranks": sorted(p.name for p in (a / f"prism-data-{run_id}").iterdir()),
        "b_ranks": sorted(p.name for p in (b / f"prism-data-{run_id}").iterdir()),
    } == {
        "targets": [str(a), str(b)],
        "target": str(a),
        "per_rank": [[0, 0], [1, 0], [2, 1], [3, 1]],
        "client": [[0, 0], [1, 0], [2, 1], [3, 1]],
        "a": [f"prism-data-{run_id}"],
        "b": [f"prism-data-{run_id}"],
        "a_ranks": ["d0", "d1", "prism-dataset.json"],
        "b_ranks": ["d0", "d1", "prism-dataset.json"],
    }


def test_node_sweep_under_fake_clock(tmp_path: Path) -> None:
    params = {"sleep_ns": 1000, "ops": 10, "warmup_ops": 1, "node_sweep": 1}
    record = _run_ranks(
        4, 2, str(tmp_path), "selftest.sleep", params, tmp_path / "out", fake_clock=True
    )

    # Ranks 2 and 3 sit out sub-phase 0, and the barrier after it moves their clocks
    # to its end, so sub-phase 1 starts 11 us after rank 0's anchor, mapped through
    # their own 4 and 9 ms offsets.
    anchor = utc_time(record["started_at"])
    assert [
        {
            "sweep_nodes": p["sweep_nodes"],
            "per_rank": [[r["rank"], r["node"]] for r in p["per_rank"]],
            "ops": p["ops"],
            "wall_ns": p["wall_ns"],
            "start_spread_ns": p["start_spread_ns"],
            "start_us": (utc_time(p["started_at"]) - anchor)
            // timedelta(microseconds=1),
        }
        for p in record["phases"]
    ] == [
        {
            "sweep_nodes": None,
            "per_rank": [[0, 0], [1, 0], [2, 1], [3, 1]],
            "ops": 4,
            "wall_ns": 1000,
            "start_spread_ns": 0,
            "start_us": 0,
        },
        {
            "sweep_nodes": [0],
            "per_rank": [[0, 0], [1, 0]],
            "ops": 20,
            "wall_ns": 10000,
            "start_spread_ns": 0,
            "start_us": 1,
        },
        {
            "sweep_nodes": [1],
            "per_rank": [[2, 1], [3, 1]],
            "ops": 20,
            "wall_ns": 10000,
            "start_spread_ns": 0,
            "start_us": 11,
        },
    ]


def _result(p99_ns: int | None, ops_per_s: float, throughput_bps: float) -> PhaseResult:
    latency = LatencySummary(
        n=100,
        min_ns=1,
        max_ns=4000,
        mean_ns=500.0,
        p50_ns=500,
        p90_ns=900,
        p99_ns=p99_ns,
        p999_ns=4000,
        method="exact",
        relative_error=0.0,
        histogram=LatencyHistogram("log2-linear-32", {}),
    )
    return PhaseResult(
        name="create",
        kind=SpanKind.MEASURED,
        world_size=2,
        wall_ns=10**9,
        skew_bound_ns=0,
        bytes=0,
        logical_bytes=None,
        ops=round(ops_per_s),
        throughput_bps=throughput_bps,
        throughput_bps_lower=throughput_bps,
        ops_per_s=ops_per_s,
        straggler_ratio=1.0,
        timing_quality="good",
        latency=latency,
        concurrency_ratio=1.0,
        onset_latency=latency,
        herd_ratio=None,
        first_op_offset_max_ns=None,
        bytes_per_s=(),
        throughput_peak_1s_bps=None,
        throughput_steady_bps=None,
        ops_steady_per_s=None,
        directions=None,
        intervals=None,
    )


@pytest.mark.parametrize(
    ("pre_p99", "slowdown"), [(1000, 2.0), (None, None)], ids=["full", "no-p99"]
)
def test_neighbor_effect_math(pre_p99: int | None, slowdown: float | None) -> None:
    effect = neighbor_effect(
        _result(pre_p99, 2e6, 0.0),
        _result(2000, 1e6, 0.0),
        _result(1000, 2.1e6, 0.0),
        _result(1000, 1.0, 3e9),
        4e9,
        True,
    )
    assert effect.model_dump() == {
        "covered": True,
        "slowdown_p99": slowdown,
        "throughput_retained": 0.5,
        "neighbor_bps": 3e9,
        "baseline_drift": 0.05,
        "qos_cap_ratio": 0.75,
    }


@pytest.mark.parametrize(
    ("neighbor_ops", "expected"),
    [
        pytest.param(
            1000,
            {
                "ops": 120,
                "wall_ns": 120000,
                "exhausted": 0,
                "covered": True,
                "post_us": 220,
            },
            id="covered",
        ),
        pytest.param(
            50,
            {
                "ops": 50,
                "wall_ns": 50000,
                "exhausted": 1,
                "covered": False,
                "post_us": 210,
            },
            id="uncovered",
        ),
        pytest.param(
            105,
            {
                "ops": 105,
                "wall_ns": 105000,
                "exhausted": 1,
                "covered": False,
                "post_us": 210,
            },
            id="short_of_lead",
        ),
    ],
)
def test_neighbor_job_under_fake_clock(
    neighbor_ops: int, expected: dict[str, Any], tmp_path: Path
) -> None:
    # Rank 0 is the victim on node 0 and rank 1 the neighbor on node 1. The
    # neighbor's window is lead + victim + tail = 120 us, so 120 ops of 1 us cover
    # the victim's 100 us that starts 10 us late, and 50 or 105 ops do not. Both
    # roles leave the barrier after quiet_pre at 100 us, the victim's contended t0
    # comes 10 us later, and quiet_post starts when the slower role ends.
    # The pass's counters, from both nodes, sit on the victim phase alone.
    neighbor = NeighborSpec(
        ranks=1,
        scenario="selftest.sleep",
        params={"sleep_ns": 1000, "bytes_per_op": 4096, "ops": neighbor_ops},
        lead_s=1e-05,
        tail_s=1e-05,
        qos_cap_bps=8.192e9,
    )
    params = {"sleep_ns": 1000, "ops": 1000, "duration_s": 1e-04}
    record = _run_ranks(
        2,
        1,
        str(tmp_path),
        "selftest.sleep",
        params,
        tmp_path / "out",
        fake_clock=True,
        neighbor=neighbor,
    )

    phases = record["phases"]
    effect = phases[1]["neighbor_effect"]
    anchor = utc_time(record["started_at"])
    assert {
        "passes": [[p["role"], p["pass"]] for p in phases],
        "ranks": [[r["rank"] for r in p["per_rank"]] for p in phases],
        "victim": [[p["ops"], p["wall_ns"]] for p in phases if p["role"] == "victim"],
        "start_us": [
            (utc_time(p["started_at"]) - anchor) // timedelta(microseconds=1)
            for p in phases[:3]
        ],
        "client": [
            None if p["client"] is None else [c["node"] for c in p["client"]]
            for p in phases
        ],
        "stonewall_ns": [p["stonewall_ns"] for p in phases],
        "neighbor": {
            "ops": phases[2]["ops"],
            "wall_ns": phases[2]["wall_ns"],
            "exhausted": phases[2]["exhausted_ranks"],
            "covered": effect["covered"],
            "post_us": (utc_time(phases[3]["started_at"]) - anchor)
            // timedelta(microseconds=1),
        },
        "effect": {k: v for k, v in effect.items() if k != "covered"},
        "quality": phases[1]["timing_quality"],
        "neighbor_block": record["neighbor"]["qos_cap_bps"],
    } == {
        "passes": [
            ["victim", "quiet_pre"],
            ["victim", "contended"],
            ["neighbor", "contended"],
            ["victim", "quiet_post"],
        ],
        "ranks": [[0], [0], [1], [0]],
        "victim": [[100, 100000], [100, 100000], [100, 100000]],
        "start_us": [0, 110, 100],
        "client": [[0], [0, 1], None, [0]],
        "stonewall_ns": [100000, 100000, 120000, 100000],
        "neighbor": expected,
        "effect": {
            "slowdown_p99": 1.0,
            "throughput_retained": 1.0,
            "neighbor_bps": 4096000000.0,
            "baseline_drift": 0.0,
            "qos_cap_ratio": 0.5,
        },
        "quality": "good" if expected["covered"] else "degraded",
        "neighbor_block": 8.192e9,
    }
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


def test_raw_side_files_reject_duplicate_victim_path(tmp_path: Path) -> None:
    """Two victim passes that keep raw output under one path fail the run with
    kind internal on every rank, and rank 0 still writes the record, with only its
    ranks side file and no raw file."""
    out, raised = run_sleep_with_raw(tmp_path, expected_codes={0: 70, 1: 70})
    assert raised == {}
    [path] = out.glob("*.json")
    record = json.loads(path.read_bytes())
    assert record["error"]["kind"] == "internal"
    assert [f["kind"] for f in record["side_files"]] == ["ranks"]
    assert sorted(p.name for p in out.iterdir()) == [
        f"{record['run_id']}.json",
        f"{record['run_id']}.ranks.json.gz",
    ]


def test_raw_side_file_without_pass_keeps_its_name(tmp_path: Path) -> None:
    out, _ = run_sleep_with_raw(tmp_path, with_neighbor=False)
    [path] = out.glob("*.json")
    record = RunRecord.model_validate_json(path.read_bytes())
    name = f"{record.run_id}-selftest/r0-sleep.json"
    assert [f.path for f in record.side_files or [] if f.kind == "raw"] == [name]
    [raw] = (out / f"{record.run_id}-selftest").iterdir()
    assert (raw.name, raw.read_bytes()) == ("r0-sleep.json", b'{"call": 1}')


def test_each_role_folds_by_its_own_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a `HISTOGRAM_THRESHOLD` of 60, the victim's 100 ops of each pass fold
    into a log histogram and the neighbor's 50 stay exact, though the contended
    pass gathers 150 from both roles, since rank 0 reduces each role apart."""
    monkeypatch.setattr(stats, "HISTOGRAM_THRESHOLD", 60)
    neighbor = NeighborSpec(
        ranks=1,
        scenario="selftest.sleep",
        params={"sleep_ns": 1000, "ops": 50},
        lead_s=1e-05,
        tail_s=1e-05,
    )
    params = {"sleep_ns": 1000, "ops": 1000, "duration_s": 1e-04}
    record = _run_ranks(
        2,
        1,
        str(tmp_path),
        "selftest.sleep",
        params,
        tmp_path / "out",
        fake_clock=True,
        neighbor=neighbor,
    )
    assert [
        (p["role"], p["pass"], p["ops"], p["latency"]["method"])
        for p in record["phases"]
    ] == [
        ("victim", "quiet_pre", 100, "log_histogram"),
        ("victim", "contended", 100, "log_histogram"),
        ("neighbor", "contended", 50, "exact"),
        ("victim", "quiet_post", 100, "log_histogram"),
    ]


def test_victim_verify_sees_only_its_own_pass(tmp_path: Path) -> None:
    # From its 10 us contended lead on, every victim op overshoots its 1 us sleep by
    # 2 us. Over quiet_pre's 100 ops and contended's 34 the median is 1 us, so only
    # a verify over the contended pass alone sees the 3 us median and fails.
    late: set[int] = set()

    def sleep(rank: int, clock: FakeClock, ns: int) -> None:
        clock.advance(ns + 2000 if rank in late else ns)
        if ns == 10_000:
            late.add(rank)

    neighbor = NeighborSpec(
        ranks=1,
        scenario="selftest.sleep",
        params={"sleep_ns": 1000, "ops": 1000},
        lead_s=1e-05,
        tail_s=1e-05,
    )
    params = {"sleep_ns": 1000, "ops": 1000, "duration_s": 1e-04, "tolerance_ns": 500}
    record = _run_ranks(
        2,
        1,
        str(tmp_path),
        "selftest.sleep",
        params,
        tmp_path / "out",
        fake_clock=True,
        neighbor=neighbor,
        sleep=sleep,
        code=4,
    )
    assert (record["status"], record["error"]) == (
        "failed",
        {
            "kind": "verify_mismatch",
            "message": "median op took 3,000 ns for a 1,000 ns sleep, "
            "more than tolerance_ns 500 off",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("lead_s", "tail_s", "neighbor_wall_ns", "covered"),
    [
        pytest.param(3e-05, 5e-05, 5080000, False, id="lead_below_both_errors"),
        pytest.param(5e-05, 3e-05, 5080000, False, id="tail_below_both_errors"),
        pytest.param(5e-05, 5e-05, 5100000, True, id="covered"),
    ],
)
def test_coverage_allows_for_each_ranks_clock_error(
    lead_s: float,
    tail_s: float,
    neighbor_wall_ns: int,
    covered: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ranks 0 and 1 are victims and rank 2 the neighbor. A 40 us round trip with
    # ranks 1 and 2 puts each of their readings within 20 us of where it maps, so a
    # 30 us lead or tail clears the neighbor's error but not the neighbor's and
    # victim rank 1's together. The 5 ms victim window keeps its own 40 us skew
    # bound within 1% of its wall, so only coverage can degrade it.
    monkeypatch.setattr(
        runner,
        "calibrate",
        lambda comm, clock, domain=None: replace(
            calibrate(comm, clock), rtt_min_ns=(0, 40000, 40000)
        ),
    )
    neighbor = NeighborSpec(
        ranks=1,
        scenario="selftest.sleep",
        params={"sleep_ns": 10000, "ops": 1000},
        lead_s=lead_s,
        tail_s=tail_s,
    )
    params = {"sleep_ns": 10000, "ops": 1000, "duration_s": 5e-03}
    record = _run_ranks(
        3,
        1,
        str(tmp_path),
        "selftest.sleep",
        params,
        tmp_path / "out",
        fake_clock=True,
        neighbor=neighbor,
    )

    phases = record["phases"]
    assert {
        "skew_bound_ns": [phases[1]["skew_bound_ns"], phases[2]["skew_bound_ns"]],
        "neighbor_wall_ns": phases[2]["wall_ns"],
        "covered": phases[1]["neighbor_effect"]["covered"],
        "quality": phases[1]["timing_quality"],
    } == {
        "skew_bound_ns": [40000, 40000],
        "neighbor_wall_ns": neighbor_wall_ns,
        "covered": covered,
        "quality": "good" if covered else "degraded",
    }


@pytest.mark.parametrize(
    ("drift_ns", "covered"),
    [
        pytest.param(-20000, False, id="start_drifts_late"),
        pytest.param(20000, False, id="end_drifts_early"),
        pytest.param(5000, True, id="drift_within_margin"),
    ],
)
def test_coverage_allows_for_offset_drift(
    drift_ns: int, covered: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The end calibration moves the neighbor rank's offset by `drift_ns`, so its
    # true offset can be anywhere between the two estimates. A 20 us move either
    # way can put its start or end 10 us past the victim's, beyond the 10 us lead
    # and tail; a 5 us move stays inside them.
    started = threading.local()

    def drifting(comm: Any, clock: Any, domain: str | None = None) -> Any:
        cal = calibrate(comm, clock)
        if getattr(started, "done", False) and cal.offsets_ns:
            return replace(cal, offsets_ns=(0, cal.offsets_ns[1] + drift_ns))
        started.done = True
        return cal

    monkeypatch.setattr(runner, "calibrate", drifting)
    neighbor = NeighborSpec(
        ranks=1,
        scenario="selftest.sleep",
        params={"sleep_ns": 1000, "ops": 1000},
        lead_s=1e-05,
        tail_s=1e-05,
    )
    params = {"sleep_ns": 1000, "ops": 1000, "duration_s": 1e-04}
    record = _run_ranks(
        2,
        1,
        str(tmp_path),
        "selftest.sleep",
        params,
        tmp_path / "out",
        fake_clock=True,
        neighbor=neighbor,
    )

    phases = record["phases"]
    assert {
        "covered": phases[1]["neighbor_effect"]["covered"],
        "quality": phases[1]["timing_quality"],
    } == {"covered": covered, "quality": "good" if covered else "degraded"}


class GoneSourceSleep(SleepScenario):
    """selftest.sleep whose phases come from file `source`, as `fio.job` reads its
    job file, which each of its ranks removes after it ran its measured phase when
    `remove` is set, so a later read of its phases raises `UsageError` with kind
    validation, as `read_job` does."""

    name: ClassVar[str] = "test.gone_source_sleep"
    source: ClassVar[Path]
    remove: ClassVar[bool] = True

    def phases(self, params: SleepParams) -> list[PhaseSpec]:
        if not self.source.exists():
            raise UsageError(ErrorKind.VALIDATION, f"cannot read {self.source}")
        return super().phases(params)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: SleepParams, rec: Recorder
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        if self.remove:
            self.source.unlink(missing_ok=True)


@pytest.mark.parametrize("remove", [True, False], ids=["gone", "kept"])
@pytest.mark.parametrize("role", ["victim", "neighbor"])
def test_a_role_whose_phases_are_gone_keeps_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str, remove: bool
) -> None:
    """A role whose phases can no longer be read once it ran, as `fio.job`'s cannot
    once its job file is gone, keeps the neighbor job's record as when they stay
    readable, since the runner checks each rank's hazards against the phases it
    read for that rank's role before setup."""
    scenario = GoneSourceSleep
    source = tmp_path / "job"
    source.write_text("")
    monkeypatch.setattr(scenario, "source", source, raising=False)
    monkeypatch.setattr(scenario, "remove", remove)
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    allowed = runner.PER_RANK_SCENARIOS | {scenario.name}
    monkeypatch.setattr(runner, "PER_RANK_SCENARIOS", allowed)
    victim, other = (
        (scenario.name, "selftest.sleep")
        if role == "victim"
        else ("selftest.sleep", scenario.name)
    )
    neighbor = NeighborSpec(
        ranks=1,
        scenario=other,
        params={"sleep_ns": 1000, "ops": 1000},
        lead_s=1e-05,
        tail_s=1e-05,
    )
    params = {"sleep_ns": 1000, "ops": 1000, "duration_s": 1e-04}

    record = _run_ranks(
        2,
        1,
        str(tmp_path),
        victim,
        params,
        tmp_path / "out",
        fake_clock=True,
        neighbor=neighbor,
    )

    assert (record["status"], record["error"], source.exists()) == (
        "ok",
        None,
        not remove,
    )
    assert [(p["name"], p["role"], p["pass"]) for p in record["phases"]] == [
        ("sleep", "victim", "quiet_pre"),
        ("sleep", "victim", "contended"),
        ("sleep", "neighbor", "contended"),
        ("sleep", "victim", "quiet_post"),
    ]


@pytest.mark.parametrize("remove", [True, False], ids=["gone", "kept"])
@pytest.mark.parametrize(
    ("targets", "sweep", "phases"),
    [
        (["a", "b"], None, [("sleep", None, [0, 1])]),
        ([], 1, [("sleep", [0], [None]), ("sleep", [1], [None])]),
    ],
    ids=["target_list", "node_sweep"],
)
def test_a_group_whose_phases_are_gone_keeps_the_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    targets: list[str],
    sweep: int | None,
    phases: list[tuple[str, list[int] | None, list[int | None]]],
    remove: bool,
) -> None:
    """A target list's groups and a node sweep's groups of nodes, whose phases can
    no longer be read once they ran, keep the record as when the phases stay
    readable, as the roles in `test_a_role_whose_phases_are_gone_keeps_the_record`
    do."""
    scenario = GoneSourceSleep
    source = tmp_path / "job"
    source.write_text("")
    monkeypatch.setattr(scenario, "source", source, raising=False)
    monkeypatch.setattr(scenario, "remove", remove)
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    allowed = runner.PER_RANK_SCENARIOS | {scenario.name}
    monkeypatch.setattr(runner, "PER_RANK_SCENARIOS", allowed)
    paths = [tmp_path / t for t in targets]
    for path in paths:
        path.mkdir()
    params = {"sleep_ns": 1000, "ops": 10, "node_sweep": sweep}

    record = _run_ranks(
        2,
        1,
        [str(p) for p in paths] or str(tmp_path),
        scenario.name,
        params,
        tmp_path / "out",
        fake_clock=True,
    )

    assert (record["status"], record["error"], source.exists()) == (
        "ok",
        None,
        not remove,
    )
    assert [
        (p["name"], p["sweep_nodes"], [r["target"] for r in p["per_rank"]])
        for p in record["phases"]
    ] == phases


class FailsBeforeEndCalibration(SleepScenario):
    """selftest.sleep with a warmup phase after the measured one, which fails on
    its third run, in quiet_post, so the run keeps every measured phase but has no
    end calibration."""

    name: ClassVar[str] = "test.fails_before_end_calibration"
    tails: ClassVar[list[None]] = []

    def phases(self, params: SleepParams) -> list[PhaseSpec]:
        tail = PhaseSpec("tail", SpanKind.WARMUP, CachePolicy.AS_IS, 1)
        return [*super().phases(params), tail]

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: SleepParams, rec: Recorder
    ) -> None:
        if phase.name != "tail":
            super().run_phase(phase, ctx, params, rec)
            return
        self.tails.append(None)
        if len(self.tails) == 3:
            raise OSError(errno.EIO, "injected")
        with rec.op(0):
            ctx.sleep(1)


def test_coverage_needs_the_end_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The neighbor covers the victim as in the covered case of
    # test_neighbor_job_under_fake_clock, but no end calibration checked that the
    # offsets did not drift.
    scenario = FailsBeforeEndCalibration
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    monkeypatch.setattr(scenario, "tails", [])
    allowed = runner.PER_RANK_SCENARIOS | {scenario.name}
    monkeypatch.setattr(runner, "PER_RANK_SCENARIOS", allowed)
    neighbor = NeighborSpec(
        ranks=1,
        scenario="selftest.sleep",
        params={"sleep_ns": 1000, "ops": 1000},
        lead_s=1e-05,
        tail_s=1e-05,
    )
    params = {"sleep_ns": 1000, "ops": 1000, "duration_s": 1e-04}
    record = _run_ranks(
        2,
        1,
        str(tmp_path),
        scenario.name,
        params,
        tmp_path / "out",
        fake_clock=True,
        neighbor=neighbor,
        code=4,
    )

    contended = record["phases"][2]
    assert (
        record["error"]["message"],
        contended["role"],
        contended["pass"],
        contended["neighbor_effect"]["covered"],
        contended["timing_quality"],
    ) == ("[Errno 5] injected", "victim", "contended", False, "degraded")


def test_late_neighbor_does_not_cover(tmp_path: Path) -> None:
    # The neighbor rank is descheduled for 200 us between the barrier and its t0,
    # so its full 120 us window starts 90 us after the victim's [110, 210] us
    # window ended, and the two never overlap.
    late_by = runner._timed_phase

    def timed_phase(
        layout: Any, ctx: Any, own: Any, contended: bool, *rest: Any
    ) -> Any:
        if contended and not layout.victim:
            ctx.clock.advance(200_000)
        return late_by(layout, ctx, own, contended, *rest)

    neighbor = NeighborSpec(
        ranks=1,
        scenario="selftest.sleep",
        params={"sleep_ns": 1000, "ops": 1000},
        lead_s=1e-05,
        tail_s=1e-05,
    )
    params = {"sleep_ns": 1000, "ops": 1000, "duration_s": 1e-04}
    with patch.object(runner, "_timed_phase", timed_phase):
        record = _run_ranks(
            2,
            1,
            str(tmp_path),
            "selftest.sleep",
            params,
            tmp_path / "out",
            fake_clock=True,
            neighbor=neighbor,
        )

    phases = record["phases"]
    anchor = utc_time(record["started_at"])
    assert {
        "start_us": [
            (utc_time(p["started_at"]) - anchor) // timedelta(microseconds=1)
            for p in phases[1:3]
        ],
        "wall_ns": [p["wall_ns"] for p in phases[1:3]],
        "covered": phases[1]["neighbor_effect"]["covered"],
        "quality": phases[1]["timing_quality"],
    } == {
        "start_us": [110, 300],
        "wall_ns": [100000, 120000],
        "covered": False,
        "quality": "degraded",
    }


@pytest.mark.parametrize(
    ("ops", "late_ns", "durations", "covered"),
    [
        pytest.param(105, 0, [[1, 105000], [2, 120000]], False, id="first_ends_short"),
        pytest.param(1000, 20000, [[1, 120000], [2, 120000]], False, id="second_late"),
        pytest.param(1000, 0, [[1, 120000], [2, 120000]], True, id="both_cover"),
    ],
)
def test_coverage_needs_every_neighbor_rank(
    ops: int, late_ns: int, durations: list[list[int]], covered: bool, tmp_path: Path
) -> None:
    # Neighbor group rank 1, global rank 2, sleeps 2 us per op and runs to the
    # 120 us window. With 105 ops group rank 0 exhausts them at 105 us, short of
    # the 10 us lead plus the victim's 100 us. With `late_ns` global rank 2 starts
    # 20 us late, 10 us after the victim. Either one neighbor rank leaves part of
    # the victim's window uncontended, so the job is not covered.
    timed = runner._timed_phase

    def timed_phase(
        layout: Any, ctx: Any, own: Any, contended: bool, *rest: Any
    ) -> Any:
        if contended and layout.rank.rank == 2:
            ctx.clock.advance(late_ns)
        return timed(layout, ctx, own, contended, *rest)

    neighbor = NeighborSpec(
        ranks=2,
        scenario="selftest.sleep",
        params={
            "sleep_ns": 1000,
            "ops": ops,
            "straggler_rank": 1,
            "straggler_sleep_ns": 1000,
        },
        lead_s=1e-05,
        tail_s=1e-05,
    )
    params = {"sleep_ns": 1000, "ops": 1000, "duration_s": 1e-04}
    with patch.object(runner, "_timed_phase", timed_phase):
        record = _run_ranks(
            3,
            1,
            str(tmp_path),
            "selftest.sleep",
            params,
            tmp_path / "out",
            fake_clock=True,
            neighbor=neighbor,
        )

    phases = record["phases"]
    assert {
        "neighbor": [[r["rank"], r["duration_ns"]] for r in phases[2]["per_rank"]],
        "covered": phases[1]["neighbor_effect"]["covered"],
        "quality": phases[1]["timing_quality"],
    } == {
        "neighbor": durations,
        "covered": covered,
        "quality": "good" if covered else "degraded",
    }


def test_qos_cap_ratio_needs_one_neighbor_target(tmp_path: Path) -> None:
    # A neighbor spread over two targets has no single cap to compare against, so
    # the ratio is null even with a cap set.
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    neighbor = NeighborSpec(
        ranks=2,
        scenario="selftest.sleep",
        params={"sleep_ns": 1000, "bytes_per_op": 4096, "ops": 1000},
        target=[str(a), str(b)],
        lead_s=1e-05,
        tail_s=1e-05,
        qos_cap_bps=8.192e9,
    )
    params = {"sleep_ns": 1000, "ops": 1000, "duration_s": 1e-04}
    record = _run_ranks(
        3,
        1,
        str(tmp_path),
        "selftest.sleep",
        params,
        tmp_path / "out",
        fake_clock=True,
        neighbor=neighbor,
    )

    phases = record["phases"]
    assert {
        "targets": [t["path"] for t in record["targets"]],
        "neighbor_targets": [r["target"] for r in phases[2]["per_rank"]],
        "neighbor_bps": phases[1]["neighbor_effect"]["neighbor_bps"],
        "qos_cap_ratio": phases[1]["neighbor_effect"]["qos_cap_ratio"],
    } == {
        "targets": [str(tmp_path), str(a), str(b)],
        "neighbor_targets": [1, 2],
        "neighbor_bps": 8192000000.0,
        "qos_cap_ratio": None,
    }


@pytest.mark.parametrize("api", ["posix", "fsspec"])
def test_mutating_victim_starts_each_pass_clean(
    api: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # metadata.create opens with O_EXCL, so a pass that reused the last pass's
    # files would fail. Each pass creates all 5 files well inside its 10 s window.
    # The metadata.list neighbor lists the tree its setup builds, so its run fails
    # if the runner skips that setup, repeats it, or tears the tree down early.
    # One listing of 3 directories is 3 ops. The neighbor at version 7 shows that
    # the record keeps each role's version. Under fsspec both roles load fsspec in
    # setup, which the victim runs every pass and the neighbor once, so loading it
    # must not be a collective.
    monkeypatch.setattr(ListScenario, "version", 7)
    neighbor = NeighborSpec(
        ranks=1,
        scenario="metadata.list",
        params={
            "files_per_rank": 2,
            "tree_depth": 1,
            "fanout": 2,
            "listings": 1,
            "api": api,
        },
        lead_s=0.001,
        tail_s=0,
    )
    params = {"files_per_rank": 5, "duration_s": 10, "api": api}
    record = _run_ranks(
        2,
        1,
        str(tmp_path),
        "metadata.create",
        params,
        tmp_path / "out",
        neighbor=neighbor,
    )

    assert (record["scenario_version"], record["neighbor_version"]) == (
        load_scenario("metadata.create").version,
        ListScenario.version,
    )
    assert record["workload"]["op_unit"] == "one file create"
    assert [[p["role"], p["pass"], p["ops"]] for p in record["phases"]] == [
        ["victim", "quiet_pre", 5],
        ["victim", "contended", 5],
        ["neighbor", "contended", 3],
        ["victim", "quiet_post", 5],
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]
    # Real clocks make the two quiet passes differ, so these fail if the effect
    # reads quiet_post where it means quiet_pre.
    pre, contended, _, post = (p["ops_per_s"] for p in record["phases"])
    effect = record["phases"][1]["neighbor_effect"]
    assert effect["throughput_retained"] == contended / pre
    assert effect["baseline_drift"] == abs(post - pre) / pre


@pytest.mark.parametrize("fall_back", [False, True])
def test_renaming_victim_checks_each_pass(
    fall_back: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A renaming victim verifies each pass's own files and rejects a copy and
    unlink in its contended pass."""
    rename = os.rename
    calls = 0
    failed: list[tuple[str, int, int]] = []

    def fail_second_rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal calls
        if os.fsdecode(dst).endswith("/rank-00000/f0000001.renamed"):
            calls += 1
            if calls == 2:
                original = os.stat(src)
                failed.append((os.fsdecode(src), original.st_dev, original.st_ino))
                raise OSError(errno.EIO, os.strerror(errno.EIO), src)
        rename(src, dst, *args, **kwargs)

    if fall_back:
        monkeypatch.setattr(os, "rename", fail_second_rename)
    neighbor = NeighborSpec(
        ranks=1,
        scenario="metadata.list",
        params={
            "files_per_rank": 2,
            "tree_depth": 1,
            "fanout": 2,
            "listings": 1,
            "api": "fsspec",
        },
        lead_s=0.001,
        tail_s=0,
    )
    params = {"files_per_rank": 5, "duration_s": 10, "api": "fsspec"}
    record = _run_ranks(
        2,
        1,
        str(tmp_path),
        "metadata.rename",
        params,
        tmp_path / "out",
        neighbor=neighbor,
        code=4 if fall_back else 0,
    )

    if fall_back:
        [(src, src_dev, src_ino)] = failed
        dst = f"{src}.renamed"
        assert record["error"]["kind"] == "io_error"
        assert record["error"]["message"].startswith(
            f"rename of {src} to {dst} fell back to copy and unlink: "
            f"{src} was device {src_dev} inode {src_ino} and {dst} is device "
        )
        assert [[p["role"], p["pass"], p["ops"]] for p in record["phases"]] == [
            ["victim", "quiet_pre", 5],
            ["victim", "contended", 5],
            ["neighbor", "contended", 3],
        ]
    else:
        assert record["error"] is None
        assert [[p["role"], p["pass"], p["ops"]] for p in record["phases"]] == [
            ["victim", "quiet_pre", 5],
            ["victim", "contended", 5],
            ["neighbor", "contended", 3],
            ["victim", "quiet_post", 5],
        ]


def _run_own_roots_read(tmp_path: Path, code: int = 0) -> dict[str, Any]:
    """Run a 3-rank neighbor job whose `data.read` victim has its own root per rank,
    `r0/ds` and `r1/ds`, beside a `selftest.sleep` neighbor whose `tolerance_ns` of 1 s
    lets a loaded host oversleep, and return the record once every rank exits `code`."""
    for r in range(3):
        (tmp_path / f"r{r}").mkdir()
    target = f"{tmp_path}/r${{PRISM_RANK}}"
    neighbor = NeighborSpec(
        ranks=1,
        scenario="selftest.sleep",
        params={"tolerance_ns": 1_000_000_000},
        lead_s=0.001,
        tail_s=0,
    )
    params = {
        "file_size": "8KiB",
        "block_size": "4KiB",
        "pool_bytes": "8KiB",
        "files_per_rank": 2,
        "durability": "close",
        "dataset_dir": "ds",
        "cache": "as-is",
        "assign": "peer",
        "duration_s": 0.000001,
    }

    return _run_ranks(
        3,
        1,
        target,
        "data.read",
        params,
        tmp_path / "out",
        neighbor=neighbor,
        code=code,
    )


def test_kept_read_victim_on_own_roots_reads_its_files_each_pass(
    tmp_path: Path,
) -> None:
    """A `data.read` victim whose 2 ranks each have their own dataset root writes its
    files in its first pass, where no manifest can count them, and its later passes
    read the same files as the job's own instead of failing setup on them."""
    record = _run_own_roots_read(tmp_path)

    assert record["error"] is None
    assert [[p["role"], p["pass"]] for p in record["phases"]] == [
        ["victim", "quiet_pre"],
        ["victim", "contended"],
        ["neighbor", "contended"],
        ["victim", "quiet_post"],
    ]
    roots = [tmp_path / f"r{r}" / "ds" for r in range(2)]
    assert [
        sorted(str(p.relative_to(root)) for p in root.rglob("*")) for root in roots
    ] == [
        ["d0", "d0/f0-s8192.bin", "d0/f1-s8192.bin"],
        ["d1", "d1/f2-s8192.bin", "d1/f3-s8192.bin"],
    ]


@pytest.mark.parametrize(
    "link_errno",
    [pytest.param(None, id="link"), pytest.param(errno.EPERM, id="no-links")],
)
def test_kept_read_victim_recognizes_its_files_when_each_name_has_its_own_inode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_errno: int | None
) -> None:
    """When each name has its own inode number, later passes of a read victim
    recognize the files its first pass published on each rank's own root."""
    fake = NumberedNames(link_errno)
    monkeypatch.setattr("prism_bench.scenarios.data.os", fake)
    monkeypatch.setattr("prism_bench.storage.posix.os", fake)
    record = _run_own_roots_read(tmp_path)

    assert record["error"] is None
    assert [[p["role"], p["pass"]] for p in record["phases"]] == [
        ["victim", "quiet_pre"],
        ["victim", "contended"],
        ["neighbor", "contended"],
        ["victim", "quiet_post"],
    ]


def test_kept_read_victim_refuses_a_file_replaced_between_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The victim refuses a replacement with a new inode in a later pass.
    That pass published no file, so its teardown removes none. The replacement
    keeps its bytes beside file 1, which the first pass published."""
    teardown = DataRead.teardown
    replaced: list[Path] = []

    def replace_after_teardown(
        self: DataRead, ctx: RunContext, params: DataReadParams
    ) -> None:
        teardown(self, ctx, params)
        if ctx.rank.rank == 0 and not replaced:
            path = ctx.target / "ds" / "d0" / "f0-s8192.bin"
            replacement = path.with_name("replacement.bin")
            replacement.write_bytes(b"\xcd" * 8192)
            os.replace(replacement, path)
            replaced.append(path)

    monkeypatch.setattr(DataRead, "teardown", replace_after_teardown)
    record = _run_own_roots_read(tmp_path, code=2)

    [path] = replaced
    assert record["error"] == {
        "kind": "context_conflict",
        "message": (
            f"{path} exists, but {path.parent.parent}/prism-dataset.json does not "
            "count it; remove it or choose another dataset_dir"
        ),
        "rank": 0,
        "capability": None,
    }
    assert sorted(p.name for p in path.parent.iterdir()) == [
        "f0-s8192.bin",
        "f1-s8192.bin",
    ]
    assert path.read_bytes() == b"\xcd" * 8192


def test_failed_kept_read_victim_pass_removes_its_republished_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed pass removes the file it republished. Both ranks keep the
    other files from the first pass."""
    file0 = Path("ds/d0/f0-s8192.bin")
    verify_calls: Counter[int] = Counter()
    teardown = DataRead.teardown
    verify = DataRead.verify

    def remove_after_first_pass(
        self: DataRead, ctx: RunContext, params: DataReadParams
    ) -> None:
        teardown(self, ctx, params)
        if ctx.rank.rank == 0 and verify_calls[0] == 1:
            (ctx.target / file0).unlink()

    def corrupt_on_second_verify(
        self: DataRead, ctx: VerifyContext, params: DataReadParams
    ) -> None:
        rank = ctx.rank.rank
        verify_calls[rank] += 1
        if rank == 0 and verify_calls[rank] == 2:
            (ctx.target / file0).write_bytes(b"\xcd" * 8192)
        verify(self, ctx, params)

    monkeypatch.setattr(DataRead, "teardown", remove_after_first_pass)
    monkeypatch.setattr(DataRead, "verify", corrupt_on_second_verify)
    record = _run_own_roots_read(tmp_path, code=4)

    f0 = tmp_path / "r0" / file0
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": f"{f0} differs from its seeded payload (blake2b)",
        "rank": 0,
        "capability": None,
    }
    assert sorted(p.name for p in f0.parent.iterdir()) == ["f1-s8192.bin"]
    d1 = tmp_path / "r1" / "ds" / "d1"
    assert sorted(p.name for p in d1.iterdir()) == ["f2-s8192.bin", "f3-s8192.bin"]


SHARED_READ_PARAMS = {
    "file_size": "8KiB",
    "block_size": "4KiB",
    "pool_bytes": "8KiB",
    "files_per_rank": 1,
    "durability": "close",
    "dataset_dir": "ds",
    "cache": "as-is",
}


def _run_shared_dataset_read(tmp_path: Path, code: int = 0) -> dict[str, Any]:
    """Run a read victim and a read neighbor on the same file in one dataset."""
    neighbor = NeighborSpec(
        ranks=1, scenario="data.read", params=SHARED_READ_PARAMS, lead_s=0.001, tail_s=0
    )
    return _run_ranks(
        2,
        1,
        str(tmp_path / "target"),
        "data.read",
        {**SHARED_READ_PARAMS, "duration_s": 0.000001},
        tmp_path / "out",
        neighbor=neighbor,
        code=code,
    )


def test_read_victim_and_neighbor_refuse_each_others_unclaimed_file(
    tmp_path: Path,
) -> None:
    """A victim and a neighbor adding the same file to an empty dataset dir collide
    as two jobs do. Whichever role finds the file the other published refuses it,
    so the job fails setup with `context_conflict`. The role that published the
    file removes it in teardown."""
    target = tmp_path / "target"
    target.mkdir()
    record = _run_shared_dataset_read(tmp_path, code=2)

    ds = target / "ds"
    f0 = ds / "d0" / "f0-s8192.bin"
    error = record["error"].copy()
    assert error.pop("rank") in (0, 1)
    assert error == {
        "kind": "context_conflict",
        "message": (
            f"{f0} exists, but {ds}/prism-dataset.json does not count it; "
            "remove it or choose another dataset_dir"
        ),
        "capability": None,
    }
    assert [p.name for p in ds.iterdir()] == ["d0"]
    assert list((ds / "d0").iterdir()) == []


def test_read_victim_and_neighbor_reuse_the_file_the_manifest_counts(
    tmp_path: Path,
) -> None:
    """Both roles read the file a previous job's manifest counts.
    The job preserves the manifest's count and the file's inode and bytes."""
    target = tmp_path / "target"
    target.mkdir()
    _run_ranks(
        1,
        1,
        str(target),
        "data.read",
        {**SHARED_READ_PARAMS, "duration_s": None},
        tmp_path / "seed",
    )
    ds = target / "ds"
    manifest = ds / "prism-dataset.json"
    assert json.loads(manifest.read_text())["files"] == {"8192": 1}
    f0 = ds / "d0" / "f0-s8192.bin"
    inode, contents = f0.stat().st_ino, f0.read_bytes()

    record = _run_shared_dataset_read(tmp_path)

    assert record["error"] is None
    assert [[p["role"], p["pass"]] for p in record["phases"]] == [
        ["victim", "quiet_pre"],
        ["victim", "contended"],
        ["neighbor", "contended"],
        ["victim", "quiet_post"],
    ]
    assert json.loads(manifest.read_text())["files"] == {"8192": 1}
    assert (f0.stat().st_ino, f0.read_bytes()) == (inode, contents)


def test_neighbor_without_fsspec_fails_under_its_job_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only the neighbor, job rank 1, lacks fsspec. Its context holds its group
    # rank, 0, so an error that named the context's rank would blame victim rank 0.
    lacks = threading.local()
    met, setup = runner.requirement_met, ListScenario.setup

    def neighbor_setup(self: ListScenario, ctx: RunContext, params: Any) -> None:
        lacks.fsspec = True
        setup(self, ctx, params)

    def requirement_met(name: Requirement, target: str | None) -> bool | None:
        return False if getattr(lacks, "fsspec", False) else met(name, target)

    monkeypatch.setattr(ListScenario, "setup", neighbor_setup)
    monkeypatch.setattr(api, "requirement_met", requirement_met)
    neighbor = NeighborSpec(
        ranks=1,
        scenario="metadata.list",
        params={"files_per_rank": 2, "listings": 1, "api": "fsspec"},
        lead_s=0.001,
        tail_s=0,
    )
    params = {"files_per_rank": 5, "duration_s": 10, "api": "fsspec"}

    record = _run_ranks(
        2,
        1,
        str(tmp_path),
        "metadata.create",
        params,
        tmp_path / "out",
        neighbor=neighbor,
        code=3,
    )

    assert record["error"] == {
        "kind": "missing_dependency",
        "message": "requirement fsspec is not met: run pip install '.[fsspec]' from "
        "the repository root, or set install.python to a Python that has fsspec",
        "rank": 1,
        "capability": None,
    }
