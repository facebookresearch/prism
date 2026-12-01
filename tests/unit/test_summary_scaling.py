# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`judge_scaling` applies the slowdown rule of docs/summary.md to literal curves,
`prism report --out` writes the `agent_scaling` table of a sweep
whose raw side files sit beside its records, and the cells of
capacity-fleet.yaml form the sweeps its comments name."""

import csv
import hashlib
import json
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path
from typing import Any

import jsonschema  # type: ignore[import-untyped]  # ships no type stubs
import pytest
from support.policy import UNMOVED, site, stable_readings
from support.records import T0, make_phase, make_record

from prism_bench.cli import main
from prism_bench.errors import ErrorKind
from prism_bench.plan.expand import expand, load_plan
from prism_bench.record import ErrorInfo, RunRecord, SemanticsCheck, SideFile
from prism_bench.scenarios import load_scenario
from prism_bench.summary import (
    AgentScalingRow,
    Confound,
    ScalingRepeat,
    Summary,
    build_summary,
    hollow_reasons,
    hollow_why,
    judge_scaling,
    scaling_answer,
)

MS = 10**6
SECOND = 10**9
ROOT = Path(__file__).resolve().parents[2]
# `jsonschema.validate` also checks the schema against its metaschema, which takes
# most of a second, on every call.
SUMMARY_SCHEMA = jsonschema.Draft202012Validator(
    json.loads((ROOT / "schemas" / "summary.v5.json").read_text())
)
CPU_64 = {
    "busy_pct": 1.0,
    "cpus": 64,
    "allowed_cpus": 64,
    "cpu_max": {"quota_us": None, "period_us": 100000},
    "cpu_max_ancestors": [],
    "cgroup": "0::/job",
    **UNMOVED,
}
"""The raw `cpu` doc of a rank with 64 CPUs in the cgroup `/job` and no quota
at any cgroup level, whose watch saw no write and no move."""


def rep(
    rate: float, p99_ms: int = 30, slowest: float = 0.8, ok: bool = True
) -> ScalingRepeat:
    return ScalingRepeat(rate, p99_ms * MS, slowest, ok)


def linear(*levels: int) -> dict[int, list[ScalingRepeat]]:
    """Levels whose three repeats each run 45 steps/s per agent at 30 ms p99."""
    return {n: [rep(45 * n)] * 3 for n in levels}


TO_32 = (1, 2, 4, 8, 16, 32)
AV1 = {**linear(1), 32: [rep(1300, 50), rep(1310, 50), rep(1290, 50)]}


@pytest.mark.parametrize(
    (
        "levels",
        "unit",
        "verdicts",
        "bounds",
        "mixed",
        "nonmonotonic",
        "text",
        "numbers",
    ),
    [
        pytest.param(
            AV1,
            "agents/node",
            {1: "pass", 32: "pass"},
            (32, None),
            [],
            False,
            "at least 32 agents/node (highest level tested; 64 not run)",
            {(32, "efficiency"): 0.9028, (32, "p99_ratio"): 1.6667},
            id="AV1-pass",
        ),
        pytest.param(
            {**AV1, 64: [rep(2016, 50)] * 3},
            "agents/node",
            {1: "pass", 32: "pass", 64: "fail"},
            (32, 64),
            [],
            False,
            "between 32 and 64 agents/node",
            {(64, "efficiency"): 0.7},
            id="AV2-fail",
        ),
        pytest.param(
            {
                **linear(*TO_32),
                64: [rep(2880), rep(2016), rep(2880)],
                128: [rep(4032)] * 3,
            },
            "agents/node",
            {**dict.fromkeys(TO_32, "pass"), 64: "mixed", 128: "fail"},
            (32, 128),
            [64],
            False,
            "last good 32; mixed at 64; slow at 128",
            {},
            id="AV3-mixed",
        ),
        pytest.param(
            linear(*TO_32, 64, 128),
            "agents/node",
            dict.fromkeys((*TO_32, 64, 128), "pass"),
            (128, None),
            [],
            False,
            "at least 128 agents/node (highest level tested; 256 not run)",
            {},
            id="AV4-at-least",
        ),
        pytest.param(
            {**linear(*TO_32, 64), 128: [rep(4032)] * 3},
            "agents/node",
            {**dict.fromkeys((*TO_32, 64), "pass"), 128: "fail"},
            (64, 128),
            [],
            False,
            "between 64 and 128 agents/node",
            {},
            id="AV5-top",
        ),
        pytest.param(
            {
                **linear(1, 2, 4, 8, 16),
                32: [rep(1008)] * 3,
                64: [rep(2880)] * 3,
                128: [rep(4032)] * 3,
            },
            "agents/node",
            {**dict.fromkeys((1, 2, 4, 8, 16), "pass"), 32: "fail", 64: "pass"}
            | {128: "fail"},
            (16, 32),
            [],
            True,
            "nonmonotonic: fails at 32, passes at 64; no boundary stated",
            {},
            id="AV6-nonmonotonic",
        ),
        pytest.param(
            {1: [rep(40), rep(45), rep(52)], **linear(2)},
            "agents/node",
            {1: "pass", 2: "pass"},
            (None, None),
            [],
            False,
            "noisy reference",
            {(0, "reference_spread"): 1.3},
            id="AV7-noisy",
        ),
        pytest.param(
            {
                **linear(*TO_32),
                64: [rep(2880), rep(2880), rep(2880, ok=False)],
                128: [rep(4032)] * 3,
            },
            "agents/node",
            {**dict.fromkeys(TO_32, "pass"), 64: "hollow", 128: "fail"},
            (32, None),
            [],
            False,
            "unknown beyond 32",
            {},
            id="AV8-hollow",
        ),
        pytest.param(
            {1: [rep(45), rep(45), rep(45, ok=False)], **linear(2)},
            "agents/node",
            {1: "hollow", 2: "hollow"},
            (None, None),
            [],
            False,
            "no reference: fewer than 3 ok repeats at level 1",
            {},
            id="AV9-cap",
        ),
        pytest.param(
            {**linear(1), 32: [rep(1368, 36, 0.45)] * 3},
            "agents/node",
            {1: "pass", 32: "fail"},
            (1, 32),
            [],
            False,
            "between 1 and 32 agents/node (2 to 16 not run)",
            {},
            id="AV10-fairness",
        ),
        pytest.param(
            {**linear(1), 32: [rep(1080, 30), rep(1368, 75), rep(1368, 30)]},
            "agents/node",
            {1: "pass", 32: "mixed"},
            (1, None),
            [32],
            False,
            "last good 1; mixed at 32",
            {},
            id="AV11-one-bad-test-per-repeat",
        ),
        pytest.param(
            {**linear(1), 2: [rep(90, 60)] * 3},
            "agents/node",
            {1: "pass", 2: "pass"},
            (2, None),
            [],
            False,
            "at least 2 agents/node (highest level tested; 4 not run)",
            {(2, "p99_ratio"): 2.0},
            id="p99-at-twice-reference",
        ),
        pytest.param(
            {1: [rep(45, slowest=0.4)] * 3, **linear(2)},
            "agents/node",
            {1: "fail", 2: "pass"},
            (None, 1),
            [],
            True,
            "no reference: level 1 does not pass",
            {},
            id="level-1-fails",
        ),
        pytest.param(
            {1: [rep(720)] * 3, 2: [rep(1430)] * 3, 4: [rep(2304)] * 3},
            "nodes",
            {1: "pass", 2: "pass", 4: "pass"},
            (4, None),
            [],
            False,
            "at least 4 nodes (highest level tested; 8 not run)",
            {},
            id="B1-cluster",
        ),
        pytest.param(
            {1: [rep(720)] * 3, 2: [rep(1430)] * 3, 4: [rep(2300)] * 3},
            "nodes",
            {1: "pass", 2: "pass", 4: "fail"},
            (2, 4),
            [],
            False,
            "between 2 and 4 nodes",
            {},
            id="B1-cluster-below",
        ),
        pytest.param(
            {1: [rep(44), rep(45), rep(52)], 2: [rep(72)] * 3},
            "agents/node",
            {1: "pass", 2: "pass"},
            (2, None),
            [],
            False,
            "at least 2 agents/node (highest level tested; 4 not run)",
            {(2, "efficiency"): 0.8},
            id="lower-median-reference",
        ),
    ],
)
def test_judge_scaling(
    levels: dict[int, list[ScalingRepeat]],
    unit: str,
    verdicts: dict[int, str],
    bounds: tuple[int | None, int | None],
    mixed: list[int],
    nonmonotonic: bool,
    text: str,
    numbers: dict[tuple[int, str], float],
) -> None:
    result = judge_scaling(levels, unit)
    assert {lvl.level: lvl.verdict for lvl in result.levels} == verdicts
    assert (result.last_good, result.first_slow) == bounds
    assert (result.mixed, result.nonmonotonic, result.text) == (
        mixed,
        nonmonotonic,
        text,
    )
    assert text.startswith(result.frontier_kind)
    by_level = {lvl.level: lvl for lvl in result.levels}
    found = {
        (n, field): getattr(by_level[n], field).median if n else getattr(result, field)
        for n, field in numbers
    }
    assert {k: round(v, 4) for k, v in found.items()} == numbers


@pytest.mark.parametrize(
    ("n", "repeats", "verdict", "failed_tests", "marginal"),
    [
        pytest.param(64, [rep(2016)] * 3, "fail", {"efficiency": 3}, [], id="E0.70"),
        pytest.param(
            16,
            [rep(547.2)] * 3,
            "fail",
            {"efficiency": 3},
            ["efficiency"],
            id="E0.76",
        ),
        pytest.param(
            32, [rep(1036.8)] * 3, "fail", {"efficiency": 3}, ["efficiency"], id="E0.72"
        ),
        pytest.param(
            32, [rep(1036.7)] * 3, "fail", {"efficiency": 3}, [], id="E0.7199"
        ),
        pytest.param(64, [rep(2448)] * 3, "pass", {}, ["efficiency"], id="pass-E0.85"),
        pytest.param(16, [rep(720, 66)] * 3, "fail", {"p99": 3}, ["p99"], id="p99-2.2"),
        pytest.param(16, [rep(720, 54)] * 3, "pass", {}, ["p99"], id="pass-p99-1.8"),
        pytest.param(
            32,
            [rep(1368, 36, 0.45)] * 3,
            "fail",
            {"slowest": 3},
            ["slowest"],
            id="slowest-0.45",
        ),
        pytest.param(
            32,
            [rep(1440, 30, 0.55)] * 3,
            "pass",
            {},
            ["slowest"],
            id="pass-slowest-0.55",
        ),
        pytest.param(
            32,
            [rep(1080, 30), rep(1440, 75), rep(1440, 30)],
            "mixed",
            {"efficiency": 1, "p99": 1},
            [],
            id="one-bad-test-per-repeat",
        ),
        pytest.param(
            32,
            [ScalingRepeat(1440, 30 * MS, 0.45, True, violated=True), *[rep(1440)] * 2],
            "mixed",
            {"slowest": 1, "promised check": 1},
            [],
            id="tests-in-rule-order",
        ),
        pytest.param(
            2,
            [ScalingRepeat(90, 30 * MS, 0.8, True, violated=True), *[rep(90)] * 2],
            "mixed",
            {"promised check": 1},
            [],
            id="violated",
        ),
        pytest.param(
            32,
            [
                ScalingRepeat(1440, None, None, False, agents=32, violated=True),
                *[rep(1440)] * 2,
            ],
            "mixed",
            {"promised check": 1},
            [],
            id="violated-unmeasured",
        ),
        pytest.param(
            2,
            [ScalingRepeat(90, 30 * MS, None, True, agents=2)] * 3,
            "pass",
            {},
            [],
            id="two-agents-no-slowest",
        ),
        pytest.param(16, [rep(547.2)] * 2, "hollow", {}, [], id="hollow"),
    ],
)
def test_failed_tests_and_marginal(
    n: int,
    repeats: list[ScalingRepeat],
    verdict: str,
    failed_tests: dict[str, int],
    marginal: list[str],
) -> None:
    level = judge_scaling({**linear(1), n: repeats}, "agents/node").levels[-1]
    assert (level.verdict, level.failed_tests, level.marginal) == (
        verdict,
        failed_tests,
        marginal,
    )
    assert list(level.failed_tests) == list(failed_tests)


def agent_records(
    root: Path,
    sweep: str,
    rates: dict[int, int],
    capped: int | None = None,
    violated: int | None = None,
    proved: bool = True,
    cpu: dict[str, Any] = CPU_64,
    policy: Path | None = None,
    think: dict[str, Any] | None = None,
    raw: Mapping[int, dict[str, Any]] | None = None,
) -> None:
    """Write 3 repeats of an `agent.session` steady phase at each level of
    `rates`, which maps the level to its steps/s over 60 s, with one raw steady
    file per rank, each listing two more raw files: one of a phase the report
    does not read and one that is missing. An `agents` level runs that many
    agents on 1 rank and 1 node, a `nodes` level 16 agents on each of that many
    ranks, 1 rank per node. Every rank's raw file gives the `cpu` doc,
    `CPU_64` by default. The first repeat at level `capped` has an agent that ran
    `iterations` steps, and the first at level `violated` a promised
    violation. With `proved`, each record has a job id named after `root`,
    and, for a `cpu` doc that read every ancestor, the policy dir `policy`,
    `root/policy` by default, holds CPU policy readings that prove that
    allocation held for every phase. Every record has the think params
    `think`, or `think_ms` 0. `raw` gives,
    by level, keys that replace those of each rank's raw file there, such as
    `agent_ops` and `agent_think_ns`, and the rank's steps are then the sum of
    its `agent_ops`."""
    minute = 0
    raw = raw or {}
    for level, rate in rates.items():
        agents, ranks = (level, 1) if sweep == "agents" else (16, level)
        steps = sum(raw[level]["agent_ops"]) if level in raw else rate * 60 // ranks
        for repeat in range(3):
            start = T0 + timedelta(minutes=minute)
            run_id = f"agent.session-{start:%Y%m%dT%H%M%SZ}-00000000"
            (root / f"{run_id}-agent").mkdir()
            listed = [f"{run_id}-agent/r0-startup.json"]
            listed.append(f"{run_id}-agent/r{ranks}-steady.json")
            files = []
            for rank in range(ranks):
                ops = [steps // agents] * agents
                if (level, repeat, rank) == (capped, 0, 0):
                    ops[0] = 30000
                doc = {"agent_ops": ops, "cpu": cpu, **raw.get(level, {})}
                data = json.dumps(doc).encode()
                path = f"{run_id}-agent/r{rank}-steady.json"
                (root / path).write_bytes(data)
                files.append((path, hashlib.sha256(data).hexdigest()))
            phase = make_phase(
                [(rank, 60 * SECOND, 0, steps) for rank in range(ranks)],
                name="steady",
                started_at=start,
            )
            checks = [
                SemanticsCheck(
                    property="close_to_open",
                    promised=True,
                    checked=1,
                    violations=1,
                    example="stale read",
                )
            ]
            record = make_record(
                phase,
                scenario="agent.session",
                params={
                    "agents_per_rank": agents,
                    "iterations": 30000,
                    **(think or {"think_ms": 0}),
                },
                job_id=f"{root.name}-{minute}" if proved else None,
                started_at=start,
                semantics=checks if (level, repeat) == (violated, 0) else (),
            ).model_copy(
                update={
                    "side_files": [
                        SideFile(path=p, kind="raw", sha256=sha)
                        for p, sha in files
                        + [(p, hashlib.sha256(b"").hexdigest()) for p in listed]
                    ]
                }
            )
            (root / f"{run_id}.json").write_text(record.model_dump_json())
            if proved and None not in cpu.get("cpu_max_ancestors", [None]):
                stable_readings(policy or root / "policy", record, cpu)
            minute += 1


def policy(root: Path) -> list[str]:
    """The `--policy` argv of the readings that `agent_records` wrote under
    `root`, and the `--site` argv of a site profile whose collector wrote
    them."""
    return ["--policy", str(root / "policy"), *site(root)]


AGENTS = {1: 45, 2: 90, 4: 180}


@pytest.mark.parametrize(
    ("sweep", "rates", "capped", "violated", "row"),
    [
        pytest.param(
            "agents",
            AGENTS,
            None,
            None,
            (
                "agents",
                [("pass", 3), ("pass", 3), ("pass", 3)],
                (
                    "at least 4 agents/node (highest level tested; 8 not run)"
                    " at 64 CPUs per rank"
                ),
            ),
            id="agents",
        ),
        pytest.param(
            "nodes",
            {1: 720, 2: 1440, 4: 2304},
            None,
            None,
            (
                "nodes",
                [("pass", 3), ("pass", 3), ("pass", 3)],
                (
                    "at least 4 nodes (highest level tested; 8 not run)"
                    " at 64 CPUs per rank"
                ),
            ),
            id="nodes",
        ),
        pytest.param(
            "agents",
            AGENTS,
            1,
            None,
            (
                "agents",
                [("hollow", 2), ("hollow", 3), ("hollow", 3)],
                "no reference: fewer than 3 ok repeats at level 1",
            ),
            id="AV9-cap",
        ),
        pytest.param(
            "agents",
            AGENTS,
            None,
            2,
            (
                "agents",
                [("pass", 3), ("fail", 3), ("pass", 3)],
                "nonmonotonic: fails at 2, passes at 4; no boundary stated",
            ),
            id="promised-violation",
        ),
    ],
)
def test_agent_scaling_table(
    tmp_path: Path,
    sweep: str,
    rates: dict[int, int],
    capped: int | None,
    violated: int | None,
    row: tuple[str, list[tuple[str, int]], str],
) -> None:
    records, out = tmp_path / "records", tmp_path / "out"
    records.mkdir()
    agent_records(records, sweep, rates, capped, violated)
    assert main(["report", str(records), "--out", str(out), *policy(records)]) == 0
    with open(out / "csv" / "agent_scaling.csv", newline="") as f:
        rows: list[dict[str, Any]] = list(csv.DictReader(f))
    levels = [[json.loads(lvl) for lvl in r["levels"].split(";")] for r in rows]
    assert [
        (r["sweep"], [(lvl["verdict"], lvl["ok_repeats"]) for lvl in found], r["text"])
        for r, found in zip(rows, levels, strict=True)
    ] == [row]
    summary = json.loads((out / "summary.json").read_text())
    SUMMARY_SCHEMA.validate(summary)


MISMATCH = ErrorInfo(
    kind=ErrorKind.VERIFY_MISMATCH, message="note read back wrong", rank=0
)
"""The error of a replaced attempt that read back wrong."""


def replaced_at(
    records: Path,
    agents: int,
    error: ErrorInfo = MISMATCH,
    complete: bool | None = None,
) -> None:
    """Add to the `agent_records` of `records` an earlier attempt of the first
    repeat at `agents` agents/node that failed with `error`, `verify_mismatch`
    by default, and holds `findings_complete` `complete`, which the `ok` repeat
    replaced."""
    found = [
        RunRecord.model_validate_json(f.read_text())
        for f in sorted(records.glob("agent.session-*.json"))
    ]
    first = next(r for r in found if r.params["agents_per_rank"] == agents)
    start = first.started_at - timedelta(seconds=30)
    replaced = first.model_copy(
        update={
            "run_id": f"agent.session-{start:%Y%m%dT%H%M%SZ}-00000000",
            "started_at": start,
            "finished_at": start + timedelta(seconds=1),
            "status": "failed",
            "error": error,
            "findings_complete": complete,
            "phases": [],
            "side_files": [],
        }
    )
    (records / f"{replaced.run_id}.json").write_text(replaced.model_dump_json())


def test_kept_defect_stops_the_frontier(tmp_path: Path) -> None:
    """Three `ok` repeats at each of 1, 2, and 4 agents/node pass the slowdown
    rule, but an earlier attempt of the first repeat at 2, which the later one
    replaced, failed with `verify_mismatch`. The kept defect fails every counted
    repeat at 2, so level 2 is `fail`, never `mixed`, and the sweep states no
    boundary, since level 4 passes."""
    records, out = tmp_path / "records", tmp_path / "out"
    records.mkdir()
    agent_records(records, "agents", AGENTS)
    replaced_at(records, 2)
    assert main(["report", str(records), "--out", str(out), *policy(records)]) == 0
    [row] = json.loads((out / "summary.json").read_text())["agent_scaling"]
    assert [(lvl["verdict"], lvl["failed_tests"]) for lvl in row["levels"]] == [
        ("pass", {}),
        ("fail", {"kept defect": 3}),
        ("pass", {}),
    ]
    assert (row["frontier_kind"], row["text"]) == (
        "nonmonotonic",
        "nonmonotonic: fails at 2, passes at 4; no boundary stated",
    )


def test_defect_only_level_reads_as_failing(tmp_path: Path) -> None:
    """Levels 1 and 2 pass, and 4 passes every test of the slowdown rule but its
    cell kept a defect, a replaced attempt that read back wrong. A defect is no
    slowdown, so the frontier is `fails at`, not a capacity between 2 and 4,
    and the answer names the defect test first at its level. Each level's
    steps fill the same 60 s, so its step p99 is a quarter of level 1's. A
    level whose data read back wrong gives no peak and no signal, so the peak
    is level 2's 90 steps/s, not level 4's 180."""
    records, out = tmp_path / "records", tmp_path / "out"
    records.mkdir()
    agent_records(records, "agents", AGENTS)
    replaced_at(records, 4)
    assert main(["report", str(records), "--out", str(out), *policy(records)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    [row] = summary["agent_scaling"]
    assert (row["frontier_kind"], row["text"]) == (
        "fails at",
        "last good 2 agents/node at 64 CPUs per rank; fails at 4: kept defect",
    )
    [surface] = summary["capacity_surface"]
    signals = "observed from 1 to 2 agents/node (not causes): no per-step value moved"
    assert (surface["peak"], surface["signals"]) == (2, f"{signals} 1.25x or more")
    assert scaling_answer(AgentScalingRow.model_validate(row)).endswith(
        "4 fail (kept defect in 3 of 3 counted repeats, efficiency 1, p99 ratio"
        " 0.25, slowest ratio 1, effective_cpus 64)"
    )


def test_an_unsettled_level_is_hollow(tmp_path: Path) -> None:
    """Levels 1, 2, and 4 pass, but an earlier attempt of the first repeat at 4,
    which the later one replaced, lost a rank before its findings all reached
    rank 0. Its cell is unsettled, unknown evidence and no defect, so no repeat
    at 4 counts: the level is `hollow`, its point names the cell's state and the
    level's, the frontier is unknown beyond 2, and the capacity peak is 2."""
    records, out = tmp_path / "records", tmp_path / "out"
    records.mkdir()
    agent_records(records, "agents", AGENTS)
    lost = ErrorInfo(kind=ErrorKind.RANK_LOST, message="lost rank 1", rank=1)
    replaced_at(records, 4, lost, complete=False)
    assert main(["report", str(records), "--out", str(out), *policy(records)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    [row] = summary["agent_scaling"]
    levels = row["levels"]
    assert [
        (lvl["verdict"], lvl["ok_repeats"], lvl["unsettled"]) for lvl in levels
    ] == [
        ("pass", 3, 0),
        ("pass", 3, 0),
        ("hollow", 0, 3),
    ]
    assert (row["frontier_kind"], row["text"]) == (
        "unknown beyond",
        "unknown beyond 2 at 64 CPUs per rank",
    )
    assert scaling_answer(AgentScalingRow.model_validate(row)).endswith(
        "; 4 hollow (0 of 3 repeats count, 3 unsettled)"
    )
    assert [r["peak"] for r in summary["capacity_surface"]] == [2]
    built = Summary.model_validate(summary)
    [cell] = [c for c in built.cells if c.unsettled is not None]
    assert hollow_reasons(built.agent_scaling, cell, built.cells) == [
        "unsettled record",
        "0 of 3 repeats count, 3 unsettled",
    ]


BAD = ScalingRepeat(180, 30 * MS, 0.8, True, violated=True, defect=True)
"""A repeat at 4 agents/node that passes every test but broke a promised check
in a cell that kept the defect."""


@pytest.mark.parametrize(
    ("levels", "expected"),
    [
        pytest.param(
            {**linear(1, 2), 4: [BAD] * 3},
            (
                "fails at",
                "last good 2 agents/node; fails at 4: promised check, kept defect",
            ),
            id="fails-at",
        ),
        pytest.param(
            {**linear(1), 2: [rep(90), rep(90), rep(50)], 4: [BAD] * 3},
            (
                "last good",
                "last good 1; mixed at 2; fails at 4: promised check, kept defect",
            ),
            id="mixed-before",
        ),
        pytest.param(
            {**linear(1, 2), 4: [BAD._replace(rate=100)] * 3},
            ("between", "between 2 and 4 agents/node"),
            id="slow-and-defect",
        ),
    ],
)
def test_frontier_of_a_level_that_fails_only_on_a_defect(
    levels: dict[int, list[ScalingRepeat]], expected: tuple[str, str]
) -> None:
    """A first failing level whose counted repeats failed only `promised check`
    and `kept defect` bounds no capacity, so the frontier reads `fails at`, also
    after mixed levels, while a level that also fails a slowdown test, here
    efficiency at 100 steps/s, keeps the words of a slowdown."""
    result = judge_scaling(levels, "agents/node")
    assert (result.frontier_kind, result.text) == expected


def test_harness_ceiling_level_counts(tmp_path: Path) -> None:
    """A level whose steady phases have the `harness ceiling:` caveat, here a
    700 ms gather tail of a 60 s phase, still counts, so the sweep reads as it
    would without the tail."""
    records, out = tmp_path / "records", tmp_path / "out"
    records.mkdir()
    tail = {"release_send_ns": 0, "gather_tail_ns": 700 * MS}
    raw = {4: {"agent_ops": [2700] * 4, "coordinator": tail}}
    agent_records(records, "agents", AGENTS, raw=raw)
    assert main(["report", str(records), "--out", str(out), *policy(records)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    (row,) = summary["agent_scaling"]
    assert [(lvl["verdict"], lvl["ok_repeats"]) for lvl in row["levels"]] == [
        ("pass", 3)
    ] * 3
    assert row["text"] == (
        "at least 4 agents/node (highest level tested; 8 not run) at 64 CPUs per rank"
    )
    caveat = (
        "harness ceiling: gathering agent reports took 700 ms, over 1% of the "
        "60.0 s steady window"
    )
    assert [caveat in c["caveats"] for c in summary["cells"]] == [False, False, True]


def paced(n: int, step_ms: int, bucket: int, progress: float) -> list[ScalingRepeat]:
    """Three repeats of `n` agents that each ran 120 steps of `step_ms` in a
    1,040 s wall, with `progress` steps per second of busy time each, the steps
    in latency histogram bucket `bucket`."""
    fair = 1.0 if n >= 3 else None
    repeat = ScalingRepeat(
        n * 120 / 1040,
        step_ms * MS,
        fair,
        True,
        agents=n,
        busy_rate=n * progress,
        progress_ratio=fair,
        histogram={bucket: n * 120},
    )
    return [repeat] * 3


def test_busy_basis_sees_a_slower_step() -> None:
    """At a 1,040 s wall of 120 steps per agent, steps of 32 ms in place of 20
    ms leave steps per second and the p99 test passing, and the busy rate
    falls to 0.625 of linear. Buckets 646 and 669 hold 20 ms and 32 ms, up to
    20,447,231 and 32,505,855 ns."""
    levels = {n: paced(n, 20, 646, 50.0) for n in (1, 4, 16, 64)}
    levels[128] = paced(128, 32, 669, 31.25)
    literal = judge_scaling(levels, "agents/node")
    think = judge_scaling(levels, "agents/node", basis="think")
    assert (literal.basis, literal.text, think.basis, think.text) == (
        "literal",
        "at least 128 agents/node (highest level tested; 256 not run)",
        "think",
        "between 64 and 128 agents/node",
    )
    top = think.levels[-1]
    assert top.efficiency is not None and top.p99_ratio is not None
    assert (top.verdict, top.failed_tests, top.efficiency.median) == (
        "fail",
        {"efficiency": 3},
        0.625,
    )
    assert round(top.p99_ratio.median, 4) == 1.5897
    assert [(lvl.pooled_p99_ns, lvl.pooled_steps) for lvl in think.levels] == [
        (20_447_231, 360),
        (20_447_231, 1440),
        (20_447_231, 5760),
        (20_447_231, 23040),
        (32_505_855, 46080),
    ]


def short(n: int, steps: int) -> list[ScalingRepeat]:
    """Three repeats of `n` agents that each ran `steps` steps, all of 20 ms
    but one of 100 ms, too few in a repeat for its own p99. Buckets 646 and
    719 hold 20 ms and 100 ms, up to 20,447,231 and 100,663,295 ns."""
    fair = 1.0 if n >= 3 else None
    repeat = ScalingRepeat(
        n,
        None,
        fair,
        True,
        agents=n,
        busy_rate=50.0 * n,
        progress_ratio=fair,
        histogram={646: (steps - 1) * n, 719: n},
    )
    return [repeat] * 3


@pytest.mark.parametrize(
    ("levels", "text", "levels_read"),
    [
        pytest.param(
            {1: short(1, 34), 4: short(4, 34), 16: short(16, 34)},
            "at least 16 agents/node (highest level tested; 32 not run)",
            [("pass", 100_663_295, 102), ("pass", 100_663_295, 408)],
            id="pooled-reference",
        ),
        pytest.param(
            {1: short(1, 33), 4: short(4, 33)},
            "no reference: level 1 has 99 steps over 3 counted repeats; "
            "a pooled p99 needs 100",
            [("99 steps pooled", None, 99), ("no reference", 100_663_295, 396)],
            id="short-reference",
        ),
        pytest.param(
            {1: short(1, 34), 4: short(4, 8), 16: short(16, 34)},
            "unknown beyond 1",
            [("pass", 100_663_295, 102), ("96 steps pooled", None, 96)],
            id="short-level",
        ),
    ],
)
def test_pooled_reference(
    levels: dict[int, list[ScalingRepeat]],
    text: str,
    levels_read: list[tuple[str, int | None, int]],
) -> None:
    """On busy time a repeat counts without its own p99, and the steps of a
    level's counted repeats pool to give its p99, which needs 100 steps. By
    the literal rule no such repeat counts."""
    think = judge_scaling(levels, "agents/node", basis="think")
    assert think.text == text
    assert [
        (
            hollow_why(lvl) if lvl.verdict == "hollow" else lvl.verdict,
            lvl.pooled_p99_ns,
            lvl.pooled_steps,
        )
        for lvl in think.levels[:2]
    ] == levels_read
    assert judge_scaling(levels, "agents/node").text == (
        "no reference: fewer than 3 ok repeats at level 1"
    )


def test_violated_repeat_without_busy_time_counts_and_fails() -> None:
    """A repeat with a promised violation counts as failing evidence on busy
    time too, even when its raw files give no busy time or latency histogram,
    and it leaves the reference and the pooled p99 as they were."""
    levels = {1: short(1, 34), 4: short(4, 34)}
    violated = ScalingRepeat(4.0, None, None, False, agents=4, violated=True)
    levels[4] = [*levels[4][:2], violated]
    think = judge_scaling(levels, "agents/node", basis="think")
    level_4 = think.levels[1]
    assert (level_4.verdict, level_4.ok_repeats, level_4.failed_tests) == (
        "mixed",
        3,
        {"promised check": 1},
    )
    assert (think.levels[0].pooled_p99_ns, level_4.pooled_steps) == (100_663_295, 272)


LEVEL_1 = {"agent_ops": [60], "agent_think_ns": [58_800 * MS]}
"""One agent that ran 60 steps in 1.2 s of the 60 s wall, 50 steps per second
of busy time."""
BUSY = (
    "agents per node on ext4:/mnt/fixture, judged on busy time (think 8215 ms "
    "mean, exponential): "
)
LEVEL_1_PASS = (
    "levels 1 pass (busy efficiency 1, pooled p99 ratio 1, slowest progress "
    "n/a: 1 agent, effective_cpus 64); "
)
AT_LEAST_4 = (
    "at least 4 agents/node (highest level tested; 8 not run) at 64 CPUs per rank; "
)
SLOWER_STEP = (
    "between 1 and 4 agents/node (2 not run) at 64 CPUs per rank; "
    + LEVEL_1_PASS
    + "4 fail (busy efficiency 0.5, pooled p99 ratio 0.25, slowest "
    "progress 1, effective_cpus 64)"
)


@pytest.mark.parametrize(
    ("level_4", "idle", "answer"),
    [
        pytest.param(
            {"agent_ops": [60] * 4, "agent_think_ns": [57_600 * MS] * 4},
            0,
            SLOWER_STEP,
            id="slower-step",
        ),
        pytest.param(
            {
                "agent_ops": [12, 5, 12, 13],
                "agent_think_ns": [59_760 * MS, 59_900 * MS, 59_760 * MS, 59_740 * MS],
            },
            0,
            AT_LEAST_4
            + LEVEL_1_PASS
            + "4 pass (busy efficiency 1, pooled p99 ratio 1.43, slowest progress "
            "1, effective_cpus 64)",
            id="think-luck",
        ),
        pytest.param(
            {
                "agent_ops": [0, 60, 60, 60],
                "agent_think_ns": [59_990 * MS, 58_800 * MS, 58_800 * MS, 58_800 * MS],
            },
            3,
            AT_LEAST_4
            + LEVEL_1_PASS
            + "4 pass (busy efficiency 1, pooled p99 ratio 0.333, slowest progress "
            "1, effective_cpus 64)",
            id="idle-agent",
        ),
        pytest.param(
            {
                "agent_ops": [0, 0, 60, 60],
                "agent_think_ns": [59_990 * MS, 59_990 * MS, 58_800 * MS, 58_800 * MS],
            },
            6,
            AT_LEAST_4
            + LEVEL_1_PASS
            + "4 pass (busy efficiency 1, pooled p99 ratio 0.5, slowest progress "
            "n/a: 2 agents, effective_cpus 64)",
            id="two-active",
        ),
        pytest.param(
            {
                "agent_ops": [0, 60, 60, 60],
                "agent_think_ns": [0, 58_800 * MS, 58_800 * MS, 58_800 * MS],
            },
            0,
            "between 1 and 4 agents/node (2 not run) at 64 CPUs per rank; "
            + LEVEL_1_PASS
            + "4 fail (busy efficiency 0.75, pooled p99 ratio 0.333, slowest "
            "progress 0, effective_cpus 64)",
            id="stuck-agent",
        ),
    ],
)
def test_think_sweep_on_busy_time(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    level_4: dict[str, list[int]],
    idle: int,
    answer: str,
) -> None:
    """A sweep with think time is judged on each agent's steps over the wall
    less its pauses. Steps of twice the time at 4 agents halve the busy
    efficiency, which steps per second over the wall leave at 1. Agents whose
    pauses happened to run long, so one made 5 steps where the others made
    12, keep their progress. An agent whose first pause filled the phase is
    idle and leaves the tests, so 2 active agents skip the slowest progress
    test. An agent that ran no step and never paused is stuck, not idle.
    docs/summary.md quotes the line of the slower step as its example."""
    records, out = tmp_path / "records", tmp_path / "out"
    records.mkdir()
    raw = {1: LEVEL_1, 4: level_4}
    agent_records(
        records, "agents", dict.fromkeys(raw, 0), think={"think_ms": 8215}, raw=raw
    )
    assert main(["report", str(records), "--out", str(out), *policy(records)]) == 0
    (row,) = json.loads((out / "summary.json").read_text())["agent_scaling"]
    assert (row["basis"], row["levels"][1]["idle_agents"]) == ("think", idle)
    assert (
        f"  agent.session: slowdown rule: {BUSY}{answer}\n" in capsys.readouterr().out
    )
    if answer == SLOWER_STEP:
        assert f"`{BUSY}{answer}`" in (ROOT / "docs" / "summary.md").read_text()


def test_think_sweep_keeps_allocation_confounds(tmp_path: Path) -> None:
    """Busy time changes which repeats count, not the rule that a frontier
    needs a proved CPU allocation, so without the readings that prove it the
    scan stops at level 1."""
    records, out = tmp_path / "records", tmp_path / "out"
    records.mkdir()
    raw = {1: LEVEL_1, 4: {"agent_ops": [60] * 4, "agent_think_ns": [57_600 * MS] * 4}}
    agent_records(
        records, "agents", dict.fromkeys(raw, 0), think={"think_ms": 8215}, raw=raw
    )
    assert main(["report", str(records), "--out", str(out)]) == 0
    (row,) = json.loads((out / "summary.json").read_text())["agent_scaling"]
    assert row["text"].startswith("confounded at 1: allocation stability unproved;")


@pytest.mark.parametrize(
    ("pause", "left_out"),
    [
        pytest.param(None, 0, id="missing"),
        pytest.param(0, 1, id="one-entry-short"),
        pytest.param(60 * SECOND, 0, id="pause-of-the-wall"),
    ],
)
def test_think_sweep_without_recorded_pauses(
    tmp_path: Path, pause: int | None, left_out: int
) -> None:
    """A repeat with think time whose raw files do not give each agent's pauses
    within the wall does not count, and its steady cell names why."""
    records, out = tmp_path / "records", tmp_path / "out"
    records.mkdir()
    raw: dict[int, dict[str, list[int]]] = {}
    for n in (1, 2):
        raw[n] = {"agent_ops": [120] * n}
        if pause is not None:
            raw[n]["agent_think_ns"] = [pause] * (n - left_out)
    agent_records(
        records, "agents", dict.fromkeys(raw, 0), think={"think_ms": 8215}, raw=raw
    )
    assert main(["report", str(records), "--out", str(out), *policy(records)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    (row,) = summary["agent_scaling"]
    assert row["text"] == "no reference: fewer than 3 ok repeats at level 1"
    assert [lvl["ok_repeats"] for lvl in row["levels"]] == [0, 0]
    caveats = [c["caveats"] for c in summary["cells"]]
    assert ["agent think not recorded" in c for c in caveats] == [True, True]


def test_think_sweep_with_every_agent_idle(tmp_path: Path) -> None:
    """A repeat whose one agent paused for the whole phase recorded its pause,
    so it gets no `agent think not recorded` caveat, but it has no busy rate
    and does not count."""
    records, out = tmp_path / "records", tmp_path / "out"
    records.mkdir()
    raw = {
        1: {"agent_ops": [0], "agent_think_ns": [59_999 * MS]},
        4: {"agent_ops": [60] * 4, "agent_think_ns": [58_800 * MS] * 4},
    }
    agent_records(
        records, "agents", dict.fromkeys(raw, 0), think={"think_ms": 8215}, raw=raw
    )
    assert main(["report", str(records), "--out", str(out), *policy(records)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    (row,) = summary["agent_scaling"]
    assert row["text"] == "no reference: fewer than 3 ok repeats at level 1"
    assert [lvl["ok_repeats"] for lvl in row["levels"]] == [0, 3]
    assert ["agent think not recorded" in c["caveats"] for c in summary["cells"]] == [
        False,
        False,
    ]


def test_busy_time_without_pauses_reads_as_literal(tmp_path: Path) -> None:
    """With every pause 0 the busy time is the wall, so the busy efficiency and
    the slowest progress equal the efficiency and the slowest agent ratio to
    the last bit, where a sum of each agent's steps per second in floats would
    not."""
    found = []
    for think_ms, pauses in ((0, {}), (8215, {"agent_think_ns": [0] * 4})):
        records, out = tmp_path / f"r{think_ms}", tmp_path / f"o{think_ms}"
        records.mkdir()
        raw = {
            1: {"agent_ops": [120], **({"agent_think_ns": [0]} if pauses else {})},
            4: {"agent_ops": [19, 23, 29, 31], **pauses},
        }
        agent_records(
            records,
            "agents",
            dict.fromkeys(raw, 0),
            think={"think_ms": think_ms},
            raw=raw,
        )
        assert main(["report", str(records), "--out", str(out), *policy(records)]) == 0
        (row,) = json.loads((out / "summary.json").read_text())["agent_scaling"]
        found.append(
            [
                (row["basis"], lvl["efficiency"]["median"], lvl["slowest_ratio"])
                for lvl in row["levels"]
            ]
        )
    fair = {"median": 19 / 23, "min": 19 / 23, "max": 19 / 23}
    assert found == [
        [("literal", 1.0, None), ("literal", 102 / 120 / 4, fair)],
        [("think", 1.0, None), ("think", 102 / 120 / 4, fair)],
    ]


PROFILE = {"think_ms": 0, "think_dist": "profile", "think_profile": "gaps@1"}


@pytest.mark.parametrize(
    ("params", "think", "basis"),
    [
        pytest.param(
            PROFILE | {"think_scale": 0.1, "think_max_ms": 60000},
            "think gaps@1 x 0.1, at most 60000 ms",
            "think",
            id="profile",
        ),
        pytest.param(
            PROFILE | {"think_scale": 0.0}, "think 0", "literal", id="profile-0"
        ),
        pytest.param(
            {
                "think_ms": 8215,
                "think_dist": "lognormal",
                "think_sigma": 0.91,
                "think_scale": 0.1,
                "think_max_ms": 60000,
            },
            "think 8215 ms mean x 0.1, lognormal sigma 0.91, at most 60000 ms",
            "think",
            id="lognormal",
        ),
    ],
)
def test_think_sweep_held_words(
    tmp_path: Path,
    params: dict[str, Any],
    think: str,
    basis: str,
    think_dir: Path,
) -> None:
    """A think sweep's held line gives its think params in the think words only,
    never in the workload words. A sweep that drew its pauses from a think
    profile reports on a host without that profile, since its words and its
    basis name the profile and its scale and never read its table."""
    records, out = tmp_path / "records", tmp_path / "out"
    records.mkdir()
    agent_records(records, "agents", {1: 50, 2: 100, 4: 200}, think=params)
    assert main(["report", str(records), "--out", str(out), *policy(records)]) == 0
    (row,) = json.loads((out / "summary.json").read_text())["agent_scaling"]
    assert (row["held"]["think"], row["basis"]) == (think, basis)
    assert row["held"]["workload"] == [
        "1,000 files",
        "64 MiB",
        "1 directory",
        "private",
        "copy start",
        "search pick 20",
        "edit 2",
        "note 256 B",
        "peer reads 4",
        "300 s",
    ]


def test_capacity_fleet_sweeps() -> None:
    """One record of each cell of capacity-fleet.yaml gives the shared target a
    nodes sweep of the fleet cells, and each target an agents sweep of the dense
    cells per `release`, the 1-node fleet cell being level 64 of the `sequential`
    one. fleet-local runs on one node only, so the node-local target has no nodes
    sweep."""
    plan = load_plan(ROOT / "examples" / "plans" / "capacity-fleet.yaml")
    model = load_scenario("agent.session").Params
    records = []
    for i, job in enumerate(expand(plan, require_paths=False)):
        if job.spec.repeat_index:
            continue
        start = T0 + timedelta(minutes=i)
        ranks = [(node, 60 * SECOND, 0, 1500) for node in range(job.spec.ranks)]
        params = model.model_validate(job.spec.params).model_dump(mode="json")
        records.append(
            make_record(
                make_phase(ranks, name="steady", started_at=start),
                scenario="agent.session",
                params=params,
                started_at=start,
                path=str(job.spec.target),
            )
        )
    sweeps = [
        (a.target_label, a.sweep, [lvl.level for lvl in a.levels])
        for a in build_summary(records, raws={}).agent_scaling
    ]
    assert sorted(sweeps) == [
        ("ext4:/mnt/shared/prism", "agents", [1, 64, 128, 512, 1024]),
        ("ext4:/mnt/shared/prism", "nodes", [1, 4, 16]),
        ("ext4:/tmp/prism-local", "agents", [1, 64, 128, 512, 1024]),
        ("ext4:/tmp/prism-local", "agents", [1, 128, 512, 1024]),
    ]


AT_64 = "at 64 CPUs per rank"


@pytest.mark.parametrize(
    ("levels", "confounds", "state", "text"),
    [
        pytest.param(
            {**linear(1, 2), 4: [rep(45)] * 3},
            {},
            ("between", AT_64, None),
            "between 2 and 4 agents/node at 64 CPUs per rank",
            id="failed",
        ),
        pytest.param(
            linear(1, 2, 4),
            {},
            ("at least", AT_64, None),
            "at least 4 agents/node (highest level tested; 8 not run) at 64 CPUs "
            "per rank",
            id="known",
        ),
        pytest.param(
            linear(1, 2, 4),
            {4: Confound("effective_cpus differs (64 vs 1)", [])},
            ("unknown beyond", AT_64, "4: effective_cpus differs (64 vs 1)"),
            "unknown beyond 2 at 64 CPUs per rank; confounded at 4: effective_cpus "
            "differs (64 vs 1)",
            id="unknown",
        ),
        pytest.param(
            {**linear(1, 2), 4: [rep(180), rep(180)]},
            {},
            ("unknown beyond", AT_64, None),
            "unknown beyond 2 at 64 CPUs per rank",
            id="hollow",
        ),
        pytest.param(
            {**linear(1), 2: [rep(90), rep(90), rep(45)], 4: [rep(45)] * 3},
            {},
            ("last good", AT_64, None),
            "last good 1 at 64 CPUs per rank; mixed at 2; slow at 4",
            id="mixed",
        ),
        pytest.param(
            {1: [rep(45), rep(45), rep(45, ok=False)], **linear(2)},
            {},
            ("no reference", None, None),
            "no reference: fewer than 3 ok repeats at level 1",
            id="no-reference",
        ),
    ],
)
def test_frontier_scope_and_stop_are_fields(
    levels: dict[int, list[ScalingRepeat]],
    confounds: dict[int, Confound],
    state: tuple[str, str | None, str | None],
    text: str,
) -> None:
    """A stated frontier carries its kind, its allocation scope, and the
    confounded level where the scan stopped as fields beside the text that
    words them, and a result that states no level carries neither."""
    result = judge_scaling(levels, "agents/node", confounds, AT_64)
    assert (result.frontier_kind, result.scope, result.stop_confound) == state
    assert result.text == text
