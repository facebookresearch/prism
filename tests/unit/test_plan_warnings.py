# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`plan_warnings` and the duration rule behind it: a think sweep whose level 1
runs too short, whose `iterations` cap an agent can reach, or whose
`duration_s` is null, `agent.session` sweeps split by `duration_s` or
`iterations`, and a `latency.p99_ns` criterion on too few ops, as `prism plan
validate` and `prism plan expand --site` print them. Warnings never fail a plan."""

import json
import math
from pathlib import Path
from typing import Any

import pytest
from support.profiles import think_doc

from prism_bench.cli import main
from prism_bench.plan import QualificationPlan
from prism_bench.plan.expand import (
    P99_OPS_NEEDED,
    THINK_STEPS_NEEDED,
    plan_warnings,
    think_duration_s,
)
from prism_bench.summary import MIN_CLEAR_REPEATS, PERCENTILE_FLOORS

ROOT = Path(__file__).resolve().parents[2]
LOCAL_SITE = ROOT / "sites" / "local.yaml"
LOCAL_SMOKE = ROOT / "examples" / "plans" / "local-smoke.yaml"

SHORT_THINK = {
    "name": "think",
    "params": {"think_ms": 8215, "duration_s": 300, "iterations": 50},
    "matrix": {"agents_per_rank": [1, 4]},
}
THINK = "think 8215 ms mean, exponential"
W1 = (
    f"{THINK}: duration_s 300 gives level 1 about 36 steps per repeat and judging "
    "needs 34 in nearly every repeat; set duration_s to at least 410 (34 steps x "
    "8.27 s per step and pause x margin 1.44)"
)
W2 = (
    f"{THINK}: iterations 50 can stop an agent before duration_s 300 ends, and a "
    "repeat with an agent at the cap does not count; set iterations to at least 73"
)
SPLIT = (
    "jobs[{0}] differs from jobs[{1}] only in agents_per_rank and {2}, and has no "
    "agents_per_rank 1; prism report judges a level only against level 1 of the "
    "levels that share every other param, so it judges no level of jobs[{0}]"
)


def plan(*jobs: dict[str, Any]) -> QualificationPlan:
    return QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "think",
            "intent": "t",
            "targets": {
                t: f"/mnt/{t}"
                for t in dict.fromkeys(j.get("target", "fs") for j in jobs)
            },
            "jobs": [
                {"scenario": "agent.session", "target": "fs", "ranks": 1, **j}
                for j in jobs
            ],
        }
    )


@pytest.mark.parametrize(
    ("mean_ns", "cv", "needed", "seconds"),
    [
        (8_215_224_950, 1.1353262, 34, 422.0),
        (8_215_224_950, 1.1353262, 100, 1068.2),
        (8_215_000_000, 1.0, 34, 405.2),
        (8_215_000_000, 1.0, 100, 1039.4),
        (30_000_000_000, 0.0, 34, 1021.7),
    ],
)
def test_duration_rule_examples(
    mean_ns: float, cv: float, needed: int, seconds: float
) -> None:
    assert think_duration_s(mean_ns, cv, needed) == pytest.approx(seconds, abs=0.05)


def test_steps_needed_pool_the_p99_floor() -> None:
    """The counted level 1 repeats that a reference needs pool a p99's steps."""
    floor = PERCENTILE_FLOORS["p99"][1]
    assert THINK_STEPS_NEEDED == math.ceil(floor / MIN_CLEAR_REPEATS) == 34


@pytest.mark.parametrize(
    ("params", "least", "words"),
    [
        pytest.param(
            {"think_ms": 22, "duration_s": 900},
            25000,
            "think 22 ms mean, exponential",
            id="float-cycle",
        ),
        pytest.param(
            {"think_ms": 50, "duration_s": 300.1},
            6002,
            "think 50 ms mean, exponential",
            id="decimal-run",
        ),
        pytest.param(
            {"think_ms": 60, "duration_s": 1.1},
            20,
            "think 60 ms mean, exponential",
            id="short-decimal-run",
        ),
        pytest.param(
            {"think_ms": 22, "think_scale": 0.7, "duration_s": 654},
            20000,
            "think 22 ms mean x 0.7, exponential",
            id="decimal-mean",
        ),
    ],
)
def test_iterations_at_twice_the_mean_steps_draw_no_warning(
    params: dict[str, Any], least: int, words: str
) -> None:
    """Each run holds a whole number of mean steps of think time and the 50 ms step
    guess, counted in the whole ns the run takes: 900 s holds 12,500 steps of 72 ms,
    though 1800 / 0.072 is 25000.000000000004, 300.1 s holds 3,001 of 100 ms, though
    the float 300.1 lies above 300.1, 1.1 s holds 10 of 110 ms, and 654 s holds
    10,000 of 65.4 ms, though 22 * 0.7 ms is the float 15399999.999999998 ns. So
    iterations at twice the steps draw no warning, and one fewer asks for them."""

    def job(iterations: int) -> dict[str, Any]:
        return {
            "name": "think",
            "params": {**params, "agents_per_rank": 4, "iterations": iterations},
        }

    duration = params["duration_s"]
    assert plan_warnings(plan(job(least))) == []
    assert plan_warnings(plan(job(least - 1))) == [
        {
            "loc": "jobs[0].params.iterations",
            "msg": (
                f"{words}: iterations {least - 1} can stop an agent before "
                f"duration_s {duration} ends, and a repeat with an agent at the cap "
                f"does not count; set iterations to at least {least}"
            ),
        }
    ]


def test_level_one_steps_count_the_whole_ns_of_the_run() -> None:
    """247.95 s holds exactly 30 mean steps of 8,215 ms think time and the 50 ms
    step guess, though 247.95 / 8.265 is 29.999999999999996 and the float 247.95
    lies under 247.95, so level 1 gets about 30 steps, not 29."""
    job = {"name": "think", "params": {"think_ms": 8215, "duration_s": 247.95}}
    assert plan_warnings(plan(job)) == [
        {
            "loc": "jobs[0].params.duration_s",
            "msg": (
                f"{THINK}: duration_s 247.95 gives level 1 about 30 steps per repeat "
                "and judging needs 34 in nearly every repeat; set duration_s to at "
                "least 410 (34 steps x 8.27 s per step and pause x margin 1.44)"
            ),
        }
    ]


def test_plan_warns_short_think_sweep() -> None:
    """Both levels share one `duration_s` and `iterations`, so each warning comes
    once, and only the one-agent level gets the duration warning."""
    assert plan_warnings(plan(SHORT_THINK)) == [
        {"loc": "jobs[0].params.duration_s", "msg": W1},
        {"loc": "jobs[0].params.iterations", "msg": W2},
    ]


@pytest.mark.parametrize(
    ("job", "expected"),
    [
        pytest.param(
            {"params": {"think_ms": 8215, "duration_s": 300, "agents_per_rank": 4}},
            [],
            id="no-level-1",
        ),
        pytest.param(
            {"params": {"think_ms": 8215, "duration_s": 300}, "ranks": 2},
            [],
            id="two-ranks",
        ),
        pytest.param(
            {"params": {"think_ms": 8215, "duration_s": 410}},
            [],
            id="long-enough",
        ),
        pytest.param(
            {"params": {"think_ms": 8000, "duration_s": 394}},
            [
                {
                    "loc": "jobs[0].params.duration_s",
                    "msg": "think 8000 ms mean, exponential: duration_s 394 gives "
                    "level 1 about 48 steps per repeat and judging needs 34 in "
                    "nearly every repeat; set duration_s to at least 395 (34 steps "
                    "x 8.05 s per step and pause x margin 1.44)",
                }
            ],
            id="just-short",
        ),
        pytest.param(
            {"params": {"think_ms": 8215}, "matrix": {"duration_s": [300]}},
            [{"loc": "jobs[0].matrix.duration_s", "msg": W1}],
            id="matrix-loc",
        ),
        pytest.param(
            {"params": {"think_ms": 8215, "duration_s": 300, "iterations": 73}},
            [{"loc": "jobs[0].params.duration_s", "msg": W1}],
            id="iterations-enough",
        ),
        pytest.param(
            {"params": {"think_ms": 100, "duration_s": None}},
            [
                {
                    "loc": "jobs[0].params.duration_s",
                    "msg": "think 100 ms mean, exponential: duration_s null runs "
                    "every agent to the cap of iterations 30000 steps, so no repeat "
                    "counts; set duration_s by the duration rule "
                    "(docs/qualification.md#warnings)",
                }
            ],
            id="null-duration",
        ),
        pytest.param({"params": {"duration_s": None}}, [], id="think-0"),
    ],
)
def test_think_warning_cases(job: dict[str, Any], expected: list[Any]) -> None:
    assert plan_warnings(plan({"name": "j", **job})) == expected


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        pytest.param(
            {"params": {"agents_per_rank": 1, "duration_s": 60}},
            {"params": {"agents_per_rank": 64, "duration_s": 425}},
            [{"loc": "jobs[1]", "msg": SPLIT.format(1, 0, "duration_s (425 vs 60)")}],
            id="duration",
        ),
        pytest.param(
            {"params": {"agents_per_rank": 64, "duration_s": 425}},
            {"params": {"agents_per_rank": 1, "duration_s": 60}},
            [{"loc": "jobs[0]", "msg": SPLIT.format(0, 1, "duration_s (425 vs 60)")}],
            id="level-1-later",
        ),
        pytest.param(
            {"params": {"duration_s": 60}, "matrix": {"agents_per_rank": [1, 4, 16]}},
            {"params": {"duration_s": 425}, "matrix": {"agents_per_rank": [16, 64]}},
            [{"loc": "jobs[1]", "msg": SPLIT.format(1, 0, "duration_s (425 vs 60)")}],
            id="shared-level",
        ),
        pytest.param(
            {"params": {"agents_per_rank": 4, "duration_s": 60}},
            {"params": {"agents_per_rank": 64, "duration_s": 425}},
            [],
            id="no-level-1",
        ),
        pytest.param(
            {"params": {"agents_per_rank": 1, "iterations": 100, "duration_s": None}},
            {"params": {"agents_per_rank": 4, "iterations": 400}},
            [
                {
                    "loc": "jobs[1]",
                    "msg": SPLIT.format(
                        1, 0, "duration_s (300 vs null) and iterations (400 vs 100)"
                    ),
                }
            ],
            id="duration-and-iterations",
        ),
        pytest.param(
            {"params": {"agents_per_rank": 1, "iterations": 30_000}},
            {"params": {"agents_per_rank": 4, "iterations": 1_234_567}},
            [
                {
                    "loc": "jobs[1]",
                    "msg": SPLIT.format(1, 0, "iterations (1234567 vs 30000)"),
                }
            ],
            id="large-iterations",
        ),
        pytest.param(
            {"params": {"agents_per_rank": 1, "duration_s": 60}},
            {"params": {"agents_per_rank": 64, "duration_s": 425, "seed": 2}},
            [],
            id="other-param",
        ),
        pytest.param(
            {"params": {"agents_per_rank": 1, "duration_s": 60}},
            {"params": {"agents_per_rank": 64, "duration_s": 60}},
            [],
            id="one-sweep",
        ),
        pytest.param(
            {"params": {"agents_per_rank": 1, "duration_s": 60}},
            {"target": "fs2", "params": {"agents_per_rank": 64, "duration_s": 425}},
            [],
            id="other-target",
        ),
    ],
)
def test_plan_warns_split_sweep(
    a: dict[str, Any], b: dict[str, Any], expected: list[Any]
) -> None:
    assert plan_warnings(plan({"name": "a", **a}, {"name": "b", **b})) == expected


def test_two_whole_sweeps_at_two_durations_do_not_warn() -> None:
    """Sweeps that both hold level 1 are two sweeps on purpose, not one split,
    and cells on two ranks form no agents sweep, so they split none."""
    a = {
        "name": "a",
        "params": {"duration_s": 60},
        "matrix": {"agents_per_rank": [1, 4]},
    }
    b = {**a, "name": "b", "params": {"duration_s": 425}}
    c = {"name": "c", "ranks": 2, "params": {"duration_s": 900, "agents_per_rank": 16}}
    d = {**c, "name": "d", "params": {"duration_s": 120, "agents_per_rank": 8}}
    e = {**c, "name": "e", "params": {"duration_s": 60, "agents_per_rank": 1}}
    assert plan_warnings(plan(a, b, c, d, e)) == []


def test_p99_criterion_on_too_few_ops() -> None:
    """A p99 criterion warns once per cell whose phase pools fewer than 100 ops in
    a repeat, at the floor that the record's p99 needs. A stonewalled phase makes
    no claim."""
    assert P99_OPS_NEEDED == PERCENTILE_FLOORS["p99"][1]
    p99 = {"metric": "latency.p99_ns", "op": "<=", "value": 2, "unit": "s"}
    doc = {
        "schema": "prism.plan/v1",
        "name": "p99",
        "intent": "t",
        "targets": {"fs": "/mnt/fs"},
        "jobs": [
            {
                "name": "import",
                "scenario": "workflow.python_import",
                "target": "fs",
                "params": {"events": 10},
                "matrix": {"ranks": [1, 8, 10]},
            },
            {"name": "steady", "scenario": "agent.session", "target": "fs", "ranks": 1},
        ],
        "criteria": [
            {"job": "import", "phase": "import", "aggregate": "max", **p99},
            {"job": "steady", "phase": "steady", "aggregate": "max", **p99},
        ],
    }
    assert plan_warnings(QualificationPlan.model_validate(doc)) == [
        {
            "loc": "criteria[0]",
            "msg": (
                f"the {n}-rank cell of import runs {n * 10} import ops per repeat "
                f"({n} x 10), and a record holds latency.p99_ns only from 100, so "
                "the criterion is inconclusive there"
            ),
        }
        for n in (1, 8)
    ]


@pytest.mark.parametrize(
    ("scenario", "phase", "ranks", "params"),
    [
        pytest.param("swarm.eventlog", "poll", 4, {"duration_s": None}, id="co-phase"),
        pytest.param(
            "swarm.board", "race", 4, {"placement": "same_node"}, id="ops-vary"
        ),
        pytest.param("agent.session", "steady", 1, {"iterations": 50}, id="stonewall"),
    ],
)
def test_p99_rule_claims_no_unfixed_op_count(
    scenario: str, phase: str, ranks: int, params: dict[str, Any]
) -> None:
    """A co-phase, whose `iterations` is 0, a phase whose op count varies by rank,
    and a stonewalled phase, whose `iterations` is only a cap, get no p99 warning,
    since the plan does not fix their op count."""
    doc = {
        "schema": "prism.plan/v1",
        "name": "p99",
        "intent": "t",
        "targets": {"fs": "/mnt/fs"},
        "jobs": [
            {
                "name": "j",
                "scenario": scenario,
                "target": "fs",
                "ranks": ranks,
                "params": params,
            }
        ],
        "criteria": [
            {
                "job": "j",
                "phase": phase,
                "metric": "latency.p99_ns",
                "op": "<=",
                "value": 2,
                "unit": "s",
                "aggregate": "max",
            }
        ],
    }
    assert plan_warnings(QualificationPlan.model_validate(doc)) == []


def test_plan_validate_warnings_json_only_when_present(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["plan", "validate", str(LOCAL_SMOKE), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "valid": True,
        "plan": "local-smoke",
        "jobs": 18,
        "criteria": 3,
    }
    path = tmp_path / "plan.yaml"
    path.write_text(
        json.dumps(plan(SHORT_THINK).model_dump(mode="json", by_alias=True))
    )
    assert main(["plan", "validate", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "valid": True,
        "plan": "think",
        "jobs": 2,
        "criteria": 0,
        "warnings": [
            {"loc": "jobs[0].params.duration_s", "msg": W1},
            {"loc": "jobs[0].params.iterations", "msg": W2},
        ],
    }
    assert main(["plan", "validate", str(path)]) == 0
    out = capsys.readouterr()
    assert out.out == "think: valid, 2 jobs, 0 criteria\n"
    assert out.err == (
        f"warning: jobs[0].params.duration_s: {W1}\n"
        f"warning: jobs[0].params.iterations: {W2}\n"
    )


def test_plan_expand_site_lists_warnings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "plan.yaml"
    doc = plan(SHORT_THINK).model_dump(mode="json", by_alias=True)
    doc["targets"] = {"fs": None}
    path.write_text(json.dumps(doc))
    site = tmp_path / "site.yaml"
    site.write_text(LOCAL_SITE.read_text().replace("scratch:", "fs:"))
    argv = ["plan", "expand", str(path), "--site", str(site), "--out", str(tmp_path)]
    assert main([*argv, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["warnings"] == [
        f"jobs[0].params.duration_s: {W1}",
        f"jobs[0].params.iterations: {W2}",
    ]


def test_think_profile_warning(think_dir: Path) -> None:
    """A cell that draws its pauses from a think profile gets the duration
    warning from the profile's mean and spread."""
    profile = think_doc("gaps", 1, [(0.0, 1.0), (0.5, 4.0), (1.0, 16.0)])
    (think_dir / "gaps@1.json").write_text(json.dumps(profile))
    params = {"think_dist": "profile", "think_profile": "gaps", "duration_s": 120}
    assert plan_warnings(plan({"name": "j", "params": params})) == [
        {
            "loc": "jobs[0].params.duration_s",
            "msg": "think gaps@1: duration_s 120 gives level 1 about 21 steps per "
            "repeat and judging needs 34 in nearly every repeat; set duration_s to "
            "at least 250 (34 steps x 5.46 s per step and pause x margin 1.33)",
        }
    ]
