# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`validate_plan`: one located `{loc, msg}` entry per error, including the A/B and
neighbor rules and the runner's job rules, criterion metrics that every record
carries, and the scenarios a `semantics.` metric may name, as
docs/posix-semantics.md lists them."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from prism_bench.plan import QualificationPlan
from prism_bench.plan.expand import SEMANTICS_SCENARIOS, load_plan, validate_plan
from prism_bench.plan.model import CRITERION_METRICS
from prism_bench.scenarios import REGISTRY

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = PACKAGE_ROOT / "tests" / "fixtures" / "plans"


@pytest.mark.parametrize(
    ("case", "loc", "msg"),
    [
        pytest.param(
            "extra-param",
            "jobs[0].params.bogus",
            "unknown parameter 'bogus' for metadata.create",
            id="extra-param",
        ),
        pytest.param(
            "unknown-job", "criteria[0].job", "no job named 'ckpt'", id="unknown-job"
        ),
        pytest.param(
            "unknown-metric",
            "criteria[0].metric",
            "unknown metric 'throughput'",
            id="unknown-metric",
        ),
        pytest.param(
            "unit-mismatch",
            "criteria[0].unit",
            "unit 'ms' is time, metric throughput_bps is rate",
            id="unit-mismatch",
        ),
        pytest.param(
            "unknown-phase",
            "criteria[0].phase",
            "scenario metadata.create has no phase 'bogus'",
            id="unknown-phase",
        ),
        pytest.param(
            "baseline-unit",
            "criteria[0].unit",
            "baseline_target needs unit ratio",
            id="baseline-unit",
        ),
        pytest.param(
            "baseline-unknown",
            "criteria[0].baseline_target",
            "no target named 'v2'",
            id="baseline-unknown",
        ),
        pytest.param(
            "baseline-own-target",
            "criteria[0].baseline_target",
            "baseline_target is the job's target",
            id="baseline-own-target",
        ),
        pytest.param(
            "neighbor-metric",
            "criteria[0].metric",
            "metric neighbor_effect.slowdown_p99 needs a job with neighbor",
            id="neighbor-metric",
        ),
    ],
)
def test_validation_message(case: str, loc: str, msg: str) -> None:
    plan = load_plan(FIXTURES / f"{case}.yaml")
    assert validate_plan(plan) == [{"loc": loc, "msg": msg}]


def _plan(job: dict[str, Any], defaults: dict[str, Any]) -> QualificationPlan:
    return QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "t",
            "intent": "t",
            "targets": {
                "scratch": "/mnt/scratch",
                "scratch2": "/mnt/scratch2",
                "same": "/mnt/scratch",
            },
            "defaults": defaults,
            "jobs": [{"name": "m", "scenario": "metadata.create", **job}],
            "criteria": [
                {
                    "job": "m",
                    "phase": "create",
                    "metric": "wall_ns",
                    "op": "<=",
                    "value": 1,
                    "unit": "s",
                    "aggregate": "max",
                }
            ],
        }
    )


@pytest.mark.parametrize(
    ("job", "defaults", "errors"),
    [
        pytest.param(
            {"target": "scratch", "matrix": {"ranks": [1, 2], "file_size": [0, -1]}},
            {},
            [
                (
                    "jobs[0].matrix.file_size",
                    "Input should be greater than or equal to 0",
                )
            ],
            id="matrix-cell-once",
        ),
        pytest.param(
            {"target": "scratch", "ranks": 1},
            {"params": {"bogus": 1}},
            [
                (
                    "defaults.params.bogus",
                    "unknown parameter 'bogus' for metadata.create",
                )
            ],
            id="defaults",
        ),
        pytest.param(
            {
                "scenario": "metadata.stat",
                "target": "scratch",
                "ranks": 1,
                "params": {"hot": True},
            },
            {},
            [("jobs[0].params", "Value error, hot needs layout=shared")],
            id="params-model",
        ),
        pytest.param(
            {"target": "nfs"},
            {},
            [
                ("jobs[0].target", "no target named 'nfs'"),
                ("jobs[0].ranks", "no ranks in the job, its matrix, or defaults"),
            ],
            id="target-and-ranks",
        ),
        pytest.param(
            {"target": ["scratch", "scratch2", "nfs"], "ranks": 2},
            {},
            [("jobs[0].target", "no target named 'nfs'")],
            id="target-list-name",
        ),
        pytest.param(
            {"target": ["scratch", "same"], "ranks": 2},
            {},
            [("jobs[0].target", "a target list needs two distinct paths")],
            id="target-list-rule",
        ),
        pytest.param(
            {
                "target": "scratch",
                "ranks": 2,
                "params": {"duration_s": 1},
                "neighbor": {"ranks": 2, "scenario": "data.write", "target": "nfs"},
            },
            {},
            [("jobs[0].neighbor.target", "no target named 'nfs'")],
            id="neighbor-target-name",
        ),
        pytest.param(
            {
                "target": "scratch",
                "ranks": 2,
                "params": {"duration_s": 1},
                "neighbor": {"ranks": 1, "scenario": "data.write", "target": []},
            },
            {},
            [("jobs[0].neighbor", "a neighbor target list needs two distinct paths")],
            id="neighbor-target-list-empty",
        ),
        pytest.param(
            {
                "target": "scratch",
                "ranks": 2,
                "params": {"duration_s": 1},
                "neighbor": {
                    "ranks": 1,
                    "scenario": "data.write",
                    "target": ["scratch2"],
                },
            },
            {},
            [("jobs[0].neighbor", "a neighbor target list needs two distinct paths")],
            id="neighbor-target-list-one-path",
        ),
        pytest.param(
            {
                "target": "scratch2",
                "ranks": 2,
                "params": {"duration_s": 1},
                "neighbor": {
                    "ranks": 1,
                    "scenario": "data.write",
                    "target": ["scratch", "same"],
                },
            },
            {},
            [("jobs[0].neighbor", "a neighbor target list needs two distinct paths")],
            id="neighbor-target-list-repeated-path",
        ),
        pytest.param(
            {
                "target": "scratch",
                "matrix": {"ranks": [2, 4]},
                "params": {"duration_s": 1},
                "neighbor": {"ranks": 2, "scenario": "data.write"},
            },
            {},
            [("jobs[0].neighbor", "neighbor.ranks must be below ranks")],
            id="neighbor-rule",
        ),
    ],
)
def test_errors_point_at_their_source(
    job: dict[str, Any], defaults: dict[str, Any], errors: list[tuple[str, str]]
) -> None:
    found = validate_plan(_plan(job, defaults))
    assert found == [{"loc": loc, "msg": msg} for loc, msg in errors]


def test_criterion_metrics_in_record_schema() -> None:
    schema = json.loads((PACKAGE_ROOT / "schemas" / "record.v2.json").read_text())
    defs = schema["$defs"]

    def resolve(node: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in node:
            return resolve(defs[node["$ref"].rsplit("/", 1)[-1]])
        branches = [b for b in node.get("anyOf", []) if b.get("type") != "null"]
        return resolve(branches[0]) if len(branches) == 1 else node

    leaf_types = {}
    for metric in CRITERION_METRICS:
        node = defs["PhaseRecord"]
        for part in metric.split("."):
            node = resolve(node["properties"][part])
        leaf_types[metric] = node["type"]
    # One leaf reached through a $ref and an anyOf with null.
    assert leaf_types["onset_latency.p99_ns"] == "integer"
    assert set(leaf_types.values()) == {"integer", "number"}


def test_hazard_plan_validates() -> None:
    assert validate_plan(load_plan(FIXTURES / "hazard-bounds.yaml")) == []


def _hazard_plan(criterion: dict[str, Any]) -> QualificationPlan:
    """A plan of a coord.append, a coord.lock, a held swarm.board, and a
    `share=host` swarm.sqlite job, whose one criterion bounds lost appends unless
    `criterion` overrides its fields."""
    jobs = [
        ("append", "coord.append", {}),
        ("lock", "coord.lock", {}),
        ("board", "swarm.board", {"publish": "append", "writer_fd": "held"}),
        ("sqlite", "swarm.sqlite", {"share": "host"}),
    ]
    bound = {
        "job": "append",
        "phase": "append",
        "metric": "hazards.append.lost",
        "op": "<=",
        "value": 0,
        "unit": "count",
        "aggregate": "max",
        "timing": "any",
    }
    return QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "t",
            "intent": "t",
            "targets": {"shared": "/mnt/shared", "local": "/mnt/local"},
            "jobs": [
                {"name": n, "scenario": s, "target": "shared", "ranks": 4, "params": p}
                for n, s, p in jobs
            ],
            "criteria": [bound | criterion],
        }
    )


@pytest.mark.parametrize(
    ("criterion", "loc", "msg"),
    [
        pytest.param(
            {"job": "lock", "phase": "lock", "metric": "hazards.append.lost"},
            "criteria[0].metric",
            "metric hazards.append.lost needs scenario coord.append, "
            "job 'lock' runs coord.lock",
            id="append-scenario",
        ),
        pytest.param(
            {"metric": "hazards.stale_read.first_try_stale"},
            "criteria[0].metric",
            "metric hazards.stale_read.first_try_stale needs scenario "
            "coord.visibility or swarm.board, job 'append' runs coord.append",
            id="stale-read-scenario",
        ),
        pytest.param(
            {
                "job": "board",
                "phase": "race",
                "metric": "hazards.stale_read.first_try_stale_share",
                "unit": "ratio",
            },
            "criteria[0].metric",
            "metric hazards.stale_read.first_try_stale_share reads polls, "
            "and phase 'race' of swarm.board records none; "
            "use hazards.stale_read.poller_spread",
            id="race-polls",
        ),
        pytest.param(
            {
                "job": "board",
                "phase": "race",
                "metric": "hazards.stale_read.poller_spread",
                "unit": "ratio",
            },
            None,
            None,
            id="race-spread",
        ),
        pytest.param(
            {
                "job": "board",
                "phase": "race",
                "metric": "semantics.atomic_replace.violations",
                "unit": "count",
            },
            None,
            None,
            id="race-semantics",
        ),
        pytest.param(
            {
                "job": "board",
                "phase": "append",
                "metric": "hazards.stale_read.poller_spread",
                "unit": "ratio",
            },
            "criteria[0].metric",
            "metric hazards.stale_read.poller_spread reads readers' polls, "
            "and phase 'append' of swarm.board has no readers",
            id="append-no-readers",
        ),
        pytest.param(
            {"job": "lock", "phase": "lock", "metric": "hazards.sqlite.busy_retries"},
            "criteria[0].metric",
            "metric hazards.sqlite.busy_retries needs scenario swarm.sqlite, "
            "job 'lock' runs coord.lock",
            id="sqlite-scenario",
        ),
        pytest.param(
            {
                "job": "sqlite",
                "phase": "txn",
                "metric": "hazards.sqlite.read_p99_ns",
                "unit": "ms",
            },
            None,
            None,
            id="sqlite-read-time",
        ),
        pytest.param(
            {
                "job": "sqlite",
                "phase": "txn",
                "metric": "hazards.sqlite.reader_busy_retries",
            },
            None,
            None,
            id="sqlite-reader-count",
        ),
        pytest.param(
            {
                "job": "sqlite",
                "phase": "txn",
                "metric": "hazards.sqlite.read_max_ns",
                "unit": "s",
            },
            None,
            None,
            id="sqlite-read-max",
        ),
        pytest.param(
            {"unit": "ms"},
            "criteria[0].unit",
            "unit 'ms' is time, metric hazards.append.lost is count",
            id="count-unit",
        ),
        pytest.param(
            {"unit": "ratio", "baseline_target": "local"},
            "criteria[0].baseline_target",
            "metric hazards.append.lost is a count, so a baseline_target "
            "ratio is undefined when the baseline counts 0; "
            "write compare: difference, or bound it on each target",
            id="count-baseline",
        ),
        pytest.param(
            {"baseline_target": "local", "compare": "difference"},
            None,
            None,
            id="count-difference",
        ),
        pytest.param(
            {"unit": "ratio", "baseline_target": "local", "compare": "difference"},
            "criteria[0].unit",
            "unit 'ratio' is ratio, metric hazards.append.lost is count",
            id="count-difference-ratio-unit",
        ),
        pytest.param(
            {
                "metric": "hazards.append.lost_share",
                "unit": "ratio",
                "baseline_target": "local",
            },
            None,
            None,
            id="share-baseline",
        ),
    ],
)
def test_hazard_criterion_errors(
    criterion: dict[str, Any], loc: str | None, msg: str | None
) -> None:
    """A `hazards.` metric needs a job whose scenario records its block, the race
    phase of swarm.board records no polls, though its POSIX checks may be
    bounded, its append phase has no readers, a count
    takes unit `count`, and a count has no baseline ratio but a baseline
    difference, while a share has both."""
    found = validate_plan(_hazard_plan(criterion))
    assert found == ([] if msg is None else [{"loc": loc, "msg": msg}])


P50_MS = {"metric": "latency.p50_ns", "unit": "ms", "compare": "difference"}


@pytest.mark.parametrize(
    ("criterion", "loc", "msg"),
    [
        pytest.param(
            P50_MS,
            "criteria[0].compare",
            "compare difference needs baseline_target",
            id="no-baseline",
        ),
        pytest.param(
            {**P50_MS, "unit": "ratio", "baseline_target": "local"},
            "criteria[0].unit",
            "unit 'ratio' is ratio, metric latency.p50_ns is time",
            id="ratio-unit",
        ),
        pytest.param(
            {**P50_MS, "baseline_target": "local"},
            None,
            None,
            id="time-unit",
        ),
    ],
)
def test_difference_criterion_errors(
    criterion: dict[str, Any], loc: str | None, msg: str | None
) -> None:
    """A difference needs a baseline target and a unit of the metric's dimension."""
    found = validate_plan(_hazard_plan(criterion))
    assert found == ([] if msg is None else [{"loc": loc, "msg": msg}])


@pytest.mark.parametrize(
    ("criterion", "loc", "msg"),
    [
        pytest.param(
            {"metric": "semantics.append_atomic.violations"},
            None,
            None,
            id="count",
        ),
        pytest.param(
            {"metric": "semantics.append_atomic.violation_share", "unit": "ratio"},
            None,
            None,
            id="share",
        ),
        pytest.param(
            {"metric": "semantics.no_stale.violations"},
            "criteria[0].metric",
            "unknown metric 'semantics.no_stale.violations'",
            id="unknown-property",
        ),
        pytest.param(
            {"metric": "semantics.append_atomic.errors"},
            "criteria[0].metric",
            "unknown metric 'semantics.append_atomic.errors'",
            id="unknown-field",
        ),
        pytest.param(
            {"metric": "semantics.rename_exclusive.violations"},
            "criteria[0].metric",
            "metric semantics.rename_exclusive.violations needs scenario "
            "coord.claim, job 'append' runs coord.append",
            id="scenario",
        ),
        pytest.param(
            {"metric": "semantics.append_atomic.faults", "unit": "ms"},
            "criteria[0].unit",
            "unit 'ms' is time, metric semantics.append_atomic.faults is count",
            id="count-unit",
        ),
        pytest.param(
            {"metric": "semantics.append_atomic.violation_share"},
            "criteria[0].unit",
            "unit 'count' is count, metric semantics.append_atomic.violation_share "
            "is ratio",
            id="share-unit",
        ),
        pytest.param(
            {
                "metric": "semantics.append_atomic.violations",
                "unit": "ratio",
                "baseline_target": "local",
            },
            "criteria[0].baseline_target",
            "metric semantics.append_atomic.violations is a count, so a "
            "baseline_target ratio is undefined when the baseline counts 0; "
            "write compare: difference, or bound it on each target",
            id="count-baseline",
        ),
    ],
)
def test_semantics_criterion_errors(
    criterion: dict[str, Any], loc: str | None, msg: str | None
) -> None:
    """A `semantics.` metric names a property and a field, needs a job whose
    scenario checks the property, takes a unit of the field's dimension, and as a
    count has no baseline ratio."""
    found = validate_plan(_hazard_plan(criterion))
    assert found == ([] if msg is None else [{"loc": loc, "msg": msg}])


def test_publish_names_no_exclusive_property() -> None:
    """A `swarm.publish` job records `close_to_open` but none of
    `rename_exclusive`, `excl_create`, and `link_exclusive`, so a criterion of one
    of those on it names the scenario that checks the property."""
    bound = {
        "job": "publish",
        "phase": "evaluate",
        "op": "<=",
        "value": 0,
        "unit": "count",
        "aggregate": "max",
        "timing": "any",
    }
    properties = ("close_to_open", "rename_exclusive", "excl_create", "link_exclusive")
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "t",
            "intent": "t",
            "targets": {"shared": "/mnt/shared"},
            "jobs": [
                {
                    "name": "publish",
                    "scenario": "swarm.publish",
                    "target": "shared",
                    "ranks": 4,
                    "params": {},
                }
            ],
            "criteria": [
                bound | {"metric": f"semantics.{p}.violations"} for p in properties
            ],
        }
    )
    assert validate_plan(plan) == [
        {
            "loc": "criteria[1].metric",
            "msg": "metric semantics.rename_exclusive.violations needs scenario "
            "coord.claim, job 'publish' runs swarm.publish",
        },
        {
            "loc": "criteria[2].metric",
            "msg": "metric semantics.excl_create.violations needs scenario "
            "coord.lock, job 'publish' runs swarm.publish",
        },
        {
            "loc": "criteria[3].metric",
            "msg": "metric semantics.link_exclusive.violations needs scenario "
            "swarm.state, job 'publish' runs swarm.publish",
        },
    ]


def test_semantics_scenarios_match_doc() -> None:
    """`SEMANTICS_SCENARIOS` names, for each property, the scenarios that the
    "checked by" column of docs/posix-semantics.md names."""
    doc = (PACKAGE_ROOT / "docs" / "posix-semantics.md").read_text()
    section = doc.split("## Properties")[1].split("\n## ")[0]
    # A cell can hold an escaped pipe, as `O_CREAT \| O_EXCL` does.
    rows = [
        re.split(r"(?<!\\)\|", row)
        for row in section.splitlines()
        if row.startswith("| `")
    ]
    named = {
        row[1].strip(" `"): frozenset(
            name for name in re.findall(r"`([^`]+)`", row[3]) if name in REGISTRY
        )
        for row in rows
    }
    assert named == SEMANTICS_SCENARIOS
