# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The shards that CI's sharded jobs run, `PRISM_TEST_SHARD` of each of their jobs,
run every collected test exactly once, and this run holds the tests of the shard
`PRISM_TEST_SHARD` names, or all of them without it. The unit suite's shards are split
from this session's collection by the same `support.shards.split` that
`tests/conftest.py` calls, so the test sees the suite that CI's check and floor-check
jobs collect without collecting it again. Every step that sets `PRISM_TEST_SHARD`
runs each of its shards, 1/9 to 9/9 for the check job's unit suite, 1/7 to 7/7 for
the integration suite, 1/3 to 3/3 for the lock model suite, and 1/2 and 2/2 for the
others, once for each value of its job's other matrix keys, such as each Python
version."""

import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import conftest
import pytest
from support import ci_workflow, shards

HALVES = ["1/2", "2/2"]
THIRDS = ["1/3", "2/3", "3/3"]
UNIT_SHARDS = [f"{k}/9" for k in range(1, 10)]
SEVENTHS = [f"{k}/7" for k in range(1, 8)]
UNIT_FLOOR = (
    "pytest -q -n auto -m 'not integration' --durations=10 -o faulthandler_timeout=300"
)
TORCH_FLOOR = (
    "pytest -q -n auto -m 'not integration' -k 'torch or checkpoint or synthetic_model' "
    "--durations=10 -o faulthandler_timeout=300"
)
GLOO = (
    "pytest -q tests/integration/test_checkpoint_gloo.py --durations=10 "
    "-o faulthandler_timeout=300"
)
CHECKPOINT = (
    "pytest -q -m integration tests/unit/test_checkpoint.py --durations=10 "
    "-o faulthandler_timeout=300"
)


def _shard(items: list[pytest.Item], value: str) -> set[str]:
    return {item.nodeid for item in shards.split(items, value)[0]}


def _unit_shards(job: str) -> list[str]:
    """The `PRISM_TEST_SHARD` value of the unit suite step of each job of `job`, the
    one that runs every unit test, not floor-check's line of the torch tests."""
    spec = ci_workflow.jobs()[job]
    [unit] = [
        s
        for s in spec["steps"]
        if "PRISM_TEST_SHARD" in s.get("env", {})
        and "-m 'not integration'" in s["run"]
        and " -k " not in s["run"]
    ]
    return [
        ci_workflow.expand(unit["env"]["PRISM_TEST_SHARD"], m)
        for m in ci_workflow.combinations(spec)
    ]


@pytest.mark.parametrize(
    ("job", "expected"), [("check", UNIT_SHARDS), ("floor-check", HALVES)]
)
def test_ci_shards_run_every_collected_test_once(
    request: pytest.FixtureRequest, job: str, expected: list[str]
) -> None:
    collected = request.config.stash[shards.COLLECTED]
    every = {item.nodeid for item in collected}
    values = sorted(set(_unit_shards(job)))
    run = [_shard(collected, value) for value in values]
    assert (values, set().union(*run), sum(map(len, run)), len(every)) == (
        expected,
        every,
        len(collected),
        len(collected),
    )
    value = request.config.stash[shards.SHARD]
    own = every if value is None else _shard(collected, value)
    assert {item.nodeid for item in request.session.items} == own


def test_each_sharded_step_runs_each_shard_once_per_matrix_value() -> None:
    """The integration and gloo runs collect tests this session leaves out, so this
    checks their steps by their shard values: a step that ran shard 1/2 twice for a
    Python version, or never ran 2/2, would skip tests there."""
    runs: dict[tuple[str, str, tuple[object, ...]], list[str]] = {}
    for name, job in ci_workflow.jobs().items():
        for step in job["steps"]:
            if "PRISM_TEST_SHARD" not in step.get("env", {}):
                continue
            for m in ci_workflow.combinations(job):
                others = tuple(v for k, v in m.items() if k != "shard")
                key = (name, step.get("name", step["run"]), others)
                value = ci_workflow.expand(step["env"]["PRISM_TEST_SHARD"], m)
                runs.setdefault(key, []).append(value)
    expected: dict[tuple[str, str, tuple[object, ...]], list[str]] = {
        **{
            ("check", "unit suite, 240 s budget", (v,)): UNIT_SHARDS
            for v in ("3.10", "3.11", "3.12", "3.13")
        },
        **{
            ("floor-check", step, (v,)): HALVES
            for v in ("3.10", "3.13")
            for step in (UNIT_FLOOR, TORCH_FLOOR, GLOO, CHECKPOINT)
        },
        ("integration", "integration suite, 420 s budget", ()): SEVENTHS,
        ("lock-model", "lock model suite, 420 s budget", ()): THIRDS,
    }
    assert {key: sorted(values) for key, values in runs.items()} == expected


def test_slow_integration_tests_share_no_shard(request: pytest.FixtureRequest) -> None:
    """No shard of the integration job runs two of the tests of `support.shards.SLOW`,
    and the job collects each of them, so a renamed or removed test fails here instead
    of dropping out of the first deal."""
    if request.config.args_source is not pytest.Config.ArgsSource.TESTPATHS:
        pytest.skip("only a run of the whole suite collects the integration tests")
    if not (Path(__file__).resolve().parents[1] / "agent_evals").is_dir():
        pytest.skip(
            "a tree without tests/agent_evals cannot collect the integration suite"
        )

    job = ci_workflow.jobs()["integration"]
    [step] = [s for s in job["steps"] if "PRISM_TEST_SHARD" in s.get("env", {})]
    values = [
        ci_workflow.expand(step["env"]["PRISM_TEST_SHARD"], m)
        for m in ci_workflow.combinations(job)
    ]
    ignored = tuple(f"{path}::" for path in re.findall(r"--ignore=(\S+)", step["run"]))
    suite = [
        item
        for item in request.config.stash[shards.EVERY]
        if item.get_closest_marker("integration") is not None
        and not item.nodeid.startswith(ignored)
    ]
    run = {
        value: sorted(_shard(suite, value).intersection(shards.SLOW))
        for value in values
    }
    assert (
        sorted(name for names in run.values() for name in names),
        {value: names for value, names in run.items() if len(names) >= 2},
    ) == (sorted(shards.SLOW), {})


def test_tests_go_to_the_shards_in_turn_by_node_id() -> None:
    """The tests of one file spread over the shards, and each shard keeps the
    collection's order."""
    nodeids = ["b.py::t", "a.py::t1", "a.py::t2", "a.py::t3", "c.py::t"]
    items = cast(list[pytest.Item], [SimpleNamespace(nodeid=n) for n in nodeids])
    assert [[i.nodeid for i in shards.split(items, v)[0]] for v in HALVES] == [
        ["a.py::t1", "a.py::t3", "c.py::t"],
        ["b.py::t", "a.py::t2"],
    ]


def test_slow_tests_go_to_the_shards_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests of `SLOW` go to the shards first, one to each, and the other tests
    follow in turn by node id, so two slow tests that the deal by node id alone puts in
    one shard get one shard each."""
    monkeypatch.setattr(shards, "SLOW", ("a.py::t1", "a.py::t3"))
    nodeids = ["b.py::t", "a.py::t1", "a.py::t2", "a.py::t3", "c.py::t"]
    items = cast(list[pytest.Item], [SimpleNamespace(nodeid=n) for n in nodeids])
    assert [[i.nodeid for i in shards.split(items, v)[0]] for v in HALVES] == [
        ["a.py::t1", "a.py::t2", "c.py::t"],
        ["b.py::t", "a.py::t3"],
    ]


@pytest.mark.parametrize("value", ["0/2", "3/2", "2", "a/2", ""])
def test_a_shard_outside_k_of_n_is_refused(value: str) -> None:
    with pytest.raises(ValueError):
        shards.parse(value)


def test_a_pytest_that_a_test_starts_runs_all_its_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shard leaves the environment once the session has split its tests, so a
    pytest that a test starts, such as the scorer's run of one test module, runs all
    of its tests and not the share that the same shard would give it."""
    monkeypatch.setenv("PRISM_TEST_SHARD", "2/2")
    config = SimpleNamespace(
        stash=pytest.Stash(), hook=SimpleNamespace(pytest_deselected=lambda items: None)
    )
    items = [SimpleNamespace(nodeid=n) for n in ("a.py::t", "b.py::t")]
    conftest.pytest_collection_modifyitems(
        cast(pytest.Config, config), cast(list[pytest.Item], items)
    )
    assert (
        os.environ.get("PRISM_TEST_SHARD"),
        config.stash[shards.SHARD],
        [item.nodeid for item in items],
    ) == (None, "2/2", ["b.py::t"])
