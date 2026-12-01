# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The read sets that the agent, swarm, and coord scenarios, and `workflow.git_clone`
in status mode, name with `RunContext.read_set`: what each rank names for each
stage, that the runner never reads them, and that `tools/fault_matrix.py` keeps no
glob they replace."""

import os
from pathlib import Path
from typing import Any

import fault_matrix
import pytest
from support.planted import run_ranks

import prism_bench.runner
from prism_bench.scenarios import load_scenario
from prism_bench.scenarios.base import RunContext

SAME_NODE = {"placement": "same_node"}
SMALL_AGENT = {
    "num_files": 2,
    "total_bytes": "8KiB",
    "search_files": 1,
    "edit_files": 1,
    "iterations": 2,
}
PAIRED = {"pairing": "same_node"}
DECLARED: dict[str, tuple[dict[str, Any], list[dict[str, list[str]]]]] = {
    "agent.session": (
        SMALL_AGENT,
        [
            {
                "startup": [
                    "prism-agent/RUN/src/d0000/f00000000",
                    "prism-agent/RUN/src/d0000/f00000001",
                ]
            },
            {
                "startup": [
                    "prism-agent/RUN/src/d0000/f00000000",
                    "prism-agent/RUN/src/d0000/f00000001",
                ]
            },
        ],
    ),
    "coord.append": ({}, [{"verify": ["prism-RUN/log"]}, {}]),
    "coord.claim": (
        {"shards": 2},
        [
            {
                "claim": [
                    "prism-RUN/claimed/s0",
                    "prism-RUN/claimed/s1",
                    "prism-RUN/todo/s0",
                    "prism-RUN/todo/s1",
                ],
                "verify": [
                    "prism-RUN/claimed/s0",
                    "prism-RUN/claimed/s1",
                    "prism-RUN/todo/s0",
                    "prism-RUN/todo/s1",
                ],
            },
            {
                "claim": [
                    "prism-RUN/claimed/s0",
                    "prism-RUN/claimed/s1",
                    "prism-RUN/todo/s0",
                    "prism-RUN/todo/s1",
                ]
            },
        ],
    ),
    "coord.lock": (
        {"lock_files": 2},
        [{"verify": ["prism-RUN/counter-0", "prism-RUN/counter-1"]}, {}],
    ),
    "coord.pingpong": (
        PAIRED,
        [
            {
                "pingpong": ["prism-RUN/pair0/ack", "prism-RUN/pair0/ready"],
                "verify": ["prism-RUN/pair0/ack"],
            },
            {
                "pingpong": ["prism-RUN/pair0/flag", "prism-RUN/pair0/data"],
                "verify": ["prism-RUN/pair0/data"],
            },
        ],
    ),
    "coord.replace": ({}, [{}, {"replace": ["prism-RUN/f0"]}]),
    "coord.visibility": (
        PAIRED,
        [{"verify": ["prism-RUN/pair0"]}, {"visibility": ["prism-RUN/pair0"]}],
    ),
    "swarm.board": (
        SAME_NODE,
        [
            {"verify": ["prism-RUN/boards/b0"]},
            {"visibility": ["prism-RUN/boards/b0"], "race": ["prism-RUN/boards/b0"]},
        ],
    ),
    "swarm.checkout": (
        {
            **SAME_NODE,
            "experiments_per_rank": 1,
            "num_files": 4,
            "total_bytes": "16KiB",
        },
        [
            {},
            {"read": ["prism-RUN/exp/r0-0/agents/l0", "prism-RUN/exp/r0-0/agents/l1"]},
        ],
    ),
    "swarm.publish": (
        {**SAME_NODE, "attempts": 1},
        [
            {
                "verify": [
                    "prism-RUN/attempts/p0/a0/MANIFEST",
                    "prism-RUN/attempts/p0/a0",
                ]
            },
            {
                "evaluate": [
                    "prism-RUN/attempts/p0/a0/MANIFEST",
                    "prism-RUN/attempts/p0/a0",
                ]
            },
        ],
    ),
    "swarm.sqlite": (
        {},
        [
            {"txn": ["prism-RUN/db/r00000.sqlite"]},
            {"txn": ["prism-RUN/db/r00001.sqlite"]},
        ],
    ),
    "swarm.state": (
        {**SAME_NODE, "keys": 2},
        [{"verify": ["prism-RUN/state/k00000", "prism-RUN/state/k00001"]}, {}],
    ),
}
"""For each of the twelve, params for two ranks and what each rank names, by
stage, as paths relative to the target with `RUN` for the run id."""

ST0 = ["prism-workflow/RUN/rank0/st0"]
ST1 = ["prism-workflow/RUN/rank1/st0"]
MODES = [
    pytest.param(
        "agent.session",
        {**SMALL_AGENT, "start_method": "git_worktree"},
        [
            {"startup": ["prism-agent/RUN/repo.git/objects"]},
            {"startup": ["prism-agent/RUN/repo.git/objects"]},
        ],
        id="agent.session-git_worktree",
    ),
    pytest.param(
        "coord.replace",
        {"unit": "tree"},
        [{}, {"replace": ["prism-RUN/t0.CURRENT", "prism-RUN/t0.v000000"]}],
        id="coord.replace-tree",
    ),
    pytest.param(
        "workflow.git_clone",
        {"mode": "status", "num_files": 4, "total_bytes": 4096, "events": 1},
        [{"status": ST0, "verify": ST0}, {"status": ST1, "verify": ST1}],
        id="workflow.git_clone-status",
    ),
]
"""The params under which a scenario names other paths than with `DECLARED`'s,
in the same form."""


class _SetupDone(Exception):
    """Ends a run once every rank's setup has named its read sets."""


@pytest.mark.parametrize(
    ("name", "params", "want"),
    [pytest.param(name, *DECLARED[name], id=name) for name in sorted(DECLARED)] + MODES,
)
def test_declared_stages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    params: dict[str, Any],
    want: list[dict[str, list[str]]],
) -> None:
    """Each rank names only a phase of the run or verify, the file a check judges
    first, and no stage it does not read."""
    cls = load_scenario(name)
    setup = cls.setup
    named: dict[int, dict[str, list[str]]] = {}
    stages: set[str] = set()

    def stop_after(scenario: Any, ctx: RunContext, model: Any) -> None:
        setup(scenario, ctx, model)
        stages.update(phase.name for phase in scenario.phases(model))
        named[ctx.rank.rank] = {
            stage: [
                os.path.relpath(p, ctx.target).replace(ctx.run_id, "RUN") for p in paths
            ]
            for stage, paths in ctx.read_sets.items()
        }
        raise _SetupDone

    monkeypatch.setattr(cls, "setup", stop_after)
    run_ranks(name, tmp_path, params, 2, monkeypatch)
    assert [named[0], named[1]] == want
    assert {s for sets in want for s in sets} <= stages | {"verify"}


def test_runner_ignores_read_sets() -> None:
    """Read sets steer the tools only, so a run is the same with or without them."""
    assert "read_set" not in Path(prism_bench.runner.__file__).read_text()


def test_no_place_keeps_a_glob_that_read_sets_replace() -> None:
    """A benchmark that names read sets has its stored faults placed by them, so a
    `PLACES` glob of its would never be read."""
    globbed = {
        name
        for name, place in fault_matrix.PLACES.items()
        if place.globs != fault_matrix.Place().globs
    }
    assert globbed == {"workflow.git_clone"}
    assert not globbed & DECLARED.keys()
