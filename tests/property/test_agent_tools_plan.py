# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The plan of `agent.tools` over as many draws as the active hypothesis profile
makes: a shorter run's turns over the 13-file test tree `small@1` are the first
turns of a longer one, and the normalized output of a search or find does not
depend on the order in which the filesystem lists entries."""

import functools
import random

import pytest
from hypothesis import given
from hypothesis import strategies as st
from support.profiles import small_tree_doc

from prism_bench.scenarios import reposhape
from prism_bench.scenarios.agent_tools import AgentToolsParams, CommandTable, normalize
from prism_bench.scenarios.reposhape import RepoShape, TreeProfile, repo_shape


@functools.cache
def shape() -> RepoShape:
    """The text tree of `small@1`, which holds a target for every tool class; a
    shipped profile's takes most of a second to write."""
    profile = TreeProfile.model_validate(small_tree_doc())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reposhape, "tree_profiles", lambda: {"small@1": profile})
        return repo_shape("small@1", 0, "text")


@given(
    st.integers(0, 120),
    st.integers(0, 120),
    st.integers(-5, 5),
    st.integers(0, 64),
)
def test_turns_prefix_stable(a: int, b: int, seed: int, agent: int) -> None:
    short, long = sorted((a, b))
    plans = []
    for iterations in (short, long):
        params = AgentToolsParams(
            tree_profile="repo-small@1",
            iterations=iterations,
            seed=seed,
        )
        table = CommandTable(params, shape())
        plan = table.turns(agent)
        plans.append(([table.calls[i] for i in plan.cmd], list(plan.think)))
    (short_calls, short_think), (long_calls, long_think) = plans
    assert short_calls == long_calls[:short]
    assert short_think == long_think[:short]


LINES = st.lists(st.binary(min_size=1).filter(lambda b: not {10, 13} & set(b)))
"""Lines of output, none holding a line break."""


@given(LINES, st.randoms())
def test_search_and_find_ignore_order(lines: list[bytes], rng: random.Random) -> None:
    shuffled = lines.copy()
    rng.shuffle(shuffled)
    for cls in ("search", "find"):
        normal = normalize(cls, b"\n".join(lines), b"", "/ws")
        assert normalize(cls, b"\n".join(shuffled), b"", "/ws") == normal
