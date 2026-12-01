# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The shards of CI's pytest runs. `PRISM_TEST_SHARD=k/n` keeps shard k of n of the
collected tests, and `tests/conftest.py` deselects the rest. The tests of `SLOW` go to
the shards first, one to each, and then the other tests, sorted by node id, go to the
shards in turn, so the tests of one file, and the slow ones among them, spread over
every shard, the split depends only on the collection, and every worker of every shard
computes the same one."""

from collections.abc import Sequence

import pytest

EVERY = pytest.StashKey[list[pytest.Item]]()
"""Every test the session collected, also those that `-m` and `-k` deselect."""
COLLECTED = pytest.StashKey[list[pytest.Item]]()
"""Every test that the `-m` and `-k` options keep, before the shard deselects any."""
SHARD = pytest.StashKey[str | None]()
"""This session's `PRISM_TEST_SHARD`, or None. `tests/conftest.py` takes it out of the
environment, so a pytest that a test starts runs all of its own tests."""
SLOW = (
    "tests/unit/test_contributor_trial.py::test_scaffold_of_a_new_family_passes_every_gate",
    "tests/integration/test_local_sched.py::test_local_time_limit",
    "tests/integration/test_recipe_beds.py::test_research_loop_on_ext4",
    "tests/agent_evals/test_score.py::test_author_references[grep-scan]",
    "tests/agent_evals/test_score.py::test_author_references[append-log]",
    "tests/agent_evals/test_score.py::test_author_score_is_deterministic",
)
"""The six integration tests that took over 60 s in one of four CI integration runs on
2026-11-18, which `split` deals first, one to each shard. The `--durations=10` lists of
those runs show 83 s to 133 s for test_scaffold_of_a_new_family_passes_every_gate, 95 s
for test_local_time_limit, 52 s to 80 s for test_research_loop_on_ext4, 59 s to 68 s for
test_author_references[grep-scan], 32 s to 72 s for test_author_references[append-log],
and 26 s to 62 s for test_author_score_is_deterministic."""


def parse(value: str) -> tuple[int, int]:
    """Return `(k, n)` of `k/n`, for 1 <= k <= n, or raise ValueError."""
    k, _, n = value.partition("/")
    shard, count = int(k), int(n)
    if not 1 <= shard <= count:
        raise ValueError(f"{value!r} is not k/n with 1 <= k <= n")
    return shard, count


def split(
    items: Sequence[pytest.Item], value: str
) -> tuple[list[pytest.Item], list[pytest.Item]]:
    """Return the tests of shard `value`, `k/n`, and the others, each in order."""
    shard, count = parse(value)
    order = sorted(
        range(len(items)), key=lambda i: (items[i].nodeid not in SLOW, items[i].nodeid)
    )
    mine = set(order[shard - 1 :: count])
    keep = [item for i, item in enumerate(items) if i in mine]
    drop = [item for i, item in enumerate(items) if i not in mine]
    return keep, drop
