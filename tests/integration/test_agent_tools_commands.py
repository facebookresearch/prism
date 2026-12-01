# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The planned calls of `agent.tools`, under each edit mode, run as shell commands
in a clone of the test tree `small@1`, and each gives the exit code its plan names
and the output its replay gives."""

import json
import os
from pathlib import Path

import pytest
from support.profiles import small_tree_doc

from prism_bench.scenarios.agent_profiles import MIX_CLASSES
from prism_bench.scenarios.agent_tools import (
    AgentToolsParams,
    CommandTable,
    Replay,
    normalize,
)
from prism_bench.scenarios.child import run_child
from prism_bench.scenarios.reposhape import build_repo, repo_shape
from prism_bench.scenarios.workflow import commit_tree, run_git
from prism_bench.toolchain import child_env

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("edit_mode", ["inplace", "sed"])
def test_planned_calls_give_planned_exits(
    edit_mode: str, tree_dir: Path, tmp_path: Path
) -> None:
    """The first 64 turns of agent 0 at seed 0 draw every class."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    shape = repo_shape("small@1", 0, "text")
    build_repo(str(tmp_path / "src"), shape)
    commit_tree(str(tmp_path / "src"), str(tmp_path / "hub.git"))
    ws = str(tmp_path / "ws")
    run_git("clone", "--quiet", str(tmp_path / "hub.git"), ws)
    (tmp_path / "home").mkdir()
    env = child_env(path=os.environ["PATH"], home=str(tmp_path / "home"), seed=0)
    params = AgentToolsParams.model_validate(
        {
            "tree_profile": "small",
            "iterations": 64,
            "edit_mode": edit_mode,
        }
    )
    table = CommandTable(params, shape)
    replay = Replay(shape)
    for i in table.turns(0).cmd:
        call = table.calls[i]
        run = run_child(
            ["/bin/sh", "-c", call.command], env, cwd=ws, expect={call.code}
        )
        got = normalize(call.cls, run.stdout, run.stderr, os.path.realpath(ws))
        assert got == replay.output(call), call.command
    assert {call.cls for call in table.calls} == set(MIX_CLASSES)
