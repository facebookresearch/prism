# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The scenario registry. `REGISTRY` names each scenario's class as a `module:Class`
string, so nothing imports a scenario module until `load_scenario` asks for it."""

from __future__ import annotations

import functools
import importlib
from typing import TYPE_CHECKING, Any

from prism_bench.errors import ErrorKind, UsageError

if TYPE_CHECKING:
    from prism_bench.scenarios.base import Scenario

REGISTRY: dict[str, str] = {
    "agent.session": "prism_bench.scenarios.agent:AgentSession",
    "agent.tools": "prism_bench.scenarios.agent_tools:AgentToolsScenario",
    "checkpoint.dcp_load": "prism_bench.scenarios.checkpoint:DcpLoadScenario",
    "checkpoint.dcp_load_full": "prism_bench.scenarios.checkpoint:DcpLoadFullScenario",
    "checkpoint.dcp_save": "prism_bench.scenarios.checkpoint:DcpSaveScenario",
    "checkpoint.torch_load": "prism_bench.scenarios.checkpoint:TorchLoadScenario",
    "checkpoint.torch_save": "prism_bench.scenarios.checkpoint:TorchSaveScenario",
    "coord.append": "prism_bench.scenarios.coord:AppendScenario",
    "coord.claim": "prism_bench.scenarios.coord:ClaimScenario",
    "coord.lock": "prism_bench.scenarios.coord:LockScenario",
    "coord.pingpong": "prism_bench.scenarios.coord:PingPongScenario",
    "coord.replace": "prism_bench.scenarios.coord:ReplaceScenario",
    "coord.visibility": "prism_bench.scenarios.coord:VisibilityScenario",
    "data.read": "prism_bench.scenarios.data:DataRead",
    "data.write": "prism_bench.scenarios.data:DataWrite",
    "fio.job": "prism_bench.scenarios.fio:FioJob",
    "metadata.create": "prism_bench.scenarios.metadata:CreateScenario",
    "metadata.delete": "prism_bench.scenarios.metadata:DeleteScenario",
    "metadata.list": "prism_bench.scenarios.metadata:ListScenario",
    "metadata.mkdir": "prism_bench.scenarios.metadata:MkdirScenario",
    "metadata.mkdir_tree": "prism_bench.scenarios.metadata:MkdirTreeScenario",
    "metadata.rename": "prism_bench.scenarios.metadata:RenameScenario",
    "metadata.stat": "prism_bench.scenarios.metadata:StatScenario",
    "selftest.sleep": "prism_bench.scenarios.selftest:SleepScenario",
    "swarm.board": "prism_bench.scenarios.swarm_board:BoardScenario",
    "swarm.checkout": "prism_bench.scenarios.swarm_checkout:CheckoutScenario",
    "swarm.eventlog": "prism_bench.scenarios.swarm_eventlog:EventlogScenario",
    "swarm.publish": "prism_bench.scenarios.swarm_publish:PublishScenario",
    "swarm.sqlite": "prism_bench.scenarios.swarm_sqlite:SqliteScenario",
    "swarm.state": "prism_bench.scenarios.swarm_state:StateScenario",
    "workflow.conda": "prism_bench.scenarios.workflow:CondaScenario",
    "workflow.copy_tree": "prism_bench.scenarios.workflow:CopyTreeScenario",
    "workflow.git_clone": "prism_bench.scenarios.workflow:GitCloneScenario",
    "workflow.python_import": "prism_bench.scenarios.workflow:PythonImportScenario",
    "workflow.tar": "prism_bench.scenarios.workflow:TarScenario",
    "workflow.untar": "prism_bench.scenarios.workflow:UntarScenario",
}


@functools.cache
def load_scenario(name: str) -> type[Scenario[Any]]:
    """Import and return the class registered as `name`, once per process.

    Raises `UsageError` with kind `unknown_scenario` (exit 2), listing the known
    names, when `name` is not in `REGISTRY`.
    """
    if name not in REGISTRY:
        known = ", ".join(sorted(REGISTRY))
        raise UsageError(
            ErrorKind.UNKNOWN_SCENARIO, f"unknown scenario {name!r}, known: {known}"
        )
    module, _, attr = REGISTRY[name].partition(":")
    cls: type[Scenario[Any]] = getattr(importlib.import_module(module), attr)
    assert cls.name == name, f"{REGISTRY[name]} is named {cls.name!r}, not {name!r}"
    return cls
