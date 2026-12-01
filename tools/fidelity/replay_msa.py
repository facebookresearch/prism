# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Replay one agent's planned turns through the open agent harness mini-swe-agent:
its DefaultAgent loop, its DeterministicModel returning scripted outputs, with each
think time as a /sleep action, and its LocalEnvironment running each command with
/bin/sh in the agent's workspace, timing each command with this process's own clock.
Imports mini-swe-agent and the standard library only.

Usage: `PY -I tools/fidelity/replay_msa.py PLAN`, where PY is the python of the venv
that tools/fidelity/setup_harness.sh makes. PLAN is a JSON file with the agent's
number, its `workspace`, `duration_s`, `timeout_s` of each command, the paths of its
`ready` file, the `release` FIFO and its `results` file, and its `turns`, each with
`turn`, `think_ns` and `calls`, each call with `cls` and `command`. The replay opens
the FIFO for reading, creates the ready file, waits for the FIFO's end of file, runs
the turns, and writes one JSON line per command it ran and a last line with how the
harness ended. So the driver opens the FIFO with O_RDWR, which waits for no reader,
before it starts any replay, and closes it once every ready file exists. That releases
every replay at once, and none misses the end of file, since each held the FIFO before
its ready file existed. A turn whose first command would start at or after
`duration_s` after the release does not run and ends the harness with `TimeExceeded`,
while a turn that started before it runs to its end, and the end of the plan ends the
harness with `Submitted`. It exits 3 when the harness is not mini-swe-agent 2.4.6, and
0 when the harness ends. It ignores the caller's `MSWEA_` variables, loads no harness
config from HOME, and writes no trajectory file.
"""

import json
import os
import resource
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

HARNESS_VERSION = "2.4.6"
SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def _output(commands: list[str]) -> dict[str, Any]:
    actions = [{"command": c} for c in commands]
    return {
        "role": "assistant",
        "content": "",
        "extra": {"actions": actions, "cost": 0.0},
    }


def outputs_for(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The DeterministicModel outputs of a plan: for each turn, a `/sleep` output
    of its think time in seconds to 6 decimals when `think_ns` is above 0, then one
    output whose actions are the turn's commands in order, and last one output whose
    action is the harness's submit command."""
    outputs = []
    for turn in plan["turns"]:
        if turn["think_ns"] > 0:
            outputs.append(_output([f"/sleep {turn['think_ns'] / 1e9:.6f}"]))
        outputs.append(_output([call["command"] for call in turn["calls"]]))
    outputs.append(_output([SUBMIT]))
    return outputs


def _cpu_s(usage: Any) -> float:
    return float(usage.ru_utime + usage.ru_stime)


class TimedEnv:
    """A mini-swe-agent environment that runs each command through `inner`. For each
    command `records` holds its `(turn, call, cls)` from `positions`, its start in ns
    after the release, its wall ns, return code, child CPU in µs and output. A command
    whose `inner` raises, as the submit command does, is still recorded, with `rc` and
    `out` None. The first command of a turn, or the submit command, whose start is
    `deadline_ns` or more after the release raises `stop()` unrun and unrecorded, so
    a turn whose think ends at or after the deadline does not start, while a started
    turn runs all its commands, as an agent.session agent starts no step at or after
    its stonewall and ends a started one."""

    def __init__(
        self,
        inner: Any,
        positions: Sequence[tuple[int, int, str]],
        release_ns: int,
        deadline_ns: int,
        stop: Callable[[], BaseException],
        clock: Callable[[], int] = time.perf_counter_ns,
        rusage: Callable[[int], Any] = resource.getrusage,
    ) -> None:
        self.inner = inner
        self.positions = positions
        self.release_ns = release_ns
        self.deadline_ns = deadline_ns
        self.stop = stop
        self.clock = clock
        self.rusage = rusage
        self.records: list[dict[str, Any]] = []

    def execute(self, action: dict[str, Any], cwd: str = "") -> dict[str, Any]:
        turn, call, cls = self.positions[len(self.records)]
        if call == 0 and self.clock() - self.release_ns >= self.deadline_ns:
            raise self.stop()
        output: dict[str, Any] = {}
        # Each child runs alone and is reaped before inner.execute returns, so the
        # rise of RUSAGE_CHILDREN is that child's CPU (getrusage(2)).
        before = self.rusage(resource.RUSAGE_CHILDREN)
        t0 = self.clock()
        try:
            output = self.inner.execute(action, cwd)
        finally:
            t1 = self.clock()
            cpu = _cpu_s(self.rusage(resource.RUSAGE_CHILDREN)) - _cpu_s(before)
            self.records.append(
                {
                    "turn": turn,
                    "call": call,
                    "cls": cls,
                    "start_ns": t0 - self.release_ns,
                    "wall_ns": t1 - t0,
                    "rc": output.get("returncode"),
                    "cpu_us": round(cpu * 1e6),
                    "out": output.get("output"),
                }
            )
        return output

    def get_template_vars(self, **kwargs: Any) -> Any:
        return self.inner.get_template_vars(**kwargs)

    def serialize(self) -> Any:
        return self.inner.serialize()


def main(argv: Sequence[str]) -> int:
    with open(argv[1]) as f:
        plan = json.load(f)
    # The caller's MSWEA_ variables would change the harness, such as a global call
    # limit. At import the harness creates its config dir, under HOME by default, and
    # loads the .env there into os.environ, so it gets an empty dir that is removed
    # after.
    for key in [k for k in os.environ if k.startswith("MSWEA_")]:
        del os.environ[key]
    with tempfile.TemporaryDirectory() as config:
        os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = config
        os.environ["MSWEA_SILENT_STARTUP"] = "1"
        import minisweagent

        if minisweagent.__version__ != HARNESS_VERSION:
            print(
                f"replay_msa: mini-swe-agent {minisweagent.__version__} is not the "
                f"pinned {HARNESS_VERSION}",
                file=sys.stderr,
            )
            return 3
        from minisweagent.agents.default import DefaultAgent
        from minisweagent.environments.local import LocalEnvironment
        from minisweagent.exceptions import TimeExceeded
        from minisweagent.models.test_models import DeterministicModel
    # LocalEnvironment gives each child os.environ, so after this the children get
    # exactly the environment this process was started with, less its MSWEA_ keys.
    del os.environ["MSWEA_GLOBAL_CONFIG_DIR"], os.environ["MSWEA_SILENT_STARTUP"]

    def stop() -> Any:
        extra = {"exit_status": "TimeExceeded", "submission": ""}
        return TimeExceeded({"role": "exit", "content": "TimeExceeded", "extra": extra})

    positions = [
        (turn["turn"], c, call["cls"])
        for turn in plan["turns"]
        for c, call in enumerate(turn["calls"])
    ]
    positions.append((-1, 0, "submit"))
    model = DeterministicModel(outputs=outputs_for(plan), cost_per_call=0.0)
    inner = LocalEnvironment(cwd=plan["workspace"], timeout=plan["timeout_s"])
    with open(plan["release"]) as fifo:
        open(plan["ready"], "x").close()
        fifo.read()
    release_ns = time.perf_counter_ns()
    deadline_ns = plan["duration_s"] * 10**9
    env = TimedEnv(inner, positions, release_ns, deadline_ns, stop)
    agent = DefaultAgent(
        model, env, system_template="replay", instance_template="replay"
    )
    end = agent.run()["exit_status"]
    harness_cpu_us = round(_cpu_s(resource.getrusage(resource.RUSAGE_SELF)) * 1e6)
    summary = {
        "agent": plan["agent"],
        "end": end,
        "commands": len(env.records),
        "harness_cpu_us": harness_cpu_us,
        "release_ns": release_ns,
    }
    with open(plan["results"], "w") as f:
        f.writelines(json.dumps(line) + "\n" for line in [*env.records, summary])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
