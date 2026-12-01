# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`tools/fidelity/replay_msa.py` turns a plan into the scripted outputs of the open
harness's model, times each command it runs, stops at the deadline, refuses another
version of the harness, and imports only the standard library and the harness."""

import ast
import json
import resource
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fidelity import replay_msa
from fidelity.replay_msa import TimedEnv, main, outputs_for


def output(*commands: str) -> dict[str, Any]:
    actions = [{"command": c} for c in commands]
    return {
        "role": "assistant",
        "content": "",
        "extra": {"actions": actions, "cost": 0.0},
    }


def test_outputs_for_literal() -> None:
    plan = {
        "turns": [
            {
                "turn": 0,
                "think_ns": 543_200_000,
                "calls": [{"cls": "view", "command": "sed -n '1,40p' pkg/m017.py"}],
            },
            {"turn": 1, "think_ns": 0, "calls": [{"cls": "other", "command": "ls"}]},
        ]
    }
    assert outputs_for(plan) == [
        output("/sleep 0.543200"),
        output("sed -n '1,40p' pkg/m017.py"),
        output("ls"),
        output("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"),
    ]


def test_outputs_for_multi_call_turn() -> None:
    calls = [{"cls": "view", "command": "a"}, {"cls": "search", "command": "b"}]
    plan = {"turns": [{"turn": 0, "think_ns": 0, "calls": calls}]}
    assert outputs_for(plan)[0] == output("a", "b")


class FakeEnv:
    """An inner environment that returns `result` or raises it, counting calls."""

    def __init__(self, result: dict[str, Any] | Exception) -> None:
        self.result = result
        self.calls = 0

    def execute(self, action: dict[str, Any], cwd: str = "") -> dict[str, Any]:
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class StopFake(Exception):
    pass


def children_usage(*cpu_s: tuple[float, float]) -> Callable[[int], Any]:
    """A getrusage that serves only RUSAGE_CHILDREN, with these user and system
    times in seconds in turn."""
    usages: Iterator[tuple[float, float]] = iter(cpu_s)

    def rusage(who: int) -> Any:
        assert who == resource.RUSAGE_CHILDREN
        utime, stime = next(usages)
        return types.SimpleNamespace(ru_utime=utime, ru_stime=stime)

    return rusage


RELEASE_NS = 500


def timed(
    inner: FakeEnv,
    positions: list[tuple[int, int, str]],
    deadline_ns: int,
    clock: list[int],
    rusage: Callable[[int], Any],
) -> TimedEnv:
    """A TimedEnv released at clock reading `RELEASE_NS`, whose clock reads each of
    `clock` in turn as ns after the release."""
    return TimedEnv(
        inner,
        positions,
        RELEASE_NS,
        deadline_ns,
        StopFake,
        iter(RELEASE_NS + t for t in clock).__next__,
        rusage,
    )


def test_timed_env_records() -> None:
    events: list[str] = []
    reads = iter([1000, 1000, 3500])
    usage = children_usage((0.010, 0.005), (0.0115, 0.00575))

    def clock() -> int:
        events.append("clock")
        return RELEASE_NS + next(reads)

    def rusage(who: int) -> Any:
        events.append("rusage")
        return usage(who)

    class LoggedEnv(FakeEnv):
        def execute(self, action: dict[str, Any], cwd: str = "") -> dict[str, Any]:
            events.append("inner")
            return super().execute(action, cwd)

    inner = LoggedEnv({"output": "x\n", "returncode": 0})
    env = TimedEnv(inner, [(0, 0, "view")], RELEASE_NS, 10_000, StopFake, clock, rusage)
    assert env.execute({"command": "cat f"}) == {"output": "x\n", "returncode": 0}
    # Both usage reads stay outside the timed span.
    assert events == ["clock", "rusage", "clock", "inner", "clock", "rusage"]
    assert env.records == [
        {
            "turn": 0,
            "call": 0,
            "cls": "view",
            "start_ns": 1000,
            "wall_ns": 2500,
            "rc": 0,
            "cpu_us": 2250,
            "out": "x\n",
        }
    ]


def test_timed_env_records_on_submit() -> None:
    inner = FakeEnv(StopFake("submitted"))
    env = timed(
        inner,
        [(-1, 0, "submit")],
        10_000,
        [10, 10, 40],
        children_usage((0.5, 0.1), (0.5, 0.1)),
    )
    with pytest.raises(StopFake, match="submitted"):
        env.execute({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})
    assert env.records == [
        {
            "turn": -1,
            "call": 0,
            "cls": "submit",
            "start_ns": 10,
            "wall_ns": 30,
            "rc": None,
            "cpu_us": 0,
            "out": None,
        }
    ]


def test_timed_env_stops_at_deadline() -> None:
    inner = FakeEnv({"output": "", "returncode": 0})
    clock = [29_999_999_999, 29_999_999_999, 30_000_000_100, 30_000_000_000]
    positions = [(0, 0, "view"), (1, 0, "view")]
    env = timed(
        inner, positions, 30 * 10**9, clock, children_usage((0.0, 0.0), (0.0, 0.0))
    )
    env.execute({"command": "true"})
    with pytest.raises(StopFake):
        env.execute({"command": "true"})
    assert inner.calls == 1
    assert [r["start_ns"] for r in env.records] == [29_999_999_999]


def test_timed_env_ends_a_started_turn_past_the_deadline() -> None:
    inner = FakeEnv({"output": "", "returncode": 0})
    clock = [900, 900, 950, 1100, 1150, 1200]
    positions = [(0, 0, "view"), (0, 1, "search"), (1, 0, "view")]
    env = timed(inner, positions, 1000, clock, children_usage(*[(0.0, 0.0)] * 4))
    env.execute({"command": "true"})
    env.execute({"command": "true"})
    with pytest.raises(StopFake):
        env.execute({"command": "true"})
    assert inner.calls == 2
    assert [(r["call"], r["start_ns"]) for r in env.records] == [(0, 900), (1, 1100)]


def test_replay_imports_only_stdlib_and_the_harness() -> None:
    tree = ast.parse(Path(replay_msa.__file__).read_text())
    names = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    names |= {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert names - sys.stdlib_module_names == {"minisweagent"}


def test_replay_refuses_another_harness_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness = types.ModuleType("minisweagent")
    harness.__dict__["__version__"] = "2.4.5"
    monkeypatch.setitem(sys.modules, "minisweagent", harness)
    # main sets these two before the import, and monkeypatch removes them after.
    monkeypatch.setenv("MSWEA_GLOBAL_CONFIG_DIR", "")
    monkeypatch.setenv("MSWEA_SILENT_STARTUP", "")
    plan = tmp_path / "a0.json"
    plan.write_text(json.dumps({"turns": []}))
    assert main(["replay_msa.py", str(plan)]) == 3
    assert capsys.readouterr().err == (
        "replay_msa: mini-swe-agent 2.4.5 is not the pinned 2.4.6\n"
    )
