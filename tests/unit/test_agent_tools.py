# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`agent.tools`: its params and their rule, the tool calls and think gaps of a
test tree against known answers, the calls a tree cannot serve, the normalized
output of each class and its replay, and runs of the scenario, their records,
verify, stonewall, and timing windows."""

import errno
import functools
import json
import os
import re
import resource
import select
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, closing, contextmanager, suppress
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from check_scenario import run_case
from pydantic import ValidationError
from support.fakes import TickingClock, unqueued_clock
from support.planted import run_ranks, sqlite_dotfile_vfs, sqlite_no_journal_mode
from support.profiles import SOURCE, small_tree_doc, think_doc
from support.raises import (
    AFTER_PHASE,
    EMFILE_WORDS,
    LATER,
    fail_after_phase,
    fail_on_call,
    later_words,
)
from support.ranks import HANG_S, drop_rank, run_thread_ranks
from support.records import utc_time
from support.verdicts import judge_attempts
from test_workers import plant_end
from test_workflow import fail_reads_of

from prism_bench import runner
from prism_bench.cli import main
from prism_bench.clock import Clock, FakeClock, MonotonicClock
from prism_bench.dist.comm import LocalComm, RankLost
from prism_bench.dist.context import RankContext
from prism_bench.errors import ErrorKind, ScenarioError, UsageError
from prism_bench.measure import Recorder, SpanKind
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import CacheInfo, RunRecord
from prism_bench.runner import expand_target, precise_sleep, run_job
from prism_bench.scenarios import agent_tools, child, cpu, home, workers, workflow
from prism_bench.scenarios.agent_profiles import MIX_CLASSES, mix_profiles, mix_sequence
from prism_bench.scenarios.agent_tools import (
    EDIT_HELPER,
    AgentToolsParams,
    AgentToolsScenario,
    CommandTable,
    Replay,
    ToolCall,
    _Agent,
    _rewrite_line,
    _shown,
    normalize,
)
from prism_bench.scenarios.base import Check, PhaseSpec, RunContext
from prism_bench.scenarios.child import ChildTally
from prism_bench.scenarios.reposhape import (
    Module,
    RepoShape,
    RepoText,
    Token,
    build_repo,
    repo_shape,
)
from prism_bench.stops import held_stops as hold
from prism_bench.storage.cache import CachePolicy
from prism_bench.storage.faults import (
    CutRead,
    Fault,
    read_digest_and_close,
    read_whole_and_close,
    stat_size,
)
from prism_bench.storage.posix import IoError
from prism_bench.summary import build_summary, rate_label
from prism_bench.toolchain import NodeTools, child_env, node_tools

CLOCK = MonotonicClock()


def small_params(**extra: Any) -> AgentToolsParams:
    """Return the params of a plan of the test tree `small@1` with `extra`."""
    return AgentToolsParams.model_validate({"tree_profile": "small", **extra})


@functools.cache
def _identified(tools: tuple[tuple[str, str], ...], path: str) -> NodeTools:
    return node_tools(dict(tools))


@pytest.fixture(autouse=True)
def _identify_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Identify each set of tools once per `PATH`: hashing git and python and running
    their version flags costs a tenth of a second per run."""
    monkeypatch.setattr(
        runner,
        "node_tools",
        lambda tools: _identified(tuple(sorted(tools.items())), os.environ["PATH"]),
    )


@pytest.fixture
def small(tree_dir: Path) -> RepoShape:
    """Install the test tree profile `small@1` and return its text tree at seed 0."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    return repo_shape("small@1", 0, "text")


@pytest.fixture
def mix_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Yield an empty directory that `mix_profiles` reads in place of the packaged
    one, and clear its cache before and after the test."""
    directory = tmp_path / "mix"
    directory.mkdir()
    monkeypatch.setattr(
        "prism_bench.scenarios.agent_profiles.MIX_PROFILE_DIR", directory
    )
    mix_profiles.cache_clear()
    yield directory
    mix_profiles.cache_clear()


def install_mix(directory: Path, name: str, calls: dict[str, dict[str, int]]) -> None:
    doc = {
        "schema": "prism.mix_profile/v1",
        "name": name,
        "version": 1,
        "sources": [SOURCE],
        "calls": calls,
    }
    (directory / f"{name}@1.json").write_text(json.dumps(doc))


def one_module(slot: str, value: str = "VALUE_0 = 1\n") -> RepoShape:
    """Return a tree of one module, `m0000.py`, whose `EDIT_SLOT` holds `slot`,
    followed by `value`."""
    data = f'"""M."""\nEDIT_SLOT = "{slot}"\n{value}'.encode()
    text = RepoText((data,), (Module("m0000", "m0000.py", 2),), (), ())
    return RepoShape("small@1", 0, ("",), (("m0000.py", len(data)),), text, None)


EMPTY = RepoShape("empty@1", 0, ("",), (), RepoText((), (), (), ()), None)
"""A tree of no files, named `empty@1`."""


def test_turns_known_answer(small: RepoShape, think_dir: Path) -> None:
    """Agent 0's first turns at seed 0: the classes of `bash-only@1`, the arguments
    of the test tree, and gaps of a profile whose pause at p is 100**p s, at a
    tenth of their time."""
    (think_dir / "gaps@1.json").write_text(
        json.dumps(think_doc("gaps", 1, [(0.0, 1.0), (1.0, 100.0)]))
    )
    params = small_params(think_profile="gaps", iterations=8)
    table = CommandTable(params, small)
    plan = table.turns(0)
    edit = "python3 -I -c '" + EDIT_HELPER + "' p002/p000/m0000.py 2 'EDIT_SLOT = "
    assert [table.calls[i].command for i in plan.cmd] == [
        "python3 -m unittest -q p001.p000.test_m0000",
        "cat p000/test_m0000.py",
        "cat p000/test_m0000.py",
        "cat p002/p000/m0000.py",
        "sed -n 1,40p p001/t0000.txt",
        "sed -n 1,40p p001/p000/test_m0000.py",
        "python3 -c 'import p002.p000.m0000 as m; print(m.VALUE_0)'",
        edit + '"00000009"\'',
    ]
    assert list(plan.think) == [
        7573302418,
        770165671,
        3240237280,
        4818460449,
        175070998,
        123200794,
        580842951,
        126292718,
    ]
    assert len(table.calls) == 7
    assert (plan.cmd.itemsize, plan.think.itemsize) == (4, 8)


def test_turns_follow_mix_sequence(small: RepoShape) -> None:
    """Agent 1's calls take `mix_sequence`'s classes for key `0:1`, one per turn,
    and one gap per turn."""
    table = CommandTable(small_params(iterations=60), small)
    plan = table.turns(1)
    want = mix_sequence(mix_profiles()["bash-only@1"], "0:1", 60)
    assert [table.calls[i].cls for i in plan.cmd] == [cls for cls, _ in want]
    assert len(plan.think) == 60


def test_think_scale_zero_draws_nothing(
    small: RepoShape, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_draw(*args: object) -> list[float]:
        raise AssertionError("drew think gaps")

    monkeypatch.setattr(agent_tools, "stratified_uniforms", no_draw)
    table = CommandTable(small_params(think_scale=0, iterations=5), small)
    assert list(table.turns(0).think) == [0] * 5


@pytest.mark.parametrize(
    ("cls", "calls"),
    [
        (
            "view",
            [
                ("cat p002/p000/__init__.py", 0),
                ("cat p002/p000/__init__.py", 0),
                ("sed -n 1,40p p002/p002/__init__.py", 0),
                ("sed -n 1,40p p002/p000/__init__.py", 0),
                ("sed -n 1,40p p001/p000/test_m0000.py", 0),
                ("sed -n 1,40p p000/test_m0000.py", 0),
                ("sed -n 1,40p p001/t0001.txt", 0),
                ("head -n 40 p001/t0001.txt", 0),
            ],
        ),
        (
            "search",
            [
                ("grep -rn '--include=*.py' zqa1a7bc86 .", 0),
                ("grep -rn '--include=*.py' zq84aaed2d .", 1),
                ("grep -rn '--include=*.py' zq2fe9fd3c .", 0),
                ("grep -rn '--include=*.py' zq086c075c .", 0),
                ("grep -rn '--include=*.py' zq5e02ea85 .", 0),
                ("grep -rn '--include=*.py' zq84aaed2d .", 1),
                ("grep -rn '--include=*.py' zq3941612b .", 1),
                ("grep -rn '--include=*.py' zq3941612b .", 1),
            ],
        ),
        (
            "find",
            [("find . -name test_m0000.py", 0)] * 7 + [("find . -name m0000.py", 0)],
        ),
        (
            "list",
            [
                ("ls -la p002", 0),
                ("ls -la p002", 0),
                ("ls -la p002", 0),
                ("ls -la p002/p001", 0),
                ("ls -la p002", 0),
                ("ls -la p002", 0),
                ("ls -la p002", 0),
                ("ls -la p002", 0),
            ],
        ),
        (
            "run",
            [("python3 -c 'import p002.p000.m0000 as m; print(m.VALUE_0)'", 0)] * 8,
        ),
        (
            "test",
            [("python3 -m unittest -q p001.p000.test_m0000", 0)] * 7
            + [("python3 -m unittest -q p000.test_m0000", 0)],
        ),
        ("git", [("git diff --numstat", 0)] * 7 + [("git status --porcelain", 0)]),
        (
            "edit",
            [
                ("sed -i '2s/.*/EDIT_SLOT = \"0000000f\"/' p002/p000/m0000.py", 0),
                ("sed -i '2s/.*/EDIT_SLOT = \"0000000f\"/' p002/p000/m0000.py", 0),
                ("sed -i '2s/.*/EDIT_SLOT = \"00000008\"/' p002/p000/m0000.py", 0),
                ("sed -i '2s/.*/EDIT_SLOT = \"00000003\"/' p002/p000/m0000.py", 0),
                ("sed -i '2s/.*/EDIT_SLOT = \"0000000b\"/' p002/p000/m0000.py", 0),
                ("sed -i '2s/.*/EDIT_SLOT = \"00000003\"/' p002/p000/m0000.py", 0),
                ("sed -i '2s/.*/EDIT_SLOT = \"00000009\"/' p002/p000/m0000.py", 0),
                ("sed -i '2s/.*/EDIT_SLOT = \"0000000b\"/' p002/p000/m0000.py", 0),
            ],
        ),
    ],
)
def test_class_known_answer(
    cls: str, calls: list[tuple[str, int]], small: RepoShape, mix_dir: Path
) -> None:
    """At seed 55 the first 8 calls of a mix of one class, with the exit code each
    must give: 1 for a search for a token planted nowhere."""
    install_mix(mix_dir, cls, {cls: {"shell": 1}})
    params = small_params(mix=cls, seed=55, iterations=8, edit_mode="sed")
    table = CommandTable(params, small)
    planned = [table.calls[i] for i in table.turns(0).cmd]
    assert [(call.command, call.code) for call in planned] == calls


@pytest.mark.integration
def test_search_tokens_hit_python(mix_dir: Path) -> None:
    """A search that must exit 0 looks for a token that a Python file holds, never
    one that only text files hold, which `--include=*.py` cannot find. One search
    in five looks for a token planted nowhere. Building the repo-small text tree and
    planning 400 calls on it takes over 2 s on CI, so it runs with the integration
    tests."""
    install_mix(mix_dir, "searches", {"search": {"shell": 1}})
    params = AgentToolsParams(mix="searches", tree_profile="repo-small", iterations=400)
    table = CommandTable(params, repo_shape("repo-small@1", 0, "text"))
    planned = [table.calls[i] for i in table.turns(0).cmd]
    assert Counter(call.code for call in planned) == {0: 319, 1: 81}
    found = {(call.command.split()[3], call.code) for call in planned}
    assert sorted(found) == [
        ("zq14b0d5c0", 0),
        ("zq1d9c055b", 0),
        ("zq4c7cbfd5", 1),
        ("zq56830162", 0),
        ("zq87393fef", 0),
        ("zq8f23962d", 0),
        ("zq9fb129b2", 0),
        ("zqae8cf07a", 1),
        ("zqc52df9f0", 0),
    ]


def test_other_and_list_targets(small: RepoShape) -> None:
    """Other changes to any directory, the root as `.`; a list lists one holding
    no Python file."""
    table = CommandTable(small_params(iterations=30), small)
    commands = [table.calls[i].command for i in table.turns(0).cmd]
    assert [c for c in commands if c.startswith(("cd", "ls"))] == [
        "ls -la p001",
        "cd . && pwd",
    ]


@pytest.mark.integration
def test_view_windows() -> None:
    """A `sed -n` view prints 40 lines that start at most 39 lines before the
    file's last line. Building the repo-small text tree and planning 300 calls on it
    takes over 2 s on CI, so it runs with the integration tests."""
    params = AgentToolsParams(tree_profile="repo-small", iterations=300)
    shape = repo_shape("repo-small@1", 0, "text")
    assert shape.text is not None
    lines = {p: d.count(b"\n") for (p, _), d in zip(shape.files, shape.text.files)}
    table = CommandTable(params, shape)
    windows = [
        re.fullmatch(r"sed -n (\d+),(\d+)p (\S+)", table.calls[i].command)
        for i in table.turns(0).cmd
    ]
    found = [(int(m[1]), int(m[2]), lines[m[3]]) for m in windows if m]
    assert all(last == first + 39 for first, last, _ in found)
    assert all(last <= max(count, 40) for _, last, count in found)
    assert any(first > 1 for first, _, _ in found)


def test_edit_never_restores_the_module(small: RepoShape, mix_dir: Path) -> None:
    """An edit value equal to the module's own moves up by 16."""
    install_mix(mix_dir, "edits", {"edit": {"shell": 1}})
    params = small_params(mix="edits", edit_mode="sed", iterations=200)
    table = CommandTable(params, one_module("00000002"))
    commands = [table.calls[i].command for i in table.turns(0).cmd]
    values = {re.findall(r'"(\w+)"', c)[0] for c in commands}
    assert values == {f"{v:08x}" for v in (*range(16), 18)} - {"00000002"}


@pytest.mark.parametrize(
    ("calls", "value", "message"),
    [
        (
            {c: {"shell": 1} for c in MIX_CLASSES},
            "VALUE_0 = 1\n",
            "tree_profile small@1 has no token in a Python file for the search class",
        ),
        (
            {"edit": {"shell": 1}, "list": {"shell": 1}},
            "VALUE_0 = 1\n",
            "tree_profile small@1 has no directory without Python files for the list class",
        ),
        (
            {"edit": {"shell": 1}, "run": {"shell": 1}},
            "def f_0(x):\n",
            "tree_profile small@1 has no module with a VALUE_0 for the run class",
        ),
    ],
)
def test_tree_lacks_targets(
    calls: dict[str, dict[str, int]],
    value: str,
    message: str,
    small: RepoShape,
    mix_dir: Path,
) -> None:
    """A class of the mix that the tree cannot serve exits 2 in setup, naming the
    first such class. A run needs a module that defines `VALUE_0` on the line after
    `EDIT_SLOT`."""
    install_mix(mix_dir, "lacking", calls)
    params = small_params(mix="lacking")
    with pytest.raises(UsageError, match=f"^{re.escape(message)}$") as err:
        CommandTable(params, one_module("00000000", value))
    assert err.value.kind.value == "validation"


@pytest.mark.parametrize(
    ("cls", "shape", "what"),
    [
        ("view", EMPTY, "Python or text file"),
        ("find", EMPTY, "module"),
        ("edit", EMPTY, "module"),
        ("test", one_module("00000000"), "test module"),
    ],
)
def test_tree_lacks_targets_of_class(
    cls: str, shape: RepoShape, what: str, small: RepoShape, mix_dir: Path
) -> None:
    """A mix of one class exits 2 on a tree with nothing to call for it, naming the
    tree's profile: a tree of no files for view, find and edit, and one module
    without a test module for test."""
    install_mix(mix_dir, cls, {cls: {"shell": 1}})
    message = f"tree_profile {shape.profile} has no {what} for the {cls} class"
    with pytest.raises(UsageError, match=f"^{re.escape(message)}$") as err:
        CommandTable(small_params(mix=cls), shape)
    assert err.value.kind.value == "validation"


def test_tree_lacks_targets_of_undrawn_class(small: RepoShape, mix_dir: Path) -> None:
    """A class whose share rounds to no call of a block needs no target: here a
    search is 1 call in 1001, and the tree holds no token."""
    install_mix(mix_dir, "rare", {"search": {"shell": 1}, "edit": {"shell": 1000}})
    table = CommandTable(small_params(mix="rare", iterations=100), one_module("01"))
    assert {table.calls[i].cls for i in table.turns(0).cmd} == {"edit"}


def test_herd_calls_known_answer(small: RepoShape) -> None:
    """Each herd phase's calls come from the seed and the class alone, so every
    agent of every rank runs the same ones, and they index the shared table."""
    params = small_params(herd_classes=["view", "find"], herd_ops=3)
    table = CommandTable(params, small)
    assert [table.calls[i].command for i in table.herd("view")] == [
        "cat p000/t0001.txt",
        "cat p000/t0001.txt",
        "sed -n 1,40p p002/p002/__init__.py",
    ]
    assert [table.calls[i].command for i in table.herd("find")] == [
        "find . -name test_m0000.py",
        "find . -name m0000.py",
        "find . -name test_m0000.py",
    ]


def test_tree_lacks_targets_of_herd_class(small: RepoShape, mix_dir: Path) -> None:
    """A herd class that the tree cannot serve exits 2 even when the mix draws no
    call of it."""
    install_mix(mix_dir, "edits", {"edit": {"shell": 1}})
    params = small_params(mix="edits", herd_classes=["test"])
    message = "tree_profile small@1 has no test module for the test class"
    with pytest.raises(UsageError, match=f"^{re.escape(message)}$"):
        CommandTable(params, one_module("00000000"))


def test_profile_takes_newest_version(think_dir: Path) -> None:
    """A bare name takes the newest of two installed versions, and a versioned
    name keeps its own."""
    for version in (1, 2):
        doc = think_doc("gaps", version, [(0.0, 1.0), (1.0, 2.0)])
        (think_dir / f"gaps@{version}.json").write_text(json.dumps(doc))
    assert AgentToolsParams(think_profile="gaps").think_profile == "gaps@2"
    assert AgentToolsParams(think_profile="gaps@1").think_profile == "gaps@1"


def test_profile_names_versioned() -> None:
    """The dumped params hold the versioned name of each bare profile name."""
    params = AgentToolsParams(
        mix="bash-only", think_profile="public-openhands", tree_profile="repo-small"
    )
    dumped = params.model_dump(mode="json")
    assert (dumped["mix"], dumped["think_profile"], dumped["tree_profile"]) == (
        "bash-only@1",
        "public-openhands@1",
        "repo-small@1",
    )


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            {"mix": "nope"},
            "mix nope is not installed; installed: bash-only@1",
        ),
        (
            {"think_profile": "public-openhands@2"},
            "think_profile public-openhands@2 is not installed; installed: none",
        ),
        (
            {"tree_profile": "env-venv"},
            "tree_profile env-venv@1 is an env profile, not a repo profile",
        ),
    ],
)
def test_profile_not_installed(
    extra: dict[str, Any], message: str, think_dir: Path
) -> None:
    """A name with no installed profile fails, listing the installed ones; no think
    profile is installed here."""
    with pytest.raises(ValidationError) as err:
        AgentToolsParams.model_validate(extra)
    assert [e["msg"] for e in err.value.errors()] == [f"Value error, {message}"]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"think_scale": -0.1}, "Input should be greater than or equal to 0"),
        ({"iterations": -1}, "Input should be greater than or equal to 0"),
    ],
)
def test_param_bounds(extra: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError) as err:
        AgentToolsParams.model_validate(extra)
    assert [e["msg"] for e in err.value.errors()] == [message]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            {"herd_classes": ["other"]},
            (
                "Input should be 'view', 'search', 'find', 'list', 'run', 'test', "
                "'git' or 'edit'"
            ),
        ),
        ({"herd_classes": ["test", "view", "test"]}, "herd_classes lists test twice"),
        ({"herd_gap_ms": 5}, "herd_gap_ms needs herd_classes or spawn_control"),
        ({"herd_ops": 2}, "herd_ops needs herd_classes or spawn_control"),
        (
            {"spawn_control": True, "herd_warmup": 1},
            "herd_warmup needs herd_classes",
        ),
    ],
)
def test_herd_rules(extra: dict[str, Any], message: str) -> None:
    """A class that is no herd class or that is given twice fails, and so does a
    herd param that no herd or spawn phase would use."""
    with pytest.raises(ValidationError) as err:
        AgentToolsParams.model_validate(extra)
    [error] = err.value.errors()
    assert error["msg"].removeprefix("Value error, ") == message


def test_herd_params_keep_one_order() -> None:
    """Herd classes take the order of the classes, whatever order is given, and
    spawn_control alone uses herd_ops and herd_gap_ms."""
    params = AgentToolsParams(herd_classes=("edit", "test", "view"))
    assert params.herd_classes == ("view", "test", "edit")
    spawn = AgentToolsParams(spawn_control=True, herd_ops=3, herd_gap_ms=5)
    assert (spawn.herd_ops, spawn.herd_gap_ms) == (3, 5)


LS = (
    b"total 12\n"
    b"drwxr-xr-x 2 u g 4096 Jan  1 00:00 .\n"
    b"drwxr-xr-x 5 u g 4096 Jan  1 00:00 ..\n"
    b"-rw-r--r-- 1 u g   10 Jan  1 00:00 README.txt\n"
    b"-rw-r--r-- 1 u g   42 Jan  1 00:00 notes.txt\n"
    b"-rw-r--r-- 1 u g    7 Jan  1 00:00 old notes.txt\n"
)
"""`ls -la` of a directory of three text files, one with a space in its name, in
the bytewise order that `ls` sorts its entries in under `LC_ALL=C`."""

LS_SPACED_GROUP = (
    b"total 8\n"
    b"drwxr-xr-x 2 alice domain users 4096 Nov 14 12:00 .\n"
    b"drwxr-xr-x 5 alice domain users 4096 Nov  4  2025 ..\n"
    b"-rw-r--r-- 1 alice domain users   12 Nov  4  2025 t0000.txt\n"
    b"-rw-r--r-- 1 alice domain users   12 Nov 14 12:00 t0001.txt\n"
)
"""`ls -la` of a directory whose files belong to a group whose name holds a space,
as SSSD names an Active Directory group, with one time older than six months,
which `ls` prints as a year."""


@pytest.mark.parametrize(
    ("cls", "stdout", "stderr", "normalized"),
    [
        (
            "search",
            b"./p000/m0000.py:20:# zq6c97daa0\n./m0000.py:38:# zq6c97daa0\n",
            b"",
            b"./m0000.py:38:# zq6c97daa0\n./p000/m0000.py:20:# zq6c97daa0\n",
        ),
        ("search", b"", b"", b""),
        (
            "find",
            b"./p001/m0000.py\n./m0000.py\n",
            b"",
            b"./m0000.py\n./p001/m0000.py\n",
        ),
        ("list", LS, b"", b"README.txt\nnotes.txt\nold notes.txt\n"),
        ("list", LS_SPACED_GROUP, b"", b"t0000.txt\nt0001.txt\n"),
        (
            "test",
            b"",
            b"\n" + b"-" * 70 + b"\nRan 3 tests in 0.004s\n\nOK\n",
            b"ran=3\n",
        ),
        ("test", b"", b"\nRan 1 test in 0.731s\n\nOK\n", b"ran=1\n"),
        ("test", b"", b"Traceback\n", b"unparsed\n"),
        ("view", b"import os\n", b"", b"import os\n"),
        ("git", b" M m0000.py\n", b"", b" M m0000.py\n"),
        ("other", b"/t/prism-x/agent0/ws/p001\n", b"", b"$WS/p001\n"),
        ("other", b"/t/prism-x/agent0/ws\n", b"", b"$WS\n"),
    ],
)
def test_normalize(cls: Any, stdout: bytes, stderr: bytes, normalized: bytes) -> None:
    assert normalize(cls, stdout, stderr, "/t/prism-x/agent0/ws") == normalized


def call(cls: Any, target: str, lines: tuple[int, int] | None = None) -> ToolCall:
    """Return a call of `cls` on `target` as `Replay` reads it, with no command."""
    return ToolCall(cls, "", 0, target, lines)


EDIT = ToolCall("edit", "", 0, "p002/p000/m0000.py", (2, 2), "EDIT_SLOT = 3")
"""An edit of the one module of `small@1`, whose `EDIT_SLOT` is its line 2."""


def test_replay_outputs(small: RepoShape) -> None:
    """The output of each class in a workspace of `small@1`, before and after an
    edit, as `normalize` keeps it."""
    replay = Replay(small)
    module = "p002/p000/m0000.py"
    head = b'"""Seeded module p002.p000.m0000."""\n'
    assert replay.output(call("view", module, (1, 2))) == (
        head + b'EDIT_SLOT = "09fc128d"\n'
    )
    assert replay.output(call("git", "status")) == b""
    assert replay.output(EDIT) == b""
    assert replay.output(call("view", module, (1, 3))) == (
        head + b"EDIT_SLOT = 3\nVALUE_0 = 191135\n"
    )
    assert replay.output(call("view", "p001/t0000.txt")) == (
        b"delta foxtrot foxtrot golf bravo golf\n#---------\n"
    )
    assert replay.output(call("view", "p001/t0000.txt", (2, 41))) == b"#---------\n"
    assert replay.output(call("run", "p002.p000.m0000")) == b"191135\n"
    assert replay.output(call("test", "p000.test_m0000")) == b"ran=7\n"
    assert replay.output(call("search", "zqa1a7bc86")) == (
        b"./p000/test_m0000.py:22:# zqa1a7bc86\n./p002/p002/__init__.py:1:# zqa1a7bc86\n"
    )
    assert replay.output(call("search", "zq3941612b")) == b""
    assert replay.output(call("find", "m0000")) == (
        b"./m0000.py\n./p002/p000/m0000.py\n"
    )
    assert replay.output(call("list", "p001")) == b"p000\nt0000.txt\nt0001.txt\n"
    assert replay.output(call("list", ".")) == (
        b".git\n.gitignore\nm0000.py\np000\np001\np002\n"
    )
    assert replay.output(call("git", "status")) == b" M p002/p000/m0000.py\n"
    assert replay.output(call("git", "diff")) == b"1\t1\tp002/p000/m0000.py\n"
    assert replay.output(call("other", ".")) == b"$WS\n"
    assert replay.output(call("other", "p002/p001")) == b"$WS/p002/p001\n"
    assert replay.files[module].split(b"\n")[:3] == [
        head.rstrip(),
        b"EDIT_SLOT = 3",
        b"VALUE_0 = 191135",
    ]


def test_replay_search_skips_text_files() -> None:
    """A search reads only `.py` files, so a token that a text file also holds
    gives only its module's line."""
    data = b"# zq00000000\n"
    files = (("m0000.py", len(data)), ("t0000.txt", len(data)))
    token = Token("zq00000000", (("m0000.py", 1), ("t0000.txt", 1)))
    text = RepoText((data, data), (), (), (token,))
    replay = Replay(RepoShape("small@1", 0, ("",), files, text, None))
    assert replay.output(call("search", "zq00000000")) == b"./m0000.py:1:# zq00000000\n"


@pytest.mark.parametrize(
    ("lines", "argv", "shown"),
    [
        ((2, 4), ["sed", "-n", "2,4p"], b"b\nc\nd\n"),
        ((4, 43), ["sed", "-n", "4,43p"], b"d\ne"),
        ((1, 40), ["head", "-n", "40"], b"a\nb\nc\nd\ne"),
        (None, ["cat"], b"a\nb\nc\nd\ne"),
    ],
)
def test_view_replay_matches_sed(
    lines: tuple[int, int] | None, argv: list[str], shown: bytes, tmp_path: Path
) -> None:
    """The replay of a view gives what its shell command prints, a last line
    without a newline included."""
    (tmp_path / "f.txt").write_bytes(b"a\nb\nc\nd\ne")

    printed = subprocess.run(
        [*argv, "f.txt"], cwd=tmp_path, capture_output=True, check=True
    ).stdout
    assert (_shown(b"a\nb\nc\nd\ne", lines), printed) == (shown, shown)


def test_edit_replay_matches_helper(tmp_path: Path) -> None:
    """The replay of an edit of a 1,000-byte file gives the 900 bytes that
    `EDIT_HELPER` writes with a shorter line."""
    data = b"a" * 499 + b"\n" + b"b" * 499 + b"\n"
    (tmp_path / "g.py").write_bytes(data)

    helper = [sys.executable, "-I", "-c", EDIT_HELPER, "g.py", "2", "c" * 399]
    subprocess.run(helper, cwd=tmp_path, check=True)
    edited = b"a" * 499 + b"\n" + b"c" * 399 + b"\n"
    assert _rewrite_line(data, 2, "c" * 399) == edited
    assert (tmp_path / "g.py").read_bytes() == edited


def run(
    tmp_path: Path,
    params: dict[str, Any],
    world: int = 1,
    target: str | None = None,
    sleep: Callable[[int], None] = precise_sleep,
    clock: Clock = CLOCK,
) -> tuple[list[int | None], dict[str, Any]]:
    """Run `agent.tools` of `small@1` on `target`, by default `tmp_path/t`, with
    turns back to back and no stonewall, on `world` ranks, each a thread of this
    process, or with one rank in this thread, which may fork agents and reads
    `clock` and sleeps with `sleep`, and return each rank's exit code, None for a
    rank that was lost, and the record."""
    params = {"tree_profile": "small", "think_scale": 0, "duration_s": None, **params}
    if target is None:
        target = str(tmp_path / "t")
        os.makedirs(target)
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": str(world),
            "PRISM_RDZV": rdzv,
        }
        return run_job("agent.tools", target, params, out, environ=environ)

    if world == 1:
        codes = {
            0: run_job(
                "agent.tools",
                target,
                params,
                out,
                environ={},
                clock=clock,
                sleep=sleep,
            )
        }
    else:
        codes = run_thread_ranks(world, rank_main)
    [path] = out.glob("*.json")
    return [codes.get(r) for r in range(world)], json.loads(path.read_text())


@pytest.mark.parametrize(
    ("world", "agents", "removed_by_rank"),
    [
        (2, 1, [["agent0"], ["agent1"]]),
        (1, 3, [["agent0", "agent1", "agent2"]]),
    ],
    ids=["2-ranks-of-1-agent", "1-rank-of-3-agents"],
)
def test_each_rank_removes_its_own_agent_dirs_in_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    small: RepoShape,
    world: int,
    agents: int,
    removed_by_rank: list[list[str]],
) -> None:
    """Each rank removes the directory of each of its agents before the runner
    removes the workdir, which then finds only `hub.git`, `src`, and
    `src.manifest.json`, on 2 ranks of 1 agent and on 1 rank of 3 agents."""
    found: list[list[str]] = []
    removed: dict[str, list[str]] = defaultdict(list)
    real_tree, real_rmdir = runner.remove_tree, os.rmdir

    def remove_tree(root: str | Path) -> None:
        if Path(root).name.startswith("prism-agent.tools-"):
            found.append(sorted(os.listdir(root)))
        real_tree(root)

    def rmdir(path: Any, *args: Any, **kwargs: Any) -> None:
        name = os.path.basename(path)
        if re.fullmatch(r"agent[0-9]+", name):
            removed[threading.current_thread().name].append(name)
        real_rmdir(path, *args, **kwargs)

    monkeypatch.setattr(runner, "remove_tree", remove_tree)
    monkeypatch.setattr(os, "rmdir", rmdir)
    params = {"iterations": 1, "agents_per_rank": agents}
    codes, record = run(tmp_path, params, world=world)
    threads = (
        [f"rank{r}" for r in range(world)]
        if world > 1
        else [threading.current_thread().name]
    )
    assert codes == [0] * world, record["error"]
    assert found == [["hub.git", "src", "src.manifest.json"]]
    assert {rank: sorted(names) for rank, names in removed.items()} == dict(
        zip(threads, removed_by_rank, strict=True)
    )


def test_a_failed_removal_of_an_agent_dir_names_its_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small: RepoShape
) -> None:
    """A storage error in rank 1's removal of its agent's directory in teardown ends
    both ranks with exit 4 and fails the run and its teardown with `io_error` that
    names rank 1, as `cannot remove <dir>: <error>`."""
    planted: list[str] = []
    real_rmdir = os.rmdir

    def rmdir(path: Any, *args: Any, **kwargs: Any) -> None:
        if (
            not planted
            and threading.current_thread().name == "rank1"
            and os.path.basename(path) == "agent1"
        ):
            planted.append(os.fspath(path))
            raise OSError(errno.EIO, "planted", os.fspath(path))
        real_rmdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "rmdir", rmdir)
    codes, record = run(tmp_path, {"iterations": 2}, world=2)
    assert codes == [4, 4], record["error"]
    assert (record["status"], record["teardown"]) == ("failed", "failed")
    assert record["error"]["kind"] == "io_error"
    assert record["error"]["rank"] == 1
    assert record["error"]["message"] == (
        f"cannot remove {planted[0]}: [Errno 5] planted: '{planted[0]}'"
    )


@pytest.mark.parametrize("agents", [1, 2], ids=["1-agent", "2-agents"])
def test_a_home_that_a_git_wrapper_makes_is_removed_in_teardown(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agents: int
) -> None:
    """A git wrapper makes `HOME` and writes its state there, and each agent's
    helper writes one more file there during teardown's first removal of that
    agent's `HOME` and then stops. Teardown removes every such `HOME` without
    failing the run, on a rank of 1 agent and on a rank of 2."""
    git = shutil.which("git")
    shims = tmp_path / "shims"
    shims.mkdir()
    (shims / "git").write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "state = os.path.join(os.environ['HOME'], '.wrapper')\n"
        "os.makedirs(state, exist_ok=True)\n"
        "open(os.path.join(state, 'state'), 'w').close()\n"
        f"os.execv({git!r}, [{git!r}, *sys.argv[1:]])\n"
    )
    (shims / "git").chmod(0o755)
    (tmp_path / "caller").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "caller"))
    monkeypatch.setenv("PATH", f"{shims}:{os.environ['PATH']}")
    late: list[tuple[int, int]] = []
    real_rmdir = os.rmdir

    def rmdir(path: Any, *args: Any, dir_fd: int | None = None, **kwargs: Any) -> None:
        if os.path.basename(os.fspath(path)) == ".wrapper":
            wrapper = os.open(path, os.O_RDONLY | os.O_DIRECTORY, dir_fd=dir_fd)
            st = os.fstat(wrapper)
            if (st.st_dev, st.st_ino) not in late:
                late.append((st.st_dev, st.st_ino))
                os.close(
                    os.open("late", os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=wrapper)
                )
            os.close(wrapper)
        real_rmdir(path, *args, dir_fd=dir_fd, **kwargs)

    monkeypatch.setattr(os, "rmdir", rmdir)
    codes, record = run(tmp_path, {"iterations": 3, "agents_per_rank": agents})
    left = [n for n in os.listdir(tmp_path / "t") if n.startswith("prism-")]
    assert (codes, len(late), left) == ([0], agents, []), record["error"]


def test_a_failed_agent_dir_removal_still_removes_every_harness_home(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A storage error in the removal of one agent's directory does not stop teardown
    from removing the harness home of the rank's later agent. With `home_target`
    set, `home_target` ends empty, and the run fails with `io_error` naming that
    directory."""
    homes = tmp_path / "homes"
    homes.mkdir()
    armed: list[bool] = []
    fired: list[str] = []
    teardown, real_unlink = AgentToolsScenario.teardown, os.unlink

    def arm(scenario: AgentToolsScenario, ctx: RunContext, params: Any) -> None:
        armed.append(True)
        teardown(scenario, ctx, params)

    def unlink(path: Any, *args: Any, **kwargs: Any) -> None:
        if armed and not fired and "/agent0/ws/" in os.fspath(path):
            fired.append(os.fspath(path))
            raise OSError(errno.EIO, "planted", os.fspath(path))
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(AgentToolsScenario, "teardown", arm)
    monkeypatch.setattr(os, "unlink", unlink)
    params = {"iterations": 2, "agents_per_rank": 2, "harness": "home"}
    codes, record = run(tmp_path, {**params, "home_target": str(homes)})
    workdir = fired[0].split("/agent0/ws/")[0]
    assert codes == [4], record["error"]
    assert record["error"]["kind"] == "io_error"
    assert record["error"]["message"] == (
        f"cannot remove {workdir}/agent0: [Errno 5] planted: '{fired[0]}'"
    )
    assert os.listdir(homes) == []


_PreparationPaths = dict[tuple[int, str], list[Path]]


def _preparation_paths(
    monkeypatch: pytest.MonkeyPatch,
    node: Callable[[], int],
) -> tuple[_PreparationPaths, _PreparationPaths]:
    """Collect preparation listings and stats by node and phase."""
    listed: _PreparationPaths = defaultdict(list)
    statted: _PreparationPaths = defaultdict(list)
    state = threading.local()
    real_prepare = runner._prepare_node_cache
    real_listing = runner._listing
    real_stats = runner._stat_sizes

    def prepare(
        layout: runner._JobLayout,
        ctx: RunContext,
        custody: runner._Custody,
        prepare_cache: runner.PrepareCache,
        own: PhaseSpec | None,
        step: runner._Outcome,
    ) -> CacheInfo | None:
        assert own is not None
        state.phase = own.name
        try:
            return real_prepare(layout, ctx, custody, prepare_cache, own, step)
        finally:
            del state.phase

    def listing(path: str) -> list[runner._Listed] | OSError:
        listed[node(), state.phase].append(Path(path))
        return real_listing(path)

    def stats(
        paths: Sequence[str],
    ) -> tuple[list[int | None], str | None, dict[str, str]]:
        statted[node(), state.phase].extend(map(Path, paths))
        return real_stats(paths)

    monkeypatch.setattr(runner, "pmap", lambda fn, xs: [fn(x) for x in xs])
    monkeypatch.setattr(runner, "_prepare_node_cache", prepare)
    monkeypatch.setattr(runner, "_listing", listing)
    monkeypatch.setattr(runner, "_stat_sizes", stats)
    return listed, statted


def _run_cache_preparation(
    target: Path,
    monkeypatch: pytest.MonkeyPatch,
    nodes: int,
    *,
    home_target: str | None = None,
    records_per_call: int = 1,
) -> tuple[_PreparationPaths, _PreparationPaths, dict[str, Any]]:
    """Run two ranks per node and collect their preparation calls by node and phase."""

    def node() -> int:
        rank = int(threading.current_thread().name.removeprefix("rank"))
        return rank // 2

    with monkeypatch.context() as patch:
        listed, statted = _preparation_paths(patch, node)
        target.mkdir()
        codes, record = run_ranks(
            "agent.tools",
            target,
            {
                "tree_profile": "small@1",
                "mix": "views",
                "agents_per_rank": 1,
                "iterations": 2,
                "think_scale": 0,
                "duration_s": None,
                "harness": "home",
                "home_target": home_target,
                "records_per_call": records_per_call,
                "state_every": 1,
                "hooks_per_call": 1,
                "db": "agent",
                "herd_classes": ["view"],
                "spawn_control": True,
                "cleanup": True,
            },
            2 * nodes,
            patch,
            nodes=nodes,
        )
    assert codes == [0] * (2 * nodes), record["error"]
    assert [phase["name"] for phase in record["phases"]] == [
        "startup",
        "steady",
        "op-view",
        "spawn",
        "cleanup",
    ]
    return listed, statted, record


@pytest.fixture
def view_mix(mix_dir: Path) -> None:
    """Install a mix whose turns leave the workspace files unchanged."""
    install_mix(mix_dir, "views", {"view": {"shell": 1}})


def _assert_preparation_roots(
    workdir: Path,
    listed: _PreparationPaths,
    statted: _PreparationPaths,
    node: int,
    agents: set[str],
) -> dict[str, tuple[int, int]]:
    roots = {
        "startup": {"hub.git", *agents},
        "steady": {
            *agents,
            *(f"harness/{agent}" for agent in agents),
            *(f"harness/sessions/{agent}.jsonl" for agent in agents),
        },
        "op-view": agents,
        "spawn": set(),
        "cleanup": agents,
    }
    counts: dict[str, tuple[int, int]] = {}
    for phase, names in roots.items():
        key = (node, phase)
        listings = listed.get(key, [])
        stats = statted.get(key, [])
        allowed = {Path(name) for name in names}
        seen: set[Path] = set()
        for path in listings + stats:
            relative = path.relative_to(workdir)
            matches = {root for root in allowed if relative.is_relative_to(root)}
            assert matches, (workdir, node, phase, relative)
            seen.update(matches)
        assert seen == allowed, (workdir, node, phase)
        counts[phase] = (len(listings), len(stats))
    return counts


@pytest.mark.integration
def test_preparation_counts_per_node(
    small: RepoShape, view_mix: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per phase, each node prepares its own roots and makes the same number of
    calls whether the job has two nodes or four. The runs clone on four and eight
    thread ranks and take over 0.7 s."""
    counts: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for nodes in (2, 4):
        target = tmp_path / f"target-{nodes}"
        listed, statted, record = _run_cache_preparation(target, monkeypatch, nodes)
        workdir = target / f"prism-{record['run_id']}"
        for node in range(nodes):
            agents = {f"agent{2 * node}", f"agent{2 * node + 1}"}
            per_phase = _assert_preparation_roots(
                workdir, listed, statted, node, agents
            )
            for phase, pair in per_phase.items():
                counts[phase].add(pair)
        assert record["scenario_version"] == 2
    assert {phase: len(pairs) for phase, pairs in counts.items()} == {
        "startup": 1,
        "steady": 1,
        "op-view": 1,
        "spawn": 1,
        "cleanup": 1,
    }


@pytest.mark.integration
def test_preparation_covers_both_agents_of_one_rank(
    small: RepoShape, view_mix: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each phase prepares the paths of both agents of one rank. This test forks
    two agents that clone git repos."""
    listed, statted = _preparation_paths(monkeypatch, lambda: 0)
    codes, record = run(
        tmp_path,
        {
            "mix": "views",
            "agents_per_rank": 2,
            "iterations": 2,
            "harness": "home",
            "records_per_call": 1,
            "state_every": 1,
            "hooks_per_call": 1,
            "db": "agent",
            "herd_classes": ["view"],
            "spawn_control": True,
            "cleanup": True,
        },
    )
    assert codes == [0], record["error"]
    assert [phase["name"] for phase in record["phases"]] == [
        "startup",
        "steady",
        "op-view",
        "spawn",
        "cleanup",
    ]
    workdir = tmp_path / "t" / f"prism-{record['run_id']}"
    _assert_preparation_roots(workdir, listed, statted, 0, {"agent0", "agent1"})


@pytest.mark.integration
def test_preparation_primes_the_paths_each_node_touches(
    small: RepoShape, view_mix: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each node prepares the existing paths its agents touch in each phase.
    The run clones on four thread ranks and takes over 0.7 s."""
    target = tmp_path / "target"
    listed, statted, record = _run_cache_preparation(target, monkeypatch, 2)
    workdir = target / f"prism-{record['run_id']}"
    # The table comes from an strace census of the scenario and its children.
    # It adds the -wal and -shm files for writes the census misses when steady
    # commits through the connection opened in setup.
    touched = {
        "startup": ("hub.git/HEAD", "hub.git/config", "agent{g}"),
        "steady": (
            "agent{g}/ws",
            "harness/agent{g}/hook.py",
            "harness/agent{g}/settings.json",
            "harness/agent{g}/state.json",
            "harness/agent{g}/turns.sqlite-wal",
            "harness/agent{g}/turns.sqlite-shm",
            "harness/sessions/agent{g}.jsonl",
        ),
        "op-view": ("agent{g}/ws",),
        "spawn": (),
        "cleanup": ("agent{g}/ws",),
    }
    for g in range(4):
        for phase, paths in touched.items():
            key = (g // 2, phase)
            primed = {str(p.relative_to(workdir)) for p in listed[key] + statted[key]}
            missing = {p.format(g=g) for p in paths} - primed
            assert missing == set(), (g, phase)


@pytest.mark.integration
def test_spawn_prepares_no_files(
    small: RepoShape, view_mix: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spawn makes no preparation calls and records an empty residency sample.
    The run clones on four thread ranks and takes over 0.7 s."""
    listed, statted, record = _run_cache_preparation(
        tmp_path / "target", monkeypatch, 2
    )
    for key in ((0, "spawn"), (1, "spawn")):
        assert (listed[key], statted[key]) == ([], [])
    spawn = record["phases"][3]
    assert spawn["cache"] == {
        "policy": "as-is",
        "drop_method": "none",
        "residency_before_pct": 0.0,
        "residency_unknown": None,
        "cold_after_ns": None,
        "sample_files": 0,
        "first_pass_ns": None,
        "residency_min_pct": 0.0,
        "residency_max_pct": 0.0,
        "missing": 0,
        "missing_first": None,
    }


@pytest.mark.integration
@pytest.mark.parametrize("records_per_call", [1, 0])
def test_preparation_includes_home_target_only_for_steady(
    small: RepoShape,
    view_mix: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    records_per_call: int,
) -> None:
    """Steady includes each node's external harness files and stats session files
    only when they exist. The run clones on four thread ranks and takes over 0.7 s."""
    homes = tmp_path / "homes"
    homes.mkdir()
    listed, statted, record = _run_cache_preparation(
        tmp_path / "target",
        monkeypatch,
        2,
        home_target=str(homes),
        records_per_call=records_per_call,
    )
    root = homes / "prism-agent" / record["run_id"]
    for node in (0, 1):
        agents = (2 * node, 2 * node + 1)
        for phase in ("startup", "op-view", "spawn", "cleanup"):
            key = (node, phase)
            assert [
                p for p in listed[key] + statted[key] if p.is_relative_to(root)
            ] == []
        assert {
            str(p.relative_to(root))
            for p in listed[node, "steady"]
            if p.is_relative_to(root)
        } == {f"agent{g}" for g in agents}
        sessions = (
            {f"sessions/agent{g}.jsonl" for g in agents} if records_per_call else set()
        )
        assert {
            str(p.relative_to(root))
            for p in statted[node, "steady"]
            if p.is_relative_to(root)
        } == {
            name
            for g in agents
            for name in (
                f"agent{g}/hook.py",
                f"agent{g}/settings.json",
                f"agent{g}/state.json",
                f"agent{g}/turns.sqlite",
                f"agent{g}/turns.sqlite-shm",
                f"agent{g}/turns.sqlite-wal",
            )
        } | sessions
    cache = record["phases"][1]["cache"]
    assert cache["sample_files"] == len(statted[0, "steady"])
    assert cache["residency_unknown"] is None


@pytest.mark.parametrize(
    ("site", "fault", "message"),
    [
        pytest.param(None, None, None, id="healthy"),
        pytest.param(
            "LimitWatch",
            OSError(errno.EIO, "planted cgroup read failure"),
            "[Errno 5] planted cgroup read failure",
            id="cgroup-watch",
        ),
        pytest.param(
            "CpuReads",
            ValueError("planted cpu.max parse failure"),
            "planted cpu.max parse failure",
            id="cpu-reads",
        ),
    ],
)
def test_rank_cpu_setup_failure_reaches_every_rank(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    site: str | None,
    fault: Exception | None,
    message: str | None,
) -> None:
    """When rank 1's CPU setup fails, both ranks end with its error alone."""
    if site is not None:
        real = getattr(agent_tools, site)

        def construct(*args: Any) -> Any:
            if fault is not None and threading.current_thread().name == "rank1":
                raise fault
            return real(*args)

        monkeypatch.setattr(agent_tools, site, construct)

    codes, record = run(tmp_path, {"iterations": 2}, world=2)
    if message is None:
        assert (codes, record["status"], record["error"]) == ([0, 0], "ok", None)
        assert [(p["name"], p["ops"]) for p in record["phases"]] == [
            ("startup", 2),
            ("steady", 4),
        ]
    else:
        assert (codes, record["status"], record["error"], record["phases"]) == (
            [4, 4],
            "failed",
            {
                "kind": "scenario_error",
                "rank": 1,
                "message": message,
                "capability": None,
            },
            [],
        )


def before(
    monkeypatch: pytest.MonkeyPatch, step: str, fault: Callable[[Path], None]
) -> None:
    """Call `fault` with the workspace of agent 0 before `step`, a phase or
    `verify`."""

    def wrap(method: Any) -> Any:
        def faulted(self: AgentToolsScenario, *args: Any) -> None:
            ctx = next(a for a in args if isinstance(a, RunContext))
            if step == "verify" or args[0].name == step:
                fault(Path(os.path.realpath(ctx.workdir / "agent0" / "ws")))
            method(self, *args)

        return faulted

    name = "verify" if step == "verify" else "run_phase"
    monkeypatch.setattr(
        AgentToolsScenario, name, wrap(getattr(AgentToolsScenario, name))
    )


def raw_doc(tmp_path: Path, rank: int, phase: str = "steady") -> dict[str, Any]:
    [path] = (tmp_path / "out").glob(f"*-agent/r{rank}-{phase}.json")
    doc: dict[str, Any] = json.loads(path.read_text())
    return doc


def calls_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """Return the keys of steady raw doc `doc` that count the calls by class."""
    return {k: doc[k] for k in ("agent_ops", "class_calls")}


def children_by_class(doc: dict[str, Any]) -> dict[str, int]:
    """Return the children of each class that steady raw doc `doc` counts in
    `class_cpu`."""
    return {cls: cpu["children"] for cls, cpu in doc["class_cpu"].items()}


@pytest.mark.integration
def test_run_replays_every_call(
    small: RepoShape, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One agent clones the repo once and runs 16 turns of `bash-only@1`, each one
    child, of every class but run, and verify finds every call's output as the
    replay gives it. A search for a token planted nowhere exits 1 by plan. The
    steady raw doc counts the calls of each class, with each class's children and
    their CPU, which sum to the phase's, and each class's turn latencies, which
    pool to the phase's, beside the mix's planned shares. With
    think scale 0 every gap is 0. Its `cpu` has the CPU doc's limit reads and the
    agent's children's wait. The summary counts the steady rate in turns, an
    agent's steps, and the report's answer gives the startup rate and the steady
    latency. The target is reached through a symlink, which `pwd` resolves and
    the replay's `$WS` covers. It starts git children and took over 2 s in a
    floor-check run on CI, so it runs with the integration tests."""
    (tmp_path / "real").mkdir()
    (tmp_path / "t").symlink_to(tmp_path / "real")
    codes, record = run(
        tmp_path, {"iterations": 16, "seed": 53}, target=str(tmp_path / "t")
    )

    assert codes == [0]
    startup, steady = record["phases"]
    assert (startup["name"], startup["ops"], startup["bytes"]) == ("startup", 1, 3085)
    assert startup["child"]["exit_codes"] == {"0": 1}
    assert (steady["name"], steady["ops"], steady["bytes"]) == ("steady", 16, 0)
    assert steady["child"]["exit_codes"] == {"0": 15, "1": 1}
    assert steady["child"]["io"] is not None
    doc = raw_doc(tmp_path, 0)
    class_calls = {
        "edit": 1,
        "find": 1,
        "git": 1,
        "list": 1,
        "other": 3,
        "search": 3,
        "test": 1,
        "view": 5,
    }
    assert calls_doc(doc) == {"agent_ops": [16], "class_calls": class_calls}
    assert doc["mix_planned"] == {
        "edit": 8.0,
        "find": 5.0,
        "git": 1.0,
        "list": 4.0,
        "other": 5.0,
        "run": 8.0,
        "search": 13.0,
        "test": 21.0,
        "view": 35.0,
    }
    assert children_by_class(doc) == class_calls
    for key in ("user_us", "system_us", "voluntary_switches"):
        summed = sum(cpu[key] for cpu in doc["class_cpu"].values())
        assert summed == steady["child"][key]
    histograms = doc["class_latency"]
    assert {cls: h["scheme"] for cls, h in histograms.items()} == dict.fromkeys(
        class_calls, "log2-linear-32"
    )
    assert {cls: sum(h["counts"].values()) for cls, h in histograms.items()} == (
        class_calls
    )
    pooled: Counter[str] = Counter()
    for h in histograms.values():
        pooled.update(h["counts"])
    assert pooled == steady["latency"]["histogram"]["counts"]
    assert list(doc["class_span_ns"]) == list(class_calls)
    assert sum(doc["class_span_ns"].values()) / 16 == steady["latency"]["mean_ns"]
    assert (doc["agent_think_ns"], doc["think_ns"]) == (
        [0],
        {"n": 16, "p50": 0, "p99": 0, "max": 0},
    )
    cpu = doc["cpu"]
    assert {"limits_held", "procs_listed", "throttled_us", "run_delay_ns"} <= set(cpu)
    [wait] = cpu["run_delay_ns"]
    assert isinstance(wait, int) and wait >= 0
    rows = build_summary([RunRecord.model_validate(record)]).phases
    assert [(r.phase, r.rate_kind) for r in rows] == [
        ("startup", "ops"),
        ("steady", "steps"),
    ]
    [path] = (tmp_path / "out").glob("*.json")
    capsys.readouterr()
    assert main(["report", str(path)]) == 0
    classes, answer = capsys.readouterr().out.splitlines()[1:3]
    assert re.search(
        r" steady on \S+ per class turn latency: view p50 \S+ m?s, "
        r"p99 n/a · \d+ turns?, child CPU [\d.]+% of turn time; search p50 ",
        classes,
    )
    assert re.search(r"starts/s at 1 rank.*; steady op latency p50 [\d.]+ ms ", answer)


@pytest.mark.parametrize(
    ("extra", "waits"),
    [({}, [21]), ({"agents_per_rank": 2}, [21, 21])],
)
def test_cpu_wait_sums_each_agents_children(
    extra: dict[str, Any],
    waits: list[int | None],
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each agent's entry of the steady `cpu` doc's `run_delay_ns` sums the waits
    of its turns' children, read for each child reaped after its turn's span, here
    7 ns each over 3 turns, in forked agents too."""
    monkeypatch.setattr(child, "_run_delay", lambda pid, tally: 7)
    codes, _ = run(tmp_path, {"iterations": 3, **extra})

    assert codes == [0]
    assert raw_doc(tmp_path, 0)["cpu"]["run_delay_ns"] == waits


def test_class_data_follows_each_call(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`class_cpu` files each child's CPU under its call's class, and
    `class_span_ns` and `class_latency` each turn's latency. Here a child of the
    n-th class in name order uses n ms of user CPU, n/10 ms of system CPU, and n
    voluntary switches, and its turn takes n us of a fake clock. The 4 turns run
    one call of `test`, the 8th class, and three of `view`, the 9th."""
    clock = FakeClock()
    rank = {cls: n for n, cls in enumerate(sorted(MIX_CLASSES), 1)}
    call = AgentToolsScenario._call

    def priced(
        self: AgentToolsScenario,
        agent: _Agent,
        tool: ToolCall,
        where: str,
        j: int,
        timed: AbstractContextManager[object] | None,
        tally: ChildTally | None,
        run_delay: bool = False,
    ) -> child.ChildRun:
        if not where.startswith("turn"):
            return call(self, agent, tool, where, j, timed, tally, run_delay)
        n = rank[tool.cls]

        @contextmanager
        def turn() -> Iterator[None]:
            assert timed is not None
            with timed:
                yield
                clock.advance(1000 * n)

        run = call(self, agent, tool, where, j, turn(), None, run_delay)
        usage = (n / 1000, n / 10_000, *[0] * 12, n, 0)
        run = run._replace(usage=resource.struct_rusage(usage))
        assert tally is not None
        tally.add(run)
        return run

    monkeypatch.setattr(AgentToolsScenario, "_call", priced)
    codes, _ = run(tmp_path, {"iterations": 4}, sleep=clock.advance, clock=clock)

    assert codes == [0]
    doc = raw_doc(tmp_path, 0)
    assert doc["class_cpu"] == {
        "test": {
            "children": 1,
            "user_us": 8000,
            "system_us": 800,
            "voluntary_switches": 8,
        },
        "view": {
            "children": 3,
            "user_us": 27_000,
            "system_us": 2700,
            "voluntary_switches": 27,
        },
    }
    assert doc["class_span_ns"] == {"test": 8000, "view": 27_000}
    assert doc["class_latency"] == {
        "test": {"scheme": "log2-linear-32", "counts": {"286": 1}},
        "view": {"scheme": "log2-linear-32", "counts": {"291": 3}},
    }


@pytest.mark.parametrize(
    ("agents", "calls", "think", "longest"),
    [
        (1, {"test": 1, "view": 3}, [5_274_637_569], 2_352_444_943),
        (
            2,
            {"edit": 1, "run": 1, "test": 2, "view": 4},
            [5_274_637_569, 4_802_854_522],
            2_446_807_673,
        ),
    ],
)
def test_steady_doc_counts_each_agent(
    agents: int,
    calls: dict[str, int],
    think: list[int],
    longest: int,
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The steady file holds the turns, 4 an agent: their calls by class, the
    children and turn latencies of each class, a 7 ns wait for each child, each
    agent's think time, and the longest planned gap, in forked agents too. The
    gaps are a tenth of the default profile's, and the sleeps return at once, so
    each agent's think time sums its planned gaps."""
    monkeypatch.setattr(child, "_run_delay", lambda pid, tally: 7)
    params = {"iterations": 4, "think_scale": 0.1, "agents_per_rank": agents}
    codes, _ = run(tmp_path, params, sleep=lambda ns: None)

    assert codes == [0]
    doc = raw_doc(tmp_path, 0)
    latency = doc["class_latency"]
    assert doc["class_calls"] == calls
    assert {cls: n["children"] for cls, n in doc["class_cpu"].items()} == calls
    assert {cls: sum(h["counts"].values()) for cls, h in latency.items()} == calls
    assert doc["cpu"]["run_delay_ns"] == [28] * agents
    assert (doc["agent_think_ns"], doc["think_ns"]["max"]) == (think, longest)


def _inotify_watches() -> int:
    links = []
    for fd in os.listdir("/proc/self/fd"):
        with suppress(OSError):  # the fd of the listing itself is gone
            links.append(os.readlink(f"/proc/self/fd/{fd}"))
    return links.count("anon_inode:inotify")


def test_teardown_closes_the_limit_watch(small: RepoShape, tmp_path: Path) -> None:
    """The inotify watch of the rank's cgroup limits, which setup arms where the
    host lets it, is closed once the run ends."""
    before = _inotify_watches()
    codes, _ = run(tmp_path, {"iterations": 1})

    assert (codes, _inotify_watches()) == ([0], before)


def fake_quota_cgroup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: cpu.CgroupVersion = "v2",
) -> None:
    """Give setup watchable files and tell it where the rank's quota comes from."""
    group = tmp_path / "cgroup"
    group.mkdir()
    for name in (*cpu.LIMIT_FILES, *cpu.SHARE_FILES, *cpu.MEMBER_FILES):
        (group / name).write_text("")
    monkeypatch.setattr(cpu, "v2_mount", lambda: SimpleNamespace(point=group))
    monkeypatch.setattr(agent_tools, "cgroup_dir", lambda: group)
    found = cpu.CpuCgroup(group, "0::/", None, None, version, False)
    monkeypatch.setattr(cpu, "cpu_cgroup", lambda kind: found)


@pytest.mark.parametrize(("version", "writes"), [("v2", 0), ("v1", None)])
def test_limit_watch_needs_the_quota_cgroup(
    version: cpu.CgroupVersion,
    writes: int | None,
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setup keeps the watch of the rank's cgroup v2 directory when the quota is
    read there, so the steady `cpu` doc counts the limit writes, here none. When
    the quota comes from a cgroup v1 hierarchy, setup closes the watch, so the
    count is unknown."""
    fake_quota_cgroup(tmp_path, monkeypatch, version)
    codes, _ = run(tmp_path, {"iterations": 1})

    assert codes == [0]
    assert raw_doc(tmp_path, 0)["cpu"]["limit_writes"] == writes


@pytest.mark.parametrize(
    ("fail_steady", "fail_close", "teardown_status", "kind", "message"),
    [
        pytest.param(
            True, False, "done", "io_error", "planted steady failure", id="steady-only"
        ),
        pytest.param(
            True,
            True,
            "failed",
            "io_error",
            "planted steady failure; rank 0 also failed, scenario_error: "
            "[Errno 5] Input/output error",
            id="steady-and-close-eio",
        ),
        pytest.param(
            False,
            True,
            "failed",
            "scenario_error",
            "[Errno 5] Input/output error",
            id="close-eio-only",
        ),
    ],
)
def test_release_reaps_agents_and_disconnects_homes_before_watch_close(
    fail_steady: bool,
    fail_close: bool,
    teardown_status: str,
    kind: str,
    message: str,
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forked: list[int],
) -> None:
    """Release reaps both agents and disconnects both homes before teardown.
    A watch close error still reaches the record, after any steady error."""
    fake_quota_cgroup(tmp_path, monkeypatch)
    release = AgentToolsScenario.release
    teardown = AgentToolsScenario.teardown
    disconnect = home.Harness.disconnect
    reaped: list[bool] = []
    disconnected: list[str] = []
    real_close = os.close

    def fail(_workspace: Path) -> None:
        raise IoError("planted steady failure")

    def release_with_fault(
        self: AgentToolsScenario, ctx: RunContext, params: AgentToolsParams
    ) -> None:
        fd = self._watch._fd
        assert fd is not None

        def close(n: int) -> None:
            real_close(n)
            if n == fd:
                raise OSError(errno.EIO, os.strerror(errno.EIO))

        with monkeypatch.context() as patch:
            patch.setattr(os, "close", close)
            release(self, ctx, params)

    def observe_teardown(
        self: AgentToolsScenario, ctx: RunContext, params: AgentToolsParams
    ) -> None:
        reaped.extend(not Path(f"/proc/{pid}").exists() for pid in forked)
        if not all(reaped):
            self._workers.stop(ctx)
        teardown(self, ctx, params)

    def observe_disconnect(self: home.Harness) -> None:
        disconnect(self)
        disconnected.append(Path(self.state).parent.name)

    if fail_steady:
        before(monkeypatch, "steady", fail)
    if fail_close:
        monkeypatch.setattr(AgentToolsScenario, "release", release_with_fault)
    monkeypatch.setattr(AgentToolsScenario, "teardown", observe_teardown)
    monkeypatch.setattr(home.Harness, "disconnect", observe_disconnect)
    codes, record = run(
        tmp_path, {"iterations": 1, "agents_per_rank": 2, "harness": "home"}
    )

    assert (codes, record["status"], record["teardown"], record["error"]) == (
        [4],
        "failed",
        teardown_status,
        {"kind": kind, "message": message, "rank": 0, "capability": None},
    )
    assert (reaped, disconnected) == ([True, True], ["agent0", "agent1"])


@pytest.mark.parametrize(
    (
        "fail_stop",
        "fail_disconnect",
        "fail_watch_close",
        "expected_codes",
        "expected_error",
    ),
    [
        pytest.param(False, False, False, [0], None, id="healthy"),
        pytest.param(
            True,
            False,
            False,
            [4],
            {
                "kind": "scenario_error",
                "message": "[Errno 5] Input/output error",
                "rank": 0,
                "capability": None,
            },
            id="stop-eio",
        ),
        pytest.param(
            True,
            False,
            True,
            [4],
            {
                "kind": "scenario_error",
                "message": "[Errno 5] Input/output error; also failed, scenario_error: "
                "[Errno 9] Bad file descriptor",
                "rank": 0,
                "capability": None,
            },
            id="stop-eio-and-watch-close-ebadf",
        ),
        pytest.param(
            True,
            True,
            True,
            [4],
            {
                "kind": "scenario_error",
                "message": "[Errno 5] Input/output error; also failed, scenario_error: "
                "disk I/O error; also failed, scenario_error: "
                "[Errno 9] Bad file descriptor",
                "rank": 0,
                "capability": None,
            },
            id="stop-eio-disconnect-and-watch-close-ebadf",
        ),
    ],
)
def test_release_disconnects_homes_and_closes_watch_even_if_stop_raises(
    fail_stop: bool,
    fail_disconnect: bool,
    fail_watch_close: bool,
    expected_codes: list[int],
    expected_error: dict[str, object] | None,
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Release disconnects both homes and closes the limit watch even if stop
    raises. The record keeps the stop error, with the later errors as notes in
    release order."""
    fake_quota_cgroup(tmp_path, monkeypatch)
    stop = workers.Workers.stop
    close_watch = cpu.LimitWatch.close
    disconnect = home.Harness.disconnect
    disconnected: list[str] = []

    def stop_with_fault(self: workers.Workers, ctx: RunContext) -> None:
        stop(self, ctx)
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    def close_watch_with_fault(self: cpu.LimitWatch) -> None:
        close_watch(self)
        raise OSError(errno.EBADF, os.strerror(errno.EBADF))

    def observe_disconnect(self: home.Harness) -> None:
        disconnect(self)
        disconnected.append(Path(self.state).parent.name)
        if fail_disconnect:
            raise sqlite3.OperationalError("disk I/O error")

    if fail_stop:
        monkeypatch.setattr(workers.Workers, "stop", stop_with_fault)
    if fail_watch_close:
        monkeypatch.setattr(cpu.LimitWatch, "close", close_watch_with_fault)
    monkeypatch.setattr(home.Harness, "disconnect", observe_disconnect)
    before = _inotify_watches()
    codes, record = run(
        tmp_path, {"iterations": 1, "agents_per_rank": 2, "harness": "home"}
    )

    assert raw_doc(tmp_path, 0)["cpu"]["limit_writes"] == 0
    assert (codes, record["error"]) == (expected_codes, expected_error)
    assert (disconnected, _inotify_watches()) == (["agent0", "agent1"], before)


@pytest.mark.parametrize(
    "fail_close",
    [pytest.param(False, id="close-ok"), pytest.param(True, id="close-eio")],
)
def test_failed_watch_read_keeps_the_record(
    fail_close: bool,
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed read of the limit watch closes it, so the steady `cpu` doc's
    count of limit writes is unknown, and the run still ends ok with its record,
    also when that close fails."""
    fake_quota_cgroup(tmp_path, monkeypatch)
    setup = AgentToolsScenario.setup
    real_read, real_close = os.read, os.close
    watch_fd: int | None = None
    reads = closes = 0

    def capture_watch(
        self: AgentToolsScenario, ctx: RunContext, params: AgentToolsParams
    ) -> None:
        nonlocal watch_fd
        setup(self, ctx, params)
        watch_fd = self._watch._fd
        assert watch_fd is not None

    def read(fd: int, size: int) -> bytes:
        nonlocal reads
        if fd == watch_fd:
            reads += 1
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_read(fd, size)

    def close(fd: int) -> None:
        nonlocal watch_fd, closes
        real_close(fd)
        if fd == watch_fd:
            watch_fd = None
            closes += 1
            if fail_close:
                raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(AgentToolsScenario, "setup", capture_watch)
    monkeypatch.setattr(os, "read", read)
    monkeypatch.setattr(os, "close", close)
    codes, record = run(tmp_path, {"iterations": 1})

    assert (codes, record["status"], record["error"]) == ([0], "ok", None)
    assert raw_doc(tmp_path, 0)["cpu"]["limit_writes"] is None
    assert (reads, closes) == (1, 1)


def test_two_ranks(small: RepoShape, tmp_path: Path) -> None:
    """Each rank's agent clones once and runs 3 turns, and each rank counts its 3
    calls by class, the first 3 of `mix_sequence` for its agent."""
    codes, record = run(tmp_path, {"iterations": 3}, world=2)

    assert codes == [0, 0]
    startup, steady = record["phases"]
    assert (startup["ops"], steady["ops"]) == (2, 6)
    assert steady["child"]["children"] == 6
    assert [raw_doc(tmp_path, r)["agent_ops"] for r in (0, 1)] == [[3], [3]]
    assert [raw_doc(tmp_path, r)["class_calls"] for r in (0, 1)] == [
        {"test": 1, "view": 2},
        {"edit": 1, "run": 1, "test": 1},
    ]
    assert children_by_class(raw_doc(tmp_path, 0)) == {"test": 1, "view": 2}


def test_failed_call_names_the_turn(
    small: RepoShape, tmp_path: Path, mix_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A search that finds nothing where the plan holds a token fails the run,
    naming the agent, the turn, the call, and the command."""
    install_mix(mix_dir, "searches", {"search": {"shell": 1}})
    real = agent_tools.ToolCall

    def no_token(*args: Any) -> ToolCall:
        found = real(*args)
        return replace(found, command=found.command.replace("zq", "zz"))

    monkeypatch.setattr(agent_tools, "ToolCall", no_token)
    codes, record = run(tmp_path, {"mix": "searches", "iterations": 4})

    assert codes == [4]
    assert record["error"]["kind"] == "scenario_error"
    assert record["error"]["message"] == (
        "agent 0 turn 0 call 0 (search): /bin/sh -c 'grep -rn '\"'\"'--include=*.py'"
        "\"'\"' zz5e02ea85 .' exited 1"
    )


def test_rank_that_misses_the_repo_ends_every_rank(
    small: RepoShape, tmp_path: Path
) -> None:
    """With a target of its own, rank 1 does not see the repo that rank 0 built,
    and every rank ends with rank 1's error."""
    for r in range(2):
        (tmp_path / f"n{r}").mkdir()
    target = f"{tmp_path}/n${{PRISM_RANK}}"
    codes, record = run(tmp_path, {"iterations": 1}, world=2, target=target)

    assert codes == [2, 2]
    assert (record["error"]["kind"], record["error"]["rank"]) == (
        "context_conflict",
        1,
    )
    hub = f"{tmp_path}/n1/prism-{record['run_id']}/hub.git"
    assert record["error"]["message"] == (
        "agent.tools needs one --target directory that every rank sees; rank 1 "
        f"does not see {hub}, which rank 0 built"
    )


def test_failed_hub_build_ends_every_rank_with_rank_0s_error(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's build of the shared repository fails, and every rank ends with
    rank 0's error from the step of setup that builds it. No rank goes on to look
    for the repository that was never built, which would report a target that
    some rank does not see."""

    def fail(src: str, hub: str, shape: RepoShape) -> None:
        raise OSError(errno.ENOSPC, "No space left on device", hub)

    monkeypatch.setattr(agent_tools, "build_hub", fail)
    codes, record = run(tmp_path, {"iterations": 1}, world=2)

    hub = f"{tmp_path}/t/prism-{record['run_id']}/hub.git"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": f"[Errno 28] No space left on device: '{hub}'",
            "rank": 0,
            "capability": None,
        },
    )


def overwrite_pack(git_dir: Path) -> str:
    """Overwrite the repository's pack at its midpoint and keep its size."""
    [pack] = (git_dir / "objects/pack").glob("*.pack")
    size = pack.stat().st_size
    offset = size // 2
    pack.chmod(0o600)
    with pack.open("r+b") as stream:
        stream.seek(offset)
        stream.write(b"\xa5" * min(4096, size - offset))
    return pack.name


@pytest.mark.parametrize(
    ("extra", "damage"),
    [
        pytest.param({}, True, id="changed-hub"),
        pytest.param({"agents_per_rank": 2}, True, id="changed-hub-forked"),
        pytest.param({}, False, id="occupied-workspace"),
    ],
)
def test_a_failed_startup_clone_judges_the_hub(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: dict[str, Any],
    damage: bool,
) -> None:
    """A failed startup clone leads with hub corruption when the hub changed."""
    setup = AgentToolsScenario.setup
    pack_name: str

    def change_input(
        self: AgentToolsScenario, ctx: RunContext, params: AgentToolsParams
    ) -> None:
        nonlocal pack_name
        setup(self, ctx, params)
        if damage:
            pack_name = overwrite_pack(Path(self._hub))
        else:
            ws = ctx.workdir / "agent0/ws"
            ws.mkdir()
            (ws / "occupied").touch()

    monkeypatch.setattr(AgentToolsScenario, "setup", change_input)
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53, **extra})

    root = tmp_path / "t" / f"prism-{record['run_id']}"
    hub = root / "hub.git"
    ws = os.path.realpath(root / "agent0/ws")
    git = shlex.quote(str(shutil.which("git")))
    clone_error = (
        f"{git} -c core.hooksPath=/dev/null clone --quiet --no-hardlinks "
        f"{shlex.quote(str(hub))} {shlex.quote(ws)} exited 128"
    )
    error = record["error"]
    assert codes == [4], error
    first_line = error["message"].splitlines()[0]
    if damage:
        if extra.get("agents_per_rank") == 2:
            clone_error = f"agent process 0 of rank 0: {clone_error}"
        message = (
            f"{hub}/objects/pack/{pack_name} differs from what setup wrote (blake2b); "
            f"rank 0 also failed, scenario_error: {clone_error}"
        )
        assert (error["kind"], first_line) == ("verify_mismatch", message), error
    else:
        assert (error["kind"], first_line) == ("scenario_error", clone_error), error


def test_setup_reads_back_each_file_of_the_hub(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EIO reading the hub's HEAD fails setup before a phase starts."""
    fail_reads_of(monkeypatch, "/hub.git/HEAD")
    codes, record = run(tmp_path, {"iterations": 1})

    hub = tmp_path / "t" / f"prism-{record['run_id']}" / "hub.git"
    error = record["error"]
    assert codes == [4], error
    assert record["phases"] == []
    assert (error["kind"], error["message"]) == (
        "io_error",
        f"read of {hub}/HEAD raised EIO",
    )


def test_rank_whose_home_target_fails_ends_every_rank(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's home_target names no directory, and every rank ends with rank 1's
    usage error, not a lost rank from a mispaired gather."""
    (tmp_path / "h0").mkdir()

    def expand(template: str, environ: Mapping[str, str]) -> str:
        rank = threading.current_thread().name.removeprefix("rank")
        return expand_target(template, {**environ, "R": rank})

    monkeypatch.setattr(agent_tools, "expand_target", expand)
    params = {"iterations": 1, "harness": "home", "home_target": f"{tmp_path}/h$R"}
    codes, record = run(tmp_path, params, world=2)

    assert codes == [2, 2]
    assert record["error"] == {
        "kind": "usage",
        "message": f"target {tmp_path}/h1 is not a directory",
        "rank": 1,
        "capability": None,
    }
    assert os.listdir(tmp_path / "h0") == []


def test_tool_missing_from_path(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A PATH that holds git but not python3 ends the run before setup builds the
    repository, and teardown, with no agent made, still passes."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "git").symlink_to(str(shutil.which("git")))
    monkeypatch.setenv("PATH", str(bin_dir))
    builds: list[str] = []
    monkeypatch.setattr(
        agent_tools, "build_repo", lambda src, shape: builds.append(src)
    )
    codes, record = run(tmp_path, {"iterations": 1})

    assert (codes, builds, record["teardown"]) == ([3], [], "done")
    assert record["error"] == {
        "kind": "missing_dependency",
        "message": (
            "requirement python3 is not met on rank 0: install python3 and put it on "
            "PATH on every node"
        ),
        "rank": 0,
        "capability": None,
    }


def test_lowest_rank_lacking_a_tool_ends_every_rank(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1 lacks grep and rank 2 lacks python3, and every rank ends with rank
    1's error before rank 0 builds the repository."""
    lacks = {"rank1": "grep", "rank2": "python3"}
    real = shutil.which
    builds: list[str] = []

    def which(cmd: str, path: str | None = None) -> str | None:
        if lacks.get(threading.current_thread().name) == cmd:
            return None
        return real(cmd, path=path)

    monkeypatch.setattr(shutil, "which", which)
    monkeypatch.setattr(
        agent_tools, "build_repo", lambda src, shape: builds.append(src)
    )
    codes, record = run(tmp_path, {"iterations": 1}, world=3)

    assert (codes, builds) == ([3, 3, 3], [])
    assert record["error"] == {
        "kind": "missing_dependency",
        "message": (
            "requirement grep is not met on rank 1: install grep and put it on PATH "
            "on every node"
        ),
        "rank": 1,
        "capability": None,
    }


@pytest.mark.parametrize("agents", [1, 2])
def test_clones_start_together(agents: int, small: RepoShape, tmp_path: Path) -> None:
    """Every agent starts its clone at one start time, 2 ms plus 20 us per agent of
    the rank after the phase starts, also forked agents that the rank wakes in
    turn."""
    codes, record = run(tmp_path, {"iterations": 0, "agents_per_rank": agents})

    assert codes == [0]
    [startup] = record["phases"]
    start = utc_time(startup["started_at"])
    offsets = [utc_time(op["started_at"]) - start for op in startup["slow_ops"]]
    assert len(offsets) == agents
    assert min(offsets) >= timedelta(microseconds=2_000 + 20 * agents)


def test_forked_agents(small: RepoShape, tmp_path: Path) -> None:
    """Two agents in their own processes each clone once and run 3 turns. The
    rank's startup lag holds the agents' wait for their shared start time. The
    rank cannot count the IO of its agents' children. The steady raw doc pools
    both agents' children and turn latencies by class, and keeps each agent's
    think time and children's wait."""
    codes, record = run(tmp_path, {"iterations": 3, "agents_per_rank": 2})

    assert codes == [0]
    startup, steady = record["phases"]
    assert (startup["ops"], steady["ops"]) == (2, 6)
    assert startup["per_rank"][0]["start_lag_ns"] >= 2_000_000 + 20_000 * 2
    assert steady["per_rank"][0]["start_lag_ns"] > 0
    assert (steady["child"]["children"], steady["child"]["io"]) == (6, None)
    assert steady["child"]["io_unknown"] == (
        "rank 0: children of forked agent processes, which the rank's "
        "/proc/self/io does not count"
    )
    doc = raw_doc(tmp_path, 0)
    assert doc["agent_ops"] == [3, 3]
    assert children_by_class(doc) == doc["class_calls"]
    assert sum(children_by_class(doc).values()) == 6
    assert sum(sum(h["counts"].values()) for h in doc["class_latency"].values()) == 6
    assert doc["agent_think_ns"] == [0, 0]
    assert [isinstance(wait, int) for wait in doc["cpu"]["run_delay_ns"]] == [
        True,
        True,
    ]


def test_herds_and_spawn(small: RepoShape, tmp_path: Path) -> None:
    """After steady, one phase per herd class in class order and then spawn each
    time 2 calls of the one agent. Only the first call waits for the shared start
    time, `op_ns` holds the phase's latencies in call order, the edits of the edit
    herd reach verify's replay, and the summary counts each phase's rate in
    ops."""
    params = {"iterations": 2, "herd_classes": ["edit", "view"], "herd_ops": 2}
    codes, record = run(tmp_path, {**params, "spawn_control": True, "seed": 53})

    assert codes == [0]
    phases = record["phases"]
    assert [(p["name"], p["ops"], p["bytes"]) for p in phases] == [
        ("startup", 1, 3085),
        ("steady", 2, 0),
        ("op-view", 2, 0),
        ("op-edit", 2, 0),
        ("spawn", 2, 0),
    ]
    assert [p["child"]["exit_codes"] for p in phases[2:]] == [{"0": 2}] * 3
    for phase in phases[2:]:
        doc = raw_doc(tmp_path, 0, phase["name"])
        assert doc["go_miss_ns"]["n"] == 1
        assert len(doc["burst_ns"]) == 1
        [op_ns] = doc["op_ns"]
        assert len(op_ns) == 2
        assert max(op_ns) == phase["latency"]["max_ns"]
        assert doc["burst_ns"][0] >= op_ns[0]
    assert raw_doc(tmp_path, 0, "startup")["go_miss_ns"]["n"] == 1
    rows = build_summary([RunRecord.model_validate(record)]).phases
    assert [(r.phase, r.rate_kind) for r in rows][2:] == [
        ("op-view", "ops"),
        ("op-edit", "ops"),
        ("spawn", "ops"),
    ]


def test_rate_labels() -> None:
    phases = ("startup", "steady", "op-view", "op-test", "spawn", "cleanup")
    assert [rate_label("agent.tools", phase) for phase in phases] == [
        "starts/s",
        "turns/s",
        "calls/s",
        "calls/s",
        "spawns/s",
        "removals/s",
    ]


@pytest.mark.parametrize(
    ("extra", "stages"),
    [
        ({}, ["verify"]),
        ({"cleanup": True}, ["steady"]),
        ({"cleanup": True, "iterations": 0}, ["startup"]),
    ],
)
def test_read_set_stages(
    extra: dict[str, Any],
    stages: list[str],
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The workspaces are named as read where they are checked: in verify, or
    with cleanup in the phase before the cleanup, startup when there are no
    turns, and the run passes."""
    read_sets: list[str] = []
    real_setup = AgentToolsScenario.setup

    def setup(self: AgentToolsScenario, ctx: RunContext, params: Any) -> None:
        real_setup(self, ctx, params)
        read_sets.extend(ctx.read_sets)

    monkeypatch.setattr(AgentToolsScenario, "setup", setup)
    codes, _ = run(tmp_path, {"iterations": 1, **extra})

    assert codes == [0]
    assert sorted(read_sets) == stages


def _cleanup_rm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lines: Sequence[tuple[str, str | None]],
    *,
    name: str | None = None,
    verb: str = "cannot remove",
    end: str = "exit 1",
) -> Path:
    rm = shutil.which("rm")
    assert rm is not None
    shims = tmp_path / "shims"
    shims.mkdir()
    shim = shims / "rm"
    program = '"$0"' if name is None else shlex.quote(name)
    if verb == "can't remove":
        fmt = "%s: %s '%s': %s\\n"
        path = '"$entry"'
    else:
        fmt = "%s: %s %s: %s\\n"
        path = '"$(ls -d --quoting-style=shell-escape-always -- "$entry")"'
    diagnostic = ""
    for leaf, reason in lines:
        diagnostic += f'entry="$dir"/{shlex.quote(leaf)}\ntouch "$entry" || exit $?\n'
        if reason is not None:
            diagnostic += (
                f"printf {shlex.quote(fmt)} {program} {shlex.quote(verb)} "
                f"{path} {shlex.quote(reason)} >&2\n"
            )
    shim.write_text(
        "#!/bin/sh\n"
        f'{shlex.quote(rm)} "$@" || exit $?\n'
        'dir="$2/keep"\n'
        'mkdir -p "$dir" || exit $?\n'
        f"{diagnostic}{end}\n"
    )
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{shims}:{os.environ['PATH']}")
    return shim


@pytest.mark.parametrize(
    ("leaf", "reason", "quoted", "name", "verb"),
    [
        pytest.param(
            "t",
            "Device or resource busy",
            "'{tmp}/t/{rest}'",
            None,
            "cannot remove",
            id="busy",
        ),
        pytest.param(
            "t",
            "Directory not empty",
            "'{tmp}/t/{rest}'",
            None,
            "cannot remove",
            id="not-empty",
        ),
        pytest.param(
            "donnée",
            "Device or resource busy",
            r"'{tmp}/donn'$'\303\251''e/{rest}'",
            None,
            "cannot remove",
            id="non-ascii",
        ),
        pytest.param(
            "it's",
            "Directory not empty",
            '"{tmp}/it\'s/{rest}"',
            None,
            "cannot remove",
            id="apostrophe",
        ),
        pytest.param(
            "t",
            "Device or resource busy",
            "'{tmp}/t/{rest}'",
            "rm",
            "cannot remove",
            id="uutils-busy",
        ),
        pytest.param(
            "t",
            "Resource busy",
            "'{tmp}/t/{rest}'",
            "rm",
            "can't remove",
            id="busybox-musl",
        ),
        pytest.param(
            "a\x85b",
            "Directory not empty",
            "'{tmp}/a\x85b/{rest}'",
            "rm",
            "can't remove",
            id="busybox-nel",
        ),
    ],
)
@pytest.mark.parametrize(("agents", "codes"), [(1, {"1": 1}), (2, {"1": 2})])
def test_cleanup_counts_leftovers(
    agents: int,
    codes: dict[str, int],
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    leaf: str,
    reason: str,
    quoted: str,
    name: str | None,
    verb: str,
) -> None:
    """A busy entry or non-empty directory left in each agent's workspace makes
    its removal exit 1, which the cleanup counts with the first line of the first
    agent's rm, in the words of GNU coreutils, uutils coreutils, or BusyBox,
    whatever its quoting of the path. The rank counts what is left, also of
    forked agents."""
    target = tmp_path / leaf
    target.mkdir()
    shim = _cleanup_rm(tmp_path, monkeypatch, [("f", reason)], name=name, verb=verb)
    params = {"iterations": 2, "cleanup": True}
    ends, record = run(
        tmp_path, {**params, "agents_per_rank": agents}, target=str(target)
    )

    rest = f"prism-{record['run_id']}/agent0/ws/keep/f"
    left = str(target / rest)
    witness_path = quoted.format(tmp=tmp_path, rest=rest)
    assert ends == [0]
    assert record["phases"][-1]["child"]["exit_codes"] == codes
    assert raw_doc(tmp_path, 0, "cleanup") == {
        "cleanup_left": {"files": agents, "dirs": 2 * agents, "first": left},
        "cleanup_witness": f"{name or shim}: {verb} {witness_path}: {reason}",
    }


@pytest.mark.parametrize("agents", [1, 2], ids=["in-process", "forked"])
@pytest.mark.parametrize(
    ("lines", "name", "end", "reply"),
    [
        pytest.param(
            [("f", "Input/output error")],
            None,
            "exit 1",
            "exited 1\n{shim}: cannot remove '{ws}/keep/f': Input/output error",
            id="eio",
        ),
        pytest.param([("f", None)], None, "exit 1", "exited 1", id="no-line"),
        pytest.param(
            [("f", "Device or resource busy")],
            None,
            "kill -TERM $$",
            "exited -15\n{shim}: cannot remove '{ws}/keep/f': Device or resource busy",
            id="killed",
        ),
        pytest.param(
            [("f", "Device or resource busy")],
            None,
            "sleep 5 & exit 1",
            "exited 1, and a process it started still holds its output 0.1 s later",
            id="held",
        ),
        pytest.param(
            [("f", "Device or resource busy"), ("g", "Input/output error")],
            None,
            "exit 1",
            "exited 1\n{shim}: cannot remove '{ws}/keep/f': Device or resource busy\n"
            "{shim}: cannot remove '{ws}/keep/g': Input/output error",
            id="busy-then-eio",
        ),
        pytest.param(
            [("f", "Device or resource busy")],
            "mv",
            "exit 1",
            "exited 1\nmv: cannot remove '{ws}/keep/f': Device or resource busy",
            id="other-name",
        ),
    ],
)
def test_cleanup_rejects_unattributed_rm_failure(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lines: Sequence[tuple[str, str | None]],
    name: str | None,
    end: str,
    reply: str,
    agents: int,
) -> None:
    """An IO error even after a busy entry, a line naming another program, no
    line, a signal, or output a process rm started still holds fails the run."""
    monkeypatch.setattr(child, "_DRAIN_S", 0.1)
    shim = _cleanup_rm(tmp_path, monkeypatch, lines, name=name, end=end)
    params = {"iterations": 1, "cleanup": True, "agents_per_rank": agents}
    codes, record = run(tmp_path, params)

    def removal(agent: int) -> str:
        ws = tmp_path / "t" / f"prism-{record['run_id']}" / f"agent{agent}/ws"
        return f"{shim} -rf {ws} " + reply.format(shim=shim, ws=ws)

    message = removal(0)
    if agents == 2:
        message = (
            f"agent process 0 of rank 0: {message}; also failed, scenario_error: "
            f"agent process 1 of rank 0: {removal(1)}"
        )
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "scenario_error",
            "message": message,
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root removes a file of mode 0500")
@pytest.mark.parametrize("agents", [1, 2], ids=["in-process", "forked"])
def test_cleanup_permission_denied_fails_the_run(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agents: int,
) -> None:
    """A mode-0500 directory keeps its file and makes rm report permission denied."""
    kept = []

    def keep(ws: Path) -> None:
        path = ws / "keep"
        path.mkdir()
        (path / "f").write_bytes(b"x")
        path.chmod(0o500)
        kept.append(path)

    real_teardown = AgentToolsScenario.teardown

    def teardown(self: AgentToolsScenario, *args: Any) -> None:
        for path in kept:
            path.chmod(0o700)
        real_teardown(self, *args)

    before(monkeypatch, "cleanup", keep)
    monkeypatch.setattr(AgentToolsScenario, "teardown", teardown)
    params = {"iterations": 1, "cleanup": True, "agents_per_rank": agents}
    codes, record = run(tmp_path, params)

    [path] = kept
    rm = shutil.which("rm")
    prefix = "agent process 0 of rank 0: " if agents == 2 else ""
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "scenario_error",
            "message": (
                f"{prefix}{rm} -rf {path.parent} exited 1\n"
                f"{rm}: cannot remove '{path}/f': Permission denied"
            ),
            "rank": 0,
            "capability": None,
        },
    )


def test_cleanup_fails_on_another_exit(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A removal that exits other than 0 or 1 fails the run, even when its lines
    report a busy entry."""
    shim = _cleanup_rm(
        tmp_path, monkeypatch, [("f", "Device or resource busy")], end="exit 2"
    )
    codes, record = run(tmp_path, {"iterations": 1, "cleanup": True})

    ws = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}" / "agent0/ws")
    assert codes == [4]
    assert record["error"]["kind"] == "scenario_error"
    assert record["error"]["message"] == (
        f"{shim} -rf {ws} exited 2\n"
        f"{shim}: cannot remove '{ws}/keep/f': Device or resource busy"
    )


def test_herd_gap_spaces_the_starts(small: RepoShape, tmp_path: Path) -> None:
    """With a gap of 60 ms call i of a herd waits until the shared start time plus
    i gaps, and every call keeps its go miss and burst."""
    params = {"iterations": 0, "herd_classes": ["list"], "herd_ops": 2}
    codes, record = run(tmp_path, {**params, "herd_gap_ms": 60})

    assert codes == [0]
    herd = record["phases"][1]
    start = utc_time(herd["started_at"])
    offsets = sorted(utc_time(op["started_at"]) - start for op in herd["slow_ops"])
    assert offsets[0] >= timedelta(microseconds=2_020)
    assert offsets[1] >= timedelta(microseconds=62_020)
    doc = raw_doc(tmp_path, 0, "op-list")
    assert (doc["go_miss_ns"]["n"], len(doc["burst_ns"])) == (2, 2)


def test_forked_herd_agents(small: RepoShape, tmp_path: Path) -> None:
    """Two forked agents each run a herd call. The rank's start lag is the later
    end of the agents' waits for the start time, `op_ns` holds each agent's
    latency, and the burst is the later of the two calls' ends."""
    params = {"iterations": 0, "agents_per_rank": 2, "herd_classes": ["test"]}
    codes, record = run(tmp_path, params)

    assert codes == [0]
    herd = record["phases"][1]
    assert (herd["name"], herd["ops"]) == ("op-test", 2)
    doc = raw_doc(tmp_path, 0, "op-test")
    assert herd["per_rank"][0]["start_lag_ns"] == (
        2_000_000 + 20_000 * 2 + doc["go_miss_ns"]["max"]
    )
    assert doc["go_miss_ns"]["n"] == 2
    assert [len(ops) for ops in doc["op_ns"]] == [1, 1]
    assert doc["burst_ns"][0] >= max(ops[0] for ops in doc["op_ns"])


def test_herd_warmup_runs_between_windows(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each round of the warm-up runs the herd's calls untimed in the workspace
    after steady's window and before the herd's, and no other phase warms."""
    log: list[str | tuple[str, bool]] = []
    real_child = child.run_child
    real_phase = AgentToolsScenario.run_phase

    def logged(argv: list[str], *args: Any, **kwargs: Any) -> Any:
        timed = len(args) > 1 and args[1] is not None
        log.append((argv[-1], timed))
        return real_child(argv, *args, **kwargs)

    def phase_logged(self: AgentToolsScenario, phase: PhaseSpec, *args: Any) -> None:
        log.append(phase.name)
        real_phase(self, phase, *args)

    monkeypatch.setattr(agent_tools, "run_child", logged)
    monkeypatch.setattr(AgentToolsScenario, "run_phase", phase_logged)
    params = {"iterations": 1, "herd_classes": ["view"], "herd_ops": 3}
    codes, _ = run(tmp_path, {**params, "herd_warmup": 2, "spawn_control": True})

    assert codes == [0]
    views = [
        "cat p000/t0001.txt",
        "cat p000/t0001.txt",
        "sed -n 1,40p p002/p002/__init__.py",
    ]
    seen = [e for e in log if isinstance(e, str) or e[0] in views]
    assert seen == [
        "startup",
        "steady",
        *[(cmd, False) for cmd in views] * 2,
        "op-view",
        *[(cmd, True) for cmd in views],
        "spawn",
    ]


def test_turns_are_one_child(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn is one child in the turn's span, as `run_child` times it, so its
    cleanup falls outside the span."""
    timed: list[bool] = []
    real_child = child.run_child

    def logged(argv: list[str], *args: Any, **kwargs: Any) -> Any:
        if argv[0] == agent_tools.TOOLS["sh"]:
            timed.append(args[1] is not None)
        return real_child(argv, *args, **kwargs)

    monkeypatch.setattr(agent_tools, "run_child", logged)
    codes, _ = run(tmp_path, {"iterations": 3, "cleanup": True})

    assert codes == [0]
    assert timed == [True] * 3


def test_failed_herd_call_names_the_phase(
    small: RepoShape, tmp_path: Path, mix_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A herd search that finds nothing where the plan holds a token fails the
    run, naming the agent, the phase, the call, and the command."""
    install_mix(mix_dir, "searches", {"search": {"shell": 1}})
    real = agent_tools.ToolCall

    def no_token(*args: Any) -> ToolCall:
        found = real(*args)
        return replace(found, command=found.command.replace("zq", "zz"))

    monkeypatch.setattr(agent_tools, "ToolCall", no_token)
    params = {"mix": "searches", "iterations": 0, "herd_classes": ["search"]}
    codes, record = run(tmp_path, params)

    assert codes == [4]
    assert record["error"]["message"] == (
        "agent 0 op-search call 0 (search): /bin/sh -c 'grep -rn '\"'\"'--include=*.py'"
        "\"'\"' zz5e02ea85 .' exited 1"
    )


def flip(path: Path) -> None:
    data = path.read_bytes()
    path.write_bytes(data.replace(b"-", b"+", 1))


@pytest.mark.parametrize(
    ("extra", "step", "fault", "message"),
    [
        (
            {},
            "steady",
            lambda ws: flip(ws / "p002/p001/__init__.py"),
            (
                "agent 0 turn 1 call 0 (view) sed -n 1,40p p002/p001/__init__.py: output "
                "differs from the replay of the repository and the agent's edits"
            ),
        ),
        (
            {},
            "verify",
            lambda ws: flip(ws / "p002/p001/__init__.py"),
            (
                "agent 0: {ws}/p002/p001/__init__.py differs from the repository with "
                "the agent's edits (blake2b)"
            ),
        ),
        (
            {},
            "verify",
            lambda ws: (ws / "p000/t0000.txt").unlink(),
            "agent 0: {ws}/p000/t0000.txt is missing",
        ),
        (
            {},
            "verify",
            lambda ws: (ws / "p001/notes.txt").write_bytes(b""),
            (
                "agent 0: git status lists {ws}/p001/notes.txt as ??, which no planned "
                "edit gives"
            ),
        ),
        (
            {"iterations": 16},
            "verify",
            lambda ws: workflow.run_git(
                *("-C", str(ws), "-c", "user.name=t", "-c", "user.email=t@t"),
                *("commit", "-qam", "x"),
            ),
            (
                "agent 0: git status does not list {ws}/m0000.py as M, which a "
                "planned edit gives"
            ),
        ),
        (
            {"herd_classes": ["view"]},
            "op-view",
            lambda ws: (ws / "p002/t0000.txt").write_bytes(b"changed\n"),
            (
                "agent 0 op-view call 0 (view) sed -n 1,40p p002/t0000.txt: output "
                "differs from the replay of the repository and the agent's edits"
            ),
        ),
        (
            {"agents_per_rank": 2},
            "verify",
            lambda ws: flip(ws / "p002/p001/__init__.py"),
            (
                "agent 0: {ws}/p002/p001/__init__.py differs from the repository with "
                "the agent's edits (blake2b)"
            ),
        ),
        (
            {"cleanup": True},
            "steady",
            lambda ws: flip(ws / "p002/p001/__init__.py"),
            (
                "agent 0 turn 1 call 0 (view) sed -n 1,40p p002/p001/__init__.py: output "
                "differs from the replay of the repository and the agent's edits"
            ),
        ),
        (
            {"cleanup": True, "agents_per_rank": 2},
            "steady",
            lambda ws: flip(ws / "p002/p001/__init__.py"),
            (
                "agent 0 turn 1 call 0 (view) sed -n 1,40p p002/p001/__init__.py: output "
                "differs from the replay of the repository and the agent's edits"
            ),
        ),
    ],
)
def test_verify_names_what_differs(
    extra: dict[str, Any],
    step: str,
    fault: Callable[[Path], None],
    message: str,
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file of agent 0's workspace changed before steady or a herd phase changes
    what a view of it prints, and verify names that call. Changed, removed, or added before
    verify, or an edit committed, verify names the file, also from a forked
    agent. With cleanup the check before the cleanup names the call, also in a
    forked agent."""
    before(monkeypatch, step, fault)
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53, **extra})

    ws = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}" / "agent0/ws")
    assert codes == [4]
    assert record["error"]["kind"] == "verify_mismatch"
    assert record["error"]["message"] == message.format(ws=ws)


WORKSPACE_PACK_MISMATCH = (
    "{ws}/.git/objects/pack/{pack} differs from what setup wrote to "
    "{hub}/objects/pack/{pack} (blake2b)"
)
GIT_STATUS_FAILURE = "{git} status --porcelain exited 128"


@pytest.mark.parametrize(
    ("extra", "damage"),
    [
        pytest.param({}, "overwrite", id="in-process"),
        pytest.param({"agents_per_rank": 2}, "overwrite", id="forked"),
        pytest.param({"cleanup": True}, "overwrite", id="cleanup"),
        pytest.param(
            {"cleanup": True, "agents_per_rank": 2}, "overwrite", id="cleanup-forked"
        ),
        pytest.param({}, "none", id="untouched"),
        pytest.param({}, "delete", id="missing-pack"),
    ],
)
def test_a_workspace_git_file_is_judged_against_the_hub(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: dict[str, Any],
    damage: str,
) -> None:
    """Verify and the check before cleanup name a clone's missing or changed
    pack and the corresponding hub pack."""
    setup = AgentToolsScenario.setup
    verify_agent = AgentToolsScenario._verify_agent
    pack_name: str

    def find_pack(
        self: AgentToolsScenario, ctx: RunContext, params: AgentToolsParams
    ) -> None:
        nonlocal pack_name
        setup(self, ctx, params)
        [pack] = Path(self._hub, "objects/pack").glob("*.pack")
        pack_name = pack.name

    def damaged(
        self: AgentToolsScenario, check: Check, agent: _Agent, *args: Any, **kw: Any
    ) -> None:
        if agent.g == 0:
            git_dir = Path(agent.ws, ".git")
            if damage == "overwrite":
                overwrite_pack(git_dir)
            elif damage == "delete":
                (git_dir / "objects/pack" / pack_name).unlink()
        verify_agent(self, check, agent, *args, **kw)

    monkeypatch.setattr(AgentToolsScenario, "setup", find_pack)
    monkeypatch.setattr(AgentToolsScenario, "_verify_agent", damaged)
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53, **extra})

    error = record["error"]
    if damage == "none":
        assert (codes, error) == ([0], None)
        return
    assert codes == [4], error
    root = tmp_path / "t" / f"prism-{record['run_id']}"
    ws = os.path.realpath(root / "agent0/ws")
    hub = root / "hub.git"
    git = shlex.quote(str(shutil.which("git")))
    if damage == "delete":
        rel = f"objects/pack/{pack_name}"
        message = f"{ws}/.git/{rel} is missing, setup wrote {hub}/{rel}"
    else:
        message = WORKSPACE_PACK_MISMATCH.format(ws=ws, pack=pack_name, hub=hub)
    status = GIT_STATUS_FAILURE.format(git=git)
    assert (error["kind"], error["message"].splitlines()[0]) == (
        "verify_mismatch",
        f"{message}; rank 0 also failed, scenario_error: {status}",
    )


@pytest.fixture
def workspace_git_reads(monkeypatch: pytest.MonkeyPatch) -> Callable[[], int]:
    """Count HEAD and the regular files under the hub's objects after setup."""
    setup = AgentToolsScenario.setup
    kept: int

    def count(
        self: AgentToolsScenario, ctx: RunContext, params: AgentToolsParams
    ) -> None:
        nonlocal kept
        setup(self, ctx, params)
        kept = 1 + sum(path.is_file() for path in Path(self._hub, "objects").rglob("*"))

    monkeypatch.setattr(AgentToolsScenario, "setup", count)
    return lambda: kept


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
def test_an_unreadable_workspace_git_file_skips_git_status(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workspace_git_reads: Callable[[], int],
) -> None:
    """Verify counts an unreadable Git file and skips the workspace's git status."""
    setup = AgentToolsScenario.setup
    files: int

    def count_files(
        self: AgentToolsScenario, ctx: RunContext, params: AgentToolsParams
    ) -> None:
        nonlocal files
        setup(self, ctx, params)
        tracked = sum(path.is_file() for path in (ctx.workdir / "src").rglob("*"))
        files = tracked + workspace_git_reads()

    monkeypatch.setattr(AgentToolsScenario, "setup", count_files)
    before(monkeypatch, "verify", lambda ws: (ws / ".git/HEAD").chmod(0))
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53})

    ws = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}" / "agent0/ws")
    error = record["error"]
    assert (codes, error["kind"], error["message"]) == (
        [4],
        "scenario_error",
        (
            f"verify faults: open EACCES 1, first verify: open of {ws}/.git/HEAD "
            f"raised EACCES; {files - 1} of {files} files checked"
        ),
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
def test_verify_counts_a_file_it_cannot_read(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workspace_git_reads: Callable[[], int],
) -> None:
    """A workspace file that verify cannot open is a storage error, not a
    difference, and verify checks every other file."""
    before(monkeypatch, "verify", lambda ws: (ws / "p000/t0000.txt").chmod(0))
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53})

    ws = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}" / "agent0/ws")
    assert codes == [4]
    assert record["error"]["kind"] == "scenario_error"
    assert record["error"]["message"] == (
        f"verify faults: open EACCES 1, first verify: open of {ws}/p000/t0000.txt "
        f"raised EACCES; {12 + workspace_git_reads()} of "
        f"{13 + workspace_git_reads()} files checked"
    )


def test_verify_counts_each_planned_read_after_a_raise_as_skipped(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workspace_git_reads: Callable[[], int],
) -> None:
    """Verify's read of agent 0's second workspace file meets EIO and its read of
    the fourth raises EMFILE. The run fails with the raise, and the EIO follows as
    the rank's note with the 2 files it checked of all that verify plans, the
    file whose read raised and every planned read after it counted as skipped."""

    def workspace(path: str) -> bool:
        return "/agent0/ws/" in path

    helper = "read_digest_and_close"
    fail_on_call(monkeypatch, agent_tools, helper, 2, "fault", workspace)
    read = fail_on_call(monkeypatch, agent_tools, helper, 4, "EMFILE", workspace)
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53})

    error = record["error"]
    assert (codes, error["kind"], error["message"], len(read)) == (
        [4],
        "scenario_error",
        (
            f"open of {read[3]} {EMFILE_WORDS}; rank 0 also failed, scenario_error: "
            f"verify faults: read EIO 1, first verify: read of {read[1]} raised EIO; "
            f"2 of {13 + workspace_git_reads()} files checked"
        ),
        4,
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
@pytest.mark.parametrize(("agents", "checked"), [(1, 12), (2, 25)])
def test_a_check_before_the_cleanup_names_its_phase_as_the_reader(
    agents: int,
    checked: int,
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workspace_git_reads: Callable[[], int],
) -> None:
    """Under `cleanup=true` agent 0 checks its workspace after the window of phase
    steady and cannot open a workspace file there. The run fails with `io_error`,
    a storage error of that phase, whose words name steady as the stage and as
    the reader, also from a forked agent."""
    check_agent = AgentToolsScenario._verify_agent

    def unreadable(
        self: AgentToolsScenario,
        check: Check,
        agent: Any,
        where: str,
        params: AgentToolsParams,
    ) -> None:
        if agent.g == 0:
            Path(agent.ws, "p000/t0000.txt").chmod(0)
        check_agent(self, check, agent, where, params)

    monkeypatch.setattr(AgentToolsScenario, "_verify_agent", unreadable)
    params = {"iterations": 4, "seed": 53, "cleanup": True, "agents_per_rank": agents}
    codes, record = run(tmp_path, params)

    ws = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}" / "agent0/ws")
    total_checked = checked + agents * workspace_git_reads()
    assert (codes, record["error"]["kind"]) == ([4], "io_error"), record["error"]
    assert record["error"]["message"] == (
        f"steady faults: open EACCES 1, first steady: open of {ws}/p000/t0000.txt "
        f"raised EACCES; {total_checked} of {total_checked + 1} files checked"
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
@pytest.mark.parametrize("agents", [1, 2], ids=["in-process", "forked"])
def test_a_judge_after_a_failed_warmup_run_names_the_phase_before_as_the_reader(
    agents: int,
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workspace_git_reads: Callable[[], int],
) -> None:
    """Agent 0's first op-view warmup run raises, and its judge cannot open a
    workspace file. The warmup runs after the window of phase steady, so the
    storage error names steady as the stage and as the reader, also when the
    rank judges a forked agent, and the run's error leads it."""
    fail_call(monkeypatch, "op-view", 0)
    check_agent = AgentToolsScenario._verify_agent

    def unreadable(
        self: AgentToolsScenario, check: Check, agent: _Agent, *args: Any, **kwargs: Any
    ) -> None:
        if agent.g == 0:
            Path(agent.ws, "p000/t0000.txt").chmod(0)
        check_agent(self, check, agent, *args, **kwargs)

    monkeypatch.setattr(AgentToolsScenario, "_verify_agent", unreadable)
    params = {
        "iterations": 4,
        "seed": 53,
        "herd_classes": ["view"],
        "herd_warmup": 1,
        "agents_per_rank": agents,
    }
    codes, record = run(tmp_path, params)

    ws = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}" / "agent0/ws")
    assert (codes, record["error"]["kind"]) == ([4], "scenario_error"), record["error"]
    assert record["error"]["message"] == (
        "planted call failure; rank 0 also failed, io_error: steady faults: "
        f"open EACCES 1, first steady: open of {ws}/p000/t0000.txt raised EACCES; "
        f"{12 + workspace_git_reads()} of {13 + workspace_git_reads()} files checked"
    )


def close_eio(
    monkeypatch: pytest.MonkeyPatch, module: object, helper: str, path: str
) -> None:
    """Make the close after each read of `path` by `module`'s `helper` fail with
    EIO."""
    real = getattr(module, helper)

    def read(at: str | Path) -> tuple[bytes | Fault, Fault | None]:
        got, shut = real(at)
        return (got, Fault("close", "EIO", path)) if str(at) == path else (got, shut)

    monkeypatch.setattr(module, helper, read)


def cut_session(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    """Make each read of `path` by the home's `read_whole_and_close` fail with EIO
    after one zero byte, which no session file starts with."""

    def read(at: str | Path) -> tuple[bytes | Fault, Fault | None]:
        got, shut = read_whole_and_close(at)
        if str(at) != path:
            return got, shut
        cut = CutRead("read", "EIO", path)
        cut.held = b"\0"
        return cut, shut

    monkeypatch.setattr(home, "read_whole_and_close", read)


def stat_eio(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    """Make each stat of `path` by the home's `stat_size` fail with EIO."""
    monkeypatch.setattr(
        home,
        "stat_size",
        lambda at: Fault("stat", "EIO", path) if str(at) == path else stat_size(at),
    )


SESSION = "{run}/harness/sessions/agent0.jsonl"
"""Agent 0's session file under the harness home of the run directory `run`."""


@pytest.mark.parametrize(
    ("plant", "kind", "words", "unread"),
    [
        pytest.param(
            lambda mp, agent: close_eio(
                mp, agent_tools, "read_digest_and_close", f"{agent.ws}/p000/t0000.txt"
            ),
            "io_error",
            "steady faults: close EIO 1, first steady: close of "
            "{run}/agent0/ws/p000/t0000.txt raised EIO",
            0,
            id="workspace-close",
        ),
        pytest.param(
            lambda mp, agent: os.chmod(agent.home.transcript, 0),
            "io_error",
            "steady faults: open EACCES 1, first steady: open of "
            f"{SESSION} raised EACCES",
            1,
            id="session-open",
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root reads a file of mode 000"
            ),
        ),
        pytest.param(
            lambda mp, agent: close_eio(
                mp, home, "read_whole_and_close", agent.home.transcript
            ),
            "io_error",
            f"steady faults: close EIO 1, first steady: close of {SESSION} raised EIO",
            0,
            id="session-close",
        ),
        pytest.param(
            lambda mp, agent: cut_session(mp, agent.home.transcript),
            "verify_mismatch",
            f"{SESSION} differs before read of {SESSION} raised EIO; steady faults: "
            f"read EIO 1, first steady: read of {SESSION} raised EIO",
            0,
            id="session-cut",
        ),
        pytest.param(
            lambda mp, agent: stat_eio(mp, f"{agent.home.state}.tmp"),
            "io_error",
            "steady faults: stat EIO 1, first steady: stat of "
            "{run}/harness/agent0/state.json.tmp raised EIO",
            0,
            id="state-temp-stat",
        ),
    ],
)
def test_a_home_or_close_fault_before_the_cleanup_names_its_phase_as_the_reader(
    plant: Callable[[pytest.MonkeyPatch, Any], None],
    kind: str,
    words: str,
    unread: int,
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workspace_git_reads: Callable[[], int],
) -> None:
    """Under `cleanup=true` and `harness=home` agent 0 checks its workspace and its
    harness home after the window of phase steady, and there meets a failed
    close of a workspace file, a session file it cannot open, a failed close of
    that file, a read of it that fails after a byte no session file starts
    with, or a failed stat of the temporary state file. Each fault's words name
    steady as the reader."""
    check_agent = AgentToolsScenario._verify_agent

    def planted(
        self: AgentToolsScenario,
        check: Check,
        agent: Any,
        where: str,
        params: AgentToolsParams,
    ) -> None:
        if agent.g == 0:
            plant(monkeypatch, agent)
        check_agent(self, check, agent, where, params)

    monkeypatch.setattr(AgentToolsScenario, "_verify_agent", planted)
    params = {"iterations": 4, "seed": 53, "cleanup": True, "harness": "home"}
    codes, record = run(tmp_path, params)

    run_dir = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}")
    assert (codes, record["error"]["kind"]) == ([4], kind), record["error"]
    total = 20 + workspace_git_reads()
    assert record["error"]["message"] == (
        f"{words.format(run=run_dir)}; {total - unread} of {total} files checked"
    )


def test_a_forked_agent_counts_its_turns_and_its_check_before_the_cleanup_once(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workspace_git_reads: Callable[[], int],
) -> None:
    """Under `cleanup=true` and `harness=home` each of 2 forked agents judges the
    hook outputs and state read of its 4 turns in steady, and its workspace and
    its harness home after the window of steady, with one check of steady in its
    own process. Agent 0's close of a workspace file fails there, and the words
    count each agent's 4 turns, 13 tracked files, `.git` reads, and 3 home reads
    once."""
    check_agent = AgentToolsScenario._verify_agent

    def planted(
        self: AgentToolsScenario,
        check: Check,
        agent: Any,
        where: str,
        params: AgentToolsParams,
    ) -> None:
        if agent.g == 0:
            path = f"{agent.ws}/p000/t0000.txt"
            close_eio(monkeypatch, agent_tools, "read_digest_and_close", path)
        check_agent(self, check, agent, where, params)

    monkeypatch.setattr(AgentToolsScenario, "_verify_agent", planted)
    params = {
        "iterations": 4,
        "seed": 53,
        "cleanup": True,
        "harness": "home",
        "agents_per_rank": 2,
    }
    codes, record = run(tmp_path, params)

    run_dir = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}")
    total = 40 + 2 * workspace_git_reads()
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "io_error",
            "message": (
                f"steady faults: close EIO 1, first steady: close of {run_dir}/agent0"
                f"/ws/p000/t0000.txt raised EIO; {total} of {total} files checked"
            ),
            "rank": 0,
            "capability": None,
        },
    )


def kill_in_verify(monkeypatch: pytest.MonkeyPatch, dead: int) -> None:
    """Make forked agent `dead`'s process die by SIGKILL when it verifies."""
    verify_agent = AgentToolsScenario._verify_agent

    def die(
        self: AgentToolsScenario,
        check: Any,
        agent: Any,
        where: str,
        params: AgentToolsParams,
    ) -> None:
        if agent.g == dead:
            os.kill(os.getpid(), signal.SIGKILL)
        verify_agent(self, check, agent, where, params)

    monkeypatch.setattr(AgentToolsScenario, "_verify_agent", die)


@pytest.mark.parametrize("dead", [0, 1])
def test_forked_mismatch_outranks_an_agent_that_died(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dead: int
) -> None:
    """Of 2 forked agents one dies before it answers verify and the other's
    workspace holds a changed file, in either agent order: the run fails with
    the `verify_mismatch`, followed by the death."""
    bad = 1 - dead
    kill_in_verify(monkeypatch, dead)
    before(
        monkeypatch,
        "verify",
        lambda ws: flip(ws.parent.parent / f"agent{bad}/ws/p002/p001/__init__.py"),
    )
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53, "agents_per_rank": 2})

    work = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}")
    differs = re.escape(
        f"agent {bad}: {work}/agent{bad}/ws/p002/p001/__init__.py differs from the "
        "repository with the agent's edits (blake2b)"
    )
    died = rf"agent process {dead} of rank 0 \(pid \d+\) died with signal 9 in verify"
    assert (codes, record["error"]["kind"]) == ([4], "verify_mismatch"), record
    assert re.fullmatch(
        rf"{differs}; rank 0 also failed, rank_lost: {died}",
        record["error"]["message"],
    ), record["error"]


@pytest.mark.parametrize("dead", [0, 1])
def test_reported_mismatch_outranks_an_agent_that_died_at_the_end(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dead: int
) -> None:
    """With cleanup, each forked agent checks its workspace in its report of
    phase steady. One agent dies before it reports and the other's check finds a
    change, in either agent order: the run fails with the
    `verify_mismatch`, a turn's output or a workspace file, followed by the
    death."""
    bad = 1 - dead
    share = AgentToolsScenario._steady_share

    def dies(self: AgentToolsScenario, agent: Any) -> dict[str, Any]:
        if agent.g == dead:
            os.kill(os.getpid(), signal.SIGKILL)
        return share(self, agent)

    monkeypatch.setattr(AgentToolsScenario, "_steady_share", dies)
    before(
        monkeypatch,
        "steady",
        lambda ws: flip(ws.parent.parent / f"agent{bad}/ws/p002/p001/__init__.py"),
    )
    params = {"iterations": 4, "seed": 53, "agents_per_rank": 2, "cleanup": True}
    codes, record = run(tmp_path, params)

    died = rf"agent process {dead} of rank 0 \(pid \d+\) died with signal 9 in phase "
    assert (codes, record["error"]["kind"]) == ([4], "verify_mismatch"), record
    assert re.fullmatch(
        rf"agent {bad}[ :].* differs from the (replay of the )?repository .*; rank 0 "
        rf"also failed, rank_lost: {died}steady",
        record["error"]["message"],
    ), record["error"]


def test_agent_dead_before_its_report_keeps_no_partial_steady_doc(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A forked agent that dies after phase steady, before it reports, fails the
    run with its death, kind `rank_lost`, and the rank keeps no steady raw doc
    built from the other agent's share alone."""
    share = AgentToolsScenario._steady_share

    def dies(self: AgentToolsScenario, agent: Any) -> dict[str, Any]:
        if agent.g == 1:
            os.kill(os.getpid(), signal.SIGKILL)
        return share(self, agent)

    monkeypatch.setattr(AgentToolsScenario, "_steady_share", dies)
    codes, record = run(tmp_path, {"iterations": 2, "agents_per_rank": 2})

    assert (codes, record["error"]["kind"]) == ([4], "rank_lost"), record
    assert re.fullmatch(
        r"agent process 1 of rank 0 \(pid \d+\) died with signal 9 in phase steady",
        record["error"]["message"],
    ), record["error"]
    assert list((tmp_path / "out").glob("*-agent/r0-steady.json")) == []


@pytest.mark.integration
@pytest.mark.parametrize("how", ["ok", "send", "read"])
def test_steady_requires_current_reports(
    how: str,
    small: RepoShape,
    mix_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed END send or read leaves no steady file or keeper error. The two
    forked agents clone and run real tools, which can take more than 2 seconds."""
    install_mix(mix_dir, "views", {"view": {"shell": 1}})
    plant_end(monkeypatch, "steady", how)
    codes, record = run(
        tmp_path, {"iterations": 1, "agents_per_rank": 2, "mix": "views"}
    )

    if how == "ok":
        assert (codes, record["error"]) == ([0], None)
        assert raw_doc(tmp_path, 0)["agent_ops"] == [1, 1]
    else:
        assert (codes, record["error"]["kind"]) == ([4], "scenario_error")
        assert (
            record["error"]["message"]
            == {
                "send": "[Errno 105] planted first END send failure",
                "read": "[Errno 5] planted second END report read failure",
            }[how]
        )
        assert list((tmp_path / "out").glob("*-agent/r0-steady.json")) == []


def test_completed_phases_write_raw_files(small: RepoShape, tmp_path: Path) -> None:
    """A rank with one agent writes a raw file for each phase that completes."""
    params = {
        "agents_per_rank": 1,
        "iterations": 2,
        "herd_classes": ["view"],
        "cleanup": True,
    }
    codes, record = run(tmp_path, params)

    assert (codes, record["status"]) == ([0], "ok"), record["error"]
    raw_dir = tmp_path / "out" / f"{record['run_id']}-agent"
    assert sorted(path.name for path in raw_dir.iterdir()) == [
        "r0-cleanup.json",
        "r0-op-view.json",
        "r0-startup.json",
        "r0-steady.json",
    ]


def test_agents_that_died_in_verify_name_no_rank(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both forked agents of rank 0 die before they answer verify: agent 0's death
    leads, and agent 1's follows as `also failed, rank_lost: <words>`, naming no
    rank, since an agent's index is no rank."""
    kill_in_verify(monkeypatch, 0)
    kill_in_verify(monkeypatch, 1)
    codes, record = run(tmp_path, {"iterations": 2, "agents_per_rank": 2})

    died = r"agent process {} of rank 0 \(pid \d+\) died with signal 9 in verify"
    assert (codes, record["error"]["kind"]) == ([4], "rank_lost"), record
    assert re.fullmatch(
        died.format(0) + "; also failed, rank_lost: " + died.format(1),
        record["error"]["message"],
    ), record["error"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
def test_forked_agent_death_outranks_a_read_error(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workspace_git_reads: Callable[[], int],
) -> None:
    """Of 2 forked agents, agent 0 cannot open a workspace file in verify and agent
    1 dies before it answers: the run fails with the death, as a lost rank,
    followed by agent 0's storage error."""
    kill_in_verify(monkeypatch, 1)
    before(monkeypatch, "verify", lambda ws: (ws / "p000/t0000.txt").chmod(0))
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53, "agents_per_rank": 2})

    work = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}")
    total = 13 + workspace_git_reads()
    assert (codes, record["error"]["kind"]) == ([4], "rank_lost"), record
    assert re.fullmatch(
        r"agent process 1 of rank 0 \(pid \d+\) died with signal 9 in verify; "
        r"rank 0 also failed, scenario_error: verify faults: open EACCES 1, first "
        r"verify: "
        + re.escape(f"open of {work}/agent0/ws/p000/t0000.txt raised EACCES")
        + f"; {total - 1} of {total} files checked",
        record["error"]["message"],
    ), record["error"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
def test_forked_agent_read_error_keeps_another_agents_mismatch(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workspace_git_reads: Callable[[], int],
) -> None:
    """Of 2 forked agents, agent 0 cannot open a workspace file in verify and
    agent 1's workspace holds a changed file, so the run fails with agent 1's
    `verify_mismatch`, followed by the rank's verify faults, which count the
    reads of both agents: their files and agent 1's `git status`, which lists the
    change."""

    def fault(ws: Path) -> None:
        (ws / "p000/t0000.txt").chmod(0)
        flip(ws.parent.parent / "agent1/ws/p002/p001/__init__.py")

    before(monkeypatch, "verify", fault)
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53, "agents_per_rank": 2})

    work = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}")
    total = 27 + 2 * workspace_git_reads()
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        (
            f"agent 1: {work}/agent1/ws/p002/p001/__init__.py differs from the "
            "repository with the agent's edits (blake2b); verify faults: open "
            f"EACCES 1, first verify: open of {work}/agent0/ws/p000/t0000.txt "
            f"raised EACCES; {total - 1} of {total} files checked"
        ),
    )


def run_phases(
    scenario: AgentToolsScenario, ctx: RunContext, params: AgentToolsParams
) -> None:
    """Run each phase of a set-up scenario on its one rank, with the counter reads
    and calls the runner makes around it and no `/proc/stat` texts."""
    for phase in scenario.phases(params):
        before = {k: read() for k, read in ctx.counters.items()}
        rec = Recorder(
            ctx.clock, rank=0, name=phase.name, kind=phase.kind, t0_ns=CLOCK.now_ns()
        )
        scenario.run_phase(phase, ctx, params, rec)
        rec.finish(ctx.clock.now_ns())
        ctx.proc_stat[phase.name] = (None, None)
        ctx.counter_reads[phase.name] = {
            k: (v, ctx.counters[k]()) for k, v in before.items()
        }
        for call in [*ctx.deferred_calls, *ctx.next_calls]:
            call()
        ctx.deferred_calls.clear()
        ctx.next_calls.clear()


def test_agent_verify_wait_sees_a_lost_rank(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forked: list[int],
) -> None:
    """Forked agent 1 never answers verify, and the hub's liveness probe that setup
    gave the agents finds rank 1 lost, so the rank's verify ends with that
    `RankLost`, though no phase window holds the wait, and release reaps both
    agents."""
    lost = threading.Event()

    def check_alive(self: LocalComm) -> None:
        if lost.is_set():
            raise RankLost(1)

    verify_agent = AgentToolsScenario._verify_agent

    def hang(
        self: AgentToolsScenario,
        check: Check,
        agent: Any,
        where: str,
        params: AgentToolsParams,
    ) -> None:
        if agent.g == 1:
            # Blocks until release kills the agent.
            select.select([], [], [])
        verify_agent(self, check, agent, where, params)

    monkeypatch.setattr(LocalComm, "check_alive", check_alive)
    monkeypatch.setattr(workers, "HUB_CHECK_S", 0.05)
    monkeypatch.setattr(AgentToolsScenario, "_verify_agent", hang)
    params = small_params(
        iterations=1, agents_per_rank=2, think_scale=0, duration_s=None
    )
    ctx = RunContext(
        RankContext.resolve({}), LocalComm(), CLOCK, precise_sleep, tmp_path, "r1"
    )
    ctx.workdir.mkdir()
    scenario = AgentToolsScenario()
    scenario.setup(ctx, params)
    raised: list[BaseException] = []

    def verify() -> None:
        try:
            scenario.verify(ctx, params)
        except BaseException as err:  # noqa: BLE001, the test reads it
            raised.append(err)

    try:
        run_phases(scenario, ctx, params)
        lost.set()
        waiter = threading.Thread(target=verify, daemon=True)
        waiter.start()
        waiter.join(HANG_S)
    finally:
        scenario.release(ctx, params)
        scenario.teardown(ctx, params)

    assert [(type(err), str(err)) for err in raised] == [(RankLost, "lost rank 1")]
    assert len(forked) == 2
    for pid in forked:
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)


@pytest.mark.parametrize("absent", [False, True], ids=["read-enoent", "missing"])
def test_verify_home_state_distinguishes_read_error_from_missing_name(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, absent: bool
) -> None:
    """A removed home state file is wrong data, `<state> is missing`. An ENOENT
    of the read of the open state file is a storage fault, which fails the run
    with `scenario_error` and names no missing file."""

    def prepare(ws: Path) -> None:
        state = ws.parent.parent / "harness/agent0/state.json"
        assert state.is_file()
        if absent:
            state.unlink()
            return
        read = os.read

        def fail_state(fd: int, n: int) -> bytes:
            if os.readlink(f"/proc/self/fd/{fd}") == str(state):
                raise FileNotFoundError(errno.ENOENT, "read error", str(state))
            return read(fd, n)

        monkeypatch.setattr(os, "read", fail_state)

    before(monkeypatch, "verify", prepare)
    codes, record = run(
        tmp_path, {"iterations": 1, "harness": "home", "state_every": 1}
    )
    error = record["error"]
    state = tmp_path / "t" / f"prism-{record['run_id']}/harness/agent0/state.json"
    assert codes == [4]
    if absent:
        assert (error["kind"], error["message"]) == (
            "verify_mismatch",
            f"{state} is missing",
        )
    else:
        assert error["kind"] == "scenario_error"
        assert error["message"].startswith(
            "verify faults: read ENOENT 1, first verify: "
        )
        assert f"read of {state} raised ENOENT" in error["message"]
        assert "verify_mismatch" not in error["message"]
        assert "is missing" not in error["message"]


def test_verify_workspace_read_enoent_is_a_storage_fault(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ENOENT of the read of an open workspace file is a storage fault,
    which fails the run with `scenario_error`."""

    def read(path: str) -> tuple[bytes | Fault, Fault | None]:
        if path.endswith("/p000/t0000.txt"):
            return Fault("read", "ENOENT", path), None
        return read_digest_and_close(path)

    monkeypatch.setattr(agent_tools, "read_digest_and_close", read)
    codes, record = run(tmp_path, {"iterations": 1})
    error = record["error"]
    assert (codes, error["kind"]) == ([4], "scenario_error")
    assert error["message"].startswith("verify faults: read ENOENT 1, first verify: ")
    assert "/p000/t0000.txt raised ENOENT" in error["message"]


HOOK_PARAMS = {"iterations": 2, "seed": 53, "harness": "home", "hooks_per_call": 1}
WRONG_HOOK = (
    r"agent 0 turn 1 call 0 hook 0: printed b'0 0 0\\n', expected b'1 0 "
    r"[0-9a-f]{16}\\n'"
)


def wrong_rank0_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make rank 0's hooks of turn 1 print other than their turn, call, and
    settings digest. A forked agent keeps the name of its rank's thread."""
    hook = AgentToolsScenario._hook

    def wrong(self: AgentToolsScenario, agent: Any, home: Any, stdin: bytes) -> Any:
        run = hook(self, agent, home, stdin)
        if json.loads(stdin)["t"] != 1 or threading.current_thread().name == "rank1":
            return run
        return run._replace(stdout=b"0 0 0\n")

    monkeypatch.setattr(AgentToolsScenario, "_hook", wrong)


def test_wrong_hook_output_survives_a_failed_steady_phase(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `harness=home` a hook of turn 1 prints other than its turn, call, and
    settings digest, which the agent judges after the turn, and the steady phase
    then fails, so no verify runs: the run still fails with `verify_mismatch`
    naming the hook."""
    wrong_rank0_hook(monkeypatch)
    fail_after_phase(monkeypatch, AgentToolsScenario, "steady")
    params = {**HOOK_PARAMS, "home_target": str(tmp_path)}
    codes, record = run(tmp_path, params)

    message = record["error"]["message"]
    assert (codes, record["error"]["kind"]) == ([4], "verify_mismatch")
    assert re.fullmatch(WRONG_HOOK + re.escape(AFTER_PHASE), message), message


def fail_call(monkeypatch: pytest.MonkeyPatch, where: str, agent: int | None) -> None:
    """Make the call of turn `where`, such as `turn 2`, raise `ScenarioError` for
    agent `agent`, or for every agent when it is None."""
    call = AgentToolsScenario._call

    def failing(
        self: AgentToolsScenario, a: Any, c: Any, w: str, *rest: Any, **kw: Any
    ) -> Any:
        if w == where and agent in (None, a.g):
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "planted call failure")
        return call(self, a, c, w, *rest, **kw)

    monkeypatch.setattr(AgentToolsScenario, "_call", failing)


@pytest.mark.parametrize(
    ("agents", "turn"),
    [
        pytest.param(1, "turn 2", id="in-process-later-turn"),
        pytest.param(1, "turn 1", id="in-process-same-turn"),
        pytest.param(2, "turn 2", id="forked"),
    ],
)
def test_wrong_hook_output_survives_a_failed_turn(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agents: int,
    turn: str,
) -> None:
    """A hook of turn 1 prints the wrong line, and then the call of turn 2, or of
    turn 1 itself, raises. The agent judges what the turn's hooks printed also
    when the turn raises, and a forked agent sends it before its report, so the
    run fails with `verify_mismatch` naming the hook."""
    wrong_rank0_hook(monkeypatch)
    fail_call(monkeypatch, turn, None)
    params = {**HOOK_PARAMS, "iterations": 4, "agents_per_rank": agents}
    codes, record = run(tmp_path, {**params, "home_target": str(tmp_path)})
    assert (codes, record["error"]["kind"]) == ([4], "verify_mismatch")
    assert re.match(WRONG_HOOK, record["error"]["message"]), record["error"]


def test_wrong_state_read_survives_a_failed_write(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The state read of turn 1 returns bytes other than version 0, and then the
    write of version 1 raises EIO in the same turn. The agent judges the read
    also when the turn raises, so the run fails with `verify_mismatch`."""
    rewrite = home.Harness._rewrite
    write = home._write

    def stale(self: home.Harness, t: int) -> int:
        if t == 1:
            with open(self.state, "r+b") as f:
                f.write(b"X")
        return rewrite(self, t)

    def failed(fd: int, data: bytes, path: str, what: str) -> None:
        if path.endswith(".tmp"):
            raise IoError(f"{path}: planted EIO")
        write(fd, data, path, what)

    monkeypatch.setattr(home.Harness, "_rewrite", stale)
    monkeypatch.setattr(home, "_write", failed)
    params = {"iterations": 4, "seed": 53, "harness": "home", "state_every": 2}
    codes, record = run(tmp_path, {**params, "home_target": str(tmp_path)})
    assert (codes, record["error"]["kind"]) == ([4], "verify_mismatch")
    assert "the read at turn 1 returned" in record["error"]["message"]


@pytest.mark.parametrize("wrong", [False, True], ids=["report-only", "wrong-report"])
def test_wrong_hook_output_survives_a_report_that_raises(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wrong: bool,
) -> None:
    """Forked agent 0 judges a wrong hook output in phase steady, and then its
    report raises. The worker sends its defects before the report, and the
    report's error after them, so the run fails with `verify_mismatch` and the
    report's error as a note."""
    if wrong:
        wrong_rank0_hook(monkeypatch)
    share = AgentToolsScenario._steady_share

    def report(self: AgentToolsScenario, agent: Any) -> Any:
        if agent.g == 0:
            raise RuntimeError("planted report failure")
        return share(self, agent)

    monkeypatch.setattr(AgentToolsScenario, "_steady_share", report)
    params = {**HOOK_PARAMS, "agents_per_rank": 2, "home_target": str(tmp_path)}
    codes, record = run(tmp_path, params)
    message = record["error"]["message"]
    planted = "agent process 0 of rank 0: planted report failure"
    if not wrong:
        assert (codes, record["error"]["kind"], message) == (
            [4],
            "scenario_error",
            planted,
        )
        return
    assert (codes, record["error"]["kind"]) == ([4], "verify_mismatch")
    assert re.fullmatch(
        WRONG_HOOK + re.escape(f"; rank 0 also failed, scenario_error: {planted}"),
        message,
    ), message


_TURN_DB = {
    "tree_profile": "small",
    "think_scale": 0,
    "duration_s": None,
    "iterations": 2,
    "seed": 53,
    "harness": "home",
    "db": "agent",
    "records_per_call": 0,
    "state_every": 0,
}
_MALFORMED = "database disk image is malformed"
_TURN_ROWS = "SELECT turn, body FROM turns WHERE agent = ?"


def _db_run_context(monkeypatch: pytest.MonkeyPatch) -> list[RunContext]:
    contexts: list[RunContext] = []
    setup = AgentToolsScenario.setup

    def setup_with_store(
        self: AgentToolsScenario, ctx: RunContext, params: AgentToolsParams
    ) -> None:
        contexts.append(ctx)
        setup(self, ctx, params)

    monkeypatch.setattr(AgentToolsScenario, "setup", setup_with_store)
    return contexts


def _db_findings(ctx: RunContext, stage: str) -> list[tuple[Any, ...]]:
    return [
        (kind, prop, n, first)
        for _, _, where, kind, prop, _, _, *_name, n, first in ctx.store.doc()
        if where == stage and kind in ("wrong", "read", "skipped") and n
    ]


def _db_result(codes: list[int], record: dict[str, Any]) -> tuple[Any, ...]:
    return codes, record["status"], record["error"], record["semantics"]


def _db_error(kind: str, message: str) -> tuple[Any, ...]:
    return (
        [4],
        "failed",
        {"kind": kind, "message": message, "rank": 0, "capability": None},
        [],
    )


def _turn_db_path(target: Path, record: dict[str, Any]) -> Path:
    return target / f"prism-{record['run_id']}/harness/agent0/turns.sqlite"


class _TurnDbConnection:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def execute(self, sql: str, *args: Any) -> Any:
        return self.conn.execute(sql, *args)

    def close(self) -> None:
        self.conn.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("mode", "words"),
    [
        pytest.param(None, None, id="default-vfs"),
        pytest.param(
            sqlite_dotfile_vfs, "SQLite kept journal mode delete, not wal", id="dotfile"
        ),
        pytest.param(
            sqlite_no_journal_mode,
            "SQLite answered no journal mode, not wal",
            id="no-row",
        ),
    ],
)
@pytest.mark.parametrize("agents", [1, 2], ids=["in-process", "forked"])
def test_turn_database_requires_wal(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agents: int,
    mode: Callable[[pytest.MonkeyPatch], None] | None,
    words: str | None,
) -> None:
    """The unix-dotfile VFS keeps the turn database in delete mode. An authorizer
    can leave the turn database without a journal reply. Building the real git
    repository and starting agent workers can take more than 2 s."""
    if mode is not None:
        mode(monkeypatch)
    params = {**_TURN_DB, "agents_per_rank": agents}
    codes, record = run_ranks("agent.tools", tmp_path, params, 1, monkeypatch)

    if words is None:
        assert _db_result(codes, record) == ([0], "ok", None, [])
        return
    db = _turn_db_path(tmp_path, record)
    message = f"{db}: {words}"
    if agents == 2:
        other = db.parent.parent / "agent1/turns.sqlite"
        message = (
            f"agent process 0 of rank 0: {message}; also failed, missing_dependency: "
            f"agent process 1 of rank 0: {other}: {words}"
        )
    assert _db_result(codes, record) == (
        [3],
        "skipped",
        {
            "kind": "missing_dependency",
            "message": message,
            "rank": 0,
            "capability": None,
        },
        [],
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("fault", "statement"),
    [
        pytest.param("damage", "INSERT INTO turns", id="insert"),
        pytest.param("damage", "COMMIT", id="commit"),
        pytest.param("locked", "INSERT INTO turns", id="locked"),
        pytest.param("page", "INSERT INTO turns", id="real-page"),
    ],
)
def test_turn_database_failure_and_retry(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    statement: str,
    workspace_git_reads: Callable[[], int],
) -> None:
    """A healthy retry cannot clear image damage but can replace a lock failure.
    The two runs build and clone real git repositories and exceed 2 s."""
    connect = sqlite3.connect
    judge = home.Harness.judge
    raised: list[tuple[str, type[sqlite3.Error], int | None, str]] = []
    committed: list[str] = []
    writers: list[sqlite3.Connection] = []

    class WriteConnection(_TurnDbConnection):
        commits = 0

        def execute(self, sql: str, *args: Any) -> Any:
            if self.commits == 1 and sql.startswith(statement) and fault != "page":
                if fault == "locked":
                    raise sqlite3.OperationalError("database is locked")
                raise sqlite3.DatabaseError(_MALFORMED)
            try:
                got = super().execute(sql, *args)
            except sqlite3.Error as err:
                raised.append(
                    (sql, type(err), getattr(err, "sqlite_errorcode", None), str(err))
                )
                raise
            if sql == "COMMIT":
                self.commits += 1
                committed.append(sql)
            return got

    def connect_for_turns(database: str, *args: Any, **kwargs: Any) -> Any:
        conn = connect(database, *args, **kwargs)
        if str(database).endswith("/agent0/turns.sqlite"):
            writers.append(conn)
            return WriteConnection(conn)
        return conn

    def damage_after_turn(harness: home.Harness, t: int) -> str | None:
        found = judge(harness, t)
        if t == 0:
            assert harness.db is not None
            [writer] = writers
            page_size = writer.execute("PRAGMA page_size").fetchone()[0]
            page = writer.execute(
                "SELECT rootpage FROM sqlite_master WHERE name = 'turns'"
            ).fetchone()[0]
            assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone() == (
                0,
                0,
                0,
            )
            writer.execute("PRAGMA shrink_memory")
            with Path(harness.db).open("r+b") as file:
                file.seek((page - 1) * page_size)
                # Zero is not a b-tree page type in the SQLite file format.
                file.write(b"\x00")
        return found

    with monkeypatch.context() as m:
        m.setattr(sqlite3, "connect", connect_for_turns)
        if fault == "page":
            m.setattr(home.Harness, "judge", damage_after_turn)
        contexts = _db_run_context(m)
        codes, failed = run_ranks("agent.tools", tmp_path, _TURN_DB, 1, m)
    reads = 15 + workspace_git_reads()
    [ctx] = contexts
    (tmp_path / "out").rename(tmp_path / "first-out")
    retry_codes, retry = run_ranks("agent.tools", tmp_path, _TURN_DB, 1, monkeypatch)
    assert _db_result(retry_codes, retry) == ([0], "ok", None, [])
    if fault == "page":
        if not raised:
            assert committed == ["COMMIT", "COMMIT"]
            pytest.skip(
                "SQLite committed both turns despite the damaged page after wal_checkpoint and shrink_memory"
            )
        [(sql, error_type, code, message)] = raised
        assert sql == "INSERT INTO turns VALUES (?, ?, ?)"
        assert (error_type, message) == (sqlite3.DatabaseError, _MALFORMED)
        if sys.version_info >= (3, 11):
            assert code == 11

    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "retry",
            "intent": "keep turn database damage after a passing retry",
            "targets": {"t": str(tmp_path)},
            "jobs": [
                {
                    "name": "db",
                    "scenario": "agent.tools",
                    "target": "t",
                    "ranks": 1,
                    "repeat": 1,
                    "params": _TURN_DB,
                }
            ],
        }
    )
    [(_, _, spec)] = expand(plan)
    records = [
        RunRecord.model_validate({**r, "job_id": spec.job_id}) for r in (failed, retry)
    ]
    assert records[0].finished_at <= records[1].finished_at
    assert evaluate(plan, records[1:]).verdict == "pass"
    verdict = evaluate(plan, records)
    assert (
        verdict.verdict,
        [(r.metric, r.verdict, r.reason) for r in verdict.results],
    ) == (
        ("pass", [])
        if fault == "locked"
        else ("fail", [("verify", "fail", "verify mismatch")])
    )

    db = _turn_db_path(tmp_path, failed)
    if fault == "locked":
        words = f"{db}: commit of turn 1 of agent 0 failed: database is locked"
        assert _db_result(codes, failed) == _db_error("scenario_error", words)
        assert _db_findings(ctx, "steady") == [("read", None, reads, "")]
    else:
        words = f"{db}: commit of turn 1 of agent 0 failed: database disk image is malformed"
        assert _db_result(codes, failed) == _db_error("verify_mismatch", words)
        assert _db_findings(ctx, "steady") == [
            ("read", None, reads, ""),
            ("wrong", None, 1, words),
        ]


@pytest.mark.integration
@pytest.mark.parametrize("agents", [1, 2], ids=["in-process", "forked"])
@pytest.mark.parametrize("fault", ["healthy", "damaged", "cannot-open", "pragma-eio"])
def test_turn_database_setup(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agents: int,
    fault: str,
) -> None:
    """Setup keeps image damage from the rank or its worker. An
    `OperationalError` at open fails the run with `scenario_error` and records
    no setup finding. Building the real git repository and starting the workers
    on the public run path can take more than 2 s."""
    connect = sqlite3.connect

    class OpenConnection(_TurnDbConnection):
        def execute(self, sql: str, *args: Any) -> Any:
            if sql == "PRAGMA journal_mode = WAL":
                raise sqlite3.OperationalError("disk I/O error")
            return super().execute(sql, *args)

    def planted(database: str, *args: Any, **kwargs: Any) -> Any:
        if str(database).endswith("/agent0/turns.sqlite"):
            if fault == "damaged":
                Path(database).write_bytes(b"not a database" * 128)
            elif fault == "cannot-open":
                raise sqlite3.OperationalError("unable to open database file")
            elif fault == "pragma-eio":
                return OpenConnection(connect(database, *args, **kwargs))
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", planted)
    contexts = _db_run_context(monkeypatch)
    params = {**_TURN_DB, "agents_per_rank": agents}
    codes, record = run_ranks("agent.tools", tmp_path, params, 1, monkeypatch)
    [ctx] = contexts
    db = _turn_db_path(tmp_path, record)
    if fault == "healthy":
        assert _db_result(codes, record) == ([0], "ok", None, [])
        assert _db_findings(ctx, "setup") == []
        return
    prefix = "agent process 0 of rank 0: " if agents == 2 else ""
    if fault == "damaged":
        words = f"{db}: open failed: file is not a database"
        note = (
            f"; rank 0 also failed, scenario_error: {prefix}{words}" if prefix else ""
        )
        assert _db_result(codes, record) == _db_error("verify_mismatch", words + note)
        assert _db_findings(ctx, "setup") == [
            ("read", None, 1, ""),
            ("wrong", None, 1, words),
        ]
    else:
        detail = (
            "unable to open database file"
            if fault == "cannot-open"
            else "disk I/O error"
        )
        assert _db_result(codes, record) == _db_error(
            "scenario_error", f"{prefix}{db}: open failed: {detail}"
        )
        assert _db_findings(ctx, "setup") == []


@pytest.mark.integration
@pytest.mark.parametrize(
    "fault",
    [
        "healthy",
        "execute-eio",
        "before-row",
        "after-good-row",
        "after-wrong-row",
        "damage-after-wrong-row",
    ],
)
def test_turn_database_rows_before_verify_error(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    workspace_git_reads: Callable[[], int],
) -> None:
    """Verify keeps a wrong row returned before the cursor raises. A good
    prefix cannot prove a missing turn. Building and cloning the real git
    repository on the public run path can take more than 2 s."""
    connect = sqlite3.connect

    class CutRows:
        def __init__(self, rows: Iterator[tuple[int, bytes]]) -> None:
            self.rows = rows

        def __iter__(self) -> Iterator[tuple[int, bytes]]:
            if fault == "healthy":
                yield from self.rows
                return
            if fault != "before-row":
                yield next(self.rows)
            if fault == "damage-after-wrong-row":
                raise sqlite3.DatabaseError(_MALFORMED)
            raise sqlite3.OperationalError("disk I/O error")

        def fetchall(self) -> list[tuple[int, bytes]]:
            return list(self)

    class ReadConnection(_TurnDbConnection):
        def execute(self, sql: str, *args: Any) -> Any:
            if fault == "execute-eio" and sql == _TURN_ROWS:
                raise sqlite3.OperationalError("disk I/O error")
            got = super().execute(sql, *args)
            return CutRows(got) if sql == _TURN_ROWS else got

    def planted(database: str, *args: Any, **kwargs: Any) -> Any:
        conn = connect(database, *args, **kwargs)
        return (
            ReadConnection(conn)
            if str(database).endswith("/agent0/turns.sqlite?mode=ro")
            else conn
        )

    if "wrong" in fault:

        def wrong_body(ws: Path) -> None:
            db = ws.parent.parent / "harness/agent0/turns.sqlite"
            with closing(connect(db, isolation_level=None)) as conn:
                conn.execute("UPDATE turns SET body = ? WHERE turn = 0", (b"wrong",))

        before(monkeypatch, "verify", wrong_body)
    monkeypatch.setattr(sqlite3, "connect", planted)
    contexts = _db_run_context(monkeypatch)
    codes, record = run_ranks("agent.tools", tmp_path, _TURN_DB, 1, monkeypatch)
    [ctx] = contexts
    db = _turn_db_path(tmp_path, record)
    unread = f"{db} read failed: disk I/O error"
    wrong = f"{db} holds turn (0, 0) with a wrong body"
    reads = 14 + workspace_git_reads()
    if fault == "healthy":
        assert _db_result(codes, record) == ([0], "ok", None, [])
        assert _db_findings(ctx, "verify") == [("read", None, reads, "")]
    elif "wrong" not in fault:
        assert _db_result(codes, record) == _db_error("scenario_error", unread)
        assert _db_findings(ctx, "verify") == [
            ("read", None, reads - 1, ""),
            ("skipped", None, 1, ""),
        ]
    else:
        note = (
            ""
            if fault == "damage-after-wrong-row"
            else f"; rank 0 also failed, scenario_error: {unread}"
        )
        assert _db_result(codes, record) == _db_error("verify_mismatch", wrong + note)
        assert _db_findings(ctx, "verify") == [
            ("read", None, reads, ""),
            ("wrong", None, 1, wrong),
        ]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
@pytest.mark.parametrize(
    "found",
    ["hook", pytest.param("session", marks=pytest.mark.integration)],
    ids=["witnessed-hook", "changed-session"],
)
def test_unreadable_workspace_file_hides_no_harness_mismatch(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, found: str
) -> None:
    """Verify cannot read one workspace file, and a hook of turn 1 printed the
    wrong line, which the agent witnessed, or the session file's last record was
    changed after the phase. Verify checks the harness after the unreadable file,
    and the runner judges the witnessed hook after the failed verify, so the run
    fails with `verify_mismatch`. Its `changed-session` case starts git children and
    took over 2 s in a floor-check run on CI, so it runs with the integration
    tests."""

    def fault(ws: Path) -> None:
        (ws / "p000/t0000.txt").chmod(0)
        if found == "session":
            session = ws.parent.parent / "harness/sessions/agent0.jsonl"
            data = bytearray(session.read_bytes())
            data[-5] ^= 0x01
            session.write_bytes(bytes(data))

    if found == "hook":
        wrong_rank0_hook(monkeypatch)
        params = {**HOOK_PARAMS, "home_target": str(tmp_path)}
    else:
        params = {"iterations": 4, "seed": 53, "harness": "home"}
    before(monkeypatch, "verify", fault)
    codes, record = run(tmp_path, params)
    assert (codes, record["error"]["kind"]) == ([4], "verify_mismatch")
    assert "open EACCES 1" in record["error"]["message"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
def test_unreadable_session_file_hides_no_database_mismatch(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workspace_git_reads: Callable[[], int],
) -> None:
    """Verify cannot open agent 0's session file, and the agent's turn database
    lost the row of turn 2 after the phase. Verify still judges the database, so
    the run fails with `verify_mismatch` naming the lost row, and the session
    file's storage error follows it, counted among the files verify read: the 13
    tracked files, the `.git` files, the state file, and the database."""
    paths: list[Path] = []

    def fault(ws: Path) -> None:
        home = ws.parent.parent / "harness"
        paths[:] = [home / "sessions/agent0.jsonl", home / "agent0/turns.sqlite"]
        paths[0].chmod(0)
        conn = sqlite3.connect(paths[1], isolation_level=None)
        conn.execute("DELETE FROM turns WHERE turn = 2")
        conn.close()

    before(monkeypatch, "verify", fault)
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53, "harness": "home"})

    session, db = paths
    total = 16 + workspace_git_reads()
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        (
            f"{db} misses turn (0, 2); verify faults: open EACCES 1, first verify: "
            f"open of {session} raised EACCES; {total - 1} of {total} files checked"
        ),
    )


@pytest.mark.parametrize("fail", [False, True], ids=["mismatch-only", "agent0-fails"])
def test_forked_pre_cleanup_mismatch_survives_another_agents_failure(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    """Under `cleanup=true` forked agent 1 finds a changed workspace file in its
    check before the cleanup, and agent 0's turn 2 raises. The check is queued
    also when the phase fails, and agent 0, whose turn 2 raised, judges only
    the turns before it and its own workspace, which are intact, so the run
    fails with agent 1's `verify_mismatch`."""
    if fail:
        fail_call(monkeypatch, "turn 2", 0)
    run_phase = AgentToolsScenario.run_phase

    def changed(self: AgentToolsScenario, phase: PhaseSpec, *rest: Any) -> None:
        if phase.name == "steady":
            path = os.path.realpath(rest[0].workdir / "agent1/ws/p000/t0000.txt")
            with open(path, "ab") as f:
                f.write(b"x")
        run_phase(self, phase, *rest)

    monkeypatch.setattr(AgentToolsScenario, "run_phase", changed)
    params = {"iterations": 4, "seed": 53, "agents_per_rank": 2, "cleanup": True}
    codes, record = run(tmp_path, params)
    message = record["error"]["message"]
    assert (codes, record["error"]["kind"]) == ([4], "verify_mismatch"), message
    assert message.startswith("agent 1: "), message
    assert ("planted call failure" in message) == fail


LOST_PARAMS = {
    "tree_profile": "small",
    "think_scale": 0,
    "duration_s": None,
    "iterations": 4,
    "seed": 53,
    "cleanup": True,
}
"""Two ranks of one agent each, whose workspaces are checked after phase steady,
before the cleanup removes them."""
CHANGED_TURN = (
    "agent 0 turn 1 call 0 (view) sed -n 1,40p p002/p001/__init__.py: output "
    "differs from the replay of the repository and the agent's edits"
)


def lose_rank1(monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    """Make rank 1 drop its hub link at the start of phase `phase`."""
    run_phase = AgentToolsScenario.run_phase

    def lost_in_phase(self: AgentToolsScenario, spec: PhaseSpec, *rest: Any) -> None:
        if spec.name == phase and threading.current_thread().name == "rank1":
            drop_rank(rest[0].comm)
        run_phase(self, spec, *rest)

    monkeypatch.setattr(AgentToolsScenario, "run_phase", lost_in_phase)


def change_rank0_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Change a file of rank 0's workspace before phase steady, so a view call of
    turn 1 prints other bytes than the replay."""
    run_phase = AgentToolsScenario.run_phase

    def changed(self: AgentToolsScenario, phase: PhaseSpec, *rest: Any) -> None:
        ctx = rest[0]
        if phase.name == "steady" and ctx.rank.rank == 0:
            flip(
                Path(os.path.realpath(ctx.workdir / "agent0/ws/p002/p001/__init__.py"))
            )
        run_phase(self, phase, *rest)

    monkeypatch.setattr(AgentToolsScenario, "run_phase", changed)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("changed", "lost", "codes", "error", "verdict"),
    [
        pytest.param(False, None, [0, 0], None, "pass", id="healthy"),
        pytest.param(
            True,
            None,
            [4, 4],
            ("verify_mismatch", CHANGED_TURN),
            "fail",
            id="mismatch-only",
        ),
        pytest.param(
            False,
            "steady",
            [4, None],
            ("rank_lost", "lost rank 1"),
            "inconclusive",
            id="loss-only",
        ),
        pytest.param(
            True,
            "cleanup",
            [4, None],
            (
                "verify_mismatch",
                f"{CHANGED_TURN}; rank 1 also failed, rank_lost: lost rank 1",
            ),
            "fail",
            id="mismatch-then-loss",
        ),
    ],
)
def test_checked_mismatch_survives_a_rank_lost_in_cleanup(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    changed: bool,
    lost: str | None,
    codes: list[int | None],
    error: tuple[str, str] | None,
    verdict: str,
) -> None:
    """Rank 0's check before the cleanup finds a turn's output changed, which ends
    no phase, and rank 1 drops its link at the start of phase cleanup. The record
    keeps the mismatch with the loss after it, and a later healthy attempt leaves
    the plan failed. A loss alone ends `rank_lost`, never `verify_mismatch`, and
    leaves the plan inconclusive beside the healthy attempt, since the lost rank's
    findings never reached rank 0. It runs in the integration step, because each
    case's two jobs start real tool children."""
    target = tmp_path / "t"
    target.mkdir()
    with monkeypatch.context() as faults:
        if changed:
            change_rank0_turn(faults)
        if lost is not None:
            lose_rank1(faults, lost)
        got, record = run(tmp_path / "faulted", LOST_PARAMS, 2, str(target))
    _, healthy = run(tmp_path / "healthy", LOST_PARAMS, 2, str(target))

    failed = None if record["error"] is None else record["error"]
    assert (got, None if failed is None else (failed["kind"], failed["message"])) == (
        codes,
        error,
    )
    assert healthy["status"] == "ok"
    paths = [
        next((tmp_path / d / "out").glob("*.json")) for d in ("faulted", "healthy")
    ]
    judged = judge_attempts(tmp_path, "agent.tools", 2, LOST_PARAMS, paths, capsys)
    assert (
        judged.code,
        judged.verdict,
        judged.text_verdict.split(",")[0],
        "verify mismatch" in judged.findings,
    ) == (
        0 if verdict == "pass" else 5,
        verdict,
        f"verdict: {verdict}",
        verdict == "fail",
    )


@pytest.mark.integration
def test_wrong_hook_output_survives_a_rank_lost_in_its_phase(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rank 0's agent judges a hook of turn 1 that printed the wrong words in phase
    steady, and rank 1 drops its link at the start of the phase, so no collective
    can judge the phase. Rank 0 judges the defect it kept itself: the record keeps
    the `verify_mismatch` with the loss after it, and a later healthy attempt
    leaves the plan failed. It runs in the integration step, because its two jobs
    start real tool children and took over 2 s on CI."""
    target = tmp_path / "t"
    target.mkdir()
    shape = {"tree_profile": "small", "think_scale": 0, "duration_s": None}
    params = {**shape, **HOOK_PARAMS, "home_target": str(tmp_path)}
    with monkeypatch.context() as faults:
        wrong_rank0_hook(faults)
        lose_rank1(faults, "steady")
        got, record = run(tmp_path / "faulted", params, 2, str(target))
    _, healthy = run(tmp_path / "healthy", params, 2, str(target))

    message = record["error"]["message"]
    assert (got, record["error"]["kind"], healthy["status"]) == (
        [4, None],
        "verify_mismatch",
        "ok",
    )
    loss = "; rank 1 also failed, rank_lost: lost rank 1"
    assert re.fullmatch(WRONG_HOOK + re.escape(loss), message), message
    paths = [
        next((tmp_path / d / "out").glob("*.json")) for d in ("faulted", "healthy")
    ]
    judged = judge_attempts(tmp_path, "agent.tools", 2, params, paths, capsys)
    assert (judged.code, judged.verdict) == (5, "fail")


CALL_FAILURE_NOTE = "; rank 0 also failed, scenario_error: planted call failure"
EDIT_HERD = {"iterations": 0, "seed": 53, "herd_classes": ["edit"], "herd_ops": 1}
LOST_EDIT_NOTE = (
    "agent 0: {ws}/p002/p002/m0000.py is missing; rank 0 also failed, scenario_error: "
)
INPLACE_FAILURE = (
    """agent 0 op-edit call 0 (edit): /bin/sh -c 'python3 -I -c '"'"'import sys"""
)
SED_FAILURE = (
    "agent 0 op-edit call 0 (edit): /bin/sh -c "
    """'sed -i '"'"'3s/.*/EDIT_SLOT = "00000005"/'"'"' p002/p002/m0000.py' exited 2"""
    "\nsed: can't read p002/p002/m0000.py: No such file or directory"
)
WARMUP_HOME = {
    "harness": "home",
    "state_every": 2,
    "herd_classes": ["view"],
    "herd_warmup": 1,
}


def fail_after_changed_turn(
    monkeypatch: pytest.MonkeyPatch, where: str = "turn 3"
) -> None:
    """Change what turn 1 reads and make a later call of agent 0 fail."""
    change_rank0_turn(monkeypatch)
    fail_call(monkeypatch, where, 0)


def fail_after_changed_pack(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Change the workspace pack after startup and fail a later steady call."""
    run_phase = AgentToolsScenario.run_phase
    fields: dict[str, str] = {}

    def changed(
        self: AgentToolsScenario, phase: PhaseSpec, ctx: RunContext, *rest: Any
    ) -> None:
        run_phase(self, phase, ctx, *rest)
        if phase.name == "startup" and ctx.rank.rank == 0:
            pack = overwrite_pack(ctx.workdir / "agent0/ws/.git")
            fields.update(
                pack=pack, hub=self._hub, git=shlex.quote(str(shutil.which("git")))
            )

    monkeypatch.setattr(AgentToolsScenario, "run_phase", changed)
    fail_call(monkeypatch, "turn 3", 0)
    return fields


def fail_agent0_clone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make agent 0's timed startup clone raise a `ScenarioError`."""
    real_child = child.run_child

    def failing(argv: list[str], *args: Any, **kwargs: Any) -> child.ChildRun:
        if (
            "clone" in argv
            and len(args) > 1
            and args[1] is not None
            and argv[-1].endswith("/agent0/ws")
        ):
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "planted startup failure")
        return real_child(argv, *args, **kwargs)

    monkeypatch.setattr(agent_tools, "run_child", failing)


def fail_timed_agent0_call(
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    index: int,
    before_failure: Callable[[Path], None] | None = None,
    *,
    error: Callable[[_Agent], Exception] | None = None,
) -> None:
    """Fail one timed call of agent 0 after any requested workspace change.
    Use `error` when given and a `ScenarioError` of kind `scenario_error` otherwise."""
    original = AgentToolsScenario._call

    def failing(
        self: AgentToolsScenario,
        agent: _Agent,
        call: ToolCall,
        where: str,
        j: int,
        timed: AbstractContextManager[object] | None,
        tally: ChildTally | None,
        run_delay: bool = False,
    ) -> child.ChildRun:
        if agent.g == 0 and where == step and j == index and timed is not None:
            if before_failure is not None:
                before_failure(Path(agent.ws))
            if error is not None:
                raise error(agent)
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "planted call failure")
        return original(self, agent, call, where, j, timed, tally, run_delay)

    monkeypatch.setattr(AgentToolsScenario, "_call", failing)


def fail_after_changed_turn_with_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    """Change what turn 1 reads and make agent 0's turn 3 raise `FileNotFoundError`."""
    change_rank0_turn(monkeypatch)
    fail_timed_agent0_call(
        monkeypatch,
        "turn 3",
        0,
        error=lambda agent: FileNotFoundError(
            errno.ENOENT, os.strerror(errno.ENOENT), agent.ws
        ),
    )


def fail_after_changed_herd_call(
    monkeypatch: pytest.MonkeyPatch,
    *,
    error: Callable[[_Agent], Exception] | None = None,
) -> None:
    """Change what the first view herd call reads and fail the second call."""

    def change_view_file(ws: Path) -> None:
        (ws / "p002/t0000.txt").write_bytes(b"changed\n")

    before(monkeypatch, "op-view", change_view_file)
    fail_timed_agent0_call(monkeypatch, "op-view", 1, error=error)


def zero_test_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero the start of a module the first test call imports."""

    def zero(ws: Path) -> None:
        with (ws / "p002/p000/m0000.py").open("r+b") as module:
            module.write(b"\0" * 64)

    before(monkeypatch, "steady", zero)


def zero_run_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero the start of the module that the first run herd call imports, before
    phase op-view."""

    def zero(ws: Path) -> None:
        with (ws / "p002/p002/m0000.py").open("r+b") as module:
            module.write(b"\0" * 64)

    before(monkeypatch, "op-view", zero)


def change_edit_target(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[Path], object]
) -> None:
    """Apply `change` to agent 0's first herd edit target as soon as startup returns."""
    run_phase = AgentToolsScenario.run_phase

    def changed(
        self: AgentToolsScenario, phase: PhaseSpec, ctx: RunContext, *rest: Any
    ) -> None:
        run_phase(self, phase, ctx, *rest)
        if phase.name == "startup" and ctx.rank.rank == 0:
            target = self._table.calls[self._herds["op-edit"][0]].target
            change((ctx.workdir / "agent0/ws" / target).resolve())

    monkeypatch.setattr(AgentToolsScenario, "run_phase", changed)


def lose_edit_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unlink agent 0's first herd edit target as soon as startup returns."""
    change_edit_target(monkeypatch, Path.unlink)


def fail_warmup_call(
    monkeypatch: pytest.MonkeyPatch, step: str, index: int, run: int
) -> None:
    """Fail warmup run `run` (counting from 0) of agent 0's call `index` in `step`."""
    original = AgentToolsScenario._call
    runs = 0

    def failing(
        self: AgentToolsScenario,
        agent: _Agent,
        call: ToolCall,
        where: str,
        j: int,
        timed: AbstractContextManager[object] | None,
        tally: ChildTally | None,
        run_delay: bool = False,
    ) -> child.ChildRun:
        nonlocal runs
        if agent.g == 0 and where == step and j == index and timed is None:
            runs += 1
            if runs == run + 1:
                raise ScenarioError(ErrorKind.SCENARIO_ERROR, "planted call failure")
        return original(self, agent, call, where, j, timed, tally, run_delay)

    monkeypatch.setattr(AgentToolsScenario, "_call", failing)


def fail_view_warmup_and_git_status(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make agent 0's view warmup raise and the judge's git status exit 128."""
    fail_call(monkeypatch, "op-view", 0)
    real_child = child.run_child

    def failing(argv: Sequence[str], *args: Any, **kwargs: Any) -> child.ChildRun:
        if tuple(argv[1:3]) == ("status", "--porcelain"):
            argv = ["/bin/sh", "-c", "exit 128"]
        return real_child(argv, *args, **kwargs)

    monkeypatch.setattr(agent_tools, "run_child", failing)


@pytest.mark.parametrize(
    ("extra", "plant", "message", "first_line"),
    [
        pytest.param(
            {},
            fail_after_changed_turn,
            CHANGED_TURN + CALL_FAILURE_NOTE,
            False,
            id="steady",
        ),
        pytest.param(
            {"agents_per_rank": 2},
            fail_after_changed_turn,
            CHANGED_TURN
            + "; rank 0 also failed, scenario_error: agent process 0 of rank 0: planted call failure",
            False,
            id="forked",
        ),
        pytest.param(
            {"herd_classes": ["view"]},
            lambda m: fail_after_changed_turn(m, "op-view"),
            CHANGED_TURN + CALL_FAILURE_NOTE,
            False,
            id="herd-after-steady",
        ),
        pytest.param(
            {"herd_classes": ["view"], "herd_ops": 3},
            fail_after_changed_herd_call,
            "agent 0 op-view call 0 (view) sed -n 1,40p p002/t0000.txt: output differs "
            "from the replay of the repository and the agent's edits"
            + CALL_FAILURE_NOTE,
            False,
            id="herd-before",
        ),
        pytest.param(
            {"iterations": 12, "seed": 0},
            zero_test_module,
            "agent 0: {ws}/p002/p000/m0000.py differs from the repository with the agent's "
            "edits (blake2b); rank 0 also failed, scenario_error: agent 0 turn 0 call 0 "
            "(test): /bin/sh -c 'python3 -m unittest -q p001.p000.test_m0000' exited 1",
            True,
            id="real-child",
        ),
        pytest.param(
            {},
            lambda m: fail_timed_agent0_call(
                m, "turn 3", 0, lambda ws: (ws / "p001/notes.txt").touch()
            ),
            "agent 0: git status lists {ws}/p001/notes.txt as ??, which no planned edit gives"
            + CALL_FAILURE_NOTE,
            False,
            id="status",
        ),
        pytest.param(
            {},
            fail_after_changed_pack,
            WORKSPACE_PACK_MISMATCH
            + CALL_FAILURE_NOTE
            + "; also failed, scenario_error: "
            + GIT_STATUS_FAILURE,
            True,
            id="git-pack",
        ),
        pytest.param(
            {},
            fail_after_changed_turn_with_oserror,
            CHANGED_TURN
            + "; rank 0 also failed, scenario_error: [Errno 2] No such file or "
            "directory: '{ws}'",
            False,
            id="steady-oserror",
        ),
        pytest.param(
            {"herd_classes": ["view"], "herd_ops": 3},
            lambda m: fail_after_changed_herd_call(
                m, error=lambda _: OSError(errno.EMFILE, os.strerror(errno.EMFILE))
            ),
            "agent 0 op-view call 0 (view) sed -n 1,40p p002/t0000.txt: output differs "
            "from the replay of the repository and the agent's edits; rank 0 also "
            "failed, scenario_error: [Errno 24] Too many open files; EMFILE: the "
            "client ran out of file descriptors, a client limit and not a storage "
            "error; raise RLIMIT_NOFILE or fs.file-max",
            False,
            id="herd-oserror",
        ),
        pytest.param(
            {"herd_classes": ["view"], "herd_warmup": 1},
            lambda m: fail_after_changed_turn(m, "op-view"),
            CHANGED_TURN + CALL_FAILURE_NOTE,
            False,
            id="warmup",
        ),
        pytest.param(
            WARMUP_HOME,
            lambda m: fail_after_changed_turn(m, "op-view"),
            CHANGED_TURN + CALL_FAILURE_NOTE,
            False,
            id="warmup-home",
        ),
        pytest.param(
            {"agents_per_rank": 2, "herd_classes": ["view"], "herd_warmup": 1},
            lambda m: fail_after_changed_turn(m, "op-view"),
            "agent 0: {ws}/p002/p001/__init__.py differs from the repository with "
            "the agent's edits (blake2b)" + CALL_FAILURE_NOTE,
            False,
            id="warmup-forked",
        ),
        pytest.param(
            {
                "iterations": 0,
                "herd_classes": ["view", "run"],
                "herd_ops": 2,
                "herd_warmup": 1,
            },
            zero_run_module,
            "agent 0: {ws}/p002/p002/m0000.py differs from the repository with the "
            "agent's edits (blake2b); rank 0 also failed, scenario_error: agent 0 "
            """op-run call 0 (run): /bin/sh -c 'python3 -c '"'"'"""
            """import p002.p002.m0000 as m; print(m.VALUE_0)'"'"'' exited 1""",
            True,
            id="warmup-real-child",
        ),
        pytest.param(
            {**EDIT_HERD, "herd_warmup": 0, "edit_mode": "sed"},
            lose_edit_target,
            LOST_EDIT_NOTE + SED_FAILURE,
            False,
            id="lost-edit-target-sed",
        ),
        pytest.param(
            {**EDIT_HERD, "herd_warmup": 0, "edit_mode": "inplace"},
            lose_edit_target,
            LOST_EDIT_NOTE + INPLACE_FAILURE,
            True,
            id="lost-edit-target-inplace",
        ),
        pytest.param(
            {**EDIT_HERD, "herd_warmup": 1, "edit_mode": "sed"},
            lose_edit_target,
            LOST_EDIT_NOTE + SED_FAILURE,
            False,
            id="lost-warmup-edit-target-sed",
        ),
        pytest.param(
            {**EDIT_HERD, "herd_warmup": 1, "edit_mode": "inplace"},
            lose_edit_target,
            LOST_EDIT_NOTE + INPLACE_FAILURE,
            True,
            id="lost-warmup-edit-target-inplace",
        ),
        pytest.param(
            {
                **EDIT_HERD,
                "herd_warmup": 0,
                "edit_mode": "inplace",
                "agents_per_rank": 2,
            },
            lose_edit_target,
            LOST_EDIT_NOTE + "agent process 0 of rank 0: " + INPLACE_FAILURE,
            True,
            id="lost-edit-target-inplace-forked",
        ),
        pytest.param(
            {
                **EDIT_HERD,
                "herd_warmup": 1,
                "edit_mode": "inplace",
                "agents_per_rank": 2,
            },
            lose_edit_target,
            LOST_EDIT_NOTE + INPLACE_FAILURE,
            True,
            id="lost-warmup-edit-target-inplace-forked",
        ),
    ],
)
def test_a_failed_call_keeps_the_wrong_data_before_it(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: dict[str, Any],
    plant: Callable[[pytest.MonkeyPatch], Mapping[str, str] | None],
    message: str,
    first_line: bool,
) -> None:
    """A changed file alters a completed view, makes a real test call fail, or
    adds an untracked entry to git status. After a steady or herd call fails,
    also in a forked agent, the record leads with the mismatch and notes the
    call failure. The same holds when the call raises an `OSError`, as
    `run_child` does when it cannot start the child. So does a herd warmup run
    that raises, also when a real run call imports a module whose start reads
    back as zeros. In a forked agent the rank, which runs the warmup, judges the
    workspace files but not the outputs, which the agent's own process holds.
    With a harness home the warmup judge keeps the changed turn's mismatch.
    A timed or warmup edit reports its missing target in either edit mode.
    A forked agent reports the missing target of an in-place edit too."""
    fields = plant(monkeypatch)
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53, **extra})

    ws = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}" / "agent0/ws")
    got = record["error"]["message"]
    assert codes == [4]
    assert record["error"]["kind"] == "verify_mismatch"
    assert (got.split("\n")[0] if first_line else got) == message.format(
        ws=ws, **(fields or {})
    )


@pytest.mark.parametrize(
    ("failed_call", "message"),
    [
        pytest.param(False, CHANGED_TURN, id="verify"),
        pytest.param(True, CHANGED_TURN + CALL_FAILURE_NOTE, id="failed-call"),
    ],
)
def test_the_replay_follows_the_seed(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed_call: bool,
    message: str,
) -> None:
    """Swapping two planned views after setup changes what turn 1 prints. The
    replay follows the seed and reports the mismatch, including after a call
    fails."""
    setup = AgentToolsScenario.setup

    def swap_turns(
        self: AgentToolsScenario, ctx: RunContext, params: AgentToolsParams
    ) -> None:
        setup(self, ctx, params)
        cmd = self._agents[0].plan.cmd
        cmd[1], cmd[2] = cmd[2], cmd[1]

    monkeypatch.setattr(AgentToolsScenario, "setup", swap_turns)
    if failed_call:
        fail_call(monkeypatch, "turn 3", 0)
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53})

    assert codes == [4]
    assert record["error"]["kind"] == "verify_mismatch"
    assert record["error"]["message"] == message


@pytest.mark.parametrize(
    ("extra", "plant", "message"),
    [
        pytest.param(
            {}, lambda m: fail_call(m, "turn 3", 0), "planted call failure", id="steady"
        ),
        pytest.param(
            {"agents_per_rank": 2},
            lambda m: fail_call(m, "turn 3", 0),
            "agent process 0 of rank 0: planted call failure",
            id="forked",
        ),
        pytest.param(
            {"harness": "home", "state_every": 2},
            lambda m: fail_call(m, "turn 2", 0),
            "planted call failure",
            id="home",
        ),
        pytest.param(
            {"herd_classes": ["edit"], "herd_ops": 3, "herd_warmup": 1},
            lambda m: fail_timed_agent0_call(m, "op-edit", 0),
            "planted call failure",
            id="warmup-edit",
        ),
        pytest.param({}, fail_agent0_clone, "planted startup failure", id="startup"),
        pytest.param(
            {"agents_per_rank": 2},
            fail_agent0_clone,
            "agent process 0 of rank 0: planted startup failure",
            id="startup-forked",
        ),
        pytest.param(
            {"seed": 13, "herd_classes": ["view"], "herd_warmup": 1},
            lambda m: fail_call(m, "op-view", 0),
            "planted call failure",
            id="warmup-view",
        ),
        pytest.param(
            WARMUP_HOME,
            lambda m: fail_call(m, "op-view", 0),
            "planted call failure",
            id="warmup-home",
        ),
        pytest.param(
            {
                "seed": 13,
                "agents_per_rank": 2,
                "herd_classes": ["view"],
                "herd_warmup": 1,
            },
            lambda m: fail_call(m, "op-view", 0),
            "planted call failure",
            id="warmup-view-forked",
        ),
        pytest.param(
            {"herd_classes": ["edit"], "herd_ops": 3, "herd_warmup": 2},
            lambda m: fail_warmup_call(m, "op-edit", 0, 1),
            "planted call failure",
            id="warmup-edit-round",
        ),
        pytest.param(
            {"herd_classes": ["view"], "herd_warmup": 1},
            fail_view_warmup_and_git_status,
            "planted call failure; also failed, scenario_error: /bin/sh -c "
            "'exit 128' exited 128",
            id="warmup-status-fails",
        ),
    ],
)
def test_a_failed_call_with_intact_data_keeps_its_error(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: dict[str, Any],
    plant: Callable[[pytest.MonkeyPatch], None],
    message: str,
) -> None:
    """A planted steady call failure keeps its error, including with a forked
    agent or a harness home. When the first timed edit fails, the record keeps
    that error because replay accounts for the warmup edits. A startup clone
    that raises keeps its error too, in one rank or in a forked agent, since no
    judge reads a workspace that the clone did not make. A herd warmup run that
    raises keeps its error too, also in a forked agent. At seed 13 each agent's
    first four turns hold an edit, which the judge's replay holds, in a forked
    agent by the turn count of its steady frame, and a warmup edit that raises
    in the second warmup round leaves the first round's edits, which the replay
    holds too. When that judge's git status exits 128, the record keeps the
    run's error with the judge's after it. Under a harness home, a herd warmup
    run that raises with its data intact keeps its error too."""
    plant(monkeypatch)
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53, **extra})

    assert codes == [4]
    assert record["error"] == {
        "kind": "scenario_error",
        "message": message,
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize(
    ("params", "where"),
    [
        pytest.param({"iterations": 2}, "turn 0", id="steady"),
        pytest.param(
            {**EDIT_HERD, "herd_warmup": 1},
            "op-edit",
            id="warmup",
        ),
        pytest.param(
            {**EDIT_HERD, "herd_warmup": 0},
            "op-edit",
            id="timed-herd",
        ),
    ],
)
def test_a_failed_in_place_edit_leaves_its_file_unjudged(
    small: RepoShape,
    mix_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    where: str,
) -> None:
    """An in-place edit under a 16-byte file size limit truncates the file, writes
    16 bytes, and exits 1. The file differs from both the original and the
    completed edit. The judge after a failed call skips the file's contents and
    git status, so the record keeps the call's failure. The edit fails in a
    steady turn, a herd warmup, or a timed herd call."""
    install_mix(mix_dir, "edits", {"edit": {"shell": 1}})
    monkeypatch.setattr(
        agent_tools,
        "EDIT_HELPER",
        "import resource\nresource.setrlimit(resource.RLIMIT_FSIZE, (16, 16))\n"
        + EDIT_HELPER,
    )
    codes, record = run(tmp_path, {"seed": 53, "mix": "edits", **params})

    message = record["error"]["message"]
    assert (
        codes,
        record["error"]["kind"],
        message.split("\n")[0],
        message.splitlines()[-1],
    ) == (
        [4],
        "scenario_error",
        (
            f"agent 0 {where} call 0 (edit): "
            """/bin/sh -c 'python3 -I -c '"'"'import resource"""
        ),
        "OSError: [Errno 27] File too large",
    )


@pytest.mark.parametrize("warmup", [0, 1], ids=["timed", "warmup"])
@pytest.mark.parametrize(
    (
        "edit_mode",
        "agents",
        "change",
        "expected_codes",
        "expected_kind",
        "expected_message",
    ),
    [
        *(
            pytest.param(
                mode,
                agents,
                change,
                [4],
                "verify_mismatch",
                "agent 0: {ws}/p002/p002/m0000.py differs from the repository "
                "with the agent's edits (blake2b)",
                id=f"{mode}-{agents}-{damage}",
            )
            for mode, agents in [("inplace", 1), ("inplace", 2), ("sed", 1)]
            for damage, change in [
                ("nul", lambda path: path.write_bytes(bytes(path.stat().st_size))),
                ("empty", lambda path: path.write_bytes(b"")),
            ]
        ),
        pytest.param("inplace", 1, None, [0], None, None, id="inplace-1-healthy"),
        pytest.param("inplace", 2, None, [0], None, None, id="inplace-2-healthy"),
    ],
)
def test_an_edit_of_a_file_without_its_line_fails_verify(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    edit_mode: str,
    agents: int,
    change: Callable[[Path], object] | None,
    expected_codes: list[int],
    expected_kind: str | None,
    expected_message: str | None,
    warmup: int,
) -> None:
    """Storage empties or NUL-fills the file of op-edit call 0 after startup.
    The edit, timed or as its warmup run, exits 0 in either edit mode, and
    verify reports the file. The in-place rows also run in forked agents, and
    a healthy file ends ok."""
    if change is not None:
        change_edit_target(monkeypatch, change)
    codes, record = run(
        tmp_path,
        {
            **EDIT_HERD,
            "edit_mode": edit_mode,
            "agents_per_rank": agents,
            "herd_warmup": warmup,
        },
    )

    ws = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}" / "agent0/ws")
    error = record["error"]
    kind = None if error is None else error["kind"]
    message = None if error is None else error["message"]
    assert (codes, kind, message) == (
        expected_codes,
        expected_kind,
        None if expected_message is None else expected_message.format(ws=ws),
    )


@pytest.mark.parametrize(
    ("eio_suffix", "emfile", "message"),
    [
        pytest.param(
            "",
            False,
            "planted call failure; rank 0 also failed, io_error: op-edit faults: "
            "read EIO 1, first op-edit: read of {ws}/.gitignore raised EIO; "
            "{read} of {planned} files checked",
            id="eio",
        ),
        pytest.param(
            "",
            True,
            "planted call failure; also failed, scenario_error: open of "
            "{ws}/p002/p002/m0000.py "
            f"{EMFILE_WORDS}; rank 0 also failed, io_error: op-edit faults: "
            "read EIO 1, first op-edit: read of {ws}/.gitignore raised EIO; "
            "{read} of {planned} files checked",
            id="eio-then-emfile",
        ),
        pytest.param(
            "/p002/p002/m0000.py",
            False,
            "planted call failure; rank 0 also failed, io_error: op-edit faults: "
            "read EIO 1, first op-edit: read of {ws}/p002/p002/m0000.py raised EIO; "
            "{read} of {planned} files checked",
            id="edited-file-eio",
        ),
    ],
)
def test_a_failed_edit_counts_its_file_as_checked_or_skipped(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    eio_suffix: str,
    emfile: bool,
    message: str,
    workspace_git_reads: Callable[[], int],
) -> None:
    """The first workspace read meets EIO after the edit call fails. The edited
    file counts as checked when its read succeeds and as skipped when its open
    raises EMFILE. An EIO of the edited file's own read leaves that file unchecked,
    and the run's error names its read."""

    def workspace(path: str) -> bool:
        return "/agent0/ws/" in path

    fail_timed_agent0_call(monkeypatch, "op-edit", 0)
    helper = "read_digest_and_close"
    fail_on_call(
        monkeypatch,
        agent_tools,
        helper,
        1,
        "fault",
        lambda path: workspace(path) and path.endswith(eio_suffix),
    )
    if emfile:
        fail_on_call(monkeypatch, agent_tools, helper, 13, "EMFILE", workspace)
    codes, record = run(tmp_path, EDIT_HERD)

    ws = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}" / "agent0/ws")
    error = record["error"]
    assert (codes, error["kind"], error["message"]) == (
        [4],
        "scenario_error",
        message.format(
            ws=ws,
            read=11 if emfile else 12 + workspace_git_reads(),
            planned=13 + workspace_git_reads(),
        ),
    )


@pytest.mark.parametrize(
    ("failed", "expected_codes", "expected_kind", "tail"),
    [
        pytest.param(
            True,
            [4],
            "scenario_error",
            [
                "prism: rank 0 wrote the record {path}",
                "prism: rank 0 teardown start",
                "prism: rank 0 teardown end",
                "prism: error: planted call failure",
            ],
            id="failed",
        ),
        pytest.param(
            False,
            [0],
            None,
            [
                "prism: rank 0 verify start",
                "prism: rank 0 verify end",
                "prism: rank 0 wrote the record {path}",
                "prism: rank 0 teardown start",
                "prism: rank 0 teardown end",
            ],
            id="clean",
        ),
    ],
)
def test_the_judge_after_a_failed_turn_runs_after_the_window(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failed: bool,
    expected_codes: list[int],
    expected_kind: str | None,
    tail: list[str],
) -> None:
    """After `setup`, the rank logs `startup`'s `prepare`, then `deferred` for
    the child record and raw doc kept past its window. When agent 0's call of
    turn 3 raises with its workspace intact, only the judge of the calls before it
    and of the agent's workspace runs past `steady`'s window. The rank logs `deferred`
    after `steady`'s `prepare`, and the record keeps the call's failure. A clean
    run logs `deferred` there for `steady`'s kept docs, then `verify`. The rank
    writes the record before `teardown` and prints the call error after it."""
    if failed:
        fail_call(monkeypatch, "turn 3", 0)
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53})

    lines = [
        re.sub(r" end \d+\.\d{3} s$", " end", line)
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("prism: ")
    ]
    path = next((tmp_path / "out").glob("*.json"))
    kind = None if record["error"] is None else record["error"]["kind"]
    stages = [
        "setup start",
        "setup end",
        "prepare start",
        "prepare end",
        "deferred start",
        "deferred end",
        "prepare start",
        "prepare end",
        "deferred start",
        "deferred end",
    ]
    expected = [f"prism: rank 0 {stage}" for stage in stages] + [
        line.format(path=path) for line in tail
    ]
    assert (codes, kind, lines) == (expected_codes, expected_kind, expected)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("extra", "plant"),
    [
        pytest.param(
            {"iterations": 4, "seed": 53}, fail_after_changed_turn, id="steady"
        ),
        pytest.param({"iterations": 12, "seed": 0}, zero_test_module, id="real-child"),
        pytest.param(
            {
                "iterations": 0,
                "seed": 53,
                "herd_classes": ["view", "run"],
                "herd_ops": 2,
                "herd_warmup": 1,
            },
            zero_run_module,
            id="warmup",
        ),
        pytest.param(
            {**EDIT_HERD, "herd_warmup": 1, "edit_mode": "inplace"},
            lose_edit_target,
            id="lost-warmup-edit-target-inplace",
        ),
        pytest.param(
            {**EDIT_HERD, "herd_warmup": 1, "edit_mode": "inplace"},
            lambda m: change_edit_target(
                m, lambda path: path.write_bytes(bytes(path.stat().st_size))
            ),
            id="nul-filled-warmup-edit-target-inplace",
        ),
    ],
)
def test_wrong_data_before_a_failed_call_fails_the_plan_beside_a_healthy_retry(
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra: dict[str, Any],
    plant: Callable[[pytest.MonkeyPatch], None],
) -> None:
    """A changed file alters a view before a call fails or makes a real test
    call or herd warmup run call fail. The faulted record keeps the mismatch
    and the plan fails beside a healthy retry. A missing warmup edit target
    also fails the plan. A NUL-filled module at the first in-place warmup edit
    fails the plan too. It runs in the integration step, because each case's
    two jobs start real tool children."""
    target = tmp_path / "t"
    target.mkdir()
    params = {"tree_profile": "small", "think_scale": 0, "duration_s": None, **extra}
    with monkeypatch.context() as faults:
        plant(faults)
        _, record = run(tmp_path / "faulted", params, 1, str(target))
    _, healthy = run(tmp_path / "healthy", params, 1, str(target))
    paths = [
        next((tmp_path / d / "out").glob("*.json")) for d in ("faulted", "healthy")
    ]
    judged = judge_attempts(tmp_path, "agent.tools", 1, params, paths, capsys)

    assert healthy["status"] == "ok"
    assert (judged.code, judged.verdict, "verify mismatch" in judged.findings) == (
        5,
        "fail",
        True,
    )
    assert record["error"]["kind"] == "verify_mismatch"


@pytest.mark.parametrize(
    ("extra", "home"),
    [
        ({}, []),
        (
            {"harness": "home", "state_every": 2},
            ["harness/sessions/agent0.jsonl", "harness/agent0/state.json"],
        ),
    ],
)
def test_verify_read_set(
    extra: dict[str, Any],
    home: list[str],
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify's read set names the files of the harness home that verify reads,
    then each tracked workspace file, then its `.git/objects` and `.git/HEAD`, so
    tools/fault_matrix.py lands its stored faults on the home first."""
    named: list[str] = []
    setup = AgentToolsScenario.setup

    def keep(scenario: AgentToolsScenario, ctx: RunContext, params: Any) -> None:
        setup(scenario, ctx, params)
        workdir = os.path.realpath(ctx.workdir)
        named.extend(
            os.path.relpath(os.path.realpath(p), workdir)
            for p in ctx.read_sets["verify"]
        )

    monkeypatch.setattr(AgentToolsScenario, "setup", keep)
    codes, _ = run(tmp_path, {"iterations": 2, **extra})

    assert codes == [0]
    assert named == (
        home
        + [f"agent0/ws/{path}" for path, _ in small.files]
        + ["agent0/ws/.git/objects", "agent0/ws/.git/HEAD"]
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "extra",
    [{}, {"herd_classes": ["view"], "herd_warmup": 1, "spawn_control": True}],
)
def test_checker_passes_all_but_the_stonewall(
    extra: dict[str, Any], small: RepoShape
) -> None:
    """tools/check_scenario.py passes every check but the stonewall, which phase
    startup does not take, and its verify catches the flip of a workspace file. A
    turn's, a herd's, and a spawn's ops are one child each. No window holds a call
    outside its spans, before the first either, so the warm-up runs outside every
    window. The checker runs the scenario three times, each with its tool calls'
    child processes, so the test takes over 2 s on CI."""
    params = {"tree_profile": "small", "think_scale": 0, "duration_s": None}
    verdict = run_case("agent.tools", {**params, "iterations": 3, **extra})

    failed = [c.id for c in verdict.checks if c.ok is False]
    assert failed == ["stonewall"]
    assert {c.detail for c in verdict.checks if c.id == "gap"} == {
        "0 calls between op spans, 0 before the first, 0 after the last"
    }
    child = {c.phase: c.ok for c in verdict.checks if c.id == "child"}
    assert set(child.values()) == {True}
    [verify] = [c for c in verdict.checks if c.id == "verify"]
    assert verify.detail == "perturbed child __init__.py: verify_mismatch"


@pytest.mark.parametrize(
    ("late_ns", "turns"), [(0, 1), (300_000_000, 0)], ids=["on-time", "late"]
)
def test_think_gaps_and_the_stonewall(
    late_ns: int,
    turns: int,
    small: RepoShape,
    think_dir: Path,
    tmp_path: Path,
) -> None:
    """Every think gap is 0.3 s, a tenth of the profile's 3 s, and lies outside
    the turn. The second turn would start past the 0.5 s stonewall, so the agent
    runs one turn and sleeps until the stonewall, not until that turn is due 0.6 s
    or more in, which its think time counts. An agent that wakes 0.3 s late from
    its first gap is past the stonewall and runs none, and its think time is the
    planned gap only. The agent reads a fake clock, which each sleep moves `late_ns`
    past its end."""
    (think_dir / "flat@1.json").write_text(
        json.dumps(think_doc("flat", 1, [(0.0, 3.0), (1.0, 3.0)]))
    )
    clock = TickingClock()
    params = {"think_profile": "flat", "think_scale": 0.1, "duration_s": 0.5}
    codes, record = run(
        tmp_path,
        {**params, "iterations": 5},
        sleep=lambda ns: clock.advance(ns + late_ns),
        clock=clock,
    )

    assert codes == [0]
    steady = record["phases"][1]
    assert (steady["ops"], steady["stonewall_ns"]) == (turns, 500_000_000)
    assert steady["wall_ns"] >= 500_000_000
    doc = raw_doc(tmp_path, 0)
    assert doc["agent_ops"] == [turns]
    gap = 300_000_000
    planned = gap if turns else 0
    assert doc["think_ns"] == {
        "n": turns,
        "p50": planned,
        "p99": planned,
        "max": planned,
    }
    [think] = doc["agent_think_ns"]
    if turns:
        assert steady["latency"]["max_ns"] < 300_000_000
        assert steady["wall_ns"] < 600_000_000
        assert gap < think <= 500_000_000 - steady["latency"]["max_ns"]
    else:
        assert think == gap


def test_no_steady_phase_without_turns() -> None:
    """Every rank starts its workspaces at one instant, each phase counts the ops
    of every agent of the rank, and no steady phase runs without turns."""
    scenario = AgentToolsScenario()
    params = AgentToolsParams(
        agents_per_rank=3, iterations=5, tree_profile="repo-small"
    )
    phases = scenario.phases(params)
    assert [(p.name, p.iterations, p.aligned_start) for p in phases] == [
        ("startup", 3, True),
        ("steady", 15, False),
    ]
    params = AgentToolsParams(iterations=0, tree_profile="repo-small")
    assert [p.name for p in scenario.phases(params)] == ["startup"]


def test_herd_phases_follow_steady() -> None:
    """Each herd class and the spawn control add a phase after steady that every
    agent of every rank starts at one instant, each counting `herd_ops` ops of
    every agent of the rank. Each op of those phases is one child, and so is a
    steady turn."""
    params = AgentToolsParams(
        agents_per_rank=2,
        iterations=5,
        herd_classes=("test", "view"),
        herd_ops=3,
        spawn_control=True,
    )
    phases = AgentToolsScenario().phases(params)
    assert [(p.name, p.iterations, p.aligned_start) for p in phases] == [
        ("startup", 2, True),
        ("steady", 10, False),
        ("op-view", 6, True),
        ("op-test", 6, True),
        ("spawn", 6, True),
    ]
    assert AgentToolsScenario.child_phases(params) == {p.name for p in phases}


def test_cleanup_follows_every_phase() -> None:
    """Cleanup follows every other phase, one op per agent, each one child."""
    params = AgentToolsParams(
        agents_per_rank=2,
        iterations=5,
        herd_classes=("view",),
        spawn_control=True,
        cleanup=True,
    )
    phases = AgentToolsScenario().phases(params)
    assert [(p.name, p.iterations, p.aligned_start) for p in phases] == [
        ("startup", 2, True),
        ("steady", 10, False),
        ("op-view", 2, True),
        ("spawn", 2, True),
        ("cleanup", 2, False),
    ]
    assert AgentToolsScenario.child_phases(params) == {p.name for p in phases}


@pytest.mark.skipif(shutil.which("pwd") is None, reason="needs pwd")
def test_turn_spans_fill_the_window(
    small: RepoShape, mix_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Turn spans fill each of three runs of 20 turns back to back, apart from
    the work that runs between them by design: the signal hold around each child,
    the group cleanup, the kill, the read of the child's run-queue wait, the reap,
    and the check that the group is empty, and the hashing of each output, each
    timed here and set aside, and the interpreter's bookkeeping, about 0.1 ms a
    turn on an idle host. What is left stays under 2 ms a turn, a fifth of the
    10 ms poll that is the shortest wait of `run_child`, so a wait between spans
    fails and a slow host's bookkeeping does not. A share of the window would hold
    the bookkeeping to the child's run time, whose ratio differs by host. Every
    reading, the spans' included, is on `unqueued_clock`, which leaves out the
    time this thread waited for a CPU but still moves while it blocks, with the
    garbage collector off, so a shared host that preempts the thread moves no
    reading."""
    aside: list[int] = []

    def clocked(step: Callable[..., Any]) -> Callable[..., Any]:
        def run_step(*args: Any) -> Any:
            start = clock.now_ns()
            try:
                return step(*args)
            finally:
                aside.append(clock.now_ns() - start)

        return run_step

    for name in ("_kill_group", "_run_delay", "_group_live", "_reap_child"):
        monkeypatch.setattr(child, name, clocked(getattr(child, name)))

    @contextmanager
    def held_stops() -> Iterator[Callable[[], None]]:
        held = hold()
        release = clocked(held.__enter__)()
        try:
            yield release
        finally:
            clocked(held.__exit__)(*sys.exc_info())

    monkeypatch.setattr(child, "held_stops", held_stops)
    monkeypatch.setattr(agent_tools, "normalize", clocked(normalize))
    install_mix(mix_dir, "other", {"other": {"shell": 1}})
    build_repo(str(tmp_path / "ws"), small)
    params = small_params(mix="other", think_scale=0, duration_s=None, iterations=20)

    def unaccounted() -> float:
        scenario = AgentToolsScenario()
        scenario._table = CommandTable(params, small)
        plan = scenario._table.turns(0)
        ws = os.path.realpath(tmp_path / "ws")
        env = child_env(path=os.environ["PATH"], home=str(tmp_path), seed=0)
        agent = _Agent(0, ws, env, plan, bytearray(16 * 20), {})
        phase = PhaseSpec("steady", SpanKind.MEASURED, CachePolicy.AS_IS, 20)
        ctx = SimpleNamespace(clock=clock, sleep=precise_sleep)
        aside.clear()
        t0 = clock.now_ns()
        rec = Recorder(clock, rank=0, name="steady", kind=SpanKind.MEASURED, t0_ns=t0)
        ran = scenario._turns(phase, ctx, params, rec, agent, ChildTally())  # type: ignore[arg-type]
        window = clock.now_ns() - t0
        latencies = rec.finish(clock.now_ns()).latencies_ns
        assert isinstance(latencies, array)
        spans = sum(latencies)
        assert (ran, len(aside)) == (20, 20 * 7)
        return (window - spans - sum(aside)) / 20

    with unqueued_clock() as clock:
        per_turn_ns = [unaccounted() for _ in range(3)]
    assert max(per_turn_ns) < 2_000_000, per_turn_ns


def test_git_writing_home_leaves_no_file(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A git that writes a file under `HOME`, as a site git wrapper that keeps its
    own state there does, finds no directory there in an agent's calls, so after
    verify the workdir holds no such file and the agent's HOME does not exist."""
    shims = tmp_path / "shims"
    shims.mkdir()
    (shims / "git").write_text(
        "#!/bin/sh\n"
        'touch "$HOME/.scm.sqlite" 2>/dev/null\n'
        f'exec {shutil.which("git")} "$@"\n'
    )
    (shims / "git").chmod(0o755)
    (tmp_path / "caller").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "caller"))
    monkeypatch.setenv("PATH", f"{shims}:{os.environ['PATH']}")
    found: list[str] = []
    verify = AgentToolsScenario.verify

    def look(scenario: AgentToolsScenario, ctx: RunContext, params: Any) -> None:
        verify(scenario, ctx, params)
        found.extend(
            os.path.relpath(f"{d}/{name}", ctx.workdir)
            for d, _, names in os.walk(ctx.workdir)
            for name in names
            if name == ".scm.sqlite"
        )
        found.extend(
            a.env["HOME"] for a in scenario._agents if os.path.exists(a.env["HOME"])
        )

    monkeypatch.setattr(AgentToolsScenario, "verify", look)
    codes, _ = run(tmp_path, {"iterations": 3})

    assert (codes, found) == ([0], [])


def test_workspace_parent_exists_before_startup(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setup makes each agent's directory, so the timed startup clone makes only
    the workspace in it, and no agent's `HOME`."""
    seen: list[tuple[bool, bool]] = []
    run_phase = AgentToolsScenario.run_phase

    def look(
        scenario: AgentToolsScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        params: Any,
        rec: Recorder,
    ) -> None:
        if phase.name.startswith("startup"):
            seen.extend(
                (os.path.isdir(os.path.dirname(a.ws)), os.path.exists(a.env["HOME"]))
                for a in scenario._agents
            )
        run_phase(scenario, phase, ctx, params, rec)

    monkeypatch.setattr(AgentToolsScenario, "run_phase", look)
    codes, _ = run(tmp_path, {"iterations": 1, "agents_per_rank": 2})

    assert (codes, seen) == ([0], [(True, False)] * 2)


def test_tool_children_isolated_from_home(
    small: RepoShape, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every git child, the clone, the steady calls, and verify's status, runs
    without global or system config and with the agent's own home, and the clone
    runs no hook and copies the repo's objects rather than linking them."""
    shims, log = tmp_path / "shims", tmp_path / "git.log"
    shims.mkdir()
    git = shims / "git"
    git.write_text(
        "#!/bin/sh\n"
        f'echo "$GIT_CONFIG_GLOBAL $GIT_CONFIG_NOSYSTEM $HOME $*" >> {log}\n'
        f'exec {shutil.which("git")} "$@"\n'
    )
    git.chmod(0o755)
    monkeypatch.setenv("PATH", f"{shims}:{os.environ['PATH']}")
    codes, record = run(tmp_path, {"iterations": 7, "seed": 53})

    assert codes == [0]
    workdir = os.path.realpath(tmp_path / "t" / f"prism-{record['run_id']}")
    home = Path(workdir) / "agent0" / "home"
    agents = [
        line.split(" ", 3)
        for line in log.read_text().splitlines()
        if " clone " in line
        or line.endswith((" diff --numstat", " status --porcelain"))
    ]
    assert [line[:3] for line in agents] == [["/dev/null", "1", str(home)]] * 3
    assert agents[0][3] == (
        "-c core.hooksPath=/dev/null clone --quiet --no-hardlinks "
        f"{workdir}/hub.git {workdir}/agent0/ws"
    )


def verify_with_faults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corrupt: set[int],
    n: int,
    kind: str,
) -> tuple[list[int | None], dict[str, Any], list[str]]:
    """Run 4 turns of one agent, change each workspace file that verify reads at a
    call in `corrupt`, counted from 1, just before that read, make the `n`th read
    fail as `kind` says, none when `n` is 0, and return the exit codes, the
    record, and the paths verify read."""

    def changed_then_read(path: str) -> Any:
        if len(read) in corrupt:
            with open(path, "ab") as f:
                f.write(b"#")
        return read_digest_and_close(path)

    monkeypatch.setattr(agent_tools, "read_digest_and_close", changed_then_read)
    read = fail_on_call(monkeypatch, agent_tools, "read_digest_and_close", n, kind)
    codes, record = run(tmp_path, {"iterations": 4, "seed": 53})
    return codes, record, read


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize("corrupt", [{1, 2}, {2, 3}], ids=["first-two", "next-two"])
def test_verify_keeps_a_mismatch_through_a_later_raise(
    corrupt: set[int],
    kind: str,
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two workspace files differ and the fourth read raises, for EMFILE, ENFILE,
    a raised EIO, or a bug, and the run still fails with `verify_mismatch` naming
    the first file that differed, with the raise after it."""
    codes, record, read = verify_with_faults(tmp_path, monkeypatch, corrupt, 4, kind)

    message = record["error"]["message"]
    witness = (
        f"agent 0: {read[min(corrupt) - 1]} differs from the repository with the "
        "agent's edits (blake2b)"
    )
    assert (codes, record["error"]["kind"], len(read)) == ([4], "verify_mismatch", 4)
    assert message.split(";")[0] == witness
    assert later_words(kind, read[-1]) in message


@pytest.mark.parametrize(
    ("corrupt", "kind", "want"),
    [
        pytest.param(set(), "none", ([0], None, None), id="healthy"),
        *(
            pytest.param(set(), kind, ([4], "scenario_error", words), id=kind)
            for kind, words in [
                ("EMFILE", "raised EMFILE"),
                ("ENFILE", "raised ENFILE"),
                ("EIO", "Input/output error"),
                ("bug", "bug while reading"),
            ]
        ),
        pytest.param({1}, "none", ([4], "verify_mismatch", "(blake2b)"), id="corrupt"),
        pytest.param(
            {1},
            "fault",
            ([4], "verify_mismatch", "(blake2b); verify faults: read EIO 1"),
            id="corrupt-then-fault",
        ),
        pytest.param(set(), "fault", ([4], "scenario_error", "read EIO 1"), id="fault"),
    ],
)
def test_verify_outcome_without_a_mismatch_and_a_raise(
    corrupt: set[int],
    kind: str,
    want: tuple[list[int], str | None, str | None],
    small: RepoShape,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A healthy run passes, a raise of the fourth read with no file differing
    keeps its own kind, a differing file alone fails with `verify_mismatch`, and
    a read that returns its EIO counts as a verify fault, after the mismatch when
    a file differed."""
    n = 0 if kind == "none" else 4
    codes, record, _ = verify_with_faults(tmp_path, monkeypatch, corrupt, n, kind)

    error = record["error"] or {}
    assert (codes, error.get("kind")) == want[:2]
    assert want[2] is None or want[2] in error["message"]
