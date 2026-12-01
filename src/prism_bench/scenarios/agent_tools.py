# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`agent.tools`, coding agents that act through real tool calls on a seeded
repository. `CommandTable` draws each agent's calls and think gaps from a mix
profile, a think profile, and a RepoShape tree. `normalize` keeps the part of a
call's output that stays the same across workspaces, filesystems and runs, and
`Replay` gives the output and the files that verify expects."""

from __future__ import annotations

import os
import posixpath
import random
import re
import shlex
import shutil
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass, field
from functools import partial
from hashlib import blake2b
from itertools import pairwise
from typing import Annotated, Any, ClassVar, Literal, NamedTuple, get_args

from pydantic import (
    Field,
    NonNegativeInt,
    PositiveInt,
    field_validator,
    model_validator,
)

from prism_bench.dist.context import ContextConflict
from prism_bench.errors import (
    ErrorKind,
    IoError,
    PrismError,
    RequirementMissing,
    ScenarioError,
    UsageError,
    call_each,
    noted,
)
from prism_bench.hostfiles import host_listing
from prism_bench.measure import OpHandle, Recorder, SpanKind
from prism_bench.record import ChildRecord, WorkloadInfo
from prism_bench.runner import (
    error_info,
    expand_target,
    remove_empty,
    remove_tree,
    sum_children,
)
from prism_bench.scenarios.agent_profiles import (
    BLOCK,
    MIX_CLASSES,
    MixClass,
    mix_block,
    mix_profiles,
    mix_sequence,
    resolve,
)
from prism_bench.scenarios.base import (
    Check,
    ParamsBase,
    PhaseSpec,
    Requirement,
    RunContext,
    VerifyContext,
)
from prism_bench.scenarios.child import (
    ChildFailed,
    ChildRun,
    ChildTally,
    only_lines,
    run_child,
)
from prism_bench.scenarios.cpu import CpuReads, LimitWatch
from prism_bench.scenarios.home import Harness, text_pool
from prism_bench.scenarios.reposhape import (
    RepoShape,
    build_repo,
    edit_line,
    repo_shape,
    tree_profiles,
)
from prism_bench.scenarios.swarm import stonewall_ns
from prism_bench.scenarios.think import (
    MAX_THINK_SCALE,
    stratified_uniforms,
    think_profiles,
)
from prism_bench.scenarios.workers import Workers, release_deadline, wait_due
from prism_bench.scenarios.workflow import (
    TreeFile,
    _clone_copies,
    _files_under,
    _judge_written,
    _written_files,
    cleanup_left,
    commit_tree,
    run_git,
)
from prism_bench.stats import lag_summary, latency_histogram
from prism_bench.storage.cache import CachePolicy, IoMode
from prism_bench.storage.clientstats import cgroup_dir
from prism_bench.storage.faults import Fault, missing, read_digest_and_close
from prism_bench.storage.posix import MOUNTINFO, mount_entry
from prism_bench.toolchain import child_env
from prism_bench.units import Millis, PositiveSeconds
from prism_bench.verdict import Failure, outcome

EDIT_VARIANTS = 16
"""The values an edit writes into a module's `EDIT_SLOT`, 0 to 15. A value equal to
the module's own is moved up by 16, so no edit restores the module's bytes."""

EDIT_HELPER = (
    "import sys\n"
    "p, n, v = sys.argv[1], int(sys.argv[2]), sys.argv[3]\n"
    'with open(p, "rb") as f: lines = f.read().split(b"\\n")\n'
    "if len(lines) < n: sys.exit()\n"
    "lines[n - 1] = v.encode()\n"
    'with open(p, "wb") as f: f.write(b"\\n".join(lines))\n'
)
"""The program of an `edit_mode=inplace` edit, which rewrites line `n` of file `p`
with `v` through `O_TRUNC`, as an editor saves. It exits 0 without a write when the
file has fewer than `n - 1` newlines, so verify judges such a file."""

HerdClass = Literal["view", "search", "find", "list", "run", "test", "git", "edit"]
"""A tool class that a herd phase may time alone: every class but `other`, which
stands for the calls of no named tool."""


HOME_PARAMS = (
    "home_target",
    "records_per_call",
    "state_every",
    "db",
    "hooks_per_call",
)
"""The params of the harness home, which only `harness=home` reads."""


class AgentToolsParams(ParamsBase):
    """The params of `agent.tools`."""

    agents_per_rank: PositiveInt = 1
    """Agent processes per rank. Above 1 the rank forks them during setup and only
    coordinates; 1 runs the agent in the rank process."""
    iterations: NonNegativeInt = 20_000
    """Steady turns per agent, a cap when `duration_s` is set; 0 runs no steady
    phase."""
    duration_s: PositiveSeconds | None = 300.0
    """Seconds after which each agent starts no more steady turns, the stonewall;
    null runs all `iterations` turns."""
    mix: str = "bash-only@1"
    """The tool mix, a versioned profile of the share of each tool class (view,
    search, find, list, run, test, git, edit, other) among an agent's calls, each
    made as a shell command. A name without `@<version>` takes the newest
    installed version."""
    think_profile: str = "public-openhands@1"
    """The think profile, a versioned quantile table of the gaps between an agent's
    tool calls, from which each think gap before a steady turn is drawn. A name
    without `@<version>` takes the newest installed version."""
    think_scale: Annotated[float, Field(ge=0, le=MAX_THINK_SCALE)] = 0.1
    """A factor on every think gap: 0 gives no gaps, 0.1 keeps the profile's shape
    at a tenth of its time, and 1 keeps the profile's time. At most
    `MAX_THINK_SCALE`, 1000."""
    tree_profile: str = "repo-medium@1"
    """The shape of the seeded repository each agent works in, a versioned profile
    of a public repository's files, sizes and directories, filled with valid,
    importable Python, unittest modules, text files and a `.gitignore`."""
    edit_mode: Literal["inplace", "sed"] = "inplace"
    """How an `edit` call rewrites a line: `inplace`, a Python child that reads the
    file and writes it again through `O_TRUNC`, as editor tools save; `sed`,
    `sed -i`, which writes a temporary file and renames it over the file. Either
    mode exits 0 and keeps the bytes of a file with too few newlines to reach the
    line."""
    herd_classes: tuple[HerdClass, ...] = ()
    """Tool classes to time alone after steady, one phase `op-<class>` each, in the
    order view, search, find, list, run, test, git, edit, whatever order is
    given."""
    herd_ops: PositiveInt = 1
    """Calls per agent in each `op-<class>` and `spawn` phase."""
    herd_gap_ms: Millis = 0.0
    """Spacing of call starts in an `op-<class>` or `spawn` phase: above 0, call i
    of every agent starts at the shared start time plus i gaps; 0 starts call 0 at
    the shared start time and runs the rest back to back."""
    herd_warmup: NonNegativeInt = 0
    """Untimed runs of each `op-<class>` phase's calls in every agent's workspace,
    after the window of the phase before it closes: 1 warms the page cache, the
    dentry cache and the tools as one earlier call would."""
    spawn_control: bool = False
    """Time one more phase, `spawn`, whose op starts and reaps a child that runs
    `true`, the cost of a child process on this node with no tool work."""
    cleanup: bool = False
    """Remove each agent's workspace with `rm -rf` in a measured last phase,
    `cleanup`, counting a removal that exits 1 only because entries are busy or
    directories not empty, and the entries it leaves, instead of failing the
    run."""
    seed: int = 0
    """Seed of the repository and of every agent's tool calls and think gaps."""
    harness: Literal["none", "home"] = "none"
    """`home` adds a harness's own state to every steady turn, in home_target:
    transcript records appended for each tool call, a state file rewritten by
    temporary file and rename, a SQLite commit, and hook processes, each timed
    inside the turn as a part. `none` runs tool calls only."""
    home_target: str | None = None
    """Directory of the agents' harness homes, such as the users' home mount, where
    each rank expands `$VAR` and `${VAR}` as for --target and the homes go in
    `prism-agent/<run_id>`; null puts them in the run's directory under --target."""
    records_per_call: Annotated[int, Field(ge=0, le=16)] = 2
    """Transcript records each tool call appends to the agent's session file: one
    action record before the call, then an observation record and progress events
    after it; 0 writes no transcript."""
    state_every: NonNegativeInt = 10
    """Every this many turns the agent reads its state file whole and rewrites it
    by writing a temporary file and renaming it over the old one; 0 never."""
    db: Literal["none", "agent"] = "agent"
    """Each turn ends with one SQLite transaction in write-ahead-log mode: `agent`
    commits to the agent's own database, `none` commits nothing."""
    hooks_per_call: Annotated[int, Field(ge=0, le=4)] = 0
    """Hook processes before each tool call: each starts python3 on a hook script
    in the agent's home, which reads the call's action record on stdin and the
    agent's settings file, prints the record's turn and call and a digest of the
    settings, and exits 0."""

    @field_validator("mix")
    @classmethod
    def _mix(cls, value: str) -> str:
        return resolve(mix_profiles(), "mix", value)

    @field_validator("think_profile")
    @classmethod
    def _think(cls, value: str) -> str:
        return resolve(think_profiles(), "think_profile", value)

    @field_validator("tree_profile")
    @classmethod
    def _tree(cls, value: str) -> str:
        profiles = tree_profiles()
        value = resolve(profiles, "tree_profile", value)
        if profiles[value].site_packages is not None:
            raise ValueError(
                f"tree_profile {value} is an env profile, not a repo profile"
            )
        return value

    @model_validator(mode="after")
    def _home_params_need_home(self) -> AgentToolsParams:
        if self.harness == "none":
            for name in HOME_PARAMS:
                if getattr(self, name) != type(self).model_fields[name].default:
                    raise ValueError(f"{name} needs harness=home")
        return self

    @model_validator(mode="after")
    def _home_needs_a_part(self) -> AgentToolsParams:
        if (
            self.harness == "home"
            and self.records_per_call == self.state_every == self.hooks_per_call == 0
            and self.db == "none"
        ):
            raise ValueError(
                "harness=home needs a part: records_per_call, state_every or "
                "hooks_per_call above 0, or db agent"
            )
        return self

    @field_validator("herd_classes")
    @classmethod
    def _herd_order(cls, value: tuple[HerdClass, ...]) -> tuple[HerdClass, ...]:
        twice = next((c for c in value if value.count(c) > 1), None)
        if twice is not None:
            raise ValueError(f"herd_classes lists {twice} twice")
        # One order keys one cell, whatever order a job gives.
        return tuple(sorted(value, key=MIX_CLASSES.index))

    @model_validator(mode="after")
    def _herds_used(self) -> AgentToolsParams:
        herds = bool(self.herd_classes) or self.spawn_control
        if self.herd_gap_ms > 0 and not herds:
            raise ValueError("herd_gap_ms needs herd_classes or spawn_control")
        if self.herd_ops != 1 and not herds:
            raise ValueError("herd_ops needs herd_classes or spawn_control")
        if self.herd_warmup > 0 and not self.herd_classes:
            raise ValueError("herd_warmup needs herd_classes")
        return self

    def tools(self) -> Mapping[str, str]:
        return TOOLS


@dataclass(frozen=True)
class ToolCall:
    """One distinct tool call: its class, the shell command it runs in the agent's
    workspace, the exit code it must give, and
    what `Replay` reads to give its output: `target`, the file of a view or an
    edit, the token of a search, the module name of a find, the directory of a
    list or an other, the module of a run, the test module of a test, or the git
    command; `lines`, the first and last line that a view prints, None for the
    whole file, or the line that an edit rewrites, twice; and `text`, the line
    that an edit writes."""

    cls: MixClass
    command: str
    code: int
    target: str
    lines: tuple[int, int] | None = None
    text: str = ""


class TurnPlan(NamedTuple):
    """One agent's steady turns: `cmd`, the index in `CommandTable.calls` of each
    turn's call in turn order, and `think`, the gap in ns before each turn."""

    cmd: array[int]
    think: array[int]


class CommandTable:
    """The distinct tool calls of one rank's agents, each once in `calls`, and the
    plans that index them. Every command names paths relative to the workspace, so
    every agent of the rank shares one table.

    The text tree `shape` of `params.tree_profile` gives each call's arguments:

    - `view` reads a Python or text file whole or 40 lines of it.
    - `search` greps the Python files for a token that some of them hold, or for
      one planted nowhere.
    - `find` looks up the file name of a module or a test module.
    - `list` lists a directory that holds no Python file, so no call writes
      `__pycache__` there.
    - `run` imports a module and prints its `VALUE_0`, which no edit changes.
    - `test` runs a test module.
    - `edit` writes a module's `EDIT_SLOT`.
    - `git` prints the status or the changed line counts.
    - `other` changes to a directory and prints it."""

    def __init__(self, params: AgentToolsParams, shape: RepoShape) -> None:
        """Raise `UsageError` (kind `validation`, exit 2) when the tree has nothing
        to call for a class that the mix's blocks draw or `herd_classes` names."""
        assert shape.text is not None
        self.calls: list[ToolCall] = []
        self._index: dict[ToolCall, int] = {}
        self._params = params
        texts = dict(zip((path for path, _ in shape.files), shape.text.files))
        dirs = [d or "." for d in shape.dirs]
        with_py = {posixpath.dirname(p) or "." for p in texts if p.endswith(".py")}
        self._views = [
            (path, data.count(b"\n"))
            for path, data in texts.items()
            if data and path.endswith((".py", ".txt"))
        ]
        self._tokens = [
            t.name
            for t in shape.text.tokens
            if any(p.endswith(".py") for p, _ in t.hits)
        ]
        self._absent = [t.name for t in shape.text.tokens if not t.hits]
        self._stems = sorted(
            {posixpath.basename(m.path)[:-3] for m in shape.text.modules}
            | {s.dotted.rpartition(".")[2] for s in shape.text.suites}
        )
        self._lists = [d for d in dirs if d not in with_py]
        self._runs: list[str] = []
        self._edits: list[tuple[str, int, int]] = []
        for m in shape.text.modules:
            lines = texts[m.path].split(b"\n")
            if lines[m.slot_line].startswith(b"VALUE_0 = "):
                self._runs.append(m.dotted)
            built = int(lines[m.slot_line - 1].split(b'"')[1], 16)
            self._edits.append((m.path, m.slot_line, built))
        self._suites = [s.dotted for s in shape.text.suites]
        self._dirs = dirs
        needs: dict[MixClass, tuple[Sequence[object], str]] = {
            "view": (self._views, "Python or text file"),
            "search": (self._tokens, "token in a Python file"),
            "find": (self._stems, "module"),
            "list": (self._lists, "directory without Python files"),
            "run": (self._runs, "module with a VALUE_0"),
            "test": (self._suites, "test module"),
            "edit": (self._edits, "module"),
        }
        used = {cls for cls, _ in mix_block(mix_profiles()[params.mix])}
        used |= set(params.herd_classes)
        for cls, (targets, what) in needs.items():
            if cls in used and not targets:
                raise UsageError(
                    ErrorKind.VALIDATION,
                    f"tree_profile {shape.profile} has no {what} for the {cls} class",
                )

    def turns(self, agent: int) -> TurnPlan:
        """Return the `iterations` steady turns of global agent `agent`. Each call's
        class is `mix_sequence`'s for key `<seed>:<agent>`, and its arguments come
        in call order from `random.Random(f"{seed}:{agent}:args")`. Each gap is the
        think profile's pause, times `think_scale`, at one of `stratified_uniforms`
        with key `<seed>:<agent>:think` and blocks of 100. So every 100 turns take
        one gap from each percentile of the profile. At `think_scale` 0 every gap
        is 0 and nothing is drawn."""
        p = self._params
        n = p.iterations
        rng = random.Random(f"{p.seed}:{agent}:args")
        sequence = mix_sequence(mix_profiles()[p.mix], f"{p.seed}:{agent}", n)
        cmd = array("I", (self._add(self._draw(c, rng)) for c, _ in sequence))
        if p.think_scale == 0:
            return TurnPlan(cmd, array("q", [0]) * n)
        profile = think_profiles()[p.think_profile]
        uniforms = stratified_uniforms(f"{p.seed}:{agent}:think", n, 100)
        think = array(
            "q", (round(profile.seconds(u) * p.think_scale * 1e9) for u in uniforms)
        )
        return TurnPlan(cmd, think)

    def herd(self, cls: HerdClass) -> list[int]:
        """Return the calls of phase `op-<cls>`, `herd_ops` calls of class `cls`
        whose arguments come in call order from `random.Random(f"{seed}:herd:{cls}")`,
        so every agent of every rank runs the same calls."""
        p = self._params
        rng = random.Random(f"{p.seed}:herd:{cls}")
        return [self._add(self._draw(cls, rng)) for _ in range(p.herd_ops)]

    def _add(self, call: ToolCall) -> int:
        index = self._index.setdefault(call, len(self.calls))
        if index == len(self.calls):
            self.calls.append(call)
        return index

    def _draw(self, cls: MixClass, rng: random.Random) -> ToolCall:
        code, lines, text = 0, None, ""
        match cls:
            case "view":
                target, count = rng.choice(self._views)
                tool = rng.choices(("sed", "head", "cat"), weights=(3, 1, 1))[0]
                if tool == "sed":
                    a = rng.randint(1, max(1, count - 39))
                    lines = (a, a + 39)
                    argv = ["sed", "-n", f"{a},{a + 39}p", target]
                elif tool == "head":
                    lines = (1, 40)
                    argv = ["head", "-n", "40", target]
                else:
                    argv = ["cat", target]
            case "search":
                if rng.random() < 0.8:
                    target = rng.choice(self._tokens)
                else:
                    target, code = rng.choice(self._absent), 1
                argv = ["grep", "-rn", "--include=*.py", target, "."]
            case "find":
                target = rng.choice(self._stems)
                argv = ["find", ".", "-name", f"{target}.py"]
            case "list":
                target = rng.choice(self._lists)
                argv = ["ls", "-la", target]
            case "run":
                target = rng.choice(self._runs)
                argv = ["python3", "-c", f"import {target} as m; print(m.VALUE_0)"]
            case "test":
                target = rng.choice(self._suites)
                argv = ["python3", "-m", "unittest", "-q", target]
            case "edit":
                target, line, built = rng.choice(self._edits)
                value = rng.randrange(EDIT_VARIANTS)
                if value == built:
                    value += EDIT_VARIANTS
                lines, text = (line, line), edit_line(value).decode().removesuffix("\n")
                if self._params.edit_mode == "inplace":
                    argv = ["python3", "-I", "-c", EDIT_HELPER, target, str(line), text]
                else:
                    argv = ["sed", "-i", f"{line}s/.*/{text}/", target]
            case "git":
                target = rng.choice(("status", "diff"))
                argv = [
                    "git",
                    target,
                    "--porcelain" if target == "status" else "--numstat",
                ]
            case "other":
                target = rng.choice(self._dirs)
                command = f"cd {shlex.quote(target)} && pwd"
                return ToolCall(cls, command, code, target)
        return ToolCall(cls, shlex.join(argv), code, target, lines, text)


_RAN = re.compile(rb"^Ran (\d+) tests? in [0-9.]+s$", re.MULTILINE)

_LS_NAME = re.compile(rb" [A-Z][a-z]{2} [ \d]\d (?:\d\d:\d\d| \d{4}) (.*)")
"""The name that ends a line of `ls -l` under `LC_ALL=C`, after its time, as
`Nov 14 12:00` for a recent file or `Nov  4  2025` for an older one."""


def normalize(cls: MixClass, stdout: bytes, stderr: bytes, ws: str) -> bytes:
    """Return the bytes of a call's output that verify compares, from its stdout
    and stderr in the workspace `ws`. A search's or find's lines are sorted
    bytewise, since their walk follows the directory order of the filesystem. A
    list keeps only each entry's name, one per line, the text after the time of
    each line of `ls -la` after its `total` line, without `.` and `..`, in the
    bytewise order `ls` prints under the `LC_ALL=C` that `child_env` sets, since
    sizes, times and link counts differ between workspaces and filesystems. The
    name is found after the time, not by field count, because an owner or group
    name can hold a space, as `domain users` from SSSD does. A test keeps
    only `ran=<n>`, the count of tests from unittest's stderr, or `unparsed`
    without one, so its timings do not count. `other` writes `ws` as `$WS`, so
    `ws` must be the physical path that `pwd` prints. Every other class keeps its
    stdout."""
    match cls:
        case "search" | "find":
            return b"".join(line + b"\n" for line in sorted(stdout.splitlines()))
        case "list":
            names = [
                hit[1] if (hit := _LS_NAME.search(line)) else line
                for line in stdout.splitlines()[1:]
            ]
            return b"".join(name + b"\n" for name in names if name not in (b".", b".."))
        case "test":
            ran = _RAN.search(stderr)
            return b"ran=%s\n" % ran[1] if ran else b"unparsed\n"
        case "other":
            return stdout.replace(ws.encode(), b"$WS")
        case _:
            return stdout


def output_digest(data: bytes) -> bytes:
    """Return the 16-byte blake2b of `data`, a call's normalized output."""
    return blake2b(data, digest_size=16).digest()


def _shown(data: bytes, lines: tuple[int, int] | None) -> bytes:
    """Return what a view of `lines`, the first and last, or of the whole file for
    None, prints of a file that holds `data`."""
    if lines is None:
        return data
    first, last = lines
    parts = data.split(b"\n", last)
    shown = b"\n".join(parts[first - 1 : last])
    return shown + b"\n" if len(parts) > last else shown


def _rewrite_line(data: bytes, line: int, text: str) -> bytes:
    """Return `data` with line `line` set to `text`, as `EDIT_HELPER` writes it."""
    lines = data.split(b"\n")
    lines[line - 1] = text.encode()
    return b"\n".join(lines)


def _sorted_lines(lines: Iterable[str]) -> bytes:
    return "".join(f"{line}\n" for line in sorted(lines)).encode()


class Replay:
    """A workspace of the text tree `shape` as one agent's calls leave it: `files`
    holds each file's bytes by path, with the edits that `output` has met."""

    def __init__(self, shape: RepoShape) -> None:
        assert shape.text is not None
        paths = [path for path, _ in shape.files]
        self.files = dict(zip(paths, shape.text.files))
        self._edited: set[str] = set()
        self._values = {
            m.dotted: self.files[m.path].split(b"\n")[m.slot_line]
            for m in shape.text.modules
        }
        self._tests = {s.dotted: s.tests for s in shape.text.suites}
        self._hits = {
            t.name: [
                f"./{path}:{line}:# {t.name}"
                for path, line in t.hits
                if path.endswith(".py")
            ]
            for t in shape.text.tokens
        }
        self._named: dict[str, list[str]] = {}
        for path in paths:
            self._named.setdefault(posixpath.basename(path), []).append(path)
        # A clone's root also holds `.git`.
        self._entries: dict[str, set[str]] = {d or ".": set() for d in shape.dirs}
        self._entries["."].add(".git")
        for path in (*shape.dirs[1:], *paths):
            parent, _, name = path.rpartition("/")
            self._entries[parent or "."].add(name)

    def output(self, call: ToolCall) -> bytes:
        """Return what `normalize` keeps of the output of `call` in the workspace
        now, with `$WS` for the workspace's path, and apply it when it is an
        edit."""
        match call.cls:
            case "view":
                return _shown(self.files[call.target], call.lines)
            case "search":
                return _sorted_lines(self._hits[call.target])
            case "find":
                return _sorted_lines(f"./{p}" for p in self._named[f"{call.target}.py"])
            case "list":
                return _sorted_lines(self._entries[call.target])
            case "run":
                return self._values[call.target].removeprefix(b"VALUE_0 = ") + b"\n"
            case "test":
                return b"ran=%d\n" % self._tests[call.target]
            case "edit":
                assert call.lines is not None
                data = self.files[call.target]
                self.files[call.target] = _rewrite_line(data, call.lines[0], call.text)
                self._edited.add(call.target)
                return b""
            case "git":
                return self.git(call.target)
            case "other":
                return (
                    b"$WS\n" if call.target == "." else f"$WS/{call.target}\n".encode()
                )

    def git(self, command: str) -> bytes:
        """Return what `git status --porcelain`, for `command` `status`, or `git
        diff --numstat`, for `diff`, prints in the workspace now: one line per
        edited file, since an edit rewrites one line and never restores it."""
        row = " M {}" if command == "status" else "1\t1\t{}"
        return _sorted_lines(row.format(path) for path in self._edited)


TOOLS: Mapping[str, str] = {
    "sh": "/bin/sh",
    **{
        name: name
        for name in ("git", "python3", "grep", "sed", "find", "cat", "head", "ls")
    },
    "true": "true",
    "rm": "rm",
}
"""The tools the agents' calls run, by name, as the command that runs each, which
setup finds on every rank and the runner identifies on every node. Every call
runs through `sh`, a `spawn` op runs `true`, and a `cleanup` op `rm`."""
_FORKED_IO = (
    "children of forked agent processes, which the rank's /proc/self/io does not count"
)
"""Why a phase's `child.io` is None when the agents run in their own processes."""
_OWN_IO = (
    "children of turns with the agent's own file IO, which the rank's /proc/self/io "
    "counts with theirs"
)
"""Why `child.io` of phase `steady` is None under `harness=home`: the rank's
/proc/self/io counters hold the harness's transcript and state IO beside the
children's."""


@dataclass
class _Agent:
    """One agent of this rank: its global index, its workspace's physical path,
    the environment of its children, its plan, the digest of each planned steady
    call's output, 16 bytes each, the same of each call of each `op-<class>`
    phase, by phase, the number of steady turns it ran, and its harness home under
    `harness=home`. The rank gets a forked agent's turn count from its steady
    frame. The turns of its last steady phase also leave `spans`, the
    clock readings that bound each turn's span, `think_ns`, the ns it spent in
    think gaps, and `children`, the children of its calls."""

    g: int
    ws: str
    env: dict[str, str]
    plan: TurnPlan
    digests: bytearray
    herds: dict[str, bytearray]
    turns: int = 0
    home: Harness | None = None
    spans: list[tuple[int, int]] = field(default_factory=list)
    think_ns: int = 0
    children: ChildTally = field(default_factory=ChildTally)


@contextmanager
def _span(
    rec: Recorder, nbytes: int, spans: list[tuple[int, int]]
) -> Iterator[OpHandle]:
    """Time one op of `nbytes` in `rec`, then append the clock readings that
    bound its span to `spans`."""
    with rec.op(nbytes) as op:
        yield op
    spans.append((op.t0_ns, op.t1_ns))


def _herd_doc(extras: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the raw doc of a phase whose agents start together from what each
    agent of the rank kept of it, by k."""
    return {
        "go_miss_ns": lag_summary([m for e in extras for m in e["go_miss_ns"]]),
        "burst_ns": [max(ends) for ends in zip(*(e["burst_ns"] for e in extras))],
        "op_ns": [e["op_ns"] for e in extras],
    }


def build_hub(src: str, hub: str, shape: RepoShape) -> None:
    """Build the repository of `shape` under `src` and commit it to the bare repo
    `hub`, repacked so a clone holds one pack, not one file per object. Raises
    `ScenarioError` (kind `scenario_error`, exit 4) when git exits nonzero."""
    build_repo(src, shape)
    commit_tree(src, hub)
    run_git(f"--git-dir={hub}", "repack", "-a", "-d", "--quiet")


def _raise_failed(failed: Iterable[PrismError]) -> None:
    """Raise one error for `failed`, the failures of a rank's forked agents, the
    deaths first and then each agent's in agent order, as `verdict.outcome` orders
    and words the failures of a rank's workers, which name no rank, the others
    after the lead as `also failed, <kind>: <words>`, or return when there is
    none."""
    failures = {
        i: Failure(kind=err.kind, message=err.message, rank=None)
        for i, err in enumerate(failed)
    }
    if (lead := outcome(failures, {}, [], frozenset(), ranked=False)) is not None:
        raise PrismError(lead.kind, lead.message)


def _reported(frames: Iterable[Mapping[str, Any] | None]) -> list[PrismError]:
    """Return the error of each of the forked agents' `frames` that holds one, with
    the kind and message its agent gave."""
    return [
        PrismError(ErrorKind(f["error"][0]), f["error"][1])
        for f in frames
        if f is not None and f.get("error")
    ]


def _output_differs(g: int, where: str, j: int, call: ToolCall, got: bytes) -> str:
    """Name call `j` of `where` of agent `g`, whose output digest `got` differs from
    the replay's."""
    return (
        f"agent {g} {where} call {j} ({call.cls}) {call.command}: output differs "
        "from the replay of the repository and the agent's edits"
    )


def _missing(g: int, path: str) -> str:
    """Name the workspace file `path` of agent `g`, which a read found missing."""
    return f"agent {g}: {path} is missing"


def _file_differs(g: int, path: str, want: bytes, got: bytes) -> str | None:
    """Name the workspace file `path` of agent `g` when `got`, its blake2b, is not
    `want`, the replay's, else return None."""
    if got == want:
        return None
    return (
        f"agent {g}: {path} differs from the repository with the agent's edits "
        "(blake2b)"
    )


def _status_differs(agent: _Agent, planned: bytes, listed: bytes) -> str:
    """Name the first line by which `listed`, what `git status --porcelain` printed
    in `agent`'s workspace, differs from `planned`, what the replay's edits give:
    a planned edit it does not list, else a line no planned edit gives."""
    want = planned.decode().splitlines()
    lines = listed.decode(errors="replace").splitlines()
    lost = [line for line in want if line not in lines]
    if lost:
        return (
            f"agent {agent.g}: git status does not list "
            f"{agent.ws}/{lost[0][3:]} as M, which a planned edit gives"
        )
    extra = next(line for line in lines if line not in want)
    return (
        f"agent {agent.g}: git status lists {agent.ws}/{extra[3:]} as "
        f"{extra[:2].strip()}, which no planned edit gives"
    )


class AgentToolsScenario:
    """Run coding agents whose tool calls are child processes on a seeded repository.

    Setup has rank 0 commit the text tree of `tree_profile` into one packed bare
    repo, untimed, and plans every call and think gap. A `startup` op is one agent's
    `git clone --no-hardlinks` of the repo into its own workspace. A `steady` op is
    one turn, the agent's planned call as a `/bin/sh -c` child in its workspace,
    timed from the creation of its output pipes until it has exited and its pipes
    have closed, and under `harness=home` also the turn's session file appends,
    `hooks_per_call` `python3` hooks, SQLite commit, and state file rewrite. An
    `op-<class>` op is one call of that class, a `spawn` op one child that runs
    `true`, and a `cleanup` op one agent's `rm -rf` of its workspace. Under
    `harness=home` each turn's hook outputs, commit damage, and state read are
    judged after its span. Verify replays every call's output hash from the
    seed and the agent's edits, checks each tracked file of each workspace, its
    copies of the `HEAD` and `objects/` files that setup read from the repo, and
    its `git status`, and under `harness=home` the session file, the state file,
    and the turn database, and the run fails with `verify_mismatch` (exit 4) on
    a difference. A steady turn, herd call, or herd warmup run that raises has
    its agent judge the timed calls it made before that one and its workspace
    the same way, after the window, leaving out its harness home and, after a
    failed edit, the edited file's content and `git status`. After a failed warmup run
    of a forked agent the rank, which runs the warmup, judges only that agent's
    workspace, since the agent's own process holds its call outputs. A rank
    that lacks a tool of `TOOLS` raises
    `RequirementMissing` (`missing_dependency`, exit 3), a call that exits
    other than as planned, a hook that exits other than 0, a failed commit, or a
    failed clone raises `ScenarioError` (`scenario_error`, exit 4), a tree with
    nothing to call for a class raises `UsageError` (`validation`, exit 2), and a
    rank that does not see rank 0's repo raises `ContextConflict`
    (`context_conflict`, exit 2). Setup also has rank 0 read each file of the repo
    back for its size and blake2b, and after a failed clone the agent rereads those
    files, where one that is missing or differs leads as `verify_mismatch`.

    For cache preparation, `startup` names the bare repo and the rank's empty
    agent directories, `steady` names its agent directories and any harness
    directories and session files, each `op-<class>` and `cleanup` names its
    agent directories, and `spawn` names no paths.

    See the benchmark page.
    """

    name: ClassVar[str] = "agent.tools"
    version: ClassVar[int] = 2
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit=(
            "one agent's workspace start, tool turn, herd call, spawn, or workspace "
            "removal"
        ),
        phase_op_unit={
            "startup": "one agent's workspace start",
            "steady": "one tool turn of one agent",
            **{f"op-{c}": f"one {c} call" for c in get_args(HerdClass)},
            "spawn": "one start and reap of a child that runs true",
            "cleanup": "one agent's workspace removal",
        },
        synchronized=False,
        param_scale={
            "agents_per_rank": "per_rank",
            "iterations": "per_rank",
            "herd_ops": "per_rank",
        },
    )
    Params = AgentToolsParams
    requires: ClassVar[frozenset[Requirement]] = frozenset({"git"})

    _git: str
    _true: str
    _rm: str
    _python3: str
    _hub: str
    _hub_files: list[TreeFile]
    """The size and digest of each hub file read back by rank 0 in setup."""
    _shape: RepoShape
    _table: CommandTable
    _herds: dict[str, list[int]]
    """The calls of each `op-<class>` phase, by phase name, in phase order."""
    _warmups: dict[str, str]
    """The `op-<class>` phase that follows each phase, by the name of the phase
    before it."""
    _checked: str | None
    """The phase before the cleanup, after whose window the workspaces are
    checked, None without a cleanup."""
    _ended: str
    """The phase that a forked agent process ran last."""
    _checks: dict[str, Check]
    """This process's check of wrong data in each phase that made one, by phase
    name, so a phase's turns and the check before the cleanup that follows it
    count their reads in one check, as `Store._read` asks."""
    _agents: list[_Agent]
    _outside: str | None
    """The harness homes' root under `home_target`, outside the run's directory, so
    teardown removes it."""
    _home_mount: dict[str, Any]
    """The path, filesystem type, and mount options of the harness homes' root."""
    _k: int
    """The index of the agent that a forked agent process runs."""
    _workers: Workers
    _cpu: CpuReads
    _watch: LimitWatch = LimitWatch(None)
    """The watch of the limit files of the rank's cgroup, armed in setup and
    closed in release, which also runs after a setup that failed before it, so
    it starts unarmed."""

    @staticmethod
    def child_phases(params: AgentToolsParams) -> frozenset[str]:
        """The phases whose op is one child: every phase but `steady` when a turn
        holds harness parts."""
        names = {p.name for p in AgentToolsScenario().phases(params)}
        if params.harness == "home":
            names.discard("steady")
        return frozenset(names)

    def phases(self, params: AgentToolsParams) -> list[PhaseSpec]:
        agents = params.agents_per_rank

        def herd(name: str, ops: int) -> PhaseSpec:
            # Every agent of every rank starts the phase's ops together.
            return PhaseSpec(
                name, SpanKind.MEASURED, CachePolicy.AS_IS, ops, aligned_start=True
            )

        phases = [herd("startup", agents)]
        if params.iterations:
            phases.append(
                PhaseSpec(
                    "steady",
                    SpanKind.MEASURED,
                    CachePolicy.AS_IS,
                    params.iterations * agents,
                    stonewall_ns(params.duration_s),
                )
            )
        phases += [
            herd(f"op-{c}", params.herd_ops * agents) for c in params.herd_classes
        ]
        if params.spawn_control:
            phases.append(herd("spawn", params.herd_ops * agents))
        if params.cleanup:
            phases.append(
                PhaseSpec("cleanup", SpanKind.MEASURED, CachePolicy.AS_IS, agents)
            )
        return phases

    def setup(self, ctx: RunContext, params: AgentToolsParams) -> None:
        rank = ctx.rank.rank
        forks = params.agents_per_rank if params.agents_per_rank > 1 else 0
        self._workers = Workers(
            forks,
            lambda k: f"agent process {k} of rank {rank}",
            alive=ctx.comm.check_alive,
        )
        self._agents = []
        self._checks = {}
        self._outside = None

        def ready_rank() -> str | None:
            self._watch = LimitWatch(cgroup_dir())
            self._cpu = CpuReads(ctx, self._watch, self._workers)
            ctx.record_data(IoMode.BUFFERED, None, params.seed)
            if params.home_target is not None:
                base = expand_target(params.home_target, os.environ)
                self._outside = f"{base}/prism-agent/{ctx.run_id}"
            return next(
                (n for n, cmd in TOOLS.items() if shutil.which(cmd) is None), None
            )

        # Every rank agrees on the first lacking rank before rank 0 builds, so a
        # missing tool fails the run before any rank writes a file, not mid-turn.
        found = ctx.step(ready_rank)
        missing = next(((n, r) for r, n in enumerate(found) if n), None)
        if missing is not None:
            name, lacking = missing
            raise RequirementMissing(
                f"requirement {name} is not met on rank {lacking}: install {name} "
                "and put it on PATH on every node",
                lacking,
            )
        # Each clone, spawn, and hook runs these paths, so no PATH search falls
        # inside a span.
        self._git = str(shutil.which("git"))
        self._true = str(shutil.which("true"))
        self._rm = str(shutil.which("rm"))
        self._python3 = str(shutil.which("python3"))
        self._shape = repo_shape(params.tree_profile, params.seed, "text")
        self._table = CommandTable(params, self._shape)
        self._herds = {f"op-{c}": self._table.herd(c) for c in params.herd_classes}
        names = [p.name for p in self.phases(params)]
        self._warmups = {
            before: name for before, name in pairwise(names) if name in self._herds
        }
        self._checked = next(
            (before for before, name in pairwise(names) if name == "cleanup"), None
        )
        self._hub = f"{ctx.workdir}/hub.git"
        root = self._outside or f"{ctx.workdir}/harness"

        def build() -> list[dict[str, Any]] | None:
            if rank != 0:
                return None
            build_hub(f"{ctx.workdir}/src", self._hub, self._shape)
            return [
                f.model_dump()
                for f in _written_files(self._hub, _files_under(self._hub))
            ]

        hub_files = ctx.step(build)[0]
        assert hub_files is not None
        self._hub_files = [TreeFile.model_validate(file) for file in hub_files]
        if not os.path.isdir(self._hub):
            raise ContextConflict(
                f"agent.tools needs one --target directory that every rank sees; "
                f"rank {rank} does not see {self._hub}, which rank 0 built"
            )
        path = os.environ.get("PATH", os.defpath)
        pool = text_pool(params.seed) if params.harness == "home" else None
        first = rank * params.agents_per_rank
        for g in range(first, first + params.agents_per_rank):
            # The startup clone then makes only the workspace inside its span. No
            # step makes the children's HOME, so a helper that writes under HOME after
            # its git exits, as a site git wrapper may, writes nothing on the target
            # unless it or a child makes HOME.
            os.makedirs(f"{ctx.workdir}/agent{g}")
            home = f"{ctx.workdir}/agent{g}/home"
            plan = self._table.turns(g)
            agent = _Agent(
                g,
                # `pwd` prints the physical path, which `normalize` replaces.
                os.path.realpath(f"{ctx.workdir}/agent{g}") + "/ws",
                child_env(path=path, home=home, seed=params.seed),
                plan,
                bytearray(16 * len(plan.cmd)),
                {name: bytearray(16 * params.herd_ops) for name in self._herds},
            )
            self._agents.append(agent)
            if pool is not None:
                db = f"{root}/agent{g}/turns.sqlite" if params.db == "agent" else None
                agent.home = Harness(
                    root,
                    g,
                    pool,
                    params.records_per_call,
                    params.state_every,
                    len(plan.cmd),
                    ctx.clock,
                    db,
                    params.hooks_per_call,
                )
        if pool is not None:
            entry = mount_entry(host_listing(MOUNTINFO), os.path.realpath(root))
            self._home_mount = {
                "path": root,
                "fs_type": entry.fs_type,
                "mount_options": entry.options,
            }
        homes = [a.home for a in self._agents if a.home is not None]
        agents = [f"{ctx.workdir}/agent{a.g}" for a in self._agents]
        trees = {
            "startup": [self._hub, *agents],
            "steady": [*agents, *(os.path.dirname(home.state) for home in homes)],
            "spawn": [],
        }
        for name in names:
            ctx.cache_trees(name, trees.get(name, agents))
        if params.records_per_call:
            ctx.cache_files("steady", [home.transcript for home in homes])

        # The home's files go first, so that a stored fault lands where only the
        # home's checks read it.
        files = [path for path, _ in self._shape.files]
        checked = [path for home in homes for path in home.checked_files] + [
            f"{a.ws}/{path}" for a in self._agents for path in files
        ]
        checked.extend(
            path
            for a in self._agents
            for path in (f"{a.ws}/.git/objects", f"{a.ws}/.git/HEAD")
        )
        ctx.read_set(self._checked or "verify", checked)
        if forks:
            self._fork(ctx, params)
        elif (harness := self._agents[0].home) is not None:
            harness.connect(ctx.check("setup"))

    def _fork(self, ctx: RunContext, params: AgentToolsParams) -> None:
        """Fork one process per agent of this rank, agent k running its share of
        each phase, after the window of the steady phase its `_steady_share`,
        which the steady raw doc reads, after the window of the phase before the
        cleanup its own check, and, when the rank's verify asks, its own verify."""

        def init(k: int) -> None:
            self._k = k
            if (home := self._agents[k].home) is not None:
                home.connect(ctx.check("setup"))

        def body(phase: PhaseSpec, rec: Recorder) -> dict[str, Any]:
            self._ended, self._ran = phase.name, False
            tally, extra = self._run_agent(
                phase, ctx, params, rec, self._agents[self._k]
            )
            self._ran = True
            return {**extra, "child": tally.record(None, _FORKED_IO).model_dump()}

        def report() -> dict[str, Any]:
            agent = self._agents[self._k]
            frame = {}
            if self._ended == "steady":
                frame = self._steady_share(agent)
            if self._ended != self._checked or not self._ran:
                return frame
            try:
                self._verify_agent(
                    self._check(ctx, self._ended), agent, self._ended, params
                )
            except PrismError as err:
                # The rank raises it, and the frame keeps the share beside it.
                failed = error_info(err, ctx.rank.rank)
                frame["error"] = [failed.kind.value, failed.message]
            return frame

        def verify() -> dict[str, Any]:
            # The workspaces were checked before the cleanup removed them, so
            # under cleanup the agent answers only to close its files before it exits.
            if not params.cleanup:
                self._verify_agent(
                    ctx.check("verify"), self._agents[self._k], "verify", params
                )
            return {}

        phases = self.phases(params)
        self._workers.start(ctx, phases, init, body, report, verify)

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AgentToolsParams,
        rec: Recorder,
    ) -> None:
        if self._workers.pids:
            try:
                frames = self._workers.run_phase(ctx, phase, rec)
            finally:
                if phase.name == self._checked:
                    # The cleanup removes the workspaces, so each forked agent
                    # checks its own in its report of the phase before it, also
                    # when another agent's failure ended the phase.
                    ctx.defer_call(
                        lambda: _raise_failed(_reported(self._workers.reports))
                    )
            extras = [f["extra"] for f in frames]
            records = [ChildRecord.model_validate(e["child"]) for e in extras]
            child = sum_children(records, None, _FORKED_IO)
            ctx.defer_call(lambda: ctx.keep_child(phase.name, child))
        else:
            tally, extra = self._run_agent(phase, ctx, params, rec, self._agents[0])
            extras = [extra]
            own_io = phase.name == "steady" and self._agents[0].home is not None
            ctx.defer_call(
                lambda: ctx.keep_child(
                    phase.name,
                    tally.record(None, _OWN_IO)
                    if own_io
                    else tally.finish(ctx.proc_io[phase.name]),
                )
            )
        if phase.name == "steady":
            turns = [e["turns"] for e in extras]
            parts = [e.get("parts", {}) for e in extras]
            hooks = [
                ChildRecord.model_validate(e["hooks"]) for e in extras if "hooks" in e
            ]

            def keep_steady() -> None:
                if self._workers.pids:
                    for agent, count in zip(self._agents, turns, strict=True):
                        agent.turns = count
                    shares = self._workers.complete_reports()
                else:
                    shares = [self._steady_share(self._agents[0])]
                if shares is None:
                    return
                doc = self._steady_doc(ctx, params, turns, parts, hooks, shares)
                ctx.keep_raw(phase.name, doc)

            ctx.defer_call(keep_steady)
        elif phase.name == "cleanup":
            witness = next(
                (e["witness"] for e in extras if e["witness"] is not None), None
            )
            ctx.defer_call(
                lambda: ctx.keep_raw(
                    phase.name,
                    {
                        "cleanup_left": cleanup_left([a.ws for a in self._agents]),
                        "cleanup_witness": witness,
                    },
                )
            )
        else:
            ctx.defer_call(lambda: ctx.keep_raw(phase.name, _herd_doc(extras)))
        if phase.name in self._warmups:
            ctx.defer_next(lambda: self._warm(ctx, phase.name, params))
        if phase.name == self._checked and not self._workers.pids:
            # The cleanup removes the workspaces, so they are checked after the
            # window of the phase before it.
            ctx.defer_call(
                lambda: self._verify_agent(
                    self._check(ctx, phase.name), self._agents[0], phase.name, params
                )
            )

    def _steady_doc(
        self,
        ctx: RunContext,
        params: AgentToolsParams,
        turns: Sequence[int],
        parts: Sequence[Mapping[str, Mapping[str, int]]],
        hooks: Sequence[ChildRecord],
        shares: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Return the raw doc of phase `steady`, from each agent's `_steady_share`
        in `shares`: `agent_ops`, the turns each agent
        ran, by k, `class_calls`, the calls the rank's agents ran of each class,
        `mix_planned`, each class's percent of the calls of one block of the mix,
        `class_cpu`, the CPU of the children of each class's calls, summed over
        each agent's `_steady_share`, `class_latency`, the `log2-linear-32`
        histogram of each class's turn latencies, `class_span_ns`, their sum,
        `agent_think_ns` from the shares by k, `think_ns`, the `lag_summary` of
        the planned gaps of the turns that ran, and `cpu`, the node's CPU doc with
        each agent's children's run-queue wait as its `run_delay_ns`. Under
        `harness=home` it also has `turn_part_ns`, the `ops` and `ns` of each turn
        part summed over `parts`, each agent's sums, `hooks`, the hook processes
        of `hooks`, each agent's, counted together, and `mounts`, whose `home` is
        the mount of the harness homes' root."""
        calls = Counter(
            self._table.calls[i].cls
            for agent, n in zip(self._agents, turns, strict=True)
            for i in agent.plan.cmd[:n]
        )
        planned = Counter(cls for cls, _ in mix_block(mix_profiles()[params.mix]))
        cpu: dict[str, Counter[str]] = defaultdict(Counter)
        for share in shares:
            for cls, add in share["class_cpu"].items():
                cpu[cls].update(add)
        latency: dict[str, list[int]] = defaultdict(list)
        for agent, n, share in zip(self._agents, turns, shares, strict=True):
            for i, ns in zip(agent.plan.cmd[:n], share["turn_ns"], strict=True):
                latency[self._table.calls[i].cls].append(ns)
        doc: dict[str, Any] = {
            "agent_ops": list(turns),
            "class_calls": dict(sorted(calls.items())),
            "mix_planned": {cls: 100 * n / BLOCK for cls, n in sorted(planned.items())},
            "class_cpu": {cls: dict(cpu[cls]) for cls in sorted(cpu)},
            "class_latency": {
                cls: asdict(latency_histogram(sorted(latency[cls])))
                for cls in sorted(latency)
            },
            "class_span_ns": {cls: sum(latency[cls]) for cls in sorted(latency)},
            "agent_think_ns": [share["think_ns"] for share in shares],
            "think_ns": lag_summary(
                [
                    gap
                    for agent, n in zip(self._agents, turns, strict=True)
                    for gap in agent.plan.think[:n]
                ]
            ),
            "cpu": self._cpu.doc(
                ctx,
                "steady",
                [share["run_delay_ns"] for share in shares],
                throttle=True,
            ),
        }
        if params.harness == "home":
            sums: dict[str, Counter[str]] = defaultdict(Counter)
            for agent_parts in parts:
                for part, add in agent_parts.items():
                    sums[part].update(add)
            doc["turn_part_ns"] = {part: dict(sums[part]) for part in sorted(sums)}
            doc["hooks"] = sum_children(hooks, None, _OWN_IO).model_dump()
            doc["mounts"] = {"home": self._home_mount}
        return doc

    def _steady_share(self, agent: _Agent) -> dict[str, Any]:
        """Return what the steady raw doc keeps of `agent`'s steady turns, read
        after the window: `think_ns`, its time in think gaps, `run_delay_ns`, the
        summed run-queue wait of its calls' children, None when one could not be
        read, `class_cpu`, by class, the count of its calls' children and their
        user and system CPU in µs and voluntary switches, and `turn_ns`, each
        turn's latency in turn order."""
        classes = (self._table.calls[i].cls for i in agent.plan.cmd[: agent.turns])
        cpu: dict[str, Counter[str]] = defaultdict(Counter)
        # A turn that raised counts in no turns, but its child may count in the
        # tally, so the classes end first.
        for cls, used in zip(classes, agent.children.cpus, strict=False):
            cpu[cls].update(
                children=1,
                user_us=used["user_us"],
                system_us=used["system_us"],
                voluntary_switches=used["voluntary_switches"],
            )
        return {
            "think_ns": agent.think_ns,
            "run_delay_ns": agent.children.run_delay_ns,
            "class_cpu": {cls: dict(n) for cls, n in cpu.items()},
            "turn_ns": [end - start for start, end in agent.spans],
        }

    def _warm(self, ctx: RunContext, before: str, params: AgentToolsParams) -> None:
        """Run the next herd phase's calls `herd_warmup` times in each agent's
        workspace, one child at a time, after the window of phase `before`. If a
        call raises, judge the agent's workspace and the earlier timed outputs
        this process holds. Keep any error from the judge in the call's notes."""
        name = self._warmups[before]
        for r in range(params.herd_warmup):
            for agent in self._agents:
                for i, k in enumerate(self._herds[name]):
                    try:
                        self._call(agent, self._table.calls[k], name, i, None, None)
                    except Exception as err:
                        try:
                            self._verify_agent(
                                self._check(ctx, before),
                                agent,
                                before,
                                params,
                                (name, r, i),
                                outputs=not self._workers.pids,
                            )
                        except Exception as other:  # noqa: BLE001, the call error leads
                            raise noted(err, [other])
                        raise

    def _run_agent(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AgentToolsParams,
        rec: Recorder,
        agent: _Agent,
    ) -> tuple[ChildTally, dict[str, Any]]:
        """Run `agent`'s share of `phase` and return the children of its ops and
        what the raw doc keeps of its share: in a steady phase the turns it ran
        and, under `harness=home`, its turn parts and hook processes, in a cleanup
        the first line of its removal's stderr when `rm` exits 1 and reports only
        non-empty directories or busy entries in its workspace, else None for
        a successful removal, as `witness`, and in every other phase what
        `_herd` returns."""
        tally = ChildTally()
        if phase.name == "cleanup":
            argv = [self._rm, "-rf", agent.ws]
            witness = None
            try:
                run_child(argv, agent.env, rec.op(0), tally=tally)
            except ChildFailed as err:
                # rm -rf names only its operand and the entries under it, with
                # quoting that varies by version. GNU rm names itself by argv[0],
                # uutils and BusyBox by its basename. BusyBox says "can't remove",
                # and musl words EBUSY "Resource busy".
                basename = os.path.basename(self._rm)
                leftover = re.compile(
                    rf"(?:{re.escape(self._rm)}|{re.escape(basename)}): "
                    r"(?:cannot remove|can't remove) .+: "
                    r"(?:Directory not empty|Device or resource busy|Resource busy)"
                )
                if err.run.code != 1 or not only_lines(err, leftover):
                    raise
                witness = err.run.stderr.decode(errors="replace").partition("\n")[0]
            return tally, {"witness": witness}
        if phase.name == "steady":
            agent.spans, agent.think_ns, agent.children = [], 0, tally
            agent.turns = self._turns(phase, ctx, params, rec, agent, tally)
            if agent.home is None:
                return tally, {"turns": agent.turns}
            hooks = agent.home.hook_children.record(None, _OWN_IO)
            return tally, {
                "turns": agent.turns,
                "parts": agent.home.parts,
                "hooks": hooks.model_dump(),
            }
        return tally, self._herd(phase, ctx, params, rec, agent, tally)

    def _herd(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AgentToolsParams,
        rec: Recorder,
        agent: _Agent,
        tally: ChildTally,
    ) -> dict[str, Any]:
        """Run `agent`'s ops of a phase whose agents start together, each due at
        the shared start time plus its index times `herd_gap_ms`, or with a gap of
        0 only the first, and return `go_miss_ns`, how late each due op's wait
        ended, `burst_ns`, each due op's span end minus its due time, `op_ns`, each
        op's latency, and `start_lag_ns`, the clock reading on which its first wait
        ended minus `t0`, which `Workers` takes as a forked agent's. A tool call
        that raises first queues the judge of the calls before it and of the
        workspace (`_defer_judge`), and a startup op that raises queues the judge
        of the hub's files."""
        go = release_deadline(rec.t0_ns, params.agents_per_rank)
        gap = round(params.herd_gap_ms * 1_000_000)
        misses: list[int] = []
        bursts: list[int] = []
        spans: list[tuple[int, int]] = []
        for i in range(phase.iterations // params.agents_per_rank):
            due = go + i * gap
            if gap > 0 or i == 0:
                # Forked agents wake in the order the rank releases them, so each
                # waits for the due time; the wait, like a think gap, is in no
                # span.
                misses.append(wait_due(ctx.clock, ctx.sleep, due))
            try:
                self._herd_op(phase.name, i, agent, rec, spans, tally)
            except Exception:
                if phase.name in self._herds:
                    self._defer_judge(ctx, agent, params, (phase.name, None, i))
                elif phase.name == "startup":

                    def judge_hub() -> None:
                        _judge_written(
                            self._check(ctx, "startup"),
                            self._hub,
                            self._hub_files,
                            "startup",
                        )

                    ctx.defer_call(judge_hub)
                raise
            if gap > 0 or i == 0:
                bursts.append(spans[-1][1] - due)
        return {
            "start_lag_ns": go + misses[0] - rec.t0_ns,
            "go_miss_ns": misses,
            "burst_ns": bursts,
            "op_ns": [end - start for start, end in spans],
        }

    def _herd_op(
        self,
        name: str,
        i: int,
        agent: _Agent,
        rec: Recorder,
        spans: list[tuple[int, int]],
        tally: ChildTally,
    ) -> None:
        """Run `agent`'s op i of phase `name` in one span that `_span` keeps in
        `spans`: its clone in `startup`, a child that runs `true` in `spawn`, and
        else the phase's call i, whose output it hashes after the span."""
        if name == "startup":
            argv = [
                self._git,
                *("-c", "core.hooksPath=/dev/null"),
                *("clone", "--quiet", "--no-hardlinks", self._hub, agent.ws),
            ]
            payload = sum(size for _, size in self._shape.files)
            run_child(argv, agent.env, _span(rec, payload, spans), tally=tally)
        elif name == "spawn":
            run_child([self._true], agent.env, _span(rec, 0, spans), tally=tally)
        else:
            call = self._table.calls[self._herds[name][i]]
            run = self._call(agent, call, name, i, _span(rec, 0, spans), tally)
            out = normalize(call.cls, run.stdout, run.stderr, agent.ws)
            agent.herds[name][16 * i : 16 * i + 16] = output_digest(out)

    def _check(self, ctx: RunContext, phase: str) -> Check:
        """Return this process's check of wrong data in `phase`, which the first
        call makes (`_checks`)."""
        if phase not in self._checks:
            self._checks[phase] = ctx.check(phase)
        return self._checks[phase]

    def _turns(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: AgentToolsParams,
        rec: Recorder,
        agent: _Agent,
        tally: ChildTally,
    ) -> int:
        """Run `agent`'s steady turns, each in one `rec.op` span after its think
        gap, which `_span` keeps in `agent.spans`, hash each call's output after
        the span, and return the turns run. A turn that raises first queues the
        judge of the calls before it and of the workspace (`_defer_judge`).
        `agent.think_ns` counts the planned gap before each turn that falls due
        before the stonewall, also when that gap wakes at or after it, and the
        wait up to the stonewall for a turn that falls due at or after it, but not
        a late wakeup."""
        # Between spans the agent reads only the clock and its plan, hashes, judges
        # its hook outputs, commit damage, and state read, and sleeps, so the
        # window holds turns, hashing, judging, child cleanup, and gaps.
        home = agent.home
        check = None if home is None else self._check(ctx, phase.name)
        now = ctx.clock.now_ns()
        stop = None if phase.stonewall_ns is None else now + phase.stonewall_ns
        for t in range(params.iterations):
            now = ctx.clock.now_ns()
            due = now + agent.plan.think[t]
            if stop is not None and due >= stop:
                # Waiting out the deadline keeps an idle agent's window at least
                # `stonewall_ns` long, as docs/timing-protocol.md promises.
                pause = max(0, stop - now)
                ctx.sleep(pause)
                agent.think_ns += pause
                return t
            agent.think_ns += agent.plan.think[t]
            if due > now:
                ctx.sleep(due - now)
                if stop is not None and ctx.clock.now_ns() >= stop:
                    return t
            call = self._table.calls[agent.plan.cmd[t]]
            turn = f"turn {t}"
            try:
                if home is not None and check is not None:
                    try:
                        with _span(rec, 0, agent.spans) as op:
                            run, moved = home.turn(
                                t,
                                partial(self._call, agent, call, turn, 0, None, tally),
                                lambda stdin: self._hook(agent, home, stdin),
                            )
                            op.set_bytes(moved)
                    finally:
                        # Also after a raise in the turn, so what the turn kept before
                        # the raise is judged.
                        check.read(t, home.judge)
                else:
                    span = _span(rec, 0, agent.spans)
                    run = self._call(agent, call, turn, 0, span, tally, run_delay=True)
            except Exception:
                self._defer_judge(ctx, agent, params, ("steady", None, t))
                raise
            out = normalize(call.cls, run.stdout, run.stderr, agent.ws)
            agent.digests[16 * t : 16 * t + 16] = output_digest(out)
        return params.iterations

    def _call(
        self,
        agent: _Agent,
        call: ToolCall,
        where: str,
        j: int,
        timed: AbstractContextManager[object] | None,
        tally: ChildTally | None,
        run_delay: bool = False,
    ) -> ChildRun:
        """Run `call` in `agent`'s workspace inside `timed` as `run_child` does, and
        raise its failure naming the agent and call `j` of `where`, a turn or a
        phase."""
        argv = [TOOLS["sh"], "-c", call.command]
        try:
            return run_child(
                argv,
                agent.env,
                timed,
                cwd=agent.ws,
                expect=(call.code,),
                tally=tally,
                run_delay=run_delay,
            )
        except ScenarioError as err:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR,
                f"agent {agent.g} {where} call {j} ({call.cls}): {err}",
            ) from err

    def _hook(self, agent: _Agent, home: Harness, stdin: bytes) -> ChildRun:
        """Run one of `agent`'s hooks on `stdin` in its workspace, with no span of
        its own, as `run_child` runs a call of a harness turn, and count it in the
        home's `hook_children`."""
        argv = [self._python3, "-I", home.hook_script, home.settings]
        return run_child(
            argv, agent.env, None, stdin, cwd=agent.ws, tally=home.hook_children
        )

    def verify(self, ctx: VerifyContext, params: AgentToolsParams) -> None:
        if not self._workers.pids:
            if params.cleanup:
                # The workspaces were checked before the cleanup removed them.
                return
            self._verify_agent(ctx.check("verify"), self._agents[0], "verify", params)
            return
        frames, died = self._workers.verify(params.agents_per_rank)
        _raise_failed([*died, *_reported(frames)])

    def _defer_judge(
        self,
        ctx: RunContext,
        agent: _Agent,
        params: AgentToolsParams,
        stop: tuple[str, int | None, int],
    ) -> None:
        """Queue, for after the window, the judge of `agent`'s calls before `stop`,
        the (phase, None, index) of the timed call that raised, and of its
        workspace: `_verify_agent` with this process's check of that phase."""
        phase = stop[0]
        ctx.defer_call(
            lambda: self._verify_agent(
                self._check(ctx, phase), agent, phase, params, stop
            )
        )

    def _schedule(
        self, g: int, params: AgentToolsParams, turns: int
    ) -> Iterator[tuple[str, int | None, int, ToolCall]]:
        """Yield `(phase, warmup, i, call)` for each call that agent `g` makes, in
        the order it makes them, from the plans that `seed` gives rather than the
        plan the agent ran: its first `turns` steady turns, as phase `steady`, then
        for each `op-<class>` phase of `params` the `herd_warmup` untimed runs of
        its calls that `_warm` makes, and its timed calls. `warmup` is the warmup round
        counting from 0, or None for a timed call. `i` is the turn or the call's
        index in its round or phase."""
        for t, k in enumerate(self._table.turns(g).cmd[:turns]):
            yield "steady", None, t, self._table.calls[k]
        for cls in params.herd_classes:
            phase = f"op-{cls}"
            calls = self._table.herd(cls)
            for r in range(params.herd_warmup):
                for i, k in enumerate(calls):
                    yield phase, r, i, self._table.calls[k]
            for i, k in enumerate(calls):
                yield phase, None, i, self._table.calls[k]

    def _verify_agent(
        self,
        check: Check,
        agent: _Agent,
        where: str,
        params: AgentToolsParams,
        stop: tuple[str, int | None, int] | None = None,
        *,
        outputs: bool = True,
    ) -> None:
        """Judge with `check` `agent`'s steady calls and then each `op-<class>`
        phase's calls, replayed, by their output digests, then each file of its
        workspace and its `git status` against the replay's edits, then its harness
        home, each fault it meets naming `where`, the stage that made `check`, as
        its reader. Every call is replayed, so the files are judged against every
        edit, and only a call whose output differs counts as a read, so the reads
        that the words of a storage error count are the files'. A workspace file
        that is missing is wrong data, a storage error of any other read of one
        leaves it unread, and a close that fails after a read counts as a fault, the
        file still judged. After an unread file it skips `git status`, which reads
        the same files and would list an unreadable one as changed, and a status
        other than the replay's counts as a read only then. Raises what `git status`
        or the home's `verify` raises, after what `check` recorded. A read that
        raises and every read of a file or of the home after it count as skipped
        (`Check.planned`). The calls come from `_schedule`. With `stop`, the
        (phase, warmup round or None, index) of the call that raised, it replays
        only the calls before that one. It skips the harness home after any failed
        call. A steady turn that raises leaves the home partway through that turn.
        It judges the timed calls' output digests only when `outputs` is true.
        After a failed edit it reads the file the edit was writing as it reads
        the others. A missing file is a difference, and a storage error of its
        read leaves it unread. It judges none of the file's bytes, since an
        in-place write that fails leaves them in no known state. It skips
        `git status`, which reads that file. Before `git status` it judges the
        workspace's copies of the hub's `HEAD` and `objects/` files that setup digested,
        and an unreadable one skips `git status` as an unread workspace file does."""
        replay = Replay(self._shape)
        turns = agent.turns
        if stop is not None and stop[0] == "steady":
            turns = stop[2] + 1
        failed_edit = None
        for phase, warmup, i, call in self._schedule(agent.g, params, turns):
            if (phase, warmup, i) == stop:
                if call.cls == "edit":
                    failed_edit = call.target
                break
            out = replay.output(call)
            if warmup is not None or not outputs:
                continue
            want = output_digest(out)
            digests = agent.digests if phase == "steady" else agent.herds[phase]
            if (digest := bytes(digests[16 * i : 16 * i + 16])) != want:
                label, j = (f"turn {i}", 0) if phase == "steady" else (phase, i)
                check.read(digest, partial(_output_differs, agent.g, label, j, call))
        unread = False
        home = agent.home if stop is None else None
        git_files = _clone_copies(self._hub_files)
        reads = (
            len(replay.files)
            + len(git_files)
            + (0 if home is None else home.verify_reads)
        )
        with check.planned(reads):
            for name, data in replay.files.items():
                path = f"{agent.ws}/{name}"
                got, shut = read_digest_and_close(path)
                check.met(shut, where)
                if missing(got):
                    check.read(path, partial(_missing, agent.g))
                    continue
                unread = unread or isinstance(got, Fault)
                if name == failed_edit:
                    check.read(got, lambda _: None, where)
                    continue
                want = blake2b(data).digest()
                check.read(got, partial(_file_differs, agent.g, path, want), where)
            unread = (
                _judge_written(
                    check, f"{agent.ws}/.git", git_files, where, source=self._hub
                )
                or unread
            )
            if not unread and failed_edit is None:
                argv = [self._git, "status", "--porcelain"]
                listed = run_child(argv, agent.env, cwd=agent.ws).stdout
                if listed != (planned := replay.git("status")):
                    check.read(listed, partial(_status_differs, agent, planned))
            if home is not None:
                home.verify(check, agent.turns, where)

    def release(self, ctx: RunContext, params: AgentToolsParams) -> None:
        call_each(
            [
                partial(self._workers.stop, ctx),
                *(
                    agent.home.disconnect
                    for agent in self._agents
                    if agent.home is not None
                ),
                self._watch.close,
            ]
        )

    def teardown(self, ctx: RunContext, params: AgentToolsParams) -> None:
        def remove(path: str) -> None:
            try:
                remove_tree(path)
            except OSError as err:
                raise IoError(f"cannot remove {path}: {err}") from err

        steps: list[Callable[[], object]] = []
        for agent in self._agents:
            if agent.home is not None:
                steps.append(agent.home.remove)
            # A git wrapper's helper may still write under HOME, so this pass removes
            # what it can before the strict removal of the agent's directory, which
            # then has less left to race.
            steps.append(partial(shutil.rmtree, agent.env["HOME"], ignore_errors=True))
            steps.append(partial(remove, f"{ctx.workdir}/agent{agent.g}"))
        try:
            call_each(steps)
        finally:
            if self._outside is not None:
                root = self._outside
                remove_empty(f"{root}/sessions", root, os.path.dirname(root))
